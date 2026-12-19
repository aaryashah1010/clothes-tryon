"""Experimental two-stage FLUX sampler; no imports from the production servers.

This is an MPEG-inspired approximation, not the trained paper checkpoint.
The native low track runs throughout. After LR warmup, an HR ROI is initialized
from the clean LR estimate with FLOW re-noising: (1-sigma)*clean + sigma*noise.
No sqrt(alpha) diffusion schedule is substituted for FLUX's flow schedule.
"""

import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .attention import AttentionState, processors
from .config import TokenPlan
from .maps import FittedMaps


class MixedResolutionPipeline:
    def __init__(self, base, config):
        self.base, self.config = base, config
        self.plan = TokenPlan(config)
        self.device, self.dtype = base._execution_device, base.transformer.dtype
        if hasattr(base.transformer, "_orig_mod"):
            raise ValueError("Use an eager transformer for this first experiment; compilation is a later gate")
        if base.upscaler_pipeline is not None or base.subprocess_config.get("enable_spatial_cache"):
            raise ValueError("Flow upscaler and spatial cache are unsupported")
        if base.scheduler.__class__.__name__ != "FlowMatchEulerDiscreteScheduler":
            raise ValueError("Only FlowMatchEulerDiscreteScheduler is supported")
        scheduler_config = dict(base.scheduler.config)
        for option in ("stochastic_sampling", "invert_sigmas", "use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas"):
            if scheduler_config.get(option):
                raise ValueError(f"Unsupported scheduler option: {option}")
        self.roi = torch.tensor(self.plan.hr_index, device=self.device, dtype=torch.long)
        self.parent_child = torch.tensor(self.plan.parent_child, device=self.device, dtype=torch.long)
        self.maps = None
        if config.mode == "mixed":
            config.require_maps()
            self.maps = FittedMaps(config.maps_path, config, base)
        self.last_report = {}

    def __getattr__(self, name):
        # Existing StreamProcessor prompt/reference commands continue to use base helpers.
        return getattr(self.base, name)

    @torch.no_grad()
    def encode_prompt(self, *args, **kwargs):
        return self.base.encode_prompt(*args, **kwargs)

    def pack(self, grid):
        return self.base._pack_latents(grid)

    @staticmethod
    def grid(tokens, height, width):
        return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], height, width)

    def ids(self, height, width):
        dummy = torch.empty(1, 1, height, width)
        return self.base._prepare_latent_ids(dummy).to(self.device)

    def decode(self, normalized_grid):
        vae = self.base.vae
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(normalized_grid)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(normalized_grid)
        raw = self.base._unpatchify_latents(normalized_grid * std + mean)
        return vae.decode(raw.to(vae.dtype), return_dict=False)[0]

    def upscale(self, low_tokens):
        """Untrained U: decode clean LR, resize pixels, encode HR using the SAME VAE.

        Do not interpolate normalized 128-channel patch tokens: patch channel
        positions and VAE batch normalization make that a different operation.
        This adds two VAE round trips per generated frame and may erase savings.
        """
        low_grid = self.grid(low_tokens, self.plan.lr_h, self.plan.lr_w)
        pixels = self.decode(low_grid).clamp(-1, 1)
        pixels = F.interpolate(pixels.float(), size=(self.config.height, self.config.width),
                               mode="bicubic", align_corners=False).clamp(-1, 1)
        encoded = self.base._encode_vae_image(pixels.to(self.base.vae.dtype), generator=None)
        if tuple(encoded.shape[-2:]) != (self.plan.hr_h, self.plan.hr_w):
            raise ValueError("Upscaler changed the target grid")
        return self.pack(encoded).to(self.dtype)

    def low_noise(self, high_noise):
        """Couple LR/HR Gaussian noise while preserving unit variance at odd edges."""
        b, _, channels = high_noise.shape
        parents = torch.tensor(self.plan.parent, device=self.device, dtype=torch.long)
        sums = high_noise.new_zeros(b, self.plan.lr_count, channels)
        sums.index_add_(1, parents, high_noise)
        counts = torch.bincount(parents, minlength=self.plan.lr_count).to(high_noise.dtype)
        return sums / counts.sqrt()[None, :, None]

    @staticmethod
    def euler(tokens, velocity, delta):
        # Match the native scheduler's float32 accumulation before casting back.
        return (tokens.float() + delta.float() * velocity.float()).to(tokens.dtype)

    @staticmethod
    def clean(tokens, velocity, sigma):
        return (tokens.float() - sigma.float() * velocity.float()).to(tokens.dtype)

    @staticmethod
    def renoise(clean, noise, sigma):
        return ((1 - sigma.float()) * clean.float() + sigma.float() * noise.float()).to(noise.dtype)

    def prepare(self, images, prompt_embeds, generator):
        if len(images) != 2:
            raise ValueError("Provide exactly the camera frame and garment reference, in that order")
        if tuple(images[0].size) != (self.config.width, self.config.height):
            raise ValueError("Camera reference must match configured output size")
        if tuple(images[1].size) != (self.config.reference_width, self.config.reference_height):
            raise ValueError("Garment reference must match configured reference size")
        if prompt_embeds.shape[0] != 1:
            raise ValueError("Initial experiment supports batch size one")
        conditions = [self.base.image_processor.preprocess(
            image, height=image.height, width=image.width, resize_mode="crop",
        ) for image in images]
        high_noise, high_ids = self.base.prepare_latents(
            batch_size=1, num_latents_channels=self.base.transformer.config.in_channels // 4,
            height=self.config.height, width=self.config.width, dtype=prompt_embeds.dtype,
            device=self.device, generator=generator,
        )
        references, reference_ids = self.base.prepare_image_latents(
            images=conditions, batch_size=1, generator=generator,
            device=self.device, dtype=self.base.vae.dtype,
        )
        from fluxrt.stream_processor.pipeline import compute_empirical_mu, retrieve_timesteps
        sigmas = np.linspace(1.0, 1 / self.config.steps, self.config.steps)
        if getattr(self.base.scheduler.config, "use_flow_sigmas", False):
            sigmas = None
        timesteps, count = retrieve_timesteps(
            self.base.scheduler, self.config.steps, self.device, sigmas=sigmas,
            mu=compute_empirical_mu(self.plan.hr_count, self.config.steps),
        )
        if count != self.config.steps or len(self.base.scheduler.sigmas) != count + 1:
            raise ValueError("Unexpected flow schedule")
        self.base.scheduler.set_begin_index(0)
        text_ids = self.base._prepare_text_ids(prompt_embeds).to(self.device)
        return SimpleNamespace(
            high_noise=high_noise.to(self.dtype), high_ids=high_ids,
            low_ids=self.ids(self.plan.lr_h, self.plan.lr_w),
            references=references.to(self.dtype), reference_ids=reference_ids,
            text=prompt_embeds.to(self.dtype), text_ids=text_ids,
            timesteps=timesteps,
            sigmas=self.base.scheduler.sigmas.to(device=self.device, dtype=torch.float32),
        )

    def forward_track(self, tokens, ids, prepared, step, state=None):
        transformer = self.base.transformer
        arguments = dict(
            hidden_states=torch.cat([tokens, prepared.references], dim=1).to(self.dtype),
            img_ids=torch.cat([ids, prepared.reference_ids], dim=1),
            encoder_hidden_states=prepared.text, txt_ids=prepared.text_ids,
            # Native FluxRT casts the timestep BEFORE dividing by 1000.
            timestep=prepared.timesteps[step].expand(1).to(self.dtype) / 1000,
            guidance=None, joint_attention_kwargs=None, return_dict=False,
            mask=None, spatial_cache=None,
        )
        if state is None:
            output = transformer(**arguments)[0]
        else:
            with processors(transformer, state):
                output = transformer(**arguments)[0]
        return output[:, :tokens.shape[1]]

    def feather(self):
        left, top, right, bottom = self.plan.box
        amount = self.config.feather_tokens
        values = []
        for index in self.plan.hr_index:
            row, column = divmod(index, self.plan.hr_w)
            distances = []
            # No artificial fade where the ROI touches the frame boundary.
            if left > 0:
                distances.append(column - left + 0.5)
            if right < self.plan.hr_w:
                distances.append(right - column - 0.5)
            if top > 0:
                distances.append(row - top + 0.5)
            if bottom < self.plan.hr_h:
                distances.append(bottom - row - 0.5)
            values.append(min(1.0, min(distances, default=amount) / amount) if amount else 1.0)
        return torch.tensor(values, device=self.device, dtype=self.dtype)[None, :, None]

    @torch.no_grad()
    def __call__(self, *, prompt_embeds, image, height, width, guidance_scale=1.0,
                 num_inference_steps=2, num_images_per_prompt=1, generator=None,
                 output_type="np", return_dict=True):
        config = self.config
        if (height, width, num_inference_steps, num_images_per_prompt, guidance_scale) != (
                config.height, config.width, config.steps, 1, 1.0):
            raise ValueError("Runtime arguments differ from the locked experiment configuration")
        if output_type not in ("np", "pil"):
            raise ValueError("Only np/pil output supported")
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(config.seed)
        p = self.prepare(image, prompt_embeds, generator)
        if config.mode == "baseline":
            high = p.high_noise.clone()
            for step in range(config.steps):
                velocity = self.forward_track(high, p.high_ids, p, step)
                # Same scheduler.step as native FluxRT, with the same HR schedule.
                high = self.base.scheduler.step(velocity, p.timesteps[step], high, return_dict=False)[0]
            final = high
        else:
            low = self.low_noise(p.high_noise)
            high = None
            clean_low = None
            for step in range(config.steps):
                sigma = p.sigmas[step]
                delta = p.sigmas[step + 1] - sigma
                if step == config.lr_warmup_steps:
                    clean_high = self.upscale(clean_low)
                    high = self.renoise(clean_high, p.high_noise, sigma).index_select(1, self.roi)
                if high is None:
                    velocity_low = self.forward_track(low, p.low_ids, p, step)
                else:
                    tokens = torch.cat([low, high], dim=1)
                    ids = torch.cat([p.low_ids, p.high_ids.index_select(1, self.roi)], dim=1)
                    state = AttentionState(
                        text_count=p.text.shape[1], target_count=self.plan.lr_count, mixed=True,
                        roi_index=self.roi, parent_child=self.parent_child, maps=self.maps,
                        full_hr_rotary=self.base.transformer.pos_embed(p.high_ids[0]),
                    )
                    velocities = self.forward_track(tokens, ids, p, step, state)
                    velocity_low = velocities[:, :self.plan.lr_count]
                    high = self.euler(high, velocities[:, self.plan.lr_count:], delta)
                clean_low = self.clean(low, velocity_low, sigma)
                low = self.euler(low, velocity_low, delta)
            final = self.upscale(low)
            blend = self.feather()
            stitched = final.index_select(1, self.roi) * (1 - blend) + high * blend
            final = final.index_copy(1, self.roi, stitched)
        pixels = self.decode(self.grid(final, self.plan.hr_h, self.plan.hr_w))
        images = self.base.image_processor.postprocess(pixels, output_type=output_type)
        self.last_report = {"mode": config.mode, "budget": self.plan.report(p.text.shape[1]),
                            "trained_dit": False, "learned_decoder": False,
                            "compiled": False, "quality_validated": False}
        return SimpleNamespace(images=images) if return_dict else (images,)

    @torch.no_grad()
    def calibrate_frame(self, images, prompt_embeds, fitter, *, seed, cells=64):
        """Pair native LR/HR teachers at the actual switch state; no mixed maps used.

        HR teacher sees the same references and FLOW re-noised upscaled LR estimate.
        After the switch it evolves densely, which will differ from a mixed student.
        K/V captures exclude all text/reference rows and all incomplete edge cells.
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)
        p = self.prepare(images, prompt_embeds, generator)
        complete = [(r, c) for r in range(self.plan.lr_h) for c in range(self.plan.lr_w)
                    if r * 2 + 1 < self.plan.hr_h and c * 2 + 1 < self.plan.hr_w]
        selected = random.Random(seed).sample(complete, min(cells, len(complete)))
        low_index = torch.tensor([r * self.plan.lr_w + c for r, c in selected], device=self.device)
        high_index = torch.tensor([(r * 2 + dr) * self.plan.hr_w + c * 2 + dc
                                   for r, c in selected for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1))], device=self.device)

        def collector(destination, indices):
            def capture(layer, key, value, text_count, target_count):
                destination[layer] = {
                    "key": key[:, text_count:text_count + target_count].index_select(1, indices).detach().float().cpu(),
                    "value": value[:, text_count:text_count + target_count].index_select(1, indices).detach().float().cpu(),
                }
            return capture

        low, high, clean_low = self.low_noise(p.high_noise), None, None
        for step in range(self.config.steps):
            sigma, delta = p.sigmas[step], p.sigmas[step + 1] - p.sigmas[step]
            active = step >= self.config.lr_warmup_steps
            low_capture, high_capture = {}, {}
            if step == self.config.lr_warmup_steps:
                high = self.renoise(self.upscale(clean_low), p.high_noise, sigma)
            low_state = AttentionState(p.text.shape[1], self.plan.lr_count,
                                       capture=collector(low_capture, low_index)) if active else None
            velocity_low = self.forward_track(low, p.low_ids, p, step, low_state)
            if active:
                high_state = AttentionState(p.text.shape[1], self.plan.hr_count,
                                            capture=collector(high_capture, high_index))
                velocity_high = self.forward_track(high, p.high_ids, p, step, high_state)
                high = self.euler(high, velocity_high, delta)
                fitter.add(low_capture, high_capture)
            clean_low = self.clean(low, velocity_low, sigma)
            low = self.euler(low, velocity_low, delta)
