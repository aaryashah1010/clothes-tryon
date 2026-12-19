"""Explicit GPU-only loader for the offline experiment. Never downloads weights."""

import os
from pathlib import Path


def load_pipeline(models, config):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
    from fluxrt.stream_processor.flux_tiny_vae import DiffusersTAEF2Wrapper
    from fluxrt.stream_processor.pipeline import Flux2KleinPipeline
    from fluxrt.stream_processor.transformer_flux2 import Flux2Transformer2DModel

    models = Path(models).resolve()
    root = models / "FLUX.2-klein-4B"
    required = [root / part for part in ("scheduler", "transformer", "text_encoder", "tokenizer")]
    required.append(models / "taef2" / "taef2.safetensors")
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing cached model component: {path}. No download attempted.")
    if not torch.cuda.is_available():
        raise RuntimeError("Rendering/calibration needs an explicitly provisioned CUDA GPU; no CPU inference fallback")
    dtype = torch.bfloat16
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler", local_files_only=True)
    transformer = Flux2Transformer2DModel.from_pretrained(root / "transformer", local_files_only=True).to("cuda", dtype).eval()
    text_encoder = Qwen3ForCausalLM.from_pretrained(root / "text_encoder", local_files_only=True).to("cuda", dtype).eval()
    tokenizer = Qwen2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    vae = DiffusersTAEF2Wrapper(str(models / "taef2" / "taef2.safetensors")).to("cuda", dtype).eval()
    for model in (transformer, text_encoder, vae):
        model.requires_grad_(False)
    pipe = Flux2KleinPipeline(
        scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        transformer=transformer, update_controller=None,
        subprocess_config={"enable_spatial_cache": False, "logging": False},
    )
    pipe.to("cuda")
    return pipe
