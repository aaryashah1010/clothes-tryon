"""Step 4 lossless switches, each independently on/off. No upstream file is edited.

Everything here patches our own process at run time:
- apply_noop_profile: replaces fluxrt.stream_processor.pipeline.profile (which
  calls torch.cuda.synchronize about a dozen times per picture and prints
  nothing at the pinned revision) with a no-op, in this process only.
- apply_compile_mode: wraps torch.compile so the upstream load_models call
  compiles with the requested mode. "default" leaves torch.compile untouched.
- GarmentLatentCache: memoizes the pipeline's _encode_vae_image for the
  512x512 garment reference only (the camera frame is 768x432, so shapes never
  collide). The first reuse after every garment change is verified bit-exact
  against a fresh encode; any mismatch disables the cache for the session and
  is recorded, so a differing tensor can never be served.
"""
from __future__ import annotations


def apply_noop_profile():
    """Make the upstream per-frame profile() a no-op in this process."""
    import fluxrt.stream_processor.pipeline as flux_pipeline
    original = flux_pipeline.profile
    flux_pipeline.profile = lambda *args, **kwargs: None
    return original


def restore_profile(original):
    import fluxrt.stream_processor.pipeline as flux_pipeline
    flux_pipeline.profile = original


def apply_compile_mode(mode):
    """Wrap torch.compile with a mode; returns the original for restoration."""
    if mode == "default":
        return None
    import functools
    import torch
    original = torch.compile
    torch.compile = functools.partial(original, mode=mode)
    return original


def restore_compile(original):
    if original is not None:
        import torch
        torch.compile = original


def apply_switches(switches):
    """Apply process-level switches before the model loads. Returns a record."""
    switches = dict(switches or {})
    record = {"applied": {}}
    if switches.get("noop_pipeline_profile"):
        apply_noop_profile()
        record["applied"]["noop_pipeline_profile"] = True
    mode = switches.get("compile_mode", "default")
    if mode != "default":
        apply_compile_mode(mode)
        record["applied"]["compile_mode"] = mode
    record["scheduler_mode"] = switches.get("scheduler_mode", "paced")
    record["cache_garment_latents"] = bool(switches.get("cache_garment_latents"))
    return record


class GarmentLatentCache:
    """Reuse the garment reference's VAE latents between frames, verified exactly.

    Installed as an instance attribute on the pipeline object, shadowing the
    class method; removing the attribute restores upstream behaviour. The
    upstream pipeline file is never copied or rewritten.
    """

    def __init__(self, pipe, reference_hw, shared_state=None, equal=None):
        self.pipe = pipe
        self.reference_hw = tuple(reference_hw)  # (height, width) in pixels
        self.shared_state = shared_state if shared_state is not None else {}
        if equal is None:
            import torch
            equal = torch.equal
        self.equal = equal
        self.original = pipe._encode_vae_image  # bound class method
        self.cached = None
        self.verified = False
        self.disabled = False
        self.hits = 0
        self.encodes = 0
        pipe._encode_vae_image = self  # instance attribute shadows the method

    def invalidate(self):
        """Call on every garment/conditioning change and session change."""
        self.cached = None
        self.verified = False

    def remove(self):
        """Restore the untouched upstream method."""
        self.pipe.__dict__.pop("_encode_vae_image", None)

    def __call__(self, image, generator=None):
        if self.disabled or tuple(image.shape[-2:]) != self.reference_hw:
            self.encodes += 1
            return self.original(image=image, generator=generator)
        if self.cached is None:
            self.encodes += 1
            self.cached = self.original(image=image, generator=generator)
            return self.cached
        if not self.verified:
            # One extra encode per garment change proves the reuse is exact.
            self.encodes += 1
            fresh = self.original(image=image, generator=generator)
            identical = bool(self.equal(fresh, self.cached))
            self.shared_state["garment_latent_cache_identical"] = identical
            self.verified = True
            if not identical:
                self.disabled = True
                self.shared_state["garment_latent_cache_disabled"] = True
                self.cached = None
                return fresh
        self.hits += 1
        return self.cached
