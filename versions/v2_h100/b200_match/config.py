"""B200-match settings (H100 only). Importing or planning never imports Modal or torch.

Differences from latency_stability/config.py, on purpose:
- text_encoder_offload is "gpu_resident" (Step 2): the B200 demo kept the Qwen3
  encoder on the GPU, and an H100 has 80 GB, so offloading is not needed.
- The default profile is "baseline" (Step 3): the B200-style display values
  (4x interpolation, 4 camera frames in flight, fading, 700 ms hold).
- load_switches validates the Step 4 lossless switches. Every switch default
  reproduces the B200 behaviour exactly; anything else is opt-in per run.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
PROFILES = ("baseline", "latency", "latency_4x", "stability")
DEFAULT_PROFILE = "baseline"

SWITCH_DEFAULTS = {
    # Step 4.1: compute the output body pose only when the page needs it
    # ("on_demand"); "sync" is the B200/live_server behaviour (always, before send).
    "pose_mode": "sync",
    # Step 4.2: replace the upstream FluxRT pipeline.profile() (a dozen silent
    # torch.cuda.synchronize calls per picture) with a no-op, from our process.
    "noop_pipeline_profile": False,
    # Step 4.3: encode the 512x512 garment reference once per garment change
    # instead of on every frame; verified bit-identical on first reuse.
    "cache_garment_latents": False,
    # Step 4.4: "paced" replays interpolated frames then the real picture
    # (B200-like pacing). "immediate_original" publishes only the real picture
    # as soon as it exists (lower delay, fewer shown frames; reported trade-off).
    "scheduler_mode": "paced",
    # Step 4.5: torch.compile mode for the model build. "default" is upstream.
    "compile_mode": "default",
}
SWITCH_CHOICES = {
    "pose_mode": ("sync", "on_demand"),
    "noop_pipeline_profile": (False, True),
    "cache_garment_latents": (False, True),
    "scheduler_mode": ("paced", "immediate_original"),
    "compile_mode": ("default", "reduce-overhead", "max-autotune"),
}


def load_switches(data=None):
    """Validate the Step 4 switch set; unknown keys or values are refused."""
    merged = dict(SWITCH_DEFAULTS)
    for key, value in (data or {}).items():
        if key not in SWITCH_CHOICES:
            raise ValueError(f"Unknown B200-match switch: {key}")
        if value not in SWITCH_CHOICES[key]:
            raise ValueError(f"Invalid value for {key}: {value!r}; choose one of {SWITCH_CHOICES[key]}")
        merged[key] = value
    return merged


def load_profile(name=DEFAULT_PROFILE):
    if name not in PROFILES:
        raise ValueError(f"Choose one of {PROFILES}")
    data = json.loads((ROOT / "profiles" / f"{name}.json").read_text())
    fixed = {"gpu": "H100", "region": "ap-south", "width": 768, "height": 432,
             "steps": 2, "reference_width": 512, "reference_height": 512,
             "tiny_vae": True, "jpeg_quality": 92, "send_fps": 20,
             "spatial_cache": False, "int8": False,
             "text_encoder_offload": "gpu_resident"}
    if any(data.get(k) != v for k, v in fixed.items()):
        raise ValueError("This experiment must retain the B200 image/model settings with a GPU-resident text encoder")
    if data["interpolation_exponent"] not in (1, 2):
        raise ValueError("Only the declared 2x/4x comparison is allowed")
    if not 0 <= data["hold_max_ms"] <= 700 or not 0 <= data["blend_max_ms"] <= 250:
        raise ValueError("Invalid display policy")
    if not 0 <= data["temporal_strength"] <= .15:
        raise ValueError("Temporal history contribution must be <=15%")
    return data
