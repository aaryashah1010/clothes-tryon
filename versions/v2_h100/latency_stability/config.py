"""H100-only settings. Importing or planning never imports Modal or torch."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
PROFILES = ("baseline", "latency", "latency_4x", "stability")

def load_profile(name="latency"):
    if name not in PROFILES:
        raise ValueError(f"Choose one of {PROFILES}")
    data = json.loads((ROOT / "profiles" / f"{name}.json").read_text())
    fixed = {"gpu": "H100", "region": "ap-south", "width": 768, "height": 432,
             "steps": 2, "reference_width": 512, "reference_height": 512,
             "tiny_vae": True, "jpeg_quality": 92, "send_fps": 20,
             "spatial_cache": False, "int8": False,
             "text_encoder_offload": "cpu_offload_cached"}
    if any(data.get(k) != v for k, v in fixed.items()):
        raise ValueError("This experiment must retain the H100 baseline image/model settings")
    if data["interpolation_exponent"] not in (1, 2):
        raise ValueError("Only the declared 2x/4x comparison is allowed")
    if not 0 <= data["hold_max_ms"] <= 700 or not 0 <= data["blend_max_ms"] <= 250:
        raise ValueError("Invalid display policy")
    if not 0 <= data["temporal_strength"] <= .15:
        raise ValueError("Temporal history contribution must be <=15%")
    return data
