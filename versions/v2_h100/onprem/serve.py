"""Start the V2 H100 live try-on server and keep it running (no time limit).

Settings come from the environment (see tryon.env.example):
  TRYON_TOKEN  required, the private word every viewer link carries
  PROFILE      baseline (default, smoothest) | latency | latency_4x | stability
  POSE_MODE    sync | on_demand (default; skips the body-pose check when the
               page does not need it - verified in b200_match, no pixel change)
  CACHE_GARMENT_LATENTS  1 (default) | 0 - reuse the garment's encoded picture
               between camera frames; verified bit-exact, self-disables and
               falls back if it ever is not (see DEPLOY.md section 10/11)
  NOOP_PIPELINE_PROFILE  1 (default) | 0 - silence FluxRT's internal per-frame
               profiler (a dozen small GPU synchronisations); verified
               pixel-identical on the one rented-H100 test (see DEPLOY.md)
  FADE         0 (default) | 80 | 150 | 250 - page crossfade between AI frames.
               0 removed the motion ghosting at unchanged speed in the 10 Dec
               tests (DEPLOY.md section 11). Viewers can still override per
               session with &fade= on the link.
  PORT         default 7860
  RUNTIME_DIR  default ./runtime (FluxRT, Python environment, models, caches)

Anyone opening the page can add &fade=, &jpegmin=, &inflight= or &pacing= to
the link to compare settings on this running server without restarting it;
see DEPLOY.md section 10.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
PROFILES = ("baseline", "latency", "latency_4x", "stability")


def flag(environ, name, default):
    value = environ.get(name)
    return default if value is None else value not in ("0", "false", "False", "")


def build(environ):
    """Return (argv, env) for the server process."""
    token = environ.get("TRYON_TOKEN", "")
    if len(token) < 16 or token.startswith("CHANGE"):
        raise SystemExit("Set TRYON_TOKEN to your own random word of at least 16 characters.")
    name = environ.get("PROFILE", "baseline")
    if name not in PROFILES:
        raise SystemExit("PROFILE must be one of: " + ", ".join(PROFILES))
    pose_mode = environ.get("POSE_MODE", "on_demand")
    if pose_mode not in ("sync", "on_demand"):
        raise SystemExit("POSE_MODE must be sync or on_demand")
    fade = environ.get("FADE", "0")
    if fade not in ("0", "80", "150", "250"):
        raise SystemExit("FADE must be 0, 80, 150 or 250")
    runtime = Path(environ.get("RUNTIME_DIR") or ROOT / "runtime").resolve()
    fluxrt = runtime / "FluxRT"
    cache = runtime / "cache" / name
    cache.mkdir(parents=True, exist_ok=True)
    offload = cache / "offload.json"
    # gpu_resident: the text encoder stays on the GPU, like the original B200
    # demo. An H100 has 80 GB, enough to avoid the multi-second garment-switch
    # pause that CPU offload caused (measured: ~3.5s offloaded vs ~30-40ms
    # resident). See DEPLOY.md section 11.
    offload.write_text(json.dumps({"text_encoder_offload": "gpu_resident",
        "prompt_cache_dir": None, "int8_transformer": False,
        "report_memory_every_s": 0.0, "gpu_label": "H100", "gpu_memory_gib_hint": 80}))
    profile = json.loads((APP / "profiles" / (name + ".json")).read_text())
    switches = {
        "cache_garment_latents": flag(environ, "CACHE_GARMENT_LATENTS", True),
        "noop_pipeline_profile": flag(environ, "NOOP_PIPELINE_PROFILE", True),
    }
    env = dict(environ, FLUXRT_DIR=str(fluxrt), V2_H100_PROFILE=name,
        V2_B200_SWITCHES=json.dumps(switches),
        LOWER_GPU_EXPERIMENT_CONFIG=str(offload), LOWER_GPU_STATUS_LOG=str(cache / "memory.jsonl"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        PYTHONPATH=os.pathsep.join([str(APP), str(APP / "v2_baseline"), str(fluxrt / "src")]),
        PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "8")
    argv = [sys.executable, "-u", str(APP / "server_h100.py"), "--port", environ.get("PORT", "7860"),
        "--steps", "2", "--width", "768", "--height", "432", "--tiny-vae",
        "--interp", str(profile["interpolation_exponent"]), "--jpeg-quality", "92", "--send-fps", "20",
        "--pose-mode", pose_mode, "--fade-default", fade,
        "--site", str(APP / "site"), "--pose-model", str(APP / "site/models/pose_landmarker_lite.task")]
    return argv, env


if __name__ == "__main__":
    command, environment = build(dict(os.environ))
    os.execve(command[0], command, environment)
