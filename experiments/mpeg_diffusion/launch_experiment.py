"""Separate live launcher for a future explicitly approved, bounded GPU trial.

Does not deploy or allocate a GPU. It starts the existing server in an already
provisioned experimental container. Normal deployments never import this file.
"""

import json
import os
import runpy
import sys
from pathlib import Path

from .config import ExperimentConfig
from .manage import check_source


def main():
    app = os.environ.get("APP_NAME", "")
    if not app.startswith("fynd-tryon-mpeg-"):
        raise ValueError("Use a separate fynd-tryon-mpeg-* app; production app names are refused")
    config_path = os.environ.get("MPEG_EXPERIMENT_CONFIG")
    if not config_path:
        raise ValueError("Set MPEG_EXPERIMENT_CONFIG explicitly")
    config = ExperimentConfig.read(config_path)
    if config.mode == "mixed":
        config.require_maps()
    source = Path(os.environ.get("FLUXRT_DIR", "")).resolve()
    check_source(source)
    sys.path.insert(0, str(source / "src"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    overrides = json.loads(os.environ.get("FLUX_OVERRIDES", "{}"))
    overrides.update({
        "compile_models": False, "enable_spatial_cache": False,
        "enable_int8_quantization": False, "enable_flow_upscaler": False,
        "use_lora": False, "default_seed": config.seed,
        "reference_image_resolution": {"width": config.reference_width, "height": config.reference_height},
    })
    os.environ["FLUX_OVERRIDES"] = json.dumps(overrides)
    from .runtime import install
    install()
    # Existing compression/config shim and protected server run unchanged.
    root = Path(__file__).resolve().parents[2]
    launch = root / "cloud_modal" / "launch_live.py"
    if not launch.is_file() or not Path("/app/live_server.py").is_file():
        raise ValueError("Live launch is container-only; use run.py for offline frames")
    flags = ["--steps", str(config.steps), "--width", str(config.width), "--height", str(config.height),
             "--interp", "2", "--jpeg-quality", "92", "--send-fps", "20"]
    if config.tiny_vae:
        flags.append("--tiny-vae")
    # Additional arguments may supply --site and --pose-model only.
    extra = sys.argv[1:]
    if len(extra) % 2 or any(extra[i] not in ("--site", "--pose-model") for i in range(0, len(extra), 2)):
        raise ValueError("Only --site PATH and --pose-model PATH may be added")
    sys.argv = [str(launch), *flags, *extra]
    runpy.run_path(str(launch), run_name="__main__")


if __name__ == "__main__":
    main()
