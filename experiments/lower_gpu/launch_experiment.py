"""Separate live launcher for a future explicitly approved, bounded GPU trial.

Does not deploy or allocate a GPU. It starts the existing server in an already
provisioned experimental container. Normal deployments never import this file.
Refuses production app names so a misconfigured deploy cannot overwrite the
B200 live app with this experiment.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

from .config import ExperimentConfig


def main():
    app = os.environ.get("APP_NAME", "")
    if not app.startswith("fynd-tryon-lowgpu-"):
        raise ValueError(
            "Use a separate fynd-tryon-lowgpu-* app; production app names are refused"
        )
    config_path = os.environ.get("LOWER_GPU_EXPERIMENT_CONFIG")
    if not config_path:
        raise ValueError("Set LOWER_GPU_EXPERIMENT_CONFIG explicitly")
    config = ExperimentConfig.read(config_path)
    # Spatial cache off and tiny VAE on remain the production defaults; the
    # experiment does not touch them so the comparison stays fair.
    overrides = json.loads(os.environ.get("FLUX_OVERRIDES", "{}") or "{}")
    overrides.setdefault("enable_spatial_cache", False)
    overrides.setdefault("reference_image_resolution", {"width": 512, "height": 512})
    if config.int8_transformer:
        overrides["enable_int8_quantization"] = True
    os.environ["FLUX_OVERRIDES"] = json.dumps(overrides)
    # Install the subprocess subclass so FluxRT picks it up on spawn.
    from .runtime import install
    install()
    root = Path(__file__).resolve().parents[2]
    launch = root / "cloud_modal" / "launch_live.py"
    if not launch.is_file() or not Path("/app/live_server.py").is_file():
        raise ValueError("Live launch is container-only; use the offline tools for frames")
    # Keep the production LIVE_ARGS defaults unless the operator overrode them.
    flags = os.environ.get(
        "LIVE_ARGS",
        "--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width 768 --height 432",
    ).split()
    extra = sys.argv[1:]
    if len(extra) % 2 or any(
        extra[i] not in ("--site", "--pose-model") for i in range(0, len(extra), 2)
    ):
        raise ValueError("Only --site PATH and --pose-model PATH may be added")
    sys.argv = [str(launch), *flags, *extra]
    runpy.run_path(str(launch), run_name="__main__")


if __name__ == "__main__":
    main()
