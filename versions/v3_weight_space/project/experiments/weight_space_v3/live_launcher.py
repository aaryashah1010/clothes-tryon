"""V3 live webcam launcher (container-only). Mirrors the inherited V2 launcher
read-only, adds: fynd-tryon-v3-* app guard, V3 config + V2 reference, Stage-1
derivative applied to the transformer BEFORE compile via a V3 subclass of the
V2 subprocess runtime, and unchanged production LIVE_ARGS.

Phone/desktop auth: the unchanged live_server.py authenticates with the
``t=`` query token (TRYON_TOKEN); the recorded built site resolves assets
relative to the page, so the share link shape is
``https://<workspace>--<app>-live.<region>.modal.run/?t=<token>`` (desktop) and
the same host for portrait with --width 432 --height 768. The phone portal
(cloud_modal/experiment_phone_portal.py) must mount the SAME site and token.

``describe()`` is import-safe; ``main()`` refuses to run outside a container.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

from .config import ExperimentConfig
from .runner import V2_REFERENCE, load_v2_reference

HERE = Path(__file__).resolve().parent
APP_PREFIX = "fynd-tryon-v3-"
PRODUCTION_LIVE_ARGS = "--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width 768 --height 432"
PORTRAIT_LIVE_ARGS = "--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width 432 --height 768"


def validate_env(env: dict) -> dict:
    app = env.get("APP_NAME", "")
    if not app.startswith(APP_PREFIX):
        raise ValueError(f"APP_NAME must start with {APP_PREFIX!r}; refusing {app!r}")
    if not env.get("TRYON_TOKEN"):
        raise ValueError("TRYON_TOKEN must be set (never printed)")
    cfg = ExperimentConfig.read(env.get("V3_EXPERIMENT_CONFIG") or (HERE / "experiment.json"))
    v2 = load_v2_reference(env.get("V3_V2_REFERENCE") or V2_REFERENCE)
    derivative = env.get("V3_DERIVATIVE")
    if cfg.mode == "wsp_candidate" and not derivative:
        raise ValueError("wsp_candidate live run requires V3_DERIVATIVE (Stage-1 bundle)")
    if cfg.mode == "baseline_v2" and derivative:
        raise ValueError("baseline_v2 must not receive a derivative")
    if cfg.mode == "quantized_candidate":
        raise ValueError("quantized_candidate has no live path at the pinned FluxRT revision")
    live_args = env.get("LIVE_ARGS", PRODUCTION_LIVE_ARGS)
    if live_args not in (PRODUCTION_LIVE_ARGS, PORTRAIT_LIVE_ARGS):
        raise ValueError("LIVE_ARGS must be the production landscape or portrait string; quality changes are refused")
    overrides = json.loads(env.get("FLUX_OVERRIDES", "{}") or "{}")
    overrides.setdefault("enable_spatial_cache", False)
    overrides.setdefault("reference_image_resolution", {"width": 512, "height": 512})
    if overrides.get("enable_int8_quantization"):
        raise ValueError("int8 is not part of the V3 live comparison")
    return {"app": app, "mode": cfg.mode, "v2_reference": v2, "derivative": derivative, "live_args": live_args, "overrides": overrides}


def describe(env=None) -> dict:
    env = dict(os.environ if env is None else env)
    d = validate_env(env)
    d.pop("overrides", None)
    return {**d, "share_link_shape": "https://<workspace>--<app>-live.<region>.modal.run/?t=<TRYON_TOKEN>",
            "assets": "document-relative; served by live_server --site; phone portal must mount the same built site",
            "cloud_called": False}


def install_v3_runtime(derivative: str | None):
    """Subclass the inherited V2 subprocess runtime so the derivative is applied
    after load_models and before FluxRT compiles the transformer."""
    from experiments.lower_gpu import runtime as v2rt
    from .runner import apply_derivative

    class V3LiveInference(v2rt.LowerGpuInference):
        def load_models(self):
            super().load_models()
            if derivative:
                apply_derivative(self, Path(derivative), lambda ev, **kw: None)

    v2rt.LowerGpuInference = V3LiveInference
    v2rt.install()


def main():
    d = validate_env(dict(os.environ))
    os.environ["FLUX_OVERRIDES"] = json.dumps(d["overrides"])
    # V2 reference config feeds the inherited runtime through its documented env var
    tmp = HERE / "artifacts" / "live_v2_reference.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(d["v2_reference"]), encoding="utf-8")
    os.environ["LOWER_GPU_EXPERIMENT_CONFIG"] = str(tmp)
    install_v3_runtime(d["derivative"])
    root = HERE.parents[1]
    launch = root / "cloud_modal" / "launch_live.py"
    if not launch.is_file() or not Path("/app/live_server.py").is_file():
        raise ValueError("Live launch is container-only; use runner.py for saved photos")
    extra = sys.argv[1:]
    if len(extra) % 2 or any(extra[i] not in ("--site", "--pose-model") for i in range(0, len(extra), 2)):
        raise ValueError("Only --site PATH and --pose-model PATH may be added")
    sys.argv = [str(launch), *d["live_args"].split(), *extra]
    runpy.run_path(str(launch), run_name="__main__")


if __name__ == "__main__":
    main()
