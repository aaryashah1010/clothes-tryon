"""Free local CLI for the V3 depth-prune experiment.

Nothing here allocates a GPU, contacts Modal, downloads anything or makes a
paid request. ``inspect`` and ``simulate`` read local checkpoint headers only.

  python -m experiments.weight_space_v3.depth_manage describe
  python -m experiments.weight_space_v3.depth_manage fixtures
  python -m experiments.weight_space_v3.depth_manage inspect --models-root /models
  python -m experiments.weight_space_v3.depth_manage simulate --models-root /models --k 5
  python -m experiments.weight_space_v3.depth_manage arithmetic
  python -m experiments.weight_space_v3.depth_manage syntax
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from .depth import candidate_indices, inspect_stack
from .depth_config import DepthExperimentConfig
from .depth_runner import MODEL_NAME, load_fixtures
from .safetensors_io import collect_sources

HERE = Path(__file__).resolve().parent
DEPTH_MODULES = ("safetensors_io.py", "depth_config.py", "depth.py", "image_metrics.py",
                 "sensitivity.py", "depth_runner.py", "depth_report.py", "depth_manage.py")


def transformer_dir(models_root) -> Path:
    return Path(models_root) / MODEL_NAME / "transformer"


def cmd_inspect(models_root, cfg):
    tdir = transformer_dir(models_root)
    files = sorted(tdir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors under {tdir} (run this where the model store is mounted)")
    info = inspect_stack(collect_sources(files), cfg.depth.stack)
    cands = candidate_indices(info["count"], cfg.depth)
    print(json.dumps({
        "transformer_dir": str(tdir),
        "checkpoint_params": info["checkpoint_params"],
        "checkpoint_bytes": info["checkpoint_bytes"],
        "stack": info["stack"], "blocks": info["count"],
        "params_per_block": info["block_params"], "bytes_per_block": info["block_bytes"],
        "tensors_per_block": info["tensors_per_block"],
        "stack_share_of_params": info["stack_params"] / info["checkpoint_params"],
        "candidate_blocks": cands,
        "protected_blocks": sorted(set(range(info["count"])) - set(cands)),
        "gpu_requested": False,
    }, indent=2))


def arithmetic(cfg, block_params=122_683_648, total_params=3_875_544_576, bytes_per_param=2):
    """What each k buys, from the published FLUX.2-klein-4B architecture.

    Defaults are derived from the transformer config (inner_dim 3072,
    mlp_ratio 3.0, mlp_mult_factor 2, 20 single blocks) and match the real
    checkpoint inventory recorded in reports/STAGE1_20261130.json. ``inspect``
    recomputes them from the actual file when the model store is available.
    """
    rows = []
    for k in cfg.depth.staircase:
        p = k * block_params
        rows.append({"k": k, "params_removed": p, "param_reduction": p / total_params,
                     "bytes_removed": p * bytes_per_param,
                     "mib_removed": round(p * bytes_per_param / 2 ** 20, 1),
                     "meets_min_target": p / total_params >= cfg.acceptance.min_storage_reduction,
                     "meets_stretch_target": p / total_params >= cfg.acceptance.stretch_storage_reduction})
    return {"assumed_block_params": block_params, "assumed_total_params": total_params,
            "bytes_per_param": bytes_per_param, "rows": rows,
            "note": "storage/param arithmetic only; it says nothing about image quality or speed"}


def cmd_simulate(models_root, cfg, k: int):
    """Show exactly which tensors a k-block removal would drop. No writes."""
    tdir = transformer_dir(models_root)
    files = sorted(tdir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors under {tdir}")
    sources = collect_sources(files)
    info = inspect_stack(sources, cfg.depth.stack)
    cands = candidate_indices(info["count"], cfg.depth)
    pretend = cands[:k]
    dropped = [n for i in pretend for n in info["per_block"][i]["tensors"]]
    print(json.dumps({
        "note": "SIMULATION with an arbitrary index choice; the real selection needs measured sensitivity",
        "k": k, "would_remove_blocks": pretend, "would_drop_tensors": dropped,
        "params_removed": sum(info["per_block"][i]["params"] for i in pretend),
        "bytes_removed": sum(info["per_block"][i]["bytes"] for i in pretend),
        "resulting_blocks": info["count"] - len(pretend),
        "files_written": 0,
    }, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("describe", "fixtures", "inspect", "simulate", "arithmetic", "syntax"))
    p.add_argument("--config", type=Path, default=HERE / "depth_experiment.json")
    p.add_argument("--models-root", default="/models")
    p.add_argument("--k", type=int, default=5)
    a = p.parse_args(argv)
    if a.action == "syntax":
        for name in DEPTH_MODULES:
            ast.parse((HERE / name).read_text(encoding="utf-8"), filename=name)
        print(f"Parsed {len(DEPTH_MODULES)} depth-experiment modules; nothing executed.")
        return 0
    cfg = DepthExperimentConfig.read(a.config)
    if a.action == "describe":
        print(json.dumps({"identity": cfg.identity(), "fingerprint": cfg.fingerprint(),
                          "describe": cfg.describe(), "gpu_requested": False}, indent=2))
    elif a.action == "fixtures":
        fx = load_fixtures(HERE / cfg.fixtures_manifest)
        print(json.dumps({"root": fx["root"], "known_gap": fx["known_gap"],
                          "calibration": [{"label": q["label"], "covers": q["covers"]} for q in fx["calibration"]],
                          "validation": [{"label": q["label"], "covers": q["covers"]} for q in fx["validation"]]},
                         indent=2))
    elif a.action == "arithmetic":
        print(json.dumps(arithmetic(cfg), indent=2))
    elif a.action == "inspect":
        cmd_inspect(a.models_root, cfg)
    else:
        cmd_simulate(a.models_root, cfg, a.k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
