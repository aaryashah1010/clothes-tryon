"""V3 local CLI. No torch/Modal/GPU/network at import or in describe/audit/report.

  python -m experiments.weight_space_v3.manage describe
  python -m experiments.weight_space_v3.manage audit-quant
  python -m experiments.weight_space_v3.manage inventory --models-root /models
  python -m experiments.weight_space_v3.manage propose --weights w.npz [--out bundle_dir]
  python -m experiments.weight_space_v3.manage syntax
  python -m experiments.weight_space_v3.manage report --baseline A.json --candidate B.json [--out r.json]
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from .config import ExperimentConfig

HERE = Path(__file__).resolve().parent


def cmd_describe(cfg):
    print(json.dumps({"identity": cfg.identity(), "fingerprint": cfg.fingerprint(),
                      "describe": cfg.describe(), "gpu_requested": False}, indent=2))


def cmd_audit_quant(cfg):
    from .quant import AUDIT, audit
    print(json.dumps({"requested": audit(cfg.quantized.format), "all": AUDIT}, indent=2))


def cmd_inventory(models_root):
    from .inventory import inventory_dir
    print(json.dumps(inventory_dir(models_root), indent=2))


V3_ROOT = HERE.parents[1]  # versions/v3_weight_space/project


def confine_to_v3(path: Path) -> Path:
    from .paths import confine
    return confine(path)


def cmd_propose(cfg, weights_path, out):
    import numpy as np
    if cfg.mode != "wsp_candidate":
        raise SystemExit(f"mode={cfg.mode!r}: edit operations are refused; set mode=wsp_candidate to propose/apply")
    if out:
        out = confine_to_v3(out)
    from .serialize import save_bundle
    from .wsp import apply_numpy, build_provenance, checkpoint_identity, propose_with_rejections, tensor_sha256
    with np.load(weights_path, allow_pickle=False) as z:
        named = {k: z[k] for k in z.files}
    weights = {k: v for k, v in named.items() if k.endswith(".weight")}
    biases = {k: v for k, v in named.items() if k.endswith(".bias")}
    props, rejs = propose_with_rejections(weights, cfg.wsp, biases=biases)
    ident = checkpoint_identity(weights, biases)
    result = {"base_identity": ident, "proposals": [p.to_dict() for p in props], "rejections": rejs,
              "outcome": "edit_proposed" if props else "rejected_no_defensible_edit"}
    if props and out:
        factors = apply_numpy(weights, props, base_identity=ident, biases=biases)
        prov = build_provenance(props, base_identity=ident,
                                base_sha256_by_name={p.name: tensor_sha256(weights[p.name + ".weight"]) for p in props})
        originals = {}
        for p in props:
            originals[p.name + ".weight"] = weights[p.name + ".weight"]
            if p.has_bias:
                originals[p.name + ".bias"] = biases[p.name + ".bias"]
        save_bundle(out, factors, prov, originals)
        result["bundle"] = str(out)
    print(json.dumps(result, indent=2, default=str))


def cmd_report(baseline, candidate, out):
    from .report import paired_report
    rep = paired_report(json.loads(Path(baseline).read_text(encoding="utf-8")),
                        json.loads(Path(candidate).read_text(encoding="utf-8")))
    text = json.dumps(rep, indent=2)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("describe", "audit-quant", "inventory", "propose", "syntax", "report", "plan-stage1", "plan-stage2"))
    p.add_argument("--run-id", default="dev")
    p.add_argument("--gpu", default="H100")
    p.add_argument("--config", type=Path, default=HERE / "experiment.json")
    p.add_argument("--models-root", default="/models")
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    a = p.parse_args()
    if a.action == "syntax":
        files = sorted(HERE.glob("*.py"))
        for f in files:
            ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        print(f"Parsed {len(files)} files; nothing executed.")
        return
    if a.action.startswith("plan-"):
        from .operator import plan
        st = "stage1_cpu_analysis" if a.action.endswith("1") else "stage2_gpu_pair"
        pl = plan(st, run_id=a.run_id, workspace="gamingsamarth", region="ap-south", gpu=None if st.startswith("stage1") else a.gpu,
                  cpu=8 if st.startswith("stage1") else 4, memory_gib=32, allocation_timeout_s=600 if st.startswith("stage1") else 900,
                  deadline_s=1500 if st.startswith("stage1") else 2700)
        print(json.dumps({**pl.to_dict(), "cloud_called": False}, indent=2)); return
    cfg = ExperimentConfig.read(a.config)
    if a.action == "describe":
        cmd_describe(cfg)
    elif a.action == "audit-quant":
        cmd_audit_quant(cfg)
    elif a.action == "inventory":
        cmd_inventory(a.models_root)
    elif a.action == "propose":
        if not a.weights:
            p.error("--weights is required")
        cmd_propose(cfg, a.weights, a.out)
    elif a.action == "syntax":
        files = sorted(HERE.glob("*.py"))
        for f in files:
            ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        print(f"Parsed {len(files)} files; nothing executed.")
    else:
        if not (a.baseline and a.candidate):
            p.error("--baseline and --candidate required")
        cmd_report(a.baseline, a.candidate, a.out)


if __name__ == "__main__":
    main()
