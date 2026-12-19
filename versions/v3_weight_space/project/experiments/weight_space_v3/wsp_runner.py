"""Orchestrator for V3 experiment 3 (WSP SwiGLU width edit).

Phases, in order, inside ONE bounded GPU session (``cloud_adapter``):

  session  (GPU, uncompiled)  observations, then the programmer's request loop
                              on DEVELOPMENT pairs only; ends frozen (0),
                              rejected (3) or timed out (5). Later phases
                              run only after exit 0.
  build    (CPU, no model)    frozen spec -> physically narrower checkpoint;
                              refuses below the declared storage target.
  bench    (GPU, compiled)    FINAL pairs, baseline then candidate, each in a
                              fresh process; the candidate process loads only
                              the narrow checkpoint.
  report   (CPU)              paired report + human review template.
  review   (local)            apply a filled human review -> final decision.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import FLUXRT_REVISION, NAMESPACE
from .paths import confine
from .wsp_config import EXPERIMENT_ID, WspExperimentConfig
from .wsp_width import (WidthEditError, WidthEditSpec, build_width_model_root, rollback_instructions,
                        verify_width_transformer)

HERE = Path(__file__).resolve().parent
MODEL_NAME = "FLUX.2-klein-4B"
SIBLING_MODEL_DIRS = ("taef2", "RIFE-safetensors")


def pipeline_storage(models_root) -> dict:
    """On-disk bytes of every weight file the live pipeline loads."""
    root = Path(models_root)
    comps = {"transformer": root / MODEL_NAME / "transformer", "text_encoder": root / MODEL_NAME / "text_encoder",
             "vae": root / MODEL_NAME / "vae", "taef2": root / "taef2", "rife": root / "RIFE-safetensors"}
    per = {}
    for name, d in comps.items():
        if d.exists():
            per[name] = sum(f.stat().st_size for f in d.rglob("*")
                            if f.is_file() and f.suffix in (".safetensors", ".bin", ".pth", ".pt"))
    return {"per_component_bytes": per, "total_bytes": sum(per.values()) if per else None,
            "note": "file sizes on disk, symlinks followed"}


def phase_build(cfg: WspExperimentConfig, frozen_path, out_dir, models_root, *, log=print) -> dict:
    out_dir = confine(out_dir)
    frozen = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    if frozen.get("protocol_fingerprint") != cfg.protocol_fingerprint():
        raise WidthEditError("frozen spec was selected under a different pre-registered protocol")
    spec = WidthEditSpec.from_dict(frozen["spec"])
    if spec.digest() != frozen.get("spec_digest"):
        raise WidthEditError("frozen spec digest does not match its content")
    base_models, cand_models = Path(models_root), out_dir / "candidate_models"
    cand_models.mkdir(parents=True, exist_ok=True)
    prov = build_width_model_root(base_models / MODEL_NAME, cand_models / MODEL_NAME, spec, cfg.limits,
                                  min_storage_reduction=cfg.acceptance.min_storage_reduction,
                                  extra_provenance={"protocol_fingerprint": cfg.protocol_fingerprint()})
    links = {}
    for name in SIBLING_MODEL_DIRS:
        src, dst = base_models / name, cand_models / name
        if not src.exists() or dst.exists() or dst.is_symlink():
            links[name] = "missing" if not src.exists() else "already present"
            continue
        try:
            dst.symlink_to(src, target_is_directory=True)
            links[name] = "symlink"
        except (OSError, NotImplementedError) as e:
            links[name] = f"link failed: {e}"
    verify = verify_width_transformer(cand_models / MODEL_NAME / "transformer", expect_spec_digest=spec.digest())
    result = {"namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "phase": "build",
              "candidate_models_root": str(cand_models), "spec_digest": spec.digest(),
              "provenance": prov, "sibling_model_dirs": links, "verification": verify,
              "rollback": rollback_instructions(cand_models / MODEL_NAME),
              "weights_changed": True, "base_checkpoint_written": False}
    (out_dir / "build_report.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    log(f"[build] hidden {verify['hidden']} params {verify['params']} reduction {verify['reduction']}")
    return result


def phase_bench(cfg: WspExperimentConfig, label: str, out_dir, models_root, *, fixtures=None,
                inference_factory=None, bench=None, log=print) -> dict:
    """The depth experiment's compiled bench on the FINAL split, tagged for this experiment."""
    from .depth_runner import default_inference_factory, load_fixtures
    from .depth_runner import phase_bench as depth_phase_bench
    if label not in ("baseline", "candidate"):
        raise ValueError("label must be baseline or candidate")
    fixtures = fixtures or load_fixtures(HERE / cfg.fixtures_manifest)
    mode_cfg = cfg.with_mode("baseline" if label == "baseline" else "wsp_candidate")
    rep = depth_phase_bench(mode_cfg, label, out_dir, models_root, fixtures=fixtures,
                            inference_factory=inference_factory or default_inference_factory, bench=bench, log=log)
    rep["experiment_id"] = EXPERIMENT_ID
    rep["protocol_fingerprint"] = cfg.protocol_fingerprint()
    rep["split"] = "final"
    rep["pipeline_storage"] = pipeline_storage(models_root)
    (confine(out_dir) / "bench_report.json").write_text(json.dumps(rep, indent=2, default=str) + "\n",
                                                        encoding="utf-8")
    return rep


def phase_report(cfg, baseline_path, candidate_path, frozen_path, out_dir) -> dict:
    from .wsp_report import paired_width_report, review_template
    out_dir = confine(out_dir)
    rep = paired_width_report(json.loads(Path(baseline_path).read_text(encoding="utf-8")),
                              json.loads(Path(candidate_path).read_text(encoding="utf-8")), cfg,
                              json.loads(Path(frozen_path).read_text(encoding="utf-8")))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_width_report.json").write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
    (out_dir / "human_review_template.json").write_text(json.dumps(review_template(rep), indent=2) + "\n",
                                                        encoding="utf-8")
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("session", "build", "bench", "report", "review"))
    p.add_argument("--config", type=Path, default=HERE / "wsp_experiment.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models-root", default="/models")
    p.add_argument("--session-s", type=float, default=3600)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--label", default="baseline")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--review", type=Path)
    a = p.parse_args(argv)
    out = confine(a.output)
    cfg = WspExperimentConfig.read(a.config)
    if a.phase == "session":
        from .cloud_adapter import RESULTS_VOLUME
        from .wsp_session import modal_volume_hooks, run_session
        hooks = modal_volume_hooks(RESULTS_VOLUME) if os.environ.get("MODAL_TASK_ID") else (lambda: None, lambda: None)
        return run_session(cfg, out, a.models_root, session_s=a.session_s, hooks=hooks)
    if a.phase == "build":
        if not a.frozen:
            p.error("--frozen is required for build")
        r = phase_build(cfg, a.frozen, out, a.models_root)
        print(json.dumps({"candidate_models_root": r["candidate_models_root"],
                          "reduction": r["verification"]["reduction"]}, indent=2))
        return 0
    if a.phase == "bench":
        r = phase_bench(cfg, a.label, out, a.models_root)
        print(json.dumps({"label": a.label, "fps": r["fps"]["generated_fps_median"],
                          "params": r["checkpoint"].get("params")}, indent=2))
        return 0
    if a.phase == "report":
        if not (a.baseline and a.candidate and a.frozen):
            p.error("--baseline, --candidate and --frozen are required for report")
        rep = phase_report(cfg, a.baseline, a.candidate, a.frozen, out)
        print(json.dumps(rep["decision"], indent=2))
        return 0 if rep["decision"]["accept_pending_human_review"] else 3
    from .wsp_report import finalize_review
    if not (a.report and a.review):
        p.error("--report and --review are required for review")
    final = finalize_review(json.loads(a.report.read_text(encoding="utf-8")),
                            json.loads(a.review.read_text(encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_decision.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))
    return 0 if final["accepted"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
