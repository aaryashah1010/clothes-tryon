"""Paired FINAL-split report and acceptance decision for V3 experiment 3.

Fail-closed: incomparable runs, a candidate that is not the frozen spec, a
missing seed-variation reference or missing images raise instead of
producing a number. Thresholds come from ``WspAcceptance`` (fixed before the
run). The outcome is at best ``accept_pending_human_review``; only a filled
human review (``finalize_review``) can turn that into an accepted model.
"""

from __future__ import annotations

import numpy as np

from .depth_report import IncomparableReportsError, compare_galleries, default_image_loader, validate
from .wsp_config import EXPERIMENT_ID, REVIEW_ATTRIBUTES

REQUIRED_IDENTITY = ("fixed_quality", "seed", "fixture_hashes", "device", "precision")
VERDICTS = ("same", "better", "worse", "unsure")


def _g(d, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def check_comparable(base: dict, cand: dict, cfg, frozen: dict) -> None:
    validate(base, "baseline")
    validate(cand, "candidate")
    for rep, label in ((base, "baseline"), (cand, "candidate")):
        if rep.get("experiment_id") != EXPERIMENT_ID:
            raise IncomparableReportsError(f"{label}: not a {EXPERIMENT_ID} bench report")
        if rep.get("protocol_fingerprint") != cfg.protocol_fingerprint():
            raise IncomparableReportsError(f"{label}: bench ran under a different pre-registered protocol")
    if frozen.get("protocol_fingerprint") != cfg.protocol_fingerprint():
        raise IncomparableReportsError("frozen spec was selected under a different pre-registered protocol")
    for k in REQUIRED_IDENTITY:
        if base["config_identity"].get(k) != cand["config_identity"].get(k):
            raise IncomparableReportsError(f"config_identity.{k} differs between the two runs")
    if base.get("fluxrt_revision") != cand.get("fluxrt_revision"):
        raise IncomparableReportsError("fluxrt_revision differs")
    if {p["pair"] for p in base["pairs"]} != {p["pair"] for p in cand["pairs"]}:
        raise IncomparableReportsError("pair sets differ")
    if _g(base, "checkpoint", "config", "_v3_experiment"):
        raise IncomparableReportsError("the baseline run used a V3 derivative, not the original checkpoint")
    if _g(cand, "checkpoint", "config", "_v3_spec_digest") != frozen.get("spec_digest"):
        raise IncomparableReportsError("candidate checkpoint was not built from the frozen spec")
    if not _g(cand, "checkpoint", "params", default=0) < _g(base, "checkpoint", "params", default=0):
        raise IncomparableReportsError("candidate is not smaller than the baseline")


def paired_width_report(base: dict, cand: dict, cfg, frozen: dict, *, image_loader=default_image_loader) -> dict:
    check_comparable(base, cand, cfg, frozen)
    acc = cfg.acceptance
    seed_pp = _g(base, "seed_variation_validation", "per_pair")
    if not isinstance(seed_pp, dict) or not seed_pp:
        raise IncomparableReportsError("baseline bench has no seed-variation reference on the final pairs")
    gallery = compare_galleries(base, cand, image_loader=image_loader)
    if gallery["missing"]:
        raise IncomparableReportsError(f"missing paired images for {gallery['missing']}")

    def ratios(key):
        out = {}
        for label, m in gallery["per_pair"].items():
            ref = _g(seed_pp, label, key)
            if not isinstance(ref, (int, float)) or ref <= 0:
                raise IncomparableReportsError(f"no positive seed reference {key} for {label}")
            out[label] = m[key] / ref
        return out

    full, garment, bg = ratios("rmse_full"), ratios("rmse_garment_band"), ratios("rmse_background")
    grad = {k: m["gradient_structure_corr"] for k, m in gallery["per_pair"].items()}

    b_t, c_t = _g(base, "checkpoint", "serialized_bytes"), _g(cand, "checkpoint", "serialized_bytes")
    b_p, c_p = _g(base, "checkpoint", "params"), _g(cand, "checkpoint", "params")
    b_full = _g(base, "pipeline_storage", "total_bytes")
    c_full = _g(cand, "pipeline_storage", "total_bytes")
    b_fps, c_fps = _g(base, "fps", "generated_fps_median"), _g(cand, "fps", "generated_fps_median")
    b_alloc = _g(base, "memory_peaks", "overall", "max_allocated_mib")
    c_alloc = _g(cand, "memory_peaks", "overall", "max_allocated_mib")
    t_red = 1 - c_t / b_t
    fps_reg = 1 - c_fps / b_fps

    def chk(value, limit, higher=False):
        return {"value": value, "limit": limit, "pass": bool(value >= limit if higher else value <= limit)}

    checks = {
        "transformer_storage_reduction": chk(t_red, acc.min_storage_reduction, higher=True),
        "generated_fps_not_worse": chk(fps_reg, acc.max_generated_fps_regression),
        "peak_vram_reduction_mib": chk(b_alloc - c_alloc, acc.min_peak_vram_reduction_mib, higher=True),
        "mean_full_vs_seed": chk(float(np.mean(list(full.values()))), acc.max_mean_full_vs_seed),
        "worst_full_vs_seed": chk(float(max(full.values())), acc.max_worst_full_vs_seed),
        "worst_garment_vs_seed": chk(float(max(garment.values())), acc.max_worst_garment_vs_seed),
        "worst_background_vs_seed": chk(float(max(bg.values())), acc.max_worst_background_vs_seed),
        "worst_gradient_structure_corr": chk(float(min(grad.values())), acc.min_worst_gradient_structure_corr,
                                             higher=True),
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    return {
        "experiment_id": EXPERIMENT_ID, "fluxrt_revision": base.get("fluxrt_revision"),
        "device": _g(base, "config_identity", "device"), "comparable": True,
        "spec_digest": frozen.get("spec_digest"), "hidden_after": _g(frozen, "spec", "hidden_after"),
        "storage": {
            "transformer_only": {"serialized_bytes": {"baseline": b_t, "candidate": c_t, "reduction": t_red},
                                 "params": {"baseline": b_p, "candidate": c_p, "reduction": 1 - c_p / b_p}},
            "full_model": {"baseline_bytes": b_full, "candidate_bytes": c_full,
                           "reduction": (1 - c_full / b_full) if b_full and c_full else None,
                           "components": {"baseline": _g(base, "pipeline_storage", "per_component_bytes"),
                                          "candidate": _g(cand, "pipeline_storage", "per_component_bytes")},
                           "note": "transformer + text encoder + VAE + tiny VAE + RIFE on disk; only the transformer changes"},
        },
        "speed": {"generated_fps_median": {"baseline": b_fps, "candidate": c_fps, "regression": fps_reg},
                  "frame_ms_p50": {"baseline": _g(base, "fps", "generated_frame_ms_p50"),
                                   "candidate": _g(cand, "fps", "generated_frame_ms_p50")},
                  "frame_ms_p95": {"baseline": _g(base, "fps", "generated_frame_ms_p95"),
                                   "candidate": _g(cand, "fps", "generated_frame_ms_p95")},
                  "note": "generated frames only; not interpolated, received or displayed FPS"},
        "memory": {"overall_max_allocated_mib": {"baseline": b_alloc, "candidate": c_alloc},
                   "overall_max_reserved_mib": {"baseline": _g(base, "memory_peaks", "overall", "max_reserved_mib"),
                                                "candidate": _g(cand, "memory_peaks", "overall", "max_reserved_mib")},
                   "per_phase": {k: {"baseline": _g(base, "memory_peaks", k, "max_allocated_mib"),
                                     "candidate": _g(cand, "memory_peaks", k, "max_allocated_mib")}
                                 for k in ("load_and_compile_peak", "initial_prompt_peak", "warmup_peak",
                                           "prompt_switch_peak", "steady_state_peak")},
                   "note": "reported separately from storage; the text encoder and activations are unchanged"},
        "image_ratios_vs_seed_band": {"full": full, "garment_band": garment, "background": bg,
                                      "gradient_structure_corr": grad},
        "gallery": gallery,
        "acceptance_checks": checks,
        "decision": {
            "accept_pending_human_review": not failed, "failed_checks": failed,
            "human_review_required": True, "human_review_status": "not_done",
            "statement": ("All pre-registered numeric checks passed on the final split. NOT accepted until a person "
                          "has filled human_review.json for every pair and attribute with no 'worse' or 'unsure'."
                          if not failed else f"Rejected on {failed}. Thresholds are fixed; record and stop."),
        },
        "caveats": [
            "Image metrics are diagnostics; garment fidelity is decided by the human paired review.",
            "Final split: persons B and E unseen during selection; person D appears in development (unseen photo).",
            "All subjects are male; female subjects are untested.",
            "Saved photos only: no webcam, motion or temporal-stability evidence.",
        ],
    }


def review_template(report: dict) -> dict:
    pairs = sorted(report["gallery"]["per_pair"])
    return {"instructions": ("For every pair, open baseline/paired_outputs/<pair>.png, candidate/paired_outputs/"
                             "<pair>.png and the re-seeded baseline reference side by side. For each attribute "
                             f"write one of {list(VERDICTS)} comparing CANDIDATE to BASELINE."),
            "reviewer": "", "date": "", "spec_digest": report["spec_digest"],
            "pairs": {p: {a: None for a in REVIEW_ATTRIBUTES} for p in pairs}}


def finalize_review(report: dict, review: dict) -> dict:
    if review.get("spec_digest") != report.get("spec_digest"):
        raise IncomparableReportsError("review is for a different candidate")
    if not str(review.get("reviewer", "")).strip():
        raise IncomparableReportsError("review must name the reviewer")
    problems = []
    for pair in report["gallery"]["per_pair"]:
        for attr in REVIEW_ATTRIBUTES:
            v = _g(review, "pairs", pair, attr)
            if v not in VERDICTS:
                problems.append(f"{pair}/{attr}: missing verdict")
            elif v in ("worse", "unsure"):
                problems.append(f"{pair}/{attr}: {v}")
    numeric = report["decision"]["accept_pending_human_review"]
    accepted = numeric and not problems
    return {"accepted": accepted, "numeric_checks_passed": numeric, "review_problems": problems,
            "reviewer": review.get("reviewer"), "spec_digest": report["spec_digest"],
            "statement": ("Accepted for the reviewed final inputs only; not a claim about all users, webcam motion "
                          "or women subjects." if accepted else "Not accepted.")}
