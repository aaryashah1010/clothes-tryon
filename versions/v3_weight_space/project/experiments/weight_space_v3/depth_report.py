"""Paired baseline-vs-candidate report and acceptance decision for the
depth-prune experiment.

Fail-closed: if the two runs are not comparable (different fixtures, seed,
device, quality settings or FluxRT revision) the report raises instead of
quietly producing a flattering number. Every acceptance criterion was fixed in
``depth_config.AcceptanceConfig`` before the run; nothing here may relax one.

The decision this module returns is ``accept_pending_human_review``. There is
no code path that marks the candidate accepted outright: the paired gallery
has to be looked at by a person first.
"""

from __future__ import annotations

from pathlib import Path

from .image_metrics import aggregate, compare

REQUIRED_IDENTITY = ("fixed_quality", "seed", "fixture_hashes", "device", "precision")


class IncomparableReportsError(ValueError):
    pass


def _g(d, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _pos(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x > 0


def validate(rep: dict, label: str) -> None:
    if _g(rep, "experiment_id") is None or _g(rep, "phase") != "bench":
        raise IncomparableReportsError(f"{label}: not a depth bench report")
    ident = rep.get("config_identity")
    if not isinstance(ident, dict):
        raise IncomparableReportsError(f"{label}: missing config_identity")
    for k in REQUIRED_IDENTITY:
        if ident.get(k) in (None, "", {}, []):
            raise IncomparableReportsError(f"{label}: config_identity.{k} missing")
    for path in (("checkpoint", "params"), ("checkpoint", "serialized_bytes"),
                 ("fps", "generated_fps_median"), ("memory_peaks", "overall", "max_allocated_mib")):
        if not _pos(_g(rep, *path)):
            raise IncomparableReportsError(f"{label}: {'.'.join(path)} missing/nonpositive")
    if not rep.get("pairs"):
        raise IncomparableReportsError(f"{label}: no pairs")


def check_comparable(base: dict, cand: dict) -> None:
    validate(base, "baseline")
    validate(cand, "candidate")
    bi, ci = base["config_identity"], cand["config_identity"]
    for k in REQUIRED_IDENTITY:
        if bi.get(k) != ci.get(k):
            raise IncomparableReportsError(f"config_identity.{k} differs between the two runs")
    if base.get("fluxrt_revision") != cand.get("fluxrt_revision"):
        raise IncomparableReportsError("fluxrt_revision differs")
    bp = {p["pair"] for p in base["pairs"]}
    cp = {p["pair"] for p in cand["pairs"]}
    if bp != cp:
        raise IncomparableReportsError(f"pair sets differ: only_base={sorted(bp - cp)} only_cand={sorted(cp - bp)}")
    if _g(base, "checkpoint", "single_blocks") == _g(cand, "checkpoint", "single_blocks"):
        raise IncomparableReportsError("both runs used the same block count; the candidate was not the pruned model")


def default_image_loader(path):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def compare_galleries(base: dict, cand: dict, *, image_loader=default_image_loader) -> dict:
    """Per-validation-pair image comparison from the saved PNGs."""
    bp = {p["pair"]: p for p in base["pairs"]}
    per_pair, missing = {}, []
    for p in cand["pairs"]:
        q = bp.get(p["pair"])
        for entry in (p, q):
            if not entry or not entry.get("png") or not Path(entry["png"]).is_file():
                missing.append(p["pair"])
                break
        else:
            per_pair[p["pair"]] = compare(image_loader(q["png"]), image_loader(p["png"]))
    return {"per_pair": per_pair, "aggregate": aggregate(per_pair), "missing": sorted(set(missing))}


def resolve_seed_reference(base: dict, decision: dict) -> tuple:
    """The scale every image delta is judged against.

    Preferred: the baseline bench's own seed-to-seed variation on the held-out
    VALIDATION pairs (same inputs as the gallery). Fallback: the calibration
    band from ``decision.json`` (weaker - different inputs - and flagged). With
    neither, the report refuses instead of silently passing or failing checks.
    """
    sv = _g(base, "seed_variation_validation", "aggregate", default={}) or {}
    if _pos(sv.get("mean_rmse_full")):
        return sv, "baseline_bench_validation_pairs"
    cal = _g(decision, "seed_variation_reference", "aggregate", default={}) or {}
    if _pos(cal.get("mean_rmse_full")):
        return cal, "measure_calibration_pairs"
    raise IncomparableReportsError("no seed-variation reference in the baseline bench or decision.json; "
                                   "the image checks would have no scale")


def check_decision(decision, cand: dict) -> None:
    if not isinstance(decision, dict) or not decision:
        raise IncomparableReportsError("decision.json is required: it carries the selection evidence and the "
                                       "fallback seed-variation reference")
    removed = _g(cand, "checkpoint", "config", "_v3_removed_blocks")
    selected = decision.get("selected_blocks")
    if selected is not None and removed is not None and sorted(selected) != sorted(removed):
        raise IncomparableReportsError(f"candidate removed {removed} but decision.json selected {selected}")


def paired_depth_report(base: dict, cand: dict, cfg, *, decision: dict | None = None,
                        image_loader=default_image_loader) -> dict:
    check_comparable(base, cand)
    check_decision(decision, cand)
    acc = cfg.acceptance
    b_bytes = _g(base, "checkpoint", "serialized_bytes")
    c_bytes = _g(cand, "checkpoint", "serialized_bytes")
    b_params = _g(base, "checkpoint", "params")
    c_params = _g(cand, "checkpoint", "params")
    b_fps = _g(base, "fps", "generated_fps_median")
    c_fps = _g(cand, "fps", "generated_fps_median")
    b_alloc = _g(base, "memory_peaks", "overall", "max_allocated_mib")
    c_alloc = _g(cand, "memory_peaks", "overall", "max_allocated_mib")
    b_load = _g(base, "memory_peaks", "load_and_compile_peak", "max_allocated_mib")
    c_load = _g(cand, "memory_peaks", "load_and_compile_peak", "max_allocated_mib")

    storage_reduction = 1 - c_bytes / b_bytes
    param_reduction = 1 - c_params / b_params
    fps_regression = 1 - c_fps / b_fps
    vram_reduction_mib = b_alloc - c_alloc

    gallery = compare_galleries(base, cand, image_loader=image_loader)
    seed_agg, seed_source = resolve_seed_reference(base, decision)
    agg = gallery["aggregate"]

    def band(metric_key, limit):
        a, b = agg.get(metric_key), seed_agg.get(metric_key)
        if not _pos(b) or not isinstance(a, (int, float)):
            return {"value": a, "seed_reference": b, "ratio": None, "limit": limit, "pass": None,
                    "note": "no seed-variation reference available; judged by human review only"}
        return {"value": a, "seed_reference": b, "ratio": a / b, "limit": limit, "pass": bool(a / b <= limit)}

    checks = {
        "storage_reduction_ge_target": {"value": storage_reduction, "limit": acc.min_storage_reduction,
                                        "pass": bool(storage_reduction >= acc.min_storage_reduction)},
        "stretch_storage_reduction": {"value": storage_reduction, "limit": acc.stretch_storage_reduction,
                                      "pass": bool(storage_reduction >= acc.stretch_storage_reduction),
                                      "note": "stretch goal; not required"},
        "generated_fps_not_worse": {"value": fps_regression, "limit": acc.max_generated_fps_regression,
                                    "pass": bool(fps_regression <= acc.max_generated_fps_regression)},
        "peak_vram_reduction": {"value": vram_reduction_mib, "limit": acc.min_peak_vram_reduction_mib,
                                "pass": bool(vram_reduction_mib >= acc.min_peak_vram_reduction_mib)},
        "full_frame_within_seed_band": band("mean_rmse_full", acc.max_full_frame_delta_vs_seed_ratio),
        "garment_band_within_seed_band": band("mean_rmse_garment_band", acc.max_garment_region_delta_vs_seed_ratio),
        "background_within_seed_band": band("mean_rmse_background", acc.max_background_region_delta_vs_seed_ratio),
        "gradient_structure_preserved": {
            "value": agg.get("worst_gradient_structure_corr"),
            "limit": acc.min_gradient_structure_correlation,
            "pass": bool(isinstance(agg.get("worst_gradient_structure_corr"), (int, float))
                         and agg["worst_gradient_structure_corr"] >= acc.min_gradient_structure_correlation)},
    }
    required = [k for k in checks if k != "stretch_storage_reduction"]
    failed = [k for k in required if checks[k]["pass"] is not True]

    return {
        "experiment_id": _g(base, "experiment_id"),
        "fluxrt_revision": base.get("fluxrt_revision"),
        "device": _g(base, "config_identity", "device"),
        "comparable": True,
        "blocks": {"baseline": _g(base, "checkpoint", "single_blocks"),
                   "candidate": _g(cand, "checkpoint", "single_blocks"),
                   "removed": _g(cand, "checkpoint", "config", "_v3_removed_blocks")},
        "storage": {"serialized_bytes": {"baseline": b_bytes, "candidate": c_bytes,
                                         "reduction": storage_reduction},
                    "params": {"baseline": b_params, "candidate": c_params, "reduction": param_reduction},
                    "note": "serialized transformer checkpoint bytes on disk, not runtime residency"},
        "speed": {"generated_fps_median": {"baseline": b_fps, "candidate": c_fps, "regression": fps_regression},
                  "frame_ms_p50": {"baseline": _g(base, "fps", "generated_frame_ms_p50"),
                                   "candidate": _g(cand, "fps", "generated_frame_ms_p50")},
                  "frame_ms_p95": {"baseline": _g(base, "fps", "generated_frame_ms_p95"),
                                   "candidate": _g(cand, "fps", "generated_frame_ms_p95")},
                  "note": "generated FPS only; interpolation and delivered FPS are reported separately"},
        "memory": {"overall_max_allocated_mib": {"baseline": b_alloc, "candidate": c_alloc,
                                                 "reduction_mib": vram_reduction_mib},
                   "load_and_compile_peak_mib": {"baseline": b_load, "candidate": c_load},
                   "overall_max_reserved_mib": {"baseline": _g(base, "memory_peaks", "overall", "max_reserved_mib"),
                                                "candidate": _g(cand, "memory_peaks", "overall", "max_reserved_mib")},
                   "per_phase": {k: {"baseline": _g(base, "memory_peaks", k, "max_allocated_mib"),
                                     "candidate": _g(cand, "memory_peaks", k, "max_allocated_mib")}
                                 for k in ("load_and_compile_peak", "initial_prompt_peak", "warmup_peak",
                                           "prompt_switch_peak", "steady_state_peak")}},
        "load_time_seconds": {"baseline": _g(base, "load", "load_and_compile_seconds"),
                              "candidate": _g(cand, "load", "load_and_compile_seconds")},
        "prompt_switch_ms": {"baseline": base.get("prompt_switch_ms"), "candidate": cand.get("prompt_switch_ms")},
        "gallery": gallery,
        "seed_reference_source": seed_source,
        "acceptance_checks": checks,
        "decision": {
            "accept_pending_human_review": not failed,
            "failed_checks": failed,
            "human_gallery_review_required": True,
            "human_review_status": "not_done",
            "statement": ("All pre-registered numeric criteria passed. This is NOT an accepted model until a "
                          "person has compared the paired validation images for garment identity, print/text, "
                          "closure, sleeves, face, pose and background."
                          if not failed else
                          f"Rejected on {failed}. Do not relax the thresholds; record the result and stop."),
        },
        "caveats": [
            "Image metrics are diagnostics. Garment fidelity is decided by the paired gallery review.",
            "Validation fixtures were held out of candidate selection; calibration fixtures were not.",
            "Validation pairs are UNSEEN GARMENT COMBINATIONS, mostly on the SAME subject photos used for "
            "calibration (only person3_sitting is a validation-only photo, and that person also appears in "
            "calibration). This is not evidence about unseen people.",
            "Every person fixture is male; women's garments are covered, female subjects are not.",
            "No webcam/temporal result is implied by saved-photo results.",
        ],
    }
