"""Paired baseline-vs-candidate report. Pure JSON in / JSON out.

Separates: parameter count, stored bytes, per-phase peak VRAM, generated FPS
(direct) vs interpolated FPS (labelled scaling), prompt-switch delay, and
pairwise image hashes. Proposed acceptance targets are applied and labelled
PROPOSED; a pass here is not a deployment success and never replaces human
review of the paired PNGs.
"""

from __future__ import annotations

PROPOSED_TARGETS = {
    "transformer_storage_reduction_min": 0.20,
    "generated_fps_regression_max": 0.10,
    "peak_vram_reduction_min_mib": 1024,
}


def _g(d, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _ratio(a, b):
    return (1 - b / a) if a and b else None


REQUIRED_IDENTITY = ("mode", "fixed_quality", "seed", "fixture_hashes", "device", "precision")


class IncomparableReportsError(ValueError):
    pass


def _finite_pos(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x not in (float("inf"), float("-inf")) and x > 0


def validate_report(rep: dict, label: str) -> None:
    ident = _g(rep, "config_identity")
    if not isinstance(ident, dict):
        raise IncomparableReportsError(f"{label}: missing config_identity")
    for k in REQUIRED_IDENTITY:
        if ident.get(k) in (None, "", {}, []):
            raise IncomparableReportsError(f"{label}: config_identity.{k} missing/empty")
    if not _g(rep, "fluxrt_revision"):
        raise IncomparableReportsError(f"{label}: fluxrt_revision missing")
    for path in (("weights", "transformer_params"), ("weights", "transformer_bytes"),
                 ("fps", "generated_fps_median"), ("memory_peaks", "overall_peak", "max_allocated_mib"),
                 ("memory_peaks", "overall_peak", "max_reserved_mib"), ("memory_peaks", "overall_peak", "device_total_mib")):
        if not _finite_pos(_g(rep, *path)):
            raise IncomparableReportsError(f"{label}: {'.'.join(path)} missing/nonfinite/nonpositive")
    pairs = rep.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise IncomparableReportsError(f"{label}: pairs missing/empty")
    for p in pairs:
        if not isinstance(p, dict) or not p.get("pair") or not isinstance(p.get("output_sha256"), str) or len(p["output_sha256"]) < 16:
            raise IncomparableReportsError(f"{label}: pair entry missing name or valid output_sha256")


def check_comparable(base: dict, cand: dict) -> None:
    validate_report(base, "baseline"); validate_report(cand, "candidate")
    bi, ci = base["config_identity"], cand["config_identity"]
    for k in ("fixed_quality", "seed", "fixture_hashes", "device", "precision"):
        if bi.get(k) != ci.get(k):
            raise IncomparableReportsError(f"config_identity.{k} differs between runs")
    if base.get("fluxrt_revision") != cand.get("fluxrt_revision"):
        raise IncomparableReportsError("fluxrt_revision differs")
    bp = {p["pair"] for p in base["pairs"]}; cp = {p["pair"] for p in cand["pairs"]}
    if bp != cp:
        raise IncomparableReportsError(f"pair sets differ: only_base={sorted(bp-cp)} only_cand={sorted(cp-bp)}")


def paired_report(base: dict, cand: dict) -> dict:
    check_comparable(base, cand)
    b_fps = _g(base, "fps", "generated_fps_median")
    c_fps = _g(cand, "fps", "generated_fps_median")
    b_peak = _g(base, "memory_peaks", "overall_peak", "max_allocated_mib")
    c_peak = _g(cand, "memory_peaks", "overall_peak", "max_allocated_mib")
    b_bytes = _g(base, "weights", "transformer_bytes")
    c_bytes = _g(cand, "weights", "transformer_bytes")
    b_params = _g(base, "weights", "transformer_params")
    c_params = _g(cand, "weights", "transformer_params")
    phases = ("startup_peak", "warmup_peak", "prompt_switch_peak", "steady_state_peak")
    out = {
        "baseline_mode": _g(base, "config_identity", "mode"),
        "candidate_mode": _g(cand, "config_identity", "mode"),
        "comparable": True,
        "fluxrt_revision": _g(base, "fluxrt_revision"),
        "device": _g(base, "config_identity", "device"),
        "weights": {
            "transformer_params": {"baseline": b_params, "candidate": c_params, "reduction": _ratio(b_params, c_params)},
            "transformer_bytes": {"baseline": b_bytes, "candidate": c_bytes, "reduction": _ratio(b_bytes, c_bytes)},
        },
        "fps": {
            "generated_median": {"baseline": b_fps, "candidate": c_fps, "regression": _ratio(b_fps, c_fps)},
            "interpolated_scaled": {
                "baseline": _g(base, "fps", "interpolated_fps_scaled_from_generated"),
                "candidate": _g(cand, "fps", "interpolated_fps_scaled_from_generated"),
                "note": "scaling of generated FPS by the interp factor, not a display measurement",
            },
        },
        "memory": {
            "overall_peak_max_allocated_mib": {
                "baseline": b_peak, "candidate": c_peak,
                "reduction_mib": (b_peak - c_peak) if b_peak is not None and c_peak is not None else None,
            },
            "overall_peak_max_reserved_mib": {
                "baseline": _g(base, "memory_peaks", "overall_peak", "max_reserved_mib"),
                "candidate": _g(cand, "memory_peaks", "overall_peak", "max_reserved_mib"),
            },
            "headroom_mib_vs_total": {
                "baseline": _g(base, "memory_peaks", "overall_peak", "headroom_mib_vs_total"),
                "candidate": _g(cand, "memory_peaks", "overall_peak", "headroom_mib_vs_total"),
                "device_total_mib": _g(base, "memory_peaks", "overall_peak", "device_total_mib"),
            },
            "per_phase": {k: {"baseline": _g(base, "memory_peaks", k, "max_allocated_mib"),
                              "candidate": _g(cand, "memory_peaks", k, "max_allocated_mib")} for k in phases},
        },
        "prompt_switch_ms": {"baseline": _g(base, "prompt_switch_ms"), "candidate": _g(cand, "prompt_switch_ms")},
        "pairs": [],
        "proposed_targets": PROPOSED_TARGETS,
        "disclaimer": "Hashes/metrics are diagnostics; garment fidelity requires human review of paired PNGs.",
    }
    bp = {p.get("pair"): p for p in base.get("pairs", []) if isinstance(p, dict)}
    for p in cand.get("pairs", []):
        if not isinstance(p, dict):
            continue
        q = bp.get(p.get("pair"), {})
        out["pairs"].append({
            "pair": p.get("pair"),
            "baseline_sha": q.get("output_sha256"),
            "candidate_sha": p.get("output_sha256"),
            "identical": (q.get("output_sha256") == p.get("output_sha256")) if q else None,
        })
    w = out["weights"]["transformer_bytes"]["reduction"]
    f = out["fps"]["generated_median"]["regression"]
    m = out["memory"]["overall_peak_max_allocated_mib"]["reduction_mib"]
    out["proposed_target_checks"] = {
        "storage_reduction_ge_20pct": bool(w is not None and w >= PROPOSED_TARGETS["transformer_storage_reduction_min"]),
        "fps_regression_le_10pct": bool(f is not None and f <= PROPOSED_TARGETS["generated_fps_regression_max"]),
        "peak_vram_reduction_ge_1gib": bool(m is not None and m >= PROPOSED_TARGETS["peak_vram_reduction_min_mib"]),
        "note": "PROPOSED engineering targets, not results. Fidelity review is separate and required.",
    }
    return out
