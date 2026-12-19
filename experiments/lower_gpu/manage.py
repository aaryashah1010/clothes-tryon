"""Free local bookkeeping for the lower-GPU experiment.

No torch, no Modal, no FluxRT import at module scope. Safe to run on a
laptop. Cannot invoke cloud compute by accident.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from .config import ExperimentConfig

HERE = Path(__file__).resolve().parent


def describe(path):
    config = ExperimentConfig.read(path)
    return {
        "config_path": str(Path(path).resolve()),
        "identity": config.identity(),
        "fingerprint": config.fingerprint(),
        "expected_behaviour": config.describe_expected_behaviour(),
        "gpu_run_requested": False,
    }


def _load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _peak(section, key):
    """Pull a single counter out of a memory-peak snapshot dict, or return None."""
    if not isinstance(section, dict):
        return None
    return section.get(key)


def report(path):
    """Summarise a saved lower-GPU benchmark directory (or a single JSON file).

    Looks for BOTH ``bench_report.json`` (the resident-pipeline output written
    by ``bench_runner``) and ``summary.json`` (the trial driver's wrapper).
    Older runs may have only one of the two; missing fields are reported as
    ``None`` instead of guessed.

    Nothing in this function imports torch or Modal; it is safe to run on a
    laptop against a result folder pulled from a volume.
    """
    target = Path(path).resolve()
    bench, summary = None, None
    if target.is_file():
        data = _load_json(target) or {}
        if "fps" in data or "memory_peaks" in data:
            bench = data
        elif "phases_completed" in data or "actual_gpu" in data:
            summary = data
        else:
            # Unknown single file; still surface whatever it contains.
            bench = data
    else:
        bench = _load_json(target / "bench_report.json")
        summary = _load_json(target / "summary.json")
        if bench is None and summary is None:
            raise FileNotFoundError(
                f"No bench_report.json or summary.json found under {target}"
            )

    bench = bench or {}
    summary = summary or {}
    fps = bench.get("fps", {}) if isinstance(bench.get("fps"), dict) else {}
    peaks = bench.get("memory_peaks", {}) if isinstance(bench.get("memory_peaks"), dict) else {}

    return {
        "source_files": [
            "bench_report.json" if bench else None,
            "summary.json" if summary else None,
        ],
        # Trial-driver fields (allocation, GPU identity, terminal status).
        "status": summary.get("status"),
        "gpu_allocated": summary.get("gpu_allocated"),
        "gpu_identity_ok": summary.get("gpu_identity_ok"),
        "actual_gpu": summary.get("actual_gpu") or bench.get("actual_gpu"),
        "total_memory_gib": summary.get("total_memory_gib"),
        "phases_completed": summary.get("phases_completed"),
        "error_type": summary.get("error_type"),
        "error_class": summary.get("error_class"),
        # Bench-report identity.
        "fluxrt_revision": bench.get("fluxrt_revision"),
        "config_fingerprint": bench.get("config_fingerprint"),
        "text_encoder_identity_sha256": bench.get("text_encoder_identity_sha256"),
        "resolution": bench.get("resolution"),
        # FPS: generated is a direct measurement; interpolated is a labeled
        # scaling; keep them distinct in the summary too.
        "generated_fps_median": fps.get("generated_fps_median"),
        "generated_fps_mean": fps.get("generated_fps_mean"),
        "generated_frame_ms_p50": fps.get("generated_frame_ms_p50"),
        "generated_frame_ms_p95": fps.get("generated_frame_ms_p95"),
        "interpolated_fps_scaled_from_generated":
            fps.get("interpolated_fps_scaled_from_generated"),
        "interpolation_factor_configured": fps.get("interpolation_factor_configured"),
        # Per-phase peaks plus an overall peak and headroom computed in
        # bench_runner. Each ``*_max_allocated_mib`` is pulled from the
        # snapshot that phase recorded; ``overall_peak`` additionally
        # identifies WHICH phase hit the worst allocation and reserved
        # numbers so a reviewer can see whether the ceiling came from
        # torch.compile (warmup), a prompt switch, or steady state.
        "memory_peaks": {
            "startup_peak_max_allocated_mib":
                _peak(peaks.get("startup_peak"), "max_allocated_mib"),
            "after_text_encoder_offload_max_allocated_mib":
                _peak(peaks.get("after_text_encoder_offload"), "max_allocated_mib"),
            "warmup_peak_max_allocated_mib":
                _peak(peaks.get("warmup_peak"), "max_allocated_mib"),
            "prompt_switch_peak_max_allocated_mib":
                _peak(peaks.get("prompt_switch_peak"), "max_allocated_mib"),
            "steady_state_peak_max_allocated_mib":
                _peak(peaks.get("steady_state_peak"), "max_allocated_mib"),
            "overall_peak": peaks.get("overall_peak"),
        },
        "prompt_switch_ms": bench.get("prompt_switch_ms"),
        "pairs": [
            {"pair": pair.get("pair"),
             "output_sha256": pair.get("output_sha256"),
             "frame_ms_p50": pair.get("frame_ms_p50"),
             "frame_ms_p95": pair.get("frame_ms_p95")}
            for pair in bench.get("pairs", []) if isinstance(pair, dict)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("describe", "syntax", "report"),
    )
    parser.add_argument("--config", type=Path, default=HERE / "experiment.json")
    parser.add_argument(
        "--path", type=Path,
        help="Directory or file for the 'report' action.",
    )
    args = parser.parse_args()
    if args.action == "syntax":
        paths = sorted(p for p in HERE.glob("*.py"))
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        print(f"Parsed {len(paths)} Python files; no inference or tests run.")
    elif args.action == "describe":
        print(json.dumps(describe(args.config), indent=2))
    else:
        if not args.path:
            parser.error("--path is required for the report action")
        print(json.dumps(report(args.path), indent=2))


if __name__ == "__main__":
    main()
