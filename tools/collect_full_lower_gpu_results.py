"""Download and compare the current approved experiment's saved results.

Reads committed Modal volume files only; never invokes a GPU or an AI API.
Private logs stay in the ignored run directory. The summary/gallery omit tokens.
"""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODES = ("gpu_resident", "cpu_offload", "cpu_offload_cached")


def compare(destination, record):
    import cv2
    import numpy as np

    reports = {}
    images = {}
    summary = {"run_id": record["run_id"], "workspace": record["workspace"],
               "gpu": record["gpu"], "deadline": record["deadline"],
               "metrics": {}, "photo_comparisons": [], "cache_events": {}}
    for mode in MODES:
        report_path = destination / mode / "bench_report.json"
        if report_path.exists():
            report = reports[mode] = json.loads(report_path.read_text())
            peaks = report.get("memory_peaks", {})
            overall = peaks.get("overall_peak", {})
            summary["metrics"][mode] = {
                "generated_fps_median": report.get("fps", {}).get("generated_fps_median"),
                "steady_allocated_mib": peaks.get("steady_state_peak", {}).get("allocated_mib"),
                "overall_max_allocated_mib": overall.get("max_allocated_mib"),
                "overall_max_reserved_mib": overall.get("max_reserved_mib"),
                "prompt_switch_ms": report.get("prompt_switch_ms"),
                "fluxrt_revision": report.get("fluxrt_revision"),
            }
        images[mode] = {p.stem: p for p in (destination / mode / "paired_outputs").rglob("*.png")}
        log = destination / (mode + "-runtime.jsonl")
        if log.exists():
            counts = Counter()
            for line in log.read_text().splitlines():
                try:
                    event = json.loads(line).get("event", "")
                    if "prompt_cache" in event or "fallback" in event:
                        counts[event] += 1
                except json.JSONDecodeError:
                    continue
            summary["cache_events"][mode] = dict(counts)
    labels = sorted(set().union(*(set(value) for value in images.values())))
    rows = []
    for label in labels:
        comparisons = {}
        baseline_path = images["gpu_resident"].get(label)
        baseline = cv2.imread(str(baseline_path), cv2.IMREAD_UNCHANGED) if baseline_path else None
        cells = []
        for mode in MODES:
            path = images[mode].get(label)
            if path:
                relative = path.relative_to(destination).as_posix()
                cells.append('<td><img src="' + html.escape(relative, quote=True) + '"></td>')
                if mode != "gpu_resident" and baseline is not None:
                    candidate = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                    if candidate is None or candidate.shape != baseline.shape:
                        comparisons[mode] = {"pixels_identical": False, "shape_mismatch_or_decode_failure": True}
                    else:
                        difference = np.abs(candidate.astype(np.int16) - baseline.astype(np.int16))
                        comparisons[mode] = {"pixels_identical": bool(np.array_equal(candidate, baseline)),
                                             "mae": float(difference.mean()),
                                             "max_channel_error": int(difference.max()),
                                             "png_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            else:
                cells.append("<td>Not available</td>")
        rows.append("<tr><th>" + html.escape(label) + "</th>" + "".join(cells) + "</tr>")
        summary["photo_comparisons"].append({"pair": label, "comparisons": comparisons})
    metrics = summary["metrics"]
    if "gpu_resident" in metrics and "cpu_offload_cached" in metrics:
        old, new = metrics["gpu_resident"], metrics["cpu_offload_cached"]
        summary["steady_state_saving_gib"] = (old["steady_allocated_mib"] - new["steady_allocated_mib"]) / 1024
        summary["overall_peak_allocated_saving_mib"] = old["overall_max_allocated_mib"] - new["overall_max_allocated_mib"]
    checks = [c for pair in summary["photo_comparisons"] for c in pair["comparisons"].values()]
    summary["comparison_count"] = len(checks)
    summary["pixel_identical_count"] = sum(c["pixels_identical"] for c in checks)
    summary["limitations"] = ["Four fixed pairs; not general quality or smaller-GPU evidence.",
                              "Core FPS excludes transport, JPEG, pose and interpolation.",
                              "PyTorch allocation excludes other device allocations; peak and steady memory differ.",
                              "Real camera/phone/upload outcomes are recorded separately."]
    (destination.parent / "comparison-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    page = ('<!doctype html><meta charset="utf-8"><title>Saved-photo comparison</title>'
            '<style>body{font:16px system-ui;margin:24px;background:#f7f7f9}table{border-collapse:collapse;width:100%}'
            'td,th{padding:10px;border:1px solid #ddd}img{max-width:100%;width:360px}pre{white-space:pre-wrap}</style>'
            '<h1>Saved-photo comparison</h1><p>Private local results. Fixed pairs; live quality needs separate testing.</p>'
            '<table><tr><th>Pair</th><th>Original</th><th>CPU offload</th><th>Offload + prompt cache</th></tr>'
            + ''.join(rows) + '</table><h2>Measured results</h2><pre>'
            + html.escape(json.dumps(summary, indent=2)) + '</pre>')
    (destination / "comparison.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Private local gallery:", destination / "comparison.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default=str(ROOT / "benchmarks/full-lower-gpu-gamingsamarth-current.json"))
    parser.add_argument("--download-only", action="store_true", help="Archive webcam-only logs without constructing an empty photo comparison")
    args = parser.parse_args()
    record = json.loads(Path(args.state).read_text(encoding="utf-8"))
    from tools.full_lower_gpu_test import modal_env, verify_workspace
    os.environ.update(modal_env(record["profile"]))
    verify_workspace(record["workspace"])
    import modal
    from modal.types import FileEntryType
    destination = Path(record["snapshot"]).resolve().parent / "results"
    if not destination.is_relative_to((ROOT.parent / ".local_runs").resolve()):
        raise ValueError("Unexpected local output directory")
    destination.mkdir(exist_ok=True)
    volume = modal.Volume.from_name("fynd-tryon-lowgpu-results", environment_name="main")
    run_prefix = PurePosixPath(record["run_id"])
    downloaded = 0
    for entry in volume.iterdir(record["run_id"], recursive=True):
        path = PurePosixPath(entry.path.lstrip("/"))
        if entry.type != FileEntryType.FILE or path.suffix not in (".json", ".jsonl", ".log", ".png"):
            continue
        if entry.size > 25 * 1024 * 1024:
            continue
        relative = path.relative_to(run_prefix)
        target = (destination / str(relative)).resolve()
        if not target.is_relative_to(destination.resolve()):
            raise ValueError("Unexpected result path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"".join(volume.read_file(entry.path)))
        downloaded += 1
    print("Committed result files downloaded:", downloaded)
    if args.download_only:
        print("Logs/results archived only; no saved-photo comparison generated.")
    else:
        compare(destination, record)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
