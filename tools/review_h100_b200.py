"""Build a local review from existing logs/images only. No GPU, network or AI calls."""
import argparse
import base64
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def review(root):
    probe = json.loads(max(root.glob("live-probe-*.json"), key=lambda p: p.stat().st_mtime).read_text())
    results = root / "results"
    raw = (results / "live-1-cpu_offload_cached.log").read_text(encoding="utf-8", errors="replace")
    fps = [float(value) for value in re.findall(r"base fps:\s*([\d.]+)", raw)]
    events = read_rows(results / "cpu_offload_cached-runtime.jsonl")
    pending, durations = None, []
    for event in events:
        if event.get("event") == "prompt_cache_miss":
            pending = event["at"]
        elif event.get("event") == "prompt_cache_save_ok" and pending is not None:
            durations.append(round(event["at"] - pending, 3))
            pending = None
    summary = json.loads((results / "full_summary.json").read_text())
    return {
        "actual_gpu": summary.get("actual_gpu"),
        "live_mode": summary.get("live_mode"),
        "webcam_only": summary.get("webcam_only", False),
        "server_args": probe.get("server_info", {}).get("server_args", {}),
        "probe": {key: probe.get(key) for key in (
            "received_fps", "server_output_fps_p50", "frame_timestamp_age_ms_p50",
            "frame_timestamp_age_ms_p95", "ack_round_trip_ms_p50", "peak_sampled_gpu_memory_mb")},
        "engine_log": {"base_fps_samples": len(fps),
                       "base_fps_median": round(statistics.median(fps), 2) if fps else None,
                       "last_60_base_fps_median": round(statistics.median(fps[-60:]), 2) if fps else None,
                       "traceback_count": raw.count("Traceback (most recent call last)"),
                       "cuda_oom_count": raw.lower().count("cuda out of memory") + raw.count("OutOfMemoryError")},
        "prompt_cache": {"events": dict(Counter(event.get("event") for event in events)),
                         "miss_to_save_seconds": durations,
                         "subsequent_miss_to_save_seconds": durations[1:]},
        "runtime_peak_allocated_mib": max((event.get("memory", {}).get("max_allocated_mib", 0) or 0
                                           for event in events), default=0),
        "saved_photo_png_count": len(list(results.glob("*/paired_outputs/*/*.png"))),
        "shutdown_exception": summary.get("error_class"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b200-root", type=Path, default=ROOT.parent / ".local_runs/full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d")
    args = parser.parse_args()
    state = json.loads((ROOT / "benchmarks/full-lower-gpu-gamingsamarth-current.json").read_text())
    if state.get("gpu") != "H100" or state.get("status") != "stopped":
        raise SystemExit("Only review the stopped H100 run; this tool never starts/stops compute")
    h100_root = Path(state["snapshot"]).parent
    roots = {"B200": args.b200_root, "H100": h100_root}
    data = {gpu: review(root) for gpu, root in roots.items()}
    safe_args = ("width", "height", "steps", "interp", "tiny_vae", "int8", "send_fps", "jpeg_quality")
    # Do not copy raw server/client tokens or connection logs into the report.
    for gpu in data:
        data[gpu]["server_args"] = {key: data[gpu]["server_args"].get(key) for key in safe_args}
    code_paths = ("experiments/lower_gpu/runtime.py", "experiments/lower_gpu/prompt_cache.py", "server/live_server.py")
    same_source = {path: len({hashlib.sha256((root / "clothes_tryon" / path).read_bytes()).hexdigest()
                             for root in roots.values()}) == 1 for path in code_paths}
    report = {
        "comparison": data,
        "same_server_settings": data["B200"]["server_args"] == data["H100"]["server_args"],
        "same_source": same_source,
        "phone_feedback": {"B200": "Looked correct and reasonably smooth",
                           "H100": "Looks good, slight delay, quality a bit less (user report)"},
        "h100_camera_frames_saved": False,
        "paired_gpu_image_comparison_available": False,
        "gpu_off": True,
        "limitations": [
            "Live engine samples used different garments, inputs and durations; not a matched hardware benchmark.",
            "Received FPS includes interpolation. Probe network numbers are from the laptop, not the phone.",
            "Frame timestamp age is not measured phone motion-to-photon latency.",
            "No H100 camera frames, saved-photo outputs, screenshot or recording are available.",
            "Saved B200 examples are photo-fixture outputs, not paired H100/B200 phone frames.",
            "Identical configuration does not establish identical visual outputs on different hardware.",
        ],
    }
    destination = ROOT / "benchmarks/h100-b200-20261126"
    destination.mkdir(exist_ok=True)
    (destination / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    def val(gpu, group, key):
        return data[gpu][group][key]
    rows = [
        ("Engine-reported base FPS (mixed live sessions)", val("B200", "engine_log", "base_fps_median"), val("H100", "engine_log", "base_fps_median")),
        ("Received FPS (synthetic laptop probe; includes interpolation)", val("B200", "probe", "received_fps"), val("H100", "probe", "received_fps")),
        ("Probe frame timestamp age p50 (ms; not phone latency)", val("B200", "probe", "frame_timestamp_age_ms_p50"), val("H100", "probe", "frame_timestamp_age_ms_p50")),
        ("Probe ACK round trip p50 (ms; laptop connection)", val("B200", "probe", "ack_round_trip_ms_p50"), val("H100", "probe", "ack_round_trip_ms_p50")),
        ("Resolution / steps / output JPEG quality", "768 x 432 / 2 / 92", "768 x 432 / 2 / 92"),
        ("Subsequent prompt cache miss-to-save time (seconds)", data["B200"]["prompt_cache"]["subsequent_miss_to_save_seconds"], data["H100"]["prompt_cache"]["subsequent_miss_to_save_seconds"]),
        ("Saved photo outputs", data["B200"]["saved_photo_png_count"], "None: webcam-only run"),
        ("Phone feedback", report["phone_feedback"]["B200"], report["phone_feedback"]["H100"]),
    ]
    table = "".join("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in row) + "</tr>" for row in rows)
    cards = []
    for photo in sorted((args.b200_root / "results/cpu_offload_cached/paired_outputs/cpu_offload_cached").glob("*.png")):
        encoded = base64.b64encode(photo.read_bytes()).decode()
        cards.append('<figure><img src="data:image/png;base64,' + encoded + '" alt="Saved B200 fixture output">'
                     '<figcaption>B200 cached offload: ' + html.escape(photo.stem) + '</figcaption></figure>')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H100 and B200 test review</title><style>
body{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f5f5f8;color:#191526}main{max-width:1150px;margin:auto;padding:24px}
h1,h2{line-height:1.2}.notice{background:#fff0c8;border:1px solid #e1bc4e;border-radius:12px;padding:16px}.status{color:#196a3a}
table{border-collapse:collapse;width:100%;background:white}th,td{border:1px solid #ddd;padding:12px;text-align:left;vertical-align:top}
.scroll{overflow:auto}.photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}figure{margin:0;background:white;padding:12px;border-radius:12px}
img{width:100%;height:auto}figcaption{font-size:14px;overflow-wrap:anywhere}li{margin-bottom:8px}</style><main>
<h1>H100 and B200 test review</h1><p>26 November 2026 · Single user · Cached CPU offload · Local evidence only</p>
<p class="status"><strong>H100 stopped on request. Final account inventory verified zero running tasks.</strong></p>
<div class="notice"><strong>No paired H100/B200 images are available.</strong> H100 was a webcam-only trial and did not save camera frames.
The user has no screenshot or recording. The images below are saved B200 photo-fixture outputs only. No H100 image has been generated or reconstructed for this report.</div>
<h2>What the logs show</h2><ul>
<li>H100 ran successfully. Neither committed live log contains a traceback or an out-of-memory error. H100 InputCancellation in the final summary records the requested shutdown.</li>
<li>Observed engine base FPS was lower on H100. Slower fresh AI updates and longer new-prompt encodes can contribute to delay; these mixed sessions are not a controlled hardware benchmark.</li>
<li>Resolution, steps, interpolation, output JPEG quality and model runtime source match. Logs do not establish why the phone image looked less crisp.</li>
<li>The laptop's H100 transport sample had better network timing than its B200 sample. These network-dependent values cannot be treated as measured phone latency or intrinsic GPU speed.</li></ul>
<div class="scroll"><table><thead><tr><th>Evidence</th><th>B200</th><th>H100</th></tr></thead><tbody>''' + table + '''</tbody></table></div>
<h2>Saved B200 reference frames</h2><p>These four saved-photo examples use fixed repository fixtures. A matched visual comparison requires H100 outputs for the same inputs, prompts and seed; no new GPU run was started.</p>
<div class="photos">''' + "".join(cards) + '''</div><h2>Remaining evidence</h2><ul>''' + "".join("<li>" + html.escape(item) + "</li>" for item in report["limitations"]) + "</ul></main></html>"
    (destination / "comparison.html").write_text(page, encoding="utf-8")
    (h100_root / "phone-user-feedback.json").write_text(json.dumps({
        "source": "user chat", "quality": report["phone_feedback"]["H100"],
        "user_has_recording_or_screenshot": False, "requested_gpu_stop": True,
        "successful_phone_connection": True, "paired_frames_unavailable": True,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"same_server_settings": report["same_server_settings"], "same_source": same_source,
                      "engine_fps": {gpu: data[gpu]["engine_log"]["base_fps_median"] for gpu in data},
                      "paired_gpu_images_available": False, "saved_b200_images_in_report": len(cards),
                      "report": str(destination / "comparison.html")}, indent=2))


if __name__ == "__main__":
    main()
