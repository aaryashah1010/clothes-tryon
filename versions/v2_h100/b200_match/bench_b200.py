"""Offline H100 saved-photo benchmark against the frozen B200 reference.

Runs inside the approved Pod only (needs FluxRT, torch, the model cache).
One pipeline load serves every phase, so the per-switch comparisons never
reload the model.

Phase A (priority): the exact protocol that produced the B200 reference
(`experiments/lower_gpu/bench_runner.py`, gpu_resident, default_seed=52,
the same 4 person+garment pairs): warmup, 3 prompt switches, 20 timed frames
per pair, final PNG per pair. Output filenames match the B200 run so the
local compare_b200.py pairs them automatically.

Phase B (only if the deadline allows): on one pair, with the SAME loaded
pipeline, measure each Step 4 model-side switch off and on
(noop_pipeline_profile, cache_garment_latents) and verify the output pixels
are identical to Phase A. The scheduler/pose switches live outside the model
and are measured in the live stage instead.

Every frame call seeds its generator with the config default seed (52), so
frames with identical inputs are expected bit-identical; "identical" below is
np.array_equal on the raw uint8 output, not an approximation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _timed_frames(inference, frame, count):
    import torch
    times = []
    out = None
    for _ in range(count):
        torch.cuda.synchronize()
        started = time.perf_counter()
        out = inference.process_frame_with_pipeline(frame)
        torch.cuda.synchronize()
        times.append(round((time.perf_counter() - started) * 1000, 1))
    return out, times


def _stats(values):
    s = sorted(values)
    return {"ms_p50": round(statistics.median(s), 1),
            "ms_p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], 1),
            "ms_mean": round(statistics.fmean(s), 1), "frames": len(s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models-root", default="/models")
    ap.add_argument("--fixtures-root", type=Path, default=HERE / "bench_fixtures")
    ap.add_argument("--deadline", type=float, required=True,
                    help="epoch seconds; Phase B is skipped when it would not fit")
    ap.add_argument("--phase-b-reserve", type=float, default=150.0,
                    help="skip Phase B unless this many seconds remain after Phase A")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(HERE / "v2_baseline"))
    sys.path.insert(0, str(HERE))
    from experiments.lower_gpu.config import ExperimentConfig
    from experiments.lower_gpu.bench_runner import (
        PROMPT_SWITCH_SET, TRYON_PROMPT, build_pipeline, iter_fixtures,
        load_garment, load_person,
    )
    from experiments.lower_gpu.offload import record_event, reset_peak_memory, sample_memory
    from switches import GarmentLatentCache, apply_noop_profile, restore_profile

    import numpy as np
    import torch

    experiment = ExperimentConfig.read(os.environ["LOWER_GPU_EXPERIMENT_CONFIG"])
    if experiment.text_encoder_offload != "gpu_resident":
        raise SystemExit("The B200-match benchmark must run gpu_resident, like the B200 reference")
    status_log = str(args.output / "status.jsonl")

    def left():
        return args.deadline - time.time()

    record_event(status_log, "bench_begin", seconds_left=round(left()))
    inference = build_pipeline(experiment, args.models_root, status_log)
    resolution = {"width": inference.resolution["width"], "height": inference.resolution["height"]}
    ref_resolution = inference.config["reference_image_resolution"]
    pairs = iter_fixtures(args.fixtures_root)

    # ---- Phase A: the exact B200 reference protocol --------------------------
    first = pairs[0]
    inference.reference_image = load_garment(first["garment_path"], ref_resolution)
    inference.previous_frame = None
    reset_peak_memory()
    warm_frame = load_person(first["person_path"], resolution)
    _, warmup_ms = _timed_frames(inference, warm_frame, 4)
    torch.cuda.synchronize()
    warmup_peak = sample_memory()

    prompt_switch_ms = []
    for prompt in PROMPT_SWITCH_SET:
        torch.cuda.synchronize()
        started = time.perf_counter()
        inference.update_prompt_embeds(prompt)
        torch.cuda.synchronize()
        prompt_switch_ms.append(round((time.perf_counter() - started) * 1000, 1))
    inference.update_prompt_embeds(TRYON_PROMPT)

    import cv2
    pair_reports = []
    outputs = {}
    for pair in pairs:
        if left() < 60:
            raise SystemExit("Deadline too close to finish Phase A safely")
        inference.reference_image = load_garment(pair["garment_path"], ref_resolution)
        inference.previous_frame = None
        frame = load_person(pair["person_path"], resolution)
        out_rgb, times = _timed_frames(inference, frame, 20)
        outputs[pair["label"]] = (frame, out_rgb)
        png = args.output / "paired_outputs" / "gpu_resident" / f"{pair['label']}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(png), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
        meta = {"pair": pair["label"], "person": pair["person"], "garment": pair["garment"],
                "person_sha256": hashlib.sha256(pair["person_path"].read_bytes()).hexdigest(),
                "garment_sha256": hashlib.sha256(pair["garment_path"].read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(out_rgb.tobytes()).hexdigest()[:16],
                **_stats(times), "offload_mode": "gpu_resident"}
        png.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        pair_reports.append(meta)
        record_event(status_log, "pair_done", pair=pair["label"], seconds_left=round(left()))

    all_ms = [t for p in pair_reports for t in []]  # per-pair stats already saved
    frame_ms = [m["ms_p50"] for m in pair_reports]
    report = {
        "experiment": "v2_h100_b200_match", "protocol": "bench_runner-equivalent, one pipeline load",
        "config_identity": experiment.identity(),
        "resolution": resolution, "reference_resolution": ref_resolution,
        "warmup_ms_per_frame": warmup_ms, "prompt_switch_ms": prompt_switch_ms,
        "pairs": pair_reports,
        "generated_frame_ms_p50_overall": round(statistics.median(frame_ms), 1),
        "generated_fps_median_estimate_from_pair_p50": round(1000 / statistics.median(frame_ms), 2),
        "memory_peaks": {"warmup_peak": warmup_peak, "end": sample_memory()},
        "notes": ["Offline; no WebSocket/pose/JPEG/RIFE. Same fixtures, seed and knobs as the B200 reference run."],
    }
    (args.output / "bench_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    record_event(status_log, "phase_a_done", seconds_left=round(left()))

    # ---- Phase B: per-switch A/B on one pair, same loaded pipeline -----------
    switch_report = {"ran": False, "reason": None, "configs": {}}
    if left() < args.phase_b_reserve:
        switch_report["reason"] = f"skipped: {round(left())}s left < {args.phase_b_reserve}s reserve"
    else:
        switch_report["ran"] = True
        pair = pairs[0]
        inference.reference_image = load_garment(pair["garment_path"], ref_resolution)
        inference.previous_frame = None
        frame, reference_out = outputs[pair["label"]][0], outputs[pair["label"]][1]

        def measure(name, frames=10):
            out, times = _timed_frames(inference, frame, frames)
            switch_report["configs"][name] = {
                **_stats(times),
                "pixels_identical_to_phase_a": bool(np.array_equal(out, reference_out)),
            }

        measure("base_off")  # same pipeline state as Phase A
        original_profile = apply_noop_profile()
        measure("noop_pipeline_profile")
        cache = GarmentLatentCache(inference.pipe, (ref_resolution["height"], ref_resolution["width"]),
                                   inference.shared_state if hasattr(inference, "shared_state") else {})
        measure("noop_profile_plus_latent_cache")
        switch_report["configs"]["noop_profile_plus_latent_cache"]["cache"] = {
            "hits": cache.hits, "encodes": cache.encodes, "disabled": cache.disabled,
            "verified_identical": not cache.disabled and cache.verified,
        }
        restore_profile(original_profile)
        measure("latent_cache_only")
        switch_report["configs"]["latent_cache_only"]["cache"] = {
            "hits": cache.hits, "encodes": cache.encodes, "disabled": cache.disabled,
        }
        cache.remove()
        measure("base_off_after_revert")
    (args.output / "switch-report.json").write_text(json.dumps(switch_report, indent=2) + "\n")

    (args.output / "bench-complete.json").write_text(json.dumps({
        "completed_epoch": time.time(), "pairs": len(pair_reports),
        "phase_b_ran": switch_report["ran"]}) + "\n")
    record_event(status_log, "bench_complete", seconds_left=round(left()))
    print(json.dumps({"bench": "complete", "pairs": len(pair_reports),
                      "phase_b_ran": switch_report["ran"], "seconds_left": round(left())}), flush=True)


if __name__ == "__main__":
    main()
