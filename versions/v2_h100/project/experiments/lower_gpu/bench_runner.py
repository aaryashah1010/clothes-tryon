"""Offline lower-GPU benchmark. One resident pipeline per invocation.

Runs inside a provisioned container with FluxRT, diffusers, torch and the
model cache on ``/models``. Not invoked by any local tool; the only entry
point is :mod:`cloud_modal.lower_gpu_trial` after an operator approves a
paid window.

What one invocation does (in order, with one loaded pipeline):

1. Link ``/models/<name>`` into the FluxRT repo (same pattern as
   ``cloud_modal/modal_app.py::link_models``) and ``chdir`` to the FluxRT
   repo so relative paths for RIFE / taef2 resolve exactly as in production.
2. Build the FluxRT subprocess config inline, with the same quality knobs
   as production (``--steps 2 --tiny-vae --interp 2 --width 768 --height 432``,
   spatial cache off, reference 512x512). Override ``models_path`` and
   ``int8_models_path`` to absolute ``/models/...`` locations.
3. Construct :class:`LowerGpuInference` in-process; call
   ``init_process_state`` then ``load_models`` then
   ``update_prompt_embeds`` with the real try-on prompt.
4. Set a real garment reference from ``/app/bench_fixtures/garments/<id>.png``
   and a real person frame from ``/app/bench_fixtures/people/<id>.png``.
5. Warm up for a fixed number of frames at a fixed seed.
6. Run a small prompt-switch benchmark (cycle 3 distinct real prompts) and
   record the prompt-switch memory peak.
7. Run a steady-state benchmark on the same person+garment, same seed,
   recording per-frame wall time and the steady-state memory peak.
8. Save paired PNG outputs for each person/garment pair, plus a JSON report.

All memory peaks are kept in distinct categories: ``startup_peak``,
``after_text_encoder_offload`` (only in offload modes), ``prompt_switch_peak``
and ``steady_state_peak``.

Generated FPS is reported from wall-clock per :meth:`process_frame_with_pipeline`
call; interpolated FPS is reported as a labeled SCALING of generated FPS by
the interpolation factor, NOT a direct measurement of what the live server
would send.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from . import FLUXRT_REVISION

# Exact try-on prompt used by server/live_server.py (do not drift from it).
TRYON_PROMPT = (
    "The person is wearing the clothing item from the reference image. "
    "Keep the face, pose and background unchanged."
)

# Extra prompts for the prompt-switch benchmark. All short, bounded <600 chars.
PROMPT_SWITCH_SET = (
    TRYON_PROMPT,
    (
        "Replace the upper-body clothing with ONLY the reference garment. "
        "Keep face, hands, pose and background unchanged. Long sleeves cover the arms."
    ),
    (
        "Fit the reference blazer closed over a plain shirt. Preserve the "
        "person's face, hair and background."
    ),
)

NUM_WARMUP_FRAMES = 4
NUM_STEADY_STATE_FRAMES = 20
MODEL_DIRS = ("FLUX.2-klein-4B", "taef2", "RIFE-safetensors")
FIXTURES_ROOT_ENV = "LOWER_GPU_FIXTURES"
DEFAULT_FIXTURES_ROOT = "/app/bench_fixtures"


# ---------------------------------------------------------------------------
# environment preparation
# ---------------------------------------------------------------------------


def link_models(models_root: str, fluxrt_dir: str) -> None:
    """Symlink /models/<name> into FLUXRT_DIR, matching cloud_modal/modal_app.py."""
    for name in MODEL_DIRS:
        destination = Path(fluxrt_dir) / name
        source = Path(models_root) / name
        if destination.exists() or destination.is_symlink():
            continue
        if not source.exists():
            # Some folders (e.g. INT8 companion) may be absent; skip silently.
            continue
        destination.symlink_to(source)


def build_subprocess_config(models_root: str, int8: bool) -> dict:
    """Mirror the FluxRT ``config_with_reference.json`` the live server builds.

    All quality knobs are set to the production values hard-coded in
    ``cloud_modal/modal_app.py`` and ``server/live_server.py``. Any change
    to these invalidates the comparison and should raise a config error
    in :class:`ExperimentConfig`, not be silently tolerated here.
    """
    fluxrt_dir = os.environ.get("FLUXRT_DIR", "/opt/FluxRT")
    with open(Path(fluxrt_dir) / "configs" / "config_with_reference.json",
              "r", encoding="utf-8") as handle:
        config = json.load(handle)
    config.update(
        default_prompt=TRYON_PROMPT,
        default_steps=2,
        default_seed=52,
        resolution={"width": 768, "height": 432},
        reference_image_resolution={"width": 512, "height": 512},
        interpolation_exp=2,
        use_reference_image=True,
        enable_tiny_vae=True,
        enable_spatial_cache=False,
        enable_flow_upscaler=False,
        enable_int8_quantization=bool(int8),
        compile_models=True,
        logging=False,
    )
    # Absolute paths so a wrong cwd cannot silently fall back to a different
    # model folder bundled inside the FluxRT repo.
    config["models_path"] = str(Path(models_root) / "FLUX.2-klein-4B")
    config["int8_models_path"] = str(Path(models_root) / "FLUX.2-klein-4B-int8")
    return config


# ---------------------------------------------------------------------------
# pipeline construction
# ---------------------------------------------------------------------------


class _DummyValue:
    """Stand-in for multiprocessing.Value in our in-process benchmark."""

    def __init__(self, initial):
        self.value = initial


def build_pipeline(experiment, models_root: str, status_log_path: str):
    """Construct, init and load a :class:`LowerGpuInference` in-process.

    Returns the loaded instance. The caller is responsible for setting a
    reference image before calling ``process_frame_with_pipeline``.
    """
    from .runtime import LowerGpuInference  # imports torch

    fluxrt_dir = os.environ.get("FLUXRT_DIR", "/opt/FluxRT")
    link_models(models_root, fluxrt_dir)
    os.chdir(fluxrt_dir)
    config = build_subprocess_config(models_root, int8=experiment.int8_transformer)
    inference = LowerGpuInference(
        config=config,
        input_shared_tensor_name="lower_gpu_bench_in",
        output_batch_shared_tensor_name="lower_gpu_bench_out",
        pack_is_ready=_DummyValue(False),
        last_processing_time=_DummyValue(0.0),
        experiment_config=experiment,
        status_log_path=status_log_path,
    )
    inference.init_process_state()
    inference.load_models()
    inference.update_prompt_embeds(TRYON_PROMPT)
    inference.previous_frame = None
    return inference


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def load_garment(path: Path, reference_resolution: dict):
    """Composite a garment PNG onto white and resize to the reference size.

    Same preprocessing the live server applies in ``Live.set_garment``:
    alpha-composite onto white, convert BGR->RGB, resize to the reference
    resolution. Returns a ``PIL.Image.Image`` suitable for
    ``inference.reference_image``.
    """
    import cv2
    import numpy as np
    from PIL import Image

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not read garment image: {path}")
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        raw = (raw[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    elif raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (reference_resolution["width"], reference_resolution["height"]))
    return Image.fromarray(resized)


def load_person(path: Path, out_resolution: dict):
    """Read a person photo and crop/resize to the model's working resolution.

    Mirrors ``live_server.Live.feed``: BGR, ``crop_maximal_rectangle``, then
    resize if the crop is not exactly the model shape.
    """
    import cv2
    from fluxrt.utils import crop_maximal_rectangle

    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Could not read person image: {path}")
    height, width = out_resolution["height"], out_resolution["width"]
    cropped = crop_maximal_rectangle(raw, height, width)
    if cropped.shape[0] != height or cropped.shape[1] != width:
        cropped = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_AREA)
    # Convert to RGB because process_frame_with_pipeline expects RGB input.
    return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)


def iter_fixtures(fixtures_root: Path) -> list[dict]:
    """Return the deterministic set of person+garment pairs to evaluate.

    Pairs are chosen so the manual quality review covers prints, long
    sleeves, closed women's jackets and plain tops.
    """
    garments = fixtures_root / "garments"
    people = fixtures_root / "people"
    pairs = [
        {"person": "person1_plaid_shirt.png", "garment": "tee-doodle-yellow.png",
         "label": "print-shirt_plain-tee"},
        {"person": "person1_plaid_shirt.png", "garment": "blazer-sage.png",
         "label": "print-shirt_closed-blazer"},
        {"person": "img1.png", "garment": "tee-doodle-yellow.png",
         "label": "plain-person_print-tee"},
        {"person": "img1.png", "garment": "blazer-sage.png",
         "label": "plain-person_closed-blazer"},
    ]
    for pair in pairs:
        pair["person_path"] = people / pair["person"]
        pair["garment_path"] = garments / pair["garment"]
        for required in (pair["person_path"], pair["garment_path"]):
            if not required.is_file():
                raise FileNotFoundError(f"missing fixture: {required}")
    return pairs


# ---------------------------------------------------------------------------
# benchmark body
# ---------------------------------------------------------------------------


def _memory_snapshot():
    from .offload import sample_memory
    return sample_memory()


def _reset_peak():
    from .offload import reset_peak_memory
    reset_peak_memory()


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _device_total_memory_bytes():
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        return None


def _pick_max(per_phase: dict, key: str):
    """Return (phase_name, max_value) for the phase with the largest ``key``.

    Phases whose snapshot is missing the key are skipped. Returns
    ``(None, None)`` if every phase is missing data (e.g. CPU-only runs).
    """
    best_name = None
    best_value = -1
    for name, snapshot in per_phase.items():
        if not isinstance(snapshot, dict):
            continue
        value = snapshot.get(key)
        if value is None:
            continue
        if value > best_value:
            best_value = value
            best_name = name
    return (best_name, best_value) if best_name is not None else (None, None)


def _generate(inference, rgb_frame):
    import time as _time
    _sync()
    start = _time.perf_counter()
    out = inference.process_frame_with_pipeline(rgb_frame)
    _sync()
    return out, _time.perf_counter() - start


def _hash_frame(frame) -> str:
    return hashlib.sha256(frame.tobytes()).hexdigest()[:16]


def _save_png(path: Path, rgb_frame) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def _save_meta(path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")


def _label_tag(experiment) -> str:
    return (
        f"{experiment.text_encoder_offload}"
        + ("_int8" if experiment.int8_transformer else "")
    )


def run_all(output_dir: Path, experiment, models_root: str, fixtures_root: Path) -> None:
    import torch
    from .offload import start_memory_sampler, record_event

    status_log = str(output_dir / "status.jsonl")
    sampler_stop = start_memory_sampler(status_log, experiment.report_memory_every_s)
    inference = build_pipeline(experiment, models_root, status_log)
    width = inference.resolution["width"]
    height = inference.resolution["height"]
    ref_resolution = inference.config["reference_image_resolution"]

    tag = _label_tag(experiment)
    record_event(status_log, "pipeline_ready",
                 memory=_memory_snapshot(),
                 text_encoder_device=inference._encoder_device_str())

    # --- Warmup: identical seed, synthetic garment switch to force compile ---
    pairs = iter_fixtures(fixtures_root)
    first = pairs[0]
    inference.reference_image = load_garment(first["garment_path"], ref_resolution)
    inference.previous_frame = None
    warmup_times = []
    _reset_peak()
    for i in range(NUM_WARMUP_FRAMES):
        frame = load_person(first["person_path"], {"width": width, "height": height})
        _, elapsed = _generate(inference, frame)
        warmup_times.append(round(elapsed * 1000, 1))
    # Sync before reading the peak so torch.compile's allocations during the
    # first warmup frames are included; the compile graph tends to be the
    # single largest category after startup.
    _sync()
    warmup_peak = _memory_snapshot()
    inference.memory_peaks["warmup_peak"] = warmup_peak
    record_event(status_log, "warmup_done", memory=warmup_peak,
                 note="includes torch.compile graph allocations from first warmup frames")

    # --- Prompt-switch benchmark: cycle real prompts, record peak ---
    # Sync before and after each timing window so wall-clock reflects the
    # full CUDA work (move + encode + move), not just the kernel launches.
    _reset_peak()
    prompt_switch_wall_ms = []
    for prompt in PROMPT_SWITCH_SET:
        _sync()
        start = time.perf_counter()
        inference.update_prompt_embeds(prompt)
        _sync()
        prompt_switch_wall_ms.append(round((time.perf_counter() - start) * 1000, 1))
    prompt_switch_peak = inference.memory_peaks.get("prompt_switch_peak") or _memory_snapshot()
    record_event(status_log, "prompt_switch_done", memory=prompt_switch_peak)

    # Reset to the main try-on prompt for the steady-state measurement.
    inference.update_prompt_embeds(TRYON_PROMPT)

    # --- Steady-state frame generation + paired PNG outputs ----------------
    _reset_peak()
    pair_reports = []
    frame_hashes: list[str] = []
    all_durations_ms: list[float] = []
    for pair in pairs:
        inference.reference_image = load_garment(pair["garment_path"], ref_resolution)
        inference.previous_frame = None
        frame = load_person(pair["person_path"], {"width": width, "height": height})
        per_pair_ms = []
        for i in range(NUM_STEADY_STATE_FRAMES):
            out_rgb, elapsed = _generate(inference, frame)
            per_pair_ms.append(round(elapsed * 1000, 1))
        # Save ONE representative output per pair (the final frame).
        out_path = output_dir / "paired_outputs" / f"{tag}" / f"{pair['label']}.png"
        _save_png(out_path, out_rgb)
        meta = {
            "pair": pair["label"],
            "person": pair["person"], "garment": pair["garment"],
            "person_sha256": hashlib.sha256(pair["person_path"].read_bytes()).hexdigest(),
            "garment_sha256": hashlib.sha256(pair["garment_path"].read_bytes()).hexdigest(),
            "output_sha256": _hash_frame(out_rgb),
            "frame_ms_p50": round(statistics.median(per_pair_ms), 1),
            "frame_ms_p95": round(sorted(per_pair_ms)[int(len(per_pair_ms) * 0.95)], 1),
            "offload_mode": experiment.text_encoder_offload,
            "int8_transformer": bool(experiment.int8_transformer),
        }
        _save_meta(out_path.with_suffix(".json"), meta)
        pair_reports.append(meta)
        frame_hashes.append(meta["output_sha256"])
        all_durations_ms.extend(per_pair_ms)

    _sync()
    steady_peak = _memory_snapshot()
    record_event(status_log, "steady_state_done", memory=steady_peak)

    # --- Total device memory + overall peak + headroom --------------------
    total_memory_bytes = _device_total_memory_bytes()
    total_memory_mib = (total_memory_bytes // 2**20) if total_memory_bytes else None
    per_phase = {
        "startup_peak": inference.memory_peaks.get("startup_peak"),
        "after_text_encoder_offload": inference.memory_peaks.get("after_text_encoder_offload"),
        "warmup_peak": inference.memory_peaks.get("warmup_peak"),
        "prompt_switch_peak": prompt_switch_peak,
        "steady_state_peak": steady_peak,
    }
    overall_alloc_source, overall_max_allocated = _pick_max(per_phase, "max_allocated_mib")
    overall_reserved_source, overall_max_reserved = _pick_max(per_phase, "max_reserved_mib")
    headroom_mib = None
    if total_memory_mib is not None and overall_max_reserved is not None:
        headroom_mib = total_memory_mib - overall_max_reserved
    overall = {
        "max_allocated_mib": overall_max_allocated,
        "max_allocated_source": overall_alloc_source,
        "max_reserved_mib": overall_max_reserved,
        "max_reserved_source": overall_reserved_source,
        "device_total_mib": total_memory_mib,
        "headroom_mib_vs_total": headroom_mib,
        "headroom_note": (
            "headroom_mib_vs_total = device_total_mib - max_reserved_mib. "
            "Reserved is used (not allocated) because the allocator keeps "
            "reserved segments across frames; a positive value here is the "
            "actual free CUDA memory a safety margin should be judged against."
        ),
    }
    record_event(status_log, "overall_peak_computed", overall=overall,
                 per_phase=per_phase)

    # --- Report ------------------------------------------------------------
    generated_fps = [1000 / d for d in all_durations_ms if d > 0]
    interp_factor = 2 ** int(inference.config.get("interpolation_exp") or 0)
    report = {
        "config_fingerprint": experiment.fingerprint(),
        "config_identity": experiment.identity(),
        # The FluxRT revision we expect (constant from the package) PLUS the
        # text encoder identity (configs + weight fingerprint). Previously the
        # fluxrt_revision field accidentally contained the encoder SHA; it now
        # unambiguously carries the pinned revision.
        "fluxrt_revision": FLUXRT_REVISION,
        "text_encoder_identity_sha256": (
            inference._text_encoder_identity.get("sha256")
            if inference._text_encoder_identity else None
        ),
        "text_encoder_identity": inference._text_encoder_identity,
        "resolution": {"width": width, "height": height},
        "reference_resolution": ref_resolution,
        "warmup_frames_requested": NUM_WARMUP_FRAMES,
        "warmup_ms_per_frame": warmup_times,
        "prompt_switch_prompts": len(PROMPT_SWITCH_SET),
        "prompt_switch_ms": prompt_switch_wall_ms,
        "steady_state_frames_per_pair": NUM_STEADY_STATE_FRAMES,
        "pairs": pair_reports,
        "memory_peaks": {
            **per_phase,
            "overall_peak": overall,
        },
        "fps": {
            "generated_fps_median": round(statistics.median(generated_fps), 2) if generated_fps else None,
            "generated_fps_mean": round(statistics.fmean(generated_fps), 2) if generated_fps else None,
            "generated_frame_ms_p50": round(statistics.median(all_durations_ms), 1) if all_durations_ms else None,
            "generated_frame_ms_p95": round(sorted(all_durations_ms)[int(len(all_durations_ms) * 0.95)], 1)
                if all_durations_ms else None,
            "interpolation_factor_configured": interp_factor,
            "interpolated_fps_scaled_from_generated": (
                round(statistics.median(generated_fps) * interp_factor, 2)
                if generated_fps else None
            ),
            "note": (
                "generated_fps_* is the direct wall-clock FPS of "
                "process_frame_with_pipeline, synchronised around each call. "
                "interpolated_fps_scaled_from_generated is a labeled SCALING "
                "by the configured interpolation factor and is NOT a direct "
                "measurement of what the live server would send over a "
                "WebSocket; RIFE interpolation happens separately in the live "
                "loop and is not exercised here."
            ),
        },
        "notes": [
            "Offline benchmark; no uvicorn, no WebSocket, no pose detection, "
            "no JPEG encode, no RIFE interpolation.",
            "Steady-state uses a fixed seed from the FluxRT config "
            "(default_seed=52); outputs across baseline vs offload runs with "
            "identical config should be bitwise identical to within numerical "
            "noise (reduce ridge/CPU-fallback paths excepted).",
        ],
    }
    (output_dir / "bench_report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8",
    )
    if sampler_stop is not None:
        sampler_stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models-root", default="/models")
    parser.add_argument("--fixtures-root",
                        default=os.environ.get(FIXTURES_ROOT_ENV, DEFAULT_FIXTURES_ROOT))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from .config import ExperimentConfig
    config_path = os.environ.get("LOWER_GPU_EXPERIMENT_CONFIG")
    if not config_path:
        raise SystemExit("LOWER_GPU_EXPERIMENT_CONFIG is not set")
    experiment = ExperimentConfig.read(config_path)
    run_all(args.output, experiment, args.models_root, Path(args.fixtures_root))


if __name__ == "__main__":
    main()
