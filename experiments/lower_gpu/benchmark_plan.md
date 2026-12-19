# Lower-GPU benchmark plan (not executed)

This file is a dry plan. No benchmark has been run yet. Every number
below that is not already recorded in CONTEXT.md is an unknown pending a
paid run and the CLAUDE.md approval procedure.

## Scope

Compare, for each candidate GPU class, the current FluxRT configuration
in two offload modes:

1. **Baseline** (`text_encoder_offload: gpu_resident`, `int8_transformer: false`)
   -- this reproduces what production does today.
2. **Offload** (`text_encoder_offload: cpu_offload`, `int8_transformer: false`)
   -- the primary candidate.

Optional add-on: a third run with
`text_encoder_offload: cpu_offload_cached` to measure how much of the
baseline overhead the persistent prompt cache removes when prompts repeat.

Non-goals for this first round:

- No INT8 A/B. Prior repo evidence already rejected it on quality.
- No resolution, steps, reference-size, interp, JPEG-quality or
  send-FPS change. Any such change is a different experiment.

## Fair-comparison controls

All runs must share:

- FluxRT revision `32206e8255b085b9075e05d389781bcbc728d513`.
- `--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20
  --width 768 --height 432` (production) OR 432x768 for phone.
- `enable_spatial_cache: false`, `reference_image_resolution: 512x512`.
- Same seed (`default_seed: 52` in the FluxRT config).
- Same synthetic input generator (`bench_runner._synthetic_frame`), same
  warmup count (4) and measure count (20).
- Fresh container per run: `single_use_containers=True` on the batch.
- `TORCHINDUCTOR_CACHE_DIR` set per GPU class: Inductor graphs are
  architecture-specific; mixing them across classes contaminates compile
  time measurements. Suggested layout:
  `/models/inductor-cache/<fluxrt_rev>/<gpu_class>/<resolution>/`.

## Metrics the comparison must report

Every run produces one `bench_report.json` (one resident pipeline per
invocation) plus `status.jsonl` and one PNG per person-garment pair.
The operator pastes the following into the comparison table:

- `fps.generated_fps_median`, `fps.generated_fps_mean` — base FPS from
  synchronised wall-clock around `process_frame_with_pipeline`. NOT
  multiplied by the interpolation factor.
- `fps.interpolated_fps_scaled_from_generated` — generated FPS multiplied
  by the configured interp factor. Explicitly labeled as a scaling, not
  a measurement of what the live server would send.
- `fps.generated_frame_ms_p50`, `fps.generated_frame_ms_p95`.
- `memory_peaks.startup_peak` — after `load_models` finishes, before any
  compile graph has allocated.
- `memory_peaks.after_text_encoder_offload` — only present in offload
  modes (equals `startup_peak` under the new CPU-first load policy
  because the encoder never resided on CUDA).
- `memory_peaks.warmup_peak` — **includes torch.compile graph
  allocations** from the first warmup frames; usually the single largest
  phase after startup.
- `memory_peaks.prompt_switch_peak` — the tightest moment when a prompt
  changes (encoder moves to GPU for one encode).
- `memory_peaks.steady_state_peak` — the peak during the per-pair
  steady-state loop.
- `memory_peaks.overall_peak` — max across all phases, with
  `max_allocated_source`/`max_reserved_source` naming the winning phase,
  plus `device_total_mib` and `headroom_mib_vs_total`
  (= `device_total_mib - max_reserved_mib`). Judge card fit by headroom,
  not by `max_allocated_mib`: the allocator keeps reserved segments
  across frames.
- `prompt_switch_ms` — list of wall-clock ms per prompt change.
- `pairs[*]` — per-pair output SHA, median and p95 ms, plus the person
  and garment file hashes so a reviewer can be sure both runs used
  identical inputs.
- `text_encoder_identity.sha256` — proof the same model folder was used
  on both sides of the A/B.
- `summary.json.actual_gpu`, `total_memory_gib` — proof of the device.

For webcam-session measurements (a separate later step using
`tools/probe_lower_gpu.py`), add:

- `received_fps`, `frame_timestamp_age_ms_p50/p95`,
  `ack_round_trip_ms_p50/p95` (already produced by that script).
- Note: timestamp age is NOT motion-to-photon latency. True end-to-end
  latency needs a camera-and-screen video recording.

## Garment-quality observations (manual, not FPS/memory)

The brief asks us to compare garment detail, text/logos, sleeves, hands,
motion consistency, original-shirt print leakage and women's jacket
open/closed state. Those are **human-eye** judgements over a shared set
of prompts and reference garments; they cannot be automated here.

Recommended minimum manual set, matching the live catalog:

- At least one printed-tee reference (prints + text/logo).
- One women's blazer with intended **closed** front (e.g. `blazer-sage`).
- One men's long-sleeved shirt (sleeve coverage).
- One hooded jacket (hood preserved).
- One bottom (full-length) to probe trousers-vs-shorts behaviour.
- One upload with a model-worn garment (prep flow).

Each item evaluated across the same two or three test people and the
same still-vs-moving movements. Only after the GPU-side FPS/VRAM pass
should a separate human-judgement pass follow, with the same inputs.

## Ordered commands (NOT RUN; subject to CLAUDE.md approval)

### 1. Local-only engineering check (free)

```powershell
cd D:\Downloads\ring_virtual_tryon\clothes_tryon
python -m experiments.lower_gpu.manage syntax
python -m experiments.lower_gpu.manage describe --config experiments/lower_gpu/experiment.json
python -m unittest experiments.lower_gpu.test_config
```

`manage.py` imports no torch or Modal. The unit tests touch only
`config.py`.

### 2. Per-GPU-class benchmark (paid; needs approval each time)

The first class to try is a **24 GiB cloud card** (L4 or A5000 if the
region has capacity). Rationale: it is the smallest realistic candidate
and will clearly show whether offload makes us fit.

```powershell
# Baseline, L4
$env:LOWER_GPU_APP_NAME = "fynd-tryon-lowgpu-l4"
$env:LOWER_GPU_SPEC = "L4"
$env:LOWER_GPU_MARKERS = "L4"
$env:LOWER_GPU_MIN_VRAM_GIB = "20"
modal deploy cloud_modal/lower_gpu_trial.py
modal run cloud_modal/lower_gpu_trial.py `
    --config experiments/lower_gpu/experiment.json `
    --minutes 15

# Offload, L4
# Edit experiments/lower_gpu/experiment.json: set text_encoder_offload to
# "cpu_offload", gpu_label to "L4", gpu_memory_gib_hint to 24.
modal run cloud_modal/lower_gpu_trial.py `
    --config experiments/lower_gpu/experiment.json `
    --minutes 15

modal app stop fynd-tryon-lowgpu-l4 --yes
```

Each `modal run` writes a `summary.json` into the
`fynd-tryon-lowgpu-results` volume under the run id. Pull it locally
with `modal volume get fynd-tryon-lowgpu-results <run_id>/summary.json`
and feed it into:

```powershell
python -m experiments.lower_gpu.manage report --path <local_path_to_run_dir>
```

### 3. Live webcam probe (separate, paid, after step 2 passes)

Deploy a live app under the same `fynd-tryon-lowgpu-*` name with
`LOWER_GPU_EXPERIMENT_CONFIG` pointing at the chosen config, then run
the existing probe:

```powershell
python tools/probe_lower_gpu.py `
    --app fynd-tryon-lowgpu-l4 `
    --host <profile>--fynd-tryon-lowgpu-l4-live.ap-south.modal.run
```

The probe script already stops the trial app on exit. It uses synthetic
motion, so it measures FPS and timestamp age, NOT garment quality.

## Honest evaluation of the MPEG experiment

The MPEG experiment in `experiments/mpeg_diffusion/` has:

- 18 cloud CPU checks passing.
- Local eager-vs-native parity path implemented.
- Fitted-map calibration path implemented.
- **Zero GPU inference ever completed.** All three Mumbai windows
  (L40S, A100-80GB, A100/RTX-PRO-6000 fallback) timed out without a
  container being allocated. See
  `experiments/mpeg_diffusion/STATE.json`.

Therefore the MPEG experiment, at this moment, has:

- No measured speedup.
- No measured VRAM saving.
- No measured quality comparison.

It should not be counted as a "lower-GPU" candidate until a window
actually allocates and produces the parity + comparison reports. The
lower-GPU experiment in this directory is a **different** approach
(VRAM footprint, not compute path) and is intentionally kept separate
from it so a failed MPEG allocation does not invalidate our
offload-based results and vice versa.

## First-experiment recommendation

Run step 2 against a **24 GiB cloud card (L4 or RTX A5000)** with the
**`cpu_offload`** config, after running the baseline on the same card.

**Success criteria for the first experiment:**

- `summary.json` reaches phase `complete` with `gpu_identity_ok=true`.
- `measure_report.json.memory_snapshot_end.max_allocated_mib` is <=
  the card's VRAM minus a 2 GiB safety margin.
- `measure_report.json.generated_fps_median` is within 15% of the
  baseline run on the SAME card (so the offload itself is not hurting
  the compute path).
- The difference between the baseline and offload runs on the same card
  for `memory_after_load.allocated_mib` is at least 4000 MiB (the
  expected saving is 5-7 GiB; anything under 4 GiB would mean the
  encoder weights were not where we thought they were).

If step 2 passes on L4, repeat on RTX PRO 6000 Blackwell (48 GiB) with
the same configuration to confirm the live workflow behaves identically
there before any user-facing deployment.
