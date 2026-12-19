# MPEG-inspired FLUX experiment

## Engineering update, 2026-11-21 (no deployment, no paid run)

Improvements landed in the three batch trial scripts and the offline runner:

- **Shared helpers**: `cloud_modal/mpeg_trial_core.py` holds `validate_id`,
  `unpack_inputs`, the trial phase vocabulary, a GPU-identity check that
  requires BOTH a device-name marker and a minimum VRAM threshold, and a
  helper that preserves an exception's original class in the saved summary.
  The three trial scripts (`mpeg_trial.py`, `mpeg_trial_a100.py`,
  `mpeg_trial_flexible.py`) each still define their own `App`,
  `modal.Dict` and GPU spec, so historical run state remains isolated.
- **Phase tracking**: each trial now writes a short series of phase records
  to its control dict. A reader can distinguish *CPU preflight passed* from
  *GPU allocated*, *GPU identity verified*, each `running:<phase>`,
  `complete`, `allocation_timeout`, `stopped` and `failed:<ExcClass>`. CPU
  preflight success is no longer confusable with a GPU validation signal.
- **Exception class preserved**: the batch no longer rewraps every error as
  `RuntimeError("Experimental batch failed: ...")`. A controller
  `TimeoutError` now stays a `TimeoutError`, visibly distinct from a model
  crash.
- **Absolute deadline echoed**: the trial record carries the caller's
  `stop_deadline` so a continuation can prove it inherited (not reset) the
  original window.
- **Offline runner**: `run.py` records the GPU name and memory immediately
  after import, so a later crash still identifies the device. Failures
  record `error_class` (fully qualified) alongside `error_type`.
- **Safe report inspection**: `manage.py report --path <result_dir>` reads
  a saved `summary.json`/`report.json` and prints a short structured
  answer. The action imports no torch/Modal; it cannot accidentally
  invoke cloud compute.

The engine audit found no correctness bug in `engine.py`, `attention.py`
or `maps.py`. Limitations remain explicit: the fixed high-resolution ROI
can miss hands/sleeves, and no speed or quality improvement has been
demonstrated yet.

## Current result: alternative GPU window ended without allocation

The November 20 Mumbai alternative-GPU window expired at its original
**19:47:17 IST** deadline. A100-80GB requests, a lower CPU reservation, and
finally one request accepting A100-80GB or RTX-PRO-6000 all remained queued.
These were sequential requests within the same window, not concurrent GPUs.

**18 cloud CPU checks passed; no GPU inference ran.** No full-model parity,
calibration maps, comparison pictures, quality findings or FPS results exist.
The final app stopped at **19:47:24 IST**. Read-only verification at
**19:49:27 IST** confirmed zero workspace containers and zero GPU backlog,
workers and running inputs; the cloud control record is closed/finished.

Private evidence: `artifacts/flex-b4cf9b4bf61343b886aa3a790a450c83/`.
The original application remains unchanged and the experiment is isolated.
No additional paid request is authorized by this status update. The next
step is to explain the allocation failures and agree on a useful testing
approach before another paid run. Read-only billing checked at 20:01 IST: this alternative window recorded $0.01704987; all seven photo-test apps across the three windows total $0.04797201, CPU/memory/network only with no GPU charge line. Recent usage can update. Evidence: `artifacts/billing-check-20261120-latest.json`.

## Earlier L40S result: retry stopped, no GPU allocation

The approved November 20 retry ended at the original **19:17:42 IST** deadline.
Modal again could not allocate a Mumbai L40S. The final app stopped at
**19:17:46 IST**; zero workspace containers, GPU backlog, workers and running
inputs verified. No GPU inference, full-model parity, fitted maps, paired
outputs, quality assessment or FPS measurement took place.

**18 cloud CPU checks passed.** Exact-input visual review found a fixture bug:
the old portrait-to-wide crop left mostly faces visible. Cancelled the queued
original request and verified its app stopped before continuing with corrected
inputs. The builder now uses aspect-preserving gray padding so faces, whole
shirts and arms remain visible. Added and passed two geometry checks. Old
inputs are preserved; the corrected contact sheet was manually reviewed.

The corrected continuation kept the same absolute cloud deadline and the same
$2.50-before-tax allowance. It did not reset the approved 20-minute window or
run a second GPU concurrently. The optional `--stop-deadline` is enforced by
the controller/watchdog and checked again before GPU submission. Progress
output now reports remaining seconds when resuming an existing deadline.

Current private bundle: `artifacts/smoke-inputs-v2-pad.zip` (3,229,213 bytes),
SHA-256 `f8a2a6dd9b75f33c8e6bdf1cf3f0bd6cebc9df3a50f82d98a076dd7052b8f2d8`.
Review: `artifacts/input-review-v2-pad.jpg`.
Final run: `900c94c39f9a4c948fb1d93db174cace`, app
`ap-g8t08zxvfc8AKa8pX60dBA`. Private outcome, logs, cleanup evidence and billing:
`artifacts/l40s-900c94c39f9a4c948fb1d93db174cace/`.

Recorded cost for this approved retry window (original queued app plus
corrected continuation): **$0.01519343**, CPU/memory/network only; no GPU cost
line. Recent usage may update; this is not a card-payment record or final
invoice. Earlier approved attempts are excluded from this figure.

All 455 normal application files and their local backup still match. Default
mode remains baseline; no normal deployment or public link changed. Another
paid attempt, different GPU or webcam run needs a new quote/approval. Consider
a different Mumbai GPU capacity pool before repeating L40S allocation again.

The user's instruction is to finish the engineering first, keep it separate,
and test later. Nothing in the regular site, GPU deployment, protected live
servers, viewer access or garment preparation imports this experiment.

## Saved baseline and return path

`baseline-lock.json` records the SHA-256 of the current runtime files, frontend
source, catalog images and built share site, including pre-existing uncommitted
work. Its `local_snapshot` points to an ignored `artifacts/baseline-.../files/`
copy. It contains no `.env`, API credentials or private convenience HTML.
The backup is local; Git will keep only the manifest and experiment source.

To return to the existing implementation, use the existing normal deployment
and `cloud_modal/launch_live.py`. Neither normal app was modified or redeployed.
There is no production feature flag to undo: the experiment has its own entry
points. Do not reset the working tree; it already contained substantial other
work before this experiment. To inspect drift from the saved baseline:

```powershell
# From clothes_tryon. These are local CPU bookkeeping, not AI inference.
python -m experiments.mpeg_diffusion.manage baseline-status
```

The last requested demo settings are recorded in the manifest: B200 in Mumbai,
768x432 laptop / 432x768 phone, 2 steps, tiny VAE, interp 2, JPEG 92, send FPS 20,
512x512 garment reference, spatial cache off. Some old source defaults differ;
do not start a normal run by guessing environment variables. Last confirmed GPU
state of the normal GPU apps was stopped before this isolated batch request;
the batch does not redeploy or invoke those apps.

## What the code implements

1. The first step runs a complete target at approximately half width/height.
   The camera reference and garment reference keep their original resolutions.
2. The clean low-resolution estimate is decoded, resized and re-encoded by the
   same VAE. The chosen high-resolution region is initialized using the actual
   next FLUX flow sigma and the same seeded HR noise.
3. Remaining steps project and run MLPs on `[LR target, HR ROI, full references]`.
   Text, LR and reference queries attend to their native complete LR context.
   HR queries attend to a virtual full HR target and the common text/reference
   context. Missing HR keys/values come from fitted per-layer, per-head,
   four-child affine maps; native ROI entries replace the inferred entries.
4. Keys are mapped after head normalization and before RoPE. Virtual children
   are rotated at actual FLUX HR coordinates; H3's normalized RoPE is not copied.
5. The final LR image is upscaled by the same VAE, feathered with the HR ROI in
   latent space, then decoded once at the final resolution.
6. Odd grids are supported explicitly: 432 pixels is 27 HR token rows, so the LR
   grid has 14 rows; invalid virtual children are excluded from attention.

`experiment.json` defaults to `mode: baseline`. Mixed mode **refuses to run**
without a compatible FLUX calibration file. H3 maps, placeholder/identity maps,
changed dimensions, changed steps, changed VAE and a different pinned source
are refused. The first prototype supports the existing tiny VAE only; the
stochastic full VAE path would need separate sampling/parity work. No paid
service or model download occurs on import.

## Files

| File | Purpose |
|---|---|
| `config.py`, `experiment.json` | Validated settings, fixed ROI, token accounting |
| `source-lock.json` | Pinned public FluxRT revision and core source hashes, normalized from CRLF to LF |
| `baseline-lock.json`, ignored `artifacts/` | Current application baseline and local backups |
| `attention.py` | Two-track attention processors, scoped to one model and restored on exit |
| `maps.py` | Paired per-head ridge fits and strict safetensors loading |
| `engine.py` | Shared eager baseline, LR warmup, flow re-noising, sparse HR track, VAE stitching |
| `loading.py` | GPU-only cached-weight loader, offline model access |
| `run.py` | Native parity, calibration and held-out core-pipeline comparison; explicit GPU commands |
| `test_config.py`, `test_inputs.py`, `test_tensors.py` | Layout, preserved input geometry and small cloud CPU tensor checks |
| `build_test_bundle.py`, `TEST_PLAN.md` | Private smoke-test fixtures/provenance and bounded-run proposal |
| `runtime.py`, `launch_experiment.py` | Separate spawn-compatible live adapter for a future isolated app |
| `manage.py` | Free snapshot, source inspection and syntax commands |

## Important differences from the paper

This is **MPEG-inspired engineering**, not a reproduction of the trained paper.
We keep a complete LR track, fit only upward K/V maps, use a fixed center box,
and use an untrained VAE round trip plus feathering instead of the learned
mixed-resolution decoder. We do not fine-tune the DiT or train a region head or
resolution embeddings. The paper's results cannot be assigned to this code.

The default HR box covers the center half of the image, full height. It is a
fixed feasibility region, not a person detector: the person, hands or sleeves
can leave it. **It does not guarantee full garment/person detail.** Enlarge the
box for quality comparison; a large ROI can remove all compute savings. The
first implementation deliberately avoids dynamic shapes and pose tracking.

The unchanged camera and garment references, text, virtual full HR K/V, two
attention calls, map projections and two extra VAE round trips all cost time.
For the default landscape settings and 512 text tokens, token accounting shows
4,128 baseline projection tokens/step; the warmup uses 3,168 and the mixed step
uses 3,816. Across two steps that is about **84.6% of baseline projection tokens**,
not an FPS prediction. Attention work has a different shape and may cost more.
Compiled native FluxRT may still be substantially faster than this eager code.

The initial benchmark intentionally uses eager execution for both modes. No
claims about production speed, multi-user capacity, reduced cold starts,
cheaper GPUs, jacket fronts or original-shirt print leakage are established.

## Engineering checks (no GPU)

The local upstream checkout is ignored. To reproduce it in a fresh clone:

```powershell
git clone --no-checkout https://github.com/tensorforger/FluxRT.git experiments/mpeg_diffusion/upstream/FluxRT
git -C experiments/mpeg_diffusion/upstream/FluxRT checkout --detach 32206e8255b085b9075e05d389781bcbc728d513
python -m experiments.mpeg_diffusion.manage inspect
python -m experiments.mpeg_diffusion.manage syntax
python -m experiments.mpeg_diffusion.manage baseline-status
```

These inspect text/config/hashes only; they do not import torch or Modal,
allocate GPU resources, load weights, run tests, start a server or call an API.
Tests were added after the user subsequently requested testing. Run them with
`python -m unittest experiments.mpeg_diffusion.test_config experiments.mpeg_diffusion.test_inputs experiments.mpeg_diffusion.test_tensors -v`;
tensor tests skip if PyTorch is absent. They use CPU tensors, never allocate a GPU.

## Additional GPU work: approval required before running

The approved L40S window has ended; it does not authorize another batch. `CLAUDE.md` requires
a cost estimate and explicit approval before another paid run, deployment or
warmup. Webcam testing and B200 execution have no approval.

GPU prerequisites: Python 3.12+, the pinned FluxRT source and dependencies,
the existing cached model parent (for example `/models` on Modal), and separate
private calibration/evaluation camera frames. Do not add people/photos, model
weights, fitted maps, prompts or results to Git. Everything under `artifacts/`
is ignored. The offline runner does not provision a provider; the separate
Modal batch wrapper supplies a cloud deadline that covers allocation/startup
and calibration, plus exact-call cancellation and a single-use container.

After that approval, the intended commands **inside the provisioned GPU runtime**
are (paths are examples, not uploaded files):

```bash
# Use at least 8 varied calibration frames, preferably several people and
# several separately calibrated garment runs before generalizing results.
# The initial CLI accepts one garment/prompt per run; it does not merge runs.
python -m experiments.mpeg_diffusion.run calibrate \
  --models /models --frames /private/calibration --garment /private/garment.png \
  --prompt-file /private/prompt.txt --output experiments/mpeg_diffusion/artifacts/calibration-001

# Different frames, including motion/prints/women's open and closed jackets.
python -m experiments.mpeg_diffusion.run compare \
  --models /models --frames /private/evaluation --garment /private/garment.png \
  --prompt-file /private/prompt.txt \
  --maps experiments/mpeg_diffusion/artifacts/calibration-001/maps.safetensors \
  --output experiments/mpeg_diffusion/artifacts/comparison-001
```

Calibration captures paired native LR/HR teacher K/V at the actual switch
state, with the same camera/garment/prompt. It samples complete 2x2 cells,
accumulates float64 ridge normal equations on CPU, and writes safetensors plus
configuration/model metadata and input hashes. These are fitted experimental
maps, not pretrained or quality-approved maps. A one-garment calibration is
limited; portability across people, poses, prompts and garments is unproven.

Comparison rejects exact calibration/evaluation frame reuse, alternates mode
order, excludes explicitly executed first-use warmup, saves paired PNGs,
records synchronized core pipeline time and CUDA memory, and distinguishes
genuine generated FPS from RIFE/display FPS. Close frames can still be similar
despite different hashes; curate a genuinely separate evaluation set. Timings
exclude RIFE, JPEG, network, server pose and camera motion latency. Both modes
share one resident base model and maps during comparison, so memory peaks are
not estimates for separate production deployments. A report survives failure.

### Gate before any webcam deployment

1. Check the experiment's eager baseline matches native pinned FluxRT output
   and settings for fixed inputs/seeds. This has **not** been run.
2. Fit compatible maps; inspect held-out output and actual speed against both
   eager and compiled native baselines. Include actual varying references,
   text/prints, sleeves, coat hems, jacket opening state and temporal flicker.
3. If worthwhile, add an independently bounded webcam app named
   `fynd-tryon-mpeg-*`. An offline batch trial is now defined separately in
   `cloud_modal/mpeg_trial.py`; both approved L40S windows ended without allocation. No MPEG webcam
   deployment is included/enabled; further paid execution needs cost approval. The live launcher
   refuses the existing production app names and preserves JPEG 92/send FPS 20.
4. In that isolated container, copy the experiment package/source locks plus
   the unchanged existing launcher/server to their documented `/app` paths,
   set `APP_NAME`, `FLUXRT_DIR` and `MPEG_EXPERIMENT_CONFIG` explicitly, and use
   `python -m experiments.mpeg_diffusion.launch_experiment --site /app/site --pose-model /app/pose_landmarker_lite.task`.
   Leave the regular app and public links on their existing launcher.
5. Add compilation and a stable pose-driven region only after the math and
   quality comparison passes. If mixed mode regresses, keep the regular path.

Research sources and attribution: [THIRD_PARTY.md](THIRD_PARTY.md).
