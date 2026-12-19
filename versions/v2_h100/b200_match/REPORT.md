# REPORT: H100 to match B200 quality, as close as possible on smoothness/speed

## Part A (10 December): per-session tuning on one running server - DONE, free, local

All options change on ONE running server (page address, read at load; pacing
also as a message), defaults exactly as the 9 December run, active values in
the `?bench=1` panel and in the downloaded report, out-of-range values rejected.

| Setting | Page address | Default (9 Dec) | Where it acts |
|---|---|---|---|
| Crossfade length | `&fade=0\|80\|150\|250` | 250 adaptive | browser draw only |
| Upload JPEG floor | `&jpegmin=0.5..0.8` | 0.5 | browser rate control (hard 0.5-0.8 bounds stay) |
| Camera frames in flight | `&inflight=2..6` | 4 | browser send gate |
| Frame pacing | `&pacing=paced\|immediate_original` | paced | engine scheduler, switchable mid-session via `{"type":"display"}` (no reload; tested) |

Also done: the live run now launches with `--pose-mode on_demand` AND the
self-verifying `--cache-garment-latents` (bit-exact, proven on the 9 Dec run);
`--noop-pipeline-profile` still only when that run's Phase B proves identical
pixels. New stage breakdown in every downloaded report (browser encode, upload,
server wait, model, interpolation, pacing, pose, server JPEG, publish-to-send,
download, decode, draw - each labelled measured or estimate; browser and server
clocks are NOT assumed to agree, an explicit offset estimate is included).
New operator setting `--skip-bench` (OFF by default): skips the offline B200
benchmark so a shorter window is all live time.

**Item 5 finding (pose wait), reported as agreed - nothing changed:** for
long-sleeve and trouser garments the body pose stays on the send path
(~34.8 ms moving average measured on 9 Dec). A no-delay design exists in
principle (compute the pose once per generated batch during the pacing window,
deliver late poses as a follow-up message, bounded guarded-draw wait), but it
changes guard semantics - interpolated frames would reuse their batch
original's pose, and in immediate pacing a late pose could let one frame draw
unguarded. Per instruction this stays unimplemented; pose remains synchronous
and exactly matched to its own picture.

**Dropped by instruction:** torch.compile mode comparison.

**Checks after Part A (all ran):** 97 Python + 91 frontend tests pass (14 new:
overrides parsing/rejection, jpegmin floor incl. exact default-behaviour
equality, runtime pacing switch without reload, invalid pacing refused,
published_at metadata, skip-bench on/off/wiring), tsc + Vite build + bundle
hashes pass, 461 protected V1/initial-V2 hashes intact, loopback Pod rehearsal
(real bootstrap + operator incl. image download) passes inside the suite.
Not run: any GPU/cloud (balance ~$3.66, below Runpod's ~$4.40 one-hour
minimum - a top-up is needed before Part B).

### Part B test sheet (one setting at a time, user's priority order)

Each step: same movements - 10 s still, 10 s fast arm waves, lean in and out,
one LONG-SLEEVE garment, 2-3 garment switches - then **download the report**
(bench panel button) before changing anything. Links = the private link plus:

| # | Address addition | What to look for |
|---|---|---|
| 1 | *(nothing - control)* | fade 250: today's ghosting on fast arm waves |
| 2 | `&fade=80` | ghosting gone? smoothness still acceptable? |
| 3 | `&fade=0` | sharpest motion; does it look steppy? |
| 4 | `&jpegmin=0.7` | sharper input; does delay or in-flight skipping rise? |
| 5 | `&inflight=6` | more new AI pictures/s? or just older pictures (higher delay)? |
| 6 | `&pacing=immediate_original` | lower delay vs visible choppiness |
| 7 | *(time left: combine winners, one addition at a time)* | |

What the numbers cannot show: ghosting and "feels sharper" are visual verdicts -
the recording + your judgement decide; the stage table's upload/download and
pacing values are estimates (half round trips, cross-process clocks).

### Part B quote (NOT approved; re-check price and balance first)

- GPU: 1x NVIDIA H100 80GB, Runpod AP-IN-1 (last seen $4.39/h, re-check at approval).
- `--skip-bench --minutes 30`: setup ~8-9 min + live capped ~20 min; estimate
  **~$2.20** (30 min x $4.40/h incl. disk), allowance $3, one attempt, automatic
  shutdown, zero-Pods + $0/h verification afterwards.
- **Blocker: balance ~$3.66 < Runpod's ~$4.40 one-hour credit minimum. A top-up
  (~$1-5) is needed before this run can start.**


Status, 9 December 2026: **Steps 1-5 complete, free and local. No cloud call,
no spend, no GPU started. Step 6 (one measured H100 run) is prepared and
rehearsed locally but NOT run; it needs a fresh price/balance check and an
explicit yes.** Every protected folder is unchanged (V1 222/222 and initial V2
239/239 manifest hashes verified; V3/legacy untouched by this work).

## 1. Files created or changed, and why

All new work lives in `versions/v2_h100/b200_match/`. No file outside this
folder was modified except `CONTEXT.md` (status note, required by repo rules).

| File | Origin | Why |
|---|---|---|
| `config.py` | adapted from latency_stability | default profile `baseline` (Step 3), `gpu_resident` required (Step 2), `load_switches` validation for the Step 4 flags |
| `profiles/*.json` | copied, 1 field changed | `text_encoder_offload: gpu_resident` |
| `switches.py` | new | Step 4 implementations: no-op upstream `profile()`, `torch.compile` mode wrap, `GarmentLatentCache` (verified bit-exact reuse; installed as an instance attribute - the upstream pipeline file is not copied or rewritten) |
| `engine.py` | adapted | applies switches in the worker; invalidates the garment-latent cache on conditioning/session change; `scheduler_mode` in `schedule()` (default `paced` = unchanged B200-like pacing) |
| `server_h100.py` | adapted | default profile `baseline`; `--pose-mode sync|on_demand` with `pose_should_run()`; handles the page's `{"type":"pose_need"}`; switches echoed in `ready.info` |
| `launch.py` | adapted | writes a `gpu_resident` experiment config; Step 4 CLI flags; passes `V2_B200_SWITCHES` |
| `stability.py` | copied unchanged | profile compatibility |
| `prepare.py` | adapted | also bundles `switches.py`, `bench_b200.py` and the exact B200 bench fixtures (2 garments from the frozen V1 payload, 2 private person photos, hash-pinned) |
| `bench_b200.py` | new | Pod-side offline benchmark: one model load; Phase A reproduces the B200 reference protocol (gpu_resident, seed 52, same 4 pairs, PNG per pair); Phase B (only if time remains, same loaded model) measures `noop_pipeline_profile` and `cache_garment_latents` off/on and checks pixels are identical |
| `compare_b200.py` | new | local, free: per-image MAE/RMSE/max/PSNR against the frozen B200 PNGs + side-by-side HTML for human review |
| `site/` (src copy) | adapted | `defaultPolicy` = baseline; `core/poseNeed.ts` (+`pose_need` protocol message, sent on garment change and warp toggle) |
| `runpod/` | adapted | Pod name format kept (`fynd-tryon-v2-runpod-<12 hex>`; `api.py`/`bootstrap.py` still enforce it); Pod runs the benchmark FIRST; `/results` listing + `/artifact` download endpoints; `manage.py download_results` pulls everything home hash-verified BEFORE the live window and best-effort on failure; loopback rehearsal mode (only without `RUNPOD_POD_ID`). **Resilience rules (all tested): the bench is bounded by ITS OWN budget with a process-group kill on timeout (`provision.run_with_budget`); a bench or download failure is logged and the live window still opens (`provision.run_bench_guarded`, `manage.download_results_guarded`); missed images are retried after the live link is ready and again before the program exits, and a persistent loss is reported plainly (`manage.retry_results_download`, `results_never_downloaded`). Live switches: `--pose-mode on_demand` always; `--noop-pipeline-profile` only when Phase B proved identical pixels** (`provision.live_switches`) |
| `tests/` | copied + new | engine/live/stability suites; `test_b200_parity.py` (Step 1 drift tests), `test_step4_switches.py`, `test_runpod_rehearsal.py` (real bootstrap+operator on 127.0.0.1 with a stand-in model, including the image download), `check_local.py` |

## 2. Parity differences found (Step 1)

Full audit with evidence: [`PARITY.md`](PARITY.md). Summary:
- **Identical already** (now pinned by failing tests): camera crop/resize/colour
  order; upload JPEG quality including the automatic lowering (same constants
  0.75 start, 0.50-0.80 bounds, 200/80 ms thresholds); garment decode,
  transparency-onto-white (the float-cast difference is arithmetically identical
  under NumPy 2.2.6 - parity, not a fix), 512x512/0.94/JPEG-0.9 reference; all
  17 instruction sentences and the default prompt; 600-char cap; seed 52;
  2 steps; 768x432; tiny VAE; spatial cache off; output JPEG 92; send cap 20.
- **Fixed**: text encoder now `gpu_resident` (B200 mode; also removes the
  measured B200 offload-vs-resident pixel deltas of MAE 0.24-0.44 and the
  3.1-3.6 s garment-instruction pause); display behaviour now `baseline`
  (4x interpolation, 4 in flight, fading, 700 ms hold) on server and page.
- **Kept, documented**: atomic conditioning message (same content, no race);
  the Runpod relay (~0.5 s RTT in the 9 Dec test) is environment, not code.

## 3. Test output (local, free)

```
python: PASS      73 tests, 0 failures, 0 errors   (tests/run_tests.py; external network blocked)
frontend: PASS    77 tests, 0 failures             (vitest; includes poseNeed + parity-affected suites)
build: PASS       tsc --noEmit + vite build + bundle with per-file hashes
protected: V1 222/222 and initial V2 239/239 manifest hashes match (prepare.py + freeze verify)
credential scan: 0 files flagged
```
Reports: `LOCAL_CHECKS.json`, `reports/local_tests_*/`. The Runpod rehearsal
test exercised: bootstrap guard/upload/install, stand-in provision writing
results, `/results` listing, hash-verified download of every artifact
(the pre-shutdown step), traversal + wrong-token refusal, `/stop` shutdown.

## 4. H100 against B200

| Measure | B200 reference | H100 (this copy) | Status |
|---|---|---|---|
| Garment identity / text / patterns / closures / sleeves / face / pose / background | reference PNGs saved (4 pairs, seed 52, gpu_resident) | side-by-side + difference numbers via `compare_b200.py` | **not measured** - needs the Step 6 run and a human review; exact pixel equality across GPUs is not expected and no formal accuracy score exists |
| Model ms per picture (offline, same inputs) | **measured** 76.4 ms p50 (13.09 FPS median) | expected ~125-155 ms (from the 9 Dec live `pipeline_ms`); Step 4 switches may reduce it | **not measured** (estimate) |
| New pictures per second (live) | **measured** ~9.1 (earlier live session) | 2.9 measured on 9 Dec, but the GPU was input-starved behind the relay at 2 in flight; with `baseline` (4 in flight) and the model at ~140 ms, ~6.5-7.0 is the realistic ceiling | **not measured** in this configuration (estimate) |
| Camera-to-screen delay | not recorded for B200 live | 1065 ms median measured 9 Dec through the relay with `latency` profile | **measured only for the old config**; new config not measured |
| Garment-switch time | **measured on B200**: 32-38 ms resident vs 3.1-3.6 s offloaded | expected ~30-60 ms resident | **not measured** on H100 |
| VRAM | **measured** 15,699 MiB peak resident on B200 | expected similar; H100 has 80 GB | **not measured** |

**Honest statement on the speed goal**: an H100 has roughly half a B200's
compute and memory bandwidth. With unchanged weights, 2 steps and 768x432, the
H100 cannot reach B200's 13.09 offline / ~9.1 live generated FPS; the earlier
matched-settings live comparison measured 6.54 (H100) vs 9.14 (B200) engine
FPS. The Step 4 lossless switches aim to narrow, not close, that gap. Numbers
above marked "estimate" remain estimates until the Step 6 run.

## 5. Step 6 plan (paid - requires fresh approval; quote below is from the 8-9 Dec preflight and must be re-checked)

One attempt, one Pod, India H100 SXM 80GB (last seen $4.39/h, AP-IN-1, LOW
stock; balance was ~$5.22-5.29), 35 minutes hard deadline, remote + local
shutdown guards, automatic termination, then verify nothing bills. Estimated
compute+disk ~$2.57-2.60; cap $3 before tax. Minute-by-minute:

| Minute | What happens |
|---|---|
| 0-1 | Read-only preflight (price/balance/zero Pods), create Pod, bootstrap guard arms |
| 1-3 | Image pull + payload upload (chunked, resumable) + `/install` |
| 3-9 | venv + pinned packages install, 16.0 GB model download in parallel (6.5 min total on the 9 Dec Pod) |
| 9-15 | **Priority (a)**: `bench_b200.py` Phase A - gpu_resident, seed 52, the 4 B200 pairs; first frame compiles (~30 s-3 min), 4x20 frames, PNGs + timing + 3 prompt-switch timings. **The bench runs against ITS OWN budget (`bench_deadline` + 60 s grace, never the whole window); a hang is process-group-killed and logged (`bench_failed`) and the live server still starts** (both tested, incl. a grandchild-kill check) |
| 13-16 | Operator sees `bench-complete.json`, **downloads every PNG/report home, hash-verified**. **A download failure is logged (`results_download_failed`) and the live window still opens**; it is retried AFTER the live link is ready (never delaying the link) and once more just before the program exits; a persistent loss is reported plainly as `results_never_downloaded` (all tested) |
| 15-17 | Phase B only if >=150 s spare before the live reserve: same loaded model, `noop_pipeline_profile` and `cache_garment_latents` off/on, 10 frames each, pixel-identity check against Phase A |
| 15-33 | **Priority (b)**: live server starts (`baseline`, gpu_resident, **`--pose-mode on_demand`; `--noop-pipeline-profile` added ONLY if the Phase B report proved identical pixels** - selection logged as `live_switches` and tested for every report state). Warm start reuses the bench's inductor cache; synthetic smoke check, then your private link: camera-to-screen delay, new AI pictures/s, delivered/displayed frames, garment-switch time |
| 33-35 | Server window ends (cap 1195 s), Pod self-terminates; local watcher reconciles; verify zero Pods and $0/h; actual cost recorded |

Afterwards (free, local): `compare_b200.py` -> difference numbers +
`side_by_side.html` for your review; REPORT.md updated with every measured value.

## 6. Goals met?

- **Quality = B200**: not yet demonstrable - requires the Step 6 images and a
  human side-by-side review. Everything that reaches the model is now proven
  identical to the B200 path by failing tests, which is the strongest free
  guarantee available. Do not write "same accuracy" unless that review supports
  it; no formal accuracy score exists.
- **Smoothness/speed as close as possible**: engineering done (gpu_resident,
  baseline display, four lossless switches); the measured gap to B200 cannot be
  fully closed on H100 and the remaining distance will be stated with numbers
  after Step 6.

## 7. Remains unproven

- Any H100 image of this copy (visual quality, text/pattern fidelity) - no GPU ran.
- H100 model ms, generated FPS, VRAM, garment-switch ms with gpu_resident.
- That `noop_pipeline_profile` / `cache_garment_latents` are pixel-identical on
  real CUDA (designed and stand-in-tested to be; Phase B verifies on-GPU).
- `compile-mode` beyond `default` (off by default; needs on-GPU pixel + recompile checks).
- Real-Pod behaviour of the new `/results`/`/artifact` endpoints (loopback-rehearsed only).
- Live smoothness/latency of `baseline` on H100, and the `scheduler_mode`/`pose_mode`
  trade-offs in a real session.
