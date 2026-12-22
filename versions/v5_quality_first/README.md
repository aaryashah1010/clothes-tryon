# V5: quality-first temporal experiment

Local comparison package, not a deployment. Use V2 for demos. The V4 recording
showed orange holes where an incomplete garment overlay exposed the camera.
V5 never copies camera pixels. It starts from the complete generated image.

## V5.4 local additions (22 December, no GPU, no spend)

- **Flicker meter** (`flicker_meter.py`, tests in `test_flicker.py`): turns a
  recording into numbers. Run `python flicker_meter.py output.webm --camera
  camera.webm --roi 0.2,0.1,0.8,0.9`. It counts pixels that reverse brightness
  direction by a visible amount (flicker) and ignores smooth motion and cuts.
  Lower is better; `excess` = output minus camera. Checked on synthetic clips
  only; run it on the next real recording before trusting a threshold.
- **Steadier camera input, opt-in** (`?steady=1`, off by default): the JPEG
  floor (V2's `?jpegmin=`) defaults to 0.8, and exposure / white balance are
  held where the camera had them when the device allows it. What was applied
  or unsupported is written to the report as `steady_camera`. Not tested on a
  real camera or GPU: compare a `?steady=1` recording against a normal one with
  the flicker meter in the next approved GPU session.

## V5.3 local changes (21 December): re-acquire instead of showing your own shirt

- **Camera fallback fixed (the 18 Dec "quality drop").** A body-detection miss
  (leaning close, partly out of frame, glare) used to switch the output to the
  plain camera at once, showing the wearer's own clothes. Now the last try-on
  picture stays on screen with a "Re-acquiring you" bar for up to 1.5 s
  (`REACQUIRE_MS` in `build_live.py`). Only a longer miss, or a miss before any
  try-on picture exists, shows the camera, which keeps the real absent-person
  behaviour. The recording label reads REACQUIRING during that time.
- **Every loss is logged.** The downloaded report has `presence_fallbacks`
  (reason `none`/`close`, source time, start/end, whether the camera was shown).
  Session events are `presence_lost`, `camera_fallback` and `presence_recovered`.
- **Garments locked during a guided comparison.** The picker is greyed out with
  a note, so an accidental tap can no longer end a recording (as in 173732).
- **V5.2 belt change now builds.** `stage.py` put the `prompt_policy` import
  inside an indented block, so V5.2 never compiled. Fixed by moving it to module level.

Checked locally: the build (including TypeScript) passes, Python unit tests
pass, and `check_live.py` passes with a stand-in model. Not checked: real-browser
behaviour of the re-acquire bar and the lock, or anything on a GPU.
`test_trial.mjs` does not run on Node 22.14 (it cannot load `.ts`); that was
already the case before these changes. The 1.5 s grace is a judgement call to
tune with real recordings.

## V5.2 local change: avoid invented belts

The inherited closed-front instruction explicitly listed a belt among the
features to preserve, even for ordinary shirts. The V5 builder now removes
that unconditional reference and asks top-only try-on to retain the original
trousers and waistband. This wording was a possible contributor, not a proven
explanation for every generated belt.

`prompt_policy.py` adds a wearer-preservation instruction at the start of
every worker conditioning prompt: retain existing waist accessories and add
no belt or buckle. It applies equally to baseline and V5 filter modes, to
catalog garments, uploads, outfits and custom prompts. It asks the model to
preserve an existing visible belt. Default startup prompts
also receive the rule. The 600-character model limit is retained, with space
reserved before the page truncates optional garment details. Server metadata
identifies `preserve-waist-accessories-v1`.

**Source change only: not rebuilt, tested, deployed or validated on a GPU.**
Generative instructions cannot guarantee that a belt never appears. The next
approved validation should include an untucked shirt, a close waist view,
turning/leaning and a wearer without a belt, plus a real-belt preservation
control. Check that trousers, shirt hem and genuine reference details survive.
Use a newly built V5.2 worker/operator; the prior `worker-vsaxf6d5` and its
operator remain unchanged historical V5.1 evidence and do not contain this
fix. Do not compare new versus old prompt results as a filter-only A/B test.
V1-V4 and model weights are unchanged. The GPU remains off; no tests were run
for this local change. The separate body-visibility camera fallback remains
open work.

Run in this directory:

```text
python -B -m unittest -v
python -B stage.py
python -B replay.py [side-by-side.mp4 ...]
```

## Latest live attempt, 18 December: ended; available recording is baseline only

The subsequent approved reconnection **870c889c** has also ended on the user's
request. Exact H100 app and watchdog stopped; independent inventory confirmed
zero workspace containers. Its first guided recording (173732, 13.3 s) stopped
when the garment changed. The second (174229, 48.7 s) is another free baseline-
only recording. No real V5 correction was captured. Local review found a
concrete quality-drop mechanism: at 36.02 s the output says CAMERA and shows
the original shirt during a body-visibility fallback, despite the separate
neutral garment-switch screen. Exact guard reason was not logged. See private
`.local/review-174229/REVIEW.md` for visual/source evidence, timing and next
work. That fallback remains unfixed; the separate V5.2 belt-prompt change
above is local only. No new paid approval; active-window notes are historical.

The user approved one Mumbai H100 in `ycgqyay/main`, a 15-minute window
including allocation/startup, with a $3 pre-tax compute/setup allowance.
Run `72920ff7` used the exact V5.1 worker/operator below. After allocation
wait, health reported the model ready; a real camera session generated
pictures. On the user's stop request, the scoped H100 app and watchdog
were stopped. An independent inventory confirmed no scoped apps/tasks and
zero workspace containers. No paid retry, second GPU or model download ran.
Actual billed cost was not queried; the allowance is not a provider cap.

Only one matching downloaded JSON/MP4 pair was found locally:
`fynd-livegpu-benchmark-20261218-171356.json`, 83 seconds, free recording,
seven garment changes, no guided phase events or comparison outcome.
All 966 recorded performance samples were `baseline/off`; no V5 samples.
The 11,853,965-byte video and report are saved privately under
`.local/operator-worker-vsaxf6d5/.runtime/modal/fynd-tryon-v5-live-72920ff7/user-recordings/`.
The actual viewer token was checked absent from the report.
`recording-summary.json` and `final-inventory.json` beside the state contain
the analysis and independent shutdown evidence. Verification timestamps
are not exact GPU termination timestamps.

This establishes a recorded baseline session and real scoped cleanup,
not a V5 filter-quality result. A separate three-phase report may still be
on the user's device. Obtain it before drawing a conclusion. Otherwise a
new run needs a fresh quote/approval. V2 remains the demo version; V5 remains
experimental, with no claim of reduced flicker or lag from this recording.

## V5.1 local comparison

`worker-vsaxf6d5` supersedes the earlier manual benchmark for future tests.
Select one garment and start Compare baseline / V5 / baseline. Repeat the
same 6 s still, 8 s lean, 6 s hands pattern in each phase. Phase timers
start on a matching acknowledged first draw, not the request. Waits add to
recording length. Changing conditioning interrupts the comparison. No drawn
corrections yields `no_v5_corrections`, not a successful filter comparison.
Switches use an updating screen rather than showing the raw shirt.

Read `comparison_outcome`, `measured_lag_from_video.by_phase` and
`v2_performance.timing_by_phase` in each recording's JSON. Browser capture
to receipt includes server work; do not sum it with server durations. Compare
source ages with motion estimates, not as interchangeable measurements.
Sequential movements are not identical inputs.

`node --experimental-transform-types --test test_trial.mjs` passed 4 tests;
8 Python tests, TypeScript/Vite, package checks and the CPU WebSocket check
passed. The recording/export follow-up below is now complete locally;
physical-webcam and real-GPU filter quality remain unvalidated.

### V5.1 continuation, 18 December: recording/export and operator verified locally

The interrupted export check was resumed against the unchanged
`worker-vsaxf6d5` payload (225 hashed files plus its manifest). Changes in
this continuation are to `check_live.py` and documentation, not the filter,
model, production page, or previous versions.

The first check correctly reported `no_v5_corrections`. The default animated
Chrome camera and slow float64 CPU interpolation double were unsuitable for
requiring safe corrections: generation gaps exceeded the filter's unchanged
250 ms history limit. The export fixture now uses a fixed synthetic canvas,
controlled shade changes and a lightweight OpenCV interpolation stand-in.
It still uses the real staged server, worker, scheduler, page and recorder.
This is a functional test, not a FLUX, RIFE or latency benchmark.

Another failure was in the checker: OpenCV's millisecond seeking missed valid
late frames in the variable-rate MP4. The checker now decodes sequentially
using actual frame timestamps. It saves the JSON, video, phase screenshots
and a pass/fail summary under ignored `.local/recording-export-*/`.
Disposable browser profiles are confined to V5 `.local/`; a Windows file
lock is reported without replacing the real assertion failure.

Final full recording/export check: **PASS**, 61.8 seconds, all three phases.
The report observed 159 distinct baseline generations, all `off`, and 83 V5
generations, 57 `filtered` and 26 `new_history`. These are synthetic
generations observed in the browser, not real model FPS or an accuracy score.
All phases span at least 17 seconds of drawn samples; their mode identities,
filter decisions, JSON/video sizes and decoded video samples were checked.
The private test token was checked absent from the exported JSON.

Evidence: `.local/recording-export-4f60gwln/validation.json`, `report.json`,
the MP4 and three phase screenshots. Earlier failed checks were retained as
evidence and are not reported as passing runs.

The separate operator for this exact bundle is now prepared at
`.local/operator-worker-vsaxf6d5/modal_ops/modal_manage.py`. Its free plan,
offline SDK imports, unsafe-launch refusals and simulated main-app-then-guard
shutdown passed. External socket connections were blocked during the SDK
check. No cloud deployment, model download or paid run was performed.

Commands run from this V5 folder (the existing Python 3.10 environment has
the local dependencies; `.venv-deploy` currently lacks FastAPI):

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -m unittest -v
node --experimental-transform-types --test test_trial.mjs
python -B check_live.py .local/worker-vsaxf6d5 --export
python -B check_live.py .local/worker-vsaxf6d5
python -B check_operator.py .local/worker-vsaxf6d5
python -B .local/operator-worker-vsaxf6d5/modal_ops/modal_manage.py plan
```

Results: 8 filter tests and 4 phase tests passed; full browser recording/export,
CPU WebSocket integration and offline operator checks passed. V1 (222 files)
and initial V2 (239 files) still match their snapshots. The full freeze
command returns 1 for existing V3 extra files; V3's tracked files have no
changes or omissions. No V3 files were changed or cleaned up.

Next: a separately approved V5.1 H100 comparison using this exact operator.
Actual webcam behavior, real filter activation/cost, RIFE behavior, text and
pattern preservation, sleeve/hand coverage, motion delay and real remote
shutdown remain to be measured. V2 remains the demo version. Earlier V4 links
and the older V5 `operator-worker-7r_f44f2` are not this build's operator.

## Mumbai run e6ff968a, 2026-12-18

The approved H100 run ended with the app and watchdog stopped, zero workspace
containers verified. Both 44.2 s clips used baseline; all sampled strengths
were zero, all reported filter decisions off. Comparison totals accumulate
across recordings within the connection; never add the two reports.

| Clip | Mean generation FPS | Mean server FPS | Decoded results/s | Motion lag estimate (correlation) |
| --- | ---: | ---: | ---: | ---: |
| 130004 | 6.68 | 18.35 | 12.13 | 771 ms (0.72) |
| 130104 | 6.40 | 17.44 | 12.96 | 706 ms (0.39) |

Decoded rate uses result timeline count divided by clip duration, not screen
refreshes. Switches clear the AI bitmap and temporarily reveal camera pixels
(second clip 14.66-15.01 s; new hoodie visible at 15.21 s). Make the mode
visible in recordings and require a confirmed mode-specific first draw before
starting paired tests. No live filter improvement established.

## Local A/B package

Run `python -B build_live.py` to verify inputs, stage the worker, typecheck
and build the website, and create an isolated server and launch plan.
Run `python -B check_live.py .local/worker-<id>` on the printed path.
`python -B .local/worker-<id>/launch.py` only prints settings. Do not deploy
with a V2/V4 operator. The V5 operator is generated separately.

Local checks for `worker-7r_f44f2`:

```text
python -B check_live.py .local/worker-7r_f44f2 --browser
python -B prepare_operator.py .local/worker-7r_f44f2
python -B check_operator.py .local/worker-7r_f44f2
```

Generate the operator only once per build. It lives in the sibling
`operator-worker-7r_f44f2/modal_ops` outside the upload. Offline SDK imports,
invalid argument checks and simulated stop ordering passed. Stops target only
the exact V5 name then its watchdog. Plan: ycgqyay/main, ap-south, one strict
H100, 20 minutes including startup, no retry. The $3 approval argument is
not a provider-enforced billing cap. Local only; no deployment performed.

Build `worker-7r_f44f2` passed 225 file hashes, TS/Vite, plan and in-process
WebSocket checks. The test runs the real staged inference loop and scheduler
in threads with CPU doubles for FLUX, pose and interpolation. It switches
while one generation is blocked, checks stale rejection, applies V5, simulates
pose loss and switches back. One Chrome loopback tab drew baseline, V5 and
baseline again using synthetic media and simulated presence. Physical camera,
real GPU model, RIFE and remote shutdown remain untested for V5.

Start in baseline. Use **Try V5 stabilization** and **Return to baseline**
without changing the garment. Every change requests a new conditioning
revision, resetting history and invalidating earlier packets. Both use
paced 4x interpolation with fade 0 by default. A confirmation acknowledges
the selection, not a successful filter application. The next drawn result
reports the decision for the newest generation feeding interpolation.
`?bench=1` exposes **Download V5 comparison metrics**. Its `comparison`
counts observed generations once per mode, separately from first draws.
These counts are not generated FPS. Server FPS values are recent snapshots,
not per-mode averages. Sequential webcam segments are not matched inputs.

`stage.py` verifies pinned V2 inputs, then writes a new ignored worker source
directory. The staged engine calls `quality.py` before the existing RIFE
interpolation call. The baseline profile remains off (strength 0); scheduler
default is paced. No launcher, model, server, cloud operator or training data
is included. Do not use the V2 launcher with this worker.

The candidate strength is 0.15. The worker uses the original pose detector
for a conservative torso area, not a garment outline. Missing pose means no
filter. Only flat interiors stable in both source and generated images are
eligible. New sessions, revisions, gaps over 250 ms and cuts use the current
result. Only one prior unfiltered result is retained. This intentionally does
not try to repair a damaged generation, track large motion or stabilize text.

## Optimized offline checks, 2026-12-18

Eight tests pass. History and pixel comparisons now use the previous
eligible rectangle plus a four-pixel margin. Coverage still uses the entire
current mask. An interleaved CPU comparison with the original V5 worker
(`8pk4kxc6`) matched all pixels and decisions on 656 inputs:

| Input | Frames | Original V5 p50/p95 ms | Optimized p50/p95 ms |
| --- | ---: | ---: | ---: |
| Synthetic | 120 | 19.90 / 36.73 | 6.21 / 20.08 |
| Dec 9 display proxy | 270 | 12.92 / 31.86 | 4.60 / 13.16 |
| Dec 18 display proxy | 266 | 9.34 / 24.07 | 3.18 / 12.12 |

Proxy runs used the first 120 frames then every fourth, a moving 288x290
test region with a hole, not pose detection. These timings exclude pose,
FLUX, interpolation and transport. Full-image masks save little work.

`python -B rehearse.py` verifies four V2 H100 stills and source/garment
hashes, then exercises the staged worker and paced scheduler on 24 inputs.
All 96 CPU stand-in publications completed. Unchanged stills and first
frames after switches were preserved. All four artificially brightened
cases received corrections when enabled. Pose, camera, model and interpolation
are doubles; this does not measure real RIFE output or motion quality.

`python -B paired.py` creates a synthetic evaluation fixture under `.local/`.
Pass a clip directory to evaluate existing data instead. Use `frames.json`
with an array of rows like:

```json
{"ms":150,"generated_source_ms":150,"epoch":1,"conditioning_revision":1,"kind":"original","camera":"c.png","generated":"g.png","mask":"m.png","target":"t.png"}
```

Use distinct 768x432 lossless RGB PNGs, a grayscale binary visible-garment
mask (0/255) and independent aligned target. Timestamps in ms must match
and increase within each epoch. Use a new epoch for cuts. The metadata
checks cannot prove alignment or ground-truth independence. No personal
media or credentials belong in source control.

On the 120-frame synthetic set, garment mean absolute error fell from
2.490 to 2.269; mean absolute change in target-relative error across 118
eligible transitions fell from 2.731 to 2.379. No pixels outside the test
mask changed. Synthetic results are not a live V2 vs V5 comparison.

## Original local checks, 2026-12-18

Six tests passed. Synthetic 768x432 still-region mean absolute change
between consecutive frames (one channel) was 4.079 unfiltered vs 3.554
filtered over 79 transitions. The separate moving-hand control was unchanged
on 40 frames. These are synthetic shade variations, not FLUX measurements.

| Display proxy | Frames decoded | Filtered | Motion/cut fallback | Filter p50/p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Dec 9 042042 | 717 | 622 | 93 | 18.24 / 55.20 |
| Dec 18 115207 | 702 | 536 | 117 | 16.18 / 50.38 |

Other frames were unchanged or started history. Maximum single-channel
change was 2/255 in both replays. These side-by-side recordings contain
delayed, already displayed output, not exact generated/source pairs.
The proxy uses a full eligibility mask to stress the change bound; it
cannot evaluate the pose detector, garment accuracy or actual latency.
CPU timings exclude pose, FLUX, interpolation and transport.

Next: measure pose plus filter cost and compare off vs on with identical
raw generated originals, source timestamps, revisions and RIFE settings.
Keep off if quality or frame pacing regresses. No paid test authorized.
