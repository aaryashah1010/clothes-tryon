# Saved-photo comparison and webcam trial

## November26 H100 result: run closed on user request

The30-minute/$5-before-tax single-user H100 trial was explicitly approved and
started; actual hardware was H10080GB. The fixed stop was00:51:44 IST, but the
user finished early and requested shutdown around00:31 IST. Scoped experiment
and private phone apps were stopped; final inventory verified zero tasks.
No future GPU execution/retry/extension is authorized.

Real phone connection worked. User feedback: looks good, slight delay and a bit
less quality than B200. Live engine logs report median base FPS9.14 on B200 and
6.54 on H100, with different input/session durations. They are not a matched
benchmark. Both used identical resolution/steps/interpolation/JPEG quality and
runtime sources; neither committed log contains a traceback/OOM. Laptop probe
received FPS17.28/19.25 includes interpolation and does not establish phone
latency; network timing differed substantially.

This was webcam-only. No H100 camera/photo frames were saved, and the user has
no recording or screenshot. A true paired visual comparison is unavailable.
The local offline report `benchmarks/h100-b200-20261126/comparison.html` contains
the available metrics and4 explicitly labelled B200 saved-photo fixture images.
H100 logs are archived in its ignored run folder. Any future visual A/B must
save the same fixed inputs/prompt/seed on H100 under a newly approved run.

The preparation and historical instructions below are superseded by this result.

## Next requested test: H100 phone, single user (not started)

Local preparation now supports `--gpu H100 --webcam-only`. The actual GPU request
is `H100!` and identity validation rejects H200/insufficient-memory mismatches.
The warmup/compile cache is isolated by revision, GPU class and resolution.
20 local control/wiring checks pass; H100 cloud execution is not yet validated.

Prepared scope: one Mumbai H100,30 minutes including allocation/startup,
900-second allocation timeout within that window, automatic shutdown,
cached offload, unchanged768x432/JPEG92/2steps/ref512/interp2/send20.
Estimated compute$3.71-$4.45; proposed$5-before-tax compute/setup allowance,
storage/network extra. `CLAUDE.md` requires approval before paid deployment;
this new concrete bounded quote is awaiting the user's answer. No automatic
paid retry/fallback, second GPU or automatic AI-upload generation.

After approval, start with the above flags and `--cost-approved`, publish the
existing repaired CPU phone entry for this new run, check assets/output and
share only its complete private `/open/...` link. This is one viewer only;
hold the phone landscape. Preserve the completed B200 results, and finish by
stopping/verifying both scoped experiment/phone apps. No two-user integration
or concurrent-camera validation has been done by this preparation.

## November 25-26: completed gamingsamarth B200 test

The user approved one45-minute Mumbai B200 window with a$12-before-tax
compute/setup allowance. All three saved-photo modes completed; the same GPU
then served the cached-offload phone trial. The user confirmed multiple catalog
T-shirts worked, looked correct and felt reasonably smooth. The fixed shutdown
at00:01:29 IST on November26 closed the run; read-only status then showed
closed=true, finished=true and zero GPU backlog/runners/inputs. Final scoped
CPU-app cleanup and archival are recorded in CONTEXT.md.

Measured saved-photo generated medians:13.09/13.17/13.27FPS for
resident/offload/cached. Steady PyTorch allocation fell15147 to7421MiB
(7.545GiB saved), but overall peak fell only15699 to15404MiB. The new run's
eight comparisons have small nonzero pixel differences; they are not exactly
identical. This is CPU offload/caching, not smaller model weights or a proven
speedup. It does not demonstrate fit/speed on an L4 or another cheaper GPU.

The synthetic live transport probe received17.28FPS including interpolation;
returned-frame timestamp age was substantial and is not a measured phone
motion-to-photon latency. The user's positive phone report is qualitative.
Women across people/jacket closure, printed-base-shirt leakage, successful AI
upload, camera restart and live resident-versus-cached A/B remain open.

The nested private phone entry required a root document base and a static alias
for tracker resources. Final document plus8 script/style/image/tracker asset
HTTP checks passed before the user's successful test. Normal servers and manager
bundle were preserved. Private raw evidence is under
`.local_runs/full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d/` in the workspace
parent; do not publish viewer links or raw connection logs.

The prior operating proposal below is historical. This completed window must
not be restarted or extended without a new user request and cost approval.

## November 25: new-account preparation (supersedes old operating commands below)

The user requested testing the updated experiment with the new credits. The
operator now defaults to **gamingsamarth/main**, verifies actual workspace
identity, refuses credential environment overrides and existing GPU demo apps,
uses the new account's prep service and scoped prep access, and saves independent
state in `benchmarks/full-lower-gpu-gamingsamarth-current.json`. Existing texel
state/results and the normal manager bundle remain preserved. The full image
pins Transformers5.23.0 to match the measured B200 stack. Uploads are limited
to two human-initiated attempts; none is generated during automated readiness.

Local configuration/wiring/control tests:32 pass (the first sandbox attempt
blocked one temporary-file write; the approved local rerun passed). Actual
new-account deployment/inference and webcam outcomes remain pending.

Prepared run: one Mumbai **B200**, maximum **45 minutes including GPU allocation
and startup**, cloud shutdown; no automatic fallback. Current published rates
give approximately$8.58-$9.70 compute across the full window with2-16 physical
cores and24-48GiB RAM; proposed compute/setup allowance **$12 before tax**.
Storage, network and manual AI uploads are extra. This quote is an estimate,
not a provider-enforced dollar cap. **Fresh cost approval is pending**; the
user's earlier CPU-setup/other-account approvals do not authorize this run.

Local preparation (no cloud calls):

```powershell
.\.venv-deploy\Scripts\python.exe tools/full_lower_gpu_test.py prepare --profile gamingsamarth --workspace gamingsamarth --gpu B200 --minutes 45
```

Only after the above run is approved: `start` with the same arguments plus
`--cost-approved`; then `status`, bounded `probe`, and `link`. Compare
`gpu_resident` and `cpu_offload_cached` live modes sequentially on the same GPU
using `mode --mode ...`; reload after readiness returns and never extend the
deadline. Finish with `stop` and verify zero scoped tasks. For the manual test:
compare received FPS/latency and garment-switch pauses, printed-shirt leakage,
women's jacket closure, hands/motion, fresh phone access, up to two uploads,
camera stop/restart and final shutdown. One viewer at a time. The current
experimental engine is landscape768x432; hold the phone landscape for this
comparison. Never treat this B200 run as proof of cheaper-GPU fit or speed.

---

## Historical November 22 run

Prepared November 22, 2026. **No future paid execution is authorized by this file.**
The user approved **B200 directly, $15 before-tax compute/setup**, for this one
window. The old $3 L4 window is closed. The active B200 app is
`fynd-tryon-lowgpu-full-b200-51250d`, with fixed stop **20:30:51 IST November22**.
Do not restart or extend it. Actual current state is in `CONTEXT.md` and the
ignored operator record; the L4-first sequence below is the earlier plan.

## November22 results so far

All three saved-photo modes completed: baseline13.30, offload13.40,
cached13.48 generated core FPS. Four pairs in each mode produced12 PNGs;
all8 candidate/baseline pixel comparisons are exactly equal. Steady allocation
fell15147→7421MiB (~7.545GiB), while overall peak fell only15651→15404MiB.
Cold prompt switches take3–4.4s; real cache hits were observed.

Synthetic live transport/settings passed: ~17.47 received FPS including
interpolation, server output median19.5FPS, ACK median203ms. Page/assets/auth
and invalid-upload rejection passed without an AI image request. The private
link is open in the user's browser; actual camera, phone, women across people,
printed-cat-shirt leakage and successful AI uploads await their feedback.
The GPU remains on within the approved window for those manual checks.

## Execution after approval

1. Freeze the source, four saved-photo fixtures and current public browser build.
2. Deploy a fresh `fynd-tryon-lowgpu-full-*` app in texel/main, Mumbai.
3. Run CPU imports/weight checks, then arm an independent cloud deadline.
4. Request one L4, with five minutes to allocate. If unavailable, cancel it,
   verify no queued/running worker remains, stop that app, then request B200
   in a fresh app. Never run both simultaneously.
5. On the selected GPU, run separate saved-photo processes: resident baseline,
   CPU offload, then CPU offload with embedding cache. Each has at most ten
   minutes; reserve at least fifteen minutes for the live stage. A failed or
   timed-out mode is recorded as such, never a passing result.
6. Start the experimental live server on that same GPU, initially using the
   cache/offload mode. Keep resolution 768×432, reference 512×512, steps2,
   interpolation2, JPEG92, sendFPS20, tinyVAE on, spatial cache/INT8 off.
7. Verify actual changing output before inviting the user to start their camera.
8. User tests catalog switching, women’s jacket openings, printed-shirt
   leakage, hands/motion, upload/crop/preparation/replacement, camera stop and
   restart, then laptop/phone sequentially. Landscape phone orientation suits
   this landscape engine. Manual camera/browser results require the user.
9. Stop at the absolute deadline (at most60 minutes including allocation and
   startup on the selected GPU). Inspect logs/results/billing and verify cleanup.

## Local commands

```powershell
python -B tools/full_lower_gpu_test.py prepare
python -B -m unittest experiments.lower_gpu.test_full_trial -v
```

After the quoted cost approval, an operator can use `start --cost-approved`,
`status`, `link`, `mode --mode gpu_resident`, `mode --mode cpu_offload_cached`,
and `stop` with this helper. A mode switch restarts the engine on the same GPU;
reload the page when status returns to `live_ready`. It never extends the window.
Use explicit `--gpu B200 --allocation-seconds 1200` for the approved fallback.

Private access and the viewer link stay in ignored
`benchmarks/full-lower-gpu-current.json`. The upstream prep token stays server
side. The trial permits at most two AI preparation attempts; API charges are
separate. Browser requests cannot allocate or restart a GPU.

## Evidence and limitations

Photo runs save PNGs, source/output hashes, generated FPS, prompt-switch timings,
and PyTorch allocator counters. Device-wide `nvidia-smi` samples are separate.
Live logs and the browser test panel provide live output/round-trip measurements;
interpolated/received FPS must not be described as generated model FPS.
`live_ready` only means the HTTP server is listening: it is not proof of a
generated frame, a quality pass, a camera test or a smaller-GPU performance pass.
Passing on B200 does not prove L4 fits or is fast enough.

Remote image builds, CPU imports, GPU identity, all three offline inference
modes, saved-image parity, allocator measurements and synthetic live transport
have now been exercised on B200. End-of-window cancellation for this new runner,
actual GPU OOM recovery and manual camera/phone/upload quality are still
untested. No L4 inference was run. Protected servers, normal deployment files
and model runtime code are unchanged by this runner.
