# V2 H100 latency and stability experiment

Revision: `v2-h100-latency-r4`, locally tested 8 December 2026. **159 local tests pass (87 Python, 72 frontend), plus TypeScript/build. The approved r3 H100 request stayed queued through its window; no model runtime or live quality test ran. All scoped compute is stopped. R4 shutdown cleanup has now passed a real CPU-only Modal lifecycle check. The later H100 request also remained unallocated and was cancelled for an account billing audit; H100 inference and live quality remain unvalidated.**

This entire experiment lives under `versions/v2_h100/latency_stability/`. V1/B200 code, the original V2 `project/` payload, their initial manifests, and V3 are preserved. The original V2 remains available for rollback. This directory is an independent working copy, not a Git tag.

## Latest: Modal stopped; Runpod read-only connection verified

**User stopped work after the first Runpod attempt.** One India H100 was allocated at$4.39/hour. Authenticated bootstrap status and the remote Pod-scoped guard worked with the corrected operator user agent, but the local continuation failed with `NameError: DATA_CENTER not defined` before payload upload/model installation. The Pod was terminated; independent account inventory verified zero Pods and$0/hour current spend. Observed balance fell from$7.4010578482 to$7.119147901 (about$0.28). No inference or phone test ran. No new paid retry. See [`runpod_attempt_20261208.json`](reports/runpod_attempt_20261208.json). The archived continuation is failure evidence, not a launcher. The normal operator already imports the missing constant; the local proxy-header changes still need local checks and re-preparation before any future separately approved run.

The isolated [Runpod Pod launcher](runpod/README.md) is now prepared locally: authenticated chunked upload, pinned runtime/model inputs, phone/laptop entry, actual synthetic-output readiness check and local/remote scoped termination controls. Payload: 236 files plus transport manifest, approximately106.8MB; model download will be16.00GB during the paid window. Python syntax, archive inventory/per-file hashes and original461 protected payload hashes were inspected; no application tests or live Runpod execution occurred. Rechecked23:31IST: $7.40,zero Pods,current spend$0,India H100 LOW stock/$4.39 per hour. Proposed20minute whole-window estimate is$1.47 including80GB ephemeral disk, allowance$3 before tax. Fresh paid approval is pending. Details: [`runpod_preparation_20261208.json`](reports/runpod_preparation_20261208.json). Keep the local computer awake/online through initial provisioning; remote scoped cleanup must be verified during the first live run.

After the account audit and same-$6-total cost quote, the user selected aaryashah and requested start. Its screenshot showed $30 credits. The new software image built in about four minutes and the endpoint deployed, but H100 remained unassigned in all saved observations. The user requested stopping Modal and moving to Runpod; GPU app and watcher were stopped, with zero scoped apps/tasks and zero workspace tasks verified. No model inference, generated frame or phone-quality result exists. All222 V1 and239 initial-V2 protected hashes still match. See [`aaryashah_attempt_20261208.json`](reports/aaryashah_attempt_20261208.json).

At 23:14 IST, the user-saved key passed read-only official REST v2 checks. Verified prepaid balance: $7.40; existing Pods: zero; current account spend rate: $0/hour. The India secure catalog lists H100 SXM 80GB at AP-IN-1 with LOW stock and a $4.39/hour GPU catalog price. No India community GPU was returned. Availability is not reserved, and setup/storage/network costs must still be quoted. See [`runpod_preflight_20261208.json`](reports/runpod_preflight_20261208.json).

No Runpod Pod, paid storage, model download or runtime was created. Pod write/terminate permissions and actual runtime/phone/cleanup behavior remain untested. Next: prepare the independent V2 Runpod deployment and bounded termination, then obtain fresh approval after quoting total cost. The earlier Modal allowance does not authorize Runpod spending. User preference remains Pods and India hosting. The key stays in the existing ignored local env file and is absent from reports/sources/links; no other-provider credentials were sent to Runpod.

## Later r4 validation and billing audit - 8 December 2026 evening

The user approved a CPU-only lifecycle check followed by one H100 attempt within a $6 compute/setup allowance before tax, storage/network extra. The real CPU target and current watchdog passed: the guard stopped the target through the SDK-loop helper and verified zero scoped apps/tasks; independent cleanup also verified zero. See [`cpu_lifecycle_20261208.json`](reports/cpu_lifecycle_20261208.json).

The subsequent unique H100 deployment in rahuldeora remained at zero runners in every recorded sample. At the user's request it was cancelled before an account switch/billing audit; GPU app and watchdog cleanup were verified. There were no generated frames, live FPS or garment/text quality results. See [`live_r4_attempt_20261208.json`](reports/live_r4_attempt_20261208.json).

Read-only December billing checks across all six locally available workspaces found zero net recorded charges and zero running tasks in each. Only rahuldeora had credits applied ($12.37); the other five had storage-only metered usage covered by the free storage allowance. All six have the required model directories. Exact remaining credit grants, payment-method status and workspace budget limits were not exposed by these APIs; the manager environment-budget lookup reported that environment budgets are not enabled. No insufficient-credit error was observed, and its absence does not verify available balance. No GPU was started on a personal account. Fresh quoted approval remains required for another paid attempt. Private account details remain under ignored `.runtime/approval-20261208-attempt3/`.

## Final retry outcome - 8 December 2026

The user approved one retry within the same $6 TOTAL allowance. The CPU watchdog armed and the server image/deployment completed. Modal showed the H100 request queued, with zero H100 runners in all recorded observations, until the fixed 13:29:40 IST cutoff. The runtime-start lease was never claimed. **No model inference, generated frame, phone test or FPS/quality result exists from this attempt.** The endpoint was published, but was not a ready try-on service.

At the cutoff, the local shutdown backup and scoped stop verified that the GPU app/tasks were absent. The CPU watchdog was then cancelled/stopped, and final account inventory verified zero running tasks. Existing unrelated deployments were preserved. Exact CPU/image/setup charges were not queried; $6 was an allowance, not a reported bill. There is no authorization for another paid retry. See [`live_retry_20261208.json`](reports/live_retry_20261208.json).

The r3 watchdog's own final verification remained pending; its logs recorded an SDK RPC outside its task context. **R4 fixes that cleanup event-loop defect locally:** raw cleanup RPCs run on the SDK-owned loop through its sync bridge in a worker thread. A regression uses the actual installed SDK synchronizer and mocked RPCs to assert the loop is correct. The full suite now passes87 Python +72 frontend cases, TypeScript/Vite34, and all461 protected V1/initial-V2 hashes. At that historical stage the local fix had not been deployed. The later evening CPU lifecycle validation described above now supersedes that prerequisite; H100 runtime validation remains pending.

TLS diagnostics were local: the existing certifi CA bundle preserved certificate and hostname verification. No server TLS checks were disabled or credentials sent during unverified certificate inspection.

Current local results: [`LOCAL_CHECKS.json`](LOCAL_CHECKS.json), [`local_tests_20261208/checks.json`](reports/local_tests_20261208/checks.json). The earlier r2/r3 notes below describe historical stages. H100 availability, actual model startup, live latency/flicker and garment quality remain unresolved by this run. V1/B200, the initial V2 snapshot and V3 remain unchanged.

## 8 December: first cloud attempt and readiness fix

The approved r2 attempt created a CPU watchdog deployment. Its call remained pending beyond the operator's 60-second readiness limit, with no CPU container assignment recorded. The operator refused H100 deployment. The pending call and its exact watchdog app were cancelled/stopped; final account inventory verified zero running tasks and no scoped deployments. No H100 was requested or allocated, and no test link/generated output exists from that attempt. Exact CPU/build charges have not been queried. See [`live_attempt_20261208.json`](reports/live_attempt_20261208.json).

Revision r3 changes only the readiness stage: allow up to 180 seconds for the CPU guard, capped by the original absolute deadline; validate lease identity/deadline and cancellation; surface worker failure immediately; never submit a second guard automatically. A longer readiness wait does not extend the 20-minute window or allow GPU deployment without an armed guard.

**86 Python and 72 frontend local tests pass**, including eight readiness cases for delayed scheduling, cancellation, failure, lease mismatch and deadline enforcement. TypeScript/Vite34 and all461 protected V1/initial-V2 hashes pass. Results: [`local_tests_20261208/checks.json`](reports/local_tests_20261208/checks.json). The previous r2/7December results below remain historical evidence. No automatic paid retry was submitted. Fresh explicit retry approval is required under the original no-automatic-paid-retry condition; proposed allowance remains $6 TOTAL across attempts before tax, storage/network extra.

```powershell
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/tests/check_local.py --report-date 2026-12-08
```

## Local test results - 7 December 2026

| Check | Result | What it establishes |
|---|---|---|
| Python unittest | 78 passed, 0 failed/errors/skipped | Actual CPU processes/shared memory, newest-frame scheduling, in-flight session/garment races, image preprocessing, real OpenCV flow on synthetic images, mocked cloud lifecycle |
| Frontend Vitest | 72 passed, 0 failed | Packet bounds/metadata, source-age calculations, finite clothing holds, decoding fences across garment changes/reconnects, report size limits |
| TypeScript and Vite | Passed; 34 modules | Frontend type/build consistency |
| Python syntax | 17 files parsed | Runtime and local test syntax |
| Frozen payload integrity | V1 222/222; initial V2 239/239 | Protected original files remain unchanged |
| Prepared source/payload hashes | Verified; 233 payload files | Local package matches prepared sources |

Repeat the complete **offline** checks from the project root:

```powershell
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/tests/check_local.py
```

This uses existing dependencies and starts no cloud service or GPU. Detailed results: [`LOCAL_CHECKS.json`](LOCAL_CHECKS.json), [`reports/local_tests_20261207/checks.json`](reports/local_tests_20261207/checks.json), [`python.json`](reports/local_tests_20261207/python.json) and [`frontend.json`](reports/local_tests_20261207/frontend.json). The reports retain local test/build output. `prepare.py` itself runs no suite; its `tests_run: false` flag describes that packaging command only.

**Fixed after local regression checks:**

- Reject malformed/non-finite timing metadata, fractional/invalid sequence fields, truncated pose payloads and invalid display settings.
- Keep first-draw deduplication valid after rejecting a future timestamp; correctly time holds starting at monotonic zero; include active hold duration and bound hold history.
- Fence old results immediately when garment-image preparation begins. The same tested state helper rejects results decoded after a reconnect/switch and duplicate/out-of-order output. The actual live page uses the tested finite hold-budget helper.
- Preserve operator/runtime cancellation with a separate monotonic stop flag. Verify watcher lease identity/deadline, retry shutdown inventory failures, require both no scoped app and no scoped task before reporting shutdown verified, and continue watching past the original deadline after early cancellation to catch late allocation.
- Recheck cancellation/expiry immediately before launching the model process. Startup/exit tests confirm only the unique V2 H100 app is in scope and a consumed attempt is rejected.

**Limits:** Torch/FluxRT and Modal are explicit test doubles. The multiprocessing/shared-memory logic and synthetic OpenCV filtering ran on the CPU; no real model inference, CUDA ABI, Modal SDK/network, ASGI/WebSocket integration, MediaPipe pose inference, browser camera or GPU cleanup was exercised. Reconnect/hold tests exercise the helpers used by the page, without a full browser. H100 FPS, motion-to-display latency, garment fidelity, adapter parity and two-user operation remain unmeasured. No accuracy or image-quality improvement is claimed from these tests.

## Changes

1. **Frame provenance:** input pixels, input sequence and capture timestamp are snapped under the same interprocess lock. Generated batches and scheduled output pixels carry their own matching metadata under locks. Interpolated results describe both source frames, rather than borrowing the newest input timestamp when output is read.
2. **Honest counters:** completed generations on distinct input snapshots are counted directly. Interpolation, server sends, browser receipt and browser display are separate. The old `sent FPS / interpolation factor` estimate is not used as generated FPS.
3. **Latest-frame delivery:** the server and browser retain the newest pending input/result. A new output batch supersedes old interpolation work. Input is not repeatedly generated when the camera has not supplied a new frame.
4. **Bounded holds and blending:** latency profiles use a 100 ms clothing-check hold and no whole-frame crossfade. One continuous bad sequence cannot repeatedly restart the hold window. Presence checks remain; a missed output pose does not indefinitely freeze a previous image.
5. **Atomic garment switches:** the garment reference and prompt are applied together between generations. Superseded requests are coalesced. Interpolation and temporal history reset; old-session and old-garment outputs are fenced on the engine, scheduler, server and browser.
6. **Optional temporal filter:** the stability profile can mix up to 12% motion-aligned previous generated torso detail into the current result. The history is nonrecursive. Low-confidence torso pose, skin/forearm occlusion, disocclusion, scene cuts and fast movement exclude history. Face/background are outside the torso mask. This filter may still introduce blur or artefacts, and its CPU overhead and quality must be measured; it is disabled in the default latency profile.
7. **Numeric browser report:** use the performance download button in the test tools (`?bench=1`). It exports p50/p95 original capture-to-first-unblended-draw latency, source-age ranges for interpolated/history-filtered frames, display gaps, guard holds and dropped-result counts. No images, viewer tokens or account credentials are included. Original-latency samples exclude interpolated results and frames with temporal history; the blended baseline therefore does not claim an exact unblended latency.

## Comparison profiles

| Profile | Interpolation | Clothing hold limit | Browser blending | Temporal history |
|---|---:|---:|---|---:|
| `baseline` | 4x | 700 ms | Adaptive, up to 250 ms | Off |
| `latency` (default) | 2x | 100 ms | Off | Off |
| `latency_4x` | 4x | 100 ms | Off | Off |
| `stability` | 2x | 100 ms | Off | 12%, confidence/motion gated |

Every profile retains H100, Mumbai, original FLUX.2-klein-4B weights, encoder offload/prompt cache, 768x432 output, 512x512 garment reference, two denoising steps, tinyVAE, JPEG 92, send cap 20 FPS and spatial cache/INT8 disabled. No model compression or training is included. Interpolation settings require a new bounded session; browser controls cannot silently change the running model.

The instrumented `baseline` restores the old display/interpolation settings in the new adapter. It is **not** a bit-for-bit reproduction of the historical V2 pipeline: the new adapter also introduces atomic conditioning, provenance and scheduler changes. Compare it with the preserved original V2 in a separate approved window to establish that adapter's quality parity.

## Frontend provenance

Historical V2 contained only the built website. `site/src/` here is a separate editable copy of the current legacy frontend, with V2-specific changes. It is not reconstructed historical source. `PROVENANCE.json` records its imported source hashes. The historical website and shared source were not edited. V2 uses a separate browser-storage namespace, accepts only the new V2 protocol, and does not redirect phones to legacy/B200 endpoints.

The build uses the already installed Node tools under the legacy `site/node_modules/` as development tools; it does not edit that tree. Static catalog/tracker/WASM assets are copied from the preserved V2 built site into an ordinary independent transport bundle. No hardlinks, credentials, human fixtures, private run logs or generation-model checkpoints are copied.

## Free local commands

From the project root, using the existing deployment Python:

```powershell
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/manage.py plan --profile latency
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/manage.py prepare
```

`plan` makes no network request. `prepare` typechecks/builds this separate website, verifies all 222 V1 and 239 V2 initial payload hashes, then writes `bundle/<unique-id>/` and `BUILD.json`. It makes no Modal, GPU or paid API call and runs no test suite. It refuses to package a changed protected payload. No install command runs automatically. On another computer, install this project's existing frontend dependencies first.

`launch.py` also defaults to a free plan. `--run` is for an already approved H100 allocation; it has a maximum 20-minute deadline and terminates only its own process group. The worker verifies the actual device contains H100 and refuses a B200 or another device.

## Future cloud test: only after fresh cost approval

`CLAUDE.md` still requires an explicit quote and approval before each paid setup/run. No cost or run is preapproved by this implementation. The allowance is recorded; it is not an API-enforced dollar spending limit. The operator enforces a time limit and one startup attempt.

The operator uses the selected local Modal profile, verifies the workspace, and requires the existing `fynd-tryon-models` volume. It does not read the manager's private credential guide, copy service credentials or download missing models automatically. All deployments use unique `fynd-tryon-v2-latency-<id>` names, H100!, isolated state/cache paths and no AI upload API.

After the next approval, run `manage.py start` with the approved `--minutes`, `--approved-usd`, `--modal-profile` and `--workspace`. Do not run it until approval. The command:

1. Verifies the prepared source/payload hashes and writes private operator state before deployment.
2. Deploys/arms an independent CPU deadline watcher before publishing the GPU app, allowing up to180seconds for readiness within the same absolute deadline.
3. Starts at most one H100, within the same 20-minute allocation/startup/test window. A runtime exit requests shutdown. A consumed startup lease cannot start another model automatically.
4. Saves the complete private phone/laptop link in `.runtime/<app>/PRIVATE_LINK.txt`; it is not printed or committed. Hold phones horizontally for the landscape comparison.
5. Keeps the scoped shutdown watcher through deadline/late-deployment cleanup. No automatic paid retry, second GPU, extension or AI API request is provided.

Use the exact saved state path for status/stop:

```powershell
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/manage.py status --state <private-state.json> --modal-profile <profile> --workspace <workspace>
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/manage.py stop --state <private-state.json> --modal-profile <profile> --workspace <workspace>
```

The CPU watcher, local shutdown-only backup and runtime timer are independent. The local backup is launched before GPU deployment and uses a hidden console on Windows; it cannot start or extend compute. Runtime exit also requests self-stop of the scoped GPU app. App-stop requests are issued at the absolute deadline; final container termination can take time, so verify the scoped task inventory afterward. Stop explicitly after testing. The CPU watcher may continue briefly after the GPU is gone. Never deploy the historical V2 script defaults over a B200 app.

## What to compare next

- First establish original V2 versus new instrumented baseline parity on H100; retain source/result evidence.
- Compare `baseline` with `latency_4x` for hold/blend policy, then `latency_4x` with `latency` for interpolation, then `latency` with `stability` for the optional history filter. Run sequentially, one GPU at a time, with separately approved bounded execution.
- Use the same raw saved camera clip, garment, seed, prompts, resolution and capture settings. The supplied WhatsApp recording films a laptop screen and is useful visual evidence, not a raw camera input for this comparison.
- `replay.py` defaults to a plan. Its explicit `--connect-approved-run` flag connects to an existing approved test window using `V2_VIEWER_TOKEN` from the environment. It records input timestamps/video-frame indices and numeric receive timings; it is not a browser display-latency benchmark. Source timing/network skips can differ, so align comparisons by the recorded source frame, not output-frame number. Output images require explicit `--save-frames`.
- For phone tests, download the numeric report, test plain/printed tops and a closed jacket, then slow/fast turns and a hand over the chest. Recording remains an explicit user action.
- Compare p50/p95 latency, actual generated FPS, received/drawn FPS, long display gaps, hold frequency, text/pattern stability and face/hand/background changes. Human garment fidelity scoring is still required.
- A profile is an improvement only if measured latency/stability improves without unacceptable garment/occlusion changes. No universal accuracy percentage, perfect-logo fidelity or H100/B200 equivalence is claimed.

## Implementation references

The adapter uses the interface of the pinned primary source: [FluxRT model inference](https://github.com/tensorforger/FluxRT/blob/32206e8255b085b9075e05d389781bcbc728d513/src/fluxrt/stream_processor/model_inference_subprocess.py) and [output scheduler](https://github.com/tensorforger/FluxRT/blob/32206e8255b085b9075e05d389781bcbc728d513/src/fluxrt/stream_processor/output_scheduler_subprocess.py). The new multiprocessing/scheduler logic now has CPU test coverage with a model double; actual GPU execution, Torch/FluxRT compatibility and the Modal lifecycle still require a real approved run.
