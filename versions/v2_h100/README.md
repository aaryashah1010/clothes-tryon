# V2 H100 Version

Work on the H100 version inside `project/`. This is an independent copy of the source bundle used in the 26 November H100 phone test. All 18 source-plan entries match their recorded SHA-256 values; the copy also includes that run's built frontend, required fixtures, tracker model and experiment documentation.

V2 uses the same FLUX.2-klein-4B weights as V1. Its engineering changes are CPU offloading of the text encoder and optional persistent prompt embeddings. It is not a smaller trained model. The intended device is H100 80 GB in Mumbai and the recorded live mode is `cpu_offload_cached`.

## Existing test evidence

The phone trial worked. The developer reported good overall appearance with slight delay and a perceived quality reduction. H100 camera frames were not saved, so there is no matched visual H100/B200 comparison. The engine's median base FPS in that live session was approximately 6.54, compared with 9.14 in a different optimized B200 session; these are not controlled matched-input hardware results.

Earlier B200 saved-photo comparisons support the memory-management work in V2. The latest run reduced steady PyTorch allocation from 15,147 to 7,421 MiB while overall allocated peak remained 15,404 MiB. Do not describe the steady saving as a halving of peak memory or of the model itself.

Existing evidence remains under the legacy `benchmarks/h100-b200-20261126/` and original ignored run directory. Private logs, links, QR images and session state were not copied here. Human test fixtures under `project/people/` remain local and Git-ignored.

## Continue safely

V2 can evolve within this folder. Keep `manifest.json` as the record of the initial source copy and record later revisions separately. V3 implementation must go in the V3 folder, not this one. The inherited experiment directory is named `experiments/lower_gpu/`; its historical name does not change this version's identity.

No V2 app was published by this organization step. Review/adapt the historical operator for unique V2 app names, credentials and separate runtime/cache paths before any separately approved deployment. The copy contains no `.env`, external Python environment or generation-model checkpoints.

## H100 latency/stability revision - 7 December 2026

New local implementation: [`latency_stability/README.md`](latency_stability/README.md). It contains an independent editable website, source-provenance stream adapter, direct generated-FPS counters, short-hold/no-blend profiles, optional motion-aware torso filtering and an H100-only bounded operator. The original `project/` payload and initial manifest are unchanged (239/239 hashes verified). Revision r4 now passes 87 Python and 72 frontend local tests, Python syntax, TypeScript and the Vite build (34 modules). Tests use CPU shared memory/processes and explicit model/cloud doubles; packet/report validation, finite holds, session fences and shutdown cancellation were corrected. No GPU/cloud execution was run; live quality, speed, model/SDK compatibility and actual infrastructure lifecycle remain unvalidated. See `latency_stability/revision.json` and `LOCAL_CHECKS.json`.

8 December live attempt: r2 refused GPU deployment when the CPU watchdog did not arm within60seconds; the pending watchdog and exact app were stopped, and zero tasks verified. No H100 allocation. r3 permits180seconds of CPU readiness within the unchanged20minute overall deadline and has8 additional passing local cases. No automatic paid retry; explicit permission is pending. See `latency_stability/reports/live_attempt_20261208.json`.

8 December final retry CLOSED: H100 remained queued until the fixed13:29:40IST cutoff; no model runtime or live quality/FPS test. GPU app and CPU watchdog stopped; final inventory zero tasks. Discovered SDK-loop defect in watchdog final cleanup; r4 fixes it locally with real-synchronizer/mocked-RPC regression (159 local tests pass), not yet cloud-validated. No further paid work authorized. See `latency_stability/reports/live_retry_20261208.json`.
