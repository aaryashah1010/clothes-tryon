# Task: finish the H100 improvements first. Build the server zip only after they have been tested and chosen.

Order is fixed: **A. build improvements (free) -> B. one live test (paid, ask first) -> C. zip (only after the user has chosen the settings).** Do not build or change the zip before C.

## Where we are (measured 9 December 2026)
- `versions/v2_h100/b200_match/` ran on a rented H100. On 4 saved photos its output looked the same as the B200 reference (122.6 ms against 76.4 ms per picture). Live: new AI pictures 2.9 -> 5.9 per second, delivered 4.8 -> 16.7, typical delay 1.24 -> 0.95 s (the connection was also better that run). Garment instruction switch about 31 ms. GPU memory about 16.6 GB. Run evidence: `b200_match/.runtime/runpod/57292ad3e126/` and `D:/Projects/ring_virtual_tryon/fynd-livegpu-benchmark-20261209-030215.json` / `.mp4`.
- Remaining: ghost/double images on fast movement (most likely the 250 ms crossfade); camera upload JPEG automatically dropped to about 0.51 on a slow link; about 1 s delay, much of it the connection and part of it not yet accounted for; H100 draws more slowly than B200.

## Before you change anything
Reply with your plan, the files you will touch, and for each improvement what you expect it to change and what it could make worse. Then wait for approval.

## Rules
- No Pod, cloud deployment or paid call without an explicit yes. State GPU, time limit and cost first. One GPU, automatic shutdown, then verify zero Pods.
- Never print or copy keys or tokens.
- Edit only `versions/v2_h100/b200_match/` (and `versions/v2_h100/onprem/` in part C). Do not edit `latency_stability`, `versions/v2_h100/project/`, V1, V3, or `server/live_server.py` / `server/tryon_server.py`.
- Picture quality must not drop: no change to model, weights, steps, resolution, reference size or output JPEG quality; no quantization.
- Report only what you actually ran. Label estimates.

## A. Improvements (free, local)

Every option must be changeable **on one running server** (page address or a message from the page), so several can be compared in a single test without reloading the model. Defaults stay as in the 9 December run. Show active values in the `?bench=1` panel and write them into the downloaded report. Reject out-of-range values. Add tests.

1. **Ghosting:** crossfade length (`fade=0`, `80`, `150`, `250`).
2. **Camera sharpness:** minimum upload JPEG quality (`jpegmin=0.5`..`0.8`). It may increase delay on a slow link.
3. **Pictures in flight:** `inflight=2`..`6`.
4. **Frame pacing:** `paced` (default) or `immediate_original` (the existing server switch), selectable per session. Expect less smoothness.
5. **Body-pose wait for long sleeves and trousers:** today pose can still delay the send for these. Find a way not to delay the picture while keeping each pose matched to its own picture and the bare-limb check working. If there is no safe way, say so.
6. **Model speed, pixel-identical only:** turn the verified garment-latent cache on for the live test; make `torch.compile` modes comparable in the offline benchmark. Anything that changes pixels stays off.
7. **Delay breakdown:** record each stage (browser encode, upload, server wait, model, interpolation, pacing, pose, server JPEG, download, browser decode, draw) in the report. Do not assume the browser and server clocks agree.

Then run `b200_match/tests/check_local.py`, rehearse the startup locally with the stand-in model, confirm protected folders are unchanged, write a short results note and **stop**.

## B. One live test (paid: ask first)
Re-check price and balance. On 9 December the balance was $3.66, below Runpod's one-hour minimum of about $4.40, so a run needs a top-up first. India H100 was $4.39 per hour; previous limit 35 minutes and $3.

Give the user a short test sheet: which address values to try, in what order, with the same movements each time (still, fast arm movement, lean in, long-sleeve garment, switching garments), and to download the report after each. Change one setting at a time. Compare saved reports and say which values helped, which did not, and what the numbers cannot show.

## C. Server zip (only after the user chooses the settings)
- `onprem/serve.py` must use the chosen settings: text encoder on the GPU (`gpu_resident`), `baseline` profile plus the choices, and the proven switches. Check how `b200_match/launch.py` passes them (flags and `V2_B200_SWITCHES`).
- `onprem/build_release.py` must build from `b200_match` and include `switches.py`.
- **The bundle contains photos of real people in `bench_fixtures/`. They must not be in the zip**, nor `bench_b200.py` or `compare_b200.py`. Make the build fail if they or any `people` folder would be included.
- Keep the old zip as a renamed backup. Update `DEPLOY.md` with the chosen settings, measured figures and what has never run on a real server.
- Unzip into an empty folder, run `serve.py`'s settings with the stand-in model, run `verify.py`, and list the contents to confirm no people photos or credentials.

## Hand back
After A and again after C: files changed and why, test output, what remains unproven. Update `CONTEXT.md`.
