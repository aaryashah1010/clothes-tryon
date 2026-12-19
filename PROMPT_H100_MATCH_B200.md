# Task: make the H100 try-on give the same picture quality as B200, and get as close as possible to its smoothness and speed

## The goal, exactly
- **Hardware: H100 only.** Do not propose or test any other GPU for deployment. B200 is only the reference to match.
- **Quality: the same as the B200 demo.** Garment identity, printed text, patterns, closures, sleeves, face, pose and background. This is the requirement that cannot be traded away.
- **Smoothness and speed: as close to B200 as possible.** If H100 cannot reach it without losing quality, say so with numbers. Do not trade quality for speed.

## Before you change anything
Reply with: (1) the goal in your own words, (2) your plan, (3) the files you will create or change, (4) what you cannot do without a paid GPU. Then **wait for approval**.

## Hard rules
- **No paid action without a yes in this conversation:** no Pod, no Modal deploy, no cloud job. State GPU, time limit and cost first. One GPU at a time, automatic shutdown, then verify nothing is billing. Having an API key available, or running without permission prompts, is not approval.
- Never print, copy or move keys or tokens (`tools/.env`).
- **Not allowed, because they change quality:** FP8/INT8 or any quantization, weight editing or pruning, fewer than 2 steps, lower resolution or reference size, lower output JPEG quality, reference K/V caching mode, a different model or decoder.
- Do not edit `versions/v1_normal_b200/`, `versions/v2_h100/project/`, `versions/v2_h100/latency_stability/`, `versions/v2_h100/onprem/`, `versions/v3_weight_space/`, `server/live_server.py` or `server/tryon_server.py`. These are the frozen references and the tested version.
- **Work in a new folder `versions/v2_h100/b200_match/`,** copying only the sources you need from `latency_stability` (no `bundle`, `.runtime` or `node_modules`).
- Report only what you measured. Label estimates as estimates.

## Facts you can rely on (verify the code yourself)
Both versions: FLUX.2-klein-4B unchanged weights, FluxRT `32206e8255b085b9075e05d389781bcbc728d513`, 768x432, 2 steps, 512x512 garment reference, tiny VAE, interpolation exponent 2 (4x) on B200, output JPEG 92, send cap 20 FPS, spatial cache off. B200 record: `versions/v1_normal_b200/version.json`.

Known differences in the H100 version:
1. **Text encoder.** B200 keeps it on the GPU (`gpu_resident`). H100 version moves it to CPU (`cpu_offload_cached`), so a new garment instruction costs about 3-4 s (resident: about 30 ms). An H100 has 80 GB and resident used about 15 GB, so offloading is not needed.
2. **Stream engine.** New `engine.py` / `server_h100.py` instead of the original FluxRT stream processor and `live_server.py`.
3. **Web page.** A modified copy with its own profiles. The 9 December H100 test used the `latency` profile: 2x interpolation, 2 camera frames in flight, no fading. `profiles/baseline.json` holds the B200-style display values.
4. **Connection.** The H100 test went through a Runpod web relay (round trip about 0.5 s).

Reference material:
- B200 saved output images with identical inputs, `gpu_resident` mode: `D:/Projects/ring_virtual_tryon/.local_runs/full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d/results/gpu_resident/paired_outputs/`, with settings and input hashes in `gpu_resident.json` beside it. B200 measured about 13.1 generated pictures per second in that offline run. In live sessions it reported about 9.1.
- The runner that produced them: `versions/v2_h100/project/experiments/lower_gpu/bench_runner.py`.
- H100 live test: `D:/Projects/ring_virtual_tryon/fynd-livegpu-benchmark-20261209-000428.json` and `.mp4`: 1065 ms median delay, about 143 ms model time, 2.9 new pictures per second (the GPU was waiting for input).

## Work, in order

### Step 1. Prove input parity (free)
Compare everything that reaches the model in the B200 path and the H100 path, line by line: camera frame crop, resize method and colour order; garment decoding, transparency background, resize and colour order; instruction text (`site/src/core/prompts.ts` against the B200 built page); seed; steps; camera upload JPEG quality, **including any automatic lowering on slow links**; output encoding. List every difference and fix each so H100 matches B200. Add tests that fail if they drift.

### Step 2. Keep the text encoder on the GPU (free to write)
Use `gpu_resident` on H100. `config.load_profile` in your copy currently insists on offload; change that there. Garment switching should no longer pause for seconds.

### Step 3. B200 display behaviour as the default (free)
Use the `baseline` values: 4x interpolation, 4 camera frames in flight, fading, 700 ms hold.

### Step 4. Delay reductions that cannot change pixels (free to write, switchable, one at a time)
- `server_h100.py` waits for body-pose detection before sending each picture (about 35-44 ms). Run it so it does not delay the send, or only when the page actually needs the pose, keeping each pose matched to its own picture.
- The upstream `pipeline.py` function `profile()` calls `torch.cuda.synchronize()` about a dozen times per picture and prints nothing. Replace it with a no-op from your launcher; do not edit FluxRT files in place.
- Encode the garment reference once per garment change instead of on every frame, only if the result is identical.
- Note: `engine.py:schedule()` holds the real picture behind the in-between ones. The original B200 path also paces frames, and sending the real picture first would reduce smoothness. Keep B200-like pacing as the default; make any other behaviour a switch and report the trade-off.
- Optional, off by default: faster `torch.compile` modes. Check for recompiles and pixel differences.

For each change: a test with stand-ins (`tests/fakes.py`), and an on/off switch.

### Step 5. Local checks (free)
Run the existing checks for your copy (Python tests, frontend tests, typecheck, build) and show the real output. Verify the protected folders are unchanged (`tools/freeze_project_versions.py verify`).

### Step 6. One measured H100 run (paid: ask first)
Use the existing Runpod adapter (`versions/v2_h100/latency_stability/runpod/`, copy it into your folder). Its last quote: H100 India $4.39 per hour, 35 minutes maximum, $3 limit; the account balance was about $5.22, so assume **one attempt**. Re-check price and balance before asking. Rehearse the whole startup locally with a stand-in model before requesting it.

In that run, in this order:
1. Run the same offline saved-photo benchmark with the same inputs, seed and settings as the B200 reference. Save the images.
2. Compare H100 against the B200 images: per-image difference numbers and a side-by-side page for a person to review. Exact pixel equality across different GPUs is not expected; judge visible garment, text, face and background differences.
3. Measure each Step 4 switch off and on: pictures must be identical (or the difference stated), and report model milliseconds and new pictures per second.
4. Then open the live link for the user: report camera-to-screen delay, new AI pictures per second, delivered and displayed frames, and garment-switch time.

If time runs short, items 1 and 2 matter most.

## Hand back
`versions/v2_h100/b200_match/REPORT.md` containing: every file changed and why; the parity differences found; test output; a table of H100 against B200 (quality, model ms, new pictures per second, delay, switch time) with each value marked **measured** or **not measured**; whether the quality and speed goals were met; and what remains unproven. Do not write "same accuracy" unless the side-by-side review supports it, and note that no formal accuracy score exists.
