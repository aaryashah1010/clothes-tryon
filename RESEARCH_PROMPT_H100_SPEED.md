> **Do not use for current work.** The goal changed on 9 December: H100 only, matching B200 quality. Use `PROMPT_H100_MATCH_B200.md` instead.

# Research brief: make our live try-on on one H100 as fast and as good as on B200

## Your role
You are a research engineer. Find out where the delay and the speed gap come from, test ideas in order of expected benefit, and report what actually works. A well-supported "this does not help" is a useful result. Do not claim a gain you have not measured.

## The product
Live webcam clothes try-on. The browser sends camera frames as JPEG over a WebSocket; a server runs FLUX.2-klein-4B through FluxRT (pinned revision 32206e8255b085b9075e05d389781bcbc728d513) and sends back a picture of the person wearing the chosen garment. Settings: 768x432 output, 2 denoising steps, 512x512 garment reference, tiny VAE, text encoder offloaded to CPU with prompt cache, JPEG 92, send cap 20 FPS, RIFE interpolation, spatial cache off. One viewer per GPU.

Code: `versions/v2_h100/latency_stability/` (server_h100.py, engine.py, profiles/, site/), `versions/v2_h100/project/experiments/lower_gpu/` (offload), `versions/v3_weight_space/` (compression experiments). Read `CLAUDE.md`, `CONTEXT.md` and `versions/AGENTS.md` first.

## What has been measured
H100 SXM (rented, India, reached from a laptop through the provider's web relay), 9 December 2026, `latency` profile (2x interpolation, 2 camera frames in flight, no fading):

- Camera-to-screen delay: median 1065 ms, 95th percentile 1252 ms
- Round trip for a camera frame: median about 500-550 ms
- Model time per picture: about 125-155 ms; interpolation 6 ms; server-side pose 44 ms
- New AI pictures: 2.9 per second; frames delivered: 4.8 per second
- GPU utilisation about 20-45% and about 9 GB memory in use: the GPU was waiting for input

Evidence: `fynd-livegpu-benchmark-20261209-000428.json` and `.mp4` in the folder above the project.

Earlier, in separate unmatched live sessions, the engine reported about 9.1 new pictures per second on B200 and 6.5 on H100. B200 used 4x interpolation, 4 frames in flight and fading, and looked much smoother.

No accuracy or garment-fidelity score has ever been measured.

## PRIMARY GOAL (updated 9 December 2026; overrides the order below)

**Run the live try-on well on a smaller, cheaper GPU than H100**, with no visible quality loss. "Well" means: it fits in memory with headroom, and produces enough new AI pictures per second to feel live (state the number you measure; H100 gave about 7 per second of model capacity).

Do these first, before the delay questions:

A. **Remove the memory peak without touching weights.** Steady GPU memory with the text encoder offloaded is about 7.4 GB in PyTorch (about 9 GB reported by the driver), but peak is about 15.4 GB because a new instruction moves the text encoder onto the GPU. Precompute the instruction embeddings for every catalog garment and upload option (the prompt cache already exists in `experiments/lower_gpu/prompt_cache.py`), so the encoder never enters the GPU during use. Note the cache key includes the weight files' modification times, so build the cache on the target machine at install. Verify the new peak, including compile and warm-up.

B. **Measure unchanged weights on real smaller GPUs.** Start with RTX 4090 (24 GB), then 5090 or L4 if useful. The current code refuses non-H100 GPUs (`engine.py`, the Runpod adapter); make that selectable in a separate experiment copy. Record memory peak, model time per picture, new pictures per second and side-by-side quality against H100. Fitting in memory does not establish usable speed.

C. **Only if speed or memory is still short:** garment reference reuse (question 3), FP8 (question 4), then quality trade-offs (question 5). Weight-space programming (question 6) last: it has not met the quality bar and saves little.

## Targets
1. Camera-to-screen delay under 500 ms median on a local or nearby network.
2. On H100, at least as many new AI pictures per second as B200 under identical inputs.
3. No visible loss in garment identity, printed text, patterns, closures, sleeves, face, pose or background compared with the unchanged model.

State clearly if a target is not reachable, and why.

## Questions, in this order

### 1. Where does the 1.1 seconds go?
Timestamp every stage: capture, browser encode, upload, server queue, decode, VAE encode, transformer step 1 and 2, VAE decode, interpolation, scheduler wait, pose, JPEG encode, download, browser decode, draw. The parts listed above do not add up to the measured total, so account for the rest. Deliver a stage-by-stage table.

### 2. Delivery and transport (no model change)
- Compare profiles `baseline` and `latency` on identical recorded input.
- Frames in flight 2, 4, 6 against round-trip time.
- Same server reached directly on a local network, versus through a relay.
- Whether WebRTC (hardware video codec, no head-of-line blocking) would beat JPEG over WebSocket. Estimate effort before building.
- Whether interpolation and its pacing add delay, and how much.

### 3. Model speed with unchanged weights
- Profile the transformer on H100 (compiled), and confirm torch.compile is not recompiling.
- Garment reference reuse. Every frame currently reprocesses the garment. By token count the 512x512 reference is about a quarter of the sequence (1024 of roughly 4128). (a) Cache the garment's VAE latents (should be exact). (b) The pinned `transformer_flux2.py` already contains `kv_cache_mode="extract"/"cached"` for reference tokens, but our pipeline path does not use it. Test it. It changes the attention pattern and the reference timestep, and this 4B checkpoint may not be trained for it, so compare quality carefully.
- Faster attention kernels and compile modes available for H100.

### 4. Lower precision (report as quantization, not weight-space programming)
- FP8 on H100: the official `black-forest-labs/FLUX.2-klein-4b-fp8` checkpoint, or FP8 conversion of the loaded linear layers (for example with torchao). The pinned FluxRT has no FP8 path, so check compatibility with torch.compile and the offload code first.
- INT8 was tried earlier and rejected for text quality; do not repeat it without a new reason.

### 5. Fewer computations (quality trade-offs, test separately)
- 1 step versus 2.
- Resolution. Note 576x320 garbled printed text in earlier tests.

### 6. Weight-space programming and structural compression (lowest priority for speed)
Read `versions/v3_weight_space/` first, including the raw results under `project/experiments/weight_space_v3/artifacts/wsp_runs/preview-20261203-5c67f873/`. Known results:
- Low-rank SVD of the 20 fused projections: no useful saving.
- Removing channels to shrink the transformer 15%: failed all development quality checks.
- Removing enough to shrink it 2.7%: passed three checks, failed fine-structure correlation (0.84 against a 0.90 requirement).
- Depth pruning of blocks: implemented, never run.

H100 has ample memory, so memory saved is not speed gained. Only pursue a new hypothesis if you can say why it would avoid the failures above, for example pruning followed by recovery fine-tuning or distillation (this needs training data, a licence check and a separate budget).

## Rules
- Do not edit V1, the initial V2 snapshot, or `server/live_server.py` and `server/tryon_server.py`. Put experiments in a new folder inside the relevant version.
- No paid cloud run without first stating GPU, time limit and cost, and getting a yes. One GPU at a time, automatic shutdown, then verify that nothing is billing.
- Never print or copy keys or tokens.
- Compare on the same GPU with the same recorded input, garment, seed and settings. Change one thing at a time.
- Keep "new AI pictures per second", "frames delivered" and "frames displayed" separate.
- Judge quality with saved side-by-side images reviewed by a person; numbers alone are not enough. Use several people, including women, and garments with text, fine stripes, prints and open and closed jackets.

## Deliverables
1. The stage-by-stage delay table.
2. A ranked list of ideas with expected gain, effort, risk and how you would test each. Cite primary sources.
3. Results for each tested idea, including failures.
4. A recommended configuration, with what remains unproven.
5. Anything you could not verify, stated plainly.

Start with a written plan and the free local work. Ask before spending money.
