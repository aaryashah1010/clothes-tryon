# Lower-GPU memory experiment (opt-in, no deployment yet)

**November22 measurement update (supersedes engineering-only claims below):**
the approved isolated B200 photo test completed all three modes. Four pairs
per mode,12 PNGs; all8 candidate/baseline pixel comparisons exactly equal.
Core generated FPS medians13.30/13.40/13.48. Steady PyTorch allocation
15147→7421MiB (~7.545GiB saved); overall peak15651→15404MiB (247MiB saved,
because prompt misses still move the encoder onto CUDA). Uncached prompt
switches take3–4.4s; real cache hits were observed. These are B200 results,
not evidence of L4 fit/speed. The isolated live transport/settings check also
passed (~17.47 received FPS including interpolation); manual camera/phone/AI
upload quality remains pending. Fixed test stop20:30:51 IST November22.
See `FULL_TEST.md`, `CONTEXT.md` and
`artifacts/b200-full-20261122/comparison-summary.json`. Earlier estimates below
are historical: the actual cached BF16 text encoder is ~7.49GiB, and the
RTX PRO6000 Blackwell full server card is96GB (old48GiB wording is incorrect).

## What this is for

Shrink the VRAM footprint of the existing live try-on so we can run it on a
smaller or cheaper GPU than B200 without changing the visible quality
contract (resolution, steps, reference size, JPEG quality, send FPS,
interpolation). Protected servers are untouched; the FluxRT compute path
is untouched; only how we hold the Qwen3 text encoder in memory changes.

This is **engineering only**. No GPU has been invoked, no comparison has
been run, no speed/memory saving has been measured.

## Repository evidence we are building on

The grounded facts from this repo, checked before touching code:

- `cloud_modal/modal_app.py` line 41: default live GPU is **B200** (fallback
  list includes `H100`, `L40S`, `RTX-PRO-6000`, `H200`).
- `cloud_modal/modal_app.py` line 50: live args `--steps 2 --tiny-vae
  --interp 2 --jpeg-quality 78 --send-fps 20 --width 768 --height 432`.
  The live apps today are deployed with `--jpeg-quality 92` (see
  `CLAUDE.md`), which is a separate operator choice at deploy time.
- `cloud_modal/modal_app.py` line 54: `enable_spatial_cache: false` and
  `reference_image_resolution: 512x512` are forced as overrides. The
  comment records that spatial cache ON made moving-person output collapse
  to ~2 fps on Modal.
- `cloud_modal/modal_app.py` lines 38-39: the `FLUX.2-klein-4B-int8`
  companion model was previously tried via FluxRT's `--int8` path and
  explicitly removed from `MODEL_DIRS` with the comment "no help for text,
  or slower". This is prior evidence that whole-transformer INT8 via
  optimum-quanto is NOT a free quality win for our image-conditioned,
  text-heavy prompts.
- `experiments/mpeg_diffusion/upstream/FluxRT/src/fluxrt/stream_processor/model_inference_subprocess.py`:
  - `load_models` loads the transformer (`Flux2Transformer2DModel`,
    4 B params, BF16), the text encoder (`Qwen3ForCausalLM`, BF16),
    the VAE (`DiffusersTAEF2Wrapper` when tiny_vae is on, or the full
    `AutoencoderKLFlux2`) and RIFE (`IFNet`, fp16).
  - `update_prompt_embeds` calls `pipe.encode_prompt(...)` ONCE per prompt
    change; the resulting `prompt_embeds` are cached on the subprocess.
  - `process_frame_with_pipeline` does NOT call the text encoder; the per-
    frame hot path is transformer forward + VAE decode + RIFE interp.
- `tools/probe_lower_gpu.py` and `CONTEXT.md` change log, 2026-11-17: an
  approved **RTX PRO 6000 Blackwell (48 GiB)** trial recorded **peak
  sampled GPU memory 22,529 MiB** at our live settings with the current
  FluxRT configuration, ~17 received fps (interpolated) and ~17.6 median
  server output fps, verified device `NVIDIA RTX PRO 6000 Blackwell
  Server Edition`.
- `cloud_modal/modal_app.py` line 41 comment: B200 showed ~22 fps and H100
  ~16 fps with the current settings (observational, not benchmarked here).

## Bottleneck analysis (grounded, with file references)

### What consumes VRAM

| Component | Approx. size, BF16 | When resident |
| --- | --- | --- |
| Transformer `Flux2Transformer2DModel` | ~8 GiB (4 B params × 2 bytes) | Always. |
| Qwen3 text encoder | ~5-7 GiB (model files are ~6 GiB of the ~15 GiB download) | Baseline: always. With this experiment's `cpu_offload`: on CPU, briefly moved to CUDA on prompt change. |
| Full `AutoencoderKLFlux2` | ~0.3 GiB | Only when `enable_tiny_vae: false`. Our deployment uses tiny VAE. |
| `DiffusersTAEF2Wrapper` (taef2) | ~10 MiB | When tiny_vae is on (production). |
| RIFE `IFNet` (fp16) | ~15 MiB | Always. |
| Reference latents + packed cache | A few MiB | Always. |
| Activations at 768×432 (2 steps, 512 text tokens, 2 refs 512×512) | ~2-4 GiB peaks | Per forward. |
| `torch.compile` Inductor graphs + kernel caches | ~1-2 GiB resident | After first compile (cached to `/models/inductor-cache`). |
| Fragmentation / reserved-vs-allocated gap | ~1-3 GiB | Observed on RTX PRO 6000. |

The observed **22.5 GiB peak** on RTX PRO 6000 is consistent with that
inventory (roughly 8 + 6 + 3 + 2 + 3 GiB with alignment and slack).

### What dominates frame generation time

Per-frame live loop (`process_frame_with_pipeline`): transformer forward
dominates — 2 steps at 768×432 target + 2 reference latents + 512 text
tokens → ~4.1k projection tokens per step. RIFE interpolation adds a
fraction of the transformer cost. Tiny VAE decode is negligible. The
JPEG encode, pose detection and WebSocket send are off the GPU.

The text encoder is **not in the hot path**. Moving it on and off CUDA
during a prompt change costs tens to hundreds of milliseconds (empirical
GPU-dependent), but prompt changes happen on the order of seconds or
longer (a user switching garment), so they do not degrade displayed FPS.

### What dominates startup time

1. Container boot + torch import.
2. Model weight read from the Modal volume (~15 GiB total, one-off per
   cold start).
3. `torch.compile` graph construction on the first few shapes.
4. First-frame warmup pass (the server already skips emitting visible
   frames for the first ~1.5 s per visitor, see
   `server/live_server.py` line 417).

CONTEXT records cold start as "several minutes" for the first deploy and
"~25 s" for the engine load on first client connection (CLAUDE.md).

### Which constraint we are actually hitting

For the stated goal — "cheaper, lower-memory GPU" — the binding constraint
is **resident VRAM**, not compute. The B200/H100 are overkill on VRAM;
they are chosen for compute speed. Any savings in resident VRAM open up
24 GiB and 32 GiB classes. Compute speed is a **different problem** and
is not what this experiment addresses. We are deliberately not trying to
make frames generate faster.

Four distinct goals the brief asked us to keep separate:

| Goal | This experiment addresses it? |
| --- | --- |
| Reduce resident VRAM | **Yes** (text encoder CPU offload). Estimated 5-7 GiB saving; to be measured. |
| Reduce parameter count | No. Would require model surgery / distillation. |
| Improve displayed FPS | No. The compute path is unchanged. |
| Reduce cold-start time | No. If anything, lazy-loading the encoder adds a small per-prompt cost on first encode. |

## Options evaluated for 24-48 GiB GPUs

Ranked by (a) evidence strength, (b) effect on the compute path, (c)
implementation risk. Items marked **not pursued here** are explained.

1. **Text-encoder CPU offload** — implemented. The parent FluxRT loader is
   run with `self.device` temporarily set to `"cpu"`, so every module
   materialises on CPU; the compute modules (transformer, VAE, RIFE) are
   then moved to CUDA one at a time and the text encoder stays on CPU.
   Startup peak therefore never contains the encoder. On a prompt change
   the encoder is moved to CUDA, inference runs under `torch.no_grad()`,
   and the encoder is moved back; if the move or the encode OOMs, the
   encoder is restored on CPU and a CPU fallback encode runs. Expected
   VRAM saving ~5-7 GiB (inventory arithmetic, not measured). Per-frame
   transformer/VAE/RIFE path is byte-identical to the baseline. The
   GPU-encoded embedding should match the baseline numerically for the
   same prompt; the CPU-fallback encode has NOT been verified for
   numerical parity and may diverge slightly in dtype rounding.
2. **Persistent prompt-embedding cache** — implemented (optional add-on to
   option 1). Repeated prompts (which is most of the catalog traffic
   because prompts are derived from garment metadata) skip the text
   encoder entirely. On-disk safetensors, ~5-10 MiB per prompt. The cache
   key pins the FluxRT revision plus a SHA over the text-encoder config
   and weight-file fingerprint; a mismatched entry is treated as a miss,
   so a model swap can never serve a stale embedding. Only entries
   produced on the GPU encode path are persisted; the CPU-fallback path
   is not cached because its numerical parity is unverified.
3. **Smaller full VAE → tiny VAE (taef2)** — already enabled in
   production. No further headroom.
4. **Flow upscaler off** — already off. No further headroom.
5. **Spatial cache off** — already off; CONTEXT records that turning it on
   crashed FPS. Not touching this.
6. **INT8 transformer via optimum-quanto** — reproducible but **not
   recommended**. FluxRT already supports this via
   `enable_int8_quantization` and a separate `FLUX.2-klein-4B-int8`
   model folder. The companion folder was removed from `MODEL_DIRS` in
   `cloud_modal/modal_app.py` with the comment "no help for text, or
   slower"; re-enabling this path requires re-adding the download and
   paying for its storage on the models volume. Our config exposes the
   knob as `int8_transformer: true` so the result stays reproducible; it
   is NOT the default.
7. **FP8 transformer** — not pursued here. FluxRT has no FP8 path at the
   pinned revision; adding one would require a new quantised model
   build. FP8 E4M3/E5M2 tensor cores exist on Ada (SM 8.9), Hopper and
   Blackwell; FP4 is Blackwell-only. We do not claim it is "Hopper only".
   Architectural risk is high for an uncertain win; defer until after a
   24 GiB offload baseline exists.
8. **CPU offload of transformer blocks** (accelerate `device_map`) —
   not pursued. This cuts VRAM but destroys live latency (every forward
   round-trips weights over PCIe). Only suitable for photo mode. If
   needed, add it as a separate experiment for `tryon_server.py`.
9. **Smaller / distilled model** — not pursued. Requires training data,
   base-model licensing review (FLUX.2 licence) and days of training. Out
   of scope for an engineering phase.
10. **Memory snapshot (Modal alpha)** — not pursued; alpha feature, GPU-
    arch specific, needs separate benchmarking.
11. **Compilation cache reuse across GPU classes** — partially in place
    (`TORCHINDUCTOR_CACHE_DIR` is on the volume). Inductor graphs depend
    on device arch, so a per-GPU subdirectory is probably warranted
    before a cross-GPU comparison (noted in `benchmark_plan.md`).

### Realistic GPU targets

- **48 GiB class** (L40S Ada, RTX 6000 Ada, A6000 Ampere, L40,
  RTX PRO 6000 Blackwell): one observed working point at 22.5 GiB peak on
  RTX PRO 6000 Blackwell. Offload is a convenience, not a requirement
  there. Other 48 GiB cards have NOT been verified at our settings; the
  only prior evidence we have is that single data point. Mumbai capacity
  for these has been intermittent (two L40S trials and three A100-80GB /
  RTX-PRO-6000 trials in the MPEG experiment all timed out without
  allocating a container).
- **24 GiB class** (RTX 4090 consumer, L4 cloud, A5000, RTX 3090, A10G):
  the one 22.5 GiB observation plus compile slack suggests a bare-margin
  fit at best; offload is expected to make this safe. This is the first
  class worth testing. Note that a non-Ada card in this class (A10G,
  RTX 3090) cannot later benefit from FP8 or the INT8-via-quanto path if
  we ever add them.
- **16-20 GiB class** (A4000 16 GiB, RTX 4070 Ti Super 16 GiB, RTX 4080
  16 GiB desktop, A10 24 GiB — border case): a stretch even with offload.
  Would also require INT8 transformer, which prior repo evidence (removed
  from `MODEL_DIRS` in `cloud_modal/modal_app.py`) says hurts text/logo
  quality. Not a target without a human quality A/B.
- **< 16 GiB**: not a target of this experiment.

L4 is a single-SKU 24 GiB Ada card and belongs in the 24 GiB class, not
below. Modal GPU pricing is public and changes over time; use
`cloud_modal/modal_app.py` plus Modal's price page at execution time
rather than any hard number quoted here.

## Implementation (what is in this package)

| File | What it does | Imports torch/Modal? |
| --- | --- | --- |
| `__init__.py` | Pin the FluxRT revision we support. | No |
| `config.py` | Validated `ExperimentConfig`; explicit knob set. | No |
| `experiment.json` | Baseline-safe defaults (offload OFF). | n/a |
| `prompt_cache.py` | On-disk safetensors cache for prompt embeddings. | Yes (only when invoked on a GPU box). |
| `offload.py` | Monkey-patches `ModelInferenceSubprocess.load_models` / `update_prompt_embeds` to realise the offload policy; sampler thread for peak memory. | Yes (only on a GPU box). |
| `runtime.py` | `LowerGpuInference(ModelInferenceSubprocess)` + install hook. | Yes (only on a GPU box). |
| `launch_experiment.py` | Spawn-compatible launcher for a future bounded trial app named `fynd-tryon-lowgpu-*`. Refuses production app names. | No at module scope. |
| `bench_runner.py` | Offline benchmark: 4 warmup frames + 20 measured frames on synthetic input, records timing + peak CUDA memory. Invoked by `cloud_modal/lower_gpu_trial.py` only. | Yes (only on a GPU box). |
| `manage.py` | Local inspection: `describe` / `syntax` / `report`. No torch, no Modal. | No |
| `test_config.py` | Pure config unit tests. Not executed in this phase. | No |

## Driver (cloud, not executed)

`cloud_modal/lower_gpu_trial.py` is the per-GPU-class benchmark driver.
It reuses `cloud_modal/mpeg_trial_core.py` so phase vocabulary, exception-
class preservation and GPU-identity checks are identical to the MPEG
experiment's. Each operator run picks the target card via environment
variables before `modal deploy`/`modal run`:

```powershell
$env:LOWER_GPU_APP_NAME = "fynd-tryon-lowgpu-l4"
$env:LOWER_GPU_SPEC = "L4"
$env:LOWER_GPU_MARKERS = "L4,L4-24GB"
$env:LOWER_GPU_MIN_VRAM_GIB = "20"
```

Each run writes a `summary.json` + per-phase JSON into the
`fynd-tryon-lowgpu-results` volume. All trial machinery writes explicit
phase records; a CPU preflight that passes is NEVER read as a GPU
validation signal.

## What is NOT changed

- Nothing under `server/` (protected).
- `cloud_modal/modal_app.py` (the production deployment).
- `cloud_modal/multi_user_trial.py` (the two-user queue).
- `cloud_modal/mpeg_trial*.py` (the MPEG experiment).
- `site/`.

See `benchmark_plan.md` for the ordered A/B plan and the exact commands.
