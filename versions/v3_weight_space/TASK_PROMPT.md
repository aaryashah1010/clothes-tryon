# V3 Weight Space Engineering and Test Prompt

Implement and evaluate an isolated V3 experiment for our live clothes try-on application. The goal is to reduce model storage and peak GPU memory enough to make cheaper GPUs practical while preserving garment fidelity and useful live performance. Investigate genuine weight-space programming as requested by the manager. Keep ordinary quantization as a separately measured comparison.

Complete the authorized local engineering and local CPU checks. Prepare a concrete GPU test plan, then obtain fresh quoted-cost approval before any paid cloud step. Do not stop at a generic explanation, dismiss the idea without inspecting the actual runtime, or claim a successful smaller model before measuring one.

## 1 Work only in V3

The legacy project is `D:\Downloads\ring_virtual_tryon\clothes_tryon`.

- V1 normal B200 is frozen at `versions/v1_normal_b200/`.
- V2 H100 work lives at `versions/v2_h100/`.
- Your working folder is `versions/v3_weight_space/` and its code root is `project/`.

Read the version folders' rules, V3 `version.json`, V3 `manifest.json`, the main `CLAUDE.md` and the latest main `CONTEXT.md`. Respect applicable agent instructions.

All V3 implementation, tests, dependency files, launchers, derivative checkpoints and reports must stay within the V3 directory. A short status update to the main `CONTEXT.md` is allowed. Do not change V1, V2, the legacy `server/`, the legacy `experiments/`, or the legacy frontend to implement this work. Do not move files out of those folders, reset the dirty repository, or commit unrelated changes.

Use `project/experiments/weight_space_v3/` for the new experiment package. The copy at `project/experiments/lower_gpu/` is the inherited local V2 baseline; use it read-only through explicit adapters where possible. Avoid mutable global monkeypatches. Do not import Python files from sibling version directories, create links into them, or write to their caches. Preserve the initial manifest; record later revision manifests separately.

V3 initially contains the recorded built frontend. Historical frontend sources were not reconstructed. Do not silently rebuild it from unrelated current source or change image/transport quality to make a speed result look better.

## 2 Establish the baseline

Our model is FLUX.2-klein-4B through FluxRT revision `32206e8255b085b9075e05d389781bcbc728d513`. The existing V2 optimization moves the text encoder to the CPU between prompt changes and optionally caches prompt embeddings. It does not reduce the 4B transformer or change its weights.

Preserve 768 x 432 output, two steps, 512 x 512 garment references, tiny VAE, interpolation exponent 2, JPEG quality 92, send FPS 20 and disabled spatial cache. Keep seed, conditioning, scheduler, prompts, preprocessing and reference order fixed between paired tests. Portrait mode, lower resolution, fewer interpolation frames and JPEG changes are separate experiments and must not be introduced here.

Supporting B200 measurements showed 15,147 to 7,421 MiB steady PyTorch allocation, but only 15,699 to 15,404 MiB overall allocated peak, with little generated-FPS change. Treat these as previous B200 evidence, not V3 results. H100 ran the optimized pipeline, but its phone session did not save camera images. Do not fabricate a visual H100 comparison or treat different live sessions as a controlled hardware benchmark.

Inventory actual components separately: transformer, text encoder, VAE, interpolation, activations, allocator reserve and compile caches. Shrinking transformer weights does not shrink all of these. Measure peak memory during model loading, compile/warmup, uncached prompt changes, cached changes and steady generation.

## 3 Inspect primary sources and compatibility

Read the primary WSP sources and implementation before choosing an edit:

- https://rikiyat.github.io/blog/weight-space-programming/
- https://arxiv.org/abs/2611.25476
- https://github.com/Gen-Verse/WeightCode

Check the official compression candidates separately:

- https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8
- https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-nvfp4
- https://huggingface.co/docs/diffusers/quantization/overview

Record the exact revisions, actual checkpoint formats, supported kernels, licensing and compatibility with our pinned FluxRT graph. Availability in Diffusers or ComfyUI does not establish compatibility or speed in FluxRT. FP8, INT8 and NVFP4 are different formats; do not infer that one failed method proves all methods fail. Distinguish native arithmetic from dequantizing packed weights at inference.

No full training job, teacher dataset generation or large checkpoint download is authorized at this stage. If local weights are unavailable, implement inspectable tensor-level code and small CPU checks, and clearly mark real-model validation as pending. Public source inspection and local code preparation do not establish quality results.

## 4 Build independent experiment tracks

Create explicit configurations for at least these modes:

1. `baseline_v2`: the unchanged local V2 computation and settings.
2. `wsp_candidate`: one explained, reversible weight-aware structural edit.
3. `quantized_candidate`: one compatible reduced-precision candidate, if the compatibility audit supports it.

Keep tracks independent initially. Do not combine pruning, quantization, a decoder replacement and new settings in the first candidate; we need to attribute any improvement or regression.

For actual WSP, build a program that inspects relevant tensors and, when available, calibration activations, proposes a specific edit with a reason, constructs the edited network and checks its effect. Select a bounded first hypothesis based on the audit, such as replacing a demonstrably redundant projection with an explicitly smaller factorization or removing compatible redundant channels. Do not blindly zero weights, delete attention heads, alter residual scales or assume a particular neuron controls garment prints. If no defensible edit emerges, record that result and the missing evidence rather than inventing a success.

Explain whether each candidate reduces parameter count, stored bits, arithmetic, or only runtime residency. Dense zeros are not physical compression or a dense-kernel speedup. Merely running an existing quantizer is not a demonstrated WSP result. A small toy test validates implementation mechanics, not FLUX compression.

Preserve original checkpoints as read-only inputs. Write derivatives under a V3-specific namespace with base-checkpoint hashes, edited tensor names/shapes, original and resulting parameter/byte counts, algorithm, calibration-set identity, seed and runtime revision. Use safe tensor serialization where applicable. Avoid untrusted pickle loading. A restore operation must reconstruct the original computation; do not overwrite it in place.

## 5 Engineering deliverables

Use the repository's style and the simplest structure that supports:

- Config validation with baseline as the default and opt-in edits.
- A model/component inventory and compatibility report.
- Separate WSP and quantization adapters with explicit unsupported errors.
- Serialization, reload and edit provenance, including protection against applying an edit twice or to the wrong checkpoint.
- An offline saved-input runner and a paired report generator.
- A V3-only live launcher and scoped cloud operator when needed for the later approved test.
- Local CPU tests for the new code, an experiment state file, run instructions and rollback instructions.

Imports and help/describe/report commands must not allocate a GPU, contact Modal, create cloud resources, download models or perform a paid image request. Keep dependency changes inside an isolated V3 environment; do not alter the existing project's Python environment.

The future cloud operator must use unique `fynd-tryon-v3-...` app names, separate state/result/cache namespaces, explicit workspace/region selection, one selected GPU, allocation timeout and an independent absolute-deadline watchdog. It must refuse to overwrite another version's app and report cleanup failures. Do not simply run the copied historical defaults. Ensure desktop/mobile private links carry the correct authentication and that CSS/JS assets load under that authentication scheme. Never print keys or put API credentials into the frontend or reports.

## 6 Run local checks before asking for paid testing

Run only the new V3 CPU checks and relevant static checks. Cover configuration rejection, import side effects, unchanged baseline dispatch, tensor shape/dtype/bias handling, serialization/reload, original-model restoration, edit idempotency guards, wrong-checkpoint rejection, cache identity and report units. Use small synthetic tensors and mocks for unsupported hardware paths.

Hash-check protected V1/V2 source without importing their runtime. Report new V3 changes against its initial manifest as expected development differences. Do not run all historical tests across all version folders or present mocked CUDA checks as real GPU tests.

## 7 Prepare staged GPU validation

Before any deployment, build, model download, GPU allocation or paid API request that can cost money, present the selected account/GPU/region, sequential stages, total allowance including startup, estimated compute/setup cost, storage/network extras, allocation timeout and fixed shutdown deadline. Ask for explicit approval. Earlier closed-run approvals are not authorization. Do not silently switch GPU, region or provider, extend the deadline or retry a paid run.

After approval, compare the baseline and one candidate on the same selected GPU with the same inputs. Use one GPU at a time. Distinguish warm versus cold compile/cache conditions, synchronize CUDA timing, and do not run both models resident simultaneously unless that memory arrangement is itself the specified test.

First complete a saved-photo smoke test and paired quality review. Use existing authorized local fixtures. Separate calibration from held-out evaluation; a handful of reused photos is only a smoke test. Cover plain tops, fine stripes, text/logos, printed base-shirt leakage, women's open/closed jackets, long sleeves and hands. Report missing cases rather than silently substituting unrelated images. Save the paired PNGs and a readable offline gallery.

Only move to human webcam testing after the selected candidate passes the saved-input stage and the approved budget still covers it. Give the complete private phone/desktop link and brief steps. Ask before recording or persisting webcam images. Compare slow movement, hands across the chest, fast movement, garment switching, stop/restart and reconnect. Two-user operation remains a separate capacity test; never infer it from free VRAM alone.

## 8 Measure results honestly

For each mode record:

- Exact hardware, source/model hashes, precision and image/runtime settings.
- Transformer parameter count and serialized size, plus total pipeline checkpoint size.
- Phase-specific peak allocated/reserved GPU memory, device memory and steady allocation.
- Generated base FPS and p50/p95 frame generation times, separately from interpolation, received and displayed FPS.
- New-prompt and cached-prompt delay, first real generated frame, startup stages, errors and OOMs.
- Paired images and quality review covering garment identity, text, pattern, closure, face/body preservation and temporal flicker where video is available.
- Billed usage when available; label estimates and do not equate provider credits with zero cost.

Use image error/perceptual metrics as supporting diagnostics. They cannot establish correct garment details by themselves. Establish baseline repeatability and keep the final held-out set out of candidate selection. A natural-language instruction to preserve quality does not guarantee identical outputs on every input.

Propose acceptance thresholds before the paid run. Suggested engineering targets are at least 20% smaller transformer storage or physical parameter count, a meaningful reduction in full-workload peak VRAM, no more than 10% regression in generated FPS on the same GPU, and no material garment-fidelity regression in the reviewed cases. Label these as proposed targets, not existing results. Report storage success separately from a deployment success: a smaller checkpoint that does not improve cheaper-GPU fit or usable-session cost has not met the deployment goal.

Stop an OOM, invalid-output, serious-fidelity-regression or expired-budget run, save safe diagnostics and verify shutdown. A rejected candidate is a useful result. Do not relax resolution or quality thresholds after seeing the result just to declare success.

## 9 Final handoff

Provide exact file paths, local commands and CPU-check results. Separate implemented, locally checked, GPU measured, visually reviewed and still pending items. For real runs, include the paired gallery, measurements, acceptance decision, known limitations, scoped shutdown evidence and a short manager summary comparing V1, V2 and V3 without overstating WSP.

Begin with the local audit and implementation now. Complete the engineering and local checks before requesting the costed GPU approval. Keep the tested V1 and V2 code intact throughout.
