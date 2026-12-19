> **Do not use for current work.** The goal changed on 9 December: H100 only, matching B200 quality. Use `PROMPT_H100_MATCH_B200.md` instead.

# Task: remove the GPU memory spike so the live try-on can run on a smaller GPU

## Goal
Today the GPU holds about 9 GB while running but spikes to about 15 GB whenever a new instruction (prompt) arrives, because the Qwen3 text encoder is moved from CPU to GPU to encode it. Make sure **the text encoder never goes onto the GPU in the live server**, so peak memory stays close to steady memory. Do not change the model weights, image settings or picture quality.

These memory figures come from earlier runs (about 7.4 GB steady and 15.4 GB peak in PyTorch counters; about 9 GB reported by the driver). Treat the new peak as unknown until measured.

## Read first
`CLAUDE.md`, `CONTEXT.md` (top section), `versions/AGENTS.md`, `versions/v2_h100/AGENTS.md`, then:

- `versions/v2_h100/project/experiments/lower_gpu/runtime.py` (`LowerGpuInference.update_prompt_embeds`, `_encode_on_cpu`, `_try_prompt_cache_hit`), `prompt_cache.py`, `offload.py` (`text_encoder_identity`), `config.py`
- `versions/v2_h100/latency_stability/engine.py` (`Inference`, `conditioning`), `server_h100.py` (`set_conditioning`, `DEFAULT_PROMPT`), `launch.py`, `prepare.py`
- `versions/v2_h100/latency_stability/site/src/core/prompts.ts`, `core/garmentRules.ts`, `livegpu.ts` (around the prompt and conditioning code), `garments.json`
- `versions/v2_h100/onprem/serve.py`, `install.sh`, `build_release.py`

## Where you may write
Only in `versions/v2_h100/latency_stability/` and `versions/v2_h100/onprem/`.

**Do not edit** `versions/v2_h100/project/` (the protected initial V2 copy, checked by hashes), `versions/v1_normal_b200/`, `versions/v3_weight_space/`, or `server/live_server.py` / `server/tryon_server.py`. Change behaviour by subclassing or overriding from `latency_stability` (for example in `engine.Inference` or a new module).

## What to build

### 1. A list of every instruction the page can send
`prompts.ts` builds the text with `promptFor(garment)` and `outfitPromptFor(top, bottom)`.
- **Generate the list by running that TypeScript code**, not by rewriting the rules in Python. The cached text must match byte for byte.
- Cover every catalog garment, every outfit combination that produces a different string, every choice the upload controls offer (top or bottoms, sleeves, hood, pattern, front state, layering, length), and the server's `DEFAULT_PROMPT` (encoded while the model loads).
- Apply the same 600-character truncation the server applies.
- Remove duplicates, write a JSON file that ships with the app, and report how many unique strings there are.
- Add a test that fails if the page can produce a catalog prompt that is not in the file.

### 2. A one-time step that builds the cache on the target machine
A script that encodes every listed instruction and saves it with the existing `prompt_cache.save_entry`.
- Load only what encoding needs (tokenizer and text encoder). Do not load the transformer.
- Use the same call and settings as the live path (`max_sequence_length=512`, output layers 9, 18, 27, dtype `torch.bfloat16`, same key fields). Check that the live code gets a **cache hit** for these entries.
- The cache key includes the weight files' modification times (`text_encoder_identity`), so the cache must be built on the machine that serves, after the models are in place. Do not copy a cache between machines.
- Skip entries that already exist, so it can be re-run.
- Report entry count, total disk size and time taken.

### 3. Live behaviour
- Cache hit: load and use it, as today.
- Cache miss (custom text from the test box, or something unforeseen): encode **on the CPU**. Never move the text encoder to the GPU.
- The existing code does not save CPU-encoded results because they are not verified to match GPU results. Keep that unless you measure the difference.
- A CPU encode blocks the inference loop, so the picture pauses. Measure how long, log it, and make sure the server does not report an error or disconnect the viewer meanwhile.
- Make the policy a setting (default on), so the old behaviour can be restored.
- Log each hit, miss and CPU encode.

### 4. Wire it into the packages
- All profiles should share one prompt-cache folder. Today `serve.py` and `launch.py` put it under the profile's own folder.
- `onprem/install.sh` should run the cache build after the models are verified.
- Add any new files to the file lists in `prepare.py` and `onprem/build_release.py`.
- Update `onprem/DEPLOY.md`.

### 5. Measuring memory
Record peak GPU memory (PyTorch allocated and reserved, plus the driver's figure) after model load, after compile and warm-up, during steady generation, and across at least 20 garment switches including one forced cache miss. Report these separately.

## Optional second task (only after the first is complete)
`engine.py` refuses any GPU whose name lacks "H100". Add an explicit setting that allows a named smaller GPU (for example RTX 4090) for testing. The default must stay H100-only. Do not change image settings.

## Rules
- No cloud deployment, GPU rental, model download or other paid action without asking first, with GPU, time limit and cost. One GPU at a time, automatic shutdown, then confirm nothing is billing.
- Never print or copy tokens or keys.
- Run the existing checks and keep them passing: `.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/tests/check_local.py` (about 87 Python and 72 frontend tests plus build). Use the stand-ins in `tests/fakes.py` for new tests.
- Do not claim a memory or speed result that you did not measure on a real GPU.

## Hand back for review
Write `versions/v2_h100/latency_stability/SPIKE_FIX_REVIEW.md` with:
1. Every file added or changed, and why.
2. How to run the cache build and the tests, with their actual output.
3. The number of unique instructions and the cache size (estimate it clearly if no real encoder was run).
4. What was tested with stand-ins, and what still needs a real GPU.
5. Anything you were unsure about or decided differently from this brief.
