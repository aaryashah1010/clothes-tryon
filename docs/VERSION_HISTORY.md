# Fynd Studio Virtual Try On Version History

**Prepared for:** Rahul and the project team  
**Document date:** 27 November 2026  
**Document revision:** 1.1  
**Scope:** Frozen normal B200 baseline, H100 version and isolated V3 weight experiments.

## 1 Executive summary

**V1 is the normal B200 version previously shared with the manager.** It is the reference for live try-on behavior and visual quality. The application uses the pretrained FLUX.2-klein-4B model through FluxRT, with our camera, garment selection, upload preparation, session handling and deployment code around it.

**V2 improves memory management around that same model.** CPU offloading moves the text encoder out of GPU memory between prompt changes, and prompt caching reuses previously computed text embeddings. The model still has the same weights and parameter count. The latest B200 comparison reduced steady PyTorch GPU allocation from 15,147 MiB to 7,421 MiB, approximately 51%. Peak allocation during the complete workload remained around 15 GiB, and generation speed changed little.

The optimized version also ran successfully on an H100 80 GB GPU. The developer's phone test looked good overall, with some delay and a perceived reduction in quality compared with B200. H100 is a deployment candidate requiring further quality review. Two simultaneous users, a smaller GPU such as L4, and production cost per usable session remain unvalidated.

The labels below are working application version labels introduced for communication. They are not new model names, existing Git tags or a claim that each version has completed production acceptance.

## 2 Version overview

| Version | Purpose | Hardware evaluated | Current status |
| --- | --- | --- | --- |
| V1 | Normal demo previously shared with the manager; quality reference | B200 | Demonstrated to the manager; retains known garment limitations |
| V2 | H100 version with CPU offloading and prompt caching; unchanged model weights | H100 80 GB, with supporting B200 validation | Single-user H100 phone trial completed; quality and delay need further review |
| V3 | Isolated weight-space programming and model compression experiments | No V3 GPU run | Separate editable folder prepared from V2; weight changes not implemented |
| Future capacity work | Two active sessions on one GPU, plus a queue | Existing prototype targets B200 | Separate implementation; simultaneous-user validation and V2 integration pending |

The user's current mapping is **V1 = normal B200, V2 = H100, V3 = weight experiments**. Earlier drafts called the B200 and H100 evaluation stages V2.0 and V2.1; those stage labels are superseded. B200 measurements remain supporting validation for V2. Changing the GPU does not itself create a smaller or newly trained model.

### Local version folders

Independent copies now live in `versions/v1_normal_b200/project/`, `versions/v2_h100/project/` and `versions/v3_weight_space/project/`. V1 comes from the recorded normal new-account bundle and is read-only. V2 comes from the actual H100 trial source bundle; V3 starts from a separate copy of V2. Every initial snapshot has SHA-256 provenance. V1 preserves the saved normal bundle rather than reconstructing every historical manager deployment.

The copies include their recorded built frontend. Credentials, private viewer links, model checkpoints, virtual environments and runtime state are excluded. V3 implementation and version-specific deployment operators remain pending; creating these folders did not deploy an app or start a GPU. The legacy workspace and historical evidence remain in place.

## 3 V1 normal B200 demo

### 3.1 Product capabilities

The normal demo combines the following product flows:

- Live webcam try-on with a selected garment reference.
- Men's and women's catalog browsing, category filters and garment switching.
- Uploading a garment, cropping it and preparing it for try-on.
- AI garment preparation through a separate server-side OpenAI service, followed by a preparation loader and replacement of the uploaded preview.
- Garment metadata and prompt instructions for sleeves, patterns, layering and front closure.
- Phone and desktop access through the appropriate demo configuration and private viewer link.

The current repository catalog contains **198 garments: 100 men's and 98 women's items**. Catalog expansion and garment prompt corrections are product work alongside the GPU experiments; they should not be counted as memory savings introduced by V2. The exact catalog in an older manager link depends on the deployed snapshot, and not every current garment has completed live quality review.

### 3.2 Architecture

| Component | Responsibility |
| --- | --- |
| Browser application | Camera capture, catalog, crop/upload flow, garment controls and display |
| WebSocket transport | Sends camera frames and garment instructions; returns generated output and statistics |
| FLUX.2-klein-4B through FluxRT | Generates the person wearing the selected reference garment |
| Text encoder | Converts prompt text into embeddings used by the generation model |
| Tiny VAE and RIFE interpolation | Image encoding/decoding and intermediate video frames |
| MediaPipe tracking and browser workers | Body tracking and work kept off the main browser thread |
| Modal deployment | GPU execution, CPU portal/preparation services and operator controls |
| Separate upload preparation service | Converts a user-uploaded garment into a more suitable reference image |

Live try-on is self-hosted on our GPU. The separate AI garment preparation flow uses an external image service. These are different processing and billing paths.

### 3.3 Behavior and known limitations

The normal live server serves one viewer at a time. Opening another active session can be refused or take over the first session; it does not provide two independent try-ons.

The manager previously reported that men's garments were generally fine, while some women's jackets changed between open and closed fronts on different people. Additional observed issues include a printed shirt underneath influencing the generated garment, occasional motion artifacts and delayed output. Prompt and catalog metadata corrections have been implemented, but consistent closure and print removal across people still require focused validation.

The original normal setup supports separate desktop and portrait phone configurations. The V2 B200 and H100 trials discussed below both used landscape 768 x 432 output. Their results should not be treated as a controlled comparison against an older portrait manager session.

## 4 V2 engineering improvements

### 4.1 CPU offloading

The text encoder is needed when the prompt changes, rather than for every generated frame. V2 keeps it on the CPU between prompt changes while the transformer, image components and interpolation continue on the GPU.

The optimized load path first materializes models on the CPU and moves the required generation components to the GPU. During a new prompt, the encoder can move to the GPU for encoding and return to the CPU afterward. This reduces steady GPU allocation, but a prompt change can still create a substantial memory peak.

**Benefit:** more GPU memory is available during steady generation. **Tradeoff:** moving and encoding a new prompt can pause garment switching. The offloading change does not directly make each transformer frame faster.

### 4.2 Prompt caching

V2 can store and reuse prompt embeddings. A repeated prompt can use its cached result instead of repeating text encoding. Cache entries use runtime/model identity metadata and tensor validation so stale or malformed entries can be rejected and recomputed.

The cached object is the prompt embedding, not a previously generated try-on picture. A cache hit helps repeated prompts compared with uncached offloading; it does not guarantee that switching is faster than the original GPU-resident baseline.

### 4.3 Correctness and failure handling

The experimental implementation adds explicit encoder device restoration, out-of-memory handling, categorized memory measurements and reporting for prompt encoding and generation. A CPU encoding fallback exists for a relevant GPU out-of-memory condition. Actual GPU execution of that fallback has not been demonstrated by these completed trials.

The optimization lives in separate experiment files. The normal live and photo server implementations were preserved, and the normal manager bundle was kept separate for rollback.

### 4.4 Deployment and phone access

The V2 test tooling adds:

- Explicit account and workspace selection, with checks against starting in the wrong account.
- One selected GPU, a fixed end time and an independent cloud shutdown timer.
- Scoped stop and verification of empty test queues and tasks.
- A CPU-only private phone entry that restores the viewer access and current GPU address.
- Correct asset resolution for the nested private phone path, including scripts, styles and tracking files.
- Hardware-specific compilation-cache paths for the newer trial configuration.

The phone entry repairs resolved missing viewer access and a page that loaded without styling or application scripts during testing. The repaired link subsequently worked in the developer's real phone sessions.

### 4.5 Changes outside the completed V2 scope

The completed trials did not introduce a compressed, pruned, distilled or newly trained model. INT8 remained disabled. MPEG-Diffusion remained a separate experiment and did not provide a demonstrated acceleration result for these releases. Automatic provider racing/failover and always-ready GPU capacity are also outside the completed work.

## 5 V2 supporting B200 validation

### 5.1 Test setup

The latest saved-photo comparison ran on one B200 across three modes: the original GPU-resident configuration, CPU offload, and CPU offload with prompt caching. Four fixed person/garment pairs produced 12 saved output images across the three modes. The pairs covered a plain person, a person wearing a printed/plaid shirt, a graphic T-shirt and a closed blazer.

This replays the baseline configuration under controlled fixtures. It is not a measurement of the manager's earlier V1 browser session.

| Setting | Value in the latest B200 and H100 trials |
| --- | --- |
| Base model | FLUX.2-klein-4B; same model weights |
| Generation output | 768 x 432, landscape |
| Generation steps | 2 |
| Garment reference | 512 x 512 |
| Image decoder | Tiny VAE enabled |
| Interpolation | Exponent 2, corresponding to 4x interpolation |
| Output JPEG quality | 92 |
| Send cap | 20 frames per second |
| INT8 and spatial cache | Disabled |
| Active viewers | One |

### 5.2 Memory and generation results

| Measurement | Baseline configuration | CPU offload | Offload with cache |
| --- | --- | --- | --- |
| Steady PyTorch allocation | 15,147 MiB | 7,421 MiB | 7,421 MiB |
| Overall peak allocated memory | 15,699 MiB | 15,404 MiB | 15,404 MiB |
| Overall peak reserved memory | 16,048 MiB | 15,464 MiB | 15,464 MiB |
| Saved-photo core generation median | 13.09 FPS | 13.17 FPS | 13.27 FPS |

The main result is **7.545 GiB saved in steady allocation, approximately 51%**. Overall peak allocation improved by only **295 MiB, approximately 1.9%**. These are PyTorch measurements; total device memory also includes allocations outside that allocator.

Core generation speed was broadly unchanged. A smaller steady footprint alone does not establish that a cheaper GPU will fit the complete workload or provide acceptable live video.

### 5.3 Prompt switching and image comparison

In the saved-photo benchmark, GPU-resident prompt changes took approximately 32-38 ms. Uncached offload changes took approximately 3.09-3.36 seconds. The cached run recorded a roughly 344 ms hit and roughly 3.55-3.65 second misses. These measure prompt switching rather than the entire visible garment-change experience.

The latest eight candidate-versus-baseline image comparisons were not exactly pixel-identical. Mean absolute differences were approximately 0.238-0.442 on a 0-255 channel scale. Average differences were small, but exact numerical parity and general visual equivalence should not be claimed. An earlier 22 November run recorded exact equality for its eight comparisons; that result is specific to that earlier run.

### 5.4 Real phone result

On 25-26 November, the developer tried several catalog T-shirts on the optimized B200 phone link and reported that they looked correct and felt reasonably smooth. This validates those single-user phone examples, rather than the complete catalog, every body type or measured phone latency.

## 6 V2 H100 trial

### 6.1 What changed for H100

The H100 trial reused the V2 cached-offload implementation and the same output settings. The launcher gained an explicit H100 option, strict device validation and an H100-specific compilation cache. The actual allocated device was an **NVIDIA H100 80 GB HBM3**. A webcam-only option skipped repeated saved-photo benchmarking so the session could focus on phone use.

The latest H100 preparation suite passed 20 local control and wiring checks. Cloud CPU preflight, actual device verification, generated output and the private phone page were then exercised successfully. The document and eight script/style/catalog/tracker asset URLs returned successful HTTP responses before the phone test.

### 6.2 Developer phone feedback

The phone camera connected and try-on worked. The developer reported that it looked good overall, with a slight delay and a feeling that quality was a bit lower than B200. The manager has not yet completed the H100 acceptance review recorded here.

The server settings and frozen inference/cache/server source files matched the optimized B200 trial. There was no intentional reduction in resolution, steps or output JPEG quality. The cause of the perceived quality difference remains unresolved.

### 6.3 Live log comparison

The following figures compare **optimized V2 sessions on both GPUs**. The B200 column is not the original V1 manager session. The live sessions used different garments, inputs and durations, so these figures provide diagnostic observations rather than a matched hardware benchmark.

| Measurement | V2 on B200 | V2 on H100 |
| --- | --- | --- |
| Median engine-reported base FPS | 9.14 | 6.54 |
| Subsequent prompt cache miss-to-save times | 2.739-3.185 seconds | 3.021-4.259 seconds |
| Received FPS in laptop synthetic probe | 17.28 | 19.25 |
| Tracebacks or out-of-memory errors found in committed live log | None | None |
| Developer phone feedback | Correct and reasonably smooth | Good overall; slight delay and perceived quality reduction |

Engine base FPS concerns fresh model updates. Received FPS includes interpolation and transport effects. Network conditions differed markedly between the laptop probes; higher received FPS does not establish faster model generation or lower phone latency. The lower H100 base rate and longer prompt encoding can contribute to delay, but they do not by themselves explain a visual-quality change.

The saved-photo core FPS in Section 5 and the live engine FPS above use different measurement paths and workloads. They should not be combined into a single speedup percentage.

### 6.4 Frames and shutdown

The H100 webcam-only trial saved no camera frames or saved-photo outputs. The developer had no screenshot or recording, so a genuine visual H100/B200 comparison cannot be reconstructed from this run. The existing review contains four explicitly labelled B200 fixture examples, rather than H100 comparison images.

The B200 test finished at its fixed deadline. The H100 test was stopped early at the developer's request on 26 November. Shutdown verification recorded zero running tasks after both tests. The old experiment links are expired; another manager session needs a fresh test window and private link.

## 7 Validation status

| Area | What has been established | Remaining work |
| --- | --- | --- |
| V1 manager demo | Normal B200 flow previously demonstrated; men's feedback generally positive | Preserve as quality reference; resolve known garment issues |
| V2 memory behavior | Steady allocation reduction measured on B200 | Validate full peaks and useful performance on other lower-cost hardware |
| V2 B200 quality | Four fixed pairs saved; positive phone T-shirt feedback | Wider catalog, people, movement and matched visual review |
| V2 H100 operation | Actual H100 ran the optimized pipeline and phone camera flow | Manager acceptance and controlled visual comparison |
| Women's jackets | Closure metadata and prompt corrections implemented | Open/closed consistency across different people |
| Printed shirt leakage | Issue reproduced by user observations; prompt work exists | Verify that the original print is removed consistently |
| Uploaded garments | Preparation feature exists in the product | Complete upload-to-preparation-to-webcam regression in V2 |
| Recovery | Control paths implemented | Real camera stop/restart and network recovery checks |
| L4 or other smaller GPU | Plans and allocation attempts exist | Actual fit, peak memory, FPS and quality remain unproven |
| Two simultaneous users | Separate two-worker/FIFO prototype exists | Integrate V2; validate throughput, isolation and queue handoff |
| MPEG-Diffusion acceleration | Isolated experiment prepared | No demonstrated full-model speed or quality result |

## 8 Two user work and next milestones

### 8.1 Existing parallel prototype

The separate prototype targets two independent model workers on one GPU, three-minute turns and a FIFO queue for additional users. It keeps input/output, garments and session state separate and uses reset acknowledgement before a slot is reassigned. Waiting users keep their cameras off.

The prototype's earlier live test window was missed. Two live cameras running successfully together have not been demonstrated. Its worker still uses the original inference path, so the latest offload/cache changes are not yet integrated. Two model copies also require more memory and share GPU execution capacity; single-user success does not establish two-user capacity.

### 8.2 Next milestones

1. Save matched H100 and B200 outputs using the same fixed person/garment inputs, prompts, seed and settings. Review garment details, closure, texture and print preservation.
2. Arrange the manager's single-user H100 session after warmup. Use agreed garments and record a short test with consent, including a plain T-shirt, a jacket and slow hand/body movement.
3. Measure phone display behavior and end-to-end delay alongside generated, received and displayed FPS. Keep network, lighting and camera framing consistent between GPU comparisons.
4. Finish account routing, dependency/quality alignment and optional V2 offload/cache integration in the two-user prototype.
5. Compare one user with two simultaneous users on one chosen GPU. Use different garments, verify no output crosses sessions, stop one camera while the other continues, then add a third waiting browser and observe at least two complete queue rotations.
6. Evaluate a smaller GPU and calculate cost per usable session using achieved quality, capacity, warmup and actual billing. Agree on acceptance targets before promoting a candidate.

Future GPU sessions require a new bounded cost approval and automatic shutdown. No new paid test was started to prepare this versioning document.

## 9 Release and rollback position

**V1 is the frozen normal B200 reference. V2 is the H100 version, with supporting memory-management measurements on B200 and remaining quality and latency questions. V3 is the separate weight-experiment workspace; it has no validated weight changes yet.**

Keep the normal baseline bundle and experiment sources separate. A return to V1 should use the frozen baseline and its intended configuration, rather than selectively undoing unrelated changes in the working tree. Starting that deployment is an operator action with its own approved test window.

Before a future production promotion, record the source commit or artifact hash, model/runtime revision, GPU, image settings, validation results and acceptance decision. Two-user functionality should receive its own release entry once its integration and runtime validation are complete.

## 10 Engineering references

### 10.1 Recorded V2 runtime

| Item | Recorded value |
| --- | --- |
| FluxRT source revision used for the experiments | `32206e8255b085b9075e05d389781bcbc728d513` |
| Transformers dependency selected by the full trial image | `5.23.0` |
| PyTorch reported by both optimized live probes | `2.11.0+cu128` |
| Python reported by both optimized live probes | `3.12.16` |
| Model compilation | Enabled in both optimized live probes |

These are the recorded V2 runtime values, rather than an assertion about every older V1 deployment. The preserved V1 bundle remains the source for its exact build contents.

### 10.2 Source and result files

| Area | Repository reference |
| --- | --- |
| Normal B200 deployment and live launch | `cloud_modal/modal_app.py`, `cloud_modal/launch_live.py` |
| Preserved normal server implementations | `server/live_server.py`, `server/tryon_server.py` |
| Memory optimization and prompt cache | `experiments/lower_gpu/runtime.py`, `offload.py`, `prompt_cache.py` |
| Benchmark and operator tooling | `experiments/lower_gpu/bench_runner.py`, `tools/full_lower_gpu_test.py` |
| Isolated cloud trial | `cloud_modal/lower_gpu_full_trial.py` |
| Repaired private phone entry | `cloud_modal/experiment_phone_portal.py`, `tools/repair_experiment_phone_entry.py` |
| Log and available-frame review | `tools/review_h100_b200.py`, `benchmarks/h100-b200-20261126/comparison.json` |
| Two-user prototype | `server/session_queue.py`, `server/queued_engine.py`, `server/multi_user_server.py`, `cloud_modal/multi_user_trial.py` |
| Current operating history | `CONTEXT.md`, `experiments/lower_gpu/FULL_TEST.md` |
| Sanitized numerical extract for this document | `docs/version-history-evidence.json` |

Benchmark dates are 25-26 November 2026 for the latest B200 comparison and 26 November 2026 for the H100 phone trial. This document was prepared on 27 November 2026.
