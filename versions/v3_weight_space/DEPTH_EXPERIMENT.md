# V3 experiment 2: measured depth pruning of single-stream blocks

Status, 29 November 2026: **implemented and locally tested. No GPU run. No
measured quality or speed result. We do not have a smaller validated model.**

> **Review corrections, 30 November 2026** (details in §10). Four issues were
> verified against the source and fixed or corrected: (1) the `report` CLI
> never passed `decision.json`, so the seed-band checks had no evidence and
> could only fail; (2) a candidate below the 15 % storage target still went
> on to build and benchmark; (3) §1's claim that the SVD analysis rules out
> activation-aware low-rank was unsupported and is rewritten; (4) the
> fixtures reuse subject photos across calibration and validation. The cost
> estimate for `us-east` was also wrong (§7). This experiment remains
> separately identifiable and is **not** the experiment selected for the next
> run; see `WSP_EXPERIMENT.md`.

Experiment 1 (truncated-SVD low-rank factorization of the fused
`to_qkv_mlp_proj` projections) is preserved untouched: `config.py`, `wsp.py`,
`analysis.py`, `runner.py`, `torch_adapter.py`, `serialize.py`,
`experiment.json`, `experiment_candidate.json` and
`reports/STAGE1_20261130.*` are unchanged. This is a separate experiment with
its own config class, its own files and its own operator stage.

---

## 1. Activation-aware low-rank: not ruled out, deferred

*(Rewritten 30 November 2026. The earlier version of this section argued that
experiment 1's spectral analysis plus break-even arithmetic rules
activation-aware low-rank out. That conclusion did not follow from the
evidence.)*

What is correct: replacing a dense `W (out x in)` with `U (out x r) @ V (r x in)`
costs `r*(out+in)` parameters, so it saves anything only when
`r < out*in/(out+in)`. For the fused single-stream projection (27648x3072) the
break-even rank is 2765 of 3072, and a 20 % saving on that matrix needs about
r <= 2212 (72 % of full rank). For the 3072x12288 `to_out` it is 2458, and for
the double-block 18432x3072 `ff.linear_in` 2633. The bar is high.

What does **not** follow: experiment 1 measured the rank needed to keep 99 %
of the **weight** energy (2757-2943). An activation-aware method chooses the
rank needed to keep the layer's **output on real inputs**, `||(W - W_r) X||`.
That rank depends on the input distribution X, which experiment 1 never
measured. If this model's inputs to a projection occupy a low-dimensional
subspace, the activation-weighted spectrum can decay far faster than the weight
spectrum and the required rank can fall below break-even; if they do not, it
cannot. Weight energy alone cannot distinguish those cases, and "published
gains are not large enough" is a statement about other models. The correct
conclusion is **unmeasured on our checkpoint**.

Why it is still not the next experiment: it needs an activation-covariance
pass on the GPU first, a factorized module that the pinned `from_pretrained`
cannot load without code changes, and the prize is uncertain. The
experiment-1 code (`wsp.py`, `analysis.py`, `torch_adapter.py`) is kept and can
be reused with an activation-whitening step. The width experiment's
observation pass (`WSP_EXPERIMENT.md`) measures how concentrated the MLP hidden
activations are, which is direct evidence about the input side of the
MLP part of `to_out` and so partly informs this question.

## 2. Options actually considered

| Option | What it changes | Realistic prize here | Main risk | Verdict |
|---|---|---|---|---|
| Activation-aware low-rank | Factorize large Linear weights | Unmeasured; needs rank below ~72 % of full for 20 % on the fused projection | Needs an activation pass and a custom factorized module | **Deferred, not ruled out** (§1, corrected 30 Nov) |
| Structured MLP width pruning | Drop intermediate SwiGLU channels; shrink `to_qkv_mlp_proj` rows and `to_out` columns | Tunable, genuinely dense | `mlp_hidden_dim` is derived from one shared `mlp_ratio` in `config.json`, so per-layer ratios cannot be expressed; loading a non-uniform width needs a custom model class. A **uniform** width (same count, different channels per MLP) loads natively through `mlp_ratio` | **Selected as experiment 3** (30 Nov) — see `WSP_EXPERIMENT.md` |
| **Measured depth pruning of single-stream blocks** | Delete whole residual blocks; write a smaller checkpoint and a smaller `num_single_layers` | 3.166 % of transformer params per block; 15.8 % at k=5, 19.0 % at k=6, 22.2 % at k=7 | Quality, with no recovery training | **Chosen** |
| FP8 / NVFP4 quantization | Weight precision | ~2x storage, potentially faster on H100 | No load or kernel path at the pinned FluxRT revision; the BFL fp8 release is a single ComfyUI-style file, not a diffusers `transformer/` folder | Best *practical* prize, but it is quantization and it is real engineering — see §8 |
| INT8 (optimum-quanto) | Weight precision | ~2x storage | Supported by FluxRT, already tried in this repo and rejected ("no help for text, or slower") | Not re-run |

## 3. The chosen experiment

**Remove the k single-stream transformer blocks that contribute least to our
own try-on output, chosen by measurement, and ship a physically smaller
checkpoint.**

### 3.1 Why it can work where experiment 1 could not

* **There is no break-even penalty.** Deleting a block removes 100 % of its
  bytes and 100 % of its arithmetic. k blocks of 20 remove exactly
  `k x 3.166 %` of transformer parameters and the same fraction of the
  single-stack compute. The prize is linear in k instead of being capped near
  zero by matrix geometry.
* **The selection criterion is the thing we care about.** Experiment 1 ranked
  by weight spectral energy, which is not an image score. This one ranks
  blocks by the measured change in the *generated try-on image* when that
  block is bypassed, on our fixtures, at our resolution, at our two denoising
  steps.
* **The structure genuinely permits it.** From the pinned FluxRT source
  (`src/fluxrt/stream_processor/transformer_flux2.py`, revision
  `32206e82`): `Flux2SingleTransformerBlock.forward` is a pure residual
  branch `h = h + mod_gate * attn(norm(h))`, the stack is iterated with
  `enumerate(self.single_transformer_blocks)`, the KV cache is sized with
  `len(self.single_transformer_blocks)`, modulation and RoPE are computed once
  and shared across blocks, and the only consumer of a block index is
  `spatial_cache` (`block_id`), which our production configuration disables.
  Depth is therefore read from the module list and from `num_single_layers` in
  `config.json`, which is exactly what a compact checkpoint changes.
* **Prior art points at this stack, not at low rank.** Ostris' FLUX block-skip
  observations and Freepik's Flux.1-Lite both rank FLUX blocks by the MSE
  between a block's input and output and report that middle blocks matter far
  less than the first and last; Dense2MoE (arXiv:2510.09094, Fig. 3) shows the
  same per-block MSE profile for FLUX.1-dev single-stream blocks. PPCL
  (arXiv:2511.16156) reports that random layer removal from FLUX.1 degrades
  quality only marginally.

### 3.2 Honest limits of that prior art

All of it is **FLUX.1** (12 B, 19 double + 38 single blocks, many sampling
steps). Ours is **FLUX.2-klein-4B**, an already-distilled model with only
5 double + 20 single blocks, run at 2 steps. Fewer, denser blocks plausibly
means *less* redundancy, not more. Freepik distilled after pruning;
TinyFusion (CVPR 2025) explicitly optimizes for *recoverability after
fine-tuning*; PPCL distils. **We are proposing training-free removal, which
every one of those papers treats as the weaker option.** No paper-level gain
is being promised. The entire value of the design is that it measures the
answer on our checkpoint cheaply and kills itself if the answer is no.

### 3.3 Exactly which weights change

Only tensors matching `single_transformer_blocks.<i>.*` for the selected `i`:

* `single_transformer_blocks.<i>.attn.to_qkv_mlp_proj.weight` — 27648x3072
* `single_transformer_blocks.<i>.attn.to_out.weight` — 3072x12288
* `single_transformer_blocks.<i>.attn.norm_q.weight` — 128
* `single_transformer_blocks.<i>.attn.norm_k.weight` — 128

(`norm` is a `LayerNorm` with `elementwise_affine=False` and every Linear has
`bias=False`, so a single block is exactly these four tensors =
122,683,648 parameters = 234.0 MiB in BF16.)

Nothing else is touched. Surviving blocks are renumbered contiguously, their
bytes are copied verbatim (no dtype conversion, no re-quantization), and
`num_single_layers` in `config.json` is reduced to match. Blocks 0 and 19 are
protected and can never be selected. The hard cap is 40 % of the stack.

### 3.4 Calibration and training

**No training, no distillation, no teacher data, no gradient.** Calibration is
4 saved person+garment pairs, used only to rank blocks and to pick k. The 6
validation pairs are never seen by the selection. Fixture split and coverage:
`project/experiments/weight_space_v3/depth_fixtures.json`.

### 3.5 Effort and evaluation cost

Implementation is done (§5). Evaluation is one bounded H100 session (§7):
estimated **$8.23 compute, $12.02 allowance** at a 90-minute hard deadline in
`us-east`, or **$14.40 / $20.66** in `ap-south`.

### 3.6 What would make us abandon it

Any one of these, with no renegotiation of thresholds afterwards:

1. The `measure` phase selects no candidate — i.e. even the quietest pair of
   blocks moves the image more than the baseline's own seed-to-seed variation.
   The run then exits 3 and the remaining phases are skipped. Cost is capped
   at roughly the first half of the session.
2. The largest k that passes screening gives < 15 % storage reduction
   (k <= 4). A 12.7 % smaller model with any fidelity risk is not worth
   deploying.
3. Generated FPS on the same GPU is worse than baseline. Fewer blocks that run
   slower means the win was imaginary.
4. The paired validation gallery shows a garment-fidelity regression a person
   can see — smeared prints, lost stripes, wrong closure, missing sleeves,
   altered face or background — even if every number passed.

A rejection is a result. It gets written up exactly like experiment 1's was.

## 4. Acceptance criteria, fixed before the run

From `depth_config.AcceptanceConfig`, enforced in `depth_report.py`:

| Criterion | Threshold |
|---|---|
| Transformer serialized-storage reduction | >= 15 % (stretch 20 %) |
| Generated-FPS regression on the same GPU | <= 0 % (must not be slower) |
| Peak allocated VRAM reduction | >= 512 MiB |
| Full-frame delta vs the measured seed-variation band | <= 1.0x |
| Garment-band delta vs that band | <= 1.0x |
| Background delta vs that band | <= 0.75x |
| Worst gradient-structure correlation | >= 0.90 |
| Human paired-gallery review | required; cannot be disabled |

The "seed-variation band" is measured in the same session: how much the
*unchanged* model's output moves when only the sampling seed changes. That is
the variation the deployed product already has, so it is a defensible scale
for "did the edit move the image more than the model moves itself". It is a
screening gate. The report's decision field is
`accept_pending_human_review` — there is no code path that declares the
candidate accepted without a person looking at the images.

Pixel metrics alone are explicitly insufficient, which is why the frame is
split into a central torso band and its complement and why a gradient-structure
correlation is included (it reacts to smeared prints and lost fine stripes that
barely move an RMSE).

## 5. What was implemented

New files under `project/experiments/weight_space_v3/`:

| File | Purpose |
|---|---|
| `safetensors_io.py` | Dependency-free safetensors header reader and streaming writer; copies tensor payloads verbatim so the candidate's weights are bit-identical to the base |
| `depth_config.py` | `DepthPruneConfig`, `AcceptanceConfig`, `DepthExperimentConfig`; validated, quality knobs locked, separate fingerprint from experiment 1 |
| `depth.py` | The weight-space program: per-block inspection, ranking, `propose_removal`, `build_compact_transformer`, `build_compact_model_root`, `verify_compact_transformer`, `rollback_instructions`, provenance and guards |
| `image_metrics.py` | Region-split RMSE, gradient-structure correlation, aggregation |
| `sensitivity.py` | `bypass_blocks` context manager, forward-hook residual statistics, leave-one-out image deltas, seed-variation reference |
| `depth_runner.py` | `measure` / `build` / `bench` / `report` phases with injectable runtime and bench |
| `depth_report.py` | Fail-closed paired report and the acceptance decision |
| `depth_manage.py` | Free local CLI (`describe`, `fixtures`, `inspect`, `simulate`, `arithmetic`, `syntax`) |
| `depth_experiment.json`, `depth_experiment_candidate.json` | Baseline and candidate configs (identical apart from `mode`) |
| `depth_fixtures.json` | Calibration/validation split with coverage labels and the known subject-coverage gap |
| `test_depth_prune.py` | 41 CPU tests |

Also added: `project/bench_fixtures_depth/` (5 person + 10 garment PNGs copied
from the legacy project, which was only read).

Modified (additive only): `cloud_adapter.py` (new `DEPTH_STAGE`,
`depth_remote_commands`, fixtures directory in the GPU image recipe) and
`operator.py` (stage table, app tag `fynd-tryon-v3-depth-<run-id>`, longer
default deadline for this stage).

### Provenance, rollback and double-apply protection

* The base checkpoint is opened read-only and never written. `rollback` is
  "point `models_path` back at the original directory"; the provenance records
  that `base_was_written` is false.
* `v3_depth_provenance.json` next to the candidate weights records the base
  file SHA-256s, the base `config.json` SHA-256, the removed indices, the
  old->new block mapping, the removed tensor names, the parameter and byte
  accounting, the selection evidence and the FluxRT revision.
* Building into a directory that already holds a candidate raises
  `AlreadyPrunedError`; a `config.json` whose `num_single_layers` disagrees
  with the weights, a protected index, an out-of-range index, an empty removal
  set or a removal above the hard cap all raise before anything is written.
* `verify_compact_transformer` re-reads the written file, re-hashes it, checks
  contiguous renumbering, the config key and the parameter accounting, and can
  be pinned to an expected base SHA.

### Loading the compact model without the full model on the GPU

`build` writes a complete model root: a real smaller `transformer/` plus links
to the unchanged `scheduler/`, `text_encoder/`, `tokenizer/`, `vae/` and the
sibling `taef2/` and `RIFE-safetensors/` folders. FluxRT loads the transformer
with `Flux2Transformer2DModel.from_pretrained(f"{models_path}/transformer")`,
which reads `num_single_layers` from `config.json` — so the candidate bench
process constructs the smaller module list directly and never materialises the
original. The candidate bench is a separate process in the remote command list
for exactly this reason; its `load_and_compile_peak` is therefore evidence
rather than an assertion.

### Compatibility checks performed

* Read the pinned `transformer_flux2.py`, `model_inference_subprocess.py` and
  `quantized_flux2.py` at revision `32206e82` (§3.1).
* Confirmed the published `FLUX.2-klein-4B/transformer/config.json`:
  `num_layers 5`, `num_single_layers 20`, `num_attention_heads 24`,
  `attention_head_dim 128`, `mlp_ratio 3.0` — matching the 20 fused
  projections experiment 1 found and the 3,875,544,576 parameters it counted.
* Confirmed `black-forest-labs/FLUX.2-klein-4b-fp8` ships one
  `flux-2-klein-4b-fp8.safetensors`, not a diffusers `transformer/` folder:
  it is not a drop-in for this runtime.
* `torch.compile` is applied only after any edit, inside the bench phase;
  the measurement phase runs uncompiled on purpose and makes no timing claim.

## 6. Local test results

```
versions/v3_weight_space/.venv-v3  (CPU torch 2.5.1, numpy 2.2.6)
  experiments.weight_space_v3.test_depth_prune ............ 41 run, 41 pass
  existing V3 suites (test_weight_space, _extra, _workflow,
                      _launch, _real_adapter) ............. 81 run, 69 pass, 12 SDK skips  (unchanged)

clothes_tryon/.venv-deploy  (modal 1.6.3)
  test_v3_launch + test_v3_real_adapter + test_depth_prune  81 run, 70 pass, 11 skips
```

Covered: config validation and rejection, locked quality knobs, byte-exact
safetensors round trip, overwrite/duplicate/short-header refusal, block
inspection with non-contiguous and heterogeneous stacks refused, protection
and hard caps, ranking on partial evidence refused, seed-reference exclusion,
full build + verify + byte-exactness of a surviving tensor + the base file's
hash unchanged, all build guards, tamper and wrong-base detection, sibling
linking and rollback description, image-metric region separation, `ModuleList`
bypass and restoration including after an exception, forward-hook residual
statistics, the whole measure phase on a miniature torch transformer (selects
the planted quiet blocks, stops the staircase where it should, reports
"no candidate" when nothing is quiet), build refusal on a mismatched or empty
decision, V3 path confinement, bench report completeness, paired-report accept
and reject paths, fail-closed incomparability, the depth remote command list,
the operator plan and app name, refusal to call the cloud without a fresh
approval, and a subprocess check that importing the package pulls in neither
`modal`, `diffusers` nor `fluxrt`.

Also verified: `tools/freeze_project_versions.py verify` reports V1 and V2
still match their manifests exactly (0 changed, 0 missing); V3 shows only the
expected new development files.

### What is NOT tested

Everything about the real model. The synthetic checkpoint has the right
*layout*, not the right weights. Nothing here shows that removing real blocks
from FLUX.2-klein-4B preserves garment fidelity, that the compact checkpoint
loads in real diffusers/FluxRT, that `torch.compile` is happy with a shorter
stack, how long streaming a ~6 GiB candidate onto a Modal volume takes, or what
the speed and memory numbers are. There is no webcam/temporal evidence of any
kind.

## 7. Proposed bounded H100 run (NOT started, needs explicit approval)

One GPU, one app, one session:

```
python -m experiments.weight_space_v3.operator plan --stage stage3_depth_h100 \
    --run-id <id> --gpu H100 --region us-east
python -m experiments.weight_space_v3.operator dry-run --stage stage3_depth_h100 \
    --run-id <id> --gpu H100 --region us-east
python -m experiments.weight_space_v3.operator run --stage stage3_depth_h100 \
    --run-id <id> --gpu H100 --region us-east --approved-cost <USD>
python -m experiments.weight_space_v3.operator shutdown --stage stage3_depth_h100 --run-id <id>
```

| Item | Value |
|---|---|
| Workspace / environment | `gamingsamarth` / `main` |
| App name | `fynd-tryon-v3-depth-<run-id>` (refuses any other version's namespace) |
| GPU | 1x H100, plus 4 vCPU / 32 GiB |
| Region | `us-east` recommended (`ap-south` costs 1.75x and buys nothing for a saved-photo benchmark) |
| Allocation timeout | 900 s |
| Absolute deadline | 5400 s, enforced remotely *and* by an independent local watchdog |
| Estimated compute | **$8.23** us-east (**$14.40** ap-south) |
| Approval gate | run refuses unless `--approved-cost >= $12.02` us-east (`$20.66` ap-south) |
| Extras not in the estimate | image build minutes, results-volume storage, network egress |
| Automatic retry | none. A failure stops and reports. |
| Shutdown | scoped `app stop <recorded app_id>` + `container list --app-id` must return zero rows; a failed listing counts as *not* verified |

Phases inside that session: `measure` -> `build` -> baseline `bench` ->
candidate `bench` -> `report`. If `measure` selects no candidate it exits 3 and
the later phases do not run.

Measured and reported: serialized checkpoint bytes and parameter count for
both models, load+compile wall time, per-phase peak allocated/reserved VRAM
(load, first prompt, warmup, prompt switch, steady state), generated frame
p50/p95 and generated FPS (separately from the interpolation factor and from
anything delivered to a browser), prompt-switch latency, and the paired PNGs
for all 6 held-out validation pairs with per-pair region-split metrics.

**Webcam validation is a later, separately approved step** and only happens if
the saved-photo gallery passes human review.

### Known gap in the fixtures

Every person photo available in this repository is male. Women's *garments*
are covered in both splits (flamingo print tee, black biker jacket, grey
double-breasted coat); a female *subject* is not available and that case will
be untested. If a usable front-view photo of a female subject can be supplied,
add it to `project/bench_fixtures_depth/people/` and to the validation split
before the run.

## 8. Quantization, reported separately and honestly

If the question is purely "what is the biggest practical reduction in model
memory", the honest answer is **FP8 weights, not weight-space editing**: it is
a clean ~2x on storage and resident transformer weights and H100 has native
FP8 tensor cores, whereas the depth experiment is chasing 15-20 % with a real
risk of a fidelity regression.

It is not on offer as a drop-in. At the pinned FluxRT revision there is no FP8
load path and no FP8 compute path; the only reduced-precision path is
optimum-quanto INT8 via a separate `FLUX.2-klein-4B-int8` folder, which this
repository already tried and rejected ("no help for text, or slower"). The BFL
FP8 release is a single ComfyUI-style `.safetensors`, not a diffusers
`transformer/` folder. Making FP8 work would mean writing and validating a new
load + linear path in FluxRT (or moving off the pinned revision), which is a
larger and riskier change than this experiment — and it is quantization, not
weight-space programming. Recommended as the follow-up if depth pruning is
rejected, and it should be scoped as its own piece of work.

## 10. Review corrections (30 November 2026)

| # | Issue (verified in source) | Fix |
|---|---|---|
| 1 | `depth_runner report` called `paired_depth_report(base, cand, cfg)` without `decision`, so every seed-band check had `pass: None` and the candidate could only be rejected | `report` now requires `--decision`; `paired_depth_report` refuses without one, refuses a decision whose `selected_blocks` differ from the candidate's removed blocks, and refuses when no seed band exists. The remote command passes `--decision`. |
| 1b | The seed band came from *calibration* pairs while the gallery compares *validation* pairs | The baseline bench now measures the seed band on the validation pairs themselves (and saves the re-seeded PNGs for the reviewer); the calibration band is only a flagged fallback (`seed_reference_source`). |
| 2 | A screened candidate below the 15 % target (k <= 4) still went on to build + two compiled benches | `measure` projects the saving from the checkpoint headers and ends with `below_storage_target` (or `storage_not_verifiable`) and exit 3 before build; `build` re-checks the target independently from the base headers. |
| 3 | §1's claim that low-rank is ruled out | Rewritten: unmeasured, deferred (§1). |
| 4 | Calibration and validation share subject photos (img1/img2/img3/person1 in both; person3 is the same person as person1) | Documented in `depth_fixtures.json` (`_split_limits`) and in the report caveats: validation measures **unseen garment combinations on seen subjects**, not unseen people. The fixture split itself is kept for this experiment's provenance; experiment 3 uses a person-level split. |
| 5 | `operator.py` priced `us-east` at 1.0x | Modal prices every narrow region at 1.75x (`us-east` included); the published CPU/memory rates were also over-stated. Corrected rates: a 90-minute depth session costs about **$11.53 in either region**, not $8.23 in us-east. |

Tests: 46/46 depth tests pass (41 original, adjusted for the storage
projection, plus 5 new covering the issues above).

## 9. Bottom line

We do **not** have a smaller validated model. We have a reasoned, measured,
reversible experiment that can produce one or can rule the approach out, with
pre-registered thresholds, a bounded cost and a defined way to fail.
