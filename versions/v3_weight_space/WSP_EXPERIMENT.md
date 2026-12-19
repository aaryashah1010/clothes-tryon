# V3 experiment 3: weight-space-programmed SwiGLU width reduction

Status, 30 November 2026: **implemented and tested on CPU against the real pinned
FluxRT model class at toy size. No GPU run, no real-weight observation, no
compressed FLUX checkpoint, no quality or speed result.** Nothing here shows that
FLUX.2-klein-4B can be made smaller without a visible regression.

Objective (from the brief): **minimise transformer checkpoint size / parameter
count, subject to no observed try-on quality regression on independent
validation inputs.** Same task and capabilities; no repairs; memory and speed
reported separately.

---

## 1. What the WSP sources actually show, and what transfers

| Source | What was done | Relevance to us |
|---|---|---|
| Takehi et al., MIT CSAIL blog, 2 Nov 2026 | An LLM reads raw weights and edits them with no gradients. Largest edit: Qwen3.5-0.8B thinking loops, 0.016 % of weights changed (a direction subtracted in two MLP layers). Image models only appear as *reading* three 12x12 DDPMs. | The method: read, hypothesise, edit, test under a budget. **No compression, no large image model, no deletion of weights.** |
| `RikiyaT/lm_understand-logs` | The exp-8 harness: a persistent CPU Python kernel with `load / load_original / save_edit / drop_edit`, **no model execution in the kernel**, a separate forward-pass tool with a fixed budget (10/25/50 passes), dev vs holdout splits, a required `# Hypothesis:` line per block, notes and manual backups, and a handoff after 40 turns. In the 10-pass run most interventions (MLP-column and attention-head ablations) were measured and reverted; the kept edit gave +7.0 pp on holdout A but only +0.4 pp on holdout B. | The loop structure transfers directly and is copied here. The logs also show that development gains can fail to transfer, so an untouched final split is essential. |
| Hu et al., arXiv 2611.09382 | The same framework on 7 benchmarks with Qwen3.5-0.8B/9B, 50 forward requests, edits computed in float32 and stored in bfloat16, and the agent allowed to keep the original weights. **6 of 16 trajectories kept the original weights**; the 9B Math edit gained 29.7 pp on dev and lost 0.35 pp on held-out. | "Keep the original" is a legitimate outcome (here: `reject`). Dev-only selection plus held-out testing is the protocol. Still **no size reduction**: every edit kept the parameter count. |

**What does not transfer.** Every published WSP result changes behaviour at
constant size, with edits touching at most a few per cent of weights. Our
objective deletes **at least 15 % of the transformer's parameters while keeping
behaviour fixed**, on a 4B image model. That is a different regime. The sources
give us a disciplined procedure, not evidence that this goal is achievable.

## 2. Evidence audit and choice of hypothesis

Evidence we have on the **real** checkpoint: the Stage-1 weight spectra (20
fused single-stream projections; 99 %-energy ranks 2757-2943 of 3072, blocks
0-5 slightly lower than 6-19) and the parameter inventory (3,875,544,576 BF16).
We have **no activation data of any kind**. From the pinned source: all 30
SwiGLU MLPs (20 single-stream, 5 double-stream x image/text) take their width
from one `mlp_ratio`, all projections are bias-free, and reference tokens are
recomputed every frame (no KV-cache reuse in our pipeline path).

| Candidate | Physically smaller? | Loads in the pinned runtime unchanged? | Granularity | Can it be checked cheaply before images? | Verdict |
|---|---|---|---|---|---|
| Single-block depth pruning (experiment 2) | Yes | Yes (`num_single_layers`) | 3.17 % per block; 15 % needs 5 of 20 blocks | No: a block is all-or-nothing | Kept as a separate experiment (fixed, `DEPTH_EXPERIMENT.md` §10); not selected |
| **Uniform SwiGLU channel removal** | Yes (rows/columns deleted) | **Yes**, via `mlp_ratio = hidden/3072` | 1.37 % per 192-channel step | **Yes**: exact per-MLP removal error on real forwards (`layer_error`) | **Selected** |
| Activation-aware low-rank | Only below rank ~72 % of full for 20 % | No (needs a factorized module) | Fine | Needs an activation-covariance pass | Deferred; not ruled out (corrected DEPTH_EXPERIMENT §1) |
| FP8 / NVFP4 / INT8 | Precision only | No FP8/NVFP4 path at the pin; INT8 tried before and rejected | — | — | Quantization, reported separately; out of scope |

### Selected hypothesis (H3)

> On our try-on inputs, the output energy of each FLUX.2-klein-4B SwiGLU MLP is
> concentrated in a subset of its 9,216 channels, so that removing the same
> number of lowest-contribution channels from all 30 MLPs gives a model that
> **saves at least 15 % of transformer parameters** (hidden width 7,104 or
> smaller: 2,112 channels, 22.9 % of each MLP) while every development image
> stays inside the pre-registered fraction of the unchanged model's own
> seed-to-seed variation.

Why it is defensible: the edit is structural and exact (deleting channel j
removes exactly its term `w_j * h_j` from that MLP's output and 9,216
parameters), loads with the unmodified pinned loader, can be scaled in fine
steps, and the cheapest test (exact layer-local error on real forwards) can
reject it **before** any image or build. Prior expectations are mixed. SwiGLU
activations in large transformers are commonly heavy-tailed, but this is a
distilled 2-step model, and removing 22.9 % of every MLP without recovery
training is aggressive. **I do not expect success at 15 % with any confidence.**
The design makes a negative answer cheap and unambiguous.

What would falsify it, before any build:
1. The observations show flat contribution distributions: the lowest ~23 % of
   channels carry a large share of output energy in most MLPs.
2. `layer_error` at width 7,104 is large across many MLPs under every scoring
   rule I try.
3. No evaluated spec at or below width 7,104 passes the development screen.
4. A spec passes the screen only above the target width, which is an
   informative result ("X % is removable invisibly"), but the declared-target
   rule then stops before build.

## 3. My role as the weight-space programmer

I am the reasoning agent: the counterpart of Astra in the sources. I never
run the model. The GPU worker holds it and executes one request at a time.

| Pause point | What I receive | What I do | Tools |
|---|---|---|---|
| **P0** (now, before any run) | The pinned source, the Stage-1 spectra, the inventory | Pre-register the hypothesis, thresholds, budgets and fixture split (this file, `wsp_experiment.json`, `wsp_fixtures.json`) | none |
| **P1** (after the observation battery, about 10 min into the session) | Per-MLP channel statistics (`E[h^2]`, `E|h|`, `max|h|`, down-projection column norms, contribution = `E[h_j^2]*||w_j||^2`), contribution-share curves, near-silent channel counts, the width/size table, development baselines and re-seeded images, determinism check | Read the evidence and look at the images. Decide whether H3 is even plausible; if not, send `reject` | `wsp_host fetch --images`, `propose` (draft only) |
| **P2** (probe loop) | Exact per-MLP removal errors for each probe (up to 24) | Compare scoring rules (energy contribution vs mean magnitude; protecting rare large-activation channels), find which MLPs resist, choose the channel sets **per MLP** at a given width. Each request states its hypothesis and expectation | `request` with `layer_error` |
| **P3** (image loop) | Development images and metrics for each evaluated spec (up to 10), each with a verified restore | Look at the edited images against the baselines and the re-seeded references (prints, text, closure, sleeves, face, background); retain, revise (different channels or width), or reject | `request` with `evaluate` |
| **P4** (decision) | Whether my spec passed the pre-registered development screen | `freeze` the smallest screened spec at or below the declared target, or `reject`. I cannot freeze an unscreened spec, cannot change any threshold, and never see the final split | `request` with `freeze` / `reject` |

The ranking helper (`propose`) is an instrument: it drafts a spec from a statistic
I choose. The worker refuses any spec request without a stated hypothesis, and
every request and outcome goes to `journal.jsonl`. Each pause is capped at
20 minutes (the GPU idles while I reason) and the whole loop at 50 minutes.
After the freeze, the final split is benchmarked without me: build, two compiled
benches in fresh processes, paired report. **The final human review belongs
to you or the manager, not to me.**

## 4. What was implemented (all inside `versions/v3_weight_space/`)

New in `project/experiments/weight_space_v3/`:

| File | Purpose |
|---|---|
| `wsp_config.py`, `wsp_experiment.json` | Pre-registered limits, budgets, development screen and final acceptance; a protocol fingerprint ties session, frozen spec, benches and report together |
| `wsp_fixtures.json` + `project/bench_fixtures_wsp/` | Development (7 pairs, persons A, C, D) and final (8 pairs, persons B and E unseen; D on an unseen photo, reported as such) split **by person and by garment** |
| `wsp_width.py` | Header-level MLP layout of the real checkpoint, edit-spec format and validation, exact `mlp_ratio` arithmetic, **bit-exact** BF16 row/column slicing into a physically narrower `transformer/`, provenance, verification, rollback |
| `wsp_torch.py` | Live tools: find the 30 MLPs, reversible structural edit (smaller `nn.Linear` modules, `mlp_hidden_dim` updated) with exact restore, channel statistics, exact layer-local removal error |
| `wsp_session.py` | The GPU worker: observation battery, request loop, budgets, pause and session deadlines, restore verification after every image evaluation, freeze only of screened specs at or above the target, journal |
| `wsp_host.py` | My side: `status`, `fetch`, `propose` (draft), `request` (validated locally, write-once, strictly sequential) |
| `wsp_runner.py`, `wsp_report.py` | `session -> build -> bench (final, baseline/candidate in fresh processes) -> report`, plus `review` to apply a filled human review |
| `test_wsp_width.py`, `_test_vendor/` | 29 tests; the vendored, hash-checked pinned `transformer_flux2.py` is used only by tests |

Changed (additive): `safetensors_io.py` (raw-bit reader and in-memory tensors
for slicing), `cloud_adapter.py` (stage `stage4_wsp_width_h100`, WSP fixtures
in the image, **diffusers 0.43.0 / transformers 5.23.0 pinned**, exit 5 =
`session_timeout`), `operator.py` (stage, **corrected Modal rates and region
multipliers**, a deadline guard for the session plus build/bench reserve).
Experiment-2 fixes: see `DEPTH_EXPERIMENT.md` §10. Experiments 1 and 2 remain
separately identifiable with their own configs and fingerprints.

Compatibility established **by reading the pinned source and by running the
real class on CPU**: the narrow checkpoint loads with the exact runtime call
`Flux2Transformer2DModel.from_pretrained(path, local_files_only=True, device=...).to(dtype)`,
its BF16 weights equal the in-memory edit bit for bit, and its output equals
the in-memory edit. The structural edit equals zeroing the dropped channels'
gate rows (the reference maths). `torch.compile` on the narrower model is
**not** tested (the CPU toy is uncompiled). Neither are spatial-cache paths;
the spatial cache is disabled in production.

## 5. Local test results (30 November 2026)

```
all 7 V3 suites (156 tests)
  .venv-v3       py3.10, torch 2.5 CPU            156 run, OK, 20 skipped (12 modal-SDK, 8 need diffusers)
  .venv-v3-flux  py3.13, torch 2.15 CPU, diffusers 0.43.0 (new, isolated)  156 run, OK, 12 skipped (modal-SDK)
  .venv-deploy   py3.13, modal 1.6.3              156 run, OK, 30 skipped (no torch)
test_wsp_width: 29/29 in .venv-v3-flux.  test_depth_prune: 46/46.
tools/freeze_project_versions.py verify: V1 222 files and V2 239 files unchanged, manifests match.
operator dry-run (stage4_wsp_width_h100): 0 missing image paths, cloud_called=false.
```

These tests prove the mechanics on the real class and layout: arithmetic,
slicing, loading, restore, error probes, the session protocol, budgets,
timeouts, freeze rules and fail-closed reporting. **They prove nothing about
the real weights, garment fidelity, memory or speed.** The toy model's "dead"
channels are planted.

### Remaining blockers and unverified pieces (cloud-only)

1. The session's request channel (container-side `Volume.reload()` from a
   subprocess; host-side `batch_upload`) is unit-tested with a local
   directory only. The session reloads at startup and fails fast before the
   model loads if the hooks do not work.
2. The full observation battery on the real model (about 22 uncompiled
   generations plus a hooked pass), and its time on H100, are estimated, not
   measured.
3. `torch.compile` of the narrower model and the candidate's real load
   peak. Production loads the transformer in **float32 on the GPU before
   casting to BF16**, so load-phase peaks are float32-sized for both runs.
4. Writing a ~6 GiB candidate to the results volume (time and storage).
5. The interactive loop needs me present for up to about 50 minutes of the
   session. If this conversation is interrupted, the pause timeout ends the
   session with exit 5 and the operator stops and verifies the app.

## 6. Acceptance (pre-registered in `wsp_experiment.json`)

Development screen (required before `freeze`; ratios per pair to the
unchanged model's seed-to-seed variation on the same pair): mean full-frame
<= 0.5x, worst garment band <= 1.0x, worst background <= 0.75x, worst
gradient-structure correlation >= 0.90.

Final split (held out, never seen during selection):

| Check | Threshold |
|---|---|
| Transformer serialized-storage reduction | >= 15 % (stretch 20 %); a frozen spec below this is refused before build |
| Generated FPS on the same H100 | not slower (regression <= 0 %) |
| Peak allocated VRAM | >= 512 MiB lower |
| Mean full-frame delta / seed band | <= 0.5x |
| Worst-pair full / garment band / background | <= 1.0x / 1.0x / 0.75x |
| Worst gradient-structure correlation | >= 0.90 |
| Human review | Every final pair x {print/text, garment identity, closure, sleeves, face, pose, background}: no "worse" or "unsure" |

Storage is reported **two ways**. At width 7,104, the edit removes 22.9 % of
every MLP's parameters, which is 15.07 % of transformer parameters (583.9 M
parameters, about 1.09 GiB BF16). The whole on-disk pipeline (transformer 7.22 GiB + text encoder
7.49 GiB + VAE, tiny VAE and RIFE) shrinks by only about 7 %. The text encoder
already lives on the CPU in V2, so GPU-resident weight memory falls by about
1.08 GiB plus smaller MLP activations. All of this is to be measured.

## 7. Proposed bounded H100 evaluation (NOT started; needs your explicit approval)

| Item | Value |
|---|---|
| Account / environment | `gamingsamarth` / `main`, profile-verified before start |
| App | `fynd-tryon-v3-wsp-<run-id>` (refuses other versions' names) |
| Hardware | 1x H100, 4 physical cores, 32 GiB RAM |
| Region | `ap-south` (Mumbai). **Same price as us-east** (both narrow regions at 1.75x), and the subject photos stay in the region used before |
| Allocation timeout | 900 s |
| Interactive session cap | 3,000 s, with each pause capped at 1,200 s; budgets of 24 probes and 10 image evaluations |
| Absolute deadline | 6,000 s (100 min) from submission, enforced remotely and by an independent local watchdog |
| Estimated compute | **$12.81 if the full 100 minutes are used** (H100 $6.91/h + CPU/RAM $0.78/h at 1.75x). An early `reject` after observations costs roughly $3-5 |
| Approval gate | the operator refuses unless `--approved-cost >= $18.44` (allowance = estimate x 1.4 + $0.50 for image build and setup) |
| Not included | image build minutes, results-volume storage of a ~6 GiB candidate (delete after review), network, tax |
| Retry | none. Any failure stops, cleans up and reports |
| Shutdown | scoped `modal app stop <recorded app id>`; then `modal container list --app-id` must return zero rows; a failed listing counts as **not verified** |

Sequence: `operator run` (background) → observations → my probe and image
loop → `freeze` or `reject` → (only after freeze) build → baseline bench →
candidate bench (fresh process, narrow checkpoint only) → paired report →
shutdown verification → I fetch the gallery → **you review the paired final
images** and fill `human_review_template.json` → `wsp_runner review` →
final decision.

One decision is yours **before** approval, because thresholds cannot change
afterwards: keep the declared storage target at **15 %** (consistent with
experiment 2's registration; likely to stop early if only a smaller invisible
saving exists), or lower it, for example to 10 %. That would let a smaller but
real saving reach the build and final validation.

## 8. Explicitly unproven

- That any channel set of this model can be removed without a visible change,
  at 15 % or at any size.
- That a passing spec would generalise beyond 3 people (2 unseen), 8 final
  pairs and saved photos. Female subjects, webcam motion and temporal
  stability are untested.
- Real memory saving, speed change, compile behaviour and load time.
- That the seed-variation band is the right tolerance. It measures how much
  the unchanged model varies with a different seed, which already permits
  some difference in detail. It is a screening scale, and the human review
  decides.
- That the session's volume request channel works in the cloud.
- Anything about the alternatives: activation-aware low-rank is unmeasured,
  and depth pruning (experiment 2) is unrun.

## 8. Short first check requested on 3 December 2026

The user rejected the 100-minute first run and asked for a shorter check.
A separate `stage4_wsp_preview_h100` is prepared, not approved or run:

- Explicit workspace `rahuldeora`; this account authenticated, has zero active containers, and has no `fynd-tryon-models` volume yet.
- H100 / ap-south, 4 CPU cores / 32 GiB, 1200-second deadline including startup, 300-second allocation bound, 600-second interactive session budget.
- Runs only `wsp_runner session`. It cannot chain into checkpoint build, compiled final-split benchmarks or final report. Photo previews are development-only evidence.
- Numerical thresholds and original protocol fingerprint stay unchanged; this only reduces the available experiment time. A frozen preview specification is not a validated compressed checkpoint.
- An independent local watchdog uses the same 1200-second limit for this short stage; the remote function also has its bounded timeout. No automatic extension/retry or second GPU.
- Rates refreshed from Modal pricing on 3 December: H100 $0.001192/s; CPU $0.0000131/core/s; RAM $0.00000222/GiB/s; narrow-region multiplier 1.75. Nominal full 20-minute requested-resource compute $2.76; operator allowance $4.37. Allow $8 total before tax including up to $3 CPU model/setup work; storage/network extra. The earlier $12.81/$18.44 full-run quote is superseded by current pricing, and the full run is not approved.
- One-time model download must finish before GPU inference. No OpenAI key or AI-image requests are involved. The manager credentials remain in the separate private handoff guide.

Use `operator ... --stage stage4_wsp_preview_h100 --workspace rahuldeora --gpu H100` with the isolated manager profile, and only after fresh quoted-cost approval.
