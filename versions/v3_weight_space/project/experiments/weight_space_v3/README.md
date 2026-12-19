# V3 weight-space experiments (weight_space_v3)

This package now holds **three** experiments.

* **Experiment 3 - weight-space-programmed SwiGLU width reduction (SELECTED
  30 Nov 2026, not run)** (files: `wsp_config.py`, `wsp_width.py`,
  `wsp_torch.py`, `wsp_session.py`, `wsp_host.py`, `wsp_runner.py`,
  `wsp_report.py`, `wsp_experiment.json`, `wsp_fixtures.json`,
  `test_wsp_width.py`, `_test_vendor/`). The Claude session is the
  programmer: it reads observations from a budgeted GPU session and sends one
  request at a time. See `../../../WSP_EXPERIMENT.md`. Run its tests with
  `..\.venv-v3-flux\Scripts\python.exe -m unittest experiments.weight_space_v3.test_wsp_width`
  from `versions/v3_weight_space/project` (the real-class tests need diffusers).

* **Experiment 1 - low-rank SVD of the fused `to_qkv_mlp_proj`** (files:
  `config.py`, `wsp.py`, `analysis.py`, `runner.py`, `torch_adapter.py`,
  `serialize.py`, `experiment*.json`). Ran on the real weights on
  2026-11-30 and was **rejected**: 20/20 layers, best saving 0.28 %. See
  `../../../reports/STAGE1_20261130.html`. Preserved unchanged; everything
  below describes it.
* **Experiment 2 - measured depth pruning of single-stream blocks** (files:
  `depth*.py`, `safetensors_io.py`, `sensitivity.py`, `image_metrics.py`,
  `depth_experiment*.json`, `depth_fixtures.json`, `test_depth_prune.py`).
  Implemented and CPU-tested on 2026-11-29, **not yet run on a GPU**. Full
  write-up, including why activation-aware low-rank was rejected and the
  costed H100 plan: `../../../DEPTH_EXPERIMENT.md`.

  Free local commands:

      cd versions/v3_weight_space/project
      python -m experiments.weight_space_v3.depth_manage describe
      python -m experiments.weight_space_v3.depth_manage fixtures
      python -m experiments.weight_space_v3.depth_manage arithmetic
      python -m experiments.weight_space_v3.depth_manage syntax
      python -m experiments.weight_space_v3.depth_manage inspect  --models-root <model store>
      python -m experiments.weight_space_v3.depth_manage simulate --models-root <model store> --k 5
      ..\.venv-v3\Scripts\python.exe -B -m unittest experiments.weight_space_v3.test_depth_prune

---

# Experiment 1: low-rank SVD

**Status: rejected on the real weights (30 November 2026). No weight edit was applied to real FLUX; no quality result exists.**

## What was audited (read-only, no imports of V1/V2 runtime)
Pinned FluxRT `transformer_flux2.py`: `Flux2Transformer2DModel` = `num_layers` double-stream
blocks (`to_q/to_k/to_v/to_out[0]` + text `add_*_proj` + SwiGLU FF `linear_in/linear_out`) and
`num_single_layers` single-stream blocks whose attention+MLP input is ONE fused
`nn.Linear` `to_qkv_mlp_proj: query_dim -> 3*inner_dim + mlp_hidden_dim*mult`, output
`to_out: inner_dim + mlp_hidden_dim -> query_dim`. Single-stream fused projections are the
largest individual 2-D weights in the model and therefore the natural first target for a
structural edit.

## WSP sources (TASK_PROMPT) -> what transfers
Rikiya Takehi's "Sparks of Weight Space Programming" blog, arXiv:2611.25476 and
Gen-Verse/WeightCode frame WSP as an executable *program* that reads weights/activations,
proposes a specific edit with a stated reason, constructs the edited network and verifies
the effect, with restore. The primary sources demonstrate this on control tasks and vision
networks as well as language models, including installing capabilities through weight
programs. None of those results establish FLUX compression. What transfers to V3 is the
*method* (inspect -> propose with evidence -> apply reversibly -> verify -> restore); the
implemented hypothesis itself is conventional truncated-SVD low-rank compression chosen as a
bounded first weight-space experiment. Retaining 99% of squared singular-value energy does
NOT imply retaining 99% of image quality, text fidelity or temporal consistency.

## The one bounded edit (wsp_candidate)
Truncated-SVD low-rank factorization of `to_qkv_mlp_proj` in single-stream blocks:
`W(out x in) ~= U(out x r) @ V(r x in)`, r = smallest rank retaining >= 99% spectral energy,
capped at 0.5*min(out,in), applied only if it saves >= 15% params for that layer.
- Reduces **parameter count, stored bytes and matmul FLOPs** for edited layers (real, not dense zeros).
- Reversible: originals saved read-only in the bundle; `restore` rebuilds the exact `nn.Linear`.
- Guards: wrong-checkpoint (identity + per-tensor SHA), already-edited, bundle-tamper.
- **If the real tensors are full-rank, `propose` returns rejections and no edit is made.** That is a valid result.

## Quantization (separate, NOT WSP)
`quant.py` audit: FP8/NVFP4 checkpoints from BFL are Diffusers/ComfyUI formats; FluxRT at the
pinned revision has no FP8/NVFP4 load or kernel path. Permanently expanding packed weights to
BF16 at load saves download size only; keeping packed weights and dequantizing transiently
per-matmul can lower resident memory but needs a kernel path FluxRT does not have here. INT8 via optimum-quanto exists and was previously rejected on text quality.
`quantized_candidate` therefore raises `UnsupportedQuantizationError` for fp8/nvfp4 by design.

## Files
config.py (validated; baseline default; fixed quality locked) - wsp.py (numpy core: energy
rank, factorize, propose, apply, restore, provenance) - torch_adapter.py (LowRankLinear
swap/restore, lazy torch) - serialize.py (.npz + provenance, no pickle, tamper/overwrite
guards) - inventory.py (safetensors-header param/byte inventory, no weights) - quant.py -
report.py (paired report, PROPOSED targets) - manage.py (describe/audit-quant/inventory/
propose/syntax/report; no torch/Modal at import) - test_weight_space.py - STATE.json.

## Review 2026-11-27 addressed
runner.py (edit before compile, mode dispatch, params/bytes, full identity, paired PNGs,
candidate_rejected exit 3) - baseline refuses edits (manage + runner) - content-hash
checkpoint identity incl. biases, bias SHA per edit, BF16->F32 canonical hashing - atomic
apply/restore with prevalidation + rollback - fail-closed paired report (schema, seed,
fixture hashes, device, precision, pair sets, reserved/headroom) - bounded rank analysis
(max_tensors/max_elements/max_seconds, lazy per-tensor loader) - V3-confined output paths -
separate smaller inference bundle vs rollback-originals bundle.

## Local commands (free)
    cd versions/v3_weight_space/project
    python -m experiments.weight_space_v3.manage syntax
    python -m experiments.weight_space_v3.manage describe
    python -m experiments.weight_space_v3.manage audit-quant
    ..\.venv-v3\Scripts\python.exe -m unittest experiments.weight_space_v3.test_weight_space experiments.weight_space_v3.test_weight_space_v3_extra -v
    # (plain python without torch: 22 pass, 4 torch tests skip)

## On a GPU box (after approval) -- inventory first, then propose
    python -m experiments.weight_space_v3.manage inventory --models-root /models
    # export single-stream to_qkv_mlp_proj weights to npz via torch_adapter.named_linear_weights, then:
    python -m experiments.weight_space_v3.manage propose --weights w.npz --out artifacts/derivatives/run-001
    python -m experiments.weight_space_v3.runner --config experiments/weight_space_v3/experiment.json --output experiments/weight_space_v3/artifacts/runs/<id>/baseline   # mode=baseline_v2
    python -m experiments.weight_space_v3.runner --config <cfg with mode=wsp_candidate> --output experiments/weight_space_v3/artifacts/runs/<id>/candidate   # exit 3 = candidate rejected
    python -m experiments.weight_space_v3.manage report --baseline A/bench_report.json --candidate B/bench_report.json

## Rollback
`restore_module(module, originals, provenance)` or discard the derivative dir. Original
checkpoints are never written. Baseline mode never touches weights.

## Proposed acceptance targets (NOT results)
>=20% transformer storage reduction; <=10% generated-FPS regression on the same GPU; >=1 GiB
lower full-workload peak VRAM; no material garment-fidelity regression on paired PNGs
(tee text/stripes, women's closed blazer, printed base-shirt leakage, long sleeves, hands).

## Connected workflow (2026-11-27, complete; synthetic-tested only)
    # Stage 1 (CPU, paid container): real inventory + bounded rank analysis -> derivative/ + rollback_originals/
    python -m experiments.weight_space_v3.operator plan --stage stage1_cpu_analysis --run-id <id>
    python -m experiments.weight_space_v3.operator run  --stage stage1_cpu_analysis --run-id <id> --approved-cost <USD>
    # Stage 2 (one GPU): baseline_v2 then wsp_candidate with the SAME Stage-1 derivative, then paired report
    python -m experiments.weight_space_v3.operator plan --stage stage2_gpu_pair --gpu H100 --run-id <id>
    python -m experiments.weight_space_v3.manage report --baseline <base>/bench_report.json --candidate <cand>/bench_report.json --out experiments/weight_space_v3/artifacts/runs/<id>/paired.json
    # Stage 3 (live): APP_NAME=fynd-tryon-v3-live-<id> TRYON_TOKEN=... V3_DERIVATIVE=<bundle> python -m experiments.weight_space_v3.live_launcher
    # Shutdown (any stage): python -m experiments.weight_space_v3.operator shutdown --run-id <id> --stage <stage>
Files added: analysis.py (header-first, one tensor at a time, killable SVD worker, partial reports, full base-file SHAs),
operator.py (+ cloud_operator_modal.py; v3 app names, allowance gate, independent watchdog, scoped stop+verify),
live_launcher.py (env validation, production LIVE_ARGS only, derivative before compile), v2_reference.json (cpu_offload_cached),
test_v3_workflow.py (synthetic safetensors + inference double: baseline, partial acceptance, max_edits subset, all rejected,
timeout kill, confinement, wrong-base refusal, fail-closed report, watchdog, approval gate, launcher env).
Identity: provenance records selected-edit identity + scanned identity + edit_scope_names + base_file_sha256; apply verifies the selected scope.
Storage: runtime param bytes, factor-file bytes and base-dependency are reported separately; standalone compact checkpoint export is PENDING.

## Launch integration (2026-11-27; offline-verified with a FAKE Modal API, real API not executed)
- `cloud_adapter.py`: V3-owned image recipes (Stage 1 = numpy-only; Stage 2 = V2 recipe copied as data, FluxRT pinned), explicit
  `experiment_candidate.json` in remote commands, results mounted at `/results/v3` and accepted by `paths.confine` via `V3_RESULTS_ROOT`,
  workspace verified against the plan before any resource, app-absence check, allocation watchdog (started-marker), remote-side
  sequential entry with its own deadline, outcome classification (ok/rejected/budget/error/deadline), scoped stop + parsed inventory
  (failed listing != clean).
- `operator.py`: plan/validate/dry-run offline; `run` gated by `--approved-cost >= allowance`; local watchdog joins its cleanup
  callback before returning (WinError 32 fixed); Stage 2 = ordered baseline -> candidate(+derivative) -> report.
- `runner.py`: `production_compile` mirrors FluxRT's compile_models block (transformer+VAE+interp) after the edit; status logs which path ran.
- Tests: `test_v3_launch.py` (fake API).  `cloud_operator_modal.py` removed.

## Real adapter contract pass (2026-11-29; installed modal 1.6.3, no paid call)
Fixes for the reproduced `profile current --env` failure and the other real-SDK gaps:
- CLI calls run as `<sys.executable> -B -m modal ...` (the interpreter running the operator; `python=` override), always `--profile`,
  and `--env <environment>` only for commands that accept it (`ENV_FLAG_COMMANDS`); unregistered subcommands are refused, not guessed.
- Identity: refuses when `MODAL_TOKEN_*`/`MODAL_OAUTH_*` env vars would override the profile; reads the authenticated workspace from
  `modal profile list --json` (real lookup), and checks the environment exists via `modal environment list --json`. SDK objects get
  `environment_name=` explicitly (Volume.from_name, App.run) plus `MODAL_PROFILE`/`MODAL_ENVIRONMENT`.
- Startup detection: run-scoped `runs/<run_id>/_started` written and committed BEFORE step 1; `runs/<run_id>/_finished.json` committed at
  the end. Host polls with `Volume.listdir` (host-supported, committed state); no `Volume.reload()` on the host.
- IDs: `api.created = {app_name, app_id, function_call_id}` recorded after `app.run` enters / `spawn`; `stop_app` stops by app ID
  (ephemeral apps are not resolvable by name after the run context closes); `container list --app-id <id>` scopes the inventory.
  `run_plan` writes `cloud_ids` to `artifacts/operator_state/<run_id>.json`; `operator shutdown --run-id` reuses them.
- Mounts: `fynd-tryon-models` via `with_mount_options(read_only=True)`; results volume writable.
- Images: `parse_pip_spec` turns `--index-url` (and `--extra-index-url/--find-links/--pre`) into `Image.pip_install` kwargs; the URL is
  no longer passed as a package. Remote body is the module-level `v3_stage_entry` (Modal imports it by module+name; app bound at spawn).
- `wait`: builtin `TimeoutError` -> deadline; `FunctionTimeoutError`/other SDK errors fall back to the committed `_finished.json`.
- Tests: `test_v3_real_adapter.py` (19) drives the REAL `RealModalApi`/SDK objects with `subprocess.run` and SDK network points mocked
  (`App.run`, `Function.spawn`, `Volume.listdir/read_file`, `FunctionCall.get/cancel`); it also reproduces the original `--env` rejection
  with the installed CLI. Run: `..\..\.venv-deploy\Scripts\python.exe -B -m unittest experiments.weight_space_v3.test_v3_real_adapter`
  (36 launch+adapter tests pass there; the cpu-torch `.venv-v3` skips the 9 SDK-object tests: 77 run, 68 pass, 9 skipped).
  Free read-only smoke with the real CLI: `verify_workspace` -> `gamingsamarth`/`main`, `ensure_app_absent`, container inventory = 0.
  Still NOT executed for real: `App.run`/`spawn`/image build (paid). Stage 1 remains gated on fresh cost approval.


## Actual Stage1 setup attempt, November 29

The single approved CPU attempt s1-20261129-e2cd1321 initialized an app and built NumPy, then failed before analysis: Modal's implicit entrypoint package mount included a changing runtime log. The exact app is stopped and the workspace container inventory is empty. No real-weight result exists; exact setup billing is unknown.

Fixed locally: include_source=False prevents duplicate implicit uploads; explicit source copies use a portable artifact/cache exclusion callable. App IDs survive image-build context failures for scoped cleanup. Four regression cases cover the filter, actual SDK file enumeration, prevention of implicit mounts, and failed-build ID capture.

Post-fix checks: deployment40/40 pass; CPU81 run,69 pass,12 SDK skips. V1/V2 manifests still match. No automatic retry was authorized. Await permission for one fresh run within the original cumulative $2.85 before-tax allowance, storage/network extra. Evidence: artifacts/runs/s1-20261129-e2cd1321/attempt-summary.json.


## Real-weight Stage1 result, November30 (latest)

Run s1-20261130-3b654858 completed on CPU in287.5s and returned rejected_no_defensible_edit. Scanned all20 matching fused projections;0 accepted,20 rejected. At99% spectral energy, ranks2757-2943 exceeded the1536 cap; best layer parameter saving was0.282%, versus15% required, and some factorizations increased parameter count by6.445%. Weight spectral energy is not image quality.

No edited weights/derivative were produced; Stage2 GPU and Stage3 webcam are gated off for this candidate. This result is specific to these20 fused projections and thresholds, not all compression/WSP methods. Exact app stopped; subsequent workspace containers[] verified. V1/V2 hashes still match. Real-weight CPU execution and the packaging fix are now verified; GPU quality/speed and compact-model loading remain unvalidated. See ../../../reports/STAGE1_20261130.html and the raw report in artifacts/runs/s1-20261130-3b654858/stage1/.
