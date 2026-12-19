# V3 Followup Review Before Paid Testing

Devin added a saved-input runner, mode enforcement, content/bias checks, atomic layer replacement, stricter reports and CPU PyTorch tests. The updated handoff reports 26 passing tests; there are 26 defined test methods. This review inspected source and file hashes without rerunning those tests, installing packages, executing V3 inference or requesting cloud compute.

V1/V2 initial manifest files and their recorded source payloads remain unchanged. The legacy runtime source also matches the original version-catalog hashes. Real FLUX weights and image quality are still unvalidated.

## 1 Align identity scope for partial proposals

In `project/experiments/weight_space_v3/runner.py`, `_apply_wsp` collects all pattern-matching linear weights and sets `ident = checkpoint_identity(weights, biases)`. That identity covers every scanned matching layer, including rejected layers. `torch_adapter.py::apply_to_module` instead recomputes identity using only the accepted edit names.

If some scanned layers pass the rank/savings criteria and others are rejected, the same valid model produces different identities at those two call sites, and application fails with `WrongCheckpointError`. Current adapter tests build layers that all pass, so they do not cover this case.

Define separate full-base checkpoint identity and explicit selected-edit identity, including the exact name scope in provenance. Validate each against the same scope on apply/reload. Add a CPU regression with at least one accepted layer and one rank-rejected matching layer, plus a max-edits subset case. Do not disable identity verification to bypass the error.

## 2 Select the actual V2 offload baseline explicitly

The runner's default `--v2-config` points to `project/experiments/lower_gpu/experiment.json`, whose `text_encoder_offload` is `gpu_resident`, not the tested H100 `cpu_offload_cached` mode. Calling `V2Config.read` does not change that default. The resulting benchmark can measure a resident-encoder baseline while being described as the optimized H100 baseline.

Create a V3-owned, explicit V2-reference config with the intended offload policy and V3-owned prompt-cache path. Use it in both paired modes, validate it before loading, record it and compare it in reports. Keep inherited V2 files unchanged. If resident mode is deliberately evaluated, label it separately rather than silently changing the reference.

## 3 Implement an enforceable analysis deadline and CPU entrypoint

`wsp.py::propose_with_rejections` checks its clock only before each matrix decomposition. An individual `numpy.linalg.svd` can exceed `max_seconds`; checking the clock afterward or before the next tensor cannot interrupt a native numerical call. The exposed lazy-loader option is useful, but the new GPU runner still collects all matching arrays before analysis.

Provide a V3 CPU analysis entrypoint that reads real safetensors metadata, loads one selected tensor at a time, writes partial diagnostics, and runs expensive decomposition in a killable worker with a parent-enforced deadline. Validate resource limits before allocating tensors. The proposed independent cloud watchdog is not yet implemented in a V3 operator. A paid-stage plan is not evidence that a watchdog already exists.

Prepare the paid CPU operator and scoped timeout/shutdown wiring locally before asking to run it. Keep cloud startup behind fresh cost approval. A deterministic CPU test should exercise termination of a deliberately slow worker, not just a fake clock between fast calls.

## 4 Reuse Stage 1 artifacts during the GPU comparison

The proposed CPU stage discovers a candidate, but `_apply_wsp` currently repeats proposal SVD and factorization on the GPU machine's CPU. That would consume paid H100 time doing the same rank analysis again.

Have the CPU stage save verified factors, explicit edit scope, original checkpoint file hashes and an analysis report once. Make the GPU stage load and verify those immutable artifacts, then apply the edit before compile. Keep an explicitly named discovery mode separate if in-GPU-container analysis is ever desired. Add the full checkpoint file identity before writing a real derivative, as already acknowledged in the handoff.

## 5 Include edit application in full workload peak memory

The runner loads the full baseline model, applies the edit and sets up compilation before the first warmup `_reset_peak`. Its recorded startup snapshot predates the edit, and its `per_phase` list has no edit/conversion phase. During atomic apply, original GPU layers are intentionally retained while replacements are staged, so this transition can have a substantial transient memory peak.

Capture allocated/reserved/device samples for original load, derivative load/application, initial prompt, compile/warmup, prompt switches and steady inference. Include every relevant phase in the overall maximum. Distinguish an edit-in-place prototype from future direct loading of a compressed checkpoint: loading the full original first cannot prove a card fits only the compressed model. Do not omit a failed conversion peak from fit conclusions.

## 6 Separate parameter memory from serialized storage

`runner.py` fills `weights.transformer_bytes` with `param_bytes`, which measures in-memory parameter tensor bytes. The report labels its ratio as a storage-reduction target. Current derivative factors are saved from canonical FP32 NumPy arrays, while model parameters can be BF16, and the derivative still depends on an original checkpoint for unedited weights.

Report parameter count, runtime parameter bytes, factor-file bytes and the total required deployable checkpoint bytes separately, including dtype and any base-checkpoint dependency. Keep rollback files separate. Until there is a complete compact checkpoint/export and reload path, label standalone-model storage reduction as pending rather than treating lower in-memory parameter bytes as measured disk savings.

## 7 Retain confined absolute paths after changing directory

`run` confines its output before `_build_v2_inference` changes the working directory to FluxRT. The `CandidateRejected` handler in `main` then writes using the original `Path(a.output)` again. With a relative output path, rejection diagnostics can therefore be written outside the validated V3 directory.

Resolve and validate all paths before changing directory, and pass the same absolute output path through success and error handling. Apply output confinement to `manage report --out` as well; that branch currently writes directly without `confine_to_v3`. Add a CPU path/error-handling regression.

## Next handoff

Complete these targeted local changes, add runner-level CPU integration checks with a lightweight injected inference double, and run the existing isolated CPU PyTorch suite. Include partial-acceptance, no-edit/rejection, baseline offload selection, timeout and complete report-output cases. Keep test doubles clearly separate from real-model validation.

Then present the prepared CPU analysis command/operator, exact limits, cost allowance and shutdown plan for approval. Run no GPU as part of CPU approval. Proceed to a separately approved H100 saved-photo comparison only if Stage 1 yields a defensible, verifiable artifact. Preserve V1, V2 and the initial V3 manifest throughout.
