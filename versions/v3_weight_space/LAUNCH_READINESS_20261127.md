# V3 Launch Readiness Check

The experiment core now has a connected synthetic workflow. Focus the next engineering pass on the real operator and cloud adapter, rather than another round of small numerical refinements. Source inspection still finds execution blockers on the exact paid launch path.

## Independent local test result

Ran the existing three V3 unittest modules in `.venv-v3`, without installing anything or invoking cloud/GPU services. The initial sandbox run hit Windows multiprocessing-pipe restrictions. Repeating with local process access and a temporary directory outside V3 completed 41 tests in approximately 15 seconds: **40 passed, 1 error**. The error was Windows `WinError 32` during temporary cleanup of `test_watchdog_kills_and_runs_shutdown`'s `log.txt`, followed by a cleanup exception. This does not establish a FLUX/model-quality failure. It means the all-green handoff was not reproduced in this environment.

Command, from the V3 `project/` directory:

```powershell
$env:TEMP = 'D:\Downloads\ring_virtual_tryon\.local_runs\v3-review-cpu-temp'
$env:TMP = $env:TEMP
..\.venv-v3\Scripts\python.exe -m unittest experiments.weight_space_v3.test_weight_space experiments.weight_space_v3.test_weight_space_v3_extra experiments.weight_space_v3.test_v3_workflow
```

V1/V2 source payload hashes and manifest anchors still match their initial catalog. Legacy runtime files remain unchanged. No real checkpoint was analyzed, no cloud resources were created and no paid run was approved or started. Review work changed documentation and local synthetic-test output only.

## Complete the actual operator path as one task

### Image recipe and import execution

`cloud_operator_modal.py` imports `build_image` from the inherited `cloud_modal.lower_gpu_trial`, but that saved module defines a module-level `image`, not a `build_image` function. The paid entrypoint cannot use the advertised import. Directly importing the historical module is also coupled to its old app/results/control definitions.

Provide a V3-owned image factory or an explicit side-effect-free recipe adapter. Prefer a minimal CPU image for Stage 1; rank analysis does not need the full CUDA/FluxRT runtime. Make module invocation and package paths work from the exact documented PowerShell command and inside the remote image. Validate this wiring offline using a fake Modal adapter or dependency-injected image API, without looking up or creating cloud resources.

### Exact Stage 1 configuration and persisted output

`operator.plan` generates a Stage 1 analysis command without `--config`. `analysis.main` therefore reads `experiment.json`, which deliberately defaults to `baseline_v2`; analysis refuses that mode. Ship and select an explicit candidate-analysis configuration without changing baseline-safe defaults.

The cloud adapter rewrites the output to `/results/runs/...`, while `analysis.confine` and `runner.confine` permit only paths under their module-derived project root, `/app`. The generated command would be rejected. Mount the V3 results volume at a permitted V3 path, or implement explicit validated result roots consistently. Prove that the exact remote command passes configuration/path validation and preserves its reports/artifacts. Do not bypass path checks globally or allow writes to another version.

### Account and bounded shutdown

`workspace` is currently plan metadata, but the cloud child is not explicitly given that Modal profile and does not verify the authenticated workspace. Shutdown targets the named profile separately. This can start and stop in different accounts if a different local profile or credential override is active.

Explicitly bind profile/environment for start/status/stop, verify the actual workspace, and scope cloud cleanup to the created app/call IDs. Implement the quoted allocation limit and a durable remote deadline; the current `allocation_timeout_s` is only a plan field, and `threading.Timer` runs in the local process. A server-side function timeout is useful but does not establish an independent allocation/build watchdog. Ensure the watchdog callback/process cleanup completes before returning a success/cleanup result. Verify shutdown command return codes and parsed scoped inventories rather than accepting an empty failed listing as no leftovers.

### Actual Stage 2 dispatch and compilation

The Stage 2 plan currently emits one runner invocation with a derivative argument, but no explicit candidate configuration and no sequential baseline/candidate/report sequence. The default remains baseline mode, so this command is not the claimed paired experiment.

Implement explicit ordered baseline, candidate and report stages using the verified Stage 1 artifacts. The runner's real inherited benchmark module has no `compile_transformer` helper. Its conditional compile expression therefore does nothing when no injected `compile_fn` is supplied, yet it logs `compiled` after constructing the model with `compile_models=False`. Wire and verify the real production compile path instead of reporting a compile that was skipped. Test doubles with an injected no-op compile function do not cover this default production path.

This Stage 2 work need not block writing the minimal CPU analysis adapter, but it must be complete before claiming that the GPU pair is ready. The live launcher similarly remains source-only until its real deployment/authentication/compile path is exercised; it is not a published phone link.

## Required next evidence

Produce an offline launch-integration smoke check covering the **actual default command and cloud adapter**, not just `plan()` and small tensor modules. It should resolve every imported recipe/helper, select the explicit analysis mode, validate remote result mounts, verify profile propagation, simulate accepted/rejected/budget/error outcomes, exercise scoped shutdown, and show that the Stage 2 dispatcher runs two distinct modes and comparison once. Keep fake-service checks clearly labeled.

Provide exact PowerShell commands using an existing interpreter or a reproducibly prepared V3 operator environment. Replace placeholders such as `.venv-deploy-equivalent` and `..\...\python`. Then quote a fresh bounded CPU-only Stage 1 plan for approval. GPU execution remains a separate later approval. Cosmetic changes, alternate decompositions, complete compact checkpoint export and UI polishing can stay in the backlog while this launch path is finished.
