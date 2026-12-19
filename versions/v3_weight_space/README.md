# V3 Weight Space Experiments

All new weight-space programming and model compression work belongs in this folder. `project/` is an independent editable copy of V2's H100 baseline, with its own initial manifest. It does not import code from the V1/V2 directories or contain links to their files.

**Latest status (30 November 2026): experiment 3 selected, implemented and
CPU-tested; nothing run on a GPU.** Experiment 3 is a weight-space-programmed
SwiGLU width reduction in which this Claude session acts as the programmer
through an interactive, budgeted GPU session. Read `WSP_EXPERIMENT.md` for the
hypothesis, the protocol, the pre-registered thresholds and the costed H100
proposal (not approved). There is no smaller validated model.
Experiment 2 received review fixes (`DEPTH_EXPERIMENT.md` §10) and remains a
separate, unrun experiment.

**Earlier status (29 November 2026): experiment 2 implemented, not yet run.**
Experiment 2 is measured depth pruning of single-stream transformer blocks.
Code, fixtures and 41 CPU tests are in place; no GPU run, no weight edit
applied to the real model, no quality or speed result. Read
`DEPTH_EXPERIMENT.md` for the reasoning, the rejected alternatives, the
pre-registered acceptance criteria and the costed H100 proposal.

**Experiment 1 (30 November 2026): Stage1 real-weight CPU analysis completed.** All20 selected fused projections were rejected by the low-rank criteria; no useful compressed candidate or weight edits were produced. Its GPU comparison remains gated off. Read reports/STAGE1_20261130.html. Experiment 1's files and reports are preserved unchanged. The following preparation notes describe the initial folder setup.

Create the new experiment package at `project/experiments/weight_space_v3/` when implementing V3. Keep the inherited `project/experiments/lower_gpu/` as the local V2 comparison baseline. Put V3-specific launchers/deployment adapters inside this version's project and keep artifacts, derivative weights, caches and private runtime state in separate V3 locations.

Read `TASK_PROMPT.md` for the detailed engineering and staged validation brief. Start with local engineering and CPU checks. Paid GPU testing requires a fresh estimate and explicit approval; earlier completed-run approvals do not carry over.

WSP means a reasoned program that inspects or changes actual model weights. Ordinary quantization must be reported as a separate technique. Neither method is a success until measured size, memory, speed and try-on quality support the claim.
