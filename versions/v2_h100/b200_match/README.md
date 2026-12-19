# V2 b200_match: H100 with B200 quality, as close to B200 smoothness as possible

Task: `../../PROMPT_H100_MATCH_B200.md`. Full hand-back: [`REPORT.md`](REPORT.md).
Step 1 audit: [`PARITY.md`](PARITY.md). Steps 1-5 are complete and free; Step 6
(one measured H100 run) needs a fresh quote and an explicit yes.

This folder is an independent copy of selected `../latency_stability/` sources.
The frozen references (`v1_normal_b200/`, `v2_h100/project/`,
`v2_h100/latency_stability/`, `v2_h100/onprem/`, `v3_weight_space/`,
`server/live_server.py`, `server/tryon_server.py`) are untouched
(verified: V1 222/222 and initial V2 239/239 manifest hashes match).

## What is different from latency_stability

1. **gpu_resident text encoder** (Step 2): like the B200 demo; garment-switch
   instruction encoding goes from ~3.1-3.6 s to ~32-38 ms (B200-measured).
2. **baseline profile by default** (Step 3): 4x interpolation, 4 camera frames
   in flight, fading, 700 ms hold - the B200-style display values.
3. **Step 4 lossless switches**, each off by default (= B200 behaviour),
   in `switches.py` / `config.load_switches`:
   `--pose-mode on_demand`, `--noop-pipeline-profile`,
   `--cache-garment-latents`, `--scheduler-mode immediate_original`,
   `--compile-mode ...`. See PARITY.md for exact semantics and guarantees.
4. **Offline B200-parity benchmark** (`bench_b200.py`, Pod-side; one model
   load for everything) + **local comparison** (`compare_b200.py`: numbers +
   side-by-side HTML against the frozen B200 PNGs).
5. **Runpod operator** (`runpod/`): Pod name format unchanged
   (`fynd-tryon-v2-runpod-<12 hex>`); the Pod now runs the offline benchmark
   FIRST, exposes `/results` + `/artifact`, and `manage.py` downloads every
   image/report home (hash-verified) BEFORE the live window and on any failure
   path. A loopback rehearsal test runs the real bootstrap + operator code
   with a stand-in model, including the download.

## Free local checks (no cloud, no GPU)

```powershell
# From clothes_tryon:
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/b200_match/tests/check_local.py
.\.venv-deploy\Scripts\python.exe tools/freeze_project_versions.py verify
```

Latest result: 73 Python + 77 frontend tests pass, TypeScript + Vite build pass,
bundle prepared with verified hashes, 461 protected V1/initial-V2 hashes intact,
credential scan clean. See `LOCAL_CHECKS.json` and `reports/`.

## The paid run (NOT approved by this folder)

One attempt, 35 minutes total, live server capped at ~20 minutes, priority:
(a) saved H100 images against B200, (b) live test, (c) per-switch comparisons
only if time remains (same loaded model, `bench_b200.py` Phase B).
Quote and ask first; see REPORT.md section "Step 6 plan".

```powershell
# after fresh approval only:
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/b200_match/runpod/manage.py prepare
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/b200_match/runpod/manage.py preflight
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/b200_match/runpod/manage.py start --minutes 35 --max-total-usd 3 --cost-approved
# afterwards, locally and free:
.\.venv-deploy\Scripts\python.exe versions/v2_h100/b200_match/compare_b200.py --h100-dir <downloaded results-h100> --b200-dir ..\..\..\..\.local_runs\full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d\results\gpu_resident --out versions/v2_h100/b200_match/reports/b200_compare
```
