"""V3 operator CLI. ``plan``/``validate``/``dry-run`` never touch the cloud.
``run`` requires ``--approved-cost >= allowance`` and executes through
``cloud_adapter.execute`` with a profile-bound RealModalApi plus an
independent local watchdog. ``shutdown`` stops+verifies one v3 app only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cloud_adapter import (APP_PREFIX, DEPTH_STAGE, REMOTE_RESULTS, WSP_STAGE, WSP_PREVIEW_STAGE, execute, recipe_for,
                            remote_commands, validate_recipe_locally)

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parents[1]
STATE_DIR = HERE / "artifacts" / "operator_state"
# Modal published base rates, checked 2026-12-03 (https://modal.com/pricing):
# CPU $0.0000131 per PHYSICAL core per second (``cpu=`` is physical cores),
# memory $0.00000222 per GiB per second, H100 $0.001192 per second.
CPU_RATES_USD_PER_HR = {"core": 0.04716, "gib": 0.007992}
GPU_RATES_USD_PER_HR = {"H100": 4.2912, "A100-80GB": 2.6892, "L40S": 1.9908, "L4": 0.7416, "B200": 7.4916}
# https://modal.com/docs/guide/region-selection: broad regions (e.g. "us") 1.15x,
# narrow regions 1.75x. us-east and ap-south are both NARROW. The earlier
# us-east=1.0 entry under-stated every us-east estimate.
REGION_MULT = {"ap-south": 1.75, "us-east": 1.75, "us": 1.15}
DEFAULT_LIMITS = {"max_tensors": 24, "max_elements": 200_000_000, "max_seconds_total": 900, "max_seconds_per_tensor": 180}
WSP_DEFAULT_LIMITS = {"session_s": 3000}
WSP_PREVIEW_DEFAULT_LIMITS = {"session_s": 600}
# Stage -> short tag used in the v3 app name. Each stage gets its own app.
STAGE_APP_TAG = {"stage1_cpu_analysis": "cpu", "stage2_gpu_pair": "gpu", DEPTH_STAGE: "depth", WSP_STAGE: "wsp", WSP_PREVIEW_STAGE: "wsp-preview"}
STAGES = tuple(STAGE_APP_TAG)


@dataclass(frozen=True)
class StagePlan:
    stage: str
    run_id: str
    app_name: str
    workspace: str
    environment: str
    region: str
    gpu: str | None
    cpu: float
    memory_gib: int
    allocation_timeout_s: int
    deadline_s: int
    est_compute_usd: float
    allowance_usd: float
    limits: dict = field(default_factory=dict)
    remote_results: str = REMOTE_RESULTS
    shutdown: str = ""

    def to_dict(self):
        return asdict(self)


def _check_app_name(name: str):
    if not name.startswith(APP_PREFIX):
        raise ValueError(f"app name must start with {APP_PREFIX!r}; refusing {name!r}")
    for banned in ("fynd-tryon-pt", "fynd-tryon-live", "fynd-tryon-lowgpu", "fynd-tryon-v1-", "fynd-tryon-v2-"):
        if banned in name:
            raise ValueError(f"app name {name!r} collides with another version's namespace")


def plan(stage: str, *, run_id: str, workspace: str, region: str, gpu: str | None, cpu: float, memory_gib: int,
         allocation_timeout_s: int, deadline_s: int, environment: str = "main", limits: dict | None = None) -> StagePlan:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {sorted(STAGES)}")
    if not run_id or not run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("run_id must be a simple token [A-Za-z0-9_-]")
    if stage == "stage1_cpu_analysis" and gpu:
        raise ValueError("Stage 1 is CPU only; gpu must be None")
    if stage != "stage1_cpu_analysis" and gpu not in GPU_RATES_USD_PER_HR:
        raise ValueError(f"gpu must be one of {sorted(GPU_RATES_USD_PER_HR)}")
    if allocation_timeout_s >= deadline_s:
        raise ValueError("allocation_timeout_s must be shorter than deadline_s")
    stage_limits = WSP_DEFAULT_LIMITS if stage == WSP_STAGE else (WSP_PREVIEW_DEFAULT_LIMITS if stage == WSP_PREVIEW_STAGE else {})
    lim = {**DEFAULT_LIMITS, **stage_limits, **(limits or {})}
    if stage.startswith("stage1") and lim["max_seconds_total"] + 120 > deadline_s:
        raise ValueError("max_seconds_total + 120 s startup margin must fit inside deadline_s")
    if stage == WSP_STAGE and lim["session_s"] + allocation_timeout_s + 1800 > deadline_s:
        raise ValueError("WSP session_s + allocation timeout + 1800 s for build/benches must fit inside deadline_s")
    if stage == WSP_PREVIEW_STAGE and (lim["session_s"] <= 0 or lim["session_s"] + allocation_timeout_s + 120 > deadline_s):
        raise ValueError("preview session + allocation + 120 s cleanup margin must fit inside deadline_s")
    if region not in REGION_MULT:
        raise ValueError(f"region must be one of {sorted(REGION_MULT)} (no unknown-region pricing)")
    app = f"{APP_PREFIX}{STAGE_APP_TAG[stage]}-{run_id}"
    _check_app_name(app)
    hours = deadline_s / 3600
    mult = REGION_MULT[region]
    est = hours * (cpu * CPU_RATES_USD_PER_HR["core"] + memory_gib * CPU_RATES_USD_PER_HR["gib"]) * mult
    if gpu:
        est += hours * GPU_RATES_USD_PER_HR[gpu] * mult
    return StagePlan(stage, run_id, app, workspace, environment, region, gpu, cpu, memory_gib, allocation_timeout_s,
                     deadline_s, round(est, 2), round(est * 1.4 + 0.5, 2), lim, REMOTE_RESULTS,
                     f"allocation watchdog {allocation_timeout_s}s; remote function timeout + local watchdog {deadline_s}s; "
                     f"then `modal app stop <recorded app_id or {app}> --yes --profile {workspace} --env {environment}` and "
                     f"`modal container list --json --profile {workspace} --env {environment}` must show no rows for that app id")


def dry_run(p: StagePlan) -> dict:
    """Offline: resolve recipe paths and print exact remote commands."""
    recipe = recipe_for(p.stage)
    return {"plan": p.to_dict(), "image_recipe": {k: v for k, v in recipe.items() if k != "local_dirs"},
            "recipe_missing_local_paths": validate_recipe_locally(recipe), "remote_commands": remote_commands(p.to_dict()),
            "cloud_called": False}


class Watchdog:
    """Independent local absolute deadline. ``close()`` joins the callback so
    cleanup finishes before the caller reports a result."""

    def __init__(self, deadline_s: float, on_expire):
        self.expired = False
        self._on_expire = on_expire
        self._done = threading.Event()
        self._timer = threading.Timer(deadline_s, self._fire)
        self._timer.daemon = True

    def _fire(self):
        self.expired = True
        try:
            self._on_expire()
        finally:
            self._done.set()

    def __enter__(self):
        self._timer.start(); return self

    def __exit__(self, *exc):
        self._timer.cancel()
        if self.expired:
            self._done.wait(30)


def run_with_deadline(cmd: list, deadline_s: float, cwd: Path, log_path: Path, shutdown=lambda: None) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)

        def expire():
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(10)
            shutdown()

        with Watchdog(deadline_s, expire) as wd:
            rc = proc.wait()
    return {"returncode": rc, "expired": wd.expired, "elapsed_s": round(time.monotonic() - start, 1)}


def write_state(run_id: str, payload: dict) -> Path:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = STATE_DIR / f"{run_id}.json"
    prev = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    prev.update(payload); prev["updated"] = time.time()
    p.write_text(json.dumps(prev, indent=2, default=str) + "\n", encoding="utf-8")
    return p


def run_plan(p: StagePlan, api, *, approved_cost: float) -> dict:
    """Approval gate + adapter execution + independent local watchdog."""
    if approved_cost is None or approved_cost < p.allowance_usd:
        return {"refused": True, "reason": f"--approved-cost must be >= allowance {p.allowance_usd} USD (fresh approval required)"}
    if p.stage == "stage2_gpu_pair":
        write_state(p.run_id, {"note": "stage2 requires stage1 artifacts at <results>/runs/<id>/stage1/derivative (verified remotely by runner)"})
    if p.stage == DEPTH_STAGE:
        write_state(p.run_id, {"note": "depth stage is self-contained: measure -> build -> baseline bench -> "
                                       "candidate bench -> report, in one GPU session. If measure selects no "
                                       "candidate it exits 3 and the remaining steps are skipped."})
    if p.stage == WSP_PREVIEW_STAGE:
        write_state(p.run_id, {"note": "SHORT FEASIBILITY CHECK ONLY: interactive observations and reversible development-photo edits; no checkpoint build, final-split benchmark or webcam. No automatic extension."})
    if p.stage == WSP_STAGE:
        write_state(p.run_id, {"note": "WSP stage is INTERACTIVE: run this operator in the background, then drive "
                                       "the session with experiments.weight_space_v3.wsp_host (status/fetch/"
                                       "propose/request). The session ends on freeze (then build/bench/report run), "
                                       "reject (exit 3), pause timeout or session deadline (exit 5)."})
    write_state(p.run_id, {"plan": p.to_dict(), "approved_cost": approved_cost, "status": "starting"})
    holder = {}

    def expire():
        try:
            holder["forced_stop"] = api.stop_app(p.app_name)
        except Exception as e:  # noqa: BLE001
            holder["forced_stop"] = {"ok": False, "error": repr(e)}
        write_state(p.run_id, {"status": "local_watchdog_expired", **holder})

    with Watchdog(p.deadline_s if p.stage == WSP_PREVIEW_STAGE else p.deadline_s + 120, expire):
        res = execute(p.to_dict(), api)
    res.update(holder)
    write_state(p.run_id, {"status": "finished", "outcome": res.get("outcome"), "shutdown": res.get("shutdown"),
                           "cloud_ids": res.get("cloud_ids"), "workspace_verified": res.get("workspace_verified")})
    return res


def recorded_cloud_ids(run_id: str) -> dict:
    """App/function-call IDs recorded by a previous ``run`` (ephemeral apps are
    not reliably resolvable by name after their run context closed)."""
    p = STATE_DIR / f"{run_id}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("cloud_ids") or {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "validate", "dry-run", "run", "shutdown"))
    ap.add_argument("--stage", default="stage1_cpu_analysis", choices=STAGES)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workspace", default="gamingsamarth")
    ap.add_argument("--environment", default="main")
    ap.add_argument("--region", default="ap-south")
    ap.add_argument("--gpu")
    ap.add_argument("--cpu", type=float)
    ap.add_argument("--memory-gib", type=int)
    ap.add_argument("--allocation-timeout-s", type=int)
    ap.add_argument("--deadline-s", type=int)
    ap.add_argument("--approved-cost", type=float)
    a = ap.parse_args(argv)
    s1 = a.stage.startswith("stage1")
    depth = a.stage == DEPTH_STAGE
    wsp = a.stage == WSP_STAGE
    preview = a.stage == WSP_PREVIEW_STAGE
    default_deadline = 1200 if preview else (1500 if s1 else (5400 if depth else (6000 if wsp else 2700)))
    p = plan(a.stage, run_id=a.run_id, workspace=a.workspace, environment=a.environment, region=a.region, gpu=a.gpu,
             cpu=a.cpu or (8 if s1 else 4), memory_gib=a.memory_gib or 32,
             allocation_timeout_s=a.allocation_timeout_s or (300 if preview else (600 if s1 else 900)),
             deadline_s=a.deadline_s or default_deadline)
    if a.action in ("plan", "validate"):
        print(json.dumps({**p.to_dict(), "cloud_called": False, "note": "estimate from list rates x region multiplier; not a bill"}, indent=2)); return 0
    if a.action == "dry-run":
        print(json.dumps(dry_run(p), indent=2)); return 0
    from .cloud_adapter import RealModalApi
    api = RealModalApi(a.workspace, a.environment)
    if a.action == "shutdown":
        ids = recorded_cloud_ids(a.run_id)
        if ids.get("app_name") == p.app_name and ids.get("app_id"):
            api.created.update(ids)
        stop = api.stop_app(p.app_name); inv = api.list_app_containers(p.app_name)
        ok = bool(stop.get("ok")) and inv.get("ok") is True and inv.get("count") == 0
        print(json.dumps({"stop": stop, "inventory": inv, "recorded_ids": ids, "ok": ok}, indent=2)); return 0 if ok else 1
    res = run_plan(p, api, approved_cost=a.approved_cost)
    print(json.dumps(res, indent=2, default=str))
    if res.get("refused"):
        return 2
    return 0 if res.get("outcome") in ("ok", "rejected", "budget_exceeded", "session_timeout") \
        and res.get("shutdown", {}).get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
