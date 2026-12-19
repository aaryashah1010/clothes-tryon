"""Offline launch-integration checks with a FAKE Modal API (clearly not cloud).
Covers: recipe resolution, explicit candidate config in the remote command,
result-mount path validation, workspace verification, allocation timeout,
accepted/rejected/budget/error/deadline outcomes, scoped shutdown parsing,
Stage-2 ordered baseline->candidate->report dispatch, watchdog cleanup join.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from . import cloud_adapter as ca
from .cloud_adapter import classify, execute, remote_commands, remote_entry, validate_recipe_locally
from .operator import Watchdog, dry_run, main as op_main, plan, recorded_cloud_ids, run_plan, run_with_deadline
from .paths import confine

HERE = Path(__file__).resolve().parent


class FakeModalApi:
    """Deterministic stand-in. ``script`` controls outcome."""
    poll_s = 0.01

    def __init__(self, *, workspace="gamingsamarth", start_after=0, result=None, app_exists=False,
                 stop_rc=0, list_rc=0, leftover=0, raise_on_spawn=None):
        self.ws, self.start_after, self.result = workspace, start_after, result
        self.app_exists, self.stop_rc, self.list_rc, self.leftover = app_exists, stop_rc, list_rc, leftover
        self.raise_on_spawn = raise_on_spawn
        self.calls = []; self._polls = 0

    def verify_workspace(self, expected): self.calls.append("verify"); return self.ws
    def ensure_app_absent(self, app):
        self.calls.append("ensure_absent")
        if self.app_exists: raise RuntimeError("app exists")
    def build_image(self, recipe): self.calls.append(("image", recipe["name"])); return {"img": recipe["name"]}
    def volume(self, name, create, read_only=False): self.calls.append(("vol", name, create, read_only)); return {"vol": name, "ro": read_only}
    def spawn(self, app, image, volumes, plan, commands):
        self.calls.append(("spawn", app, sorted(volumes), [c[2] for c in commands]))
        if self.raise_on_spawn: raise self.raise_on_spawn
        self.created = {"app_name": app, "app_id": "ap-fake", "function_call_id": "fc-fake"}
        return "handle"
    def started(self, h): self._polls += 1; return self._polls > self.start_after
    def wait(self, h, timeout_s): self.calls.append("wait"); return self.result
    def cancel(self, h): self.calls.append("cancel")
    def stop_app(self, app): self.calls.append(("stop", app)); return {"rc": self.stop_rc, "ok": self.stop_rc == 0}
    def list_app_containers(self, app):
        self.calls.append(("list", app))
        return {"ok": self.list_rc == 0, "count": self.leftover if self.list_rc == 0 else None}


def p1(run_id="t1", **kw):
    return plan("stage1_cpu_analysis", run_id=run_id, workspace="gamingsamarth", region="ap-south", gpu=None, cpu=8, memory_gib=32,
                allocation_timeout_s=kw.pop("alloc", 600), deadline_s=kw.pop("deadline", 1500), **kw)


def p2(run_id="t1"):
    return plan("stage2_gpu_pair", run_id=run_id, workspace="gamingsamarth", region="ap-south", gpu="H100", cpu=4, memory_gib=32,
                allocation_timeout_s=900, deadline_s=2700)


def ok_result(rc=0):
    return {"steps": [{"cmd": ["x"], "rc": rc}], "elapsed_s": 1}


class RecipeAndCommandTests(unittest.TestCase):
    def test_recipes_resolve_locally(self):
        self.assertEqual(validate_recipe_locally(ca.cpu_analysis_recipe()), [])
        self.assertEqual(validate_recipe_locally(ca.gpu_runtime_recipe()), [])
        self.assertNotIn("torch", " ".join(ca.cpu_analysis_recipe()["pip"]))

    def test_stage1_command_uses_candidate_config_and_results_root(self):
        cmds = remote_commands(p1().to_dict())
        self.assertEqual(len(cmds), 1); c = cmds[0]
        self.assertIn("experiment_candidate.json", c[c.index("--config") + 1])
        self.assertTrue(c[c.index("--output") + 1].startswith(ca.REMOTE_RESULTS + "/runs/t1/stage1"))
        self.assertIn("--max-seconds-per-tensor", c)
        self.assertTrue((HERE / "experiment_candidate.json").exists())
        self.assertEqual(json.loads((HERE / "experiment_candidate.json").read_text())["mode"], "wsp_candidate")
        self.assertEqual(json.loads((HERE / "experiment.json").read_text())["mode"], "baseline_v2")

    def test_stage2_dispatch_is_baseline_candidate_report(self):
        cmds = remote_commands(p2().to_dict())
        self.assertEqual([c[2] for c in cmds], ["experiments.weight_space_v3.runner", "experiments.weight_space_v3.runner", "experiments.weight_space_v3.manage"])
        self.assertIn("experiment.json", cmds[0][cmds[0].index("--config") + 1]); self.assertNotIn("--derivative", cmds[0])
        self.assertIn("experiment_candidate.json", cmds[1][cmds[1].index("--config") + 1]); self.assertIn("--derivative", cmds[1])
        self.assertEqual(cmds[2][3], "report")

    def test_remote_paths_pass_confine_with_results_root(self):
        old = os.environ.get(ca.paths_env if hasattr(ca, "paths_env") else "V3_RESULTS_ROOT")
        os.environ["V3_RESULTS_ROOT"] = "/results/v3" if os.name != "nt" else "C:\\results\\v3"
        try:
            root = os.environ["V3_RESULTS_ROOT"]
            self.assertTrue(str(confine(Path(root) / "runs/t1/stage1")).lower().startswith(str(Path(root).resolve()).lower()))
            with self.assertRaises(ValueError):
                confine(Path(root).parent / "other")
            os.environ["V3_RESULTS_ROOT"] = "/results/other"
            with self.assertRaises(ValueError):
                confine("/results/other/x")
        finally:
            if old is None: os.environ.pop("V3_RESULTS_ROOT", None)
            else: os.environ["V3_RESULTS_ROOT"] = old

    def test_dry_run_offline(self):
        d = dry_run(p1()); self.assertFalse(d["cloud_called"]); self.assertEqual(d["recipe_missing_local_paths"], [])


class ExecuteOutcomeTests(unittest.TestCase):
    def test_accepted_rejected_budget_error(self):
        for rc, expected in ((0, "ok"), (3, "rejected"), (4, "budget_exceeded"), (1, "error")):
            api = FakeModalApi(result=ok_result(rc))
            r = execute(p1().to_dict(), api)
            self.assertEqual(r["outcome"], expected, rc); self.assertTrue(r["shutdown"]["ok"])
            self.assertEqual(r["workspace_verified"], "gamingsamarth")
            self.assertIn(("stop", "fynd-tryon-v3-cpu-t1"), api.calls); self.assertIn(("list", "fynd-tryon-v3-cpu-t1"), api.calls)

    def test_wrong_workspace_refuses_before_spawn(self):
        api = FakeModalApi(workspace="texel")
        with self.assertRaises(RuntimeError):
            execute(p1().to_dict(), api)
        self.assertNotIn("spawn", [c[0] if isinstance(c, tuple) else c for c in api.calls])

    def test_existing_app_refused(self):
        with self.assertRaises(RuntimeError):
            execute(p1().to_dict(), FakeModalApi(app_exists=True))

    def test_allocation_timeout_cancels_and_stops(self):
        api = FakeModalApi(start_after=10**6)
        r = execute(p1(alloc=1, deadline=200, limits={"max_seconds_total": 60}).to_dict(), api)
        self.assertEqual(r["outcome"], "allocation_timeout"); self.assertIn("cancel", api.calls); self.assertTrue(r["shutdown"]["ok"])

    def test_deadline_without_result(self):
        api = FakeModalApi(result=None)
        r = execute(p1().to_dict(), api)
        self.assertEqual(r["outcome"], "deadline"); self.assertIn("cancel", api.calls)

    def test_spawn_error_still_cleans_up(self):
        api = FakeModalApi(raise_on_spawn=RuntimeError("boom"))
        r = execute(p1().to_dict(), api)
        self.assertEqual(r["outcome"], "error"); self.assertIn(("stop", "fynd-tryon-v3-cpu-t1"), api.calls)

    def test_shutdown_failures_are_not_hidden(self):
        r = execute(p1().to_dict(), FakeModalApi(result=ok_result(), stop_rc=1))
        self.assertFalse(r["shutdown"]["ok"]); self.assertIn("warning", r["shutdown"])
        r = execute(p1().to_dict(), FakeModalApi(result=ok_result(), list_rc=1))
        self.assertFalse(r["shutdown"]["ok"])  # failed listing != no leftovers
        r = execute(p1().to_dict(), FakeModalApi(result=ok_result(), leftover=1))
        self.assertFalse(r["shutdown"]["ok"])

    def test_stage2_spawn_mounts_and_three_commands(self):
        api = FakeModalApi(result=ok_result())
        r = execute(p2().to_dict(), api)
        spawn = next(c for c in api.calls if isinstance(c, tuple) and c[0] == "spawn")
        self.assertEqual(spawn[2], ["/models", ca.REMOTE_RESULTS]); self.assertEqual(len(spawn[3]), 3)
        self.assertIn(("image", "v3-gpu-runtime"), api.calls)
        self.assertIn(("vol", ca.MODELS_VOLUME, False, True), api.calls)   # original weights mounted read-only
        self.assertIn(("vol", ca.RESULTS_VOLUME, True, False), api.calls)
        self.assertEqual(r["markers"]["started"], "runs/t1/_started")


class RemoteEntryTests(unittest.TestCase):
    def test_sequential_stop_on_first_failure_and_deadline(self):
        old = ca.REMOTE_RESULTS, ca.REMOTE_ROOT
        with tempfile.TemporaryDirectory() as d:
            ca.REMOTE_RESULTS, ca.REMOTE_ROOT = str(Path(d) / "v3"), d
            try:
                commits = []
                def commit():
                    commits.append((Path(d) / "v3" / "runs" / "r9" / "_started").exists())
                r = remote_entry([[sys.executable, "-c", "import sys; sys.exit(3)"], [sys.executable, "-c", "print('never')"]], 60, results_commit=commit, run_id="r9")
                self.assertEqual(len(r["steps"]), 1); self.assertEqual(classify(r), "rejected")
                self.assertEqual(commits, [True, True, True])  # started marker committed BEFORE step 1, after step, after finished
                self.assertTrue((Path(d) / "v3" / "runs" / "r9" / "_started").exists())
                fin = json.loads((Path(d) / "v3" / "runs" / "r9" / "_finished.json").read_text())
                self.assertEqual(fin["run_id"], "r9"); self.assertEqual(classify(fin), "rejected")
                r = remote_entry([[sys.executable, "-c", "import time; time.sleep(30)"]], 7)
                self.assertEqual(classify(r), "deadline")
            finally:
                ca.REMOTE_RESULTS, ca.REMOTE_ROOT = old


class OperatorRunPlanTests(unittest.TestCase):
    def test_run_plan_gate_and_state(self):
        p = p1("gate1")
        self.assertTrue(run_plan(p, FakeModalApi(), approved_cost=0.01)["refused"])
        r = run_plan(p, FakeModalApi(result=ok_result(3)), approved_cost=p.allowance_usd)
        self.assertEqual(r["outcome"], "rejected")
        state = json.loads((HERE / "artifacts" / "operator_state" / "gate1.json").read_text())
        self.assertEqual(state["status"], "finished"); self.assertEqual(state["outcome"], "rejected")
        self.assertEqual(state["cloud_ids"]["app_id"], "ap-fake"); self.assertEqual(r["cloud_ids"]["app_name"], p.app_name)
        self.assertEqual(recorded_cloud_ids("gate1")["app_id"], "ap-fake"); self.assertEqual(recorded_cloud_ids("never-ran"), {})

    def test_cli_plan_and_dry_run_offline(self):
        self.assertEqual(op_main(["plan", "--run-id", "cli1"]), 0)
        self.assertEqual(op_main(["dry-run", "--run-id", "cli1"]), 0)
        self.assertEqual(op_main(["dry-run", "--stage", "stage2_gpu_pair", "--gpu", "H100", "--run-id", "cli1"]), 0)

    def test_watchdog_joins_callback_before_return(self):
        fired = []
        def slow_shutdown():
            time.sleep(0.5); fired.append(1)
        with tempfile.TemporaryDirectory() as d:
            res = run_with_deadline([sys.executable, "-c", "import time; time.sleep(30)"], 0.5, Path(d), Path(d) / "log.txt", shutdown=slow_shutdown)
            self.assertTrue(res["expired"]); self.assertEqual(fired, [1])  # callback completed BEFORE return
            (Path(d) / "log.txt").unlink()  # handle released (WinError 32 regression)


if __name__ == "__main__":
    unittest.main()
