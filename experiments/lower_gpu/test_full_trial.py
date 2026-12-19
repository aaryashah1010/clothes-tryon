"""Local control-flow tests. No Modal connection, torch, model or GPU required."""
import ast
import contextlib
import io
import math
from pathlib import Path
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "cloud_modal/lower_gpu_full_trial.py"


class Clock:
    def __init__(self):
        self.now = 1000

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Store(dict):
    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class FullTrialTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = Store()
        self.cancelled = []
        self.submitted = []
        self.call = types.SimpleNamespace(object_id="fc-test", cancel=lambda **kw: self.cancelled.append(kw))
        self.timer = types.SimpleNamespace(object_id="fc-timer")
        self.ns = {"time": self.clock, "control": self.store, "math": math,
                   "GPU": "L4", "NAME": "fynd-tryon-lowgpu-full-test",
                   "modal": types.SimpleNamespace(FunctionCall=types.SimpleNamespace(from_id=lambda _: self.call))}
        tree = ast.parse(SOURCE.read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("phase", "watchdog", "start", "gpu_identity_matches")]
        for node in funcs:
            node.decorator_list = []
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(SOURCE), "exec"), self.ns)
        self.real_watchdog = self.ns["watchdog"]
        def arm(deadline, allocation_deadline):
            self.store["armed"] = deadline
            return self.timer
        def submit(*args):
            self.submitted.append(args)
            return self.call
        self.ns["watchdog"] = types.SimpleNamespace(spawn=arm)
        self.ns["gpu_session"] = types.SimpleNamespace(spawn=submit)

    def start(self, **overrides):
        args = {"deadline": 1100, "run_id": "a" * 32, "approved_gpu": "L4",
                "approved_app": "fynd-tryon-lowgpu-full-test", **overrides}
        return self.ns["start"](**args)

    def test_start_submits_once_after_timer_armed(self):
        result = self.start()
        self.assertEqual(result["call_id"], "fc-test")
        self.assertEqual(self.store["armed"], 1100)
        self.assertEqual(len(self.submitted), 1)

    def test_selection_mismatch_refuses_submission(self):
        with self.assertRaises(ValueError):
            self.start(approved_gpu="B200")
        self.assertFalse(self.submitted)

    def test_h100_identity_rejects_upgrades_and_insufficient_memory(self):
        matches = self.ns["gpu_identity_matches"]
        self.assertTrue(matches("H100", "NVIDIA H100 80GB HBM3", 81559))
        self.assertFalse(matches("H100", "NVIDIA H200", 143771))
        self.assertFalse(matches("H100", "NVIDIA H100", 40000))
        self.assertTrue(matches("L4", "NVIDIA L4", 23034))
        self.assertTrue(matches("B200", "NVIDIA B200", 183359))

    def test_h100_start_uses_same_single_call_deadline_guard(self):
        self.ns["GPU"] = "H100"
        self.start(approved_gpu="H100")
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(self.store["armed"], 1100)

    def test_webcam_only_plan_preserves_quality_and_strict_hardware(self):
        from tools import full_lower_gpu_test as helper
        old = helper.local_plan()
        plan = helper.local_plan("H100", 30, 900, webcam_only=True)
        self.assertEqual(plan["photo_modes"], [])
        self.assertTrue(plan["webcam_only"])
        self.assertEqual(plan["gpu_request"], "H100!")
        self.assertEqual(plan["quality"], old["quality"])
        self.assertIsNone(plan["fallback_gpu"])

    def test_webcam_flag_cache_and_strict_gpu_are_wired(self):
        text = SOURCE.read_text()
        self.assertIn('gpu=("H100!" if GPU == "H100" else GPU)', text)
        self.assertIn('"FULL_TRIAL_WEBCAM_ONLY": "1" if WEBCAM_ONLY else "0"', text)
        self.assertIn('photo_modes = () if WEBCAM_ONLY else', text)
        self.assertIn('{REVISION}/{GPU.lower()}/768x432', text)
        helper = (ROOT / "tools/full_lower_gpu_test.py").read_text()
        self.assertIn('"FULL_TRIAL_WEBCAM_ONLY": "1" if args.webcam_only else "0"', helper)

    def test_invalid_deadlines_refuse_submission(self):
        for deadline in (999, 1000, 5000, float("inf"), float("nan")):
            with self.subTest(deadline=deadline), self.assertRaises(ValueError):
                self.start(deadline=deadline)
        self.assertFalse(self.submitted)

    def test_run_id_and_allocation_limits(self):
        for overrides in ({"run_id": "../other"}, {"allocation_seconds": 0}, {"allocation_seconds": 1201}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.start(**overrides)
        self.assertFalse(self.submitted)

    def test_reused_app_cannot_start_second_gpu(self):
        self.start()
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(len(self.submitted), 1)

    def test_missing_timer_ack_prevents_submission(self):
        self.ns["watchdog"].spawn = lambda *args: self.timer
        with self.assertRaises(RuntimeError):
            self.start()
        self.assertFalse(self.submitted)

    def test_cancel_race_terminates_just_submitted_call(self):
        def submit(*args):
            self.store["closed"] = True
            return self.call
        self.ns["gpu_session"].spawn = submit
        self.start()
        self.assertEqual(self.cancelled, [{"terminate_containers": True}])

    def test_allocation_timeout_cancels_without_waiting_one_hour(self):
        self.store.update(run={"deadline": 1100}, status={"phase": "gpu_requested"}, call_id="fc-test")
        self.real_watchdog(1100, 1005)
        self.assertLess(self.clock.now, 1010)
        self.assertEqual(self.store["status"]["phase"], "allocation_timeout")
        self.assertTrue(self.store["closed"])
        self.assertEqual(self.cancelled, [{"terminate_containers": True}])

    def test_allocated_gpu_keeps_full_deadline(self):
        self.store.update(run={"deadline": 1020}, status={"phase": "gpu_allocated"}, call_id="fc-test")
        self.real_watchdog(1020, 1005)
        self.assertEqual(self.clock.now, 1020)
        self.assertTrue(self.store["closed"])
        self.assertTrue(self.cancelled)

    def test_watchdog_refuses_missing_run(self):
        with self.assertRaises(ValueError):
            self.real_watchdog(1100, 1005)
        self.assertFalse(self.cancelled)

    def test_local_plan_and_no_approval_guard(self):
        from tools import full_lower_gpu_test as helper
        from unittest.mock import patch
        plan = helper.local_plan()
        self.assertFalse(plan["gpu_requested"])
        self.assertEqual(plan["quality"]["jpeg"], 92)
        self.assertEqual(plan["upload_attempt_limit"], 2)
        with patch("sys.argv", ["helper", "start"]), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                helper.main()
        self.assertEqual(result.exception.code, 2)

    def test_packaging_and_no_cuda_in_supervisor(self):
        tree = ast.parse(SOURCE.read_text())
        worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gpu_session")
        self.assertNotIn("torch.cuda", ast.unparse(worker))
        text = SOURCE.read_text()
        self.assertIn('package_imports(timer_image)', text)
        self.assertIn('package_imports(gpu_image)', text)
        self.assertIn('package_imports(portal_image)', text)

    def test_new_account_environment_is_explicit(self):
        from tools import full_lower_gpu_test as helper
        from unittest.mock import patch
        import os
        with patch.dict(os.environ, {}, clear=True):
            env = helper.modal_env("gamingsamarth")
        self.assertEqual(env["MODAL_PROFILE"], "gamingsamarth")
        self.assertEqual(env["MODAL_ENVIRONMENT"], "main")

    def test_credential_environment_override_is_refused(self):
        from tools import full_lower_gpu_test as helper
        from unittest.mock import patch
        import os
        with patch.dict(os.environ, {"MODAL_TOKEN_SECRET": "test-only"}, clear=True):
            with self.assertRaises(SystemExit):
                helper.modal_env("gamingsamarth")

    def test_prep_route_uses_selected_workspace(self):
        text = SOURCE.read_text()
        self.assertNotIn("https://aaryashah--", text)
        self.assertIn('client.post(PREP_URL', text)
        self.assertIn('"FULL_TRIAL_PREP_URL": PREP_URL', text)
        self.assertIn('"FULL_TRIAL_WORKSPACE": WORKSPACE', text)
        self.assertIn('transformers==5.23.0', text)

    def test_stop_refuses_changed_app_identity(self):
        from tools import full_lower_gpu_test as helper
        from unittest.mock import Mock
        target = Mock(app_id="ap-someone-else")
        sdk = types.SimpleNamespace(App=types.SimpleNamespace(lookup=lambda *a, **k: target),
                                    exception=types.SimpleNamespace(NotFoundError=KeyError))
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            helper.scoped_stop(sdk, "fynd-tryon-lowgpu-full-test", "ap-our-scoped-app")
        target.stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
