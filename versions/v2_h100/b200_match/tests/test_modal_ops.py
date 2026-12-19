"""Modal operator copies: refusal paths, watchdog gate and wiring. No cloud call.

cloud_h100.py / cloud_watch.py refuse to even build their declarations without
an approved, correctly scoped run - these tests import them with bad/missing
approval and expect the refusal BEFORE any Modal object is created. The
watchdog-arming gate is tested with stand-ins. The real `modal` package is
imported (it is installed locally) but never asked to talk to the network;
the local test runner blocks non-loopback sockets anyway.
"""
import contextlib
import importlib.util
import io
import os
import re
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODAL_OPS = ROOT / "modal_ops"


def import_fresh(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EnvSandbox(unittest.TestCase):
    KEYS = ("V2_APP_NAME", "V2_CLOUD_APPROVED", "V2_BUNDLE_PATH", "V2_H100_PROFILE", "V2_VIEWER_TOKEN")

    def setUp(self):
        self.saved = {k: os.environ.pop(k, None) for k in self.KEYS}
        def restore():
            for k, v in self.saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
        self.addCleanup(restore)


class CloudDeclarationRefusalTests(EnvSandbox):
    KEYS = EnvSandbox.KEYS + ("V2_COMPILE_MODE",)

    def test_gpu_app_refuses_an_unscoped_name(self):
        os.environ["V2_APP_NAME"] = "fynd-tryon"  # the shared demo's name: must never be reused
        with self.assertRaisesRegex(ValueError, "unique V2 b200match app names"):
            import_fresh(MODAL_OPS / "cloud_h100.py", "cloud_h100_badname")

    def test_gpu_app_accepts_the_default_compile_mode(self):
        os.environ["V2_APP_NAME"] = "fynd-tryon-v2-b200match-01234567"
        # No V2_COMPILE_MODE set: defaults to "default" and must NOT raise on
        # that account (it still raises later for lack of cloud approval,
        # proving compile-mode validation itself passed first).
        with self.assertRaisesRegex(ValueError, "has not been approved"):
            import_fresh(MODAL_OPS / "cloud_h100.py", "cloud_h100_default_compile")

    def test_gpu_app_refuses_an_invalid_compile_mode(self):
        os.environ["V2_APP_NAME"] = "fynd-tryon-v2-b200match-01234567"
        os.environ["V2_COMPILE_MODE"] = "max-autotune-no-cudagraphs"
        with self.assertRaisesRegex(ValueError, "V2_COMPILE_MODE"):
            import_fresh(MODAL_OPS / "cloud_h100.py", "cloud_h100_badcompile")

    def test_gpu_app_refuses_without_fresh_approval(self):
        os.environ["V2_APP_NAME"] = "fynd-tryon-v2-b200match-0123456789ab"[:32]  # 8 hex suffix below
        os.environ["V2_APP_NAME"] = "fynd-tryon-v2-b200match-01234567"
        os.environ.pop("V2_CLOUD_APPROVED", None)
        with self.assertRaisesRegex(ValueError, "has not been approved"):
            import_fresh(MODAL_OPS / "cloud_h100.py", "cloud_h100_unapproved")

    def test_watchdog_refuses_an_unscoped_name(self):
        os.environ["V2_APP_NAME"] = "fynd-tryon-v2-latency-01234567"  # other experiment's scope
        with self.assertRaisesRegex(ValueError, "Invalid V2 app scope"):
            import_fresh(MODAL_OPS / "cloud_watch.py", "cloud_watch_badname")


class ManageValidationTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(MODAL_OPS))
        self.addCleanup(sys.path.remove, str(MODAL_OPS))
        import importlib
        self.manage = importlib.import_module("modal_manage")

    def test_state_scope_validation(self):
        self.assertEqual(self.manage.validate_state({"app_name": "fynd-tryon-v2-b200match-cafe0123"}),
                         "fynd-tryon-v2-b200match-cafe0123")
        for bad in ("fynd-tryon", "fynd-tryon-v2-latency-cafe0123", "fynd-tryon-v2-b200match-xyz"):
            with self.assertRaises(ValueError):
                self.manage.validate_state({"app_name": bad})

    def test_watchdog_gate_returns_only_when_armed(self):
        deadline = time.time() + 30
        control = {"lease": {"app_name": "n", "deadline": deadline, "armed": True}}
        call = SimpleNamespace(get=lambda timeout: (_ for _ in ()).throw(TimeoutError()))
        self.manage.wait_for_watchdog(control, "n", deadline, call)  # returns, no exception

    def test_watchdog_gate_refuses_mismatch_cancel_and_early_exit(self):
        deadline = time.time() + 30
        pending = SimpleNamespace(get=lambda timeout: (_ for _ in ()).throw(TimeoutError()))
        with self.assertRaisesRegex(RuntimeError, "scope/deadline mismatch"):
            self.manage.wait_for_watchdog({"lease": {"app_name": "other", "deadline": deadline}},
                                          "n", deadline, pending)
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.manage.wait_for_watchdog({"lease": {"app_name": "n", "deadline": deadline},
                                           "stop_requested": True}, "n", deadline, pending)
        finished = SimpleNamespace(get=lambda timeout: None)  # guard ended before arming
        with self.assertRaisesRegex(RuntimeError, "ended before arming"):
            self.manage.wait_for_watchdog({"lease": {"app_name": "n", "deadline": deadline}},
                                          "n", deadline, finished)

    def test_plan_is_free_and_lists_the_proven_switches(self):
        import contextlib, io, json
        from unittest.mock import patch
        out = io.StringIO()
        with patch.object(sys, "argv", ["modal_manage.py", "plan"]), contextlib.redirect_stdout(out):
            self.manage.main()
        plan = json.loads(out.getvalue())
        self.assertFalse(plan["gpu_started"])
        self.assertFalse(plan["paid_execution_approved"])
        self.assertEqual(plan["profile"]["name"], "baseline")
        self.assertIn("--cache-garment-latents", plan["launch_switches"])
        self.assertEqual(plan["compile_mode"], "default")

    def test_plan_shows_a_requested_compile_mode(self):
        import contextlib, io, json
        from unittest.mock import patch
        out = io.StringIO()
        with patch.object(sys, "argv", ["modal_manage.py", "plan", "--compile-mode", "max-autotune"]), \
             contextlib.redirect_stdout(out):
            self.manage.main()
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["compile_mode"], "max-autotune")
        self.assertFalse(plan["gpu_started"])

    def test_invalid_compile_mode_is_refused_by_argparse(self):
        from unittest.mock import patch
        with patch.object(sys, "argv", ["modal_manage.py", "plan", "--compile-mode", "bogus"]):
            with self.assertRaises(SystemExit):
                self.manage.main()


class WiringTests(unittest.TestCase):
    def test_gpu_launch_command_carries_the_proven_switches(self):
        source = (MODAL_OPS / "cloud_h100.py").read_text(encoding="utf-8")
        for token in ('"--pose-mode", "on_demand"', '"--cache-garment-latents"', '"--noop-pipeline-profile"',
                      'os.environ.get("V2_H100_PROFILE", "baseline")', 'gpu="H100!"', '"torch==2.11.0"',
                      '"fynd-tryon-models"', '"--compile-mode", compile_mode',
                      'os.environ.get("V2_COMPILE_MODE", "default")'):
            self.assertIn(token, source)

    def test_compile_mode_is_off_by_default_and_rejects_bad_values(self):
        source = (MODAL_OPS / "cloud_h100.py").read_text(encoding="utf-8")
        self.assertIn('COMPILE_MODE = os.environ.get("V2_COMPILE_MODE", "default")', source)
        self.assertIn('raise ValueError("V2_COMPILE_MODE must be', source)

    def test_operator_passes_compile_mode_through_to_the_deploy_env(self):
        source = (MODAL_OPS / "modal_manage.py").read_text(encoding="utf-8")
        self.assertIn('"--compile-mode"', source)
        self.assertIn('default="default"', source)
        self.assertIn("V2_COMPILE_MODE=args.compile_mode", source)
    def test_operator_caps_and_scope(self):
        source = (MODAL_OPS / "modal_manage.py").read_text(encoding="utf-8")
        self.assertIn("args.approved_usd <= 3", source)
        self.assertIn('choices=range(1,21)', source)  # at most 20 minutes
        self.assertIn('startswith("fynd-tryon-v2-")', source)  # refuses any concurrent V2 run
        self.assertIn('"fynd-tryon-v2-b200match-" + uuid.uuid4().hex[:8]', source)
        self.assertTrue(re.search(r'default="texel"', source))


if __name__ == "__main__":
    unittest.main()
