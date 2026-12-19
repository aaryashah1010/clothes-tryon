"""The two approved resilience rules for the paid run, tested with stand-ins:

1. A failed offline benchmark is logged and the live server still starts.
2. A failed image download is logged and the live window still opens.
Plus the live-switch rule: pose on_demand always; --noop-pipeline-profile only
when the Phase B report proves identical pixels.
"""
import contextlib
import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNPOD = ROOT / "runpod"


def load_provision():
    os.environ.setdefault("V2_DEADLINE", str(time.time() + 1800))
    spec = importlib.util.spec_from_file_location("b200_provision_under_test", RUNPOD / "provision.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_manage():
    sys.path.insert(0, str(RUNPOD))
    try:
        import importlib
        return importlib.import_module("manage")
    finally:
        sys.path.remove(str(RUNPOD))


class BenchFailureTests(unittest.TestCase):
    def test_bench_failure_is_logged_and_live_still_starts(self):
        provision = load_provision()
        out = io.StringIO()
        with patch.object(provision, "run_bench", side_effect=RuntimeError("bench exploded")):
            with contextlib.redirect_stdout(out):
                ok = provision.run_bench_guarded()
        self.assertFalse(ok)  # guarded: returns instead of raising
        logged = out.getvalue()
        self.assertIn('"stage": "bench_failed"', logged)
        self.assertIn("RuntimeError", logged)
        self.assertIn("continuing to the live server", logged)
        # The live path is wired through bench_stage -> run_bench_guarded, so
        # start_server survives a bench failure (and honours --skip-bench).
        source = (RUNPOD / "provision.py").read_text(encoding="utf-8")
        self.assertIn("bench_stage()  # saved H100 images first", source)
        self.assertIn("return run_bench_guarded()", source)

    def test_bench_success_returns_true_without_failure_log(self):
        provision = load_provision()
        out = io.StringIO()
        with patch.object(provision, "run_bench", return_value=None):
            with contextlib.redirect_stdout(out):
                ok = provision.run_bench_guarded()
        self.assertTrue(ok)
        self.assertNotIn("bench_failed", out.getvalue())


class LiveSwitchSelectionTests(unittest.TestCase):
    def setUp(self):
        self.provision = load_provision()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name)

    def flags(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            value = self.provision.live_switches(self.results)
        return value, out.getvalue()

    def write_report(self, **report):
        (self.results / "switch-report.json").write_text(json.dumps(report))

    # The live window always runs pose on_demand and the self-verifying
    # garment-latent cache (bit-exact, proven on the 9 Dec H100 run).
    BASE = ["--pose-mode", "on_demand", "--cache-garment-latents"]

    def test_missing_report_runs_the_base_flags_only(self):
        flags, logged = self.flags()
        self.assertEqual(flags, self.BASE)
        self.assertIn('"noop_pipeline_profile": false', logged)
    def test_identical_pixels_enable_noop_profile(self):
        self.write_report(ran=True, configs={"noop_pipeline_profile": {"pixels_identical_to_phase_a": True}})
        flags, logged = self.flags()
        self.assertEqual(flags, self.BASE + ["--noop-pipeline-profile"])
        self.assertIn("identical pixels", logged)
    def test_non_identical_pixels_leave_noop_off(self):
        self.write_report(ran=True, configs={"noop_pipeline_profile": {"pixels_identical_to_phase_a": False}})
        flags, _ = self.flags()
        self.assertEqual(flags, self.BASE)
    def test_skipped_phase_b_leaves_noop_off(self):
        self.write_report(ran=False, reason="skipped: 90s left < 150s reserve", configs={})
        flags, logged = self.flags()
        self.assertEqual(flags, self.BASE)
        self.assertIn("skipped", logged)
    def test_unreadable_report_leaves_noop_off(self):
        (self.results / "switch-report.json").write_text("{not json")
        flags, logged = self.flags()
        self.assertEqual(flags, self.BASE)
        self.assertIn("unreadable report", logged)


GRANDCHILD = """\
import sys, time
while True:
    with open(sys.argv[1], "a") as beat:
        beat.write("x")
    time.sleep(0.15)
"""
CHILD = """\
import subprocess, sys, time
subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]])
time.sleep(60)
"""


class BenchBudgetTests(unittest.TestCase):
    """Fix 1: the benchmark runs against ITS OWN budget; a hang is group-killed
    and the live server still starts."""

    def setUp(self):
        self.provision = load_provision()
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_timeout_kills_the_whole_process_group_quickly(self):
        child = self.base / "child.py"
        grandchild = self.base / "grand.py"
        beat = self.base / "beat.txt"
        child.write_text(CHILD)
        grandchild.write_text(GRANDCHILD)
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.provision.run_with_budget(
                [sys.executable, "-B", str(child), str(grandchild), str(beat)],
                budget_deadline=time.time() + 2.0, cwd=self.base, env=dict(os.environ))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 20, "the budget, not the 35-minute window, must bound the bench")
        # The grandchild's heartbeat stops too: the whole group died, not just the child.
        time.sleep(0.6)
        size_after_kill = beat.stat().st_size if beat.exists() else 0
        time.sleep(1.2)
        self.assertEqual(beat.stat().st_size if beat.exists() else 0, size_after_kill,
                         "a surviving grandchild kept writing heartbeats after the group kill")

    def test_nonzero_exit_raises_with_the_code(self):
        with self.assertRaisesRegex(RuntimeError, "exit code 3"):
            self.provision.run_with_budget([sys.executable, "-c", "import sys; sys.exit(3)"],
                budget_deadline=time.time() + 30, cwd=self.base, env=dict(os.environ))

    def test_hung_bench_is_logged_and_live_still_starts(self):
        # End to end through the guard: a sleep past its budget must come back
        # as bench_failed, never as an exception that cancels the live window.
        def hung_bench():
            self.provision.run_with_budget(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                budget_deadline=time.time() + 1.5, cwd=self.base, env=dict(os.environ))
        out = io.StringIO()
        with patch.object(self.provision, "run_bench", side_effect=hung_bench):
            with contextlib.redirect_stdout(out):
                ok = self.provision.run_bench_guarded()
        self.assertFalse(ok)
        self.assertIn('"stage": "bench_failed"', out.getvalue())
        self.assertIn("continuing to the live server", out.getvalue())

    def test_run_bench_is_wired_through_the_budget_runner(self):
        source = (RUNPOD / "provision.py").read_text(encoding="utf-8")
        self.assertIn("run_with_budget([sys.executable, \"-u\", str(ROOT / \"bench_b200.py\")", source)
        self.assertIn("budget_deadline=bench_deadline + 60", source)


class SkipBenchTests(unittest.TestCase):
    """The next-run setting: skip the offline B200 benchmark (OFF by default)."""

    def setUp(self):
        self.provision = load_provision()
        os.environ.pop("V2_SKIP_BENCH", None)
        self.addCleanup(os.environ.pop, "V2_SKIP_BENCH", None)

    def test_default_still_runs_the_benchmark(self):
        out = io.StringIO()
        with patch.object(self.provision, "run_bench", return_value=None) as bench:
            with contextlib.redirect_stdout(out):
                self.provision.bench_stage()
        bench.assert_called_once()
        self.assertNotIn("bench_skipped", out.getvalue())

    def test_skip_setting_logs_and_never_touches_the_bench(self):
        os.environ["V2_SKIP_BENCH"] = "1"
        out = io.StringIO()
        with patch.object(self.provision, "run_bench", side_effect=AssertionError("must not run")) as bench:
            with contextlib.redirect_stdout(out):
                ok = self.provision.bench_stage()
        self.assertFalse(ok)
        bench.assert_not_called()
        self.assertIn('"stage": "bench_skipped"', out.getvalue())

    def test_operator_wiring_for_skip_bench(self):
        manage_source = (RUNPOD / "manage.py").read_text(encoding="utf-8")
        provision_source = (RUNPOD / "provision.py").read_text(encoding="utf-8")
        self.assertIn('"--skip-bench"', manage_source)
        self.assertIn('"V2_SKIP_BENCH": "1"', manage_source)
        self.assertIn('os.environ.get("V2_SKIP_BENCH") == "1"', provision_source)
        self.assertIn("bench_stage()  # saved H100 images first", provision_source)


class RetryResultsDownloadTests(unittest.TestCase):
    """Fix 2: post-link and pre-exit retries; a persistent loss is said plainly."""

    def setUp(self):
        os.environ["V2_ALLOW_LOCAL_CONTROL"] = "1"
        self.addCleanup(os.environ.pop, "V2_ALLOW_LOCAL_CONTROL", None)
        self.manage = load_manage()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.path = self.folder / "state.json"
        self.state = {"control": "http://127.0.0.1:9", "control_token": "t"}

    def attempt(self, final):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = self.manage.retry_results_download(self.state, self.path, self.folder, final=final)
        return ok, out.getvalue()

    def test_successful_retry_saves_files_and_updates_state(self):
        with patch.object(self.manage, "download_results", return_value=["bench_report.json", "a.png"]):
            ok, logged = self.attempt(final=False)
        self.assertTrue(ok)
        self.assertEqual(self.state["results_downloaded"], 2)
        self.assertEqual(json.loads(self.path.read_text())["results_downloaded"], 2)
        self.assertIn('"phase": "results_downloaded"', logged)
        self.assertNotIn("results_never_downloaded", logged)

    def test_non_final_failure_logs_and_stays_quietly_retryable(self):
        with patch.object(self.manage, "download_results", side_effect=RuntimeError("boom")):
            ok, logged = self.attempt(final=False)
        self.assertFalse(ok)
        self.assertIn("results_download_failed", logged)
        self.assertNotIn("results_never_downloaded", logged)

    def test_final_failure_says_the_images_are_lost_in_plain_words(self):
        with patch.object(self.manage, "download_results", side_effect=RuntimeError("boom")):
            ok, logged = self.attempt(final=True)
        self.assertFalse(ok)
        self.assertIn('"phase": "results_never_downloaded"', logged)
        self.assertIn("could NOT be downloaded", logged)
        self.assertIn("lost when the Pod terminates", logged)

    def test_missing_control_on_final_attempt_still_reports_the_loss(self):
        self.state = {"control_token": "t"}  # failure before the Pod URL existed
        ok, logged = self.attempt(final=True)
        self.assertFalse(ok)
        self.assertIn("results_never_downloaded", logged)

    def test_start_is_wired_for_post_link_and_pre_exit_retries(self):
        source = (RUNPOD / "manage.py").read_text(encoding="utf-8")
        self.assertIn("# Post-link retry: the link above is already printed", source)
        self.assertIn("results_downloaded = retry_results_download(state, path, folder)", source)
        self.assertIn("results_downloaded = retry_results_download(state, path, folder, final=True)", source)


class DownloadFailureTests(unittest.TestCase):
    def setUp(self):
        os.environ["V2_ALLOW_LOCAL_CONTROL"] = "1"
        self.addCleanup(os.environ.pop, "V2_ALLOW_LOCAL_CONTROL", None)
        self.manage = load_manage()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_unreachable_pod_is_logged_and_does_not_raise(self):
        with socket.socket() as sock:  # a port that is certainly closed
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok, saved = self.manage.download_results_guarded(
                f"http://127.0.0.1:{port}", "token", Path(self.tmp.name) / "dest")
        self.assertFalse(ok)
        self.assertEqual(saved, [])
        logged = out.getvalue()
        self.assertIn('"phase": "results_download_failed"', logged)
        self.assertIn("retried after the live link and before exit", logged)

    def test_hash_mismatch_is_caught_by_the_guard(self):
        with patch.object(self.manage, "download_results", side_effect=RuntimeError("Artifact hash mismatch: x")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ok, saved = self.manage.download_results_guarded("http://127.0.0.1:1", "t", Path(self.tmp.name))
        self.assertFalse(ok)
        self.assertIn("results_download_failed", out.getvalue())


if __name__ == "__main__":
    unittest.main()
