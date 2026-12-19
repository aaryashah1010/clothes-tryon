"""Contract tests for ``RealModalApi`` against the INSTALLED modal SDK/CLI.

Unlike ``test_v3_launch.py`` (FakeModalApi), these call the real adapter
methods. Network and process boundaries are mocked at the edge:
``subprocess.run`` (CLI) returns canned ``modal ... --json`` payloads shaped
like modal 1.6.x output, and the SDK's network entry points (``App.run``,
``Function.spawn``, ``Volume.listdir/read_file``, ``FunctionCall.get/cancel``)
are patched. Image/Volume/App objects are REAL SDK objects so signature
drift (``index_url``, ``with_mount_options``, ``environment_name``) fails here.

Nothing here contacts Modal or costs money. Tests skip when ``modal`` is not
importable (e.g. the cpu-torch test venv); run them with the deployment
interpreter: ``.venv-deploy\\Scripts\\python.exe -m unittest experiments.weight_space_v3.test_v3_real_adapter``.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
import unittest
from unittest import mock

from . import cloud_adapter as ca
from .cloud_adapter import RealModalApi, parse_pip_spec

try:
    import modal  # noqa: F401
    import modal.exception
    HAVE_MODAL = True
except Exception:  # noqa: BLE001
    HAVE_MODAL = False

PROFILE, WS, ENV = "gamingsamarth", "gamingsamarth", "main"
PROFILE_LIST = [{"name": "texel", "workspace": "texel", "active": False},
                {"name": PROFILE, "workspace": WS, "active": True}]
ENV_LIST = [{"name": "main", "web_suffix": "", "image_builder_version": None, "active": "True"}]
APP_LIST = [{"app_id": "ap-0QjlfD8kKqxoK7lxHTXKGz", "description": "fynd-tryon-manager", "state": "deployed", "tasks": "0"},
            {"app_id": "ap-oldoldoldoldoldoldoldo", "description": "fynd-tryon-v3-cpu-old", "state": "stopped", "tasks": "0"}]
APP_ID = "ap-V3testV3testV3testV3te"


def cp(argv, rc=0, out="", err=""):
    return subprocess.CompletedProcess(argv, rc, out, err)


class CliRecorder:
    """Replaces subprocess.run; routes by (sub, cmd) and records argv."""

    def __init__(self, responses: dict):
        self.responses, self.calls = responses, []

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        i = argv.index("modal"); key = (argv[i + 1], argv[i + 2])
        r = self.responses.get(key, (1, "", f"no canned response for {key}"))
        rc, out, err = r(argv) if callable(r) else r
        return cp(argv, rc, out, err)


def std_responses(over: dict | None = None):
    base = {("profile", "list"): (0, json.dumps(PROFILE_LIST), ""), ("environment", "list"): (0, json.dumps(ENV_LIST), ""),
            ("app", "list"): (0, json.dumps(APP_LIST), ""), ("app", "stop"): (0, "", ""), ("container", "list"): (0, "[]", "")}
    base.update(over or {}); return base


@contextlib.contextmanager
def clean_env():
    saved = {k: os.environ.get(k) for k in ca.CREDENTIAL_ENV_VARS + ("MODAL_PROFILE", "MODAL_ENVIRONMENT")}
    for k in ca.CREDENTIAL_ENV_VARS:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


class PipSpecTests(unittest.TestCase):
    def test_index_url_becomes_kwarg_not_package(self):
        pkgs, kw = parse_pip_spec(ca.gpu_runtime_recipe()["pip"])
        self.assertEqual(pkgs, ["torch", "torchvision"]); self.assertEqual(kw, {"index_url": "https://download.pytorch.org/whl/cu128"})
        self.assertEqual(parse_pip_spec(["a", "--extra-index-url=https://x", "--pre", "b"]), (["a", "b"], {"extra_index_url": "https://x", "pre": True}))
        self.assertEqual(parse_pip_spec(ca.cpu_analysis_recipe()["pip"]), (["numpy==2.2.6"], {}))

    def test_unknown_or_dangling_option_refused(self):
        with self.assertRaises(ValueError): parse_pip_spec(["--no-deps", "x"])
        with self.assertRaises(ValueError): parse_pip_spec(["x", "--index-url"])
        with self.assertRaises(ValueError): parse_pip_spec(["--index-url", "--pre"])


class SourcePackagingTests(unittest.TestCase):
    def test_runtime_filter_handles_native_and_portable_separators(self):
        for rel in ("weight_space_v3/artifacts/runs/r/operator.log",
                    r"weight_space_v3\artifacts\runs\r\operator.log",
                    "lower_gpu/__pycache__/config.pyc", ".venv-v3/pyvenv.cfg",
                    "weight_space_v3/.runtime/state.json", ".local_runs/log.txt"):
            self.assertTrue(ca.ignore_runtime_source(Path(rel)), rel)
        for rel in ("weight_space_v3/cloud_adapter.py", "lower_gpu/bench_runner.py",
                    "weight_space_v3/experiment_candidate.json"):
            self.assertFalse(ca.ignore_runtime_source(Path(rel)), rel)


class CliBindingTests(unittest.TestCase):
    def setUp(self):
        self._cm = clean_env(); self._cm.__enter__()
        self.api = RealModalApi(PROFILE, ENV, python="C:/py/python.exe")

    def tearDown(self):
        self._cm.__exit__(None, None, None)

    def test_interpreter_and_profile_on_every_call(self):
        for args in (("profile", "list", "--json"), ("app", "list", "--json"), ("app", "stop", "x", "--yes"), ("container", "list", "--json"), ("environment", "list", "--json")):
            argv = self.api.cli_argv(*args)
            self.assertEqual(argv[:4], ["C:/py/python.exe", "-B", "-m", "modal"]); self.assertIn("--profile", argv)
            self.assertEqual(argv[argv.index("--profile") + 1], PROFILE)

    def test_env_flag_only_where_cli_supports_it(self):
        self.assertNotIn("--env", self.api.cli_argv("profile", "current"))
        self.assertNotIn("--env", self.api.cli_argv("profile", "list", "--json"))
        self.assertNotIn("--env", self.api.cli_argv("environment", "list", "--json"))
        for c in (("app", "list"), ("app", "stop", "x", "--yes"), ("container", "list", "--json"), ("volume", "ls", "v", "runs")):
            argv = self.api.cli_argv(*c); self.assertEqual(argv[argv.index("--env") + 1], ENV, c)
        with self.assertRaises(ValueError):
            self.api.cli_argv("secret", "list")  # unregistered -> refused rather than guessed

    def test_default_interpreter_is_running_python_and_env_bound(self):
        api = RealModalApi(PROFILE, "staging")
        self.assertEqual(api.python, sys.executable)
        self.assertEqual(os.environ["MODAL_PROFILE"], PROFILE); self.assertEqual(os.environ["MODAL_ENVIRONMENT"], "staging")

    @unittest.skipUnless(HAVE_MODAL, "modal SDK not installed in this interpreter")
    def test_profile_current_really_rejects_env_flag(self):
        """Reproduces the originally reported failure with the installed CLI (offline: argument parsing only)."""
        p = subprocess.run([sys.executable, "-B", "-m", "modal", "profile", "current", "--profile", PROFILE, "--env", ENV], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0); self.assertIn("--env", p.stderr + p.stdout)
        p = subprocess.run([sys.executable, "-B", "-m", "modal", "profile", "current", "--help"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)


class VerifyWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self._cm = clean_env(); self._cm.__enter__()

    def tearDown(self):
        self._cm.__exit__(None, None, None)

    def test_workspace_from_profile_list_and_environment_checked(self):
        rec = CliRecorder(std_responses())
        with mock.patch.object(subprocess, "run", rec):
            api = RealModalApi(PROFILE, ENV, python="py"); ws = api.verify_workspace(WS)
        self.assertEqual(ws, WS); self.assertEqual(api.verified["environment"], ENV)
        subs = [(c[c.index("modal") + 1], c[c.index("modal") + 2]) for c in rec.calls]
        self.assertEqual(subs, [("profile", "list"), ("environment", "list")])
        self.assertTrue(all("--env" not in c for c in rec.calls))

    def test_profile_label_differing_from_workspace_is_reported_truthfully(self):
        rows = [{"name": PROFILE, "workspace": "someone-else", "active": True}]
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("profile", "list"): (0, json.dumps(rows), "")}))):
            self.assertEqual(RealModalApi(PROFILE, ENV, python="py").verify_workspace(WS), "someone-else")

    def test_unknown_auth_missing_profile_or_env_refused(self):
        bad = [{"name": PROFILE, "workspace": "Unknown (authentication failure)", "active": True}]
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("profile", "list"): (0, json.dumps(bad), "")}))):
            with self.assertRaisesRegex(RuntimeError, "did not authenticate"): RealModalApi(PROFILE, ENV, python="py").verify_workspace(WS)
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses())):
            with self.assertRaisesRegex(RuntimeError, "not configured locally"): RealModalApi("nope", ENV, python="py").verify_workspace(WS)
            with self.assertRaisesRegex(RuntimeError, "environment 'dev' not found"): RealModalApi(PROFILE, "dev", python="py").verify_workspace(WS)
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("profile", "list"): (2, "", "Error: No such option '--env'.")}))):
            with self.assertRaisesRegex(RuntimeError, "No such option"): RealModalApi(PROFILE, ENV, python="py").verify_workspace(WS)

    def test_credential_env_override_refused_before_any_cli_call(self):
        rec = CliRecorder(std_responses())
        with mock.patch.object(subprocess, "run", rec), mock.patch.dict(os.environ, {"MODAL_TOKEN_ID": "ak-x"}):
            with self.assertRaisesRegex(RuntimeError, "MODAL_TOKEN_ID"): RealModalApi(PROFILE, ENV, python="py").verify_workspace(WS)
        self.assertEqual(rec.calls, [])

    def test_ensure_app_absent_uses_real_json_keys(self):
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses())):
            api = RealModalApi(PROFILE, ENV, python="py")
            api.ensure_app_absent("fynd-tryon-v3-cpu-new"); api.ensure_app_absent("fynd-tryon-v3-cpu-old")  # stopped -> fine
            with self.assertRaisesRegex(RuntimeError, "deployed"): api.ensure_app_absent("fynd-tryon-manager")


class FakeCall:
    object_id = "fc-TESTCALL"

    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.cancelled = result, exc, []

    def get(self, timeout=None):
        if self.exc: raise self.exc
        return self.result

    def cancel(self, terminate_containers=False):
        self.cancelled.append(terminate_containers)


class Entry:
    def __init__(self, path): self.path = path


def set_app_id(app_wrapper, app_id):
    """``modal.App`` is a synchronicity wrapper; the id lives on the inner ``_App``."""
    from modal._utils.async_utils import synchronizer
    synchronizer._translate_in(app_wrapper)._app_id = app_id


@unittest.skipUnless(HAVE_MODAL, "modal SDK not installed in this interpreter")
class SdkObjectTests(unittest.TestCase):
    """Real SDK objects; only network entry points are patched."""

    def setUp(self):
        self._cm = clean_env(); self._cm.__enter__()
        self.api = RealModalApi(PROFILE, ENV, python="py")

    def tearDown(self):
        self._cm.__exit__(None, None, None)

    def test_build_image_passes_index_url_kwarg_to_real_pip_install(self):
        import modal
        seen = {}
        orig = modal.Image.pip_install

        def spy(self_, *pkgs, **kw):
            seen["pkgs"], seen["kw"] = pkgs, kw; return orig(self_, *pkgs, **kw)
        with mock.patch.object(modal.Image, "pip_install", spy):
            img = self.api.build_image(ca.gpu_runtime_recipe())
        self.assertIsInstance(img, modal.Image)
        self.assertEqual(seen["pkgs"], ("torch", "torchvision")); self.assertEqual(seen["kw"], {"index_url": "https://download.pytorch.org/whl/cu128"})
        self.assertIsInstance(self.api.build_image(ca.cpu_analysis_recipe()), modal.Image)

    def test_real_sdk_source_walk_excludes_mutable_artifacts(self):
        from modal.mount import _MountDir
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wanted = ["weight_space_v3/cloud_adapter.py", "weight_space_v3/experiment_candidate.json"]
            excluded = ["weight_space_v3/artifacts/runs/r/operator.log",
                        "weight_space_v3/artifacts/operator_state/r.json",
                        "lower_gpu/__pycache__/config.pyc", ".venv-local/pyvenv.cfg"]
            for rel in wanted + excluded:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            seen = {}
            import modal
            original = modal.Image.add_local_dir
            def spy(image, local_path, remote_path, **kw):
                seen.update(kw)
                return original(image, local_path, remote_path, **kw)
            recipe = ca.cpu_analysis_recipe()
            recipe["local_dirs"] = [(str(root), "/app/experiments")]
            with mock.patch.object(modal.Image, "add_local_dir", spy):
                self.api.build_image(recipe)
            self.assertIs(seen["ignore"], ca.ignore_runtime_source)
            mount = _MountDir(local_dir=root, remote_path=PurePosixPath("/app/experiments"),
                              ignore=seen["ignore"], recursive=True)
            uploaded = {str(remote) for _, remote in mount.get_files_to_upload()}
            self.assertEqual(uploaded, {"/app/experiments/" + rel for rel in wanted})

    def test_volume_bound_to_environment_and_models_read_only(self):
        import modal
        from_name_calls, mount_calls = [], []
        orig_from = modal.Volume.from_name; orig_mount = modal.Volume.with_mount_options

        def spy_from(name, **kw):
            from_name_calls.append((name, kw)); return orig_from(name, **kw)

        def spy_mount(self_, **kw):
            mount_calls.append(kw); return orig_mount(self_, **kw)
        with mock.patch.object(modal.Volume, "from_name", staticmethod(spy_from)), mock.patch.object(modal.Volume, "with_mount_options", spy_mount):
            models = self.api.volume(ca.MODELS_VOLUME, create=False, read_only=True)
            results = self.api.volume(ca.RESULTS_VOLUME, create=True)
        self.assertIsInstance(models, modal.Volume); self.assertIsInstance(results, modal.Volume)
        self.assertEqual(from_name_calls, [(ca.MODELS_VOLUME, {"create_if_missing": False, "environment_name": ENV}),
                                           (ca.RESULTS_VOLUME, {"create_if_missing": True, "environment_name": ENV})])
        self.assertEqual(mount_calls, [{"read_only": True}])

    def _spawn(self, plan, call: FakeCall):
        import modal
        entered = {}

        @contextlib.contextmanager
        def fake_run(app_self, *, environment_name=None, **kw):
            entered["environment_name"] = environment_name; set_app_id(app_self, APP_ID)
            entered["open"] = True
            try:
                yield app_self
            finally:
                entered["open"] = False

        spawned = {}

        def fake_spawn(fn_self, *args, **kw):
            spawned["args"] = args; spawned["fn"] = fn_self; return call
        with mock.patch.object(modal.App, "run", fake_run), mock.patch.object(modal.Function, "spawn", fake_spawn):
            image = self.api.build_image(ca.cpu_analysis_recipe())
            vols = {"/models": self.api.volume(ca.MODELS_VOLUME, False, read_only=True), ca.REMOTE_RESULTS: self.api.volume(ca.RESULTS_VOLUME, True)}
            handle = self.api.spawn(plan["app_name"], image, vols, plan, ca.remote_commands(plan))
        return handle, entered, spawned

    def _plan(self, rid="rt1"):
        from .operator import plan
        return plan("stage1_cpu_analysis", run_id=rid, workspace=WS, region="ap-south", gpu=None, cpu=8, memory_gib=32,
                    allocation_timeout_s=600, deadline_s=1500).to_dict()

    def test_spawn_records_ids_binds_env_and_registers_module_level_entry(self):
        import modal
        plan = self._plan(); call = FakeCall(result={"steps": [{"cmd": ["x"], "rc": 0}]})
        handle, entered, spawned = self._spawn(plan, call)
        self.assertIs(handle, call); self.assertEqual(entered["environment_name"], ENV); self.assertTrue(entered["open"])
        self.assertEqual(self.api.created, {"app_name": plan["app_name"], "app_id": APP_ID, "function_call_id": "fc-TESTCALL"})
        self.assertEqual(spawned["args"][0], ca.remote_commands(plan)); self.assertEqual(spawned["args"][2], "rt1")
        self.assertAlmostEqual(spawned["args"][1], 1500 - 60)
        self.assertIsInstance(spawned["fn"], modal.Function)
        from modal._utils.async_utils import synchronizer
        info = synchronizer._translate_in(spawned["fn"])._source_info  # container imports module_name, then getattr(module, function_name)
        self.assertEqual(info.module_name, ca.__name__); self.assertEqual(info.function_name, "v3_stage_entry")
        self.assertFalse(info.is_serialized())
        # host-side poll handle exists and is a real Volume
        self.assertIsInstance(self.api._results_vol, modal.Volume)
        # wait() returns the result and closes the app.run context exactly once
        self.assertEqual(self.api.wait(handle, 10), call.result); self.assertFalse(entered["open"]); self.assertIsNone(self.api._ctx)

    def test_explicit_image_source_disables_implicit_package_upload(self):
        # The implicit entrypoint mount includes non-Python runtime files and
        # bypasses Image.add_local_dir(ignore=...). All source is already in /app.
        from modal._utils.function_utils import FunctionSourceInfo
        with mock.patch.object(FunctionSourceInfo, "get_entrypoint_mount",
                               side_effect=AssertionError("implicit package upload must be disabled")):
            handle, entered, _ = self._spawn(self._plan("explicit-source"), FakeCall(result={"steps": []}))
        self.api.cancel(handle)
        self.assertFalse(entered["open"])

    def test_image_build_failure_retains_created_app_id_for_cleanup(self):
        import modal
        plan = self._plan("failed-build")
        @contextlib.contextmanager
        def failed_run(app, **kw):
            set_app_id(app, APP_ID)
            raise RuntimeError("source changed during image build")
            yield app
        with mock.patch.object(modal.App, "run", failed_run):
            image = self.api.build_image(ca.cpu_analysis_recipe())
            volumes = {"/models": self.api.volume(ca.MODELS_VOLUME, False, read_only=True),
                       ca.REMOTE_RESULTS: self.api.volume(ca.RESULTS_VOLUME, True)}
            with self.assertRaisesRegex(RuntimeError, "source changed"):
                self.api.spawn(plan["app_name"], image, volumes, plan, ca.remote_commands(plan))
        self.assertEqual(self.api.created["app_id"], APP_ID)
        self.assertEqual(self.api.created["app_name"], plan["app_name"])
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses())):
            self.assertEqual(self.api.stop_app(plan["app_name"])["target"], APP_ID)

    def test_started_polls_run_scoped_marker_with_host_listdir(self):
        import modal
        plan = self._plan("rt2"); handle, entered, _ = self._spawn(plan, FakeCall(result={"steps": []}))
        seen = []

        def fake_listdir(vol_self, path, **kw):
            seen.append(path)
            if len(seen) == 1: raise modal.exception.NotFoundError("no such dir")
            if len(seen) == 2: return [Entry("runs/rt2/_other")]
            return [Entry("runs/rt2/_started")]
        with mock.patch.object(modal.Volume, "listdir", fake_listdir), mock.patch.object(modal.Volume, "reload", side_effect=AssertionError("reload is container-only")):
            self.assertFalse(self.api.started(handle)); self.assertFalse(self.api.started(handle)); self.assertTrue(self.api.started(handle))
        self.assertEqual(seen, ["runs/rt2"] * 3)
        self.api.cancel(handle); self.assertEqual(handle.cancelled, [True]); self.assertFalse(entered["open"])

    def test_wait_timeouts_and_finished_marker_fallback(self):
        import modal
        plan = self._plan("rt3")
        handle, _, _ = self._spawn(plan, FakeCall(exc=TimeoutError()))
        self.assertIsNone(self.api.wait(handle, 1))
        fin = {"run_id": "rt3", "steps": [{"cmd": ["x"], "rc": 3}]}

        def fake_read(vol_self, path):
            self.assertEqual(path, "runs/rt3/_finished.json"); yield json.dumps(fin).encode()
        handle, _, _ = self._spawn(plan, FakeCall(exc=modal.exception.FunctionTimeoutError("remote timeout")))
        with mock.patch.object(modal.Volume, "read_file", fake_read):
            self.assertEqual(self.api.wait(handle, 1), fin)
        handle, _, _ = self._spawn(plan, FakeCall(exc=modal.exception.RemoteError("boom")))
        with mock.patch.object(modal.Volume, "read_file", fake_read):
            got = self.api.wait(handle, 1); self.assertEqual(got["steps"], fin["steps"]); self.assertIn("RemoteError", got["host_wait_error"])
        handle, _, _ = self._spawn(plan, FakeCall(exc=modal.exception.RemoteError("boom")))
        with mock.patch.object(modal.Volume, "read_file", side_effect=modal.exception.NotFoundError("x")):
            with self.assertRaises(modal.exception.RemoteError): self.api.wait(handle, 1)

    def test_stop_and_inventory_scoped_to_recorded_app_id(self):
        plan = self._plan("rt4"); handle, entered, _ = self._spawn(plan, FakeCall(result={"steps": []}))
        rows = [{"container_id": "ta-1", "app_id": APP_ID, "app_name": plan["app_name"], "start_time": "x"},
                {"container_id": "ta-2", "app_id": "ap-other", "app_name": "fynd-tryon-manager", "start_time": "x"}]
        rec = CliRecorder(std_responses({("container", "list"): lambda argv: (0, json.dumps(rows if "--app-id" in argv else []), "")}))
        with mock.patch.object(subprocess, "run", rec):
            stop = self.api.stop_app(plan["app_name"]); inv = self.api.list_app_containers(plan["app_name"])
        self.assertFalse(entered["open"])  # app.run context closed before CLI stop
        stop_argv, list_argv = rec.calls
        self.assertEqual(stop_argv[stop_argv.index("stop") + 1], APP_ID); self.assertIn("--yes", stop_argv); self.assertEqual(stop_argv[stop_argv.index("--env") + 1], ENV)
        self.assertTrue(stop["ok"]); self.assertEqual(stop["target"], APP_ID)
        self.assertEqual(list_argv[list_argv.index("--app-id") + 1], APP_ID)
        self.assertEqual(inv, {"ok": True, "count": 1, "rows": [rows[0]], "scope": APP_ID})  # leftover reported, not hidden

    def test_stop_semantics_without_created_app(self):
        api = RealModalApi(PROFILE, ENV, python="py")
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("app", "stop"): (1, "", "No App with name 'fynd-tryon-v3-cpu-x' found in the 'main' environment.")}))):
            s = api.stop_app("fynd-tryon-v3-cpu-x"); self.assertTrue(s["ok"]); self.assertEqual(s["target"], "fynd-tryon-v3-cpu-x")
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("app", "stop"): (1, "", "App is already stopped.")}))):
            self.assertTrue(api.stop_app("fynd-tryon-v3-cpu-x")["ok"])
        api.created["app_id"] = APP_ID
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("app", "stop"): (1, "", "not found")}))):
            self.assertFalse(api.stop_app("fynd-tryon-v3-cpu-x")["ok"])  # created app that cannot be found is NOT ok
        with mock.patch.object(subprocess, "run", CliRecorder(std_responses({("container", "list"): (1, "", "auth error")}))):
            inv = api.list_app_containers("fynd-tryon-v3-cpu-x"); self.assertFalse(inv["ok"]); self.assertIsNone(inv["count"])

    def test_execute_end_to_end_through_real_adapter(self):
        """Whole execute() path with RealModalApi; CLI + SDK network points mocked."""
        import modal
        plan = self._plan("rt5"); result = {"run_id": "rt5", "steps": [{"cmd": ["x"], "rc": 0}], "elapsed_s": 1}
        call = FakeCall(result=result)

        @contextlib.contextmanager
        def fake_run(app_self, *, environment_name=None, **kw):
            set_app_id(app_self, APP_ID); yield app_self
        rec = CliRecorder(std_responses({("container", "list"): lambda argv: (0, "[]", "")}))
        self.api.poll_s = 0.01
        with mock.patch.object(subprocess, "run", rec), mock.patch.object(modal.App, "run", fake_run), \
             mock.patch.object(modal.Function, "spawn", lambda fn_self, *a, **k: call), \
             mock.patch.object(modal.Volume, "listdir", lambda vol_self, path, **k: [Entry("runs/rt5/_started")]):
            out = ca.execute(plan, self.api)
        self.assertEqual(out["outcome"], "ok"); self.assertEqual(out["workspace_verified"], WS)
        self.assertEqual(out["cloud_ids"], {"app_name": plan["app_name"], "app_id": APP_ID, "function_call_id": "fc-TESTCALL"})
        self.assertTrue(out["shutdown"]["ok"]); self.assertEqual(out["shutdown"]["stop"]["target"], APP_ID)
        subs = [(c[c.index("modal") + 1], c[c.index("modal") + 2]) for c in rec.calls]
        self.assertEqual(subs, [("profile", "list"), ("environment", "list"), ("app", "list"), ("app", "stop"), ("container", "list")])
        for c in rec.calls:
            self.assertEqual(c[:4], ["py", "-B", "-m", "modal"]); self.assertIn(PROFILE, c)


if __name__ == "__main__":
    unittest.main()
