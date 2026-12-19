"""V3 cloud adapter with dependency-injected Modal API.

``execute(plan, api, ...)`` is the ONLY code path that creates cloud
resources, and it only ever receives an ``api`` object. ``RealModalApi`` wraps
the installed SDK (imported lazily) and the ``modal`` CLI run through the
*selected interpreter* (``sys.executable -m modal``); every CLI call is bound
to ``--profile`` and, only for commands that accept it, ``--env``. The
authenticated workspace is read from ``modal profile list --json`` (a network
lookup per profile), not from the profile label. ``FakeModalApi`` (in tests)
exercises the identical control flow offline.

Remote layout: project copied to /app (PYTHONPATH=/app), models volume at
/models (mounted read-only), V3 results volume at /results/v3
(V3_RESULTS_ROOT). Startup/completion markers are run-scoped and committed
immediately: ``runs/<run_id>/_started`` and ``runs/<run_id>/_finished.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import FLUXRT_REVISION

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REMOTE_ROOT = "/app"
REMOTE_RESULTS = "/results/v3"
MODELS_VOLUME = "fynd-tryon-models"
RESULTS_VOLUME = "fynd-tryon-v3-results"
APP_PREFIX = "fynd-tryon-v3-"
# Second V3 experiment (measured depth pruning). One GPU session end to end.
DEPTH_STAGE = "stage3_depth_h100"
# Third V3 experiment (WSP SwiGLU width edit, Claude session as programmer).
WSP_STAGE = "stage4_wsp_width_h100"
# Short feasibility check: observations and reversible photo edits only.
WSP_PREVIEW_STAGE = "stage4_wsp_preview_h100"

# Environment variables that make the SDK ignore the selected profile's credentials.
CREDENTIAL_ENV_VARS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_OAUTH_REFRESH_TOKEN",
                       "MODAL_OAUTH_CLIENT_ID", "MODAL_OAUTH_CLIENT_SECRET", "MODAL_OAUTH_JWT_KEY")
# modal 1.6.x CLI: which subcommands accept ``--env``. Verified with ``--help``; unknown commands are refused.
ENV_FLAG_COMMANDS = {("app", "list"), ("app", "stop"), ("container", "list"), ("volume", "ls"), ("volume", "list")}
NO_ENV_FLAG_COMMANDS = {("profile", "current"), ("profile", "list"), ("environment", "list")}
PIP_FLAG_KW = {"--index-url": "index_url", "--extra-index-url": "extra_index_url", "--find-links": "find_links"}


# ---------------- image recipes (pure data; api builds them) ----------------
def cpu_analysis_recipe() -> dict:
    """Minimal Stage-1 image: python + numpy only. No torch, no FluxRT."""
    return {"name": "v3-cpu-analysis", "python": "3.12", "apt": [], "pip": ["numpy==2.2.6"],
            "run_commands": [], "env": {"PYTHONUNBUFFERED": "1", "PYTHONPATH": REMOTE_ROOT, "V3_RESULTS_ROOT": REMOTE_RESULTS},
            "local_dirs": [(str(PROJECT / "experiments"), f"{REMOTE_ROOT}/experiments")]}


def gpu_runtime_recipe() -> dict:
    """Stage-2 image: same FluxRT pin and system packages as the inherited V2
    trial image (recipe copied as data; the historical module is NOT imported)."""
    return {"name": "v3-gpu-runtime", "python": "3.12",
            "apt": ["git", "wget", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2"],
            "pip": ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"],
            "run_commands": ["git clone -q https://github.com/tensorforger/FluxRT /opt/FluxRT",
                             f"cd /opt/FluxRT && git checkout -q {FLUXRT_REVISION} && pip install -q -r requirements.txt && pip install -q -e .",
                             # FluxRT's requirements leave diffusers/transformers unpinned; pin the
                             # versions recorded in the validated Nov 22-26 B200/H100 images so a
                             # later image build cannot silently change the loader/model code.
                             "pip install -q numpy==2.2.6 safetensors pillow diffusers==0.43.0 transformers==5.23.0"],
            "env": {"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONPATH": f"{REMOTE_ROOT}:/opt/FluxRT/src", "FLUXRT_DIR": "/opt/FluxRT",
                    "V3_RESULTS_ROOT": REMOTE_RESULTS, "TORCHINDUCTOR_CACHE_DIR": f"{REMOTE_RESULTS}/inductor_cache",
                    "LOWER_GPU_FIXTURES": f"{REMOTE_ROOT}/bench_fixtures"},
            "local_dirs": [(str(PROJECT / "experiments"), f"{REMOTE_ROOT}/experiments"),
                           (str(PROJECT / "cloud_modal"), f"{REMOTE_ROOT}/cloud_modal"),
                           (str(PROJECT / "server"), f"{REMOTE_ROOT}/server_ro"),
                           # depth-prune experiment fixtures (calibration + held-out validation)
                           (str(PROJECT / "bench_fixtures_depth"), f"{REMOTE_ROOT}/bench_fixtures_depth"),
                           # WSP width experiment fixtures (development + final, split by person)
                           (str(PROJECT / "bench_fixtures_wsp"), f"{REMOTE_ROOT}/bench_fixtures_wsp")],
            "local_files": [(str(PROJECT / "site/public/garments/tee-doodle-yellow.png"), f"{REMOTE_ROOT}/bench_fixtures/garments/tee-doodle-yellow.png"),
                            (str(PROJECT / "site/public/garments/blazer-sage.png"), f"{REMOTE_ROOT}/bench_fixtures/garments/blazer-sage.png"),
                            (str(PROJECT / "people/cropped/person1_plaid_shirt.png"), f"{REMOTE_ROOT}/bench_fixtures/people/person1_plaid_shirt.png"),
                            (str(PROJECT / "people/cropped/img1.png"), f"{REMOTE_ROOT}/bench_fixtures/people/img1.png")]}


def recipe_for(stage: str) -> dict:
    return cpu_analysis_recipe() if stage.startswith("stage1") else gpu_runtime_recipe()


def validate_recipe_locally(recipe: dict) -> list:
    """Resolve every local path the recipe references; return missing ones."""
    missing = [src for src, _ in recipe.get("local_dirs", []) if not Path(src).is_dir()]
    missing += [src for src, _ in recipe.get("local_files", []) if not Path(src).is_file()]
    return missing


def parse_pip_spec(tokens: list) -> tuple:
    """Split a recipe pip list into (packages, Image.pip_install kwargs).
    ``--index-url URL`` / ``--index-url=URL`` / ``--extra-index-url`` / ``--find-links`` / ``--pre``
    become keyword arguments; any other option is refused instead of being passed as a package."""
    pkgs, kw = [], {}
    it = iter(tokens)
    for tok in it:
        if tok == "--pre":
            kw["pre"] = True
        elif tok.startswith("-"):
            flag, _, val = tok.partition("=")
            if flag not in PIP_FLAG_KW:
                raise ValueError(f"unsupported pip option in recipe: {tok!r}")
            val = val or next(it, "")
            if not val or val.startswith("-"):
                raise ValueError(f"pip option {flag} requires a value")
            kw[PIP_FLAG_KW[flag]] = val
        else:
            pkgs.append(tok)
    return pkgs, kw


def ignore_runtime_source(path: Path) -> bool:
    """Exclude mutable run output and local caches from source image uploads.

    Modal invokes this with relative native paths. Normalize both separators
    explicitly so Windows runtime artifacts cannot enter the immutable image.
    """
    parts = Path(str(path).replace(chr(92), "/")).parts
    return any(part in {"artifacts", "__pycache__", ".runtime", ".local_runs"}
               or part.startswith(".venv") for part in parts)


# ---------------- remote commands ----------------
def remote_commands(plan: dict) -> list:
    """Exact ordered commands executed inside the container. Paths are under
    REMOTE_RESULTS so analysis/runner confine() accepts them via V3_RESULTS_ROOT."""
    rid = plan["run_id"]; out = f"{REMOTE_RESULTS}/runs/{rid}"
    cfg_c = f"{REMOTE_ROOT}/experiments/weight_space_v3/experiment_candidate.json"
    cfg_b = f"{REMOTE_ROOT}/experiments/weight_space_v3/experiment.json"
    if plan["stage"] == DEPTH_STAGE:
        return depth_remote_commands(plan)
    if plan["stage"] == WSP_PREVIEW_STAGE:
        return wsp_remote_commands(plan)[:1]  # no checkpoint build or full benchmark
    if plan["stage"] == WSP_STAGE:
        return wsp_remote_commands(plan)
    if plan["stage"] == "stage1_cpu_analysis":
        lim = plan["limits"]
        return [["python", "-m", "experiments.weight_space_v3.analysis", "--config", cfg_c, "--models-root", "/models",
                 "--output", f"{out}/stage1", "--max-tensors", str(lim["max_tensors"]), "--max-elements", str(lim["max_elements"]),
                 "--max-seconds-total", str(lim["max_seconds_total"]), "--max-seconds-per-tensor", str(lim["max_seconds_per_tensor"])]]
    return [["python", "-m", "experiments.weight_space_v3.runner", "--config", cfg_b, "--models-root", "/models", "--output", f"{out}/stage2/baseline"],
            ["python", "-m", "experiments.weight_space_v3.runner", "--config", cfg_c, "--models-root", "/models", "--output", f"{out}/stage2/candidate",
             "--derivative", f"{out}/stage1/derivative"],
            ["python", "-m", "experiments.weight_space_v3.manage", "report", "--baseline", f"{out}/stage2/baseline/bench_report.json",
             "--candidate", f"{out}/stage2/candidate/bench_report.json", "--out", f"{out}/stage2/paired_report.json"]]


def depth_remote_commands(plan: dict) -> list:
    """Depth-prune experiment: measure -> build -> baseline bench -> candidate
    bench -> paired report, all inside ONE GPU session.

    Each bench is its own process. The candidate bench points ``--models-root``
    at the compact model root written by ``build``, so the full checkpoint is
    never loaded in that process: the measured load peak is therefore evidence
    that the smaller model fits on its own, not an assertion.
    """
    rid = plan["run_id"]
    out = f"{REMOTE_RESULTS}/runs/{rid}/depth"
    pkg = "experiments.weight_space_v3.depth_runner"
    base_cfg = f"{REMOTE_ROOT}/experiments/weight_space_v3/depth_experiment.json"
    cand_cfg = f"{REMOTE_ROOT}/experiments/weight_space_v3/depth_experiment_candidate.json"
    cand_models = f"{out}/build/candidate_models"
    return [
        ["python", "-m", pkg, "measure", "--config", base_cfg, "--models-root", "/models", "--output", f"{out}/measure"],
        ["python", "-m", pkg, "build", "--config", base_cfg, "--models-root", "/models",
         "--decision", f"{out}/measure/decision.json", "--output", f"{out}/build"],
        ["python", "-m", pkg, "bench", "--config", base_cfg, "--label", "baseline",
         "--models-root", "/models", "--output", f"{out}/bench_baseline"],
        ["python", "-m", pkg, "bench", "--config", cand_cfg, "--label", "candidate",
         "--models-root", cand_models, "--output", f"{out}/bench_candidate"],
        ["python", "-m", pkg, "report", "--config", base_cfg,
         "--baseline", f"{out}/bench_baseline/bench_report.json",
         "--candidate", f"{out}/bench_candidate/bench_report.json",
         "--decision", f"{out}/measure/decision.json", "--output", f"{out}/report"],
    ]


def wsp_remote_commands(plan: dict) -> list:
    """WSP width experiment: interactive session -> build -> baseline bench ->
    candidate bench -> report, inside ONE GPU session.

    The session step blocks on programmer requests written to the results
    volume (``runs/<id>/wsp/requests``) and exits 0 only after a screened spec
    is frozen; 3 (rejected) or 5 (pause/session timeout) stop the chain, so
    nothing is built or benchmarked without a frozen, screened spec.
    """
    rid = plan["run_id"]
    out = f"{REMOTE_RESULTS}/runs/{rid}"
    pkg = "experiments.weight_space_v3.wsp_runner"
    cfg = f"{REMOTE_ROOT}/experiments/weight_space_v3/wsp_experiment.json"
    session_s = str(int((plan.get("limits") or {}).get("session_s", 3000)))
    frozen = f"{out}/wsp/frozen_spec.json"
    return [
        ["python", "-m", pkg, "session", "--config", cfg, "--models-root", "/models", "--output", f"{out}/wsp",
         "--session-s", session_s],
        ["python", "-m", pkg, "build", "--config", cfg, "--models-root", "/models", "--frozen", frozen,
         "--output", f"{out}/wsp_build"],
        ["python", "-m", pkg, "bench", "--config", cfg, "--label", "baseline", "--models-root", "/models",
         "--output", f"{out}/wsp_bench_baseline"],
        ["python", "-m", pkg, "bench", "--config", cfg, "--label", "candidate",
         "--models-root", f"{out}/wsp_build/candidate_models", "--output", f"{out}/wsp_bench_candidate"],
        ["python", "-m", pkg, "report", "--config", cfg, "--frozen", frozen,
         "--baseline", f"{out}/wsp_bench_baseline/bench_report.json",
         "--candidate", f"{out}/wsp_bench_candidate/bench_report.json", "--output", f"{out}/wsp_report"],
    ]


def run_markers(run_id: str) -> dict:
    """Volume-relative marker paths for one run (what the host polls for)."""
    return {"dir": f"runs/{run_id}", "started": f"runs/{run_id}/_started", "finished": f"runs/{run_id}/_finished.json"}


def remote_entry(commands: list, deadline_s: float, results_commit=lambda: None, run_id: str = "_unscoped") -> dict:
    """Runs INSIDE the container: sequential commands, stop on first failure.
    Writes + commits a run-scoped ``_started`` marker BEFORE the first step so
    the host can tell allocation from runtime, commits the results volume after
    every step, and writes + commits ``_finished.json`` at the end. Pure stdlib."""
    start = time.time()
    steps = []
    m = run_markers(run_id)
    try:
        (Path(REMOTE_RESULTS) / m["dir"]).mkdir(parents=True, exist_ok=True)
        (Path(REMOTE_RESULTS) / m["started"]).write_text(str(start), encoding="utf-8")
    except Exception:
        pass
    try:
        results_commit()
    except Exception:
        pass
    for cmd in commands:
        remaining = deadline_s - (time.time() - start)
        if remaining <= 5:
            steps.append({"cmd": cmd, "rc": None, "error": "remote deadline reached before step"}); break
        try:
            p = subprocess.run(cmd, cwd=REMOTE_ROOT, capture_output=True, text=True, timeout=remaining)
            steps.append({"cmd": cmd, "rc": p.returncode, "stdout_tail": p.stdout[-3000:], "stderr_tail": p.stderr[-3000:]})
        except subprocess.TimeoutExpired:
            steps.append({"cmd": cmd, "rc": None, "error": "remote deadline: step killed"}); break
        finally:
            results_commit()
        if steps[-1]["rc"] not in (0,):
            break
    result = {"run_id": run_id, "steps": steps, "elapsed_s": round(time.time() - start, 1)}
    try:
        (Path(REMOTE_RESULTS) / m["finished"]).write_text(json.dumps(result), encoding="utf-8")
        results_commit()
    except Exception:
        pass
    return result


def v3_stage_entry(commands: list, deadline_s: float, run_id: str) -> dict:
    """Module-level remote function body (Modal imports it by module + name in
    the container; it is registered on an App at spawn time, never at import)."""
    import modal
    vol = modal.Volume.from_name(RESULTS_VOLUME)
    return remote_entry(commands, deadline_s, results_commit=vol.commit, run_id=run_id)


def classify(result: dict) -> str:
    if not result.get("steps"):
        return "error"
    last = result["steps"][-1]
    if last.get("rc") is None:
        return "deadline"
    rc = last["rc"]
    if rc == 0:
        return "ok"
    if rc == 3:
        return "rejected"
    if rc == 4:
        return "budget_exceeded"
    if rc == 5:
        return "session_timeout"
    return "error"


# ---------------- api protocol ----------------
class ModalApiProtocol:
    """Methods the adapter needs. RealModalApi and FakeModalApi implement these.
    ``created`` (dict) records the actual cloud identifiers once spawn ran."""

    created: dict = {}

    def verify_workspace(self, expected: str) -> str: ...
    def ensure_app_absent(self, app_name: str) -> None: ...
    def build_image(self, recipe: dict): ...
    def volume(self, name: str, create: bool, read_only: bool = False): ...
    def spawn(self, app_name, image, volumes, plan: dict, commands: list): ...
    def wait(self, handle, timeout_s: float): ...
    def started(self, handle) -> bool: ...
    def cancel(self, handle) -> None: ...
    def stop_app(self, app_name: str) -> dict: ...
    def list_app_containers(self, app_name: str) -> dict: ...


def execute(plan: dict, api, *, log=print) -> dict:
    """Full bounded run. Returns a result dict; never raises past cleanup."""
    app = plan["app_name"]
    if not app.startswith(APP_PREFIX):
        raise ValueError("non-v3 app name refused")
    out = {"app": app, "plan": plan, "cloud_called": True}
    ws = api.verify_workspace(plan["workspace"])
    if ws != plan["workspace"]:
        raise RuntimeError(f"authenticated workspace {ws!r} != planned {plan['workspace']!r}; refusing to start")
    out["workspace_verified"] = ws
    out["environment"] = plan.get("environment")
    api.ensure_app_absent(app)
    recipe = recipe_for(plan["stage"])
    missing = validate_recipe_locally(recipe)
    if missing:
        raise FileNotFoundError(f"image recipe references missing local paths: {missing}")
    image = api.build_image(recipe)
    volumes = {"/models": api.volume(MODELS_VOLUME, create=False, read_only=True),
               REMOTE_RESULTS: api.volume(RESULTS_VOLUME, create=True)}
    commands = remote_commands(plan)
    out["remote_commands"] = commands
    out["markers"] = run_markers(plan["run_id"])
    handle = None
    t0 = time.monotonic()
    try:
        handle = api.spawn(app, image, volumes, plan, commands)
        out["cloud_ids"] = dict(getattr(api, "created", {}) or {})
        # allocation watchdog: container must commit its run-scoped started marker within allocation_timeout_s
        while not api.started(handle):
            if time.monotonic() - t0 > plan["allocation_timeout_s"]:
                api.cancel(handle); out["outcome"] = "allocation_timeout"; break
            if time.monotonic() - t0 > plan["deadline_s"]:
                api.cancel(handle); out["outcome"] = "deadline"; break
            time.sleep(api.poll_s if hasattr(api, "poll_s") else 5)
        if "outcome" not in out:
            remaining = plan["deadline_s"] - (time.monotonic() - t0)
            result = api.wait(handle, timeout_s=max(1, remaining))
            if result is None:
                api.cancel(handle); out["outcome"] = "deadline"
            else:
                out["result"] = result; out["outcome"] = classify(result)
    except Exception as e:  # noqa: BLE001
        out["outcome"] = "error"; out["error"] = repr(e)
        if handle is not None:
            try:
                api.cancel(handle)
            except Exception as e2:  # noqa: BLE001
                out["cancel_error"] = repr(e2)
    finally:
        stop = api.stop_app(app)
        inv = api.list_app_containers(app)
        out["cloud_ids"] = dict(getattr(api, "created", {}) or {})
        out["shutdown"] = {"stop": stop, "inventory": inv,
                           "ok": bool(stop.get("ok")) and inv.get("ok") is True and inv.get("count") == 0}
        if not out["shutdown"]["ok"]:
            out["shutdown"]["warning"] = "CLEANUP NOT VERIFIED: check `modal container list` manually"
    out["elapsed_s"] = round(time.monotonic() - t0, 1)
    return out


# ---------------- real api ----------------
class RealModalApi:
    """Wraps the installed SDK + CLI. CLI calls run as ``<python> -B -m modal ...``
    with ``<python>`` = the interpreter running this operator (or ``python=``),
    always ``--profile <profile>`` and ``--env <environment>`` only where supported.
    SDK calls get the environment explicitly (``environment_name=``) and via
    ``MODAL_ENVIRONMENT``/``MODAL_PROFILE`` for anything that reads config."""

    poll_s = 5

    def __init__(self, profile: str, environment: str = "main", python: str | None = None):
        self.profile, self.environment = profile, environment
        self.python = python or sys.executable
        os.environ["MODAL_PROFILE"] = profile
        os.environ["MODAL_ENVIRONMENT"] = environment
        os.environ.setdefault("PYTHONUTF8", "1")
        self.created = {"app_name": None, "app_id": None, "function_call_id": None}
        self.verified = None
        self._app = self._ctx = self._results_vol = None
        self._run_id = None

    # ----- CLI plumbing -----
    def cli_argv(self, *args) -> list:
        cmd = tuple(args[:2])
        if cmd in NO_ENV_FLAG_COMMANDS:
            env = []
        elif cmd in ENV_FLAG_COMMANDS:
            env = ["--env", self.environment]
        else:
            raise ValueError(f"modal CLI command {cmd} not registered in ENV_FLAG_COMMANDS/NO_ENV_FLAG_COMMANDS")
        return [self.python, "-B", "-m", "modal", *args, "--profile", self.profile, *env]

    def _cli(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run(self.cli_argv(*args), capture_output=True, text=True, encoding="utf-8", errors="replace")

    @staticmethod
    def _json(p: subprocess.CompletedProcess, what: str):
        if p.returncode != 0:
            raise RuntimeError(f"{what} failed (rc={p.returncode}): {((p.stderr or '') + (p.stdout or ''))[-400:]}")
        try:
            return json.loads(p.stdout or "null")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{what}: non-JSON stdout: {(p.stdout or '')[-300:]}") from e

    # ----- identity -----
    def verify_workspace(self, expected: str) -> str:
        """Return the workspace the selected profile actually authenticates to
        (``modal profile list --json`` performs a real lookup per profile) and
        check that the bound environment exists in that workspace."""
        leaked = [v for v in CREDENTIAL_ENV_VARS if os.environ.get(v)]
        if leaked:
            raise RuntimeError(f"credential env vars {leaked} would override profile {self.profile!r}; unset them first")
        rows = self._json(self._cli("profile", "list", "--json"), "modal profile list")
        row = next((r for r in rows or [] if r.get("name") == self.profile), None)
        if row is None:
            raise RuntimeError(f"profile {self.profile!r} is not configured locally (profiles: {[r.get('name') for r in rows or []]})")
        ws = str(row.get("workspace") or "")
        if not ws or ws.startswith("Unknown"):
            raise RuntimeError(f"profile {self.profile!r} did not authenticate: {ws or 'no workspace returned'}")
        envs = self._json(self._cli("environment", "list", "--json"), "modal environment list")
        names = [e.get("name") for e in envs or []]
        if self.environment not in names:
            raise RuntimeError(f"environment {self.environment!r} not found in workspace {ws!r} (have {names})")
        self.verified = {"profile": self.profile, "workspace": ws, "environment": self.environment, "python": self.python}
        return ws

    def ensure_app_absent(self, app_name: str) -> None:
        rows = self._json(self._cli("app", "list", "--json"), "modal app list")
        for row in rows or []:
            name = row.get("description", row.get("Description", row.get("name")))
            state = str(row.get("state", row.get("State", ""))).lower()
            if name == app_name and state and state != "stopped":
                raise RuntimeError(f"app {app_name} already exists in state {state!r} ({row.get('app_id')}); refusing to reuse/overwrite")

    # ----- resources -----
    def build_image(self, recipe: dict):
        import modal
        img = modal.Image.debian_slim(python_version=recipe["python"])
        if recipe["apt"]:
            img = img.apt_install(*recipe["apt"])
        pkgs, pip_kw = parse_pip_spec(recipe["pip"])
        if pkgs:
            img = img.pip_install(*pkgs, **pip_kw)
        for c in recipe["run_commands"]:
            img = img.run_commands(c)
        img = img.env(recipe["env"])
        for src, dst in recipe.get("local_files", []):
            img = img.add_local_file(src, dst, copy=True)
        for src, dst in recipe.get("local_dirs", []):
            img = img.add_local_dir(src, dst, copy=True, ignore=ignore_runtime_source)
        return img

    def volume(self, name: str, create: bool, read_only: bool = False):
        import modal
        vol = modal.Volume.from_name(name, create_if_missing=create, environment_name=self.environment)
        return vol.with_mount_options(read_only=True) if read_only else vol

    def spawn(self, app_name, image, volumes, plan, commands):
        import modal
        self._run_id = plan["run_id"]
        self._app = modal.App(app_name)
        kw = dict(image=image, volumes=volumes, region=plan["region"], timeout=int(plan["deadline_s"]),
                  cpu=plan["cpu"], memory=int(plan["memory_gib"] * 1024), max_containers=1, retries=0, scaledown_window=30,
                  include_source=False)  # source is already copied into the image with the runtime-artifact filter
        if plan.get("gpu"):
            kw["gpu"] = plan["gpu"]
        fn = self._app.function(**kw)(v3_stage_entry)
        self._ctx = self._app.run(environment_name=self.environment)
        try:
            self._ctx.__enter__()
        finally:
            # App creation precedes image packaging. Preserve the ID even if
            # __enter__ raises, so failed builds can be cleaned up by ID.
            self.created.update(app_name=app_name, app_id=self._app.app_id)
        # separate host-side handle (not the read-only mount) used only for listdir/read_file polling
        self._results_vol = modal.Volume.from_name(RESULTS_VOLUME, environment_name=self.environment)
        handle = fn.spawn(commands, float(plan["deadline_s"]) - 60, plan["run_id"])
        self.created["function_call_id"] = getattr(handle, "object_id", None)
        return handle

    # ----- progress -----
    def started(self, handle) -> bool:
        """Host-side: list the run's marker directory (``Volume.listdir`` works
        outside containers and sees committed state only). No ``reload()``."""
        m = run_markers(self._run_id or "_unscoped")
        try:
            return any(e.path.rstrip("/").endswith(m["started"]) for e in self._results_vol.listdir(m["dir"]))
        except Exception:
            return False

    def _read_finished_marker(self):
        m = run_markers(self._run_id or "_unscoped")
        try:
            data = b"".join(self._results_vol.read_file(m["finished"]))
            return json.loads(data.decode("utf-8"))
        except Exception:
            return None

    def wait(self, handle, timeout_s: float):
        import modal.exception
        try:
            return handle.get(timeout=timeout_s)
        except TimeoutError:  # builtin: poll timeout without a result
            return None
        except modal.exception.FunctionTimeoutError:  # server-side function timeout == remote deadline
            return self._read_finished_marker()
        except modal.exception.Error as e:
            fin = self._read_finished_marker()
            if fin is not None:
                fin["host_wait_error"] = repr(e)
                return fin
            raise
        finally:
            self._close_ctx()

    def cancel(self, handle) -> None:
        try:
            handle.cancel(terminate_containers=True)
        finally:
            self._close_ctx()

    def _close_ctx(self):
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass

    # ----- cleanup -----
    def stop_app(self, app_name: str) -> dict:
        """Stop by the recorded app ID when we created one (ephemeral apps are
        not resolvable by name once their ``app.run`` context closed); fall back
        to the name otherwise. 'already stopped' counts as stopped."""
        self._close_ctx()
        target = self.created.get("app_id") or app_name
        p = self._cli("app", "stop", target, "--yes")
        text = ((p.stderr or "") + (p.stdout or "")).lower()
        ok = p.returncode == 0 or "already stopped" in text
        absent = "not found" in text or "no app with name" in text
        if p.returncode != 0 and absent and not self.created.get("app_id"):
            ok = True  # nothing was ever created under that name
        return {"rc": p.returncode, "ok": ok, "target": target, "stderr_tail": (p.stderr or "")[-300:]}

    def list_app_containers(self, app_name: str) -> dict:
        args = ["container", "list", "--json"]
        if self.created.get("app_id"):
            args += ["--app-id", self.created["app_id"]]
        p = self._cli(*args)
        if p.returncode != 0:
            return {"ok": False, "error": ((p.stderr or "") + (p.stdout or ""))[-300:], "count": None}
        try:
            rows = json.loads(p.stdout or "[]") or []
        except json.JSONDecodeError:
            return {"ok": False, "error": f"non-JSON container list: {(p.stdout or '')[-200:]}", "count": None}
        app_id = self.created.get("app_id")
        mine = [r for r in rows if (app_id and r.get("app_id") == app_id) or r.get("app_name") == app_name]
        return {"ok": True, "count": len(mine), "rows": mine, "scope": app_id or app_name}
