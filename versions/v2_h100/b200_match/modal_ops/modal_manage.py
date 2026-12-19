"""V2 b200match Modal operator (H100 only). No default command deploys or starts a GPU.

Adapted from the proven latency_stability/manage.py: app scope
fynd-tryon-v2-b200match-<8 hex>, default profile baseline, defaults for the
documented 'texel' workspace, bundle/BUILD from the b200_match folder, private
state under b200_match/.runtime/modal/. The launch switches themselves live in
cloud_h100.py (pose on_demand, garment-latent cache, noop profile - all three
measured pixel-identical on the 9 Dec H100 run).
"""
from pathlib import Path
import argparse, asyncio, json, os, re, secrets, subprocess, sys, time, uuid

MODAL_DIR = Path(__file__).resolve().parent
ROOT = MODAL_DIR.parent
sys.path.insert(0, str(ROOT))
from config import PROFILES, load_profile  # noqa: E402

PRIVATE = ROOT / ".runtime" / "modal"
APP_PATTERN = r"fynd-tryon-v2-b200match-[0-9a-f]{8}"

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / ".gitignore").write_text("*\n")
    path.write_text(json.dumps(data, indent=2) + "\n")

def configure(args):
    os.environ.update(MODAL_PROFILE=args.modal_profile, MODAL_ENVIRONMENT="main",
                      PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    # Reading the selected local profile never prints or copies its credentials.
    from modal.config import Config, _lookup_workspace
    cfg = Config()
    owner = asyncio.run(_lookup_workspace(cfg.get("server_url"), cfg.get("token_id"), cfg.get("token_secret")))
    if owner.username != args.workspace:
        raise RuntimeError("Authenticated workspace differs from --workspace; refusing cloud calls")

def inventory():
    from modal.client import _Client
    from modal._utils.async_utils import synchronizer
    from modal_proto import api_pb2
    async def read():
        client = await _Client.from_env()
        apps, tasks = await asyncio.gather(
            client._stub.AppList(api_pb2.AppListRequest(environment_name="main")),
            client._stub.TaskList(api_pb2.TaskListRequest(environment_name="main")))
        return ([{"id": a.app_id, "name": a.description} for a in apps.apps
                 if a.state != api_pb2.APP_STATE_STOPPED],
                [{"id": t.task_id, "app_id": t.app_id, "name": t.app_description} for t in tasks.tasks])
    return synchronizer.create_blocking(read)()

def validate_state(state):
    if not re.fullmatch(APP_PATTERN, state["app_name"]):
        raise ValueError("State does not own an H100 V2 b200match app")
    return state["app_name"]

def stop(state, state_path):
    name = validate_state(state)
    import modal
    try:
        control = modal.Dict.from_name(name + "-control", create_if_missing=False)
        control["stop_requested"] = True
        lease = control.get("lease") or {}
        control["lease"] = {**lease, "stop_requested": True}
    except modal.exception.NotFoundError:
        pass
    for _ in range(30):
        apps, tasks = inventory()
        for app in apps:
            if app["name"] == name:
                from modal.client import _Client
                from modal._utils.async_utils import synchronizer
                from modal_proto import api_pb2
                async def stop_id(app_id):
                    client = await _Client.from_env()
                    await client._stub.AppStop(api_pb2.AppStopRequest(app_id=app_id))
                synchronizer.create_blocking(stop_id)(app["id"])
        if not any(t["name"] == name for t in tasks) and not any(a["name"] == name for a in apps):
            state.update(phase="stopped", gpu_shutdown_verified=True, stopped_at=time.time())
            save(state_path, state)
            print("V2 H100 app stopped; zero remaining scoped GPU tasks.")
            return
        time.sleep(2)
    state.update(phase="cleanup_pending", gpu_shutdown_verified=False)
    save(state_path, state)
    raise RuntimeError("Shutdown not yet verified; retain the watchdog and inspect this scoped app")


def wait_for_watchdog(control, name, deadline, call, ready_seconds=180):
    """Allow CPU scheduling time, bounded by the original absolute deadline.

    This never deploys/retries compute. A cancelled, mismatched, expired or
    failed guard must prevent H100 deployment.
    """
    until = min(deadline, time.time() + ready_seconds)
    while time.time() < until:
        lease = control.get("lease") or {}
        if lease.get("app_name") != name or lease.get("deadline") != deadline:
            raise RuntimeError("Watchdog lease scope/deadline mismatch; GPU not deployed")
        if control.get("stop_requested") or lease.get("stop_requested"):
            raise RuntimeError("Run cancelled before watchdog readiness; GPU not deployed")
        if lease.get("armed"):
            return
        try:
            call.get(timeout=0)
        except TimeoutError:
            pass  # Still pending/running; no replacement job is submitted.
        else:
            raise RuntimeError("Watchdog ended before arming; GPU not deployed")
        time.sleep(min(1, max(0, until - time.time())))
    raise RuntimeError("Watchdog did not arm within the readiness deadline; GPU not deployed")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("plan", "prepare", "start", "status", "stop"))
    ap.add_argument("--profile", choices=PROFILES, default="baseline")
    ap.add_argument("--modal-profile", default="texel")
    ap.add_argument("--workspace", default="texel")
    ap.add_argument("--minutes", type=int, choices=range(1,21), default=20)
    ap.add_argument("--approved-usd", type=float)
    ap.add_argument("--state", type=Path)
    ap.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default="default",
                    help="off by default: UNTESTED so far. If set, the model build uses this torch.compile mode "
                         "and the first picture takes longer to compile before the session is usable.")
    ap.add_argument("--fade-default", choices=("0", "80", "150", "250"), default="0",
                    help="page crossfade default; 0 (measured best on 10 Dec) unless overridden")
    args = ap.parse_args()
    if args.action == "plan":
        print(json.dumps({"profile": load_profile(args.profile), "minutes_including_startup": args.minutes,
            "launch_switches": ["--pose-mode on_demand", "--cache-garment-latents", "--noop-pipeline-profile"],
            "compile_mode": args.compile_mode, "fade_default": args.fade_default,
            "compile_mode_note": "untested so far; off (default) unless explicitly requested",
            "page_settings": "fade / jpegmin / inflight / pacing via the link, per session",
            "gpu_started": False, "paid_execution_approved": False,
            "requires": "Fresh quoted cost approval; no automatic retry, second GPU or AI API"}, indent=2));return
    if args.action == "prepare":
        from prepare import prepare
        prepare();return
    if args.action == "start" and (args.approved_usd is None or not 0 < args.approved_usd <= 3):
        ap.error("Start requires the fresh user-approved pre-tax allowance via --approved-usd (at most $3)")
    if args.action in ("status", "stop") and not args.state:
        ap.error("Specify the exact private --state file for this experiment")
    configure(args)
    if args.action in ("status", "stop"):
        state = json.loads(args.state.read_text())
        name = validate_state(state)
        if state["workspace"] != args.workspace: raise ValueError("Wrong workspace for this state")
        if args.action == "stop": stop(state, args.state)
        else:
            apps, tasks = inventory()
            print(json.dumps({"app_name": name, "phase": state["phase"], "deadline": state["deadline"],
                "scoped_apps": [a for a in apps if a["name"] in (name, name + "-watch")],
                "gpu_tasks": [t for t in tasks if t["name"] == name]}, indent=2))
        return
    import modal
    build = json.loads((ROOT / "BUILD.json").read_text())
    bundle = Path(build["bundle"]).resolve()
    if not bundle.is_relative_to((ROOT / "bundle").resolve()): raise ValueError("Invalid bundle path")
    import hashlib
    for rel, expected in build["source_sha256"].items():
        p = (ROOT / rel).resolve()
        if not p.is_relative_to(ROOT) or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError("V2 source changed after the build; prepare it again")
    for rel, expected in build["sha256"].items():
        p = (bundle / rel).resolve()
        if not p.is_relative_to(bundle) or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Prepared V2 bundle changed; prepare it again")
    apps, tasks = inventory()
    if any(t["name"].startswith("fynd-tryon-v2-") for t in tasks):
        raise RuntimeError("Another V2 run exists; stop/verify it before another paid run")
    modal.Volume.from_name("fynd-tryon-models", create_if_missing=False).hydrate()
    name = "fynd-tryon-v2-b200match-" + uuid.uuid4().hex[:8]
    token = secrets.token_urlsafe(32)
    deadline = time.time() + args.minutes * 60
    path = PRIVATE / name / "state.json"
    state = {"app_name": name, "workspace": args.workspace, "profile": args.profile,
        "deadline": deadline, "approved_usd": args.approved_usd, "phase": "arming_watchdog",
        "compile_mode": args.compile_mode}
    save(path, state)
    print("Private state:", path)
    env = dict(os.environ, V2_APP_NAME=name, V2_H100_PROFILE=args.profile,
        V2_BUNDLE_PATH=str(bundle), V2_CLOUD_APPROVED="1", V2_VIEWER_TOKEN=token,
        V2_COMPILE_MODE=args.compile_mode, V2_FADE_DEFAULT=args.fade_default)
    control = modal.Dict.from_name(name + "-control", create_if_missing=True)
    control["lease"] = {"app_name": name, "deadline": deadline, "armed": False}
    def deploy(file):
        # No shell interpolation; stdout never contains viewer credentials.
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(MODAL_DIR / file)],
                       env=env, check=True, timeout=max(1, deadline - time.time()))
    try:
        deploy("cloud_watch.py")
        call = modal.Function.from_name(name + "-watch", "guard").spawn(deadline)
        state["watchdog_call_id"] = call.object_id
        save(path, state)
        wait_for_watchdog(control, name, deadline, call)
        # A local backup is armed before the GPU deployment; on Windows it has no visible console.
        with (path.parent / "deadline-local.log").open("ab") as log:
            kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
            backup = subprocess.Popen([sys.executable, "-B", str(MODAL_DIR / "deadline_local.py"),
                "--state", str(path), "--modal-profile", args.modal_profile, "--workspace", args.workspace],
                stdout=log, stderr=log, **kwargs)
        state["local_backup_pid"] = backup.pid
        state["phase"] = "deploying_gpu";save(path, state)
        deploy("cloud_h100.py")
        if time.time() >= deadline: raise RuntimeError("Time window ended during deployment")
        fn = modal.Function.from_name(name, "live")
        fn.update_autoscaler(min_containers=1, max_containers=1, buffer_containers=0)
        host = fn.get_web_url()
        if not host: raise RuntimeError("No H100 endpoint returned")
        link = host.rstrip("/") + "/share.html?bench=1#t=" + token
        (path.parent / "PRIVATE_LINK.txt").write_text(link + "\n")
        state.update(phase="active", host=host)
        save(path, state)
        print("H100 window active. Same phone/laptop link is saved in", path.parent / "PRIVATE_LINK.txt")
        print("Deadline epoch:", deadline)
    except BaseException:
        stop(state, path)
        raise

if __name__ == "__main__": main()
