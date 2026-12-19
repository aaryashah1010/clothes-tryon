"""Prepare/start/check/stop an already cost-approved isolated full test.

``prepare`` is local only. ``start`` costs money; requires cost approval in chat.
All credentials stay in ignored local state and Modal secrets, never stdout.
Defaults to gamingsamarth and one B200. Any smaller-GPU run is a separate
explicit selection, with a fresh app/run ID and fresh quoted-cost approval.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
import uuid
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "benchmarks/full-lower-gpu-gamingsamarth-current.json"
sys.path.insert(0, str(ROOT))


def local_plan(gpu="B200", minutes=45, allocation_seconds=1200, webcam_only=False):
    paths = [*sorted((ROOT / "experiments/lower_gpu").glob("*.py")),
             ROOT / "cloud_modal/lower_gpu_trial.py", ROOT / "cloud_modal/lower_gpu_full_trial.py",
             ROOT / "cloud_modal/mpeg_trial_core.py", ROOT / "cloud_modal/launch_live.py",
             ROOT / "server/live_server.py", ROOT / "server/tryon_server.py",
             ROOT / "site/dist-share/share.html"]
    return {"status": "prepared_only", "gpu_requested": False,
            "region": "ap-south", "first_gpu": gpu, "fallback_gpu": None,
            "first_allocation_limit_seconds": allocation_seconds, "selected_gpu_window_seconds": minutes * 60,
            "one_gpu_at_a_time": True, "automatic_shutdown": True,
            "photo_modes": [] if webcam_only else ["gpu_resident", "cpu_offload", "cpu_offload_cached"],
            "webcam_only": webcam_only, "gpu_request": "H100!" if gpu == "H100" else gpu,
            "photo_max_seconds_each": 600, "reserve_for_webcam_seconds": 900,
            "quality": {"width": 768, "height": 432, "steps": 2, "reference": [512, 512],
                        "tiny_vae": True, "interpolation_exp": 2, "jpeg": 92,
                        "send_fps": 20, "int8": False, "spatial_cache": False},
            "upload_attempt_limit": 2,
            "manual_checks": ["camera permission and first frame", "men/women category switching",
                              "women jacket fastening", "printed shirt leakage", "hands and motion",
                              "upload/crop/preparing/final image/try-on", "stop/restart camera",
                              "laptop then phone (one viewer)", "displayed FPS and round-trip latency"],
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


def modal_env(profile="gamingsamarth"):
    overrides = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_OAUTH_REFRESH_TOKEN",
                 "MODAL_OAUTH_CLIENT_ID", "MODAL_OAUTH_CLIENT_SECRET", "MODAL_OAUTH_JWT_KEY")
    if any(os.environ.get(key) for key in overrides):
        raise SystemExit("Credential environment overrides are set; refusing ambiguous account selection.")
    return {**os.environ, "MODAL_PROFILE": profile, "MODAL_ENVIRONMENT": "main", "PYTHONUTF8": "1"}


def verify_workspace(expected):
    from modal.config import _lookup_workspace, config
    workspace = asyncio.run(_lookup_workspace(config.get("server_url"), config.get("token_id"),
                                              config.get("token_secret")))
    if workspace.username != expected:
        raise SystemExit("Authenticated workspace differs from the selected workspace; no cloud mutation allowed.")
    print("Verified workspace:", expected, flush=True)


def account_inventory():
    from modal.client import _Client
    from modal._utils.async_utils import synchronizer
    from modal_proto import api_pb2

    async def read():
        client = await _Client.from_env()
        apps, tasks = await asyncio.gather(
            client._stub.AppList(api_pb2.AppListRequest(environment_name="main")),
            client._stub.TaskList(api_pb2.TaskListRequest(environment_name="main")))
        return ([{"name": a.description, "app_id": a.app_id} for a in apps.apps
                 if a.state != api_pb2.APP_STATE_STOPPED],
                [{"name": t.app_description, "app_id": t.app_id} for t in tasks.tasks])
    return synchronizer.create_blocking(read)()


def is_gpu_app(name):
    return name in ("fynd-tryon", "fynd-tryon-pt") or name.startswith((
        "fynd-tryon-lowgpu-", "fynd-tryon-trial-", "fynd-tryon-mobile-", "fynd-tryon-queue"))


def scoped_stop(modal, name, app_id=None):
    try:
        app = modal.App.lookup(name, environment_name="main")
        if app_id and app.app_id != app_id:
            raise RuntimeError("Scoped app identity changed; no other app stopped")
        app.stop()
    except modal.exception.NotFoundError:
        pass
    until = time.time() + 90
    while time.time() < until:
        apps, tasks = account_inventory()
        if not any(a["name"] == name for a in apps) and not any(t["name"] == name for t in tasks):
            return
        time.sleep(3)
    raise RuntimeError("Scoped cleanup is not confirmed; stop this experiment in Modal")


def main():
    global STATE
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "start", "status", "stop", "link", "mode", "probe"))
    parser.add_argument("--profile", default="gamingsamarth")
    parser.add_argument("--workspace", default="gamingsamarth")
    parser.add_argument("--gpu", choices=("L4", "H100", "B200"), default="B200")
    parser.add_argument("--webcam-only", action="store_true", help="Skip repeated photo comparisons; use cached offload for the live test")
    parser.add_argument("--minutes", type=int, choices=range(1, 61), default=45)
    parser.add_argument("--allocation-seconds", type=int)
    parser.add_argument("--cost-approved", action="store_true")
    parser.add_argument("--mode", choices=("gpu_resident", "cpu_offload", "cpu_offload_cached"), default="cpu_offload_cached")
    args = parser.parse_args()
    if args.allocation_seconds is None:
        args.allocation_seconds = 1200 if args.gpu in ("H100", "B200") else 300
    if not 30 <= args.allocation_seconds <= 1200:
        parser.error("--allocation-seconds must be 30..1200")
    import re
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.workspace):
        parser.error("Invalid workspace name")
    STATE = ROOT / "benchmarks" / f"full-lower-gpu-{args.workspace}-current.json"
    if args.action == "prepare":
        dest = ROOT / "experiments/lower_gpu/artifacts/full-test-plan.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({**local_plan(args.gpu, args.minutes, args.allocation_seconds, args.webcam_only),
                                   "profile": args.profile, "workspace": args.workspace,
                                   "selected_gpu": args.gpu, "selected_minutes": args.minutes}, indent=2))
        print("Local full-test plan saved. No deployment, GPU or paid API request.")
        return
    if args.action == "start" and not args.cost_approved:
        parser.error("Obtain the quoted cost approval in chat before --cost-approved")
    os.environ.update(modal_env(args.profile))
    import modal
    verify_workspace(args.workspace)
    if args.action == "start":
        from tools.start_b200_session import settings
        values = settings()
        prep_key = args.workspace.upper().replace("-", "_") + "_PREP_ACCESS_TOKEN"
        prep_token = values.get(prep_key)
        if not prep_token:
            raise SystemExit("Selected workspace preparation access is missing; no deployment requested")
        apps, tasks = account_inventory()
        if any(is_gpu_app(row["name"]) for row in apps + tasks):
            raise SystemExit("Another GPU demo/experiment app exists. Stop it before requesting one new GPU.")
        volume = modal.Volume.from_name("fynd-tryon-models", environment_name="main")
        inventory = json.loads(b"".join(volume.read_file("demo-account-inventory.json")))
        if not {"RIFE-safetensors", "FLUX.2-klein-4B", "taef2"}.issubset(inventory):
            raise SystemExit("Selected account's model inventory is incomplete; no deployment requested")
        run_id = uuid.uuid4().hex
        name = f"fynd-tryon-lowgpu-full-{args.gpu.lower()}-{run_id[:6]}"
        token = secrets.token_urlsafe(32)
        # Freeze only required source, fixtures and already built public assets.
        frozen = ROOT.parent / ".local_runs" / ("full-lower-gpu-" + run_id) / "clothes_tryon"
        for relative in ("experiments/lower_gpu", "cloud_modal", "site/dist-share"):
            shutil.copytree(ROOT / relative, frozen / relative,
                            ignore=shutil.ignore_patterns("artifacts", "__pycache__", "saved", "*.log", ".*"))
        fixtures = ["server/live_server.py", "server/tryon_server.py",
                    "site/public/models/pose_landmarker_lite.task",
                    "site/public/garments/tee-doodle-yellow.png", "site/public/garments/blazer-sage.png",
                    "people/cropped/person1_plaid_shirt.png", "people/cropped/img1.png"]
        for relative in fixtures:
            dest = frozen / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, dest)
        manifest = {**local_plan(args.gpu, args.minutes, args.allocation_seconds, args.webcam_only),
                    "profile": args.profile, "workspace": args.workspace}
        (frozen.parent / "source-plan.json").write_text(json.dumps(manifest, indent=2))
        STATE.parent.mkdir(parents=True, exist_ok=True)
        record = {"app": name, "gpu": args.gpu, "run_id": run_id, "snapshot": str(frozen),
                  "profile": args.profile, "workspace": args.workspace, "environment": "main",
                  "private_access": token, "status": "deploying", "gpu_requested": False}
        if STATE.exists():
            previous = json.loads(STATE.read_text())
            if previous.get("workspace") == args.workspace and previous.get("status") == "stopped":
                archive = Path(previous["snapshot"]).resolve().parent
                if archive.is_relative_to((ROOT.parent / ".local_runs").resolve()):
                    (archive / "operator-state-final.json").write_text(json.dumps(previous, indent=2))
        STATE.write_text(json.dumps(record, indent=2))
        env = {**modal_env(args.profile), "FULL_TRIAL_APP": name, "FULL_TRIAL_GPU": args.gpu,
               "FULL_TRIAL_WEBCAM_ONLY": "1" if args.webcam_only else "0",
               "FULL_TRIAL_WORKSPACE": args.workspace,
               "FULL_TRIAL_PREP_URL": f"https://{args.workspace}--fynd-tryon-prep-web.ap-south.modal.run/prepare",
               "FULL_TRIAL_ACCESS": token, "PREP_ACCESS_TOKEN": prep_token}
        log_path = frozen.parent / "deployment.log"
        try:
            print("Building/deploying the isolated experiment; no GPU requested yet.", flush=True)
            process = subprocess.run([sys.executable, "-m", "modal", "deploy", "--profile", args.profile, "--env", "main",
                                      "cloud_modal/lower_gpu_full_trial.py"], cwd=frozen, env=env,
                                     capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            output = process.stdout + process.stderr
            for secret in (token, prep_token):
                output = output.replace(secret, "[private]")
            log_path.write_text(output, encoding="utf-8")
            if process.returncode:
                raise RuntimeError("Deployment failed; inspect the redacted deployment log")
            record["app_id"] = modal.App.lookup(name, environment_name="main").app_id
            STATE.write_text(json.dumps(record, indent=2))
            preflight = modal.Function.from_name(name, "preflight", environment_name="main").remote()
            if (preflight.get("app") != name or preflight.get("gpu") != args.gpu
                    or preflight.get("workspace") != args.workspace):
                raise RuntimeError("CPU preflight selection mismatch; no GPU requested")
            print("CPU preflight passed; arming the fixed GPU deadline.", flush=True)
            deadline = time.time() + args.minutes * 60
            record.update(deadline=deadline, status="arming",
                          deadline_utc=dt.datetime.fromtimestamp(deadline, dt.timezone.utc).isoformat())
            STATE.write_text(json.dumps(record, indent=2))
            start = modal.Function.from_name(name, "start", environment_name="main")
            launched = start.remote(deadline, run_id, args.gpu, name, args.allocation_seconds)
            url = modal.Function.from_name(name, "web", environment_name="main").get_web_url()
            record.update(launched)
            record.update(status="submitted", gpu_requested=True, private_link=url + "/#t=" + token)
            STATE.write_text(json.dumps(record, indent=2))
        except BaseException as error:
            record.update(status="startup_failed", failure_type=type(error).__name__)
            STATE.write_text(json.dumps(record, indent=2))
            scoped_stop(modal, name, record.get("app_id"))
            raise
        print(json.dumps({k: v for k, v in record.items() if k not in ("private_access", "private_link")}, indent=2))
        return
    record = json.loads(STATE.read_text())
    if record.get("workspace") != args.workspace or record.get("profile") != args.profile:
        raise SystemExit("Saved experiment belongs to another profile/workspace")
    name = record["app"]
    if not name.startswith("fynd-tryon-lowgpu-full-"):
        raise ValueError("Refusing an unscoped app")
    if args.action == "link":
        webbrowser.open(record.get("phone_private_link") or record["private_link"])
        print("Private test link opened in your default browser.")
        return
    control = modal.Dict.from_name(name + "-control", environment_name="main")
    if args.action == "probe":
        from types import SimpleNamespace
        from urllib.parse import urlparse
        from tools.probe_lower_gpu import probe
        remaining = record["deadline"] - time.time()
        if (control.get("closed", False) or remaining < 90
                or control.get("status", {}).get("phase") != "live_ready"):
            raise SystemExit("No ready active test window; no live request made")
        target = control.get("live_url", "")
        if not target:
            raise SystemExit("No active GPU tunnel")
        cfg = SimpleNamespace(host=urlparse(target).netloc, seconds=20,
                              max_minutes=min(8, (remaining - 15) / 60), width=768, height=432)
        report = {"app": name, "gpu": record["gpu"], "started": time.time()}
        try:
            asyncio.run(asyncio.wait_for(probe(cfg, report, record["private_access"]),
                                        timeout=min(480, remaining - 15)))
            server = report.get("server_info", {}).get("server_args", {})
            if (server.get("width"), server.get("height"), server.get("jpeg_quality")) != (768, 432, 92):
                raise RuntimeError("Live settings differ from the approved contract")
            if not report.get("packets_received"):
                raise RuntimeError("No live output sample received")
            report["status"] = "live_transport_output_received_synthetic_input"
            print("Live output/settings verified with synthetic input. Camera/quality checks still need the user.")
        except Exception as error:
            report["error_class"] = type(error).__name__
            print("Live probe failed:", type(error).__name__)
            raise SystemExit(1) from None
        finally:
            dest = Path(record["snapshot"]).parent / ("live-probe-" + str(int(time.time())) + ".json")
            dest.write_text(json.dumps(report, indent=2))
        return
    if args.action == "mode":
        if control.get("closed", False) or time.time() >= record["deadline"]:
            raise SystemExit("This paid window is closed; no restart requested")
        control.put("live_mode_request", args.mode)
        print("Live mode switch requested on the same GPU. Reload the test page once ready.")
        return
    if args.action == "stop":
        control.put("closed", True)
        call_id = control.get("call_id")
        if call_id:
            modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
        scoped_stop(modal, name, record.get("app_id"))
        phone = record.get("phone_entry_app")
        if phone:
            if phone != "fynd-tryon-phone-entry-" + record["run_id"][:6]:
                raise RuntimeError("Unscoped phone entry name; GPU stopped, phone cleanup needs checking")
            scoped_stop(modal, phone, record.get("phone_entry_app_id"))
        record["status"] = "stopped"
        STATE.write_text(json.dumps(record, indent=2))
        print("Scoped full-test app stopped.")
        return
    stats = modal.Function.from_name(name, "gpu_session", environment_name="main").get_current_stats()
    print(json.dumps({"status": control.get("status", {}), "closed": control.get("closed", False),
                      "finished": control.get("finished", False),
                      "gpu_function": {k: getattr(stats, k) for k in
                                       ("backlog", "num_total_runners", "num_running_inputs")}}, indent=2))


if __name__ == "__main__":
    main()
