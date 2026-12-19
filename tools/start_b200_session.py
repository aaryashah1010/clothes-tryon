"""Start an already cost-approved, bounded texel B200 webcam test.

Uses the existing private settings without printing credentials. A cloud timer
and an independent local fallback stop only the newly deployed test app.
Run with the .venv-deploy Python client, after quoting cost and obtaining consent.
"""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "benchmarks/b200-session-current.json"
LOG = ROOT / "tools/b200-session.log"
APP = "fynd-tryon"


def session_config(device):
    if device == "phone":
        return "fynd-tryon-pt", 432, 768, ROOT / "benchmarks/b200-phone-session-current.json", ROOT / "tools/b200-phone-session.log"
    return APP, 768, 432, STATE, LOG


def settings():
    values = {}
    for raw in (ROOT / "tools/.env").read_text(encoding="utf-8").splitlines():
        if raw.strip() and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values


def modal_env():
    return {**os.environ, "MODAL_PROFILE": "texel", "MODAL_ENVIRONMENT": "main", "PYTHONUTF8": "1"}


def stop(app_id, app_name=APP):
    import modal

    if app_name not in (APP, "fynd-tryon-pt"):
        raise ValueError("Only a known B200 test app may be stopped.")
    for attempt in range(4):
        try:
            target = modal.App.lookup(app_name, environment_name="main")
            if target.app_id != app_id:
                print("Scoped app is no longer current; no other app was stopped.", flush=True)
                return
            target.stop()
            print("B200 test app stopped.", flush=True)
            return
        except modal.exception.NotFoundError:
            print("B200 test app is already stopped.", flush=True)
            return
        except Exception as error:
            print("Stop attempt failed:", type(error).__name__, flush=True)
            if attempt == 3:
                raise
            time.sleep(5)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=20, choices=range(1, 21))
    parser.add_argument("--device", choices=("laptop", "phone"), default="laptop")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--app-id")
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--arm-only", action="store_true", help="Arm a deployment that already succeeded; never invoke the GPU.")
    args = parser.parse_args()
    app_name, width, height, state_path, log_path = session_config(args.device)
    os.environ.update({"MODAL_PROFILE": "texel", "MODAL_ENVIRONMENT": "main", "PYTHONUTF8": "1"})
    if args.watch:
        if not args.app_id or not args.deadline:
            parser.error("A watcher requires a scoped app ID and deadline.")
        marker = ROOT / "benchmarks" / f"b200-stop-{args.app_id}.json"
        marker.write_text(json.dumps({"pid": os.getpid(), "app_id": args.app_id,
                                      "app_name": app_name, "deadline": args.deadline}), encoding="utf-8")
        while time.time() < args.deadline:
            time.sleep(min(15, max(0, args.deadline - time.time())))
        stop(args.app_id, app_name)
        return

    values = settings()
    token = values.get("TEXEL_TRYON_TOKEN")
    if not token:
        raise SystemExit("Existing texel viewer access is missing.")
    env = modal_env()
    env.update({
        "APP_NAME": app_name, "TRYON_TOKEN": token, "LIVE_GPU": "B200",
        "REGION": "ap-south", "ROUTING_REGION": "ap-south", "LIVE_CPU": "8",
        "LIVE_IDLE_SECONDS": "1200", "FLUX_PROMPT": "",
        "LIVE_ARGS": f"--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width {width} --height {height}",
        "FLUX_OVERRIDES": '{"enable_spatial_cache": false, "reference_image_resolution": {"height": 512, "width": 512}}',
    })
    if not args.arm_only:
        print(f"Deploying one {args.device} B200 in Mumbai: {width}x{height}, JPEG 92, send FPS 20.", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "modal", "deploy", "cloud_modal/modal_app.py", "--profile", "texel", "--env", "main"],
            cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=480,
        )
        output = result.stdout + result.stderr
        for value in values.values():
            if len(value) >= 8:
                output = output.replace(value, "[redacted]")
        log_path.write_text(output, encoding="utf-8")
        print(output, flush=True)
        if result.returncode:
            raise SystemExit(f"Deployment failed; no warm-up was requested. See {log_path.name}.")

    import modal

    target = modal.App.lookup(app_name, environment_name="main")
    app_id = target.app_id
    deadline = time.time() + args.minutes * 60
    record = {"app_id": app_id, "deadline": deadline, "minutes_including_startup": args.minutes,
              "deadline_utc": dt.datetime.fromtimestamp(deadline, dt.timezone.utc).isoformat(),
              "app_name": app_name, "device": args.device, "width": width, "height": height,
              "host": f"texel--{app_name}-live.ap-south.modal.run",
              "gpu": "B200", "region": "ap-south", "gpu_requested": False}
    state_path.parent.mkdir(exist_ok=True)
    state_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        fallback_log = (ROOT / "tools/b200-stop-fallback.log").open("ab")
        with fallback_log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--watch", "--device", args.device,
                 "--app-id", app_id, "--deadline", str(deadline)],
                cwd=ROOT, env=modal_env(), stdin=subprocess.DEVNULL, stdout=fallback_log, stderr=subprocess.STDOUT,
                close_fds=True,
                creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS) if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
        record["fallback_launcher_pid"] = process.pid
        marker_path = ROOT / "benchmarks" / f"b200-stop-{app_id}.json"
        for _ in range(20):
            if marker_path.is_file():
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
                if marker.get("app_id") == app_id and marker.get("deadline") == deadline:
                    record["fallback_pid"] = marker["pid"]
                    break
            time.sleep(0.25)
        else:
            raise RuntimeError("The local stop fallback did not confirm startup; GPU was not requested.")
        timer = modal.Function.from_name(app_name, "stop_test_at", environment_name="main")
        call = timer.spawn(app_id, deadline, app_name)
        record["timer_call_id"] = call.object_id
        state_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        # Require the CPU timer to start before issuing any GPU request.
        for _ in range(18):
            stats = timer.get_current_stats()
            if stats.num_running_inputs > 0:
                break
            try:
                call.get(timeout=0)
            except TimeoutError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("The cloud stop timer did not start; GPU was not requested.")
    except Exception:
        stop(app_id, app_name)
        raise
    print("Cloud stop timer is running. Test ends:", record["deadline_utc"], flush=True)
    print("GPU warm-up may now be requested. Session state saved without credentials.", flush=True)


if __name__ == "__main__":
    main()
