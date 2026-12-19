"""Portable manager launcher. Packaged as RUN_DEMO.py with private_access.json.

Default: local setup, then a device/cost menu. No GPU action without approval.
Commands: setup | status | start --device mobile|desktop --approved-usd 5 | stop | link
"""
import argparse
import asyncio
import base64
import contextlib
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import ssl
import struct
import subprocess
import sys
import time
from urllib.parse import urlencode
import uuid
import webbrowser

BASE = Path(__file__).resolve().parent
PROJECT = BASE / "project"
STATE = BASE / "SESSION.json"
WORKSPACE = "gamingsamarth"
APP = "fynd-tryon"
CONTROL = "fynd-manager-demo-control"
ORIGIN = "https://gamingsamarth--fynd-tryon-manager-web.ap-south.modal.run"
HOST = "gamingsamarth--fynd-tryon-live.ap-south.modal.run"
DEPS = ["modal==1.6.3", "websockets==17.4", "numpy==2.2.6",
        "opencv-python==4.12.0.88", "certifi", "qrcode[pil]==8.2"]


class DemoError(Exception):
    """Operator-safe message, containing no credential-bearing request URLs."""


def say(message):
    print(message, flush=True)


def bootstrap():
    if sys.version_info[:2] not in ((3, 12), (3, 13)):
        raise SystemExit("Install Python 3.12 or 3.13 from python.org, then run this file again.")
    venv = BASE / ".manager-venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix).resolve() == venv.resolve():
        return
    if not python.exists():
        say("Creating the manager's local Python environment (GPU stays off).")
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    marker = venv / "manager-requirements.json"
    if not marker.exists() or json.loads(marker.read_text()) != DEPS:
        say("Installing local launcher dependencies (no cloud deployment).")
        subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", *DEPS], check=True)
        marker.write_text(json.dumps(DEPS), encoding="utf-8")
    raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))


def access():
    config = json.loads((BASE / "private_access.json").read_text(encoding="utf-8"))
    if config.get("workspace") != WORKSPACE or config.get("environment") != "main":
        raise DemoError("Unexpected handoff workspace.")
    # Credentials are process-local; do not overwrite the manager's Modal profiles.
    for name in list(os.environ):
        if name.startswith("MODAL_OAUTH_") or name in ("MODAL_PROFILE", "MODAL_SERVER_URL"):
            os.environ.pop(name, None)
    isolated = BASE / ".modal-manager.toml"
    isolated.write_text("[manager]\nactive = true\n", encoding="utf-8")
    os.environ.update(MODAL_TOKEN_ID=config["modal_token_id"],
                      MODAL_TOKEN_SECRET=config["modal_token_secret"],
                      MODAL_ENVIRONMENT="main", MODAL_PROFILE="manager",
                      MODAL_CONFIG_PATH=str(isolated), MODAL_SERVER_URL="https://api.modal.com,https://api.modal2.com",
                      PYTHONUTF8="1")
    return config


def integrity():
    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["sha256"].items():
        path = (BASE / relative).resolve()
        if not path.is_relative_to(BASE.resolve()):
            raise RuntimeError("Invalid manifest path.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Handoff file changed: " + relative)


def inventory():
    from modal.client import _Client
    from modal._utils.async_utils import synchronizer
    from modal_proto import api_pb2

    async def read():
        client = await _Client.from_env()
        apps, tasks = await asyncio.gather(
            client._stub.AppList(api_pb2.AppListRequest(environment_name="main")),
            client._stub.TaskList(api_pb2.TaskListRequest(environment_name="main")))
        return ([{"id": a.app_id, "name": a.description, "state": a.state}
                 for a in apps.apps if a.state != api_pb2.APP_STATE_STOPPED],
                [{"id": t.task_id, "app_id": t.app_id, "name": t.app_description} for t in tasks.tasks])
    return synchronizer.create_blocking(read)()


def verify(config):
    import modal
    from modal.config import _lookup_workspace

    workspace = asyncio.run(_lookup_workspace("https://api.modal.com", config["modal_token_id"],
                                              config["modal_token_secret"]))
    if workspace.username != WORKSPACE:
        raise DemoError("Credential identity differs from gamingsamarth; no deployment allowed.")
    integrity()
    apps, tasks = inventory()
    names = {a["name"] for a in apps}
    if not {"fynd-tryon-manager", "fynd-tryon-prep"}.issubset(names):
        raise DemoError("CPU portal/preparation service missing. Ask the owner to restore cloud setup first.")
    if "openai-key" not in {s.name for s in modal.Secret.objects.list(environment_name="main")}:
        raise DemoError("The server-side AI upload secret is missing; ask the owner to restore it.")
    volume = modal.Volume.from_name("fynd-tryon-models", environment_name="main")
    models = json.loads(b"".join(volume.read_file("demo-account-inventory.json")))
    if not all(name in json.dumps(models) for name in ("FLUX.2-klein-4B", "RIFE", "taef2")):
        raise DemoError("The model inventory is incomplete; no GPU requested.")
    say("Verified gamingsamarth/main, existing model storage and CPU/upload services. No GPU invoked.")
    return apps, tasks


def control(create=False):
    import modal
    return modal.Dict.from_name(CONTROL, environment_name="main", create_if_missing=create)


def current():
    import modal
    try:
        return control().get("active", {})
    except modal.exception.NotFoundError:
        return {}


def write_state(state):
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def owned_update(session_id, **changes):
    store = control()
    state = store.get("active", {})
    if state.get("session_id") != session_id or state.get("stop_requested"):
        raise RuntimeError("The manager session has ended or was stopped.")
    if time.time() >= state["deadline"]:
        raise TimeoutError("The approved window ended.")
    state.update(changes)
    store.put("active", state)
    write_state(state)
    return state


def deploy(relative, config, extra=None, timeout=600):
    # Avoid inherited tuning variables silently changing the accepted baseline.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LIVE_", "FLUX_", "TRYON_", "PHOTO_")) and
           k not in ("APP_NAME", "REGION", "ROUTING_REGION")}
    env.update(extra or {})
    result = subprocess.run([sys.executable, "-m", "modal", "deploy", "--env", "main", relative],
                            cwd=BASE if relative == "cloud_watchdog.py" else PROJECT,
                            env=env, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    # Modal deployment logs can include the injected viewer credential in errors.
    output = result.stdout + result.stderr
    for value in config.values():
        if isinstance(value, str) and len(value) >= 8:
            output = output.replace(value, "[private]")
    log = BASE / ("watchdog-deploy.log" if relative == "cloud_watchdog.py" else "gpu-deploy.log")
    log.write_text(output, encoding="utf-8")
    if result.returncode:
        raise DemoError("Deployment failed. Claude can inspect the redacted " + log.name)


def stop_session(expected_session_id=None):
    import modal
    state = current()
    if expected_session_id and state.get("session_id") != expected_session_id:
        say("The failed startup no longer owns the active lease; no other session was stopped.")
        return
    if not state:
        apps, tasks = inventory()
        if any(a["name"] == APP for a in apps) or any(t["name"] == APP for t in tasks):
            raise DemoError("A demo app exists without this launcher's lease. Ask the owner before stopping it.")
        say("No managed GPU session is running.")
        return
    state["stop_requested"] = True
    control().put("active", state)
    try:
        target = modal.App.lookup(APP, environment_name="main")
        if state.get("app_id") and target.app_id != state["app_id"]:
            raise RuntimeError("App identity changed; no unrelated app was stopped.")
        target.stop()
    except modal.exception.NotFoundError:
        pass
    say("Stop requested. Confirming the scoped GPU app has no remaining tasks...")
    until = time.time() + 100
    while time.time() < until:
        apps, tasks = inventory()
        if not any(a["name"] == APP for a in apps) and not any(t["name"] == APP for t in tasks):
            state.update(phase="stopped", stopped_at=time.time())
            write_state(state)
            # If the cloud timer never acknowledged, no GPU deployment was
            # allowed. Release this pre-deployment reservation on setup failure.
            if not state.get("armed") and state.get("session_id") == current().get("session_id"):
                control().pop("active", None)
            say("GPU app stopped; zero remaining tasks for this demo. CPU upload/catalog services remain available.")
            return
        time.sleep(3)
    raise RuntimeError("Stop not yet confirmed. Open Modal Apps > fynd-tryon > Stop immediately.")


async def warm(config, state, width, height):
    import certifi
    import cv2
    import numpy as np
    import websockets

    deadline = state["deadline"]
    garment = (PROJECT / "site/dist-share/garments/tee-doodle-yellow.png").read_bytes()
    address = "wss://" + HOST + "/ws?" + urlencode({"token": config["viewer_token"],
                                                     "sid": "manager-warm-" + state["session_id"]})
    tls = ssl.create_default_context(cafile=certifi.where())
    async with websockets.connect(address, ssl=tls, open_timeout=max(1, deadline-time.time()),
                                  max_size=None, ping_interval=None, close_timeout=3) as ws:
        await ws.send(json.dumps({"type": "garment", "image": base64.b64encode(garment).decode()}))
        inflight = {}
        ready = None
        gpu_util = 0
        valid = 0
        last_progress = 0

        async def sender():
            while True:
                if len(inflight) >= 4:
                    await asyncio.sleep(.01)
                    continue
                picture = np.full((height, width, 3), 90, np.uint8)
                x = int(width * (.5 + .2 * math.sin(time.monotonic()*2)))
                cv2.circle(picture, (x, height//2), min(width, height)//6, (40, 90, 200), -1)
                ok, jpeg = cv2.imencode(".jpg", picture)
                if not ok:
                    raise RuntimeError("Could not encode warm-up frame.")
                stamp = time.time()*1000
                inflight[stamp] = True
                await ws.send(struct.pack("<d", stamp) + jpeg.tobytes())
                await asyncio.sleep(.05)

        task = asyncio.create_task(sender())
        try:
            while valid < 3:
                if time.time() >= deadline:
                    raise TimeoutError("Warmup used the approved window.")
                if task.done():
                    task.result()
                if time.time() - last_progress > 20:
                    say("Warming the B200; " + str(max(0, int((deadline-time.time())/60))) + " minutes remain in this window.")
                    last_progress = time.time()
                    local = current()
                    if local.get("session_id") != state["session_id"] or local.get("stop_requested"):
                        raise RuntimeError("Session stopped while warming.")
                try:
                    packet = await asyncio.wait_for(ws.recv(), 2)
                except TimeoutError:
                    continue
                if isinstance(packet, str):
                    message = json.loads(packet)
                    kind = message.get("type")
                    if kind == "ack":
                        inflight.pop(message.get("ts"), None)
                    elif kind == "ready":
                        ready = message.get("info", {})
                        flags = ready.get("server_args", {})
                        if not isinstance(flags, dict) or flags.get("width") != width or flags.get("height") != height or flags.get("jpeg_quality") != 92:
                            raise RuntimeError("Unexpected server video settings.")
                        if ready.get("gpu_name") and "B200" not in ready["gpu_name"]:
                            raise RuntimeError("The server is not the approved B200.")
                    elif kind == "stats":
                        gpu_util = message.get("gpu_util", 0)
                    elif kind in ("busy", "error"):
                        raise RuntimeError("Warmup could not start: " + kind)
                elif ready and gpu_util >= 5 and len(packet) > 12:
                    offset = 8
                    if ready.get("server_pose"):
                        offset = 12 + struct.unpack("<I", packet[8:12])[0]
                    image = cv2.imdecode(np.frombuffer(packet[offset:], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is not None and image.shape[:2] == (height, width) and image.std() >= 8:
                        valid += 1
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    say("Received nonblank GPU frames at the chosen dimensions. Visual try-on quality still needs a person to check.")


def show_link(config, open_browser=True):
    import html
    import qrcode
    url = ORIGIN + "/#" + urlencode({"t": config["viewer_token"], "prepToken": config["portal_token"]})
    (BASE / "PRIVATE_LINK.txt").write_text(url + "\n", encoding="utf-8")
    qrcode.make(url).save(BASE / "PHONE_QR.png")
    page = BASE / "OPEN_DEMO.html"
    page.write_text('<!doctype html><meta charset="utf-8"><title>Private try-on demo</title>'
                    '<h1>Private try-on demo</h1><p><a href="' + html.escape(url, quote=True) + '">Open demo</a></p>'
                    '<p>For your phone, scan this QR code with its camera.</p><img width="420" src="PHONE_QR.png">'
                    '<p>Only one camera viewer at a time. Stop via Claude or RUN_DEMO.py stop.</p>', encoding="utf-8")
    say("Private link saved in PRIVATE_LINK.txt. Open OPEN_DEMO.html for the button and phone QR code.")
    if open_browser:
        webbrowser.open(page.as_uri())


def start(config, device, minutes):
    import modal
    apps, tasks = verify(config)
    if current():
        raise DemoError("A manager lease already exists. Run status or stop; wait about a minute for cleanup before restarting.")
    forbidden = {APP, "fynd-tryon-pt"}
    if any(a["name"] in forbidden for a in apps) or any(t["name"] in forbidden for t in tasks):
        raise DemoError("Another normal demo app exists. Ask the owner to stop it first; no second GPU requested.")
    say("Deploying the independent CPU stop timer; no GPU request yet.")
    deploy("cloud_watchdog.py", config)
    width, height = (432, 768) if device == "mobile" else (768, 432)
    state = {"session_id": uuid.uuid4().hex, "device": device, "deadline": time.time()+minutes*60,
             "phase": "arming", "app_id": None, "armed": False, "allowance_usd": 5}
    store = control(create=True)
    if not store.put("active", state, skip_if_exists=True):
        raise RuntimeError("Another operator reserved the manager session. No GPU requested.")
    write_state(state)
    try:
        timer = modal.Function.from_name("fynd-tryon-manager-watchdog", "watch", environment_name="main")
        timer.spawn(state["session_id"], state["deadline"])
        arm_until = min(time.time()+90, state["deadline"])
        while time.time() < arm_until:
            observed = current()
            if observed.get("session_id") != state["session_id"]:
                raise RuntimeError("Session reservation was lost.")
            if observed.get("armed"):
                break
            time.sleep(2)
        else:
            raise RuntimeError("Cloud timer did not acknowledge; refusing GPU deployment.")
        say("Cloud timer armed. Deploying one B200 in Mumbai for " + device + ".")
        deadline_text = datetime.fromtimestamp(state["deadline"]).astimezone().isoformat(timespec="seconds")
        say("Automatic stop requested at " + deadline_text + ". Allocation, builds and warmup use this same window.")
        owned_update(state["session_id"], phase="deploying")
        flags = f"--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width {width} --height {height}"
        deploy("cloud_modal/modal_app.py", config, {
            "APP_NAME": APP, "LIVE_GPU": "B200", "REGION": "ap-south", "ROUTING_REGION": "ap-south",
            "LIVE_CPU": "8", "LIVE_IDLE_SECONDS": "1200", "LIVE_ARGS": flags,
            "TRYON_TOKEN": config["viewer_token"], "FLUX_PROMPT": "",
            "FLUX_OVERRIDES": '{"enable_spatial_cache":false,"reference_image_resolution":{"height":512,"width":512}}',
        }, timeout=max(1, state["deadline"]-time.time()-10))
        target = modal.App.lookup(APP, environment_name="main")
        state = owned_update(state["session_id"], app_id=target.app_id, phase="warming")
        asyncio.run(asyncio.wait_for(warm(config, state, width, height),
                                     timeout=max(1, state["deadline"]-time.time()-5)))
        owned_update(state["session_id"], phase="ready")
        say("Ready. " + str(max(0, int(state["deadline"]-time.time()))) + " seconds remain before automatic shutdown.")
        show_link(config)
    except BaseException:
        say("Startup interrupted or failed; requesting immediate cleanup. No automatic paid retry.")
        stop_session(expected_session_id=state["session_id"])
        raise


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="menu", choices=("menu", "setup", "status", "start", "stop", "link"))
    parser.add_argument("--device", choices=("mobile", "desktop"))
    parser.add_argument("--minutes", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--approved-usd", type=float, choices=(5.0,))
    args = parser.parse_args()
    bootstrap()
    config = access()
    if args.command == "start":
        if args.approved_usd != 5 or not args.device:
            parser.error("After the manager approves the cost, use --device mobile|desktop --approved-usd 5")
        start(config, args.device, args.minutes)
    elif args.command == "stop":
        stop_session()
    elif args.command == "link":
        show_link(config)
    elif args.command == "status":
        apps, tasks = inventory()
        state = current()
        say(json.dumps({"workspace": WORKSPACE, "session": state,
                        "demo_apps": [a for a in apps if a["name"] in (APP, "fynd-tryon-pt")],
                        "demo_tasks": [t for t in tasks if t["name"] in (APP, "fynd-tryon-pt")]}, indent=2))
    else:
        verify(config)
        if args.command == "setup":
            say("Local setup complete. GPU stays off. Run this file again for the device menu.")
            return
        say("Choose: 1 Desktop / 2 Mobile / 3 Status / 4 Stop / 0 Exit")
        choice = input("> ").strip()
        if choice in ("1", "2"):
            say("One Mumbai B200, up to 20 minutes INCLUDING warmup/builds. Estimated compute $4.01-$4.39;")
            say("allow $5 before tax for compute/setup. Storage, network and AI uploads are extra.")
            say("This is a timed estimate, not a provider-enforced dollar cap. Type YES to approve this session:")
            if input("> ").strip() == "YES":
                start(config, "desktop" if choice == "1" else "mobile", 20)
        elif choice == "3":
            say(json.dumps(current(), indent=2))
        elif choice == "4":
            stop_session()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("Cancelled. If startup had begun, run RUN_DEMO.py stop to confirm cleanup.")
        raise SystemExit(130)
    except DemoError as error:
        say(str(error))
        raise SystemExit(1)
    except Exception as error:
        # Exception messages can contain authenticated websocket URLs. Never echo them.
        say("Operation failed (" + type(error).__name__ + "). No automatic paid retry.")
        say("Use status/stop. If cloud access fails, open modal.com/apps/gamingsamarth/main and stop fynd-tryon.")
        raise SystemExit(1)
