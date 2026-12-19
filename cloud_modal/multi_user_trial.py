"""Scheduled B200 queue experiment, separate from the manager/RTX deployments.

Deploy via tools/deploy_queue_demo.py after reviewing its cost. Deployment does
not invoke the GPU. An authenticated Modal CLI start opens ONE bounded window
per deployment; visitors cannot start GPUs. A fresh deployment ID is required for
another window. This admission guard avoids cross-portal read/modify/write races.

    python -m modal run cloud_modal/multi_user_trial.py::start --minutes 15 --prewarm-minutes 20
    python -m modal run cloud_modal/multi_user_trial.py::stop

Queue state belongs to the single GPU gateway. Portal restarts do not reset it;
GPU/gateway failure ends the window (no automatic retry or durable rank recovery).
"""

import os
from pathlib import Path
import time
from contextlib import suppress

import modal

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "fynd-tryon-queue-demo"
REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
DEPLOYMENT = os.environ.get("QUEUE_DEPLOYMENT_ID", "")
TOKEN = os.environ.get("TRYON_TOKEN", "")
PREP_TOKEN = os.environ.get("PREP_ACCESS_TOKEN", "")
PORTAL_ORIGIN = os.environ.get("QUEUE_PORTAL_ORIGIN", "https://aaryashah--fynd-tryon-queue-demo-web.ap-south.modal.run")
PREP_URL = os.environ.get("QUEUE_PREP_URL", "https://aaryashah--fynd-tryon-prep-web.us-east.modal.run/prepare")
SLOTS = int(os.environ.get("QUEUE_SLOTS", "2"))
WIDTH, HEIGHT = int(os.environ.get("QUEUE_WIDTH", "432")), int(os.environ.get("QUEUE_HEIGHT", "768"))
if modal.is_local() and (not DEPLOYMENT or not TOKEN or not PREP_TOKEN):
    raise ValueError("Use tools/deploy_queue_demo.py to load the private demo settings.")
if SLOTS not in (1, 2) or (WIDTH, HEIGHT) not in ((432, 768), (768, 432)):
    raise ValueError("Use one or two slots at the existing portrait or landscape resolution.")

app = modal.App(APP_NAME)
control = modal.Dict.from_name(f"{APP_NAME}-windows", create_if_missing=True)
models = modal.Volume.from_name("fynd-tryon-models", create_if_missing=False)
runtime = modal.Secret.from_dict({"TRYON_TOKEN": TOKEN, "PREP_ACCESS_TOKEN": PREP_TOKEN,
                                  "QUEUE_DEPLOYMENT_ID": DEPLOYMENT,
                                  "QUEUE_PORTAL_ORIGIN": PORTAL_ORIGIN,
                                  "QUEUE_PREP_URL": PREP_URL, "QUEUE_SLOTS": str(SLOTS),
                                  "QUEUE_WIDTH": str(WIDTH), "QUEUE_HEIGHT": str(HEIGHT)})
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        "git clone -q https://github.com/tensorforger/FluxRT /opt/FluxRT",
        f"cd /opt/FluxRT && git checkout -q {REVISION} && pip install -q -r requirements.txt && pip install -q -e .",
    )
    .pip_install("fastapi[standard]==0.115.6", "websockets", "psutil", "httpx==0.28.1")
    .run_commands("pip install -q --no-deps mediapipe && pip install -q absl-py flatbuffers matplotlib")
    .env({"FLUXRT_DIR": "/opt/FluxRT", "PYTHONUNBUFFERED": "1"})
    .add_local_file(ROOT / "server/live_server.py", "/app/live_server.py")
    .add_local_file(ROOT / "server/session_queue.py", "/app/session_queue.py")
    .add_local_file(ROOT / "server/queued_engine.py", "/app/queued_engine.py")
    .add_local_file(ROOT / "server/multi_user_server.py", "/app/multi_user_server.py")
    .add_local_file(ROOT / "site/public/models/pose_landmarker_lite.task", "/app/pose_landmarker_lite.task")
)
portal_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.6", "httpx==0.28.1")
    .add_local_dir(ROOT / "site/dist-share", "/app/site")
)


@app.function(image=gpu_image, gpu="B200", cpu=(8, 16), memory=(32 * 1024, 64 * 1024),
              region="ap-south", volumes={"/models": models}, secrets=[runtime],
              timeout=3 * 3600, max_containers=1, min_containers=0,
              single_use_containers=True, scaledown_window=2, retries=0)
async def demo_window(deployment: str):
    import asyncio
    import signal
    import subprocess

    import httpx

    record = await control.get.aio(f"window:{deployment}")
    if not record or await control.get.aio(f"stop:{deployment}", False) or time.time() >= record["endsAt"]:
        return
    for folder in ("RIFE-safetensors", "FLUX.2-klein-4B", "taef2"):
        target = Path("/opt/FluxRT") / folder
        if not target.exists():
            target.symlink_to(Path("/models") / folder)
    process = subprocess.Popen(
        ["python", "-u", "/app/multi_user_server.py", "--slots", str(SLOTS),
         "--width", str(WIDTH), "--height", str(HEIGHT),
         "--starts-at", str(record["startsAt"]), "--ends-at", str(record["endsAt"]),
         "--window-id", deployment], cwd="/app", start_new_session=True,
    )
    status_key = f"status:{deployment}"
    try:
        # Only this invocation publishes a tunnel/health for this deployment.
        async with modal.forward(7860) as tunnel, httpx.AsyncClient(timeout=2) as client:
            while time.time() < record["endsAt"]:
                if await control.get.aio(f"stop:{deployment}", False):
                    break
                if process.poll() is not None:
                    raise RuntimeError("GPU gateway exited")
                try:
                    response = await client.get("http://127.0.0.1:7860/health")
                    response.raise_for_status()
                    health = response.json()
                except httpx.HTTPError:
                    health = {"state": "warming", "readySlots": 0, "slots": SLOTS}
                await control.put.aio(status_key, {**health, "url": tunnel.url, "updatedAt": time.time()})
                if health["state"] == "failed":
                    raise RuntimeError("An isolated engine failed")
                if health["state"] == "ended":
                    break
                await asyncio.sleep(2)
    except BaseException:
        await control.put.aio(status_key, {"state": "failed", "updatedAt": time.time()})
        raise
    else:
        await control.put.aio(status_key, {"state": "ended", "updatedAt": time.time()})
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.to_thread(process.wait, timeout=8)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await asyncio.to_thread(process.wait)


@app.function(image=portal_image, secrets=[runtime], region="ap-south", timeout=3 * 3600 + 60,
              cpu=0.125, memory=256, max_containers=1, retries=1)
async def window_watchdog(deployment: str):
    """Cancel queued allocation too: a GPU function timeout starts too late for that."""
    import asyncio

    record = await control.get.aio(f"window:{deployment}")
    call_id = await control.get.aio(f"call:{deployment}")
    if not record or not call_id:
        return
    call = modal.FunctionCall.from_id(call_id)
    while time.time() < record["endsAt"]:
        if await control.get.aio(f"stop:{deployment}", False):
            break
        try:
            await call.get.aio(timeout=0)
        except TimeoutError:
            await asyncio.sleep(min(3, max(0.05, record["endsAt"] - time.time())))
        except Exception:
            await control.put.aio(f"status:{deployment}", {"state": "failed", "updatedAt": time.time()})
            return
        else:
            return
    await control.put.aio(f"stop:{deployment}", True)
    await call.cancel.aio(terminate_containers=True)
    await control.put.aio(f"status:{deployment}", {"state": "ended", "updatedAt": time.time()})


@app.function(image=portal_image, secrets=[runtime], region="ap-south", timeout=60,
              max_containers=1, retries=0)
async def open_window(minutes: int, prewarm_minutes: int):
    if not 3 <= minutes <= 120 or not 0 <= prewarm_minutes <= 30:
        raise ValueError("Use a 3-120 minute demo and 0-30 minutes of prewarm.")
    deployment = os.environ["QUEUE_DEPLOYMENT_ID"]
    now = time.time()
    record = {"startsAt": now + prewarm_minutes * 60,
              "endsAt": now + (prewarm_minutes + minutes) * 60,
              "slots": SLOTS, "createdAt": now}
    # Atomic insert is sufficient here: this immutable ID is used once, is not
    # deleted/reused, and never acts as a multi-key transactional queue lock.
    if not await control.put.aio(f"window:{deployment}", record, skip_if_exists=True):
        raise ValueError("This deployment already opened a window. Redeploy with a fresh ID for another demo.")
    call = None
    try:
        call = await demo_window.spawn.aio(deployment)
        await control.put.aio(f"call:{deployment}", call.object_id)
        await window_watchdog.spawn.aio(deployment)
    except BaseException:
        await control.put.aio(f"stop:{deployment}", True)
        if call is not None:
            await call.cancel.aio(terminate_containers=True)
        raise
    return record


@app.function(image=portal_image, secrets=[runtime], region="ap-south", timeout=60, retries=0)
async def close_window():
    deployment = os.environ["QUEUE_DEPLOYMENT_ID"]
    await control.put.aio(f"stop:{deployment}", True)
    call_id = await control.get.aio(f"call:{deployment}")
    if call_id:
        await modal.FunctionCall.from_id(call_id).cancel.aio(terminate_containers=True)
    await control.put.aio(f"status:{deployment}", {"state": "ended", "updatedAt": time.time()})


@app.function(image=portal_image, secrets=[runtime], region="ap-south", routing_region="ap-south",
              cpu=0.25, memory=512, max_containers=1, min_containers=0,
              scaledown_window=15, timeout=300)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import hmac
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def authorized(request):
        expected = os.environ.get("TRYON_TOKEN", "")
        return bool(expected) and hmac.compare_digest(request.headers.get("x-token", ""), expected)

    @api.get("/health")
    async def health():
        return {"ok": True, "gpu": "B200", "slots": SLOTS, "scheduled": True}

    @api.get("/")
    @api.get("/share.html")
    async def page():
        html = Path("/app/site/share.html").read_text(encoding="utf-8")
        html = html.replace('<html lang="en">', '<html lang="en" data-camera-sessions="1" data-queue-sessions="1">')
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @api.get("/demo/status")
    async def demo_status(request: Request):
        if not authorized(request):
            return JSONResponse({"message": "This demo needs its private access link."}, status_code=401)
        deployment = os.environ["QUEUE_DEPLOYMENT_ID"]
        record = await control.get.aio(f"window:{deployment}")
        if not record:
            return {"state": "closed", "message": "The next live demo has not started. You can still choose or prepare a garment."}
        if time.time() >= record["endsAt"] or await control.get.aio(f"stop:{deployment}", False):
            return {"state": "ended", "message": "This demo window has ended."}
        status = await control.get.aio(f"status:{deployment}", {"state": "starting"})
        if "updatedAt" in status and time.time() - status["updatedAt"] > 30:
            status = {"state": "failed", "message": "The live demo lost its GPU connection. Please try a later window."}
        return {**status, "windowId": deployment, "startsAt": record["startsAt"],
                "endsAt": record["endsAt"], "serverNow": time.time(), "slots": SLOTS}

    @api.post("/prepare")
    async def prepare(request: Request):
        if not authorized(request):
            return JSONResponse({"ok": False, "error": "Wrong or missing access token."}, status_code=401)
        picture = bytearray()
        async for chunk in request.stream():
            picture.extend(chunk)
            if len(picture) > 8 * 1024 * 1024:
                return JSONResponse({"ok": False, "error": "That picture is too large (8 MB at most)."}, status_code=413)
        try:
            async with httpx.AsyncClient(timeout=115) as client:
                response = await client.post(PREP_URL, content=bytes(picture),
                                             headers={"X-Token": os.environ["PREP_ACCESS_TOKEN"]})
            return Response(response.content, status_code=response.status_code, media_type="application/json")
        except httpx.HTTPError:
            return JSONResponse({"ok": False, "error": "Could not reach garment preparation. Please retry."}, status_code=502)

    api.mount("/", StaticFiles(directory="/app/site"), name="site")
    return api


@app.local_entrypoint()
def start(minutes: int = 15, prewarm_minutes: int = 20):
    from datetime import datetime, timedelta, timezone
    # Resolve the DEPLOYED function: spawning from this ephemeral CLI app would
    # otherwise tie the GPU's lifetime to `modal run` returning.
    record = modal.Function.from_name(APP_NAME, "open_window").remote(minutes, prewarm_minutes)
    ist = timezone(timedelta(hours=5, minutes=30))
    starts_at = datetime.fromtimestamp(record["startsAt"], ist).strftime("%d %b %Y, %I:%M %p IST")
    ends_at = datetime.fromtimestamp(record["endsAt"], ist).strftime("%d %b %Y, %I:%M %p IST")
    print(f"Scheduled one B200 with {record['slots']} slot(s). Demo: {starts_at} to {ends_at}.")
    print("Opening or joining the page does not start additional GPUs. Use ::stop to end this window early.")


@app.local_entrypoint()
def stop():
    modal.Function.from_name(APP_NAME, "close_window").remote()
    print("Demo leases revoked and cancellation requested. Verify the app has no GPU containers.")
