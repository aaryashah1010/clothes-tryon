"""Private, on-demand RTX PRO 6000 phone trial. Opening the page never calls the GPU.

Deploy with TRYON_TOKEN and PREP_ACCESS_TOKEN loaded from ignored tools/.env:
    python -m modal deploy cloud_modal/mobile_trial.py --profile aaryashah --env main

Only an authenticated Start-camera control socket spawns camera(). Its disconnect
cancels the GPU call with terminate_containers=True, including a queued startup.
The GPU also checks a short heartbeat lease and an absolute 20-minute deadline.
The existing B200 deployments and live_server.py are not changed by this app.
"""

import os
import pathlib
import secrets
import time

import modal

from cloud_modal.modal_app import FLUXRT, FLUX_OVERRIDES, MODELS, image as gpu_image, link_models, models

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Modal uploads this entrypoint as /root/mobile_trial.py. Explicitly ship the
# common image definition too, so both CPU and GPU containers can import it.
gpu_image = gpu_image.add_local_file(ROOT / "cloud_modal" / "modal_app.py", "/root/cloud_modal/modal_app.py")
APP_NAME = "fynd-tryon-rtx-phone"
MAX_SECONDS = 20 * 60
LEASE_SECONDS = 35
TOKEN = os.environ.get("TRYON_TOKEN", "")
PREP_TOKEN = os.environ.get("PREP_ACCESS_TOKEN", "")
PREP_URL = "https://aaryashah--fynd-tryon-prep-web.us-east.modal.run/prepare"
if modal.is_local() and (not TOKEN or not PREP_TOKEN):
    raise ValueError("Load TRYON_TOKEN and PREP_ACCESS_TOKEN from ignored tools/.env before deploying.")

app = modal.App(APP_NAME)
control = modal.Dict.from_name(f"{APP_NAME}-sessions", create_if_missing=True)
portal_secrets = modal.Secret.from_dict({"TRYON_TOKEN": TOKEN, "PREP_ACCESS_TOKEN": PREP_TOKEN})
portal_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.6", "httpx==0.28.1")
    .add_local_file(ROOT / "cloud_modal" / "modal_app.py", "/root/cloud_modal/modal_app.py")
    .add_local_dir(ROOT / "site" / "dist-share", "/app/site")
)


@app.function(
    image=gpu_image,
    gpu="RTX-PRO-6000",
    cpu=(8, 16),
    memory=(32 * 1024, 64 * 1024),
    region="ap-south",
    volumes={MODELS: models},
    timeout=MAX_SECONDS,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    retries=0,
)
async def camera(sid: str):
    import asyncio
    import signal
    import socket
    import subprocess

    config = await control.get.aio(f"config:{sid}")
    if not config:
        return

    async def leased() -> bool:
        heartbeat = await control.get.aio(f"heartbeat:{sid}", 0)
        revoked = await control.get.aio(f"stop:{sid}", False)
        return not revoked and time.time() < config["expires_at"] and time.time() - heartbeat < LEASE_SECONDS

    if not await leased():
        return  # the phone left while waiting for GPU capacity
    link_models()
    # Same model, steps, reference size and frame quality as the approved trial;
    # portrait resolution includes the whole upper body on a phone.
    args = "--steps 2 --tiny-vae --interp 2 --jpeg-quality 78 --send-fps 20 --width 432 --height 768".split()
    proc = subprocess.Popen(
        ["python", "-u", "/app/launch_live.py", *args,
         "--pose-model", "/app/pose_landmarker_lite.task"],
        cwd="/app",
        env={**os.environ, "TRYON_TOKEN": config["gpu_token"], "FLUX_OVERRIDES": FLUX_OVERRIDES},
        start_new_session=True,
    )
    try:
        await control.put.aio(f"status:{sid}", {"state": "warming"})
        # Check the lease throughout compilation, rather than blocking in a
        # long health request while the camera may already have been closed.
        while await leased():
            if proc.poll() is not None:
                raise RuntimeError("The live engine exited during startup.")
            try:
                with socket.create_connection(("127.0.0.1", 7860), timeout=0.2):
                    break
            except OSError:
                await asyncio.sleep(2)
        else:
            return
        async with modal.forward(7860) as tunnel:
            await control.put.aio(f"status:{sid}", {"state": "ready", "url": tunnel.url})
            while await leased():
                if proc.poll() is not None:
                    raise RuntimeError("The live engine stopped.")
                await asyncio.sleep(2)
    except Exception:
        # Do not return tracebacks, access tokens or environment values to browsers.
        await control.put.aio(f"status:{sid}", {"state": "error"})
        raise
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            await asyncio.to_thread(proc.wait, timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        # A single-use container is discarded when this invocation returns.


@app.function(
    image=portal_image,
    secrets=[portal_secrets],
    region="ap-south",
    routing_region="ap-south",
    cpu=0.25,
    memory=512,
    max_containers=1,
    min_containers=0,
    scaledown_window=15,
    timeout=MAX_SECONDS + 60,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import asyncio
    import hmac
    import json

    import httpx
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    start_lock = asyncio.Lock()

    def authorized(value: str) -> bool:
        expected = os.environ.get("TRYON_TOKEN", "")
        return bool(expected) and hmac.compare_digest(value, expected)

    async def end_session(sid: str):
        # Revocation survives a crashed portal; the GPU checks it independently.
        await control.put.aio(f"stop:{sid}", True)
        config = await control.get.aio(f"config:{sid}")
        if config and config.get("call_id"):
            await modal.FunctionCall.from_id(config["call_id"]).cancel.aio(terminate_containers=True)
        async with start_lock:
            if await control.get.aio("active") == sid:
                await control.pop.aio("active", None)

    @api.get("/health")
    async def health():
        return {"ok": True, "gpu": "RTX-PRO-6000", "region": "ap-south", "on_demand": True}

    @api.get("/")
    @api.get("/share.html")
    async def page():
        html = pathlib.Path("/app/site/share.html").read_text(encoding="utf-8")
        html = html.replace('<html lang="en">', '<html lang="en" data-camera-sessions="1">')
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @api.websocket("/session")
    async def session(ws: WebSocket):
        await ws.accept()
        sid = None
        try:
            first = await asyncio.wait_for(ws.receive_json(), timeout=10)
            if first.get("type") != "start" or not authorized(str(first.get("token", ""))):
                await ws.send_json({"state": "error", "message": "This link needs its private access token."})
                await ws.close(code=4401)
                return
            # Atomic Dict reservation also protects against overlapping portal
            # containers during a deployment or a restart.
            sid = secrets.token_urlsafe(24)
            async with start_lock:
                active = await control.get.aio("active")
                if active:
                    heartbeat = await control.get.aio(f"heartbeat:{active}", 0)
                    previous = await control.get.aio(f"config:{active}")
                    if previous and time.time() - heartbeat < LEASE_SECONDS and time.time() < previous["expires_at"]:
                        sid = None
                        await ws.send_json({"state": "error", "message": "A camera session is already running. Stop it first."})
                        await ws.close(code=4409)
                        return
                    await control.put.aio(f"stop:{active}", True)
                    if previous and previous.get("call_id"):
                        await modal.FunctionCall.from_id(previous["call_id"]).cancel.aio(terminate_containers=True)
                    await control.pop.aio("active", None)
                if not await control.put.aio("active", sid, skip_if_exists=True):
                    sid = None
                    await ws.send_json({"state": "error", "message": "The trial is busy. Try again shortly."})
                    await ws.close(code=4409)
                    return
                config = {
                    "expires_at": time.time() + MAX_SECONDS,
                    "gpu_token": secrets.token_urlsafe(32),
                    "stop_key": secrets.token_urlsafe(32),
                }
                await control.put.aio(f"config:{sid}", config)
                await control.put.aio(f"heartbeat:{sid}", time.time())
                await ws.send_json({"state": "starting", "sid": sid, "stopKey": config["stop_key"], "expiresAt": config["expires_at"]})
                call = await camera.spawn.aio(sid)
                config["call_id"] = call.object_id
                await control.put.aio(f"config:{sid}", config)

            last_state = "starting"
            last_heartbeat = time.monotonic()
            while time.time() < config["expires_at"]:
                if await control.get.aio(f"stop:{sid}", False):
                    break
                try:
                    message = await asyncio.wait_for(ws.receive_json(), timeout=3)
                    if message.get("type") == "stop":
                        break
                    if message.get("type") == "heartbeat":
                        last_heartbeat = time.monotonic()
                        await control.put.aio(f"heartbeat:{sid}", time.time())
                except asyncio.TimeoutError:
                    pass
                if time.monotonic() - last_heartbeat > LEASE_SECONDS:
                    break
                status = await control.get.aio(f"status:{sid}", {"state": "starting"})
                if status["state"] != last_state:
                    last_state = status["state"]
                    payload = {**status, "expiresAt": config["expires_at"]}
                    if status["state"] == "ready":
                        payload["token"] = config["gpu_token"]
                    if status["state"] == "error":
                        payload["message"] = "The GPU could not start. Please try again later."
                    await ws.send_json(payload)
                    if status["state"] == "error":
                        break
                # Surface capacity, timeout and infrastructure failures without
                # waiting for the whole lease. This never starts another GPU.
                try:
                    await call.get.aio(timeout=0)
                except TimeoutError:
                    # SDK FunctionCall.get(timeout=0) raises Python's built-in
                    # TimeoutError while a call is queued or still running.
                    # modal.exception.TimeoutError is a different class and
                    # would incorrectly send a terminal error to the phone.
                    continue
                except Exception as exc:
                    print("Phone camera call failed:", call.object_id, type(exc).__module__ + "." + type(exc).__name__, flush=True)
                    await ws.send_json({"state": "error", "message": "The GPU session ended. Please try again later."})
                    break
                else:
                    break
            else:
                await ws.send_json({"state": "error", "message": "The 20-minute trial ended and the GPU is stopping. Press Start camera for a new session."})
        except (WebSocketDisconnect, asyncio.TimeoutError):
            pass
        finally:
            if sid:
                # Cancellation also removes requests still waiting for capacity.
                # Keep the reservation if cancellation fails; the next Start can
                # recover it after the independently enforced heartbeat expiry.
                await asyncio.shield(end_session(sid))
            try:
                await ws.send_json({"state": "stopped"})
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    @api.post("/session/stop")
    async def stop_session(request: Request):
        # sendBeacon on pagehide is a fallback when a phone suspends WebSockets.
        if int(request.headers.get("content-length", "0")) > 1024:
            return Response(status_code=413)
        try:
            body = json.loads(await request.body())
            sid = str(body.get("sid", ""))
            config = await control.get.aio(f"config:{sid}")
            if not config or not hmac.compare_digest(str(body.get("key", "")), config["stop_key"]):
                return Response(status_code=401)
            await end_session(sid)
        except (ValueError, TypeError):
            return Response(status_code=400)
        return {"ok": True}

    @api.post("/prepare")
    async def prepare(request: Request):
        # Garment preparation stays available without allocating a live GPU.
        # The existing prep service currently uses US East + OpenAI, not India.
        if not authorized(request.headers.get("x-token", "")):
            return JSONResponse({"ok": False, "error": "Wrong or missing access token."}, status_code=401)
        picture = bytearray()
        async for chunk in request.stream():
            picture.extend(chunk)
            if len(picture) > 8 * 1024 * 1024:
                return JSONResponse({"ok": False, "error": "That picture is too large (8 MB at most)."}, status_code=413)
        try:
            async with httpx.AsyncClient(timeout=115) as client:
                result = await client.post(
                    PREP_URL, content=bytes(picture),
                    headers={"X-Token": os.environ.get("PREP_ACCESS_TOKEN", "")},
                )
            return Response(result.content, status_code=result.status_code, media_type="application/json")
        except httpx.HTTPError:
            return JSONResponse({"ok": False, "error": "Could not reach garment preparation. Try again."}, status_code=502)

    # No GPU URL is embedded in static assets. It exists only during a lease.
    api.mount("/", StaticFiles(directory="/app/site"), name="site")
    return api
