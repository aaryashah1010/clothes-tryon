"""Experimental one-B200 gateway: two isolated engines and server-owned turns.

Run only through cloud_modal/multi_user_trial.py for a bounded demo window.
The original live_server.py/tryon_server.py are imported as helpers, not modified.
Queue state has a single owner in this process. GPU failure ends the window;
there is deliberately no automatic retry that could create another paid GPU.
"""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import hmac
import json
import math
import os
from pathlib import Path
from queue import Full
import re
import struct
import threading
import time

from queued_engine import DEFAULT_PROMPT, FLUXRT_REVISION, QueuedEngine
from session_queue import QueuePolicy, SessionQueue


def create_app(args):
    import cv2
    import numpy as np
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from live_server import OutputPose, SysStats

    token = os.environ.get("TRYON_TOKEN", "")
    if not token:
        raise ValueError("TRYON_TOKEN is required for the queue demo.")
    config = json.loads((Path(os.environ["FLUXRT_DIR"]) / "configs/config_with_reference.json").read_text())
    config.update(default_prompt=DEFAULT_PROMPT, default_steps=args.steps,
                  resolution={"width": args.width, "height": args.height},
                  reference_image_resolution={"width": 512, "height": 512},
                  interpolation_exp=args.interp, enable_tiny_vae=True,
                  enable_spatial_cache=False, use_reference_image=True,
                  enable_flow_upscaler=False, enable_int8_quantization=False, compile_models=True)
    coordinator = SessionQueue(args.starts_at, args.ends_at, QueuePolicy(slots=args.slots))
    engines = []
    for index in range(args.slots):
        per_worker = {**config, "_compile_cache": f"/models/queue-cache/{FLUXRT_REVISION}/{args.width}x{args.height}/slot-{index}"}
        engines.append(QueuedEngine(index, per_worker, f"/tmp/tryon-queue/{args.window_id}"))
    controls: dict[str, tuple[str, WebSocket]] = {}
    streams: dict[int, tuple[str, WebSocket]] = {}
    booted: set[int] = set()
    failed: set[int] = set()
    boot_events = [asyncio.Event() for _ in engines]
    all_ready = False
    failure = ""
    sysstats = None

    async def close_socket(socket, code=4411):
        with suppress(Exception):
            await asyncio.wait_for(socket.close(code=code), 2)

    def actions():
        for action in coordinator.take_actions():
            index = action["slot"]
            if action["type"] == "clear":
                current = streams.get(index)
                if current and current[0] == action["epoch"]:
                    streams.pop(index, None)
                    asyncio.create_task(close_socket(current[1]))
            try:
                engines[index].command(action)
            except Full:
                # Fail closed; a slot cannot be reused before its reset ack.
                failed.add(index)

    async def ticker():
        nonlocal all_ready, failure
        while True:
            for index, engine in enumerate(engines):
                for message in engine.statuses():
                    if message["type"] == "ready":
                        booted.add(index)
                        boot_events[index].set()
                    elif message["type"] == "cleared":
                        coordinator.engine_ready(index, message["clear_epoch"])
                    elif message["type"] == "failed":
                        failed.add(index)
                        boot_events[index].set()
                    elif message["type"] in ("input_error", "garment_ok"):
                        slot = coordinator.slots[index]
                        if slot.identity and slot.epoch == message.get("epoch"):
                            coordinator.tickets[slot.identity].reason = (
                                "That garment could not be read. Choose another image."
                                if message["type"] == "input_error" else ""
                            )
                if engine.started and engine.process.exitcode is not None:
                    failed.add(index)
                    boot_events[index].set()
            if failed:
                failure = "An AI engine stopped. This demo window has ended."
                coordinator.finish()
            elif not all_ready and len(booted) == len(engines):
                all_ready = True
                for index in range(len(engines)):
                    coordinator.engine_ready(index)
            coordinator.tick(time.time())
            actions()
            await asyncio.sleep(0.1)

    async def warm():
        # Sequential compilation avoids CPU/cache/VRAM spikes during startup.
        for index, engine in enumerate(engines):
            if coordinator.ended:
                return
            engine.start()
            await boot_events[index].wait()
            if failed or coordinator.ended:
                return

    @asynccontextmanager
    async def lifespan(_):
        nonlocal sysstats
        sysstats = SysStats()
        ticking, warming = asyncio.create_task(ticker()), asyncio.create_task(warm())
        try:
            yield
        finally:
            coordinator.finish()
            actions()
            ticking.cancel()
            warming.cancel()
            await asyncio.gather(ticking, warming, return_exceptions=True)
            await asyncio.gather(*(asyncio.to_thread(e.stop) for e in engines))

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def allowed_origin(socket):
        expected = os.environ.get("QUEUE_PORTAL_ORIGIN", "")
        return not expected or socket.headers.get("origin") == expected

    def snapshot(identity):
        result = coordinator.snapshot(identity, time.time())
        if result["state"] in ("connecting", "live"):
            result["path"] = f"/slot/{result['slot']}"
        if failure:
            result["message"] = failure
        return result

    @api.get("/health")
    async def health():
        return {"ok": not failure, "state": "failed" if failure else "ended" if coordinator.ended else "ready" if all_ready else "warming",
                "readySlots": len(booted), "slots": args.slots,
                "startsAt": args.starts_at, "endsAt": args.ends_at}

    @api.websocket("/queue")
    async def queue_socket(socket: WebSocket):
        await socket.accept()
        identity = ""
        owner = ""
        try:
            first = await asyncio.wait_for(socket.receive_json(), 10)
            if not allowed_origin(socket) or not hmac.compare_digest(str(first.get("token", "")), token):
                await socket.close(code=4401)
                return
            identity, owner = str(first.get("identity", "")), str(first.get("client", ""))
            if first.get("type") != "join" or not all(re.fullmatch(r"[A-Za-z0-9_-]{24,96}", value) for value in (identity, owner)):
                await socket.close(code=4400)
                return
            current = controls.get(identity)
            if current:
                if current[0] != owner:
                    await socket.send_json({"state": "duplicate", "message": "Your session is open in another tab. Use that tab or close it first."})
                    await socket.close(code=4409)
                    return
                await close_socket(current[1], 4410)
            coordinator.join(identity, time.time())
            controls[identity] = (owner, socket)
            await socket.send_json(snapshot(identity))
            while controls.get(identity) == (owner, socket):
                try:
                    message = await asyncio.wait_for(socket.receive_json(), 1)
                    if len(json.dumps(message)) > 4096:
                        break
                    coordinator.heartbeat(identity, time.time())
                    if message.get("type") == "leave":
                        coordinator.leave(identity, time.time())
                        actions()
                        await socket.send_json(snapshot(identity))
                        break
                    if message.get("type") == "accept":
                        try:
                            coordinator.accept(identity, str(message.get("lease", "")), time.time())
                        except (ValueError, KeyError):
                            pass  # return the current state, never resurrect an old offer
                    elif message.get("type") == "join":
                        coordinator.join(identity, time.time())
                except asyncio.TimeoutError:
                    pass
                coordinator.tick(time.time())
                actions()
                await asyncio.wait_for(socket.send_json(snapshot(identity)), 2)
                if coordinator.ended:
                    break
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
            pass
        except ValueError as exc:
            with suppress(Exception):
                await socket.send_json({"state": "ended", "message": str(exc)})
        finally:
            if identity and controls.get(identity) == (owner, socket):
                controls.pop(identity, None)
                coordinator.disconnected(identity)
            await close_socket(socket, 1000)

    @api.websocket("/slot/{index}/ws")
    async def live_socket(socket: WebSocket, index: int):
        await socket.accept()
        epoch = socket.query_params.get("token", "")
        coordinator.tick(time.time())
        actions()
        ticket = coordinator.valid_stream(index, epoch, time.time())
        if not allowed_origin(socket) or not ticket:
            await socket.close(code=4411)
            return
        current = streams.get(index)
        if current:
            # Only the holder of THIS lease can replace its own stale stream;
            # a different viewer never passes valid_stream above.
            await close_socket(current[1], 4410)
        streams[index] = (epoch, socket)
        engine = engines[index]
        send_lock = asyncio.Lock()
        pose = None
        pose_lock = threading.Lock()
        pose_closed = False
        try:
            pose = await asyncio.to_thread(OutputPose, args.pose_model)
        except Exception:
            pass  # same supported browser-pose fallback as the original server

        def detect_pose(frame):
            with pose_lock:
                return b"" if pose_closed else pose.detect(frame)

        def close_pose():
            nonlocal pose_closed
            with pose_lock:
                pose_closed = True
                pose.lm.close()

        async def send(payload):
            async with send_lock:
                # Revocation is checked again after waiting for another writer.
                if streams.get(index) != (epoch, socket) or not coordinator.valid_stream(index, epoch, time.time()):
                    raise RuntimeError("Lease ended")
                operation = socket.send_bytes(payload) if isinstance(payload, bytes) else socket.send_json(payload)
                await asyncio.wait_for(operation, 2)

        info = {"server_pose": pose is not None, "steps": args.steps, "resolution": config["resolution"],
                "interpolation_factor": 2 ** args.interp, "interpolation_exp": args.interp,
                "reference_resolution": {"width": 512, "height": 512}, "queue_slot": index,
                "fluxrt_revision": FLUXRT_REVISION, "spatial_cache": False,
                "gpu_name": sysstats.gpu_name if sysstats else None}

        async def sender():
            interval = 1 / args.send_fps
            last_sent, stats_at, sent = 0.0, time.perf_counter(), 0
            while streams.get(index) == (epoch, socket) and coordinator.valid_stream(index, epoch, time.time()):
                batch = engine.newest_output()
                if batch is None or batch["epoch"] != epoch:
                    await asyncio.sleep(0.008)
                    continue
                if float(np.mean(batch["frames"][-1])) < 1:
                    continue  # blank output does not consume a user's turn
                if not coordinator.first_output(ticket.identity, epoch, time.time()):
                    break
                frames = batch["frames"]
                spacing = max(interval, min(batch["generation_ms"] / 1000 / len(frames), 0.25))
                for frame_number, frame in enumerate(frames):
                    delay = last_sent + spacing - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    if not coordinator.valid_stream(index, epoch, time.time()):
                        return
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    if not ok:
                        continue
                    timestamp = batch["previous_ts"] + (batch["ts"] - batch["previous_ts"]) * (frame_number + 1) / len(frames)
                    if pose is not None:
                        landmarks = await asyncio.to_thread(detect_pose, frame)
                        packet = struct.pack("<dI", timestamp, len(landmarks)) + landmarks + jpeg.tobytes()
                    else:
                        packet = struct.pack("<d", timestamp) + jpeg.tobytes()
                    await send(packet)
                    last_sent, sent = time.perf_counter(), sent + 1
                elapsed = time.perf_counter() - stats_at
                if elapsed >= 1:
                    await send({"type": "stats", **(sysstats.values if sysstats else {}),
                                "out_fps": round(sent / elapsed, 1), "slot": index,
                                "generated_fps": round(batch["generated"] / max(batch["generation_seconds"], 0.001), 2),
                                "generation_ms": round(batch["generation_ms"], 1),
                                "dropped": engine.dropped})
                    stats_at, sent = time.perf_counter(), 0

        async def receiver():
            while streams.get(index) == (epoch, socket) and coordinator.valid_stream(index, epoch, time.time()):
                message = await asyncio.wait_for(socket.receive(), 15)
                if message["type"] == "websocket.disconnect":
                    return
                raw = message.get("bytes")
                if raw and 8 < len(raw) <= 2 * 1024 * 1024:
                    timestamp = struct.unpack("<d", raw[:8])[0]
                    if math.isfinite(timestamp) and timestamp >= 0:
                        engine.offer(epoch, timestamp, raw[8:])
                        await send({"type": "ack", "ts": timestamp})
                text = message.get("text")
                if not text:
                    continue
                data = json.loads(text)
                kind = data.get("type")
                if kind == "ping":
                    await send({"type": "pong", "t": data.get("t")})
                elif kind == "prompt":
                    engine.command({"type": "prompt", "epoch": epoch, "text": str(data.get("text", ""))[:600]})
                elif kind == "garment":
                    engine.command({"type": "garment", "epoch": epoch, "image": str(data.get("image", ""))})

        tasks = []
        try:
            await send({"type": "ready", "width": args.width, "height": args.height, "info": info})
            tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError, Full, ValueError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if streams.get(index) == (epoch, socket):
                streams.pop(index, None)
            if pose is not None:
                await asyncio.to_thread(close_pose)
            await close_socket(socket)

    return api


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--slots", type=int, choices=(1, 2), default=2)
    parser.add_argument("--starts-at", type=float, required=True)
    parser.add_argument("--ends-at", type=float, required=True)
    parser.add_argument("--window-id", required=True)
    parser.add_argument("--width", type=int, default=432)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--interp", type=int, default=2)
    parser.add_argument("--jpeg-quality", type=int, default=78)
    parser.add_argument("--send-fps", type=int, default=20)
    parser.add_argument("--pose-model", default="/app/pose_landmarker_lite.task")
    args = parser.parse_args()
    if args.ends_at <= time.time() or not re.fullmatch(r"[A-Za-z0-9_-]{8,96}", args.window_id):
        parser.error("Use a future demo end and a valid window ID.")
    uvicorn.run(create_app(args), host="0.0.0.0", port=args.port, workers=1,
                access_log=False, ws_per_message_deflate=False,
                ws_max_size=8 * 1024 * 1024, ws_ping_interval=5, ws_ping_timeout=15)


if __name__ == "__main__":
    main()
