"""Check a running server: wait until the model is ready, send drawn shapes, receive pictures.

  TRYON_TOKEN=... python verify.py [http://127.0.0.1:7860]

Uses the single viewer slot, so run it before people connect. No camera, no saved pictures.
The first run compiles the model and can take a few minutes.
"""
import asyncio
import base64
import json
import os
from pathlib import Path
import struct
import sys
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import urlopen

import cv2
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent


def wait_ready(base, seconds=900):
    end = time.time() + seconds
    while time.time() < end:
        try:
            with urlopen(base + "/health", timeout=10) as response:
                health = json.load(response)
            if health.get("engine_error"):
                raise SystemExit("Engine error: " + str(health["engine_error"]))
            if health.get("engine_ready"):
                return
        except OSError:
            pass
        time.sleep(3)
    raise SystemExit("The model did not become ready. Read the server log.")


async def check(base, token):
    url = urlsplit(base)
    address = urlunsplit(("wss" if url.scheme == "https" else "ws", url.netloc, "/ws",
                          urlencode({"token": token, "sid": "verify"}), ""))
    garment = sorted((ROOT / "app/site/garments").glob("*.png"))[0]
    reference = "data:image/png;base64," + base64.b64encode(garment.read_bytes()).decode()
    pictures, stats = [], []
    async with websockets.connect(address, open_timeout=30, max_size=16 * 1024 * 1024) as ws:
        ready = json.loads(await asyncio.wait_for(ws.recv(), 30))
        if ready.get("type") != "ready":
            raise SystemExit("Server refused the connection: " + str(ready.get("message", ready.get("type"))))
        info = ready["info"]
        await ws.send(json.dumps({"type": "conditioning", "request_id": 1, "image": reference,
            "text": "The person is wearing the clothing item from the reference image. Keep the face, pose and background unchanged."}))

        async def send():
            i = 0
            while True:
                frame = np.full((432, 768, 3), 175, np.uint8)
                cv2.circle(frame, (384, 85), 48, (110, 150, 185), -1)
                cv2.rectangle(frame, (278, 133), (490, 420), (80, 80, 80), -1)
                cv2.line(frame, (278, 160), (220 + i % 12, 350), (110, 150, 185), 24)
                jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                await ws.send(struct.pack("<d", time.perf_counter() * 1000) + jpeg)
                i += 1
                await asyncio.sleep(0.08)

        sender = asyncio.create_task(send())
        end = time.time() + 600
        try:
            while time.time() < end and not (len(pictures) >= 40 and len(stats) >= 3):
                message = await asyncio.wait_for(ws.recv(), 600)
                if isinstance(message, str):
                    value = json.loads(message)
                    if value.get("type") == "stats":
                        stats.append(value)
                    elif value.get("type") == "error":
                        raise SystemExit("Server error: " + str(value.get("message")))
                    continue
                _, header, pose = struct.unpack("<4sII", message[:12])
                picture = cv2.imdecode(np.frombuffer(message[12 + header + pose:], np.uint8), cv2.IMREAD_COLOR)
                if picture is None or picture.shape != (432, 768, 3):
                    raise SystemExit("Received an invalid picture")
                pictures.append(float(picture.std()))
        finally:
            sender.cancel()
    if not pictures or max(pictures) < 2:
        raise SystemExit("No real picture received")
    last = stats[-1] if stats else {}
    print(json.dumps({"ok": True, "gpu": info.get("gpu_name"), "profile": info["v2_profile"]["name"],
        "pictures_received": len(pictures), "ai_pictures_per_second": last.get("generated_fps"),
        "frames_sent_per_second": last.get("out_fps"), "model_ms_per_picture": last.get("pipeline_ms"),
        "gpu_memory_mb": last.get("gpu_mem_mb")}, indent=2))


if __name__ == "__main__":
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860").rstrip("/")
    secret = os.environ.get("TRYON_TOKEN", "")
    if not secret:
        raise SystemExit("Set TRYON_TOKEN to the same value the server uses.")
    wait_ready(base)
    asyncio.run(check(base, secret))
