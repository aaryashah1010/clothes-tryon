"""Bounded synthetic FLUX throughput probe; always stop the isolated trial app.

Deploy a separate app named fynd-tryon-trial-... first. Example:
    python tools/probe_lower_gpu.py --app fynd-tryon-trial-rtx6000 \
        --host aaryashah--fynd-tryon-trial-rtx6000-live.ap-south.modal.run

The access token is loaded from ignored tools/.env, never from CLI arguments.
This sends synthetic moving shapes, not a person: it cannot assess try-on quality.
"""
import argparse
import asyncio
import base64
import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import ssl
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read_token():
    for line in reversed((ROOT / "tools/.env").read_text(encoding="utf-8-sig").splitlines()):
        if line.startswith("TRYON_TOKEN="):
            token = line.split("=", 1)[1].strip().strip("\"'")
            if token:
                return token
    raise ValueError("TRYON_TOKEN is missing from tools/.env")


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, math.ceil(len(values) * p) - 1)], 2)


async def probe(args, report, token):
    import certifi
    import cv2
    import numpy as np
    import websockets

    garment = (ROOT / "site/public/garments/tee-doodle-yellow.png").read_bytes()
    frame_width = getattr(args, "width", 768)
    frame_height = getattr(args, "height", 432)
    tls = ssl.create_default_context(cafile=certifi.where())
    url = f"wss://{args.host}/ws?token={token}&sid=lower-gpu-probe"
    begin = time.monotonic()
    async with websockets.connect(url, ssl=tls, open_timeout=args.max_minutes * 60,
                                  max_size=None, ping_interval=None, close_timeout=5) as ws:
        await ws.send(json.dumps({"type": "garment", "image": base64.b64encode(garment).decode()}))
        report["connected_after_s"] = round(time.monotonic() - begin, 2)
        start = time.monotonic()
        first = None
        sample_first = None
        next_progress = start + 30
        last_gpu_util = 0
        startup_packets = 0
        last = None
        packets = 0
        frame_ages = []
        ack_round_trips = []
        inflight = {}
        stats = []
        done = asyncio.Event()

        async def sender():
            while not done.is_set():
                # Match the browser's four-frame acknowledgement window to avoid input backlog.
                if len(inflight) >= 4:
                    await asyncio.sleep(0.01)
                    continue
                t = time.monotonic() - start
                picture = np.full((frame_height, frame_width, 3), 90, np.uint8)
                cv2.circle(picture, (int(frame_width * (.5 + .24 * math.sin(t * 2))), frame_height // 2),
                           round(min(frame_width, frame_height) * .17), (40, 90, 200), -1)
                ok, jpeg = cv2.imencode(".jpg", picture)
                if not ok:
                    raise RuntimeError("Synthetic JPEG encoding failed")
                timestamp = time.time() * 1000
                inflight[timestamp] = time.monotonic()
                await ws.send(struct.pack("<d", timestamp) + jpeg.tobytes())
                await asyncio.sleep(0.05)

        task = asyncio.create_task(sender())
        try:
            while first is None or time.monotonic() - first < args.seconds + 15:
                if time.monotonic() >= next_progress:
                    print("Waiting for nonblank GPU output" if first is None else "Sampling after warm-up",
                          f"({int(time.monotonic() - start)}s connected)", flush=True)
                    next_progress = time.monotonic() + 30
                if task.done():
                    task.result()
                try:
                    message = await asyncio.wait_for(ws.recv(), 2)
                except asyncio.TimeoutError:
                    continue
                if isinstance(message, bytes):
                    now = time.monotonic()
                    if first is None:
                        startup_packets += 1
                        offset = 8
                        if report.get("server_info", {}).get("server_pose"):
                            if len(message) < 12:
                                continue
                            offset = 12 + struct.unpack("<I", message[8:12])[0]
                        decoded = cv2.imdecode(np.frombuffer(message[offset:], dtype=np.uint8), cv2.IMREAD_COLOR)
                        # The live server emits unchanged black keep-alive frames while the model loads.
                        if decoded is None or decoded.std() < 8 or last_gpu_util < 5:
                            continue
                        first = now
                        print("Nonblank GPU output received; allowing 15 seconds to settle.", flush=True)
                    if now - first < 15:
                        continue
                    sample_first = sample_first if sample_first is not None else now
                    last = now
                    packets += 1
                    if len(message) > 8:
                        age = time.time() * 1000 - struct.unpack("<d", message[:8])[0]
                        if age >= 0:
                            frame_ages.append(age)
                else:
                    data = json.loads(message)
                    kind = data.get("type")
                    if kind == "ready":
                        report["server_info"] = data.get("info", {})
                    elif kind == "ack":
                        sent_at = inflight.pop(data.get("ts"), None)
                        if sent_at is not None and first is not None and time.monotonic() - first >= 15:
                            ack_round_trips.append((time.monotonic() - sent_at) * 1000)
                    elif kind == "stats":
                        last_gpu_util = data.get("gpu_util", 0)
                        if first is not None and time.monotonic() - first >= 15:
                            stats.append(data)
                    elif kind in ("error", "busy"):
                        raise RuntimeError(f"Server returned {kind}")
        finally:
            done.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        report.update({
            "first_nonblank_gpu_output_after_connect_s": round(first - start, 2) if first else None,
            "startup_packets_excluded": startup_packets,
            "settle_seconds": 15,
            "max_inflight": 4,
            "packets_received": packets,
            "received_fps": round((packets - 1) / (last - sample_first), 2) if packets > 1 and last > sample_first else None,
            "frame_timestamp_age_ms_p50": percentile(frame_ages, .50),
            "frame_timestamp_age_ms_p95": percentile(frame_ages, .95),
            "ack_round_trip_ms_p50": percentile(ack_round_trips, .50),
            "ack_round_trip_ms_p95": percentile(ack_round_trips, .95),
            "peak_sampled_gpu_memory_mb": max((s.get("gpu_mem_mb", 0) for s in stats), default=None),
            "server_output_fps_p50": percentile([s["out_fps"] for s in stats if "out_fps" in s], .50),
            "stats_samples": stats,
            "measurement_note": "Synthetic motion only. Packets may include interpolated frames; base_fps_est is not a direct model FPS measurement. Timestamp age is not motion-to-photon latency. No garment-quality claim.",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True)
    parser.add_argument("--host", required=True, help="Mumbai Modal host, without scheme or access token")
    parser.add_argument("--profile", default="aaryashah")
    parser.add_argument("--env", default="main")
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--max-minutes", type=int, default=20, choices=range(1, 21))
    args = parser.parse_args()
    if not re.fullmatch(r"fynd-tryon-trial-[a-z0-9-]+", args.app):
        parser.error("Only a separate fynd-tryon-trial-... app may be stopped by this tool")
    expected_host = f"{args.profile}--{args.app}-live.ap-south.modal.run"
    if args.host != expected_host:
        parser.error(f"Host must match the isolated Mumbai app: {expected_host}")
    if not 5 <= args.seconds <= 120:
        parser.error("--seconds must be between 5 and 120")
    token = read_token()
    report = {"app": args.app, "host": args.host, "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    exit_code = 0
    try:
        asyncio.run(asyncio.wait_for(probe(args, report, token), timeout=args.max_minutes * 60))
    except Exception as error:
        report["failure_type"] = type(error).__name__  # never print exception URLs containing credentials
        print("Probe failed:", type(error).__name__, flush=True)
        exit_code = 1
    finally:
        print("Stopping isolated trial app:", args.app, flush=True)
        stop_cmd = [sys.executable, "-m", "modal", "app", "stop", args.app, "--yes",
                    "--env", args.env, "--profile", args.profile]
        report["app_stopped"] = False
        for _ in range(3):
            try:
                result = subprocess.run(stop_cmd, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"},
                                        timeout=45, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if result.returncode == 0:
                    report["app_stopped"] = True
                    break
            except subprocess.TimeoutExpired:
                pass
        if not report["app_stopped"]:
            print("CLEANUP FAILED: stop this trial app in Modal immediately.", flush=True)
            exit_code = 2
        output = ROOT / "benchmarks" / f"{args.app}-{time.time_ns()}.json"
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Report:", output, flush=True)
        print(json.dumps({k: v for k, v in report.items() if k not in ("stats_samples", "server_info")}, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
