"""Replay the SAME saved camera clip to an explicitly approved running H100.

Default prints a plan and makes no network request. Numeric metrics only;
output images are saved only with --save-frames. This is receive latency,
not browser capture-to-display latency. Use a raw camera clip, not a phone
filming a laptop display.
"""
from pathlib import Path
import argparse, asyncio, base64, json, os, ssl, struct, time
from urllib.parse import urlsplit, urlunsplit, urlencode, parse_qsl

async def replay(args):
    import certifi, cv2, websockets
    token = os.environ.get("V2_VIEWER_TOKEN")
    if not token: raise ValueError("Set V2_VIEWER_TOKEN locally; do not paste it into source")
    url = urlsplit(args.server)
    if url.scheme != "https" or not url.hostname or url.username or url.password:
        raise ValueError("Use the private HTTPS H100 server origin")
    url = url._replace(scheme="wss", path="/ws", fragment="", query=urlencode({"token": token, "sid": "v2-replay"}))
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened(): raise ValueError("Cannot open the raw saved camera clip")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = min(args.seconds, frames / fps)
    samples, stats, source_frames = [], [], {}
    approved_revision, epoch = None, None
    acknowledged = asyncio.Event()
    try:
        async with websockets.connect(urlunsplit(url), ssl=ssl.create_default_context(cafile=certifi.where()),
            compression=None, max_size=8 * 1024 * 1024, open_timeout=30) as ws:
            while True:
                message = await asyncio.wait_for(ws.recv(), timeout=30)
                if not isinstance(message, str): continue
                ready = json.loads(message)
                if ready.get("type") in ("error", "busy"): raise RuntimeError("H100 session not available")
                if ready.get("type") == "ready": break
            info = ready.get("info", {})
            if info.get("protocol") != "fynd-v2-frame-1" or info.get("v2_profile", {}).get("name") != args.profile:
                raise RuntimeError("Wrong H100 experiment/profile; no replay sent")
            garment = base64.b64encode(args.garment.read_bytes()).decode()
            await ws.send(json.dumps({"type": "conditioning", "request_id": 1,
                "image": garment, "text": "The person is wearing the clothing item from the reference image. Keep the face, pose and background unchanged."}))
            async def receive():
                nonlocal approved_revision, epoch
                async for packet in ws:
                    arrived = time.perf_counter() * 1000
                    if isinstance(packet, str):
                        m = json.loads(packet)
                        if m.get("type") == "conditioning_ok":
                            approved_revision, epoch = m["revision"], m["epoch"];acknowledged.set()
                        elif m.get("type") == "stats": stats.append(m)
                        elif m.get("type") == "error": raise RuntimeError(m.get("message", "Engine error"))
                        continue
                    if len(packet) < 12: continue
                    magic, meta_n, pose_n = struct.unpack_from("<4sII", packet)
                    if magic != b"FV2\0" or meta_n > 8192 or pose_n > 528 or 12 + meta_n + pose_n >= len(packet):
                        raise RuntimeError("Malformed V2 output packet")
                    meta = json.loads(packet[12:12 + meta_n])
                    if meta["epoch"] != epoch or meta["conditioning_revision"] != approved_revision: continue
                    original = meta["interpolation_index"] + 1 == meta["interpolation_count"]
                    samples.append({**meta, "source_video_frame": source_frames.get(meta["source_ts"]),
                                    "previous_source_video_frame": source_frames.get(meta["previous_source_ts"]),
                                    "capture_to_receive_ms": round(arrived - meta["source_ts"], 2),
                                    "original_not_interpolated": original})
                    if args.save_frames and original and sum(s["original_not_interpolated"] for s in samples) <= args.save_frames:
                        args.output.mkdir(parents=True, exist_ok=True)
                        (args.output / f"result-{int(meta['generated_seq']):05d}.jpg").write_bytes(packet[12 + meta_n + pose_n:])
            reader = asyncio.create_task(receive())
            try:
                await asyncio.wait_for(acknowledged.wait(), timeout=30)
                started, index, last_ping = time.perf_counter(), 0, 0.
                while time.perf_counter() - started < duration:
                    if reader.done(): await reader
                    target = min(frames - 1, int((time.perf_counter() - started) * fps))
                    if target > index: capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ts = time.perf_counter() * 1000
                    ok, bgr = capture.read()
                    if not ok: break
                    index = target + 1
                    h, w = bgr.shape[:2]; ratio = 768 / 432
                    if w / h > ratio:
                        crop_w = round(h * ratio);x = (w - crop_w) // 2;bgr = bgr[:, x:x + crop_w]
                    else:
                        crop_h = round(w / ratio);y = (h - crop_h) // 2;bgr = bgr[y:y + crop_h]
                    bgr = cv2.resize(bgr, (768,432), interpolation=cv2.INTER_AREA)
                    source_frames[ts] = target
                    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY,75])
                    if ok: await ws.send(struct.pack("<d", ts) + encoded.tobytes())
                    if time.perf_counter() - last_ping > 2:
                        await ws.send(json.dumps({"type":"ping","t":time.perf_counter()*1000}));last_ping=time.perf_counter()
                    await asyncio.sleep(max(0, started + index / fps - time.perf_counter()))
                await asyncio.sleep(min(5, args.seconds))
            finally:
                reader.cancel();await asyncio.gather(reader, return_exceptions=True)
    finally:
        capture.release()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"schema":"fynd-v2-saved-replay-1","profile":args.profile,"source":args.video.name,
        "garment":args.garment.name,"samples":samples,"stats":stats,"output_frames_explicitly_requested":args.save_frames,
        "received_output":bool(samples),"source_timestamp_to_video_frame":source_frames,"note":"Capture-to-receive only, not browser display latency; includes any startup delay. No accuracy score."}
    (args.output / "report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Saved numeric replay report; received",len(samples),"frames.")

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--video",type=Path,required=True);ap.add_argument("--garment",type=Path,required=True)
    ap.add_argument("--profile",choices=("baseline","latency","latency_4x","stability"),default="latency")
    ap.add_argument("--server",default="");ap.add_argument("--seconds",type=int,choices=range(1,121),default=30)
    ap.add_argument("--connect-approved-run",action="store_true");ap.add_argument("--save-frames",type=int,choices=range(0,11),default=0)
    ap.add_argument("--output",type=Path,default=Path(__file__).parent/".runtime/replay")
    args=ap.parse_args()
    if not args.connect_approved_run:
        print(json.dumps({"network_requested":False,"gpu_started":False,"profile":args.profile,
            "video":str(args.video),"garment":str(args.garment),"seconds":args.seconds},indent=2))
    else: asyncio.run(replay(args))
