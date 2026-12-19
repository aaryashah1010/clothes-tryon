"""V2 B200-match H100-only live server; source snapshot retained in ../project/server/.

Based on latency_stability/server_h100.py with:
- default profile "baseline" (the B200-style display values),
- a GPU-resident text encoder (set by launch.py / config.py),
- the Step 4 switches: --pose-mode on_demand (body pose only when the page
  needs it) and the engine switches passed through V2_B200_SWITCHES.

Camera upload: float64 capture timestamp followed by JPEG.
V2 result: FV2\0 magic, uint32 JSON-header size, uint32 pose size, source
metadata JSON, optional float32 pose and JPEG. This protocol is deliberately
separate from the B200/original V2 demo. Input/output provenance and garment
revision fences are supplied by engine.py. No webcam frames are stored.
"""
import argparse
import asyncio
import base64
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

FLUXRT_DIR = os.environ.get("FLUXRT_DIR", "/workspace/FluxRT")
TOKEN = os.environ.get("TRYON_TOKEN", "")
DEFAULT_PROMPT = (
    "The person is wearing the clothing item from the reference image. "
    "Keep the face, pose and background unchanged."
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--also-port", type=int, default=None, help="listen on a second port too (e.g. a direct TCP port)")
    ap.add_argument("--steps", type=int, default=None, help="denoising steps per frame (config default 2)")
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--interp", type=int, default=None, help="RIFE interpolation exponent: 0=off, 1=x2, 2=x4")
    ap.add_argument("--int8", action="store_true", help="needs the FLUX.2-klein-4B-int8 folder")
    ap.add_argument("--tiny-vae", action="store_true")
    ap.add_argument("--no-compile", action="store_true", help="faster start, slower frames")
    ap.add_argument("--send-fps", type=float, default=30.0, help="max frames/s sent to the browser")
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--pose-model", default="/workspace/pose_landmarker_lite.task",
                    help="MediaPipe pose model; the body in each AI picture is found here, not in the browser")
    ap.add_argument("--no-server-pose", action="store_true")
    ap.add_argument("--pose-mode", choices=("sync", "on_demand"), default="sync",
                    help="sync: pose before every send (B200 behaviour). on_demand: only when the page says it needs it")
    ap.add_argument("--fade-default", type=int, choices=(0, 80, 150, 250), default=None,
                    help="crossfade the page uses unless the link overrides it (profile value when unset; "
                         "0 removed the motion ghosting in the 10 Dec tests at unchanged speed)")
    ap.add_argument("--site", default=None, help="folder with the built share page, served at /")
    return ap.parse_args()


def apply_fade_default(profile: dict, fade) -> dict:
    """A fixed page crossfade shipped as the default; None keeps the profile's own value."""
    if fade is None:
        return profile
    if fade not in (0, 80, 150, 250):
        raise ValueError("fade default must be 0, 80, 150 or 250")
    return {**profile, "blend_max_ms": fade, "adaptive_blend": False}


def pose_should_run(pose_mode: str, page_needs_pose: bool) -> bool:
    """Pure gate for the Step 4 pose switch; sync always runs (B200 behaviour)."""
    return pose_mode == "sync" or bool(page_needs_pose)


def build_config(args) -> str:
    with open(os.path.join(FLUXRT_DIR, "configs", "config_with_reference.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["default_prompt"] = DEFAULT_PROMPT
    from config import load_profile, load_switches
    cfg["v2_profile"] = apply_fade_default(load_profile(os.environ.get("V2_H100_PROFILE", "baseline")),
                                           args.fade_default)
    cfg["v2_switches"] = load_switches(json.loads(os.environ.get("V2_B200_SWITCHES", "{}") or "{}"))
    cfg["v2_pose_model"] = os.path.abspath(args.pose_model)
    cfg.update(enable_spatial_cache=False,
               reference_image_resolution={"height": 512, "width": 512})
    cfg["use_reference_image"] = True
    if args.steps is not None:
        cfg["default_steps"] = args.steps
    if args.height is not None:
        cfg["resolution"]["height"] = args.height
    if args.width is not None:
        cfg["resolution"]["width"] = args.width
    if args.interp is not None:
        cfg["interpolation_exp"] = args.interp
    if args.int8:
        cfg["enable_int8_quantization"] = True
    if args.tiny_vae:
        cfg["enable_tiny_vae"] = True
    if args.no_compile:
        cfg["compile_models"] = False
    p = cfg["v2_profile"]
    cfg.update(default_steps=p["steps"], resolution={"height": p["height"], "width": p["width"]},
               interpolation_exp=p["interpolation_exponent"], enable_int8_quantization=False,
               enable_tiny_vae=True, compile_models=True)
    path = os.path.join(tempfile.gettempdir(), "live_tryon_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print("config:", json.dumps({k: cfg[k] for k in ("default_steps", "resolution", "interpolation_exp",
                                                      "enable_int8_quantization", "enable_tiny_vae",
                                                      "compile_models", "v2_switches")}))
    return path


class SysStats:
    """Once a second: GPU load (nvidia-smi), CPU use of this server and its model processes, and how many model
    engine processes exist (a leftover engine from an earlier run slows everything down)."""

    def __init__(self):
        self.values = {}
        self.gpu_name = None
        self._gpu_ok = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _gpu(self):
        if not self._gpu_ok:
            return {}
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,clocks.sm,power.draw,memory.used,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
            ).stdout.strip().splitlines()[0]
            name, util, clock, power, mem, temp = [x.strip() for x in out.split(",")]
            self.gpu_name = name
            return {"gpu_util": float(util), "gpu_clock_mhz": float(clock), "gpu_power_w": float(power),
                    "gpu_mem_mb": float(mem), "gpu_temp_c": float(temp)}
        except Exception:
            self._gpu_ok = False
            return {}

    def _loop(self):
        try:
            import psutil
        except Exception:
            psutil = None
        procs = {}
        n = 0
        while True:
            v = self._gpu()
            if psutil:
                try:
                    me = psutil.Process()
                    group = [me] + me.children(recursive=True)
                    total = 0.0
                    for pr in group:
                        if pr.pid not in procs:
                            procs[pr.pid] = pr
                            pr.cpu_percent(None)
                        total += procs[pr.pid].cpu_percent(None)
                    v["cpu_percent"] = round(total, 1)
                    v["server_child_procs"] = len(group) - 1
                    v["load_avg_1m"] = round(os.getloadavg()[0], 1) if hasattr(os, "getloadavg") else None
                    if n % 2 == 0:
                        v["spawn_procs"] = sum(
                            1 for pr in psutil.process_iter(["cmdline"])
                            if "spawn_main" in " ".join(pr.info.get("cmdline") or [])
                        )
                    else:
                        v["spawn_procs"] = self.values.get("spawn_procs")
                    v["cpu_count"] = psutil.cpu_count()
                except Exception:
                    pass
            self.values = v
            n += 1
            time.sleep(1.0)


class Live:
    """Thread-safe access to FluxRT's shared input/output tensors.

    Camera frames never queue: the network side drops each one into a single slot (replacing any older frame
    that has not been fed yet) and a feeder thread feeds only the newest.
    """

    def __init__(self, sp, crop):
        self.sp = sp
        self.crop = crop
        self.inp = sp.get_input_tensor()
        self.out = sp.get_output_tensor()
        r = sp.get_resolution()
        self.h, self.w = r["height"], r["width"]
        self.lock = threading.Lock()
        self.last_in_ts = 0.0
        self.busy = False
        self.active_ws = None
        self.session_id = 0
        self.frames_in = 0
        self.slot = None  # (jpeg, client_ts, arrival_time)
        self.slot_lock = threading.Lock()
        self.slot_event = threading.Event()
        self.dropped = 0
        self.feed_ms = 0.0
        self.read_ms = 0.0
        self.wait_ms = 0.0  # how long the newest fed frame sat in the slot
        self.first_fed = None  # when this session's first camera frame reached the model
        self.last_msg = 0.0  # when the active page last sent anything (tells a live session from a dead one)
        self.active_sid = ""  # the active page's own id, so it can reconnect to itself
        self.pose_needed = True  # on_demand mode: the page says whether it needs the body pose

    def blank(self, expected_session_id=None) -> None:
        """Clear only the camera session that requested this reset."""
        with self.lock:
            if expected_session_id is not None and self.session_id != expected_session_id:
                return
            with self.slot_lock:
                self.slot = None
                self.slot_event.clear()
            self.sp.begin_session()
            self.last_in_ts = 0.
            self.first_fed = None

    def offer(self, jpeg: bytes, ts: float) -> None:
        with self.slot_lock:
            if self.slot is not None:
                self.dropped += 1
            self.slot = (jpeg, ts, time.perf_counter(), self.sp.session_epoch)
            self.slot_event.set()

    def feeder_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if not self.slot_event.wait(0.2):
                continue
            with self.slot_lock:
                item, self.slot = self.slot, None
                self.slot_event.clear()
            if item is None:
                continue
            jpeg, ts, arrived, epoch = item
            t = time.perf_counter()
            self.wait_ms = self.wait_ms * 0.8 + (t - arrived) * 1000 * 0.2
            try:
                self.feed(jpeg, ts, epoch)
            except Exception as e:  # one bad frame must not stop the session
                print("feed error:", e)
            self.feed_ms = self.feed_ms * 0.8 + (time.perf_counter() - t) * 1000 * 0.2

    def feed(self, jpeg: bytes, ts: float, epoch: int) -> None:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)  # BGR, as FluxRT expects
        if frame is None:
            return
        frame = self.crop(frame, self.h, self.w)
        if frame.shape[0] != self.h or frame.shape[1] != self.w:
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        with self.lock:
            if not self.sp.offer_frame(np.ascontiguousarray(frame), ts, epoch):
                return
            self.last_in_ts = ts
        if self.first_fed is None:
            self.first_fed = time.perf_counter()
        self.frames_in += 1

    def read(self):
        t = time.perf_counter()
        result = self.sp.read_result()
        self.read_ms = self.read_ms * .8 + (time.perf_counter() - t) * 1000 * .2
        return result

    def set_conditioning(self, b64, prompt, expected_session_id):
        raw = base64.b64decode(b64.split(",", 1)[-1], validate=True)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("Garment image is too large")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.size > 4096 * 4096 * 4:
            raise ValueError("Unreadable or oversized garment")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:
            alpha = image[:, :, 3:4].astype(np.float32) / 255
            image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        with self.lock:
            if self.session_id != expected_session_id:
                return None
            return self.sp.set_conditioning(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), str(prompt or DEFAULT_PROMPT)[:600])


class OutputPose:
    """Finds the body in each AI picture. The browser bends the garment from this pose to the live one
    (time-warp); doing it here keeps that work off weak laptops and phones, and this CPU is mostly idle."""

    def __init__(self, model_path: str):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,  # tracks between frames: cheaper than detecting each time
            num_poses=1))
        self.last_ms = 0
        self.ms = 0.0

    def detect(self, bgr: np.ndarray) -> bytes:
        t = time.perf_counter()
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.last_ms = max(int(time.monotonic() * 1000), self.last_ms + 1)
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.last_ms)
        out = b""
        if res.pose_landmarks:
            vals = []
            for p in res.pose_landmarks[0]:
                vals += [p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0]
            out = struct.pack(f"<{len(vals)}f", *vals)
        self.ms = self.ms * 0.9 + (time.perf_counter() - t) * 100.0
        return out


def main():
    args = parse_args()
    args.jpeg_quality, args.send_fps = 92, 20
    if args.int8: raise ValueError("INT8 is outside this H100 experiment")
    if args.site:
        args.site = os.path.abspath(args.site)  # before the chdir below
    os.chdir(FLUXRT_DIR)  # FluxRT resolves model folders relative to its repo root
    sys.path.insert(0, FLUXRT_DIR)
    # torch.compile recompiles for every new input size; the default limit (8) is hit quickly here and
    # the model then falls back to slow uncompiled code. Raise it before the model is built.
    try:
        import torch._dynamo as _dynamo

        for _name in ("recompile_limit", "cache_size_limit"):
            if hasattr(_dynamo.config, _name):
                setattr(_dynamo.config, _name, 64)
    except Exception as e:  # keep running with defaults
        print("could not raise the torch.compile recompile limit:", e)
    from engine import StreamProcessor
    from fluxrt.utils import crop_maximal_rectangle

    cfg_path = build_config(args)
    sp = StreamProcessor(cfg_path)
    if args.int8:
        sp.enable_quantization()
    t = time.time()
    sp.start()
    sp.set_prompt(DEFAULT_PROMPT)
    live = Live(sp, crop_maximal_rectangle)
    pose = None
    if not args.no_server_pose:
        try:
            pose = OutputPose(args.pose_model)
            print("server pose: on, mode", args.pose_mode)
        except Exception as e:  # the browser then finds the pose itself
            print("server pose: off,", e)
    print(f"stream processor started in {time.time() - t:.1f}s at {live.w}x{live.h}")

    with open(cfg_path, encoding="utf-8") as f:
        cfg_used = json.load(f)
    sysstats = SysStats()
    interp_factor = 2 ** int(cfg_used.get("interpolation_exp") or 0)
    try:
        import torch

        torch_version = torch.__version__
    except Exception:
        torch_version = None
    info = {
        "protocol": "fynd-v2-frame-1",
        "experiment": "v2_h100_b200_match",
        "v2_profile": cfg_used["v2_profile"],
        "v2_switches": cfg_used.get("v2_switches", {}),
        "pose_mode": args.pose_mode,
        "fade_default": args.fade_default,
        "timestamp_provenance": "exact input snapshot; interpolated frames carry both source times",
        "server_args": vars(args),
        "steps": cfg_used.get("default_steps"),
        "resolution": cfg_used.get("resolution"),
        "interpolation_exp": cfg_used.get("interpolation_exp"),
        "interpolation_factor": interp_factor,
        "int8": cfg_used.get("enable_int8_quantization"),
        "tiny_vae": cfg_used.get("enable_tiny_vae"),
        "compile_models": cfg_used.get("compile_models"),
        "torch": torch_version,
        "python": platform.python_version(),
        "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_FOR_THREADS_NUM", "TORCHINDUCTOR_COMPILE_THREADS")},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "server_pose": pose is not None,
    }

    from fastapi import FastAPI, WebSocket
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn

    app = FastAPI(title="Fynd Studio live try-on")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

    @app.get("/health")
    async def health():
        return {"ok": not bool(sp.counters()["engine_error"]), "busy": live.busy, "width": live.w, "height": live.h, **sp.counters()}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        if TOKEN and websocket.query_params.get("token", "") != TOKEN:
            await websocket.send_text(json.dumps({"type": "error", "message": "Wrong or missing token"}))
            await websocket.close(code=4401)
            return
        sid = websocket.query_params.get("sid", "")
        if live.busy and sid != live.active_sid and time.time() - live.last_msg < 6.0:
            # someone else is using it right now: never take their session (or show them to the newcomer)
            print(time.strftime("%H:%M:%S"), "refused a second visitor: GPU in use", flush=True)
            await websocket.send_text(json.dumps({"type": "busy"}))
            await websocket.close(code=4409)
            return
        if live.busy:
            # Taking over a dead session (a closed or crashed tab, silent for 6 s) or this page's own
            # earlier connection: a stale session must never lock the GPU for everyone else.
            print(time.strftime("%H:%M:%S"), "new connection takes over from the previous session", flush=True)
            old = live.active_ws
            if old is not None:
                try:
                    await old.close(code=4410)
                except Exception:
                    pass
            for _ in range(30):  # wait up to 3 s for the old session to clean up
                if not live.busy:
                    break
                await asyncio.sleep(0.1)
        live.session_id += 1
        my_id = live.session_id
        live.busy = True
        live.active_ws = websocket
        live.active_sid = sid
        live.last_msg = time.time()
        live.pose_needed = True  # until the page says otherwise, behave like B200
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        stop_thread = threading.Event()
        live.dropped = 0
        await loop.run_in_executor(None, live.blank, my_id)
        threading.Thread(target=live.feeder_loop, args=(stop_thread,), daemon=True).start()
        await websocket.send_text(json.dumps({"type": "ready", "width": live.w, "height": live.h,
                                              "info": {**info, "gpu_name": sysstats.gpu_name}}))

        async def sender():
            period = 1.0 / args.send_fps
            last_output_seq = -1
            last_send = 0.0
            jpeg_ms = 0.0
            pacing_ms = 0.0
            send_gap_ms = 0.0
            sent = 0
            in0 = live.frames_in
            generated0 = sp.counters()["generated_total"]
            t0 = time.perf_counter()
            while not stop.is_set():
                if live.session_id != my_id: return
                start = time.perf_counter()
                # Provenance fences replace the old unconditional 1.5-second hold.
                if live.first_fed is None:
                    await asyncio.sleep(0.05)
                    continue
                result = await loop.run_in_executor(None, live.read)
                if result is None:
                    error = sp.counters().get("engine_error")
                    if error:
                        await websocket.send_text(json.dumps({"type": "error", "message": "H100 engine stopped; end this test window and inspect its logs."}))
                        await websocket.close(code=1011)
                        return
                    await asyncio.sleep(.02)
                    continue
                arr, meta = result
                if meta["output_seq"] != last_output_seq:
                    last_output_seq = meta["output_seq"]
                    # Stage breakdown (perf_counter is shared across processes on one
                    # machine, but these cross-process gaps are labelled estimates).
                    if meta.get("published_at"):
                        pacing_ms = max(0.0, (meta["published_at"] - meta["generated_at"]) * 1000)
                        send_gap_ms = send_gap_ms * .8 + max(0.0, (time.perf_counter() - meta["published_at"]) * 1000) * .2
                    jpeg_started = time.perf_counter()
                    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    jpeg_ms = jpeg_ms * .8 + (time.perf_counter() - jpeg_started) * 1000 * .2
                    if ok:
                        # Step 4 switch: in on_demand mode the pose runs only when the
                        # page needs it (time-warp on, or a bare arm/leg check applies).
                        # Each pose stays matched to its own picture: it is computed on
                        # this exact arr, in this iteration, before this send.
                        need_pose = pose is not None and pose_should_run(args.pose_mode, live.pose_needed)
                        pb = await loop.run_in_executor(None, pose.detect, arr) if need_pose else b""
                        # Conditioning may change while JPEG/pose work runs. Never send that old result.
                        if (live.session_id == my_id and meta["epoch"] == sp.session_epoch and
                                meta["conditioning_revision"] == sp.state.requested_revision.value):
                            encoded = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                            packet = struct.pack("<4sII", b"FV2\0", len(encoded), len(pb)) + encoded + pb + buf.tobytes()
                            await asyncio.wait_for(websocket.send_bytes(packet), timeout=2.)
                            sent += 1
                now = time.perf_counter()
                if now - t0 >= 1.0:
                    counters = sp.counters()
                    out_fps = round(sent / (now - t0), 1)
                    await websocket.send_text(json.dumps({
                        **sysstats.values,
                        "type": "stats",
                        "out_fps": out_fps,
                        "generated_fps": round((counters["generated_total"] - generated0) / (now - t0), 2),
                        "generated_fps_method": "valid completed generations on distinct input snapshots / elapsed wall time",
                        "pipeline_ms": round(meta["pipeline_ms"], 2),
                        "interpolation_ms": round(meta["interpolation_ms"], 2),
                        "stability_ms": round(meta["stability_ms"], 2),
                        "stability_applied": bool(meta["stability_applied"]),
                        **counters,
                        "in_fps": round((live.frames_in - in0) / (now - t0), 1),
                        "feed_ms": round(live.feed_ms),
                        "read_ms": round(live.read_ms),
                        "wait_ms": round(live.wait_ms),
                        "pose_ms": round(pose.ms, 1) if pose is not None else None,
                        "pose_needed": live.pose_needed,
                        "pose_mode": args.pose_mode,
                        "jpeg_ms": round(jpeg_ms, 2),
                        "pacing_ms": round(pacing_ms, 1),
                        "send_gap_ms": round(send_gap_ms, 1),
                        "scheduler_mode": counters.get("scheduler_mode", "paced"),
                        "temporal_strength": counters.get("temporal_strength", 0),
                        "dropped": live.dropped,
                    }))
                    sent, in0, t0 = 0, live.frames_in, now
                    generated0 = counters["generated_total"]
                # never hog the lock: rest at least 1.5x as long as the last read took, so camera frames always get a turn
                await asyncio.sleep(max(0.004, live.read_ms * 0.0015, period - (time.perf_counter() - start)))

        task = asyncio.create_task(sender())
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=1.)
                except TimeoutError:
                    if task.done():
                        error = task.exception()
                        if error: raise error
                        break
                    continue
                if live.session_id == my_id:
                    live.last_msg = time.time()
                if msg["type"] == "websocket.disconnect":
                    print(time.strftime("%H:%M:%S"), "client disconnected, code", msg.get("code"), flush=True)
                    break
                if live.session_id != my_id:
                    break
                data = msg.get("bytes")
                if data and len(data) > 8:
                    ts = struct.unpack("<d", data[:8])[0]
                    if not math.isfinite(ts) or ts <= 0:
                        await websocket.close(code=1003)
                        break
                    live.offer(data[8:], ts)  # never waits: newest frame wins
                    # tell the page this frame arrived, so it never has more than a few in flight
                    await websocket.send_text(json.dumps({"type": "ack", "ts": ts}))
                    continue
                text = msg.get("text")
                if not text:
                    continue
                m = json.loads(text)
                if m.get("type") == "ping":
                    # server_time lets the page ESTIMATE the clock offset; clocks are not assumed to agree.
                    await websocket.send_text(json.dumps({"type": "pong", "t": m.get("t"),
                                                          "server_time": time.time() * 1000}))
                elif m.get("type") == "display":
                    # Per-session pacing / flicker-filter strength on the running
                    # server; invalid values are refused, nothing is reloaded.
                    try:
                        reply = {"type": "display_ok"}
                        if "scheduler_mode" in m:
                            reply["scheduler_mode"] = sp.set_scheduler_mode(str(m.get("scheduler_mode", "")))
                        if "temporal_strength" in m:
                            reply["temporal_strength"] = sp.set_temporal_strength(m.get("temporal_strength"))
                        await websocket.send_text(json.dumps(reply))
                    except (ValueError, TypeError) as e:
                        await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
                elif m.get("type") == "pose_need":
                    # Step 4 switch: only honoured in on_demand mode; sync ignores it.
                    live.pose_needed = bool(m.get("value", True))
                elif m.get("type") == "conditioning":
                    try:
                        revision = await loop.run_in_executor(None, live.set_conditioning,
                            m.get("image", ""), m.get("text", ""), my_id)
                        if revision is None: break
                        await websocket.send_text(json.dumps({"type": "conditioning_ok",
                            "request_id": m.get("request_id"), "revision": revision,
                            "epoch": sp.session_epoch}))
                    except Exception as e:
                        await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
                elif m.get("type") in ("prompt", "garment"):
                    await websocket.send_text(json.dumps({"type": "error",
                        "message": "Use the V2 page: garment and prompt must arrive together."}))

        except Exception as e:
            print("session ended:", e)
        finally:
            stop.set()
            stop_thread.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if live.session_id == my_id:  # a newer session may already own the GPU
                live.busy = False
                live.active_ws = None
                live.active_sid = ""
                try:
                    await loop.run_in_executor(None, live.blank, my_id)  # this visitor's picture leaves with them
                except Exception as e:
                    print("blank error:", e)

    if args.site:
        # the shareable demo page (site: npm run build:share). Served from here, the page and its live
        # connection share one https origin, which the camera needs.
        from fastapi import Request
        from fastapi.responses import RedirectResponse
        from fastapi.staticfiles import StaticFiles

        @app.get("/")
        async def root(request: Request):
            q = request.url.query  # keeps ?t=<token> from the shared link
            return RedirectResponse("share.html" + (f"?{q}" if q else ""))

        @app.middleware("http")
        async def fresh_pages(request: Request, call_next):
            # phones keep old copies of the page; its scripts have hashed names, so only the page needs this
            response = await call_next(request)
            if request.url.path in ("/", "/share.html"):
                response.headers["Cache-Control"] = "no-cache"
            return response

        app.mount("/", StaticFiles(directory=args.site), name="site")  # after all routes, so /ws and /health win

    @app.on_event("startup")
    async def monitor_engine():
        async def check():
            while not http_server.should_exit:
                if sp.counters()["engine_error"]:
                    http_server.should_exit = True
                    break
                await asyncio.sleep(1)
        asyncio.create_task(check())

    import socket

    def listen_on(port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", port))
        return sock

    config = uvicorn.Config(app, host="0.0.0.0", port=args.port, ws_max_size=8 * 1024 * 1024,
                            ws_ping_interval=10, ws_ping_timeout=30, ws_per_message_deflate=False)  # a slow moment must not kill the session
    ports = [args.port] + ([args.also_port] if args.also_port else [])
    print("listening on ports", ports)
    # one server on all ports, so there is a single event loop and one shared session state
    http_server = uvicorn.Server(config)
    try:
        http_server.run(sockets=[listen_on(p) for p in ports])
    finally:
        sp.stop()
        if pose:
            pose.lm.close()


if __name__ == "__main__":
    main()
