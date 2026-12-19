"""Single ephemeral synthetic replay. No web endpoint, recordings or volumes."""
import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import modal
from modal.config import Config, _lookup_workspace


ROOT = Path(__file__).resolve().parent
FILES = ("h100_trial.py", "replay.py", "tile_motion.py", "temporal.py")
WORKSPACE = "aaryashah"
SEGMENT = os.getenv("V4_SEGMENT") == "1"
EXPORT_SHA256 = "c04d8ce5dc5b012699a77bb41e8b7322f9e30eb17c457f1d39213459a88ace0a"
image = (modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
         .pip_install("cupy-cuda12x==13.6.0", "numpy==2.2.6", "opencv-python-headless==4.12.0.88"))
if modal.is_local():
    if SEGMENT:
        model = ROOT / ".local/selfie.onnx"
        if sha256(model.read_bytes()).hexdigest() != EXPORT_SHA256:
            raise ValueError("Expected the locally compared ONNX export")
        image = (image.pip_install("onnxruntime-gpu==1.23.2", "nvidia-cudnn-cu12==9.5.1.17")
                 .add_local_file(model, "/root/selfie.onnx")
                 .add_local_file(ROOT / "clothing.py", "/root/clothing.py")
                 .add_local_file(ROOT / "segment_bench.py", "/root/segment_bench.py"))
    for filename in FILES:
        image = image.add_local_file(ROOT / filename, "/root/" + filename)
app = modal.App(include_source=False)


def replay_budget(remaining):
    # Preserve 60s for local cancellation and another 15s for result delivery.
    if not 90 <= remaining <= 1200:
        raise RuntimeError("Insufficient time remaining for one replay")
    return min(170, int(remaining) - 75)


@app.function(image=image, gpu="H100!", region=None if os.getenv("V4_ANY_REGION") == "1" else "ap-south",
              max_containers=1,
              retries=0, timeout=180, startup_timeout=90, single_use_containers=True)
def run_trial(deadline, segment=False):
    import cupy as cp
    import cv2
    from replay import benchmark, synthetic
    from tile_motion import TileMotion

    budget = replay_budget(deadline - time.time())
    end = time.monotonic() + budget

    def bounded_frames():
        for frame in synthetic():
            if time.monotonic() >= end:
                raise TimeoutError("Replay wall-clock budget exhausted")
            yield frame

    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "H100" not in device or cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("Expected exactly one H100")
    cv2.setNumThreads(1)
    if segment:
        from segment_bench import compare_backends
        return {"device": device, "region": os.getenv("MODAL_REGION"), "dataset": "synthetic",
                **compare_backends(Path("/root/selfie.onnx"), bounded_frames())}
    motion = TileMotion(cp)
    frames = synthetic()
    frame = next(frames)[1]
    motion(frame[40:376, 160:496], frame[40:376, 160:496])
    result = {"device": device, "region": os.getenv("MODAL_REGION"), "dataset": "synthetic",
              "delay_ms": 400, "interval_ms": 150,
              "budget_s": budget, "cuda_tiles": benchmark(bounded_frames(), 400, 150, motion=motion)}
    if end - time.monotonic() >= 45:
        try:
            result["opencv"] = benchmark(bounded_frames(), 400, 150)
        except TimeoutError:
            result["opencv_status"] = "deadline"
    else:
        result["opencv_status"] = "skipped_short_window"
    return result


def preflight():
    if os.getenv("MODAL_PROFILE") != WORKSPACE or os.getenv("MODAL_ENVIRONMENT") != "main":
        raise RuntimeError("Select aaryashah/main explicitly")
    cfg = Config()
    owner = asyncio.run(_lookup_workspace(cfg.get("server_url"), cfg.get("token_id"),
                                          cfg.get("token_secret")))
    if owner.username != WORKSPACE:
        raise RuntimeError("Workspace mismatch")
    inventory = subprocess.check_output(
        [sys.executable, "-m", "modal", "container", "list", "--json",
         "--profile", WORKSPACE, "--env", "main"], timeout=60)
    if json.loads(inventory) != []:
        raise RuntimeError("Workspace already has running containers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--approved-one-h100", action="store_true")
    args = parser.parse_args()
    preflight()
    print("Verified workspace, zero containers", flush=True)
    if args.approved_one_h100:
        name = "fynd-tryon-v4-replay-" + uuid.uuid4().hex[:8]
        print(name, flush=True)
        deadline = time.time() + 1200
        with app.run(name=name, detach=False, environment_name="main"):
            if deadline - time.time() < 300:
                raise RuntimeError("Image preparation exceeded budget")
            call = run_trial.spawn(deadline, SEGMENT)
            try:
                result = call.get(timeout=max(1, deadline - time.time() - 60))
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            print(json.dumps(result, indent=2), flush=True)
