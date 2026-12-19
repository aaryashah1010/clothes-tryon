"""Isolated, explicitly approved photo + webcam trial; no production app changes.

Deployment builds images but never requests a GPU. After cost approval, invoke
``start`` with an absolute deadline (at most one hour). There is one selected
GPU function, a cloud watchdog, and no browser route that can start a GPU.
"""
import json
import math
import os
import time
from pathlib import Path

import modal

from cloud_modal.lower_gpu_trial import models, results, REVISION

ROOT = Path(__file__).resolve().parents[1]
NAME = os.environ.get("FULL_TRIAL_APP", "fynd-tryon-lowgpu-full-preview")
GPU = os.environ.get("FULL_TRIAL_GPU", "L4")
WEBCAM_ONLY = os.environ.get("FULL_TRIAL_WEBCAM_ONLY", "0") == "1"
WORKSPACE = os.environ.get("FULL_TRIAL_WORKSPACE", "gamingsamarth")
PREP_URL = os.environ.get("FULL_TRIAL_PREP_URL", "")
if PREP_URL != f"https://{WORKSPACE}--fynd-tryon-prep-web.ap-south.modal.run/prepare":
    raise ValueError("Preparation service must be explicitly selected in the same Mumbai workspace")
if not NAME.startswith("fynd-tryon-lowgpu-full-") or GPU not in ("L4", "H100", "B200"):
    raise ValueError("Use a separate lower-GPU full trial app and L4, H100 or B200")
RUNTIME_ENV = {"FULL_TRIAL_APP": NAME, "FULL_TRIAL_GPU": GPU,
               "FULL_TRIAL_WEBCAM_ONLY": "1" if WEBCAM_ONLY else "0",
               "FULL_TRIAL_WORKSPACE": WORKSPACE, "FULL_TRIAL_PREP_URL": PREP_URL}
app = modal.App(NAME)
control = modal.Dict.from_name(NAME + "-control", create_if_missing=True)
private = modal.Secret.from_dict({
    "FULL_TRIAL_ACCESS": os.environ.get("FULL_TRIAL_ACCESS", ""),
    "PREP_ACCESS_TOKEN": os.environ.get("PREP_ACCESS_TOKEN", ""),
})
timer_image = modal.Image.debian_slim(python_version="3.12").env(RUNTIME_ENV)
gpu_image = (
    # Finish every build step before adding runtime-mounted local files.
    # The prefix matches the cached photo image so its large layers are reused.
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        "git clone -q https://github.com/tensorforger/FluxRT /opt/FluxRT",
        f"cd /opt/FluxRT && git checkout -q {REVISION} && pip install -q -r requirements.txt && pip install -q -e .",
    )
    .pip_install("websockets", "psutil", "huggingface_hub")
    .run_commands("pip install -q --no-deps mediapipe && pip install -q absl-py flatbuffers matplotlib")
    .pip_install("transformers==5.23.0")
    .env({**RUNTIME_ENV, "FLUXRT_DIR": "/opt/FluxRT", "PYTHONUNBUFFERED": "1",
          "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
          "PYTHONPATH": "/app/clothes_tryon:/opt/FluxRT/src",
          "TORCHINDUCTOR_CACHE_DIR": f"/models/inductor-cache/{REVISION}/{GPU.lower()}/768x432"})
    .add_local_dir(ROOT / "experiments/lower_gpu", "/app/clothes_tryon/experiments/lower_gpu",
                   ignore=lambda p: any(part in ("artifacts", "__pycache__") for part in p.parts)
                                    or p.suffix == ".pyc")
    .add_local_file(ROOT / "server/live_server.py", "/app/live_server.py")
    .add_local_file(ROOT / "cloud_modal/launch_live.py", "/app/launch_live.py")
    .add_local_file(ROOT / "cloud_modal/launch_live.py",
                    "/app/clothes_tryon/cloud_modal/launch_live.py")
    .add_local_file(ROOT / "site/public/models/pose_landmarker_lite.task",
                    "/app/pose_landmarker_lite.task")
)
for relative, remote in (
    ("site/public/garments/tee-doodle-yellow.png", "garments/tee-doodle-yellow.png"),
    ("site/public/garments/blazer-sage.png", "garments/blazer-sage.png"),
    ("people/cropped/person1_plaid_shirt.png", "people/person1_plaid_shirt.png"),
    ("people/cropped/img1.png", "people/img1.png"),
):
    gpu_image = gpu_image.add_local_file(ROOT / relative, "/app/bench_fixtures/" + remote)
portal_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.6", "httpx==0.28.1")
    .env(RUNTIME_ENV)
    .add_local_dir(ROOT / "site/dist-share", "/app/site", ignore=lambda p:
                   p.name.startswith(".") or (p.suffix == ".html" and p.name != "share.html"))
)
# Modal imports the entrypoint again inside every kind of remote worker.
# Ship both modules used by its top-level import, including the sibling helper.
def package_imports(image):
    return (image
            .add_local_file(ROOT / "cloud_modal/lower_gpu_trial.py", "/root/cloud_modal/lower_gpu_trial.py")
            .add_local_file(ROOT / "cloud_modal/mpeg_trial_core.py", "/root/cloud_modal/mpeg_trial_core.py"))

gpu_image = package_imports(gpu_image)
portal_image = package_imports(portal_image)
timer_image = package_imports(timer_image)


def phase(name, **details):
    control.put("status", {"phase": name, "gpu": GPU, "at": time.time(), **details})


@app.function(image=timer_image, cpu=0.125, memory=128, region="ap-south",
              timeout=62 * 60, retries=0, max_containers=1)
def watchdog(deadline, allocation_deadline):
    record = control.get("run", {})
    if record.get("deadline") != deadline or not 0 < deadline - time.time() <= 3600:
        raise ValueError("Missing or expired approved test window")
    control.put("armed", deadline)
    while time.time() < deadline and not control.get("finished", False):
        if time.time() >= allocation_deadline and control.get("status", {}).get("phase") == "gpu_requested":
            phase("allocation_timeout", deadline=deadline)
            break
        time.sleep(min(2, max(0, deadline - time.time())))
    control.put("closed", True)
    call_id = control.get("call_id")
    if call_id:
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    return {"closed": True}


@app.function(image=gpu_image, cpu=1, memory=4096, region="ap-south",
              volumes={"/models": models}, timeout=180, retries=0)
def preflight():
    import subprocess
    import sys
    required = ["FLUX.2-klein-4B/transformer", "FLUX.2-klein-4B/text_encoder",
                "FLUX.2-klein-4B/tokenizer", "FLUX.2-klein-4B/scheduler",
                "taef2/taef2.safetensors", "RIFE-safetensors/flownet.safetensors"]
    if not all((Path("/models") / entry).exists() for entry in required):
        raise FileNotFoundError("Cached weights are incomplete; no GPU requested")
    subprocess.run([sys.executable, "-c", "import torch, mediapipe, websockets, fastapi; "
                    "from experiments.lower_gpu.runtime import LowerGpuInference; "
                    "assert issubclass(torch.cuda.OutOfMemoryError, RuntimeError); "
                    "print('CPU_PREFLIGHT_OK', torch.__version__)"],
                   cwd="/app/clothes_tryon", check=True, timeout=120)
    return {"app": NAME, "gpu": GPU, "workspace": WORKSPACE,
            "prep_url": PREP_URL, "gpu_requested": False}


def gpu_identity_matches(selected, actual, memory_mib):
    minimum_gib = {"L4": 20, "H100": 70, "B200": 170}[selected]
    return selected.lower() in actual.lower() and memory_mib >= minimum_gib * 1024


@app.function(image=gpu_image, gpu=("H100!" if GPU == "H100" else GPU), cpu=(2, 16), memory=(24 * 1024, 48 * 1024),
              region="ap-south", volumes={"/models": models, "/results": results},
              secrets=[private], timeout=3600, startup_timeout=1200, retries=0,
              max_containers=1, min_containers=0, scaledown_window=2,
              single_use_containers=True)
def gpu_session(deadline, run_id):
    import signal
    import socket
    import subprocess
    import sys

    if control.get("armed") != deadline or control.get("closed", False) or time.time() >= deadline:
        raise ValueError("Approved window is not armed")
    phase("gpu_allocated")
    # Do not initialise CUDA in this supervisor: the child benchmark/live
    # process must have the GPU to itself for meaningful memory measurements.
    try:
        inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                             "--format=csv,noheader,nounits"], text=True, timeout=15)
        actual, memory_mib = inventory.strip().splitlines()[0].rsplit(",", 1)
        total = int(memory_mib.strip()) * 1024**2
        if not gpu_identity_matches(GPU, actual, int(memory_mib.strip())):
            raise RuntimeError("Allocated GPU does not match the selected GPU")
    except BaseException as error:
        phase("failed_gpu_identity", error_class=type(error).__name__)
        control.put("finished", True)
        control.put("closed", True)
        raise
    output = Path("/results") / run_id
    output.mkdir(parents=True, exist_ok=False)
    phase("gpu_allocated", actual_gpu=actual, total_memory_gib=round(total / 1024**3, 2))
    summary = {"run_id": run_id, "gpu": GPU, "actual_gpu": actual,
               "deadline": deadline, "started": time.time(), "photos": {}, "webcam_only": WEBCAM_ONLY,
               "live": "not_started", "live_mode": None}
    proc = None
    import threading
    sampler_stop = threading.Event()

    def sample_device():
        # Device-wide used memory includes CUDA contexts and allocations that
        # PyTorch's allocator counters cannot see. Retain both measurements.
        with (output / "device-samples.jsonl").open("w") as stream:
            while not sampler_stop.is_set():
                try:
                    raw = subprocess.check_output(["nvidia-smi",
                        "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits"], text=True, timeout=5)
                    row = {"at": time.time(), "raw_csv": raw.strip()}
                except Exception as error:
                    row = {"at": time.time(), "error_class": type(error).__name__}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                sampler_stop.wait(5)

    sampler = threading.Thread(target=sample_device, daemon=True)
    sampler.start()

    def save():
        (output / "full_summary.json").write_text(json.dumps(summary, indent=2))
        results.commit()

    def terminate():
        nonlocal proc
        if proc is not None:
            # FluxRT uses spawned subprocesses. Kill the whole group between
            # modes, including children left after the parent has exited.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=15)
            proc = None

    def config_for(mode):
        config = {"text_encoder_offload": mode, "int8_transformer": False,
                  "report_memory_every_s": 5, "gpu_label": GPU,
                  "gpu_memory_gib_hint": int(total / 1024**3),
                  "prompt_cache_dir": str(output / "prompt-cache") if mode.endswith("cached") else None}
        path = output / (mode + ".json")
        path.write_text(json.dumps(config))
        return {**os.environ, "LOWER_GPU_EXPERIMENT_CONFIG": str(path),
                "LOWER_GPU_STATUS_LOG": str(output / (mode + "-runtime.jsonl")),
                "APP_NAME": NAME,
                "FLUX_OVERRIDES": json.dumps({"enable_spatial_cache": False,
                    "reference_image_resolution": {"width": 512, "height": 512}})}

    try:
        save()
        # Independent processes ensure a resident encoder/compiled graph from
        # one mode cannot contaminate another mode's memory measurements.
        photo_modes = () if WEBCAM_ONLY else ("gpu_resident", "cpu_offload", "cpu_offload_cached")
        for mode in photo_modes:
            if deadline - time.time() < 15 * 60:
                summary["photos"][mode] = {"status": "skipped", "reason": "reserve_webcam_time"}
                continue
            phase("photo_" + mode, actual_gpu=actual)
            dest = output / mode
            dest.mkdir()
            with (dest / "bench.log").open("w") as log:
                proc = subprocess.Popen([sys.executable, "-u", "-m", "experiments.lower_gpu.bench_runner",
                                         "--output", str(dest)], cwd="/app/clothes_tryon",
                                        env=config_for(mode), stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                try:
                    code = proc.wait(timeout=min(10 * 60, deadline - time.time() - 15 * 60))
                    summary["photos"][mode] = {"status": "complete" if code == 0 else "failed", "returncode": code}
                except subprocess.TimeoutExpired:
                    summary["photos"][mode] = {"status": "timeout"}
                finally:
                    terminate()
            save()

        from experiments.lower_gpu.bench_runner import link_models
        link_models("/models", "/opt/FluxRT")
        mode = "cpu_offload_cached"
        summary["live_sessions"] = []
        while time.time() < deadline and not control.get("closed", False):
            mode = control.pop("live_mode_request", None) or mode
            summary["live_mode"] = mode
            phase("live_starting", actual_gpu=actual, live_mode=mode)
            env = config_for(mode)
            env["TRYON_TOKEN"] = os.environ["FULL_TRIAL_ACCESS"]
            env["LIVE_ARGS"] = "--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width 768 --height 432"
            session = {"mode": mode, "started": time.time()}
            summary["live_sessions"].append(session)
            log_path = output / f"live-{len(summary['live_sessions'])}-{mode}.log"
            with log_path.open("w") as log:
                proc = subprocess.Popen([sys.executable, "-u", "-m", "experiments.lower_gpu.launch_experiment",
                                         "--pose-model", "/app/pose_landmarker_lite.task"],
                                        cwd="/app/clothes_tryon", env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                while time.time() < deadline and not control.get("closed", False):
                    if proc.poll() is not None:
                        raise RuntimeError("Experimental live server exited; see its saved log")
                    try:
                        with socket.create_connection(("127.0.0.1", 7860), timeout=0.3):
                            break
                    except OSError:
                        time.sleep(2)
                else:
                    break
                with modal.forward(7860) as tunnel:
                    control.put("live_url", tunnel.url)
                    summary["live"] = "server_listening_not_yet_frame_verified"
                    save()
                    phase("live_ready", actual_gpu=actual, live_mode=mode, deadline=deadline)
                    last_commit = time.time()
                    while time.time() < deadline and not control.get("closed", False):
                        if proc.poll() is not None:
                            raise RuntimeError("Experimental live server stopped")
                        if control.get("live_mode_request"):
                            phase("live_restarting", actual_gpu=actual)
                            break
                        if time.time() - last_commit >= 30:
                            results.commit()
                            last_commit = time.time()
                        time.sleep(2)
                terminate()
                session["ended"] = time.time()
                save()
    except BaseException as error:
        summary["error_class"] = type(error).__name__
        phase("failed", error_class=type(error).__name__)
        raise
    finally:
        terminate()
        sampler_stop.set()
        sampler.join(timeout=6)
        control.put("finished", True)
        control.put("closed", True)
        summary["ended"] = time.time()
        save()


@app.function(image=timer_image, cpu=0.125, memory=256, region="ap-south", timeout=180, retries=0)
def start(deadline: float, run_id: str, approved_gpu: str, approved_app: str, allocation_seconds: int = 300):
    import re
    if approved_gpu != GPU or approved_app != NAME:
        raise ValueError("Remote GPU/app does not match the approved selection")
    if not math.isfinite(deadline) or not 0 < deadline - time.time() <= 3600:
        raise ValueError("Need a future absolute deadline at most 60 minutes away")
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid run ID")
    if not 30 <= allocation_seconds <= 1200:
        raise ValueError("Allocation timeout must be 30..1200 seconds")
    if not control.put("run", {"deadline": deadline, "run_id": run_id}, skip_if_exists=True):
        raise ValueError("This app already had a window; use a fresh isolated app")
    timer = watchdog.spawn(deadline, min(deadline, time.time() + allocation_seconds))
    for _ in range(45):
        if control.get("armed") == deadline:
            break
        time.sleep(1)
    else:
        raise RuntimeError("Cloud timer did not arm; no GPU requested")
    if time.time() >= deadline or control.get("closed", False):
        raise TimeoutError("Window expired before submission")
    phase("gpu_requested", deadline=deadline)
    call = gpu_session.spawn(deadline, run_id)
    control.put("call_id", call.object_id)
    # Close the race with an operator cancellation while spawn is pending.
    if control.get("closed", False) or time.time() >= deadline:
        call.cancel(terminate_containers=True)
    return {"call_id": call.object_id, "timer_call_id": timer.object_id,
            "deadline": deadline, "gpu": GPU, "app": NAME, "run_id": run_id}


@app.function(image=portal_image, secrets=[private], cpu=0.25, memory=512,
              region="ap-south", routing_region="ap-south", timeout=180,
              min_containers=0, max_containers=1, scaledown_window=15)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def web():
    import hmac
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/health")
    async def health():
        return {"ok": True, **(await control.get.aio("status", {})),
                "closed": await control.get.aio("closed", False)}

    @api.get("/")
    @api.get("/share.html")
    async def page():
        state = await control.get.aio("status", {})
        target = await control.get.aio("live_url", "")
        if await control.get.aio("closed", False):
            return HTMLResponse("<h1>This test window has ended.</h1>")
        if state.get("phase") != "live_ready" or not target:
            label = str(state.get("phase", "Awaiting an approved test window"))
            return HTMLResponse("<meta http-equiv='refresh' content='5'><h1>Preparing the test</h1><p>" + label + "</p>")
        # Private access remains in the viewer's fragment/browser. Neither the
        # upstream preparation token nor any API key is included in the page.
        boot = """<script>(()=>{const u=new URL(location.href);const h=new URLSearchParams(u.hash.slice(1));
        const t=h.get('t');if(t){h.set('prepToken',t);sessionStorage.setItem('lower-gpu-trial-access',t)}
        const v=t||sessionStorage.getItem('lower-gpu-trial-access');if(v){h.set('t',v);h.set('prepToken',v)}
        u.searchParams.set('server',GPU_TARGET);u.searchParams.set('prep',location.origin+'/prepare');
        u.searchParams.set('bench','1');u.searchParams.set('device','laptop');u.hash=h.toString();
        history.replaceState(null,'',u.pathname+u.search+u.hash)})();</script>
        <style>#tab-photo{display:none!important}</style>""".replace("GPU_TARGET", json.dumps(target))
        html = Path("/app/site/share.html").read_text().replace("<head>", "<head>" + boot, 1)
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @api.post("/prepare")
    async def prepare(request: Request):
        expected = os.environ.get("FULL_TRIAL_ACCESS", "")
        if not expected or not hmac.compare_digest(request.headers.get("x-token", ""), expected):
            return JSONResponse({"ok": False, "error": "Open the complete private test link."}, status_code=401)
        record = await control.get.aio("run", {})
        if await control.get.aio("closed", False) or time.time() >= record.get("deadline", 0):
            return JSONResponse({"ok": False, "error": "The test window ended."}, status_code=403)
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > 8 * 1024 * 1024:
                return JSONResponse({"ok": False, "error": "8 MB maximum."}, status_code=413)
        if not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")
                or (data.startswith(b"RIFF") and data[8:12] == b"WEBP")):
            return JSONResponse({"ok": False, "error": "Choose PNG, JPG or WebP."}, status_code=400)
        # Bound this experiment's paid preparation attempts to two. Atomic
        # claims survive retries and portal/container restarts.
        claimed = False
        for slot in range(2):
            if await control.put.aio(f"prep-attempt:{slot}", True, skip_if_exists=True):
                claimed = True
                break
        if not claimed:
            return JSONResponse({"ok": False, "error": "The two upload tests have been used."}, status_code=429)
        try:
            async with httpx.AsyncClient(timeout=115) as client:
                response = await client.post(PREP_URL,
                    content=bytes(data), headers={"X-Token": os.environ["PREP_ACCESS_TOKEN"]})
            return Response(response.content, status_code=response.status_code,
                            media_type="application/json", headers={"Cache-Control": "no-store"})
        except httpx.HTTPError:
            return JSONResponse({"ok": False, "error": "Preparation service could not be reached."}, status_code=502)

    api.mount("/", StaticFiles(directory="/app/site"), name="site")
    return api
