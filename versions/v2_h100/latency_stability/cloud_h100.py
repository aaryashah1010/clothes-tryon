"""H100-only deployment declaration. Use manage.py after fresh cost approval."""
import os, re, subprocess, time
from pathlib import Path
import modal

NAME = os.environ.get("V2_APP_NAME", "")
if not re.fullmatch(r"fynd-tryon-v2-latency-[0-9a-f]{8}", NAME):
    raise ValueError("Only unique V2 latency app names are accepted")
PROFILE = os.environ.get("V2_H100_PROFILE", "latency")
CONTROL = NAME + "-control"
if modal.is_local():
    if os.environ.get("V2_CLOUD_APPROVED") != "1":
        raise ValueError("Use manage.py; paid deployment has not been approved")
    bundle = Path(os.environ["V2_BUNDLE_PATH"]).resolve()
    if not (bundle / "manifest.json").is_file(): raise ValueError("Prepare the isolated bundle first")
    image = (modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
        .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
        .run_commands("git clone -q https://github.com/tensorforger/FluxRT /opt/FluxRT",
          "cd /opt/FluxRT && git checkout -q 32206e8255b085b9075e05d389781bcbc728d513 && pip install -q -r requirements.txt && pip install -q -e .")
        .pip_install("websockets", "huggingface_hub", "psutil")
        .run_commands("pip install -q --no-deps mediapipe && pip install -q absl-py flatbuffers matplotlib")
        .pip_install("numpy==2.2.6", "diffusers==0.43.0", "transformers==5.23.0")
        .env({"PYTHONUNBUFFERED": "1"})
        .add_local_dir(bundle, "/app/v2_latency")
        .add_local_file(Path(__file__), "/root/cloud_h100.py"))
else:
    image = modal.Image.debian_slim(python_version="3.12")
app = modal.App(NAME)
models = modal.Volume.from_name("fynd-tryon-models", create_if_missing=False)
secret = modal.Secret.from_dict({"TRYON_TOKEN": os.environ.get("V2_VIEWER_TOKEN", ""),
    "V2_APP_NAME": NAME, "V2_H100_PROFILE": PROFILE, "V2_RUN_ID": NAME.rsplit("-", 1)[-1]})

def start_runtime():
    control = modal.Dict.from_name(CONTROL, create_if_missing=False)
    lease = control["lease"]
    if (lease.get("app_name") != NAME or not lease.get("armed") or (lease.get("stop_requested") or control.get("stop_requested"))
            or not 0 < lease["deadline"] - time.time() <= 1200):
        raise RuntimeError("Independent shutdown watchdog is not armed for this GPU")
    if lease.get("attempt_claimed"):
        control["stop_requested"] = True
        control["lease"] = {**lease, "stop_requested": True}
        raise RuntimeError("This run already used its single GPU startup attempt")
    lease = {**lease, "attempt_claimed": True, "claimed_at": time.time()}
    modal.Dict.from_name(CONTROL, create_if_missing=False)["lease"] = lease
    if not os.environ.get("TRYON_TOKEN"):
        raise RuntimeError("Private viewer token missing")
    for name in ("FLUX.2-klein-4B", "taef2", "RIFE-safetensors"):
        source, destination = Path("/models") / name, Path("/opt/FluxRT") / name
        if not source.is_dir(): raise RuntimeError("Original model files are missing; do not download automatically")
        if not destination.exists(): destination.symlink_to(source, target_is_directory=True)
    current = control.get("lease") or {}
    if (control.get("stop_requested") or current.get("stop_requested") or
            current.get("deadline") != lease["deadline"] or time.time() >= lease["deadline"]):
        raise RuntimeError("This run was cancelled or expired during startup")
    process = subprocess.Popen(["python", "-u", "/app/v2_latency/launch.py", "--run", "--profile", PROFILE,
        "--deadline", str(lease["deadline"]), "--site", "/app/v2_latency/site",
        "--baseline", "/app/v2_latency/v2_baseline", "--fluxrt", "/opt/FluxRT"], cwd="/app/v2_latency")

    # A failed/ended runtime asks the independently running CPU guard to stop this app.
    import threading
    def watch_runtime():
        process.wait()
        control = modal.Dict.from_name(CONTROL, create_if_missing=False)
        control["stop_requested"] = True
        current = control.get("lease") or {}
        control["lease"] = {**current, "stop_requested": True}
        # Secondary cleanup if the independent CPU watcher is delayed.
        for _ in range(3):
            try:
                modal.App.lookup(NAME, environment_name="main", create_if_missing=False).stop()
                return
            except modal.exception.NotFoundError:
                return
            except Exception:
                time.sleep(2)
    threading.Thread(target=watch_runtime, daemon=True).start()


@app.function(image=image, gpu="H100!", cpu=(8,16), memory=(32768,65536),
    region="ap-south", routing_region="ap-south", volumes={"/models": models}, secrets=[secret],
    timeout=1200, max_containers=1, min_containers=0, scaledown_window=60, include_source=False)
@modal.concurrent(max_inputs=20)
@modal.web_server(7860, startup_timeout=1200)
def live():
    try:
        start_runtime()
    except BaseException:
        # A failed first startup closes its lease rather than requesting another model.
        try:
            control = modal.Dict.from_name(CONTROL, create_if_missing=False)
            control["stop_requested"] = True
            lease = control.get("lease") or {}
            control["lease"] = {**lease, "stop_requested": True}
            modal.App.lookup(NAME, environment_name="main", create_if_missing=False).stop()
        finally:
            raise
