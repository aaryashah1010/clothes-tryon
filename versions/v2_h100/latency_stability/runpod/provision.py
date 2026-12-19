"""Runs inside one approved Pod. Fixed original weights/settings; no extra cloud resources.

Everything is installed into fresh virtual environments, not the image's system
Python, and the package recipe mirrors the Modal image that already ran V2 on an
H100 (torch 2.11.0+cu128, diffusers 0.43.0, transformers 5.23.0). The model
download runs in its own small environment while the packages install.

Stages (V2_STAGE): "setup" (default) -> "download" (parallel child) -> "run".
"""
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
FLUXRT = WORK / "FluxRT"
MODELS = WORK / "models"
VENV = WORK / "venv"
DOWNLOAD_VENV = WORK / "download-venv"
DEADLINE = float(os.environ["V2_DEADLINE"])
LOCK = json.loads((ROOT / "models.lock.json").read_text())
TORCH = ("torch==2.11.0", "torchvision==0.26.0")
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
# launch.py accepts a server window of at most this many seconds.
MAX_SERVER_SECONDS = 1195

def remaining():
    value = DEADLINE - time.time()
    if value < 5: raise RuntimeError("Approved deadline reached during setup")
    return value

def stage(name, **values):
    print(json.dumps({"stage": name, "seconds_left": round(DEADLINE - time.time()), **values}), flush=True)

def run(argv, cwd=None, env=None):
    result = subprocess.run(argv, cwd=cwd, env=env, timeout=remaining())
    if result.returncode: raise RuntimeError("Setup command failed: " + " ".join(map(str, argv[1:5])))

def venv_python(folder):
    return str(Path(folder) / "bin" / "python")

def make_venv(folder):
    try:
        run([sys.executable, "-m", "venv", str(folder)])
    except RuntimeError:
        shutil.rmtree(folder, ignore_errors=True)
        run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "virtualenv"])
        run([sys.executable, "-m", "virtualenv", str(folder)])
    return venv_python(folder)

def pip(python, *args):
    run([python, "-m", "pip", "install", "--no-cache-dir", "-q", *args])

def check_gpu():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=min(30, remaining()))
    rows = [r for r in result.stdout.splitlines() if r.strip()]
    if result.returncode or len(rows) != 1:
        raise RuntimeError("Exactly one CUDA GPU is required")
    name, memory = (x.strip() for x in rows[0].rsplit(",", 1))
    if "H100" not in name or float(memory) < 70_000:
        raise RuntimeError("Allocated GPU is not the approved H100 80GB")
    return name

def model_download(model):
    from huggingface_hub import snapshot_download
    remaining()
    destination = MODELS / model["folder"]
    snapshot_download(model["repo_id"], revision=model["revision"], local_dir=destination,
        allow_patterns=[f["path"] for f in model["files"]], token=False, max_workers=4)
    for file in model["files"]:
        remaining()
        path = destination / file["path"]
        if not path.is_file() or path.stat().st_size != file["bytes"]:
            raise RuntimeError("Model file missing/size mismatch")
        if file.get("sha256"):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): digest.update(block)
            if digest.hexdigest() != file["sha256"]: raise RuntimeError("Model weight SHA-256 mismatch")
    (FLUXRT / model["folder"]).symlink_to(destination, target_is_directory=True)
    stage("model_ready", folder=model["folder"])

def download():
    stage("model_download", bytes=LOCK["download_bytes"], weights_changed=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(model_download, model) for model in LOCK["models"]]: future.result()

def setup():
    stage("dependency_setup", gpu=check_gpu(), python=sys.version.split()[0])
    run(["apt-get", "update", "-qq"])
    run(["apt-get", "install", "-y", "-qq", "git", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2"])
    run(["git", "clone", "-q", "https://github.com/tensorforger/FluxRT", str(FLUXRT)])
    run(["git", "checkout", "-q", LOCK["fluxrt_revision"]], cwd=FLUXRT)

    quiet = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
    downloader = make_venv(DOWNLOAD_VENV)
    pip(downloader, "huggingface_hub")
    fetch = subprocess.Popen([downloader, "-u", str(Path(__file__).resolve())], env=dict(quiet, V2_STAGE="download"))

    python = make_venv(VENV)
    stage("installing_torch")
    pip(python, *TORCH, "--index-url", TORCH_INDEX)
    stage("installing_packages")
    pins = WORK / "constraints.txt"
    pins.write_text("\n".join(TORCH) + "\n")
    pip(python, "-c", str(pins), "-r", str(FLUXRT / "requirements.txt"))
    pip(python, "-c", str(pins), "--no-deps", "-e", str(FLUXRT))
    pip(python, "-c", str(pins), "websockets", "huggingface_hub", "psutil")
    pip(python, "--no-deps", "mediapipe")
    pip(python, "-c", str(pins), "absl-py", "flatbuffers", "matplotlib")
    pip(python, "-c", str(pins), "numpy==2.2.6", "diffusers==0.43.0", "transformers==5.23.0")

    stage("waiting_for_models")
    if fetch.wait(timeout=remaining()) != 0:
        raise RuntimeError("Model download failed")
    run([python, "-u", str(Path(__file__).resolve())], cwd=ROOT, env=dict(quiet, V2_STAGE="run"))

def start_server():
    versions = {name: importlib.metadata.version(name) for name in
        ("torch", "torchvision", "diffusers", "transformers", "numpy", "mediapipe", "opencv-python", "websockets")}
    if not versions["torch"].startswith("2.11.0"):
        raise RuntimeError("Unexpected torch version after install")
    (WORK / "runtime-versions.json").write_text(json.dumps(versions, indent=2))
    if remaining() < 90: raise RuntimeError("Less than 90 seconds remain; refusing a late model startup")
    stage("model_startup", versions=versions)
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
        TORCHINDUCTOR_COMPILE_THREADS="8", PYTHONUNBUFFERED="1")
    deadline = min(DEADLINE, time.time() + MAX_SERVER_SECONDS)
    run([sys.executable, "-u", str(ROOT / "launch.py"), "--run", "--profile", "latency",
         "--deadline", str(deadline), "--site", str(ROOT / "site"), "--baseline", str(ROOT / "v2_baseline"),
         "--fluxrt", str(FLUXRT), "--cache-root", str(WORK / "v2-cache")], cwd=ROOT, env=env)

def main():
    {"setup": setup, "download": download, "run": start_server}[os.environ.get("V2_STAGE", "setup")]()

if __name__ == "__main__": main()
