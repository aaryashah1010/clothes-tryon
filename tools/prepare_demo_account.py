"""Prepare a private baseline demo bundle locally; makes no cloud requests.

Run with .venv-deploy/Scripts/python.exe. Cloud builds, model downloads and
publication are separate steps requiring the quoted setup-cost approval.
"""

import hashlib
import json
from pathlib import Path
import secrets
import shutil
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PROFILE = WORKSPACE = "gamingsamarth"
REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
DEST = ROOT / "benchmarks" / "gamingsamarth-setup"

MODEL_SETUP = '''"""CPU-only model storage preparation for the new demo workspace."""
import json
from pathlib import Path
import modal

app = modal.App("fynd-tryon-account-setup")
models = modal.Volume.from_name("fynd-tryon-models", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")

@app.function(image=image, volumes={"/models": models}, cpu=1, memory=2048,
              region="ap-south", timeout=1800, retries=0, max_containers=1)
def download():
    from huggingface_hub import snapshot_download
    repositories = {
        "RIFE-safetensors": "TensorForger/RIFE-safetensors",
        "FLUX.2-klein-4B": "black-forest-labs/FLUX.2-klein-4B",
        "taef2": "madebyollin/taef2",
    }
    inventory = {}
    try:
        for name, repo in repositories.items():
            target = Path("/models") / name
            snapshot_download(repo, local_dir=str(target), max_workers=4)
            count = sum(1 for p in target.rglob("*") if p.is_file())
            inventory[name] = {"repository": repo, "file_count": count}
            print("Model ready:", name, "files:", count, flush=True)
        Path("/models/demo-account-inventory.json").write_text(json.dumps(inventory, indent=2))
        return inventory
    finally:
        models.commit()
'''

RUNTIME_SETUP = '''"""Build the normal demo runtime image using a CPU function only."""
import importlib
import importlib.metadata
import modal
if modal.is_local():
    from cloud_modal.modal_app import image
else:
    image = modal.Image.debian_slim(python_version="3.12")

app = modal.App("fynd-tryon-runtime-image")

@app.function(image=image, cpu=1, memory=4096, region="ap-south",
              timeout=180, max_containers=1, retries=0)
def build():
    names = ("torch", "torchvision", "diffusers", "transformers", "websockets")
    versions = {name: importlib.metadata.version(name) for name in names}
    for name in ("torch", "cv2", "mediapipe", "diffusers", "transformers", "fastapi", "uvicorn"):
        importlib.import_module(name)
    versions["cpu_imports_ok"] = True
    print("CPU-only runtime image prepared:", versions, flush=True)
    return versions
'''


def read_settings(path):
    result = {}
    if path.is_file():
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            if raw.strip() and not raw.lstrip().startswith("#") and "=" in raw:
                key, value = raw.split("=", 1)
                result[key.strip()] = value.strip().strip("\"'")
    return result


def patch_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Baseline source changed; review the bundle patch before continuing.")
    return source.replace(old, new, 1)


def public_asset_ignore(directory, names):
    return [
        name for name in names
        if name.startswith(".") or (name.endswith(".html") and name != "share.html")
    ]


def main():
    profiles_path = Path.home() / ".modal.toml"
    profiles = tomllib.loads(profiles_path.read_text(encoding="utf-8"))
    if PROFILE not in profiles:
        raise SystemExit("Connect the gamingsamarth Modal profile first.")
    bundle = DEST / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    for name in ("server", "cloud_modal", "site/public/models"):
        (bundle / name).mkdir(parents=True, exist_ok=True)
    for name in ("live_server.py", "tryon_server.py"):
        shutil.copy2(ROOT / "server" / name, bundle / "server" / name)
    for name in ("launch_live.py", "prep_core.py"):
        shutil.copy2(ROOT / "cloud_modal" / name, bundle / "cloud_modal" / name)
    shutil.copy2(
        ROOT / "site/public/models/pose_landmarker_lite.task",
        bundle / "site/public/models/pose_landmarker_lite.task",
    )
    shutil.copytree(ROOT / "site/dist-share", bundle / "site/dist-share", ignore=public_asset_ignore)

    source = (ROOT / "cloud_modal/modal_app.py").read_text(encoding="utf-8")
    source = patch_once(
        source,
        'f"cd {FLUXRT} && pip install -q -r requirements.txt && pip install -q -e .",',
        f'f"cd {{FLUXRT}} && git checkout -q {REVISION} && pip install -q -r requirements.txt && pip install -q -e .",',
    )
    source = patch_once(
        source, '    .env({"FLUXRT_DIR": FLUXRT,',
        '    .pip_install("transformers==5.23.0")\n    .env({"FLUXRT_DIR": FLUXRT,',
    )
    (bundle / "cloud_modal/modal_app.py").write_text(source, encoding="utf-8")
    prep = (ROOT / "cloud_modal/prepare_garment.py").read_text(encoding="utf-8")
    prep = patch_once(
        prep, "@app.function(\n    image=image,",
        '@app.function(\n    region="ap-south", routing_region="ap-south",\n'
        '    cpu=0.25, memory=512, min_containers=0, max_containers=1,\n    image=image,',
    )
    (bundle / "cloud_modal/prepare_garment.py").write_text(prep, encoding="utf-8")
    gpu_url = f"https://{WORKSPACE}--fynd-tryon-live.ap-south.modal.run"
    prep_url = f"https://{WORKSPACE}--fynd-tryon-prep-web.ap-south.modal.run/prepare"
    portal_url = f"https://{WORKSPACE}--fynd-tryon-manager-web.ap-south.modal.run"
    portal = (ROOT / "cloud_modal/manager_portal.py").read_text(encoding="utf-8")
    portal = patch_once(portal, 'GPU_URL = "https://texel--fynd-tryon-live.ap-south.modal.run"',
                        f"GPU_URL = {json.dumps(gpu_url)}")
    portal = patch_once(portal, 'PREP_URL = "https://aaryashah--fynd-tryon-prep-web.us-east.modal.run/prepare"',
                        f"PREP_URL = {json.dumps(prep_url)}")
    (bundle / "cloud_modal/manager_portal.py").write_text(portal, encoding="utf-8")
    (bundle / "cloud_modal/account_models.py").write_text(MODEL_SETUP, encoding="utf-8")
    (bundle / "cloud_modal/account_runtime.py").write_text(RUNTIME_SETUP, encoding="utf-8")

    env_path = ROOT / "tools/.env"
    settings = read_settings(env_path)
    additions = {}
    for key in ("GAMINGSAMARTH_TRYON_TOKEN", "GAMINGSAMARTH_PREP_ACCESS_TOKEN",
                "GAMINGSAMARTH_MANAGER_ACCESS_TOKEN"):
        if not settings.get(key):
            additions[key] = secrets.token_urlsafe(32)
    if additions:
        original = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
        env_path.write_text(original.rstrip() + "\n" + "\n".join(
            f"{key}={value}" for key, value in additions.items()
        ) + "\n", encoding="utf-8")

    files = {
        str(path.relative_to(bundle)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in bundle.rglob("*") if path.is_file()
    }
    plan = {
        "profile": PROFILE, "expected_workspace": WORKSPACE, "environment": "main",
        "status": "prepared_locally_not_published", "bundle": str(bundle),
        "fluxrt_revision": REVISION, "gpu": "B200", "region": "ap-south",
        "live_args": "--steps 2 --tiny-vae --interp 2 --jpeg-quality 92 --send-fps 20 --width 768 --height 432",
        "spatial_cache": False, "reference_size": [512, 512],
        "experimental_offload": False, "mpeg_experiment": False, "quantization": False,
        "gpu_url_expected": gpu_url, "prep_url_expected": prep_url,
        "portal_url_expected": portal_url, "model_volume": "fynd-tryon-models",
        "openai_key_present_locally": bool(settings.get("OPENAI_API_KEY")),
        "cloud_setup_approved": False, "gpu_start_approved": False,
        "files_sha256": files,
    }
    (DEST / "setup-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print("Prepared baseline bundle for profile:", PROFILE)
    print("Files snapshotted:", len(files))
    print("AI garment-upload key available locally:", plan["openai_key_present_locally"])
    print("Private viewer settings saved in ignored tools/.env; no values printed.")
    print("No cloud deployment, model download, GPU request or AI request performed.")
    print("Plan:", DEST / "setup-plan.json")


if __name__ == "__main__":
    main()
