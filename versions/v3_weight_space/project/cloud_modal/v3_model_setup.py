"""CPU-only model storage preparation for the new demo workspace."""
import json
from pathlib import Path
import modal

app = modal.App("fynd-tryon-v3-model-setup")
models = modal.Volume.from_name("fynd-tryon-models", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub").add_local_file(__file__, "/root/v3_model_setup.py")

@app.function(image=image, volumes={"/models": models}, cpu=1, memory=2048,
              region="ap-south", timeout=900, retries=0, max_containers=1, include_source=False)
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
