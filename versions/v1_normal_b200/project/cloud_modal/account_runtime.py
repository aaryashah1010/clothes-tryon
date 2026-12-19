"""Build the normal demo runtime image using a CPU function only."""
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
