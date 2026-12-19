"""Download the pinned public model files, check them, and link them into FluxRT.

  python download_models.py                download (if missing), verify, link
  python download_models.py --verify-only  for offline servers: verify and link files you copied
"""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("RUNTIME_DIR") or ROOT / "runtime").resolve()
LOCK = json.loads((ROOT / "models.lock.json").read_text())


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    verify_only = "--verify-only" in sys.argv
    for model in LOCK["models"]:
        folder = RUNTIME / "models" / model["folder"]
        if not verify_only:
            from huggingface_hub import snapshot_download
            print("downloading", model["repo_id"], flush=True)
            snapshot_download(model["repo_id"], revision=model["revision"], local_dir=folder,
                              allow_patterns=[f["path"] for f in model["files"]])
        for file in model["files"]:
            path = folder / file["path"]
            if not path.is_file() or path.stat().st_size != file["bytes"]:
                raise SystemExit("Missing or wrong size: " + str(path))
            if file.get("sha256") and sha256(path) != file["sha256"]:
                raise SystemExit("Checksum mismatch: " + str(path))
        link = RUNTIME / "FluxRT" / model["folder"]
        if not link.exists():
            link.symlink_to(folder, target_is_directory=True)
        print("verified", model["folder"], flush=True)


if __name__ == "__main__":
    main()
