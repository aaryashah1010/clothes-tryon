"""Download a pinned, CC0 clothing-photo pool for manual catalog review (CPU only).

    python tools/download_catalog.py fetch
    python tools/download_catalog.py sheets

This never calls Modal or an image API. Downloaded candidates are NOT automatically
approved or published. The dataset's labels/kids flag also require visual review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "garments" / "catalog-expansion"
REVISION = "7ed86a9cc56763b6acb35e41cb35184e43a5d218"
REPO = "https://github.com/alexeygrigorev/clothing-dataset"
BASE = f"https://raw.githubusercontent.com/alexeygrigorev/clothing-dataset/{REVISION}"
# Extra options allow rejecting rear views, folded clothes, hangers and poor photos.
LIMITS = {"T-Shirt": 70, "Polo": 65, "Shirt": 65, "Blouse": 23,
          "Blazer": 65, "Outwear": 70, "Hoodie": 55,
          "Longsleeve": 55, "Pants": 45}
PREFIX = {label: f"{n:02d}" for n, label in enumerate(LIMITS, 1)}
FIELDS = ["key", "source_id", "source_label", "sender_id", "file", "width",
          "height", "sha256", "source_url", "license", "status"]


def request(url: str, limit: int = 20 * 1024 * 1024) -> bytes:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FyndCatalogReview/1.0"})
            with urllib.request.urlopen(req, timeout=40) as response:
                data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f"Response too large: {url}")
            return data
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("unreachable")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def fetch() -> None:
    source = WORK / "source"
    source.mkdir(parents=True, exist_ok=True)
    (WORK / "originals").mkdir(exist_ok=True)
    for name in ("LICENSE", "README.md", "images.csv"):
        (source / name).write_bytes(request(f"{BASE}/{name}"))
    (source / "provenance.json").write_text(json.dumps({
        "repository": REPO, "revision": REVISION, "license": "CC0-1.0",
        "license_url": f"{REPO}/blob/{REVISION}/LICENSE",
        "publisher": "Alexey Grigorev and the Clothing Dataset contributors",
        "selection": "Adult flag only; visual approval is separate.",
    }, indent=2) + "\n", encoding="utf-8")
    with (source / "images.csv").open(encoding="utf-8") as handle:
        inventory = list(csv.DictReader(handle))
    chosen = []
    for label, limit in LIMITS.items():
        pool = [row for row in inventory if row["label"] == label and row["kids"] == "False"]
        random.Random(20261119).shuffle(pool)
        for number, row in enumerate(pool[:limit], 1):
            chosen.append((f"{PREFIX[label]}-{number:03d}", row))

    def download(item: tuple[str, dict]) -> dict:
        key, row = item
        url = f"{BASE}/images/{row['image']}.jpg"
        relative = f"originals/{row['image']}.jpg"
        target = WORK / relative
        data = target.read_bytes() if target.exists() else request(url)
        with Image.open(io.BytesIO(data)) as picture:
            picture.verify()
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
        if not target.exists():
            target.write_bytes(data)
        return {"key": key, "source_id": row["image"], "source_label": row["label"],
                "sender_id": row["sender_id"], "file": relative, "width": width,
                "height": height, "sha256": hashlib.sha256(data).hexdigest(),
                "source_url": url, "license": "CC0-1.0", "status": "unreviewed"}

    results, errors = [], []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(download, item): item[0] for item in chosen}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                errors.append({"key": futures[future], "error": str(error)})
            if (len(results) + len(errors)) % 50 == 0:
                print(f"Downloaded/cached {len(results)}; failures {len(errors)}", flush=True)
    results.sort(key=lambda row: row["key"])
    write_csv(WORK / "candidates.csv", results)
    (WORK / "download_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} candidates to {WORK}; {len(errors)} errors")
    if errors:
        raise SystemExit(1)


def sheets(page_size: int = 40) -> None:
    with (WORK / "candidates.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    output = WORK / "review"
    output.mkdir(exist_ok=True)
    for label in LIMITS:
        group = [row for row in rows if row["source_label"] == label]
        for start in range(0, len(group), page_size):
            selected = group[start:start + page_size]
            cell_w, cell_h, columns = 180, 210, 8
            sheet = Image.new("RGB", (columns * cell_w, ((len(selected) + columns - 1) // columns) * cell_h), "white")
            draw = ImageDraw.Draw(sheet)
            for number, row in enumerate(selected):
                x, y = number % columns * cell_w, number // columns * cell_h
                with Image.open(WORK / row["file"]) as original:
                    thumb = ImageOps.contain(ImageOps.exif_transpose(original).convert("RGB"), (cell_w - 8, cell_h - 28))
                    sheet.paste(thumb, (x + (cell_w - thumb.width) // 2, y))
                draw.text((x + 5, y + cell_h - 24), f"{row['key']} {row['width']}x{row['height']}", fill="black")
            name = f"{PREFIX[label]}-{label.lower()}-{start // page_size + 1}.jpg"
            sheet.save(output / name, quality=90)
    print(f"Review sheets saved to {output}")


def model() -> None:
    """Download only the free segmentation weights used by the local CPU tool."""
    target = WORK / "models/u2netp.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    data = target.read_bytes() if target.exists() else request(
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx")
    if hashlib.md5(data).hexdigest() != "8e83ca70e441ab06c318d82300c84806":
        raise ValueError("Unexpected U2NetP model checksum")
    target.write_bytes(data)
    print("Local CPU model ready; checksum verified. No inference/API/GPU requested.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "sheets", "model"))
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
    elif args.command == "sheets":
        sheets()
    else:
        model()


if __name__ == "__main__":
    main()
