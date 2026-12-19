"""Prepare and import manually selected CC0 photos without cloud/API/GPU calls.

Run `prepare`, inspect `sheets`, mark accepted review rows `approved`, then `import`.
Original downloads and intermediate masks stay outside the published catalog.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi

from download_catalog import BASE, REPO, REVISION, ROOT, WORK

REVIEW = ROOT / "tools/catalog_photo_review.csv"
PROVENANCE = ROOT / "tools/catalog_photo_sources.json"
QUOTAS = {
    "men": dict(tshirts=10, polos=6, shirts=8, formal=8, sweats=7, jackets=6, bottoms=5),
    "women": dict(tshirts=6, polos=8, shirts=8, formal=8, sweats=5, jackets=10, bottoms=5),
}


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_rows() -> list[dict]:
    rows = read_rows(REVIEW)
    ids, keys = set(), set()
    for row in rows:
        if not re.fullmatch(r"[mw]2-[a-z0-9-]+", row["id"]):
            raise ValueError(f"Invalid ID: {row['id']}")
        if row["id"] in ids or row["key"] in keys:
            raise ValueError("Duplicate garment or source photo")
        ids.add(row["id"])
        keys.add(row["key"])
        if row["category"] not in QUOTAS.get(row["gender"], {}):
            raise ValueError(f"Invalid category/gender: {row['id']}")
        if row["front_state"] not in {"none", "open", "closed", "partial", "unknown"}:
            raise ValueError(f"Invalid front state: {row['id']}")
        if row["sleeves"] not in {"", "long", "short", "none"}:
            raise ValueError(f"Invalid sleeve length: {row['id']}")
        if row["length"] not in {"", "full", "midi", "short"}:
            raise ValueError(f"Invalid bottom length: {row['id']}")
        for field in ("layered", "hood", "pattern"):
            if row[field] not in {"true", "false"}:
                raise ValueError(f"Invalid boolean {field}: {row['id']}")
        if not 0 <= float(row["crop_top"]) < 0.3:
            raise ValueError(f"Invalid top crop: {row['id']}")
    return rows


def prepare(only: list[str] | None = None) -> None:
    model = WORK / "models/u2netp.onnx"
    if not model.exists() or hashlib.md5(model.read_bytes()).hexdigest() != "8e83ca70e441ab06c318d82300c84806":
        raise ValueError("Missing/incorrect U2NetP model; see PRODUCTION_PLAN.md for the CPU setup command")
    rows = selected_rows()
    if only:
        missing = set(only) - {row["id"] for row in rows}
        if missing:
            raise ValueError(f"Unknown garment IDs: {sorted(missing)}")
        rows = [row for row in rows if row["id"] in only]
    candidates = {row["key"]: row for row in read_rows(WORK / "candidates.csv")}
    output = WORK / "prepared"
    output.mkdir(exist_ok=True)
    cv2.setNumThreads(2)  # keep the laptop responsive
    net = cv2.dnn.readNetFromONNX(str(model))
    prior = WORK / "prepared.json"
    records = json.loads(prior.read_text(encoding="utf-8")) if only and prior.exists() else []
    records = [record for record in records if record["id"] not in {row["id"] for row in rows}]
    for number, row in enumerate(rows, 1):
        source = candidates[row["key"]]
        original_path = WORK / source["file"]
        if digest(original_path) != source["sha256"]:
            raise ValueError(f"Changed original: {row['key']}")
        image = ImageOps.exif_transpose(Image.open(original_path)).convert("RGB")
        top = round(float(row["crop_top"]) * image.height)
        image = image.crop((0, top, image.width, image.height))
        pixels = np.asarray(image.resize((320, 320), Image.Resampling.LANCZOS)).astype(np.float32) / 255
        pixels /= max(float(pixels.max()), 1e-8)
        blob = ((pixels - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1).astype(np.float32)[None]
        net.setInput(blob)
        mask = net.forward().squeeze()
        mask = (mask - mask.min()) / max(float(mask.max() - mask.min()), 1e-8)
        mask = cv2.resize(mask, image.size, interpolation=cv2.INTER_LINEAR)
        binary = mask > 0.5
        labels, count = ndi.label(binary)
        if not count:
            raise ValueError(f"Empty mask: {row['key']}")
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        component = labels == sizes.argmax()
        # Keep soft boundary pixels around the garment; reject detached background objects.
        support = ndi.binary_dilation(component, iterations=2)
        alpha = np.clip((mask - 0.15) / 0.7, 0, 1) * support
        ys, xs = np.where(component)
        pad = max(4, round(max(image.size) * .02))
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
               min(image.width, xs.max() + pad + 1), min(image.height, ys.max() + pad + 1))
        rgba = image.convert("RGBA")
        rgba.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
        rgba = rgba.crop(box)
        target = output / f"{row['id']}.png"
        rgba.save(target, optimize=True)
        records.append({"id": row["id"], "key": row["key"], "source": source,
                        "cutout_sha256": digest(target), "crop_top": row["crop_top"],
                        "width": rgba.width, "height": rgba.height,
                        "method": "U2NetP CPU mask; crop; no garment generation"})
        if number % 10 == 0:
            print(f"Prepared {number}/{len(rows)}", flush=True)
    (WORK / "prepared.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print("Prepared images require visual approval before import.")


def sheets() -> None:
    rows = selected_rows()
    output = WORK / "review"
    output.mkdir(exist_ok=True)
    for gender in QUOTAS:
        group = [row for row in rows if row["gender"] == gender]
        for start in range(0, len(group), 25):
            selected = group[start:start + 25]
            sheet = Image.new("RGB", (1000, 1250), "#eceaf0")
            draw = ImageDraw.Draw(sheet)
            for number, row in enumerate(selected):
                x, y = number % 5 * 200, number // 5 * 250
                with Image.open(WORK / "prepared" / f"{row['id']}.png") as original:
                    thumb = ImageOps.contain(original.convert("RGBA"), (184, 205))
                    tile = Image.new("RGBA", (190, 211), "white")
                    tile.alpha_composite(thumb, ((190 - thumb.width) // 2, (211 - thumb.height) // 2))
                    sheet.paste(tile.convert("RGB"), (x + 5, y + 4))
                draw.text((x + 6, y + 219), f"{row['key']} {row['category']} {row['front_state']}", fill="black")
                draw.text((x + 6, y + 234), row["name"][:30], fill="black")
            sheet.save(output / f"selected-{gender}-{start // 25 + 1}.jpg", quality=94)
    cards = []
    candidates = {row["key"]: row for row in read_rows(WORK / "candidates.csv")}
    for row in rows:
        source = candidates[row["key"]]
        cards.append(f'<article><img src="../prepared/{row["id"]}.png" alt="{html.escape(row["name"])}">'
                     f'<h3>{html.escape(row["name"])}</h3><p>{row["gender"]} / {row["category"]} / {row["front_state"]}</p>'
                     f'<a href="../{source["file"]}">Original photo</a> · <a href="{source["source_url"]}">CC0 source</a></article>')
    (output / "selected.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Catalog photo review</title>'
        '<style>body{font:16px system-ui;background:#f3f1f6;margin:30px;color:#211d2b}'
        'main{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:18px}'
        'article{background:white;padding:16px;border-radius:14px}img{width:100%;height:260px;object-fit:contain}'
        'h3{font-size:17px}p,a{font-size:13px}a{color:#6742d6}</style>'
        '<h1>100 new garment photos</h1><p>50 men + 50 women. Local CPU cutouts; live GPU fidelity is untested.</p>'
        '<main>' + ''.join(cards) + '</main>', encoding="utf-8")
    print(output / "selected.html")


def manifest_entry(row: dict, image: Image.Image) -> dict:
    width, height = image.size
    rgba = np.asarray(image.convert("RGBA"))
    mask = rgba[:, :, 3] > 128
    widths = np.array([(np.where(line)[0].max() - np.where(line)[0].min() + 1) if line.any() else 0 for line in mask])
    y = min(int(np.argmax(widths >= .62 * widths.max())) + int(.025 * height), height - 1)
    left, right = np.where(mask[y])[0][[0, -1]]
    swatch = rgba[:, :, :3][mask].mean(axis=0).astype(int)
    result = {"id": row["id"], "name": row["name"], "category": row["category"],
              "gender": row["gender"], "colour": row["colour"],
              "file": f"garments/{row['id']}.png", "width": width, "height": height,
              "shoulderY": round(y / height, 4), "shoulderLeft": round(int(left) / width, 4),
              "shoulderRight": round(int(right) / width, 4), "swatch": "#%02x%02x%02x" % tuple(swatch),
              "sleeveL": None, "sleeveR": None, "frontState": row["front_state"],
              **{key: row[key] == "true" for key in ("layered", "hood", "pattern")}}
    if row["sleeves"]:
        result["sleeves"] = row["sleeves"]
    if row["length"]:
        result["length"] = row["length"]
    return result


def import_photos() -> None:
    rows = selected_rows()
    if any(row["status"] not in {"approved", "imported"} for row in rows):
        raise ValueError("Review every prepared image and mark its CSV row approved before import")
    expected = Counter({(gender, category): count for gender, values in QUOTAS.items() for category, count in values.items()})
    actual = Counter((row["gender"], row["category"]) for row in rows)
    if actual != expected:
        raise ValueError(f"Review inventory does not meet the exact 100-item quotas: {actual}")
    records = {record["id"]: record for record in json.loads((WORK / "prepared.json").read_text(encoding="utf-8"))}
    manifest_path = ROOT / "site/src/garments.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = {item["id"]: item for item in manifest}
    prior = json.loads(PROVENANCE.read_text(encoding="utf-8")) if PROVENANCE.exists() else {"items": []}
    known = {item["id"] for item in prior["items"]}
    entries, provenance = [], []
    source_hashes = set()
    for row in rows:
        gid = row["id"]
        if gid in existing and gid not in known:
            raise ValueError(f"Refusing to replace an existing garment: {gid}")
        record = records[gid]
        if record["source"]["sha256"] in source_hashes:
            raise ValueError(f"Duplicate source image: {gid}")
        source_hashes.add(record["source"]["sha256"])
        prepared = WORK / "prepared" / f"{gid}.png"
        original = WORK / record["source"]["file"]
        if digest(prepared) != record["cutout_sha256"] or digest(original) != record["source"]["sha256"]:
            raise ValueError(f"Changed reviewed file: {gid}; prepare and review again")
        if record["key"] != row["key"] or record["crop_top"] != row["crop_top"]:
            raise ValueError(f"Review/cutout mismatch: {gid}")
        with Image.open(prepared) as image:
            entry = manifest_entry(row, image)
            entries.append(entry)
        provenance.append({**record, "source": {**record["source"], "status": "accepted-local"},
                           "garment": entry, "license": "CC0-1.0", "live_checked": False})
    # All rows/files validated before touching catalog assets.
    for row in rows:
        gid = row["id"]
        for directory, suffix, source in [
            (ROOT / "site/public/garments", ".png", WORK / "prepared" / f"{gid}.png"),
            (ROOT / "garments/flat-source", ".png", WORK / "prepared" / f"{gid}.png"),
            (ROOT / "garments/download-source", ".jpg", WORK / records[gid]["source"]["file"]),
        ]:
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, directory / f"{gid}{suffix}")
    all_items = [item for item in manifest if item["id"] not in {row["id"] for row in rows}] + entries
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(all_items, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    source_info = {"dataset": REPO, "revision": REVISION, "license": "CC0-1.0",
                   "license_url": f"{REPO}/blob/{REVISION}/LICENSE",
                   "publisher": "Alexey Grigorev and the Clothing Dataset contributors",
                   "gender_assignment": "Catalog placement by visible style; source has no gender labels. Includes unisex basics.",
                   "preparation": "U2NetP CPU masks and cropping; no generated garment pixels",
                   "items": provenance}
    PROVENANCE.write_text(json.dumps(source_info, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(WORK / "source/LICENSE", ROOT / "garments/download-source/LICENSE-CC0.txt")
    for row in rows:
        row["status"] = "imported"
    write_rows(REVIEW, rows)
    print(f"Imported {len(entries)} photos; catalog now {len(all_items)} items")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "sheets", "import"))
    parser.add_argument("--only", nargs="+", help="Reprepare only these garment IDs")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.only)
    else:
        {"sheets": sheets, "import": import_photos}[args.command]()
