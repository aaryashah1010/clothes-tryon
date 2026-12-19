"""Local, free comparison of downloaded H100 PNGs against the frozen B200 reference.

Usage (after the approved H100 run downloaded its results):
    python compare_b200.py --h100-dir <downloaded results-h100 folder> \
        --b200-dir "D:/Projects/ring_virtual_tryon/.local_runs/full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d/results/gpu_resident" \
        --out reports/b200_compare

Produces comparison.json (per-image difference numbers) and side_by_side.html
(B200 | H100 | amplified difference) for a person to review. Exact pixel
equality across different GPUs is not expected; the review judges visible
garment, text, face and background differences.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

PAIRS = ("print-shirt_plain-tee", "print-shirt_closed-blazer",
         "plain-person_print-tee", "plain-person_closed-blazer")


def metrics(a, b):
    import numpy as np
    da = a.astype(np.float64)
    db = b.astype(np.float64)
    diff = np.abs(da - db)
    mse = float((diff ** 2).mean())
    return {
        "mae": round(float(diff.mean()), 4),
        "rmse": round(math.sqrt(mse), 4),
        "max_channel_error": int(diff.max()),
        "p99_abs": float(round(float(__import__("numpy").percentile(diff, 99)), 2)),
        "psnr_db": round(10 * math.log10(255 ** 2 / mse), 2) if mse else None,
        "pixels_identical": bool((a == b).all()),
    }


def b64png(bgr):
    import cv2
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h100-dir", type=Path, required=True,
                    help="downloaded results folder containing paired_outputs/gpu_resident/*.png")
    ap.add_argument("--b200-dir", type=Path, required=True,
                    help="the frozen B200 gpu_resident results folder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import cv2
    import numpy as np
    args.out.mkdir(parents=True, exist_ok=True)

    def find(root: Path, label: str) -> Path:
        for candidate in (root / "paired_outputs" / "gpu_resident" / f"{label}.png",
                          root / f"{label}.png"):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"{label}.png not found under {root}")

    rows = []
    sections = []
    for label in PAIRS:
        b200 = cv2.imread(str(find(args.b200_dir, label)), cv2.IMREAD_COLOR)
        h100 = cv2.imread(str(find(args.h100_dir, label)), cv2.IMREAD_COLOR)
        if b200 is None or h100 is None or b200.shape != h100.shape:
            raise RuntimeError(f"Unreadable or mismatched shapes for {label}")
        m = metrics(b200, h100)
        rows.append({"pair": label, **m})
        amplified = np.clip(np.abs(b200.astype(np.int16) - h100.astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        sections.append(
            f"<h2>{label}</h2><p>MAE {m['mae']} &middot; RMSE {m['rmse']} &middot; max {m['max_channel_error']}"
            f" &middot; PSNR {m['psnr_db']} dB &middot; identical: {m['pixels_identical']}</p>"
            f"<div class='row'><figure><img src='{b64png(b200)}'><figcaption>B200 (reference)</figcaption></figure>"
            f"<figure><img src='{b64png(h100)}'><figcaption>H100 (this run)</figcaption></figure>"
            f"<figure><img src='{b64png(amplified)}'><figcaption>|difference| &times; 8</figcaption></figure></div>")

    (args.out / "comparison.json").write_text(json.dumps({
        "reference": str(args.b200_dir), "candidate": str(args.h100_dir), "pairs": rows,
        "note": ("Different GPUs are not expected to be bit-identical. A person must judge visible garment, "
                 "text, face and background differences on side_by_side.html; no formal accuracy score exists."),
    }, indent=2) + "\n")
    (args.out / "side_by_side.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>H100 vs B200</title><style>"
        "body{font-family:sans-serif;background:#111;color:#eee;margin:24px}"
        ".row{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0}img{width:420px;display:block}"
        "figcaption{text-align:center;padding:4px;color:#aaa}</style>"
        "<h1>H100 against the frozen B200 reference (identical inputs, seed 52, gpu_resident)</h1>"
        + "".join(sections), encoding="utf-8")
    print(json.dumps({"pairs": rows}, indent=2))


if __name__ == "__main__":
    main()
