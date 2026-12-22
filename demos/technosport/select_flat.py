"""Pick the best FLUX candidate per product and flag the ones that do not match the photo. Free, CPU only.

For every product it compares each candidate's garment pixels with the garment pixels of the original
model photo (colour mix, so lost patterns / colour blocking / wrong colour score low) and keeps the best seed.
It cannot see invented text or a wrong zip, so those stay a manual check (see `zip_risk`).

  python select_flat.py            # data/flat_flux2/*_s*.jpg -> data/flat_best/<id>.jpg + data/selection.json
  python select_flat.py --pilot    # score the 10 pilot pictures in data/flat_flux/ (for calibration)
"""
import argparse
import json
import pathlib
import re
import shutil

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
HIST_OK = 0.50      # colour-mix overlap needed to count as a match (calibrated on the 10 pilot pictures)
DELTA_E_OK = 20.0   # mean Lab colour distance allowed
REJECT_DE = 40.0    # colour clearly wrong: reject outright
ZIP_WORDS = re.compile(r"zipper neck|half zip|quarter zip|henley", re.I)


def lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def border_colour(img_lab):
    h, w = img_lab.shape[:2]
    edge = np.concatenate([img_lab[:6].reshape(-1, 3), img_lab[-6:].reshape(-1, 3),
                           img_lab[:, :6].reshape(-1, 3), img_lab[:, -6:].reshape(-1, 3)])
    return np.median(edge, axis=0)


def candidate_pixels(path, kind="top"):
    """Garment pixels from the middle of a flat picture (away from the grey backdrop and the edges)."""
    img = cv2.resize(cv2.imread(str(path)), (256, 256))
    L = lab(img)
    y0, y1 = (0.30, 0.62) if kind == "top" else (0.30, 0.70)
    core = L[int(256 * y0):int(256 * y1), int(256 * 0.32):int(256 * 0.68)].reshape(-1, 3)
    bg = border_colour(L)
    far = core[np.linalg.norm(core - bg, axis=1) > 10]
    return far if len(far) > 300 else core


def photo_pixels(path, kind, jacket=False):
    """Garment pixels from the chest (or thigh) of the model photo. The centre is almost always garment;
    whole-body windows pick up the studio backdrop instead. For jackets (often worn open over another
    top) use the two strips either side of the centre. No skin filter: pink/mauve garments look like skin."""
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    y0, y1 = (0.34, 0.58) if kind == "top" else (0.64, 0.86)
    if kind == "top" and jacket:
        strips = [img[int(h * y0):int(h * y1), int(w * a):int(w * b)] for a, b in ((0.27, 0.40), (0.60, 0.73))]
        return np.concatenate([lab(s).reshape(-1, 3) for s in strips])
    return lab(img[int(h * y0):int(h * y1), int(w * 0.40):int(w * 0.60)]).reshape(-1, 3)


def hist(px):
    h, _ = np.histogramdd(px, bins=(6, 8, 8), range=((0, 255), (0, 255), (0, 255)))
    return h / max(1, h.sum())


def score(cand_px, photo_px):
    if len(cand_px) < 500:
        return 0.0, 99.0
    overlap = float(np.minimum(hist(cand_px), hist(photo_px)).sum())
    delta = float(np.linalg.norm(np.median(cand_px, axis=0) - np.median(photo_px, axis=0)))
    return overlap, delta


is_jacket = lambda r: r["breadcrumb"][2].lower() in ("jackets",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    recs = {}
    for line in (DATA / "products.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        recs[r["id"]] = r
    kind_of = lambda r: "bottom" if r["breadcrumb"][2].lower() in (
        "trackpants", "joggers", "cargo joggers", "cargo trackpants", "trousers", "pants", "shorts", "cargo shorts") else "top"
    if a.pilot:
        for p in sorted((DATA / "flat_flux").glob("*.png")):
            r = recs[p.stem]
            o, d = score(candidate_pixels(p, kind_of(r)), photo_pixels(DATA / "images" / f"{p.stem}.jpg", kind_of(r), is_jacket(r)))
            print(f"{p.stem:>6} overlap={o:.2f} dE={d:5.1f}  {'REJECT' if d > REJECT_DE else 'OK    ' if o >= HIST_OK and d <= DELTA_E_OK else 'review'}  {r['name'][:55]}")
        return
    src, best_dir = DATA / "flat_flux2", DATA / "flat_best"
    best_dir.mkdir(exist_ok=True)
    out = {}
    for pid in sorted({p.name.split("_s")[0] for p in src.glob("*_s*.jpg")}):
        r = recs[pid]
        kind = kind_of(r)
        photo = photo_pixels(DATA / "images" / f"{pid}.jpg", kind, is_jacket(r))
        cands = []
        for p in sorted(src.glob(f"{pid}_s*.jpg")):
            o, d = score(candidate_pixels(p, kind), photo)
            cands.append({"file": p.name, "overlap": round(o, 3), "delta_e": round(d, 1)})
        top = max(cands, key=lambda c: (c["overlap"] - c["delta_e"] / 100))
        ok = top["overlap"] >= HIST_OK and top["delta_e"] <= DELTA_E_OK
        wrong = top["delta_e"] > REJECT_DE
        pattern = str((r.get("attributes") or {}).get("Pattern", "")).lower()
        out[pid] = {"name": r["name"], "kind": kind, "best": top, "candidates": cands,
                    "colour_match": ok, "patterned": pattern not in ("solid", "none", ""),
                    "zip_risk": bool(ZIP_WORDS.search(r["name"])), "needs_review": (not ok) or bool(ZIP_WORDS.search(r["name"])),
                    "tier": "reject" if wrong else "review" if (not ok or ZIP_WORDS.search(r["name"])) else "pass"}
        shutil.copyfile(src / top["file"], best_dir / f"{pid}.jpg")
    (DATA / "selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    n = len(out)
    tiers = {k: sum(v["tier"] == k for v in out.values()) for k in ("pass", "review", "reject")}
    print(f"{n} products; {tiers}; patterned {sum(v['patterned'] for v in out.values())}")


if __name__ == "__main__":
    main()
