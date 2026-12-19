"""Compare the same raw originals with V5 off/on, before interpolation."""
import argparse
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from quality import QualityFilter
from replay import synthetic


def example():
    """Generate a local, lossless fixture with an independent clean shade."""
    local = Path(__file__).resolve().parent / ".local"
    local.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="paired-", dir=local))
    rows = []
    for i, (ts, camera, generated, mask) in enumerate(synthetic()):
        target = np.full_like(camera, 128)
        target[130:420, 200:568] = (25, 50, 100)
        cv2.putText(target, "V5", (330, 280), 0, 2, (240,)*3, 5)
        if i >= 80:
            x = 180 + 10*(i-80)
            hand = np.s_[180:340, x:x+60]
            target[hand] = camera[hand]
            mask = mask.copy()
            mask[hand] = 0
        row = dict(ms=ts, epoch=1, conditioning_revision=1 if i < 80 else 2,
                   generated_source_ms=ts, kind="original")
        for name, image in dict(camera=camera, generated=generated, mask=mask, target=target).items():
            row[name] = f"{i:04}-{name}.png"
            if not cv2.imwrite(str(folder / row[name]), image):
                raise OSError("Cannot write fixture")
        rows.append(row)
    (folder / "frames.json").write_text(json.dumps(rows, indent=2))
    return folder


def frames(folder):
    folder = folder.resolve()
    rows = json.loads((folder / "frames.json").read_text())
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Expected at least two matched originals")
    previous = None
    for row in rows:
        ts = row["ms"]
        key = row["epoch"], row["conditioning_revision"]
        if (any(type(v) is not int or v < 1 for v in key)
                or type(ts) not in (int, float) or not math.isfinite(ts) or ts <= 0
                or row["kind"] != "original" or row["generated_source_ms"] != ts
                or (previous and (key < previous[0] or (key[0] == previous[0][0] and ts <= previous[1])))):
            raise ValueError("Invalid session, revision, timestamp or original")
        previous = key, ts
        images = {}
        paths = set()
        for name in ("camera", "generated", "mask", "target"):
            path = (folder / row[name]).resolve()
            if not path.is_relative_to(folder) or path in paths or path.suffix.lower() != ".png":
                raise ValueError("Expected distinct local PNGs")
            paths.add(path)
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            shape = (432, 768) if name == "mask" else (432, 768, 3)
            if image is None or image.shape != shape or image.dtype != np.uint8:
                raise ValueError(f"Wrong dimensions or format: {name}")
            images[name] = image
        mask = images["mask"]
        if not cv2.countNonZero(mask) or cv2.countNonZero(cv2.inRange(mask, 1, 254)):
            raise ValueError("Expected visible garment pixels and binary mask")
        yield key, ts, images


def compare(folder):
    candidate = QualityFilter()
    errors, changes = [], []
    previous = None
    applied = 0
    for key, ts, images in frames(folder):
        meta = dict(epoch=key[0], conditioning_revision=key[1], source_ts=ts)
        original, mask = images["generated"], images["mask"]
        result = candidate.apply(images["camera"], original, mask, meta, .15)
        applied += int(candidate.applied)
        if cv2.norm(result, original, cv2.NORM_INF, mask=cv2.bitwise_not(mask)):
            raise AssertionError("Changed pixels outside the supplied region")
        # Compare temporal *error*, not raw differences that reward frozen motion.
        residuals = [cv2.subtract(frame, images["target"], dtype=cv2.CV_16S)
                     for frame in (original, result)]
        errors.append([cv2.norm(r, cv2.NORM_L1, mask=mask)/(3*cv2.countNonZero(mask)) for r in residuals])
        if previous and key == previous[0] and ts - previous[1] <= 250:
            overlap = mask & previous[2]
            n = cv2.countNonZero(overlap)
            if n:
                changes.append([cv2.norm(r, old, cv2.NORM_L1, mask=overlap)/(3*n)
                                for r, old in zip(residuals, previous[3])])
        previous = key, ts, mask, residuals
    if not changes:
        raise ValueError("No comparable within-revision frame pairs")
    return dict(frames=len(errors), filtered=applied, transitions=len(changes),
                order=["raw", "v5"], garment_mae=np.mean(errors, axis=0).tolist(),
                temporal_error_delta=np.mean(changes, axis=0).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    clip = args.folder or example()
    print(clip)
    print(json.dumps(compare(clip), indent=2))
