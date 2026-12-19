"""CPU-only comparison. No network, weights or recording output."""
import argparse
from collections import Counter
from time import perf_counter

import cv2
import numpy as np

from quality import QualityFilter


def synthetic():
    rng = np.random.default_rng(18)
    camera = np.full((432, 768, 3), (187, 104, 35), np.uint8)
    roi = np.zeros(camera.shape[:2], np.uint8)
    roi[150:400, 240:528] = 255
    for i in range(120):
        generated = np.full_like(camera, 128)
        shade = int(rng.integers(-7, 8)) if i < 80 else 0
        generated[130:420, 200:568] = (25+shade, 50+shade, 100+shade)
        cv2.putText(generated, "V5", (330, 280), 0, 2, (240,)*3, 5)
        current = camera.copy()
        if i >= 80:
            x = 180 + 10*(i-80)
            generated[180:340, x:x+60] = current[180:340, x:x+60] = (210, 160, 120)
        yield (i+1)*150, current, generated, roi


def recording(path):
    # Both halves are already displayed, not a synchronized FLUX source pair.
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise ValueError("Cannot open recording")
    try:
        last = -1
        while True:
            ok, frame = video.read()
            if not ok:
                break
            ts = video.get(cv2.CAP_PROP_POS_MSEC)
            if frame.shape != (472, 1536, 3) or ts <= last:
                raise ValueError("Expected timestamped 1536x472 Fynd recording")
            last = ts
            # Stress-test safety even if the entire image were eligible.
            yield ts+1, frame[40:, :768], frame[40:, 768:], np.full((432, 768), 255, np.uint8)
    finally:
        video.release()


def compare(frames, is_synthetic):
    test = QualityFilter()
    counts, times, deltas = Counter(), [], []
    peak = 0
    previous = None
    for i, (ts, camera, image, roi) in enumerate(frames):
        start = perf_counter()
        revision = 2 if is_synthetic and i >= 80 else 1
        out = test.apply(camera, image, roi, dict(epoch=1, conditioning_revision=revision, source_ts=ts), .15)
        times.append((perf_counter()-start)*1000)
        counts[test.reason] += 1
        peak = max(peak, cv2.norm(image, out, cv2.NORM_INF))
        if is_synthetic:
            if 0 < i < 80:
                deltas.append([cv2.mean(cv2.absdiff(a, b), roi)[0]
                               for a, b in zip(previous, (image, out))])
            if i >= 80 and not np.array_equal(image, out):
                raise AssertionError("Unexpected change in moving-hand control")
            previous = image, out
    if not times or peak > 3:
        raise AssertionError("Empty replay or output exceeded correction bound")
    print(dict(counts), "peak change", peak, "filter-only ms p50/p95", np.round(np.percentile(times, [50, 95]), 2))
    if deltas:
        print("Synthetic still-region mean absolute frame delta, control vs V5:", np.round(np.mean(deltas, axis=0), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="*")
    args = parser.parse_args()
    compare(synthetic(), True)
    for path in args.videos:
        print("Display proxy:", path)
        compare(recording(path), False)
