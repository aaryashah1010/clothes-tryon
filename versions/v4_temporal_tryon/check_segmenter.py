"""Local comparison of final binary masks, with separate full-call timing."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from clothing import load_segmenter
from replay import recording


def compare(frames, reference, candidate):
    timings = [[], []]
    differences, ious = [], []
    for camera in frames:
        if not differences:
            reference(camera)
            candidate(camera)
        masks = []
        for times, segment in zip(timings, (reference, candidate)):
            start = perf_counter()
            masks.append(segment(camera))
            times.append((perf_counter() - start) * 1000)
        changed = cv2.countNonZero(cv2.bitwise_xor(*masks))
        union = cv2.countNonZero(cv2.bitwise_or(*masks))
        if cv2.countNonZero(masks[0]):
            ious.append(1 - changed / union)
        differences.append(changed)
    if not ious:
        raise ValueError("No foreground in reference masks; cannot establish agreement")
    return dict(frames=len(differences), foreground_frames=len(ious),
                exact_frames=differences.count(0), max_changed_pixels=max(differences),
                min_foreground_iou=min(ious),
                tflite_ms_p50_p95=np.percentile(timings[0], [50, 95]).round(2).tolist(),
                candidate_ms_p50_p95=np.percentile(timings[1], [50, 95]).round(2).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--backend", choices=("onnx-cpu", "cuda"), required=True)
    args = parser.parse_args()
    candidate = load_segmenter(args.backend)
    reference = load_segmenter("tflite")
    # Sample across still, movement and hand-wave sections, not adjacent duplicates.
    cameras = (frame[1] for i, frame in enumerate(recording(args.input)) if i % 32 == 0)
    report = compare(cameras, reference, candidate)
    print(json.dumps({"backend": args.backend, **report}, indent=2))
    if report["max_changed_pixels"]:
        raise SystemExit("Masks differ; review before enabling this backend")
