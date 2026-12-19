"""Synthetic ONNX throughput and numerical comparison, not garment accuracy."""
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from clothing import clothing_mask, load_segmenter, normalized_rgb


def compare_backends(path, frames):
    ort.preload_dlls(cuda=False, cudnn=True, directory="")
    models = {name: load_segmenter(name, path) for name in ("cuda", "onnx-cpu")}
    timings = {name: [] for name in models}
    inference = {name: [] for name in models}
    max_error = 0.
    changed = nonempty = 0
    for i, (_, camera, *_) in enumerate(frames):
        predictions, masks = [], []
        for name, model in models.items():
            start = perf_counter()
            tensor = normalized_rgb(camera)
            ready = perf_counter()
            logits = model.predict(tensor)
            done = perf_counter()  # NumPy return includes synchronization and transfer.
            mask = clothing_mask(logits, camera.shape[:2])
            if i >= 5:
                timings[name].append((perf_counter() - start) * 1000)
                inference[name].append((done - ready) * 1000)
            predictions.append(logits)
            masks.append(mask)
        error = float(np.max(np.abs(predictions[0] - predictions[1])))
        if not np.isfinite(error):
            raise ValueError("Nonfinite segmentation logits")
        max_error = max(max_error, error)
        changed += int(not np.array_equal(*masks))
        nonempty += int(bool(cv2.countNonZero(masks[1])))
    if not timings["cuda"]:
        raise ValueError("Insufficient frames after warmup")
    return dict(timed_frames=len(timings["cuda"]), compared_frames=len(timings["cuda"]) + 5,
                cpu_foreground_frames=nonempty, different_masks=changed, max_logit_error=max_error,
                full_ms_p50_p95={k: np.percentile(v, [50, 95]).round(3).tolist() for k, v in timings.items()},
                inference_ms_p50_p95={k: np.percentile(v, [50, 95]).round(3).tolist() for k, v in inference.items()})
