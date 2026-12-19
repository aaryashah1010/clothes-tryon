"""Wall-clock camera replay. The delayed camera proxy is NOT a FLUX prediction."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import time

import numpy as np

from async_mirror import AsyncMirror
from clothing import BACKENDS, load_segmenter
from replay import recording


class DelayedCamera:
    def __init__(self):
        self.queue = deque(maxlen=8)
        self.next_send = 0
        self.now = 0

    def offer_frame(self, frame, ts, epoch):
        if ts < self.next_send:
            return False
        self.queue.append((frame.copy(), ts, epoch))
        self.next_send = ts + 150
        return True

    def read_result(self):
        result = None
        while self.queue and self.queue[0][1] + 400 <= self.now:
            frame, ts, epoch = self.queue.popleft()
            result = frame, dict(epoch=epoch, conditioning_revision=1, source_ts=ts,
                                 interpolation_count=1, interpolation_index=0, stability_applied=False)
        return result


def run(frames, segment, start_ms, duration_ms):
    proxy = DelayedCamera()
    pipeline = AsyncMirror(segment, proxy)
    modes = Counter()
    times, active, ages = [], [], []
    origin = None
    dropped = 0
    try:
        for ts, camera, *_ in frames:
            if ts < start_ms:
                continue
            if ts >= start_ms + duration_ms:
                break
            if origin is None:
                origin = time.perf_counter() - ts / 1000
            wait = origin + ts / 1000 - time.perf_counter()
            if wait < -.033:
                dropped += 1
                continue
            if wait > 0:
                time.sleep(wait)
            proxy.now = ts
            before = time.perf_counter()
            _, used, mode = pipeline.step(camera, ts, 1, 1)
            elapsed = (time.perf_counter() - before) * 1000
            times.append(elapsed)
            modes[mode] += 1
            if used.any():
                active.append(elapsed)
                ages.append(ts - pipeline.reference[0])
    finally:
        pipeline.close()
    if not times:
        raise ValueError("No input frames in requested window")

    def percentiles(values):
        return np.percentile(values, [50, 95]).round(2).tolist() if values else None

    return dict(experiment="delayed_camera_proxy", processed=len(times), dropped=dropped,
                mask_updates=pipeline.mask_updates, mask_errors=pipeline.mask_errors,
                accepted_keys=pipeline.results, modes=dict(modes), active=len(active),
                step_ms_p50_p95=percentiles(times), active_step_ms_p50_p95=percentiles(active),
                active_mask_age_ms_p50_p95=percentiles(ages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--backend", choices=BACKENDS, default="tflite")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--start-ms", type=int, default=2000)
    parser.add_argument("--duration-ms", type=int, default=6000)
    args = parser.parse_args()
    if args.start_ms < 0 or args.duration_ms <= 0:
        parser.error("Expected a nonnegative start and positive duration")
    segmenter = load_segmenter(args.backend, args.model)
    report = run(recording(args.input), segmenter, args.start_ms, args.duration_ms)
    print(json.dumps({"backend": args.backend, **report}, indent=2))
