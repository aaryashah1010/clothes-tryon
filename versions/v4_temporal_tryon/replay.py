"""Local, causal replay with known source IDs and simulated inference delay."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from temporal import Keyframe, Mirror


def synthetic():
    rng = np.random.default_rng(42)
    texture = cv2.resize(rng.integers(25, 230, (60, 60, 3), np.uint8), (240, 240))
    y, x = np.indices((240, 240))
    checks = np.where((x // 16 + y // 16) % 2, 70, 180).astype(np.uint8)
    for i in range(180):
        left = 264 + max(0, i - 89)
        camera = np.full((432, 768, 3), 40, np.uint8)
        mask = np.zeros(camera.shape[:2], np.uint8)
        roi = np.s_[130:370, left:left + 240]
        camera[roi] = texture
        mask[roi] = 255
        target = camera.copy()
        target[roi] = checks[..., None]
        generated = target.copy()
        generated[roi] += 8 if (i // 5) % 2 else 0
        if 130 <= i < 150:
            hand = np.s_[180:290, 420:460]
            mask[hand] = 0
            for image in (camera, target, generated):
                image[hand] = (55, 120, 200)
        yield i * 1000 / 30, camera, mask, generated, target


def recording(path):
    # The display half is delayed and interpolated, not a matched source label.
    video = cv2.VideoCapture(str(path))
    last = -1
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            now = video.get(cv2.CAP_PROP_POS_MSEC)
            if frame.shape[:2] != (472, 1536) or now <= last:
                raise ValueError("Expected timestamped 1536x472 Fynd recording")
            last = now
            if now >= 32000:
                break
            camera = frame[40:, :768].copy()
            mask = np.zeros(camera.shape[:2], np.uint8)
            mask[160:400, 264:504] = 255
            yield now, camera, mask, camera, camera
    finally:
        video.release()


def paired(folder):
    # One continuous garment and session. Use a separate directory per revision.
    for row in json.loads((folder / "frames.json").read_text()):
        images = [cv2.imread(str(folder / row[k]), flag) for k, flag in
                  (("camera", 1), ("mask", 0), ("generated", 1), ("target", 1))]
        if any(x is None or x.shape[:2] != images[0].shape[:2] for x in images):
            raise ValueError("Missing or mismatched paired image")
        yield row["ms"], *images


def benchmark(frames, delay, interval, proxy=False, motion=None, segment=None):
    mirror = Mirror(motion=motion)
    queue = deque()
    modes = Counter()
    samples = []
    times, coverage, flicker = [], [], []
    warp_times = []
    mask_times, mask_area, mask_iou, combined = [], [], [], []
    missing_masks = 0
    previous = None
    next_send = 0
    last = -1
    latest = None
    for now, camera, mask, generated, target in frames:
        if (not np.isfinite(now) or now <= last or mask.dtype != np.uint8
                or cv2.countNonZero(cv2.inRange(mask, 1, 254))):
            raise ValueError("Require increasing timestamps and binary 0/255 masks")
        last = now
        truth = mask
        if segment is not None:
            mask_start = perf_counter()
            mask = segment(camera)
            mask_times.append((perf_counter() - mask_start) * 1000)
            pixels = cv2.countNonZero(mask)
            mask_area.append(pixels / mask.size)
            if not proxy:
                union = cv2.countNonZero(cv2.bitwise_or(mask, truth))
                if union:
                    mask_iou.append(cv2.countNonZero(cv2.bitwise_and(mask, truth)) / union)
            if not pixels:
                # A disappearing subject must invalidate even in-flight history.
                queue.clear()
                mirror.reset(0)
                next_send = now
                missing_masks += 1
        if now >= next_send and (segment is None or pixels):
            queue.append(Keyframe(0, now, camera, generated, mask))
            next_send = now + interval - 1e-6
        start = perf_counter()
        while queue and queue[0].source_ms + delay <= now:
            latest = queue.popleft()
            mirror.receive(latest, now)
        if latest is None:
            continue
        output, used, mode = mirror.render(camera, mask, now)
        elapsed = (perf_counter() - start) * 1000
        if segment is not None:
            combined.append(elapsed + mask_times[-1])
        modes[mode] += 1
        if mode in ("warp", "unreliable"):
            warp_times.append(elapsed)
        if not np.any(mask if proxy else truth):
            previous = None
            continue
        def error(a, b, region):
            return np.mean(cv2.mean(cv2.absdiff(a, b), region)[:3])

        # Proxy: score both on identical accepted pixels, never count camera
        # fallback as a perfect prediction. Paired: count all missing pixels.
        region = used.astype(np.uint8) if proxy else truth
        if np.any(region):
            samples.append((error(latest.result, target, region), error(output, target, region)))
        if not proxy and previous is not None and np.array_equal(target, previous[0]):
            flicker.append((error(latest.result, previous[1], truth), error(output, previous[2], truth)))
        previous = target, latest.result, output
        times.append(elapsed)
        coverage.append(used.sum() / np.count_nonzero(mask) if proxy else
                        np.count_nonzero(used & (truth > 0)) / np.count_nonzero(truth))
    if not samples:
        raise ValueError("No scored frames; check inputs and delay")
    extra = {}
    if segment is not None:
        extra = dict(mask_frames=len(mask_times), missing_masks=missing_masks,
                     mean_mask_fraction=round(float(np.mean(mask_area)), 4),
                     mask_iou=round(float(np.mean(mask_iou)), 4) if mask_iou else None,
                     mask_ms_p50_p95=np.percentile(mask_times, [50, 95]).round(2).tolist(),
                     mask_render_ms_p50_p95=np.percentile(combined, [50, 95]).round(2).tolist())
    return dict(**extra, modes=dict(modes), scored=len(samples), coverage=round(float(np.mean(coverage)), 3),
                wall_ms_p50_p95=np.percentile(times, [50, 95]).round(2).tolist(),
                warp_attempt_ms_p50_p95=np.percentile(warp_times, [50, 95]).round(2).tolist() if warp_times else None,
                mae_hold_v4=np.mean(samples, axis=0).round(3).tolist(),
                still_delta_hold_v4=np.mean(flicker, axis=0).round(3).tolist() if flicker else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--delay", type=int, default=400)
    parser.add_argument("--interval", type=int, default=150)
    args = parser.parse_args()
    if args.delay < 0 or args.interval <= 0:
        parser.error("Delay must be non-negative and interval positive")
    proxy = bool(args.input and args.input.is_file())
    source = synthetic() if not args.input else recording(args.input) if proxy else paired(args.input)
    print(json.dumps({"experiment": "camera_proxy" if proxy else "paired" if args.input else "synthetic",
                      "delay_ms": args.delay, "interval_ms": args.interval,
                      **benchmark(source, args.delay, args.interval, proxy)}, indent=2))
