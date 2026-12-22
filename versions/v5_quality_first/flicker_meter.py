"""Flicker meter: turns "it flickers" into numbers, from recorded videos. CPU only, no GPU, no network.

Flicker is brightness that jumps up and down from frame to frame. Real motion moves
smoothly (the pixel change keeps its sign); flicker reverses sign. So the meter counts
how many pixels reverse direction by a visible amount, and how big the frame-to-frame
"bounce" is. Run it on a recording of the try-on output, and optionally on the camera
recording of the same session to separate flicker the model adds from camera noise.

    python flicker_meter.py output.webm [--camera camera.webm] [--roi 0.2,0.1,0.8,0.9]
                            [--json out.json] [--max-seconds 30]
Lower is better. "excess" is output minus camera (only with --camera).
"""
import argparse
import json
import sys

import cv2
import numpy as np

WIDTH = 160          # analysis width; small enough to ignore sensor noise, big enough to see garment shimmer
LEVEL = 6.0          # gray levels a change must exceed to count as visible
MOTION_SKIP = 12.0   # frames whose mean change is this large are cuts or fast motion: not flicker


def read_frames(path, width=WIDTH, roi=None, max_seconds=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("cannot open " + path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames, limit = [], (int(max_seconds * fps) if max_seconds and fps else None)
    while limit is None or len(frames) < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        if roi:
            h, w = bgr.shape[:2]
            x0, y0, x1, y1 = roi
            bgr = bgr[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
        scale = width / bgr.shape[1]
        small = cv2.resize(bgr, (width, max(1, round(bgr.shape[0]*scale))), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    return frames, fps


def measure(frames, level=LEVEL, motion_skip=MOTION_SKIP):
    """Return flicker numbers for a list of equally sized gray frames."""
    if len(frames) < 4:
        raise ValueError("need at least 4 frames")
    stack = np.stack(frames)
    d = np.diff(stack, axis=0)                       # change between neighbouring frames
    calm = np.abs(d).mean(axis=(1, 2)) < motion_skip  # drop cuts / big motion
    flips, bounce = [], []
    for t in range(1, len(d)):
        if not (calm[t] and calm[t-1]):
            continue
        a, b = d[t-1], d[t]
        reversed_ = (a*b < 0) & (np.abs(a) >= level) & (np.abs(b) >= level)
        flips.append(float(reversed_.mean()))
        bounce.append(float(np.abs(b - a).mean() / 2))   # |second difference| / 2
    if not flips:
        raise ValueError("every frame looks like a cut or fast motion; nothing to measure")
    luma = stack.mean(axis=(1, 2))
    return {
        "frames": len(frames),
        "frames_used": len(flips),
        "flip_rate_pct": round(100*float(np.mean(flips)), 3),       # share of pixels reversing by a visible amount
        "flip_rate_p95_pct": round(100*float(np.percentile(flips, 95)), 3),
        "bounce": round(float(np.median(bounce)), 3),                 # typical frame-to-frame bounce, gray levels
        "luma_jitter": round(float(np.std(np.diff(luma, 2))), 3),     # whole-picture brightness wobble
    }


def compare(output, camera=None):
    out = dict(output=output)
    if camera:
        out["camera"] = camera
        out["excess"] = {k: round(output[k]-camera[k], 3) for k in ("flip_rate_pct", "bounce", "luma_jitter")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output")
    ap.add_argument("--camera")
    ap.add_argument("--roi", help="x0,y0,x1,y1 as fractions, e.g. 0.2,0.1,0.8,0.9 (the torso)")
    ap.add_argument("--json")
    ap.add_argument("--max-seconds", type=float)
    args = ap.parse_args(argv)
    roi = tuple(float(v) for v in args.roi.split(",")) if args.roi else None
    result = compare(*[measure(read_frames(p, roi=roi, max_seconds=args.max_seconds)[0])
                       for p in ([args.output] + ([args.camera] if args.camera else []))])
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        open(args.json, "w", encoding="utf-8").write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
