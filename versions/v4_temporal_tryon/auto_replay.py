"""Run the optional CPU segmenter locally. No image exports or uploads."""
import argparse
from itertools import islice
import json
from pathlib import Path

from clothing import BACKENDS, load_segmenter
from replay import benchmark, paired, recording


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--backend", choices=BACKENDS, default="tflite")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-ms", type=int, default=0)
    args = parser.parse_args()
    if args.start_ms < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Use a nonnegative start and positive frame limit")
    proxy = args.input.is_file()
    frames = recording(args.input) if proxy else paired(args.input)
    selected = islice((frame for frame in frames if frame[0] >= args.start_ms), args.limit)
    segment = load_segmenter(args.backend, args.model)
    print(json.dumps({"experiment": "camera_proxy" if proxy else "paired",
                      "mask": "selfie_multiclass_v1", "backend": args.backend, "delay_ms": 400, "interval_ms": 150,
                      **benchmark(selected, 400, 150, proxy=proxy, segment=segment)}, indent=2))
