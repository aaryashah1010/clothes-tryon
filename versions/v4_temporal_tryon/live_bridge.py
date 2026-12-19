"""V4 transport adapter. The original server still performs pose and send fences."""
from importlib import import_module
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from async_mirror import AsyncMirror
from clothing import load_segmenter
from tile_motion import TileMotion


class LiveProcessor:
    def __init__(self, engine, segment, motion=None):
        self.engine = engine
        self.pipeline = AsyncMirror(segment, engine, mask_ttl_ms=250, motion=motion)
        self.lock = Lock()
        self.sequence = 0
        self.output = None
        self.tracker = "opencv" if motion is None else "cuda_tiles"
        self._reset()

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def _reset(self):
        self.output = None
        self.last_original = -1
        self.last_ts = 0
        self.tracked = self.fallbacks = self.rejected = 0
        self.pipeline.last_ms = -np.inf
        self.pipeline.session = self.pipeline.reference = None
        self.pipeline.mask_ms = None
        self.pipeline.mask_errors = self.pipeline.mask_updates = 0
        self.pipeline._flush()

    def begin_session(self):
        with self.lock:
            self._reset()
            return self.engine.begin_session()

    def set_conditioning(self, image, prompt):
        with self.lock:
            revision = self.engine.set_conditioning(image, prompt)
            self._reset()
            return revision

    def set_scheduler_mode(self, mode):
        if mode != "immediate_original":
            raise ValueError("V4 requires original FLUX keyframes")
        return self.engine.set_scheduler_mode(mode)

    def set_temporal_strength(self, value):
        if float(value) != 0:
            raise ValueError("V4 tracking cannot be stacked with V2 history")
        return self.engine.set_temporal_strength(0)

    def _publish(self, image, meta, mode, now, elapsed=0, mask_ts=None):
        self.sequence += 1
        garment = meta["source_ts"]
        oldest = min(garment, meta.get("key_mask_ts", garment), mask_ts or garment)
        header = dict(meta, output_seq=self.sequence, source_ts=now, source_oldest_ts=oldest,
                      v4_mode=mode, garment_ts=garment, mask_ts=mask_ts,
                      v4_step_ms=round(elapsed, 3), mask_ms=self.pipeline.mask_ms,
                      v4_published_at=perf_counter())
        self.output = image, header

    def offer_frame(self, camera, ts, epoch):
        # Called on the existing latest-only feeder, never on the socket loop.
        with self.lock:
            revision = self.engine.state.requested_revision.value
            if epoch != self.engine.session_epoch or not revision or ts <= self.last_ts:
                return False
            self.last_ts = ts
            start = perf_counter()
            out, used, mode = self.pipeline.step(camera, ts, epoch, revision)
            anchor = self.pipeline.mirror.anchor
            if anchor is not None and used.any():
                self._publish(out, anchor.metadata, mode, ts, (perf_counter()-start)*1000,
                              self.pipeline.reference[0])
                self.last_original = max(self.last_original, anchor.metadata["generated_seq"])
                self.tracked += 1
            else:
                self.rejected += 1
                self.output = None
            return True

    def read_result(self):
        with self.lock:
            if self.output is not None:
                return self.output
            # Do not alternate between dressed and undressed camera frames on mask loss.
            raw = self.engine.read_result()
            if raw is None:
                return None
            image, meta = raw
            if (meta["epoch"] != self.engine.session_epoch
                    or meta["conditioning_revision"] != self.engine.state.requested_revision.value
                    or meta["generated_seq"] <= self.last_original
                    or meta["interpolation_index"] + 1 != meta["interpolation_count"]
                    or meta["stability_applied"]
                    or not 0 <= self.last_ts - meta["source_ts"] <= self.pipeline.mirror.max_age_ms):
                return None
            self.last_original = meta["generated_seq"]
            self._publish(image, meta, "flux", meta["source_ts"])
            self.fallbacks += 1
            return self.output

    def counters(self):
        return {**self.engine.counters(), "v4_tracker": self.tracker,
                "v4_submitted": self.pipeline.submitted, "v4_keyframes": self.pipeline.results,
                "v4_tracked": self.tracked, "v4_rejected": self.rejected,
                "v4_flux_fallbacks": self.fallbacks, "v4_mask_updates": self.pipeline.mask_updates,
                "v4_mask_errors": self.pipeline.mask_errors, "v4_mask_ms": self.pipeline.mask_ms}

    def stop(self):
        try:
            self.pipeline.close()
        finally:
            self.engine.stop()


def StreamProcessor(config_path):
    """Called by the isolated server after FluxRT and its CUDA libraries are loaded."""
    engine = import_module("engine")
    torch = import_module("torch")
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("V4 requires one visible H100")
    tracking = os.getenv("V4_TRACKER", "opencv")
    if tracking not in ("opencv", "cuda_tiles"):
        raise ValueError("Unknown V4 tracker")
    segment = load_segmenter("cuda", Path(__file__).with_name("selfie.onnx"))
    segment(np.zeros((432, 768, 3), np.uint8))
    motion = TileMotion(import_module("cupy")) if tracking == "cuda_tiles" else None
    cv2.setNumThreads(1)
    processor = engine.StreamProcessor(config_path)
    processor.set_scheduler_mode("immediate_original")
    processor.set_temporal_strength(0)
    return LiveProcessor(processor, segment, motion)
