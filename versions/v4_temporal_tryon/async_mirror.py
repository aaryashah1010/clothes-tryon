"""Single-consumer V4 display loop. Capture timestamps are monotonic milliseconds."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np

from temporal import Keyframe, Mirror


def track_mask(source, mask, current):
    """Always project from a real segmentation, never a recursively warped mask."""
    h, w = mask.shape
    size = (min(w, 192), max(1, round(h * min(w, 192) / w)))
    a, b = [cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY) for frame in (source, current)]
    flow = cv2.calcOpticalFlowFarneback(b, a, None, .5, 3, 15, 3, 5, 1.2, 0)
    x, y, width, height = cv2.boundingRect(mask)
    x0, y0 = max(x-64, 0), max(y-64, 0)
    box = np.s_[y0:y+height+64, x0:x+width+64]
    grid = cv2.resize(flow, (w, h))[box]
    grid[..., 0] *= w / size[0]
    grid[..., 1] *= h / size[1]
    grid[..., 0] += np.arange(x0, x0+grid.shape[1], dtype=np.float32)
    grid[..., 1] += np.arange(y0, y0+grid.shape[0], dtype=np.float32)[:, None]
    coords, weights = cv2.convertMaps(grid, None, cv2.CV_16SC2)
    aligned = cv2.remap(source, coords, weights, cv2.INTER_LINEAR)
    warped = cv2.remap(mask, coords, weights, cv2.INTER_LINEAR)
    # Suppress changed pixels (including newly occluding hands) plus a margin.
    diff = cv2.absdiff(current[box], aligned)
    match = cv2.inRange(diff, (0, 0, 0), (30, 30, 30))
    interior = cv2.bitwise_and(match, cv2.compare(warped, 255, cv2.CMP_EQ))
    visible = np.zeros_like(mask)
    visible[box] = cv2.erode(interior, np.ones((3, 3), np.uint8))
    return visible if cv2.countNonZero(visible) >= .55 * cv2.countNonZero(mask) else None


class AsyncMirror:
    """Owns the mask worker, not the caller's already-running StreamProcessor."""
    def __init__(self, segment, processor, mask_ttl_ms=1100, motion=None):
        self.segment = segment
        self.processor = processor
        self.ttl = mask_ttl_ms
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v4-mask")
        self.pending = None
        self.reference = None
        self.sources = OrderedDict()
        self.mirror = Mirror(motion=motion)
        self.mask_ms = None
        self.session = None
        self.last_ms = -np.inf
        self.closed = False
        self.mask_updates = 0
        self.mask_errors = 0
        self.results = 0
        self.submitted = 0

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending = self.reference = None
        self._flush()

    def _flush(self):
        self.sources.clear()
        self.mirror.reset(self.session[1] if self.session else 0)

    def _poll_mask(self, camera, now):
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            try:
                session, ts, source, mask, elapsed = future.result()
            except Exception:
                self.mask_errors += 1
                self.reference = None
                self._flush()
            else:
                if session == self.session:
                    self.mask_ms = elapsed
                    if (source.shape == camera.shape and isinstance(mask, np.ndarray)
                            and mask.shape == camera.shape[:2] and mask.dtype == np.uint8
                            and cv2.countNonZero(mask) and not cv2.countNonZero(cv2.inRange(mask, 1, 254))):
                        self.reference = ts, source, mask
                        self.mask_updates += 1
                    else:
                        self.reference = None
                        self._flush()
        # Submit only when idle: no FIFO of stale camera pictures.
        if self.pending is None:
            self.pending = self.pool.submit(self._segment, self.session, now, camera.copy())
        if self.reference is None:
            return None
        ts, source, mask = self.reference
        if now - ts > self.ttl or camera.shape != source.shape:
            self.reference = None
            return None
        visible = track_mask(source, mask, camera)
        if visible is None:
            self.reference = None
        return visible

    def _segment(self, session, ts, source):
        start = perf_counter()
        mask = self.segment(source)
        return session, ts, source, mask, (perf_counter() - start) * 1000

    def _receive(self, now):
        result = self.processor.read_result()
        if result is None:
            return
        image, meta = result
        if ((meta["epoch"], meta["conditioning_revision"]) != self.session
                or meta["interpolation_count"] < 1
                or meta["interpolation_index"] != meta["interpolation_count"] - 1
                or meta["stability_applied"]):
            return
        ts = meta["source_ts"]
        pair = self.sources.pop(ts, None)
        if pair is not None:
            source, mask, mask_ts = pair
            if mask is None:
                # During startup a mask can arrive after the camera was sent.
                # Align the observed mask to the exact input, never to the output.
                ref_ts, ref, original = self.reference
                if source.shape != ref.shape or abs(ref_ts - ts) > self.ttl:
                    return
                mask = track_mask(ref, original, source)
                mask_ts = ref_ts
                if mask is None:
                    return
            key = Keyframe(self.session[1], ts, source, image, mask, {**meta, "key_mask_ts": mask_ts})
            if self.mirror.receive(key, now):
                self.results += 1

    def step(self, camera, now, epoch, revision):
        if self.closed or not np.isfinite(now) or now <= self.last_ms:
            raise ValueError("Require an open mirror and increasing finite capture times")
        self.last_ms = now
        if self.session != (epoch, revision):
            self.session = epoch, revision
            self.reference = None
            self._flush()
        if not revision:
            return camera, np.zeros(camera.shape[:2], bool), "no_mask"
        visible = self._poll_mask(camera, now)
        while self.sources and now - next(iter(self.sources)) > self.mirror.max_age_ms:
            self.sources.popitem(last=False)
        if visible is not None:
            self._receive(now)
        else:
            self.mirror.reset(revision)
        if self.processor.offer_frame(camera, now, epoch):
            self.submitted += 1
            self.sources[now] = camera.copy(), visible, self.reference[0] if self.reference else None
            if len(self.sources) > 32:
                self.sources.popitem(last=False)
        if visible is None:
            return camera, np.zeros(camera.shape[:2], bool), "no_mask"
        output, used, mode = self.mirror.render(camera, visible, now)
        if mode in ("cut", "unreliable"):
            self._flush()
        return output, used, mode
