"""CPU experiment. All images are uint8 BGR, masks are visible garment pixels."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Keyframe:
    revision: int
    source_ms: float
    camera: np.ndarray
    result: np.ndarray
    mask: np.ndarray
    metadata: dict | None = None


class Mirror:
    def __init__(self, max_age_ms=650, still_age_ms=1200, motion=None):
        self.motion = motion
        self.max_age_ms = max_age_ms
        self.still_age_ms = still_age_ms
        self.reset(0)

    def reset(self, revision):
        self.revision = revision
        self.anchor = None
        self.newest = None
        self._reference = None
        self.latest = -np.inf
        self.refresh = True

    def receive(self, key, now):
        if (key.revision != self.revision or key.source_ms <= self.latest
                or not 0 <= now - key.source_ms <= self.max_age_ms):
            return False
        if key.camera.shape != key.result.shape or key.mask.shape != key.camera.shape[:2]:
            raise ValueError("Mismatched keyframe dimensions")
        self.latest = key.source_ms
        self.newest = key
        # Hold one original, never resample the previous display recursively.
        old = self.anchor
        if (not self.refresh and old is not None and old.camera.shape == key.camera.shape
                and now - old.source_ms < self.still_age_ms - 100
                # Small segmentation jitter must not force a garment refresh.
                # render() still requires both source and current visibility.
                and cv2.countNonZero(cv2.bitwise_xor(old.mask, key.mask))
                <= .02 * cv2.countNonZero(key.mask)
                and max(cv2.mean(cv2.absdiff(old.camera, key.camera), key.mask)[:3]) < 3):
            return False
        self.anchor = key
        return True

    def render(self, camera, visible, now):
        key = self.anchor
        self.refresh = True
        if (key is not None and key.camera.shape == camera.shape
                and now - key.source_ms > self.max_age_ms
                and (now - key.source_ms > self.still_age_ms or
                     max(cv2.mean(cv2.absdiff(camera, key.camera), visible)[:3]) >= 3)):
            key = self.anchor = self.newest
            if now - key.source_ms > self.max_age_ms:
                self.anchor = key = None
        if (key is None or key.camera.shape != camera.shape
                or not 0 <= now - key.source_ms <= self.still_age_ms
                or not np.any(visible)):
            self.anchor = None
            return camera, np.zeros(camera.shape[:2], bool), "missing"

        # Bound full-resolution remaps to the garment plus motion context.
        x, y, width, height = cv2.boundingRect(visible)
        roi = np.s_[max(0, y-48):y+height+48, max(0, x-48):x+width+48]
        current, source, visible_roi = camera[roi], key.camera[roi], visible[roi]
        h, w = visible_roi.shape
        size = (min(160, w), max(1, round(h * min(160, w) / w)))
        def gray(image):
            return cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)

        cache_id = (key.source_ms, roi)
        if self._reference is None or self._reference[0] != cache_id:
            self._reference = cache_id, gray(source)
        a, b = self._reference[1], gray(current)
        if cv2.mean(cv2.absdiff(a, b))[0] > 45:
            self.anchor = None
            return camera, np.zeros_like(visible, bool), "cut"

        # Keep the margin for motion estimation and source reads, not output.
        box = np.s_[y:y+height, x:x+width]
        dx, dy = x - roi[1].start, y - roi[0].start
        region = visible[box] > 0
        diff = cv2.absdiff(camera[box], key.camera[box])
        if max(cv2.mean(diff, visible[box])[:3]) < 3:
            mode = "hold"
            sampled, mask = key.result[box], key.mask[box]
        else:
            mode = "warp"
            # Backward map: each current pixel looks up its original source.
            if self.motion is None:
                flow = cv2.calcOpticalFlowFarneback(b, a, None, .5, 3, 15, 3, 5, 1.2, 0)
                grid = cv2.resize(flow, (w, h))
                grid[..., 0] *= w / size[0]
                grid[..., 1] *= h / size[1]
            else:
                grid = self.motion(source, current)
            grid = grid[dy:dy+height, dx:dx+width]
            grid[..., 0] += np.arange(dx, dx+width, dtype=np.float32)
            grid[..., 1] += np.arange(dy, dy+height, dtype=np.float32)[:, None]
            # Convert the same coordinates once for all three bilinear reads.
            coords, weights = cv2.convertMaps(grid, None, cv2.CV_16SC2)
            sampled, aligned, mask = [
                cv2.remap(x, coords, weights, cv2.INTER_LINEAR)
                for x in (key.result[roi], source, key.mask[roi])]
            diff = cv2.absdiff(camera[box], aligned)

        # Never cover a current occluder or sample across an old mask edge.
        match = cv2.inRange(diff, (0, 0, 0), (30, 30, 30))
        valid = region & (mask == 255) & (match > 0)
        coverage = np.count_nonzero(valid) / np.count_nonzero(region)
        if coverage < .65:
            self.anchor = None
            return camera, np.zeros_like(visible, bool), "unreliable"
        limit = self.still_age_ms if mode == "hold" else self.max_age_ms
        self.refresh = coverage < .93 or now - key.source_ms >= limit - 150
        out = camera.copy()
        cv2.copyTo(sampled, valid.astype(np.uint8), out[box])
        used = np.zeros_like(visible, bool)
        used[box] = valid
        return out, used, mode
