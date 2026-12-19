"""Conservative pre-interpolation filter. Camera pixels are never rendered."""
from importlib import import_module
import math

import cv2
import numpy as np


KERNEL = np.ones((5, 5), np.uint8)
REASONS = ("off", "new_history", "motion_or_cut", "no_safe_interior",
           "unchanged", "filtered", "pose_unavailable", "no_pose", "filter_error",
           "disabled_or_invalid", "out_of_order")


class QualityFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.applied = False
        self.reason = "reset"

    def apply(self, camera, generated, mask, meta, strength):
        old = self.previous
        self.reset()
        ts = meta["source_ts"]
        key = meta["epoch"], meta["conditioning_revision"]
        if (not 0 < strength <= .15 or not math.isfinite(ts) or ts <= 0
                or camera.shape != generated.shape or generated.ndim != 3
                or generated.shape[2] != 3 or camera.dtype != np.uint8 or generated.dtype != np.uint8
                or not isinstance(mask, np.ndarray) or mask.shape != camera.shape[:2]
                or mask.dtype != np.uint8 or cv2.countNonZero(cv2.inRange(mask, 1, 254))):
            self.reason = "disabled_or_invalid"
            return generated
        area = cv2.countNonZero(mask)
        if area < .005 * mask.size:
            self.reason = "disabled_or_invalid"
            return generated
        if old is not None and old[0] == key and ts <= old[1]:
            self.reason = "out_of_order"
            return generated
        # Retain only the previous eligible region. A four-pixel margin covers
        # both 5x5 operations, including when the next mask moves or grows.
        x, y, w, h = cv2.boundingRect(mask)
        box = np.s_[max(0, y-4):y+h+4, max(0, x-4):x+w+4]
        self.previous = (key, ts, camera.shape, box, camera[box].copy(),
                         generated[box].copy(), mask[box].copy())
        if old is None or old[0] != key or ts - old[1] > 250 or old[2] != camera.shape:
            self.reason = "new_history"
            return generated

        _, _, _, box, last_camera, last_image, last_mask = old
        current = generated[box]
        still = cv2.inRange(cv2.absdiff(camera[box], last_camera), (0,)*3, (12,)*3)
        similar = cv2.inRange(cv2.absdiff(current, last_image), (0,)*3, (16,)*3)
        valid = mask[box] & last_mask & still & similar
        # Score against the entire new mask, not just its overlap with history.
        if cv2.countNonZero(valid) < .85 * area:
            self.reason = "motion_or_cut"
            return generated

        # Leave high-contrast details, occlusion boundaries and mask edges intact.
        contrast = cv2.morphologyEx(current, cv2.MORPH_GRADIENT, KERNEL)
        flat = cv2.inRange(contrast, (0,)*3, (32,)*3)
        safe = cv2.erode(valid & flat, KERNEL)
        if not cv2.countNonZero(safe):
            self.reason = "no_safe_interior"
            return generated
        mixed = cv2.addWeighted(current, 1-strength, last_image, strength, 0)
        output = generated.copy()
        cv2.copyTo(mixed, safe, output[box])
        self.applied = bool(cv2.norm(output[box], current, cv2.NORM_INF))
        self.reason = "filtered" if self.applied else "unchanged"
        return output


class GarmentStabilizer(QualityFilter):
    """Adapter for the staged V2 worker. Only reuse its pose-based ROI detector."""
    def __init__(self, strength, pose_model):
        super().__init__()
        self.strength = strength
        self.roi = None
        try:
            self.roi = import_module("stability").GarmentStabilizer(0, pose_model)
        except Exception:
            self.reason = "pose_unavailable"

    def apply(self, camera, generated, meta):
        try:
            region = self.roi.mask(camera) if self.roi is not None else None
            if region is None:
                self.reset()
                self.reason = "pose_unavailable" if self.roi is None else "no_pose"
                return generated
            mask = cv2.inRange(region, .99, 1.)
            return super().apply(camera, generated, mask, meta, self.strength)
        except Exception:
            self.reset()
            self.reason = "filter_error"
            return generated

    def close(self):
        if self.roi is not None:
            self.roi.close()
