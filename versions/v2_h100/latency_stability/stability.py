"""Optional CPU flow-guided torso history filter; disabled in latency profiles.

Only a confident torso interior can receive up to 15% reprojected history.
Pose failures, scene cuts, fast motion and disocclusion use the current result.
This is an experiment, not a guarantee of exact garment text preservation.
"""
import time
import cv2
import numpy as np

class GarmentStabilizer:
    def __init__(self, strength, pose_model):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.strength = min(.15, max(0., float(strength)))
        self.detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_model),
            running_mode=vision.RunningMode.VIDEO, num_poses=1))
        self.clock = 0
        self.reset()

    def reset(self):
        self.previous_input = None
        self.previous_result = None
        self.applied = False
        self.reason = "reset"

    def close(self):
        self.detector.close()

    def mask(self, rgb):
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (256, max(1, round(h * 256 / w))))
        self.clock = max(self.clock + 1, int(time.monotonic() * 1000))
        result = self.detector.detect_for_video(self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)), self.clock)
        if not result.pose_landmarks:
            return None
        lm = result.pose_landmarks[0]
        if any((lm[i].visibility or 0) < .55 for i in (11, 12, 23, 24)):
            return None
        xy = lambda i: np.array([lm[i].x * w, lm[i].y * h], np.float32)
        shoulder_width = float(np.linalg.norm(xy(11) - xy(12)))
        if shoulder_width < w * .12:
            return None
        polygon = np.array([xy(i) for i in (11, 12, 24, 23)])
        centre = polygon.mean(axis=0)
        polygon = centre + (polygon - centre) * .78
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
        for elbow, wrist in ((13, 15), (14, 16)):
            if (lm[elbow].visibility or 0) > .35 and (lm[wrist].visibility or 0) > .35:
                cv2.line(mask, tuple(xy(elbow).astype(int)), tuple(xy(wrist).astype(int)),
                         0, max(8, int(shoulder_width * .32)))
                cv2.circle(mask, tuple(xy(wrist).astype(int)), max(8, int(shoulder_width * .18)), 0, -1)
        # Extra conservative exclusion of skin-coloured input regions/occluding hands.
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        skin = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
        skin = cv2.dilate(skin, np.ones((9, 9), np.uint8))
        mask[skin > 0] = 0
        return cv2.GaussianBlur(mask.astype(np.float32) / 255, (9, 9), 0)

    def apply(self, rgb, generated):
        self.applied = False
        previous_input, previous_result = self.previous_input, self.previous_result
        output = generated
        self.reason = "no_history"
        try:
            if previous_input is not None and previous_input.shape == rgb.shape:
                mask = self.mask(rgb)
                if mask is None or float(mask.mean()) < .005:
                    self.reason = "no_confident_torso"
                else:
                    h, w = rgb.shape[:2]
                    size = (192, max(1, round(h * 192 / w)))
                    a = cv2.cvtColor(cv2.resize(previous_input, size), cv2.COLOR_RGB2GRAY)
                    b = cv2.cvtColor(cv2.resize(rgb, size), cv2.COLOR_RGB2GRAY)
                    backward = cv2.calcOpticalFlowFarneback(b, a, None, .5, 3, 15, 3, 5, 1.2, 0)
                    forward = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
                    yy, xx = np.mgrid[:b.shape[0], :b.shape[1]].astype(np.float32)
                    mx, my = xx + backward[..., 0], yy + backward[..., 1]
                    sampled_forward = cv2.remap(forward, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    residual = np.linalg.norm(backward + sampled_forward, axis=2)
                    warped_input = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    photo_error = np.abs(warped_input.astype(np.float32) - b.astype(np.float32))
                    valid = ((residual < 1.) & (photo_error < 12) & (mx >= 1) & (my >= 1)
                             & (mx < size[0] - 1) & (my < size[1] - 1)).astype(np.float32)
                    magnitude = np.linalg.norm(backward, axis=2)
                    if float(np.percentile(magnitude, 90)) > 10 or float(np.mean(photo_error)) > 35:
                        self.reason = "fast_motion_or_cut"
                    else:
                        flow = cv2.resize(backward, (w, h))
                        flow[..., 0] *= w / size[0]
                        flow[..., 1] *= h / size[1]
                        yy, xx = np.mgrid[:h, :w].astype(np.float32)
                        history = cv2.remap(previous_result, xx + flow[..., 0], yy + flow[..., 1],
                                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                        confidence = cv2.resize(valid, (w, h), interpolation=cv2.INTER_NEAREST)
                        confidence = cv2.erode(confidence, np.ones((7, 7), np.uint8))
                        alpha = (mask * confidence * self.strength)[..., None]
                        output = np.clip(generated * (1 - alpha) + history * alpha, 0, 255).astype(np.uint8)
                        self.applied = bool(np.any(alpha > .01))
                        self.reason = "applied" if self.applied else "no_reliable_flow"
        except Exception:
            # Stabilisation failure must not freeze the stream or propagate history.
            output = generated
            self.reason = "filter_error_current_frame_used"
        self.previous_input = rgb.copy()
        self.previous_result = generated.copy()  # no recursive history accumulation
        return output
