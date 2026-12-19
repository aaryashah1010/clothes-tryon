import unittest

import numpy as np

from clothing import clothing_mask
from replay import benchmark, synthetic
from temporal import Keyframe, Mirror


class ClothingTests(unittest.TestCase):
    def test_occlusion_low_confidence_and_detached_island(self):
        logits = np.zeros((64, 64, 6), np.float32)
        logits[12:52, 12:52, 4] = 10
        logits[20:30, 20:30, 2] = 20
        logits[35:40, 35:40, 4] = 1
        logits[1:9, 1:9, 4] = 10
        mask = clothing_mask(logits, (128, 128))
        self.assertEqual(mask[64, 64], 255)
        self.assertFalse(mask[40:60, 40:60].any())
        self.assertFalse(mask[70:80, 70:80].any())
        self.assertFalse(mask[:20].any())

    def test_uncertain_or_invalid_returns_empty(self):
        logits = np.zeros((64, 64, 6), np.float32)
        self.assertFalse(clothing_mask(logits, (80, 100)).any())
        logits[..., 4] = np.nan
        self.assertFalse(clothing_mask(logits, (80, 100)).any())

    def test_jitter_does_not_replace_anchor_or_paint_over_hands(self):
        _, camera, mask, result, _ = next(synthetic())
        mirror = Mirror()
        mirror.receive(Keyframe(0, 0, camera, result, mask), 400)
        mirror.render(camera, mask, 400)
        changed = mask.copy()
        changed[200:220, 340:360] = 0
        mirror.receive(Keyframe(0, 150, camera, result + 8, changed), 550)
        out, _, _ = mirror.render(camera, changed, 550)
        np.testing.assert_array_equal(out[changed == 0], camera[changed == 0])
        np.testing.assert_array_equal(out[changed > 0], result[changed > 0])

    def test_dropout_flushes_delayed_results_and_scores_against_truth(self):
        _, camera, truth, result, target = next(synthetic())
        half = truth.copy()
        half[:, :384] = 0
        masks = iter([half, half, half, np.zeros_like(half), half, half, half])
        frames = ((ms, camera, truth, result, target) for ms in range(0, 700, 100))
        report = benchmark(frames, 200, 100, segment=lambda _: next(masks))
        self.assertEqual(report["missing_masks"], 1)
        self.assertEqual(report["modes"], {"hold": 2, "missing": 3})
        self.assertEqual(report["mask_iou"], round(3/7, 4))
        self.assertEqual(report["coverage"], .2)
