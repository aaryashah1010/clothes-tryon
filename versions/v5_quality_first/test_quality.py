import unittest
from unittest.mock import patch

import numpy as np

from quality import GarmentStabilizer, QualityFilter


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.filter = QualityFilter()
        self.camera = np.full((80, 100, 3), (220, 120, 40), np.uint8)
        self.mask = np.zeros((80, 100), np.uint8)
        self.mask[10:70, 10:90] = 255
        self.image = np.full_like(self.camera, 40)
        self.run_frame(100)

    def run_frame(self, ts, strength=.15, epoch=1, revision=1):
        return self.filter.apply(self.camera, self.image, self.mask, dict(
            source_ts=ts, epoch=epoch, conditioning_revision=revision), strength)

    def test_nonrecursive_and_bounded(self):
        self.image[:] = 56
        out = self.run_frame(200)
        self.assertEqual(out[30, 30, 0], 54)
        np.testing.assert_array_equal(out[self.mask == 0], self.image[self.mask == 0])
        self.image[:] = 44
        self.assertEqual(self.run_frame(300)[30, 30, 0], 46)

    def test_original_shirt_never_fills_holes(self):
        self.image[:] = 50
        self.mask[30:40, 30:40] = 0
        self.camera[42:49, 30:40] = 255
        self.image[50:52, 50:60] = 240
        out = self.run_frame(200)
        self.assertTrue(self.filter.applied)
        for region in (np.s_[30:40, 30:40], np.s_[42:49, 30:40], np.s_[49:53, 50:60]):
            np.testing.assert_array_equal(out[region], self.image[region])

    def test_fences(self):
        self.image[:] = 50
        for ts, epoch, revision in [(200, 1, 2), (300, 2, 2), (600, 2, 2), (590, 2, 2)]:
            self.assertIs(self.run_frame(ts, epoch=epoch, revision=revision), self.image)
            self.image[:] += 5

    def test_disable_and_invalid_masks_clear_history(self):
        self.image[:] = 50
        self.assertIs(self.run_frame(200, 0), self.image)
        self.assertIs(self.run_frame(300), self.image)
        for mask in [None, self.mask[:10], self.mask // 2, np.full(self.mask.shape, np.nan)]:
            self.mask = mask
            self.assertIs(self.run_frame(400), self.image)
            self.assertIsNone(self.filter.previous)

    def test_cut(self):
        self.camera[:] = 0
        self.image[:] = 50
        self.assertIs(self.run_frame(200), self.image)
        self.assertEqual(self.filter.reason, "motion_or_cut")

    def test_expansion_scores_entire_new_region(self):
        self.image[:] = 50
        self.mask[:] = 255
        self.assertIs(self.run_frame(200), self.image)
        self.assertEqual(self.filter.reason, "motion_or_cut")

    def test_moving_region_at_image_boundary(self):
        self.mask[:] = 0
        self.mask[:60, :75] = 255
        self.run_frame(200, revision=2)
        self.image[:] = 50
        self.mask[:60, 75:80] = 255
        out = self.run_frame(300, revision=2)
        self.assertLess(out[0, 0, 0], 50)
        np.testing.assert_array_equal(out[:, 73:], self.image[:, 73:])

    def test_pose_failure(self):
        with patch("quality.import_module") as module:
            module.return_value.GarmentStabilizer.return_value.mask.side_effect = RuntimeError()
            worker = GarmentStabilizer(.15, "unused")
            self.assertIs(worker.apply(self.camera, self.image, {}), self.image)
            self.assertEqual(worker.reason, "filter_error")
            worker.close()
