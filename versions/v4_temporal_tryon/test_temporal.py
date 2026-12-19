import unittest

import numpy as np

from replay import synthetic
from temporal import Keyframe, Mirror
from tile_motion import TileMotion


class MirrorTests(unittest.TestCase):
    def test_tile_backward_motion_and_odd_bounds(self):
        source = np.random.default_rng(7).integers(0, 255, (173, 213, 3), np.uint8)
        current = np.roll(source, (5, -7), axis=(0, 1))
        grid = TileMotion()(source, current)
        self.assertEqual(grid.shape, (173, 213, 2))
        np.testing.assert_allclose(grid[40:-40, 40:-40] - [7, -5], 0, atol=.01)

    def setUp(self):
        self.mirror = Mirror()
        _, self.camera, self.mask, self.result, _ = next(synthetic())
        self.key = Keyframe(0, 0, self.camera, self.result, self.mask)
        self.assertTrue(self.mirror.receive(self.key, 400))

    def test_occluder_and_background_stay_current(self):
        mask = self.mask.copy()
        mask[200:260, 300:420] = 0
        current = self.camera.copy()
        current[mask == 0] = 65
        out, used, _ = self.mirror.render(current, mask, 410)
        np.testing.assert_array_equal(out[mask == 0], current[mask == 0])
        self.assertGreater(used.sum(), 40000)

    def test_switch_and_reordered_packets(self):
        self.mirror.reset(1)
        self.assertFalse(self.mirror.receive(self.key, 410))
        self.assertFalse(self.mirror.render(self.camera, self.mask, 410)[1].any())
        self.key.revision = 1
        self.key.source_ms = 500
        self.assertFalse(self.mirror.receive(self.key, 450))
        self.assertTrue(self.mirror.receive(self.key, 550))
        self.assertFalse(self.mirror.receive(Keyframe(1, 490, self.camera, self.result, self.mask), 600))

    def test_warp_at_clipped_left_margin(self):
        crop = np.s_[120:400, 260:560]
        camera, result, mask = (image[crop] for image in (self.camera, self.result, self.mask))
        self.mirror.reset(2)
        self.mirror.receive(Keyframe(2, 0, camera, result, mask), 400)
        for shift in (2, 6):
            current = np.roll(camera, shift, 1)
            visible = np.roll(mask, shift, 1)
            out, used, mode = self.mirror.render(current, visible, 400 + shift)
            self.assertEqual(mode, "warp")
            np.testing.assert_array_equal(out[visible == 0], current[visible == 0])
            self.assertGreater(used.sum(), 50000)
            self.assertLess(np.abs(out[used].astype(float) - np.roll(result, shift, 1)[used]).mean(), 5)

    def test_expiry_and_cut(self):
        self.assertFalse(self.mirror.render(self.camera, self.mask, 1201)[1].any())
        self.mirror.reset(0)
        self.mirror.receive(self.key, 400)
        self.assertEqual(self.mirror.render(np.zeros_like(self.camera), self.mask, 410)[2], "cut")
        self.assertFalse(self.mirror.render(self.camera, self.mask, 420)[1].any())

    def test_still_hold_then_motion_uses_newest(self):
        self.mirror.render(self.camera, self.mask, 400)
        newer = Keyframe(0, 300, self.camera, self.result + 8, self.mask)
        self.mirror.receive(newer, 700)
        still, _, _ = self.mirror.render(self.camera, self.mask, 700)
        np.testing.assert_array_equal(still, self.result)
        moved, used, mode = self.mirror.render(np.roll(self.camera, 6, 1), np.roll(self.mask, 6, 1), 740)
        self.assertEqual(mode, "warp")
        self.assertGreater(used.sum(), 50000)
        expected = np.roll(newer.result, 6, 1)
        self.assertLess(np.abs(moved[used].astype(float) - expected[used]).mean(), 5)
