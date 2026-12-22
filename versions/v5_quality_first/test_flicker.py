import unittest

import numpy as np

from flicker_meter import measure


def clip(kind, n=40, seed=1):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 180, (36, 48)).astype(np.float32)
    frames = []
    for t in range(n):
        if kind == "still":
            f = base.copy()
        elif kind == "drift":       # smooth global change: motion, not flicker
            f = base + t * 1.5
        elif kind == "flicker":     # brightness reverses every frame
            f = base + (4 if t % 2 else -4)
        elif kind == "noise":       # sensor-like noise only
            f = base + rng.normal(0, 1.5, base.shape)
        frames.append(np.clip(f, 0, 255))
    return frames


class FlickerTests(unittest.TestCase):
    def test_still_and_smooth_motion_score_zero(self):
        for kind in ("still", "drift"):
            self.assertEqual(measure(clip(kind))["flip_rate_pct"], 0, kind)

    def test_flicker_scores_high_and_ranks_above_noise(self):
        flicker, noise = measure(clip("flicker")), measure(clip("noise"))
        self.assertGreater(flicker["flip_rate_pct"], 90)
        self.assertGreater(flicker["bounce"], noise["bounce"] * 3)
        self.assertGreater(flicker["luma_jitter"], noise["luma_jitter"])

    def test_cuts_are_not_counted(self):
        frames = clip("still") + [f + 90 for f in clip("still")]   # one hard cut
        self.assertEqual(measure(frames)["flip_rate_pct"], 0)

    def test_too_short_or_all_cuts_raise(self):
        with self.assertRaises(ValueError):
            measure(clip("still", 3))


if __name__ == "__main__":
    unittest.main()
