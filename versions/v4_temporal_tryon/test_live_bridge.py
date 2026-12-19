import unittest

import numpy as np

from live_bridge import LiveProcessor
from rehearse_live import StandIn


class LiveBridgeTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.full((96, 144, 3), 60, np.uint8)
        self.engine = StandIn()
        self.live = LiveProcessor(self.engine, lambda frame: np.zeros(frame.shape[:2], np.uint8))
        self.addCleanup(self.live.stop)
        self.epoch = self.live.begin_session()
        self.live.set_conditioning(None, "one")

    def test_mask_loss_never_publishes_raw_camera_or_duplicate(self):
        self.live.offer_frame(self.camera, 100, self.epoch)
        self.live.pipeline.pending.result(timeout=5)
        self.live.offer_frame(self.camera, 150, self.epoch)
        frame, header = self.live.read_result()
        self.assertTrue((frame == 170).all())
        self.assertEqual(header["v4_mode"], "flux")
        self.assertEqual(header["output_seq"], self.live.read_result()[1]["output_seq"])
        self.assertEqual(self.live.counters()["v4_flux_fallbacks"], 1)
        self.live.set_conditioning(None, "two")
        self.assertIsNone(self.live.read_result())

    def test_reject_stale_interpolated_and_wrong_session(self):
        self.live.offer_frame(self.camera, 1000, self.epoch)
        _, meta = self.engine.result
        meta["interpolation_index"] = 1
        self.assertIsNone(self.live.read_result())
        meta.update(interpolation_index=3, source_ts=100)
        self.assertIsNone(self.live.read_result())
        self.live.begin_session()
        self.live.set_conditioning(None, "three")
        self.assertFalse(self.live.offer_frame(self.camera, 1100, self.epoch))
        self.assertIsNone(self.live.read_result())

    def test_no_double_history_or_paced_output(self):
        with self.assertRaises(ValueError):
            self.live.set_scheduler_mode("paced")
        with self.assertRaises(ValueError):
            self.live.set_temporal_strength(.1)
