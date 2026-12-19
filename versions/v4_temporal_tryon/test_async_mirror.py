from threading import Event
import unittest

import numpy as np

from async_mirror import AsyncMirror, track_mask


class Processor:
    result = None

    def offer_frame(self, frame, ts, epoch):
        return True

    def read_result(self):
        return self.result


class AsyncTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.full((96, 144, 3), 60, np.uint8)
        self.mask = np.zeros(self.camera.shape[:2], np.uint8)
        self.mask[10:86, 25:120] = 255
        self.processor = Processor()
        self.meta = dict(source_ts=1, epoch=1, conditioning_revision=1,
                         interpolation_count=4, interpolation_index=3, stability_applied=False)

    def create(self, segment):
        self.pipe = AsyncMirror(segment, self.processor)
        self.addCleanup(self.pipe.close)

    def step(self, ts, revision=1):
        return self.pipe.step(self.camera, ts, 1, revision)

    def test_blocked_worker_has_no_backlog_and_old_session_cannot_publish(self):
        gate = Event()
        self.create(lambda _: self.mask if gate.wait(5) else None)
        self.addCleanup(gate.set)
        self.step(0)
        first = self.pipe.pending
        for ts in range(1, 40):
            self.assertEqual(self.step(ts)[2], "no_mask")
            self.assertIs(first, self.pipe.pending)
        self.assertEqual(list(self.pipe.sources), list(range(8, 40)))
        gate.set()
        first.result(timeout=3)
        self.assertEqual(self.step(41, 2)[2], "no_mask")
        self.assertEqual(self.pipe.mask_updates, 0)
        self.pipe.pending.result(timeout=3)
        self.step(42, 2)
        self.assertEqual(list(self.pipe.sources), [41, 42])

    def test_accept_only_exact_original_and_keep_hand_visible(self):
        self.create(lambda _: self.mask)
        self.step(0)
        self.pipe.pending.result(timeout=3)
        self.step(1)
        result = np.full_like(self.camera, 190)
        for ts, changes in enumerate((dict(interpolation_index=2), dict(epoch=2),
                                      dict(conditioning_revision=2), dict(source_ts=500),
                                      dict(stability_applied=True)), 2):
            self.processor.result = result, {**self.meta, **changes}
            self.assertFalse(self.step(ts)[1].any())
        self.processor.result = result, self.meta
        self.camera[40:48, 65:75] = 240
        out, used, _ = self.step(15)
        self.assertTrue(used[25, 55])
        self.assertEqual(out[25, 55, 0], 190)
        self.assertFalse(used[40:48, 65:75].any())
        self.assertEqual(out[44, 70, 0], 240)
        self.assertFalse(self.step(16, 2)[1].any())

    def test_generation_during_first_mask_can_be_used_when_mask_arrives(self):
        self.create(lambda _: self.mask)
        self.assertEqual(self.step(1)[2], "no_mask")
        self.processor.result = np.full_like(self.camera, 190), self.meta
        self.pipe.pending.result(timeout=3)
        output, used, _ = self.step(480)
        self.assertTrue(used[30, 50])
        self.assertEqual(output[30, 50, 0], 190)
        self.assertFalse(used[0, 0])

    def test_mask_expiry_and_empty_result_invalidate_sources(self):
        masks = iter((self.mask, np.zeros_like(self.mask), self.mask))
        self.create(lambda _: next(masks))
        self.step(0)
        self.pipe.pending.result(timeout=3)
        self.step(1)
        self.pipe.pending.result(timeout=3)
        self.processor.result = np.full_like(self.camera, 180), self.meta
        self.assertEqual(self.step(2)[2], "no_mask")
        self.assertEqual(list(self.pipe.sources), [2])
        self.pipe.pending.result(timeout=3)
        self.assertEqual(self.step(1200)[2], "no_mask")

    def test_mask_motion_and_cut(self):
        source = np.random.default_rng(0).integers(0, 255, self.camera.shape, np.uint8)
        visible = track_mask(source, self.mask, np.roll(source, 5, axis=1))
        self.assertIsNotNone(visible)
        self.assertFalse(visible[:, :29].any())
        self.assertTrue(visible[45, 122])
        self.assertIsNone(track_mask(source, self.mask, np.zeros_like(source)))

    def test_failure_and_shutdown(self):
        def broken(_):
            raise RuntimeError("segmenter error")

        self.create(broken)
        self.step(0)
        self.pipe.pending.exception(timeout=3)
        self.assertEqual(self.step(1)[2], "no_mask")
        self.assertEqual(self.pipe.mask_errors, 1)
        self.pipe.close()
        with self.assertRaises(ValueError):
            self.step(2)
