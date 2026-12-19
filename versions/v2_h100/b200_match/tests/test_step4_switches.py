"""Step 4 switch tests with CPU stand-ins (tests/fakes.py). No GPU, no cloud."""
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

import config as b200_config
import engine
import switches
from server_h100 import pose_should_run


class SwitchConfigTests(unittest.TestCase):
    def test_defaults_reproduce_b200_behaviour(self):
        loaded = b200_config.load_switches()
        self.assertEqual(loaded, {"pose_mode": "sync", "noop_pipeline_profile": False,
                                  "cache_garment_latents": False, "scheduler_mode": "paced",
                                  "compile_mode": "default"})
    def test_unknown_switch_rejected(self):
        with self.assertRaises(ValueError):
            b200_config.load_switches({"fp8": True})
    def test_invalid_value_rejected(self):
        with self.assertRaises(ValueError):
            b200_config.load_switches({"scheduler_mode": "burst"})
        with self.assertRaises(ValueError):
            b200_config.load_switches({"compile_mode": "max-autotune-no-cudagraphs"})
    def test_default_profile_is_baseline_with_gpu_resident(self):
        profile = b200_config.load_profile()
        self.assertEqual(profile["name"], "baseline")
        self.assertEqual(profile["max_inflight"], 4)
        self.assertEqual(profile["interpolation_exponent"], 2)
        self.assertEqual(profile["hold_max_ms"], 700)
        self.assertEqual(profile["blend_max_ms"], 250)
        self.assertTrue(profile["adaptive_blend"])
        self.assertEqual(profile["text_encoder_offload"], "gpu_resident")
    def test_every_profile_retains_b200_image_settings(self):
        for name in b200_config.PROFILES:
            p = b200_config.load_profile(name)
            self.assertEqual((p["gpu"], p["width"], p["height"], p["steps"]), ("H100", 768, 432, 2))
            self.assertEqual((p["reference_width"], p["reference_height"]), (512, 512))
            self.assertEqual((p["jpeg_quality"], p["send_fps"]), (92, 20))
            self.assertFalse(p["int8"]); self.assertFalse(p["spatial_cache"])
            self.assertEqual(p["text_encoder_offload"], "gpu_resident")


class NoopProfileTests(unittest.TestCase):
    def test_patch_stops_profile_calls_and_restore_brings_them_back(self):
        stub = sys.modules["fluxrt.stream_processor.pipeline"]
        before = stub.profile_calls["count"]
        stub.profile("before")
        self.assertEqual(stub.profile_calls["count"], before + 1)
        original = switches.apply_noop_profile()
        stub.profile("silenced"); stub.profile("silenced")
        self.assertEqual(stub.profile_calls["count"], before + 1)
        switches.restore_profile(original)
        stub.profile("after")
        self.assertEqual(stub.profile_calls["count"], before + 2)
    def test_apply_switches_records_only_requested_changes(self):
        record = switches.apply_switches({"noop_pipeline_profile": False, "compile_mode": "default",
                                          "scheduler_mode": "paced", "cache_garment_latents": False})
        self.assertEqual(record["applied"], {})
        self.assertEqual(record["scheduler_mode"], "paced")
        self.assertFalse(record["cache_garment_latents"])


class CompileModeTests(unittest.TestCase):
    def test_default_mode_leaves_torch_compile_untouched(self):
        torch = sys.modules["torch"]
        before = torch.compile
        self.assertIsNone(switches.apply_compile_mode("default"))
        self.assertIs(torch.compile, before)
    def test_non_default_mode_wraps_and_restores(self):
        torch = sys.modules["torch"]
        seen = {}
        def fake_compile(model, **kwargs):
            seen.update(kwargs); return model
        torch.compile = fake_compile
        original = switches.apply_compile_mode("max-autotune")
        self.assertIs(original, fake_compile)
        torch.compile("the-model")
        self.assertEqual(seen.get("mode"), "max-autotune")
        switches.restore_compile(original)
        self.assertIs(torch.compile, fake_compile)


class FakePipe:
    """Counts VAE encodes; shape-dependent deterministic 'latents'."""
    def __init__(self, drift=False):
        self.calls = 0
        self.drift = drift
    def _encode_vae_image(self, image, generator=None):
        self.calls += 1
        value = self.calls if self.drift else int(image.shape[-1])
        return np.full((1, 4, 4), value, np.int64)


class GarmentLatentCacheTests(unittest.TestCase):
    def setUp(self):
        self.pipe = FakePipe()
        self.shared = {}
        self.cache = switches.GarmentLatentCache(self.pipe, (512, 512), self.shared, equal=np.array_equal)
        self.garment = np.zeros((1, 3, 512, 512), np.uint8)
        self.camera = np.zeros((1, 3, 432, 768), np.uint8)
    def test_camera_frames_always_pass_through(self):
        for _ in range(3): self.pipe._encode_vae_image is not None  # shadowed on instance
        for _ in range(3): self.cache(self.camera)
        self.assertEqual(self.pipe.calls, 3)
    def test_garment_is_encoded_once_verified_once_then_reused(self):
        first = self.cache(self.garment)      # encode + cache
        second = self.cache(self.garment)     # verify: one more encode, bit-compare
        third = self.cache(self.garment)      # pure cache hit
        self.assertEqual(self.pipe.calls, 2)
        self.assertTrue(np.array_equal(first, second) and np.array_equal(second, third))
        self.assertTrue(self.shared["garment_latent_cache_identical"])
        # The verifying call also serves the (proven identical) cache, so 2 hits.
        self.assertEqual(self.cache.hits, 2)
    def test_invalidate_on_garment_change_forces_fresh_encode(self):
        self.cache(self.garment); self.cache(self.garment)
        self.cache.invalidate()
        self.cache(self.garment)
        self.assertEqual(self.pipe.calls, 3)
    def test_mismatch_disables_cache_and_never_serves_stale(self):
        pipe = FakePipe(drift=True)  # every encode differs: verification must fail
        shared = {}
        cache = switches.GarmentLatentCache(pipe, (512, 512), shared, equal=np.array_equal)
        a = cache(self.garment)
        b = cache(self.garment)
        self.assertFalse(shared["garment_latent_cache_identical"])
        self.assertTrue(shared["garment_latent_cache_disabled"])
        self.assertFalse(np.array_equal(a, b))   # fresh result served, not the stale cache
        cache(self.garment)
        self.assertEqual(pipe.calls, 3)          # disabled: every call is a real encode
    def test_remove_restores_the_upstream_method(self):
        shadowed = self.pipe.__dict__.get("_encode_vae_image")
        self.assertIs(shadowed, self.cache)
        self.cache.remove()
        self.assertNotIn("_encode_vae_image", self.pipe.__dict__)
        self.pipe._encode_vae_image(self.garment)
        self.assertEqual(self.pipe.calls, 1)


class PoseGateTests(unittest.TestCase):
    def test_sync_always_runs_like_b200(self):
        self.assertTrue(pose_should_run("sync", True))
        self.assertTrue(pose_should_run("sync", False))
    def test_on_demand_follows_the_page(self):
        self.assertTrue(pose_should_run("on_demand", True))
        self.assertFalse(pose_should_run("on_demand", False))


def wait_for(check, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        item = check()
        if item: return item
        time.sleep(.005)
    raise AssertionError("Timed out waiting for local CPU worker")


class SchedulerModeTests(unittest.TestCase):
    def build(self, scheduler_mode):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.json"
        path.write_text(json.dumps({
            "resolution": {"height": 4, "width": 8}, "interpolation_exp": 1,
            "reference_image_resolution": {"height": 4, "width": 4},
            "default_prompt": "initial", "v2_profile": {"temporal_strength": 0},
            "v2_switches": {"scheduler_mode": scheduler_mode}}))
        sp = engine.StreamProcessor(path)
        def close():
            sp.model_inference_subprocess.test_release.set()
            sp.stop()
            sp.model_inference_subprocess.command_queue.close()
            sp.model_inference_subprocess.command_queue.join_thread()
        self.addCleanup(close)
        return sp
    def run_one_frame(self, sp):
        epoch = sp.begin_session()
        sp.set_conditioning(np.full((4, 4, 3), 40, np.uint8), "blue top")
        sp.start()
        wait_for(lambda: sp.counters()["engine_ready"])
        sp.offer_frame(np.full((4, 8, 3), 15, np.uint8), 100, epoch)
        return wait_for(sp.read_result)
    def test_paced_default_publishes_every_interpolated_frame(self):
        sp = self.build("paced")
        self.run_one_frame(sp)
        wait_for(lambda: sp.counters()["scheduler_published_total"] >= 2)
        self.assertEqual(sp.counters()["generated_total"], 1)
        self.assertEqual(sp.counters()["scheduler_published_total"], 2)
    def test_immediate_original_publishes_only_the_real_picture(self):
        sp = self.build("immediate_original")
        image, meta = self.run_one_frame(sp)
        # The one published frame is the original (last index), not an in-between.
        self.assertEqual(meta["interpolation_index"] + 1, meta["interpolation_count"])
        time.sleep(.1)
        self.assertEqual(sp.counters()["generated_total"], 1)
        self.assertEqual(sp.counters()["scheduler_published_total"], 1)
    def test_pacing_switches_on_the_running_server_without_reload(self):
        # The page's {"type":"display"} message lands here: the scheduler reads
        # the mode per batch, so no engine or model restart is needed.
        sp = self.build("paced")
        epoch = sp.begin_session()
        sp.set_conditioning(np.full((4, 4, 3), 40, np.uint8), "blue top")
        sp.start()
        wait_for(lambda: sp.counters()["engine_ready"])
        sp.offer_frame(np.full((4, 8, 3), 15, np.uint8), 100, epoch)
        wait_for(lambda: sp.counters()["scheduler_published_total"] >= 2)  # paced: both frames
        self.assertEqual(sp.counters()["scheduler_mode"], "paced")
        self.assertEqual(sp.set_scheduler_mode("immediate_original"), "immediate_original")
        self.assertEqual(sp.counters()["scheduler_mode"], "immediate_original")
        published_before = sp.counters()["scheduler_published_total"]
        sp.offer_frame(np.full((4, 8, 3), 75, np.uint8), 200, epoch)
        wait_for(lambda: sp.counters()["generated_total"] == 2)
        time.sleep(.1)
        self.assertEqual(sp.counters()["scheduler_published_total"], published_before + 1)
    def test_invalid_pacing_value_is_refused(self):
        sp = self.build("paced")
        with self.assertRaises(ValueError):
            sp.set_scheduler_mode("burst")
        self.assertEqual(sp.counters()["scheduler_mode"], "paced")
    def test_published_at_lands_in_the_output_metadata(self):
        sp = self.build("paced")
        _, meta = self.run_one_frame(sp)
        self.assertIn("published_at", meta)
        self.assertGreater(meta["published_at"], 0)
        self.assertGreaterEqual(meta["published_at"], meta["generated_at"])


class CacheGarmentLatentsEngineIntegrationTests(unittest.TestCase):
    """cache_garment_latents through the REAL engine.py worker (not just the
    standalone GarmentLatentCache unit), closing the gap the onprem zip
    rehearsal found: the stand-in pipe previously had no _encode_vae_image."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "config.json"
        path.write_text(json.dumps({
            "resolution": {"height": 4, "width": 8}, "interpolation_exp": 1,
            "reference_image_resolution": {"height": 4, "width": 4},
            "default_prompt": "initial", "v2_profile": {"temporal_strength": 0},
            "v2_switches": {"cache_garment_latents": True}}))
        self.sp = engine.StreamProcessor(path)
        self.addCleanup(self.close)

    def close(self):
        self.sp.model_inference_subprocess.test_release.set()
        self.sp.stop()
        self.sp.model_inference_subprocess.command_queue.close()
        self.sp.model_inference_subprocess.command_queue.join_thread()

    def test_engine_starts_and_generates_with_the_cache_enabled(self):
        epoch = self.sp.begin_session()
        self.sp.set_conditioning(np.full((4, 4, 3), 40, np.uint8), "blue top")
        self.sp.start()
        wait_for(lambda: self.sp.counters()["engine_ready"])
        self.sp.offer_frame(np.full((4, 8, 3), 15, np.uint8), 100, epoch)
        image, meta = wait_for(self.sp.read_result)
        self.assertIsNotNone(image)
        self.assertEqual(self.sp.counters()["generated_total"], 1)

    def test_garment_change_still_works_with_the_cache_enabled(self):
        # engine.Inference.conditioning() calls latent_cache.invalidate() on
        # every garment/session change; this proves that wiring doesn't crash
        # and a second garment still produces a picture.
        epoch = self.sp.begin_session()
        self.sp.set_conditioning(np.full((4, 4, 3), 40, np.uint8), "blue top")
        self.sp.start()
        wait_for(lambda: self.sp.counters()["engine_ready"])
        self.sp.offer_frame(np.full((4, 8, 3), 15, np.uint8), 100, epoch)
        wait_for(self.sp.read_result)
        self.sp.set_conditioning(np.full((4, 4, 3), 90, np.uint8), "red jacket")
        self.sp.offer_frame(np.full((4, 8, 3), 25, np.uint8), 200, epoch)

        def second_frame_result():
            item = self.sp.read_result()
            return item if item and item[1]["source_ts"] == 200 else None
        image, meta = wait_for(second_frame_result)
        self.assertIsNotNone(image)


if __name__ == "__main__":
    unittest.main()


class FadeDefaultAndFlickerFilterTests(unittest.TestCase):
    """10 Dec choices: shipped fade default, and a per-session flicker-filter strength."""

    def test_fade_default_helper_keeps_profile_when_unset(self):
        from server_h100 import apply_fade_default
        profile = {"name": "baseline", "blend_max_ms": 250, "adaptive_blend": True}
        self.assertEqual(apply_fade_default(profile, None), profile)
        self.assertEqual(apply_fade_default(profile, 0), {"name": "baseline", "blend_max_ms": 0, "adaptive_blend": False})
        self.assertEqual(apply_fade_default(profile, 80)["blend_max_ms"], 80)
        with self.assertRaises(ValueError):
            apply_fade_default(profile, 100)

    def test_temporal_strength_is_runtime_adjustable_and_bounded(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.json"
        path.write_text(json.dumps({"resolution": {"height": 4, "width": 8}, "interpolation_exp": 1,
            "reference_image_resolution": {"height": 4, "width": 4}, "default_prompt": "initial",
            "v2_profile": {"temporal_strength": 0}}))
        sp = engine.StreamProcessor(path)
        self.addCleanup(lambda: (sp.stop(), sp.model_inference_subprocess.command_queue.close()))
        self.assertEqual(sp.counters()["temporal_strength"], 0)   # default: filter off, unchanged behaviour
        self.assertEqual(sp.set_temporal_strength(0.1), 0.1)
        self.assertEqual(sp.counters()["temporal_strength"], 0.1)
        for bad in (-0.1, 0.2, "x"):
            with self.assertRaises((ValueError, TypeError)):
                sp.set_temporal_strength(bad)
        self.assertEqual(sp.set_temporal_strength(0), 0)

    def test_filter_off_means_no_stabilizer_is_ever_created(self):
        # With strength 0 the worker never builds the MediaPipe filter, so the
        # frame path is exactly the 9 Dec behaviour (stability_applied false).
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.json"
        path.write_text(json.dumps({"resolution": {"height": 4, "width": 8}, "interpolation_exp": 1,
            "reference_image_resolution": {"height": 4, "width": 4}, "default_prompt": "initial",
            "v2_profile": {"temporal_strength": 0}, "v2_pose_model": "/nonexistent.task"}))
        sp = engine.StreamProcessor(path)
        def close():
            sp.model_inference_subprocess.test_release.set(); sp.stop()
            sp.model_inference_subprocess.command_queue.close(); sp.model_inference_subprocess.command_queue.join_thread()
        self.addCleanup(close)
        epoch = sp.begin_session()
        sp.set_conditioning(np.full((4, 4, 3), 40, np.uint8), "blue top")
        sp.start()
        wait_for(lambda: sp.counters()["engine_ready"])
        sp.offer_frame(np.full((4, 8, 3), 15, np.uint8), 100, epoch)
        image, meta = wait_for(sp.read_result)
        self.assertEqual(meta["stability_applied"], 0)
        self.assertIsNone(sp.counters()["engine_error"])
