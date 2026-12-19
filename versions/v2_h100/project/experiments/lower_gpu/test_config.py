"""Pure-config checks for the lower-GPU experiment. No torch, no Modal.

These checks run locally without a GPU or cloud access. Run with
``python -m unittest experiments.lower_gpu.test_config``.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from .config import ExperimentConfig, SUPPORTED_OFFLOAD_MODES


class ConfigTests(unittest.TestCase):
    def test_default_is_baseline(self):
        config = ExperimentConfig()
        self.assertEqual(config.text_encoder_offload, "gpu_resident")
        self.assertFalse(config.int8_transformer)

    def test_cpu_offload_cached_requires_cache_dir(self):
        with self.assertRaisesRegex(ValueError, "prompt_cache_dir"):
            replace(ExperimentConfig(), text_encoder_offload="cpu_offload_cached")

    def test_unknown_offload_mode_refused(self):
        with self.assertRaisesRegex(ValueError, "text_encoder_offload"):
            replace(ExperimentConfig(), text_encoder_offload="half_precision")

    def test_supported_modes_listed(self):
        self.assertEqual(
            SUPPORTED_OFFLOAD_MODES,
            ("gpu_resident", "cpu_offload", "cpu_offload_cached"),
        )

    def test_describe_mentions_quanto_warning_only_when_int8_set(self):
        baseline = ExperimentConfig().describe_expected_behaviour()
        with_int8 = replace(ExperimentConfig(), int8_transformer=True).describe_expected_behaviour()
        self.assertFalse(any("optimum-quanto" in line for line in baseline))
        self.assertTrue(any("optimum-quanto" in line for line in with_int8))

    def test_fingerprint_stable_but_mode_sensitive(self):
        a = ExperimentConfig().fingerprint()
        b = ExperimentConfig().fingerprint()
        self.assertEqual(a, b)
        c = replace(ExperimentConfig(), text_encoder_offload="cpu_offload").fingerprint()
        self.assertNotEqual(a, c)

    def test_read_rejects_unknown_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"mode": "cpu"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown"):
                ExperimentConfig.read(path)

    def test_report_memory_every_s_range(self):
        for bad in (-1, 61):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                replace(ExperimentConfig(), report_memory_every_s=bad)
        for good in (0, 1, 60):
            self.assertIsInstance(replace(ExperimentConfig(), report_memory_every_s=good),
                                   ExperimentConfig)


if __name__ == "__main__":
    unittest.main()
