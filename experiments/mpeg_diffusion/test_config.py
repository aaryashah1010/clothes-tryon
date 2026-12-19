"""Local configuration/layout checks; no AI dependencies or network."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from .config import ExperimentConfig, TokenPlan


class ConfigTests(unittest.TestCase):
    def test_default_is_baseline(self):
        self.assertEqual(ExperimentConfig().mode, "baseline")

    def test_landscape_counts_include_both_references(self):
        plan = TokenPlan(ExperimentConfig())
        self.assertEqual((plan.hr_h, plan.hr_w, plan.lr_h, plan.lr_w), (27, 48, 14, 24))
        report = plan.report()
        self.assertEqual(report["baseline_tokens_per_step"], 4128)
        self.assertEqual(report["mixed_tokens_per_step"], 3816)
        self.assertAlmostEqual(report["projection_token_ratio_all_steps"], 6984 / 8256)

    def test_portrait_odd_width(self):
        plan = TokenPlan(replace(ExperimentConfig(), width=432, height=768))
        self.assertEqual((plan.hr_h, plan.hr_w, plan.lr_h, plan.lr_w), (48, 27, 24, 14))
        self.assertEqual(len(plan.hr_index), 720)

    def test_every_parent_child_is_valid(self):
        for width, height in ((768, 432), (432, 768), (64, 80)):
            plan = TokenPlan(replace(ExperimentConfig(), width=width, height=height))
            self.assertEqual(len(set(plan.parent_child)), plan.hr_count)
            for i, (parent, child) in enumerate(zip(plan.parent, plan.child)):
                row, col = divmod(i, plan.hr_w)
                self.assertEqual(parent, row // 2 * plan.lr_w + col // 2)
                self.assertEqual(child, row % 2 * 2 + col % 2)
                self.assertLess(parent, plan.lr_count)

    def test_roi_snaps_outward(self):
        plan = TokenPlan(replace(ExperimentConfig(), hr_box=(0.251, 0.11, 0.749, 0.89)))
        self.assertEqual(plan.box, (12, 2, 36, 25))

    def test_full_roi_exposes_extra_work(self):
        plan = TokenPlan(replace(ExperimentConfig(), hr_box=(0, 0, 1, 1)))
        self.assertGreater(plan.report()["mixed_tokens_per_step"], plan.report()["baseline_tokens_per_step"])

    def test_map_identity_locks_schedule_but_not_roi(self):
        config = ExperimentConfig()
        self.assertNotEqual(config.fingerprint(), replace(config, steps=3).fingerprint())
        self.assertEqual(config.fingerprint(), replace(config, hr_box=(0, 0, 1, 1)).fingerprint())

    def test_missing_maps_refused(self):
        with self.assertRaisesRegex(ValueError, "requires fitted"):
            replace(ExperimentConfig(), mode="mixed").require_maps()

    def test_invalid_settings(self):
        for values in ({"width": 767}, {"steps": 1}, {"lr_warmup_steps": 2},
                       {"tiny_vae": False}, {"mode": "on"}, {"hr_box": (0.8, 0, 0.2, 1)}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(ExperimentConfig(), **values)

    def test_unknown_config_key_refused(self):
        with patch.object(Path, "read_text", return_value=json.dumps({"default_steps": 2})):
            with self.assertRaisesRegex(ValueError, "Unknown"):
                ExperimentConfig.read(Path("unused-test-config.json"))

    def test_source_digest_is_portable_across_line_endings(self):
        from .manage import source_digest
        with patch.object(Path, "read_bytes", return_value=b"one\r\ntwo\r\n"):
            windows = source_digest(Path("unused-source.py"))
        with patch.object(Path, "read_bytes", return_value=b"one\ntwo\n"):
            linux = source_digest(Path("unused-source.py"))
        self.assertEqual(windows, linux)


if __name__ == "__main__":
    unittest.main()
