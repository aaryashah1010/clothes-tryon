"""V3 CPU checks. numpy only; torch adapter tests skip when torch is absent.

Run: python -m unittest experiments.weight_space_v3.test_weight_space -v
These validate implementation mechanics on small synthetic tensors. They do
NOT validate FLUX compression, quality or GPU memory.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import ExperimentConfig, WspConfig, QuantConfig
from .quant import UnsupportedQuantizationError, audit, require_supported
from .report import IncomparableReportsError, paired_report
from .serialize import load_bundle, save_bundle
from .wsp import (selected_identity, AlreadyEditedError, AnalysisBudgetExceeded, InvalidFactorsError, WrongCheckpointError, validate_factors, apply_numpy, build_provenance,
                  checkpoint_identity, factorize, propose_with_rejections, reconstruction_error,
                  restore_numpy, spectral_energy_rank, tensor_sha256)

TORCH = importlib.util.find_spec("torch") is not None


def low_rank_matrix(out_f, in_f, rank, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((out_f, rank)) @ rng.standard_normal((rank, in_f))).astype(np.float32)


class ConfigTests(unittest.TestCase):
    def test_default_is_baseline(self):
        self.assertEqual(ExperimentConfig().mode, "baseline_v2")

    def test_rejects_unknown_mode_and_quality_keys(self):
        with self.assertRaises(ValueError):
            replace(ExperimentConfig(), mode="pruned")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps({"mode": "baseline_v2", "width": 640}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fixed quality"):
                ExperimentConfig.read(p)
            p.write_text(json.dumps({"mode": "baseline_v2", "bogus": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown"):
                ExperimentConfig.read(p)

    def test_wsp_bounds(self):
        with self.assertRaises(ValueError):
            WspConfig(energy_threshold=0.2)
        with self.assertRaises(ValueError):
            WspConfig(target_pattern="(")
        with self.assertRaises(ValueError):
            QuantConfig(format="int4_magic")

    def test_fingerprint_changes_with_mode(self):
        a = ExperimentConfig().fingerprint()
        b = replace(ExperimentConfig(), mode="wsp_candidate").fingerprint()
        self.assertNotEqual(a, b)

    def test_shipped_experiment_json_is_baseline(self):
        cfg = ExperimentConfig.read(Path(__file__).with_name("experiment.json"))
        self.assertEqual(cfg.mode, "baseline_v2")


class SpectralTests(unittest.TestCase):
    def test_rank_detection_on_exact_low_rank(self):
        w = low_rank_matrix(64, 48, rank=6)
        r, energy, _ = spectral_energy_rank(w, 0.999)
        self.assertEqual(r, 6)
        self.assertGreaterEqual(energy, 0.999)

    def test_factorize_reconstructs(self):
        w = low_rank_matrix(40, 30, rank=5)
        U, V = factorize(w, 5)
        self.assertEqual(U.shape, (40, 5)); self.assertEqual(V.shape, (5, 30))
        err = reconstruction_error(w, U, V)
        self.assertLess(err["rel_fro"], 1e-5)

    def test_full_rank_random_is_rejected(self):
        rng = np.random.default_rng(1)
        w = rng.standard_normal((64, 64)).astype(np.float32)
        cfg = WspConfig(target_pattern="blk", energy_threshold=0.99, max_rank_ratio=0.5)
        props, rejs = propose_with_rejections({"blk.proj.weight": w}, cfg)
        self.assertEqual(props, [])
        self.assertEqual(len(rejs), 1)
        self.assertIn("not low-rank", rejs[0]["reason"])


class ProposalAndApplyTests(unittest.TestCase):
    def setUp(self):
        self.w = low_rank_matrix(96, 80, rank=8, seed=3)
        self.b = np.zeros(96, np.float32)
        self.named = {"single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": self.w,
                      "single_transformer_blocks.0.attn.other.weight": low_rank_matrix(16, 16, 16, seed=4)}
        self.biases = {"single_transformer_blocks.0.attn.to_qkv_mlp_proj.bias": self.b}
        self.cfg = WspConfig()

    def test_pattern_selects_only_target(self):
        props, _ = propose_with_rejections(self.named, self.cfg, biases=self.biases)
        self.assertEqual([p.name for p in props], ["single_transformer_blocks.0.attn.to_qkv_mlp_proj"])
        p = props[0]
        self.assertEqual(p.rank, 8)
        self.assertTrue(p.has_bias)
        self.assertEqual(p.factored_params, 8 * (96 + 80))
        self.assertGreater(p.savings_ratio, 0.15)

    def test_apply_and_wrong_checkpoint_guard(self):
        props, _ = propose_with_rejections(self.named, self.cfg, biases=self.biases)
        ident = selected_identity(self.named, self.biases, [p.name for p in props])
        factors = apply_numpy(self.named, props, base_identity=ident, biases=self.biases)
        self.assertIn("single_transformer_blocks.0.attn.to_qkv_mlp_proj", factors)
        with self.assertRaises(WrongCheckpointError):
            apply_numpy(self.named, props, base_identity="deadbeef")
        tampered = dict(self.named)
        tampered["single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"] = self.w + 1
        with self.assertRaises(WrongCheckpointError):
            apply_numpy(tampered, props, base_identity=checkpoint_identity(tampered))

    def test_bundle_roundtrip_restore_and_idempotency(self):
        props, _ = propose_with_rejections(self.named, self.cfg, biases=self.biases)
        ident = selected_identity(self.named, self.biases, [p.name for p in props])
        factors = apply_numpy(self.named, props, base_identity=ident, biases=self.biases)
        prov = build_provenance(props, base_identity=ident,
                                base_sha256_by_name={p.name: tensor_sha256(self.named[p.name + ".weight"]) for p in props})
        originals = {p.name + ".weight": self.named[p.name + ".weight"] for p in props}
        originals.update({p.name + ".bias": self.biases[p.name + ".bias"] for p in props if p.has_bias})
        with tempfile.TemporaryDirectory() as d:
            save_bundle(d, factors, prov, originals)
            with self.assertRaises(AlreadyEditedError):
                save_bundle(d, factors, prov, originals)
            f2, prov2, orig2 = load_bundle(d)
            self.assertEqual(prov2["edit_kind"], "low_rank_svd")
            name = props[0].name
            np.testing.assert_allclose(f2[name]["U"] @ f2[name]["V"], self.w, atol=1e-3)
            restored = restore_numpy(f2, orig2, prov2)
            np.testing.assert_array_equal(restored[name + ".weight"], self.w)
            # Corrupt the saved original -> restore must refuse.
            bad = dict(orig2); bad[name + ".weight"] = self.w * 2
            with self.assertRaises(WrongCheckpointError):
                restore_numpy(f2, bad, prov2)
            # Tamper with a bundle file -> load must refuse.
            (Path(d) / "factors.npz").write_bytes(b"x")
            with self.assertRaises(Exception):
                load_bundle(d)


class QuantAuditTests(unittest.TestCase):
    def test_fp8_and_nvfp4_unsupported_at_pinned_revision(self):
        for fmt in ("fp8_e4m3", "nvfp4"):
            self.assertFalse(audit(fmt)["fluxrt_native_path"])
            with self.assertRaises(UnsupportedQuantizationError):
                require_supported(fmt)

    def test_int8_quanto_is_supported_but_flagged(self):
        a = require_supported("int8_quanto")
        self.assertEqual(a["status"], "supported_but_not_recommended")





if __name__ == "__main__":
    unittest.main()
