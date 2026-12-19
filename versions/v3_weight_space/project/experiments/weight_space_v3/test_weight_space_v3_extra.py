"""Additional V3 CPU checks: bounded analysis, content identity, bias hashes,
fail-closed reports, atomic torch apply/restore. numpy only except the torch
class, which is CPU-only and skips when torch is absent."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from .config import WspConfig
from .report import IncomparableReportsError, paired_report
from .wsp import (selected_identity, AnalysisBudgetExceeded, InvalidFactorsError, WrongCheckpointError, apply_numpy,
                  build_provenance, checkpoint_identity, propose_with_rejections, tensor_sha256, validate_factors)

TORCH = importlib.util.find_spec("torch") is not None


def lrm(out_f, in_f, rank, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((out_f, rank)) @ rng.standard_normal((rank, in_f))).astype(np.float32)


class BoundedAnalysisTests(unittest.TestCase):
    def test_limits(self):
        cfg = WspConfig(target_pattern="blk")
        named = {f"blk.{i}.weight": lrm(32, 24, 2, seed=i) for i in range(3)}
        with self.assertRaises(AnalysisBudgetExceeded):
            propose_with_rejections(named, cfg, limits={"max_tensors": 2})
        _, rejs = propose_with_rejections(named, cfg, limits={"max_elements": 10})
        self.assertEqual(len(rejs), 3)
        ticks = iter([0, 0, 1000, 1000, 1000])
        with self.assertRaises(AnalysisBudgetExceeded):
            propose_with_rejections(named, cfg, limits={"max_seconds": 1}, clock=lambda: next(ticks))

    def test_lazy_loader_loads_only_selected(self):
        loaded = []
        arrays = {"blk.0.weight": lrm(32, 24, 2), "other.weight": lrm(8, 8, 8)}
        meta = {k: (v.shape, v.dtype) for k, v in arrays.items()}
        props, _ = propose_with_rejections(meta, WspConfig(target_pattern="blk"),
                                           loader=lambda n: (loaded.append(n), arrays[n])[1])
        self.assertEqual(loaded, ["blk.0.weight"]); self.assertEqual(len(props), 1)

    def test_validate_factors(self):
        with self.assertRaises(InvalidFactorsError):
            validate_factors(np.zeros((4, 2)), np.zeros((3, 5)), 4, 5, 2)
        bad = np.zeros((4, 2)); bad[0, 0] = np.nan
        with self.assertRaises(InvalidFactorsError):
            validate_factors(bad, np.zeros((2, 5)), 4, 5, 2)


class IdentityTests(unittest.TestCase):
    def test_content_identity_differs_for_same_layout(self):
        a = {"x.weight": lrm(8, 8, 2, seed=1)}; b = {"x.weight": lrm(8, 8, 2, seed=2)}
        self.assertNotEqual(checkpoint_identity(a), checkpoint_identity(b))
        self.assertNotEqual(checkpoint_identity(a), checkpoint_identity(a, {"x.bias": np.ones(8, np.float32)}))

    def test_bias_hash_in_proposal_and_provenance(self):
        w = lrm(96, 80, 8); b = np.arange(96, dtype=np.float32)
        n = "single_transformer_blocks.0.attn.to_qkv_mlp_proj"
        props, _ = propose_with_rejections({n + ".weight": w}, WspConfig(), biases={n + ".bias": b})
        self.assertEqual(props[0].bias_sha256, tensor_sha256(b))
        prov = build_provenance(props, base_identity="i", base_sha256_by_name={n: tensor_sha256(w)})
        self.assertIn(n, prov["base_bias_sha256"])


def good(mode, sha="a" * 32, fps=10.0, peak=15000, params=1000, nbytes=2000):
    return {"config_identity": {"mode": mode, "fixed_quality": {"w": 1}, "seed": 52, "fixture_hashes": {"p": "h"},
                                "device": "GPU-X", "precision": "torch.bfloat16"},
            "fluxrt_revision": "r", "weights": {"transformer_params": params, "transformer_bytes": nbytes},
            "fps": {"generated_fps_median": fps, "interpolated_fps_scaled_from_generated": fps * 4},
            "memory_peaks": {"overall_peak": {"max_allocated_mib": peak, "max_reserved_mib": peak + 500,
                                              "device_total_mib": 24000, "headroom_mib_vs_total": 24000 - peak - 500}},
            "pairs": [{"pair": "a", "output_sha256": sha}]}


class ReportFailClosedTests(unittest.TestCase):
    def test_missing_identity_rejected(self):
        c = good("wsp_candidate"); del c["config_identity"]["seed"]
        with self.assertRaises(IncomparableReportsError):
            paired_report(good("baseline_v2"), c)

    def test_mismatch_rejected(self):
        c = good("wsp_candidate"); c["config_identity"]["fixture_hashes"] = {"p": "other"}
        with self.assertRaises(IncomparableReportsError):
            paired_report(good("baseline_v2"), c)
        c = good("wsp_candidate"); c["pairs"] = [{"pair": "zzz", "output_sha256": "b" * 32}]
        with self.assertRaises(IncomparableReportsError):
            paired_report(good("baseline_v2"), c)

    def test_zero_or_missing_measurement_rejected(self):
        with self.assertRaises(IncomparableReportsError):
            paired_report(good("baseline_v2"), good("wsp_candidate", fps=0))
        c = good("wsp_candidate"); c["pairs"][0]["output_sha256"] = None
        with self.assertRaises(IncomparableReportsError):
            paired_report(good("baseline_v2"), c)

    def test_valid_pair_reports_headroom(self):
        rep = paired_report(good("baseline_v2"), good("wsp_candidate", sha="b" * 32, params=700, nbytes=1400, peak=13500))
        self.assertTrue(rep["comparable"]); self.assertFalse(rep["pairs"][0]["identical"])
        self.assertEqual(rep["memory"]["headroom_mib_vs_total"]["device_total_mib"], 24000)


@unittest.skipUnless(TORCH, "torch not installed in this interpreter; run inside the V3 CPU venv")
class TorchAtomicTests(unittest.TestCase):
    def _two_layer(self, bias=True, dtype=None):
        import torch, torch.nn as nn
        from .torch_adapter import named_linear_weights
        blocks = nn.ModuleList([nn.ModuleDict({"attn": nn.ModuleDict({"to_qkv_mlp_proj": nn.Linear(48, 64, bias=bias)})}) for _ in range(2)])
        m = nn.ModuleDict({"single_transformer_blocks": blocks}).eval()
        for i, blk in enumerate(blocks):
            with torch.no_grad():
                blk["attn"]["to_qkv_mlp_proj"].weight.copy_(torch.as_tensor(lrm(64, 48, 4, seed=10 + i)))
        if dtype is not None:
            m = m.to(dtype)
        for p in m.parameters():
            p.requires_grad_(False)
        weights, biases = named_linear_weights(m, pattern=r"to_qkv_mlp_proj")
        props, _ = propose_with_rejections(weights, WspConfig(), biases=biases)
        ident = selected_identity(weights, biases, [p.name for p in props])
        factors = apply_numpy(weights, props, base_identity=ident, biases=biases)
        prov = build_provenance(props, base_identity=ident, base_sha256_by_name={p.name: tensor_sha256(weights[p.name + ".weight"]) for p in props})
        originals = {p.name + ".weight": weights[p.name + ".weight"] for p in props}
        originals.update({p.name + ".bias": biases[p.name + ".bias"] for p in props if p.has_bias})
        return m, factors, prov, originals

    def test_apply_restore_fp32_with_bias(self):
        import torch
        from .torch_adapter import MARK, apply_to_module, count_params, restore_module
        m, factors, prov, originals = self._two_layer()
        x = torch.randn(3, 48); lin = m["single_transformer_blocks"][0]["attn"]["to_qkv_mlp_proj"]
        before = lin(x); n0 = count_params(m)
        apply_to_module(m, factors, prov)
        self.assertLess(count_params(m), n0)
        torch.testing.assert_close(m["single_transformer_blocks"][0]["attn"]["to_qkv_mlp_proj"](x), before, atol=1e-3, rtol=1e-3)
        restore_module(m, originals, prov)
        self.assertFalse(any(getattr(mod, MARK, False) for mod in m.modules()))
        torch.testing.assert_close(m["single_transformer_blocks"][0]["attn"]["to_qkv_mlp_proj"](x), before)

    def test_no_bias_bf16_eval_grad_preserved(self):
        import torch
        from .torch_adapter import apply_to_module, restore_module
        m, factors, prov, originals = self._two_layer(bias=False, dtype=torch.bfloat16)
        x = torch.randn(2, 48, dtype=torch.bfloat16)
        before = m["single_transformer_blocks"][1]["attn"]["to_qkv_mlp_proj"](x)
        apply_to_module(m, factors, prov)
        lr = m["single_transformer_blocks"][1]["attn"]["to_qkv_mlp_proj"]
        self.assertFalse(lr.training); self.assertFalse(any(p.requires_grad for p in lr.parameters()))
        self.assertEqual(lr.up.weight.dtype, torch.bfloat16); self.assertIsNone(lr.up.bias)
        torch.testing.assert_close(lr(x).float(), before.float(), atol=0.5, rtol=0.1)  # bf16 mechanics check, not a quality bound
        restore_module(m, originals, prov)
        self.assertEqual(m["single_transformer_blocks"][1]["attn"]["to_qkv_mlp_proj"].weight.dtype, torch.bfloat16)

    def test_wrong_identity_and_invalid_factor_leave_module_untouched(self):
        import torch
        from .torch_adapter import MARK, apply_to_module
        m, factors, prov, _ = self._two_layer()
        with torch.no_grad():
            m["single_transformer_blocks"][1]["attn"]["to_qkv_mlp_proj"].weight.add_(1.0)
        with self.assertRaises(WrongCheckpointError):
            apply_to_module(m, factors, prov)
        self.assertFalse(any(getattr(mod, MARK, False) for mod in m.modules()))
        m, factors, prov, _ = self._two_layer()
        second = prov["edits"][1]["name"]
        bad = dict(factors); bad[second] = {"U": factors[second]["U"][:, :1], "V": factors[second]["V"]}
        with self.assertRaises(InvalidFactorsError):
            apply_to_module(m, bad, prov)
        self.assertFalse(any(getattr(mod, MARK, False) for mod in m.modules()))

    def test_restore_refuses_missing_bias_without_partial_restore(self):
        from .torch_adapter import MARK, apply_to_module, restore_module
        m, factors, prov, originals = self._two_layer()
        apply_to_module(m, factors, prov)
        broken = {k: v for k, v in originals.items() if not k.endswith("1.attn.to_qkv_mlp_proj.bias")}
        with self.assertRaises(WrongCheckpointError):
            restore_module(m, broken, prov)
        self.assertTrue(all(getattr(m["single_transformer_blocks"][i]["attn"]["to_qkv_mlp_proj"], MARK, False) for i in range(2)))


if __name__ == "__main__":
    unittest.main()
