"""CPU tests for the V3 depth-prune experiment.

No GPU, no network, no Modal, no FLUX weights. A synthetic safetensors
checkpoint exercises the real reader/writer and the real compact-checkpoint
builder; a miniature torch transformer (real ``nn.Module`` objects, real
forward hooks, real ``ModuleList`` surgery) exercises the measurement,
selection and orchestration path.

What these tests can and cannot show: they prove the mechanics - byte-exact
tensor copying, correct renumbering, provenance/rollback guards, confinement,
fail-closed reporting and control flow. They say nothing about whether
removing blocks from the real FLUX.2-klein-4B preserves garment fidelity.
"""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import FLUXRT_REVISION
from .depth import (AlreadyPrunedError, BlockSensitivity, DepthEditError, WrongCheckpointError,
                    build_compact_model_root, build_compact_transformer, candidate_indices, file_sha256,
                    group_blocks, inspect_stack, propose_removal, rank_blocks, remap_names,
                    rollback_instructions, verify_compact_transformer)
from .depth_config import AcceptanceConfig, DepthExperimentConfig, DepthPruneConfig
from .image_metrics import compare, torso_mask
from .safetensors_io import SafetensorsError, collect_sources, read_header, write_safetensors

HERE = Path(__file__).resolve().parent
SCRATCH = HERE / "artifacts" / "test_scratch"
STACK = "single_transformer_blocks"

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False


# --------------------------------------------------------------------------
# synthetic checkpoint helpers
# --------------------------------------------------------------------------
def write_raw_safetensors(path: Path, arrays: dict, dtype_name="F32"):
    """Write a safetensors file directly, without using our writer."""
    header, offset = {}, 0
    for name, arr in arrays.items():
        n = arr.nbytes
        header[name] = {"dtype": dtype_name, "shape": list(arr.shape), "data_offsets": [offset, offset + n]}
        offset += n
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for arr in arrays.values():
            f.write(np.ascontiguousarray(arr).tobytes())


def make_transformer_dir(root: Path, blocks: int = 20, width: int = 4) -> Path:
    """A miniature diffusers-style transformer folder with the real layout."""
    tdir = root / "FLUX.2-klein-4B" / "transformer"
    arrays = {"x_embedder.weight": np.arange(width * width, dtype=np.float32).reshape(width, width)}
    rng = np.random.default_rng(0)
    for i in range(blocks):
        arrays[f"{STACK}.{i}.attn.to_qkv_mlp_proj.weight"] = rng.normal(size=(3 * width, width)).astype(np.float32)
        arrays[f"{STACK}.{i}.attn.to_out.weight"] = rng.normal(size=(width, 2 * width)).astype(np.float32)
        arrays[f"{STACK}.{i}.attn.norm_q.weight"] = np.full(width, float(i), dtype=np.float32)
    arrays["proj_out.weight"] = np.ones((width, width), dtype=np.float32)
    write_raw_safetensors(tdir / "diffusion_pytorch_model.safetensors", arrays)
    (tdir / "config.json").write_text(json.dumps({
        "_class_name": "Flux2Transformer2DModel", "num_layers": 5, "num_single_layers": blocks,
        "attention_head_dim": 128, "num_attention_heads": 24, "mlp_ratio": 3.0}), encoding="utf-8")
    for comp in ("scheduler", "text_encoder", "tokenizer", "vae"):
        d = root / "FLUX.2-klein-4B" / comp
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
    return tdir


class TempCase(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="v3depth_", dir=SCRATCH))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
class TestConfig(unittest.TestCase):
    def test_defaults_are_baseline_and_locked(self):
        cfg = DepthExperimentConfig()
        self.assertEqual(cfg.mode, "baseline")
        self.assertEqual(cfg.depth.stack, STACK)
        self.assertTrue(cfg.acceptance.require_human_gallery_review)
        self.assertIn("fixed_quality", cfg.identity())
        self.assertEqual(cfg.identity()["fluxrt_revision"], FLUXRT_REVISION)

    def test_shipped_config_files_parse_and_differ_only_in_mode(self):
        base = DepthExperimentConfig.read(HERE / "depth_experiment.json")
        cand = DepthExperimentConfig.read(HERE / "depth_experiment_candidate.json")
        self.assertEqual(base.mode, "baseline")
        self.assertEqual(cand.mode, "depth_prune_candidate")
        self.assertEqual(base.depth, cand.depth)
        self.assertEqual(base.acceptance, cand.acceptance)
        self.assertNotEqual(base.fingerprint(), cand.fingerprint())

    def test_rejections(self):
        for kwargs in ({"stack": "transformer_blocks"}, {"stack": "nope"}, {"protect_first": -1},
                       {"staircase": ()}, {"staircase": (3, 2)}, {"staircase": (2, 2)},
                       {"max_remove_fraction": 0.9}, {"selection_metric": "vibes"},
                       {"loo_reject_above_seed_ratio": 0.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DepthPruneConfig(**kwargs)
        for kwargs in ({"min_storage_reduction": 0.0}, {"stretch_storage_reduction": 0.05},
                       {"min_gradient_structure_correlation": 1.5}, {"require_human_gallery_review": False},
                       {"max_generated_fps_regression": 0.9}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AcceptanceConfig(**kwargs)
        for kwargs in ({"mode": "wsp_candidate"}, {"seed": 7, "seed_reference": 7},
                       {"calibration_frames": 0}, {"steady_frames": 1}, {"fixtures_manifest": "x.yaml"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DepthExperimentConfig(**kwargs)

    def test_read_refuses_quality_knobs_and_unknown_keys(self):
        d = Path(tempfile.mkdtemp(prefix="v3cfg_", dir=SCRATCH))
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        bad = d / "q.json"
        bad.write_text(json.dumps({"mode": "baseline", "steps": 4}), encoding="utf-8")
        with self.assertRaises(ValueError):
            DepthExperimentConfig.read(bad)
        bad.write_text(json.dumps({"mode": "baseline", "turbo": True}), encoding="utf-8")
        with self.assertRaises(ValueError):
            DepthExperimentConfig.read(bad)


# --------------------------------------------------------------------------
# safetensors io
# --------------------------------------------------------------------------
class TestSafetensorsIO(TempCase):
    def test_roundtrip_is_byte_exact(self):
        src = self.tmp / "src.safetensors"
        arrays = {"a": np.arange(12, dtype=np.float32).reshape(3, 4),
                  "b": np.linspace(-1, 1, 8, dtype=np.float32)}
        write_raw_safetensors(src, arrays)
        sources = collect_sources([src])
        out = write_safetensors(self.tmp / "dst.safetensors", sources)
        self.assertEqual(out["params"], 12 + 8)
        header, start = read_header(self.tmp / "dst.safetensors")
        with open(self.tmp / "dst.safetensors", "rb") as f:
            f.seek(start + header["a"]["data_offsets"][0])
            got = np.frombuffer(f.read(48), dtype=np.float32).reshape(3, 4)
        np.testing.assert_array_equal(got, arrays["a"])

    def test_refuses_overwrite_and_bad_header(self):
        src = self.tmp / "src.safetensors"
        write_raw_safetensors(src, {"a": np.zeros(4, dtype=np.float32)})
        sources = collect_sources([src])
        write_safetensors(self.tmp / "dst.safetensors", sources)
        with self.assertRaises(SafetensorsError):
            write_safetensors(self.tmp / "dst.safetensors", sources)
        short = self.tmp / "short.safetensors"
        short.write_bytes(b"abc")
        with self.assertRaises(SafetensorsError):
            read_header(short)

    def test_duplicate_tensor_across_shards_is_refused(self):
        a, b = self.tmp / "a.safetensors", self.tmp / "b.safetensors"
        write_raw_safetensors(a, {"t": np.zeros(2, dtype=np.float32)})
        write_raw_safetensors(b, {"t": np.ones(2, dtype=np.float32)})
        with self.assertRaises(SafetensorsError):
            collect_sources([a, b])


# --------------------------------------------------------------------------
# inspection + selection
# --------------------------------------------------------------------------
class TestInspectionAndSelection(TempCase):
    def setUp(self):
        super().setUp()
        self.tdir = make_transformer_dir(self.tmp)
        self.sources = collect_sources(sorted(self.tdir.glob("*.safetensors")))

    def test_inspect_stack(self):
        info = inspect_stack(self.sources, STACK)
        self.assertEqual(info["count"], 20)
        self.assertEqual(info["tensors_per_block"], 3)
        self.assertEqual(info["stack_params"], 20 * info["block_params"])
        self.assertEqual(len(group_blocks(self.sources, STACK)), 20)

    def test_non_contiguous_and_heterogeneous_are_refused(self):
        bad = dict(self.sources)
        for name in [n for n in bad if n.startswith(f"{STACK}.5.")]:
            bad.pop(name)
        with self.assertRaises(DepthEditError):
            inspect_stack(bad, STACK)
        hetero = self.tmp / "h.safetensors"
        write_raw_safetensors(hetero, {f"{STACK}.0.w": np.zeros((2, 2), dtype=np.float32),
                                       f"{STACK}.1.w": np.zeros((3, 3), dtype=np.float32)})
        with self.assertRaises(DepthEditError):
            inspect_stack(collect_sources([hetero]), STACK)

    def test_candidate_indices_respect_protection(self):
        cfg = DepthPruneConfig()
        self.assertEqual(candidate_indices(20, cfg), list(range(1, 19)))
        with self.assertRaises(DepthEditError):
            candidate_indices(2, DepthPruneConfig(protect_first=1, protect_last=1))

    def test_ranking_requires_full_measurement(self):
        cfg = DepthPruneConfig()
        partial = [BlockSensitivity(index=i, loo_image_delta=1.0) for i in range(1, 10)]
        with self.assertRaises(DepthEditError):
            rank_blocks(partial, cfg, 20)

    def test_propose_orders_by_metric_and_honours_caps(self):
        cfg = DepthPruneConfig()
        sens = [BlockSensitivity(index=i, loo_image_delta=float(i), residual_norm_ratio=float(20 - i))
                for i in range(1, 19)]
        p = propose_removal(sens, cfg, 20, 3)
        self.assertEqual(p["remove"], [1, 2, 3])
        self.assertEqual(len(p["reasons"]), 3)
        with self.assertRaises(DepthEditError):
            propose_removal(sens, cfg, 20, 9)        # above the 40% hard cap
        residual_cfg = DepthPruneConfig(selection_metric="residual_norm")
        self.assertEqual(propose_removal(sens, residual_cfg, 20, 2)["remove"], [17, 18])

    def test_seed_reference_excludes_loud_blocks(self):
        cfg = DepthPruneConfig()
        sens = [BlockSensitivity(index=i, loo_image_delta=(0.5 if i in (3, 8, 12) else 9.0))
                for i in range(1, 19)]
        p = propose_removal(sens, cfg, 20, 3, seed_reference_delta=1.0)
        self.assertEqual(p["remove"], [3, 8, 12])
        with self.assertRaises(DepthEditError):
            propose_removal(sens, cfg, 20, 4, seed_reference_delta=1.0)


# --------------------------------------------------------------------------
# compact checkpoint construction
# --------------------------------------------------------------------------
class TestCompactCheckpoint(TempCase):
    def setUp(self):
        super().setUp()
        self.tdir = make_transformer_dir(self.tmp)
        self.src_file = self.tdir / "diffusion_pytorch_model.safetensors"
        self.src_sha = file_sha256(self.src_file)
        self.cfg = DepthPruneConfig()

    def test_remap_renumbers_contiguously(self):
        sources = collect_sources([self.src_file])
        kept, mapping, new_of_old = remap_names(sources, STACK, [3, 7])
        self.assertEqual(len(group_blocks(kept, STACK)), 18)
        self.assertEqual(sorted(group_blocks(kept, STACK)), list(range(18)))
        self.assertEqual(new_of_old[8], 6)
        self.assertNotIn(f"{STACK}.19.attn.to_out.weight", kept)
        self.assertIn(f"{STACK}.17.attn.to_out.weight", kept)
        self.assertEqual(mapping[f"{STACK}.8.attn.to_out.weight"], f"{STACK}.6.attn.to_out.weight")

    def test_build_verify_and_byte_exactness(self):
        dst = self.tmp / "candidate" / "transformer"
        prov = build_compact_transformer(self.tdir, dst, [4, 9, 13], self.cfg)
        self.assertEqual(prov["removed_blocks"], [4, 9, 13])
        self.assertEqual(prov["base_block_count"], 20)
        self.assertFalse(prov.get("base_was_written", False))
        v = verify_compact_transformer(dst, expect_base_sha=prov["base_file_sha256"])
        self.assertTrue(v["ok"])
        self.assertEqual(v["blocks"], 17)
        new_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(new_cfg["num_single_layers"], 17)
        self.assertEqual(new_cfg["num_layers"], 5)
        self.assertEqual(new_cfg["_v3_removed_blocks"], [4, 9, 13])
        # the surviving tensors are byte-identical, just renamed
        before = collect_sources([self.src_file])
        after = collect_sources([dst / "diffusion_pytorch_model.safetensors"])
        from .safetensors_io import read_tensor_float32
        hb, sb = read_header(self.src_file)
        ha, sa = read_header(dst / "diffusion_pytorch_model.safetensors")
        np.testing.assert_array_equal(
            read_tensor_float32(self.src_file, hb, sb, f"{STACK}.14.attn.norm_q.weight"),
            read_tensor_float32(dst / "diffusion_pytorch_model.safetensors", ha, sa, f"{STACK}.11.attn.norm_q.weight"))
        self.assertEqual(len(after), len(before) - 9)
        # the original is untouched
        self.assertEqual(file_sha256(self.src_file), self.src_sha)

    def test_guards(self):
        dst = self.tmp / "c1" / "transformer"
        build_compact_transformer(self.tdir, dst, [5], self.cfg)
        with self.assertRaises(AlreadyPrunedError):
            build_compact_transformer(self.tdir, dst, [6], self.cfg)
        with self.assertRaises(DepthEditError):
            build_compact_transformer(self.tdir, self.tmp / "c2" / "transformer", [0], self.cfg)
        with self.assertRaises(DepthEditError):
            build_compact_transformer(self.tdir, self.tmp / "c3" / "transformer", [19], self.cfg)
        with self.assertRaises(DepthEditError):
            build_compact_transformer(self.tdir, self.tmp / "c4" / "transformer", [], self.cfg)
        with self.assertRaises(DepthEditError):
            build_compact_transformer(self.tdir, self.tmp / "c5" / "transformer", [99], self.cfg)
        with self.assertRaises(DepthEditError):
            build_compact_transformer(self.tdir, self.tmp / "c6" / "transformer", list(range(1, 11)), self.cfg)

    def test_config_block_count_mismatch_is_refused(self):
        cfgp = self.tdir / "config.json"
        data = json.loads(cfgp.read_text(encoding="utf-8"))
        data["num_single_layers"] = 19
        cfgp.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(WrongCheckpointError):
            build_compact_transformer(self.tdir, self.tmp / "c7" / "transformer", [5], self.cfg)

    def test_verify_detects_wrong_base_and_tampering(self):
        dst = self.tmp / "c8" / "transformer"
        prov = build_compact_transformer(self.tdir, dst, [5], self.cfg)
        with self.assertRaises(WrongCheckpointError):
            verify_compact_transformer(dst, expect_base_sha={"diffusion_pytorch_model.safetensors": "0" * 64})
        p = dst / "diffusion_pytorch_model.safetensors"
        blob = bytearray(p.read_bytes())
        blob[-1] ^= 0xFF
        p.write_bytes(bytes(blob))
        with self.assertRaises(WrongCheckpointError):
            verify_compact_transformer(dst)
        self.assertEqual(prov["stack"], STACK)

    def test_model_root_links_siblings_and_rollback_is_described(self):
        root = self.tmp / "candidate_models"
        prov = build_compact_model_root(self.tmp / "FLUX.2-klein-4B", root / "FLUX.2-klein-4B",
                                        [6, 11], self.cfg)
        self.assertEqual(sorted(prov["sibling_components"]), ["scheduler", "text_encoder", "tokenizer", "vae"])
        for comp in ("scheduler", "vae"):
            self.assertTrue((root / "FLUX.2-klein-4B" / comp).exists())
        rb = rollback_instructions(root / "FLUX.2-klein-4B")
        self.assertFalse(rb["base_was_written"])
        self.assertTrue(rb["steps"])
        self.assertEqual(file_sha256(self.src_file), self.src_sha)


# --------------------------------------------------------------------------
# image metrics
# --------------------------------------------------------------------------
class TestImageMetrics(unittest.TestCase):
    def test_identical(self):
        img = np.zeros((20, 30, 3), dtype=np.uint8)
        m = compare(img, img)
        self.assertEqual(m["rmse_full"], 0.0)
        self.assertTrue(m["identical"])
        self.assertAlmostEqual(m["gradient_structure_corr"], 1.0, places=6)

    def test_regions_are_separated(self):
        a = np.zeros((40, 40, 3), dtype=np.uint8)
        b = a.copy()
        mask = torso_mask(40, 40)
        b[mask] = 200
        m = compare(a, b)
        self.assertGreater(m["rmse_garment_band"], 100)
        self.assertEqual(m["rmse_background"], 0.0)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            compare(np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8))


# --------------------------------------------------------------------------
# miniature torch model for the measurement path
# --------------------------------------------------------------------------
H, W = 24, 32
# Blocks 0 and 19 are protected; these five are the quiet ones the selector
# should find, the rest are loud enough to be excluded by the seed reference.
QUIET = {4: 0.5, 7: 0.6, 11: 0.7, 14: 0.8, 17: 0.9}


def _patterns(n):
    y, x = np.mgrid[0:H, 0:W]
    return [np.sin(x * (i + 1) / 7.0 + y / (i + 2.0)).astype(np.float32) for i in range(n)]


if HAVE_TORCH:
    class FakeBlock(nn.Module):
        def __init__(self, strength, pattern):
            super().__init__()
            self.strength = float(strength)
            self.register_buffer("pattern", torch.from_numpy(pattern).reshape(1, H * W, 1).repeat(1, 1, 3))

        def forward(self, hidden_states):
            return hidden_states + self.strength * self.pattern

    class FakeTransformer(nn.Module):
        def __init__(self, n=20):
            super().__init__()
            pats = _patterns(n)
            self.single_transformer_blocks = nn.ModuleList(
                [FakeBlock(QUIET.get(i, 40.0 if i in (0, n - 1) else 6.0 + i * 0.1), pats[i]) for i in range(n)])

        def forward(self, h):
            for block in self.single_transformer_blocks:
                h = block(hidden_states=h)
            return h


class FakeBench:
    """Stand-in for experiments.lower_gpu.bench_runner."""

    TRYON_PROMPT = "try on"
    PROMPT_SWITCH_SET = ("try on", "second", "third")

    @staticmethod
    def load_garment(path, res):
        return {"garment": str(path), "res": dict(res)}

    @staticmethod
    def load_person(path, size):
        return {"person": str(path), "size": dict(size)}

    @staticmethod
    def _generate(inference, frame):
        return inference.render(frame), 0.012

    @staticmethod
    def _save_png(path, frame):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(Path(path).with_suffix(".npy"), np.asarray(frame))
        Path(path).write_bytes(b"\x89PNG-fake")


class FakeInference:
    dtype = "torch.bfloat16"

    def __init__(self):
        self.transformer = FakeTransformer()
        self.config = {"reference_image_resolution": {"width": 512, "height": 512}, "interpolation_exp": 2}
        self.resolution = {"width": W, "height": H}
        self.process_state = {"seed": 52, "steps": 2}
        self.reference_image = None
        self.previous_frame = None
        self.prompt = None

    def update_prompt_embeds(self, prompt):
        self.prompt = prompt

    def render(self, frame):
        seed = int(self.process_state["seed"])
        tag = abs(hash(frame["person"])) % 97
        rng = np.random.default_rng(seed * 1000 + tag)
        noise = rng.normal(0, 2.0, (1, H * W, 3)).astype(np.float32)
        h = torch.from_numpy(noise)
        with torch.no_grad():
            h = self.transformer(h)
        img = h.numpy().reshape(H, W, 3) + 128.0
        return np.clip(img, 0, 255).astype(np.uint8)


def fake_fixtures():
    def pairs(prefix, n):
        return [{"label": f"{prefix}{i}", "person": f"p{i}.png", "garment": f"g{i}.png",
                 "person_path": Path(f"/fx/people/p{i}.png"), "garment_path": Path(f"/fx/garments/g{i}.png"),
                 "person_sha256": "a" * 64, "garment_sha256": "b" * 64, "split": prefix, "covers": []}
                for i in range(n)]
    return {"root": "/fx", "known_gap": "synthetic", "calibration": pairs("cal", 3), "validation": pairs("val", 2)}


@unittest.skipUnless(HAVE_TORCH, "torch is required for the measurement-path tests")
class TestSensitivity(unittest.TestCase):
    def test_bypass_restores_exactly(self):
        from .sensitivity import bypass_blocks
        t = FakeTransformer()
        original = t.single_transformer_blocks
        with bypass_blocks(t, STACK, [3, 5]) as kept:
            self.assertEqual(len(kept), 18)
            self.assertIs(t.single_transformer_blocks, kept)
        self.assertIs(t.single_transformer_blocks, original)
        self.assertEqual(len(t.single_transformer_blocks), 20)

    def test_bypass_restores_after_exception_and_refuses_bad_input(self):
        from .sensitivity import bypass_blocks
        t = FakeTransformer()
        original = t.single_transformer_blocks
        with self.assertRaises(RuntimeError):
            with bypass_blocks(t, STACK, [2]):
                raise RuntimeError("boom")
        self.assertIs(t.single_transformer_blocks, original)
        with self.assertRaises(DepthEditError):
            with bypass_blocks(t, STACK, [99]):
                pass
        with self.assertRaises(DepthEditError):
            with bypass_blocks(t, STACK, list(range(20))):
                pass
        with self.assertRaises(DepthEditError):
            with bypass_blocks(t, "no_such_stack", [1]):
                pass

    def test_nested_bypass_refused(self):
        from .sensitivity import bypass_blocks
        t = FakeTransformer()
        with bypass_blocks(t, STACK, [2]):
            with self.assertRaises(DepthEditError):
                with bypass_blocks(t, STACK, [3]):
                    pass

    def test_residual_contributions_track_block_strength(self):
        from .sensitivity import measure_residual_contributions
        inf = FakeInference()
        frame = FakeBench.load_person("p0.png", {"width": W, "height": H})
        res = measure_residual_contributions(inf.transformer, STACK, lambda: inf.render(frame), samples=1)
        self.assertEqual(len(res), 20)
        self.assertTrue(all(v["calls"] == 1 for v in res.values()))
        self.assertLess(res[4]["residual_norm_ratio"], res[2]["residual_norm_ratio"])
        self.assertIsNotNone(res[0]["residual_cosine"])
        # hooks must be removed again
        self.assertEqual(len(inf.transformer.single_transformer_blocks[0]._forward_hooks), 0)

    def test_seed_reference_and_leave_one_out(self):
        from .depth_runner import make_generator
        from .sensitivity import leave_one_out_images, seed_variation_reference, to_sensitivities
        inf = FakeInference()
        gen = make_generator(inf, FakeBench)
        pairs = fake_fixtures()["calibration"]
        ref = seed_variation_reference(gen, pairs, 52, 53)
        self.assertGreater(ref["reference_delta"], 0)
        loo = leave_one_out_images(inf.transformer, STACK, gen, pairs, [4, 2], 52)
        quiet = loo["per_block"][4]["aggregate"]["mean_rmse_full"]
        loud = loo["per_block"][2]["aggregate"]["mean_rmse_full"]
        self.assertLess(quiet, loud)
        self.assertLess(quiet, ref["reference_delta"])
        self.assertGreater(loud, ref["reference_delta"])
        sens = to_sensitivities({4: {"residual_norm_ratio": 0.1, "residual_cosine": 0.99, "calls": 1}}, loo)
        self.assertEqual({s.index for s in sens}, {2, 4})


@unittest.skipUnless(HAVE_TORCH, "torch is required for the orchestration tests")
class TestPhases(TempCase):
    def _cfg(self, **kw):
        return DepthExperimentConfig(**kw)

    def _measure(self, out, **cfgkw):
        from .depth_runner import phase_measure
        cfg = self._cfg(**cfgkw)
        make_transformer_dir(self.tmp)  # the storage projection reads these headers
        return cfg, phase_measure(cfg, out, str(self.tmp), fixtures=fake_fixtures(),
                                  inference_factory=lambda *a, **k: FakeInference(),
                                  bench=FakeBench, log=lambda *a: None)

    def test_candidate_below_storage_target_stops_before_build(self):
        from .depth_runner import phase_build
        cfg, d = self._measure(self.tmp / "small", acceptance=AcceptanceConfig(min_storage_reduction=0.30,
                                                                              stretch_storage_reduction=0.30))
        # the same 5 quiet blocks pass screening, but 5/20 synthetic blocks is < 30 % of storage
        self.assertEqual(d["best_passing_blocks"], sorted(QUIET))
        self.assertEqual(d["outcome"], "below_storage_target")
        self.assertEqual(d["selected_blocks"], [])
        self.assertEqual(d["projected_storage"]["source"], "checkpoint_header")
        self.assertLess(d["projected_storage"]["reduction"], 0.30)
        with self.assertRaises(DepthEditError):
            phase_build(cfg, self.tmp / "small" / "decision.json", self.tmp / "b_small", str(self.tmp),
                        log=lambda *a: None)

    def test_build_rechecks_storage_target_independently(self):
        from .depth_runner import phase_build
        cfg, d = self._measure(self.tmp / "m5")
        data = json.loads((self.tmp / "m5" / "decision.json").read_text(encoding="utf-8"))
        data["selected_blocks"] = [4]  # hand-edited: one block is ~5 % of this synthetic checkpoint
        (self.tmp / "edited.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(DepthEditError):
            phase_build(cfg, self.tmp / "edited.json", self.tmp / "b_edit", str(self.tmp), log=lambda *a: None)

    def test_unverifiable_storage_is_refused(self):
        from .depth_runner import phase_measure
        cfg = self._cfg()
        d = phase_measure(cfg, self.tmp / "nostore", "/no/such/models", fixtures=fake_fixtures(),
                          inference_factory=lambda *a, **k: FakeInference(), bench=FakeBench, log=lambda *a: None)
        self.assertEqual(d["outcome"], "storage_not_verifiable")
        self.assertEqual(d["selected_blocks"], [])

    def test_measure_selects_the_quiet_blocks(self):
        out = self.tmp / "measure"
        cfg, d = self._measure(out)
        self.assertEqual(d["outcome"], "candidate_selected")
        self.assertEqual(d["block_count"], 20)
        self.assertEqual(d["protected_blocks"], [0, 19])
        self.assertEqual(d["selected_blocks"], sorted(QUIET))
        self.assertEqual(d["selected_k"], 5)
        self.assertTrue((out / "decision.json").is_file())
        self.assertGreater(d["seed_variation_reference"]["reference_delta"], 0)
        # residual statistics cover every block; leave-one-out only the candidates
        self.assertEqual(len(d["sensitivities"]), 20)
        self.assertEqual(len(d["residual_contributions"]), 20)
        self.assertEqual(len(d["leave_one_out"]), 18)
        # the staircase must show where it stopped
        self.assertEqual(d["staircase"][-1]["status"], "not_proposable")

    def test_measure_reports_no_candidate_when_nothing_is_quiet(self):
        from .depth_runner import phase_measure

        class LoudInference(FakeInference):
            def __init__(self):
                super().__init__()
                for b in self.transformer.single_transformer_blocks:
                    b.strength = 40.0
        cfg = self._cfg()
        d = phase_measure(cfg, self.tmp / "loud", "/models", fixtures=fake_fixtures(),
                          inference_factory=lambda *a, **k: LoudInference(),
                          bench=FakeBench, log=lambda *a: None)
        self.assertEqual(d["outcome"], "no_candidate_passed_screening")
        self.assertEqual(d["selected_blocks"], [])

    def test_output_outside_v3_is_refused(self):
        from .depth_runner import phase_measure
        with self.assertRaises(ValueError):
            phase_measure(self._cfg(), Path(tempfile.gettempdir()) / "escape", "/models",
                          fixtures=fake_fixtures(), inference_factory=lambda *a, **k: FakeInference(),
                          bench=FakeBench, log=lambda *a: None)

    def test_build_refuses_mismatched_or_empty_decision(self):
        from .depth_runner import phase_build
        cfg, d = self._measure(self.tmp / "m2")
        dec = self.tmp / "m2" / "decision.json"
        data = json.loads(dec.read_text(encoding="utf-8"))
        data["config_fingerprint"] = "0" * 64
        (self.tmp / "bad.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(DepthEditError):
            phase_build(cfg, self.tmp / "bad.json", self.tmp / "b1", str(self.tmp), log=lambda *a: None)
        data["config_fingerprint"] = cfg.fingerprint()
        data["selected_blocks"] = []
        data["outcome"] = "no_candidate_passed_screening"
        (self.tmp / "empty.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(DepthEditError):
            phase_build(cfg, self.tmp / "empty.json", self.tmp / "b2", str(self.tmp), log=lambda *a: None)

    def test_measure_then_build_produces_a_smaller_checkpoint(self):
        make_transformer_dir(self.tmp)
        cfg, d = self._measure(self.tmp / "m3")
        from .depth_runner import phase_build
        r = phase_build(cfg, self.tmp / "m3" / "decision.json", self.tmp / "b3", str(self.tmp),
                        log=lambda *a: None)
        self.assertEqual(r["removed_blocks"], sorted(QUIET))
        self.assertTrue(r["verification"]["ok"])
        self.assertEqual(r["verification"]["blocks"], 15)
        self.assertFalse(r["base_checkpoint_written"])
        root = Path(r["candidate_models_root"]) / "FLUX.2-klein-4B" / "transformer"
        self.assertLess((root / "diffusion_pytorch_model.safetensors").stat().st_size,
                        (self.tmp / "FLUX.2-klein-4B" / "transformer" / "diffusion_pytorch_model.safetensors").stat().st_size)

    def test_bench_writes_a_complete_report(self):
        from .depth_runner import phase_bench
        make_transformer_dir(self.tmp)
        cfg = self._cfg(steady_frames=4)
        rep = phase_bench(cfg, "baseline", self.tmp / "bench", str(self.tmp), fixtures=fake_fixtures(),
                          inference_factory=lambda *a, **k: FakeInference(), bench=FakeBench, log=lambda *a: None)
        self.assertEqual(rep["phase"], "bench")
        self.assertEqual(len(rep["pairs"]), 2)
        self.assertEqual(rep["checkpoint"]["single_blocks"], 20)
        self.assertGreater(rep["fps"]["generated_fps_median"], 0)
        self.assertEqual(len(rep["prompt_switch_ms"]), 3)
        self.assertIn("load_and_compile_peak", rep["memory_peaks"])
        # the baseline measures its own seed band on the VALIDATION pairs
        sv = rep["seed_variation_validation"]
        self.assertEqual(sv["split"], "validation")
        self.assertEqual(set(sv["per_pair"]), {"val0", "val1"})
        self.assertGreater(sv["aggregate"]["mean_rmse_full"], 0)
        cand = phase_bench(DepthExperimentConfig(mode="depth_prune_candidate", steady_frames=4), "candidate",
                           self.tmp / "bench_c", str(self.tmp), fixtures=fake_fixtures(),
                           inference_factory=lambda *a, **k: FakeInference(), bench=FakeBench, log=lambda *a: None)
        self.assertIsNone(cand["seed_variation_validation"])


# --------------------------------------------------------------------------
# paired report
# --------------------------------------------------------------------------
def bench_stub(label, *, blocks, params, byts, fps, alloc, pngs):
    return {
        "experiment_id": "v3-depth-prune-single-blocks", "phase": "bench", "label": label,
        "fluxrt_revision": FLUXRT_REVISION,
        "config_identity": {"mode": "baseline", "fixed_quality": {"steps": 2}, "seed": 52,
                            "fixture_hashes": {"val0": {"person": "a", "garment": "b"}},
                            "device": "NVIDIA H100", "precision": "torch.bfloat16"},
        "checkpoint": {"params": params, "serialized_bytes": byts, "single_blocks": blocks,
                       "config": {"_v3_removed_blocks": [] if label == "baseline" else [4, 7, 11, 14, 17]}},
        "load": {"load_and_compile_seconds": 100.0},
        "memory_peaks": {"load_and_compile_peak": {"max_allocated_mib": alloc},
                         "overall": {"max_allocated_mib": alloc, "max_reserved_mib": alloc + 100}},
        "prompt_switch_ms": [10.0],
        "pairs": [{"pair": k, "png": str(v), "output_sha256": "c" * 64} for k, v in pngs.items()],
        "fps": {"generated_fps_median": fps, "generated_frame_ms_p50": 1000 / fps,
                "generated_frame_ms_p95": 1100 / fps},
    }


class TestDepthReport(TempCase):
    def _pngs(self, name, arrays):
        out = {}
        for label, arr in arrays.items():
            p = self.tmp / name / f"{label}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p.with_suffix(".npy"), arr)
            p.write_bytes(b"x")
            out[label] = p
        return out

    def _loader(self):
        return lambda path: np.load(Path(path).with_suffix(".npy"))

    def test_accepts_when_every_criterion_passes(self):
        from .depth_report import paired_depth_report
        rng = np.random.default_rng(1)
        base_img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        cand_img = np.clip(base_img.astype(int) + rng.integers(-1, 2, base_img.shape), 0, 255).astype(np.uint8)
        b = bench_stub("baseline", blocks=20, params=3_875_544_576, byts=7_751_089_152, fps=27.0,
                       alloc=16_000, pngs=self._pngs("b", {"val0": base_img}))
        c = bench_stub("candidate", blocks=15, params=3_262_126_336, byts=6_524_252_672, fps=30.0,
                       alloc=14_800, pngs=self._pngs("c", {"val0": cand_img}))
        decision = {"selected_blocks": [4, 7, 11, 14, 17], "seed_variation_reference": {"aggregate": {
            "mean_rmse_full": 20.0, "mean_rmse_garment_band": 20.0, "mean_rmse_background": 20.0}}}
        rep = paired_depth_report(b, c, DepthExperimentConfig(), decision=decision, image_loader=self._loader())
        self.assertEqual(rep["seed_reference_source"], "measure_calibration_pairs")
        self.assertTrue(rep["decision"]["accept_pending_human_review"])
        self.assertEqual(rep["decision"]["failed_checks"], [])
        self.assertTrue(rep["decision"]["human_gallery_review_required"])
        self.assertEqual(rep["decision"]["human_review_status"], "not_done")
        self.assertGreater(rep["storage"]["serialized_bytes"]["reduction"], 0.15)
        self.assertLess(rep["speed"]["generated_fps_median"]["regression"], 0)

    def test_rejects_on_fidelity_and_on_slowdown(self):
        from .depth_report import paired_depth_report
        rng = np.random.default_rng(2)
        base_img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        far_img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        b = bench_stub("baseline", blocks=20, params=3_875_544_576, byts=7_751_089_152, fps=27.0,
                       alloc=16_000, pngs=self._pngs("b2", {"val0": base_img}))
        c = bench_stub("candidate", blocks=15, params=3_262_126_336, byts=6_524_252_672, fps=24.0,
                       alloc=15_900, pngs=self._pngs("c2", {"val0": far_img}))
        decision = {"selected_blocks": [4, 7, 11, 14, 17], "seed_variation_reference": {"aggregate": {
            "mean_rmse_full": 1.0, "mean_rmse_garment_band": 1.0, "mean_rmse_background": 1.0}}}
        rep = paired_depth_report(b, c, DepthExperimentConfig(), decision=decision, image_loader=self._loader())
        self.assertFalse(rep["decision"]["accept_pending_human_review"])
        for expected in ("generated_fps_not_worse", "peak_vram_reduction", "full_frame_within_seed_band"):
            self.assertIn(expected, rep["decision"]["failed_checks"])

    def test_requires_decision_and_prefers_validation_seed_band(self):
        from .depth_report import IncomparableReportsError, paired_depth_report
        rng = np.random.default_rng(3)
        base_img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        cand_img = np.clip(base_img.astype(int) + rng.integers(-1, 2, base_img.shape), 0, 255).astype(np.uint8)
        b = bench_stub("baseline", blocks=20, params=3_875_544_576, byts=7_751_089_152, fps=27.0,
                       alloc=16_000, pngs=self._pngs("b4", {"val0": base_img}))
        c = bench_stub("candidate", blocks=15, params=3_262_126_336, byts=6_524_252_672, fps=30.0,
                       alloc=14_800, pngs=self._pngs("c4", {"val0": cand_img}))
        cfg = DepthExperimentConfig()
        with self.assertRaises(IncomparableReportsError):  # the CLI bug: no decision passed
            paired_depth_report(b, c, cfg, image_loader=self._loader())
        with self.assertRaises(IncomparableReportsError):  # decision without any seed band
            paired_depth_report(b, c, cfg, decision={"selected_blocks": [4, 7, 11, 14, 17]},
                                image_loader=self._loader())
        with self.assertRaises(IncomparableReportsError):  # decision for a different block set
            paired_depth_report(b, c, cfg, decision={"selected_blocks": [2, 3], "seed_variation_reference": {
                "aggregate": {"mean_rmse_full": 5.0}}}, image_loader=self._loader())
        b["seed_variation_validation"] = {"aggregate": {"mean_rmse_full": 9.0, "mean_rmse_garment_band": 9.0,
                                                        "mean_rmse_background": 9.0}}
        rep = paired_depth_report(b, c, cfg, decision={"selected_blocks": [4, 7, 11, 14, 17]},
                                  image_loader=self._loader())
        self.assertEqual(rep["seed_reference_source"], "baseline_bench_validation_pairs")
        self.assertEqual(rep["acceptance_checks"]["full_frame_within_seed_band"]["seed_reference"], 9.0)

    def test_report_cli_requires_decision(self):
        from .depth_runner import main
        with self.assertRaises(SystemExit):
            main(["report", "--output", str(self.tmp / "r"), "--baseline", "b.json", "--candidate", "c.json"])

    def test_fails_closed_on_incomparable_runs(self):
        from .depth_report import IncomparableReportsError, paired_depth_report
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        b = bench_stub("baseline", blocks=20, params=10, byts=100, fps=10.0, alloc=100,
                       pngs=self._pngs("b3", {"val0": img}))
        c = bench_stub("candidate", blocks=15, params=8, byts=80, fps=11.0, alloc=90,
                       pngs=self._pngs("c3", {"val0": img}))
        cfg = DepthExperimentConfig()
        same_blocks = json.loads(json.dumps(c))
        same_blocks["checkpoint"]["single_blocks"] = 20
        with self.assertRaises(IncomparableReportsError):
            paired_depth_report(b, same_blocks, cfg, image_loader=self._loader())
        other_seed = json.loads(json.dumps(c))
        other_seed["config_identity"]["seed"] = 99
        with self.assertRaises(IncomparableReportsError):
            paired_depth_report(b, other_seed, cfg, image_loader=self._loader())
        other_rev = json.loads(json.dumps(c))
        other_rev["fluxrt_revision"] = "deadbeef"
        with self.assertRaises(IncomparableReportsError):
            paired_depth_report(b, other_rev, cfg, image_loader=self._loader())
        missing_fps = json.loads(json.dumps(c))
        missing_fps["fps"]["generated_fps_median"] = None
        with self.assertRaises(IncomparableReportsError):
            paired_depth_report(b, missing_fps, cfg, image_loader=self._loader())


# --------------------------------------------------------------------------
# fixtures + launch wiring
# --------------------------------------------------------------------------
class TestFixturesAndWiring(unittest.TestCase):
    def test_fixture_manifest_resolves_and_splits_are_disjoint(self):
        from .depth_runner import load_fixtures
        cfg = DepthExperimentConfig.read(HERE / "depth_experiment.json")
        fx = load_fixtures(HERE / cfg.fixtures_manifest)
        self.assertGreaterEqual(len(fx["calibration"]), 4)
        self.assertGreaterEqual(len(fx["validation"]), 6)
        self.assertEqual(set(), {p["label"] for p in fx["calibration"]} & {p["label"] for p in fx["validation"]})
        for p in fx["calibration"] + fx["validation"]:
            self.assertTrue(p["person_path"].is_file())
            self.assertTrue(p["garment_path"].is_file())
            self.assertEqual(len(p["person_sha256"]), 64)
        covers = " ".join(c for p in fx["validation"] for c in p["covers"]).lower()
        for needed in ("women", "men", "print", "stripe", "open", "background"):
            self.assertIn(needed, covers)
        self.assertIn("male", (fx["known_gap"] or "").lower())

    def test_depth_remote_commands_are_ordered_and_scoped(self):
        from .cloud_adapter import DEPTH_STAGE, REMOTE_RESULTS, recipe_for, remote_commands, validate_recipe_locally
        plan = {"stage": DEPTH_STAGE, "run_id": "d-001"}
        cmds = remote_commands(plan)
        self.assertEqual([c[3] for c in cmds], ["measure", "build", "bench", "bench", "report"])
        self.assertTrue(all(REMOTE_RESULTS in " ".join(c) for c in cmds))
        self.assertIn("--label", cmds[3])
        self.assertEqual(cmds[3][cmds[3].index("--label") + 1], "candidate")
        cand_root = cmds[3][cmds[3].index("--models-root") + 1]
        self.assertTrue(cand_root.startswith(REMOTE_RESULTS))
        self.assertEqual(cmds[2][cmds[2].index("--models-root") + 1], "/models")
        self.assertIn("--decision", cmds[4])
        self.assertTrue(cmds[4][cmds[4].index("--decision") + 1].endswith("measure/decision.json"))
        recipe = recipe_for(DEPTH_STAGE)
        self.assertEqual(recipe["name"], "v3-gpu-runtime")
        self.assertEqual(validate_recipe_locally(recipe), [])
        self.assertTrue(any(dst.endswith("bench_fixtures_depth") for _, dst in recipe["local_dirs"]))

    def test_operator_plan_for_the_depth_stage(self):
        from .cloud_adapter import DEPTH_STAGE
        from .operator import dry_run, plan
        p = plan(DEPTH_STAGE, run_id="d-001", workspace="gamingsamarth", region="ap-south", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=5400)
        self.assertEqual(p.app_name, "fynd-tryon-v3-depth-d-001")
        self.assertGreater(p.est_compute_usd, 0)
        self.assertGreater(p.allowance_usd, p.est_compute_usd)
        self.assertIn("app stop", p.shutdown)
        self.assertEqual(dry_run(p)["recipe_missing_local_paths"], [])
        self.assertFalse(dry_run(p)["cloud_called"])
        with self.assertRaises(ValueError):
            plan(DEPTH_STAGE, run_id="d-002", workspace="gamingsamarth", region="ap-south", gpu=None,
                 cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=5400)
        with self.assertRaises(ValueError):
            plan(DEPTH_STAGE, run_id="d-003", workspace="gamingsamarth", region="ap-south", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=5400, deadline_s=900)

    def test_operator_run_is_refused_without_a_fresh_approval(self):
        from .cloud_adapter import DEPTH_STAGE
        from .operator import plan, run_plan
        p = plan(DEPTH_STAGE, run_id="d-004", workspace="gamingsamarth", region="ap-south", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=5400)

        class Boom:
            def __getattr__(self, name):
                raise AssertionError(f"cloud API touched ({name}) without approval")
        self.assertTrue(run_plan(p, Boom(), approved_cost=0.0)["refused"])
        self.assertTrue(run_plan(p, Boom(), approved_cost=None)["refused"])

    def test_imports_do_not_touch_modal_diffusers_or_cuda(self):
        """Run in a clean subprocess: importing the package must stay inert.

        Doing this in-process would re-import the modules and give the test
        file a second copy of every exception class, so a subprocess it is.
        """
        import subprocess
        import sys
        code = (
            "import sys;"
            "mods=['depth','depth_config','depth_report','depth_runner','depth_manage',"
            "'image_metrics','safetensors_io','sensitivity'];"
            "__import__('importlib');"
            "[__import__('experiments.weight_space_v3.'+m) for m in mods];"
            "bad=[m for m in ('modal','diffusers','fluxrt') if m in sys.modules];"
            "print('LOADED:'+','.join(bad))"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(HERE.parents[1]),
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LOADED:\n", proc.stdout.replace("\r\n", "\n"))


if __name__ == "__main__":
    unittest.main()
