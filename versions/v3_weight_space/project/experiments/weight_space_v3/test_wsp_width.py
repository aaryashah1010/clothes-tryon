"""CPU tests for V3 experiment 3 (WSP SwiGLU width edit).

Three tiers:
1. numpy only: config, exact mlp_ratio arithmetic on the REAL model dims,
   spec validation, checkpoint builder (bit-exact BF16 slicing), host
   protocol, paired report, fixtures, launch wiring, import inertness.
2. torch + diffusers: the REAL pinned FluxRT ``Flux2Transformer2DModel``
   class at toy size (vendored file, hash-checked): structural edit ==
   channel-zeroing reference, exact restore, narrow checkpoint loads with
   ``from_pretrained`` and reproduces the in-memory edit, channel statistics
   and the exact layer-local error, and the full interactive session.
   Skipped where diffusers is not installed (run in ``.venv-v3-flux``).

What these prove: the mechanics are correct on the real class and layout.
What they cannot prove: anything about FLUX.2-klein-4B's real weights,
garment fidelity, memory or speed. No GPU, network, Modal or real weights.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import FLUXRT_REVISION
from .safetensors_io import collect_sources, read_tensor_raw
from .wsp_config import (BASE_MLP_HIDDEN, MODEL_DIM, SessionBudget, WidthLimits, WspAcceptance,
                         WspExperimentConfig)
from .wsp_width import (AlreadyBuiltError, WidthEditError, WidthEditSpec, WrongCheckpointError,
                        build_width_model_root, build_width_transformer, header_inventory, in_rows,
                        keep_channels, mlp_layout, out_cols, ratio_for_hidden, rollback_instructions,
                        smallest_hidden_for_target, verify_width_transformer, width_arithmetic)

HERE = Path(__file__).resolve().parent
SCRATCH = HERE / "artifacts" / "test_scratch"
VENDOR = HERE / "_test_vendor" / "transformer_flux2.py"
VENDOR_SHA = "5a59d401614a4d38c1d990123e049bf6798e0389f63d17bf829ba49fc46c4fad"
REAL_TOTAL_PARAMS = 3_875_544_576  # Stage-1 inventory of the real transformer

try:
    import torch
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False
try:
    import diffusers  # noqa: F401
    HAVE_DIFFUSERS = HAVE_TORCH
except Exception:  # pragma: no cover
    HAVE_DIFFUSERS = False


class TempCase(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="v3wsp_", dir=SCRATCH))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# tiny checkpoint with the real FLUX.2 tensor layout (numpy only)
# --------------------------------------------------------------------------
TINY = {"num_attention_heads": 2, "attention_head_dim": 8, "num_layers": 1, "num_single_layers": 2, "mlp_ratio": 3.0}
TD, TH = 16, 48  # dim, hidden


def write_st(path: Path, arrays: dict, dtype_name: str):
    header, off = {}, 0
    for name, arr in arrays.items():
        header[name] = {"dtype": dtype_name, "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        off += arr.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob))); f.write(blob)
        for arr in arrays.values():
            f.write(np.ascontiguousarray(arr).tobytes())


def tiny_arrays(raw_dtype=np.uint16, seed=0):
    rng = np.random.default_rng(seed)

    def r(*shape):
        return rng.integers(0, 60000, size=shape).astype(raw_dtype)
    a = {"x_embedder.weight": r(TD, 8)}
    for tag in ("ff", "ff_context"):
        a[f"transformer_blocks.0.{tag}.linear_in.weight"] = r(2 * TH, TD)
        a[f"transformer_blocks.0.{tag}.linear_out.weight"] = r(TD, TH)
    a["transformer_blocks.0.attn.to_q.weight"] = r(TD, TD)
    for i in range(2):
        a[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"] = r(3 * TD + 2 * TH, TD)
        a[f"single_transformer_blocks.{i}.attn.to_out.weight"] = r(TD, TD + TH)
        a[f"single_transformer_blocks.{i}.attn.norm_q.weight"] = r(8)
    a["proj_out.weight"] = r(8, TD)
    return a


def make_tiny_dir(root: Path, raw_dtype=np.uint16, dtype_name="BF16") -> Path:
    tdir = root / "FLUX.2-klein-4B" / "transformer"
    write_st(tdir / "diffusion_pytorch_model.safetensors", tiny_arrays(raw_dtype), dtype_name)
    (tdir / "config.json").write_text(json.dumps({"_class_name": "Flux2Transformer2DModel", **TINY}), encoding="utf-8")
    for comp in ("scheduler", "text_encoder", "tokenizer", "vae"):
        (root / "FLUX.2-klein-4B" / comp).mkdir(parents=True, exist_ok=True)
        (root / "FLUX.2-klein-4B" / comp / "config.json").write_text("{}", encoding="utf-8")
    return tdir


TINY_IDS = ["double.0.img", "double.0.txt", "single.0", "single.1"]
TINY_LIMITS = WidthLimits(align=12, max_drop_fraction=0.40)


def tiny_spec(drop_n=12, spec_id="t1", first=0, **kw):
    return WidthEditSpec(spec_id=spec_id, hidden_after=TH - drop_n,
                         drop={m: list(range(first, first + drop_n)) for m in TINY_IDS},
                         hypothesis=kw.get("hypothesis", "planted channels are removable"),
                         rationale=kw.get("rationale", "test"))


# --------------------------------------------------------------------------
# 1. config + arithmetic on the real dimensions
# --------------------------------------------------------------------------
class TestConfig(unittest.TestCase):
    def test_shipped_config_equals_registered_defaults(self):
        cfg = WspExperimentConfig.read(HERE / "wsp_experiment.json")
        self.assertEqual(cfg, WspExperimentConfig())
        self.assertEqual(cfg.mode, "baseline")
        self.assertTrue(cfg.acceptance.require_human_review)
        self.assertEqual(cfg.identity()["fluxrt_revision"], FLUXRT_REVISION)

    def test_protocol_fingerprint_ignores_mode_only(self):
        a = WspExperimentConfig()
        self.assertEqual(a.protocol_fingerprint(), a.with_mode("wsp_candidate").protocol_fingerprint())
        self.assertNotEqual(a.fingerprint(), a.with_mode("wsp_candidate").fingerprint())
        b = WspExperimentConfig(acceptance=WspAcceptance(min_storage_reduction=0.10))
        self.assertNotEqual(a.protocol_fingerprint(), b.protocol_fingerprint())

    def test_rejections(self):
        bad = [lambda: WidthLimits(align=64), lambda: WidthLimits(max_drop_fraction=0.9),
               lambda: SessionBudget(max_image_evaluations=0), lambda: SessionBudget(pause_timeout_s=5),
               lambda: WspAcceptance(require_human_review=False), lambda: WspAcceptance(min_storage_reduction=0.0),
               lambda: WspExperimentConfig(mode="nope"), lambda: WspExperimentConfig(seed=1, seed_reference=1)]
        for make in bad:
            with self.assertRaises(ValueError):
                make()

    def test_read_refuses_quality_knobs_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as d:
            for extra in ({"steps": 4}, {"jpeg_quality": 80}, {"surprise": 1}):
                p = Path(d) / "c.json"
                p.write_text(json.dumps(extra), encoding="utf-8")
                with self.assertRaises(ValueError):
                    WspExperimentConfig.read(p)

    def test_every_aligned_width_is_exactly_loadable(self):
        h = BASE_MLP_HIDDEN - 192
        while h >= int(BASE_MLP_HIDDEN * 0.6):
            r = ratio_for_hidden(MODEL_DIM, h)
            self.assertEqual(int(MODEL_DIM * r), h)
            h -= 192

    def test_real_model_arithmetic(self):
        a = width_arithmetic(30, MODEL_DIM, BASE_MLP_HIDDEN, 8448, REAL_TOTAL_PARAMS)
        self.assertEqual(a["removed_params"], 30 * 768 * 9216)
        self.assertAlmostEqual(a["reduction"], 0.054789, places=5)
        h = smallest_hidden_for_target(BASE_MLP_HIDDEN, 30, MODEL_DIM, REAL_TOTAL_PARAMS, 0.15, 192)
        self.assertEqual(h, 7104)  # 2112 of 9216 channels (22.9 %) per MLP for the 15 % target
        self.assertGreaterEqual(width_arithmetic(30, MODEL_DIM, BASE_MLP_HIDDEN, h, REAL_TOTAL_PARAMS)["reduction"], 0.15)
        self.assertLess(width_arithmetic(30, MODEL_DIM, BASE_MLP_HIDDEN, h + 192, REAL_TOTAL_PARAMS)["reduction"], 0.15)


# --------------------------------------------------------------------------
# 1b. spec + builder (numpy)
# --------------------------------------------------------------------------
class TestSpec(unittest.TestCase):
    def test_validation(self):
        good = tiny_spec()
        good.validate(TINY_IDS, TH, TD, TINY_LIMITS)
        cases = [
            WidthEditSpec("x", 36, {m: list(range(12)) for m in TINY_IDS[:-1]}, "h", "r"),          # missing MLP
            WidthEditSpec("x", 36, {m: list(range(11)) for m in TINY_IDS}, "h", "r"),               # wrong count
            WidthEditSpec("x", 36, {m: [0] * 12 for m in TINY_IDS}, "h", "r"),                      # duplicates
            WidthEditSpec("x", 36, {m: list(range(40, 52)) for m in TINY_IDS}, "h", "r"),           # out of range
            WidthEditSpec("x", 30, {m: list(range(18)) for m in TINY_IDS}, "h", "r"),               # not aligned
            WidthEditSpec("x", 24, {m: list(range(24)) for m in TINY_IDS}, "h", "r"),               # over cap
            WidthEditSpec("x", 36, {m: list(range(12)) for m in TINY_IDS}, "", "r"),                # no hypothesis
            WidthEditSpec("x y", 36, {m: list(range(12)) for m in TINY_IDS}, "h", "r"),             # bad id
        ]
        for spec in cases:
            with self.assertRaises(WidthEditError):
                spec.validate(TINY_IDS, TH, TD, TINY_LIMITS)

    def test_digest_is_the_edit_not_the_prose(self):
        a, b = tiny_spec(hypothesis="one"), tiny_spec(hypothesis="two", spec_id="t2")
        self.assertEqual(a.digest(), b.digest())
        self.assertNotEqual(a.digest(), tiny_spec(first=1).digest())
        self.assertEqual(WidthEditSpec.from_dict(a.to_dict()).digest(), a.digest())

    def test_offsets_follow_the_pinned_layout(self):
        class S:  # single block
            in_row_offset, out_col_offset = 3 * TD, TD
        keep = keep_channels(TH, [0, 5])
        rows = in_rows(S, TH, keep)
        self.assertEqual(len(rows), 3 * TD + 2 * (TH - 2))
        self.assertNotIn(3 * TD + 0, rows); self.assertNotIn(3 * TD + TH + 5, rows)
        self.assertIn(3 * TD + 1, rows); self.assertIn(3 * TD + TH + 1, rows)
        cols = out_cols(S, keep)
        self.assertNotIn(TD + 5, cols); self.assertEqual(list(cols[:TD]), list(range(TD)))


class TestBuilder(TempCase):
    def test_layout_and_inventory(self):
        tdir = make_tiny_dir(self.tmp)
        inv = header_inventory(tdir)
        self.assertEqual([s["mlp_id"] for s in inv["layout"]["sites"]], TINY_IDS)
        self.assertEqual(inv["layout"]["hidden"], TH)

    def test_build_is_bit_exact_smaller_and_verifiable(self):
        tdir = make_tiny_dir(self.tmp)
        base_hash = hashlib.sha256((tdir / "diffusion_pytorch_model.safetensors").read_bytes()).hexdigest()
        spec = WidthEditSpec("t1", 36, {m: [1, 3, 5, 7, 9, 11, 20, 22, 30, 40, 41, 47] for m in TINY_IDS}, "h", "r")
        dst = self.tmp / "cand" / "FLUX.2-klein-4B"
        prov = build_width_model_root(tdir.parent, dst, spec, TINY_LIMITS)
        self.assertEqual(prov["mlp_ratio"]["candidate"], 36 / 16)
        v = verify_width_transformer(dst / "transformer", expect_spec_digest=spec.digest())
        self.assertTrue(v["ok"]); self.assertEqual(v["hidden"], 36)
        base = collect_sources([tdir / "diffusion_pytorch_model.safetensors"])
        cand = collect_sources([dst / "transformer" / "diffusion_pytorch_model.safetensors"])
        keep = keep_channels(TH, spec.drop["single.1"])
        name = "single_transformer_blocks.1.attn.to_qkv_mlp_proj.weight"
        b, c = read_tensor_raw(base[name]), read_tensor_raw(cand[name])
        self.assertTrue(np.array_equal(c[:3 * TD], b[:3 * TD]))                # q/k/v rows untouched
        self.assertTrue(np.array_equal(c[3 * TD:3 * TD + 36], b[3 * TD + keep]))  # gate rows
        self.assertTrue(np.array_equal(c[3 * TD + 36:], b[3 * TD + TH + keep]))   # up rows
        o = "single_transformer_blocks.1.attn.to_out.weight"
        self.assertTrue(np.array_equal(read_tensor_raw(cand[o]), read_tensor_raw(base[o])[:, np.r_[0:TD, TD + keep]]))
        d = "transformer_blocks.0.ff_context.linear_out.weight"
        self.assertTrue(np.array_equal(read_tensor_raw(cand[d]), read_tensor_raw(base[d])[:, keep]))
        u = "transformer_blocks.0.attn.to_q.weight"                              # untouched tensor
        self.assertTrue(np.array_equal(read_tensor_raw(cand[u]), read_tensor_raw(base[u])))
        self.assertEqual(cand[name].dtype, "BF16")
        self.assertEqual(hashlib.sha256((tdir / "diffusion_pytorch_model.safetensors").read_bytes()).hexdigest(),
                         base_hash)  # base never written
        self.assertLess(prov["params"]["candidate"], prov["params"]["base"])
        self.assertEqual(prov["params"]["base"] - prov["params"]["candidate"], 4 * 12 * 3 * TD)
        self.assertFalse(rollback_instructions(dst)["base_was_written"])
        self.assertEqual(prov["sibling_components"]["vae"] in ("symlink", "copied"), True)

    def test_guards(self):
        tdir = make_tiny_dir(self.tmp)
        spec = tiny_spec()
        dst = self.tmp / "c1"
        build_width_transformer(tdir, dst, spec, TINY_LIMITS)
        with self.assertRaises(AlreadyBuiltError):
            build_width_transformer(tdir, dst, spec, TINY_LIMITS)
        with self.assertRaises(WrongCheckpointError):          # derivative as source
            build_width_transformer(dst, self.tmp / "c2", spec, TINY_LIMITS)
        with self.assertRaises(WidthEditError):                # below declared storage target
            build_width_transformer(tdir, self.tmp / "c3", spec, TINY_LIMITS, min_storage_reduction=0.99)
        self.assertFalse(any((self.tmp / "c3").glob("*.safetensors")))
        with self.assertRaises(WrongCheckpointError):          # wrong base pinned
            verify_width_transformer(dst, expect_base_sha={"x": "y"})
        with open(dst / "diffusion_pytorch_model.safetensors", "r+b") as f:  # tamper
            f.seek(-2, 2); f.write(b"\x00\x01")
        with self.assertRaises(WrongCheckpointError):
            verify_width_transformer(dst)

    def test_unexpected_layout_or_bias_is_refused(self):
        tdir = make_tiny_dir(self.tmp)
        arrays = tiny_arrays()
        arrays["single_transformer_blocks.0.attn.to_out.bias"] = np.zeros(TD, dtype=np.uint16)
        bad = self.tmp / "bias" / "FLUX.2-klein-4B" / "transformer"
        write_st(bad / "diffusion_pytorch_model.safetensors", arrays, "BF16")
        shutil.copy(tdir / "config.json", bad / "config.json")
        with self.assertRaises(WrongCheckpointError):
            header_inventory(bad)
        cfg = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
        cfg["mlp_ratio"] = 2.0  # header shapes no longer agree with the config
        (tdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(WrongCheckpointError):
            header_inventory(tdir)


# --------------------------------------------------------------------------
# 1c. host protocol, report, fixtures, wiring (numpy)
# --------------------------------------------------------------------------
def fake_summary():
    return {"inventory": {"layout": {"dim": TD, "hidden": TH, "mlp_ratio": 3.0,
                                     "sites": [{"mlp_id": m, "in_name": "a", "out_name": "b", "in_row_offset": 0,
                                                "out_col_offset": 0} for m in TINY_IDS]}}}


class TestHost(TempCase):
    def test_request_flow_numbering_and_write_once(self):
        from .wsp_host import LocalVolume, next_seq, send_request, status
        vol, cfg = LocalVolume(self.tmp), WspExperimentConfig(limits=TINY_LIMITS)
        self.assertEqual(status(vol, "r1")["state"], "no status yet")
        req = {"kind": "evaluate", "hypothesis": "planted", "spec": tiny_spec().to_dict()}
        sent = send_request(vol, "r1", req, fake_summary(), cfg)
        self.assertEqual(sent["seq"], 1)
        with self.assertRaises(RuntimeError):  # 001 has no response yet
            next_seq(vol, "r1")
        (self.tmp / "runs/r1/wsp/responses").mkdir(parents=True)
        (self.tmp / "runs/r1/wsp/responses/001.json").write_text("{}", encoding="utf-8")
        self.assertEqual(next_seq(vol, "r1"), 2)
        with self.assertRaises(FileExistsError):
            vol.put("runs/r1/wsp/requests/001.json", b"{}")

    def test_local_validation_refuses_bad_requests(self):
        from .wsp_host import validate_request
        cfg, s = WspExperimentConfig(limits=TINY_LIMITS), fake_summary()
        bad = [{"kind": "rm -rf"}, {"kind": "evaluate", "hypothesis": "", "spec": tiny_spec().to_dict()},
               {"kind": "evaluate", "hypothesis": "h", "spec": {**tiny_spec().to_dict(), "hidden_after": 30}},
               {"kind": "freeze", "spec_digest": "abc", "reason": "x"}, {"kind": "reject", "reason": ""}]
        for req in bad:
            with self.assertRaises((ValueError, WidthEditError)):
                validate_request(req, s, cfg)
        with self.assertRaises(ValueError):
            from .wsp_host import run_prefix
            run_prefix("../escape")


def bench_stub(label, *, params, byts, fps, alloc, pngs, digest=None, cfg=None, seed_pp=None):
    from .wsp_config import EXPERIMENT_ID
    cfg = cfg or WspExperimentConfig()
    return {"experiment_id": EXPERIMENT_ID, "phase": "bench", "label": label, "fluxrt_revision": FLUXRT_REVISION,
            "protocol_fingerprint": cfg.protocol_fingerprint(),
            "config_identity": {"fixed_quality": {"steps": 2}, "seed": 52, "fixture_hashes": {"v0": {"p": "a"}},
                                "device": "NVIDIA H100 80GB HBM3", "precision": "torch.bfloat16"},
            "checkpoint": {"params": params, "serialized_bytes": byts,
                           "config": {} if label == "baseline" else {"_v3_experiment": "x", "_v3_spec_digest": digest}},
            "pipeline_storage": {"total_bytes": byts + 9_000_000_000, "per_component_bytes": {"transformer": byts}},
            "memory_peaks": {"overall": {"max_allocated_mib": alloc, "max_reserved_mib": alloc + 50}},
            "fps": {"generated_fps_median": fps}, "pairs": [{"pair": k, "png": str(v)} for k, v in pngs.items()],
            "seed_variation_validation": ({"per_pair": seed_pp} if seed_pp else None)}


class TestReport(TempCase):
    def _pngs(self, name, arrays):
        out = {}
        for label, arr in arrays.items():
            p = self.tmp / name / f"{label}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p.with_suffix(".npy"), arr); p.write_bytes(b"x")
            out[label] = p
        return out

    def _loader(self):
        return lambda path: np.load(Path(path).with_suffix(".npy"))

    def _pair(self, noise):
        rng = np.random.default_rng(5)
        a = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        b = np.clip(a.astype(int) + rng.integers(-noise, noise + 1, a.shape), 0, 255).astype(np.uint8)
        return a, b

    def _frozen(self, cfg, digest="d" * 64):
        return {"protocol_fingerprint": cfg.protocol_fingerprint(), "spec_digest": digest, "spec": {"hidden_after": 7104}}

    def test_accept_pending_review_then_review_decides(self):
        from .wsp_report import finalize_review, paired_width_report, review_template
        cfg = WspExperimentConfig()
        a, b = self._pair(1)
        seed = {"v0": {"rmse_full": 20.0, "rmse_garment_band": 20.0, "rmse_background": 20.0}}
        base = bench_stub("baseline", params=100, byts=200, fps=20.0, alloc=16000, pngs=self._pngs("b", {"v0": a}),
                          seed_pp=seed)
        cand = bench_stub("candidate", params=84, byts=168, fps=21.0, alloc=15000, pngs=self._pngs("c", {"v0": b}),
                          digest="d" * 64)
        rep = paired_width_report(base, cand, cfg, self._frozen(cfg), image_loader=self._loader())
        self.assertTrue(rep["decision"]["accept_pending_human_review"], rep["decision"])
        self.assertAlmostEqual(rep["storage"]["transformer_only"]["serialized_bytes"]["reduction"], 0.16)
        self.assertLess(rep["storage"]["full_model"]["reduction"], 0.16)  # whole pipeline shrinks far less
        tmpl = review_template(rep)
        self.assertIn("closure", tmpl["pairs"]["v0"])
        with self.assertRaises(Exception):
            finalize_review(rep, {**tmpl, "reviewer": ""})
        incomplete = finalize_review(rep, {**tmpl, "reviewer": "manager"})
        self.assertFalse(incomplete["accepted"])
        filled = json.loads(json.dumps(tmpl)); filled["reviewer"] = "manager"
        for attr in filled["pairs"]["v0"]:
            filled["pairs"]["v0"][attr] = "same"
        self.assertTrue(finalize_review(rep, filled)["accepted"])
        filled["pairs"]["v0"]["print_text"] = "worse"
        self.assertFalse(finalize_review(rep, filled)["accepted"])

    def test_rejections_and_fail_closed(self):
        from .depth_report import IncomparableReportsError
        from .wsp_report import paired_width_report
        cfg = WspExperimentConfig()
        a, b = self._pair(60)
        seed = {"v0": {"rmse_full": 5.0, "rmse_garment_band": 5.0, "rmse_background": 5.0}}
        base = bench_stub("baseline", params=100, byts=200, fps=20.0, alloc=16000, pngs=self._pngs("b", {"v0": a}),
                          seed_pp=seed)
        cand = bench_stub("candidate", params=95, byts=190, fps=18.0, alloc=15900, pngs=self._pngs("c", {"v0": b}),
                          digest="d" * 64)
        rep = paired_width_report(base, cand, cfg, self._frozen(cfg), image_loader=self._loader())
        for k in ("transformer_storage_reduction", "generated_fps_not_worse", "peak_vram_reduction_mib",
                  "mean_full_vs_seed"):
            self.assertIn(k, rep["decision"]["failed_checks"])
        for mutate in (lambda f, bs, cs: f.update(spec_digest="e" * 64),          # not the frozen spec
                       lambda f, bs, cs: f.update(protocol_fingerprint="0" * 64),  # other protocol
                       lambda f, bs, cs: bs.update(seed_variation_validation=None),  # no seed band
                       lambda f, bs, cs: cs["checkpoint"].update(params=100),      # not smaller
                       lambda f, bs, cs: cs["config_identity"].update(seed=99)):   # other seed
            f, bs, cs = self._frozen(cfg), json.loads(json.dumps(base)), json.loads(json.dumps(cand))
            mutate(f, bs, cs)
            with self.assertRaises(IncomparableReportsError):
                paired_width_report(bs, cs, cfg, f, image_loader=self._loader())


class TestFixturesAndWiring(unittest.TestCase):
    def test_split_is_by_person_and_garment(self):
        from .depth_runner import load_fixtures
        fx = load_fixtures(HERE / "wsp_fixtures.json")
        dev, fin = fx["calibration"], fx["validation"]
        self.assertGreaterEqual(len(dev), 6); self.assertGreaterEqual(len(fin), 6)
        self.assertEqual(set(), {p["person"] for p in dev} & {p["person"] for p in fin})       # no shared photo
        self.assertEqual(set(), {p["garment"] for p in dev} & {p["garment"] for p in fin})     # no shared garment
        unseen = {p["person_identity"] for p in fin} - {p["person_identity"] for p in dev}
        self.assertGreaterEqual(len(unseen), 2)
        for p in fin:
            if p["person_identity"] in {q["person_identity"] for q in dev}:
                self.assertIn("seen person, unseen photo", p["covers"])
        covers = " ".join(c for p in fin for c in p["covers"]).lower()
        for needed in ("text", "stripe", "print", "closed", "open", "sleeve", "background", "women", "men"):
            self.assertIn(needed, covers)
        self.assertIn("male", fx["known_gap"].lower())
        for p in dev + fin:
            self.assertTrue(p["person_path"].is_file() and p["garment_path"].is_file())

    def test_remote_commands_recipe_and_classification(self):
        from .cloud_adapter import REMOTE_RESULTS, WSP_STAGE, classify, recipe_for, remote_commands, validate_recipe_locally
        cmds = remote_commands({"stage": WSP_STAGE, "run_id": "w-001", "limits": {"session_s": 2400}})
        self.assertEqual([c[3] for c in cmds], ["session", "build", "bench", "bench", "report"])
        self.assertEqual(cmds[0][cmds[0].index("--session-s") + 1], "2400")
        self.assertTrue(all(REMOTE_RESULTS in " ".join(c) for c in cmds))
        self.assertTrue(cmds[1][cmds[1].index("--frozen") + 1].endswith("wsp/frozen_spec.json"))
        self.assertTrue(cmds[3][cmds[3].index("--models-root") + 1].startswith(REMOTE_RESULTS))
        self.assertEqual(cmds[2][cmds[2].index("--models-root") + 1], "/models")
        recipe = recipe_for(WSP_STAGE)
        self.assertEqual(validate_recipe_locally(recipe), [])
        self.assertTrue(any(dst.endswith("bench_fixtures_wsp") for _, dst in recipe["local_dirs"]))
        self.assertIn("diffusers==0.43.0", " ".join(recipe["run_commands"]))
        self.assertEqual(classify({"steps": [{"rc": 5}]}), "session_timeout")
        self.assertEqual(classify({"steps": [{"rc": 3}]}), "rejected")

    def test_operator_plan_costs_and_guards(self):
        from .cloud_adapter import WSP_STAGE
        from .operator import plan, run_plan
        mumbai = plan(WSP_STAGE, run_id="w-001", workspace="gamingsamarth", region="ap-south", gpu="H100",
                      cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=6000)
        virginia = plan(WSP_STAGE, run_id="w-002", workspace="gamingsamarth", region="us-east", gpu="H100",
                        cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=6000)
        self.assertEqual(mumbai.app_name, "fynd-tryon-v3-wsp-w-001")
        self.assertEqual(mumbai.est_compute_usd, virginia.est_compute_usd)  # both narrow regions: 1.75x
        self.assertAlmostEqual(mumbai.est_compute_usd, 13.81, places=2)  # published rates checked 2026-12-03
        self.assertEqual(mumbai.limits["session_s"], 3000)
        with self.assertRaises(ValueError):  # session + allocation + build/bench reserve must fit
            plan(WSP_STAGE, run_id="w-003", workspace="gamingsamarth", region="ap-south", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=4000)
        with self.assertRaises(ValueError):
            plan(WSP_STAGE, run_id="w-004", workspace="gamingsamarth", region="mars", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=900, deadline_s=6000)

        class Boom:
            def __getattr__(self, name):
                raise AssertionError(f"cloud touched ({name}) without approval")
        self.assertTrue(run_plan(mumbai, Boom(), approved_cost=mumbai.allowance_usd - 0.01)["refused"])

    def test_short_preview_never_builds_or_benchmarks(self):
        from .cloud_adapter import WSP_PREVIEW_STAGE, remote_commands
        from .operator import plan
        p = plan(WSP_PREVIEW_STAGE, run_id="short-001", workspace="rahuldeora", region="ap-south", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=300, deadline_s=1200)
        self.assertEqual(p.limits["session_s"], 600)
        self.assertEqual(p.deadline_s, 1200)
        self.assertEqual(p.est_compute_usd, 2.76)
        self.assertEqual(p.allowance_usd, 4.37)
        self.assertEqual(p.app_name, "fynd-tryon-v3-wsp-preview-short-001")
        cmds = remote_commands(p.to_dict())
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0][3], "session")
        self.assertEqual(cmds[0][cmds[0].index("--session-s") + 1], "600")
        with self.assertRaises(ValueError):
            plan(WSP_PREVIEW_STAGE, run_id="short-002", workspace="rahuldeora", region="ap-south", gpu="H100",
                 cpu=4, memory_gib=32, allocation_timeout_s=600, deadline_s=1200)

    def test_imports_are_inert(self):
        code = ("import sys;"
                "[__import__('experiments.weight_space_v3.'+m) for m in "
                "('wsp_config','wsp_width','wsp_session','wsp_runner','wsp_report','wsp_host','wsp_torch')];"
                "print('LOADED:'+','.join(m for m in ('modal','diffusers','fluxrt','torch') if m in sys.modules))")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(HERE.parents[1]), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LOADED:\n", proc.stdout.replace("\r\n", "\n"))


# --------------------------------------------------------------------------
# 2. the REAL pinned FluxRT transformer class (torch + diffusers)
# --------------------------------------------------------------------------
_TF2 = None


def tf2():
    global _TF2
    if _TF2 is None:
        import importlib.util
        if hashlib.sha256(VENDOR.read_bytes()).hexdigest() != VENDOR_SHA:
            raise RuntimeError("vendored transformer_flux2.py does not match the pinned FluxRT revision")
        spec = importlib.util.spec_from_file_location("v3_vendored_tf2", VENDOR)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["v3_vendored_tf2"] = mod
        spec.loader.exec_module(mod)
        _TF2 = mod
    return _TF2


TOY_CFG = dict(patch_size=1, in_channels=8, out_channels=8, num_layers=1, num_single_layers=2, attention_head_dim=8,
               num_attention_heads=2, joint_attention_dim=16, timestep_guidance_channels=16, mlp_ratio=3.0,
               axes_dims_rope=(2, 2, 2, 2))
S_TOK, T_TOK = 32, 4  # 4 x 8 image tokens, 4 text tokens


def toy_model(seed=0, dead=0):
    """Real Flux2Transformer2DModel at toy size. ``dead`` planted channels have
    zero gate rows in every MLP, so silu(0) * up == 0 exactly for them."""
    torch.manual_seed(seed)
    m = tf2().Flux2Transformer2DModel(**TOY_CFG).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
        if dead:
            for blk in m.single_transformer_blocks:
                blk.attn.to_qkv_mlp_proj.weight[3 * TD:3 * TD + dead].zero_()
            for blk in m.transformer_blocks:
                for ff in (blk.ff, blk.ff_context):
                    ff.linear_in.weight[:dead].zero_()
    return m


def toy_inputs(seed=0, offset=0.0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack(torch.meshgrid(torch.zeros(1), torch.arange(4.0), torch.arange(8.0), torch.zeros(1),
                                     indexing="ij"), -1).reshape(-1, 4)
    txt = torch.zeros(T_TOK, 4); txt[:, 3] = torch.arange(float(T_TOK))
    return dict(hidden_states=torch.randn(1, S_TOK, 8, generator=g) + offset,
                encoder_hidden_states=torch.randn(1, T_TOK, 16, generator=g), timestep=torch.tensor([0.5]),
                img_ids=ids, txt_ids=txt, guidance=torch.tensor([1.0]), return_dict=False)


def run(m, **kw):
    inputs = toy_inputs(**kw)
    dtype = next(m.parameters()).dtype
    for k in ("hidden_states", "encoder_hidden_states", "timestep", "guidance"):
        inputs[k] = inputs[k].to(dtype)
    with torch.no_grad():
        return m(**inputs)[0].float()


@unittest.skipUnless(HAVE_DIFFUSERS, "needs torch + diffusers (run in .venv-v3-flux)")
class TestRealFluxClass(TempCase):
    def _spec(self, drop, n=12, spec_id="s1"):
        return WidthEditSpec(spec_id, TH - n, {m: sorted(drop(m)) for m in TINY_IDS}, "h", "r")

    def test_find_mlps_matches_header_layout(self):
        from .wsp_torch import find_mlps
        m = toy_model()
        m.save_pretrained(self.tmp / "FLUX.2-klein-4B" / "transformer")
        inv = header_inventory(self.tmp / "FLUX.2-klein-4B" / "transformer")
        self.assertEqual(sorted(find_mlps(m)), sorted(s["mlp_id"] for s in inv["layout"]["sites"]))

    def test_structural_edit_equals_channel_zeroing_and_restores_exactly(self):
        from .wsp_torch import count_params, width_edit
        m = toy_model(1)
        spec = self._spec(lambda mid: range(3, 15))
        ref = toy_model(1)
        with torch.no_grad():  # reference math: zero the dropped channels' gate rows
            for blk in ref.single_transformer_blocks:
                blk.attn.to_qkv_mlp_proj.weight[[3 * TD + j for j in range(3, 15)]] = 0
            for blk in ref.transformer_blocks:
                for ff in (blk.ff, blk.ff_context):
                    ff.linear_in.weight[list(range(3, 15))] = 0
        before = run(m)
        n0 = count_params(m)
        with width_edit(m, spec) as tok:
            edited = run(m)
            self.assertEqual(n0 - count_params(m), 4 * 12 * 3 * TD)   # physically fewer parameters
            self.assertEqual(m.single_transformer_blocks[0].attn.mlp_hidden_dim, 36)
            self.assertEqual(tok["params_after"], count_params(m))
        self.assertTrue(torch.allclose(edited, run(ref), atol=1e-5))
        self.assertFalse(torch.allclose(edited, before, atol=1e-4))
        self.assertTrue(torch.equal(run(m), before))                    # exact restore
        self.assertEqual(count_params(m), n0)

    def test_nested_and_mismatched_edits_are_refused(self):
        from .wsp_torch import apply_width, restore_width, width_edit
        m = toy_model()
        spec = self._spec(lambda mid: range(12))
        tok = apply_width(m, spec)
        with self.assertRaises(WidthEditError):
            apply_width(m, spec)
        restore_width(m, tok)
        bad = WidthEditSpec("b", 36, {"single.0": list(range(12))}, "h", "r")
        with self.assertRaises(WidthEditError):
            with width_edit(m, bad):
                pass
        self.assertEqual(run(m).shape, (1, S_TOK, 8))

    def test_narrow_checkpoint_loads_with_from_pretrained_and_matches(self):
        from .wsp_torch import width_edit
        m = toy_model(2).to(torch.bfloat16)
        base_dir = self.tmp / "base" / "FLUX.2-klein-4B" / "transformer"
        m.save_pretrained(base_dir)
        spec = self._spec(lambda mid: [1, 4, 9, 10, 17, 23, 25, 30, 33, 38, 44, 47])
        build_width_transformer(base_dir, self.tmp / "cand", spec, TINY_LIMITS)
        # exactly the pinned runtime's call: from_pretrained(local_files_only=True, device=...).to(dtype)
        loaded = tf2().Flux2Transformer2DModel.from_pretrained(
            self.tmp / "cand", local_files_only=True, device="cpu").to(torch.bfloat16).eval()
        self.assertEqual(loaded.single_transformer_blocks[1].attn.mlp_hidden_dim, 36)
        self.assertEqual(loaded.transformer_blocks[0].ff_context.linear_out.in_features, 36)
        self.assertEqual(loaded.dtype, torch.bfloat16)
        with width_edit(m, spec):
            expected = {k: v.clone() for k, v in m.state_dict().items()}
            out_edit = run(m)
        got = loaded.state_dict()
        self.assertEqual(set(got), set(expected))
        for k in expected:  # bit-identical surviving BF16 weights
            self.assertTrue(torch.equal(got[k], expected[k]), k)
        self.assertTrue(torch.equal(run(loaded), out_edit))

    def test_channel_stats_and_exact_layer_error(self):
        from .wsp_torch import layer_local_error, measure_channels
        m = toy_model(3, dead=12)
        fwds = [lambda: run(m, seed=0), lambda: run(m, seed=1)]
        st = measure_channels(m, fwds)
        self.assertEqual(set(st), set(TINY_IDS))
        for mid, s in st.items():
            self.assertTrue(np.all(s["mean_sq"][:12] == 0), mid)       # planted dead channels are silent
            self.assertTrue(np.all(s["contrib"][12:] > 0), mid)
            self.assertEqual(s["calls"], 2)
        dead = layer_local_error(m, fwds, self._spec(lambda mid: range(12)))
        self.assertEqual(dead["max"], 0.0)
        live = layer_local_error(m, fwds, self._spec(lambda mid: range(12, 24)))
        self.assertGreater(live["mean"], 0.0)
        # exactness: compare against the measured change of one MLP's output
        blk = m.single_transformer_blocks[0].attn
        x = torch.randn(5, TD)
        with torch.no_grad():
            hs = blk.to_qkv_mlp_proj(x)[:, 3 * TD:]
            h = blk.mlp_act_fn(hs)
            w = blk.to_out.weight[:, TD:]
            full = h @ w.t()
            drop = list(range(12, 24))
            keep = [j for j in range(TH) if j not in drop]
            self.assertTrue(torch.allclose(full - h[:, keep] @ w[:, keep].t(), h[:, drop] @ w[:, drop].t(), atol=1e-5))


# ----- session end to end on the real class -----
class ToyInference:
    dtype = "torch.float32"

    def __init__(self, transformer):
        self.transformer = transformer
        self.config = {"reference_image_resolution": {"width": 512, "height": 512}, "interpolation_exp": 2}
        self.resolution = {"width": 8, "height": 4}
        self.process_state = {"seed": 52}
        self.reference_image = self.previous_frame = None

    def update_prompt_embeds(self, prompt):
        self.prompt = prompt

    def render(self, frame):
        tag = int(hashlib.sha256(frame["person"].encode()).hexdigest(), 16) % 7
        out = run(self.transformer, seed=int(self.process_state["seed"]), offset=0.3 * tag)
        img = out[0, :, :3].reshape(4, 8, 3).numpy() * 60 + 128
        return np.clip(img, 0, 255).astype(np.uint8)


def toy_fixtures(n=3):
    def pairs(prefix):
        return [{"label": f"{prefix}{i}", "person": f"p{i}.png", "garment": f"g{i}.png", "person_identity": "Z",
                 "person_path": Path(f"/fx/p{i}.png"), "garment_path": Path(f"/fx/g{i}.png"), "covers": [],
                 "person_sha256": "a" * 64, "garment_sha256": "b" * 64} for i in range(n)]
    return {"calibration": pairs("dev"), "validation": pairs("fin")}


@unittest.skipUnless(HAVE_DIFFUSERS, "needs torch + diffusers (run in .venv-v3-flux)")
class TestSession(TempCase):
    def _setup(self, dead=12, **cfgkw):
        from .test_depth_prune import FakeBench
        m = toy_model(4, dead=dead)
        m.save_pretrained(self.tmp / "models" / "FLUX.2-klein-4B" / "transformer")
        cfg = WspExperimentConfig(limits=TINY_LIMITS, acceptance=WspAcceptance(min_storage_reduction=0.01,
                                                                               stretch_storage_reduction=0.02),
                                  budget=SessionBudget(max_layer_error_requests=2, max_image_evaluations=2,
                                                       pause_timeout_s=60, poll_s=1.0), **cfgkw)
        return cfg, m, FakeBench

    def _write(self, out, seq, req):
        (out / "requests").mkdir(parents=True, exist_ok=True)
        (out / "requests" / f"{seq:03d}.json").write_text(json.dumps({"seq": seq, **req}), encoding="utf-8")

    def _run(self, cfg, m, bench, out, session_s=600.0):
        from .wsp_session import run_session
        return run_session(cfg, out, str(self.tmp / "models"), session_s=session_s, fixtures=toy_fixtures(),
                           inference_factory=lambda *a, **k: ToyInference(m), bench=bench,
                           sleep=lambda s: None, log=lambda *a: None)

    def test_observe_probe_evaluate_freeze(self):
        cfg, m, bench = self._setup()
        out = self.tmp / "wsp"
        dead = tiny_spec(spec_id="dead12")       # the planted silent channels
        live = tiny_spec(spec_id="live12", first=12)
        self._write(out, 1, {"kind": "layer_error", "hypothesis": "planted channels carry no energy",
                             "spec": dead.to_dict()})
        self._write(out, 2, {"kind": "freeze", "spec_digest": dead.digest(), "reason": "too early"})
        self._write(out, 3, {"kind": "evaluate", "hypothesis": "removing silent channels is invisible",
                             "spec": dead.to_dict()})
        self._write(out, 4, {"kind": "layer_error", "hypothesis": "live channels matter", "spec": live.to_dict()})
        self._write(out, 5, {"kind": "layer_error", "hypothesis": "over budget", "spec": live.to_dict()})
        self._write(out, 6, {"kind": "freeze", "spec_digest": dead.digest(), "reason": "screen passed, 0 error"})
        rc = self._run(cfg, m, bench, out)
        self.assertEqual(rc, 0)
        summary = json.loads((out / "observations" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(summary["channels"]["per_mlp"]), sorted(TINY_IDS))
        self.assertGreater(summary["seed_band_dev"]["aggregate"]["mean_rmse_full"], 0)
        r = {i: json.loads((out / "responses" / f"{i:03d}.json").read_text(encoding="utf-8")) for i in range(1, 7)}
        self.assertEqual(r[1]["layer_error"]["max"], 0.0)
        self.assertFalse(r[2]["ok"]); self.assertIn("never evaluated", r[2]["error"])
        self.assertTrue(r[3]["ok"] and r[3]["screen"]["pass"] and r[3]["restore_verified"])
        self.assertGreater(r[4]["layer_error"]["mean"], 0.0)
        self.assertFalse(r[5]["ok"]); self.assertIn("budget exhausted", r[5]["error"])
        self.assertEqual(r[6]["terminal"], "frozen")
        frozen = json.loads((out / "frozen_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(frozen["spec_digest"], dead.digest())
        self.assertEqual(frozen["protocol_fingerprint"], cfg.protocol_fingerprint())
        journal = (out / "journal.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(journal), 8)
        self.assertTrue((out / "evals" / "003_dead12").is_dir())
        # the frozen spec then builds a verifiable narrow checkpoint
        from .wsp_runner import phase_build
        b = phase_build(cfg, out / "frozen_spec.json", self.tmp / "build", str(self.tmp / "models"), log=lambda *a: None)
        self.assertTrue(b["verification"]["ok"])
        loaded = tf2().Flux2Transformer2DModel.from_pretrained(
            Path(b["candidate_models_root"]) / "FLUX.2-klein-4B" / "transformer").eval()
        self.assertTrue(torch.allclose(run(loaded), run(m), atol=1e-5))  # silent channels: same output

    def test_reject_and_pause_timeout(self):
        cfg, m, bench = self._setup()
        out = self.tmp / "rej"
        self._write(out, 1, {"kind": "reject", "reason": "no channel set is quiet"})
        self.assertEqual(self._run(cfg, m, bench, out), 3)
        self.assertTrue((out / "rejection.json").is_file())
        out2 = self.tmp / "idle"
        self.assertEqual(self._run(cfg, m, bench, out2), 5)   # nobody sends a request
        self.assertEqual(json.loads((out2 / "status.json").read_text(encoding="utf-8"))["state"], "pause_timeout")

    def test_freeze_below_declared_target_is_refused(self):
        from .test_depth_prune import FakeBench
        cfg, m, _ = self._setup()
        cfg = WspExperimentConfig(limits=cfg.limits, budget=cfg.budget)   # default 15 % target
        out = self.tmp / "small"
        spec = tiny_spec(spec_id="dead12")
        self._write(out, 1, {"kind": "evaluate", "hypothesis": "silent", "spec": spec.to_dict()})
        self._write(out, 2, {"kind": "freeze", "spec_digest": spec.digest(), "reason": "try"})
        self._write(out, 3, {"kind": "reject", "reason": "below target"})
        self.assertEqual(self._run(cfg, m, FakeBench, out), 3)
        r2 = json.loads((out / "responses" / "002.json").read_text(encoding="utf-8"))
        self.assertFalse(r2["ok"]); self.assertIn("below the declared target", r2["error"])


if __name__ == "__main__":
    unittest.main()
