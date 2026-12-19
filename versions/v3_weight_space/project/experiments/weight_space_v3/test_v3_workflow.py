"""Connected-workflow CPU checks with SYNTHETIC safetensors and an inference
double. They prove the plumbing (analysis -> derivative -> runner -> report ->
operator plan), not FLUX quality or GPU performance. Torch classes skip when
torch is absent; run inside versions/v3_weight_space/.venv-v3.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import FLUXRT_REVISION
from .analysis import AnalysisTimeout, analyze, bounded_rank, load_tensor
from .config import ExperimentConfig, WspConfig
from .operator import Watchdog, plan, run_with_deadline
from .report import IncomparableReportsError, paired_report
from .serialize import load_bundle

TORCH = importlib.util.find_spec("torch") is not None
HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parents[1]
SCRATCH = HERE / "artifacts" / "test_scratch"


def _slow_worker_for_tests(w, threshold, conn):  # module-level so spawn can pickle it
    time.sleep(30)


def lrm(out_f, in_f, rank, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((out_f, rank)) @ rng.standard_normal((rank, in_f))).astype(np.float32)


def write_safetensors(path: Path, tensors: dict, dtype="BF16"):
    """Minimal safetensors writer (BF16 or F32) for synthetic checkpoints."""
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "BF16":
            u = (a.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        else:
            u = a.tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(u)]}
        blobs.append(u); off += len(u)
    hb = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb); [f.write(b) for b in blobs]


def synthetic_models_root(root: Path, *, low_rank_layers=(0, 1), full_rank_layers=(2,), rank=6):
    tdir = root / "FLUX.2-klein-4B" / "transformer"
    tensors = {}
    for i in low_rank_layers:
        tensors[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"] = lrm(96, 80, rank, seed=i)
        tensors[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.bias"] = np.linspace(-1, 1, 96).astype(np.float32)
    for i in full_rank_layers:
        tensors[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"] = np.random.default_rng(99 + i).standard_normal((96, 80)).astype(np.float32)
        tensors[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.bias"] = np.zeros(96, np.float32)
    tensors["single_transformer_blocks.0.attn.to_out.weight"] = lrm(80, 96, 80, seed=7)
    write_safetensors(tdir / "model.safetensors", tensors)
    return root, tensors


def cand_cfg(**kw):
    return replace(ExperimentConfig(), mode="wsp_candidate", wsp=WspConfig(**kw))


class SafetensorsIOTests(unittest.TestCase):
    def test_bf16_roundtrip_single_tensor_load(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.safetensors"; w = lrm(16, 8, 2)
            write_safetensors(p, {"a.weight": w, "b.weight": np.ones((4, 4), np.float32)})
            from .inventory import read_safetensors_header
            h = read_safetensors_header(p)
            got = load_tensor(p, "a.weight", h)
            self.assertEqual(got.shape, (16, 8)); np.testing.assert_allclose(got, w, rtol=1e-2, atol=1e-2)


class AnalysisWorkflowTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(dir=SCRATCH))

    def test_partial_acceptance_and_bundles(self):
        root, _ = synthetic_models_root(self.tmp / "models")
        out = self.tmp / "stage1"
        rep = analyze(cand_cfg(), root, out, max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=60,
                      bounded_rank_fn=lambda w, t, s: __import__("experiments.weight_space_v3.wsp", fromlist=["x"]).spectral_energy_rank(w, t)[:2])
        self.assertEqual(rep["status"], "edit_proposed"); self.assertEqual(rep["edits"], 2)
        self.assertEqual(len(rep["rejected"]), 1); self.assertIn("rank exceeds cap", rep["rejected"][0]["reason"])
        self.assertEqual(rep["matching_tensors"], 3)
        factors, prov, orig = load_bundle(out / "derivative")
        self.assertIsNone(orig); self.assertEqual(sorted(prov["edit_scope_names"]), sorted(factors))
        self.assertEqual(len(prov["scanned_scope_names"]), 2)  # only accepted weights kept resident
        self.assertIn("model.safetensors", prov["base_file_sha256"])
        _, _, originals = load_bundle(out / "rollback_originals")
        self.assertEqual(len(originals), 4)  # 2 weights + 2 biases
        self.assertTrue((out / "analysis_report.json").exists())
        self.assertIn("PENDING", rep["storage"]["note"])

    def test_max_edits_subset_identity_consistent(self):
        root, _ = synthetic_models_root(self.tmp / "models", low_rank_layers=(0, 1, 3), full_rank_layers=())
        out = self.tmp / "s1"
        rep = analyze(cand_cfg(max_edits=2), root, out, max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=60)
        self.assertEqual(rep["edits"], 2)
        factors, prov, _ = load_bundle(out / "derivative")
        from .wsp import selected_identity
        w = {n + ".weight": load_tensor(root / "FLUX.2-klein-4B/transformer/model.safetensors", n + ".weight",
                                        __import__("experiments.weight_space_v3.inventory", fromlist=["x"]).read_safetensors_header(root / "FLUX.2-klein-4B/transformer/model.safetensors"))
             for n in prov["edit_scope_names"]}
        b = {n + ".bias": load_tensor(root / "FLUX.2-klein-4B/transformer/model.safetensors", n + ".bias",
                                      __import__("experiments.weight_space_v3.inventory", fromlist=["x"]).read_safetensors_header(root / "FLUX.2-klein-4B/transformer/model.safetensors"))
             for n in prov["edit_scope_names"]}
        self.assertEqual(selected_identity(w, b, prov["edit_scope_names"]), prov["base_checkpoint_identity"])

    def test_all_rejected(self):
        root, _ = synthetic_models_root(self.tmp / "models", low_rank_layers=(), full_rank_layers=(0, 1))
        rep = analyze(cand_cfg(), root, self.tmp / "s1", max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=60)
        self.assertEqual(rep["status"], "rejected_no_defensible_edit"); self.assertFalse((self.tmp / "s1" / "derivative").exists())

    def test_baseline_mode_refuses_analysis(self):
        root, _ = synthetic_models_root(self.tmp / "models")
        with self.assertRaises(SystemExit):
            analyze(ExperimentConfig(), root, self.tmp / "s1", max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=60)

    def test_output_confinement(self):
        root, _ = synthetic_models_root(self.tmp / "models")
        with self.assertRaises(ValueError):
            analyze(cand_cfg(), root, Path(tempfile.gettempdir()) / "outside_v3", max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=60)

    def test_per_tensor_timeout_terminates_worker_and_records_partial(self):
        root, _ = synthetic_models_root(self.tmp / "models")
        def slow(w, t, s):
            time.sleep(s + 0.5); raise AssertionError("should have been cut off")
        # real killable worker: slow child via monkeypatched target
        import experiments.weight_space_v3.analysis as an
        orig = an._svd_worker; an._svd_worker = _slow_worker_for_tests
        try:
            t0 = time.monotonic()
            with self.assertRaises(AnalysisTimeout):
                bounded_rank(np.ones((4, 4), np.float32), 0.99, 1.0)
            self.assertLess(time.monotonic() - t0, 25)
        finally:
            an._svd_worker = orig
        rep = analyze(cand_cfg(), root, self.tmp / "s1", max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=0.2,
                      bounded_rank_fn=lambda w, t, s: (_ for _ in ()).throw(AnalysisTimeout("cut")))
        self.assertEqual(rep["status"], "budget_exceeded"); self.assertTrue((self.tmp / "s1" / "analysis_report.json").exists())


class OperatorTests(unittest.TestCase):
    def test_plan_names_and_guards(self):
        p = plan("stage1_cpu_analysis", run_id="t1", workspace="gamingsamarth", region="ap-south", gpu=None, cpu=8, memory_gib=32, allocation_timeout_s=600, deadline_s=1500)
        self.assertTrue(p.app_name.startswith("fynd-tryon-v3-cpu-")); self.assertGreater(p.allowance_usd, p.est_compute_usd)
        with self.assertRaises(ValueError):
            plan("stage1_cpu_analysis", run_id="t1", workspace="w", region="ap-south", gpu="H100", cpu=8, memory_gib=32, allocation_timeout_s=600, deadline_s=1500)
        with self.assertRaises(ValueError):
            plan("stage2_gpu_pair", run_id="t1", workspace="w", region="ap-south", gpu="H100", cpu=4, memory_gib=32, allocation_timeout_s=3000, deadline_s=1500)
        with self.assertRaises(ValueError):
            plan("stage2_gpu_pair", run_id="../x", workspace="w", region="ap-south", gpu="H100", cpu=4, memory_gib=32, allocation_timeout_s=60, deadline_s=1500)
        with self.assertRaises(ValueError):  # analysis budget must fit the deadline
            plan("stage1_cpu_analysis", run_id="t1", workspace="w", region="ap-south", gpu=None, cpu=8, memory_gib=32, allocation_timeout_s=60, deadline_s=600)

    def test_watchdog_kills_and_runs_shutdown(self):
        fired = []
        with tempfile.TemporaryDirectory() as d:
            res = run_with_deadline([sys.executable, "-c", "import time; time.sleep(30)"], 1.0, Path(d), Path(d) / "log.txt", shutdown=lambda: fired.append(1))
        self.assertTrue(res["expired"]); self.assertEqual(fired, [1]); self.assertLess(res["elapsed_s"], 20)

    def test_run_refuses_without_approval(self):
        from .operator import run_plan
        from .test_v3_launch import FakeModalApi
        p = plan("stage1_cpu_analysis", run_id="t2", workspace="gamingsamarth", region="ap-south", gpu=None, cpu=8, memory_gib=32, allocation_timeout_s=600, deadline_s=1500)
        self.assertTrue(run_plan(p, FakeModalApi(), approved_cost=None)["refused"])


class LiveLauncherTests(unittest.TestCase):
    def test_env_validation(self):
        from .live_launcher import describe, validate_env
        base = {"APP_NAME": "fynd-tryon-v3-live-x", "TRYON_TOKEN": "secret"}
        d = describe(base); self.assertEqual(d["mode"], "baseline_v2"); self.assertNotIn("secret", json.dumps(d))
        with self.assertRaises(ValueError):
            validate_env({**base, "APP_NAME": "fynd-tryon-pt"})
        with self.assertRaises(ValueError):
            validate_env({**base, "LIVE_ARGS": "--steps 2 --tiny-vae --interp 1 --jpeg-quality 80 --send-fps 20 --width 768 --height 432"})
        with self.assertRaises(ValueError):
            validate_env({**base, "V3_DERIVATIVE": "x"})


# ---------- runner with inference double ----------
class _Bench:
    TRYON_PROMPT = "p0"; PROMPT_SWITCH_SET = ["p1", "p2"]

    @staticmethod
    def iter_fixtures(root):
        root = Path(root); root.mkdir(parents=True, exist_ok=True); out = []
        for i in range(2):
            person = root / f"person{i}.bin"; garment = root / f"garment{i}.bin"
            person.write_bytes(bytes([i]) * 16); garment.write_bytes(bytes([i + 1]) * 16)
            out.append({"label": f"pair{i}", "person_path": person, "garment_path": garment})
        return out

    @staticmethod
    def load_garment(p, res): return np.full((4, 4, 3), 1, np.uint8)
    @staticmethod
    def load_person(p, res): return np.full((4, 4, 3), int(Path(p).name[-5]) + 1, np.uint8)
    @staticmethod
    def _generate(inf, frame):
        import torch
        x = torch.as_tensor(frame[..., 0].astype(np.float32).reshape(1, -1))[:, :48] if frame.size >= 48 else torch.ones(1, 48)
        y = inf.transformer["single_transformer_blocks"][0]["attn"]["to_qkv_mlp_proj"](torch.ones(1, 48) * float(frame[0, 0, 0]))
        rgb = (y.detach().numpy()[0, :48].reshape(4, 4, 3) * 1000).astype(np.int64) % 256
        return rgb.astype(np.uint8), 0.01
    @staticmethod
    def _save_png(path, rgb):
        Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_bytes(rgb.tobytes())
    @staticmethod
    def _hash_frame(rgb):
        import hashlib; return hashlib.sha256(rgb.tobytes()).hexdigest()
    @staticmethod
    def _device_total_memory_bytes(): return 24 * 2**30


def _double_factory(weights_seed=(10, 11, 12)):
    def factory(v2_ref, models_root, status_log):
        import torch, torch.nn as nn
        blocks = nn.ModuleList([nn.ModuleDict({"attn": nn.ModuleDict({"to_qkv_mlp_proj": nn.Linear(48, 64)})}) for _ in range(3)])
        tr = nn.ModuleDict({"single_transformer_blocks": blocks}).eval()

        class Inf:
            transformer = tr; memory_peaks = {}; resolution = {"width": 768, "height": 432}
            config = {"reference_image_resolution": {"width": 512, "height": 512}, "default_seed": 52, "interpolation_exp": 2}
            dtype = "torch.float32"; reference_image = None; previous_frame = None
            def load_models(self):
                for i, blk in enumerate(blocks):
                    with torch.no_grad():
                        blk["attn"]["to_qkv_mlp_proj"].weight.copy_(torch.as_tensor(lrm(64, 48, 4, seed=weights_seed[i])))
                        blk["attn"]["to_qkv_mlp_proj"].bias.copy_(torch.linspace(-1, 1, 64) * (i + 1))
            def update_prompt_embeds(self, p): pass
        return Inf()
    return factory


@unittest.skipUnless(TORCH, "torch not installed; run inside .venv-v3")
class RunnerWorkflowTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(dir=SCRATCH))

    def _stage1_from_double(self):
        """Build a Stage-1 bundle whose base matches the double's weights."""
        import torch
        inf = _double_factory()(None, None, None); inf.load_models()
        tdir = self.tmp / "models" / "FLUX.2-klein-4B" / "transformer"
        tensors = {}
        for i, blk in enumerate(inf.transformer["single_transformer_blocks"]):
            lin = blk["attn"]["to_qkv_mlp_proj"]
            tensors[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"] = lin.weight.detach().numpy()
            tensors[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.bias"] = lin.bias.detach().numpy()
        write_safetensors(tdir / "model.safetensors", tensors, dtype="F32")
        rep = analyze(cand_cfg(), self.tmp / "models", self.tmp / "stage1", max_tensors=10, max_elements=10**7, max_seconds_total=120, max_seconds_per_tensor=60)
        self.assertEqual(rep["status"], "edit_proposed")
        return self.tmp / "stage1" / "derivative"

    def test_baseline_then_candidate_then_report(self):
        from .runner import run
        base = run(ExperimentConfig(), self.tmp / "base", "/models", self.tmp / "fx", inference_factory=_double_factory(), bench=_Bench, compile_fn=lambda inf: None, warmup_frames=1, steady_frames=2)
        self.assertFalse(base["weights"]["weights_changed"]); self.assertEqual(base["weights"]["edits"], 0)
        deriv = self._stage1_from_double()
        cand = run(cand_cfg(), self.tmp / "cand", "/models", self.tmp / "fx", derivative=deriv, inference_factory=_double_factory(), bench=_Bench, compile_fn=lambda inf: None, warmup_frames=1, steady_frames=2)
        self.assertTrue(cand["weights"]["weights_changed"]); self.assertEqual(cand["weights"]["edits"], 3)
        self.assertLess(cand["weights"]["transformer_params"], base["weights"]["transformer_params"])
        self.assertIn("edit_apply_peak", cand["memory_peaks"]); self.assertIn("initial_prompt_peak", cand["memory_peaks"])
        self.assertGreater(cand["weights"]["factor_file_bytes"], 0)
        # CPU double has no CUDA -> memory values None -> fail-closed report must REJECT (honest)
        with self.assertRaises(IncomparableReportsError):
            paired_report(base, cand)
        # With synthetic memory numbers injected the same way a GPU run would produce them, the report works:
        for r, peak in ((base, 15000), (cand, 13000)):
            r["memory_peaks"]["overall_peak"].update({"max_allocated_mib": peak, "max_reserved_mib": peak + 400, "device_total_mib": 24000, "headroom_mib_vs_total": 24000 - peak - 400})
        rep = paired_report(base, cand)
        self.assertTrue(rep["comparable"]); self.assertEqual(len(rep["pairs"]), 2)
        self.assertTrue((self.tmp / "cand" / "paired_outputs" / "wsp_candidate" / "pair0.png").exists())
        self.assertTrue((self.tmp / "base" / "status.jsonl").exists())

    def test_candidate_without_derivative_is_rejected_and_wrong_base_refused(self):
        from .runner import CandidateRejected, main, run
        with self.assertRaises(CandidateRejected):
            run(cand_cfg(), self.tmp / "c", "/models", self.tmp / "fx", inference_factory=_double_factory(), bench=_Bench, compile_fn=lambda i: None)
        deriv = self._stage1_from_double()
        from .wsp import WrongCheckpointError
        with self.assertRaises(WrongCheckpointError):
            run(cand_cfg(), self.tmp / "c2", "/models", self.tmp / "fx", derivative=deriv, inference_factory=_double_factory(weights_seed=(1, 2, 3)), bench=_Bench, compile_fn=lambda i: None)
        self.assertFalse((self.tmp / "c2" / "bench_report.json").exists())

    def test_v2_reference_must_be_offload_baseline(self):
        from .runner import load_v2_reference
        bad = self.tmp / "ref.json"; bad.write_text(json.dumps({"text_encoder_offload": "gpu_resident", "prompt_cache_dir": "artifacts/x"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_v2_reference(bad)
        ok = load_v2_reference(); self.assertTrue(Path(ok["prompt_cache_dir"]).is_relative_to(V3_ROOT))

    def test_main_rejection_path_writes_inside_v3_after_chdir(self):
        from .runner import main
        cwd = os.getcwd()
        try:
            os.chdir(V3_ROOT)
            rel = Path("experiments/weight_space_v3/artifacts/test_scratch") / self.tmp.name / "rel_out"
            cfgp = self.tmp / "cand.json"; cfgp.write_text(json.dumps({"mode": "wsp_candidate"}), encoding="utf-8")
            import experiments.weight_space_v3.runner as rn
            orig = rn.default_inference_factory
            rn.default_inference_factory = _double_factory()
            orig_run = rn.run
            rn.run = lambda cfg, out, *a, **k: orig_run(cfg, out, *a, inference_factory=_double_factory(), bench=_Bench, compile_fn=lambda i: None, **k)
            try:
                rc = main(["--config", str(cfgp), "--output", str(rel)])
            finally:
                rn.default_inference_factory = orig; rn.run = orig_run
            self.assertEqual(rc, 3)
            self.assertTrue((V3_ROOT / rel / "bench_report.json").exists())
            with self.assertRaises(ValueError):
                main(["--config", str(cfgp), "--output", str(Path(tempfile.gettempdir()) / "outside")])
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
