"""V3 saved-photo runner: V2 offload baseline (from V3-owned v2_reference.json),
explicit V3 mode dispatch, Stage-1 derivative load+verify+apply BEFORE compile,
per-phase memory snapshots including edit application, separate parameter/
storage accounting, paired PNGs and a complete-identity report.

``run(..., inference_factory=...)`` accepts an injected inference double so the
whole workflow is testable on CPU; the default factory builds the inherited
V2 ``LowerGpuInference`` read-only (GPU container only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from . import FLUXRT_REVISION, NAMESPACE
from .config import FIXED_QUALITY, ExperimentConfig
from .serialize import load_bundle
from .wsp import WrongCheckpointError

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parents[1]
V2_REFERENCE = HERE / "v2_reference.json"
EXPECTED_V2_OFFLOAD = "cpu_offload_cached"


class CandidateRejected(RuntimeError):
    pass


from .paths import confine  # noqa: E402


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_v2_reference(path=V2_REFERENCE) -> dict:
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    ref = {k: v for k, v in ref.items() if not k.startswith("_")}
    if ref.get("text_encoder_offload") != EXPECTED_V2_OFFLOAD:
        raise ValueError(f"v2_reference text_encoder_offload must be {EXPECTED_V2_OFFLOAD!r} (tested H100 baseline); got {ref.get('text_encoder_offload')!r}")
    if ref.get("int8_transformer"):
        raise ValueError("v2_reference must not enable int8")
    cache = confine(HERE / ref.get("prompt_cache_dir", "artifacts/v3_prompt_cache"))
    ref["prompt_cache_dir"] = str(cache)
    return ref


def default_inference_factory(v2_ref: dict, models_root: str, status_log: str):
    """GPU container only: inherited V2 runtime, compile deferred."""
    import tempfile
    from experiments.lower_gpu.bench_runner import build_subprocess_config, link_models
    from experiments.lower_gpu.config import ExperimentConfig as V2Config
    from experiments.lower_gpu.runtime import LowerGpuInference
    tmp = Path(tempfile.mkdtemp(prefix="v3_v2ref_")) / "experiment.json"
    tmp.write_text(json.dumps(v2_ref), encoding="utf-8")
    v2 = V2Config.read(tmp)
    fluxrt_dir = os.environ.get("FLUXRT_DIR", "/opt/FluxRT")
    link_models(models_root, fluxrt_dir); os.chdir(fluxrt_dir)
    cfg = build_subprocess_config(models_root, int8=False); cfg["compile_models"] = False

    class _V:
        def __init__(s, v): s.value = v
    inf = LowerGpuInference(config=cfg, input_shared_tensor_name="v3_in", output_batch_shared_tensor_name="v3_out",
                            pack_is_ready=_V(False), last_processing_time=_V(0.0), experiment_config=v2, status_log_path=status_log)
    inf.init_process_state()
    return inf


def _mem():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return {"max_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
                    "max_reserved_mib": torch.cuda.max_memory_reserved() // 2**20}
    except Exception:
        pass
    return {"max_allocated_mib": None, "max_reserved_mib": None}


def _reset():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _pick(per_phase, key):
    best, src = None, None
    for ph, snap in per_phase.items():
        v = (snap or {}).get(key)
        if v is not None and (best is None or v > best):
            best, src = v, ph
    return src, best


def production_compile(inference):
    """Mirror FluxRT's ``compile_models`` block at the pinned revision
    (model_inference_subprocess.load_models): torch.compile on transformer,
    VAE and interpolation model, then re-point pipeline references."""
    import torch
    inference.transformer = torch.compile(inference.transformer)
    if getattr(inference, "vae", None) is not None:
        inference.vae = torch.compile(inference.vae)
    if getattr(inference, "interpolation_model", None) is not None:
        inference.interpolation_model = torch.compile(inference.interpolation_model)
    pipe = getattr(inference, "pipe", None)
    if pipe is not None:
        for attr in ("transformer", "vae"):
            if hasattr(pipe, attr):
                setattr(pipe, attr, getattr(inference, attr))
    return inference


def apply_derivative(inference, derivative_dir: Path, status):
    """Load immutable Stage-1 artifacts, verify, apply before compile."""
    from .torch_adapter import apply_to_module, count_params, param_bytes
    factors, prov, _ = load_bundle(derivative_dir)
    if prov.get("fluxrt_revision") != FLUXRT_REVISION:
        raise WrongCheckpointError("derivative was produced for a different FluxRT revision")
    if not prov.get("edit_scope_names"):
        raise WrongCheckpointError("derivative provenance lacks edit_scope_names")
    tr = inference.transformer
    before = {"params": count_params(tr), "param_bytes": param_bytes(tr)}
    _reset(); apply_to_module(tr, factors, prov); status("edit_applied")
    edit_peak = _mem()
    after = {"params": count_params(tr), "param_bytes": param_bytes(tr)}
    factor_bytes = sum(int(a.nbytes) for fx in factors.values() for a in (fx["U"], fx["V"]))
    return {"before": before, "after": after, "edits": len(prov["edits"]), "edit_apply_peak": edit_peak,
            "derivative_bundle": str(derivative_dir), "factor_file_bytes": factor_bytes,
            "base_file_sha256": prov.get("base_file_sha256", {}), "provenance_identity": prov["base_checkpoint_identity"]}


def run(cfg: ExperimentConfig, out_dir: Path, models_root: str, fixtures_root: Path, *, derivative: Path | None = None,
        v2_reference: Path = V2_REFERENCE, inference_factory=default_inference_factory, bench=None,
        compile_fn=None, warmup_frames=4, steady_frames=10) -> dict:
    out_dir = confine(out_dir)
    if derivative is not None:
        derivative = confine(derivative)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_log = out_dir / "status.jsonl"

    def status(event, **kw):
        with open(status_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "event": event, **kw}) + "\n")

    v2_ref = load_v2_reference(v2_reference)
    if bench is None:
        from experiments.lower_gpu import bench_runner as bench  # read-only helpers (GPU image)
    per_phase = {}
    _reset()
    inference = inference_factory(v2_ref, models_root, str(status_log))
    inference.load_models(); status("loaded_uncompiled")
    per_phase["startup_peak"] = _mem()
    per_phase["after_text_encoder_offload"] = getattr(inference, "memory_peaks", {}).get("after_text_encoder_offload")

    edit = {"mode": cfg.mode, "weights_changed": False}
    from .torch_adapter import MARK, count_params, param_bytes
    if cfg.mode == "wsp_candidate":
        if derivative is None:
            raise CandidateRejected("wsp_candidate requires --derivative from Stage 1 (no in-GPU discovery mode)")
        edit.update(apply_derivative(inference, derivative, status)); edit["weights_changed"] = True
        per_phase["edit_apply_peak"] = edit.pop("edit_apply_peak")
    elif cfg.mode == "quantized_candidate":
        from .quant import require_supported
        require_supported(cfg.quantized.format)
        raise RuntimeError("int8_quanto must be run through the V2 int8 config, not the V3 runner")
    else:
        if any(getattr(m, MARK, False) for m in inference.transformer.modules()):
            raise RuntimeError("baseline_v2 requested but transformer carries V3 edits")
        b = {"params": count_params(inference.transformer), "param_bytes": param_bytes(inference.transformer)}
        edit.update({"before": b, "after": b, "edits": 0, "factor_file_bytes": 0})

    (compile_fn or production_compile)(inference)
    status("compiled", path="injected" if compile_fn else "production_compile(torch.compile transformer+vae+interp)")
    _reset(); inference.update_prompt_embeds(bench.TRYON_PROMPT); per_phase["initial_prompt_peak"] = _mem()

    width, height = inference.resolution["width"], inference.resolution["height"]
    ref_res = inference.config["reference_image_resolution"]
    pairs = bench.iter_fixtures(fixtures_root)
    if not pairs:
        raise RuntimeError(f"no fixtures under {fixtures_root}")
    fixture_hashes = {p["label"]: {"person": sha_file(p["person_path"]), "garment": sha_file(p["garment_path"])} for p in pairs}
    first = pairs[0]
    inference.reference_image = bench.load_garment(first["garment_path"], ref_res)
    _reset()
    for _ in range(warmup_frames):
        bench._generate(inference, bench.load_person(first["person_path"], {"width": width, "height": height}))
    per_phase["warmup_peak"] = _mem(); status("warmup_done")

    _reset(); switch_ms = []
    for prompt in bench.PROMPT_SWITCH_SET:
        t0 = time.perf_counter(); inference.update_prompt_embeds(prompt); _mem(); switch_ms.append(round((time.perf_counter() - t0) * 1000, 1))
    inference.update_prompt_embeds(bench.TRYON_PROMPT)
    per_phase["prompt_switch_peak"] = _mem()

    _reset(); pair_reports, durations = [], []
    for pair in pairs:
        inference.reference_image = bench.load_garment(pair["garment_path"], ref_res); inference.previous_frame = None
        frame = bench.load_person(pair["person_path"], {"width": width, "height": height})
        ms = []
        for _ in range(steady_frames):
            out_rgb, el = bench._generate(inference, frame); ms.append(round(el * 1000, 1))
        png = out_dir / "paired_outputs" / cfg.mode / f"{pair['label']}.png"
        bench._save_png(png, out_rgb)
        pair_reports.append({"pair": pair["label"], "output_sha256": bench._hash_frame(out_rgb), "png": str(png),
                             "frame_ms_p50": round(statistics.median(ms), 1), "frame_ms_p95": round(sorted(ms)[int(len(ms) * 0.95)], 1)})
        durations.extend(ms)
    per_phase["steady_state_peak"] = _mem()

    total = bench._device_total_memory_bytes() if hasattr(bench, "_device_total_memory_bytes") else None
    total_mib = total // 2**20 if total else None
    a_src, a_max = _pick(per_phase, "max_allocated_mib"); r_src, r_max = _pick(per_phase, "max_reserved_mib")
    gen = [1000 / d for d in durations if d > 0]
    interp = 2 ** int(inference.config.get("interpolation_exp") or 0)
    device = None
    try:
        import torch
        device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    report = {
        "namespace": NAMESPACE, "fluxrt_revision": FLUXRT_REVISION, "status": "ok",
        "config_identity": {"mode": cfg.mode, "fixed_quality": FIXED_QUALITY, "seed": inference.config.get("default_seed"),
                            "fixture_hashes": fixture_hashes, "device": device, "precision": str(getattr(inference, "dtype", "unknown")),
                            "v2_reference": v2_ref, "v3_fingerprint": cfg.fingerprint()},
        "weights": {"transformer_params": edit["after"]["params"], "transformer_param_bytes_runtime": edit["after"]["param_bytes"],
                    "transformer_params_before_edit": edit["before"]["params"], "transformer_param_bytes_before_edit": edit["before"]["param_bytes"],
                    "transformer_bytes": edit["after"]["param_bytes"],
                    "factor_file_bytes": edit.get("factor_file_bytes", 0), "weights_changed": edit["weights_changed"], "edits": edit.get("edits", 0),
                    "derivative_bundle": edit.get("derivative_bundle"), "base_file_sha256": edit.get("base_file_sha256", {}),
                    "standalone_compact_checkpoint": "PENDING: derivative depends on base checkpoint; edit-in-place prototype loads the full original first",
                    "note": "transformer_bytes = runtime parameter bytes (dtype as loaded), NOT serialized disk size"},
        "prompt_switch_ms": switch_ms, "pairs": pair_reports,
        "memory_peaks": {**per_phase, "overall_peak": {"max_allocated_mib": a_max, "max_allocated_source": a_src, "max_reserved_mib": r_max,
                                                       "max_reserved_source": r_src, "device_total_mib": total_mib,
                                                       "headroom_mib_vs_total": (total_mib - r_max) if total_mib and r_max else None,
                                                       "fit_note": "edit-in-place: full original was resident before edit; cannot prove fit of compressed-only load"}},
        "fps": {"generated_fps_median": round(statistics.median(gen), 2) if gen else None,
                "generated_frame_ms_p50": round(statistics.median(durations), 1) if durations else None,
                "generated_frame_ms_p95": round(sorted(durations)[int(len(durations) * 0.95)], 1) if durations else None,
                "interpolation_factor_configured": interp,
                "interpolated_fps_scaled_from_generated": round(statistics.median(gen) * interp, 2) if gen else None,
                "note": "generated = synchronised wall-clock per pipeline call; interpolated = labelled scaling, not display FPS"},
    }
    (out_dir / "bench_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    status("report_written")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "experiment.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--derivative", type=Path)
    p.add_argument("--models-root", default="/models")
    p.add_argument("--fixtures-root", type=Path, default=Path(os.environ.get("LOWER_GPU_FIXTURES", "/app/bench_fixtures")))
    a = p.parse_args(argv)
    out = confine(a.output)                       # resolved BEFORE any chdir
    cfg = ExperimentConfig.read(a.config)
    try:
        run(cfg, out, a.models_root, a.fixtures_root, derivative=a.derivative)
    except CandidateRejected as e:
        out.mkdir(parents=True, exist_ok=True)
        (out / "bench_report.json").write_text(json.dumps({"namespace": NAMESPACE, "status": "candidate_rejected", "reason": str(e), "mode": cfg.mode}, indent=2) + "\n", encoding="utf-8")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
