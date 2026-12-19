"""Orchestrator for the V3 depth-prune experiment.

Four entry points, run in order inside ONE GPU session. They are separate
commands on purpose: the candidate benchmark must start in a fresh process so
that "the compact checkpoint loads without the full model ever being resident"
is demonstrated rather than asserted.

  measure  (GPU, uncompiled)  per-block sensitivity, leave-one-out image
                              deltas, the baseline's own seed-variation
                              reference, and the k-staircase. Writes
                              decision.json. Touches no weights on disk.
  build    (CPU, no model)    turns decision.json into a physically smaller
                              checkpoint + a loadable candidate model root.
  bench    (GPU, compiled)    production compile path, validation fixtures,
                              timings, per-phase memory, paired PNGs. Run once
                              with the base model root and once with the
                              candidate root.
  report   (CPU)              paired report + acceptance decision.

Everything that can be injected is injected (``inference_factory``, ``bench``)
so the control flow is exercised by CPU tests with a fake pipeline.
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
from .config import FIXED_QUALITY
from .depth import (DepthEditError, build_compact_model_root, candidate_indices, inspect_stack,
                    propose_removal, verify_compact_transformer)
from .depth_config import EXPERIMENT_ID, DepthExperimentConfig
from .image_metrics import aggregate, compare
from .paths import confine
from .safetensors_io import collect_sources
from .sensitivity import (bypass_blocks, leave_one_out_images, measure_residual_contributions,
                          seed_variation_reference, to_sensitivities)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
MODEL_NAME = "FLUX.2-klein-4B"
SIBLING_MODEL_DIRS = ("taef2", "RIFE-safetensors")


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------
def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_fixtures(manifest_path, fixtures_root=None) -> dict:
    manifest_path = Path(manifest_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(fixtures_root) if fixtures_root else PROJECT / data["root"]
    out = {"root": str(root), "known_gap": data.get("_known_gap")}
    for split in ("calibration", "validation"):
        pairs = []
        for entry in data[split]:
            person = root / "people" / entry["person"]
            garment = root / "garments" / entry["garment"]
            for required in (person, garment):
                if not required.is_file():
                    raise FileNotFoundError(f"missing {split} fixture: {required}")
            pairs.append({**entry, "split": split, "person_path": person, "garment_path": garment,
                          "person_sha256": sha_file(person), "garment_sha256": sha_file(garment)})
        if not pairs:
            raise ValueError(f"{split} set is empty")
        out[split] = pairs
    overlap = {p["label"] for p in out["calibration"]} & {p["label"] for p in out["validation"]}
    if overlap:
        raise ValueError(f"calibration and validation share labels: {sorted(overlap)}")
    return out


def fixture_hashes(pairs) -> dict:
    return {p["label"]: {"person": p["person_sha256"], "garment": p["garment_sha256"]} for p in pairs}


# --------------------------------------------------------------------------
# runtime helpers
# --------------------------------------------------------------------------
def _mem():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return {"max_allocated_mib": torch.cuda.max_memory_allocated() // 2 ** 20,
                    "max_reserved_mib": torch.cuda.max_memory_reserved() // 2 ** 20}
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


def _device_name():
    try:
        import torch
        return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _device_total_mib():
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.get_device_properties(0).total_memory) // 2 ** 20
    except Exception:
        pass
    return None


def default_inference_factory(models_root: str, status_log: str, *, compile_models: bool):
    """Build the inherited V2 runtime against an arbitrary model root."""
    import tempfile

    from experiments.lower_gpu.bench_runner import build_subprocess_config, link_models
    from experiments.lower_gpu.config import ExperimentConfig as V2Config
    from experiments.lower_gpu.runtime import LowerGpuInference

    from .runner import load_v2_reference

    v2_ref = load_v2_reference()
    tmp = Path(tempfile.mkdtemp(prefix="v3_depth_v2ref_")) / "experiment.json"
    tmp.write_text(json.dumps(v2_ref), encoding="utf-8")
    fluxrt_dir = os.environ.get("FLUXRT_DIR", "/opt/FluxRT")
    link_models(models_root, fluxrt_dir)
    os.chdir(fluxrt_dir)
    cfg = build_subprocess_config(models_root, int8=False)
    cfg["compile_models"] = False  # compile is applied explicitly after any edit

    class _V:
        def __init__(s, v):
            s.value = v

    inf = LowerGpuInference(config=cfg, input_shared_tensor_name="v3_depth_in",
                            output_batch_shared_tensor_name="v3_depth_out",
                            pack_is_ready=_V(False), last_processing_time=_V(0.0),
                            experiment_config=V2Config.read(tmp), status_log_path=status_log)
    inf.init_process_state()
    inf.load_models()
    if compile_models:
        from .runner import production_compile
        production_compile(inf)
    return inf


def make_generator(inference, bench):
    """``generate(pair, seed=...) -> uint8 RGB frame``, deterministic per seed."""
    ref_res = inference.config["reference_image_resolution"]
    size = {"width": inference.resolution["width"], "height": inference.resolution["height"]}
    cache = {}

    def generate(pair, seed: int):
        key = str(pair["garment_path"])
        if cache.get("garment") != key:
            inference.reference_image = bench.load_garment(pair["garment_path"], ref_res)
            cache["garment"] = key
        inference.previous_frame = None
        inference.process_state["seed"] = int(seed)
        frame = bench.load_person(pair["person_path"], size)
        out, _ = bench._generate(inference, frame)
        return out

    return generate


# --------------------------------------------------------------------------
# phase: measure
# --------------------------------------------------------------------------
def phase_measure(cfg: DepthExperimentConfig, out_dir: Path, models_root: str, *,
                  fixtures=None, inference_factory=default_inference_factory, bench=None,
                  log=print) -> dict:
    out_dir = confine(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if bench is None:
        from experiments.lower_gpu import bench_runner as bench
    fixtures = fixtures or load_fixtures(HERE / cfg.fixtures_manifest)
    cal = fixtures["calibration"]

    _reset()
    inference = inference_factory(models_root, str(out_dir / "status.jsonl"), compile_models=False)
    load_peak = _mem()
    inference.update_prompt_embeds(bench.TRYON_PROMPT)
    generate = make_generator(inference, bench)
    stack = cfg.depth.stack
    transformer = inference.transformer
    blocks = getattr(transformer, stack)
    count = len(blocks)
    log(f"[measure] {stack}: {count} blocks; {len(cal)} calibration pairs")

    # 1. the model's own variation band
    seed_ref = seed_variation_reference(generate, cal, cfg.seed, cfg.seed_reference)
    log(f"[measure] seed-variation reference rmse_full = {seed_ref['reference_delta']}")

    # 2. activation statistic over a full generation
    first = cal[0]
    residual = measure_residual_contributions(
        transformer, stack, lambda: generate(first, cfg.seed), samples=cfg.calibration_frames)

    # 3. leave-one-out image deltas (the criterion selection uses)
    cands = candidate_indices(count, cfg.depth)
    loo = leave_one_out_images(transformer, stack, generate, cal, cands, cfg.seed,
                               progress=lambda i, r: log(f"[measure] bypass block {i}: "
                                                         f"rmse_full={r['aggregate'].get('mean_rmse_full'):.4f}"))
    sens = to_sensitivities(residual, loo)

    # 4. k-staircase on the calibration set only
    baseline_images = loo["baseline_images"]
    staircase, chosen_k, chosen = [], None, None
    for k in cfg.depth.staircase:
        try:
            proposal = propose_removal(sens, cfg.depth, count, k,
                                       seed_reference_delta=seed_ref["reference_delta"])
        except DepthEditError as e:
            staircase.append({"k": k, "status": "not_proposable", "reason": str(e)})
            break
        per_pair = {}
        with bypass_blocks(transformer, stack, proposal["remove"]):
            for pair in cal:
                per_pair[pair["label"]] = compare(baseline_images[pair["label"]], generate(pair, cfg.seed))
        agg = aggregate(per_pair)
        gates = screening_gates(agg, seed_ref["aggregate"], cfg.acceptance)
        staircase.append({"k": k, "remove": proposal["remove"], "status": "measured",
                          "aggregate": agg, "screening_gates": gates, "proposal": proposal})
        log(f"[measure] k={k} remove={proposal['remove']} rmse_full={agg.get('mean_rmse_full'):.4f} "
            f"screen_pass={gates['pass']}")
        if gates["pass"]:
            chosen_k, chosen = k, proposal
        else:
            break

    # 5. storage-target gate BEFORE any expensive build/bench. A candidate that
    #    passed screening but is below the declared target is recorded as
    #    evidence and then refused, so the remaining paid phases never run.
    storage = projected_storage(models_root, transformer, stack, chosen["remove"] if chosen else [])
    outcome = "candidate_selected" if chosen else "no_candidate_passed_screening"
    best_passing = chosen
    if chosen is not None:
        red = storage.get("reduction")
        if red is None:
            outcome, chosen = "storage_not_verifiable", None
        elif red < cfg.acceptance.min_storage_reduction:
            outcome, chosen = "below_storage_target", None
    log(f"[measure] outcome={outcome} projected_storage={storage}")

    decision = {
        "namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "phase": "measure",
        "fluxrt_revision": FLUXRT_REVISION, "config_fingerprint": cfg.fingerprint(),
        "config_identity": cfg.identity(), "device": _device_name(),
        "models_root": str(models_root), "stack": stack, "block_count": count,
        "candidate_blocks": cands, "protected_blocks": sorted(set(range(count)) - set(cands)),
        "calibration_fixtures": fixture_hashes(cal),
        "seed_variation_reference": {k: v for k, v in seed_ref.items() if k != "per_pair"},
        "seed_variation_per_pair": seed_ref["per_pair"],
        "residual_contributions": residual,
        "leave_one_out": {str(i): {"aggregate": r["aggregate"], "seconds": r["seconds"]}
                          for i, r in loo["per_block"].items()},
        "sensitivities": [s.to_dict() for s in sens],
        "staircase": [{k: v for k, v in step.items() if k != "proposal"} for step in staircase],
        "selected_k": chosen_k if chosen else None,
        "selected_blocks": chosen["remove"] if chosen else [],
        "selection_proposal": chosen,
        "best_passing_k": chosen_k,
        "best_passing_blocks": best_passing["remove"] if best_passing else [],
        "projected_storage": storage,
        "min_storage_reduction": cfg.acceptance.min_storage_reduction,
        "outcome": outcome,
        "memory": {"uncompiled_load_peak": load_peak},
        "caveats": [
            "Measured uncompiled; no timing claim may be made from this phase.",
            "Screening gates are diagnostics; the paired gallery review decides fidelity.",
            "Selection used calibration fixtures only; validation fixtures were not seen here.",
        ],
    }
    (out_dir / "decision.json").write_text(json.dumps(decision, indent=2, default=str) + "\n", encoding="utf-8")
    for label, img in baseline_images.items():
        bench._save_png(out_dir / "calibration_baseline" / f"{label}.png", img)
    return decision


def projected_storage(models_root, transformer, stack: str, remove) -> dict:
    """Transformer storage reduction that removing ``remove`` would give.

    Read from the checkpoint headers when the transformer folder is available
    (the real run), otherwise from the live module's parameters. If neither is
    possible the reduction is ``None`` and the caller must refuse: a candidate
    whose size saving cannot be verified is not worth paying to benchmark.
    """
    remove = sorted(set(int(i) for i in remove))
    try:
        inv = checkpoint_inventory(str(models_root))
    except Exception:  # noqa: BLE001 - absent/odd folder: fall back below
        inv = {"present": False}
    if inv.get("present"):
        sources = collect_sources(sorted(Path(inv["dir"]).glob("*.safetensors")))
        info = inspect_stack(sources, stack)
        removed_b = sum(info["per_block"][i]["bytes"] for i in remove if i in info["per_block"])
        removed_p = sum(info["per_block"][i]["params"] for i in remove if i in info["per_block"])
        return {"source": "checkpoint_header", "removed_bytes": removed_b, "base_bytes": info["checkpoint_bytes"],
                "removed_params": removed_p, "base_params": info["checkpoint_params"],
                "reduction": removed_b / info["checkpoint_bytes"] if info["checkpoint_bytes"] else None}
    try:
        total = sum(p.numel() for p in transformer.parameters())
        blocks = getattr(transformer, stack)
        removed_p = sum(p.numel() for i in remove for p in blocks[i].parameters())
    except Exception:  # noqa: BLE001
        total = 0
    if total > 0:
        return {"source": "module_parameters", "removed_params": removed_p, "base_params": total,
                "reduction": removed_p / total}
    return {"source": "unavailable", "reduction": None}


def screening_gates(agg: dict, seed_agg: dict, acc) -> dict:
    """Compare candidate deltas against the measured seed-variation band."""
    def ratio(key):
        a, b = agg.get(key), seed_agg.get(key)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or b <= 0:
            return None
        return a / b

    checks = {
        "full_frame_within_seed_band": (ratio("mean_rmse_full"), acc.max_full_frame_delta_vs_seed_ratio),
        "garment_band_within_seed_band": (ratio("mean_rmse_garment_band"), acc.max_garment_region_delta_vs_seed_ratio),
        "background_within_seed_band": (ratio("mean_rmse_background"), acc.max_background_region_delta_vs_seed_ratio),
    }
    out = {name: {"ratio": r, "limit": lim, "pass": bool(r is not None and r <= lim)}
           for name, (r, lim) in checks.items()}
    grad = agg.get("worst_gradient_structure_corr")
    out["gradient_structure_preserved"] = {
        "value": grad, "limit": acc.min_gradient_structure_correlation,
        "pass": bool(isinstance(grad, (int, float)) and grad >= acc.min_gradient_structure_correlation)}
    out["pass"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict))
    out["note"] = "screening only; relative to the baseline model's own seed-variation band"
    return out


# --------------------------------------------------------------------------
# phase: build
# --------------------------------------------------------------------------
def build_candidate_models_root(base_models_root, dst_models_root, remove, cfg: DepthExperimentConfig,
                                proposal: dict | None = None) -> dict:
    """Compact transformer + links for the sibling model folders FluxRT needs."""
    base_models_root = Path(base_models_root)
    dst_models_root = confine(Path(dst_models_root))
    dst_models_root.mkdir(parents=True, exist_ok=True)
    prov = build_compact_model_root(base_models_root / MODEL_NAME, dst_models_root / MODEL_NAME,
                                    remove, cfg.depth, proposal=proposal,
                                    extra_provenance={"config_fingerprint": cfg.fingerprint(),
                                                      "experiment_id": EXPERIMENT_ID})
    links = {}
    for name in SIBLING_MODEL_DIRS:
        src, dst = base_models_root / name, dst_models_root / name
        if not src.exists() or dst.exists() or dst.is_symlink():
            links[name] = "missing" if not src.exists() else "already present"
            continue
        try:
            dst.symlink_to(src, target_is_directory=True)
            links[name] = "symlink"
        except (OSError, NotImplementedError) as e:
            links[name] = f"link failed: {e}"
    prov["sibling_model_dirs"] = links
    return prov


def phase_build(cfg: DepthExperimentConfig, decision_path: Path, out_dir: Path, models_root: str,
                *, log=print) -> dict:
    out_dir = confine(out_dir)
    decision = json.loads(Path(decision_path).read_text(encoding="utf-8"))
    if decision.get("config_fingerprint") != cfg.fingerprint():
        raise DepthEditError("decision.json was produced with a different configuration")
    remove = decision.get("selected_blocks") or []
    if not remove or decision.get("outcome") != "candidate_selected":
        raise DepthEditError(f"decision outcome is {decision.get('outcome')!r}; there is nothing to build")
    # Independent re-check of the storage target from the base headers, so a
    # hand-edited decision cannot push a too-small candidate into the bench.
    base_t = Path(models_root) / MODEL_NAME / "transformer"
    info = inspect_stack(collect_sources(sorted(base_t.glob("*.safetensors"))), cfg.depth.stack)
    red = sum(info["per_block"][int(i)]["bytes"] for i in remove) / info["checkpoint_bytes"]
    if red < cfg.acceptance.min_storage_reduction:
        raise DepthEditError(f"removing {remove} saves {red:.2%} of transformer storage, below the declared "
                             f"target {cfg.acceptance.min_storage_reduction:.0%}; refusing to build")
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = build_candidate_models_root(models_root, out_dir / "candidate_models", remove, cfg,
                                       proposal=decision.get("selection_proposal"))
    verify = verify_compact_transformer(out_dir / "candidate_models" / MODEL_NAME / "transformer")
    result = {"namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "phase": "build",
              "candidate_models_root": str(out_dir / "candidate_models"),
              "removed_blocks": remove, "provenance": prov, "verification": verify,
              "weights_changed": True,
              "base_checkpoint_written": False}
    (out_dir / "build_report.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    log(f"[build] wrote {verify['params']} params ({verify['file_bytes']} B), "
        f"removed {remove}, reduction {verify['reduction']['stored_bytes']:.2%}")
    return result


# --------------------------------------------------------------------------
# phase: bench
# --------------------------------------------------------------------------
def checkpoint_inventory(models_root: str) -> dict:
    tdir = Path(models_root) / MODEL_NAME / "transformer"
    files = sorted(tdir.glob("*.safetensors"))
    if not files:
        return {"present": False, "dir": str(tdir)}
    sources = collect_sources(files)
    info = inspect_stack(sources, "single_transformer_blocks")
    return {"present": True, "dir": str(tdir),
            "files": [{"file": f.name, "bytes": f.stat().st_size} for f in files],
            "serialized_bytes": sum(f.stat().st_size for f in files),
            "tensor_payload_bytes": info["checkpoint_bytes"],
            "params": info["checkpoint_params"],
            "single_blocks": info["count"],
            "config": json.loads((tdir / "config.json").read_text(encoding="utf-8"))}


def phase_bench(cfg: DepthExperimentConfig, label: str, out_dir: Path, models_root: str, *,
                fixtures=None, inference_factory=default_inference_factory, bench=None, log=print) -> dict:
    """Compiled production path on the validation fixtures."""
    out_dir = confine(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if bench is None:
        from experiments.lower_gpu import bench_runner as bench
    fixtures = fixtures or load_fixtures(HERE / cfg.fixtures_manifest)
    val = fixtures["validation"]
    inv = checkpoint_inventory(models_root)
    phases = {}

    _reset()
    t0 = time.perf_counter()
    inference = inference_factory(models_root, str(out_dir / "status.jsonl"), compile_models=True)
    load_s = round(time.perf_counter() - t0, 2)
    phases["load_and_compile_peak"] = _mem()
    log(f"[bench:{label}] loaded+compiled in {load_s}s, peak {phases['load_and_compile_peak']}")

    _reset()
    inference.update_prompt_embeds(bench.TRYON_PROMPT)
    phases["initial_prompt_peak"] = _mem()
    generate = make_generator(inference, bench)

    _reset()
    for _ in range(4):
        generate(val[0], cfg.seed)
    phases["warmup_peak"] = _mem()

    _reset()
    switch_ms = []
    for prompt in bench.PROMPT_SWITCH_SET:
        t = time.perf_counter()
        inference.update_prompt_embeds(prompt)
        switch_ms.append(round((time.perf_counter() - t) * 1000, 1))
    inference.update_prompt_embeds(bench.TRYON_PROMPT)
    phases["prompt_switch_peak"] = _mem()

    _reset()
    pairs, durations, finals = [], [], {}
    for pair in val:
        ms = []
        out_rgb = None
        for _ in range(cfg.steady_frames):
            t = time.perf_counter()
            out_rgb = generate(pair, cfg.seed)
            ms.append(round((time.perf_counter() - t) * 1000, 1))
        finals[pair["label"]] = out_rgb
        png = out_dir / "paired_outputs" / f"{pair['label']}.png"
        bench._save_png(png, out_rgb)
        pairs.append({"pair": pair["label"], "png": str(png),
                      "output_sha256": hashlib.sha256(out_rgb.tobytes()).hexdigest(),
                      "frame_ms_p50": round(statistics.median(ms), 1),
                      "frame_ms_p95": round(sorted(ms)[min(len(ms) - 1, int(len(ms) * 0.95))], 1)})
        durations.extend(ms[1:] or ms)  # drop the first frame after a garment switch
    phases["steady_state_peak"] = _mem()

    # The acceptance scale for the paired report: the UNCHANGED model's own
    # seed-to-seed variation, measured on the same held-out validation pairs
    # (not on calibration pairs). Only the baseline run measures it; the
    # re-seeded PNGs are also shown to the human reviewer as a reference.
    seed_variation = None
    if label == "baseline":
        per_pair = {}
        for pair in val:
            other = generate(pair, cfg.seed_reference)
            bench._save_png(out_dir / "reseed_outputs" / f"{pair['label']}.png", other)
            per_pair[pair["label"]] = compare(finals[pair["label"]], other)
        seed_variation = {"aggregate": aggregate(per_pair), "per_pair": per_pair, "split": "validation",
                          "seed": cfg.seed, "seed_reference": cfg.seed_reference}

    gen_fps = [1000 / d for d in durations if d > 0]
    overall_alloc = max((v["max_allocated_mib"] for v in phases.values()
                         if v and v.get("max_allocated_mib") is not None), default=None)
    overall_res = max((v["max_reserved_mib"] for v in phases.values()
                       if v and v.get("max_reserved_mib") is not None), default=None)
    total = _device_total_mib()
    report = {
        "namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "phase": "bench", "label": label,
        "fluxrt_revision": FLUXRT_REVISION, "status": "ok",
        "config_identity": {"mode": cfg.mode, "label": label, "fixed_quality": FIXED_QUALITY,
                            "seed": cfg.seed, "fixture_hashes": fixture_hashes(val),
                            "device": _device_name(), "precision": str(getattr(inference, "dtype", "unknown")),
                            "fingerprint": cfg.fingerprint()},
        "checkpoint": inv,
        "load": {"models_root": str(models_root), "load_and_compile_seconds": load_s,
                 "full_model_resident_before_use": inv.get("single_blocks"),
                 "note": "a candidate run starts in its own process; the base checkpoint is never loaded here"},
        "memory_peaks": {**phases, "overall": {"max_allocated_mib": overall_alloc,
                                               "max_reserved_mib": overall_res,
                                               "device_total_mib": total,
                                               "headroom_mib": (total - overall_res) if total and overall_res else None}},
        "prompt_switch_ms": switch_ms,
        "pairs": pairs,
        "seed_variation_validation": seed_variation,
        "fps": {"generated_fps_median": round(statistics.median(gen_fps), 2) if gen_fps else None,
                "generated_frame_ms_p50": round(statistics.median(durations), 1) if durations else None,
                "generated_frame_ms_p95": round(sorted(durations)[min(len(durations) - 1, int(len(durations) * 0.95))], 1) if durations else None,
                "interpolation_factor_configured": 2 ** int(inference.config.get("interpolation_exp") or 0),
                "note": "generated = synchronised wall clock per pipeline call; NOT interpolated or delivered FPS"},
    }
    (out_dir / "bench_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("measure", "build", "bench", "report"))
    p.add_argument("--config", type=Path, default=HERE / "depth_experiment.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models-root", default="/models")
    p.add_argument("--decision", type=Path)
    p.add_argument("--label", default="baseline")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    a = p.parse_args(argv)
    out = confine(a.output)
    cfg = DepthExperimentConfig.read(a.config)
    if a.phase == "measure":
        d = phase_measure(cfg, out, a.models_root)
        print(json.dumps({"outcome": d["outcome"], "selected_k": d["selected_k"],
                          "selected_blocks": d["selected_blocks"]}, indent=2))
        return 0 if d["outcome"] == "candidate_selected" else 3
    if a.phase == "build":
        if not a.decision:
            p.error("--decision is required for build")
        r = phase_build(cfg, a.decision, out, a.models_root)
        print(json.dumps({"candidate_models_root": r["candidate_models_root"],
                          "removed_blocks": r["removed_blocks"],
                          "reduction": r["verification"]["reduction"]}, indent=2))
        return 0
    if a.phase == "bench":
        if cfg.mode != ("depth_prune_candidate" if a.label == "candidate" else "baseline"):
            p.error(f"config mode {cfg.mode!r} does not match --label {a.label!r}")
        r = phase_bench(cfg, a.label, out, a.models_root)
        print(json.dumps({"label": a.label, "fps": r["fps"]["generated_fps_median"],
                          "params": r["checkpoint"].get("params")}, indent=2))
        return 0
    from .depth_report import paired_depth_report
    if not (a.baseline and a.candidate and a.decision):
        p.error("--baseline, --candidate and --decision are required for report")
    decision = json.loads(Path(a.decision).read_text(encoding="utf-8"))
    rep = paired_depth_report(json.loads(Path(a.baseline).read_text(encoding="utf-8")),
                              json.loads(Path(a.candidate).read_text(encoding="utf-8")), cfg,
                              decision=decision)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired_depth_report.json").write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(rep["decision"], indent=2))
    return 0 if rep["decision"]["accept_pending_human_review"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
