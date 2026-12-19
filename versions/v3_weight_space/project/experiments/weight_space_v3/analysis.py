"""Stage-1 CPU analysis: real-checkpoint inventory + bounded rank analysis.

Reads safetensors metadata first, loads ONE selected tensor at a time, runs
each SVD in a killable child process under a parent-enforced deadline, writes
partial diagnostics after every tensor, and (if anything is accepted) saves
the derivative + rollback bundles with full base-file SHA-256s.

No torch required: safetensors headers are parsed directly; BF16 payloads
are decoded to float32 numpy. No GPU, no network, no Modal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import struct
import time
from pathlib import Path

import numpy as np

from . import FLUXRT_REVISION
from .config import ExperimentConfig
from .inventory import inventory_from_header, read_safetensors_header
from .serialize import save_bundle
from .wsp import (AnalysisBudgetExceeded, Proposal, build_provenance, checkpoint_identity, factorize,
                  reconstruction_error, selected_identity, spectral_energy_rank, tensor_sha256)

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parents[1]


class AnalysisTimeout(RuntimeError):
    pass


from .paths import confine  # noqa: E402


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _bf16_to_f32(buf: bytes) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return u16.view(np.float32)


def load_tensor(st_path: Path, name: str, header: dict) -> np.ndarray:
    """Load exactly one tensor from a safetensors file as float32 numpy."""
    meta = header[name]
    begin, end = meta["data_offsets"]
    with open(st_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(8 + n + begin)
        buf = f.read(end - begin)
    dt = meta["dtype"]
    if dt == "BF16":
        arr = _bf16_to_f32(buf)
    elif dt == "F16":
        arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
    elif dt == "F32":
        arr = np.frombuffer(buf, dtype=np.float32)
    else:
        raise ValueError(f"unsupported dtype {dt} for {name}")
    return arr.reshape(meta["shape"]).copy()


def _svd_worker(w, threshold, conn):
    try:
        r, energy, _ = spectral_energy_rank(w, threshold)
        conn.send({"rank": r, "energy": energy})
    except Exception as e:  # pragma: no cover
        conn.send({"error": repr(e)})
    finally:
        conn.close()


def bounded_rank(w: np.ndarray, threshold: float, seconds: float):
    """Run spectral analysis in a child process; kill it if it exceeds ``seconds``."""
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_svd_worker, args=(w, threshold, child), daemon=True)
    proc.start(); child.close()
    if parent.poll(seconds):
        result = parent.recv(); proc.join(5)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["rank"], result["energy"]
    proc.terminate(); proc.join(5)
    if proc.is_alive():
        proc.kill(); proc.join(5)
    raise AnalysisTimeout(f"SVD exceeded {seconds} s and was terminated")


def analyze(cfg: ExperimentConfig, models_root: Path, out_dir: Path, *, max_tensors: int,
            max_elements: int, max_seconds_total: float, max_seconds_per_tensor: float,
            transformer_subdir="FLUX.2-klein-4B/transformer", bounded_rank_fn=bounded_rank) -> dict:
    if cfg.mode != "wsp_candidate":
        raise SystemExit(f"mode={cfg.mode!r}: analysis is an edit operation; set mode=wsp_candidate")
    out_dir = confine(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    tdir = Path(models_root) / transformer_subdir
    files = sorted(tdir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors under {tdir}")
    import re
    pattern = re.compile(cfg.wsp.target_pattern)
    report = {"stage": "cpu_rank_analysis", "fluxrt_revision": FLUXRT_REVISION, "config_fingerprint": cfg.fingerprint(),
              "transformer_dir": str(tdir), "files": [], "inventory": {}, "scanned": [], "rejected": [], "accepted": [],
              "limits": {"max_tensors": max_tensors, "max_elements": max_elements,
                         "max_seconds_total": max_seconds_total, "max_seconds_per_tensor": max_seconds_per_tensor},
              "status": "running"}
    partial = out_dir / "analysis_report.json"

    def save():
        report["elapsed_s"] = round(time.monotonic() - start, 1)
        partial.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    headers, file_sha = {}, {}
    total_params = total_bytes = 0
    for f in files:
        h = read_safetensors_header(f); headers[f] = h
        inv = inventory_from_header(h); total_params += inv["params"]; total_bytes += inv["bytes"]
        report["files"].append({"file": f.name, "params": inv["params"], "bytes": inv["bytes"]})
    report["inventory"] = {"transformer_params": total_params, "transformer_bytes": total_bytes, "gib": round(total_bytes / 2**30, 3)}
    save()
    # header-first selection (no payload loaded yet)
    targets = []
    for f, h in headers.items():
        for name, meta in h.items():
            if name == "__metadata__" or not name.endswith(".weight"):
                continue
            base = name[:-7]
            if pattern.search(base) and len(meta["shape"]) == 2:
                targets.append((f, name, base, meta))
    targets.sort(key=lambda t: t[1])
    report["matching_tensors"] = len(targets)
    if len(targets) > max_tensors:
        report["note_truncated"] = f"{len(targets)} match; scanning first {max_tensors}"
        targets = targets[:max_tensors]
    weights, biases, proposals = {}, {}, []
    try:
        for f, name, base, meta in targets:
            if time.monotonic() - start > max_seconds_total:
                raise AnalysisBudgetExceeded(f"total budget {max_seconds_total}s exceeded")
            n_el = int(np.prod(meta["shape"]))
            if n_el > max_elements:
                report["rejected"].append({"name": base, "reason": f"{n_el} elements > max_elements"}); save(); continue
            w = load_tensor(f, name, headers[f])
            out_f, in_f = w.shape
            bname = base + ".bias"
            b = load_tensor(f, bname, headers[f]) if bname in headers[f] else None
            t0 = time.monotonic()
            r, energy = bounded_rank_fn(w, cfg.wsp.energy_threshold, max_seconds_per_tensor)
            svd_s = round(time.monotonic() - t0, 2)
            r_cap = max(1, int(cfg.wsp.max_rank_ratio * min(out_f, in_f)))
            orig = out_f * in_f; fact = r * (out_f + in_f); savings = 1 - fact / orig
            row = {"name": base, "file": f.name, "shape": [out_f, in_f], "dtype": meta["dtype"], "rank_at_threshold": r,
                   "rank_cap": r_cap, "retained_energy": energy, "savings_ratio": savings, "svd_seconds": svd_s}
            report["scanned"].append(row)
            if r > r_cap:
                report["rejected"].append({**row, "reason": "rank exceeds cap; not low-rank enough"})
            elif savings < cfg.wsp.min_param_savings_ratio:
                report["rejected"].append({**row, "reason": f"savings {savings:.1%} below floor"})
            else:
                weights[base + ".weight"] = w
                if b is not None:
                    biases[bname] = b
                proposals.append(Proposal(name=base, out_features=out_f, in_features=in_f, rank=r, retained_energy=energy,
                                          original_params=orig, factored_params=fact, savings_ratio=savings,
                                          reason=f"rank {r} retains {energy:.4f} energy; saves {savings:.1%}",
                                          original_sha256=tensor_sha256(w), has_bias=b is not None,
                                          bias_sha256=tensor_sha256(b) if b is not None else None))
                report["accepted"].append(row)
                if len(proposals) >= cfg.wsp.max_edits:
                    break
            del w
            save()
    except (AnalysisBudgetExceeded, AnalysisTimeout) as e:
        report["status"] = "budget_exceeded"; report["error"] = str(e); save()
        return report
    if not proposals:
        report["status"] = "rejected_no_defensible_edit"; save()
        return report
    # factorize accepted (bounded per tensor as well)
    factors, originals = {}, {}
    for p in proposals:
        w = weights[p.name + ".weight"]
        U, V = factorize(w, p.rank)
        factors[p.name] = {"U": U.astype(np.float32), "V": V.astype(np.float32), "error": reconstruction_error(w, U, V)}
        originals[p.name + ".weight"] = w
        if p.has_bias:
            originals[p.name + ".bias"] = biases[p.name + ".bias"]
    names = [p.name for p in proposals]
    for f in files:
        file_sha[f.name] = _file_sha(f)
    prov = build_provenance(proposals, base_identity=selected_identity(weights, biases, names),
                            base_sha256_by_name={p.name: p.original_sha256 for p in proposals},
                            scanned_identity=checkpoint_identity(weights, biases), scanned_names=sorted(weights),
                            base_file_sha256=file_sha)
    prov["factor_dtype"] = "float32"; prov["source_dtype"] = targets[0][3]["dtype"] if targets else None
    deriv = save_bundle(out_dir / "derivative", factors, prov, originals=None)
    roll = save_bundle(out_dir / "rollback_originals", {}, prov, originals=originals)
    factor_bytes = sum(a.nbytes for fx in factors.values() for a in (fx["U"], fx["V"]))
    report.update({"status": "edit_proposed", "edits": len(proposals), "derivative_bundle": str(deriv),
                   "rollback_bundle": str(roll),
                   "storage": {"factor_file_bytes_f32": factor_bytes, "factor_file_bytes_if_bf16": factor_bytes // 2,
                               "replaced_original_params": sum(p.original_params for p in proposals),
                               "factored_params": sum(p.factored_params for p in proposals),
                               "note": "Derivative still depends on the base checkpoint for unedited tensors; standalone compact checkpoint export is PENDING."},
                   "reconstruction": {p.name: factors[p.name]["error"] for p in proposals}})
    save()
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=HERE / "experiment.json")
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-tensors", type=int, default=24)
    ap.add_argument("--max-elements", type=int, default=200_000_000)
    ap.add_argument("--max-seconds-total", type=float, default=900)
    ap.add_argument("--max-seconds-per-tensor", type=float, default=180)
    a = ap.parse_args()
    out = confine(a.output)
    cfg = ExperimentConfig.read(a.config)
    rep = analyze(cfg, a.models_root, out, max_tensors=a.max_tensors, max_elements=a.max_elements,
                  max_seconds_total=a.max_seconds_total, max_seconds_per_tensor=a.max_seconds_per_tensor)
    print(json.dumps({k: rep.get(k) for k in ("status", "edits", "matching_tensors", "elapsed_s", "error")}, indent=2))
    raise SystemExit({"edit_proposed": 0, "rejected_no_defensible_edit": 3, "budget_exceeded": 4}.get(rep["status"], 1))


if __name__ == "__main__":
    main()
