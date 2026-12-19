"""Weight-space program: inspect Linear weights, propose, apply and restore a
low-rank factorization. Core math is numpy so it runs without torch locally;
``torch_adapter.py`` applies the same proposals to a real nn.Module.

Edit = replace W (out x in) with U (out x r) @ V (r x in), r chosen by
retained spectral energy. Params go from out*in to r*(out+in). This is a real
reduction in parameter count, stored bytes and matmul FLOPs for that layer.
It is reversible because the original W is kept read-only in the provenance
bundle. No weights are zeroed, no heads are deleted.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

import numpy as np

from . import ARTIFACT_VERSION, FLUXRT_REVISION, NAMESPACE

EDIT_KIND = "low_rank_svd"


class AnalysisBudgetExceeded(RuntimeError):
    pass


class InvalidFactorsError(ValueError):
    pass


def to_canonical(array) -> np.ndarray:
    a = np.ascontiguousarray(array)
    if a.dtype.kind == "f" and a.dtype != np.float32:
        a = a.astype(np.float32)
    return a


def tensor_sha256(array) -> str:
    a = to_canonical(array)
    return hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()


def checkpoint_identity(named_weights: dict, named_biases: dict | None = None,
                        extra: dict | None = None) -> str:
    """CONTENT hash over every provided weight+bias (canonical bytes) plus layout
    and optional architecture/dtype metadata. Two checkpoints with the same
    layout but different values get different identities."""
    h = hashlib.sha256()
    for name in sorted(named_weights):
        a = to_canonical(named_weights[name])
        h.update(name.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    for name in sorted(named_biases or {}):
        a = to_canonical(named_biases[name])
        h.update(b"bias:" + name.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    if extra:
        h.update(json.dumps(extra, sort_keys=True, default=str).encode())
    return h.hexdigest()


def spectral_energy_rank(w: np.ndarray, threshold: float):
    """Return (rank, retained_energy, singular_values) for the smallest rank
    whose cumulative squared singular energy >= threshold."""
    s = np.linalg.svd(w.astype(np.float64), compute_uv=False)
    energy = np.cumsum(s ** 2)
    total = energy[-1] if energy.size else 0.0
    if total <= 0:
        return 0, 0.0, s
    r = int(np.searchsorted(energy / total, threshold) + 1)
    r = min(r, s.size)
    return r, float(energy[r - 1] / total), s


@dataclass(frozen=True)
class Proposal:
    name: str
    out_features: int
    in_features: int
    rank: int
    retained_energy: float
    original_params: int
    factored_params: int
    savings_ratio: float
    reason: str
    original_sha256: str
    has_bias: bool
    bias_sha256: str | None = None

    def to_dict(self):
        return asdict(self)


def propose(named_weights: dict, cfg, *, biases: dict | None = None) -> list[Proposal]:
    """Scan weights whose name matches cfg.target_pattern and propose edits.

    ``named_weights`` maps 'module.path.weight'-style names to 2-D arrays.
    A proposal is emitted only when it saves >= min_param_savings_ratio at
    the energy threshold and rank <= max_rank_ratio * min(out,in).
    Rejected candidates are returned via ``propose_with_rejections``.
    """
    return propose_with_rejections(named_weights, cfg, biases=biases)[0]


def propose_with_rejections(named_weights: dict, cfg, *, biases: dict | None = None,
                            limits: dict | None = None, loader=None, clock=None):
    """Bounded analysis. ``limits`` keys: max_tensors (scanned), max_elements
    (per tensor), max_seconds (wall). ``loader(name)`` may lazily return the
    array so only one tensor is resident at a time; ``named_weights`` then holds
    (shape, dtype) metadata instead of arrays."""
    import time as _time
    clock = clock or _time.monotonic
    limits = {"max_tensors": 64, "max_elements": 400_000_000, "max_seconds": 1800, **(limits or {})}
    start = clock()
    pattern = re.compile(cfg.target_pattern)
    biases = biases or {}
    proposals, rejections = [], []
    scanned = 0
    for name in sorted(named_weights):
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        if not pattern.search(base):
            continue
        if scanned >= limits["max_tensors"]:
            raise AnalysisBudgetExceeded(f"scanned {scanned} tensors; max_tensors={limits['max_tensors']}")
        if clock() - start > limits["max_seconds"]:
            raise AnalysisBudgetExceeded(f"rank analysis exceeded {limits['max_seconds']} s")
        meta = named_weights[name]
        if loader is not None:
            shape = tuple(meta[0]) if isinstance(meta, (tuple, list)) else tuple(getattr(meta, "shape", ()))
            n_el = int(np.prod(shape)) if shape else 0
            if n_el > limits["max_elements"]:
                rejections.append({"name": base, "reason": f"{n_el} elements exceeds max_elements={limits['max_elements']}"})
                continue
            w = np.asarray(loader(name))
        else:
            w = np.asarray(meta)
            if w.size > limits["max_elements"]:
                rejections.append({"name": base, "reason": f"{w.size} elements exceeds max_elements={limits['max_elements']}"})
                continue
        scanned += 1
        if w.ndim != 2:
            rejections.append({"name": base, "reason": f"not 2-D (shape {w.shape})"})
            continue
        out_f, in_f = w.shape
        r, energy, _ = spectral_energy_rank(w, cfg.energy_threshold)
        r_cap = max(1, int(cfg.max_rank_ratio * min(out_f, in_f)))
        if r > r_cap:
            rejections.append({"name": base, "reason": f"rank {r} needed for energy>={cfg.energy_threshold} exceeds cap {r_cap}; layer is not low-rank enough"})
            continue
        orig = out_f * in_f
        fact = r * (out_f + in_f)
        savings = 1.0 - fact / orig
        if savings < cfg.min_param_savings_ratio:
            rejections.append({"name": base, "reason": f"savings {savings:.1%} < required {cfg.min_param_savings_ratio:.0%}"})
            continue
        proposals.append(Proposal(
            name=base, out_features=out_f, in_features=in_f, rank=r,
            retained_energy=energy, original_params=orig, factored_params=fact,
            savings_ratio=savings,
            reason=f"rank {r} retains {energy:.4f} of spectral energy; saves {savings:.1%} params",
            original_sha256=tensor_sha256(w),
            has_bias=(base + ".bias") in biases,
            bias_sha256=tensor_sha256(biases[base + ".bias"]) if (base + ".bias") in biases else None,
        ))
        if len(proposals) >= cfg.max_edits:
            break
    return proposals, rejections


def factorize(w: np.ndarray, rank: int):
    """Return (U, V) with U (out x r), V (r x in), W ~= U @ V. Float64 math."""
    u, s, vt = np.linalg.svd(w.astype(np.float64), full_matrices=False)
    r = int(rank)
    sq = np.sqrt(s[:r])
    U = u[:, :r] * sq[None, :]
    V = sq[:, None] * vt[:r, :]
    return U, V


def validate_factors(U, V, out_features: int, in_features: int, rank: int) -> None:
    U = np.asarray(U); V = np.asarray(V)
    if U.shape != (out_features, rank) or V.shape != (rank, in_features):
        raise InvalidFactorsError(f"factor shapes {U.shape},{V.shape} != ({out_features},{rank}),({rank},{in_features})")
    if not (np.isfinite(U).all() and np.isfinite(V).all()):
        raise InvalidFactorsError("non-finite values in factors")


def reconstruction_error(w: np.ndarray, U: np.ndarray, V: np.ndarray):
    diff = w.astype(np.float64) - U @ V
    return {"max_abs": float(np.abs(diff).max()), "rel_fro": float(np.linalg.norm(diff) / max(np.linalg.norm(w.astype(np.float64)), 1e-12))}


def selected_identity(named_weights: dict, named_biases: dict | None, names: list) -> str:
    """Content identity restricted to the EDITED layer names (weight+bias)."""
    ws = {n + ".weight": named_weights[n + ".weight"] for n in names}
    bs = {n + ".bias": (named_biases or {})[n + ".bias"] for n in names if (named_biases or {}).get(n + ".bias") is not None}
    return checkpoint_identity(ws, bs)


def build_provenance(proposals: list[Proposal], *, base_identity: str, base_sha256_by_name: dict,
                     seed: int | None = None, calibration_identity: str | None = None,
                     scanned_identity: str | None = None, scanned_names: list | None = None,
                     base_file_sha256: dict | None = None) -> dict:
    return {
        "namespace": NAMESPACE, "artifact_version": ARTIFACT_VERSION,
        "fluxrt_revision": FLUXRT_REVISION, "edit_kind": EDIT_KIND,
        "base_checkpoint_identity": base_identity,
        "identity_scope": "selected_edits",
        "edit_scope_names": [p.name for p in proposals],
        "scanned_identity": scanned_identity, "scanned_scope_names": scanned_names or [],
        "base_file_sha256": base_file_sha256 or {},
        "base_tensor_sha256": {p.name: base_sha256_by_name[p.name] for p in proposals},
        "base_bias_sha256": {p.name: p.bias_sha256 for p in proposals if p.has_bias},
        "edits": [p.to_dict() for p in proposals],
        "seed": seed, "calibration_identity": calibration_identity,
        "total_original_params": sum(p.original_params for p in proposals),
        "total_factored_params": sum(p.factored_params for p in proposals),
    }


class AlreadyEditedError(RuntimeError):
    pass


class WrongCheckpointError(RuntimeError):
    pass


def apply_numpy(named_weights: dict, proposals: list[Proposal], *, base_identity: str, biases: dict | None = None) -> dict:
    """Pure-numpy factorization of the SELECTED proposals.

    ``base_identity`` is the selected-edit identity (weights+biases of the
    proposed layers only), so partial acceptance among scanned layers cannot
    produce a spurious mismatch. Per-tensor SHAs are checked too.
    """
    names = [p.name for p in proposals]
    if selected_identity(named_weights, biases, names) != base_identity:
        raise WrongCheckpointError("selected-edit identity does not match the provenance base checkpoint")
    out = {}
    for p in proposals:
        key = p.name + ".weight"
        if key not in named_weights:
            if p.name + ".U" in named_weights:
                raise AlreadyEditedError(f"{p.name} already factored")
            raise WrongCheckpointError(f"missing tensor {key}")
        w = np.asarray(named_weights[key])
        if tensor_sha256(w) != p.original_sha256:
            raise WrongCheckpointError(f"{key} content differs from the proposal's original")
        U, V = factorize(w, p.rank)
        out[p.name] = {"U": U.astype(w.dtype), "V": V.astype(w.dtype), "error": reconstruction_error(w, U, V)}
    return out


def restore_numpy(edited: dict, originals: dict, provenance: dict) -> dict:
    """Rebuild original W from saved read-only originals; verify hashes."""
    restored = {}
    for p in provenance["edits"]:
        name = p["name"]
        w = np.asarray(originals[name + ".weight"])
        if tensor_sha256(w) != provenance["base_tensor_sha256"][name]:
            raise WrongCheckpointError(f"saved original for {name} does not match provenance hash")
        restored[name + ".weight"] = w
    return restored
