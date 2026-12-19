"""Save/load edited factors + provenance. Uses .npz locally (no pickle) and
safetensors when available on the GPU box. Never overwrites originals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .wsp import AlreadyEditedError, WrongCheckpointError


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_bundle(directory, factors: dict, provenance: dict, originals: dict | None = None) -> Path:
    """Write factors.npz, provenance.json and (optionally) originals.npz.

    Refuses to overwrite an existing bundle with a different base identity.
    Returns the bundle directory.
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    prov_path = d / "provenance.json"
    if prov_path.exists():
        existing = json.loads(prov_path.read_text(encoding="utf-8"))
        if existing.get("base_checkpoint_identity") != provenance["base_checkpoint_identity"]:
            raise WrongCheckpointError("bundle directory already holds edits for a different base checkpoint")
        raise AlreadyEditedError("bundle already exists; choose a new directory instead of overwriting")
    arrays = {}
    for name, parts in factors.items():
        arrays[f"{name}.U"] = np.ascontiguousarray(parts["U"])
        arrays[f"{name}.V"] = np.ascontiguousarray(parts["V"])
    np.savez(d / "factors.npz", **arrays)  # allow_pickle False on load
    if originals:
        np.savez(d / "originals.npz", **{k: np.ascontiguousarray(v) for k, v in originals.items()})
    prov = dict(provenance)
    prov["files"] = {p.name: _sha(p) for p in d.iterdir() if p.is_file() and p.name != "provenance.json"}
    prov_path.write_text(json.dumps(prov, indent=2, default=str) + "\n", encoding="utf-8")
    return d


def load_bundle(directory):
    d = Path(directory)
    prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
    for name, sha in prov.get("files", {}).items():
        if _sha(d / name) != sha:
            raise WrongCheckpointError(f"bundle file {name} hash mismatch")
    with np.load(d / "factors.npz", allow_pickle=False) as z:
        factors = {}
        for key in z.files:
            name, part = key.rsplit(".", 1)
            factors.setdefault(name, {})[part] = z[key]
    originals = None
    if (d / "originals.npz").is_file():
        with np.load(d / "originals.npz", allow_pickle=False) as z:
            originals = {k: z[k] for k in z.files}
    return factors, prov, originals
