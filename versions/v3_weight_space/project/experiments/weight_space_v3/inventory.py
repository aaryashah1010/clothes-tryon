"""Parameter/byte inventory from (name, shape, dtype) metadata. No weights needed.

Reads a safetensors header (JSON) or a {name: (shape, dtype)} dict. Groups by
component so the report separates transformer / text encoder / VAE / RIFE.
Runtime residency (activations, allocator reserve, compile caches) is NOT a
weight property and must be measured on a GPU; this module only reports what
is stored on disk and what would be resident if loaded as-is.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "I64": 8, "I32": 4, "BOOL": 1,
               "float32": 4, "float16": 2, "bfloat16": 2, "int8": 1, "uint8": 1, "int64": 8, "int32": 4}


def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def inventory_from_header(header: dict) -> dict:
    total_params, total_bytes, per_dtype = 0, 0, {}
    tensors = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        shape = meta["shape"]; dtype = meta["dtype"]
        n = 1
        for s in shape: n *= s
        b = n * DTYPE_BYTES.get(dtype, 0)
        total_params += n; total_bytes += b
        per_dtype[dtype] = per_dtype.get(dtype, 0) + n
        tensors.append({"name": name, "shape": shape, "dtype": dtype, "params": n, "bytes": b})
    return {"tensor_count": len(tensors), "params": total_params, "bytes": total_bytes,
            "gib": round(total_bytes / 2**30, 3), "params_by_dtype": per_dtype, "tensors": tensors}


def inventory_dir(models_root) -> dict:
    """Walk FLUX.2-klein-4B/{transformer,text_encoder,vae}, taef2, RIFE headers."""
    root = Path(models_root)
    groups = {
        "transformer": root / "FLUX.2-klein-4B" / "transformer",
        "text_encoder": root / "FLUX.2-klein-4B" / "text_encoder",
        "vae_full": root / "FLUX.2-klein-4B" / "vae",
        "vae_tiny_taef2": root / "taef2",
        "rife": root / "RIFE-safetensors",
    }
    out = {}
    for group, folder in groups.items():
        if not folder.is_dir():
            out[group] = {"present": False}
            continue
        agg = {"present": True, "params": 0, "bytes": 0, "files": []}
        for st in sorted(folder.glob("*.safetensors")):
            inv = inventory_from_header(read_safetensors_header(st))
            agg["params"] += inv["params"]; agg["bytes"] += inv["bytes"]
            agg["files"].append({"file": st.name, "params": inv["params"], "bytes": inv["bytes"]})
        agg["gib"] = round(agg["bytes"] / 2**30, 3)
        out[group] = agg
    out["note"] = ("Stored bytes only. Runtime residency adds activations, allocator reserve and "
                   "compile caches; measure those on the GPU. Tiny VAE replaces vae_full at runtime.")
    return out
