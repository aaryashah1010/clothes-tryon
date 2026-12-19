"""Free helpers for the lower-GPU experiment: memory sampling + text-encoder identity.

The offload *policy* lives in :class:`experiments.lower_gpu.runtime.LowerGpuInference`
as real methods on the subclass; nothing in this module patches a class at
runtime. These helpers are pulled out so the subclass methods stay small and
so the pure-config tests can exercise the identity helper without importing
torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# text-encoder identity (for cache keys and sanity checks)
# ---------------------------------------------------------------------------


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_encoder_identity(models_path, fluxrt_revision: str) -> dict:
    """Describe the text encoder files precisely enough to key an embedding cache.

    ``models_path`` is the folder passed to FluxRT (e.g. ``/models/FLUX.2-klein-4B``).
    Only the small config / tokenizer files are hashed so the call stays cheap
    even on cold start; weight files are referenced by directory hash of their
    mtimes so any model-folder swap bumps the identity.
    """
    root = Path(models_path)
    text_encoder = root / "text_encoder"
    tokenizer = root / "tokenizer"
    if not text_encoder.is_dir() or not tokenizer.is_dir():
        raise FileNotFoundError(
            f"text_encoder/ and tokenizer/ not found under {root}"
        )
    small = {}
    for folder in (text_encoder, tokenizer):
        for candidate in sorted(folder.glob("*.json")):
            small[str(candidate.relative_to(root))] = _file_sha256(candidate)
    # Also include tokenizer.model (sentencepiece) if present.
    for extra in ("tokenizer.model", "tokenizer.json", "vocab.json"):
        candidate = tokenizer / extra
        if candidate.is_file() and str(candidate.relative_to(root)) not in small:
            small[str(candidate.relative_to(root))] = _file_sha256(candidate)
    # Weights fingerprint: hash sorted (name, size, mtime_ns) tuples rather than
    # weight bytes. Fast and still captures any weight-file swap.
    weight_fingerprint = []
    for candidate in sorted(text_encoder.rglob("*")):
        if candidate.is_file() and candidate.suffix in (".safetensors", ".bin", ".pt"):
            stat = candidate.stat()
            weight_fingerprint.append(
                (str(candidate.relative_to(root)), stat.st_size, stat.st_mtime_ns)
            )
    identity = {
        "fluxrt_revision": fluxrt_revision,
        "config_files": small,
        "weight_fingerprint": weight_fingerprint,
    }
    identity_sha = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {"sha256": identity_sha, "detail": identity}


# ---------------------------------------------------------------------------
# memory sampling
# ---------------------------------------------------------------------------


def _append_line(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def sample_memory() -> dict:
    """Return a snapshot of CUDA memory counters, or ``{}`` if no GPU is visible."""
    try:
        import torch
    except Exception:
        return {}
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_mib": torch.cuda.memory_allocated() // 2**20,
        "reserved_mib": torch.cuda.memory_reserved() // 2**20,
        "max_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "max_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
    }


def record_event(log_path: str, event: str, **fields) -> None:
    _append_line(log_path, {"at": time.time(), "event": event, **fields})


def start_memory_sampler(log_path: str, every_seconds: float) -> threading.Event | None:
    """Start a daemon thread sampling CUDA memory peaks.

    Returns the ``threading.Event`` the caller can ``set()`` to stop the
    sampler. ``None`` is returned when ``every_seconds`` is <= 0 so callers
    can treat "no sampler" and "stopped sampler" the same way.
    """
    if every_seconds <= 0:
        return None
    stop = threading.Event()

    def _loop():
        while not stop.is_set():
            snapshot = sample_memory()
            if snapshot:
                try:
                    _append_line(
                        log_path, {"event": "memory_sample", "at": time.time(), **snapshot}
                    )
                except OSError:
                    pass
            stop.wait(max(0.1, float(every_seconds)))

    threading.Thread(
        target=_loop, daemon=True, name="lower_gpu_memory_sampler"
    ).start()
    return stop


def reset_peak_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
