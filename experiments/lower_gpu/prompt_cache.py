"""On-disk safetensors cache of Qwen3 prompt embeddings.

Entries are keyed on a tuple that includes the FluxRT revision, a SHA-256 of
the text encoder + tokenizer identity (see :func:`offload.text_encoder_identity`),
the prompt, the max sequence length, the output layers and the dtype. Any
change in model files, FluxRT revision or encoder settings forces a recompute.

Each entry stores:

  * ``prompt_embeds``  : [1, L, D] tensor, dtype matches request.
  * ``text_ids``       : [1, L, 3] int64 tensor (FLUX uses 3-D positional ids).

Loaded tensors are validated before use (shape, dtype, finite values); a bad
file is reported as a cache miss and the caller recomputes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ENTRY_MAX_BYTES = 128 * 1024 * 1024  # 128 MiB; ~5x a reasonable per-prompt upper bound.
EXPECTED_TEXT_ID_FEATURES = 3  # FLUX 3-D rotary position ids.


def _canonical_out_layers(out_layers) -> list[int]:
    return [int(x) for x in out_layers]


def cache_key(prompt: str, *, max_sequence_length: int, out_layers,
              dtype_str: str, text_encoder_sha256: str,
              fluxrt_revision: str) -> str:
    payload = {
        "fluxrt_revision": fluxrt_revision,
        "text_encoder_sha256": text_encoder_sha256,
        "prompt": prompt,
        "max_sequence_length": int(max_sequence_length),
        "out_layers": _canonical_out_layers(out_layers),
        "dtype": dtype_str,
        "cache_schema_version": 2,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def entry_path(cache_dir, key: str) -> Path:
    return Path(cache_dir) / f"{key}.safetensors"


def _validate_tensors(prompt_embeds, text_ids, dtype_str: str) -> None:
    import torch
    if prompt_embeds.ndim != 3 or prompt_embeds.shape[0] != 1:
        raise ValueError(
            f"prompt_embeds has unexpected shape {tuple(prompt_embeds.shape)};"
            " expected (1, L, D)"
        )
    if str(prompt_embeds.dtype) != dtype_str:
        raise ValueError(
            f"prompt_embeds dtype {prompt_embeds.dtype} differs from expected {dtype_str}"
        )
    if not torch.isfinite(prompt_embeds).all():
        raise ValueError("prompt_embeds contains non-finite values")
    if text_ids.ndim != 3 or text_ids.shape[0] != 1 or text_ids.shape[-1] != EXPECTED_TEXT_ID_FEATURES:
        raise ValueError(
            f"text_ids has unexpected shape {tuple(text_ids.shape)}; "
            f"expected (1, L, {EXPECTED_TEXT_ID_FEATURES})"
        )
    if text_ids.dtype != torch.int64:
        raise ValueError(f"text_ids dtype {text_ids.dtype} is not int64")


def load_entry(cache_dir, key: str, *, device: str, dtype_str: str,
               text_encoder_sha256: str):
    """Return ``(prompt_embeds, text_ids)`` on ``device`` or ``None`` on miss.

    Validates the loaded tensors and the metadata SHA. Invalid or stale
    entries are treated as a cache miss (the caller recomputes). The entry
    file is NOT deleted so a human can inspect it after the run.
    """
    path = entry_path(cache_dir, key)
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > ENTRY_MAX_BYTES:
            raise ValueError(f"cache entry {path} exceeds {ENTRY_MAX_BYTES} bytes")
        from safetensors import safe_open  # type: ignore
        from safetensors.torch import load_file  # type: ignore
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("text_encoder_sha256") != text_encoder_sha256:
            raise ValueError("text encoder identity does not match")
        data = load_file(str(path), device=device)
        if set(data) != {"prompt_embeds", "text_ids"}:
            raise ValueError(f"unexpected keys {sorted(data)}")
        _validate_tensors(data["prompt_embeds"], data["text_ids"], dtype_str)
        return data["prompt_embeds"], data["text_ids"]
    except Exception:
        # Treat any load failure as a miss; the caller decides whether to log.
        return None


def save_entry(cache_dir, key: str, prompt_embeds, text_ids, *,
               prompt: str, max_sequence_length: int, out_layers,
               dtype_str: str, text_encoder_sha256: str,
               fluxrt_revision: str) -> None:
    """Persist both tensors atomically.

    Tensors are moved to CPU before saving so entries are portable across
    GPU architectures within a FluxRT revision. The caller is responsible
    for passing tensors whose shapes/dtypes are the ones the pipeline uses.
    """
    from safetensors.torch import save_file  # type: ignore
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    final = path / f"{key}.safetensors"
    tmp = final.with_suffix(".safetensors.partial")
    metadata = {
        "fluxrt_revision": fluxrt_revision,
        "text_encoder_sha256": text_encoder_sha256,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "max_sequence_length": str(int(max_sequence_length)),
        "out_layers": ",".join(str(x) for x in _canonical_out_layers(out_layers)),
        "dtype": dtype_str,
        "cache_schema_version": "2",
    }
    tensors = {
        "prompt_embeds": prompt_embeds.detach().to("cpu").contiguous(),
        "text_ids": text_ids.detach().to("cpu").contiguous(),
    }
    save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(final)
