"""Quantization compatibility audit. Reports, never runs a quantizer.

Facts recorded from primary sources (checked 2026-11-27, see README):
- FluxRT pinned revision exposes ONE reduced-precision path: optimum-quanto
  INT8 via ``enable_int8_quantization`` + a separate FLUX.2-klein-4B-int8
  folder (quantized_flux2.py). It has no FP8 or NVFP4 load path.
- black-forest-labs/FLUX.2-klein-4b-fp8 and -nvfp4 are Diffusers/ComfyUI
  checkpoints. Loading them in FluxRT requires either (a) dequantizing to
  BF16 at load (no memory saving at runtime, only download size), or (b) a
  new FluxRT transformer path with fp8/nvfp4 kernels. Neither exists at the
  pinned revision.
- Hardware: FP8 e4m3 tensor cores on Ada/Hopper/Blackwell; NVFP4 on Blackwell
  only. L4 is Ada (FP8 ok, no FP4).
This module turns those facts into a structured 'supported/unsupported' answer
for the config's requested format so a run cannot silently pick a path that
does not exist.
"""

from __future__ import annotations

from . import FLUXRT_REVISION

AUDIT = {
    "int8_quanto": {
        "fluxrt_native_path": True,
        "requires": ["FLUX.2-klein-4B-int8 folder on /models", "optimum-quanto"],
        "runtime_arithmetic": "int8 weights dequantized per-matmul by quanto kernels",
        "hardware": "any CUDA",
        "prior_repo_evidence": "tried; 'no help for text, or slower' (cloud_modal/modal_app.py)",
        "status": "supported_but_not_recommended",
    },
    "fp8_e4m3": {
        "fluxrt_native_path": False,
        "requires": ["new FluxRT load/compute path", "Ada/Hopper/Blackwell GPU"],
        "runtime_arithmetic": "native fp8 matmul only with a new kernel path; otherwise dequantize to bf16 (no runtime saving)",
        "hardware": "Ada (SM8.9)+",
        "prior_repo_evidence": None,
        "status": "unsupported_at_pinned_revision",
    },
    "nvfp4": {
        "fluxrt_native_path": False,
        "requires": ["new FluxRT load/compute path", "Blackwell GPU"],
        "runtime_arithmetic": "native fp4 only on Blackwell with a new kernel path",
        "hardware": "Blackwell only",
        "prior_repo_evidence": None,
        "status": "unsupported_at_pinned_revision",
    },
}


class UnsupportedQuantizationError(RuntimeError):
    pass


def audit(fmt: str) -> dict:
    if fmt not in AUDIT:
        raise UnsupportedQuantizationError(f"unknown format {fmt!r}")
    return {"format": fmt, "fluxrt_revision": FLUXRT_REVISION, **AUDIT[fmt]}


def require_supported(fmt: str) -> dict:
    a = audit(fmt)
    if not a["fluxrt_native_path"]:
        raise UnsupportedQuantizationError(
            f"{fmt} has no load/compute path in FluxRT {FLUXRT_REVISION[:8]}; "
            f"requires {a['requires']}. Not running."
        )
    return a
