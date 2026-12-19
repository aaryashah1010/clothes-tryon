"""Validated V3 configuration. Dependency-free (no torch/numpy/Modal at import).

Modes:
  baseline_v2         unchanged local V2 computation (default)
  wsp_candidate       one reversible low-rank factorization edit on matching
                      Linear projections, chosen by measured spectral energy
  quantized_candidate a compatibility-audited reduced-precision checkpoint
                      (reported separately; NOT a WSP result)

Quality knobs (768x432, 2 steps, 512 ref, tiny VAE, interp 2, JPEG 92,
send 20, spatial cache off) are NOT configurable here on purpose.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import ARTIFACT_VERSION, FLUXRT_REVISION, NAMESPACE

MODES = ("baseline_v2", "wsp_candidate", "quantized_candidate")
QUANT_FORMATS = ("fp8_e4m3", "nvfp4", "int8_quanto")

FIXED_QUALITY = {
    "width": 768, "height": 432, "steps": 2, "reference": [512, 512],
    "tiny_vae": True, "interpolation_exponent": 2, "jpeg_quality": 92,
    "send_fps": 20, "spatial_cache": False, "int8": False,
}


@dataclass(frozen=True)
class WspConfig:
    target_pattern: str = r"single_transformer_blocks\.\d+\.attn\.to_qkv_mlp_proj"
    energy_threshold: float = 0.99
    max_rank_ratio: float = 0.5
    min_param_savings_ratio: float = 0.15
    max_edits: int = 20

    def __post_init__(self):
        try:
            re.compile(self.target_pattern)
        except re.error as error:
            raise ValueError(f"target_pattern is not a valid regex: {error}") from error
        if not 0.5 <= self.energy_threshold <= 1.0:
            raise ValueError("energy_threshold must be in [0.5, 1.0]")
        if not 0.0 < self.max_rank_ratio <= 1.0:
            raise ValueError("max_rank_ratio must be in (0, 1]")
        if not 0.0 <= self.min_param_savings_ratio < 1.0:
            raise ValueError("min_param_savings_ratio must be in [0, 1)")
        if not isinstance(self.max_edits, int) or not 1 <= self.max_edits <= 200:
            raise ValueError("max_edits must be an int in [1, 200]")


@dataclass(frozen=True)
class QuantConfig:
    format: str = "fp8_e4m3"
    source_repo: str = "black-forest-labs/FLUX.2-klein-4b-fp8"

    def __post_init__(self):
        if self.format not in QUANT_FORMATS:
            raise ValueError(f"format must be one of {QUANT_FORMATS}")
        if not isinstance(self.source_repo, str) or "/" not in self.source_repo:
            raise ValueError("source_repo must look like 'org/name'")


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "baseline_v2"
    wsp: WspConfig = field(default_factory=WspConfig)
    quantized: QuantConfig = field(default_factory=QuantConfig)
    derivative_dir: str = "artifacts/derivatives"
    report_memory_every_s: float = 5.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not isinstance(self.derivative_dir, str) or not self.derivative_dir:
            raise ValueError("derivative_dir must be a non-empty path string")
        if not 0 <= float(self.report_memory_every_s) <= 60:
            raise ValueError("report_memory_every_s must be in [0, 60]")

    @classmethod
    def read(cls, path):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        data = {k: v for k, v in data.items() if not k.startswith("_")}
        for key in FIXED_QUALITY:
            if key in data:
                raise ValueError(f"{key!r} is a fixed quality setting and cannot be changed in V3 config")
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown V3 settings: {sorted(unknown)}")
        wsp = WspConfig(**data.pop("wsp", {}))
        quant = QuantConfig(**data.pop("quantized", {}))
        if "derivative_dir" in data:
            data["derivative_dir"] = str((path.parent / data["derivative_dir"]).resolve())
        return cls(wsp=wsp, quantized=quant, **data)

    def identity(self):
        return {
            "namespace": NAMESPACE, "artifact_version": ARTIFACT_VERSION,
            "fluxrt_revision": FLUXRT_REVISION, "fixed_quality": FIXED_QUALITY,
            **asdict(self),
        }

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.identity(), sort_keys=True).encode()).hexdigest()

    def describe(self):
        lines = [f"mode: {self.mode}", f"fixed quality: {FIXED_QUALITY}"]
        if self.mode == "baseline_v2":
            lines.append("No weight edit. Unchanged local V2 computation (encoder offload + prompt cache).")
        elif self.mode == "wsp_candidate":
            w = self.wsp
            lines += [
                f"WSP: truncated-SVD low-rank factorization of Linear weights matching /{w.target_pattern}/.",
                f"     Keep rank r so that retained spectral energy >= {w.energy_threshold:.3f} and r <= {w.max_rank_ratio:.2f}*min(in,out).",
                f"     Apply only when params saved >= {w.min_param_savings_ratio:.0%}; at most {w.max_edits} edits.",
                "     Reduces parameter count AND stored bytes AND matmul FLOPs for the edited layers.",
                "     Reversible: originals saved read-only; restore() rebuilds the original Linear.",
                "     Quality effect is UNMEASURED until a paired GPU run exists.",
            ]
        else:
            q = self.quantized
            lines += [
                f"Quantized comparison: {q.format} from {q.source_repo}.",
                "     This is ordinary quantization, reported separately; it is NOT a WSP result.",
                "     Compatibility with the pinned FluxRT graph must be audited first (see quant.py).",
            ]
        return lines
