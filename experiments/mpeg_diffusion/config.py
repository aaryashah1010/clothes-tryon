"""Dependency-free configuration and exact token accounting (not a speed estimate)."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from . import ARTIFACT_VERSION, FLUXRT_REVISION


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "baseline"
    width: int = 768
    height: int = 432
    steps: int = 2
    lr_warmup_steps: int = 1
    hr_box: tuple = (0.25, 0.0, 0.75, 1.0)
    feather_tokens: int = 1
    reference_width: int = 512
    reference_height: int = 512
    tiny_vae: bool = True
    upscaler: str = "vae_roundtrip"
    maps_path: str | None = None
    seed: int = 52

    def __post_init__(self):
        if self.mode not in ("baseline", "mixed"):
            raise ValueError("mode must be baseline or mixed")
        for name in ("width", "height", "reference_width", "reference_height"):
            value = getattr(self, name)
            if type(value) is not int or value % 16 or not 64 <= value <= 1024:
                raise ValueError(f"{name} must be a multiple of 16 between 64 and 1024")
        if type(self.steps) is not int or not 2 <= self.steps <= 8:
            raise ValueError("steps must be an integer from 2 to 8")
        if type(self.lr_warmup_steps) is not int or not 1 <= self.lr_warmup_steps < self.steps:
            raise ValueError("Need at least one LR warmup and one mixed step")
        if len(self.hr_box) != 4 or not all(math.isfinite(v) for v in self.hr_box):
            raise ValueError("hr_box must contain four finite normalized coordinates")
        x0, y0, x1, y1 = self.hr_box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("hr_box must satisfy 0 <= left < right <= 1 and top < bottom")
        if type(self.feather_tokens) is not int or not 0 <= self.feather_tokens <= 4:
            raise ValueError("feather_tokens must be an integer from 0 to 4")
        if self.tiny_vae is not True or self.upscaler != "vae_roundtrip":
            raise ValueError("This first prototype requires tiny_vae=true and upscaler=vae_roundtrip")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a nonnegative 63-bit integer")

    @classmethod
    def read(cls, path):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
        if "hr_box" in data:
            data["hr_box"] = tuple(data["hr_box"])
        if data.get("maps_path"):
            data["maps_path"] = str((path.parent / data["maps_path"]).resolve())
        return cls(**data)

    def calibration_identity(self):
        # ROI/feather do not change the native LR/HR teacher distributions.
        return {
            "artifact_version": ARTIFACT_VERSION,
            "fluxrt_revision": FLUXRT_REVISION,
            "width": self.width, "height": self.height,
            "reference_width": self.reference_width,
            "reference_height": self.reference_height,
            "steps": self.steps, "lr_warmup_steps": self.lr_warmup_steps,
            "tiny_vae": self.tiny_vae, "upscaler": self.upscaler,
            "key_space": "head_normalized_pre_rope",
            "layout": "text,lr_target,hr_roi,camera_reference,garment_reference",
            "map_type": "per_layer_per_head_affine_four_children",
            "compile_models": False,
        }

    def fingerprint(self):
        raw = json.dumps(self.calibration_identity(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()

    def require_maps(self):
        if not self.maps_path or not Path(self.maps_path).is_file():
            raise ValueError("Mixed mode requires fitted FLUX maps; calibrate first. No identity-map fallback.")


class TokenPlan:
    """Fixed target ROI; full camera/garment references are never downsampled here.

    Ceil division handles the 27-row target grid at 432 pixels. A last LR cell
    can have fewer than four HR children; no padded child enters attention.
    """

    def __init__(self, config):
        self.config = config
        self.hr_h, self.hr_w = config.height // 16, config.width // 16
        self.lr_h, self.lr_w = (self.hr_h + 1) // 2, (self.hr_w + 1) // 2
        self.hr_count = self.hr_h * self.hr_w
        self.lr_count = self.lr_h * self.lr_w
        x0, y0, x1, y1 = config.hr_box
        self.box = (
            math.floor(x0 * self.hr_w), math.floor(y0 * self.hr_h),
            math.ceil(x1 * self.hr_w), math.ceil(y1 * self.hr_h),
        )
        left, top, right, bottom = self.box
        self.hr_index = [r * self.hr_w + c for r in range(top, bottom) for c in range(left, right)]
        self.parent = [(r // 2) * self.lr_w + c // 2 for r in range(self.hr_h) for c in range(self.hr_w)]
        self.child = [(r % 2) * 2 + c % 2 for r in range(self.hr_h) for c in range(self.hr_w)]
        self.parent_child = [p * 4 + c for p, c in zip(self.parent, self.child)]

    def report(self, text_tokens=512):
        garment = (self.config.reference_height // 16) * (self.config.reference_width // 16)
        references = self.hr_count + garment  # camera itself is also a full reference
        baseline = text_tokens + self.hr_count + references
        low = text_tokens + self.lr_count + references
        mixed = low + len(self.hr_index)
        total = self.config.lr_warmup_steps * low + (self.config.steps - self.config.lr_warmup_steps) * mixed
        return {
            "target_hr_grid": [self.hr_h, self.hr_w],
            "target_lr_grid": [self.lr_h, self.lr_w],
            "snapped_hr_box_tokens": list(self.box),
            "target_hr_tokens": self.hr_count, "target_lr_tokens": self.lr_count,
            "selected_hr_tokens": len(self.hr_index),
            "camera_reference_tokens": self.hr_count, "garment_reference_tokens": garment,
            "text_tokens": text_tokens, "baseline_tokens_per_step": baseline,
            "warmup_tokens_per_step": low, "mixed_tokens_per_step": mixed,
            "projection_token_ratio_all_steps": total / (self.config.steps * baseline),
            "note": "Projection/MLP token counts only. Dual attention, full virtual HR K/V, maps and extra VAE round trips cost time. This is NOT a speedup prediction.",
        }
