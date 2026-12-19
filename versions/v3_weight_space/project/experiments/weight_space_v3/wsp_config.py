"""Configuration for V3 experiment 3: weight-space-programmed SwiGLU width
reduction of FLUX.2-klein-4B, with the Claude session as the programmer.

Separate from experiment 1 (``config.py``, SVD, rejected 2026-11-30) and
experiment 2 (``depth_config.py``, deterministic block pruning, not run), so
neither finished/registered experiment's fingerprint changes.

Everything that decides success is fixed HERE, before any GPU session:
the development-screen thresholds the programmer must satisfy before a spec
can be frozen, the final acceptance thresholds, the request budgets and the
pause limits. Nothing in the session or report code can relax them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import ARTIFACT_VERSION, FLUXRT_REVISION, NAMESPACE
from .config import FIXED_QUALITY

EXPERIMENT_ID = "v3-wsp-mlp-width"
MODES = ("baseline", "wsp_candidate")

# FLUX.2-klein-4B transformer/config.json at the pinned revision.
MODEL_DIM = 3072            # num_attention_heads (24) x attention_head_dim (128)
BASE_MLP_HIDDEN = 9216      # int(3072 * mlp_ratio 3.0)
REVIEW_ATTRIBUTES = ("print_text", "garment_identity", "closure", "sleeves", "face", "pose", "background")


@dataclass(frozen=True)
class WidthLimits:
    """What an edit spec may do to the 30 SwiGLU MLPs."""

    # Width after the edit must be a multiple of this. 192 = 3 x 64: divisible
    # by 3 so ``mlp_ratio = hidden / 3072`` is an exact binary fraction (the
    # loader computes ``int(3072 * mlp_ratio)``) and 64-aligned for GEMMs.
    align: int = 192
    # Hard safety cap on the fraction of channels removed from any MLP.
    max_drop_fraction: float = 0.40

    def __post_init__(self):
        if not isinstance(self.align, int) or self.align <= 0 or self.align % 3:
            raise ValueError("align must be a positive multiple of 3")
        if not 0.0 < self.max_drop_fraction <= 0.5:
            raise ValueError("max_drop_fraction must be in (0, 0.5]")


@dataclass(frozen=True)
class SessionBudget:
    """Bounds on the programmer's interactive loop inside ONE GPU session.

    Mirrors the forward-pass budgets of the WSP sources (Takehi et al.;
    Hu et al. arXiv 2611.09382), scaled to an image model: cheap layer-local
    error probes and a much smaller number of full image evaluations.
    """

    max_layer_error_requests: int = 24
    max_image_evaluations: int = 10
    # The GPU idles while the programmer reasons; cap each pause.
    pause_timeout_s: int = 1200
    poll_s: float = 5.0

    def __post_init__(self):
        if not 0 <= int(self.max_layer_error_requests) <= 100:
            raise ValueError("max_layer_error_requests must be in [0, 100]")
        if not 1 <= int(self.max_image_evaluations) <= 30:
            raise ValueError("max_image_evaluations must be in [1, 30]")
        if not 60 <= int(self.pause_timeout_s) <= 3600:
            raise ValueError("pause_timeout_s must be in [60, 3600]")
        if not 0.05 <= float(self.poll_s) <= 60:
            raise ValueError("poll_s must be in [0.05, 60]")


@dataclass(frozen=True)
class DevScreen:
    """A spec may only be FROZEN if its development-split image evaluation in
    the same session met all of these (ratios are to the baseline model's own
    seed-to-seed variation on the same development pairs)."""

    max_mean_full_vs_seed: float = 0.5
    max_worst_garment_vs_seed: float = 1.0
    max_worst_background_vs_seed: float = 0.75
    min_worst_gradient_structure_corr: float = 0.90

    def __post_init__(self):
        for name in ("max_mean_full_vs_seed", "max_worst_garment_vs_seed", "max_worst_background_vs_seed"):
            if not 0.0 < float(getattr(self, name)) <= 2.0:
                raise ValueError(f"{name} must be in (0, 2]")
        if not 0.0 <= float(self.min_worst_gradient_structure_corr) <= 1.0:
            raise ValueError("min_worst_gradient_structure_corr must be in [0, 1]")


@dataclass(frozen=True)
class WspAcceptance:
    """Final acceptance on the held-out FINAL split. Never relaxed after a run."""

    # Declared storage target: a frozen spec below it is refused BEFORE the
    # checkpoint is built or benchmarked.
    min_storage_reduction: float = 0.15
    stretch_storage_reduction: float = 0.20
    max_generated_fps_regression: float = 0.0
    min_peak_vram_reduction_mib: int = 512
    max_mean_full_vs_seed: float = 0.5
    max_worst_full_vs_seed: float = 1.0
    max_worst_garment_vs_seed: float = 1.0
    max_worst_background_vs_seed: float = 0.75
    min_worst_gradient_structure_corr: float = 0.90
    require_human_review: bool = True

    def __post_init__(self):
        for name in ("min_storage_reduction", "stretch_storage_reduction"):
            if not 0.0 < float(getattr(self, name)) < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if self.stretch_storage_reduction < self.min_storage_reduction:
            raise ValueError("stretch_storage_reduction must be >= min_storage_reduction")
        if not -0.5 <= float(self.max_generated_fps_regression) <= 0.5:
            raise ValueError("max_generated_fps_regression must be in [-0.5, 0.5]")
        if not 0 <= int(self.min_peak_vram_reduction_mib) <= 80_000:
            raise ValueError("min_peak_vram_reduction_mib must be in [0, 80000]")
        for name in ("max_mean_full_vs_seed", "max_worst_full_vs_seed", "max_worst_garment_vs_seed",
                     "max_worst_background_vs_seed"):
            if not 0.0 < float(getattr(self, name)) <= 2.0:
                raise ValueError(f"{name} must be in (0, 2]")
        if not 0.0 <= float(self.min_worst_gradient_structure_corr) <= 1.0:
            raise ValueError("min_worst_gradient_structure_corr must be in [0, 1]")
        if not self.require_human_review:
            raise ValueError("human review cannot be switched off in this experiment")


@dataclass(frozen=True)
class WspExperimentConfig:
    mode: str = "baseline"
    limits: WidthLimits = field(default_factory=WidthLimits)
    budget: SessionBudget = field(default_factory=SessionBudget)
    screen: DevScreen = field(default_factory=DevScreen)
    acceptance: WspAcceptance = field(default_factory=WspAcceptance)
    fixtures_manifest: str = "wsp_fixtures.json"
    seed: int = 52
    seed_reference: int = 53
    calibration_frames: int = 1
    steady_frames: int = 12

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not isinstance(self.seed, int) or not isinstance(self.seed_reference, int):
            raise ValueError("seeds must be ints")
        if self.seed == self.seed_reference:
            raise ValueError("seed_reference must differ from seed")
        if not 4 <= int(self.steady_frames) <= 64:
            raise ValueError("steady_frames must be in [4, 64]")
        if not 1 <= int(self.calibration_frames) <= 8:
            raise ValueError("calibration_frames must be in [1, 8]")
        if not isinstance(self.fixtures_manifest, str) or not self.fixtures_manifest.endswith(".json"):
            raise ValueError("fixtures_manifest must be a .json path")

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data = {k: v for k, v in data.items() if not k.startswith("_")}
        for key in FIXED_QUALITY:
            if key in data:
                raise ValueError(f"{key!r} is a fixed quality setting and cannot be changed in V3 config")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown WSP-experiment settings: {sorted(unknown)}")
        sub = {"limits": WidthLimits, "budget": SessionBudget, "screen": DevScreen, "acceptance": WspAcceptance}
        for key, klass in sub.items():
            if key in data:
                data[key] = klass(**data[key])
        return cls(**data)

    def with_mode(self, mode: str) -> "WspExperimentConfig":
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["mode"] = mode
        return WspExperimentConfig(**d)

    def identity(self, *, include_mode: bool = True) -> dict:
        d = asdict(self)
        if not include_mode:
            d.pop("mode")
        return {"namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "artifact_version": ARTIFACT_VERSION,
                "fluxrt_revision": FLUXRT_REVISION, "fixed_quality": FIXED_QUALITY, **d}

    def fingerprint(self, *, include_mode: bool = True) -> str:
        return hashlib.sha256(json.dumps(self.identity(include_mode=include_mode), sort_keys=True).encode()).hexdigest()

    def protocol_fingerprint(self) -> str:
        """Mode-independent: ties the session, the frozen spec, both benches and
        the report to the same pre-registered thresholds and budgets."""
        return self.fingerprint(include_mode=False)
