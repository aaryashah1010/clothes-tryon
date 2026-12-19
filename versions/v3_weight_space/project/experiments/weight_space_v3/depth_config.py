"""Configuration for the SECOND V3 weight-space experiment: measured
depth pruning of FLUX.2-klein-4B single-stream transformer blocks.

This is a separate experiment from the first one (truncated-SVD low-rank
factorization of ``to_qkv_mlp_proj``, rejected on 2026-11-30). ``config.py``,
``wsp.py``, ``analysis.py`` and their reports are left untouched.

Why a separate config class instead of a new mode in ``config.py``: the first
experiment's config fingerprint is part of its recorded provenance, and adding
fields to it would change that fingerprint for an experiment that is finished.

Quality knobs stay locked to the V2 contract (imported from ``config.py``);
they are deliberately not settable here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import ARTIFACT_VERSION, FLUXRT_REVISION, NAMESPACE
from .config import FIXED_QUALITY

EXPERIMENT_ID = "v3-depth-prune-single-blocks"
MODES = ("baseline", "depth_prune_candidate")

# Flux2Transformer2DModel at the pinned revision: the only stack whose blocks
# are a pure residual (h = h + gate * attn(norm(h))) with no per-block state
# outside the block and a length read from len(ModuleList) / config.
PRUNABLE_STACK = "single_transformer_blocks"
STACK_CONFIG_KEY = {"single_transformer_blocks": "num_single_layers",
                    "transformer_blocks": "num_layers"}


@dataclass(frozen=True)
class DepthPruneConfig:
    """Which blocks may be removed and how many."""

    stack: str = PRUNABLE_STACK
    # Ostris / Freepik Flux.1-Lite: removing the first or last block of a FLUX
    # stack is disproportionately damaging. Protect them rather than letting a
    # metric talk us into it.
    protect_first: int = 1
    protect_last: int = 1
    # Evaluated in order; the run stops at the first k that fails the gates and
    # keeps the largest passing k.
    staircase: tuple = (2, 3, 4, 5, 6, 7)
    # Hard safety cap, independent of the staircase.
    max_remove_fraction: float = 0.40
    # How candidate blocks are ranked. "loo_image_delta" ranks by the measured
    # change in the GENERATED IMAGE when that single block is bypassed, which
    # is the quantity we actually care about. "residual_norm" is the cheaper
    # activation statistic (Freepik/Dense2MoE block-MSE) kept for comparison.
    selection_metric: str = "loo_image_delta"
    # Blocks whose single-block bypass already exceeds the seed-variation
    # reference by this factor are never combined into a candidate.
    loo_reject_above_seed_ratio: float = 1.0

    def __post_init__(self):
        if self.stack not in STACK_CONFIG_KEY:
            raise ValueError(f"stack must be one of {sorted(STACK_CONFIG_KEY)}")
        if self.stack != PRUNABLE_STACK:
            raise ValueError("only single_transformer_blocks is supported; double-stream blocks carry the "
                             "text/image split and are excluded from removal by this experiment")
        if self.selection_metric not in ("loo_image_delta", "residual_norm"):
            raise ValueError("selection_metric must be loo_image_delta or residual_norm")
        for name in ("protect_first", "protect_last"):
            v = getattr(self, name)
            if not isinstance(v, int) or not 0 <= v <= 8:
                raise ValueError(f"{name} must be an int in [0, 8]")
        if not self.staircase:
            raise ValueError("staircase must list at least one k")
        ks = list(self.staircase)
        if any(not isinstance(k, int) or k < 1 for k in ks) or ks != sorted(set(ks)):
            raise ValueError("staircase must be strictly increasing positive ints with no duplicates")
        if not 0.0 < self.max_remove_fraction <= 0.5:
            raise ValueError("max_remove_fraction must be in (0, 0.5]")
        if not 0.0 < self.loo_reject_above_seed_ratio <= 10.0:
            raise ValueError("loo_reject_above_seed_ratio must be in (0, 10]")

    @property
    def max_remove(self) -> int:
        return max(self.staircase)


@dataclass(frozen=True)
class AcceptanceConfig:
    """Thresholds fixed BEFORE the run. Never relax these after seeing results.

    ``*_vs_seed_ratio`` thresholds are relative to a reference measured in the
    same session: the baseline model's own output change when only the sampling
    seed changes. That reference is what the deployed model already varies by,
    so it is a defensible scale for "did the edit move the image more than the
    model moves itself". It is a screening gate, not a substitute for the human
    review of the paired gallery, which is decisive.
    """

    min_storage_reduction: float = 0.15          # primary target (>=5 of 20 single blocks)
    stretch_storage_reduction: float = 0.20      # stretch target (>=7 of 20)
    max_generated_fps_regression: float = 0.0    # fewer blocks must not be slower
    min_peak_vram_reduction_mib: int = 512
    max_full_frame_delta_vs_seed_ratio: float = 1.0
    max_garment_region_delta_vs_seed_ratio: float = 1.0
    max_background_region_delta_vs_seed_ratio: float = 0.75
    min_gradient_structure_correlation: float = 0.90
    require_human_gallery_review: bool = True

    def __post_init__(self):
        for name in ("min_storage_reduction", "stretch_storage_reduction"):
            v = getattr(self, name)
            if not 0.0 < float(v) < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if self.stretch_storage_reduction < self.min_storage_reduction:
            raise ValueError("stretch_storage_reduction must be >= min_storage_reduction")
        if not -0.5 <= float(self.max_generated_fps_regression) <= 0.5:
            raise ValueError("max_generated_fps_regression must be in [-0.5, 0.5]")
        if not 0 <= int(self.min_peak_vram_reduction_mib) <= 80_000:
            raise ValueError("min_peak_vram_reduction_mib must be in [0, 80000]")
        for name in ("max_full_frame_delta_vs_seed_ratio", "max_garment_region_delta_vs_seed_ratio",
                     "max_background_region_delta_vs_seed_ratio"):
            if not 0.0 < float(getattr(self, name)) <= 5.0:
                raise ValueError(f"{name} must be in (0, 5]")
        if not 0.0 <= float(self.min_gradient_structure_correlation) <= 1.0:
            raise ValueError("min_gradient_structure_correlation must be in [0, 1]")
        if not self.require_human_gallery_review:
            raise ValueError("human gallery review cannot be switched off in this experiment")


@dataclass(frozen=True)
class DepthExperimentConfig:
    mode: str = "baseline"
    depth: DepthPruneConfig = field(default_factory=DepthPruneConfig)
    acceptance: AcceptanceConfig = field(default_factory=AcceptanceConfig)
    fixtures_manifest: str = "depth_fixtures.json"
    # Seeds: the production seed plus one alternative used ONLY to measure the
    # baseline's own seed-variation reference.
    seed: int = 52
    seed_reference: int = 53
    calibration_frames: int = 1
    steady_frames: int = 12

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.seed == self.seed_reference:
            raise ValueError("seed_reference must differ from seed")
        for name in ("seed", "seed_reference"):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an int")
        if not 1 <= int(self.calibration_frames) <= 8:
            raise ValueError("calibration_frames must be in [1, 8]")
        if not 4 <= int(self.steady_frames) <= 64:
            raise ValueError("steady_frames must be in [4, 64]")
        if not isinstance(self.fixtures_manifest, str) or not self.fixtures_manifest.endswith(".json"):
            raise ValueError("fixtures_manifest must be a .json path")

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
            raise ValueError(f"Unknown depth-experiment settings: {sorted(unknown)}")
        raw_depth = dict(data.pop("depth", {}))
        if "staircase" in raw_depth:
            raw_depth["staircase"] = tuple(raw_depth["staircase"])
        depth = DepthPruneConfig(**raw_depth)
        acceptance = AcceptanceConfig(**data.pop("acceptance", {}))
        return cls(depth=depth, acceptance=acceptance, **data)

    def identity(self) -> dict:
        d = asdict(self)
        d["depth"]["staircase"] = list(self.depth.staircase)
        return {"namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID,
                "artifact_version": ARTIFACT_VERSION, "fluxrt_revision": FLUXRT_REVISION,
                "fixed_quality": FIXED_QUALITY, **d}

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.identity(), sort_keys=True).encode()).hexdigest()

    def describe(self) -> list:
        lines = [f"experiment: {EXPERIMENT_ID}", f"mode: {self.mode}", f"fixed quality: {FIXED_QUALITY}"]
        if self.mode == "baseline":
            lines.append("No weight edit. Unchanged V2 computation; produces the reference images and timings.")
            return lines
        d, a = self.depth, self.acceptance
        lines += [
            f"Edit: remove whole {d.stack} entries from the transformer and write a physically smaller checkpoint.",
            f"      Each removed block is a pure residual branch (h = h + gate*attn(norm(h))), so removal is exactly",
            f"      the identity for that block; no shapes change and no other tensor is touched.",
            f"      Candidates: all blocks except the first {d.protect_first} and last {d.protect_last}.",
            f"      Ranked by {d.selection_metric}, measured on calibration inputs in the same session.",
            f"      Staircase k in {list(d.staircase)}; hard cap {d.max_remove_fraction:.0%} of the stack.",
            f"Accept only if storage reduction >= {a.min_storage_reduction:.0%}, generated-FPS regression "
            f"<= {a.max_generated_fps_regression:.0%}, peak VRAM down >= {a.min_peak_vram_reduction_mib} MiB,",
            f"      image deltas within the measured seed-variation reference, and the human gallery review passes.",
            "Reversible: the base checkpoint is never written; rollback = point the runtime back at it.",
        ]
        return lines
