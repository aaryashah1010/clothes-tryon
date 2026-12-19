"""Weight-space program: measured depth pruning of FLUX.2 single-stream blocks.

It inspects the real checkpoint's tensors, consumes measured per-block output
sensitivity, proposes a specific set of blocks to delete with a stated reason,
and WRITES A PHYSICALLY SMALLER CHECKPOINT: the removed blocks' tensors are
absent from the output file, the surviving blocks are renumbered contiguously,
and ``config.json`` records the smaller ``num_single_layers``.

Why this is structurally safe at the pinned FluxRT revision
(``transformer_flux2.py``, verified by reading the source):

* ``Flux2SingleTransformerBlock.forward`` is a pure residual branch
  ``h = h + mod_gate * attn(norm(h))``; deleting a block is exactly the
  identity for that block.
* The stack is iterated with ``enumerate(self.single_transformer_blocks)`` and
  the KV cache is sized with ``len(self.single_transformer_blocks)``, so the
  depth is read from the module list, not hard-coded.
* Modulation (``single_stream_modulation``) and RoPE are computed once and
  shared by every block, so no per-index parameter is orphaned.
* The only block-index consumer is ``spatial_cache`` (``block_id``), which is
  disabled in our production configuration.

What it does NOT do: it does not retrain, distil or otherwise repair the model
after removal. Published FLUX depth-pruning work (Ostris' block-skip
observations, Freepik's Flux.1-Lite, TinyFusion) pairs removal with recovery
fine-tuning; results there do not transfer to this checkpoint. That is exactly
why selection here is driven by measurements on OUR model and OUR task, and
why the candidate must clear image-level gates before it is believed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import ARTIFACT_VERSION, FLUXRT_REVISION, NAMESPACE
from .depth_config import EXPERIMENT_ID, STACK_CONFIG_KEY, DepthPruneConfig
from .safetensors_io import CopySource, collect_sources, numel, read_header, write_safetensors

EDIT_KIND = "depth_prune_blocks"
PROVENANCE_NAME = "v3_depth_provenance.json"
TRANSFORMER_FILE = "diffusion_pytorch_model.safetensors"
# Components FluxRT loads from the model root besides the transformer.
SIBLING_COMPONENTS = ("scheduler", "text_encoder", "tokenizer", "vae")


class DepthEditError(RuntimeError):
    pass


class AlreadyPrunedError(DepthEditError):
    pass


class WrongCheckpointError(DepthEditError):
    pass


# --------------------------------------------------------------------------
# inspection
# --------------------------------------------------------------------------
def block_index(name: str, stack: str):
    m = re.match(rf"^{re.escape(stack)}\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def group_blocks(tensor_names, stack: str) -> dict:
    """``{block_index: [tensor names]}`` for one stack, sorted by name."""
    out = {}
    for name in tensor_names:
        i = block_index(name, stack)
        if i is not None:
            out.setdefault(i, []).append(name)
    return {i: sorted(v) for i, v in sorted(out.items())}


def inspect_stack(sources: dict, stack: str) -> dict:
    """Per-block parameter/byte accounting straight from the checkpoint."""
    blocks = group_blocks(sources, stack)
    if not blocks:
        raise DepthEditError(f"no tensors matching {stack}.<i>.* in the checkpoint")
    indices = sorted(blocks)
    if indices != list(range(len(indices))):
        raise DepthEditError(f"{stack} indices are not contiguous from 0: {indices}")
    per_block, shapes = {}, {}
    for i, names in blocks.items():
        params = sum(numel(sources[n].shape) for n in names)
        byts = sum(sources[n].size for n in names)
        per_block[i] = {"tensors": names, "params": params, "bytes": byts}
        key = tuple((n.split(f"{stack}.{i}.", 1)[1], tuple(sources[n].shape)) for n in names)
        shapes.setdefault(key, []).append(i)
    if len(shapes) != 1:
        raise DepthEditError(f"{stack} blocks are not homogeneous; removal arithmetic would be wrong: "
                             f"{ {k[0][0]: v for k, v in shapes.items()} }")
    total_params = sum(numel(s.shape) for s in sources.values())
    total_bytes = sum(s.size for s in sources.values())
    return {"stack": stack, "count": len(indices), "per_block": per_block,
            "block_params": per_block[indices[0]]["params"], "block_bytes": per_block[indices[0]]["bytes"],
            "tensors_per_block": len(per_block[indices[0]]["tensors"]),
            "checkpoint_params": total_params, "checkpoint_bytes": total_bytes,
            "stack_params": sum(b["params"] for b in per_block.values()),
            "stack_bytes": sum(b["bytes"] for b in per_block.values())}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockSensitivity:
    """One block's measured contribution. Produced by ``sensitivity.py``."""

    index: int
    residual_norm_ratio: float | None = None     # mean ||out - in|| / ||in|| over calibration
    residual_cosine: float | None = None         # mean cos(in, out)
    loo_image_delta: float | None = None         # mean full-frame RMSE (0-255) when bypassed
    loo_garment_delta: float | None = None
    loo_background_delta: float | None = None
    samples: int = 0

    def to_dict(self):
        return asdict(self)


def candidate_indices(count: int, cfg: DepthPruneConfig) -> list:
    lo, hi = cfg.protect_first, count - cfg.protect_last
    if hi <= lo:
        raise DepthEditError(f"protection leaves no candidate blocks ({count} blocks, "
                             f"protect_first={cfg.protect_first}, protect_last={cfg.protect_last})")
    return list(range(lo, hi))


def rank_blocks(sens: list, cfg: DepthPruneConfig, count: int) -> dict:
    """Order candidate blocks least-important first, by the configured metric."""
    allowed = set(candidate_indices(count, cfg))
    by_index = {s.index: s for s in sens}
    missing = sorted(allowed - set(by_index))
    if missing:
        raise DepthEditError(f"no measurement for candidate blocks {missing}; refusing to rank on partial evidence")
    key = cfg.selection_metric

    def value(s: BlockSensitivity):
        v = s.loo_image_delta if key == "loo_image_delta" else s.residual_norm_ratio
        if v is None:
            raise DepthEditError(f"block {s.index}: {key} was not measured")
        return float(v)

    ranked = sorted((by_index[i] for i in sorted(allowed)), key=lambda s: (value(s), s.index))
    return {"metric": key, "order": [s.index for s in ranked],
            "values": {s.index: value(s) for s in ranked},
            "protected": sorted(set(range(count)) - allowed),
            "measured": {s.index: s.to_dict() for s in sens}}


def propose_removal(sens: list, cfg: DepthPruneConfig, count: int, k: int, *,
                    seed_reference_delta: float | None = None) -> dict:
    """Pick the k least-important candidate blocks, with reasons and guards."""
    if k < 1:
        raise DepthEditError("k must be >= 1")
    cap = int(count * cfg.max_remove_fraction)
    if k > cap:
        raise DepthEditError(f"k={k} exceeds the hard cap of {cap} blocks ({cfg.max_remove_fraction:.0%} of {count})")
    ranking = rank_blocks(sens, cfg, count)
    order = ranking["order"]
    if k > len(order):
        raise DepthEditError(f"k={k} exceeds the {len(order)} unprotected candidate blocks")
    chosen = sorted(order[:k])
    vals = ranking["values"]
    excluded = []
    if seed_reference_delta is not None and cfg.selection_metric == "loo_image_delta":
        limit = float(seed_reference_delta) * cfg.loo_reject_above_seed_ratio
        kept = []
        for i in order:
            (kept if vals[i] <= limit else excluded).append(i)
            if len(kept) == k:
                break
        if len(kept) < k:
            raise DepthEditError(
                f"only {len(kept)} of {k} requested blocks have a single-block bypass delta within "
                f"{limit:.4f} (= {cfg.loo_reject_above_seed_ratio} x the measured seed-variation reference); "
                f"excluded {excluded}")
        chosen = sorted(kept)
    reasons = {i: (f"rank {order.index(i) + 1}/{len(order)} by {ranking['metric']} = {vals[i]:.6g}; "
                   f"block is a pure residual branch, removal is the identity for it")
               for i in chosen}
    return {"k": k, "remove": chosen, "reasons": reasons, "ranking": ranking,
            "excluded_above_seed_reference": excluded,
            "seed_reference_delta": seed_reference_delta}


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------
def remap_names(sources: dict, stack: str, remove: list) -> tuple:
    """Return ``(ordered {new_name: CopySource}, {old: new})`` after removal."""
    removed = set(remove)
    survivors = [i for i in sorted(group_blocks(sources, stack)) if i not in removed]
    new_of_old = {old: new for new, old in enumerate(survivors)}
    mapping, out = {}, {}
    for name in sources:  # preserve the original tensor order for locality
        i = block_index(name, stack)
        if i is None:
            out[name] = sources[name]
            mapping[name] = name
            continue
        if i in removed:
            continue
        new = name.replace(f"{stack}.{i}.", f"{stack}.{new_of_old[i]}.", 1)
        out[new] = sources[name]
        mapping[name] = new
    return out, mapping, new_of_old


def build_compact_transformer(src_dir, dst_dir, remove: list, cfg: DepthPruneConfig, *,
                              proposal: dict | None = None, extra_provenance: dict | None = None) -> dict:
    """Write a standalone, smaller ``transformer/`` directory.

    ``src_dir`` is the read-only original (never written). ``dst_dir`` must not
    already contain a checkpoint. Returns the provenance dict.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    config_path = src_dir / "config.json"
    if not config_path.is_file():
        raise WrongCheckpointError(f"{src_dir} has no config.json; not a diffusers transformer folder")
    files = sorted(src_dir.glob("*.safetensors"))
    if not files:
        raise WrongCheckpointError(f"no safetensors in {src_dir}")
    if (dst_dir / PROVENANCE_NAME).exists():
        raise AlreadyPrunedError(f"{dst_dir} already holds a V3 depth-pruned checkpoint")
    if any(dst_dir.glob("*.safetensors")):
        raise AlreadyPrunedError(f"{dst_dir} already contains safetensors files")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    key = STACK_CONFIG_KEY[cfg.stack]
    sources = collect_sources(files)
    info = inspect_stack(sources, cfg.stack)
    if config.get(key) != info["count"]:
        raise WrongCheckpointError(f"config.json {key}={config.get(key)} disagrees with the "
                                   f"{info['count']} {cfg.stack} found in the weights")
    remove = sorted(set(int(i) for i in remove))
    bad = [i for i in remove if i not in range(info["count"])]
    if bad:
        raise DepthEditError(f"block indices out of range: {bad}")
    protected = sorted(set(range(info["count"])) - set(candidate_indices(info["count"], cfg)))
    hit = [i for i in remove if i in protected]
    if hit:
        raise DepthEditError(f"refusing to remove protected blocks {hit} (protected: {protected})")
    cap = int(info["count"] * cfg.max_remove_fraction)
    if len(remove) > cap:
        raise DepthEditError(f"{len(remove)} removals exceed the hard cap of {cap}")
    if not remove:
        raise DepthEditError("empty removal set; nothing to build")

    kept, mapping, new_of_old = remap_names(sources, cfg.stack, remove)
    dst_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    written = write_safetensors(dst_dir / TRANSFORMER_FILE, kept,
                                metadata={"format": "pt", "v3_experiment": EXPERIMENT_ID,
                                          "v3_removed_blocks": json.dumps(remove)})
    new_config = dict(config)
    new_config[key] = info["count"] - len(remove)
    new_config["_v3_experiment"] = EXPERIMENT_ID
    new_config["_v3_removed_blocks"] = remove
    (dst_dir / "config.json").write_text(json.dumps(new_config, indent=2) + "\n", encoding="utf-8")

    removed_params = sum(info["per_block"][i]["params"] for i in remove)
    removed_bytes = sum(info["per_block"][i]["bytes"] for i in remove)
    prov = {
        "namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "artifact_version": ARTIFACT_VERSION,
        "fluxrt_revision": FLUXRT_REVISION, "edit_kind": EDIT_KIND,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "stack": cfg.stack, "config_key": key,
        "base_dir": str(src_dir),
        "base_file_sha256": {f.name: file_sha256(f) for f in files},
        "base_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "base_block_count": info["count"], "removed_blocks": remove,
        "kept_blocks_old_to_new": {str(k): v for k, v in new_of_old.items()},
        "removed_tensor_names": sorted(n for n in sources if block_index(n, cfg.stack) in set(remove)),
        "protected_blocks": protected,
        "selection": proposal or {"note": "explicit index list; no ranking recorded"},
        "params": {"base": info["checkpoint_params"], "removed": removed_params,
                   "candidate": info["checkpoint_params"] - removed_params,
                   "reduction": removed_params / info["checkpoint_params"]},
        "stored_bytes": {"base": info["checkpoint_bytes"], "removed": removed_bytes,
                         "candidate_payload": written["payload_bytes"], "candidate_file": written["bytes"],
                         "reduction": removed_bytes / info["checkpoint_bytes"]},
        "candidate_tensor_count": written["tensors"],
        "candidate_file_sha256": file_sha256(dst_dir / TRANSFORMER_FILE),
        "rollback": ("The base checkpoint was never written. To roll back, point models_path back at the "
                     "original FLUX.2-klein-4B directory and delete this candidate directory."),
        "build_seconds": round(time.time() - started, 1),
        **(extra_provenance or {}),
    }
    if prov["params"]["candidate"] != written["params"]:
        raise DepthEditError(f"param accounting mismatch: expected {prov['params']['candidate']}, "
                             f"wrote {written['params']}")
    (dst_dir / PROVENANCE_NAME).write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


def build_compact_model_root(base_model_dir, dst_model_dir, remove: list, cfg: DepthPruneConfig, **kw) -> dict:
    """Build a complete model root the runtime can load on its own.

    Only ``transformer/`` is rewritten; scheduler/text_encoder/tokenizer/vae are
    linked (or copied, when the filesystem refuses links) from the read-only
    original so nothing is duplicated and nothing is modified.
    """
    base_model_dir, dst_model_dir = Path(base_model_dir), Path(dst_model_dir)
    dst_model_dir.mkdir(parents=True, exist_ok=True)
    prov = build_compact_transformer(base_model_dir / "transformer", dst_model_dir / "transformer",
                                     remove, cfg, **kw)
    linked = {}
    for comp in SIBLING_COMPONENTS:
        src = base_model_dir / comp
        dst = dst_model_dir / comp
        if not src.is_dir() or dst.exists() or dst.is_symlink():
            linked[comp] = "missing" if not src.is_dir() else "already present"
            continue
        try:
            dst.symlink_to(src, target_is_directory=True)
            linked[comp] = "symlink"
        except (OSError, NotImplementedError):
            shutil.copytree(src, dst)
            linked[comp] = "copied"
    index = base_model_dir / "model_index.json"
    if index.is_file() and not (dst_model_dir / "model_index.json").exists():
        shutil.copy2(index, dst_model_dir / "model_index.json")
        linked["model_index.json"] = "copied"
    prov["sibling_components"] = linked
    (dst_model_dir / "transformer" / PROVENANCE_NAME).write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


# --------------------------------------------------------------------------
# verification / rollback
# --------------------------------------------------------------------------
def verify_compact_transformer(dst_dir, *, expect_base_sha: dict | None = None) -> dict:
    """Re-read the written checkpoint and prove it is internally consistent."""
    dst_dir = Path(dst_dir)
    prov = json.loads((dst_dir / PROVENANCE_NAME).read_text(encoding="utf-8"))
    if prov.get("fluxrt_revision") != FLUXRT_REVISION:
        raise WrongCheckpointError("candidate was built for a different FluxRT revision")
    if expect_base_sha is not None and prov["base_file_sha256"] != expect_base_sha:
        raise WrongCheckpointError("candidate was built from a different base checkpoint")
    path = dst_dir / TRANSFORMER_FILE
    if file_sha256(path) != prov["candidate_file_sha256"]:
        raise WrongCheckpointError("candidate safetensors file hash does not match its provenance")
    header, _ = read_header(path)
    sources = collect_sources([path])
    stack = prov["stack"]
    info = inspect_stack(sources, stack)
    expected = prov["base_block_count"] - len(prov["removed_blocks"])
    if info["count"] != expected:
        raise WrongCheckpointError(f"candidate has {info['count']} {stack}, expected {expected}")
    config = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    if config.get(prov["config_key"]) != expected:
        raise WrongCheckpointError(f"candidate config.json {prov['config_key']} != {expected}")
    if info["checkpoint_params"] != prov["params"]["candidate"]:
        raise WrongCheckpointError("candidate parameter count does not match its provenance")
    return {"ok": True, "blocks": info["count"], "params": info["checkpoint_params"],
            "stored_bytes": info["checkpoint_bytes"], "file_bytes": path.stat().st_size,
            "tensor_count": len(sources), "has_metadata": "__metadata__" in header,
            "removed_blocks": prov["removed_blocks"],
            "reduction": {"params": prov["params"]["reduction"], "stored_bytes": prov["stored_bytes"]["reduction"]}}


def rollback_instructions(dst_model_dir) -> dict:
    """What to do to go back. Deliberately does not delete anything itself."""
    dst_model_dir = Path(dst_model_dir)
    prov_path = dst_model_dir / "transformer" / PROVENANCE_NAME
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    return {
        "base_model_dir": str(Path(prov.get("base_dir", "")).parent) if prov.get("base_dir") else None,
        "base_file_sha256": prov.get("base_file_sha256", {}),
        "steps": [
            "Set the runtime models_path back to the original FLUX.2-klein-4B directory (never modified).",
            f"Optionally delete the candidate directory {dst_model_dir} and its V3 compile cache.",
            "Re-run the baseline bench to confirm the original numbers return.",
        ],
        "base_was_written": False,
    }
