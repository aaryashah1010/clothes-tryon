"""Header-level tools for V3 experiment 3: structural SwiGLU width edits.

No torch, no diffusers, no GPU. Everything here works from the safetensors
headers and raw tensor bits, so it runs in the CPU build phase and in tests.

Where the MLP channels live (pinned FluxRT ``transformer_flux2.py`` at
``32206e82``, read from source):

* Single-stream block i (``Flux2ParallelSelfAttention``, 20 of them):
  ``attn.to_qkv_mlp_proj.weight`` is ``[3*D + 2*H, D]``; rows ``3D + j`` (gate,
  ``x1``) and ``3D + H + j`` (up, ``x2``) feed channel j because
  ``Flux2SwiGLU`` computes ``silu(x1) * x2`` after ``chunk(2)``.
  ``attn.to_out.weight`` is ``[D, D + H]``; column ``D + j`` reads channel j
  (the input is ``cat([attn_out, mlp_out])``). The forward splits with
  ``attn.mlp_hidden_dim``.
* Double-stream block i (5 of them), image ``ff`` and text ``ff_context``
  (``Flux2FeedForward``): ``linear_in.weight`` ``[2H, D]`` rows ``j`` and
  ``H + j``; ``linear_out.weight`` ``[D, H]`` column ``j``.
* Every Linear has ``bias=False``; every block's width is
  ``int(D * mlp_ratio)`` from ONE config value, so a loadable smaller model
  must remove the SAME NUMBER of channels from all 30 MLPs (which channels
  may differ per MLP). Removing channel j deletes exactly ``3*D`` parameters.

Removing a channel is the exact identity "that channel's term of the MLP
output is gone"; it is not a zeroing trick: the tensors written are
physically smaller and the surviving elements are bit-identical.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import ARTIFACT_VERSION, FLUXRT_REVISION, NAMESPACE
from .safetensors_io import ArraySource, collect_sources, numel, read_header, read_tensor_raw, write_safetensors
from .wsp_config import EXPERIMENT_ID, WidthLimits

EDIT_KIND = "mlp_channels"
PROVENANCE_NAME = "v3_wsp_width_provenance.json"
TRANSFORMER_FILE = "diffusion_pytorch_model.safetensors"
SIBLING_COMPONENTS = ("scheduler", "text_encoder", "tokenizer", "vae")


class WidthEditError(RuntimeError):
    pass


class AlreadyBuiltError(WidthEditError):
    pass


class WrongCheckpointError(WidthEditError):
    pass


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MlpSite:
    mlp_id: str          # "single.<i>" | "double.<i>.img" | "double.<i>.txt"
    in_name: str         # tensor holding gate+up rows
    out_name: str        # tensor holding the down-projection columns
    in_row_offset: int   # rows before the gate block (3*D for single, 0 for double)
    out_col_offset: int  # columns before the MLP block (D for single, 0 for double)


@dataclass(frozen=True)
class MlpLayout:
    dim: int
    hidden: int
    mlp_ratio: float
    sites: tuple

    @property
    def ids(self) -> list:
        return [s.mlp_id for s in self.sites]

    def site(self, mlp_id: str) -> MlpSite:
        for s in self.sites:
            if s.mlp_id == mlp_id:
                return s
        raise KeyError(mlp_id)

    def to_dict(self) -> dict:
        return {"dim": self.dim, "hidden": self.hidden, "mlp_ratio": self.mlp_ratio,
                "sites": [asdict(s) for s in self.sites]}

    @classmethod
    def from_dict(cls, d: dict) -> "MlpLayout":
        return cls(int(d["dim"]), int(d["hidden"]), float(d["mlp_ratio"]),
                   tuple(MlpSite(**s) for s in d["sites"]))


def hidden_from_ratio(dim: int, ratio: float) -> int:
    """Exactly what the pinned loader computes."""
    return int(dim * ratio)


def ratio_for_hidden(dim: int, hidden: int) -> float:
    r = hidden / dim
    if hidden_from_ratio(dim, r) != hidden:
        raise WidthEditError(f"hidden={hidden} is not reproducible from mlp_ratio={r!r} via int({dim}*ratio)")
    return r


def mlp_layout(sources: dict, config: dict) -> MlpLayout:
    """Locate all MLPs from tensor names/shapes and the transformer config."""
    dim = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    ratio = float(config.get("mlp_ratio", 3.0))
    hidden = hidden_from_ratio(dim, ratio)
    sites = []
    for i in range(int(config["num_layers"])):
        for tag, mod in (("img", "ff"), ("txt", "ff_context")):
            pre = f"transformer_blocks.{i}.{mod}"
            sites.append(MlpSite(f"double.{i}.{tag}", f"{pre}.linear_in.weight", f"{pre}.linear_out.weight", 0, 0))
    for i in range(int(config["num_single_layers"])):
        pre = f"single_transformer_blocks.{i}.attn"
        sites.append(MlpSite(f"single.{i}", f"{pre}.to_qkv_mlp_proj.weight", f"{pre}.to_out.weight",
                             3 * dim, dim))
    for s in sites:
        for name in (s.in_name, s.out_name):
            if name not in sources:
                raise WrongCheckpointError(f"expected tensor {name} is missing; not the FLUX.2 layout this "
                                           f"experiment was written for")
            if name.replace(".weight", ".bias") in sources:
                raise WrongCheckpointError(f"{name} has a bias; width edits here assume bias=False")
        in_shape, out_shape = sources[s.in_name].shape, sources[s.out_name].shape
        want_in = [s.in_row_offset + 2 * hidden, dim]
        want_out = [dim, s.out_col_offset + hidden]
        if list(in_shape) != want_in or list(out_shape) != want_out:
            raise WrongCheckpointError(f"{s.mlp_id}: shapes {in_shape}/{out_shape} != expected {want_in}/{want_out} "
                                       f"for dim={dim}, hidden={hidden}")
    return MlpLayout(dim, hidden, ratio, tuple(sites))


# --------------------------------------------------------------------------
# edit spec
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class WidthEditSpec:
    """One concrete, reviewable structural edit, written by the programmer."""

    spec_id: str
    hidden_after: int
    drop: dict                       # {mlp_id: [channel indices to delete]}
    hypothesis: str = ""
    rationale: str = ""
    evidence: tuple = ()
    author: str = "claude-session"
    kind: str = EDIT_KIND

    @classmethod
    def from_dict(cls, d: dict) -> "WidthEditSpec":
        if d.get("kind", EDIT_KIND) != EDIT_KIND:
            raise WidthEditError(f"unsupported edit kind {d.get('kind')!r}")
        return cls(spec_id=str(d["spec_id"]), hidden_after=int(d["hidden_after"]),
                   drop={str(k): sorted(int(x) for x in v) for k, v in dict(d["drop"]).items()},
                   hypothesis=str(d.get("hypothesis", "")), rationale=str(d.get("rationale", "")),
                   evidence=tuple(str(e) for e in d.get("evidence", ())), author=str(d.get("author", "claude-session")))

    def to_dict(self) -> dict:
        return {"kind": self.kind, "spec_id": self.spec_id, "hidden_after": self.hidden_after,
                "drop": {k: list(v) for k, v in sorted(self.drop.items())}, "hypothesis": self.hypothesis,
                "rationale": self.rationale, "evidence": list(self.evidence), "author": self.author,
                "digest": self.digest()}

    def digest(self) -> str:
        """Identity of the EDIT (not of the prose around it)."""
        core = {"kind": self.kind, "hidden_after": int(self.hidden_after),
                "drop": {k: sorted(int(x) for x in v) for k, v in sorted(self.drop.items())}}
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()

    def validate(self, mlp_ids, base_hidden: int, dim: int, limits: WidthLimits) -> None:
        if not self.spec_id or not str(self.spec_id).replace("-", "").replace("_", "").isalnum():
            raise WidthEditError("spec_id must be a simple token")
        if not self.hypothesis.strip() or not self.rationale.strip():
            raise WidthEditError("a spec must state its hypothesis and rationale")
        h = int(self.hidden_after)
        if not 0 < h < base_hidden:
            raise WidthEditError(f"hidden_after={h} must be below the base width {base_hidden}")
        if h % limits.align:
            raise WidthEditError(f"hidden_after={h} must be a multiple of {limits.align}")
        ratio_for_hidden(dim, h)
        n_drop = base_hidden - h
        if n_drop > int(base_hidden * limits.max_drop_fraction):
            raise WidthEditError(f"dropping {n_drop}/{base_hidden} channels exceeds the "
                                 f"{limits.max_drop_fraction:.0%} cap")
        ids = set(mlp_ids)
        got = set(self.drop)
        if got != ids:
            raise WidthEditError(f"spec must cover every MLP exactly (uniform width): missing "
                                 f"{sorted(ids - got)[:5]}, unknown {sorted(got - ids)[:5]}")
        for k, v in self.drop.items():
            if len(v) != n_drop or len(set(v)) != n_drop:
                raise WidthEditError(f"{k}: needs exactly {n_drop} distinct channels, got {len(v)} ({len(set(v))} distinct)")
            if v and (min(v) < 0 or max(v) >= base_hidden):
                raise WidthEditError(f"{k}: channel index out of range [0, {base_hidden})")


def keep_channels(base_hidden: int, drop) -> np.ndarray:
    mask = np.ones(base_hidden, dtype=bool)
    mask[np.asarray(sorted(drop), dtype=np.int64)] = False
    return np.nonzero(mask)[0]


def in_rows(site: MlpSite, base_hidden: int, keep: np.ndarray) -> np.ndarray:
    off = site.in_row_offset
    return np.concatenate([np.arange(off), off + keep, off + base_hidden + keep])


def out_cols(site: MlpSite, keep: np.ndarray) -> np.ndarray:
    off = site.out_col_offset
    return np.concatenate([np.arange(off), off + keep])


def width_arithmetic(n_mlps: int, dim: int, base_hidden: int, hidden_after: int, total_params: int,
                     bytes_per_param: int = 2) -> dict:
    removed = n_mlps * (base_hidden - hidden_after) * 3 * dim
    return {"mlps": n_mlps, "channels_removed_per_mlp": base_hidden - hidden_after,
            "params_per_channel": 3 * dim, "removed_params": removed, "base_params": total_params,
            "candidate_params": total_params - removed, "reduction": removed / total_params,
            "removed_bytes": removed * bytes_per_param,
            "mlp_width_fraction_removed": (base_hidden - hidden_after) / base_hidden}


def smallest_hidden_for_target(base_hidden: int, n_mlps: int, dim: int, total_params: int, target: float,
                               align: int) -> int | None:
    """Largest aligned width that still meets ``target`` storage reduction."""
    h = base_hidden - align
    best = None
    while h > 0:
        if width_arithmetic(n_mlps, dim, base_hidden, h, total_params)["reduction"] >= target:
            best = h
            break
        h -= align
    return best


# --------------------------------------------------------------------------
# reading a checkpoint
# --------------------------------------------------------------------------
def read_transformer(src_dir) -> tuple:
    src_dir = Path(src_dir)
    config_path = src_dir / "config.json"
    if not config_path.is_file():
        raise WrongCheckpointError(f"{src_dir} has no config.json; not a diffusers transformer folder")
    files = sorted(src_dir.glob("*.safetensors"))
    if not files:
        raise WrongCheckpointError(f"no safetensors in {src_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sources = collect_sources(files)
    return config, files, sources, mlp_layout(sources, config)


def header_inventory(src_dir) -> dict:
    """What the host needs to validate specs offline: layout + totals."""
    config, files, sources, layout = read_transformer(src_dir)
    return {"layout": layout.to_dict(), "total_params": sum(numel(s.shape) for s in sources.values()),
            "total_bytes": sum(s.size for s in sources.values()),
            "dtype": sorted({s.dtype for s in sources.values()}),
            "files": [f.name for f in files], "config": config}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------
def build_width_transformer(src_dir, dst_dir, spec: WidthEditSpec, limits: WidthLimits, *,
                            min_storage_reduction: float | None = None,
                            extra_provenance: dict | None = None) -> dict:
    """Write a standalone, physically narrower ``transformer/`` folder.

    ``src_dir`` is opened read-only. Surviving elements are copied bit-exactly
    (raw unsigned views, no dtype conversion). Refuses before writing anything
    if the spec is invalid, the destination already holds a checkpoint, or the
    storage saving is below ``min_storage_reduction``.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    config, files, sources, layout = read_transformer(src_dir)
    if config.get("_v3_experiment"):
        raise WrongCheckpointError("source is already a V3 derivative; build only from the original checkpoint")
    spec.validate(layout.ids, layout.hidden, layout.dim, limits)
    if (dst_dir / PROVENANCE_NAME).exists() or any(dst_dir.glob("*.safetensors")):
        raise AlreadyBuiltError(f"{dst_dir} already holds a checkpoint")
    total_params = sum(numel(s.shape) for s in sources.values())
    total_bytes = sum(s.size for s in sources.values())
    arith = width_arithmetic(len(layout.sites), layout.dim, layout.hidden, spec.hidden_after, total_params)
    if min_storage_reduction is not None and arith["reduction"] < min_storage_reduction:
        raise WidthEditError(f"spec saves {arith['reduction']:.2%} of transformer parameters, below the declared "
                             f"target {min_storage_reduction:.0%}; refusing to build")

    edited, shapes = {}, {}
    for site in layout.sites:
        keep = keep_channels(layout.hidden, spec.drop[site.mlp_id])
        for name, axis, idx in ((site.in_name, 0, in_rows(site, layout.hidden, keep)),
                                (site.out_name, 1, out_cols(site, keep))):
            raw = read_tensor_raw(sources[name])
            sliced = raw[idx, :] if axis == 0 else raw[:, idx]
            edited[name] = ArraySource.from_raw(sources[name].dtype, sliced)
            shapes[name] = {"before": list(raw.shape), "after": list(sliced.shape)}
    out = {name: edited.get(name, src) for name, src in sources.items()}

    dst_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    written = write_safetensors(dst_dir / TRANSFORMER_FILE, out,
                                metadata={"format": "pt", "v3_experiment": EXPERIMENT_ID,
                                          "v3_spec_digest": spec.digest()})
    new_config = dict(config)
    new_config["mlp_ratio"] = ratio_for_hidden(layout.dim, spec.hidden_after)
    new_config["_v3_experiment"] = EXPERIMENT_ID
    new_config["_v3_spec_digest"] = spec.digest()
    new_config["_v3_base_mlp_hidden"] = layout.hidden
    (dst_dir / "config.json").write_text(json.dumps(new_config, indent=2) + "\n", encoding="utf-8")

    if written["params"] != arith["candidate_params"]:
        raise WidthEditError(f"param accounting mismatch: expected {arith['candidate_params']}, wrote {written['params']}")
    prov = {
        "namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "artifact_version": ARTIFACT_VERSION,
        "fluxrt_revision": FLUXRT_REVISION, "edit_kind": EDIT_KIND,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "base_dir": str(src_dir), "base_file_sha256": {f.name: file_sha256(f) for f in files},
        "base_config_sha256": hashlib.sha256((src_dir / "config.json").read_bytes()).hexdigest(),
        "spec": spec.to_dict(), "spec_digest": spec.digest(),
        "layout": layout.to_dict(), "edited_tensor_shapes": shapes,
        "mlp_ratio": {"base": layout.mlp_ratio, "candidate": new_config["mlp_ratio"]},
        "params": {"base": total_params, "candidate": written["params"], "removed": arith["removed_params"],
                   "reduction": arith["reduction"]},
        "stored_bytes": {"base_payload": total_bytes, "candidate_payload": written["payload_bytes"],
                         "candidate_file": written["bytes"],
                         "reduction": 1 - written["payload_bytes"] / total_bytes},
        "candidate_file_sha256": file_sha256(dst_dir / TRANSFORMER_FILE),
        "bit_exact_survivors": True,
        "rollback": ("The base checkpoint was never written. To roll back, point models_path back at the "
                     "original FLUX.2-klein-4B directory and delete this candidate directory."),
        "build_seconds": round(time.time() - started, 1),
        **(extra_provenance or {}),
    }
    (dst_dir / PROVENANCE_NAME).write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


def link_siblings(base_model_dir, dst_model_dir) -> dict:
    base_model_dir, dst_model_dir = Path(base_model_dir), Path(dst_model_dir)
    linked = {}
    for comp in SIBLING_COMPONENTS:
        src, dst = base_model_dir / comp, dst_model_dir / comp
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
    return linked


def build_width_model_root(base_model_dir, dst_model_dir, spec: WidthEditSpec, limits: WidthLimits, **kw) -> dict:
    base_model_dir, dst_model_dir = Path(base_model_dir), Path(dst_model_dir)
    dst_model_dir.mkdir(parents=True, exist_ok=True)
    prov = build_width_transformer(base_model_dir / "transformer", dst_model_dir / "transformer", spec, limits, **kw)
    prov["sibling_components"] = link_siblings(base_model_dir, dst_model_dir)
    (dst_model_dir / "transformer" / PROVENANCE_NAME).write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


# --------------------------------------------------------------------------
# verification / rollback
# --------------------------------------------------------------------------
def verify_width_transformer(dst_dir, *, expect_base_sha: dict | None = None, expect_spec_digest: str | None = None) -> dict:
    dst_dir = Path(dst_dir)
    prov = json.loads((dst_dir / PROVENANCE_NAME).read_text(encoding="utf-8"))
    if prov.get("fluxrt_revision") != FLUXRT_REVISION:
        raise WrongCheckpointError("candidate was built for a different FluxRT revision")
    if expect_base_sha is not None and prov["base_file_sha256"] != expect_base_sha:
        raise WrongCheckpointError("candidate was built from a different base checkpoint")
    if expect_spec_digest is not None and prov["spec_digest"] != expect_spec_digest:
        raise WrongCheckpointError("candidate was built from a different spec")
    path = dst_dir / TRANSFORMER_FILE
    if file_sha256(path) != prov["candidate_file_sha256"]:
        raise WrongCheckpointError("candidate safetensors hash does not match its provenance")
    config = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    sources = collect_sources([path])
    layout = mlp_layout(sources, config)  # re-derives hidden from the WRITTEN config and checks every shape
    if layout.hidden != prov["spec"]["hidden_after"]:
        raise WrongCheckpointError(f"config gives hidden={layout.hidden}, spec says {prov['spec']['hidden_after']}")
    params = sum(numel(s.shape) for s in sources.values())
    if params != prov["params"]["candidate"]:
        raise WrongCheckpointError("candidate parameter count does not match its provenance")
    header, _ = read_header(path)
    return {"ok": True, "params": params, "hidden": layout.hidden, "mlp_ratio": layout.mlp_ratio,
            "file_bytes": path.stat().st_size, "tensor_count": len(sources), "has_metadata": "__metadata__" in header,
            "spec_digest": prov["spec_digest"],
            "reduction": {"params": prov["params"]["reduction"], "stored_bytes": prov["stored_bytes"]["reduction"]}}


def rollback_instructions(dst_model_dir) -> dict:
    dst_model_dir = Path(dst_model_dir)
    p = dst_model_dir / "transformer" / PROVENANCE_NAME
    prov = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    return {"base_model_dir": str(Path(prov["base_dir"]).parent) if prov.get("base_dir") else None,
            "base_file_sha256": prov.get("base_file_sha256", {}),
            "steps": ["Point the runtime models_path back at the original FLUX.2-klein-4B directory (never modified).",
                      f"Optionally delete {dst_model_dir} and its V3 compile cache.",
                      "Re-run the baseline bench to confirm the original numbers return."],
            "base_was_written": False}
