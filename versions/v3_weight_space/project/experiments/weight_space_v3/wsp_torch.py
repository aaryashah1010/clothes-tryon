"""Live-model tools for V3 experiment 3 (torch is imported lazily).

These are the programmer's instruments inside the GPU session:

* ``find_mlps``          locate the 30 SwiGLU MLPs of a loaded FLUX.2 transformer;
* ``width_edit``         apply a spec STRUCTURALLY (smaller ``nn.Linear`` modules
                         holding the surviving rows/columns, ``mlp_hidden_dim``
                         updated) and restore the exact original objects on exit;
* ``measure_channels``   per-channel activation statistics of every MLP and the
                         norm of each channel's down-projection column;
* ``layer_local_error``  for a candidate spec, the exact energy of the removed
                         channels' term in each MLP's output, relative to the
                         full MLP output, on real calibration forwards of the
                         UNEDITED model (a first-order, per-layer quantity).

Nothing here decides anything. Selection is the programmer's job, recorded in
the request that carries a spec.
"""

from __future__ import annotations

import contextlib

import numpy as np

from .wsp_width import WidthEditError, WidthEditSpec, in_rows, keep_channels, out_cols

MARK = "_v3_wsp_width_active"


def find_mlps(transformer) -> dict:
    """``{mlp_id: site}`` with module references and offsets, in checkpoint order."""
    out = {}
    for i, blk in enumerate(transformer.transformer_blocks):
        for tag, ff in (("img", blk.ff), ("txt", blk.ff_context)):
            out[f"double.{i}.{tag}"] = {"kind": "double", "owner": ff, "block": blk, "in": "linear_in",
                                        "out": "linear_out", "act": ff.act_fn, "row_off": 0, "col_off": 0,
                                        "hidden": int(ff.linear_out.in_features)}
    for i, blk in enumerate(transformer.single_transformer_blocks):
        a = blk.attn
        out[f"single.{i}"] = {"kind": "single", "owner": a, "block": blk, "in": "to_qkv_mlp_proj", "out": "to_out",
                              "act": a.mlp_act_fn, "row_off": 3 * int(a.inner_dim), "col_off": int(a.inner_dim),
                              "hidden": int(a.mlp_hidden_dim)}
    widths = {s["hidden"] for s in out.values()}
    if len(widths) != 1:
        raise WidthEditError(f"MLP widths are not uniform: {sorted(widths)}")
    return out


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


class _Site:
    """Duck-typed MlpSite for the offset helpers."""

    def __init__(self, s):
        self.in_row_offset, self.out_col_offset = s["row_off"], s["col_off"]


def apply_width(transformer, spec: WidthEditSpec) -> dict:
    """Swap in physically smaller Linear modules. Returns a restore token."""
    import torch
    import torch.nn as nn

    if getattr(transformer, MARK, None):
        raise WidthEditError("a width edit is already active; nested edits are refused")
    sites = find_mlps(transformer)
    if set(sites) != set(spec.drop):
        raise WidthEditError("spec does not cover exactly the MLPs of this model")
    base_hidden = next(iter(sites.values()))["hidden"]
    token = {"originals": {}, "hidden_attr": {}, "params_before": count_params(transformer),
             "digest": spec.digest(), "base_hidden": base_hidden}
    try:
        with torch.no_grad():
            for mid, s in sites.items():
                owner = s["owner"]
                lin_in, lin_out = getattr(owner, s["in"]), getattr(owner, s["out"])
                keep = keep_channels(base_hidden, spec.drop[mid])
                if len(keep) != spec.hidden_after:
                    raise WidthEditError(f"{mid}: spec keeps {len(keep)} channels, hidden_after={spec.hidden_after}")
                dev = lin_in.weight.device
                rows = torch.as_tensor(in_rows(_Site(s), base_hidden, keep), device=dev, dtype=torch.long)
                cols = torch.as_tensor(out_cols(_Site(s), keep), device=lin_out.weight.device, dtype=torch.long)
                new_in = nn.Linear(lin_in.in_features, int(rows.numel()), bias=False,
                                   device=dev, dtype=lin_in.weight.dtype)
                new_in.weight.copy_(lin_in.weight.index_select(0, rows))
                new_out = nn.Linear(int(cols.numel()), lin_out.out_features, bias=False,
                                    device=lin_out.weight.device, dtype=lin_out.weight.dtype)
                new_out.weight.copy_(lin_out.weight.index_select(1, cols))
                if lin_in.bias is not None or lin_out.bias is not None:
                    raise WidthEditError(f"{mid}: biased projections are not supported")
                token["originals"][mid] = (lin_in, lin_out)
                setattr(owner, s["in"], new_in)
                setattr(owner, s["out"], new_out)
                holder = owner if s["kind"] == "single" else s["block"]
                token["hidden_attr"][mid] = (holder, getattr(holder, "mlp_hidden_dim", None))
                if hasattr(holder, "mlp_hidden_dim"):
                    holder.mlp_hidden_dim = int(spec.hidden_after)
    except Exception:
        _put_back(transformer, sites, token)
        raise
    setattr(transformer, MARK, spec.digest())
    token["params_after"] = count_params(transformer)
    return token


def _put_back(transformer, sites, token):
    for mid, (lin_in, lin_out) in token["originals"].items():
        s = sites[mid]
        setattr(s["owner"], s["in"], lin_in)
        setattr(s["owner"], s["out"], lin_out)
    for mid, (holder, value) in token["hidden_attr"].items():
        if value is not None:
            holder.mlp_hidden_dim = value


def restore_width(transformer, token: dict) -> dict:
    # find_mlps() would see the edited widths; address the owners directly.
    sites = {}
    for i, blk in enumerate(transformer.transformer_blocks):
        sites[f"double.{i}.img"] = {"owner": blk.ff, "in": "linear_in", "out": "linear_out"}
        sites[f"double.{i}.txt"] = {"owner": blk.ff_context, "in": "linear_in", "out": "linear_out"}
    for i, blk in enumerate(transformer.single_transformer_blocks):
        sites[f"single.{i}"] = {"owner": blk.attn, "in": "to_qkv_mlp_proj", "out": "to_out"}
    _put_back(transformer, sites, token)
    setattr(transformer, MARK, None)
    after = count_params(transformer)
    if after != token["params_before"]:
        raise WidthEditError(f"restore left {after} params, expected {token['params_before']}")
    return {"params_restored": after}


@contextlib.contextmanager
def width_edit(transformer, spec: WidthEditSpec):
    token = apply_width(transformer, spec)
    try:
        yield token
    finally:
        restore_width(transformer, token)


# --------------------------------------------------------------------------
# observation
# --------------------------------------------------------------------------
def _act_hooks(transformer, make_hook):
    sites = find_mlps(transformer)
    handles = []
    for mid, s in sites.items():
        handles.append(s["act"].register_forward_hook(make_hook(mid, s)))
    return sites, handles


def _w_mlp_out(s):
    lin_out = getattr(s["owner"], s["out"])
    return lin_out.weight[:, s["col_off"]:s["col_off"] + s["hidden"]]


def measure_channels(transformer, run_forwards) -> dict:
    """Per-MLP channel statistics over every call of every forward in
    ``run_forwards`` (callables that each perform a full generation).

    For channel j with activation h_j and down-projection column w_j:
    ``mean_sq[j] = E[h_j^2]``, ``mean_abs``, ``max_abs``, ``w_norm_sq[j] = ||w_j||^2``,
    and ``out_energy = E||y||^2`` of the MLP output y = W h. ``contrib[j] =
    mean_sq[j] * w_norm_sq[j]`` is that channel's own output energy (exact for
    one channel; cross terms make sums of contrib an approximation, which is
    why ``layer_local_error`` exists).
    """
    import torch

    acc = {}

    def make_hook(mid, s):
        def hook(module, args, output):
            h = output.detach().float().reshape(-1, output.shape[-1])
            w = _w_mlp_out(s).detach().float()
            y = h @ w.t()
            a = acc.setdefault(mid, {"sum_sq": torch.zeros(h.shape[1], dtype=torch.float64, device=h.device),
                                     "sum_abs": torch.zeros(h.shape[1], dtype=torch.float64, device=h.device),
                                     "max_abs": torch.zeros(h.shape[1], dtype=torch.float32, device=h.device),
                                     "out_sq": 0.0, "tokens": 0, "calls": 0})
            a["sum_sq"] += (h * h).sum(0, dtype=torch.float64)
            a["sum_abs"] += h.abs().sum(0, dtype=torch.float64)
            a["max_abs"] = torch.maximum(a["max_abs"], h.abs().amax(0))
            a["out_sq"] += float((y.double() ** 2).sum())
            a["tokens"] += h.shape[0]
            a["calls"] += 1
        return hook

    sites, handles = _act_hooks(transformer, make_hook)
    try:
        with torch.no_grad():
            for fwd in run_forwards:
                fwd()
    finally:
        for h in handles:
            h.remove()
    out = {}
    for mid, s in sites.items():
        a = acc.get(mid)
        if not a or not a["tokens"]:
            raise WidthEditError(f"{mid}: no activations observed; the forwards did not reach this MLP")
        n = float(a["tokens"])
        w_norm_sq = (_w_mlp_out(s).detach().float() ** 2).sum(0).double().cpu().numpy()
        mean_sq = (a["sum_sq"] / n).cpu().numpy()
        out[mid] = {"mean_sq": mean_sq.astype(np.float64), "mean_abs": (a["sum_abs"] / n).cpu().numpy(),
                    "max_abs": a["max_abs"].double().cpu().numpy(), "w_norm_sq": w_norm_sq,
                    "contrib": mean_sq * w_norm_sq, "out_energy": a["out_sq"] / n,
                    "tokens": int(a["tokens"]), "calls": int(a["calls"])}
    return out


def layer_local_error(transformer, run_forwards, spec: WidthEditSpec) -> dict:
    """Exact per-MLP relative size of the term a spec would delete.

    On the UNEDITED model: for each token, ``e = W[:, S] h_S`` is exactly the
    part of the MLP output that removing channel set S deletes. Reports
    ``sqrt(sum ||e||^2 / sum ||y||^2)`` per MLP. First-order: it ignores how a
    change propagates through later blocks; images decide that.
    """
    import torch

    acc = {}

    def make_hook(mid, s):
        drop = torch.as_tensor(sorted(spec.drop[mid]), dtype=torch.long)

        def hook(module, args, output):
            h = output.detach().float().reshape(-1, output.shape[-1])
            w = _w_mlp_out(s).detach().float()
            d = drop.to(h.device)
            y = h @ w.t()
            e = h.index_select(1, d) @ w.index_select(1, d).t()
            a = acc.setdefault(mid, [0.0, 0.0])
            a[0] += float((e.double() ** 2).sum())
            a[1] += float((y.double() ** 2).sum())
        return hook

    sites, handles = _act_hooks(transformer, make_hook)
    if set(sites) != set(spec.drop):
        for h in handles:
            h.remove()
        raise WidthEditError("spec does not cover exactly the MLPs of this model")
    try:
        with torch.no_grad():
            for fwd in run_forwards:
                fwd()
    finally:
        for h in handles:
            h.remove()
    per = {mid: (float(np.sqrt(e / y)) if y > 0 else None) for mid, (e, y) in acc.items()}
    vals = [v for v in per.values() if v is not None]
    return {"relative_error": per, "mean": float(np.mean(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
            "worst": sorted(per, key=lambda k: -(per[k] or 0))[:5]}
