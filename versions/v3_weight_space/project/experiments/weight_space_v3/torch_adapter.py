"""Apply/restore numpy proposals on a real torch nn.Module. Lazy torch import.

``LowRankLinear`` computes up(down(x)) = x @ V.T @ U.T + b, the same function
as the original Linear with W ~= U @ V. Parameter count is r*(in+out) (+bias).

Both ``apply_to_module`` and ``restore_module`` are ATOMIC: every edit is
validated first (marker, shapes, weight+bias SHA, factor shape/finiteness),
then mutation happens; on any failure during mutation the already-swapped
layers are rolled back before the error propagates.
"""

from __future__ import annotations

import re

import numpy as np

from .wsp import (AlreadyEditedError, InvalidFactorsError, WrongCheckpointError,
                  checkpoint_identity, tensor_sha256, validate_factors)

MARK = "_v3_low_rank_marker"


def _get_module(root, dotted):
    m = root
    for part in dotted.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def _set_module(root, dotted, new):
    parts = dotted.split(".")
    parent = _get_module(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def _to_np(t):
    import torch
    return t.detach().to("cpu", dtype=torch.float32).numpy()


def make_low_rank_linear(U: np.ndarray, V: np.ndarray, bias, dtype, device):
    import torch
    import torch.nn as nn

    class LowRankLinear(nn.Module):
        def __init__(self):
            super().__init__()
            r, in_f = V.shape
            out_f = U.shape[0]
            self.in_features, self.out_features, self.rank = in_f, out_f, r
            self.down = nn.Linear(in_f, r, bias=False)
            self.up = nn.Linear(r, out_f, bias=bias is not None)
            with torch.no_grad():
                self.down.weight.copy_(torch.as_tensor(np.ascontiguousarray(V), dtype=torch.float32))
                self.up.weight.copy_(torch.as_tensor(np.ascontiguousarray(U), dtype=torch.float32))
                if bias is not None:
                    self.up.bias.copy_(torch.as_tensor(np.ascontiguousarray(bias), dtype=torch.float32))
            setattr(self, MARK, True)

        def forward(self, x):
            return self.up(self.down(x))

    return LowRankLinear().to(device=device, dtype=dtype)


def named_linear_weights(module, names=None, pattern=None):
    """Collect Linear weights+biases as float32 numpy keyed by dotted path.

    Pass ``names`` (exact) or ``pattern`` (regex) to load ONLY selected tensors
    instead of copying every Linear of a 4B model to CPU.
    """
    import torch.nn as nn
    rx = re.compile(pattern) if pattern else None
    wanted = set(names) if names else None
    weights, biases = {}, {}
    for name, m in module.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if wanted is not None and name not in wanted:
            continue
        if rx is not None and not rx.search(name):
            continue
        weights[name + ".weight"] = _to_np(m.weight)
        if m.bias is not None:
            biases[name + ".bias"] = _to_np(m.bias)
    return weights, biases


def module_identity(module, names):
    """Selected-edit content identity over exactly ``names`` (weights+biases)."""
    from .wsp import selected_identity
    weights, biases = named_linear_weights(module, names=names)
    return selected_identity(weights, biases, list(names))


def apply_to_module(module, factors: dict, provenance: dict, *, verify_identity: bool = True):
    edits = provenance["edits"]
    names = provenance.get("edit_scope_names") or [e["name"] for e in edits]
    if sorted(names) != sorted(e["name"] for e in edits):
        raise WrongCheckpointError("provenance edit_scope_names disagree with edits")
    if verify_identity and provenance.get("base_checkpoint_identity"):
        if module_identity(module, names) != provenance["base_checkpoint_identity"]:
            raise WrongCheckpointError("module content identity does not match provenance base checkpoint")
    staged = []
    for edit in edits:
        name = edit["name"]
        target = _get_module(module, name)
        if getattr(target, MARK, False):
            raise AlreadyEditedError(f"{name} already factored")
        if not hasattr(target, "weight") or tuple(target.weight.shape) != (edit["out_features"], edit["in_features"]):
            raise WrongCheckpointError(f"{name} shape mismatch")
        if tensor_sha256(_to_np(target.weight)) != edit["original_sha256"]:
            raise WrongCheckpointError(f"{name} weight content differs from provenance")
        has_bias = target.bias is not None
        if has_bias != bool(edit.get("has_bias")):
            raise WrongCheckpointError(f"{name} bias presence differs from provenance")
        if has_bias and edit.get("bias_sha256") and tensor_sha256(_to_np(target.bias)) != edit["bias_sha256"]:
            raise WrongCheckpointError(f"{name} bias content differs from provenance")
        if name not in factors:
            raise InvalidFactorsError(f"no factors for {name}")
        validate_factors(factors[name]["U"], factors[name]["V"], edit["out_features"], edit["in_features"], edit["rank"])
        staged.append((name, target, _to_np(target.bias) if has_bias else None))
    done = []
    try:
        for name, target, bias in staged:
            new = make_low_rank_linear(factors[name]["U"], factors[name]["V"], bias,
                                       target.weight.dtype, target.weight.device)
            new.train(target.training)
            for p in new.parameters():
                p.requires_grad_(target.weight.requires_grad)
            _set_module(module, name, new)
            done.append((name, target))
    except Exception:
        for name, original in reversed(done):
            _set_module(module, name, original)
        raise
    return module


def restore_module(module, originals: dict, provenance: dict):
    import torch
    import torch.nn as nn
    staged = []
    for edit in provenance["edits"]:
        name = edit["name"]
        current = _get_module(module, name)
        if not getattr(current, MARK, False):
            raise RuntimeError(f"{name} is not a V3 low-rank module; refusing to restore over it")
        w = np.asarray(originals[name + ".weight"])
        if tensor_sha256(w) != provenance["base_tensor_sha256"][name]:
            raise WrongCheckpointError(f"saved original for {name} does not match provenance")
        b = None
        if edit["has_bias"]:
            if name + ".bias" not in originals:
                raise WrongCheckpointError(f"saved original bias for {name} missing")
            b = np.asarray(originals[name + ".bias"])
            if edit.get("bias_sha256") and tensor_sha256(b) != edit["bias_sha256"]:
                raise WrongCheckpointError(f"saved original bias for {name} does not match provenance")
        lin = nn.Linear(edit["in_features"], edit["out_features"], bias=edit["has_bias"])
        with torch.no_grad():
            lin.weight.copy_(torch.as_tensor(np.ascontiguousarray(w), dtype=torch.float32))
            if b is not None:
                lin.bias.copy_(torch.as_tensor(np.ascontiguousarray(b), dtype=torch.float32))
        lin = lin.to(device=current.up.weight.device, dtype=current.up.weight.dtype)
        lin.train(current.training)
        for p in lin.parameters():
            p.requires_grad_(current.up.weight.requires_grad)
        staged.append((name, current, lin))
    done = []
    try:
        for name, current, lin in staged:
            _set_module(module, name, lin)
            done.append((name, current))
    except Exception:
        for name, prev in reversed(done):
            _set_module(module, name, prev)
        raise
    return module


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def param_bytes(module) -> int:
    return sum(p.numel() * p.element_size() for p in module.parameters())
