"""Measure what each transformer block actually contributes, on OUR task.

Two independent measurements, both on calibration inputs only:

1. ``measure_residual_contributions`` - forward hooks record, per block, the
   relative size of the residual update ``||out - in|| / ||in||`` and the
   cosine between input and output hidden states. This is the block-MSE style
   statistic used by Ostris' FLUX block-skip study, Freepik's Flux.1-Lite and
   Dense2MoE (arXiv 2510.09094, Fig. 3). It is cheap but it is an activation
   statistic, not an image score.

2. ``leave_one_out_images`` - bypass exactly one block and regenerate the
   image. This measures the quantity we care about directly. It is the
   criterion the selection actually uses; (1) is recorded alongside so the two
   can be compared on our checkpoint.

Both run on the UNCOMPILED model: ``torch.compile`` would retrace for every
bypass variant and the per-variant compile time would dominate. Timing claims
must come from the compiled benchmark, never from this module.

``bypass_blocks`` is a context manager that swaps the stack's ``ModuleList``
for one without the selected blocks and restores the exact original object on
exit, including after an exception.
"""

from __future__ import annotations

import contextlib
import time

from .depth import BlockSensitivity, DepthEditError
from .image_metrics import aggregate, compare

BYPASS_MARK = "_v3_depth_bypass_active"


def get_stack(transformer, stack: str):
    if not hasattr(transformer, stack):
        raise DepthEditError(f"transformer has no attribute {stack!r}")
    return getattr(transformer, stack)


@contextlib.contextmanager
def bypass_blocks(transformer, stack: str, indices):
    """Temporarily run the model without ``indices`` in ``stack``."""
    import torch.nn as nn

    original = get_stack(transformer, stack)
    if getattr(transformer, BYPASS_MARK, None) is not None:
        raise DepthEditError("a bypass is already active; nested bypasses are refused")
    drop = sorted(set(int(i) for i in indices))
    bad = [i for i in drop if i not in range(len(original))]
    if bad:
        raise DepthEditError(f"bypass indices out of range for {stack} (len {len(original)}): {bad}")
    if len(drop) >= len(original):
        raise DepthEditError("refusing to bypass every block in the stack")
    kept = nn.ModuleList([m for i, m in enumerate(original) if i not in set(drop)])
    setattr(transformer, stack, kept)
    setattr(transformer, BYPASS_MARK, drop)
    try:
        yield kept
    finally:
        setattr(transformer, stack, original)
        setattr(transformer, BYPASS_MARK, None)


def measure_residual_contributions(transformer, stack: str, run_forward, *, samples: int = 1) -> dict:
    """Run ``run_forward()`` ``samples`` times with hooks on every block.

    ``run_forward`` must perform a full generation (so every denoising step is
    covered). Returns ``{index: {residual_norm_ratio, residual_cosine, calls}}``.
    """
    import torch

    blocks = get_stack(transformer, stack)
    acc = {i: {"ratio": 0.0, "cos": 0.0, "calls": 0} for i in range(len(blocks))}
    handles = []

    def make_hook(index: int):
        def hook(module, args, kwargs, output):
            inp = kwargs.get("hidden_states")
            if inp is None and args:
                inp = args[0]
            out = output[1] if isinstance(output, tuple) else output
            if inp is None or not torch.is_tensor(inp) or not torch.is_tensor(out):
                return
            if inp.shape != out.shape:  # double-stream blocks concatenate; skip rather than guess
                return
            a = inp.detach().float()
            b = out.detach().float()
            delta = (b - a).norm().item()
            base = a.norm().item()
            flat_a, flat_b = a.reshape(-1), b.reshape(-1)
            denom = (flat_a.norm() * flat_b.norm()).item()
            acc[index]["ratio"] += delta / base if base > 0 else 0.0
            acc[index]["cos"] += (flat_a.dot(flat_b).item() / denom) if denom > 0 else 1.0
            acc[index]["calls"] += 1
        return hook

    try:
        for i, block in enumerate(blocks):
            handles.append(block.register_forward_hook(make_hook(i), with_kwargs=True))
        for _ in range(max(1, int(samples))):
            run_forward()
    finally:
        for h in handles:
            h.remove()
    return {i: {"residual_norm_ratio": (v["ratio"] / v["calls"]) if v["calls"] else None,
                "residual_cosine": (v["cos"] / v["calls"]) if v["calls"] else None,
                "calls": v["calls"]}
            for i, v in acc.items()}


def seed_variation_reference(generate, pairs, seed: int, seed_reference: int) -> dict:
    """How much the UNCHANGED model's own output moves when only the seed moves.

    This is the scale the candidate's deltas are judged against. It is measured
    in the same session, on the same inputs, with the same settings.
    """
    per_pair = {}
    for pair in pairs:
        a = generate(pair, seed=seed)
        b = generate(pair, seed=seed_reference)
        per_pair[pair["label"]] = compare(a, b)
    agg = aggregate(per_pair)
    return {"per_pair": per_pair, "aggregate": agg, "seed": seed, "seed_reference": seed_reference,
            "reference_delta": agg.get("mean_rmse_full"),
            "note": "baseline vs baseline with a different seed; the model's own variation band"}


def leave_one_out_images(transformer, stack: str, generate, pairs, candidates, seed: int,
                         *, baseline_images: dict | None = None, progress=None) -> dict:
    """Bypass each candidate block alone and measure the image change."""
    base = dict(baseline_images or {})
    for pair in pairs:
        base.setdefault(pair["label"], generate(pair, seed=seed))
    results = {}
    for index in candidates:
        t0 = time.perf_counter()
        per_pair = {}
        with bypass_blocks(transformer, stack, [index]):
            for pair in pairs:
                per_pair[pair["label"]] = compare(base[pair["label"]], generate(pair, seed=seed))
        results[index] = {"per_pair": per_pair, "aggregate": aggregate(per_pair),
                          "seconds": round(time.perf_counter() - t0, 2)}
        if progress:
            progress(index, results[index])
    return {"baseline_images": base, "per_block": results, "stack": stack, "seed": seed}


def to_sensitivities(residual: dict, loo: dict) -> list:
    """Fuse the two measurements into the records the selector consumes."""
    out = []
    per_block = loo.get("per_block", {})
    for index in sorted(set(residual) | set(per_block)):
        r = residual.get(index, {})
        agg = (per_block.get(index) or {}).get("aggregate", {})
        out.append(BlockSensitivity(
            index=int(index),
            residual_norm_ratio=r.get("residual_norm_ratio"),
            residual_cosine=r.get("residual_cosine"),
            loo_image_delta=agg.get("mean_rmse_full"),
            loo_garment_delta=agg.get("mean_rmse_garment_band"),
            loo_background_delta=agg.get("mean_rmse_background"),
            samples=agg.get("pairs", 0) or r.get("calls", 0),
        ))
    return out
