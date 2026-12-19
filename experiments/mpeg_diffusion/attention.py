# SPDX-License-Identifier: Apache-2.0
# Projection/output structure adapted from FluxRT transformer_flux2.py:
# Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX Team.
# See THIRD_PARTY.md and LICENSE-APACHE-2.0.txt.
"""Instance-scoped two-track attention; no process-global attention monkeypatch.

    Native track: [text, LR target, full camera reference, full garment reference]
    HR queries:   [text, virtual full HR target, same reference K/V]

HR target K/V outside the ROI are expanded by fitted, pre-RoPE per-head maps;
inside the ROI they are replaced by native HR K/V. The common/reference track
never sees the extra HR queries. Projection and MLP execute on packed tokens.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb


def attend(q, k, v):
    # PyTorch SDPA selects its supported CUDA backend. Layout is B,N,H,D here.
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        dropout_p=0.0, is_causal=False,
    ).transpose(1, 2)


@dataclass
class AttentionState:
    text_count: int
    target_count: int
    mixed: bool = False
    roi_index: object = None
    parent_child: object = None
    full_hr_rotary: object = None
    maps: object = None
    capture: object = None


def routed_attention(query, key, value, rotary, state, layer):
    if state.capture is not None:
        state.capture(layer, key, value, state.text_count, state.target_count)
    if not state.mixed:
        if rotary is not None:
            query = apply_rotary_emb(query, rotary, sequence_dim=1)
            key = apply_rotary_emb(key, rotary, sequence_dim=1)
        return attend(query, key, value)

    if state.maps is None or rotary is None:
        raise ValueError("Mixed attention needs fitted maps and explicit RoPE")
    target_start = state.text_count
    roi_start = target_start + state.target_count
    roi_end = roi_start + state.roi_index.numel()
    # Map normalized keys BEFORE RoPE; rotate each virtual child at its HR position.
    virtual_key = state.maps.expand(layer, "key", key[:, target_start:roi_start], state.parent_child)
    virtual_value = state.maps.expand(layer, "value", value[:, target_start:roi_start], state.parent_child)
    virtual_key = apply_rotary_emb(virtual_key, state.full_hr_rotary, sequence_dim=1)
    query = apply_rotary_emb(query, rotary, sequence_dim=1)
    key = apply_rotary_emb(key, rotary, sequence_dim=1)
    virtual_key = virtual_key.index_copy(1, state.roi_index, key[:, roi_start:roi_end])
    virtual_value = virtual_value.index_copy(1, state.roi_index, value[:, roi_start:roi_end])

    native_q = torch.cat([query[:, :roi_start], query[:, roi_end:]], dim=1)
    native_k = torch.cat([key[:, :roi_start], key[:, roi_end:]], dim=1)
    native_v = torch.cat([value[:, :roi_start], value[:, roi_end:]], dim=1)
    native_out = attend(native_q, native_k, native_v)
    hr_keys = torch.cat([key[:, :target_start], virtual_key, key[:, roi_end:]], dim=1)
    hr_values = torch.cat([value[:, :target_start], virtual_value, value[:, roi_end:]], dim=1)
    hr_out = attend(query[:, roi_start:roi_end], hr_keys, hr_values)
    return torch.cat([native_out[:, :roi_start], hr_out, native_out[:, roi_start:]], dim=1)


def reject_other_paths(attention_mask, spatial_cache, mask, kwargs):
    if attention_mask is not None or spatial_cache is not None or mask is not None or kwargs:
        raise ValueError("This experiment supports dense standard FLUX only; no spatial cache, KV-cache mode or extra attention arguments")


class DoubleTrackProcessor:
    def __init__(self, state, layer):
        self.state, self.layer = state, layer

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None, block_id=None,
                 spatial_cache=None, mask=None):
        reject_other_paths(attention_mask, spatial_cache, mask, {})
        if encoder_hidden_states is None or attn.fused_projections:
            raise ValueError("Expected an unfused double-stream block with text")
        h = attn.heads
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (h, -1)))
        k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (h, -1)))
        v = attn.to_v(hidden_states).unflatten(-1, (h, -1))
        tq = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (h, -1)))
        tk = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (h, -1)))
        tv = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (h, -1))
        q, k, v = (torch.cat(pair, dim=1) for pair in ((tq, q), (tk, k), (tv, v)))
        result = routed_attention(q, k, v, image_rotary_emb, self.state, self.layer).flatten(2, 3).to(q.dtype)
        text, image = result[:, :encoder_hidden_states.shape[1]], result[:, encoder_hidden_states.shape[1]:]
        return attn.to_out[1](attn.to_out[0](image)), attn.to_add_out(text)


class SingleTrackProcessor:
    def __init__(self, state, layer):
        self.state, self.layer = state, layer

    def __call__(self, attn, hidden_states, attention_mask=None,
                 image_rotary_emb=None, block_id=None, spatial_cache=None, mask=None):
        reject_other_paths(attention_mask, spatial_cache, mask, {})
        projected = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(projected, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        q, k, v = (x.unflatten(-1, (attn.heads, -1)) for x in qkv.chunk(3, dim=-1))
        q, k = attn.norm_q(q), attn.norm_k(k)
        result = routed_attention(q, k, v, image_rotary_emb, self.state, self.layer).flatten(2, 3).to(q.dtype)
        return attn.to_out(torch.cat([result, attn.mlp_act_fn(mlp)], dim=-1))


@contextmanager
def processors(transformer, state):
    """Restore the original processors even if inference/calibration fails."""
    saved = []
    try:
        for family, blocks, processor in (
            ("double", transformer.transformer_blocks, DoubleTrackProcessor),
            ("single", transformer.single_transformer_blocks, SingleTrackProcessor),
        ):
            for index, block in enumerate(blocks):
                saved.append((block.attn, block.attn.processor))
                block.attn.set_processor(processor(state, f"{family}.{index}"))
        yield
    finally:
        for attention, original in reversed(saved):
            attention.set_processor(original)
