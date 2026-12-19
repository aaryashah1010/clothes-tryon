"""Small CPU tensor checks, also run by the approved cloud CPU preflight."""

import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

TORCH_PRESENT = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_PRESENT, "PyTorch is not installed locally; run in the prepared CPU preflight")
class TensorTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(7)

    def test_attention_matches_direct_softmax(self):
        from .attention import attend
        t = self.torch
        q, k, v = (t.randn(1, 7, 2, 8) for _ in range(3))
        expected = t.softmax(q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / 8**0.5, -1) @ v.transpose(1, 2)
        t.testing.assert_close(attend(q, k, v), expected.transpose(1, 2), atol=1e-6, rtol=1e-5)

    def test_hr_tokens_cannot_change_native_track(self):
        from .attention import AttentionState, routed_attention
        t = self.torch
        text, low, region, refs, dim = 2, 4, 4, 3, 8
        count = text + low + region + refs
        q, k, v = (t.randn(1, count, 2, dim) for _ in range(3))
        roi = t.tensor([0, 1, 4, 5])
        parent_child = t.tensor([0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])

        class RepeatedMaps:
            def expand(self, layer, kind, x, indices):
                return x.index_select(1, indices // 4)

        state = AttentionState(text, low, mixed=True, roi_index=roi,
                               parent_child=parent_child, maps=RepeatedMaps(),
                               full_hr_rotary=(t.ones(16, dim), t.zeros(16, dim)))
        rotary = (t.ones(count, dim), t.zeros(count, dim))
        first = routed_attention(q, k, v, rotary, state, "double.0")
        changed_k, changed_v = k.clone(), v.clone()
        changed_k[:, text + low:text + low + region] *= 20
        changed_v[:, text + low:text + low + region] += 50
        second = routed_attention(q, changed_k, changed_v, rotary, state, "double.0")
        native = t.tensor(list(range(text + low)) + list(range(text + low + region, count)))
        t.testing.assert_close(first.index_select(1, native), second.index_select(1, native))
        self.assertFalse(t.allclose(first[:, text + low:text + low + region], second[:, text + low:text + low + region]))

    def test_processors_restore_on_error(self):
        from .attention import AttentionState, processors

        class Attention:
            def __init__(self): self.processor = object()
            def set_processor(self, value): self.processor = value

        blocks = [SimpleNamespace(attn=Attention()), SimpleNamespace(attn=Attention())]
        model = SimpleNamespace(transformer_blocks=blocks[:1], single_transformer_blocks=blocks[1:])
        before = [block.attn.processor for block in blocks]
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with processors(model, AttentionState(2, 4)):
                raise RuntimeError("intentional")
        self.assertEqual(before, [block.attn.processor for block in blocks])

    def test_fitted_maps_roundtrip_and_config_guard(self):
        from .config import ExperimentConfig
        from .maps import RidgeMaps, FittedMaps
        t = self.torch

        class Config(dict):
            __getattr__ = dict.__getitem__

        pipe = SimpleNamespace(
            transformer=SimpleNamespace(config=Config(num_attention_heads=2, attention_head_dim=4),
                                        dtype=t.float32, transformer_blocks=[None], single_transformer_blocks=[]),
            vae=SimpleNamespace(config={"batch_norm_eps": 0.0}),
            scheduler=SimpleNamespace(config={"shift": 1.0}), _execution_device="cpu")
        config = ExperimentConfig()
        x = t.randn(1, 64, 2, 4)
        weight, bias = t.randn(4, 2, 4, 4), t.randn(4, 2, 4)
        fitter = RidgeMaps(config, pipe, ridge=1e-9)
        for _ in range(4):
            x = t.randn(1, 64, 2, 4)
            y = t.einsum("bnhd,ohde->bnohe", x, weight) + bias[None, None]
            fitter.add({"double.0": {"key": x, "value": x}},
                       {"double.0": {"key": y.flatten(1, 2), "value": y.flatten(1, 2)}})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "maps.safetensors"
            fitter.save(path, frame_count=4)
            maps = FittedMaps(path, config, pipe)
            expected = (t.einsum("bnhd,ohde->bnohe", x, weight) + bias[None, None]).flatten(1, 2)
            t.testing.assert_close(maps.expand("double.0", "key", x, t.arange(256)), expected, atol=1e-5, rtol=1e-5)
            with self.assertRaisesRegex(ValueError, "settings/source differ"):
                FittedMaps(path, replace(config, steps=3), pipe)

    def test_real_toy_flux_processors_match_native(self):
        from fluxrt.stream_processor.transformer_flux2 import Flux2Transformer2DModel
        from .attention import AttentionState, processors
        t = self.torch
        model = Flux2Transformer2DModel(
            in_channels=8, out_channels=8, num_layers=1, num_single_layers=1,
            attention_head_dim=8, num_attention_heads=2, joint_attention_dim=16,
            axes_dims_rope=(2, 2, 2, 2), guidance_embeds=False,
        ).eval()
        ids = t.zeros(1, 7, 4)
        ids[0, :, 1] = t.arange(7)
        kwargs = dict(hidden_states=t.randn(1, 7, 8), encoder_hidden_states=t.randn(1, 5, 16),
                      timestep=t.tensor([0.5]), img_ids=ids, txt_ids=t.zeros(1, 5, 4), return_dict=False)
        with t.no_grad():
            native = model(**kwargs)[0]
            with processors(model, AttentionState(5, 7)):
                adapted = model(**kwargs)[0]
        t.testing.assert_close(adapted, native, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
