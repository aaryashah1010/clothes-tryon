"""FLUX-specific affine K/V calibration, using safetensors rather than pickle."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def model_identity(pipe):
    def config(module):
        return {k: v for k, v in dict(module.config).items() if not k.startswith("_")}
    identity = {
        "transformer": config(pipe.transformer), "vae": config(pipe.vae),
        "scheduler": config(pipe.scheduler), "dtype": str(pipe.transformer.dtype),
    }
    # FrozenDict configs can contain tuples; compare their canonical JSON form.
    return json.loads(json.dumps(identity, sort_keys=True, default=str))


def layer_names(transformer):
    return ([f"double.{i}" for i in range(len(transformer.transformer_blocks))]
            + [f"single.{i}" for i in range(len(transformer.single_transformer_blocks))])


class FittedMaps:
    def __init__(self, path, config, pipe):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("fingerprint") != config.fingerprint():
            raise ValueError("Calibration settings/source differ; fit maps for this configuration")
        if json.loads(metadata.get("model_identity", "null")) != model_identity(pipe):
            raise ValueError("Calibration model/scheduler/VAE configuration does not match")
        data = load_file(str(path), device="cpu")
        heads = pipe.transformer.config.num_attention_heads
        dim = pipe.transformer.config.attention_head_dim
        expected = {}
        for layer in layer_names(pipe.transformer):
            for kind in ("key", "value"):
                expected[f"{layer}.{kind}.weight"] = (4, heads, dim, dim)
                expected[f"{layer}.{kind}.bias"] = (4, heads, dim)
        if set(data) != set(expected):
            raise ValueError("Incomplete or unexpected calibration tensors")
        for name, shape in expected.items():
            tensor = data[name]
            if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid calibration tensor: {name}")
        self.data = {name: value.to(device=pipe._execution_device, dtype=pipe.transformer.dtype)
                     for name, value in data.items()}
        self.metadata = metadata

    def expand(self, layer, kind, x, parent_child):
        # x: B, LR, heads, head_dim. Never allocate HR x heads x D x D.
        weight = self.data[f"{layer}.{kind}.weight"]
        bias = self.data[f"{layer}.{kind}.bias"]
        children = torch.einsum("bnhd,ohde->bnohe", x, weight) + bias[None, None]
        children = children.flatten(1, 2)
        return children.index_select(1, parent_child)


class RidgeMaps:
    """Accumulate per-head normal equations on CPU; never update the DiT.

    Collection happens only in an explicit calibration run. The float64 normal
    equations can use roughly 650 MB for this model, independent of frame count.
    """

    def __init__(self, config, pipe, ridge=0.01):
        if ridge <= 0:
            raise ValueError("ridge must be positive")
        self.config = config
        self.identity = model_identity(pipe)
        self.layers = layer_names(pipe.transformer)
        self.ridge = ridge
        self.stats = {}
        self.pairs = 0

    def add(self, low, high):
        if set(low) != set(high) or set(low) != set(self.layers):
            raise ValueError("Need paired captures for every transformer block")
        for layer in self.layers:
            for kind in ("key", "value"):
                # Complete cells only: LR=P rows, HR=P*4 rows, same parent order.
                x = low[layer][kind].squeeze(0).permute(1, 0, 2).double()
                heads, count, dim = x.shape
                x = torch.cat([x, torch.ones(heads, count, 1, dtype=x.dtype)], dim=-1)
                y = high[layer][kind].reshape(1, count, 4, heads, dim)[0]
                name = (layer, kind)
                if name not in self.stats:
                    self.stats[name] = {
                        "xx": torch.zeros(heads, dim + 1, dim + 1, dtype=torch.float64),
                        "xy": torch.zeros(4, heads, dim + 1, dim, dtype=torch.float64),
                        "count": 0,
                    }
                stats = self.stats[name]
                xt = x.transpose(1, 2)
                stats["xx"].add_(xt @ x)
                for child in range(4):
                    stats["xy"][child].add_(xt @ y[:, child].permute(1, 0, 2).double())
                stats["count"] += count
        self.pairs += 1

    def save(self, path, frame_count):
        path = Path(path)
        if path.exists():
            raise FileExistsError("Refusing to overwrite calibration; choose a fresh output directory")
        if set(self.stats) != {(layer, kind) for layer in self.layers for kind in ("key", "value")}:
            raise ValueError("Calibration is incomplete")
        result = {}
        counts = {}
        for (layer, kind), stats in self.stats.items():
            xx = stats["xx"]
            dim = xx.shape[-1] - 1
            if stats["count"] < 2 * (dim + 1):
                raise ValueError(f"Too few samples for {layer}/{kind}; need at least {2 * (dim + 1)} per head")
            reg = xx.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8) * self.ridge
            identity = torch.eye(dim + 1, dtype=xx.dtype)[None]
            system = xx + reg[:, None, None] * identity
            # Leave the affine bias almost unregularized.
            system[:, -1, -1] -= reg * 0.999999
            solution = torch.linalg.solve(system[None], stats["xy"])
            prefix = f"{layer}.{kind}"
            result[prefix + ".weight"] = solution[:, :, :-1].float().contiguous()
            result[prefix + ".bias"] = solution[:, :, -1].float().contiguous()
            counts[prefix] = stats["count"]
        if any(not torch.isfinite(value).all() for value in result.values()):
            raise ValueError("Calibration produced non-finite maps; no artifact written")
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "fingerprint": self.config.fingerprint(),
            "calibration_identity": json.dumps(self.config.calibration_identity(), sort_keys=True),
            "model_identity": json.dumps(self.identity, sort_keys=True),
            "samples_per_head": json.dumps(counts, sort_keys=True),
            "frame_count": str(frame_count), "paired_steps": str(self.pairs),
            "ridge": str(self.ridge), "quality_validated": "false",
            "note": "Fitted K/V maps only. No DiT fine-tuning, learned region head or learned mixed-resolution decoder.",
        }
        save_file(result, str(path), metadata=metadata)
        return metadata
