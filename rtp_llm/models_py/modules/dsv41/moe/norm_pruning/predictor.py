"""Per-layer norm predictor: ``softplus(fc2(relu(fc1(x) + b1)) + b2) + eps``."""

from __future__ import annotations

import torch
from torch import nn

from .config import NormPredictorConfig

_REQUIRED_KEYS = ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")


class NormPredictorLayer(nn.Module):
    """Predictor weights are cast once from the FP8 checkpoint to ``compute_dtype``."""

    def __init__(
        self,
        config: NormPredictorConfig,
        layer_id: int,
        compute_dtype: torch.dtype,
    ):
        super().__init__()
        self.layer_id = int(layer_id)
        self.compute_dtype = compute_dtype
        self.output_epsilon = float(config.output_epsilon)
        self.fc1 = nn.Linear(config.hidden_size, config.bottleneck, dtype=compute_dtype)
        self.fc2 = nn.Linear(config.bottleneck, config.num_experts, dtype=compute_dtype)

    @classmethod
    def from_file(
        cls,
        config: NormPredictorConfig,
        layer_id: int,
        compute_dtype: torch.dtype,
    ) -> "NormPredictorLayer":
        layer = cls(config, layer_id, compute_dtype)
        path = config.predictor_path(layer_id)
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected_shapes = {
            "fc1.weight": (config.bottleneck, config.hidden_size),
            "fc1.bias": (config.bottleneck,),
            "fc2.weight": (config.num_experts, config.bottleneck),
            "fc2.bias": (config.num_experts,),
        }
        params = dict(layer.named_parameters())
        with torch.no_grad():
            for key in _REQUIRED_KEYS:
                tensor = state.get(key) if isinstance(state, dict) else None
                if tensor is None:
                    raise ValueError(f"{path}: tensor {key!r} is missing")
                if tuple(tensor.shape) != expected_shapes[key]:
                    raise ValueError(
                        f"{path}: {key} shape {tuple(tensor.shape)} != {expected_shapes[key]}"
                    )
                if not tensor.is_floating_point():
                    raise ValueError(
                        f"{path}: {key} dtype {tensor.dtype} is not floating point"
                    )
                params[key].copy_(tensor.to(compute_dtype))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        logits = self.fc2(torch.relu(self.fc1(x)))
        return torch.nn.functional.softplus(logits.float()) + self.output_epsilon
