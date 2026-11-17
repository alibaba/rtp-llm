"""DSV4.1-Flash norm-predictor metadata (``predictor_config.json``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

CONFIG_FILENAME = "predictor_config.json"
PREDICTOR_FILENAME = "norm_predictor_layer_{layer_id}.pt"

REQUIRED_FORMAT = "dsv41-positive-norm-predictor-v3"
REQUIRED_INPUT = "post_ffn_norm_pre_router_hidden_states"
REQUIRED_OUTPUT_TRANSFORM = "softplus"
REQUIRED_OUTPUT_EPSILON = 1e-6

# DSV4.1-Flash release constants validated at startup.
DSV41_FLASH_HIDDEN_SIZE = 5120
DSV41_FLASH_BOTTLENECK = 1024
DSV41_FLASH_NUM_EXPERTS = 384
DSV41_FLASH_NUM_LAYERS = 40


def _positive_int(raw: dict, key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"predictor_config.json: {key} must be a positive int, got {value!r}"
        )
    return value


@dataclass(frozen=True)
class NormPredictorConfig:
    predictor_dir: Path
    hidden_size: int
    bottleneck: int
    num_experts: int
    layers: Tuple[int, ...]
    output_epsilon: float

    def has_layer(self, layer_id: int) -> bool:
        return int(layer_id) in self.layers

    def predictor_path(self, layer_id: int) -> Path:
        if not self.has_layer(layer_id):
            raise ValueError(
                f"predictor layer {layer_id} not covered by {self.predictor_dir}"
            )
        return self.predictor_dir / PREDICTOR_FILENAME.format(layer_id=int(layer_id))

    def require(
        self,
        *,
        hidden_size: int,
        bottleneck: int,
        num_experts: int,
        num_layers: int,
    ) -> None:
        """Fail fast when the predictor set does not match the served model."""
        if self.hidden_size != hidden_size:
            raise ValueError(
                f"predictor hidden_size={self.hidden_size} != model dim={hidden_size}"
            )
        if self.bottleneck != bottleneck:
            raise ValueError(
                f"predictor bottleneck={self.bottleneck} != expected {bottleneck}"
            )
        if self.num_experts != num_experts:
            raise ValueError(
                f"predictor num_experts={self.num_experts} != model routed experts={num_experts}"
            )
        if self.layers != tuple(range(int(num_layers))):
            raise ValueError(
                f"predictor layers must cover 0..{int(num_layers) - 1}, "
                f"got {list(self.layers)}"
            )

    @classmethod
    def load(cls, predictor_dir) -> "NormPredictorConfig":
        directory = Path(predictor_dir).expanduser()
        config_path = directory / CONFIG_FILENAME
        if not config_path.is_file():
            raise FileNotFoundError(f"norm-predictor config not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if raw.get("format") != REQUIRED_FORMAT:
            raise ValueError(
                f"{config_path}: format must be {REQUIRED_FORMAT!r}, got {raw.get('format')!r}"
            )
        if raw.get("input") != REQUIRED_INPUT:
            raise ValueError(
                f"{config_path}: input must be {REQUIRED_INPUT!r}, got {raw.get('input')!r}"
            )
        if raw.get("output_transform") != REQUIRED_OUTPUT_TRANSFORM:
            raise ValueError(
                f"{config_path}: output_transform must be {REQUIRED_OUTPUT_TRANSFORM!r}"
            )
        epsilon = raw.get("output_epsilon")
        if (
            not isinstance(epsilon, (int, float))
            or abs(float(epsilon) - REQUIRED_OUTPUT_EPSILON) > 1e-12
        ):
            raise ValueError(
                f"{config_path}: output_epsilon must be {REQUIRED_OUTPUT_EPSILON}, got {epsilon!r}"
            )
        layers = tuple(int(layer_id) for layer_id in raw.get("layers") or ())
        if (
            not layers
            or layers != tuple(sorted(set(layers)))
            or layers != tuple(range(len(layers)))
        ):
            raise ValueError(
                f"{config_path}: layers must be contiguous 0..N-1, got {list(layers)}"
            )
        missing = [
            str(directory / PREDICTOR_FILENAME.format(layer_id=layer_id))
            for layer_id in layers
            if not (directory / PREDICTOR_FILENAME.format(layer_id=layer_id)).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"norm-predictor files missing: {missing}")
        return cls(
            predictor_dir=directory,
            hidden_size=_positive_int(raw, "hidden_size"),
            bottleneck=_positive_int(raw, "bottleneck"),
            num_experts=_positive_int(raw, "num_experts"),
            layers=layers,
            output_epsilon=float(epsilon),
        )
