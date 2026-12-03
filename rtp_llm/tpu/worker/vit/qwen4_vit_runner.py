# -*- coding: utf-8 -*-
"""TPU JAX ViT Worker Runner (``PY_VIT`` / ``VIT_SEPARATION=1``) for Qwen4Exp."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from rtp_llm.tpu.protocol import (
    INPUT_VIT_GRID_THW,
    INPUT_VIT_PIXELS,
    OUTPUT_VIT_FEATURES,
    OUTPUT_VIT_POSITIONS,
)
from rtp_llm.tpu.worker.runtime.bf16_wire import (
    bf16_u16_to_f32,
    encode_bf16_wire,
    wire_to_bf16_u16,
)
from rtp_llm.tpu.worker.runtime.runner_base import RunnerBase
from rtp_llm.tpu.worker.vit.qwen4_vit_jax import Qwen4VitJaxExecutor
from rtp_llm.tpu.worker.vit.qwen4_vit_weights import (
    Qwen4VitConfig,
    Qwen4VitWeights,
    load_qwen4_vit_weights,
    parse_qwen4_vit_config,
    read_vit_config_from_ckpt,
    vit_weights_from_mapping,
)

__all__ = ["Qwen4VitRunner", "runner_factory"]

_WIRE_BUF_TYPES = (bytes, bytearray, memoryview)


def _decode_wire_array(raw: Any) -> np.ndarray:
    if type(raw) in (tuple, list) and len(raw) == 3 and type(raw[0]) in _WIRE_BUF_TYPES:
        buf, dt, shp = raw[0], str(raw[1]).lower(), tuple(int(d) for d in raw[2])
        if dt == "bfloat16":
            return bf16_u16_to_f32(wire_to_bf16_u16(bytes(buf), shp))
        if dt in ("float16", "float32"):
            return np.frombuffer(buf, dtype=np.dtype(dt)).reshape(shp).astype(np.float32, copy=True)
        raise ValueError(f"unsupported ViT wire dtype {dt!r}")
    return np.asarray(raw, dtype=np.float32)


class Qwen4VitRunner(RunnerBase):
    """Standalone TPU ViT runner executing Qwen4Exp visual encoding in JAX BF16."""

    name = "qwen4_vit_runner"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.vit_cfg: Optional[Qwen4VitConfig] = None
        self._executor: Optional[Qwen4VitJaxExecutor] = None
        self._weights_ready: bool = False
        self._device_index: int = 0
        self._local_device_index: int = 0

    def init(self) -> None:
        vc_override = self.config.get("vision_config")
        model_path = str(self.config.get("model_path") or "")
        if vc_override is not None:
            cfg = parse_qwen4_vit_config(vc_override)
        elif model_path:
            cfg = read_vit_config_from_ckpt(model_path)
        else:
            cfg = Qwen4VitConfig()
        self.vit_cfg = cfg

        raw_devs = self.config.get("device_indices")
        raw_idx = self.config.get("device_index")
        if raw_devs and (raw_idx is None or int(raw_idx) == 0):
            dev_idx = int(raw_devs[0])
        elif raw_idx is not None:
            dev_idx = int(raw_idx)
        else:
            dev_idx = 0
        self._device_index = dev_idx

        raw_local_idx = self.config.get("local_device_index")
        local_dev_idx = int(raw_local_idx) if raw_local_idx is not None else dev_idx
        self._local_device_index = local_dev_idx

        in_mem_weights = self.config.get("vit_weights")
        packed: Qwen4VitWeights
        if in_mem_weights is not None:
            packed = vit_weights_from_mapping(in_mem_weights, cfg)
        elif model_path:
            packed = load_qwen4_vit_weights(model_path, cfg)
        else:
            raise ValueError("Qwen4VitRunner.init requires either model_path or vit_weights")
        self._executor = Qwen4VitJaxExecutor(packed, cfg, device_index=local_dev_idx)
        self._weights_ready = True

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self._executor is None or not self._weights_ready:
            raise RuntimeError("Qwen4VitRunner.forward called before init()")
        if INPUT_VIT_PIXELS not in inputs or INPUT_VIT_GRID_THW not in inputs:
            raise KeyError(
                f"Qwen4VitRunner.forward requires {INPUT_VIT_PIXELS!r} and {INPUT_VIT_GRID_THW!r}"
            )
        pixels = _decode_wire_array(inputs[INPUT_VIT_PIXELS])
        grid_thw = np.asarray(inputs[INPUT_VIT_GRID_THW], dtype=np.int32).reshape(-1, 3)
        feats_f32, positions = self._executor.forward(pixels, grid_thw)
        wire_feats = encode_bf16_wire(feats_f32)
        return {
            "hidden_states": wire_feats,
            OUTPUT_VIT_FEATURES: wire_feats,
            OUTPUT_VIT_POSITIONS: positions.tolist(),
        }

    def state(self) -> Dict[str, Any]:
        cfg = self.vit_cfg
        return {
            "runner": self.name,
            "weights_ready": self._weights_ready,
            "device_index": self._device_index,
            "local_device_index": self._local_device_index,
            "config": (
                {
                    "depth": cfg.depth,
                    "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size,
                    "num_heads": cfg.num_heads,
                    "out_hidden_size": cfg.out_hidden_size,
                    "patch_size": cfg.patch_size,
                    "spatial_merge_size": cfg.spatial_merge_size,
                    "temporal_patch_size": cfg.temporal_patch_size,
                    "num_position_embeddings": cfg.num_position_embeddings,
                }
                if cfg is not None
                else {}
            ),
            "buckets_compiled": (
                list(self._executor.compiled_buckets())
                if self._executor is not None
                else []
            ),
        }


def runner_factory(config: Dict[str, Any]) -> Qwen4VitRunner:
    return Qwen4VitRunner(config)
