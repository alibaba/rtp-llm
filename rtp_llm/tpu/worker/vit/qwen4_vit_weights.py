# -*- coding: utf-8 -*-
"""Qwen4Exp ViT configuration parsing and safetensors BF16 weight loading."""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass
import json
import os
from types import MappingProxyType
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from rtp_llm.tpu.worker.runtime.bf16_wire import as_bf16_u16, bf16_u16_to_f32
from rtp_llm.tpu.worker.weights import safetensors_io as ckpt

__all__ = [
    "Qwen4VitConfig",
    "Qwen4VitWeights",
    "load_qwen4_vit_weights",
    "parse_qwen4_vit_config",
    "read_vit_config_from_ckpt",
    "vit_weights_from_mapping",
]

_SUPPORTED_VIT_DTYPES = frozenset(("BF16", "BFLOAT16", "F16", "FLOAT16", "F32", "FLOAT32"))


@dataclass(frozen=True)
class Qwen4VitConfig:
    """Configuration for the Qwen4Exp 27-layer BF16 Vision Transformer."""

    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    out_hidden_size: int = 2560
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    num_position_embeddings: int = 2304
    in_channels: int = 3
    hidden_act: str = "gelu_pytorch_tanh"
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def spatial_merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def num_grid_per_side(self) -> int:
        side = int(round(self.num_position_embeddings ** 0.5))
        if side * side != self.num_position_embeddings:
            raise ValueError(
                f"num_position_embeddings={self.num_position_embeddings} must be a square"
            )
        return side

    @property
    def patch_input_dim(self) -> int:
        return (
            self.in_channels
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size
        )


def parse_qwen4_vit_config(raw: Optional[Mapping[str, Any]]) -> Qwen4VitConfig:
    """Parse ``vision_config`` dict (or top-level ``config.json``) into ``Qwen4VitConfig``."""
    if not raw:
        return Qwen4VitConfig()
    vc = raw.get("vision_config") if "vision_config" in raw else raw
    if vc is None:
        return Qwen4VitConfig()
    vc_cls = type(vc)
    if not (vc_cls is dict or vc_cls is MappingProxyType or dict in vc_cls.__mro__ or AbcMapping in vc_cls.__mro__):
        raise ValueError(f"vision_config must be mapping, got {vc_cls.__name__}")
    deepstack = vc.get("deepstack_visual_indexes")
    if deepstack:
        raise ValueError(
            f"Qwen4VitRunner expects non-DeepStack vision tower, got deepstack_visual_indexes={deepstack!r}"
        )
    return Qwen4VitConfig(
        depth=int(vc.get("depth", 27)),
        hidden_size=int(vc.get("hidden_size", 1152)),
        intermediate_size=int(vc.get("intermediate_size", 4304)),
        num_heads=int(vc.get("num_heads", 16)),
        out_hidden_size=int(vc.get("out_hidden_size", 2560)),
        patch_size=int(vc.get("patch_size", 16)),
        spatial_merge_size=int(vc.get("spatial_merge_size", 2)),
        temporal_patch_size=int(vc.get("temporal_patch_size", 2)),
        num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
        in_channels=int(vc.get("in_channels", 3)),
        hidden_act=str(vc.get("hidden_act", "gelu_pytorch_tanh")),
        norm_eps=float(vc.get("norm_eps", 1e-6)),
        rope_theta=float(vc.get("rope_theta", 10000.0)),
    )


def read_vit_config_from_ckpt(ckpt_path: str) -> Qwen4VitConfig:
    """Read ``vision_config`` from ``<ckpt_path>/config.json`` if present."""
    cfg_path = os.path.join(str(ckpt_path), "config.json")
    if not os.path.isfile(cfg_path):
        return Qwen4VitConfig()
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return parse_qwen4_vit_config(raw)


def _detect_visual_prefix(keys: Any) -> str:
    anchor = "blocks.0.norm1.weight"
    for k in keys:
        if k.endswith("visual." + anchor):
            return k[: -len(anchor)]
        if k == anchor:
            return ""
    raise ValueError(f"cannot locate vision weights (no key ending with {anchor!r})")


def _expected_visual_suffixes(depth: int) -> Tuple[str, ...]:
    keys = [
        "patch_embed.proj.weight",
        "patch_embed.proj.bias",
        "pos_embed.weight",
        "merger.norm.weight",
        "merger.norm.bias",
        "merger.linear_fc1.weight",
        "merger.linear_fc1.bias",
        "merger.linear_fc2.weight",
        "merger.linear_fc2.bias",
    ]
    for i in range(int(depth)):
        p = f"blocks.{i}."
        keys.extend(
            (
                p + "norm1.weight",
                p + "norm1.bias",
                p + "norm2.weight",
                p + "norm2.bias",
                p + "attn.qkv.weight",
                p + "attn.qkv.bias",
                p + "attn.proj.weight",
                p + "attn.proj.bias",
                p + "mlp.linear_fc1.weight",
                p + "mlp.linear_fc1.bias",
                p + "mlp.linear_fc2.weight",
                p + "mlp.linear_fc2.bias",
            )
        )
    return tuple(keys)


def _to_bf16_u16(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(as_bf16_u16(arr))


class Qwen4VitWeights(NamedTuple):
    """Scan-ready BF16-u16 (plus F32 pos_embed) Qwen4Exp ViT weight bundle."""

    patch_proj_w_u16: Any
    patch_proj_b_u16: Any
    pos_embed_f32: Any
    norm1_w_u16: Any
    norm1_b_u16: Any
    norm2_w_u16: Any
    norm2_b_u16: Any
    qkv_w_u16: Any
    qkv_b_u16: Any
    proj_w_u16: Any
    proj_b_u16: Any
    fc1_w_u16: Any
    fc1_b_u16: Any
    fc2_w_u16: Any
    fc2_b_u16: Any
    merger_norm_w_u16: Any
    merger_norm_b_u16: Any
    merger_fc1_w_u16: Any
    merger_fc1_b_u16: Any
    merger_fc2_w_u16: Any
    merger_fc2_b_u16: Any


def _pack_weights(raw: Mapping[str, np.ndarray], cfg: Qwen4VitConfig) -> Qwen4VitWeights:
    """Stack per-layer weights into scan-ready BF16-u16 arrays."""
    d = int(cfg.depth)
    patch_w = raw["patch_embed.proj.weight"].reshape(cfg.hidden_size, cfg.patch_input_dim)
    return Qwen4VitWeights(
        patch_proj_w_u16=patch_w,
        patch_proj_b_u16=raw["patch_embed.proj.bias"].reshape(cfg.hidden_size),
        pos_embed_f32=bf16_u16_to_f32(raw["pos_embed.weight"]).reshape(
            cfg.num_position_embeddings, cfg.hidden_size
        ),
        norm1_w_u16=np.stack([raw[f"blocks.{i}.norm1.weight"] for i in range(d)], axis=0),
        norm1_b_u16=np.stack([raw[f"blocks.{i}.norm1.bias"] for i in range(d)], axis=0),
        norm2_w_u16=np.stack([raw[f"blocks.{i}.norm2.weight"] for i in range(d)], axis=0),
        norm2_b_u16=np.stack([raw[f"blocks.{i}.norm2.bias"] for i in range(d)], axis=0),
        qkv_w_u16=np.stack([raw[f"blocks.{i}.attn.qkv.weight"] for i in range(d)], axis=0),
        qkv_b_u16=np.stack([raw[f"blocks.{i}.attn.qkv.bias"] for i in range(d)], axis=0),
        proj_w_u16=np.stack([raw[f"blocks.{i}.attn.proj.weight"] for i in range(d)], axis=0),
        proj_b_u16=np.stack([raw[f"blocks.{i}.attn.proj.bias"] for i in range(d)], axis=0),
        fc1_w_u16=np.stack([raw[f"blocks.{i}.mlp.linear_fc1.weight"] for i in range(d)], axis=0),
        fc1_b_u16=np.stack([raw[f"blocks.{i}.mlp.linear_fc1.bias"] for i in range(d)], axis=0),
        fc2_w_u16=np.stack([raw[f"blocks.{i}.mlp.linear_fc2.weight"] for i in range(d)], axis=0),
        fc2_b_u16=np.stack([raw[f"blocks.{i}.mlp.linear_fc2.bias"] for i in range(d)], axis=0),
        merger_norm_w_u16=raw["merger.norm.weight"],
        merger_norm_b_u16=raw["merger.norm.bias"],
        merger_fc1_w_u16=raw["merger.linear_fc1.weight"],
        merger_fc1_b_u16=raw["merger.linear_fc1.bias"],
        merger_fc2_w_u16=raw["merger.linear_fc2.weight"],
        merger_fc2_b_u16=raw["merger.linear_fc2.bias"],
    )


def vit_weights_from_mapping(
    tensors: Mapping[str, Any], cfg: Qwen4VitConfig
) -> Qwen4VitWeights:
    """Build packed ViT weights from an in-memory ``state_dict`` / mapping."""
    prefix = _detect_visual_prefix(tensors.keys())
    raw: Dict[str, np.ndarray] = {}
    for suffix in _expected_visual_suffixes(cfg.depth):
        full = prefix + suffix
        if full not in tensors:
            raise KeyError(f"missing ViT weight tensor {full!r}")
        raw[suffix] = _to_bf16_u16(tensors[full])
    return _pack_weights(raw, cfg)


def _read_ref_u16(model_dir: str, ref: ckpt.TensorRef) -> np.ndarray:
    dt = str(ref.dtype).upper()
    if dt not in _SUPPORTED_VIT_DTYPES:
        raise ValueError(f"unsupported ViT tensor dtype {ref.dtype!r} for {ref.name!r}")
    arr = ckpt.read_tensor(model_dir, ref, bf16_as_u16=True)
    return _to_bf16_u16(arr).copy()


def load_qwen4_vit_weights(ckpt_path: str, cfg: Qwen4VitConfig) -> Qwen4VitWeights:
    """Load all ``model.visual.*`` BF16 tensors from a safetensors checkpoint directory."""
    model_dir = str(ckpt_path)
    single_file = os.path.join(model_dir, "model.safetensors")
    pattern = (
        "model.safetensors"
        if (not ckpt.has_shard_index(model_dir) and os.path.isfile(single_file))
        else ckpt.SHARD_PATTERN
    )
    refs = ckpt.scan_checkpoint(model_dir, pattern=pattern).refs
    prefix = _detect_visual_prefix(refs.keys())
    raw: Dict[str, np.ndarray] = {}
    for suffix in _expected_visual_suffixes(cfg.depth):
        full = prefix + suffix
        if full not in refs:
            raise KeyError(f"missing ViT weight tensor {full!r} in {model_dir!r}")
        raw[suffix] = _read_ref_u16(model_dir, refs[full])
    return _pack_weights(raw, cfg)
