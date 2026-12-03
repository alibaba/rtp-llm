# -*- coding: utf-8 -*-
"""Shared FP8/NVFP4/MXFP4/W4A8 expert binding, rhs transpose, MoE stacking, and EP placement."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib
import json
import logging
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from rtp_llm.tpu.worker.quant import fp8 as qfp8, mxfp as qm
from rtp_llm.tpu.worker.quant.mxfp import (
    load_quant_fn, quantize_moe_blk_sharded, quantize_moe_mxfp4_g32_chunked,
    quantize_moe_w4a8_b256_chunked, quantize_sharded_moe_leaf, w4a8_moe_supported,
)
from rtp_llm.tpu.worker.weights import safetensors_io as stio, spec_bind as sbind

__all__ = [
    "FP8_BLOCK_SIZE", "NVFP4_GROUP_SIZE", "MXFP4_GROUP_SIZE", "W4A8_BLOCK_SIZE", "MoeBindError",
    "ExpertFp8Block", "ExpertNvfp4Block", "MoeFp8Bound", "DeviceMoeBound", "Mxfp4ExpertBlock512",
    "BoundFfnMeta", "MoeGmmBind", "is_fp8_checkpoint",
    "is_nvfp4_checkpoint", "detect_checkpoint_prefixes", "group_layer_keys", "decode_scale_f32",
    "load_raw_linear", "dequant_fp8_blockwise_np", "expert_rhs_transpose", "write_rhs_transpose",
    "bind_moe_fp8", "bind_moe_nvfp4", "bind_moe_from_loaded", "bound_reference_experts",
    "device_put_bound", "stack_expert_layer_fp8", "stack_expert_layer_nvfp4", "ep_leaf_plan",
    "stack_expert_leaf_host", "stack_expert_leaf_by_plan", "moe_leaf_positions",
    "resolve_ep_geometry", "place_replicated_weights", "make_ep_gmm", "swap_cp_to_dp_spec",
    "pack_ep_device_shards", "w4a8_moe_supported", "quantize_moe_mxfp4_g32_chunked",
    "quantize_moe_w4a8_b256_chunked", "quantize_moe_blk_sharded", "quantize_sharded_moe_leaf",
    "load_quant_fn", "bind_mxfp4_expert_layer_block512", "quantize_mxfp8_to_row_fp8_device",
    "merge_bound_experts_into_layers",
]

FP8_BLOCK_SIZE, NVFP4_GROUP_SIZE, MXFP4_GROUP_SIZE, W4A8_BLOCK_SIZE = 128, 16, 32, 256
_MATRICES, _RS_AXIS, _LOG = ("gate_proj", "up_proj", "down_proj"), "b", logging.getLogger(__name__)
_ROW_FP8_CACHE: Dict[int, Any] = {}


class MoeBindError(ValueError):
    """Fail-fast expert weight binding, shape, or key-set contract error."""


def _is_map(obj: Any) -> bool:
    cls = type(obj)
    return cls is dict or cls is MappingProxyType or dict in cls.__mro__ or Mapping in cls.__mro__


@dataclass(frozen=True)
class ExpertFp8Block:
    name: str
    q: Any
    scale_inv: Any
    quant_mode: str = "fp8"

    def dequant(self) -> Any:
        return qfp8.dequant_blockwise_fp8(self.q, self.scale_inv)


@dataclass(frozen=True)
class ExpertNvfp4Block:
    """ModelOpt NVFP4 routed-expert bundle (uint8 nibbles + g16 E4M3 scale + F32 scale_2/input_scale)."""

    name: str
    q_u8: Any
    weight_scale_u8: Any
    weight_scale_2: Any
    input_scale: Any
    quant_mode: str = "nvfp4"

    def dequant(self) -> Any:
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import dequant_nvfp4_g16_np

        return dequant_nvfp4_g16_np(self.q_u8, self.weight_scale_u8, self.weight_scale_2)


@dataclass(frozen=True)
class MoeFp8Bound:
    w13_q: Any
    w2_q: Any
    w13_scale: Optional[Any]
    w2_scale: Optional[Any]
    inter: int
    hidden: int
    num_experts: int
    fp8: bool = True
    activation: str = "silu"
    quant_mode: str = "fp8"

    def validate(self) -> None:
        g, inter, hid = self.num_experts, self.inter, self.hidden
        if min(g, inter, hid) < 1:
            raise MoeBindError(f"expert dims must be positive: G={g} I={inter} H={hid}")
        if self.quant_mode == "nvfp4":
            if hid % NVFP4_GROUP_SIZE != 0 or inter % NVFP4_GROUP_SIZE != 0:
                raise MoeBindError(f"NVFP4 dims must be multiples of {NVFP4_GROUP_SIZE}: H={hid} I={inter}")
            if self.w13_q.shape != (g, hid // 2, 2 * inter) or self.w2_q.shape != (g, inter // 2, hid):
                raise MoeBindError(
                    f"NVFP4 w13={self.w13_q.shape}/w2={self.w2_q.shape} != "
                    f"[({g}, {hid // 2}, {2 * inter}), ({g}, {inter // 2}, {hid})]"
                )
            for nm, sc, shp in (
                ("w13_scale", self.w13_scale, (g, hid // NVFP4_GROUP_SIZE, 1, 2 * inter)),
                ("w2_scale", self.w2_scale, (g, inter // NVFP4_GROUP_SIZE, 1, hid)),
            ):
                if sc is None or tuple(sc.shape) != shp:
                    raise MoeBindError(f"NVFP4 {nm} {None if sc is None else (sc.shape, sc.dtype)} != {shp}")
                sc_arr = np.asarray(sc)
                if sc_arr.dtype not in (np.float32, np.dtype("<u2")) and str(sc_arr.dtype) != "bfloat16":
                    raise MoeBindError(f"NVFP4 {nm} dtype {sc_arr.dtype} must be float32, uint16, or bfloat16")
            if self.w13_q.dtype != np.uint8 or self.w2_q.dtype != np.uint8:
                raise MoeBindError("NVFP4 bundle q must stay uint8")
            return
        if self.w13_q.shape != (g, hid, 2 * inter) or self.w2_q.shape != (g, inter, hid):
            raise MoeBindError(
                f"expert dims/shapes invalid: G={g} I={inter} H={hid} w13={self.w13_q.shape} w2={self.w2_q.shape}"
            )
        if self.fp8:
            for nm, sc, shp in (
                ("w13_scale", self.w13_scale, (g, -(-hid // FP8_BLOCK_SIZE), 1, 2 * inter)),
                ("w2_scale", self.w2_scale, (g, -(-inter // FP8_BLOCK_SIZE), 1, hid)),
            ):
                if sc is None or tuple(sc.shape) != shp or np.asarray(sc).dtype != np.float32:
                    raise MoeBindError(f"{nm} invalid for gmm_v2 [G, K//128, 1, N] f32 contract {shp}")
            if self.w13_q.dtype != np.uint8 or self.w2_q.dtype != np.uint8:
                raise MoeBindError("fp8 bundle q must stay uint8")
        elif self.w13_scale is not None or self.w2_scale is not None:
            raise MoeBindError("non-fp8 expert bundle must not carry scales")


@dataclass(frozen=True)
class DeviceMoeBound:
    layer: int
    w13: Any
    w2: Any
    w13_scale: Optional[Any]
    w2_scale: Optional[Any]
    inter: int
    hidden: int
    num_experts: int
    fp8: bool = True
    device: Any = None
    quant_mode: str = "fp8"

    def leaf_shapes(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        if self.quant_mode == "nvfp4":
            return (self.num_experts, self.hidden // 2, 2 * self.inter), (self.num_experts, self.inter // 2, self.hidden)
        return (self.num_experts, self.hidden, 2 * self.inter), (self.num_experts, self.inter, self.hidden)


@dataclass(frozen=True)
class Mxfp4ExpertBlock512:
    w13: Any
    w13_scale: Any
    w2: Any
    w2_scale: Any
    activation: str = "silu"
    n_experts: int = 0


@dataclass(frozen=True)
class BoundFfnMeta:
    topk: int = 6
    activation: str = "silu"


@dataclass(frozen=True)
class MoeGmmBind:
    w13: Any
    w13_scale: Any
    w2: Any
    w2_scale: Any
    topk: int = 6
    activation: str = "silu"


def _read_quant_cfg(model_path: str, raw_cfg: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    cd = (
        raw_cfg
        if raw_cfg is not None
        else (
            json.loads(Path(cp).read_text(encoding="utf-8"))
            if (model_path and os.path.isfile(cp := os.path.join(model_path, "config.json")))
            else None
        )
    )
    if not _is_map(cd):
        return None
    tc = cd["text_config"] if "text_config" in cd else None
    qc = (cd["quantization_config"] if "quantization_config" in cd else None) or ((tc["quantization_config"] if "quantization_config" in tc else None) if _is_map(tc) else None)
    return qc if _is_map(qc) else None


def is_fp8_checkpoint(
    model_path: str, *, source: Optional[Any] = None, raw_cfg: Optional[Mapping[str, Any]] = None
) -> bool:
    qc = _read_quant_cfg(model_path, raw_cfg)
    if qc is not None and ("fp8" in str(qc["quant_method"] if "quant_method" in qc else "").lower() or str(qc["fmt"] if "fmt" in qc else "").lower().startswith("e4m3")):
        return True
    return bool(source is not None and any(n.endswith(".weight_scale_inv") or source.tensor_spec(n).dtype == "F8_E4M3" for n in source.keys()))


def is_nvfp4_checkpoint(
    model_path: str, *, source: Optional[Any] = None, raw_cfg: Optional[Mapping[str, Any]] = None
) -> bool:
    qc = _read_quant_cfg(model_path, raw_cfg)
    if qc is not None and str(qc["quant_method"] if "quant_method" in qc else "").lower() == "modelopt" and str(qc["quant_algo"] if "quant_algo" in qc else "").lower() == "nvfp4":
        return True
    return bool(source is not None and any(n.endswith(".weight_scale_2") for n in source.keys()))


def detect_checkpoint_prefixes(src: Any) -> Tuple[str, str, str]:
    p = "model.language_model." if any(k.startswith("model.language_model.") for k in src.keys()) else "model."
    return f"{p}layers.", f"{p}embed_tokens.weight", f"{p}norm.weight"


def group_layer_keys(src: Any, layer_prefix: str) -> Dict[int, List[str]]:
    by_l: Dict[int, List[str]] = {}
    pl = len(layer_prefix)
    for k in src.keys():
        if k.startswith(layer_prefix):
            head = k[pl:].split(".", 1)[0]
            if head.isdigit():
                by_l.setdefault(int(head), []).append(k)
    return by_l


def decode_scale_f32(raw_scale: Any) -> Any:
    a = np.asarray(raw_scale)
    if a.dtype == np.uint16:
        return importlib.import_module("rtp_llm.tpu.worker.runtime.bf16_wire").bf16_u16_to_f32(a)
    return np.asarray(a, dtype=np.float32)


def _check_2d(q: Any, s: Any, blk: int) -> Tuple[Any, Any, int, int]:
    qa, sa = np.asarray(q), np.asarray(s, dtype=np.float32)
    if qa.ndim != 2 or sa.ndim != 2:
        raise MoeBindError(f"expert matrix must be 2D, got q={qa.shape} s={sa.shape}")
    r, c = qa.shape
    br, bc = -(-r // blk), -(-c // blk)
    if sa.shape != (br, bc):
        raise MoeBindError(f"scale_inv {sa.shape} != ({br}, {bc}) for block={blk}")
    return qa, sa, r, br


def expert_rhs_transpose(q: Any, scale_inv: Any, block: int = FP8_BLOCK_SIZE) -> Tuple[Any, Any]:
    qa, sa, r, _ = _check_2d(q, scale_inv, block)
    return np.ascontiguousarray(qa.T), np.ascontiguousarray(np.repeat(sa.T[:, None, :], block, axis=-1)[:, :, :r])


def write_rhs_transpose(q: Any, scale_inv: Any, q_dst: Any, scale_dst: Any, block: int = FP8_BLOCK_SIZE) -> None:
    qa, sa, r, br = _check_2d(q, scale_inv, block)
    q_dst[...] = qa.T
    s_kn = sa.T
    for bi in range(br):
        scale_dst[:, 0, bi * block : min(r, (bi + 1) * block)] = s_kn[:, bi : bi + 1]


def dequant_fp8_blockwise_np(
    w_u8: Any, sc: Any, *, block_size: Tuple[int, int] = (FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
) -> Any:
    raw = w_u8.view(np.uint8) if str(w_u8.dtype) == "float8_e4m3fn" else np.asarray(w_u8, dtype=np.uint8)
    return np.ascontiguousarray(qfp8.dequant_blockwise_fp8(raw, sc, block=block_size))


def load_raw_linear(src: Any, key: str, buf: Mapping[str, Any]) -> Tuple[Any, Optional[Any]]:
    import ml_dtypes

    arr = np.asarray(buf[key] if key in buf else next(src.iter_tensors([key]))[1])
    dt = src.tensor_spec(key).dtype
    if str(arr.dtype) == "bfloat16":
        return np.ascontiguousarray(arr), None
    if dt == "BF16" or (arr.dtype == np.uint16 and str(arr.dtype) != "float16"):
        return np.ascontiguousarray(arr.view(ml_dtypes.bfloat16)), None
    if dt == "F8_E4M3" or arr.dtype == np.uint8 or str(arr.dtype) == "float8_e4m3fn":
        base = key[:-7] if key.endswith(".weight") else key
        sk = next((c for c in (f"{key}_scale_inv", f"{base}.weight_scale_inv", f"{base}.scale") if c in src), None)
        sr = np.asarray(buf[sk] if sk in buf else next(src.iter_tensors([sk]))[1]) if sk is not None else None
        sc = None if sr is None else (sr.astype(np.float32) if str(sr.dtype) == "bfloat16" else decode_scale_f32(sr))
        raw_u8 = arr.view(np.uint8) if str(arr.dtype) == "float8_e4m3fn" else np.asarray(arr, dtype=np.uint8)
        return np.ascontiguousarray(raw_u8.view(ml_dtypes.float8_e4m3fn)), sc
    return np.ascontiguousarray(arr.astype(np.float32)), None


def _parse_exp_keys(
    experts: Mapping[str, Any], prefix: str, num_experts: int, matrices: Tuple[str, str, str] = _MATRICES
) -> Dict[int, Tuple[Any, ...]]:
    ms, per, pfx = set(matrices), {}, f"{prefix}.experts."
    for base, blk in experts.items():
        p = base[len(pfx) :].split(".") if base.startswith(pfx) else []
        if len(p) != 2 or not p[0].isdigit() or p[1] not in ms or not 0 <= int(p[0]) < num_experts:
            raise MoeBindError(f"invalid expert key {base!r} under {prefix!r}")
        per.setdefault(int(p[0]), {})[p[1]] = blk
    if set(per) != set(range(num_experts)) or any(len(v) != len(ms) for v in per.values()):
        raise MoeBindError(f"expert set/matrices mismatch for {prefix!r} ({len(per)}/{num_experts})")
    return {eid: tuple(slots[m] for m in matrices) for eid, slots in per.items()}


def bind_moe_fp8(
    experts: Mapping[str, Any], *, prefix: str, num_experts: int, inter: int, hidden: int,
    matrices: Tuple[str, str, str] = _MATRICES, pop_from: Optional[Dict[str, Any]] = None,
) -> MoeFp8Bound:
    per = _parse_exp_keys(experts, prefix, num_experts, matrices)
    n_e, k_h, i_d = int(num_experts), int(hidden), int(inter)
    w13_q, w2_q = np.empty((n_e, k_h, 2 * i_d), np.uint8), np.empty((n_e, i_d, k_h), np.uint8)
    w13_s = np.empty((n_e, -(-k_h // FP8_BLOCK_SIZE), 1, 2 * i_d), np.float32)
    w2_s = np.empty((n_e, -(-i_d // FP8_BLOCK_SIZE), 1, k_h), np.float32)
    for e in range(n_e):
        g, u, d = per[e]
        if tuple(np.asarray(g.q).shape) != (i_d, k_h) or tuple(np.asarray(u.q).shape) != (i_d, k_h) or tuple(np.asarray(d.q).shape) != (k_h, i_d):
            raise MoeBindError(f"expert {e} q shape mismatch for {(i_d, k_h)}")
        write_rhs_transpose(g.q, g.scale_inv, w13_q[e, :, :i_d], w13_s[e, :, :, :i_d])
        write_rhs_transpose(u.q, u.scale_inv, w13_q[e, :, i_d:], w13_s[e, :, :, i_d:])
        write_rhs_transpose(d.q, d.scale_inv, w2_q[e], w2_s[e])
        if pop_from is not None:
            for m in matrices:
                pop_from.pop(f"{prefix}.experts.{e}.{m}", None)
            del per[e]
    b = MoeFp8Bound(w13_q, w2_q, w13_s, w2_s, i_d, k_h, n_e)
    b.validate()
    return b


def bind_moe_nvfp4(
    experts: Mapping[str, Any], *, prefix: str, num_experts: int, inter: int, hidden: int,
    matrices: Tuple[str, str, str] = _MATRICES, pop_from: Optional[Dict[str, Any]] = None,
) -> MoeFp8Bound:
    """Bind ``ExpertNvfp4Block`` dict to KN uint8 + folded g16 scales ``MoeFp8Bound``."""
    from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import fold_nvfp4_g16_scales_np, pack_nvfp4_kn_u8_np

    per = _parse_exp_keys(experts, prefix, num_experts, matrices)
    n_e, k_h, i_d = int(num_experts), int(hidden), int(inter)
    if k_h % NVFP4_GROUP_SIZE != 0 or i_d % NVFP4_GROUP_SIZE != 0:
        raise MoeBindError(f"NVFP4 bind dims must be multiples of {NVFP4_GROUP_SIZE}: H={k_h} I={i_d}")
    w13_q, w2_q = np.empty((n_e, k_h // 2, 2 * i_d), dtype=np.uint8), np.empty((n_e, i_d // 2, k_h), dtype=np.uint8)
    w13_s = np.empty((n_e, k_h // NVFP4_GROUP_SIZE, 1, 2 * i_d), dtype=np.float32)
    w2_s = np.empty((n_e, i_d // NVFP4_GROUP_SIZE, 1, k_h), dtype=np.float32)
    for e in range(n_e):
        g, u, d = per[e]
        for want, blocks in (((i_d, k_h // 2), (g, u)), ((k_h, i_d // 2), (d,))):
            for blk in blocks:
                if tuple(np.asarray(blk.q_u8).shape) != want:
                    raise MoeBindError(f"expert {e} NVFP4 q shape {np.asarray(blk.q_u8).shape} != {want}")
        w13_q[e, :, :i_d], w13_q[e, :, i_d:] = pack_nvfp4_kn_u8_np(g.q_u8), pack_nvfp4_kn_u8_np(u.q_u8)
        w13_s[e, :, :, :i_d] = fold_nvfp4_g16_scales_np(g.weight_scale_u8, g.weight_scale_2)
        w13_s[e, :, :, i_d:] = fold_nvfp4_g16_scales_np(u.weight_scale_u8, u.weight_scale_2)
        w2_q[e] = pack_nvfp4_kn_u8_np(d.q_u8)
        w2_s[e] = fold_nvfp4_g16_scales_np(d.weight_scale_u8, d.weight_scale_2)
        if pop_from is not None:
            for m in matrices:
                pop_from.pop(f"{prefix}.experts.{e}.{m}", None)
            del per[e]
    bound = MoeFp8Bound(w13_q, w2_q, w13_s, w2_s, i_d, k_h, n_e, fp8=False, quant_mode="nvfp4")
    bound.validate()
    return bound


def bind_moe_from_loaded(loaded: Any, prefix: str, *, pop_experts: bool = False) -> MoeFp8Bound:
    """Bind loaded expert container into ``MoeFp8Bound`` across FP8, NVFP4, or BF16 fallback."""
    cfg = loaded.cfg
    experts = {base: blk for base, blk in loaded.experts.items() if base.startswith(f"{prefix}.experts.")}
    if not experts:
        raise MoeBindError(f"loaded container missing experts under {prefix!r}")
    inter = int(cfg.moe_intermediate_size)
    if loaded.fp8_weights:
        pop_dict = loaded.experts if pop_experts else None
        first_blk = next(iter(experts.values()))
        if first_blk.quant_mode == "nvfp4":
            return bind_moe_nvfp4(experts, prefix=prefix, num_experts=cfg.num_experts, inter=inter, hidden=cfg.hidden_size, pop_from=pop_dict)
        return bind_moe_fp8(experts, prefix=prefix, num_experts=cfg.num_experts, inter=inter, hidden=cfg.hidden_size, pop_from=pop_dict)
    per = _parse_exp_keys(experts, prefix, cfg.num_experts)
    w13_list, w2_list = [], []
    for e in range(cfg.num_experts):
        g, u, d = (np.asarray(m, np.float32) for m in per[e])
        w13_list.append(np.concatenate([g.T, u.T], axis=-1))
        w2_list.append(d.T)
    return MoeFp8Bound(np.stack(w13_list), np.stack(w2_list), None, None, inter, cfg.hidden_size, cfg.num_experts, fp8=False, quant_mode="bf16")


def bound_reference_experts(bound: MoeFp8Bound) -> Dict[int, Tuple[Any, Any, Any]]:
    bound.validate()
    if bound.quant_mode == "nvfp4":
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import unpack_u8_nibbles_np

        out: Dict[int, Tuple[Any, Any, Any]] = {}
        for e in range(bound.num_experts):
            w13_vals = unpack_u8_nibbles_np(bound.w13_q[e], k_axis=-2)
            w13_sc = decode_scale_f32(bound.w13_scale[e])  # type: ignore[index]
            h_dim = w13_vals.shape[0]
            w13 = (w13_vals.reshape(h_dim // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE, -1) * w13_sc).reshape(h_dim, -1)
            w2_vals = unpack_u8_nibbles_np(bound.w2_q[e], k_axis=-2)
            w2_sc = decode_scale_f32(bound.w2_scale[e])  # type: ignore[index]
            i_dim = w2_vals.shape[0]
            w2 = (w2_vals.reshape(i_dim // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE, -1) * w2_sc).reshape(i_dim, -1)
            out[e] = (np.ascontiguousarray(w13[:, : bound.inter].T), np.ascontiguousarray(w13[:, bound.inter :].T), np.ascontiguousarray(w2.T))
        return out
    if not bound.fp8:
        return {
            e: (np.ascontiguousarray(bound.w13_q[e, :, : bound.inter].T), np.ascontiguousarray(bound.w13_q[e, :, bound.inter :].T), np.ascontiguousarray(bound.w2_q[e].T))
            for e in range(bound.num_experts)
        }
    r13, r2 = np.arange(bound.w13_q.shape[1]) // FP8_BLOCK_SIZE, np.arange(bound.w2_q.shape[1]) // FP8_BLOCK_SIZE
    out_fp8: Dict[int, Tuple[Any, Any, Any]] = {}
    for e in range(bound.num_experts):
        w13 = (qfp8.decode_e4m3(bound.w13_q[e]) * np.asarray(bound.w13_scale[e], np.float32)[r13][:, 0, :]).astype(np.float32)  # type: ignore[index]
        w2 = (qfp8.decode_e4m3(bound.w2_q[e]) * np.asarray(bound.w2_scale[e], np.float32)[r2][:, 0, :]).astype(np.float32)  # type: ignore[index]
        out_fp8[e] = (np.ascontiguousarray(w13[:, : bound.inter].T), np.ascontiguousarray(w13[:, bound.inter :].T), np.ascontiguousarray(w2.T))
    return out_fp8


def _nvfp4_scale_to_jax(sc: Any, lax: Any, jnp: Any, target_dt: Any) -> Any:
    arr = jnp.asarray(sc)
    if arr.dtype == jnp.uint16:
        arr = lax.bitcast_convert_type(arr, jnp.bfloat16)
    return arr if arr.dtype == target_dt else arr.astype(target_dt)


def device_put_bound(bound: MoeFp8Bound) -> Tuple[Any, Any, Optional[Any], Optional[Any]]:
    jax, lax, jnp = sbind.require_worker_jax()
    if bound.quant_mode == "nvfp4":
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import pack_nvfp4_to_tpu_rhs

        is_tpu = str(jax.default_backend()) == "tpu"
        w13 = pack_nvfp4_to_tpu_rhs(bound.w13_q, allow_native_fp4=is_tpu)
        w2 = pack_nvfp4_to_tpu_rhs(bound.w2_q, allow_native_fp4=is_tpu)
        sc_dt = jnp.bfloat16 if is_tpu else jnp.float32
        s13 = None if bound.w13_scale is None else _nvfp4_scale_to_jax(bound.w13_scale, lax, jnp, sc_dt)
        s2 = None if bound.w2_scale is None else _nvfp4_scale_to_jax(bound.w2_scale, lax, jnp, sc_dt)
        return w13, w2, s13, s2
    w13, w2 = jnp.asarray(bound.w13_q), jnp.asarray(bound.w2_q)
    if bound.fp8:
        w13 = lax.bitcast_convert_type(w13, jnp.float8_e4m3fn)
        w2 = lax.bitcast_convert_type(w2, jnp.float8_e4m3fn)
    s13 = None if bound.w13_scale is None else jnp.asarray(bound.w13_scale, jnp.float32)
    s2 = None if bound.w2_scale is None else jnp.asarray(bound.w2_scale, jnp.float32)
    return w13, w2, s13, s2


_NVFP4_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale", ".weight_scale_2", ".input_scale")
_NVFP4_REQUIRED_SUFFIXES = (".weight", ".weight_scale", ".weight_scale_2", ".input_scale")


def _dispatch_stack_chunks(
    items: Sequence[Any], fill_fn: Callable[[Sequence[Any]], None], stack_pool: Optional[ThreadPoolExecutor],
) -> None:
    if stack_pool is not None and len(items) >= 16:
        csz = -(-len(items) // min(16, len(items)))
        for fut in [stack_pool.submit(fill_fn, items[o : o + csz]) for o in range(0, len(items), csz)]:
            fut.result()
    else:
        fill_fn(items)


def stack_expert_layer_fp8(
    src_tensors: Dict[str, Any], *, num_experts: int, hidden: int, inter: int, key_prefix: str,
    fp8: bool = True, scale_suffix: str = ".weight_scale_inv", matrices: Tuple[str, str, str] = _MATRICES,
    block: int = FP8_BLOCK_SIZE, stack_pool: Optional[ThreadPoolExecutor] = None,
    error: stio.ErrorFactory = MoeBindError,
) -> Tuple[Any, Any, Optional[Any], Optional[Any]]:
    e, h, i_d = int(num_experts), int(hidden), int(inter)
    w13 = np.empty((e, h, 2 * i_d), np.uint8 if fp8 else np.uint16)
    w2 = np.empty((e, i_d, h), np.uint8 if fp8 else np.uint16)
    w13_s = np.empty((e, -(-h // block), 1, 2 * i_d), np.float32) if fp8 else None
    w2_s = np.empty((e, -(-i_d // block), 1, h), np.float32) if fp8 else None
    items = [
        (eid, slot, m, src_tensors.pop(f"{key_prefix}.experts.{eid}.{m}.weight"), src_tensors.pop(f"{key_prefix}.experts.{eid}.{m}{scale_suffix}"))
        for eid in range(e)
        for slot, m in enumerate(matrices)
    ]

    def _fill(chunk: Sequence[Tuple[int, int, str, Any, Any]]) -> None:
        bf16_w = None if fp8 else importlib.import_module("rtp_llm.tpu.worker.runtime.bf16_wire")
        for eid, slot, mat, rq, rs in chunk:
            q, s, want = np.asarray(rq), decode_scale_f32(rs), ((i_d, h) if slot < 2 else (h, i_d))
            if tuple(q.shape) != want:
                raise error(f"expert {eid} {mat} shape {q.shape} != {want}")
            dst_w = w13[eid, :, slot * i_d : (slot + 1) * i_d] if slot < 2 else w2[eid]
            if fp8:
                dst_s = w13_s[eid, ..., slot * i_d : (slot + 1) * i_d] if slot < 2 else w2_s[eid]  # type: ignore[index]
                write_rhs_transpose(q, s, dst_w, dst_s, block=block)
            else:
                dst_w[...] = bf16_w.f32_to_bf16_u16(qfp8.dequant_blockwise_fp8(q, s, block=block)).T  # type: ignore[union-attr]

    _dispatch_stack_chunks(items, _fill, stack_pool)
    return w13, w2, w13_s, w2_s


def stack_expert_layer_nvfp4(
    src_tensors: Dict[str, Any], *, num_experts: int, hidden: int, inter: int, key_prefix: str = "",
    quantized: bool = True, matrices: Tuple[str, str, str] = _MATRICES,
    stack_pool: Optional[ThreadPoolExecutor] = None, error: stio.ErrorFactory = MoeBindError,
    refs: Optional[Sequence[stio.TensorRef]] = None,
    refs_by_name: Optional[Mapping[str, stio.TensorRef]] = None,
    layer: Optional[int] = None,
) -> Tuple[Any, Any, Optional[Any], Optional[Any]]:
    """CPU-stage stacking for one ModelOpt NVFP4 expert layer (KN uint8 + bf16-u16 scales or BF16 dequant)."""
    from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import (
        dequant_nvfp4_g16_np, fold_nvfp4_g16_scales_np, pack_nvfp4_kn_u8_np, validate_nvfp4_scales,
    )

    e, h, i_d = int(num_experts), int(hidden), int(inter)
    if h % NVFP4_GROUP_SIZE != 0 or i_d % NVFP4_GROUP_SIZE != 0:
        raise error(f"NVFP4 dims must be multiples of {NVFP4_GROUP_SIZE}: H={h} I={i_d}")
    mslot = {m: idx for idx, m in enumerate(matrices)}
    layer_tag = f"layer {layer}" if layer is not None else (key_prefix or "nvfp4")
    items: List[Tuple[int, int, str, Any, Any, Any, Any]] = []
    if refs is not None:
        seen = np.zeros((e, len(matrices)), dtype=bool)
        key_index: Mapping[str, Any] = refs_by_name if refs_by_name is not None else src_tensors
        for ref in refs:
            name = ref.name
            if name.endswith(_NVFP4_SCALE_SUFFIXES):
                if name.endswith(".weight_scale_inv"):
                    raise error(f"NVFP4 model received FP8 scale {name!r}")
                continue
            if not name.endswith(".weight"):
                continue
            base = name[: -len(".weight")]
            parts = base.rsplit(".experts.", 1)[1].split(".")
            expert, mat = int(parts[0]), parts[1]
            if mat not in mslot or not 0 <= expert < e or seen[expert, mslot[mat]]:
                raise error(f"invalid or duplicate expert matrix {name!r}")
            seen[expert, mslot[mat]] = True
            for suf in _NVFP4_REQUIRED_SUFFIXES:
                if f"{base}{suf}" not in key_index:
                    raise error(f"NVFP4 {layer_tag} missing {base + suf!r}")
            items.append((
                expert, mslot[mat], mat,
                src_tensors.pop(f"{base}.weight"),
                src_tensors.pop(f"{base}.weight_scale"),
                src_tensors.pop(f"{base}.weight_scale_2"),
                src_tensors.pop(f"{base}.input_scale"),
            ))
        if not seen.all():
            raise error(f"NVFP4 {layer_tag} incomplete experts")
    else:
        pfx = f"{key_prefix}.experts."
        key_index = refs_by_name if refs_by_name is not None else src_tensors
        for k in key_index:
            if k.startswith(pfx) and k.endswith(".weight_scale_inv"):
                raise error(f"NVFP4 model received FP8 scale {k!r}")
        for eid in range(e):
            for slot, m in enumerate(matrices):
                base = f"{key_prefix}.experts.{eid}.{m}"
                for suf in _NVFP4_REQUIRED_SUFFIXES:
                    if f"{base}{suf}" not in key_index or f"{base}{suf}" not in src_tensors:
                        raise error(f"NVFP4 {layer_tag} missing {base + suf!r}")
                items.append((
                    eid, slot, m,
                    src_tensors.pop(f"{base}.weight"),
                    src_tensors.pop(f"{base}.weight_scale"),
                    src_tensors.pop(f"{base}.weight_scale_2"),
                    src_tensors.pop(f"{base}.input_scale"),
                ))

    w13 = np.empty((e, h // 2 if quantized else h, 2 * i_d), np.uint8 if quantized else np.uint16)
    w2 = np.empty((e, i_d // 2 if quantized else i_d, h), np.uint8 if quantized else np.uint16)
    w13_s = np.empty((e, h // NVFP4_GROUP_SIZE, 1, 2 * i_d), np.uint16) if quantized else None
    w2_s = np.empty((e, i_d // NVFP4_GROUP_SIZE, 1, h), np.uint16) if quantized else None

    def _fill(chunk: Sequence[Tuple[int, int, str, Any, Any, Any, Any]]) -> None:
        bf16_w = None if quantized else importlib.import_module("rtp_llm.tpu.worker.runtime.bf16_wire")
        for eid, slot, _mat, rq, rws, rws2, rin in chunk:
            want_nk = (i_d, h) if slot < 2 else (h, i_d)
            validate_nvfp4_scales(rq, rws, rws2, input_scale=rin, expected_nk=want_nk)
            dst_w = w13[eid, :, slot * i_d : (slot + 1) * i_d] if slot < 2 else w2[eid]
            if quantized:
                dst_w[...] = pack_nvfp4_kn_u8_np(rq)
                sc_kn = fold_nvfp4_g16_scales_np(rws, rws2, to_bf16_u16=True)
                if slot < 2:
                    w13_s[eid, :, :, slot * i_d : (slot + 1) * i_d] = sc_kn  # type: ignore[index]
                else:
                    w2_s[eid] = sc_kn  # type: ignore[index]
            else:
                dst_w[...] = bf16_w.f32_to_bf16_u16(dequant_nvfp4_g16_np(rq, rws, rws2)).T  # type: ignore[union-attr]

    _dispatch_stack_chunks(items, _fill, stack_pool)
    return w13, w2, w13_s, w2_s


def ep_leaf_plan(num_experts: int, ep_size: int) -> Tuple[Tuple[int, int], ...]:
    e, n = int(num_experts), int(ep_size)
    if e < 1 or n < 1 or e % n != 0:
        raise ValueError(f"num_experts={e} not divisible by ep_size={n}")
    return tuple((r * (e // n), (r + 1) * (e // n)) for r in range(n))


def stack_expert_leaf_host(host_leaf: Any, n: int, e_l: int) -> Any:
    if int(host_leaf.shape[0]) != int(n) * int(e_l):
        raise ValueError(f"expert axis {host_leaf.shape[0]} != {int(n) * int(e_l)}")
    return np.stack([host_leaf[r * int(e_l) : (r + 1) * int(e_l)] for r in range(int(n))], axis=0)


def stack_expert_leaf_by_plan(xp: Any, leaf: Any, plan: Sequence[Tuple[int, int]]) -> Any:
    return xp.stack([leaf[lo:hi] for lo, hi in plan], axis=0)


def moe_leaf_positions(flat: Sequence[Any], bound: Any) -> Tuple[int, ...]:
    tgts = {id(bound.w13_q), id(bound.w2_q)}
    if bound.w13_scale is not None:
        tgts.add(id(bound.w13_scale))
    if bound.w2_scale is not None:
        tgts.add(id(bound.w2_scale))
    pos = tuple(j for j, leaf in enumerate(flat) if id(leaf) in tgts)
    if len(pos) != len(tgts):
        raise RuntimeError(f"MoE leaf identity mismatch: {len(pos)} != {len(tgts)}")
    return pos


def resolve_ep_geometry(
    layers: Sequence[Any], n: int, is_np: bool, ep_req: bool, *, prestacked_ep_sz: int = 0
) -> Tuple[bool, str, int, int]:
    if not ep_req:
        return False, "off", 0, 0
    b0 = layers[0].bound
    e = int(b0.num_experts or 0) if b0 is not None else 0
    le = int(np.shape(b0.w13_q)[0]) if np.shape(b0.w13_q) else 0
    if e < 1 or (e != le and not (le == 0 and int(prestacked_ep_sz) == int(n))):
        return False, f"bound geometry drift ({e} vs {le})", 0, 0
    if e % int(n) != 0:
        return False, f"E={e} not divisible by n={int(n)}", 0, 0
    return (False, "numpy parity mode", e, e // int(n)) if is_np else (True, "active", e, e // int(n))


def place_replicated_weights(
    jax: Any, xp: Any, repl: Any, flat: Sequence[Sequence[Any]], memo: Dict[int, Tuple[Any, ...]], i: int
) -> Tuple[Any, ...]:
    got = memo[i] if i in memo else None
    if got is None:
        from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

        placed = []
        for w in flat[i]:
            arr = xp.asarray(w)
            placed.append(_spmd.put_host_array_to_global_sharding(jax, arr, arr.shape, repl))
        got = memo[i] = tuple(placed)
    return got


def make_ep_gmm(
    base_gmm: Any, jax: Any, lax: Any, jnp: Any, n: int, e_l: int,
    *, axis: str = _RS_AXIS, is_nvfp4: bool = False,
) -> Any:
    del jax

    def ep_gmm(
        h: Any, w13: Any, w2: Any, w13_s: Any, w2_s: Any, tw: Any, ti: Any,
        *, topk: int, activation: str, quant_mode: Optional[str] = None, **kw: Any,
    ) -> Any:
        nvfp4_on = (quant_mode == "nvfp4") if quant_mode is not None else bool(is_nvfp4)
        if nvfp4_on and w13_s is not None:
            from rtp_llm.tpu.worker.kernels.nvfp4_moe import nvfp4_ep_moe_forward

            return nvfp4_ep_moe_forward(
                h, tw, ti, w13, w13_s, w2, w2_s, ep_axis=axis, ep_size=int(n),
                activation=activation, sharded_tokens=True,
            ).astype(h.dtype)
        ag = lambda x: lax.all_gather(x, axis).reshape((-1,) + tuple(x.shape[1:]))
        hf, idf, wtf = ag(h), ag(ti), ag(tw)
        start, tgt, ekw = jnp.asarray(lax.axis_index(axis) * int(e_l), jnp.int32), base_gmm, {}
        try:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm as _dg

            if base_gmm is _dg:
                from rtp_llm.tpu.worker.kernels.gmm.gmm_moe_adapter import fused_moe_gmm_local

                tgt, ekw = fused_moe_gmm_local, {"skip_padded_tokens": True, "use_tokamax": True, "multi_core": True}
        except ImportError as exc:
            _LOG.warning("fused_moe_gmm_local unavailable: %s", exc)
        h_in = hf if w13.dtype == jnp.float32 else jnp.asarray(hf, jnp.bfloat16)
        partial = tgt(h_in, w13, w2, w13_s, w2_s, wtf, idf, topk=int(topk), activation=activation, experts_start=start, **ekw, **kw)
        return lax.psum_scatter(jnp.asarray(partial, h.dtype), axis, scatter_dimension=0, tiled=True)

    return ep_gmm


def _swap_pspec_axis(ax: Any) -> Any:
    if type(ax) is tuple:
        return tuple("dp" if a == "cp" else a for a in ax)
    return "dp" if ax == "cp" else ax


def swap_cp_to_dp_spec(spec: Any, p_cls: Any = None) -> Any:
    if p_cls is None:
        from jax.sharding import PartitionSpec as p_cls
    if spec is None:
        return None
    if p_cls in type(spec).__mro__:
        return p_cls(*[_swap_pspec_axis(ax) for ax in spec])
    if dict in type(spec).__mro__:
        return {k: swap_cp_to_dp_spec(v, p_cls) for k, v in spec.items()}
    if list in type(spec).__mro__:
        return [swap_cp_to_dp_spec(v, p_cls) for v in spec]
    if tuple in type(spec).__mro__:
        return tuple(swap_cp_to_dp_spec(v, p_cls) for v in spec)
    return spec


def pack_ep_device_shards(
    per_w: Sequence[Any], per_s: Sequence[Optional[Any]], mesh: Any, ep_axis: Any, ep_size: int, jax: Any, P: Any
) -> Tuple[Any, Optional[Any]]:
    from jax.sharding import NamedSharding

    sh = NamedSharding(mesh, P(ep_axis))
    mk = lambda seq: jax.make_array_from_single_device_arrays((ep_size,) + tuple(int(d) for d in seq[0].shape[1:]), sh, list(seq))
    return mk(per_w), (None if per_s[0] is None else mk(per_s))


def bind_mxfp4_expert_layer_block512(experts: Any) -> Mxfp4ExpertBlock512:
    def _stack(pu8: Any, su8: Any) -> Tuple[Any, Any]:
        parts = [qm.requant_mxfp4_g32_to_block512(pu8[e : e + 1], su8[e : e + 1]) for e in range(int(pu8.shape[0]))]
        ws, scs = zip(*parts)
        return np.concatenate(ws, axis=0), np.concatenate(scs, axis=0)

    w13, w13_s = _stack(experts.w13_packed_u8, experts.w13_scale_u8)
    w2, w2_s = _stack(experts.w2_packed_u8, experts.w2_scale_u8)
    return Mxfp4ExpertBlock512(
        w13=w13,
        w13_scale=w13_s,
        w2=w2,
        w2_scale=w2_s,
        activation="silu",
        n_experts=int(experts.num_experts),
    )


def merge_bound_experts_into_layers(
    layers: Sequence[Mapping[str, Any]],
    moe_bind: Optional[Mapping[int, Union[MoeGmmBind, Mxfp4ExpertBlock512, Mapping[str, Any]]]],
) -> Tuple[List[Dict[str, Any]], Dict[int, BoundFfnMeta]]:
    merged, meta_by_lid, bmap = [], {}, (moe_bind or {})
    for lw in layers:
        lid, lwc, ffn = int(lw["layer_id"]), dict(lw), dict(lw["ffn"])
        b = bmap[lid] if lid in bmap else None
        if b is not None:
            b_cls = type(b)
            if b_cls is MoeGmmBind or b_cls is Mxfp4ExpertBlock512:
                if b.w13 is not None:
                    ffn["w13"] = b.w13
                if b.w13_scale is not None:
                    ffn["w13_scale"] = b.w13_scale
                if b.w2 is not None:
                    ffn["w2"] = b.w2
                if b.w2_scale is not None:
                    ffn["w2_scale"] = b.w2_scale
                ffn["topk"] = int(b.topk) if b_cls is MoeGmmBind else int(ffn["topk"] if "topk" in ffn else 6)
                ffn["activation"] = str(b.activation)
                meta_by_lid[lid] = BoundFfnMeta(topk=ffn["topk"], activation=ffn["activation"])
            elif b:
                ffn.update({k: b[k] for k in ("w13", "w13_scale", "w2", "w2_scale") if k in b and b[k] is not None})
                ffn["topk"] = int(b["topk"] if "topk" in b else (ffn["topk"] if "topk" in ffn else 6))
                ffn["activation"] = str(b["activation"] if "activation" in b else (ffn["activation"] if "activation" in ffn else "silu"))
                meta_by_lid[lid] = BoundFfnMeta(topk=ffn["topk"], activation=ffn["activation"])
        elif ("topk" in ffn and ffn["topk"] is not None) or ("activation" in ffn and ffn["activation"] is not None):
            meta_by_lid[lid] = BoundFfnMeta(topk=int(ffn["topk"] if "topk" in ffn else 6), activation=str(ffn["activation"] if "activation" in ffn else "silu"))
        lwc["ffn"] = ffn
        merged.append(lwc)
    return merged, meta_by_lid


def quantize_mxfp8_to_row_fp8_device(
    w_u8: Any, s_u8: Any, deq_f32_fn: Callable[[Any, Any], Any], device: Any = None
) -> Tuple[Any, Any]:
    jax, _, jnp = sbind.require_worker_jax()
    fn = _ROW_FP8_CACHE[id(deq_f32_fn)] if id(deq_f32_fn) in _ROW_FP8_CACHE else None
    if fn is None:

        def _to_row(wu: Any, su: Any) -> Tuple[Any, Any]:
            wf = deq_f32_fn(wu, su)
            ws = jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), jnp.float32(1e-12)) / jnp.float32(448.0)
            return jnp.clip(wf / ws, -448.0, 448.0).astype(jnp.float8_e4m3fn), ws.reshape((-1,))

        fn = _ROW_FP8_CACHE[id(deq_f32_fn)] = jax.jit(_to_row)
    local_dev = device
    if local_dev is not None:
        from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

        local_dev = _spmd.ensure_local_device(jax, local_dev)
    put = (lambda x: jax.device_put(np.ascontiguousarray(x), local_dev)) if local_dev is not None else (lambda x: jnp.asarray(x))
    wq, ws = fn(put(w_u8), put(s_u8))
    sbind.block_ready_tree((wq, ws))
    return wq, ws
