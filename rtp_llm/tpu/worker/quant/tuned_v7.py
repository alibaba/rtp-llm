# SPDX-License-Identifier: Apache-2.0
"""TPU v7 FP8 QMM tuned-block lookup table and megablox/tokamax gmm_v2 MoE ABI contracts."""

from __future__ import annotations

import math
from typing import Any, Dict, FrozenSet, Optional, Tuple

__all__ = [
    "ACTIVATIONS",
    "DSV41_GMM_GEOMETRY",
    "GLM53_GMM_GEOMETRY",
    "NUM_LANES_V7X",
    "TunedEntry",
    "V7_TUNED",
    "build_dsv41_call",
    "build_glm53_call",
    "fused_act_geometry_ok",
    "is_supported_activation",
    "lookup",
    "validate_expert_weights",
    "validate_routing_inputs",
]

TunedEntry = Tuple[int, ...]
_F8 = "float8_e4m3fn"
_F4 = "float4_e2m1fn"
NUM_LANES_V7X = 128
_ACTIVATION_PREFIXES = ("situ:", "silu_and_mul_with_clamp:")
ACTIVATIONS: FrozenSet[str] = frozenset({"silu", "gelu", "gelu_tanh", "swigluoai", "silu_and_mul_with_clamp"})
DSV41_GMM_GEOMETRY: Dict[str, Any] = {
    "n_experts": 384,
    "inter": 2304,
    "hidden": 5120,
    "topk": 6,
    "n_shared": 1,
    "routed_scaling": 1.5,
    "activation": "silu_and_mul_with_clamp",
    "quant_dtype": _F4,
    "scale_block": 32,
    "carrier": "uint32",
}
GLM53_GMM_GEOMETRY: Dict[str, Any] = {
    "n_experts": 256,
    "inter": 2048,
    "hidden": 6144,
    "topk": 8,
    "n_shared": 1,
    "routed_scaling": 2.5,
    "activation": "silu",
    "quant_dtype": _F4,
    "scale_block": 512,
    "carrier": "uint8",
}
_V7_SHAPES: Tuple[Tuple[int, int, int], ...] = (
    (3072, 4096, 0), (4096, 2048, 0), (4096, 7168, 0), (5120, 4096, 1), (5120, 4096, 0), (5120, 5120, 1),
    (5120, 5120, 0), (5120, 8192, 0), (5120, 12800, 1), (5120, 12800, 0), (5120, 25600, 0), (8192, 4096, 0),
    (8192, 14336, 0), (14336, 4096, 0), (25600, 5120, 1), (25600, 5120, 0), (28672, 8192, 0),
)
_V7_TILES: Dict[int, Tuple[Optional[TunedEntry], ...]] = {
    16: ((16, 1536, 4096), (16, 4096, 1024), (16, 4096, 1792), (16, 1024, 4096, 2), (16, 2560, 4096, 2), (16, 5120, 1024, 1), (16, 1024, 5120, 1), (16, 1280, 8192), (16, 1024, 12800, 2), (16, 5120, 512, 4), (16, 640, 25600), (16, 2048, 4096), (16, 8192, 1024), (16, 3584, 4096), (16, 12800, 1024, 2), (16, 1024, 5120, 2), (16, 2048, 8192)),
    32: ((32, 3072, 2048), (32, 1024, 2048), (32, 2048, 7168), (32, 5120, 2048, 4), (32, 5120, 2048, 1), (32, 2560, 2560, 1), (32, 2560, 2560, 2), (32, 2560, 4096), (32, 5120, 2560, 2), (32, 2560, 2560, 2), (32, 640, 25600), (32, 4096, 4096), (32, 2048, 7168), (32, 1792, 4096), (32, 2560, 5120, 1), (32, 25600, 512, 2), (32, 2048, 8192)),
    64: ((64, 1536, 4096), (64, 2048, 2048), (64, 1024, 7168), (64, 5120, 1024, 2), (64, 5120, 2048, 4), (64, 1280, 5120, 1), (64, 5120, 1024), (64, 1280, 8192), (64, 2560, 2560, 1), (64, 5120, 2560, 1), (64, 640, 25600), (64, 2048, 4096), (64, 1024, 14336), (64, 14336, 1024), (64, 2560, 5120, 2), (64, 5120, 1024, 4), (64, 1792, 8192)),
    128: ((128, 1536, 4096), (128, 1024, 2048), (128, 1024, 7168), (128, 2560, 2048, 1), (128, 5120, 1024, 1), (128, 5120, 1024, 4), (128, 5120, 2560, 1), (128, 5120, 2048), (128, 5120, 2560, 2), (128, 1024, 2560, 4), (128, 512, 25600), (128, 4096, 4096), (128, 1024, 14336), (128, 3584, 4096), (128, 5120, 2560, 2), (128, 1024, 2560, 1), (128, 1792, 8192)),
    256: ((256, 3072, 2048), (256, 2048, 2048), (256, 1024, 7168), (256, 2560, 1024, 2), (128, 5120, 4096, 4), (256, 5120, 2560, 2), (256, 2560, 2560, 1), (256, 1280, 8192), (256, 5120, 2560, 4), (256, 5120, 512, 2), (256, 5120, 2560), (256, 2048, 4096), (256, 8192, 1792), (256, 2048, 4096), (256, 25600, 512, 1), (256, 2560, 2560, 1), (256, 7168, 2048)),
    512: ((512, 3072, 1024), (512, 2048, 2048), (512, 1024, 7168), (512, 5120, 512, 4), (512, 5120, 1024, 4), (512, 5120, 512, 2), (512, 5120, 1024, 4), (512, 1024, 8192), (512, 5120, 512, 1), (512, 5120, 512, 2), (512, 2560, 2560), (512, 1024, 4096), (512, 4096, 2048), (512, 2048, 4096), (512, 12800, 512, 2), (512, 2560, 1024, 1), (512, 512, 8192)),
    1024: ((1024, 3072, 1024), (1024, 1024, 2048), (1024, 4096, 1024), (512, 5120, 1024, 4), (256, 5120, 4096, 2), (512, 5120, 1024, 4), (1024, 5120, 512, 4), (512, 5120, 2048), (512, 5120, 2560, 4), (1024, 5120, 512, 1), (1024, 2560, 2560), (1024, 1024, 4096), (1024, 2048, 2048), (1024, 1792, 4096), (512, 5120, 2560, 1), (512, 6400, 1024, 1), (512, 1024, 8192)),
    2048: ((1024, 1536, 4096), (1024, 2048, 2048), (1024, 4096, 1024), (512, 5120, 4096, 2), (256, 5120, 4096, 2), (512, 5120, 2560, 2), (1024, 5120, 512, 4), (1024, 2560, 2048), (512, 5120, 2560, 2), (512, 2560, 2560, 2), (1024, 2560, 2560), (1024, 2048, 4096), (1024, 4096, 1024), (1024, 2048, 4096), (512, 5120, 2560, 2), (1024, 5120, 512, 4), (1024, 4096, 1024)),
    4096: ((512, 3072, 4096), (512, 4096, 2048), (1024, 4096, 1024), (256, 5120, 4096, 4), (256, 5120, 4096, 1), (512, 5120, 2560, 4), (256, 5120, 5120, 4), (1024, 2560, 2048), (1024, 2560, 2560, 1), (256, 5120, 2560, 1), (1024, 2560, 2560), (1024, 1024, 4096), (1024, 4096, 1024), (512, 3584, 4096), (512, 6400, 512, 1), (512, 6400, 512, 1), (512, 1024, 8192)),
    8192: ((1024, 1536, 4096), (512, 4096, 2048), (1024, 4096, 1024), (256, 5120, 4096, 4), (256, 5120, 4096, 2), (512, 5120, 2560, 1), (256, 5120, 5120, 2), (512, 5120, 2048), (512, 5120, 2560, 4), (1024, 5120, 512, 2), None, (1024, 2048, 4096), (1024, 4096, 1024), (1024, 1024, 4096), (512, 5120, 1024, 4), (512, 2560, 2560, 2), (1024, 2048, 2048)),
}
V7_TUNED: Dict[Tuple[int, int, int, str, str], TunedEntry] = {
    (b, o, i, _F8, _F4 if is_f4 else _F8): tiles
    for b, row in _V7_TILES.items()
    for (o, i, is_f4), tiles in zip(_V7_SHAPES, row)
    if tiles is not None
}

_QWEN38_TILES: Dict[Tuple[int, int], Tuple[int, int]] = {
    (10752, 2560): (1536, 2560),
    (10240, 2560): (1280, 2560),
    (12288, 2560): (2048, 2560),
    (6144, 2560): (2048, 2560),
    (4096, 2560): (1024, 2560),
    (2560, 6144): (1280, 3072),
    (2560, 4096): (1280, 2048),
    (2560, 2560): (1280, 2560),
    (2560, 1280): (2560, 1280),
    (2560, 768): (2560, 768),
    (2560, 640): (2560, 640),
    (2560, 512): (2560, 512),
    (1536, 2560): (1536, 2560),
    (1280, 2560): (1280, 2560),
    (768, 2560): (768, 2560),
    (640, 2560): (640, 2560),
    (512, 2560): (512, 2560),
}
for _nb in (64, 128, 256, 512, 1024, 2048, 4096):
    _bbs = min(512, _nb) if _nb != 1024 else 512
    for (_no, _ni), (_obs, _ibs) in _QWEN38_TILES.items():
        _obs_b = min(_obs, 1280) if (_nb >= 512 and _obs > 1536 and _ni >= 2560) else _obs
        V7_TUNED.setdefault((_nb, _no, _ni, _F8, _F8), (_bbs, _obs_b, _ibs))
        if _nb <= 128:
            V7_TUNED.setdefault((_nb, _no, _ni, "bfloat16", _F8), (_bbs, _obs_b, _ibs))

_GLM53_TILES: Dict[Tuple[int, int], Tuple[int, int]] = {
    (1536, 5120): (512, 5120), (576, 5120): (640, 5120), (2048, 1536): (2048, 1536),
    (4096, 1536): (2048, 1536), (2048, 512): (2048, 512), (4096, 512): (2048, 512),
    (5120, 1024): (1024, 1024), (5120, 2048): (1024, 2048), (5120, 4096): (1024, 4096),
    (3072, 5120): (1024, 5120), (6144, 5120): (1024, 5120), (12288, 5120): (1024, 5120),
    (5120, 1536): (1024, 1536), (5120, 3072): (1024, 3072), (5120, 6144): (1024, 3072),
    (512, 5120): (512, 5120), (1024, 5120): (1024, 5120), (2048, 5120): (1024, 5120),
    (5120, 256): (1024, 256), (5120, 512): (1024, 512),
}
for _nb in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
    _bbs = min(512, _nb) if _nb >= 128 else _nb
    for (_no, _ni), (_obs, _ibs) in _GLM53_TILES.items():
        _ibs_b = min(_ibs, 2048) if (_nb >= 256 and _ni >= 4096 and _obs >= 1024) else _ibs
        _bbs_b = min(_bbs, 256) if (_nb >= 512 and _obs >= 2048 and _ibs_b >= 2048) else _bbs
        V7_TUNED.setdefault((_nb, _no, _ni, _F8, _F8), (_bbs_b, _obs, _ibs_b))
        if _nb <= 128:
            V7_TUNED.setdefault((_nb, _no, _ni, "bfloat16", _F8), (_bbs_b, _obs, _ibs_b))


def lookup(n_batch: int, n_out: int, n_in: int, x_q_dtype: str, w_q_dtype: str) -> Optional[TunedEntry]:
    key = (n_batch, n_out, n_in, x_q_dtype, w_q_dtype)
    return V7_TUNED[key] if key in V7_TUNED else None


def is_supported_activation(fuse_act: Optional[str]) -> bool:
    if fuse_act is None or fuse_act in ACTIVATIONS:
        return True
    if type(fuse_act) is not str:
        return False
    if fuse_act.startswith("situ:"):
        return True
    if fuse_act.startswith("silu_and_mul_with_clamp:"):
        from rtp_llm.tpu.worker.quant.mxfp import parse_clamp_limit

        try:
            lim = parse_clamp_limit(fuse_act)
        except ValueError:
            return False
        return math.isfinite(lim) and lim > 0.0
    return False


def fused_act_geometry_ok(inter: int, num_lanes: int = NUM_LANES_V7X) -> bool:
    return (2 * inter) % (2 * num_lanes) == 0


def _carrier_info(w: Any, quant_bits: int) -> Tuple[int, int]:
    try:
        bits = int(w.dtype.itemsize) * 8
    except TypeError:
        bits = int(w.dtype().itemsize) * 8
    if bits < quant_bits or bits % quant_bits != 0:
        raise ValueError(f"carrier dtype {w.dtype} ({bits}b) cannot hold {quant_bits}b elements")
    pf = bits // quant_bits
    return pf, w.shape[-2] * pf


def validate_expert_weights(
    w13: Any,
    w13_scale: Any,
    w2: Any,
    w2_scale: Any,
    *,
    n_experts: int,
    inter: int,
    hidden: int,
    fuse_act: Optional[str] = "silu",
    quant_dtype_bits: int = 4,
    num_lanes: int = NUM_LANES_V7X,
) -> Dict[str, int]:
    if not is_supported_activation(fuse_act):
        raise ValueError(
            f"fuse_act {fuse_act!r} not supported; accepted: {sorted(ACTIVATIONS)} (+ 'situ:...', 'silu_and_mul_with_clamp:<limit>')"
        )
    n13 = inter if fuse_act is None else 2 * inter
    if fuse_act is not None and not fused_act_geometry_ok(inter, num_lanes):
        raise ValueError(f"2*inter={2 * inter} must be divisible by 2*num_lanes={2 * num_lanes}")
    out: Dict[str, int] = {}
    for name, w, s, k_log, n_log in (("w13", w13, w13_scale, hidden, n13), ("w2", w2, w2_scale, inter, hidden)):
        if w.ndim != 3 or w.shape[0] != n_experts or w.shape[-1] != n_log:
            raise ValueError(f"{name} shape {w.shape} != [G={n_experts}, K//pf, N={n_log}] (K={k_log})")
        pf, k_eff = _carrier_info(w, quant_dtype_bits)
        if k_eff != k_log:
            raise ValueError(f"{name} carrier {w.dtype} (pf {pf}) gives K={k_eff} != {k_log}")
        if s.ndim != 4 or s.shape[0] != n_experts or s.shape[2] != 1 or s.shape[3] != n_log:
            raise ValueError(f"{name}_scale shape {s.shape} != [G, K//block, 1, N={n_log}]")
        if str(s.dtype) not in ("float32", "<class 'numpy.float32'>"):
            raise ValueError(f"{name}_scale dtype {s.dtype} != float32 (decode e8m0 bytes at bind time)")
        blocks = s.shape[1]
        if blocks == 0 or k_log % blocks != 0:
            raise ValueError(f"{name}_scale blocks {blocks} must divide K={k_log}")
        out[f"{name}_packing_factor"] = pf
        out[f"{name}_scale_block"] = k_log // blocks
    return out


def validate_routing_inputs(
    topk_ids: Any,
    topk_weights: Any,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    experts_start: Optional[int] = None,
) -> None:
    if topk_ids.shape != (num_tokens, topk) or topk_weights.shape != (num_tokens, topk):
        raise ValueError(f"topk_ids/weights shape {topk_ids.shape}/{topk_weights.shape} != ({num_tokens}, {topk})")
    lo, hi = (0, num_experts) if experts_start is None else (experts_start, experts_start + num_experts)
    bad = (topk_ids < lo) | (topk_ids >= hi)
    if bad.any():
        raise ValueError(f"{int(bad.sum())}/{int(topk_ids.size)} topk_ids outside local expert range [{lo}, {hi})")


def _build_moe_call(
    w13: Any,
    w13_scale: Any,
    w2: Any,
    w2_scale: Any,
    topk_ids: Any,
    topk_weights: Any,
    num_tokens: Optional[int],
    n_experts: int,
    inter: int,
    hidden: int,
    fuse_act: str,
    experts_start: Optional[int],
) -> Dict[str, Any]:
    topk = int(topk_ids.shape[-1])
    toks = int(topk_ids.shape[0] if num_tokens is None else num_tokens)
    validate_routing_inputs(
        topk_ids, topk_weights, num_tokens=toks, topk=topk, num_experts=n_experts, experts_start=experts_start
    )
    info = validate_expert_weights(
        w13, w13_scale, w2, w2_scale, n_experts=n_experts, inter=inter, hidden=hidden, fuse_act=fuse_act
    )
    return {
        "w13": w13,
        "w13_scale": w13_scale,
        "w2": w2,
        "w2_scale": w2_scale,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "topk": topk,
        "num_experts": n_experts,
        "activation": fuse_act,
        "experts_start": experts_start,
        "contract_check": info,
    }


def build_dsv41_call(
    convert_result: Any,
    *,
    topk_ids: Any,
    topk_weights: Any,
    num_tokens: Optional[int] = None,
    fuse_act: str = DSV41_GMM_GEOMETRY["activation"],
    experts_start: Optional[int] = None,
) -> Dict[str, Any]:
    w13 = convert_result.w13_packed
    w13s = convert_result.w13_scale_f32
    w2 = convert_result.w2_packed
    w2s = convert_result.w2_scale_f32
    if not bool(convert_result.fuse_gate_up):
        raise ValueError("dsv41 adapter call requires fuse_gate_up=True (fused silu-clamp-mul)")
    return _build_moe_call(
        w13,
        w13s,
        w2,
        w2s,
        topk_ids,
        topk_weights,
        num_tokens,
        int(w13.shape[0]),
        DSV41_GMM_GEOMETRY["inter"],
        DSV41_GMM_GEOMETRY["hidden"],
        fuse_act,
        experts_start,
    )


def build_glm53_call(
    w13_packed_u8: Any,
    w13_scale_f32: Any,
    w2_packed_u8: Any,
    w2_scale_f32: Any,
    *,
    topk_ids: Any,
    topk_weights: Any,
    num_tokens: Optional[int] = None,
    n_experts: Optional[int] = None,
    inter: int = GLM53_GMM_GEOMETRY["inter"],
    hidden: int = GLM53_GMM_GEOMETRY["hidden"],
    fuse_act: str = GLM53_GMM_GEOMETRY["activation"],
    experts_start: Optional[int] = None,
) -> Dict[str, Any]:
    eff_e = int(w13_packed_u8.shape[0]) if n_experts is None else int(n_experts)
    return _build_moe_call(
        w13_packed_u8,
        w13_scale_f32,
        w2_packed_u8,
        w2_scale_f32,
        topk_ids,
        topk_weights,
        num_tokens,
        eff_e,
        inter,
        hidden,
        fuse_act,
        experts_start,
    )
