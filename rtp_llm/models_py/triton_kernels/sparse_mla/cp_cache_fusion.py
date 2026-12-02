"""CP indexed cache IO. Callers own valid indices and unique destination slots.

The write kernels preserve the existing byte layouts and quantization steps;
collectives and stream/event ordering remain at the call site.
"""

import torch
import triton as tr
import triton.language as tl

from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import (
    _ceil_positive_normal_to_pow2,
    _round_glm54_unit_fp8,
)


@tr.jit
def _div(x, y):
    return tl.inline_asm_elementwise(
        "div.rn.ftz.f32 $0, $1, $2;",
        "=f,f,f",
        [x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@tr.jit
def _write(
    K,
    P,
    IDS,
    SLOTS,
    CACHE,
    ROWS,
    KS: tl.constexpr,
    PS: tl.constexpr,
    BS: tl.constexpr,
    CS: tl.constexpr,
    ES: tl.constexpr,
    POWER_OF_TWO_SCALES: tl.constexpr,
    UNIT_FP8_SCALES: tl.constexpr,
    HAS_RESTORE_IDS: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row).to(tl.int64)
    if slot >= 0:
        if HAS_RESTORE_IDS:
            src = tl.load(IDS + row).to(tl.int64)
            src = tl.where(src < 0, src + ROWS, src)
        else:
            src = row.to(tl.int64)
        c = tl.arange(0, 512).reshape(4, 128)
        x = tl.load(K + src * KS + c).to(tl.float32)
        if UNIT_FP8_SCALES:
            scale = tl.full((4,), 1.0, tl.float32)
            quant = x.to(tl.float8e4nv)
        else:
            amax = tl.max(tl.where(x == x, tl.abs(x), 0.0), 1)
            scale = tl.maximum(amax * (1.0 / 448.0), 1.1754943508222875e-38)
            if POWER_OF_TWO_SCALES:
                scale = _ceil_positive_normal_to_pow2(scale)
            scaled = _div(x, scale[:, None])
            quant = tl.where(
                scaled == scaled, tl.minimum(tl.maximum(scaled, -448.0), 448.0), scaled
            ).to(tl.float8e4nv)
        base = (slot // BS) * CS + (slot % BS) * ES
        tl.store(CACHE + base + c, quant.to(tl.uint8, bitcast=True))
        tl.store(
            (CACHE + base + 512).to(tl.pointer_type(tl.float32)) + tl.arange(0, 4),
            scale,
        )
        r = tl.arange(0, 64)
        rope = tl.load(P + src * PS + r)
        if UNIT_FP8_SCALES:
            rope = _round_glm54_unit_fp8(rope)
        tl.store((CACHE + base + 528).to(tl.pointer_type(tl.bfloat16)) + r, rope)


def _ids(x, device):
    return (
        x is not None
        and x.device == device
        and x.dtype in (torch.int32, torch.int64)
        and x.is_contiguous()
    )


def try_indexed_cache_write(
    k, rope, ids, slots, cache, *, power_of_two_scales=False, unit_fp8_scales=False
):
    """Return False without writing if dtype/layout unsupported.

    Negative restore indices follow advanced indexing. Negative slots skip
    writes. All other indices must be in bounds, as in the CUDA caller.
    With power-of-two scales, quantize against the rounded scale stored in the row.
    Unit FP8 can omit restore indices when its inputs are in write order.
    """
    if power_of_two_scales and unit_fp8_scales:
        raise ValueError("Unit FP8 and power-of-two scaling are mutually exclusive")
    if ids is None:
        if not unit_fp8_scales or k.ndim != 2:
            return False
        rows = k.size(0)
    elif _ids(ids, k.device) and ids.ndim == 1:
        rows = ids.numel()
    else:
        return False
    if not (
        k.is_cuda
        and k.dtype == torch.bfloat16
        and k.ndim == 2
        and k.shape[1] == 512
        and k.stride(1) == 1
        and not k.requires_grad
        and _ids(slots, k.device)
        and slots.numel() == rows
        and cache.device == k.device
        and cache.dtype == torch.uint8
        and (unit_fp8_scales or cache.is_contiguous())
    ):
        return False
    if not (
        cache.ndim == 3
        and cache.shape[2] == 656
        and cache.stride(2) == 1
        and cache.stride(1) % 4 == 0
        and cache.stride(0) % 4 == 0
        and cache.data_ptr() % 4 == 0
        and rope.dtype == k.dtype
        and rope.device == k.device
        and rope.shape == (k.shape[0], 64)
        and rope.stride(1) == 1
        and not rope.requires_grad
    ):
        return False
    ps = rope.stride(0)
    if rows:
        _write[(rows,)](
            k,
            rope,
            ids,
            slots,
            cache,
            k.shape[0],
            k.stride(0),
            ps,
            cache.shape[1],
            cache.stride(0),
            cache.stride(1),
            power_of_two_scales,
            unit_fp8_scales,
            ids is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return True
