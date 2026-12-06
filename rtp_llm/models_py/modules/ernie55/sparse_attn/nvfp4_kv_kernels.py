"""NVFP4 KV cache codecs, Triton paged-pool kernels, and D-layer FP8 Q/DQ helpers."""

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import _cast_to_e2m1
from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import ceil_to_ue8m0
from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
    _e2m1_to_float,
    _pack_e2m1_payload,
    _round_e2m1,
)
from rtp_llm.models_py.modules.inkling2.moe import _FP4_E2M1_LUT

NVFP4_H_ENTRY_BYTES = 288
NVFP4_D_ENTRY_BYTES = 416
_NOPE, _ROPE, _GRP = 512, 64, 16
_SF_FLOOR = 6.0 * (2.0**-9)


def _is_nvfp4_pool(pool: Optional[torch.Tensor], width: int) -> bool:
    return (
        pool is not None
        and pool.dtype == torch.uint8
        and pool.ndim >= 2
        and int(pool.shape[-1]) == width
    )


def h_kv_pool_is_nvfp4(pool: Optional[torch.Tensor]) -> bool:
    return _is_nvfp4_pool(pool, NVFP4_H_ENTRY_BYTES)


def d_kv_pool_is_nvfp4(pool: Optional[torch.Tensor]) -> bool:
    return _is_nvfp4_pool(pool, NVFP4_D_ENTRY_BYTES)


@triton.jit
def _nvfp4_pack_store(
    row_val, dst_u8_ptr, DIM: tl.constexpr, CHUNK_IDX: tl.constexpr = 0
):
    x = row_val.to(tl.float32).reshape((DIM // 16, 16))
    raw_sf = tl.div_rn(tl.maximum(tl.max(tl.abs(x), axis=1), 6.0 * (2.0**-9)), 6.0)
    sf = raw_sf.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    norm = tl.minimum(tl.maximum(tl.div_rn(x, sf.to(tl.float32)[:, None]), -6.0), 6.0)
    tl.store(
        dst_u8_ptr + CHUNK_IDX * (DIM // 2) + tl.arange(0, DIM // 2),
        _pack_e2m1_payload(norm, DIM),
    )
    tl.store(
        dst_u8_ptr + 256 + CHUNK_IDX * (DIM // 16) + tl.arange(0, DIM // 16),
        sf.to(tl.uint8, bitcast=True),
    )


@triton.jit
def _nvfp4_load_unpack_512(src_u8_ptr):
    ch = tl.arange(0, 512)
    code = (tl.load(src_u8_ptr + ch // 2).to(tl.int32) >> ((ch % 2) * 4)) & 15
    sf = (
        tl.load(src_u8_ptr + 256 + ch // 16)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    return (_e2m1_to_float(code) * sf).to(tl.bfloat16)


@triton.jit
def _nvfp4_load_unpack_dequant_only_512(row_val):
    x = row_val.to(tl.float32).reshape((32, 16))
    raw_sf = tl.div_rn(tl.maximum(tl.max(tl.abs(x), axis=1), 6.0 * (2.0**-9)), 6.0)
    sf = raw_sf.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.float32)
    codes = _round_e2m1(
        tl.minimum(tl.maximum(tl.div_rn(x, sf[:, None]), -6.0), 6.0)
    ).reshape((512,))
    return (
        _e2m1_to_float(codes) * tl.broadcast_to(sf[:, None], (32, 16)).reshape((512,))
    ).to(tl.bfloat16)


@triton.jit
def _bf16_64_store_u8(rope_bf16, dst_u8_ptr):
    r_u16 = rope_bf16.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    bytes_2 = tl.join((r_u16 & 0xFF).to(tl.uint8), ((r_u16 >> 8) & 0xFF).to(tl.uint8))
    tl.store(dst_u8_ptr + tl.arange(0, 128), bytes_2.reshape((128,)))


@triton.jit
def _bf16_64_load_u8(src_u8_ptr):
    even, odd = tl.split(
        tl.load(src_u8_ptr + tl.arange(0, 128)).to(tl.uint16).reshape((64, 2))
    )
    return (even | (odd << 8)).to(tl.bfloat16, bitcast=True)


@triton.jit
def _h_kv_store_row(row_val, pool_ptr, blk, stride, ent, KV_IS_NVFP4: tl.constexpr):
    if KV_IS_NVFP4:
        _nvfp4_pack_store(row_val, pool_ptr + blk * stride + ent * 288, 512, 0)
    else:
        tl.store(pool_ptr + blk * stride + ent * 512 + tl.arange(0, 512), row_val)


@triton.jit
def _h_kv_store_64(
    row64,
    pool_ptr,
    blk,
    stride,
    ent,
    CHUNK_IDX: tl.constexpr,
    KV_IS_NVFP4: tl.constexpr,
):
    if KV_IS_NVFP4:
        _nvfp4_pack_store(row64, pool_ptr + blk * stride + ent * 288, 64, CHUNK_IDX)
    else:
        tl.store(
            pool_ptr + blk * stride + ent * 512 + CHUNK_IDX * 64 + tl.arange(0, 64),
            row64,
        )


@triton.jit
def _h_kv_load_row(pool_ptr, blk, stride, ent, KV_IS_NVFP4: tl.constexpr):
    if KV_IS_NVFP4:
        out = _nvfp4_load_unpack_512(pool_ptr + blk * stride + ent * 288)
    else:
        out = tl.load(pool_ptr + blk * stride + ent * 512 + tl.arange(0, 512))
    return out


@triton.jit
def _d_kv_store_416(c_kv_bf16, k_pe_rot, dst_u8_ptr):
    _nvfp4_pack_store(c_kv_bf16, dst_u8_ptr, 512, 0)
    _bf16_64_store_u8(k_pe_rot, dst_u8_ptr + 288)


@triton.jit
def _pack_512_kernel(src_ptr, dst_ptr, n):
    pid = tl.program_id(0).to(tl.int64)
    if pid < n:
        _nvfp4_pack_store(
            tl.load(src_ptr + pid * 512 + tl.arange(0, 512)),
            dst_ptr + pid * 288,
            512,
            0,
        )


@triton.jit
def _unpack_512_kernel(src_ptr, dst_ptr, n):
    pid = tl.program_id(0).to(tl.int64)
    if pid < n:
        tl.store(
            dst_ptr + pid * 512 + tl.arange(0, 512),
            _nvfp4_load_unpack_512(src_ptr + pid * 288),
        )


def pack_nvfp4_512(kv_512: torch.Tensor) -> torch.Tensor:
    assert int(kv_512.shape[-1]) == _NOPE
    flat = kv_512.reshape(-1, _NOPE).contiguous()
    n = int(flat.shape[0])
    out = torch.empty((n, NVFP4_H_ENTRY_BYTES), dtype=torch.uint8, device=flat.device)
    if n > 0:
        if flat.is_cuda:
            _pack_512_kernel[(n,)](flat.to(torch.bfloat16), out, n, num_warps=4)
        else:
            xf = flat.to(torch.float32).view(n, _NOPE // _GRP, _GRP)
            sf = (xf.abs().amax(dim=-1).clamp_min(_SF_FLOOR) / 6.0).to(
                torch.float8_e4m3fn
            )
            codes = _cast_to_e2m1(
                (xf / sf.to(torch.float32).unsqueeze(-1))
                .clamp(-6.0, 6.0)
                .reshape(n, _NOPE)
            )
            out[:, : _NOPE // 2] = codes[:, 0::2] | (codes[:, 1::2] << 4)
            out[:, _NOPE // 2 :] = sf.view(torch.uint8)
    return out.reshape(*kv_512.shape[:-1], NVFP4_H_ENTRY_BYTES)


def unpack_nvfp4_512(raw_288: torch.Tensor) -> torch.Tensor:
    assert int(raw_288.shape[-1]) == NVFP4_H_ENTRY_BYTES
    flat = raw_288.view(torch.uint8).reshape(-1, NVFP4_H_ENTRY_BYTES).contiguous()
    n = int(flat.shape[0])
    out = torch.empty((n, _NOPE), dtype=torch.bfloat16, device=flat.device)
    if n > 0:
        if flat.is_cuda:
            _unpack_512_kernel[(n,)](flat, out, n, num_warps=4)
        else:
            p, sf = flat[:, : _NOPE // 2], flat[:, _NOPE // 2 :].view(
                torch.float8_e4m3fn
            ).to(torch.float32)
            lut = torch.tensor(_FP4_E2M1_LUT, device=flat.device, dtype=torch.float32)
            deq = torch.stack(
                (lut[(p & 0x0F).long()], lut[((p >> 4) & 0x0F).long()]), dim=-1
            )
            out.copy_(
                (deq.view(n, _NOPE // _GRP, _GRP) * sf.unsqueeze(-1))
                .reshape(n, _NOPE)
                .to(torch.bfloat16)
            )
    return out.reshape(*raw_288.shape[:-1], _NOPE)


def pack_nvfp4_d_kv(latent_576: torch.Tensor) -> torch.Tensor:
    assert int(latent_576.shape[-1]) == _NOPE + _ROPE
    flat = latent_576.reshape(-1, _NOPE + _ROPE)
    n = int(flat.shape[0])
    out = torch.empty((n, NVFP4_D_ENTRY_BYTES), dtype=torch.uint8, device=flat.device)
    if n > 0:
        out[:, :NVFP4_H_ENTRY_BYTES].copy_(pack_nvfp4_512(flat[:, :_NOPE]))
        out[:, NVFP4_H_ENTRY_BYTES:].copy_(
            flat[:, _NOPE:]
            .to(torch.bfloat16)
            .contiguous()
            .view(torch.uint8)
            .reshape(n, 2 * _ROPE)
        )
    return out.reshape(*latent_576.shape[:-1], NVFP4_D_ENTRY_BYTES)


def unpack_nvfp4_d_kv(raw_416: torch.Tensor) -> torch.Tensor:
    assert int(raw_416.shape[-1]) == NVFP4_D_ENTRY_BYTES
    flat = raw_416.view(torch.uint8).reshape(-1, NVFP4_D_ENTRY_BYTES).contiguous()
    n = int(flat.shape[0])
    if n == 0:
        return torch.empty(
            (*raw_416.shape[:-1], _NOPE + _ROPE),
            dtype=torch.bfloat16,
            device=flat.device,
        )
    rope = (
        flat[:, NVFP4_H_ENTRY_BYTES:]
        .contiguous()
        .view(torch.bfloat16)
        .reshape(n, _ROPE)
    )
    return torch.cat(
        [unpack_nvfp4_512(flat[:, :NVFP4_H_ENTRY_BYTES]), rope], dim=-1
    ).reshape(*raw_416.shape[:-1], _NOPE + _ROPE)


def pack_d_kv_for_pool(
    pool_view: Optional[torch.Tensor], kv_rows: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    from rtp_llm.models_py.modules.ernie55.sparse_attn.d_fp8_sparse_decode import (
        d_kv_pool_is_fp8,
        pack_d_kv_fp8,
    )

    if d_kv_pool_is_nvfp4(pool_view):
        return pack_nvfp4_d_kv(kv_rows), True
    return (
        (pack_d_kv_fp8(kv_rows), False)
        if d_kv_pool_is_fp8(pool_view)
        else (kv_rows, False)
    )


def unpack_d_kv_for_pool(keys: torch.Tensor, is_nvfp4: bool) -> torch.Tensor:
    from rtp_llm.models_py.modules.ernie55.sparse_attn.d_fp8_sparse_decode import (
        unpack_d_kv_fp8,
    )

    if is_nvfp4:
        return unpack_nvfp4_d_kv(keys)
    return (
        unpack_d_kv_fp8(keys)
        if keys.dtype in (torch.uint8, torch.float8_e4m3fn)
        else keys
    )


def fp8_group128_ue8m0_qdq(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x
    shape, dtype, k = x.shape, x.dtype, int(x.shape[-1])
    x2d = x.reshape(-1, k).contiguous()
    if x2d.is_cuda and k % 16 == 0:
        from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
            _dequantize_fp8_activation_eager,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )

        src = (
            x2d.to(torch.bfloat16)
            if x2d.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            else x2d
        )
        return _dequantize_fp8_activation_eager(
            *fp8_group_quant_1x128(src, scale_ue8m0=True), k, dtype
        ).reshape(shape)
    rows, pad_k = int(x2d.shape[0]), ((k + 127) // 128) * 128
    xf = (
        F.pad(x2d.to(torch.float32), (0, pad_k - k))
        if pad_k != k
        else x2d.to(torch.float32)
    )
    blks = xf.view(rows, pad_k // 128, 128)
    sf = ceil_to_ue8m0(blks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448.0)
    return (
        (
            (blks / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
            * sf
        )
        .reshape(rows, pad_k)[:, :k]
        .to(dtype)
        .reshape(shape)
    )


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "extra_dim",
        "bt_sb",
        "bt_sk",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_stride_b",
    ]
)
def _ernie_d_attn_gather_nvfp4_kv_kernel(
    d_pool_ptr,
    d_bt_ptr,
    cu_or_docs_ptr,
    idx_ptr,
    topk_ptr,
    out_ptr,
    num_rows,
    extra_dim,
    bt_sb,
    bt_sk,
    d_mb,
    d_tpb,
    d_eb,
    d_stride_b,
    K_PAD64: tl.constexpr = 1,
    HAS_INDICES: tl.constexpr = False,
):
    """Gather and unpack 416 B NVFP4 D-pool entries (prefill full or selected top-k)."""
    if HAS_INDICES:
        q_row, k_idx = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if q_row >= num_rows or k_idx >= K_PAD64:
            return
        idx_addr = idx_ptr + q_row * extra_dim + k_idx
        s_rel = tl.load(idx_addr).to(tl.int64)
        if k_idx >= tl.load(topk_ptr + q_row).to(tl.int64) or s_rel < 0:
            tl.store(idx_addr, -1)
            return
        doc_id, dst_slot = (
            tl.load(cu_or_docs_ptr + q_row).to(tl.int64),
            q_row * K_PAD64 + k_idx,
        )
    else:
        pid = tl.program_id(0).to(tl.int64)
        if pid >= num_rows:
            return
        lo, hi = tl.zeros((), dtype=tl.int32), extra_dim.to(tl.int32)
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if pid < tl.load(cu_or_docs_ptr + mid).to(tl.int64):
                hi = mid
            else:
                lo = mid
        doc_id = lo.to(tl.int64)
        s_rel, dst_slot = pid - tl.load(cu_or_docs_ptr + doc_id).to(tl.int64), pid

    col = s_rel // d_tpb
    phys = (
        tl.load(d_bt_ptr + doc_id * bt_sb + col * bt_sk).to(tl.int64)
        if (s_rel >= 0) & (col < d_mb)
        else tl.zeros((), dtype=tl.int64)
    )
    if HAS_INDICES:
        if phys <= 0:
            tl.store(idx_ptr + q_row * extra_dim + k_idx, -1)
            return
    dst, c_offs, r_offs = out_ptr + dst_slot * 576, tl.arange(0, 512), tl.arange(0, 64)
    if phys > 0:
        src = (
            d_pool_ptr + phys * d_stride_b + ((s_rel % d_tpb) // (d_tpb // d_eb)) * 416
        )
        tl.store(dst + c_offs, _nvfp4_load_unpack_512(src))
        tl.store(dst + 512 + r_offs, _bf16_64_load_u8(src + 288))
        if HAS_INDICES:
            tl.store(idx_ptr + q_row * extra_dim + k_idx, dst_slot.to(tl.int32))
    else:
        tl.store(dst + c_offs, tl.zeros((512,), dtype=tl.bfloat16))
        tl.store(dst + 512 + r_offs, tl.zeros((64,), dtype=tl.bfloat16))


def gather_d_nvfp4_to_bf16(
    d_pool: torch.Tensor,
    d_bt: torch.Tensor,
    cu_or_docs: torch.Tensor,
    out_kv: torch.Tensor,
    num_rows: int,
    extra_dim: int,
    d_tpb: int,
    d_eb: int,
    d_stride_b: int,
    *,
    indices: Optional[torch.Tensor] = None,
    topk_len: Optional[torch.Tensor] = None,
    k_pad64: int = 1,
) -> None:
    has_idx = indices is not None
    _ernie_d_attn_gather_nvfp4_kv_kernel[
        (num_rows, k_pad64) if has_idx else (num_rows,)
    ](
        d_pool,
        d_bt,
        cu_or_docs,
        indices if has_idx else cu_or_docs,
        topk_len if has_idx else cu_or_docs,
        out_kv,
        num_rows,
        extra_dim,
        d_bt.stride(0),
        d_bt.stride(1),
        int(d_bt.shape[1]),
        int(d_tpb),
        int(d_eb),
        int(d_stride_b),
        K_PAD64=k_pad64,
        HAS_INDICES=has_idx,
        num_warps=2 if has_idx else 4,
    )
