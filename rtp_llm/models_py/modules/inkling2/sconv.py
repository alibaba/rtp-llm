"""Fused SM103 Blackwell Triton kernels for Inkling-2 Static and Dynamic Paged Short Convolution."""

from __future__ import annotations

import math
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

SCONV_KERNEL_SIZE = 4
SCONV_STATE_LEN = 3
PAD_SLOT_ID = -1
STATIC_INV_SCALE = 1.0 / math.sqrt(float(SCONV_KERNEL_SIZE + 1))
DYNAMIC_INV_SCALE = 1.0 / math.sqrt(float(2 * SCONV_KERNEL_SIZE + 1))

_TRITON_FAST_CACHE: Dict[Tuple[Any, ...], Optional[Tuple[Any, ...]]] = {}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    return (1 << (n - 1).bit_length()) if n > 1 else 1


def get_cuda_launch_ctx(device: torch.device) -> Tuple[int, int, bool]:
    dev_idx = device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    return dev_idx, torch._C._cuda_getCurrentRawStream(dev_idx), torch.cuda.is_current_stream_capturing()


def triton_ptr_spec(*tensors: torch.Tensor) -> Tuple[int, Tuple[torch.dtype, ...]]:
    align_mask, bit = 0, 1
    for t in tensors:
        if not (t.data_ptr() & 15):
            align_mask |= bit
        bit <<= 1
    return align_mask, tuple([t.dtype for t in tensors])


def stride_spec(*vals: int) -> int:
    m = 0
    for v in vals:
        m = (m << 2) | (2 if v == 1 else (0 if (v & 15) else 1))
    return m


def launch_triton_fast(
    kernel: Any, grid: Tuple[int, ...], args: Tuple[Any, ...], constexpr_kwargs: Dict[str, object],
    *, num_warps: int, stream_ptr: int, dev_idx: int, capturing: bool,
    num_stages: Optional[int] = None, launch_pdl: bool = False, spec_key: Tuple[Any, ...] = (),
) -> None:
    c_vals = tuple(constexpr_kwargs.values())
    cache_key = (kernel, dev_idx, c_vals, spec_key, num_warps, num_stages, launch_pdl)
    if cache_key in _TRITON_FAST_CACHE:
        launch_fn, fn_handle, coop, pdl, pm = _TRITON_FAST_CACHE[cache_key]
        gx = grid[0]
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        launch_fn(gx, gy, gz, stream_ptr, fn_handle, coop, pdl, None, None, pm, None, None, None, *args, *c_vals)
        return

    extra: Dict[str, Any] = {"num_warps": num_warps, "launch_pdl": launch_pdl}
    if num_stages is not None:
        extra["num_stages"] = num_stages
    ck = kernel[grid](*args, **constexpr_kwargs, **extra)
    if capturing or cache_key in _TRITON_FAST_CACHE:
        return
    try:
        ck._init_handles()
        runner = ck.run
        if runner.global_scratch_size == 0 and runner.profile_scratch_size == 0:
            _TRITON_FAST_CACHE[cache_key] = (runner.launch, ck.function, runner.launch_cooperative_grid, runner.launch_pdl, ck.packed_metadata)
        else:
            _TRITON_FAST_CACHE[cache_key] = None
    except Exception:
        _TRITON_FAST_CACHE[cache_key] = None


class LayerSconvStates(NamedTuple):
    k: torch.Tensor
    v: torch.Tensor
    attn: torch.Tensor
    mlp: torch.Tensor


def slice_layer_sconv_states(layer_state_cache: torch.Tensor, d_kv: int, hidden_size: int) -> LayerSconvStates:
    assert layer_state_cache.ndim == 3 and layer_state_cache.shape[1] == SCONV_STATE_LEN
    needed = 2 * d_kv + 2 * hidden_size
    assert layer_state_cache.shape[2] >= needed
    return LayerSconvStates(
        k=layer_state_cache[:, :, 0:d_kv],
        v=layer_state_cache[:, :, d_kv : 2 * d_kv],
        attn=layer_state_cache[:, :, 2 * d_kv : 2 * d_kv + hidden_size],
        mlp=layer_state_cache[:, :, 2 * d_kv + hidden_size : needed],
    )


def convert_static_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim == 3:
        assert weight.shape[1] == 1 and weight.shape[2] == SCONV_KERNEL_SIZE
        weight = weight.squeeze(1)
    assert weight.ndim == 2 and weight.shape[1] == SCONV_KERNEL_SIZE
    return weight.flip(-1).float().contiguous()


def convert_dynamic_static_weight(static_weight: torch.Tensor) -> torch.Tensor:
    assert static_weight.ndim == 2 and static_weight.shape[0] == SCONV_KERNEL_SIZE
    return static_weight.transpose(0, 1).float().contiguous()


@triton.jit(do_not_specialize=("B", "T"))
def _compute_seq_idx_kernel(cu_seqlens_ptr, seq_idx_ptr, B, T, BLOCK_B: tl.constexpr, BLOCK_T: tl.constexpr):
    t_offs = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    b_offs = tl.arange(0, BLOCK_B)
    b_mask = (b_offs > 0) & (b_offs < B + 1)
    bounds = tl.where(b_mask, tl.load(cu_seqlens_ptr + b_offs, mask=b_mask, other=0).to(tl.int64), 9223372036854775807)
    si = tl.minimum(tl.sum((t_offs[:, None].to(tl.int64) >= bounds[None, :]).to(tl.int32), axis=1), B - 1)
    tl.store(seq_idx_ptr + t_offs, si, mask=t_offs < T)


def prepare_sconv_prefill_seq_idx(cu_seqlens: torch.Tensor, total_tokens: int) -> torch.Tensor:
    assert cu_seqlens.ndim == 1 and cu_seqlens.shape[0] >= 2
    B, device = cu_seqlens.shape[0] - 1, cu_seqlens.device
    if total_tokens == 0:
        return torch.empty((0,), dtype=torch.int32, device=device)
    if B == 1:
        return torch.zeros((total_tokens,), dtype=torch.int32, device=device)
    if B <= 1023 and cu_seqlens.is_cuda:
        seq_idx = torch.empty((total_tokens,), dtype=torch.int32, device=device)
        BLOCK_B = _next_pow2(B + 1)
        BLOCK_T = 256 if BLOCK_B <= 256 else 128
        dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(device)
        launch_triton_fast(
            _compute_seq_idx_kernel, (_cdiv(total_tokens, BLOCK_T),), (cu_seqlens, seq_idx, B, total_tokens),
            {"BLOCK_B": BLOCK_B, "BLOCK_T": BLOCK_T}, num_warps=4, stream_ptr=stream_ptr,
            dev_idx=dev_idx, capturing=capturing, spec_key=triton_ptr_spec(cu_seqlens, seq_idx),
        )
        return seq_idx
    t = torch.arange(total_tokens, dtype=torch.int64, device=device)
    return (torch.searchsorted(cu_seqlens.to(torch.int64), t, side="right") - 1).clamp(0, B - 1).to(torch.int32)


@triton.jit(do_not_specialize=("T", "inv_scale"))
def _sconv_prefill_fwd_kernel(
    x_ptr, w_lag_ptr, dyn_w_ptr, state_cache_ptr, cu_seqlens_ptr, seq_idx_ptr, block_table_ptr,
    prefix_lens_ptr, init_blocks_ptr, res_src_ptr, y_ptr,
    stride_x_t: tl.int64, stride_w_d: tl.int64, stride_w_k: tl.int64,
    stride_dw_t: tl.int64, stride_dw_h: tl.int64, stride_dw_k: tl.int64,
    stride_st_blk: tl.int64, stride_st_slot: tl.int64, stride_bt_b: tl.int64,
    stride_rs_t: tl.int64, stride_y_t: tl.int64,
    T, D, block_size, inv_scale,
    HEAD_DIM: tl.constexpr, IS_DYNAMIC: tl.constexpr, SAME_HEAD_PER_TILE: tl.constexpr,
    SINGLE_SEQ: tl.constexpr, HAS_INIT_STATE: tl.constexpr, USE_EXPLICIT_INIT_BLOCKS: tl.constexpr,
    USE_BLOCK_TABLE: tl.constexpr, HAS_PREFIX_LENS: tl.constexpr, HAS_RESIDUAL_UPDATE: tl.constexpr,
    HAS_RES_SRC: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_t, pid_d = tl.program_id(0).to(tl.int64), tl.program_id(1)
    t_start = pid_t * BLOCK_T
    if t_start >= T:
        return
    t_end = tl.minimum(t_start + BLOCK_T, T)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    w_base = w_lag_ptr + d_offs * stride_w_d
    w0 = tl.load(w_base, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w1 = tl.load(w_base + stride_w_k, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    if IS_DYNAMIC and not SAME_HEAD_PER_TILE:
        head_offs = d_offs // HEAD_DIM
    if IS_DYNAMIC and SAME_HEAD_PER_TILE:
        head_id = (pid_d * BLOCK_D) // HEAD_DIM
    x_col, y_col = x_ptr + d_offs, y_ptr + d_offs

    if SINGLE_SEQ:
        si0, bos0 = tl.full([], 0, tl.int64), tl.full([], 0, tl.int64)
    else:
        si0 = tl.load(seq_idx_ptr + t_start).to(tl.int64)
        bos0 = tl.load(cu_seqlens_ptr + si0).to(tl.int64)

    rel0 = t_start - bos0
    r0 = tl.zeros([BLOCK_D], dtype=tl.float32)
    r1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    r2 = tl.zeros([BLOCK_D], dtype=tl.float32)

    if rel0 >= 3:
        r0 = tl.load(x_col + (t_start - 3) * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)
        r1 = tl.load(x_col + (t_start - 2) * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)
        r2 = tl.load(x_col + (t_start - 1) * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)
    else:
        init_blk0 = tl.full([], -1, tl.int64)
        if HAS_INIT_STATE:
            if USE_EXPLICIT_INIT_BLOCKS:
                init_blk0 = tl.load(init_blocks_ptr + si0).to(tl.int64)
            elif USE_BLOCK_TABLE:
                pref0 = tl.load(prefix_lens_ptr + si0).to(tl.int64)
                if pref0 > 0:
                    init_blk0 = tl.load(block_table_ptr + si0 * stride_bt_b + ((pref0 - 1) // block_size)).to(tl.int64)
            else:
                raw0 = tl.load(init_blocks_ptr + si0).to(tl.int64)
                init_blk0 = (raw0 if tl.load(prefix_lens_ptr + si0).to(tl.int64) > 0 else init_blk0) if HAS_PREFIX_LENS else raw0

        if rel0 == 0:
            if HAS_INIT_STATE and init_blk0 >= 0:
                st_b = state_cache_ptr + init_blk0 * stride_st_blk + d_offs
                r0 = tl.load(st_b, mask=d_mask, other=0.0).to(tl.float32)
                r1 = tl.load(st_b + stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)
                r2 = tl.load(st_b + 2 * stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)
        elif rel0 == 1:
            if HAS_INIT_STATE and init_blk0 >= 0:
                st_b = state_cache_ptr + init_blk0 * stride_st_blk + d_offs
                r0 = tl.load(st_b + stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)
                r1 = tl.load(st_b + 2 * stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)
            r2 = tl.load(x_col + (t_start - 1) * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)
        else:
            if HAS_INIT_STATE and init_blk0 >= 0:
                st_b = state_cache_ptr + init_blk0 * stride_st_blk + d_offs
                r0 = tl.load(st_b + 2 * stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)
            r1 = tl.load(x_col + (t_start - 2) * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)
            r2 = tl.load(x_col + (t_start - 1) * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)

    cur_eos = T if SINGLE_SEQ else tl.load(cu_seqlens_ptr + si0 + 1).to(tl.int64)
    for t in range(t_start, t_end):
        if not SINGLE_SEQ:
            if t >= cur_eos:
                si_new = tl.load(seq_idx_ptr + t).to(tl.int64)
                cur_eos = tl.load(cu_seqlens_ptr + si_new + 1).to(tl.int64)
                r0 = tl.zeros([BLOCK_D], dtype=tl.float32)
                r1 = tl.zeros([BLOCK_D], dtype=tl.float32)
                r2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                if HAS_INIT_STATE:
                    ib = tl.full([], -1, tl.int64)
                    if USE_EXPLICIT_INIT_BLOCKS:
                        ib = tl.load(init_blocks_ptr + si_new).to(tl.int64)
                    elif USE_BLOCK_TABLE:
                        pf = tl.load(prefix_lens_ptr + si_new).to(tl.int64)
                        if pf > 0:
                            ib = tl.load(block_table_ptr + si_new * stride_bt_b + ((pf - 1) // block_size)).to(tl.int64)
                    else:
                        rb = tl.load(init_blocks_ptr + si_new).to(tl.int64)
                        ib = (rb if tl.load(prefix_lens_ptr + si_new).to(tl.int64) > 0 else ib) if HAS_PREFIX_LENS else rb
                    if ib >= 0:
                        st_b = state_cache_ptr + ib * stride_st_blk + d_offs
                        r0 = tl.load(st_b, mask=d_mask, other=0.0).to(tl.float32)
                        r1 = tl.load(st_b + stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)
                        r2 = tl.load(st_b + 2 * stride_st_slot, mask=d_mask, other=0.0).to(tl.float32)

        x_cur = tl.load(x_col + t * stride_x_t, mask=d_mask, other=0.0).to(tl.float32)
        if IS_DYNAMIC:
            if SAME_HEAD_PER_TILE:
                dw_b = dyn_w_ptr + t * stride_dw_t + head_id * stride_dw_h
                ew0, ew1 = w0 + tl.load(dw_b).to(tl.float32), w1 + tl.load(dw_b + stride_dw_k).to(tl.float32)
                ew2, ew3 = w2 + tl.load(dw_b + 2 * stride_dw_k).to(tl.float32), w3 + tl.load(dw_b + 3 * stride_dw_k).to(tl.float32)
            else:
                dw_b = dyn_w_ptr + t * stride_dw_t + head_offs * stride_dw_h
                ew0 = w0 + tl.load(dw_b, mask=d_mask, other=0.0).to(tl.float32)
                ew1 = w1 + tl.load(dw_b + stride_dw_k, mask=d_mask, other=0.0).to(tl.float32)
                ew2 = w2 + tl.load(dw_b + 2 * stride_dw_k, mask=d_mask, other=0.0).to(tl.float32)
                ew3 = w3 + tl.load(dw_b + 3 * stride_dw_k, mask=d_mask, other=0.0).to(tl.float32)
        else:
            ew0, ew1, ew2, ew3 = w0, w1, w2, w3

        acc = ew3 * r0 + ew2 * r1 + ew1 * r2 + ew0 * x_cur
        out = (acc + x_cur) * inv_scale
        if HAS_RESIDUAL_UPDATE and HAS_RES_SRC:
            out += tl.load(res_src_ptr + t * stride_rs_t + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(y_col + t * stride_y_t, out.to(y_ptr.dtype.element_ty), mask=d_mask)
        r0, r1, r2 = r1, r2, x_cur


@triton.jit
def _sconv_prefill_save_state_kernel(
    x_ptr, state_cache_ptr, cu_seqlens_ptr, block_table_ptr, prefix_lens_ptr, init_blocks_ptr,
    stride_x_t: tl.int64, stride_st_blk: tl.int64, stride_st_slot: tl.int64, stride_bt_b: tl.int64,
    D, block_size, USE_BLOCK_TABLE: tl.constexpr, USE_EXPLICIT_INIT_BLOCKS: tl.constexpr,
    HAS_PREFIX_LENS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b, pid_d = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    bos, eos = tl.load(cu_seqlens_ptr + b).to(tl.int64), tl.load(cu_seqlens_ptr + b + 1).to(tl.int64)
    q_len = eos - bos
    if q_len <= 0:
        return
    pref = tl.load(prefix_lens_ptr + b).to(tl.int64) if HAS_PREFIX_LENS else 0

    if USE_EXPLICIT_INIT_BLOCKS:
        init_blk = tl.load(init_blocks_ptr + b).to(tl.int64)
    elif USE_BLOCK_TABLE:
        init_blk = tl.load(block_table_ptr + b * stride_bt_b + ((pref - 1) // block_size)).to(tl.int64) if pref > 0 else tl.full([], -1, tl.int64)
    else:
        raw_slot = tl.load(init_blocks_ptr + b).to(tl.int64)
        init_blk = raw_slot if pref > 0 else tl.full([], -1, tl.int64)

    st_dtype = state_cache_ptr.dtype.element_ty
    if init_blk >= 0:
        init_base = state_cache_ptr + init_blk * stride_st_blk + d_offs
        s1, s2 = tl.load(init_base + stride_st_slot, mask=d_mask, other=0.0), tl.load(init_base + 2 * stride_st_slot, mask=d_mask, other=0.0)
    else:
        s1, s2 = tl.zeros([BLOCK_D], dtype=st_dtype), tl.zeros([BLOCK_D], dtype=st_dtype)

    x_col = x_ptr + d_offs
    if USE_BLOCK_TABLE:
        first_blk, last_blk = pref // block_size, (pref + q_len - 1) // block_size
        for blk_pos in range(first_blk, last_blk + 1):
            dst_blk = tl.load(block_table_ptr + b * stride_bt_b + blk_pos).to(tl.int64)
            if dst_blk >= 0:
                pos = tl.minimum((blk_pos + 1) * block_size - 1, pref + q_len - 1) - pref
                w2 = tl.load(x_col + (bos + pos) * stride_x_t, mask=d_mask, other=0.0).to(st_dtype)
                w1 = tl.load(x_col + (bos + pos - 1) * stride_x_t, mask=d_mask, other=0.0).to(st_dtype) if pos >= 1 else s2
                w0 = tl.load(x_col + (bos + pos - 2) * stride_x_t, mask=d_mask, other=0.0).to(st_dtype) if pos >= 2 else (s2 if pos == 1 else s1)
                dst_base = state_cache_ptr + dst_blk * stride_st_blk + d_offs
                tl.store(dst_base, w0, mask=d_mask)
                tl.store(dst_base + stride_st_slot, w1, mask=d_mask)
                tl.store(dst_base + 2 * stride_st_slot, w2, mask=d_mask)
    else:
        dst_blk = tl.load(init_blocks_ptr + b).to(tl.int64)
        if dst_blk >= 0:
            pos = q_len - 1
            w2 = tl.load(x_col + (bos + pos) * stride_x_t, mask=d_mask, other=0.0).to(st_dtype)
            w1 = tl.load(x_col + (bos + pos - 1) * stride_x_t, mask=d_mask, other=0.0).to(st_dtype) if pos >= 1 else s2
            w0 = tl.load(x_col + (bos + pos - 2) * stride_x_t, mask=d_mask, other=0.0).to(st_dtype) if pos >= 2 else (s2 if pos == 1 else s1)
            dst_base = state_cache_ptr + dst_blk * stride_st_blk + d_offs
            tl.store(dst_base, w0, mask=d_mask)
            tl.store(dst_base + stride_st_slot, w1, mask=d_mask)
            tl.store(dst_base + 2 * stride_st_slot, w2, mask=d_mask)


def sconv_prefill_triton(
    x: torch.Tensor, w_lag: torch.Tensor, cu_seqlens: torch.Tensor, *,
    dyn_w: Optional[torch.Tensor] = None, state_cache: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None, prefix_lens: Optional[torch.Tensor] = None,
    block_size: int = 64, init_state_blocks: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None, seq_idx: Optional[torch.Tensor] = None,
    inv_scale: Optional[float] = None, out: Optional[torch.Tensor] = None,
    residual_dst: Optional[torch.Tensor] = None, residual_src: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert x.ndim == 2
    T, D = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    assert w_lag.shape == (D, SCONV_KERNEL_SIZE) and cu_seqlens.ndim == 1 and cu_seqlens.shape[0] >= 2
    B = cu_seqlens.shape[0] - 1

    is_dynamic = dyn_w is not None
    if is_dynamic:
        assert dyn_w.ndim == 3 and dyn_w.shape[0] == T and dyn_w.shape[2] == SCONV_KERNEL_SIZE
        H_kv = dyn_w.shape[1]
        assert D % H_kv == 0
        head_dim = D // H_kv
    else:
        head_dim = 1
    if inv_scale is None:
        inv_scale = DYNAMIC_INV_SCALE if is_dynamic else STATIC_INV_SCALE

    has_res_update, has_res_src = residual_dst is not None, residual_src is not None
    if has_res_update:
        assert out is None and tuple(residual_dst.shape) == (T, D) and residual_dst.stride(-1) == 1
        if has_res_src:
            assert tuple(residual_src.shape) == (T, D) and residual_src.stride(-1) == 1
        out = residual_dst
    elif out is None:
        assert not has_res_src
        out = torch.empty((T, D), dtype=x.dtype, device=x.device)
    else:
        assert not has_res_src and tuple(out.shape) == (T, D) and out.stride(-1) == 1
    if T == 0:
        return out

    single_seq = B == 1
    if not single_seq and seq_idx is None:
        seq_idx = prepare_sconv_prefill_seq_idx(cu_seqlens, T)
    use_block_table, use_explicit_init, has_prefix_lens = block_table is not None, init_state_blocks is not None, prefix_lens is not None
    has_init_state = state_cache is not None and (use_explicit_init or (use_block_table and has_prefix_lens) or cache_indices is not None)
    if state_cache is not None:
        assert state_cache.ndim == 3 and state_cache.shape[1] == SCONV_STATE_LEN and state_cache.shape[2] == D and state_cache.stride(2) == 1

    if is_dynamic:
        BLOCK_D = 128 if (head_dim >= 128 and head_dim % 128 == 0) else (64 if (head_dim >= 64 and head_dim % 64 == 0) else 128)
        same_head = (head_dim % BLOCK_D == 0) and (BLOCK_D <= head_dim)
    else:
        BLOCK_D, same_head = (128 if (D <= 1024 or T > 256) else 256), False

    if T <= 256:
        BLOCK_T, num_warps = 8, 4
    elif T <= 2048:
        BLOCK_T, num_warps = 32, (8 if not is_dynamic else 4)
    else:
        BLOCK_T, num_warps = 32, 4

    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(x.device)
    dummy_f32, dummy_st, dummy_i32 = w_lag, (state_cache if state_cache is not None else x), cu_seqlens
    init_ptr_arg = init_state_blocks if use_explicit_init else (cache_indices if (not use_block_table and cache_indices is not None) else dummy_i32)
    dyn_w_arg = dyn_w if is_dynamic else dummy_f32
    seq_idx_arg = seq_idx if not single_seq else dummy_i32
    bt_arg = block_table if use_block_table else dummy_i32
    pref_arg = prefix_lens if has_prefix_lens else dummy_i32
    res_src_arg = residual_src if has_res_src else out

    x_s0, wl_s0, wl_s1 = x.stride(0), w_lag.stride(0), w_lag.stride(1)
    dw_s0, dw_s1, dw_s2 = (dyn_w.stride(0), dyn_w.stride(1), dyn_w.stride(2)) if is_dynamic else (0, 0, 0)
    st_s0, st_s1 = (state_cache.stride(0), state_cache.stride(1)) if state_cache is not None else (0, 0)
    bt_s0 = block_table.stride(0) if use_block_table else 0
    rs_s0, out_s0 = (residual_src.stride(0) if has_res_src else 0), out.stride(0)

    launch_triton_fast(
        _sconv_prefill_fwd_kernel, (_cdiv(T, BLOCK_T), _cdiv(D, BLOCK_D)),
        (x, w_lag, dyn_w_arg, dummy_st, cu_seqlens, seq_idx_arg, bt_arg, pref_arg, init_ptr_arg, res_src_arg, out,
         x_s0, wl_s0, wl_s1, dw_s0, dw_s1, dw_s2, st_s0, st_s1, bt_s0, rs_s0, out_s0, T, D, block_size, inv_scale),
        {"HEAD_DIM": head_dim, "IS_DYNAMIC": is_dynamic, "SAME_HEAD_PER_TILE": same_head, "SINGLE_SEQ": single_seq,
         "HAS_INIT_STATE": has_init_state, "USE_EXPLICIT_INIT_BLOCKS": use_explicit_init, "USE_BLOCK_TABLE": use_block_table,
         "HAS_PREFIX_LENS": has_prefix_lens, "HAS_RESIDUAL_UPDATE": has_res_update, "HAS_RES_SRC": has_res_src,
         "BLOCK_T": BLOCK_T, "BLOCK_D": BLOCK_D},
        num_warps=num_warps, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing, num_stages=2,
        spec_key=(
            triton_ptr_spec(x, w_lag, dyn_w_arg, dummy_st, cu_seqlens, seq_idx_arg, bt_arg, pref_arg, init_ptr_arg, res_src_arg, out),
            stride_spec(x_s0, wl_s0, wl_s1, dw_s0, dw_s1, dw_s2, st_s0, st_s1, bt_s0, rs_s0, out_s0, D, block_size),
        ),
    )

    if state_cache is not None and (use_block_table or cache_indices is not None):
        save_block_d = min(256, max(64, _next_pow2(D)))
        launch_triton_fast(
            _sconv_prefill_save_state_kernel, (B, _cdiv(D, save_block_d)),
            (x, state_cache, cu_seqlens, bt_arg, pref_arg, init_ptr_arg, x_s0, st_s0, st_s1, bt_s0, D, block_size),
            {"USE_BLOCK_TABLE": use_block_table, "USE_EXPLICIT_INIT_BLOCKS": use_explicit_init,
             "HAS_PREFIX_LENS": has_prefix_lens, "BLOCK_D": save_block_d},
            num_warps=4 if save_block_d >= 128 else 2, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
            spec_key=(triton_ptr_spec(x, state_cache, cu_seqlens, bt_arg, pref_arg, init_ptr_arg), stride_spec(x_s0, st_s0, st_s1, bt_s0, D, block_size)),
        )
    return out


@triton.jit(do_not_specialize=("inv_scale",))
def _sconv_decode_kernel(
    x_ptr, w_lag_ptr, dyn_w_ptr, state_cache_ptr, block_table_ptr, past_lens_ptr, cache_indices_ptr,
    has_init_ptr, inter_states_ptr, res_src_ptr, attn_out_ptr, out_ptr,
    stride_x_b: tl.int64, stride_x_q: tl.int64, stride_w_d: tl.int64, stride_w_k: tl.int64,
    stride_dw_b: tl.int64, stride_dw_q: tl.int64, stride_dw_h: tl.int64, stride_dw_k: tl.int64,
    stride_st_blk: tl.int64, stride_st_slot: tl.int64, stride_bt_b: tl.int64,
    stride_is_b: tl.int64, stride_is_q: tl.int64, stride_is_slot: tl.int64,
    stride_rs_b: tl.int64, stride_rs_q: tl.int64, stride_ao_b: tl.int64, stride_ao_q: tl.int64,
    stride_o_b: tl.int64, stride_o_q: tl.int64, D, block_size, inv_scale,
    Q_LEN: tl.constexpr, HEAD_DIM: tl.constexpr, IS_DYNAMIC: tl.constexpr, SAME_HEAD_PER_TILE: tl.constexpr,
    USE_BLOCK_TABLE: tl.constexpr, HAS_INIT_MASK: tl.constexpr, UPDATE_STATE: tl.constexpr,
    SAVE_INTERMEDIATE: tl.constexpr, HAS_RESIDUAL_UPDATE: tl.constexpr, HAS_RES_SRC: tl.constexpr,
    HAS_ATTN_OUT: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b, pid_d = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    st_dtype = state_cache_ptr.dtype.element_ty

    if USE_BLOCK_TABLE:
        past = tl.load(past_lens_ptr + b).to(tl.int64)
        if past < 0:
            return
        if past == 0:
            if tl.load(block_table_ptr + b * stride_bt_b).to(tl.int64) < 0:
                return
            s0 = tl.zeros([BLOCK_D], dtype=st_dtype)
            s1 = tl.zeros([BLOCK_D], dtype=st_dtype)
            s2 = tl.zeros([BLOCK_D], dtype=st_dtype)
        else:
            read_blk = tl.load(block_table_ptr + b * stride_bt_b + ((past - 1) // block_size)).to(tl.int64)
            if read_blk < 0:
                return
            st_base = state_cache_ptr + read_blk * stride_st_blk + d_offs
            s0, s1, s2 = tl.load(st_base, mask=d_mask, other=0.0), tl.load(st_base + stride_st_slot, mask=d_mask, other=0.0), tl.load(st_base + 2 * stride_st_slot, mask=d_mask, other=0.0)
    else:
        slot = tl.load(cache_indices_ptr + b).to(tl.int64)
        if slot < 0:
            return
        if True if not HAS_INIT_MASK else (tl.load(has_init_ptr + b) != 0):
            st_base = state_cache_ptr + slot * stride_st_blk + d_offs
            s0, s1, s2 = tl.load(st_base, mask=d_mask, other=0.0), tl.load(st_base + stride_st_slot, mask=d_mask, other=0.0), tl.load(st_base + 2 * stride_st_slot, mask=d_mask, other=0.0)
        else:
            s0, s1, s2 = tl.zeros([BLOCK_D], dtype=st_dtype), tl.zeros([BLOCK_D], dtype=st_dtype), tl.zeros([BLOCK_D], dtype=st_dtype)

    w_base = w_lag_ptr + d_offs * stride_w_d
    w0 = tl.load(w_base, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w1 = tl.load(w_base + stride_w_k, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=d_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    if IS_DYNAMIC and not SAME_HEAD_PER_TILE:
        head_offs = d_offs // HEAD_DIM

    for qt in tl.static_range(Q_LEN):
        x_cur = tl.load(x_ptr + b * stride_x_b + qt * stride_x_q + d_offs, mask=d_mask, other=0.0)
        x_f32 = x_cur.to(tl.float32)
        if IS_DYNAMIC:
            if SAME_HEAD_PER_TILE:
                dw_b = dyn_w_ptr + b * stride_dw_b + qt * stride_dw_q + ((pid_d * BLOCK_D) // HEAD_DIM) * stride_dw_h
                ew0, ew1 = w0 + tl.load(dw_b).to(tl.float32), w1 + tl.load(dw_b + stride_dw_k).to(tl.float32)
                ew2, ew3 = w2 + tl.load(dw_b + 2 * stride_dw_k).to(tl.float32), w3 + tl.load(dw_b + 3 * stride_dw_k).to(tl.float32)
            else:
                dw_b = dyn_w_ptr + b * stride_dw_b + qt * stride_dw_q + head_offs * stride_dw_h
                ew0 = w0 + tl.load(dw_b, mask=d_mask, other=0.0).to(tl.float32)
                ew1 = w1 + tl.load(dw_b + stride_dw_k, mask=d_mask, other=0.0).to(tl.float32)
                ew2 = w2 + tl.load(dw_b + 2 * stride_dw_k, mask=d_mask, other=0.0).to(tl.float32)
                ew3 = w3 + tl.load(dw_b + 3 * stride_dw_k, mask=d_mask, other=0.0).to(tl.float32)
        else:
            ew0, ew1, ew2, ew3 = w0, w1, w2, w3

        acc = ew3 * s0.to(tl.float32) + ew2 * s1.to(tl.float32) + ew1 * s2.to(tl.float32) + ew0 * x_f32
        y_f32 = (acc + x_f32) * inv_scale
        if HAS_RESIDUAL_UPDATE:
            res_acc = y_f32
            if HAS_RES_SRC:
                res_acc += tl.load(res_src_ptr + b * stride_rs_b + qt * stride_rs_q + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_ATTN_OUT:
                res_acc += tl.load(attn_out_ptr + b * stride_ao_b + qt * stride_ao_q + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + b * stride_o_b + qt * stride_o_q + d_offs, res_acc.to(out_ptr.dtype.element_ty), mask=d_mask)
        else:
            tl.store(out_ptr + b * stride_o_b + qt * stride_o_q + d_offs, y_f32.to(out_ptr.dtype.element_ty), mask=d_mask)

        s0, s1, s2 = s1, s2, x_cur.to(st_dtype)
        if SAVE_INTERMEDIATE:
            is_base = inter_states_ptr + b * stride_is_b + qt * stride_is_q + d_offs
            tl.store(is_base, s0, mask=d_mask)
            tl.store(is_base + stride_is_slot, s1, mask=d_mask)
            tl.store(is_base + 2 * stride_is_slot, s2, mask=d_mask)

        if UPDATE_STATE:
            if USE_BLOCK_TABLE:
                g_pos = past + qt
                if ((g_pos + 1) % block_size == 0) or (qt == Q_LEN - 1):
                    write_blk = tl.load(block_table_ptr + b * stride_bt_b + (g_pos // block_size)).to(tl.int64)
                    if write_blk >= 0:
                        dst_base = state_cache_ptr + write_blk * stride_st_blk + d_offs
                        tl.store(dst_base, s0, mask=d_mask)
                        tl.store(dst_base + stride_st_slot, s1, mask=d_mask)
                        tl.store(dst_base + 2 * stride_st_slot, s2, mask=d_mask)
            elif qt == Q_LEN - 1:
                dst_base = state_cache_ptr + slot * stride_st_blk + d_offs
                tl.store(dst_base, s0, mask=d_mask)
                tl.store(dst_base + stride_st_slot, s1, mask=d_mask)
                tl.store(dst_base + 2 * stride_st_slot, s2, mask=d_mask)


def sconv_decode_triton(
    x: torch.Tensor, w_lag: torch.Tensor, state_cache: torch.Tensor, *,
    dyn_w: Optional[torch.Tensor] = None, block_table: Optional[torch.Tensor] = None,
    past_lens: Optional[torch.Tensor] = None, block_size: int = 64,
    cache_indices: Optional[torch.Tensor] = None, has_initial_state: Optional[torch.Tensor] = None,
    inv_scale: Optional[float] = None, update_state: bool = True,
    intermediate_states_out: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
    residual_dst: Optional[torch.Tensor] = None, residual_src: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    squeeze_q = x.ndim == 2
    x_3d = x.unsqueeze(1) if squeeze_q else x
    assert x_3d.ndim == 3
    if x_3d.stride(-1) != 1:
        x_3d = x_3d.contiguous()
    B, Q_LEN, D = x_3d.shape
    assert w_lag.shape == (D, SCONV_KERNEL_SIZE) and state_cache.ndim == 3 and state_cache.shape[1] == SCONV_STATE_LEN and state_cache.shape[2] == D and state_cache.stride(2) == 1

    use_block_table = block_table is not None
    if use_block_table:
        assert past_lens is not None and past_lens.shape[0] == B
    else:
        assert cache_indices is not None and cache_indices.shape[0] == B

    is_dynamic = dyn_w is not None
    if is_dynamic:
        dyn_w_4d = dyn_w.unsqueeze(1) if (squeeze_q and dyn_w.ndim == 3) else dyn_w
        assert dyn_w_4d.ndim == 4 and dyn_w_4d.shape[0] == B and dyn_w_4d.shape[1] == Q_LEN and dyn_w_4d.shape[3] == SCONV_KERNEL_SIZE
        H_kv = dyn_w_4d.shape[2]
        assert D % H_kv == 0
        head_dim = D // H_kv
    else:
        dyn_w_4d, head_dim = w_lag, 1
    if inv_scale is None:
        inv_scale = DYNAMIC_INV_SCALE if is_dynamic else STATIC_INV_SCALE

    has_res_update, has_res_src = residual_dst is not None, residual_src is not None
    if has_res_update:
        assert out is None and not is_dynamic
        out_3d = residual_dst.unsqueeze(1) if (squeeze_q and residual_dst.ndim == 2) else residual_dst
        assert tuple(out_3d.shape) == (B, Q_LEN, D) and out_3d.stride(-1) == 1
        res_src_3d = (residual_src.unsqueeze(1) if (squeeze_q and residual_src.ndim == 2) else residual_src) if has_res_src else out_3d
        assert tuple(res_src_3d.shape) == (B, Q_LEN, D) and res_src_3d.stride(-1) == 1
    elif out is None:
        assert not has_res_src
        out_3d, res_src_3d = torch.empty((B, Q_LEN, D), dtype=x_3d.dtype, device=x_3d.device), x_3d
    else:
        assert not has_res_src
        out_3d = out.unsqueeze(1) if (squeeze_q and out.ndim == 2) else out
        assert tuple(out_3d.shape) == (B, Q_LEN, D) and out_3d.stride(-1) == 1
        res_src_3d = x_3d
    if B == 0 or Q_LEN == 0:
        return out_3d.squeeze(1) if squeeze_q else out_3d

    save_inter = intermediate_states_out is not None
    if save_inter:
        assert tuple(intermediate_states_out.shape) == (B, Q_LEN, SCONV_STATE_LEN, D) and intermediate_states_out.stride(-1) == 1

    if is_dynamic:
        BLOCK_D = 128 if (head_dim >= 128 and head_dim % 128 == 0) else (64 if (head_dim >= 64 and head_dim % 64 == 0) else 128)
        same_head = (head_dim % BLOCK_D == 0) and (BLOCK_D <= head_dim)
    else:
        BLOCK_D, same_head = (128 if B <= 32 else 256), False
    num_warps = 8 if (not is_dynamic and B <= 4 and BLOCK_D == 128) else (4 if BLOCK_D >= 128 else 2)
    dummy_i32 = block_table if use_block_table else cache_indices
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(x_3d.device)
    bt_arg, pl_arg = (block_table if use_block_table else dummy_i32), (past_lens if use_block_table else dummy_i32)
    ci_arg, hi_arg = (cache_indices if not use_block_table else dummy_i32), (has_initial_state if has_initial_state is not None else dummy_i32)
    is_arg = intermediate_states_out if save_inter else state_cache

    dec_strides = (
        x_3d.stride(0), x_3d.stride(1), w_lag.stride(0), w_lag.stride(1),
        dyn_w_4d.stride(0) if is_dynamic else 0, dyn_w_4d.stride(1) if is_dynamic else 0,
        dyn_w_4d.stride(2) if is_dynamic else 0, dyn_w_4d.stride(3) if is_dynamic else 0,
        state_cache.stride(0), state_cache.stride(1), block_table.stride(0) if use_block_table else 0,
        intermediate_states_out.stride(0) if save_inter else 0, intermediate_states_out.stride(1) if save_inter else 0,
        intermediate_states_out.stride(2) if save_inter else 0,
        res_src_3d.stride(0) if has_res_src else 0, res_src_3d.stride(1) if has_res_src else 0,
        0, 0, out_3d.stride(0), out_3d.stride(1), D, block_size,
    )
    launch_triton_fast(
        _sconv_decode_kernel, (B, _cdiv(D, BLOCK_D)),
        (x_3d, w_lag, dyn_w_4d, state_cache, bt_arg, pl_arg, ci_arg, hi_arg, is_arg, res_src_3d, x_3d, out_3d, *dec_strides, inv_scale),
        {"Q_LEN": Q_LEN, "HEAD_DIM": head_dim, "IS_DYNAMIC": is_dynamic, "SAME_HEAD_PER_TILE": same_head,
         "USE_BLOCK_TABLE": use_block_table, "HAS_INIT_MASK": (not use_block_table) and (has_initial_state is not None),
         "UPDATE_STATE": update_state, "SAVE_INTERMEDIATE": save_inter, "HAS_RESIDUAL_UPDATE": has_res_update,
         "HAS_RES_SRC": has_res_src, "HAS_ATTN_OUT": False, "BLOCK_D": BLOCK_D},
        num_warps=num_warps, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
        spec_key=(triton_ptr_spec(x_3d, w_lag, dyn_w_4d, state_cache, bt_arg, pl_arg, ci_arg, hi_arg, is_arg, res_src_3d, out_3d), stride_spec(*dec_strides)),
    )
    return out_3d.squeeze(1) if squeeze_q else out_3d


def post_mlp_sconv_residual_update(
    mlp_out: torch.Tensor, w_lag: torch.Tensor, state_cache: torch.Tensor, residual_dst: torch.Tensor, *,
    residual_src: Optional[torch.Tensor] = None, attn_out: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None, past_lens: Optional[torch.Tensor] = None,
    block_size: int = 64, cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None, inv_scale: float = STATIC_INV_SCALE, update_state: bool = True,
) -> torch.Tensor:
    assert mlp_out.ndim == 2 and residual_dst.shape == mlp_out.shape and residual_dst.stride(-1) == 1
    B, D = mlp_out.shape
    if mlp_out.stride(-1) != 1:
        mlp_out = mlp_out.contiguous()
    if residual_src is None and attn_out is None:
        residual_src = residual_dst
    has_res_src, has_attn_out = residual_src is not None, attn_out is not None
    if has_res_src:
        assert residual_src.shape == (B, D) and residual_src.stride(-1) == 1
    if has_attn_out:
        assert attn_out.shape == (B, D) and attn_out.stride(-1) == 1
    use_block_table = block_table is not None
    if use_block_table:
        assert past_lens is not None and past_lens.shape[0] == B
    else:
        assert cache_indices is not None and cache_indices.shape[0] == B
    if B == 0:
        return residual_dst

    BLOCK_D = 128 if B <= 32 else 256
    num_warps = 8 if (B <= 4 and BLOCK_D == 128) else 4
    dummy_i32 = block_table if use_block_table else cache_indices
    x_3d = mlp_out.unsqueeze(1)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(mlp_out.device)
    bt_arg, pl_arg = (block_table if use_block_table else dummy_i32), (past_lens if use_block_table else dummy_i32)
    ci_arg, hi_arg = (cache_indices if not use_block_table else dummy_i32), (has_initial_state if has_initial_state is not None else dummy_i32)
    rs_arg, ao_arg = (residual_src if has_res_src else mlp_out), (attn_out if has_attn_out else mlp_out)

    post_strides = (
        x_3d.stride(0), x_3d.stride(1), w_lag.stride(0), w_lag.stride(1), 0, 0, 0, 0,
        state_cache.stride(0), state_cache.stride(1), block_table.stride(0) if use_block_table else 0,
        0, 0, 0, residual_src.stride(0) if has_res_src else 0, 0,
        attn_out.stride(0) if has_attn_out else 0, 0, residual_dst.stride(0), 0, D, block_size,
    )
    launch_triton_fast(
        _sconv_decode_kernel, (B, _cdiv(D, BLOCK_D)),
        (x_3d, w_lag, w_lag, state_cache, bt_arg, pl_arg, ci_arg, hi_arg, state_cache, rs_arg, ao_arg, residual_dst, *post_strides, inv_scale),
        {"Q_LEN": 1, "HEAD_DIM": 1, "IS_DYNAMIC": False, "SAME_HEAD_PER_TILE": False,
         "USE_BLOCK_TABLE": use_block_table, "HAS_INIT_MASK": (not use_block_table) and (has_initial_state is not None),
         "UPDATE_STATE": update_state, "SAVE_INTERMEDIATE": False, "HAS_RESIDUAL_UPDATE": True,
         "HAS_RES_SRC": has_res_src, "HAS_ATTN_OUT": has_attn_out, "BLOCK_D": BLOCK_D},
        num_warps=num_warps, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
        spec_key=(triton_ptr_spec(x_3d, w_lag, state_cache, bt_arg, pl_arg, ci_arg, hi_arg, rs_arg, ao_arg, residual_dst), stride_spec(*post_strides)),
    )
    return residual_dst


class Inkling2SconvCaller:
    sconv_caps: Tuple[bool, bool, bool] = (False, True, False)

    def unwrap_dynamic(self) -> Optional["Inkling2DynamicShortConvolution"]:
        return None


class Inkling2ShortConvolution(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = SCONV_KERNEL_SIZE) -> None:
        super().__init__()
        assert kernel_size == SCONV_KERNEL_SIZE
        self.hidden_size, self.kernel_size, self.inv_scale = hidden_size, kernel_size, STATIC_INV_SCALE
        self.weight = nn.Parameter(torch.zeros(hidden_size, 1, kernel_size, dtype=torch.float32))
        self.register_buffer("w_lag", torch.zeros(hidden_size, kernel_size, dtype=torch.float32), persistent=False)

    def prepare_weights(self) -> None:
        self.w_lag.copy_(convert_static_conv_weight(self.weight.data))

    def load_checkpoint_weight(self, ckpt_weight: torch.Tensor) -> None:
        w = ckpt_weight.unsqueeze(1) if ckpt_weight.ndim == 2 else ckpt_weight
        self.weight.data.copy_(w.to(dtype=self.weight.dtype, device=self.weight.device))
        self.prepare_weights()

    def forward_prefill(
        self, x: torch.Tensor, cu_seqlens: torch.Tensor, *, state_cache: Optional[torch.Tensor] = None,
        block_table: Optional[torch.Tensor] = None, prefix_lens: Optional[torch.Tensor] = None,
        block_size: int = 64, init_state_blocks: Optional[torch.Tensor] = None,
        cache_indices: Optional[torch.Tensor] = None, seq_idx: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return sconv_prefill_triton(
            x, self.w_lag, cu_seqlens, state_cache=state_cache, block_table=block_table, prefix_lens=prefix_lens,
            block_size=block_size, init_state_blocks=init_state_blocks, cache_indices=cache_indices,
            seq_idx=seq_idx, inv_scale=self.inv_scale, out=out,
        )

    def forward_prefill_residual_update(
        self, x: torch.Tensor, cu_seqlens: torch.Tensor, residual_dst: torch.Tensor, *,
        residual_src: Optional[torch.Tensor] = None, state_cache: Optional[torch.Tensor] = None,
        block_table: Optional[torch.Tensor] = None, prefix_lens: Optional[torch.Tensor] = None,
        block_size: int = 64, init_state_blocks: Optional[torch.Tensor] = None,
        cache_indices: Optional[torch.Tensor] = None, seq_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return sconv_prefill_triton(
            x, self.w_lag, cu_seqlens, state_cache=state_cache, block_table=block_table, prefix_lens=prefix_lens,
            block_size=block_size, init_state_blocks=init_state_blocks, cache_indices=cache_indices,
            seq_idx=seq_idx, inv_scale=self.inv_scale, residual_dst=residual_dst, residual_src=residual_src,
        )

    def forward_decode(
        self, x: torch.Tensor, state_cache: torch.Tensor, *, block_table: Optional[torch.Tensor] = None,
        past_lens: Optional[torch.Tensor] = None, block_size: int = 64, cache_indices: Optional[torch.Tensor] = None,
        has_initial_state: Optional[torch.Tensor] = None, update_state: bool = True,
        intermediate_states_out: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return sconv_decode_triton(
            x, self.w_lag, state_cache, block_table=block_table, past_lens=past_lens, block_size=block_size,
            cache_indices=cache_indices, has_initial_state=has_initial_state, inv_scale=self.inv_scale,
            update_state=update_state, intermediate_states_out=intermediate_states_out, out=out,
        )

    def forward_decode_residual_update(
        self, mlp_out: torch.Tensor, state_cache: torch.Tensor, residual_dst: torch.Tensor, *,
        residual_src: Optional[torch.Tensor] = None, attn_out: Optional[torch.Tensor] = None,
        block_table: Optional[torch.Tensor] = None, past_lens: Optional[torch.Tensor] = None,
        block_size: int = 64, cache_indices: Optional[torch.Tensor] = None,
        has_initial_state: Optional[torch.Tensor] = None, update_state: bool = True,
        intermediate_states_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mlp_out.ndim == 3 and attn_out is None:
            return sconv_decode_triton(
                mlp_out, self.w_lag, state_cache, block_table=block_table, past_lens=past_lens, block_size=block_size,
                cache_indices=cache_indices, has_initial_state=has_initial_state, inv_scale=self.inv_scale,
                update_state=update_state, intermediate_states_out=intermediate_states_out,
                residual_dst=residual_dst, residual_src=residual_src,
            )
        return post_mlp_sconv_residual_update(
            mlp_out, self.w_lag, state_cache, residual_dst, residual_src=residual_src, attn_out=attn_out,
            block_table=block_table, past_lens=past_lens, block_size=block_size, cache_indices=cache_indices,
            has_initial_state=has_initial_state, inv_scale=self.inv_scale, update_state=update_state,
        )


class Inkling2DynamicShortConvolution(nn.Module):
    def __init__(self, hidden_size: int, input_size: int, num_kv_heads: int,
                 kernel_size: int = SCONV_KERNEL_SIZE, proj_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        assert kernel_size == SCONV_KERNEL_SIZE and hidden_size % num_kv_heads == 0
        self.hidden_size, self.input_size, self.num_kv_heads = hidden_size, input_size, num_kv_heads
        self.head_dim, self.kernel_size, self.inv_scale = hidden_size // num_kv_heads, kernel_size, DYNAMIC_INV_SCALE
        self.static_weight = nn.Parameter(torch.zeros(kernel_size, hidden_size, dtype=torch.float32))
        self.weight_proj = nn.Parameter(torch.empty(num_kv_heads * kernel_size, input_size, dtype=proj_dtype))
        self.register_buffer("w_lag", torch.zeros(hidden_size, kernel_size, dtype=torch.float32), persistent=False)

    def unwrap_dynamic(self) -> "Inkling2DynamicShortConvolution":
        return self

    def prepare_weights(self) -> None:
        self.w_lag.copy_(convert_dynamic_static_weight(self.static_weight.data))

    def load_checkpoint_weights(self, static_w: torch.Tensor, weight_proj: torch.Tensor) -> None:
        self.static_weight.data.copy_(static_w.to(dtype=self.static_weight.dtype, device=self.static_weight.device))
        self.weight_proj.data.copy_(weight_proj.to(dtype=self.weight_proj.dtype, device=self.weight_proj.device))
        self.prepare_weights()

    def project_dynamic_weights(self, dyn_input: torch.Tensor, *, out_dtype: Optional[torch.dtype] = torch.float32) -> torch.Tensor:
        if dyn_input.dtype != self.weight_proj.dtype:
            dyn_input = dyn_input.to(self.weight_proj.dtype)
        proj = F.linear(dyn_input, self.weight_proj)
        if out_dtype is not None and proj.dtype != out_dtype:
            proj = proj.to(out_dtype)
        return proj.view(*dyn_input.shape[:-1], self.num_kv_heads, self.kernel_size)

    def forward_prefill(
        self, x: torch.Tensor, dyn_input: torch.Tensor, cu_seqlens: torch.Tensor, *,
        state_cache: Optional[torch.Tensor] = None, block_table: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None, block_size: int = 64,
        init_state_blocks: Optional[torch.Tensor] = None, cache_indices: Optional[torch.Tensor] = None,
        seq_idx: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None, dyn_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if dyn_w is None:
            dyn_w = self.project_dynamic_weights(dyn_input, out_dtype=None)
        return sconv_prefill_triton(
            x, self.w_lag, cu_seqlens, dyn_w=dyn_w, state_cache=state_cache, block_table=block_table,
            prefix_lens=prefix_lens, block_size=block_size, init_state_blocks=init_state_blocks,
            cache_indices=cache_indices, seq_idx=seq_idx, inv_scale=self.inv_scale, out=out,
        )

    def forward_decode(
        self, x: torch.Tensor, dyn_input: torch.Tensor, state_cache: torch.Tensor, *,
        block_table: Optional[torch.Tensor] = None, past_lens: Optional[torch.Tensor] = None,
        block_size: int = 64, cache_indices: Optional[torch.Tensor] = None,
        has_initial_state: Optional[torch.Tensor] = None, update_state: bool = True,
        intermediate_states_out: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
        dyn_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if dyn_w is None:
            dyn_w = self.project_dynamic_weights(dyn_input, out_dtype=None)
        return sconv_decode_triton(
            x, self.w_lag, state_cache, dyn_w=dyn_w, block_table=block_table, past_lens=past_lens,
            block_size=block_size, cache_indices=cache_indices, has_initial_state=has_initial_state,
            inv_scale=self.inv_scale, update_state=update_state,
            intermediate_states_out=intermediate_states_out, out=out,
        )


__all__ = [
    "DYNAMIC_INV_SCALE", "PAD_SLOT_ID", "SCONV_KERNEL_SIZE", "SCONV_STATE_LEN", "STATIC_INV_SCALE",
    "Inkling2DynamicShortConvolution", "Inkling2ShortConvolution", "LayerSconvStates",
    "convert_dynamic_static_weight", "convert_static_conv_weight", "post_mlp_sconv_residual_update",
    "prepare_sconv_prefill_seq_idx", "sconv_decode_triton", "sconv_prefill_triton", "slice_layer_sconv_states",
]
