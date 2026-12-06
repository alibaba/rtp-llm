"""Fused FP8 DeepGEMM Latent MoE for ERNIE-5.5 with EP + CUDA-Graph support.

Architecture & mathematical contract (moe.py:71-187):
  1. Split-feature router: ``(probs [T, k], top_indices [T, k])`` in FP32 / INT32.
  2. Merged input projection: ``[fc1_latent; shared_w1; shared_w3]`` ``[6144, 4096]``
     FP8 DeepGEMM on a single ``1x128`` UE8M0 quantization of ``x [T, 4096]``, split
     by zero-copy strided views into ``z [T, 2048]`` and ``shared_gate_up [T, 4096]``.
  3. Routed experts in native FP8 + packed UE8M0 ``int32`` scales (ZERO BF16 dequant):
     - ``w13 [E_local, 4096, 2048]``, ``w2 [E_local, 2048, 2048]``.
     - Prefill path: Triton histogram + 128-aligned contiguous permutation +
       ``m_grouped_fp8_gemm_nt_contiguous`` (``w13``) +
       ``fused_situ_glu_prob_fp8_quant_contiguous`` +
       ``m_grouped_fp8_gemm_nt_contiguous`` (``w2``) + Triton gather-sum combine.
     - Decode / CUDA-graph path: zero-sync, atomic-free deterministic Triton layout
       into ``[E_local, M_max, K]`` + ``masked_m [E_local]`` +
       ``m_grouped_fp8_gemm_nt_masked`` (``w13``) +
       ``fused_situ_glu_prob_fp8_quant_masked`` +
       ``m_grouped_fp8_gemm_nt_masked`` (``w2``) + Triton gather-sum combine.
  4. EP reduction BEFORE ``latent_norm``:
     ``latent_norm`` (moe.py:178) is a non-linear RMSNorm over the summed routed
     latent ``[T, 2048]`` BEFORE ``fc2_latent``.
     - In TP / replicated-token EP, ``routed [T, 2048]`` is ``all_reduce``d across
       ``ep_group`` (or ``routed_reduce_fn``) BEFORE ``latent_norm -> fc2_latent``.
     - In DP + EP, ``dp_ep_dispatcher`` (or caller-driven ``project_input_and_route``
       -> dispatch -> ``forward_routed_experts`` -> combine -> ``forward_post_routed``)
       combines partial expert latents back to each DP rank's tokens BEFORE
       ``latent_norm -> fc2_latent``.
  5. Fused ``latent_norm + FP8 quant`` + K-merged ``[fc2_latent, shared_w2]``
     ``[4096, 4096]`` FP8 DeepGEMM producing ``y [T, 4096]`` in one GEMM with zero
     intermediate copies or elementwise add kernels.
"""

import inspect
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    configure_deep_gemm_mk_alignment,
    fp8_gemm_nt,
    get_theoretical_mk_alignment_for_contiguous_layout,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
    m_grouped_fp8_fp4_gemm_nt_masked,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_masked,
    pack_ue8m0_kernel_launcher,
)
from rtp_llm.models_py.kernels.cuda.quant_layouts import (
    FP4_BLOCK,
    prepare_fp4_weight_scale_for_deepgemm,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.nvfp4_moe import (
    ErnieNvfp4RoutedMoERunner,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.router_ops import (
    ErnieFusedSplitFeatureRouter,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_contiguous_fp8_scale,
    allocate_masked_fp8_scale,
    fp8_group_quant_1x128,
    fused_rmsnorm_fp8_quant_1x128,
    fused_situ_glu_fp8_quant,
    fused_situ_glu_prob_fp8_quant_contiguous,
    fused_situ_glu_prob_fp8_quant_masked,
)
from rtp_llm.models_py.utils.arch import is_sm12x
from rtp_llm.utils.model_weight import W

try:
    from rtp_llm.ops.compute_ops import (
        ernie55_ensure_situ_lut_g as _CPP_ENSURE_SITU_LUT,
    )
    from rtp_llm.ops.compute_ops import (
        ernie55_moe_gather_sum_routed as _CPP_GATHER_SUM_ROUTED,
    )
    from rtp_llm.ops.compute_ops import (
        ernie55_moe_prefill_count_and_offset as _CPP_PREFILL_COUNT_AND_OFFSET,
    )
    from rtp_llm.ops.compute_ops import (
        ernie55_moe_prefill_scatter_tokens as _CPP_PREFILL_SCATTER_TOKENS,
    )
except Exception:
    _CPP_ENSURE_SITU_LUT = None
    _CPP_GATHER_SUM_ROUTED = None
    _CPP_PREFILL_COUNT_AND_OFFSET = None
    _CPP_PREFILL_SCATTER_TOKENS = None

_FP8_DTYPE = torch.float8_e4m3fn
_BLOCK_SIZE = 128
_EXPERT_ALIGN = 128
_UE8M0_ONE_PACKED = 0x7F7F7F7F

_DG_PSUM_CHECKED = False
_DG_PSUM_FN: Optional[Callable[..., Any]] = None
_DG_FP8_FP4_PSUM_CHECKED = False
_DG_FP8_FP4_PSUM_FN: Optional[Callable[..., Any]] = None
_DG_DIRECT_FP8_MASKED_CHECKED = False
_DG_DIRECT_FP8_MASKED_FN: Optional[Callable[..., Any]] = None
_DEVICE_ARCH_MEM_CACHE: Dict[int, Tuple[int, int]] = {}
_ERNIE_MEGA_MOE_JIT_WARMED_KEYS: set[tuple] = set()


def _callable_supports_psum_layout(
    fn: Optional[Callable[..., Any]],
    device: Optional[torch.device] = None,
    *,
    is_mxfp4: bool = False,
) -> bool:
    """Explicitly check PSUM keyword capability without inspecting ``__doc__``."""
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = None
    if params is not None:
        return "use_psum_layout" in params and "expected_m_for_psum_layout" in params
    probe_dev = device
    if probe_dev is None:
        if not torch.cuda.is_available():
            return False
        probe_dev = torch.device("cuda", torch.cuda.current_device())
    if probe_dev.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return False
    try:
        a_fp8 = torch.empty((0, _BLOCK_SIZE), device=probe_dev, dtype=_FP8_DTYPE)
        a_sf = torch.empty((0, 1), device=probe_dev, dtype=torch.int32)
        b_w = torch.empty(
            (1, _BLOCK_SIZE, _BLOCK_SIZE // 2 if is_mxfp4 else _BLOCK_SIZE),
            device=probe_dev,
            dtype=torch.int8 if is_mxfp4 else _FP8_DTYPE,
        )
        b_sf = torch.empty((1, 1, 1), device=probe_dev, dtype=torch.int32)
        d_out = torch.empty((0, _BLOCK_SIZE), device=probe_dev, dtype=torch.bfloat16)
        layout = torch.empty((1,), device=probe_dev, dtype=torch.int32)
        fn(
            (a_fp8, a_sf),
            (b_w, b_sf),
            d_out,
            layout,
            use_psum_layout=True,
            expected_m_for_psum_layout=1,
        )
        return True
    except Exception:
        return False


def _get_deepgemm_psum_grouped_fn(
    device: Optional[torch.device] = None,
) -> Optional[Callable[..., Any]]:
    """Return ``deep_gemm.m_grouped_fp8_gemm_nt_contiguous`` when PSUM layout is supported."""
    global _DG_PSUM_CHECKED, _DG_PSUM_FN
    if not _DG_PSUM_CHECKED:
        try:
            from deep_gemm import m_grouped_fp8_gemm_nt_contiguous as fn
        except (ImportError, AttributeError):
            _DG_PSUM_CHECKED = True
            _DG_PSUM_FN = None
            return None
        if (
            device is not None
            and device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            return None
        _DG_PSUM_CHECKED = True
        _DG_PSUM_FN = (
            fn if _callable_supports_psum_layout(fn, device, is_mxfp4=False) else None
        )
    return _DG_PSUM_FN


def _get_deepgemm_fp8_fp4_psum_grouped_fn(
    device: Optional[torch.device] = None,
) -> Optional[Callable[..., Any]]:
    """Return ``m_grouped_fp8_fp4_gemm_nt_contiguous`` when PSUM layout is supported."""
    global _DG_FP8_FP4_PSUM_CHECKED, _DG_FP8_FP4_PSUM_FN
    if not _DG_FP8_FP4_PSUM_CHECKED:
        try:
            import deep_gemm as _dg

            raw_fn = _dg.m_grouped_fp8_fp4_gemm_nt_contiguous
        except (ImportError, AttributeError):
            _DG_FP8_FP4_PSUM_CHECKED = True
            _DG_FP8_FP4_PSUM_FN = None
            return None
        if (
            device is not None
            and device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            return None
        _DG_FP8_FP4_PSUM_CHECKED = True
        ok = _callable_supports_psum_layout(
            m_grouped_fp8_fp4_gemm_nt_contiguous, device, is_mxfp4=True
        ) and _callable_supports_psum_layout(raw_fn, device, is_mxfp4=True)
        _DG_FP8_FP4_PSUM_FN = m_grouped_fp8_fp4_gemm_nt_contiguous if ok else None
    return _DG_FP8_FP4_PSUM_FN


def _get_deepgemm_direct_fp8_masked_fn() -> Optional[Callable[..., Any]]:
    """Return direct ``deep_gemm.m_grouped_fp8_gemm_nt_masked`` for prepacked scales."""
    global _DG_DIRECT_FP8_MASKED_CHECKED, _DG_DIRECT_FP8_MASKED_FN
    if not _DG_DIRECT_FP8_MASKED_CHECKED:
        _DG_DIRECT_FP8_MASKED_CHECKED = True
        try:
            import deep_gemm as _dg

            fn = _dg.m_grouped_fp8_gemm_nt_masked
            _DG_DIRECT_FP8_MASKED_FN = fn if callable(fn) else None
        except (ImportError, AttributeError):
            _DG_DIRECT_FP8_MASKED_FN = None
    return _DG_DIRECT_FP8_MASKED_FN


def _get_device_arch_and_mem(device: torch.device) -> Tuple[int, int]:
    dev_idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    if dev_idx not in _DEVICE_ARCH_MEM_CACHE:
        props = torch.cuda.get_device_properties(dev_idx)
        _DEVICE_ARCH_MEM_CACHE[dev_idx] = (int(props.major), int(props.total_memory))
    return _DEVICE_ARCH_MEM_CACHE[dev_idx]


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _ceil_align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


def _pad_rows_fp8(tensor: torch.Tensor, padded_rows: int, dim: int) -> torch.Tensor:
    cur_rows = int(tensor.shape[dim])
    if padded_rows == cur_rows:
        return tensor
    assert padded_rows > cur_rows
    out_shape = list(tensor.shape)
    out_shape[dim] = padded_rows
    out_u8 = torch.zeros(out_shape, dtype=torch.uint8, device=tensor.device)
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(0, cur_rows)
    out_u8[tuple(slices)].copy_(tensor.view(torch.uint8))
    return out_u8.view(_FP8_DTYPE)


def _concat_fp8(tensors: list[torch.Tensor], dim: int) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0].contiguous()
    u8 = torch.cat([t.view(torch.uint8) for t in tensors], dim=dim).contiguous()
    return u8.view(_FP8_DTYPE)


def _pack_weight_scale_for_deepgemm(
    scale: torch.Tensor,
    mn_size: int,
    k_size: int,
    use_ue8m0: bool,
) -> torch.Tensor:
    """Pack 2D ``[ceil(N/128), ceil(K/128)]`` or 3D ``[E, ceil(N/128), ceil(K/128)]`` scales."""
    if not use_ue8m0:
        return scale.to(torch.float32).contiguous()

    expected_k_packed = _ceil_div(k_size, 512)
    aligned_mn = _ceil_align(mn_size, 4)

    if scale.dtype == torch.int32:
        if scale.dim() == 2:
            assert scale.shape == (mn_size, expected_k_packed)
            if scale.stride(0) == 1 and scale.stride(1) == aligned_mn:
                return scale
            storage = torch.empty(
                (expected_k_packed, aligned_mn), device=scale.device, dtype=torch.int32
            )
            view = storage.transpose(0, 1)[:mn_size, :]
            view.copy_(scale)
            return view
        assert scale.dim() == 3 and scale.shape[1:] == (mn_size, expected_k_packed)
        if (
            scale.stride(1) == 1
            and scale.stride(2) == aligned_mn
            and scale.stride(0) == expected_k_packed * aligned_mn
        ):
            return scale
        storage = torch.empty(
            (scale.shape[0], expected_k_packed, aligned_mn),
            device=scale.device,
            dtype=torch.int32,
        )
        view = storage.transpose(1, 2)[:, :mn_size, :]
        view.copy_(scale)
        return view

    sf = scale.to(torch.float32)
    sf = torch.exp2(torch.ceil(torch.log2(sf.abs().clamp_min(1e-30)))).contiguous()
    expected_mn_blk = _ceil_div(mn_size, _BLOCK_SIZE)
    expected_k_blk = _ceil_div(k_size, _BLOCK_SIZE)
    assert sf.shape[-2:] == (
        expected_mn_blk,
        expected_k_blk,
    ), f"scale shape {tuple(sf.shape)} does not match {(mn_size, k_size)}"
    packed = pack_ue8m0_kernel_launcher(sf, gran_mn=_BLOCK_SIZE)
    if packed.shape[-2] == mn_size:
        return packed
    if packed.dim() == 2:
        storage = torch.empty(
            (expected_k_packed, aligned_mn), device=scale.device, dtype=torch.int32
        )
        view = storage.transpose(0, 1)[:mn_size, :]
        view.copy_(packed[:mn_size, :])
        return view
    storage = torch.empty(
        (packed.shape[0], expected_k_packed, aligned_mn),
        device=scale.device,
        dtype=torch.int32,
    )
    view = storage.transpose(1, 2)[:, :mn_size, :]
    view.copy_(packed[:, :mn_size, :])
    return view


@triton.jit(
    do_not_specialize=[
        "expert_start_id",
        "num_local_experts",
        "total_entries",
    ]
)
def _prefill_count_and_offset_kernel(
    topk_ids_ptr,
    local_ids_ptr,
    slot_intra_off_ptr,
    expert_counts_ptr,
    expert_start_id,
    num_local_experts,
    total_entries,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_entries
    gid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
    lid = gid - expert_start_id
    valid = mask & (gid >= 0) & (lid >= 0) & (lid < num_local_experts)
    out_lid = tl.where(valid, lid, -1)
    tl.store(local_ids_ptr + offs, out_lid, mask=mask)
    intra_off = tl.atomic_add(expert_counts_ptr + out_lid, 1, mask=valid)
    tl.store(slot_intra_off_ptr + offs, tl.where(valid, intra_off, -1), mask=mask)


@triton.jit(do_not_specialize=["num_local_experts"])
def _prefill_expert_layout_kernel(
    expert_counts_acc_ptr,
    expert_counts_out_ptr,
    expert_starts_ptr,
    expert_padded_ptr,
    expert_ends_ptr,
    total_padded_ptr,
    num_local_experts,
    ALIGN_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_local_experts
    cnt = tl.load(expert_counts_acc_ptr + offs_e, mask=mask_e, other=0).to(tl.int32)
    tl.store(expert_counts_acc_ptr + offs_e, 0, mask=mask_e)
    tl.store(expert_counts_out_ptr + offs_e, cnt, mask=mask_e)
    padded = ((cnt + ALIGN_M - 1) // ALIGN_M) * ALIGN_M
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    tl.store(expert_starts_ptr + offs_e, starts, mask=mask_e)
    tl.store(expert_padded_ptr + offs_e, padded, mask=mask_e)
    tl.store(expert_ends_ptr + offs_e, ends, mask=mask_e)
    total_m = tl.sum(padded, axis=0)
    tl.store(total_padded_ptr, total_m)


@triton.jit(do_not_specialize=["m_buf", "num_local_experts", "stride_s_k"])
def _prefill_init_m_indices_and_pad_kernel(
    expert_counts_ptr,
    expert_starts_ptr,
    expert_padded_ptr,
    total_padded_ptr,
    m_indices_ptr,
    perm_probs_ptr,
    perm_z_fp8_ptr,
    perm_z_scale_ptr,
    m_buf,
    num_local_experts,
    stride_z_m,
    stride_s_m,
    stride_s_k,
    hidden_k,
    scale_k,
    SCALE_UE8M0: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_TAIL_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SK: tl.constexpr,
    WRITE_M_INDICES: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int32)
    if WRITE_M_INDICES:
        if pid >= num_local_experts:
            tail_pid = (pid - num_local_experts).to(tl.int64)
            offs_tail = tail_pid * BLOCK_TAIL_M + tl.arange(0, BLOCK_TAIL_M).to(
                tl.int64
            )
            valid_m = tl.load(total_padded_ptr).to(tl.int64)
            mask_tail = (offs_tail >= valid_m) & (offs_tail < m_buf)
            tl.store(m_indices_ptr + offs_tail, -1, mask=mask_tail)
            return
    elif pid >= num_local_experts:
        return

    e = pid
    padded = tl.load(expert_padded_ptr + e).to(tl.int32)
    if padded == 0:
        return

    cnt = tl.load(expert_counts_ptr + e).to(tl.int32)
    start = tl.load(expert_starts_ptr + e).to(tl.int64)

    if WRITE_M_INDICES:
        offs_m = tl.arange(0, BLOCK_M)
        for m_off in range(0, padded, BLOCK_M):
            cur = m_off + offs_m
            tl.store(m_indices_ptr + start + cur, e, mask=cur < padded)

    # Initialize only the (< 128) alignment tail rows [cnt, padded) to safe zeros.
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < hidden_k
    offs_sk = tl.arange(0, BLOCK_SK)
    mask_sk = offs_sk < scale_k
    zero_fp8 = tl.zeros([BLOCK_K], dtype=tl.float32).to(perm_z_fp8_ptr.dtype.element_ty)

    stride_z_m_i64 = tl.cast(stride_z_m, tl.int64)
    stride_s_m_i64 = tl.cast(stride_s_m, tl.int64)
    stride_s_k_i64 = tl.cast(stride_s_k, tl.int64)

    for r in range(cnt, padded):
        row = start + tl.cast(r, tl.int64)
        tl.store(perm_probs_ptr + row, 0.0)
        tl.store(
            perm_z_fp8_ptr + row * stride_z_m_i64 + offs_k,
            zero_fp8,
            mask=mask_k,
        )
        if SCALE_UE8M0:
            tl.store(
                perm_z_scale_ptr + row * stride_s_m_i64 + offs_sk * stride_s_k_i64,
                0x7F7F7F7F,
                mask=mask_sk,
            )
        else:
            tl.store(
                perm_z_scale_ptr + row * stride_s_m_i64 + offs_sk * stride_s_k_i64,
                1.0,
                mask=mask_sk,
            )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_si_m",
        "stride_si_k",
        "stride_p_t",
        "stride_id_t",
        "stride_so_m",
        "stride_so_k",
        "num_local_experts",
    ]
)
def _prefill_scatter_tokens_kernel(
    z_fp8_ptr,
    z_scale_ptr,
    probs_ptr,
    local_ids_ptr,
    slot_intra_off_ptr,
    expert_starts_ptr,
    perm_z_fp8_ptr,
    perm_z_scale_ptr,
    perm_probs_ptr,
    slot_row_idx_ptr,
    num_tokens,
    stride_zi_m,
    stride_si_m,
    stride_si_k,
    stride_p_t,
    stride_id_t,
    stride_zo_m,
    stride_so_m,
    stride_so_k,
    num_local_experts,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    HIDDEN_K: tl.constexpr,
    HIDDEN_K_PAD: tl.constexpr,
    SCALE_K: tl.constexpr,
    SCALE_K_PAD: tl.constexpr,
):
    pid_t = tl.program_id(0)
    step_t = tl.num_programs(0)

    offs_k = tl.arange(0, HIDDEN_K_PAD)
    mask_k = offs_k < HIDDEN_K
    offs_sk = tl.arange(0, SCALE_K_PAD)
    mask_sk = offs_sk < SCALE_K
    offs_tk = tl.arange(0, TOPK_PAD)
    mask_tk = offs_tk < TOPK

    stride_zi_m_i64 = tl.cast(stride_zi_m, tl.int64)
    stride_si_m_i64 = tl.cast(stride_si_m, tl.int64)
    stride_si_k_i64 = tl.cast(stride_si_k, tl.int64)
    stride_p_t_i64 = tl.cast(stride_p_t, tl.int64)
    stride_id_t_i64 = tl.cast(stride_id_t, tl.int64)
    stride_zo_m_i64 = tl.cast(stride_zo_m, tl.int64)
    stride_so_m_i64 = tl.cast(stride_so_m, tl.int64)
    stride_so_k_i64 = tl.cast(stride_so_k, tl.int64)

    for t_i32 in range(pid_t, num_tokens, step_t):
        t = tl.cast(t_i32, tl.int64)
        lids = tl.load(
            local_ids_ptr + t * stride_id_t_i64 + offs_tk, mask=mask_tk, other=-1
        ).to(tl.int32)
        is_local = mask_tk & (lids >= 0) & (lids < num_local_experts)
        safe_lids = tl.where(is_local, lids, 0)
        estarts = tl.load(expert_starts_ptr + safe_lids, mask=is_local, other=0).to(
            tl.int32
        )
        intras = tl.load(
            slot_intra_off_ptr + t * stride_id_t_i64 + offs_tk, mask=mask_tk, other=0
        ).to(tl.int32)
        dsts = tl.where(is_local, estarts + intras, -1)
        tl.store(slot_row_idx_ptr + t * stride_id_t_i64 + offs_tk, dsts, mask=mask_tk)

        if tl.max(is_local.to(tl.int32), axis=0) != 0:
            z_val = tl.load(
                z_fp8_ptr + t * stride_zi_m_i64 + offs_k,
                mask=mask_k,
                eviction_policy="evict_first",
            )
            s_val = tl.load(
                z_scale_ptr + t * stride_si_m_i64 + offs_sk * stride_si_k_i64,
                mask=mask_sk,
                eviction_policy="evict_first",
            )
            probs_v = tl.load(
                probs_ptr + t * stride_p_t_i64 + offs_tk, mask=mask_tk, other=0.0
            ).to(tl.float32)
            for j in tl.static_range(TOPK):
                slot_sel = offs_tk == j
                dst_i32 = tl.sum(tl.where(slot_sel, dsts, 0), axis=0)
                if dst_i32 >= 0:
                    dst = tl.cast(dst_i32, tl.int64)
                    prob = tl.sum(tl.where(slot_sel, probs_v, 0.0), axis=0)
                    tl.store(perm_probs_ptr + dst, prob)
                    tl.store(
                        perm_z_fp8_ptr + dst * stride_zo_m_i64 + offs_k,
                        z_val,
                        mask=mask_k,
                    )
                    tl.store(
                        perm_z_scale_ptr
                        + dst * stride_so_m_i64
                        + offs_sk * stride_so_k_i64,
                        s_val,
                        mask=mask_sk,
                    )


@triton.jit(
    do_not_specialize=[
        "expert_start_id",
        "num_local_experts",
        "max_m",
        "total_entries",
    ]
)
def _decode_deterministic_layout_kernel(
    topk_ids_ptr,
    masked_m_ptr,
    slot_row_idx_ptr,
    expert_start_id,
    num_local_experts,
    max_m,
    total_entries,
    CHUNK_TK: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int32)
    running_count: tl.int32 = 0

    for base in range(0, total_entries, CHUNK_TK):
        offs = base + tl.arange(0, CHUNK_TK)
        in_bounds = offs < total_entries
        gid = tl.load(topk_ids_ptr + offs, mask=in_bounds, other=-1).to(tl.int32)
        lid = gid - expert_start_id
        if e == 0:
            non_local = in_bounds & ((gid < 0) | (lid < 0) | (lid >= num_local_experts))
            tl.store(slot_row_idx_ptr + offs, -1, mask=non_local)

        is_match = in_bounds & (gid >= 0) & (lid == e)
        match_i32 = is_match.to(tl.int32)
        prefix = running_count + tl.cumsum(match_i32, axis=0) - match_i32
        running_count = running_count + tl.sum(match_i32, axis=0)

        dst = tl.where(prefix < max_m, e * max_m + prefix, -1)
        tl.store(slot_row_idx_ptr + offs, dst, mask=is_match)

    tl.store(masked_m_ptr + e, tl.minimum(running_count, max_m))


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_m",
        "stride_si_m",
        "stride_si_k",
        "stride_p_t",
        "stride_idx_t",
        "stride_so_e",
        "stride_so_m",
        "stride_so_k",
        "stride_po_e",
        "stride_po_m",
    ]
)
def _decode_scatter_tokens_kernel(
    z_fp8_ptr,
    z_scale_ptr,
    probs_ptr,
    slot_row_idx_ptr,
    masked_z_fp8_ptr,
    masked_z_scale_ptr,
    probs_masked_ptr,
    num_tokens,
    max_m,
    stride_zi_m,
    stride_si_m,
    stride_si_k,
    stride_p_t,
    stride_idx_t,
    stride_zo_e,
    stride_zo_m,
    stride_so_e,
    stride_so_m,
    stride_so_k,
    stride_po_e,
    stride_po_m,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    HIDDEN_K: tl.constexpr,
    HIDDEN_K_PAD: tl.constexpr,
    SCALE_K: tl.constexpr,
    SCALE_K_PAD: tl.constexpr,
):
    pid_t = tl.program_id(0)
    step_t = tl.num_programs(0)

    offs_k = tl.arange(0, HIDDEN_K_PAD)
    mask_k = offs_k < HIDDEN_K
    offs_sk = tl.arange(0, SCALE_K_PAD)
    mask_sk = offs_sk < SCALE_K
    offs_tk = tl.arange(0, TOPK_PAD)
    mask_tk = offs_tk < TOPK

    stride_zi_m_i64 = tl.cast(stride_zi_m, tl.int64)
    stride_si_m_i64 = tl.cast(stride_si_m, tl.int64)
    stride_si_k_i64 = tl.cast(stride_si_k, tl.int64)
    stride_p_t_i64 = tl.cast(stride_p_t, tl.int64)
    stride_idx_t_i64 = tl.cast(stride_idx_t, tl.int64)
    stride_zo_e_i64 = tl.cast(stride_zo_e, tl.int64)
    stride_zo_m_i64 = tl.cast(stride_zo_m, tl.int64)
    stride_so_e_i64 = tl.cast(stride_so_e, tl.int64)
    stride_so_m_i64 = tl.cast(stride_so_m, tl.int64)
    stride_so_k_i64 = tl.cast(stride_so_k, tl.int64)
    stride_po_e_i64 = tl.cast(stride_po_e, tl.int64)
    stride_po_m_i64 = tl.cast(stride_po_m, tl.int64)

    for t_i32 in range(pid_t, num_tokens, step_t):
        t = tl.cast(t_i32, tl.int64)
        flat_dsts = tl.load(
            slot_row_idx_ptr + t * stride_idx_t_i64 + offs_tk, mask=mask_tk, other=-1
        ).to(tl.int32)
        if tl.max((mask_tk & (flat_dsts >= 0)).to(tl.int32), axis=0) != 0:
            z_val = tl.load(z_fp8_ptr + t * stride_zi_m_i64 + offs_k, mask=mask_k)
            s_val = tl.load(
                z_scale_ptr + t * stride_si_m_i64 + offs_sk * stride_si_k_i64,
                mask=mask_sk,
            )
            probs_v = tl.load(
                probs_ptr + t * stride_p_t_i64 + offs_tk, mask=mask_tk, other=0.0
            ).to(tl.float32)
            for j in tl.static_range(TOPK):
                slot_sel = offs_tk == j
                flat_dst = tl.sum(tl.where(slot_sel, flat_dsts, 0), axis=0)
                if flat_dst >= 0:
                    e = tl.cast(flat_dst // max_m, tl.int64)
                    m = tl.cast(flat_dst % max_m, tl.int64)
                    prob = tl.sum(tl.where(slot_sel, probs_v, 0.0), axis=0)
                    tl.store(
                        probs_masked_ptr + e * stride_po_e_i64 + m * stride_po_m_i64,
                        prob,
                    )
                    tl.store(
                        masked_z_fp8_ptr
                        + e * stride_zo_e_i64
                        + m * stride_zo_m_i64
                        + offs_k,
                        z_val,
                        mask=mask_k,
                    )
                    tl.store(
                        masked_z_scale_ptr
                        + e * stride_so_e_i64
                        + m * stride_so_m_i64
                        + offs_sk * stride_so_k_i64,
                        s_val,
                        mask=mask_sk,
                    )


@triton.jit(do_not_specialize=["num_tokens", "total_down_rows", "stride_idx_t"])
def _gather_sum_routed_kernel(
    down_out_ptr,
    slot_row_idx_ptr,
    routed_out_ptr,
    num_tokens,
    total_down_rows,
    stride_d_m,
    stride_idx_t,
    stride_r_t,
    latent_dim,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    step_t = tl.num_programs(0)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < latent_dim
    offs_tk = tl.arange(0, TOPK_PAD)
    mask_tk = offs_tk < TOPK

    stride_d_m_i64 = tl.cast(stride_d_m, tl.int64)
    stride_idx_t_i64 = tl.cast(stride_idx_t, tl.int64)
    stride_r_t_i64 = tl.cast(stride_r_t, tl.int64)

    for t_i32 in range(pid_t, num_tokens, step_t):
        t = tl.cast(t_i32, tl.int64)
        src_rows = tl.load(
            slot_row_idx_ptr + t * stride_idx_t_i64 + offs_tk, mask=mask_tk, other=-1
        ).to(tl.int32)
        valid_slots = mask_tk & (src_rows >= 0) & (src_rows < total_down_rows)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        if tl.max(valid_slots.to(tl.int32), axis=0) != 0:
            for j in tl.static_range(TOPK):
                slot_sel = offs_tk == j
                src_row = tl.sum(tl.where(slot_sel, src_rows, 0), axis=0)
                if src_row >= 0 and src_row < total_down_rows:
                    val = tl.load(
                        down_out_ptr
                        + tl.cast(src_row, tl.int64) * stride_d_m_i64
                        + offs_d,
                        mask=mask_d,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc = acc + val
        tl.store(
            routed_out_ptr + t * stride_r_t_i64 + offs_d,
            acc.to(routed_out_ptr.dtype.element_ty),
            mask=mask_d,
        )


@triton.jit(do_not_specialize=["hidden_dim"])
def _add_inplace_2d_kernel(
    y_ptr,
    add_ptr,
    stride_y_m,
    stride_a_m,
    hidden_dim,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_dim
    y_row = y_ptr + m * tl.cast(stride_y_m, tl.int64)
    a_row = add_ptr + m * tl.cast(stride_a_m, tl.int64)
    yv = tl.load(y_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    av = tl.load(a_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    tl.store(y_row + offs_d, (yv + av).to(y_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(
    do_not_specialize=[
        "fill_val",
        "d0",
        "d1",
        "d2",
        "st0",
        "st1",
        "st2",
    ]
)
def _fill_strided_3d_kernel(
    dst_ptr,
    fill_val,
    d0,
    d1,
    d2,
    st0,
    st1,
    st2,
    BLOCK_D2: tl.constexpr,
):
    pid_01 = tl.program_id(0).to(tl.int64)
    pid_2 = tl.program_id(1).to(tl.int64)
    d1_i64 = tl.cast(d1, tl.int64)
    i0 = pid_01 // d1_i64
    i1 = pid_01 % d1_i64
    if i0 >= d0:
        return
    offs_2 = pid_2 * BLOCK_D2 + tl.arange(0, BLOCK_D2).to(tl.int64)
    mask_2 = offs_2 < d2
    ptr = (
        dst_ptr
        + i0 * tl.cast(st0, tl.int64)
        + i1 * tl.cast(st1, tl.int64)
        + offs_2 * tl.cast(st2, tl.int64)
    )
    val = tl.full((BLOCK_D2,), fill_val, dtype=dst_ptr.dtype.element_ty)
    tl.store(ptr, val, mask=mask_2)


def _triton_fill_(t: torch.Tensor, val: float | int) -> None:
    if t.numel() <= 0:
        return
    target = t.view(torch.uint8) if t.dtype == _FP8_DTYPE else t
    if target.dim() == 1:
        d0, d1, d2 = 1, 1, int(target.shape[0])
        st0, st1, st2 = 0, 0, int(target.stride(0))
    elif target.dim() == 2:
        d0, d1, d2 = 1, int(target.shape[0]), int(target.shape[1])
        st0, st1, st2 = 0, int(target.stride(0)), int(target.stride(1))
    elif target.dim() == 3:
        d0, d1, d2 = int(target.shape[0]), int(target.shape[1]), int(target.shape[2])
        st0, st1, st2 = (
            int(target.stride(0)),
            int(target.stride(1)),
            int(target.stride(2)),
        )
    else:
        raise ValueError(f"Unsupported dim {target.dim()} for _triton_fill_")
    block_d2 = 512
    _fill_strided_3d_kernel[(d0 * d1, triton.cdiv(d2, block_d2))](
        target,
        val,
        d0,
        d1,
        d2,
        st0,
        st1,
        st2,
        BLOCK_D2=block_d2,
        num_warps=4,
    )


@dataclass
class _DecodeMaskedWorkspace:
    max_m: int
    masked_z_fp8: torch.Tensor
    masked_z_scale: torch.Tensor
    probs_masked: torch.Tensor
    masked_m: torch.Tensor
    upgate_out: torch.Tensor
    down_in_fp8: torch.Tensor
    down_in_scale: torch.Tensor
    down_out: torch.Tensor
    down_out_2d: torch.Tensor
    slot_row_idx_1d: torch.Tensor
    stride_zo_e: int
    stride_zo_m: int
    stride_so_e: int
    stride_so_m: int
    stride_so_k: int
    stride_po_e: int
    stride_po_m: int
    captured_in_graph: bool = False


@dataclass
class _PrefillMetaBuffers:
    storage: torch.Tensor
    counts_acc: torch.Tensor
    expert_counts: torch.Tensor
    expert_starts: torch.Tensor
    expert_padded: torch.Tensor
    expert_ends: torch.Tensor
    total_padded_m: torch.Tensor


_DecodeWorkspaceKey = Tuple[torch.device, int, int, int, int, bool]
_SHARED_DECODE_WORKSPACES: Dict[_DecodeWorkspaceKey, _DecodeMaskedWorkspace] = {}
_RETAINED_CAPTURED_DECODE_WORKSPACES: List[_DecodeMaskedWorkspace] = []


class ErnieFusedLatentMoe(torch.nn.Module):
    """FP8 DeepGEMM Latent MoE for ERNIE-5.5 with EP and CUDA-Graph support."""

    def __init__(
        self,
        args: Any,
        layer_weights: Dict[str, torch.Tensor],
        ep_size: Optional[int] = None,
        ep_rank: Optional[int] = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        dp_ep_dispatcher: Optional[Any] = None,
        decode_threshold: int = 256,
        *,
        consume_weights: bool = False,
        use_mega_moe: bool = True,
        mega_moe_max_tokens_per_rank: Optional[int] = None,
        mega_moe_fast_math: bool = True,
        mega_moe_prefill_rebalance: bool = True,
    ):
        super().__init__()
        if not has_deep_gemm():
            raise RuntimeError("DeepGEMM is required for ErnieFusedLatentMoe")

        self.args = args
        self.ep_size = int(args.ep_size if ep_size is None else ep_size)
        self.ep_rank = int(args.ep_rank if ep_rank is None else ep_rank)
        try:
            self.dp_size = int(args.dp_size or 1)
        except AttributeError:
            self.dp_size = 1
        self.ep_group = ep_group
        self.dp_ep_dispatcher = dp_ep_dispatcher
        self.decode_threshold = int(decode_threshold)
        self.use_mega_moe = bool(use_mega_moe)
        self.mega_moe_max_tokens_per_rank = (
            max(int(mega_moe_max_tokens_per_rank), 1)
            if mega_moe_max_tokens_per_rank is not None
            else 8192
        )
        self.mega_moe_fast_math = bool(mega_moe_fast_math)
        # Water-filling EP input redistribution for eager prefill forwards
        # (see factory/fused_moe/utils/mega_moe/rebalance.py). Shape-gated at
        # runtime: only imbalanced input distributions engage the exchange.
        self.mega_moe_prefill_rebalance = bool(mega_moe_prefill_rebalance)
        self._mega_prefill_rebalancer: Optional[Any] = None
        if (
            self.ep_group is None
            and self.ep_size > 1
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(dist.group.WORLD) == self.ep_size
            and dist.get_rank(dist.group.WORLD) == self.ep_rank
        ):
            self.ep_group = dist.group.WORLD

        self.hidden_size = int(args.dim)
        self.latent_dim = int(args.moe_latent_size)
        self.moe_inter_dim = int(args.moe_inter_dim)
        self.latent_dim_padded = _ceil_align(self.latent_dim, _BLOCK_SIZE)
        self.moe_inter_dim_padded = _ceil_align(self.moe_inter_dim, _BLOCK_SIZE)
        self.num_experts_global = int(args.n_routed_experts)
        self.topk = int(args.n_activated_experts)
        self.norm_topk_prob = bool(args.norm_topk_prob)
        self.situ_beta = float(args.activation_situ_beta)
        self.situ_beta_lin = args.activation_situ_linear_beta
        self.norm_eps = float(args.norm_eps)
        self.has_shared = int(args.n_shared_experts) > 0

        if self.ep_size <= 0 or self.num_experts_global % self.ep_size != 0:
            raise ValueError(
                f"n_routed_experts={self.num_experts_global} must divide ep_size={self.ep_size}"
            )
        if not (0 <= self.ep_rank < self.ep_size):
            raise ValueError(f"ep_rank={self.ep_rank} out of [0, {self.ep_size})")

        self.num_experts_local = self.num_experts_global // self.ep_size
        self.expert_start_id = self.ep_rank * self.num_experts_local
        self.scale_ue8m0 = is_deep_gemm_e8m0_used()
        try:
            is_mutable_weights = callable(layer_weights.pop)
        except AttributeError:
            is_mutable_weights = False
        can_consume = bool(consume_weights and is_mutable_weights)

        self.router = ErnieFusedSplitFeatureRouter(
            layer_weights,
            topk=self.topk,
            topk_norm=self.norm_topk_prob,
            norm_eps=float(args.moe_norm_eps),
        )
        if can_consume:
            for k in (
                W.ernie_router_w,
                W.ernie_router_w1,
                W.ernie_router_bias,
                W.ernie_router_rho,
            ):
                layer_weights.pop(k, None)

        self._init_routed_expert_weights(layer_weights, consume_weights=can_consume)
        self._init_dense_projection_weights(layer_weights, consume_weights=can_consume)

        latent_norm_w = (
            layer_weights[W.ernie_moe_latent_norm]
            if W.ernie_moe_latent_norm in layer_weights
            else None
        )
        if latent_norm_w is not None:
            self.register_buffer(
                "latent_norm_weight", latent_norm_w.contiguous(), persistent=False
            )
        else:
            self.latent_norm_weight = None
        if can_consume:
            layer_weights.pop(W.ernie_moe_latent_norm, None)

        default_dev = self._routed_device
        if default_dev.type == "cuda" and default_dev.index is None:
            default_dev = torch.device("cuda", torch.cuda.current_device())
        self._default_device = default_dev
        self._default_decode_ws_key: _DecodeWorkspaceKey = (
            default_dev,
            self.num_experts_local,
            self.latent_dim,
            self.moe_inter_dim_padded,
            self.moe_inter_dim,
            self.scale_ue8m0,
        )
        self._expected_scale_dtype = torch.int32 if self.scale_ue8m0 else torch.float32
        self._latent_s_cols = (
            self.latent_dim // 512
            if self.scale_ue8m0
            else self.latent_dim // _BLOCK_SIZE
        )
        self._hidden_k_pad = triton.next_power_of_2(max(self.latent_dim, 16))
        latent_scale_k = (
            _ceil_div(_ceil_div(self.latent_dim, _BLOCK_SIZE), 4)
            if self.scale_ue8m0
            else _ceil_div(self.latent_dim, _BLOCK_SIZE)
        )
        self._latent_scale_k = latent_scale_k
        self._latent_scale_k_pad = triton.next_power_of_2(max(latent_scale_k, 4))
        self._scatter_warps = 4
        self._topk_pad = triton.next_power_of_2(max(self.topk, 4))
        self._combine_block_d = min(
            2048, triton.next_power_of_2(max(self.latent_dim, 16))
        )
        self._combine_grid_d = triton.cdiv(self.latent_dim, self._combine_block_d)
        self._combine_warps = 8 if self._combine_block_d >= 2048 else 4
        self._prefill_block_e = triton.next_power_of_2(max(self.num_experts_local, 16))
        self._prefill_layout_warps = 4 if self._prefill_block_e <= 512 else 8
        self._add_block_d = min(512, triton.next_power_of_2(max(self.hidden_size, 16)))
        self._add_grid_d = triton.cdiv(self.hidden_size, self._add_block_d)
        self._direct_fp8_masked_fn = (
            None
            if (self.is_mxfp4_routed or self.is_nvfp4_routed or self._mega_moe_enabled)
            else _get_deepgemm_direct_fp8_masked_fn()
        )
        if (
            default_dev.type == "cuda"
            and not self.is_sm120
            and not self._mega_moe_enabled
            and not self.is_nvfp4_routed
        ):
            if self.is_mxfp4_routed:
                _get_deepgemm_fp8_fp4_psum_grouped_fn(default_dev)
            else:
                _get_deepgemm_psum_grouped_fn(default_dev)
        self._decode_workspaces = _SHARED_DECODE_WORKSPACES
        self._prefill_meta_bufs: Dict[torch.device, _PrefillMetaBuffers] = {}
        init_meta = self._get_prefill_meta_bufs(default_dev)
        self._prefill_counts_acc: Dict[torch.device, torch.Tensor] = {
            default_dev: init_meta.counts_acc
        }

    @classmethod
    def from_layer_weights(
        cls,
        layer_weights: Any,
        args: Any,
        ep_size: Optional[int] = None,
        ep_rank: Optional[int] = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        dp_ep_dispatcher: Optional[Any] = None,
        decode_threshold: int = 256,
        *,
        consume_weights: bool = False,
        use_mega_moe: bool = True,
        mega_moe_max_tokens_per_rank: Optional[int] = None,
        mega_moe_fast_math: bool = True,
        mega_moe_prefill_rebalance: bool = True,
    ) -> "ErnieFusedLatentMoe":
        return cls(
            args,
            layer_weights,
            ep_size=ep_size,
            ep_rank=ep_rank,
            ep_group=ep_group,
            dp_ep_dispatcher=dp_ep_dispatcher,
            decode_threshold=decode_threshold,
            consume_weights=consume_weights,
            use_mega_moe=use_mega_moe,
            mega_moe_max_tokens_per_rank=mega_moe_max_tokens_per_rank,
            mega_moe_fast_math=mega_moe_fast_math,
            mega_moe_prefill_rebalance=mega_moe_prefill_rebalance,
        )

    def _slice_local_expert_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[0] == self.num_experts_local:
            return tensor
        if self.ep_size > 1 and tensor.shape[0] == self.num_experts_global:
            return tensor[
                self.expert_start_id : self.expert_start_id + self.num_experts_local
            ]
        raise ValueError(
            f"Unexpected expert dim {tensor.shape[0]} for E_local={self.num_experts_local}, "
            f"E_global={self.num_experts_global}"
        )

    @staticmethod
    def _pad_rows_mxfp4_weight(
        tensor: torch.Tensor, padded_rows: int, dim: int
    ) -> torch.Tensor:
        cur_rows = int(tensor.shape[dim])
        if padded_rows == cur_rows:
            return tensor
        out_shape = list(tensor.shape)
        out_shape[dim] = padded_rows
        out = torch.zeros(out_shape, dtype=tensor.dtype, device=tensor.device)
        slices = [slice(None)] * tensor.dim()
        slices[dim] = slice(0, cur_rows)
        out[tuple(slices)].copy_(tensor)
        return out

    @staticmethod
    def _pad_rows_mxfp4_scale(
        scale: torch.Tensor, padded_rows: int, dim: int
    ) -> torch.Tensor:
        cur_rows = int(scale.shape[dim])
        if padded_rows == cur_rows:
            return scale
        out_shape = list(scale.shape)
        out_shape[dim] = padded_rows
        if scale.dtype == torch.float8_e8m0fnu:
            out_u8 = torch.full(out_shape, 0x7F, dtype=torch.uint8, device=scale.device)
            slices = [slice(None)] * scale.dim()
            slices[dim] = slice(0, cur_rows)
            out_u8[tuple(slices)].copy_(scale.view(torch.uint8))
            return out_u8.view(torch.float8_e8m0fnu)
        out = torch.ones(out_shape, dtype=scale.dtype, device=scale.device)
        slices = [slice(None)] * scale.dim()
        slices[dim] = slice(0, cur_rows)
        out[tuple(slices)].copy_(scale)
        return out

    def _init_routed_expert_weights(
        self,
        layer_weights: Dict[str, torch.Tensor],
        *,
        consume_weights: bool = False,
    ) -> None:
        raw_w2 = layer_weights[W.ernie_routed_w2_w]
        w1 = self._slice_local_expert_tensor(layer_weights[W.ernie_routed_w1_w])
        w3 = self._slice_local_expert_tensor(layer_weights[W.ernie_routed_w3_w])
        w2 = self._slice_local_expert_tensor(raw_w2)

        is_nvfp4 = (w1.dtype == torch.uint8) or (W.ernie_routed_w1_s2 in layer_weights)
        is_mxfp4 = (not is_nvfp4) and (w1.dtype == torch.int8)
        if str(self.args.expert_weight_dtype or "") == "mxfp4" and not is_mxfp4:
            raise TypeError(
                f"Expected int8 MXFP4 expert weights, got {w1.dtype}, {w2.dtype}, {w3.dtype}"
            )
        self.is_nvfp4_routed = is_nvfp4
        self._nvfp4_runner: Optional[ErnieNvfp4RoutedMoERunner] = None
        self.is_mxfp4_routed = is_mxfp4
        self._routed_device = w1.device
        self.is_sm120 = bool(w1.is_cuda and is_sm12x(w1.device))

        w1_s = self._slice_local_expert_tensor(layer_weights[W.ernie_routed_w1_s])
        w3_s = self._slice_local_expert_tensor(layer_weights[W.ernie_routed_w3_s])
        w2_s = self._slice_local_expert_tensor(layer_weights[W.ernie_routed_w2_s])

        if is_nvfp4:
            if any(t.dtype != torch.uint8 for t in (w1, w2, w3)) or any(
                t.dtype != torch.float8_e4m3fn for t in (w1_s, w2_s, w3_s)
            ):
                raise TypeError(
                    "Expected uint8 weights and float8_e4m3fn scales for NVFP4"
                )
            self._nvfp4_runner = ErnieNvfp4RoutedMoERunner(
                w1=w1,
                w1_s=w1_s,
                w1_s2=self._slice_local_expert_tensor(
                    layer_weights[W.ernie_routed_w1_s2]
                ),
                w3=w3,
                w3_s=w3_s,
                w3_s2=self._slice_local_expert_tensor(
                    layer_weights[W.ernie_routed_w3_s2]
                ),
                w2=w2,
                w2_s=w2_s,
                w2_s2=self._slice_local_expert_tensor(
                    layer_weights[W.ernie_routed_w2_s2]
                ),
                latent_dim=self.latent_dim,
                moe_inter_dim=self.moe_inter_dim,
                moe_inter_dim_padded=self.moe_inter_dim_padded,
                num_experts_local=self.num_experts_local,
                expert_start_id=self.expert_start_id,
                situ_beta=self.situ_beta,
                situ_beta_lin=self.situ_beta_lin,
            )
            self._mega_moe_enabled = False
            self._mega_moe_is_fp8 = False
            self._mega_l1_w = self._mega_l1_sf = self._mega_l2_w = self._mega_l2_sf = (
                None
            )
            self._mega_buf = self._mega_y = None
            self.w13_weight = self.w13_scale = self.w2_weight = self.w2_scale = None
            if consume_weights:
                for key in (
                    W.ernie_routed_w1_w,
                    W.ernie_routed_w1_s,
                    W.ernie_routed_w1_s2,
                    W.ernie_routed_w1_i_s,
                    W.ernie_routed_w2_w,
                    W.ernie_routed_w2_s,
                    W.ernie_routed_w2_s2,
                    W.ernie_routed_w2_i_s,
                    W.ernie_routed_w3_w,
                    W.ernie_routed_w3_s,
                    W.ernie_routed_w3_s2,
                    W.ernie_routed_w3_i_s,
                ):
                    layer_weights.pop(key, None)
            return

        if is_mxfp4:
            if w2.dtype != torch.int8 or w3.dtype != torch.int8:
                raise TypeError(
                    f"Expected int8 MXFP4 expert weights, got {w1.dtype}, {w2.dtype}, {w3.dtype}"
                )
            if not w1.is_cuda:
                raise RuntimeError(
                    "MXFP4 routed experts require a CUDA SM100/SM103 (arch_major == 10) device"
                )
            arch_major, arch_minor = torch.cuda.get_device_capability(w1.device)
            if arch_major != 10 or not self.scale_ue8m0:
                raise RuntimeError(
                    f"MXFP4 routed experts require SM100/SM103 (arch_major == 10) with "
                    f"DeepGEMM UE8M0 scale layout, got sm_{arch_major}{arch_minor} "
                    f"(scale_ue8m0={self.scale_ue8m0})"
                )
            if self.latent_dim % FP4_BLOCK != 0 or self.moe_inter_dim % FP4_BLOCK != 0:
                raise ValueError(
                    f"MXFP4 routed experts require latent_dim={self.latent_dim} and "
                    f"moe_inter_dim={self.moe_inter_dim} divisible by {FP4_BLOCK}"
                )
            assert w1.shape == (
                self.num_experts_local,
                self.moe_inter_dim,
                self.latent_dim // 2,
            )
            assert w3.shape == (
                self.num_experts_local,
                self.moe_inter_dim,
                self.latent_dim // 2,
            )
            assert w2.shape == (
                self.num_experts_local,
                self.latent_dim,
                self.moe_inter_dim // 2,
            )
            w1_pad = self._pad_rows_mxfp4_weight(w1, self.moe_inter_dim_padded, dim=1)
            w3_pad = self._pad_rows_mxfp4_weight(w3, self.moe_inter_dim_padded, dim=1)
            w13_w = torch.cat([w1_pad, w3_pad], dim=1).contiguous()
            del w1_pad, w3_pad, w1, w3
            if consume_weights:
                layer_weights.pop(W.ernie_routed_w1_w, None)
                layer_weights.pop(W.ernie_routed_w3_w, None)

            w1_s_pad = self._pad_rows_mxfp4_scale(
                w1_s, self.moe_inter_dim_padded, dim=1
            )
            w3_s_pad = self._pad_rows_mxfp4_scale(
                w3_s, self.moe_inter_dim_padded, dim=1
            )
            w13_s_raw = torch.cat([w1_s_pad, w3_s_pad], dim=1).contiguous()
            w13_s = prepare_fp4_weight_scale_for_deepgemm(
                w13_s_raw,
                2 * self.moe_inter_dim_padded,
                self.latent_dim,
                self.num_experts_local,
            )
            del w1_s_pad, w3_s_pad, w13_s_raw, w1_s, w3_s
            if consume_weights:
                layer_weights.pop(W.ernie_routed_w1_s, None)
                layer_weights.pop(W.ernie_routed_w3_s, None)

            w2_s_packed = prepare_fp4_weight_scale_for_deepgemm(
                w2_s.contiguous(),
                self.latent_dim,
                self.moe_inter_dim,
                self.num_experts_local,
            )
        else:
            if (
                w1.dtype != _FP8_DTYPE
                or w2.dtype != _FP8_DTYPE
                or w3.dtype != _FP8_DTYPE
            ):
                raise TypeError(
                    f"Expected float8_e4m3fn expert weights, got {w1.dtype}, {w2.dtype}, {w3.dtype}"
                )

            assert w1.shape == (
                self.num_experts_local,
                self.moe_inter_dim,
                self.latent_dim,
            )
            assert w3.shape == (
                self.num_experts_local,
                self.moe_inter_dim,
                self.latent_dim,
            )
            assert w2.shape == (
                self.num_experts_local,
                self.latent_dim,
                self.moe_inter_dim,
            )

            w1_pad = _pad_rows_fp8(w1, self.moe_inter_dim_padded, dim=1)
            w3_pad = _pad_rows_fp8(w3, self.moe_inter_dim_padded, dim=1)
            w13_w = _concat_fp8([w1_pad, w3_pad], dim=1)
            del w1_pad, w3_pad, w1, w3
            if consume_weights:
                layer_weights.pop(W.ernie_routed_w1_w, None)
                layer_weights.pop(W.ernie_routed_w3_w, None)

            w13_s_raw = torch.cat([w1_s, w3_s], dim=1).contiguous()
            w13_s = _pack_weight_scale_for_deepgemm(
                w13_s_raw,
                2 * self.moe_inter_dim_padded,
                self.latent_dim,
                self.scale_ue8m0,
            )
            del w13_s_raw, w1_s, w3_s
            if consume_weights:
                layer_weights.pop(W.ernie_routed_w1_s, None)
                layer_weights.pop(W.ernie_routed_w3_s, None)

            w2_s_packed = _pack_weight_scale_for_deepgemm(
                w2_s, self.latent_dim, self.moe_inter_dim, self.scale_ue8m0
            )
        w2_buf = (
            w2.clone()
            if (consume_weights and raw_w2.shape[0] > self.num_experts_local)
            else w2.contiguous()
        )
        del raw_w2, w2, w2_s
        if consume_weights:
            layer_weights.pop(W.ernie_routed_w2_w, None)
            layer_weights.pop(W.ernie_routed_w2_s, None)

        # Optional DeepGEMM MegaMoE routed latent path (EP > 1, MXFP4 or UE8M0 FP8, SM100/SM103):
        # Keeps latent_norm + K-merged [fc2_latent, shared_w2] GEMM completely outside MegaMoE.
        self._mega_moe_enabled = False
        self._mega_moe_is_fp8 = False
        self._mega_l1_w = self._mega_l1_sf = None
        self._mega_l2_w = self._mega_l2_sf = None
        self._mega_buf = self._mega_y = None
        eligible_mega = (
            self.use_mega_moe
            and not self.is_sm120
            and self.ep_size > 1
            and self.ep_group is not None
            and self.moe_inter_dim == self.moe_inter_dim_padded
        )
        if eligible_mega and is_mxfp4:
            from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
                _mega_moe_available,
                _mega_moe_unavailable_reason,
                estimate_mega_moe_symm_buffer_bytes,
            )

            est_bytes = None
            if _mega_moe_available(allow_single_rank=False):
                est_bytes = estimate_mega_moe_symm_buffer_bytes(
                    self.ep_size,
                    self.num_experts_global,
                    self.mega_moe_max_tokens_per_rank,
                    self.topk,
                    self.latent_dim,
                    self.moe_inter_dim_padded,
                    use_fp8_dispatch=True,
                    activation="situ",
                )
            if est_bytes is not None:
                import deep_gemm

                (l1_w, l1_sf), (l2_w, l2_sf) = deep_gemm.transform_weights_for_mega_moe(
                    (w13_w, w13_s),
                    (w2_buf, w2_s_packed),
                    activation="situ",
                )
                if deep_gemm.is_localization_available():
                    l1_w = deep_gemm.localize(l1_w)
                    l2_w = deep_gemm.localize(l2_w)
                self._mega_l1_w, self._mega_l1_sf = l1_w, l1_sf
                self._mega_l2_w, self._mega_l2_sf = l2_w, l2_sf
                del w13_w, w13_s, w2_buf, w2_s_packed
                self._setup_mega_moe_buffer()
                self._mega_moe_enabled = True
                if (
                    len(_ERNIE_MEGA_MOE_JIT_WARMED_KEYS) == 0
                    and self.expert_start_id == 0
                ):
                    logging.info(
                        "[Ernie55MegaMoE] enabled fp8_fp4_mega_moe(activation='situ'): "
                        "ep_size=%d experts=%d topk=%d latent=%d inter=%d cap=%d symm_bytes=%.3fGiB",
                        self.ep_size,
                        self.num_experts_global,
                        self.topk,
                        self.latent_dim,
                        self.moe_inter_dim_padded,
                        int(self._mega_buf.num_max_tokens_per_rank),
                        est_bytes / (1024**3),
                    )
                return
            logging.warning(
                "[Ernie55MegaMoE] skipped despite eligible MXFP4 EP=%d SM100/103 config: "
                "reason=%s est_bytes=%s cap=%d",
                self.ep_size,
                _mega_moe_unavailable_reason(allow_single_rank=False),
                est_bytes,
                self.mega_moe_max_tokens_per_rank,
            )
        elif (
            eligible_mega
            and not is_mxfp4
            and w13_w.is_cuda
            and torch.cuda.get_device_capability(w13_w.device)[0] == 10
            and self.scale_ue8m0
            and w13_s.dtype == torch.int32
            and w2_s_packed.dtype == torch.int32
            and self.latent_dim % 256 == 0
            and self.moe_inter_dim_padded % 128 == 0
            and self.num_experts_global % self.ep_size == 0
            and self.topk <= 32
            and self.situ_beta > 0.0
        ):
            from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
                _mega_moe_available,
                _mega_moe_unavailable_reason,
            )
            from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
                estimate_mega_moe_fp8_symm_buffer_bytes,
            )

            est_bytes = None
            if _mega_moe_available(
                kernel_name="fp8_fp8_mega_moe",
                allocator_name="get_symm_buffer_for_mega_moe_fp8",
                allow_single_rank=False,
            ):
                est_bytes = estimate_mega_moe_fp8_symm_buffer_bytes(
                    self.ep_size,
                    self.num_experts_global,
                    self.mega_moe_max_tokens_per_rank,
                    self.topk,
                    self.latent_dim,
                    self.moe_inter_dim_padded,
                    num_shared_experts=0,
                    use_fp8_dispatch=True,
                    activation="situ",
                )
            if est_bytes is not None:
                import deep_gemm

                (l1_w, l1_sf), (l2_w, l2_sf) = (
                    deep_gemm.transform_weights_for_mega_moe_fp8(
                        (w13_w, w13_s),
                        (w2_buf, w2_s_packed),
                    )
                )
                self._mega_l1_w, self._mega_l1_sf = l1_w.contiguous(), l1_sf
                self._mega_l2_w, self._mega_l2_sf = l2_w.contiguous(), l2_sf
                self._mega_moe_is_fp8 = True
                del w13_w, w13_s, w2_buf, w2_s_packed
                self._setup_mega_moe_buffer()
                self._mega_moe_enabled = True
                if (
                    len(_ERNIE_MEGA_MOE_JIT_WARMED_KEYS) == 0
                    and self.expert_start_id == 0
                ):
                    logging.info(
                        "[Ernie55MegaMoE] enabled fp8_fp8_mega_moe(activation='situ'): "
                        "ep_size=%d experts=%d topk=%d latent=%d inter=%d cap=%d symm_bytes=%.3fGiB",
                        self.ep_size,
                        self.num_experts_global,
                        self.topk,
                        self.latent_dim,
                        self.moe_inter_dim_padded,
                        int(self._mega_buf.num_max_tokens_per_rank),
                        est_bytes / (1024**3),
                    )
                return
            logging.warning(
                "[Ernie55MegaMoE] skipped despite eligible FP8 EP=%d SM100/103 config: "
                "reason=%s est_bytes=%s cap=%d",
                self.ep_size,
                _mega_moe_unavailable_reason(
                    kernel_name="fp8_fp8_mega_moe",
                    allocator_name="get_symm_buffer_for_mega_moe_fp8",
                    allow_single_rank=False,
                ),
                est_bytes,
                self.mega_moe_max_tokens_per_rank,
            )
        elif self.use_mega_moe and not self.is_sm120 and self.ep_size > 1:
            logging.warning(
                "[Ernie55MegaMoE] skipped: is_mxfp4=%s ue8m0=%s ep_group=%s moe_inter_dim=%d padded=%d",
                is_mxfp4,
                self.scale_ue8m0,
                self.ep_group is not None,
                self.moe_inter_dim,
                self.moe_inter_dim_padded,
            )

        self.register_buffer("w13_weight", w13_w, persistent=False)
        self.register_buffer("w13_scale", w13_s, persistent=False)
        self.register_buffer("w2_weight", w2_buf, persistent=False)
        self.register_buffer("w2_scale", w2_s_packed, persistent=False)

    def _setup_mega_moe_buffer(self) -> None:
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
            _get_or_create_mega_buf,
            _get_or_create_mega_output,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
            get_or_create_mega_buf_fp8,
        )

        if self._mega_moe_is_fp8:
            self._mega_buf = get_or_create_mega_buf_fp8(
                group=self.ep_group,
                num_experts=self.num_experts_global,
                num_max_tokens_per_rank=self.mega_moe_max_tokens_per_rank,
                num_topk=self.topk,
                hidden=self.latent_dim,
                intermediate_hidden=self.moe_inter_dim_padded,
                num_shared_experts=0,
                use_fp8_dispatch=True,
                activation="situ",
            )
        else:
            self._mega_buf = _get_or_create_mega_buf(
                group=self.ep_group,
                num_experts=self.num_experts_global,
                num_max_tokens_per_rank=self.mega_moe_max_tokens_per_rank,
                num_topk=self.topk,
                hidden=self.latent_dim,
                intermediate_hidden=self.moe_inter_dim_padded,
                use_fp8_dispatch=True,
                activation="situ",
            )
        cap = max(
            self.mega_moe_max_tokens_per_rank,
            int(self._mega_buf.num_max_tokens_per_rank),
        )
        self._mega_y = _get_or_create_mega_output(
            cap, self.latent_dim, torch.bfloat16, self._mega_l1_w.device
        )

    @torch.inference_mode()
    def maybe_warmup_mega_moe_jit_once(self) -> None:
        """Compile DeepGEMM fp8_fp4_mega_moe / fp8_fp8_mega_moe(activation='situ') buckets."""
        if not self._mega_moe_enabled or self._mega_buf is None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE JIT warmup must not run inside CUDA graph capture"
            )

        import deep_gemm

        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
            _activate_mega_moe_rank_nvcc_tmpdir,
            _restore_tmpdir,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.jit_warmup import (
            clamp_token_counts,
            generate_mega_moe_jit_token_counts,
            parse_mega_moe_jit_warmup_tokens_override,
            resolve_mega_num_sms,
        )

        aligned_cap = int(self._mega_buf.num_max_tokens_per_rank)
        num_sms = resolve_mega_num_sms(deep_gemm, self._mega_l1_w.device)
        override = parse_mega_moe_jit_warmup_tokens_override()
        if override is not None:
            token_counts = clamp_token_counts(override, aligned_cap)
        else:
            try:
                get_block_m = (
                    deep_gemm.get_block_m_for_mega_moe_fp8
                    if self._mega_moe_is_fp8
                    else deep_gemm.get_block_m_for_mega_moe
                )
            except AttributeError:
                block_m_resolver = None
            else:
                if callable(get_block_m):
                    if self._mega_moe_is_fp8:
                        block_m_resolver = lambda tokens: get_block_m(
                            self.ep_size,
                            self.num_experts_global,
                            aligned_cap,
                            tokens,
                            self.topk,
                        )
                    else:
                        block_m_resolver = lambda tokens: get_block_m(
                            self.ep_size,
                            self.num_experts_global,
                            aligned_cap,
                            tokens,
                            self.topk,
                            "fp8xfp4",
                        )
                else:
                    block_m_resolver = None
            token_counts = generate_mega_moe_jit_token_counts(
                num_ranks=self.ep_size,
                num_experts=self.num_experts_global,
                num_experts_per_rank=self.num_experts_local,
                num_topk=self.topk,
                intermediate_hidden=self.moe_inter_dim_padded,
                num_sms=num_sms,
                max_tokens_per_rank=aligned_cap,
                include_cap=True,
                block_m_resolver=block_m_resolver,
            )
        if not token_counts:
            return
        warmup_key = (
            id(self.ep_group),
            str(self._mega_l1_w.device),
            self._mega_moe_is_fp8,
            self.ep_size,
            self.num_experts_global,
            self.num_experts_local,
            self.topk,
            self.latent_dim,
            self.moe_inter_dim_padded,
            aligned_cap,
            self.situ_beta,
            self.situ_beta_lin,
            self.mega_moe_fast_math,
            num_sms,
            tuple(token_counts),
        )
        if warmup_key in _ERNIE_MEGA_MOE_JIT_WARMED_KEYS:
            return

        rank = dist.get_rank() if dist.is_initialized() else 0
        _, previous_tmpdir = _activate_mega_moe_rank_nvcc_tmpdir(rank)
        try:
            device = self._mega_l1_w.device
            max_tokens = max(token_counts)
            z_dummy = torch.zeros(
                (max_tokens, self.latent_dim), dtype=torch.bfloat16, device=device
            )
            probs_dummy = torch.zeros(
                (max_tokens, self.topk), dtype=torch.float32, device=device
            )
            local_expert_ids = self.expert_start_id + torch.arange(
                self.topk, dtype=torch.int32, device=device
            ) % max(self.num_experts_local, 1)
            ids_dummy = local_expert_ids.view(1, -1).expand(max_tokens, -1).contiguous()
            for tc in token_counts:
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
                self._forward_routed_mega_moe(
                    z_dummy[:tc], probs_dummy[:tc], ids_dummy[:tc], is_decode=True
                )
            torch.cuda.synchronize(device)
        finally:
            _restore_tmpdir(previous_tmpdir)
        _ERNIE_MEGA_MOE_JIT_WARMED_KEYS.add(warmup_key)

    def _get_mega_prefill_rebalancer(self, device: torch.device) -> Optional[Any]:
        """Lazily build the EP water-filling input rebalancer for eager prefill.

        Returns ``None`` whenever the feature is disabled, MegaMoE is off, the
        topology has a single EP rank, or the packed exchange row cannot
        represent the expert count.
        """
        if (
            not self.mega_moe_prefill_rebalance
            or not self._mega_moe_enabled
            or self.ep_size < 2
            or self.ep_group is None
        ):
            return None
        if self._mega_prefill_rebalancer is None:
            from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.rebalance import (
                MegaMoePrefillRebalancer,
            )

            try:
                self._mega_prefill_rebalancer = MegaMoePrefillRebalancer(
                    self.ep_rank,
                    self.ep_size,
                    self.ep_group,
                    device,
                    latent_dim=self.latent_dim,
                    topk=self.topk,
                    num_experts=self.num_experts_global,
                )
            except ValueError as exc:
                logging.info(
                    "[Ernie55MegaMoE] prefill input rebalance unavailable: %s", exc
                )
                self._mega_prefill_rebalancer = False
        return self._mega_prefill_rebalancer or None

    def _forward_routed_mega_moe(
        self,
        z_view_bf16: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        *,
        is_decode: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run routed latent MoE ``[T, latent_dim]`` via ``fp8_fp4_mega_moe(activation='situ')``.

        Supports both CUDA-graph decode (single chunk, including 0-token idle DP ranks)
        and long-context prefill (chunked across ``_mega_buf.num_max_tokens_per_rank``).
        Eager prefill forwards additionally redistribute imbalanced EP input rows
        across ranks with a water-filling exchange before the mega call (see
        ``factory/fused_moe/utils/mega_moe/rebalance.py``): a DP-asymmetric
        prefill would otherwise push the whole layer's dispatch through one
        rank's NVLink egress (9.70 -> 2.83 ms/layer at the 4-GPU EP4 64K
        asym-uniform baseline shape).
        """
        import deep_gemm

        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            moe_decode_forward,
            planned_moe_tokens,
            run_moe_chunks,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.rebalance import (
            needs_ep_input_rebalance,
        )
        from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (
            fused_pack_mega_moe_inputs_optimized,
        )

        buf = self._mega_buf

        def _call_mega(t: int) -> torch.Tensor:
            y_chunk = self._mega_y[:t]
            if self._mega_moe_is_fp8:
                deep_gemm.fp8_fp8_mega_moe(
                    y=y_chunk,
                    l1_weights=(self._mega_l1_w, self._mega_l1_sf),
                    l2_weights=(self._mega_l2_w, self._mega_l2_sf),
                    sym_buffer=buf,
                    recipe=(1, 1, FP4_BLOCK),
                    weight_recipe=(128, 128),
                    activation="situ",
                    fast_math=self.mega_moe_fast_math,
                    assume_all_topk_valid=True,
                    activation_beta=self.situ_beta,
                    activation_linear_beta=(
                        self.situ_beta_lin
                        if (self.situ_beta_lin is not None and self.situ_beta_lin > 0.0)
                        else None
                    ),
                )
            else:
                deep_gemm.fp8_fp4_mega_moe(
                    y=y_chunk,
                    l1_weights=(self._mega_l1_w, self._mega_l1_sf),
                    l2_weights=(self._mega_l2_w, self._mega_l2_sf),
                    sym_buffer=buf,
                    recipe=(1, 1, FP4_BLOCK),
                    activation="situ",
                    fast_math=self.mega_moe_fast_math,
                    activation_beta=self.situ_beta,
                    activation_linear_beta=self.situ_beta_lin,
                )
            return y_chunk

        is_decode_forward = (
            bool(is_decode)
            or torch.cuda.is_current_stream_capturing()
            or moe_decode_forward()
        )

        synchronized_tokens: Optional[int] = None
        rebalancer = None
        if not is_decode_forward:
            rebalancer = self._get_mega_prefill_rebalancer(z_view_bf16.device)
        if rebalancer is not None:
            counts = rebalancer.gather_counts(int(z_view_bf16.shape[0]))
            if needs_ep_input_rebalance(counts):
                return rebalancer.redistribute_forward(
                    z_view_bf16,
                    probs,
                    top_indices,
                    sym_buf=buf,
                    call_mega=_call_mega,
                    counts=counts,
                )
            # Reuse the active layer-stack plan when present; otherwise reuse the
            # stage-wide count gather when its group matches run_moe_chunks so the
            # collective count stays at one per forward/layer.
            planned_tokens = planned_moe_tokens()
            if planned_tokens is not None:
                synchronized_tokens = planned_tokens
            elif self.ep_group is dist.group.WORLD or rebalancer.uses_stage_group:
                synchronized_tokens = max(counts)

        def _call_chunk(
            start: int, end: int, _out: Optional[torch.Tensor]
        ) -> torch.Tensor:
            t = end - start
            if t > 0:
                fused_pack_mega_moe_inputs_optimized(
                    z_view_bf16[start:end],
                    probs[start:end],
                    top_indices[start:end],
                    buf.x[:t],
                    buf.x_sf[:t],
                    buf.topk_idx[:t],
                    buf.topk_weights[:t],
                    allow_int32_indices=True,
                )
            return _call_mega(t)

        return run_moe_chunks(
            z_view_bf16,
            int(buf.num_max_tokens_per_rank),
            _call_chunk,
            is_decode_forward=is_decode_forward,
            synchronized_tokens=synchronized_tokens,
        )

    def _init_dense_projection_weights(
        self,
        layer_weights: Dict[str, torch.Tensor],
        *,
        consume_weights: bool = False,
    ) -> None:
        fc1_w = layer_weights[W.ernie_moe_fc1_latent_w]
        fc1_s = layer_weights[W.ernie_moe_fc1_latent_s]
        fc2_w = layer_weights[W.ernie_moe_fc2_latent_w]
        fc2_s = layer_weights[W.ernie_moe_fc2_latent_s]

        if fc1_w.dtype != _FP8_DTYPE or fc2_w.dtype != _FP8_DTYPE:
            raise TypeError(
                f"Expected FP8 latent projections, got {fc1_w.dtype}, {fc2_w.dtype}"
            )
        assert fc1_w.shape == (self.latent_dim, self.hidden_size)
        assert fc2_w.shape == (self.hidden_size, self.latent_dim)

        if self.has_shared:
            sh_w1 = layer_weights[W.ernie_shared_w1_w]
            sh_s1 = layer_weights[W.ernie_shared_w1_s]
            sh_w3 = layer_weights[W.ernie_shared_w3_w]
            sh_s3 = layer_weights[W.ernie_shared_w3_s]
            sh_w2 = layer_weights[W.ernie_shared_w2_w]
            sh_s2 = layer_weights[W.ernie_shared_w2_s]

            self.shared_inter = int(sh_w1.shape[0])
            self.shared_inter_padded = _ceil_align(self.shared_inter, _BLOCK_SIZE)
            assert sh_w1.shape == (self.shared_inter, self.hidden_size)
            assert sh_w3.shape == (self.shared_inter, self.hidden_size)
            assert sh_w2.shape == (self.hidden_size, self.shared_inter)

            fc1_pad = _pad_rows_fp8(fc1_w, self.latent_dim_padded, dim=0)
            sh_w1_pad = _pad_rows_fp8(sh_w1, self.shared_inter_padded, dim=0)
            sh_w3_pad = _pad_rows_fp8(sh_w3, self.shared_inter_padded, dim=0)
            in_merged_w = _concat_fp8([fc1_pad, sh_w1_pad, sh_w3_pad], dim=0)
            del fc1_pad, sh_w1_pad, sh_w3_pad
            in_merged_s_raw = torch.cat([fc1_s, sh_s1, sh_s3], dim=0).contiguous()
            in_merged_s = _pack_weight_scale_for_deepgemm(
                in_merged_s_raw,
                self.latent_dim_padded + 2 * self.shared_inter_padded,
                self.hidden_size,
                self.scale_ue8m0,
            )
            self.register_buffer("fc1_shared_w13_w", in_merged_w, persistent=False)
            self.register_buffer("fc1_shared_w13_s", in_merged_s, persistent=False)

            self.k_fuse_fc2_shared = (
                (self.latent_dim % 512 == 0)
                if self.scale_ue8m0
                else (self.latent_dim % _BLOCK_SIZE == 0)
            )
            if self.k_fuse_fc2_shared:
                out_merged_w = _concat_fp8([fc2_w, sh_w2], dim=1)
                out_merged_s_raw = torch.cat([fc2_s, sh_s2], dim=1).contiguous()
                out_merged_s = _pack_weight_scale_for_deepgemm(
                    out_merged_s_raw,
                    self.hidden_size,
                    self.latent_dim + self.shared_inter,
                    self.scale_ue8m0,
                )
                self.register_buffer("fc2_shared_w2_w", out_merged_w, persistent=False)
                self.register_buffer("fc2_shared_w2_s", out_merged_s, persistent=False)
            else:
                self.register_buffer("fc2_w", fc2_w.contiguous(), persistent=False)
                self.register_buffer(
                    "fc2_s",
                    _pack_weight_scale_for_deepgemm(
                        fc2_s, self.hidden_size, self.latent_dim, self.scale_ue8m0
                    ),
                    persistent=False,
                )
                self.register_buffer(
                    "shared_w2_w", sh_w2.contiguous(), persistent=False
                )
                self.register_buffer(
                    "shared_w2_s",
                    _pack_weight_scale_for_deepgemm(
                        sh_s2, self.hidden_size, self.shared_inter, self.scale_ue8m0
                    ),
                    persistent=False,
                )
            if consume_weights:
                for k in (
                    W.ernie_moe_fc1_latent_w,
                    W.ernie_moe_fc1_latent_s,
                    W.ernie_moe_fc2_latent_w,
                    W.ernie_moe_fc2_latent_s,
                    W.ernie_shared_w1_w,
                    W.ernie_shared_w1_s,
                    W.ernie_shared_w2_w,
                    W.ernie_shared_w2_s,
                    W.ernie_shared_w3_w,
                    W.ernie_shared_w3_s,
                ):
                    layer_weights.pop(k, None)
        else:
            self.shared_inter = 0
            self.shared_inter_padded = 0
            self.k_fuse_fc2_shared = False
            self.register_buffer(
                "fc1_shared_w13_w", fc1_w.contiguous(), persistent=False
            )
            self.register_buffer(
                "fc1_shared_w13_s",
                _pack_weight_scale_for_deepgemm(
                    fc1_s, self.latent_dim, self.hidden_size, self.scale_ue8m0
                ),
                persistent=False,
            )
            self.register_buffer("fc2_w", fc2_w.contiguous(), persistent=False)
            self.register_buffer(
                "fc2_s",
                _pack_weight_scale_for_deepgemm(
                    fc2_s, self.hidden_size, self.latent_dim, self.scale_ue8m0
                ),
                persistent=False,
            )
            if consume_weights:
                for k in (
                    W.ernie_moe_fc1_latent_w,
                    W.ernie_moe_fc1_latent_s,
                    W.ernie_moe_fc2_latent_w,
                    W.ernie_moe_fc2_latent_s,
                ):
                    layer_weights.pop(k, None)

    def ensure_decode_workspace(self, device: torch.device, max_m: int) -> None:
        """Eagerly pre-create the shared decode workspace BEFORE CUDA Graph
        capture so the six zero-init fills run once and are never baked into
        a replayed graph; idempotent via the shared-key module cache (one
        warm entry per key covers the MTP draft model's graphs as well)."""
        if self._mega_moe_enabled:
            return
        self._get_decode_workspace(device, max_m)
        if (
            device.type == "cuda"
            and _CPP_ENSURE_SITU_LUT is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            _CPP_ENSURE_SITU_LUT(float(self.situ_beta))

    def _get_decode_workspace(
        self, device: torch.device, max_m: int
    ) -> _DecodeMaskedWorkspace:
        req_max_m = max(_ceil_align(int(max_m), _EXPERT_ALIGN), _EXPERT_ALIGN)
        if device == self._default_device:
            norm_dev = self._default_device
            key = self._default_decode_ws_key
        else:
            norm_dev = (
                torch.device("cuda", torch.cuda.current_device())
                if device.type == "cuda" and device.index is None
                else device
            )
            key = (
                norm_dev,
                self.num_experts_local,
                self.latent_dim,
                self.moe_inter_dim_padded,
                self.moe_inter_dim,
                self.scale_ue8m0,
            )
        capturing = torch.cuda.is_current_stream_capturing()
        ws = (
            _SHARED_DECODE_WORKSPACES[key] if key in _SHARED_DECODE_WORKSPACES else None
        )
        if ws is not None and ws.max_m >= req_max_m:
            if capturing:
                ws.captured_in_graph = True
            return ws
        if capturing and ws is not None:
            raise RuntimeError(
                f"Cannot grow shared decode workspace during CUDA Graph capture "
                f"(cached max_m={ws.max_m}, requested max_m={req_max_m})"
            )
        if capturing:
            # Cold allocation during capture would bake the six zero-init
            # fills into the replayed graph (measured on the H20 MTP
            # target-verify graph: 24 fill launches per 4-cycle window,
            # ~66us of device time per cycle).  Pre-create via
            # ``ensure_decode_workspace`` from ``prepare_fmha_impl`` instead.
            raise RuntimeError(
                "Cold decode-workspace allocation during CUDA Graph capture "
                f"(no cached workspace for key {key}); call "
                "ensure_decode_workspace before capture"
            )
        if ws is not None and ws.captured_in_graph:
            _RETAINED_CAPTURED_DECODE_WORKSPACES.append(ws)

        e_loc = self.num_experts_local
        masked_z_fp8 = torch.empty(
            (e_loc, req_max_m, self.latent_dim), device=norm_dev, dtype=_FP8_DTYPE
        )
        _triton_fill_(masked_z_fp8, 0)
        masked_z_scale = allocate_masked_fp8_scale(
            e_loc, req_max_m, self.latent_dim, norm_dev, _BLOCK_SIZE, self.scale_ue8m0
        )
        _triton_fill_(masked_z_scale, _UE8M0_ONE_PACKED if self.scale_ue8m0 else 1.0)

        probs_masked = torch.empty(
            (e_loc, req_max_m), device=norm_dev, dtype=torch.float32
        )
        _triton_fill_(probs_masked, 0.0)
        masked_m = torch.empty((e_loc,), device=norm_dev, dtype=torch.int32)
        _triton_fill_(masked_m, 0)
        upgate_out = torch.empty(
            (e_loc, req_max_m, 2 * self.moe_inter_dim_padded),
            device=norm_dev,
            dtype=torch.bfloat16,
        )
        down_in_fp8 = torch.empty(
            (e_loc, req_max_m, self.moe_inter_dim), device=norm_dev, dtype=_FP8_DTYPE
        )
        _triton_fill_(down_in_fp8, 0)
        down_in_scale = allocate_masked_fp8_scale(
            e_loc,
            req_max_m,
            self.moe_inter_dim,
            norm_dev,
            _BLOCK_SIZE,
            self.scale_ue8m0,
        )
        _triton_fill_(down_in_scale, _UE8M0_ONE_PACKED if self.scale_ue8m0 else 1.0)

        down_out = torch.empty(
            (e_loc, req_max_m, self.latent_dim), device=norm_dev, dtype=torch.bfloat16
        )
        down_out_2d = down_out.view(e_loc * req_max_m, self.latent_dim)
        slot_row_idx_1d = torch.empty(
            (req_max_m * 32,), device=norm_dev, dtype=torch.int32
        )
        ws = _DecodeMaskedWorkspace(
            max_m=req_max_m,
            masked_z_fp8=masked_z_fp8,
            masked_z_scale=masked_z_scale,
            probs_masked=probs_masked,
            masked_m=masked_m,
            upgate_out=upgate_out,
            down_in_fp8=down_in_fp8,
            down_in_scale=down_in_scale,
            down_out=down_out,
            down_out_2d=down_out_2d,
            slot_row_idx_1d=slot_row_idx_1d,
            stride_zo_e=masked_z_fp8.stride(0),
            stride_zo_m=masked_z_fp8.stride(1),
            stride_so_e=masked_z_scale.stride(0),
            stride_so_m=masked_z_scale.stride(1),
            stride_so_k=masked_z_scale.stride(2),
            stride_po_e=probs_masked.stride(0),
            stride_po_m=probs_masked.stride(1),
            captured_in_graph=capturing,
        )
        _SHARED_DECODE_WORKSPACES[key] = ws
        return ws

    def _combine_routed(
        self,
        down_out_2d: torch.Tensor,
        slot_row_idx: torch.Tensor,
        num_tokens: int,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        routed = torch.empty(
            (num_tokens, self.latent_dim),
            device=down_out_2d.device,
            dtype=out_dtype,
        )
        if num_tokens == 0:
            return routed
        if _CPP_GATHER_SUM_ROUTED is not None and _CPP_GATHER_SUM_ROUTED(
            down_out_2d, slot_row_idx, routed
        ):
            return routed
        max_ctas_t = 4096 if num_tokens > 4096 else 2048
        grid = (min(num_tokens, max_ctas_t), self._combine_grid_d)
        topk = int(slot_row_idx.shape[1])
        topk_pad = (
            self._topk_pad
            if topk == self.topk
            else triton.next_power_of_2(max(topk, 4))
        )
        _gather_sum_routed_kernel[grid](
            down_out_2d,
            slot_row_idx,
            routed,
            num_tokens,
            down_out_2d.shape[0],
            down_out_2d.stride(0),
            slot_row_idx.stride(0),
            routed.stride(0),
            self.latent_dim,
            TOPK=topk,
            TOPK_PAD=topk_pad,
            BLOCK_D=self._combine_block_d,
            num_warps=self._combine_warps,
        )
        return routed

    def _get_prefill_meta_bufs(self, device: torch.device) -> _PrefillMetaBuffers:
        meta = (
            self._prefill_meta_bufs[device]
            if device in self._prefill_meta_bufs
            else None
        )
        if meta is None:
            e_loc = self.num_experts_local
            storage = torch.empty((5 * e_loc + 1,), device=device, dtype=torch.int32)
            counts_acc = storage[0:e_loc]
            counts_acc.zero_()
            meta = _PrefillMetaBuffers(
                storage=storage,
                counts_acc=counts_acc,
                expert_counts=storage[e_loc : 2 * e_loc],
                expert_starts=storage[2 * e_loc : 3 * e_loc],
                expert_padded=storage[3 * e_loc : 4 * e_loc],
                expert_ends=storage[4 * e_loc : 5 * e_loc],
                total_padded_m=storage[5 * e_loc : 5 * e_loc + 1],
            )
            self._prefill_meta_bufs[device] = meta
        return meta

    def _resolve_prefill_align_m(self, eff_tokens: int, topk: int) -> int:
        if not self.is_sm120 or eff_tokens <= 0:
            return _EXPERT_ALIGN
        theo = int(
            get_theoretical_mk_alignment_for_contiguous_layout(
                eff_tokens * topk, self.num_experts_local
            )
        )
        return min(_EXPERT_ALIGN, max(64, theo))

    def _compute_prefill_worst_m(self, eff_tokens: int, topk: int, align_m: int) -> int:
        max_slots = eff_tokens * topk
        max_active = min(max_slots, self.num_experts_local)
        worst_m = ((max_slots + max_active * (align_m - 1)) // align_m) * align_m
        return max(worst_m, align_m)

    def _max_prefill_chunk_tokens(
        self, device: torch.device, topk: int, align_m: int
    ) -> int:
        if device.type != "cuda" or topk <= 0:
            return 1 << 30
        _, total_mem = _get_device_arch_and_mem(device)
        bytes_per_row = 4 * self.moe_inter_dim_padded + self.latent_dim
        max_rows = (total_mem // 3) // max(bytes_per_row, 1)
        usable_rows = max_rows - self.num_experts_local * align_m
        if usable_rows <= align_m:
            return max(1, align_m // topk)
        return max(1, usable_rows // topk)

    def _launch_prefill_histogram(
        self,
        top_indices: torch.Tensor,
        *,
        active_tokens: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        device = top_indices.device
        total_entries = top_indices.numel()
        num_tokens = int(top_indices.shape[0])
        topk = int(top_indices.shape[1]) if top_indices.dim() >= 2 else 1
        eff_tokens = (
            num_tokens
            if active_tokens is None
            else min(max(int(active_tokens), 0), num_tokens)
        )
        align_m = self._resolve_prefill_align_m(eff_tokens, topk)

        local_ids = torch.empty_like(top_indices, dtype=torch.int32)
        slot_intra_off = torch.empty_like(top_indices, dtype=torch.int32)
        meta = self._get_prefill_meta_bufs(device)

        if total_entries > 0:
            if (
                _CPP_PREFILL_COUNT_AND_OFFSET is None
                or not _CPP_PREFILL_COUNT_AND_OFFSET(
                    top_indices,
                    local_ids,
                    slot_intra_off,
                    meta.counts_acc,
                    self.expert_start_id,
                )
            ):
                block_cnt = 256
                _prefill_count_and_offset_kernel[
                    (triton.cdiv(total_entries, block_cnt),)
                ](
                    top_indices,
                    local_ids,
                    slot_intra_off,
                    meta.counts_acc,
                    self.expert_start_id,
                    self.num_experts_local,
                    total_entries,
                    BLOCK_SIZE=block_cnt,
                    num_warps=4,
                )

        _prefill_expert_layout_kernel[(1,)](
            meta.counts_acc,
            meta.expert_counts,
            meta.expert_starts,
            meta.expert_padded,
            meta.expert_ends,
            meta.total_padded_m,
            self.num_experts_local,
            ALIGN_M=align_m,
            BLOCK_E=self._prefill_block_e,
            num_warps=self._prefill_layout_warps,
        )
        return (
            local_ids,
            slot_intra_off,
            meta.expert_counts,
            meta.expert_starts,
            meta.expert_padded,
            meta.expert_ends,
            meta.total_padded_m,
        )

    def _execute_routed_prefill_from_histogram(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        local_ids: torch.Tensor,
        slot_intra_off: torch.Tensor,
        expert_counts: torch.Tensor,
        expert_starts: torch.Tensor,
        expert_padded: torch.Tensor,
        expert_ends: torch.Tensor,
        total_padded_m: torch.Tensor,
        *,
        active_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        num_tokens = z_fp8.shape[0]
        device = z_fp8.device
        if num_tokens == 0:
            return torch.empty((0, self.latent_dim), device=device, dtype=torch.float32)

        topk = local_ids.shape[1]
        eff_tokens = (
            num_tokens
            if active_tokens is None
            else min(max(int(active_tokens), 0), num_tokens)
        )
        if eff_tokens == 0:
            down_empty = torch.empty(
                (0, self.latent_dim), device=device, dtype=torch.bfloat16
            )
            return self._combine_routed(down_empty, local_ids, num_tokens)

        align_m = self._resolve_prefill_align_m(eff_tokens, topk)
        worst_m = self._compute_prefill_worst_m(eff_tokens, topk, align_m)

        # Prefer DeepGEMM's on-device PSUM grouped layout (SM90/SM100) so EP
        # prefill skips unused tail rows directly on GPU with ZERO `.item()`
        # stream sync and without allocating/filling `m_indices`. On non-PSUM
        # paths (e.g. SM120), use the host-computable upper bound `worst_m`
        # with `m_indices[valid_m:] = -1` and device-side `valid_m` so DeepGEMM
        # and SiTU-quant skip unused tail tiles on GPU with ZERO `.item()` sync.
        psum_fn = (
            None
            if self.is_sm120
            else (
                _get_deepgemm_fp8_fp4_psum_grouped_fn(device)
                if self.is_mxfp4_routed
                else _get_deepgemm_psum_grouped_fn(device)
            )
        )
        use_psum = False
        if psum_fn is not None and align_m == _EXPERT_ALIGN and device.type == "cuda":
            arch_major, total_mem = _get_device_arch_and_mem(device)
            arch_supports_psum = (arch_major == 10 and self.scale_ue8m0) or (
                not self.is_mxfp4_routed and arch_major == 9 and not self.scale_ue8m0
            )
            worst_peak_bytes = worst_m * (
                4 * self.moe_inter_dim_padded + self.latent_dim
            )
            if arch_supports_psum and worst_peak_bytes <= (total_mem // 3):
                use_psum = True

        m_padded = worst_m

        perm_z_fp8 = torch.empty(
            (m_padded, self.latent_dim), device=device, dtype=_FP8_DTYPE
        )
        perm_z_scale = allocate_contiguous_fp8_scale(
            m_padded, self.latent_dim, device, _BLOCK_SIZE, self.scale_ue8m0
        )
        perm_probs = torch.empty((m_padded,), device=device, dtype=torch.float32)
        m_indices = (
            None
            if use_psum
            else torch.empty((m_padded,), device=device, dtype=torch.int32)
        )
        slot_row_idx = torch.empty_like(local_ids, dtype=torch.int32)

        scale_k = perm_z_scale.shape[1]
        init_grid = (
            self.num_experts_local
            if use_psum
            else self.num_experts_local + triton.cdiv(m_padded, 1024)
        )

        _prefill_init_m_indices_and_pad_kernel[(init_grid,)](
            expert_counts,
            expert_starts,
            expert_padded,
            total_padded_m,
            expert_ends if use_psum else m_indices,
            perm_probs,
            perm_z_fp8,
            perm_z_scale,
            m_padded,
            self.num_experts_local,
            perm_z_fp8.stride(0),
            perm_z_scale.stride(0),
            perm_z_scale.stride(1),
            self.latent_dim,
            scale_k,
            SCALE_UE8M0=self.scale_ue8m0,
            BLOCK_M=align_m,
            BLOCK_TAIL_M=1024,
            BLOCK_K=self._hidden_k_pad,
            BLOCK_SK=self._latent_scale_k_pad,
            WRITE_M_INDICES=not use_psum,
            num_warps=4,
        )

        if _CPP_PREFILL_SCATTER_TOKENS is None or not _CPP_PREFILL_SCATTER_TOKENS(
            z_fp8,
            z_scale,
            probs,
            local_ids,
            slot_intra_off,
            expert_starts,
            perm_z_fp8,
            perm_z_scale,
            perm_probs,
            slot_row_idx,
        ):
            topk_pad = (
                self._topk_pad
                if topk == self.topk
                else triton.next_power_of_2(max(topk, 4))
            )
            scatter_ctas = 4096 if num_tokens > 4096 else 2048
            _prefill_scatter_tokens_kernel[(min(num_tokens, scatter_ctas),)](
                z_fp8,
                z_scale,
                probs,
                local_ids,
                slot_intra_off,
                expert_starts,
                perm_z_fp8,
                perm_z_scale,
                perm_probs,
                slot_row_idx,
                num_tokens,
                z_fp8.stride(0),
                z_scale.stride(0),
                z_scale.stride(1),
                probs.stride(0),
                local_ids.stride(0),
                perm_z_fp8.stride(0),
                perm_z_scale.stride(0),
                perm_z_scale.stride(1),
                self.num_experts_local,
                TOPK=topk,
                TOPK_PAD=topk_pad,
                HIDDEN_K=self.latent_dim,
                HIDDEN_K_PAD=self._hidden_k_pad,
                SCALE_K=scale_k,
                SCALE_K_PAD=self._latent_scale_k_pad,
                num_warps=self._scatter_warps,
            )

        gate_up_out = torch.empty(
            (m_padded, 2 * self.moe_inter_dim_padded),
            device=device,
            dtype=torch.bfloat16,
        )
        mk_ctx = (
            configure_deep_gemm_mk_alignment(align_m)
            if self.is_sm120
            else nullcontext()
        )
        expected_m_per_expert = (
            max(1, _ceil_div(eff_tokens * topk, self.num_experts_global))
            if use_psum
            else 0
        )

        def _grouped_gemm(
            act: Tuple[torch.Tensor, torch.Tensor],
            weight: Tuple[torch.Tensor, torch.Tensor],
            out: torch.Tensor,
            m_idx: Optional[torch.Tensor],
        ) -> None:
            if use_psum:
                if self.is_mxfp4_routed:
                    m_grouped_fp8_fp4_gemm_nt_contiguous(
                        act,
                        weight,
                        out,
                        expert_ends,
                        recipe_a=(1, _BLOCK_SIZE),
                        recipe_b=(1, FP4_BLOCK),
                        disable_ue8m0_cast=not self.scale_ue8m0,
                        use_psum_layout=True,
                        expected_m_for_psum_layout=expected_m_per_expert,
                    )
                else:
                    assert psum_fn is not None
                    psum_fn(
                        act,
                        weight,
                        out,
                        expert_ends,
                        disable_ue8m0_cast=not self.scale_ue8m0,
                        use_psum_layout=True,
                        expected_m_for_psum_layout=expected_m_per_expert,
                    )
                return
            assert m_idx is not None
            if self.is_mxfp4_routed:
                m_grouped_fp8_fp4_gemm_nt_contiguous(
                    act,
                    weight,
                    out,
                    m_idx,
                    recipe_a=(1, _BLOCK_SIZE),
                    recipe_b=(1, FP4_BLOCK),
                    disable_ue8m0_cast=not self.scale_ue8m0,
                )
            else:
                m_grouped_fp8_gemm_nt_contiguous(
                    act,
                    weight,
                    out,
                    m_idx,
                    disable_ue8m0_cast=not self.scale_ue8m0,
                )

        with mk_ctx:
            _grouped_gemm(
                (perm_z_fp8, perm_z_scale),
                (self.w13_weight, self.w13_scale),
                gate_up_out,
                m_indices,
            )
            del perm_z_fp8, perm_z_scale

            down_in_fp8, down_in_scale = fused_situ_glu_prob_fp8_quant_contiguous(
                gate_up_out,
                perm_probs,
                beta=self.situ_beta,
                beta_lin=self.situ_beta_lin,
                scale_ue8m0=self.scale_ue8m0,
                valid_m=total_padded_m,
                up_col_offset=self.moe_inter_dim_padded,
                size_n=self.moe_inter_dim,
            )
            del gate_up_out, perm_probs

            down_out = torch.empty(
                (m_padded, self.latent_dim), device=device, dtype=torch.bfloat16
            )
            _grouped_gemm(
                (down_in_fp8, down_in_scale),
                (self.w2_weight, self.w2_scale),
                down_out,
                m_indices,
            )
        del down_in_fp8, down_in_scale, m_indices

        is_fixed_step = bool(
            self.dp_ep_dispatcher is not None
            and self.dp_ep_dispatcher._in_step
            and self.dp_ep_dispatcher._step_is_fixed
        )
        combine_dtype = (
            torch.bfloat16
            if (
                num_tokens > 4096
                and not torch.cuda.is_current_stream_capturing()
                and not is_fixed_step
            )
            else torch.float32
        )
        return self._combine_routed(
            down_out, slot_row_idx, num_tokens, out_dtype=combine_dtype
        )

    def _execute_routed_prefill_chunked(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        chunk_tokens: int,
    ) -> torch.Tensor:
        """Split extreme-length prefill across token chunks with ZERO D2H syncs."""
        num_tokens = z_fp8.shape[0]
        chunks: List[torch.Tensor] = []
        for start in range(0, num_tokens, chunk_tokens):
            end = min(start + chunk_tokens, num_tokens)
            ti_c = top_indices[start:end].contiguous()
            hist = self._launch_prefill_histogram(ti_c)
            chunks.append(
                self._execute_routed_prefill_from_histogram(
                    z_fp8[start:end],
                    z_scale[start:end],
                    probs[start:end],
                    *hist,
                )
            )
        return torch.cat(chunks, dim=0)

    def _execute_routed_decode_masked(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = z_fp8.shape[0]
        device = z_fp8.device
        if num_tokens == 0:
            return torch.zeros((0, self.latent_dim), device=device, dtype=torch.float32)

        topk = top_indices.shape[1]
        req_max_m = _ceil_align(num_tokens, _EXPERT_ALIGN)
        expected_m = min(
            req_max_m, max(1, _ceil_div(num_tokens * topk, self.num_experts_global))
        )
        ws = self._get_decode_workspace(device, req_max_m)
        buf_m = ws.max_m

        total_entries = num_tokens * topk
        if total_entries <= ws.slot_row_idx_1d.numel():
            slot_row_idx = ws.slot_row_idx_1d[:total_entries].view(num_tokens, topk)
        else:
            slot_row_idx = torch.empty(
                (num_tokens, topk), device=device, dtype=torch.int32
            )
        chunk_tk = min(1024, triton.next_power_of_2(max(total_entries, 16)))

        _decode_deterministic_layout_kernel[(self.num_experts_local,)](
            top_indices,
            ws.masked_m,
            slot_row_idx,
            self.expert_start_id,
            self.num_experts_local,
            buf_m,
            total_entries,
            CHUNK_TK=chunk_tk,
            num_warps=4 if chunk_tk >= 256 else 2,
        )

        topk_pad = (
            self._topk_pad
            if topk == self.topk
            else triton.next_power_of_2(max(topk, 4))
        )
        scale_k = z_scale.shape[1]
        _decode_scatter_tokens_kernel[(min(num_tokens, 1024),)](
            z_fp8,
            z_scale,
            probs,
            slot_row_idx,
            ws.masked_z_fp8,
            ws.masked_z_scale,
            ws.probs_masked,
            num_tokens,
            buf_m,
            z_fp8.stride(0),
            z_scale.stride(0),
            z_scale.stride(1),
            probs.stride(0),
            slot_row_idx.stride(0),
            ws.stride_zo_e,
            ws.stride_zo_m,
            ws.stride_so_e,
            ws.stride_so_m,
            ws.stride_so_k,
            ws.stride_po_e,
            ws.stride_po_m,
            TOPK=topk,
            TOPK_PAD=topk_pad,
            HIDDEN_K=self.latent_dim,
            HIDDEN_K_PAD=self._hidden_k_pad,
            SCALE_K=scale_k,
            SCALE_K_PAD=self._latent_scale_k_pad,
            num_warps=self._scatter_warps,
        )

        disable_ue8m0_cast = not self.scale_ue8m0
        if self.is_mxfp4_routed:
            m_grouped_fp8_fp4_gemm_nt_masked(
                (ws.masked_z_fp8, ws.masked_z_scale),
                (self.w13_weight, self.w13_scale),
                ws.upgate_out,
                ws.masked_m,
                expected_m,
                recipe_a=(1, _BLOCK_SIZE),
                recipe_b=(1, FP4_BLOCK),
                disable_ue8m0_cast=disable_ue8m0_cast,
            )
        elif self._direct_fp8_masked_fn is not None:
            self._direct_fp8_masked_fn(
                (ws.masked_z_fp8, ws.masked_z_scale),
                (self.w13_weight, self.w13_scale),
                ws.upgate_out,
                ws.masked_m,
                expected_m,
                compiled_dims="nk",
                disable_ue8m0_cast=disable_ue8m0_cast,
            )
        else:
            m_grouped_fp8_gemm_nt_masked(
                (ws.masked_z_fp8, ws.masked_z_scale),
                (self.w13_weight, self.w13_scale),
                ws.upgate_out,
                ws.masked_m,
                expected_m,
                disable_ue8m0_cast=disable_ue8m0_cast,
            )

        fused_situ_glu_prob_fp8_quant_masked(
            ws.upgate_out,
            ws.probs_masked,
            ws.masked_m,
            beta=self.situ_beta,
            beta_lin=self.situ_beta_lin,
            expected_m=expected_m,
            out_fp8=ws.down_in_fp8,
            out_scale=ws.down_in_scale,
            scale_ue8m0=self.scale_ue8m0,
            up_col_offset=self.moe_inter_dim_padded,
            size_n=self.moe_inter_dim,
        )

        if self.is_mxfp4_routed:
            m_grouped_fp8_fp4_gemm_nt_masked(
                (ws.down_in_fp8, ws.down_in_scale),
                (self.w2_weight, self.w2_scale),
                ws.down_out,
                ws.masked_m,
                expected_m,
                recipe_a=(1, _BLOCK_SIZE),
                recipe_b=(1, FP4_BLOCK),
                disable_ue8m0_cast=disable_ue8m0_cast,
            )
        elif self._direct_fp8_masked_fn is not None:
            self._direct_fp8_masked_fn(
                (ws.down_in_fp8, ws.down_in_scale),
                (self.w2_weight, self.w2_scale),
                ws.down_out,
                ws.masked_m,
                expected_m,
                compiled_dims="nk",
                disable_ue8m0_cast=disable_ue8m0_cast,
            )
        else:
            m_grouped_fp8_gemm_nt_masked(
                (ws.down_in_fp8, ws.down_in_scale),
                (self.w2_weight, self.w2_scale),
                ws.down_out,
                ws.masked_m,
                expected_m,
                disable_ue8m0_cast=disable_ue8m0_cast,
            )

        return self._combine_routed(ws.down_out_2d, slot_row_idx, num_tokens)

    def _should_use_decode(self, num_tokens: int, is_decode: Optional[bool]) -> bool:
        if torch.cuda.is_current_stream_capturing():
            return True
        if num_tokens > self.decode_threshold:
            return False
        if (
            not self.is_sm120
            and self.scale_ue8m0
            and num_tokens <= min(self.decode_threshold, 256)
        ):
            return True
        if is_decode is not None:
            return bool(is_decode)
        return True

    def _resolve_routing(
        self,
        x_2d: torch.Tensor,
        num_tokens: int,
        routing_override: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if routing_override is not None:
            probs, top_indices = routing_override
            probs = probs.reshape(num_tokens, -1).to(torch.float32).contiguous()
            top_indices = (
                top_indices.reshape(num_tokens, -1).to(torch.int32).contiguous()
            )
            return probs, top_indices
        return self.router(x_2d)

    def _project_fc1_shared(
        self,
        x_2d: torch.Tensor,
        num_tokens: int,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if (
            x_prequant is not None
            and x_prequant[0].shape == x_2d.shape
            and x_prequant[1].dtype == self._expected_scale_dtype
        ):
            x_fp8, x_scale = x_prequant
        else:
            x_fp8, x_scale = fp8_group_quant_1x128(x_2d, scale_ue8m0=self.scale_ue8m0)
        proj_out = torch.empty(
            (num_tokens, self.fc1_shared_w13_w.shape[0]),
            device=x_2d.device,
            dtype=torch.bfloat16,
        )
        fp8_gemm_nt(
            (x_fp8, x_scale),
            (self.fc1_shared_w13_w, self.fc1_shared_w13_s),
            proj_out,
            disable_ue8m0_cast=not self.scale_ue8m0,
        )
        return proj_out

    def project_input_and_route(
        self,
        x_bf16: torch.Tensor,
        routing_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute ``(z_fp8, z_scale, shared_gate_up_view, probs, top_indices)``."""
        x_2d = x_bf16.reshape(-1, self.hidden_size)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        num_tokens = x_2d.shape[0]

        probs, top_indices = self._resolve_routing(x_2d, num_tokens, routing_override)
        proj_out = self._project_fc1_shared(x_2d, num_tokens, x_prequant)

        z_view = proj_out[:, : self.latent_dim]
        z_fp8, z_scale = fp8_group_quant_1x128(z_view, scale_ue8m0=self.scale_ue8m0)
        shared_view = proj_out[:, self.latent_dim_padded :] if self.has_shared else None
        return z_fp8, z_scale, shared_view, probs, top_indices

    def forward_routed_experts(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        is_decode: Optional[bool] = None,
        *,
        active_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        """Run ONLY local ``[ep_rank*E_local, (ep_rank+1)*E_local)`` routed experts."""
        if self.is_nvfp4_routed:
            assert self._nvfp4_runner is not None
            from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
                _dequantize_fp8_activation_eager,
            )

            z_bf16 = _dequantize_fp8_activation_eager(
                z_fp8, z_scale, self.latent_dim, torch.bfloat16
            )
            return self._nvfp4_runner(
                z_bf16,
                probs,
                top_indices,
                active_tokens=active_tokens,
                out_dtype=torch.bfloat16,
            )
        num_tokens = z_fp8.shape[0]
        if self._should_use_decode(num_tokens, is_decode):
            return self._execute_routed_decode_masked(
                z_fp8, z_scale, probs, top_indices
            )
        if num_tokens > 0 and not torch.cuda.is_current_stream_capturing():
            topk = int(top_indices.shape[1]) if top_indices.dim() >= 2 else 1
            eff_tokens = (
                num_tokens
                if active_tokens is None
                else min(max(int(active_tokens), 0), num_tokens)
            )
            if eff_tokens > 0:
                align_m = self._resolve_prefill_align_m(eff_tokens, topk)
                max_chunk = self._max_prefill_chunk_tokens(z_fp8.device, topk, align_m)
                if eff_tokens > max_chunk and num_tokens > 1:
                    return self._execute_routed_prefill_chunked(
                        z_fp8, z_scale, probs, top_indices, max_chunk
                    )
        hist = self._launch_prefill_histogram(top_indices, active_tokens=active_tokens)
        return self._execute_routed_prefill_from_histogram(
            z_fp8, z_scale, probs, *hist, active_tokens=active_tokens
        )

    def _prequant_shared_view(
        self, shared_gate_up_view: Optional[torch.Tensor]
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Quantize ``shared_view`` directly into ``[latent | shared]`` combined buffers."""
        if not (self.has_shared and self.k_fuse_fc2_shared):
            return None
        assert shared_gate_up_view is not None
        num_tokens = int(shared_gate_up_view.shape[0])
        device = shared_gate_up_view.device
        total_k = self.latent_dim + self.shared_inter
        latent_s_cols = self._latent_s_cols
        combined_fp8 = torch.empty(
            (num_tokens, total_k), device=device, dtype=_FP8_DTYPE
        )
        combined_scale = allocate_contiguous_fp8_scale(
            num_tokens, total_k, device, _BLOCK_SIZE, self.scale_ue8m0
        )
        fused_situ_glu_fp8_quant(
            shared_gate_up_view,
            beta=self.situ_beta,
            beta_lin=self.situ_beta_lin,
            out_fp8=combined_fp8[:, self.latent_dim :],
            out_scale=combined_scale[:, latent_s_cols:],
            scale_ue8m0=self.scale_ue8m0,
            up_col_offset=self.shared_inter_padded,
            size_n=self.shared_inter,
        )
        return combined_fp8, combined_scale

    def forward_post_routed(
        self,
        routed_summed: torch.Tensor,
        shared_gate_up_view: Optional[torch.Tensor],
        *,
        prequant_combined: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Apply ``latent_norm(routed_summed) -> fc2_latent`` + ``shared_w2``."""
        num_tokens = routed_summed.shape[0]
        device = routed_summed.device
        y = torch.empty(
            (num_tokens, self.hidden_size), device=device, dtype=torch.bfloat16
        )
        if num_tokens == 0:
            return y

        if self.has_shared and self.k_fuse_fc2_shared:
            latent_s_cols = self._latent_s_cols
            if prequant_combined is not None:
                combined_fp8, combined_scale = prequant_combined
            else:
                assert shared_gate_up_view is not None
                combined_fp8, combined_scale = self._prequant_shared_view(
                    shared_gate_up_view
                )
            fused_rmsnorm_fp8_quant_1x128(
                routed_summed,
                self.latent_norm_weight,
                norm_eps=self.norm_eps,
                out_fp8=combined_fp8[:, : self.latent_dim],
                out_scale=combined_scale[:, :latent_s_cols],
                scale_ue8m0=self.scale_ue8m0,
            )
            fp8_gemm_nt(
                (combined_fp8, combined_scale),
                (self.fc2_shared_w2_w, self.fc2_shared_w2_s),
                y,
                disable_ue8m0_cast=not self.scale_ue8m0,
            )
            return y

        normed_fp8, normed_scale = fused_rmsnorm_fp8_quant_1x128(
            routed_summed,
            self.latent_norm_weight,
            norm_eps=self.norm_eps,
            scale_ue8m0=self.scale_ue8m0,
        )
        fp8_gemm_nt(
            (normed_fp8, normed_scale),
            (self.fc2_w, self.fc2_s),
            y,
            disable_ue8m0_cast=not self.scale_ue8m0,
        )
        if self.has_shared:
            assert shared_gate_up_view is not None
            sh_fp8, sh_scale = fused_situ_glu_fp8_quant(
                shared_gate_up_view,
                beta=self.situ_beta,
                beta_lin=self.situ_beta_lin,
                scale_ue8m0=self.scale_ue8m0,
                up_col_offset=self.shared_inter_padded,
                size_n=self.shared_inter,
            )
            sh_out = torch.empty_like(y)
            fp8_gemm_nt(
                (sh_fp8, sh_scale),
                (self.shared_w2_w, self.shared_w2_s),
                sh_out,
                disable_ue8m0_cast=not self.scale_ue8m0,
            )
            _add_inplace_2d_kernel[(num_tokens, self._add_grid_d)](
                y,
                sh_out,
                y.stride(0),
                sh_out.stride(0),
                self.hidden_size,
                BLOCK_D=self._add_block_d,
                num_warps=4,
            )
        return y

    _dp_ep_overlap_shared: bool = True
    _dp_ep_comm_priority: int = 0
    _dp_ep_overlap_min_exchange_bytes: int = 80 << 20

    def _should_use_overlapped_dp_ep_prefill(
        self,
        local_tokens: int,
        *,
        is_decode: Optional[bool] = None,
        overlap_shared: Optional[bool] = None,
    ) -> bool:
        disp = self.dp_ep_dispatcher
        if disp is None or self.ep_size <= 1 or self._mega_moe_enabled:
            return False
        if self.fc1_shared_w13_w.device.type != "cuda":
            return False
        if is_decode is True or torch.cuda.is_current_stream_capturing():
            return False
        if disp._in_step:
            if disp._step_is_fixed:
                return False
            if self._should_use_decode(disp._step_pad_tokens * self.ep_size, is_decode):
                return False
            step_pad = disp._step_pad_tokens
        elif is_decode is not False:
            return False
        else:
            step_pad = int(local_tokens)
        eff_overlap = (
            self._dp_ep_overlap_shared
            if overlap_shared is None
            else bool(overlap_shared)
        )
        if not eff_overlap:
            return False
        exchange_bytes = (
            step_pad
            * (self.latent_dim + 4 * disp.scale_cols + 8 * self.topk)
            * (self.ep_size - 1)
        )
        return exchange_bytes >= self._dp_ep_overlap_min_exchange_bytes

    def _forward_dp_ep_prefill_overlapped(
        self,
        x_2d: torch.Tensor,
        *,
        routing_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        overlap_shared: Optional[bool] = None,
        comm_priority: Optional[int] = None,
    ) -> torch.Tensor:
        disp = self.dp_ep_dispatcher
        assert disp is not None
        device = x_2d.device
        num_tokens = int(x_2d.shape[0])
        eff_overlap = (
            self._dp_ep_overlap_shared
            if overlap_shared is None
            else bool(overlap_shared)
        )
        prio = (
            self._dp_ep_comm_priority if comm_priority is None else int(comm_priority)
        )

        z_fp8, z_scale, shared_view, probs, top_indices = self.project_input_and_route(
            x_2d,
            routing_override=routing_override,
            x_prequant=x_prequant,
        )

        if disp._in_step:
            pad_m_step = disp._step_pad_tokens
            valid_step = disp._step_valid_tokens
        else:
            pad_m_step, valid_step = disp._sync_dynamic_pad_tokens(num_tokens, device)

        comm_stream = disp._get_comm_stream(device, priority=prio)
        if comm_stream is None or not eff_overlap:
            recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle = disp.dispatch(
                z_fp8, z_scale, probs, top_indices
            )
            prequant_combined = (
                self._prequant_shared_view(shared_view) if eff_overlap else None
            )
            routed_recv = self.forward_routed_experts(
                recv_z_fp8,
                recv_z_scale,
                recv_probs,
                recv_indices,
                is_decode=False,
                active_tokens=handle.valid_tokens,
            )
            routed = disp.combine(routed_recv, handle)
            return self.forward_post_routed(
                routed, shared_view, prequant_combined=prequant_combined
            )

        compute_stream = torch.cuda.current_stream(device)
        z_fp8.record_stream(comm_stream)
        z_scale.record_stream(comm_stream)
        probs.record_stream(comm_stream)
        top_indices.record_stream(comm_stream)
        inputs_ready = disp._get_cached_event(device, "inputs_ready", 0)
        inputs_ready.record(compute_stream)
        comm_stream.wait_event(inputs_ready)

        recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle, ag_done = (
            disp.dispatch_async(
                z_fp8,
                z_scale,
                probs,
                top_indices,
                pad_m=pad_m_step,
                valid_tokens=valid_step,
                slot=0,
                comm_stream=comm_stream,
                consumer_stream=compute_stream,
            )
        )
        prequant_combined = self._prequant_shared_view(shared_view)
        if ag_done is not None:
            compute_stream.wait_event(ag_done)
        routed_recv = self.forward_routed_experts(
            recv_z_fp8,
            recv_z_scale,
            recv_probs,
            recv_indices,
            is_decode=False,
            active_tokens=handle.valid_tokens,
        )
        routed = disp.combine(routed_recv, handle)
        return self.forward_post_routed(
            routed, shared_view, prequant_combined=prequant_combined
        )

    def forward(
        self,
        x_bf16: torch.Tensor,
        is_decode: Optional[bool] = None,
        routing_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        routed_reduce_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Full ERNIE-5.5 Latent MoE forward pass.

        Supports:
          * Single-GPU (``ep_size == 1``)
          * TP / replicated-token EP (``ep_size > 1`` with ``ep_group`` or
            ``routed_reduce_fn``): reduces ``routed [T, latent]`` across EP ranks
            BEFORE ``latent_norm -> fc2_latent``.
          * DP + EP (``dp_ep_dispatcher``): dispatches ``(z_fp8, z_scale, probs,
            top_indices)`` across EP, runs local experts, and combines back to DP
            tokens BEFORE ``latent_norm -> fc2_latent``.
        """
        orig_shape = x_bf16.shape
        x_2d = x_bf16.reshape(-1, self.hidden_size)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        num_tokens = x_2d.shape[0]
        if num_tokens == 0 and not self._mega_moe_enabled:
            return torch.empty(orig_shape, device=x_bf16.device, dtype=torch.bfloat16)

        # MegaMoE DP+EP path:
        #   1) Merged [fc1_latent; shared_w1; shared_w3] FP8 GEMM -> z_view [T, 2048] + shared_view
        #   2) DeepGEMM fp8_fp4_mega_moe(activation="situ") on latent z_view -> routed [T, 2048]
        #      (0-token idle DP ranks still enter the collective to match peer ranks)
        #   3) External forward_post_routed(routed, shared_view):
        #      fused_rmsnorm_fp8_quant_1x128 + fused_situ_glu_fp8_quant + K-merged [fc2_latent, shared_w2]
        if self._mega_moe_enabled:
            if num_tokens == 0:
                empty_z = torch.empty(
                    (0, self.latent_dim), device=x_2d.device, dtype=torch.bfloat16
                )
                empty_probs = torch.empty(
                    (0, self.topk), device=x_2d.device, dtype=torch.float32
                )
                empty_ids = torch.empty(
                    (0, self.topk), device=x_2d.device, dtype=torch.int32
                )
                self._forward_routed_mega_moe(
                    empty_z, empty_probs, empty_ids, is_decode=is_decode
                )
                return torch.empty(
                    orig_shape, device=x_bf16.device, dtype=torch.bfloat16
                )
            probs, top_indices = self._resolve_routing(
                x_2d, num_tokens, routing_override
            )
            proj_out = self._project_fc1_shared(x_2d, num_tokens, x_prequant)
            z_view = proj_out[:, : self.latent_dim]
            shared_view = (
                proj_out[:, self.latent_dim_padded :] if self.has_shared else None
            )
            routed = self._forward_routed_mega_moe(
                z_view, probs, top_indices, is_decode=is_decode
            )
            y = self.forward_post_routed(routed, shared_view)
            return y.view(orig_shape)

        # DP+EP path: dispatch latent z to owning EP ranks, combine BEFORE latent_norm.
        if self.dp_ep_dispatcher is not None:
            if self._should_use_overlapped_dp_ep_prefill(
                num_tokens, is_decode=is_decode
            ):
                y = self._forward_dp_ep_prefill_overlapped(
                    x_2d,
                    routing_override=routing_override,
                    x_prequant=x_prequant,
                )
                return y.view(orig_shape)
            z_fp8, z_scale, shared_view, probs, top_indices = (
                self.project_input_and_route(
                    x_2d,
                    routing_override=routing_override,
                    x_prequant=x_prequant,
                )
            )
            recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle = (
                self.dp_ep_dispatcher.dispatch(z_fp8, z_scale, probs, top_indices)
            )
            use_decode_ep = self._should_use_decode(recv_z_fp8.shape[0], is_decode)
            routed_recv = self.forward_routed_experts(
                recv_z_fp8,
                recv_z_scale,
                recv_probs,
                recv_indices,
                is_decode=use_decode_ep,
                active_tokens=handle.valid_tokens,
            )
            routed = self.dp_ep_dispatcher.combine(routed_recv, handle)
            y = self.forward_post_routed(routed, shared_view)
            return y.view(orig_shape)

        use_decode = self._should_use_decode(num_tokens, is_decode)

        # Launch router + prefill histogram early before fc1_shared_w13 GEMM.
        probs, top_indices = self._resolve_routing(x_2d, num_tokens, routing_override)

        prefill_chunk_tokens = 0
        if (
            not self.is_nvfp4_routed
            and not use_decode
            and not torch.cuda.is_current_stream_capturing()
        ):
            topk_cur = int(top_indices.shape[1]) if top_indices.dim() >= 2 else 1
            align_m = self._resolve_prefill_align_m(num_tokens, topk_cur)
            max_chunk = self._max_prefill_chunk_tokens(x_2d.device, topk_cur, align_m)
            if num_tokens > max_chunk and num_tokens > 1:
                prefill_chunk_tokens = max_chunk
        prefill_hist = (
            None
            if (self.is_nvfp4_routed or use_decode or prefill_chunk_tokens > 0)
            else self._launch_prefill_histogram(top_indices)
        )

        proj_out = self._project_fc1_shared(x_2d, num_tokens, x_prequant)

        shared_view = proj_out[:, self.latent_dim_padded :] if self.has_shared else None

        # Pre-quantize shared expert into the K-fused combined [latent | shared] slice.
        prequant_combined = self._prequant_shared_view(shared_view)

        if self.is_nvfp4_routed:
            assert self._nvfp4_runner is not None
            routed = self._nvfp4_runner(
                proj_out[:, : self.latent_dim],
                probs,
                top_indices,
                out_dtype=torch.bfloat16,
            )
        else:
            z_fp8, z_scale = fp8_group_quant_1x128(
                proj_out[:, : self.latent_dim], scale_ue8m0=self.scale_ue8m0
            )
            if use_decode:
                routed = self._execute_routed_decode_masked(
                    z_fp8, z_scale, probs, top_indices
                )
            elif prefill_chunk_tokens > 0:
                routed = self._execute_routed_prefill_chunked(
                    z_fp8, z_scale, probs, top_indices, prefill_chunk_tokens
                )
            else:
                assert prefill_hist is not None
                routed = self._execute_routed_prefill_from_histogram(
                    z_fp8, z_scale, probs, *prefill_hist
                )

        # CRITICAL: reduce routed [T, latent] across EP BEFORE non-linear latent_norm!
        if self.ep_size > 1:
            if routed_reduce_fn is not None:
                routed = routed_reduce_fn(routed)
            elif self.dp_size > 1:
                raise RuntimeError(
                    "ERNIE55_DP_EP_DISPATCHER_REQUIRED: non-MegaMoE DP+EP "
                    f"(ep_size={self.ep_size}, dp_size={self.dp_size}) requires "
                    "dp_ep_dispatcher or routed_reduce_fn (raw ep_group all_reduce "
                    "cannot combine different per-DP batches)"
                )
            elif self.ep_group is not None:
                dist.all_reduce(routed, op=dist.ReduceOp.SUM, group=self.ep_group)

        y = self.forward_post_routed(
            routed, shared_view, prequant_combined=prequant_combined
        )
        return y.view(orig_shape)
