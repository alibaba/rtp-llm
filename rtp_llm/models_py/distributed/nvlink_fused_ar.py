from __future__ import annotations

import functools
import logging
import math
import weakref
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn

_MAX_DECODE_ROWS = 128
_MAX_HIDDEN = 8192
_ACTIVE_TP_SIZE = 0
_LOGGED_SP_NCCL = False
_WARNED_SP_NCCL_COALESCE_FALLBACK = False
_SP_TRITON_FINALIZE_MIN_M = 6000
_SP_SCRATCH_POOL: Dict[Tuple[Any, ...], torch.Tensor] = {}
_SP_BASE_WS: Dict[Tuple[int, int, int], List[Any]] = {}
_SP_BA_WS: Dict[Tuple[int, int, int], List[Any]] = {}
_COMPUTE_OPS_CACHE: Any = None
_EXEC_OPS_CACHE: Any = None
_NVLINK_AR_READY_FN: Any = None
_COLLECTIVE_TORCH_CACHE: Any = None
_RTP_LLM_OPS_CACHE: Any = None
_RMS_NORM_CLASSES_CACHE: Any = None
_TP_GROUP_INFO_CACHE: Dict[int, Tuple[Any, int, int]] = {}


def _is_sm90_device(device: Optional[torch.device] = None) -> bool:
    try:
        if not torch.cuda.is_available() or torch.version.hip is not None:
            return False
        if device is not None and getattr(device, "type", None) != "cuda":
            return False
        target = device if device is not None else torch.cuda.current_device()
        return torch.cuda.get_device_capability(target) == (9, 0)
    except Exception:
        return False


def _is_sm90_plus_device(device: Optional[torch.device] = None) -> bool:
    try:
        if not torch.cuda.is_available() or torch.version.hip is not None:
            return False
        if device is not None and getattr(device, "type", None) != "cuda":
            return False
        target = device if device is not None else torch.cuda.current_device()
        return torch.cuda.get_device_capability(target) >= (9, 0)
    except Exception:
        return False


def _get_compute_ops():
    global _COMPUTE_OPS_CACHE
    if _COMPUTE_OPS_CACHE is not None:
        return _COMPUTE_OPS_CACHE
    try:
        import rtp_llm.ops.compute_ops as compute_ops

        if hasattr(compute_ops, "nvlink_ar_create_handle"):
            _COMPUTE_OPS_CACHE = compute_ops
            return compute_ops
    except Exception:
        pass
    try:
        import librtp_compute_ops

        if hasattr(librtp_compute_ops, "rtp_llm_ops"):
            _COMPUTE_OPS_CACHE = librtp_compute_ops.rtp_llm_ops
            return _COMPUTE_OPS_CACHE
        _COMPUTE_OPS_CACHE = librtp_compute_ops
        return librtp_compute_ops
    except Exception:
        return None


def _get_exec_ops():
    global _EXEC_OPS_CACHE
    if _EXEC_OPS_CACHE is not None:
        return _EXEC_OPS_CACHE
    try:
        import rtp_llm.ops.compute_ops as compute_ops

        if hasattr(compute_ops, "set_nvlink_argmax_fn"):
            _EXEC_OPS_CACHE = compute_ops
            return compute_ops
    except Exception:
        pass
    try:
        import librtp_compute_ops

        if hasattr(librtp_compute_ops, "set_nvlink_argmax_fn"):
            _EXEC_OPS_CACHE = librtp_compute_ops
            return librtp_compute_ops
    except Exception:
        pass
    return _get_compute_ops()


def _get_rtp_llm_ops():
    global _RTP_LLM_OPS_CACHE
    if _RTP_LLM_OPS_CACHE is not None:
        return _RTP_LLM_OPS_CACHE
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    _RTP_LLM_OPS_CACHE = rtp_llm_ops
    return rtp_llm_ops


def _get_rms_norm_classes():
    global _RMS_NORM_CLASSES_CACHE
    if _RMS_NORM_CLASSES_CACHE is not None:
        return _RMS_NORM_CLASSES_CACHE
    from rtp_llm.models_py.modules.base.cuda.norm import (
        RMSResNorm,
        _rms_res_norm_fp8_quant_cuda,
    )

    _RMS_NORM_CLASSES_CACHE = (RMSResNorm, _rms_res_norm_fp8_quant_cuda)
    return _RMS_NORM_CLASSES_CACHE


def prefill_sp_nccl_enabled(device: Optional[torch.device] = None) -> bool:
    return _is_sm90_device(device)


def _prefill_sp_nccl_min_m(tp_size: int) -> int:
    return 3500 if tp_size >= 4 else 6000


def _resolve_tp_group():
    global _COLLECTIVE_TORCH_CACHE
    collective_torch = _COLLECTIVE_TORCH_CACHE
    if collective_torch is None:
        from rtp_llm.models_py.distributed import collective_torch

        _COLLECTIVE_TORCH_CACHE = collective_torch

    if getattr(collective_torch, "_initialized", False):
        return collective_torch._get_group(collective_torch.Group.TP)
    return dist.group.WORLD


def _resolve_tp_group_info() -> Tuple[Any, int, int]:
    tp_group = _resolve_tp_group()
    gid = id(tp_group)
    cached = _TP_GROUP_INFO_CACHE.get(gid)
    if cached is not None and cached[0]() is tp_group:
        return tp_group, cached[1], cached[2]
    tp_size = dist.get_world_size(tp_group)
    tp_rank = dist.get_group_rank(tp_group, dist.get_rank())
    try:
        ref = weakref.ref(tp_group)
        _TP_GROUP_INFO_CACHE[gid] = (ref, tp_size, tp_rank)
    except TypeError:
        pass
    return tp_group, tp_size, tp_rank


def nvlink_ar_is_ready() -> bool:
    global _NVLINK_AR_READY_FN
    fn = _NVLINK_AR_READY_FN
    if fn is None:
        ops = _get_compute_ops()
        fn = getattr(ops, "nvlink_ar_is_ready", None) if ops is not None else None
        if not callable(fn):
            return False
        _NVLINK_AR_READY_FN = fn
    return bool(fn())


def get_nvlink_tp_size() -> int:
    return _ACTIVE_TP_SIZE


def init_nvlink_fused_ar(
    process_group: Optional[torch.distributed.ProcessGroup],
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    force: bool = False,
) -> bool:
    """Initialize intra-node CUDA-IPC P2P workspace for NVLink argmax gather and P2P tail."""
    if not force and not _is_sm90_plus_device(device):
        return False
    if (
        tp_size not in (2, 4, 8)
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        return False
    if process_group is None or not dist.is_initialized():
        return False

    ops = _get_compute_ops()
    if ops is None:
        return False
    required = (
        "nvlink_ar_create_handle",
        "nvlink_ar_connect_peers",
        "nvlink_ar_destroy",
        "nvlink_ar_is_ready",
    )
    if not all(hasattr(ops, name) for name in required):
        return False

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    local_ok = False
    try:
        local_pkt_cpu = ops.nvlink_ar_create_handle(
            int(tp_rank), int(tp_size), int(dev_idx)
        )
        local_pkt_gpu = local_pkt_cpu.to(device=device)
        all_pkts_gpu = torch.empty(
            (tp_size, local_pkt_cpu.numel()), dtype=torch.uint8, device=device
        )
        torch.distributed.all_gather_into_tensor(
            all_pkts_gpu, local_pkt_gpu, group=process_group
        )
        all_pkts_cpu = all_pkts_gpu.cpu().contiguous().view(-1)
        local_ok = bool(
            ops.nvlink_ar_connect_peers(
                all_pkts_cpu, int(tp_rank), int(tp_size), int(dev_idx)
            )
        )
    except Exception as exc:
        logging.warning(
            "[rank tp=%d/%d] init_nvlink_fused_ar failed, falling back: %s",
            tp_rank,
            tp_size,
            exc,
        )
        local_ok = False

    global_ok = False
    try:
        flag = torch.tensor(
            [1 if local_ok else 0], dtype=torch.int32, device=device
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=process_group)
        global_ok = int(flag.item()) == 1
    except Exception as exc:
        logging.warning(
            "[rank tp=%d/%d] init_nvlink_fused_ar consensus failed, falling back: %s",
            tp_rank,
            tp_size,
            exc,
        )
        global_ok = False

    global _ACTIVE_TP_SIZE
    if not global_ok:
        _ACTIVE_TP_SIZE = 0
        try:
            ops.nvlink_ar_destroy()
        except Exception:
            pass
        logging.warning(
            "[rank tp=%d/%d] P2P IPC not available across TP peers, falling back.",
            tp_rank,
            tp_size,
        )
        return False

    _ACTIVE_TP_SIZE = int(tp_size)

    exec_ops = _get_exec_ops()
    if (
        exec_ops is not None
        and hasattr(exec_ops, "set_nvlink_argmax_fn")
        and hasattr(ops, "nvlink_ipc_argmax_gather_fn_ptr")
    ):
        exec_ops.set_nvlink_argmax_fn(ops.nvlink_ipc_argmax_gather_fn_ptr())

    logging.info(
        "[rank tp=%d/%d dev=%d] initialized NVLink CUDA-IPC workspace "
        "(p2p_tail=%s, dist_argmax=True)",
        tp_rank,
        tp_size,
        dev_idx,
        _is_sm90_device(device),
    )
    return True


def clear_prefill_sp_nccl_scratch_pool() -> None:
    _SP_SCRATCH_POOL.clear()
    _SP_BASE_WS.clear()
    _SP_BA_WS.clear()


def _grow_sp_ws_slot(
    ws: List[Any],
    idx: int,
    pool_key: Tuple[Any, ...],
    rows: int,
    cols: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    buf = torch.empty((rows, cols), dtype=dtype, device=device)
    ws[idx] = buf
    ws[idx + 1] = rows
    _SP_SCRATCH_POOL[pool_key] = buf
    return buf


def _get_sp_base_ws(dev_idx: int, k: int, ngroups: int) -> List[Any]:
    key = (dev_idx, k, ngroups)
    ws = _SP_BASE_WS.get(key)
    if ws is None:
        # [x_shard, cap, s_row_full, cap, s_s_row, cap, x_padded, cap, tail_sum, cap]
        ws = [None, 0, None, 0, None, 0, None, 0, None, 0]
        _SP_BASE_WS[key] = ws
    return ws


def _get_sp_ba_ws(dev_idx: int, k: int, ba_full_dim: int) -> List[Any]:
    key = (dev_idx, k, ba_full_dim)
    ws = _SP_BA_WS.get(key)
    if ws is None:
        # [ba_shard, cap, ba_full, cap]
        ws = [None, 0, None, 0]
        _SP_BA_WS[key] = ws
    return ws


def destroy_nvlink_fused_ar() -> None:
    global _ACTIVE_TP_SIZE, _COMPUTE_OPS_CACHE, _EXEC_OPS_CACHE
    global _NVLINK_AR_READY_FN, _COLLECTIVE_TORCH_CACHE, _RTP_LLM_OPS_CACHE
    global _RMS_NORM_CLASSES_CACHE
    _ACTIVE_TP_SIZE = 0
    clear_prefill_sp_nccl_scratch_pool()
    _TP_GROUP_INFO_CACHE.clear()
    ops = _get_compute_ops()
    _COMPUTE_OPS_CACHE = None
    _EXEC_OPS_CACHE = None
    _NVLINK_AR_READY_FN = None
    _COLLECTIVE_TORCH_CACHE = None
    _RTP_LLM_OPS_CACHE = None
    _RMS_NORM_CLASSES_CACHE = None
    if ops is None:
        return
    try:
        exec_ops = _get_exec_ops()
        if exec_ops is not None and hasattr(exec_ops, "set_nvlink_argmax_fn"):
            exec_ops.set_nvlink_argmax_fn(0)
        if hasattr(ops, "nvlink_ar_destroy"):
            ops.nvlink_ar_destroy()
    except Exception:
        pass


def _valid_bf16_2d(
    tensor: torch.Tensor, expected_rows: int, expected_cols: int, dev: torch.device
) -> bool:
    return (
        tensor.is_cuda
        and tensor.device == dev
        and tensor.dtype == torch.bfloat16
        and tensor.ndim == 2
        and tensor.shape[0] == expected_rows
        and tensor.shape[1] == expected_cols
        and tensor.stride(1) == 1
        and tensor.stride(0) % 8 == 0
        and (expected_rows == 0 or tensor.data_ptr() % 16 == 0)
        and not tensor.requires_grad
    )


_SP_TRITON_KERNELS = None
_SP_TRITON_TRIED = False


def _get_sp_triton_kernels():
    global _SP_TRITON_KERNELS, _SP_TRITON_TRIED
    if _SP_TRITON_TRIED:
        return _SP_TRITON_KERNELS
    _SP_TRITON_TRIED = True
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None

    @triton.jit
    def _pad_u16_1d_kernel(
        src_ptr,
        dst_ptr,
        valid_elems,
        total_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        in_dst = offs < total_elems
        in_src = offs < valid_elems
        vals = tl.load(src_ptr + offs, mask=in_src, other=0)
        tl.store(dst_ptr + offs, vals, mask=in_dst)

    @triton.jit
    def _row2col_finalize_scales_kernel(
        src_ptr,
        dst_ptr,
        m,
        m_aligned,
        ngroups,
        src_stride_r,
        src_stride_c,
        BLOCK_M: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        r_in_aligned = r < m_aligned
        r_in_valid = r < m
        g_in = g < ngroups
        load_mask = r_in_valid[:, None] & g_in[None, :]
        store_mask = r_in_aligned[:, None] & g_in[None, :]
        vals = tl.load(
            src_ptr + r[:, None] * src_stride_r + g[None, :] * src_stride_c,
            mask=load_mask,
            other=0.0,
        )
        tl.store(dst_ptr + g[None, :] * m_aligned + r[:, None], vals, mask=store_mask)

    _SP_TRITON_KERNELS = (
        triton,
        _pad_u16_1d_kernel,
        _row2col_finalize_scales_kernel,
    )
    return _SP_TRITON_KERNELS


@functools.lru_cache(maxsize=256)
def _sp_padded_rows(m: int, tp_size: int) -> int:
    if m <= 0:
        return 0
    align = math.lcm(tp_size, 4)
    m_pad = ((m + align - 1) // align) * align
    # Keep sharded residual row count distinct from m so residual.shape[0] != m
    # unambiguously marks sharded residuals across qwen3_next and materialize helpers.
    if tp_size > 1 and (m_pad // tp_size) == m:
        m_pad += align
    return m_pad


@functools.lru_cache(maxsize=256)
def _sp_p2p_tail_res_rows(m: int, tp_size: int) -> int:
    if m <= 0:
        return 0
    if m < tp_size or (m % tp_size) == 0:
        return m // tp_size
    m_s = m // tp_size
    rem = m % tp_size
    legacy_shard_rows = m_s + rem
    m_pad = _sp_padded_rows(m, tp_size)
    m_s_pad = m_pad // tp_size
    two_shot_rows = (m + tp_size - 1) // tp_size
    forbidden = {m, m_pad, m_s_pad, two_shot_rows, legacy_shard_rows}
    rows = legacy_shard_rows + 1
    while rows in forbidden:
        rows += 1
    return rows


def _get_flashinfer_tail_comm(tp_group, tail_x: torch.Tensor):
    comm = None
    try:
        from rtp_llm.models_py.distributed import all_reduce as _all_reduce_mod

        comm = _all_reduce_mod.get_all_reduce()
    except Exception:
        comm = None
    if comm is None:
        try:
            from rtp_llm.models_py.distributed import flashinfer_all_reduce as _fi_mod

            comm = _fi_mod.get_flashinfer_allreduce()
        except Exception:
            comm = None
    if comm is None or getattr(comm, "disabled", False):
        return None
    comm_group = getattr(comm, "group", None)
    if comm_group is not None and comm_group is not tp_group:
        return None
    should_use = getattr(comm, "should_use", None)
    if not callable(should_use):
        return None
    if not (
        callable(getattr(comm, "all_reduce_into", None))
        or callable(getattr(comm, "all_reduce", None))
    ):
        return None
    try:
        if not should_use(tail_x):
            return None
    except Exception:
        return None
    return comm


def _select_p2p_tail_backend(
    tp_group,
    hidden_states: torch.Tensor,
    m: int,
    tp_size: int,
) -> Optional[Tuple[str, Any]]:
    rem = m % tp_size
    if rem <= 0 or m < tp_size or rem > _MAX_DECODE_ROWS:
        return None
    if nvlink_ar_is_ready():
        ops = _get_compute_ops()
        if ops is not None and hasattr(ops, "nvlink_fused_ar_res_norm_quant"):
            return ("nvlink", ops)
    tail_x = hidden_states[m - rem :]
    fi_comm = _get_flashinfer_tail_comm(tp_group, tail_x)
    if fi_comm is not None:
        return ("flashinfer", fi_comm)
    return None


def _fast_pad_bf16(
    src: torch.Tensor,
    dst: torch.Tensor,
    m: int,
    m_pad: int,
    k: int,
) -> None:
    if m == m_pad:
        if src.data_ptr() != dst.data_ptr():
            dst[:m].copy_(src)
        return
    kernels = _get_sp_triton_kernels()
    if (
        kernels is not None
        and src.is_contiguous()
        and dst.is_contiguous()
        and src.dtype == torch.bfloat16
        and dst.dtype == torch.bfloat16
    ):
        triton, pad_kernel, _ = kernels
        valid_elems = m * k
        total_elems = m_pad * k
        block = 2048
        grid = (triton.cdiv(total_elems, block),)
        pad_kernel[grid](
            src.view(torch.uint16),
            dst.view(torch.uint16),
            valid_elems,
            total_elems,
            BLOCK_SIZE=block,
            num_warps=8,
        )
        return
    dst[:m].copy_(src)
    dst[m:].zero_()


def _fast_col2row_scales(
    s_s_col: torch.Tensor,
    s_s_row_dst: torch.Tensor,
) -> torch.Tensor:
    if s_s_col.is_contiguous():
        return s_s_col
    s_s_row_dst.copy_(s_s_col)
    return s_s_row_dst


def _extract_sp_ba_local(
    ba_full: torch.Tensor,
    m: int,
    tp_rank: int,
    ba_local_dim: int,
    dev: torch.device,
) -> torch.Tensor:
    if m <= 0:
        return torch.empty((0, ba_local_dim), dtype=torch.bfloat16, device=dev)
    col_offset = tp_rank * ba_local_dim
    return ba_full[:m, col_offset : col_offset + ba_local_dim].clone(
        memory_format=torch.contiguous_format
    )


def probe_prefill_sp_nccl(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm: Optional[nn.Module],
    consumer: Optional[nn.Module],
    tp_size: int,
    enable_fusion: bool,
) -> Optional[Dict[str, Any]]:
    """Checks whether (norm, consumer) should run via NCCL 2-shot Prefill SP."""
    if (
        not prefill_sp_nccl_enabled(hidden_states.device)
        or tp_size not in (2, 4, 8)
        or not enable_fusion
        or not dist.is_initialized()
        or not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.is_current_stream_capturing()
        or hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.requires_grad
        or not hidden_states.is_contiguous()
        or hidden_states.stride(1) != 1
        or hidden_states.stride(0) % 8 != 0
        or hidden_states.data_ptr() % 16 != 0
    ):
        return None
    m, k = hidden_states.shape
    if m < _prefill_sp_nccl_min_m(tp_size) or k <= 0 or k > _MAX_HIDDEN or k % 128 != 0:
        return None

    RMSResNorm, _rms_res_norm_fp8_quant_cuda = _get_rms_norm_classes()

    if _rms_res_norm_fp8_quant_cuda is None or not isinstance(norm, RMSResNorm):
        return None
    weight = norm.weight.data
    if (
        not weight.is_cuda
        or weight.device != hidden_states.device
        or weight.dtype != torch.bfloat16
        or weight.ndim != 1
        or weight.shape[0] != k
        or weight.stride(0) != 1
        or weight.data_ptr() % 16 != 0
        or weight.requires_grad
    ):
        return None

    if consumer is None or not callable(
        getattr(consumer, "forward_quantized_input", None)
    ):
        return None
    supports_fp32 = getattr(consumer, "supports_forward_quantized_fp32", None)
    if not (callable(supports_fp32) and supports_fp32(m, k)):
        return None

    needs_bf16 = bool(getattr(consumer, "needs_quantized_bf16_input", False))
    if needs_bf16:
        can_rep_ba = getattr(consumer, "can_use_replicated_ba_weight", None)
        if not (callable(can_rep_ba) and can_rep_ba()):
            return None

    res_sharded = False
    if residual is not None:
        m_pad = _sp_padded_rows(m, tp_size)
        m_s_pad = m_pad // tp_size
        rem = m % tp_size
        m_s = m // tp_size
        legacy_shard_rows = m_s + rem
        if residual.shape[0] == m_s_pad:
            res_sharded = _valid_bf16_2d(residual, m_s_pad, k, hidden_states.device)
            if not res_sharded:
                return None
        elif (
            rem > 0
            and m >= tp_size
            and residual.shape[0]
            == (p2p_tail_rows := _sp_p2p_tail_res_rows(m, tp_size))
        ):
            res_sharded = _valid_bf16_2d(
                residual, p2p_tail_rows, k, hidden_states.device
            )
            if not res_sharded:
                return None
        elif residual.shape[0] == legacy_shard_rows and legacy_shard_rows < m:
            res_sharded = _valid_bf16_2d(
                residual, legacy_shard_rows, k, hidden_states.device
            )
            if not res_sharded:
                return None
        elif residual.shape[0] == m_pad:
            if not _valid_bf16_2d(residual, m_pad, k, hidden_states.device):
                return None
        elif not _valid_bf16_2d(residual, m, k, hidden_states.device):
            return None

    return {
        "mode": "sp_nccl",
        "tp_size": tp_size,
        "needs_bf16": needs_bf16,
        "residual_is_sharded": res_sharded,
    }


def _materialize_sp_any_residual(
    residual: torch.Tensor,
    m: int,
    m_pad: int,
    tp_size: int,
    tp_group,
    dev: torch.device,
) -> torch.Tensor:
    if residual.shape[0] in (m, m_pad):
        return residual
    m_s_pad = m_pad // tp_size
    if residual.shape[0] == m_s_pad:
        full_padded = torch.empty(
            (m_pad, residual.shape[1]), dtype=residual.dtype, device=dev
        )
        dist.all_gather_into_tensor(full_padded, residual.contiguous(), group=tp_group)
        return full_padded[:m]
    rem = m % tp_size
    m_main = m - rem
    m_s = m_main // tp_size
    p2p_tail_rows = _sp_p2p_tail_res_rows(m, tp_size)
    legacy_shard_rows = m_s + rem
    if (rem > 0 and m >= tp_size and residual.shape[0] == p2p_tail_rows) or (
        residual.shape[0] == legacy_shard_rows and legacy_shard_rows < m
    ):
        full = torch.empty((m, residual.shape[1]), dtype=residual.dtype, device=dev)
        if m_main > 0:
            dist.all_gather_into_tensor(
                full[:m_main], residual[:m_s].contiguous(), group=tp_group
            )
        if rem > 0:
            full[m_main:].copy_(residual[m_s : m_s + rem])
        return full
    mat = maybe_materialize_sharded_residual(residual, m)
    assert mat is not None
    return mat


def _prepare_sp_sharded_residual(
    residual: Optional[torch.Tensor],
    m: int,
    m_s_pad: int,
    k: int,
    tp_rank: int,
    tp_size: int,
    tp_group,
    dev: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    # Never pool res_packed: it stays live across decoder layers in residual.
    if residual is None:
        return None, None
    if residual.shape[0] == m_s_pad:
        return residual, residual

    m_pad = m_s_pad * tp_size
    src_full = _materialize_sp_any_residual(residual, m, m_pad, tp_size, tp_group, dev)

    res_packed = torch.empty((m_s_pad, k), dtype=torch.bfloat16, device=dev)
    row_start = tp_rank * m_s_pad
    valid_src_rows = min(m, src_full.shape[0])
    if row_start >= valid_src_rows:
        res_packed.zero_()
    else:
        valid_count = min(m_s_pad, valid_src_rows - row_start)
        res_packed[:valid_count].copy_(src_full[row_start : row_start + valid_count])
        if valid_count < m_s_pad:
            res_packed[valid_count:].zero_()
    return res_packed, res_packed


def _prepare_sp_p2p_tail_residual(
    residual: Optional[torch.Tensor],
    m: int,
    m_main: int,
    m_s: int,
    rem: int,
    res_rows: int,
    k: int,
    tp_rank: int,
    tp_size: int,
    tp_group,
    dev: torch.device,
) -> torch.Tensor:
    if residual is None:
        return torch.zeros((res_rows, k), dtype=torch.bfloat16, device=dev)
    if residual.shape[0] == res_rows:
        return residual

    m_pad = _sp_padded_rows(m, tp_size)
    src_full = _materialize_sp_any_residual(residual, m, m_pad, tp_size, tp_group, dev)

    res_packed = torch.empty((res_rows, k), dtype=torch.bfloat16, device=dev)
    res_packed[:m_s].copy_(src_full[tp_rank * m_s : (tp_rank + 1) * m_s])
    res_packed[m_s : m_s + rem].copy_(src_full[m_main:m])
    if res_rows > m_s + rem:
        res_packed[m_s + rem :].zero_()
    return res_packed


def _issue_sp_allgathers(
    tp_group,
    q_full_u8_padded: torch.Tensor,
    q_s: torch.Tensor,
    s_row_full: torch.Tensor,
    s_s_row: torch.Tensor,
    ba_full: Optional[torch.Tensor],
    ba_shard: Optional[torch.Tensor],
) -> None:
    dist.all_gather_into_tensor(q_full_u8_padded, q_s.view(torch.uint8), group=tp_group)
    dist.all_gather_into_tensor(s_row_full, s_s_row, group=tp_group)
    if ba_shard is not None:
        assert ba_full is not None
        dist.all_gather_into_tensor(ba_full, ba_shard, group=tp_group)


def _clear_coalesce_state(tp_group) -> None:
    try:
        from torch.distributed import distributed_c10d as _c10d

        cstate = getattr(getattr(_c10d, "_world", None), "pg_coalesce_state", None)
        if isinstance(cstate, dict):
            cstate.pop(tp_group, None)
    except Exception:
        pass


def _gather_sp_payload(
    tp_group,
    q_full_u8_padded: torch.Tensor,
    q_s: torch.Tensor,
    s_row_full: torch.Tensor,
    s_s_row: torch.Tensor,
    ba_full: Optional[torch.Tensor],
    ba_shard: Optional[torch.Tensor],
) -> None:
    global _WARNED_SP_NCCL_COALESCE_FALLBACK
    coalesce_mgr = getattr(dist, "_coalescing_manager", None)
    if callable(coalesce_mgr):
        try:
            with coalesce_mgr(tp_group, async_ops=True) as cm:
                _issue_sp_allgathers(
                    tp_group,
                    q_full_u8_padded,
                    q_s,
                    s_row_full,
                    s_s_row,
                    ba_full,
                    ba_shard,
                )
            cm.wait()
            return
        except Exception as exc:
            _clear_coalesce_state(tp_group)
            if not _WARNED_SP_NCCL_COALESCE_FALLBACK:
                _WARNED_SP_NCCL_COALESCE_FALLBACK = True
                logging.warning(
                    "prefill_sp_nccl coalesced all_gather failed; "
                    "falling back to sequential all_gather: %s",
                    exc,
                )
    _issue_sp_allgathers(
        tp_group, q_full_u8_padded, q_s, s_row_full, s_s_row, ba_full, ba_shard
    )


def _finalize_sp_scales(
    s_row_full: torch.Tensor,
    m: int,
    m_aligned: int,
    ngroups: int,
    dev: torch.device,
) -> torch.Tensor:
    if m <= 0:
        return torch.empty((ngroups, 1), dtype=torch.float32, device=dev)[:, :0].t()
    if (
        m >= _SP_TRITON_FINALIZE_MIN_M
        and s_row_full.is_cuda
        and s_row_full.dtype == torch.float32
        and ngroups > 0
        and s_row_full.shape[0] >= m
    ):
        kernels = _get_sp_triton_kernels()
        if kernels is not None:
            triton, _, row2col_kernel = kernels
            s_col_storage = torch.empty(
                (ngroups, m_aligned), dtype=torch.float32, device=dev
            )
            block_m = 32
            block_g = 16
            grid = (triton.cdiv(m_aligned, block_m), triton.cdiv(ngroups, block_g))
            row2col_kernel[grid](
                s_row_full,
                s_col_storage,
                m,
                m_aligned,
                ngroups,
                s_row_full.stride(0),
                s_row_full.stride(1),
                BLOCK_M=block_m,
                BLOCK_G=block_g,
                num_warps=4,
            )
            return s_col_storage[:, :m].t()
    if s_row_full.shape[0] >= m_aligned:
        if m < m_aligned:
            s_row_full[m:m_aligned].zero_()
        s_col_storage = (
            s_row_full[:m_aligned].t().clone(memory_format=torch.contiguous_format)
        )
        return s_col_storage[:, :m].t()
    s_col_storage = torch.empty((ngroups, m_aligned), dtype=torch.float32, device=dev)
    s_col_storage[:, :m].copy_(s_row_full[:m].t())
    s_col_storage[:, m:].zero_()
    return s_col_storage[:, :m].t()


def _exec_p2p_tail(
    tail_backend: Tuple[str, Any],
    tail_x: torch.Tensor,
    res_tail_in: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    needs_bf16: bool,
    q_tail_dst_u8: torch.Tensor,
    s_tail_dst_row: torch.Tensor,
    w_ba_full_t: Optional[torch.Tensor],
    ba_tail_dst: Optional[torch.Tensor],
    base_ws: List[Any],
    dev_idx: int,
    rem: int,
    k: int,
    dev: torch.device,
    rtp_llm_ops,
) -> None:
    backend_kind, backend_obj = tail_backend
    if backend_kind == "nvlink":
        q_t, s_t, bf16_t, _ = backend_obj.nvlink_fused_ar_res_norm_quant(
            tail_x, res_tail_in, weight, eps, needs_bf16, False, False
        )
    else:
        all_reduce_into = getattr(backend_obj, "all_reduce_into", None)
        if callable(all_reduce_into):
            tail_sum = (
                (base_ws[8] if base_ws[9] == rem else base_ws[8][:rem])
                if base_ws[9] >= rem
                else _grow_sp_ws_slot(
                    base_ws, 8, (dev_idx, k, "tail_sum"), rem, k, torch.bfloat16, dev
                )
            )
            all_reduce_into(tail_x, tail_sum)
        else:
            tail_sum = backend_obj.all_reduce(tail_x)
        q_t, s_t, bf16_t, _ = rtp_llm_ops.rms_res_norm_fp8_quant(
            tail_sum, res_tail_in, weight, eps, needs_bf16, False
        )
    q_tail_dst_u8.copy_(q_t.view(torch.uint8))
    s_tail_dst_row.copy_(s_t)
    if needs_bf16:
        assert (
            bf16_t is not None and w_ba_full_t is not None and ba_tail_dst is not None
        )
        torch.mm(bf16_t, w_ba_full_t, out=ba_tail_dst)


def _run_prefill_sp_nccl_p2p_tail(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    needs_bf16: bool,
    consumer: Optional[nn.Module],
    tp_group,
    tp_size: int,
    tp_rank: int,
    m: int,
    k: int,
    dev: torch.device,
    dev_idx: int,
    tail_backend: Tuple[str, Any],
    rtp_llm_ops,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    rem = m % tp_size
    m_main = m - rem
    m_s = m_main // tp_size
    ngroups = k // 128
    m_aligned = ((m + 3) // 4) * 4
    res_rows = _sp_p2p_tail_res_rows(m, tp_size)

    res_packed = _prepare_sp_p2p_tail_residual(
        residual, m, m_main, m_s, rem, res_rows, k, tp_rank, tp_size, tp_group, dev
    )
    res_main_in = res_packed[:m_s]
    res_tail_in = res_packed[m_s : m_s + rem]

    base_ws = _get_sp_base_ws(dev_idx, k, ngroups)
    s_row_full = (
        (base_ws[2] if base_ws[3] == m_aligned else base_ws[2][:m_aligned])
        if base_ws[3] >= m_aligned
        else _grow_sp_ws_slot(
            base_ws,
            2,
            (dev_idx, ngroups, "s_row_full"),
            m_aligned,
            ngroups,
            torch.float32,
            dev,
        )
    )
    x_shard = (
        (base_ws[0] if base_ws[1] == m_s else base_ws[0][:m_s])
        if base_ws[1] >= m_s
        else _grow_sp_ws_slot(
            base_ws, 0, (dev_idx, k, "x_shard"), m_s, k, torch.bfloat16, dev
        )
    )
    s_s_row_buf = (
        (base_ws[4] if base_ws[5] == m_s else base_ws[4][:m_s])
        if base_ws[5] >= m_s
        else _grow_sp_ws_slot(
            base_ws, 4, (dev_idx, ngroups, "s_s_row"), m_s, ngroups, torch.float32, dev
        )
    )

    w_ba_full_t: Optional[torch.Tensor] = None
    ba_full_dim = 0
    ba_shard: Optional[torch.Tensor] = None
    ba_full: Optional[torch.Tensor] = None
    if needs_bf16:
        assert consumer is not None
        w_ba_full = consumer.get_replicated_ba_weight()
        ba_full_dim = w_ba_full.shape[0]
        w_ba_full_t = w_ba_full.t()
        ba_ws = _get_sp_ba_ws(dev_idx, k, ba_full_dim)
        ba_shard = (
            (ba_ws[0] if ba_ws[1] == m_s else ba_ws[0][:m_s])
            if ba_ws[1] >= m_s
            else _grow_sp_ws_slot(
                ba_ws,
                0,
                (dev_idx, (k, ba_full_dim), "ba_shard"),
                m_s,
                ba_full_dim,
                torch.bfloat16,
                dev,
            )
        )
        ba_full = (
            (ba_ws[2] if ba_ws[3] == m else ba_ws[2][:m])
            if ba_ws[3] >= m
            else _grow_sp_ws_slot(
                ba_ws,
                2,
                (dev_idx, (k, ba_full_dim), "ba_full"),
                m,
                ba_full_dim,
                torch.bfloat16,
                dev,
            )
        )

    q_full_u8 = torch.empty((m, k), dtype=torch.uint8, device=dev)

    dist.reduce_scatter_tensor(
        x_shard, hidden_states[:m_main], op=dist.ReduceOp.SUM, group=tp_group
    )
    q_s, s_s_col, bf16_s, _ = rtp_llm_ops.rms_res_norm_fp8_quant(
        x_shard, res_main_in, weight, eps, needs_bf16, False
    )
    if needs_bf16:
        assert bf16_s is not None and w_ba_full_t is not None and ba_shard is not None
        torch.mm(bf16_s, w_ba_full_t, out=ba_shard)
    s_s_row = _fast_col2row_scales(s_s_col, s_s_row_buf)

    _gather_sp_payload(
        tp_group,
        q_full_u8[:m_main],
        q_s,
        s_row_full[:m_main],
        s_s_row,
        ba_full[:m_main] if ba_full is not None else None,
        ba_shard,
    )

    _exec_p2p_tail(
        tail_backend=tail_backend,
        tail_x=hidden_states[m_main:],
        res_tail_in=res_tail_in,
        weight=weight,
        eps=eps,
        needs_bf16=needs_bf16,
        q_tail_dst_u8=q_full_u8[m_main:],
        s_tail_dst_row=s_row_full[m_main:m],
        w_ba_full_t=w_ba_full_t,
        ba_tail_dst=ba_full[m_main:] if ba_full is not None else None,
        base_ws=base_ws,
        dev_idx=dev_idx,
        rem=rem,
        k=k,
        dev=dev,
        rtp_llm_ops=rtp_llm_ops,
    )

    s_col_full = _finalize_sp_scales(s_row_full, m, m_aligned, ngroups, dev)

    ba_local: Optional[torch.Tensor] = None
    if ba_full is not None:
        ba_local = _extract_sp_ba_local(
            ba_full, m, tp_rank, ba_full_dim // tp_size, dev
        )
    return q_full_u8.view(torch.float8_e4m3fn), s_col_full, ba_local, res_packed


def run_prefill_sp_nccl(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    plan: Dict[str, Any],
    consumer: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    global _LOGGED_SP_NCCL
    rtp_llm_ops = _get_rtp_llm_ops()

    tp_group, tp_size, tp_rank = _resolve_tp_group_info()
    m, k = hidden_states.shape
    dev = hidden_states.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    needs_bf16 = bool(plan["needs_bf16"])

    if m <= 0:
        ngroups = k // 128
        q_empty = torch.empty((0, k), dtype=torch.float8_e4m3fn, device=dev)
        s_empty = _finalize_sp_scales(
            torch.empty((0, ngroups), dtype=torch.float32, device=dev),
            0,
            1,
            ngroups,
            dev,
        )
        ba_empty: Optional[torch.Tensor] = None
        if needs_bf16:
            assert consumer is not None
            w_ba_full = consumer.get_replicated_ba_weight()
            ba_local_dim = w_ba_full.shape[0] // tp_size
            ba_empty = torch.empty((0, ba_local_dim), dtype=torch.bfloat16, device=dev)
        res_empty = (
            residual
            if residual is not None
            else torch.empty((0, k), dtype=torch.bfloat16, device=dev)
        )
        return q_empty, s_empty, ba_empty, res_empty

    tail_backend = _select_p2p_tail_backend(tp_group, hidden_states, m, tp_size)
    m_pad = _sp_padded_rows(m, tp_size) if tail_backend is None else 0

    if not _LOGGED_SP_NCCL and tp_rank == 0:
        _LOGGED_SP_NCCL = True
        logging.info(
            "prefill_sp_nccl active: tp_size=%d m=%d k=%d gdn_ba=%s coalesce=%s p2p_tail=%s",
            tp_size,
            m,
            k,
            needs_bf16,
            True,
            tail_backend[0] if tail_backend is not None else "none",
        )

    if tail_backend is not None:
        return _run_prefill_sp_nccl_p2p_tail(
            hidden_states=hidden_states,
            residual=residual,
            weight=weight,
            eps=eps,
            needs_bf16=needs_bf16,
            consumer=consumer,
            tp_group=tp_group,
            tp_size=tp_size,
            tp_rank=tp_rank,
            m=m,
            k=k,
            dev=dev,
            dev_idx=dev_idx,
            tail_backend=tail_backend,
            rtp_llm_ops=rtp_llm_ops,
        )

    m_s_pad = m_pad // tp_size
    ngroups = k // 128
    m_aligned = ((m + 3) // 4) * 4

    res_packed, res_in = _prepare_sp_sharded_residual(
        residual, m, m_s_pad, k, tp_rank, tp_size, tp_group, dev
    )

    base_ws = _get_sp_base_ws(dev_idx, k, ngroups)

    if m == m_pad:
        x_in = hidden_states
    else:
        x_in = (
            (base_ws[6] if base_ws[7] == m_pad else base_ws[6][:m_pad])
            if base_ws[7] >= m_pad
            else _grow_sp_ws_slot(
                base_ws, 6, (dev_idx, k, "x_padded"), m_pad, k, torch.bfloat16, dev
            )
        )
        _fast_pad_bf16(hidden_states, x_in, m, m_pad, k)

    x_shard = (
        (base_ws[0] if base_ws[1] == m_s_pad else base_ws[0][:m_s_pad])
        if base_ws[1] >= m_s_pad
        else _grow_sp_ws_slot(
            base_ws, 0, (dev_idx, k, "x_shard"), m_s_pad, k, torch.bfloat16, dev
        )
    )
    dist.reduce_scatter_tensor(x_shard, x_in, op=dist.ReduceOp.SUM, group=tp_group)
    q_s, s_s_col, bf16_s, r_out = rtp_llm_ops.rms_res_norm_fp8_quant(
        x_shard, res_in, weight, eps, needs_bf16, False
    )
    if res_packed is None:
        res_packed = r_out

    w_ba_full: Optional[torch.Tensor] = None
    ba_full_dim = 0
    ba_shard: Optional[torch.Tensor] = None
    ba_full: Optional[torch.Tensor] = None
    if needs_bf16:
        assert consumer is not None and bf16_s is not None
        w_ba_full = consumer.get_replicated_ba_weight()
        ba_full_dim = w_ba_full.shape[0]
        ba_ws = _get_sp_ba_ws(dev_idx, k, ba_full_dim)
        ba_shard = (
            (ba_ws[0] if ba_ws[1] == m_s_pad else ba_ws[0][:m_s_pad])
            if ba_ws[1] >= m_s_pad
            else _grow_sp_ws_slot(
                ba_ws,
                0,
                (dev_idx, (k, ba_full_dim), "ba_shard"),
                m_s_pad,
                ba_full_dim,
                torch.bfloat16,
                dev,
            )
        )
        torch.mm(bf16_s, w_ba_full.t(), out=ba_shard)
        ba_full = (
            (ba_ws[2] if ba_ws[3] == m_pad else ba_ws[2][:m_pad])
            if ba_ws[3] >= m_pad
            else _grow_sp_ws_slot(
                ba_ws,
                2,
                (dev_idx, (k, ba_full_dim), "ba_full"),
                m_pad,
                ba_full_dim,
                torch.bfloat16,
                dev,
            )
        )

    # Returned tensors (q_full_u8, s_col_full, ba_local) must NOT alias pooled scratch,
    # because callers (e.g. multi-layer tests) may hold references across calls.
    q_full_u8_padded = torch.empty((m_pad, k), dtype=torch.uint8, device=dev)
    if s_s_col.is_contiguous():
        s_s_row = s_s_col
    else:
        s_s_row = (
            (base_ws[4] if base_ws[5] == m_s_pad else base_ws[4][:m_s_pad])
            if base_ws[5] >= m_s_pad
            else _grow_sp_ws_slot(
                base_ws,
                4,
                (dev_idx, ngroups, "s_s_row"),
                m_s_pad,
                ngroups,
                torch.float32,
                dev,
            )
        )
        s_s_row.copy_(s_s_col)
    s_row_full = (
        (base_ws[2] if base_ws[3] == m_pad else base_ws[2][:m_pad])
        if base_ws[3] >= m_pad
        else _grow_sp_ws_slot(
            base_ws,
            2,
            (dev_idx, ngroups, "s_row_full"),
            m_pad,
            ngroups,
            torch.float32,
            dev,
        )
    )

    _gather_sp_payload(
        tp_group, q_full_u8_padded, q_s, s_row_full, s_s_row, ba_full, ba_shard
    )

    q_full_u8 = q_full_u8_padded[:m] if m < m_pad else q_full_u8_padded
    s_col_full = _finalize_sp_scales(s_row_full, m, m_aligned, ngroups, dev)

    ba_local: Optional[torch.Tensor] = None
    if ba_full is not None:
        ba_local_dim = ba_full_dim // tp_size
        ba_local = _extract_sp_ba_local(ba_full, m, tp_rank, ba_local_dim, dev)

    return q_full_u8.view(torch.float8_e4m3fn), s_col_full, ba_local, res_packed


def maybe_materialize_sharded_residual(
    residual: Optional[torch.Tensor], total_rows: int
) -> Optional[torch.Tensor]:
    if residual is None or residual.ndim != 2 or residual.shape[0] == total_rows:
        return residual
    if total_rows <= 0:
        return torch.empty(
            (0, residual.shape[1]), dtype=residual.dtype, device=residual.device
        )
    if prefill_sp_nccl_enabled(residual.device) and dist.is_initialized():
        tp_group = _resolve_tp_group()
        tp_size = dist.get_world_size(tp_group)
        if tp_size > 1:
            m_pad = _sp_padded_rows(total_rows, tp_size)
            m_s_pad = m_pad // tp_size
            if residual.shape[0] == m_s_pad:
                full_padded = torch.empty(
                    (m_pad, residual.shape[1]),
                    dtype=residual.dtype,
                    device=residual.device,
                )
                dist.all_gather_into_tensor(
                    full_padded, residual.contiguous(), group=tp_group
                )
                return full_padded[:total_rows]
            rem = total_rows % tp_size
            m_main = total_rows - rem
            m_s = m_main // tp_size
            p2p_tail_rows = _sp_p2p_tail_res_rows(total_rows, tp_size)
            legacy_shard_rows = m_s + rem
            if rem > 0 and total_rows >= tp_size and residual.shape[0] == p2p_tail_rows:
                full = torch.empty(
                    (total_rows, residual.shape[1]),
                    dtype=residual.dtype,
                    device=residual.device,
                )
                if m_main > 0:
                    dist.all_gather_into_tensor(
                        full[:m_main], residual[:m_s].contiguous(), group=tp_group
                    )
                full[m_main:].copy_(residual[m_s : m_s + rem])
                return full
            if (
                residual.shape[0] == legacy_shard_rows
                and residual.shape[0] < total_rows
            ):
                full = torch.empty(
                    (total_rows, residual.shape[1]),
                    dtype=residual.dtype,
                    device=residual.device,
                )
                if m_main > 0:
                    dist.all_gather_into_tensor(
                        full[:m_main], residual[:m_s].contiguous(), group=tp_group
                    )
                if rem > 0:
                    full[m_main:].copy_(residual[m_s:])
                return full
    raise ValueError(
        f"Unexpected sharded residual shape {tuple(residual.shape)} for total_rows={total_rows}"
    )
