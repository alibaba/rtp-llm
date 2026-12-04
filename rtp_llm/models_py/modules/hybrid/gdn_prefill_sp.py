from __future__ import annotations

import functools
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn

from rtp_llm.models_py.distributed.all_reduce import get_all_reduce
from rtp_llm.models_py.distributed.flashinfer_all_reduce import get_flashinfer_allreduce
from rtp_llm.models_py.distributed.nvlink_fused_ar import (
    _is_cuda_cc,
    _resolve_tp_group,
    _resolve_tp_group_info,
    _valid_bf16_2d,
    nvlink_ar_is_ready,
    register_destroy_hook,
)

_MAX_DECODE_ROWS = 128
_MAX_HIDDEN = 8192


def _is_sm90_device(device: Optional[torch.device] = None) -> bool:
    return _is_cuda_cc(device, (9, 0))

try:
    from rtp_llm.ops.compute_ops import (
        nvlink_fused_ar_res_norm_quant as _nvlink_fused_ar_res_norm_quant_op,
        rtp_llm_ops as _rtp_llm_ops,
    )
except ImportError:
    _nvlink_fused_ar_res_norm_quant_op = _rtp_llm_ops = None

_LOGGED_SP_NCCL = False
_WARNED_SP_NCCL_COALESCE_FALLBACK = False
_SP_TRITON_FINALIZE_MIN_M = 6000
_SP_SCRATCH_POOL: Dict[Tuple[Any, ...], torch.Tensor] = {}
_SP_BASE_WS: Dict[Tuple[int, int, int], List[Any]] = {}
_SP_BA_WS: Dict[Tuple[int, int, int], List[Any]] = {}
_RMS_NORM_CLASSES_CACHE: Any = None
_SP_TRITON_KERNELS = None
_SP_TRITON_TRIED = False


def prefill_sp_nccl_enabled(device: Optional[torch.device] = None) -> bool:
    return _is_cuda_cc(device, (9, 0))


def _prefill_sp_nccl_min_m(tp_size: int) -> int:
    return 3500 if tp_size >= 4 else 6000


def clear_prefill_sp_nccl_scratch_pool() -> None:
    _SP_SCRATCH_POOL.clear()
    _SP_BASE_WS.clear()
    _SP_BA_WS.clear()


def _on_nvlink_destroy() -> None:
    clear_prefill_sp_nccl_scratch_pool()


register_destroy_hook(_on_nvlink_destroy)


def _ws_slice(ws: List[Any], idx: int, pool_key: Tuple[Any, ...], rows: int, cols: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    if ws[idx + 1] < rows:
        buf = torch.empty((rows, cols), dtype=dtype, device=dev)
        ws[idx], ws[idx + 1] = buf, rows
        _SP_SCRATCH_POOL[pool_key] = buf
        return buf
    return ws[idx] if ws[idx + 1] == rows else ws[idx][:rows]


def _get_sp_triton_kernels():
    global _SP_TRITON_KERNELS, _SP_TRITON_TRIED
    if not _SP_TRITON_TRIED:
        _SP_TRITON_TRIED = True
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _pad_u16_1d_kernel(src_ptr, dst_ptr, valid_elems, total_elems, BLOCK_SIZE: tl.constexpr):
                offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=offs < valid_elems, other=0), mask=offs < total_elems)

            @triton.jit
            def _row2col_finalize_scales_kernel(src_ptr, dst_ptr, m, m_aligned, ngroups, src_stride_r, src_stride_c, BLOCK_M: tl.constexpr, BLOCK_G: tl.constexpr):
                r = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
                g = tl.program_id(1).to(tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
                g_in = g < ngroups
                vals = tl.load(src_ptr + r[:, None] * src_stride_r + g[None, :] * src_stride_c, mask=(r < m)[:, None] & g_in[None, :], other=0.0)
                tl.store(dst_ptr + g[None, :] * m_aligned + r[:, None], vals, mask=(r < m_aligned)[:, None] & g_in[None, :])

            _SP_TRITON_KERNELS = (triton, _pad_u16_1d_kernel, _row2col_finalize_scales_kernel)
        except Exception:
            pass
    return _SP_TRITON_KERNELS


@functools.lru_cache(maxsize=256)
def _sp_padded_rows(m: int, tp_size: int) -> int:
    if m <= 0:
        return 0
    align = math.lcm(tp_size, 4)
    m_pad = ((m + align - 1) // align) * align
    return m_pad + align if (tp_size > 1 and (m_pad // tp_size) == m) else m_pad


@functools.lru_cache(maxsize=256)
def _sp_p2p_tail_res_rows(m: int, tp_size: int) -> int:
    if m <= 0:
        return 0
    if m < tp_size or (m % tp_size) == 0:
        return m // tp_size
    leg, m_pad = m // tp_size + (m % tp_size), _sp_padded_rows(m, tp_size)
    forb = {m, m_pad, m_pad // tp_size, (m + tp_size - 1) // tp_size, leg}
    rows = leg + 1
    while rows in forb:
        rows += 1
    return rows


def _select_p2p_tail_backend(tp_group, hidden_states: torch.Tensor, m: int, tp_size: int) -> Optional[Tuple[str, Any]]:
    rem = m % tp_size
    if rem <= 0 or m < tp_size or rem > _MAX_DECODE_ROWS:
        return None
    if nvlink_ar_is_ready() and _nvlink_fused_ar_res_norm_quant_op is not None:
        return ("nvlink", _nvlink_fused_ar_res_norm_quant_op)
    tail_x = hidden_states[m - rem :]
    comm = get_all_reduce() or get_flashinfer_allreduce()
    if comm is not None and not comm.disabled and (comm.group is None or comm.group is tp_group) and comm.should_use(tail_x):
        return ("flashinfer", comm)
    return None


def _fast_pad_bf16(src: torch.Tensor, dst: torch.Tensor, m: int, m_pad: int, k: int) -> None:
    if m == m_pad:
        if src.data_ptr() != dst.data_ptr():
            dst[:m].copy_(src)
        return
    kernels = _get_sp_triton_kernels()
    if kernels is not None and src.is_contiguous() and dst.is_contiguous() and src.dtype == torch.bfloat16 and dst.dtype == torch.bfloat16:
        triton, pad_kernel, _ = kernels
        pad_kernel[(triton.cdiv(m_pad * k, 2048),)](src.view(torch.uint16), dst.view(torch.uint16), m * k, m_pad * k, BLOCK_SIZE=2048, num_warps=8)
        return
    dst[:m].copy_(src)
    dst[m:].zero_()


def probe_prefill_sp_nccl(
    hidden_states: torch.Tensor, residual: Optional[torch.Tensor], norm: Optional[nn.Module],
    consumer: Optional[nn.Module], tp_size: int, enable_fusion: bool,
) -> Optional[Dict[str, Any]]:
    if (
        not prefill_sp_nccl_enabled(hidden_states.device) or tp_size not in (2, 4, 8) or not enable_fusion
        or not dist.is_initialized() or not torch.cuda.is_available() or torch.version.hip is not None
        or torch.cuda.is_current_stream_capturing() or hidden_states.ndim != 2 or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16 or hidden_states.requires_grad or not hidden_states.is_contiguous()
        or hidden_states.stride(1) != 1 or hidden_states.stride(0) % 8 != 0 or hidden_states.data_ptr() % 16 != 0
    ):
        return None
    m, k = hidden_states.shape
    if m < _prefill_sp_nccl_min_m(tp_size) or k <= 0 or k > _MAX_HIDDEN or k % 128 != 0 or _rtp_llm_ops is None:
        return None
    if norm is None or not norm.supports_quantized_fp32:
        return None
    w = norm.weight.data
    if not w.is_cuda or w.device != hidden_states.device or w.dtype != torch.bfloat16 or w.ndim != 1 or w.shape[0] != k or w.stride(0) != 1 or w.data_ptr() % 16 != 0 or w.requires_grad:
        return None
    if consumer is None or not consumer.supports_quantized_input_forward or not consumer.supports_forward_quantized_fp32(m, k):
        return None
    needs_bf16 = bool(consumer.needs_quantized_bf16_input)
    if needs_bf16 and not consumer.can_use_replicated_ba_weight():
        return None
    res_sharded = False
    if residual is not None:
        m_pad, rem, m_s = _sp_padded_rows(m, tp_size), m % tp_size, m // tp_size
        sharded_cands = [m_pad // tp_size] + ([_sp_p2p_tail_res_rows(m, tp_size)] if rem > 0 and m >= tp_size else []) + ([m_s + rem] if m_s + rem < m else [])
        r_rows = residual.shape[0]
        if r_rows in sharded_cands:
            if not _valid_bf16_2d(residual, r_rows, k, hidden_states.device):
                return None
            res_sharded = True
        elif not _valid_bf16_2d(residual, m_pad if r_rows == m_pad else m, k, hidden_states.device):
            return None
    return {"mode": "sp_nccl", "tp_size": tp_size, "needs_bf16": needs_bf16, "residual_is_sharded": res_sharded}


def _fast_col2row_scales(s_s_col: torch.Tensor, s_s_row_dst: torch.Tensor) -> torch.Tensor:
    if s_s_col.is_contiguous():
        return s_s_col
    s_s_row_dst.copy_(s_s_col)
    return s_s_row_dst


def _extract_sp_ba_local(ba_full: torch.Tensor, m: int, tp_rank: int, ba_local_dim: int, dev: torch.device) -> torch.Tensor:
    if m <= 0:
        return torch.empty((0, ba_local_dim), dtype=torch.bfloat16, device=dev)
    col_offset = tp_rank * ba_local_dim
    return ba_full[:m, col_offset : col_offset + ba_local_dim].clone(memory_format=torch.contiguous_format)


def _issue_sp_allgathers(tp_group, q_full_u8_padded, q_s, s_row_full, s_s_row, ba_full, ba_shard) -> None:
    dist.all_gather_into_tensor(q_full_u8_padded, q_s.view(torch.uint8), group=tp_group)
    dist.all_gather_into_tensor(s_row_full, s_s_row, group=tp_group)
    if ba_shard is not None:
        assert ba_full is not None
        dist.all_gather_into_tensor(ba_full, ba_shard, group=tp_group)


def _gather_sp_payload(tp_group, q_full_u8_padded, q_s, s_row_full, s_s_row, ba_full, ba_shard) -> None:
    global _WARNED_SP_NCCL_COALESCE_FALLBACK
    try:
        coalesce_mgr = dist._coalescing_manager
    except AttributeError:
        coalesce_mgr = None
    if callable(coalesce_mgr):
        try:
            with coalesce_mgr(tp_group, async_ops=True) as cm:
                _issue_sp_allgathers(tp_group, q_full_u8_padded, q_s, s_row_full, s_s_row, ba_full, ba_shard)
            cm.wait()
            return
        except Exception as exc:
            try:
                from torch.distributed import distributed_c10d as _c10d
                cstate = _c10d._world.pg_coalesce_state
                if type(cstate) is dict:
                    cstate.pop(tp_group, None)
            except Exception:
                pass
            if not _WARNED_SP_NCCL_COALESCE_FALLBACK:
                _WARNED_SP_NCCL_COALESCE_FALLBACK = True
                logging.warning("prefill_sp_nccl coalesced all_gather failed; falling back to sequential all_gather: %s", exc)
    _issue_sp_allgathers(tp_group, q_full_u8_padded, q_s, s_row_full, s_s_row, ba_full, ba_shard)


def _finalize_sp_scales(s_row_full: torch.Tensor, m: int, m_aligned: int, ngroups: int, dev: torch.device) -> torch.Tensor:
    if m <= 0:
        return torch.empty((ngroups, 1), dtype=torch.float32, device=dev)[:, :0].t()
    if m >= _SP_TRITON_FINALIZE_MIN_M and s_row_full.is_cuda and s_row_full.dtype == torch.float32 and ngroups > 0 and s_row_full.shape[0] >= m:
        kernels = _get_sp_triton_kernels()
        if kernels is not None:
            triton, _, row2col_kernel = kernels
            s_col = torch.empty((ngroups, m_aligned), dtype=torch.float32, device=dev)
            row2col_kernel[(triton.cdiv(m_aligned, 32), triton.cdiv(ngroups, 16))](
                s_row_full, s_col, m, m_aligned, ngroups, s_row_full.stride(0), s_row_full.stride(1), BLOCK_M=32, BLOCK_G=16, num_warps=4
            )
            return s_col[:, :m].t()
    if s_row_full.shape[0] >= m_aligned:
        if m < m_aligned:
            s_row_full[m:m_aligned].zero_()
        return s_row_full[:m_aligned].t().clone(memory_format=torch.contiguous_format)[:, :m].t()
    s_col = torch.empty((ngroups, m_aligned), dtype=torch.float32, device=dev)
    s_col[:, :m].copy_(s_row_full[:m].t())
    s_col[:, m:].zero_()
    return s_col[:, :m].t()


def _prepare_ba_buffers(consumer, dev_idx: int, k: int, shard_rows: int, full_rows: int, dev: torch.device):
    assert consumer is not None
    w_ba_full = consumer.get_replicated_ba_weight()
    ba_dim = w_ba_full.shape[0]
    ba_ws = _SP_BA_WS.setdefault((dev_idx, k, ba_dim), [None, 0, None, 0])
    return (
        w_ba_full.t(), ba_dim,
        _ws_slice(ba_ws, 0, (dev_idx, (k, ba_dim), "ba_shard"), shard_rows, ba_dim, torch.bfloat16, dev),
        _ws_slice(ba_ws, 2, (dev_idx, (k, ba_dim), "ba_full"), full_rows, ba_dim, torch.bfloat16, dev),
    )


def _exec_p2p_tail(tail_backend, tail_x, res_tail_in, weight, eps, needs_bf16, q_tail_u8, s_tail_row, w_ba_full_t, ba_tail_dst, base_ws, dev_idx, rem, k, dev, rtp_llm_ops) -> None:
    kind, obj = tail_backend
    if kind == "nvlink":
        q_t, s_t, bf16_t, _ = obj(tail_x, res_tail_in, weight, eps, needs_bf16, False, False)
    else:
        tail_sum = _ws_slice(base_ws, 8, (dev_idx, k, "tail_sum"), rem, k, torch.bfloat16, dev)
        obj.all_reduce_into(tail_x, tail_sum)
        q_t, s_t, bf16_t, _ = rtp_llm_ops.rms_res_norm_fp8_quant(tail_sum, res_tail_in, weight, eps, needs_bf16, False)
    q_tail_u8.copy_(q_t.view(torch.uint8))
    s_tail_row.copy_(s_t)
    if needs_bf16:
        assert bf16_t is not None and w_ba_full_t is not None and ba_tail_dst is not None
        torch.mm(bf16_t, w_ba_full_t, out=ba_tail_dst)


def run_prefill_sp_nccl(
    hidden_states: torch.Tensor, residual: Optional[torch.Tensor], weight: torch.Tensor,
    eps: float, plan: Dict[str, Any], consumer: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    global _LOGGED_SP_NCCL
    rtp_llm_ops, (tp_group, tp_size, tp_rank) = _rtp_llm_ops, _resolve_tp_group_info()
    m, k = hidden_states.shape
    dev = hidden_states.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    needs_bf16, ngroups = bool(plan["needs_bf16"]), k // 128
    if m <= 0:
        ba_e = torch.empty((0, consumer.get_replicated_ba_weight().shape[0] // tp_size), dtype=torch.bfloat16, device=dev) if needs_bf16 else None
        s_e = _finalize_sp_scales(torch.empty((0, ngroups), dtype=torch.float32, device=dev), 0, 1, ngroups, dev)
        return torch.empty((0, k), dtype=torch.float8_e4m3fn, device=dev), s_e, ba_e, (residual if residual is not None else torch.empty((0, k), dtype=torch.bfloat16, device=dev))
    tail_backend = _select_p2p_tail_backend(tp_group, hidden_states, m, tp_size)
    m_aligned = ((m + 3) // 4) * 4
    base_ws = _SP_BASE_WS.setdefault((dev_idx, k, ngroups), [None, 0, None, 0, None, 0, None, 0, None, 0])
    if not _LOGGED_SP_NCCL and tp_rank == 0:
        _LOGGED_SP_NCCL = True
        logging.info("prefill_sp_nccl active: tp_size=%d m=%d k=%d gdn_ba=%s p2p_tail=%s", tp_size, m, k, needs_bf16, tail_backend[0] if tail_backend else "none")
    if tail_backend is not None:
        rem, m_main = m % tp_size, m - (m % tp_size)
        shard_rows, full_rows, res_rows = m_main // tp_size, m, _sp_p2p_tail_res_rows(m, tp_size)
        if residual is None:
            res_packed = res_in = torch.zeros((res_rows, k), dtype=torch.bfloat16, device=dev)
        elif residual.shape[0] == res_rows:
            res_packed = res_in = residual
        else:
            src_full = maybe_materialize_sharded_residual(residual, m)
            res_packed = res_in = torch.empty((res_rows, k), dtype=torch.bfloat16, device=dev)
            res_packed[:shard_rows].copy_(src_full[tp_rank * shard_rows : (tp_rank + 1) * shard_rows])
            res_packed[shard_rows : shard_rows + rem].copy_(src_full[m_main:m])
            if res_rows > shard_rows + rem:
                res_packed[shard_rows + rem :].zero_()
        x_in, res_main_in = hidden_states[:m_main], res_in[:shard_rows]
    else:
        rem, m_main, full_rows = 0, m, _sp_padded_rows(m, tp_size)
        shard_rows = full_rows // tp_size
        if residual is None:
            res_packed = res_main_in = None
        elif residual.shape[0] == shard_rows:
            res_packed = res_main_in = residual
        else:
            src_full = residual if residual.shape[0] == full_rows else maybe_materialize_sharded_residual(residual, m)
            res_packed = res_main_in = torch.empty((shard_rows, k), dtype=torch.bfloat16, device=dev)
            r0 = tp_rank * shard_rows
            cnt = max(0, min(shard_rows, min(m, src_full.shape[0]) - r0))
            if cnt > 0:
                res_packed[:cnt].copy_(src_full[r0 : r0 + cnt])
            if cnt < shard_rows:
                res_packed[cnt:].zero_()
        x_in = hidden_states if m == full_rows else _ws_slice(base_ws, 6, (dev_idx, k, "x_padded"), full_rows, k, torch.bfloat16, dev)
        if m != full_rows:
            _fast_pad_bf16(hidden_states, x_in, m, full_rows, k)
    x_shard = _ws_slice(base_ws, 0, (dev_idx, k, "x_shard"), shard_rows, k, torch.bfloat16, dev)
    dist.reduce_scatter_tensor(x_shard, x_in, op=dist.ReduceOp.SUM, group=tp_group)
    q_s, s_s_col, bf16_s, r_out = rtp_llm_ops.rms_res_norm_fp8_quant(x_shard, res_main_in, weight, eps, needs_bf16, False)
    res_packed = r_out if res_packed is None else res_packed
    w_ba_t, ba_dim, ba_shard, ba_full = _prepare_ba_buffers(consumer, dev_idx, k, shard_rows, full_rows, dev) if needs_bf16 else (None, 0, None, None)
    if needs_bf16:
        torch.mm(bf16_s, w_ba_t, out=ba_shard)
    q_full_u8 = torch.empty((full_rows, k), dtype=torch.uint8, device=dev)
    s_row_full = _ws_slice(base_ws, 2, (dev_idx, ngroups, "s_row_full"), max(full_rows, m_aligned), ngroups, torch.float32, dev)
    s_s_row = _fast_col2row_scales(s_s_col, _ws_slice(base_ws, 4, (dev_idx, ngroups, "s_s_row"), shard_rows, ngroups, torch.float32, dev))
    gather_rows = m_main if tail_backend is not None else full_rows
    _gather_sp_payload(tp_group, q_full_u8[:gather_rows], q_s, s_row_full[:gather_rows], s_s_row, ba_full[:gather_rows] if ba_full is not None else None, ba_shard)
    if tail_backend is not None:
        _exec_p2p_tail(tail_backend, hidden_states[m_main:], res_packed[shard_rows : shard_rows + rem], weight, eps, needs_bf16, q_full_u8[m_main:], s_row_full[m_main:m], w_ba_t, ba_full[m_main:] if ba_full is not None else None, base_ws, dev_idx, rem, k, dev, rtp_llm_ops)
    s_col = _finalize_sp_scales(s_row_full, m, m_aligned, ngroups, dev)
    ba_local = _extract_sp_ba_local(ba_full, m, tp_rank, ba_dim // tp_size, dev) if ba_full is not None else None
    return (q_full_u8[:m] if m < full_rows else q_full_u8).view(torch.float8_e4m3fn), s_col, ba_local, res_packed


def maybe_materialize_sharded_residual(residual: Optional[torch.Tensor], total_rows: int) -> Optional[torch.Tensor]:
    if residual is None or residual.ndim != 2 or residual.shape[0] == total_rows:
        return residual
    if total_rows <= 0:
        return torch.empty((0, residual.shape[1]), dtype=residual.dtype, device=residual.device)
    if prefill_sp_nccl_enabled(residual.device) and dist.is_initialized():
        tp_group = _resolve_tp_group()
        tp_size = dist.get_world_size(tp_group)
        if tp_size > 1:
            m_pad = _sp_padded_rows(total_rows, tp_size)
            if residual.shape[0] == m_pad // tp_size:
                full_pad = torch.empty((m_pad, residual.shape[1]), dtype=residual.dtype, device=residual.device)
                dist.all_gather_into_tensor(full_pad, residual.contiguous(), group=tp_group)
                return full_pad[:total_rows]
            rem, m_main = total_rows % tp_size, total_rows - (total_rows % tp_size)
            m_s = m_main // tp_size
            p2p_rows, legacy_rows = _sp_p2p_tail_res_rows(total_rows, tp_size), m_s + rem
            if (rem > 0 and total_rows >= tp_size and residual.shape[0] == p2p_rows) or (residual.shape[0] == legacy_rows and residual.shape[0] < total_rows):
                full = torch.empty((total_rows, residual.shape[1]), dtype=residual.dtype, device=residual.device)
                if m_main > 0:
                    dist.all_gather_into_tensor(full[:m_main], residual[:m_s].contiguous(), group=tp_group)
                if rem > 0:
                    full[m_main:].copy_(residual[m_s : m_s + rem])
                return full
    raise ValueError(f"Unexpected sharded residual shape {tuple(residual.shape)} for total_rows={total_rows}")
