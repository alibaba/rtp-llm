from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn

from rtp_llm.models_py.distributed.nvlink_fused_ar import _is_cuda_cc, _valid_bf16_2d

try:
    from rtp_llm.ops.compute_ops import (
        lamport_connect_peers as _lamport_connect_peers_op,
        lamport_create_handle as _lamport_create_handle_op,
        lamport_destroy as _lamport_destroy_op,
        lamport_fused_ar_res_norm_quant as _lamport_fused_ar_res_norm_quant_op,
        lamport_is_ready as _lamport_is_ready_op,
        lamport_tp_size as _lamport_tp_size_op,  # noqa: F401
    )

    _HAS_LAMPORT_OPS = True
except ImportError:
    _lamport_connect_peers_op = _lamport_create_handle_op = _lamport_destroy_op = None
    _lamport_fused_ar_res_norm_quant_op = _lamport_is_ready_op = _lamport_tp_size_op = None
    _HAS_LAMPORT_OPS = False

_MAX_DECODE_ROWS, _MAX_HIDDEN, _ACTIVE_TP_SIZE = 128, 8192, 0


def lamport_fused_ar_norm_quant_enabled(device: Optional[torch.device] = None) -> bool:
    return _is_cuda_cc(device, (9, 0))


def _all_reduce_min_flag(flag: bool, process_group: Optional[dist.ProcessGroup], device: torch.device) -> bool:
    try:
        dev = torch.device("cpu") if dist.get_backend(process_group) == "gloo" else device
    except Exception:
        dev = device
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=process_group)
    return int(t.item()) == 1


def _safe_destroy() -> None:
    if _lamport_destroy_op is not None:
        try:
            _lamport_destroy_op()
        except Exception:
            pass


def init_lamport_fused_ar(
    process_group: Optional[dist.ProcessGroup], device: torch.device, tp_rank: int, tp_size: int,
    max_tokens: int = _MAX_DECODE_ROWS, hidden_dim: int = _MAX_HIDDEN, force: bool = False,
) -> bool:
    """Initialize triple-buffered SM90 Lamport CUDA-IPC workspace."""
    global _ACTIVE_TP_SIZE
    allowed_tps = (1, 2, 4, 8) if force else (2, 4, 8)
    if (not force and not lamport_fused_ar_norm_quant_enabled(device)) or tp_size not in allowed_tps or not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if tp_size > 1 and (process_group is None or not dist.is_initialized()):
        return False
    dist_sync = tp_size > 1 and dist.is_initialized()
    if (not _all_reduce_min_flag(_HAS_LAMPORT_OPS, process_group, device)) if dist_sync else (not _HAS_LAMPORT_OPS):
        _ACTIVE_TP_SIZE = 0
        return False
    assert _lamport_create_handle_op is not None and _lamport_connect_peers_op is not None and _lamport_destroy_op is not None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        local_pkt = None
        try:
            local_pkt = _lamport_create_handle_op(int(tp_rank), int(tp_size), int(dev_idx), int(max_tokens), int(hidden_dim))
            local_ok = True
        except Exception as exc:
            local_ok = False
            logging.warning("[rank tp=%d/%d] init_lamport_fused_ar handle failed: %s", tp_rank, tp_size, exc)
        if not (_all_reduce_min_flag(local_ok, process_group, device) if dist_sync else local_ok):
            _safe_destroy()
            _ACTIVE_TP_SIZE = 0
            return False
        assert local_pkt is not None
        if tp_size > 1:
            all_pkts = torch.empty((tp_size, local_pkt.numel()), dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(all_pkts, local_pkt.to(device=device), group=process_group)
            all_pkts_cpu = all_pkts.cpu().contiguous().view(-1)
        else:
            all_pkts_cpu = local_pkt.cpu().contiguous().view(-1)
        ok = bool(_lamport_connect_peers_op(all_pkts_cpu, int(tp_rank), int(tp_size), int(dev_idx)))
        if dist_sync:
            ok = _all_reduce_min_flag(ok, process_group, device)
            if ok:
                dist.barrier(group=process_group)
    except Exception as exc:
        logging.warning("[rank tp=%d/%d] init_lamport_fused_ar failed: %s", tp_rank, tp_size, exc)
        ok = False
    if not ok:
        _safe_destroy()
        _ACTIVE_TP_SIZE = 0
        return False
    _ACTIVE_TP_SIZE = int(tp_size)
    logging.info("[rank tp=%d/%d dev=%d] initialized SM90 Lamport AR+RMSNorm+FP8 IPC (max_tokens=%d, hidden=%d)", tp_rank, tp_size, dev_idx, max_tokens, hidden_dim)
    return True


def destroy_lamport_fused_ar() -> None:
    global _ACTIVE_TP_SIZE
    _ACTIVE_TP_SIZE = 0
    _safe_destroy()


def lamport_fused_ar_is_ready() -> bool:
    return _ACTIVE_TP_SIZE > 0 and _lamport_is_ready_op is not None and bool(_lamport_is_ready_op())


def get_lamport_tp_size() -> int:
    return _ACTIVE_TP_SIZE


def probe_lamport_fused_ar_quant(hidden_states: torch.Tensor, residual: Optional[torch.Tensor], norm: Optional[nn.Module], consumer: Optional[nn.Module], tp_size: int, enable_fusion: bool) -> Optional[Dict[str, Any]]:
    if not enable_fusion or tp_size not in (2, 4, 8) or _ACTIVE_TP_SIZE != tp_size or not lamport_fused_ar_is_ready() or hidden_states.ndim != 2 or not hidden_states.is_cuda or not lamport_fused_ar_norm_quant_enabled(hidden_states.device) or hidden_states.dtype != torch.bfloat16 or hidden_states.requires_grad:
        return None
    m, k = hidden_states.shape
    if m <= 0 or m > _MAX_DECODE_ROWS or k <= 0 or k > _MAX_HIDDEN or k % 128 != 0 or hidden_states.stride(1) != 1 or hidden_states.stride(0) % 8 != 0 or hidden_states.data_ptr() % 16 != 0:
        return None
    if norm is None or not norm.supports_quantized_fp32:
        return None
    w = norm.weight.data
    if not w.is_cuda or w.device != hidden_states.device or w.dtype != torch.bfloat16 or w.ndim != 1 or w.shape[0] != k or w.stride(0) != 1 or w.data_ptr() % 16 != 0 or w.requires_grad:
        return None
    if residual is not None and not _valid_bf16_2d(residual, m, k, hidden_states.device):
        return None
    if consumer is None or not consumer.supports_quantized_input_forward:
        return None
    scale_ue8m0 = False if consumer.supports_forward_quantized_fp32(m, k) else (True if consumer.supports_forward_quantized_ue8m0(m, k) else None)
    if scale_ue8m0 is None:
        return None
    return {"mode": "lamport", "scale_ue8m0": scale_ue8m0, "needs_bf16": bool(consumer.needs_quantized_bf16_input), "residual_is_sharded": False}


def lamport_fused_ar_res_norm_quant(hidden_states: torch.Tensor, residual: Optional[torch.Tensor], weight: torch.Tensor, eps: float, return_bf16: bool, scale_ue8m0: bool, plus_one: bool = False, cluster_mode: Optional[int] = None, use_pdl: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    if _lamport_fused_ar_res_norm_quant_op is None or not lamport_fused_ar_is_ready():
        raise RuntimeError("Lamport fused AR workspace is not initialized")
    return _lamport_fused_ar_res_norm_quant_op(hidden_states, residual, weight, float(eps), bool(return_bf16), bool(scale_ue8m0), bool(plus_one), 0 if cluster_mode is None else int(cluster_mode), True if use_pdl is None else bool(use_pdl))


def run_lamport_fused_ar_norm_quant(hidden_states: torch.Tensor, residual: Optional[torch.Tensor], weight: torch.Tensor, eps: float, plan: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    return lamport_fused_ar_res_norm_quant(hidden_states, residual, weight, eps, bool(plan["needs_bf16"]), bool(plan["scale_ue8m0"]), False)
