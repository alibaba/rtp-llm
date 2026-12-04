from __future__ import annotations

import logging, weakref
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch, torch.distributed as dist

try:
    from rtp_llm.ops import compute_ops as _compute_ops_mod
    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops_mod
    _HAS_NVLINK_AR_OPS = True
except ImportError:
    _compute_ops_mod = _rtp_llm_ops_mod = None
    _HAS_NVLINK_AR_OPS = False

NVLINK_MAX_ARGMAX_BS, _ACTIVE_TP_SIZE = 2048, 0
_COMPUTE_OPS_CACHE: Any = None
_NVLINK_AR_READY_FN: Any = None
_COLLECTIVE_TORCH_CACHE: Any = None
_TP_GROUP_INFO_CACHE: Dict[int, Tuple[Any, int, int]] = {}
_DESTROY_HOOKS: List[Callable[[], None]] = []

def register_destroy_hook(cb: Callable[[], None]) -> None:
    if cb not in _DESTROY_HOOKS: _DESTROY_HOOKS.append(cb)

def _is_cuda_cc(device: Optional[torch.device], cap: Tuple[int, int], *, at_least: bool = False) -> bool:
    try:
        if not torch.cuda.is_available() or torch.version.hip is not None or (device is not None and device.type != "cuda"): return False
        cc = torch.cuda.get_device_capability(device if device is not None else torch.cuda.current_device())
        return cc >= cap if at_least else cc == cap
    except Exception: return False

def _is_sm90_plus_device(device: Optional[torch.device] = None) -> bool:
    return _is_cuda_cc(device, (9, 0), at_least=True)

def _get_compute_ops():
    global _COMPUTE_OPS_CACHE
    if _COMPUTE_OPS_CACHE is None and _HAS_NVLINK_AR_OPS: _COMPUTE_OPS_CACHE = _compute_ops_mod
    return _COMPUTE_OPS_CACHE

def _resolve_tp_group():
    global _COLLECTIVE_TORCH_CACHE
    if _COLLECTIVE_TORCH_CACHE is None:
        from rtp_llm.models_py.distributed import collective_torch
        _COLLECTIVE_TORCH_CACHE = collective_torch
    return _COLLECTIVE_TORCH_CACHE._get_group(_COLLECTIVE_TORCH_CACHE.Group.TP) if _COLLECTIVE_TORCH_CACHE._initialized else dist.group.WORLD

def _resolve_tp_group_info() -> Tuple[Any, int, int]:
    tg = _resolve_tp_group()
    gid = id(tg)
    c = _TP_GROUP_INFO_CACHE[gid] if gid in _TP_GROUP_INFO_CACHE else None
    if c is not None and c[0]() is tg: return tg, c[1], c[2]
    sz, rk = dist.get_world_size(tg), dist.get_group_rank(tg, dist.get_rank())
    try: _TP_GROUP_INFO_CACHE[gid] = (weakref.ref(tg), sz, rk)
    except TypeError: pass
    return tg, sz, rk

def nvlink_ar_is_ready() -> bool:
    global _NVLINK_AR_READY_FN
    if _NVLINK_AR_READY_FN is None:
        if (ops := _get_compute_ops()) is None: return False
        _NVLINK_AR_READY_FN = ops.nvlink_ar_is_ready
    return bool(_NVLINK_AR_READY_FN())

def get_nvlink_tp_size() -> int: return _ACTIVE_TP_SIZE

def try_nvlink_argmax_allgather(packed_local: torch.Tensor, packed_gathered: Optional[torch.Tensor], tp_size: int) -> Optional[torch.Tensor]:
    if not nvlink_ar_is_ready() or _ACTIVE_TP_SIZE != tp_size or packed_local.dim() != 2 or packed_local.size(0) != 2: return None
    if (bs := int(packed_local.size(1))) <= 0 or bs > NVLINK_MAX_ARGMAX_BS or (ops := _get_compute_ops()) is None: return None
    return ops.nvlink_argmax_allgather(packed_local, packed_gathered)

def _agree_all_reduce_bool(local_ok: bool, device: torch.device, process_group: torch.distributed.ProcessGroup, tp_rank: int, tp_size: int, stage: str) -> bool:
    try:
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=process_group)
        return int(flag.item()) == 1
    except Exception as exc:
        logging.warning("[rank tp=%d/%d] init_nvlink_fused_ar %s consensus failed: %s", tp_rank, tp_size, stage, exc)
        return False

def init_nvlink_fused_ar(process_group: Optional[torch.distributed.ProcessGroup], device: torch.device, tp_rank: int, tp_size: int, force: bool = False) -> bool:
    if (not force and not _is_sm90_plus_device(device)) or tp_size not in (2, 4, 8) or not torch.cuda.is_available() or torch.version.hip is not None or process_group is None or not dist.is_initialized() or (ops := _get_compute_ops()) is None:
        return False
    global _ACTIVE_TP_SIZE
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    local_pkt: Optional[torch.Tensor] = None
    create_ok = False
    try:
        local_pkt = ops.nvlink_ar_create_handle(int(tp_rank), int(tp_size), int(dev_idx)).to(device=device)
        create_ok = True
    except Exception as exc:
        logging.warning("[rank tp=%d/%d] init_nvlink_fused_ar create_handle failed: %s", tp_rank, tp_size, exc)
    if not _agree_all_reduce_bool(create_ok, device, process_group, tp_rank, tp_size, "create_handle") or local_pkt is None:
        _ACTIVE_TP_SIZE = 0
        try: ops.nvlink_ar_destroy()
        except Exception: pass
        return False
    try:
        all_pkts = torch.empty((tp_size, local_pkt.numel()), dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(all_pkts, local_pkt, group=process_group)
        local_ok = bool(ops.nvlink_ar_connect_peers(all_pkts.cpu().contiguous().view(-1), int(tp_rank), int(tp_size), int(dev_idx)))
    except Exception as exc:
        logging.warning("[rank tp=%d/%d] init_nvlink_fused_ar connect failed: %s", tp_rank, tp_size, exc)
        local_ok = False
    global_ok = _agree_all_reduce_bool(local_ok, device, process_group, tp_rank, tp_size, "connect_peers")
    if not global_ok:
        _ACTIVE_TP_SIZE = 0
        try: ops.nvlink_ar_destroy()
        except Exception: pass
        return False
    _ACTIVE_TP_SIZE = int(tp_size)
    logging.info("[rank tp=%d/%d dev=%d] initialized NVLink CUDA-IPC (p2p_tail=%s, dist_argmax=True)", tp_rank, tp_size, dev_idx, _is_cuda_cc(device, (9, 0)))
    return True

def destroy_nvlink_fused_ar() -> None:
    global _ACTIVE_TP_SIZE, _COMPUTE_OPS_CACHE, _NVLINK_AR_READY_FN, _COLLECTIVE_TORCH_CACHE
    _ACTIVE_TP_SIZE = 0
    _TP_GROUP_INFO_CACHE.clear()
    for cb in list(_DESTROY_HOOKS):
        try: cb()
        except Exception: pass
    ops = _get_compute_ops()
    _COMPUTE_OPS_CACHE = _NVLINK_AR_READY_FN = _COLLECTIVE_TORCH_CACHE = None
    if ops is not None:
        try: ops.nvlink_ar_destroy()
        except Exception: pass

def _valid_bf16_2d(tensor: torch.Tensor, expected_rows: int, expected_cols: int, dev: torch.device) -> bool:
    return tensor.is_cuda and tensor.device == dev and tensor.dtype == torch.bfloat16 and tensor.ndim == 2 and tensor.shape == (expected_rows, expected_cols) and tensor.stride(1) == 1 and tensor.stride(0) % 8 == 0 and (expected_rows == 0 or tensor.data_ptr() % 16 == 0) and not tensor.requires_grad
