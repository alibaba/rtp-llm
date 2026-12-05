# SPDX-License-Identifier: Apache-2.0
"""Multi-TP (TP=2..8) Fused AllReduce + Hyper-Connection deferral & lifecycle.

Stages TP-partial sublayer outputs (single-branch Attention/GDN `[rows, hidden]`,
packed dual-branch MoE `[2 * rows, hidden]`, or fused MoE EP-gather) and fuses
cross-GPU BF16 reduction directly into Hyper-Connection residual writeback,
grouped RMSNorm, and per-tensor FP8 scale generation via the unified Hopper
(SM90) CuTe DSL + TVM-FFI workspace (`TpArHcCuteWorkspace`).

Enabled by default on SM90 TP=2..8 when custom AllReduce is enabled; falls back
cleanly to standalone FlashInfer/NCCL AllReduce when prerequisites are not met.
"""

from contextvars import ContextVar
import logging
import os
from pathlib import Path
import socket
from typing import Any, Optional

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.utils.device_capability import cached_device_capability

_WORKSPACES = {}


class _DeferSlot:
    __slots__ = ("workspace", "consumed", "allow_single")

    def __init__(self, workspace: Any, *, allow_single: bool = True) -> None:
        self.workspace = workspace
        self.consumed = False
        self.allow_single = bool(allow_single)


class DeferredTp2Sublayer:
    __slots__ = ("local_tensor", "packed_dual", "workspace", "ep_gather")

    def __init__(
        self,
        local_tensor: torch.Tensor,
        packed_dual: bool,
        workspace: Any,
        *,
        ep_gather=None,
    ) -> None:
        self.local_tensor = local_tensor
        self.packed_dual = bool(packed_dual)
        self.workspace = workspace
        self.ep_gather = ep_gather

    def materialize(self) -> torch.Tensor:
        from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

        try:
            comm = (
                None
                if self.workspace is None
                else self.workspace._hopper_communicator
            )
        except AttributeError:
            comm = None
        if self.ep_gather is not None:
            from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
                ep_gather_global_routes,
            )

            eg = self.ep_gather
            routed = torch.empty_like(self.local_tensor)
            ep_gather_global_routes(
                eg.down_out,
                eg.topk_ids,
                eg.topk_weights,
                routed,
                eg.global_start,
                eg.num_local,
            )
            tensor = routed + self.local_tensor
            if comm is not None and comm.should_use(tensor):
                return comm.all_reduce(tensor)
            return all_reduce(tensor, Group.TP, inplace=None)

        tensor = self.local_tensor
        if self.packed_dual:
            # Pre-sum local routed + shared branches before TP reduction so
            # fallback halves the token count and stays within FlashInfer's
            # single-shot workspace without extra clones or copies.
            rows = tensor.shape[0] // 2
            tensor = tensor[:rows] + tensor[rows:]
            if comm is not None and comm.should_use(tensor):
                return comm.all_reduce(tensor)
            return all_reduce(tensor, Group.TP, inplace=None)
        if comm is not None and comm.should_use(tensor):
            return comm.all_reduce(tensor)
        return all_reduce(tensor, Group.TP, inplace=False)


_attn_tp2_defer_slot: ContextVar[Optional[_DeferSlot]] = ContextVar(
    "_attn_tp2_defer_slot", default=None
)
_moe_tp2_defer_slot: ContextVar[Optional[_DeferSlot]] = ContextVar(
    "_moe_tp2_defer_slot", default=None
)


def try_defer_attn_tp2(tensor: torch.Tensor, group) -> Optional[DeferredTp2Sublayer]:
    slot = _attn_tp2_defer_slot.get()
    if (
        slot is not None
        and not slot.consumed
        and group == collective_torch.Group.TP
        and slot.workspace.can_stage_single(tensor)
    ):
        slot.consumed = True
        return DeferredTp2Sublayer(tensor, False, slot.workspace)
    return None


def try_defer_moe_packed_tp2(packed: torch.Tensor) -> Optional[DeferredTp2Sublayer]:
    slot = _moe_tp2_defer_slot.get()
    if (
        slot is not None
        and not slot.consumed
        and slot.workspace.can_stage_packed(packed)
    ):
        slot.consumed = True
        return DeferredTp2Sublayer(packed, True, slot.workspace)
    return None


def can_defer_moe_ep_gather_tp2(rows: int, device: torch.device) -> bool:
    slot = _moe_tp2_defer_slot.get()
    return (
        slot is not None
        and not slot.consumed
        and slot.workspace.can_stage_ep_gather_rows(rows, device)
    )


def try_defer_moe_ep_gather_tp2(
    ep_gather, shared: torch.Tensor
) -> Optional[DeferredTp2Sublayer]:
    slot = _moe_tp2_defer_slot.get()
    if (
        slot is not None
        and not slot.consumed
        and slot.workspace.can_stage_ep_gather(ep_gather, shared)
    ):
        slot.consumed = True
        return DeferredTp2Sublayer(shared, False, slot.workspace, ep_gather=ep_gather)
    return None


def try_defer_sublayer_tp2(tensor: torch.Tensor, group) -> Optional[DeferredTp2Sublayer]:
    deferred = try_defer_attn_tp2(tensor, group)
    if deferred is not None:
        return deferred
    slot = _moe_tp2_defer_slot.get()
    if (
        slot is not None
        and slot.allow_single
        and not slot.consumed
        and group == collective_torch.Group.TP
    ):
        if slot.workspace.can_stage_single(tensor):
            slot.consumed = True
            return DeferredTp2Sublayer(tensor, False, slot.workspace)
    return None


def _cute_ar_hc_available() -> bool:
    """Return True when CuTe DSL + TVM-FFI + cuda_ipc prerequisites can be imported."""
    try:
        from flashinfer.comm import cuda_ipc  # noqa: F401
        from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

        setup_cutlass_import_path()
        import cutlass.cute  # noqa: F401
        import tvm_ffi  # noqa: F401

        return True
    except Exception:
        return False


def _create_cute_workspace(
    group,
    device: torch.device,
    *,
    hidden_size: int,
    hc_mult: int,
):
    from rtp_llm.models_py.modules.qwen4_exp.tp_ar_hc_cute import (
        CuteWorkspaceInitError,
        TpArHcCuteWorkspace,
    )

    world_size = dist.get_world_size(group)
    ws = TpArHcCuteWorkspace(
        group,
        device,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        prefer_multicast=(world_size > 2),
        enable_pdl=None,
    )
    try:
        ws.probe()
    except CuteWorkspaceInitError:
        raise
    except Exception:
        ws._cleanup_partial_init()
        raise
    return ws


def _tp_peers_can_access(group, device: torch.device) -> bool:
    from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

    world_size = dist.get_world_size(group)
    if not (2 <= world_size <= 8):
        return False
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    boot_id = boot_path.read_text().strip() if boot_path.is_file() else ""
    info = [socket.gethostname(), boot_id, os.getuid(), int(device.index)]
    peers = exchange_group_state(group, info, "tp_ar_hc_peers")
    host0, boot0, uid0, _ = peers[0]
    dev_count = torch.cuda.device_count()
    devs = []
    local_ok = True
    for h, b, u, d in peers:
        if (h, b, u) != (host0, boot0, uid0) or not (0 <= d < dev_count):
            local_ok = False
            break
        devs.append(d)
    if local_ok and len(set(devs)) != world_size:
        local_ok = False
    if local_ok:
        my_dev = int(device.index)
        try:
            for d in devs:
                if d != my_dev and not (
                    torch.cuda.can_device_access_peer(my_dev, d)
                    and torch.cuda.can_device_access_peer(d, my_dev)
                ):
                    local_ok = False
                    break
        except Exception:
            local_ok = False
    return all(exchange_group_state(group, local_ok, "tp_ar_hc_p2p"))


def prepare_tp2_ar_hc_workspace(
    config, parallelism, device: Optional[torch.device] = None
):
    logger = logging.getLogger(__name__)
    if not collective_torch.custom_all_reduce_enabled():
        logger.info(
            "Qwen4 fused TP AllReduce + HC disabled by custom AR switch "
            "(FT_DISABLE_CUSTOM_AR=%r, cli_override=%s)",
            os.getenv("FT_DISABLE_CUSTOM_AR"),
            collective_torch._disable_custom_all_reduce_override,
        )
        return None
    try:
        hc_mult = int(config.hc_mult)
    except AttributeError:
        hc_mult = 0
    try:
        hidden_size = int(config.hidden_size)
    except AttributeError:
        hidden_size = 0
    try:
        tp_size = int(parallelism.tp_size)
    except AttributeError:
        tp_size = 1
    try:
        local_world_size = int(parallelism.local_world_size)
    except AttributeError:
        local_world_size = tp_size
    cuda_available = False
    prereq_ok = (
        1 <= hc_mult <= 16
        and hidden_size > 0
        and hidden_size % 8 == 0
        and 2 <= tp_size <= 8
        and local_world_size >= tp_size
        and torch.version.hip is None
        and (cuda_available := torch.cuda.is_available())
        and dist.is_initialized()
        and collective_torch._initialized
    )
    if not prereq_ok:
        logger.info(
            "Qwen4 fused TP AllReduce + HC skipped: config/dist mismatch "
            "(hc_mult=%s hidden=%s tp=%s local_world=%s cuda=%s dist=%s coll=%s)",
            hc_mult,
            hidden_size,
            tp_size,
            local_world_size,
            cuda_available,
            dist.is_initialized(),
            collective_torch._initialized,
        )
        return None
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not (
        device.type == "cuda"
        and cached_device_capability(device) == (9, 0)
        and torch.cuda.device_count() >= tp_size
    ):
        logger.info(
            "Qwen4 fused TP AllReduce + HC skipped: unsupported device=%s cc=%s dev_count=%s tp=%s",
            device,
            cached_device_capability(device) if device.type == "cuda" else None,
            torch.cuda.device_count(),
            tp_size,
        )
        return None
    try:
        group = collective_torch._get_group(collective_torch.Group.TP)
    except (RuntimeError, ValueError) as exc:
        logger.info(
            "Qwen4 fused TP AllReduce + HC skipped: TP group unavailable (%s)", exc
        )
        return None

    from rtp_llm.models_py.distributed.symm_mem import _agree_across_group

    if not _agree_across_group(group, _cute_ar_hc_available(), "tp2_ar_hc_prereq"):
        logger.info(
            "Qwen4 fused TP AllReduce + HC skipped: CuTe DSL prerequisite unavailable (tp=%s); "
            "falling back to FlashInfer AllReduce",
            tp_size,
        )
        return None
    if not _tp_peers_can_access(group, device):
        logger.info(
            "Qwen4 fused TP%s AllReduce + HC skipped: peer access unavailable on device=%s; "
            "falling back to FlashInfer AllReduce",
            tp_size,
            device,
        )
        return None
    key = (id(group), device.index, hidden_size, hc_mult)
    if key in _WORKSPACES:
        return _WORKSPACES[key]
    ws = None
    local_ok = False
    local_err: Optional[Exception] = None
    try:
        ws = _create_cute_workspace(
            group, device, hidden_size=hidden_size, hc_mult=hc_mult
        )
        local_ok = True
    except Exception as exc:
        local_err = exc
    if not _agree_across_group(group, local_ok, "tp2_ar_hc_init"):
        if ws is not None:
            try:
                ws._cleanup_partial_init()
            except Exception:
                pass
        logger.warning(
            "Qwen4 fused TP%s AllReduce + HC workspace init failed; "
            "falling back to FlashInfer AllReduce%s",
            tp_size,
            f" ({local_err})" if local_err is not None else "",
        )
        return None
    _WORKSPACES[key] = ws
    try:
        backend_name = ws.backend_name
    except AttributeError:
        backend_name = "cute"
    try:
        multicast_ptr = ws.multicast_ptr
    except AttributeError:
        multicast_ptr = 0
    logger.info(
        "Qwen4 fused TP%s AllReduce + HC ready: backend=%s device=%s max_rows=%s lamport_rows=%s nvls=%s",
        tp_size,
        backend_name,
        device,
        ws.max_rows,
        ws.max_lamport_rows,
        bool(multicast_ptr),
    )
    return ws
