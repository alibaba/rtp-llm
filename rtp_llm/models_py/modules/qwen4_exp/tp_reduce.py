"""Qwen4-owned reduction dispatch; draft and eager paths keep their contract."""

import logging
import os
from functools import partial

import torch

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.all_reduce import get_all_reduce
from rtp_llm.models_py.distributed.collective_utils import exchange_group_state
from rtp_llm.models_py.modules.qwen4_exp._profiler import record_function_range
from rtp_llm.models_py.modules.qwen4_exp.tp2_ar_hc_fused import (
    try_defer_sublayer_tp2,
)

# Model close can also run on a single rank after partial initialization.
# Retain IPC mappings until process exit rather than freeing a peer's input.
_PROCESS_LIFETIME_TARGET_REDUCE = []


def install_target_graph_all_reduce(
    attention, mlp, dispatch=None, *, fp8_gdn_decode=False, hopper_communicator=None
):
    """Include the actual routed finalizer, even when shared FFN is unsharded."""
    from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.pure_tp_router import (
        PureTpRouterBase,
        PureTpRouterNvfp4Cutlass,
    )

    standalone_reduce = (
        all_reduce_target_graph
        if hopper_communicator is None
        else partial(all_reduce_target_graph, hopper_communicator=hopper_communicator)
    )
    router_standalone = (
        all_reduce_standalone
        if hopper_communicator is None
        else partial(all_reduce_standalone, hopper_communicator=hopper_communicator)
    )
    dispatch = standalone_reduce if dispatch is None else dispatch
    attention.tp_all_reduce = dispatch
    if fp8_gdn_decode:
        attention.tp_all_reduce_decode = partial(standalone_reduce, inplace=None)
    mlp.tp_all_reduce = dispatch
    router = getattr(getattr(mlp, "fused_moe", None), "router", None)
    if type(router) is PureTpRouterNvfp4Cutlass:
        if dispatch is standalone_reduce:
            router.tp_all_reduce = router_standalone
        elif type(dispatch) is Qwen4TargetReduce:
            router.tp_all_reduce = partial(dispatch, allow_defer=False)
        else:
            router.tp_all_reduce = dispatch
    elif hopper_communicator is not None and issubclass(type(router), PureTpRouterBase):
        router.tp_all_reduce = router_standalone


class Qwen4TargetReduce:
    """Model-owned workspace for TP2 target-verify rows 33..256.

    All ranks construct this eagerly and register graph pointers after capture.
    The caller enables it only during target verification. Generic collectives
    and the draft keep their existing dispatch and workspace.
    """

    def __init__(self, communicator, *, max_bytes=256 * 2560 * 2):
        from rtp_llm.models_py.distributed.flashinfer_ipc_all_reduce import (
            FlashInferIpcAllReduce,
        )

        self.workspace = FlashInferIpcAllReduce(
            communicator.group, communicator.device, max_bytes=max_bytes
        )
        self.active = False
        self.closed = False

    def __call__(self, tensor, group, *, allow_defer=True):
        if (
            self.active
            and not self.closed
            and group == collective_torch.Group.TP
            and tensor.is_cuda
            and tensor.dtype == torch.bfloat16
            and tensor.ndim == 2
            and 33 <= tensor.shape[0] <= 256
            and tensor.shape[1] == 2560
            and tensor.is_contiguous()
            and tensor.data_ptr() % 16 == 0
        ):
            return self.workspace.all_reduce(tensor)
        if allow_defer:
            return all_reduce_target_graph(tensor, group)
        return all_reduce_standalone(tensor, group)

    def finish_graph_capture(self):
        if not self.closed:
            self.workspace.finish_graph_capture()

    def close(self):
        if not self.closed:
            _PROCESS_LIFETIME_TARGET_REDUCE.append(self.workspace)
            self.workspace = None
            self.active = False
            self.closed = True


def prepare_target_reduce(config, parallelism):
    """Extend an already admitted IPC backend; agree before allocating."""
    role = str(getattr(parallelism, "role_type", "")).rsplit(".", 1)[-1]
    communicator = get_all_reduce()
    if not (
        not getattr(config, "is_mtp", False)
        and config.hidden_size == 2560
        and role in ("DECODE", "PDFUSION")
        and parallelism.tp_size == 2
        and parallelism.dp_size == 1
        and parallelism.local_world_size == 2
        and communicator is not None
        and not communicator.disabled
        and communicator.cpp_small_enabled
    ):
        return None
    from rtp_llm.models_py.distributed.flashinfer_ipc_all_reduce import (
        IpcInitializationError,
    )

    # rank_data plus the exported metadata/staging allocations. Account for
    # raw CUDA IPC allocations, which are outside Torch's caching allocator.
    max_bytes = 256 * 2560 * 2
    required_bytes = 8 * 1024 * 1024 + 2 * max_bytes
    error = None
    try:
        required_bytes += communicator._workspace.ops.meta_size()
        available_bytes, _ = torch.cuda.mem_get_info(communicator.device)
        if available_bytes < required_bytes:
            error = "insufficient free memory for target IPC workspace"
    except Exception as exc:
        error = str(exc)
    peers = exchange_group_state(communicator.group, error, "qwen4_target_memory")
    if any(peer is not None for peer in peers):
        logging.warning(
            "Qwen4 target IPC unavailable; using existing reducer: %s", peers
        )
        return None
    try:
        return Qwen4TargetReduce(communicator, max_bytes=max_bytes)
    except IpcInitializationError:
        # The workspace constructor has already agreed failure and released
        # any partial setup on all ranks. Keep the original communicator.
        logging.warning(
            "Qwen4 target IPC setup failed; using existing reducer", exc_info=True
        )
        return None


def install_ple_all_reduce(ple_embedding, *, hopper_communicator=None):
    """Route PLE TP reduction through the model-owned Hopper communicator."""
    if hopper_communicator is None:
        return
    ple_embedding.tp_all_reduce = partial(
        all_reduce_standalone, hopper_communicator=hopper_communicator
    )


def all_reduce_standalone(tensor, group, *, inplace=True, hopper_communicator=None):
    with record_function_range("qwen4.tp_all_reduce"):
        if tensor.is_cuda and group == collective_torch.Group.TP:
            if hopper_communicator is not None and hopper_communicator.should_use(tensor):
                if inplace is True:
                    return hopper_communicator.all_reduce_into(tensor, tensor)
                return hopper_communicator.all_reduce(tensor)
            communicator = get_all_reduce()
            if communicator is not None and communicator.should_use_registered_graph_input(
                tensor
            ):
                return collective_torch.all_reduce(tensor, group, inplace=False)
        if inplace is None:
            return collective_torch.all_reduce(tensor, group, inplace=None)
        return collective_torch.all_reduce(tensor, group)


def all_reduce_target_graph(tensor, group, *, inplace=True, hopper_communicator=None):
    deferred = try_defer_sublayer_tp2(tensor, group)
    if deferred is not None:
        return deferred
    return all_reduce_standalone(
        tensor, group, inplace=inplace, hopper_communicator=hopper_communicator
    )


def log_comm_backend_summary(*, tp2_ar_hc=None, head_ipc=None, flashinfer_ar=None) -> None:
    """Emit a single rank-0 startup summary of active Qwen4 collective backends."""
    parallelism_config = collective_torch._parallelism_config
    if parallelism_config is None or parallelism_config.tp_size <= 1:
        return
    if parallelism_config.tp_rank != 0:
        return
    fi_status = (
        flashinfer_ar.status_summary() if flashinfer_ar is not None else "disabled"
    )
    symm_comm = collective_torch._get_symm_mem().get_symm_mem_communicator()
    if symm_comm is None:
        symm_disabled = True
    else:
        try:
            symm_disabled = symm_comm.disabled
        except AttributeError:
            symm_disabled = True
    if symm_disabled:
        symm_status = "disabled"
    else:
        try:
            has_multicast = symm_comm._has_multicast
        except AttributeError:
            has_multicast = False
        try:
            one_shot_copy_out = symm_comm._one_shot_copy_out
        except AttributeError:
            one_shot_copy_out = None
        symm_status = (
            f"ready(multicast={has_multicast},"
            f"one_shot={one_shot_copy_out is not None})"
        )
    tp2_p2p_allgather = collective_torch._tp2_p2p_allgather
    ag_status = (
        f"ready(max_shard_mib={tp2_p2p_allgather.max_shard_bytes // (1024 * 1024)})"
        if tp2_p2p_allgather is not None
        else "disabled"
    )
    if tp2_ar_hc is not None:
        try:
            tp2_backend = tp2_ar_hc.backend_name
        except AttributeError:
            tp2_backend = "cute"
        try:
            tp2_world = tp2_ar_hc.world_size
        except AttributeError:
            tp2_world = 2
        try:
            tp2_lamport_rows = tp2_ar_hc.max_lamport_rows
        except AttributeError:
            tp2_lamport_rows = 0
        try:
            tp2_multicast_ptr = tp2_ar_hc.multicast_ptr
        except AttributeError:
            tp2_multicast_ptr = 0
        tp2_status = (
            f"ready(backend={tp2_backend},"
            f"world={tp2_world},"
            f"max_rows={tp2_ar_hc.max_rows},"
            f"lamport_rows={tp2_lamport_rows},"
            f"nvls={bool(tp2_multicast_ptr)})"
        )
    else:
        tp2_status = "disabled"
    head_status = (
        f"ready(max_rows={head_ipc.max_rows})" if head_ipc is not None else "disabled"
    )
    logging.info(
        "[CommBackendSummary] tp=%s dp=%s local_world=%s "
        "FT_DISABLE_CUSTOM_AR=%r cli_override=%s | "
        "tp2_ar_hc_fused=%s | flashinfer_ar=%s | symm_mem=%s | "
        "tp2_p2p_allgather=%s | head_ipc=%s",
        parallelism_config.tp_size,
        parallelism_config.dp_size,
        parallelism_config.local_world_size,
        os.getenv("FT_DISABLE_CUSTOM_AR"),
        collective_torch._disable_custom_all_reduce_override,
        tp2_status,
        fi_status,
        symm_status,
        ag_status,
        head_status,
    )
