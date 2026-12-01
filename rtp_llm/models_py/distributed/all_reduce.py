"""Fixed-order TP sums and capability-selected CUDA IPC/P2P collectives."""

import logging
import socket
from dataclasses import replace
from typing import Optional

import torch
import torch.distributed as dist

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

_SMALL_BYTES = 32 * 2560 * 2
_PREFILL_ROWS = (4093, 4094, 4095, 4096, 8192, 12288, 16384)


class IpcAllReduce:
    def __init__(self, group, device, options):
        from .flashinfer_ipc_all_reduce import FlashInferIpcAllReduce

        self.group = group
        self.device = device
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.disabled = False
        self.cpp_small_enabled = True
        self.allow_ipc_capture = False
        self._prefill_policy = options.large_prefill
        self._prefill_workspace = None
        self._prefill_attempted = False
        self._workspace = FlashInferIpcAllReduce(group, device, max_bytes=_SMALL_BYTES)

    @property
    def large_prefill(self):
        return self._prefill_workspace is not None

    def prepare_large_prefill(self, model_configs, engine_config):
        if self._prefill_attempted or self._prefill_policy is False:
            return
        self._prefill_attempted = True
        max_bytes = 0
        try:
            runtime = engine_config.runtime_config
            max_tokens = runtime.fifo_scheduler_config.max_batch_tokens_size
            supported = any(
                config.hidden_size == 2560 and config.compute_dtype == torch.bfloat16
                for config in model_configs
            )
            rows = max(
                (rows for rows in _PREFILL_ROWS if rows <= max_tokens), default=0
            )
            max_bytes = rows * 2560 * 2 if supported else 0
            required = 2 * max_bytes + 8 * 1024**2 + self._workspace.ops.meta_size()
            free, total = torch.cuda.mem_get_info(self.device)
            # Keep the runtime floor used by MemoryEvaluationHelper, plus any
            # explicitly sized KV cache. Automatic KV sizing sees this actual
            # allocation through cudaMemGetInfo; do not deduct it a second time.
            runtime_bytes = max(
                runtime.reserve_runtime_mem_mb * 1024**2,
                2048 * 1024**2,
                int(total * 0.05),
            )
            kv_bytes = max(0, engine_config.kv_cache_config.kv_cache_mem_mb) * 1024**2
            admitted = (
                max_bytes > 0
                and required <= total // 100
                and free >= required + runtime_bytes + kv_bytes
            )
        except Exception:
            admitted = False
        peers = exchange_group_state(
            self.group, [max_bytes, admitted], "prefill_budget"
        )
        if not all(peer == [max_bytes, True] for peer in peers):
            logging.info("Large-prefill IPC startup admission declined: %s", peers)
            return
        from .flashinfer_ipc_all_reduce import (
            FlashInferIpcAllReduce,
            IpcInitializationError,
        )

        try:
            workspace = FlashInferIpcAllReduce(
                self.group, self.device, max_bytes=max_bytes
            )
        except IpcInitializationError as error:
            logging.warning("Large-prefill IPC unavailable; using NCCL: %s", error)
            return
        workspace.large_prefill = True
        self._prefill_workspace = workspace
        logging.info("Large-prefill IPC prepared: capacity_bytes=%s", max_bytes)

    def should_use(self, tensor):
        if (
            self.disabled
            or not tensor.is_cuda
            or tensor.device != self.device
            or tensor.dtype != torch.bfloat16
            or tensor.ndim != 2
            or tensor.shape[1] != 2560
            or not tensor.is_contiguous()
        ):
            return False
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not self.allow_ipc_capture:
            return False
        workspace = self._workspace_for(tensor)
        return workspace is not None and workspace.is_buffer_size_sufficient(
            self.world_size, tensor.shape[0], tensor.shape[1], tensor.dtype
        )

    def _workspace_for(self, tensor):
        if tensor.shape[0] <= 32:
            return self._workspace
        if not torch.cuda.is_current_stream_capturing():
            return self._prefill_workspace
        return None

    def should_use_cpp_small(self, tensor):
        return (
            self.cpp_small_enabled
            and tensor.ndim == 2
            and 1 <= tensor.shape[0] <= 32
            and self.should_use(tensor)
        )

    def should_use_registered_graph_input(self, tensor):
        return (
            self.allow_ipc_capture
            and self._workspace.registered_graph_inputs
            and torch.cuda.is_current_stream_capturing()
            and self.should_use(tensor)
        )

    def all_reduce(self, tensor):
        return self._workspace_for(tensor).all_reduce(tensor)

    def all_reduce_into(self, tensor, output):
        return self._workspace_for(tensor).all_reduce(tensor, output)

    def finish_graph_capture(self):
        self._workspace.finish_graph_capture()

    def destroy(self):
        if not self.disabled:
            self._workspace.destroy()
            if self._prefill_workspace is not None:
                self._prefill_workspace.destroy()
        self.disabled = True


_communicator: Optional[IpcAllReduce] = None
_canonical_p2p = None
_group = None
_options = None
_capture_active = False


def prepare_collective_workspaces(model_configs, engine_config):
    """Prepare persistent storage after weights, before warmup and KV sizing."""
    if _communicator is not None:
        _communicator.prepare_large_prefill(model_configs, engine_config)


def _capability_error(device, options):
    try:
        if (
            not torch.cuda.is_available()
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(device) != (12, 0)
        ):
            return "requires NVIDIA SM120"
        size = 2 if options.all_reduce_backend == "sm120_ipc" else 8
        if torch.cuda.device_count() < size:
            return f"requires at least {size} visible GPUs"
        if not all(
            peer == device.index
            or torch.cuda.can_device_access_peer(device.index, peer)
            for peer in range(size)
        ):
            return "direct peer access unavailable"
        if options.all_reduce_backend == "sm120_ipc":
            # Read the effective allocator state, including runtime settings.
            # Legacy CUDA IPC cannot export expandable (VMM) graph segments.
            settings = torch.cuda.memory._snapshot()["allocator_settings"]
            if settings["expandable_segments"]:
                return "IPC graph registration does not support expandable_segments"
            from flashinfer.comm import cuda_ipc, vllm_ar

            if not hasattr(cuda_ipc, "cudart") or not hasattr(
                vllm_ar, "init_custom_ar"
            ):
                return "FlashInfer IPC API unavailable"
    except Exception as error:
        return str(error)
    return None


def init_all_reduce(group, device, parallelism, options: CollectiveConfig):
    """Negotiate one backend before entering optional GPU setup on any rank."""
    global _communicator, _canonical_p2p, _group, _options
    error = None
    try:
        options.validate_topology(parallelism)
    except ValueError as exception:
        error = str(exception)
    state = [
        options.all_reduce_backend,
        options.large_prefill,
        error,
        _group is group,
        options.batch_invariant,
    ]
    peers = exchange_group_state(group, state, "policy")
    if any(peer[2] is not None for peer in peers):
        raise ValueError(f"Invalid AllReduce configuration: {peers}")
    if any(peer != state for peer in peers):
        raise ValueError(
            "AllReduce policy or initialization state differs across TP ranks"
        )
    if _group is not None:
        if _group is not group or _options != options:
            raise RuntimeError(
                "Destroy the distributed environment before changing policy"
            )
        return _communicator

    candidate = options
    if options.all_reduce_backend == "auto" and not options.batch_invariant:
        # Only TP2 IPC is automatically admitted. TP8 P2P remains an explicit
        # experiment; unsupported DP/PP/CP topologies keep their current backend.
        candidate = replace(options, all_reduce_backend="sm120_ipc", large_prefill=None)
        try:
            candidate.validate_topology(parallelism)
        except ValueError:
            candidate = CollectiveConfig("nccl")
        else:
            candidate = replace(candidate, large_prefill=options.large_prefill)
    communicator = None
    canonical_p2p = None
    fallback_reason = None
    if options.all_reduce_backend != "nccl" and not options.batch_invariant:
        reason = (
            None
            if candidate.all_reduce_backend == "nccl"
            else _capability_error(device, candidate)
        )
        state = [candidate.all_reduce_backend, socket.gethostname(), reason]
        peers = exchange_group_state(group, state, "capabilities")
        if any(
            peer[0] == "nccl"
            or peer[0] != state[0]
            or peer[1] != state[1]
            or peer[2] is not None
            for peer in peers
        ):
            fallback_reason = f"unsupported topology or capabilities: {peers}"
            if options.all_reduce_backend != "auto":
                logging.warning(
                    "AllReduce %s unavailable; all TP ranks use NCCL: %s",
                    options.all_reduce_backend,
                    fallback_reason,
                )
        elif candidate.all_reduce_backend == "sm120_p2p":
            from .canonical_p2p import init_canonical_p2p

            canonical_p2p = init_canonical_p2p(group, device, requested=True)
            if canonical_p2p is None:
                fallback_reason = "P2P initialization unavailable"
        else:
            from .flashinfer_ipc_all_reduce import IpcInitializationError

            try:
                communicator = IpcAllReduce(group, device, candidate)
            except IpcInitializationError as error:
                fallback_reason = str(error)
                logging.warning(
                    "IPC initialization unavailable; all TP ranks use NCCL: %s", error
                )

    # Only a completed setup or an agreed NCCL fallback is idempotent. Leave
    # the state untouched when negotiation or optional construction raises.
    _communicator, _canonical_p2p = communicator, canonical_p2p
    _group, _options = group, options
    logging.info(
        "AllReduce policy: requested_backend=%s, effective_backend=%s, "
        "large_prefill=%s, batch_invariant=%s, fallback_reason=%s",
        options.all_reduce_backend,
        (
            candidate.all_reduce_backend
            if communicator is not None or canonical_p2p is not None
            else "nccl"
        ),
        options.large_prefill,
        options.batch_invariant,
        fallback_reason,
    )
    return _communicator


def batch_invariant_enabled():
    return _options is not None and _options.batch_invariant


_gather_buffers: dict[tuple, torch.Tensor] = {}
# Buffers whose addresses have been recorded by a CUDA Graph capture. Retaining
# them guarantees that a later eager prefill growing ``_gather_buffers`` (or a
# post-refit ``torch.cuda.empty_cache()``) never frees or reuses a captured address.
_captured_gather_buffers: dict[int, torch.Tensor] = {}


def _gather_buffer(flat, world_size):
    """Reuse one gather buffer per (device, dtype, world_size) with capture-safe lifetime.

    CUDA Graph capture records the exact device pointers touched by NCCL and
    ``_sum_rank_order``. If an eager prefill later requests a larger buffer,
    ``_gather_buffers[key]`` is replaced with a bigger allocation while any
    previously captured buffer stays pinned in ``_captured_gather_buffers`` so
    already-captured decode graphs never dangle or alias live tensors.
    """
    needed = flat.numel() * world_size
    key = (flat.device, flat.dtype, world_size)
    capturing = torch.cuda.is_current_stream_capturing()
    buffer = _gather_buffers.get(key)
    if buffer is None or buffer.numel() < needed:
        if capturing:
            raise RuntimeError(
                "batch-invariant all-reduce gather buffer must be sized before "
                "CUDA Graph capture; run the capture warmup first"
            )
        buffer = flat.new_empty(needed)
        _gather_buffers[key] = buffer
    if capturing:
        _captured_gather_buffers[buffer.data_ptr()] = buffer
    return buffer[:needed].view(world_size, flat.numel())


def batch_invariant_all_reduce(tensor, group, out):
    """Gather TP partials and round once after a fixed rank-order sum."""
    flat = tensor.contiguous().view(-1)
    world_size = group.size()
    if world_size == 1 or flat.numel() == 0:
        out.copy_(tensor)
        return out

    # NCCL only moves the partials. Its message-dependent partitioning cannot
    # change the arithmetic, which follows the same order for each element.
    contributions = _gather_buffer(flat, world_size)
    dist.all_gather_into_tensor(contributions, flat, group=group)
    return _sum_rank_order(contributions, out)


def batch_invariant_reduce_scatter(tensor, group, out):
    """Exchange padded shards and sum each destination in source-rank order."""
    if group.size() == 1:
        out.copy_(tensor)
        return out
    if out.numel() == 0:
        return out

    # Each rank receives one shard from every source, in process group order.
    contributions = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    dist.all_to_all_single(contributions, tensor.contiguous(), group=group)
    return _sum_rank_order(contributions.view(group.size(), *out.shape), out)


def _sum_rank_order(contributions, out):
    # One kernel instead of world_size-1 elementwise adds plus a cast. The BI
    # all-reduce runs twice per layer, so at TP8 the eager chain cost nine
    # launches of trivial work per reduce and the launches, not the bytes,
    # dominated. Bit-identical to the eager chain below by construction:
    # same ascending rank order, same single FP32 accumulator per element.
    if contributions.shape[0] > 1:
        from rtp_llm.models_py.triton_kernels.common.rank_order_sum import (
            rank_order_sum,
            supports,
        )

        flat = contributions.reshape(contributions.shape[0], -1)
        if supports(flat, out):
            return rank_order_sum(flat, out)
    first, *rest = contributions.unbind()
    acc = first if first.dtype == torch.float64 else first.float()
    for partial in rest:
        acc.add_(partial)
    out.copy_(acc.view(out.shape))
    return out


def begin_graph_capture():
    global _capture_active
    if _capture_active:
        raise RuntimeError("Nested collective graph capture is unsupported")
    _capture_active = True
    if _communicator is not None:
        _communicator.allow_ipc_capture = True


def abort_graph_capture():
    global _capture_active
    _capture_active = False
    if _communicator is not None:
        _communicator.allow_ipc_capture = False


def end_graph_capture():
    # Reset local admission even if pointer registration fails. A failed
    # captured graph must never replay or fall back to eager execution.
    abort_graph_capture()
    if _communicator is not None:
        _communicator.finish_graph_capture()


def get_all_reduce():
    return _communicator


def get_canonical_p2p():
    return _canonical_p2p


def destroy_all_reduce():
    global _communicator, _canonical_p2p, _group, _options
    try:
        if _communicator is not None:
            _communicator.destroy()
        if _canonical_p2p is not None:
            _canonical_p2p.close()
    finally:
        abort_graph_capture()
        _gather_buffers.clear()
        _captured_gather_buffers.clear()
        _communicator = _canonical_p2p = _group = _options = None
