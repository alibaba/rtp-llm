from __future__ import annotations

import gc
import hashlib
import logging
import math
import os
import re
import threading
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.models_py.distributed.rank_layout import Coord, Group, RankLayout
from rtp_llm.ops import NcclCommConfig, ParallelismConfig

# ParallelMode enum values matching C++ rtp_llm::ParallelMode in OpData.h
_CPP_PARALLEL_MODE_TP = 0
_CPP_PARALLEL_MODE_DP = 1
_CPP_PARALLEL_MODE_WORLD = 2
_CPP_PARALLEL_MODE_STAGE = 6
_CPP_PARALLEL_MODE_PP = 7
# Local ProcessGroup aliases matching PPTransport.h.
_PP_DEVICE_GROUP_NAME = "pp.device"
_PP_CPU_GROUP_NAME = "pp.cpu"
_PP_RESULT_GROUP_NAME = "pp.result"
_UDS_SUN_PATH_LIMIT = 108


# Process groups for this rank; different keys may reference the same group.
_group_map: Dict[Union[Group, str], torch.distributed.ProcessGroup] = {}
_parallelism_config: Optional[ParallelismConfig] = None
_initialized: bool = False  # Track if we've initialized (to prevent double init)
_cpu_tp_broadcaster_base_path: Optional[str] = None
_rocm_rccl = None
_symm_mem = None
_all_reduce_module = None
_canonical_p2p = None


class _GrowOnlyHolder:
    """Thread-safe container holding an immutable ``(buffer, generation)`` pair."""

    __slots__ = ("_state",)

    def __init__(self, buf: torch.Tensor, gen: int) -> None:
        self._state: Tuple[torch.Tensor, int] = (buf, int(gen))

    def snapshot(self) -> Tuple[torch.Tensor, int]:
        return self._state

    def update(self, buf: torch.Tensor, gen: int) -> Tuple[torch.Tensor, int]:
        self._state = (buf, int(gen))
        return self._state

    def __getitem__(self, idx: int) -> Any:
        return self._state[idx]


_GROW_ONLY_BUFFER_LOCK = threading.Lock()
_GROW_ONLY_BUFFERS: Dict[
    Tuple[Tuple[str, Optional[int]], int, str], _GrowOnlyHolder
] = {}
_GROW_ONLY_CLEAR_EPOCH: int = 0
_GROW_ONLY_MAX_CACHE_BYTES: int = 512 << 20
_GROW_ONLY_MAX_TOTAL_BYTES: int = 1024 << 20
_GROW_ONLY_SLOW_GROWTH_THRESHOLD: int = 64 << 20


def _normalize_buffer_device_key(
    device: Union[torch.device, str],
) -> Tuple[torch.device, Tuple[str, Optional[int]]]:
    dev = torch.device(device)
    if dev.index is None and dev.type not in ("cpu", "meta"):
        if dev.type == "cuda":
            idx = int(torch.cuda.current_device())
            return torch.device("cuda", idx), ("cuda", idx)
        try:
            idx = int(torch.get_device_module(dev.type).current_device())
            return torch.device(dev.type, idx), (dev.type, idx)
        except (AttributeError, RuntimeError, ValueError):
            pass
    return dev, (dev.type, dev.index)


def _buffer_stream_id(dev: torch.device) -> int:
    if dev.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.current_stream(dev).cuda_stream)
    if dev.type not in ("cpu", "meta", "cuda"):
        try:
            return int(
                torch.get_device_module(dev.type).current_stream(dev).cuda_stream
            )
        except (AttributeError, RuntimeError, ValueError):
            pass
    return 0


def _record_buffer_stream(buf: torch.Tensor) -> None:
    if buf.is_cuda and buf.numel() > 0:
        buf.record_stream(torch.cuda.current_stream(buf.device))


def _is_stream_capturing(dev: torch.device) -> bool:
    return dev.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _evict_grow_only_holder(
    cache_key: Tuple[Tuple[str, Optional[int]], int, str],
    holder: Optional[_GrowOnlyHolder],
    dev: torch.device,
) -> None:
    if holder is None:
        return
    cur_buf, cur_gen = holder.snapshot()
    _record_buffer_stream(cur_buf)
    holder.update(torch.empty(0, device=dev, dtype=torch.uint8), int(cur_gen) + 1)
    _GROW_ONLY_BUFFERS.pop(cache_key, None)


def _compute_grow_only_cap(aligned_req: int, cur_cap: int, max_cap: int) -> int:
    if cur_cap == 0:
        grown = aligned_req
    elif cur_cap <= _GROW_ONLY_SLOW_GROWTH_THRESHOLD:
        grown = cur_cap * 2
    else:
        grown = (cur_cap + (cur_cap >> 2) + 15) & ~15
    return min(max(aligned_req, grown), max_cap & ~15)


def acquire_grow_only_u8_holder(
    device: Union[torch.device, str],
    slot_key: str,
    nbytes: int,
    *,
    check_capture: bool = True,
) -> Tuple[torch.Tensor, Optional[_GrowOnlyHolder], int]:
    """Return ``(slice_u8, holder, gen)`` for zero-overhead plan caching."""
    nbytes = int(nbytes)
    if nbytes < 0:
        raise ValueError(f"negative nbytes={nbytes}")
    dev, dev_key = _normalize_buffer_device_key(device)
    if nbytes == 0:
        return torch.empty(0, device=dev, dtype=torch.uint8), None, 0
    capturing = _is_stream_capturing(dev)
    if check_capture and capturing:
        return torch.empty(nbytes, device=dev, dtype=torch.uint8), None, -1
    cache_key = (dev_key, _buffer_stream_id(dev), slot_key)
    with _GROW_ONLY_BUFFER_LOCK:
        holder = (
            _GROW_ONLY_BUFFERS[cache_key] if cache_key in _GROW_ONLY_BUFFERS else None
        )
        cur_cap = 0
        if holder is not None:
            cur_buf, cur_gen = holder.snapshot()
            cur_cap = int(cur_buf.numel())
            if cur_cap >= nbytes:
                return cur_buf[:nbytes], holder, int(cur_gen)
            if capturing:
                # Never resize or evict an existing cached buffer during stream capture.
                return torch.empty(nbytes, device=dev, dtype=torch.uint8), None, -1
        aligned_req = (nbytes + 15) & ~15
        other_bytes = sum(
            int(h.snapshot()[0].numel())
            for k, h in _GROW_ONLY_BUFFERS.items()
            if k[0] == dev_key and k != cache_key
        )
        max_cap = min(
            _GROW_ONLY_MAX_CACHE_BYTES, _GROW_ONLY_MAX_TOTAL_BYTES - other_bytes
        )
        if aligned_req > max_cap:
            _evict_grow_only_holder(cache_key, holder, dev)
            return (
                torch.empty(aligned_req, device=dev, dtype=torch.uint8)[:nbytes],
                None,
                -1,
            )
        aligned_cap = _compute_grow_only_cap(aligned_req, cur_cap, max_cap)
        if holder is None:
            new_buf, new_gen = (
                torch.empty(aligned_cap, device=dev, dtype=torch.uint8),
                1,
            )
            holder = _GrowOnlyHolder(new_buf, new_gen)
            _GROW_ONLY_BUFFERS[cache_key] = holder
        else:
            # Publish (empty, cur_gen+1) before reallocating so readers invalidate
            # and HBM never overlaps, then publish (new_buf, cur_gen+2).
            cur_buf, cur_gen = holder.snapshot()
            cur_gen_i = int(cur_gen)
            _record_buffer_stream(cur_buf)
            holder.update(torch.empty(0, device=dev, dtype=torch.uint8), cur_gen_i + 1)
            del cur_buf
            try:
                new_buf = torch.empty(aligned_cap, device=dev, dtype=torch.uint8)
            except Exception:
                _GROW_ONLY_BUFFERS.pop(cache_key, None)
                raise
            _, new_gen = holder.update(new_buf, cur_gen_i + 2)
        return new_buf[:nbytes], holder, int(new_gen)


def acquire_grow_only_buffer(
    device: Union[torch.device, str],
    slot_key: str,
    shape: Tuple[int, ...] | List[int] | torch.Size,
    dtype: torch.dtype = torch.uint8,
    *,
    check_capture: bool = True,
) -> torch.Tensor:
    """Return a contiguous 16B-aligned grow-only view for ``(device, slot_key)``."""
    shape_tuple = tuple(int(dim) for dim in shape)
    if any(dim < 0 for dim in shape_tuple):
        raise ValueError(f"negative dimension in shape {shape_tuple}")
    byte_slice = acquire_grow_only_u8_holder(
        device,
        slot_key,
        math.prod(shape_tuple) * int(dtype.itemsize),
        check_capture=check_capture,
    )[0]
    return byte_slice.view(dtype).view(shape_tuple)


def clear_grow_only_buffers() -> None:
    """Release all cached grow-only collective staging buffers."""
    global _GROW_ONLY_CLEAR_EPOCH
    with _GROW_ONLY_BUFFER_LOCK:
        _GROW_ONLY_CLEAR_EPOCH += 1
        for holder in _GROW_ONLY_BUFFERS.values():
            cur_buf, cur_gen = holder.snapshot()
            _record_buffer_stream(cur_buf)
            holder.update(
                torch.empty(0, device=cur_buf.device, dtype=torch.uint8),
                int(cur_gen) + 1,
            )
        _GROW_ONLY_BUFFERS.clear()


def _get_rocm_rccl():
    """Lazily import ROCm RCCL helpers.

    The module self-gates on non-ROCm runtimes via its internal
    ``_is_rocm_runtime`` checks (same semantics as the eager import on main),
    so callers may invoke its wrappers unconditionally.
    """
    global _rocm_rccl
    if _rocm_rccl is None:
        from rtp_llm.models_py.distributed import rocm_rccl

        _rocm_rccl = rocm_rccl
    return _rocm_rccl


def _get_symm_mem():
    global _symm_mem
    if _symm_mem is None:
        from rtp_llm.models_py.distributed import symm_mem

        _symm_mem = symm_mem
    return _symm_mem


def _get_all_reduce_module():
    global _all_reduce_module
    if _all_reduce_module is None:
        from rtp_llm.models_py.distributed import all_reduce

        _all_reduce_module = all_reduce
    return _all_reduce_module


def _tp_group_is_single_node(parallelism_config: ParallelismConfig) -> bool:
    # PP stages can start partway through a node, so TP size alone does not
    # establish locality. Every member must make the same transport choice.
    tp_ranks = RankLayout.from_parallelism_config(parallelism_config).group_of(
        Group.TP, parallelism_config.world_rank
    )
    local_world_size = parallelism_config.local_world_size
    return min(tp_ranks) // local_world_size == max(tp_ranks) // local_world_size


def _init_all_reduce(
    parallelism_config: ParallelismConfig,
    collective_config: CollectiveConfig,
) -> None:
    global _canonical_p2p
    if parallelism_config.tp_size <= 1:
        collective_config.validate_topology(parallelism_config)
        return
    module = _get_all_reduce_module()
    module.init_all_reduce(
        _get_group(Group.TP),
        torch.device("cuda", parallelism_config.local_rank),
        parallelism_config,
        collective_config,
    )
    _canonical_p2p = module.get_canonical_p2p()


def _make_cpu_tp_broadcaster_base_path(
    parallelism_config: ParallelismConfig,
    nccl_init_port: int,
) -> str:
    session_id = os.environ.get("RTP_LLM_CPU_TP_BROADCASTER_ID")
    if not session_id:
        session_id = f"ppid{os.getppid()}_port{nccl_init_port}"
    session_id = re.sub(r"[^A-Za-z0-9._-]", "_", session_id)

    base_dir = os.environ.get("RTP_LLM_CPU_TP_BROADCASTER_DIR")
    if not base_dir:
        base_dir = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), f"rtp_llm_{os.getuid()}"
        )
    # pp_rank disambiguates the TP groups of different PP stages.
    base_path = os.path.join(
        base_dir,
        f"rtp_llm_tp_{session_id}_pp{parallelism_config.pp_rank}_dp{parallelism_config.dp_rank}",
    )
    rank0_path = f"{base_path}_0.sock"
    if len(os.fsencode(rank0_path)) >= _UDS_SUN_PATH_LIMIT and not os.environ.get(
        "RTP_LLM_CPU_TP_BROADCASTER_DIR"
    ):
        # Remote workers may provide a TMPDIR longer than sockaddr_un allows.
        # Hash the full identity so ranks agree while separate jobs stay isolated.
        identity = hashlib.sha256(os.fsencode(base_path)).hexdigest()[:24]
        base_dir = os.path.join("/tmp", f"rtp_llm_{os.getuid()}")
        base_path = os.path.join(base_dir, f"rtp_llm_tp_{identity}")
        rank0_path = f"{base_path}_0.sock"
    if len(os.fsencode(rank0_path)) >= _UDS_SUN_PATH_LIMIT:
        raise ValueError(
            f"CpuTpBroadcaster UDS path too long ({len(os.fsencode(rank0_path))} "
            f"bytes, limit {_UDS_SUN_PATH_LIMIT - 1}): {rank0_path}"
        )
    os.makedirs(base_dir, mode=0o700, exist_ok=True)
    return base_path


def _normalize_parallelism_ranks(parallelism_config: ParallelismConfig) -> None:
    # Process-group construction below uses this world-rank layout. Keep the
    # explicit config fields in sync for callsites that only fill sizes/ranks.
    layout = RankLayout.from_parallelism_config(parallelism_config)
    coord = layout.coord_of(parallelism_config.world_rank)
    if (
        parallelism_config.tp_rank,
        parallelism_config.dp_rank,
        parallelism_config.pp_rank,
    ) != (coord.tp, coord.dp, coord.pp):
        logging.warning(
            "Normalize ParallelismConfig ranks from "
            "tp_rank=%s, dp_rank=%s, pp_rank=%s to "
            "tp_rank=%s, dp_rank=%s, pp_rank=%s for world_rank=%s, tp_size=%s",
            parallelism_config.tp_rank,
            parallelism_config.dp_rank,
            parallelism_config.pp_rank,
            coord.tp,
            coord.dp,
            coord.pp,
            parallelism_config.world_rank,
            parallelism_config.tp_size,
        )
    parallelism_config.tp_rank = coord.tp
    parallelism_config.dp_rank = coord.dp
    parallelism_config.pp_rank = coord.pp


def init_distributed_environment(
    parallelism_config: ParallelismConfig,
    nccl_comm_config: NcclCommConfig,
    nccl_init_port: int,
    backend: str = "nccl",
    timeout: Optional[int] = None,
    *,
    collective_config: Optional[CollectiveConfig] = None,
):
    """Initialize distributed environment and create process groups.

    This function creates DP, TP, STAGE, PP, and WORLD process groups.
    Repeated initialization with the same group and collective policy is idempotent.
    Destroy the environment before changing its collective policy.

    Args:
        parallelism_config: Configuration for parallelism setup (sizes, ranks, etc.)
        nccl_comm_config: NCCL config with nccl_ip (and other ports for C++ init).
        nccl_init_port: Port for torch.distributed init_process_group (tcp://ip:port).
        backend: Distributed backend (default: "nccl")
        timeout: Timeout in seconds for process group initialization
        collective_config: AllReduce policy; omitted means automatic selection.
            Independent of the Torch process group backend.

    Raises:
        RuntimeError: If changing a live collective policy without destroying it
    """
    global _group_map, _parallelism_config, _initialized, _cpu_tp_broadcaster_base_path

    if collective_config is None:
        collective_config = CollectiveConfig()

    # Check if already initialized (and not destroyed)
    if _initialized and torch.distributed.is_initialized():
        logging.warning(
            "Distributed environment already initialized, skipping initialization"
        )
        # Still need to create groups if they don't exist
        if not _group_map:
            _normalize_parallelism_ranks(parallelism_config)
            _cpu_tp_broadcaster_base_path = _make_cpu_tp_broadcaster_base_path(
                parallelism_config, nccl_init_port
            )
            _create_process_groups(
                parallelism_config,
                backend,
                timedelta(days=36500),
            )
            _register_process_groups_to_cpp()
        rocm_rccl = _get_rocm_rccl()
        if rocm_rccl is not None and parallelism_config.tp_size > 1:
            rocm_rccl.prepare_comm_if_needed(parallelism_config, _get_group(Group.TP))
        _init_all_reduce(parallelism_config, collective_config)
        _init_glm5_cp_comm(parallelism_config)
        return

    _normalize_parallelism_ranks(parallelism_config)
    _cpu_tp_broadcaster_base_path = _make_cpu_tp_broadcaster_base_path(
        parallelism_config, nccl_init_port
    )

    assert backend in ["nccl"], "backend current only supports nccl"
    ip = nccl_comm_config.nccl_ip
    port = nccl_init_port
    world_rank = parallelism_config.world_rank
    world_size = parallelism_config.world_size
    local_rank = parallelism_config.local_rank

    rocm_rccl = _get_rocm_rccl()
    if rocm_rccl is not None:
        rocm_rccl.configure_process_groups(parallelism_config)
    os.environ["TORCH_DIST_INIT_BARRIER"] = "1"

    # If torch.distributed is already initialized (e.g., by external code),
    # we still need to create our process groups
    if torch.distributed.is_initialized():
        logging.info("torch.distributed already initialized, creating process groups")
        _create_process_groups(
            parallelism_config,
            backend,
            timedelta(days=36500),
        )
        _parallelism_config = parallelism_config
        _initialized = True
        _register_process_groups_to_cpp()
        if rocm_rccl is not None and parallelism_config.tp_size > 1:
            rocm_rccl.prepare_comm_if_needed(parallelism_config, _get_group(Group.TP))
        _init_all_reduce(parallelism_config, collective_config)
        _init_glm5_cp_comm(parallelism_config)
        return

    logging.info(
        f"[rank: {world_rank}] initialize process_group: {ip}:{port}, rank: {world_rank}, world_size: {world_size}, "
        f"local_rank: {local_rank}, backend: {backend}, timeout: {timeout}",
    )

    # Use a very large timeout for NCCL so that workers simply block
    # until rank 0 has real work, instead of crashing with a timeout.
    # Note: timedelta.max overflows in PyTorch's C++ TCP store, so use 100 years instead.
    infinite_timeout = timedelta(days=36500)

    # WORLD (global group) - initialized via init_process_group
    torch.distributed.init_process_group(
        backend=backend,
        init_method=f"tcp://{ip}:{port}",
        world_size=world_size,
        rank=world_rank,
        # device_id=torch.device(f"cuda:{local_rank}"), # https://github.com/pytorch/pytorch/pull/149144
        timeout=infinite_timeout,
    )
    torch.distributed.barrier(group=torch.distributed.group.WORLD)
    _group_map[Group.WORLD] = torch.distributed.group.WORLD
    logging.info(
        f"[rank: {world_rank}] Created WORLD group {torch.distributed.group.WORLD} with ranks: {list(range(world_size))}"
    )

    # Create DP and TP groups
    _create_process_groups(
        parallelism_config,
        backend,
        timedelta(days=36500),
    )
    _parallelism_config = parallelism_config
    _initialized = True
    _register_process_groups_to_cpp()
    if rocm_rccl is not None and parallelism_config.tp_size > 1:
        rocm_rccl.prepare_comm_if_needed(parallelism_config, _get_group(Group.TP))
    _init_glm5_cp_comm(parallelism_config)
    init_user_buffers_environment(parallelism_config)
    _init_all_reduce(parallelism_config, collective_config)


def _create_process_groups(
    parallelism_config: ParallelismConfig,
    backend: str,
    timeout: Optional[timedelta],
):
    """Create stage-local groups, PP lanes, and root-to-root result groups.

    Args:
        parallelism_config: Configuration for parallelism setup
        backend: Distributed backend
        timeout: Timeout for process group creation
    """
    global _group_map

    world_rank = parallelism_config.world_rank
    world_size = parallelism_config.world_size
    tp_size = parallelism_config.tp_size
    dp_size = parallelism_config.dp_size
    pp_size = parallelism_config.pp_size
    layout = RankLayout.from_parallelism_config(parallelism_config)

    # Singleton TP/DP groups in a larger WORLD still need their own communicator.
    # All ranks create subgroups in the same order; only members store them.
    if world_size != dp_size:
        # DP group: ranks with the same (pp_rank, tp_rank).
        for dp_ranks in layout.groups(Group.DP):
            first = layout.coord_of(dp_ranks[0])
            logging.info(
                f"[rank: {world_rank}] Creating DP group for pp_rank {first.pp}, "
                f"tp_rank {first.tp} with ranks: {dp_ranks}"
            )
            dp_group = torch.distributed.new_group(
                ranks=dp_ranks,
                backend=backend,
                timeout=timedelta(days=36500),
            )
            if world_rank in dp_ranks:
                group_key = Group.DP.name + str(first.pp * tp_size + first.tp)
                _group_map[group_key] = dp_group
                logging.info(
                    f"[rank: {world_rank}] Stored DP group with key: {group_key} {dp_group} with ranks: {dp_ranks}"
                )
            torch.distributed.barrier()

    if world_size != tp_size:
        # TP group: ranks with the same (pp_rank, dp_rank).
        for tp_ranks in layout.groups(Group.TP):
            first = layout.coord_of(tp_ranks[0])
            logging.info(
                f"[rank: {world_rank}] Creating TP group for pp_rank {first.pp}, "
                f"dp_rank {first.dp} with ranks: {tp_ranks}"
            )
            tp_group = torch.distributed.new_group(
                ranks=tp_ranks,
                backend=backend,
                timeout=timedelta(days=36500),
            )
            if world_rank in tp_ranks:
                group_key = Group.TP.name + str(first.pp * dp_size + first.dp)
                _group_map[group_key] = tp_group
                logging.info(
                    f"[rank: {world_rank}] Stored TP group with key: {group_key} {tp_group} with ranks: {tp_ranks}"
                )
                if tp_size > 1:
                    _get_symm_mem().init_symm_mem_communicator(tp_group)

            # WORLD barrier: nonmembers must participate too.
            torch.distributed.barrier()
    elif tp_size > 1:
        _get_symm_mem().init_symm_mem_communicator(torch.distributed.group.WORLD)

    if pp_size > 1:
        coord = layout.coord_of(world_rank)
        stage_key = Group.STAGE.name + str(coord.pp)
        # STAGE contains all dp*tp ranks within one PP stage.
        if dp_size == 1:
            tp_key = Group.TP.name + str(coord.pp * dp_size + coord.dp)
            _group_map[stage_key] = _group_map[tp_key]
        elif tp_size == 1:
            dp_key = Group.DP.name + str(coord.pp * tp_size + coord.tp)
            _group_map[stage_key] = _group_map[dp_key]
        else:
            for stage_ranks in layout.groups(Group.STAGE):
                first = layout.coord_of(stage_ranks[0])
                stage_group = torch.distributed.new_group(
                    ranks=stage_ranks,
                    backend=backend,
                    timeout=timedelta(days=36500),
                )
                if world_rank in stage_ranks:
                    group_key = Group.STAGE.name + str(first.pp)
                    _group_map[group_key] = stage_group
                    logging.info(
                        f"[rank: {world_rank}] Stored STAGE group with key: {group_key} with ranks: {stage_ranks}"
                    )
                torch.distributed.barrier()

        # PP groups: ranks of the same (dp_rank, tp_rank) lane across stages.
        for pp_ranks in layout.groups(Group.PP):
            first = layout.coord_of(pp_ranks[0])
            logging.info(
                f"[rank: {world_rank}] Creating PP group for dp_rank {first.dp}, "
                f"tp_rank {first.tp} with ranks: {pp_ranks}"
            )
            pp_group = torch.distributed.new_group(
                ranks=pp_ranks,
                backend=backend,
                timeout=timedelta(days=36500),
            )
            # Gloo twin of the lane group for CPU-object transport.
            pp_gloo_group = torch.distributed.new_group(
                ranks=pp_ranks,
                backend="gloo",
                timeout=timedelta(days=36500),
            )
            if world_rank in pp_ranks:
                group_key = Group.PP.name + str(first.dp * tp_size + first.tp)
                _group_map[group_key] = pp_group
                _group_map[group_key + "_gloo"] = pp_gloo_group
                logging.info(
                    f"[rank: {world_rank}] Stored PP group with key: {group_key} {pp_group} with ranks: {pp_ranks}"
                )
        # Blocking result receives must not stall plan traffic; use a separate
        # Gloo group for the first and last stages' TP=0 ranks.
        for dp_rank in range(dp_size):
            result_ranks = [
                layout.world_rank_of(Coord(tp=0, dp=dp_rank, pp=pp_rank))
                for pp_rank in (0, pp_size - 1)
            ]
            result_group = torch.distributed.new_group(
                ranks=result_ranks,
                backend="gloo",
                timeout=timedelta(days=36500),
            )
            if world_rank in result_ranks:
                _group_map[f"PP_RESULT{dp_rank}"] = result_group
    else:
        _group_map[Group.STAGE] = torch.distributed.group.WORLD


def _init_glm5_cp_comm(parallelism_config: ParallelismConfig) -> None:
    """Create optional GLM5 pynccl/symmetric resources during startup."""
    if parallelism_config.tp_size <= 1 or not torch.cuda.is_available():
        return

    from rtp_llm.models_py.distributed import pynccl_cp

    if not pynccl_cp.enabled():
        return
    process_group = _get_group(Group.TP)
    device = torch.device("cuda", parallelism_config.local_rank)
    pynccl_cp.init(process_group, device)
    logging.info(
        "[rank: %s] initialized GLM5 pynccl CP resources",
        parallelism_config.world_rank,
    )


def _register_process_groups_to_cpp():
    """Register Python comm op callbacks for C++ to call back into."""
    try:
        import librtp_compute_ops

        if not hasattr(librtp_compute_ops, "register_comm_ops"):
            logging.debug(
                "register_comm_ops not available, skip C++ comm ops registration"
            )
            return
    except ImportError:
        logging.debug(
            "librtp_compute_ops not available, skip C++ comm ops registration"
        )
        return

    # Build mode -> process_group mapping (int mode -> ProcessGroup)
    mode_to_group: Dict[int, torch.distributed.ProcessGroup] = {}
    registered_modes: set = set()

    my_coord = None
    if _parallelism_config is not None:
        layout = RankLayout.from_parallelism_config(_parallelism_config)
        my_coord = layout.coord_of(torch.distributed.get_rank())

    for group_key, pg in _group_map.items():
        if group_key == Group.WORLD:
            if _CPP_PARALLEL_MODE_WORLD not in registered_modes:
                mode_to_group[_CPP_PARALLEL_MODE_WORLD] = pg
                registered_modes.add(_CPP_PARALLEL_MODE_WORLD)
        elif group_key == Group.STAGE or (
            isinstance(group_key, str) and group_key.startswith(Group.STAGE.name)
        ):
            mode_to_group[_CPP_PARALLEL_MODE_STAGE] = pg
            registered_modes.add(_CPP_PARALLEL_MODE_STAGE)
        elif isinstance(group_key, str):
            if group_key.startswith(Group.TP.name):
                if my_coord is not None:
                    expected_key = Group.TP.name + str(
                        my_coord.pp * _parallelism_config.dp_size + my_coord.dp
                    )
                    if (
                        group_key == expected_key
                        and _CPP_PARALLEL_MODE_TP not in registered_modes
                    ):
                        mode_to_group[_CPP_PARALLEL_MODE_TP] = pg
                        registered_modes.add(_CPP_PARALLEL_MODE_TP)
            elif group_key.startswith(Group.DP.name):
                if my_coord is not None:
                    expected_key = Group.DP.name + str(
                        my_coord.pp * _parallelism_config.tp_size + my_coord.tp
                    )
                    if (
                        group_key == expected_key
                        and _CPP_PARALLEL_MODE_DP not in registered_modes
                    ):
                        mode_to_group[_CPP_PARALLEL_MODE_DP] = pg
                        registered_modes.add(_CPP_PARALLEL_MODE_DP)

    # If world_size == tp_size, WORLD is also TP group.
    if (
        _parallelism_config is not None
        and _parallelism_config.tp_size > 1
        and _parallelism_config.world_size == _parallelism_config.tp_size
        and _CPP_PARALLEL_MODE_TP not in registered_modes
    ):
        pg_world = _group_map.get(Group.WORLD)
        if pg_world is not None:
            mode_to_group[_CPP_PARALLEL_MODE_TP] = pg_world

    # A pure-DP world is also its only DP group.
    if (
        _parallelism_config is not None
        and _parallelism_config.dp_size > 1
        and _parallelism_config.world_size == _parallelism_config.dp_size
        and _CPP_PARALLEL_MODE_DP not in registered_modes
    ):
        pg_world = _group_map.get(Group.WORLD)
        if pg_world is not None:
            mode_to_group[_CPP_PARALLEL_MODE_DP] = pg_world

    p2p_groups: Dict[str, torch.distributed.ProcessGroup] = {}
    if _parallelism_config is not None and _parallelism_config.pp_size > 1:
        pp_group = _get_group(Group.PP)
        mode_to_group[_CPP_PARALLEL_MODE_PP] = pp_group
        p2p_groups[_PP_DEVICE_GROUP_NAME] = pp_group
        p2p_groups[_PP_CPU_GROUP_NAME] = _get_group(Group.PP, cpu_backend=True)
        result_group = _group_map.get(f"PP_RESULT{_parallelism_config.dp_rank}")
        if result_group is not None:
            p2p_groups[_PP_RESULT_GROUP_NAME] = result_group

    # NOTE: These callbacks are NOT thin wrappers around the module-level broadcast()/
    # all_reduce()/all_gather() because the C++ calling convention differs significantly:
    #   - C++ uses int mode (ParallelMode enum ordinal) instead of Group enum
    #   - execBroadcast passes multiple tensors + CPU tensors needing GPU promotion
    #   - execAllReduce supports dest tensor + multiple ReduceOp types
    #   - execAllGather writes into pre-allocated recv_buffers with inplace mode
    # The module-level functions have different signatures and semantics (e.g. all_gather
    # allocates a new tensor), so we implement the C++ contract directly here.

    def _ensure_cuda(t: torch.Tensor, device_id: int):
        """Move CPU tensor to CUDA if needed (NCCL requires CUDA tensors)."""
        if t.is_cuda:
            return t, False
        return t.to(torch.device("cuda", device_id)), True

    def cpp_broadcast(tensors: List[torch.Tensor], root: int, mode: int) -> None:
        """Broadcast tensors from root rank to all ranks in the group.

        Args:
            tensors: Tensors to broadcast, each is broadcast in-place from root.
            root: Group-relative source rank that holds the data.
            mode: ParallelMode int (0=TP, 1=DP, 2=WORLD, 6=STAGE, 7=PP) selecting process group.
        """
        pg = mode_to_group.get(mode)
        if pg is None or pg.size() < 2:
            return
        # C++ roots are group-relative; torch.distributed.broadcast expects a global rank.
        global_root = torch.distributed.get_global_rank(pg, root)
        device_id = torch.cuda.current_device()
        for t in tensors:
            gpu_t, was_cpu = _ensure_cuda(t, device_id)
            torch.distributed.broadcast(gpu_t, global_root, group=pg)
            if was_cpu:
                t.copy_(gpu_t)

    _REDUCE_OPS = {
        0: torch.distributed.ReduceOp.SUM,
        1: torch.distributed.ReduceOp.PRODUCT,
        2: torch.distributed.ReduceOp.MAX,
        3: torch.distributed.ReduceOp.MIN,
        4: torch.distributed.ReduceOp.AVG,
    }

    def cpp_allreduce(
        tensor: torch.Tensor, op: int, mode: int, dest: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """All-reduce a tensor across ranks in the group.

        Args:
            tensor: Input tensor to reduce.
            op: ReduceOp int (0=SUM, 1=PROD, 2=MAX, 3=MIN, 4=AVG).
            mode: ParallelMode int (0=TP, 1=DP, 2=WORLD, 6=STAGE, 7=PP) selecting process group.
            dest: If not None, result is written here instead of reducing in-place on tensor.
        Returns:
            The reduced tensor (dest if provided, otherwise tensor).
        """
        pg = mode_to_group.get(mode)
        if pg is None or pg.size() < 2:
            if dest is None:
                return tensor
            dest.copy_(tensor)
            return dest
        target = dest if dest is not None else tensor
        all_reduce_comm = _get_all_reduce_module().get_all_reduce()
        if (
            op == 0
            and mode == _CPP_PARALLEL_MODE_TP
            and tensor.is_cuda
            and target.is_cuda
            and tensor.shape == target.shape
            and tensor.dtype == target.dtype
            and tensor.device == target.device
            and target.is_contiguous()
            and all_reduce_comm is not None
            and pg is all_reduce_comm.group
            and not (
                _canonical_p2p is not None
                and pg is _canonical_p2p.group
                and _canonical_p2p.should_use(tensor)
            )
            and all_reduce_comm.should_use_cpp_small(tensor)
        ):
            return all_reduce_comm.all_reduce_into(tensor, target)
        if dest is not None:
            target.copy_(tensor)
        device_id = torch.cuda.current_device()
        gpu_t, was_cpu = _ensure_cuda(target, device_id)
        all_reduce_comm = _get_all_reduce_module().get_all_reduce()
        if (
            op == 0
            and mode == _CPP_PARALLEL_MODE_TP
            and not was_cpu
            and _canonical_p2p is not None
            and pg is _canonical_p2p.group
            and _canonical_p2p.should_use(gpu_t)
        ):
            _canonical_p2p.all_reduce(gpu_t)
        elif (
            op == 0
            and mode == _CPP_PARALLEL_MODE_TP
            and not was_cpu
            and all_reduce_comm is not None
            and pg is all_reduce_comm.group
            and all_reduce_comm.should_use_cpp_small(gpu_t)
        ):
            result = all_reduce_comm.all_reduce(gpu_t)
            # The C++ callback returns the original destination storage.
            gpu_t.copy_(result)
        else:
            torch.distributed.all_reduce(
                gpu_t, op=_REDUCE_OPS.get(op, torch.distributed.ReduceOp.SUM), group=pg
            )
        if was_cpu:
            target.copy_(gpu_t)
        return target

    def cpp_allgather(
        recv_buffers: List[torch.Tensor],
        mode: int,
        send_buffers: List[torch.Tensor],
        inplace: bool,
    ) -> None:
        """All-gather tensors from all ranks into recv_buffers.

        Args:
            recv_buffers: Output tensors, each of size [world_size * per_rank_numel].
            mode: ParallelMode int (0=TP, 1=DP, 2=WORLD, 6=STAGE, 7=PP) selecting process group.
            send_buffers: Per-rank input tensors (used when inplace=False).
            inplace: If True, each rank's send data is extracted from its slice in recv_buffers;
                     if False, send data comes from send_buffers.
        """
        pg = mode_to_group.get(mode)
        if pg is None or pg.size() < 2:
            if not inplace:
                for i, recv_buf in enumerate(recv_buffers):
                    recv_buf.copy_(send_buffers[i].reshape(recv_buf.shape))
            return
        world_size = pg.size()
        device_id: Optional[int] = None
        rank = pg.rank() if inplace else 0
        for i, recv_buf in enumerate(recv_buffers):
            recv_on_cpu = not recv_buf.is_cuda
            data_num = recv_buf.numel() // world_size
            if not inplace:
                send_tensor = send_buffers[i]
                if (
                    not recv_on_cpu
                    and send_tensor.is_cuda
                    and recv_buf.is_contiguous()
                    and send_tensor.is_contiguous()
                ):
                    # Fast path for C++ explicit-send allgather: keep the 2D
                    # output shape so c10d can launch directly without local
                    # rank-slice packing or Python-side CUDA promotion.
                    torch.distributed.all_gather_into_tensor(
                        recv_buf, send_tensor, group=pg
                    )
                    continue

            if device_id is None:
                device_id = torch.cuda.current_device()
            gpu_recv = (
                recv_buf.to(torch.device("cuda", device_id))
                if recv_on_cpu
                else recv_buf
            )
            gpu_recv_flat = gpu_recv.reshape(-1)
            if inplace:
                send_tensor = gpu_recv_flat.narrow(
                    0, rank * data_num, data_num
                ).contiguous()
            else:
                send_tensor, _ = _ensure_cuda(send_tensor, device_id)
            torch.distributed.all_gather_into_tensor(
                gpu_recv_flat, send_tensor, group=pg
            )
            if recv_on_cpu:
                recv_buf.copy_(gpu_recv)

    # dst/src use global ranks even for subgroups; PyTorch converts them
    # to group-local ranks internally, so pass global_peer unchanged.
    def cpp_isend(
        tensor: torch.Tensor,
        global_peer: int,
        group_name: str,
    ):
        return torch.distributed.isend(
            tensor, dst=global_peer, group=p2p_groups[group_name]
        )

    def cpp_irecv(
        tensor: torch.Tensor,
        global_peer: int,
        group_name: str,
    ):
        return torch.distributed.irecv(
            tensor, src=global_peer, group=p2p_groups[group_name]
        )

    librtp_compute_ops.register_comm_ops(
        cpp_broadcast, cpp_allreduce, cpp_allgather, cpp_isend, cpp_irecv
    )
    logging.info(
        f"Registered C++ comm ops callbacks (modes: {list(mode_to_group.keys())})"
    )

    # Bootstrap the UDS-backed intra-node TP broadcaster right after new_group.
    # Lazy C++ init can race if a peer reaches tpSyncModelInputs before rank 0
    # binds; cross-node TP keeps the NCCL fallback.
    if (
        _parallelism_config is not None
        and _parallelism_config.tp_size > 1
        and _tp_group_is_single_node(_parallelism_config)
        and hasattr(librtp_compute_ops, "init_cpu_tp_broadcaster")
    ):
        # Parent PID plus NCCL init port gives peers a shared per-init UDS path.
        # dp_rank disambiguates DP groups on the same node.
        base_path = _cpu_tp_broadcaster_base_path
        assert base_path is not None
        librtp_compute_ops.init_cpu_tp_broadcaster(
            _parallelism_config.tp_rank,
            _parallelism_config.tp_size,
            base_path,
        )
        logging.info(
            f"Initialized CpuTpBroadcaster (tp_rank={_parallelism_config.tp_rank}, "
            f"tp_size={_parallelism_config.tp_size}, base_path={base_path})"
        )


def distributed_environment_initialized() -> bool:
    """Check if distributed environment is initialized.

    Returns:
        True if distributed environment is initialized, False otherwise
    """
    return torch.distributed.is_initialized()


def init_user_buffers_environment(parallelism_config: ParallelismConfig):
    """Initialize user buffers communicator for context parallelism."""
    from rtp_llm.models_py.utils.arch import is_cuda

    if parallelism_config.use_ub_comm and is_cuda():

        from rtp_llm.models_py.distributed.user_buffers import (
            init_user_buffers_communicator,
        )

        local_rank = parallelism_config.local_rank
        world_size = parallelism_config.world_size

        buffer_size = parallelism_config.prefill_cp_config.comm_buffer_size

        logging.info(
            f"[rank: {parallelism_config.world_rank}] Initializing user buffers communicator "
            f"with buffer_size: {buffer_size}, local_rank: {local_rank}, world_size: {world_size}"
        )
        init_user_buffers_communicator(
            _get_group(Group.TP), local_rank, world_size, buffer_size
        )


def destroy_distributed_environment():
    """Destroy distributed environment and clean up process groups.

    After calling this function, init_distributed_environment() can be called again
    to reinitialize the distributed environment.
    """
    global _group_map, _parallelism_config, _initialized, _cpu_tp_broadcaster_base_path
    global _canonical_p2p

    rank = torch.distributed.get_rank()
    logging.info(f"[rank: {rank}] Destroying distributed environment")

    from rtp_llm.models_py.utils.arch import is_cuda

    if is_cuda():
        from rtp_llm.models_py.distributed.user_buffers import (
            destroy_user_buffers_communicator,
        )

        destroy_user_buffers_communicator()
    _get_all_reduce_module().destroy_all_reduce()

    try:
        import librtp_compute_ops

        if hasattr(librtp_compute_ops, "clear_comm_ops"):
            librtp_compute_ops.clear_comm_ops()
        if hasattr(librtp_compute_ops, "destroy_cpu_tp_broadcaster"):
            librtp_compute_ops.destroy_cpu_tp_broadcaster()
    except ImportError:
        pass

    # Clean up ROCm RCCL capture comm before destroying process groups,
    # so that re-init will bootstrap a fresh communicator instead of
    # reusing the stale one from the destroyed environment.
    rocm_rccl = _get_rocm_rccl()
    if rocm_rccl is not None:
        rocm_rccl.destroy_capture_comm()

    _canonical_p2p = None
    # Direct GLM5 NCCL communicators must be released while the underlying
    # torch process groups and CUDA runtime are still alive.
    from rtp_llm.models_py.distributed import pynccl_cp

    pynccl_cp.destroy()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    _group_map.clear()
    logging.info(f"[rank: {rank}] Distributed environment destroyed")
    _parallelism_config = None
    _cpu_tp_broadcaster_base_path = None
    _initialized = False
    clear_grow_only_buffers()
    try:
        from rtp_llm.config.cuda_graph import clear_pre_capture_hooks

        clear_pre_capture_hooks()
    except ImportError:
        pass
    gc.collect()


def _get_group(
    group: Group, cpu_backend: bool = False
) -> torch.distributed.ProcessGroup:
    """Get process group for the specified group type.

    Requires explicit initialization with the full rendezvous and collective policy.

    Args:
        group: Group type (DP, TP, STAGE, PP, or WORLD)
        cpu_backend: Only valid for Group.PP; selects the gloo twin group
            used for CPU-object transport.

    Returns:
        Process group for the specified group type

    Raises:
        RuntimeError: If distributed environment is not explicitly initialized
        ValueError: If group type is invalid
    """
    if cpu_backend and group != Group.PP:
        raise ValueError("cpu_backend is only supported for the PP group")
    global _parallelism_config, _initialized

    if not torch.distributed.is_initialized() or not _initialized:
        raise RuntimeError(
            "Distributed environment is not initialized. "
            "Call init_distributed_environment() with the complete configuration first."
        )

    # Determine the actual key to use in _group_map
    group_key = group
    tp_size = _parallelism_config.tp_size
    dp_size = _parallelism_config.dp_size
    pp_size = _parallelism_config.pp_size
    world_size = _parallelism_config.world_size
    if group == Group.PP and pp_size == 1:
        raise ValueError("PP process groups require pp_size > 1")
    rank = torch.distributed.get_rank()
    needs_key = (
        (group == Group.DP and world_size != dp_size)
        or (group == Group.TP and world_size != tp_size)
        or (group == Group.PP and pp_size > 1)
        or (group == Group.STAGE and pp_size > 1)
    )
    if needs_key:
        layout = RankLayout.from_parallelism_config(_parallelism_config)
        coord = layout.coord_of(rank)
        if group == Group.DP:
            group_key = Group.DP.name + str(coord.pp * tp_size + coord.tp)
        elif group == Group.TP:
            group_key = Group.TP.name + str(coord.pp * dp_size + coord.dp)
        elif group == Group.STAGE:
            group_key = Group.STAGE.name + str(coord.pp)
        else:
            group_key = Group.PP.name + str(coord.dp * tp_size + coord.tp)
            if cpu_backend:
                group_key = group_key + "_gloo"
    elif group == Group.STAGE:
        group_key = Group.STAGE
    else:
        # WORLD itself, or TP/DP spanning all ranks.
        group_key = Group.WORLD

    if group_key not in _group_map:
        raise ValueError(
            f"Process group {group_key} not found. Make sure init_distributed_environment() was called."
        )

    return _group_map[group_key]


# 需要注意：调用 send/recv 时如果某些 rank 没有操作，就没有对应的 ncclgroupstart/ncclgroupend
# 这样直接使用 torch 的 send/recv 是错误的。
def send(tensor: torch.Tensor, dst: int, group: Group) -> None:
    """Send a tensor to a destination rank.

    Args:
        tensor: Tensor to send
        dst: Destination global rank
        group: Process group to use
    """
    process_group = _get_group(group)
    torch.distributed.send(tensor, dst, group=process_group)


def recv(tensor: torch.Tensor, src: int, group: Group) -> torch.Tensor:
    """Receive a tensor from a source rank.

    Args:
        tensor: Tensor to receive into
        src: Source global rank
        group: Process group to use

    Returns:
        Received tensor (same as input tensor)
    """
    process_group = _get_group(group)
    torch.distributed.recv(tensor, src, group=process_group)
    return tensor


def broadcast(tensor: torch.Tensor, src: int, group: Group) -> None:
    """Broadcast a tensor from source rank to all ranks in the group.

    Args:
        tensor: Tensor to broadcast (will be modified on non-source ranks)
        src: Source global rank
        group: Process group to use
    """
    process_group = _get_group(group)
    torch.distributed.broadcast(tensor, src, group=process_group)


def all_reduce(
    tensor: torch.Tensor, group: Group, *, inplace: bool = True
) -> torch.Tensor:
    """All-reduce a tensor across all ranks in the group.

    Args:
        tensor: Tensor to all-reduce.
        group: Process group to use
        inplace: If true, write fast-path results back to ``tensor``. Defaults to
            true to preserve the in-place contract of torch.distributed.all_reduce.

    Returns:
        All-reduced tensor.
    """
    rocm_rccl = _get_rocm_rccl()
    if rocm_rccl is not None:
        rocm_rccl.ensure_capture_comm_ready(group == Group.TP)
        if rocm_rccl.should_use_capture_collectives(group == Group.TP):
            target = tensor if inplace else tensor.clone()
            return rocm_rccl.capture_all_reduce(target, _get_group(group))

    if group == Group.TP:
        if _canonical_p2p is not None and _canonical_p2p.should_use(tensor):
            return _canonical_p2p.all_reduce(tensor, inplace=inplace)

        all_reduce_comm = _get_all_reduce_module().get_all_reduce()
        if all_reduce_comm is not None and all_reduce_comm.should_use(tensor):
            if inplace:
                # IPC first stages the input, so the registered reduction may
                # write directly back into its original destination. Avoid a
                # second device copy at every model-layer collective.
                return all_reduce_comm.all_reduce_into(tensor, tensor)
            return all_reduce_comm.all_reduce(tensor)

        symm_mem_comm = _get_symm_mem().get_symm_mem_communicator()
        if symm_mem_comm is not None and symm_mem_comm.should_torch_symm_mem_allreduce(
            tensor
        ):
            return symm_mem_comm.all_reduce(tensor, out=tensor if inplace else None)

    target = tensor if inplace else tensor.clone()
    process_group = _get_group(group)
    torch.distributed.all_reduce(
        target, op=torch.distributed.ReduceOp.SUM, group=process_group
    )
    return target


def _validate_all_gather_output(output: torch.Tensor, tensor: torch.Tensor) -> None:
    if output.dtype != tensor.dtype:
        raise ValueError(
            f"all_gather_into output dtype {output.dtype} does not match "
            f"input dtype {tensor.dtype}"
        )
    if output.device != tensor.device:
        raise ValueError(
            f"all_gather_into output device {output.device} does not match "
            f"input device {tensor.device}"
        )
    if not output.is_contiguous():
        raise ValueError("all_gather_into output must be contiguous")
    if output.dim() != tensor.dim() or list(output.shape[1:]) != list(tensor.shape[1:]):
        raise ValueError(
            f"all_gather_into output shape {list(output.shape)} is incompatible "
            f"with input shape {list(tensor.shape)}"
        )


def _all_gather_impl(
    tensor: torch.Tensor,
    group: Group,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather through the configured fast path or a caller-provided output."""
    if tensor.dim() < 1:
        raise ValueError(
            f"all_gather requires tensor with dim >= 1, got shape {list(tensor.shape)}"
        )
    if output is not None:
        _validate_all_gather_output(output, tensor)

    rocm_rccl = _get_rocm_rccl()
    if rocm_rccl is not None:
        rocm_rccl.ensure_capture_comm_ready(group == Group.TP)
        if rocm_rccl.should_use_capture_collectives(group == Group.TP):
            return rocm_rccl.capture_all_gather(tensor, _get_group(group))

    if group == Group.TP:
        symm_mem_comm = _get_symm_mem().get_symm_mem_communicator()
        if symm_mem_comm is not None and symm_mem_comm.should_torch_symm_mem_allgather(
            tensor
        ):
            gathered = symm_mem_comm.all_gather(tensor)
            if gathered is not None:
                world_size = gathered.shape[0]
                return gathered.view(
                    [world_size * tensor.shape[0]] + list(tensor.shape)[1:]
                )

    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    expected_shape = [world_size * tensor.shape[0]] + list(tensor.shape)[1:]
    if output is None:
        output = torch.empty(expected_shape, device=tensor.device, dtype=tensor.dtype)
    elif list(output.shape) != expected_shape:
        raise ValueError(
            f"all_gather_into output shape {list(output.shape)} does not match "
            f"expected shape {expected_shape}"
        )
    # The blocking collective submits a complete write of every output element
    # and orders its completion before consumers on this CUDA stream.
    torch.distributed.all_gather_into_tensor(output, tensor, group=process_group)
    return output


def all_gather_into(
    output: torch.Tensor, tensor: torch.Tensor, group: Group
) -> torch.Tensor:
    """Gather into ``output`` on the standard path while preserving TP fast paths.

    RCCL capture and symmetric-memory implementations own their result storage and
    may return a different tensor. Callers must use the returned tensor.
    """
    return _all_gather_impl(tensor, group, output)


def all_gather(tensor: torch.Tensor, group: Group) -> torch.Tensor:
    """Gather tensors from all ranks in the group.

    Args:
        tensor: Tensor to gather from this rank
        group: Process group to use

    Returns:
        Concatenated tensor containing all gathered tensors
        (shape: [world_size * tensor.shape[0]] + list(tensor.shape)[1:])
    """
    return _all_gather_impl(tensor, group)

    # reference old implementation
    # tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    # torch.distributed.all_gather(tensor_list, tensor, group=process_group)
    # return torch.cat(tensor_list, dim=0)


def reduce_scatter(input_tensor: torch.Tensor, group: Group) -> torch.Tensor:
    """Reduce-scatter a tensor across all ranks in the group.

    Reduces (sums) the input tensor across all ranks and scatters the result
    so that each rank receives a 1/world_size chunk of the reduced tensor.

    Args:
        input_tensor: Full-size tensor to reduce-scatter
            (shape: [world_size * chunk_size] + remaining_dims)
        group: Process group to use

    Returns:
        Scattered chunk of the reduced tensor for this rank
        (shape: [chunk_size] + remaining_dims)
    """
    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    assert input_tensor.shape[0] % world_size == 0, (
        f"reduce_scatter: input dim 0 ({input_tensor.shape[0]}) "
        f"must be divisible by world_size ({world_size})"
    )
    chunk_size = input_tensor.shape[0] // world_size
    output_tensor = torch.empty(
        [chunk_size] + list(input_tensor.shape[1:]),
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    torch.distributed.reduce_scatter_tensor(
        output_tensor,
        input_tensor,
        op=torch.distributed.ReduceOp.SUM,
        group=process_group,
    )
    return output_tensor


def barrier(group: Group) -> None:
    """Barrier all ranks in the group.

    Args:
        group: Process group to use
    """
    process_group = _get_group(group)
    torch.distributed.barrier(group=process_group)


__all__ = [
    "Group",
    "init_distributed_environment",
    "init_user_buffers_environment",
    "distributed_environment_initialized",
    "destroy_distributed_environment",
    "send",
    "recv",
    "broadcast",
    "all_reduce",
    "all_gather",
    "all_gather_into",
    "acquire_grow_only_buffer",
    "acquire_grow_only_u8_holder",
    "clear_grow_only_buffers",
    "reduce_scatter",
    "barrier",
]
