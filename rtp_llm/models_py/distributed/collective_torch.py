from __future__ import annotations

import ctypes
import gc
import hashlib
import logging
import os
import re
import socket
import sys
from bisect import bisect_left
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from typing import Dict, List, Optional, Union

import torch
import torch.distributed as dist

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
        transpose_gather: bool = False,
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
                    if transpose_gather:
                        if (
                            mode == _CPP_PARALLEL_MODE_TP
                            and _tp_all_gather_transpose is not None
                            and _tp_all_gather_transpose.can_run(send_tensor, recv_buf)
                        ):
                            _tp_all_gather_transpose.all_gather_transpose(
                                send_tensor, recv_buf
                            )
                            continue
                        rows, cols = send_tensor.shape
                        gathered = torch.empty(
                            (world_size, rows, cols),
                            dtype=send_tensor.dtype,
                            device=send_tensor.device,
                        )
                        torch.distributed.all_gather_into_tensor(
                            gathered.reshape(-1), send_tensor.reshape(-1), group=pg
                        )
                        recv_buf.copy_(
                            gathered.permute(1, 0, 2).reshape(rows, cols * world_size)
                        )
                        continue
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
            if transpose_gather:
                rows, cols = send_tensor.shape
                gathered = torch.empty(
                    (world_size, rows, cols),
                    dtype=send_tensor.dtype,
                    device=gpu_recv.device,
                )
                torch.distributed.all_gather_into_tensor(
                    gathered.reshape(-1), send_tensor.reshape(-1), group=pg
                )
                gpu_recv.copy_(
                    gathered.permute(1, 0, 2).reshape(rows, cols * world_size)
                )
            else:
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

    global _tp_all_gather_transpose
    tp_pg = mode_to_group.get(_CPP_PARALLEL_MODE_TP)
    if (
        _tp_all_gather_transpose is None
        and _parallelism_config is not None
        and tp_pg is not None
        and _parallelism_config.tp_size in (2, 4, 8, 16)
        and _tp_group_is_single_node(_parallelism_config)
        and torch.cuda.is_available()
    ):
        _tp_all_gather_transpose = create_custom_all_gather_transpose(
            tp_pg,
            torch.device("cuda", torch.cuda.current_device()),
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

    if not (parallelism_config.use_ub_comm and is_cuda()):
        return
    if not _tp_group_is_single_node(parallelism_config):
        logging.warning(
            "[rank: %d] Skipping user buffers communicator: TP group (tp_size=%d) "
            "spans multiple nodes and cannot use CUDA IPC",
            parallelism_config.world_rank,
            parallelism_config.tp_size,
        )
        return

    from rtp_llm.models_py.distributed.user_buffers import (
        init_user_buffers_communicator,
    )

    tp_group = _get_group(Group.TP)
    tp_rank = torch.distributed.get_rank(tp_group)
    tp_size = torch.distributed.get_world_size(tp_group)
    device_id = parallelism_config.local_rank
    buffer_size = parallelism_config.prefill_cp_config.comm_buffer_size

    logging.info(
        f"[rank: {parallelism_config.world_rank}] Initializing user buffers communicator "
        f"with buffer_size: {buffer_size}, tp_rank: {tp_rank}, tp_size: {tp_size}, "
        f"device_id: {device_id}"
    )
    init_user_buffers_communicator(
        tp_group, tp_rank, tp_size, buffer_size, device_id=device_id
    )


def destroy_distributed_environment():
    """Destroy distributed environment and clean up process groups.

    After calling this function, init_distributed_environment() can be called again
    to reinitialize the distributed environment.
    """
    global _group_map, _parallelism_config, _initialized, _cpu_tp_broadcaster_base_path
    global _canonical_p2p, _tp_all_gather_transpose

    rank = torch.distributed.get_rank()
    logging.info(f"[rank: {rank}] Destroying distributed environment")

    from rtp_llm.models_py.utils.arch import is_cuda

    if is_cuda():
        from rtp_llm.models_py.distributed.user_buffers import (
            destroy_user_buffers_communicator,
        )

        destroy_user_buffers_communicator()
    _get_all_reduce_module().destroy_all_reduce()
    _tp_all_gather_transpose = None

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
    _communicators.clear()
    for mod_name, get_cache in (
        (
            "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl._fia2a.workspace",
            lambda m: m._workspaces,
        ),
        (
            "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_mega_topk",
            lambda m: m._instances,
        ),
        (
            "rtp_llm.models_py.distributed.zigzag_row_exchange",
            lambda m: m._INSTANCE_COUNTS,
        ),
    ):
        try:
            mod = sys.modules[mod_name]
        except KeyError:
            continue
        if mod is None:
            continue
        try:
            cache = get_cache(mod)
        except AttributeError:
            cache = None
        if cache is not None:
            cache.clear()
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


def get_process_group(group: Group) -> torch.distributed.ProcessGroup:
    """Return RTP's initialized process group for collective operators."""

    return _get_group(group)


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


def _all_gather_impl(
    tensor: torch.Tensor,
    group: Group,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather through the configured fast path or a caller-provided output."""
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


def all_to_all_single(
    tensor: torch.Tensor, group: Group, *, output: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Exchange equal contiguous dim-0 chunks across the process group."""

    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    if world_size <= 1:
        return tensor
    if tensor.ndim == 0 or tensor.shape[0] % world_size:
        raise ValueError(
            "all_to_all_single requires dim0 divisible by group size: "
            f"shape={tuple(tensor.shape)}, world_size={world_size}"
        )
    send = tensor.contiguous()
    if output is None:
        output = torch.empty_like(send)
    elif (
        output.shape != send.shape
        or output.dtype != send.dtype
        or output.device != send.device
        or not output.is_contiguous()
        or output.untyped_storage().data_ptr() == send.untyped_storage().data_ptr()
    ):
        raise ValueError(
            "AllToAll output must match input and use separate contiguous storage"
        )
    torch.distributed.all_to_all_single(output, send, group=process_group)
    return output


def all_to_all_single_splits(
    output: torch.Tensor,
    tensor: torch.Tensor,
    output_split_sizes: list[int],
    input_split_sizes: list[int],
    group: Group,
) -> torch.Tensor:
    """Variable-split dim-0 all_to_all_single across the process group."""

    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    if world_size <= 1:
        if output.shape != tensor.shape:
            raise ValueError("Single-rank all_to_all_single_splits shape mismatch")
        output.copy_(tensor)
        return output
    send = tensor.contiguous()
    if (
        not output.is_contiguous()
        or output.dtype != send.dtype
        or output.device != send.device
        or output.untyped_storage().data_ptr() == send.untyped_storage().data_ptr()
    ):
        raise ValueError(
            "all_to_all_single_splits requires separate contiguous output matching dtype/device"
        )
    torch.distributed.all_to_all_single(
        output,
        send,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=process_group,
    )
    return output


def all_gather_into(
    output: torch.Tensor,
    tensor: torch.Tensor,
    group: Group,
) -> torch.Tensor:
    """Gather into caller-owned storage, including collective fast paths."""

    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    expected_shape = [world_size * tensor.shape[0]] + list(tensor.shape[1:])
    if (
        list(output.shape) != expected_shape
        or output.dtype != tensor.dtype
        or output.device != tensor.device
        or not tensor.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError(
            "all_gather_into input/output mismatch: "
            f"input={tuple(tensor.shape)}, output={tuple(output.shape)}, "
            f"expected={tuple(expected_shape)}"
        )
    if world_size <= 1:
        output.copy_(tensor)
        return output
    gathered = _all_gather_impl(tensor, group, output)
    # Fast paths own their scratch storage. Preserve the explicit output contract
    # for callers that consume their destination without inspecting the return.
    if gathered is not output:
        output.copy_(gathered)
    return output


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


# BF16 projection reduction


def reduce_scatter_bf16(input_tensor: torch.Tensor, group: Group) -> torch.Tensor:
    """Keep BF16 communication without size-dependent widening or extra casts.

    Other dtypes retain RTP's existing collective behavior.
    """
    if input_tensor.dtype != torch.bfloat16:
        return reduce_scatter(input_tensor, group)
    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    if input_tensor.ndim == 0 or input_tensor.shape[0] % world_size:
        raise ValueError("SP token dimension must be divisible by the TP size")
    if world_size == 1:
        return input_tensor
    if input_tensor.numel() == 0:
        return input_tensor.new_empty(
            (input_tensor.shape[0] // world_size, *input_tensor.shape[1:])
        )
    source = input_tensor.contiguous()
    return reduce_scatter(source, group)


# Push ReduceScatter and shared NVLink workspace setup
# BF16 partials accumulate in FP32 in rank order and round once to BF16.
# This need not be bitwise identical to NCCL's BF16 reduction tree.

# Measured TP8 / BF16 / hidden=7168 launch configurations. Intermediate M uses
# the next measured bucket; decode above 1024 keeps the largest configuration.
_ROWS = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
_LAUNCHES = (
    (128, 128),
    (96, 128),
    (96, 128),
    (128, 128),
    (64, 128),
    (96, 128),
    (96, 128),
    (128, 128),
    (128, 256),
    (128, 256),
    (96, 512),
    (128, 512),
    (128, 512),
    (128, 512),
)


def _load_push_rs_kernel():
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    return rtp_llm_ops.push_reduce_scatter


def _nvlink_fabric(uuid):
    """Return the local GPU's usable fabric identity; old drivers may lack it."""
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid)
        info = pynvml.c_nvmlGpuFabricInfoV_t()
        pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(info))
        # Older NVML bindings decode c_char arrays as text and truncate at NUL.
        field = type(info).clusterUuid
        cluster = ctypes.string_at(ctypes.addressof(info) + field.offset, field.size)
        if (
            info.state == pynvml.NVML_GPU_FABRIC_STATE_COMPLETED
            and info.status == pynvml.NVML_SUCCESS
            and any(cluster)
        ):
            return cluster, int(info.cliqueId)
    except (AttributeError, pynvml.NVMLError):
        pass
    finally:
        pynvml.nvmlShutdown()
    return None


def _is_fabric_allocation(tensor):
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    return rtp_llm_ops.is_cuda_fabric_allocation(tensor)


def _nvlink_peers(uuids: list[str], *, hostnames=None, fabrics=None) -> bool:
    if hostnames is not None and len(set(hostnames)) > 1:
        # Remote UUIDs cannot be looked up using this host's NVML. A nonzero
        # cluster UUID plus clique ID identifies a shared multi-node NVLink domain.
        return (
            fabrics is not None
            and len(fabrics) == len(uuids)
            and fabrics[0] is not None
            and all(f == fabrics[0] for f in fabrics)
        )
    # UUIDs remain unambiguous with CUDA_VISIBLE_DEVICES remapping. NVML also
    # handles NVSwitch paths, unlike testing only direct NVLink remote ports.
    import pynvml

    pynvml.nvmlInit()
    try:
        handles = [pynvml.nvmlDeviceGetHandleByUUID("GPU-" + u) for u in uuids]
        return all(
            pynvml.nvmlDeviceGetP2PStatus(a, b, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)
            == pynvml.NVML_P2P_STATUS_OK
            for i, a in enumerate(handles)
            for j, b in enumerate(handles)
            if i != j
        )
    finally:
        pynvml.nvmlShutdown()


def is_same_host_group(group):
    """Agree on allocation ordering before any prefill workspace rendezvous."""
    hosts = [None] * group.size()
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    return len(set(hosts)) == 1


def _all_ready(ready: bool, group) -> bool:
    from rtp_llm.models_py.distributed.symm_mem import _agree_across_group

    return _agree_across_group(group, ready, "collective_workspace")


def create_push_reduce_scatter(group, device, *, max_m: int, n: int):
    """Return an NVLink workspace for BF16 Decode ReduceScatter.

    Cross-host groups require one usable fabric domain and FABRIC allocations.
    No allocation, rendezvous, topology query or backend change occurs during
    forward or CUDA Graph capture.
    """
    world_size = group.size()
    if world_size not in (2, 4, 8, 16) or n != 7168:
        return None
    if max_m <= 0 or max_m % world_size:
        raise ValueError("Push RS capacity must be positive and divisible by TP size")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Push RS must be configured before CUDA Graph capture")
    failure = ""
    try:
        import torch.distributed._symmetric_memory as symm

        kernel = _load_push_rs_kernel()
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) not in ((10, 0), (10, 3)):
            raise RuntimeError("requires SM100/SM103")
        if symm.get_backend(device) != "CUDA":
            raise RuntimeError("requires the CUDA symmetric-memory backend")
        metadata = (
            socket.gethostname(),
            str(props.uuid),
            max_m,
            n,
            props.multi_processor_count,
            _nvlink_fabric(str(props.uuid)),
        )
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.info("[PUSH_RS] NCCL fallback: %s", failure or "unsupported peer")
        return None

    peers_metadata = [None] * world_size
    dist.all_gather_object(peers_metadata, metadata, group=group)
    try:
        uuids = [item[1] for item in peers_metadata]
        hostnames = [item[0] for item in peers_metadata]
        cross_host = len(set(hostnames)) > 1
        if (
            any(item[2:-1] != metadata[2:-1] for item in peers_metadata)
            or len(set(uuids)) != world_size
            or not _nvlink_peers(
                uuids,
                hostnames=hostnames,
                fabrics=[item[-1] for item in peers_metadata],
            )
        ):
            raise RuntimeError(
                "requires distinct GPUs in one NVLink domain with matching capacities and SM counts"
            )
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.info(
            "[PUSH_RS] NCCL fallback: %s", failure or "unsupported peer topology"
        )
        return None

    # Two phases, each with one output shard slot per producer = 2 full inputs.
    # All ranks must finish allocating before any of them enters rendezvous.
    storage = counters = None
    try:
        storage = symm.empty(2 * max_m * n * 2, dtype=torch.uint8, device=device)
        if cross_host and not _is_fabric_allocation(storage):
            raise RuntimeError("cross-host NVLink requires CUDA FABRIC allocations")
        counters = torch.zeros(
            props.multi_processor_count, dtype=torch.int32, device=device
        )
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.warning(
            "[PUSH_RS] NCCL fallback allocating workspace: %s",
            failure or "peer allocation failed",
        )
        return None
    handle = None
    try:
        handle = symm.rendezvous(storage, group=group)
        buffers = [
            handle.get_buffer(i, [storage.numel()], torch.uint8)
            for i in range(world_size)
        ]
        storage.zero_()
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.warning(
            "[PUSH_RS] NCCL fallback mapping workspace: %s",
            failure or "peer mapping failed",
        )
        return None
    # No rank may poll or write a peer whose initialization has not completed.
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    state = PushReduceScatter(kernel, storage, handle, buffers, counters, group.rank())
    logging.info(
        "[PUSH_RS] enabled TP%d max_m=%d n=%d cross_host=%s workspace=%.3f MiB",
        world_size,
        max_m,
        n,
        cross_host,
        storage.numel() / (1 << 20),
    )
    return state


class PushReduceScatter:
    """Shared workspace with the same ordering contract as the native kernel.

    The caller must serialize eager calls and graph replays using this state.
    RTP's graph runner synchronizes the device between warmup and capture and
    runs inference on its compute stream. Do not insert stream waits here:
    replay bypasses Python, so Python cannot track the last execution stream.
    """

    def __init__(self, kernel, storage, handle, peers, counters, rank):
        self.kernel = kernel
        # Own all mappings for the entire model/graph lifetime.
        self.storage = storage
        self.handle = handle
        self.peers = peers
        self.counters = counters
        self.rank = rank

    def reduce_scatter(self, partial: torch.Tensor, output: torch.Tensor) -> None:
        # Index _ROWS/_LAUNCHES by TP8-equivalent rows (8 * local_m) so the
        # thread count matches per-rank shard vectors across TP2/4/8/16 (single
        # poll/reduce trip per thread on TP4 M=64/128/192/256; unchanged on TP8).
        # The bumper CTA keeps phases consistent when blocks or threads changes.
        scaled_m = partial.shape[0] * 8 // len(self.peers)
        index = min(bisect_left(_ROWS, scaled_m), len(_ROWS) - 1)
        blocks, threads = _LAUNCHES[index]
        blocks = min(blocks, self.counters.numel() - 1)
        self.kernel(
            partial, output, self.peers, self.counters, self.rank, blocks, threads
        )


# BF16 / FP8 AllGather workspaces
# FP8 values and packed UE8M0 scales move together without requantization.

STAGING_MAX_LOCAL_M = 128  # Prefill only; exclusive per-rank input rows.
# Kernel launch tuning uses the gathered (global) row count.
_STAGING_ROWS = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
_BF16_STAGING = (
    (96, 128),
    (64, 256),
    (128, 256),
    (128, 256),
    (96, 512),
    (128, 512),
    (96, 512),
    (128, 512),
    (128, 512),
    (128, 512),
    (128, 512),
    (128, 512),
    (128, 512),
    (128, 512),
)
_FP8_STAGING = (
    (128, 256),
    (64, 256),
    (64, 256),
    (64, 256),
    (96, 256),
    (128, 256),
    (128, 512),
    (128, 512),
    (96, 512),
    (128, 512),
    (128, 512),
    (128, 512),
    (128, 512),
    (128, 512),
)
_DIRECT_ROWS = (1024, 2048, 4096, 8192, 16384, 32768)
_BF16_DIRECT = ((2, 1024), (8, 256), (2, 1024), (8, 512), (8, 1024), (4, 1024))
_FP8_DIRECT = ((2, 1024), (2, 1024), (8, 512), (2, 1024), (64, 1024), (4, 1024))


def _load_custom_ag_kernels(fp8):
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    if fp8:
        return (
            rtp_llm_ops.custom_all_gather_fp8_staging,
            rtp_llm_ops.custom_all_gather_fp8_direct,
        )
    return (
        rtp_llm_ops.custom_all_gather_staging,
        rtp_llm_ops.custom_all_gather_direct,
    )


def create_custom_all_gather(
    group,
    device,
    *,
    max_m: int,
    k: int,
    fp8: bool,
    staging_only: bool = True,
    packed_bytes: Optional[int] = None,
    packed_slots: int = 1,
):
    """Return a workspace or collectively retain the existing AG backend.

    All capability, allocation and multicast mapping checks finish here. Forward
    must never rendezvous or make a rank-local choice to fall back to NCCL.
    max_m is the gathered output capacity (TP times the per-rank input rows).
    packed_bytes reserves a direct-only uint8 packet capacity per rank.
    """
    world_size = group.size()
    if world_size not in (2, 4, 8, 16) or k != 7168:
        return None
    if max_m <= 0 or max_m % world_size:
        raise ValueError("custom AG capacity must be positive and divisible by TP size")
    if packed_slots not in (1, 2):
        raise ValueError("Packed AG supports 1 or 2 output slots")
    if packed_bytes is not None and (
        type(packed_bytes) is not int
        or fp8
        or staging_only
        or packed_bytes <= 0
        or packed_bytes % 16
    ):
        raise ValueError("Packed AG requires direct mode and 16-byte aligned capacity")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Custom AG must be configured before CUDA Graph capture")
    failure = ""
    try:
        import torch.distributed._symmetric_memory as symm

        kernels = _load_custom_ag_kernels(fp8)
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) not in ((10, 0), (10, 3)):
            raise RuntimeError("requires SM100/SM103")
        if symm.get_backend(device) != "CUDA":
            raise RuntimeError("requires the CUDA symmetric-memory backend")
        metadata = (
            socket.gethostname(),
            str(props.uuid),
            max_m,
            k,
            fp8,
            staging_only,
            packed_bytes,
            packed_slots,
            props.multi_processor_count,
            _nvlink_fabric(str(props.uuid)),
        )
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.info(
            "[CUSTOM_AG] existing backend retained: %s", failure or "unsupported peer"
        )
        return None

    peers_metadata = [None] * world_size
    dist.all_gather_object(peers_metadata, metadata, group=group)
    try:
        uuids = [item[1] for item in peers_metadata]
        hostnames = [item[0] for item in peers_metadata]
        cross_host = len(set(hostnames)) > 1
        if (
            any(item[2:-1] != metadata[2:-1] for item in peers_metadata)
            or len(set(uuids)) != world_size
            or not _nvlink_peers(
                uuids,
                hostnames=hostnames,
                fabrics=[item[-1] for item in peers_metadata],
            )
        ):
            raise RuntimeError(
                "requires distinct NVLink peers and matching capacities/precision/SM counts"
            )
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.info(
            "[CUSTOM_AG] existing backend retained: %s",
            failure or "unsupported topology",
        )
        return None

    # Decode has no row-dependent dispatch: reserve staging for its configured
    # token capacity. Prefill switches to direct at STAGING_MAX_LOCAL_M input rows.
    local_staging_m = max_m // world_size
    if not staging_only:
        local_staging_m = min(local_staging_m, STAGING_MAX_LOCAL_M - 1)
    groups = (k + 511) // 512
    if fp8:
        # Four payload vectors plus one vector containing their original sign
        # bits and ready markers. Each phase owns one slot per source rank.
        vectors = local_staging_m * k // 16 + groups * ((local_staging_m + 3) // 4)
        slot_bytes = (vectors + 3) // 4 * 80
    else:
        slot_bytes = local_staging_m * k * 2
    storage = {}
    try:
        if packed_bytes is None:
            storage["staging"] = symm.empty(
                2 * world_size * slot_bytes, dtype=torch.uint8, device=device
            )
        storage["semaphores"] = symm.empty(
            (props.multi_processor_count, 128), dtype=torch.uint8, device=device
        )
        if packed_bytes is not None:
            storage["values"] = symm.empty(
                packed_slots * world_size * packed_bytes, dtype=torch.uint8, device=device
            )
        else:
            storage["values"] = symm.empty(
                (max_m, k), dtype=torch.uint8 if fp8 else torch.bfloat16, device=device
            )
        if fp8:
            storage["scales"] = symm.empty(
                ((max_m + 3) // 4 * 4) * groups, dtype=torch.int32, device=device
            )
        if cross_host and not all(_is_fabric_allocation(t) for t in storage.values()):
            raise RuntimeError("cross-host NVLink requires CUDA FABRIC allocations")
        counters = torch.zeros(
            props.multi_processor_count, dtype=torch.int32, device=device
        )
    except Exception as exc:
        failure = str(exc)
    # Agree before entering any rendezvous, including when only one rank OOMs.
    if not _all_ready(not failure, group):
        logging.warning(
            "[CUSTOM_AG] workspace allocation failed: %s",
            failure or "peer allocation failed",
        )
        return None
    handles = {}
    for name, tensor in storage.items():
        try:
            handle = symm.rendezvous(tensor, group=group)
            if not handle.multicast_ptr:
                raise RuntimeError(f"{name} has no multicast mapping")
            handles[name] = handle
        except Exception as exc:
            failure = str(exc)
        if not _all_ready(not failure, group):
            logging.warning(
                "[CUSTOM_AG] multicast mapping failed: %s",
                failure or "peer mapping failed",
            )
            return None
    if "staging" in storage:
        storage["staging"].zero_()
    storage["semaphores"].zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    workspace = CustomAllGather(
        kernels,
        storage,
        handles,
        counters,
        group.rank(),
        fp8,
        world_size,
        packed_slots=packed_slots if packed_bytes is not None else 1,
    )
    logging.info(
        "[CUSTOM_AG] enabled TP%d max_m=%d k=%d fp8=%s packed_bytes=%s workspace=%.3f MiB",
        world_size,
        max_m,
        k,
        fp8,
        packed_bytes,
        sum(t.numel() * t.element_size() for t in storage.values()) / (1 << 20),
    )
    return workspace


class CustomAllGather:
    """Same-order, serialized collective calls, including graph replay.

    Results alias reusable workspace and must be consumed before the next AG
    with this state. RTP's AG/GEMM caller completes all GEMMs on the same stream.
    Own the symmetric allocations and handles for the entire model/graph lifetime.
    """

    def __init__(
        self,
        kernels,
        storage,
        handles,
        counters,
        rank,
        fp8,
        world_size,
        *,
        packed_slots: int = 1,
    ):
        self.staging_kernel, self.direct_kernel = kernels
        self.storage = storage
        self.handles = handles
        self.counters = counters
        self.rank = rank
        self.fp8 = fp8
        self.world_size = world_size
        self.packed_slots = packed_slots
        self.packed_slot_bytes = (
            storage["values"].numel() // packed_slots
            if storage["values"].ndim == 1
            else 0
        )
        self.pointers = {
            name: int(handle.multicast_ptr) for name, handle in handles.items()
        }

    def _launch(self, m, staging):
        rows = _STAGING_ROWS if staging else _DIRECT_ROWS
        configs = (
            (_FP8_STAGING if self.fp8 else _BF16_STAGING)
            if staging
            else (_FP8_DIRECT if self.fp8 else _BF16_DIRECT)
        )
        blocks, threads = configs[min(bisect_left(rows, m), len(rows) - 1)]
        return min(blocks, self.counters.numel() - 1), threads

    @staticmethod
    def _aligned(tensor):
        # A view may be contiguous with a rank-local, unaligned storage offset.
        # Copy it without changing the group's selected communication backend.
        return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()

    def all_gather(self, local_input, *, staging=True):
        if self.fp8 or self.storage["values"].ndim != 2:
            raise TypeError("BF16 AG requires a BF16 workspace")
        m = local_input.shape[0] * self.world_size
        if not 0 < m <= self.storage["values"].shape[0]:
            raise ValueError("BF16 AG exceeds configured capacity")
        local_input = self._aligned(local_input)
        output = self.storage["values"][:m]
        blocks, threads = self._launch(m, staging)
        if staging:
            self.staging_kernel(
                local_input,
                output,
                self.storage["staging"],
                self.counters,
                self.pointers["staging"],
                self.rank,
                blocks,
                threads,
            )
        else:
            self.direct_kernel(
                local_input,
                output,
                self.storage["semaphores"],
                self.pointers["values"],
                self.pointers["semaphores"],
                self.rank,
                blocks,
                threads,
            )
        return output

    def can_gather_packed(self, size: int) -> bool:
        buffer = self.storage["values"]
        limit = self.packed_slot_bytes if self.packed_slot_bytes else buffer.numel()
        return (
            not self.fp8
            and buffer.ndim == 1
            and buffer.dtype == torch.uint8
            and size % 16 == 0
            and 0 < size * self.world_size <= limit
        )

    def all_gather_packed(self, local_packet: torch.Tensor) -> torch.Tensor:
        size = local_packet.numel()
        if (
            local_packet.ndim != 1
            or local_packet.dtype != torch.uint8
            or not local_packet.is_contiguous()
            or local_packet.device != self.storage["values"].device
            or size % 16
        ):
            raise ValueError(
                "Packed AG requires a contiguous vector-aligned uint8 packet on the configured device"
            )
        if not self.can_gather_packed(size):
            raise ValueError("Packed AG exceeds configured capacity")
        output = self.storage["values"][: size * self.world_size]
        blocks = min(max(8, (size + 16383) // 16384), self.counters.numel())
        self.direct_kernel(
            self._aligned(local_packet).view(1, size),
            output.view(self.world_size, size),
            self.storage["semaphores"],
            self.pointers["values"],
            self.pointers["semaphores"],
            self.rank,
            blocks,
            256,
        )
        return output

    def all_gather_fp8(self, values, wire, *, staging=True):
        if not self.fp8:
            raise TypeError("FP8 AG requires an FP8 workspace")
        m, k = values.shape
        m *= self.world_size
        if not 0 < m <= self.storage["values"].shape[0]:
            raise ValueError("FP8 AG exceeds configured capacity")
        values = self._aligned(values.view(torch.uint8))
        wire = self._aligned(wire)
        output = self.storage["values"][:m]
        scale_rows = (m + 3) // 4 * 4
        scales = self.storage["scales"][: ((k + 511) // 512) * scale_rows].view(
            -1, scale_rows
        )
        blocks, threads = self._launch(m, staging)
        if staging:
            self.staging_kernel(
                values,
                wire,
                output,
                scales,
                self.storage["staging"],
                self.counters,
                self.pointers["staging"],
                self.rank,
                blocks,
                threads,
            )
        else:
            self.direct_kernel(
                values,
                wire,
                output,
                scales,
                self.storage["semaphores"],
                self.pointers["values"],
                self.pointers["scales"],
                self.pointers["semaphores"],
                self.rank,
                blocks,
                threads,
            )
        return output.view(torch.float8_e4m3fn), scales[:, :m].T


@dataclass
class Fp8Activation:
    """Group128 E4M3 rows with TMA-aligned packed UE8M0 scale storage."""

    values: torch.Tensor
    scale_wire: torch.Tensor

    def __post_init__(self):
        if (
            self.values.ndim != 2
            or self.values.dtype != torch.float8_e4m3fn
            or not self.values.is_contiguous()
        ):
            raise ValueError("FP8 activation values must be contiguous E4M3 [M,K]")
        m, k = self.values.shape
        if (
            k % 128
            or self.scale_wire.shape != ((k + 511) // 512, (m + 3) // 4 * 4)
            or self.scale_wire.dtype != torch.int32
            or not self.scale_wire.is_contiguous()
            or self.scale_wire.device != self.values.device
        ):
            raise ValueError("FP8 activation scales must be packed UE8M0 group128")

    @property
    def shape(self):
        return self.values.shape

    @property
    def device(self):
        return self.values.device

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def is_cuda(self):
        return self.values.is_cuda


# BF16 TP workspace ownership


_tp_all_gather_transpose: Optional["CustomAllGatherTranspose"] = None
_DEFAULT_AG_TRANSPOSE_MAX_BYTES = 96 * 1024 * 1024  # 96 MiB gathered capacity


class CustomAllGatherTranspose:
    """SM100/SM103 NVSwitch multicast AllGather with fused last-dim transpose.

    Gathers [rows, cols] across TP ranks into caller-owned [rows, TP * cols]
    in a single CUDA kernel using fixed-grid MulticastBarrier + multimem.st.
    """

    def __init__(
        self,
        kernel,
        workspace: torch.Tensor,
        semaphores: torch.Tensor,
        workspace_handle,
        semaphore_handle,
        rank: int,
        world_size: int,
        blocks: int,
        threads: int,
    ):
        self.kernel = kernel
        self.workspace = workspace
        self.semaphores = semaphores
        # Retain symmetric-memory handles for the lifetime of the workspace.
        self._handles = (workspace_handle, semaphore_handle)
        self.workspace_mc_ptr = int(workspace_handle.multicast_ptr)
        self.semaphore_mc_ptr = int(semaphore_handle.multicast_ptr)
        self.rank = rank
        self.world_size = world_size
        self.slot_bytes = workspace.numel() // world_size
        self.blocks = blocks
        self.threads = threads

    def can_run(self, local_input: torch.Tensor, output: Optional[torch.Tensor] = None) -> bool:
        if (
            not local_input.is_cuda
            or local_input.device != self.workspace.device
            or local_input.dim() != 2
            or not local_input.is_contiguous()
            or local_input.numel() == 0
            or local_input.data_ptr() % 16 != 0
        ):
            return False
        row_bytes = local_input.size(1) * local_input.element_size()
        if row_bytes % 16 != 0 or local_input.nbytes > self.slot_bytes:
            return False
        if output is not None:
            if (
                not output.is_cuda
                or output.device != local_input.device
                or output.dtype != local_input.dtype
                or output.dim() != 2
                or not output.is_contiguous()
                or output.shape != (local_input.size(0), local_input.size(1) * self.world_size)
                or output.data_ptr() % 16 != 0
            ):
                return False
            in_begin = local_input.data_ptr()
            in_end = in_begin + local_input.nbytes
            out_begin = output.data_ptr()
            out_end = out_begin + output.nbytes
            if not (in_end <= out_begin or out_end <= in_begin):
                return False
        return True

    def all_gather_transpose(
        self, local_input: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if output is None:
            output = torch.empty(
                (local_input.size(0), local_input.size(1) * self.world_size),
                dtype=local_input.dtype,
                device=local_input.device,
            )
        self.kernel(
            local_input,
            output,
            self.workspace,
            self.semaphores,
            self.workspace_mc_ptr,
            self.semaphore_mc_ptr,
            self.rank,
            self.blocks,
            self.threads,
        )
        return output


def create_custom_all_gather_transpose(
    group,
    device,
    *,
    max_bytes: int = _DEFAULT_AG_TRANSPOSE_MAX_BYTES,
    blocks: int = 128,
    threads: int = 512,
) -> Optional[CustomAllGatherTranspose]:
    """Collectively create an SM100/SM103 multicast AllGather+Transpose workspace."""
    world_size = group.size()
    if world_size not in (2, 4, 8, 16) or max_bytes <= 0:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    slot_bytes = ((max_bytes + world_size - 1) // world_size + 15) // 16 * 16
    total_bytes = slot_bytes * world_size
    failure = ""
    try:
        import torch.distributed._symmetric_memory as symm
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        kernel = getattr(rtp_llm_ops, "custom_all_gather_transpose", None)
        if kernel is None:
            raise RuntimeError("custom_all_gather_transpose op unavailable")
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) not in ((10, 0), (10, 3)):
            raise RuntimeError("requires SM100/SM103")
        if symm.get_backend(device) != "CUDA":
            raise RuntimeError("requires CUDA symmetric-memory backend")
        launch_blocks = min(blocks, props.multi_processor_count)
        metadata = (
            socket.gethostname(),
            str(props.uuid),
            total_bytes,
            launch_blocks,
            threads,
            props.multi_processor_count,
            _nvlink_fabric(str(props.uuid)),
        )
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.info(
            "[CUSTOM_AG_TRANSPOSE] NCCL fallback retained: %s",
            failure or "unsupported peer",
        )
        return None

    peers_metadata = [None] * world_size
    dist.all_gather_object(peers_metadata, metadata, group=group)
    try:
        uuids = [item[1] for item in peers_metadata]
        hostnames = [item[0] for item in peers_metadata]
        cross_host = len(set(hostnames)) > 1
        if (
            any(item[2:-1] != metadata[2:-1] for item in peers_metadata)
            or len(set(uuids)) != world_size
            or not _nvlink_peers(
                uuids,
                hostnames=hostnames,
                fabrics=[item[-1] for item in peers_metadata],
            )
        ):
            raise RuntimeError("requires distinct NVLink peers with matching SM counts")
    except Exception as exc:
        failure = str(exc)
    if not _all_ready(not failure, group):
        logging.info(
            "[CUSTOM_AG_TRANSPOSE] NCCL fallback retained: %s",
            failure or "unsupported topology",
        )
        return None

    try:
        workspace = symm.empty(total_bytes, dtype=torch.uint8, device=device)
        semaphores = symm.empty(
            (props.multi_processor_count, 128), dtype=torch.uint8, device=device
        )
        if cross_host and not (
            _is_fabric_allocation(workspace) and _is_fabric_allocation(semaphores)
        ):
            raise RuntimeError("cross-host NVLink requires CUDA FABRIC allocations")
    except Exception as exc:
        failure = str(exc)
        workspace = None
        semaphores = None
    if not _all_ready(not failure, group):
        logging.warning(
            "[CUSTOM_AG_TRANSPOSE] workspace allocation failed: %s",
            failure or "peer allocation failed",
        )
        return None

    try:
        ws_handle = symm.rendezvous(workspace, group=group)
        sem_handle = symm.rendezvous(semaphores, group=group)
        if not ws_handle.multicast_ptr or not sem_handle.multicast_ptr:
            raise RuntimeError("missing multicast mapping")
    except Exception as exc:
        failure = str(exc)
        ws_handle = None
        sem_handle = None
    if not _all_ready(not failure, group):
        logging.warning(
            "[CUSTOM_AG_TRANSPOSE] multicast mapping failed: %s",
            failure or "peer mapping failed",
        )
        return None

    semaphores.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    comm = CustomAllGatherTranspose(
        kernel,
        workspace,
        semaphores,
        ws_handle,
        sem_handle,
        group.rank(),
        world_size,
        launch_blocks,
        threads,
    )
    logging.info(
        "[CUSTOM_AG_TRANSPOSE] enabled TP%d capacity=%.1f MiB blocks=%d threads=%d",
        world_size,
        total_bytes / (1024 * 1024),
        launch_blocks,
        threads,
    )
    return comm


def all_gather_transpose_tp(
    local_input: torch.Tensor, output: Optional[torch.Tensor] = None
) -> Optional[torch.Tensor]:
    """Fast-path TP AllGather+Transpose ([rows, cols] -> [rows, TP*cols]) if enabled."""
    comm = _tp_all_gather_transpose
    if comm is None or not comm.can_run(local_input, output):
        return None
    return comm.all_gather_transpose(local_input, output)


class Bf16TpCollectives:
    """Initialize private staging and Push RS workspaces before Graph capture.

    Calls sharing these workspaces must execute serially on the compute stream.
    The owner must retain allocations and mappings while captured graphs use
    them. Inputs beyond the configured capacity keep the existing collective
    path.
    """

    def __init__(self, device, *, max_tokens, hidden_size):
        group = _get_group(Group.TP)
        self.tp_size = group.size()
        self.max_tokens = int(max_tokens)
        self.hidden_size = int(hidden_size)
        if self.max_tokens <= 0 or self.max_tokens % self.tp_size:
            raise ValueError(
                "BF16 TP collective capacity must be positive and divisible by TP"
            )
        # Boundary gathers use a private buffer and select their backend
        # independently of the global custom-AllReduce policy.
        self.modeling_gather = _get_symm_mem().TorchSymmMemCommunicator(group, device)
        self.gather = create_custom_all_gather(
            group,
            device,
            max_m=self.max_tokens,
            k=self.hidden_size,
            fp8=False,
        )
        self.scatter = create_push_reduce_scatter(
            group,
            device,
            max_m=self.max_tokens,
            n=self.hidden_size,
        )
        self.output = (
            torch.empty(
                (self.max_tokens // self.tp_size, self.hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
            if self.scatter is not None
            else None
        )
        logging.info(
            "[BF16_TP_COLLECTIVES] TP%d max_tokens=%d hidden=%d AG=%s RS=%s boundary_AG=%s",
            self.tp_size,
            self.max_tokens,
            self.hidden_size,
            "custom_staging" if self.gather is not None else "nccl",
            "push" if self.scatter is not None else "nccl",
            "nccl" if self.modeling_gather.disabled else "bf16_multimem",
        )

    def all_gather_modeling_boundary(self, local_input):
        if self.modeling_gather.should_torch_symm_mem_allgather(local_input):
            gathered = self.modeling_gather.all_gather(local_input)
            if gathered is not None:
                return gathered.view(
                    self.tp_size * local_input.shape[0], *local_input.shape[1:]
                )
        # Unsupported inputs or multicast keep the existing collective.
        # The physical token/request layout is retained.
        return all_gather(local_input, Group.TP)

    def all_gather(self, local_input):
        physical_tokens = local_input.shape[0] * self.tp_size
        if self.gather is None or physical_tokens > self.max_tokens:
            return all_gather(local_input, Group.TP)
        if (
            local_input.dtype != torch.bfloat16
            or local_input.shape[1] != self.hidden_size
        ):
            raise ValueError(
                "Staging AG requires BF16 inputs with the configured hidden size"
            )
        return self.gather.all_gather(local_input)

    def reduce_scatter(self, partial):
        if self.scatter is None or partial.shape[0] > self.max_tokens:
            return reduce_scatter_bf16(partial, Group.TP)
        if (
            partial.dtype != torch.bfloat16
            or partial.shape[1] != self.hidden_size
            or partial.shape[0] % self.tp_size
        ):
            raise ValueError("Push RS requires TP-padded BF16 projections")
        output = self.output[: partial.shape[0] // self.tp_size]
        self.scatter.reduce_scatter(partial.contiguous(), output)
        return output


# MLA Decode context-parallel communication


@lru_cache(maxsize=1)
def _get_mla_dcp_kernels():
    from rtp_llm.models_py.triton_kernels.mla.dcp import _combine_a2a, _pack_a2a

    return _pack_a2a, _combine_a2a


class MlaDcpCommunicator:
    """Communication state shared by serial MLA layers in one TP group.

    Q is contiguous [local_heads,T,D]; partial O/LSE are [T,all_heads,L]
    and [T,all_heads]. combine returns BF16 [local_heads,T,D], with D defaulting
    to the latent dimension or explicitly selecting a projected output width.
    LSE is base-2.
    The local MLA adapter supplies O=0/LSE=-inf for empty shards.
    Prefill exchanges [T,local_heads,D] queries for [local_T,all_heads,D]
    and restores the projected outputs through the inverse layout exchange.
    """

    is_query_cp_layout: bool = False

    def __init__(self, local_heads, q_dim, latent_dim, dtype, device):
        self.group = get_process_group(Group.TP)
        self.size = torch.distributed.get_world_size(self.group)
        self.rank = torch.distributed.get_rank(self.group)
        self.local_heads = local_heads
        self.heads = local_heads * self.size
        self.q_dim = q_dim
        self.latent_dim = latent_dim
        self.dtype = dtype
        self.device = torch.device(device)
        contract = (local_heads, q_dim, latent_dim, str(dtype))
        contracts = [None] * self.size
        torch.distributed.all_gather_object(contracts, contract, group=self.group)
        if any(value != contract for value in contracts):
            raise ValueError(
                f"MLA DCP initialization differs across TP ranks: {contracts}"
            )
        if (
            dtype not in (torch.bfloat16, torch.float8_e4m3fn)
            or latent_dim % 2
            or min(local_heads, q_dim, latent_dim) <= 0
        ):
            raise ValueError(
                "MLA DCP requires BF16/E4M3 Q and an even latent dimension"
            )
        self._pack_a2a, self._combine_a2a = _get_mla_dcp_kernels()
        logging.info(
            "[MLA_DCP] backend=a2a tp=%d rank=%d world_rank=%d dp_rank=%d",
            self.size,
            self.rank,
            torch.distributed.get_rank(),
            torch.distributed.get_rank() // self.size,
        )

    def scatter_queries(self, query):
        if (
            query.ndim != 3
            or query.shape[1:] != (self.local_heads, self.q_dim)
            or query.shape[0] % self.size
            or query.dtype != self.dtype
            or query.device != self.device
        ):
            raise ValueError(
                "MLA Prefill Q must be TP-aligned [T,local_heads,D] on the configured device"
            )
        tokens = query.shape[0] // self.size
        if self.size == 1 or tokens == 0:
            return query.reshape(tokens, self.heads, self.q_dim).contiguous()
        send = query.reshape(
            self.size, tokens, self.local_heads, self.q_dim
        ).contiguous()
        wire_dtype = torch.uint8 if query.dtype == torch.float8_e4m3fn else query.dtype
        received = all_to_all_single(send.view(wire_dtype), Group.TP).view(query.dtype)
        return (
            received.permute(1, 0, 2, 3)
            .reshape(tokens, self.heads, self.q_dim)
            .contiguous()
        )

    def restore_queries(self, output):
        if (
            output.ndim != 3
            or output.shape[1] != self.heads
            or output.shape[2] <= 0
            or output.dtype != torch.bfloat16
            or output.device != self.device
        ):
            raise ValueError(
                "MLA Prefill O must be BF16 [local_T,all_heads,D] on the configured device"
            )
        tokens, _, dim = output.shape
        if self.size == 1 or tokens == 0:
            return output.reshape(
                tokens * self.size, self.local_heads, dim
            ).contiguous()
        send = (
            output.reshape(tokens, self.size, self.local_heads, dim)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        return all_to_all_single(send, Group.TP).reshape(
            tokens * self.size, self.local_heads, dim
        )

    def query_gather(self, local_q):
        _, tokens, _ = local_q.shape
        if (
            local_q.shape != (self.local_heads, tokens, self.q_dim)
            or not local_q.is_contiguous()
            or local_q.dtype != self.dtype
            or local_q.device != self.device
        ):
            raise ValueError(
                "MLA DCP Q must be contiguous [local_heads,T,D] on the configured device"
            )
        output = local_q.new_empty(self.heads, tokens, self.q_dim)
        # NCCL copies FP8 codes without needing FP8 reduction support.
        wire_dtype = torch.uint8 if self.dtype == torch.float8_e4m3fn else self.dtype
        all_gather_into(
            output=output.view(wire_dtype),
            tensor=local_q.view(wire_dtype),
            group=Group.TP,
        )
        return output

    def combine(
        self,
        partial_o,
        partial_lse,
        local_seq_lens,
        *,
        output_dim: Optional[int] = None,
    ):
        import triton

        tokens, heads, dim = partial_o.shape
        expected_dim = self.latent_dim if output_dim is None else output_dim
        if (
            heads != self.heads
            or dim != expected_dim
            or dim <= 0
            or dim % 2
            or partial_o.dtype != torch.bfloat16
            or not partial_o.is_contiguous()
            or partial_lse.shape != (tokens, heads)
            or partial_lse.dtype != torch.float32
            or not partial_lse.is_contiguous()
            or local_seq_lens.numel() != tokens
            or not local_seq_lens.is_contiguous()
            or local_seq_lens.dtype != torch.int32
            or not (
                partial_o.device
                == partial_lse.device
                == local_seq_lens.device
                == self.device
            )
        ):
            raise ValueError(
                "MLA DCP combine requires BF16 O[T,H,L], FP32 LSE[T,H] and int32 lengths[T]"
            )
        shape = (self.size, tokens, self.local_heads, dim + 2)
        packed = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
        self._pack_a2a[(tokens, heads)](
            partial_o,
            partial_lse,
            local_seq_lens,
            packed,
            packed.view(torch.float32),
            tokens,
            heads=heads,
            local_heads=self.local_heads,
            dim=dim,
            block=triton.next_power_of_2(dim),
        )
        received = all_to_all_single(packed, Group.TP)
        output = partial_o.new_empty(self.local_heads, tokens, dim)
        self._combine_a2a[(tokens, self.local_heads)](
            received,
            received.view(torch.float32),
            output,
            tokens,
            local_heads=self.local_heads,
            dim=dim,
            cp_size=self.size,
            block=triton.next_power_of_2(dim),
        )
        return output


_communicators = {}


def _communicator_key(config, device, dtype):
    return (
        get_process_group(Group.TP),
        device,
        config.head_num,
        config.kv_lora_rank,
        config.rope_head_dim,
        dtype,
    )


def get_mla_dcp(config, device, dtype):
    key = _communicator_key(config, device, dtype)
    if key not in _communicators:
        _communicators[key] = MlaDcpCommunicator(
            config.head_num,
            config.kv_lora_rank + config.rope_head_dim,
            config.kv_lora_rank,
            dtype,
            device,
        )
    return _communicators[key]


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
    "all_to_all_single",
    "get_process_group",
    "reduce_scatter",
    "barrier",
    "reduce_scatter_bf16",
    "create_custom_all_gather",
    "CustomAllGather",
    "create_push_reduce_scatter",
    "PushReduceScatter",
    "is_same_host_group",
    "Fp8Activation",
    "MlaDcpCommunicator",
    "get_mla_dcp",
    "Bf16TpCollectives",
    "CustomAllGatherTranspose",
    "create_custom_all_gather_transpose",
    "all_gather_transpose_tp",
]
