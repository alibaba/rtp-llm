from __future__ import annotations

import gc
import hashlib
import logging
import os
import re
from datetime import timedelta
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from rtp_llm.models_py.distributed.nvlink_comm import NvlinkCommunicator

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
_nvlink_comms: Dict[Group, object] = {}
_nvlink_comms_by_pg_id: Dict[int, object] = {}
_stage_gloo_group: Optional[torch.distributed.ProcessGroup] = None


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
    global _parallelism_config, _initialized, _cpu_tp_broadcaster_base_path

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
    _init_nvlink_comms(parallelism_config, backend)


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
    global _stage_gloo_group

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
        if backend == "gloo":
            _stage_gloo_group = (
                _group_map[stage_key] if stage_key in _group_map else None
            )
        elif torch.distributed.is_initialized() and tp_size * dp_size > 1:
            for stage_ranks in layout.groups(Group.STAGE):
                stage_gloo = torch.distributed.new_group(
                    ranks=stage_ranks,
                    backend="gloo",
                    timeout=timedelta(days=36500),
                )
                if world_rank in stage_ranks:
                    _stage_gloo_group = stage_gloo
                torch.distributed.barrier()
    else:
        _group_map[Group.STAGE] = torch.distributed.group.WORLD
        if backend == "gloo":
            _stage_gloo_group = torch.distributed.group.WORLD
        elif torch.distributed.is_initialized() and world_size > 1:
            _stage_gloo_group = torch.distributed.new_group(
                backend="gloo",
                timeout=timedelta(days=36500),
            )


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
        pg_world = _group_map[Group.WORLD] if Group.WORLD in _group_map else None
        if pg_world is not None:
            mode_to_group[_CPP_PARALLEL_MODE_TP] = pg_world

    # A pure-DP world is also its only DP group.
    if (
        _parallelism_config is not None
        and _parallelism_config.dp_size > 1
        and _parallelism_config.world_size == _parallelism_config.dp_size
        and _CPP_PARALLEL_MODE_DP not in registered_modes
    ):
        pg_world = _group_map[Group.WORLD] if Group.WORLD in _group_map else None
        if pg_world is not None:
            mode_to_group[_CPP_PARALLEL_MODE_DP] = pg_world

    p2p_groups: Dict[str, torch.distributed.ProcessGroup] = {}
    if _parallelism_config is not None and _parallelism_config.pp_size > 1:
        pp_group = _get_group(Group.PP)
        mode_to_group[_CPP_PARALLEL_MODE_PP] = pp_group
        p2p_groups[_PP_DEVICE_GROUP_NAME] = pp_group
        p2p_groups[_PP_CPU_GROUP_NAME] = _get_group(Group.PP, cpu_backend=True)
        result_key = f"PP_RESULT{_parallelism_config.dp_rank}"
        result_group = _group_map[result_key] if result_key in _group_map else None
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
        if (
            not tensor.is_cuda
            and (dest is None or not dest.is_cuda)
            and mode == _CPP_PARALLEL_MODE_STAGE
            and _stage_gloo_group is not None
        ):
            target = dest if dest is not None else tensor
            if dest is not None:
                target.copy_(tensor)
            torch.distributed.all_reduce(
                target,
                op=(
                    _REDUCE_OPS[op]
                    if op in _REDUCE_OPS
                    else torch.distributed.ReduceOp.SUM
                ),
                group=_stage_gloo_group,
            )
            return target
        target = dest if dest is not None else tensor
        nvlink_comm = (
            _nvlink_comms_by_pg_id[id(pg)] if id(pg) in _nvlink_comms_by_pg_id else None
        )
        if (
            op == 0
            and tensor.is_cuda
            and target.is_cuda
            and tensor.shape == target.shape
            and tensor.dtype == target.dtype
            and tensor.device == target.device
            and target.is_contiguous()
            and nvlink_comm is not None
            and nvlink_comm.can_all_reduce(tensor)
        ):
            return nvlink_comm.all_reduce(tensor, out=target)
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
    global _parallelism_config, _initialized, _cpu_tp_broadcaster_base_path
    global _canonical_p2p, _stage_gloo_group

    rank = torch.distributed.get_rank()
    logging.info(f"[rank: {rank}] Destroying distributed environment")

    from rtp_llm.models_py.utils.arch import is_cuda

    if is_cuda():
        from rtp_llm.models_py.distributed.user_buffers import (
            destroy_user_buffers_communicator,
        )

        destroy_user_buffers_communicator()
    _destroy_nvlink_comms()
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
    _stage_gloo_group = None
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


def _group_is_single_node(parallelism_config: ParallelismConfig, group: Group) -> bool:
    if group == Group.WORLD:
        return parallelism_config.world_size <= parallelism_config.local_world_size
    ranks = RankLayout.from_parallelism_config(parallelism_config).group_of(
        group, parallelism_config.world_rank
    )
    local_world_size = parallelism_config.local_world_size
    return min(ranks) // local_world_size == max(ranks) // local_world_size


def _init_nvlink_comms(
    parallelism_config: ParallelismConfig,
    backend: str,
) -> None:
    """Initialize pure-IPC NVLink communicators for single-node SM100/SM103 P2P groups.

    Deduplicates communicators when multiple Group enums alias the same
    ProcessGroup (e.g. TP8==STAGE==WORLD or DP8==STAGE==WORLD) so each unique
    group allocates at most one static IPC slab. Gracefully falls back on
    non-SM10x, multi-node, PCIe-only, non-CUDA, or unsupported world sizes.
    """
    _destroy_nvlink_comms()
    if backend != "nccl":
        return
    from rtp_llm.models_py.utils.arch import is_cuda

    if not is_cuda() or not torch.cuda.is_available():
        return
    device_idx = torch.cuda.current_device()
    major, _ = torch.cuda.get_device_capability(device_idx)
    if major != 10:
        return

    from rtp_llm.models_py.distributed.nvlink_comm import (
        NvlinkCommInitError,
        NvlinkCommunicator,
    )

    seen_pg_ids: Dict[int, Optional[NvlinkCommunicator]] = {}
    for group in (Group.TP, Group.DP, Group.STAGE, Group.WORLD):
        try:
            pg = _get_group(group)
        except (ValueError, RuntimeError):
            continue
        pg_size = torch.distributed.get_world_size(pg)
        if pg_size not in (2, 4, 8):
            continue
        if not _group_is_single_node(parallelism_config, group):
            continue
        pg_id = id(pg)
        if pg_id not in seen_pg_ids:
            try:
                comm: Optional[NvlinkCommunicator] = NvlinkCommunicator(
                    pg, device=device_idx
                )
                logging.info(
                    f"[rank: {parallelism_config.world_rank}] Initialized NvlinkCommunicator "
                    f"for group={group.name} (size={pg_size}, sm{major})"
                )
            except NvlinkCommInitError as exc:
                logging.info(
                    f"[rank: {parallelism_config.world_rank}] Skipping NvlinkCommunicator "
                    f"for group={group.name}: {exc}"
                )
                comm = None
            seen_pg_ids[pg_id] = comm
        comm = seen_pg_ids[pg_id]
        if comm is not None:
            _nvlink_comms[group] = comm
            _nvlink_comms_by_pg_id[pg_id] = comm


def _destroy_nvlink_comms() -> None:
    destroyed_ids = set()
    for comm in _nvlink_comms.values():
        cid = id(comm)
        if cid not in destroyed_ids:
            destroyed_ids.add(cid)
            try:
                comm.destroy()
            except Exception:
                logging.exception("Failed to destroy NvlinkCommunicator")
    _nvlink_comms.clear()
    _nvlink_comms_by_pg_id.clear()


def get_nvlink_comm(group: Group):
    """Return the active NvlinkCommunicator for ``group``, or None if unavailable."""
    return _nvlink_comms[group] if group in _nvlink_comms else None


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

    nvlink_comm = _nvlink_comms[group] if group in _nvlink_comms else None
    if nvlink_comm is not None and nvlink_comm.can_all_reduce(tensor):
        return nvlink_comm.all_reduce(tensor, out=tensor if inplace else None)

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

    nvlink_comm = _nvlink_comms[group] if group in _nvlink_comms else None
    if nvlink_comm is not None and tensor.is_cuda:
        total_bytes = nvlink_comm.world_size * tensor.numel() * tensor.element_size()
        if nvlink_comm.can_all_gather(total_bytes):
            return nvlink_comm.all_gather(tensor)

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


def nvlink_reduce_scatter(
    nvlink_comm: Optional[NvlinkCommunicator], src: torch.Tensor
) -> Optional[torch.Tensor]:
    """Deterministic IEEE-FP32 ReduceScatter over ``nvlink_comm`` (fixed 0..W-1 order).

    Uses a single ``all_reduce`` for decode / captured tensors within ``ar_max_bytes``
    and chunks larger eager prefill tensors along dim 0 so large cached vs. cold
    prefills never fall back to NCCL ring BF16/FP32 non-associative summation order.
    """
    if (
        nvlink_comm is None
        or nvlink_comm._destroyed
        or not src.is_cuda
        or src.ndim < 2
        or src.device != nvlink_comm.device
        or src.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    world_size = nvlink_comm.world_size
    if src.shape[0] % world_size != 0:
        return None
    chunk = src.shape[0] // world_size
    if chunk == 0 or src[0].numel() == 0:
        return src[:0].contiguous()

    total_bytes = src.numel() * src.element_size()
    two_shot_ok = (world_size == 2) or (
        2 * ((total_bytes // 16 + world_size - 1) // world_size) * 16
        <= nvlink_comm.ar_slot_bytes
    )
    if (
        total_bytes % 16 == 0
        and total_bytes <= nvlink_comm.ar_max_bytes
        and two_shot_ok
    ):
        reduced = nvlink_comm.all_reduce(src)
        return reduced[
            nvlink_comm.rank * chunk : (nvlink_comm.rank + 1) * chunk
        ].contiguous()

    if torch.cuda.is_current_stream_capturing():
        return None

    row_bytes = src[0].numel() * src.element_size()
    limit_bytes = (
        nvlink_comm.ar_max_bytes
        if world_size == 2
        else min(
            nvlink_comm.ar_max_bytes,
            (nvlink_comm.ar_slot_bytes // 32) * 16 * world_size,
        )
    )
    align_rows = 8 * world_size
    step_rows = ((limit_bytes // row_bytes) // align_rows) * align_rows
    if step_rows <= 0:
        return None

    out = torch.empty((chunk, *src.shape[1:]), device=src.device, dtype=src.dtype)
    my_s = nvlink_comm.rank * chunk
    my_e = my_s + chunk
    for s in range(0, src.shape[0], step_rows):
        e = min(s + step_rows, src.shape[0])
        sl = src[s:e]
        rem = sl.shape[0] % align_rows
        if rem != 0:
            pad_buf = torch.zeros(
                (sl.shape[0] + align_rows - rem, *src.shape[1:]),
                device=src.device,
                dtype=src.dtype,
            )
            pad_buf[: sl.shape[0]].copy_(sl)
            red = nvlink_comm.all_reduce(pad_buf)[: sl.shape[0]]
        else:
            red = nvlink_comm.all_reduce(sl)
        ov_s = max(s, my_s)
        ov_e = min(e, my_e)
        if ov_s < ov_e:
            out[ov_s - my_s : ov_e - my_s].copy_(red[ov_s - s : ov_e - s])
    return out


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


def all_gather_packed(
    tensors: Sequence[torch.Tensor],
    group: Group,
    outs: Optional[Sequence[torch.Tensor]] = None,
) -> List[torch.Tensor]:
    """All-gather a list of heterogeneous tensors in one fused NVLink launch when eligible.

    Falls back cleanly to per-tensor ``torch.distributed.all_gather_into_tensor``
    when the NVLink communicator is unavailable or the packed payload exceeds
    its static IPC slot capacity.
    """
    if not tensors:
        return []
    nvlink_comm = _nvlink_comms[group] if group in _nvlink_comms else None
    if nvlink_comm is not None and all(t.is_cuda for t in tensors):
        total_bytes = sum(
            ((t.numel() * t.element_size() + 15) // 16) * 16 * nvlink_comm.world_size
            for t in tensors
        )
        if nvlink_comm.can_all_gather(total_bytes):
            return nvlink_comm.all_gather_packed(tensors, outs=outs)

    process_group = _get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    results: List[torch.Tensor] = []
    for idx, t in enumerate(tensors):
        src = t if t.is_contiguous() else t.contiguous()
        if outs is not None:
            out = outs[idx]
        elif src.ndim == 0:
            out = torch.empty((world_size,), device=src.device, dtype=src.dtype)
        else:
            out = torch.empty(
                (world_size * src.shape[0], *src.shape[1:]),
                device=src.device,
                dtype=src.dtype,
            )
        torch.distributed.all_gather_into_tensor(out, src, group=process_group)
        results.append(out)
    return results


def all_reduce_residual_rmsnorm(
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    group: Group,
    *,
    out: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    weight_offset: float = 0.0,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Fused 1-shot NVLink AllReduce [+ Residual Add] + RMSNorm with clean fallback."""
    nvlink_comm = _nvlink_comms[group] if group in _nvlink_comms else None
    if (
        nvlink_comm is not None
        and tensor.ndim == 2
        and nvlink_comm.can_all_reduce(tensor)
        and tensor.numel() * tensor.element_size() <= nvlink_comm.ar_slot_bytes
        and (tensor.shape[-1] * tensor.element_size()) % 16 == 0
    ):
        return nvlink_comm.all_reduce_residual_rmsnorm(
            tensor,
            residual,
            weight,
            eps,
            out=out,
            residual_out=residual_out,
            weight_offset=weight_offset,
        )

    reduced = all_reduce(tensor, group, inplace=False)
    if residual is not None:
        summed = reduced + residual
        if residual_out is not None:
            residual_out.copy_(summed)
            res_ret = residual_out
        else:
            res_ret = summed
        x = summed
    else:
        res_ret = None
        x = reduced
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = weight.float() + weight_offset if weight_offset != 0.0 else weight.float()
    normed = (x_f32 * inv_rms * w).to(tensor.dtype)
    if out is not None:
        out.copy_(normed)
        normed = out
    if residual is not None:
        assert res_ret is not None
        return normed, res_ret
    return normed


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
    "all_reduce_residual_rmsnorm",
    "all_gather",
    "all_gather_packed",
    "get_nvlink_comm",
    "reduce_scatter",
    "barrier",
]
