import json
import logging
import os
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, Optional

import torch
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.py_config_modules import (
    MIN_WORKER_INFO_PORT_NUM,
    WORKER_INFO_PORT_NUM,
    LoadConfig,
    PyEnvConfigs,
    ServerConfig,
)
from rtp_llm.ops import (
    ArpcConfig,
    CacheStoreConfig,
    ConcurrencyConfig,
    DashScGrpcConfig,
    DeviceResourceConfig,
    FfnDisAggregateConfig,
    FMHAConfig,
    GrammarConfig,
    GrpcConfig,
    HWKernelConfig,
    MiscellaneousConfig,
    ModelSpecificConfig,
    MoeConfig,
    NcclCommConfig,
    ParallelismConfig,
    PDSepConfig,
    ProfilingDebugLoggingConfig,
    RoleType,
    RuntimeConfig,
    SpeculativeExecutionConfig,
    VitSeparation,
)
from rtp_llm.utils.scr_local_comm import cache_store_advertise_ip


@dataclass
class EngineConfig:
    """Engine configuration collection created from py_env_configs.

    It contains only configuration objects that are related to py_env_configs,
    not model-specific configs like PyModelConfig or MMModelConfig.
    """

    # Parallelism and runtime configs
    parallelism_config: ParallelismConfig
    runtime_config: RuntimeConfig
    # C++ uses this for NCCL ip/ports
    nccl_comm_config: NcclCommConfig
    # C++ reads rpc_server_port, embedding_rpc_server_port, http_port from this
    server_config: ServerConfig

    # Specialized configs from py_env_configs
    pd_sep_config: PDSepConfig
    concurrency_config: ConcurrencyConfig
    fmha_config: FMHAConfig
    kv_cache_config: KVCacheConfig
    profiling_debug_logging_config: ProfilingDebugLoggingConfig
    hw_kernel_config: HWKernelConfig
    device_resource_config: DeviceResourceConfig
    moe_config: MoeConfig
    model_specific_config: ModelSpecificConfig
    sp_config: SpeculativeExecutionConfig
    cache_store_config: CacheStoreConfig
    misc_config: MiscellaneousConfig
    arpc_config: ArpcConfig
    grpc_config: GrpcConfig
    dash_sc_grpc_config: DashScGrpcConfig
    grammar_config: GrammarConfig
    load_config: LoadConfig

    def to_string(self) -> str:
        """Return a formatted string representation of EngineConfig for debugging.

        Returns:
            A multi-line string containing all configuration information.
        """
        lines = []
        lines.append("=" * 80)
        lines.append("EngineConfig")
        lines.append("=" * 80)

        # Parallelism and runtime configs
        lines.append("\n[ParallelismConfig]")
        if hasattr(self.parallelism_config, "to_string"):
            lines.append(self.parallelism_config.to_string())
        else:
            lines.append(str(self.parallelism_config))

        lines.append("\n[RuntimeConfig]")
        if hasattr(self.runtime_config, "to_string"):
            lines.append(self.runtime_config.to_string())
        else:
            lines.append(str(self.runtime_config))

        # Specialized configs
        lines.append("\n[PDSepConfig]")
        if hasattr(self.pd_sep_config, "to_string"):
            lines.append(self.pd_sep_config.to_string())
        else:
            lines.append(str(self.pd_sep_config))

        lines.append("\n[ConcurrencyConfig]")
        if hasattr(self.concurrency_config, "to_string"):
            lines.append(self.concurrency_config.to_string())
        else:
            lines.append(str(self.concurrency_config))

        lines.append("\n[FMHAConfig]")
        if hasattr(self.fmha_config, "to_string"):
            lines.append(self.fmha_config.to_string())
        else:
            lines.append(str(self.fmha_config))

        lines.append("\n[KVCacheConfig]")
        if hasattr(self.kv_cache_config, "to_string"):
            lines.append(self.kv_cache_config.to_string())
        else:
            lines.append(str(self.kv_cache_config))

        lines.append("\n[ProfilingDebugLoggingConfig]")
        if hasattr(self.profiling_debug_logging_config, "to_string"):
            lines.append(self.profiling_debug_logging_config.to_string())
        else:
            lines.append(str(self.profiling_debug_logging_config))

        lines.append("\n[HWKernelConfig]")
        if hasattr(self.hw_kernel_config, "to_string"):
            lines.append(self.hw_kernel_config.to_string())
        else:
            lines.append(str(self.hw_kernel_config))

        lines.append("\n[DeviceResourceConfig]")
        if hasattr(self.device_resource_config, "to_string"):
            lines.append(self.device_resource_config.to_string())
        else:
            lines.append(str(self.device_resource_config))

        lines.append("\n[MoeConfig]")
        if hasattr(self.moe_config, "to_string"):
            lines.append(self.moe_config.to_string())
        else:
            lines.append(str(self.moe_config))

        lines.append("\n[ModelSpecificConfig]")
        if hasattr(self.model_specific_config, "to_string"):
            lines.append(self.model_specific_config.to_string())
        else:
            lines.append(str(self.model_specific_config))

        lines.append("\n[SpeculativeExecutionConfig]")
        if hasattr(self.sp_config, "to_string"):
            lines.append(self.sp_config.to_string())
        else:
            lines.append(str(self.sp_config))

        lines.append("\n[CacheStoreConfig]")
        if hasattr(self.cache_store_config, "to_string"):
            lines.append(self.cache_store_config.to_string())
        else:
            lines.append(str(self.cache_store_config))

        lines.append("\n[MiscellaneousConfig]")
        if hasattr(self.misc_config, "to_string"):
            lines.append(self.misc_config.to_string())
        else:
            lines.append(str(self.misc_config))

        lines.append("\n[ArpcConfig]")
        if hasattr(self.arpc_config, "to_string"):
            lines.append(self.arpc_config.to_string())
        else:
            lines.append(str(self.arpc_config))

        lines.append("\n[GrpcConfig]")
        if hasattr(self.grpc_config, "to_string"):
            lines.append(self.grpc_config.to_string())
        else:
            lines.append(str(self.grpc_config))

        lines.append("\n[DashScGrpcConfig]")
        if hasattr(self.dash_sc_grpc_config, "to_string"):
            lines.append(self.dash_sc_grpc_config.to_string())
        else:
            lines.append(str(self.dash_sc_grpc_config))

        lines.append("\n[GrammarConfig]")
        if hasattr(self.grammar_config, "to_string"):
            lines.append(self.grammar_config.to_string())
        else:
            lines.append(str(self.grammar_config))

        lines.append("\n[LoadConfig]")
        if hasattr(self.load_config, "to_string"):
            lines.append(self.load_config.to_string())
        else:
            lines.append(str(self.load_config))

        lines.append("\n" + "=" * 80)
        return "\n".join(lines)

    @staticmethod
    def create(
        py_env_configs: PyEnvConfigs,
        nccl_comm_config: Optional[NcclCommConfig] = None,
    ) -> "EngineConfig":
        """Create and fully initialize EngineConfig from py_env_configs.

        This method creates the EngineConfig dataclass and performs necessary
        initialization including parallelism setup, runtime config setup, and
        PD separation config setup. Ports are read from server_config and
        distribute_config (already adjusted for current rank in backend).

        Note: Worker address updates (via update_worker_addrs) should be called
        separately after this method, when world is available.

        Args:
            py_env_configs: PyEnvConfigs instance containing all configuration
            nccl_comm_config: Optional NcclCommConfig from DistributedServer.get_nccl_comm_config().
                When provided, NCCL ip/ports are taken from it.

        Returns:
            Initialized EngineConfig instance
        """
        server_config = py_env_configs.server_config
        distribute_config = py_env_configs.distribute_config

        parallelism_config = py_env_configs.parallelism_config
        runtime_config = py_env_configs.runtime_config

        # Directly use C++ binding objects from py_env_configs
        pd_sep_config = py_env_configs.pd_separation_config
        concurrency_config = py_env_configs.concurrency_config
        fmha_config = py_env_configs.fmha_config
        kv_cache_config = py_env_configs.kv_cache_config
        profiling_debug_logging_config = py_env_configs.profiling_debug_logging_config
        hw_kernel_config = py_env_configs.py_hw_kernel_config
        device_resource_config = py_env_configs.device_resource_config
        model_specific_config = py_env_configs.model_specific_config
        misc_config = py_env_configs.misc_config.misc_config
        moe_config = py_env_configs.moe_config
        sp_config = py_env_configs.sp_config
        cache_store_config = py_env_configs.cache_store_config
        arpc_config = py_env_configs.arpc_config
        grpc_config = py_env_configs.grpc_config
        dash_sc_grpc_config = py_env_configs.dash_sc_grpc_config
        grammar_config = py_env_configs.grammar_config
        load_config = py_env_configs.load_config

        derive_grammar_compile_threads(grammar_config, parallelism_config)

        # Setup pd_sep_config role_type based on vit_separation
        if (
            py_env_configs.vit_config.vit_separation
            == VitSeparation.VIT_SEPARATION_ROLE
        ):
            pd_sep_config.role_type = RoleType.VIT
        else:
            # role_config.role_type property automatically converts string to RoleType enum
            pd_sep_config.role_type = py_env_configs.role_config.role_type

        # Mirror role into parallelism_config so model construction can read it
        # via parallelism_config.role_type instead of os.environ["ROLE_TYPE"].
        # Mirrors the vit_separation override above so VIT rank also surfaces
        # as RoleType::VIT to model code.
        parallelism_config.role_type = pd_sep_config.role_type

        if nccl_comm_config is None:
            nccl_comm_config = NcclCommConfig(
                nccl_ip="",
                tp_nccl_port=0,
                dp_tp_nccl_port=0,
                ffn_tp_nccl_port=0,
            )

        # Create EngineConfig instance
        engine_config = EngineConfig(
            parallelism_config=parallelism_config,
            runtime_config=runtime_config,
            nccl_comm_config=nccl_comm_config,
            server_config=server_config,
            pd_sep_config=pd_sep_config,
            concurrency_config=concurrency_config,
            fmha_config=fmha_config,
            kv_cache_config=kv_cache_config,
            profiling_debug_logging_config=profiling_debug_logging_config,
            hw_kernel_config=hw_kernel_config,
            device_resource_config=device_resource_config,
            moe_config=moe_config,
            model_specific_config=model_specific_config,
            sp_config=sp_config,
            cache_store_config=cache_store_config,
            misc_config=misc_config,
            arpc_config=arpc_config,
            grpc_config=grpc_config,
            dash_sc_grpc_config=dash_sc_grpc_config,
            grammar_config=grammar_config,
            load_config=load_config,
        )

        runtime_config.max_generate_batch_size = concurrency_config.concurrency_limit

        # Setup PD separation config
        setup_pd_sep_config(
            engine_config.pd_sep_config,
            cache_store_config,
            server_config,
            distribute_config,
        )

        return engine_config


# ============================================================================
# EngineConfig setup and initialization functions
# ============================================================================


def update_worker_addrs(
    runtime_config: RuntimeConfig, parallelism_config: ParallelismConfig, world_info
) -> None:
    """Update worker addresses in runtime_config based on gang info."""
    if world_info is None:
        # For standalone mode, skip worker address updates
        logging.warning(
            "world_info is None, skipping worker address updates (standalone mode)"
        )
        return
    worker_addrs = []
    worker_grpc_addrs = []
    advertise_ip = cache_store_advertise_ip(world_info, parallelism_config)
    local_rank = parallelism_config.local_rank
    for member in world_info.members:
        if (
            int(
                (member.world_rank / parallelism_config.tp_size)
                % parallelism_config.dp_size
            )
            == parallelism_config.dp_rank
        ):
            worker_addrs.append(
                f"{advertise_ip or member.ip}:{member.cache_store_listen_port}:{member.cache_store_rdma_listen_port}"
            )
            worker_grpc_addrs.append(f"{member.ip}:{member.rpc_server_port}")
            logging.info(
                f"append member for pd sep "
                f"{member.ip}:{member.rpc_server_port}, {member.cache_store_listen_port}, "
                f"{member.cache_store_rdma_listen_port} to local rank {local_rank}, world rank {member.world_rank}"
            )
    runtime_config.worker_grpc_addrs = worker_grpc_addrs
    runtime_config.worker_addrs = worker_addrs


def setup_pd_sep_config(
    pd_sep_config: PDSepConfig,
    cache_store_config,
    server_config,
    distribute_config,
) -> None:
    """Setup PDSepConfig from server/distribute config and cache_store_config."""
    # Update pd_sep_config fields from config
    pd_sep_config.cache_store_listen_port = server_config.cache_store_listen_port
    pd_sep_config.cache_store_connect_port = distribute_config.cache_store_connect_port
    pd_sep_config.cache_store_rdma_listen_port = (
        server_config.cache_store_rdma_listen_port
    )
    pd_sep_config.cache_store_rdma_connect_port = (
        distribute_config.cache_store_rdma_connect_port
    )
    pd_sep_config.remote_rpc_server_port = distribute_config.remote_rpc_server_port
    pd_sep_config.worker_port_offset = WORKER_INFO_PORT_NUM

    # Override with values from other sources
    if pd_sep_config.role_type in [RoleType.PREFILL, RoleType.DECODE]:
        pd_sep_config.cache_store_rdma_mode = cache_store_config.cache_store_rdma_mode


GRAMMAR_MIN_COMPILE_THREADS = 8
GRAMMAR_MAX_COMPILE_THREADS = 32


def derive_grammar_compile_threads(
    grammar_config: Any,  # GrammarConfig
    parallelism_config: Any,  # ParallelismConfig
) -> None:
    """Resolve an auto grammar compile fanout into a concrete thread count.

    A grammar compile spends nearly all of its time in a phase that parallelises
    almost perfectly, so the fanout should absorb the CPU this rank actually owns.
    Every rank on the node runs its own compiler, so the node's CPU budget is split
    between them. Past a point extra threads stop buying latency and start losing to
    lock and memory contention, hence the upper bound, held under the cpuset so a rank
    can never fan out wider than the CPU visible to it. The lower bound deliberately
    sits above a rank's fair share on a small node: a fanout narrower than that leaves
    a compile slow enough to exhaust the caller's budget, which costs more than the
    contention of overlapping with the other ranks' compilers. A no-op unless the fanout
    was left at its auto value.
    """
    if grammar_config.num_workers > 0:
        return

    # os.cpu_count() reports the host; only the affinity mask reflects our cpuset.
    cores = len(os.sched_getaffinity(0))
    # local_world_size is resolved during parallelism setup, from the launcher or from the
    # visible device count, and can outlive a job smaller than the node it was sized for.
    ranks = max(
        1, min(parallelism_config.local_world_size, parallelism_config.world_size)
    )

    grammar_config.num_workers = min(
        max(
            GRAMMAR_MIN_COMPILE_THREADS,
            min(GRAMMAR_MAX_COMPILE_THREADS, cores // ranks),
        ),
        max(1, cores),
    )
    logging.info(
        f"grammar compile fanout derived: num_workers={grammar_config.num_workers} "
        f"(affinity_cores={cores}, ranks_on_node={ranks})"
    )


def finalize_scheduler_config(
    fifo_scheduler_config: Any,  # FIFOSchedulerConfig
    max_seq_len: int,
    role_type: RoleType,
    use_batch_decode_scheduler: bool = False,
    seq_size_per_block: int = 0,
) -> None:
    """Finalize fifo_scheduler_config with computed values.

    Args:
        fifo_scheduler_config: FIFOSchedulerConfig instance to finalize
        max_seq_len: Maximum sequence length from model config
        role_type: Engine role; chunked prefill only applies to PREFILL and PDFUSION.
        use_batch_decode_scheduler: Whether BatchDecodeScheduler is enabled, which is incompatible with chunked prefill.
        seq_size_per_block: KV block size used to align the chunk budget; 0 skips normalization.
    """

    # Set max_batch_tokens_size if not set from py_runtime_config
    if fifo_scheduler_config.max_batch_tokens_size == 0:
        fifo_scheduler_config.max_batch_tokens_size = (
            fifo_scheduler_config.max_context_batch_size * max_seq_len
        )
    logging.info(
        f"max_batch_tokens_size: {fifo_scheduler_config.max_batch_tokens_size}"
    )

    # Chunked prefill normalization + engine-level hard gates.
    chunk_size = fifo_scheduler_config.prefill_chunk_size
    if chunk_size <= 0:
        return  # chunked prefill disabled; nothing to validate.

    if role_type not in (RoleType.PREFILL, RoleType.PDFUSION):
        logging.info(
            f"prefill_chunk_size only applies to PREFILL / PDFUSION roles; "
            f"disabling for role_type={role_type}"
        )
        fifo_scheduler_config.prefill_chunk_size = 0
        return

    if use_batch_decode_scheduler:
        raise ValueError(
            "prefill_chunk_size > 0 is not supported with use_batch_decode_scheduler=True; "
            "BatchDecodeScheduler forces streams onto the decode path. Disable chunked prefill "
            "or use the normal FIFO/PDFusion scheduler."
        )

    max_stream_chunk_size = 2**31 - 1
    if chunk_size > max_stream_chunk_size:
        raise ValueError(
            f"prefill_chunk_size ({chunk_size}) must not exceed "
            f"INT_MAX ({max_stream_chunk_size})"
        )

    # MAX_BATCH_TOKENS_SIZE remains the hard execution-token limit.
    chunk_size = min(chunk_size, fifo_scheduler_config.max_batch_tokens_size)
    fifo_scheduler_config.prefill_chunk_size = chunk_size

    # Require at least one KV block, then floor-align so every chunk starts on a block boundary
    # without exceeding the activation-memory budget. Log a warning on adjust.
    if seq_size_per_block > 0:
        if chunk_size < seq_size_per_block:
            raise ValueError(
                f"prefill_chunk_size ({chunk_size}) must be at least seq_size_per_block "
                f"({seq_size_per_block})"
            )

        aligned = (chunk_size // seq_size_per_block) * seq_size_per_block
        if aligned != chunk_size:
            logging.warning(
                f"prefill_chunk_size ({chunk_size}) is not a multiple of seq_size_per_block "
                f"({seq_size_per_block}); adjusted to {aligned}"
            )
        chunk_size = aligned
        fifo_scheduler_config.prefill_chunk_size = chunk_size

    logging.info(f"chunked prefill enabled: prefill_chunk_size={chunk_size}")


def dspark_draft_rows_by_batch(engine_config: EngineConfig) -> list[int]:
    """Freeze each supported batch's exact draft count before native engine init."""
    spec = engine_config.sp_config
    budget = spec.sp_dspark_verify_budget
    if (
        spec.sp_dspark_confidence_mode != "bounded"
        or spec.sp_dspark_verify_budget_mode != "fixed"
        or not 0 < budget <= spec.gen_num_per_cycle
        or float(budget).is_integer()
    ):
        return []

    runtime = engine_config.runtime_config
    if (
        engine_config.pd_sep_config.role_type != RoleType.PREFILL
        and runtime.max_generate_batch_size < 1
    ):
        raise ValueError(
            "Fractional DSpARK decode needs capacity for at least one request"
        )
    max_batch = max(
        engine_config.concurrency_config.concurrency_limit,
        runtime.max_generate_batch_size,
    )
    numerator, denominator = Decimal(str(budget)).as_integer_ratio()
    if (
        max_batch < 0
        or max_batch * (numerator + denominator) > (2**31 - 1) * denominator
    ):
        raise ValueError("DSpARK verification query rows exceed the int32 batch range")
    return [
        (batch * numerator + denominator - 1) // denominator
        for batch in range(max_batch + 1)
    ]
