import gc
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Optional

from rtp_llm.access_logger.access_logger import AccessLogger
from rtp_llm.config.engine_config import EngineConfig, update_worker_addrs
from rtp_llm.config.log_config import get_log_path
from rtp_llm.config.mega_moe import is_mega_moe_strategy
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.distribute.distributed_server import DistributedServer, get_world_info
from rtp_llm.metrics import kmonitor
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models_py.distributed.collective_torch import init_distributed_environment
from rtp_llm.ops import TaskType
from rtp_llm.server.server_args.hw_kernel_group_args import (
    validate_hw_kernel_group_args,
)
from rtp_llm.utils.concurrency_controller import get_global_controller
from rtp_llm.utils.scr import network
from rtp_llm.utils.scr.lifecycle import get_template_lifecycle, template_phase_active
from rtp_llm.utils.scr.restore_context import RestoreContext

if TYPE_CHECKING:
    from rtp_llm.async_decoder_engine.base_engine import BaseEngine

USAGE_HEADER = "USAGE"

# Serve-loop full GC cadence (seconds), aligned to wall-clock multiples so EP
# ranks collect in the same window instead of skewing collective barriers.
# Constant by policy: no env vars or config knobs.
_FULL_GC_INTERVAL_S = 300.0


class BackendManager(object):
    def __init__(self, py_env_configs: PyEnvConfigs, service_draining=None):
        self.py_env_configs = py_env_configs
        self._access_logger = AccessLogger(
            get_log_path(),
            py_env_configs.profiling_debug_logging_config.log_file_backup_count,
            py_env_configs.server_config.rank_id,
            py_env_configs.server_config.frontend_server_id,
            disable_access_log=py_env_configs.misc_config.disable_access_log,
        )
        self._distributed_server = DistributedServer(py_env_configs)
        self.thread_lock_ = threading.Lock()
        self._global_controller = get_global_controller()
        # just rank 0 report metric
        if py_env_configs.parallelism_config.world_rank == 0:
            kmonitor.init()
        self.engine: Optional["BaseEngine"] = None
        self._engine_config = None
        self._world_info = None
        self._shutdown_requested = threading.Event()
        self._service_draining = service_draining
        self._metrics_state_lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._stopped = False
        self._status_watcher_stop = threading.Event()
        kmonitor.bind_service_draining(service_draining)
        if service_draining is not None:
            threading.Thread(
                target=self._watch_service_draining,
                name="backend_service_status",
                daemon=True,
            ).start()

    def start(self):
        """Initialize backend server without entering service loop"""
        self._distributed_server.start(self.py_env_configs)
        # Create EngineConfig from py_env_configs (server/distribute config already adjusted for this rank)
        engine_config = EngineConfig.create(
            self.py_env_configs,
            nccl_comm_config=self._distributed_server.get_nccl_comm_config(),
        )

        from rtp_llm.models_py.distributed import pynccl_cp

        # Each spawned worker must publish this before CP communicators are built.
        hw = self.py_env_configs.py_hw_kernel_config
        pynccl_cp.configure(
            hw.glm5_cp_opt, defer_padded_scatter=hw.glm5_cp_defer_padded_scatter
        )
        if engine_config.parallelism_config.world_size > 1:
            init_distributed_environment(
                engine_config.parallelism_config,
                nccl_comm_config=self._distributed_server.get_nccl_comm_config(),
                nccl_init_port=self._distributed_server.get_nccl_init_port(),
                backend="nccl",
                collective_config=engine_config.collective_config,
                timeout=self.py_env_configs.distribute_config.dist_comm_timeout,
            )
        world_info = get_world_info(
            self.py_env_configs.server_config,
            self.py_env_configs.distribute_config,
            self.py_env_configs.parallelism_config,
            distributed_server=self._distributed_server,
        )
        # Preparation keeps the checkpointed VIP topology. CacheStore opens no
        # transports here; restore_fixup supplies current container IPs later.
        update_worker_addrs(
            engine_config.runtime_config,
            engine_config.parallelism_config,
            world_info,
            role_type=engine_config.pd_sep_config.role_type,
        )
        self._engine_config = engine_config
        self._world_info = world_info
        # Build main model_config
        model_config = ModelFactory.create_model_config(
            model_args=self.py_env_configs.model_args,
            lora_config=self.py_env_configs.lora_config,
            kv_cache_config=engine_config.kv_cache_config,
            profiling_debug_logging_config=engine_config.profiling_debug_logging_config,
            generate_env_config=self.py_env_configs.generate_env_config,
            embedding_config=self.py_env_configs.embedding_config,
            quantization_config=self.py_env_configs.quantization_config,
            render_config=self.py_env_configs.render_config,
            eplb_config=self.py_env_configs.eplb_config,
            vit_config=self.py_env_configs.vit_config,
        )
        # Let engine_config finalize based on model_config (e.g. scheduler config)
        ModelFactory.update_engine_config_from_model_config(
            engine_config=engine_config,
            model_config=model_config,
        )
        self._distributed_server.validate_pp_partition_consistency(
            engine_config.parallelism_config
        )
        # Generation-prefill is a secondary runner owned only by the normalized
        # PDFUSION language-model process. Validate its cross-option capacity
        # after EngineConfig has applied the implicit VIT role and ModelFactory
        # has resolved explicit/checkpoint-inferred task types. Earlier parser
        # validation would reject shared configs in processes that never create
        # this runner.
        validate_hw_kernel_group_args(
            engine_config.hw_kernel_config,
            max_context_batch_size=(
                engine_config.runtime_config.fifo_scheduler_config.max_context_batch_size
            ),
            concurrency_limit=engine_config.concurrency_config.concurrency_limit,
            role_type=engine_config.parallelism_config.role_type,
            speculative_type=engine_config.sp_config.type,
            task_type=model_config.task_type,
        )

        # Embedding engines have no deferred phase; an SCR template must not
        # capture one because its listeners would already be bound.
        if (
            template_phase_active()
            and model_config.task_type != TaskType.LANGUAGE_MODEL
        ):
            raise RuntimeError(
                "SCR template startup does not support embedding engines yet; "
                "refusing to start listeners before the arrival barrier"
            )

        # Initialize DeepEP/MoriEP wrapper if MOE model and EP is enabled
        if (
            model_config.expert_num > 0
            and engine_config.parallelism_config.world_size > 1
            and not engine_config.moe_config.use_all_gather
        ):
            deepep_init_success = False
            moriep_init_success = False

            # MegaMoE runs on DeepGEMM symmetric buffers and never uses the
            # DeepEP/NVSHMEM wrapper. Initializing it anyway poisons the CUDA
            # context when unused NVSHMEM device state cannot start, so the
            # wrapper is skipped for those strategies.
            skip_deepep = is_mega_moe_strategy(engine_config.moe_config.moe_strategy)
            if skip_deepep and engine_config.moe_config.use_deepep_moe:
                logging.info(
                    "moe_strategy=%s does not use DeepEP; skipping DeepEP wrapper "
                    "initialization",
                    engine_config.moe_config.moe_strategy,
                )

            # Initialize DeepEP if enabled
            if engine_config.moe_config.use_deepep_moe and not skip_deepep:
                try:
                    from rtp_llm.models_py.distributed.deepep_wrapper import (
                        init_deepep_wrapper,
                    )

                    init_deepep_wrapper(engine_config, model_config)
                    deepep_init_success = True
                except Exception as e:
                    logging.error(f"Failed to initialize DeepEP wrapper: {e}")

            # Initialize MoriEP if enabled (can be independent of DeepEP)
            if engine_config.moe_config.use_mori_ep:
                try:
                    from rtp_llm.models_py.distributed.moriep_wrapper import (
                        init_moriep_wrapper,
                    )

                    init_moriep_wrapper(engine_config, model_config)
                    moriep_init_success = True
                    logging.info("MoriEP wrapper initialized successfully")
                except Exception as e:
                    logging.error(f"Failed to initialize MoriEP wrapper: {e}")

            # Raise if a requested EP backend failed to initialize
            if (
                engine_config.moe_config.use_deepep_moe
                and not skip_deepep
                and not deepep_init_success
            ):
                raise RuntimeError("DeepEP was requested but failed to initialize")
            if engine_config.moe_config.use_mori_ep and not moriep_init_success:
                raise RuntimeError(
                    "use_mori_ep is set but MoriEP wrapper failed to initialize"
                )

        # Optional propose model config
        propose_model_config = ModelFactory.create_propose_model_config(
            engine_config=engine_config,
            model_config=model_config,
            model_args=self.py_env_configs.model_args,
        )

        # Finally create engine using the new API
        self.engine = ModelFactory.from_model_configs(
            model_config=model_config,
            engine_config=engine_config,
            world_info=world_info,
            vit_config=self.py_env_configs.vit_config,
            merge_lora=self.py_env_configs.lora_config.merge_lora,
            propose_model_config=propose_model_config,
        )
        logging.info(
            "engine created successfully: self.engine.task_type=%s",
            self.engine.task_type,
        )
        get_template_lifecycle().register_fixup("backend-endpoints", self)

    def restore_fixup(self, context: RestoreContext) -> None:
        if self._engine_config is None or self._world_info is None:
            raise RuntimeError("backend endpoint fixup requested before start")
        current = get_world_info(
            self.py_env_configs.server_config,
            self.py_env_configs.distribute_config,
            self.py_env_configs.parallelism_config,
            distributed_server=self._distributed_server,
        )
        world_info = network.resolve_world_info(
            current,
            self.py_env_configs.parallelism_config,
            self._distributed_server.gang_info,
        )
        self.py_env_configs.server_config.ip = context.pod_ip
        # The platform projection is live data, unlike the checkpointed world.
        # Use node ranks directly; RPC/control endpoints remain on their VIPs.
        update_worker_addrs(
            self._engine_config.runtime_config,
            self._engine_config.parallelism_config,
            world_info,
            (
                self._distributed_server.gang_info.read()
                if network.enabled(self.py_env_configs.parallelism_config)
                else None
            ),
            role_type=self._engine_config.pd_sep_config.role_type,
        )
        self._world_info = world_info
        if self.engine is None:
            raise RuntimeError("engine does not support template endpoint fixup")
        self.engine.update_runtime_endpoints(
            self._engine_config.runtime_config, world_info
        )

    def start_service(self) -> None:
        """Bind listeners deferred behind the startup barrier."""
        if self.engine is not None:
            self.engine.start_service()
        self._mark_serving_when_ready()

    def _watch_service_draining(self):
        # This only updates tags; the process manager retains responsibility for
        # draining frontend RPCs before stopping the backend engine.
        while not self._status_watcher_stop.is_set():
            if self._service_draining.wait(0.1):
                self._mark_not_serving()
                return

    def _mark_not_serving(self):
        with self._metrics_state_lock:
            kmonitor.set_serving(False)
            if self.engine is not None:
                try:
                    self.engine.set_serving(False)
                except Exception:
                    # A status update must never prevent the shutdown cleanup.
                    logging.exception("failed to update backend serving metrics")

    def _mark_serving_when_ready(self):
        with self._metrics_state_lock:
            if self._shutdown_requested.is_set() or (
                self._service_draining is not None and self._service_draining.is_set()
            ):
                kmonitor.set_serving(False)
                self.engine.set_serving(False)
            else:
                self.engine.set_serving(True)
                kmonitor.start_serving_when_ready()

    def serve_forever(self):
        """Enter service loop to keep the process alive until shutdown is requested"""
        # GC hardening, motivated by decode rank skew: freeze startup/warmup
        # heap objects into the permanent generation, then disable automatic
        # cyclic GC (which otherwise freezes individual ranks on the GIL and
        # skews EP NVLink collectives). Run full collections on a coarse
        # wall-clock boundary (_FULL_GC_INTERVAL_S) instead of unaligned ticks.
        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.freeze()
        gc.disable()
        logging.info(
            "gc hardening active: automatic cyclic gc disabled after freeze; "
            "wall-clock-aligned full gc every %.0fs in the serve loop",
            _FULL_GC_INTERVAL_S,
        )
        logging.info("BackendManager entering serve_forever loop")
        now = time.time()
        next_gc_wall_s = (
            math.floor(now / _FULL_GC_INTERVAL_S) + 1.0
        ) * _FULL_GC_INTERVAL_S
        try:
            while not self._shutdown_requested.is_set():
                sleep_s = min(0.1, max(0.0, next_gc_wall_s - now))
                if self._shutdown_requested.wait(timeout=sleep_s):
                    break
                now = time.time()
                if now >= next_gc_wall_s:
                    gc.collect()
                    next_gc_wall_s = (
                        math.floor(now / _FULL_GC_INTERVAL_S) + 1.0
                    ) * _FULL_GC_INTERVAL_S
                    logging.debug("full gc collection completed in the serve loop")
                elif now < next_gc_wall_s - _FULL_GC_INTERVAL_S:
                    # Wall clock jumped backward (e.g. NTP step); realign to the next
                    # boundary so periodic full GC is not delayed indefinitely.
                    next_gc_wall_s = (
                        math.floor(now / _FULL_GC_INTERVAL_S) + 1.0
                    ) * _FULL_GC_INTERVAL_S
        finally:
            if gc_was_enabled:
                gc.enable()
        logging.info("Shutdown requested, stopping BackendManager...")
        self.stop()
        logging.info("BackendManager stopped successfully")

    def request_shutdown(self):
        """Request graceful shutdown of the backend manager"""
        logging.info("BackendManager shutdown requested")
        self._shutdown_requested.set()
        self._mark_not_serving()

    def stop(self) -> None:
        """Stop the backend manager and cleanup resources"""
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        self._shutdown_requested.set()
        self._status_watcher_stop.set()
        self._mark_not_serving()
        if self.engine is not None:
            from rtp_llm.utils.fuser import _nfs_manager

            engine_stop_error = None
            try:
                self.engine.stop()
            except Exception as e:
                engine_stop_error = e
                logging.exception("engine stop failed during backend shutdown")
            finally:
                try:
                    _nfs_manager.unmount_all()
                    logging.info("all nfs paths unmounted")
                except Exception:
                    logging.exception("nfs unmount failed during backend shutdown")
                    if engine_stop_error is None:
                        raise
            if engine_stop_error is not None:
                raise engine_stop_error

    def ready(self):
        if self.engine is not None:
            return self.engine.ready()
        return True

    @property
    def role_type(self) -> str:
        return self.engine.role_type if self.engine else "unknown"
