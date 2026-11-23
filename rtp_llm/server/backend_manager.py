import gc
import logging
import threading
import time
from typing import TYPE_CHECKING, Optional

from rtp_llm.access_logger.access_logger import AccessLogger
from rtp_llm.config.engine_config import EngineConfig, update_worker_addrs
from rtp_llm.config.log_config import get_log_path
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.sleep_mode_compatibility import (
    Level2SleepCompatibility,
    SleepQuiesceCompatibility,
    reject_embedding_sleep,
    validate_level2_sleep_compatibility,
    validate_sleep_quiesce_compatibility,
)
from rtp_llm.distribute.distributed_server import DistributedServer, get_world_info
from rtp_llm.metrics import kmonitor
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_loader.weight_memory_saver import (
    enable_runtime_expandable,
    release_init_segment_splitting,
)
from rtp_llm.models_py.distributed.collective_torch import init_distributed_environment
from rtp_llm.ops import RoleType, TaskType, VitSeparation
from rtp_llm.utils.concurrency_controller import get_global_controller
from rtp_llm.utils.gpu_mem_probe import log_gpu_mem
from rtp_llm.utils.scr import network
from rtp_llm.utils.scr.lifecycle import get_template_lifecycle, template_phase_active
from rtp_llm.utils.scr.restore_context import RestoreContext

if TYPE_CHECKING:
    from rtp_llm.async_decoder_engine.base_engine import BaseEngine

USAGE_HEADER = "USAGE"


class BackendManager(object):
    def __init__(self, py_env_configs: PyEnvConfigs):
        self.py_env_configs = py_env_configs
        self._access_logger = AccessLogger(
            get_log_path(),
            py_env_configs.profiling_debug_logging_config.log_file_backup_count,
            py_env_configs.server_config.rank_id,
            py_env_configs.server_config.frontend_server_id,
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

    def start(self):
        """Initialize backend server without entering service loop"""
        # [InitMem] baseline: CUDA context + torch runtime only, before NCCL /
        # symm / weights. Anchors the sleep-residual decomposition.
        log_gpu_mem("start/baseline")
        self._distributed_server.start(self.py_env_configs)
        # Create EngineConfig from py_env_configs (server/distribute config already adjusted for this rank)
        engine_config = EngineConfig.create(
            self.py_env_configs,
            nccl_comm_config=self._distributed_server.get_nccl_comm_config(),
        )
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
        )
        validate_level2_sleep_compatibility(
            enable_sleep_mode=engine_config.runtime_config.enable_sleep_mode,
            sleep_mode_level=engine_config.runtime_config.sleep_mode_level,
            compatibility=Level2SleepCompatibility(
                lora_adapter_count=len(model_config.lora_infos),
                merge_lora=self.py_env_configs.lora_config.merge_lora,
                local_multimodal_vit=(
                    model_config.mm_model_config.is_multimodal
                    and self.py_env_configs.vit_config.vit_separation
                    == VitSeparation.VIT_SEPARATION_LOCAL
                ),
                checkpoint_backed_propose_model=bool(
                    engine_config.sp_config.checkpoint_path
                ),
                eplb_enabled=self.py_env_configs.eplb_config.enable_eplb(),
                redundant_expert=self.py_env_configs.eplb_config.redundant_expert,
            ),
        )
        reject_embedding_sleep(
            enable_sleep_mode=engine_config.runtime_config.enable_sleep_mode,
            is_embedding=model_config.task_type != TaskType.LANGUAGE_MODEL,
        )
        if (
            template_phase_active()
            and model_config.task_type != TaskType.LANGUAGE_MODEL
        ):
            raise RuntimeError(
                "SCR template startup does not support embedding engines yet; "
                "refusing to start listeners before the arrival barrier"
            )

        if engine_config.runtime_config.enable_sleep_mode:
            # Keep sleep-disabled initialization unchanged. These prerequisites
            # apply equally to levels 1 and 2 and must be checked before NCCL or
            # model construction can enter rank-dependent execution paths.
            parallelism = engine_config.parallelism_config
            validate_sleep_quiesce_compatibility(
                enable_sleep_mode=True,
                compatibility=SleepQuiesceCompatibility(
                    world_size=parallelism.world_size,
                    tp_size=parallelism.tp_size,
                    dp_size=parallelism.dp_size,
                    ep_size=parallelism.ep_size,
                    num_layers=model_config.num_layers,
                    expert_num=model_config.expert_num,
                    moe_style=model_config.moe_style,
                    moe_layer_index=tuple(model_config.moe_layer_index),
                    has_system_prompt=bool(
                        engine_config.kv_cache_config.multi_task_prompt_tokens
                        or engine_config.kv_cache_config.multi_task_prompt
                        or engine_config.kv_cache_config.multi_task_prompt_str
                    ),
                    ffn_disaggregate=parallelism.ffn_disaggregate_config.enable_ffn_disaggregate,
                ),
            )

        if engine_config.parallelism_config.world_size > 1:
            log_gpu_mem("before_nccl_init")
            init_distributed_environment(
                engine_config.parallelism_config,
                nccl_comm_config=self._distributed_server.get_nccl_comm_config(),
                nccl_init_port=self._distributed_server.get_nccl_init_port(),
                backend="nccl",
                timeout=self.py_env_configs.distribute_config.dist_comm_timeout,
            )
            # delta vs before = NCCL comm buffers (non-torch cudaMalloc)
            log_gpu_mem("after_nccl_init")
        world_info = get_world_info(
            self.py_env_configs.server_config,
            self.py_env_configs.distribute_config,
            self.py_env_configs.parallelism_config,
            distributed_server=self._distributed_server,
        )
        update_worker_addrs(
            engine_config.runtime_config,
            engine_config.parallelism_config,
            world_info,
        )
        self._engine_config = engine_config
        self._world_info = world_info
        # Let engine_config finalize based on model_config (e.g. scheduler config)
        ModelFactory.update_engine_config_from_model_config(
            engine_config=engine_config,
            model_config=model_config,
        )

        # Initialize DeepEP wrapper if MOE model and DeepEP is enabled
        if (
            engine_config.moe_config.use_deepep_moe
            and model_config.expert_num > 0
            and engine_config.parallelism_config.world_size > 1
            and not engine_config.moe_config.use_all_gather
        ):
            from rtp_llm.models_py.distributed.deepep_wrapper import init_deepep_wrapper

            logging.info("initialize deepep wrapper")
            init_deepep_wrapper(engine_config, model_config)

        # Optional propose model config
        propose_model_config = ModelFactory.create_propose_model_config(
            engine_config=engine_config,
            model_config=model_config,
            model_args=self.py_env_configs.model_args,
        )

        # delta vs after_nccl = symm buffer + weights (torch) + KV (torch) +
        # JIT cubins + plugin/cuBLAS workspaces bound during warmup.
        log_gpu_mem("before_engine_create")
        # Finally create engine using the new API
        self.engine = ModelFactory.from_model_configs(
            model_config=model_config,
            engine_config=engine_config,
            world_info=world_info,
            vit_config=self.py_env_configs.vit_config,
            merge_lora=self.py_env_configs.lora_config.merge_lora,
            propose_model_config=propose_model_config,
        )
        # Full steady-state footprint (context + NCCL + symm + weights + KV +
        # JIT + workspaces). Compare against [SleepMem][sleep/SLEEPING] to see
        # exactly which buckets the VMM pause did and did not reclaim.
        log_gpu_mem("after_engine_create")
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
            role_type=getattr(
                getattr(self._engine_config, "pd_sep_config", None),
                "role_type",
                RoleType.PDFUSION,
            ),
        )
        self._world_info = world_info
        refresh = getattr(self.engine, "update_runtime_endpoints", None)
        if refresh is None:
            raise RuntimeError("engine does not support template endpoint fixup")
        refresh(self._engine_config.runtime_config, world_info)

    def start_service(self):
        """Phase two runs only after the startup barrier has released."""
        start_service = getattr(self.engine, "start_service", None)
        if start_service is not None:
            start_service()
        enable_runtime_expandable()
        release_init_segment_splitting()

    def serve_forever(self, service_draining=None):
        """Enter service loop to keep the process alive until shutdown is requested"""
        # freeze all current tracked objects to reduce gc cost
        gc.collect()
        gc.freeze()
        logging.info("BackendManager entering serve_forever loop")
        while not self._shutdown_requested.is_set():
            if service_draining is not None and service_draining.value:
                from rtp_llm.ops import RtpLLMOp

                RtpLLMOp.mark_metrics_draining()
                service_draining = None  # The notification is terminal for this rank.
            time.sleep(0.1)  # Check shutdown flag more frequently
        logging.info("Shutdown requested, stopping BackendManager...")
        self.stop()
        logging.info("BackendManager stopped successfully")

    def request_shutdown(self):
        """Request graceful shutdown of the backend manager"""
        logging.info("BackendManager shutdown requested")
        self._shutdown_requested.set()

    def stop(self) -> None:
        """Stop the backend manager and cleanup resources"""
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
