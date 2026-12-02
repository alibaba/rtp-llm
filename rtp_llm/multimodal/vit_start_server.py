import logging

from setproctitle import setproctitle

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.log_config import setup_logging
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.server_config_setup import setup_cuda_device_and_accl_env
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import get_model_startup_policy
from rtp_llm.multimodal.mm_process_engine import MMProcessEngine
from rtp_llm.multimodal.multimodal_mixin_factory import MultimodalMixinFactory
from rtp_llm.ops import TaskType
from rtp_llm.server.vit_app import VitEndpointApp

setup_logging()

from typing import Optional


def vit_start_server(
    server_id: int,
    py_env_configs: PyEnvConfigs,
    grpc_port: int,
    http_port: Optional[int] = None,
    is_proxy_mode: bool = False,
    rdma_port: Optional[int] = None,
    service_draining=None,
):
    from rtp_llm.metrics import kmonitor

    kmonitor.bind_service_draining(service_draining)
    # Set server_id on the passed config
    py_env_configs.server_config.vit_server_id = server_id
    if rdma_port is not None:
        py_env_configs.vit_config.output_transport.rdma.port = rdma_port
    setproctitle(f"rtp_llm_vit_server_{server_id}")

    logging.info(
        f"[VIT_SERVER_{server_id}] Creating vit_process_engine... "
        f"(grpc_port={grpc_port}, http_port={http_port}, is_proxy_mode={is_proxy_mode})"
    )

    engine_config = EngineConfig.create(py_env_configs)
    local_rank = engine_config.parallelism_config.local_rank
    setup_cuda_device_and_accl_env(local_rank)

    manager = None
    try:
        startup_policy = get_model_startup_policy(py_env_configs.model_args.model_type)
        if startup_policy.manage_vit_jit_cache:
            try:
                from rtp_llm.utils.jit_cache_manager import start_from_config

                manager = start_from_config(py_env_configs.jit_config)
            except Exception:
                logging.exception(
                    "JIT_CACHE_FAIL_OPEN: ViT cache setup failed; cold start"
                )
        _serve_vit_model(
            server_id, py_env_configs, engine_config, local_rank,
            grpc_port, http_port, is_proxy_mode,
        )
    finally:
        if manager:
            manager.stop()


def _serve_vit_model(
    server_id, py_env_configs, engine_config, local_rank,
    grpc_port, http_port, is_proxy_mode,
):

    model_config = ModelFactory.create_model_config(
        model_args=py_env_configs.model_args,
        lora_config=py_env_configs.lora_config,
        kv_cache_config=engine_config.kv_cache_config,
        profiling_debug_logging_config=engine_config.profiling_debug_logging_config,
        generate_env_config=py_env_configs.generate_env_config,
        embedding_config=py_env_configs.embedding_config,
        quantization_config=py_env_configs.quantization_config,
        render_config=py_env_configs.render_config,
        eplb_config=py_env_configs.eplb_config,
        vit_config=py_env_configs.vit_config,
    )

    if not model_config.mm_model_config.is_multimodal:
        logging.info(
            f"[VIT_SERVER_{server_id}] No multimodal model, skip start vit server"
        )
        app = VitEndpointApp(py_env_configs, None, local_rank)
        app.start(grpc_port, http_port)
        return

    vit_process_engine = MultimodalMixinFactory.create_multimodal_process_engine(
        model_config=model_config,
        engine_config=engine_config,
        vit_config=py_env_configs.vit_config,
        device=f"cuda:{local_rank}",
        server_id=server_id,
        is_proxy_mode=is_proxy_mode,
    )

    logging.info(
        f"[VIT_SERVER_{server_id}] Creating multimodal process engine finished"
    )

    app = VitEndpointApp(py_env_configs, vit_process_engine, local_rank)
    app.start(
        grpc_port=grpc_port,
        http_port=http_port,
    )
