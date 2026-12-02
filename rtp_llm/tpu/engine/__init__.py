"""RTP-LLM TPU engine-side plugin entrypoint (L2 plane)."""

from typing import Tuple

from rtp_llm.utils.backend_registry import register_backend_hook

from .config.tpu_config import TPUConfig, apply_qwen35_mixed_scheduler_default, init_tpu_group_args, set_active_tpu_config

_TPU_MODEL_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("qwen_3_tpu", "rtp_llm.tpu.engine.models.registry", "qwen_3"),
    ("qwen_3_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "qwen_3"),
    ("qwen_3_tpu_dspark", "rtp_llm.tpu.engine.models.registry", "qwen_3"),
    ("glm_5_tpu", "rtp_llm.tpu.engine.models.registry", "glm_5"),
    ("glm_5_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "glm_5"),
    ("glm_53_tpu", "rtp_llm.tpu.engine.models.registry", "glm_5"),
    ("glm_53_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "glm_5"),
    ("dsv_32_tpu", "rtp_llm.tpu.engine.models.registry", "deepseek_v32"),
    ("dsv_32_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "deepseek_v32"),
    ("qwen_4_exp_tpu", "rtp_llm.tpu.engine.models.registry", "qwen4_exp"),
    ("qwen_4_exp_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "qwen4_exp_mtp"),
    ("kimi_linear_tpu", "rtp_llm.tpu.engine.models.registry", "kimi_linear"),
    ("kimi_linear_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "kimi_linear"),
    ("dsv_41_tpu", "rtp_llm.tpu.engine.models.registry", "deepseek_v41"),
    ("dsv_41_tpu_dspark", "rtp_llm.tpu.engine.models.registry", "deepseek_v41_dspark"),
    ("qwen_3_5_tpu", "rtp_llm.tpu.engine.models.registry", "qwen35_moe"),
    ("qwen_3_5_dense_tpu", "rtp_llm.tpu.engine.models.registry", "qwen35_dense"),
    ("qwen_3_5_tpu_mtp", "rtp_llm.tpu.engine.models.registry", "qwen35_moe_mtp"),
)


def _ensure_tpu_config(py_env_configs) -> TPUConfig:
    if (cfg := py_env_configs.backend_configs.get("tpu")) is None:
        cfg = py_env_configs.backend_configs["tpu"] = TPUConfig()
    return cfg


def _register_server_args(*, parser, py_env_configs) -> None:
    init_tpu_group_args(parser, _ensure_tpu_config(py_env_configs))


def _on_post_setup_args(*, py_env_configs) -> None:
    cfg = _ensure_tpu_config(py_env_configs)
    apply_qwen35_mixed_scheduler_default(
        model_type=py_env_configs.model_args.model_type, role_type=py_env_configs.role_config.role_type,
        parallelism_config=py_env_configs.parallelism_config, sp_config=py_env_configs.sp_config, runtime_config=py_env_configs.runtime_config,
    )
    set_active_tpu_config(cfg)


def _register_lazy_models() -> None:
    from rtp_llm.model_factory_register import register_host_multi_rank_model, register_lazy_model, register_model_family_alias

    for model_type, module_path, canonical_family in _TPU_MODEL_SPECS:
        register_lazy_model(model_type, module_path)
        register_model_family_alias(model_type, canonical_family)
        register_host_multi_rank_model(model_type)


register_backend_hook("server_args", _register_server_args)
register_backend_hook("post_setup_args", _on_post_setup_args)
register_backend_hook("lazy_models", _register_lazy_models)
