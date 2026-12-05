"""Topology admission for Qwen4 NVFP4 tensor parallelism."""

from rtp_llm.config.quant_config import QWEN4_NVFP4_RECIPE


def use_nvfp4_tensor_parallel(config) -> bool:
    pc = config.parallelism_config
    quant = getattr(config.model_config, "quant_config", None)
    online = (
        quant is not None
        and quant.get_method() == "modelopt_fp4"
        and not quant.is_quanted()
        and quant.bits == 4
        and quant.group_size() == 16
        and quant.source_fp8_block_size == 128
        and quant.require_contiguous_experts
        and quant.activation_amax == 32.0
        and not quant.mixed_attention
    )
    try:
        mixed_nvfp4_source = config.model_config._qwen4_nvfp4_mixed_source
    except AttributeError:
        mixed_nvfp4_source = False
    try:
        model_recipe = quant.model_recipe
    except AttributeError:
        model_recipe = None
    mixed_nvfp4 = bool(mixed_nvfp4_source) and model_recipe == QWEN4_NVFP4_RECIPE
    return (
        (online or mixed_nvfp4)
        and config.tp_size == 2
        and config.ep_size == 1
        and pc.world_size == pc.pp_size * config.tp_size
        and pc.dp_size == 1
        and not pc.prefill_cp_config.is_enabled()
        and not pc.prefill_cp_config.is_prefill_enabled()
        and pc.get_ffn_tp_size() == 2
    )
