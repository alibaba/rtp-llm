import importlib
from typing import Any, Dict

from rtp_llm.model_factory_register import ensure_all_models_registered

_CLASS_TO_MODULE: Dict[str, str] = {
    "BaseModel": "rtp_llm.models.base_model",
    "Bert": "rtp_llm.models.bert",
    "CosyVoiceQwen": "rtp_llm.models.cosyvoice_qwen",
    "DeepSeekV2": "rtp_llm.models.deepseek_v2",
    "DeepSeekV3Mtp": "rtp_llm.models.deepseek_v2",
    "DeepSeekV41": "rtp_llm.models.deepseek_v41",
    "DeepSeekV41DSpark": "rtp_llm.models.deepseek_v41",
    "DeepSeekV4": "rtp_llm.models.deepseek_v4",
    "DeepSeekV4Mtp": "rtp_llm.models.deepseek_v4",
    "DeepSeekVLV2": "rtp_llm.models.deepseek_vl2.deepseek_vl2",
    "Glm4Moe": "rtp_llm.models.glm4_moe",
    "Glm4MoeLite": "rtp_llm.models.glm4_moe_lite",
    "JinaBert": "rtp_llm.models.jina_bert.jina_bert",
    "KimiK25": "rtp_llm.models.kimi_k25.kimi_k25",
    "KimiLinear": "rtp_llm.models.kimi_linear.kimi_linear",
    "Llama": "rtp_llm.models.llama",
    "MegatronBert": "rtp_llm.models.megatron_bert",
    "QWen_1B8": "rtp_llm.models.qwen",
    "QWen_7B": "rtp_llm.models.qwen",
    "QWen_13B": "rtp_llm.models.qwen",
    "QWen2_VL": "rtp_llm.models.qwen2_vl",
    "QWenV2": "rtp_llm.models.qwen_v2",
    "Qwen3Moe": "rtp_llm.models.qwen_v3_moe",
    "Qwen3Next": "rtp_llm.models.qwen3_next.qwen3_next",
    "Qwen3NextMTP": "rtp_llm.models.qwen3_next.qwen3_next_mtp",
    "Qwen4Exp": "rtp_llm.models.qwen4_exp.qwen4_exp",
    "Qwen4ExpMTP": "rtp_llm.models.qwen4_exp.qwen4_exp_mtp",
    "QWen3_VL": "rtp_llm.models.qwen3_vl",
    "QWen3_VL_MOE": "rtp_llm.models.qwen3_vl_moe",
    "QwenV3": "rtp_llm.models.qwen_v3",
    "Qwen3DSpark": "rtp_llm.models.qwen_3_dspark",
    "Qwen3DFlash": "rtp_llm.models.qwen_3_dflash",
    "VisionBert": "rtp_llm.models.vision_bert.vision_bert",
}

__all__ = sorted(_CLASS_TO_MODULE) + ["load_all_models"]


def load_all_models() -> None:
    ensure_all_models_registered()


def __getattr__(name: str) -> Any:
    module_path = _CLASS_TO_MODULE.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value
