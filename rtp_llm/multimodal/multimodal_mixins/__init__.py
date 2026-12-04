from rtp_llm.utils.import_util import has_internal_source

from .base_multimodal_mixin import (
    BaseMultiModalDeployWeightInfo,
    BaseMultiModalMixin,
    BaseVitWeights,
)
from .chatglm4v.chatglm4v_mixin import ChatGlmV4VisionMixin
from .deepseek_v41.deepseek_v41_mixin import DeepSeekV41Mixin
from .deepseek_vl2.deepseek_vl2_mixin import DeepSeekVLV2Mixin
from .hy4flash.hy4flash_mixin import Hy4FlashMixin
from .inkling2.mixin import Inkling2MultimodalMixin
from .kimi_k25.kimi_k25_mixin import KimiK25Mixin
from .llava.llava_mixin import LlavaMixin
from .longcat_vl.longcat_vl_mixin import LongCatVLMixin
from .qwen2_5_vl.qwen2_5_vl_mixin import Qwen2_5_VLMixin
from .qwen2_audio.qwen2_audio_mixin import Qwen2_AudioMixin
from .qwen2_vl.qwen2_vl_mixin import Qwen2_VLMixin
from .qwen3_5_moe.qwen3_5_moe_mixin import Qwen3_5MoeMixin
from .qwen3_vl_mixin import Qwen3_VLMixin
from .qwen4_exp_mixin import Qwen4ExpMixin
from .qwen_vl.qwen_vl_mixin import QwenVLMixin
from .vision_bert_mixin import VisionBertMixin

if has_internal_source():
    import internal_source.rtp_llm.multimodal_mixins.internal_init
