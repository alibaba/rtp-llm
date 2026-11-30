# Preload torchvision.io before any mixin imports decord: decord bundles an
# older libz.so.1.2.3 that breaks libpng16 in torchvision.io.decode_png if
# loaded into global symbol scope first.
try:
    from torchvision.io import ImageReadMode as _TVImageReadMode  # noqa: F401
    from torchvision.io import decode_png as _tv_decode_png  # noqa: F401
except Exception:
    pass

from rtp_llm.utils.import_util import has_internal_source

from .base_multimodal_mixin import (
    BaseMultiModalDeployWeightInfo,
    BaseMultiModalMixin,
    BaseVitWeights,
)
from .chatglm4v.chatglm4v_mixin import ChatGlmV4VisionMixin
from .deepseek_v41.deepseek_v41_mixin import DeepSeekV41Mixin
from .deepseek_vl2.deepseek_vl2_mixin import DeepSeekVLV2Mixin
from .kimi_k25.kimi_k25_mixin import KimiK25Mixin
from .llava.llava_mixin import LlavaMixin
from .qwen2_5_vl.qwen2_5_vl_mixin import Qwen2_5_VLMixin
from .qwen2_audio.qwen2_audio_mixin import Qwen2_AudioMixin
from .qwen2_vl.qwen2_vl_mixin import Qwen2_VLMixin
from .qwen3_5_moe.qwen3_5_moe_mixin import Qwen3_5MoeMixin
from .qwen3_vl_mixin import Qwen3_VLMixin
from .qwen4_exp_mixin import Qwen4ExpMixin
from .qwen_vl.qwen_vl_mixin import QwenVLMixin

if has_internal_source():
    import internal_source.rtp_llm.multimodal_mixins.internal_init
