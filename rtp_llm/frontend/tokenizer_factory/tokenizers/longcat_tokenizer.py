from typing import Any, Dict

from rtp_llm.frontend.tokenizer_factory.tokenizer_factory_register import (
    register_tokenizer,
)
from rtp_llm.frontend.tokenizer_factory.tokenizers.base_tokenizer import BaseTokenizer


class LongCatTokenizer(BaseTokenizer):
    """LongCat-2.5 tokenizer preserving ``tokenizer.json`` ByteLevel post-processing.

    LongCat-2.5 checkpoints ship ``tokenizer_config.json`` with
    ``tokenizer_class: "BloomTokenizer"`` and ``add_eos_token: true`` while
    ``tokenizer.json`` uses a pure ``ByteLevel`` ``post_processor`` without EOS
    injection. Setting ``add_eos_token: False`` prevents ``BaseTokenizer``'s
    ``transformers>=5`` ``update_post_processor()`` workaround from appending
    ``</longcat_s>`` (EOS=2) at the end of generation prompts.
    """

    def _additional_kwargs(self, tokenizer_config: Dict[str, Any]) -> Dict[str, Any]:
        return {"add_eos_token": False}


register_tokenizer(["longcat_2_5", "longcat_2_5_mtp"], LongCatTokenizer)
