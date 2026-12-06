from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.multimodal.multimodal_mixin_register import (
    _multimodal_mixin_factory,
    get_multimodal_mixin_cls,
)
from rtp_llm.multimodal.multimodal_mixins import BaseMultiModalMixin
from rtp_llm.ops import TaskType


if TYPE_CHECKING:
    from rtp_llm.multimodal.mm_process_engine import MMProcessEngine


@runtime_checkable
class _NewLoaderMultimodalMixin(Protocol):
    def from_new_loader(self, *args: Any, **kwargs: Any) -> BaseMultiModalMixin: ...


class MultimodalMixinFactory:
    @staticmethod
    def _create_multimodal_mixin(
        model_config: ModelConfig,
        engine_config: EngineConfig,
        vit_config: VitConfig,
        device: str = "cuda:0",
    ) -> BaseMultiModalMixin:
        if not model_config.mm_model_config.is_multimodal:
            logging.info("No multimodal model, skip create multimodal mixin")
            return None
        multimodal_mixin_cls = get_multimodal_mixin_cls(model_config.model_type)
        try:
            from_new_loader = multimodal_mixin_cls.from_new_loader
        except AttributeError:
            from_new_loader = None
        if not callable(from_new_loader):
            raise ValueError(
                f"{model_config.model_type}: missing direct multimodal checkpoint owner"
            )
        return from_new_loader(
            model_config.compute_dtype,
            device,
            model_config.mm_related_params,
            engine_config.load_config.load_method,
            vit_config,
            model_config.ckpt_path,
        )

    @staticmethod
    def create_multimodal_process_engine(
        model_config: ModelConfig,
        engine_config: EngineConfig,
        vit_config: VitConfig,
        device: str = "cuda:0",
        server_id: int = 0,
        is_proxy_mode: bool = False,
    ) -> MMProcessEngine:
        from rtp_llm.multimodal.mm_process_engine import MMProcessEngine

        mm_mixin = MultimodalMixinFactory._create_multimodal_mixin(
            model_config=model_config,
            engine_config=engine_config,
            vit_config=vit_config,
            device=device,
        )
        return MMProcessEngine(
            mm_mixin.mm_part,
            model_config,
            vit_config,
            engine_config.profiling_debug_logging_config,
            server_id,
            is_proxy_mode,
            device=device,
            kv_cache_config=engine_config.kv_cache_config,
        )
