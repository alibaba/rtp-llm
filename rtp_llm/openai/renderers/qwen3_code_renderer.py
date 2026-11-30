import json
import logging
import threading
import weakref
from typing import Optional

from jinja2 import Environment
from typing_extensions import override

from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.custom_renderer import RenderedInputs
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolBaseRenderer,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.qwen3_coder_detector import (
    Qwen3CoderDetector,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import ReasoningParser


class Qwen3CoderRenderer(ReasoningToolBaseRenderer):
    """Qwen3CoderRenderer 使用 Qwen3CoderDetector 进行工具调用解析"""

    @override
    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        """创建Qwen3Coder检测器"""
        if request.tools:
            return Qwen3CoderDetector()
        else:
            return None

    def _customize_jinja_env(self, env: Environment) -> None:
        """自定义Jinja2环境，添加smart items过滤器"""
        # 先调用父类方法设置默认的tojson过滤器
        super()._customize_jinja_env(env)

        # 自定义 items 过滤器，智能处理字符串和字典
        def smart_items(value):
            """
            智能 items 过滤器：
            - 如果是字符串，尝试解析为 JSON 后返回 items
            - 如果是字典，直接返回 items
            - 其他情况返回空迭代器
            """
            if isinstance(value, str):
                try:
                    parsed_value = json.loads(value)
                    if isinstance(parsed_value, dict):
                        return parsed_value.items()
                    else:
                        return []
                except json.JSONDecodeError:
                    return []
            elif isinstance(value, dict):
                return value.items()
            else:
                return []

        env.filters["items"] = smart_items

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rendered_think_lock = threading.Lock()
        self._rendered_think_cache: dict = {}

    def _ensure_rendered_think_cache(
        self,
    ) -> tuple[threading.Lock, dict]:
        lock = self.__dict__.get("_rendered_think_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_rendered_think_lock", threading.Lock())
        cache = self.__dict__.get("_rendered_think_cache")
        if cache is None:
            with lock:
                cache = self.__dict__.get("_rendered_think_cache")
                if cache is None:
                    cache = {}
                    self.__dict__["_rendered_think_cache"] = cache
        return lock, cache

    def _record_rendered_prompt_thinking(
        self, request: ChatCompletionRequest, rendered_prompt: str
    ) -> bool:
        starts_in_think = rendered_prompt.endswith(self.think_start_tag)
        lock, cache = self._ensure_rendered_think_cache()
        req_id = id(request)
        try:

            def _cleanup(_ref, key=req_id, cache_ref=cache, lock_ref=lock):
                with lock_ref:
                    entry = cache_ref.get(key)
                    if entry is not None and entry[0] is _ref:
                        cache_ref.pop(key, None)

            req_ref = weakref.ref(request, _cleanup)
        except TypeError:
            return starts_in_think
        with lock:
            cache[req_id] = (req_ref, starts_in_think)
        return starts_in_think

    def _lookup_rendered_prompt_thinking(
        self, request: ChatCompletionRequest
    ) -> Optional[bool]:
        lock, cache = self._ensure_rendered_think_cache()
        req_id = id(request)
        with lock:
            entry = cache.get(req_id)
            if entry is None:
                return None
            req_ref, starts_in_think = entry
            if req_ref() is not request:
                return None
            return starts_in_think

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        rendered = super().render_chat(request)
        self._record_rendered_prompt_thinking(request, rendered.rendered_prompt)
        return rendered

    @override
    def _create_reasoning_parser(
        self, request: ChatCompletionRequest
    ) -> Optional[ReasoningParser]:
        if not self.in_think_mode(request):
            return None

        try:
            ends_with_think = self._lookup_rendered_prompt_thinking(request)
            if ends_with_think is None:
                rendered_result = self.render_chat(request)
                ends_with_think = rendered_result.rendered_prompt.endswith(
                    self.think_start_tag
                )
            if ends_with_think:
                return ReasoningParser(model_type="qwen3-thinking")
        except Exception as e:
            logging.error(f"Failed to render chat in _create_reasoning_parser: {e}")
        return ReasoningParser(model_type="qwen3")


register_renderer("qwen3_coder_moe", Qwen3CoderRenderer)
