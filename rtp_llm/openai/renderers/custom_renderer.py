import copy
import functools
import json
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple, Union

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import (
    GenerateConfig,
    ThinkingMode,
    thinking_mode_from_value,
)
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.config.response_format import normalize_think_tag
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (
    ChatCompletionExtraOutputs,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatCompletionTokenLogprob,
    ChatMessage,
    ChoiceLogprobs,
    CompletionTokensDetails,
    DeltaMessage,
    FinisheReason,
    PromptTokensDetails,
    RendererInfo,
    RoleEnum,
    TopLogprob,
    UsageInfo,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.server.backend_rpc_server_visitor import BackendRPCServerVisitor
from rtp_llm.server.request_headers import normalize_request_headers
from rtp_llm.telemetry import CURRENT_TRACE_STATE
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    FrontendMetricFrame,
    GenerateInput,
    GenerateOutput,
    GenerateOutputs,
    MMUrlType,
)
from rtp_llm.utils.prompt_logits_utils import build_prompt_logits_dict
from rtp_llm.utils.util import has_overlap_kmp
from rtp_llm.utils.word_util import (
    get_stop_word_slices,
    is_truncated,
    truncate_response_with_stop_words,
)


def _build_prompt_tokens_details(
    cached_tokens: int = 0,
    multimodal_lengths: Optional[Dict[int, int]] = None,
) -> Optional[PromptTokensDetails]:
    image_tokens = (
        multimodal_lengths.get(MMUrlType.IMAGE) if multimodal_lengths else None
    )
    video_tokens = (
        multimodal_lengths.get(MMUrlType.VIDEO) if multimodal_lengths else None
    )
    audio_tokens = (
        multimodal_lengths.get(MMUrlType.AUDIO) if multimodal_lengths else None
    )
    if cached_tokens > 0 or image_tokens or video_tokens or audio_tokens:
        return PromptTokensDetails(
            cached_tokens=cached_tokens if cached_tokens > 0 else None,
            image_tokens=image_tokens,
            video_tokens=video_tokens,
            audio_tokens=audio_tokens,
        )
    return None


def _make_frontend_metric_observer(
    observer: Callable[[Any], None],
    context_batch_size: int = 1,
) -> Callable[[GenerateOutputs, int], None]:
    """Build the visitor-local private counter projector used for TPS windows."""

    def observe(output: GenerateOutputs, attempt: int) -> None:
        observer(
            FrontendMetricFrame.from_output(
                output, attempt=attempt, context_batch_size=context_batch_size
            )
        )

    return observe


def _make_frontend_metric_generate_config(
    generate_config: GenerateConfig,
    enabled: bool,
) -> GenerateConfig:
    if not enabled:
        return generate_config
    return generate_config.model_copy(
        update={"frontend_metric_streaming": True, "aux_info": True},
        deep=True,
    )


def _get_think_config(generate_env_config):
    """Get thinking configuration from generate_env_config.

    Args:
        generate_env_config: GenerateEnvConfig object.

    Returns:
        Tuple of (think_mode, think_start_tag, think_end_tag)
    """
    think_mode = generate_env_config.think_mode
    think_start_tag = normalize_think_tag(generate_env_config.think_start_tag)
    think_end_tag = normalize_think_tag(generate_env_config.think_end_tag)
    return think_mode, think_start_tag, think_end_tag


class StreamStatus:
    index: int = 0
    request: ChatCompletionRequest
    output: Optional[GenerateOutput] = None
    output_ids: List[int] = []
    output_ids_list: List[int] = []
    last_output_ids: List[int] = []
    last_token_length: int = 0
    finish_reason = None
    tokenizer = None
    responded_string = ""
    delta_output_string = ""
    compact_logprobs: bool = False
    has_real_aux_info: bool = True
    matched_stop_sequence: Optional[str] = None

    def __init__(self, request: ChatCompletionRequest):
        self.request = request
        self.pending_logprobs = []
        self.pending_logprob_positions = []
        self.compact_logprobs = False
        self.seen_logprob_positions = set()
        self.stop_words_list: Optional[List[List[int]]] = None
        self.has_real_aux_info = True
        self._fallback_aux_info: Optional[AuxInfo] = None
        self.reasoning_logprob_text: str = ""
        self.reasoning_logprob_ready_text: str = ""
        self.reasoning_logprob_context_ids: List[int] = []
        self.reasoning_logprob_stopped: bool = False
        self.matched_stop_sequence: Optional[str] = None
        self.pending_token_probs: List[Tuple[int, torch.Tensor]] = []
        self.emitted_logprobs_count = 0

    def update_output(
        self,
        output: GenerateOutput,
        check_finish_func,
        remove_stop_word_ids_func,
    ):
        self.index += 1
        self.output = output
        delta_output_ids = output.output_ids.cpu().flatten().tolist()
        has_compact = output.logprobs_count is not None or output.logprobs_offset is not None
        if self.request.logprobs and not has_compact and not self.compact_logprobs:
            if output.all_probs is None:
                raise ValueError("logprobs require target probabilities")
            rows = output.all_probs.reshape(-1, output.all_probs.shape[-1])
            if len(delta_output_ids) != rows.shape[0]:
                raise ValueError(f"target probability rows must match output tokens: rows={rows.shape[0]}, tokens={len(delta_output_ids)}")
            self.pending_token_probs.extend(zip(delta_output_ids, rows.unbind(0)))
        self.output_ids_list = copy.deepcopy(self.output_ids_list + delta_output_ids)
        if output.aux_info is None:
            self.has_real_aux_info = False
            if self._fallback_aux_info is None:
                self._fallback_aux_info = AuxInfo()
            # ModelRpcClient attaches the request token IDs even when the backend
            # omits aux_info. Keep token accounting and length limits independent
            # of whether timing/cache statistics were requested.
            if output.input_ids is not None:
                self._fallback_aux_info.input_len = output.input_ids.shape[-1]
            self._fallback_aux_info.output_len = len(self.output_ids_list)
            self._fallback_aux_info.step_output_len = len(delta_output_ids)
            output.aux_info = self._fallback_aux_info
        stop_kwargs = {} if self.stop_words_list is None else {"stop_words_list": self.stop_words_list}
        self.finish_reason = check_finish_func(self.output_ids_list, self.input_token_length, **stop_kwargs)
        self.output_ids = remove_stop_word_ids_func(self.output_ids_list, delta_output_ids, **stop_kwargs)
        if not has_compact and not self.compact_logprobs and self.finish_reason is None and not output.finished:
            pending = 0
            for stop_ids in self.stop_words_list or ():
                for length in range(min(len(stop_ids) - 1, len(self.output_ids)), pending, -1):
                    if self.output_ids[-length:] == stop_ids[:length]:
                        pending = length
                        break
            if pending:
                self.output_ids = self.output_ids[:-pending]

    def update_result(self):
        self.last_token_length = len(self.output_ids) - len(self.last_output_ids)
        self.last_output_ids = self.output_ids
        self.responded_string += self.delta_output_string

    @property
    def output_token_length(self):
        return len(self.output_ids)

    @property
    def input_token_length(self):
        return self.output.aux_info.input_len

    @property
    def reuse_length(self):
        return self.output.aux_info.reuse_len

    @property
    def prev_token_id(self):
        return self.last_output_ids[-self.last_token_length :]

    @property
    def tokens_to_decode(self):
        return self.prev_token_id + self.output_ids[len(self.last_output_ids) :]

    def __str__(self):
        return (
            f"StreamStatus("
            f"index={self.index}, "
            f"request={self.request}, "
            f"output={self.output}, "
            f"output_ids={self.output_ids}, "
            f"last_output_ids={self.last_output_ids}, "
            f"last_token_length={self.last_token_length}, "
            f"finish_reason={self.finish_reason}, "
            f"tokenizer={self.tokenizer}, "
            f"responded_string={self.responded_string!r}, "
            f"delta_output_string={self.delta_output_string!r})"
        )


class StreamStatusSync:
    index: int = 0
    request: ChatCompletionRequest
    output_ids: torch.Tensor = torch.empty(0, dtype=torch.int32)
    last_output_ids: List[int] = []
    output_ids_list: List[int] = []
    last_token_length: int = 0
    finish_reason = None
    tokenizer = None
    responded_string = ""
    delta_output_string = ""
    matched_stop_sequence: Optional[str] = None

    def __init__(self, request: ChatCompletionRequest):
        self.request = request
        self.matched_stop_sequence: Optional[str] = None

    def update_output_sync(
        self,
        output_ids,
        input_len,
        check_finish_func,
        remove_stop_word_ids_func,
    ):
        self.index += 1
        delta_output_ids = output_ids.cpu().flatten().tolist()
        self.output_ids_list = copy.deepcopy(self.output_ids_list + delta_output_ids)
        self.finish_reason = check_finish_func(self.output_ids_list, input_len)
        self.output_ids = remove_stop_word_ids_func(
            self.output_ids_list, delta_output_ids
        )

    def update_result(self):
        self.last_token_length = len(self.output_ids) - len(self.last_output_ids)
        self.last_output_ids = self.output_ids
        self.responded_string += self.delta_output_string

    @property
    def prev_token_id(self):
        return self.last_output_ids[-self.last_token_length :]

    @property
    def tokens_to_decode(self):
        return self.prev_token_id + self.output_ids[len(self.last_output_ids) :]


@dataclass
class StreamResponseObject:
    choices: List[ChatCompletionResponseStreamChoice] = field(default_factory=list)
    usage: Optional[UsageInfo] = None
    aux_info: Optional[AuxInfo] = None
    extra_outputs: Optional[ChatCompletionExtraOutputs] = None
    prompt_logits: Optional[Dict[str, Any]] = None


@dataclass
class ResponseObject:
    choices: List[ChatCompletionResponseChoice] = field(default_factory=list)
    usage: Optional[UsageInfo] = None
    aux_info: Optional[AuxInfo] = None


class TemplateType(Enum):
    """Template type for different model types."""

    chat = "chat"
    vqa = "vqa"
    base = "image"


@dataclass
class RendererParams:
    model_type: str
    max_seq_len: int
    eos_token_id: int
    stop_word_ids_list: List[List[int]]
    template_type: TemplateType = TemplateType.chat
    ckpt_path: str = ""


@dataclass
class OutputDelta:
    output_str: Union[str, DeltaMessage]
    logprobs: Optional[
        Union[ChatCompletionTokenLogprob, List[ChatCompletionTokenLogprob]]
    ]
    input_length: int
    output_length: int
    reuse_length: int
    multimodal_lengths: Optional[Dict[int, int]] = None
    extra_outputs: Optional[ChatCompletionExtraOutputs] = None
    output_ids: List[int] = field(default_factory=list)
    think_tokens: Optional[int] = None

    def logprobs_list(self) -> Optional[List[ChatCompletionTokenLogprob]]:
        if self.logprobs is None:
            return None
        try:
            return self.logprobs.to_logprob_list()
        except AttributeError:
            return self.logprobs


@dataclass
class ThinkStatus:
    enable_think_mode: bool = False
    in_think_mode: bool = False
    think_buffer: str = ""
    think_tokens: int = 0
    is_streaming: bool = False
    thinking_mode: ThinkingMode = ThinkingMode.DISABLED
    begin_think_token_ids: List[int] = field(default_factory=list)
    decision_token_ids: List[int] = field(default_factory=list)
    decision_made: bool = True


class RenderedInputs:
    input_ids: List[int] = []
    multimodal_inputs: List[MultimodalInput] = []
    rendered_prompt: str = ""

    def __init__(
        self,
        input_ids: List[int],
        rendered_prompt: str = "",
        input_urls: List[str] = [],
        input_urls_type: List[MMUrlType] = [],
        preprocess_configs: List[MMPreprocessConfig] = [],
        v41_inputs=None,
    ):
        self.v41_inputs = v41_inputs
        self.input_ids = input_ids
        self.rendered_prompt = rendered_prompt
        self.multimodal_inputs = []
        if len(input_urls_type) == 0:
            input_urls_type = [MMUrlType.DEFAULT] * len(input_urls)
        elif len(input_urls_type) != len(input_urls):
            raise Exception(
                f"the number of multimodal input types must match url, now types {len(input_urls_type)} urls {len(input_urls)}"
            )

        if len(preprocess_configs) == 0:
            preprocess_configs = [MMPreprocessConfig()] * len(input_urls)
        elif len(preprocess_configs) != len(input_urls):
            raise Exception(
                f"the number of multimodal preprocess config must match url, now types {len(preprocess_configs)} urls {len(input_urls)}"
            )

        for url, type, config in zip(input_urls, input_urls_type, preprocess_configs):
            self.multimodal_inputs.append(
                MultimodalInput(url, type, torch.empty(0), config)
            )


class CustomChatRenderer:
    tokenizer: Optional[BaseTokenizer] = None
    think_mode: Union[bool, int] = False
    default_thinking_mode: ThinkingMode = ThinkingMode.DISABLED

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        renderer_params: RendererParams,
        generate_env_config: GenerateEnvConfig,
        render_config: Optional[RenderConfig] = None,
        ckpt_path: Optional[str] = None,
        misc_config: Optional[Any] = None,
        vit_config: Optional[Any] = None,
    ):
        # Get think config from generate_env_config
        think_mode, self.think_start_tag, self.think_end_tag = _get_think_config(
            generate_env_config
        )
        self.think_mode = think_mode
        self.default_thinking_mode = thinking_mode_from_value(think_mode)
        self.generate_env_config = generate_env_config

        # Store configs for subclasses
        self.ckpt_path = ckpt_path
        self.misc_config = misc_config
        self.vit_config = vit_config
        self.render_config = render_config

        # Create a minimal model_config-like object for renderers that access self.model_config.checkpoint_path
        # This is only for backward compatibility with existing renderer code that accesses model_config attributes
        class MinimalModelConfig:
            def __init__(self, ckpt_path: str, misc_config: Any, vit_config: Any):
                self.ckpt_path = ckpt_path
                self.checkpoint_path = ckpt_path
                self.misc_config = misc_config
                self.vit_config = vit_config

        self.model_config = MinimalModelConfig(ckpt_path or "", misc_config, vit_config)

        self.tokenizer = tokenizer
        self.model_type = renderer_params.model_type
        self.max_seq_len = renderer_params.max_seq_len
        self.eos_token_id = renderer_params.eos_token_id
        self.stop_words_id_list = renderer_params.stop_word_ids_list
        self.stop_words_str_list = [
            self.tokenizer.decode(stop_word_ids)
            for stop_word_ids in self.stop_words_id_list
        ]
        self.ckpt_path = renderer_params.ckpt_path
        # NOTE: stop words or their ids only need to be added to one of these two lists.
        self.extra_stop_words: List[str] = []
        self.extra_stop_word_ids_list: List[List[int]] = []

    def __str__(self) -> str:
        return str(self.get_renderer_info())

    def __repr__(self) -> str:
        return self.__str__()

    def get_renderer_info(self) -> RendererInfo:
        extra_stop_word_ids_list = self.get_all_extra_stop_word_ids_list()
        extra_stop_words_list = [
            self.tokenizer.decode(stop_word_ids)
            for stop_word_ids in extra_stop_word_ids_list
        ]
        if len(extra_stop_words_list) and isinstance(extra_stop_words_list[0], list):
            extra_stop_words_list = [l[0] for l in extra_stop_words_list]
        return RendererInfo(
            class_name=self.__class__.__name__,
            renderer_model_type=self.model_type,
            extra_stop_word_ids_list=extra_stop_word_ids_list,
            extra_stop_words_list=extra_stop_words_list,
        )

    def get_reasoning_format(self) -> ReasoningFormat:
        return ReasoningFormat.from_generate_env_config(
            self.generate_env_config,
            tokenizer=self.tokenizer,
        )

    def add_extra_stop_words(self, extra_stop_words: List[str]):
        self.extra_stop_words.extend(extra_stop_words)

    def add_extra_stop_word_ids(self, extra_stop_word_ids: List[List[int]]):
        self.extra_stop_word_ids_list.extend(extra_stop_word_ids)

    def tokenize_words(self, words: List[str]) -> List[List[int]]:
        ids_list = []
        for word in words:
            token_id = self.tokenizer.convert_tokens_to_ids(word)
            if isinstance(token_id, int):
                ids_list.append([token_id])
            elif isinstance(token_id, list):
                ids_list.append(token_id)
            else:
                ids_list.append(self.tokenizer.encode(word, add_special_tokens=True))
        return ids_list

    def get_all_extra_stop_word_ids_list(self) -> List[List[int]]:
        ids_list_from_words = self.tokenize_words(self.extra_stop_words)
        return self.extra_stop_word_ids_list + ids_list_from_words

    def _check_all_finished(self, status_list) -> bool:
        for s in status_list:
            if s.finish_reason == None:
                return False
        return True

    def getRequest(self, request: str) -> ChatCompletionRequest:
        return ChatCompletionRequest(**(json.loads(request)))

    def _setup_chat_template(self, template_file_name: str = "chat_template.jinja"):
        """设置聊天模板, 兼容从文件读取chat_template的情况"""
        self.chat_template = self.tokenizer.chat_template
        if not self.chat_template:
            logging.warning(
                f"Tokenizer try load chat_template from {template_file_name}."
            )
            tokenizer_path = self.tokenizer.path
            if tokenizer_path and os.path.exists(tokenizer_path):
                default_template_path = os.path.join(tokenizer_path, template_file_name)
                if os.path.exists(default_template_path):
                    with open(default_template_path, "r") as f:
                        # load all content
                        self.chat_template = f.read()
                    logging.info(
                        f"loaded default chat template from {default_template_path}"
                    )
                else:
                    logging.warning(
                        f"Default chat template not found at {default_template_path}, using empty template."
                    )

    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        raise NotImplementedError

    def apply_chat_completion_constraints(
        self, request: ChatCompletionRequest, generate_config: GenerateConfig
    ) -> None:
        tool_choice = getattr(request, "tool_choice", None)
        if tool_choice is None or tool_choice in ("auto", "none"):
            return
        raise FtRuntimeException(
            ExceptionType.INVALID_PARAMS,
            f"tool_choice={tool_choice!r} is not supported by "
            f"{self.__class__.__name__}",
        )

    async def generate_choice(
        self,
        request_id: int,
        input_ids: List[int],
        mm_inputs: List[MultimodalInput],
        generate_config: GenerateConfig,
        backend_rpc_server_visitor: BackendRPCServerVisitor,
        request: ChatCompletionRequest,
        headers: Optional[Dict[str, str]] = None,
        v41_inputs=None,
        frontend_metric_tags: Optional[Dict[str, str]] = None,
        frontend_metric_observer: Optional[Callable[[Any], None]] = None,
    ) -> AsyncGenerator[StreamResponseObject, None]:

        token_type_ids = []
        input_id_tensor = torch.tensor(input_ids, dtype=torch.int32).unsqueeze(0)
        # Ask the backend for private counter progress frames while preserving the
        # public is_streaming flag, retry behavior, and renderer semantics.
        backend_generate_config = _make_frontend_metric_generate_config(
            generate_config,
            frontend_metric_observer is not None,
        )

        raw_metric_observer = None
        if frontend_metric_observer is not None:
            context_batch_size = (
                1
                if generate_config.has_num_beams()
                else max(generate_config.num_return_sequences, 1)
            )
            raw_metric_observer = _make_frontend_metric_observer(
                frontend_metric_observer,
                context_batch_size,
            )

        output_generator: AsyncGenerator[GenerateOutputs, None] = (
            await backend_rpc_server_visitor.enqueue(
                GenerateInput(
                    request_id=request_id,
                    token_ids=input_id_tensor,
                    mm_inputs=mm_inputs,
                    v41_inputs=v41_inputs,
                    generate_config=backend_generate_config,
                    tokenizer=self.tokenizer,
                    token_type_ids=token_type_ids,
                    headers=normalize_request_headers(headers),
                    frontend_metric_tags=dict(frontend_metric_tags or {}),
                    frontend_metric_observer=raw_metric_observer,
                )
            )
        )

        backend_output_generator = output_generator
        try:
            prompt_logits_data = None
            if generate_config.return_prompt_logits:
                output_generator, prompt_logits_data = (
                    await self._extract_prompt_logits(output_generator)
                )

            # 处理非流式请求的合并逻辑
            if not generate_config.is_streaming:
                output_generator = await self._merge_non_streaming_outputs(
                    output_generator
                )

            if generate_config.return_prompt_logits:
                last_response = None
                async for response in self.render_response_stream(
                    output_generator, request, generate_config
                ):
                    if last_response is not None:
                        yield last_response
                    last_response = response
                if last_response is not None:
                    if prompt_logits_data is not None:
                        last_response.prompt_logits = prompt_logits_data
                    yield last_response
            else:
                async for response in self.render_response_stream(
                    output_generator, request, generate_config
                ):
                    yield response
        finally:
            close = getattr(backend_output_generator, "aclose", None)
            if callable(close):
                await close()

    async def _extract_prompt_logits(
        self, output_generator: AsyncGenerator[GenerateOutputs, None]
    ) -> Tuple[AsyncGenerator[GenerateOutputs, None], Optional[Dict[str, Any]]]:
        # Safe to drain: prompt scoring forces max_new_tokens=1 + non-streaming,
        # so the generator yields only a single output. Memory overhead is negligible.
        collected = []
        prompt_logits_data = None
        async for outputs in output_generator:
            if prompt_logits_data is None:
                for out in outputs.generate_outputs:
                    if out.prompt_logits is not None:
                        prompt_logits_data = build_prompt_logits_dict(out.prompt_logits)
                        break
            collected.append(outputs)

        async def replay():
            for o in collected:
                yield o

        return replay(), prompt_logits_data

    async def _merge_non_streaming_outputs(
        self, output_generator: AsyncGenerator[GenerateOutputs, None]
    ) -> AsyncGenerator[GenerateOutputs, None]:
        """
        合并非流式请求的多个输出为单个输出

        Args:
            output_generator: 原始的输出生成器

        Returns:
            包含单个合并输出的新生成器
        """
        # 收集所有输出
        collected_outputs = []
        async for output in output_generator:
            collected_outputs.append(output)

        # 合并输出
        merged_output = self._merge_generate_outputs(collected_outputs)

        # 创建新的单次输出generator
        async def single_output_generator():
            yield merged_output

        return single_output_generator()

    def _merge_generate_outputs(
        self, collected_outputs_list: List[GenerateOutputs]
    ) -> GenerateOutputs:
        """
        合并多个GenerateOutputs为单个GenerateOutputs

        Args:
            collected_outputs_list: 要合并的GenerateOutputs列表

        Returns:
            合并后的GenerateOutputs
        """
        if len(collected_outputs_list) <= 1:
            return (
                collected_outputs_list[0]
                if collected_outputs_list
                else GenerateOutputs(generate_outputs=[])
            )

        # 获取最后一个作为基础
        final_outputs = collected_outputs_list[-1]

        # 对每个choice/beam分别处理
        merged_generate_outputs = []
        for i, final_output in enumerate(final_outputs.generate_outputs):
            # 收集这个choice在所有GenerateOutputs中的output_ids
            all_output_ids = []
            for outputs in collected_outputs_list:
                if i < len(outputs.generate_outputs):
                    output_ids = outputs.generate_outputs[i].output_ids
                    all_output_ids.append(output_ids)

            # 合并output_ids
            merged_output_ids = (
                torch.cat(all_output_ids, dim=1)
                if all_output_ids
                else final_output.output_ids
            )

            # 深拷贝final_output并只替换output_ids
            merged_output = copy.deepcopy(final_output)
            merged_output.output_ids = merged_output_ids

            chunks = [
                outputs.generate_outputs[i]
                for outputs in collected_outputs_list
                if i < len(outputs.generate_outputs)
            ]
            if all(chunk.logprobs_count is None for chunk in chunks):
                # Absent compact metadata preserves the legacy response contract.
                merged_generate_outputs.append(merged_output)
                continue
            cursor = 0
            first_offset = None
            for chunk in chunks:
                if (chunk.logprobs_count or 0) > 0 and first_offset is None:
                    first_offset = cursor + chunk.logprobs_offset
                cursor += chunk.output_ids.numel()
            if first_offset is not None:
                merged_output.logprobs_offset = first_offset
                merged_output.logprobs_count = sum(
                    (chunk.logprobs_count or 0) for chunk in chunks
                )
                payload_chunks = [
                    chunk for chunk in chunks if (chunk.logprobs_count or 0) > 0
                ]
                merged_output.token_logprobs = torch.cat(
                    [chunk.token_logprobs for chunk in payload_chunks], dim=0
                )
                merged_output.top_logprob_token_ids = torch.cat(
                    [chunk.top_logprob_token_ids for chunk in payload_chunks], dim=0
                )
                merged_output.top_logprobs = torch.cat(
                    [chunk.top_logprobs for chunk in payload_chunks], dim=0
                )
            else:
                merged_output.logprobs_offset = (
                    sum(chunk.output_ids.numel() for chunk in chunks)
                    if any(chunk.logprobs_offset for chunk in chunks)
                    else 0
                )
                merged_output.logprobs_count = 0
            merged_generate_outputs.append(merged_output)

        return GenerateOutputs(generate_outputs=merged_generate_outputs)

    async def _create_empty_delta(self, aux_info: AuxInfo):
        return OutputDelta(
            output_str="",
            logprobs=None,
            input_length=aux_info.input_len,
            output_length=aux_info.output_len,
            reuse_length=aux_info.reuse_len,
            multimodal_lengths=aux_info.multimodal_lengths,
        )

    def _generate_log_probs_from_tensors(
        self,
        request: ChatCompletionRequest,
        output_ids: Optional[torch.Tensor],
        token_logprobs: Optional[torch.Tensor],
        top_logprob_token_ids: Optional[torch.Tensor],
        top_logprobs: Optional[torch.Tensor],
        token_count: Optional[int] = None,
    ) -> Optional[List[ChatCompletionTokenLogprob]]:
        if not request.logprobs:
            return None
        if output_ids is None:
            return None
        if token_logprobs is None:
            raise RuntimeError(
                "token_logprobs is None when logprobs is true; this is an internal bug"
            )

        if output_ids.dtype == torch.bool or output_ids.is_floating_point():
            raise RuntimeError("output_ids must use an integer dtype")
        if not token_logprobs.is_floating_point():
            raise RuntimeError("token_logprobs must use a floating-point dtype")

        output_id_values = output_ids.detach().cpu().reshape(-1)
        raw_token_count = output_id_values.numel()
        if token_count is not None:
            if token_count < 0 or token_count > raw_token_count:
                raise RuntimeError(
                    f"invalid logprob token_count={token_count}, output token count={raw_token_count}"
                )
            output_id_values = output_id_values[:token_count]

        num_tokens = output_id_values.numel()
        if num_tokens == 0:
            return None

        token_logprob_values = token_logprobs.detach().cpu().reshape(-1)
        if token_logprob_values.numel() != raw_token_count:
            raise RuntimeError(
                "token_logprobs must align one-to-one with output_ids: "
                f"got {token_logprob_values.numel()} values for {raw_token_count} tokens"
            )
        token_logprob_values = token_logprob_values[:num_tokens]

        requested_k = request.top_logprobs if request.top_logprobs is not None else 0
        actual_k = 0
        top_token_values: Optional[torch.Tensor] = None
        top_logprob_values: Optional[torch.Tensor] = None
        if requested_k > 0:
            if top_logprob_token_ids is None or top_logprobs is None:
                raise RuntimeError(
                    "top-logprob tensors are missing when top_logprobs is positive"
                )
            if (
                top_logprob_token_ids.dtype == torch.bool
                or top_logprob_token_ids.is_floating_point()
            ):
                raise RuntimeError("top_logprob_token_ids must use an integer dtype")
            if not top_logprobs.is_floating_point():
                raise RuntimeError("top_logprobs must use a floating-point dtype")
            if top_logprob_token_ids.shape != top_logprobs.shape:
                raise RuntimeError(
                    "top-logprob token ids and values must have the same shape"
                )
            if top_logprob_token_ids.dim() < 2:
                raise RuntimeError(
                    "top-logprob tensors must have shape [num_output_tokens, top_logprobs]"
                )
            actual_k = top_logprob_token_ids.shape[-1]
            if actual_k > requested_k:
                raise RuntimeError(
                    f"backend returned top_logprobs={actual_k}, exceeding requested {requested_k}"
                )
            leading_token_count = top_logprob_token_ids.numel() // max(actual_k, 1)
            if actual_k == 0:
                leading_token_count = 1
                for dimension in top_logprob_token_ids.shape[:-1]:
                    leading_token_count *= dimension
            if leading_token_count != raw_token_count:
                raise RuntimeError(
                    "top-logprob tensors must align with the output token dimension"
                )
            top_token_values = (
                top_logprob_token_ids.detach()
                .cpu()
                .reshape(raw_token_count, actual_k)[:num_tokens]
            )
            top_logprob_values = (
                top_logprobs.detach()
                .cpu()
                .reshape(raw_token_count, actual_k)[:num_tokens]
            )

        result: List[ChatCompletionTokenLogprob] = []
        for token_index, (token_id_tensor, token_logprob_tensor) in enumerate(
            zip(output_id_values, token_logprob_values)
        ):
            token_id = token_id_tensor.item()
            token = self.tokenizer.decode([token_id])
            token_result = ChatCompletionTokenLogprob(
                token=token,
                bytes=list(token.encode("utf-8", errors="replace")),
                logprob=token_logprob_tensor.item(),
                top_logprobs=[],
            )
            if actual_k > 0:
                assert top_token_values is not None
                assert top_logprob_values is not None
                for top_token_id, top_logprob in zip(
                    top_token_values[token_index], top_logprob_values[token_index]
                ):
                    top_token = self.tokenizer.decode([top_token_id.item()])
                    token_result.top_logprobs.append(
                        TopLogprob(
                            token=top_token,
                            logprob=top_logprob.item(),
                            bytes=list(top_token.encode("utf-8", errors="replace")),
                        )
                    )
            result.append(token_result)

        logging.debug("chat_logprobs: %s", result)
        return result

    @staticmethod
    def _prepare_decoded_string_for_emit(
        status: StreamStatus,
        decoded_string: str,
        is_streaming: bool,
        is_final: bool = False,
    ) -> Tuple[Optional[str], bool]:
        """Handle an incomplete decoded UTF-8 suffix before emitting a chunk.

        Without logprobs, preserve the renderer's historical behavior: streaming
        waits for a trailing replacement character, while non-streaming removes
        it and emits the valid prefix.  With logprobs, tokens must stay pending
        until they either become decodable or generation ends.  At termination,
        emit the valid prefix and report that the invisible suffix was removed so
        its pending logprob records can be trimmed as well.

        Returns ``(None, False)`` when the caller should keep buffering.  The
        boolean is true only when a terminal invisible suffix was removed.
        """
        if not status.request.logprobs:
            if is_streaming and decoded_string.endswith("\ufffd"):
                return None, False
            if not is_streaming:
                decoded_string = decoded_string.rstrip("\ufffd")
            return decoded_string, False

        has_uncommitted_tokens = len(status.output_ids) > len(status.last_output_ids)
        if not has_uncommitted_tokens:
            return decoded_string, False

        has_incomplete_suffix = not decoded_string or decoded_string.endswith("\ufffd")
        if not has_incomplete_suffix:
            return decoded_string, False
        if is_streaming and not is_final and status.finish_reason is None:
            return None, False
        return decoded_string.rstrip("\ufffd"), True

    def _accumulate_compact_logprobs(self, status, output_ids, payload):
        if not status.request.logprobs or payload is None:
            return
        token_logprobs, top_ids, top_values, offset, count = payload
        status.compact_logprobs = True
        total = output_ids.numel()
        if offset < 0 or count < 0 or offset + count != total:
            raise RuntimeError(
                "compact logprobs must cover a suffix of the output chunk"
            )
        # Reasoning-only chunks intentionally have no probability tensors.
        if count == 0:
            return
        compact_ids = output_ids.reshape(-1)[offset:]
        records = (
            self._generate_log_probs_from_tensors(
                status.request, compact_ids, token_logprobs, top_ids, top_values
            )
            or []
        )
        chunk_start = len(status.output_ids_list) - total
        for index, record in enumerate(records):
            position = chunk_start + offset + index
            if (
                position < len(status.output_ids)
                and position not in status.seen_logprob_positions
            ):
                status.pending_logprobs.append(record)
                status.pending_logprob_positions.append(position)
                status.seen_logprob_positions.add(position)
        retained = len(status.output_ids)
        kept = [
            (p, r)
            for p, r in zip(status.pending_logprob_positions, status.pending_logprobs)
            if p < retained
        ]
        status.pending_logprob_positions = [p for p, _ in kept]
        status.pending_logprobs = [r for _, r in kept]

    def _trim_compact_logprobs(self, status, visible_delta, *, decode=None):
        if not status.compact_logprobs or not status.pending_logprobs:
            return
        context = list(status.last_output_ids)
        suffix = status.output_ids[len(context) :]
        decode = self.tokenizer.decode if decode is None else decode
        context_text = decode(context)
        token_limit = len(context)
        if visible_delta:
            stable = False
            for count in range(1, len(suffix) + 1):
                decoded = decode(context + suffix[:count])
                if not decoded.startswith(context_text):
                    continue
                stable = True
                delta = decoded[len(context_text) :]
                if delta == visible_delta or delta.startswith(visible_delta):
                    token_limit = len(context) + count
                    break
                if visible_delta.startswith(delta):
                    token_limit = len(context) + count
            if not stable:
                return
        kept = [
            (p, r)
            for p, r in zip(status.pending_logprob_positions, status.pending_logprobs)
            if p < token_limit
        ]
        status.pending_logprob_positions = [p for p, _ in kept]
        status.pending_logprobs = [r for _, r in kept]

    @staticmethod
    def _take_compact_logprobs(status):
        records = status.pending_logprobs
        status.pending_logprobs = []
        status.pending_logprob_positions = []
        return records or None

    @staticmethod
    def _compact_payload(output):
        if output.logprobs_count is None and output.logprobs_offset is None:
            return None
        if output.logprobs_count is None or output.logprobs_offset is None:
            raise RuntimeError("compact logprobs require both offset and count")
        if (
            output.token_logprobs is None
            and output.logprobs_count == 0
            and output.logprobs_offset == 0
        ):
            return None
        return (
            output.token_logprobs,
            output.top_logprob_token_ids,
            output.top_logprobs,
            output.logprobs_offset,
            output.logprobs_count,
        )

    async def _generate_log_probs(
        self, status: StreamStatus, output: Optional[GenerateOutput]
    ) -> Optional[Union[ChatCompletionTokenLogprob, List[ChatCompletionTokenLogprob]]]:
        assert output is not None
        if not status.request.logprobs:
            return None
        if status.compact_logprobs:
            return self._take_compact_logprobs(status)
        count = len(status.output_ids) - status.emitted_logprobs_count
        drained = self._drain_token_probabilities(status, count)
        if output.all_probs is not None and output.all_probs.dim() == 1 and count == 1 and not status.pending_token_probs:
            return drained[0] if drained else None
        return drained

    def _drain_token_probabilities(self, status: StreamStatus, count: int) -> List[ChatCompletionTokenLogprob]:
        if count < 0 or count > len(status.pending_token_probs):
            raise ValueError("target probabilities do not cover emitted tokens")
        token_probs = status.pending_token_probs[:count]
        del status.pending_token_probs[:count]
        status.emitted_logprobs_count += count
        result, req_top = [], (1 if status.request.top_logprobs is None else status.request.top_logprobs)
        for tid, probs in token_probs:
            if tid < 0 or tid >= probs.numel():
                raise ValueError("output token is outside target vocabulary")
            tok = self.tokenizer.decode([tid])
            tp, tids = probs.topk(min(req_top, int(probs.count_nonzero())))
            top = [TopLogprob(token=(s := self.tokenizer.decode([int(i)])), logprob=p.log().item(), bytes=list(s.encode("utf-8", errors="replace"))) for p, i in zip(tp, tids)]
            result.append(ChatCompletionTokenLogprob(token=tok, bytes=list(tok.encode("utf-8", errors="replace")), logprob=probs[tid].log().item(), top_logprobs=top))
        return result

    async def _generate_extra_outputs(
        self, output: GenerateOutput, generate_config: GenerateConfig
    ) -> Optional[ChatCompletionExtraOutputs]:
        final_result = None

        def result():
            nonlocal final_result
            if final_result is None:
                final_result = ChatCompletionExtraOutputs()
            return final_result

        if generate_config.return_hidden_states and output.hidden_states is not None:
            result().hidden_states = output.hidden_states.tolist()
        if (
            generate_config.return_all_hidden_states
            and output.all_hidden_states is not None
        ):
            result().all_hidden_states = output.all_hidden_states.tolist()
        if generate_config.calculate_loss != 0 and output.loss is not None:
            result().loss = output.loss.tolist()
        if generate_config.return_logits and output.logits is not None:
            result().logits = output.logits.tolist()
        if generate_config.return_output_ids and output.output_ids is not None:
            result().output_ids = output.output_ids.tolist()
        if generate_config.return_input_ids and output.input_ids is not None:
            result().input_ids = output.input_ids.tolist()
        # deployment-level gate (post-layers CustomHandler), no per-request flag
        if output.custom_output is not None:
            result().custom_output = output.custom_output.tolist()

        return final_result

    @staticmethod
    def _match_user_stop_sequence(
        request: ChatCompletionRequest, text: str, truncated_len: int
    ) -> Optional[str]:
        if truncated_len >= len(text):
            return None
        raw_stop = request.stop
        if isinstance(raw_stop, str):
            user_stops = [raw_stop] if raw_stop else []
        elif isinstance(raw_stop, list):
            user_stops = [seq for seq in raw_stop if isinstance(seq, str) and seq]
        else:
            user_stops = []
        for seq in user_stops:
            if text.startswith(seq, truncated_len):
                return seq
        return None

    def _record_truncated_user_stop_sequence(
        self, status: Union[StreamStatus, StreamStatusSync]
    ) -> None:
        if (
            self.tokenizer is None
            or status.matched_stop_sequence is not None
            or len(status.output_ids) >= len(status.output_ids_list)
        ):
            return
        raw_stop = status.request.stop
        if not isinstance(raw_stop, (str, list)) or not raw_stop:
            return
        full_text = self.tokenizer.decode(status.output_ids_list)
        kept_text = self.tokenizer.decode(status.output_ids)
        if full_text.startswith(kept_text):
            matched = self._match_user_stop_sequence(
                status.request, full_text, len(kept_text)
            )
        else:
            removed_text = self.tokenizer.decode(
                status.output_ids_list[len(status.output_ids) :]
            ).lstrip("\ufffd")
            matched = self._match_user_stop_sequence(status.request, removed_text, 0)
        if matched is not None:
            status.matched_stop_sequence = matched

    def _process_stop_words(
        self,
        delta_string: str,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
        status: StreamStatus,
    ) -> Tuple[str, bool]:
        """
        Process stop words in decoded text: truncate at complete stop words and detect partial ones.

        This method operates on string-level stop words AFTER token-level truncation has been
        performed by _remove_stop_word_ids(). It handles cases where stop words appear within
        decoded strings but not at token boundaries.

        Args:
            delta_string: The decoded text to process
            stop_words_str: List of complete stop word strings to truncate at
            stop_word_slice_list: List of partial stop word prefixes for buffering detection
            is_streaming: Whether in streaming mode (affects buffering behavior)
            status: Stream status object (finish_reason will be updated if truncated)

        Returns:
            (truncated_string, should_buffer):
            - truncated_string: Text truncated at first complete stop word (if found)
            - should_buffer: True if should buffer this chunk in streaming mode
                            (text ends with partial stop word but no complete stop word found)

        Side effects:
            - Sets status.finish_reason = FinisheReason.stop if complete stop word found

        Example scenarios:
            1. Complete stop word: "hello<|observation|>" with stop_words_str=["<|observation|>"]
               -> Returns ("hello", False), sets finish_reason=stop

            2. Partial stop word (streaming): "hello<|obs" with stop_word_slice_list=["<|observation|>"]
               -> Returns ("hello<|obs", True), buffers for next chunk

            3. No stop word: "hello world"
               -> Returns ("hello world", False)
        """
        if not delta_string:
            return delta_string, False

        # Truncate at complete stop words
        truncated = delta_string
        if stop_words_str:
            truncated = truncate_response_with_stop_words(
                delta_string, stop_words_str, is_streaming
            )
            if len(truncated) < len(delta_string):
                status.finish_reason = FinisheReason.stop
                if status.matched_stop_sequence is None:
                    status.matched_stop_sequence = self._match_user_stop_sequence(
                        status.request, delta_string, len(truncated)
                    )

        # Check if should buffer (only if didn't truncate at complete stop word)
        # In non-streaming mode, never buffer since all tokens arrive at once
        should_buffer = (
            is_streaming
            and status.finish_reason != FinisheReason.stop
            and is_truncated(truncated, stop_word_slice_list, is_streaming, True)
        )

        return truncated, should_buffer

    def _update_status_output(
        self, status, output, check_finish_func, remove_stop_word_ids_func
    ):
        status.update_output(output, check_finish_func, remove_stop_word_ids_func)
        self._record_truncated_user_stop_sequence(status)
        self._accumulate_compact_logprobs(
            status, output.output_ids, self._compact_payload(output)
        )

    def _rewind_output_ids_to_visible(
        self, status: StreamStatus, prefix_ids: List[int], begin: int, visible_length: int
    ) -> None:
        end = len(status.output_ids)
        while end > begin and len(self.tokenizer.decode(prefix_ids + status.output_ids[begin:end])) > visible_length:
            end -= 1
        status.output_ids = status.output_ids[:end]

    async def _update_single_status(
        self,
        status: StreamStatus,
        output: GenerateOutput,
        max_new_tokens: int,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> OutputDelta:
        if status.finish_reason != None:
            return await self._create_empty_delta(status.output.aux_info)
        self._update_status_output(
            status,
            output,
            functools.partial(self._check_finish_reason, max_new_tokens=max_new_tokens),
            self._remove_stop_word_ids,
        )
        decoded_prev_token = self.tokenizer.decode(status.prev_token_id)
        decoded_string = self.tokenizer.decode(status.tokens_to_decode)
        decoded_string, _ = self._prepare_decoded_string_for_emit(
            status, decoded_string, is_streaming, is_final=output.finished
        )
        if decoded_string is None:
            return await self._create_empty_delta(output.aux_info)
        status.delta_output_string = decoded_string[len(decoded_prev_token) :]

        # Process stop words: truncate complete stop words, detect partial stop words
        status.delta_output_string, should_buffer = self._process_stop_words(
            status.delta_output_string,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
            status,
        )

        if not should_buffer:
            self._trim_compact_logprobs(status, status.delta_output_string)
        if should_buffer:
            return await self._create_empty_delta(output.aux_info)

        visible_length = len(decoded_prev_token) + len(status.delta_output_string)
        if visible_length < len(decoded_string):
            self._rewind_output_ids_to_visible(
                status, status.prev_token_id, len(status.last_output_ids), visible_length
            )

        # Build delta output
        if len(status.delta_output_string) > 0:
            delta_output_ids = status.output_ids[len(status.last_output_ids) :]
            status.update_result()
            delta = OutputDelta(
                output_str=status.delta_output_string,
                logprobs=(
                    self._take_compact_logprobs(status)
                    if status.compact_logprobs
                    else await self._generate_log_probs(status, output)
                ),
                input_length=output.aux_info.input_len,
                output_length=output.aux_info.output_len,
                reuse_length=output.aux_info.reuse_len,
                output_ids=delta_output_ids,
            )
            status.delta_output_string = ""
            return delta
        else:
            return await self._create_empty_delta(output.aux_info)

    async def _generate_first(self, n: int):
        return StreamResponseObject(
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=DeltaMessage(
                        role=RoleEnum.assistant,
                        content="",
                    ),
                )
                for i in range(n)
            ]
        )

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        encode = getattr(self.tokenizer, "encode", None)
        if callable(encode):
            try:
                return len(encode(text, add_special_tokens=False))
            except TypeError:
                return len(encode(text))
        tokenize = getattr(self.tokenizer, "tokenize", None)
        if callable(tokenize):
            return len(tokenize(text))
        return 0

    def _split_reasoning_text_and_content(
        self, item: OutputDelta, think_status: ThinkStatus
    ):
        if isinstance(item.output_str, str):
            processing_index, output_len = 0, len(item.output_str)
            reasoning_text, content = "", ""
            if not think_status.decision_made:
                decision_text = think_status.think_buffer + item.output_str
                think_status.decision_token_ids.extend(item.output_ids)
                observed_ids = think_status.decision_token_ids
                begin_ids = think_status.begin_think_token_ids
                compared = min(len(observed_ids), len(begin_ids))
                token_prefix_matches = bool(observed_ids and begin_ids) and (
                    observed_ids[:compared] == begin_ids[:compared]
                )
                if token_prefix_matches and len(observed_ids) >= len(begin_ids):
                    think_status.decision_made = True
                    think_status.in_think_mode = True
                    think_status.enable_think_mode = True
                elif decision_text.startswith(self.think_start_tag):
                    # Structural grammar constrains decoded text, not tokenizer
                    # segmentation. Fall back to text when token boundaries differ.
                    think_status.decision_made = True
                    think_status.in_think_mode = True
                    think_status.enable_think_mode = True
                elif not token_prefix_matches and not self.think_start_tag.startswith(
                    decision_text
                ):
                    think_status.decision_made = True
                    think_status.in_think_mode = False

                if not think_status.decision_made:
                    think_status.think_buffer = decision_text
                    return DeltaMessage(content="")
                item.output_str = decision_text
                think_status.think_buffer = ""
                output_len = len(item.output_str)
                think_status.decision_token_ids = []

            if output_len == 0:
                if think_status.enable_think_mode and item.think_tokens is not None:
                    think_status.think_tokens = item.think_tokens
                return DeltaMessage(content="")
            update_think_tokens = think_status.in_think_mode
            while processing_index < output_len:
                if think_status.in_think_mode:
                    think_status.think_buffer += item.output_str[processing_index]
                    if think_status.think_buffer.startswith(self.think_start_tag):
                        think_status.think_buffer = think_status.think_buffer[
                            len(self.think_start_tag) :
                        ]

                    if think_status.think_buffer.endswith(self.think_end_tag):
                        reasoning_text = think_status.think_buffer[
                            : -len(self.think_end_tag)
                        ]
                        think_status.think_buffer = ""
                        think_status.in_think_mode = False
                    elif has_overlap_kmp(
                        think_status.think_buffer, self.think_end_tag
                    ) or self.think_start_tag.startswith(think_status.think_buffer):
                        pass
                    else:
                        reasoning_text = think_status.think_buffer
                    processing_index += 1
                else:
                    content += item.output_str[processing_index:]
                    processing_index = output_len

            if think_status.in_think_mode:
                if has_overlap_kmp(
                    think_status.think_buffer, self.think_end_tag
                ) or self.think_start_tag.startswith(think_status.think_buffer):
                    reasoning_text = ""
                else:
                    think_status.think_buffer = ""

            if think_status.enable_think_mode and update_think_tokens:
                if item.think_tokens is not None:
                    think_status.think_tokens = item.think_tokens
                elif not think_status.in_think_mode:
                    end_and_content_tokens = self._count_tokens(
                        self.think_end_tag + (content or "")
                    )
                    think_status.think_tokens = max(
                        think_status.think_tokens,
                        item.output_length - end_and_content_tokens,
                    )
                elif think_status.is_streaming:
                    pending_tokens = self._count_tokens(think_status.think_buffer)
                    think_status.think_tokens = max(
                        think_status.think_tokens,
                        item.output_length - pending_tokens,
                    )
                else:
                    think_status.think_tokens = item.output_length
            return DeltaMessage(
                reasoning_content=reasoning_text or "", content=content or ""
            )

        elif isinstance(item.output_str, DeltaMessage):
            message = item.output_str
            ran_adaptive_split = False
            if (
                think_status.thinking_mode == ThinkingMode.ADAPTIVE
                and message.reasoning_content is None
                and message.content
                and (not think_status.decision_made or think_status.in_think_mode)
            ):
                # A tool detector may wrap otherwise unparsed text in a
                # DeltaMessage. Run that text through the same adaptive state
                # machine while preserving any parsed tool calls.
                ran_adaptive_split = True
                item.output_str = message.content
                try:
                    split_message = self._split_reasoning_text_and_content(
                        item, think_status
                    )
                finally:
                    item.output_str = message
                message.content = split_message.content
                message.reasoning_content = split_message.reasoning_content or None
            elif (
                think_status.thinking_mode == ThinkingMode.ADAPTIVE
                and not think_status.decision_made
                and message.reasoning_content is not None
            ):
                # A specialized parser has already classified this delta.
                think_status.decision_made = True
                think_status.enable_think_mode = True
            elif (
                think_status.thinking_mode == ThinkingMode.ADAPTIVE
                and not think_status.decision_made
                and message.tool_calls
                and not message.content
            ):
                think_status.decision_made = True
                think_status.in_think_mode = False

            if not ran_adaptive_split:
                if not think_status.is_streaming:
                    think_status.think_tokens = self._count_tokens(
                        message.reasoning_content or ""
                    )
                elif item.think_tokens is not None:
                    think_status.think_tokens = item.think_tokens
                else:
                    has_content_or_tool_calls = message.content or message.tool_calls
                    has_reasoning = message.reasoning_content
                    if has_reasoning and not has_content_or_tool_calls:
                        think_status.think_tokens = item.output_length
            return message

        else:
            raise Exception(f"undefined output_str type[{type(item.output_str)}]")

    async def _generate_stream_response(
        self, items: List[OutputDelta], think_status_list: List[ThinkStatus]
    ) -> StreamResponseObject:
        if len(items) == 0:
            raise Exception("output items length should not be 0")
        input_lengths = items[0].input_length
        output_lengths = sum([x.output_length for x in items])
        reuse_lengths = items[0].reuse_length
        all_choices = []
        for i, item in enumerate(items):
            delta = self._split_reasoning_text_and_content(item, think_status_list[i])
            all_choices.append(
                ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=delta,
                    logprobs=(
                        ChoiceLogprobs(
                            content=(
                                (
                                    item.logprobs
                                    if isinstance(item.logprobs, list)
                                    else [item.logprobs]
                                )
                                if item.logprobs is not None
                                else None
                            ),
                            refusal=None,
                        )
                        if item.logprobs != None
                        else None
                    ),
                )
            )

        return StreamResponseObject(
            choices=all_choices,
            usage=UsageInfo(
                prompt_tokens=input_lengths,
                total_tokens=input_lengths + output_lengths,
                completion_tokens=output_lengths,
                completion_tokens_details=(
                    CompletionTokensDetails(
                        reasoning_tokens=sum(
                            [x.think_tokens for x in think_status_list]
                        )
                    )
                    if think_status_list[0].enable_think_mode > 0
                    else None
                ),
                prompt_tokens_details=_build_prompt_tokens_details(
                    reuse_lengths, items[0].multimodal_lengths
                ),
            ),
            # TODO(zhangjianning.zjn): merge all extra outputs for streaming request
            extra_outputs=items[-1].extra_outputs,
        )

    def _should_yield_stream_response(
        self, response: StreamResponseObject, is_final: bool = False
    ) -> bool:
        return True

    async def _flush_buffer(
        self,
        buffer_list: List[StreamStatus],
        stop_words_str: List[str],
        is_streaming: bool,
        think_status_list: List[ThinkStatus],
    ):
        output_items: List[OutputDelta] = []
        for buffer, think_status in zip(buffer_list, think_status_list):
            if buffer.output is None:
                raise Exception("last output should not be None")
            aux_info = buffer.output.aux_info
            pending_output = buffer.delta_output_string
            if (
                buffer.request.logprobs
                and not pending_output
                and len(buffer.output_ids) > len(buffer.last_output_ids)
            ):
                decoded_string, _ = self._prepare_decoded_string_for_emit(
                    buffer,
                    self.tokenizer.decode(buffer.tokens_to_decode),
                    is_streaming,
                    is_final=True,
                )
                pending_output = decoded_string[
                    len(self.tokenizer.decode(buffer.prev_token_id)) :
                ]
            if not think_status.decision_made:
                pending_output = think_status.think_buffer + pending_output
                think_status.decision_made = True
                think_status.in_think_mode = False
                think_status.think_buffer = ""
                think_status.decision_token_ids = []
            trunc_string = truncate_response_with_stop_words(
                pending_output, stop_words_str, is_streaming
            )
            self._trim_compact_logprobs(buffer, trunc_string)
            if (
                len(trunc_string) < len(pending_output)
                and buffer.matched_stop_sequence is None
            ):
                buffer.matched_stop_sequence = self._match_user_stop_sequence(
                    buffer.request, pending_output, len(trunc_string)
                )
            # Attach the last token's logprob only when pending text is being
            # flushed; with empty pending text the entry would duplicate the
            # last one already emitted (empty-delta chunk with a stale logprob).
            output_items.append(
                OutputDelta(
                    trunc_string,
                    (
                        self._take_compact_logprobs(buffer)
                        if buffer.compact_logprobs
                        else (
                            await self._generate_log_probs(buffer, buffer.output)
                            if trunc_string
                            else None
                        )
                    ),
                    aux_info.input_len,
                    aux_info.output_len,
                    aux_info.reuse_len,
                    multimodal_lengths=aux_info.multimodal_lengths,
                )
            )
        return await self._generate_stream_response(output_items, think_status_list)

    async def _generate_final(
        self,
        buffer_list: List[StreamStatus],
        request: ChatCompletionRequest,
        think_status_list: List[ThinkStatus],
    ):
        input_token_length = 0
        output_token_length = 0
        reuse_length = 0
        multimodal_lengths = {}
        aux_info = None
        for i, buffer in enumerate(buffer_list):
            if buffer.output is None:
                raise Exception("buffer last output should not be None")
            # 延迟引入, 避免循环import
            from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
                ReasoningToolStreamStatus,
            )

            # 判断buffer有无generating_tool_call这个属性
            if (
                isinstance(buffer, ReasoningToolStreamStatus)
                and buffer.generating_tool_call
            ):
                buffer.finish_reason = FinisheReason.tool_calls

            if buffer.finish_reason == None:
                logging.debug("output %s found no stop reason! use stop as default.", i)
                buffer.finish_reason = FinisheReason.stop
            if i == 0:
                input_token_length = buffer.output.aux_info.input_len
                reuse_length = buffer.output.aux_info.reuse_len
                multimodal_lengths = buffer.output.aux_info.multimodal_lengths
                aux_info = (
                    buffer.output.aux_info
                    if request.aux_info and buffer.has_real_aux_info
                    else None
                )
            output_token_length += buffer.output.aux_info.output_len
        return StreamResponseObject(
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=DeltaMessage(
                        content="",
                    ),
                    finish_reason=buffer.finish_reason,
                    matched_stop_sequence=buffer.matched_stop_sequence,
                )
                for i, buffer in enumerate(buffer_list)
            ],
            usage=UsageInfo(
                prompt_tokens=input_token_length,
                total_tokens=input_token_length + output_token_length,
                completion_tokens=output_token_length,
                completion_tokens_details=(
                    CompletionTokensDetails(
                        reasoning_tokens=sum(
                            [x.think_tokens for x in think_status_list]
                        )
                    )
                    if think_status_list[0].enable_think_mode
                    else None
                ),
                prompt_tokens_details=_build_prompt_tokens_details(
                    reuse_length, multimodal_lengths
                ),
            ),
            aux_info=aux_info,
        )

    async def _create_status_list(
        self, n: int, request: ChatCompletionRequest
    ) -> List[StreamStatus]:
        return [StreamStatus(request) for _ in range(n)]

    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        return request.resolve_thinking_mode(self.default_thinking_mode)

    def in_think_mode(self, request: ChatCompletionRequest):
        # Keep renderer-side parsing aligned with the three-state mode already
        # resolved for GenerateConfig. ADAPTIVE decides from the first token.
        return self.resolve_thinking_mode(request) == ThinkingMode.ENABLED

    def should_process_think(self, request: ChatCompletionRequest):
        # 留出方法给子类重写, 避免重复的think处理
        return self.in_think_mode(request)

    def _resolve_stream_stop_word_ids(self, generate_config: GenerateConfig) -> Optional[List[List[int]]]:
        """Keep leading-space stop variants on engine only so string matching preserves the space."""
        ids, strs = generate_config.stop_words_list, generate_config.stop_words_str
        if not ids or not strs:
            return ids
        stop_set, out = set(strs), []
        for seq in ids:
            try:
                dec = self.tokenizer.decode(seq)
                if dec not in stop_set and dec.startswith(" ") and dec[1:] in stop_set:
                    continue
            except Exception:
                pass
            out.append(seq)
        return out

    async def render_response_stream(
        self,
        output_generator: AsyncGenerator[GenerateOutputs, None],
        request: ChatCompletionRequest,
        generate_config: GenerateConfig,
    ) -> AsyncGenerator[StreamResponseObject, None]:
        stop_word_slice_list = get_stop_word_slices(generate_config.stop_words_str)
        nums_output = request.n if request.n is not None else 1
        # FIXME(zhangjianning.zjn): for variable width beam search,
        # the num_ouput may not be the last num beams,
        # and is dependent to the length of sequence
        last_num_beams = (
            generate_config.variable_num_beams[-1]
            if len(generate_config.variable_num_beams) > 1
            else generate_config.num_beams
        )
        nums_output = last_num_beams if last_num_beams != 1 else nums_output
        status_list = await self._create_status_list(nums_output, request)
        stream_stop_words_list = self._resolve_stream_stop_word_ids(generate_config)
        for status in status_list:
            status.stop_words_list = stream_stop_words_list
        index = 0
        resolved_thinking_mode = generate_config.thinking_mode
        if resolved_thinking_mode == ThinkingMode.ADAPTIVE:
            enable_think_mode = False
            initial_in_think_mode = False
        else:
            # Keep fixed enabled/disabled modes on the legacy renderer hooks.
            # Some reasoning renderers parse thinking before this base class.
            enable_think_mode = bool(self.in_think_mode(request))
            initial_in_think_mode = bool(self.should_process_think(request))
        think_status_list = [
            ThinkStatus(
                enable_think_mode=enable_think_mode,
                in_think_mode=initial_in_think_mode,
                think_buffer="",
                think_tokens=0,
                is_streaming=generate_config.is_streaming,
                thinking_mode=resolved_thinking_mode,
                begin_think_token_ids=list(generate_config.begin_think_token_ids),
                decision_made=resolved_thinking_mode != ThinkingMode.ADAPTIVE,
            )
            for _ in range(nums_output)
        ]
        try:
            async for outputs in output_generator:
                if index == 0:
                    yield await self._generate_first(nums_output)
                index += 1
                if len(outputs.generate_outputs) != nums_output:
                    raise Exception(
                        f"output num {len(outputs.generate_outputs)} != nums_output {nums_output}"
                    )
                delta_list: List[OutputDelta] = []
                for status, output in zip(status_list, outputs.generate_outputs):
                    delta = await self._update_single_status(
                        status,
                        output,
                        generate_config.max_new_tokens,
                        generate_config.stop_words_str,
                        stop_word_slice_list,
                        generate_config.is_streaming,
                    )
                    if delta.extra_outputs is None:
                        delta.extra_outputs = await self._generate_extra_outputs(
                            output, generate_config
                        )
                    delta_list.append(delta)
                stream_response = await self._generate_stream_response(
                    delta_list, think_status_list
                )
                if self._should_yield_stream_response(stream_response):
                    yield stream_response
                if self._check_all_finished(status_list):
                    trace_state = CURRENT_TRACE_STATE.get()
                    if trace_state is not None:
                        trace_state.mark_renderer_completed()
                    break
        finally:
            # `async for ... break` does not synchronously close an async
            # generator. Close the owned backend stream before the renderer
            # emits its final chunks so RPC spans cannot outlive the request.
            await output_generator.aclose()
        if index != 0:
            flush_response = await self._flush_buffer(
                status_list,
                generate_config.stop_words_str,
                generate_config.is_streaming,
                think_status_list,
            )
            if self._should_yield_stream_response(flush_response):
                yield flush_response
            final_response = await self._generate_final(
                status_list, request, think_status_list
            )
            if self._should_yield_stream_response(final_response, is_final=True):
                yield final_response

    def _create_empty_delta_sync(self, input_len: int, output_len: int, reuse_len: int):
        return OutputDelta(
            output_str="",
            logprobs=None,
            input_length=input_len,
            output_length=output_len,
            reuse_length=reuse_len,
        )

    def _generate_log_probs_sync(
        self,
        status: StreamStatusSync,
        all_probs: Optional[torch.Tensor],
        output_ids: Optional[torch.Tensor],
    ) -> Optional[ChatCompletionTokenLogprob]:
        if not status.request.logprobs:
            return None
        prob_return_num = 1 if status.request.top_logprobs is None else status.request.top_logprobs
        all_probs = all_probs
        output_id = output_ids
        if output_id == None:
            return None
        selected_id = output_id[-1].item()
        if all_probs == None:
            raise Exception(
                "all_probs is None when logprobs is true. There should be a internal bug."
            )
        all_probs = all_probs.squeeze()
        non_zero_size = all_probs.nonzero().shape[0]
        prob_return_num = min(prob_return_num, non_zero_size)
        # 使用 topk 提高计算效率，只计算需要的前 k 个值
        probs, tokens = all_probs.topk(
            prob_return_num, dim=-1, largest=True, sorted=True
        )
        log_values = probs.log()

        selected_token = self.tokenizer.decode([selected_id])
        chat_logprob = ChatCompletionTokenLogprob(
            token=selected_token,
            bytes=list(selected_token.encode("utf-8", errors="replace")),
            logprob=all_probs[output_id].log().item(),
            top_logprobs=[],
        )
        for i in range(prob_return_num):
            token = self.tokenizer.decode(tokens[i].item())
            chat_logprob.top_logprobs.append(
                TopLogprob(
                    token=token,
                    logprob=log_values[i].item(),
                    bytes=list(token.encode("utf-8", errors="replace")),
                )
            )

        logging.debug("chat_logprob: %s", chat_logprob.model_dump_json(indent=4))

        return chat_logprob

    def _update_single_status_sync(
        self,
        status: StreamStatusSync,
        input_len: int,  # output.aux_info
        output_len: int,  # output.aux_info
        reuse_len: int,  # output.aux_info
        all_probs: torch.Tensor,
        output_ids: torch.Tensor,
        max_new_tokens: int,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> OutputDelta:
        if status.finish_reason != None:
            return self._create_empty_delta_sync(input_len, output_len, reuse_len)
        status.update_output_sync(
            output_ids,
            input_len,
            functools.partial(self._check_finish_reason, max_new_tokens=max_new_tokens),
            self._remove_stop_word_ids,
        )
        self._record_truncated_user_stop_sequence(status)
        decoded_prev_token = self.tokenizer.decode(status.prev_token_id)
        decoded_string = self.tokenizer.decode(status.tokens_to_decode)
        # For some tokenizers (e.g. ChatGLM), decode a single token differs from decode a list of tokens.
        if is_streaming:
            if len(decoded_string) > 0 and "\ufffd" == decoded_string[-1]:
                return self._create_empty_delta_sync(input_len, output_len, reuse_len)
        else:
            while (len(decoded_string) > 0) and ("\ufffd" == decoded_string[-1]):
                decoded_string = decoded_string[:-1]
        status.delta_output_string = decoded_string[len(decoded_prev_token) :]

        # Process stop words: truncate complete stop words, detect partial stop words
        status.delta_output_string, should_buffer = self._process_stop_words(
            status.delta_output_string,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
            status,
        )

        if should_buffer:
            return self._create_empty_delta_sync(input_len, output_len, reuse_len)

        # Build delta output
        if len(status.delta_output_string) > 0:
            status.update_result()
            delta = OutputDelta(
                output_str=status.delta_output_string,
                logprobs=self._generate_log_probs_sync(status, all_probs, output_ids),
                input_length=input_len,
                output_length=output_len,
                reuse_length=reuse_len,
            )
            status.delta_output_string = ""
            return delta
        else:
            return self._create_empty_delta_sync(input_len, output_len, reuse_len)

    def _generate_first_sync(self, n: int):
        return StreamResponseObject(
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=DeltaMessage(
                        role=RoleEnum.assistant,
                        content="",
                    ),
                )
                for i in range(n)
            ]
        )

    def _generate_stream_response_sync(
        self, items: List[OutputDelta]
    ) -> StreamResponseObject:
        if len(items) == 0:
            raise Exception("output items length should not be 0")
        input_lengths = items[0].input_length
        output_lengths = sum([x.output_length for x in items])
        reuse_lengths = items[0].reuse_length
        return StreamResponseObject(
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=(
                        DeltaMessage(
                            content=item.output_str,
                        )
                        if isinstance(item.output_str, str)
                        else item.output_str
                    ),
                    logprobs=(
                        ChoiceLogprobs(
                            content=item.logprobs_list(),
                            refusal=None,
                        )
                        if item.logprobs != None
                        else None
                    ),
                )
                for i, item in enumerate(items)
            ],
            usage=UsageInfo(
                prompt_tokens=input_lengths,
                total_tokens=input_lengths + output_lengths,
                completion_tokens=output_lengths,
                prompt_tokens_details=_build_prompt_tokens_details(
                    reuse_lengths, items[0].multimodal_lengths
                ),
            ),
        )

    def _flush_buffer_sync(
        self,
        buffer_list: List[StreamStatusSync],
        input_len_list,
        output_len_list,
        reuse_len_list,
        all_probs_list,
        output_ids_list,
        stop_words_str: List[str],
        is_streaming: bool,
    ):
        output_items: List[OutputDelta] = []
        for buffer, input_len, output_len, reuse_len, all_probs, output_ids in zip(
            buffer_list,
            input_len_list,
            output_len_list,
            reuse_len_list,
            all_probs_list,
            output_ids_list,
        ):
            trunc_string = truncate_response_with_stop_words(
                buffer.delta_output_string, stop_words_str, is_streaming
            )
            if (
                len(trunc_string) < len(buffer.delta_output_string)
                and buffer.matched_stop_sequence is None
            ):
                buffer.matched_stop_sequence = self._match_user_stop_sequence(
                    buffer.request, buffer.delta_output_string, len(trunc_string)
                )
            output_items.append(
                OutputDelta(
                    trunc_string,
                    (
                        self._generate_log_probs_sync(buffer, all_probs, output_ids)
                        if trunc_string
                        else None
                    ),
                    input_len,
                    output_len,
                    reuse_len,
                )
            )
        return self._generate_stream_response_sync(output_items)

    def _generate_final_sync(
        self,
        buffer_list: List[StreamStatusSync],
        input_len_list,
        output_len_list,
        reuse_len_list,
        custom_output=None,
    ):
        input_token_length = 0
        output_token_length = 0
        reuse_length = 0
        aux_info = None
        for i, (buffer, input_len, output_len, reuse_len) in enumerate(
            zip(buffer_list, input_len_list, output_len_list, reuse_len_list)
        ):
            if buffer.finish_reason == None:
                logging.debug("output %s found no stop reason! use stop as default.", i)
                buffer.finish_reason = FinisheReason.stop
            if i == 0:
                input_token_length = input_len
                reuse_length = reuse_len
            output_token_length += output_len
        return StreamResponseObject(
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=DeltaMessage(
                        content="",
                    ),
                    finish_reason=buffer.finish_reason,
                    matched_stop_sequence=buffer.matched_stop_sequence,
                )
                for i, buffer in enumerate(buffer_list)
            ],
            usage=UsageInfo(
                prompt_tokens=input_token_length,
                total_tokens=input_token_length + output_token_length,
                completion_tokens=output_token_length,
                prompt_tokens_details=_build_prompt_tokens_details(
                    reuse_length,
                    aux_info.multimodal_lengths if aux_info is not None else None,
                ),
            ),
            aux_info=aux_info,
            extra_outputs=(
                ChatCompletionExtraOutputs(custom_output=custom_output.tolist())
                if custom_output is not None
                else None
            ),
        )

    def _create_status_list_sync(self, n: int, body: str) -> List[StreamStatusSync]:
        request = self.getRequest(body)
        return [StreamStatusSync(request) for _ in range(n)]

    def render_stream_response_first(self, n: int, debug_info: str):
        stream_response = self._generate_first_sync(n)
        chat_response = ChatCompletionStreamResponse(
            choices=stream_response.choices,
            usage=stream_response.usage,
            aux_info=stream_response.aux_info,
            debug_info=debug_info,
        )
        return chat_response.model_dump_json(exclude_none=True)

    def render_stream_response_refactor(
        self,
        status_list: StreamStatusSync,  # pass in from cpp
        input_len_list,  # output.aux_info
        output_len_list,  # output.aux_info
        reuse_len_list,  # output.aux_info
        all_probs_list,  # GenerateOutput
        output_ids_list,  # GenerateOutput
        max_new_tokens,  # GenerateConfig
        stop_words_str,  # GenerateConfig
        is_streaming,
    ):
        stop_word_slice_list = get_stop_word_slices(
            stop_words_str
        )  # move into cpp, then pass in
        delta_list: List[OutputDelta] = []
        for status, input_len, output_len, reuse_len, all_probs, output_ids in zip(
            status_list,
            input_len_list,
            output_len_list,
            reuse_len_list,  # AuxInfo
            all_probs_list,
            output_ids_list,  # GenerateOutput
        ):
            delta_list.append(
                self._update_single_status_sync(
                    status,
                    input_len,
                    output_len,
                    reuse_len,
                    all_probs,
                    output_ids,
                    max_new_tokens,
                    stop_words_str,
                    stop_word_slice_list,
                    is_streaming,
                )
            )
        stream_response = self._generate_stream_response_sync(delta_list)
        chat_response = ChatCompletionStreamResponse(
            choices=stream_response.choices,
            usage=stream_response.usage,
            aux_info=stream_response.aux_info,
        )
        return chat_response.model_dump_json(exclude_none=True)

    def render_stream_response_flush(
        self,
        status_list,
        input_len_list,
        output_len_list,
        reuse_len_list,
        all_probs_list,
        output_ids_list,
        stop_words_str,
        is_streaming,
    ):
        stream_response = self._flush_buffer_sync(
            status_list,
            input_len_list,
            output_len_list,
            reuse_len_list,
            all_probs_list,
            output_ids_list,
            stop_words_str,
            is_streaming,
        )
        chat_response = ChatCompletionStreamResponse(
            choices=stream_response.choices,
            usage=stream_response.usage,
            aux_info=stream_response.aux_info,
        )
        return chat_response.model_dump_json(exclude_none=True)

    def render_stream_response_final(
        self,
        status_list,
        input_len_list,
        output_len_list,
        reuse_len_list,
        custom_output=None,
    ):
        stream_response = self._generate_final_sync(
            status_list, input_len_list, output_len_list, reuse_len_list, custom_output
        )
        chat_response = ChatCompletionStreamResponse(
            choices=stream_response.choices,
            usage=stream_response.usage,
            aux_info=stream_response.aux_info,
            extra_outputs=stream_response.extra_outputs,
        )
        return chat_response.model_dump_json(exclude_none=True)

    def render_stream_response_first_blocking(self, n: int):
        stream_response = self._generate_first_sync(n)
        return stream_response

    def render_stream_response_blocking(
        self,
        status_list: StreamStatusSync,  # pass in from cpp
        input_len_list,  # output.aux_info
        output_len_list,  # output.aux_info
        reuse_len_list,  # output.aux_info
        all_probs_list,  # GenerateOutput
        output_ids_list,  # GenerateOutput
        max_new_tokens,  # GenerateConfig
        stop_words_str,  # GenerateConfig
        is_streaming,
    ):
        stop_word_slice_list = get_stop_word_slices(
            stop_words_str
        )  # move into cpp, then pass in
        delta_list: List[OutputDelta] = []
        for status, input_len, output_len, reuse_len, all_probs, output_ids in zip(
            status_list,
            input_len_list,
            output_len_list,
            reuse_len_list,  # AuxInfo
            all_probs_list,
            output_ids_list,  # GenerateOutput
        ):
            delta_list.append(
                self._update_single_status_sync(
                    status,
                    input_len,
                    output_len,
                    reuse_len,
                    all_probs,
                    output_ids,
                    max_new_tokens,
                    stop_words_str,
                    stop_word_slice_list,
                    is_streaming,
                )
            )
        stream_response = self._generate_stream_response_sync(delta_list)
        return stream_response

    def render_stream_response_flush_blocking(
        self,
        status_list,
        input_len_list,
        output_len_list,
        reuse_len_list,
        all_probs_list,
        output_ids_list,
        stop_words_str,
        is_streaming,
    ):
        stream_response = self._flush_buffer_sync(
            status_list,
            input_len_list,
            output_len_list,
            reuse_len_list,
            all_probs_list,
            output_ids_list,
            stop_words_str,
            is_streaming,
        )
        return stream_response

    def render_stream_response_final_blocking(
        self,
        status_list,
        input_len_list,
        output_len_list,
        reuse_len_list,
        custom_output=None,
    ):
        stream_response = self._generate_final_sync(
            status_list, input_len_list, output_len_list, reuse_len_list, custom_output
        )
        return stream_response

    def collect_complete_response(self, choice_generator):
        all_choices = []
        usage = None
        aux_info = None
        extra_outputs = None

        def split_think_tag(text: Optional[str]):
            if text is None:
                return None, None
            text_results = text.split(self.think_end_tag, 1)
            reasoning_content = text_results[0] if len(text_results) == 2 else None
            content = text_results[1] if len(text_results) == 2 else text
            return content, reasoning_content

        for response in choice_generator:

            if len(response.choices) != len(all_choices):
                if all_choices == []:
                    for i, choice in enumerate(response.choices):
                        content, reasoning_content = split_think_tag(
                            choice.delta.content
                        )
                        all_choices.append(
                            ChatCompletionResponseChoice(
                                index=i,
                                message=ChatMessage(
                                    role=choice.delta.role or RoleEnum.assistant,
                                    content=content or None,
                                    reasoning_content=reasoning_content or None,
                                    function_call=choice.delta.function_call or None,
                                ),
                                finish_reason=choice.finish_reason,
                                logprobs=choice.logprobs,
                            )
                        )
                else:
                    raise ValueError(
                        f"response.choices has different length! "
                        f"[{response.choices}] vs [{all_choices}]."
                    )
            else:
                for i in range(len(all_choices)):
                    if all_choices[i].message.content == None:
                        all_choices[i].message.content = (
                            response.choices[i].delta.content or None
                        )
                    else:
                        all_choices[i].message.content += (
                            response.choices[i].delta.content or ""
                        )
                    content, reasoning_content = split_think_tag(
                        all_choices[i].message.content
                    )
                    all_choices[i].message.content = content
                    all_choices[i].message.reasoning_content = reasoning_content
                    all_choices[i].message.role = (
                        response.choices[i].delta.role or all_choices[i].message.role
                    )
                    all_choices[i].message.function_call = (
                        response.choices[i].delta.function_call
                        or all_choices[i].message.function_call
                    )
                    all_choices[i].finish_reason = (
                        response.choices[i].finish_reason
                        or all_choices[i].finish_reason
                    )
                    if all_choices[i].logprobs != None:
                        if response.choices[i].logprobs != None:
                            all_choices[i].logprobs.content += response.choices[
                                i
                            ].logprobs.content
                    else:
                        all_choices[i].logprobs = response.choices[i].logprobs
            usage = response.usage or usage
            aux_info = response.aux_info or aux_info
            extra_outputs = response.extra_outputs or extra_outputs

        if usage == None:
            logging.warning("No usage returned from stream response. use empty value.")
            usage = UsageInfo(prompt_tokens=0, total_tokens=0, completion_tokens=0)
        chat_response = ChatCompletionResponse(
            choices=all_choices,
            usage=usage,
            aux_info=aux_info,
            extra_outputs=extra_outputs,
            model="AsyncModel",
        )
        return chat_response.model_dump_json(exclude_none=True)

    def _check_finish_reason(
        self, token_ids: List[int], input_token_length: int, max_new_tokens: int = -1, stop_words_list: Optional[List[List[int]]] = None
    ) -> Optional[FinisheReason]:
        stop_word_ids_list_all = self.get_all_extra_stop_word_ids_list() + self.stop_words_id_list if stop_words_list is None else stop_words_list
        if max_new_tokens > 0 and len(token_ids) >= max_new_tokens:
            return FinisheReason.length
        if len(token_ids) + input_token_length >= self.max_seq_len:
            return FinisheReason.length
        if token_ids and token_ids[-1] == self.eos_token_id:
            return FinisheReason.stop
        for stop_word_ids in stop_word_ids_list_all:
            if (len(token_ids) >= len(stop_word_ids)) and (
                token_ids[-len(stop_word_ids) :] == stop_word_ids
            ):
                return FinisheReason.stop
        return None

    def _remove_stop_word_ids(
        self, output_ids: List[int], delta_output_ids: List[int], stop_words_list: Optional[List[List[int]]] = None
    ) -> List[int]:
        """
        Truncate token sequence at FIRST occurrence of stop word (eos or stop_word_ids).

        This is the first phase of stop word processing, operating at the token level.
        It handles cases where stop words appear as token sequences, especially important
        for speculative sampling (MTP) where multiple tokens are generated at once.

        Args:
            output_ids: Complete output token sequence to truncate
            delta_output_ids: New tokens in this chunk (unused in current implementation)

        Returns:
            Truncated output_ids list, with everything from first stop word removed

        Behavior:
            1. Check for eos_token_id anywhere in sequence, truncate at first occurrence
            2. Check for stop_word_ids sequences, truncate at first occurrence
            3. If multiple stop words found, truncate at the earliest position

        Why this is needed:
            - In speculative sampling, multiple tokens may be generated at once
            - Stop word could appear anywhere in the multi-token chunk, not just at end
            - Example: tokens [A, B, STOP, C, D] should truncate to [A, B]

        Note:
            String-level truncation is still needed after this (see _process_stop_words)
            because stop words may span multiple tokens or appear mid-token.
        """
        stop_word_ids_list_all = self.get_all_extra_stop_word_ids_list() + self.stop_words_id_list if stop_words_list is None else stop_words_list

        # Find earliest position of any stop token (EOS or stop word sequence)
        min_stop_pos = len(output_ids)

        # Check for eos token position
        if self.eos_token_id in output_ids:
            eos_pos = output_ids.index(self.eos_token_id)
            min_stop_pos = min(min_stop_pos, eos_pos)

        # Check for stop word sequences - find first occurrence of each
        for stop_word_ids in stop_word_ids_list_all:
            if not stop_word_ids:
                continue
            stop_len = len(stop_word_ids)
            # Scan through output_ids to find first occurrence
            for i in range(len(output_ids) - stop_len + 1):
                if output_ids[i : i + stop_len] == stop_word_ids:
                    min_stop_pos = min(min_stop_pos, i)
                    break

        # Truncate at earliest stop position found
        if min_stop_pos < len(output_ids):
            output_ids = output_ids[:min_stop_pos]

        return output_ids
