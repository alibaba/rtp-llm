import asyncio
import copy
import logging
import queue
import threading
from contextlib import aclosing
from dataclasses import asdict
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.frontend.recommendation_parser import parse_and_fill_banned_combo
from rtp_llm.frontend.tokenizer_factory.tokenizer_utils import (
    DecodingState,
    IncrementDecodingUtils,
)
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.metrics import GaugeMetrics, kmonitor
from rtp_llm.multimodal.multimodal_util import MMUrlType
from rtp_llm.ops import (
    MMPreprocessConfig,
    MultimodalInput,
    SpecialTokens,
    SpeculativeExecutionConfig,
    VitSeparation,
)
from rtp_llm.server.backend_rpc_server_visitor import (
    BackendRPCServerVisitor,
    get_role_names,
)
from rtp_llm.server.request_headers import normalize_request_headers
from rtp_llm.utils.base_model_datatypes import (
    BatchedTerminalOutputs,
    FrontendMetricFrame,
    GenerateInput,
    GenerateOutput,
    GenerateOutputs,
    GenerateResponse,
)
from rtp_llm.utils.time_util import current_time_ms
from rtp_llm.utils.util import AtomicCounter
from rtp_llm.utils.word_util import (
    batch_remove_padding_eos,
    get_stop_word_slices,
    match_stop_words,
    remove_padding_eos_with_numpy,
    truncate_response_with_stop_words,
    truncate_token_with_stop_word_id,
)

request_counter = AtomicCounter()


class Pipeline(object):
    def __init__(
        self,
        special_tokens: SpecialTokens,  # SpecialTokens from ModelConfig
        pd_sep_config,  # PDSepConfig from ops
        addresses: list[str],  # RPC addresses for data parallel communication
        max_seq_len: int,  # max_seq_len_ from ModelConfig
        seq_size_per_block: int,  # seq_size_per_block_ from ModelConfig
        tokenizer: Optional[BaseTokenizer],
        sp_config: Optional[SpeculativeExecutionConfig] = None,
        mm_related_params: Optional[
            Any
        ] = None,  # mm_related_params from ModelConfig (optional)
        grpc_config: Optional[Any] = None,  # grpc_config from PyEnvConfigs (optional)
        vit_separation: Optional[VitSeparation] = None,  # Optional VitSeparation
        mm_model_config: Optional[Any] = None,  # mm_model_config from ModelConfig
        server_config=None,
        master_config=None,
        parallelism_config=None,
        prefill_cp_config=None,
    ):
        local_address = getattr(server_config, "local_beam_metric_rpc_address", None)
        self._shares_beam_metric_backend = bool(local_address and addresses == [local_address])
        self.pd_sep_config = pd_sep_config
        self.tokenizer = tokenizer
        self._special_tokens: SpecialTokens = special_tokens
        self._mm_token: str = ""
        if mm_related_params:
            self._mm_token = mm_related_params.special_tokens.get(
                "default_mm_token", ""
            )

        self.backend_rpc_server_visitor = BackendRPCServerVisitor(
            max_seq_len=max_seq_len,
            seq_size_per_block=seq_size_per_block,
            pd_sep_config=pd_sep_config,
            addresses=addresses,
            sp_config=sp_config,
            grpc_config=grpc_config,
            vit_separation=vit_separation,
            mm_model_config=mm_model_config,
            server_config=server_config,
            master_config=master_config,
            parallelism_config=parallelism_config,
            prefill_cp_config=prefill_cp_config,
        )

    async def close(self) -> None:
        await self.backend_rpc_server_visitor.close()

    def encode(self, prompt: str):
        assert self.tokenizer is not None
        return self.tokenizer.encode(prompt)

    def decode(self, token_id: int):
        assert self.tokenizer is not None
        return self.tokenizer.decode([token_id])

    @staticmethod
    def create_generate_config(
        generate_config: Union[GenerateConfig, Dict[str, Any]],
        vocab_size: int,
        special_tokens: Any,
        tokenizer: BaseTokenizer,
        generate_env_config,
        **kwargs: Any,
    ) -> GenerateConfig:
        if isinstance(generate_config, dict):
            config = GenerateConfig.create_generate_config(generate_config, **kwargs)
        else:
            # 认为是从frontend_worker传递进来的，不需要再处理一遍
            config = generate_config
        config.add_special_tokens(special_tokens)
        config.convert_select_tokens(vocab_size, tokenizer)
        config.add_thinking_params(tokenizer, generate_env_config)
        config.add_stop_ids_from_str(tokenizer)
        return config

    def __call__(
        self, prompt: str, urls: Optional[List[str]] = None, **kwargs: Any
    ) -> Iterator[GenerateResponse]:
        # if not multimodal model, just pass [[]] * len(prompt)
        return self.pipeline(prompt, urls=urls, **kwargs)

    def pipeline(
        self,
        prompt: str,
        request_id: int = None,
        urls: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Iterator[GenerateResponse]:

        q = queue.Queue()

        async def generator():
            res = None
            try:
                res = self.pipeline_async(prompt, request_id, urls, **kwargs)
                async for x in res:
                    q.put(x)
                q.put(None)
            except Exception as e:
                q.put(e)
            finally:
                # if pipline break, should call aclose() to remove async_generator task from loop
                if res is not None:
                    res.aclose()

        def start_loop():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(generator())

        backgroud_thread = threading.Thread(target=start_loop)
        backgroud_thread.start()
        try:
            while True:
                try:
                    r = q.get(timeout=0.01)
                    if r is None:
                        break
                    if isinstance(r, Exception):
                        raise r
                    yield r
                except queue.Empty:
                    continue
        finally:
            backgroud_thread.join()

    @torch.inference_mode()
    def pipeline_async(  # type: ignore
        self,
        prompt: str,
        request_id: int = None,
        urls: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[GenerateResponse, None]:
        begin_time = current_time_ms()

        if request_id == None:
            request_id = request_counter.increment()

        request_headers = normalize_request_headers(kwargs.pop("headers", None))
        generate_config_json = kwargs.pop("generate_config", {})
        generate_config = self.create_generate_config(
            generate_config_json,
            len(self.tokenizer),
            self._special_tokens,
            self.tokenizer,
            **kwargs,
        )
        mm_inputs = (
            [
                MultimodalInput(
                    url,
                    MMUrlType.DEFAULT,
                    torch.empty(0),
                    MMPreprocessConfig(),
                )
                for url in urls
            ]
            if urls is not None
            else []
        )

        if len(prompt) == 0:
            raise FtRuntimeException(
                ExceptionType.EMPTY_PROMPT_ERROR,
                "prompt should have at least one token!",
            )
        if type(prompt) is not str:
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                "expect string prompt, actual: " + str(prompt),
            )
        # 生成式推荐：由开关控制，默认关闭、对非推荐场景零侵入。
        # 在 tokenizer.encode(prompt) 之前解析及填充 banned_combo_token_ids，
        # 避免重复编码 prompt。
        parse_and_fill_banned_combo(prompt, generate_config, self.tokenizer)
        token_ids = self.tokenizer.encode(prompt)

        # Prompt scoring constraints (max_new_tokens=1, non-streaming, no reuse/PD-sep) are
        # already enforced by validate() → enforce_prompt_scoring_constraints() during config creation.
        if generate_config.return_prompt_logits:
            if mm_inputs:
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    "prompt scoring does not support multimodal inputs",
                )
            prompt_len = len(token_ids)
            start = (
                generate_config.prompt_logits_start
                if generate_config.prompt_logits_start >= 0
                else 0
            )
            end = (
                generate_config.prompt_logits_end
                if generate_config.prompt_logits_end >= 0
                else prompt_len
            )
            # start >= prompt_len is a hard error (no valid data to return).
            # end > prompt_len is silently clamped (common "take until end" intent).
            if start >= prompt_len:
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    f"prompt_logits_start ({start}) >= prompt length ({prompt_len})",
                )
            if end > prompt_len:
                logging.debug(
                    f"prompt_logits_end ({end}) > prompt_len ({prompt_len}), clamped to {prompt_len}"
                )
                generate_config.prompt_logits_end = prompt_len

        if generate_config.sp_advice_prompt != "":
            generate_config.sp_advice_prompt_token_ids = self.tokenizer.encode(
                generate_config.sp_advice_prompt
            )

        kmonitor.report(
            GaugeMetrics.PRE_PIPELINE_RT_METRIC, current_time_ms() - begin_time
        )
        kmonitor.report(GaugeMetrics.NUM_BEAMS_METRIC, generate_config.max_num_beams())
        kmonitor.report(GaugeMetrics.INPUT_TOKEN_SIZE_METRIC, len(token_ids))
        return self.generate_stream(
            request_id,
            token_ids,
            mm_inputs,
            generate_config,
            headers=request_headers,
            **kwargs,
        )

    @staticmethod
    def process_stop_id(
        generate_config: GenerateConfig,
        generate_output: GenerateOutput,
        tokens,
        stop_word_ids: List[List[int]],
        stop_word_id_slices: List[List[int]],
    ):
        if not generate_config.print_stop_words:
            if not generate_output.finished:
                tokens = truncate_token_with_stop_word_id(tokens, stop_word_id_slices)
            else:
                tokens = truncate_token_with_stop_word_id(tokens, stop_word_ids)
        return tokens

    @staticmethod
    def process_stop_str(
        generate_config: GenerateConfig,
        generate_output: GenerateOutput,
        text: str,
        all_text: str,
        stop_word_str_list: List[str],
        stop_word_str_slices: List[str],
        token_buffer: str,
        **kwargs: Any,
    ):
        if generate_config.return_incremental:
            text = token_buffer + text

        if stop_word_str_list:
            stop_idx, stop_len = match_stop_words(text, stop_word_str_list)
            if stop_idx != -1:
                if not generate_config.print_stop_words:
                    text = text[:stop_idx]
                else:
                    text = text[: stop_idx + stop_len]
                token_buffer = ""
                generate_output.finished = True

        if generate_output.finished:
            return text, token_buffer

        if generate_config.return_incremental or not generate_config.print_stop_words:
            trunc_text = truncate_response_with_stop_words(
                text, stop_word_str_slices, generate_config.is_streaming, True
            )
            if generate_config.return_incremental:
                token_buffer = text[len(trunc_text) :]
            text = trunc_text

        return text, token_buffer

    def decode_non_incremental_tokens(
        self,
        generate_config: GenerateConfig,
        generate_outputs: GenerateOutputs,
        stop_word_str_list: List[str],
        stop_word_str_slices: List[str],
        stop_word_ids: List[int],
        stop_word_id_slices: List[int],
        ouput_tokens_list: List[torch.Tensor],
        **kwargs: Any,
    ) -> Tuple[List[str], List[int]]:
        tokens_lists_for_decode_input = []
        output_lens = []
        token_lists_to_decode = []
        outputs = generate_outputs.generate_outputs
        batched = isinstance(outputs, BatchedTerminalOutputs)
        terminal_output = GenerateOutput(finished=True) if batched else None
        if generate_config.has_num_beams():
            all_output_ids = (
                outputs.output_ids[:, 0, :]
                if batched
                else torch.cat([go.output_ids for go in outputs], dim=0)
            )
            all_output_ids_np = all_output_ids.cpu().numpy()
            if batched:
                # Convert the matrix once instead of allocating a NumPy view
                # per beam before converting each view to a Python list.
                tokens_lists_for_decode_input = all_output_ids_np.tolist()
                if not generate_config.ignore_eos and all_output_ids_np.shape[1]:
                    eos_mask = all_output_ids_np == self._special_tokens.eos_token_id
                    for i in eos_mask.any(axis=1).nonzero()[0]:
                        del tokens_lists_for_decode_input[i][eos_mask[i].argmax() :]
            elif not generate_config.ignore_eos:
                processed_tokens_np_list = batch_remove_padding_eos(
                    all_output_ids_np, self._special_tokens.eos_token_id
                )
                tokens_lists_for_decode_input = [
                    tokens.tolist() for tokens in processed_tokens_np_list
                ]
            else:
                tokens_lists_for_decode_input = all_output_ids_np.tolist()
        else:
            if len(ouput_tokens_list) == 0:
                ouput_tokens_list = [
                    torch.empty(0, dtype=torch.int32)
                    for _ in range(len(generate_outputs.generate_outputs))
                ]
            for i, generate_output in enumerate(generate_outputs.generate_outputs):
                if len(ouput_tokens_list[i]) == 0:
                    ouput_tokens_list[i] = generate_output.output_ids
                else:
                    ouput_tokens_list[i] = torch.cat(
                        (ouput_tokens_list[i], generate_output.output_ids), dim=1
                    )
                    generate_output.output_ids = ouput_tokens_list[i]
                tokens = generate_output.output_ids.cpu().numpy().flatten()
                if not generate_config.ignore_eos:
                    tokens = remove_padding_eos_with_numpy(
                        tokens, self._special_tokens.eos_token_id
                    )
                else:
                    tokens = tokens.reshape(-1)
                tokens_lists_for_decode_input.append(tokens.tolist())
        for i in range(len(outputs)):
            generate_output = terminal_output if batched else outputs[i]
            tokens_list = tokens_lists_for_decode_input[i]
            output_lens.append(len(tokens_list))
            processed_tokens = Pipeline.process_stop_id(
                generate_config,
                generate_output,
                tokens_list,
                stop_word_ids,
                stop_word_id_slices,
            )
            token_lists_to_decode.append(processed_tokens)

        decoded_batch = self.tokenizer.batch_decode(
            token_lists_to_decode,
            skip_special_tokens=generate_config.skip_special_tokens,
            **kwargs,
        )
        newly_decoded_texts = [text.rstrip("\ufffd") for text in decoded_batch]
        all_texts = newly_decoded_texts

        final_texts = []
        for i in range(len(all_texts)):
            processed_text, _ = Pipeline.process_stop_str(
                generate_config,
                terminal_output if batched else outputs[i],
                newly_decoded_texts[i],
                all_texts[i],
                stop_word_str_list,
                stop_word_str_slices,
                "",
                **kwargs,
            )

            if generate_config.out_prefix:
                processed_text = generate_config.out_prefix + processed_text

            final_texts.append(processed_text)

        return (final_texts, output_lens, ouput_tokens_list)

    def decode_incremental_tokens(
        self,
        generate_config: GenerateConfig,
        generate_outputs: GenerateOutputs,
        stop_word_str_list: List[str],
        stop_word_str_slices: List[str],
        stop_word_ids: List[int],
        stop_word_id_slices: List[int],
        decoding_states: List[DecodingState],
        token_buffers: List[str],
        ouput_tokens_list: List[torch.Tensor],
        **kwargs: Any,
    ) -> Tuple[List[str], List[int]]:
        """处理增量解码的逻辑。"""
        num_outputs = len(generate_outputs.generate_outputs)
        if len(token_buffers) == 0:
            token_buffers = [""] * num_outputs

        if len(decoding_states) == 0:
            decoding_states = [DecodingState() for _ in range(num_outputs)]

        if len(ouput_tokens_list) == 0:
            ouput_tokens_list = [
                torch.empty(0, dtype=torch.int32) for _ in range(num_outputs)
            ]

        newly_decoded_texts = []
        all_texts = []
        output_lens = []
        ignore_eos = generate_config.ignore_eos
        for i, generate_output in enumerate(generate_outputs.generate_outputs):
            ouput_tokens_list[i] = torch.cat(
                (ouput_tokens_list[i], generate_output.output_ids), dim=1
            )
            full_tokens_tensor = ouput_tokens_list[i]
            tokens_np = full_tokens_tensor.cpu().numpy().flatten()
            if not ignore_eos:
                tokens_list = remove_padding_eos_with_numpy(
                    tokens_np, self._special_tokens.eos_token_id
                ).tolist()
            else:
                tokens_list = tokens_np.tolist()

            output_lens.append(len(tokens_list))

            processed_tokens = Pipeline.process_stop_id(
                generate_config,
                generate_output,
                tokens_list,
                stop_word_ids,
                stop_word_id_slices,
            )
            new_text = IncrementDecodingUtils.detokenize_incrementally(
                self.tokenizer, processed_tokens, decoding_states[i]
            )
            decoding_states[i].all_text += new_text

            text_to_return = (
                new_text
                if generate_config.return_incremental
                else decoding_states[i].all_text
            )
            newly_decoded_texts.append(text_to_return)
            all_texts.append(decoding_states[i].all_text)

        final_texts = []
        for i in range(len(all_texts)):
            processed_text, token_buffers[i] = Pipeline.process_stop_str(
                generate_config,
                generate_outputs.generate_outputs[i],
                newly_decoded_texts[i],
                all_texts[i],
                stop_word_str_list,
                stop_word_str_slices,
                token_buffers[i],
                **kwargs,
            )

            if generate_config.out_prefix:
                processed_text = generate_config.out_prefix + processed_text

            final_texts.append(processed_text)

        return (
            final_texts,
            output_lens,
            decoding_states,
            token_buffers,
            ouput_tokens_list,
        )

    @torch.inference_mode()
    async def generate_stream(
        self,
        request_id: int,
        token_ids: List[int],
        mm_inputs: List[MultimodalInput],
        generate_config: GenerateConfig,
        **kwargs: Any,
    ) -> AsyncGenerator[GenerateResponse, None]:
        token_type_ids = []
        request_headers = normalize_request_headers(kwargs.pop("headers", None))
        frontend_metric_observer: Optional[Callable[[Any], None]] = kwargs.pop(
            "frontend_metric_observer", None
        )
        frontend_metric_unit_id = int(kwargs.pop("frontend_metric_unit_id", 0))
        frontend_metric_side_channel = frontend_metric_observer is not None

        # Preserve the public streaming/retry contract while asking the backend
        # for private counter frames used by the frontend TPS accumulator.
        backend_generate_config = generate_config
        compact_beam_metrics = kwargs.pop("_compact_http_beam_metrics", False)
        if frontend_metric_side_channel:
            backend_generate_config = generate_config.model_copy(
                update={"frontend_metric_streaming": True, "aux_info": not compact_beam_metrics},
                deep=True,
            )
        context_batch_size = (
            1
            if generate_config.has_num_beams()
            else max(generate_config.num_return_sequences, 1)
        )

        prepared = kwargs.pop("v41_inputs", None)
        if prepared is not None:
            if mm_inputs:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    "typed V4.1 inputs cannot be combined with generic images",
                )
            token_ids = list(prepared.token_ids)
        token_ids = torch.tensor(token_ids, dtype=torch.int)

        raw_metric_observer = None
        if frontend_metric_observer is not None:

            def raw_metric_observer(output: GenerateOutputs, attempt: int) -> None:
                frontend_metric_observer(
                    FrontendMetricFrame.from_output(
                        output,
                        attempt=attempt,
                        context_batch_size=context_batch_size,
                        unit_id=frontend_metric_unit_id,
                    )
                )

        input = GenerateInput(
            request_id=request_id,
            token_ids=token_ids,
            mm_inputs=mm_inputs,
            generate_config=backend_generate_config,
            tokenizer=self.tokenizer,
            token_type_ids=token_type_ids,
            v41_inputs=prepared,
            group_size=kwargs.get("group_size", 1),
            group_id=kwargs.get("group_id", -1),
            headers=request_headers,
            frontend_metric_tags=dict(kwargs.get("frontend_metric_tags", {})),
            frontend_metric_observer=raw_metric_observer,
        )

        stop_word_strs = generate_config.stop_words_str
        stop_word_str_slices = get_stop_word_slices(stop_word_strs)
        stop_word_ids = generate_config.stop_words_list
        stop_word_id_slices = get_stop_word_slices(stop_word_ids)

        decoding_states: List[DecodingState] = []
        ouput_tokens_list: List[torch.Tensor] = []
        token_buffers: List[str] = []
        generate_outputs_cache = GenerateOutputs()

        async def backend_stream():
            stream = None
            try:
                stream: AsyncGenerator[GenerateOutputs, None] = (
                    await self.backend_rpc_server_visitor.enqueue(input)
                )
                async for generate_outputs in stream:
                    yield generate_outputs
            except BaseException as e:
                aux_info = None
                if generate_outputs_cache.generate_outputs:
                    aux_info = generate_outputs_cache.generate_outputs[0].aux_info
                aux_info_dict = asdict(aux_info) if aux_info is not None else {}
                aux_info_dict.setdefault("input_len", input.prompt_length)
                aux_info_dict.setdefault("output_len", 0)
                aux_info_dict.setdefault("step_output_len", 0)
                aux_info_dict.setdefault("reuse_len", 0)
                role_addrs = input.generate_config.role_addrs or []
                if role_addrs:
                    aux_info_dict["role_addrs"] = [
                        role_addr.model_dump(mode="json") for role_addr in role_addrs
                    ]
                    roles = get_role_names(role_addrs)
                    aux_info_dict.setdefault(
                        "pd_sep", {"PREFILL", "DECODE"}.issubset(roles)
                    )
                e.aux_info = aux_info_dict
                raise
            finally:
                close = getattr(stream, "aclose", None)
                if callable(close):
                    await close()

        # TODO(xinfei.sxf) add batch and stop test
        async with aclosing(backend_stream()) as stream:
            async for generate_outputs in stream:
                if not generate_outputs_cache.generate_outputs:
                    generate_outputs_cache.generate_outputs = (
                        generate_outputs.generate_outputs
                    )
                else:
                    generate_outputs_cache.generate_outputs = [
                        out if out.finished else generate_outputs.generate_outputs[i]
                        for i, out in enumerate(generate_outputs_cache.generate_outputs)
                    ]
                assert len(generate_outputs_cache.generate_outputs) == len(
                    generate_outputs.generate_outputs
                )
                begin_time = current_time_ms()
                is_incremental = (
                    not generate_config.has_num_beams() and generate_config.is_streaming
                )
                if is_incremental:
                    (
                        generate_texts,
                        output_lens,
                        decoding_states,
                        token_buffers,
                        ouput_tokens_list,
                    ) = self.decode_incremental_tokens(
                        generate_config,
                        generate_outputs_cache,
                        stop_word_strs,
                        stop_word_str_slices,
                        stop_word_ids,
                        stop_word_id_slices,
                        decoding_states,
                        token_buffers,
                        ouput_tokens_list,
                        **kwargs,
                    )
                else:
                    (
                        generate_texts,
                        output_lens,
                        ouput_tokens_list,
                    ) = self.decode_non_incremental_tokens(
                        generate_config,
                        generate_outputs_cache,
                        stop_word_strs,
                        stop_word_str_slices,
                        stop_word_ids,
                        stop_word_id_slices,
                        ouput_tokens_list,
                        **kwargs,
                    )

                kmonitor.report(
                    GaugeMetrics.POST_PIPELINE_RT_METRIC, current_time_ms() - begin_time
                )

                yield GenerateResponse(
                    generate_outputs=generate_outputs_cache,
                    generate_texts=generate_texts,
                )
                rows = generate_outputs_cache.generate_outputs
                beam = generate_outputs.frontend_beam_metrics if compact_beam_metrics else None
                if (generate_config.aux_info or beam is not None) and (
                    isinstance(rows, BatchedTerminalOutputs) or all(row.finished for row in rows)
                ):
                    iter_count = beam.iter_count if beam is not None else rows[0].aux_info.iter_count
                    kmonitor.report(GaugeMetrics.FT_ITERATE_COUNT_METRIC, iter_count)
                    if output_lens:
                        mean_length = sum(output_lens) / len(output_lens)
                        if len(output_lens) != len(rows) and not generate_config.ignore_eos:
                            # The formatter may decode only the best beam; this metric
                            # still counts tokens before the first EOS across all beams.
                            ids = (rows.output_ids if isinstance(rows, BatchedTerminalOutputs)
                                   else torch.cat([row.output_ids for row in rows]))
                            mean_length = ids.ne(self._special_tokens.eos_token_id).cumprod(-1).sum().item() / len(rows)
                        kmonitor.report(GaugeMetrics.OUTPUT_TOKEN_SIZE_METRIC, mean_length)
                    break

    @torch.inference_mode()
    async def batch_infer(
        self,
        prompts: List[str],
        base_request_id: int,
        generate_config_json: dict,
        generate_env_config=None,
        request_ids: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> List[Union[GenerateResponse, FtRuntimeException]]:
        frontend_metric_observer = kwargs.pop("frontend_metric_observer", None)
        frontend_metric_tags = dict(kwargs.pop("frontend_metric_tags", None) or {})
        generate_config = self.create_generate_config(
            generate_config_json,
            len(self.tokenizer),
            self._special_tokens,
            self.tokenizer,
            generate_env_config=generate_env_config,
            **kwargs,
        )
        generate_config.is_streaming = False
        if frontend_metric_observer is not None:
            generate_config = generate_config.model_copy(
                update={"frontend_metric_streaming": True}
            )
        context_batch_size = (
            1
            if generate_config.has_num_beams()
            else max(generate_config.num_return_sequences, 1)
        )

        inputs = []
        for i, prompt in enumerate(prompts):
            if len(prompt) == 0:
                raise FtRuntimeException(
                    ExceptionType.EMPTY_PROMPT_ERROR,
                    "prompt should have at least one token!",
                )
            token_ids = self.tokenizer.encode(prompt)

            if generate_config.return_prompt_logits:
                prompt_len = len(token_ids)
                start = (
                    generate_config.prompt_logits_start
                    if generate_config.prompt_logits_start >= 0
                    else 0
                )
                if start >= prompt_len:
                    raise FtRuntimeException(
                        ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                        f"prompt_logits_start ({start}) >= prompt length ({prompt_len}) at batch index {i}",
                    )

            if generate_config.sp_advice_prompt != "":
                generate_config.sp_advice_prompt_token_ids = self.tokenizer.encode(
                    generate_config.sp_advice_prompt
                )

            input_tensor = torch.tensor(token_ids, dtype=torch.int)
            raw_metric_observer = None
            if frontend_metric_observer is not None:

                def raw_metric_observer(output, attempt, unit_id=i):
                    frontend_metric_observer(
                        FrontendMetricFrame.from_output(
                            output,
                            attempt=attempt,
                            context_batch_size=context_batch_size,
                            unit_id=unit_id,
                        )
                    )

            # Shallow copy is enough: GenerateConfig is treated as immutable from here on,
            # and at the RPC layer it is converted to a per-request protobuf so any brief
            # list aliasing across siblings is dropped before it reaches the engine.
            gen_input = GenerateInput(
                request_id=(
                    request_ids[i] if request_ids is not None else base_request_id + i
                ),
                token_ids=input_tensor,
                mm_inputs=[],
                generate_config=copy.copy(generate_config),
                tokenizer=self.tokenizer,
                frontend_metric_tags=frontend_metric_tags,
                frontend_metric_observer=raw_metric_observer,
            )
            inputs.append(gen_input)

        batch_outputs = await self.backend_rpc_server_visitor.batch_enqueue(inputs)

        stop_word_strs = generate_config.stop_words_str
        stop_word_str_slices = get_stop_word_slices(stop_word_strs)
        stop_word_ids = generate_config.stop_words_list
        stop_word_id_slices = get_stop_word_slices(stop_word_ids)

        responses = []
        for outputs in batch_outputs:
            if isinstance(outputs, FtRuntimeException):
                responses.append(outputs)
                continue
            (
                generate_texts,
                output_lens,
                _,
            ) = self.decode_non_incremental_tokens(
                generate_config,
                outputs,
                stop_word_strs,
                stop_word_str_slices,
                stop_word_ids,
                stop_word_id_slices,
                [],
            )
            responses.append(
                GenerateResponse(
                    generate_outputs=outputs,
                    generate_texts=generate_texts,
                )
            )
        return responses
