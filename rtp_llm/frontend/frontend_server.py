import asyncio
import inspect
import json
import logging
import threading
import time
from contextlib import aclosing
from contextvars import ContextVar
from typing import (
    Any,
    Awaitable,
    Callable,
    Coroutine,
    Dict,
    List,
    Optional,
    TypeVar,
    Union,
)

import anyio
from fastapi import Request
from fastapi import Request as RawRequest
from fastapi.responses import ORJSONResponse, StreamingResponse
from pydantic import BaseModel

from rtp_llm.access_logger.access_logger import AccessLogger
from rtp_llm.anthropic.api_datatype import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicMessagesRequest,
)
from rtp_llm.anthropic.errors import exception_to_anthropic_http
from rtp_llm.anthropic.translator import (
    AnthropicStreamTranslator,
    anthropic_stream_error_event,
    translate_anthropic_request,
    translate_openai_response,
)
from rtp_llm.config.exceptions import (
    ExceptionCategory,
    ExceptionType,
    FtRuntimeException,
)
from rtp_llm.config.log_config import get_log_path
from rtp_llm.config.model_config import (
    update_stop_words_from_env,
    update_tokenizer_special_tokens,
)
from rtp_llm.frontend.frontend_request_metrics import (
    FrontendRequestMetrics,
    FrontendRequestMetricState,
)
from rtp_llm.frontend.frontend_worker import FrontendWorker, TokenizerEncodeResponse
from rtp_llm.frontend.request_id_generator import generate_request_id
from rtp_llm.metrics import (
    QOS_PRIORITY_HEADER,
    AccMetrics,
    GaugeMetrics,
    kmonitor,
    qos_priority_tag,
)
from rtp_llm.model_factory import ModelFactory
from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.ops import SpecialTokens, TaskType
from rtp_llm.server.misc import format_client_exception, format_exception
from rtp_llm.server.request_headers import (
    extract_correlation_request_id,
    extract_request_headers,
)
from rtp_llm.structure.request_constants import request_id_field_name
from rtp_llm.telemetry import CURRENT_TRACE_STATE
from rtp_llm.telemetry import attributes as trace_attrs
from rtp_llm.telemetry import record_response_attributes, start_server_span
from rtp_llm.utils.complete_response_async_generator import (
    CompleteResponseAsyncGenerator,
)
from rtp_llm.utils.concurrency_controller import (
    ConcurrencyException,
    get_global_controller,
)
from rtp_llm.utils.time_util import current_time_ms
from rtp_llm.utils.util import check_with_info

USAGE_HEADER = "USAGE"
_USE_HTTP_STATUS_MAPPING: ContextVar[bool] = ContextVar(
    "_USE_HTTP_STATUS_MAPPING", default=False
)
_T = TypeVar("_T")


async def _run_until_disconnect(
    request: RawRequest, operation: Coroutine[Any, Any, _T]
) -> _T:
    async def wait_for_disconnect() -> None:
        # FastAPI has already parsed the request body for these endpoints.
        while (await request.receive())["type"] != "http.disconnect":
            pass

    disconnect = asyncio.create_task(wait_for_disconnect())
    result = asyncio.create_task(operation)
    try:
        done, _ = await asyncio.wait(
            (disconnect, result), return_when=asyncio.FIRST_COMPLETED
        )
        if result in done:
            return result.result()
        disconnect.result()
        raise asyncio.CancelledError("client disconnects")
    finally:
        for task in (disconnect, result):
            if not task.done():
                task.cancel()
        await asyncio.gather(disconnect, result, return_exceptions=True)


class _ClosingStreamingResponse(StreamingResponse):
    """Close the request even if ASGI delivery stops before body iteration."""

    def __init__(self, content, *, close: Callable[[], Awaitable[None]], **kwargs):
        super().__init__(content, **kwargs)
        self._close = close
        self._close_callbacks: List[Callable[[], None]] = []

    def add_close_callback(self, callback: Callable[[], None]) -> None:
        self._close_callbacks.append(callback)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette cancels the streaming task on disconnect. Keep cleanup
            # alive inside an enclosing cancellation scope as well.
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    try:
                        await self._close()
                    finally:
                        for callback in self._close_callbacks:
                            callback()


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _has_payload(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, dict):
        return any(_has_payload(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_payload(item) for item in value)
    if hasattr(value, "model_dump"):
        try:
            return _has_payload(value.model_dump(exclude_none=True))
        except Exception:
            return False
    return bool(value)


def _visible_output_count(response: Any) -> int:
    """Counts visible payload lanes in one streaming response object."""
    choices = _field(response, "choices")
    if isinstance(choices, (list, tuple)):
        count = 0
        for choice in choices:
            delta = _field(choice, "delta")
            if delta is None:
                continue
            if any(
                _has_payload(_field(delta, name))
                for name in (
                    "content",
                    "reasoning_content",
                    "function_call",
                    "tool_calls",
                )
            ):
                count += 1
        return count

    response_batch = _field(response, "response_batch")
    if isinstance(response_batch, (list, tuple)):
        return sum(_visible_output_count(item) for item in response_batch)

    payload = _field(response, "response")
    if isinstance(payload, (list, tuple)):
        return sum(1 for item in payload if _has_payload(item))
    return 1 if _has_payload(payload) else 0


def _output_token_total(response: Any) -> int | None:
    """Returns a cumulative output-token count when the response exposes one."""
    usage = _field(response, "usage")
    completion_tokens = _field(usage, "completion_tokens")
    if (
        isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens >= 0
    ):
        return completion_tokens

    response_batch = _field(response, "response_batch")
    if isinstance(response_batch, (list, tuple)):
        totals = [_output_token_total(item) for item in response_batch]
        if totals and all(total is not None for total in totals):
            return sum(total for total in totals if total is not None)

    aux_info = _field(response, "aux_info")
    aux_items = aux_info if isinstance(aux_info, (list, tuple)) else [aux_info]
    totals = []
    for item in aux_items:
        output_len = _field(item, "output_len")
        if (
            not isinstance(output_len, int)
            or isinstance(output_len, bool)
            or output_len < 0
        ):
            return None
        totals.append(output_len)
    return sum(totals) if totals else None


def _record_http_status(trace_state, status_code: int) -> None:
    # Dual-write both semconv generations: platform views disagree on which key
    # wins, and the HTTP-error counter only reads the legacy http.status_code.
    trace_state.set_attribute(trace_attrs.HTTP_RESPONSE_STATUS_CODE, status_code)
    trace_state.set_attribute(trace_attrs.HTTP_STATUS_CODE, status_code)


class FrontendServer(object):
    def __init__(
        self,
        rank_id: int,
        server_id: int,
        py_env_configs=None,
    ):
        self.py_env_configs = py_env_configs
        self._access_logger = AccessLogger(
            get_log_path(),
            py_env_configs.profiling_debug_logging_config.log_file_backup_count,
            rank_id,
            server_id,
            disable_access_log=py_env_configs.misc_config.disable_access_log,
        )
        self._frontend_worker = None
        self._openai_endpoint = None
        self._embedding_endpoint = None
        self.is_embedding = False
        self.thread_lock_ = threading.Lock()
        self._global_controller = get_global_controller()
        self.rank_id = str(rank_id)
        self.server_id = str(server_id)
        self._metric_sources = set()
        kmonitor.init()
        monitor_interval = getattr(
            getattr(py_env_configs, "server_config", None),
            "monitor_interval",
            1,
        )
        self._request_metrics = FrontendRequestMetrics(
            concurrency_report_interval_s=max(float(monitor_interval or 1), 0.1),
            enabled=bool(py_env_configs.server_config.frontend_metrics_enable),
        )

    def start(self):
        if (
            self.py_env_configs.profiling_debug_logging_config.debug_start_fake_process
            == 1
        ):
            # for debug online
            logging.info("DEBUG_START_FAKE_PROCESS is set, start fake server")
            self._frontend_worker = None
            return

        model_config = ModelFactory.create_model_config(
            model_args=self.py_env_configs.model_args,
            lora_config=self.py_env_configs.lora_config,
            kv_cache_config=self.py_env_configs.kv_cache_config,
            profiling_debug_logging_config=self.py_env_configs.profiling_debug_logging_config,
            generate_env_config=self.py_env_configs.generate_env_config,
            embedding_config=self.py_env_configs.embedding_config,
            quantization_config=self.py_env_configs.quantization_config,
            render_config=self.py_env_configs.render_config,
            vit_config=self.py_env_configs.vit_config,
        )

        # Create a temporary tokenizer to initialize special_tokens
        # We'll update it with the actual tokenizer after FrontendWorker is created
        special_tokens = SpecialTokens()
        if self.py_env_configs.generate_env_config:
            update_stop_words_from_env(
                special_tokens, self.py_env_configs.generate_env_config
            )

        # Create FrontendWorker with special_tokens and config
        self._frontend_worker = FrontendWorker(
            self.py_env_configs,
            model_config,
            special_tokens,
        )

        # Update special_tokens with actual tokenizer
        update_tokenizer_special_tokens(special_tokens, self._frontend_worker.tokenizer)

        # Only initialize OpenaiEndpoint for LANGUAGE_MODEL task type
        if model_config.task_type == TaskType.LANGUAGE_MODEL:
            # Update model_config with the latest values
            model_config.special_tokens = special_tokens
            model_config.generate_env_config = self.py_env_configs.generate_env_config
            model_config.render_config = self.py_env_configs.render_config
            model_config.model_name = self.py_env_configs.model_args.model_type
            model_config.template_type = None

            self._openai_endpoint = OpenaiEndpoint(
                model_config=model_config,
                misc_config=self.py_env_configs.misc_config,
                vit_config=self.py_env_configs.vit_config,
                tokenizer=self._frontend_worker.tokenizer,
                backend_rpc_server_visitor=self._frontend_worker.backend_rpc_server_visitor,
            )
        else:
            from rtp_llm.embedding.embedding_endpoint import EmbeddingEndpoint

            self._embedding_endpoint = EmbeddingEndpoint(
                model_config=model_config,
                grpc_config=self.py_env_configs.grpc_config,
                server_config=self.py_env_configs.server_config,
                tokenizer=self._frontend_worker.tokenizer,
            )
            self.is_embedding = True

        self._request_metrics.start()

    async def close(self):
        try:
            if self._frontend_worker is not None:
                await self._frontend_worker.close()
        finally:
            try:
                if self._embedding_endpoint is not None:
                    await self._embedding_endpoint.close()
            finally:
                await asyncio.to_thread(self._request_metrics.close)

    def stop(self):
        if self._frontend_worker is not None:
            self._frontend_worker.stop()

    def _request_id_for_slot(self, slot: int) -> int:
        return generate_request_id(
            self.py_env_configs.server_config.ip,
            self.py_env_configs.server_config.server_port,
            self.server_id,
            slot % 4096,
            timestamp_ms=slot >> 12,
        )

    def _build_infer_request_dict(self, request: ChatCompletionRequest, request_id: int) -> Dict[str, Any]:
        al = self._access_logger
        if not request.private_request and al is not None and (al.logger is not None or al.query_logger is not None):
            d = request.model_dump(exclude_none=True)
        else:
            d = {"private_request": request.private_request}
            if request.stream is not None:
                d["stream"] = request.stream
            extra = request.model_extra or {}
            for key in ("source", "yield_generator", "generate_config", "generation_config"):
                if extra.get(key) is not None:
                    d[key] = extra[key]
        d["aux_info"] = request.aux_info and (request.extra_configs is None or request.extra_configs.aux_info)
        d[request_id_field_name] = request_id
        return d

    def _request_metric_tags(self, request: Any, headers=None) -> Dict[str, str]:
        request = request if isinstance(request, dict) else {}
        normalized = extract_request_headers(headers)
        source = str(request.get("source", "unknown"))
        # AccMetric retains every tag combination. Bound client-controlled
        # source values without changing routing or access-log request data.
        if len(source) > 128 or (
            source not in self._metric_sources and len(self._metric_sources) >= 128
        ):
            source = "__other__"
        else:
            self._metric_sources.add(source)
        return {
            "rank_id": self.rank_id,
            "server_id": self.server_id,
            "source": source,
            "priority": qos_priority_tag(normalized.get(QOS_PRIORITY_HEADER)),
        }

    @staticmethod
    def _request_aux_info_enabled(request: Dict[str, Any]) -> bool:
        def parse(value: Any) -> bool:
            if value is None:
                return False
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"false", "0", "off", "no"}:
                    return False
                if normalized in {"true", "1", "on", "yes"}:
                    return True
            return bool(value)

        if "aux_info" in request:
            return parse(request["aux_info"])
        config = request.get(
            "generate_config",
            request.get("generation_config", {}),
        )
        if isinstance(config, dict) and "aux_info" in config:
            return parse(config["aux_info"])
        return True

    @staticmethod
    def _copy_for_internal_aux_info(request: Dict[str, Any]) -> Dict[str, Any]:
        """Copy only the dictionaries mutated by the private metrics path."""
        copied = dict(request)
        config_name = (
            "generate_config" if "generate_config" in request else "generation_config"
        )
        config = request.get(config_name)
        if isinstance(config, dict):
            copied[config_name] = dict(config)
        FrontendServer._force_internal_aux_info(copied)
        return copied

    @staticmethod
    def _force_internal_aux_info(request: Dict[str, Any]) -> None:
        config_name = (
            "generate_config" if "generate_config" in request else "generation_config"
        )
        config = request.get(config_name)
        if isinstance(config, dict):
            config["aux_info"] = True
        request["aux_info"] = True

    @staticmethod
    def _hide_aux_info(response: Any) -> None:
        response_batch = (
            response.get("response_batch")
            if isinstance(response, dict)
            else getattr(response, "response_batch", None)
        )
        if response_batch:
            for item in response_batch:
                FrontendServer._hide_aux_info(item)
            return
        if isinstance(response, dict):
            response.pop("aux_info", None)
            return
        if not hasattr(response, "aux_info"):
            return
        aux_info = getattr(response, "aux_info")
        if isinstance(aux_info, dict):
            response.aux_info = {}
        elif isinstance(aux_info, (list, tuple)):
            response.aux_info = []
        else:
            response.aux_info = None

    @staticmethod
    def _request_disables_speculative(request: Dict[str, Any]) -> bool:
        if "force_disable_sp_run" in request:
            return bool(request["force_disable_sp_run"])
        config = request.get(
            "generate_config",
            request.get("generation_config", {}),
        )
        if isinstance(config, dict) and "force_disable_sp_run" in config:
            return bool(config["force_disable_sp_run"])
        return False

    async def embedding(self, request: Dict[str, Any], raw_request: Request):
        start_time = time.time()
        try:
            if isinstance(request, str):
                request = json.loads(request)
            kmonitor.report(
                AccMetrics.QPS_METRIC, 1, {"source": request.get("source", "unknown")}
            )
            sequence = self._global_controller.increment()
            request[request_id_field_name] = self._request_id_for_slot(sequence)
        except Exception as e:
            return self._handle_exception(request, e)

        try:
            assert (
                self._embedding_endpoint is not None
            ), "embedding pipeline should not be None"
            result, logable_result = await self._embedding_endpoint.embedding(request)
            # do not log result since too big
            if logable_result is not None:
                self._access_logger.log_success_access(request, logable_result)
            end_time = time.time()
            kmonitor.report(
                GaugeMetrics.LANTENCY_METRIC, (end_time - start_time) * 1000
            )
            kmonitor.report(
                AccMetrics.SUCCESS_QPS_METRIC,
                1,
                {"source": request.get("source", "unknown")},
            )
            usage = result.get("usage", {})
            if not isinstance(usage, dict):
                usage = {}
            return ORJSONResponse(result, headers={USAGE_HEADER: json.dumps(usage)})
        except BaseException as e:
            return self._handle_exception(request, e)
        finally:
            self._global_controller.decrement()

    # use asyncio.sleep(0) to correctly exit when client closed https://github.com/tiangolo/fastapi/issues/4146
    async def stream_response(
        self,
        request: Dict[str, Any],
        response: CompleteResponseAsyncGenerator,
        metric_tags: Dict[str, str] | None = None,
        finish: Callable[[], None] | None = None,
    ):
        metric_tags = dict(metric_tags or self._request_metric_tags(request))
        # HTTP SERVER span owner for streaming requests: the four exits below
        # (success / cancel / error / finally) all funnel into the idempotent
        # finish() (manual instrumentation, no ASGI middleware).
        trace_state = CURRENT_TRACE_STATE.get()
        is_openai_response = request.get("stream", False)
        response_data_prefix = "data: " if is_openai_response else "data:"
        try:
            async for res in response:
                data_str = res.model_dump_json(exclude_none=True)
                yield response_data_prefix + data_str + "\r\n\r\n"
                await asyncio.sleep(0)
            if not is_openai_response:
                yield f"data:[done]\r\n\r\n"
            await self._collect_complete_response_and_record_access_log(
                request, response
            )
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish()
        except (asyncio.CancelledError, GeneratorExit) as e:
            try:
                await response.aclose()
            except Exception as close_error:
                logging.warning(
                    "close streaming response after cancellation failed: %s",
                    close_error,
                )
            if trace_state is not None:
                # StreamingResponse headers were already committed as 200 even
                # though body delivery was cancelled afterwards.
                _record_http_status(trace_state, 200)
                trace_state.finish(error=e, error_type="Cancelled")
            self._access_logger.log_exception_access(request, e)
            kmonitor.report(
                AccMetrics.CANCEL_QPS_METRIC,
                1,
                metric_tags,
            )
            raise
        except BaseException as e:
            # 捕获非Cancel以外所有的异常,所以使用BaseException
            if trace_state is not None:
                # SSE headers already went out as 200; the error only reaches
                # the client inside the stream body, so 200 is the true status.
                _record_http_status(trace_state, 200)
                trace_state.finish(error=e)
            format_e = format_exception(e)
            logging.warning(
                "Frontend streaming failure: request_id=%s http_status=200 error_code=%s error_name=%s message=%s",
                request.get(request_id_field_name),
                format_e.get("error_code"),
                format_e.get("error_code_str"),
                format_e.get("message"),
            )
            self._access_logger.log_exception_access(request, e, format_e)
            kmonitor.report(
                AccMetrics.ERROR_QPS_METRIC,
                1,
                {**metric_tags, "error_code": str(format_e.get("error_code_str", -1))},
            )
            client_error = format_client_exception(e)
            yield response_data_prefix + json.dumps(
                client_error, ensure_ascii=False
            ) + "\r\n\r\n"
        finally:
            try:
                await response.aclose()
            finally:
                if trace_state is not None:
                    # safety net for exits not covered above; idempotent
                    trace_state.finish()
                if finish is not None:
                    finish()
                else:
                    self._global_controller.decrement()

    async def inference(self, req: Union[str, Dict[Any, Any]], raw_request: RawRequest):
        request_headers = extract_request_headers(getattr(raw_request, "headers", None))
        acquired = False
        try:
            if isinstance(req, str):
                req = json.loads(req)
            assert isinstance(req, dict)
            sequence = self._global_controller.increment()
            acquired = True
            req[request_id_field_name] = self._request_id_for_slot(sequence)
            request_headers = extract_request_headers(
                getattr(raw_request, "headers", None)
            )
            generation_req = (
                self._copy_for_internal_aux_info(req)
                if self._request_metrics.enabled
                else req
            )
        except Exception as e:
            if acquired:
                self._global_controller.decrement()
            return self._handle_exception(
                req, e, self._request_metric_tags(req, request_headers)
            )

        def generate_call(_request_metrics: FrontendRequestMetricState):
            assert self._frontend_worker is not None
            metric_tags = (
                self._request_metric_tags(req, request_headers)
                if self._request_metrics.enabled
                else {}
            )
            metric_observer = (
                _request_metrics.observe_tps if self._request_metrics.enabled else None
            )
            if request_headers:
                return self._frontend_worker.inference(
                    **generation_req,
                    headers=request_headers,
                    frontend_metric_tags=metric_tags,
                    frontend_metric_observer=metric_observer,
                )
            return self._frontend_worker.inference(
                **generation_req,
                frontend_metric_tags=metric_tags,
                frontend_metric_observer=metric_observer,
            )

        try:
            rep = await self._infer_wrap(req, raw_request, generate_call)
        except BaseException as e:
            self._global_controller.decrement()
            raise e

        if not isinstance(rep, StreamingResponse):
            self._global_controller.decrement()

        return rep

    async def _infer_wrap(
        self,
        req: Dict[str, Any],
        raw_request: RawRequest,
        generate_call: Callable[
            [FrontendRequestMetricState], CompleteResponseAsyncGenerator
        ],
        use_http_status_mapping: Optional[bool] = None,
    ):
        status_mapping = (
            _USE_HTTP_STATUS_MAPPING.get()
            if use_http_status_mapping is None
            else use_http_status_mapping
        )
        try:
            rep = await self._infer_impl(req, raw_request, generate_call)
        except BaseException as e:
            rep = self._handle_exception(
                req,
                e,
                self._request_metric_tags(req, getattr(raw_request, "headers", None)),
                use_http_status_mapping=status_mapping,
            )
            # Finish the span here while the real exception is still in hand:
            # the caller only sees the swallowed ORJSONResponse and would
            # otherwise mark a 500 span as OK (OTel semconv: 5xx on SERVER
            # spans must set status Error).
            trace_state = CURRENT_TRACE_STATE.get()
            if trace_state is not None:
                _record_http_status(trace_state, getattr(rep, "status_code", 500))
                if isinstance(e, asyncio.CancelledError):
                    # keep error.type low-cardinality, mirroring stream_response
                    trace_state.finish(error=e, error_type="Cancelled")
                else:
                    trace_state.finish(error=e)
        return rep

    async def chat_completion(
        self, request: ChatCompletionRequest, raw_request: Request
    ):
        sequence = self._global_controller.increment()
        request_id = self._request_id_for_slot(sequence)

        # Chat completions HTTP SERVER span.
        # Returns None when telemetry is disabled; all calls below are no-ops then.
        loaded_model = (
            self._openai_endpoint.model_name
            if self._openai_endpoint is not None
            else ""
        ) or self.py_env_configs.model_args.model_type
        request_model = request.model or loaded_model
        initial_trace_attributes = self._build_llm_trace_attributes(request_model)
        trace_state = start_server_span(
            "POST /v1/chat/completions",
            raw_request.headers,
            initial_attributes=initial_trace_attributes,
        )
        if trace_state is not None:
            # `request_id` is the Bailian Unitrace index key: spans without it
            # are accepted upstream but unsearchable (verified 2026-07-26)
            trace_state.set_attribute("request_id", str(request_id))
            trace_state.set_attribute(trace_attrs.HTTP_REQUEST_METHOD, "POST")
            trace_state.set_attribute(trace_attrs.HTTP_METHOD, "POST")

        if request.prompt_logprobs is not None:
            request.stream = False
        elif request.extra_configs is not None and getattr(
            request.extra_configs, "return_prompt_logits", False
        ):
            request.stream = False

        # Copy only after applying the public forced-nonstream contract so the
        # backend, renderer, and frontend response path agree on streaming.
        internal_request = (
            request.model_copy(update={"aux_info": True})
            if self._request_metrics.enabled
            else request
        )

        async def generate_call(request_metrics: FrontendRequestMetricState):
            assert self._openai_endpoint != None
            response = await self._openai_endpoint.chat_completion_async(
                request_id,
                internal_request,
                raw_request,
                frontend_metric_tags=(
                    self._request_metric_tags(request_dict, raw_request.headers)
                    if self._request_metrics.enabled
                    else {}
                ),
                frontend_metric_observer=(
                    request_metrics.observe_tps
                    if self._request_metrics.enabled
                    else None
                ),
            )
            assert isinstance(
                response, CompleteResponseAsyncGenerator
            ), f"error type: {type(response)}"
            return response

        try:
            request_dict = self._build_infer_request_dict(request, request_id)
            token = _USE_HTTP_STATUS_MAPPING.set(True)
            try:
                rep = await self._infer_wrap(request_dict, raw_request, generate_call)
            finally:
                _USE_HTTP_STATUS_MAPPING.reset(token)
        except BaseException as e:
            if trace_state is not None:
                # re-raise ends in FastAPI's generic exception handler -> 500
                _record_http_status(trace_state, 500)
                trace_state.finish(error=e)
            self._global_controller.decrement()
            raise e

        if not isinstance(rep, StreamingResponse):
            # non-streaming lifecycle ends here; streaming spans are finished
            # by stream_response's four exits
            if trace_state is not None:
                # Swallowed-error spans were already finished (status ERROR)
                # inside _infer_wrap; these calls are dropped/no-op for them
                # and only take effect on the success path.
                _record_http_status(trace_state, getattr(rep, "status_code", 200))
                trace_state.finish()
            self._global_controller.decrement()

        return rep

    def _build_llm_trace_attributes(
        self, request_model: str, *, operation_name: str = "chat"
    ) -> Dict[str, Any]:
        attrs: Dict[str, Any] = {
            trace_attrs.GEN_AI_SPAN_KIND: "LLM",
            trace_attrs.GEN_AI_OPERATION_NAME: operation_name,
            trace_attrs.GEN_AI_SYSTEM: "rtp_llm",
            trace_attrs.LINGJI_FLAG: True,
            trace_attrs.ACS_ARMS_TENANT_SPAN_POLICY: "mask",
        }
        if request_model:
            attrs[trace_attrs.GEN_AI_REQUEST_MODEL] = str(request_model)
        return attrs

    def _start_anthropic_trace_span(
        self,
        span_name: str,
        raw_request: RawRequest,
        request_id: int,
        request_model: str,
        *,
        operation_name: str = "chat",
    ):
        trace_state = start_server_span(
            span_name,
            getattr(raw_request, "headers", None),
            initial_attributes=self._build_llm_trace_attributes(
                request_model, operation_name=operation_name
            ),
        )
        if trace_state is not None:
            trace_state.set_attribute("request_id", str(request_id))
            trace_state.set_attribute(trace_attrs.HTTP_REQUEST_METHOD, "POST")
            trace_state.set_attribute(trace_attrs.HTTP_METHOD, "POST")
        return trace_state

    @staticmethod
    def _finish_error_trace_span(
        trace_state: Any, status_code: int, exc: BaseException
    ) -> None:
        if trace_state is None:
            return
        _record_http_status(trace_state, status_code)
        if isinstance(exc, asyncio.CancelledError):
            trace_state.finish(error=exc, error_type="Cancelled")
        else:
            trace_state.finish(error=exc)

    def _handle_anthropic_exception(
        self,
        request: Dict[str, Any],
        e: BaseException,
        metric_tags: Dict[str, str] | None = None,
    ) -> ORJSONResponse:
        request = request if isinstance(request, dict) else {}
        if request_id_field_name not in request:
            request = {**request, request_id_field_name: -1}
        metric_tags = dict(metric_tags or self._request_metric_tags(request))
        status_code, payload = exception_to_anthropic_http(e)
        exception_json = format_exception(e)
        error_code_str = exception_json.get("error_code_str", "")
        logging.warning(
            "Anthropic frontend failure: request_id=%s http_status=%s error_code=%s error_name=%s message=%s",
            request.get(request_id_field_name),
            status_code,
            exception_json.get("error_code"),
            error_code_str,
            payload.get("error", {}).get("message"),
        )
        if isinstance(e, ConcurrencyException):
            kmonitor.report(AccMetrics.CONFLICT_QPS_METRIC, 1, metric_tags)
        elif isinstance(e, asyncio.CancelledError):
            kmonitor.report(AccMetrics.CANCEL_QPS_METRIC, 1, metric_tags)
            self._access_logger.log_exception_access(request, e)
        else:
            kmonitor.report(
                AccMetrics.ERROR_QPS_METRIC,
                1,
                {**metric_tags, "error_code": error_code_str},
            )
            self._access_logger.log_exception_access(request, e, exception_json)
        return ORJSONResponse(content=payload, status_code=status_code)

    async def anthropic_stream_response(
        self,
        request: Dict[str, Any],
        response: CompleteResponseAsyncGenerator,
        *,
        model: str,
        stop_sequences: Optional[List[str]] = None,
        metric_tags: Dict[str, str] | None = None,
        trace_state: Any = None,
        finish: Callable[[], None] | None = None,
    ):
        metric_tags = dict(metric_tags or self._request_metric_tags(request))
        if trace_state is None:
            trace_state = CURRENT_TRACE_STATE.get()
        translator = AnthropicStreamTranslator(
            model=model, stop_sequences=stop_sequences
        )
        stream_finalized = False
        try:
            async for chunk in response:
                chunk_events = translator.process_chunk(chunk)
                if chunk_events:
                    yield "".join(chunk_events).encode("utf-8")
                await asyncio.sleep(0)
            await self._collect_complete_response_and_record_access_log(
                request, response
            )
            final_events = translator.finalize()
            if final_events:
                stream_finalized = True
                yield "".join(final_events).encode("utf-8")
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish()
        except (asyncio.CancelledError, GeneratorExit) as e:
            try:
                await response.aclose()
            except Exception as close_error:
                logging.warning(
                    "close anthropic streaming response after cancellation failed: %s",
                    close_error,
                )
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish(error=e, error_type="Cancelled")
            self._access_logger.log_exception_access(request, e)
            kmonitor.report(AccMetrics.CANCEL_QPS_METRIC, 1, metric_tags)
            raise
        except BaseException as e:
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish(error=e)
            format_e = format_exception(e)
            logging.warning(
                "Anthropic streaming failure: request_id=%s http_status=200 error_code=%s error_name=%s message=%s",
                request.get(request_id_field_name),
                format_e.get("error_code"),
                format_e.get("error_code_str"),
                format_e.get("message"),
            )
            self._access_logger.log_exception_access(request, e, format_e)
            kmonitor.report(
                AccMetrics.ERROR_QPS_METRIC,
                1,
                {**metric_tags, "error_code": str(format_e.get("error_code_str", -1))},
            )
            if not stream_finalized:
                yield anthropic_stream_error_event(e).encode("utf-8")
        finally:
            try:
                await response.aclose()
            finally:
                if trace_state is not None:
                    trace_state.finish()
                if finish is not None:
                    finish()
                else:
                    self._global_controller.decrement()

    async def anthropic_messages(
        self, request: AnthropicMessagesRequest, raw_request: RawRequest
    ):
        acquired = False
        request_id = -1
        headers = getattr(raw_request, "headers", None)
        request_dict: Dict[str, Any] = {request_id_field_name: -1}
        trace_state = None
        request_metrics = None
        metric_tags: Dict[str, str] = self._request_metric_tags(request_dict, headers)
        try:
            sequence = self._global_controller.increment()
            acquired = True
            request_id = self._request_id_for_slot(sequence)

            loaded_model = (
                self._openai_endpoint.model_name
                if self._openai_endpoint is not None
                else ""
            ) or self.py_env_configs.model_args.model_type
            request_model = request.model or loaded_model

            trace_state = self._start_anthropic_trace_span(
                "POST /v1/messages", raw_request, request_id, request_model
            )

            openai_request = translate_anthropic_request(request)
            internal_request = (
                openai_request.model_copy(update={"aux_info": True})
                if self._request_metrics.enabled
                else openai_request
            )
            request_dict = openai_request.model_dump(exclude_none=True)
            request_dict["aux_info"] = openai_request.aux_info and (
                openai_request.extra_configs is None
                or openai_request.extra_configs.aux_info
            )
            request_dict[request_id_field_name] = request_id

            metric_tags = self._request_metric_tags(request_dict, headers)
            kmonitor.report(AccMetrics.QPS_METRIC, 1, metric_tags)
            self._access_logger.log_query_access(request_dict)

            is_streaming = bool(request.stream)
            request_metrics = self._request_metrics.begin(
                rank_id=self.rank_id,
                server_id=self.server_id,
                source=metric_tags["source"],
                streaming=is_streaming,
                priority=metric_tags["priority"],
            )

            async def generate_call(metrics_state: FrontendRequestMetricState):
                if self._openai_endpoint is None:
                    raise FtRuntimeException(
                        ExceptionType.UNSUPPORTED_OPERATION,
                        "Anthropic Messages API is not supported in embedding mode",
                    )
                response = await self._openai_endpoint.chat_completion_async(
                    request_id,
                    internal_request,
                    raw_request,
                    frontend_metric_tags=(
                        metric_tags if self._request_metrics.enabled else {}
                    ),
                    frontend_metric_observer=(
                        metrics_state.observe_tps
                        if self._request_metrics.enabled
                        else None
                    ),
                )
                assert isinstance(
                    response, CompleteResponseAsyncGenerator
                ), f"error type: {type(response)}"
                return response

            if await raw_request.is_disconnected():
                raise asyncio.CancelledError("client disconnects")

            res = await self._call_generate_with_report(
                generate_call,
                is_streaming,
                request_metrics=request_metrics,
                expose_aux_info=self._request_aux_info_enabled(request_dict),
                metric_tags=metric_tags,
            )

            if is_streaming:
                finished = False
                stream_trace_state = trace_state
                stream_request_metrics = request_metrics

                def finish_stream():
                    nonlocal finished
                    if finished:
                        return
                    finished = True
                    try:
                        if stream_request_metrics is not None:
                            stream_request_metrics.finish()
                        if stream_trace_state is not None:
                            stream_trace_state.finish()
                    finally:
                        self._global_controller.decrement()

                async def close_stream():
                    try:
                        await res.aclose()
                    finally:
                        finish_stream()

                # Ownership of controller slot, request_metrics, and trace_state transfers to the stream.
                acquired = False
                request_metrics = None
                trace_state = None
                return _ClosingStreamingResponse(
                    self.anthropic_stream_response(
                        request_dict,
                        res,
                        model=request_model,
                        stop_sequences=request.stop_sequences,
                        metric_tags=metric_tags,
                        trace_state=stream_trace_state,
                        finish=finish_stream,
                    ),
                    close=close_stream,
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache"},
                )

            async def consume_response() -> None:
                async with aclosing(res):
                    async for _ in res:
                        pass

            await _run_until_disconnect(raw_request, consume_response())
            complete_response = (
                await self._collect_complete_response_and_record_access_log(
                    request_dict, res, return_model=True
                )
            )
            anthropic_msg = translate_openai_response(
                complete_response,
                model=request_model,
                stop_sequences=request.stop_sequences,
            )
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish()
                trace_state = None
            return ORJSONResponse(content=anthropic_msg.to_wire_dict())
        except (asyncio.CancelledError, GeneratorExit) as e:
            self._finish_error_trace_span(trace_state, 499, e)
            trace_state = None
            if isinstance(e, asyncio.CancelledError):
                self._access_logger.log_exception_access(request_dict, e)
                kmonitor.report(AccMetrics.CANCEL_QPS_METRIC, 1, metric_tags)
            raise
        except Exception as e:
            rep = self._handle_anthropic_exception(request_dict, e, metric_tags)
            self._finish_error_trace_span(
                trace_state, getattr(rep, "status_code", 500), e
            )
            trace_state = None
            return rep
        finally:
            if request_metrics is not None:
                request_metrics.finish()
            if acquired:
                self._global_controller.decrement()

    async def anthropic_count_tokens(
        self, request: AnthropicCountTokensRequest, raw_request: RawRequest
    ):
        acquired = False
        headers = getattr(raw_request, "headers", None)
        request_dict: Dict[str, Any] = {request_id_field_name: -1}
        trace_state = None
        metric_tags: Dict[str, str] = self._request_metric_tags(request_dict, headers)
        try:
            sequence = self._global_controller.increment()
            acquired = True
            request_id = self._request_id_for_slot(sequence)
            loaded_model = (
                self._openai_endpoint.model_name
                if self._openai_endpoint is not None
                else ""
            ) or self.py_env_configs.model_args.model_type
            request_model = request.model or loaded_model

            trace_state = self._start_anthropic_trace_span(
                "POST /v1/messages/count_tokens",
                raw_request,
                request_id,
                request_model,
                operation_name="count_tokens",
            )

            request_dict = {
                request_id_field_name: request_id,
                "model": request_model,
            }
            metric_tags = self._request_metric_tags(request_dict, headers)
            kmonitor.report(AccMetrics.QPS_METRIC, 1, metric_tags)

            openai_request = translate_anthropic_request(request)
            if self._openai_endpoint is None:
                raise FtRuntimeException(
                    ExceptionType.UNSUPPORTED_OPERATION,
                    "Anthropic Messages API is not supported in embedding mode",
                )
            rendered = await self._openai_endpoint.render_chat_async(openai_request)
            kmonitor.report(AccMetrics.SUCCESS_QPS_METRIC, 1, metric_tags)
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish()
                trace_state = None
            return ORJSONResponse(
                content=AnthropicCountTokensResponse(
                    input_tokens=len(rendered.input_ids)
                ).model_dump()
            )
        except (asyncio.CancelledError, GeneratorExit) as e:
            self._finish_error_trace_span(trace_state, 499, e)
            trace_state = None
            if isinstance(e, asyncio.CancelledError):
                self._access_logger.log_exception_access(request_dict, e)
                kmonitor.report(AccMetrics.CANCEL_QPS_METRIC, 1, metric_tags)
            raise
        except Exception as e:
            rep = self._handle_anthropic_exception(request_dict, e, metric_tags)
            self._finish_error_trace_span(
                trace_state, getattr(rep, "status_code", 500), e
            )
            trace_state = None
            return rep
        finally:
            if acquired:
                self._global_controller.decrement()

    async def batch_chat_completion(self, request, raw_request: Request):
        from rtp_llm.openai.api_datatype import BatchChatCompletionResponse

        sequence = self._global_controller.increment(max(1, len(request.requests)))
        request_id = self._request_id_for_slot(sequence)

        async def generate_call(metric_tags, metric_observer):
            assert self._openai_endpoint is not None
            responses = await self._openai_endpoint.batch_chat_completion(
                request_id,
                request,
                request_ids=[
                    self._request_id_for_slot(sequence + i)
                    for i in range(len(request.requests))
                ],
                frontend_metric_tags=metric_tags,
                frontend_metric_observer=metric_observer,
            )
            return ORJSONResponse(
                content=BatchChatCompletionResponse(
                    responses=[
                        r if isinstance(r, dict) else r.model_dump(exclude_none=True)
                        for r in responses
                    ]
                ).model_dump()
            )

        previous_trace_state = CURRENT_TRACE_STATE.get()
        trace_state = start_server_span(
            "POST /v1/batch/chat/completions",
            raw_request.headers,
            initial_attributes={
                trace_attrs.HTTP_REQUEST_METHOD: "POST",
                trace_attrs.HTTP_METHOD: "POST",
                trace_attrs.GEN_AI_SPAN_KIND: "LLM",
                trace_attrs.LINGJI_FLAG: True,
                trace_attrs.ACS_ARMS_TENANT_SPAN_POLICY: "mask",
                trace_attrs.GEN_AI_SYSTEM: "rtp_llm",
                trace_attrs.GEN_AI_OPERATION_NAME: "batch",
            },
        )
        try:
            if trace_state is not None:
                trace_state.begin_batch(
                    extract_correlation_request_id(raw_request.headers)
                )
            return await self._call_batch_with_report(
                request.model_dump(exclude_none=True), raw_request, generate_call
            )
        except BaseException as error:
            if trace_state is not None:
                _record_http_status(trace_state, 500)
                trace_state.finish(
                    error=error,
                    error_type=(
                        "Cancelled" if isinstance(error, asyncio.CancelledError) else ""
                    ),
                )
            raise
        finally:
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish()
            CURRENT_TRACE_STATE.set(previous_trace_state)
            self._global_controller.decrement()

    async def batch_infer(self, req: dict, raw_request: Request):
        from rtp_llm.frontend.frontend_worker import BatchPipelineResponse

        prompts = req.get("prompt_batch", [])
        sequence = self._global_controller.increment(max(1, len(prompts)))
        request_id = self._request_id_for_slot(sequence)

        async def generate_call(metric_tags, metric_observer):
            assert self._frontend_worker is not None
            prompts = req.get("prompt_batch", [])
            generate_config = req.get("generate_config", {})
            result = await self._frontend_worker.batch_infer(
                prompts=prompts,
                request_id=request_id,
                generate_config=generate_config,
                request_ids=[
                    self._request_id_for_slot(sequence + i) for i in range(len(prompts))
                ],
                frontend_metric_tags=metric_tags,
                frontend_metric_observer=metric_observer,
            )
            return ORJSONResponse(content=result.model_dump(exclude_none=True))

        previous_trace_state = CURRENT_TRACE_STATE.get()
        trace_state = None
        try:
            trace_state = start_server_span(
                "POST /batch_infer",
                raw_request.headers,
                initial_attributes={
                    trace_attrs.HTTP_REQUEST_METHOD: "POST",
                    trace_attrs.HTTP_METHOD: "POST",
                    trace_attrs.GEN_AI_SPAN_KIND: "LLM",
                    trace_attrs.LINGJI_FLAG: True,
                    trace_attrs.ACS_ARMS_TENANT_SPAN_POLICY: "mask",
                    trace_attrs.GEN_AI_SYSTEM: "rtp_llm",
                    trace_attrs.GEN_AI_OPERATION_NAME: "batch",
                },
            )
            if trace_state is not None:
                trace_state.begin_batch(
                    extract_correlation_request_id(raw_request.headers)
                )
            return await self._call_batch_with_report(req, raw_request, generate_call)
        except BaseException as error:
            if trace_state is not None:
                _record_http_status(trace_state, 500)
                trace_state.finish(
                    error=error,
                    error_type=(
                        "Cancelled" if isinstance(error, asyncio.CancelledError) else ""
                    ),
                )
            raise
        finally:
            if trace_state is not None:
                _record_http_status(trace_state, 200)
                trace_state.finish()
            CURRENT_TRACE_STATE.set(previous_trace_state)
            self._global_controller.decrement()

    async def _call_batch_with_report(self, req, raw_request, generate_call):
        metric_tags = self._request_metric_tags(req, raw_request.headers)
        request_metrics = self._request_metrics.begin(
            rank_id=self.rank_id,
            server_id=self.server_id,
            source=metric_tags["source"],
            streaming=False,
            priority=metric_tags["priority"],
        )

        def observe_batch_item(frame):
            # Native batches have one terminal observation per item. Keep the
            # private unit/attempt keys for both request totals and executed work.
            request_metrics.observe_tps(frame)
            request_metrics.observe(frame)

        try:
            if await raw_request.is_disconnected():
                raise asyncio.CancelledError("client disconnects")
            return await _run_until_disconnect(
                raw_request,
                generate_call(
                    metric_tags if request_metrics.enabled else {},
                    observe_batch_item if request_metrics.enabled else None,
                ),
            )
        finally:
            request_metrics.finish()

    async def chat_render(self, request: ChatCompletionRequest, raw_request: Request):
        try:
            assert self._openai_endpoint != None
            return self._openai_endpoint.chat_render(request)
        except Exception as e:
            return ORJSONResponse(format_exception(e), status_code=500)

    @staticmethod
    def _http_status_for_exception(e: BaseException) -> int:
        if isinstance(e, ConcurrencyException):
            return 429
        if isinstance(e, FtRuntimeException):
            category = ExceptionType(e.exception_type).category
            if category in (
                ExceptionCategory.BAD_REQUEST,
                ExceptionCategory.TOO_LONG,
                ExceptionCategory.UNSUPPORTED,
            ):
                return 400
            if category == ExceptionCategory.CAPACITY:
                return 429
        return 500

    def _handle_exception(
        self,
        request: Dict[str, Any],
        e: BaseException,
        metric_tags: Dict[str, str] | None = None,
        use_http_status_mapping: bool = False,
    ):
        request = request if isinstance(request, dict) else {}
        if request_id_field_name not in request:
            # Invalid JSON can fail before request admission assigns an ID.
            request = {**request, request_id_field_name: -1}
        metric_tags = dict(metric_tags or self._request_metric_tags(request))
        exception_json = format_exception(e)
        error_code_str = exception_json.get("error_code_str", "")
        status_code = (
            self._http_status_for_exception(e) if use_http_status_mapping else 500
        )
        logging.warning(
            "Frontend failure: request_id=%s http_status=%s error_code=%s error_name=%s message=%s",
            request.get(request_id_field_name),
            status_code,
            exception_json.get("error_code"),
            error_code_str,
            exception_json.get("message"),
        )
        if isinstance(e, ConcurrencyException):
            kmonitor.report(AccMetrics.CONFLICT_QPS_METRIC, 1, metric_tags)
        elif isinstance(e, asyncio.CancelledError):
            kmonitor.report(
                AccMetrics.CANCEL_QPS_METRIC,
                1,
                metric_tags,
            )
            self._access_logger.log_exception_access(request, e)
        else:
            kmonitor.report(
                AccMetrics.ERROR_QPS_METRIC,
                1,
                {**metric_tags, "error_code": error_code_str},
            )
            self._access_logger.log_exception_access(request, e, exception_json)

        rep = ORJSONResponse(format_client_exception(e), status_code=status_code)
        return rep

    async def _call_generate_with_report(
        self,
        generate_call: Callable[[], CompleteResponseAsyncGenerator],
        is_streaming: bool,
        *,
        request_metrics: FrontendRequestMetricState | None = None,
        expose_aux_info: bool = True,
        metric_tags: Dict[str, str] | None = None,
    ):
        # Captured here (request handler context) instead of inside the
        # generator: StreamingResponse may iterate it from another task whose
        # contextvars snapshot no longer holds CURRENT_TRACE_STATE.
        trace_state = CURRENT_TRACE_STATE.get()
        metric_tags = metric_tags or {
            "rank_id": self.rank_id,
            "server_id": self.server_id,
        }

        async def __gen_response_with_report(start_time: float, response_generator):
            last_iterate_time = current_time_ms()
            first_response = True
            last_observed_output_tokens = 0
            fallback_token_debt = 0
            iter_count = 0
            try:
                async for response in response_generator:
                    end_time = current_time_ms()
                    if request_metrics is not None:
                        request_metrics.observe(response)
                    if first_response:
                        first_response = False
                        if trace_state is not None and is_streaming:
                            # This marks frontend delivery availability. It is not
                            # the engine TTFT boundary and is intentionally absent
                            # from non-streaming requests, whose first response is
                            # already the complete body.
                            trace_state.add_event(
                                trace_attrs.EVENT_FIRST_RESPONSE_CHUNK
                            )
                        kmonitor.report(
                            GaugeMetrics.RESPONSE_FIRST_TOKEN_RT_METRIC,
                            end_time - last_iterate_time,
                        )
                    else:
                        step_output_len = 1
                        if expose_aux_info and hasattr(response, "aux_info"):
                            if isinstance(response.aux_info, list):
                                step_output_len = 0
                                for info in response.aux_info:
                                    step_output_len += info.get("step_output_len", 1)
                            elif isinstance(response.aux_info, dict):
                                step_output_len = max(
                                    response.aux_info.get("step_output_len", 1),
                                    step_output_len,
                                )

                        kmonitor.report(
                            GaugeMetrics.RESPONSE_ITER_RT_METRIC,
                            (end_time - last_iterate_time) / max(step_output_len, 1),
                        )
                    kmonitor.report(
                        AccMetrics.ITER_QPS_METRIC,
                        1,
                        metric_tags,
                    )
                    if trace_state is not None and is_streaming:
                        try:
                            output_tokens = _output_token_total(response)
                            visible_outputs = _visible_output_count(response)
                            if visible_outputs > 0:
                                visible_tokens = 0
                                if output_tokens is None:
                                    visible_tokens = visible_outputs
                                    fallback_token_debt += visible_tokens
                                elif output_tokens < last_observed_output_tokens:
                                    # A restarted/rebased stream invalidates prior
                                    # cumulative accounting. Count this delivery by
                                    # its visible lower bound and rebase the cursor.
                                    last_observed_output_tokens = output_tokens
                                    fallback_token_debt = 0
                                    visible_tokens = visible_outputs
                                else:
                                    observed_token_delta = (
                                        output_tokens - last_observed_output_tokens
                                    )
                                    last_observed_output_tokens = output_tokens
                                    repaid_debt = min(
                                        observed_token_delta, fallback_token_debt
                                    )
                                    fallback_token_debt -= repaid_debt
                                    visible_tokens = observed_token_delta - repaid_debt
                                    if observed_token_delta == 0:
                                        visible_tokens = visible_outputs
                                        fallback_token_debt += visible_tokens
                                if visible_tokens > 0:
                                    trace_state.record_frontend_output_tokens(
                                        visible_tokens
                                    )
                        except (
                            Exception
                        ):  # noqa: BLE001 - observation must not block data
                            logging.debug(
                                "frontend token observation failed", exc_info=True
                            )
                    last_iterate_time = end_time
                    iter_count += 1
                    if not expose_aux_info:
                        self._hide_aux_info(response)
                    yield response
                kmonitor.report(GaugeMetrics.RESPONSE_ITERATE_COUNT, iter_count)
                kmonitor.report(
                    GaugeMetrics.LANTENCY_METRIC, current_time_ms() - start_time
                )
                kmonitor.report(
                    AccMetrics.SUCCESS_QPS_METRIC,
                    1,
                    metric_tags,
                )
            finally:
                try:
                    await response_generator.aclose()
                finally:
                    if request_metrics is not None:
                        request_metrics.finish()

        assert self._frontend_worker is not None
        start_time = current_time_ms()
        response_generator = (
            generate_call(request_metrics)
            if request_metrics is not None
            else generate_call()
        )
        if inspect.isawaitable(response_generator):
            response_generator = await response_generator
        return CompleteResponseAsyncGenerator(
            __gen_response_with_report(start_time, response_generator),
            response_generator._collect_complete_response_func,
        )

    async def _collect_complete_response_and_record_access_log(
        self, req: Dict[Any, Any], res: Any, *, return_model: bool = False
    ):
        complete_model = await res.gen_complete_response_once()
        complete_response = (
            complete_model.model_dump(exclude_none=True)
            if isinstance(complete_model, BaseModel)
            else complete_model
        )
        # Single point covering streaming + non-streaming: write request-level
        # gen_ai.* business attributes onto the HTTP SERVER span from the fully
        # aggregated response (usage / finish_reason / AuxInfo). No-op when
        # telemetry is off.
        record_response_attributes(complete_response)
        self._access_logger.log_success_access(req, complete_response)

        return complete_model if return_model else complete_response

    async def _infer_impl(
        self,
        req: Dict[Any, Any],
        raw_request: RawRequest,
        generate_call: Callable[
            [FrontendRequestMetricState], CompleteResponseAsyncGenerator
        ],
    ):
        assert self._frontend_worker is not None
        metric_tags = self._request_metric_tags(
            req, getattr(raw_request, "headers", None)
        )
        kmonitor.report(
            AccMetrics.QPS_METRIC,
            1,
            metric_tags,
        )
        self._access_logger.log_query_access(req)
        is_streaming = self._frontend_worker.is_streaming(req)
        request_metrics = self._request_metrics.begin(
            rank_id=self.rank_id,
            server_id=self.server_id,
            source=metric_tags["source"],
            streaming=is_streaming,
            priority=metric_tags["priority"],
        )
        try:
            if await raw_request.is_disconnected():
                raise asyncio.CancelledError("client disconnects")
            res = await self._call_generate_with_report(
                generate_call,
                is_streaming,
                request_metrics=request_metrics,
                expose_aux_info=self._request_aux_info_enabled(req),
                metric_tags=metric_tags,
            )
        except BaseException:
            request_metrics.finish()
            raise

        if is_streaming:
            finished = False
            trace_state = CURRENT_TRACE_STATE.get()

            def finish_stream():
                nonlocal finished
                if finished:
                    return
                finished = True
                try:
                    request_metrics.finish()
                    if trace_state is not None:
                        trace_state.finish()
                finally:
                    self._global_controller.decrement()

            async def close_stream():
                try:
                    await res.aclose()
                finally:
                    finish_stream()

            return _ClosingStreamingResponse(
                self.stream_response(req, res, metric_tags, finish_stream),
                close=close_stream,
                media_type="text/event-stream",
            )

        async def consume_response() -> None:
            async with aclosing(res):
                async for _ in res:
                    pass

        await _run_until_disconnect(raw_request, consume_response())
        complete_response = await self._collect_complete_response_and_record_access_log(
            req, res
        )
        return ORJSONResponse(content=complete_response)

    def tokenize(self, req: str | Dict[str, Any]):
        try:
            if isinstance(req, str):
                req = json.loads(req)
            if ChatCompletionRequest.is_openai_request(req):
                chat_request = ChatCompletionRequest(**req)
                token_ids = self._openai_endpoint.render_chat(chat_request).input_ids
            else:
                prompt = req.pop("prompt")
                token_ids = self._frontend_worker.pipeline.encode(prompt)
            return ORJSONResponse({"token_ids": token_ids})
        except Exception as e:
            logging.exception("tokenize failed")
            return ORJSONResponse(format_client_exception(e), status_code=500)

    def tokenizer_encode(self, req: Union[str, Dict[Any, Any]]):
        try:
            if isinstance(req, str):
                req = json.loads(req)
            assert isinstance(req, dict)
            prompt = req.pop("prompt")
            assert self._frontend_worker is not None
            if req.get("return_offsets_mapping", None) == True:
                mapping = self._frontend_worker.tokenizer_offset_mapping(prompt)
                response = TokenizerEncodeResponse(
                    offset_mapping=mapping["offset_mapping"],
                    token_ids=mapping["input_ids"],
                )
            else:
                token_ids, tokens = self._frontend_worker.tokenizer_encode(prompt)
                response = TokenizerEncodeResponse(token_ids=token_ids, tokens=tokens)
            return ORJSONResponse(content=response.model_dump(exclude_none=True))
        except Exception as e:
            logging.exception("tokenizer_encode failed")
            return ORJSONResponse(format_client_exception(e), status_code=500)

    def check_health(self):
        assert self._frontend_worker is not None
        return (
            self._frontend_worker.backend_rpc_server_visitor.is_backend_service_ready(
                refresh=False
            )
        )
