import asyncio
import inspect
import json
import logging
import threading
import time
from contextlib import aclosing
from typing import Any, Awaitable, Callable, Coroutine, Dict, TypeVar, Union

import anyio
from fastapi import Request
from fastapi import Request as RawRequest
from fastapi.responses import ORJSONResponse, StreamingResponse
from pydantic import BaseModel

from rtp_llm.access_logger.access_logger import AccessLogger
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
                    await self._close()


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

    def _access_logger_needs_full_request(self, request: ChatCompletionRequest) -> bool:
        if request.private_request:
            return False
        access_logger = getattr(self, "_access_logger", None)
        if access_logger is None:
            return False
        return (
            getattr(access_logger, "logger", None) is not None
            or getattr(access_logger, "query_logger", None) is not None
        )

    @staticmethod
    def _build_chat_request_metadata_dict(
        request: ChatCompletionRequest, request_id: int
    ) -> Dict[str, Any]:
        # Avoid deep-copying large messages/tools when access logging will not
        # serialize the full request payload.
        request_dict: Dict[str, Any] = {
            request_id_field_name: request_id,
            "aux_info": request.aux_info
            and (request.extra_configs is None or request.extra_configs.aux_info),
            "private_request": request.private_request,
        }
        if request.stream is not None:
            request_dict["stream"] = request.stream
        extra = getattr(request, "model_extra", None)
        if isinstance(extra, dict):
            for key in (
                "source",
                "yield_generator",
                "generate_config",
                "generation_config",
            ):
                if key in extra and extra[key] is not None:
                    request_dict[key] = extra[key]
        if "source" not in request_dict:
            source = getattr(request, "source", None)
            if source is not None:
                request_dict["source"] = source
        return request_dict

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
                request.get(request_id_field_name), format_e.get("error_code"),
                format_e.get("error_code_str"), format_e.get("message"),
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
    ):
        try:
            rep = await self._infer_impl(req, raw_request, generate_call)
        except BaseException as e:
            rep = self._handle_exception(
                req,
                e,
                self._request_metric_tags(req, getattr(raw_request, "headers", None)),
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
        initial_trace_attributes = {
            trace_attrs.GEN_AI_SPAN_KIND: "LLM",
            trace_attrs.GEN_AI_OPERATION_NAME: "chat",
            trace_attrs.GEN_AI_SYSTEM: "rtp_llm",
            trace_attrs.LINGJI_FLAG: True,
            trace_attrs.ACS_ARMS_TENANT_SPAN_POLICY: "mask",
        }
        if request_model:
            initial_trace_attributes[trace_attrs.GEN_AI_REQUEST_MODEL] = str(
                request_model
            )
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
            if self._access_logger_needs_full_request(request):
                request_dict = request.model_dump(exclude_none=True)
                # Preserve the client's explicit Optional[bool] intent after the
                # backend-only copy above forces AuxInfo collection on.
                request_dict["aux_info"] = request.aux_info and (
                    request.extra_configs is None or request.extra_configs.aux_info
                )
                request_dict[request_id_field_name] = request_id
            else:
                request_dict = self._build_chat_request_metadata_dict(
                    request, request_id
                )
            rep = await self._infer_wrap(request_dict, raw_request, generate_call)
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

    def _handle_exception(
        self,
        request: Dict[str, Any],
        e: BaseException,
        metric_tags: Dict[str, str] | None = None,
    ):
        request = request if isinstance(request, dict) else {}
        if request_id_field_name not in request:
            # Invalid JSON can fail before request admission assigns an ID.
            request = {**request, request_id_field_name: -1}
        metric_tags = dict(metric_tags or self._request_metric_tags(request))
        exception_json = format_exception(e)
        error_code_str = exception_json.get("error_code_str", "")
        logging.warning(
            "Frontend failure: request_id=%s http_status=500 error_code=%s error_name=%s message=%s",
            request.get(request_id_field_name), exception_json.get("error_code"),
            error_code_str, exception_json.get("message"),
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

        rep = ORJSONResponse(format_client_exception(e), status_code=500)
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
        self, req: Dict[Any, Any], res: Any
    ):
        complete_response = await res.gen_complete_response_once()
        complete_response = (
            complete_response.model_dump(exclude_none=True)
            if isinstance(complete_response, BaseModel)
            else complete_response
        )
        # Single point covering streaming + non-streaming: write request-level
        # gen_ai.* business attributes onto the HTTP SERVER span from the fully
        # aggregated response (usage / finish_reason / AuxInfo). No-op when
        # telemetry is off.
        record_response_attributes(complete_response)
        self._access_logger.log_success_access(req, complete_response)

        return complete_response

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

    async def prefetch_cache(self, req: Union[str, Dict[Any, Any]]):
        if isinstance(req, str):
            try:
                req = json.loads(req)
            except Exception as e:
                return ORJSONResponse({"error": f"invalid json: {e}"}, status_code=400)
        if not isinstance(req, dict):
            return ORJSONResponse(
                {"error": "request body must be a JSON object"}, status_code=400
            )

        raw_token_ids = req.get("token_ids")
        raw_messages = req.get("messages")
        raw_prompt = req.get("prompt")
        source_count = (
            int(raw_token_ids is not None)
            + int(raw_messages is not None)
            + int(raw_prompt is not None)
        )
        if source_count == 0:
            return ORJSONResponse(
                {"error": "one of 'token_ids', 'messages', or 'prompt' is required"},
                status_code=400,
            )
        if source_count > 1:
            return ORJSONResponse(
                {
                    "error": (
                        "specify at most one of 'token_ids', 'messages', or 'prompt'"
                    )
                },
                status_code=400,
            )

        ttl_ms = req.get("ttl_ms", 5000)
        if not isinstance(ttl_ms, int) or isinstance(ttl_ms, bool) or ttl_ms < 0:
            return ORJSONResponse(
                {"error": "'ttl_ms' must be a non-negative integer"}, status_code=400
            )

        request_id = req.get("request_id", 0)
        if (
            not isinstance(request_id, int)
            or isinstance(request_id, bool)
            or request_id < 0
        ):
            return ORJSONResponse(
                {"error": "'request_id' must be a non-negative integer"},
                status_code=400,
            )

        lora_id = req.get("lora_id", "")
        if lora_id is None:
            lora_id = ""
        if not isinstance(lora_id, str):
            return ORJSONResponse(
                {"error": "'lora_id' must be a string"}, status_code=400
            )

        timeout_ms = req.get("timeout_ms", 2000)
        if (
            not isinstance(timeout_ms, (int, float))
            or isinstance(timeout_ms, bool)
            or timeout_ms <= 0
            or timeout_ms > 10000
        ):
            return ORJSONResponse(
                {"error": "'timeout_ms' must be within (0, 10000]"}, status_code=400
            )
        timeout_s = float(timeout_ms) / 1000.0

        token_ids: list[int]
        if raw_token_ids is not None:
            if not isinstance(raw_token_ids, list) or any(
                not isinstance(tid, int) or isinstance(tid, bool)
                for tid in raw_token_ids
            ):
                return ORJSONResponse(
                    {"error": "'token_ids' must be a list of integers"},
                    status_code=400,
                )
            token_ids = raw_token_ids
        elif raw_messages is not None:
            if not isinstance(raw_messages, list) or len(raw_messages) == 0:
                return ORJSONResponse(
                    {"error": "'messages' must be a non-empty list"}, status_code=400
                )
            if self._openai_endpoint is None:
                return ORJSONResponse(
                    {"error": "openai endpoint is not initialized"}, status_code=503
                )
            try:
                chat_payload: Dict[str, Any] = {"messages": raw_messages}
                if req.get("model") is not None:
                    chat_payload["model"] = req["model"]
                if req.get("tools") is not None:
                    chat_payload["tools"] = req["tools"]
                if req.get("chat_template_kwargs") is not None:
                    chat_payload["chat_template_kwargs"] = req["chat_template_kwargs"]
                chat_request = ChatCompletionRequest(**chat_payload)
                rendered = await self._openai_endpoint.render_chat_async(chat_request)
                token_ids = [int(t) for t in rendered.input_ids]
            except Exception as e:
                return ORJSONResponse(
                    {"error": f"failed to render messages: {e}"}, status_code=400
                )
        else:
            if not isinstance(raw_prompt, str):
                return ORJSONResponse(
                    {"error": "'prompt' must be a string"}, status_code=400
                )
            if self._frontend_worker is None:
                return ORJSONResponse(
                    {"error": "frontend worker is not initialized"}, status_code=503
                )
            try:
                if len(raw_prompt) >= 4096:
                    encoded = await asyncio.to_thread(
                        self._frontend_worker.pipeline.encode, raw_prompt
                    )
                else:
                    encoded = self._frontend_worker.pipeline.encode(raw_prompt)
                token_ids = [int(t) for t in encoded]
            except Exception as e:
                return ORJSONResponse(
                    {"error": f"failed to tokenize prompt: {e}"}, status_code=400
                )

        if self._frontend_worker is None:
            return ORJSONResponse(
                {"error": "frontend worker is not initialized"}, status_code=503
            )

        result = await self._frontend_worker.prefetch_cache(
            token_ids=token_ids,
            ttl_ms=ttl_ms,
            request_id=request_id,
            lora_id=lora_id,
            timeout_s=timeout_s,
        )
        payload = {
            "status": result.get("status", "error"),
            "matched_blocks": int(result.get("matched_blocks", 0)),
            "loading_blocks": int(result.get("loading_blocks", 0)),
            "total_blocks": int(result.get("total_blocks", 0)),
            "token_count": len(token_ids),
            "applied_ttl_ms": int(result.get("applied_ttl_ms", 0)),
        }
        if result.get("error"):
            payload["error"] = result["error"]
        if "results" in result:
            payload["results"] = result["results"]

        rpc_status = payload["status"]
        if rpc_status in ("ok", "unsupported"):
            return ORJSONResponse(payload, status_code=202)
        if rpc_status == "invalid_argument":
            return ORJSONResponse(payload, status_code=400)
        if rpc_status == "timeout":
            return ORJSONResponse(payload, status_code=504)
        return ORJSONResponse(payload, status_code=503)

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
