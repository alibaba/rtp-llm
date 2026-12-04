import asyncio
import functools
import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, AsyncGenerator, Dict, Optional, Union

import grpc
import torch
from google.protobuf.message import DecodeError
from google.protobuf.wrappers_pb2 import StringValue
from grpc import StatusCode

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ReturnAllProbsMode, RoleType
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.config.response_format_compiler import validate_engine_ready
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    BatchGenerateInputPB,
    ErrorCodePB,
    ErrorDetailsPB,
    GenerateConfigPB,
    GenerateInputPB,
    GenerateOutputsPB,
    MultimodalInputPB,
    MultimodalInputsPB,
    RoleAddrPB,
    TensorPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import (
    MultimodalRpcServiceStub,
    RpcServiceStub,
)
from rtp_llm.server.request_headers import (
    dashscope_greennet_metadata,
    extract_correlation_request_id,
    extract_input_inspection_enabled,
    extract_trace_id,
    write_inspection_context,
)
from rtp_llm.telemetry import CURRENT_TRACE_STATE
from rtp_llm.telemetry import attributes as trace_attrs
from rtp_llm.telemetry import (
    inject_context_to_metadata,
    internal_span,
    start_batch_item_span,
    start_client_span,
)
from rtp_llm.utils.base_model_datatypes import (
    GENERATION_PREFILL_CUDA_GRAPH_STATUS_NOT_REQUESTED,
    AuxInfo,
    BatchedTerminalOutputs,
    GenerateConfig,
    GenerateInput,
    GenerateOutput,
    GenerateOutputs,
    RoleAddr,
)
from rtp_llm.utils.grpc_host_channel_pool import GrpcHostChannelPool
from rtp_llm.utils.grpc_util import (
    trans_from_tensor,
    trans_option,
    trans_option_cast,
    trans_tensor,
)

MAX_GRPC_TIMEOUT_SECONDS = 3600
RPC_CLEANUP_TIMEOUT_SECONDS = 0.1
RPC_SETTLE_TIMEOUT_SECONDS = 5.0
JsonableOption = Optional[Union[str, Dict[str, Any], bool]]
logger = logging.getLogger(__name__)


def _grpc_status_details(metadata):
    """Read structured error details from mapping and pair-iterable trailers."""
    if metadata is None:
        return None
    getter = getattr(metadata, "get", None)
    if callable(getter):
        return getter("grpc-status-details-bin")
    for key, value in metadata:
        if key == "grpc-status-details-bin":
            return value
    return None


def _selected_pd_separation(
    selected_role: Optional[RoleType],
    generate_config: GenerateConfig,
    enqueued_by_master: bool,
) -> Optional[bool]:
    if selected_role in (RoleType.PREFILL, RoleType.DECODE):
        generate_config.validate_pd_separation()
        return True
    if selected_role == RoleType.PDFUSION:
        return False
    return None


def _engine_reported_finished(outputs: Optional[GenerateOutputs]) -> bool:
    """True when the engine flagged every sub-output of this response as done.

    `finished` comes straight from the engine protobuf (see trans_output), so it
    is the authoritative "generation is over" signal, unlike the renderer-side
    finish_reason which can also fire on renderer-side stop-word truncation
    while the engine keeps generating.
    """
    if outputs is None or not outputs.generate_outputs:
        return False
    if isinstance(outputs.generate_outputs, BatchedTerminalOutputs):
        return True
    return all(bool(out.finished) for out in outputs.generate_outputs)


def _request_completed_normally(trace_state: Any) -> bool:
    """True when renderer or root state proves normal request completion.

    Used to classify a teardown-time GeneratorExit/CancelledError. The renderer
    stops iterating as soon as every sequence has a finish_reason, which fires
    on stop-word truncation too. Context-dependent tokenization can make the
    renderer match a string stop word that the engine's token-level
    stop_words_list misses. The renderer publishes that deliberate completion
    before closing the backend generator. ``settled_ok`` remains a fail-open
    fallback for non-renderer consumers that close only after the root settles.
    """
    if trace_state is None:
        return False
    try:
        return trace_state.renderer_completed is True or trace_state.settled_ok is True
    except Exception:  # noqa: BLE001 - fail-open
        return False


async def _wait_for_rpc_termination(
    response_iterator: Any, timeout_seconds: Optional[float] = None
) -> Any:
    """Waits until grpc.aio has observed the server-side stream termination."""
    try:
        code = getattr(response_iterator, "code", None)
        if code is not None:
            if timeout_seconds is None:
                return await code()
            return await asyncio.wait_for(code(), timeout_seconds)
    except asyncio.TimeoutError:
        pass
    except asyncio.CancelledError:
        # This helper also runs from enqueue()'s finally block. Swallowing the
        # task cancellation there would turn caller cancellation into success.
        raise
    except Exception:  # noqa: BLE001 - span cleanup must stay fail-open
        pass
    return None


async def _read_rpc_response(response_stream: Any) -> Any:
    try:
        return await response_stream.__anext__()
    except StopAsyncIteration:
        return None


async def _settle_client_span_after_rpc(  # noqa: C901 - request-local lifecycle state machine
    response_iterator: Any,
    client_span: Any,
    outputs: Optional[GenerateOutputs],
    abandoned_event: "asyncio.Event",
    active_deadline: Optional[float] = None,
    include_all_sequences: bool = True,
    terminal_read_task: Optional["asyncio.Task[Any]"] = None,
) -> Any:
    """Settle a CLIENT span without letting observation own an active call.

    ``active_deadline`` is the absolute deadline of the underlying gRPC call.
    Once it expires, gRPC is responsible for producing its terminal status;
    only an explicit abandonment transfers cancellation ownership here. A
    missing deadline deliberately means that active observation has no local
    upper bound, matching ``enqueue()``'s no-deadline contract.
    """
    try:
        can_observe_rpc_status = callable(getattr(response_iterator, "code", None))
    except Exception:  # noqa: BLE001 - optional grpc.aio observation
        can_observe_rpc_status = False
    if client_span is None and not abandoned_event.is_set():
        # Without tracing, active consumption only needs the owned EOF read.
        # Observe status after ownership transfers to cleanup, so tracing stays
        # optional without losing trailer protection or bounded cancellation.
        ownership_waiter = asyncio.create_task(abandoned_event.wait())
        try:
            if terminal_read_task is None:
                await ownership_waiter
            else:
                done, _ = await asyncio.wait(
                    {ownership_waiter, terminal_read_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if terminal_read_task in done and not abandoned_event.is_set():
                    return None
        finally:
            if not ownership_waiter.done():
                ownership_waiter.cancel()
                await asyncio.gather(ownership_waiter, return_exceptions=True)
    status = None
    status_task = None
    abandoned_task = None
    cleanup_timed_out = False
    try:
        if can_observe_rpc_status:
            loop = asyncio.get_running_loop()
            status_task = asyncio.create_task(
                _wait_for_rpc_termination(response_iterator)
            )
            abandoned_task = asyncio.create_task(abandoned_event.wait())

            while True:
                if status_task.done():
                    status = status_task.result()
                    break

                if abandoned_event.is_set():
                    # The consumer has handed the transport to this task. Give
                    # cleanup its own bounded window, even if active observation
                    # already ran past the request deadline.
                    cleanup_deadline = loop.time() + RPC_SETTLE_TIMEOUT_SECONDS
                    remaining = max(0.0, cleanup_deadline - loop.time())
                    done, _ = await asyncio.wait({status_task}, timeout=remaining)
                    if done:
                        status = status_task.result()
                    else:
                        try:
                            response_iterator.cancel()
                        except Exception:  # noqa: BLE001 - fail-open cleanup
                            pass
                        done, _ = await asyncio.wait(
                            {status_task}, timeout=RPC_CLEANUP_TIMEOUT_SECONDS
                        )
                        if done:
                            status = status_task.result()
                        else:
                            cleanup_timed_out = True
                    break

                remaining = (
                    active_deadline - loop.time()
                    if active_deadline is not None
                    else None
                )
                wait_set = {status_task, abandoned_task}
                if remaining is None:
                    await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                elif remaining > 0:
                    done, _ = await asyncio.wait(
                        wait_set,
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        # The active consumer still owns the transport. After the
                        # observation deadline, keep waiting for either the real
                        # status or an explicit ownership transfer from aclose().
                        continue
                else:
                    # A configured gRPC deadline should make code() resolve to
                    # DEADLINE_EXCEEDED. Do not add a second local cancellation
                    # at this boundary; wait for that transport terminal state
                    # or for the consumer to abandon ownership.
                    await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
        if client_span is not None:
            _record_client_rpc_status(client_span, status)
            _record_client_span_usage(
                client_span, outputs, include_all_sequences=include_all_sequences
            )
            _record_client_span_latency(client_span, outputs)
            if status == StatusCode.OK or not can_observe_rpc_status:
                client_span.finish()
            elif cleanup_timed_out:
                client_span.finish(error_type="RpcSettlementTimeout")
            else:
                client_span.finish(error_type="RpcError")
        return status
    except asyncio.CancelledError as cancellation:
        if status_task is not None and status_task.done():
            try:
                status = status_task.result()
            except BaseException:  # noqa: BLE001 - preserve task cancellation
                pass
        if client_span is not None:
            _record_client_rpc_status(client_span, status)
            _record_client_span_usage(
                client_span, outputs, include_all_sequences=include_all_sequences
            )
            _record_client_span_latency(client_span, outputs)
            client_span.finish(error=cancellation, error_type="RpcSettlementCancelled")
        if abandoned_event.is_set():
            try:
                response_iterator.cancel()
            except Exception:  # noqa: BLE001 - fail-open cleanup
                pass
        raise
    finally:
        pending_tasks = []
        owned_read = terminal_read_task if abandoned_event.is_set() else None
        for task in (status_task, abandoned_task, owned_read):
            if task is not None and not task.done():
                task.cancel()
                pending_tasks.append(task)
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)


def _consume_settlement_task(task: "asyncio.Task[Any]") -> None:
    try:
        task.result()
    except BaseException:  # noqa: BLE001 - detached cleanup is fail-open
        logging.debug(
            "client span settlement task ended before RPC status", exc_info=True
        )


def _record_client_rpc_status(client_span: Any, status: Any) -> None:
    if client_span is None or status is None:
        return
    try:
        value = getattr(status, "name", None)
        if value:
            client_span.set_attribute(trace_attrs.RPC_RESPONSE_STATUS_CODE, str(value))
    except Exception:  # noqa: BLE001 - fail-open
        pass


def _record_client_span_usage(
    client_span: Any,
    outputs: Optional[GenerateOutputs],
    *,
    include_all_sequences: bool = True,
) -> None:
    """Writes the per-hop token attributes on the gRPC CLIENT span.

    The platform top-bar Total tokens only aggregates caller-side spans (it
    needs a plain client span carrying gen_ai.span.kind=LLM plus total_tokens),
    so the pair is duplicated here for direct deployments without the gateway.
    Full five-key set (semconv + legacy aliases, mirroring
    telemetry::setUsageTokenAttributes): the tokens tooltip reads
    prompt_tokens/completion_tokens, not total. Fail-open; a span already
    finished drops these writes.
    """
    if client_span is None:
        return
    try:
        aux_infos = (
            [out.aux_info for out in outputs.generate_outputs]
            if outputs is not None
            else []
        )
        _record_client_aux_usage(
            client_span, aux_infos, include_all_sequences=include_all_sequences
        )
    except Exception:  # noqa: BLE001 - fail-open
        pass


def _record_client_aux_usage(
    client_span: Any, aux_infos: Any, *, include_all_sequences: bool = True
) -> None:
    """Shared token rules for converted outputs and in-memory batch protobufs."""
    if client_span is None:
        return
    try:
        if not aux_infos:
            return
        if not include_all_sequences:
            aux_infos = aux_infos[:1]
        input_len = aux_infos[0].input_len
        if (
            input_len <= 0
            or any(aux.input_len != input_len for aux in aux_infos)
            or any(aux.output_len <= 0 for aux in aux_infos)
        ):
            return
        output_len = sum(aux.output_len for aux in aux_infos)
        client_span.set_attribute(trace_attrs.GEN_AI_SPAN_KIND, "LLM")
        client_span.set_attribute(trace_attrs.GEN_AI_USAGE_INPUT_TOKENS, input_len)
        client_span.set_attribute(trace_attrs.GEN_AI_USAGE_OUTPUT_TOKENS, output_len)
        client_span.set_attribute(trace_attrs.GEN_AI_USAGE_PROMPT_TOKENS, input_len)
        client_span.set_attribute(
            trace_attrs.GEN_AI_USAGE_COMPLETION_TOKENS, output_len
        )
        client_span.set_attribute(
            trace_attrs.GEN_AI_USAGE_TOTAL_TOKENS, input_len + output_len
        )
    except Exception:  # noqa: BLE001 - fail-open
        pass


def _record_client_span_latency(
    client_span: Any, outputs: Optional[GenerateOutputs]
) -> None:
    """Writes Engine TTFT/TPOT on one physical engine CLIENT span.

    Multi-return (n>1) is served by a single physical stream, so every sequence
    shares the prefill that commits the first token: Engine TTFT is written only
    when all sequences agree on it. The per-token decode interval, by contrast,
    is per-sequence and has no unambiguous stream-level value, so Engine TPOT is
    restricted to single-sequence streams instead of silently publishing
    sequence 0 as if it described the whole span.
    """
    if client_span is None:
        return
    try:
        aux_infos = (
            [out.aux_info for out in outputs.generate_outputs]
            if outputs is not None
            else []
        )
        _record_client_aux_latency(client_span, aux_infos)
    except Exception:  # noqa: BLE001 - fail-open
        pass


def _record_client_aux_latency(client_span: Any, aux_infos: Any) -> None:
    if client_span is None:
        return
    try:
        if not aux_infos:
            return
        if any(
            not isinstance(aux.output_len, int)
            or isinstance(aux.output_len, bool)
            or aux.output_len <= 0
            for aux in aux_infos
        ):
            return
        ttft_ms = aux_infos[0].first_token_cost_time
        if (
            not isinstance(ttft_ms, (int, float))
            or isinstance(ttft_ms, bool)
            or not math.isfinite(float(ttft_ms))
            or ttft_ms <= 0
            or any(aux.first_token_cost_time != ttft_ms for aux in aux_infos)
        ):
            return
        client_span.set_attribute(
            trace_attrs.RTP_LLM_ENGINE_TIME_TO_FIRST_TOKEN_MS, float(ttft_ms)
        )

        if len(aux_infos) != 1:
            return
        output_len = aux_infos[0].output_len
        cost_ms = aux_infos[0].cost_time
        if (
            output_len > 1
            and isinstance(cost_ms, (int, float))
            and not isinstance(cost_ms, bool)
            and math.isfinite(float(cost_ms))
            and cost_ms >= ttft_ms
        ):
            client_span.set_attribute(
                trace_attrs.RTP_LLM_ENGINE_TIME_PER_OUTPUT_TOKEN_MS,
                float(cost_ms - ttft_ms) / (output_len - 1),
            )
    except Exception:  # noqa: BLE001 - fail-open
        pass


def _finish_batch_item_spans(item_spans, inputs, response, failure, conversion_index):
    """Observe the complete wire response without re-running business conversion."""
    valid_response = response is not None and len(response.results) == len(inputs)
    for i, span in enumerate(item_spans):
        if span is None:
            continue
        item_error = None
        error_type = ""
        try:
            if valid_response:
                result_pb = response.results[i]
                error = (
                    result_pb.error_info
                    if result_pb.HasField("error_info")
                    else result_pb.final_output.error_info
                )
                if error.error_code != ErrorCodePB.NONE_ERROR or error.error_message:
                    error_type = "BusinessError"
                    # ErrorCodePB is a lossy wire enum, not the internal ErrorCode
                    # recorded by the backend in rtp_llm.error.code.
                elif i == conversion_index:
                    item_error = failure
                else:
                    output_pb = result_pb.final_output.flatten_output
                    # Missing or incomplete aux info cannot establish per-sequence usage.
                    if len(output_pb.aux_info) == len(output_pb.finished):
                        aux_infos = output_pb.aux_info
                        _record_client_aux_usage(
                            span,
                            aux_infos,
                            include_all_sequences=not inputs[
                                i
                            ].generate_config.has_num_beams(),
                        )
                        _record_client_aux_latency(
                            span,
                            [
                                AuxInfo(
                                    input_len=aux.input_len,
                                    output_len=aux.output_len,
                                    cost_time=aux.cost_time_us / 1000.0,
                                    first_token_cost_time=aux.first_token_cost_time_us
                                    / 1000.0,
                                )
                                for aux in aux_infos
                            ],
                        )
            elif response is not None:
                error_type = "InvalidResponse"
            elif conversion_index is not None and i != conversion_index:
                error_type = "NotSubmitted"
            else:
                item_error = failure
                if isinstance(failure, asyncio.CancelledError):
                    error_type = "Cancelled"
        except Exception:  # noqa: BLE001 - preserve the business outcome
            logging.debug("batch item trace extraction failed", exc_info=True)
        finally:
            try:
                span.finish(error=item_error, error_type=error_type)
            except Exception:  # noqa: BLE001 - finish the remaining items as well
                logging.debug("batch item trace cleanup failed", exc_info=True)


def _format_host_port(host: str, port: int) -> str:
    port = int(port)
    if not host or port < 1 or port > 65535:
        raise ValueError(f"invalid grpc address host={host}, port={port}")
    if host[0] == "[" or host[-1] == "]":
        if host[0] == "[" and host[-1] == "]":
            return f"{host}:{port}"
        raise ValueError(f"invalid bracketed grpc host: {host}")
    if ":" in host:
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def _split_host_port(address: str) -> tuple[str, int]:
    if address.startswith("["):
        close_pos = address.find("]")
        if (
            close_pos == -1
            or close_pos + 1 >= len(address)
            or address[close_pos + 1] != ":"
        ):
            raise ValueError(f"invalid grpc address: {address}")
        host = address[1:close_pos]
        port_text = address[close_pos + 2 :]
    else:
        if ":" not in address:
            raise ValueError(f"invalid grpc address: {address}")
        host, port_text = address.rsplit(":", 1)
    try:
        port = int(port_text)
    except ValueError as error:
        raise ValueError(f"invalid grpc address: {address}") from error
    if not host or port < 1 or port > 65535:
        raise ValueError(f"invalid grpc address: {address}")
    return host, port


class StreamState:
    def __init__(self):
        self.cached_logits_dict = {}
        self.seen_output = False
        self.prefill_aux_info_observed = False


def _validate_tensor_payload_fields(tensor: TensorPB) -> None:
    # trans_tensor validates only the payload selected by data_type.
    dtype = tensor.data_type
    if dtype != TensorPB.FP32 and tensor.fp32_data:
        field = "fp32_data"
    elif dtype != TensorPB.INT32 and tensor.int32_data:
        field = "int32_data"
    elif dtype != TensorPB.FP16 and tensor.fp16_data:
        field = "fp16_data"
    elif dtype != TensorPB.BF16 and tensor.bf16_data:
        field = "bf16_data"
    else:
        return
    raise ValueError(f"unexpected non-empty {field} for data_type={dtype}")


def _validate_prefill_only_response(
    input_py: GenerateInput, outputs_pb: GenerateOutputsPB, stream_state: StreamState
) -> None:
    if not input_py.generate_config.is_prefill_only():
        return

    output_pb = outputs_pb.flatten_output
    if output_pb.HasField("output_ids"):
        # Validate raw tensors before trans_output skips scalar/empty frames.
        # Reuse normal tensor decoding, including the legacy empty sentinel.
        tensor = output_pb.output_ids
        try:
            _validate_tensor_payload_fields(tensor)
            token_count = trans_tensor(tensor).numel()
            violation = (
                f"output_ids contains {token_count} tokens" if token_count else None
            )
        except (ValueError, RuntimeError) as error:
            violation = f"invalid output_ids: {error}"
        if violation is not None:
            logger.error(
                "prefill-only response contract violation: request_id=%s, %s",
                input_py.request_id,
                violation,
            )
            raise FtRuntimeException(
                ExceptionType.EXECUTION_EXCEPTION,
                f"prefill-only request [{input_py.request_id}] received {violation}",
            )

    aux_infos = output_pb.aux_info
    if not aux_infos:
        return

    stream_state.prefill_aux_info_observed = True
    for index, aux_info in enumerate(aux_infos):
        if aux_info.output_len != 0:
            logger.error(
                "prefill-only response contract violation: request_id=%s, "
                "aux_info[%s].output_len=%s; backend generated tokens",
                input_py.request_id,
                index,
                aux_info.output_len,
            )
            raise FtRuntimeException(
                ExceptionType.EXECUTION_EXCEPTION,
                f"prefill-only request [{input_py.request_id}] received "
                f"aux_info[{index}].output_len={aux_info.output_len}; the backend "
                "generated tokens and may not support GenerateConfigPB.prefill_only",
            )


def _validate_prefill_only_completed(
    input_py: GenerateInput, stream_state: StreamState
) -> None:
    if (
        input_py.generate_config.is_prefill_only()
        and input_py.generate_config.aux_info
        and not stream_state.prefill_aux_info_observed
    ):
        logger.error(
            "prefill-only capability verification failed: request_id=%s "
            "completed without aux_info",
            input_py.request_id,
        )
        raise FtRuntimeException(
            ExceptionType.EXECUTION_EXCEPTION,
            f"prefill-only request [{input_py.request_id}] completed without "
            "aux_info; the backend capability cannot be verified and it may not "
            "support GenerateConfigPB.prefill_only",
        )


def _is_finished_response(outputs_pb: GenerateOutputsPB) -> bool:
    finished = outputs_pb.flatten_output.finished
    return bool(finished) and all(finished)


_RPC_ERROR_CODE_OVERRIDES = {
    ErrorCodePB.MALLOC_FAILED: ExceptionType.MALLOC_ERROR,
    # Legacy worker-status lookup errors share the frontend routing lookup category.
    ErrorCodePB.GET_PART_NODE_STATUS_FAILED: ExceptionType.GET_HOST_FAILED,
    ErrorCodePB.GET_ALL_NODE_STATUS_FAILED: ExceptionType.GET_HOST_FAILED,
    # Preserve the legacy client-facing cancellation code instead of mapping to
    # the distinct internal ExceptionType.CANCELLED member by name.
    ErrorCodePB.CANCELLED: ExceptionType.CANCELLED_ERROR,
    # The protobuf enum uses single-L CANCELED while ExceptionType uses CANCELLED.
    ErrorCodePB.P2P_CONNECTOR_WORKER_READ_CANCELED: (
        ExceptionType.P2P_CONNECTOR_WORKER_READ_CANCELLED
    ),
}


def _rpc_error_code_name(error_code: int) -> str:
    try:
        return ErrorCodePB.Name(error_code)
    except ValueError:
        return f"UNRECOGNIZED_ERROR_CODE_{error_code}"


def _trans_rpc_error_code(error_code: int) -> ExceptionType:
    if error_code in _RPC_ERROR_CODE_OVERRIDES:
        return _RPC_ERROR_CODE_OVERRIDES[error_code]
    try:
        return ExceptionType[_rpc_error_code_name(error_code)]
    except KeyError:
        return ExceptionType.UNKNOWN_ERROR


def trans_role_type(role_type: RoleType) -> RoleAddrPB.RoleType:
    """Map the frontend role to the original RoleAddrPB field-1 enum.

    Keep this explicit instead of depending on the numeric values of two
    independently generated enums remaining aligned.
    """
    if role_type == RoleType.PDFUSION:
        return RoleAddrPB.RoleType.PDFUSION
    if role_type == RoleType.PREFILL:
        return RoleAddrPB.RoleType.PREFILL
    if role_type == RoleType.DECODE:
        return RoleAddrPB.RoleType.DECODE
    if role_type == RoleType.VIT:
        return RoleAddrPB.RoleType.VIT
    if role_type == RoleType.FRONTEND:
        return RoleAddrPB.RoleType.FRONTEND
    raise ValueError(f"unsupported role type: {role_type!r}")


def _trans_jsonable_option(
    option_pb: StringValue, name: str, value: JsonableOption
) -> None:
    """Serialize structured config exactly once at the protobuf boundary."""
    if value is None:
        return
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError) as e:
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                f"{name} must be serializable as JSON: {str(e)}",
            ) from e
    option_pb.value = value


def _trans_jsonable_options(
    config_pb: GenerateConfigPB, config: GenerateConfig
) -> None:
    _trans_jsonable_option(config_pb.json_schema, "json_schema", config.json_schema)
    _trans_jsonable_option(config_pb.regex, "regex", config.regex)
    _trans_jsonable_option(config_pb.ebnf, "ebnf", config.ebnf)
    _trans_jsonable_option(
        config_pb.structural_tag, "structural_tag", config.structural_tag
    )


def trans_input(input_py: GenerateInput, *, selected_vit: Optional[RoleAddr] = None):
    input_pb = GenerateInputPB()
    input_pb.request_id = input_py.request_id
    input_pb.enqueued_by_master = bool(getattr(input_py, "enqueued_by_master", False))
    expansion = input_py.mm_token_expansion
    if expansion is not None:
        input_pb.token_ids.extend(expansion.token_ids)
        input_pb.multimodal_token_layout.SetInParent()
        cache_spans = dict(expansion.cache_spans)
        for offset, length in expansion.spans:
            span = input_pb.multimodal_token_layout.spans.add(
                offset=offset, length=length
            )
            if offset in cache_spans:
                span.row_hashes.extend(cache_spans[offset])
    else:
        input_pb.token_ids.extend(input_py.token_ids.reshape(-1).tolist())
    prepared = getattr(input_py, "v41_inputs", None)
    if prepared is not None:
        typed = input_pb.v41_inputs
        typed.schema_version = 1
        typed.token_types.extend(prepared.token_types)
        typed.image_mask.extend(prepared.image_mask.tolist())
        for image in prepared.images:
            target = typed.images.add()
            target.start, target.n_vit_h, target.n_vit_w = (
                image.start,
                image.n_vit_h,
                image.n_vit_w,
            )
            target.types.extend(image.types.tolist())
            target.patches.CopyFrom(trans_from_tensor(image.patches))
            target.content_sha256 = image.content_sha256
            target.processor_identity = image.processor_identity
    input_pb.start_time = int(time.time() * 1_000_000)
    input_pb.group_size = input_py.group_size
    if hasattr(input_py, "group_id") and input_py.group_id != -1:
        input_pb.group_id.value = input_py.group_id

    request_info = getattr(input_py, "request_info", None)
    if request_info is not None:
        input_pb.request_info.frontend_ip = (
            getattr(request_info, "frontend_ip", "") or ""
        )
        input_pb.request_info.dash_ip = getattr(request_info, "dash_ip", "") or ""
        input_pb.request_info.trace_id = getattr(request_info, "trace_id", "") or ""
        input_pb.request_info.request_id = getattr(request_info, "request_id", "") or ""
        input_pb.request_info.source_role = (
            getattr(request_info, "source_role", "") or ""
        )
    if not input_pb.request_info.trace_id:
        input_pb.request_info.trace_id = str(
            input_py.generate_config.trace_id
            or extract_trace_id(getattr(input_py, "headers", None))
            or ""
        )
    if not input_pb.request_info.request_id:
        input_pb.request_info.request_id = extract_correlation_request_id(
            getattr(input_py, "headers", None)
        ) or str(input_pb.request_info.trace_id or input_py.request_id)

    trace_state = CURRENT_TRACE_STATE.get()
    server_context = trace_state.server_context if trace_state is not None else None
    if server_context is not None:
        carrier = dict(inject_context_to_metadata(server_context))
        traceparent = carrier.get("traceparent", "")
        if traceparent:
            input_pb.request_info.trace_context.traceparent = traceparent
            tracestate = carrier.get("tracestate", "")
            if tracestate:
                input_pb.request_info.trace_context.tracestate = tracestate

    trans_multimodal_input(input_py, input_pb, input_py.generate_config, selected_vit)
    # Preserve main's regular GenerateConfig validation at the RPC boundary,
    # then assert (without mutating) that the request entrypoint prepared grammar.
    input_py.generate_config.validate()
    validate_engine_ready(input_py.generate_config)

    generate_config_pb = input_pb.generate_config
    generate_config_pb.aux_info.value = input_py.generate_config.aux_info
    generate_config_pb.max_new_tokens = input_py.generate_config.max_new_tokens
    generate_config_pb.prefill_only = input_py.generate_config.is_prefill_only()
    generate_config_pb.max_thinking_tokens = (
        input_py.generate_config.max_thinking_tokens
    )
    generate_config_pb.begin_think_token_ids.extend(
        input_py.generate_config.begin_think_token_ids
    )
    generate_config_pb.end_think_token_ids.extend(
        input_py.generate_config.end_think_token_ids
    )
    generate_config_pb.in_think_mode = input_py.generate_config.in_think_mode
    generate_config_pb.thinking_mode = int(input_py.generate_config.thinking_mode)
    generate_config_pb.num_beams = input_py.generate_config.num_beams
    generate_config_pb.variable_num_beams.extend(
        input_py.generate_config.variable_num_beams
    )
    generate_config_pb.num_return_sequences = (
        input_py.generate_config.num_return_sequences
    )
    generate_config_pb.min_new_tokens = input_py.generate_config.min_new_tokens
    generate_config_pb.top_k = input_py.generate_config.top_k
    generate_config_pb.top_p = input_py.generate_config.top_p
    generate_config_pb.temperature = input_py.generate_config.temperature
    generate_config_pb.sp_edit = input_py.generate_config.sp_edit
    generate_config_pb.force_disable_sp_run = (
        input_py.generate_config.force_disable_sp_run
    )
    generate_config_pb.force_sp_accept = input_py.generate_config.force_sp_accept
    generate_config_pb.repetition_penalty = input_py.generate_config.repetition_penalty
    generate_config_pb.presence_penalty = input_py.generate_config.presence_penalty
    generate_config_pb.frequency_penalty = input_py.generate_config.frequency_penalty
    generate_config_pb.do_sample = input_py.generate_config.do_sample
    trans_option(generate_config_pb, input_py.generate_config, "no_repeat_ngram_size")
    trans_option(generate_config_pb, input_py.generate_config, "random_seed")
    trans_option(generate_config_pb, input_py.generate_config, "top_p_decay")
    trans_option(generate_config_pb, input_py.generate_config, "top_p_min")
    trans_option(generate_config_pb, input_py.generate_config, "top_p_reset_ids")
    _trans_jsonable_options(generate_config_pb, input_py.generate_config)
    trans_option(generate_config_pb, input_py.generate_config, "adapter_name")
    trans_option_cast(
        generate_config_pb, input_py.generate_config, "task_id", functools.partial(str)
    )

    generate_config_pb.select_tokens_id.extend(
        input_py.generate_config.select_tokens_id
    )
    generate_config_pb.calculate_loss = input_py.generate_config.calculate_loss
    generate_config_pb.return_logits = input_py.generate_config.return_logits
    if input_py.generate_config.logits_index is not None:
        generate_config_pb.logits_index.value = input_py.generate_config.logits_index
    generate_config_pb.return_prompt_logits = (
        input_py.generate_config.return_prompt_logits
    )
    generate_config_pb.prompt_logits_top_k = (
        input_py.generate_config.prompt_logits_top_k
    )
    generate_config_pb.prompt_logits_start = (
        input_py.generate_config.prompt_logits_start
    )
    generate_config_pb.prompt_logits_end = input_py.generate_config.prompt_logits_end
    generate_config_pb.return_target_logprob = (
        input_py.generate_config.return_target_logprob
    )
    generate_config_pb.return_incremental = input_py.generate_config.return_incremental
    generate_config_pb.return_hidden_states = (
        input_py.generate_config.return_hidden_states
    )
    generate_config_pb.return_all_hidden_states = (
        input_py.generate_config.return_all_hidden_states
    )
    generate_config_pb.capture_hidden_states = (
        input_py.generate_config.capture_hidden_states
    )
    generate_config_pb.hidden_states_cut_dim = (
        input_py.generate_config.hidden_states_cut_dim
    )
    generate_config_pb.normalized_hidden_states = (
        input_py.generate_config.normalized_hidden_states
    )
    generate_config_pb.is_streaming = input_py.generate_config.is_streaming
    generate_config_pb.frontend_metric_streaming = (
        input_py.generate_config.frontend_metric_streaming
    )
    generate_config_pb.timeout_ms = input_py.generate_config.timeout_ms
    if input_py.generate_config.sp_advice_prompt_token_ids:
        generate_config_pb.sp_advice_prompt_token_ids.extend(
            input_py.generate_config.sp_advice_prompt_token_ids
        )
    generate_config_pb.return_cum_log_probs = (
        input_py.generate_config.return_cum_log_probs
    )
    # dual-write: legacy bool (true if any probs requested) + new int32 mode (offset 1)
    _rapm = input_py.generate_config.return_all_probs
    generate_config_pb.return_all_probs = _rapm != ReturnAllProbsMode.NONE
    generate_config_pb.return_all_probs_mode = _rapm + 1
    generate_config_pb.return_logprobs = input_py.generate_config.return_logprobs
    generate_config_pb.top_logprobs = input_py.generate_config.top_logprobs
    generate_config_pb.return_softmax_probs = (
        input_py.generate_config.return_softmax_probs
    )
    generate_config_pb.can_use_pd_separation = (
        input_py.generate_config.can_use_pd_separation
    )
    generate_config_pb.gen_timeline = input_py.generate_config.gen_timeline
    generate_config_pb.profile_light = input_py.generate_config.profile_light
    generate_config_pb.profile_step = input_py.generate_config.profile_step
    generate_config_pb.profile_trace_name = input_py.generate_config.profile_trace_name
    generate_config_pb.global_request_id = input_py.generate_config.global_request_id
    generate_config_pb.unique_key = input_py.generate_config.unique_key
    generate_config_pb.ignore_eos = input_py.generate_config.ignore_eos
    generate_config_pb.reuse_cache = input_py.generate_config.reuse_cache
    generate_config_pb.enable_memory_cache = (
        input_py.generate_config.enable_memory_cache
    )
    generate_config_pb.enable_device_cache = (
        input_py.generate_config.enable_device_cache
    )
    generate_config_pb.enable_remote_cache = (
        input_py.generate_config.enable_remote_cache
    )
    generate_config_pb.enable_disk_cache = input_py.generate_config.enable_disk_cache
    if input_py.generate_config.enable_p2p_writeback is not None:
        generate_config_pb.enable_p2p_writeback.value = (
            input_py.generate_config.enable_p2p_writeback
        )
    trans_option_cast(
        generate_config_pb, input_py.generate_config, "trace_id", functools.partial(str)
    )
    trans_option(generate_config_pb, input_py.generate_config, "group_timeout")

    for i in range(len(input_py.generate_config.stop_words_list)):
        stop_words = generate_config_pb.stop_words_list.rows.add()
        stop_words.values.extend(input_py.generate_config.stop_words_list[i])

    # 生成式推荐：组合 token 约束
    generate_config_pb.combo_token_size = input_py.generate_config.combo_token_size
    generate_config_pb.enable_cross_sequence_ban = (
        input_py.generate_config.enable_cross_sequence_ban
    )
    generate_config_pb.cross_seq_diverge_start_combo = (
        input_py.generate_config.cross_seq_diverge_start_combo
    )
    for i in range(len(input_py.generate_config.banned_combo_token_ids)):
        banned_combo = generate_config_pb.banned_combo_token_ids.rows.add()
        banned_combo.values.extend(input_py.generate_config.banned_combo_token_ids[i])

    for role_addr in input_py.generate_config.role_addrs:
        role_addr_pb = RoleAddrPB()
        proto_role = trans_role_type(role_addr.role)
        # Dual-write the original enum at field 1 and the string extension so
        # both old and new engines decode role addresses during rolling upgrade.
        role_addr_pb.role = proto_role
        role_addr_pb.role_str = role_addr.role.name
        role_addr_pb.ip = role_addr.ip
        role_addr_pb.http_port = role_addr.http_port
        role_addr_pb.grpc_port = role_addr.grpc_port

        generate_config_pb.role_addrs.append(role_addr_pb)

    return input_pb


def _make_multimodal_inputs_pb(input_pb: GenerateInputPB) -> MultimodalInputsPB:
    mm_inputs_pb = MultimodalInputsPB()
    mm_inputs_pb.CopyFrom(input_pb.multimodal_request)
    mm_inputs_pb.request_id = input_pb.request_id
    mm_inputs_pb.multimodal_inputs.extend(input_pb.multimodal_inputs)
    return mm_inputs_pb


def get_multimodal_preprocess_value(
    value: Optional[Union[int, float]], default: Union[int, float]
) -> Union[int, float]:
    if value is not None and value != -1:
        return value
    else:
        return default


def _verified_vit(input_py: GenerateInput, role_addr, resolved_inputs=None) -> bool:
    verified = input_py.greennet_verified_vit
    return (
        verified is not None
        and verified[:2] == (role_addr.ip, role_addr.grpc_port)
        and verified[2]
        == tuple(dict.fromkeys(multimodal_cache_keys(input_py, resolved_inputs)))
    )


def trans_multimodal_input(
    input_py: GenerateInput,
    input_pb: GenerateInputPB,
    generate_config: GenerateConfig,
    selected_vit: Optional[RoleAddr] = None,
):
    if not input_py.mm_inputs:
        return

    multimodal = input_pb.multimodal_request
    multimodal.request_id = input_pb.request_id
    input_pb.multimodal_inputs.extend(iter_multimodal_inputs(input_py, generate_config))
    if input_py.greennet_verified_vit:
        # Master may enqueue this protobuf before the final role_addrs are populated.
        # For a direct model RPC, the client sends to the first listed ViT.
        vit = selected_vit or next(
            (addr for addr in generate_config.role_addrs if addr.role == RoleType.VIT),
            None,
        )
        if vit is not None and _verified_vit(input_py, vit, input_pb.multimodal_inputs):
            multimodal.frontend_inspection_verified = True
    if input_py.deferred_inspection:
        multimodal.inspection_ticket = input_py.deferred_inspection[2]
    region = input_py.headers.get("region")
    if region:
        multimodal.region = region
    write_inspection_context(multimodal, input_py.headers)


def iter_multimodal_inputs(input_py: GenerateInput, generate_config: GenerateConfig):
    """Resolve preprocessing identically for inference and routing, one input at a time."""
    resized_shape = [-1, -1]
    if generate_config.resized_shape:
        if len(generate_config.resized_shape) != 2:
            logging.info(
                "Resized shape must be a list with 2 positive int, refering width and height"
            )
        else:
            resized_shape = generate_config.resized_shape
    for mm_input in input_py.mm_inputs:
        mm_input_pb = MultimodalInputPB()
        mm_input_pb.multimodal_url = mm_input.url
        mm_input_pb.multimodal_type = mm_input.mm_type
        mm_preprocess_config_pb = mm_input_pb.mm_preprocess_config
        mm_preprocess_config_pb.width = get_multimodal_preprocess_value(
            mm_input.mm_preprocess_config.width, resized_shape[0]
        )
        mm_preprocess_config_pb.height = get_multimodal_preprocess_value(
            mm_input.mm_preprocess_config.height, resized_shape[1]
        )
        mm_preprocess_config_pb.min_pixels = get_multimodal_preprocess_value(
            generate_config.min_pixels, mm_input.mm_preprocess_config.min_pixels
        )
        mm_preprocess_config_pb.max_pixels = get_multimodal_preprocess_value(
            generate_config.max_pixels, mm_input.mm_preprocess_config.max_pixels
        )
        fps = get_multimodal_preprocess_value(
            generate_config.fps, mm_input.mm_preprocess_config.fps
        )
        mm_preprocess_config_pb.fps = fps
        mm_preprocess_config_pb.min_frames = get_multimodal_preprocess_value(
            generate_config.min_frames, mm_input.mm_preprocess_config.min_frames
        )
        mm_preprocess_config_pb.max_frames = get_multimodal_preprocess_value(
            generate_config.max_frames, mm_input.mm_preprocess_config.max_frames
        )
        mm_preprocess_config_pb.crop_positions.extend(
            generate_config.crop_positions
            if generate_config.crop_positions is not None
            else mm_input.mm_preprocess_config.crop_positions
        )
        mm_preprocess_config_pb.mm_timeout_ms = get_multimodal_preprocess_value(
            generate_config.mm_timeout_ms, mm_input.mm_preprocess_config.mm_timeout_ms
        )
        mm_preprocess_config_pb.max_long_side_pixel = int(
            get_multimodal_preprocess_value(
                generate_config.max_long_side_pixel,
                getattr(mm_input.mm_preprocess_config, "max_long_side_pixel", -1),
            )
        )
        yield mm_input_pb


def multimodal_cache_keys(input_py: GenerateInput, resolved_inputs=None) -> list[str]:
    from rtp_llm.multimodal.multimodal_util import trans_config
    from rtp_llm.ops import MultimodalInput

    keys = []
    if resolved_inputs is None:
        resolved_inputs = iter_multimodal_inputs(input_py, input_py.generate_config)
    for original, item in zip(input_py.mm_inputs, resolved_inputs):
        if not item.multimodal_url or (
            original.tensor is not None and original.tensor.numel() > 0
        ):
            return []
        # Use the worker's protobuf conversion so sentinel values produce
        # identical cache keys on the frontend and ViT worker.
        resolved = trans_config(item.mm_preprocess_config)
        keys.append(
            MultimodalInput(
                item.multimodal_url, item.multimodal_type, original.tensor, resolved
            ).cache_key()
        )
    return keys


def _trans_frontend_metric_envelope(outputs_pb: GenerateOutputsPB) -> GenerateOutputs:
    """Decode wrapper-level private metrics even when the payload is empty."""
    return GenerateOutputs(
        frontend_metric_only=bool(outputs_pb.frontend_metric_only),
        frontend_sp_tpot_samples=[
            (int(sample.sequence_id), float(sample.tpot_us))
            for sample in outputs_pb.frontend_sp_tpot_samples
        ],
        frontend_input_len=(
            int(outputs_pb.frontend_input_len.value)
            if outputs_pb.HasField("frontend_input_len")
            else None
        ),
        frontend_output_len=(
            int(outputs_pb.frontend_output_len.value)
            if outputs_pb.HasField("frontend_output_len")
            else None
        ),
        frontend_context_token_num=(
            int(outputs_pb.frontend_context_token_num.value)
            if outputs_pb.HasField("frontend_context_token_num")
            else None
        ),
        frontend_context_token_num_with_cache=(
            int(outputs_pb.frontend_context_token_num_with_cache.value)
            if outputs_pb.HasField("frontend_context_token_num_with_cache")
            else None
        ),
        frontend_context_execute_time_us=(
            int(outputs_pb.frontend_context_execute_time_us.value)
            if outputs_pb.HasField("frontend_context_execute_time_us")
            else None
        ),
        frontend_context_execute_time_with_cache_us=(
            int(outputs_pb.frontend_context_execute_time_with_cache_us.value)
            if outputs_pb.HasField("frontend_context_execute_time_with_cache_us")
            else None
        ),
        frontend_generate_token_num=(
            int(outputs_pb.frontend_generate_token_num.value)
            if outputs_pb.HasField("frontend_generate_token_num")
            else None
        ),
        frontend_generate_execute_time_us=(
            int(outputs_pb.frontend_generate_execute_time_us.value)
            if outputs_pb.HasField("frontend_generate_execute_time_us")
            else None
        ),
        frontend_speculative_verify_rounds=(
            int(outputs_pb.frontend_speculative_verify_rounds.value)
            if outputs_pb.HasField("frontend_speculative_verify_rounds")
            else None
        ),
        frontend_speculative_accepted_token_num=(
            int(outputs_pb.frontend_speculative_accepted_token_num.value)
            if outputs_pb.HasField("frontend_speculative_accepted_token_num")
            else None
        ),
        frontend_speculative_proposed_draft_tokens=(
            int(outputs_pb.frontend_speculative_proposed_draft_tokens.value)
            if outputs_pb.HasField("frontend_speculative_proposed_draft_tokens")
            else None
        ),
    )


def trans_output(
    input_py: GenerateInput,
    outputs_pb: GenerateOutputsPB,
    stream_state: StreamState,
    response_role_addrs=None,
) -> GenerateOutputs:
    if not outputs_pb.frontend_metric_only:
        _validate_prefill_only_response(input_py, outputs_pb, stream_state)
    logging.debug("outputs_pb = %s", outputs_pb)
    output_pb = outputs_pb.flatten_output
    num_outputs = len(output_pb.finished)
    outputs_py = _trans_frontend_metric_envelope(outputs_pb)

    if num_outputs == 0:
        return outputs_py

    first_output = not stream_state.seen_output
    if not outputs_py.frontend_metric_only:
        stream_state.seen_output = True

    logits_index = input_py.generate_config.logits_index
    aux_info_flag = input_py.generate_config.aux_info

    def trans_optional_compact_tensor(tensor_pb, dtype):
        shape = list(tensor_pb.shape)
        if not shape:
            return None
        if any(dim == 0 for dim in shape):
            return torch.empty(shape, dtype=dtype)
        return trans_tensor(tensor_pb)

    all_output_ids = (
        trans_tensor(output_pb.output_ids)
        if output_pb.HasField("output_ids")
        and (len(output_pb.output_ids.shape) > 0 and output_pb.output_ids.shape[0] > 0)
        else None
    )
    # Keep the wire batch intact for terminal multi-sequence responses. Checking
    # both the config and actual fields prevents discarding optional outputs.
    config = input_py.generate_config
    if (
        first_output
        and not config.is_streaming
        and config.has_num_beams()
        and config.num_return_sequences > 1
        and not aux_info_flag
        and not stream_state.cached_logits_dict
        and all(output_pb.finished)
        and all_output_ids is not None
        and all_output_ids.dim() == 3
        and all_output_ids.shape[0] == num_outputs
        and all_output_ids.shape[1] == 1
        and not output_pb.HasField("prompt_logits")
        and not any(
            output_pb.HasField(name)
            and getattr(output_pb, name).shape
            and getattr(output_pb, name).shape[0] > 0
            for name in (
                "hidden_states",
                "all_hidden_states",
                "loss",
                "logits",
                "all_probs",
                "custom_output",
            )
        )
    ):
        outputs_py.generate_outputs = BatchedTerminalOutputs(
            all_output_ids, input_py.token_ids.reshape(1, -1)
        )
        return outputs_py
    all_hidden_states = (
        trans_tensor(output_pb.hidden_states)
        if output_pb.HasField("hidden_states")
        and len(output_pb.hidden_states.shape) > 0
        and output_pb.hidden_states.shape[0] > 0
        else None
    )
    all_all_hidden_states = (
        trans_tensor(output_pb.all_hidden_states)
        if output_pb.HasField("all_hidden_states")
        and len(output_pb.all_hidden_states.shape) > 0
        and output_pb.all_hidden_states.shape[0] > 0
        else None
    )
    all_loss = (
        trans_tensor(output_pb.loss)
        if output_pb.HasField("loss")
        and len(output_pb.loss.shape) > 0
        and output_pb.loss.shape[0] > 0
        else None
    )
    all_logits = (
        trans_tensor(output_pb.logits)
        if output_pb.HasField("logits")
        and len(output_pb.logits.shape) > 0
        and output_pb.logits.shape[0] > 0
        else None
    )
    all_all_probs = (
        trans_tensor(output_pb.all_probs)
        if output_pb.HasField("all_probs")
        and len(output_pb.all_probs.shape) > 0
        and output_pb.all_probs.shape[0] > 0
        else None
    )
    all_custom_output = (
        trans_tensor(output_pb.custom_output)
        if output_pb.HasField("custom_output")
        and len(output_pb.custom_output.shape) > 0
        and output_pb.custom_output.shape[0] > 0
        else None
    )

    prompt_logits_data = None
    if output_pb.HasField("prompt_logits") and output_pb.prompt_logits.HasField(
        "topk_logprobs"
    ):
        pl_pb = output_pb.prompt_logits
        prompt_logits_data = {
            "topk_logprobs": trans_tensor(pl_pb.topk_logprobs),
            "topk_token_ids": trans_tensor(pl_pb.topk_token_ids),
            "target_logprobs": (
                trans_tensor(pl_pb.target_logprobs)
                if pl_pb.HasField("target_logprobs")
                else None
            ),
            "start_pos": pl_pb.start_pos,
            "end_pos": pl_pb.end_pos,
        }
    all_token_logprobs = (
        trans_optional_compact_tensor(output_pb.token_logprobs, torch.float32)
        if output_pb.HasField("token_logprobs")
        else None
    )
    all_top_logprob_token_ids = (
        trans_optional_compact_tensor(output_pb.top_logprob_token_ids, torch.int32)
        if output_pb.HasField("top_logprob_token_ids")
        else None
    )
    all_top_logprobs = (
        trans_optional_compact_tensor(output_pb.top_logprobs, torch.float32)
        if output_pb.HasField("top_logprobs")
        else None
    )

    logprobs_offsets = list(output_pb.logprobs_offsets)
    logprobs_counts = list(output_pb.logprobs_counts)
    has_logprobs_placement = bool(logprobs_offsets or logprobs_counts)
    if has_logprobs_placement:
        if len(logprobs_offsets) != num_outputs or len(logprobs_counts) != num_outputs:
            raise ValueError(
                "logprobs_offsets/logprobs_counts must contain one value per output"
            )

    def compact_logprob_slice(tensor, output_index: int, count: int, name: str):
        if tensor is None:
            if count:
                raise ValueError(f"{name} is missing for logprobs_count={count}")
            return None
        if tensor.dim() < 2 or tensor.shape[0] != num_outputs:
            raise ValueError(
                f"{name} must have a leading output dimension of {num_outputs}: "
                f"got {tuple(tensor.shape)}"
            )
        output_tensor = tensor[output_index]
        if output_tensor.shape[0] < count:
            raise ValueError(
                f"{name} has only {output_tensor.shape[0]} padded rows for "
                f"logprobs_count={count}"
            )
        return output_tensor.narrow(0, 0, count)

    input_token_ids = input_py.token_ids.reshape(1, -1)

    # 遍历每个 beam/output
    for i in range(num_outputs):
        output_py = GenerateOutput()
        output_py.finished = output_pb.finished[i]
        current_aux_info = None
        if aux_info_flag and len(output_pb.aux_info) > i:
            aux_info_pb = output_pb.aux_info[i]
            current_aux_info = AuxInfo(
                cost_time=aux_info_pb.cost_time_us / 1000.0,
                first_token_cost_time=aux_info_pb.first_token_cost_time_us / 1000.0,
                wait_time=aux_info_pb.wait_time_us / 1000.0,
                iter_count=aux_info_pb.iter_count,
                input_len=aux_info_pb.input_len,
                prefix_len=aux_info_pb.prefix_len,
                output_len=aux_info_pb.output_len,
                step_output_len=aux_info_pb.step_output_len,
                pd_sep=aux_info_pb.pd_sep,
                xgrammar_update_timeout=aux_info_pb.xgrammar_update_timeout,
                reuse_len=aux_info_pb.total_reuse_len,
                actual_reuse_len=(
                    aux_info_pb.total_reuse_len + aux_info_pb.writeback_first_use_len
                ),
                writeback_first_use_len=aux_info_pb.writeback_first_use_len,
                local_reuse_len=aux_info_pb.local_reuse_len,
                remote_reuse_len=aux_info_pb.remote_reuse_len,
                memory_reuse_len=aux_info_pb.memory_reuse_len,
                disk_reuse_len=aux_info_pb.disk_reuse_len,
                prefill_total_reuse_len=aux_info_pb.prefill_total_reuse_len,
                prefill_local_reuse_len=aux_info_pb.prefill_local_reuse_len,
                prefill_remote_reuse_len=aux_info_pb.prefill_remote_reuse_len,
                prefill_memory_reuse_len=aux_info_pb.prefill_memory_reuse_len,
                prefill_disk_reuse_len=aux_info_pb.prefill_disk_reuse_len,
                decode_total_reuse_len=aux_info_pb.decode_total_reuse_len,
                decode_local_reuse_len=aux_info_pb.decode_local_reuse_len,
                decode_remote_reuse_len=aux_info_pb.decode_remote_reuse_len,
                decode_memory_reuse_len=aux_info_pb.decode_memory_reuse_len,
                decode_disk_reuse_len=aux_info_pb.decode_disk_reuse_len,
                speculative_draft_rounds=aux_info_pb.speculative_draft_rounds,
                speculative_verified_draft_tokens=(
                    aux_info_pb.speculative_verified_draft_tokens
                    if aux_info_pb.HasField("speculative_verified_draft_tokens")
                    else -1
                ),
                speculative_accepted_tokens_per_pos=list(
                    aux_info_pb.speculative_accepted_tokens_per_pos
                ),
                generation_prefill_cuda_graph_status=(
                    aux_info_pb.generation_prefill_cuda_graph_status
                    or GENERATION_PREFILL_CUDA_GRAPH_STATUS_NOT_REQUESTED
                ),
                aux_string=aux_info_pb.aux_string,
                role_addrs=response_role_addrs or input_py.generate_config.role_addrs,
            )
            if aux_info_pb.HasField("cum_log_probs"):
                current_aux_info.cum_log_probs = trans_tensor(
                    aux_info_pb.cum_log_probs
                ).tolist()
            if aux_info_pb.HasField("softmax_probs"):
                current_aux_info.softmax_probs = trans_tensor(
                    aux_info_pb.softmax_probs
                ).tolist()
            if len(aux_info_pb.multimodal_lengths) > 0:
                current_aux_info.multimodal_lengths = dict(
                    aux_info_pb.multimodal_lengths
                )

            output_py.aux_info = current_aux_info

        if all_output_ids is not None:
            output_py.output_ids = all_output_ids[i]
        output_py.input_ids = input_token_ids

        if all_hidden_states is not None:
            output_py.hidden_states = all_hidden_states[i]

        if all_all_hidden_states is not None:
            output_py.all_hidden_states = all_all_hidden_states[i]

        if all_loss is not None:
            loss_slice = all_loss[i]
            if input_py.generate_config.calculate_loss == 1:
                output_py.loss = (
                    loss_slice[0]
                    if hasattr(loss_slice, "__len__") and len(loss_slice) > 0
                    else loss_slice
                )
            else:
                output_py.loss = loss_slice

        if all_logits is not None:
            output_py.logits = all_logits[i]

        if all_all_probs is not None:
            output_py.all_probs = all_all_probs[i]

        if prompt_logits_data is not None:
            output_py.prompt_logits = prompt_logits_data

        if all_custom_output is not None:
            output_py.custom_output = all_custom_output[i]
        if has_logprobs_placement:
            logprobs_offset = int(logprobs_offsets[i])
            logprobs_count = int(logprobs_counts[i])
            if logprobs_offset < 0 or logprobs_count < 0:
                raise ValueError("logprobs offset/count must be non-negative")
            if all_output_ids is not None:
                padded_output_token_count = int(all_output_ids[i].numel())
                if logprobs_offset + logprobs_count > padded_output_token_count:
                    raise ValueError(
                        "compact logprobs placement exceeds the output_ids token span"
                    )
            output_py.logprobs_offset = logprobs_offset
            output_py.logprobs_count = logprobs_count
            output_py.token_logprobs = compact_logprob_slice(
                all_token_logprobs, i, logprobs_count, "token_logprobs"
            )
            output_py.top_logprob_token_ids = compact_logprob_slice(
                all_top_logprob_token_ids,
                i,
                logprobs_count,
                "top_logprob_token_ids",
            )
            output_py.top_logprobs = compact_logprob_slice(
                all_top_logprobs, i, logprobs_count, "top_logprobs"
            )
        else:
            # Legacy RPC responses carried one probability row per output id.
            if all_token_logprobs is not None:
                output_py.token_logprobs = all_token_logprobs[i]
            if all_top_logprob_token_ids is not None:
                output_py.top_logprob_token_ids = all_top_logprob_token_ids[i]
            if all_top_logprobs is not None:
                output_py.top_logprobs = all_top_logprobs[i]

        if has_logprobs_placement:
            logprobs_offset = int(logprobs_offsets[i])
            logprobs_count = int(logprobs_counts[i])
            if logprobs_offset < 0 or logprobs_count < 0:
                raise ValueError("logprobs offset/count must be non-negative")
            if all_output_ids is not None:
                padded_output_token_count = int(all_output_ids[i].numel())
                if logprobs_offset + logprobs_count > padded_output_token_count:
                    raise ValueError(
                        "compact logprobs placement exceeds the output_ids token span"
                    )
            output_py.logprobs_offset = logprobs_offset
            output_py.logprobs_count = logprobs_count
            output_py.token_logprobs = compact_logprob_slice(
                all_token_logprobs, i, logprobs_count, "token_logprobs"
            )
            output_py.top_logprob_token_ids = compact_logprob_slice(
                all_top_logprob_token_ids,
                i,
                logprobs_count,
                "top_logprob_token_ids",
            )
            output_py.top_logprobs = compact_logprob_slice(
                all_top_logprobs, i, logprobs_count, "top_logprobs"
            )
        else:
            # Legacy RPC responses carried one probability row per output id.
            if all_token_logprobs is not None:
                output_py.token_logprobs = all_token_logprobs[i]
            if all_top_logprob_token_ids is not None:
                output_py.top_logprob_token_ids = all_top_logprob_token_ids[i]
            if all_top_logprobs is not None:
                output_py.top_logprobs = all_top_logprobs[i]

        if (
            not outputs_py.frontend_metric_only
            and logits_index is not None
            and all_logits is not None
            and current_aux_info
            and current_aux_info.output_len == logits_index
        ):
            stream_state.cached_logits_dict[i] = output_py.logits

        if output_py.finished and i in stream_state.cached_logits_dict:
            output_py.logits = stream_state.cached_logits_dict[i]

        outputs_py.generate_outputs.append(output_py)

    return outputs_py


class ModelRpcClient(object):

    def __init__(
        self,
        addresses: list[str],
        client_config,
        max_rpc_timeout_ms: int = 0,
        role_type: RoleType = RoleType.PDFUSION,
    ):
        """Initialize ModelRpcClient with addresses.

        Args:
            addresses: List of RPC addresses for data parallel communication
            max_rpc_timeout_ms: Maximum RPC timeout in milliseconds. <= 0 disables
                the gRPC deadline. Callers normally pass pd_sep_config.max_rpc_timeout_ms
                (args: --max_rpc_timeout_ms / env: MAX_RPC_TIMEOUT_MS).
            role_type: Local backend role for addresses without an explicit route.
        """
        self._addresses = addresses
        self._max_rpc_timeout_ms = max_rpc_timeout_ms
        self._role_type = role_type
        self._options = []
        for key, value in client_config.items():
            self._options.append((key, value))
        logging.info(f"client options: {self._options}")

        # Initialize the channel pool
        self._channel_pool = GrpcHostChannelPool(
            options=self._options, cleanup_interval=60  # clean up every minute
        )
        logging.info(f"addresses: {self._addresses}")

    async def close(self) -> None:
        await self._channel_pool.close()

    def _get_explicit_target(self, input_py: GenerateInput) -> RoleAddr | None:
        for role_addr in input_py.generate_config.role_addrs:
            if role_addr.role in (RoleType.DECODE, RoleType.PDFUSION) and role_addr.ip:
                return role_addr
        return None

    def _get_explicit_target_address(self, input_py: GenerateInput) -> str | None:
        role_addr = self._get_explicit_target(input_py)
        if role_addr is None:
            return None
        try:
            return _format_host_port(role_addr.ip, role_addr.grpc_port)
        except (TypeError, ValueError) as error:
            logging.warning(
                "Invalid explicit backend route, request_id=%s: %s",
                input_py.request_id,
                error,
            )
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                f"request_id={input_py.request_id} has an invalid explicit backend route",
            ) from None

    def _build_response_role_addrs(
        self, input_py: GenerateInput, target_address: str
    ) -> list[RoleAddr] | None:
        for role_addr in input_py.generate_config.role_addrs:
            if role_addr.role in (RoleType.DECODE, RoleType.PDFUSION) and role_addr.ip:
                if role_addr.role == RoleType.PDFUSION:
                    return None
                # AuxInfo attributes the complete FE-selected route, including
                # ViT affinity and the Prefill selected for the Decode handoff.
                return list(input_py.generate_config.role_addrs)
        if self._role_type not in (RoleType.PREFILL, RoleType.DECODE):
            return None
        try:
            target_ip, target_port = _split_host_port(target_address)
        except ValueError as error:
            logging.warning(
                "Invalid selected backend route, request_id=%s: %s",
                input_py.request_id,
                error,
            )
            raise FtRuntimeException(
                ExceptionType.ROUTE_ERROR,
                f"request_id={input_py.request_id} has an invalid selected backend route",
            ) from None
        return [
            addr
            for addr in input_py.generate_config.role_addrs
            if addr.role != self._role_type
        ] + [
            RoleAddr(
                role=self._role_type,
                ip=target_ip,
                http_port=target_port - 1,
                grpc_port=target_port,
            )
        ]

    def _requires_explicit_target(self, input_py: GenerateInput) -> bool:
        return self._role_type == RoleType.FRONTEND or (
            self._role_type == RoleType.PDFUSION
            and any(
                addr.role == RoleType.PREFILL
                for addr in input_py.generate_config.role_addrs
            )
        )

    def _select_address_and_response_role_addrs(
        self, input_py: GenerateInput
    ) -> tuple[list[str], str, list[RoleAddr] | None]:
        address_list = self._addresses
        explicit_target_address = self._get_explicit_target_address(input_py)
        if explicit_target_address is not None:
            address_list = [explicit_target_address]
        elif self._requires_explicit_target(input_py):
            # A frontend has no local inference RPC listener. Incomplete PD
            # routing must not silently target its own configured backend port.
            # A fusion service also must not override an explicit Prefill-only
            # route with local execution. Empty fusion routes remain local.
            raise FtRuntimeException(
                ExceptionType.ROUTE_ERROR,
                f"request_id={input_py.request_id} route requires a "
                "DECODE or PDFUSION backend address",
            )

        if not address_list:
            raise FtRuntimeException(
                ExceptionType.ROUTE_ERROR,
                f"request_id={input_py.request_id} has no backend address",
            )

        target_address = self._select_target_address(address_list, input_py.request_id)
        response_role_addrs = self._build_response_role_addrs(input_py, target_address)

        return address_list, target_address, response_role_addrs

    @staticmethod
    def _select_target_address(address_list: Sequence[str], request_id: int) -> str:
        return address_list[request_id % len(address_list)]

    def _compute_grpc_timeout(self, timeout_ms) -> float:
        rpc_timeout_ms = (
            self._max_rpc_timeout_ms
            if self._max_rpc_timeout_ms > 0
            else MAX_GRPC_TIMEOUT_SECONDS * 1000
        )
        if timeout_ms is None or timeout_ms <= 0:
            return rpc_timeout_ms / 1000
        return timeout_ms / 1000

    @staticmethod
    def _client_backend_message(error_type: ExceptionType, message: str) -> str:
        if error_type in (
            ExceptionType.LOAD_KV_CACHE_FAILED,
            ExceptionType.REMOTE_LOAD_KV_CACHE_FAILED,
            ExceptionType.P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED,
        ):
            return "cache load failed"
        if any(
            marker in message
            for marker in (
                "reporter_role=",
                "peer=",
                "tp_rank=",
                "[received_at ",
                "ipv4:",
                "ipv6:",
            )
        ):
            return f"backend request failed ({error_type.name})"
        return message

    @staticmethod
    def _raise_backend_error(code: int, message: str) -> None:
        if code in (
            ErrorCodePB.GET_PART_NODE_STATUS_FAILED,
            ErrorCodePB.GET_ALL_NODE_STATUS_FAILED,
        ):
            # Backend 8400 is a worker-status lookup error, while frontend
            # 8400 names a Master capacity error. Numeric identity is not a
            # shared category for these two existing backend codes.
            error_type = _RPC_ERROR_CODE_OVERRIDES[code]
        else:
            try:
                error_type = ExceptionType(code)
            except ValueError:
                # Keep the original code visible even if this frontend has no enum name.
                error_type = ExceptionType.UNKNOWN_ERROR
                message = f"backend_error_code={code}: {message}"
        logging.error(
            "backend failure: backend_error_code=%d frontend_error_code=%d error_name=%s message=%s",
            code,
            error_type.value,
            error_type.name,
            message,
        )
        raise FtRuntimeException(
            error_type, ModelRpcClient._client_backend_message(error_type, message)
        )

    @staticmethod
    def _raise_pb_error(error, request_desc: str) -> None:
        code = error.error_code
        if code == 0:
            code = ExceptionType.UNKNOWN_ERROR.value
        elif 0 < code <= ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE:
            names = {
                "MALLOC_FAILED": "MALLOC_ERROR",
                "P2P_CONNECTOR_WORKER_READ_CANCELED": "P2P_CONNECTOR_WORKER_READ_CANCELLED",
            }
            name = ErrorCodePB.Name(code)
            name = names.get(name, name)
            code = ExceptionType.__members__.get(
                name, ExceptionType.UNKNOWN_ERROR
            ).value
        logging.error(
            "%s backend error frame: wire_code=%d backend_error_code=%d message=%s",
            request_desc,
            error.error_code,
            code,
            error.error_message,
        )
        message = error.error_message or _rpc_error_code_name(error.error_code)
        ModelRpcClient._raise_backend_error(code, f"{request_desc}: {message}")

    def _handle_grpc_error(
        self, e: grpc.RpcError, request_desc: str, target_address: str = ""
    ) -> None:
        # request_desc reaches the client; keep backend addresses in the log-only argument.
        details = ErrorDetailsPB()
        try:
            encoded = _grpc_status_details(e.trailing_metadata())
            if encoded:
                details.ParseFromString(encoded)
        except (DecodeError, TypeError, ValueError) as error:
            logging.warning("Malformed gRPC error details: %s", error)
            details.Clear()
        if details.error_code:
            logging.error(
                "%s RPC to [%s] failed: grpc_code=%s backend_error_code=%d message=%s",
                request_desc,
                target_address,
                e.code(),
                details.error_code,
                details.error_message or e.details(),
            )
            self._raise_backend_error(
                details.error_code,
                f"{request_desc}: {details.error_message or e.details()}",
            )
        logging.error(
            "%s RPC to [%s] failed: %s %s",
            request_desc,
            target_address,
            e.code(),
            e.details(),
        )
        if e.code() == StatusCode.UNAVAILABLE:
            message = e.details() or ""
            lower = message.lower()
            error_type = (
                ExceptionType.CONNECTION_RESET_BY_PEER
                if "socket closed" in lower or "connection reset" in lower
                else (
                    ExceptionType.CONNECT_TIMEOUT
                    if "timed out" in lower or "timeout" in lower
                    else ExceptionType.CONNECT_FAILED
                )
            )
            self._raise_backend_error(error_type.value, f"{request_desc}: {message}")
        codes = {
            StatusCode.DEADLINE_EXCEEDED: ExceptionType.GENERATE_TIMEOUT,
            StatusCode.CANCELLED: ExceptionType.CANCELLED_ERROR,
            StatusCode.RESOURCE_EXHAUSTED: ExceptionType.MALLOC_ERROR,
            StatusCode.INVALID_ARGUMENT: ExceptionType.INVALID_PARAMS,
            StatusCode.OUT_OF_RANGE: ExceptionType.LONG_PROMPT_ERROR,
        }
        self._raise_backend_error(
            codes.get(e.code(), ExceptionType.UNKNOWN_ERROR).value,
            f"{request_desc} grpc_code={e.code().name}: {e.details()}",
        )

    async def enqueue(
        self, input_py: GenerateInput
    ) -> AsyncGenerator[GenerateOutputs, None]:
        request_timeout_ms = input_py.generate_config.timeout_ms
        # Prefer per-request timeout; otherwise fall back to the server-side default
        # (pd_sep_config.max_rpc_timeout_ms). effective_ms <= 0 means no gRPC
        # deadline and therefore no local active-consumer upper bound.
        effective_ms = (
            request_timeout_ms
            if request_timeout_ms is not None and request_timeout_ms > 0
            else self._max_rpc_timeout_ms
        )
        if effective_ms > 0:
            # Write the normalized timeout back so the server-visible timeout_ms
            # matches the client gRPC deadline: engine-side timeout checks and
            # P2P deadlineMs() require a positive timeout_ms.
            input_py.generate_config.timeout_ms = int(effective_ms)
        input_pb = trans_input(input_py)
        response_iterator = None
        rpc_status = None
        stream_state = StreamState()
        include_all_sequences = not input_py.generate_config.has_num_beams()
        selected_role = (
            self._role_type
            if self._role_type in (RoleType.PDFUSION, RoleType.PREFILL, RoleType.DECODE)
            else None
        )
        address_list, target_address, response_role_addrs = (
            self._select_address_and_response_role_addrs(input_py)
        )
        explicit_target = self._get_explicit_target(input_py)
        if explicit_target is not None:
            selected_role = explicit_target.role
        if selected_role == RoleType.PREFILL:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "PD requests must enter Decode; Prefill local decode is unsupported",
            )
        logging.debug(
            f"request: [{input_py.request_id}] send to address: {target_address}"
        )
        stream_done = False
        terminal_seen = False
        terminal_read_task = None
        client_settlement_task = None
        client_settlement_abandoned = None
        rpc_deadline = None

        trace_state = CURRENT_TRACE_STATE.get()
        pd_separation = _selected_pd_separation(
            selected_role,
            input_py.generate_config,
            getattr(input_py, "enqueued_by_master", False),
        )
        if pd_separation is not None and trace_state is not None:
            trace_state.set_attribute(trace_attrs.RTP_LLM_PD_SEP, pd_separation)

        # gRPC CLIENT span: child of the HTTP SERVER span
        # published via CURRENT_TRACE_STATE; W3C traceparent goes into gRPC
        # metadata. Both are no-ops when telemetry is disabled.
        client_span_name = "rtp_llm.generate_stream_call"
        client_span, trace_metadata = start_client_span(
            client_span_name, target_address
        )
        client_settlement_abandoned = asyncio.Event()
        if client_span is not None:
            # Bailian Unitrace index key (see rtp_llm/telemetry/attributes.py)
            client_span.set_attribute(trace_attrs.REQUEST_ID, str(input_py.request_id))
        last_output = None

        try:
            ticket = input_pb.multimodal_request.inspection_ticket
            if input_pb.multimodal_inputs and not ticket:
                # GreenNet content-safety gate: block before prefill until the VIT
                # encoder's inspection verdict lands. A violation raises
                # FtRuntimeException(UNSAFE_INPUT_CONTENT) here, short-circuiting the
                # request before any LLM compute.
                with internal_span("rtp_llm.frontend.wait_greennet_verdict"):
                    await self._wait_greennet_verdict(input_py, input_pb)
            # Get channel from pool
            channel = await self._channel_pool.get(target_address)
            stub = RpcServiceStub(channel)

            grpc_kwargs = {}
            if effective_ms > 0:
                grpc_kwargs["timeout"] = effective_ms / 1000.0
            identity_metadata = dashscope_greennet_metadata(input_py.headers)
            trace_metadata = tuple(trace_metadata or ()) + tuple(identity_metadata)
            if trace_metadata:
                # W3C traceparent
                # rides gRPC metadata for GenerateStreamCall.
                grpc_kwargs["metadata"] = trace_metadata
            if effective_ms > 0:
                # grpc.aio starts this timeout when the call is created. The
                # observer uses the same absolute boundary, so time spent
                # receiving application frames is included.
                rpc_deadline = asyncio.get_running_loop().time() + effective_ms / 1000.0
            response_iterator = stub.GenerateStreamCall(input_pb, **grpc_kwargs)
            # 调用服务器方法并接收流式响应
            response_stream = response_iterator.__aiter__()
            while True:
                if terminal_read_task is None:
                    response = await _read_rpc_response(response_stream)
                else:
                    response = await asyncio.shield(terminal_read_task)
                    terminal_read_task = None
                if response is None:
                    break
                if response.error_info.error_code or response.error_info.error_message:
                    self._raise_pb_error(
                        response.error_info, f"request={input_pb.request_id}"
                    )
                if ticket:
                    with internal_span("rtp_llm.frontend.wait_greennet_verdict"):
                        await self._wait_greennet_verdict(
                            input_py, input_pb, deadline=rpc_deadline
                        )
                    ticket = ""
                if response.frontend_metric_only:
                    # Progress frames cannot complete generation, even if they carry finished bits.
                    if input_py.generate_config.frontend_metric_streaming:
                        yield trans_output(
                            input_py,
                            response,
                            stream_state,
                            response_role_addrs=response_role_addrs,
                        )
                    continue
                output_py = trans_output(
                    input_py,
                    response,
                    stream_state,
                    response_role_addrs=response_role_addrs,
                )
                last_output = output_py
                if _is_finished_response(response):
                    terminal_seen = True
                if terminal_seen:
                    # Own the EOF read before publishing the terminal frame. An
                    # upstream close must not cancel grpc.aio while it reads trailers.
                    terminal_read_task = asyncio.create_task(
                        _read_rpc_response(response_stream)
                    )
                    terminal_read_task.add_done_callback(_consume_settlement_task)
                if _engine_reported_finished(output_py):
                    # The finished application frame is not the gRPC EOF. If it
                    # escapes first, an upstream renderer can close this generator
                    # while the server is still settling the RPC. The application
                    # frame is the data-plane completion boundary; keep terminal
                    # observation off that path and settle the span independently.
                    if client_settlement_task is None:
                        client_settlement_task = asyncio.create_task(
                            _settle_client_span_after_rpc(
                                response_iterator,
                                client_span,
                                output_py,
                                client_settlement_abandoned,
                                active_deadline=rpc_deadline,
                                include_all_sequences=include_all_sequences,
                                terminal_read_task=terminal_read_task,
                            )
                        )
                        client_settlement_task.add_done_callback(
                            _consume_settlement_task
                        )
                yield output_py
            stream_done = True
            _validate_prefill_only_completed(input_py, stream_state)
        except grpc.RpcError as e:
            rpc_status = e.code()
            if client_span is not None:
                _record_client_rpc_status(client_span, rpc_status)
                _record_client_span_usage(
                    client_span,
                    last_output,
                    include_all_sequences=include_all_sequences,
                )
                _record_client_span_latency(client_span, last_output)
                client_span.finish(error=e, error_type="RpcError")
            if response_iterator:
                response_iterator.cancel()
            self._handle_grpc_error(
                e, f"request: [{input_pb.request_id}]", target_address
            )
        except (asyncio.CancelledError, GeneratorExit) as e:
            # Client disconnect / stream teardown: these are BaseException
            # subclasses the `except Exception` below never sees, and the
            # finally fallback would end the CLIENT span as OK — yielding
            # contradictory SERVER=Cancelled / CLIENT=OK traces. Cancel the
            # RPC first, settle the span, then re-raise so the cancellation
            # keeps propagating.
            # Which status is truthful cannot be decided from the exception
            # type: both a real disconnect and the renderer deliberately
            # closing a completed response arrive here as GeneratorExit. The
            # renderer milestone distinguishes those paths before root span
            # settlement; a root already settled OK remains a fallback.
            engine_finished = _engine_reported_finished(last_output)
            if response_iterator:
                if not engine_finished:
                    response_iterator.cancel()
                # A CLIENT span covers grpc.aio's terminal RPC state. Engine-finished
                # streams settle independently; after local cancellation, remote
                # handler cleanup can still be asynchronous.
                if (
                    rpc_status is None
                    and client_span is not None
                    and client_settlement_task is None
                ):
                    rpc_status = await _wait_for_rpc_termination(
                        response_iterator, timeout_seconds=RPC_CLEANUP_TIMEOUT_SECONDS
                    )
                if client_settlement_task is None:
                    _record_client_rpc_status(client_span, rpc_status)
            if client_span is not None and client_settlement_task is None:
                # Keep usage for both successful cleanup and a genuinely
                # cancelled stream. The last delivered response is confirmed
                # work; writing it after finish() would be dropped.
                _record_client_span_usage(
                    client_span,
                    last_output,
                    include_all_sequences=include_all_sequences,
                )
                if engine_finished or _request_completed_normally(trace_state):
                    _record_client_span_latency(client_span, last_output)
                    client_span.finish()
                else:
                    _record_client_span_latency(client_span, last_output)
                    client_span.finish(error=e, error_type="Cancelled")
            raise
        except Exception as e:
            if response_iterator and not stream_done:
                response_iterator.cancel()
                if (
                    rpc_status is None
                    and client_span is not None
                    and client_settlement_task is None
                ):
                    rpc_status = await _wait_for_rpc_termination(
                        response_iterator, timeout_seconds=RPC_CLEANUP_TIMEOUT_SECONDS
                    )
                if client_settlement_task is None:
                    _record_client_rpc_status(client_span, rpc_status)
            if client_span is not None and client_settlement_task is None:
                _record_client_span_usage(
                    client_span,
                    last_output,
                    include_all_sequences=include_all_sequences,
                )
                _record_client_span_latency(client_span, last_output)
                client_span.finish(error=e)
            if isinstance(e, FtRuntimeException):
                logging.error(
                    "request: [%s] rpc to [%s] backend error: code=%d name=%s message=%s",
                    input_pb.request_id,
                    target_address,
                    e.exception_type.value,
                    e.exception_type.name,
                    e.message,
                )
            else:
                logging.error(
                    f"request: [{input_pb.request_id}] rpc to [{target_address}] unknown error: {str(e)}"
                )
            raise
        finally:
            if (
                client_settlement_task is not None
                and not stream_done
                and client_settlement_abandoned is not None
            ):
                client_settlement_abandoned.set()
                # Settlement may have observed trailers before the consumer
                # left. In that case its finally block could not yet reclaim
                # the detached read; the generator remains its last owner.
                if (
                    client_settlement_task.done()
                    and terminal_read_task is not None
                    and not terminal_read_task.done()
                ):
                    terminal_read_task.cancel()
                    await asyncio.gather(terminal_read_task, return_exceptions=True)
            try:
                if (
                    client_settlement_task is not None
                    and not stream_done
                    and client_settlement_abandoned is not None
                ):
                    client_settlement_abandoned.set()
                if client_span is not None:
                    # Normal completion has a detached settlement task. Do not
                    # await it here, otherwise aclose() would reintroduce the
                    # finished-frame blocking regression.
                    if client_settlement_task is not None:
                        if client_settlement_task.done():
                            try:
                                rpc_status = client_settlement_task.result()
                            except BaseException:  # noqa: BLE001 - fail-open
                                pass
                        else:
                            rpc_status = None
                    elif response_iterator and rpc_status is None:
                        rpc_status = await _wait_for_rpc_termination(
                            response_iterator,
                            timeout_seconds=RPC_CLEANUP_TIMEOUT_SECONDS,
                        )
                    if client_settlement_task is None or client_settlement_task.done():
                        _record_client_rpc_status(client_span, rpc_status)
                        _record_client_span_usage(
                            client_span,
                            last_output,
                            include_all_sequences=include_all_sequences,
                        )
                        _record_client_span_latency(client_span, last_output)
                        # success/cancel fallback; idempotent with the error paths above
                        client_span.finish()
            except asyncio.CancelledError as cleanup_cancel:
                if response_iterator:
                    try:
                        response_iterator.cancel()
                    except Exception:  # noqa: BLE001 - preserve caller cancellation
                        pass
                if client_span is not None and client_settlement_task is None:
                    _record_client_rpc_status(client_span, StatusCode.CANCELLED)
                    _record_client_span_usage(
                        client_span,
                        last_output,
                        include_all_sequences=include_all_sequences,
                    )
                    _record_client_span_latency(client_span, last_output)
                    client_span.finish(error=cleanup_cancel, error_type="Cancelled")
                raise
            should_cancel = not stream_done and client_settlement_task is None
            if response_iterator and should_cancel:
                response_iterator.cancel()

    async def batch_generate(
        self,
        inputs: list[GenerateInput],
        *,
        allow_partial: bool = False,
        preserve_capture_backpressure: bool = False,
    ) -> list[GenerateOutputs | FtRuntimeException]:
        """Return results in input order; by default any failure raises.

        allow_partial preserves all item errors. preserve_capture_backpressure
        preserves only a strict zero-token capture's pre-admission rejection.
        Neither mode returns partial results on transport or conversion failure.
        """
        if allow_partial and preserve_capture_backpressure:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, "batch error modes are mutually exclusive"
            )
        if not inputs:
            return []
        selected_targets = [self._get_explicit_target(inp) for inp in inputs]
        selected_roles = [
            target.role if target is not None else None for target in selected_targets
        ]
        if any(
            (role is None and self._requires_explicit_target(inp))
            or (role == RoleType.PDFUSION and getattr(inp, "enqueued_by_master", False))
            for role, inp in zip(selected_roles, inputs)
        ):
            raise FtRuntimeException(
                ExceptionType.UNSUPPORTED_OPERATION,
                "batch route is incompatible with its Prefill admission",
            )

        for role, inp in zip(selected_roles, inputs):
            effective_role = role if role is not None else self._role_type
            if effective_role == RoleType.PREFILL:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    "PD batches must enter Decode; Prefill local decode is unsupported",
                )
            if effective_role == RoleType.DECODE:
                inp.generate_config.validate_pd_separation()

        # Keep validation/normalization inside trans_input off caller-owned configs.
        # Each item retains its own positive request timeout; non-positive values
        # use the same max_rpc_timeout_ms fallback as enqueue().
        started = asyncio.get_running_loop().time()
        batch_inputs = []
        effective_timeouts_ms = []
        for inp in inputs:
            config = inp.generate_config.model_copy(deep=True)
            request_timeout_ms = config.timeout_ms
            effective_ms = (
                request_timeout_ms
                if request_timeout_ms is not None and request_timeout_ms > 0
                else self._max_rpc_timeout_ms
            )
            if effective_ms > 0:
                config.timeout_ms = int(effective_ms)
                effective_timeouts_ms.append(int(effective_ms))
            batch_input = replace(inp, generate_config=config)
            batch_input.deferred_inspection = inp.deferred_inspection
            batch_input.mm_token_expansion = inp.mm_token_expansion
            batch_input.greennet_verified_vit = inp.greennet_verified_vit
            batch_inputs.append(batch_input)

        # A mixed batch with no service fallback has no safe finite batch deadline:
        # the finite item must not terminate the unlimited item.
        has_unlimited_request = self._max_rpc_timeout_ms <= 0 and any(
            timeout_ms is None or timeout_ms <= 0
            for timeout_ms in (inp.generate_config.timeout_ms for inp in inputs)
        )
        grpc_timeout_seconds = (
            max(effective_timeouts_ms) / 1000.0
            if effective_timeouts_ms and not has_unlimited_request
            else None
        )

        item_spans = []
        rpc_span = None
        response_call = None
        response = None
        rpc_status = None
        failure = None
        transport_failure = None
        conversion_index = None
        _, target_address, first_response_role_addrs = (
            self._select_address_and_response_role_addrs(inputs[0])
        )
        response_role_addrs_list = [first_response_role_addrs]
        for item_index, inp in enumerate(inputs[1:], start=1):
            explicit_target_address = self._get_explicit_target_address(inp)
            if (
                explicit_target_address is not None
                and explicit_target_address != target_address
            ):
                logging.error(
                    "batch item %d conflicts with selected backend: %s vs %s",
                    item_index,
                    target_address,
                    explicit_target_address,
                )
                raise FtRuntimeException(
                    ExceptionType.UNSUPPORTED_OPERATION,
                    f"batch item {item_index} routed to conflicting explicit backends",
                )
            response_role_addrs = self._build_response_role_addrs(inp, target_address)
            response_role_addrs_list.append(response_role_addrs)
        logging.debug(
            f"batch request: [{len(inputs)} items] send to address: {target_address}"
        )

        try:
            batch_input_pb = BatchGenerateInputPB()
            for i, inp in enumerate(batch_inputs):
                conversion_index = i
                span, item_metadata = start_batch_item_span(inp.request_id, i)
                item_spans.append(span)
                input_pb = trans_input(inp)
                if preserve_capture_backpressure:
                    config_pb = input_pb.generate_config
                    if not (
                        config_pb.max_new_tokens == 0
                        and config_pb.prefill_only
                        and config_pb.capture_hidden_states
                        and not config_pb.reuse_cache
                    ):
                        raise FtRuntimeException(
                            ExceptionType.INVALID_PARAMS,
                            "preserve_capture_backpressure requires every input to "
                            "use effective max_new_tokens == 0, "
                            "capture_hidden_states=True, and reuse_cache=False "
                            f"(invalid batch item {i})",
                        )
                if input_pb.multimodal_inputs and not inp.deferred_inspection:
                    with internal_span("rtp_llm.frontend.wait_greennet_verdict"):
                        await self._wait_greennet_verdict(inp, input_pb)
                carrier = dict(item_metadata)
                if carrier.get("traceparent"):
                    input_pb.request_info.trace_context.traceparent = carrier[
                        "traceparent"
                    ]
                    input_pb.request_info.trace_context.tracestate = carrier.get(
                        "tracestate", ""
                    )
                batch_input_pb.inputs.append(input_pb)

            conversion_index = None

            rpc_span, metadata = start_client_span(
                "rtp_llm.batch_generate_call", target_address
            )
            if rpc_span is not None:
                trace_state = CURRENT_TRACE_STATE.get()
                if trace_state is not None:
                    if trace_state.batch_request_id:
                        rpc_span.set_attribute(
                            trace_attrs.REQUEST_ID, trace_state.batch_request_id
                        )
                    if trace_state.external_request_id:
                        rpc_span.set_attribute(
                            trace_attrs.RTP_LLM_EXTERNAL_REQUEST_ID,
                            trace_state.external_request_id,
                        )
                    metadata.extend(trace_state.batch_metadata())
                rpc_span.set_attribute("rtp_llm.batch.size", len(inputs))

            try:
                channel = await self._channel_pool.get(target_address)
                stub = RpcServiceStub(channel)
                grpc_kwargs = (
                    {"timeout": grpc_timeout_seconds}
                    if grpc_timeout_seconds is not None
                    else {}
                )
                if metadata:
                    grpc_kwargs["metadata"] = metadata
                response_call = stub.BatchGenerateCall(batch_input_pb, **grpc_kwargs)
                response = await response_call
                rpc_status = StatusCode.OK

                if len(response.results) != len(inputs):
                    raise FtRuntimeException(
                        ExceptionType.EXECUTION_EXCEPTION,
                        "batch RPC returned an invalid result cardinality: "
                        f"received {len(response.results)} results for {len(inputs)} requests",
                    )

                results = []
                for i, result_pb in enumerate(response.results):
                    error = (
                        result_pb.error_info
                        if result_pb.HasField("error_info")
                        else result_pb.final_output.error_info
                    )
                    if error.error_code or error.error_message:
                        exception_type = _trans_rpc_error_code(error.error_code)
                        error_message = error.error_message or _rpc_error_code_name(
                            error.error_code
                        )
                        logging.error(
                            "batch item %d request=%s wire_code=%d frontend_error_code=%d: %s",
                            i,
                            inputs[i].request_id,
                            error.error_code,
                            exception_type.value,
                            error_message,
                        )
                        item_error = FtRuntimeException(
                            exception_type,
                            f"batch item {i} failed: {self._client_backend_message(exception_type, error_message)}",
                        )
                        if allow_partial or (
                            preserve_capture_backpressure
                            and error.error_code
                            == ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE
                        ):
                            results.append(item_error)
                            continue
                        raise item_error
                    conversion_index = i
                    if result_pb.final_output.frontend_metric_only:
                        raise FtRuntimeException(
                            ExceptionType.EXECUTION_EXCEPTION,
                            f"batch item {i} returned a metric-only frame as final_output",
                        )
                    stream_state = StreamState()
                    output = trans_output(
                        batch_inputs[i],
                        result_pb.final_output,
                        stream_state,
                        response_role_addrs=response_role_addrs_list[i],
                    )
                    if batch_inputs[i].deferred_inspection:
                        timeout_ms = batch_inputs[i].generate_config.timeout_ms
                        deadline = (
                            started + timeout_ms / 1000
                            if timeout_ms and timeout_ms > 0
                            else None
                        )
                        try:
                            with internal_span(
                                "rtp_llm.frontend.wait_greennet_verdict"
                            ):
                                await self._wait_greennet_verdict(
                                    batch_inputs[i],
                                    batch_input_pb.inputs[i],
                                    deadline=deadline,
                                )
                        except FtRuntimeException as error:
                            if not allow_partial:
                                raise
                            results.append(error)
                            continue
                    _validate_prefill_only_completed(batch_inputs[i], stream_state)
                    results.append(output)
                    conversion_index = None
                return results

            except grpc.RpcError as e:
                rpc_status = e.code()
                transport_failure = e
                self._handle_grpc_error(
                    e,
                    f"batch_size={len(inputs)} request_ids={[inp.request_id for inp in inputs]}",
                    target_address,
                )
            except FtRuntimeException:
                raise
            except Exception as e:
                logging.error(f"batch rpc unknown error: {str(e)}")
                raise e
        except asyncio.CancelledError as error:
            failure = transport_failure = error
            # A completed aio call exposes its terminal code immediately. Never
            # wait for an unfinished RPC just to populate telemetry.
            if (
                rpc_span is not None
                and response_call is not None
                and response_call.done()
            ):
                try:
                    rpc_status = await response_call.code()
                except Exception:  # noqa: BLE001 - preserve cancellation
                    pass
            raise
        except BaseException as error:
            failure = error
            raise
        finally:
            # No scan and no extra status observation when tracing is disabled.
            if any(span is not None for span in item_spans):
                _finish_batch_item_spans(
                    item_spans, batch_inputs, response, failure, conversion_index
                )
            if rpc_span is not None:
                _record_client_rpc_status(rpc_span, rpc_status)
                rpc_span.finish(
                    error=transport_failure or (failure if response is None else None),
                    error_type=(
                        "Cancelled"
                        if isinstance(transport_failure, asyncio.CancelledError)
                        else ""
                    ),
                )

    async def _wait_greennet_verdict(
        self, input_py: GenerateInput, input_pb: GenerateInputPB, *, deadline=None
    ) -> None:
        """Block until the VIT encoder's greennet inspection verdict lands.

        Raises FtRuntimeException(UNSAFE_INPUT_CONTENT) on a violation — the
        server signals it via an ErrorDetailsPB in the grpc-status-details-bin
        trailer (same scheme as GenerateStreamCall). When no VIT role is routed
        (in-process embedding), this is a no-op: the LOCAL path enforces greennet
        inline inside mm_process_engine and surfaces the same exception through
        the normal generate stream.

        Successful hash metadata includes an approval for the exact ViT/media
        pair, so that path returns without another RPC. Keep the verdict RPC
        for requests that did not acquire approved metadata.

        When greennet is disabled (open-source build or ENABLE_SAFETY_INSPECTION
        off), this returns immediately WITHOUT any RPC — so the disabled path is
        byte-identical to the pre-greennet behavior (no extra round-trip).
        """
        from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import GreenNetQueryPB
        from rtp_llm.multimodal.greennet_hook import greennet_enabled

        receipt = input_py.deferred_inspection
        if not receipt and (
            extract_input_inspection_enabled(input_py.headers) is False
            or not greennet_enabled()
        ):
            return
        for role_addr in input_py.generate_config.role_addrs:
            if role_addr.role != RoleType.VIT:
                continue
            if not receipt and _verified_vit(
                input_py, role_addr, input_pb.multimodal_inputs
            ):
                # Hash acquisition already waited for inspection (or reused an
                # approved hash). No separate ViT RPC is needed on this route.
                continue
            vit_addr = f"{role_addr.ip}:{role_addr.grpc_port}"
            if receipt and receipt[:2] != (role_addr.ip, role_addr.grpc_port):
                raise FtRuntimeException(
                    ExceptionType.ROUTE_ERROR, "ViT inspection worker changed"
                )
            mm_inputs_pb = (
                GreenNetQueryPB(
                    inspection_ticket=receipt[2], request_id=input_py.request_id
                )
                if receipt
                else _make_multimodal_inputs_pb(input_pb)
            )
            method = "GetGreenNetVerdict" if receipt else "WaitGreenNetVerdict"
            channel = await self._channel_pool.get(vit_addr)
            stub = MultimodalRpcServiceStub(channel)
            try:
                from rtp_llm.telemetry.vit_rpc import vit_client_span

                with vit_client_span(
                    method,
                    vit_addr,
                    mm_inputs_pb,
                    dashscope_greennet_metadata(input_py.headers),
                ) as metadata:
                    timeout = VitConfig.DEFAULT_MM_TIMEOUT_MS / 1000.0
                    if deadline is not None:
                        timeout = min(
                            timeout, deadline - asyncio.get_running_loop().time()
                        )
                        if timeout <= 0:
                            raise FtRuntimeException(
                                ExceptionType.GENERATE_TIMEOUT,
                                "Inspection deadline exceeded",
                            )
                    await getattr(stub, method)(
                        mm_inputs_pb,
                        timeout=timeout,
                        metadata=metadata,
                    )
            except grpc.RpcError as e:
                error_details = ErrorDetailsPB()
                try:
                    encoded = _grpc_status_details(e.trailing_metadata())
                    has_details = bool(encoded) and bool(
                        error_details.ParseFromString(encoded)
                    )
                except (DecodeError, TypeError, ValueError) as error:
                    logging.warning("Malformed greennet gRPC error details: %s", error)
                    has_details = False
                if has_details:
                    logging.warning(
                        f"request: [{input_py.request_id}] greennet rejected: "
                        f"{ExceptionType.from_value(error_details.error_code)}, "
                        f"{error_details.error_message}"
                    )
                    raise FtRuntimeException(
                        ExceptionType(error_details.error_code),
                        error_details.error_message,
                    )
                if receipt and e.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                    raise FtRuntimeException(
                        ExceptionType.GENERATE_TIMEOUT,
                        "ViT inspection deadline exceeded",
                    ) from e
                # No structured detail: greennet infra error (timeout / VIT down).
                # Fail closed — never let an uninspected request through.
                logging.error(
                    f"request: [{input_py.request_id}] greennet verdict rpc to "
                    f"{vit_addr} failed: {e.code()}, {e.details()}"
                )
                raise FtRuntimeException(
                    ExceptionType.MM_PROCESS_ERROR,
                    f"greennet verdict unavailable: {e.code()}: {e.details()}",
                )
            return
        if receipt:
            raise FtRuntimeException(
                ExceptionType.ROUTE_ERROR, "Missing ViT inspection worker"
            )

    async def batch_enqueue(
        self, inputs: list[GenerateInput]
    ) -> list[GenerateOutputs | FtRuntimeException]:
        return await self.batch_generate(inputs, allow_partial=True)
