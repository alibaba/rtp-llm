"""FlexLB schedule client: request role addrs from master/slave via gRPC."""

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import grpc
import grpc.aio
from google.protobuf.message import DecodeError

from rtp_llm.config.exceptions import (
    AdmissionRejectReason,
    ExceptionType,
    FtRuntimeException,
    resource_role_metric_tags,
)
from rtp_llm.config.generate_config import RoleAddr, RoleType
from rtp_llm.config.mm_download_domains import check_download_urls
from rtp_llm.config.py_config_modules import MasterConfig
from rtp_llm.cpp.model_rpc.model_rpc_client import trans_input
from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2 import (
    CANCEL_REASON_CLIENT_CANCELLED,
    CANCEL_REASON_DEADLINE_EXCEEDED,
    SCHEDULE_ROLE_DECODE,
    SCHEDULE_ROLE_ENCODER,
    SCHEDULE_ROLE_PDFUSION,
    SCHEDULE_ROLE_PREFILL,
    FlexlbCancelRequestPB,
    FlexlbScheduleRequestPB,
    FlexlbScheduleResponsePB,
)
from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2_grpc import (
    FlexlbServiceStub,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    ErrorDetailsPB,
    GenerateInputPB,
    MultimodalHashRequestPB,
    MultimodalInputsPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import (
    MultimodalRpcServiceStub,
)
from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics
from rtp_llm.server.host_service import HostService
from rtp_llm.server.mm_cache_metadata import MAX_METADATA_BYTES, metadata_from_proto
from rtp_llm.server.request_headers import (
    dashscope_greennet_metadata,
    extract_qos_priority,
    write_inspection_context,
)
from rtp_llm.server.worker_status import _coerce_role_type
from rtp_llm.telemetry import attributes as trace_attrs
from rtp_llm.telemetry import internal_span, start_client_span
from rtp_llm.utils.base_model_datatypes import GenerateInput
from rtp_llm.utils.grpc_host_channel_pool import GrpcHostChannelPool

DEFAULT_REQUEST_TIMEOUT_SEC = 0.5
DEFAULT_VIT_HASH_PROBE_TIMEOUT_MS = 2_000
VIT_ROUTE_STALE_CODE = 8408
_HASH_RPC_UNSUPPORTED = object()
_RESOURCE_ROLE_TAGS = {
    SCHEDULE_ROLE_ENCODER: "vit",
    SCHEDULE_ROLE_PREFILL: "prefill",
    SCHEDULE_ROLE_DECODE: "decode",
    SCHEDULE_ROLE_PDFUSION: "pdfusion",
}

route_logger = logging.getLogger("route_logger")

SUCCESS_CODE = 200
# gRPC = HTTP + 2 for FlexLB's own servers (consistent with FlexlbGrpcServer.FLEXLB_GRPC_PORT_OFFSET).
# This is NOT the same as the backend engine offset (HTTP+1)—see CommonConstants.GRPC_PORT_OFFSET.
FLEXLB_GRPC_PORT_OFFSET = 2
BEARER_PREFIX = "Bearer "


def _resolve_role_from_server_status(s) -> RoleType:
    """Determine RoleType from the stable string role field."""
    if s.role:
        try:
            return _coerce_role_type(s.role)
        except (AttributeError, ValueError):
            pass
    return RoleType.PDFUSION


@dataclass
class FlexlbResponse:
    """
    Result of a FlexLB schedule request: success or failure state.

    Success: role_addrs is set. Failure: connection_failed and/or
    error_code/error_message from scheduler. request_id is always from frontend;
    only connection_failed triggers slave retry and domain fallback.
    """

    role_addrs: Optional[List[RoleAddr]] = None
    connection_failed: bool = False
    error_code: Optional[int] = None
    error_message: Optional[str] = None
    admission_reject_reason: AdmissionRejectReason = AdmissionRejectReason.UNSPECIFIED
    enqueued_by_master: bool = False
    result: Optional[Dict[str, Any]] = None

    @property
    def is_ok(self) -> bool:
        return self.role_addrs is not None

    @classmethod
    def ok(
        cls,
        role_addrs: List[RoleAddr],
        enqueued_by_master: bool = False,
    ) -> "FlexlbResponse":
        """Business success: parsed role addrs."""
        return cls(
            role_addrs=role_addrs,
            connection_failed=False,
            error_code=None,
            error_message=None,
            admission_reject_reason=AdmissionRejectReason.UNSPECIFIED,
            enqueued_by_master=enqueued_by_master,
        )

    @classmethod
    def error_response(
        cls,
        error_code: int,
        error_message: Optional[str] = None,
        admission_reject_reason: AdmissionRejectReason = (
            AdmissionRejectReason.UNSPECIFIED
        ),
    ) -> "FlexlbResponse":
        """Scheduler returned error (e.g. non-200 body). No slave retry / no domain fallback."""
        return cls(
            role_addrs=None,
            connection_failed=False,
            error_code=error_code,
            error_message=error_message,
            admission_reject_reason=admission_reject_reason,
            enqueued_by_master=False,
        )

    @classmethod
    def connection_failed_response(cls) -> "FlexlbResponse":
        """No response (connection/timeout). Triggers slave retry and domain fallback."""
        return cls(
            role_addrs=None,
            connection_failed=True,
            error_code=None,
            error_message=None,
            admission_reject_reason=AdmissionRejectReason.UNSPECIFIED,
            enqueued_by_master=False,
        )


def _admission_reject_reason_from_response(response) -> AdmissionRejectReason:
    """Read field 9 without interpreting scheduler diagnostic text.

    Old peers that do not yet send the field naturally yield UNSPECIFIED.
    Preserve an unknown numeric value as the local INVALID sentinel so the
    centralized Dash contract cannot mistake it for a legal UNSPECIFIED value.
    """

    raw_reason = getattr(response, "admission_reject_reason", 0)
    try:
        return AdmissionRejectReason(int(raw_reason))
    except (TypeError, ValueError):
        route_logger.error("Unknown FlexLB admission rejection reason: %r", raw_reason)
        return AdmissionRejectReason.INVALID


def vit_hash_deadline(input: GenerateInput) -> float:
    configured_timeout = input.generate_config.mm_timeout_ms
    if not configured_timeout or configured_timeout <= 0:
        configured_timeout = max(
            (
                i.mm_preprocess_config.mm_timeout_ms
                for i in input.mm_inputs
                if i.mm_preprocess_config.mm_timeout_ms > 0
            ),
            default=120000,
        )
    limits = [configured_timeout]
    for name in ("ttft_timeout_ms", "timeout_ms"):
        limit = getattr(input.generate_config, name, None)
        if limit and limit > 0:
            limits.append(limit)
    return time.monotonic() + min(limits) / 1000.0


def remaining_vit_hash_time(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise FtRuntimeException(
            ExceptionType.GENERATE_TIMEOUT, "ViT hash acquisition timed out"
        )
    return remaining


class MasterClient:
    """Client for FlexLB schedule gRPC API (master and optional slave)."""

    def __init__(self, host_service=None, server_config=None, master_config=None):
        self.master_config = (
            master_config if master_config is not None else MasterConfig()
        )
        self.host_service: Optional[HostService] = host_service
        self._channels: Dict[str, grpc.aio.Channel] = {}
        self._vit_channels = GrpcHostChannelPool(
            options=[
                ("grpc.max_receive_message_length", MAX_METADATA_BYTES),
                ("grpc.max_send_message_length", MAX_METADATA_BYTES),
            ]
        )
        self.latest_queue_length: int = 0

    def _get_grpc_target(self, addr: str) -> str:
        """Resolve gRPC target from service discovery address (ip:HTTP_PORT).

        gRPC port is always derived as HTTP port + FLEXLB_GRPC_PORT_OFFSET.
        """
        ip = addr.split(":")[0]
        try:
            http_port = int(addr.split(":")[1])
            return f"{ip}:{http_port + FLEXLB_GRPC_PORT_OFFSET}"
        except (IndexError, ValueError):
            return f"{ip}:{7001 + FLEXLB_GRPC_PORT_OFFSET}"

    def _get_channel(self, target: str) -> grpc.aio.Channel:
        if target not in self._channels:
            self._channels[target] = grpc.aio.insecure_channel(
                target,
                options=[
                    ("grpc.max_receive_message_length", 16 * 1024 * 1024),
                    ("grpc.max_send_message_length", 16 * 1024 * 1024),
                    ("grpc.keepalive_time_ms", 30000),
                    ("grpc.keepalive_timeout_ms", 10000),
                ],
            )
        return self._channels[target]

    async def close(self) -> None:
        for channel in self._channels.values():
            await channel.close()
        self._channels.clear()
        await self._vit_channels.close()

    def get_latest_queue_length(self) -> int:
        return self.latest_queue_length

    async def _send_schedule_request(
        self,
        addr: str,
        request_pb: "FlexlbScheduleRequestPB",
        timeout_s: Optional[float],
        request_id: int,
    ) -> Optional[FlexlbScheduleResponsePB]:
        """Return the RPC response or None; raise on deadline or cancellation."""
        target = self._get_grpc_target(addr)
        start = time.time()
        trace_metadata = []
        try:
            channel = self._get_channel(target)
            stub = FlexlbServiceStub(channel)
            route_logger.debug(
                "gRPC Schedule sending, request_id=%s, proto_priority=%d",
                request_id,
                request_pb.priority,
            )
            client_span, trace_metadata = start_client_span(
                "rtp_llm.flexlb.schedule", target
            )
            if client_span is not None:
                # The platform indexes the internal ID's string form for span search.
                # Same contract as the generate_stream_call / fetch_response spans.
                client_span.set_attribute(trace_attrs.REQUEST_ID, str(request_id))
                client_span.set_attribute(
                    trace_attrs.RTP_LLM_VIT_ROUTE_ONLY, request_pb.vit_route_only
                )
                client_span.set_attribute(
                    "rtp_llm.schedule.seq_len", request_pb.seq_len
                )
                client_span.set_attribute(
                    "rtp_llm.schedule.has_selected_vit",
                    request_pb.HasField("selected_vit"),
                )
            try:
                response = await stub.Schedule(
                    request_pb,
                    timeout=timeout_s,
                    metadata=trace_metadata or None,
                )
            except BaseException as error:
                if client_span is not None:
                    if isinstance(error, grpc.aio.AioRpcError):
                        client_span.set_attribute(
                            trace_attrs.RPC_RESPONSE_STATUS_CODE, error.code().name
                        )
                        client_span.finish(error=error, error_type="RpcError")
                    elif isinstance(error, asyncio.CancelledError):
                        client_span.finish(error=error, error_type="Cancelled")
                    else:
                        client_span.finish(error=error, error_type="RpcError")
                raise
            if client_span is not None:
                # The transport succeeded whatever the business code says; the
                # sibling fetch_response CLIENT span already ships this key, so it
                # is known not to disturb the platform's token aggregation.
                client_span.set_attribute(
                    trace_attrs.RPC_RESPONSE_STATUS_CODE, grpc.StatusCode.OK.name
                )
                client_span.set_attribute(
                    trace_attrs.RTP_LLM_SCHEDULE_CODE, int(response.code)
                )
                client_span.set_attribute(
                    "rtp_llm.schedule.enqueued_by_master", response.enqueued_by_master
                )
                if response.real_master_host:
                    client_span.set_attribute(
                        "rtp_llm.schedule.real_master_host", response.real_master_host
                    )
                if response.HasField("lifecycle"):
                    client_span.set_attribute(
                        "rtp_llm.schedule.request_state", response.lifecycle.state
                    )
                # A rejecting business code on an otherwise successful transport is
                # still a failed schedule: the caller raises FtRuntimeException on
                # it (see the SUCCESS_CODE branch below). Closing this span as OK
                # would contradict the code just recorded above and hide the
                # rejection from status-based filtering on the CLIENT span.
                if int(response.code) != SUCCESS_CODE:
                    client_span.finish(error_type="FlexlbBusinessRejected")
                else:
                    client_span.finish()
            return response
        except grpc.aio.AioRpcError as e:
            elapsed = time.time() - start
            route_logger.error(
                "gRPC schedule failed, addr=%s, request_id=%s, status=%s, detail=%s, elapsed=%.3fs",
                addr,
                request_id,
                e.code(),
                e.details(),
                elapsed,
            )
            if e.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                if not request_pb.vit_route_only:
                    await self._best_effort_cancel(
                        stub,
                        request_id,
                        CANCEL_REASON_DEADLINE_EXCEEDED,
                        trace_metadata,
                    )
                raise FtRuntimeException(
                    exception_type=ExceptionType.DEADLINE_EXCEEDED,
                    message=f"FlexLB schedule deadline exceeded for request {request_id}",
                ) from e
            return None
        except asyncio.CancelledError:
            if "stub" in locals() and not request_pb.vit_route_only:
                await self._best_effort_cancel(
                    stub, request_id, CANCEL_REASON_CLIENT_CANCELLED, trace_metadata
                )
            raise
        except Exception as e:
            elapsed = time.time() - start
            route_logger.exception(
                "Unexpected gRPC error, addr=%s, request_id=%s, elapsed=%.3fs",
                addr,
                request_id,
                elapsed,
            )
            return None

    @staticmethod
    async def _best_effort_cancel(
        stub, request_id: int, reason: int, metadata=None
    ) -> None:
        try:
            await stub.Cancel(
                FlexlbCancelRequestPB(request_id=request_id, reason=reason),
                timeout=1.0,
                # Retain the failed Schedule's ancestry even after its span ends.
                metadata=metadata or None,
            )
        except Exception:
            route_logger.warning(
                "best-effort FlexLB cancel failed, request_id=%s, reason=%s",
                request_id,
                reason,
                exc_info=True,
            )

    async def get_backend_role_addrs(
        self,
        block_cache_keys: list[int],
        cache_key_block_size: int,
        input: GenerateInput,
        request_id: int,
        input_pb: Optional["GenerateInputPB"] = None,
        *,
        cache_affinity_keys: Optional[List[str]] = None,
        selected_vit: Optional[Dict[str, Any]] = None,
        seq_len: Optional[int] = None,
        vit_only: bool = False,
        timeout_s: Optional[float] = None,
    ) -> FlexlbResponse:
        """
        Resolve backend role addrs from FlexLB scheduler (master, then slave on connection failure).

        request_id is frontend-generated and only used for logging.
        Only connection_failed triggers slave retry and domain fallback.
        The caller omits input_pb when Master does not require it.
        """
        master_addr = self.host_service.get_master_addr() if self.host_service else None
        if not master_addr:
            return FlexlbResponse.connection_failed_response()

        slave_addr = None
        if self.host_service:
            slave_addr = getattr(self.host_service, "get_slave_addr", lambda: None)()

        ttft_timeout_ms = getattr(
            input.generate_config, "ttft_timeout_ms", None
        ) or getattr(input.generate_config, "timeout_ms", None)
        if ttft_timeout_ms is None or ttft_timeout_ms <= 0:
            ttft_timeout_ms = self.master_config.master_default_timeout_ms
        default_timeout_s = ttft_timeout_ms / 1000.0 if ttft_timeout_ms > 0 else None
        timeout_s = (
            min(timeout_s, default_timeout_s)
            if timeout_s is not None and default_timeout_s is not None
            else (timeout_s or default_timeout_s)
        )

        with internal_span("rtp_llm.flexlb.prepare_request"):
            gc = input.generate_config
            api_key = self._extract_api_key(input)
            priority = self._extract_priority(input)
            request_pb = FlexlbScheduleRequestPB(
                request_id=request_id,
                block_cache_keys=block_cache_keys,
                seq_len=input.prompt_length if seq_len is None else seq_len,
                generate_timeout=ttft_timeout_ms,
                request_time_ms=int(time.time() * 1000),
                max_new_tokens=gc.max_new_tokens,
                num_beams=gc.num_beams,
                force_disable_sp_run=gc.force_disable_sp_run,
                model="engine_service",
                api_key=api_key,
                cache_key_block_size=cache_key_block_size,
                priority=priority,
            )
            request_pb.cache_affinity_keys.extend(cache_affinity_keys or [])
            request_pb.vit_route_only = vit_only
            if selected_vit is not None:
                for name in (
                    "role",
                    "server_ip",
                    "http_port",
                    "grpc_port",
                    "group",
                    "worker_generation",
                ):
                    value = selected_vit.get(name)
                    if value is not None:
                        setattr(request_pb.selected_vit, name, value)
            if input_pb is not None and not vit_only:
                request_pb.generate_input = input_pb.SerializeToString()

        async def send_to(addr):
            nonlocal input_pb
            with internal_span(
                "rtp_llm.flexlb.schedule_attempt",
                **{
                    "request_id": str(request_id),
                    "rtp_llm.schedule.target_role": (
                        "discovered_master"
                        if addr == master_addr
                        else "discovered_slave"
                    ),
                },
            ):
                started_at = time.monotonic()
                response = await self._send_schedule_request(
                    addr, request_pb, timeout_s, request_id
                )
                # A heartbeat can be stale, or a follower can forward to a BATCH leader.
                # Both rejection forms are emitted before scheduler admission.
                if (
                    input_pb is None
                    and not vit_only
                    and response is not None
                    and (
                        response.code == ExceptionType.MASTER_GENERATE_INPUT_REQUIRED
                        or (
                            response.code == ExceptionType.MASTER_INVALID_REQUEST
                            and response.error_message
                            == "missing serialized generate_input for batch dispatch"
                        )
                    )
                    and not response.success
                    and not response.enqueued_by_master
                    and not response.server_status
                    and not response.HasField("lifecycle")
                ):
                    with internal_span("rtp_llm.flexlb.prepare_required_input"):
                        input_pb = trans_input(input)
                        request_pb.generate_input = input_pb.SerializeToString()
                    remaining = (
                        timeout_s - (time.monotonic() - started_at)
                        if timeout_s is not None
                        else None
                    )
                    if remaining is not None and remaining <= 0:
                        raise FtRuntimeException(
                            ExceptionType.DEADLINE_EXCEEDED,
                            "schedule deadline exceeded",
                        )
                    response = await self._send_schedule_request(
                        addr, request_pb, remaining, request_id
                    )
                return response

        response = await send_to(master_addr)

        if response is None and slave_addr:
            route_logger.info(
                "Master connection failed, retrying slave, slave=%s, request_id=%s",
                slave_addr,
                request_id,
            )
            response = await send_to(slave_addr)

        if response is None:
            return FlexlbResponse.connection_failed_response()

        if not vit_only:
            self.latest_queue_length = response.queue_length

        if response.code != SUCCESS_CODE:
            # Only an unadmitted stale selection can be retried with the same request id.
            if (
                selected_vit is not None
                and response.code == VIT_ROUTE_STALE_CODE
                and not response.HasField("lifecycle")
            ):
                return FlexlbResponse.error_response(
                    response.code, response.error_message
                )
            admission_reject_reason = _admission_reject_reason_from_response(response)
            try:
                exception_type = ExceptionType(response.code)
            except ValueError:
                exception_type = ExceptionType.MASTER_NO_AVAILABLE_WORKER
            message = response.error_message or "master schedule error"
            route_logger.error(
                "Master schedule error, request_id=%s, error_code=%s, "
                "error_message=%s, admission_reject_reason=%s",
                request_id,
                response.code,
                message,
                admission_reject_reason.name,
            )
            error = FtRuntimeException(
                exception_type=exception_type,
                message=message,
                admission_reject_reason=admission_reject_reason,
                resource_role=_RESOURCE_ROLE_TAGS.get(
                    getattr(response, "exhausted_role", 0)
                ),
            )
            kmonitor.report(
                AccMetrics.MASTER_ROUTE_ERROR_QPS_METRIC,
                1,
                {"error_code": str(response.code), **resource_role_metric_tags(error)},
            )
            raise error

        role_addrs = [
            RoleAddr(
                role=_resolve_role_from_server_status(s),
                ip=s.server_ip,
                http_port=s.http_port,
                grpc_port=s.grpc_port,
            )
            for s in response.server_status
        ]
        result = FlexlbResponse.ok(
            role_addrs, enqueued_by_master=response.enqueued_by_master
        )
        result.result = {
            "server_status": [
                {
                    "role": s.role,
                    "server_ip": s.server_ip,
                    "http_port": s.http_port,
                    "grpc_port": s.grpc_port,
                    "group": s.group or None,
                    "worker_generation": s.worker_generation,
                }
                for s in response.server_status
            ]
        }
        return result

    @staticmethod
    def _extract_api_key(input: GenerateInput) -> str:
        headers = getattr(input, "headers", None)
        if not headers:
            return ""
        api_key = headers.get("x-api-key") or headers.get("api-key")
        if api_key:
            return api_key
        auth = headers.get("authorization", "")
        if auth.startswith(BEARER_PREFIX):
            return auth[len(BEARER_PREFIX) :].strip()
        return ""

    @staticmethod
    def _extract_priority(input: GenerateInput) -> int:
        return extract_qos_priority(input)

    async def get_vit_cache_metadata(
        self,
        address: RoleAddr,
        keys: List[str],
        input: Optional[GenerateInput] = None,
        *,
        deadline: Optional[float] = None,
    ):
        """Probe hashes, then submit only missing media when routing requires them.

        With media input, an unsupported hash RPC returns None so the caller can
        clear the ViT affinity pin and use the legacy embedding route. Required
        hash acquisition errors and timeouts still fail the request.
        """
        unique_keys = list(dict.fromkeys(keys))
        probe = MultimodalHashRequestPB(keys=unique_keys)
        probe_timeout = DEFAULT_REQUEST_TIMEOUT_SEC
        if input is not None:
            inspection_enabled = write_inspection_context(probe, input.headers)
            probe.request_id = input.request_id
            probe.timeout_ms = max(0, input.generate_config.timeout_ms or 0)
            probe.defer_inspection = inspection_enabled is not False
            # The first hash probe carries only keys, even on a warm hit.
            check_download_urls(item.url for item in input.mm_inputs)
            input.greennet_verified_vit = None
            input.deferred_inspection = None
            if deadline is None:
                deadline = vit_hash_deadline(input)
            try:
                configured_probe_ms = int(
                    os.environ.get(
                        "VIT_HASH_PROBE_TIMEOUT_MS", DEFAULT_VIT_HASH_PROBE_TIMEOUT_MS
                    )
                )
            except ValueError:
                configured_probe_ms = DEFAULT_VIT_HASH_PROBE_TIMEOUT_MS
            probe_timeout = min(
                max(1, configured_probe_ms) / 1000.0, remaining_vit_hash_time(deadline)
            )
        with internal_span(
            "rtp_llm.vit.hash_probe",
            **{
                trace_attrs.REQUEST_ID: (
                    str(input.request_id) if input is not None else ""
                ),
                "rtp_llm.vit.key_count": len(unique_keys),
                "rtp_llm.rpc.timeout_ms": probe_timeout * 1000,
            },
        ):
            metadata = await self._get_vit_metadata(
                address,
                probe,
                probe_timeout,
                headers=input.headers if input is not None else None,
                fallback_on_unimplemented=input is not None,
                request_id=input.request_id if input is not None else None,
            )
        if metadata is _HASH_RPC_UNSUPPORTED:
            route_logger.info(
                "ViT hash RPC unavailable at %s:%s; using legacy multimodal routing",
                address.ip,
                address.grpc_port,
            )
            return None
        if input is None:
            return metadata
        entries = {
            e["key"]: e
            for e in (metadata or {}).get("entries", [])
            if isinstance(e, dict) and isinstance(e.get("key"), str)
        }
        missing = {
            key
            for key in unique_keys
            if not entries.get(key, {}).get(
                "hash_hit", entries.get(key, {}).get("hit", False)
            )
        }
        ticket = (metadata or {}).get("inspection_ticket") or ""
        if ticket:
            missing.update(
                key
                for key in unique_keys
                if not entries.get(key, {}).get("greennet_passed")
            )
        if not missing:
            if ticket:
                input.deferred_inspection = (address.ip, address.grpc_port, ticket)
            self._record_greennet_approval(
                input, address, unique_keys, entries, metadata
            )
            return metadata

        from rtp_llm.cpp.model_rpc.model_rpc_client import iter_multimodal_inputs

        # The cache-hit probe carries no URLs. On a miss serialize each distinct
        # missing input once, without copying image/video data into embeddings.
        with internal_span(
            "rtp_llm.vit.prepare_missing_inputs",
            **{
                trace_attrs.REQUEST_ID: str(input.request_id),
                "rtp_llm.vit.missing_key_count": len(missing),
            },
        ):
            inputs = MultimodalInputsPB(
                request_id=input.request_id, inspection_ticket=ticket
            )
            region = input.headers.get("region")
            if region:
                # Request-level: one value for every multimodal input submitted below.
                inputs.region = region
            write_inspection_context(inputs, input.headers)
            submitted = set()
            for key, item in zip(
                keys, iter_multimodal_inputs(input, input.generate_config)
            ):
                if key in missing and key not in submitted:
                    inputs.multimodal_inputs.add().CopyFrom(item)
                    submitted.add(key)
            if submitted != missing:
                raise FtRuntimeException(
                    ExceptionType.MM_PROCESS_ERROR, "Missing ViT submission inputs"
                )
        remaining = remaining_vit_hash_time(deadline)
        with internal_span(
            "rtp_llm.vit.hash_fill",
            **{
                trace_attrs.REQUEST_ID: str(input.request_id),
                "rtp_llm.vit.missing_key_count": len(missing),
                "rtp_llm.rpc.timeout_ms": remaining * 1000,
            },
        ):
            filled = await self._get_vit_metadata(
                address,
                MultimodalHashRequestPB(
                    keys=[key for key in unique_keys if key in missing],
                    inputs=inputs,
                    timeout_ms=max(1, int(remaining * 1000)),
                ),
                remaining,
                required=True,
                headers=input.headers,
                fallback_on_unimplemented=True,
                request_id=input.request_id,
            )
        if filled is _HASH_RPC_UNSUPPORTED:
            return None
        if metadata and filled.get("worker_instance") != metadata.get(
            "worker_instance"
        ):
            raise FtRuntimeException(
                ExceptionType.ROUTE_ERROR, "ViT restarted during hash acquisition"
            )
        if ticket:
            if filled.get("inspection_ticket") != ticket:
                raise FtRuntimeException(
                    ExceptionType.MM_PROCESS_ERROR,
                    "ViT inspection ticket changed during hash fill",
                )
            input.deferred_inspection = (address.ip, address.grpc_port, ticket)
        entries.update({e["key"]: e for e in filled.get("entries", [])})
        if any(
            not entries.get(key, {}).get(
                "hash_hit", entries.get(key, {}).get("hit", False)
            )
            for key in unique_keys
        ):
            raise FtRuntimeException(
                ExceptionType.MM_PROCESS_ERROR, "ViT returned incomplete feature hashes"
            )
        filled["entries"] = [entries[key] for key in unique_keys]
        self._record_greennet_approval(input, address, unique_keys, entries, filled)
        return filled

    @staticmethod
    def _record_greennet_approval(
        input: GenerateInput,
        address: RoleAddr,
        keys: List[str],
        entries: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if keys and (
            (metadata or {}).get("input_inspection_disabled") is True
            or all(entries[key].get("greennet_passed") is True for key in keys)
        ):
            input.greennet_verified_vit = (address.ip, address.grpc_port, tuple(keys))

    async def _get_vit_metadata(
        self,
        address,
        request,
        timeout_sec,
        required=False,
        headers=None,
        fallback_on_unimplemented=False,
        request_id=None,
    ):
        started = time.monotonic()
        try:
            with internal_span(
                "rtp_llm.vit.channel_acquire",
                **{
                    trace_attrs.REQUEST_ID: str(request_id),
                    "server.address": address.ip,
                    "server.port": address.grpc_port,
                },
            ):
                channel = await self._vit_channels.get(
                    f"{address.ip}:{address.grpc_port}"
                )
            from rtp_llm.telemetry.vit_rpc import (
                INTERNAL_REQUEST_ID_METADATA_KEY,
                vit_client_span,
            )

            metadata = list(dashscope_greennet_metadata(headers))
            if request_id not in (None, "", 0):
                metadata.append((INTERNAL_REQUEST_ID_METADATA_KEY, str(request_id)))
            with vit_client_span(
                "GetMultimodalHashes",
                f"{address.ip}:{address.grpc_port}",
                request,
                metadata,
            ) as metadata:
                response = await MultimodalRpcServiceStub(channel).GetMultimodalHashes(
                    request,
                    timeout=timeout_sec,
                    metadata=metadata,
                )
            with internal_span("rtp_llm.vit.metadata_decode"):
                return metadata_from_proto(response)
        except grpc.RpcError as error:
            if (
                fallback_on_unimplemented
                and error.code() == grpc.StatusCode.UNIMPLEMENTED
            ):
                return _HASH_RPC_UNSUPPORTED
            if required:
                code = (
                    ExceptionType.GENERATE_TIMEOUT
                    if error.code() == grpc.StatusCode.DEADLINE_EXCEEDED
                    else ExceptionType.MM_PROCESS_ERROR
                )
                message = error.details() or "ViT hash acquisition failed"
                for key, value in error.trailing_metadata() or ():
                    if key == "grpc-status-details-bin":
                        try:
                            details = ErrorDetailsPB.FromString(value)
                            code = ExceptionType(details.error_code)
                            message = details.error_message or message
                        except (DecodeError, ValueError):
                            pass  # Keep the gRPC-derived error for malformed or unknown codes.
                        break
                raise FtRuntimeException(code, message) from error
            route_logger.warning(
                "ViT hash probe unavailable, request_id=%s, address=%s:%s, status=%s",
                request_id,
                address.ip,
                address.grpc_port,
                error.code(),
            )
            return None
        except (TimeoutError, OSError, ValueError) as error:
            if required:
                code = (
                    ExceptionType.GENERATE_TIMEOUT
                    if isinstance(error, TimeoutError)
                    else ExceptionType.MM_PROCESS_ERROR
                )
                raise FtRuntimeException(
                    code, f"ViT hash acquisition failed: {type(error).__name__}"
                ) from error
            route_logger.warning(
                "ViT hash probe failed, request_id=%s: %s", request_id, error
            )
            return None
        finally:
            route_logger.debug(
                "ViT hash RPC request_id=%s required=%s elapsed_ms=%.3f",
                request_id,
                required,
                (time.monotonic() - started) * 1000,
            )
