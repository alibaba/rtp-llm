import asyncio
import inspect
import logging
import os
import time
import zlib
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Set,
)

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import RoleAddr, RoleType
from rtp_llm.config.model_config import ModelConfig as PyModelConfig
from rtp_llm.cpp.model_rpc.model_rpc_client import (
    ModelRpcClient,
    _split_host_port,
    multimodal_cache_keys,
    trans_input,
)
from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.ops import SpeculativeExecutionConfig, VitSeparation
from rtp_llm.server.cache_key_routing import (
    get_block_cache_keys,
    get_v41_cache_key_seed,
    route_cache_keys_for_page_rr,
)
from rtp_llm.server.host_service import HostService, HostServiceArgs
from rtp_llm.server.master_client import (
    VIT_ROUTE_STALE_CODE,
    FlexlbResponse,
    MasterClient,
)
from rtp_llm.server.misc import format_exception
from rtp_llm.server.mm_cache_metadata import MAX_METADATA_KEYS
from rtp_llm.server.mm_cache_routing import multimodal_routing_tokens
from rtp_llm.server.recent_cache_key_window import RecentCacheKeyWindow
from rtp_llm.server.request_headers import (
    extract_correlation_request_id,
    extract_trace_id,
)
from rtp_llm.telemetry import attributes as trace_attrs
from rtp_llm.telemetry import start_internal_span
from rtp_llm.utils.base_model_datatypes import (
    GenerateInput,
    GenerateOutputs,
    MultimodalTokenExpansion,
    RequestInfo,
)
from rtp_llm.utils.time_util import Timer

if TYPE_CHECKING:
    from rtp_llm.config.py_config_modules import PyEnvConfigs

route_logger = logging.getLogger("route_logger")


def get_role_names(role_addrs: List[RoleAddr]) -> Set[str]:
    """Return the set of human-readable role names from a list of RoleAddr."""
    return {role_addr.role.name for role_addr in role_addrs}


PD_ROUTE_RETRY_ON_UNAVAILABLE_ENV = "RTP_LLM_PD_ROUTE_RETRY_ON_UNAVAILABLE"
DEFAULT_PD_ROUTE_RETRY_ON_UNAVAILABLE = 3
_RETRYABLE_ROUTE_EXCEPTION_TYPES = frozenset(
    {
        ExceptionType.GET_HOST_FAILED,
        ExceptionType.GET_CONNECTION_FAILED,
        ExceptionType.CONNECT_FAILED,
        ExceptionType.CONNECT_TIMEOUT,
        ExceptionType.CONNECTION_RESET_BY_PEER,
        # Master admission can be retried when no worker was available yet.
        ExceptionType.MASTER_NO_AVAILABLE_WORKER,
    }
)
_TERMINAL_ROUTE_EXCEPTION_TYPES = frozenset(
    {
        ExceptionType.PRIORITY_PREEMPTED,
        ExceptionType.PRIORITY_ADMISSION_REJECTED,
        ExceptionType.RESOURCE_EXHAUSTED,
        ExceptionType.ADMISSION_UNAVAILABLE,
        ExceptionType.BATCH_SLO_EXPIRED,
    }
)


class BackendRPCServerVisitor:
    def __init__(
        self,
        max_seq_len: int,  # max_seq_len_ from ModelConfig
        seq_size_per_block: int,  # seq_size_per_block_ from ModelConfig
        pd_sep_config,  # PDSepConfig from ops
        addresses: list[str],  # RPC addresses for data parallel communication
        sp_config: Optional[SpeculativeExecutionConfig] = None,
        grpc_config=None,  # Optional GrpcConfig
        vit_separation: Optional[VitSeparation] = None,  # Optional VitSeparation
        server_config=None,
        master_config=None,
        parallelism_config=None,
        prefill_cp_config=None,
        source_role: str = "frontend",
        mm_model_config=None,
        model_config=None,
    ) -> None:
        """Initialize BackendRPCServerVisitor.

        Args:
            max_seq_len: Maximum sequence length from ModelConfig
            seq_size_per_block: Sequence size per block from ModelConfig
            pd_sep_config: PDSepConfig from ops
            addresses: List of RPC addresses for data parallel communication
            sp_config: Optional SpeculativeExecutionConfig
            grpc_config: Optional GrpcConfig for client configuration
            vit_separation: Optional VitSeparation for multimodal models
            server_config: Optional ServerConfig for master configuration
            master_config: Optional MasterConfig for master client configuration
            parallelism_config: Optional ParallelismConfig for page-RR route cache keys
            prefill_cp_config: Optional PrefillCPConfig for page-RR route cache keys
            source_role: Caller role used for request-info correlation fields.
        """
        self.cache_key_seed = (
            get_v41_cache_key_seed(model_config) if model_config is not None else 0
        )
        self.remote_vit = vit_separation == VitSeparation.VIT_SEPARATION_REMOTE
        self.max_seq_len = max_seq_len
        self.seq_size_per_block = seq_size_per_block
        self.pd_sep_config = pd_sep_config
        self._local_prefill_addresses = (
            list(addresses) if pd_sep_config.role_type == RoleType.PREFILL else []
        )
        self.sp_config = sp_config
        self.source_role = source_role
        self.mm_model_config = mm_model_config
        self._mm_cache_routing = (
            vit_separation == VitSeparation.VIT_SEPARATION_REMOTE
            and getattr(pd_sep_config, "role_type", None)
            in (RoleType.FRONTEND, RoleType.PREFILL)
            and mm_model_config is not None
        )
        self.source_ip = str(getattr(server_config, "ip", "") or "")
        assert self.max_seq_len > 0

        max_rpc_timeout_ms = pd_sep_config.max_rpc_timeout_ms

        # Get client_config from grpc_config if provided, otherwise use empty dict
        if grpc_config is not None:
            client_config = grpc_config.get_client_config()
        else:
            client_config = {}

        self.model_rpc_client = ModelRpcClient(
            addresses=addresses,
            client_config=client_config,
            max_rpc_timeout_ms=max_rpc_timeout_ms,
            role_type=pd_sep_config.role_type,
        )

        host_args = HostServiceArgs.create_from_env()
        self._prefill_has_decode_routing = bool(host_args.decode_domain or host_args.master_domain)
        self.backend_role_list = self.get_backend_role_list(
            self.pd_sep_config, host_args, vit_separation
        )
        self.host_service = HostService(host_args)
        self.master_config = master_config
        self._page_rr_route_cache_keys = False
        self._page_rr_cp_size = 1
        # _prefill_cp_active only depends on the CP config: an explicitly passed
        # prefill_cp_config must take effect even without parallelism_config.
        cp_config = prefill_cp_config or getattr(
            parallelism_config, "prefill_cp_config", None
        )
        self._prefill_cp_active = bool(
            cp_config and (cp_config.is_enabled() or cp_config.is_prefill_enabled())
        )
        if parallelism_config is not None:
            tp_size = int(getattr(parallelism_config, "tp_size", 1) or 1)
            configured_cp_size = int(getattr(cp_config, "prefill_cp_size", 0) or 0)
            page_rr_cp_size = configured_cp_size or tp_size
            kv_cache_sharded = bool(getattr(cp_config, "kv_cache_sharded", False))
            if kv_cache_sharded and page_rr_cp_size > 1:
                self._page_rr_route_cache_keys = True
                self._page_rr_cp_size = page_rr_cp_size
        self.master_client = MasterClient(
            host_service=self.host_service,
            server_config=server_config,
            master_config=master_config,
        )
        self.recent_cache_key_window = RecentCacheKeyWindow()
        self.frontend_recent_cache_key_window = RecentCacheKeyWindow()
        self.pd_route_retry_on_unavailable = self._pd_route_retry_on_unavailable()
        self.request_id_factory: Optional[Callable[[], int]] = None
        self._decode_inflight: dict[tuple[str, int], int] = {}
        self._decode_inflight_tokens: dict[tuple[str, int], int] = {}

    @staticmethod
    def _pd_route_retry_on_unavailable() -> int:
        raw = os.environ.get(PD_ROUTE_RETRY_ON_UNAVAILABLE_ENV, "")
        if not raw:
            return DEFAULT_PD_ROUTE_RETRY_ON_UNAVAILABLE
        try:
            return max(0, int(raw))
        except ValueError:
            route_logger.warning(
                "Invalid %s=%r, falling back to default retry count %s",
                PD_ROUTE_RETRY_ON_UNAVAILABLE_ENV,
                raw,
                DEFAULT_PD_ROUTE_RETRY_ON_UNAVAILABLE,
            )
            return DEFAULT_PD_ROUTE_RETRY_ON_UNAVAILABLE

    @staticmethod
    def _is_retryable_route_rpc_error(e: BaseException) -> bool:
        # Use an explicit allowlist. Numeric ranges are not stable retry
        # contracts: cancellation, validation, and execution errors also use
        # values in the 8000+ range and must not be resubmitted with a new id.
        if isinstance(e, FtRuntimeException):
            try:
                exception_type = e.exception_type
                if exception_type in _TERMINAL_ROUTE_EXCEPTION_TYPES:
                    return False
                return exception_type in _RETRYABLE_ROUTE_EXCEPTION_TYPES
            except (TypeError, ValueError):
                pass
        text = str(e)
        return (
            "StatusCode.UNAVAILABLE" in text
            or "grpc_status:14" in text
            or "recvmsg:Connection timed out" in text
            or "Socket closed" in text
        )

    async def close(self) -> None:
        try:
            await self.model_rpc_client.close()
        finally:
            await self.master_client.close()

    def set_request_id_factory(self, factory: Callable[[], int]) -> None:
        self.request_id_factory = factory

    @staticmethod
    def get_backend_role_list(
        pd_sep_config,
        host_args: HostServiceArgs,
        vit_separation: Optional[VitSeparation] = None,
    ) -> List[RoleType]:
        logging.info(f"pd_sep_config: {pd_sep_config.to_string()}")
        role_list: List[RoleType] = []

        if (
            vit_separation == VitSeparation.VIT_SEPARATION_REMOTE
            and host_args.vit_domain
        ):
            role_list.append(RoleType.VIT)
            logging.info("Added VIT role")

        config_role_type = pd_sep_config.role_type

        if config_role_type == RoleType.PREFILL:
            role_list.append(RoleType.DECODE)
        elif config_role_type == RoleType.DECODE:
            role_list.append(RoleType.PREFILL)
        elif config_role_type == RoleType.FRONTEND:
            if host_args.prefill_domain and not (
                host_args.master_domain
                or host_args.decode_domain
                or host_args.pdfusion_domain
            ):
                raise ValueError(
                    "FRONTEND with a Prefill domain requires a Master, Decode, or PDFUSION domain"
                )
            logging.info(
                f"Checking FRONTEND roles: decode_domain={host_args.decode_domain}, prefill_domain={host_args.prefill_domain}, pdfusion_domain={host_args.pdfusion_domain}"
            )
            if host_args.decode_domain:
                role_list.append(RoleType.DECODE)
                logging.info("Added DECODE role for FRONTEND type")
            if host_args.prefill_domain:
                role_list.append(RoleType.PREFILL)
                logging.info("Added PREFILL role for FRONTEND type")
            if host_args.pdfusion_domain:
                role_list.append(RoleType.PDFUSION)
                logging.info("Added PDFUSION role for FRONTEND type")

        logging.info(f"configured backend role list: {role_list}")
        return role_list

    async def get_master_route_addrs(
        self, input: GenerateInput
    ) -> Optional[FlexlbResponse]:
        try:
            route_result = await self._get_master_route_addrs(input)
        except BaseException as error:
            metric_tags = dict(getattr(input, "frontend_metric_tags", {}) or {})
            metric_tags["error_code"] = format_exception(error).get(
                "error_code_str", ""
            )
            kmonitor.report(AccMetrics.MASTER_ROUTE_ERROR_QPS_METRIC, 1, metric_tags)
            raise
        if route_result is not None:
            self._report_master_route_failure(input, route_result)
        return route_result

    async def _get_master_route_addrs(
        self, input: GenerateInput
    ) -> Optional[FlexlbResponse]:
        """
        Resolve role addrs from FlexLB master (and slave on connection failure).
        Returns None on success; on failure returns FlexlbResponse for routing decisions.
        request_id is frontend-generated and is not overwritten.
        """
        input.mm_token_expansion = None
        token_expansion = None
        if isinstance(input, GenerateInput) and (
            input.token_ids.dim() == 1
            or (input.token_ids.dim() == 2 and input.token_ids.shape[0] == 1)
        ):
            token_ids = input.get_token_ids_list()
        else:
            token_ids = (
                input.token_ids.tolist()[0]
                if len(input.token_ids.shape) == 2
                else input.token_ids.tolist()
            )
        route_args = {}
        selected_vit = None
        prepared = getattr(input, "v41_inputs", None)
        if self.remote_vit and prepared is not None and prepared.images:
            timeout_ms = (
                input.generate_config.ttft_timeout_ms
                or input.generate_config.timeout_ms
                or self.master_client.master_config.master_default_timeout_ms
            )
            if timeout_ms <= 0:
                timeout_ms = self.master_client.master_config.master_default_timeout_ms
            deadline = time.monotonic() + timeout_ms / 1000.0
            vit_result = await self.master_client.get_backend_role_addrs(
                block_cache_keys=[],
                cache_key_block_size=self._cache_key_block_size(),
                input=input,
                request_id=input.request_id,
                vit_only=True,
                timeout_s=timeout_ms / 1000.0,
            )
            if not vit_result.is_ok:
                return vit_result
            selected_vit = vit_result.role_addrs[0]
            route_args["selected_vit"] = vit_result.result["server_status"][0]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FtRuntimeException(
                    ExceptionType.DEADLINE_EXCEEDED, "ViT routing deadline exceeded"
                )
            route_args["timeout_s"] = remaining
        if getattr(self, "_mm_cache_routing", False) and getattr(
            input, "mm_inputs", None
        ):
            keys = multimodal_cache_keys(input)
            metadata = None
            if keys and len(keys) <= 256 and all(len(key) <= 4096 for key in keys):
                vit_result = await self.master_client.get_backend_role_addrs(
                    block_cache_keys=[],
                    cache_key_block_size=self._cache_key_block_size(),
                    input=input,
                    request_id=input.request_id,
                    cache_affinity_keys=keys,
                    vit_only=True,
                )
                if vit_result.is_ok:
                    vit_addrs = [
                        addr
                        for addr in vit_result.role_addrs
                        if addr.role == RoleType.VIT
                    ]
                    if len(vit_addrs) != 1:
                        raise FtRuntimeException(
                            ExceptionType.ROUTE_ERROR,
                            "master returned invalid ViT route",
                        )
                    selected_vit = vit_addrs[0]
                    selected_status = None
                    for status in (vit_result.result or {}).get("server_status", []):
                        if not isinstance(status, dict):
                            continue
                        role = status.get("role")
                        role_name = (
                            role
                            if isinstance(role, str)
                            else getattr(role, "name", None)
                        )
                        if role_name == RoleType.VIT.name:
                            selected_status = dict(status)
                            selected_status["role"] = RoleType.VIT.name
                            break
                    if selected_status is None:
                        raise FtRuntimeException(
                            ExceptionType.ROUTE_ERROR,
                            "master returned ViT route without matching server status",
                        )
                    route_args["selected_vit"] = selected_status
                    metadata = await self.master_client.get_vit_cache_metadata(
                        selected_vit, keys, input=input
                    )
                    if metadata is None:
                        # A proxy without the hash RPC uses the normal embedding
                        # route, which preserves inference without ViT cache affinity.
                        selected_vit = None
                        route_args.pop("selected_vit")
                elif not vit_result.connection_failed and vit_result.error_code not in (
                    404,
                    405,
                    501,
                ):
                    return vit_result
            try:
                expanded_spans = []
                token_ids, full_length = multimodal_routing_tokens(
                    token_ids,
                    self.mm_model_config.mm_sep_tokens,
                    self.mm_model_config.include_sep_tokens,
                    keys,
                    metadata,
                    self.max_seq_len,
                    compact=True,
                    expanded_spans=expanded_spans,
                )
                if selected_vit is not None and full_length is None:
                    raise ValueError(
                        "ViT did not return complete routing hashes within the sequence limit"
                    )
                if full_length is not None:
                    token_expansion = MultimodalTokenExpansion(
                        token_ids, expanded_spans
                    )
                    route_args["seq_len"] = full_length - input.prefix_length
            except (
                ValueError,
                KeyError,
                TypeError,
                ImportError,
                OverflowError,
            ) as error:
                if selected_vit is not None:
                    raise FtRuntimeException(
                        ExceptionType.MM_PROCESS_ERROR,
                        f"Cannot expand ViT routing tokens: {error}",
                    ) from error
                route_logger.warning(
                    "Invalid ViT routing metadata, request_id=%s", input.request_id
                )
                token_ids = []
            # Retain only compact int32 ids and segment offsets for the model RPC.
            # Drop the much larger metadata representation before scheduling.
            metadata = None
        # Without ViT metadata, token_ids is only the text prefix before the
        # first media tag. Hashing the original media placeholder or tokens
        # after it would claim KV cache hits for content not yet expanded.
        # Keep hash generation at the physical KV block granularity. Page-RR
        # routing samples canonical keys from this full logical-block key list;
        # it must not recompute request hashes with the virtual block size.
        full_block_cache_keys = get_block_cache_keys(
            token_ids,
            self.seq_size_per_block,
            v41_inputs=input.v41_inputs,
            cache_key_seed=self.cache_key_seed,
        )
        block_cache_keys = self._route_cache_keys(full_block_cache_keys)
        self._report_recent_cache_key_metrics(block_cache_keys)
        if getattr(input, "_frontend_batch_cache_probe", False):
            # Native batch metrics reuse the actual routing hashes, including
            # resolved MM metadata, without repeating hashing or route RPCs.
            input._frontend_batch_cache_probe = False
            self._report_frontend_cache_key_metrics(input, [block_cache_keys])
        del token_ids, full_block_cache_keys

        try:
            retry_vit_route = False
            input.mm_token_expansion = token_expansion
            route_result = await self.master_client.get_backend_role_addrs(
                block_cache_keys=block_cache_keys,
                cache_key_block_size=self._cache_key_block_size(),
                input=input,
                request_id=input.request_id,
                input_pb=trans_input(input),
                **route_args,
            )
            if (
                selected_vit is not None
                and token_expansion is not None
                and route_result.error_code == VIT_ROUTE_STALE_CODE
            ):
                # Expanded length may select a different group; old hashes are
                # only hints for the old worker and must not survive re-routing.
                retry_vit_route = True
                route_args.pop("selected_vit")
                route_args.pop("seq_len", None)
                selected_vit = None
                token_expansion = None
                input.mm_token_expansion = None
                route_result = await self.master_client.get_backend_role_addrs(
                    block_cache_keys=[],
                    cache_key_block_size=self._cache_key_block_size(),
                    input=input,
                    request_id=input.request_id,
                    cache_affinity_keys=keys,
                    vit_only=True,
                    **route_args,
                )
            if (
                route_result.is_ok
                and retry_vit_route
                and selected_vit is None
                and getattr(self, "_mm_cache_routing", False)
                and getattr(input, "mm_inputs", None)
            ):
                # After fallback/reselection, acquire the chosen worker's
                # hashes before making the final prefill decision.
                new_vits = [
                    a for a in route_result.role_addrs if a.role == RoleType.VIT
                ]
                statuses = (route_result.result or {}).get("server_status", [])
                status = next(
                    (
                        s
                        for s in statuses
                        if isinstance(s, dict) and s.get("role") == RoleType.VIT.name
                    ),
                    None,
                )
                if len(new_vits) != 1 or status is None:
                    raise FtRuntimeException(
                        ExceptionType.ROUTE_ERROR, "Invalid replacement ViT route"
                    )
                selected_vit = new_vits[0]
                metadata = await self.master_client.get_vit_cache_metadata(
                    selected_vit, keys, input=input
                )
                original_tokens = input.token_ids.reshape(-1).tolist()
                expanded_spans = []
                token_ids, full_length = multimodal_routing_tokens(
                    original_tokens,
                    self.mm_model_config.mm_sep_tokens,
                    self.mm_model_config.include_sep_tokens,
                    keys,
                    metadata,
                    self.max_seq_len,
                    compact=True,
                    expanded_spans=expanded_spans,
                )
                if full_length is None and metadata is not None:
                    raise FtRuntimeException(
                        ExceptionType.MM_PROCESS_ERROR,
                        "Incomplete replacement ViT routing hashes",
                    )
                block_cache_keys = self._route_cache_keys(
                    get_block_cache_keys(token_ids, self.seq_size_per_block)
                )
                if full_length is None:
                    selected_vit = None
                    route_args.pop("seq_len", None)
                else:
                    token_expansion = MultimodalTokenExpansion(
                        token_ids, expanded_spans
                    )
                    route_args.update(
                        selected_vit=status, seq_len=full_length - input.prefix_length
                    )
                    input.mm_token_expansion = token_expansion
                del metadata, original_tokens, token_ids
                route_result = await self.master_client.get_backend_role_addrs(
                    block_cache_keys=block_cache_keys,
                    cache_key_block_size=self._cache_key_block_size(),
                    input=input,
                    request_id=input.request_id,
                    input_pb=trans_input(input),
                    **route_args,
                )
        except BaseException:
            input.mm_token_expansion = None
            raise

        if route_result.is_ok:
            if selected_vit is not None and selected_vit not in route_result.role_addrs:
                input.mm_token_expansion = None
                raise FtRuntimeException(
                    ExceptionType.ROUTE_ERROR, "master changed the selected ViT route"
                )
            input.generate_config.role_addrs = route_result.role_addrs
            input.enqueued_by_master = route_result.enqueued_by_master
            input.mm_token_expansion = token_expansion
            route_logger.debug(
                "master route success, request_id=%s, addrs=%s",
                input.request_id,
                route_result.role_addrs,
            )
            kmonitor.report(AccMetrics.MASTER_ROUTE_QPS_METRIC, 1)
            return None

        route_logger.error(
            "master route failed, request_id=%s, connection_failed=%s, error_code=%s, error_message=%s",
            input.request_id,
            route_result.connection_failed,
            route_result.error_code,
            route_result.error_message or "",
        )
        input.mm_token_expansion = None
        return route_result

    def _report_master_route_failure(
        self, input: GenerateInput, route_result: FlexlbResponse
    ) -> None:
        if route_result.connection_failed:
            route_error = FtRuntimeException(
                ExceptionType.GET_CONNECTION_FAILED,
                "FlexLB master and slave connections failed",
            )
            error_code = format_exception(route_error)["error_code_str"]
        elif route_result.error_code is not None:
            try:
                route_error = FtRuntimeException(
                    ExceptionType(route_result.error_code),
                    route_result.error_message or "master route failed",
                )
                error_code = format_exception(route_error)["error_code_str"]
            except ValueError:
                error_code = str(route_result.error_code)
        else:
            route_error = FtRuntimeException(
                ExceptionType.ROUTE_ERROR,
                route_result.error_message or "master route failed",
            )
            error_code = format_exception(route_error)["error_code_str"]
        metric_tags = dict(getattr(input, "frontend_metric_tags", {}) or {})
        metric_tags["error_code"] = error_code
        kmonitor.report(
            AccMetrics.MASTER_ROUTE_ERROR_QPS_METRIC,
            1,
            metric_tags,
        )

    def _report_recent_cache_key_metrics(self, block_cache_keys: List[int]) -> None:
        try:
            snapshot = self.recent_cache_key_window.record(block_cache_keys)
            kmonitor.report(
                AccMetrics.RECENT_CACHE_KEY_REQUEST_COUNT_METRIC,
                1,
            )
            if snapshot.request_occurrences <= 0:
                kmonitor.report(
                    AccMetrics.RECENT_CACHE_KEY_EMPTY_REQUEST_COUNT_METRIC,
                    1,
                )
            kmonitor.report(
                AccMetrics.RECENT_CACHE_KEY_HIT_COUNT_METRIC,
                snapshot.request_hit_occurrences,
            )
            kmonitor.report(
                AccMetrics.RECENT_CACHE_KEY_TOTAL_COUNT_METRIC,
                snapshot.request_occurrences,
            )
            kmonitor.report(
                GaugeMetrics.RECENT_CACHE_KEY_HIT_RATIO_METRIC,
                snapshot.request_hit_ratio,
            )
        except Exception:
            route_logger.exception("failed to report recent cache key metrics")

    def _frontend_route_cache_keys(self, input: GenerateInput) -> List[List[int]]:
        token_ids = input.token_ids.tolist()
        prompts = token_ids if len(input.token_ids.shape) == 2 else [token_ids]
        if getattr(self, "_mm_cache_routing", False) and input.mm_inputs:
            # Until ViT resolves media hashes, only the text prefix is safe to
            # compare. Keep metrics independent of the routing RPC and deadline.
            keys = multimodal_cache_keys(input)
            prompts = [
                multimodal_routing_tokens(
                    prompt,
                    self.mm_model_config.mm_sep_tokens,
                    self.mm_model_config.include_sep_tokens,
                    keys,
                    None,
                    self.max_seq_len,
                    compact=True,
                )[0]
                for prompt in prompts
            ]
        return [
            self._route_cache_keys(
                get_block_cache_keys(
                    prompt_token_ids,
                    self.seq_size_per_block,
                    v41_inputs=getattr(input, "v41_inputs", None),
                    cache_key_seed=self.cache_key_seed,
                )
            )
            for prompt_token_ids in prompts
        ]

    def _report_frontend_cache_key_metrics(
        self, input: GenerateInput, prompt_cache_keys: List[List[int]]
    ) -> None:
        try:
            tags = dict(input.frontend_metric_tags)
            for block_cache_keys in prompt_cache_keys:
                snapshot = self.frontend_recent_cache_key_window.record(
                    block_cache_keys
                )
                kmonitor.report(
                    AccMetrics.FRONTEND_RECENT_CACHE_KEY_REQUEST_COUNT_METRIC,
                    1,
                    tags,
                )
                if snapshot.request_occurrences <= 0:
                    kmonitor.report(
                        AccMetrics.FRONTEND_RECENT_CACHE_KEY_EMPTY_REQUEST_COUNT_METRIC,
                        1,
                        tags,
                    )
                kmonitor.report(
                    AccMetrics.FRONTEND_RECENT_CACHE_KEY_HIT_COUNT_METRIC,
                    snapshot.request_hit_occurrences,
                    tags,
                )
                kmonitor.report(
                    AccMetrics.FRONTEND_RECENT_CACHE_KEY_TOTAL_COUNT_METRIC,
                    snapshot.request_occurrences,
                    tags,
                )
                kmonitor.report(
                    GaugeMetrics.FRONTEND_RECENT_CACHE_KEY_HIT_RATIO_METRIC,
                    snapshot.request_hit_ratio,
                    tags,
                )
        except Exception:
            route_logger.exception("failed to report frontend recent cache key metrics")

    @staticmethod
    def _frontend_cache_metrics_enabled(input: GenerateInput) -> bool:
        return bool(getattr(input, "frontend_metric_tags", None))

    def _route_cache_keys(self, block_cache_keys: List[int]) -> List[int]:
        return route_cache_keys_for_page_rr(
            block_cache_keys, self._page_rr_route_cache_keys, self._page_rr_cp_size
        )

    def _cache_key_block_size(self) -> int:
        if self._page_rr_route_cache_keys and self._page_rr_cp_size > 1:
            return self.seq_size_per_block * self._page_rr_cp_size
        return self.seq_size_per_block

    @staticmethod
    def _compute_decode_routing_key(input: GenerateInput) -> Optional[int]:
        token_ids = getattr(input, "token_ids", None)
        if not isinstance(token_ids, torch.Tensor):
            return None
        if token_ids.dim() == 2 and token_ids.size(0) != 1:
            return None
        if token_ids.numel() < 512:
            return None
        prefix = (
            token_ids.detach()
            .cpu()
            .reshape(-1)[:4096]
            .to(dtype=torch.int32)
            .contiguous()
        )
        return zlib.crc32(prefix.numpy().tobytes())

    def _rebalance_decode_role_addr(
        self, role_addrs: List[RoleAddr]
    ) -> List[RoleAddr]:
        role_vip_map = getattr(self.host_service, "role_vip_map", None)
        decode_vip = role_vip_map.get(RoleType.DECODE) if role_vip_map else None
        if decode_vip is None:
            return role_addrs
        hosts = decode_vip.get_hosts()
        if not hosts or len(hosts) <= 1:
            return role_addrs
        inflight = getattr(self, "_decode_inflight", None)
        if not inflight:
            return role_addrs
        inflight_tokens = getattr(self, "_decode_inflight_tokens", {})
        for idx, addr in enumerate(role_addrs):
            if getattr(addr, "role", None) != RoleType.DECODE:
                continue
            home_key = (addr.ip, int(addr.http_port))
            home_count = inflight.get(home_key, 0)
            home_tokens = inflight_tokens.get(home_key, 0)
            best_host = min(
                hosts,
                key=lambda h: (
                    inflight.get((h.ip, int(h.port)), 0),
                    inflight_tokens.get((h.ip, int(h.port)), 0),
                    0 if (h.ip, int(h.port)) == home_key else 1,
                ),
            )
            best_key = (best_host.ip, int(best_host.port))
            if best_key == home_key:
                continue
            best_count = inflight.get(best_key, 0)
            best_tokens = inflight_tokens.get(best_key, 0)
            if (home_count - best_count >= 2) or (
                home_count > best_count and (home_tokens - best_tokens) >= 32768
            ):
                new_addrs = list(role_addrs)
                new_addrs[idx] = RoleAddr(
                    role=RoleType.DECODE,
                    ip=best_host.ip,
                    grpc_port=int(best_host.port) + 1,
                    http_port=int(best_host.port),
                )
                return new_addrs
        return role_addrs

    def _acquire_decode_load(
        self, input: GenerateInput
    ) -> tuple[Optional[tuple[str, int]], int]:
        generate_config = getattr(input, "generate_config", None)
        addrs = getattr(generate_config, "role_addrs", None) or []
        for addr in addrs:
            if getattr(addr, "role", None) == RoleType.DECODE:
                ip = getattr(addr, "ip", None)
                port = getattr(addr, "http_port", None)
                if ip is None or port is None:
                    continue
                key = (str(ip), int(port))
                inflight = getattr(self, "_decode_inflight", None)
                if inflight is None:
                    inflight = {}
                    self._decode_inflight = inflight
                inflight_tokens = getattr(self, "_decode_inflight_tokens", None)
                if inflight_tokens is None:
                    inflight_tokens = {}
                    self._decode_inflight_tokens = inflight_tokens
                tokens = max(0, int(getattr(input, "prompt_length", 0) or 0))
                inflight[key] = inflight.get(key, 0) + 1
                inflight_tokens[key] = inflight_tokens.get(key, 0) + tokens
                return key, tokens
        return None, 0

    def _release_decode_load(
        self, key: Optional[tuple[str, int]], tokens: int
    ) -> None:
        if key is None:
            return
        inflight = getattr(self, "_decode_inflight", None)
        if inflight is not None:
            remaining = inflight.get(key, 0) - 1
            if remaining > 0:
                inflight[key] = remaining
            else:
                inflight.pop(key, None)
        inflight_tokens = getattr(self, "_decode_inflight_tokens", None)
        if inflight_tokens is not None:
            remaining_tokens = inflight_tokens.get(key, 0) - tokens
            if remaining_tokens > 0:
                inflight_tokens[key] = remaining_tokens
            else:
                inflight_tokens.pop(key, None)

    async def get_domain_route_addrs(self, input: GenerateInput):
        specified_roles = {addr.role for addr in input.generate_config.role_addrs}
        missing_roles = [
            role for role in self.backend_role_list if role not in specified_roles
        ]
        if not missing_roles:
            return
        need_routing_key = (
            RoleType.DECODE in missing_roles or RoleType.PREFILL in missing_roles
        )
        routing_key = (
            self._compute_decode_routing_key(input) if need_routing_key else None
        )
        decode_routing_key = routing_key if RoleType.DECODE in missing_roles else None
        prefill_routing_key = routing_key if RoleType.PREFILL in missing_roles else None
        if decode_routing_key is not None or prefill_routing_key is not None:
            role_addrs: List[RoleAddr] = self.host_service.get_backend_role_addrs(
                missing_roles,
                decode_routing_key=decode_routing_key,
                prefill_routing_key=prefill_routing_key,
            )
        else:
            role_addrs = self.host_service.get_backend_role_addrs(missing_roles)
        if role_addrs:
            if decode_routing_key is not None:
                role_addrs = self._rebalance_decode_role_addr(role_addrs)
            input.generate_config.role_addrs.extend(role_addrs)
            route_logger.warning(
                "fallback to host service, request_id=%s, addrs=%s",
                input.request_id,
                role_addrs,
            )
            kmonitor.report(
                AccMetrics.DOMAIN_ROUTE_QPS_METRIC,
                1,
            )
        else:
            route_logger.error(
                "host service failed, request_id=%s, missing_roles=%s",
                input.request_id,
                missing_roles,
            )

    async def _expand_pd_multimodal_tokens(self, input: GenerateInput):
        # Domain and explicitly supplied routes bypass Master preselection, but
        # Decode still consumes exactly the frontend-expanded token layout.
        if (
            not self._mm_cache_routing
            or not input.mm_inputs
            or input.mm_token_expansion is not None
            or (
                not input.generate_config.can_use_pd_separation
                and not input.enqueued_by_master
            )
            or next(
                (
                    addr.role
                    for addr in input.generate_config.role_addrs
                    if addr.ip and addr.role in (RoleType.DECODE, RoleType.PDFUSION)
                ),
                None,
            ) != RoleType.DECODE
        ):
            return
        vit_addrs = [
            a for a in input.generate_config.role_addrs if a.role == RoleType.VIT
        ]
        if len(vit_addrs) != 1:
            raise FtRuntimeException(
                ExceptionType.ROUTE_ERROR,
                "PD multimodal expansion requires one selected ViT",
            )
        keys = multimodal_cache_keys(input)
        metadata = None
        if (
            keys
            and len(keys) <= MAX_METADATA_KEYS
            and all(0 < len(key) <= 4096 for key in keys)
        ):
            metadata = await self.master_client.get_vit_cache_metadata(
                vit_addrs[0], keys, input=input
            )
        if metadata is None:
            if input.enqueued_by_master:
                raise FtRuntimeException(
                    ExceptionType.MM_PROCESS_ERROR,
                    "ViT routing hashes are unavailable for the admitted request",
                )
            # Decode forwards non-PD requests to Prefill, which can compute the
            # embeddings and expand the original tokens using the regular RPC.
            input.generate_config.can_use_pd_separation = False
            return
        spans = []
        try:
            token_ids, full_length = multimodal_routing_tokens(
                input.token_ids.reshape(-1).tolist(),
                self.mm_model_config.mm_sep_tokens,
                self.mm_model_config.include_sep_tokens,
                keys,
                metadata,
                self.max_seq_len,
                compact=True,
                expanded_spans=spans,
            )
            if full_length is None:
                raise ValueError("Selected ViT did not return complete routing hashes")
        except (ValueError, KeyError, TypeError, ImportError, OverflowError) as error:
            raise FtRuntimeException(
                ExceptionType.MM_PROCESS_ERROR,
                f"Cannot expand PD multimodal tokens: {error}",
            ) from error
        input.mm_token_expansion = MultimodalTokenExpansion(token_ids, spans)

    async def route_ips(self, input: GenerateInput):
        # PD node selection span: master routing is a real RPC round-trip that
        # directly delays TTFT. Child of the HTTP SERVER span (same contextvars
        # chain as model_rpc_client.enqueue); no-op when telemetry is off.
        # INTERNAL kind: this wraps the whole in-process routing stage, and the
        # role_addrs / use_local paths involve no outbound call at all.
        # Created BEFORE the proactive rejection check so throttled requests
        # still get a route span carrying the rejection diagnostics (otherwise
        # the rejection path would be invisible in the trace).
        route_span = start_internal_span("rtp_llm.master_route")
        if route_span is not None:
            # Bailian Unitrace index key (see rtp_llm/telemetry/attributes.py)
            route_span.set_attribute(trace_attrs.REQUEST_ID, str(input.request_id))
        route_source = "none"
        route_error_type = ""
        try:
            # proactive rejection: check cached queue length before making request to master
            if self.master_config:
                threshold = self.master_config.master_queue_reject_threshold
                queue_length = self.host_service.get_queue_length()
                if queue_length > threshold:
                    route_logger.warning(
                        f"FlexLb cached queue length {queue_length} exceeds threshold "
                        f"{threshold}, "
                        f"proactively rejecting request <{input.request_id}>"
                    )
                    kmonitor.report(AccMetrics.MASTER_QUEUE_REJECT_QPS_METRIC, 1)
                    exc = FtRuntimeException(
                        exception_type=ExceptionType.TRAFFIC_LIMIT_ERROR,
                        message=f"Flexlb queue length {queue_length} exceeds threshold {threshold}",
                    )
                    if route_span is not None:
                        route_span.set_attribute(
                            trace_attrs.RTP_LLM_ROUTE_QUEUE_LENGTH, queue_length
                        )
                        route_span.set_attribute(
                            trace_attrs.RTP_LLM_ROUTE_QUEUE_REJECT_THRESHOLD,
                            threshold,
                        )
                    route_error_type = "TrafficLimit"
                    raise exc
            with Timer() as route_timer:
                role_addrs_specified = bool(input.generate_config.role_addrs)
                if role_addrs_specified:
                    route_source = "request"
                master_addr = self.host_service.get_master_addr()
                route_logger.debug("routing to master: %s", master_addr)

                input_token_batched = False
                if len(input.token_ids.shape) == 2 and input.token_ids.size(0) != 1:
                    input_token_batched = True

                master_route_result: Optional[FlexlbResponse] = None
                master_route_succeeded = False
                if not role_addrs_specified and master_addr and not input_token_batched:
                    with Timer() as master_route_timer:
                        master_route_result = await self.get_master_route_addrs(input)
                    kmonitor.report(
                        GaugeMetrics.MASTER_ROUTE_RT_METRIC,
                        master_route_timer.cost_ms(),
                    )
                    if master_route_result is None:
                        # get_master_route_addrs returns None on success
                        master_route_succeeded = True
                        route_source = "master"
                elif not role_addrs_specified:
                    route_logger.warning(
                        "master address: %s or input token batched: %s is not valid, fallback to domain routing",
                        master_addr,
                        input_token_batched,
                    )
                specified_roles = {
                    addr.role for addr in input.generate_config.role_addrs
                }
                need_domain_routing = not set(self.backend_role_list).issubset(
                    specified_roles
                )
                allow_domain_fallback = master_route_result is None or (
                    master_route_result.connection_failed
                )
                if (
                    not input.generate_config.role_addrs or need_domain_routing
                ) and allow_domain_fallback:
                    with Timer() as domain_route_timer:
                        await self.get_domain_route_addrs(input)
                    kmonitor.report(
                        GaugeMetrics.DOMAIN_ROUTE_RT_METRIC,
                        domain_route_timer.cost_ms(),
                    )
                    route_source = (
                        "request+domain_fallback"
                        if role_addrs_specified
                        else (
                            "master+domain_fallback"
                            if master_route_succeeded
                            else "domain_fallback"
                        )
                    )
                route_logger.debug("routing to master done")

            kmonitor.report(GaugeMetrics.ROUTE_RT_METRIC, route_timer.cost_ms())
            final_roles = {
                addr.role for addr in input.generate_config.role_addrs if addr.ip
            }
            if (
                RoleType.PREFILL not in final_roles
                and self._local_prefill_addresses
                and not getattr(input, "enqueued_by_master", False)
                and (
                    RoleType.DECODE in final_roles
                    or not self._prefill_has_decode_routing
                )
            ):
                # This HTTP entry belongs to a real Prefill backend. Preserve an
                # externally selected Prefill, otherwise advertise the local DP
                # serving rank for Decode's handoff rather than requiring self
                # registration in the external routing source. A pre-enqueued
                # Master route cannot change Prefill: that node may already own
                # the request, so incomplete reserved routes still fail below.
                local_address = self._local_prefill_addresses[
                    input.request_id % len(self._local_prefill_addresses)
                ]
                try:
                    local_ip, local_port = _split_host_port(local_address)
                except ValueError:
                    route_logger.warning(
                        "Invalid local Prefill RPC address: %s", local_address
                    )
                    local_ip, local_port = "", 0
                if local_ip and local_port > 0:
                    input.generate_config.role_addrs.append(
                        RoleAddr(
                            role=RoleType.PREFILL,
                            ip=local_ip,
                            http_port=local_port - 1,
                            grpc_port=local_port,
                        )
                    )
                    final_roles.add(RoleType.PREFILL)
            if not final_roles:
                route_error = FtRuntimeException(
                    ExceptionType.ROUTE_ERROR,
                    "request_id=%s no backend role addresses found after routing"
                    % input.request_id,
                )
                if (
                    master_route_result is not None
                    and not master_route_result.is_ok
                    and master_route_result.error_code is not None
                ):
                    route_error.rtp_error_code = master_route_result.error_code
                raise route_error
            await self._expand_pd_multimodal_tokens(input)
        except BaseException as e:
            if route_span is not None:
                route_span.set_attribute(trace_attrs.RTP_LLM_ROUTE_SOURCE, route_source)
                if isinstance(e, asyncio.CancelledError):
                    route_error_type = "Cancelled"
                elif isinstance(e, FtRuntimeException):
                    route_span.set_attribute(
                        trace_attrs.RTP_LLM_ERROR_CODE,
                        int(getattr(e, "rtp_error_code", e.exception_type)),
                    )
                    if not route_error_type:
                        route_error_type = "RouteError"
                route_span.finish(error=e, error_type=route_error_type)
            raise
        if route_span is not None:
            route_span.set_attribute(trace_attrs.RTP_LLM_ROUTE_SOURCE, route_source)
            route_span.finish()

    def check_sp_supported(self, input: GenerateInput):
        if not self.sp_config or not self.sp_config.model_type:
            return
        if input.generate_config.force_disable_sp_run:
            return

        # speculative decoding does not support batched input
        if len(input.token_ids.shape) == 2 and input.token_ids.size(0) != 1:
            raise FtRuntimeException(
                ExceptionType.UNSUPPORTED_OPERATION,
                "speculative decoding does not support batched input",
            )
        # speculative decoding does not support num_return_sequences > 1 or num_beams > 1
        if (
            input.generate_config.num_return_sequences > 1
            or input.generate_config.has_num_beams()
        ):
            raise FtRuntimeException(
                ExceptionType.UNSUPPORTED_OPERATION,
                "speculative decoding does not support num_return_sequences > 1 or num_beams > 1",
            )
        # speculative decoding does not support return_all_probs
        if input.generate_config.return_all_probs:
            raise FtRuntimeException(
                ExceptionType.UNSUPPORTED_OPERATION,
                "speculative decoding does not support return_all_probs",
            )

    def check_prefill_cp_supported(self, input: GenerateInput) -> None:
        if not self._prefill_cp_active:
            return

        unsupported = []
        if input.generate_config.calculate_loss:
            unsupported.append("calculate_loss")
        if input.generate_config.return_all_hidden_states:
            unsupported.append("return_all_hidden_states")
        if unsupported:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "prefill context parallelism does not support request option(s): "
                + ", ".join(unsupported),
            )

    def fill_request_info(self, input: GenerateInput) -> None:
        if getattr(input, "request_info", None) is None:
            input.request_info = RequestInfo()

        request_info = input.request_info
        if not request_info.source_role:
            request_info.source_role = self.source_role

        source_role = (request_info.source_role or self.source_role).lower()
        if source_role == "dash":
            if not request_info.dash_ip:
                request_info.dash_ip = self.source_ip
        elif not request_info.frontend_ip:
            request_info.frontend_ip = self.source_ip

        trace_id = str(
            getattr(input.generate_config, "trace_id", "")
            or extract_trace_id(getattr(input, "headers", None))
            or ""
        )
        if not request_info.trace_id:
            request_info.trace_id = trace_id
        if not getattr(input.generate_config, "trace_id", "") and request_info.trace_id:
            input.generate_config.trace_id = request_info.trace_id

        if not request_info.request_id:
            request_info.request_id = (
                extract_correlation_request_id(getattr(input, "headers", None))
                or request_info.trace_id
                or str(input.request_id)
            )

    def _validate_input(self, input: GenerateInput) -> None:
        if input.prompt_length <= 0:
            raise FtRuntimeException(
                ExceptionType.LONG_PROMPT_ERROR,
                f"model tokens can not be empty, request length is {input.prompt_length}",
            )
        if input.generate_config.is_prefill_only():
            if input.prompt_length > self.max_seq_len:
                raise FtRuntimeException(
                    ExceptionType.LONG_PROMPT_ERROR,
                    f"model max tokens is {self.max_seq_len}, "
                    f"request length is {input.prompt_length}, max_new_tokens is 0",
                )
            return
        max_new_tokens = min(
            self.max_seq_len - input.prompt_length,
            input.generate_config.max_new_tokens,
        )
        if max_new_tokens <= 0:
            raise FtRuntimeException(
                ExceptionType.LONG_PROMPT_ERROR,
                f"model max tokens is {self.max_seq_len}, "
                f"request length is {input.prompt_length}, max_new_tokens is {max_new_tokens}",
            )

    @torch.inference_mode()
    async def enqueue(
        self, input: GenerateInput
    ) -> AsyncGenerator[GenerateOutputs, None]:
        def set_aux_info(e: BaseException) -> None:
            if getattr(e, "aux_info", None):
                return
            aux_info = {
                "input_len": input.prompt_length,
                "output_len": 0,
                "step_output_len": 0,
                "reuse_len": 0,
            }
            role_addrs = input.generate_config.role_addrs or []
            if role_addrs:
                aux_info["role_addrs"] = [
                    role_addr.model_dump(mode="json") for role_addr in role_addrs
                ]
                roles = {
                    str(getattr(role_addr.role, "name", role_addr.role))
                    for role_addr in role_addrs
                }
                aux_info["pd_sep"] = {"PREFILL", "DECODE"}.issubset(roles)
            e.aux_info = aux_info

        try:
            self.fill_request_info(input)
            input.generate_config.validate()
            self._validate_input(input)
            self.check_sp_supported(input)
            self.check_prefill_cp_supported(input)
        except BaseException as e:
            set_aux_info(e)
            raise

        # Count each submitted prompt once, independently of route retries.
        if self._frontend_cache_metrics_enabled(input):
            try:
                prompt_cache_keys = self._frontend_route_cache_keys(input)
                self._report_frontend_cache_key_metrics(input, prompt_cache_keys)
            except Exception:
                route_logger.exception("failed to collect frontend cache keys")

        async def route_and_enqueue(attempt_input: GenerateInput):
            if self.host_service.service_available:
                await self.route_ips(attempt_input)
            return self.model_rpc_client.enqueue(attempt_input)

        async def stream_with_aux_info():
            attempt = 0
            attempt_input = input
            is_streaming = bool(getattr(input.generate_config, "is_streaming", False))
            first_exc: Optional[BaseException] = None
            observer_failure_logged = False

            def observe_backend_output(output: Any, output_attempt: int) -> None:
                nonlocal observer_failure_logged
                observer = getattr(input, "frontend_metric_observer", None)
                if observer is None:
                    return
                try:
                    observer(output, output_attempt)
                except Exception:
                    if not observer_failure_logged:
                        observer_failure_logged = True
                        logging.exception(
                            "failed to observe raw backend frontend metrics"
                        )

            while True:
                yielded_output = False
                stream = None
                decode_load_key: Optional[tuple[str, int]] = None
                decode_load_tokens = 0
                try:
                    stream = await route_and_enqueue(attempt_input)
                    decode_load_key, decode_load_tokens = self._acquire_decode_load(
                        attempt_input
                    )
                    try:
                        if is_streaming:
                            async for output in stream:
                                observe_backend_output(output, attempt)
                                if getattr(output, "frontend_metric_only", False):
                                    continue
                                yielded_output = True
                                yield output
                        else:
                            buffered_outputs = []
                            async for output in stream:
                                observe_backend_output(output, attempt)
                                if getattr(output, "frontend_metric_only", False):
                                    continue
                                buffered_outputs.append(output)
                            yielded_output = True
                            for output in buffered_outputs:
                                yield output
                        return
                    finally:
                        # Each attempt owns its inner stream. Closing this wrapper
                        # must release it before retrying or returning to the caller;
                        # ModelRpcClient still owns finished-RPC EOF settlement.
                        try:
                            close = getattr(stream, "aclose", None)
                            if callable(close):
                                result = close()
                                if inspect.isawaitable(result):
                                    await result
                        except Exception as close_error:
                            # Cleanup must not replace a business error or cause a
                            # successful attempt to retry. Cancellation still escapes.
                            route_logger.warning(
                                "backend stream close failed, request_id=%s: %s",
                                attempt_input.request_id,
                                close_error,
                            )
                except (asyncio.CancelledError, GeneratorExit):
                    # Cancellation and generator teardown are control-flow signals,
                    # never route failures. Do not replace them with a prior retry
                    # exception or start another attempt.
                    raise
                except BaseException as e:
                    set_aux_info(e)
                    if first_exc is None:
                        first_exc = e
                    if (
                        yielded_output
                        or attempt >= self.pd_route_retry_on_unavailable
                        or not self._is_retryable_route_rpc_error(e)
                    ):
                        # After retries, re-raise the ORIGINAL exception to
                        # preserve its error category (e.g. CAPACITY->429 from
                        # the first route failure).  A later attempt may have
                        # hit a different error (e.g. a model-RPC
                        # INTERNAL->500) whose category does not reflect the
                        # root cause; the caller should see the original
                        # exception so that servicer/frontend maps it to the
                        # correct HTTP status code.
                        # A later terminal admission decision is authoritative;
                        # do not hide it behind an earlier retryable transport
                        # or legacy capacity failure.
                        is_terminal_route_decision = (
                            isinstance(e, FtRuntimeException)
                            and e.exception_type in _TERMINAL_ROUTE_EXCEPTION_TYPES
                        )
                        if (
                            first_exc is not None
                            and first_exc is not e
                            and not is_terminal_route_decision
                        ):
                            raise first_exc
                        raise
                    request_id_factory = getattr(self, "request_id_factory", None)
                    if request_id_factory is None:
                        raise
                    attempt += 1
                    attempt_input = replace(
                        input,
                        request_id=request_id_factory(),
                        generate_config=input.generate_config.model_copy(
                            update={"role_addrs": []}
                        ),
                        enqueued_by_master=False,
                    )
                    route_logger.warning(
                        "retrying PD route after retryable RPC error, "
                        "request_id=%s, attempt=%s/%s, error=%s",
                        attempt_input.request_id,
                        attempt,
                        self.pd_route_retry_on_unavailable,
                        e,
                    )
                    await asyncio.sleep(min(0.2, 0.05 * attempt))
                finally:
                    if decode_load_key is not None:
                        self._release_decode_load(decode_load_key, decode_load_tokens)

        return stream_with_aux_info()

    @torch.inference_mode()
    async def batch_enqueue(self, inputs: list[GenerateInput]) -> list[GenerateOutputs | FtRuntimeException]:
        if not inputs:
            return []
        for input in inputs:
            self.fill_request_info(input)
            input.generate_config.validate()
            self._validate_input(input)
            self.check_sp_supported(input)
            self.check_prefill_cp_supported(input)

        for input in inputs:
            input._frontend_batch_cache_probe = self._frontend_cache_metrics_enabled(
                input
            )
            try:
                if self.host_service.service_available:
                    await self.route_ips(input)
            finally:
                try:
                    # Static/direct routes do not compute routing hashes.
                    if input._frontend_batch_cache_probe:
                        self._report_frontend_cache_key_metrics(
                            input, self._frontend_route_cache_keys(input)
                        )
                except Exception:
                    route_logger.exception(
                        "failed to collect frontend batch cache keys"
                    )
                finally:
                    del input._frontend_batch_cache_probe

        outputs = await self._enqueue_routed_batches(inputs)
        for input, output in zip(inputs, outputs):
            if isinstance(output, FtRuntimeException):
                continue
            observer = getattr(input, "frontend_metric_observer", None)
            if observer is not None:
                try:
                    # Unary batch RPC has one terminal snapshot per item and
                    # no visitor retries. Do not replay it through enqueue().
                    observer(output, 0)
                except Exception:
                    logging.exception("failed to observe batch frontend metrics")
        return outputs

    async def _enqueue_routed_batches(
        self, inputs: list[GenerateInput]
    ) -> list[GenerateOutputs | FtRuntimeException]:
        # Keep each item's route, including any Prefill already selected by Master.
        # A Decode batch RPC can only attach to one Prefill endpoint.
        groups = {}
        for index, input in enumerate(inputs):
            addresses = input.generate_config.role_addrs
            target = next(
                (
                    (addr.role, addr.ip, addr.grpc_port)
                    for addr in addresses
                    if addr.ip and addr.role in (RoleType.DECODE, RoleType.PDFUSION)
                ),
                None,
            )
            prefill = next(
                (
                    (addr.ip, addr.grpc_port)
                    for addr in addresses
                    if addr.role == RoleType.PREFILL
                ),
                None,
            )
            key = (target, prefill, input.enqueued_by_master)
            groups.setdefault(key, []).append((index, input))
        if len(groups) == 1:
            return await self.model_rpc_client.batch_enqueue(inputs)

        async def run_group(group):
            try:
                return await self.model_rpc_client.batch_enqueue(
                    [item for _, item in group]
                )
            except FtRuntimeException as error:
                return [error] * len(group)

        results = await asyncio.gather(*(run_group(group) for group in groups.values()))
        indexed_outputs = [
            (index, output)
            for group, outputs in zip(groups.values(), results)
            for (index, _), output in zip(group, outputs)
        ]
        indexed_outputs.sort(key=lambda item: item[0])
        return [output for _, output in indexed_outputs]

    async def prefetch_cache(
        self,
        token_ids: Any,
        ttl_ms: int = 5000,
        request_id: int = 0,
        lora_id: str = "",
        timeout_s: float = 2.0,
    ) -> Dict[str, Any]:
        target_addresses: Optional[List[str]] = None
        if self.host_service.service_available:
            target_roles = [
                role
                for role in (RoleType.PREFILL, RoleType.PDFUSION)
                if role in self.backend_role_list
                and self.host_service.role_vip_map.get(role) is not None
            ]
            if target_roles:
                routing_key: Optional[int] = None
                try:
                    n = (
                        int(token_ids.numel())
                        if hasattr(token_ids, "numel")
                        else len(token_ids)
                    )
                    if n >= 512:
                        if isinstance(token_ids, torch.Tensor):
                            prefix_bytes = (
                                token_ids.detach()
                                .cpu()
                                .reshape(-1)[:4096]
                                .to(dtype=torch.int32)
                                .contiguous()
                                .numpy()
                                .tobytes()
                            )
                        else:
                            import array

                            prefix_seq = list(token_ids)[:4096]
                            arr = array.array("i", prefix_seq)
                            prefix_bytes = arr.tobytes()
                        routing_key = zlib.crc32(prefix_bytes)
                except Exception:
                    routing_key = None
                roles = self.host_service.get_backend_role_addrs(
                    target_roles[:1],
                    refresh=False,
                    prefill_routing_key=routing_key,
                )
                if roles:
                    target_addresses = [f"{addr.ip}:{addr.grpc_port}" for addr in roles]

        return await self.model_rpc_client.prefetch_cache(
            token_ids=token_ids,
            ttl_ms=ttl_ms,
            request_id=request_id,
            lora_id=lora_id,
            target_addresses=target_addresses,
            timeout_s=timeout_s,
        )

    def is_backend_service_ready(self, refresh: bool = False) -> bool:
        roles: List[RoleAddr] = self.host_service.get_backend_role_addrs(
            self.backend_role_list, refresh
        )
        if not roles:
            return False
        for role in self.backend_role_list:
            if role not in [r.role for r in roles]:
                logging.warning(f"role {role} not in available roles {roles}")
                return False
        return True


def create_backend_rpc_server_visitor(
    py_env_configs: "PyEnvConfigs",
    model_config,
    source_role: str = "frontend",
) -> "BackendRPCServerVisitor":
    """Build a `BackendRPCServerVisitor` from `PyEnvConfigs` + a lightweight `ModelConfig`.

    Used by both `FrontendWorker` (historically inline) and `DashScApp` (independent
    process) so they open equivalent channels to the backend without dragging in the
    tokenizer/pipeline machinery. `model_config` only needs `max_seq_len` and
    `attn_config.tokens_per_block`; produce it via `ModelFactory.create_model_config`.
    """
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.distribute.distributed_server import get_dp_rpc_addresses

    engine_config = EngineConfig.create(py_env_configs, nccl_comm_config=None)
    addresses = get_dp_rpc_addresses(py_env_configs)
    vit_separation = None
    if py_env_configs.vit_config:
        vit_separation = py_env_configs.vit_config.vit_separation

    return BackendRPCServerVisitor(
        max_seq_len=model_config.max_seq_len,
        seq_size_per_block=model_config.attn_config.tokens_per_block,
        pd_sep_config=engine_config.pd_sep_config,
        addresses=addresses,
        sp_config=py_env_configs.sp_config,
        grpc_config=py_env_configs.grpc_config,
        vit_separation=vit_separation,
        server_config=py_env_configs.server_config,
        master_config=py_env_configs.master_config,
        parallelism_config=engine_config.parallelism_config,
        prefill_cp_config=py_env_configs.prefill_cp_config,
        source_role=source_role,
        mm_model_config=getattr(model_config, "mm_model_config", None),
        model_config=model_config,
    )
