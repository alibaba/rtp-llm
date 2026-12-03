import asyncio
import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import torch

from rtp_llm.config.exceptions import (
    AdmissionRejectReason,
    ExceptionType,
    FtRuntimeException,
)
from rtp_llm.config.generate_config import GenerateConfig, RoleAddr, RoleType
from rtp_llm.metrics import AccMetrics, GaugeMetrics
from rtp_llm.server.backend_rpc_server_visitor import (
    BackendRPCServerVisitor,
    get_role_names,
)
from rtp_llm.server.cache_key_routing import route_cache_keys_for_page_rr
from rtp_llm.server.master_client import FlexlbResponse
from rtp_llm.telemetry import attributes as trace_attrs
from rtp_llm.utils.base_model_datatypes import AuxInfo, GenerateOutput, GenerateOutputs


class _FakeTokenIds:
    shape = (3,)


class _FakeGenerateConfig:
    def __init__(
        self,
        is_streaming=False,
        calculate_loss=0,
        return_hidden_states=False,
        return_all_hidden_states=False,
    ):
        self.role_addrs = []
        self.is_streaming = is_streaming
        self.max_new_tokens = 16
        self.calculate_loss = calculate_loss
        self.return_hidden_states = return_hidden_states
        self.return_all_hidden_states = return_all_hidden_states

    def validate(self):
        return None

    def is_prefill_only(self):
        return self.max_new_tokens == 0

    def model_copy(self, update=None):
        copied = _FakeGenerateConfig(
            is_streaming=self.is_streaming,
            calculate_loss=self.calculate_loss,
            return_hidden_states=self.return_hidden_states,
            return_all_hidden_states=self.return_all_hidden_states,
        )
        copied.max_new_tokens = self.max_new_tokens
        copied.role_addrs = list(self.role_addrs)
        for key, value in (update or {}).items():
            setattr(copied, key, value)
        return copied


@dataclass
class _FakeInput:
    generate_config: _FakeGenerateConfig = field(default_factory=_FakeGenerateConfig)
    request_id: int = 123
    token_ids: _FakeTokenIds = field(default_factory=_FakeTokenIds)
    headers = None
    enqueued_by_master: bool = False
    prompt_length: int = 17
    mm_inputs: list = field(default_factory=list)

    def __init__(
        self,
        is_streaming=False,
        generate_config=None,
        request_id=123,
        token_ids=None,
        enqueued_by_master=False,
        prompt_length=17,
        **generate_config_kwargs,
    ):
        # Also accepts the full dataclass field set so dataclasses.replace()
        # (used by the visitor's retry path to stamp a fresh request_id) works.
        if isinstance(is_streaming, _FakeGenerateConfig) and generate_config is None:
            generate_config = is_streaming
        if generate_config is None:
            generate_config = _FakeGenerateConfig(
                is_streaming=is_streaming, **generate_config_kwargs
            )
        self.generate_config = generate_config
        self.request_id = request_id
        self.token_ids = token_ids if token_ids is not None else _FakeTokenIds()
        self.headers = None
        self.mm_inputs = []
        self.enqueued_by_master = enqueued_by_master
        self.prompt_length = prompt_length


class BackendRPCServerVisitorSpeculativeTest(unittest.TestCase):
    def _check_request(self, **overrides):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor.sp_config = SimpleNamespace(model_type="draft")
        request = _FakeInput(generate_config=GenerateConfig(**overrides))
        visitor.check_sp_supported(request)

    def test_speculative_execution_rejects_multiple_sequences_and_beams(self):
        for options in (
            {"num_return_sequences": 2},
            {"num_beams": 2},
            {"num_beams": 1, "variable_num_beams": [2, 1]},
        ):
            with (
                self.subTest(options=options),
                self.assertRaises(FtRuntimeException) as caught,
            ):
                self._check_request(**options)
            self.assertEqual(
                caught.exception.exception_type, ExceptionType.UNSUPPORTED_OPERATION
            )

    def test_single_width_schedule_and_non_speculative_request(self):
        self._check_request(num_beams=1, variable_num_beams=[1, 1])
        self._check_request(variable_num_beams=[2, 1], force_disable_sp_run=True)


class _FakeRouteTokenIds:
    shape = (3,)

    def tolist(self):
        return [1, 2, 3]


class _FakeRouteInput:
    request_id = 456
    token_ids = _FakeRouteTokenIds()
    mm_inputs = ()
    # The visitor routes v41 vision inputs through the master schedule path;
    # non-vision requests carry no v41 payload.
    v41_inputs = None

    def __init__(self):
        self.generate_config = _FakeGenerateConfig()
        self.enqueued_by_master = False


class _FakeHostService:
    service_available = False

    def get_master_addr(self):
        return "master:1234"


class _FakeRouteSpan:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def finish(self, **kwargs):
        pass


class _FakeInputPB:
    def SerializeToString(self):
        return b"serialized-input"


class _FakeMasterClient:
    def __init__(self):
        self.calls = []
        self.role_addrs = [
            RoleAddr(
                role=RoleType.PREFILL, ip="127.0.0.1", http_port=8000, grpc_port=8001
            ),
            RoleAddr(
                role=RoleType.DECODE, ip="127.0.0.2", http_port=9000, grpc_port=9001
            ),
        ]

    async def get_backend_role_addrs(
        self,
        block_cache_keys,
        cache_key_block_size,
        input,
        request_id,
        input_pb=None,
    ):
        self.calls.append(
            {
                "block_cache_keys": block_cache_keys,
                "input": input,
                "request_id": request_id,
                "input_pb": input_pb,
            }
        )
        return FlexlbResponse.ok(self.role_addrs, enqueued_by_master=True)


class BackendRPCServerVisitorRouteCacheKeysTest(unittest.TestCase):
    def test_get_role_names(self):
        role_addrs = [
            RoleAddr(role=RoleType.PREFILL, ip="127.0.0.1", http_port=1, grpc_port=2),
            RoleAddr(role=RoleType.DECODE, ip="127.0.0.2", http_port=3, grpc_port=4),
        ]

        self.assertEqual(get_role_names(role_addrs), {"PREFILL", "DECODE"})

    def test_route_cache_keys_passthrough_when_page_rr_disabled(self):
        self.assertEqual(
            route_cache_keys_for_page_rr([10, 11, 12, 13], False, 4),
            [10, 11, 12, 13],
        )

    def test_route_cache_keys_use_last_rank_canonical_keys_under_page_rr(self):
        self.assertEqual(
            route_cache_keys_for_page_rr(
                [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], True, 4
            ),
            [13, 17, 21],
        )

    def test_route_cache_keys_short_prompt_has_no_complete_virtual_block(self):
        self.assertEqual(route_cache_keys_for_page_rr([10, 11, 12], True, 4), [])

    def test_cache_key_block_size_tracks_routed_key_granularity(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.seq_size_per_block = 256
        visitor._page_rr_route_cache_keys = False
        visitor._page_rr_cp_size = 4
        self.assertEqual(visitor._cache_key_block_size(), 256)

        visitor._page_rr_route_cache_keys = True
        self.assertEqual(visitor._cache_key_block_size(), 1024)


class BackendRPCServerVisitorFrontendCacheMetricTest(unittest.TestCase):

    def test_remote_vit_request_denominator_counts_prompts_in_a_mixed_batch(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        inputs = [
            SimpleNamespace(mm_inputs=["a", "b"]),
            SimpleNamespace(mm_inputs=[]),
            SimpleNamespace(v41_inputs=SimpleNamespace(images=["c"])),
            SimpleNamespace(v41_inputs=SimpleNamespace(images=[])),
        ]
        with patch(
            "rtp_llm.server.backend_rpc_server_visitor.kmonitor.report"
        ) as report:
            visitor.remote_vit = False
            visitor._report_vit_requests(inputs)
            report.assert_not_called()
            visitor.remote_vit = True
            visitor._report_vit_requests(inputs)
            report.assert_called_once_with(
                AccMetrics.VIT_MULTIMODAL_REQUEST_QPS_METRIC, 2
            )

    def test_frontend_cache_metrics_are_opt_in(self):
        self.assertFalse(
            BackendRPCServerVisitor._frontend_cache_metrics_enabled(
                SimpleNamespace(frontend_metric_tags={})
            )
        )
        self.assertTrue(
            BackendRPCServerVisitor._frontend_cache_metrics_enabled(
                SimpleNamespace(frontend_metric_tags={"source": "frontend"})
            )
        )

    def test_reports_every_prompt_with_frontend_tags(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor.seq_size_per_block = 16
        visitor.cache_key_seed = 0
        visitor._page_rr_route_cache_keys = False
        visitor._page_rr_cp_size = 1
        visitor.frontend_recent_cache_key_window = SimpleNamespace(
            record=lambda keys: SimpleNamespace(
                request_occurrences=len(keys),
                request_hit_occurrences=1,
                request_hit_ratio=0.5,
            )
        )
        input = SimpleNamespace(
            token_ids=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            frontend_metric_tags={
                "rank_id": "0",
                "server_id": "1",
                "source": "test",
            },
        )

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.get_block_cache_keys",
                side_effect=[[11, 12], [21, 22]],
            ) as cache_keys,
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor") as metric_sink,
        ):
            prompt_cache_keys = visitor._frontend_route_cache_keys(input)
            visitor._report_frontend_cache_key_metrics(input, prompt_cache_keys)

        self.assertEqual(cache_keys.call_count, 2)
        ratio_calls = [
            call
            for call in metric_sink.report.call_args_list
            if call.args[0] == GaugeMetrics.FRONTEND_RECENT_CACHE_KEY_HIT_RATIO_METRIC
        ]
        self.assertEqual(len(ratio_calls), 2)
        self.assertEqual(ratio_calls[0].args[2], input.frontend_metric_tags)
        self.assertFalse(
            any(
                call.args[0] == GaugeMetrics.RECENT_CACHE_KEY_HIT_RATIO_METRIC
                for call in metric_sink.report.call_args_list
            )
        )


class BackendRPCServerVisitorRouteIpsTest(unittest.IsolatedAsyncioTestCase):

    async def test_early_vit_failure_and_exception_are_reported_once(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        request = _FakeRouteInput()
        request.frontend_metric_tags = {"priority": "7"}
        failure = FlexlbResponse.error_response(987654, "ViT route failed")
        visitor._get_master_route_addrs = AsyncMock(return_value=failure)
        with patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor") as sink:
            self.assertIs(await visitor.get_master_route_addrs(request), failure)
            sink.report.assert_called_once_with(
                AccMetrics.MASTER_ROUTE_ERROR_QPS_METRIC,
                1,
                {"priority": "7", "error_code": "987654"},
            )
        visitor._get_master_route_addrs = AsyncMock(
            side_effect=RuntimeError("ViT metadata failed")
        )
        with patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor") as sink:
            with self.assertRaisesRegex(RuntimeError, "ViT metadata failed"):
                await visitor.get_master_route_addrs(request)
            self.assertEqual(sink.report.call_count, 1)
            self.assertEqual(sink.report.call_args.args[2]["priority"], "7")

    async def test_returned_master_route_failure_reports_priority_once(self):
        for response, expected_code in (
            (FlexlbResponse.error_response(987654, "unknown code"), "987654"),
            (FlexlbResponse.connection_failed_response(), None),
        ):
            with self.subTest(error_code=response.error_code):
                visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
                visitor.seq_size_per_block = 16
                visitor.cache_key_seed = 0
                visitor.remote_vit = False
                visitor.master_client = _FakeMasterClient()

                async def route(**kwargs):
                    return response

                visitor.master_client.get_backend_role_addrs = route
                visitor._route_cache_keys = lambda keys: keys
                visitor._report_recent_cache_key_metrics = lambda keys: None
                visitor._page_rr_route_cache_keys = False
                visitor._page_rr_cp_size = 1
                request = _FakeRouteInput()
                request.frontend_metric_tags = {"priority": "80", "source": "dash_sc"}
                with (
                    patch(
                        "rtp_llm.server.backend_rpc_server_visitor.get_block_cache_keys",
                        return_value=[],
                    ),
                    patch(
                        "rtp_llm.server.backend_rpc_server_visitor.trans_input",
                        return_value=_FakeInputPB(),
                    ),
                    patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor") as sink,
                ):
                    self.assertIs(
                        await visitor.get_master_route_addrs(request), response
                    )
                reports = [
                    call
                    for call in sink.report.call_args_list
                    if call.args[0] == AccMetrics.MASTER_ROUTE_ERROR_QPS_METRIC
                ]
                self.assertEqual(len(reports), 1)
                self.assertEqual(reports[0].args[2]["priority"], "80")
                if expected_code is not None:
                    self.assertEqual(reports[0].args[2]["error_code"], expected_code)

    async def test_get_master_route_addrs_passes_pb_and_marks_master_enqueue(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.seq_size_per_block = 16
        visitor.cache_key_seed = 0
        visitor.remote_vit = False
        visitor.master_client = _FakeMasterClient()
        visitor._route_cache_keys = lambda keys: keys
        visitor._report_recent_cache_key_metrics = lambda keys: None
        visitor._page_rr_route_cache_keys = False
        visitor._page_rr_cp_size = 1

        input = _FakeRouteInput()

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.get_block_cache_keys",
                return_value=[11, 22],
            ),
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.trans_input",
                return_value=_FakeInputPB(),
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"),
        ):
            result = await visitor.get_master_route_addrs(input)

        self.assertIsNone(result)
        self.assertEqual(
            input.generate_config.role_addrs, visitor.master_client.role_addrs
        )
        self.assertTrue(input.enqueued_by_master)
        self.assertEqual(visitor.master_client.calls[0]["block_cache_keys"], [11, 22])
        self.assertEqual(visitor.master_client.calls[0]["request_id"], 456)
        self.assertEqual(
            visitor.master_client.calls[0]["input_pb"].SerializeToString(),
            b"serialized-input",
        )

    async def test_replacement_vit_routes_with_effective_canonical_cache_keys(self):
        from rtp_llm.ops import VitSeparation
        from rtp_llm.server.cache_key_routing import get_block_cache_keys
        from rtp_llm.server.master_client import VIT_ROUTE_STALE_CODE

        page_size, cp_size = 64, 4
        model_config = SimpleNamespace(
            cache_key_hash_seed=13, effective_cache_key_hash_seed=171717
        )
        cp_config = SimpleNamespace(
            prefill_cp_size=cp_size,
            kv_cache_sharded=True,
            is_enabled=lambda: True,
        )
        old_vit = RoleAddr(role=RoleType.VIT, ip="old", http_port=3, grpc_port=4)
        new_vit = RoleAddr(role=RoleType.VIT, ip="new", http_port=5, grpc_port=6)

        def vit_response(vit):
            return FlexlbResponse(
                role_addrs=[vit], result={"server_status": [{"role": "VIT"}]}
            )

        route = AsyncMock(
            side_effect=[
                vit_response(old_vit),
                FlexlbResponse.error_response(VIT_ROUTE_STALE_CODE, "stale ViT route"),
                vit_response(new_vit),
                FlexlbResponse.ok([new_vit]),
            ]
        )
        client = SimpleNamespace(
            get_backend_role_addrs=route,
            get_vit_cache_metadata=AsyncMock(return_value={}),
        )
        base = "rtp_llm.server.backend_rpc_server_visitor"
        with (
            patch(f"{base}.ModelRpcClient"),
            patch(f"{base}.HostService"),
            patch(f"{base}.MasterClient", return_value=client),
            patch.object(
                BackendRPCServerVisitor, "get_backend_role_list", return_value=[]
            ),
        ):
            visitor = BackendRPCServerVisitor(
                max_seq_len=1024,
                seq_size_per_block=page_size,
                pd_sep_config=SimpleNamespace(
                    role_type=RoleType.FRONTEND, max_rpc_timeout_ms=500
                ),
                addresses=[],
                parallelism_config=SimpleNamespace(tp_size=1),
                prefill_cp_config=cp_config,
                vit_separation=VitSeparation.VIT_SEPARATION_REMOTE,
                mm_model_config=SimpleNamespace(
                    mm_sep_tokens=[], include_sep_tokens=False
                ),
                model_config=model_config,
            )

        input = _FakeRouteInput()
        input.token_ids = torch.tensor([1, 2, 3], dtype=torch.int32)
        input.mm_inputs = [object()]
        input.prefix_length = 0
        initial_tokens = list(range(512))
        replacement_tokens = [999, *initial_tokens[1:]]
        with (
            patch(f"{base}.multimodal_cache_keys", return_value=["image"]),
            patch(
                f"{base}.multimodal_routing_tokens",
                side_effect=[
                    (initial_tokens, len(initial_tokens)),
                    (replacement_tokens, len(replacement_tokens)),
                ],
            ),
            patch(f"{base}.trans_input", return_value=_FakeInputPB()),
            patch(f"{base}.kmonitor"),
        ):
            self.assertIsNone(await visitor.get_master_route_addrs(input))

        self.assertEqual(route.await_count, 4)
        self.assertEqual(
            visitor.cache_key_seed, model_config.effective_cache_key_hash_seed
        )
        for call_index, tokens in ((1, initial_tokens), (3, replacement_tokens)):
            keys = get_block_cache_keys(
                tokens,
                page_size,
                cache_key_seed=model_config.effective_cache_key_hash_seed,
            )
            call = route.await_args_list[call_index].kwargs
            self.assertEqual(call["block_cache_keys"], keys[cp_size - 1 :: cp_size])
            self.assertEqual(call["cache_key_block_size"], page_size * cp_size)
        self.assertEqual(input.generate_config.role_addrs, [new_vit])

    async def test_empty_route_is_retryable_if_a_configured_master_is_unavailable(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.master_config = None
        visitor.backend_role_list = []
        visitor.host_service = MagicMock()
        visitor.host_service.get_master_addr.return_value = None

        for domain, error in (
            ("master.vip", ExceptionType.MASTER_NO_AVAILABLE_WORKER),
            ("", ExceptionType.ROUTE_ERROR),
        ):
            with self.subTest(domain=domain):
                visitor.host_service.master_vip.domain = domain
                with self.assertRaises(FtRuntimeException) as raised:
                    await visitor.route_ips(_FakeInput())
                self.assertEqual(raised.exception.exception_type, error)
                self.assertEqual(
                    visitor._is_retryable_route_rpc_error(raised.exception),
                    bool(domain),
                )

    async def test_route_ips_preserves_master_route_error_code_on_route_error(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.master_config = None
        visitor.host_service = _FakeHostService()
        visitor.backend_role_list = [RoleType.PREFILL]

        received_cache_keys = []

        async def get_master_route_addrs(_input):
            received_cache_keys.append(_input)
            return FlexlbResponse.error_response(
                int(ExceptionType.MASTER_NO_AVAILABLE_WORKER), "no worker"
            )

        visitor.get_master_route_addrs = get_master_route_addrs

        with patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"):
            with self.assertRaises(FtRuntimeException) as ctx:
                await visitor.route_ips(_FakeInput())

        self.assertEqual(len(received_cache_keys), 1)
        self.assertEqual(ctx.exception.exception_type, ExceptionType.ROUTE_ERROR)
        self.assertEqual(
            ctx.exception.rtp_error_code,
            int(ExceptionType.MASTER_NO_AVAILABLE_WORKER),
        )

    async def test_route_ips_falls_back_on_master_connection_failure(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor._mm_cache_routing = False
        visitor.master_config = None
        visitor.host_service = _FakeHostService()
        visitor.backend_role_list = [RoleType.PREFILL]
        domain_route_called = False
        domain_role = RoleAddr(
            role=RoleType.PREFILL, ip="domain", http_port=1, grpc_port=2
        )

        async def get_master_route_addrs(_input):
            return FlexlbResponse.connection_failed_response()

        async def get_domain_route_addrs(input):
            nonlocal domain_route_called
            domain_route_called = True
            input.generate_config.role_addrs.append(domain_role)

        visitor.get_master_route_addrs = get_master_route_addrs
        visitor.get_domain_route_addrs = get_domain_route_addrs
        input = _FakeInput()

        with patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"):
            await visitor.route_ips(input)

        self.assertTrue(domain_route_called)
        self.assertEqual(input.generate_config.role_addrs, [domain_role])

    async def test_route_ips_records_master_success_when_domain_completes_roles(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor._mm_cache_routing = False
        visitor.master_config = None
        visitor.host_service = _FakeHostService()
        visitor.backend_role_list = [RoleType.PREFILL, RoleType.DECODE]
        route_span = _FakeRouteSpan()

        async def get_master_route_addrs(route_input):
            route_input.generate_config.role_addrs.append(
                RoleAddr(role=RoleType.PREFILL, ip="master", http_port=1, grpc_port=2)
            )
            return None

        async def get_domain_route_addrs(route_input):
            route_input.generate_config.role_addrs.append(
                RoleAddr(role=RoleType.DECODE, ip="domain", http_port=3, grpc_port=4)
            )

        visitor.get_master_route_addrs = get_master_route_addrs
        visitor.get_domain_route_addrs = get_domain_route_addrs

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.start_internal_span",
                return_value=route_span,
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"),
        ):
            await visitor.route_ips(_FakeInput())

        self.assertEqual(
            route_span.attributes["rtp_llm.route.source"],
            "master+domain_fallback",
        )

    async def test_route_ips_text_only_does_not_require_configured_vit(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor._mm_cache_routing = False
        visitor.master_config = None
        visitor.host_service = _FakeHostService()
        visitor.backend_role_list = [RoleType.PREFILL, RoleType.DECODE, RoleType.VIT]
        route_span = _FakeRouteSpan()

        async def get_master_route_addrs(route_input):
            route_input.generate_config.role_addrs.append(
                RoleAddr(role=RoleType.PREFILL, ip="master", http_port=1, grpc_port=2)
            )
            return None

        async def get_domain_route_addrs(route_input):
            route_input.generate_config.role_addrs.append(
                RoleAddr(role=RoleType.DECODE, ip="domain", http_port=3, grpc_port=4)
            )

        visitor.get_master_route_addrs = get_master_route_addrs
        visitor.get_domain_route_addrs = get_domain_route_addrs

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.start_internal_span",
                return_value=route_span,
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"),
        ):
            await visitor.route_ips(_FakeInput())

        self.assertEqual(
            route_span.attributes["rtp_llm.route.source"],
            "master+domain_fallback",
        )

    async def test_pd_expansion_skips_out_of_contract_vit_hash_requests(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._mm_cache_routing = True
        visitor.master_client = SimpleNamespace(get_vit_cache_metadata=AsyncMock())
        for keys in ([], [str(i) for i in range(257)], ["x" * 4097]):
            with self.subTest(count=len(keys)):
                request = _FakeInput()
                request.mm_inputs = [object()]
                request.mm_token_expansion = None
                request.generate_config.can_use_pd_separation = True
                request.generate_config.role_addrs = [
                    RoleAddr(
                        role=RoleType.DECODE, ip="decode", http_port=1, grpc_port=2
                    ),
                    RoleAddr(role=RoleType.VIT, ip="vit", http_port=3, grpc_port=4),
                ]
                with patch(
                    "rtp_llm.server.backend_rpc_server_visitor.multimodal_cache_keys",
                    return_value=keys,
                ):
                    await visitor._expand_pd_multimodal_tokens(request)

                self.assertFalse(request.generate_config.can_use_pd_separation)
                self.assertIsNone(request.mm_token_expansion)
        visitor.master_client.get_vit_cache_metadata.assert_not_awaited()

    async def test_mixed_frontend_requests_all_missing_configured_roles(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor._mm_cache_routing = False
        visitor.master_config = None
        visitor.host_service = MagicMock()
        visitor.backend_role_list = [
            RoleType.PREFILL,
            RoleType.DECODE,
            RoleType.PDFUSION,
        ]
        prefill = RoleAddr(
            role=RoleType.PREFILL, ip="prefill", http_port=1, grpc_port=2
        )
        decode = RoleAddr(role=RoleType.DECODE, ip="decode", http_port=3, grpc_port=4)
        visitor.host_service.get_backend_role_addrs.return_value = [prefill]
        request = _FakeInput()
        request.generate_config.role_addrs = [decode]

        with patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"):
            await visitor.route_ips(request)

        visitor.host_service.get_backend_role_addrs.assert_called_once_with(
            [RoleType.PREFILL, RoleType.PDFUSION]
        )
        self.assertEqual(request.generate_config.role_addrs, [decode, prefill])

    async def test_mixed_frontend_keeps_discovered_role_order(
        self,
    ):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor._mm_cache_routing = False
        visitor.master_config = None
        visitor.host_service = MagicMock()
        visitor.host_service.get_master_addr.return_value = None
        visitor.backend_role_list = [
            RoleType.DECODE,
            RoleType.PREFILL,
            RoleType.PDFUSION,
        ]
        decode = RoleAddr(role=RoleType.DECODE, ip="decode", http_port=1, grpc_port=2)
        fusion = RoleAddr(role=RoleType.PDFUSION, ip="fusion", http_port=3, grpc_port=4)
        visitor.host_service.get_backend_role_addrs.return_value = [decode, fusion]
        request = _FakeInput()

        with patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"):
            await visitor.route_ips(request)

        self.assertEqual(request.generate_config.role_addrs, [decode, fusion])

    async def test_route_ips_preserves_request_source_when_domain_completes_roles(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor._mm_cache_routing = False
        visitor.master_config = None
        visitor.host_service = _FakeHostService()
        visitor.backend_role_list = [RoleType.PREFILL, RoleType.DECODE]
        route_span = _FakeRouteSpan()
        input = _FakeInput()
        input.generate_config.role_addrs.append(
            RoleAddr(role=RoleType.PREFILL, ip="requested", http_port=1, grpc_port=2)
        )

        async def get_domain_route_addrs(route_input):
            route_input.generate_config.role_addrs.append(
                RoleAddr(role=RoleType.DECODE, ip="domain", http_port=3, grpc_port=4)
            )

        visitor.get_domain_route_addrs = get_domain_route_addrs

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.start_internal_span",
                return_value=route_span,
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"),
        ):
            await visitor.route_ips(input)

        self.assertEqual(
            route_span.attributes["rtp_llm.route.source"],
            "request+domain_fallback",
        )

    async def test_route_failure_uses_stable_error_type_and_code(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.master_config = None
        visitor.host_service = _FakeHostService()
        visitor.backend_role_list = [RoleType.PREFILL]
        route_span = _FakeRouteSpan()

        async def get_master_route_addrs(_input):
            return FlexlbResponse.error_response(
                int(ExceptionType.MASTER_NO_AVAILABLE_WORKER), "scheduler details"
            )

        visitor.get_master_route_addrs = get_master_route_addrs

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.start_internal_span",
                return_value=route_span,
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"),
        ):
            with self.assertRaises(FtRuntimeException):
                await visitor.route_ips(_FakeInput())

        self.assertEqual(
            route_span.attributes["rtp_llm.error.code"],
            int(ExceptionType.MASTER_NO_AVAILABLE_WORKER),
        )


class TestBackendRouteTrace(unittest.TestCase):
    def test_proactive_rejection_finishes_after_all_attributes(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.master_config = SimpleNamespace(master_queue_reject_threshold=-1)
        visitor.host_service = MagicMock()
        visitor.host_service.get_queue_length.return_value = 0
        route_span = MagicMock()
        request = SimpleNamespace(request_id=123)

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.start_internal_span",
                return_value=route_span,
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor.report"),
        ):
            with self.assertRaisesRegex(
                Exception, "queue length 0 exceeds threshold -1"
            ):
                asyncio.run(visitor.route_ips(request))

        route_span.set_attribute.assert_any_call(trace_attrs.REQUEST_ID, "123")
        self.assertNotIn(
            "rtp_llm.request_id",
            [call.args[0] for call in route_span.set_attribute.call_args_list],
        )
        route_span.set_attribute.assert_any_call(
            trace_attrs.RTP_LLM_ROUTE_QUEUE_LENGTH, 0
        )
        route_span.set_attribute.assert_any_call(
            trace_attrs.RTP_LLM_ROUTE_QUEUE_REJECT_THRESHOLD, -1
        )
        route_span.set_attribute.assert_any_call(
            trace_attrs.RTP_LLM_ROUTE_SOURCE, "none"
        )
        route_span.set_attribute.assert_any_call(
            trace_attrs.RTP_LLM_ERROR_CODE, int(ExceptionType.TRAFFIC_LIMIT_ERROR)
        )
        route_span.finish.assert_called_once()
        self.assertEqual(
            route_span.finish.call_args.kwargs["error_type"], "TrafficLimit"
        )
        self.assertEqual(route_span.method_calls[-1][0], "finish")
        self.assertIn("none", trace_attrs.RTP_LLM_ROUTE_SOURCE_VALUES)

    def test_route_cancellation_uses_stable_span_error_type(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.master_config = None
        visitor.host_service = MagicMock()
        visitor.host_service.get_master_addr.return_value = "master:9000"
        visitor.backend_role_list = [RoleType.PREFILL]
        route_span = MagicMock()

        async def cancel_master_route(_input):
            raise asyncio.CancelledError("request cancelled")

        visitor.get_master_route_addrs = cancel_master_route

        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.start_internal_span",
                return_value=route_span,
            ),
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor.report"),
        ):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(visitor.route_ips(_FakeInput()))

        route_span.set_attribute.assert_any_call(
            trace_attrs.RTP_LLM_ROUTE_SOURCE, "none"
        )
        route_span.finish.assert_called_once()
        self.assertEqual(route_span.finish.call_args.kwargs["error_type"], "Cancelled")


class _RetryingModelRpcClient:
    def __init__(self):
        self.attempts = 0
        self.inputs = []

    async def enqueue(self, input):
        self.attempts += 1
        self.inputs.append(input)
        attempt = self.attempts
        if attempt == 1:
            yield "partial-output-from-failed-attempt"
            raise RuntimeError("StatusCode.UNAVAILABLE recvmsg:Connection timed out")
        yield "successful-output"


class _SuccessfulModelRpcClient:
    def __init__(self, outputs):
        self.outputs = outputs
        self.attempts = 0

    async def enqueue(self, _input):
        self.attempts += 1
        for output in self.outputs:
            yield output


class _AlwaysFailingModelRpcClient:
    def __init__(self, error):
        self.error = error
        self.attempts = 0

    async def enqueue(self, _input):
        self.attempts += 1
        yield "partial-output-from-failed-attempt"
        raise self.error


class _EscalatingErrorModelRpcClient:
    """Raises a CAPACITY FtRuntimeException on the first attempt, then a
    non-retryable RuntimeError on the second attempt.

    Verifies that stream_with_aux_info re-raises the ORIGINAL exception
    (CAPACITY) after a retry encounters a different, non-retryable error,
    so the caller sees the correct error category (429, not 500)."""

    def __init__(self):
        self.attempts = 0

    async def enqueue(self, _input):
        self.attempts += 1
        # Production ModelRpcClient.enqueue() is an async generator. Keep this
        # fake's call shape identical so failures are raised while iterating.
        if False:
            yield None
        if self.attempts == 1:
            raise FtRuntimeException(
                ExceptionType.MASTER_NO_AVAILABLE_WORKER,
                "no available worker",
            )
        raise RuntimeError("unexpected downstream error")


class _CapacityThenPreemptedModelRpcClient:
    def __init__(self):
        self.attempts = 0

    async def enqueue(self, _input):
        self.attempts += 1
        # Keep the fake aligned with ModelRpcClient.enqueue(), which returns an
        # async iterator rather than an awaitable coroutine.
        if False:
            yield None
        if self.attempts == 1:
            raise FtRuntimeException(
                ExceptionType.MASTER_NO_AVAILABLE_WORKER,
                "no available worker",
            )
        raise FtRuntimeException(
            ExceptionType.PRIORITY_PREEMPTED,
            "preempted by higher-priority request",
        )


class _CapacityThenBatchSloExpiredModelRpcClient:
    def __init__(self):
        self.attempts = 0

    async def enqueue(self, _input):
        self.attempts += 1
        if False:
            yield None
        if self.attempts == 1:
            raise FtRuntimeException(
                ExceptionType.MASTER_NO_AVAILABLE_WORKER,
                "no available worker",
            )
        raise FtRuntimeException(
            ExceptionType.BATCH_SLO_EXPIRED,
            "admission deadline exceeded",
        )


class _MetricRetryingModelRpcClient:
    def __init__(self, first_metric_observed):
        self.first_metric_observed = first_metric_observed
        self.attempts = 0

    @staticmethod
    def metric_output(output_len):
        return GenerateOutputs(
            generate_outputs=[
                GenerateOutput(
                    aux_info=AuxInfo(
                        output_len=output_len,
                    )
                )
            ],
            frontend_metric_only=True,
            frontend_generate_token_num=output_len,
            frontend_generate_execute_time_us=output_len * 10_000,
        )

    async def enqueue(self, _input):
        self.attempts += 1
        attempt = self.attempts
        yield self.metric_output(attempt)
        if attempt == 1:
            # The visitor must run the observer as soon as it receives the
            # side-channel frame, not after the non-streaming RPC completes.
            if not self.first_metric_observed.is_set():
                raise AssertionError("metric side-channel was buffered")
            raise RuntimeError("StatusCode.UNAVAILABLE recvmsg:Connection timed out")
        yield "successful-output"


class BackendRPCServerVisitorRetryTest(unittest.IsolatedAsyncioTestCase):
    def _visitor(self, model_rpc_client) -> BackendRPCServerVisitor:
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.max_seq_len = 1024
        visitor.model_rpc_client = model_rpc_client
        visitor.host_service = _FakeHostService()
        visitor.pd_route_retry_on_unavailable = 3
        visitor._prefill_cp_active = False
        visitor.request_id_factory = None
        visitor.fill_request_info = lambda _input: None
        visitor.check_sp_supported = lambda _input: None
        visitor._report_frontend_cache_key_metrics = lambda _input: None
        return visitor

    async def test_deferred_inspection_gates_dashscope_usage_packet(self):
        for passed in (True, False):
            with self.subTest(passed=passed):
                started, release = asyncio.Event(), asyncio.Event()

                class GatedClient:
                    async def enqueue(self, inp):
                        started.set()
                        await release.wait()
                        if not passed:
                            raise FtRuntimeException(
                                ExceptionType.UNSAFE_INPUT_CONTENT, "blocked"
                            )
                        yield "output"

                visitor = self._visitor(GatedClient())
                request = _FakeInput(is_streaming=True)
                request.deferred_inspection = ("vit", 1, "ticket")
                request.on_mm_routed = lambda _: "usage"
                stream = await visitor.enqueue(request)
                first = asyncio.create_task(stream.__anext__())
                await asyncio.wait_for(started.wait(), 2)
                self.assertFalse(first.done())
                release.set()
                if passed:
                    self.assertEqual(await first, "usage")
                    self.assertEqual(await stream.__anext__(), "output")
                else:
                    with self.assertRaises(FtRuntimeException):
                        await first
                await stream.aclose()

    async def test_native_batch_reuses_route_hashes_and_observes_each_item_once(self):
        from rtp_llm.utils.base_model_datatypes import GenerateInput

        outputs = [GenerateOutputs(frontend_input_len=3) for _ in range(2)]
        client = SimpleNamespace(batch_enqueue=AsyncMock(return_value=outputs))
        visitor = self._visitor(client)
        visitor.host_service = SimpleNamespace(service_available=True)
        visitor.remote_vit = False
        visitor.seq_size_per_block = 16
        visitor.cache_key_seed = 0
        visitor._page_rr_route_cache_keys = False
        visitor._page_rr_cp_size = 1
        visitor.master_client = _FakeMasterClient()
        visitor.route_ips = visitor.get_master_route_addrs
        visitor._report_recent_cache_key_metrics = Mock()
        visitor._report_frontend_cache_key_metrics = Mock()
        visitor._frontend_route_cache_keys = Mock(
            side_effect=AssertionError("duplicate hash")
        )
        inputs = [
            GenerateInput(
                request_id=i,
                token_ids=torch.tensor([1, 2, 3]),
                mm_inputs=[],
                generate_config=GenerateConfig(),
                frontend_metric_tags={"priority": "70"},
                frontend_metric_observer=Mock(),
            )
            for i in range(2)
        ]
        # A metrics sink failure must not hide another item's terminal result.
        inputs[0].frontend_metric_observer.side_effect = ValueError("metrics failed")
        with (
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.get_block_cache_keys",
                side_effect=[[11], [22]],
            ) as hash_keys,
            patch("rtp_llm.server.backend_rpc_server_visitor.kmonitor"),
        ):
            self.assertIs(await visitor.batch_enqueue(inputs), outputs)

        self.assertEqual(hash_keys.call_count, 2)
        self.assertEqual(len(visitor.master_client.calls), 2)
        visitor._frontend_route_cache_keys.assert_not_called()
        self.assertEqual(visitor._report_frontend_cache_key_metrics.call_count, 2)
        for i, inp in enumerate(inputs):
            self.assertEqual(
                inp.generate_config.role_addrs, visitor.master_client.role_addrs
            )
            self.assertFalse(hasattr(inp, "_frontend_batch_cache_probe"))
            inp.frontend_metric_observer.assert_called_once_with(outputs[i], 0)
            self.assertEqual(
                visitor._report_frontend_cache_key_metrics.call_args_list[i].args,
                (inp, [[11 if i == 0 else 22]]),
            )
        client.batch_enqueue.assert_awaited_once_with(inputs)

    async def test_native_batch_disabled_does_not_probe_or_change_outputs(self):
        outputs = [GenerateOutputs()]
        client = SimpleNamespace(batch_enqueue=AsyncMock(return_value=outputs))
        visitor = self._visitor(client)
        visitor._frontend_route_cache_keys = Mock()
        self.assertIs(await visitor.batch_enqueue([_FakeInput()]), outputs)
        visitor._frontend_route_cache_keys.assert_not_called()
        client.batch_enqueue.assert_awaited_once()

    async def test_prefill_cp_rejects_full_sequence_outputs_before_rpc(self):
        client = _SuccessfulModelRpcClient(["unexpected-output"])
        visitor = self._visitor(client)
        visitor._prefill_cp_active = True

        for option in ("calculate_loss", "return_all_hidden_states"):
            request = _FakeInput(**{option: True})
            with self.assertRaisesRegex(
                FtRuntimeException,
                f"prefill context parallelism does not support request option\\(s\\): {option}",
            ) as ctx:
                await visitor.enqueue(request)
            self.assertEqual(ctx.exception.exception_type, ExceptionType.INVALID_PARAMS)

        self.assertEqual(client.attempts, 0)

    def test_prefill_cp_allows_return_hidden_states(self):
        visitor = self._visitor(_SuccessfulModelRpcClient([]))
        visitor._prefill_cp_active = True

        visitor.check_prefill_cp_supported(_FakeInput(return_hidden_states=True))

    async def test_non_streaming_discards_partial_attempt_before_retry(self):
        client = _RetryingModelRpcClient()
        visitor = self._visitor(client)
        generate_config = _FakeGenerateConfig(
            is_streaming=False,
            calculate_loss=1,
            return_hidden_states=True,
            return_all_hidden_states=True,
        )
        input = _FakeInput(generate_config)
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(input)
        outputs = [output async for output in stream]

        self.assertEqual(outputs, ["successful-output"])
        self.assertEqual(client.attempts, 2)
        self.assertEqual([item.request_id for item in client.inputs], [123, 456])
        self.assertIs(client.inputs[0], input)
        self.assertIsNot(client.inputs[1], input)
        self.assertIsNot(client.inputs[1].generate_config, input.generate_config)
        self.assertIs(client.inputs[1].token_ids, input.token_ids)
        self.assertEqual(input.request_id, 123)
        self.assertFalse(client.inputs[1].generate_config.is_prefill_only())
        self.assertEqual(client.inputs[1].generate_config.calculate_loss, 1)
        self.assertTrue(client.inputs[1].generate_config.return_hidden_states)
        self.assertTrue(client.inputs[1].generate_config.return_all_hidden_states)
        self.assertEqual(client.inputs[1].generate_config.role_addrs, [])

    async def test_prefill_only_retry_preserves_legal_config(self):
        client = _RetryingModelRpcClient()
        visitor = self._visitor(client)
        generate_config = _FakeGenerateConfig(is_streaming=False)
        generate_config.max_new_tokens = 0
        input = _FakeInput(generate_config)
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(input)
        outputs = [output async for output in stream]

        self.assertEqual(outputs, ["successful-output"])
        self.assertEqual(client.attempts, 2)
        retried_config = client.inputs[1].generate_config
        self.assertTrue(retried_config.is_prefill_only())
        self.assertEqual(retried_config.calculate_loss, 0)
        self.assertFalse(retried_config.return_hidden_states)
        self.assertFalse(retried_config.return_all_hidden_states)
        self.assertEqual(retried_config.role_addrs, [])

    async def test_metric_side_channel_is_observed_live_and_retry_is_segmented(self):
        first_metric_observed = asyncio.Event()
        client = _MetricRetryingModelRpcClient(first_metric_observed)
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)
        input = _FakeInput(is_streaming=False)
        observed_attempts = []

        def observe(_output, attempt):
            observed_attempts.append(attempt)
            if attempt == 0:
                first_metric_observed.set()

        input.frontend_metric_observer = observe
        stream = await visitor.enqueue(input)
        outputs = [output async for output in stream]

        self.assertEqual(outputs, ["successful-output"])
        self.assertEqual(observed_attempts, [0, 1, 1])
        self.assertEqual(client.attempts, 2)

    async def test_metric_observer_failure_does_not_change_response(self):
        client = _SuccessfulModelRpcClient(["successful-output"])
        visitor = self._visitor(client)
        input = _FakeInput(is_streaming=False)

        def fail_observer(_output, _attempt):
            raise RuntimeError("metric observer failure")

        input.frontend_metric_observer = fail_observer
        with self.assertLogs(level="ERROR"):
            stream = await visitor.enqueue(input)
            outputs = [output async for output in stream]

        self.assertEqual(outputs, ["successful-output"])

    async def test_closing_public_stream_closes_backend_immediately(self):
        closed = asyncio.Event()

        class Client:
            async def enqueue(self, _input):
                try:
                    yield "first-output"
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        visitor = self._visitor(Client())
        stream = await visitor.enqueue(_FakeInput(is_streaming=True))
        self.assertEqual(await stream.__anext__(), "first-output")
        await stream.aclose()
        self.assertTrue(closed.is_set())

    async def test_cache_metrics_count_prompt_once_across_retry(self):
        first_metric_observed = asyncio.Event()
        client = _MetricRetryingModelRpcClient(first_metric_observed)
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)
        visitor._frontend_route_cache_keys = Mock(return_value=[[11, 12]])
        visitor._report_frontend_cache_key_metrics = Mock()
        request = _FakeInput(is_streaming=False)
        request.frontend_metric_tags = {"source": "test"}
        request.frontend_metric_observer = (
            lambda output, attempt: first_metric_observed.set()
        )
        stream = await visitor.enqueue(request)
        self.assertEqual([output async for output in stream], ["successful-output"])
        visitor._frontend_route_cache_keys.assert_called_once_with(request)
        visitor._report_frontend_cache_key_metrics.assert_called_once_with(
            request, [[11, 12]]
        )

    async def test_non_streaming_replays_successful_outputs_in_order(self):
        client = _SuccessfulModelRpcClient(["first-output", "second-output"])
        visitor = self._visitor(client)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        outputs = [output async for output in stream]

        self.assertEqual(outputs, ["first-output", "second-output"])
        self.assertEqual(client.attempts, 1)

    async def test_non_streaming_raises_after_retry_budget_exhausted(self):
        client = _AlwaysFailingModelRpcClient(
            RuntimeError("StatusCode.UNAVAILABLE recvmsg:Connection timed out")
        )
        visitor = self._visitor(client)
        visitor.pd_route_retry_on_unavailable = 1
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        outputs = []
        with self.assertRaisesRegex(RuntimeError, "StatusCode.UNAVAILABLE"):
            async for output in stream:
                outputs.append(output)

        self.assertEqual(outputs, [])
        self.assertEqual(client.attempts, 2)

    async def test_retry_without_request_id_factory_is_disabled(self):
        client = _RetryingModelRpcClient()
        visitor = self._visitor(client)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        with self.assertRaisesRegex(RuntimeError, "StatusCode.UNAVAILABLE"):
            [output async for output in stream]

        self.assertEqual(client.attempts, 1)

    async def test_non_streaming_non_retryable_error_does_not_retry(self):
        client = _AlwaysFailingModelRpcClient(ValueError("bad output"))
        visitor = self._visitor(client)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        outputs = []
        with self.assertRaisesRegex(ValueError, "bad output"):
            async for output in stream:
                outputs.append(output)

        self.assertEqual(outputs, [])
        self.assertEqual(client.attempts, 1)

    async def test_streaming_does_not_retry_after_partial_output_yielded(self):
        client = _RetryingModelRpcClient()
        visitor = self._visitor(client)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(True)))
        outputs = []
        with self.assertRaisesRegex(RuntimeError, "StatusCode.UNAVAILABLE"):
            async for output in stream:
                outputs.append(output)

        self.assertEqual(outputs, ["partial-output-from-failed-attempt"])
        self.assertEqual(client.attempts, 1)

    async def test_retry_preserves_original_capacity_exception(self):
        """When a retryable CAPACITY error (e.g. MASTER_NO_AVAILABLE_WORKER)
        triggers a retry and the next attempt hits a different, non-retryable
        error, the ORIGINAL exception must be re-raised so the caller maps
        it to 429, not 500."""
        client = _EscalatingErrorModelRpcClient()
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        with self.assertRaises(FtRuntimeException) as ctx:
            [output async for output in stream]

        self.assertEqual(
            ctx.exception.exception_type,
            ExceptionType.MASTER_NO_AVAILABLE_WORKER,
        )
        self.assertEqual(client.attempts, 2)

    async def test_priority_preempted_is_terminal_and_never_retried(self):
        client = _AlwaysFailingModelRpcClient(
            FtRuntimeException(
                ExceptionType.PRIORITY_PREEMPTED,
                "preempted by higher-priority request",
            )
        )
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        with self.assertRaises(FtRuntimeException) as ctx:
            [output async for output in stream]

        self.assertEqual(
            ctx.exception.exception_type,
            ExceptionType.PRIORITY_PREEMPTED,
        )
        self.assertEqual(client.attempts, 1)

    async def test_batch_slo_expired_is_terminal_and_keeps_request_identity(self):
        client = _AlwaysFailingModelRpcClient(
            FtRuntimeException(
                ExceptionType.BATCH_SLO_EXPIRED,
                "admission deadline exceeded",
            )
        )
        visitor = self._visitor(client)
        request_id_factory = Mock(return_value=456)
        visitor.set_request_id_factory(request_id_factory)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        with self.assertRaises(FtRuntimeException) as ctx:
            [output async for output in stream]

        self.assertEqual(
            ctx.exception.exception_type,
            ExceptionType.BATCH_SLO_EXPIRED,
        )
        self.assertEqual(client.attempts, 1)
        request_id_factory.assert_not_called()

    async def test_batch_slo_expired_overrides_earlier_retryable_capacity(self):
        client = _CapacityThenBatchSloExpiredModelRpcClient()
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        with self.assertRaises(FtRuntimeException) as ctx:
            [output async for output in stream]

        self.assertEqual(
            ctx.exception.exception_type,
            ExceptionType.BATCH_SLO_EXPIRED,
        )
        self.assertEqual(client.attempts, 2)

    async def test_admission_rejections_are_terminal_and_keep_typed_reason(self):
        cases = (
            (
                ExceptionType.PRIORITY_ADMISSION_REJECTED,
                AdmissionRejectReason.HIGHER_PRIORITY_AHEAD,
            ),
            (
                ExceptionType.PRIORITY_ADMISSION_REJECTED,
                AdmissionRejectReason.SAME_PRIORITY_AHEAD,
            ),
            (
                ExceptionType.RESOURCE_EXHAUSTED,
                AdmissionRejectReason.RESOURCE_EXHAUSTED,
            ),
            (
                ExceptionType.ADMISSION_UNAVAILABLE,
                AdmissionRejectReason.UNSPECIFIED,
            ),
        )
        for exception_type, reason in cases:
            with self.subTest(exception_type=exception_type, reason=reason):
                client = _AlwaysFailingModelRpcClient(
                    FtRuntimeException(
                        exception_type,
                        "typed admission rejection",
                        admission_reject_reason=reason,
                    )
                )
                visitor = self._visitor(client)
                visitor.set_request_id_factory(lambda: 456)

                stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
                with self.assertRaises(FtRuntimeException) as ctx:
                    [output async for output in stream]

                self.assertEqual(exception_type, ctx.exception.exception_type)
                self.assertEqual(reason, ctx.exception.admission_reject_reason)
                self.assertEqual(1, client.attempts)

    async def test_priority_preempted_overrides_earlier_retryable_capacity(self):
        client = _CapacityThenPreemptedModelRpcClient()
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)

        stream = await visitor.enqueue(_FakeInput(_FakeGenerateConfig(False)))
        with self.assertRaises(FtRuntimeException) as ctx:
            [output async for output in stream]

        self.assertEqual(
            ctx.exception.exception_type,
            ExceptionType.PRIORITY_PREEMPTED,
        )
        self.assertEqual(client.attempts, 2)


class _OwnedAttempt:
    """Retained iterator: cleanup must be explicit, never a GC side effect."""

    def __init__(self, outputs=(), error=None, close_error=None, block=False):
        self.outputs = iter(outputs)
        self.error = error
        self.close_error = close_error
        self.block = block
        self.waiting = asyncio.Event()
        self.closes = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.outputs)
        except StopIteration:
            pass
        if self.error is not None:
            raise self.error
        if self.block:
            self.waiting.set()
            await asyncio.Event().wait()
        raise StopAsyncIteration

    async def aclose(self):
        self.closes += 1
        if self.close_error is not None:
            raise self.close_error


class BackendRPCServerVisitorCloseTest(unittest.IsolatedAsyncioTestCase):
    _visitor = BackendRPCServerVisitorRetryTest._visitor

    async def test_close_propagates_to_retained_inner_and_is_request_local(self):
        closed = [0, 0]

        async def inner(index):
            try:
                yield index
                await asyncio.Event().wait()
            finally:
                closed[index] += 1

        retained = [inner(0), inner(1)]
        client = SimpleNamespace(enqueue=Mock(side_effect=retained))
        visitor = self._visitor(client)
        wrappers = [
            await visitor.enqueue(_FakeInput(is_streaming=True)) for _ in retained
        ]
        try:
            self.assertEqual(await wrappers[0].__anext__(), 0)
            self.assertEqual(await wrappers[1].__anext__(), 1)
            await wrappers[0].aclose()
            self.assertEqual(closed, [1, 0])
            await wrappers[1].aclose()
            self.assertEqual(closed, [1, 1])
            await wrappers[0].aclose()
            self.assertEqual(closed, [1, 1])
        finally:
            for stream in wrappers + retained:
                await stream.aclose()

    async def test_attempt_closes_before_retry_and_preserves_buffered_outputs(self):
        first = _OwnedAttempt(
            ["discard"],
            RuntimeError("StatusCode.UNAVAILABLE"),
            RuntimeError("close failed"),
        )
        second = _OwnedAttempt(["one", "two"])

        def enqueue(_input):
            if first.closes:
                return second
            return first

        client = SimpleNamespace(enqueue=Mock(side_effect=enqueue))
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)
        stream = await visitor.enqueue(_FakeInput())
        self.assertEqual([x async for x in stream], ["one", "two"])
        self.assertEqual(client.enqueue.call_count, 2)
        self.assertEqual((first.closes, second.closes), (1, 1))

    async def test_cleanup_error_preserves_primary_error_and_terminal_priority(self):
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                original = FtRuntimeException(
                    ExceptionType.MASTER_NO_AVAILABLE_WORKER, "capacity"
                )
                later = (
                    FtRuntimeException(ExceptionType.BATCH_SLO_EXPIRED, "expired")
                    if terminal
                    else RuntimeError("downstream failed")
                )
                retained = [
                    _OwnedAttempt(
                        error=e,
                        close_error=RuntimeError("StatusCode.UNAVAILABLE cleanup"),
                    )
                    for e in (original, later)
                ]
                client = SimpleNamespace(enqueue=Mock(side_effect=retained))
                visitor = self._visitor(client)
                visitor.set_request_id_factory(lambda: 456)
                stream = await visitor.enqueue(_FakeInput())
                with self.assertRaises(FtRuntimeException) as caught:
                    [x async for x in stream]
                self.assertIs(caught.exception, later if terminal else original)
                self.assertEqual([x.closes for x in retained], [1, 1])
                self.assertEqual(client.enqueue.call_count, 2)

    async def test_streaming_partial_error_does_not_retry_or_get_masked_by_close(self):
        error = RuntimeError("StatusCode.UNAVAILABLE business")
        retained = _OwnedAttempt(["one"], error, RuntimeError("close failed"))
        client = SimpleNamespace(enqueue=Mock(return_value=retained))
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)
        stream = await visitor.enqueue(_FakeInput(is_streaming=True))
        self.assertEqual(await stream.__anext__(), "one")
        with self.assertRaises(RuntimeError) as caught:
            await stream.__anext__()
        self.assertIs(caught.exception, error)
        self.assertEqual(retained.closes, 1)
        self.assertEqual(client.enqueue.call_count, 1)

    async def test_task_cancel_closes_attempt_and_preserves_cancellation(self):
        retained = _OwnedAttempt(block=True, close_error=RuntimeError("close failed"))
        client = SimpleNamespace(enqueue=Mock(return_value=retained))
        visitor = self._visitor(client)
        visitor.set_request_id_factory(lambda: 456)
        stream = await visitor.enqueue(_FakeInput(is_streaming=True))
        task = asyncio.create_task(stream.__anext__())
        await asyncio.wait_for(retained.waiting.wait(), 5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(retained.closes, 1)
        self.assertEqual(client.enqueue.call_count, 1)

    async def test_cleanup_error_preserves_successful_result(self):
        retained = _OwnedAttempt(
            ["one", "two"], close_error=RuntimeError("close failed")
        )
        client = SimpleNamespace(enqueue=Mock(return_value=retained))
        visitor = self._visitor(client)
        stream = await visitor.enqueue(_FakeInput())
        self.assertEqual([x async for x in stream], ["one", "two"])
        self.assertEqual(client.enqueue.call_count, 1)
        self.assertEqual(retained.closes, 1)


class _CloseTraceHandle:
    """Observe the real client's final status without a global SDK dependency."""

    def __init__(self):
        self.attributes = {}
        self.finished = asyncio.Event()
        self.status = None
        self.end_count = 0

    def set_attribute(self, key, value):
        if not self.finished.is_set():
            self.attributes[key] = value

    def finish(self, error=None, error_type=""):
        if not self.finished.is_set():
            self.end_count += 1
            self.status = "ERROR" if error is not None or error_type else "OK"
            self.finished.set()


class BackendRPCServerVisitorRpcCloseTest(unittest.IsolatedAsyncioTestCase):
    _visitor = BackendRPCServerVisitorRetryTest._visitor

    async def _check_rpc(self, *, fetch, finished, action, terminal, trace_enabled):
        import grpc
        import torch

        from rtp_llm.config.generate_config import GenerateConfig
        from rtp_llm.cpp.model_rpc import model_rpc_client as client_module
        from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2_grpc as rpc
        from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
            GenerateOutputsPB,
            TensorPB,
        )
        from rtp_llm.utils.base_model_datatypes import GenerateInput

        release = asyncio.Event()
        server_waiting = asyncio.Event()
        server_closed = asyncio.Event()

        class Service(rpc.RpcServiceServicer):
            async def responses(self, request, context):
                try:
                    response = GenerateOutputsPB()
                    output = response.flatten_output
                    output.output_ids.data_type = TensorPB.DataType.INT32
                    output.output_ids.shape.extend([1, 1])
                    output.output_ids.int32_data = (7).to_bytes(4, "little")
                    output.finished.append(finished)
                    aux = output.aux_info.add()
                    aux.input_len, aux.output_len = 3, 1
                    yield response
                    server_waiting.set()
                    await release.wait()
                    if terminal != grpc.StatusCode.OK:
                        await context.abort(terminal, "injected terminal error")
                finally:
                    server_closed.set()

            GenerateStreamCall = responses

        server = grpc.aio.server()
        rpc.add_RpcServiceServicer_to_server(Service(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        client = client_module.ModelRpcClient([f"127.0.0.1:{port}"], {}, 0)

        async def get_channel(_address):
            return channel

        client._channel_pool = SimpleNamespace(get=get_channel)
        retained = []

        def enqueue(request):
            inner = client.enqueue(request)
            retained.append(inner)
            return inner

        visitor = self._visitor(SimpleNamespace(enqueue=Mock(side_effect=enqueue)))
        request = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(
                max_new_tokens=16,
                is_streaming=True,
                timeout_ms=0,
                role_addrs=[
                    RoleAddr(
                        role=RoleType.DECODE,
                        ip="127.0.0.1",
                        http_port=8000,
                        grpc_port=port,
                    )
                ],
            ),
            request_id=731,
            mm_inputs=[],
            enqueued_by_master=fetch,
        )
        calls = []
        stub = rpc.RpcServiceStub(channel)
        method = stub.GenerateStreamCall

        def call(*args, **kwargs):
            result = method(*args, **kwargs)
            calls.append(result)
            return result

        wrapped_stub = SimpleNamespace(GenerateStreamCall=call)
        span = _CloseTraceHandle()
        wrapper = None
        task = None
        try:
            with (
                patch.object(
                    client_module, "RpcServiceStub", return_value=wrapped_stub
                ),
                patch.object(
                    client_module,
                    "start_client_span",
                    return_value=(span if trace_enabled else None, []),
                ),
                patch.object(client_module, "RPC_SETTLE_TIMEOUT_SECONDS", 0.05),
            ):
                wrapper = await visitor.enqueue(request)
                output = await wrapper.__anext__()
                self.assertEqual(output.generate_outputs[0].finished, finished)
                await asyncio.wait_for(server_waiting.wait(), 5)
                if action == "cancel":
                    task = asyncio.create_task(wrapper.__anext__())
                    await asyncio.sleep(0)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    await asyncio.wait_for(wrapper.aclose(), 1)
                # Retaining the generator prevents GC from repairing a missing close.
                self.assertIsNone(retained[0].ag_frame)
                if finished:
                    self.assertFalse(calls[0].cancelled())
                if action != "stall":
                    release.set()
                expected = (
                    terminal
                    if finished and action != "stall"
                    else grpc.StatusCode.CANCELLED
                )
                self.assertEqual(await asyncio.wait_for(calls[0].code(), 5), expected)
                await asyncio.wait_for(server_closed.wait(), 5)
                if trace_enabled:
                    await asyncio.wait_for(span.finished.wait(), 5)
                    self.assertEqual(span.attributes["request_id"], "731")
                    self.assertEqual(
                        span.attributes["rpc.response.status_code"], expected.name
                    )
                    self.assertEqual(
                        span.status, "OK" if expected == grpc.StatusCode.OK else "ERROR"
                    )
                    self.assertEqual(span.end_count, 1)
                self.assertEqual(visitor.model_rpc_client.enqueue.call_count, 1)
        finally:
            release.set()
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if wrapper is not None:
                await wrapper.aclose()
            for inner in retained:
                await inner.aclose()
            await channel.close()
            await server.stop(None)

    async def test_real_rpc_wrapper_close_cancel_and_late_status(self):
        import grpc

        cases = [
            (False, False, "close", grpc.StatusCode.OK),
            (True, False, "close", grpc.StatusCode.OK),
            (False, False, "cancel", grpc.StatusCode.OK),
            (True, False, "cancel", grpc.StatusCode.OK),
            (True, True, "close", grpc.StatusCode.OK),
            (True, True, "cancel", grpc.StatusCode.OK),
            # Client tests enumerate late status codes; here verify propagation
            # through the real visitor wrapper with one representative error.
            (True, True, "close", grpc.StatusCode.INTERNAL),
            (True, True, "stall", grpc.StatusCode.OK),
        ]
        for trace_enabled in (False, True):
            for fetch, finished, action, terminal in cases:
                with self.subTest(
                    trace=trace_enabled,
                    fetch=fetch,
                    finished=finished,
                    action=action,
                    terminal=terminal,
                ):
                    await self._check_rpc(
                        fetch=fetch,
                        finished=finished,
                        action=action,
                        terminal=terminal,
                        trace_enabled=trace_enabled,
                    )


class MixedFrontendBatchTest(unittest.IsolatedAsyncioTestCase):
    def make_visitor(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor._local_prefill_addresses = []
        visitor.pd_sep_config = SimpleNamespace(role_type=RoleType.FRONTEND)
        visitor.backend_role_list = [
            RoleType.PREFILL,
            RoleType.DECODE,
            RoleType.PDFUSION,
        ]
        visitor.fill_request_info = Mock()
        visitor._validate_input = Mock()
        visitor.check_sp_supported = Mock()
        visitor.check_prefill_cp_supported = Mock()
        visitor.route_ips = AsyncMock()
        visitor.host_service = Mock()
        visitor.model_rpc_client = SimpleNamespace(
            batch_enqueue=AsyncMock(return_value=["result"])
        )
        return visitor

    async def test_frontend_batch_uses_normal_per_item_routing(self):
        visitor = self.make_visitor()
        visitor.host_service.service_available = True
        inputs = [_FakeRouteInput(), _FakeRouteInput()]

        result = await visitor.batch_enqueue(inputs)

        self.assertEqual(result, ["result"])
        self.assertEqual(visitor.route_ips.await_count, 2)
        visitor.host_service.get_backend_role_addrs.assert_not_called()
        visitor.model_rpc_client.batch_enqueue.assert_awaited_once_with(inputs)

    async def test_master_admitted_batch_keeps_its_existing_pair(self):
        visitor = self.make_visitor()
        pair = [
            RoleAddr(role=RoleType.PREFILL, ip="prefill", http_port=1, grpc_port=2),
            RoleAddr(role=RoleType.DECODE, ip="decode", http_port=3, grpc_port=4),
        ]
        item = _FakeRouteInput()
        item.generate_config.role_addrs = list(pair)
        item.enqueued_by_master = True
        await visitor.batch_enqueue([item])
        self.assertEqual(item.generate_config.role_addrs, pair)
        self.assertTrue(item.enqueued_by_master)
        visitor.host_service.get_backend_role_addrs.assert_not_called()

    async def test_prefill_entry_batches_each_pd_pair_and_preserves_response_order(
        self,
    ):
        visitor = self.make_visitor()
        visitor.pd_sep_config.role_type = RoleType.PREFILL
        visitor.host_service.service_available = True
        decode = RoleAddr(role=RoleType.DECODE, ip="decode", http_port=1, grpc_port=2)
        prefill_a = RoleAddr(role=RoleType.PREFILL, ip="a", http_port=3, grpc_port=4)
        prefill_b = RoleAddr(role=RoleType.PREFILL, ip="b", http_port=3, grpc_port=4)
        inputs = [_FakeRouteInput() for _ in range(3)]
        for index, item in enumerate(inputs):
            item.request_id = index

        async def route(item):
            prefill = prefill_b if item.request_id == 1 else prefill_a
            item.generate_config.role_addrs = [decode, prefill]
            item.enqueued_by_master = True

        visitor.route_ips.side_effect = route
        visitor.model_rpc_client.batch_enqueue.side_effect = lambda batch: [
            item.request_id for item in batch
        ]

        self.assertEqual(await visitor.batch_enqueue(inputs), [0, 1, 2])
        visitor.model_rpc_client.batch_enqueue.assert_any_await([inputs[0], inputs[2]])
        visitor.model_rpc_client.batch_enqueue.assert_any_await([inputs[1]])
        self.assertEqual(visitor.model_rpc_client.batch_enqueue.await_count, 2)


if __name__ == "__main__":
    unittest.main()
