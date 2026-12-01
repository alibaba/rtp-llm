"""Unit tests for ``rtp_llm.dash_sc.proxy.servicer`` (grpc.aio).

Tests verify the async request_iterator is passed correctly to the backend
stub, first-chunk buffering behavior, access-log diagnostic injection, metadata
propagation, and the per-addr channel cache.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import grpc

from rtp_llm.config.py_config_modules import DASH_SC_GRPC_SERVER_PORT_OFFSET
from rtp_llm.dash_sc.access_record import GrpcAccessRecord
from rtp_llm.dash_sc.proto import predict_v2_pb2, predict_v2_pb2_grpc
from rtp_llm.dash_sc.proxy import __main__ as proxy_main
from rtp_llm.dash_sc.proxy.service_route import BackendAddr, VipServerServiceDiscovery
from rtp_llm.dash_sc.proxy.service_route_config import (
    LEGACY_FORWARD_ENV_KEY,
    SERVICE_ROUTE_ENV_KEY,
    load_service_route_config_from_env,
    parse_service_route_config,
)
from rtp_llm.dash_sc.proxy.servicer import DashScProxyServicer, _merge_trace_metadata
from rtp_llm.metrics import AccMetrics, GaugeMetrics
from rtp_llm.metrics.mint_slo_context import MINT_USAGE_METADATA, MINT_USAGE_PARAMETER
from rtp_llm.telemetry import tracing
from rtp_llm.utils.grpc_host_channel_pool import GrpcHostChannelPool


class StandaloneProxyTelemetryLifecycleTest(unittest.TestCase):
    def test_mint_metrics_registered_before_serving_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch.dict(
                os.environ, {"RTP_MINT_SLO_METRICS_ENABLED": str(int(enabled))}
            ), patch.object(sys, "argv", ["dash-sc-proxy"]), patch.object(
                proxy_main.kmonitor, "init"
            ) as init_metrics, patch.object(
                proxy_main, "_init_trace_telemetry"
            ), patch.object(
                proxy_main, "_shutdown_trace_telemetry"
            ):

                def start(coroutine):
                    coroutine.close()
                    self.assertEqual(init_metrics.call_count, int(enabled))

                with patch.object(proxy_main.asyncio, "run", side_effect=start) as run:
                    proxy_main.main()
                    run.assert_called_once()

    def test_main_initializes_and_shutdowns_telemetry(self) -> None:
        def close_coroutine(coroutine):
            coroutine.close()

        with patch.object(sys, "argv", ["dash-sc-proxy"]), patch.object(
            proxy_main, "_init_trace_telemetry"
        ) as init_trace, patch.object(
            proxy_main, "_shutdown_trace_telemetry"
        ) as shutdown_trace, patch.object(
            proxy_main.asyncio, "run", side_effect=close_coroutine
        ):
            proxy_main.main()

        init_trace.assert_called_once_with()
        shutdown_trace.assert_called_once_with()

    def test_init_failure_is_fail_open(self) -> None:
        with patch.object(
            proxy_main,
            "init_telemetry",
            side_effect=RuntimeError("otel init failed"),
        ):
            proxy_main._init_trace_telemetry()


def _make_request(
    model_name: str = "test_model", id: str = "test_id"
) -> predict_v2_pb2.ModelInferRequest:
    """Create a minimal ModelInferRequest for testing."""
    req = predict_v2_pb2.ModelInferRequest()
    req.model_name = model_name
    req.id = id
    inp = req.inputs.add()
    inp.name = "input_ids"
    inp.datatype = "INT32"
    inp.shape.append(2)
    req.raw_input_contents.append(struct.pack("<2i", 1, 2))
    return req


def _make_response() -> predict_v2_pb2.ModelStreamInferResponse:
    """Create a minimal ModelStreamInferResponse for testing."""
    resp = predict_v2_pb2.ModelStreamInferResponse()
    infer = resp.infer_response
    out = infer.outputs.add()
    out.name = "output"
    out.datatype = "INT32"
    out.shape.append(1)
    infer.raw_output_contents.append(struct.pack("<i", 42))
    return resp


def _make_finished_response() -> predict_v2_pb2.ModelStreamInferResponse:
    resp = predict_v2_pb2.ModelStreamInferResponse()
    infer = resp.infer_response
    out = infer.outputs.add()
    out.name = "finished"
    out.datatype = "BOOL"
    out.shape.append(1)
    infer.raw_output_contents.append(b"\x01")
    return resp


def _dash_error_payload(resp) -> tuple[int, dict]:
    infer = resp.infer_response
    return (
        infer.parameters["error_no"].int64_param,
        json.loads(infer.parameters["error_msg"].string_param),
    )


def _make_token_frame(count, *, usage=None, marked=False, finished=False):
    resp = (
        _make_finished_response()
        if finished
        else predict_v2_pb2.ModelStreamInferResponse()
    )
    infer = resp.infer_response
    infer.outputs.add(name="generated_ids", datatype="INT32", shape=[1, count])
    infer.raw_output_contents.append(bytes(4 * max(count, 1)))
    if usage is not None:
        infer.parameters["prompt_token_num"].int64_param = usage[0]
        infer.parameters["prompt_cached_token_num"].int64_param = usage[1]
    if marked:
        infer.parameters[MINT_USAGE_PARAMETER].bool_param = True
    return resp


class _AsyncIter:
    """Minimal async iterator over a prebuilt list."""

    def __init__(self, items):
        self._items = list(items)
        self._i = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._i >= len(self._items):
            raise StopAsyncIteration
        x = self._items[self._i]
        self._i += 1
        return x


class _FakeChannel:
    def __init__(self, addr: str = ""):
        self.addr = addr
        self.closed = False

    def get_state(self, try_to_connect: bool = False):
        return grpc.ChannelConnectivity.READY

    async def close(self):
        self.closed = True


async def _drain(aiter):
    return [x async for x in aiter]


async def _request_gen(*reqs):
    for r in reqs:
        yield r


def _install_mock_stub(servicer, mock_stub) -> None:
    """Make downstream stub construction return ``mock_stub`` in a test."""
    patcher = patch(
        "rtp_llm.dash_sc.proto.predict_v2_pb2_grpc.GRPCInferenceServiceStub",
        return_value=mock_stub,
    )
    patcher.start()
    servicer._test_stub_patcher = patcher


def _stop_mock_stub(servicer) -> None:
    try:
        patcher = servicer._test_stub_patcher
    except AttributeError:
        return
    if patcher is not None:
        patcher.stop()
        servicer._test_stub_patcher = None


def _servicer_pool(servicer):
    return servicer._channel_pool


def _make_servicer(
    forward_addrs: list[str],
) -> DashScProxyServicer:
    address = ";".join(forward_addrs)
    saved_route = os.environ.get(SERVICE_ROUTE_ENV_KEY)
    try:
        os.environ[SERVICE_ROUTE_ENV_KEY] = json.dumps(
            {"type": "ip_port_list", "address": address}
        )
        return DashScProxyServicer()
    finally:
        if saved_route is None:
            os.environ.pop(SERVICE_ROUTE_ENV_KEY, None)
        else:
            os.environ[SERVICE_ROUTE_ENV_KEY] = saved_route


class ServiceRouteConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_route = os.environ.pop(SERVICE_ROUTE_ENV_KEY, None)
        self._saved_legacy = os.environ.pop(LEGACY_FORWARD_ENV_KEY, None)

    def tearDown(self) -> None:
        if self._saved_route is None:
            os.environ.pop(SERVICE_ROUTE_ENV_KEY, None)
        else:
            os.environ[SERVICE_ROUTE_ENV_KEY] = self._saved_route
        if self._saved_legacy is None:
            os.environ.pop(LEGACY_FORWARD_ENV_KEY, None)
        else:
            os.environ[LEGACY_FORWARD_ENV_KEY] = self._saved_legacy

    def test_parse_supported_route_types(self) -> None:
        cfg = parse_service_route_config(
            '{"type": "ip_port_list", "address": ' '"10.0.0.1:8096;10.0.0.2:8096"}'
        )
        self.assertEqual(
            (cfg.type, cfg.address),
            ("ip_port_list", "10.0.0.1:8096;10.0.0.2:8096"),
        )

        cfg = parse_service_route_config(
            '{"type": "vipserver", "address": "com.example.svc"}'
        )
        self.assertEqual((cfg.type, cfg.address), ("vipserver", "com.example.svc"))

        with self.assertRaisesRegex(RuntimeError, "unsupported 'type': 'ip_port'"):
            parse_service_route_config(
                '{"type": "ip_port", "address": "10.0.0.1:8096"}'
            )

        with self.assertRaisesRegex(RuntimeError, "unsupported 'type': 'host_port'"):
            parse_service_route_config(
                '{"type": "host_port", "address": "frontend.example:8096"}'
            )

        with self.assertRaisesRegex(RuntimeError, "'type' and 'address'"):
            parse_service_route_config(
                '{"type": "ip_port_list", "address": '
                '["10.0.0.1:8096", "10.0.0.2:8096"]}'
            )

    def test_legacy_forward_addr_converts_to_ip_port_list(self) -> None:
        os.environ[LEGACY_FORWARD_ENV_KEY] = "10.0.0.1:8096, 10.0.0.2:8096"

        cfg = load_service_route_config_from_env()

        self.assertEqual(cfg.type, "ip_port_list")
        self.assertEqual(cfg.address, "10.0.0.1:8096;10.0.0.2:8096")

    def test_legacy_forward_addr_json_array_converts_to_ip_port_list(self) -> None:
        os.environ[LEGACY_FORWARD_ENV_KEY] = (
            '["10.0.0.1:8096", "10.0.0.2:8096", "10.0.0.1:8096"]'
        )

        cfg = load_service_route_config_from_env()

        self.assertEqual(cfg.type, "ip_port_list")
        self.assertEqual(cfg.address, "10.0.0.1:8096;10.0.0.2:8096")

    def test_service_route_wins_over_legacy_forward_addr(self) -> None:
        os.environ[SERVICE_ROUTE_ENV_KEY] = (
            '{"type": "vipserver", "address": "com.example.svc"}'
        )
        os.environ[LEGACY_FORWARD_ENV_KEY] = "10.0.0.1:8096"

        cfg = load_service_route_config_from_env()

        self.assertEqual(cfg.type, "vipserver")
        self.assertEqual(cfg.address, "com.example.svc")

    def test_vipserver_discovery_resolves_one_host_from_resolver(self) -> None:
        fake_host = MagicMock(ip="10.0.0.1", port=8096)
        discovery = VipServerServiceDiscovery(
            "com.example.svc",
            resolver=lambda _domain: fake_host,
        )

        addr = discovery.resolve()
        self.assertIsNotNone(addr)
        assert addr is not None
        self.assertEqual(addr.ip, "10.0.0.1")
        self.assertEqual(addr.http_port, 8096)
        self.assertEqual(addr.grpc_port, 8104)
        self.assertEqual(addr.grpc_target, "10.0.0.1:8104")

    def test_vipserver_discovery_logs_resolver_error(self) -> None:
        def resolver(_domain: str):
            raise RuntimeError("vipserver failed")

        discovery = VipServerServiceDiscovery("com.example.svc", resolver=resolver)

        with self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(discovery.resolve())

        self.assertTrue(
            any("vipserver resolve failed" in msg for msg in logs.output),
            logs.output,
        )

    def test_servicer_reads_service_route_env(self) -> None:
        os.environ[SERVICE_ROUTE_ENV_KEY] = (
            '{"type": "ip_port_list", "address": ' '"10.0.0.1:8096;10.0.0.2:8096"}'
        )
        servicer = DashScProxyServicer()
        self.assertEqual(
            [addr.http_target for addr in servicer._discovery._addrs],
            ["10.0.0.1:8096", "10.0.0.2:8096"],
        )
        self.assertEqual(
            [addr.grpc_target for addr in servicer._discovery._addrs],
            ["10.0.0.1:8104", "10.0.0.2:8104"],
        )


class IteratorBehaviorTest(unittest.IsolatedAsyncioTestCase):
    """Verify the async request iterator is passed through to the downstream stub."""

    async def asyncSetUp(self) -> None:
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()

        self.servicer = _make_servicer(["127.0.0.1:1"])
        await self.servicer.open()
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()

    async def test_iterator_passed_not_list(self) -> None:
        """The stub receives an async iterator, not a list."""
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [_make_response(), _make_response()]
        )

        responses = await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1"), _make_request("req2")),
                MagicMock(),
            )
        )

        call_arg = self.mock_stub.ModelStreamInfer.call_args[0][0]
        self.assertTrue(
            hasattr(call_arg, "__aiter__"),
            "Must be async iterable",
        )
        self.assertEqual(len(responses), 2)

    async def test_closing_forwarded_iterator_marks_request_done(self) -> None:
        context = MagicMock()
        context.invocation_metadata.return_value = ()
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"

        def downstream(request_iterator, *, metadata):
            async def response_stream():
                await request_iterator.__anext__()
                await request_iterator.aclose()
                record = GrpcAccessRecord.from_context(context)
                self.assertIsNotNone(record)
                self.assertIsNotNone(record.request_end_ts)
                self.assertEqual(record.request_read_status, "error")
                yield _make_finished_response()

            return response_stream()

        self.mock_stub.ModelStreamInfer.side_effect = downstream

        responses = await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1"), _make_request("req2")),
                context,
            )
        )

        self.assertEqual(len(responses), 1)


class ParameterValidationTest(unittest.IsolatedAsyncioTestCase):
    """Proxy rejects bad first-frame sampling params before forwarding."""

    async def asyncSetUp(self) -> None:
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()

        self.servicer = _make_servicer(["127.0.0.1:1"])
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()

    def _assert_parameter_error(self, responses) -> None:
        self.assertEqual(len(responses), 1)
        self.assertFalse(responses[0].error_message)
        infer = responses[0].infer_response
        self.assertEqual(infer.parameters["error_no"].int64_param, 8)
        payload = json.loads(infer.parameters["error_msg"].string_param)
        self.assertEqual(payload["status_code"], 400)
        self.assertEqual(payload["status_name"], "InvalidParameter")

    async def test_max_completion_tokens_non_positive_rejected_without_forward(
        self,
    ) -> None:
        for value in (-1, 0):
            with self.subTest(value=value):
                req = _make_request("req1")
                req.parameters["max_completion_tokens"].int64_param = value

                responses = await _drain(
                    self.servicer.ModelStreamInfer(_request_gen(req), MagicMock())
                )

                self._assert_parameter_error(responses)
                self.mock_stub.ModelStreamInfer.assert_not_called()
                self.mock_stub.reset_mock()

    async def test_max_new_tokens_non_positive_rejected_without_forward(
        self,
    ) -> None:
        for value in (-1, 0):
            with self.subTest(value=value):
                req = _make_request("req1")
                req.parameters["max_new_tokens"].int64_param = value

                responses = await _drain(
                    self.servicer.ModelStreamInfer(_request_gen(req), MagicMock())
                )

                self._assert_parameter_error(responses)
                self.mock_stub.ModelStreamInfer.assert_not_called()
                self.mock_stub.reset_mock()

    async def test_structural_tag_is_not_parsed_by_proxy_validation_hot_path(
        self,
    ) -> None:
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter([_make_response()])
        req = _make_request("req1")
        req.parameters["max_new_tokens"].int64_param = 16
        req.parameters["tool_call_structural_tag"].string_param = "not-json"

        responses = await _drain(
            self.servicer.ModelStreamInfer(_request_gen(req), MagicMock())
        )

        self.assertEqual(len(responses), 1)
        self.mock_stub.ModelStreamInfer.assert_called_once()


class BufferFirstTokenTest(unittest.IsolatedAsyncioTestCase):
    """First-chunk buffering preserves order, flushes on single-chunk end,
    re-raises cleanly on error."""

    async def asyncSetUp(self) -> None:
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()

        self.servicer = _make_servicer(["127.0.0.1:1"])
        await self.servicer.open()
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()

    def _make_resp(self, tag: str) -> predict_v2_pb2.ModelStreamInferResponse:
        resp = _make_response()
        resp.infer_response.id = tag
        return resp

    async def test_buffer_happy_path_holds_first_until_second(self) -> None:
        yielded_marker: list[str] = []

        async def downstream_gen():
            yielded_marker.append("yielded_a")
            yield self._make_resp("a")
            yielded_marker.append("yielded_b")
            yield self._make_resp("b")
            yielded_marker.append("yielded_c")
            yield self._make_resp("c")

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        out = await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1")), MagicMock()
            )
        )

        self.assertEqual([r.infer_response.id for r in out], ["a", "b", "c"])
        self.assertEqual(yielded_marker, ["yielded_a", "yielded_b", "yielded_c"])

    async def test_buffer_single_chunk_flushes_on_stream_end(self) -> None:
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [self._make_resp("only")]
        )

        out = await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1")), MagicMock()
            )
        )
        self.assertEqual([r.infer_response.id for r in out], ["only"])

    async def test_buffer_zero_chunk_returns_cleanly(self) -> None:
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter([])

        out = await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1")), MagicMock()
            )
        )
        self.assertEqual(out, [])

    async def test_buffer_error_after_first_chunk_flushes_then_raises(self) -> None:
        class FakeRpcError(grpc.RpcError):
            pass

        async def downstream_gen():
            yield self._make_resp("a")
            raise FakeRpcError("downstream failed")

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        collected = []
        with self.assertRaises(FakeRpcError):
            async for r in self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1")), MagicMock()
            ):
                collected.append(r)
        self.assertEqual([r.infer_response.id for r in collected], ["a"])

    async def test_buffer_error_before_any_chunk_raises_cleanly(self) -> None:
        class FakeRpcError(grpc.RpcError):
            pass

        async def downstream_gen():
            raise FakeRpcError("downstream failed")
            yield  # pragma: no cover

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        collected = []
        with self.assertRaises(FakeRpcError):
            async for r in self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1")), MagicMock()
            ):
                collected.append(r)
        self.assertEqual(collected, [])


class AccessLogDiagInjectionTest(unittest.IsolatedAsyncioTestCase):
    """Forwarder writes ``backend_addr`` / ``backend_resp_count`` /
    ``buffered_stage`` onto the forward access record attached at the gRPC
    context."""

    async def asyncSetUp(self) -> None:
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()

        self.servicer = _make_servicer(["10.0.0.1:8096", "10.0.0.2:8096"])
        await self.servicer.open()
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()

    def _ctx(self) -> MagicMock:
        # The servicer now owns record creation: ``ModelStreamInfer`` calls
        # ``GrpcAccessRecord.create(context, ...)`` at its top and attaches the
        # record to the context. Tests inspect that servicer-built record via
        # ``_record_of(ctx)`` after the call (no pre-attached record to orphan).
        return MagicMock()

    @staticmethod
    def _record_of(ctx) -> GrpcAccessRecord:
        record = GrpcAccessRecord.from_context(ctx)
        assert record is not None, "servicer did not attach an access record"
        return record

    def _make_resp(self, tag: str) -> predict_v2_pb2.ModelStreamInferResponse:
        resp = _make_response()
        resp.infer_response.id = tag
        return resp

    def _patch_addr(self, idx: int) -> None:
        # Force discovery to resolve the backend address used by this test.
        addrs = (
            BackendAddr.from_http_target("10.0.0.1:8096"),
            BackendAddr.from_http_target("10.0.0.2:8096"),
        )
        self.servicer._discovery._addrs = (addrs[idx],)

    async def test_backend_addr_set_to_chosen_backend(self) -> None:
        self._patch_addr(1)
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [self._make_resp("a")]
        )
        ctx = self._ctx()

        await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        self.assertEqual(self._record_of(ctx).backend_addr, "10.0.0.2:8104")

    async def test_downstream_rpc_abort_detail_includes_frontend_addr(self) -> None:
        self._patch_addr(1)
        rpc_error = grpc.aio.AioRpcError(
            grpc.StatusCode.UNAVAILABLE,
            grpc.aio.Metadata(),
            grpc.aio.Metadata(),
            details="dash_sc is unavailable: reason=signal 10 active_requests=0",
        )

        async def downstream_gen():
            raise rpc_error
            yield  # pragma: no cover

        class AbortRaised(Exception):
            pass

        async def abort(code, details):
            raise AbortRaised((code, details))

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()
        ctx = self._ctx()
        ctx.abort = AsyncMock(side_effect=abort)

        with self.assertRaises(AbortRaised) as cm:
            await _drain(
                self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
            )

        code, details = cm.exception.args[0]
        self.assertEqual(code, grpc.StatusCode.UNAVAILABLE)
        self.assertIn("reason=signal 10", details)
        self.assertIn("downstream_frontend_addr=10.0.0.2:8104", details)
        self.assertEqual(self._record_of(ctx).backend_addr, "10.0.0.2:8104")

    async def test_downstream_non_grpc_error_log_includes_frontend_addr(self) -> None:
        self._patch_addr(1)

        async def downstream_gen():
            raise ValueError("downstream boom")
            yield  # pragma: no cover

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()
        ctx = self._ctx()

        with self.assertLogs(level="ERROR") as logs:
            with self.assertRaises(ValueError):
                await _drain(
                    self.servicer.ModelStreamInfer(
                        _request_gen(_make_request("req1")), ctx
                    )
                )

        self.assertIn("downstream_frontend_addr=10.0.0.2:8104", "\n".join(logs.output))
        self.assertEqual(self._record_of(ctx).backend_addr, "10.0.0.2:8104")

    async def test_backend_resp_count_tracks_upstream_frames(self) -> None:
        self._patch_addr(0)
        chunks = [self._make_resp("a"), self._make_resp("b"), self._make_resp("c")]
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(chunks)
        ctx = self._ctx()

        await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        self.assertEqual(self._record_of(ctx).backend_resp_count, 3)

    async def test_forward_summary_omits_raw_token_payload(self) -> None:
        # no-structured-payload contract: the forwarder logs a forward_summary
        # line and must never carry token ids or frontend-only statistics.
        self._patch_addr(0)
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [self._make_resp("a")]
        )
        ctx = self._ctx()

        await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        payload = self._record_of(ctx).build_record(None, None)
        self.assertEqual(payload["capture_mode"], "forward_summary")
        for field in (
            "latency_ttft_ms",
            "latency_tpot_ms",
            "first_token_ts_epoch_ms",
            "input_token_len",
            "backend_input_token_len",
            "output_token_len",
            "finish_reason",
            "finished",
            "terminal_seen",
            "prompt_cached_token_num",
            "token_frame_count",
            "empty_frame_count",
            "finished_only_frame_count",
            "multi_token_frame_count",
            "max_tokens_per_frame",
            "generate_config",
            "generate_config_role_addrs",
            "input_ids",
            "generated_ids",
            "repetition_monitor_impl",
            "repetition_monitor_available",
            "repetition_monitor_unavailable_reason",
            "tool_call_loop_impl",
            "tool_call_loop_error",
        ):
            self.assertNotIn(field, payload)

    async def test_finished_frame_marks_terminal_without_struct_stats(self) -> None:
        self._patch_addr(0)
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [_make_response(), _make_finished_response()]
        )
        ctx = self._ctx()

        await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        record = self._record_of(ctx)
        payload = record.build_record(None, None)
        self.assertTrue(record.terminal_seen)
        self.assertIsNotNone(payload["finished_ts_epoch_ms"])
        self.assertNotIn("terminal_seen", payload)

    async def test_stage_waiting_first_on_immediate_downstream_error(self) -> None:
        self._patch_addr(0)

        class FakeRpcError(grpc.RpcError):
            pass

        async def downstream_gen():
            raise FakeRpcError("backend silent")
            yield  # pragma: no cover

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()
        ctx = self._ctx()

        with self.assertRaises(FakeRpcError):
            await _drain(
                self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
            )
        record = self._record_of(ctx)
        self.assertEqual(record.buffered_stage, "waiting_first")
        self.assertEqual(record.backend_resp_count, 0)

    async def test_stage_flushed_first_on_single_chunk_clean_end(self) -> None:
        self._patch_addr(0)
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [self._make_resp("only")]
        )
        ctx = self._ctx()

        out = await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        record = self._record_of(ctx)
        self.assertEqual(len(out), 1)
        self.assertEqual(record.buffered_stage, "flushed_first")
        self.assertEqual(record.backend_resp_count, 1)

    async def test_stage_flushed_both_on_happy_path(self) -> None:
        self._patch_addr(0)
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [self._make_resp("a"), self._make_resp("b"), self._make_resp("c")]
        )
        ctx = self._ctx()

        await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        record = self._record_of(ctx)
        self.assertEqual(record.buffered_stage, "flushed_both")
        self.assertEqual(record.backend_resp_count, 3)

    async def test_stage_flushed_first_on_exception_when_client_consumes(
        self,
    ) -> None:
        """Downstream errors after token 1 and the client fully drains -> flushed_first_on_exception."""
        self._patch_addr(0)

        class FakeRpcError(grpc.RpcError):
            pass

        async def downstream_gen():
            yield self._make_resp("a")
            raise FakeRpcError("downstream cut after token 1")

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()
        ctx = self._ctx()

        got: list[str] = []
        with self.assertRaises(FakeRpcError):
            async for r in self.servicer.ModelStreamInfer(
                _request_gen(_make_request("req1")), ctx
            ):
                got.append(r.infer_response.id)
        record = self._record_of(ctx)
        self.assertEqual(got, ["a"])
        self.assertEqual(record.buffered_stage, "flushed_first_on_exception")
        self.assertEqual(record.backend_resp_count, 1)

    async def test_stage_dropped_buffered_when_client_went_away(self) -> None:
        """Downstream errors after token 1, client-side drops mid-yield ->
        dropped_buffered_on_exception."""
        self._patch_addr(0)

        class FakeRpcError(grpc.RpcError):
            pass

        async def downstream_gen():
            yield self._make_resp("a")
            raise FakeRpcError("downstream cut after token 1")

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()
        ctx = self._ctx()

        gen = self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        # Consume first frame.
        first = await gen.__anext__()
        self.assertEqual(first.infer_response.id, "a")
        # Simulate client handler dying — gRPC framework closes the generator,
        # which inside our ``yield buffered`` reads as ``athrow()``.
        with self.assertRaises(BaseException):
            await gen.athrow(RuntimeError("client gone"))
        self.assertEqual(
            self._record_of(ctx).buffered_stage, "dropped_buffered_on_exception"
        )


class MintProxyMetricsTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with patch.dict(os.environ, {"RTP_MINT_SLO_METRICS_ENABLED": "1"}):
            self.servicer = _make_servicer(["127.0.0.1:1"])
        self.addAsyncCleanup(self.servicer.close)
        self.stub = MagicMock()
        _install_mock_stub(self.servicer, self.stub)
        self.addCleanup(_stop_mock_stub, self.servicer)
        self.servicer._channel_pool.get = AsyncMock(return_value=_FakeChannel())
        reporter = patch("rtp_llm.dash_sc.grpc_metrics.kmonitor.report")
        self.report = reporter.start()
        self.addCleanup(reporter.stop)
        self.ctx = MagicMock()
        self.ctx.code.return_value = grpc.StatusCode.OK
        self.ctx.invocation_metadata.return_value = (
            ("x-ds-replicated", "true"),
            ("x-ds-replicated", "false"),
            (MINT_USAGE_METADATA, "client-supplied"),
        )
        self.ctx.abort = AsyncMock()

    def samples(self, metric):
        return [
            call.args[1]
            for call in self.report.call_args_list
            if call.args[0] == metric and call.args[2].get("traffic") == "replica"
        ]

    async def test_old_and_negotiated_usage(self):
        for negotiated in (False, True):
            with self.subTest(negotiated=negotiated):
                self.report.reset_mock()
                self.stub.ModelStreamInfer.return_value = _AsyncIter(
                    [
                        _make_token_frame(0, usage=(100, 0)),
                        _make_token_frame(2, usage=(100, 40), marked=negotiated),
                        _make_token_frame(1, usage=(102, 50), finished=True),
                    ]
                )
                out = await _drain(
                    self.servicer.ModelStreamInfer(
                        _request_gen(_make_request()), self.ctx
                    )
                )
                self.assertTrue(
                    all(
                        MINT_USAGE_PARAMETER not in frame.infer_response.parameters
                        for frame in out
                    )
                )
                md = self.stub.ModelStreamInfer.call_args.kwargs["metadata"]
                self.assertEqual([v for k, v in md if k == MINT_USAGE_METADATA], ["1"])
                self.assertEqual(self.samples(AccMetrics.QPS_METRIC), [1])
                self.assertEqual(self.samples(AccMetrics.SUCCESS_QPS_METRIC), [1])
                self.assertEqual(
                    self.samples(GaugeMetrics.INPUT_TOKEN_SIZE_METRIC), [2]
                )
                self.assertEqual(
                    self.samples(GaugeMetrics.OUTPUT_TOKEN_SIZE_METRIC), [3]
                )
                self.assertEqual(
                    len(self.samples(GaugeMetrics.RESPONSE_FIRST_PACKET_RT_METRIC)), 1
                )
                self.assertEqual(
                    len(self.samples(GaugeMetrics.RESPONSE_FIRST_TOKEN_RT_METRIC)), 1
                )
                self.assertEqual(
                    self.samples(GaugeMetrics.PROMPT_CACHED_TOKEN_LENGTH),
                    [40] if negotiated else [],
                )
                self.assertEqual(
                    self.samples(GaugeMetrics.PROMPT_CACHE_HIT_RATIO),
                    [0.4] if negotiated else [],
                )

    async def test_before_first_frame_and_local_errors(self):
        self.assertEqual(
            await _drain(self.servicer.ModelStreamInfer(_request_gen(), self.ctx)), []
        )
        self.assertFalse(
            any("traffic" in call.args[2] for call in self.report.call_args_list)
        )
        for invalid in (True, False):
            with self.subTest(invalid_parameter=invalid):
                self.report.reset_mock()
                request = _make_request()
                if invalid:
                    request.parameters["max_completion_tokens"].int64_param = -1
                self.servicer._discovery.resolve = MagicMock(return_value=None)
                stream = self.servicer.ModelStreamInfer(_request_gen(request), self.ctx)
                response = await stream.__anext__()
                self.assertEqual(
                    _dash_error_payload(response)[1]["status_code"],
                    400 if invalid else 503,
                )
                self.assertEqual(self.samples(AccMetrics.QPS_METRIC), [1])
                # Closing after a terminal frame preserves its outcome.
                await stream.aclose()
                self.assertEqual(self.samples(AccMetrics.QPS_METRIC), [1])
                self.assertEqual(self.samples(AccMetrics.ERROR_QPS_METRIC), [1])
                self.assertEqual(self.samples(AccMetrics.CANCEL_QPS_METRIC), [])
                self.assertEqual(
                    self.samples(GaugeMetrics.OUTPUT_TOKEN_SIZE_METRIC), [0]
                )
                self.assertEqual(
                    self.samples(GaugeMetrics.RESPONSE_FIRST_TOKEN_RT_METRIC), []
                )

    async def test_peer_closes_after_first_token(self):
        self.stub.ModelStreamInfer.return_value = _AsyncIter(
            [
                _make_token_frame(1, usage=(100, 0), marked=True),
                _make_token_frame(2, finished=True),
            ]
        )
        stream = self.servicer.ModelStreamInfer(_request_gen(_make_request()), self.ctx)
        await stream.__anext__()
        await stream.aclose()
        self.assertEqual(self.samples(AccMetrics.CANCEL_QPS_METRIC), [1])
        self.assertEqual(self.samples(GaugeMetrics.OUTPUT_TOKEN_SIZE_METRIC), [1])
        self.assertEqual(self.samples(GaugeMetrics.PROMPT_CACHED_TOKEN_LENGTH), [0])
        self.assertEqual(self.samples(GaugeMetrics.PROMPT_CACHE_HIT_RATIO), [0.0])


class MetadataPropagationTest(unittest.IsolatedAsyncioTestCase):
    """Client-sent gRPC metadata must reach the downstream stub verbatim."""

    async def asyncSetUp(self) -> None:
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()
        self.servicer = _make_servicer(["127.0.0.1:1"])
        await self.servicer.open()
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()

    async def test_client_metadata_forwarded_to_downstream_stub(self) -> None:
        md = [
            ("x-dashscope-request-id", "corr-abc-42"),
            ("x-request-id", "generic-7"),
        ]
        ctx = MagicMock()
        ctx.invocation_metadata.return_value = md
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter([_make_response()])

        await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        kwargs = self.mock_stub.ModelStreamInfer.call_args.kwargs
        self.assertIn("metadata", kwargs)
        forwarded = list(kwargs["metadata"])
        self.assertEqual(forwarded, md)

    async def test_invocation_metadata_raising_does_not_break_forwarder(
        self,
    ) -> None:
        """Context whose ``invocation_metadata()`` raises falls back to empty metadata."""
        ctx = MagicMock()
        ctx.invocation_metadata.side_effect = RuntimeError("context teardown race")
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter([_make_response()])

        out = await _drain(
            self.servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        self.assertEqual(len(out), 1)
        kwargs = self.mock_stub.ModelStreamInfer.call_args.kwargs
        self.assertEqual(tuple(kwargs["metadata"]), ())


class TraceMetadataMergeTest(unittest.TestCase):
    def test_replaces_only_w3c_headers_and_preserves_duplicates(self) -> None:
        upstream = (
            ("traceparent", "old"),
            ("TraceState", "old-state"),
            ("x-request-id", "one"),
            ("x-request-id", "two"),
            ("payload-bin", b"\x00"),
        )
        injected = (("traceparent", "new"), ("tracestate", "new-state"))

        self.assertEqual(
            _merge_trace_metadata(upstream, injected),
            (
                ("x-request-id", "one"),
                ("x-request-id", "two"),
                ("payload-bin", b"\x00"),
                ("traceparent", "new"),
                ("tracestate", "new-state"),
            ),
        )
        self.assertEqual(_merge_trace_metadata(upstream, ()), upstream)

    def test_without_reinjection_only_baggage_is_filtered(self) -> None:
        upstream = (
            ("traceparent", "old"),
            ("tracestate", "old-state"),
            ("baggage", "secret=one"),
            ("x-request-id", "request"),
        )
        self.assertEqual(
            _merge_trace_metadata(upstream, ()),
            (
                ("traceparent", "old"),
                ("tracestate", "old-state"),
                ("x-request-id", "request"),
            ),
        )


class ProxyTracingTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        tracing.shutdown_telemetry()
        with tracing._state_lock:
            tracing._state = tracing.TelemetryState.UNINITIALIZED
            tracing._provider = None
        tracing.CURRENT_TRACE_STATE.set(None)
        self.exporter = InMemorySpanExporter()
        self.assertTrue(
            tracing.init_telemetry_for_test(self.exporter, role="dash_sc", tp_rank=0)
        )
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()
        self.servicer = _make_servicer(["127.0.0.1:1"])
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()
        tracing.shutdown_telemetry()
        with tracing._state_lock:
            tracing._state = tracing.TelemetryState.UNINITIALIZED
            tracing._provider = None
        tracing.CURRENT_TRACE_STATE.set(None)

    def _finished_spans(self):
        self.assertTrue(tracing._provider.force_flush())
        return self.exporter.get_finished_spans()

    async def test_server_client_boundary_reinjects_client_parent(self) -> None:
        trace_id_hex = "55555555555555555555555555555555"
        parent_span_hex = "6666666666666666"
        context = MagicMock()
        context.invocation_metadata.return_value = (
            (
                "traceparent",
                f"00-{trace_id_hex}-{parent_span_hex}-01",
            ),
            ("tracestate", "upstream=one"),
            ("x-dashscope-request-id", "dashscope-correlation"),
            ("x-request-id", "correlation"),
        )
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [_make_finished_response()]
        )

        responses = await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request(id="proxy-request")), context
            )
        )

        self.assertEqual(len(responses), 1)
        spans = {span.name: span for span in self._finished_spans()}
        server = spans["dash_sc.proxy.ModelStreamInfer"]
        client = spans["dash_sc.proxy.forward"]
        self.assertEqual(server.context.trace_id, int(trace_id_hex, 16))
        self.assertEqual(server.parent.span_id, int(parent_span_hex, 16))
        self.assertEqual(client.parent.span_id, server.context.span_id)
        self.assertEqual(server.status.status_code.name, "OK")
        self.assertEqual(client.status.status_code.name, "OK")
        self.assertEqual(
            server.attributes["rtp_llm.external_request_id"],
            "dashscope-correlation",
        )
        self.assertNotIn("request_id", server.attributes)
        self.assertNotIn("rtp_llm.request_id", server.attributes)
        self.assertNotIn("rtp_llm.request_id", client.attributes)
        # The proxy SERVER span is an RPC boundary, not a model invocation. Keep
        # it out of the platform's model topology while preserving the trace hop.
        self.assertEqual(server.attributes["rpc.system"], "grpc")
        self.assertEqual(
            server.attributes["rpc.method"],
            "GRPCInferenceService/ModelStreamInfer",
        )
        for forbidden in (
            "gen_ai.span.kind",
            "gen_ai.operation.name",
            "gen_ai.system",
        ):
            self.assertNotIn(forbidden, server.attributes)
        # The forward CLIENT span carries neither classification family:
        # rpc.system breaks Total tokens aggregation (measured regression
        # documented in start_client_span), and gen_ai.* would create another
        # model node for a transparent transport hop.
        for forbidden in (
            "rpc.system",
            "rpc.method",
            "gen_ai.span.kind",
            "gen_ai.operation.name",
            "gen_ai.system",
        ):
            self.assertNotIn(forbidden, client.attributes)
        self.assertEqual(
            client.attributes["rtp_llm.external_request_id"],
            "dashscope-correlation",
        )
        self.assertNotIn("request_id", client.attributes)

        forwarded = self.mock_stub.ModelStreamInfer.call_args.kwargs["metadata"]
        forwarded_headers = dict(forwarded)
        self.assertEqual(forwarded_headers["x-request-id"], "correlation")
        self.assertNotEqual(
            forwarded_headers["traceparent"],
            f"00-{trace_id_hex}-{parent_span_hex}-01",
        )
        self.assertIn(
            f"-{client.context.span_id:016x}-", forwarded_headers["traceparent"]
        )

    async def test_body_parent_reinjected_and_carriers_not_forwarded(self) -> None:
        metadata_trace_id = "11111111111111111111111111111111"
        body_trace_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        body_parent_id = "bbbbbbbbbbbbbbbb"
        context = MagicMock()
        context.invocation_metadata.return_value = (
            ("traceparent", f"00-{metadata_trace_id}-2222222222222222-01"),
            ("tracestate", "metadata=old"),
            ("baggage", "traffic.llm_sdk.scene=metadata"),
        )
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"
        request = _make_request(id="proxy-body")
        request.parameters["traceparent"].string_param = (
            f"00-{body_trace_id}-{body_parent_id}-01"
        )
        request.parameters["baggage"].string_param = "traffic.llm_sdk.scene=body"
        captured_requests = []

        def forward(request_iterator, **_kwargs):
            async def responses():
                async for forwarded_request in request_iterator:
                    captured_requests.append(forwarded_request)
                yield _make_finished_response()

            return responses()

        self.mock_stub.ModelStreamInfer.side_effect = forward
        await _drain(self.servicer.ModelStreamInfer(_request_gen(request), context))

        forwarded_metadata = dict(
            self.mock_stub.ModelStreamInfer.call_args.kwargs["metadata"]
        )
        downstream = tracing.start_server_span("downstream", forwarded_metadata)
        self.assertIsNotNone(downstream)
        downstream.finish()
        spans = {span.name: span for span in self._finished_spans()}
        server = spans["dash_sc.proxy.ModelStreamInfer"]
        client = spans["dash_sc.proxy.forward"]
        child = spans["downstream"]
        self.assertEqual(server.context.trace_id, int(body_trace_id, 16))
        self.assertEqual(server.parent.span_id, int(body_parent_id, 16))
        self.assertEqual(client.parent.span_id, server.context.span_id)
        self.assertEqual(child.parent.span_id, client.context.span_id)
        self.assertNotIn("baggage", forwarded_metadata)
        self.assertEqual(len(captured_requests), 1)
        self.assertNotIn("traceparent", captured_requests[0].parameters)
        self.assertNotIn("baggage", captured_requests[0].parameters)

    async def test_no_body_carrier_forwards_original_request_without_copy(self) -> None:
        context = MagicMock()
        context.invocation_metadata.return_value = ()
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"
        request = _make_request(id="no-carrier")
        captured_requests = []

        def forward(request_iterator, **_kwargs):
            async def responses():
                async for forwarded_request in request_iterator:
                    captured_requests.append(forwarded_request)
                yield _make_finished_response()

            return responses()

        self.mock_stub.ModelStreamInfer.side_effect = forward
        await _drain(self.servicer.ModelStreamInfer(_request_gen(request), context))
        self.assertEqual(len(captured_requests), 1)
        self.assertIs(captured_requests[0], request)

    async def test_downstream_abort_preserves_grpc_status_on_proxy_spans(self) -> None:
        context = MagicMock()
        context.invocation_metadata.return_value = ()
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"
        rpc_error = grpc.aio.AioRpcError(
            grpc.StatusCode.UNAVAILABLE,
            grpc.aio.Metadata(),
            grpc.aio.Metadata(),
            details="downstream unavailable",
        )

        async def downstream_gen():
            raise rpc_error
            yield  # pragma: no cover

        async def abort(code, details):
            context.code.return_value = code
            context.details.return_value = details
            raise grpc.aio.AbortError()

        context.abort = AsyncMock(side_effect=abort)
        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        with self.assertRaises(grpc.aio.AbortError):
            await _drain(
                self.servicer.ModelStreamInfer(
                    _request_gen(_make_request(id="proxy-error")), context
                )
            )

        spans = {span.name: span for span in self._finished_spans()}
        for name in ("dash_sc.proxy.ModelStreamInfer", "dash_sc.proxy.forward"):
            span = spans[name]
            self.assertEqual(span.status.status_code.name, "ERROR")
            self.assertEqual(span.attributes["error.type"], "UNAVAILABLE")

    async def test_external_request_id_is_length_capped_on_spans(self) -> None:
        """The relayed id is client input and remains bounded on proxy spans."""
        context = MagicMock()
        context.invocation_metadata.return_value = ()
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [_make_finished_response()]
        )
        oversized = "x" * 4096

        await _drain(
            self.servicer.ModelStreamInfer(
                _request_gen(_make_request(id=oversized)), context
            )
        )

        spans = {span.name: span for span in self._finished_spans()}
        for name in ("dash_sc.proxy.ModelStreamInfer", "dash_sc.proxy.forward"):
            self.assertEqual(
                spans[name].attributes["rtp_llm.external_request_id"], "x" * 128
            )
            self.assertNotIn("request_id", spans[name].attributes)

    async def test_prologue_reporting_failure_still_ends_proxy_span(self) -> None:
        """A throwing prologue reporting call must not leak the proxy SERVER span."""
        context = MagicMock()
        context.invocation_metadata.return_value = ()
        context.code.return_value = None
        context.is_active.return_value = True
        context.details.return_value = ""
        context.peer.return_value = "ipv4:127.0.0.1:9000"
        self.mock_stub.ModelStreamInfer.return_value = _AsyncIter(
            [_make_finished_response()]
        )

        with patch(
            "rtp_llm.dash_sc.proxy.servicer.emit_query_log",
            side_effect=RuntimeError("kmonitor down"),
        ):
            with self.assertRaises(RuntimeError):
                await _drain(
                    self.servicer.ModelStreamInfer(
                        _request_gen(_make_request(id="prologue-boom")), context
                    )
                )

        span = self._finished_spans()[-1]
        self.assertEqual(span.name, "dash_sc.proxy.ModelStreamInfer")
        self.assertTrue(span.end_time)
        self.assertEqual(span.status.status_code.name, "ERROR")
        self.assertIsNone(tracing.CURRENT_TRACE_STATE.get())


class ChannelLoopAffinityTest(unittest.TestCase):
    """Outbound aio channels are opened on the request/server loop, not __init__."""

    def test_channels_open_on_request_loop_after_sync_construction(self) -> None:
        created_loops: list[asyncio.AbstractEventLoop] = []
        mock_stub = MagicMock()

        def make_channel(*_args, **_kwargs):
            created_loops.append(asyncio.get_running_loop())

            class _Channel:
                async def close(self):
                    return None

            return _Channel()

        with patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=make_channel,
        ) as mock_ch:
            with patch(
                "rtp_llm.dash_sc.proto.predict_v2_pb2_grpc.GRPCInferenceServiceStub",
                return_value=mock_stub,
            ):
                servicer = _make_servicer(["127.0.0.1:1"])
                self.assertEqual(mock_ch.call_count, 0)

                async def invoke():
                    running_loop = asyncio.get_running_loop()
                    mock_stub.ModelStreamInfer.return_value = _AsyncIter(
                        [_make_response()]
                    )
                    out = await _drain(
                        servicer.ModelStreamInfer(
                            _request_gen(_make_request("req1")), MagicMock()
                        )
                    )
                    self.assertEqual(len(out), 1)
                    self.assertEqual(created_loops, [running_loop])
                    await servicer.close()

                asyncio.run(invoke())


class ChannelPoolTest(unittest.IsolatedAsyncioTestCase):
    """Dash SC reuses the shared lazy per-address gRPC channel cache."""

    async def test_open_does_not_prewarm_configured_addrs(self) -> None:
        with patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        ) as mock_ch:
            servicer = _make_servicer(["10.0.0.1:8096", "10.0.0.2:8096"])
            self.assertEqual(_servicer_pool(servicer)._channels, {})
            self.assertEqual(mock_ch.call_count, 0)
            await servicer.open()
            self.assertEqual(_servicer_pool(servicer)._channels, {})
            self.assertEqual(mock_ch.call_count, 0)
            await servicer.close()

    async def test_servicer_uses_grpc_port_for_channel_target(self) -> None:
        with patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        ) as mock_ch:
            servicer = _make_servicer(["10.0.0.1:8096"])
            await servicer.open()
            mock_stub = MagicMock()
            _install_mock_stub(servicer, mock_stub)
            try:
                mock_stub.ModelStreamInfer.return_value = _AsyncIter([_make_response()])

                await _drain(
                    servicer.ModelStreamInfer(
                        _request_gen(_make_request("req1")), MagicMock()
                    )
                )

                self.assertEqual(mock_ch.call_args[0][0], "10.0.0.1:8104")
            finally:
                _stop_mock_stub(servicer)
                await servicer.close()

    async def test_shared_pool_reuses_cached_channel_by_addr(self) -> None:
        pool = GrpcHostChannelPool(cleanup_interval=60)
        with patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        ) as mock_ch:
            ch1 = await pool.get("10.0.0.1:8096")
            ch2 = await pool.get("10.0.0.1:8096")
            ch3 = await pool.get("10.0.0.2:8096")

        self.assertIs(ch1, ch2)
        self.assertIsNot(ch1, ch3)
        self.assertEqual(mock_ch.call_count, 2)
        await pool.close()

    async def test_vipserver_discovery_delegates_each_resolve_to_resolver(self) -> None:
        snapshots = [
            MagicMock(ip="10.0.0.1", port=8096),
            MagicMock(ip="10.0.0.2", port=8096),
        ]

        def resolver(_domain: str):
            return snapshots.pop(0)

        discovery = VipServerServiceDiscovery(
            "com.example.svc",
            resolver=resolver,
        )

        first = discovery.resolve()
        second = discovery.resolve()
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        assert first is not None
        assert second is not None
        self.assertEqual(first.http_target, "10.0.0.1:8096")
        self.assertEqual(first.grpc_target, "10.0.0.1:8104")
        self.assertEqual(second.http_target, "10.0.0.2:8096")
        self.assertEqual(second.grpc_target, "10.0.0.2:8104")

    async def test_closed_pool_returns_dash_503_error_frame(self) -> None:
        with patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        ):
            servicer = _make_servicer(["10.0.0.1:8096"])
            await servicer.open()
        await servicer.close()

        ctx = MagicMock()

        responses = await _drain(
            servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )
        ctx.abort.assert_not_called()
        self.assertEqual(len(responses), 1)
        error_no, payload = _dash_error_payload(responses[0])
        self.assertEqual(error_no, 5)
        self.assertEqual(payload["status_code"], 503)
        self.assertEqual(payload["status_name"], "ServiceUnavailable")
        self.assertIn("forward backend unavailable", payload["status_message"])
        self.assertIn(
            "downstream_frontend_addr=10.0.0.1:8104", payload["status_message"]
        )

    async def test_discovery_none_returns_dash_503_error_frame(self) -> None:
        servicer = _make_servicer(["10.0.0.1:8096"])
        servicer._discovery.resolve = MagicMock(return_value=None)
        ctx = MagicMock()

        responses = await _drain(
            servicer.ModelStreamInfer(_request_gen(_make_request("req1")), ctx)
        )

        ctx.abort.assert_not_called()
        self.assertEqual(len(responses), 1)
        error_no, payload = _dash_error_payload(responses[0])
        self.assertEqual(error_no, 5)
        self.assertEqual(payload["status_code"], 503)
        await servicer.close()


# Wall-clock budgets for StreamCloseTimingTest. Absolute elapsed time on shared
# CI executors is jitter-dominated (a loaded A10 was observed draining in 67ms),
# so _DRAIN_BUDGET_MS is deliberately generous and exists only to catch a stream
# that fails to stop at the finished frame — such a stream drains for the full
# 5s leak sleep below. The *ordering* of close vs the outer return is a
# different kind of claim: aclose/cancel propagates synchronously, making it a
# deterministic property of the implementation rather than a timing race, so
# _CLOSE_ORDER_SLACK_MS stays tight enough that a real half-closed window still
# fails, absorbing only clock granularity and a scheduler hop.
_DRAIN_BUDGET_MS = 2000.0  # finished frame -> outer StopAsyncIteration
_CLOSE_ORDER_SLACK_MS = 25.0  # how far after the outer return close may fire


class StreamCloseTimingTest(unittest.IsolatedAsyncioTestCase):
    """Measures the gap between *receiving the finished frame downstream* and
    *the entire stream being torn down* across the four code paths the proxy
    can take.

    For each scenario the test records:

    - ``t_finish``: the moment the downstream emits the ``finished=True`` frame
      (or the moment we explicitly invoke close on the manual-API test).
    - ``t_outer``: the moment the consumer of ``ModelStreamInfer`` sees
      ``StopAsyncIteration`` (i.e. when grpc.aio gets the cue to send
      END_STREAM + OK trailers to the gateway).
    - ``t_close``: the moment the downstream's ``except GeneratorExit`` (or
      ``cancel``-observation handler) fires — i.e. when the actual call to
      backend is torn down.

    The reported delta is ``t_close - t_finish``. The implementation aims for
    this to be sub-millisecond and, critically, ``t_close <= t_outer`` (close
    completes *before* upstream trailers fire, so the backend never sees a
    half-closed gap that registers as a client cancel race).
    """

    async def asyncSetUp(self) -> None:
        self.channel_patcher = patch(
            "rtp_llm.utils.grpc_host_channel_pool.aio.insecure_channel",
            side_effect=lambda addr, **_kwargs: _FakeChannel(addr),
        )
        self.channel_patcher.start()

        self.servicer = _make_servicer(["127.0.0.1:1"])
        await self.servicer.open()
        self.mock_stub = MagicMock()
        _install_mock_stub(self.servicer, self.mock_stub)

    async def asyncTearDown(self) -> None:
        await self.servicer.close()
        _stop_mock_stub(self.servicer)
        self.channel_patcher.stop()

    @staticmethod
    def _make_token_resp(tag: str) -> predict_v2_pb2.ModelStreamInferResponse:
        resp = _make_response()
        resp.infer_response.id = tag
        return resp

    @staticmethod
    def _make_finished_resp() -> predict_v2_pb2.ModelStreamInferResponse:
        """Frame matching ``_is_stream_done``: output named ``finished`` with
        body ``b"\\x01"``."""
        resp = predict_v2_pb2.ModelStreamInferResponse()
        infer = resp.infer_response
        out = infer.outputs.add()
        out.name = "finished"
        out.datatype = "BOOL"
        out.shape.append(1)
        infer.raw_output_contents.append(b"\x01")
        return resp

    def _assert_prompt_close(
        self,
        scenario: str,
        finish_ts: float,
        outer_ts: float,
        close_ts: float | None,
        expected_frames: int,
        collected_frames: int,
        leaked: bool,
    ) -> None:
        """Common assertion + diagnostic print for every scenario.

        Keeps the per-test methods focused on the *shape* of the scenario;
        the timing contract lives here so every path is held to the same bar.
        """
        outer_delta_ms = (outer_ts - finish_ts) * 1000
        close_delta_ms = (close_ts - finish_ts) * 1000 if close_ts is not None else None
        order_delta_ms = (close_ts - outer_ts) * 1000 if close_ts is not None else None

        print(
            f"\n[StreamCloseTimingTest:{scenario}]\n"
            f"  finished -> outer StopAsyncIteration : {outer_delta_ms:7.3f} ms\n"
            f"  finished -> downstream close         : "
            f"{('%.3f ms' % close_delta_ms) if close_delta_ms is not None else 'NOT OBSERVED (relies on GC)'}\n"
            f"  close vs outer return                : "
            f"{('%+.3f ms' % order_delta_ms) if order_delta_ms is not None else 'N/A'}",
            flush=True,
        )

        self.assertEqual(
            collected_frames,
            expected_frames,
            f"[{scenario}] proxy forwarded {collected_frames} frames; "
            f"expected exactly {expected_frames}",
        )
        self.assertFalse(
            leaked,
            f"[{scenario}] downstream was iterated past the finished frame",
        )
        # Outer return gates upstream trailers. On shared CI executors this is
        # jitter-dominated, so the bound is generous: a stream that fails to
        # stop at the finished frame drains for the full 5s leak sleep, which
        # this still catches.
        self.assertLess(
            outer_delta_ms,
            _DRAIN_BUDGET_MS,
            f"[{scenario}] outer return took {outer_delta_ms:.1f}ms after "
            "finished — stream did not drain promptly",
        )
        # Downstream close must be deterministic, not GC-deferred.
        self.assertIsNotNone(
            close_ts,
            f"[{scenario}] downstream close was never observed — leak via GC",
        )
        # Ordering contract: close must not outlive the outer return by more than
        # clock slack, otherwise the backend sees a half-closed gap that registers
        # as a client-cancel race.
        self.assertLessEqual(
            order_delta_ms,
            _CLOSE_ORDER_SLACK_MS,
            f"[{scenario}] downstream close fired {order_delta_ms:.1f}ms AFTER "
            "outer returned — backend will log a client-cancel race",
        )

    async def test_close_timing_finished_as_second_frame(self) -> None:
        """``_is_stream_done(second)`` inline check path (token, finished)."""
        loop = asyncio.get_running_loop()
        finish_ts: list[float] = []
        close_ts: list[float] = []
        leaked: list[bool] = []

        async def downstream_gen():
            try:
                yield self._make_token_resp("token1")
                finish_ts.append(loop.time())
                yield self._make_finished_resp()
                await asyncio.sleep(5.0)
                leaked.append(True)
                yield self._make_token_resp("leaked")
            except GeneratorExit:
                close_ts.append(loop.time())
                raise

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        collected = []
        async for resp in self.servicer.ModelStreamInfer(
            _request_gen(_make_request("req1")), MagicMock()
        ):
            collected.append(resp)
        outer_ts = loop.time()

        self._assert_prompt_close(
            "finished@frame2",
            finish_ts[0],
            outer_ts,
            close_ts[0] if close_ts else None,
            expected_frames=2,
            collected_frames=len(collected),
            leaked=bool(leaked),
        )

    async def test_close_timing_finished_deep_in_stream(self) -> None:
        """``async for remaining in it`` early-exit path (10 tokens, then finished).

        Uses bare ``_make_response()`` (no ``error_message`` tag) so the leading
        frames don't trip ``_is_stream_done``'s ``error_message`` short-circuit."""
        loop = asyncio.get_running_loop()
        finish_ts: list[float] = []
        close_ts: list[float] = []
        leaked: list[bool] = []

        async def downstream_gen():
            try:
                for _ in range(10):
                    yield _make_response()
                finish_ts.append(loop.time())
                yield self._make_finished_resp()
                await asyncio.sleep(5.0)
                leaked.append(True)
                yield _make_response()
            except GeneratorExit:
                close_ts.append(loop.time())
                raise

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        collected = []
        async for resp in self.servicer.ModelStreamInfer(
            _request_gen(_make_request("req1")), MagicMock()
        ):
            collected.append(resp)
        outer_ts = loop.time()

        self._assert_prompt_close(
            "finished@frame11",
            finish_ts[0],
            outer_ts,
            close_ts[0] if close_ts else None,
            expected_frames=11,  # 10 tokens + finished
            collected_frames=len(collected),
            leaked=bool(leaked),
        )

    async def test_close_timing_with_counting_wrapper(self) -> None:
        """``agg != None`` path — ``counting_response_iter`` wraps the call.
        Verifies the wrapper's ``aclose`` propagates the close to the inner
        ``upstream_iter`` synchronously."""
        loop = asyncio.get_running_loop()
        finish_ts: list[float] = []
        close_ts: list[float] = []
        leaked: list[bool] = []

        async def downstream_gen():
            try:
                yield self._make_token_resp("token1")
                finish_ts.append(loop.time())
                yield self._make_finished_resp()
                await asyncio.sleep(5.0)
                leaked.append(True)
                yield self._make_token_resp("leaked")
            except GeneratorExit:
                close_ts.append(loop.time())
                raise

        self.mock_stub.ModelStreamInfer.return_value = downstream_gen()

        # ``ModelStreamInfer`` creates + attaches its own record at the top, so
        # the test only needs a bare context here.
        collected = []
        async for resp in self.servicer.ModelStreamInfer(
            _request_gen(_make_request("req1")), MagicMock()
        ):
            collected.append(resp)
        outer_ts = loop.time()

        self._assert_prompt_close(
            "with_counting_wrapper",
            finish_ts[0],
            outer_ts,
            close_ts[0] if close_ts else None,
            expected_frames=2,
            collected_frames=len(collected),
            leaked=bool(leaked),
        )

    async def test_close_timing_cancel_only_call(self) -> None:
        """Mock that mirrors ``grpc.aio.Call``'s surface: exposes ``cancel()``
        but not ``aclose()``. Verifies the production cancel path triggers
        teardown promptly (the previous tests rely on ``aclose`` because async
        generators expose it; a real grpc call doesn't)."""
        loop = asyncio.get_running_loop()
        finish_ts: list[float] = []
        close_ts: list[float] = []

        class CancelOnlyCall:
            """Async-iterable with ``cancel()`` but no ``aclose``.

            ``cancel()`` flips an event that the iterator awaits; observing it
            is how the test catches the close moment."""

            def __init__(self, frames):
                self._frames = list(frames)
                self._i = 0
                self._cancelled = asyncio.Event()

            def cancel(self) -> bool:
                if not self._cancelled.is_set():
                    self._cancelled.set()
                    close_ts.append(loop.time())
                    return True
                return False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._cancelled.is_set():
                    raise StopAsyncIteration
                if self._i >= len(self._frames):
                    # Simulate the slow backend: sit here until cancelled.
                    await self._cancelled.wait()
                    raise StopAsyncIteration
                x = self._frames[self._i]
                self._i += 1
                return x

        def gen_call(*args, **kwargs):
            return CancelOnlyCall(
                [
                    self._make_token_resp("token1"),
                    self._make_finished_resp(),
                ]
            )

        self.mock_stub.ModelStreamInfer.side_effect = gen_call

        # Tag finish_ts the moment the 2nd frame leaves the (fake) backend.
        # We can't instrument inside CancelOnlyCall cleanly so wrap the iter.
        real_iter_cls = CancelOnlyCall

        async def _patched_anext(self):
            if self._cancelled.is_set():
                raise StopAsyncIteration
            if self._i >= len(self._frames):
                await self._cancelled.wait()
                raise StopAsyncIteration
            x = self._frames[self._i]
            self._i += 1
            if self._i == len(self._frames):
                finish_ts.append(loop.time())
            return x

        real_iter_cls.__anext__ = _patched_anext

        collected = []
        async for resp in self.servicer.ModelStreamInfer(
            _request_gen(_make_request("req1")), MagicMock()
        ):
            collected.append(resp)
        outer_ts = loop.time()

        self._assert_prompt_close(
            "cancel_only_call",
            finish_ts[0],
            outer_ts,
            close_ts[0] if close_ts else None,
            expected_frames=2,
            collected_frames=len(collected),
            leaked=False,
        )

    async def test_close_timing_manual_api_invocation(self) -> None:
        """Manual close finishes downstream teardown before returning and is
        idempotent (calling it twice is a no-op)."""
        loop = asyncio.get_running_loop()
        close_ts: list[float] = []

        async def downstream_gen():
            try:
                while True:
                    yield self._make_token_resp("noop")
                    await asyncio.sleep(0.001)
            except GeneratorExit:
                close_ts.append(loop.time())
                raise

        gen = downstream_gen()
        # Pull one frame so the gen is suspended at its yield (mirrors the
        # state of a real grpc call mid-stream).
        first = await gen.__anext__()
        self.assertTrue(first is not None)

        invoke_ts = loop.time()
        await asyncio.wait_for(
            DashScProxyServicer._close_downstream(gen, gen),
            timeout=_DRAIN_BUDGET_MS / 1000,
        )
        returned_ts = loop.time()
        delta_ms = (close_ts[0] - invoke_ts) * 1000 if close_ts else None
        print(
            f"\n[StreamCloseTimingTest:manual_api]\n"
            f"  _close_downstream invoke -> downstream close: "
            f"{('%.3f ms' % delta_ms) if delta_ms is not None else 'NOT OBSERVED'}",
            flush=True,
        )
        self.assertEqual(len(close_ts), 1, "manual close did not close downstream")
        self.assertLessEqual(close_ts[0], returned_ts)

        # Idempotency: second call on the already-closed gen must not raise.
        await asyncio.wait_for(
            DashScProxyServicer._close_downstream(gen, gen),
            timeout=_DRAIN_BUDGET_MS / 1000,
        )
        self.assertEqual(
            len(close_ts), 1, "second close re-entered GeneratorExit handler"
        )


class ProxyCancellationRpcTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.buffered_response = None
        self.backend_entered = asyncio.Event()
        self.backend_closed = asyncio.Event()
        self.release_backend = asyncio.Event()
        self.access_logged = asyncio.Event()
        self.access_records = []

        async def infer(request_iterator, context):
            try:
                async for request in request_iterator:
                    self.backend_entered.set()
                    if self.buffered_response is not None:
                        yield self.buffered_response
                    await self.release_backend.wait()
                    yield _make_finished_response()
                    return
            finally:
                self.backend_closed.set()

        backend = predict_v2_pb2_grpc.GRPCInferenceServiceServicer()
        backend.ModelStreamInfer = infer
        backend_server = grpc.aio.server()
        self.addAsyncCleanup(backend_server.stop, 0)
        predict_v2_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(
            backend, backend_server
        )
        backend_port = backend_server.add_insecure_port("127.0.0.1:0")
        self.assertGreater(backend_port, 0)
        await backend_server.start()

        self.servicer = _make_servicer(
            [f"127.0.0.1:{backend_port - DASH_SC_GRPC_SERVER_PORT_OFFSET}"]
        )
        self.addAsyncCleanup(self.servicer.close)
        await self.servicer.open()

        def capture_access(record, **kwargs):
            self.access_records.append((record.status, record.exc_type))
            self.access_logged.set()

        access_patcher = patch(
            "rtp_llm.dash_sc.proxy.servicer.emit_access_log", side_effect=capture_access
        )
        access_patcher.start()
        self.addCleanup(access_patcher.stop)
        frontend_server = grpc.aio.server()
        self.addAsyncCleanup(frontend_server.stop, 0)
        predict_v2_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(
            self.servicer, frontend_server
        )
        frontend_port = frontend_server.add_insecure_port("127.0.0.1:0")
        self.assertGreater(frontend_port, 0)
        await frontend_server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{frontend_port}")
        self.addAsyncCleanup(channel.close)
        self.stub = predict_v2_pb2_grpc.GRPCInferenceServiceStub(channel)

    async def _start_call(self):
        call = self.stub.ModelStreamInfer(_request_gen(_make_request()))
        self.addCleanup(call.cancel)
        await asyncio.wait_for(self.backend_entered.wait(), timeout=5)
        return call

    async def test_owner_close_returns_cancelled_and_releases_downstream(self):
        call = await self._start_call()
        await asyncio.wait_for(self.servicer.close(), timeout=5)
        with self.assertRaises(grpc.aio.AioRpcError) as raised:
            await asyncio.wait_for(call.read(), timeout=5)
        self.assertEqual(raised.exception.code(), grpc.StatusCode.CANCELLED)
        self.assertEqual(raised.exception.details(), "Request handling cancelled")
        self.assertTrue(call.done())
        await asyncio.wait_for(self.backend_closed.wait(), timeout=5)
        await asyncio.wait_for(self.access_logged.wait(), timeout=5)
        self.assertEqual(self.access_records, [("CANCELLED", "CancelledError")])

    async def test_peer_cancel_still_cancels_downstream(self):
        call = await self._start_call()
        self.assertTrue(call.cancel())
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(call.read(), timeout=5)
        self.assertEqual(await call.code(), grpc.StatusCode.CANCELLED)
        await asyncio.wait_for(self.backend_closed.wait(), timeout=5)
        await asyncio.wait_for(self.access_logged.wait(), timeout=5)
        self.assertEqual(self.access_records, [("CANCELLED", "CancelledError")])

    async def test_mint_peer_cancels_after_prefetch(self):
        self.servicer._mint_slo_enabled = True
        self.buffered_response = _make_token_frame(2, usage=(100, 40), marked=True)
        buffered = asyncio.Event()
        original_capture = GrpcAccessRecord.capture_backend_response_chunk

        def capture(record, response, **kwargs):
            original_capture(record, response, **kwargs)
            buffered.set()

        with patch.object(
            GrpcAccessRecord, "capture_backend_response_chunk", capture
        ), patch("rtp_llm.dash_sc.grpc_metrics.kmonitor.report") as report:
            call = await self._start_call()
            await asyncio.wait_for(buffered.wait(), timeout=5)
            self.assertTrue(call.cancel())
            await asyncio.wait_for(self.access_logged.wait(), timeout=5)
            await asyncio.wait_for(self.backend_closed.wait(), timeout=5)

        samples = {}
        for metric, value, tags in (call.args for call in report.call_args_list):
            if "traffic" in tags:
                samples.setdefault(metric, []).append(value)
        self.assertEqual(samples[AccMetrics.CANCEL_QPS_METRIC], [1])
        self.assertEqual(samples[GaugeMetrics.OUTPUT_TOKEN_SIZE_METRIC], [0])
        self.assertNotIn(GaugeMetrics.RESPONSE_FIRST_PACKET_RT_METRIC, samples)
        self.assertNotIn(GaugeMetrics.PROMPT_CACHED_TOKEN_LENGTH, samples)

    async def test_normal_completion_still_returns_ok(self):
        call = await self._start_call()
        self.release_backend.set()
        response = await asyncio.wait_for(call.read(), timeout=5)
        self.assertEqual(response, _make_finished_response())
        self.assertIs(await asyncio.wait_for(call.read(), timeout=5), grpc.aio.EOF)
        self.assertEqual(await call.code(), grpc.StatusCode.OK)
        await asyncio.wait_for(self.backend_closed.wait(), timeout=5)
        await asyncio.wait_for(self.access_logged.wait(), timeout=5)
        self.assertEqual(self.access_records[0][0], "OK")


if __name__ == "__main__":
    unittest.main()
