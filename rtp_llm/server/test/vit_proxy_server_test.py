import asyncio
import queue
import threading
import time
from concurrent import futures
from unittest import TestCase, main
from unittest.mock import MagicMock, patch

import grpc
import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    CacheStatusPB,
    CacheVersionPB,
    ErrorDetailsPB,
    MMRdmaSlotPB,
    MultimodalInputsPB,
    MultimodalOutputPB,
    ReleaseLeasePB,
    StatusVersionPB,
    WorkerStatusPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import (
    MultimodalRpcServiceServicer,
    MultimodalRpcServiceStub,
    add_MultimodalRpcServiceServicer_to_server,
)
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal.mm_process_engine import MMEmbeddingRes, MMProcessEngine
from rtp_llm.multimodal.mm_scheduler import (
    MMSchedulerOverloadError,
    MMSchedulerRequestTooLargeError,
    MMSchedulerTimeoutError,
)
from rtp_llm.multimodal.transport.proxy_router import MMOutputProxyRouter
from rtp_llm.server.vit_proxy_server import (
    DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
    STATUS_CHECK_TIMEOUT_SEC,
    VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS,
    LoadBalancer,
    VitProxyRpcServer,
    VitProxyServer,
    WorkerConnectionPool,
    _resolve_forwarding_deadline_seconds,
    _resolve_rpc_timeout_seconds,
    resolve_default_rpc_timeout_seconds,
    resolve_min_healthy_workers,
)
from rtp_llm.server.vit_rpc_constants import VIT_ERROR_REPORTED_METADATA_KEY
from rtp_llm.server.vit_rpc_control import create_vit_rpc_server
from rtp_llm.server.vit_rpc_server import (
    MultimodalRpcServer,
    create_rpc_server,
    trans_output,
)


class FakeContext:
    def __init__(self, time_remaining_values=None):
        self.code = None
        self.details = None
        self.time_remaining_values = list(time_remaining_values or [])

    def invocation_metadata(self):
        return ()

    def add_callback(self, callback):
        return True

    def set_code(self, code):
        self.code = code

    def set_details(self, details):
        self.details = details

    def time_remaining(self):
        if self.time_remaining_values:
            return self.time_remaining_values.pop(0)
        return None


class RpcDeadlineExceeded(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.DEADLINE_EXCEEDED

    def details(self):
        return "deadline exceeded"


class RpcUnavailable(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "unavailable"


class RpcResourceExhausted(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.RESOURCE_EXHAUSTED

    def details(self):
        return "MMScheduler queue full"


class FakeGrpcFuture:
    def __init__(self, response=None, error=None, done=True):
        self.response = response
        self.error = error
        self._done = done
        self.cancelled = False
        self.callbacks = []

    def add_done_callback(self, callback):
        self.callbacks.append(callback)
        if self._done:
            callback(self)

    def result(self, timeout=None):
        if self.error:
            raise self.error
        if not self._done:
            raise grpc.FutureTimeoutError()
        return self.response

    def done(self):
        return self._done

    def complete(self, response=None, error=None):
        self.response = response
        self.error = error
        self._done = True
        callbacks = self.callbacks
        self.callbacks = []
        for callback in callbacks:
            callback(self)

    def cancel(self):
        if self._done:
            return False
        self.cancelled = True
        self._done = True
        for callback in self.callbacks:
            callback(self)
        return True


class StatusOnlyVitWorker(MultimodalRpcServiceServicer):
    def __init__(self, status):
        self.status = status
        self.requests = []

    def GetWorkerStatus(self, request, context):
        self.requests.append(request)
        return self.status


class AbortCalled(Exception):
    pass


class RpcBoundaryFakeContext:
    def set_trailing_metadata(self, metadata):
        self.trailing_metadata = metadata

    def time_remaining(self):
        return None

    def invocation_metadata(self):
        return ()

    def __init__(self):
        self.code = None
        self.details = None
        self.trailing_metadata = ()

    def set_trailing_metadata(self, metadata):
        self.trailing_metadata = metadata

    def add_callback(self, callback):
        return False

    def abort(self, code, details):
        self.code = code
        self.details = details
        raise AbortCalled()


class FailingEngine:
    def report_vit_error(self, error):
        pass

    def __init__(self, error):
        self.error = error

    def get_embedding_result(self, inputs, **kwargs):
        raise self.error


class LoadBalancerRoundRobinTest(TestCase):
    def test_cycles_through_workers(self):
        lb = LoadBalancer(["a", "b", "c"], strategy="round_robin")
        self.assertEqual(
            [lb.get_worker() for _ in range(6)], ["a", "b", "c", "a", "b", "c"]
        )

    def test_single_worker(self):
        lb = LoadBalancer(["only"], strategy="round_robin")
        for _ in range(5):
            self.assertEqual(lb.get_worker(), "only")

    def test_empty_workers_raises(self):
        lb = LoadBalancer([], strategy="round_robin")
        with self.assertRaises(RuntimeError):
            lb.get_worker()

    def test_skips_unhealthy_worker(self):
        lb = LoadBalancer(["a", "b"], strategy="round_robin")
        lb.set_worker_alive("a", False)

        self.assertEqual(lb.get_worker(), "b")

    def test_round_robin_balances_over_healthy_subset(self):
        lb = LoadBalancer(["a", "b", "c"], strategy="round_robin")
        lb.set_worker_alive("a", False)

        self.assertEqual(
            [lb.get_worker() for _ in range(6)], ["b", "c", "b", "c", "b", "c"]
        )

    def test_all_unhealthy_workers_raise(self):
        lb = LoadBalancer(["a", "b"], strategy="round_robin")
        lb.set_worker_alive("a", False)
        lb.set_worker_alive("b", False)

        with self.assertRaises(RuntimeError):
            lb.get_worker()


class RpcTimeoutTest(TestCase):
    def test_default_timeout_adds_worker_completion_margin(self):
        self.assertEqual(
            resolve_default_rpc_timeout_seconds(3500),
            3.5 + VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS,
        )
        self.assertEqual(
            DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
            120.0 + VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS,
        )

    def test_default_timeout_falls_back_for_unset_or_non_positive_value(self):
        self.assertEqual(
            resolve_default_rpc_timeout_seconds(None),
            DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            resolve_default_rpc_timeout_seconds(0),
            DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            resolve_default_rpc_timeout_seconds(-1),
            DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
        )

    def test_uses_configured_default_when_request_timeout_is_unset(self):
        request = MultimodalInputsPB()
        request.multimodal_inputs.add().mm_preprocess_config.mm_timeout_ms = -1

        self.assertEqual(_resolve_rpc_timeout_seconds(request, 123.0), 123.0)

    def test_request_timeout_adds_worker_completion_margin(self):
        request = MultimodalInputsPB()
        request.multimodal_inputs.add().mm_preprocess_config.mm_timeout_ms = 2000
        request.multimodal_inputs.add().mm_preprocess_config.mm_timeout_ms = 3500

        self.assertEqual(
            _resolve_rpc_timeout_seconds(request, 123.0),
            3.5 + VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS,
        )

    def test_mixed_explicit_and_unset_timeout_keeps_default_budget(self):
        request = MultimodalInputsPB()
        request.multimodal_inputs.add().mm_preprocess_config.mm_timeout_ms = 2000
        request.multimodal_inputs.add().mm_preprocess_config.mm_timeout_ms = -1

        self.assertEqual(_resolve_rpc_timeout_seconds(request, 123.0), 123.0)

    @patch("rtp_llm.server.vit_proxy_server.time.monotonic", return_value=100.0)
    def test_caller_deadline_still_caps_forwarding_margin(self, _):
        deadline = _resolve_forwarding_deadline_seconds(
            125.0, FakeContext(time_remaining_values=[10.0])
        )

        self.assertEqual(deadline, 110.0)


class LoadBalancerLeastConnectionsTest(TestCase):
    def test_picks_worker_with_min_connections(self):
        lb = LoadBalancer(["a", "b", "c"], strategy="least_connections")
        lb.increment_connections("a")
        lb.increment_connections("a")
        lb.increment_connections("b")
        # c has 0, should be picked
        self.assertEqual(lb.get_worker(), "c")

    def test_tie_rotates_among_equals(self):
        lb = LoadBalancer(["a", "b", "c"], strategy="least_connections")
        # all zero — tie broken by rotating index
        first = lb.get_worker()
        second = lb.get_worker()
        third = lb.get_worker()
        self.assertEqual({first, second, third}, {"a", "b", "c"})

    def test_respects_updated_counts(self):
        lb = LoadBalancer(["a", "b"], strategy="least_connections")
        lb.increment_connections("a")
        # b is less loaded
        self.assertEqual(lb.get_worker(), "b")
        lb.increment_connections("b")
        lb.increment_connections("b")
        # now a (1) is less than b (2)
        self.assertEqual(lb.get_worker(), "a")


class LoadBalancerCountersTest(TestCase):
    def test_increment_decrement(self):
        lb = LoadBalancer(["a"])
        lb.increment_connections("a")
        lb.increment_connections("a")
        self.assertEqual(lb.connection_counts["a"], 2)
        lb.decrement_connections("a")
        self.assertEqual(lb.connection_counts["a"], 1)

    def test_decrement_clamped_at_zero(self):
        lb = LoadBalancer(["a"])
        lb.decrement_connections("a")
        lb.decrement_connections("a")
        self.assertEqual(lb.connection_counts["a"], 0)

    def test_decrement_unknown_address_is_noop(self):
        lb = LoadBalancer(["a"])
        lb.decrement_connections("never_seen")
        self.assertNotIn("never_seen", lb.connection_counts)


class LoadBalancerInvalidStrategyTest(TestCase):
    def test_unknown_strategy_raises(self):
        lb = LoadBalancer(["a"], strategy="bogus")
        with self.assertRaises(ValueError):
            lb.get_worker()


class LoadBalancerThreadSafetyTest(TestCase):
    def test_concurrent_round_robin_covers_all_workers(self):
        workers = [f"w{i}" for i in range(4)]
        lb = LoadBalancer(workers, strategy="round_robin")
        results = []
        lock = threading.Lock()

        def pull():
            for _ in range(100):
                w = lb.get_worker()
                with lock:
                    results.append(w)

        threads = [threading.Thread(target=pull) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(results), 800)
        # round_robin over 4 workers with 800 calls — each gets exactly 200
        for w in workers:
            self.assertEqual(results.count(w), 200)

    def test_concurrent_increment_decrement(self):
        lb = LoadBalancer(["a"])

        def inc_dec():
            for _ in range(1000):
                lb.increment_connections("a")
                lb.decrement_connections("a")

        threads = [threading.Thread(target=inc_dec) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(lb.connection_counts["a"], 0)


class WorkerConnectionPoolTest(TestCase):
    @patch("rtp_llm.server.vit_proxy_server.grpc.insecure_channel")
    @patch("rtp_llm.server.vit_proxy_server.MultimodalRpcServiceStub")
    def test_stub_created_once_per_address(self, mock_stub_cls, mock_channel):
        mock_channel.return_value = MagicMock()
        mock_stub_cls.side_effect = lambda ch: MagicMock(name="stub")

        pool = WorkerConnectionPool(["a:1", "b:2"])
        stub_a_1 = pool.get_stub("a:1")
        stub_a_2 = pool.get_stub("a:1")
        stub_b = pool.get_stub("b:2")

        self.assertIs(stub_a_1, stub_a_2)
        self.assertIsNot(stub_a_1, stub_b)
        self.assertEqual(mock_channel.call_count, 2)

    @patch("rtp_llm.server.vit_proxy_server.grpc.insecure_channel")
    @patch("rtp_llm.server.vit_proxy_server.MultimodalRpcServiceStub")
    def test_close_all_closes_each_channel(self, mock_stub_cls, mock_channel):
        channels = [MagicMock(name=f"ch{i}") for i in range(2)]
        mock_channel.side_effect = channels
        mock_stub_cls.side_effect = lambda ch: MagicMock()

        pool = WorkerConnectionPool(["a", "b"])
        pool.get_stub("a")
        pool.get_stub("b")
        pool.close_all()

        for ch in channels:
            ch.close.assert_called_once()
        self.assertEqual(pool.channels, {})
        self.assertEqual(pool.stubs, {})

    @patch("rtp_llm.server.vit_proxy_server.grpc.insecure_channel")
    @patch("rtp_llm.server.vit_proxy_server.MultimodalRpcServiceStub")
    def test_close_all_tolerates_close_errors(self, mock_stub_cls, mock_channel):
        ch = MagicMock()
        ch.close.side_effect = RuntimeError("boom")
        mock_channel.return_value = ch
        mock_stub_cls.return_value = MagicMock()

        pool = WorkerConnectionPool(["a"])
        pool.get_stub("a")
        # should not propagate
        pool.close_all()
        self.assertEqual(pool.channels, {})


class WorkerCountMetricsTest(TestCase):
    @patch("rtp_llm.server.vit_proxy_server.kmonitor.report")
    @patch("rtp_llm.server.vit_proxy_server.kmonitor.init")
    def test_reports_gauges_on_every_probe_cycle(self, _, report):
        load_balancer = LoadBalancer(["a", "b"])
        server = VitProxyRpcServer(load_balancer, WorkerConnectionPool(["a", "b"]))

        server._report_worker_counts()
        server._report_worker_counts()

        self.assertEqual(report.call_count, 4)

    @patch("rtp_llm.server.vit_proxy_server.kmonitor.report")
    @patch("rtp_llm.server.vit_proxy_server.kmonitor.init")
    def test_total_gauge_is_not_suppressed_when_healthy_count_is_stable(
        self, _, report
    ):
        load_balancer = LoadBalancer(["a"])
        server = VitProxyRpcServer(load_balancer, WorkerConnectionPool(["a"]))
        server._report_worker_counts()
        load_balancer.worker_addresses.append("b")
        load_balancer.worker_alive["b"] = False

        server._report_worker_counts()

        self.assertEqual(report.call_args_list[-1].args[1], 2)


class VitProxyRpcServerStatusTest(TestCase):
    def test_worker_status_exposes_admission_count_including_zero(self):
        engine = MagicMock()
        engine.is_alive.return_value = True
        engine.get_inflight_input_count.return_value = 13
        server = MultimodalRpcServer(engine)
        result = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        self.assertTrue(result.HasField("mm_inflight_inputs"))
        self.assertEqual(result.mm_inflight_inputs.value, 13)
        engine.get_inflight_input_count.return_value = 0
        result = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        self.assertTrue(result.HasField("mm_inflight_inputs"))
        self.assertEqual(result.mm_inflight_inputs.value, 0)

    def test_stopped_worker_reports_unhealthy_without_a_load_sample(self):
        engine = MagicMock()
        engine.is_alive.return_value = False
        result = MultimodalRpcServer(engine).GetWorkerStatus(
            StatusVersionPB(), FakeContext()
        )
        self.assertFalse(result.alive)
        self.assertFalse(result.HasField("mm_inflight_inputs"))
        engine.get_inflight_input_count.assert_not_called()

    def test_load_sums_all_children_and_does_not_turn_missing_sample_into_zero(self):
        first = WorkerStatusPB(role="VIT", alive=True, status_version=1)
        second = WorkerStatusPB(role="VIT", alive=True, status_version=1)
        first.mm_inflight_inputs.value = 5
        second.mm_inflight_inputs.value = 7
        server = self._make_server(
            {
                "a": self._make_status_stub(first),
                "b": self._make_status_stub(second),
            }
        )
        result = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        self.assertEqual(result.mm_inflight_inputs.value, 12)
        server._last_worker_status.pop("b")
        self.assertFalse(
            server._aggregate_worker_status(first).HasField("mm_inflight_inputs")
        )
        server._last_worker_status["b"] = (time.monotonic() - 2, second)
        self.assertFalse(
            server._aggregate_worker_status(first).HasField("mm_inflight_inputs")
        )

    def test_transient_deadline_keeps_recent_health_but_not_stale_load(self):
        status = WorkerStatusPB(role="VIT", alive=True, status_version=1)
        status.mm_inflight_inputs.value = 5
        stub = self._make_status_stub(status)
        server = self._make_server({"a": stub})
        server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        server._last_worker_status["a"] = (time.monotonic() - 2, status)
        stub.GetWorkerStatus.future.return_value = FakeGrpcFuture(
            error=RpcDeadlineExceeded()
        )
        result = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        self.assertTrue(result.alive)
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["a"])
        self.assertFalse(result.HasField("mm_inflight_inputs"))
        server._last_worker_status["a"] = (time.monotonic() - 6, status)
        result = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        self.assertFalse(result.alive)
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])

    def test_explicit_not_alive_is_not_masked_by_timeout_grace(self):
        status = WorkerStatusPB(role="VIT", alive=True, status_version=1)
        stub = self._make_status_stub(status)
        server = self._make_server({"a": stub})
        server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        stub.GetWorkerStatus.future.return_value = FakeGrpcFuture(
            response=WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        self.assertFalse(server.GetWorkerStatus(StatusVersionPB(), FakeContext()).alive)
        self.assertNotIn("a", server._last_worker_status)

    def test_probe_start_failure_invalidates_prior_success(self):
        for error in (RpcUnavailable(), RuntimeError("probe setup failed")):
            with self.subTest(error=type(error).__name__):
                status = WorkerStatusPB(role="VIT", alive=True, status_version=1)
                stub = self._make_status_stub(status)
                server = self._make_server({"a": stub})
                server.GetWorkerStatus(StatusVersionPB(), FakeContext())
                stub.GetWorkerStatus.future.side_effect = error
                self.assertFalse(
                    server.GetWorkerStatus(StatusVersionPB(), FakeContext()).alive
                )
                self.assertNotIn("a", server._last_worker_status)
                self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])
                # A following timeout must not resurrect the invalidated sample.
                stub.GetWorkerStatus.future.side_effect = RpcDeadlineExceeded()
                self.assertFalse(
                    server.GetWorkerStatus(StatusVersionPB(), FakeContext()).alive
                )

    def test_probe_start_deadline_uses_same_bounded_health_grace(self):
        status = WorkerStatusPB(role="VIT", alive=True, status_version=1)
        status.mm_inflight_inputs.value = 5
        stub = self._make_status_stub(status)
        server = self._make_server({"a": stub})
        server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        server._last_worker_status["a"] = (time.monotonic() - 2, status)
        stub.GetWorkerStatus.future.side_effect = RpcDeadlineExceeded()
        result = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        self.assertTrue(result.alive)
        self.assertFalse(result.HasField("mm_inflight_inputs"))
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["a"])

    def test_health_rpc_runs_while_data_executor_is_saturated(self):
        entered, release = threading.Event(), threading.Event()

        class BlockingWorker(MultimodalRpcServiceServicer):
            def RemoteMultimodalEmbedding(self, request, context):
                entered.set()
                release.wait(5)
                return MultimodalOutputPB()

            def GetWorkerStatus(self, request, context):
                return WorkerStatusPB(role="VIT", alive=True, status_version=1)

        server = create_vit_rpc_server(max_workers=1)
        add_MultimodalRpcServiceServicer_to_server(BlockingWorker(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = MultimodalRpcServiceStub(channel)
        try:
            work = stub.RemoteMultimodalEmbedding.future(
                MultimodalInputsPB(), timeout=5
            )
            self.assertTrue(entered.wait(2))
            self.assertTrue(stub.GetWorkerStatus(StatusVersionPB(), timeout=1).alive)
            self.assertFalse(work.done())
            release.set()
            work.result(timeout=2)
        finally:
            release.set()
            channel.close()
            server.stop(0).wait()

    def _make_status_stub(self, worker_status=None, error=None, done=True):
        stub = MagicMock()
        stub.GetWorkerStatus.future.return_value = FakeGrpcFuture(
            response=worker_status, error=error, done=done
        )
        return stub

    def _make_server(self, stubs, min_healthy_workers=0):
        load_balancer = LoadBalancer(list(stubs.keys()))
        connection_pool = MagicMock()
        connection_pool.get_stub.side_effect = lambda addr: stubs[addr]
        return VitProxyRpcServer(
            load_balancer, connection_pool, min_healthy_workers=min_healthy_workers
        )

    def test_recovery_refresh_restores_forwarding_after_all_workers_fail(self):
        stubs = {
            addr: self._make_status_stub(WorkerStatusPB(role="VIT", alive=True))
            for addr in ("a", "b")
        }
        for stub in stubs.values():
            stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
                error=RpcUnavailable()
            )
        server = self._make_server(stubs)
        with self.assertRaises(grpc.RpcError) as raised:
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())
        self.assertEqual(raised.exception.code(), grpc.StatusCode.UNAVAILABLE)
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])
        for stub in stubs.values():
            stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
                response=MultimodalOutputPB()
            )
        self.assertEqual(
            server.refresh_worker_health(only_unhealthy=True), {"a": True, "b": True}
        )
        self.assertIsInstance(
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext()),
            MultimodalOutputPB,
        )

    def test_background_recovery_probes_only_unhealthy_workers(self):
        healthy = self._make_status_stub(WorkerStatusPB(role="VIT", alive=True))
        recovered = self._make_status_stub(WorkerStatusPB(role="VIT", alive=True))
        server = self._make_server({"healthy": healthy, "recovered": recovered})
        server.load_balancer.set_worker_alive("recovered", False)
        proxy = VitProxyServer(["healthy", "recovered"], 0)
        proxy.proxy_servicer = server
        with patch.object(proxy._recovery_stop, "wait", return_value=True):
            proxy._recover_unhealthy_workers()
        healthy.GetWorkerStatus.future.assert_not_called()
        recovered.GetWorkerStatus.future.assert_called_once()
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["healthy", "recovered"]
        )

    def test_proxy_starts_with_no_worker_assumed_ready(self):
        proxy = VitProxyServer(["a", "b"], 0)
        self.assertEqual(proxy.load_balancer.get_alive_worker_addresses(), [])

    def test_http_health_recovers_lb_and_uses_threshold(self):
        from rtp_llm.multimodal.vit_proxy_start_server import create_proxy_app

        stubs = {
            addr: self._make_status_stub(WorkerStatusPB(role="VIT", alive=True))
            for addr in ("a", "b")
        }
        server = self._make_server(stubs)
        for addr in stubs:
            server.load_balancer.set_worker_alive(addr, False)
        proxy = MagicMock()
        proxy.proxy_servicer = server
        proxy.min_healthy_workers = server.min_healthy_workers
        app = create_proxy_app(proxy, list(stubs), [])
        endpoint = next(
            route.endpoint for route in app.routes if route.path == "/health"
        )
        self.assertEqual(asyncio.run(endpoint()), {"status": "ok"})
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["a", "b"])
        stubs["b"].GetWorkerStatus.future.return_value = FakeGrpcFuture(
            error=RpcUnavailable()
        )
        # N=2, default threshold 1: one healthy worker is sufficient.
        self.assertEqual(asyncio.run(endpoint()), {"status": "ok"})
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["a"])
        stubs["a"].GetWorkerStatus.future.return_value = FakeGrpcFuture(
            error=RpcUnavailable()
        )
        self.assertEqual(asyncio.run(endpoint()).status_code, 503)

    def test_late_probe_success_does_not_erase_new_forwarding_failure(self):
        stub = self._make_status_stub(done=False)
        future = stub.GetWorkerStatus.future.return_value
        server = self._make_server({"worker": stub})
        results = queue.Queue()
        server._subscribe_status_probe("worker", StatusVersionPB(), 1.0, results)
        stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=RpcUnavailable()
        )
        with self.assertRaises(grpc.RpcError) as raised:
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())
        self.assertEqual(raised.exception.code(), grpc.StatusCode.UNAVAILABLE)
        future.complete(response=WorkerStatusPB(role="VIT", alive=True))
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])
        self.assertIsNone(results.get_nowait().worker_status)

    def test_late_probe_failure_does_not_erase_new_forwarding_success(self):
        stub = self._make_status_stub(done=False)
        future = stub.GetWorkerStatus.future.return_value
        stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"worker": stub})
        results = queue.Queue()
        server._subscribe_status_probe("worker", StatusVersionPB(), 1.0, results)
        server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())
        future.complete(error=RpcUnavailable())
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["worker"])
        # The stale dead probe result must not leak to subscribers either: the
        # newer forwarding success supersedes it.
        self.assertIsNone(results.get_nowait().worker_status)

        # Health reporting follows the load balancer's versioned verdict
        # instead of under-reporting from the stale probe result. A fresh
        # status probe observes the healthy worker again.
        def fresh_alive_future(*args, **kwargs):
            return FakeGrpcFuture(response=WorkerStatusPB(role="VIT", alive=True))

        stub.GetWorkerStatus.future.side_effect = fresh_alive_future
        self.assertEqual(server.refresh_worker_health(timeout_s=0.05), {"worker": True})

    def test_probe_success_after_forwarding_success_keeps_healthy_ticket(self):
        # Under continuous forwarding load every completion event bumps the
        # health version, so probes systematically lose their version CAS. A
        # healthy probe response that agrees with the load balancer must still
        # reach subscribers: voiding it would flap the gRPC quorum below
        # min_healthy_workers until FlexLB retires the endpoint after three
        # consecutive failures.
        stub = self._make_status_stub(done=False)
        future = stub.GetWorkerStatus.future.return_value
        stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"worker": stub})
        results = queue.Queue()
        server._subscribe_status_probe("worker", StatusVersionPB(), 1.0, results)
        server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())
        future.complete(response=WorkerStatusPB(role="VIT", alive=True))
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["worker"])
        healthy = results.get_nowait().worker_status
        self.assertIsNotNone(healthy)
        self.assertTrue(healthy.alive)

    def test_apply_worker_observation_reports_whether_the_write_applied(self):
        balancer = LoadBalancer(["worker"])
        self.assertEqual(
            balancer.apply_worker_observation("worker", False), (True, False)
        )
        # Unknown workers never apply.
        self.assertEqual(
            balancer.apply_worker_observation("missing", True), (False, False)
        )
        # A superseded expected_version write does not apply and reports the
        # current alive state instead.
        self.assertEqual(
            balancer.apply_worker_observation("worker", True, expected_version=0),
            (False, False),
        )
        # A fresh versioned write applies.
        self.assertEqual(
            balancer.apply_worker_observation("worker", True, expected_version=1),
            (True, True),
        )
        self.assertEqual(balancer.get_alive_worker_addresses(), ["worker"])

    def test_shutdown_cancels_probe_and_prevents_new_probe_or_late_revival(self):
        stub = self._make_status_stub(done=False)
        future = stub.GetWorkerStatus.future.return_value
        server = self._make_server({"worker": stub})
        server.load_balancer.set_worker_alive("worker", False)
        server._subscribe_status_probe("worker", StatusVersionPB(), 1.0, queue.Queue())
        server.cancel_status_probes()
        self.assertTrue(future.cancelled)
        future.complete(response=WorkerStatusPB(role="VIT", alive=True))
        self.assertEqual(server.refresh_worker_health(), {"worker": False})
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])
        stub.GetWorkerStatus.future.assert_called_once()

    def test_http_and_grpc_use_the_same_default_or_explicit_threshold(self):
        from rtp_llm.multimodal.vit_proxy_start_server import create_proxy_app

        for configured, healthy, expected in (
            (0, 0, False),
            (0, 1, True),
            (0, 2, True),
            (0, 3, True),
            (1, 1, True),
            (6, 5, False),
            (6, 6, True),
        ):
            with self.subTest(configured=configured, healthy=healthy):
                stubs = {
                    str(i): self._make_status_stub(
                        WorkerStatusPB(role="VIT", alive=i < healthy)
                    )
                    for i in range(6)
                }
                server = self._make_server(stubs, min_healthy_workers=configured)
                proxy = MagicMock()
                proxy.proxy_servicer = server
                proxy.min_healthy_workers = server.min_healthy_workers
                app = create_proxy_app(proxy, list(stubs), [])
                endpoint = next(r.endpoint for r in app.routes if r.path == "/health")
                response = asyncio.run(endpoint())
                if expected:
                    self.assertEqual(response, {"status": "ok"})
                else:
                    self.assertEqual(response.status_code, 503)
                context = FakeContext()
                status = server.GetWorkerStatus(StatusVersionPB(), context)
                self.assertEqual(status.alive, expected)
                self.assertEqual(
                    context.code, None if expected else grpc.StatusCode.UNAVAILABLE
                )
                cache_context = FakeContext()
                server.GetCacheStatus(CacheVersionPB(), cache_context)
                self.assertEqual(cache_context.code, context.code)

    def test_default_threshold_keeps_degraded_service_majority_is_opt_in(self):
        # Default (configured 0) resolves to 1: any surviving worker keeps the
        # aggregate endpoint alive so FlexLB keeps routing to it — a default
        # ceil(N/2) quorum would retire a still-serving endpoint and fail all
        # multimodal requests with NO_VIT_WORKER/ROUTE_ERROR. Majority
        # arbitration only applies when explicitly configured.
        for count, healthy, default_expected, majority, majority_expected in (
            (5, 2, True, 3, False),
            (5, 3, True, 3, True),
            (5, 1, True, 3, False),
            (5, 0, False, 3, False),
            (9, 4, True, 5, False),
            (9, 5, True, 5, True),
            (9, 3, True, 5, False),
        ):
            with self.subTest(count=count, healthy=healthy):
                stubs = {
                    str(i): self._make_status_stub(
                        WorkerStatusPB(role="VIT", alive=i < healthy)
                    )
                    for i in range(count)
                }
                server = self._make_server(stubs)
                self.assertEqual(server.min_healthy_workers, 1)
                self.assertEqual(
                    server.GetWorkerStatus(StatusVersionPB(), FakeContext()).alive,
                    default_expected,
                )
                majority_server = self._make_server(stubs, min_healthy_workers=majority)
                self.assertEqual(majority_server.min_healthy_workers, majority)
                context = FakeContext()
                status = majority_server.GetWorkerStatus(StatusVersionPB(), context)
                self.assertEqual(status.alive, majority_expected)
                self.assertEqual(
                    context.code,
                    None if majority_expected else grpc.StatusCode.UNAVAILABLE,
                )

    def test_http_empty_worker_list_is_unhealthy(self):
        from rtp_llm.multimodal.vit_proxy_start_server import create_proxy_app

        app = create_proxy_app(MagicMock(), [], [])
        endpoint = next(r.endpoint for r in app.routes if r.path == "/health")
        self.assertEqual(asyncio.run(endpoint()).status_code, 503)

    def test_http_recovery_and_grpc_share_first_probe_deadline(self):
        from rtp_llm.multimodal.vit_proxy_start_server import create_proxy_app

        for http_first in (False, True):
            with self.subTest(http_first=http_first):
                stub = self._make_status_stub(done=False)
                pending = stub.GetWorkerStatus.future.return_value
                server = self._make_server({"worker": stub})
                server.load_balancer.set_worker_alive("worker", False)
                proxy = MagicMock(proxy_servicer=server, min_healthy_workers=1)
                app = create_proxy_app(proxy, ["worker"], [])
                endpoint = next(r.endpoint for r in app.routes if r.path == "/health")
                first_subscribed = threading.Event()
                all_subscribed = threading.Event()
                subscribe_lock = threading.Lock()
                subscriber_count = 0
                original_subscribe = server._subscribe_status_probe

                def subscribe(*args, **kwargs):
                    nonlocal subscriber_count
                    original_subscribe(*args, **kwargs)
                    with subscribe_lock:
                        subscriber_count += 1
                        first_subscribed.set()
                        if subscriber_count == 4:
                            all_subscribed.set()

                calls = [
                    lambda: server.refresh_worker_health(only_unhealthy=True),
                    lambda: asyncio.run(endpoint()),
                    lambda: server.GetWorkerStatus(StatusVersionPB(), FakeContext()),
                    lambda: server.GetCacheStatus(CacheVersionPB(), FakeContext()),
                ]
                if http_first:
                    calls[0], calls[1] = calls[1], calls[0]
                with patch.object(
                    server, "_subscribe_status_probe", side_effect=subscribe
                ):
                    with futures.ThreadPoolExecutor(max_workers=4) as executor:
                        results = [executor.submit(calls[0])]
                        try:
                            self.assertTrue(first_subscribed.wait(1))
                            results.extend(executor.submit(call) for call in calls[1:])
                            self.assertTrue(all_subscribed.wait(1))
                            stub.GetWorkerStatus.future.assert_called_once()
                            timeout = stub.GetWorkerStatus.future.call_args.kwargs[
                                "timeout"
                            ]
                            expected = 2.0 if http_first else 1.0
                            self.assertGreater(timeout, expected - 0.2)
                            self.assertLessEqual(timeout, expected)
                        finally:
                            pending.complete(
                                response=WorkerStatusPB(role="VIT", alive=True)
                            )
                        for result in results:
                            result.result(timeout=1)
                self.assertEqual(
                    server.load_balancer.get_alive_worker_addresses(), ["worker"]
                )

    def test_http_health_has_one_total_deadline_for_all_workers(self):
        from rtp_llm.multimodal.vit_proxy_start_server import create_proxy_app

        stubs = {str(i): self._make_status_stub(done=False) for i in range(6)}
        server = self._make_server(stubs)
        proxy = MagicMock(proxy_servicer=server, min_healthy_workers=3)
        app = create_proxy_app(proxy, list(stubs), [])
        endpoint = next(r.endpoint for r in app.routes if r.path == "/health")
        start = time.monotonic()
        try:
            response = asyncio.run(endpoint())
            elapsed = time.monotonic() - start
            self.assertEqual(response.status_code, 503)
            self.assertGreaterEqual(elapsed, 1.8)
            self.assertLess(elapsed, 3.0)
            for stub in stubs.values():
                stub.GetWorkerStatus.future.assert_called_once()
                self.assertLessEqual(
                    stub.GetWorkerStatus.future.call_args.kwargs["timeout"], 2
                )
        finally:
            server.cancel_status_probes()

    def test_stop_wakes_recovery_before_closing_pool_without_cancel_callback(self):
        stub = self._make_status_stub(done=False)
        pending = stub.GetWorkerStatus.future.return_value
        # Transport cancellation may finish asynchronously; shutdown must not
        # rely on the completion callback to wake health subscribers.
        pending.cancel = MagicMock(return_value=True)
        server = self._make_server({"worker": stub})
        server.load_balancer.set_worker_alive("worker", False)
        proxy = VitProxyServer(["worker"], 0)
        proxy.proxy_servicer = server
        proxy.connection_pool = server.connection_pool
        entered = threading.Event()
        original_subscribe = server._subscribe_status_probe

        def subscribe(*args, **kwargs):
            original_subscribe(*args, **kwargs)
            entered.set()

        proxy.connection_pool.close_all.side_effect = lambda: self.assertFalse(
            proxy._recovery_thread.is_alive()
        )
        with patch.object(server, "_subscribe_status_probe", side_effect=subscribe):
            proxy._recovery_thread = threading.Thread(
                target=proxy._recover_unhealthy_workers
            )
            proxy._recovery_thread.start()
            try:
                self.assertTrue(entered.wait(1))
                start = time.monotonic()
                proxy.stop()
                self.assertLess(time.monotonic() - start, 0.5)
                proxy.connection_pool.close_all.assert_called_once()
                pending.cancel.assert_called_once()
                pending.complete(response=WorkerStatusPB(role="VIT", alive=True))
                self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])
            finally:
                proxy.stop()

    def test_callback_registration_failure_removes_probe_and_allows_retry(self):
        failed_future = FakeGrpcFuture(done=False)
        failed_future.add_done_callback = MagicMock(
            side_effect=RuntimeError("callback registration failed")
        )
        recovered_status = WorkerStatusPB(role="VIT", alive=True, status_version=2)
        recovered_future = FakeGrpcFuture(done=False)
        stub = MagicMock()
        stub.GetWorkerStatus.future.side_effect = [failed_future, recovered_future]
        server = self._make_server({"worker": stub})

        failed_results = queue.Queue()
        server._subscribe_status_probe("worker", StatusVersionPB(), 1.0, failed_results)

        self.assertEqual(failed_results.get_nowait(), ("worker", None, False))
        self.assertNotIn("worker", server._status_probes)
        self.assertTrue(failed_future.cancelled)

        recovered_results = queue.Queue()
        server._subscribe_status_probe(
            "worker", StatusVersionPB(), 1.0, recovered_results
        )
        self.assertIn("worker", server._status_probes)
        recovered_future.complete(response=recovered_status)

        worker_address, worker_status, worker_timed_out = recovered_results.get_nowait()
        self.assertEqual(worker_address, "worker")
        self.assertEqual(worker_status, recovered_status)
        self.assertFalse(worker_timed_out)
        self.assertNotIn("worker", server._status_probes)
        self.assertEqual(stub.GetWorkerStatus.future.call_count, 2)

    @patch(
        "rtp_llm.server.vit_proxy_server._WorkerStatusProbe.subscribe",
        side_effect=RuntimeError("subscribe failed"),
    )
    def test_subscription_failure_removes_new_probe(self, _):
        failed_future = FakeGrpcFuture(done=False)
        stub = MagicMock()
        stub.GetWorkerStatus.future.return_value = failed_future
        server = self._make_server({"worker": stub})
        completed_results = queue.Queue()

        server._subscribe_status_probe(
            "worker", StatusVersionPB(), 1.0, completed_results
        )

        self.assertEqual(completed_results.get_nowait(), ("worker", None, False))
        self.assertNotIn("worker", server._status_probes)
        self.assertTrue(failed_future.cancelled)

    def test_worker_status_is_alive_when_default_half_is_met(self):
        dead_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )
        server = self._make_server({"dead": dead_stub, "live": live_stub})
        context = FakeContext()

        response = server.GetWorkerStatus(StatusVersionPB(), context)

        self.assertEqual(response.role, "VIT")
        self.assertTrue(response.alive)
        self.assertEqual(context.code, None)

    def test_worker_status_continues_after_timeout_with_parallel_probe(self):
        timeout_stub = self._make_status_stub(error=RpcDeadlineExceeded())
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="", alive=True, status_version=2)
        )
        server = self._make_server({"timeout": timeout_stub, "live": live_stub})
        context = FakeContext(time_remaining_values=[1.0])

        response = server.GetWorkerStatus(StatusVersionPB(), context)

        self.assertTrue(response.alive)
        self.assertEqual(response.role, "VIT")
        self.assertEqual(context.code, None)
        first_timeout = timeout_stub.GetWorkerStatus.future.call_args.kwargs["timeout"]
        second_timeout = live_stub.GetWorkerStatus.future.call_args.kwargs["timeout"]
        self.assertGreater(first_timeout, 0)
        self.assertLessEqual(first_timeout, STATUS_CHECK_TIMEOUT_SEC)
        self.assertGreater(second_timeout, 0)
        self.assertLessEqual(second_timeout, STATUS_CHECK_TIMEOUT_SEC)

    @patch("rtp_llm.server.vit_proxy_server.STATUS_CHECK_TIMEOUT_SEC", 0.5)
    def test_worker_probe_timeout_is_independent_from_caller_deadline(self):
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )
        server = self._make_server({"live": live_stub})

        response = server.GetWorkerStatus(
            StatusVersionPB(), FakeContext(time_remaining_values=[0.1])
        )

        self.assertTrue(response.alive)
        self.assertEqual(
            live_stub.GetWorkerStatus.future.call_args.kwargs["timeout"], 0.5
        )

    @patch("rtp_llm.server.vit_proxy_server.STATUS_CHECK_TIMEOUT_SEC", 0.01)
    def test_worker_status_parallel_probe_reaches_late_live_worker(self):
        stubs = {}
        pending_futures = []
        for i in range(8):
            pending_future = FakeGrpcFuture(done=False)
            pending_futures.append(pending_future)
            stub = MagicMock()
            stub.GetWorkerStatus.future.return_value = pending_future
            stubs[f"slow-{i}"] = stub
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="", alive=True, status_version=3)
        )
        stubs["live"] = live_stub
        server = self._make_server(stubs, min_healthy_workers=1)
        context = FakeContext(time_remaining_values=[1.0])

        response = server.GetWorkerStatus(StatusVersionPB(), context)

        self.assertTrue(response.alive)
        self.assertEqual(response.role, "VIT")
        self.assertEqual(context.code, None)
        for pending_future in pending_futures:
            self.assertFalse(pending_future.cancelled)
            pending_future.complete(response=WorkerStatusPB(role="VIT", alive=False))
        live_stub.GetWorkerStatus.future.assert_called_once()
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["live"])

    @patch("rtp_llm.server.vit_proxy_server.STATUS_CHECK_TIMEOUT_SEC", 0.5)
    def test_worker_status_returns_before_slow_probe_finishes(
        self,
    ):
        slow_future = FakeGrpcFuture(done=False)
        slow_stub = MagicMock()
        slow_stub.GetWorkerStatus.future.return_value = slow_future
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="", alive=True, status_version=3)
        )
        server = self._make_server({"slow": slow_stub, "live": live_stub})
        context = FakeContext(time_remaining_values=[10.0])

        start_time = time.monotonic()
        response = server.GetWorkerStatus(StatusVersionPB(), context)
        elapsed_s = time.monotonic() - start_time

        self.assertTrue(response.alive)
        self.assertLess(elapsed_s, 0.1)
        self.assertFalse(slow_future.cancelled)
        self.assertEqual(context.code, None)

        slow_future.complete(error=RpcDeadlineExceeded())

        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["live"])

    def test_worker_status_checks_workers_marked_unhealthy(self):
        dead_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )
        server = self._make_server({"dead": dead_stub, "live": live_stub})
        server.load_balancer.set_worker_alive("dead", False)
        server.load_balancer.set_worker_alive("live", False)

        response = server.GetWorkerStatus(StatusVersionPB(), FakeContext())

        self.assertTrue(response.alive)
        dead_stub.GetWorkerStatus.future.assert_called_once()
        live_stub.GetWorkerStatus.future.assert_called_once()
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["live"])

    def test_worker_status_updates_all_completed_workers_before_returning(self):
        first_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=1)
        )
        recovered_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )
        server = self._make_server({"first": first_stub, "recovered": recovered_stub})
        server.load_balancer.set_worker_alive("first", False)
        server.load_balancer.set_worker_alive("recovered", False)

        response = server.GetWorkerStatus(StatusVersionPB(), FakeContext())

        self.assertTrue(response.alive)
        first_stub.GetWorkerStatus.future.assert_called_once()
        recovered_stub.GetWorkerStatus.future.assert_called_once()
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["first", "recovered"]
        )

    def test_worker_status_updates_slow_worker_after_early_return(self):
        recovered_future = FakeGrpcFuture(done=False)
        recovered_stub = MagicMock()
        recovered_stub.GetWorkerStatus.future.return_value = recovered_future
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=1)
        )
        server = self._make_server({"recovered": recovered_stub, "live": live_stub})
        server.load_balancer.set_worker_alive("recovered", False)

        response = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        recovered_future.complete(
            response=WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )

        self.assertTrue(response.alive)
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["recovered", "live"]
        )

    def test_worker_status_reuses_inflight_probe(self):
        slow_future = FakeGrpcFuture(done=False)
        slow_stub = MagicMock()
        slow_stub.GetWorkerStatus.future.return_value = slow_future
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=1)
        )
        server = self._make_server({"slow": slow_stub, "live": live_stub})

        self.assertTrue(
            server.GetWorkerStatus(
                StatusVersionPB(latest_cache_version=1), FakeContext()
            ).alive
        )
        self.assertTrue(
            server.GetWorkerStatus(
                StatusVersionPB(latest_cache_version=2), FakeContext()
            ).alive
        )

        slow_stub.GetWorkerStatus.future.assert_called_once()
        slow_future.complete(response=WorkerStatusPB(role="VIT", alive=False))
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["live"])

    def test_worker_status_is_unavailable_when_no_worker_is_alive(self):
        stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        server = self._make_server({"dead": stub})
        context = FakeContext()

        response = server.GetWorkerStatus(StatusVersionPB(), context)

        self.assertFalse(response.alive)
        self.assertEqual(context.code, grpc.StatusCode.UNAVAILABLE)

    @patch("rtp_llm.server.vit_proxy_server.STATUS_CHECK_TIMEOUT_SEC", 0.01)
    def test_worker_status_is_deadline_exceeded_when_status_probe_times_out(self):
        pending_future = FakeGrpcFuture(done=False)
        stub = MagicMock()
        stub.GetWorkerStatus.future.return_value = pending_future
        server = self._make_server({"slow": stub})
        context = FakeContext(time_remaining_values=[1.0])

        response = server.GetWorkerStatus(StatusVersionPB(), context)

        self.assertFalse(response.alive)
        self.assertEqual(context.code, grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertIn("status check timed out", context.details)
        self.assertFalse(pending_future.cancelled)
        pending_future.complete(error=RpcDeadlineExceeded())
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), [])

    def test_cache_status_is_ok_when_threshold_is_met(self):
        stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=1)
        )
        server = self._make_server({"live": stub})
        context = FakeContext()

        response = server.GetCacheStatus(CacheVersionPB(), context)

        self.assertIsInstance(response, CacheStatusPB)
        self.assertEqual(context.code, None)

    def test_cache_status_is_unavailable_when_no_worker_is_alive(self):
        stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        server = self._make_server({"dead": stub})
        context = FakeContext()

        response = server.GetCacheStatus(CacheVersionPB(), context)

        self.assertIsInstance(response, CacheStatusPB)
        self.assertEqual(context.code, grpc.StatusCode.UNAVAILABLE)

    def test_cache_status_is_deadline_exceeded_when_worker_times_out(self):
        stub = self._make_status_stub(error=RpcDeadlineExceeded())
        server = self._make_server({"slow": stub})
        context = FakeContext(time_remaining_values=[1.0])

        response = server.GetCacheStatus(CacheVersionPB(), context)

        self.assertIsInstance(response, CacheStatusPB)
        self.assertEqual(context.code, grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertIn("status check timed out", context.details)

    def test_status_check_works_with_generated_grpc_stub_timeout(self):
        worker = StatusOnlyVitWorker(
            WorkerStatusPB(role="", alive=True, status_version=3)
        )
        grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        add_MultimodalRpcServiceServicer_to_server(worker, grpc_server)
        port = grpc_server.add_insecure_port("127.0.0.1:0")
        grpc_server.start()
        worker_address = f"127.0.0.1:{port}"
        connection_pool = WorkerConnectionPool([worker_address])
        server = VitProxyRpcServer(LoadBalancer([worker_address]), connection_pool)
        context = FakeContext()

        try:
            response = server.GetWorkerStatus(
                StatusVersionPB(latest_cache_version=11), context
            )
        finally:
            connection_pool.close_all()
            grpc_server.stop(0)

        self.assertTrue(response.alive)
        self.assertEqual(response.role, "VIT")
        self.assertEqual(context.code, None)
        self.assertEqual(worker.requests[0].latest_cache_version, 11)


class VitProxyRecoveryIntegrationTest(TestCase):
    def test_background_recovers_real_grpc_worker_without_external_health_calls(self):
        available = threading.Event()
        available.set()

        class Worker(MultimodalRpcServiceServicer):
            def GetWorkerStatus(self, request, context):
                return WorkerStatusPB(role="VIT", alive=available.is_set())

            def RemoteMultimodalEmbedding(self, request, context):
                if not available.is_set():
                    context.abort(grpc.StatusCode.UNAVAILABLE, "worker restarting")
                return MultimodalOutputPB()

        worker_server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        add_MultimodalRpcServiceServicer_to_server(Worker(), worker_server)
        port = worker_server.add_insecure_port("127.0.0.1:0")
        worker_server.start()
        address = f"127.0.0.1:{port}"
        proxy = VitProxyServer([address], 0)

        def wait_until_ready():
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if proxy.load_balancer.get_alive_worker_addresses() == [address]:
                    return
                time.sleep(0.01)
            self.fail("background recovery did not restore the worker")

        with patch(
            "rtp_llm.server.vit_proxy_server.WORKER_RECOVERY_INTERVAL_SEC", 0.05
        ):
            try:
                proxy.start()
                wait_until_ready()
                available.clear()
                with self.assertRaises(grpc.RpcError) as raised:
                    proxy.proxy_servicer.RemoteMultimodalEmbedding(
                        MultimodalInputsPB(), FakeContext()
                    )
                self.assertEqual(raised.exception.code(), grpc.StatusCode.UNAVAILABLE)
                self.assertEqual(proxy.load_balancer.get_alive_worker_addresses(), [])
                available.set()
                # No HTTP or aggregate gRPC status request triggers this recovery.
                wait_until_ready()
                self.assertIsInstance(
                    proxy.proxy_servicer.RemoteMultimodalEmbedding(
                        MultimodalInputsPB(), FakeContext()
                    ),
                    MultimodalOutputPB,
                )
            finally:
                proxy.stop()
                worker_server.stop(0).wait(timeout=2)
        self.assertFalse(proxy._recovery_thread.is_alive())
        self.assertEqual(proxy.connection_pool.channels, {})


class VitProxyRpcServerForwardingTest(TestCase):
    def _make_status_stub(self, worker_status=None, error=None, done=True):
        stub = MagicMock()
        stub.GetWorkerStatus.future.return_value = FakeGrpcFuture(
            response=worker_status, error=error, done=done
        )
        return stub

    def _make_server(self, stubs, min_healthy_workers=0):
        load_balancer = LoadBalancer(list(stubs.keys()))
        connection_pool = MagicMock()
        connection_pool.get_stub.side_effect = lambda addr: stubs[addr]
        return VitProxyRpcServer(
            load_balancer, connection_pool, min_healthy_workers=min_healthy_workers
        )

    def test_status_health_is_used_by_forwarding(self):
        dead_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        live_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )
        dead_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=AssertionError(
                "unhealthy worker should not receive forwarded requests"
            )
        )
        live_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"dead": dead_stub, "live": live_stub})

        status = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        response = server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())

        self.assertTrue(status.alive)
        self.assertIsInstance(response, MultimodalOutputPB)
        dead_stub.RemoteMultimodalEmbedding.future.assert_not_called()
        live_stub.RemoteMultimodalEmbedding.future.assert_called_once()

    def test_forwarding_retry_marks_failed_worker_unhealthy(self):
        failed_stub = MagicMock()
        failed_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=RpcUnavailable()
        )
        live_stub = MagicMock()
        live_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"failed": failed_stub, "live": live_stub})

        response = server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())

        self.assertIsInstance(response, MultimodalOutputPB)
        failed_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        live_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        self.assertEqual(server.load_balancer.get_alive_worker_addresses(), ["live"])

    @patch(
        "rtp_llm.server.vit_proxy_server.time.monotonic",
        side_effect=[100.0, 100.0, 103.0],
    )
    def test_forwarding_retries_share_one_timeout_budget(self, _):
        failed_stub = MagicMock()
        failed_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=RpcUnavailable()
        )
        live_stub = MagicMock()
        live_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"failed": failed_stub, "live": live_stub})
        server.default_rpc_timeout_seconds = 5.0

        response = server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())

        self.assertIsInstance(response, MultimodalOutputPB)
        self.assertEqual(
            failed_stub.RemoteMultimodalEmbedding.future.call_args.kwargs["timeout"],
            5.0,
        )
        self.assertEqual(
            live_stub.RemoteMultimodalEmbedding.future.call_args.kwargs["timeout"], 2.0
        )

    @patch(
        "rtp_llm.server.vit_proxy_server.time.monotonic",
        side_effect=[100.0, 100.0, 106.0],
    )
    def test_forwarding_stops_retry_when_timeout_budget_is_exhausted(self, _):
        failed_stub = MagicMock()
        failed_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=RpcUnavailable()
        )
        live_stub = MagicMock()
        live_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"failed": failed_stub, "live": live_stub})
        server.default_rpc_timeout_seconds = 5.0
        context = FakeContext()

        with self.assertRaises(RuntimeError):
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), context)

        self.assertEqual(context.code, grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertIn("forwarding timeout exhausted", context.details)
        failed_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        live_stub.RemoteMultimodalEmbedding.future.assert_not_called()

    def test_forwarding_uses_latest_status_probe_result(self):
        failed_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=False, status_version=1)
        )
        recovered_stub = self._make_status_stub(
            WorkerStatusPB(role="VIT", alive=True, status_version=2)
        )
        recovered_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"failed": failed_stub, "recovered": recovered_stub})
        server.load_balancer.set_worker_alive("failed", False)
        server.load_balancer.set_worker_alive("recovered", False)

        context = FakeContext()
        with self.assertRaises(RuntimeError):
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), context)
        self.assertEqual(context.code, grpc.StatusCode.UNAVAILABLE)
        self.assertIn("No healthy VIT worker behind proxy", context.details)
        failed_stub.RemoteMultimodalEmbedding.future.assert_not_called()
        recovered_stub.RemoteMultimodalEmbedding.future.assert_not_called()

        status = server.GetWorkerStatus(StatusVersionPB(), FakeContext())
        response = server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())

        self.assertTrue(status.alive)
        self.assertIsInstance(response, MultimodalOutputPB)
        recovered_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["recovered"]
        )

    def test_forwarding_without_healthy_worker_returns_unavailable_grpc_status(self):
        worker_address = "dead"
        load_balancer = LoadBalancer([worker_address])
        load_balancer.set_worker_alive(worker_address, False)
        connection_pool = MagicMock()
        server = VitProxyRpcServer(load_balancer, connection_pool)
        grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        add_MultimodalRpcServiceServicer_to_server(server, grpc_server)
        port = grpc_server.add_insecure_port("127.0.0.1:0")
        grpc_server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = MultimodalRpcServiceStub(channel)

        try:
            with self.assertRaises(grpc.RpcError) as error:
                stub.RemoteMultimodalEmbedding(MultimodalInputsPB(), timeout=1)
        finally:
            channel.close()
            grpc_server.stop(0)

        self.assertEqual(error.exception.code(), grpc.StatusCode.UNAVAILABLE)
        self.assertIn("No healthy VIT worker behind proxy", error.exception.details())
        connection_pool.get_stub.assert_not_called()

    def test_forwarding_non_rpc_exception_does_not_retry_or_mark_unhealthy(self):
        failed_stub = MagicMock()
        failed_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=ValueError("bad request")
        )
        live_stub = MagicMock()
        live_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"failed": failed_stub, "live": live_stub})

        with self.assertRaises(ValueError):
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())

        failed_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        live_stub.RemoteMultimodalEmbedding.future.assert_not_called()
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["failed", "live"]
        )

    def test_exhausted_failover_preserves_last_worker_error(self):
        error = RpcUnavailable()
        wire = ErrorDetailsPB(
            error_code=907, error_message="worker unavailable"
        ).SerializeToString()
        error.trailing_metadata = lambda: (
            ("grpc-status-details-bin", wire),
            (VIT_ERROR_REPORTED_METADATA_KEY, "1"),
        )
        worker = MagicMock()
        worker.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=error
        )
        server = self._make_server({"worker": worker})
        context = RpcBoundaryFakeContext()
        with self.assertRaises(AbortCalled):
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), context)
        self.assertEqual(context.code, grpc.StatusCode.UNAVAILABLE)
        self.assertEqual(context.details, error.details())
        self.assertEqual(
            context.trailing_metadata, (("grpc-status-details-bin", wire),)
        )
        worker.RemoteMultimodalEmbedding.future.assert_called_once()

    def test_forwarding_deadline_does_not_retry_or_mark_unhealthy(self):
        timeout_stub = MagicMock()
        timeout_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=RpcDeadlineExceeded()
        )
        live_stub = MagicMock()
        live_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB()
        )
        server = self._make_server({"timeout": timeout_stub, "live": live_stub})

        with self.assertRaises(RpcDeadlineExceeded):
            server.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())

        timeout_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        live_stub.RemoteMultimodalEmbedding.future.assert_not_called()
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["timeout", "live"]
        )

    def test_forwarding_overload_returns_resource_exhausted_grpc_status(self):
        """A worker's RESOURCE_EXHAUSTED (overload) must reach the external client
        as RESOURCE_EXHAUSTED through the real gRPC framework — not downgraded to
        UNKNOWN — and must NOT retry another worker or mark the worker unhealthy."""
        overloaded_stub = MagicMock()
        worker_error = RpcResourceExhausted()
        worker_details = ErrorDetailsPB(
            error_code=int(ExceptionType.CONCURRENCY_LIMIT_ERROR),
            error_message=worker_error.details(),
        ).SerializeToString()
        worker_error.trailing_metadata = lambda: (
            ("grpc-status-details-bin", worker_details),
            (VIT_ERROR_REPORTED_METADATA_KEY, "1"),
        )
        overloaded_stub.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            error=worker_error
        )
        load_balancer = LoadBalancer(["overloaded"])
        connection_pool = MagicMock()
        connection_pool.get_stub.side_effect = lambda addr: overloaded_stub
        server = VitProxyRpcServer(load_balancer, connection_pool)

        grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        add_MultimodalRpcServiceServicer_to_server(server, grpc_server)
        port = grpc_server.add_insecure_port("127.0.0.1:0")
        grpc_server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = MultimodalRpcServiceStub(channel)

        try:
            with self.assertRaises(grpc.RpcError) as error:
                stub.RemoteMultimodalEmbedding(MultimodalInputsPB(), timeout=5)
        finally:
            channel.close()
            grpc_server.stop(0)

        self.assertEqual(error.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
        metadata = dict(error.exception.trailing_metadata())
        self.assertEqual(metadata["grpc-status-details-bin"], worker_details)
        self.assertNotIn(VIT_ERROR_REPORTED_METADATA_KEY, metadata)
        overloaded_stub.RemoteMultimodalEmbedding.future.assert_called_once()
        self.assertEqual(
            server.load_balancer.get_alive_worker_addresses(), ["overloaded"]
        )


class VitRpcControlTest(TestCase):
    def test_worker_reports_unhealthy_when_engine_stops(self):
        engine = MagicMock()
        engine.is_alive.return_value = False
        worker = MultimodalRpcServer(engine)

        status = worker.GetWorkerStatus(StatusVersionPB(), FakeContext())

        self.assertFalse(status.alive)

    @patch("rtp_llm.multimodal.transport.base.kmonitor.report")
    def test_saturated_embedding_pool_keeps_control_rpcs_responsive(self, report):
        started = threading.Event()
        release = threading.Event()
        features = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        hashes = torch.tensor([21, 34], dtype=torch.int32)

        def run_embedding(*args, **kwargs):
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not unblock the embedding")
            return [MMEmbeddingRes([features], feature_hashes=[hashes])]

        engine = MagicMock()
        engine.get_embedding_result.side_effect = run_embedding
        engine.is_alive.return_value = True
        worker = MultimodalRpcServer(engine)
        server = create_rpc_server(max_workers=1)
        add_MultimodalRpcServiceServicer_to_server(worker, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            rpc = channel.unary_unary(
                "/MultimodalRpcService/RemoteMultimodalEmbedding",
                request_serializer=MultimodalInputsPB.SerializeToString,
            )
            try:
                pending = rpc.future(MultimodalInputsPB(), timeout=20)
                self.assertTrue(started.wait(5))
                stub = MultimodalRpcServiceStub(channel)
                status = stub.GetWorkerStatus(StatusVersionPB(), timeout=3)
                self.assertTrue(status.alive)
                lease = ReleaseLeasePB(lease_id=["lease-1"])
                lease_threads = []

                def release_lease(request):
                    lease_threads.append(threading.current_thread().name)

                with patch.object(
                    worker._transport, "release", side_effect=release_lease
                ) as release_rpc:
                    stub.ReleaseRdmaLease(lease, timeout=3)
                    release_rpc.assert_called_once_with(lease)
                self.assertEqual(len(lease_threads), 1)
                self.assertTrue(lease_threads[0].startswith("vit-lease"))
                self.assertFalse(pending.done())
                release.set()
                payload = pending.result(timeout=5)
                expected = trans_output(
                    MMEmbeddingRes([features], feature_hashes=[hashes])
                )
                self.assertEqual(payload, expected.SerializeToString())
                wire_size_calls = [
                    call.args
                    for call in report.call_args_list
                    if call.args[0] == GaugeMetrics.VIT_RPC_RESPONSE_BYTES_METRIC
                ]
                self.assertEqual(
                    wire_size_calls,
                    [
                        (
                            GaugeMetrics.VIT_RPC_RESPONSE_BYTES_METRIC,
                            len(payload),
                            {"source": "vit_server", "transport": "bytes"},
                        )
                    ],
                )
            finally:
                release.set()
                server.stop(0).wait(timeout=5)


class RuntimeExceptionStatusTest(TestCase):
    def test_normal_worker_errors_are_reported_once_through_real_grpc_proxy(self):
        class NormalFailingEngine:
            report_vit_error = MMProcessEngine.report_vit_error

            def get_embedding_result(self, *args, **kwargs):
                error = (
                    FtRuntimeException(self.error_type, "embedding failed")
                    if isinstance(self.error_type, ExceptionType)
                    else self.error_type("embedding failed")
                )
                if self.report_before_raise:
                    self.report_vit_error(error)
                raise error

        engine = NormalFailingEngine()
        worker_server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        add_MultimodalRpcServiceServicer_to_server(
            MultimodalRpcServer(engine), worker_server
        )
        worker_port = worker_server.add_insecure_port("127.0.0.1:0")
        worker_server.start()
        worker_address = f"127.0.0.1:{worker_port}"
        worker_channel = grpc.insecure_channel(worker_address)
        worker_stub = MultimodalRpcServiceStub(worker_channel)
        connection_pool = MagicMock()
        connection_pool.get_stub.return_value = worker_stub
        proxy = VitProxyRpcServer(LoadBalancer([worker_address]), connection_pool)
        proxy_server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        add_MultimodalRpcServiceServicer_to_server(proxy, proxy_server)
        proxy_port = proxy_server.add_insecure_port("127.0.0.1:0")
        proxy_server.start()
        proxy_channel = grpc.insecure_channel(f"127.0.0.1:{proxy_port}")
        proxy_stub = MultimodalRpcServiceStub(proxy_channel)
        request = MultimodalInputsPB()
        request.multimodal_inputs.add(
            multimodal_url="data:image/png;base64,iVBORwD/", multimodal_type=1
        )
        cases = (
            (
                MMSchedulerOverloadError,
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "[CONCURRENCY_LIMIT_ERROR] embedding failed",
            ),
            (
                MMSchedulerTimeoutError,
                grpc.StatusCode.DEADLINE_EXCEEDED,
                "[GENERATE_TIMEOUT] embedding failed",
            ),
            (
                MMSchedulerRequestTooLargeError,
                grpc.StatusCode.INVALID_ARGUMENT,
                "[MM_WRONG_FORMAT_ERROR] embedding failed",
            ),
            (
                TimeoutError,
                grpc.StatusCode.DEADLINE_EXCEEDED,
                "[GENERATE_TIMEOUT] embedding failed",
            ),
            (
                RuntimeError,
                grpc.StatusCode.INTERNAL,
                "[MM_PROCESS_ERROR] RuntimeError: embedding failed",
            ),
        ) + tuple(
            (code, status, f"[{code.name}] embedding failed")
            for code, status in (
                (ExceptionType.INVALID_PARAMS, grpc.StatusCode.INVALID_ARGUMENT),
                (ExceptionType.TRAFFIC_LIMIT_ERROR, grpc.StatusCode.RESOURCE_EXHAUSTED),
                (ExceptionType.MM_LONG_PROMPT_ERROR, grpc.StatusCode.INVALID_ARGUMENT),
                (
                    ExceptionType.MM_IMAGE_PIXEL_LIMIT_EXCEEDED,
                    grpc.StatusCode.INVALID_ARGUMENT,
                ),
                (ExceptionType.MM_DOWNLOAD_FAILED, grpc.StatusCode.INTERNAL),
                (ExceptionType.UNSAFE_INPUT_CONTENT, grpc.StatusCode.PERMISSION_DENIED),
                (ExceptionType.CANCELLED_ERROR, grpc.StatusCode.CANCELLED),
            )
        )
        try:
            for error_type, status, details in cases:
                for report_before_raise in (False, True):
                    with self.subTest(
                        error_type=getattr(error_type, "__name__", str(error_type)),
                        report_before_raise=report_before_raise,
                    ):
                        engine.error_type = error_type
                        engine.report_before_raise = report_before_raise
                        with patch("rtp_llm.metrics.kmonitor.report") as report:
                            with self.assertRaises(grpc.RpcError) as direct_error:
                                worker_stub.RemoteMultimodalEmbedding(
                                    request, timeout=5
                                )
                            self.assertEqual(direct_error.exception.code(), status)
                            self.assertEqual(direct_error.exception.details(), details)
                            self.assertIn(
                                (VIT_ERROR_REPORTED_METADATA_KEY, "1"),
                                direct_error.exception.trailing_metadata(),
                            )
                            self.assertEqual(
                                [
                                    call.args[1]
                                    for call in report.call_args_list
                                    if call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
                                ],
                                [1],
                            )
                            report.reset_mock()
                            with self.assertRaises(grpc.RpcError) as proxy_error:
                                proxy_stub.RemoteMultimodalEmbedding(request, timeout=5)
                            self.assertEqual(proxy_error.exception.code(), status)
                            self.assertEqual(proxy_error.exception.details(), details)
                            typed_codes = {
                                MMSchedulerOverloadError: ExceptionType.CONCURRENCY_LIMIT_ERROR,
                                MMSchedulerTimeoutError: ExceptionType.GENERATE_TIMEOUT,
                                MMSchedulerRequestTooLargeError: ExceptionType.MM_WRONG_FORMAT_ERROR,
                                TimeoutError: ExceptionType.GENERATE_TIMEOUT,
                                RuntimeError: ExceptionType.MM_PROCESS_ERROR,
                            }
                            expected_type = (
                                error_type
                                if isinstance(error_type, ExceptionType)
                                else typed_codes.get(error_type)
                            )
                            if expected_type is not None:
                                for received in (
                                    direct_error.exception,
                                    proxy_error.exception,
                                ):
                                    wire = dict(received.trailing_metadata())
                                    parsed = ErrorDetailsPB.FromString(
                                        wire["grpc-status-details-bin"]
                                    )
                                    self.assertEqual(parsed.error_code, expected_type)
                                    self.assertEqual(
                                        parsed.error_message, details.split("] ", 1)[1]
                                    )
                            self.assertEqual(
                                [
                                    call.args[1]
                                    for call in report.call_args_list
                                    if call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
                                ],
                                [1],
                            )
                            self.assertNotIn(
                                (VIT_ERROR_REPORTED_METADATA_KEY, "1"),
                                proxy_error.exception.trailing_metadata(),
                            )
        finally:
            proxy_channel.close()
            proxy_server.stop(0).wait()
            worker_channel.close()
            worker_server.stop(0).wait()

    def test_runtime_exception_mapping_is_applied_at_rpc_boundary(self):
        cases = (
            (ExceptionType.MM_WRONG_FORMAT_ERROR, grpc.StatusCode.INVALID_ARGUMENT),
            (ExceptionType.MM_LONG_PROMPT_ERROR, grpc.StatusCode.INVALID_ARGUMENT),
            (ExceptionType.MM_NOT_SUPPORTED_ERROR, grpc.StatusCode.INVALID_ARGUMENT),
            (ExceptionType.TRAFFIC_LIMIT_ERROR, grpc.StatusCode.RESOURCE_EXHAUSTED),
            (ExceptionType.GENERATE_TIMEOUT, grpc.StatusCode.DEADLINE_EXCEEDED),
            (ExceptionType.CANCELLED_ERROR, grpc.StatusCode.CANCELLED),
            (ExceptionType.MM_PROCESS_ERROR, grpc.StatusCode.INTERNAL),
        )

        for exception_type, expected_status in cases:
            with self.subTest(exception_type=exception_type):
                error = FtRuntimeException(exception_type, "test failure")
                context = RpcBoundaryFakeContext()
                with patch("rtp_llm.server.vit_rpc_server.kmonitor.report") as report:
                    with self.assertRaises(AbortCalled):
                        server = MultimodalRpcServer(FailingEngine(error))
                        server.RemoteMultimodalEmbedding(MultimodalInputsPB(), context)

                self.assertEqual(context.code, expected_status)
                self.assertTrue(context.details.startswith(f"[{exception_type.name}]"))
                reasons = [
                    call.args[2].get("reason")
                    for call in report.call_args_list
                    if len(call.args) >= 3 and "reason" in call.args[2]
                ]
                self.assertIn(f"runtime_{exception_type.category.value}", reasons)

    def test_scheduler_errors_have_stable_multimodal_codes(self):
        cases = (
            (
                MMSchedulerOverloadError("overloaded"),
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                ExceptionType.CONCURRENCY_LIMIT_ERROR,
            ),
            (
                MMSchedulerTimeoutError("timed out"),
                grpc.StatusCode.DEADLINE_EXCEEDED,
                ExceptionType.GENERATE_TIMEOUT,
            ),
            (
                MMSchedulerRequestTooLargeError("too large"),
                grpc.StatusCode.INVALID_ARGUMENT,
                ExceptionType.MM_WRONG_FORMAT_ERROR,
            ),
        )

        for error, expected_status, expected_type in cases:
            with self.subTest(error=type(error).__name__):
                context = RpcBoundaryFakeContext()
                with patch("rtp_llm.server.vit_rpc_server.kmonitor.report"):
                    with self.assertRaises(AbortCalled):
                        server = MultimodalRpcServer(FailingEngine(error))
                        server.RemoteMultimodalEmbedding(MultimodalInputsPB(), context)

                self.assertEqual(context.code, expected_status)
                self.assertTrue(context.details.startswith(f"[{expected_type.name}]"))
                wire = dict(context.trailing_metadata)
                parsed = ErrorDetailsPB.FromString(wire["grpc-status-details-bin"])
                self.assertEqual(parsed.error_code, expected_type)
                self.assertEqual(parsed.error_message, str(error))
                self.assertEqual(wire[VIT_ERROR_REPORTED_METADATA_KEY], "1")


def _rdma_slot(lease_id: str) -> MMRdmaSlotPB:
    slot = MMRdmaSlotPB()
    slot.rdma_descriptor.lease_id = lease_id
    return slot


class MMOutputProxyRouterTest(TestCase):
    @patch("rtp_llm.server.vit_proxy_server.kmonitor.report")
    def test_release_is_forwarded_to_workers_that_created_handles(self, _mock_report):
        load_balancer = MagicMock()
        load_balancer.worker_addresses = ["worker-a", "worker-b"]
        load_balancer.get_worker.side_effect = ["worker-a", "worker-b"]
        connection_pool = MagicMock()
        stub_a = MagicMock()
        stub_b = MagicMock()
        connection_pool.get_stub.side_effect = lambda address: {
            "worker-a": stub_a,
            "worker-b": stub_b,
        }[address]
        stub_a.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=MultimodalOutputPB(output_rdma_slots=[_rdma_slot("handle-a")])
        )
        response_b = MultimodalOutputPB()
        response_b.output_rdma_slots.add().CopyFrom(_rdma_slot("handle-b-1"))
        response_b.output_rdma_slots.add().CopyFrom(_rdma_slot("handle-b-2"))
        stub_b.RemoteMultimodalEmbedding.future.return_value = FakeGrpcFuture(
            response=response_b
        )

        servicer = VitProxyRpcServer(load_balancer, connection_pool)
        servicer.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())
        servicer.RemoteMultimodalEmbedding(MultimodalInputsPB(), FakeContext())
        servicer.ReleaseRdmaLease(
            ReleaseLeasePB(lease_id=["handle-a", "handle-b-1", "handle-b-2"]),
            FakeContext(),
        )

        request_a = stub_a.ReleaseRdmaLease.call_args.args[0]
        request_b = stub_b.ReleaseRdmaLease.call_args.args[0]
        self.assertEqual(list(request_a.lease_id), ["handle-a"])
        self.assertEqual(list(request_b.lease_id), ["handle-b-1", "handle-b-2"])
        self.assertGreater(stub_a.ReleaseRdmaLease.call_args.kwargs["timeout"], 0)
        self.assertLessEqual(stub_a.ReleaseRdmaLease.call_args.kwargs["timeout"], 1.0)
        self.assertGreater(stub_b.ReleaseRdmaLease.call_args.kwargs["timeout"], 0)
        self.assertLessEqual(stub_b.ReleaseRdmaLease.call_args.kwargs["timeout"], 1.0)

    @patch("rtp_llm.multimodal.transport.proxy_router.kmonitor.report")
    def test_handle_collision_is_fail_closed(self, report):
        connection_pool = MagicMock()
        router = MMOutputProxyRouter(connection_pool)
        response = MultimodalOutputPB(output_rdma_slots=[_rdma_slot("same")])

        router.record_receipt("worker-a", response)
        router.record_receipt("worker-b", response)
        with self.assertRaisesRegex(ValueError, "conflicting owners"):
            router.release(ReleaseLeasePB(lease_id=["same"]), FakeContext([1.0]))

        connection_pool.get_stub.assert_not_called()
        reasons = [
            call.args[2].get("reason")
            for call in report.call_args_list
            if len(call.args) > 2
        ]
        self.assertIn("rdma_handle_collision", reasons)
        self.assertIn("release_handle_collision", reasons)

    @patch("rtp_llm.multimodal.transport.proxy_router.kmonitor.report")
    def test_release_deadline_exhaustion_skips_workers(self, report):
        connection_pool = MagicMock()
        router = MMOutputProxyRouter(connection_pool)
        router.record_receipt(
            "worker", MultimodalOutputPB(output_rdma_slots=[_rdma_slot("handle")])
        )

        with self.assertRaises(TimeoutError):
            router.release(ReleaseLeasePB(lease_id=["handle"]), FakeContext([0.0]))

        connection_pool.get_stub.assert_not_called()
        reasons = [
            call.args[2].get("reason")
            for call in report.call_args_list
            if len(call.args) > 2
        ]
        self.assertIn("release_deadline_exhausted", reasons)

    def test_unknown_expired_and_repeated_handles_are_idempotent(self):
        connection_pool = MagicMock()
        router = MMOutputProxyRouter(connection_pool)
        router._handle_routes["expired"] = ("worker-a", 0.0, 1)
        router._handle_generations["expired"] = 1

        with patch(
            "rtp_llm.multimodal.transport.proxy_router.time.monotonic",
            return_value=1000.0,
        ):
            request = ReleaseLeasePB(lease_id=["unknown", "expired"])
            router.release(request, MagicMock())
            router.release(request, MagicMock())

        connection_pool.get_stub.assert_not_called()

    def test_one_worker_failure_does_not_prevent_other_release(self):
        connection_pool = MagicMock()
        stub_b = MagicMock()

        def get_stub(address):
            if address == "worker-a":
                raise RuntimeError("worker-a unavailable")
            return stub_b

        connection_pool.get_stub.side_effect = get_stub
        router = MMOutputProxyRouter(connection_pool)
        router.record_receipt(
            "worker-a",
            MultimodalOutputPB(output_rdma_slots=[_rdma_slot("handle-a")]),
        )
        router.record_receipt(
            "worker-b",
            MultimodalOutputPB(output_rdma_slots=[_rdma_slot("handle-b")]),
        )

        with self.assertRaisesRegex(RuntimeError, "not acknowledged"):
            router.release(
                ReleaseLeasePB(lease_id=["handle-a", "handle-b"]), MagicMock()
            )

        forwarded = stub_b.ReleaseRdmaLease.call_args.args[0]
        self.assertEqual(list(forwarded.lease_id), ["handle-b"])
        self.assertIn("handle-a", router._handle_routes)
        self.assertNotIn("handle-b", router._handle_routes)

    def test_duplicate_handles_are_forwarded_once(self):
        connection_pool = MagicMock()
        stub = MagicMock()
        connection_pool.get_stub.return_value = stub
        router = MMOutputProxyRouter(connection_pool)
        router.record_receipt(
            "worker",
            MultimodalOutputPB(output_rdma_slots=[_rdma_slot("handle")]),
        )

        router.release(
            ReleaseLeasePB(lease_id=["handle", "handle", "handle"]),
            FakeContext([1.0]),
        )

        request = stub.ReleaseRdmaLease.call_args.args[0]
        self.assertEqual(list(request.lease_id), ["handle"])
        self.assertEqual(stub.ReleaseRdmaLease.call_count, 1)

    def test_failed_concurrent_release_does_not_restore_an_acknowledged_route(self):
        entered, resume = threading.Event(), threading.Event()
        pool = MagicMock()

        def fail_first(request, timeout):
            if not entered.is_set():
                entered.set()
                resume.wait(2)
                raise RuntimeError("lost acknowledgement")

        pool.get_stub.return_value.ReleaseRdmaLease.side_effect = fail_first
        router = MMOutputProxyRouter(pool)
        router.record_receipt(
            "a", MultimodalOutputPB(output_rdma_slots=[_rdma_slot("one")])
        )
        request = ReleaseLeasePB(lease_id=["one"])
        with futures.ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(router.release, request, FakeContext([1.0]))
            try:
                self.assertTrue(entered.wait(1))
                router.release(request, FakeContext([1.0]))
            finally:
                resume.set()
            with self.assertRaises(RuntimeError):
                first.result()
        self.assertNotIn("one", router._handle_routes)

    def test_late_release_after_route_cleanup_reaches_original_worker(self):
        pool = MagicMock()
        router = MMOutputProxyRouter(pool, worker_addresses=["a", "b"])
        router.release(ReleaseLeasePB(lease_id=["old"]), FakeContext([1.0]))
        self.assertEqual([c.args[0] for c in pool.get_stub.call_args_list], ["a", "b"])

    def test_claim_is_forwarded_only_to_the_owner(self):
        pool = MagicMock()
        router = MMOutputProxyRouter(pool)
        router.record_receipt(
            "a", MultimodalOutputPB(output_rdma_slots=[_rdma_slot("one")])
        )
        request = ReleaseLeasePB(lease_id=["one"])
        router.claim(request, FakeContext([1.0]))
        pool.get_stub.assert_called_once_with("a")
        self.assertEqual(
            pool.get_stub.return_value.ClaimRdmaLease.call_args.args, (request,)
        )
        with self.assertRaises(ValueError):
            router.claim(ReleaseLeasePB(lease_id=["unknown"]), FakeContext([1.0]))


class VitHealthThresholdTest(TestCase):
    def test_auto_threshold_and_explicit_boundaries(self):
        for n, expected in (
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (8, 1),
            (9, 1),
        ):
            with self.subTest(n=n):
                self.assertEqual(resolve_min_healthy_workers(n), expected)
                self.assertEqual(resolve_min_healthy_workers(n, 1), 1)
                self.assertEqual(resolve_min_healthy_workers(n, n), n)
        # Majority arbitration is an explicit opt-in, e.g. ceil(5/2)=3.
        self.assertEqual(resolve_min_healthy_workers(5, 3), 3)

    def test_invalid_counts_fail_instead_of_silently_clamping(self):
        for n, configured in ((0, 0), (-1, 0), (6, -1), (6, 7), (6, 1.5), (6, True)):
            with self.subTest(n=n, configured=configured), self.assertRaises(
                ValueError
            ):
                resolve_min_healthy_workers(n, configured)
        with self.assertRaises(ValueError):
            VitProxyServer([], 0)


class VitBindFailureTest(TestCase):
    @patch("rtp_llm.server.vit_proxy_server.add_MultimodalRpcServiceServicer_to_server")
    @patch("rtp_llm.server.vit_proxy_server.grpc.server")
    def test_proxy_bind_failure_does_not_start_grpc_or_recovery(self, make_server, _):
        grpc_server = make_server.return_value
        grpc_server.add_insecure_port.return_value = 0
        proxy = VitProxyServer(["worker"], 31000)
        self.addCleanup(proxy.stop)
        with self.assertRaisesRegex(RuntimeError, "Failed to bind VIT proxy"):
            proxy.start()
        grpc_server.start.assert_not_called()
        self.assertIsNone(proxy._recovery_thread)

    def test_worker_bind_failure_does_not_start_grpc(self):
        from rtp_llm.server.vit_app import VitEndpointServer

        worker = VitEndpointServer.__new__(VitEndpointServer)
        worker.mm_process_engine = MagicMock()
        worker.rpc_server = MagicMock()
        worker.rpc_server.add_insecure_port.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "Failed to bind VIT worker"):
            worker.start(31000)
        worker.rpc_server.start.assert_not_called()


if __name__ == "__main__":
    main()
