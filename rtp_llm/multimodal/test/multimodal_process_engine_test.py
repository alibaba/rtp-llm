import asyncio
import base64
import concurrent.futures
import io
import json
import os
import pickle
import sys
import threading
import time
import types
from types import SimpleNamespace
from typing import List
from unittest import TestCase, main
from unittest.mock import MagicMock, patch

import PIL
import pillow_avif
import pillow_heif
import torch
from PIL import Image, ImageFile

from rtp_llm.access_logger.access_logger import MMAccessLogger
from rtp_llm.config.exceptions import (
    AdmissionRejectReason,
    ExceptionType,
    FtRuntimeException,
)
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import (
    ProfilingDebugLoggingConfig,
    PyEnvConfigs,
    VitConfig,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MultimodalInputsPB
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal.greennet_hook import (
    GreenNetHandle,
    GreenNetProvider,
    GreenNetVerdict,
)
from rtp_llm.multimodal.media_network import MediaNetwork
from rtp_llm.multimodal.mm_error_messages import MMErr
from rtp_llm.multimodal.mm_process_engine import (
    LocalPreprocessExecutor,
    MMEmbeddingAsyncCache,
    MMEmbeddingCacheEntry,
    MMEmbeddingRes,
    MMHashKeyCache,
    MMProcessEngine,
    MMWorkItem,
    _feature_hashes_from_result,
    _prepare_batch_feature_hashes,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_mixins.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)
from rtp_llm.multimodal.multimodal_mixins.qwen2_vl.qwen2_vl_mixin import (
    Qwen2_VLImageEmbedding,
)
from rtp_llm.multimodal.multimodal_util import vit_emb_cache_
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType


class MMRequestLatencyTest(TestCase):
    """Exercise real public entrypoints without starting pools or CUDA work."""

    def setUp(self):
        self.engine = MMProcessEngine.__new__(MMProcessEngine)
        self.engine._remote_embedding_cache = None
        self.engine.report_vit_error = MagicMock()
        self.clock = 10.0
        reporter = patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
        self.report = reporter.start()
        self.addCleanup(reporter.stop)
        clock = patch(
            "rtp_llm.multimodal.mm_process_engine.time.perf_counter",
            side_effect=lambda: self.clock,
        )
        clock.start()
        self.addCleanup(clock.stop)

    def _advance(self, seconds, result=None):
        self.clock += seconds
        return result

    def _samples(self, metric=GaugeMetrics.VIT_REQUEST_RT_METRIC):
        return [
            call.args[1:]
            for call in self.report.call_args_list
            if call.args[0] == metric
        ]

    def test_cpp_includes_result_preparation_and_reports_once(self):
        position = MagicMock()
        position.cpu.side_effect = lambda: self._advance(0.25, "cpu_position")
        result = MMEmbeddingRes([], [position])
        self.engine._embed_with_greennet_sync = MagicMock(
            side_effect=lambda *a, **kw: self._advance(1.0, result)
        )
        self.assertIs(self.engine.mm_embedding_cpp([], [], [], []), result)
        self.assertEqual(result.position_ids, ["cpu_position"])
        self.assertEqual(
            self._samples(),
            [(1250.0, {"source": "mm_embedding_cpp", "status": "success"})],
        )

    def test_cpp_failure_reports_once_without_masking_original_error(self):
        for error in (ValueError("invalid"), TimeoutError("deadline")):
            with self.subTest(error=type(error).__name__):
                self.report.reset_mock()

                def fail(*args, **kwargs):
                    self._advance(0.5)
                    raise error

                self.engine._embed_with_greennet_sync = MagicMock(side_effect=fail)
                with self.assertRaises(type(error)) as raised:
                    self.engine.mm_embedding_cpp([], [], [], [])
                self.assertIs(raised.exception, error)
                self.assertEqual(
                    self._samples(),
                    [(500.0, {"source": "mm_embedding_cpp", "status": "error"})],
                )

    def test_result_wait_includes_inspection_and_all_media_not_one_sample_per_image(
        self,
    ):
        self.engine.mm_part = MagicMock()
        self.engine._raise_if_async_request_cancelled = MagicMock()
        self.engine._request_scoped_inspection = MagicMock(return_value=False)
        self.engine._greennet_enabled = MagicMock(return_value=True)
        self.engine._inspect_cached_inputs = MagicMock(
            side_effect=lambda *a, **kw: self._advance(
                0.5, GreenNetVerdict(passed=True)
            )
        )
        self.engine._hash_key_cache = MagicMock()
        self.engine._hash_key_cache.get.return_value = [torch.zeros(2)]
        entry = MagicMock()
        entry.greennet_passed = True
        entry.wait_ready.side_effect = lambda **kw: self._advance(1.0)
        entry.wait.return_value = (torch.zeros(2, 4), None)
        self.engine._claim_and_submit_async = MagicMock(
            return_value=[("a", entry), ("b", entry)]
        )
        for hashes_only in (False, True):
            with self.subTest(hashes_only=hashes_only):
                self.report.reset_mock()
                results = self.engine.get_embedding_result([], hashes_only=hashes_only)
                self.assertEqual(len(results), 2)
                metric, source = (
                    (GaugeMetrics.VIT_HASH_FILL_RT_METRIC, "hash_fill")
                    if hashes_only
                    else (
                        GaugeMetrics.VIT_REMOTE_MULTIMODAL_EMBEDDING_RT_METRIC,
                        "remote_multimodal_embedding",
                    )
                )
                self.assertEqual(self._samples(), [])
                self.assertEqual(
                    self._samples(AccMetrics.VIT_PHASE_QPS_METRIC),
                    [(1, {"source": source, "status": "success"})],
                )
                self.assertEqual(
                    self._samples(metric),
                    [(2500.0, {"source": source, "status": "success"})],
                )

    def test_result_failure_and_cancellation_are_reported(self):
        self.engine.mm_part = MagicMock()
        self.engine._raise_if_async_request_cancelled = MagicMock()
        self.engine._request_scoped_inspection = MagicMock(return_value=False)
        self.engine.cancel_queued_request = MagicMock()
        for error in (TimeoutError("queue"), concurrent.futures.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.report.reset_mock()

                def fail(*args, **kwargs):
                    self._advance(0.75)
                    raise error

                self.engine._claim_and_submit_async = MagicMock(side_effect=fail)
                with self.assertRaises((TimeoutError, FtRuntimeException)):
                    self.engine.get_embedding_result([])
                self.assertEqual(
                    self._samples(
                        GaugeMetrics.VIT_REMOTE_MULTIMODAL_EMBEDDING_RT_METRIC
                    ),
                    [
                        (
                            750.0,
                            {
                                "source": "remote_multimodal_embedding",
                                "status": "error",
                            },
                        )
                    ],
                )

    def test_frontend_and_prefill_cache_access_samples(self):
        cache = MMEmbeddingAsyncCache(0, 1024, report_metrics=True)

        def access(inputs, *, hashes_only, **kwargs):
            state, entry = cache.try_acquire(inputs[0].url)
            if state == "miss" and inputs[0].url == "ready":
                cache.complete("ready", entry, (torch.zeros(1, 2), None))
            return state

        self.engine._get_embedding_result_impl = access

        def lookup(key, hashes_only=False):
            item = MultimodalInput(
                key, MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
            )
            return self.engine.get_embedding_result([item], hashes_only=hashes_only)

        try:
            self.assertEqual(lookup("ready", True), "miss")
            self.assertEqual(lookup("ready"), "complete")
            self.assertEqual(lookup("ready", True), "complete")
            self.assertEqual(lookup("pending", True), "miss")
            self.assertEqual(lookup("pending", True), "in_progress")
            self.assertEqual(lookup("pending"), "in_progress")
            self.assertEqual(lookup("prefill_only"), "miss")
            self.assertEqual(cache.try_acquire("outside")[0], "miss")
        finally:
            cache.close()
        for metric, count in (
            (AccMetrics.VIT_EMBEDDING_CACHE_MISS_QPS_METRIC, 2),
            (AccMetrics.VIT_EMBEDDING_CACHE_HIT_QPS_METRIC, 1),
            (AccMetrics.VIT_EMBEDDING_CACHE_INFLIGHT_QPS_METRIC, 1),
            (AccMetrics.VIT_PREFILL_EMBEDDING_CACHE_MISS_QPS_METRIC, 1),
        ):
            self.assertEqual(len(self._samples(metric)), count)

    def test_async_ack_is_not_a_completed_request_sample(self):
        self.engine.mm_part = MagicMock()
        self.engine._claim_and_submit_async = MagicMock(return_value=[])
        self.assertEqual(self.engine.async_submit([]), [])
        self.assertEqual(self._samples(), [])

    def test_telemetry_failure_preserves_success_and_original_failure(self):
        result = MMEmbeddingRes([])
        self.engine._embed_with_greennet_sync = MagicMock(return_value=result)
        self.report.side_effect = RuntimeError("metrics unavailable")
        with self.assertLogs(level="ERROR"):
            self.assertIs(self.engine.mm_embedding_cpp([], [], [], []), result)
        error = ValueError("original failure")
        self.engine._embed_with_greennet_sync.side_effect = error
        with self.assertLogs(level="ERROR"):
            with self.assertRaises(ValueError) as raised:
                self.engine.mm_embedding_cpp([], [], [], [])
        self.assertIs(raised.exception, error)


class FakeMultiModalEmbeddingInterface(Qwen2_VLImageEmbedding):
    def __init__(self, config: ModelConfig = ModelConfig()):
        self.data_type = config.compute_dtype
        self.image_processor: Qwen2VLImageProcessor = (
            Qwen2VLImageProcessor.from_pretrained(
                "./rtp_llm/multimodal/test/testdata/qwen2_vl/"
            )
        )
        self.spatial_merge_size = 2

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        return torch.tensor([[0]]), None

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput], vit_config: VitConfig, **kwargs
    ):
        return mm_inputs, kwargs

    def get_preprocess_params(self):
        return {}


class PreprcoesException(Exception):
    pass


class FakeMultiModalEmbeddingInterfacePreprocessException(
    FakeMultiModalEmbeddingInterface
):
    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput], vit_config: VitConfig, **kwargs
    ):
        raise PreprcoesException(kwargs)

    def get_preprocess_params(self):
        return {"test": "hello"}


class FakeMultiModalEmbeddingInterfaceSlow(FakeMultiModalEmbeddingInterface):
    """Preprocess function that sleeps to guarantee timeout."""

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput], vit_config: VitConfig, **kwargs
    ):
        time.sleep(5)
        return mm_inputs, kwargs

    def get_preprocess_params(self):
        return {}


class FakeMultiModalEmbeddingInterfaceSlowEmbedding(FakeMultiModalEmbeddingInterface):
    """batched_embedding sleeps, to exercise the embedding-level timeout on the
    default serial scheduler path."""

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        time.sleep(0.2)
        return [(torch.tensor(0), None) for _ in data_list]


class FakeMultiModalEmbeddingInterfaceProcessCrash(FakeMultiModalEmbeddingInterface):
    """Preprocess function that crashes the worker process to trigger BrokenProcessPool."""

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput], vit_config: VitConfig, **kwargs
    ):
        os._exit(1)

    def get_preprocess_params(self):
        return {}


class FakeMultiModalEmbeddingInterfaceBadCount(FakeMultiModalEmbeddingInterface):
    """batched_embedding returns the wrong number of outputs."""

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        # One fewer than requested, to trip the count guard.
        return [(torch.tensor([[0]]), None) for _ in range(len(data_list) - 1)]


class FakeEmbeddingLengthInterface(FakeMultiModalEmbeddingInterface):
    """Return distinct token counts so request-level aggregation is testable."""

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput], vit_config: VitConfig, **kwargs
    ):
        return torch.tensor([len(mm_inputs[0].url)])

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        return [
            (torch.zeros((int(data.reshape(-1)[0]), 4)), None) for data in data_list
        ]


class FakeModel:
    def __init__(self, mm_part: MultiModalEmbeddingInterface = None):
        self.model_config = ModelConfig()
        self.model_config.mm_model_config.mm_position_ids_style = 2
        self.mm_part = mm_part


class MMProcessEngineTest(TestCase):
    def setUp(self):
        vit_emb_cache_.resize_cache(0)
        self.model = FakeModel(FakeMultiModalEmbeddingInterface())
        vit_config = VitConfig()
        # Construct one lightweight engine per running test. Direct VitConfig
        # construction does not apply the Bazel test's cache environment vars.
        vit_config.mm_cache_gpu_max_bytes = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_hash_key_cache_max_bytes = 0
        self.mm_process_engine = MMProcessEngine(
            self.model.mm_part,
            self.model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        self.addCleanup(self.mm_process_engine.stop)

    def tearDown(self):
        vit_emb_cache_.resize_cache(0)

    def test_embedding(self):
        res = self.mm_process_engine.mm_embedding_cpp(
            ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        self.assertEqual(res.embeddings, [torch.tensor(0)])
        self.assertEqual(res.position_ids, [])

        mm_input = MultimodalInput(
            "./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg",
            MMUrlType.IMAGE,
            torch.empty(0),
            MMPreprocessConfig(mm_timeout_ms=30000),
        )
        async_results = self.mm_process_engine.get_embedding_result([mm_input])
        self.assertEqual(len(async_results), 1)
        self.assertEqual(async_results[0].embeddings, [torch.tensor(0)])
        self.assertEqual(async_results[0].position_ids, [])

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_embedding_length_metric_sums_a_request(self, report):
        """A multi-image request emits one gauge containing all visual tokens."""
        model = FakeModel(FakeEmbeddingLengthInterface())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        vit_config.gpu_batch_wait_ms = 100
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        config = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        inputs = [
            MultimodalInput("a", MMUrlType.IMAGE, torch.empty(0), config),
            MultimodalInput("bb", MMUrlType.IMAGE, torch.empty(0), config),
        ]
        try:
            result = engine.mm_embedding_impl(inputs)
        finally:
            engine.stop()

        self.assertEqual(
            [embedding.shape[0] for embedding in result.embeddings], [1, 2]
        )
        lengths = [
            call.args[1]
            for call in report.call_args_list
            if call.args and call.args[0] == GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC
        ]
        self.assertEqual(lengths, [3])

        tps_lengths = [
            call.args[1]
            for call in report.call_args_list
            if call.args and call.args[0] == AccMetrics.VIT_EMBEDDING_TPS_METRIC
        ]
        self.assertEqual(tps_lengths, [3])

        image_counts = [
            call.args[1]
            for call in report.call_args_list
            if call.args and call.args[0] == GaugeMetrics.VIT_IMAGE_COUNT_METRIC
        ]
        self.assertEqual(image_counts, [2])

    def test_timeout(self):
        model = FakeModel(FakeMultiModalEmbeddingInterfaceSlow())
        vit_config = VitConfig()
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        with self.assertRaises(TimeoutError):
            engine.mm_embedding_cpp(
                ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
                [MMUrlType.IMAGE],
                [torch.empty(0)],
                [
                    [-1, -1, -1, -1, -1, -1, -1, [], 1],
                ],
            )
        engine.stop()

    def test_preprocess(self):
        model = FakeModel(FakeMultiModalEmbeddingInterfacePreprocessException())
        vit_config = VitConfig()
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        mm_process_engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        self.addCleanup(mm_process_engine.stop)
        try:
            mm_process_engine.mm_embedding_cpp(
                ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
                [MMUrlType.IMAGE],
                [torch.empty(0)],
                [
                    [-1, -1, -1, -1, -1, -1, -1, [], 30000],
                ],
            )
        except PreprcoesException as e:
            self.assertEqual(str(e), "{'test': 'hello'}")

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_error_qps_is_reported_for_preprocess_failure(self, report):
        model = FakeModel(FakeMultiModalEmbeddingInterfacePreprocessException())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        try:
            with self.assertRaises(PreprcoesException):
                engine.mm_embedding_cpp(
                    ["fake://error-qps-preprocess"],
                    [MMUrlType.IMAGE],
                    [torch.empty(0)],
                    [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
                )
        finally:
            engine.stop()

        error_reports = [
            call
            for call in report.call_args_list
            if call.args and call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
        ]
        self.assertEqual(len(error_reports), 1)

    def test_local_preprocess_mode(self):
        """LocalPreprocessExecutor path: use_local_preprocess=True bypasses the worker pool."""
        model = FakeModel(FakeMultiModalEmbeddingInterface())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        res = engine.mm_embedding_cpp(
            ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        self.assertEqual(res.embeddings, [torch.tensor(0)])
        engine.stop()

    def test_query_counter(self):
        self.assertEqual(self.mm_process_engine.get_query_num(), 0)
        self.mm_process_engine.inc_query_num()
        self.mm_process_engine.inc_query_num()
        self.assertEqual(self.mm_process_engine.get_query_num(), 2)
        self.mm_process_engine.dec_query_num()
        self.assertEqual(self.mm_process_engine.get_query_num(), 1)
        self.mm_process_engine.dec_query_num()
        self.assertEqual(self.mm_process_engine.get_query_num(), 0)

    def test_work_item_rejects_empty_inputs(self):
        with self.assertRaises(ValueError):
            MMWorkItem([])

    def test_work_item_uses_global_timeout_when_request_timeout_is_unset(self):
        preprocess_config = MMPreprocessConfig()
        mm_input = MultimodalInput(
            "", MMUrlType.IMAGE, torch.empty(0), preprocess_config
        )

        self.assertEqual(preprocess_config.mm_timeout_ms, -1)
        self.assertEqual(
            MMWorkItem([mm_input], mm_timeout_ms=123000).mm_timeout_ms, 123000
        )

    def test_work_item_uses_largest_resolved_batch_timeout(self):
        first = MultimodalInput(
            "", MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig(mm_timeout_ms=1000)
        )
        second = MultimodalInput(
            "", MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig(mm_timeout_ms=3000)
        )
        inherited = MultimodalInput(
            "", MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
        )

        self.assertEqual(
            MMWorkItem([first, second, inherited], mm_timeout_ms=2000).mm_timeout_ms,
            3000,
        )

    def test_embedding_timeout_default_path(self):
        """Default (non-gpu-batch) serial path enforces an embedding-level timeout.

        A slow batched_embedding must surface as TimeoutError rather than block the
        caller indefinitely.
        """
        model = FakeModel(FakeMultiModalEmbeddingInterfaceSlowEmbedding())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True  # fast preprocess; isolate embedding
        vit_config.mm_cache_item_num = 0  # no cache hit to short-circuit the forward
        vit_config.mm_cache_gpu_max_bytes = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        try:
            with self.assertRaises(TimeoutError):
                engine.mm_embedding_cpp(
                    ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
                    [MMUrlType.IMAGE],
                    [torch.empty(0)],
                    [[-1, -1, -1, -1, -1, -1, -1, [], 20]],
                )
        finally:
            engine.stop()

    def test_batched_embedding_count_mismatch(self):
        """Serial-mode scheduler path fails fast when batched_embedding returns wrong count."""
        model = FakeModel(FakeMultiModalEmbeddingInterfaceBadCount())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True  # local preprocess, serial scheduler
        vit_config.mm_cache_gpu_max_bytes = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        try:
            with self.assertRaises(RuntimeError):
                engine.mm_embedding_cpp(
                    ["url0", "url1"],
                    [MMUrlType.IMAGE, MMUrlType.IMAGE],
                    [torch.empty(0), torch.empty(0)],
                    [[-1, -1, -1, -1, -1, -1, -1, [], 30000]] * 2,
                )
        finally:
            engine.stop()

    def test_multimodal_cache_key_ignores_timeout(self):
        def make_input(width: int, timeout_ms: int) -> MultimodalInput:
            preprocess_config = MMPreprocessConfig(
                width, 480, 100, 1000, 2, 1, 64, [0.25, 0.75], timeout_ms
            )
            return MultimodalInput(
                "https://example.com/image.jpg",
                MMUrlType.IMAGE,
                torch.empty(0),
                preprocess_config,
            )

        self.assertEqual(
            make_input(640, 30000).cache_key(),
            make_input(640, 120000).cache_key(),
        )
        self.assertNotEqual(
            make_input(640, 30000).cache_key(),
            make_input(800, 30000).cache_key(),
        )

    def test_worker_crash_recovery(self):
        """Pool rebuilds after worker process crash and subsequent requests succeed."""
        model = FakeModel(FakeMultiModalEmbeddingInterfaceProcessCrash())
        vit_config = VitConfig()
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )

        # First call crashes the worker — should raise but pool rebuilds internally
        with self.assertRaises(Exception):
            engine.mm_embedding_cpp(
                ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
                [MMUrlType.IMAGE],
                [torch.empty(0)],
                [[-1, -1, -1, -1, -1, -1, -1, [], 5000]],
            )

        # Swap to a working mm_part so the rebuilt pool can serve requests
        working_model = FakeModel(FakeMultiModalEmbeddingInterface())
        engine.preprocess_executor.preprocess_func = (
            working_model.mm_part.preprocess_input
        )
        engine.preprocess_executor._rebuild_pool()

        # Subsequent request should succeed after pool recovery
        res = engine.mm_embedding_cpp(
            ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        self.assertEqual(res.embeddings, [torch.tensor(0)])
        engine.stop()

    def test_consecutive_timeout_triggers_rebuild(self):
        """Pool rebuilds after consecutive timeouts reach the threshold."""
        from rtp_llm.multimodal.mm_process_engine import MultiprocessPreprocessExecutor

        model = FakeModel(FakeMultiModalEmbeddingInterfaceSlow())
        vit_config = VitConfig()
        vit_config.mm_preprocess_max_workers = 2
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )

        executor = engine.preprocess_executor
        if not isinstance(executor, MultiprocessPreprocessExecutor):
            self.skipTest("Not using multiprocess executor")

        old_pool = executor.pool

        # Simulate consecutive timeouts reaching the threshold
        executor._consecutive_timeouts = executor._max_consecutive_timeouts - 1

        # This timeout should trigger a rebuild
        with self.assertRaises(TimeoutError):
            engine.mm_embedding_cpp(
                ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg"],
                [MMUrlType.IMAGE],
                [torch.empty(0)],
                [[-1, -1, -1, -1, -1, -1, -1, [], 1]],
            )

        # Pool should have been rebuilt
        self.assertIsNot(executor.pool, old_pool)
        self.assertEqual(executor._consecutive_timeouts, 0)
        engine.stop()


_DEFAULT_CONFIG = [-1, -1, -1, -1, -1, -1, -1, [], 30000]


class FakeBatchMMPart(MultiModalEmbeddingInterface):
    """mm_part returning identity-encoded (emb, pos, extra) tuples.

    Each input carries an index in its url ("fake://<i>"); embedding echoes that
    index into all three output tensors so tests can assert ordering, and counts
    embedding/batched_embedding invocations to observe cache hits and batching.
    """

    def __init__(self):
        self.embedding_calls = 0
        self.batch_sizes: List[int] = []
        self._lock = threading.Lock()

    @staticmethod
    def preprocess_input(mm_inputs, vit_config, **kwargs):
        # Carry the inputs through; embedding derives identity from the url.
        return mm_inputs, kwargs

    def get_preprocess_params(self):
        return {}

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        mm_inputs, _ = data
        idx = float(int(mm_inputs[0].url.split("://")[1]))
        with self._lock:
            self.embedding_calls += 1
        emb = torch.tensor([[idx]])  # (1, 1) -> one embedding per work item
        pos = torch.tensor([[idx]])  # (1, 1)
        extra = torch.tensor([idx])  # (1,) -> one flat extra tensor
        return emb, pos, extra

    def batched_embedding(self, data_list, mm_types, **kwargs):
        with self._lock:
            self.batch_sizes.append(len(data_list))
        return super().batched_embedding(data_list, mm_types, **kwargs)


class MMProcessEngineGpuBatchTest(TestCase):
    def setUp(self):
        # vit_emb_cache_ is a process-global; isolate it so cache state never
        # leaks between these tests (or into other test classes in the process).
        vit_emb_cache_.resize_cache(0)

    def tearDown(self):
        vit_emb_cache_.resize_cache(0)

    def _make_engine(self, **vit_overrides):
        model = FakeModel(FakeBatchMMPart())
        vit_config = VitConfig()
        vit_config.gpu_max_batch_size = 8
        # Local preprocess keeps the test in-process and deterministic.
        vit_config.use_local_preprocess = True
        # Cache off by default; the cache test opts in explicitly.
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        # Keep cache assertions deterministic; async publication has its own
        # unit tests in mm_embedding_cache_test.
        vit_config.mm_cache_async_publish = False
        for key, value in vit_overrides.items():
            setattr(vit_config, key, value)
        engine = MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )
        self.addCleanup(engine.stop)
        return engine, model.mm_part

    def _embed(self, engine, urls):
        n = len(urls)
        return engine.mm_embedding_cpp(
            urls,
            [MMUrlType.IMAGE] * n,
            [torch.empty(0)] * n,
            [list(_DEFAULT_CONFIG) for _ in range(n)],
        )

    def test_prefetch_fill_follows_configured_budget(self):
        for budget in (0, 1):
            with self.subTest(budget=budget):
                engine, _ = self._make_engine(gpu_prefetch_batches=budget)
                self.assertIs(engine._scheduler._prefetch_fill_batch, bool(budget))

    def test_gpu_batch_order_and_outputs(self):
        """Single multi-image request: emb/pos/extra preserve input order."""
        engine, _ = self._make_engine()
        urls = [f"fake://{i}" for i in range(4)]
        res = self._embed(engine, urls)

        self.assertEqual([e.item() for e in res.embeddings], [0, 1, 2, 3])
        self.assertEqual([p.item() for p in res.position_ids], [0, 1, 2, 3])
        self.assertEqual([x.item() for x in res.extra_input], [0, 1, 2, 3])

    def test_gpu_batch_multi_request(self):
        """Concurrent requests are batched yet each gets its own correct result."""
        engine, part = self._make_engine(gpu_batch_wait_ms=400, gpu_max_batch_size=16)
        n = 5
        results: List[float] = [None] * n

        def run(i: int):
            res = self._embed(engine, [f"fake://{i}"])
            results[i] = res.embeddings[0].item()

        threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(results, [0.0, 1.0, 2.0, 3.0, 4.0])
        # The wait window should let at least one forward serve >1 request.
        self.assertGreaterEqual(max(part.batch_sizes), 2)

    def test_embedding_byte_budget_is_independent_of_legacy_item_count(self):
        engine, part = self._make_engine(
            mm_cache_item_num=0,
            mm_cache_cpu_max_bytes=12,
            mm_hash_key_cache_max_bytes=4096,
        )
        # FakeBatchMMPart returns embedding, position and extra: 3 float32s.
        first = self._embed(engine, ["fake://1"])
        cached = self._embed(engine, ["fake://1"])
        self.assertEqual(part.embedding_calls, 1)
        self.assertTrue(torch.equal(first.feature_hashes[0], cached.feature_hashes[0]))
        self._embed(engine, ["fake://2"])
        self.assertEqual(engine._embedding_cache.stats()["resident_bytes"], 12)
        recomputed = self._embed(engine, ["fake://1"])
        self.assertEqual(part.embedding_calls, 3)
        self.assertEqual(recomputed.embeddings[0].item(), 1)
        self.assertTrue(
            torch.equal(first.feature_hashes[0], recomputed.feature_hashes[0])
        )

    def test_sync_and_async_cpu_hits_restore_gpu_outputs_without_recompute(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA for engine cache round trip")
        engine, part = self._make_engine(
            mm_cache_gpu_max_bytes=8,
            mm_cache_cpu_max_bytes=64,
            mm_hash_key_cache_max_bytes=4096,
        )
        embedding = part.embedding

        def gpu_embedding(data, **kwargs):
            emb, pos, extra = embedding(data, **kwargs)
            return emb.cuda(), pos, extra.cuda()

        part.embedding = gpu_embedding
        first = self._embed(engine, ["fake://1"])
        # Use the same preprocess configuration as the sync C++ entry point.
        inp = MultimodalInput(
            "fake://1",
            MMUrlType.IMAGE,
            torch.empty(0),
            MMPreprocessConfig(*_DEFAULT_CONFIG),
        )
        key = inp.cache_key()
        cached_entry = engine._embedding_cache.peek(key)
        generation = cached_entry.generation
        self._embed(engine, ["fake://2"])
        self.assertEqual(cached_entry.tier, "cpu")
        self.assertTrue(
            engine._hash_key_cache.metadata([key], engine._embedding_cache)["entries"][
                0
            ]["hit"]
        )
        sync_hit = self._embed(engine, ["fake://1"])
        self.assertEqual(part.embedding_calls, 2)
        self.assertEqual(cached_entry.tier, "gpu")
        self._embed(engine, ["fake://2"])
        self.assertEqual(cached_entry.tier, "cpu")
        async_hit = engine.get_embedding_result([inp])[0]
        self.assertEqual(part.embedding_calls, 2)
        self.assertEqual(cached_entry.generation, generation)
        for actual in (sync_hit, async_hit):
            self.assertEqual(actual.embeddings[0].device.type, "cuda")
            self.assertEqual(actual.position_ids[0].device.type, "cpu")
            self.assertEqual(actual.extra_input[0].device.type, "cuda")
            self.assertTrue(torch.equal(actual.embeddings[0], first.embeddings[0]))
            self.assertTrue(torch.equal(actual.position_ids[0], first.position_ids[0]))
            self.assertTrue(torch.equal(actual.extra_input[0], first.extra_input[0]))
            self.assertTrue(
                torch.equal(actual.feature_hashes[0], first.feature_hashes[0])
            )

    def test_sync_cache_hit_refills_evicted_hash_without_recomputing_embedding(self):
        engine, part = self._make_engine(
            mm_cache_cpu_max_bytes=4096, mm_hash_key_cache_max_bytes=4096
        )
        first = self._embed(engine, ["fake://1"])
        key = engine._hash_key_cache.keys()[0]
        entry = engine._embedding_cache.peek(key)
        engine._hash_key_cache.clear()
        cached = self._embed(engine, ["fake://1"])
        self.assertEqual(part.embedding_calls, 1)
        self.assertTrue(torch.equal(first.feature_hashes[0], cached.feature_hashes[0]))
        self.assertTrue(
            torch.equal(
                engine._hash_key_cache.get(key, entry.generation)[0],
                first.feature_hashes[0],
            )
        )
        with patch(
            "rtp_llm.multimodal.mm_work_item._feature_hashes_from_result",
            side_effect=AssertionError("refilled hashes must be reused"),
        ):
            again = self._embed(engine, ["fake://1"])
        self.assertTrue(torch.equal(again.feature_hashes[0], first.feature_hashes[0]))

    def test_hash_cache_can_be_disabled_independently(self):
        engine, part = self._make_engine(
            mm_cache_cpu_max_bytes=4096, mm_hash_key_cache_max_bytes=0
        )
        first = self._embed(engine, ["fake://1"])
        cached = self._embed(engine, ["fake://1"])
        self.assertEqual(part.embedding_calls, 1)
        self.assertEqual(engine._hash_key_cache.keys(), [])
        self.assertTrue(torch.equal(first.feature_hashes[0], cached.feature_hashes[0]))

    def test_sync_cache_hit_refills_hash_for_live_generation(self):
        engine, part = self._make_engine(
            mm_cache_cpu_max_bytes=4096, mm_hash_key_cache_max_bytes=4096
        )
        first = self._embed(engine, ["fake://1"])
        key = engine._hash_key_cache.keys()[0]
        entry = engine._embedding_cache.peek(key)
        engine._hash_key_cache.clear()

        cached = self._embed(engine, ["fake://1"])
        self.assertEqual(part.embedding_calls, 1)
        torch.testing.assert_close(cached.feature_hashes[0], first.feature_hashes[0])
        torch.testing.assert_close(
            engine._hash_key_cache.get(key, entry.generation)[0],
            first.feature_hashes[0],
        )

    def test_sync_hash_publication_failure_leaves_image_retryable(self):
        engine, part = self._make_engine(
            mm_cache_cpu_max_bytes=4096, mm_hash_key_cache_max_bytes=4096
        )
        with patch.object(
            engine._hash_key_cache,
            "put_for_entry",
            side_effect=RuntimeError("hash publication failed"),
        ):
            with self.assertRaisesRegex(Exception, "hash publication failed"):
                self._embed(engine, ["fake://1"])

        self.assertEqual(engine._hash_key_cache.keys(), [])
        retry = self._embed(engine, ["fake://1"])
        self.assertEqual(retry.embeddings[0].item(), 1)
        self.assertEqual(part.embedding_calls, 2)
        self.assertEqual(len(engine._hash_key_cache.keys()), 1)

    def test_eager_cuda_hashes_preserve_item_order_and_semantic_identity(self):
        first = MagicMock(spec=torch.Tensor, is_cuda=True, ndim=2, shape=(1, 2))
        second = MagicMock(spec=torch.Tensor, is_cuda=True, ndim=2, shape=(2, 2))
        deferred = MagicMock(spec=torch.Tensor, is_cuda=True, ndim=2, shape=(1, 2))
        first.numel.return_value = 2
        second.numel.return_value = 4
        deferred.numel.return_value = 2
        items = [SimpleNamespace(feature_hashes=None) for _ in range(4)]
        items[1].defer_feature_hashes = True
        results = [
            ([first], None, [torch.tensor([6], dtype=torch.int32)]),
            ([deferred], None),
            ([torch.ones(1, 2)], None),
            ([second], None),
        ]
        first_hash = torch.tensor([8], dtype=torch.int32)
        second_hash = torch.tensor([9, 10], dtype=torch.int32)
        module = "rtp_llm.multimodal.mm_process_engine"
        with patch(f"{module}.get_multimodal_feature_hash", return_value=first_hash):
            expected = _feature_hashes_from_result(results[0])
        with patch(
            f"{module}.get_multimodal_feature_hashes",
            return_value=[first_hash, second_hash],
        ) as batched_hash:
            _prepare_batch_feature_hashes(items, results)

        self.assertEqual(batched_hash.call_count, 1)
        inputs = batched_hash.call_args.args[0]
        self.assertIs(inputs[0], first)
        self.assertIs(inputs[1], second)
        torch.testing.assert_close(items[0].feature_hashes[0], expected[0])
        self.assertIsNone(items[1].feature_hashes)
        self.assertIsNone(items[2].feature_hashes)
        self.assertIs(items[3].feature_hashes[0], second_hash)

    def test_gpu_batch_cache_hit(self):
        """A repeated url is served from cache without a second embedding call."""
        engine, part = self._make_engine(mm_cache_cpu_max_bytes=4096)
        # tearDown restores the global cache to disabled for other tests.

        url = "fake://7"
        r1 = self._embed(engine, [url])
        r2 = self._embed(engine, [url])

        self.assertEqual(r1.embeddings[0].item(), 7)
        self.assertEqual(r2.embeddings[0].item(), 7)
        self.assertEqual(part.embedding_calls, 1)
        self.assertTrue(torch.equal(r1.feature_hashes[0], r2.feature_hashes[0]))
        from rtp_llm.ops import get_multimodal_feature_hash

        self.assertTrue(
            torch.equal(
                r1.feature_hashes[0], get_multimodal_feature_hash(r1.embeddings[0])
            )
        )
        metadata = engine._hash_key_cache.metadata(
            engine._hash_key_cache.metadata_keys(), engine._embedding_cache
        )
        self.assertEqual(len(metadata["entries"]), 1)
        self.assertEqual(
            metadata["entries"][0]["feature_hashes"], r1.feature_hashes[0].tolist()
        )
        self.assertEqual(len(engine._hash_key_cache.keys()), 1)

    def test_same_request_duplicate_waits_after_its_producer_runs(self):
        engine, part = self._make_engine(
            mm_cache_cpu_max_bytes=4096, mm_timeout_ms=1000
        )
        engine.mm_preprocess_batch_size = 1

        result = self._embed(engine, ["fake://7", "fake://7"])

        self.assertEqual([item.item() for item in result.embeddings], [7, 7])
        self.assertEqual(len(result.feature_hashes), 2)
        self.assertEqual(part.embedding_calls, 1)

    def test_cached_hashes_survive_async_and_rpc_serialization(self):
        from rtp_llm.server.vit_rpc_server import merge_embedding_results, trans_output
        from rtp_llm.utils.grpc_util import trans_tensor

        engine, part = self._make_engine(mm_cache_cpu_max_bytes=4096)
        urls = ["fake://7", "fake://9"]
        self._embed(engine, urls)
        inputs = [
            MultimodalInput(
                url,
                MMUrlType.IMAGE,
                torch.empty(0),
                MMPreprocessConfig(*_DEFAULT_CONFIG),
            )
            for url in urls
        ]
        results = engine.get_embedding_result(inputs)
        self.assertEqual(part.embedding_calls, 2)
        response = trans_output(merge_embedding_results(results))
        self.assertEqual(list(response.split_size), [1, 1])
        expected = torch.cat([r.feature_hashes[0] for r in results])
        self.assertTrue(
            torch.equal(trans_tensor(response.multimodal_feature_hash), expected)
        )


class FtRuntimeExceptionSerializationTest(TestCase):
    def test_pickle_round_trip_preserves_error(self):
        for reason in AdmissionRejectReason:
            with self.subTest(reason=reason):
                error = FtRuntimeException(
                    ExceptionType.MM_DOWNLOAD_FAILED,
                    "Failed to download multimodal content",
                    reason,
                )

                restored = pickle.loads(pickle.dumps(error))

                self.assertIsInstance(restored, FtRuntimeException)
                self.assertEqual(
                    restored.exception_type, ExceptionType.MM_DOWNLOAD_FAILED
                )
                self.assertEqual(restored.message, error.message)
                self.assertEqual(restored.admission_reject_reason, reason)
                self.assertEqual(str(restored), error.message)

    def test_remote_rpc_error_code_is_registered(self):
        self.assertEqual(ExceptionType.from_value(907), "MM_REMOTE_RPC_FAILED")
        self.assertEqual(ExceptionType(907), ExceptionType.MM_REMOTE_RPC_FAILED)


class PreprocessMetricTest(TestCase):
    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_preprocess_queue_metric_tracks_pending_tasks(self, report):
        from rtp_llm.multimodal.mm_process_engine import MultiprocessPreprocessExecutor

        class FakePool:
            def __init__(self):
                self.callbacks = []

            def apply_async(self, *args, **kwargs):
                self.callbacks.append((kwargs["callback"], kwargs["error_callback"]))
                return MagicMock(get=MagicMock(return_value=(None, 0, 0, [])))

        with patch(
            "rtp_llm.multimodal.mm_process_engine._PreprocessPool",
            return_value=FakePool(),
        ):
            executor = MultiprocessPreprocessExecutor(
                None, VitConfig(), {}, lambda *_: None
            )

        config = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        work_items = [
            MMWorkItem(
                [
                    MultimodalInput(
                        f"fake://queue-{index}",
                        MMUrlType.IMAGE,
                        torch.empty(0),
                        config,
                    )
                ],
                mm_timeout_ms=30000,
            )
            for index in range(2)
        ]

        executor.submit(work_items[0])
        executor.submit(work_items[1])
        depth_values = [
            call.args[1]
            for call in report.call_args_list
            if call.args
            and call.args[0] == GaugeMetrics.VIT_PREPROCESS_QUEUE_SIZE_METRIC
        ]
        self.assertEqual(depth_values[-1], 2)

        calls_before_completion = report.call_count
        report.reset_mock()
        executor.pool.callbacks[0][0](None)
        executor.pool.callbacks[1][1](RuntimeError("preprocess failed"))
        self.assertEqual(report.call_count, calls_before_completion)
        executor.get_result(work_items[0])
        depth_values = [
            call.args[1]
            for call in report.call_args_list
            if call.args
            and call.args[0] == GaugeMetrics.VIT_PREPROCESS_QUEUE_SIZE_METRIC
        ]
        report.assert_not_called()
        self.assertEqual(executor._pending_preprocess_tasks, set())
        self.assertTrue(all(item.preprocess_ready for item in work_items))


class FakeSlowEmbeddingInterface(FakeMultiModalEmbeddingInterface):
    """Embedding that takes a configurable delay, for testing async concurrency."""

    delay = 0.3

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        time.sleep(self.delay)
        return torch.tensor([[1]]), None


class MMWorkItemCachePublicationTest(TestCase):
    def make_item(self, embedding_bytes=4096, hash_bytes=4096, defer=False):
        embeddings = MMEmbeddingAsyncCache(
            gpu_max_bytes=0, cpu_max_bytes=embedding_bytes
        )
        hashes = MMHashKeyCache(max_bytes=hash_bytes)
        inp = MultimodalInput(
            "fake://publication",
            MMUrlType.IMAGE,
            torch.empty(0),
            MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000),
        )
        key = inp.cache_key()
        state, entry = embeddings.try_acquire(key)
        item = MMWorkItem(
            [inp],
            embedding_cache=embeddings,
            hash_key_cache=hashes,
            cache_claim=(key, entry, state),
            defer_cache_complete=defer,
        )
        item.feature_hashes = [torch.tensor([1, 2], dtype=torch.int32)]
        return item, embeddings, hashes, entry, key

    def test_deferred_publication_and_duplicate_completion(self):
        item, embeddings, hashes, entry, key = self.make_item(defer=True)
        result = (torch.ones(2, 4), None)
        with patch.object(hashes, "put_for_entry", wraps=hashes.put_for_entry) as put:
            item.complete_cache(result)
            self.assertFalse(entry.is_done)
            put.assert_not_called()
            entry.set_greennet_verdict(GreenNetVerdict(passed=True))
            item.complete_cache(result, force=True)
            self.assertTrue(entry.is_done)
            self.assertEqual(hashes.get(key, entry.generation)[0].tolist(), [1, 2])
            self.assertTrue(hashes.greennet_passed(key))
            item.complete_cache(result, force=True)
            put.assert_called_once()

    def test_failed_completion_never_publishes_hashes(self):
        item, embeddings, hashes, entry, key = self.make_item()
        with patch.object(
            embeddings, "_on_complete", side_effect=RuntimeError("storage failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "storage failed"):
                item.complete_cache((torch.ones(2, 4), None))
        with self.assertRaisesRegex(RuntimeError, "storage failed"):
            entry.wait(timeout=0)
        self.assertFalse(hashes.contains(key))

    def test_failed_or_replaced_entry_cannot_publish_hashes(self):
        for failed in (True, False):
            with self.subTest(failed=failed):
                item, embeddings, hashes, entry, key = self.make_item()
                if failed:
                    item.fail_cache(RuntimeError("inspection rejected"))
                else:
                    embeddings.remove(key)
                    _, replacement = embeddings.try_acquire(key)
                    replacement.complete((torch.ones(2, 4), None))
                    hashes.put_for_entry(
                        key, [torch.tensor([9, 8])], replacement, embeddings
                    )
                item.complete_cache((torch.ones(2, 4), None))
                self.assertIsNone(hashes.get(key, entry.generation))
                if not failed:
                    self.assertEqual(
                        hashes.get(key, replacement.generation)[0].tolist(), [9, 8]
                    )

    def test_disabled_or_oversized_cache_keeps_result_available(self):
        for embedding_bytes, hash_bytes in ((0, 4096), (8, 4096), (4096, 0), (4096, 4)):
            with self.subTest(embedding_bytes=embedding_bytes, hash_bytes=hash_bytes):
                item, embeddings, hashes, entry, key = self.make_item(
                    embedding_bytes, hash_bytes
                )
                result = (torch.ones(2, 4), None)
                item.complete_cache(result)
                self.assertTrue(torch.equal(entry.wait(timeout=0)[0], result[0]))
                self.assertEqual(item.feature_hashes[0].tolist(), [1, 2])
                self.assertFalse(hashes.contains(key))


class MMEmbeddingCacheEntryTest(TestCase):
    def test_complete_then_wait(self):
        entry = MMEmbeddingCacheEntry()
        self.assertFalse(entry.is_done)
        entry.complete("result_value")
        self.assertTrue(entry.is_done)
        self.assertEqual(entry.wait(), "result_value")

    def test_wait_blocks_until_complete(self):
        entry = MMEmbeddingCacheEntry()
        result_holder = [None]

        def setter():
            time.sleep(0.1)
            entry.complete(42)

        threading.Thread(target=setter, daemon=True).start()
        result_holder[0] = entry.wait(timeout=5.0)
        self.assertEqual(result_holder[0], 42)

    def test_wait_timeout(self):
        entry = MMEmbeddingCacheEntry()
        with self.assertRaises(TimeoutError):
            entry.wait(timeout=0.05)

    def test_fail_then_wait_raises(self):
        entry = MMEmbeddingCacheEntry()
        entry.fail(ValueError("boom"))
        self.assertTrue(entry.is_done)
        with self.assertRaises(ValueError):
            entry.wait()


class MMEmbeddingAsyncCacheTest(TestCase):
    def test_metadata_is_read_only_and_tracks_eviction(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=48)
        hash_cache = MMHashKeyCache(max_bytes=4096)
        _, first = cache.try_acquire("a")
        _, second = cache.try_acquire("b")
        hashes = [torch.tensor([-1, 2147483647], dtype=torch.int32)]
        first.complete((torch.ones(2, 4), None))
        second_hashes = [torch.tensor([7], dtype=torch.int32)]
        second.complete((torch.ones(1, 4), None))
        hash_cache.put("a", hashes, first.generation)
        hash_cache.put("b", second_hashes, second.generation)
        before = cache.stats()
        metadata = hash_cache.metadata(["a", "a", "absent"], cache)
        self.assertEqual(metadata["entries"][0]["feature_hashes"], [-1, 2147483647])
        self.assertEqual(metadata["entries"][0]["split_size"], [2])
        self.assertEqual(metadata["entries"][0], metadata["entries"][1])
        self.assertFalse(metadata["entries"][2]["hit"])
        self.assertEqual(before, cache.stats())
        # Feature hashes live in the routing-key sidecar and are not charged
        # to the embedding tensor budget.
        self.assertEqual(before["resident_bytes"], 2 * 4 * 4 + 1 * 4 * 4)
        _, third = cache.try_acquire("c")
        third.complete((torch.ones(2, 4), None))
        self.assertIsNone(cache.peek("a"))
        self.assertEqual(hash_cache.keys(), ["a", "b"])
        evicted = hash_cache.metadata(["a"], cache)["entries"][0]
        self.assertTrue(evicted["hash_hit"])
        self.assertFalse(evicted["embedding_hit"])
        cache.clear()
        self.assertEqual(hash_cache.keys(), ["a", "b"])

    def test_hash_key_cache_is_generation_aware(self):
        cache = MMHashKeyCache(max_bytes=4096)
        hashes = [torch.tensor([-1, 2147483647], dtype=torch.int32)]
        cache.put("key", hashes, "generation-1")
        self.assertTrue(cache.contains("key"))
        self.assertTrue(torch.equal(cache.get("key", "generation-1")[0], hashes[0]))
        self.assertIsNone(cache.get("key", "generation-2"))
        cache.put("key", [torch.tensor([7], dtype=torch.int32)], "generation-2")
        self.assertTrue(
            torch.equal(
                cache.get("key", "generation-2")[0],
                torch.tensor([7], dtype=torch.int32),
            )
        )

    def test_embedding_eviction_keeps_hash_key(self):
        hash_keys = MMHashKeyCache(max_bytes=4096)
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=16)
        _, first = cache.try_acquire("first")
        first.complete((torch.ones(1, 4), None))
        hash_keys.put("first", [torch.tensor([1], dtype=torch.int32)], first.generation)

        _, second = cache.try_acquire("second")
        self.assertTrue(hash_keys.contains("first"))
        self.assertTrue(
            torch.equal(
                hash_keys.get("first", first.generation)[0],
                torch.tensor([1], dtype=torch.int32),
            )
        )
        second.complete((torch.ones(1, 4), None))
        hash_keys.put(
            "second", [torch.tensor([2], dtype=torch.int32)], second.generation
        )
        self.assertEqual(hash_keys.keys(), ["first", "second"])
        metadata = hash_keys.metadata(["first"], cache)
        self.assertTrue(metadata["entries"][0]["hash_hit"])
        self.assertFalse(metadata["entries"][0]["embedding_hit"])

    def test_miss_then_complete_then_hit(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=4096)
        state, entry = cache.try_acquire("key1")
        self.assertEqual(state, "miss")
        self.assertFalse(entry.is_done)

        value = torch.tensor([[1.0, 2.0]])
        entry.complete(value)

        state2, entry2 = cache.try_acquire("key1")
        self.assertEqual(state2, "complete")
        self.assertIs(entry2, entry)
        torch.testing.assert_close(entry2.wait(), value)

    def test_in_progress_state(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=4096)
        state, entry = cache.try_acquire("key1")
        self.assertEqual(state, "miss")

        state2, entry2 = cache.try_acquire("key1")
        self.assertEqual(state2, "in_progress")
        self.assertIs(entry2, entry)

    def test_remove(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=4096)
        _, entry = cache.try_acquire("key1")
        entry.complete("v")
        cache.remove("key1")

        state, entry2 = cache.try_acquire("key1")
        self.assertEqual(state, "miss")
        self.assertIsNot(entry2, entry)

    def test_eviction(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=16)
        _, e1 = cache.try_acquire("k1")
        e1.complete(torch.tensor([1.0], dtype=torch.float64))
        _, e2 = cache.try_acquire("k2")
        e2.complete(torch.tensor([2.0], dtype=torch.float64))
        _, e3 = cache.try_acquire("k3")

        # Pending entries do not consume tensor bytes or evict completed work.
        self.assertEqual(cache.stats()["resident_bytes"], 16)
        self.assertEqual(cache.try_acquire("k3")[0], "in_progress")
        e3.complete(torch.tensor([3.0], dtype=torch.float64))
        self.assertNotIn("k1", cache._entries)
        self.assertEqual(cache.stats()["resident_entries"], 2)
        self.assertEqual(cache.stats()["resident_bytes"], 16)
        self.assertEqual(e1.wait().item(), 1.0)

    def test_resize(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=32)
        _, first = cache.try_acquire("first")
        first.complete(torch.ones(4))
        _, second = cache.try_acquire("second")
        second.complete(torch.ones(4))
        cache.resize(0, 16)
        self.assertIsNone(cache.peek("first"))
        self.assertIs(cache.peek("second"), second)
        self.assertEqual(cache.stats()["resident_bytes"], 16)

    def test_weighted_lru_evicts_by_actual_tensor_bytes(self):
        cache = MMEmbeddingAsyncCache(gpu_max_bytes=0, cpu_max_bytes=32)
        _, e1 = cache.try_acquire("k1")
        e1.complete((torch.zeros((2, 2)), None))  # 16 bytes
        _, e2 = cache.try_acquire("k2")
        e2.complete((torch.zeros((2, 2)), None))  # 16 bytes

        # Both entries fit within the byte budget.
        self.assertEqual(cache.stats()["resident_entries"], 2)
        self.assertEqual(cache.try_acquire("k1")[0], "complete")

        _, e3 = cache.try_acquire("k3")
        e3.complete((torch.zeros((2, 2)), None))

        # k1 was touched, so k2 is the least-recently-used completed entry.
        self.assertNotIn("k2", cache._entries)
        self.assertIn("k1", cache._entries)
        self.assertIn("k3", cache._entries)
        stats = cache.stats()
        self.assertEqual(stats["resident_bytes"], 32)
        self.assertEqual(stats["resident_tokens"], 4)
        self.assertEqual(stats["eviction"], 1)

    def test_cache_token_metric_sums_shards_through_idle_flushes_and_eviction(self):
        from rtp_llm.metrics.emb_interval_metrics import EmbCacheTokensMetric
        from rtp_llm.multimodal import mm_embedding_cache as cache_module

        metric = EmbCacheTokensMetric(
            GaugeMetrics.VIT_EMBEDDING_CACHE_TOKENS_METRIC.value, {}
        )
        with (
            patch.object(cache_module.kmonitor, "embedding_cache_tokens", metric),
            patch.object(
                cache_module, "_native_local_cache_enabled", return_value=False
            ),
        ):
            cache = cache_module.ShardedMMEmbeddingCache(
                0, 64, shards=2, report_metrics=True
            )
            try:
                self.assertEqual(metric.fetch_reported_data()[0].value, 0)
                # Put the entries on distinct shards; a [hidden] vector contributes one token.
                tensors = (torch.zeros((2, 4)), torch.zeros(4))
                for shard, tensor in zip(cache._shards, tensors):
                    _, entry = shard.try_acquire("key")
                    entry.complete((tensor, None))
                for _ in range(2):
                    self.assertEqual(
                        [p.value for p in metric.fetch_reported_data()], [3]
                    )
                cache.try_acquire("pending")
                cache.resize(0, 0)
                self.assertEqual([p.value for p in metric.fetch_reported_data()], [0])
            finally:
                cache.close()
            self.assertEqual(metric.fetch_reported_data(), [])


class VitErrorReportingTest(TestCase):
    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_proxy_worker_reports_each_error_once(self, report):
        engine = object.__new__(MMProcessEngine)
        engine.is_proxy_mode = True
        error = RuntimeError("worker preprocessing failed")

        engine.report_vit_error(error)
        engine.report_vit_error(error)

        error_reports = [
            call
            for call in report.call_args_list
            if call.args and call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
        ]
        self.assertEqual(len(error_reports), 1)


class EmptyEmbeddingResultTest(TestCase):
    def test_empty_tensor_fails_before_any_hash_is_computed(self):
        outputs = (
            torch.empty((0, 4)),
            torch.empty((0, 2, 4)),
            torch.empty((2, 0, 4)),
            [torch.ones((2, 4)), torch.empty((0, 4))],
        )
        for output in outputs:
            with (
                self.subTest(output=output),
                patch(
                    "rtp_llm.multimodal.mm_work_item.get_multimodal_feature_hash"
                ) as hash_op,
            ):
                with self.assertRaisesRegex(ValueError, "ViT returned empty embedding"):
                    _feature_hashes_from_result((output, None))
                hash_op.assert_not_called()

    def test_scalar_tensor_fails_before_any_hash_is_computed(self):
        for output in (torch.tensor(1), [torch.ones((2, 4)), torch.tensor(1)]):
            with (
                self.subTest(output=output),
                patch(
                    "rtp_llm.multimodal.mm_work_item.get_multimodal_feature_hash"
                ) as hash_op,
            ):
                with self.assertRaisesRegex(
                    ValueError, "ViT returned scalar embedding"
                ):
                    _feature_hashes_from_result((output, None))
                hash_op.assert_not_called()


class BlockingEmbeddingCompute:
    def __init__(self):
        self.started = threading.Event()
        self.done = threading.Event()
        self.release = threading.Event()
        self.started_urls = []

    def __call__(self, mm_inputs, cache_key, entry, *args, **kwargs):
        self.started_urls.append(mm_inputs[0].url)
        self.started.set()
        self.release.wait(timeout=5)
        entry.complete((torch.tensor(0), None))
        self.done.set()


class AsyncSubmitGetEmbeddingTest(TestCase):
    def test_shared_oversized_async_embedding_keeps_approved_hash_sidecar(self):
        engine = self._make_engine()
        self.addCleanup(engine.stop)
        engine._embedding_cache.resize(0, 1)
        image = self._make_input("fake://oversized-shared")
        hashing, resume = threading.Event(), threading.Event()
        waiting = threading.Barrier(3)
        verdict = concurrent.futures.Future()
        verdict.set_result(GreenNetVerdict(passed=True))

        def compute_hashes(_result):
            hashing.set()
            if not resume.wait(5):
                raise TimeoutError("Hash computation was not released")
            return [torch.tensor([7], dtype=torch.int32)]

        with (
            patch.object(engine, "_greennet_enabled", return_value=True),
            patch.object(
                engine, "_begin_greennet", return_value=([image], verdict, None)
            ),
            patch(
                "rtp_llm.multimodal.mm_process_engine._feature_hashes_from_result",
                side_effect=compute_hashes,
            ) as hash_op,
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        ):
            try:
                engine.async_submit([image])
                self.assertTrue(hashing.wait(5))
                entry = engine._embedding_cache.peek(image.cache_key())
                wait_ready = entry.wait_ready

                def wait(*args, **kwargs):
                    waiting.wait(timeout=5)
                    return wait_ready(*args, **kwargs)

                with patch.object(entry, "wait_ready", side_effect=wait):
                    readers = [
                        pool.submit(
                            engine.get_embedding_result, [image], hashes_only=True
                        )
                        for _ in range(2)
                    ]
                    waiting.wait(timeout=5)
                    resume.set()
                    for reader in readers:
                        result = reader.result(timeout=5)
                        self.assertEqual(result[0].feature_hashes[0].tolist(), [7])
            finally:
                resume.set()
            hash_op.assert_called_once()

        key = image.cache_key()
        self.assertIsNone(engine._embedding_cache.peek(key))
        self.assertEqual(
            engine._hash_key_cache.get(key, entry.generation)[0].tolist(), [7]
        )
        self.assertTrue(engine._hash_key_cache.greennet_passed(key))

    def test_async_hash_lookup_still_populates_hash_only_cache(self):
        engine = self._make_engine()
        self.addCleanup(engine.stop)
        engine._embedding_cache.resize(0, 0)
        image = self._make_input("fake://hash-only")

        result = engine.get_embedding_result([image], hashes_only=True)

        self.assertIsNone(engine._embedding_cache.peek(image.cache_key()))
        torch.testing.assert_close(
            engine._hash_key_cache.get(image.cache_key())[0],
            result[0].feature_hashes[0],
        )

    def test_waiters_cannot_observe_ready_before_hash_publication(self):
        engine = self._make_engine()
        self.addCleanup(engine.stop)
        image = self._make_input("fake://publication-race")
        publishing, resume = threading.Event(), threading.Event()
        waiting = threading.Barrier(5)
        put = engine._hash_key_cache.put_for_entry

        def publish(*args, **kwargs):
            publishing.set()
            if not resume.wait(5):
                raise TimeoutError("Hash publisher was not released")
            return put(*args, **kwargs)

        with (
            patch.object(engine._hash_key_cache, "put_for_entry", side_effect=publish),
            patch(
                "rtp_llm.multimodal.mm_process_engine._feature_hashes_from_result",
                return_value=[torch.tensor([7], dtype=torch.int32)],
            ) as hash_op,
            concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
        ):
            try:
                engine.async_submit([image])
                self.assertTrue(publishing.wait(5))
                entry = engine._embedding_cache.peek(image.cache_key())
                self.assertFalse(entry.is_done)
                wait_ready = entry.wait_ready

                def wait(*args, **kwargs):
                    waiting.wait(timeout=5)
                    return wait_ready(*args, **kwargs)

                with patch.object(entry, "wait_ready", side_effect=wait):
                    readers = [
                        pool.submit(
                            engine.get_embedding_result, [image], hashes_only=True
                        )
                        for _ in range(4)
                    ]
                    waiting.wait(timeout=5)
                    self.assertTrue(all(not reader.done() for reader in readers))
                    resume.set()
                    self.assertEqual(
                        [
                            reader.result(timeout=5)[0].feature_hashes[0].tolist()
                            for reader in readers
                        ],
                        [[7]] * len(readers),
                    )
            finally:
                resume.set()
            hash_op.assert_called_once()

    def test_waiters_cannot_observe_ready_before_hash_publication(self):
        engine = self._make_engine()
        inp = self._make_input("fake://publication-race")
        publishing, release, all_waiting = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        waiter_lock = threading.Lock()
        waiter_count = 0
        original_put = engine._hash_key_cache.put_for_entry

        def put(*args, **kwargs):
            publishing.set()
            if not release.wait(timeout=10):
                raise TimeoutError("publisher was not released")
            return original_put(*args, **kwargs)

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
        try:
            with (
                patch.object(
                    engine._hash_key_cache, "put_for_entry", side_effect=put
                ) as publish,
                patch(
                    "rtp_llm.multimodal.mm_work_item._feature_hashes_from_result",
                    return_value=[torch.tensor([7], dtype=torch.int32)],
                ) as hash_op,
            ):
                engine.async_submit([inp])
                self.assertTrue(publishing.wait(timeout=5))
                entry = engine._embedding_cache.peek(inp.cache_key())
                self.assertIsNotNone(entry)
                self.assertFalse(entry.is_done)
                original_wait = entry.wait_ready

                def wait(*args, **kwargs):
                    nonlocal waiter_count
                    with waiter_lock:
                        waiter_count += 1
                        if waiter_count == 8:
                            all_waiting.set()
                    return original_wait(*args, **kwargs)

                with patch.object(entry, "wait_ready", side_effect=wait):
                    futures = [
                        pool.submit(
                            engine.get_embedding_result,
                            [inp],
                            hashes_only=True,
                            timeout_ms=10000,
                        )
                        for _ in range(8)
                    ]
                    self.assertTrue(all_waiting.wait(timeout=5))
                    self.assertTrue(all(not f.done() for f in futures))
                    self.assertEqual(hash_op.call_count, 1)
                    release.set()
                    results = [future.result(timeout=5) for future in futures]
                self.assertEqual(hash_op.call_count, 1)
                publish.assert_called_once()
                self.assertTrue(
                    all(r[0].feature_hashes[0].tolist() == [7] for r in results)
                )
        finally:
            release.set()
            pool.shutdown(wait=True)
            engine.stop()

    def test_empty_embedding_fails_without_publishing_cache_or_hashes(self):
        for cache_enabled in (False, True):
            for async_mode in (False, True):
                with self.subTest(cache_enabled=cache_enabled, async_mode=async_mode):
                    engine = self._make_engine()
                    if not cache_enabled:
                        engine._embedding_cache.resize(0, 0)
                        engine._hash_key_cache.resize(0)
                    inp = self._make_input("fake://empty-embedding")
                    try:
                        with (
                            patch.object(
                                engine.mm_part,
                                "batched_embedding",
                                return_value=[(torch.empty((0, 4)), None)],
                            ),
                            patch(
                                "rtp_llm.multimodal.mm_work_item.get_multimodal_feature_hash"
                            ) as hash_op,
                        ):
                            with self.assertRaisesRegex(
                                Exception, "ViT returned empty embedding"
                            ):
                                if async_mode:
                                    engine.async_submit([inp])
                                    engine.get_embedding_result([inp], timeout_ms=2000)
                                else:
                                    engine.mm_embedding_impl([inp])
                            hash_op.assert_not_called()
                            self.assertIsNone(
                                engine._embedding_cache.peek(inp.cache_key())
                            )
                            self.assertEqual(engine._hash_key_cache.keys(), [])
                    finally:
                        engine.stop()

    def test_cache_free_hash_wait_does_not_block_next_compute(self):
        """A slow result consumer must not occupy the sole compute worker."""
        engine = self._make_engine(FakeEmbeddingLengthInterface(), vit_concurrency=1)
        engine._embedding_cache.resize(0, 0)
        engine._hash_key_cache.resize(0)
        first = self._make_input("fake://first")
        second = self._make_input("fake://second")
        hashing, release, second_done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        original_compute = engine._async_compute
        hash_threads = []

        def compute(mm_inputs, *args, **kwargs):
            try:
                return original_compute(mm_inputs, *args, **kwargs)
            finally:
                if mm_inputs[0].url == second.url:
                    second_done.set()

        def hash_result(result):
            hash_threads.append(threading.current_thread().name)
            hashing.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test consumer was not released")
            return [torch.arange(result[0].shape[0], dtype=torch.int32)]

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="result-consumer"
        )
        try:
            with (
                patch.object(engine, "_async_compute", side_effect=compute),
                patch(
                    "rtp_llm.multimodal.mm_work_item._feature_hashes_from_result",
                    side_effect=hash_result,
                ) as hash_op,
            ):
                future = pool.submit(engine.get_embedding_result, [first])
                self.assertTrue(hashing.wait(timeout=2))
                engine.async_submit([second])
                self.assertTrue(second_done.wait(timeout=2))
                self.assertFalse(future.done())
                self.assertEqual(hash_op.call_count, 1)
                self.assertTrue(hash_threads[0].startswith("result-consumer"))
                release.set()
                actual = future.result(timeout=2)[0]
                self.assertEqual(
                    actual.feature_hashes[0].tolist(), list(range(len(first.url)))
                )
        finally:
            release.set()
            pool.shutdown(wait=True)
            engine.stop()

    def test_cache_free_result_orders_hash_after_producing_stream(self):
        for hashes_only in (False, True):
            with self.subTest(hashes_only=hashes_only):
                engine = self._make_engine(FakeEmbeddingLengthInterface())
                engine._embedding_cache.resize(0, 0)
                engine._hash_key_cache.resize(0)
                inp = self._make_input("fake://event")
                order = []
                producer = MagicMock()
                consumer = MagicMock()
                caller = threading.current_thread()

                def depend_on_gpu(stream):
                    self.assertIs(threading.current_thread(), caller)
                    order.append("producer-dependency")

                def wait_for_gpu():
                    self.assertIs(threading.current_thread(), caller)
                    self.assertEqual(order, ["producer-dependency", "hash"])
                    order.append("gpu-ready")

                def hash_result(result):
                    self.assertEqual(order, ["producer-dependency"])
                    self.assertIs(threading.current_thread(), caller)
                    order.append("hash")
                    return [torch.arange(len(inp.url), dtype=torch.int32)]

                producer.synchronize.side_effect = wait_for_gpu
                consumer.wait_stream.side_effect = depend_on_gpu
                try:
                    with (
                        patch(
                            "rtp_llm.multimodal.mm_work_item._current_cuda_streams",
                            return_value=[producer],
                        ) as record,
                        patch("torch.cuda.current_stream", return_value=consumer),
                        patch(
                            "rtp_llm.multimodal.mm_work_item._feature_hashes_from_result",
                            side_effect=hash_result,
                        ) as hash_op,
                    ):
                        result = engine.get_embedding_result(
                            [inp], hashes_only=hashes_only
                        )[0]
                    record.assert_called_once()
                    hash_op.assert_called_once()
                    self.assertEqual(
                        order, ["producer-dependency", "hash", "gpu-ready"]
                    )
                    self.assertEqual(len(result.embeddings), 0 if hashes_only else 1)
                    self.assertEqual(
                        result.feature_hashes[0].tolist(), list(range(len(inp.url)))
                    )
                finally:
                    engine.stop()

    def test_cache_free_sync_interface_still_returns_hashes(self):
        engine = self._make_engine(FakeEmbeddingLengthInterface())
        engine._embedding_cache.resize(0, 0)
        engine._hash_key_cache.resize(0)
        inp = self._make_input("fake://sync")
        try:
            result = engine.mm_embedding_impl([inp])
            from rtp_llm.ops import get_multimodal_feature_hash

            self.assertTrue(
                torch.equal(
                    result.feature_hashes[0],
                    get_multimodal_feature_hash(result.embeddings[0]),
                )
            )
        finally:
            engine.stop()

    def test_hashes_only_waits_on_shared_submit_and_does_not_read_cached_embeddings(
        self,
    ):
        engine = self._make_engine()
        inp = self._make_input("fake://hash-only")
        started, finish = threading.Event(), threading.Event()
        computations = []

        def compute(
            mm_inputs,
            cache_key,
            entry,
            request_id=0,
            user_id="",
            service_name="",
            external_request_id="",
            *,
            deadline,
            region=None,
            input_inspection_enabled=None,
        ):
            computations.append(cache_key)
            started.set()
            finish.wait(timeout=5)
            engine._hash_key_cache.put(
                cache_key, [torch.tensor([-1, 2], dtype=torch.int32)], entry.generation
            )
            entry.complete((torch.ones(2, 4), None))

        engine._async_compute = compute
        try:
            engine.async_submit([inp], request_id=100)
            self.assertTrue(started.wait(timeout=2))
            entry = engine._embedding_cache.peek(inp.cache_key())
            with patch.object(
                entry,
                "wait",
                side_effect=AssertionError("must not read/promote embedding"),
            ):
                finish.set()
                results = engine.get_embedding_result(
                    [inp], request_id=101, hashes_only=True
                )
                self.assertEqual(results[0].embeddings, [])
                self.assertEqual(results[0].feature_hashes[0].tolist(), [-1, 2])
            self.assertEqual(computations, [inp.cache_key()])
        finally:
            finish.set()
            engine.stop()

    def test_hashes_only_returns_computed_hashes_when_both_caches_are_disabled(self):
        engine = self._make_engine()
        engine._embedding_cache.resize(0, 0)
        engine._hash_key_cache.resize(0)
        inp = self._make_input("fake://no-cache")

        def compute(
            mm_inputs,
            cache_key,
            entry,
            request_id=0,
            user_id="",
            service_name="",
            external_request_id="",
            *,
            deadline,
            region=None,
            input_inspection_enabled=None,
        ):
            entry.complete((torch.ones(2, 4), None))

        engine._async_compute = compute
        try:
            with patch(
                "rtp_llm.multimodal.mm_work_item._feature_hashes_from_result",
                return_value=[torch.tensor([-3, 4], dtype=torch.int32)],
            ):
                result = engine.get_embedding_result([inp], hashes_only=True)[0]
            self.assertEqual(result.embeddings, [])
            self.assertEqual(result.feature_hashes[0].tolist(), [-3, 4])
            self.assertIsNone(engine._embedding_cache.peek(inp.cache_key()))
            self.assertEqual(engine._hash_key_cache.keys(), [])
        finally:
            engine.stop()

    def _make_engine(self, mm_part=None, vit_concurrency=64, vit_max_queue_size=64):
        model = FakeModel(mm_part or FakeMultiModalEmbeddingInterface())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        # These fake embeddings are CPU tensors; do not reserve production GPU pools.
        vit_config.mm_cache_gpu_max_bytes = 0
        vit_config.mm_cache_cpu_max_bytes = 1024 * 1024
        vit_config.mm_hash_key_cache_max_bytes = 1024 * 1024
        vit_config.mm_cache_async_publish = False
        vit_config.vit_concurrency = vit_concurrency
        vit_config.vit_max_queue_size = vit_max_queue_size
        return MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
        )

    def _make_input(self, url):
        return MultimodalInput(
            url,
            MMUrlType.IMAGE,
            torch.empty(0),
            MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000),
        )

    def test_async_submit_returns_keys(self):
        engine = self._make_engine()
        inp = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        keys = engine.async_submit([inp])
        self.assertEqual(len(keys), 1)
        self.assertIsInstance(keys[0], str)
        self.assertTrue(len(keys[0]) > 0)
        engine.stop()

    def test_submit_then_get(self):
        engine = self._make_engine()
        inp = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        engine.async_submit([inp])
        results = engine.get_embedding_result([inp])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].embeddings, [torch.tensor(0)])
        engine.stop()

    def test_get_without_submit_computes_synchronously(self):
        engine = self._make_engine()
        inp = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        results = engine.get_embedding_result([inp])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].embeddings, [torch.tensor(0)])
        engine.stop()

    def test_cache_hit_is_fast(self):
        engine = self._make_engine()
        inp = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        engine.get_embedding_result([inp])

        t0 = time.time()
        results = engine.get_embedding_result([inp])
        elapsed = time.time() - t0
        self.assertLess(elapsed, 0.05)
        self.assertEqual(results[0].embeddings, [torch.tensor(0)])
        engine.stop()

    def test_duplicate_submit_no_recompute(self):
        engine = self._make_engine()
        inp = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        keys1 = engine.async_submit([inp])
        keys2 = engine.async_submit([inp])
        self.assertEqual(keys1, keys2)
        engine.stop()

    def test_async_compute_concurrency_is_bounded(self):
        engine = self._make_engine(vit_concurrency=2)
        release = threading.Event()
        saturated = threading.Event()
        completed = threading.Event()
        lock = threading.Lock()
        active = 0
        max_active = 0
        completed_count = 0

        def blocked_compute(
            mm_inputs,
            cache_key,
            entry,
            request_id=0,
            user_id="",
            service_name="",
            external_request_id="",
            *,
            deadline,
            region=None,
            input_inspection_enabled=None,
        ):
            nonlocal active, max_active, completed_count
            with lock:
                active += 1
                max_active = max(max_active, active)
                if active == 2:
                    saturated.set()
            try:
                release.wait(timeout=5)
                entry.complete((torch.tensor(0), None))
            finally:
                with lock:
                    active -= 1
                    completed_count += 1
                    if completed_count == 8:
                        completed.set()

        engine._async_compute = blocked_compute
        try:
            for index in range(8):
                engine.async_submit([self._make_input(f"fake://bounded-{index}")])

            self.assertTrue(saturated.wait(timeout=2))
            time.sleep(0.1)
            self.assertEqual(max_active, 2)

            release.set()
            self.assertTrue(completed.wait(timeout=5))
            self.assertEqual(max_active, 2)
        finally:
            release.set()
            engine.stop()

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_async_compute_queue_rejects_over_capacity(self, report):
        engine = self._make_engine(vit_concurrency=1, vit_max_queue_size=1)
        release = threading.Event()
        started = threading.Event()
        completed = threading.Event()
        lock = threading.Lock()
        completed_count = 0

        def blocked_compute(
            mm_inputs,
            cache_key,
            entry,
            request_id=0,
            user_id="",
            service_name="",
            external_request_id="",
            *,
            deadline,
            region=None,
            input_inspection_enabled=None,
        ):
            nonlocal completed_count
            started.set()
            release.wait(timeout=5)
            entry.complete((torch.tensor(0), None))
            with lock:
                completed_count += 1
                if completed_count == 2:
                    completed.set()

        engine._async_compute = blocked_compute
        first = self._make_input("fake://queue-running")
        queued = self._make_input("fake://queue-waiting")
        rejected = self._make_input("fake://queue-rejected")
        try:
            # Separate requests must not share cancellation ownership.
            engine.async_submit([first], request_id=1)
            self.assertTrue(started.wait(timeout=2))
            engine.async_submit([queued], request_id=2)

            with self.assertRaises(FtRuntimeException) as raised:
                engine.async_submit([rejected], request_id=3)
            self.assertEqual(
                raised.exception.exception_type,
                ExceptionType.CONCURRENCY_LIMIT_ERROR,
            )
            self.assertIsNone(engine._embedding_cache.peek(rejected.cache_key()))
            error_reports = [
                call
                for call in report.call_args_list
                if call.args and call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
            ]
            self.assertEqual(len(error_reports), 1)

            release.set()
            self.assertTrue(completed.wait(timeout=5))
        finally:
            release.set()
            engine.stop()

    def test_cancel_request_removes_only_queued_work(self):
        engine = self._make_engine(vit_concurrency=1, vit_max_queue_size=1)
        compute = BlockingEmbeddingCompute()
        engine._async_compute = compute
        running = self._make_input("fake://cancel-running")
        queued = self._make_input("fake://cancel-queued")
        try:
            engine.async_submit([running], request_id=101)
            self.assertTrue(compute.started.wait(timeout=2))
            engine.async_submit([queued], request_id=102)
            self.assertEqual(engine.get_inflight_input_count(), 2)

            self.assertEqual(engine.cancel_queued_request(102), 1)
            self.assertIsNone(engine._embedding_cache.peek(queued.cache_key()))
            self.assertEqual(engine._async_admitted, 1)
            self.assertEqual(engine.get_inflight_input_count(), 1)
            self.assertEqual(engine.cancel_queued_request(101), 0)
            self.assertEqual(engine.get_inflight_input_count(), 1)

            compute.release.set()
            self.assertTrue(compute.done.wait(timeout=5))
            self.assertEqual(compute.started_urls, [running.url])
            running_entry = engine._embedding_cache.peek(running.cache_key())
            self.assertIsNotNone(running_entry)
            self.assertTrue(running_entry.is_done)
        finally:
            compute.release.set()
            engine.stop()

    def test_cancel_keeps_queued_work_owned_by_another_request(self):
        engine = self._make_engine(vit_concurrency=1, vit_max_queue_size=1)
        compute = BlockingEmbeddingCompute()
        engine._async_compute = compute
        running = self._make_input("fake://shared-running")
        shared = self._make_input("fake://shared-queued")
        try:
            engine.async_submit([running], request_id=201)
            self.assertTrue(compute.started.wait(timeout=2))
            engine.async_submit([shared], request_id=202)
            engine.async_submit([shared], request_id=203)
            self.assertEqual(engine.get_inflight_input_count(), 2)

            self.assertEqual(engine.cancel_queued_request(202), 0)
            self.assertEqual(engine.get_inflight_input_count(), 2)
            self.assertIsNotNone(engine._embedding_cache.peek(shared.cache_key()))
            self.assertEqual(engine.cancel_queued_request(203), 1)
            self.assertEqual(engine.get_inflight_input_count(), 1)
            self.assertIsNone(engine._embedding_cache.peek(shared.cache_key()))

            compute.release.set()
            self.assertTrue(compute.done.wait(timeout=5))
            self.assertEqual(compute.started_urls, [running.url])
        finally:
            compute.release.set()
            engine.stop()

    def test_already_cancelled_request_is_not_submitted(self):
        engine = self._make_engine(vit_concurrency=1, vit_max_queue_size=1)
        cancellation_event = threading.Event()
        cancellation_event.set()
        inp = self._make_input("fake://cancel-before-submit")
        try:
            with self.assertRaises(FtRuntimeException) as raised:
                engine.get_embedding_result(
                    [inp],
                    request_id=301,
                    cancellation_event=cancellation_event,
                )
            self.assertEqual(
                raised.exception.exception_type, ExceptionType.CANCELLED_ERROR
            )
            self.assertIsNone(engine._embedding_cache.peek(inp.cache_key()))
            self.assertEqual(engine._async_admitted, 0)
            self.assertEqual(engine.get_inflight_input_count(), 0)
        finally:
            engine.stop()

    def test_get_submits_all_inputs_before_waiting(self):
        engine = self._make_engine(vit_concurrency=2, vit_max_queue_size=0)
        release = threading.Event()
        both_started = threading.Event()
        lock = threading.Lock()
        started_count = 0
        result = None
        error = None

        def blocked_compute(
            mm_inputs,
            cache_key,
            entry,
            request_id=0,
            user_id="",
            service_name="",
            external_request_id="",
            *,
            deadline,
            region=None,
            input_inspection_enabled=None,
        ):
            nonlocal started_count
            with lock:
                started_count += 1
                if started_count == 2:
                    both_started.set()
            release.wait(timeout=5)
            entry.complete((torch.tensor([0]), None))

        def get_results():
            nonlocal result, error
            try:
                result = engine.get_embedding_result(
                    [
                        self._make_input("fake://parallel-get-0"),
                        self._make_input("fake://parallel-get-1"),
                    ]
                )
            except Exception as caught:
                error = caught

        engine._async_compute = blocked_compute
        thread = threading.Thread(target=get_results)
        try:
            thread.start()
            self.assertTrue(both_started.wait(timeout=2))
            release.set()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertIsNone(error)
            self.assertEqual(len(result), 2)
        finally:
            release.set()
            thread.join(timeout=5)
            engine.stop()

    def test_multiple_inputs_independent(self):
        engine = self._make_engine()
        inp1 = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        inp2 = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        # Same URL → same cache key
        keys = engine.async_submit([inp1, inp2])
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0], keys[1])

        results = engine.get_embedding_result([inp1, inp2])
        self.assertEqual(len(results), 2)
        engine.stop()

    def test_concurrent_get_same_key(self):
        engine = self._make_engine(FakeSlowEmbeddingInterface())
        inp = self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")
        results = [None, None]
        errors = [None, None]

        def worker(idx):
            try:
                results[idx] = engine.get_embedding_result([inp])
            except Exception as e:
                errors[idx] = e

        t0 = time.time()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        elapsed = time.time() - t0

        for e in errors:
            self.assertIsNone(e)
        for r in results:
            self.assertIsNotNone(r)
            self.assertEqual(len(r), 1)
        # Both should finish in roughly one embedding time, not two
        self.assertLess(elapsed, FakeSlowEmbeddingInterface.delay * 2)
        engine.stop()

    def test_async_and_sync_same_key_share_one_embedding(self):
        class CountingSlowEmbedding(FakeMultiModalEmbeddingInterface):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.lock = threading.Lock()

            @torch.inference_mode()
            def embedding(self, data, **kwargs):
                with self.lock:
                    self.calls += 1
                time.sleep(0.2)
                return torch.tensor([[1.0]]), None

        mm_part = CountingSlowEmbedding()
        engine = self._make_engine(mm_part)
        inp = self._make_input("fake://sync-async-dedup")

        engine.async_submit([inp])
        sync_result = engine.mm_embedding_cpp(
            [inp.url],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        async_result = engine.get_embedding_result([inp])

        self.assertEqual(mm_part.calls, 1)
        self.assertEqual(sync_result.embeddings[0].item(), 1.0)
        self.assertEqual(async_result[0].embeddings[0].item(), 1.0)
        self.assertGreaterEqual(engine._embedding_cache.stats()["inflight_dedup"], 1)
        engine.stop()

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_error_clears_cache(self, report):
        engine = self._make_engine(
            FakeMultiModalEmbeddingInterfacePreprocessException()
        )
        # Use a unique URL so the global vit_emb_cache_ won't have a hit
        # from earlier tests (which would skip preprocessing entirely).
        inp = self._make_input(
            "./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?error_test"
        )

        with self.assertRaises(PreprcoesException):
            engine.get_embedding_result([inp])

        # After error, cache entry should be removed — next call should re-attempt
        state, _ = engine._async_cache.try_acquire(inp.cache_key())
        self.assertEqual(state, "miss")
        error_reports = [
            call
            for call in report.call_args_list
            if call.args and call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
        ]
        self.assertEqual(len(error_reports), 1)
        engine.stop()

    def test_empty_url_raises(self):
        engine = self._make_engine()
        inp = self._make_input("")
        with self.assertRaises(ValueError):
            engine.async_submit([inp])
        with self.assertRaises(ValueError):
            engine.get_embedding_result([inp])
        engine.stop()


# ----------------------------------------------------------------------------
# GreenNet (content safety) integration
# ----------------------------------------------------------------------------


class _StubGreenNetHandle(GreenNetHandle):
    def __init__(self, rewritten_inputs, verdict, delay=0.0):
        self.rewritten_inputs = rewritten_inputs
        self._verdict = verdict
        self._delay = delay
        self.cancelled = False

    async def wait_result(self) -> GreenNetVerdict:
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._verdict

    def cancel(self) -> None:
        self.cancelled = True


class _StubGreenNetProvider(GreenNetProvider):
    """Records inputs and returns a programmable verdict. Optionally rewrites
    each input's url so we can assert the rewritten inputs reach ViT."""

    def __init__(self, verdict, rewrite_suffix=None, delay=0.0):
        self._verdict = verdict
        self._rewrite_suffix = rewrite_suffix
        self._delay = delay
        self.calls = 0
        self.last_handle = None
        self.request_ids = []
        self.user_ids = []
        self.input_urls = []
        self.cached_verdict_hints = []

    def is_enabled(self) -> bool:
        return True

    async def submit_sources(self, request, mm_inputs, sources):
        self.source_bytes = list(sources)
        return await self.preprocess_and_submit(request, mm_inputs)

    async def preprocess_and_submit(self, request, mm_inputs):
        self.calls += 1
        self.request_ids.append(str(request.id))
        self.user_ids.append(request.user_id)
        self.input_urls.append([mi.url for mi in mm_inputs])
        self.cached_verdict_hints.append(request.greennet_passed)
        if self._rewrite_suffix is not None:
            rewritten = [
                MultimodalInput(
                    mi.url + self._rewrite_suffix,
                    mi.mm_type,
                    torch.empty(0),
                    mi.mm_preprocess_config,
                )
                for mi in mm_inputs
            ]
        else:
            rewritten = list(mm_inputs)
        handle = _StubGreenNetHandle(rewritten, self._verdict, self._delay)
        self.last_handle = handle
        return handle


class _UrlRecordingEmbedding(FakeMultiModalEmbeddingInterface):
    """Records the urls preprocess_input actually received (to verify the
    greennet-rewritten inputs are what ViT consumes)."""

    seen_urls: List[str] = []

    @staticmethod
    def preprocess_input(mm_inputs, vit_config, **kwargs):
        _UrlRecordingEmbedding.seen_urls.extend(mi.url for mi in mm_inputs)
        return mm_inputs, kwargs


class MMProcessEngineGreenNetTest(TestCase):
    def test_source_download_uses_configured_executor(self):
        engine = self._make_engine(source_download_concurrency=2)
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True)
        )
        names = []

        def prepare(mm_inputs, vit_config, *, deadline, cancellation_event):
            names.append(threading.current_thread().name)
            self.assertGreater(deadline, time.monotonic())
            self.assertFalse(cancellation_event.is_set())
            return mm_inputs

        try:
            with patch.object(
                engine.mm_part, "prepare_inspection_inputs", prepare, create=True
            ):
                inp = self._make_input("fake://original")
                rewritten, verdict, handle = engine._begin_greennet([inp])
                self.assertEqual(rewritten, [inp])
                self.assertTrue(verdict.result(timeout=2).passed)
                self.assertEqual(len(names), 1)
                self.assertTrue(names[0].startswith("mm-source-download"))
                engine._cancel_greennet(handle)
        finally:
            engine.stop()

    def test_stop_drains_running_compute_before_closing_dependencies(self):
        engine = self._make_engine()
        entered, release, stopping = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        inp = self._make_input("fake://shutdown")
        original_compute = engine._async_compute
        original_shutdown = engine._async_compute_executor.shutdown

        def compute(*args, **kwargs):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test compute was not released")
            original_compute(*args, **kwargs)

        def shutdown(*args, **kwargs):
            stopping.set()
            return original_shutdown(*args, **kwargs)

        with (
            patch.object(engine, "_async_compute", side_effect=compute),
            patch.object(
                engine._async_compute_executor, "shutdown", side_effect=shutdown
            ),
            patch.object(
                engine.preprocess_executor,
                "shutdown",
                wraps=engine.preprocess_executor.shutdown,
            ) as close_preprocess,
            patch.object(
                engine._scheduler, "close", wraps=engine._scheduler.close
            ) as close_scheduler,
        ):
            engine.async_submit([inp])
            self.assertTrue(entered.wait(timeout=2))
            entry = engine._embedding_cache.peek(inp.cache_key())
            stopper = threading.Thread(target=engine.stop)
            stopper.start()
            try:
                self.assertTrue(stopping.wait(timeout=2))
                self.assertTrue(stopper.is_alive())
                close_preprocess.assert_not_called()
                close_scheduler.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    engine.async_submit([self._make_input("fake://after-stop")])
                release.set()
                self.assertIsNotNone(entry.wait(timeout=5))
            finally:
                release.set()
                stopper.join(timeout=5)
                engine.stop()
            self.assertFalse(stopper.is_alive())
            close_preprocess.assert_called_once()
            close_scheduler.assert_called_once()
            self.assertIsNone(engine._embedding_cache.peek(inp.cache_key()))

    def test_stop_closes_dependencies_and_retries_preprocessing_after_timeout(self):
        engine = self._make_engine()
        engine._remote_embedding_cache = remote_cache = MagicMock()
        self.addCleanup(engine.stop)
        initial_timeout = TimeoutError("preprocessing worker did not exit")
        retry_timeout = TimeoutError("preprocessing handler did not exit")
        with (
            patch.object(
                engine.preprocess_executor,
                "shutdown",
                side_effect=[initial_timeout, retry_timeout, None],
            ) as close_preprocess,
            patch.object(
                engine._async_compute_executor,
                "shutdown",
                wraps=engine._async_compute_executor.shutdown,
            ) as close_compute,
            patch.object(
                engine._scheduler, "close", wraps=engine._scheduler.close
            ) as close_scheduler,
            patch.object(
                engine, "_shutdown_greennet_loop", wraps=engine._shutdown_greennet_loop
            ) as close_inspection,
            patch.object(
                engine._embedding_cache, "clear", wraps=engine._embedding_cache.clear
            ) as clear_embeddings,
            patch.object(
                engine._hash_key_cache, "clear", wraps=engine._hash_key_cache.clear
            ) as clear_hashes,
        ):
            with self.assertRaises(TimeoutError) as raised:
                engine.stop()
            self.assertIs(raised.exception, initial_timeout)
            close_scheduler.assert_called_once()
            close_inspection.assert_called_once()
            clear_embeddings.assert_called_once()
            clear_hashes.assert_called_once()
            remote_cache.close.assert_called_once()

            with self.assertRaises(TimeoutError) as raised:
                engine.stop()
            self.assertIs(raised.exception, retry_timeout)
            engine.stop()
            engine.stop()
            self.assertEqual(close_preprocess.call_count, 3)
            close_compute.assert_called_once_with(wait=True, cancel_futures=True)
            close_scheduler.assert_called_once()
            close_inspection.assert_called_once()
            clear_embeddings.assert_called_once()
            clear_hashes.assert_called_once()
            remote_cache.close.assert_called_once()

    def test_constructor_preserves_scheduler_error_if_preprocess_cleanup_times_out(
        self,
    ):
        model = FakeModel(FakeMultiModalEmbeddingInterface())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        vit_config.mm_remote_cache_enable = True
        scheduler_error = ValueError("scheduler init failed")
        with (
            patch(
                "rtp_llm.multimodal.mm_process_engine.MMScheduler",
                side_effect=scheduler_error,
            ),
            patch(
                "rtp_llm.multimodal.mm_process_engine.concurrent.futures.ThreadPoolExecutor",
            ) as compute,
            patch(
                "rtp_llm.multimodal.mm_process_engine.LocalPreprocessExecutor",
            ) as preprocess,
            patch("rtp_llm.multimodal.kvcm.RtpKvMetaObjectClient.from_env"),
            patch(
                "rtp_llm.multimodal.mm_remote_embedding_cache.MMRemoteEmbeddingCache"
            ) as remote_cache,
        ):
            preprocess.return_value.shutdown.side_effect = TimeoutError(
                "preprocessing worker did not exit"
            )
            with self.assertRaises(ValueError) as raised:
                MMProcessEngine(
                    model.mm_part,
                    model.model_config,
                    vit_config,
                    ProfilingDebugLoggingConfig(),
                )
            self.assertIs(raised.exception, scheduler_error)
            compute.return_value.shutdown.assert_called_once_with(
                wait=True, cancel_futures=True
            )
            preprocess.return_value.shutdown.assert_called_once()
            remote_cache.return_value.close.assert_called_once()

    def test_local_preprocess_shuts_down_native_network_once(self):
        network = self._media_network()
        executor = LocalPreprocessExecutor(lambda *_: None, VitConfig(), {}, network)
        executor.shutdown()
        executor.shutdown()
        network._pool.close.assert_called_once()
        network._results_thread.join.assert_called_once()

    @staticmethod
    def _media_network():
        # Exercise the real close/use state machine without starting a native worker.
        network = object.__new__(MediaNetwork)
        network._lock = threading.Lock()
        network._closed = False
        network._pool = MagicMock()
        network._results_thread = MagicMock()
        return network

    def test_local_preprocess_cancelled_when_network_closes_during_deadline_check(self):
        network = self._media_network()
        preprocess = MagicMock()
        executor = LocalPreprocessExecutor(preprocess, VitConfig(), {}, network)
        checking_deadline, release = threading.Event(), threading.Event()

        def remaining_timeout():
            checking_deadline.set()
            if not release.wait(timeout=5):
                raise RuntimeError("test did not release the deadline check")
            return 5

        work = SimpleNamespace(
            should_preprocess=True,
            deadline=None,
            mm_inputs=[],
            remaining_timeout_s=remaining_timeout,
            future=None,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            submit = pool.submit(executor.submit, work)
            try:
                self.assertTrue(checking_deadline.wait(timeout=2))
                executor.shutdown()
            finally:
                release.set()
            with self.assertRaisesRegex(
                concurrent.futures.CancelledError, "ViT media transport is closed"
            ):
                submit.result(timeout=2)

        with self.assertRaisesRegex(
            concurrent.futures.CancelledError, "ViT media transport is closed"
        ):
            executor.submit(work)
        preprocess.assert_not_called()
        self.assertIsNone(work.future)

    def test_stop_cancels_pending_greennet_and_closes_loop(self):
        engine = self._make_engine()
        loop = engine._inspection._ensure_greennet_loop()
        thread = engine._inspection._greennet_loop_thread
        started, cancelled = threading.Event(), threading.Event()

        async def pending():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        future = asyncio.run_coroutine_threadsafe(pending(), loop)
        self.assertTrue(started.wait(timeout=2))
        engine.stop()
        self.assertTrue(cancelled.is_set())
        self.assertTrue(future.done())
        self.assertTrue(loop.is_closed())
        self.assertFalse(thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine._inspection._ensure_greennet_loop()

    def test_async_compute_keeps_original_deadline_for_greennet(self):
        engine = self._make_engine()
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True), delay=0.3
        )
        inp = self._make_input("fake://deadline")
        key = inp.cache_key()
        _, entry = engine._async_cache.try_acquire(key)
        try:
            engine._run_async_compute([inp], key, entry, 1, time.monotonic() + 0.1)
            # Both waits share the deadline; either can report it first.
            # Their TimeoutError classes are distinct on Python 3.10.
            with self.assertRaises(
                (concurrent.futures.TimeoutError, asyncio.TimeoutError)
            ):
                entry.wait(timeout=1)
            self.assertIsNone(engine._embedding_cache.peek(key))
        finally:
            engine.stop()

    def test_preprocessing_consumes_async_deadline_before_forward(self):
        engine = self._make_engine()
        inp = self._make_input("fake://preprocess-deadline")
        key = inp.cache_key()
        _, entry = engine._async_cache.try_acquire(key)

        def slow_preprocess(mm_inputs, *args, **kwargs):
            time.sleep(0.06)
            return mm_inputs, {}

        engine.preprocess_executor.preprocess_func = slow_preprocess
        try:
            with patch.object(engine._scheduler, "submit") as forward:
                engine._run_async_compute([inp], key, entry, 1, time.monotonic() + 0.02)
                with self.assertRaises(FtRuntimeException) as raised:
                    entry.wait(timeout=1)
                self.assertEqual(
                    raised.exception.exception_type, ExceptionType.GENERATE_TIMEOUT
                )
                forward.assert_not_called()
        finally:
            engine.stop()

    def test_provider_failure_does_not_allocate_engine_resources(self):
        with (
            patch(
                "rtp_llm.multimodal.mm_process_engine.get_greennet_provider",
                side_effect=RuntimeError("provider init failed"),
            ),
            patch(
                "rtp_llm.multimodal.mm_process_engine.concurrent.futures.ThreadPoolExecutor"
            ) as executor,
        ):
            with self.assertRaisesRegex(RuntimeError, "provider init failed"):
                self._make_engine()
            executor.assert_not_called()

    def test_internal_provider_failure_never_installs_noop(self):
        from rtp_llm.multimodal import greennet_hook

        provider = types.ModuleType(
            "internal_source.rtp_llm.multimodal.greennet.provider"
        )
        provider.InternalGreenNetProvider = MagicMock(
            side_effect=RuntimeError("bad config")
        )
        with (
            patch.object(greennet_hook, "_PROVIDER", None),
            patch("rtp_llm.utils.import_util.has_internal_source", return_value=True),
            patch.dict(sys.modules, {provider.__name__: provider}),
        ):
            with self.assertRaisesRegex(RuntimeError, "bad config"):
                greennet_hook.get_greennet_provider()
            self.assertIsNone(greennet_hook._PROVIDER)

    def test_cache_free_rejection_never_publishes_hashes(self):
        engine = self._make_engine(FakeEmbeddingLengthInterface())
        engine._embedding_cache.resize(0, 0)
        engine._hash_key_cache.resize(0)
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=False, code=2, message="blocked")
        )
        try:
            with patch(
                "rtp_llm.multimodal.mm_work_item._feature_hashes_from_result"
            ) as hash_op:
                with self.assertRaises(FtRuntimeException) as raised:
                    engine.get_embedding_result([self._make_input("fake://rejected")])
                self.assertEqual(
                    raised.exception.exception_type, ExceptionType.UNSAFE_INPUT_CONTENT
                )
                hash_op.assert_not_called()
        finally:
            engine.stop()

    def _make_engine(self, mm_part=None, device="cpu", source_download_concurrency=0):
        model = FakeModel(mm_part or FakeMultiModalEmbeddingInterface())
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        # These fake embeddings are CPU tensors; do not reserve production GPU pools.
        vit_config.mm_cache_gpu_max_bytes = 0
        vit_config.mm_cache_cpu_max_bytes = 1024 * 1024
        vit_config.mm_hash_key_cache_max_bytes = 1024 * 1024
        vit_config.mm_cache_async_publish = False
        vit_config.vit_source_download_concurrency = source_download_concurrency
        return MMProcessEngine(
            model.mm_part,
            model.model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
            device=device,
        )

    def _make_v41_engine_and_request(self):
        from rtp_llm.config.dsv41_config import V41Config
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_vision import (
            DeepSeekV41VisionEmbedding,
        )

        config = V41Config.from_dict(
            {
                "text_config": {
                    "hidden_size": 8,
                    "vocab_size": 129280,
                    "max_position_embeddings": 128,
                },
                "vision_config": {
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "num_attention_heads": 2,
                    "num_hidden_layers": 1,
                    "patch_size": 14,
                    "downsample_ratio": 3,
                    "rope_theta": 10000.0,
                    "max_image_tokens": 1024,
                    "min_pixels": 0,
                },
                "quantization_config": {},
                "dtype": "bfloat16",
                "bos_token_id": 0,
                "eos_token_id": 1,
                "pad_token_id": 2,
                "image_token_id": 129264,
            }
        )
        adapter = DeepSeekV41VisionEmbedding(config, device="cpu").eval()
        with torch.no_grad():
            for parameter in adapter.parameters():
                parameter.fill_(0.125)
        request = MultimodalInputsPB(request_id=101, timeout_ms=30000)
        data = io.BytesIO()
        Image.new("RGB", (42, 42)).save(data, format="PNG")
        request.multimodal_inputs.add(
            multimodal_url="data:image/png;base64,"
            + base64.b64encode(data.getvalue()).decode(),
            multimodal_type=int(MMUrlType.IMAGE),
        )
        return self._make_engine(adapter, device="cpu"), request

    def _embed_v41_request(self, engine, request, **kwargs):
        media = request.multimodal_inputs
        return engine.mm_embedding_cpp(
            [item.multimodal_url for item in media],
            [item.multimodal_type for item in media],
            [torch.empty(0) for _ in media],
            [(-1, -1, -1, -1, -1, -1, -1, [], request.timeout_ms) for _ in media],
            request_id=request.request_id,
            **kwargs,
        )

    def test_v41_cache_hits_reuse_verdict_across_requests_and_uids(self):
        engine, request = self._make_v41_engine_and_request()
        provider = _StubGreenNetProvider(GreenNetVerdict(passed=True))
        engine._inspection._greennet_provider = provider
        try:
            with patch.object(
                engine.mm_part,
                "encode_images_packed",
                wraps=engine.mm_part.encode_images_packed,
            ) as encode:
                first = self._embed_v41_request(engine, request, user_id="uid-first")
                self.assertEqual(tuple(first.embeddings[0].shape), (4, 8))
                provider._verdict = GreenNetVerdict(
                    passed=False, code=2, message="must not re-inspect a cache hit"
                )
                for request_id in (102, 103):
                    request.request_id = request_id
                    hit = self._embed_v41_request(
                        engine, request, user_id=f"uid-{request_id}"
                    )
                    torch.testing.assert_close(
                        hit.embeddings[0], first.embeddings[0], rtol=0, atol=0
                    )
                self.assertEqual(encode.call_count, 1)
            self.assertEqual(provider.calls, 1)
            self.assertEqual(provider.user_ids, ["uid-first"])
            self.assertEqual(provider.request_ids, ["101"])
        finally:
            engine.stop()

    def test_v41_disabled_inspection_skips_inspection_hook(self):
        engine, request = self._make_v41_engine_and_request()
        engine._inspection._greennet_provider = GreenNetProvider()
        try:
            with patch.object(engine.mm_part, "prepare_inspection_inputs") as inspect:
                result = self._embed_v41_request(engine, request)
            inspect.assert_not_called()
            self.assertEqual(tuple(result.embeddings[0].shape), (4, 8))
        finally:
            engine.stop()

    def test_v41_async_cache_and_hash_hits_reuse_verdict(self):
        for hashes_only in (False, True):
            with self.subTest(hashes_only=hashes_only):
                engine, request = self._make_v41_engine_and_request()
                provider = _StubGreenNetProvider(GreenNetVerdict(passed=True))
                engine._inspection._greennet_provider = provider
                media = [self._make_input(request.multimodal_inputs[0].multimodal_url)]
                try:
                    with patch.object(
                        engine.mm_part,
                        "encode_images_packed",
                        wraps=engine.mm_part.encode_images_packed,
                    ) as encode:
                        engine.async_submit(media, request_id=101, user_id="first")
                        self.assertTrue(
                            engine.wait_greennet_verdict(
                                media, request_id=101, user_id="first"
                            ).passed
                        )
                        first = engine.get_embedding_result(
                            media, request_id=101, user_id="first"
                        )
                        provider._verdict = GreenNetVerdict(
                            passed=False, code=2, message="must reuse cached approval"
                        )
                        hit = engine.get_embedding_result(
                            media,
                            request_id=102,
                            user_id="second",
                            hashes_only=hashes_only,
                        )
                        self.assertEqual(len(hit), 1)
                        self.assertTrue(
                            engine.wait_greennet_verdict(
                                media, request_id=103, user_id="third"
                            ).passed
                        )
                        last = engine.get_embedding_result(
                            media, request_id=104, user_id="fourth"
                        )
                        torch.testing.assert_close(
                            last[0].embeddings[0],
                            first[0].embeddings[0],
                            rtol=0,
                            atol=0,
                        )
                        self.assertEqual(encode.call_count, 1)
                    self.assertEqual(provider.calls, 1)
                    self.assertEqual(provider.request_ids, ["101"])
                    self.assertEqual(provider.user_ids, ["first"])
                    self.assertEqual(provider.cached_verdict_hints, [False])
                finally:
                    engine.stop()

    def test_v41_inspection_preview_never_replaces_inference_bytes(self):
        engine, request = self._make_v41_engine_and_request()
        provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True), rewrite_suffix=",not-an-inference-image"
        )
        engine._inspection._greennet_provider = provider
        source = self._make_input(request.multimodal_inputs[0].multimodal_url)
        try:
            prepared = engine.mm_part.preprocess_input(
                [source], engine.vit_config, **engine.mm_part.get_preprocess_params()
            )
            expected = engine.mm_part.embedding(prepared)[0]
            result = self._embed_v41_request(engine, request, user_id="inspected")
            torch.testing.assert_close(result.embeddings[0], expected, rtol=0, atol=0)
            self.assertEqual(provider.calls, 1)
            self.assertTrue(provider.last_handle.cancelled)
            self.assertTrue(
                provider.last_handle.rewritten_inputs[0].url.endswith(
                    ",not-an-inference-image"
                )
            )
            self.assertEqual(
                base64.b64decode(provider.input_urls[0][0].split(",", 1)[1]),
                base64.b64decode(source.url.split(",", 1)[1]),
            )
        finally:
            engine.stop()

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_v41_reports_request_metrics_without_double_counting_proxy(self, report):
        for proxy in (False, True):
            with self.subTest(proxy=proxy):
                engine, request = self._make_v41_engine_and_request()
                engine._inspection._greennet_provider = GreenNetProvider()
                engine.is_proxy_mode = proxy
                try:
                    report.reset_mock()
                    for _ in range(2):
                        result = self._embed_v41_request(engine, request)
                        self.assertEqual(tuple(result.embeddings[0].shape), (4, 8))
                    samples = report.call_args_list
                    request_rts = [
                        c
                        for c in samples
                        if c.args[0] == GaugeMetrics.VIT_REQUEST_RT_METRIC
                    ]
                    # One miss and one cache hit, including in proxy-worker mode.
                    self.assertEqual(len(request_rts), 2)
                    for sample in request_rts:
                        self.assertGreaterEqual(sample.args[1], 0.0)
                        self.assertEqual(
                            sample.args[2],
                            {"source": "mm_embedding_cpp", "status": "success"},
                        )
                    for metric in (
                        AccMetrics.VIT_QPS_METRIC,
                        AccMetrics.VIT_SUCCESS_QPS_METRIC,
                    ):
                        values = [c.args[1] for c in samples if c.args[0] == metric]
                        self.assertEqual(values, [] if proxy else [1, 1])
                    for metric, expected in (
                        (GaugeMetrics.VIT_IMAGE_COUNT_METRIC, 1),
                        (GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC, 4),
                    ):
                        self.assertEqual(
                            [c.args[1] for c in samples if c.args[0] == metric],
                            [expected, expected],
                        )
                    self.assertFalse(
                        any(
                            c.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
                            for c in samples
                        )
                    )
                    self.assertEqual(engine.get_query_num(), 0)
                finally:
                    engine.stop()

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_v41_rejection_reports_error_once_and_no_success(self, report):
        for failure in ("unsupported_media", "invalid_input", "unsafe", "scheduler"):
            with self.subTest(failure=failure):
                engine, request = self._make_v41_engine_and_request()
                engine._inspection._greennet_provider = GreenNetProvider()
                if failure == "unsupported_media":
                    request.multimodal_inputs[0].multimodal_type = int(MMUrlType.VIDEO)
                elif failure == "invalid_input":
                    request.multimodal_inputs[0].multimodal_url = (
                        "data:image/png;base64,bm90IGFuIGltYWdl"
                    )
                elif failure == "unsafe":
                    engine._inspection._greennet_provider = _StubGreenNetProvider(
                        GreenNetVerdict(passed=False, code=2, message="blocked")
                    )
                else:
                    engine._compute_embeddings = MagicMock(
                        side_effect=RuntimeError("scheduler failed")
                    )
                try:
                    report.reset_mock()
                    with self.assertRaises(
                        (ValueError, FtRuntimeException, RuntimeError)
                    ) as raised:
                        self._embed_v41_request(engine, request)
                    if failure == "unsafe":
                        self.assertEqual(
                            raised.exception.exception_type,
                            ExceptionType.UNSAFE_INPUT_CONTENT,
                        )
                    engine.report_vit_error(raised.exception)
                    samples = report.call_args_list
                    for metric in (
                        AccMetrics.VIT_QPS_METRIC,
                        AccMetrics.VIT_ERROR_QPS_METRIC,
                    ):
                        self.assertEqual(
                            [c.args[1] for c in samples if c.args[0] == metric], [1]
                        )
                    for metric in (
                        AccMetrics.VIT_SUCCESS_QPS_METRIC,
                        GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC,
                    ):
                        self.assertFalse(any(c.args[0] == metric for c in samples))
                    self.assertEqual(engine.get_query_num(), 0)
                finally:
                    engine.stop()

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_v41_empty_request_metrics_and_telemetry_failure(self, report):
        engine, request = self._make_v41_engine_and_request()
        engine._inspection._greennet_provider = GreenNetProvider()
        try:
            report.reset_mock()
            result = self._embed_v41_request(engine, MultimodalInputsPB())
            self.assertEqual(result.embeddings, [])
            for metric, value in (
                (AccMetrics.VIT_QPS_METRIC, 1),
                (AccMetrics.VIT_SUCCESS_QPS_METRIC, 1),
                (GaugeMetrics.VIT_IMAGE_COUNT_METRIC, 0),
                (GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC, 0),
            ):
                self.assertEqual(
                    [c.args[1] for c in report.call_args_list if c.args[0] == metric],
                    [value],
                )
            report.side_effect = RuntimeError("metrics unavailable")
            with self.assertLogs(level="ERROR"):
                result = self._embed_v41_request(engine, MultimodalInputsPB())
                self.assertEqual(result.embeddings, [])
                request.multimodal_inputs[0].multimodal_type = int(MMUrlType.VIDEO)
                with self.assertRaisesRegex(ValueError, "IMAGE"):
                    self._embed_v41_request(engine, request)
            self.assertEqual(engine.get_query_num(), 0)
        finally:
            report.side_effect = None
            engine.stop()

    def _make_input(self, url):
        return MultimodalInput(
            url,
            MMUrlType.IMAGE,
            torch.empty(0),
            MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000),
        )

    def test_default_provider_is_noop(self):
        # No internal_source in the open-source test env → no-op provider,
        # so greennet is disabled and the engine behaves exactly as before.
        engine = self._make_engine()
        self.assertFalse(engine._greennet_enabled())
        verdict = engine.wait_greennet_verdict(
            [self._make_input("./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg")]
        )
        self.assertTrue(verdict.passed)
        engine.stop()

    def test_request_id_reaches_greennet_and_vit_access_logs(self):
        engine = self._make_engine()
        provider = _StubGreenNetProvider(GreenNetVerdict(passed=True, code=1))
        engine._inspection._greennet_provider = provider
        engine._access_logger = MagicMock(spec=MMAccessLogger)
        request_id = 987654321

        engine.mm_embedding_cpp(
            ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?request_id"],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
            request_id,
            user_id="uid-local",
        )

        self.assertEqual(provider.user_ids, ["uid-local"])
        self.assertEqual(provider.request_ids, [str(request_id)])
        self.assertEqual(
            engine._access_logger.log_query_access.call_args.args[1], request_id
        )
        self.assertEqual(
            engine._access_logger.log_success_access.call_args.args[2], request_id
        )
        engine.stop()

    def test_async_requests_keep_their_own_uid(self):
        engine = self._make_engine()
        provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True, code=1), delay=0.05
        )
        engine._inspection._greennet_provider = provider
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as callers:
                results = [
                    callers.submit(
                        engine.get_embedding_result,
                        [
                            self._make_input(
                                f"./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?uid={i}"
                            )
                        ],
                        request_id=100 + i,
                        user_id=uid,
                        external_request_id=f"dash-{i}" if uid else "",
                    )
                    for i, uid in enumerate(("alice", "bob", ""))
                ]
                for result in results:
                    self.assertTrue(result.result(timeout=10))
            self.assertEqual(
                dict(zip(provider.request_ids, provider.user_ids)),
                {"dash-0": "alice", "dash-1": "bob", "102": ""},
            )
        finally:
            engine.stop()

    def test_local_external_id_does_not_replace_internal_access_log_id(self):
        engine = self._make_engine()
        provider = _StubGreenNetProvider(GreenNetVerdict(passed=True, code=1))
        engine._inspection._greennet_provider = provider
        engine._access_logger = MagicMock(spec=MMAccessLogger)
        try:
            engine.mm_embedding_cpp(
                ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?external_id"],
                [MMUrlType.IMAGE],
                [torch.empty(0)],
                [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
                123,
                "uid-local",
                "service-local",
                "dash-local-id",
            )
            self.assertEqual(provider.request_ids, ["dash-local-id"])
            self.assertEqual(
                engine._access_logger.log_query_access.call_args.args[1], 123
            )
            self.assertEqual(
                engine._access_logger.log_success_access.call_args.args[2], 123
            )
        finally:
            engine.stop()

    def test_local_path_passes_when_verdict_passes(self):
        engine = self._make_engine()
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True, code=1)
        )
        res = engine.mm_embedding_cpp(
            ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_pass"],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        self.assertEqual(res.embeddings, [torch.tensor(0)])
        engine.stop()

    def test_local_path_raises_when_verdict_fails(self):
        engine = self._make_engine()
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=False, code=2, message="blocked")
        )
        with self.assertRaises(FtRuntimeException) as ctx:
            engine.mm_embedding_cpp(
                ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_fail"],
                [MMUrlType.IMAGE],
                [torch.empty(0)],
                [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
            )
        self.assertEqual(
            ctx.exception.exception_type, ExceptionType.UNSAFE_INPUT_CONTENT
        )
        self.assertIn("blocked", ctx.exception.message)
        engine.stop()

    def test_rewritten_inputs_reach_vit(self):
        _UrlRecordingEmbedding.seen_urls = []
        engine = self._make_engine(_UrlRecordingEmbedding())
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True, code=1), rewrite_suffix="#rewritten"
        )
        engine.mm_embedding_cpp(
            ["./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_rw"],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        self.assertTrue(
            any(u.endswith("#rewritten") for u in _UrlRecordingEmbedding.seen_urls),
            f"ViT did not see rewritten url: {_UrlRecordingEmbedding.seen_urls}",
        )
        engine.stop()

    def test_rewritten_sync_and_async_share_original_key(self):
        class SlowRecordingEmbedding(_UrlRecordingEmbedding):
            calls = 0
            lock = threading.Lock()

            @torch.inference_mode()
            def embedding(self, data, **kwargs):
                with self.lock:
                    self.calls += 1
                time.sleep(0.2)
                return torch.tensor([[1.0]]), None

        _UrlRecordingEmbedding.seen_urls = []
        part = SlowRecordingEmbedding()
        engine = self._make_engine(part)
        provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True, code=1), rewrite_suffix="#rewritten"
        )
        engine._inspection._greennet_provider = provider
        inp = self._make_input(
            "./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_dedup"
        )

        engine.async_submit([inp])
        sync_result = engine.mm_embedding_cpp(
            [inp.url],
            [MMUrlType.IMAGE],
            [torch.empty(0)],
            [[-1, -1, -1, -1, -1, -1, -1, [], 30000]],
        )
        async_result = engine.get_embedding_result([inp])

        self.assertEqual(part.calls, 1)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(sync_result.embeddings[0].item(), 1.0)
        self.assertEqual(async_result[0].embeddings[0].item(), 1.0)
        self.assertTrue(
            any(u.endswith("#rewritten") for u in _UrlRecordingEmbedding.seen_urls)
        )
        engine.stop()

    def test_wait_verdict_pass_after_async_submit(self):
        engine = self._make_engine()
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=True, code=1)
        )
        inp = self._make_input(
            "./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_wait_pass"
        )
        engine.async_submit([inp])
        verdict = engine.wait_greennet_verdict([inp])
        self.assertTrue(verdict.passed)
        engine.stop()

    @patch("rtp_llm.multimodal.mm_process_engine.kmonitor.report")
    def test_wait_verdict_fail_after_async_submit(self, report):
        engine = self._make_engine()
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=False, code=2, message="nsfw")
        )
        inp = self._make_input(
            "./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_wait_fail"
        )
        engine.async_submit([inp])
        verdict = engine.wait_greennet_verdict([inp])
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.code, 2)
        # The embedding entry must also surface the violation.
        with self.assertRaises(FtRuntimeException) as ctx:
            engine.get_embedding_result([inp])
        self.assertEqual(
            ctx.exception.exception_type, ExceptionType.UNSAFE_INPUT_CONTENT
        )
        self.assertTrue(
            any(
                call.args and call.args[0] == AccMetrics.VIT_ERROR_QPS_METRIC
                for call in report.call_args_list
            )
        )
        engine.stop()

    def test_wait_verdict_kicks_compute_on_miss(self):
        # wait_greennet_verdict called without a prior async_submit must still
        # produce a verdict (kick compute itself).
        engine = self._make_engine()
        engine._inspection._greennet_provider = _StubGreenNetProvider(
            GreenNetVerdict(passed=False, code=2, message="bad")
        )
        inp = self._make_input(
            "./rtp_llm/multimodal/test/testdata/qwen2_vl/1.jpg?gn_miss"
        )
        verdict = engine.wait_greennet_verdict([inp])
        self.assertFalse(verdict.passed)
        engine.stop()


class MMAccessLoggerRequestIdTest(TestCase):
    def test_request_id_is_serialized_at_top_level(self):
        access_logger = MMAccessLogger.__new__(MMAccessLogger)
        access_logger.query_logger = MagicMock()
        mm_input = MagicMock()
        mm_input.to_string.return_value = "image://test"

        access_logger.log_query_access([mm_input], request_id=123456)

        payload = json.loads(access_logger.query_logger.info.call_args.args[0])
        self.assertEqual(payload["id"], 123456)
        self.assertEqual(payload["query"], ["image://test"])


if __name__ == "__main__":
    main()
