import concurrent.futures
import gc
import logging
import multiprocessing.pool
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

import torch

from rtp_llm.access_logger.access_logger import MMAccessLogger
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.log_config import get_log_path
from rtp_llm.config.mm_download_domains import check_download_urls
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import ProfilingDebugLoggingConfig, VitConfig
from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal import mm_work_item as work_item_ops
from rtp_llm.multimodal.greennet_hook import (
    GreenNetVerdict,
    get_greennet_provider,
    inspection_context,
    inspection_fields,
    verdict_scope,
)
from rtp_llm.multimodal.media_network import MediaNetwork, SourceBatch, current_network
from rtp_llm.multimodal.mm_async_result import continue_after
from rtp_llm.multimodal.mm_embedding_cache import (
    MMEmbeddingAsyncCache,
    MMEmbeddingCache,
    MMEmbeddingCacheEntry,
    MMHashKeyCache,
    ShardedMMEmbeddingCache,
    _map_tensors,
    emb_host_feature_enabled,
    is_current_cache_entry,
)
from rtp_llm.multimodal.mm_inspection import (
    MMInspectionCoordinator,
    SourceInspection,
    input_inspection_override,
)
from rtp_llm.multimodal.mm_preprocess import (
    LocalPreprocessExecutor,
    MultiprocessPreprocessExecutor,
    PreprocessExecutor,
)
from rtp_llm.multimodal.mm_profiler import MMProfiler, record_function
from rtp_llm.multimodal.mm_scheduler import (
    MMScheduler,
    MMSchedulerError,
    MMSchedulerRequestTooLargeError,
)
from rtp_llm.multimodal.mm_work_item import (
    MMEmbeddingRes,
    MMWorkItem,
    _acquire_input_cache,
    _feature_hashes_from_result,
    _input_has_url,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MMWorkEstimate,
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_util import (
    configure_oss_internal_endpoint_rewrite,
    maybe_tensor_to_list,
    url_data_cache_,
    vit_emb_cache_,
)
from rtp_llm.multimodal.vit_metrics import (
    HASH_FILL,
    REMOTE_EMBEDDING,
    vit_request_source,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput, VitSeparation
from rtp_llm.telemetry import vit_media
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

_gen2_started = None


def _trace_gen2_pause(phase, info):
    global _gen2_started
    if info["generation"] != 2:
        return
    if phase == "start":
        _gen2_started = time.time_ns(), time.monotonic_ns()
    elif _gen2_started is not None:
        started_ns, started_mono_ns = _gen2_started
        elapsed_ns = time.monotonic_ns() - started_mono_ns
        ended_ns = time.time_ns()
        _gen2_started = None
        logging.getLogger(__name__).warning(
            "MM_EMB_GEN2_PAUSE pid=%d started_ns=%d ended_ns=%d pause_ns=%d "
            "collected=%d uncollectable=%d",
            os.getpid(),
            started_ns,
            ended_ns,
            elapsed_ns,
            info["collected"],
            info["uncollectable"],
        )


def _enable_gen2_pause_trace():
    hosts = os.environ.get("MM_EMB_TRACE_GEN2_HOSTS", "")
    if hosts and socket.gethostname() in (host.strip() for host in hosts.split(",")):
        if _trace_gen2_pause not in gc.callbacks:
            gc.callbacks.append(_trace_gen2_pause)


@contextmanager
def _input_inspection_scope(enabled: Optional[bool]):
    """Apply a request-level GreenNet override for the current context.

    ``None`` follows the process-wide configuration, ``False`` forces input
    inspection off, and ``True`` still requires the provider to be enabled.
    """
    token = input_inspection_override.set(enabled)
    try:
        yield
    finally:
        input_inspection_override.reset(token)


def _embedding_token_length(embeddings: List[Any] | torch.Tensor) -> int:
    """Return the total visual-token length represented by embedding tensors."""
    if isinstance(embeddings, torch.Tensor) and embeddings.ndim == 3:
        return embeddings.size(0) * embeddings.size(1)
    total = 0
    for embedding in embeddings:
        if isinstance(embedding, torch.Tensor):
            # Embeddings are normally [tokens, hidden]. A 1-D tensor is a
            # single token vector, so its hidden dimension must not be counted
            # as the token length.
            total += embedding.size(0) if embedding.ndim >= 2 else 1
            continue
        try:
            total += len(embedding)
        except TypeError:
            logging.warning(
                "Cannot derive embedding length from %s", type(embedding).__name__
            )
    return total


def _report_vit_metric(metric, value, tags=None) -> None:
    try:
        kmonitor.report(metric, value, tags or {})
    except Exception:
        logging.exception("Failed to report ViT metric")


@contextmanager
def _measure_vit_request(metric, source):
    """Time this engine call, including waits but excluding RPC transport."""
    token = vit_request_source.set(source)
    started = time.perf_counter()
    status = "error"
    try:
        yield
        status = "success"
    finally:
        vit_request_source.reset(token)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        tags = {"source": source, "status": status}
        _report_vit_metric(metric, elapsed_ms, tags)
        if source in (HASH_FILL, REMOTE_EMBEDDING):
            _report_vit_metric(AccMetrics.VIT_PHASE_QPS_METRIC, 1, tags)


def _count_images(mm_inputs: List[MultimodalInput]) -> int:
    """Count image-like inputs without treating videos or audio as images."""
    image_types = (MMUrlType.DEFAULT, MMUrlType.IMAGE)
    return sum(item.mm_type in image_types for item in mm_inputs)


def _report_image_count(mm_inputs: List[MultimodalInput], tags=None) -> None:
    """Report the image count once for the current logical request."""
    try:
        kmonitor.report(
            GaugeMetrics.VIT_IMAGE_COUNT_METRIC,
            _count_images(mm_inputs),
            tags or {},
        )
    except Exception:
        # Telemetry must never change the multimodal request result.
        logging.exception("Failed to report ViT image count")


class _RemoteLookup(NamedTuple):
    key: Optional[str]
    trace_id: str
    result: Any


class _AsyncComputeTask:
    def __init__(self, cache_key: str, entry: MMEmbeddingCacheEntry):
        self.cache_key = cache_key
        self.entry = entry
        self.request_ids: Set[int] = set()
        self.computed = None
        self.ticket_key = None
        self.future: Optional[concurrent.futures.Future] = None


class MMProcessEngine:
    """Engine for processing multimodal inputs with preprocessing and embedding."""

    def __init__(
        self,
        mm_part: MultiModalEmbeddingInterface,
        model_config: ModelConfig,
        vit_config: VitConfig,
        profiling_debug_logging_config: ProfilingDebugLoggingConfig,
        server_id: int = 0,
        is_proxy_mode: bool = False,
        device: str = "cuda:0",
        kv_cache_config: Optional[Any] = None,
    ):
        """
        Initialize the multimodal process engine.

        Args:
            model: 模型实例
            server_id: 服务器 ID
            vit_config: VIT 配置
            profiling_debug_logging_config: 性能调试日志配置
            is_proxy_mode: 是否在 proxy 模式下运行
                          - True: proxy 模式下的 worker 进程，QPS 由 proxy 层记录，此处不记录
                          - False: standalone 模式，需要在此处记录 QPS
        """
        configure_oss_internal_endpoint_rewrite(
            vit_config.enable_oss_internal_endpoint_rewrite
        )
        # Resolve the provider before allocating pools or starting worker threads.
        inspection_provider = get_greennet_provider()
        self.server_id = server_id
        self.vit_config = vit_config
        self.is_proxy_mode = is_proxy_mode
        # The CUDA device this engine's weights live on; handed to the scheduler
        # so its background thread pins the right device before every forward.
        self.device = device
        self.contains_pos: bool = (
            model_config.mm_model_config.mm_position_ids_style != 0
        )
        self.mm_preprocess_batch_size: int = (
            model_config.mm_related_params.preprocess_batch_size
        )

        self.mm_part = mm_part
        self.hash_embedding_features = (
            model_config.mm_model_config.hash_embedding_features
        )
        self.supports_precomputed_embedding = bool(
            getattr(mm_part, "supports_inline_embedding", False)
        )

        self._remote_embedding_cache = None
        self._remote_cache_init = None
        if vit_config.mm_remote_cache_enable:
            cache_device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            )
            self._remote_cache_init = (model_config, kv_cache_config, cache_device)

        # threading.Lock: protects gRPC-handler-thread access within this
        # process. multiprocessing.Lock would round-trip through an OS
        # semaphore on every acquire — wasteful since no cross-process sharing.
        self.query_num_lock = threading.Lock()

        # 根据 vit_config 创建预处理执行器
        preprocess_params = self.mm_part.get_preprocess_params()
        preprocess_func = self.mm_part.preprocess_input

        use_native_network = os.getenv("MM_NATIVE_MEDIA_NETWORK", "1") == "1"
        self._media_network = None
        if vit_config.use_local_preprocess:
            self.preprocess_executor: PreprocessExecutor = LocalPreprocessExecutor(
                preprocess_func, vit_config, preprocess_params
            )
            logging.info(
                f"MMProcessEngine: Using LOCAL preprocessing mode (no subprocess pool)"
            )
        else:
            mp_context = multiprocessing.get_context("spawn")
            self.preprocess_executor = MultiprocessPreprocessExecutor(
                mp_context,
                vit_config,
                preprocess_params,
                preprocess_func,
                inspection_factory=(
                    inspection_provider.worker_factory()
                    if self.mm_part.supports_inspection_sources
                    and not use_native_network
                    and not getattr(
                        self.mm_part, "inspection_verdict_is_request_scoped", False
                    )
                    else None
                ),
            )
            logging.info(
                f"MMProcessEngine: Using MULTIPROCESS preprocessing mode with {vit_config.mm_preprocess_max_workers} workers"
            )

        async_limits = vit_config.async_compute_executor_args()
        async_compute_workers = async_limits["max_workers"]
        async_queue_size = async_limits["max_queue_size"]
        self._async_compute_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=async_compute_workers,
            thread_name_prefix="mm-async-compute",
        )
        self._async_compute_workers = async_compute_workers
        self._async_queue_size = async_queue_size
        self._async_admission_capacity = async_compute_workers + async_queue_size
        self._async_admission_lock = threading.Lock()
        self._async_admitted = 0
        # Protect task ownership from the gap between cache claim and executor
        # submission. An RLock is required because Future.cancel() invokes done
        # callbacks synchronously in the cancelling thread.
        self._async_task_lock = threading.RLock()
        self._async_tasks: Dict[MMEmbeddingCacheEntry, _AsyncComputeTask] = {}
        self._ticket_producers = {}
        self._async_request_tasks: Dict[int, Set[MMEmbeddingCacheEntry]] = {}
        logging.info(
            "MMProcessEngine: async compute executor max_workers=%d "
            "max_queue_size=%d total_capacity=%d",
            async_compute_workers,
            async_queue_size,
            self._async_admission_capacity,
        )

        self.profiler = MMProfiler()

        try:
            scheduler_args = vit_config.embedding_scheduler_args()
            self._scheduler = MMScheduler(
                mm_part=mm_part,
                device=self.device,
                forward_profiler=self.profiler.profile_forward,
                # LOCAL shares a process with uncoordinated LLM CUDA launches.
                # Runtime graph capture is only safe in the dedicated ViT role.
                allow_idle_work=(
                    vit_config.vit_separation == VitSeparation.VIT_SEPARATION_ROLE
                ),
                # Fill the existing bounded lookahead whenever it is provisioned.
                prefetch_fill_batch=bool(scheduler_args.get("prefetch_batches", 0)),
                **scheduler_args,
            )
        except Exception:
            self._async_compute_executor.shutdown(wait=True, cancel_futures=True)
            self.preprocess_executor.shutdown()
            if self._remote_embedding_cache is not None:
                self._remote_embedding_cache.close()
            raise
        self._stopped = False
        logging.info(
            f"MMProcessEngine: MMScheduler "
            f"(configured_max_batch_size={vit_config.gpu_max_batch_size}, "
            f"configured_batch_wait_ms={vit_config.gpu_batch_wait_ms}, "
            f"{scheduler_args})"
        )

        self.query_num: int = 0
        self._access_logger = MMAccessLogger(
            get_log_path(),
            profiling_debug_logging_config.log_file_backup_count,
            disable_access_log=vit_config.disable_access_log,
        )

        url_data_cache_.resize_cache(self.vit_config.url_cache_item_num)
        # Some non-visual multimodal mixins use this as a model-internal,
        # per-item lookup cache. Scheduler-level embedding results no longer use
        # it, but its existing operator-controlled capacity must be preserved.
        vit_emb_cache_.resize_cache(self.vit_config.mm_cache_item_num)

        # Both caches have explicit byte budgets, independent of model shape
        # estimates and the legacy model-internal item-count cache above.
        # Shard the fixed pools so the global transfer lock and the first-fit
        # free-list scan are bounded by one shard's entries, not the whole
        # cache. MM_CACHE_SHARDS=1 preserves the previous single-cache layout.
        # Tiny caches (unit tests) stay single-shard: splitting a few bytes
        # across shards would change eviction semantics without any benefit.
        cache_shards = int(os.environ.get("MM_CACHE_SHARDS", "0"))
        if cache_shards <= 0:
            largest_cache = max(
                self.vit_config.mm_cache_gpu_max_bytes,
                self.vit_config.mm_cache_cpu_max_bytes,
            )
            cache_shards = 8 if largest_cache >= 256 * 1024 * 1024 else 1
        self._embedding_cache = ShardedMMEmbeddingCache(
            gpu_max_bytes=self.vit_config.mm_cache_gpu_max_bytes,
            cpu_max_bytes=self.vit_config.mm_cache_cpu_max_bytes,
            shards=max(1, cache_shards),
            report_metrics=True,
            async_publication=self.vit_config.mm_cache_async_publish,
        )
        hash_cache_class = MMHashKeyCache
        if self._embedding_cache.uses_native_index and emb_host_feature_enabled(
            "MM_EMB_NATIVE_HASH_INDEX"
        ):
            from rtp_llm.multimodal.mm_embedding_native_cache import (
                NativeMMHashKeyCache,
            )

            hash_cache_class = NativeMMHashKeyCache
        self._hash_key_cache = hash_cache_class(
            max_bytes=self.vit_config.mm_hash_key_cache_max_bytes
        )
        if os.environ.get("MM_EMB_NATIVE_HASH_INDEX") == "1":
            logging.info(
                "MM_EMB_HASH_CACHE_IMPLEMENTATION %s", hash_cache_class.__name__
            )
        # Keep the old private name as an alias for callers/tests that inspect
        # async submission state. Both paths now use the same cache instance.
        self._async_cache = self._embedding_cache
        _enable_gen2_pause_trace()
        logging.info(
            "MMProcessEngine: embedding cache gpu_max_bytes=%d cpu_max_bytes=%d; "
            "hash-key cache max_bytes=%d",
            self.vit_config.mm_cache_gpu_max_bytes,
            self.vit_config.mm_cache_cpu_max_bytes,
            self.vit_config.mm_hash_key_cache_max_bytes,
        )

        if use_native_network:
            self._media_network = MediaNetwork(vit_config)
        self._inspection = MMInspectionCoordinator(
            self.mm_part,
            self.vit_config,
            self._hash_key_cache,
            inspection_provider,
            self.report_vit_error,
        )

    @property
    def _greennet_timeout_s(self):
        return self._inspection._greennet_timeout_s

    @_greennet_timeout_s.setter
    def _greennet_timeout_s(self, timeout_s):
        self._inspection._greennet_timeout_s = timeout_s

    def inc_query_num(self) -> None:
        """Increment the query counter."""
        with self.query_num_lock:
            self.query_num += 1

    def dec_query_num(self) -> None:
        """Decrement the query counter."""
        with self.query_num_lock:
            self.query_num -= 1

    def get_query_num(self) -> int:
        """Get the current number of active queries."""
        with self.query_num_lock:
            return self.query_num

    def is_alive(self) -> bool:
        return not self._stopped and self._scheduler.is_alive()

    def get_inflight_input_count(self) -> int:
        """Remote ViT media work, including executor queue and publication.

        Count the admission ownership, not RPC waiters or scheduler batches.
        Duplicate cache claims share one slot; a cancelled running computation
        retains its slot until its actual completion callback releases it.
        This scalar read never walks caches, waits for CUDA, or takes task locks.
        """
        with self._async_admission_lock:
            return self._async_admitted

    def report_vit_error(
        self,
        error: Optional[Any] = None,
        entry: Optional[MMEmbeddingCacheEntry] = None,
    ) -> None:
        """Report one ViT error, suppressing duplicate reports for one result.

        A failed async task can be observed by the task callback and by the
        caller waiting on its cache entry. The cache-entry claim handles
        different exception objects representing the same result; the
        exception marker covers RPC/wrapper layers that re-raise the same
        object. Worker RPC responses carry a marker so a proxy can suppress
        the corresponding duplicate report.
        """
        if entry is not None:
            try:
                if not entry.claim_error_report():
                    # Preserve the cross-layer marker even when the entry was
                    # already claimed, so a later wrapper cannot count it
                    # again without the entry.
                    if error is not None:
                        setattr(error, "_vit_error_qps_reported", True)
                    return
            except Exception:
                # Telemetry must never turn a request failure into a different
                # failure if a compatibility cache entry lacks this helper.
                pass
        if error is not None:
            try:
                if getattr(error, "_vit_error_qps_reported", False):
                    return
                setattr(error, "_vit_error_qps_reported", True)
            except Exception:
                # A few third-party exception types may not have a writable
                # __dict__. Reporting is still more useful than failing the
                # request because deduplication was unavailable.
                pass
        try:
            # Report at the process where the failure is first observed. In a
            # proxy deployment the RPC response carries a marker, allowing the
            # proxy to report transport-only failures without double counting.
            kmonitor.report(AccMetrics.VIT_ERROR_QPS_METRIC, 1)
        except Exception:
            # Metrics must never mask the original ViT request failure.
            logging.exception("Failed to report ViT error QPS")

    # ------------------------------------------------------------------
    # GreenNet (content safety) plumbing
    # ------------------------------------------------------------------

    def _greennet_enabled(self):
        return self._inspection._greennet_enabled()

    def supports_deferred_inspection(self):
        return (
            self._greennet_enabled()
            and self.mm_part.supports_inspection_sources
            and not getattr(self.mm_part, "inspection_verdict_is_request_scoped", False)
        )

    def _request_scoped_inspection(self):
        return self._inspection._request_scoped_inspection()

    def _begin_greennet(self, *args, **kwargs):
        token = current_network.set(getattr(self, "_media_network", None))
        try:
            return self._inspection._begin_greennet(*args, **kwargs)
        finally:
            current_network.reset(token)

    def _probe_remote(
        self, inputs, local_key, entry, timeout_ms, trace_id, *, restore_approval=True
    ):
        remote = self._remote_embedding_cache
        key = remote.key(inputs, local_key=local_key, trace_id=trace_id)
        value = remote.load(
            key,
            timeout_ms=max(1, int(timeout_ms)),
            trace_id=trace_id,
            entry=entry,
            restore_approval=restore_approval and not self._request_scoped_inspection(),
        )
        return _RemoteLookup(key, trace_id, value)

    def _begin_embedding_miss(
        self, inputs, local_key, entry, request_id, *, deadline, **context
    ):
        probe = None
        if self._remote_embedding_cache is not None:
            probe = self._probe_remote(
                inputs,
                local_key,
                entry,
                (deadline - time.monotonic()) * 1000,
                uuid.uuid4().hex,
            )
            if (
                probe.result is not None
                and entry.greennet_passed
                and not self._request_scoped_inspection()
            ):
                return inputs, None, None, probe
        rewritten, future, handle = self._begin_greennet(
            inputs, entry, request_id, deadline=deadline, worker_sources=True, **context
        )
        return rewritten, future, handle, probe

    def _cancel_greennet(self, handle):
        self._inspection._cancel_greennet(handle)

    def _inspect_cached_inputs(
        self,
        mm_inputs,
        *,
        deadline,
        request_id,
        user_id,
        service_name,
        cancellation_event=None,
        external_request_id: str = "",
        cache_entries=None,
    ) -> GreenNetVerdict:
        """Gate shared embeddings with this caller's request-scoped inspection."""
        if not mm_inputs:
            return GreenNetVerdict(passed=True)
        self._raise_if_async_request_cancelled(request_id, cancellation_event)
        _, future, handle = self._begin_greennet(
            mm_inputs,
            request_id=request_id,
            user_id=user_id,
            service_name=service_name,
            external_request_id=external_request_id,
            deadline=deadline,
            cached_embedding=True,
        )
        try:
            while future is not None:
                self._raise_if_async_request_cancelled(request_id, cancellation_event)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("ViT request deadline expired during inspection")
                try:
                    verdict = future.result(timeout=min(0.05, remaining))
                    if verdict is None:
                        raise RuntimeError("GreenNet returned no verdict")
                    self._raise_if_async_request_cancelled(
                        request_id, cancellation_event
                    )
                    self._inspection._approve_cached_entries(
                        cache_entries or [], verdict
                    )
                    return verdict
                except concurrent.futures.TimeoutError:
                    if future.done():
                        raise
            verdict = GreenNetVerdict(passed=True)
            self._inspection._approve_cached_entries(cache_entries or [], verdict)
            return verdict
        finally:
            self._cancel_greennet(handle)

    def _shutdown_greennet_loop(self):
        self._inspection.close()

    @vit_media.request
    def _embed_with_greennet_sync(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        input_inspection_enabled: Optional[bool] = None,
        need_feature_hashes: bool = True,
    ) -> MMEmbeddingRes:
        """Run one synchronous request and account for every failure boundary."""
        if not self.is_proxy_mode:
            _report_vit_metric(AccMetrics.VIT_QPS_METRIC, 1, {"source": "mm_embedding"})
        try:
            with _input_inspection_scope(input_inspection_enabled):
                self._normalize_remote_url_inputs(mm_inputs)
                self._validate_inputs(mm_inputs)
                result = self._embed_with_greennet_sync_impl(
                    mm_inputs,
                    request_id=request_id,
                    user_id=user_id,
                    service_name=service_name,
                    external_request_id=external_request_id,
                    need_feature_hashes=need_feature_hashes,
                )
                packed = result.stacked_embeddings
                embedding_length = _embedding_token_length(
                    packed if packed is not None else result.embeddings
                )
                _report_vit_metric(
                    GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC,
                    embedding_length,
                )
                if not self.is_proxy_mode:
                    _report_vit_metric(AccMetrics.VIT_SUCCESS_QPS_METRIC, 1)
                return result
        except Exception as error:
            self.report_vit_error(error)
            raise

    def _embed_with_greennet_sync_impl(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        need_feature_hashes: bool = True,
    ) -> MMEmbeddingRes:
        """Synchronous embedding path with greennet (used by the in-process /
        cpp / rpc entrypoints). Preprocess + inspect run, ViT runs concurrently
        with inspect, then the verdict gates the result. Raises
        FtRuntimeException(UNSAFE_INPUT_CONTENT) on a non-passing verdict."""
        deadline = time.monotonic() + self._greennet_timeout_s
        upload_urls = None if self.vit_config.disable_access_log else {}
        if len(mm_inputs) != 1 or not _input_has_url(mm_inputs[0]):
            rewritten, verdict_future, handle = self._begin_greennet(
                mm_inputs,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                upload_urls=upload_urls,
                deadline=deadline,
                worker_sources=True,
            )
            work_items: List[MMWorkItem] = []
            try:
                skip_hashes = not need_feature_hashes and all(
                    not _input_has_url(item) for item in rewritten
                )
                result, work_items = self._mm_embedding_impl(
                    rewritten,
                    upload_log=(verdict_future, upload_urls),
                    cache_inputs=mm_inputs,
                    inspection_handle=handle,
                    deadline=deadline,
                    defer_cache_complete=True,
                    defer_feature_hashes=skip_hashes,
                    request_id=request_id,
                    external_request_id=external_request_id,
                    report_vit_error=False,
                    report_request_metrics=False,
                    report_embedding_length=False,
                )
                verdict = GreenNetVerdict(passed=True)
                if verdict_future is not None:
                    verdict = verdict_future.result(
                        timeout=max(0.0, deadline - time.monotonic())
                    )
                    if verdict is None:
                        raise RuntimeError("sync GreenNet returned no verdict")
                    if not verdict.passed:
                        raise FtRuntimeException(
                            (
                                ExceptionType.UNSAFE_INPUT_CONTENT
                                if verdict.code == 2
                                else ExceptionType.MM_PROCESS_ERROR
                            ),
                            verdict.message or "data inspection failed",
                        )
                for work_item in work_items:
                    if (
                        work_item.cache_entry is not None
                        and not work_item.cache_entry.greennet_passed
                    ):
                        work_item.cache_entry.set_greennet_verdict(
                            verdict, checked=self._greennet_enabled()
                        )
                    if (
                        work_item.cache_state == "miss"
                        and work_item.embedding_result is not None
                    ):
                        work_item.complete_cache(work_item.embedding_result, force=True)
                for work_item in work_items:
                    self._report_remote_acceptance(
                        work_item.cache_entry,
                        request_id,
                        origin=getattr(work_item, "cache_source", "encoder"),
                    )
                if skip_hashes:
                    for item in work_items:
                        for producer in item.embedding_producer_streams or ():
                            consumer = torch.cuda.current_stream(producer.device)
                            if consumer != producer:
                                with cuda_graph_gate.operation():
                                    consumer.wait_stream(producer)
                                    _map_tensors(
                                        item.embedding_result,
                                        lambda tensor: (
                                            tensor.record_stream(consumer)
                                            if tensor.device == consumer.device
                                            else None
                                        ),
                                    )
                return result
            except Exception as error:
                self.report_vit_error(error)
                for work_item in work_items:
                    work_item.fail_cache(error)
                raise
            finally:
                self._cancel_greennet(handle)

        cache_key, state, entry = _acquire_input_cache(
            self._embedding_cache,
            mm_inputs[0],
            require_key=self._remote_embedding_cache is not None,
        )
        handle = remote_probe = None
        try:
            if state == "miss":
                rewritten, verdict_future, handle, remote_probe = (
                    self._begin_embedding_miss(
                        mm_inputs,
                        cache_key,
                        entry,
                        request_id,
                        user_id=user_id,
                        service_name=service_name,
                        external_request_id=external_request_id,
                        upload_urls=upload_urls,
                        deadline=deadline,
                    )
                )
            elif self._request_scoped_inspection():
                # Reuse the tensor, never another caller's content verdict.
                rewritten, verdict_future, handle = self._begin_greennet(
                    mm_inputs,
                    request_id=request_id,
                    user_id=user_id,
                    service_name=service_name,
                    external_request_id=external_request_id,
                    upload_urls=upload_urls,
                    deadline=deadline,
                    worker_sources=True,
                )
            elif not entry.greennet_passed and not (
                state == "in_progress" and entry.expects_greennet
            ):
                # An unchecked cache hit needs its own GreenNet verdict before
                # the cached tensor can be returned.
                rewritten, verdict_future, handle = self._begin_greennet(
                    mm_inputs,
                    entry,
                    request_id=request_id,
                    user_id=user_id,
                    service_name=service_name,
                    external_request_id=external_request_id,
                    upload_urls=upload_urls,
                    deadline=deadline,
                    worker_sources=True,
                )
            else:
                rewritten, verdict_future = mm_inputs, None

            result, work_items = self._mm_embedding_impl(
                rewritten,
                upload_log=(verdict_future, upload_urls),
                inspection_handle=handle,
                deadline=deadline,
                cache_claim=(cache_key, entry, state),
                remote_probe=remote_probe,
                defer_cache_complete=state == "miss",
                request_id=request_id,
                external_request_id=external_request_id,
                report_vit_error=False,
                report_request_metrics=False,
                report_embedding_length=False,
            )

            if state == "miss":
                verdict = (
                    verdict_future.result(timeout=max(0.0, deadline - time.monotonic()))
                    if verdict_future is not None
                    else GreenNetVerdict(passed=True)
                )
                if verdict is None:
                    raise RuntimeError("sync GreenNet returned no verdict")
                if not verdict.passed:
                    raise FtRuntimeException(
                        (
                            ExceptionType.UNSAFE_INPUT_CONTENT
                            if verdict.code == 2
                            else ExceptionType.MM_PROCESS_ERROR
                        ),
                        verdict.message or "data inspection failed",
                    )
                if verdict_future is not None or not entry.greennet_passed:
                    entry.set_greennet_verdict(
                        verdict, checked=self._greennet_enabled()
                    )
                raw_result = work_items[0].embedding_result
                if raw_result is None:
                    raise RuntimeError("sync embedding did not produce a cache value")
                work_items[0].complete_cache(raw_result, force=True)
            elif self._greennet_enabled():
                verdict = (
                    verdict_future.result(timeout=max(0.0, deadline - time.monotonic()))
                    if verdict_future is not None
                    else entry.wait_greennet(
                        timeout=max(0.0, deadline - time.monotonic())
                    )
                )
                if verdict is None:
                    raise RuntimeError("cached GreenNet returned no verdict")
                if not verdict.passed:
                    raise FtRuntimeException(
                        (
                            ExceptionType.UNSAFE_INPUT_CONTENT
                            if verdict.code == 2
                            else ExceptionType.MM_PROCESS_ERROR
                        ),
                        verdict.message or "data inspection failed",
                    )
            for work_item in work_items:
                self._report_remote_acceptance(
                    work_item.cache_entry,
                    request_id,
                    origin=getattr(work_item, "cache_source", "encoder"),
                )
            return result
        except Exception as error:
            self.report_vit_error(error, entry if state == "miss" else None)
            if state == "miss":
                self._embedding_cache.fail(cache_key, entry, error)
            raise
        finally:
            self._cancel_greennet(handle)

    def _report_remote_acceptance(
        self, entry, request_id, *, origin="unknown", output="embeddings"
    ):
        remote = getattr(self, "_remote_embedding_cache", None)
        if remote is None:
            return
        origin = getattr(entry, "remote_embedding_origin", origin)
        remote.report_result_accepted(origin, output)
        context = getattr(entry, "remote_cache_context", {})
        remote.record(
            "result_accepted",
            key=context.get("key"),
            trace_id=context.get("trace_id"),
            request_id=request_id,
            origin=origin,
            output=output,
        )

    @vit_media.request
    def wait_greennet_verdict(
        self,
        mm_inputs: List[MultimodalInput],
        timeout_ms: int = VitConfig.DEFAULT_MM_TIMEOUT_MS,
        request_id: int = 0,
        cancellation_event: Optional[threading.Event] = None,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
    ) -> GreenNetVerdict:
        """Block until every input's greennet verdict is decided; return the
        first non-passing verdict (first-failure-wins), else a passing verdict.

        Called by the VIT RPC's ``WaitGreenNetVerdict`` handler before prefill.
        If an input was never async-submitted (cache miss), kick its compute
        now so the verdict gets produced."""
        with _input_inspection_scope(input_inspection_enabled):
            return self._wait_greennet_verdict_impl(
                mm_inputs,
                timeout_ms=timeout_ms,
                request_id=request_id,
                cancellation_event=cancellation_event,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
            )

    def _wait_greennet_verdict_impl(
        self,
        mm_inputs: List[MultimodalInput],
        timeout_ms: int = VitConfig.DEFAULT_MM_TIMEOUT_MS,
        request_id: int = 0,
        cancellation_event: Optional[threading.Event] = None,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
    ) -> GreenNetVerdict:
        claims: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        cached_inspection_inputs: List[MultimodalInput] = []
        cached_inspection_entries: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        current_entry: Optional[MMEmbeddingCacheEntry] = None
        deadline = time.monotonic() + timeout_ms / 1000.0
        try:
            check_download_urls(item.url for item in mm_inputs)
            if not self._greennet_enabled():
                return GreenNetVerdict(passed=True)

            valid_inputs = [
                mm_input
                for mm_input in mm_inputs
                if _input_has_url(mm_input)
                and not self._inspection.routing_approved(mm_input.cache_key())
            ]
            self._raise_if_async_request_cancelled(request_id, cancellation_event)
            if time.monotonic() >= deadline:
                raise TimeoutError("ViT request deadline expired before submission")
            claims = self._claim_and_submit_async(
                valid_inputs,
                request_id=request_id,
                queue_timeout_ms=max(1, int((deadline - time.monotonic()) * 1000)),
                cancellation_event=cancellation_event,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
                cached_inspection_inputs=(
                    cached_inspection_inputs if self._greennet_enabled() else None
                ),
                cached_inspection_entries=(
                    cached_inspection_entries if self._greennet_enabled() else None
                ),
            )
            verdict = self._inspect_cached_inputs(
                cached_inspection_inputs,
                deadline=deadline,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                cancellation_event=cancellation_event,
                cache_entries=cached_inspection_entries,
            )
            if not verdict.passed:
                self.report_vit_error(verdict)
                return verdict
            inspected_entry_ids = {id(entry) for _, entry in cached_inspection_entries}
            for _, entry in claims:
                current_entry = entry
                if not entry.greennet_passed and id(entry) in inspected_entry_ids:
                    continue
                remaining = max(0.0, deadline - time.monotonic())
                verdict = entry.wait_greennet(
                    timeout=remaining, cancellation_event=cancellation_event
                )
                if verdict is None:
                    raise RuntimeError("GreenNet returned no verdict")
                if not verdict.passed:
                    # A rejected verdict is an exceptional RPC result even
                    # though this API returns it instead of raising.
                    self.report_vit_error(verdict, current_entry)
                    return verdict
                if not entry.greennet_passed:
                    raise RuntimeError(
                        "ViT embedding has no completed GreenNet inspection"
                    )
            return GreenNetVerdict(passed=True)
        except Exception as error:
            self.cancel_queued_request(
                request_id, entries=[entry for _, entry in claims]
            )
            if isinstance(error, concurrent.futures.CancelledError):
                error = FtRuntimeException(
                    ExceptionType.CANCELLED_ERROR,
                    f"ViT request {request_id} was cancelled",
                )
            self.report_vit_error(error, current_entry)
            raise error

    @_measure_vit_request(GaugeMetrics.VIT_REQUEST_RT_METRIC, "mm_embedding_cpp")
    def mm_embedding_cpp(
        self,
        urls: List[str],
        types: List[int],
        tensors: List[torch.Tensor],
        mm_preprocess_configs: List[Any],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        input_inspection_enabled: Optional[bool] = None,
        inspection_headers: Optional[Dict[str, str]] = None,
    ) -> MMEmbeddingRes:
        """Process multimodal inputs from C++ interface."""
        try:
            mm_inputs = [
                MultimodalInput(
                    url, MMUrlType(url_type), tensor, MMPreprocessConfig(*config)
                )
                for url, url_type, tensor, config in zip(
                    urls, types, tensors, mm_preprocess_configs
                )
            ]
        except Exception as error:
            self.report_vit_error(error)
            raise
        return self._finish_cpp_embedding(
            mm_inputs,
            request_id,
            user_id,
            service_name,
            external_request_id,
            input_inspection_enabled,
            inspection_headers,
        )

    @_measure_vit_request(GaugeMetrics.VIT_REQUEST_RT_METRIC, "mm_embedding_cpp")
    def mm_embedding_inputs_cpp(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        input_inspection_enabled: Optional[bool] = None,
        inspection_headers: Optional[Dict[str, str]] = None,
    ) -> MMEmbeddingRes:
        """Process native input objects directly, retaining the C++ request context."""
        return self._finish_cpp_embedding(
            mm_inputs,
            request_id,
            user_id,
            service_name,
            external_request_id,
            input_inspection_enabled,
            inspection_headers,
        )

    def _finish_cpp_embedding(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        input_inspection_enabled: Optional[bool] = None,
        inspection_headers: Optional[Dict[str, str]] = None,
    ) -> MMEmbeddingRes:
        if self._remote_embedding_cache is not None:
            for item in mm_inputs:
                self._remote_embedding_cache.normalize_cpp_url_input(item)
        with inspection_context(inspection_headers):
            res = self._embed_with_greennet_sync(
                mm_inputs,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                input_inspection_enabled=input_inspection_enabled,
                need_feature_hashes=self.hash_embedding_features,
            )
        try:
            if res.position_ids:
                with cuda_graph_gate.operation():
                    res.position_ids = [pos.cpu() for pos in res.position_ids]
        except Exception as error:
            self.report_vit_error(error)
            raise
        return res

    def _validate_inputs(self, mm_inputs):
        check_download_urls(item.url for item in mm_inputs)
        self.mm_part.validate_inputs(mm_inputs)

    def _normalize_remote_url_inputs(self, mm_inputs):
        # Both the local C++ path and separated ViT RPCs may carry the
        # GenerateInput URL placeholder. Normalize before any cache claim.
        remote = getattr(self, "_remote_embedding_cache", None)
        if remote is not None:
            for item in mm_inputs:
                remote.normalize_cpp_url_input(item)

    @vit_media.request
    def mm_embedding_impl(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        external_request_id: str = "",
        input_inspection_enabled: Optional[bool] = None,
    ) -> MMEmbeddingRes:
        """Core implementation for multimodal embedding processing."""
        with _input_inspection_scope(input_inspection_enabled):
            result, _ = self._mm_embedding_impl(
                mm_inputs,
                request_id=request_id,
                external_request_id=external_request_id,
            )
        return result

    def _mm_embedding_impl(
        self,
        mm_inputs: List[MultimodalInput],
        cache_claim: Optional[Tuple[str, MMEmbeddingCacheEntry, str]] = None,
        defer_cache_complete: bool = False,
        request_id: int = 0,
        report_embedding_length: bool = True,
        report_image_count: bool = True,
        report_vit_error: bool = True,
        report_request_metrics: bool = True,
        defer_feature_hashes: bool = False,
        deadline: Optional[float] = None,
        upload_log=None,
        inspection_handle: Optional[SourceInspection] = None,
        external_request_id: str = "",
        region: Optional[str] = None,
        remote_probe: Optional[_RemoteLookup] = None,
        cache_inputs: Optional[List[MultimodalInput]] = None,
    ) -> Tuple[MMEmbeddingRes, List[MMWorkItem]]:
        """Internal implementation that also exposes canonical work-item values.

        Async submit owns the cache PENDING entry before GreenNet rewrites the
        URL. It passes that claim here and defers completion until the verdict
        passes, so sync and async callers share one value and unsafe results are
        never made visible.
        """
        logging.debug(f"{self.server_id} request [{request_id}] received")
        work_items: List[MMWorkItem] = []
        scheduled = []
        query_started = False
        try:
            self._normalize_remote_url_inputs(mm_inputs)
            self._validate_inputs(mm_inputs)
            if report_image_count:
                _report_image_count(mm_inputs)
            with record_function("mm_embedding_impl"):
                if report_request_metrics and not self.is_proxy_mode:
                    _report_vit_metric(
                        AccMetrics.VIT_QPS_METRIC, 1, {"source": "mm_embedding"}
                    )

                self.inc_query_num()
                query_started = True
                if not self.vit_config.disable_access_log:
                    self._access_logger.log_query_access(
                        mm_inputs,
                        request_id,
                        external_request_id=external_request_id,
                    )

                with record_function("preprocess"):
                    work_items = self._create_work_items(
                        mm_inputs,
                        cache_claim=cache_claim,
                        remote_probe=remote_probe,
                        cache_inputs=cache_inputs,
                        defer_cache_complete=defer_cache_complete,
                        defer_feature_hashes=defer_feature_hashes,
                        deadline=deadline,
                        capture_inspection_sources=isinstance(
                            inspection_handle, SourceInspection
                        ),
                        inspection_handle=inspection_handle,
                        region=region,
                    )
                    self._wait_for_preprocessing(work_items, scheduled, deadline)
                    if isinstance(inspection_handle, SourceInspection):
                        inspection_handle.supply_work_items(work_items)

                with record_function("compute_embeddings"):
                    emb_res, pos_res, extra_input_res = self._compute_embeddings(
                        work_items,
                        deadline=deadline,
                        scheduled=scheduled,
                        preserve_stacked=defer_feature_hashes,
                    )
                    if report_embedding_length:
                        embedding_length = _embedding_token_length(emb_res)
                        _report_vit_metric(
                            GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC,
                            embedding_length,
                        )

                with record_function("postprocess"):
                    hashes = (
                        None
                        if defer_feature_hashes
                        else [h for wi in work_items for h in wi.feature_hashes or []]
                    )
                    result = MMEmbeddingRes(emb_res, pos_res, extra_input_res, hashes)

                if not self.vit_config.disable_access_log:
                    self._access_logger.log_success_access(
                        mm_inputs,
                        str(result),
                        request_id,
                        upload_log=upload_log,
                        external_request_id=external_request_id,
                    )

            if report_request_metrics and not self.is_proxy_mode:
                _report_vit_metric(AccMetrics.VIT_SUCCESS_QPS_METRIC, 1)

            return result, work_items
        except Exception as e:
            for receipt in scheduled:
                self._scheduler.cancel(receipt)
            if report_vit_error:
                self.report_vit_error(e)
            for work_item in work_items:
                work_item.fail_cache(e)
            if not isinstance(e, MMSchedulerError) and (
                isinstance(e, torch.cuda.OutOfMemoryError)
                or isinstance(e.__cause__, torch.cuda.OutOfMemoryError)
            ):
                gc.collect()
                torch.cuda.empty_cache()
            self._access_logger.log_exception_access(
                mm_inputs,
                e,
                request_id,
                upload_log=upload_log,
                external_request_id=external_request_id,
            )
            raise
        finally:
            for work_item in work_items:
                work_item.release_preprocess_sources()
            if query_started:
                self.dec_query_num()

    def _create_work_items(
        self,
        mm_inputs: List[MultimodalInput],
        cache_claim: Optional[Tuple[str, MMEmbeddingCacheEntry, str]] = None,
        defer_cache_complete: bool = False,
        defer_feature_hashes: bool = False,
        deadline: Optional[float] = None,
        capture_inspection_sources: bool = False,
        inspection_handle: Optional[SourceInspection] = None,
        region: Optional[str] = None,
        remote_probe: Optional[_RemoteLookup] = None,
        cache_inputs: Optional[List[MultimodalInput]] = None,
    ) -> List[MMWorkItem]:
        """Create work items and submit preprocessing tasks."""
        self._normalize_remote_url_inputs(mm_inputs)
        # Request-level image-count cap BEFORE any preprocessing: a request whose
        # media count exceeds the scheduler's per-request limit can never fit a
        # batch, so reject it up front instead of spending preprocess on it. (Serial
        # mode's cap is sys.maxsize, i.e. no limit — matches the old behavior.)
        max_images = self._scheduler.max_request_images
        if len(mm_inputs) > max_images:
            raise MMSchedulerRequestTooLargeError(
                f"request image count {len(mm_inputs)} exceeds per-request limit "
                f"{max_images}, request rejected"
            )

        if cache_claim is not None and len(mm_inputs) != 1:
            raise ValueError("cache_claim is only valid for one multimodal input")
        batch_size = (
            self.mm_preprocess_batch_size
            if self.mm_preprocess_batch_size != -1
            else len(mm_inputs)
        )

        work_items = []
        trace_id = uuid.uuid4().hex
        ready_event = threading.Event()
        try:
            for index in range(0, len(mm_inputs), batch_size):
                batch = mm_inputs[index : index + batch_size]
                original_batch = (
                    cache_inputs[index : index + batch_size]
                    if cache_inputs is not None
                    else batch
                )
                work_item = MMWorkItem(
                    batch,
                    cache_input=original_batch[0],
                    mm_timeout_ms=self.vit_config.mm_timeout_ms,
                    embedding_cache=self._embedding_cache,
                    hash_key_cache=self._hash_key_cache,
                    cache_claim=cache_claim if index == 0 else None,
                    defer_cache_complete=defer_cache_complete,
                    defer_feature_hashes=defer_feature_hashes,
                    deadline=deadline,
                    require_cache_key=self._remote_embedding_cache is not None,
                    region=region,
                    preprocess_ready_event=ready_event,
                    allow_precomputed=(
                        self.supports_precomputed_embedding
                        and not capture_inspection_sources
                    ),
                )
                work_items.append(work_item)
                # Work-item order survives legacy GreenNet URL rewriting.
                work_item.media_traces = vit_media.current()[index : index + len(batch)]
                for media in work_item.media_traces:
                    media.attribute(
                        vit_media.MEDIA + "cache_state",
                        work_item.cache_state or "disabled",
                    )
                    if work_item.cache_entry is not None:
                        media.link(
                            getattr(work_item.cache_entry, "_vit_media_context", None)
                        )
                work_item.benchmark_trace_id = trace_id
                work_item.capture_inspection_sources = capture_inspection_sources
                if isinstance(inspection_handle, SourceInspection):
                    inspection_handle.bind_work_item(work_item, index)
                work_item.cache_source = (
                    "local"
                    if work_item.embedding_result is not None
                    or work_item.waiting_for_cache
                    else "encoder"
                )
                remote_cache = self._remote_embedding_cache
                if remote_cache is not None:
                    work_item.remote_cache = remote_cache
                    work_item.remote_cache_observer = remote_cache.record
                    if work_item.cache_state != "miss":
                        work_item.remote_trace_id = trace_id
                        work_item.remote_cache_key = remote_cache.key(
                            original_batch,
                            local_key=work_item.cache_key,
                            trace_id=trace_id,
                        )
                    else:
                        probe = remote_probe
                        if probe is None:
                            # For a legacy batch the provider already owns the verdict.
                            probe = self._probe_remote(
                                original_batch,
                                work_item.cache_key,
                                work_item.cache_entry,
                                work_item.remaining_timeout_s() * 1000,
                                trace_id,
                                restore_approval=capture_inspection_sources
                                or inspection_handle is None,
                            )
                        key, lookup_trace_id, result = probe
                        remote_cache.bind_entry(
                            work_item.cache_entry, key, lookup_trace_id
                        )
                        work_item.remote_cache_key = key
                        work_item.remote_trace_id = lookup_trace_id
                        work_item.benchmark_trace_id = lookup_trace_id
                        if result is not None:
                            work_item.embedding_result = result
                            work_item.cache_source = "remote"
                            if work_item.cache_entry.greennet_passed:
                                work_item.capture_inspection_sources = False
                work_item.remaining_timeout_s()
                network = getattr(self, "_media_network", None)
                if (
                    network is not None
                    and work_item.should_preprocess
                    and (
                        getattr(
                            self.mm_part.preprocess_input, "accepts_source_bytes", False
                        )
                        or getattr(
                            self.mm_part.preprocess_input, "uses_url_loader", False
                        )
                    )
                    and any(
                        media.url.startswith(("https://", "http://"))
                        for media in work_item.mm_inputs
                    )
                ):
                    work_item.source_download = SourceBatch(
                        network,
                        work_item,
                        v41=getattr(
                            self.mm_part.preprocess_input, "accepts_source_bytes", False
                        ),
                    )
                    if isinstance(inspection_handle, SourceInspection):
                        work_item.pending_inspection_handle = inspection_handle
                elif work_item.preprocess_result is None:
                    self.preprocess_executor.submit(work_item)
                    if isinstance(inspection_handle, SourceInspection):
                        inspection_handle.track_work_item(work_item)

        except Exception as error:
            # The caller has not received this list yet and cannot roll it back.
            for work_item in work_items:
                work_item.release_preprocess_sources()
                work_item.fail_cache(error)
                if work_item.inspection_future is not None:
                    work_item.inspection_future.cancel()
            raise

        return work_items

    def _wait_for_preprocessing(self, work_items, scheduled=None, deadline=None):
        """Feed independent completed CPU work to the existing GPU owner."""
        for work_item in self.preprocess_executor.iter_ready(work_items):
            if work_item.waiting_for_cache and work_item.future is None:
                # Resolve followers in final assembly, after local producers
                # have been submitted. Never block ready CPU work on a cache.
                continue
            work_item.remaining_timeout_s()
            if work_item.future is not None or work_item.preprocess_result is None:
                self.preprocess_executor.get_result(work_item)
            work_item.release_preprocess_sources()
            work_item.remaining_timeout_s()
            if work_item.embedding_result is None and not work_item.waiting_for_cache:
                estimate = self.mm_part.estimate_work(
                    work_item.preprocess_result, work_item.mm_type
                )
                if estimate is not None and not isinstance(estimate, MMWorkEstimate):
                    raise TypeError("estimate_work must return MMWorkEstimate or None")
                work_item.work_estimate = estimate
                if scheduled is not None:
                    scheduled.append(
                        self._scheduler.submit([work_item], deadline=deadline)
                    )

    def _compute_embeddings(
        self,
        work_items: List[MMWorkItem],
        deadline: Optional[float] = None,
        scheduled=None,
        preserve_stacked: bool = False,
    ) -> Tuple[List[Any] | torch.Tensor, List[Any], List[Any]]:
        """Compute embeddings for all work items."""
        pending_items = [
            wi
            for wi in work_items
            if wi.embedding_result is None and not wi.waiting_for_cache
        ]
        # Only items actually computed here contribute to ViT throughput; cache
        # hits and followers of another request's in-flight compute must not be
        # counted as new tokens.
        pending_ids = {id(wi) for wi in pending_items}

        if scheduled is not None:
            for receipt in scheduled:
                self._scheduler.wait(receipt)
        elif pending_items:
            self._scheduler.submit_and_wait(pending_items, deadline=deadline)

        emb_res, pos_res, tensor_res = [], [], []
        computed_embedding_length = 0
        local_producers = {
            wi.cache_entry: wi
            for wi in work_items
            if wi.cache_state == "miss" and wi.cache_entry is not None
        }
        for wi in work_items:
            if wi.waiting_for_cache:
                producer = local_producers.get(wi.cache_entry)
                if producer is not None:
                    # The producer's cache publication may be deferred until
                    # GreenNet passes. Reuse its private result in this request.
                    wi.embedding_result = producer.embedding_result
                    wi.feature_hashes = producer.feature_hashes
                else:
                    wi.embedding_result = wi.cache_entry.wait(
                        timeout=wi.remaining_timeout_s()
                    )
            result = wi.embedding_result
            # Scheduler invariant: submit_and_wait either fills embedding_result
            # for every pending item or raises, so it is never None here.
            if result is None:
                raise RuntimeError(f"embedding_result not set for work item {wi}")
            if wi.cache_state == "miss" and wi.cache_entry is not None:
                # Immutable provenance for this cache generation. Set before
                # publication so asynchronous consumers can classify delivery.
                wi.cache_entry.remote_embedding_origin = getattr(
                    wi, "cache_source", "encoder"
                )
            if wi.feature_hashes is None and wi.cache_entry is not None:
                wi.feature_hashes = self._hash_key_cache.get(
                    wi.cache_key, wi.cache_entry.generation
                )
            if wi.feature_hashes is None and not wi.defer_feature_hashes:
                wi.complete_cache(result)
                # A cache-hit consumer may need to refill an evicted sidecar.
                # It does not own completion, and must not publish a pending
                # producer's private result before its inspection has passed.
                if (
                    wi.cache_state in ("complete", "in_progress")
                    and wi.cache_entry is not None
                    and wi.cache_entry.is_done
                ):
                    self._hash_key_cache.put_for_entry(
                        wi.cache_key,
                        wi.feature_hashes,
                        wi.cache_entry,
                        self._embedding_cache,
                    )
            source = getattr(wi, "cache_source", "encoder")
            remote_cache = getattr(wi, "remote_cache", None)
            if remote_cache is not None:
                remote_cache.record(
                    "result_selected",
                    key=wi.remote_cache_key,
                    trace_id=wi.remote_trace_id,
                    source=source,
                )
            if (
                preserve_stacked
                and len(work_items) == 1
                and wi.cache_entry is None
                and len(result) == 2
                and result[1] is None
                and isinstance(result[0], torch.Tensor)
                and result[0].ndim == 3
            ):
                # Native BERT callers can consume a whole batch without a Python
                # tensor view per image. Keep accounting and source release below.
                emb_res = result[0]
                wi_embeddings = emb_res
            else:
                wi_embeddings = maybe_tensor_to_list(result[0], ndim_threshold=2)
                emb_res.extend(wi_embeddings)
            if id(wi) in pending_ids:
                computed_embedding_length += _embedding_token_length(wi_embeddings)
            pos_res.extend(maybe_tensor_to_list(result[1], ndim_threshold=2))
            if len(result) > 2:
                tensor_res.extend(maybe_tensor_to_list(result[2], ndim_threshold=1))
            # Forward completion owns the H2D/consumer lifetime. The request
            # awaiting its verdict only needs the resulting embedding now.
            wi.preprocess_result = None
        if computed_embedding_length and not self.is_proxy_mode:
            _report_vit_metric(
                AccMetrics.VIT_EMBEDDING_TPS_METRIC,
                computed_embedding_length,
            )
        return emb_res, pos_res, tensor_res

    @staticmethod
    def _work_item_result_to_response(
        result: Any, feature_hashes: Optional[List[torch.Tensor]] = None
    ) -> MMEmbeddingRes:
        emb_res = maybe_tensor_to_list(result[0], ndim_threshold=2)
        pos_res = maybe_tensor_to_list(result[1], ndim_threshold=2)
        extra_res = (
            maybe_tensor_to_list(result[2], ndim_threshold=1) if len(result) > 2 else []
        )
        return MMEmbeddingRes(emb_res, pos_res, extra_res, feature_hashes)

    @vit_media.request
    def async_submit(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
    ) -> List[str]:
        """Asynchronously submit multimodal URLs for embedding computation.

        Each input is submitted independently, keyed by its own cache_key.
        Returns the list of cache keys. Inputs already in-progress or complete
        are not recomputed.
        """
        try:
            self._normalize_remote_url_inputs(mm_inputs)
            self._validate_inputs(mm_inputs)
            claims = self._claim_and_submit_async(
                mm_inputs,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
            )
            return [cache_key for cache_key, _ in claims]
        except Exception as error:
            self.report_vit_error(error)
            raise

    @_measure_vit_request(
        GaugeMetrics.VIT_REMOTE_MULTIMODAL_EMBEDDING_RT_METRIC, REMOTE_EMBEDDING
    )
    def get_prepared_v41_result(self, request, timeout_ms, input_inspection_enabled):
        """Serve schema-v1 preprocessed patches through the same bounded GPU queue."""
        typed = request.v41_inputs
        if typed.schema_version != 1 or request.multimodal_inputs:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, "Invalid V4.1 prepared image envelope"
            )
        from rtp_llm.utils.grpc_util import trans_tensor

        def records():
            for image in typed.images:
                yield {
                    "n_vit_h": image.n_vit_h,
                    "n_vit_w": image.n_vit_w,
                    "processor_identity": image.processor_identity,
                    "patches": trans_tensor(image.patches),
                    "types": torch.tensor(list(image.types), dtype=torch.int32),
                    "start": image.start,
                }

        if len(typed.images) > self._scheduler.max_request_images:
            raise MMSchedulerRequestTooLargeError(
                "V4.1 request exceeds image-count limit"
            )
        return self.submit_v41(
            records(), timeout_ms, input_inspection_enabled=input_inspection_enabled
        )

    def submit_v41(self, images, timeout_ms=0, *, input_inspection_enabled=None):
        """Legacy embedded and RPC clients share the normal ViT scheduler."""
        with _input_inspection_scope(input_inspection_enabled):
            if self._greennet_enabled():
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    "Input inspection requires original image URLs or data",
                )
        validate = getattr(self.mm_part, "validate_prepared_images", None)
        if validate is None:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "Prepared V4.1 images require a V4.1 model",
            )
        configured = self.vit_config.mm_timeout_ms
        budget = min(timeout_ms, configured) if timeout_ms > 0 else configured
        deadline = time.monotonic() + budget / 1000
        try:
            images = list(images)
            if len(images) > self._scheduler.max_request_images:
                raise MMSchedulerRequestTooLargeError(
                    "V4.1 request exceeds image-count limit"
                )
            images = validate(images)
        except (ValueError, RuntimeError) as error:
            if isinstance(error, MMSchedulerRequestTooLargeError):
                raise
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, str(error)
            ) from error
        items = []
        for image in images:
            item = MMWorkItem(
                [
                    MultimodalInput(
                        "", MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
                    )
                ],
                deadline=deadline,
            )
            item.preprocess_result = image
            estimate = self.mm_part.estimate_work(image, MMUrlType.IMAGE)
            if estimate is not None and not isinstance(estimate, MMWorkEstimate):
                raise TypeError("estimate_work must return MMWorkEstimate or None")
            item.work_estimate = estimate
            items.append(item)
        self.inc_query_num()
        try:
            embeddings, positions, extra = self._compute_embeddings(
                items, deadline=deadline
            )
            return MMEmbeddingRes(embeddings, positions, extra)
        finally:
            self.dec_query_num()

    @vit_media.request
    def get_embedding_result(
        self,
        mm_inputs: List[MultimodalInput],
        timeout_ms: int = 120000,
        request_id: int = 0,
        cancellation_event: Optional[threading.Event] = None,
        hashes_only: bool = False,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
        inspection_ticket: str = "",
    ) -> List[MMEmbeddingRes]:
        """Retrieve embedding results, blocking until ready if necessary.

        Each input is looked up independently by its cache_key.
        If a key was never submitted, queues it on the shared async executor.
        If in-progress, blocks until the computing thread finishes.
        If complete, returns immediately. With hashes_only, return sidecar hashes
        without exporting embeddings or promoting a CPU entry with cached hashes.
        """
        metric, source = (
            (GaugeMetrics.VIT_HASH_FILL_RT_METRIC, HASH_FILL)
            if hashes_only
            else (
                GaugeMetrics.VIT_REMOTE_MULTIMODAL_EMBEDDING_RT_METRIC,
                REMOTE_EMBEDDING,
            )
        )
        with (
            _measure_vit_request(metric, source),
            _input_inspection_scope(input_inspection_enabled),
        ):
            return self._get_embedding_result_impl(
                mm_inputs,
                timeout_ms=timeout_ms,
                request_id=request_id,
                cancellation_event=cancellation_event,
                hashes_only=hashes_only,
                inspection_ticket=inspection_ticket,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
            )

    def _get_embedding_result_impl(
        self,
        mm_inputs: List[MultimodalInput],
        timeout_ms: int = 120000,
        request_id: int = 0,
        cancellation_event: Optional[threading.Event] = None,
        hashes_only: bool = False,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
        inspection_ticket: str = "",
    ) -> List[MMEmbeddingRes]:
        claims: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        cached_inspection_inputs: List[MultimodalInput] = []
        cached_inspection_entries: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        current_entry: Optional[MMEmbeddingCacheEntry] = None
        deadline = time.monotonic() + timeout_ms / 1000.0
        try:
            self._normalize_remote_url_inputs(mm_inputs)
            self._validate_inputs(mm_inputs)
            tags = {"source": vit_request_source.get()}
            _report_image_count(mm_inputs, tags)
            self._raise_if_async_request_cancelled(request_id, cancellation_event)
            if time.monotonic() >= deadline:
                raise TimeoutError("ViT request deadline expired before submission")
            deferred_reads = [] if inspection_ticket else None
            if inspection_ticket:
                if not self.supports_deferred_inspection():
                    raise RuntimeError("ViT cannot defer this inspection")
                self._inspection.tickets.validate(
                    inspection_ticket,
                    (item.cache_key() for item in mm_inputs),
                    request_id,
                )
            inspect_cached = (
                bool(mm_inputs) and not inspection_ticket and self._greennet_enabled()
            )
            claims = self._claim_and_submit_async(
                mm_inputs,
                deferred_reads=deferred_reads,
                inspection_ticket=inspection_ticket,
                request_id=request_id,
                queue_timeout_ms=max(1, int((deadline - time.monotonic()) * 1000)),
                cancellation_event=cancellation_event,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
                cached_inspection_inputs=(
                    cached_inspection_inputs if inspect_cached else None
                ),
                cached_inspection_entries=(
                    cached_inspection_entries if inspect_cached else None
                ),
            )
            if inspection_ticket:
                request = SimpleNamespace(
                    id=external_request_id or str(request_id),
                    user_id=user_id,
                    service_name=service_name,
                    model_name=(inspection_fields.get() or {}).get("model", ""),
                    inspection_headers=inspection_fields.get() or {},
                )
                for index, (media, (key, entry)) in enumerate(zip(mm_inputs, claims)):
                    media_request = SimpleNamespace(
                        **vars(request),
                        upload_indices=(vit_media.input_index(media, index),),
                    )
                    token = current_network.set(getattr(self, "_media_network", None))
                    try:
                        decision = self._inspection.cached_decision(
                            key, entry, media, deadline, media_request
                        )
                    finally:
                        current_network.reset(token)
                    self._inspection.tickets.bind(
                        inspection_ticket, key, entry.generation, decision, request_id
                    )
            verdict = self._inspect_cached_inputs(
                cached_inspection_inputs,
                deadline=deadline,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                cancellation_event=cancellation_event,
                cache_entries=cached_inspection_entries,
            )
            if not verdict.passed:
                raise FtRuntimeException(
                    (
                        ExceptionType.UNSAFE_INPUT_CONTENT
                        if verdict.code == 2
                        else ExceptionType.MM_PROCESS_ERROR
                    ),
                    verdict.message or "data inspection failed",
                )
            inspected_entry_ids = {id(entry) for _, entry in cached_inspection_entries}
            results = []
            for input_index, (cache_key, entry) in enumerate(claims):
                current_entry = entry
                remaining = max(0.0, deadline - time.monotonic())
                preview = (
                    deferred_reads[input_index] if deferred_reads is not None else None
                )
                if preview is not None:
                    results.append(
                        self._read_computed_result(
                            preview, hashes_only, deadline, cancellation_event
                        )
                    )
                    continue
                with vit_media.stage(
                    "cache_wait", vit_media.current()[input_index : input_index + 1]
                ):
                    entry.wait_ready(
                        timeout=remaining, cancellation_event=cancellation_event
                    )
                if (
                    not inspection_ticket
                    and self._greennet_enabled()
                    and not entry.greennet_passed
                    and id(entry) not in inspected_entry_ids
                ):
                    raise FtRuntimeException(
                        ExceptionType.MM_PROCESS_ERROR,
                        "ViT embedding has no completed GreenNet inspection",
                    )
                self._raise_if_async_request_cancelled(request_id, cancellation_event)
                feature_hashes = self._hash_key_cache.get(cache_key, entry.generation)
                raw_result = None
                if not hashes_only or feature_hashes is None:
                    raw_result = entry.wait(
                        timeout=max(0.0, deadline - time.monotonic()),
                        # The hash op synchronizes its stream before returning
                        # CPU hashes. Queue producer dependencies on that stream
                        # instead of blocking this CPU thread before the hash.
                        wait_on_current_stream=feature_hashes is None,
                        cancellation_event=cancellation_event,
                    )
                if feature_hashes is None:
                    feature_hashes = work_item_ops._feature_hashes_from_result(
                        raw_result
                    )
                    # Hashing waits for primary embeddings. Also finish any
                    # opaque outputs produced on other devices before export.
                    hashed_devices = {
                        embedding.device
                        for embedding in maybe_tensor_to_list(
                            raw_result[0], ndim_threshold=2
                        )
                        if isinstance(embedding, torch.Tensor)
                        and embedding.is_cuda
                        and embedding.ndim > 0
                        and embedding.numel() > 0
                    }
                    for producer in entry.producer_streams:
                        if producer.device not in hashed_devices:
                            with cuda_graph_gate.operation():
                                producer.synchronize()
                    self._hash_key_cache.put_for_entry(
                        cache_key,
                        feature_hashes,
                        entry,
                        self._embedding_cache,
                    )
                if hashes_only:
                    results.append(MMEmbeddingRes([], feature_hashes=feature_hashes))
                else:
                    results.append(
                        self._work_item_result_to_response(raw_result, feature_hashes)
                    )
                del raw_result

            embedding_length = sum(
                (
                    sum(h.numel() for h in result.feature_hashes)
                    if hashes_only
                    else _embedding_token_length(result.embeddings)
                )
                for result in results
            )
            _report_vit_metric(
                GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC,
                embedding_length,
                tags,
            )
            # Count the ViT RPC's accepted results. With a ticket the frontend
            # still gates delivery on a subsequent inspection query.
            # Origin survives local reuse; this is not a new-remote-read count.
            for _, entry in claims:
                self._report_remote_acceptance(
                    entry, request_id, output="hashes" if hashes_only else "embeddings"
                )
            return results
        except Exception as error:
            self.cancel_queued_request(
                request_id, entries=[entry for _, entry in claims]
            )
            if isinstance(error, concurrent.futures.CancelledError):
                error = FtRuntimeException(
                    ExceptionType.CANCELLED_ERROR,
                    f"ViT request {request_id} was cancelled",
                )
            self.report_vit_error(error, current_entry)
            raise error

    @staticmethod
    def _read_computed_result(preview, hashes_only, deadline, cancellation_event):
        while not preview.done():
            if cancellation_event is not None and cancellation_event.is_set():
                raise concurrent.futures.CancelledError()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Waiting for ViT compute timed out")
            concurrent.futures.wait((preview,), timeout=min(0.05, remaining))
        raw, hashes, streams = preview.result()
        if not hashes_only or hashes is None:
            for stream in streams:
                with cuda_graph_gate.operation():
                    stream.synchronize()
        if hashes is None:
            hashes = work_item_ops._feature_hashes_from_result(raw)
        if hashes_only:
            return MMEmbeddingRes([], feature_hashes=hashes)
        return MMProcessEngine._work_item_result_to_response(raw, hashes)

    def _claim_and_submit_async(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        queue_timeout_ms: Optional[int] = None,
        cancellation_event: Optional[threading.Event] = None,
        user_id: str = "",
        service_name: str = "",
        deferred_reads=None,
        inspection_ticket: str = "",
        cached_inspection_inputs: Optional[List[MultimodalInput]] = None,
        cached_inspection_entries: Optional[
            List[Tuple[str, MMEmbeddingCacheEntry]]
        ] = None,
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
    ) -> List[Tuple[str, MMEmbeddingCacheEntry]]:
        self._raise_if_async_request_cancelled(request_id, cancellation_event)
        # Validate every input before creating any shared PENDING entries.
        inputs = []
        for mm_input in mm_inputs:
            if not _input_has_url(mm_input):
                raise ValueError(
                    "async embedding requires non-empty url for each input"
                )
            inputs.append((mm_input, mm_input.cache_key()))

        claims: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        pending: List[Tuple[MultimodalInput, str, MMEmbeddingCacheEntry]] = []
        media_inputs = vit_media.select_inputs(mm_inputs)
        # Match the override the async worker will use, including a disabled producer.
        with _input_inspection_scope(input_inspection_enabled):
            producer_inspects = self._greennet_enabled()
        caller_scope = verdict_scope(inspection_fields.get())
        try:
            for input_index, (mm_input, cache_key) in enumerate(inputs):
                with self._async_task_lock:
                    if self._stopped:
                        raise RuntimeError("MMProcessEngine stopped")
                    # Cache-free workers still coalesce the hash and embedding RPCs
                    # for one ticket while the original producer owns its audit.
                    ticket_key = (
                        (inspection_ticket, cache_key)
                        if inspection_ticket and not self._embedding_cache.enabled
                        else None
                    )
                    producer = (
                        self._ticket_producers.get(ticket_key) if ticket_key else None
                    )
                    if producer is None:
                        state, entry = self._async_cache.try_acquire(cache_key)
                    else:
                        state, entry = "in_progress", producer
                    vit_media.claim(media_inputs[input_index], entry, state)
                    claims.append((cache_key, entry))
                    if state != "miss" and cached_inspection_inputs is not None:
                        same_policy = (
                            getattr(
                                entry,
                                "inspection_scope",
                                None if inspection_fields.get() is not None else b"",
                            )
                            == caller_scope
                        )
                        reusable = same_policy and (
                            entry.greennet_passed
                            or (state == "in_progress" and entry.expects_greennet)
                        )
                        if not reusable or getattr(
                            self.mm_part, "inspection_verdict_is_request_scoped", False
                        ):
                            cached_inspection_inputs.append(mm_input)
                            if cached_inspection_entries is not None:
                                cached_inspection_entries.append((cache_key, entry))
                    if state == "miss":
                        if producer_inspects:
                            entry.upload_input_index = vit_media.input_index(
                                mm_input, input_index
                            )
                        entry.inspection_scope = caller_scope
                        entry.expects_greennet = producer_inspects
                        task = _AsyncComputeTask(cache_key, entry)
                        self._async_tasks[entry] = task
                        if ticket_key is not None:
                            task.ticket_key = ticket_key
                            self._ticket_producers[ticket_key] = entry
                        if deferred_reads is not None or (
                            producer_inspects and self.supports_deferred_inspection()
                        ):
                            entry.capture_compute_streams = True
                            task.computed = concurrent.futures.Future()
                        pending.append((mm_input, cache_key, entry))
                    if deferred_reads is not None:
                        task = self._async_tasks.get(entry)
                        deferred_reads.append(
                            task.computed if task is not None else None
                        )
                    if state == "complete" and is_current_cache_entry(
                        self._embedding_cache, cache_key, entry
                    ):
                        self._hash_key_cache.get(cache_key, entry.generation)
                    if state in ("miss", "in_progress"):
                        task = self._async_tasks.get(entry)
                        if task is not None:
                            task.request_ids.add(request_id)
                            self._async_request_tasks.setdefault(request_id, set()).add(
                                entry
                            )

            self._raise_if_async_request_cancelled(request_id, cancellation_event)
            self._submit_async_compute_batch(
                pending,
                request_id=request_id,
                queue_timeout_ms=queue_timeout_ms,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
            )
            self._raise_if_async_request_cancelled(request_id, cancellation_event)
            return claims
        except Exception as error:
            # Only this invocation can submit these new claims. Even if another
            # request joined one, an unsubmitted claim has no producer: fail it
            # and wake all waiters instead of leaving shared PENDING state.
            with self._async_task_lock:
                for _, cache_key, entry in pending:
                    task = self._async_tasks.get(entry)
                    if task is not None and task.future is None:
                        self._fail_async_compute(cache_key, entry, error)
                        self._forget_async_task_locked(entry)
            self.cancel_queued_request(
                request_id, entries=[entry for _, entry in claims]
            )
            raise

    def _raise_if_async_request_cancelled(
        self,
        request_id: int,
        cancellation_event: Optional[threading.Event],
    ) -> None:
        if cancellation_event is None or not cancellation_event.is_set():
            return
        self.cancel_queued_request(request_id)
        raise FtRuntimeException(
            ExceptionType.CANCELLED_ERROR,
            f"ViT request {request_id} was cancelled",
        )

    def _forget_async_task_locked(self, entry: MMEmbeddingCacheEntry) -> None:
        task = self._async_tasks.pop(entry, None)
        if task is None:
            return
        if task.ticket_key is not None:
            self._ticket_producers.pop(task.ticket_key, None)
        for request_id in task.request_ids:
            request_tasks = self._async_request_tasks.get(request_id)
            if request_tasks is None:
                continue
            request_tasks.discard(entry)
            if not request_tasks:
                self._async_request_tasks.pop(request_id, None)

    def cancel_queued_request(
        self, request_id: int, *, entries: Optional[List[MMEmbeddingCacheEntry]] = None
    ) -> int:
        """Cancel work that is still queued and exclusively owned by a request.

        Running futures are deliberately left alone. A deduplicated task remains
        queued while any other request still owns it.
        """
        cancelled = 0
        with self._async_task_lock:
            if entries is None:
                entries = list(self._async_request_tasks.pop(request_id, set()))
            else:
                # A failed submission must not cancel earlier work using the
                # same request id (including callers that use the default 0).
                owned = self._async_request_tasks.get(request_id, set())
                entries = list(owned.intersection(entries))
                owned.difference_update(entries)
                if not owned:
                    self._async_request_tasks.pop(request_id, None)
            for entry in entries:
                task = self._async_tasks.get(entry)
                if task is None:
                    continue
                task.request_ids.discard(request_id)
                if task.request_ids:
                    continue

                if task.future is None:
                    error = FtRuntimeException(
                        ExceptionType.CANCELLED_ERROR,
                        f"ViT request {request_id} was cancelled before submission",
                    )
                    self._fail_async_compute(task.cache_key, entry, error)
                    self._forget_async_task_locked(entry)
                    cancelled += 1
                else:
                    try:
                        future_cancelled = task.future.cancel()
                    except Exception as error:
                        # A custom Future can fail while cancelling. It is an
                        # exceptional result even though no worker started.
                        self._fail_async_compute(task.cache_key, entry, error)
                        logging.exception("Failed to cancel queued ViT work")
                        continue
                    if future_cancelled:
                        # Future.cancel() normally invokes the done callback
                        # synchronously, but fail explicitly as well so a
                        # custom Future cannot leave an unreported terminal
                        # result.
                        self._fail_async_compute(
                            task.cache_key,
                            entry,
                            FtRuntimeException(
                                ExceptionType.CANCELLED_ERROR,
                                "ViT async compute cancelled before execution",
                            ),
                        )
                        cancelled += 1

        if cancelled:
            logging.info(
                "Cancelled %d queued ViT task(s) for request %d",
                cancelled,
                request_id,
            )
        return cancelled

    def _try_reserve_async_slots(self, count: int) -> Tuple[bool, int]:
        if count <= 0:
            return True, self._async_admitted
        with self._async_admission_lock:
            if self._async_admitted + count > self._async_admission_capacity:
                return False, self._async_admitted
            self._async_admitted += count
            return True, self._async_admitted

    def _release_async_slots(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._async_admission_lock:
            self._async_admitted -= count
            if self._async_admitted < 0:
                logging.error(
                    "MMProcessEngine: async admission count underflow: %d",
                    self._async_admitted,
                )
                self._async_admitted = 0

    def _resolve_async_timeout_ms(
        self,
        pending: List[Tuple[MultimodalInput, str, MMEmbeddingCacheEntry]],
        queue_timeout_ms: Optional[int],
    ) -> int:
        if queue_timeout_ms is not None and queue_timeout_ms > 0:
            return queue_timeout_ms
        per_input_timeouts = [
            item.mm_preprocess_config.mm_timeout_ms
            for item, _, _ in pending
            if item.mm_preprocess_config.mm_timeout_ms > 0
        ]
        return max(per_input_timeouts, default=self.vit_config.mm_timeout_ms)

    def _fail_async_compute(
        self,
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        error: Exception,
    ) -> None:
        self.report_vit_error(error, entry)
        vit_media.finish_producer(entry, error)
        with self._async_task_lock:
            task = self._async_tasks.get(entry)
            if (
                task is not None
                and task.computed is not None
                and not task.computed.done()
            ):
                task.computed.set_exception(error)
        try:
            if isinstance(error, FtRuntimeException):
                # Both embedding and inspection waiters need the original RPC code.
                entry.set_greennet_error(error)
            elif not entry.is_greennet_decided:
                verdict = GreenNetVerdict(passed=False, code=11, message=str(error))
                try:
                    if getattr(error, "_vit_error_qps_reported", False):
                        setattr(verdict, "_vit_error_qps_reported", True)
                except Exception:
                    pass
                entry.set_greennet_verdict(verdict)
        except Exception as verdict_error:
            # Keep the cache terminal transition even if the optional safety
            # verdict bookkeeping fails. The request error was already counted.
            self.report_vit_error(verdict_error, entry)
            logging.exception("Failed to publish ViT failure verdict")
        try:
            self._embedding_cache.fail(cache_key, entry, error)
        except Exception as cache_error:
            self.report_vit_error(cache_error, entry)
            logging.exception("Failed to publish ViT failure to embedding cache")
            raise

    def _on_async_compute_done(
        self,
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        future: concurrent.futures.Future,
    ) -> None:
        # CPU/GPU work may have handed off to a verdict continuation. Keep its
        # ownership and admission slot until publication, without keeping an
        # async-compute thread blocked on network inspection.
        try:
            continuation = None if future.cancelled() else future.result()
        except Exception:
            continuation = None  # normal error accounting below
        if isinstance(continuation, concurrent.futures.Future):
            with self._async_task_lock:
                task = self._async_tasks.get(entry)
                if task is not None:
                    task.future = continuation
                continuation.add_done_callback(
                    lambda completed: self._on_async_compute_done(
                        cache_key, entry, completed
                    )
                )
            return
        with self._async_task_lock:
            try:
                if future.cancelled():
                    error = FtRuntimeException(
                        ExceptionType.CANCELLED_ERROR,
                        "ViT async compute cancelled before execution",
                    )
                    self._fail_async_compute(cache_key, entry, error)
                    return

                error = future.exception()
                if error is not None:
                    self._fail_async_compute(cache_key, entry, error)
            except Exception as callback_error:
                # Future inspection itself can fail for unusual Future
                # implementations; it is still an exceptional ViT result.
                self._fail_async_compute(cache_key, entry, callback_error)
            finally:
                vit_media.finish_producer(entry)
                try:
                    self._forget_async_task_locked(entry)
                except Exception as cleanup_error:
                    self.report_vit_error(cleanup_error, entry)
                    logging.exception("Failed to remove completed ViT async task")
                try:
                    self._release_async_slots()
                except Exception as cleanup_error:
                    self.report_vit_error(cleanup_error, entry)
                    logging.exception("Failed to release ViT async admission slot")

    @vit_media.compute_task
    def _run_async_compute(
        self,
        mm_inputs: List[MultimodalInput],
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        request_id: int,
        deadline: float,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
        fields: Optional[Dict[str, str]] = None,
    ) -> Optional[concurrent.futures.Future]:
        if time.monotonic() >= deadline:
            error = FtRuntimeException(
                ExceptionType.GENERATE_TIMEOUT,
                "ViT queue wait timed out before execution",
            )
            vit_media.end_compute_queue(entry, error)
            self._fail_async_compute(cache_key, entry, error)
            return
        vit_media.end_compute_queue(entry)
        with inspection_context(fields):
            return self._async_compute(
                mm_inputs,
                cache_key,
                entry,
                request_id,
                deadline=deadline,
                user_id=user_id,
                service_name=service_name,
                external_request_id=external_request_id,
                region=region,
                input_inspection_enabled=input_inspection_enabled,
            )

    def _submit_async_compute_batch(
        self,
        pending: List[Tuple[MultimodalInput, str, MMEmbeddingCacheEntry]],
        request_id: int = 0,
        queue_timeout_ms: Optional[int] = None,
        user_id: str = "",
        service_name: str = "",
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
    ) -> None:
        if not pending:
            return

        # Serialize submission with cancellation so a request cannot create new
        # queued work after its cancellation callback has already run.
        with self._async_task_lock:
            if self._stopped:
                raise RuntimeError("MMProcessEngine stopped")
            active_pending = [
                item
                for item in pending
                if item[2] in self._async_tasks
                and self._async_tasks[item[2]].request_ids
            ]
            if not active_pending:
                return

            accepted, admitted = self._try_reserve_async_slots(len(active_pending))
            if not accepted:
                error = FtRuntimeException(
                    ExceptionType.CONCURRENCY_LIMIT_ERROR,
                    "ViT queue is full: "
                    f"admitted={admitted}, capacity={self._async_admission_capacity}, "
                    f"requested={len(active_pending)}",
                )
                logging.warning(error.message)
                _report_vit_metric(AccMetrics.VIT_QUEUE_REJECT_QPS_METRIC, 1)
                for _, cache_key, entry in active_pending:
                    vit_media.end_compute_queue(entry, error)
                    self._fail_async_compute(cache_key, entry, error)
                    self._forget_async_task_locked(entry)
                raise error

            timeout_ms = self._resolve_async_timeout_ms(
                active_pending, queue_timeout_ms
            )
            deadline = time.monotonic() + timeout_ms / 1000.0
            submitted = 0
            try:
                for mm_input, cache_key, entry in active_pending:
                    media = getattr(entry, "_vit_media_producer", None)
                    if media is not None:
                        media.begin("compute.queue")
                    future = self._async_compute_executor.submit(
                        self._run_async_compute,
                        [mm_input],
                        cache_key,
                        entry,
                        request_id,
                        deadline,
                        user_id,
                        service_name,
                        external_request_id,
                        region,
                        input_inspection_enabled,
                        inspection_fields.get(),
                    )
                    self._async_tasks[entry].future = future
                    future.add_done_callback(
                        lambda completed, key=cache_key, cache_entry=entry: self._on_async_compute_done(
                            key, cache_entry, completed
                        )
                    )
                    submitted += 1
            except Exception as error:
                self.report_vit_error(error)
                unsubmitted = active_pending[submitted:]
                self._release_async_slots(len(unsubmitted))
                for _, cache_key, entry in unsubmitted:
                    self._fail_async_compute(cache_key, entry, error)
                    self._forget_async_task_locked(entry)
                raise

    def _async_compute(
        self,
        mm_inputs: List[MultimodalInput],
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        *,
        deadline: float,
        external_request_id: str = "",
        region: Optional[str] = None,
        input_inspection_enabled: Optional[bool] = None,
    ) -> Optional[concurrent.futures.Future]:
        # Executor threads do not inherit the submitting request's context, so
        # the override must be applied here for _begin_greennet to see it.
        with _input_inspection_scope(input_inspection_enabled):
            return self._async_compute_impl(
                mm_inputs,
                cache_key,
                entry,
                request_id,
                user_id=user_id,
                service_name=service_name,
                deadline=deadline,
                external_request_id=external_request_id,
                region=region,
            )

    def _async_compute_impl(
        self,
        mm_inputs: List[MultimodalInput],
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        *,
        deadline: float,
        external_request_id: str = "",
        region: Optional[str] = None,
    ) -> Optional[concurrent.futures.Future]:
        upload_urls = None if self.vit_config.disable_access_log else {}
        handle = None
        if not self.is_proxy_mode:
            _report_vit_metric(AccMetrics.VIT_QPS_METRIC, 1, {"source": "mm_embedding"})
        try:
            # Worker-source adapters preserve inference URLs; legacy adapters
            # retain their rewrite contract. The verdict callback stamps the
            # entry independently of GPU completion.
            rewritten, verdict_future, handle, remote_probe = (
                self._begin_embedding_miss(
                    mm_inputs,
                    cache_key,
                    entry,
                    request_id,
                    user_id=user_id,
                    service_name=service_name,
                    external_request_id=external_request_id,
                    upload_urls=upload_urls,
                    deadline=deadline,
                )
            )
            # ViT embedding runs concurrently with inspection.
            _, work_items = self._mm_embedding_impl(
                rewritten,
                upload_log=(verdict_future, upload_urls),
                inspection_handle=handle,
                cache_claim=(cache_key, entry, "miss"),
                remote_probe=remote_probe,
                defer_cache_complete=True,
                request_id=request_id,
                external_request_id=external_request_id,
                region=region,
                report_embedding_length=False,
                report_image_count=False,
                report_vit_error=False,
                report_request_metrics=False,
                deadline=deadline,
                # No routing metadata is retained when both caches are off.
                # get_embedding_result orders the hash after its producer and
                # computes the response hashes once, outside compute admission.
                defer_feature_hashes=(
                    not self._embedding_cache.enabled
                    and not self._hash_key_cache.enabled
                    # A cache entry claimed before a resize keeps its original
                    # completion/transfer callbacks and must use their path.
                    and not entry.has_read_callback
                ),
            )

            with self._async_task_lock:
                task = self._async_tasks.get(entry)
                if (
                    task is not None
                    and task.computed is not None
                    and not task.computed.done()
                ):
                    item = work_items[0]
                    task.computed.set_result(
                        (
                            item.embedding_result,
                            item.feature_hashes,
                            item.embedding_producer_streams or [],
                        )
                    )

            def publish(verdict):
                if verdict is None:
                    raise RuntimeError("async GreenNet returned no verdict")
                if not verdict.passed:
                    raise FtRuntimeException(
                        (
                            ExceptionType.UNSAFE_INPUT_CONTENT
                            if verdict.code == 2
                            else ExceptionType.MM_PROCESS_ERROR
                        ),
                        verdict.message or "data inspection failed",
                    )
                if verdict_future is not None or not entry.greennet_passed:
                    entry.set_greennet_verdict(
                        verdict, checked=self._greennet_enabled()
                    )
                raw_result = work_items[0].embedding_result
                if raw_result is None:
                    raise RuntimeError("async embedding did not produce a cache value")
                work_items[0].complete_cache(raw_result, force=True)
                if not self.is_proxy_mode:
                    _report_vit_metric(AccMetrics.VIT_SUCCESS_QPS_METRIC, 1)

            if verdict_future is not None:
                owned_handle = handle
                completion = continue_after(
                    verdict_future,
                    self._async_compute_executor,
                    publish,
                    lambda: self._cancel_greennet(owned_handle),
                    lambda error: self._fail_async_compute(cache_key, entry, error),
                )
                handle = None  # continuation owns cancellation and publication
                return completion
            publish(GreenNetVerdict(passed=True))
        except Exception as e:
            # If greennet never decided (preprocess crash etc.), surface a
            # process-error verdict so WaitGreenNetVerdict doesn't hang.
            self._fail_async_compute(cache_key, entry, e)
        finally:
            self._cancel_greennet(handle)

    def start_remote_embedding_cache(self) -> None:
        """Connect KVCM at service startup, after the engine is initialized."""
        if self._remote_cache_init is None:
            return
        from rtp_llm.multimodal.mm_remote_embedding_cache import MMRemoteEmbeddingCache

        model_config, kv_cache_config, device = self._remote_cache_init
        self._remote_embedding_cache = MMRemoteEmbeddingCache.from_configs(
            model_config,
            self.vit_config,
            kv_cache_config=kv_cache_config,
            request_scoped_inspection=getattr(
                self.mm_part, "inspection_verdict_is_request_scoped", False
            ),
            device=device,
        )
        self._remote_cache_init = None
        logging.info(
            "ViT shared remote cache enabled; accepted encoder results upload directly"
        )

    def stop(self) -> None:
        """Shutdown asynchronous work, the scheduler and preprocessing workers."""
        with self._async_task_lock:
            if self._stopped:
                return
            self._stopped = True
        self._async_compute_executor.shutdown(wait=True, cancel_futures=True)
        self.preprocess_executor.shutdown()
        scheduler_closed = self._scheduler.close()
        close_executor = getattr(self.mm_part, "close_embedding_executor", None)
        if scheduler_closed and close_executor is not None:
            close_executor()
        self._shutdown_greennet_loop()
        if getattr(self, "_media_network", None) is not None:
            self._media_network.close()
            self._media_network = None
        self._embedding_cache.close()
        self._embedding_cache.clear(RuntimeError("MMProcessEngine stopped"))
        self._hash_key_cache.clear()
        if self._remote_embedding_cache is not None:
            self._remote_embedding_cache.close()
