import asyncio
import concurrent.futures
import gc
import logging
import multiprocessing.pool
import os
import signal
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.profiler

from rtp_llm.access_logger.access_logger import MMAccessLogger
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.log_config import get_log_path
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import ProfilingDebugLoggingConfig, VitConfig
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MultimodalInputsPB
from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal.greennet_hook import GreenNetVerdict, get_greennet_provider
from rtp_llm.multimodal.mm_embedding_cache import (
    MMEmbeddingAsyncCache,
    MMEmbeddingCache,
    MMEmbeddingCacheEntry,
    MMHashKeyCache,
    _current_cuda_streams,
)
from rtp_llm.multimodal.mm_profiler import MMProfiler
from rtp_llm.multimodal.mm_scheduler import (
    MMScheduler,
    MMSchedulerError,
    MMSchedulerRequestTooLargeError,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MMWorkEstimate,
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_util import (
    collect_download_timing,
    configure_oss_internal_endpoint_rewrite,
    maybe_tensor_to_list,
    trans_mm_input,
    url_data_cache_,
    vit_emb_cache_,
)
from rtp_llm.multimodal.vit_metrics import (
    VitMetricSample,
    collect_vit_preprocess_metrics,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput, get_multimodal_feature_hash
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate
from rtp_llm.utils.time_util import Timer, timer_wrapper

_worker_vit_config: Optional[VitConfig] = None
_worker_preprocess_params: Optional[dict] = None
_worker_preprocess_func: Optional[Callable] = None


def _parallel_preprocess_workers(vit_config: Optional[VitConfig]) -> int:
    cfg_workers = int(getattr(vit_config, "mm_preprocess_max_workers", 4) or 4)
    return max(6, min(8, max(4, cfg_workers)))


class _PreprocessTaskError(Exception):
    """Keep task I/O failures distinct from broken pool communication."""

    def __init__(self, error: Exception):
        super().__init__(error)
        self.error = error


def _run_preprocess_task(
    preprocess_func: Callable,
    mm_inputs: List[MultimodalInput],
    vit_config: VitConfig,
    preprocess_params: dict,
) -> Tuple[Any, float, float, List[VitMetricSample]]:
    """Run preprocessing and return total and media-load durations in ms."""
    with collect_vit_preprocess_metrics() as preprocess_metrics:
        with collect_download_timing() as download_timing:
            with Timer() as route_timer:
                result = preprocess_func(mm_inputs, vit_config, **preprocess_params)
    return (
        result,
        route_timer.cost_ms(),
        download_timing.elapsed_ms,
        preprocess_metrics.samples,
    )


def _embedding_token_length(embeddings: List[Any]) -> int:
    """Return the total visual-token length represented by embedding tensors."""
    total = 0
    for embedding in embeddings:
        if isinstance(embedding, torch.Tensor):
            # Embeddings are normally [tokens, hidden]. A 1-D tensor is a
            # single token vector, so its hidden dimension must not be counted
            # as the token length.
            total += int(embedding.shape[0]) if embedding.ndim >= 2 else 1
            continue
        try:
            total += len(embedding)
        except TypeError:
            logging.warning(
                "Cannot derive embedding length from %s", type(embedding).__name__
            )
    return total


def _validate_embedding_result(result: Any) -> None:
    """Reject tensors that cannot represent visual tokens before caching."""
    embeddings = result[0]
    if isinstance(embeddings, torch.Tensor):
        # Check stacked tensors before splitting: a zero leading dimension
        # would otherwise become an empty list and bypass per-tensor validation.
        embeddings = [embeddings]
    for index, embedding in enumerate(embeddings or []):
        if isinstance(embedding, torch.Tensor) and embedding.ndim == 0:
            raise ValueError(
                f"ViT returned scalar embedding at index {index}; "
                "expected a visual-token tensor"
            )
        if isinstance(embedding, torch.Tensor) and embedding.numel() == 0:
            raise ValueError(
                f"ViT returned empty embedding at index {index}: "
                f"shape={tuple(embedding.shape)}; expected non-empty visual tokens"
            )


@cuda_graph_gate.operation()
def _feature_hashes_from_result(result: Any) -> List[torch.Tensor]:
    """Build one sidecar hash tensor for every validated embedding tensor."""
    _validate_embedding_result(result)
    embeddings = maybe_tensor_to_list(result[0], ndim_threshold=2)
    if (
        len(embeddings) >= 2
        and all(
            isinstance(e, torch.Tensor)
            and e.ndim >= 2
            and e.shape[0] > 0
            and e.shape[1:] == embeddings[0].shape[1:]
            and e.dtype == embeddings[0].dtype
            and e.device == embeddings[0].device
            for e in embeddings
        )
    ):
        split_sizes = [int(e.shape[0]) for e in embeddings]
        cat_hashes = get_multimodal_feature_hash(torch.cat(embeddings, dim=0))
        hashes = list(torch.split(cat_hashes, split_sizes))
    else:
        hashes = [get_multimodal_feature_hash(embedding) for embedding in embeddings]
    extra = maybe_tensor_to_list(result[2], ndim_threshold=1) if len(result) > 2 else []
    if (
        extra
        and len(extra) == len(embeddings)
        and all(
            isinstance(ids, torch.Tensor)
            and ids.dtype == torch.int32
            and ids.ndim == 1
            and ids.numel() == embedding.shape[0]
            for ids, embedding in zip(extra, embeddings)
        )
    ):
        import hashlib

        # Equal media embeddings with different vocabulary IDs or positions
        # must not share language-model KV state (e.g. PLE and MRoPE).
        identity = hashlib.sha256()
        for tensor in [*extra, *maybe_tensor_to_list(result[1], ndim_threshold=2)]:
            if tensor.device.type != "cpu":
                raise ValueError(
                    "semantic IDs and media coordinates must be produced on CPU"
                )
            arr = tensor.contiguous().numpy()
            identity.update(memoryview(arr))
        salt = int.from_bytes(identity.digest()[:4], "little", signed=True)
        hashes = [(value.to(torch.int64) ^ salt).to(torch.int32) for value in hashes]
    return hashes


def _worker_initializer(
    vit_config: VitConfig,
    preprocess_params: dict,
    preprocess_func: Callable,
) -> None:
    """
    每个工作进程启动时调用的初始化函数。
    接收一次不变的参数，并将其存储在进程的全局变量中。
    """
    global _worker_vit_config, _worker_preprocess_params, _worker_preprocess_func
    # 让工作进程忽略 SIGINT 信号，这样主进程的 Ctrl+C 不会杀死它们
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    configure_oss_internal_endpoint_rewrite(
        vit_config.enable_oss_internal_endpoint_rewrite
    )
    _worker_vit_config = vit_config
    _worker_preprocess_params = preprocess_params
    _worker_preprocess_func = preprocess_func
    url_data_cache_.resize_cache(vit_config.url_cache_item_num)
    logging.info(f"Worker process {os.getpid()} initialized.")


def _worker_process_task(
    mm_inputs: List[MultimodalInput],
) -> Tuple[Any, float, float, List[VitMetricSample]]:
    """
    只接收变化的 `mm_inputs` 参数。
    """
    if _worker_preprocess_func is None:
        raise RuntimeError("Worker process has not been initialized correctly.")

    try:
        return _run_preprocess_task(
            _worker_preprocess_func,
            mm_inputs,
            _worker_vit_config,
            _worker_preprocess_params,
        )
    except (OSError, EOFError) as error:
        # Invalid images and task I/O errors must not tear down healthy workers
        # or discard unrelated requests that are queued in the same pool.
        raise _PreprocessTaskError(error) from error


def _unpack_preprocess_result(payload: Any) -> Tuple[Any, float, float]:
    """Read the four-field result returned by both preprocess executors."""
    result, total_ms, download_ms, samples = payload
    total_ms, download_ms = float(total_ms), float(download_ms)
    _report_vit_preprocess_samples(samples)
    # Clock/context overhead must never make the derived remainder negative.
    download_ms = max(0.0, min(download_ms, total_ms))
    return result, total_ms, download_ms


def _report_preprocess_timing(total_ms: float, download_ms: float) -> None:
    """Report the two non-overlapping preprocessing components in milliseconds."""
    kmonitor.report(GaugeMetrics.VIT_PREPROCESS_RT_METRIC, total_ms)
    kmonitor.report(GaugeMetrics.VIT_DOWNLOAD_RT_METRIC, download_ms)
    kmonitor.report(
        GaugeMetrics.VIT_PREPROCESS_OTHER_RT_METRIC, max(0.0, total_ms - download_ms)
    )


def _report_preprocess_queue_size(queue_size: int) -> None:
    """Report the number of preprocessing work items not yet completed."""
    try:
        kmonitor.report(
            GaugeMetrics.VIT_PREPROCESS_QUEUE_SIZE_METRIC, max(0, int(queue_size))
        )
    except Exception:
        # Telemetry must never change the preprocessing result.
        logging.exception("Failed to report ViT preprocess queue size")


def _count_images(mm_inputs: List[MultimodalInput]) -> int:
    """Count image-like inputs without treating videos or audio as images."""
    return sum(
        mm_input.mm_type in (MMUrlType.DEFAULT, MMUrlType.IMAGE)
        for mm_input in mm_inputs
    )


def _report_image_count(mm_inputs: List[MultimodalInput]) -> None:
    """Report the image count once for the current logical request."""
    try:
        kmonitor.report(
            GaugeMetrics.VIT_IMAGE_COUNT_METRIC,
            _count_images(mm_inputs),
        )
    except Exception:
        # Telemetry must never change the multimodal request result.
        logging.exception("Failed to report ViT image count")


def _report_vit_preprocess_samples(samples: List[VitMetricSample]) -> None:
    for sample in samples:
        kmonitor.report(sample.metric, sample.value, sample.tags)


class PreprocessExecutor:
    """预处理执行器抽象基类，封装预处理逻辑"""

    def submit(self, work_item: "MMWorkItem") -> None:
        raise NotImplementedError

    def submit_batch(self, work_items: List["MMWorkItem"]) -> None:
        for work_item in work_items:
            self.submit(work_item)

    def get_result(self, work_item: "MMWorkItem") -> None:
        raise NotImplementedError

    def shutdown(self) -> None:
        pass


class LocalPreprocessExecutor(PreprocessExecutor):
    """本地预处理执行器（并行解码 N>=2 项）"""

    def __init__(
        self,
        preprocess_func: Callable,
        vit_config: VitConfig,
        preprocess_params: dict,
    ):
        self.preprocess_func = preprocess_func
        self.vit_config = vit_config
        self.preprocess_params = preprocess_params
        self._parallel_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._parallel_pool_lock = threading.Lock()
        _report_preprocess_queue_size(0)

    def _get_parallel_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        pool = self._parallel_pool
        if pool is not None:
            return pool
        with self._parallel_pool_lock:
            if self._parallel_pool is None:
                self._parallel_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_parallel_preprocess_workers(self.vit_config),
                    thread_name_prefix="mm-local-preprocess",
                )
            return self._parallel_pool

    def submit(self, work_item: "MMWorkItem") -> None:
        if not work_item.should_preprocess:
            return

        try:
            result, preprocess_time, download_time, samples = _run_preprocess_task(
                self.preprocess_func,
                work_item.mm_inputs,
                self.vit_config,
                self.preprocess_params,
            )
            work_item.preprocess_result = result
            # 使用简单的对象模拟 future 行为
            work_item.future = _LocalResult(
                result, preprocess_time, download_time, samples
            )
        except Exception as e:
            logging.error(f"Error in local preprocessing: {e}", exc_info=True)
            raise

    def submit_batch(self, work_items: List["MMWorkItem"]) -> None:
        pending = [wi for wi in work_items if wi.should_preprocess]
        if len(pending) <= 1:
            for wi in work_items:
                self.submit(wi)
            return
        pool = self._get_parallel_pool()
        for wi in pending:
            wi.future = pool.submit(
                _run_preprocess_task,
                self.preprocess_func,
                wi.mm_inputs,
                self.vit_config,
                self.preprocess_params,
            )

    def get_result(self, work_item: "MMWorkItem") -> None:
        if work_item.future is None:
            if work_item.embedding_result is None:
                raise ValueError("Embedding result and future cannot both be None")
            return

        try:
            if isinstance(work_item.future, concurrent.futures.Future):
                try:
                    payload = work_item.future.result(
                        timeout=work_item.remaining_timeout_s()
                    )
                except concurrent.futures.TimeoutError as e:
                    raise TimeoutError(
                        f"Preprocessing timeout after {work_item.mm_timeout_ms}ms"
                    ) from e
                (
                    work_item.preprocess_result,
                    preprocess_time,
                    download_time,
                ) = _unpack_preprocess_result(payload)
            else:
                _, preprocess_time, download_time = _unpack_preprocess_result(
                    work_item.future.get()
                )
            _report_preprocess_timing(preprocess_time, download_time)
        except Exception as e:
            logging.error(f"Error getting local preprocess result: {e}", exc_info=True)
            raise

    def shutdown(self) -> None:
        with self._parallel_pool_lock:
            pool = self._parallel_pool
            self._parallel_pool = None
        if pool is not None:
            pool.shutdown(wait=False)


class ThreadedPreprocessExecutor(PreprocessExecutor):
    """Thread-pool preprocessing executor avoiding subprocess spawn and tensor IPC."""

    def __init__(
        self,
        vit_config: VitConfig,
        preprocess_params: dict,
        preprocess_func: Callable,
    ):
        self.vit_config = vit_config
        self.preprocess_params = preprocess_params
        self.preprocess_func = preprocess_func
        max_workers = max(1, int(vit_config.mm_preprocess_max_workers))
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="mm-preprocess",
        )
        self._preprocess_queue_lock = threading.Lock()
        self._pending_preprocess_tasks: Set[int] = set()
        self._next_preprocess_task_id = 0
        _report_preprocess_queue_size(0)

    def _track_preprocess_task(self) -> int:
        with self._preprocess_queue_lock:
            self._next_preprocess_task_id += 1
            task_id = self._next_preprocess_task_id
            self._pending_preprocess_tasks.add(task_id)
            queue_size = len(self._pending_preprocess_tasks)
        _report_preprocess_queue_size(queue_size)
        return task_id

    def _finish_preprocess_task(self, task_id: int) -> None:
        with self._preprocess_queue_lock:
            if task_id not in self._pending_preprocess_tasks:
                return
            self._pending_preprocess_tasks.remove(task_id)
            queue_size = len(self._pending_preprocess_tasks)
        _report_preprocess_queue_size(queue_size)

    def submit(self, work_item: "MMWorkItem") -> None:
        if not work_item.should_preprocess:
            return
        task_id = self._track_preprocess_task()
        try:
            future = self.pool.submit(
                _run_preprocess_task,
                self.preprocess_func,
                work_item.mm_inputs,
                self.vit_config,
                self.preprocess_params,
            )
            future.add_done_callback(lambda _f: self._finish_preprocess_task(task_id))
            work_item.future = future
        except Exception:
            self._finish_preprocess_task(task_id)
            raise

    def get_result(self, work_item: "MMWorkItem") -> None:
        if work_item.future is None:
            if work_item.embedding_result is None:
                raise ValueError("Embedding result and future cannot both be None")
            return
        try:
            payload = work_item.future.result(timeout=work_item.remaining_timeout_s())
            (
                work_item.preprocess_result,
                preprocess_time,
                download_time,
            ) = _unpack_preprocess_result(payload)
            _report_preprocess_timing(preprocess_time, download_time)
        except concurrent.futures.TimeoutError as e:
            raise TimeoutError(
                f"Preprocessing timeout after {work_item.mm_timeout_ms}ms"
            ) from e

    def shutdown(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False)
            self.pool = None


class MultiprocessPreprocessExecutor(PreprocessExecutor):
    """多进程预处理执行器

    Crash recovery: when a worker process dies or becomes unresponsive, the pool
    is automatically torn down and recreated via ``_rebuild_pool()``.  This is
    triggered in two paths:
      1. submit() — catches BrokenPipeError/OSError/EOFError, rebuilds, retries once.
      2. get_result() — catches the same errors or consecutive timeouts exceeding
         ``_max_consecutive_timeouts``, then rebuilds for subsequent requests.
    """

    def __init__(
        self,
        mp_context: multiprocessing.context.BaseContext,
        vit_config: VitConfig,
        preprocess_params: dict,
        preprocess_func: Callable,
    ):
        self.mp_context = mp_context
        self.vit_config = vit_config
        self.preprocess_params = preprocess_params
        self.preprocess_func = preprocess_func
        self.pool: Optional[multiprocessing.pool.Pool] = None
        self._consecutive_timeouts = 0
        self._max_consecutive_timeouts = vit_config.mm_preprocess_max_workers
        # Track accepted work items independently of multiprocessing.Pool's
        # private task queue. The gauge includes both running and waiting tasks.
        self._preprocess_queue_lock = threading.Lock()
        self._pending_preprocess_tasks: Set[int] = set()
        self._next_preprocess_task_id = 0
        # Serializes submissions, timeout-counter updates, and pool rebuilds.
        self._pool_lock = threading.Lock()
        _report_preprocess_queue_size(0)
        self._create_pool()

    def _create_pool(self) -> None:
        """创建进程池"""
        logging.info(
            f"Creating multiprocessing pool for preprocessing with {self.vit_config.mm_preprocess_max_workers} workers"
        )
        self.pool = self.mp_context.Pool(
            processes=self.vit_config.mm_preprocess_max_workers,
            initializer=_worker_initializer,
            initargs=(
                self.vit_config,
                self.preprocess_params,
                self.preprocess_func,
            ),
        )

    def _track_preprocess_task(self) -> int:
        with self._preprocess_queue_lock:
            self._next_preprocess_task_id += 1
            task_id = self._next_preprocess_task_id
            self._pending_preprocess_tasks.add(task_id)
            queue_size = len(self._pending_preprocess_tasks)
        _report_preprocess_queue_size(queue_size)
        return task_id

    def _finish_preprocess_task(self, task_id: int) -> None:
        with self._preprocess_queue_lock:
            if task_id not in self._pending_preprocess_tasks:
                return
            self._pending_preprocess_tasks.remove(task_id)
            queue_size = len(self._pending_preprocess_tasks)
        _report_preprocess_queue_size(queue_size)

    def _clear_preprocess_tasks(self) -> None:
        with self._preprocess_queue_lock:
            if not self._pending_preprocess_tasks:
                return
            self._pending_preprocess_tasks.clear()
        _report_preprocess_queue_size(0)

    def _apply_async(self, work_item: "MMWorkItem", task_id: int) -> Any:
        return self.pool.apply_async(
            _worker_process_task,
            args=(work_item.mm_inputs,),
            callback=lambda _result: self._finish_preprocess_task(task_id),
            error_callback=lambda _error: self._finish_preprocess_task(task_id),
        )

    def _rebuild_pool(self) -> None:
        """Tear down the current pool and create a fresh one.

        Called when a worker dies / the pool's manager pipes are broken — without this
        the pool stays in a permanently-unusable state and every subsequent submit fails.
        """
        old = self.pool
        self.pool = None
        self._clear_preprocess_tasks()
        try:
            if old is not None:
                old.terminate()
                old.join()
        except Exception as e:
            logging.warning(f"terminate broken pool failed: {e}")
        self._create_pool()

    def submit(self, work_item: "MMWorkItem") -> None:
        if not work_item.should_preprocess:
            return

        task_id: Optional[int] = None
        try:
            # Serialize submission with pool rebuilds. This keeps a task from
            # being submitted to an old pool while its queue accounting resets.
            with self._pool_lock:
                # A previous rebuild may have failed to create its replacement.
                if self.pool is None:
                    self._create_pool()
                # Track only after taking the rebuild lock. Otherwise a pool
                # rebuild can clear the task between accounting and submit.
                task_id = self._track_preprocess_task()
                try:
                    work_item.future = self._apply_async(work_item, task_id)
                except (BrokenPipeError, OSError, EOFError) as e:
                    # multiprocessing.Pool surfaces broken state via these —
                    # rebuild and retry once.
                    logging.error(
                        f"Pool broken on submit, rebuilding: {e}", exc_info=True
                    )
                    self._finish_preprocess_task(task_id)
                    self._rebuild_pool()
                    task_id = self._track_preprocess_task()
                    work_item.future = self._apply_async(work_item, task_id)
            return
        except (BrokenPipeError, OSError, EOFError) as e:
            if task_id is not None:
                self._finish_preprocess_task(task_id)
            raise
        except Exception as e:
            if task_id is not None:
                self._finish_preprocess_task(task_id)
            logging.error(f"Unexpected error during submission: {e}", exc_info=True)
            raise

    def get_result(self, work_item: "MMWorkItem") -> None:
        if work_item.future is None:
            if work_item.embedding_result is None:
                raise ValueError("Embedding result and future cannot both be None")
            return

        try:
            payload = work_item.future.get(timeout=work_item.remaining_timeout_s())
            (
                work_item.preprocess_result,
                preprocess_time,
                download_time,
            ) = _unpack_preprocess_result(payload)
            with self._pool_lock:
                self._consecutive_timeouts = 0
            _report_preprocess_timing(preprocess_time, download_time)
        except _PreprocessTaskError as e:
            logging.error("Preprocessing task failed: %s", e.error, exc_info=True)
            raise e.error from e
        except multiprocessing.pool.TimeoutError:
            with self._pool_lock:
                self._consecutive_timeouts += 1
                if self._consecutive_timeouts >= self._max_consecutive_timeouts:
                    logging.warning(
                        f"Hit {self._consecutive_timeouts} consecutive timeouts, "
                        f"rebuilding pool (workers may be stuck)"
                    )
                    self._rebuild_pool()
                    self._consecutive_timeouts = 0
            raise TimeoutError(
                f"Preprocessing timeout after {work_item.mm_timeout_ms}ms"
            )
        except (BrokenPipeError, OSError, EOFError) as e:
            # worker died mid-task → pool is broken; rebuild so subsequent submits work
            logging.error(f"Pool broken on get_result, rebuilding: {e}", exc_info=True)
            with self._pool_lock:
                try:
                    self._rebuild_pool()
                except Exception as rb:
                    logging.error(f"pool rebuild failed: {rb}", exc_info=True)
            raise
        except Exception as e:
            logging.error(f"Error getting preprocess result: {e}", exc_info=True)
            raise

    @staticmethod
    def _get_child_pids_from_pool(pool: multiprocessing.pool.Pool) -> List[int]:
        try:
            return [p.pid for p in pool._pool if p.is_alive()]
        except Exception:
            return []

    def shutdown(self) -> None:
        if self.pool is None:
            return
        logging.info("Shutting down the preprocessing pool...")
        pool = self.pool
        pool.close()
        # Bounded join: if any worker is stuck running a long task, fall back
        # to terminate() so shutdown can't hang indefinitely.
        join_thread = threading.Thread(target=pool.join, daemon=True)
        join_thread.start()
        join_thread.join(timeout=10)
        if join_thread.is_alive():
            logging.warning("Preprocessing pool join exceeded 10s, terminating workers")
            pool.terminate()
            pool.join()
        self._clear_preprocess_tasks()
        logging.info("Preprocessing pool shut down.")


class _LocalResult:
    """本地预处理结果的简单包装类"""

    def __init__(
        self, result: Any, preprocess_time: float, download_time: float, samples=None
    ):
        self.result = result
        self.preprocess_time = preprocess_time
        self.download_time = download_time
        self.samples = samples or []

    def get(
        self, timeout: Optional[float] = None
    ) -> Tuple[Any, float, float, List[VitMetricSample]]:
        return (self.result, self.preprocess_time, self.download_time, self.samples)


class MMEmbeddingRes:
    """Result container for multimodal embedding operations."""

    def __init__(
        self,
        embeddings: List[torch.Tensor],
        position_ids: Optional[List[torch.Tensor]] = None,
        extra_input: Optional[List[torch.Tensor]] = None,
        feature_hashes: Optional[List[torch.Tensor]] = None,
    ):
        self.embeddings = embeddings
        self.position_ids = position_ids if position_ids is not None else []
        # Model-specific extra input, one opaque flat 1-D tensor per image (e.g. deepstack).
        self.extra_input = extra_input if extra_input is not None else []
        self.feature_hashes = feature_hashes

    def __str__(self) -> str:
        return f"MMEmbeddingRes(length={len(self.embeddings)}, embeddings_shape={[e.shape for e in self.embeddings]}, position_ids_shape={[p.shape for p in self.position_ids] if self.position_ids is not None else []}, extra_input_shape={[d.shape for d in self.extra_input] if self.extra_input is not None else []})"


class _AsyncComputeTask:
    def __init__(self, cache_key: str, entry: MMEmbeddingCacheEntry):
        self.cache_key = cache_key
        self.entry = entry
        self.request_ids: Set[int] = set()
        self.future: Optional[concurrent.futures.Future] = None


class MMWorkItem:
    """Represents a work item for processing multimodal inputs."""

    def __init__(
        self,
        mm_inputs: List[MultimodalInput],
        mm_timeout_ms: Optional[int] = VitConfig.DEFAULT_MM_TIMEOUT_MS,
        embedding_cache: Optional[MMEmbeddingCache] = None,
        cache_claim: Optional[Tuple[str, MMEmbeddingCacheEntry, str]] = None,
        defer_cache_complete: bool = False,
        hash_key_cache: Optional[MMHashKeyCache] = None,
        defer_feature_hashes: bool = False,
        deadline: Optional[float] = None,
    ):
        self.deadline = deadline
        if not mm_inputs:
            raise ValueError("No mm_input for work item")

        self.mm_inputs = mm_inputs
        # Resolve each input independently, then use the largest budget for the
        # shared batch so the worker matches the proxy deadline calculation.
        default_timeout_ms = (
            mm_timeout_ms
            if mm_timeout_ms is not None and mm_timeout_ms > 0
            else VitConfig.DEFAULT_MM_TIMEOUT_MS
        )
        self.mm_timeout_ms = max(
            (
                input.mm_preprocess_config.mm_timeout_ms
                if input.mm_preprocess_config.mm_timeout_ms > 0
                else default_timeout_ms
            )
            for input in self.mm_inputs
        )
        self.mm_type = self.mm_inputs[0].mm_type

        self.preprocess_result: Optional[Any] = None
        self.embedding_result: Optional[Any] = None
        self.feature_hashes: Optional[List[torch.Tensor]] = None
        self.work_estimate: Optional[MMWorkEstimate] = None

        self.need_check_cache = len(mm_inputs) == 1 and mm_inputs[0].url != ""
        self.embedding_cache = embedding_cache
        self.hash_key_cache = hash_key_cache
        self.cache_key: Optional[str] = None
        self.cache_entry: Optional[MMEmbeddingCacheEntry] = None
        self.cache_state: Optional[str] = None
        self.defer_cache_complete = defer_cache_complete
        # Only cache-free async producers defer hashes to get_embedding_result.
        # None distinguishes uncaptured producing streams from CPU-only output.
        self.defer_feature_hashes = defer_feature_hashes
        self.embedding_producer_streams: Optional[List[Any]] = None

        if cache_claim is not None:
            if not self.need_check_cache:
                raise ValueError("cache_claim requires one non-empty multimodal input")
            self.cache_key, self.cache_entry, self.cache_state = cache_claim
            if self.cache_state == "complete":
                self.embedding_result = self.cache_entry.wait()
                if (
                    self.hash_key_cache is not None
                    and self.embedding_cache is not None
                    and self.embedding_cache.peek(self.cache_key) is self.cache_entry
                ):
                    self.feature_hashes = self.hash_key_cache.get(
                        self.cache_key, self.cache_entry.generation
                    )
        elif self.need_check_cache and self.embedding_cache is not None:
            self.cache_key = self.mm_inputs[0].cache_key()
            self.cache_state, self.cache_entry = self.embedding_cache.try_acquire(
                self.cache_key
            )
            if self.cache_state == "complete":
                self.embedding_result = self.cache_entry.wait()
                if (
                    self.hash_key_cache is not None
                    and self.embedding_cache.peek(self.cache_key) is self.cache_entry
                ):
                    self.feature_hashes = self.hash_key_cache.get(
                        self.cache_key, self.cache_entry.generation
                    )

        # future 可以是 ApplyResult (multiprocess) 或 _LocalResult (local)
        self.future: Optional[Any] = None
        self.tp_dp_remote: bool = False
        self._tp_dp_state: Optional[Any] = None

    def remaining_timeout_s(self) -> float:
        timeout_s = self.mm_timeout_ms / 1000.0
        if self.deadline is not None:
            timeout_s = min(timeout_s, self.deadline - time.monotonic())
            if timeout_s <= 0:
                raise FtRuntimeException(
                    ExceptionType.GENERATE_TIMEOUT, "ViT request deadline exceeded"
                )
        return timeout_s

    @property
    def waiting_for_cache(self) -> bool:
        return self.cache_state == "in_progress" and self.embedding_result is None

    @property
    def should_preprocess(self) -> bool:
        return self.embedding_result is None and not self.waiting_for_cache

    def complete_cache(self, result: Any, force: bool = False) -> None:
        # Async cache-free producers defer hashing, but must fail empty output
        # immediately rather than publish it for a later result consumer.
        _validate_embedding_result(result)
        if self.defer_feature_hashes:
            if self.embedding_producer_streams is None:
                # Capture on the scheduler thread without synchronizing it.
                # Consumers using the same streams need no extra CUDA events.
                self.embedding_producer_streams = _current_cuda_streams(result)
        elif self.feature_hashes is None:
            self.feature_hashes = _feature_hashes_from_result(result)
        if (
            (self.defer_cache_complete and not force)
            or self.embedding_cache is None
            or self.cache_key is None
            or self.cache_entry is None
        ):
            return
        if self.defer_feature_hashes:
            self.cache_entry.producer_streams = self.embedding_producer_streams or []
        self.embedding_cache.complete(self.cache_key, self.cache_entry, result)
        if (
            self.feature_hashes is not None
            and self.hash_key_cache is not None
            and self.embedding_cache.peek(self.cache_key) is self.cache_entry
        ):
            self.hash_key_cache.put(
                self.cache_key,
                self.feature_hashes or [],
                self.cache_entry.generation,
                greennet_passed=self.cache_entry.greennet_passed,
            )

    def fail_cache(self, error: Exception) -> None:
        if (
            self.embedding_cache is None
            or self.cache_key is None
            or self.cache_entry is None
            or self.cache_state != "miss"
        ):
            return
        self.embedding_cache.fail(self.cache_key, self.cache_entry, error)


class _TpVitRemoteBatch:
    """Per-request remote TP-DP dispatch state shared across remote work items."""

    __slots__ = ("remote_shards", "futures", "deadline", "collected")

    def __init__(
        self,
        remote_shards: Dict[int, List[Tuple[int, MMWorkItem]]],
        futures: Dict[int, concurrent.futures.Future],
        deadline: Optional[float],
    ) -> None:
        self.remote_shards = remote_shards
        self.futures = futures
        self.deadline = deadline
        self.collected = False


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
        tp_vit_coordinator: Optional[Any] = None,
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
        self._greennet_provider = get_greennet_provider()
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
        self._tp_vit_coordinator = tp_vit_coordinator

        self._remote_embedding_cache = None
        if vit_config.mm_remote_cache_enable:
            from rtp_llm.multimodal.kvcm import RtpKvMetaObjectClient
            from rtp_llm.multimodal.mm_remote_embedding_cache import (
                MMRemoteEmbeddingCache,
            )

            if vit_config.mm_cache_cpu_max_bytes <= 0:
                raise ValueError(
                    "MM_REMOTE_CACHE_ENABLE requires a nonzero CPU embedding cache"
                )
            limits = (
                vit_config.mm_remote_cache_max_object_bytes,
                vit_config.mm_remote_cache_max_inflight_bytes,
                vit_config.mm_remote_cache_max_pending,
                vit_config.mm_remote_cache_read_timeout_ms,
            )
            if min(limits) <= 0:
                raise ValueError("remote embedding cache limits must be positive")
            client = (
                RtpKvMetaObjectClient.from_kv_cache_config(
                    kv_cache_config, max_object_bytes=limits[0]
                )
                if kv_cache_config is not None
                else RtpKvMetaObjectClient.from_env(max_object_bytes=limits[0])
            )
            self._remote_embedding_cache = MMRemoteEmbeddingCache(
                client,
                max_object_bytes=limits[0],
                max_inflight_bytes=limits[1],
                max_pending=limits[2],
                read_timeout_ms=limits[3],
                cuda_device=(
                    torch.device("cuda", torch.cuda.current_device())
                    if torch.cuda.is_available()
                    else None
                ),
            )
            logging.info(
                "ViT shared remote cache enabled: instance=%s group=%s limits=%s; "
                "local eviction never removes shared objects",
                client.instance_id,
                client.instance_group,
                limits,
            )

        # threading.Lock: protects gRPC-handler-thread access within this
        # process. multiprocessing.Lock would round-trip through an OS
        # semaphore on every acquire — wasteful since no cross-process sharing.
        self.query_num_lock = threading.Lock()

        # 根据 vit_config 创建预处理执行器
        preprocess_params = self.mm_part.get_preprocess_params()
        preprocess_func = self.mm_part.preprocess_input

        if vit_config.use_local_preprocess:
            self.preprocess_executor: PreprocessExecutor = LocalPreprocessExecutor(
                preprocess_func, vit_config, preprocess_params
            )
            logging.info(
                f"MMProcessEngine: Using LOCAL preprocessing mode (no subprocess pool)"
            )
        else:
            self.preprocess_executor = ThreadedPreprocessExecutor(
                vit_config, preprocess_params, preprocess_func
            )
            logging.info(
                f"MMProcessEngine: Using THREADED preprocessing mode with {vit_config.mm_preprocess_max_workers} workers"
            )

        async_compute_workers = max(1, int(vit_config.vit_concurrency))
        async_queue_size = max(0, int(vit_config.vit_max_queue_size))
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
                **scheduler_args,
            )
        except Exception:
            self._async_compute_executor.shutdown(wait=True, cancel_futures=True)
            self.preprocess_executor.shutdown()
            if self._remote_embedding_cache is not None:
                self._remote_embedding_cache.close()
            if self._tp_vit_coordinator is not None:
                self._tp_vit_coordinator.close()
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
        self._hash_key_cache = MMHashKeyCache(
            max_bytes=self.vit_config.mm_hash_key_cache_max_bytes
        )
        self._embedding_cache = MMEmbeddingCache(
            gpu_max_bytes=self.vit_config.mm_cache_gpu_max_bytes,
            cpu_max_bytes=self.vit_config.mm_cache_cpu_max_bytes,
            report_metrics=True,
            on_cpu_evict=(
                self._remote_embedding_cache.submit_eviction
                if self._remote_embedding_cache is not None
                else None
            ),
        )
        # Keep the old private name as an alias for callers/tests that inspect
        # async submission state. Both paths now use the same cache instance.
        self._async_cache = self._embedding_cache
        logging.info(
            "MMProcessEngine: embedding cache gpu_max_bytes=%d cpu_max_bytes=%d; "
            "hash-key cache max_bytes=%d",
            self.vit_config.mm_cache_gpu_max_bytes,
            self.vit_config.mm_cache_cpu_max_bytes,
            self.vit_config.mm_hash_key_cache_max_bytes,
        )

        # GreenNet (content safety) integration. The provider is a no-op when
        # internal_source is absent or ENABLE_SAFETY_INSPECTION is off, so this
        # is zero-cost for open-source / disabled deployments. The dedicated
        # asyncio loop (lazily started on first real use) hosts the background
        # inspect tasks, which must outlive any single preprocess_and_submit
        # call — so we cannot use a transient asyncio.run() per worker thread.
        self._greennet_loop: Optional[asyncio.AbstractEventLoop] = None
        self._greennet_loop_closed = False
        self._greennet_loop_thread: Optional[threading.Thread] = None
        self._greennet_loop_lock = threading.Lock()
        self._greennet_timeout_s = (
            float(getattr(self.vit_config, "mm_timeout_ms", 120000) or 120000) / 1000.0
        )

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

    def _greennet_enabled(self) -> bool:
        # Effective enablement (internal source present AND runtime flag on).
        # When off, every greennet path is skipped so behavior is identical to
        # the pre-greennet engine — no asyncio loop, no rewrite, no inspect.
        return self._greennet_provider.is_enabled()

    def _ensure_greennet_loop(self) -> asyncio.AbstractEventLoop:
        """Lazily start the dedicated asyncio loop that hosts greennet inspect
        tasks. The loop runs in a daemon thread so background uploads / POSTs
        survive across worker-thread calls."""
        with self._greennet_loop_lock:
            if self._greennet_loop_closed:
                raise RuntimeError("GreenNet loop is closed")
            if self._greennet_loop is None:
                loop = asyncio.new_event_loop()

                def run_loop():
                    asyncio.set_event_loop(loop)
                    try:
                        loop.run_forever()
                    finally:
                        try:
                            pending = asyncio.all_tasks(loop)
                            for task in pending:
                                task.cancel()
                            if pending:
                                loop.run_until_complete(
                                    asyncio.gather(*pending, return_exceptions=True)
                                )
                            loop.run_until_complete(loop.shutdown_asyncgens())
                        finally:
                            loop.close()
                            asyncio.set_event_loop(None)

                thread = threading.Thread(
                    target=run_loop, daemon=True, name="greennet-loop"
                )
                thread.start()
                self._greennet_loop = loop
                self._greennet_loop_thread = thread
        return self._greennet_loop

    def _begin_greennet(
        self,
        mm_inputs: List[MultimodalInput],
        entry: Optional[MMEmbeddingCacheEntry] = None,
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        deadline: Optional[float] = None,
    ) -> Tuple[
        List[MultimodalInput], Optional["concurrent.futures.Future"], Optional[Any]
    ]:
        """Run greennet preprocess (download + frame extraction + URL rewrite),
        kick the async inspect task, and return:
          (rewritten_inputs, verdict_future, handle)

        Preprocess is the hard dependency for ViT (it rewrites mm_input.url to a
        base64 / frames-pack form the mixin consumes). Inspect runs concurrently
        on the greennet loop; ``verdict_future`` resolves to a GreenNetVerdict.

        If ``entry`` is given, a done-callback stamps the verdict onto it the
        moment inspection finishes — so ``WaitGreenNetVerdict`` unblocks without
        waiting for ViT. Caller is responsible for cancelling ``handle``.

        On a no-op provider, returns the inputs unchanged with no future/handle
        (and stamps a passing verdict on ``entry`` if provided)."""
        if not self._greennet_enabled():
            if entry is not None:
                entry.set_greennet_verdict(GreenNetVerdict(passed=True), checked=False)
            return mm_inputs, None, None

        loop = self._ensure_greennet_loop()
        req = SimpleNamespace(
            id=str(request_id),
            model_name=getattr(self.vit_config, "model_name", "") or "",
            user_id=user_id,
            service_name=service_name,
            greennet_passed=(
                len(mm_inputs) == 1
                and bool(mm_inputs[0].url)
                and self._hash_key_cache.greennet_passed(mm_inputs[0].cache_key())
            ),
        )
        if deadline is None:
            deadline = time.monotonic() + self._greennet_timeout_s
        ownership_lock = threading.Lock()
        abandoned = threading.Event()
        unclaimed = {}

        async def prepare():
            handle = await self._greennet_provider.preprocess_and_submit(req, mm_inputs)
            # A provider may finish concurrently with timeout, or even suppress
            # cancellation. Keep ownership until the waiting thread takes it.
            with ownership_lock:
                if not abandoned.is_set():
                    unclaimed["handle"] = handle
                    return handle
            handle.cancel()
            raise asyncio.CancelledError()

        preprocess_future = asyncio.run_coroutine_threadsafe(prepare(), loop)
        try:
            handle = preprocess_future.result(
                timeout=max(0.0, deadline - time.monotonic())
            )
            with ownership_lock:
                unclaimed.pop("handle", None)
        except BaseException:
            with ownership_lock:
                abandoned.set()
                late_handle = unclaimed.pop("handle", None)
            preprocess_future.cancel()
            self._cancel_greennet(late_handle)
            raise

        try:
            rewritten = list(handle.rewritten_inputs)

            async def wait_verdict():
                return await asyncio.wait_for(
                    handle.wait_result(), timeout=max(0.0, deadline - time.monotonic())
                )

            verdict_future = asyncio.run_coroutine_threadsafe(wait_verdict(), loop)
        except BaseException:
            self._cancel_greennet(handle)
            raise
        if entry is not None:

            def _stamp(fut: "concurrent.futures.Future") -> None:
                try:
                    verdict = fut.result()
                except Exception as error:  # noqa: BLE001 - convert to process error
                    inspect_error = RuntimeError(f"greennet inspect failed: {error}")
                    self.report_vit_error(inspect_error, entry)
                    verdict = GreenNetVerdict(
                        passed=False, code=11, message=str(inspect_error)
                    )
                    try:
                        setattr(verdict, "_vit_error_qps_reported", True)
                    except Exception:
                        pass
                try:
                    entry.set_greennet_verdict(verdict)
                except Exception as error:
                    self.report_vit_error(error, entry)

            verdict_future.add_done_callback(_stamp)
        return rewritten, verdict_future, handle

    def _cancel_greennet(self, handle: Optional[Any]) -> None:
        if handle is None or self._greennet_loop is None:
            return
        try:
            self._greennet_loop.call_soon_threadsafe(handle.cancel)
        except Exception as e:  # noqa: BLE001
            logging.warning(f"greennet handle cancel failed: {e}")

    def _shutdown_greennet_loop(self) -> None:
        with self._greennet_loop_lock:
            self._greennet_loop_closed = True
            loop = self._greennet_loop
            thread = self._greennet_loop_thread
            if loop is None:
                return
            if not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        if thread.is_alive():
            logging.warning("GreenNet loop is still draining cancelled tasks")
            return
        self._greennet_loop = None
        self._greennet_loop_thread = None

    def _embed_with_greennet_sync(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
    ) -> MMEmbeddingRes:
        """Run one synchronous request and account for every failure boundary."""
        try:
            return self._embed_with_greennet_sync_impl(
                mm_inputs,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
            )
        except Exception as error:
            self.report_vit_error(error)
            raise

    def _embed_with_greennet_sync_impl(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
    ) -> MMEmbeddingRes:
        """Synchronous embedding path with greennet (used by the in-process /
        cpp / rpc entrypoints). Preprocess + inspect run, ViT runs concurrently
        with inspect, then the verdict gates the result. Raises
        FtRuntimeException(UNSAFE_INPUT_CONTENT) on a non-passing verdict."""
        deadline = time.monotonic() + self._greennet_timeout_s
        if len(mm_inputs) != 1 or mm_inputs[0].url == "":
            rewritten, verdict_future, handle = self._begin_greennet(
                mm_inputs,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
                deadline=deadline,
            )
            work_items: List[MMWorkItem] = []
            try:
                result, work_items = self._mm_embedding_impl(
                    rewritten,
                    defer_cache_complete=True,
                    request_id=request_id,
                    report_vit_error=False,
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
                    if work_item.cache_entry is not None:
                        work_item.cache_entry.set_greennet_verdict(
                            verdict, checked=self._greennet_enabled()
                        )
                    if (
                        work_item.cache_state == "miss"
                        and work_item.embedding_result is not None
                    ):
                        work_item.complete_cache(work_item.embedding_result, force=True)
                return result
            except Exception as error:
                self.report_vit_error(error)
                for work_item in work_items:
                    work_item.fail_cache(error)
                raise
            finally:
                self._cancel_greennet(handle)

        cache_key = mm_inputs[0].cache_key()
        state, entry = self._embedding_cache.try_acquire(cache_key)
        handle = None
        try:
            if state == "miss":
                rewritten, verdict_future, handle = self._begin_greennet(
                    mm_inputs,
                    entry,
                    request_id,
                    user_id=user_id,
                    service_name=service_name,
                    deadline=deadline,
                )
            else:
                # The owner already ran GreenNet and owns any URL rewrite. A
                # waiter consumes the canonical raw embedding from the entry.
                rewritten, verdict_future = mm_inputs, None

            result, work_items = self._mm_embedding_impl(
                rewritten,
                cache_claim=(cache_key, entry, state),
                defer_cache_complete=state == "miss",
                request_id=request_id,
                report_vit_error=False,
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
                entry.set_greennet_verdict(verdict, checked=self._greennet_enabled())
                raw_result = work_items[0].embedding_result
                if raw_result is None:
                    raise RuntimeError("sync embedding did not produce a cache value")
                work_items[0].complete_cache(raw_result, force=True)
            elif self._greennet_enabled():
                verdict = entry.wait_greennet(
                    timeout=max(0.0, deadline - time.monotonic())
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
            return result
        except Exception as error:
            self.report_vit_error(error, entry if state == "miss" else None)
            if state == "miss":
                self._embedding_cache.fail(cache_key, entry, error)
            raise
        finally:
            self._cancel_greennet(handle)

    def wait_greennet_verdict(
        self,
        mm_inputs: List[MultimodalInput],
        timeout_ms: int = VitConfig.DEFAULT_MM_TIMEOUT_MS,
        request_id: int = 0,
        cancellation_event: Optional[threading.Event] = None,
        user_id: str = "",
        service_name: str = "",
    ) -> GreenNetVerdict:
        """Block until every input's greennet verdict is decided; return the
        first non-passing verdict (first-failure-wins), else a passing verdict.

        Called by the VIT RPC's ``WaitGreenNetVerdict`` handler before prefill.
        If an input was never async-submitted (cache miss), kick its compute
        now so the verdict gets produced."""
        claims: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        current_entry: Optional[MMEmbeddingCacheEntry] = None
        deadline = time.monotonic() + timeout_ms / 1000.0
        try:
            if not self._greennet_enabled():
                return GreenNetVerdict(passed=True)

            valid_inputs = [
                mm_input
                for mm_input in mm_inputs
                if mm_input.url != ""
                and not self._hash_key_cache.greennet_passed(mm_input.cache_key())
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
            )
            for _, entry in claims:
                current_entry = entry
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

    def mm_embedding_rpc(
        self, mm_inputs: MultimodalInputsPB, user_id: str = "", service_name: str = ""
    ) -> MMEmbeddingRes:
        """Process multimodal inputs from RPC protocol buffer."""
        if mm_inputs.HasField("v41_inputs"):
            from rtp_llm.utils.grpc_util import trans_tensor

            typed = mm_inputs.v41_inputs
            if typed.schema_version != 1:
                raise ValueError("unsupported V4.1 input schema version")
            if mm_inputs.multimodal_inputs:
                raise ValueError(
                    "typed V4.1 images cannot be combined with generic images"
                )
            return self.submit_v41(
                [
                    dict(
                        start=image.start,
                        n_vit_h=image.n_vit_h,
                        n_vit_w=image.n_vit_w,
                        patches=trans_tensor(image.patches),
                        types=torch.tensor(list(image.types), dtype=torch.int32),
                        content_sha256=image.content_sha256,
                        processor_identity=image.processor_identity,
                    )
                    for image in typed.images
                ],
                timeout_ms=mm_inputs.timeout_ms,
            )
        try:
            converted_inputs = trans_mm_input(mm_inputs)
        except Exception as error:
            self.report_vit_error(error)
            raise
        return self._embed_with_greennet_sync(
            converted_inputs,
            request_id=mm_inputs.request_id,
            user_id=user_id,
            service_name=service_name,
        )

    def submit_v41(self, images, timeout_ms=0) -> MMEmbeddingRes:
        """Schedule typed images through the same bounded GPU queue as other models."""
        validate = getattr(self.mm_part, "validate_prepared_images", None)
        if validate is None:
            raise ValueError("typed V4.1 inputs require a V4.1 vision model")
        # Validate the complete request before handing any image to GPU execution.
        validated = validate(images)
        if len(validated) > self._scheduler.max_request_images:
            raise MMSchedulerRequestTooLargeError(
                "V4.1 request exceeds image-count limit"
            )
        work_items = []
        for image in validated:
            # Empty URL bypasses the generic URL cache. The model cache uses the
            # trusted content hash and processor identity, and bypasses empty hashes.
            item = MMWorkItem(
                [MultimodalInput("", MMUrlType.IMAGE)],
                mm_timeout_ms=(
                    min(timeout_ms, self.vit_config.mm_timeout_ms)
                    if timeout_ms > 0
                    else self.vit_config.mm_timeout_ms
                ),
            )
            item.preprocess_result = [image]
            work_items.append(item)
        self.inc_query_num()
        try:
            if not work_items:
                return MMEmbeddingRes([])
            embeddings, positions, extra = self._compute_embeddings(work_items)
            return MMEmbeddingRes(embeddings, positions, extra)
        finally:
            self.dec_query_num()

    def mm_embedding_cpp(
        self,
        urls: List[str],
        types: List[int],
        tensors: List[torch.Tensor],
        mm_preprocess_configs: List[Any],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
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
        res = self._embed_with_greennet_sync(
            mm_inputs, request_id=request_id, user_id=user_id, service_name=service_name
        )
        try:
            with cuda_graph_gate.operation():
                res.position_ids = [
                    (
                        pos
                        if isinstance(pos, torch.Tensor) and pos.device.type == "cpu"
                        else pos.cpu()
                    )
                    for pos in res.position_ids
                ]
        except Exception as error:
            self.report_vit_error(error)
            raise
        return res

    def mm_embedding_impl(
        self, mm_inputs: List[MultimodalInput], request_id: int = 0
    ) -> MMEmbeddingRes:
        """Core implementation for multimodal embedding processing."""
        result, _ = self._mm_embedding_impl(mm_inputs, request_id=request_id)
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
        defer_feature_hashes: bool = False,
        deadline: Optional[float] = None,
    ) -> Tuple[MMEmbeddingRes, List[MMWorkItem]]:
        """Internal implementation that also exposes canonical work-item values.

        Async submit owns the cache PENDING entry before GreenNet rewrites the
        URL. It passes that claim here and defers completion until the verdict
        passes, so sync and async callers share one value and unsafe results are
        never made visible.
        """
        logging.debug(f"{self.server_id} request [{request_id}] received")
        work_items: List[MMWorkItem] = []
        query_started = False
        try:
            self.mm_part.validate_inputs(mm_inputs)
            if report_image_count:
                _report_image_count(mm_inputs)
            with torch.profiler.record_function("mm_embedding_impl"):
                if not self.is_proxy_mode:
                    kmonitor.report(
                        AccMetrics.VIT_QPS_METRIC, 1, {"source": "mm_embedding"}
                    )

                self.inc_query_num()
                query_started = True
                if not self.vit_config.disable_access_log:
                    self._access_logger.log_query_access(mm_inputs, request_id)

                with torch.profiler.record_function("preprocess"):
                    work_items = self._create_work_items(
                        mm_inputs,
                        cache_claim=cache_claim,
                        defer_cache_complete=defer_cache_complete,
                        defer_feature_hashes=defer_feature_hashes,
                        deadline=deadline,
                    )
                    self._wait_for_preprocessing(work_items)

                with torch.profiler.record_function("compute_embeddings"):
                    emb_res, pos_res, extra_input_res = self._compute_embeddings(
                        work_items, deadline=deadline
                    )
                    if report_embedding_length:
                        kmonitor.report(
                            GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC,
                            _embedding_token_length(emb_res),
                        )

                with torch.profiler.record_function("postprocess"):
                    hashes = (
                        None
                        if defer_feature_hashes
                        else [h for wi in work_items for h in wi.feature_hashes or []]
                    )
                    result = MMEmbeddingRes(emb_res, pos_res, extra_input_res, hashes)

                if not self.vit_config.disable_access_log:
                    self._access_logger.log_success_access(
                        mm_inputs, str(result), request_id
                    )

            if not self.is_proxy_mode:
                kmonitor.report(AccMetrics.VIT_SUCCESS_QPS_METRIC, 1)

            return result, work_items
        except Exception as e:
            self._cancel_tp_dp_remote(work_items)
            if report_vit_error:
                self.report_vit_error(e)
            for work_item in work_items:
                fut = getattr(work_item, "future", None)
                if isinstance(fut, concurrent.futures.Future):
                    fut.cancel()
                work_item.fail_cache(e)
            if not isinstance(e, MMSchedulerError) and (
                isinstance(e, torch.cuda.OutOfMemoryError)
                or isinstance(e.__cause__, torch.cuda.OutOfMemoryError)
            ):
                gc.collect()
                torch.cuda.empty_cache()
            self._access_logger.log_exception_access(mm_inputs, e, request_id)
            raise
        finally:
            if query_started:
                self.dec_query_num()

    @staticmethod
    def _is_tp_dp_eligible_input(mm_input: MultimodalInput) -> bool:
        if mm_input.mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
            return False
        if not mm_input.url:
            return False
        tensor = mm_input.tensor
        # QueryConverter.cc initializes mm_input.tensor with torch::empty(1)
        # even for URL-backed requests; accept empty or 1-element placeholder tensors.
        return tensor is None or (tensor.dim() <= 1 and tensor.numel() <= 1)

    @staticmethod
    def _is_tp_dp_eligible(work_item: MMWorkItem) -> bool:
        return (
            work_item.should_preprocess
            and work_item.mm_type in (MMUrlType.DEFAULT, MMUrlType.IMAGE)
            and len(work_item.mm_inputs) == 1
            and MMProcessEngine._is_tp_dp_eligible_input(work_item.mm_inputs[0])
        )

    def _cancel_tp_dp_remote(self, work_items: List[MMWorkItem]) -> None:
        coordinator = getattr(self, "_tp_vit_coordinator", None)
        if coordinator is None:
            return
        seen_ids: Set[int] = set()
        for wi in work_items:
            state = getattr(wi, "_tp_dp_state", None)
            if state is not None and not state.collected and id(state) not in seen_ids:
                seen_ids.add(id(state))
                coordinator.cancel_futures(state.futures)

    def _collect_tp_dp_remote(
        self, work_items: List[MMWorkItem], deadline: Optional[float] = None
    ) -> None:
        coordinator = getattr(self, "_tp_vit_coordinator", None)
        if coordinator is None:
            return
        seen_ids: Set[int] = set()
        batches: List[_TpVitRemoteBatch] = []
        for wi in work_items:
            state = getattr(wi, "_tp_dp_state", None)
            if state is not None and not state.collected and id(state) not in seen_ids:
                seen_ids.add(id(state))
                batches.append(state)
        for batch in batches:
            collect_deadline = deadline if deadline is not None else batch.deadline
            remote_outputs = coordinator.collect_remote(
                batch.futures, deadline=collect_deadline
            )
            batch.collected = True
            for shard in batch.remote_shards.values():
                for orig_idx, wi in shard:
                    item_res, item_hashes = remote_outputs[orig_idx]
                    wi.embedding_result = item_res
                    if not wi.defer_feature_hashes and item_hashes is not None:
                        wi.feature_hashes = item_hashes
                    wi.complete_cache(item_res)

    def _create_work_items(
        self,
        mm_inputs: List[MultimodalInput],
        cache_claim: Optional[Tuple[str, MMEmbeddingCacheEntry, str]] = None,
        defer_cache_complete: bool = False,
        defer_feature_hashes: bool = False,
        deadline: Optional[float] = None,
    ) -> List[MMWorkItem]:
        """Create work items and submit preprocessing tasks."""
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
        coordinator = getattr(self, "_tp_vit_coordinator", None)
        if coordinator is not None and len(mm_inputs) >= 2:
            batch_size = 1
        else:
            batch_size = (
                self.mm_preprocess_batch_size
                if self.mm_preprocess_batch_size != -1
                else len(mm_inputs)
            )
        work_items: List[MMWorkItem] = []
        defer_local_batch_submit = (
            coordinator is None
            and isinstance(self.preprocess_executor, LocalPreprocessExecutor)
            and len(mm_inputs) > batch_size
        )
        try:
            for index in range(0, len(mm_inputs), batch_size):
                batch = mm_inputs[index : index + batch_size]
                work_item = MMWorkItem(
                    batch,
                    mm_timeout_ms=self.vit_config.mm_timeout_ms,
                    embedding_cache=self._embedding_cache,
                    hash_key_cache=self._hash_key_cache,
                    cache_claim=cache_claim if index == 0 else None,
                    defer_cache_complete=defer_cache_complete,
                    defer_feature_hashes=defer_feature_hashes,
                    deadline=deadline,
                )
                work_items.append(work_item)
                remote_cache = self._remote_embedding_cache
                if (
                    remote_cache is not None
                    and work_item.cache_state == "miss"
                    and work_item.should_preprocess
                ):
                    work_item.embedding_result = remote_cache.load(
                        work_item.cache_key,
                        timeout_ms=max(1, int(work_item.remaining_timeout_s() * 1000)),
                    )
                work_item.remaining_timeout_s()
                if coordinator is None and not defer_local_batch_submit:
                    self.preprocess_executor.submit(work_item)

            if defer_local_batch_submit:
                self.preprocess_executor.submit_batch(work_items)

            if coordinator is not None:
                dp_misses = [wi for wi in work_items if self._is_tp_dp_eligible(wi)]
                if len(dp_misses) >= 2:
                    rank_shards = coordinator.assign_shards(
                        dp_misses, balance_busy=True
                    )
                    remote_shards = {
                        r: shard for r, shard in rank_shards.items() if r != 0 and shard
                    }
                    if remote_shards:
                        for shard in remote_shards.values():
                            for _, wi in shard:
                                wi.tp_dp_remote = True
                        # Dispatch remote ranks first so their decode + ViT forward
                        # overlap with Rank 0's local preprocessing.
                        remote_futures = coordinator.submit_remote(
                            remote_shards, deadline=deadline
                        )
                        remote_state = _TpVitRemoteBatch(
                            remote_shards=remote_shards,
                            futures=remote_futures,
                            deadline=deadline,
                        )
                        for shard in remote_shards.values():
                            for _, wi in shard:
                                wi._tp_dp_state = remote_state
                local_items = [wi for wi in work_items if not wi.tp_dp_remote]
                if (
                    isinstance(self.preprocess_executor, LocalPreprocessExecutor)
                    and sum(1 for wi in local_items if wi.should_preprocess) >= 2
                ):
                    self.preprocess_executor.submit_batch(local_items)
                else:
                    for wi in local_items:
                        self.preprocess_executor.submit(wi)

        except Exception as error:
            # The caller has not received this list yet and cannot roll it back.
            self._cancel_tp_dp_remote(work_items)
            for work_item in work_items:
                fut = getattr(work_item, "future", None)
                if isinstance(fut, concurrent.futures.Future):
                    fut.cancel()
                work_item.fail_cache(error)
            raise

        return work_items

    def _wait_for_preprocessing(
        self,
        work_items: List[MMWorkItem],
    ) -> None:
        """Wait for all preprocessing tasks to complete."""
        local_producers = {
            item.cache_entry
            for item in work_items
            if item.cache_state == "miss" and item.cache_entry is not None
        }
        for work_item in work_items:
            if work_item.waiting_for_cache:
                # Same-request producers are submitted in _compute_embeddings.
                # Their followers wait there, after producer computation completes.
                if work_item.cache_entry in local_producers:
                    continue
                timeout_s = work_item.remaining_timeout_s()
                work_item.embedding_result = work_item.cache_entry.wait(
                    timeout=timeout_s
                )
            if work_item.tp_dp_remote:
                work_item.remaining_timeout_s()
                continue
            work_item.remaining_timeout_s()
            self.preprocess_executor.get_result(work_item)
            work_item.remaining_timeout_s()
            if work_item.embedding_result is None:
                estimate = self.mm_part.estimate_work(
                    work_item.preprocess_result, work_item.mm_type
                )
                if estimate is not None and not isinstance(estimate, MMWorkEstimate):
                    raise TypeError(
                        "estimate_work must return MMWorkEstimate or None, got "
                        f"{type(estimate).__name__}"
                    )
                work_item.work_estimate = estimate

    def _compute_embeddings(
        self, work_items: List[MMWorkItem], deadline: Optional[float] = None
    ) -> Tuple[List[Any], List[Any], List[Any]]:
        """Compute embeddings for all work items."""
        pending_items = [
            wi
            for wi in work_items
            if wi.embedding_result is None
            and not wi.waiting_for_cache
            and not wi.tp_dp_remote
        ]

        if pending_items:
            self._scheduler.submit_and_wait(pending_items, deadline=deadline)

        self._collect_tp_dp_remote(work_items, deadline=deadline)

        emb_res, pos_res, tensor_res = [], [], []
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
            if wi.feature_hashes is None and wi.cache_entry is not None:
                wi.feature_hashes = self._hash_key_cache.get(
                    wi.cache_key, wi.cache_entry.generation
                )
            if wi.feature_hashes is None and not wi.defer_feature_hashes:
                wi.complete_cache(result)
            emb_res.extend(maybe_tensor_to_list(result[0], ndim_threshold=2))
            pos_res.extend(maybe_tensor_to_list(result[1], ndim_threshold=2))
            if len(result) > 2:
                tensor_res.extend(maybe_tensor_to_list(result[2], ndim_threshold=1))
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

    def async_submit(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
    ) -> List[str]:
        """Asynchronously submit multimodal URLs for embedding computation.

        Each input is submitted independently, keyed by its own cache_key.
        Returns the list of cache keys. Inputs already in-progress or complete
        are not recomputed.
        """
        try:
            self.mm_part.validate_inputs(mm_inputs)
            claims = self._claim_and_submit_async(
                mm_inputs,
                request_id=request_id,
                user_id=user_id,
                service_name=service_name,
            )
            return [cache_key for cache_key, _ in claims]
        except Exception as error:
            self.report_vit_error(error)
            raise

    def get_embedding_result(
        self,
        mm_inputs: List[MultimodalInput],
        timeout_ms: int = 120000,
        request_id: int = 0,
        cancellation_event: Optional[threading.Event] = None,
        hashes_only: bool = False,
        user_id: str = "",
        service_name: str = "",
    ) -> List[MMEmbeddingRes]:
        """Retrieve embedding results, blocking until ready if necessary.

        Each input is looked up independently by its cache_key.
        If a key was never submitted, queues it on the shared async executor.
        If in-progress, blocks until the computing thread finishes.
        If complete, returns immediately. With hashes_only, return sidecar hashes
        without exporting embeddings or promoting a CPU entry with cached hashes.
        """
        claims: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        current_entry: Optional[MMEmbeddingCacheEntry] = None
        deadline = time.monotonic() + timeout_ms / 1000.0
        try:
            self.mm_part.validate_inputs(mm_inputs)
            _report_image_count(mm_inputs)
            self._raise_if_async_request_cancelled(request_id, cancellation_event)
            if time.monotonic() >= deadline:
                raise TimeoutError("ViT request deadline expired before submission")
            claims = self._claim_and_submit_async(
                mm_inputs,
                request_id=request_id,
                queue_timeout_ms=max(1, int((deadline - time.monotonic()) * 1000)),
                cancellation_event=cancellation_event,
                user_id=user_id,
                service_name=service_name,
            )
            results = []
            for cache_key, entry in claims:
                current_entry = entry
                remaining = max(0.0, deadline - time.monotonic())
                entry.wait_ready(
                    timeout=remaining, cancellation_event=cancellation_event
                )
                if self._greennet_enabled() and not entry.greennet_passed:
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
                    feature_hashes = _feature_hashes_from_result(raw_result)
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
                    self._hash_key_cache.put(
                        cache_key,
                        feature_hashes,
                        entry.generation,
                        greennet_passed=entry.greennet_passed,
                    )
                if hashes_only:
                    results.append(MMEmbeddingRes([], feature_hashes=feature_hashes))
                else:
                    results.append(
                        self._work_item_result_to_response(raw_result, feature_hashes)
                    )
                del raw_result

            kmonitor.report(
                GaugeMetrics.VIT_EMBEDDING_LENGTH_METRIC,
                sum(
                    (
                        sum(h.numel() for h in result.feature_hashes)
                        if hashes_only
                        else _embedding_token_length(result.embeddings)
                    )
                    for result in results
                ),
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

    def _claim_and_submit_async(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        queue_timeout_ms: Optional[int] = None,
        cancellation_event: Optional[threading.Event] = None,
        user_id: str = "",
        service_name: str = "",
    ) -> List[Tuple[str, MMEmbeddingCacheEntry]]:
        self._raise_if_async_request_cancelled(request_id, cancellation_event)
        # Validate every input before creating any shared PENDING entries.
        inputs = []
        for mm_input in mm_inputs:
            if mm_input.url == "":
                raise ValueError(
                    "async embedding requires non-empty url for each input"
                )
            inputs.append((mm_input, mm_input.cache_key()))

        claims: List[Tuple[str, MMEmbeddingCacheEntry]] = []
        pending: List[Tuple[MultimodalInput, str, MMEmbeddingCacheEntry]] = []
        try:
            for mm_input, cache_key in inputs:
                with self._async_task_lock:
                    if self._stopped:
                        raise RuntimeError("MMProcessEngine stopped")
                    state, entry = self._async_cache.try_acquire(cache_key)
                    claims.append((cache_key, entry))
                    if state == "miss":
                        self._async_tasks[entry] = _AsyncComputeTask(cache_key, entry)
                        pending.append((mm_input, cache_key, entry))
                    if (
                        state == "complete"
                        and self._embedding_cache.peek(cache_key) is entry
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
                        self._forget_async_task_locked(entry)
                        self._fail_async_compute(cache_key, entry, error)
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
                    self._forget_async_task_locked(entry)
                    self._fail_async_compute(task.cache_key, entry, error)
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
        try:
            if not entry.is_greennet_decided:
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

    def _on_async_tp_dp_item_done(
        self,
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        future: concurrent.futures.Future,
        rank_future: concurrent.futures.Future,
        shard_futures: Tuple[concurrent.futures.Future, ...],
    ) -> None:
        if future.cancelled() and all(fut.cancelled() for fut in shard_futures):
            try:
                rank_future.cancel()
            except Exception:
                pass
        self._on_async_compute_done(cache_key, entry, future)

    def _run_async_compute(
        self,
        mm_inputs: List[MultimodalInput],
        cache_key: str,
        entry: MMEmbeddingCacheEntry,
        request_id: int,
        deadline: float,
        user_id: str = "",
        service_name: str = "",
    ) -> None:
        if time.monotonic() >= deadline:
            error = FtRuntimeException(
                ExceptionType.GENERATE_TIMEOUT,
                "ViT queue wait timed out before execution",
            )
            self._fail_async_compute(cache_key, entry, error)
            return
        self._async_compute(
            mm_inputs,
            cache_key,
            entry,
            request_id,
            deadline=deadline,
            user_id=user_id,
            service_name=service_name,
        )

    def _submit_async_compute_batch(
        self,
        pending: List[Tuple[MultimodalInput, str, MMEmbeddingCacheEntry]],
        request_id: int = 0,
        queue_timeout_ms: Optional[int] = None,
        user_id: str = "",
        service_name: str = "",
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
                for _, cache_key, entry in active_pending:
                    self._forget_async_task_locked(entry)
                    self._fail_async_compute(cache_key, entry, error)
                raise error

            timeout_ms = self._resolve_async_timeout_ms(
                active_pending, queue_timeout_ms
            )
            deadline = time.monotonic() + timeout_ms / 1000.0
            coordinator = getattr(self, "_tp_vit_coordinator", None)
            remote_shards: Dict[
                int,
                List[Tuple[int, Tuple[MultimodalInput, str, MMEmbeddingCacheEntry]]],
            ] = {}
            if coordinator is not None and not self._greennet_enabled():
                dp_items = [
                    item
                    for item in active_pending
                    if self._is_tp_dp_eligible_input(item[0])
                ]
                if len(dp_items) >= 2:
                    rank_shards = coordinator.assign_shards(
                        dp_items, balance_busy=True
                    )
                    remote_shards = {
                        r: shard for r, shard in rank_shards.items() if r != 0 and shard
                    }

            handled_entries: Set[MMEmbeddingCacheEntry] = set()
            submitted_rank_futures: Dict[int, concurrent.futures.Future] = {}
            try:
                for rank, shard in remote_shards.items():
                    shard_records = []
                    shard_wi_list: List[Tuple[int, MMWorkItem]] = []
                    for orig_idx, (mm_input, cache_key, entry) in shard:
                        defer_hashes = (
                            not self._embedding_cache.enabled
                            and not self._hash_key_cache.enabled
                            and not entry.has_read_callback
                        )
                        wi = MMWorkItem(
                            [mm_input],
                            mm_timeout_ms=self.vit_config.mm_timeout_ms,
                            embedding_cache=self._embedding_cache,
                            hash_key_cache=self._hash_key_cache,
                            cache_claim=(cache_key, entry, "miss"),
                            defer_cache_complete=True,
                            defer_feature_hashes=defer_hashes,
                            deadline=deadline,
                        )
                        item_future: concurrent.futures.Future = (
                            concurrent.futures.Future()
                        )
                        shard_wi_list.append((orig_idx, wi))
                        shard_records.append(
                            (orig_idx, cache_key, entry, wi, item_future)
                        )

                    rank_future = coordinator.submit_remote(
                        {rank: shard_wi_list}, deadline=deadline
                    )[rank]
                    submitted_rank_futures[rank] = rank_future
                    all_item_futures = tuple(rec[4] for rec in shard_records)
                    for _, cache_key, entry, _, item_future in shard_records:
                        self._async_tasks[entry].future = item_future
                        handled_entries.add(entry)
                        item_future.add_done_callback(
                            lambda completed, key=cache_key, cache_entry=entry, rf=rank_future, sf=all_item_futures: self._on_async_tp_dp_item_done(
                                key, cache_entry, completed, rf, sf
                            )
                        )

                    def _on_rank_done(
                        rf: concurrent.futures.Future,
                        records=shard_records,
                    ) -> None:
                        if rf.cancelled():
                            cancel_err = FtRuntimeException(
                                ExceptionType.CANCELLED_ERROR,
                                "ViT async TP-DP compute cancelled before execution",
                            )
                            for _, _, _, _, item_fut in records:
                                if item_fut.set_running_or_notify_cancel():
                                    item_fut.set_exception(cancel_err)
                            return
                        rpc_err = rf.exception()
                        if rpc_err is not None:
                            for _, _, _, _, item_fut in records:
                                if item_fut.set_running_or_notify_cancel():
                                    item_fut.set_exception(rpc_err)
                            return
                        try:
                            outputs_by_idx = {
                                orig_idx: (item_res, item_hashes)
                                for orig_idx, item_res, item_hashes in rf.result()
                            }
                        except Exception as exc:  # noqa: BLE001
                            for _, _, _, _, item_fut in records:
                                if item_fut.set_running_or_notify_cancel():
                                    item_fut.set_exception(exc)
                            return
                        for orig_idx, _, entry, wi, item_fut in records:
                            if not item_fut.set_running_or_notify_cancel():
                                continue
                            try:
                                item_res, item_hashes = outputs_by_idx[orig_idx]
                                entry.set_greennet_verdict(
                                    GreenNetVerdict(passed=True), checked=False
                                )
                                wi.embedding_result = item_res
                                if not wi.defer_feature_hashes and item_hashes is not None:
                                    wi.feature_hashes = item_hashes
                                wi.complete_cache(item_res, force=True)
                            except Exception as exc:  # noqa: BLE001
                                item_fut.set_exception(exc)
                            else:
                                item_fut.set_result(None)

                    rank_future.add_done_callback(_on_rank_done)

                for mm_input, cache_key, entry in active_pending:
                    if entry in handled_entries:
                        continue
                    future = self._async_compute_executor.submit(
                        self._run_async_compute,
                        [mm_input],
                        cache_key,
                        entry,
                        request_id,
                        deadline,
                        user_id,
                        service_name,
                    )
                    self._async_tasks[entry].future = future
                    handled_entries.add(entry)
                    future.add_done_callback(
                        lambda completed, key=cache_key, cache_entry=entry: self._on_async_compute_done(
                            key, cache_entry, completed
                        )
                    )
            except Exception as error:
                self.report_vit_error(error)
                if coordinator is not None and submitted_rank_futures:
                    coordinator.cancel_futures(submitted_rank_futures)
                unsubmitted = [
                    item for item in active_pending if item[2] not in handled_entries
                ]
                self._release_async_slots(len(unsubmitted))
                for _, cache_key, entry in unsubmitted:
                    self._forget_async_task_locked(entry)
                    self._fail_async_compute(cache_key, entry, error)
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
    ) -> None:
        handle = None
        try:
            # GreenNet preprocess (rewrites URL) + async inspect. The inspect
            # done-callback stamps entry.greennet_verdict the moment inspection
            # finishes, so WaitGreenNetVerdict unblocks independently of ViT.
            rewritten, verdict_future, handle = self._begin_greennet(
                mm_inputs,
                entry,
                request_id,
                user_id=user_id,
                service_name=service_name,
                deadline=deadline,
            )
            # ViT embedding runs concurrently with inspection.
            _, work_items = self._mm_embedding_impl(
                rewritten,
                cache_claim=(cache_key, entry, "miss"),
                defer_cache_complete=True,
                request_id=request_id,
                report_embedding_length=False,
                report_image_count=False,
                report_vit_error=False,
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
            verdict = GreenNetVerdict(passed=True)
            if verdict_future is not None:
                verdict = verdict_future.result(
                    timeout=max(0.0, deadline - time.monotonic())
                )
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
            # Future.result() can wake before its done callback stamps the
            # entry. Publish approval synchronously before publishing hashes.
            entry.set_greennet_verdict(verdict, checked=self._greennet_enabled())
            raw_result = work_items[0].embedding_result
            if raw_result is None:
                raise RuntimeError("async embedding did not produce a cache value")
            work_items[0].complete_cache(raw_result, force=True)
        except Exception as e:
            # If greennet never decided (preprocess crash etc.), surface a
            # process-error verdict so WaitGreenNetVerdict doesn't hang.
            self._fail_async_compute(cache_key, entry, e)
        finally:
            self._cancel_greennet(handle)

    def stop(self) -> None:
        """Shutdown asynchronous work, the scheduler and preprocessing workers."""
        with self._async_task_lock:
            if self._stopped:
                return
            self._stopped = True
        self._async_compute_executor.shutdown(wait=True, cancel_futures=True)
        self.preprocess_executor.shutdown()
        self._scheduler.close()
        self._shutdown_greennet_loop()
        self._embedding_cache.clear(RuntimeError("MMProcessEngine stopped"))
        self._hash_key_cache.clear()
        if self._remote_embedding_cache is not None:
            self._remote_embedding_cache.close()
        if getattr(self, "_tp_vit_coordinator", None) is not None:
            self._tp_vit_coordinator.close()
