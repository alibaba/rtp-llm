"""RTP batch admission and completion for the native HIP workers."""

from contextlib import nullcontext
import gc
import itertools
import logging
import threading
import time

import torch

from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import GaugeMetrics
from rtp_llm.multimodal.mm_scheduler import MMScheduler, _store_embedding_outputs
from rtp_llm.utils.base_model_datatypes import MMUrlType

from .runtime import SynchronizedForward


class DirectForwardScheduler(MMScheduler):
    def __init__(
        self, mm_part, *, streams, device, encoder, profile_requested, **kwargs
    ):
        self._encoder = encoder
        self._pool = encoder.workers
        self._slots = streams
        self._condition = threading.Condition()
        self._jobs = {}
        self._ids = itertools.count()
        self._profile_requested = profile_requested
        if not encoder.dynamic:
            self._position_gpu = encoder.position.to(device)
            if self._position_gpu.is_cuda:
                torch.cuda.current_stream(device).synchronize()
        try:
            super().__init__(
                SynchronizedForward(mm_part, torch.device(device), encoder),
                device=device,
                **kwargs,
            )
        except BaseException:
            self._pool.stop()
            raise
        self._consumer = threading.Thread(
            target=self._consume, name="vit-forward-completion", daemon=True
        )
        try:
            self._consumer.start()
        except BaseException:
            super().close()
            raise
        logging.info("ViT graph dispatch uses %d native HIP lanes", streams)

    def _executor_loop(self):
        try:
            super()._executor_loop()
        finally:
            # No more submissions. The pool finishes all admitted jobs before
            # the completion queue returns its end-of-stream marker.
            self._pool.stop()

    def _collect_batch(self):
        with self._condition:
            while len(self._jobs) >= self._slots and not self._stopped.is_set():
                self._condition.wait(0.05)
        return super()._collect_batch()

    def _execute_batch(self, batch):
        if not batch:
            return
        items = [item for chunk in batch for item in chunk.work_items]
        pixels, positions = [], []
        for item in items:
            if item.mm_type != MMUrlType.IMAGE or not self._encoder.supports(
                *item.preprocess_result
            ):
                # Preserve ordering and model semantics for mixed and eager-only
                # batches. The fallback runs on the scheduler thread.
                super()._execute_batch(batch)
                return
            tensor, grid = item.preprocess_result
            if self._encoder.dynamic:
                pixels.extend(self._encoder.dynamic_inputs(tensor, grid))
                positions.append(self._encoder.model.get_position_ids(grid)[0])
            else:
                pixels.append(tensor)
                positions.append(
                    self._position_gpu if grid.is_cuda else self._encoder.position
                )

        kmonitor.report(GaugeMetrics.VIT_EMBEDDING_BATCH_SIZE_METRIC, len(batch))
        self._report_queue_wait(batch)
        self._report_queue_depth()
        if self._profile_requested():
            # Kineto start/stop must be on the same thread. Keep the capture
            # open through the event even though launches run on C++ threads.
            finished = threading.Event()
            with self._forward_profiler(), torch.profiler.record_function(
                "vit.native.forward"
            ):
                self._submit(batch, items, pixels, positions, finished)
                finished.wait()
        else:
            self._submit(batch, items, pixels, positions, None)

    def _submit(self, batch, items, pixels, positions, finished):
        key = next(self._ids)
        with self._condition:
            self._jobs[key] = (batch, items, positions, time.monotonic(), finished)
            try:
                self._pool.submit(key, pixels)
            except BaseException:
                del self._jobs[key]
                self._condition.notify_all()
                raise

    def _consume(self):
        while (result := self._pool.take()) is not None:
            self._finish(result)
            del result

    def _finish(self, result):
        key = result.id()
        with self._condition:
            batch, items, positions, start, finished = self._jobs[key]
        try:
            # Wait on the native lane's HIP event before exposing tensors
            # to other streams, RPC readers, or the shared cache.
            embeddings = result.wait()
            kmonitor.report(
                GaugeMetrics.VIT_EMBEDDING_FORWARD_RT_METRIC,
                (time.monotonic() - start) * 1000,
            )
            with (
                torch.cuda.device(embeddings[0].device)
                if embeddings and embeddings[0].is_cuda
                else nullcontext()
            ):
                _store_embedding_outputs(
                    items, list(zip(embeddings, positions, strict=True))
                )
            for chunk in batch:
                logging.info(
                    "ViT execution request_id=%s stage=forward backend=aoti graph=%s images=%d",
                    chunk.work_items[0].request_id,
                    self._encoder.graph_path,
                    chunk.n_images,
                )
                self._complete_chunk(chunk)
        except Exception as exc:
            source, message, oom = self._failure_details(exc)
            logging.exception("Native ViT batch %d failed", key)
            self._clear_exception_references(exc)
            if oom:
                gc.collect()
                torch.cuda.empty_cache()
            for chunk in batch:
                if not chunk.request.future.done():
                    self._fail(chunk.request, source, message, oom)
        finally:
            with self._condition:
                del self._jobs[key]
                self._condition.notify_all()
            if finished is not None:
                finished.set()

    def close(self, timeout=10.0):
        end = time.monotonic() + timeout
        stopped = super().close(timeout)
        self._consumer.join(max(0.0, end - time.monotonic()))
        return stopped and not self._consumer.is_alive()
