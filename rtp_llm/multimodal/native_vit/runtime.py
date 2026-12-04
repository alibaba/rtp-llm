"""Native preprocess and forward executors for the ATOM Qwen4 image worker."""

import logging
import time
from concurrent.futures import InvalidStateError
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from threading import Lock

import torch

from rtp_llm.multimodal.mm_scheduler import MMScheduler, MMSchedulerOverloadError
from rtp_llm.utils.base_model_datatypes import MMUrlType

from .qwen_image_preprocess import create_worker_pool, load_extension


@dataclass
class NativePreprocessJob:
    pending: object
    load_ms: float


class RtpImagePreprocess:
    def __init__(self, fallback, config, params):
        if config.mm_preprocess_max_workers < 1:
            raise ValueError("mm_preprocess_max_workers must be positive")
        self.fallback = fallback
        self.config = config
        self._jpeg_warning_lock = Lock()
        self._jpeg_fallback_warned = False
        self.extension = load_extension()
        self.pool = create_worker_pool(
            params["processor"].image_processor,
            config.mm_preprocess_max_workers,
            max(1, config.vit_max_queue_size),
        )
        logging.info(
            "Native Qwen4 image preprocessing enabled with %d C++ workers",
            config.mm_preprocess_max_workers,
        )

    @staticmethod
    def supports(item):
        if item.mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
            return False
        tensor = item.tensor
        # QueryConverter::transQuery supplies torch::empty(1) for URL images.
        # Its contents are uninitialized. Only its metadata identifies this case.
        legacy_url_image = (
            item.mm_type == MMUrlType.IMAGE
            and bool(item.url)
            and tensor.device.type == "cpu"
            and tensor.dtype == torch.float32
            and tensor.shape == (1,)
        )
        options = item.mm_preprocess_config
        return (
            max(
                options.height,
                options.width,
                options.min_pixels,
                options.max_pixels,
                getattr(options, "max_long_side_pixel", -1),
            )
            <= 0
            and not getattr(options, "crop_positions", ())
            and (tensor.numel() == 0 or legacy_url_image)
        )

    def submit(self, work_item):
        if not work_item.should_preprocess:
            return
        if len(work_item.mm_inputs) != 1 or not self.supports(work_item.mm_inputs[0]):
            self.fallback.submit(work_item)
            return
        from rtp_llm.multimodal.multimodal_util import get_bytes_io_from_url

        item = work_item.mm_inputs[0]
        start = time.monotonic_ns()
        deadline = time.monotonic() + work_item.remaining_timeout_s()
        content = get_bytes_io_from_url(
            item.url,
            self.config.download_headers,
            max_file_size_kb=self.config.mm_image_max_file_size_kb,
            deadline=deadline,
        )
        load_ms = (time.monotonic_ns() - start) / 1e6
        try:
            pending = self.pool.submit(
                content.getvalue(), timeout=work_item.remaining_timeout_s()
            )
        except self.extension.QueueFull as exc:
            raise MMSchedulerOverloadError(str(exc)) from exc
        work_item.future = NativePreprocessJob(pending, load_ms)

    def get_result(self, work_item):
        job = work_item.future
        if not isinstance(job, NativePreprocessJob):
            return self._get_fallback_result(work_item, "unsupported_input")
        try:
            prepared = job.pending.get(timeout=work_item.remaining_timeout_s())
        except self.extension.UnsupportedImage as exc:
            if "not compiled with libjpeg support" in str(exc):
                with self._jpeg_warning_lock:
                    if not self._jpeg_fallback_warned:
                        self._jpeg_fallback_warned = True
                        logging.warning(
                            "Native ViT JPEG preprocessing is falling back to Python because "
                            "torchvision was built without libjpeg. Install a torchvision wheel "
                            "built with JPEG support to enable native JPEG preprocessing."
                        )
            # The stock decoder runs in the serving process for unsupported images.
            work_item.remaining_timeout_s()
            self.fallback.submit(work_item)
            return self._get_fallback_result(work_item, "unsupported_decode")
        work_item.preprocess_result = (prepared.pixel_values, prepared.grid_thw)
        from rtp_llm.multimodal.mm_process_engine import _report_preprocess_timing

        _report_preprocess_timing(
            job.load_ms + prepared.execution_us / 1000, job.load_ms
        )
        logging.info(
            "ViT execution request_id=%s stage=preprocess backend=cpp",
            work_item.request_id,
        )

    def _get_fallback_result(self, work_item, reason):
        result = self.fallback.get_result(work_item)
        if work_item.future is not None:
            logging.info(
                "ViT execution request_id=%s stage=preprocess backend=python reason=%s",
                work_item.request_id,
                reason,
            )
        return result

    def shutdown(self):
        self.pool.close()
        self.fallback.shutdown()


class SynchronizedForward:
    """Finish a lane's writes before RTP publishes the result to RPC or cache readers."""

    def __init__(self, model, device, encoder):
        self.encoder = encoder
        self.model = model
        self.device = device

    def __getattr__(self, name):
        return getattr(self.model, name)

    def batched_embedding(self, inputs, types):
        try:
            if self.encoder is not None and all(t == MMUrlType.IMAGE for t in types):
                return self.encoder(inputs)
            return self.model.batched_embedding(inputs, types)
        finally:
            if self.device.type == "cuda":
                # This waits on the calling lane only. Other lanes may submit or run.
                torch.cuda.current_stream(self.device).synchronize()


class NativeStreamScheduler(MMScheduler):
    def __init__(self, mm_part, *, streams, device, encoder=None, **kwargs):
        self._native_device = torch.device(device)
        if self._native_device.type == "cuda":
            with torch.cuda.device(self._native_device):
                # The model and cache are shared. Finish initial weight copies
                # before any lane starts reading weights.
                torch.cuda.synchronize(self._native_device)
                self._streams = [
                    torch.cuda.Stream(device=self._native_device)
                    for _ in range(streams)
                ]
            if len({stream.cuda_stream for stream in self._streams}) != streams:
                raise ValueError(
                    "the configured ViT workers require more distinct device streams"
                )
        else:
            self._streams = [None] * streams
        self._native_workers = load_extension().ForwardWorkers(streams)
        try:
            super().__init__(
                SynchronizedForward(mm_part, self._native_device, encoder),
                device=device,
                **kwargs
            )
        except BaseException:
            self._native_workers.close(0)
            raise
        logging.info(
            "Native ViT forward workers enabled with %d streams on %s",
            streams,
            self._native_device,
        )

    def _collect_batch(self):
        # Keep waiting requests in RTP's bounded queue while every stream is busy.
        while not self._stopped.is_set():
            if self._native_workers.wait_capacity(0.05):
                return super()._collect_batch()
        return None

    def _execute_batch(self, batch):
        if batch:
            self._native_workers.submit(partial(self._execute_on_lane, batch))

    def _execute_on_lane(self, batch, lane):
        stream = self._streams[lane]
        try:
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                super()._execute_batch(batch)
        except Exception as error:
            # The stock _execute_batch handles forward errors. Also resolve
            # waiters if native stream setup or an outer scheduler phase fails.
            source_type, message, oom = self._failure_details(error)
            logging.exception("ViT forward lane %d failed", lane)
            self._clear_exception_references(error)
            for chunk in batch:
                if not chunk.request.future.done():
                    try:
                        self._fail(chunk.request, source_type, message, oom)
                    except InvalidStateError:
                        pass

    def close(self, timeout=10.0):
        end = time.monotonic() + timeout
        collected = super().close(timeout)
        drained = self._native_workers.close(max(0.0, end - time.monotonic()))
        if not drained:
            logging.warning("Native ViT forward workers are still draining")
        return collected and drained
