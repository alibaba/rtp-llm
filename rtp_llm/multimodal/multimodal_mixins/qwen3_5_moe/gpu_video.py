"""Request-owned NVDEC inputs and bounded concurrent GPU preprocessing."""

import copy
import importlib
import io
import logging
import math
import os
import queue
import sys
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import _imp
import torch

from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal.qwen3_vl_video import (
    decode_video,
    resize_video_to_shape,
    resolve_video_size,
    sample_frame_indices,
    video_resize_shape,
)

_VIDEO_METRIC_TAGS = {"model": "qwen35", "mm_type": "video", "backend": "nvdec"}


def _record_video_metric_drop(stage, reason):
    """Accumulate only; slow logging/KMonitor backends run on the daemon."""
    try:
        _get_video_metric_reporter().record_drop(stage, reason)
    except Exception:
        # Failure to create a diagnostics thread cannot fail inference.
        pass


@dataclass
class _CudaVideoMetricSample:
    metric: GaugeMetrics
    stage: str
    start: object
    end: object
    base_us: float = 0.0
    sampled_frames: int | None = None
    resized_pixels: int | None = None

    def report(self):
        # Only the metrics daemon waits; never drain a producer/consumer stream
        # or retain its tensors. This also reports the final idle request.
        self.end.synchronize()
        value = self.base_us + self.start.elapsed_time(self.end) * 1000.0
        kmonitor.report(
            self.metric,
            value,
            {
                **_VIDEO_METRIC_TAGS,
                "timing": "wall_plus_cuda" if self.stage == "decode" else "cuda_event",
            },
        )
        if self.sampled_frames is not None:
            kmonitor.report(
                GaugeMetrics.VIT_VIDEO_FRAME_COUNT_METRIC,
                self.sampled_frames,
                _VIDEO_METRIC_TAGS,
            )
        if self.resized_pixels is not None:
            kmonitor.report(
                GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
                self.resized_pixels,
                _VIDEO_METRIC_TAGS,
            )


class _CudaVideoMetricReporter:
    """Bounded, event-only diagnostics; independent from inference scheduling."""

    def __init__(self, capacity=256):
        self._pending = queue.Queue(maxsize=capacity)
        self._drop_lock = threading.Lock()
        self._drops = {}
        self._drop_total = 0
        self._drop_last_log = float("-inf")
        self._thread = threading.Thread(
            target=self._run, name="qwen35-video-metrics", daemon=True
        )
        self._thread.start()

    def submit(self, sample):
        try:
            self._pending.put_nowait(sample)
        except queue.Full:
            self.record_drop(sample.stage, "queue_full")

    def record_drop(self, stage, reason):
        # Only fixed stage/reason pairs, no unbounded per-request state.
        with self._drop_lock:
            key = (stage, reason)
            self._drops[key] = (self._drops[key] if key in self._drops else 0) + 1
            self._drop_total += 1

    def _flush_drops(self):
        with self._drop_lock:
            dropped, self._drops = self._drops, {}
            total = self._drop_total
        if not dropped:
            return
        now = time.monotonic()
        if now - self._drop_last_log >= 60:
            try:
                logging.warning(
                    "NVDEC preprocessing metric samples dropped: counts=%s total=%d",
                    dropped,
                    total,
                )
            except Exception:
                pass
            self._drop_last_log = now
        for (stage, reason), count in dropped.items():
            try:
                kmonitor.report(
                    AccMetrics.VIT_PREPROCESS_METRIC_DROPPED_QPS_METRIC,
                    count,
                    {**_VIDEO_METRIC_TAGS, "stage": stage, "reason": reason},
                )
            except Exception:
                # Never recursively report an error from the reporting backend.
                pass

    def _run(self):
        while True:
            try:
                sample = self._pending.get(timeout=1)
            except queue.Empty:
                self._flush_drops()
                continue
            try:
                sample.report()
            except Exception:
                self.record_drop(sample.stage, "report_error")
            finally:
                self._pending.task_done()
                del sample
            self._flush_drops()


_cuda_video_metric_reporter = None
_cuda_video_metric_lock = threading.Lock()


def _get_video_metric_reporter():
    global _cuda_video_metric_reporter
    with _cuda_video_metric_lock:
        if _cuda_video_metric_reporter is None:
            _cuda_video_metric_reporter = _CudaVideoMetricReporter()
        return _cuda_video_metric_reporter


def _submit_video_metric(sample):
    _get_video_metric_reporter().submit(sample)


@contextmanager
def _cuda_video_timer(
    metric, stage, device, *, base_us=0.0, sampled_frames=None, resized_pixels=None
):
    if torch.device(device).type != "cuda":
        yield
        return
    try:
        stream = torch.cuda.current_stream(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record(stream)
    except Exception:
        _record_video_metric_drop(stage, "report_error")
        yield
        return
    # A failed stage must not emit a successful duration/frame count.
    yield
    try:
        end.record(stream)
        _submit_video_metric(
            _CudaVideoMetricSample(
                metric, stage, start, end, base_us, sampled_frames, resized_pixels
            )
        )
    except Exception:
        _record_video_metric_drop(stage, "report_error")


@dataclass(frozen=True)
class GpuVideoInput:
    """Preprocessed video input, safe to return from a spawn worker.

    NVDEC requests carry compressed media and decode in the embedding process;
    CPU-backend requests carry the already-cut native RGB frames and skip the
    decode step entirely. Everything downstream (resize/normalize/patchify)
    runs on the GPU for both backends.
    """

    encoded: bytes
    total_frames: int
    frame_indices: Tuple[int, ...]
    height: int
    width: int
    resized_height: int
    resized_width: int
    patch_size: int
    temporal_patch_size: int
    color_space: int = 2
    source_fps: float = 0.0
    full_range: bool = False
    bit_depth: int = 8
    # CPU-backend frames, native resolution RGB uint8 on CPU; NVDEC leaves it None.
    frames: Optional[torch.Tensor] = None

    @property
    def shape(self):
        temporal = math.ceil(len(self.frame_indices) / self.temporal_patch_size)
        return (
            temporal
            * (self.resized_height // self.patch_size)
            * (self.resized_width // self.patch_size),
            3 * self.temporal_patch_size * self.patch_size**2,
        )

    @property
    def workspace_bytes(self):
        if self.frames is not None:
            # CPU-cut frames H2D (native RGB uint8) plus float resize buffers.
            return len(self.frame_indices) * (
                12 * self.height * self.width
                + 36 * self.resized_height * self.resized_width
            )
        # NVDEC surfaces, expanded integer color-conversion intermediates,
        # selected frames, and float resize/processor buffers.
        return 48 * self.height * self.width + len(self.frame_indices) * (
            64 * self.height * self.width
            + 36 * self.resized_height * self.resized_width
        )


@dataclass
class PreparedGpuVideo:
    """Request-owned patches; the embedding stream waits for their producer."""

    source: GpuVideoInput
    pixels: torch.Tensor
    ready: torch.cuda.Event

    @property
    def shape(self):
        return self.source.shape

    @property
    def frame_indices(self):
        return self.source.frame_indices

    @property
    def resized_height(self):
        return self.source.resized_height

    @property
    def resized_width(self):
        return self.source.resized_width

    def consume(self, stream):
        stream.wait_event(self.ready)
        self.pixels.record_stream(stream)
        return self.pixels


def prepare_gpu_video(
    encoded, configs, processor, factor, size=None, *, vit_config=None
):
    """Determine the same frame/grid policy without creating a CUDA context."""
    import av

    with av.open(io.BytesIO(encoded)) as container:
        if not container.streams.video:
            raise ValueError("video input has no video stream")
        stream = container.streams.video[0]
        total_frames = stream.frames
        fps = float(stream.average_rate or 0)
        height, width = stream.height, stream.width
        context = stream.codec_context
        color_space = int(context.colorspace)
        color_range = int(context.color_range)
        # 2 == JPEG/full range; 0/1 are unspecified/limited.
        full_range = color_range == 2
        if context.format is None:
            raise ValueError(
                "NVDEC video preprocessing requires a known pixel format; use the cpu backend for this input"
            )
        if height <= 0 or width <= 0 or (height % 2) != 0 or (width % 2) != 0:
            raise ValueError(
                f"NVDEC YUV420 preprocessing requires positive even dimensions, got {width}x{height}"
            )
        fmt = context.format.name
        # av >= 16 removed VideoCodecContext.bits_per_raw_sample; the accepted
        # pixel-format whitelist below already determines the bit depth.
        bit_depth = 10 if fmt in ("yuv420p10le", "p010le") else 8
        # NVDEC outputs NV12 (8-bit) or P016 (10-bit); both are YUV420. Accept
        # full-range and BT.2020 too: the RGB conversion below selects the
        # matching range/matrix coefficients instead of rejecting the input.
        if (
            fmt not in ("yuv420p", "yuvj420p", "yuv420p10le", "p010le")
            or bit_depth not in (8, 10)
            or color_space not in (1, 2, 5, 6, 9, 10)
        ):
            raise ValueError(
                "NVDEC video preprocessing supports 8/10-bit YUV420 with BT.601/709/2020 color; use the cpu backend for this input"
            )
    if total_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            "NVDEC video preprocessing requires an indexed video with a frame "
            "count and average frame rate; use the cpu video backend for this input"
        )
    indices = tuple(
        sample_frame_indices(total_frames, fps, configs, vit_config=vit_config)
    )
    count = len(indices)
    out_h, out_w = video_resize_shape(
        configs,
        count,
        height,
        width,
        processor,
        size if size is not None else resolve_video_size(processor),
    )
    data = GpuVideoInput(
        encoded,
        total_frames,
        indices,
        height,
        width,
        out_h,
        out_w,
        processor.patch_size,
        processor.temporal_patch_size,
        color_space,
        fps,
        full_range,
        bit_depth,
    )
    grid = torch.tensor(
        [
            [
                math.ceil(count / processor.temporal_patch_size),
                out_h // processor.patch_size,
                out_w // processor.patch_size,
            ]
        ],
        dtype=torch.int64,
    )
    return data, grid


def prepare_cpu_video(
    encoded, configs, processor, factor, size=None, *, vit_config=None
):
    """Cut frames on CPU and plan the same grid as the NVDEC path.

    The CPU backend differs from NVDEC only in this step: decord samples the
    native-resolution RGB frames in the spawn worker and they cross IPC as a
    uint8 tensor. Resize, normalization, and patchify still run on the GPU.
    """
    video, metadata = decode_video(io.BytesIO(encoded), configs, vit_config=vit_config)
    indices = tuple(metadata.frames_indices)
    count = len(indices)
    height, width = video.shape[-2], video.shape[-1]
    out_h, out_w = video_resize_shape(
        configs,
        count,
        height,
        width,
        processor,
        size if size is not None else resolve_video_size(processor),
    )
    if (height, width) != (out_h, out_w):
        video = resize_video_to_shape(video, processor, out_h, out_w)
        height, width = out_h, out_w
    data = GpuVideoInput(
        b"",
        metadata.total_num_frames,
        indices,
        height,
        width,
        out_h,
        out_w,
        processor.patch_size,
        processor.temporal_patch_size,
        source_fps=metadata.fps,
        frames=video,
    )
    grid = torch.tensor(
        [
            [
                math.ceil(count / processor.temporal_patch_size),
                out_h // processor.patch_size,
                out_w // processor.patch_size,
            ]
        ],
        dtype=torch.int64,
    )
    return data, grid


@lru_cache(maxsize=1)
def is_nvdec_available() -> bool:
    """Return True when CUDA (non-ROCm) and PyNvVideoCodec are available."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        _load_nvcodec()
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def _load_nvcodec():
    # Decord loads FFmpeg globally. Bind NVDEC to its own newer FFmpeg ABI
    # instead of resolving those symbols from Decord's incompatible version.
    # Serialize imports and restore the process flags even when loading fails.
    _imp.acquire_lock()
    flags = sys.getdlopenflags()
    try:
        sys.setdlopenflags((flags | os.RTLD_DEEPBIND) & ~os.RTLD_GLOBAL)
        return importlib.import_module("PyNvVideoCodec")
    except ImportError as exc:
        raise RuntimeError(
            "QWEN35_VIDEO_BACKEND=nvdec requires PyNvVideoCodec and the matching "
            "NVIDIA libnvcuvid.so and libnvidia-encode.so driver libraries "
            "in LD_LIBRARY_PATH"
        ) from exc
    finally:
        sys.setdlopenflags(flags)
        _imp.release_lock()


def nv12_coefficients(color_space, full_range=False):
    """Fixed-point YUV->RGB coefficients (scale 8192) for the input matrix.

    color_space: 1=BT.709, 5/6=BT.601, 9/10=BT.2020, 2=unspecified (BT.601).
    Limited range scales luma by 255/219 and chroma by 255/224 with a 16/128
    offset; full range keeps luma as-is and only centers chroma at 128.
    """
    if color_space in (9, 10):
        cr, cu, cgu, cgv = (
            (12080, 15413, -1348, -4680) if full_range else (13756, 17545, -1534, -5327)
        )
    elif color_space == 1:
        cr, cu, cgu, cgv = (
            (12901, 15201, -1534, -3835) if full_range else (14686, 17305, -1747, -4366)
        )
    else:
        cr, cu, cgu, cgv = (
            (11485, 14516, -2818, -5850) if full_range else (13075, 16525, -3209, -6660)
        )
    cy, y_off = (8192, 0) if full_range else (9539, 16)
    return cy, y_off, cr, cu, cgu, cgv


def nv12_to_rgb(video, height, color_space, full_range=False):
    """Match Decord/x86 swscale's fixed-point RGB conversion."""
    if video.is_cuda and video.is_contiguous():
        from .vision_kernels import nv12_rgb

        return nv12_rgb(video, height, color_space, full_range)
    # Each contribution is truncated before addition, matching the CPU's
    # signed high-word multiply.
    cy, y_off, cr, cu, cgu, cgv = nv12_coefficients(color_space, full_range)
    n, _, width = video.shape
    y = ((video[:, :height].to(torch.int32) - y_off) * cy) >> 13
    chroma = video[:, height:].reshape(n, height // 2, width // 2, 2)
    chroma = chroma.permute(0, 3, 1, 2).to(torch.int32) - 128
    chroma = chroma.repeat_interleave(2, 2).repeat_interleave(2, 3)
    u, v = chroma[:, 0], chroma[:, 1]
    rgb = torch.stack(
        [
            y + ((v * cr) >> 13),
            y + ((u * cgu) >> 13) + ((v * cgv) >> 13),
            y + ((u * cu) >> 13),
        ],
        dim=1,
    )
    return rgb.clamp_(0, 255).to(torch.uint8)


class _DecodeThreadState(threading.local):
    """Per-thread NVDEC session and CUDA stream state with typed defaults."""

    def __init__(self):
        super().__init__()
        self.device = None
        self.stream = None
        self.decoder = None
        self.key = None
        self.capacity = (0, 0)
        self.dimensions = None
        self.output_device = None
        self.output_stream = None
        self.preprocess_device = None
        self.preprocess_stream = None
        self.preprocess_processor = None
        self.processor_source = None
        self.processor_device = None


# One hardware session per decoding thread. No media, frames, or outputs are
# retained: every request creates a fresh demuxer and consumes through EOS.
_decode_state = _DecodeThreadState()


@torch.inference_mode()
def decode_video_cuda(data: GpuVideoInput, device):
    """Decode in display order and copy sampled frames directly into CUDA."""
    nvc = _load_nvcodec()
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("NVDEC preprocessing requires a CUDA embedding device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device), torch.profiler.record_function("video_nvdec"):
        consumer_stream = torch.cuda.current_stream(device)
        if _decode_state.device != device:
            _decode_state.stream = torch.cuda.Stream(device=device)
            _decode_state.device = device
        stream = _decode_state.stream
        with torch.cuda.stream(stream):
            try:
                return _decode_on_stream(data, device, nvc, stream, consumer_stream)
            except Exception as exc:
                if not _is_nvdec_decoder_creation_error(exc):
                    raise
                # Some streams that PyAV can decode are rejected by
                # cuvidCreateDecoder (unsupported profile or an exhausted
                # decoder session). Decode this input on the CPU instead of
                # failing the request.
                logging.warning(
                    "NVDEC decoder creation failed (%s); falling back to CPU "
                    "decode for this video",
                    exc,
                )
                video, _ = decode_video(
                    io.BytesIO(data.encoded), None, frame_indices=data.frame_indices
                )
                with torch.cuda.stream(consumer_stream):
                    return video.to(device=device)


def _is_nvdec_decoder_creation_error(exc):
    """Only fall back when cuvid could not open a decoder, not on data errors."""
    name = type(exc).__name__
    text = str(exc)
    return (
        "PyNvVCException" in name
        or "HandleVideoSequence" in text
        or "cuvidCreateDecoder" in text
    )


def _get_video_decoder(data, device, nvc, stream, codec):
    # Inputs are validated as 8/10-bit YUV420. A session can change resolution
    # while keeping its device, stream, codec and bit depth. Reserve a 2K window
    # for landscape/portrait HD; grow it only when a larger input requires it.
    key = (device.index, stream.cuda_stream, codec, data.bit_depth)
    dimensions = (data.width, data.height)
    same_session = _decode_state.key == key
    capacity = _decode_state.capacity if same_session else (0, 0)
    try:
        if not same_session or any(d > c for d, c in zip(dimensions, capacity)):
            _decode_state.decoder = None
            _decode_state.key = None
            capacity = tuple(max(2048, d, c) for d, c in zip(dimensions, capacity))
            decoder = nvc.CreateDecoder(
                gpuid=device.index,
                codec=codec,
                cudacontext=0,
                cudastream=stream.cuda_stream,
                usedevicememory=True,
                maxwidth=capacity[0],
                maxheight=capacity[1],
                outputColorType=nvc.OutputColorType.NATIVE,
            )
            _decode_state.decoder = decoder
            _decode_state.key = key
            _decode_state.capacity = capacity
        elif _decode_state.dimensions != dimensions:
            # The preceding request consumed EOS and completed all surface
            # copies. Reconfigure on the owning thread before the next stream.
            _decode_state.decoder.setReconfigParams(*dimensions)
        _decode_state.dimensions = dimensions
        return _decode_state.decoder
    except Exception:
        # A failed reconfiguration must not leak a partially configured session.
        _decode_state.decoder = None
        _decode_state.key = None
        raise


def _decode_on_stream(data, device, nvc, stream, consumer_stream):
    # A dedicated decode stream keeps surface-lifetime waits from draining the
    # preceding ViT forward on the consumer stream. Only sampled frames cross
    # the stream boundary; no frame or embedding is cached across requests.
    decode_start_ns = time.monotonic_ns()
    offset = 0

    def feed(buffer):
        nonlocal offset
        chunk = data.encoded[offset : offset + len(buffer)]
        buffer[: len(chunk)] = chunk
        offset += len(chunk)
        return len(chunk)

    demuxer = nvc.CreateDemuxer(feed)
    decoder = _get_video_decoder(data, device, nvc, stream, demuxer.GetNvCodecId())
    positions = {}
    for slot, index in enumerate(data.frame_indices):
        positions.setdefault(index, []).append(slot)
    wanted = set(positions)
    selected = set()
    # Copy sampled surfaces straight into their final ordered buffer. The
    # decoder owns/recycles its surfaces, so the copy and lifetime wait remain.
    sample_dtype = torch.uint16 if data.bit_depth > 8 else torch.uint8
    sampled = torch.empty(
        (len(data.frame_indices), data.height * 3 // 2, data.width),
        device=device,
        dtype=sample_dtype,
    )
    count = 0
    try:
        # Include the demuxer's EOS packet: draining delayed/B-frames is
        # required both for display-order indices and safe session reuse.
        for packet in demuxer:
            frames = decoder.Decode(packet)
            copied = False
            for frame in frames:
                if count in wanted:
                    tensor = torch.from_dlpack(frame)
                    if (
                        tensor.device != device
                        or tensor.dtype != sample_dtype
                        or tuple(tensor.shape) != (data.height * 3 // 2, data.width)
                    ):
                        raise ValueError(
                            "NVDEC returned an unexpected frame shape/device/dtype"
                        )
                    for slot in positions[count]:
                        sampled[slot].copy_(tensor)
                    selected.add(count)
                    copied = True
                count += 1
            if copied:
                # The next Decode may recycle its external surfaces.
                stream.synchronize()
        if count != data.total_frames:
            # Container frame counts are estimates for some codecs; the decoded
            # count is authoritative and extra frames are simply ignored.
            logging.warning(
                "NVDEC frame count differs from container: decoded=%d container=%d",
                count,
                data.total_frames,
            )
        missing = wanted - selected
        if missing:
            # The container promised more frames than the stream contains
            # (nb_frames is an estimate). Repeat the last decoded frame for
            # the sampled indices past the end so the patch grid stays
            # consistent instead of failing the whole request.
            if not selected or any(index < count for index in missing):
                raise ValueError(
                    "NVDEC did not produce all sampled frames: "
                    f"decoded={count}, container={data.total_frames}, "
                    f"selected={len(selected)}, wanted={len(wanted)}, "
                    f"missing={sorted(missing)[:8]}"
                )
            last_source = sampled[positions[max(selected)][0]]
            for index in missing:
                for slot in positions[index]:
                    sampled[slot].copy_(last_source)
                selected.add(index)
            logging.warning(
                "NVDEC stream ended before sampled frames: decoded=%d "
                "container=%d padded=%d",
                count,
                data.total_frames,
                len(missing),
            )
        # Surface copies are already complete at the lifetime waits above.
        # Measure completed demux/NVDEC/copy wall time separately from the RGB
        # conversion enqueued on the consumer stream.
        decode_wall_us = (time.monotonic_ns() - decode_start_ns) / 1000.0
        # Explicit indexing also preserves duplicates in a sampling policy.
        consumer_stream.wait_stream(stream)
        with torch.cuda.stream(consumer_stream):
            sampled.record_stream(consumer_stream)
            if data.bit_depth > 8:
                # P016 stores 10-bit samples in 16-bit words. NVIDIA surfaces are
                # left-aligned (>> 8); some builds right-align (>> depth-8). Pick
                # the shift on GPU to avoid a host synchronization stall.
                if sampled.numel():
                    shift = torch.where(
                        sampled.amax() > ((1 << data.bit_depth) - 1),
                        8,
                        data.bit_depth - 8,
                    )
                    sampled = (sampled >> shift).to(torch.uint8)
                else:
                    sampled = sampled.to(torch.uint8)
            with _cuda_video_timer(
                GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC,
                "decode",
                device,
                base_us=decode_wall_us,
                sampled_frames=len(data.frame_indices),
            ):
                return nv12_to_rgb(
                    sampled, data.height, data.color_space, data.full_range
                )
    except Exception:
        # A failed/incompletely drained session must not reach the next request.
        _decode_state.decoder = None
        _decode_state.key = None
        raise


class VideoDecodePool:
    """Bounded worker pool for ordered decode and full GPU preprocessing."""

    def __init__(self, max_workers: int):
        if max_workers < 1:
            raise ValueError("video decode workers must be positive")
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="qwen35-nvdec"
        )
        # The pool belongs to the vision module, without retaining the module.
        self._finalizer = weakref.finalize(
            self, self._executor.shutdown, wait=False, cancel_futures=True
        )

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._finalizer.detach()

    @contextmanager
    def decode(self, inputs, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("VideoDecodePool.decode requires a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with self._map(_decode_video_ready, inputs, device) as results:

            def recorded():
                for video in results:
                    video.record_stream(torch.cuda.current_stream(device))
                    yield video

            yield recorded()

    @contextmanager
    def preprocess(self, inputs, processor, device, dtype):
        with self._map(
            _preprocess_video_ready, inputs, processor, device, dtype
        ) as results:
            yield results

    @contextmanager
    def _map(self, function, inputs, *args):
        inputs = iter(inputs)
        pending = deque()

        def submit_next():
            data = next(inputs, None)
            if data is not None:
                pending.append(self._executor.submit(function, data, *args))

        def results():
            for _ in range(self.max_workers):
                submit_next()
            while pending:
                future = pending.popleft()
                video = future.result()
                yield video
                del video, future
                submit_next()

        iterator = results()
        try:
            yield iterator
        finally:
            iterator.close()
            for future in pending:
                future.cancel()
            # Drain work on failure/early exit before accepting another batch.
            wait(pending)
            pending.clear()


@torch.inference_mode()
def _decode_video_ready(data, device):
    with torch.cuda.device(device):
        if _decode_state.output_device != device:
            _decode_state.output_stream = torch.cuda.Stream(device=device)
            _decode_state.output_device = device
        stream = _decode_state.output_stream
        with torch.cuda.stream(stream):
            video = decode_video_cuda(data, device)
            stream.synchronize()
            return video


@torch.inference_mode()
def _preprocess_video_ready(data, processor, device, dtype):
    device = torch.device(device)
    with torch.cuda.device(device):
        if _decode_state.preprocess_device != device:
            _decode_state.preprocess_stream = torch.cuda.Stream(device=device)
            _decode_state.preprocess_device = device
        stream = _decode_state.preprocess_stream
        if (
            _decode_state.processor_source is not processor
            or _decode_state.processor_device != device
        ):
            # Transformers caches CUDA mean/std tensors by processor instance.
            # A thread-local copy keeps their initialization and reuse on this
            # worker's stream rather than racing another producer stream.
            _decode_state.preprocess_processor = copy.copy(processor)
            _decode_state.processor_source = processor
            _decode_state.processor_device = device
        with torch.cuda.stream(stream), torch.profiler.record_function("video_prepare"):
            if data.frames is not None:
                # CPU backend: frames were cut and resized in the worker; only
                # the GPU tail remains (H2D -> normalize/patchify).
                video = data.frames.to(device=device)
            else:
                video = decode_video_cuda(data, device)
            pixels = preprocess_video_cuda(
                data, _decode_state.preprocess_processor, device, video=video
            ).to(dtype=dtype)
            ready = torch.cuda.Event()
            ready.record(stream)
            return PreparedGpuVideo(data, pixels, ready)


def process_video_pixels(video, processor):
    """Qwen3-VL single-video patch order without singleton stack/cat copies."""
    patches = processor.rescale_and_normalize(
        video.unsqueeze(0),
        processor.do_rescale,
        processor.rescale_factor,
        processor.do_normalize,
        (
            tuple(processor.image_mean)
            if type(processor.image_mean) is list
            else processor.image_mean
        ),
        (
            tuple(processor.image_std)
            if type(processor.image_std) is list
            else processor.image_std
        ),
    )
    temporal = processor.temporal_patch_size
    patch = processor.patch_size
    merge = processor.merge_size
    frames = patches.shape[1]
    if pad := -frames % temporal:
        patches = torch.cat(
            (patches, patches[:, -1:].expand(-1, pad, -1, -1, -1)), dim=1
        )
    batch, frames, channels, height, width = patches.shape
    grid_t, grid_h, grid_w = frames // temporal, height // patch, width // patch
    patches = patches.view(
        batch,
        grid_t,
        temporal,
        channels,
        grid_h // merge,
        merge,
        patch,
        grid_w // merge,
        merge,
        patch,
    ).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    return patches.reshape(
        grid_t * grid_h * grid_w, channels * temporal * patch * patch
    )


@torch.inference_mode()
def preprocess_video_cuda(data: GpuVideoInput, processor, device, *, video=None):
    if video is None:
        video = decode_video_cuda(data, device)
    with torch.profiler.record_function("video_resize"), _cuda_video_timer(
        GaugeMetrics.VIT_IMAGE_RESIZE_RT_US_METRIC,
        "resize",
        device,
        resized_pixels=int(video.shape[0]) * data.resized_height * data.resized_width,
    ):
        if tuple(video.shape[-2:]) != (data.resized_height, data.resized_width):
            # Match CPU uint8 bicubic/AA rounding while retaining CUDA pixels.
            # Set QWEN35_VIDEO_TRITON_RESIZE=0 to restore Torch CUDA resize.
            if (
                os.environ.get("QWEN35_VIDEO_TRITON_RESIZE", "1") == "1"
                and video.dtype == torch.uint8
                and processor.resample == 3
            ):
                from .vision_video_resize import resize_bicubic_uint8

                video = resize_bicubic_uint8(
                    video, data.resized_height, data.resized_width
                )
            else:
                video = resize_video_to_shape(
                    video, processor, data.resized_height, data.resized_width
                )
    with torch.profiler.record_function("video_processor"), _cuda_video_timer(
        GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, "processor", device
    ):
        pixels = process_video_pixels(video, processor)
    if not pixels.is_cuda or tuple(pixels.shape) != data.shape:
        raise ValueError("video processor changed the device or expected patch shape")
    expected_grid = [
        [
            math.ceil(len(data.frame_indices) / data.temporal_patch_size),
            data.resized_height // data.patch_size,
            data.resized_width // data.patch_size,
        ]
    ]
    expected_patches = math.prod(expected_grid[0])
    if pixels.shape[0] != expected_patches:
        raise ValueError("video processor changed the expected grid")
    return pixels
