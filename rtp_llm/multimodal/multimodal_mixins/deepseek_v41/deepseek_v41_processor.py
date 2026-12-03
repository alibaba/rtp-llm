"""DeepSeek-V4.1 image preprocessing owned by the ViT backend.

The resize and grid formulas follow HF revision
2bc89ac599031fa673cab993f1df02fc4a98c673, inference/image_processor.py.
"""

import logging
import math
import time
from dataclasses import dataclass
from io import BytesIO
from urllib.parse import urlsplit

import numpy as np
import requests
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.mm_download_domains import check_download_urls
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.metrics import AccMetrics, GaugeMetrics
from rtp_llm.models_py.modules.dsv41.vision_preprocess_tables import resize_geometry
from rtp_llm.multimodal.mm_error_messages import MMErr, media_error_detail
from rtp_llm.multimodal.vit_metrics import (
    VIT_PHASE_METRICS,
    record_vit_preprocess_value,
    vit_http_phase_timer,
    vit_preprocess_timer,
)
from rtp_llm.telemetry import vit_media

register_heif_opener()
_METRIC_TAGS = {"model": "deepseek_v41", "mm_type": "image"}
_IMAGE_CONNECT_TIMEOUT_S = 3
_IMAGE_READ_TIMEOUT_S = 20
_IMAGE_DOWNLOAD_BUDGET_S = 30


def image_download_deadline(deadline: float | None = None) -> float:
    local_deadline = time.monotonic() + _IMAGE_DOWNLOAD_BUDGET_S
    return local_deadline if deadline is None else min(deadline, local_deadline)


def _image_download_chunks(response, deadline, cancellation_event):
    from rtp_llm.multimodal.multimodal_util import _check_download

    raw = getattr(response, "raw", None)
    read1 = getattr(raw, "read1", None)
    if callable(read1):
        while True:
            _check_download(deadline, cancellation_event)
            connection = getattr(raw, "connection", None)
            sock = getattr(connection, "sock", None)
            if sock is not None:
                sock.settimeout(
                    min(_IMAGE_READ_TIMEOUT_S, max(0.001, deadline - time.monotonic()))
                )
            # Do not wait for a full chunk on a slow-drip response.
            chunk = read1(64 * 1024, decode_content=True)
            if not chunk:
                break
            yield chunk
    else:
        yield from response.iter_content(chunk_size=1)


@vit_media.download
def load_image_source(
    url,
    download_headers="",
    max_file_size_kb=VitConfig.DEFAULT_MM_IMAGE_MAX_FILE_SIZE_KB,
    *,
    deadline=None,
    cancellation_event=None,
    media=None,
):
    """Load original bytes in the backend, retaining the V4.1 HTTP contract.

    HTTP inputs reuse cached source bytes by URL; on a miss, retries share
    one deadline. Local/data inputs use the standard loader. No image conversion
    occurs here; content inspection and ViT must consume the same source.
    """
    from rtp_llm.multimodal.multimodal_util import (
        _check_download,
        get_bytes_io_from_url,
        url_data_cache_,
    )

    deadline = image_download_deadline(deadline)
    if not url.startswith(("http://", "https://")):
        return get_bytes_io_from_url(
            url,
            download_headers,
            max_file_size_kb=max_file_size_kb,
            deadline=deadline,
            cancellation_event=cancellation_event,
        )
    check_download_urls((url,))

    from rtp_llm.multimodal.media_network import current_network, read_native_source

    max_bytes = max(0, max_file_size_kb or 0) * 1024
    network = current_network.get()
    if network is not None:
        return read_native_source(
            network,
            url,
            download_headers,
            max_bytes,
            deadline,
            cancellation_event,
            v41=True,
            media=media,
        )

    content, hit = url_data_cache_.get_or_load(
        url,
        download_headers,
        lambda: _download_image_source(
            url, download_headers, max_bytes, deadline, cancellation_event
        ),
        deadline,
        media=media,
    )
    if hit:
        try:
            _check_download(deadline, cancellation_event)
        except TimeoutError as error:
            raise FtRuntimeException(
                ExceptionType.MM_DOWNLOAD_FAILED,
                f"{MMErr.DL_TIMEOUT}: {media_error_detail(error)}",
            ) from error
        if max_bytes and content.getbuffer().nbytes > max_bytes:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, "Multimodal file size is too large"
            )
        vit_media.download_cache_hit()
    if VIT_PHASE_METRICS:
        record_vit_preprocess_value(
            AccMetrics.VIT_URL_SOURCE_QPS_METRIC,
            1,
            {"source": "cache" if hit else "load"},
        )
    return content


def _download_image_source(
    url, download_headers, max_bytes, deadline, cancellation_event
):
    from rtp_llm.multimodal.multimodal_util import (
        _check_download,
        _get_http_heads,
        _record_download_time,
        request_get,
    )

    for attempt in range(3):
        started = time.monotonic()
        status = None
        download_recorded = False
        try:
            _check_download(deadline, cancellation_event)
            with vit_http_phase_timer("headers"):
                reply = request_get(
                    url,
                    _get_http_heads(download_headers),
                    timeout=(_IMAGE_CONNECT_TIMEOUT_S, _IMAGE_READ_TIMEOUT_S),
                    deadline=deadline,
                    cancellation_event=cancellation_event,
                )
            with reply as response:
                status = response.status_code
                if status in (408, 429, 500, 502, 503, 504):
                    raise requests.ConnectionError("temporary image download failure")
                if status != 200:
                    raise ValueError("image download failed")
                content = BytesIO()
                with vit_http_phase_timer("body"):
                    for chunk in _image_download_chunks(
                        response, deadline, cancellation_event
                    ):
                        _check_download(deadline, cancellation_event)
                        if max_bytes and content.tell() + len(chunk) > max_bytes:
                            raise ValueError("Multimodal file size is too large")
                        content.write(chunk)
                    _check_download(deadline, cancellation_event)
                if VIT_PHASE_METRICS:
                    record_vit_preprocess_value(
                        GaugeMetrics.VIT_HTTP_BODY_BYTES_METRIC, content.tell()
                    )
                content.seek(0)
            return content
        except (
            requests.RequestException,
            ReadTimeoutError,
            ProtocolError,
            TimeoutError,
            ValueError,
        ) as error:
            # Network timing excludes retry backoff and is recorded exactly once.
            _record_download_time(started)
            download_recorded = True
            # Never log a signed URL, response body, or exception text.
            logging.warning(
                "V4.1 image download host=%s attempt=%d status=%s error_type=%s elapsed_ms=%.1f",
                urlsplit(url).hostname,
                attempt + 1,
                status,
                type(error).__name__,
                (time.monotonic() - started) * 1000,
            )
            transient = isinstance(
                error,
                (
                    requests.Timeout,
                    requests.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    ReadTimeoutError,
                    ProtocolError,
                    TimeoutError,
                ),
            )
            detail = (
                f"HTTP {status}"
                if status is not None and status != 200
                else media_error_detail(error)
            )
            if not transient:
                message = (
                    MMErr.FILE_TOO_LARGE
                    if isinstance(error, ValueError)
                    and str(error) == MMErr.FILE_TOO_LARGE
                    else f"{MMErr.DL_FAILED}: {detail}"
                )
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS, message
                ) from error
            remaining = deadline - time.monotonic()
            if attempt == 2 or remaining <= 0:
                raise FtRuntimeException(
                    ExceptionType.MM_DOWNLOAD_FAILED,
                    f"Temporary multimodal download failure: {detail}",
                ) from error
            delay = min(0.2 * 2**attempt, remaining)
            if VIT_PHASE_METRICS:
                record_vit_preprocess_value(
                    AccMetrics.VIT_HTTP_SOURCE_RETRY_QPS_METRIC, 1
                )
            with vit_http_phase_timer("backoff"):
                if cancellation_event is not None:
                    cancellation_event.wait(delay)
                else:
                    time.sleep(delay)
            # The next attempt checks cancellation/deadline inside the try, so
            # backoff deadline expiry keeps the same download error contract.
        finally:
            if not download_recorded:
                _record_download_time(started)


@dataclass(frozen=True)
class V41ImageProcessorConfig:
    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936

    @classmethod
    def from_model_config(cls, config):
        vision = config.vision
        return cls(
            vision_patch_size=vision["patch_size"],
            vision_downsample_ratio=vision["downsample_ratio"],
            vision_max_n_token=vision["max_image_tokens"],
            vision_min_pixels=vision["min_pixels"],
        )


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int):
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    ratio = height / width
    max_width = math.sqrt((max_n_token - 2) / ratio + 0.25) - 0.5
    max_height = max_width * ratio
    cell = patch_size * downsample_ratio
    if max_width < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_height < 1.0:
        return cell, (max_n_token - 3) * cell
    scale = min(
        math.floor(max_width) * cell / width, math.floor(max_height) * cell / height
    )
    return (
        math.floor(height * scale / patch_size) * patch_size,
        math.floor(width * scale / patch_size) * patch_size,
    )


def plan_image_grid(width: int, height: int, config: V41ImageProcessorConfig):
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("image width and height must be positive integers")
    patch = config.vision_patch_size
    if width * height < config.vision_min_pixels:
        ratio = (config.vision_min_pixels / (width * height)) ** 0.5
        width, height = int(width * ratio), int(height * ratio)
    best_width = math.ceil(width / patch) * patch
    best_height = math.ceil(height / patch) * patch
    llm_h, llm_w = llm_grid(
        best_height, best_width, patch, config.vision_downsample_ratio
    )
    if num_image_tokens(llm_h, llm_w) > config.vision_max_n_token:
        best_height, best_width = solve_resize_ratio(
            height,
            width,
            patch,
            config.vision_downsample_ratio,
            config.vision_max_n_token,
        )
        llm_h, llm_w = llm_grid(
            best_height, best_width, patch, config.vision_downsample_ratio
        )
    return llm_h, llm_w, best_height, best_width


def preprocess_image(
    image: Image.Image,
    config: V41ImageProcessorConfig,
    *,
    grid: tuple[int, int, int, int] | None = None,
):
    # Pillow decodes lazily; conversion must be inside the decode timer.
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, _METRIC_TAGS):
        image = image.convert("RGB")
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_RESIZE_RT_US_METRIC, _METRIC_TAGS):
        llm_h, llm_w, best_height, best_width = grid or plan_image_grid(
            *image.size, config
        )
        patch = config.vision_patch_size
        vit_h, vit_w = best_height // patch, best_width // patch
        resize_h, resize_w, top, left = resize_geometry(
            image.height, image.width, best_height, best_width
        )
        image = image.resize((resize_w, resize_h), Image.Resampling.BICUBIC)
        if image.size != (best_width, best_height):
            canvas = Image.new("RGB", (best_width, best_height), (127, 127, 127))
            canvas.paste(image, (left, top))
            image = canvas
    record_vit_preprocess_value(
        GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
        best_height * best_width,
        _METRIC_TAGS,
    )
    with vit_preprocess_timer(
        GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, _METRIC_TAGS
    ):
        values = (
            torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
        )
        values = ((values - 0.5) / 0.5).to(torch.bfloat16)
        patches = (
            values.reshape(3, vit_h, patch, vit_w, patch)
            .permute(1, 3, 0, 2, 4)
            .reshape(vit_h * vit_w, 3, patch, patch)
        )
    return patches, vit_h, vit_w, llm_h, llm_w


def _rgb_tensor(image: Image.Image) -> torch.Tensor:
    """Decode/convert on CPU and own the RGB bytes before closing the image."""
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, _METRIC_TAGS):
        return torch.from_numpy(
            np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        )


def _patch_rows_view(out, patches, patch_size):
    """4D patch view of a direct-write row slice (contiguous or K-pad strided)."""
    if out.is_contiguous():
        return out.view(patches, 3, patch_size, patch_size)
    inner = patch_size * patch_size
    return out.as_strided(
        (patches, 3, patch_size, patch_size),
        (out.stride(0), inner, patch_size, 1),
    )


def _preprocess_rgb_on_device(
    rgb, target_hw, patch_size, device, *, tables=None, out=None
):
    """Only the GPU-owning caller may enter this boundary; no D2H round trip.

    ``out`` may be a CUDA BF16 row slice of a packed patch buffer with exactly
    n_patches rows of 3 * patch_size**2 data columns: contiguous, or row-strided
    (stride (s, 1), s >= K) when the buffer carries K-pad zero tail columns.
    The direct-write preprocess entry fills it with the identical kernels
    (bit-exact); when that entry declines, the original allocation runs and
    copies into out.
    """
    from rtp_llm.models_py.modules.dsv41.vision_pinned_h2d import pinned_rgb_to_device
    from rtp_llm.models_py.modules.dsv41.vision_preprocess_triton import (
        is_supported_shape,
        preprocess_rgb_u8,
        preprocess_rgb_u8_into,
    )
    from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("V4.1 GPU preprocessing requires an explicit CUDA device")
    if not is_supported_shape(tuple(rgb.shape[:2]), target_hw, patch_size=patch_size):
        raise ValueError("unsupported shape for V4.1 GPU preprocessing")
    # Coordinate with any concurrent ViT graph capture. The low-level processor
    # is eager and performs both uint8 resize passes before BF16 patch folding.
    with torch.cuda.device(device), cuda_graph_gate.operation():
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("V4.1 GPU preprocessing cannot run inside CUDA capture")
        pixels = pinned_rgb_to_device(rgb, device)
        if out is not None:
            patches = target_hw[0] // patch_size * (target_hw[1] // patch_size)
            if preprocess_rgb_u8_into(
                pixels, target_hw, out, patch_size=patch_size, tables=tables
            ):
                return _patch_rows_view(out, patches, patch_size)
            fresh = preprocess_rgb_u8(
                pixels, target_hw, patch_size=patch_size, tables=tables
            )
            out.copy_(fresh.flatten(1))
            return _patch_rows_view(out, patches, patch_size)
        return preprocess_rgb_u8(
            pixels, target_hw, patch_size=patch_size, tables=tables
        )
