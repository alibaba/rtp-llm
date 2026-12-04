from __future__ import annotations

import base64
import concurrent.futures
import contextvars
import errno
import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from importlib import import_module
from io import BytesIO
from typing import Any, List, Optional

import requests
import torch
from urllib3.exceptions import ReadTimeoutError

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.mm_download_domains import (
    blocked_download_domains,
    check_download_urls,
    domain_checked_get,
)
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    MMPreprocessConfigPB,
    MultimodalInputsPB,
    MultimodalOutputPB,
)
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal.mm_error_messages import (
    MMErr,
    media_error_detail,
    media_http_error_type,
    raise_mm,
)
from rtp_llm.multimodal.url_cache import URLDataCache
from rtp_llm.multimodal.vit_metrics import (
    VIT_PHASE_METRICS,
    record_vit_preprocess_value,
    vit_http_phase_timer,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.telemetry import vit_media
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate
from rtp_llm.utils.grpc_util import trans_from_tensor, trans_tensor
from rtp_llm.utils.lru_dict import LruDict

download_executor = concurrent.futures.ThreadPoolExecutor()

logger = logging.getLogger(__name__)


class _DownloadTiming:
    """Mutable timing carrier used while one preprocess call is running."""

    __slots__ = ("elapsed_ms",)

    def __init__(self):
        self.elapsed_ms = 0.0


_download_timing: contextvars.ContextVar[Optional[_DownloadTiming]] = (
    contextvars.ContextVar("multimodal_download_timing", default=None)
)


@contextmanager
def collect_download_timing():
    """Collect media-loading time for the enclosing preprocess call.

    The timer is context-local so concurrent preprocess calls cannot add their
    download durations to one another. A cache hit does not enter the timed
    load section and therefore contributes zero download time.
    """
    timing = _DownloadTiming()
    token = _download_timing.set(timing)
    try:
        yield timing
    finally:
        _download_timing.reset(token)


def _record_download_time(start_time: float) -> None:
    timing = _download_timing.get()
    if timing is not None:
        timing.elapsed_ms += max(0.0, time.monotonic() - start_time) * 1000.0


REQUEST_GET = None
CONNECT_TIMEOUT_RETRIES = 2


def configure_oss_internal_endpoint_rewrite(enabled: bool) -> None:
    """Apply the download policy before starting work in this process."""
    try:
        from internal_source.rtp_llm.utils import ssrf_check
    except ImportError:
        return

    configure = getattr(ssrf_check, "configure_oss_internal_endpoint_rewrite", None)
    if configure is not None:
        configure(enabled)
    elif not enabled:
        raise RuntimeError(
            "Disabling OSS endpoint rewrite requires the matching internal download implementation"
        )


def _default_request_get(url, headers, timeout=10):
    return domain_checked_get(url, stream=True, headers=headers, timeout=timeout)


def _check_download(deadline, cancellation_event):
    if cancellation_event is not None and cancellation_event.is_set():
        raise concurrent.futures.CancelledError("Media download cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Media download deadline expired")


def _load_request_get():
    proxy_module = "internal_source.rtp_llm.utils.download_proxy"
    try:
        proxy = import_module(proxy_module)
    except ModuleNotFoundError as error:
        if not error.name or not (
            error.name == proxy_module or proxy_module.startswith(error.name + ".")
        ):
            raise
    else:
        getter = getattr(proxy, "safe_proxy_request_get", None)
        if getter is not None:
            return getter

    ssrf_module = "internal_source.rtp_llm.utils.ssrf_check"
    try:
        ssrf_check = import_module(ssrf_module)
    except ModuleNotFoundError as error:
        if not error.name or not (
            error.name == ssrf_module or ssrf_module.startswith(error.name + ".")
        ):
            raise
        return _default_request_get

    def internal_request_get(url, headers, timeout=10):
        if not blocked_download_domains():
            return ssrf_check.safe_request_get(url, headers, timeout=timeout)

        # The legacy loader rewrites the first URL and validates it before
        # calling Requests. Keep those steps and check each redirect in send().
        # Newer internal policy also owns proxy routing and needs its own API.
        rewrite_url = getattr(ssrf_check, "rewrite_oss_url", None)
        validate_url = getattr(ssrf_check, "check_ssrf", None)
        if (
            hasattr(ssrf_check, "INTRANET_CIDRS")
            or not callable(rewrite_url)
            or not callable(validate_url)
        ):
            raise_mm(
                "The internal downloader cannot enforce MM_DOWNLOAD_DOMAIN_DENYLIST on redirects",
                ExceptionType.MM_WRONG_FORMAT_ERROR,
            )

        check_download_urls((url,))
        return domain_checked_get(
            rewrite_url(url),
            validate_url=validate_url,
            stream=True,
            headers=headers,
            timeout=timeout,
        )

    return internal_request_get


def request_get(url, headers, timeout=None, *, deadline=None, cancellation_event=None):
    global REQUEST_GET
    if REQUEST_GET is None:
        REQUEST_GET = _load_request_get()

    import requests

    for retry_count in range(CONNECT_TIMEOUT_RETRIES + 1):
        _check_download(deadline, cancellation_event)
        try:
            if deadline is not None:
                # Recompute before every connect retry, not just the initial GET.
                remaining = max(0.001, deadline - time.monotonic())
                if isinstance(timeout, tuple):
                    connect, read = timeout
                    attempt_timeout = (min(connect, remaining), min(read, remaining))
                else:
                    attempt_timeout = min(10 if timeout is None else timeout, remaining)
                return REQUEST_GET(url, headers, timeout=attempt_timeout)
            if timeout is not None:
                return REQUEST_GET(url, headers, timeout=timeout)
            return REQUEST_GET(url, headers)
        except requests.exceptions.ConnectTimeout:
            if retry_count == CONNECT_TIMEOUT_RETRIES:
                raise
            if VIT_PHASE_METRICS:
                record_vit_preprocess_value(
                    AccMetrics.VIT_HTTP_CONNECT_RETRY_QPS_METRIC, 1
                )
            logger.warning(
                "multimodal download connect timeout; retrying request (%d/%d)",
                retry_count + 1,
                CONNECT_TIMEOUT_RETRIES,
            )


def _get_http_heads(download_headers: str = ""):
    """Get HTTP headers from download_headers string.

    Args:
        download_headers: JSON string containing HTTP headers. If empty, returns default headers.
    """
    if download_headers != "":
        return json.loads(download_headers)
    else:
        return {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
        }


def get_base64_prefix(s):
    match = re.match(r"^data:[^,]*;base64,", s)
    if not match:
        return 0
    return match.end()


def _decode_base64_url(url: str) -> bytes:
    try:
        return base64.b64decode(url[get_base64_prefix(url) :])
    except ValueError as error:
        raise FtRuntimeException(
            ExceptionType.MM_WRONG_FORMAT_ERROR,
            f"Invalid Base64 data: {media_error_detail(error)}",
        ) from error


FRAMES_PACK_URL_PREFIX = "frames-pack:base64,"


def is_frames_pack_url(url: str) -> bool:
    return isinstance(url, str) and url.startswith(FRAMES_PACK_URL_PREFIX)


def encode_frames_pack_url(
    frames_jpeg_bytes: list, sampled_fps: float = 0.0, extras: Optional[dict] = None
) -> str:
    """Pack a list of raw JPEG byte payloads into a ``frames-pack:base64,...`` URL.

    The output URL stays inside ``MultimodalInput.url`` (a single string) so the
    proto wire stays unchanged. Each frame is inlined as
    ``data:image/jpeg;base64,...`` inside a JSON envelope so callers can also
    parse the body opaquely if needed.

    The packed format intentionally uses a custom URI scheme rather than
    ``data:application/json;base64,...`` so the open-source ``load_video``
    path (which feeds the URL to decord) never accidentally tries to decode
    a JSON blob as MPEG.
    """
    frames_data_urls = [
        "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")
        for b in frames_jpeg_bytes
    ]
    envelope = {
        "version": 1,
        "sampled_fps": float(sampled_fps),
        "frames": frames_data_urls,
    }
    if extras:
        envelope.update(extras)
    payload = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    return FRAMES_PACK_URL_PREFIX + base64.b64encode(payload).decode("ascii")


def parse_frames_pack_url(url: str):
    """Decode a ``frames-pack:base64,...`` URL into a list of PIL Images + metadata.

    Returns ``(images, envelope)`` where ``images`` is a ``List[PIL.Image.Image]``
    and ``envelope`` is the JSON dict (so callers can read ``sampled_fps`` etc.).

    Raises ``ValueError`` if the URL doesn't have the expected prefix or the
    payload is malformed. This is a pure helper — does NOT touch network or
    filesystem.
    """
    if not is_frames_pack_url(url):
        raise ValueError(f"not a frames-pack url: {url[:64]!r}...")
    body = url[len(FRAMES_PACK_URL_PREFIX) :]
    try:
        envelope_bytes = base64.b64decode(body)
        envelope = json.loads(envelope_bytes.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"frames-pack envelope decode failed: {e}") from e
    frames = envelope.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames-pack envelope missing non-empty 'frames' list")
    from PIL import Image  # local import keeps top-level deps unchanged

    images = []
    for i, frame_url in enumerate(frames):
        if not isinstance(frame_url, str):
            raise ValueError(f"frames-pack frame[{i}] is not a string")
        prefix_len = get_base64_prefix(frame_url)
        if prefix_len == 0:
            raise ValueError(
                f"frames-pack frame[{i}] missing 'data:image/jpeg;base64,' prefix"
            )
        try:
            raw = base64.b64decode(frame_url[prefix_len:])
            images.append(Image.open(BytesIO(raw)).convert("RGB"))
        except Exception as e:
            raise ValueError(f"frames-pack frame[{i}] decode failed: {e}") from e
    return images, envelope


class IgraphItemKeyCountMismatchError(Exception):

    def __init__(self, requested_count: int, received_count: int, message: str = None):
        self.requested_count = requested_count
        self.received_count = received_count
        super().__init__(
            message
            or f"item number from igraph response ({received_count}) diff with keys number from request({requested_count})"
        )


def retry_on_assertion_error(retries: int = 3):
    def decorator(func):
        def wrapper(*args, **kwargs):
            for attempt in range(1, retries + 1):
                try:
                    return func(*args, **kwargs)
                except (
                    AssertionError,
                    ValueError,
                    IgraphItemKeyCountMismatchError,
                ) as e:
                    logger.warning(
                        f"[retry_on_assertion_error] AssertionError on attempt {attempt}: {str(e)}"
                    )
                    if attempt == retries:
                        logger.error(
                            "[retry_on_assertion_error] Max retries reached, re-raising."
                        )
                        raise

        return wrapper

    return decorator


@vit_media.download
def get_json_result_from_url(url: str, download_headers: str = ""):
    """Get JSON result from URL.

    Args:
        url: URL to fetch from.
        download_headers: JSON string containing HTTP headers. If empty, uses default headers.
    """
    headers = _get_http_heads(download_headers)
    load_start = time.monotonic()
    try:
        if url.startswith("http") or url.startswith("https"):
            response = domain_checked_get(url, stream=True, headers=headers, timeout=10)
            if response.status_code == 200:
                res = response.content.decode("utf-8")
            else:
                raise_mm(
                    f"{MMErr.DL_FAILED}: HTTP {response.status_code}",
                    ExceptionType.MM_DOWNLOAD_FAILED,
                )
        elif get_base64_prefix(url) > 0:
            bytes_data = _decode_base64_url(url)
            res = bytes_data.decode("utf-8")
        else:
            # treat url as local path
            with open(url, "r", encoding="utf-8") as fh:
                buf = fh.read()
            res = buf
    except FtRuntimeException:
        raise
    except Exception as e:
        raise FtRuntimeException(
            ExceptionType.MM_DOWNLOAD_FAILED,
            f"{MMErr.DL_FAILED}: {media_error_detail(e)}",
        ) from e
    finally:
        _record_download_time(load_start)
    return res


def _validate_file_size(
    url: str, size_bytes: int, max_file_size_kb: Optional[int]
) -> None:
    if max_file_size_kb is None or max_file_size_kb <= 0:
        return
    if size_bytes > max_file_size_kb * 1024:
        code = (
            ExceptionType.INVALID_PARAMS
            if url.startswith(("http://", "https://"))
            else ExceptionType.MM_WRONG_FORMAT_ERROR
        )
        raise_mm(MMErr.FILE_TOO_LARGE, code)


def _download_http_content(
    url: str,
    headers: dict,
    max_file_size_kb: Optional[int],
    *,
    deadline=None,
    cancellation_event=None,
) -> BytesIO:
    import requests
    from urllib3.exceptions import ReadTimeoutError

    response = None
    try:
        with vit_http_phase_timer("headers"):
            if deadline is None and cancellation_event is None:
                response = request_get(url, headers)
            else:
                response = request_get(
                    url,
                    headers,
                    deadline=deadline,
                    cancellation_event=cancellation_event,
                )
        if response.status_code != 200:
            raise_mm(
                f"{MMErr.DL_FAILED}: HTTP {response.status_code}",
                media_http_error_type(response.status_code),
            )

        if max_file_size_kb is not None and max_file_size_kb > 0:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    content_length_bytes = int(content_length)
                except (TypeError, ValueError):
                    content_length_bytes = None
                if content_length_bytes is not None and content_length_bytes >= 0:
                    _validate_file_size(url, content_length_bytes, max_file_size_kb)

        content = BytesIO()
        downloaded_bytes = 0
        with vit_http_phase_timer("body"):
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                _check_download(deadline, cancellation_event)
                if not chunk:
                    continue
                downloaded_bytes += len(chunk)
                _validate_file_size(url, downloaded_bytes, max_file_size_kb)
                content.write(chunk)
            _check_download(deadline, cancellation_event)
        if VIT_PHASE_METRICS:
            record_vit_preprocess_value(
                GaugeMetrics.VIT_HTTP_BODY_BYTES_METRIC, downloaded_bytes
            )
        content.seek(0)
        return content
    except FtRuntimeException:
        raise
    except concurrent.futures.CancelledError:
        raise
    except (requests.exceptions.Timeout, TimeoutError) as error:
        raise_mm(
            f"{MMErr.DL_TIMEOUT}: {media_error_detail(error)}",
            ExceptionType.MM_DOWNLOAD_FAILED,
        )
    except requests.exceptions.ConnectionError as error:
        # Response.iter_content wraps urllib3 read timeout in ConnectionError.
        if error.args and isinstance(error.args[0], ReadTimeoutError):
            raise_mm(
                f"{MMErr.DL_TIMEOUT}: {media_error_detail(error)}",
                ExceptionType.MM_DOWNLOAD_FAILED,
            )
        raise_mm(
            f"{MMErr.DL_FAILED}: {media_error_detail(error)}",
            ExceptionType.MM_DOWNLOAD_FAILED,
        )
    except (
        requests.exceptions.InvalidURL,
        requests.exceptions.MissingSchema,
        requests.exceptions.InvalidSchema,
        requests.exceptions.URLRequired,
        requests.exceptions.TooManyRedirects,
    ) as error:
        raise_mm(
            f"{MMErr.URL_INVALID} ({media_error_detail(error)})",
            ExceptionType.MM_WRONG_FORMAT_ERROR,
        )
    except Exception as error:
        logger.exception("failed to download multimodal content")
        raise_mm(
            f"{MMErr.DL_FAILED}: {media_error_detail(error)}",
            ExceptionType.MM_DOWNLOAD_FAILED,
        )
    finally:
        if response is not None:
            response.close()


def get_bytes_io_from_url(
    url: str,
    download_headers: str = "",
    max_file_size_kb: Optional[int] = VitConfig.DEFAULT_MM_IMAGE_MAX_FILE_SIZE_KB,
    *,
    deadline=None,
    cancellation_event=None,
    media=None,
):
    """Get BytesIO from URL.

    Args:
        url: URL to fetch from.
        download_headers: JSON string containing HTTP headers. If empty, uses default headers.
        max_file_size_kb: Maximum file size in KB. Content-Length is checked when
            available, and the limit is also enforced while streaming the body.
    """

    from rtp_llm.multimodal.media_network import prepared_url_bytes

    supplied = prepared_url_bytes.get()
    if supplied is not None and url in supplied:
        _check_download(deadline, cancellation_event)
        check_download_urls((url,))
        data = supplied[url]
        _validate_file_size(url, len(data), max_file_size_kb)
        return BytesIO(data)
    return _load_url_source(
        url, download_headers, max_file_size_kb, deadline, cancellation_event, media
    )


@vit_media.download
def _load_url_source(
    url, download_headers, max_file_size_kb, deadline, cancellation_event, media=None
):
    from rtp_llm.multimodal.media_network import (
        current_network,
        needs_python_http_policy,
        read_native_source,
    )

    _check_download(deadline, cancellation_event)
    check_download_urls((url,))
    network = current_network.get()
    if (
        network is not None
        and url.startswith(("http://", "https://"))
        and not needs_python_http_policy(url)
    ):
        return read_native_source(
            network,
            url,
            download_headers,
            max(0, max_file_size_kb or 0) * 1024,
            deadline,
            cancellation_event,
            v41=False,
            media=media,
        )

    def load():
        headers = _get_http_heads(download_headers)
        load_start = time.monotonic()
        try:
            if url.startswith("http") or url.startswith("https"):
                if deadline is None and cancellation_event is None:
                    res = _download_http_content(url, headers, max_file_size_kb)
                else:
                    res = _download_http_content(
                        url,
                        headers,
                        max_file_size_kb,
                        deadline=deadline,
                        cancellation_event=cancellation_event,
                    )
            elif url.startswith("oss"):
                from rtp_llm.utils.oss_util import get_bytes_io_from_oss_path

                res = get_bytes_io_from_oss_path(url)
            elif get_base64_prefix(url) > 0:
                res = BytesIO(_decode_base64_url(url))
            elif url.startswith("data:"):
                raise_mm(MMErr.URL_INVALID)
            else:
                # Local paths are valid inputs. Missing or invalid paths are
                # request errors; unrelated filesystem failures remain internal.
                try:
                    with open(url, "rb") as fh:
                        res = BytesIO(fh.read())
                except ValueError:
                    raise_mm(MMErr.URL_INVALID)
                except OSError as error:
                    if error.errno not in (
                        errno.ENOENT,
                        errno.ENOTDIR,
                        errno.EISDIR,
                        errno.ENAMETOOLONG,
                    ):
                        raise
                    raise_mm(
                        f"{MMErr.DL_FAILED}: {media_error_detail(error)}",
                        ExceptionType.INVALID_PARAMS,
                    )
            _check_download(deadline, cancellation_event)
            _validate_file_size(url, res.getbuffer().nbytes, max_file_size_kb)
        except (FtRuntimeException, concurrent.futures.CancelledError, TimeoutError):
            raise
        except Exception as error:
            logger.exception("failed to load multimodal content")
            raise_mm(
                f"{MMErr.DL_FAILED}: {media_error_detail(error)}",
                ExceptionType.MM_DOWNLOAD_FAILED,
            )
        finally:
            _record_download_time(load_start)
        return res

    source, hit = url_data_cache_.get_or_load(
        url,
        download_headers,
        load,
        deadline,
        media=media,
    )
    if hit:
        _check_download(deadline, cancellation_event)
        _validate_file_size(url, source.getbuffer().nbytes, max_file_size_kb)
        vit_media.download_cache_hit()
    if VIT_PHASE_METRICS:
        record_vit_preprocess_value(
            AccMetrics.VIT_URL_SOURCE_QPS_METRIC,
            1,
            {"source": "cache" if hit else "load"},
        )
    return source


class MMDataCache(object):
    def __init__(self, cache_size: int = 10):
        self.mm_data_cache: Optional[LruDict] = None
        self.cache_lock = threading.Lock()
        if cache_size > 0:
            self.mm_data_cache = LruDict(cache_size)

    def check_cache(self, url: str):
        with self.cache_lock:
            if self.mm_data_cache == None:
                return None
            if url in self.mm_data_cache:
                return self.mm_data_cache[url]
            else:
                return None

    def insert_cache(self, url: str, data):
        with self.cache_lock:
            if self.mm_data_cache == None:
                return
            self.mm_data_cache[url] = data

    def resize_cache(self, cache_size: int):
        with self.cache_lock:
            if cache_size <= 0:
                self.mm_data_cache = None
                return
            if self.mm_data_cache is None:
                self.mm_data_cache = LruDict(cache_size)
            else:
                self.mm_data_cache.set_size(cache_size)


# Global cache instance for VIT embeddings
vit_emb_cache_ = MMDataCache(cache_size=10)
url_data_cache_ = URLDataCache(cache_size=10)


def trans_config(mm_process_config_pb: MMPreprocessConfigPB):
    return MMPreprocessConfig(
        width=mm_process_config_pb.width,
        height=mm_process_config_pb.height,
        min_pixels=mm_process_config_pb.min_pixels,
        max_pixels=mm_process_config_pb.max_pixels,
        fps=mm_process_config_pb.fps,
        min_frames=mm_process_config_pb.min_frames,
        max_frames=mm_process_config_pb.max_frames,
        crop_positions=list(mm_process_config_pb.crop_positions),
        mm_timeout_ms=mm_process_config_pb.mm_timeout_ms,
        max_long_side_pixel=(
            mm_process_config_pb.max_long_side_pixel
            if mm_process_config_pb.max_long_side_pixel > 0
            else -1
        ),
    )


def trans_mm_input(multimodal_inputs):
    # vit sep
    if isinstance(multimodal_inputs, MultimodalInputsPB):
        return [
            MultimodalInput(
                mm_input.multimodal_url,
                MMUrlType(mm_input.multimodal_type),
                trans_tensor(mm_input.multimodal_tensor),
                trans_config(mm_input.mm_preprocess_config),
            )
            for mm_input in multimodal_inputs.multimodal_inputs
        ]
    # not sep
    elif isinstance(multimodal_inputs, list):
        return [
            MultimodalInput(
                mm_input.url,
                MMUrlType(mm_input.mm_type),
                mm_input.tensor,
                mm_input.mm_preprocess_config,
            )
            for mm_input in multimodal_inputs
        ]
    else:
        raise ValueError(
            f"Unsupported multimodal input type: {type(multimodal_inputs)}"
        )


def maybe_tensor_to_list(tensor: Any, ndim_threshold: int = 2) -> Any:
    """Split a stacked tensor into a per-image list, or wrap a single tensor.

    `ndim_threshold` is a number-of-dimensions threshold (NOT a dim to operate
    on): a tensor with more than `ndim_threshold` dims is treated as stacked and
    split along its leading dim; otherwise it is wrapped in a single-element list.
    Non-tensor input is returned unchanged (hence the `Any` return type); None
    becomes [].
    """
    if tensor is None:
        return []
    if not isinstance(tensor, torch.Tensor):
        return tensor
    if len(tensor.shape) > ndim_threshold:
        return list(tensor)
    return [tensor]


@cuda_graph_gate.operation()
def build_multimodal_output_pb(
    embeddings: Optional[List[torch.Tensor]],
    position_ids: Optional[List[torch.Tensor]],
    extra_input: Optional[List[torch.Tensor]],
    feature_hashes: Optional[List[torch.Tensor]] = None,
) -> MultimodalOutputPB:
    """Serialize embedding tensors into a MultimodalOutputPB."""
    embeddings = embeddings or []
    position_ids = position_ids or []
    extra_input = extra_input or []
    if not embeddings:
        return MultimodalOutputPB()
    output_pb = MultimodalOutputPB(
        multimodal_embedding=trans_from_tensor(torch.concat(embeddings)),
        split_size=[e.shape[0] for e in embeddings],
    )
    add_multimodal_feature_hashes(output_pb, embeddings, feature_hashes)
    if position_ids:
        output_pb.multimodal_pos_id.CopyFrom(
            trans_from_tensor(torch.concat(position_ids))
        )
    for extra in extra_input:
        output_pb.multimodal_extra_input.append(trans_from_tensor(extra))
    return output_pb


def add_multimodal_feature_hashes(output_pb, embeddings, feature_hashes):
    if feature_hashes is None:
        return
    if len(feature_hashes) != len(embeddings) or any(
        h.device.type != "cpu"
        or h.dtype != torch.int32
        or h.ndim != 1
        or h.numel() != e.shape[0]
        for e, h in zip(embeddings, feature_hashes)
    ):
        raise ValueError("invalid multimodal feature hashes")
    if feature_hashes:
        output_pb.multimodal_feature_hash.CopyFrom(
            trans_from_tensor(torch.cat(feature_hashes))
        )
