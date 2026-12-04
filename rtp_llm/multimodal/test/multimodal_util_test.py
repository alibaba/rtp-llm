import base64
import errno
import io
import logging
import multiprocessing
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from PIL import Image
from urllib3.exceptions import ReadTimeoutError

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MMPreprocessConfigPB
from rtp_llm.multimodal.media_network import bind_url_sources
from rtp_llm.multimodal.mm_error_messages import MMErr, format_mm_rpc_error
from rtp_llm.multimodal.multimodal_util import (
    collect_download_timing,
    get_bytes_io_from_url,
    request_get,
    trans_config,
    url_data_cache_,
)


class _FakeResponse:
    def __init__(self, *, status_code=200, headers=None, content=b"payload"):
        self.status_code = status_code
        self.headers = headers or {}
        self._content = content
        self.content_accessed = False
        self.closed = False

    @property
    def content(self):
        self.content_accessed = True
        return self._content

    def iter_content(self, chunk_size):
        self.content_accessed = True
        for offset in range(0, len(self._content), chunk_size):
            yield self._content[offset : offset + chunk_size]

    def close(self):
        self.closed = True


class TestMultiModalUtil(unittest.TestCase):
    def assert_mm_error(self, exception_type, message, callable_):
        with self.assertRaises(FtRuntimeException) as context:
            callable_()
        self.assertEqual(context.exception.exception_type, exception_type)
        self.assertEqual(context.exception.message, message)

    def test_format_mm_rpc_error(self):
        error = FtRuntimeException(ExceptionType.MM_WRONG_FORMAT_ERROR, "invalid image")
        self.assertEqual(
            format_mm_rpc_error(error), "[MM_WRONG_FORMAT_ERROR] invalid image"
        )

    def test_base64_padding_error_survives_preprocess_process_boundary(self):
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            failed = pool.submit(get_bytes_io_from_url, "data:image/png;base64,YQ")
            with self.assertRaises(FtRuntimeException) as raised:
                failed.result(timeout=60)
        self.assertEqual(
            format_mm_rpc_error(raised.exception),
            "[MM_WRONG_FORMAT_ERROR] Invalid Base64 data: Incorrect padding",
        )

    def test_get_bytes(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp_file:
            temp_path = tmp_file.name

            image = Image.new("RGB", (200, 200), "white")
            image.save(temp_path, format="PNG")

            self.assertTrue(
                Image.open(get_bytes_io_from_url(temp_path)).size == image.size
            )

    def test_trans_config_preserves_fps_and_long_side_limit(self):
        config = trans_config(MMPreprocessConfigPB(fps=2, max_long_side_pixel=1008))

        self.assertEqual(config.fps, 2)
        self.assertEqual(config.max_long_side_pixel, 1008)

    def test_base64(self):
        buffer = io.BytesIO()

        image = Image.new("RGB", (200, 200), "white")
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        base64_str = "data:image/png;base64," + base64.b64encode(image_bytes).decode(
            "utf-8"
        )

        self.assertTrue(
            Image.open(get_bytes_io_from_url(base64_str)).size == image.size
        )

    def test_http_checks_content_length_before_body(self):
        response = _FakeResponse(headers={"Content-Length": str(2 * 1024)})
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.INVALID_PARAMS,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(
                    "https://example.com/too-large", max_file_size_kb=1
                ),
            )
        self.assertFalse(response.content_accessed)
        self.assertTrue(response.closed)

    def test_cached_source_size_limit_matches_download(self):
        for url, expected in (
            ("https://example.com/large", ExceptionType.INVALID_PARAMS),
            ("data:image/png;base64,YQ==", ExceptionType.MM_WRONG_FORMAT_ERROR),
        ):
            with self.subTest(url=url), patch.object(
                url_data_cache_,
                "get_or_load",
                return_value=(io.BytesIO(b"x" * 2048), True),
            ):
                self.assert_mm_error(
                    expected,
                    MMErr.FILE_TOO_LARGE,
                    lambda: get_bytes_io_from_url(url, max_file_size_kb=1),
                )

    def test_prepared_http_source_obeys_size_limit(self):
        url = "https://example.com/prefetched"
        data = b"x" * 2048
        with bind_url_sources([Mock(url=url)], [data]):
            self.assertEqual(
                get_bytes_io_from_url(url, max_file_size_kb=2).read(), data
            )
            self.assert_mm_error(
                ExceptionType.INVALID_PARAMS,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(url, max_file_size_kb=1),
            )

    def test_http_checks_streamed_body_size(self):
        response = _FakeResponse(
            headers={"Content-Length": "1"},
            content=b"x" * (2 * 1024),
        )
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.INVALID_PARAMS,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(
                    "https://example.com/incorrect-content-length",
                    max_file_size_kb=1,
                ),
            )
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_allows_missing_content_length(self):
        response = _FakeResponse()
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/no-content-length", max_file_size_kb=1
            )
        self.assertEqual(result.read(), b"payload")
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_checks_streamed_body_without_content_length(self):
        response = _FakeResponse(content=b"x" * (2 * 1024))
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.INVALID_PARAMS,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(
                    "https://example.com/chunked-too-large", max_file_size_kb=1
                ),
            )
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_allows_invalid_content_length(self):
        response = _FakeResponse(
            headers={"Content-Length": "invalid"}, content=b"payload"
        )
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/invalid-content-length", max_file_size_kb=1
            )
        self.assertEqual(result.read(), b"payload")
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_non_positive_limit_disables_size_check(self):
        response = _FakeResponse(content=b"x" * (2 * 1024))
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/no-size-limit", max_file_size_kb=0
            )
        self.assertEqual(result.read(), b"x" * (2 * 1024))
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_success(self):
        response = _FakeResponse(headers={"Content-Length": "7"}, content=b"payload")
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/success", max_file_size_kb=1
            )
        self.assertEqual(result.read(), b"payload")
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_cache_returns_independent_streams(self):
        response = _FakeResponse(content=b"payload")
        url = "https://example.com/cache-isolation"
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            first = get_bytes_io_from_url(url, max_file_size_kb=1)
        first.read(1)
        second = get_bytes_io_from_url(url, max_file_size_kb=1)

        self.assertIsNot(first, second)
        self.assertEqual(second.read(), b"payload")
        self.assertEqual(first.tell(), 1)
        self.assertTrue(response.closed)

    def test_request_get_retries_connect_timeout_twice(self):
        response = _FakeResponse()
        request_impl = Mock(
            side_effect=[
                requests.exceptions.ConnectTimeout(),
                requests.exceptions.ConnectTimeout(),
                response,
            ]
        )
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            self.assertIs(request_get("https://example.com/image", {}), response)

        self.assertEqual(request_impl.call_count, 3)

    def test_request_get_stops_after_two_connect_timeout_retries(self):
        request_impl = Mock(side_effect=requests.exceptions.ConnectTimeout())
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            with self.assertRaises(requests.exceptions.ConnectTimeout):
                request_get("https://example.com/image", {})

        self.assertEqual(request_impl.call_count, 3)

    def test_request_get_does_not_retry_read_timeout(self):
        request_impl = Mock(side_effect=requests.exceptions.ReadTimeout())
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            with self.assertRaises(requests.exceptions.ReadTimeout):
                request_get("https://example.com/image", {})

        self.assertEqual(request_impl.call_count, 1)

    def test_ssrf_client_error_is_preserved_without_retry(self):
        error = FtRuntimeException(
            ExceptionType.MM_WRONG_FORMAT_ERROR, "url ssrf check failed"
        )
        with patch(
            "rtp_llm.multimodal.multimodal_util.REQUEST_GET", side_effect=error
        ) as get:
            with self.assertRaises(FtRuntimeException) as raised:
                get_bytes_io_from_url("http://10.0.0.1/ssrf-blocked-image")
        self.assertIs(raised.exception, error)
        get.assert_called_once()

    def test_http_timeout(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.Timeout,
        ):
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                f"{MMErr.DL_TIMEOUT}: Timeout",
                lambda: get_bytes_io_from_url("https://example.com/timeout"),
            )

    def test_http_stream_read_timeout(self):
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Length"] = "7"
        response.raw = Mock()
        response.raw.stream.side_effect = ReadTimeoutError(
            None, "https://example.com/stream-timeout", "Read timed out."
        )

        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ) as request_impl:
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                MMErr.DL_TIMEOUT,
                lambda: get_bytes_io_from_url("https://example.com/stream-timeout"),
            )

        request_impl.assert_called_once()
        response.raw.close.assert_called_once()

    def test_http_invalid_url(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.exceptions.InvalidURL,
        ):
            self.assert_mm_error(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                f"{MMErr.URL_INVALID} (InvalidURL)",
                lambda: get_bytes_io_from_url("https://example.com/invalid-url"),
            )

    def test_http_connection_error(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.ConnectionError,
        ):
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                f"{MMErr.DL_FAILED}: ConnectionError",
                lambda: get_bytes_io_from_url("https://example.com/image"),
            )

    def test_http_stream_read_timeout(self):
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Length"] = "7"
        response.raw = Mock()
        response.raw.stream.side_effect = ReadTimeoutError(
            None, "https://example.com/stream-timeout", "Read timed out."
        )

        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ) as request_impl:
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                f"{MMErr.DL_TIMEOUT}: ReadTimeoutError",
                lambda: get_bytes_io_from_url("https://example.com/stream-timeout"),
            )

        request_impl.assert_called_once()
        response.raw.close.assert_called_once()

    def test_http_redirect_limit_is_a_url_error(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.exceptions.TooManyRedirects(),
        ):
            self.assert_mm_error(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                f"{MMErr.URL_INVALID} (TooManyRedirects)",
                lambda: get_bytes_io_from_url("https://example.invalid/redirect-loop"),
            )

    def test_http_failure_status(self):
        for status in (400, 403, 404, 410, 408, 429, 500, 501, 502, 503, 504, 507):
            with self.subTest(status=status):
                response = _FakeResponse(status_code=status)
                with patch(
                    "rtp_llm.multimodal.multimodal_util.request_get",
                    return_value=response,
                ):
                    expected = (
                        ExceptionType.INVALID_PARAMS
                        if status in (400, 403, 404, 410, 501, 507)
                        else ExceptionType.MM_DOWNLOAD_FAILED
                    )
                    self.assert_mm_error(
                        expected,
                        f"{MMErr.DL_FAILED}: HTTP {status}",
                        lambda: get_bytes_io_from_url(
                            f"https://example.com/error-{status}"
                        ),
                    )
                self.assertFalse(response.content_accessed)
                self.assertTrue(response.closed)

    def test_missing_or_unreadable_local_media(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.jpg")
            with self.assertRaises(FtRuntimeException) as raised:
                get_bytes_io_from_url(missing)
            self.assertEqual(
                raised.exception.exception_type, ExceptionType.INVALID_PARAMS
            )
            self.assertNotIn(directory, raised.exception.message)
            with patch("builtins.open", side_effect=OSError(errno.EIO, "disk failure")):
                with self.assertRaises(FtRuntimeException) as failed:
                    get_bytes_io_from_url(missing)
            self.assertEqual(
                failed.exception.exception_type, ExceptionType.MM_DOWNLOAD_FAILED
            )

    def test_invalid_data_uri(self):
        self.assert_mm_error(
            ExceptionType.MM_WRONG_FORMAT_ERROR,
            MMErr.URL_INVALID,
            lambda: get_bytes_io_from_url("data:image/png,plain-text"),
        )

    def test_download_timing_excludes_cache_hits(self):
        """The preprocess timing context records misses and leaves hits at zero."""

        def slow_download(*args):
            time.sleep(0.01)
            return io.BytesIO(b"payload")

        with patch.object(
            url_data_cache_, "check_cache", return_value=None
        ), patch.object(url_data_cache_, "insert_cache"), patch(
            "rtp_llm.multimodal.multimodal_util._download_http_content",
            side_effect=slow_download,
        ):
            with collect_download_timing() as timing:
                get_bytes_io_from_url("https://example.com/timing")
        self.assertGreaterEqual(timing.elapsed_ms, 5.0)

        with patch.object(
            url_data_cache_, "check_cache", return_value=io.BytesIO(b"payload")
        ):
            with collect_download_timing() as cache_timing:
                get_bytes_io_from_url("https://example.com/cached")
        self.assertEqual(cache_timing.elapsed_ms, 0.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
