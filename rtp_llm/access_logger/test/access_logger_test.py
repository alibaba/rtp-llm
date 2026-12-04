import asyncio
import json
import logging
import os
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import torch

from rtp_llm.access_logger import access_logger
from rtp_llm.access_logger.access_logger import AccessLogger, MMAccessLogger
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.frontend.frontend_server import FrontendServer
from rtp_llm.multimodal.mm_process_engine import MMProcessEngine
from rtp_llm.multimodal.mm_scheduler import MMSchedulerRequestTooLargeError
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.server.backend_manager import BackendManager
from rtp_llm.server.server_args.misc_group_args import init_misc_group_args
from rtp_llm.server.server_args.server_args import EnvArgumentParser
from rtp_llm.server.server_args.vit_group_args import init_vit_group_args
from rtp_llm.server.vit_app import VitEndpointApp
from rtp_llm.structure.request_constants import request_id_field_name


class MMLogFormattingTest(unittest.TestCase):
    def test_native_batch_strings_match_scalar_and_keep_custom_inputs(self):
        for config, expected in (
            (MMPreprocessConfig(), "-1_-1_-1_-1_-1_-1_-1__-1_-1"),
            (
                MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000),
                "-1_-1_-1_-1_-1_-1_-1__-1_30000",
            ),
            (
                MMPreprocessConfig(17, -1, -1, -1, -1, -1, -1, [0.125, -0.0], 30000),
                "17_-1_-1_-1_-1_-1_-1_0.125000:-0.000000_-1_30000",
            ),
        ):
            with self.subTest(config=expected):
                self.assertEqual(config.to_string(), expected)
                inputs = [
                    MultimodalInput(url, 0, torch.empty(0, device="cpu"), config)
                    for url in ("", "image://" + "x" * 300, "image://测试")
                ]
                custom = SimpleNamespace(to_string=lambda: "custom-input")
                inputs.append(custom)
                self.assertEqual(
                    MultimodalInput.get_log_strings(inputs),
                    [item.to_string() for item in inputs],
                )

    def test_mm_logs_keep_every_record_and_current_input_values(self):
        logger = MMAccessLogger.__new__(MMAccessLogger)
        logger.query_logger = MagicMock()
        logger.logger = MagicMock()
        config = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        inputs = [
            MultimodalInput("", 0, torch.empty(0, device="cpu"), config)
            for _ in range(32)
        ]
        queries = [item.to_string() for item in inputs]
        now = 1700000000.125
        log_time = (
            access_logger.time.strftime(
                "%Y-%m-%d %H:%M:%S", access_logger.time.localtime(now)
            )
            + ".125"
        )

        def expected(query, exception=None, response=None):
            return access_logger.dump_json(
                dict(
                    id=42,
                    external_request_id="42",
                    query=query,
                    log_time=log_time,
                    exception=exception,
                    response=response,
                )
            )

        with patch.object(access_logger.time, "time", return_value=now):
            logger.log_query_access(inputs, 42)
            self.assertEqual(
                logger.query_logger.info.call_args.args[0], expected(queries)
            )
            inputs[0].url = "image://changed"
            inputs[0].mm_preprocess_config.mm_timeout_ms = 123
            current = [item.to_string() for item in inputs]
            logger.log_success_access(inputs, "result", 42)
            error = RuntimeError("failure")
            logger.log_exception_access(inputs, error, 42)

        self.assertEqual(logger.query_logger.info.call_count, 1)
        self.assertEqual(logger.logger.info.call_count, 2)
        self.assertEqual(
            logger.logger.info.call_args_list[0].args[0],
            expected(current, response="result"),
        )
        self.assertEqual(
            logger.logger.info.call_args_list[1].args[0],
            expected(current, exception=error),
        )


class AccessLoggerTest(unittest.TestCase):
    def test_vit_http_start_preserves_mm_access_logs(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"LOG_PATH": directory}))
            # Uvicorn used to close both existing async handlers at startup.
            logger = MMAccessLogger(directory, 1, disable_access_log=False)
            sinks = (logger.logger, logger.query_logger)
            for sink in sinks:
                sink.setLevel(logging.INFO)
                for handler in sink.handlers[:]:
                    stack.callback(handler.close)
                    stack.callback(sink.removeHandler, handler)
            main_handler = logging.NullHandler()
            logging.getLogger().addHandler(main_handler)
            stack.callback(main_handler.close)
            stack.callback(logging.getLogger().removeHandler, main_handler)

            app = VitEndpointApp.__new__(VitEndpointApp)
            app.py_env_configs = PyEnvConfigs()
            app.vit_endpoint_server = MagicMock()
            app.create_app = MagicMock()
            app._setup_event_loop = MagicMock(return_value="none")
            stack.enter_context(patch("rtp_llm.server.vit_app.socket.socket"))
            server = stack.enter_context(
                patch("rtp_llm.server.vit_app.GracefulShutdownServer")
            )
            # Exercise the real Config constructor, without starting a listener.
            app._start_http(0)
            server.return_value.run.assert_called_once()
            self.assertFalse(main_handler._closed)

            logger.log_query_access([], request_id=101)
            logger.log_success_access([], "embedding ready", request_id=101)
            logger.log_query_access([], request_id=102)
            logger.log_exception_access([], RuntimeError("download failed"), 102)
            for sink in sinks:
                for handler in sink.handlers:
                    handler.flush()
                    self.assertFalse(handler.get_stats()["closing"])
                    self.assertEqual(handler.get_stats()["rejected_closing"], 0)
            query = [
                json.loads(line)
                for line in (Path(directory) / "mm_query_access_r0_s0.log")
                .read_text()
                .splitlines()
            ]
            access = [
                json.loads(line)
                for line in (Path(directory) / "mm_access_r0_s0.log")
                .read_text()
                .splitlines()
            ]
            self.assertEqual([record["id"] for record in query], [101, 102])
            self.assertEqual([record["id"] for record in access], [101, 102])
            self.assertEqual(access[0]["response"], "embedding ready")
            self.assertEqual(access[1]["exception"], "download failed")
            uvicorn_logger = logging.getLogger("uvicorn.access")
            for handler in uvicorn_logger.handlers[:]:
                stack.callback(handler.close)
                stack.callback(uvicorn_logger.removeHandler, handler)
            uvicorn_logger.info(
                '%s - "%s %s HTTP/%s" %d',
                "127.0.0.1:1234",
                "GET",
                "/health",
                "1.1",
                200,
            )
            self.assertIn(
                "/health", (Path(directory) / "uvicorn_access.log").read_text()
            )

    def test_disable_access_log(self):
        for logger_type in (AccessLogger, MMAccessLogger):
            for value, disabled in [
                ("0", False),
                ("1", True),
                ("true", True),
                ("YES", True),
                ("On", True),
                ("t", True),
                ("false", False),
                ("NO", False),
                ("Off", False),
                ("f", False),
            ]:
                with self.subTest(logger=logger_type, value=value):
                    with tempfile.TemporaryDirectory() as directory, patch.dict(
                        os.environ, {"DISABLE_ACCESS_LOG": value}
                    ):
                        logger = logger_type(directory, 1, async_mode=True)
                        sinks = [
                            sink
                            for sink in (logger.logger, logger.query_logger)
                            if sink is not None
                        ]
                        for sink in sinks:
                            sink.setLevel(logging.INFO)
                        request = (
                            {request_id_field_name: 1, "prompt": "hello"}
                            if logger_type is AccessLogger
                            else []
                        )
                        logger.log_query_access(request)
                        logger.log_success_access(request, {"response": "hello"})
                        logger.log_exception_access(request, RuntimeError("failure"))
                        for sink in sinks:
                            for handler in sink.handlers:
                                handler.close()
                        files = list(Path(directory).glob("*.log"))
                        if disabled:
                            self.assertEqual(files, [])
                        else:
                            contents = "".join(p.read_text() for p in files)
                            self.assertIn("hello", contents)
                            self.assertIn("failure", contents)
                        for sink in sinks:
                            for handler in sink.handlers[:]:
                                sink.removeHandler(handler)
                                handler.close()
                            sink.disabled = False

    def test_disabled_skips_handlers_objects_and_serialization(self):
        for disabled, env_value in [
            (True, "0"),
            (True, "1"),
            (None, "1"),
            (None, "true"),
            (None, "YES"),
            (None, "On"),
            (None, "t"),
        ]:
            with self.subTest(disabled=disabled, env=env_value), ExitStack() as stack:
                stack.enter_context(
                    patch.dict(os.environ, {"DISABLE_ACCESS_LOG": env_value})
                )
                for name in [
                    "init_logger",
                    "RequestLog",
                    "ResponseLog",
                    "PyAccessLog",
                    "dump_json",
                ]:
                    stack.enter_context(
                        patch.object(
                            access_logger, name, side_effect=AssertionError(name)
                        )
                    )
                logger = access_logger.AccessLogger(
                    "unused", 1, disable_access_log=disabled
                )
                # No request access is needed, even for malformed/error input.
                request = MagicMock()
                request.get.side_effect = AssertionError("request read")
                logger.log_query_access(request)
                logger.log_success_access(request, object())
                logger.log_exception_access(request, RuntimeError("failure"), object())
                logger.log_access(request, object())
                self.assertIsNone(logger.logger)
                self.assertIsNone(logger.query_logger)

    def test_mm_disabled_skips_handlers_and_serialization(self):
        for disabled, env_value in [
            (True, "0"),
            (None, "1"),
            (None, "true"),
            (None, "YES"),
            (None, "On"),
        ]:
            with self.subTest(disabled=disabled, env=env_value), ExitStack() as stack:
                stack.enter_context(
                    patch.dict(os.environ, {"DISABLE_ACCESS_LOG": env_value})
                )
                for name in ["init_logger", "dump_json"]:
                    stack.enter_context(
                        patch.object(
                            access_logger, name, side_effect=AssertionError(name)
                        )
                    )
                logger = MMAccessLogger("unused", 1, disable_access_log=disabled)
                mm_input = MagicMock()
                mm_input.to_string.side_effect = AssertionError("input serialized")
                logger.log_query_access([mm_input])
                logger.log_success_access([mm_input], object())
                logger.log_exception_access([mm_input], RuntimeError("failure"))
                self.assertIsNone(logger.logger)
                self.assertIsNone(logger.query_logger)

    def test_mm_result_includes_upload_urls_in_query_order(self):
        logger = MMAccessLogger("unused", 1, disable_access_log=True)
        logger.logger = MagicMock()
        items = [MagicMock(), MagicMock(), MagicMock()]
        for index, item in enumerate(items):
            item.to_string.return_value = f"image-{index}"

        verdict, urls = Future(), {}
        logger.log_success_access(items, "embedding", upload_log=(verdict, urls))
        logger.logger.info.assert_not_called()
        urls[2] = "https://oss.example/third?signature=c"
        urls[0] = "https://oss.example/first?signature=a"
        verdict.set_result(None)
        logger.logger.info.assert_called_once()
        record = json.loads(logger.logger.info.call_args.args[0])
        self.assertEqual(record["query"], ["image-0", "image-1", "image-2"])
        self.assertEqual(record["response"], "embedding")
        self.assertEqual(
            record["greennet_oss_urls"],
            [
                "https://oss.example/first?signature=a",
                None,
                "https://oss.example/third?signature=c",
            ],
        )

        logger.logger.reset_mock()
        urls = {0: "https://oss.example/image?signature=one"}
        logger.log_exception_access(
            items[:1], RuntimeError("failed"), upload_log=(verdict, urls)
        )
        logger.logger.info.assert_called_once()
        record = json.loads(logger.logger.info.call_args.args[0])
        self.assertEqual(record["exception"], "failed")
        self.assertEqual(
            record["greennet_oss_url"], "https://oss.example/image?signature=one"
        )

        logger.logger.reset_mock()
        logger.log_success_access(items[:1], "cached", upload_log=(verdict, {}))
        logger.logger.info.assert_called_once()
        self.assertNotIn(
            "greennet_oss_url", json.loads(logger.logger.info.call_args.args[0])
        )

    def test_mm_external_request_id_matches_greennet_fallback(self):
        for request_id, external_id in [(42, "dash-abc"), (42, ""), (0, "")]:
            with self.subTest(request_id=request_id, external_id=external_id):
                logger = MMAccessLogger("unused", 1, disable_access_log=True)
                logger.logger = MagicMock()
                logger.query_logger = MagicMock()
                kwargs = dict(request_id=request_id, external_request_id=external_id)
                logger.log_query_access([], **kwargs)
                logger.log_success_access([], "ready", **kwargs)
                logger.log_exception_access([], RuntimeError("failed"), **kwargs)
                records = [
                    json.loads(logger.query_logger.info.call_args.args[0]),
                    *[
                        json.loads(call.args[0])
                        for call in logger.logger.info.call_args_list
                    ],
                ]
                self.assertEqual(len(records), 3)
                for record in records:
                    self.assertEqual(record["id"], request_id)
                    self.assertIsInstance(record["id"], int)
                    self.assertEqual(
                        record["external_request_id"],
                        external_id or str(request_id),
                    )
                self.assertEqual(records[1]["response"], "ready")
                self.assertEqual(records[2]["exception"], "failed")

    def make_enabled_logger(self):
        with patch.object(access_logger, "init_logger"):
            logger = access_logger.AccessLogger("unused", 1, disable_access_log=False)
        logger.logger = MagicMock()
        logger.query_logger = MagicMock()
        return logger

    def test_enabled_keeps_query_success_and_error_records(self):
        logger = self.make_enabled_logger()
        request = {request_id_field_name: 42, "prompt": "test"}
        response = {"response": ["one", "two"], "finished": True}
        logger.log_query_access(request)
        logger.log_success_access(request, response)
        logger.log_exception_access(request, RuntimeError("failure"))
        query = json.loads(logger.query_logger.info.call_args.args[0])
        records = [json.loads(c.args[0]) for c in logger.logger.info.call_args_list]
        self.assertEqual(query["request"]["request_json"], request)
        self.assertEqual(records[0]["response"]["responses"], [response])
        self.assertEqual(records[1]["response"]["exception"], "failure")

    def test_enabled_preserves_main_trace_correlation(self):
        logger = self.make_enabled_logger()
        with patch.object(
            access_logger, "_current_trace_ids", return_value=("trace", "span")
        ):
            logger.log_success_access({request_id_field_name: 42}, {"response": "ok"})
        record = json.loads(logger.logger.info.call_args.args[0])
        self.assertEqual(record["trace_id"], "trace")
        self.assertEqual(record["span_id"], "span")

    def test_enabled_preserves_private_request_semantics(self):
        logger = self.make_enabled_logger()
        request = {request_id_field_name: 42, "private_request": True, "prompt": "test"}
        logger.log_query_access(request)
        logger.log_success_access(request, {"response": "test"})
        logger.query_logger.info.assert_not_called()
        logger.logger.info.assert_not_called()
        logger.log_exception_access(request, RuntimeError("failure"))
        record = json.loads(logger.logger.info.call_args.args[0])
        self.assertEqual(record["request"]["request_json"], {request_id_field_name: 42})

    def test_env_and_cli_reach_frontend_backend_and_mm_loggers(self):
        cases = [
            (None, [], False),
            ("0", [], False),
            ("1", [], True),
            ("true", [], True),
            ("yes", [], True),
            ("on", [], True),
            ("false", [], False),
            ("1", ["--disable_access_log", "false"], False),
            ("true", ["--disable_access_log", "false"], False),
            ("0", ["--disable_access_log", "true"], True),
        ]
        for value, args, disabled in cases:
            with self.subTest(value=value, args=args), ExitStack() as stack:
                stack.enter_context(
                    patch.dict(
                        os.environ,
                        {} if value is None else {"DISABLE_ACCESS_LOG": value},
                        clear=True,
                    )
                )
                config = PyEnvConfigs()
                parser = EnvArgumentParser()
                parser.set_root_config(config)
                init_misc_group_args(parser, config.misc_config)
                init_vit_group_args(parser, config.vit_config)
                parser.parse_args(args)
                self.assertEqual(config.misc_config.disable_access_log, disabled)
                self.assertEqual(config.vit_config.disable_access_log, disabled)
                handler = stack.enter_context(
                    patch.object(
                        access_logger,
                        "get_handler",
                        side_effect=lambda *a: logging.NullHandler(),
                    )
                )
                stack.enter_context(patch("rtp_llm.frontend.frontend_server.kmonitor"))
                stack.enter_context(patch("rtp_llm.server.backend_manager.kmonitor"))
                stack.enter_context(
                    patch(
                        "rtp_llm.frontend.frontend_server.get_log_path",
                        return_value="unused",
                    )
                )
                stack.enter_context(
                    patch(
                        "rtp_llm.server.backend_manager.get_log_path",
                        return_value="unused",
                    )
                )
                stack.enter_context(
                    patch("rtp_llm.server.backend_manager.DistributedServer")
                )
                stack.enter_context(
                    patch(
                        "rtp_llm.multimodal.mm_process_engine.get_log_path",
                        return_value="unused",
                    )
                )
                for name in [
                    "LocalPreprocessExecutor",
                    "MMScheduler",
                    "ShardedMMEmbeddingCache",
                    "vit_emb_cache_",
                    "url_data_cache_",
                ]:
                    stack.enter_context(
                        patch(f"rtp_llm.multimodal.mm_process_engine.{name}")
                    )
                config.vit_config.use_local_preprocess = True
                mm_engine = MMProcessEngine(
                    MagicMock(),
                    ModelConfig(),
                    config.vit_config,
                    config.profiling_debug_logging_config,
                )
                stack.callback(mm_engine.stop)
                for server in [
                    FrontendServer(0, 0, config),
                    BackendManager(config),
                    mm_engine,
                ]:
                    self.assertEqual(server._access_logger.logger is None, disabled)
                    self.assertEqual(
                        server._access_logger.query_logger is None, disabled
                    )
                self.assertEqual(handler.call_count, 0 if disabled else 6)
                for error in [
                    RuntimeError("failure"),
                    MMSchedulerRequestTooLargeError("too large"),
                ]:
                    with self.subTest(error=type(error).__name__), patch.object(
                        mm_engine, "_create_work_items", side_effect=error
                    ), patch.object(
                        access_logger, "dump_json", wraps=access_logger.dump_json
                    ) as serialize, patch(
                        "rtp_llm.multimodal.mm_process_engine.kmonitor"
                    ):
                        with self.assertRaises(type(error)) as raised:
                            mm_engine.mm_embedding_impl([])
                        self.assertIs(raised.exception, error)
                        self.assertEqual(mm_engine.get_query_num(), 0)
                        self.assertEqual(serialize.call_count, 0 if disabled else 2)

    def test_disabled_logging_preserves_completed_response(self):
        server = FrontendServer.__new__(FrontendServer)
        server._access_logger = access_logger.AccessLogger(
            "unused", 1, disable_access_log=True
        )
        response = {"response": ["one", "two"], "finished": True}
        result = SimpleNamespace(
            gen_complete_response_once=AsyncMock(return_value=response)
        )
        actual = asyncio.run(
            server._collect_complete_response_and_record_access_log(
                {request_id_field_name: 42}, result
            )
        )
        self.assertEqual(actual, response)

    def test_disabled_logging_preserves_error_and_cancellation_reporting(self):
        server = FrontendServer.__new__(FrontendServer)
        server.rank_id = server.server_id = "0"
        server._metric_sources = set()
        server._access_logger = access_logger.AccessLogger(
            "unused", 1, disable_access_log=True
        )
        for error in [RuntimeError("failure"), asyncio.CancelledError("cancelled")]:
            with self.subTest(error=type(error).__name__), patch(
                "rtp_llm.frontend.frontend_server.kmonitor"
            ) as monitor:
                response = server._handle_exception({request_id_field_name: 42}, error)
                self.assertEqual(response.status_code, 500)
                self.assertEqual(
                    json.loads(response.body)["message"],
                    (
                        "CANCELLED_ERROR"
                        if isinstance(error, asyncio.CancelledError)
                        else "UNKNOWN_ERROR"
                    ),
                )
                monitor.report.assert_called_once()


if __name__ == "__main__":
    unittest.main()
