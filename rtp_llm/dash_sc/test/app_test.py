"""Unit tests for ``rtp_llm.dash_sc.app`` helpers (echo_prefix startup derivation)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import signal
import threading
import time
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import MagicMock, Mock, patch

import grpc

from rtp_llm.dash_sc import app as bg_app
from rtp_llm.dash_sc.app import (
    DashScShutdownManager,
    _abort_bind_barrier,
    _create_proxy_servicer_on_loop,
    _derive_echo_prefix_ids,
    _is_proxy_mode_enabled,
    _pre_stop_drain_seconds,
    _wait_for_bind_barrier,
)
from rtp_llm.dash_sc.server import DashScGrpcDrainAioInterceptor, DashScGrpcServer


class ImagePlaceholderMappingTest(TestCase):
    def test_mapping_requires_a_declared_upstream_placeholder(self) -> None:
        source = "<|kimi_image_placeholder|>"
        target = 163605
        for has_placeholder in (False, True):
            with self.subTest(has_placeholder=has_placeholder):
                config = SimpleNamespace(
                    mm_model_config=SimpleNamespace(
                        is_multimodal=True, mm_sep_tokens=[[target]]
                    ),
                    mm_related_params=SimpleNamespace(
                        special_tokens=(
                            {"image_placeholder": source} if has_placeholder else {}
                        ),
                        special_token_ids={"image_token_index": target},
                    ),
                )
                tokenizer = Mock()
                tokenizer.encode.return_value = [27, 91]

                mapping = bg_app._image_placeholder_mapping(config, tokenizer)

                if not has_placeholder:
                    self.assertIsNone(mapping)
                    tokenizer.encode.assert_not_called()
                else:
                    self.assertEqual(mapping.source_ids, (27, 91))
                    self.assertEqual(mapping.target_id, target)
                    tokenizer.encode.assert_called_once_with(source)


class V41CheckpointProcessorConfigTest(TestCase):
    @skipUnless(os.environ.get("DSV41_MODEL_PATH"), "requires V4.1 checkpoint config")
    def test_real_model_factory_config_builds_image_processor(self):
        from rtp_llm.config.dsv41_config import V41Config
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.model_factory import ModelFactory

        checkpoint = os.environ["DSV41_MODEL_PATH"]
        env = PyEnvConfigs()
        env.model_args.model_type = "deepseek_v41"
        env.model_args.ckpt_path = checkpoint
        config = ModelFactory.create_model_config(
            model_args=env.model_args,
            lora_config=env.lora_config,
            kv_cache_config=env.kv_cache_config,
            profiling_debug_logging_config=env.profiling_debug_logging_config,
            generate_env_config=env.generate_env_config,
            embedding_config=env.embedding_config,
            quantization_config=env.quantization_config,
            render_config=env.render_config,
        )
        self.assertNotIn("text_config", config.deepseek_v41_config)
        self.assertIn("text_config", config.mm_related_params.config["v41_config"])
        processor = bg_app._v41_image_processor_config(config)
        source = V41Config.from_path(checkpoint)
        self.assertEqual(processor.image_token_id, source.image_token_id)
        self.assertEqual(processor.vision_patch_size, source.vision["patch_size"])
        self.assertEqual(processor.max_seq_len, config.max_seq_len)


class _EnvCfg:
    def __init__(
        self, think_mode: str | int = "enabled", think_start_tag: str = "<think>\n"
    ):
        self.think_mode = think_mode
        self.think_start_tag = think_start_tag


class _FakeTokenizer:
    def __init__(self, *, ids=None, id_map=None, raise_exc: bool = False):
        self._ids = ids or []
        self._id_map = id_map or {}
        self._raise = raise_exc
        self.encode_calls: list[tuple[str, bool]] = []

    def encode(self, text, add_special_tokens=True):
        if self._raise:
            raise RuntimeError("tokenizer.encode failed")
        self.encode_calls.append((text, add_special_tokens))
        if text in self._id_map:
            return list(self._id_map[text])
        return list(self._ids)


class _BaseTok:
    def __init__(self, tok):
        self.tokenizer = tok


class BindBarrierTest(TestCase):
    def test_waits_for_all_workers_before_bind(self) -> None:
        barrier = Mock()
        barrier.wait.return_value = 3

        _wait_for_bind_barrier(barrier, rank_id=2, server_id=7)

        barrier.wait.assert_called_once_with(timeout=600.0)

    def test_broken_barrier_fails_startup(self) -> None:
        barrier = Mock()
        barrier.wait.side_effect = threading.BrokenBarrierError

        with self.assertRaisesRegex(
            RuntimeError,
            "DashSc gRPC bind barrier failed for rank 2 server 7",
        ):
            _wait_for_bind_barrier(barrier, rank_id=2, server_id=7)

    def test_abort_is_best_effort(self) -> None:
        barrier = Mock()

        _abort_bind_barrier(barrier)

        barrier.abort.assert_called_once_with()

    def test_app_waits_at_barrier_before_starting_grpc_server(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app.server_config = SimpleNamespace(
            dash_sc_grpc_server_port=26818,
            rank_id=2,
            frontend_server_id=7,
        )
        app.py_env_configs = SimpleNamespace(
            profiling_debug_logging_config=SimpleNamespace(log_file_backup_count=1)
        )
        app.dash_sc_grpc_config = Mock()
        app._grpc_server = Mock()
        app._shutdown_manager = Mock()
        app._shutdown_event = Mock()
        app._install_signal_handlers = Mock()
        app._start_enqueue_loop = Mock(return_value=Mock())
        app._stop_enqueue_loop = Mock()
        app._close_servicer_on_loop = Mock()
        app.stop = Mock()

        events = []
        barrier = Mock()
        barrier.wait.side_effect = lambda **_kwargs: events.append("barrier")
        app._grpc_server.start_on_loop.side_effect = lambda *_args, **_kwargs: (
            events.append("start_on_loop")
        )
        servicer = Mock()
        on_prebind = Mock(side_effect=lambda: events.append("prebind"))
        on_ready = Mock(side_effect=lambda: events.append("ready"))

        def submit(coroutine, _loop):
            coroutine.close()
            future = Mock()
            future.result.return_value = servicer
            return future

        with patch.object(bg_app, "_is_proxy_mode_enabled", return_value=True), patch(
            "rtp_llm.dash_sc.app.asyncio.run_coroutine_threadsafe",
            side_effect=submit,
        ), patch("rtp_llm.dash_sc.app.kmonitor.init"), patch(
            "rtp_llm.dash_sc.app.get_log_path", return_value="/tmp"
        ), patch(
            "rtp_llm.dash_sc.app.init_telemetry",
            side_effect=lambda *_args: events.append("tracing"),
        ) as init_tracing:
            ready_pipe = Mock()
            with self.assertRaisesRegex(RuntimeError, "SCR restore failed"):
                app.start(
                    bind_barrier=barrier,
                    on_prebind=Mock(side_effect=RuntimeError("SCR restore failed")),
                    on_ready=on_ready,
                    ready_pipe_writer=ready_pipe,
                )
            app._grpc_server.start_on_loop.assert_not_called()
            init_tracing.assert_not_called()
            app._start_enqueue_loop.assert_not_called()
            on_ready.assert_not_called()
            ready_pipe.send.assert_called_once()
            self.assertEqual(ready_pipe.send.call_args.args[0]["status"], "failed")
            barrier.abort.assert_called_once_with()
            events.clear()

            app.start(
                bind_barrier=barrier,
                on_prebind=on_prebind,
                on_ready=on_ready,
            )

        self.assertEqual(events, ["barrier", "prebind", "tracing", "start_on_loop", "ready"])
        init_tracing.assert_called_once_with("dash_sc", 0)
        on_prebind.assert_called_once_with()
        on_ready.assert_called_once_with()
        app._grpc_server.start_on_loop.assert_called_once()

    def test_inference_workers_start_after_prebind_with_current_identity(self) -> None:
        for mode in ("normal", "restore", "failed"):
            with self.subTest(mode=mode):
                events = []
                app = bg_app.DashScApp.__new__(bg_app.DashScApp)
                app.py_env_configs = MagicMock()
                app.py_env_configs.generate_env_config.think_terminate_token_id = 0
                app.server_config = SimpleNamespace(
                    ip="192.0.2.1",
                    dash_sc_grpc_server_port=26818,
                    rank_id=0,
                    frontend_server_id=0,
                    monitor_interval=1,
                )
                app.py_env_configs.server_config = app.server_config
                app._grpc_server = Mock()
                app._shutdown_manager = Mock()
                app._shutdown_event = Mock()
                app._install_signal_handlers = Mock()
                app._start_enqueue_loop = Mock(
                    side_effect=lambda: events.append("loop")
                )
                app._stop_enqueue_loop = Mock()
                app._close_servicer_on_loop = Mock()
                app.stop = Mock()
                model = Mock(task_type=bg_app.TaskType.LANGUAGE_MODEL)

                def prebind():
                    events.append("barrier")
                    if mode == "failed":
                        raise RuntimeError("checkpoint failed")
                    app.server_config.ip = "192.0.2.2"

                validator = Mock(side_effect=lambda *_args: events.append("grammar"))
                inference = Mock()
                inference.start_metrics.side_effect = lambda: events.append("metrics")
                servicer = Mock(
                    side_effect=lambda **_kwargs: events.append("servicer") or inference
                )
                app._grpc_server.start_on_loop.side_effect = (
                    lambda *_args, **_kwargs: events.append("listen")
                )
                visitor = Mock(
                    side_effect=lambda **_kwargs: events.append("visitor") or Mock()
                )
                patches = {
                    "_is_proxy_mode_enabled": Mock(return_value=False),
                    "ModelFactory": Mock(create_model_config=Mock(return_value=model)),
                    "TokenizerFactory": Mock(),
                    "create_backend_rpc_server_visitor": visitor,
                    "_derive_echo_prefix_ids": Mock(),
                    "_derive_stop_word_ids_list": Mock(),
                    "_build_repetition_monitor_config": Mock(),
                    "build_think_runtime": Mock(),
                    "derive_grammar_compile_threads": Mock(),
                    "_image_placeholder_mapping": Mock(return_value=None),
                    "_v41_image_processor_config": Mock(),
                    "build_model_grammar_tokenizer_info_json": Mock(return_value="{}"),
                    "GrammarValidator": validator,
                    "DashScInferenceServicer": servicer,
                    "kmonitor": Mock(),
                    "get_log_path": Mock(return_value="/tmp"),
                    "_init_trace_telemetry": Mock(),
                    "_shutdown_trace_telemetry": Mock(),
                }
                with patch.multiple(bg_app, **patches):
                    if mode == "failed":
                        with self.assertRaisesRegex(RuntimeError, "checkpoint failed"):
                            app.start(on_prebind=prebind)
                        self.assertEqual(events, ["barrier"])
                        continue
                    app.start(on_prebind=prebind if mode == "restore" else None)

                expected = ["loop", "visitor", "grammar", "servicer", "listen", "metrics"]
                if mode == "restore":
                    expected.insert(0, "barrier")
                self.assertEqual(events, expected)
                self.assertEqual(
                    servicer.call_args.kwargs["ip"],
                    "192.0.2.2" if mode == "restore" else "192.0.2.1",
                )


class DeriveEchoPrefixIdsTest(TestCase):
    def test_encodes_think_start_tag(self) -> None:
        tok = _FakeTokenizer(ids=[154841])
        ids = _derive_echo_prefix_ids(_EnvCfg(), _BaseTok(tok))
        self.assertEqual(ids, [154841])
        # Must encode without special tokens so only the tag bytes become ids.
        self.assertEqual(tok.encode_calls, [("<think>\n", False)])

    def test_normalizes_literal_newline_before_encoding(self) -> None:
        tok = _FakeTokenizer(ids=[154841])

        ids = _derive_echo_prefix_ids(
            _EnvCfg(think_start_tag="<think>\\n"), _BaseTok(tok)
        )

        self.assertEqual(ids, [154841])
        self.assertEqual(tok.encode_calls, [("<think>\n", False)])

    def test_think_mode_does_not_gate_dash_sc_prefix_metadata(self) -> None:
        for mode in ("disabled", "adaptive", "enabled", "0", 0, "1", 1):
            with self.subTest(mode=mode):
                tok = _FakeTokenizer(ids=[154841])
                ids = _derive_echo_prefix_ids(_EnvCfg(think_mode=mode), _BaseTok(tok))
                self.assertEqual(ids, [154841])
                self.assertEqual(tok.encode_calls, [("<think>\n", False)])

    def test_disabled_when_tag_empty(self) -> None:
        tok = _FakeTokenizer(ids=[154841])
        ids = _derive_echo_prefix_ids(_EnvCfg(think_start_tag=""), _BaseTok(tok))
        self.assertEqual(ids, [])
        self.assertEqual(tok.encode_calls, [])

    def test_fail_open_on_tokenizer_error(self) -> None:
        ids = _derive_echo_prefix_ids(
            _EnvCfg(), _BaseTok(_FakeTokenizer(raise_exc=True))
        )
        self.assertEqual(ids, [])


class CreateProxyServicerOnLoopTest(TestCase):
    def test_constructs_inside_running_loop(self) -> None:
        created_loops = []
        sentinel = object()
        grpc_config = object()

        def fake_servicer(**kwargs):
            created_loops.append(asyncio.get_running_loop())
            self.assertEqual(
                kwargs,
                {
                    "dash_sc_grpc_config": grpc_config,
                    "rank_id": 7,
                    "server_id": "42",
                },
            )
            return sentinel

        async def run():
            with patch.object(bg_app, "DashScProxyServicer", side_effect=fake_servicer):
                loop = asyncio.get_running_loop()
                servicer = await _create_proxy_servicer_on_loop(
                    dash_sc_grpc_config=grpc_config,
                    rank_id=7,
                    server_id="42",
                )
            return loop, servicer

        loop, servicer = asyncio.run(run())
        self.assertIs(servicer, sentinel)
        self.assertEqual(created_loops, [loop])


class TraceTelemetryLifecycleTest(TestCase):
    def test_start_initializes_dash_role_and_shutdowns(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app.server_config = SimpleNamespace(
            rank_id=3,
            dash_sc_grpc_server_port=18096,
            ip="127.0.0.1",
            frontend_server_id="42",
            monitor_interval=1,
        )
        app.py_env_configs = MagicMock()
        app.py_env_configs.generate_env_config.think_terminate_token_id = -1
        app.py_env_configs.profiling_debug_logging_config.log_file_backup_count = 1
        app.py_env_configs.grammar_config.num_workers = 8
        app._grpc_server = MagicMock()
        app._shutdown_manager = MagicMock()
        app._shutdown_event = MagicMock()
        app._install_signal_handlers = MagicMock()
        app._start_enqueue_loop = MagicMock(return_value=MagicMock())
        app.stop = MagicMock()

        with patch.object(
            bg_app, "_is_proxy_mode_enabled", return_value=False
        ), patch.object(
            bg_app.ModelFactory, "create_model_config", return_value=MagicMock()
        ), patch.object(
            bg_app, "create_backend_rpc_server_visitor", return_value=MagicMock()
        ), patch.object(
            bg_app.TokenizerFactory, "create", return_value=MagicMock()
        ), patch.object(
            bg_app, "_derive_echo_prefix_ids", return_value=[]
        ), patch.object(
            bg_app, "_derive_stop_word_ids_list", return_value=[]
        ), patch.object(
            bg_app, "_build_repetition_monitor_config", return_value=MagicMock()
        ), patch.object(
            bg_app, "build_think_runtime", return_value=MagicMock()
        ), patch.object(
            bg_app, "DashScInferenceServicer", return_value=MagicMock()
        ), patch.object(
            bg_app.kmonitor, "init"
        ), patch.object(
            bg_app.kmonitor, "start_serving_when_ready"
        ) as ready_metric, patch.object(
            bg_app.kmonitor, "set_serving"
        ), patch.object(
            bg_app, "_init_trace_telemetry"
        ) as init_trace, patch.object(
            bg_app, "_shutdown_trace_telemetry"
        ) as shutdown_trace:
            app.start()

        init_trace.assert_called_once_with()
        shutdown_trace.assert_called_once_with()
        app.stop.assert_called_once_with()
        ready_metric.assert_called_once_with()

    def test_init_failure_is_fail_open(self) -> None:
        with patch.object(
            bg_app, "init_telemetry", side_effect=RuntimeError("otel init failed")
        ):
            bg_app._init_trace_telemetry()


class ProxyModeEnvTest(TestCase):
    def test_service_route_alone_does_not_enable_proxy_mode(self) -> None:
        with patch.dict(
            os.environ,
            {"SERVICE_ROUTE": ('{"type": "ip_port_list", "address": "127.0.0.1:1"}')},
            clear=True,
        ):
            self.assertFalse(_is_proxy_mode_enabled())

    def test_proxy_mode_enabled_only_by_one(self) -> None:
        with patch.dict(os.environ, {"DASH_SC_GRPC_PROXY_MODE": "1"}, clear=True):
            self.assertTrue(_is_proxy_mode_enabled())
        with patch.dict(os.environ, {"DASH_SC_GRPC_PROXY_MODE": "true"}, clear=True):
            self.assertFalse(_is_proxy_mode_enabled())

    def test_legacy_forward_addr_still_enables_proxy_mode(self) -> None:
        with patch.dict(
            os.environ,
            {"DASH_SC_GRPC_FORWARD_ADDR": "127.0.0.1:1"},
            clear=True,
        ):
            self.assertTrue(_is_proxy_mode_enabled())


class PreStopDrainSecondsTest(TestCase):
    def test_default_pre_stop_drain(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_pre_stop_drain_seconds(), 120.0)

    def test_env_pre_stop_drain(self) -> None:
        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "2.5"}, clear=True
        ):
            self.assertEqual(_pre_stop_drain_seconds(), 2.5)

    def test_bad_pre_stop_drain_uses_default(self) -> None:
        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "bad"}, clear=True
        ):
            self.assertEqual(_pre_stop_drain_seconds(), 120.0)

    def test_effective_pre_stop_drain_clamps_to_shutdown_timeout(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)

        class _ServerConfig:
            shutdown_timeout = 10

        app.server_config = _ServerConfig()
        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "30"}, clear=True
        ):
            self.assertEqual(app._effective_pre_stop_drain_seconds(), 9.0)

    def test_effective_pre_stop_drain_reserves_shutdown_headroom(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)

        class _ServerConfig:
            shutdown_timeout = 600

        app.server_config = _ServerConfig()
        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "600"}, clear=True
        ):
            self.assertEqual(app._effective_pre_stop_drain_seconds(), 540.0)

    def test_grpc_stop_grace_uses_remaining_pre_stop_budget(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)

        class _ServerConfig:
            shutdown_timeout = 10

        app.server_config = _ServerConfig()
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_started_at = 100.0

        with patch("rtp_llm.dash_sc.app.time.monotonic", return_value=107.0):
            self.assertEqual(app._remaining_grpc_stop_grace_seconds(), 3.0)

    def test_grpc_stop_grace_counts_prior_drain_signal_time(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)

        class _ServerConfig:
            shutdown_timeout = 10

        app.server_config = _ServerConfig()
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_started_at = 100.0

        with patch.object(
            app._shutdown_manager, "drain_elapsed_seconds", return_value=7.0
        ), patch("rtp_llm.dash_sc.app.time.monotonic", return_value=101.0):
            self.assertEqual(app._remaining_grpc_stop_grace_seconds(), 3.0)

    def test_pre_stop_active_wait_counts_prior_drain_signal_time(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = 100.0
        app._shutdown_manager = DashScShutdownManager()
        self.assertTrue(app._shutdown_manager.try_begin_request())
        app._shutdown_manager.start_unavailable("unit test")

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "10"}, clear=True
        ), patch.object(
            app._shutdown_manager, "drain_elapsed_seconds", return_value=9.0
        ), patch.object(
            app._shutdown_manager,
            "wait_for_no_active_requests",
            return_value=False,
        ) as wait_for_no_active:
            app._sleep_before_stop_for_drain()

        wait_for_no_active.assert_called_once_with(1.0)

    def test_pre_stop_route_linger_runs_without_active_rpc(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = 100.0
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_manager.start_unavailable("unit test")

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "10"}, clear=True
        ), patch.object(
            app._shutdown_manager,
            "drain_elapsed_seconds",
            return_value=9.0,
        ), patch.object(
            app._shutdown_manager,
            "wait_for_no_active_requests",
            return_value=False,
        ) as wait_for_no_active, patch(
            "rtp_llm.dash_sc.app.time.sleep"
        ) as sleep:
            app._sleep_before_stop_for_drain()

        wait_for_no_active.assert_not_called()
        sleep.assert_called_once_with(1.0)

    def test_sleep_before_stop_skips_when_already_draining(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = 100.0
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_manager.start_draining("signal 2")

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "10"}, clear=True
        ), patch("rtp_llm.dash_sc.app.time.sleep") as sleep:
            app._sleep_before_stop_for_drain()

        sleep.assert_not_called()

    def test_pre_stop_signal_watchdog_releases_service_loop(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = None
        app._shutdown_requested = False
        app._pre_stop_lock = threading.RLock()
        app._pre_stop_timer = None
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_event = threading.Event()
        self.assertTrue(app._shutdown_manager.try_begin_request())
        handlers = {}

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        def capture_signal(sig, handler):
            handlers[sig] = handler

        with patch("rtp_llm.dash_sc.app.signal.signal", side_effect=capture_signal):
            app._install_signal_handlers()

        service_loop = threading.Thread(target=app._shutdown_event.wait, daemon=True)
        service_loop.start()
        with patch.dict(
            os.environ,
            {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "0.1"},
            clear=True,
        ):
            handlers[signal.SIGUSR1](signal.SIGUSR1, None)
            self.assertTrue(app.wait_for_signal_dispatch())
            self.assertTrue(app._shutdown_manager.is_unavailable())
            self.assertFalse(app._shutdown_manager.is_draining())
            self.assertEqual(app._shutdown_manager.drain_reason(), "signal 10")
            self.assertEqual(app._shutdown_manager.active_request_count(), 1)
            self.assertFalse(app._shutdown_manager.try_begin_request())
            self.assertEqual(app._shutdown_manager.finish_request(), 0)
            service_loop.join(timeout=1.0)

        self.assertFalse(service_loop.is_alive())
        self.assertTrue(app._shutdown_manager.is_draining())
        self.assertTrue(app._shutdown_manager.is_unavailable())
        self.assertIsNotNone(app._shutdown_started_at)
        self.assertFalse(app._shutdown_manager.try_begin_request())
        self.assertEqual(app._shutdown_manager.active_request_count(), 0)

    def test_sigterm_marks_unavailable_until_grpc_stop(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = None
        app._shutdown_requested = False
        app._pre_stop_lock = threading.RLock()
        app._pre_stop_timer = None
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_event = Mock()
        handlers = {}

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        def capture_signal(sig, handler):
            handlers[sig] = handler

        with patch("rtp_llm.dash_sc.app.signal.signal", side_effect=capture_signal):
            app._install_signal_handlers()

        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "10"}, clear=True
        ):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            self.assertTrue(app.wait_for_signal_dispatch())

        self.assertFalse(app._shutdown_manager.try_begin_request())
        self.assertFalse(app._shutdown_manager.is_draining())
        self.assertTrue(app._shutdown_manager.is_unavailable())
        self.assertIsNotNone(app._shutdown_started_at)
        self.assertTrue(app._shutdown_requested)
        self.assertIsNone(app._pre_stop_timer)
        app._shutdown_event.set.assert_called_once()

    def test_sigterm_cancels_pre_stop_watchdog(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = None
        app._shutdown_requested = False
        app._pre_stop_lock = threading.RLock()
        app._pre_stop_timer = None
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_event = Mock()
        handlers = {}

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        def capture_signal(sig, handler):
            handlers[sig] = handler

        with patch("rtp_llm.dash_sc.app.signal.signal", side_effect=capture_signal):
            app._install_signal_handlers()

        with patch.dict(
            os.environ, {"DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS": "10"}, clear=True
        ):
            handlers[signal.SIGUSR1](signal.SIGUSR1, None)
            self.assertTrue(app.wait_for_signal_dispatch())
            watchdog = app._pre_stop_timer
            self.assertIsNotNone(watchdog)
            with patch.object(watchdog, "cancel", wraps=watchdog.cancel) as cancel:
                handlers[signal.SIGTERM](signal.SIGTERM, None)
                self.assertTrue(app.wait_for_signal_dispatch())

        cancel.assert_called_once()
        self.assertTrue(app._shutdown_requested)
        self.assertIsNone(app._pre_stop_timer)
        app._shutdown_event.set.assert_called_once()

    def test_grpc_stop_marks_draining_after_pre_stop_window(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = 100.0
        app._shutdown_manager = DashScShutdownManager()
        app._shutdown_manager.start_unavailable("signal 15")
        app._grpc_server = Mock()
        app._stop_enqueue_loop = Mock()

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()

        with patch.object(app, "_sleep_before_stop_for_drain"), patch.object(
            app, "_remaining_grpc_stop_grace_seconds", return_value=5.0
        ):
            app.stop()

        self.assertTrue(app._shutdown_manager.is_draining())
        app._grpc_server.stop.assert_called_once_with(5.0)
        app._stop_enqueue_loop.assert_called_once()

    def test_grpc_stop_waits_for_active_rpc_to_drain(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        app._shutdown_started_at = 100.0
        app._shutdown_manager = DashScShutdownManager()
        app._grpc_server = Mock()
        app._stop_enqueue_loop = Mock()

        class _ServerConfig:
            shutdown_timeout = 30

        app.server_config = _ServerConfig()
        self.assertTrue(app._shutdown_manager.try_begin_request())

        def finish_request():
            time.sleep(0.05)
            app._shutdown_manager.finish_request()

        t = threading.Thread(target=finish_request)
        t.start()
        start = time.monotonic()
        with patch.object(app, "_sleep_before_stop_for_drain"), patch.object(
            app, "_remaining_grpc_stop_grace_seconds", return_value=1.0
        ):
            app.stop()
        t.join(timeout=1.0)

        self.assertGreaterEqual(time.monotonic() - start, 0.04)
        self.assertTrue(app._shutdown_manager.is_draining())
        app._grpc_server.stop.assert_called_once_with(1.0)
        app._stop_enqueue_loop.assert_called_once()


class DashScGrpcServerStopTest(TestCase):
    def test_start_raises_when_port_bind_fails(self) -> None:
        grpc_server = DashScGrpcServer(
            dash_sc_grpc_config=SimpleNamespace(get_server_config=lambda: {})
        )
        fake_server = Mock()
        fake_server.add_insecure_port.return_value = 0

        async def run():
            with patch(
                "rtp_llm.dash_sc.server.grpc.aio.server",
                return_value=fake_server,
            ), patch(
                "rtp_llm.dash_sc.server.predict_v2_pb2_grpc."
                "add_GRPCInferenceServiceServicer_to_server"
            ):
                with self.assertRaisesRegex(RuntimeError, "0\\.0\\.0\\.0:12345"):
                    await grpc_server.start(12345, servicer=Mock())

        asyncio.run(run())
        fake_server.add_insecure_port.assert_called_once_with("0.0.0.0:12345")
        fake_server.start.assert_not_called()
        self.assertFalse(grpc_server.is_running)

    def test_stop_wait_is_bounded_by_remaining_grace(self) -> None:
        grpc_server = DashScGrpcServer()
        grpc_server._server = Mock()
        grpc_server._servicer = None
        grpc_server._loop = Mock()
        stop_future = Mock()
        stop_future.result.side_effect = concurrent.futures.TimeoutError

        def submit(coroutine, loop):
            coroutine.close()
            return stop_future

        with patch(
            "rtp_llm.dash_sc.server.asyncio.run_coroutine_threadsafe",
            side_effect=submit,
        ):
            grpc_server.stop(grace=0.25)

        stop_future.result.assert_called_once_with(timeout=0.25)
        stop_future.cancel.assert_called_once()
        self.assertFalse(grpc_server.is_running)


class DashScShutdownManagerTest(TestCase):
    class _AbortContext:
        def __init__(self) -> None:
            self.abort_args = None

        async def abort(self, *args):
            self.abort_args = args
            raise RuntimeError("aborted")

    def test_unary_unary_drain_interceptor_rejects_new_rpc(self) -> None:
        manager = DashScShutdownManager()
        interceptor = DashScGrpcDrainAioInterceptor(manager)
        called = False

        async def unary_handler(_request, _context):
            nonlocal called
            called = True
            return "ok"

        async def continuation(_details):
            return grpc.unary_unary_rpc_method_handler(unary_handler)

        manager.start_draining("unit test")

        async def run():
            handler = await interceptor.intercept_service(
                continuation, SimpleNamespace(method="/test.Service/Unary")
            )
            context = self._AbortContext()
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                await handler.unary_unary(object(), context)
            return context.abort_args

        abort_args = asyncio.run(run())
        self.assertEqual(abort_args[0], grpc.StatusCode.UNAVAILABLE)
        self.assertIn("dash_sc is draining", abort_args[1])
        self.assertFalse(called)
        self.assertEqual(manager.active_request_count(), 0)

    def test_pre_stop_unavailable_interceptor_rejects_new_rpc(self) -> None:
        manager = DashScShutdownManager()
        interceptor = DashScGrpcDrainAioInterceptor(manager)
        called = False

        async def unary_handler(_request, _context):
            nonlocal called
            called = True
            return "ok"

        async def continuation(_details):
            return grpc.unary_unary_rpc_method_handler(unary_handler)

        manager.start_unavailable("signal 10")

        async def run():
            handler = await interceptor.intercept_service(
                continuation, SimpleNamespace(method="/test.Service/Unary")
            )
            context = self._AbortContext()
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                await handler.unary_unary(object(), context)
            return context.abort_args

        abort_args = asyncio.run(run())
        self.assertEqual(abort_args[0], grpc.StatusCode.UNAVAILABLE)
        self.assertEqual(
            abort_args[1],
            "dash_sc is unavailable: reason=signal 10 active_requests=0",
        )
        self.assertFalse(called)
        self.assertEqual(manager.active_request_count(), 0)

    def test_pre_stop_unavailable_allows_server_live_liveness(self) -> None:
        manager = DashScShutdownManager()
        interceptor = DashScGrpcDrainAioInterceptor(manager)
        called = False

        async def unary_handler(_request, _context):
            nonlocal called
            called = True
            return "live"

        async def continuation(_details):
            return grpc.unary_unary_rpc_method_handler(unary_handler)

        manager.start_unavailable("unit test")

        async def run():
            handler = await interceptor.intercept_service(
                continuation,
                SimpleNamespace(method="/inference.GRPCInferenceService/ServerLive"),
            )
            return await handler.unary_unary(object(), object())

        self.assertEqual(asyncio.run(run()), "live")
        self.assertTrue(called)
        self.assertEqual(manager.active_request_count(), 0)

    def test_pre_stop_unavailable_keeps_existing_rpc_counted(self) -> None:
        manager = DashScShutdownManager()
        self.assertTrue(manager.try_begin_request())
        manager.start_unavailable("unit test")

        self.assertFalse(manager.try_begin_request())
        self.assertEqual(manager.active_request_count(), 1)
        self.assertEqual(manager.finish_request(), 0)

    def test_wait_for_no_active_requests_notifies_on_finish(self) -> None:
        manager = DashScShutdownManager()
        self.assertTrue(manager.try_begin_request())

        def finish_request():
            time.sleep(0.05)
            manager.finish_request()

        t = threading.Thread(target=finish_request)
        t.start()
        start = time.monotonic()
        self.assertTrue(manager.wait_for_no_active_requests(1.0))
        t.join(timeout=1.0)
        self.assertGreaterEqual(time.monotonic() - start, 0.04)
        self.assertEqual(manager.active_request_count(), 0)

    def test_wait_for_no_active_requests_times_out(self) -> None:
        manager = DashScShutdownManager()
        self.assertTrue(manager.try_begin_request())

        start = time.monotonic()
        self.assertFalse(manager.wait_for_no_active_requests(0.02))
        self.assertGreaterEqual(time.monotonic() - start, 0.015)
        self.assertEqual(manager.active_request_count(), 1)
        manager.finish_request()

    def test_draining_rejects_new_stream_rpc(self) -> None:
        manager = DashScShutdownManager()
        interceptor = DashScGrpcDrainAioInterceptor(manager)

        async def request_iter():
            yield object()

        async def stream_stream_handler(requests, _context):
            async for _ in requests:
                self.assertEqual(manager.active_request_count(), 1)
                yield "response"

        async def continuation(_details):
            return grpc.stream_stream_rpc_method_handler(stream_stream_handler)

        async def run_ok():
            handler = await interceptor.intercept_service(
                continuation, SimpleNamespace(method="/test.Service/Stream")
            )
            responses = []
            async for resp in handler.stream_stream(request_iter(), object()):
                responses.append(resp)
            return responses

        self.assertEqual(asyncio.run(run_ok()), ["response"])
        self.assertEqual(manager.active_request_count(), 0)

        manager.start_draining("unit test")

        async def run_draining():
            handler = await interceptor.intercept_service(
                continuation, SimpleNamespace(method="/test.Service/Stream")
            )
            context = self._AbortContext()
            responses = []
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                async for resp in handler.stream_stream(request_iter(), context):
                    responses.append(resp)
            return responses, context.abort_args

        responses, abort_args = asyncio.run(run_draining())
        self.assertEqual(responses, [])
        self.assertEqual(abort_args[0], grpc.StatusCode.UNAVAILABLE)
        self.assertIn("dash_sc is draining", abort_args[1])
        self.assertEqual(manager.active_request_count(), 0)


class CloseServicerOnLoopTest(TestCase):
    def test_closes_servicer_on_enqueue_loop(self) -> None:
        app = bg_app.DashScApp.__new__(bg_app.DashScApp)
        loop = app._start_enqueue_loop()
        closed_loops = []

        class _Closable:
            async def close(self):
                closed_loops.append(asyncio.get_running_loop())

        try:
            app._close_servicer_on_loop(_Closable())
        finally:
            app._stop_enqueue_loop()

        self.assertEqual(closed_loops, [loop])


if __name__ == "__main__":
    main()
