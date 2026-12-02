import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.server_config_setup import set_parallelism_config
from rtp_llm.ops import (
    NcclCommConfig,
    RoleType,
    SpeculativeType,
    TaskType,
)
from rtp_llm.server import backend_manager
from rtp_llm.server.backend_manager import BackendManager


class _FakeEngine:
    def __init__(self, exc=None):
        self.exc = exc
        self.stopped = False
        self.set_serving = Mock()
        self.stop_count = 0

    def stop(self):
        self.stopped = True
        self.stop_count += 1
        if self.exc is not None:
            raise self.exc


class _FakeNfsManager:
    def __init__(self, exc=None):
        self.exc = exc
        self.unmounted = False

    def unmount_all(self):
        self.unmounted = True
        if self.exc is not None:
            raise self.exc


class BackendManagerStartupTest(unittest.TestCase):
    def test_direct_start_forwards_collective_overrides_without_launcher(self):
        configs = PyEnvConfigs()
        configs.parallelism_config.tp_size = 2
        configs.parallelism_config.ep_size = 2
        configs.parallelism_config.world_size = 2
        configs.parallelism_config.local_world_size = 2
        set_parallelism_config(configs.parallelism_config)
        configs.py_hw_kernel_config.glm5_cp_opt = True
        configs.all_reduce_backend = "nccl"
        configs.all_reduce_large_prefill = False
        server = MagicMock()
        comm_config = NcclCommConfig()
        server.get_nccl_comm_config.return_value = comm_config
        server.get_nccl_init_port.return_value = 29501
        from rtp_llm.models_py.distributed import pynccl_cp

        def check_cp_configuration(*args, **kwargs):
            self.assertTrue(pynccl_cp.enabled())

        with (
            patch.object(pynccl_cp, "_OPT_ENABLED", False),
            patch.object(backend_manager, "AccessLogger"),
            patch.object(backend_manager, "DistributedServer", return_value=server),
            patch.object(backend_manager.kmonitor, "init"),
            patch.object(
                backend_manager,
                "init_distributed_environment",
                side_effect=check_cp_configuration,
            ) as initialize,
            patch.object(
                backend_manager,
                "get_world_info",
                side_effect=RuntimeError("stop before model loading"),
            ),
        ):
            manager = BackendManager(configs)
            with self.assertRaisesRegex(RuntimeError, "stop before model loading"):
                manager.start()
        initialize.assert_called_once_with(
            configs.parallelism_config,
            nccl_comm_config=comm_config,
            nccl_init_port=29501,
            backend="nccl",
            collective_config=CollectiveConfig("nccl", False),
            timeout=configs.distribute_config.dist_comm_timeout,
        )


class BackendManagerStopTest(unittest.TestCase):
    def setUp(self):
        self.metric_patch = patch("rtp_llm.server.backend_manager.kmonitor")
        self.metrics = self.metric_patch.start()
        self.addCleanup(self.metric_patch.stop)

    @staticmethod
    def make_manager(event=None):
        manager = BackendManager.__new__(BackendManager)
        manager.engine = None
        manager._shutdown_requested = threading.Event()
        manager._service_draining = event
        manager._metrics_state_lock = threading.RLock()
        manager._stop_lock = threading.Lock()
        manager._stopped = False
        manager._status_watcher_stop = threading.Event()
        return manager

    def test_drain_updates_native_tags_without_stopping_engine(self):
        event = threading.Event()
        manager = self.make_manager(event)
        manager.engine = _FakeEngine()
        watcher = threading.Thread(target=manager._watch_service_draining)
        watcher.start()
        event.set()
        watcher.join(2)
        self.assertFalse(watcher.is_alive())
        manager.engine.set_serving.assert_called_once_with(False)
        self.metrics.set_serving.assert_called_with(False)
        self.assertFalse(manager.engine.stopped)
        self.assertFalse(manager._shutdown_requested.is_set())

    def test_drain_before_engine_created_is_replayed_when_ready(self):
        event = threading.Event()
        event.set()
        manager = self.make_manager(event)
        manager._watch_service_draining()
        manager.engine = _FakeEngine()
        manager._mark_serving_when_ready()
        manager.engine.set_serving.assert_called_once_with(False)
        self.metrics.start_serving_when_ready.assert_not_called()

    def test_ready_starts_native_and_python_metrics(self):
        manager = self.make_manager()
        manager.engine = _FakeEngine()
        manager._mark_serving_when_ready()
        manager.engine.set_serving.assert_called_once_with(True)
        self.metrics.start_serving_when_ready.assert_called_once_with()

    def test_shutdown_before_ready_cannot_reopen_metrics(self):
        manager = self.make_manager()
        manager.request_shutdown()
        manager.engine = _FakeEngine()
        manager._mark_serving_when_ready()
        manager.engine.set_serving.assert_called_once_with(False)
        self.metrics.start_serving_when_ready.assert_not_called()

    def test_shutdown_can_reenter_a_metric_transition_from_signal_handler(self):
        manager = self.make_manager()
        manager.engine = _FakeEngine()
        with manager._metrics_state_lock:
            manager.request_shutdown()
        manager.engine.set_serving.assert_called_once_with(False)

    def test_repeated_stop_cleans_up_only_once(self):
        manager = self.make_manager()
        manager.engine = _FakeEngine()
        nfs_manager = _FakeNfsManager()
        with patch("rtp_llm.utils.fuser._nfs_manager", nfs_manager):
            manager.stop()
            manager.stop()
        self.assertEqual(manager.engine.stop_count, 1)
        self.assertTrue(manager._status_watcher_stop.is_set())

    def test_serving_update_failure_does_not_skip_engine_cleanup(self):
        manager = self.make_manager()
        manager.engine = _FakeEngine()
        manager.engine.set_serving.side_effect = RuntimeError("status unavailable")
        nfs_manager = _FakeNfsManager()
        with patch("rtp_llm.utils.fuser._nfs_manager", nfs_manager):
            manager.stop()
        self.assertTrue(manager.engine.stopped)
        self.assertTrue(nfs_manager.unmounted)

    def test_stop_unmounts_nfs_after_engine_stop(self):
        manager = self.make_manager()
        engine = _FakeEngine()
        nfs_manager = _FakeNfsManager()
        manager.engine = engine

        with patch("rtp_llm.utils.fuser._nfs_manager", nfs_manager):
            manager.stop()

        self.assertTrue(engine.stopped)
        self.assertTrue(nfs_manager.unmounted)

    def test_stop_unmounts_nfs_even_when_engine_stop_raises(self):
        manager = self.make_manager()
        engine_error = RuntimeError("engine stop failed")
        engine = _FakeEngine(engine_error)
        nfs_manager = _FakeNfsManager()
        manager.engine = engine

        with patch("rtp_llm.utils.fuser._nfs_manager", nfs_manager):
            with self.assertRaisesRegex(RuntimeError, "engine stop failed"):
                manager.stop()

        self.assertTrue(engine.stopped)
        self.assertTrue(nfs_manager.unmounted)


class BackendManagerDeepEPTest(unittest.TestCase):
    def test_mega_moe_skips_deepep_but_other_strategies_initialize_it(self):
        for strategy in (
            "mega_moe",
            "mega_moe_se",
            "mega_moe_fp8",
            "mega_moe_fp8_se",
            "mega_moe_fused",
            "auto",
        ):
            with self.subTest(strategy=strategy):
                manager = BackendManager.__new__(BackendManager)
                manager.py_env_configs = Mock()
                manager._distributed_server = Mock()
                config = Mock()
                config.parallelism_config.world_size = 4
                config.moe_config.use_all_gather = False
                config.moe_config.use_deepep_moe = True
                config.moe_config.use_mori_ep = False
                config.moe_config.moe_strategy = strategy
                factory = Mock()
                factory.create_model_config.return_value.expert_num = 8
                init_deepep = Mock()
                with (
                    patch.multiple(
                        "rtp_llm.server.backend_manager",
                        EngineConfig=Mock(create=Mock(return_value=config)),
                        ModelFactory=factory,
                        init_distributed_environment=Mock(),
                        get_world_info=Mock(),
                        update_worker_addrs=Mock(),
                        validate_hw_kernel_group_args=Mock(),
                        get_template_lifecycle=Mock(),
                    ),
                    patch.dict(
                        "sys.modules",
                        {
                            "rtp_llm.models_py.distributed.deepep_wrapper": SimpleNamespace(
                                init_deepep_wrapper=init_deepep
                            )
                        },
                    ),
                ):
                    manager.start()
                if strategy == "auto":
                    init_deepep.assert_called_once_with(
                        config, factory.create_model_config.return_value
                    )
                else:
                    init_deepep.assert_not_called()
                factory.from_model_configs.assert_called_once()


class BackendManagerServiceStartTest(unittest.TestCase):
    """Preparation precedes listener startup and serving metrics activation."""

    def _manager_and_config(self):
        manager = BackendManager.__new__(BackendManager)
        manager._distributed_server = Mock()
        manager._distributed_server.get_nccl_comm_config.return_value = None
        manager._shutdown_requested = threading.Event()
        manager._service_draining = None
        manager._metrics_state_lock = threading.RLock()

        profiling = SimpleNamespace(log_file_backup_count=1)
        py_config = SimpleNamespace(
            profiling_debug_logging_config=profiling,
            server_config=SimpleNamespace(),
            parallelism_config=SimpleNamespace(world_size=1, local_rank=0),
            distribute_config=SimpleNamespace(dist_comm_timeout=1),
            model_args=object(),
            lora_config=SimpleNamespace(merge_lora=False),
            generate_env_config=object(),
            embedding_config=object(),
            quantization_config=object(),
            render_config=object(),
            eplb_config=object(),
            vit_config=object(),
            py_hw_kernel_config=SimpleNamespace(
                glm5_cp_opt=False, glm5_cp_defer_padded_scatter=False
            ),
        )

        engine_config = SimpleNamespace(
            pd_sep_config=SimpleNamespace(role_type=RoleType.PDFUSION),
            parallelism_config=SimpleNamespace(
                world_size=1, local_rank=0, role_type=RoleType.PDFUSION
            ),
            runtime_config=SimpleNamespace(
                fifo_scheduler_config=SimpleNamespace(max_context_batch_size=1)
            ),
            kv_cache_config=object(),
            profiling_debug_logging_config=profiling,
            moe_config=SimpleNamespace(
                use_deepep_moe=False, use_all_gather=False
            ),
            sp_config=SimpleNamespace(type=SpeculativeType.MTP),
            # Graph validation returns early when the master switch is off.
            hw_kernel_config=SimpleNamespace(
                enable_cuda_graph=False,
                generation_prefill_capture_token_buckets=[],
            ),
            concurrency_config=SimpleNamespace(concurrency_limit=1),
        )
        model_config = SimpleNamespace(expert_num=0, task_type=TaskType.LANGUAGE_MODEL)
        engine = SimpleNamespace(
            task_type=TaskType.LANGUAGE_MODEL, set_serving=Mock()
        )
        return manager, py_config, engine_config, model_config, engine

    def test_start_prepares_then_start_service_binds_listeners(self):
        """Every deployment is two-phase: start() prepares, start_service() binds."""
        manager, py_config, engine_config, model_config, engine = (
            self._manager_and_config()
        )
        events = []
        engine.start_service = Mock(side_effect=lambda: events.append("listeners"))
        engine.set_serving.side_effect = lambda serving: events.append("serving")
        with patch(
            "rtp_llm.server.backend_manager.EngineConfig.create",
            return_value=engine_config,
        ), patch(
            "rtp_llm.server.backend_manager.get_template_lifecycle"
        ), patch(
            "rtp_llm.server.backend_manager.get_world_info", return_value=None
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.create_model_config",
            return_value=model_config,
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.update_engine_config_from_model_config"
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.create_propose_model_config",
            return_value=None,
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.from_model_configs",
            return_value=engine,
        ) as create_engine:
            manager.py_env_configs = py_config
            manager.start()
            engine.start_service.assert_not_called()
            engine.set_serving.assert_not_called()
            manager.start_service()
            manager.start_service()

        create_engine.assert_called_once()
        # BackendManager forwards every call; LanguageCppEngine owns the
        # idempotence guard.
        self.assertEqual(engine.start_service.call_count, 2)
        self.assertEqual(events, ["listeners", "serving", "listeners", "serving"])

    def test_failed_service_start_does_not_mark_serving(self):
        manager, _, _, _, engine = self._manager_and_config()
        manager.engine = engine
        engine.start_service = Mock(side_effect=RuntimeError("listener failed"))
        with self.assertRaisesRegex(RuntimeError, "listener failed"):
            manager.start_service()
        engine.set_serving.assert_not_called()

    def test_start_rejects_embedding_in_deferred_template_mode(self):
        manager, py_config, engine_config, model_config, engine = (
            self._manager_and_config()
        )
        model_config.task_type = TaskType.DENSE_EMBEDDING
        with patch(
            "rtp_llm.server.backend_manager.EngineConfig.create",
            return_value=engine_config,
        ), patch(
            "rtp_llm.server.backend_manager.get_world_info", return_value=None
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.create_model_config",
            return_value=model_config,
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.update_engine_config_from_model_config"
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.create_propose_model_config",
            return_value=None,
        ), patch(
            "rtp_llm.server.backend_manager.ModelFactory.from_model_configs"
        ) as create_engine, patch(
            "rtp_llm.server.backend_manager.template_phase_active",
            return_value=True,
        ):
            manager.py_env_configs = py_config
            with self.assertRaisesRegex(RuntimeError, "does not support embedding"):
                manager.start()

        create_engine.assert_not_called()


class BackendManagerGcHardeningTest(unittest.TestCase):
    def test_serve_forever_aligns_full_gc_across_boundaries_and_restores_gc(self):
        manager = BackendManager.__new__(BackendManager)
        manager._shutdown_requested = MagicMock()
        manager._shutdown_requested.is_set.return_value = False
        wait_timeouts = []
        # 7 active loop iterations, then shutdown event signaled during wait on iter 8.
        wait_results = iter([False, False, False, False, False, False, False, True])

        def fake_wait(timeout=None):
            wait_timeouts.append(timeout)
            return next(wait_results)

        manager._shutdown_requested.wait.side_effect = fake_wait
        manager.stop = Mock()

        events = []
        # Initial=10.0 (next=300.0); 100.0 (idle); 299.96 (idle, clamps next sleep to 0.04s);
        # 305.0 (>=300 -> collect, next=600.0); 310.0 (no double-fire);
        # 600.0 (exact boundary -> collect, next=900.0);
        # 1205.0 (multi-interval skip -> single collect, next=1500.0); 1210.0 (no double-fire).
        wall_times = iter([10.0, 100.0, 299.96, 305.0, 310.0, 600.0, 1205.0, 1210.0])

        def record(name):
            def _fn(*args, **kwargs):
                events.append((name, args))

            return _fn

        with (
            patch(
                "rtp_llm.server.backend_manager.time.time",
                side_effect=lambda: next(wall_times),
            ),
            patch("rtp_llm.server.backend_manager.gc.isenabled", return_value=True),
            patch(
                "rtp_llm.server.backend_manager.gc.collect",
                side_effect=record("collect"),
            ) as mock_collect,
            patch(
                "rtp_llm.server.backend_manager.gc.freeze",
                side_effect=record("freeze"),
            ) as mock_freeze,
            patch(
                "rtp_llm.server.backend_manager.gc.disable",
                side_effect=record("disable"),
            ) as mock_disable,
            patch(
                "rtp_llm.server.backend_manager.gc.enable",
                side_effect=record("enable"),
            ) as mock_enable,
        ):
            manager.serve_forever()

        # Verify exact collect -> freeze -> disable startup ordering and full-GC cadence.
        self.assertEqual(
            events,
            [
                ("collect", ()),
                ("freeze", ()),
                ("disable", ()),
                ("collect", ()),
                ("collect", ()),
                ("collect", ()),
                ("enable", ()),
            ],
        )
        mock_freeze.assert_called_once()
        mock_disable.assert_called_once()
        mock_enable.assert_called_once()
        self.assertEqual(mock_collect.call_args_list, [(), (), (), ()])
        self.assertEqual(len(wait_timeouts), 8)
        self.assertAlmostEqual(wait_timeouts[0], 0.1, places=6)
        self.assertAlmostEqual(wait_timeouts[2], 0.04, places=6)
        manager.stop.assert_called_once()

    def test_serve_forever_preserves_initially_disabled_gc(self):
        for raise_in_loop in (False, True):
            with self.subTest(raise_in_loop=raise_in_loop):
                manager = BackendManager.__new__(BackendManager)
                manager._shutdown_requested = MagicMock()
                manager._shutdown_requested.is_set.return_value = False
                if raise_in_loop:
                    manager._shutdown_requested.wait.side_effect = RuntimeError(
                        "wait boom"
                    )
                else:
                    manager._shutdown_requested.wait.return_value = True
                manager.stop = Mock()

                events = []
                with (
                    patch(
                        "rtp_llm.server.backend_manager.time.time", return_value=10.0
                    ),
                    patch(
                        "rtp_llm.server.backend_manager.gc.isenabled",
                        return_value=False,
                    ),
                    patch(
                        "rtp_llm.server.backend_manager.gc.collect",
                        side_effect=lambda: events.append("collect"),
                    ),
                    patch(
                        "rtp_llm.server.backend_manager.gc.freeze",
                        side_effect=lambda: events.append("freeze"),
                    ),
                    patch(
                        "rtp_llm.server.backend_manager.gc.disable",
                        side_effect=lambda: events.append("disable"),
                    ),
                    patch("rtp_llm.server.backend_manager.gc.enable") as mock_enable,
                ):
                    if raise_in_loop:
                        with self.assertRaisesRegex(RuntimeError, "wait boom"):
                            manager.serve_forever()
                    else:
                        manager.serve_forever()

                self.assertEqual(events, ["collect", "freeze", "disable"])
                mock_enable.assert_not_called()

    def test_serve_forever_realigns_on_backward_wall_clock_jump(self):
        manager = BackendManager.__new__(BackendManager)
        manager._shutdown_requested = MagicMock()
        manager._shutdown_requested.is_set.return_value = False
        manager._shutdown_requested.wait.side_effect = [
            False,
            False,
            False,
            False,
            True,
        ]
        manager.stop = Mock()

        # Start at 500.0 (next=600.0); NTP step backward to 100.0 realigns next=300.0;
        # 250.0 (still before 300.0); 300.0 fires aligned full GC (next=600.0); 310.0 idle.
        wall_times = iter([500.0, 100.0, 250.0, 300.0, 310.0])
        with (
            patch(
                "rtp_llm.server.backend_manager.time.time",
                side_effect=lambda: next(wall_times),
            ),
            patch("rtp_llm.server.backend_manager.gc.isenabled", return_value=True),
            patch("rtp_llm.server.backend_manager.gc.collect") as mock_collect,
            patch("rtp_llm.server.backend_manager.gc.freeze"),
            patch("rtp_llm.server.backend_manager.gc.disable"),
            patch("rtp_llm.server.backend_manager.gc.enable") as mock_enable,
        ):
            manager.serve_forever()

        self.assertEqual(mock_collect.call_args_list, [(), ()])
        mock_enable.assert_called_once()
        manager.stop.assert_called_once()

    def test_serve_forever_restores_gc_when_loop_raises(self):
        manager = BackendManager.__new__(BackendManager)
        manager._shutdown_requested = MagicMock()
        manager._shutdown_requested.is_set.side_effect = RuntimeError("poll boom")
        manager.stop = Mock()

        with (
            patch("rtp_llm.server.backend_manager.time.time", return_value=10.0),
            patch("rtp_llm.server.backend_manager.gc.isenabled", return_value=True),
            patch("rtp_llm.server.backend_manager.gc.collect"),
            patch("rtp_llm.server.backend_manager.gc.freeze"),
            patch("rtp_llm.server.backend_manager.gc.disable"),
            patch("rtp_llm.server.backend_manager.gc.enable") as mock_enable,
        ):
            with self.assertRaisesRegex(RuntimeError, "poll boom"):
                manager.serve_forever()

        mock_enable.assert_called_once()


if __name__ == "__main__":
    unittest.main()
