import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.server_config_setup import set_parallelism_config
from rtp_llm.distribute.worker_info import HostInfo, WorldInfo
from rtp_llm.ops import EPLBConfig, RoleType, SpeculativeType, TaskType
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
        configs.distribute_config.world_info = WorldInfo(
            hosts=(
                HostInfo("127.0.0.1:31000", configs.server_config.worker_info_port_num),
            ),
            collective_master=("127.0.0.2", 29512),
        )
        from rtp_llm.models_py.distributed import pynccl_cp

        def check_cp_configuration(*args, **kwargs):
            self.assertTrue(pynccl_cp.enabled())

        with (
            patch.object(pynccl_cp, "_OPT_ENABLED", False),
            patch.object(backend_manager, "AccessLogger"),
            patch.object(backend_manager.kmonitor, "init"),
            patch.object(
                backend_manager,
                "init_distributed_environment",
                side_effect=check_cp_configuration,
            ) as initialize,
            patch.object(
                backend_manager,
                "update_worker_addrs",
                wraps=backend_manager.update_worker_addrs,
            ) as update,
            patch.object(
                backend_manager.ModelFactory,
                "create_model_config",
                side_effect=RuntimeError("stop before model loading"),
            ),
        ):
            manager = BackendManager(configs)
            with self.assertRaisesRegex(RuntimeError, "stop before model loading"):
                manager.start()
        initialize.assert_called_once_with(
            configs.parallelism_config,
            nccl_comm_config=manager._topology.get_nccl_comm_config(),
            nccl_init_port=29501,
            backend="nccl",
            collective_config=CollectiveConfig("nccl", False),
            timeout=configs.distribute_config.dist_comm_timeout,
        )
        self.assertIs(
            manager._topology.world_info, configs.distribute_config.world_info
        )
        self.assertEqual(manager._topology.world_info.master, ("127.0.0.1", 31000))
        self.assertEqual(
            initialize.call_args.kwargs["nccl_comm_config"].nccl_ip, "127.0.0.2"
        )
        stride = configs.server_config.worker_info_port_num
        self.assertEqual(
            update.call_args.args[0].worker_grpc_addrs,
            ["127.0.0.1:31001", f"127.0.0.1:{31001 + stride}"],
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
                manager._topology = Mock()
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
        manager._topology = Mock()
        manager._topology.get_nccl_comm_config.return_value = None
        manager._topology.get_world_info.return_value = None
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
            eplb_config=EPLBConfig(),
            vit_config=object(),
            py_hw_kernel_config=SimpleNamespace(glm5_cp_opt=False),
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

if __name__ == "__main__":
    unittest.main()
