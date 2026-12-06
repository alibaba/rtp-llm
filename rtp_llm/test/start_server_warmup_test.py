import asyncio
import multiprocessing
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from rtp_llm import start_backend_server, start_server
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.ops import RoleType
from rtp_llm.utils.backend_restart import RestartOutcome
from rtp_llm.utils.drain_flag import DrainFlag

_ENTRY_MODULES = (
    "rtp_llm.start_server",
    "rtp_llm.start_backend_server",
    "rtp_llm.start_frontend_server",
)

_CUTLASS_PATH_PROBE = """
import importlib
import os
import sys

needles = (
    os.path.join("nvidia_cutlass_dsl", "python_packages"),
    os.path.join("nvidia_cutlass_dsl", "dsl_packages"),
    "rtp-cutlass-dsl-",
)


def cutlass_entries():
    return {entry for entry in sys.path if any(n in entry for n in needles)}


before = cutlass_entries()
for module_name in sys.argv[1:]:
    importlib.import_module(module_name)
added = sorted(cutlass_entries() - before)
loaded_cutlass = "rtp_llm.models_py.utils.cutlass" in sys.modules
print(repr({"added": added, "loaded_cutlass": loaded_cutlass}))
raise SystemExit(1 if (added or loaded_cutlass) else 0)
"""


class ServiceDrainingPropagationTest(unittest.TestCase):
    def test_each_launch_passes_a_fresh_event_to_all_process_groups(self):
        configs = PyEnvConfigs()
        configs.parallelism_config.dp_size = 1
        # Without in-place restart every process group shares the instance's event.
        configs.server_config.engine_restart_limit = 0
        with ExitStack() as stack:
            for name in (
                "init_controller",
                "_sync_server_shutdown_timeout",
                "_setup_startup_warmup_health_gate",
                "_mark_startup_warmup_health_gate_ready",
            ):
                stack.enter_context(patch.object(start_server, name))
            manager_class = stack.enter_context(
                patch.object(start_server, "ProcessManager")
            )
            starters = [
                stack.enter_context(patch.object(start_server, name))
                for name in (
                    "start_backend_server_impl",
                    "start_frontend_server_impl",
                    "start_dash_sc_server_impl",
                )
            ]
            vit = stack.enter_context(
                patch.object(start_server, "start_vit_server_impl")
            )
            previous = None
            for role in (RoleType.PDFUSION, RoleType.PDFUSION, RoleType.VIT):
                configs.role_config.role_type = role
                start_server.start_server(configs)
                manager_class.return_value.request_failure_shutdown.assert_not_called()
                event = manager_class.call_args.kwargs["service_draining"]
                # multiprocessing.Event.set() hangs once a waiter was killed.
                self.assertIsInstance(event, DrainFlag)
                self.assertIsNot(event, previous)
                self.assertFalse(event.is_set())
                if role == RoleType.VIT:
                    self.assertIs(vit.call_args.args[2], event)
                else:
                    for starter in starters:
                        self.assertIs(starter.call_args.args[3], event)
                event.set()
                previous = event


class StartupBackendReadinessTest(unittest.TestCase):
    def test_restart_waits_for_each_backend_generation(self):
        config = SimpleNamespace(
            parallelism_config=SimpleNamespace(
                world_size=1, local_world_size=1, world_rank=0
            ),
            server_config=SimpleNamespace(
                engine_restart_limit=2,
                engine_restart_heartbeat_timeout_s=10,
                startup_health_check_timeout=30,
            ),
        )
        lengths = iter((4096, 8192))

        def spawn_backend(*args):
            status = {}

            def check_ready():
                status["max_seq_len"] = next(lengths)
                return True

            return Mock(), check_ready, status

        with patch.object(
            start_server, "_spawn_backend_process", side_effect=spawn_backend
        ):
            restarter = start_server._create_backend_restarter(
                None, config, Mock(shutdown_requested=False), None, DrainFlag()
            )
            self.addCleanup(restarter.coordinator.close)
            for _ in range(2):
                outcome, _ = restarter._start_generation()
                self.assertEqual(outcome, RestartOutcome.RESTARTED)
                self.assertIsNone(restarter._after_ready)

    def test_glm5_warmup_must_complete_before_the_gate_opens(self):
        config = PyEnvConfigs()
        config.role_config.role_type = RoleType.PREFILL
        config.model_args.model_type = "glm_5"
        config.runtime_config.warm_up = True
        config.runtime_config.model_warm_up = True
        config.server_config.engine_restart_limit = 0
        for succeeds in (True, False):
            with self.subTest(succeeds=succeeds), ExitStack() as stack:
                for name in (
                    "init_controller",
                    "_sync_server_shutdown_timeout",
                    "start_backend_server_impl",
                    "start_frontend_server_impl",
                    "start_dash_sc_server_impl",
                ):
                    stack.enter_context(patch.object(start_server, name))
                stack.enter_context(
                    patch.object(
                        start_server, "_setup_startup_warmup_health_gate", return_value="gate"
                    )
                )
                manager = stack.enter_context(
                    patch.object(start_server, "ProcessManager")
                ).return_value
                manager.shutdown_requested = False
                mark_ready = stack.enter_context(
                    patch.object(start_server, "_mark_startup_warmup_health_gate_ready")
                )

                async def warmup(configs):
                    manager.run_health_checks.assert_called_once()
                    mark_ready.assert_not_called()
                    if not succeeds:
                        raise RuntimeError("warmup failed")

                run = stack.enter_context(
                    patch.object(start_server, "_run_startup_real_warmup_grpc", side_effect=warmup)
                )
                start_server.start_server(config)
                run.assert_awaited_once_with(config)
                if succeeds:
                    mark_ready.assert_called_once_with("gate")
                    manager.request_failure_shutdown.assert_not_called()
                else:
                    mark_ready.assert_not_called()
                    manager.request_failure_shutdown.assert_called_once()

    def test_backend_ranks_report_resolved_model_length(self):
        from unittest.mock import Mock

        readers = []
        for _ in range(2):
            reader, writer = multiprocessing.Pipe(duplex=False)
            self.addCleanup(reader.close)
            readers.append(reader)
            start_backend_server._send_pipe_status(
                writer, "success", "ready", max_seq_len=4096
            )
        process = Mock(exitcode=None)
        process.is_alive.return_value = True
        self.assertEqual(
            start_backend_server._wait_for_ranks_startup(
                [process, process], readers, 2
            ),
            4096,
        )

    def test_single_stage_dp_ranks_pass_startup_warmup_gate(self):
        for world_size in (2, 3, 4):
            for world_rank in range(world_size):
                with self.subTest(world_size=world_size, world_rank=world_rank):
                    config = SimpleNamespace(
                        parallelism_config=SimpleNamespace(
                            pp_size=1,
                            dp_size=world_size,
                            tp_size=1,
                            world_size=world_size,
                            world_rank=world_rank,
                        ),
                        runtime_config=SimpleNamespace(
                            warm_up=True, model_warm_up=True
                        ),
                        role_config=SimpleNamespace(role_type=RoleType.PREFILL),
                        model_args=SimpleNamespace(model_type="qwen_3"),
                    )
                    self.assertTrue(
                        start_server._is_startup_real_warmup_entry_rank(config)
                    )
                    self.assertFalse(
                        start_server._should_run_startup_real_warmup(config)
                    )
                    config.model_args.model_type = "deepseek_v4"
                    self.assertFalse(start_server._should_run_startup_real_warmup(config))
                    config.model_args.model_type = "glm_5"
                    self.assertTrue(start_server._should_run_startup_real_warmup(config))

    def test_warmup_entry_rank_preserves_pp_and_tp_boundaries(self):
        for pp_size, world_rank, expected in (
            (1, 0, True),
            (1, 1, False),
            (1, 2, True),
            (2, 0, True),
            (2, 2, True),
            (2, 4, False),
            (2, 5, False),
            (2, 6, False),
        ):
            with self.subTest(pp_size=pp_size, world_rank=world_rank):
                config = SimpleNamespace(
                    parallelism_config=SimpleNamespace(
                        pp_size=pp_size,
                        dp_size=2,
                        tp_size=2,
                        world_size=pp_size * 4,
                        world_rank=world_rank,
                    )
                )
                self.assertEqual(
                    start_server._is_startup_real_warmup_entry_rank(config),
                    expected,
                )

    def test_glm_warmup_uses_the_workers_input_limit(self):
        worker = AsyncMock()
        for address, limit, expected in (("dp0", 11, [2, 4, 8, 11]), ("dp1", 1, [1])):
            worker.get_worker_status.return_value = SimpleNamespace(max_warmup_input_tokens=limit)
            lengths = asyncio.run(start_server._get_startup_real_warmup_input_lens(worker, address, 60))
            self.assertEqual(lengths, expected)
            worker.get_worker_status.assert_awaited_with(address, 60, include_warmup_input_limit=True)

        worker.get_worker_status.return_value = SimpleNamespace(max_warmup_input_tokens=0)
        with self.assertRaises(ValueError):
            asyncio.run(start_server._get_startup_real_warmup_input_lens(worker, "dp1", 60))

    def test_glm_warmup_skips_size_errors_only_if_worker_can_serve(self):
        config = PyEnvConfigs()
        config.model_args.model_type = "glm_5"
        too_long = ExceptionType.LONG_PROMPT_ERROR
        kv_limit = ExceptionType.EXCEEDS_KV_CACHE_MAX_LEN
        execution_error = ExceptionType.EXECUTION_EXCEPTION
        for failures, expected_error in (
            ({4: too_long, 8: kv_limit}, None),
            ({2: too_long, 4: too_long, 8: kv_limit}, kv_limit),
            ({4: execution_error}, execution_error),
        ):
            with self.subTest(failures=failures), patch.object(
                start_server, "_get_startup_real_warmup_grpc_addresses",
                return_value=["dp0"],
            ), patch("rtp_llm.cpp.model_rpc.model_rpc_client.ModelRpcClient") as clients:
                worker = clients.return_value
                worker.get_worker_status = AsyncMock(
                    return_value=SimpleNamespace(max_warmup_input_tokens=8)
                )
                worker.close = AsyncMock()
                attempted = []

                async def warmup(address, length, request_id, timeout_s):
                    self.assertEqual(address, "dp0")
                    self.assertGreater(request_id, 0)
                    self.assertGreater(timeout_s, 0)
                    attempted.append(length)
                    if length in failures:
                        raise FtRuntimeException(failures[length], "warmup request failed")

                worker.run_startup_prefill_warmup = AsyncMock(side_effect=warmup)
                run = start_server._run_startup_real_warmup_grpc(config)
                if expected_error is None:
                    asyncio.run(run)
                    self.assertEqual(attempted, [2, 4, 8])
                else:
                    with self.assertRaises(FtRuntimeException) as raised:
                        asyncio.run(run)
                    self.assertEqual(raised.exception.exception_type, expected_error)
                worker.close.assert_awaited_once()


class StartServerImportTest(unittest.TestCase):
    def test_entry_imports_do_not_setup_cutlass_import_path(self):
        result = subprocess.run(
            [sys.executable, "-c", _CUTLASS_PATH_PROBE, *_ENTRY_MODULES],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"importing {_ENTRY_MODULES} changed the CUTLASS sys.path "
            f"delta to {result.stdout.strip()}:\n{result.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
