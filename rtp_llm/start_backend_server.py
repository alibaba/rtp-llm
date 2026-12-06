import logging
import multiprocessing
import os
import signal
import sys
import time
import traceback
from contextlib import suppress
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import List, Optional

import torch
from setproctitle import setproctitle

CUR_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(str(CUR_PATH), ".."))
from rtp_llm.config.log_config import setup_logging
from rtp_llm.config.py_config_modules import PyEnvConfigs, resolve_engine_restart_limit
from rtp_llm.config.server_config_setup import (
    configure_kv_cache_event_host_ip_port,
    finalize_rank_local_deepep_internode,
    load_gpu_nic_affinity,
    set_parallelism_config,
    setup_cuda_device_and_accl_env,
)
from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.models_py.kernel_tuning import configure_kernel_tuning
from rtp_llm.utils.concurrency_controller import (
    ConcurrencyController,
    set_global_controller,
)
from rtp_llm.utils.jit_cache_env import LocalJitDirectoryError
from rtp_llm.utils.oom_diag import install_oom_dump
from rtp_llm.utils.process_lifecycle import arm_parent_death_sigkill
from rtp_llm.ops import RoleType
from rtp_llm.utils.prefill_watchdog import PrefillWatchdog
from rtp_llm.utils.process_manager import ProcessManager
from rtp_llm.utils.scr.template_utils import (
    ScrParticipantManifest,
)
from rtp_llm.utils.scr.template_utils import (
    arrive_scr_template_barrier as arrive_scr_checkpoint_barrier,
)
from rtp_llm.utils.scr.template_utils import register_for_scr, template_phase_active
from rtp_llm.utils.signal_guard import ignore_sigpipe
from rtp_llm.utils.util import copy_gemm_config

setup_logging()


def _install_hot_hook_runtime(role: str, py_env_configs) -> None:
    """Install the hot hook runtime from the parsed config.

    The single switch is the hot-hook config path (--hot_hook_config /
    RTP_HOT_HOOK_CONFIG): a non-empty path pointing at a loadable JSON enables
    the runtime; no path means no install.
    """
    try:
        from rtp_llm.utils.hot_hook_runtime import install_from_config

        config_path = py_env_configs.hot_hook_config.config_path
        if config_path and install_from_config(config_path):
            logging.info(
                "RTP hot hook runtime installed for %s (config=%s)", role, config_path
            )
    except Exception as e:
        logging.error("failed to install RTP hot hook runtime for %s: %s", role, e)


def _send_pipe_status(
    pipe_writer,
    status: str,
    message: str,
    error_trace: str = "",
    max_seq_len: Optional[int] = None,
):
    if pipe_writer is None:
        return
    try:
        pipe_writer.send(
            {
                "status": status,
                "message": message,
                "traceback": error_trace,
                "max_seq_len": max_seq_len,
            }
        )
        pipe_writer.close()
    except Exception as e:
        logging.warning(f"Failed to send status via pipe: {e}")


def _register_scr_resources(backend_manager, py_env_configs):
    """Install the optional Epsilon worker hooks after engine initialization.

    This is deliberately rank-local.  The control plane owns the complete
    dump/restore lifecycle; RTP-LLM only publishes optional KV-cache and
    before-checkpoint registration hints to Epsilon.
    """

    if not template_phase_active() or backend_manager is None:
        return None

    try:
        engine = backend_manager.engine
        local_rank = int(py_env_configs.parallelism_config.local_rank)
        registered = register_for_scr(
            engine,
            local_rank=local_rank,
        )
        if not registered:
            logging.warning(
                "sCR/Epsilon registration was not ready on local rank %s; "
                "controller fallback remains available",
                local_rank,
            )
        return engine
    except Exception:
        # SCR is optional and must never turn a normal model startup failure
        # into a process-wide outage.
        logging.exception("failed to initialize sCR worker integration")
        return None


def _start_scr_rank_arrival(backend_manager, py_env_configs, scr_manifest=None):
    """Synchronously announce this CUDA rank's pre-service safe point."""

    if not template_phase_active() or backend_manager is None:
        return None
    try:
        pc = py_env_configs.parallelism_config
        # The launcher freezes the quorum before spawning, so a rank that
        # reaches the barrier without a manifest has no slot to claim.
        if scr_manifest is None:
            raise RuntimeError(
                "sCR phase is active but no participant manifest was provided"
            )
        rank_key = str(pc.world_rank)
        worker_id = scr_manifest.worker_id("backend_rank", rank_key)
        worker_num = scr_manifest.worker_num
        logging.info(
            "sCR rank arrival mapping resolved: local_rank=%s worker_id=%s "
            "worker_num=%s phase=%s",
            pc.local_rank,
            worker_id,
            worker_num,
            os.environ.get("SCR_PHASE", ""),
        )
        result = arrive_scr_checkpoint_barrier(
            worker_id=worker_id,
            worker_num=worker_num,
            fail_closed=True,
        )
        logging.info(
            "sCR backend rank reached pre-service arrival worker_id=%d worker_num=%d result=%r",
            worker_id,
            worker_num,
            result,
        )
        return result
    except Exception:
        # Once the external controller has selected a template phase, a
        # participant that failed to arrive must not bind listeners and create
        # an incomplete template. SCR-disabled/inactive startup never enters
        # this branch and remains fail-open.
        logging.exception("failed to start sCR snapshot-barrier arrival")
        raise


def _start_scr_manager_arrival(scr_manifest):
    """Synchronously announce the manager's pre-service safe point."""

    if scr_manifest is None or not template_phase_active():
        return None
    worker_id = scr_manifest.worker_id("backend_manager", "0")
    result = arrive_scr_checkpoint_barrier(
        worker_id=worker_id,
        worker_num=scr_manifest.worker_num,
        fail_closed=True,
    )
    logging.info(
        "sCR backend manager reached pre-service arrival worker_id=%d worker_num=%d result=%r",
        worker_id,
        scr_manifest.worker_num,
        result,
    )
    return result


def local_rank_start(
    global_controller: ConcurrencyController,
    py_env_configs: PyEnvConfigs,
    world_rank: int = 0,
    pipe_writer=None,
    expected_parent_pid: Optional[int] = None,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
    prefill_progress_slot: Optional[str] = None,
):
    """Start local rank with proper signal handling for graceful shutdown"""
    if expected_parent_pid is not None:
        arm_parent_death_sigkill(expected_parent_pid)
    py_env_configs.runtime_config.prefill_progress_slot = prefill_progress_slot or ""
    _install_hot_hook_runtime(f"backend_rank_{world_rank}", py_env_configs)
    backend_manager = None
    logging.info(f"[PROCESS_START]Start local rank process")

    def signal_handler(signum, frame):
        if service_draining is not None:
            service_draining.set()
        logging.info(
            f"Local rank received signal {signum}, shutting down gracefully..."
        )
        try:
            backend_manager.request_shutdown()
        except Exception as e:
            logging.error(f"Error during backend manager shutdown: {e}")

    copy_gemm_config()

    try:
        set_parallelism_config(
            py_env_configs.parallelism_config,
            world_rank,
            py_env_configs.prefill_cp_config,
        )
        finalize_rank_local_deepep_internode(
            py_env_configs.moe_config,
            py_env_configs.deep_ep_config,
            py_env_configs.parallelism_config,
        )
        local_rank = py_env_configs.parallelism_config.local_rank
        py_env_configs.server_config.set_local_rank(local_rank)
        py_env_configs.distribute_config.set_local_rank(local_rank)
        configure_kv_cache_event_host_ip_port(py_env_configs)
        setup_cuda_device_and_accl_env(local_rank)
        configure_kernel_tuning(py_env_configs.kernel_tuning_config)
        if py_env_configs.parallelism_config.world_size > 1:
            setproctitle(f"rtp_llm_rank-{local_rank}")
        set_global_controller(global_controller)
        install_oom_dump()
        from rtp_llm.server.backend_manager import BackendManager

        backend_manager = BackendManager(
            py_env_configs, service_draining=service_draining
        )
        # Phase 1: build the engine and KV cache.  Listeners stay closed.
        backend_manager.start()
        # Defer these handlers until model loading completes.
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)
        ignore_sigpipe("after engine startup")
        # The model and its KV-cache allocations now exist. Registration adds
        # rank-local hints to the controller's whole-process snapshot. The
        # required checkpoint rendezvous is the barrier below.
        _register_scr_resources(backend_manager, py_env_configs)

        # Every deployment passes the same startup barrier point.  It is a
        # no-op unless the SCR controller selected a template phase, in which
        # case this rank blocks here until the dump is complete.
        _start_scr_rank_arrival(
            backend_manager, py_env_configs, scr_manifest=scr_manifest
        )
        # Phase 2: start workers and transports, then bind listeners.
        backend_manager.start_service()

        logging.info("Backend server initialized successfully, sending ready status")
        _send_pipe_status(
            pipe_writer,
            "success",
            f"Backend server started successfully on rank {py_env_configs.parallelism_config.local_rank}",
            max_seq_len=int(backend_manager.engine.config.max_seq_len),
        )
        pipe_writer = None  # success closed it

        logging.info("Entering service loop to keep backend_manager alive")
        backend_manager.serve_forever()

    except BaseException as e:
        if service_draining is not None:
            service_draining.set()
        error_msg = f"start server error: {e}"
        error_trace = traceback.format_exc()
        logging.error(f"{error_msg}, trace: {error_trace}")

        _send_pipe_status(pipe_writer, "failed", error_msg, error_trace)
        raise


def _get_local_world_size(py_env_configs: PyEnvConfigs) -> int:
    """Calculate local world size based on environment and hardware"""
    world_size = py_env_configs.parallelism_config.world_size
    local_world_size = min(torch.cuda.device_count(), world_size)
    if "LOCAL_WORLD_SIZE" in os.environ:
        logging.info(
            f"multi rank starts with local world size specified in env: {os.environ['LOCAL_WORLD_SIZE']}"
        )
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    else:
        logging.info(
            f"multi rank starts with default local world size: {local_world_size}, "
            f"device count = {torch.cuda.device_count()}, world size = {world_size}"
        )
    os.environ["LOCAL_WORLD_SIZE"] = str(local_world_size)
    return local_world_size


def _get_cuda_device_list() -> List[str]:
    """Get CUDA device list from environment or hardware detection"""
    cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    return (
        cuda_devices.split(",")
        if cuda_devices is not None
        else [str(i) for i in range(torch.cuda.device_count())]
    )


def _validate_dp_configuration(py_env_configs: PyEnvConfigs):
    """Validate data parallelism configuration"""
    pc = py_env_configs.parallelism_config
    if pc.dp_size > 1:
        layout = RankLayout.from_parallelism_config(pc)
        coord = layout.coord_of(pc.world_rank)
        if coord.tp != 0:
            raise ValueError(
                "data-parallel launcher must start at tp_rank 0, got "
                f"world_rank={pc.world_rank}, tp_rank={coord.tp}, "
                f"tp_size={pc.tp_size}, dp_size={pc.dp_size}, pp_size={pc.pp_size}"
            )


def _create_rank_processes(
    global_controller: ConcurrencyController,
    py_env_configs: PyEnvConfigs,
    ctx,
    processes: List[BaseProcess],
    rank_pipe_readers: List[Connection],
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
    prefill_watchdog=None,
):
    """Create and start rank processes. Each proc is appended before start() so a
    mid-loop abort still leaves every spawned object in the caller's list; teardown
    guards proc.pid to skip any that never started."""
    pc = py_env_configs.parallelism_config
    local_world_size = (
        pc.local_world_size
        if scr_manifest is not None
        else _get_local_world_size(py_env_configs)
    )
    cuda_device_list = _get_cuda_device_list()
    _validate_dp_configuration(py_env_configs)

    parent_pid = os.getpid()
    for world_rank in range(pc.world_rank, pc.world_rank + local_world_size):
        slot_path = None
        if prefill_watchdog is not None:
            try:
                slot_path = prefill_watchdog.create_slot(world_rank)
            except OSError as error:
                logging.warning("Cannot monitor Prefill rank %s: %s", world_rank, error)
        reader, writer = ctx.Pipe(duplex=False)
        rank_pipe_readers.append(reader)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(cuda_device_list)
        os.environ["WORLD_RANK"] = str(world_rank)
        proc = ctx.Process(
            target=local_rank_start,
            args=(
                global_controller,
                py_env_configs,
                world_rank,
                writer,
                parent_pid,
                service_draining,
                scr_manifest,
                slot_path,
            ),
            name=f"rank-{world_rank}",
        )
        processes.append(proc)
        try:
            proc.start()
        finally:
            writer.close()
        if prefill_watchdog is not None:
            try:
                prefill_watchdog.register_process(world_rank, proc.pid)
            except OSError as error:
                logging.warning(
                    "Cannot identify Prefill rank %s: %s", world_rank, error
                )


def _close_readers(readers: List[Connection]) -> None:
    for reader in readers:
        with suppress(Exception):
            reader.close()


def _wait_for_ranks_startup(
    processes: List[BaseProcess],
    rank_pipe_readers: List[Connection],
    local_world_size: int,
    startup_timeout: int = 3600,
):
    """
    Wait for all ranks to report startup status via pipe.

    Args:
        processes: List of rank processes
        rank_pipe_readers: List of pipe readers for each rank
        local_world_size: Total number of ranks
        startup_timeout: Startup health check timeout in seconds

    Raises:
        Exception: If any rank fails to start or times out
    """
    logging.info(
        f"Waiting for all {local_world_size} ranks to report startup status..."
    )

    # Track which ranks have reported
    ranks_received = [False] * local_world_size
    max_seq_len = None
    poll_timeout = 0.5  # seconds per poll
    max_wait_time = max(3600, int(startup_timeout or 3600))
    start_time = time.time()

    try:
        # Wait for all ranks to report or until timeout/failure
        while not all(ranks_received):
            current_time = time.time()
            elapsed_time = current_time - start_time

            # Check if timeout
            if elapsed_time > max_wait_time:
                raise Exception(f"Ranks startup timeout: {elapsed_time:.1f}s")

            # Check if all processes are still alive
            for proc_idx, proc in enumerate(processes):
                if not proc.is_alive() or proc.exitcode is not None:
                    logging.error("At least one process died, terminating wait")
                    raise Exception(
                        f"Rank {proc_idx} process died unexpectedly with exit code {proc.exitcode} is_alive: {proc.is_alive()}"
                    )

            # Check each reader for available data
            for i, reader in enumerate(rank_pipe_readers):
                if ranks_received[i]:
                    continue

                # The try only guards poll/recv: a failed status must raise
                # below, outside any handler that could swallow it.
                try:
                    if not reader.poll(timeout=poll_timeout):
                        continue
                    data = reader.recv()
                except EOFError:
                    # Pipe closed unexpectedly (process died)
                    error_msg = (
                        f"Rank {i}: Pipe closed unexpectedly (process may have died)"
                    )
                    logging.error(error_msg)
                    raise Exception(error_msg)
                except Exception as e:
                    logging.error(f"Failed to receive status from rank {i}: {e}")
                    raise
                ranks_received[i] = True
                if data.get("status") == "success":
                    if i == 0:
                        max_seq_len = data.get("max_seq_len")
                    logging.info(
                        f"Rank {i} started successfully: {data.get('message', '')}"
                    )
                else:
                    error_msg = data.get("message", "Unknown error")
                    traceback_info = data.get("traceback", "")
                    if traceback_info:
                        logging.error(f"Rank {i} traceback: {traceback_info}")
                    raise Exception(f"Rank {i} startup failed: {error_msg}")
            if all(ranks_received):
                break
            time.sleep(5)

        logging.info(f"All {local_world_size} ranks started successfully")
        return max_seq_len
    finally:
        _close_readers(rank_pipe_readers)


def multi_rank_start(
    global_controller: ConcurrencyController,
    py_env_configs: PyEnvConfigs,
    pipe_writer=None,
    cleanup=None,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    """Start multi-rank backend server with proper process management"""
    ctx = multiprocessing.get_context("spawn")
    processes, rank_pipe_readers = [], []
    prefill_watchdog = None
    if (
        not py_env_configs.distribute_config.fake_gang_env
        and py_env_configs.role_config.role_type == RoleType.PREFILL
        and py_env_configs.model_args.model_type == "glm_5"
    ):
        config = py_env_configs.server_config
        prefill_watchdog = PrefillWatchdog.from_config(
            config.prefill_stall_thresholds,
            config.prefill_core_dir,
            config.prefill_gpu_core,
            config.prefill_core_timeout_s,
        )
    try:
        if scr_manifest is not None and py_env_configs.distribute_config.fake_gang_env:
            raise ValueError("FAKE_GANG_ENV cannot participate in an SCR template")
        _create_rank_processes(
            global_controller,
            py_env_configs,
            ctx,
            processes,
            rank_pipe_readers,
            service_draining,
            scr_manifest,
            prefill_watchdog,
        )
        local_world_size = len(processes)

        if py_env_configs.distribute_config.fake_gang_env:
            # Test-only path: returning releases the manager, which publishes one
            # last snapshot; the caller-owned ranks keep serving from the local tree.
            _close_readers(rank_pipe_readers)
            return processes

        # Ranks report ready only after Epsilon releases the entire process
        # tree. The manager must arrive while the ranks are still waiting.
        _start_scr_manager_arrival(scr_manifest)
        try:
            startup_timeout = py_env_configs.server_config.startup_health_check_timeout
        except AttributeError:
            startup_timeout = 3600
        max_seq_len = _wait_for_ranks_startup(
            processes,
            rank_pipe_readers,
            local_world_size,
            startup_timeout=startup_timeout,
        )

        manager = ProcessManager(
            shutdown_timeout=py_env_configs.server_config.shutdown_timeout,
            monitor_interval=py_env_configs.server_config.monitor_interval,
            allow_defer_first_sigterm=True,
            pre_exit_cleanup=cleanup,
            prefill_watchdog=prefill_watchdog,
            service_draining=service_draining,
        )
        manager.set_processes(processes, shutdown_group="backend")
        _send_pipe_status(
            pipe_writer,
            "success",
            f"All {local_world_size} backend ranks started successfully",
            max_seq_len=max_seq_len,
        )
        pipe_writer = None  # success closed it; a later abort speaks via exit code
    except BaseException as e:
        if service_draining is not None:
            service_draining.set()
        if prefill_watchdog is not None:
            try:
                prefill_watchdog.close()
            except Exception:
                logging.exception("Failed to clean up the Prefill watchdog")
        error_msg = str(e) or type(e).__name__
        error_trace = traceback.format_exc()
        logging.error(f"Multi-rank startup failed: {error_msg}")

        # Report failure via external pipe
        _send_pipe_status(pipe_writer, "failed", error_msg, error_trace)

        _close_readers(rank_pipe_readers)

        # Terminate all processes if any rank failed
        logging.error("Terminating all ranks due to startup failures")
        for proc in processes:
            if proc.pid is not None and proc.is_alive():
                proc.terminate()

        # timeout join + kill to avoid terminate failed
        for proc in processes:
            if proc.pid is None:
                continue
            proc.join(timeout=5)
            if proc.is_alive():
                logging.warning(f"Force killing process {proc.name} (pid={proc.pid})")
                proc.kill()
                proc.join(timeout=2)

        alive_procs = [p for p in processes if p.pid is not None and p.is_alive()]
        if alive_procs:
            logging.error(f"{len(alive_procs)} processes still alive after kill")
            if cleanup:
                try:
                    cleanup()  # JitCacheManager.stop() is bounded.
                except Exception:
                    logging.exception("JIT cache cleanup failed before hard exit")
            os._exit(1)
        if isinstance(e, Exception):
            raise Exception(f"Multi-rank startup failed: {error_msg}") from e
        raise

    # After successful startup, monitor processes
    manager.monitor_and_release_processes()

    return processes


def start_backend_server(
    global_controller: ConcurrencyController,
    py_env_configs: PyEnvConfigs,
    pipe_writer=None,
    expected_parent_pid: Optional[int] = None,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    # The debug-load path runs inline; only a spawned manager has a parent guard.
    if expected_parent_pid is not None:
        arm_parent_death_sigkill(expected_parent_pid)
        if resolve_engine_restart_limit(py_env_configs) > 0:
            # Lead a process group the ranks inherit, so start_server can kill this
            # whole generation with one killpg before restarting it.
            os.setpgid(0, 0)

    # Startup window only: turn SIGTERM/SIGINT into an exception so the teardown
    # below runs (a defaulted SIGTERM would kill the process with no cleanup);
    # local_rank_start / ProcessManager install the runtime handlers later.
    def abort(signum, frame):
        if service_draining is not None:
            service_draining.set()
        # A second signal must kill immediately, not be swallowed by teardown.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        raise KeyboardInterrupt(f"signal {signum} during startup")

    signal.signal(signal.SIGTERM, abort)
    signal.signal(signal.SIGINT, abort)

    logging.info(f"[PROCESS_START]Start backend server process")
    setproctitle("rtp_llm_backend_server")
    os.makedirs("logs", exist_ok=True)
    load_gpu_nic_affinity()

    pc = py_env_configs.parallelism_config
    if scr_manifest is not None:
        # Keep the launcher topology authoritative even with multiple visible GPUs.
        os.environ["LOCAL_WORLD_SIZE"] = str(pc.local_world_size)
    if not torch.cuda.is_available():
        if scr_manifest is not None and pc.local_world_size > 1:
            raise RuntimeError(
                "SCR backend manifest requires multiple local ranks, but CUDA is unavailable"
            )
        return local_rank_start(
            global_controller,
            py_env_configs,
            pc.world_rank,
            pipe_writer,
            service_draining=service_draining,
            scr_manifest=scr_manifest,
        )

    if (
        scr_manifest is None
        and pc.world_size % torch.cuda.device_count() != 0
        and pc.world_size > torch.cuda.device_count()
    ):
        raise Exception(
            f"result: {pc.world_size % torch.cuda.device_count()} \
            not support WORLD_SIZE {pc.world_size} for {torch.cuda.device_count()} local gpu"
        )

    manager = None
    try:
        try:
            from rtp_llm.utils.jit_cache_manager import start_from_config

            manager = start_from_config(py_env_configs.jit_config)
        except LocalJitDirectoryError:
            raise
        except Exception:  # cold start; a signal instead unwinds to the finally
            logging.exception("JIT_CACHE_FAIL_OPEN: setup failed; cold start")
        multi_rank = (
            "backend_manager:0" in scr_manifest.participant_ids
            if scr_manifest is not None
            else torch.cuda.device_count() > 1 and pc.world_size > 1
        )
        if multi_rank:
            return multi_rank_start(
                global_controller,
                py_env_configs,
                pipe_writer,
                cleanup=manager.stop if manager else None,
                service_draining=service_draining,
                scr_manifest=scr_manifest,
            )
        return local_rank_start(
            global_controller,
            py_env_configs,
            pc.world_rank,
            pipe_writer,
            service_draining=service_draining,
            scr_manifest=scr_manifest,
        )
    finally:
        if manager:
            manager.stop()
