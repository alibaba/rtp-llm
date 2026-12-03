import logging
import math
import multiprocessing
import os
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from typing import Iterator, Optional

# RTP_DUMMY_SERVE=1: serve the zero-GPU dummy health server instead of the
# engine so a Whale pod stays alive as a dev container without loading any
# model. The check must run before the torch import below; the dummy server
# is stdlib-only. See rtp_llm/utils/dummy_health_server.py.
if os.environ.get("RTP_DUMMY_SERVE", "").strip().lower() in ("1", "true"):
    from rtp_llm.utils.dummy_health_server import run_dummy_server

    raise SystemExit(run_dummy_server())

import requests
import torch

from rtp_llm.utils.time_util import timer_wrapper
from rtp_llm.utils.util import str_to_bool

CUR_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(str(CUR_PATH), ".."))

from rtp_llm.config.log_config import setup_logging
from rtp_llm.config.py_config_modules import PyEnvConfigs, resolve_engine_restart_limit
from rtp_llm.config.server_config_setup import (
    load_gpu_nic_affinity,
    setup_and_configure_server,
)
from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.ops import RoleType, SpeculativeType, VitSeparation
from rtp_llm.server.server_args.server_args import setup_args
from rtp_llm.utils.backend_restart import ShutdownRequested
from rtp_llm.utils.concurrency_controller import init_controller
from rtp_llm.utils.drain_flag import DrainFlag
from rtp_llm.utils.process_manager import (
    DEFER_FIRST_SIGTERM_ENV,
    DEFER_FIRST_SIGTERM_SECONDS_ENV,
    DEFER_FIRST_SIGTERM_VALUE,
    ProcessManager,
)
from rtp_llm.utils.scr.template_utils import ScrParticipantManifest
from rtp_llm.utils.scr.template_utils import (
    arrive_scr_template_barrier as arrive_scr_checkpoint_barrier,
)
from rtp_llm.utils.scr.template_utils import (
    build_scr_participant_manifest,
    get_scr_barrier_return_time,
    template_phase_active,
)
from rtp_llm.utils.signal_guard import ignore_sigpipe
from rtp_llm.utils.warmup import configure_warmup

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


STARTUP_WARMUP_HEALTH_GATE_FILE_ENV = "RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE"
STARTUP_REAL_WARMUP_MIN_TOKEN_LEN = 2
STARTUP_REAL_WARMUP_TIMEOUT_S = 600.0
STARTUP_REAL_WARMUP_MAX_NEW_TOKENS = 1
STARTUP_REAL_WARMUP_TOKEN_ID = 100


def _build_scr_participant_manifest(
    py_env_configs: PyEnvConfigs,
) -> ScrParticipantManifest | None:
    """Freeze the Epsilon quorum for all participating processes in this Pod.

    Worker IDs are Pod-local. The controller must scope each rendezvous to a
    single Pod, including when a deployment has multiple Pods.
    """

    # A feature-enabled normal serving process must not enter a template
    # rendezvous or advertise participants before the controller selects a
    # checkpoint/restore phase.
    role = py_env_configs.role_config.role_type
    # A standalone ViT Pod owns its own listeners and never enters Epsilon.
    if role == RoleType.VIT or not template_phase_active():
        return None

    participants: list[tuple[str, object]] = [("start_server", "0")]
    if role != RoleType.FRONTEND:
        # ViT separation describes the deployment. Prefill and decode still
        # own their LLM ranks. The backend dispatches from this frozen plan.
        pc = py_env_configs.parallelism_config
        local_world_size = pc.local_world_size
        if (
            local_world_size <= 0
            or pc.world_size % local_world_size
            or pc.world_rank % local_world_size
            or not 0 <= pc.world_rank < pc.world_size
        ):
            raise ValueError("SCR backend ranks require aligned Pod topology")
        if local_world_size > 1:
            participants.append(("backend_manager", "0"))
        for world_rank in range(pc.world_rank, pc.world_rank + local_world_size):
            participants.append(("backend_rank", str(world_rank)))

    frontend_specs = [
        (rank, server_id)
        for rank in _iter_serving_world_ranks(py_env_configs)
        for server_id in range(py_env_configs.server_config.frontend_server_count)
    ]
    for rank, server_id in frontend_specs:
        participants.append(("frontend", f"{rank}:{server_id}"))
        participants.append(("dash_sc", f"{rank}:{server_id}"))

    manifest = build_scr_participant_manifest(participants)
    logging.info(
        "sCR unified process manifest frozen: worker_num=%d participants=%s",
        manifest.worker_num,
        dict(manifest.participant_ids),
    )
    return manifest


class StartupRealWarmupAddressResolutionError(RuntimeError):
    pass


def check_server_health(server_port, path="/health"):
    try:
        import requests

        # Probe the local listener directly, including in proxy environments.
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(f"http://127.0.0.1:{server_port}{path}", timeout=60)
        health_ok = False
        if response.status_code == 200:
            try:
                health_body = response.json()
                if isinstance(health_body, dict):
                    health_ok = health_body.get("status", "") == "ok"
                elif isinstance(health_body, str):
                    health_ok = health_body == "ok"
            except ValueError:
                health_ok = response.text.strip() == "ok"
        if health_ok:
            logging.info(
                f"{server_port}{path}, response status_code = {response.status_code}, text = {response.text}, len = {len(response.text)}"
            )
            return True
        else:
            return False
    except requests.RequestException:
        return False


def _backend_deferred_sigterm_seconds(py_env_configs: PyEnvConfigs) -> str:
    timeout = ProcessManager.normalize_shutdown_timeout_seconds(
        py_env_configs.server_config.shutdown_timeout
    )
    deferred = ProcessManager.deferred_group_shutdown_timeout_seconds(timeout)
    # None must serialize as "-1": the backend parses this env with float().
    return "-1" if deferred is None else str(deferred)


def _sync_server_shutdown_timeout(py_env_configs: PyEnvConfigs):
    py_env_configs.server_config.shutdown_timeout = (
        ProcessManager.sync_shutdown_timeout_env(
            py_env_configs.server_config.shutdown_timeout
        )
    )


def _spawn_backend_process(
    global_controller,
    py_env_configs: PyEnvConfigs,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    """Start the backend manager and return its readiness check and startup status."""
    from rtp_llm.start_backend_server import start_backend_server

    # Create pipe for subprocess startup status communication
    pipe_reader, pipe_writer = torch.multiprocessing.Pipe(duplex=False)
    logging.info(f"[PROCESS_SPAWN]Start backend server process outer")

    old_defer = os.environ.get(DEFER_FIRST_SIGTERM_ENV)
    old_defer_seconds = os.environ.get(DEFER_FIRST_SIGTERM_SECONDS_ENV)
    _sync_server_shutdown_timeout(py_env_configs)
    os.environ[DEFER_FIRST_SIGTERM_ENV] = DEFER_FIRST_SIGTERM_VALUE
    os.environ[DEFER_FIRST_SIGTERM_SECONDS_ENV] = _backend_deferred_sigterm_seconds(
        py_env_configs
    )
    try:
        backend_process = torch.multiprocessing.Process(
            target=start_backend_server,
            args=(
                global_controller,
                py_env_configs,
                pipe_writer,
                os.getpid(),
                service_draining,
                scr_manifest,
            ),
            name="backend_manager",
        )
        backend_process.start()
    finally:
        if old_defer is None:
            os.environ.pop(DEFER_FIRST_SIGTERM_ENV, None)
        else:
            os.environ[DEFER_FIRST_SIGTERM_ENV] = old_defer
        if old_defer_seconds is None:
            os.environ.pop(DEFER_FIRST_SIGTERM_SECONDS_ENV, None)
        else:
            os.environ[DEFER_FIRST_SIGTERM_SECONDS_ENV] = old_defer_seconds
        # Close parent's write end on both paths; on spawn failure leaving it open masks EOF as a hang.
        pipe_writer.close()

    # Create check_ready_fn for pipe-based health check
    startup_status = {"ready": False, "error": None}

    def check_backend_ready():
        """Check if backend server is ready via pipe communication"""
        if startup_status["ready"]:
            return True

        if startup_status["error"]:
            raise Exception(startup_status["error"])

        # Non-blocking check if data is available
        if pipe_reader.poll(timeout=0):
            try:
                status_msg = pipe_reader.recv()
                if status_msg.get("status") == "success":
                    logging.info(
                        f"Backend server started successfully: {status_msg.get('message', '')}"
                    )
                    startup_status["ready"] = True
                    startup_status["max_seq_len"] = status_msg.get("max_seq_len")
                    pipe_reader.close()
                    return True
                else:
                    # Startup failed
                    error_msg = status_msg.get("message", "Unknown error")
                    traceback_info = status_msg.get("traceback", "")
                    if traceback_info:
                        logging.error(f"Traceback: {traceback_info}")

                    error = f"Backend server start failed: {error_msg}"
                    startup_status["error"] = error
                    pipe_reader.close()
                    raise Exception(error)
            except EOFError:
                error = "Backend server pipe closed unexpectedly"
                startup_status["error"] = error
                pipe_reader.close()
                raise Exception(error)

        return False

    return backend_process, check_backend_ready, startup_status


@timer_wrapper(description="start backend server")
def start_backend_server_impl(
    global_controller,
    py_env_configs: PyEnvConfigs,
    process_manager: ProcessManager = None,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    from rtp_llm.start_backend_server import start_backend_server

    # only for debug
    if py_env_configs.profiling_debug_logging_config.debug_load_server:
        if template_phase_active():
            # The inline backend would join the quorum from the parent process,
            # which cannot also run _start_parent_scr_arrival: the rendezvous
            # never completes. Reject the combination instead of hanging.
            raise RuntimeError(
                "--debug_load_server cannot run during an SCR template phase"
            )
        start_backend_server(
            global_controller,
            py_env_configs,
            None,
            service_draining=service_draining,
            scr_manifest=scr_manifest,
        )
        os._exit(-1)

    backend_process, check_backend_ready, startup_status = _spawn_backend_process(
        global_controller, py_env_configs, service_draining, scr_manifest
    )
    if process_manager:
        # Register right after start so later failures in start_server() still clean this process up.
        process_manager.add_process(backend_process, shutdown_group="backend")

    # Register health check with ProcessManager using custom check_ready_fn
    if process_manager:
        process_manager.register_health_check(
            processes=[backend_process],
            process_name="backend_server",
            check_ready_fn=check_backend_ready,
            retry_interval_seconds=1,
        )

    return startup_status


def _iter_serving_world_ranks(py_env_configs: PyEnvConfigs) -> Iterator[int]:
    """Yield global ranks of local workers that should host frontend/dash_sc.

    Only TP roots on the first PP stage admit inference requests. Local rank 0
    on every node must also start for Kubernetes heartbeat checks. DashSc uses
    the same serving ranks as the HTTP frontend.
    """
    pc = py_env_configs.parallelism_config
    if pc.local_world_size <= 0:
        raise ValueError("local_world_size must be positive to enumerate serving ranks")
    layout = RankLayout.from_parallelism_config(pc)
    node_base = pc.world_rank // pc.local_world_size * pc.local_world_size
    for local_rank in range(pc.local_world_size):
        world_rank = node_base + local_rank
        coord = layout.coord_of(world_rank)
        if local_rank == 0 or (coord.tp == 0 and coord.pp == 0):
            yield world_rank
        else:
            logging.info(
                f"world rank {world_rank} skipping frontend/dash_sc startup"
            )


@timer_wrapper(description="start dash_sc server")
def start_dash_sc_server_impl(
    global_controller,
    py_env_configs: PyEnvConfigs,
    process_manager=None,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    from rtp_llm.start_dash_sc_server import start_dash_sc_server

    frontend_server_count = py_env_configs.server_config.frontend_server_count
    pc = py_env_configs.parallelism_config
    dash_sc_processes = []
    dash_sc_pipe_readers = []

    worker_specs = [
        (world_rank, server_id)
        for world_rank in _iter_serving_world_ranks(py_env_configs)
        for server_id in range(frontend_server_count)
    ]
    if not worker_specs:
        return dash_sc_processes

    # The Epsilon barrier coordinates the complete process tree; this local
    # barrier still coordinates DashSc listener binding among sibling workers.
    bind_barrier = multiprocessing.Barrier(len(worker_specs))
    for world_rank, server_id in worker_specs:
        local_rank = world_rank % pc.local_world_size
        pipe_reader, pipe_writer = multiprocessing.Pipe(duplex=False)
        logging.info(
            f"[PROCESS_SPAWN]Start dash_sc server process "
            f"rank_{local_rank}_server_{server_id} outer"
        )
        process = multiprocessing.Process(
            target=start_dash_sc_server,
            args=(
                world_rank,
                server_id,
                global_controller,
                py_env_configs,
                pipe_writer,
                bind_barrier,
                service_draining,
                scr_manifest,
            ),
            name=f"dash_sc_server_{local_rank}_{server_id}",
        )
        dash_sc_processes.append(process)
        process.start()
        if process_manager:
            # Register right after start: a failure in a later loop iteration must not leak running servers.
            process_manager.add_process(process, shutdown_group="frontend")
        pipe_writer.close()
        dash_sc_pipe_readers.append(pipe_reader)

    startup_status = {"remaining": set(range(len(dash_sc_pipe_readers)))}

    # Process.start() drops its args while spawned children may still be rebuilding
    # named semaphores. The default keeps the Barrier alive with the health check.
    def check_dash_sc_ready(_bind_barrier_keepalive=bind_barrier):
        if not startup_status["remaining"]:
            return True

        done_now = []
        for idx in list(startup_status["remaining"]):
            reader = dash_sc_pipe_readers[idx]
            try:
                if not reader.poll(timeout=0):
                    continue
                status_msg = reader.recv()
            except EOFError:
                raise Exception(
                    f"DashSc server rank_idx={idx} pipe closed unexpectedly"
                )
            if status_msg.get("status") == "success":
                logging.info(
                    f"DashSc server rank_idx={idx} ready: {status_msg.get('message', '')}"
                )
                done_now.append(idx)
                reader.close()
            else:
                error_msg = status_msg.get("message", "Unknown error")
                traceback_info = status_msg.get("traceback", "")
                if traceback_info:
                    logging.error(f"DashSc server traceback: {traceback_info}")
                raise Exception(
                    f"DashSc server rank_idx={idx} start failed: {error_msg}"
                )

        for idx in done_now:
            startup_status["remaining"].discard(idx)
        return not startup_status["remaining"]

    if process_manager and dash_sc_processes:
        process_manager.register_health_check(
            processes=dash_sc_processes,
            process_name="dash_sc_server",
            check_ready_fn=check_dash_sc_ready,
            retry_interval_seconds=1,
        )

    return dash_sc_processes


@contextmanager
def _without_scr():
    # Spawn imports modules before invoking the child entry point. Disable
    # RTP-LLM template participation for children outside the template quorum:
    # standalone ViT and in-place restarted backend generations.
    key = "RTPLLM_ENABLE_SCR"
    saved = os.environ.pop(key, None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ[key] = saved


@timer_wrapper(description="start vit server")
def start_vit_server_impl(
    py_env_configs: PyEnvConfigs,
    process_manager: ProcessManager = None,
    service_draining=None,
):
    """Start VIT children and ensure each successful child has an owner."""
    started_processes = []

    try:
        return _start_vit_server_impl(
            py_env_configs, process_manager, started_processes, service_draining
        )
    except Exception:
        if process_manager is None:
            _cleanup_unmanaged_vit_processes(started_processes)
        raise


def _cleanup_unmanaged_vit_processes(processes):
    """Best-effort bounded cleanup that never replaces the startup exception.

    Two bounded phases: up to 5s to terminate (SIGTERM) and join, then up to
    5s to kill (SIGKILL) and reap stragglers, so the worst case is ~10s.
    """
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            if process.is_alive():
                process.terminate()
        except Exception:
            logging.exception(
                "Failed to terminate partially started VIT child %s", process
            )
    for process in processes:
        try:
            process.join(timeout=max(0, deadline - time.monotonic()))
        except Exception:
            logging.exception("Failed to join partially started VIT child %s", process)
    for process in processes:
        try:
            if process.is_alive():
                process.kill()
        except Exception:
            logging.exception("Failed to kill partially started VIT child %s", process)
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            process.join(timeout=max(0, deadline - time.monotonic()))
        except Exception:
            logging.exception("Failed to reap partially started VIT child %s", process)


def _start_vit_server_impl(
    py_env_configs: PyEnvConfigs,
    process_manager: ProcessManager,
    started_processes: list,
    service_draining=None,
):
    """
    启动 VIT 服务器

    Args:
        py_env_configs: 配置对象
        process_manager: 进程管理器
        started_processes: successfully started children for failure cleanup
        service_draining: shared draining Event forwarded to each VIT child
    """
    from rtp_llm.multimodal.vit_proxy_start_server import vit_proxy_start_server
    from rtp_llm.multimodal.vit_start_server import vit_start_server
    from rtp_llm.server.vit_proxy_server import resolve_min_healthy_workers

    def start_vit_process(process):
        process.start()
        started_processes.append(process)
        if process_manager is not None:
            try:
                process_manager.add_process(process)
            except Exception:
                # Never leak a started child when registration fails: the
                # manager does not own it yet, so reap it locally before
                # propagating the failure.
                try:
                    process.terminate()
                    process.join(timeout=5)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=5)
                except Exception:
                    logging.exception(
                        "Failed to reap unregistered VIT child %s", process
                    )
                raise

    server_config = py_env_configs.server_config
    start_port = server_config.start_port
    vit_server_count = server_config.vit_server_count
    resolve_min_healthy_workers(
        vit_server_count, py_env_configs.vit_config.vit_proxy_min_healthy_workers
    )

    vit_config = py_env_configs.vit_config
    if not vit_config.use_local_preprocess:
        preprocess_workers = vit_config.mm_preprocess_max_workers
        if type(preprocess_workers) is not int or preprocess_workers <= 0:
            raise ValueError("MM_PREPROCESS_MAX_WORKERS must be a positive integer")
        logging.info(
            "[VIT_SERVER] CPU preprocessing processes: %d workers x %d = %d",
            vit_server_count,
            preprocess_workers,
            vit_server_count * preprocess_workers,
        )
        if vit_server_count > 1 and preprocess_workers > 1:
            logging.warning(
                "Each ViT worker owns a separate CPU preprocessing pool and model/cache "
                "allocation. Check host memory capacity; MM_PREPROCESS_MAX_WORKERS=1 "
                "reduces CPU pool replication without changing VIT_SERVER_COUNT."
            )

    # Load once before spawning workers. Each worker consumes the inherited
    # mapping with the existing process-local rank semantics.
    load_gpu_nic_affinity()

    if vit_server_count > 1:
        logging.info(
            f"[VIT_SERVER] Starting in PROXY mode: 1 proxy + {vit_server_count} workers "
            f"(role_type=VIT)"
        )

        worker_processes = []
        worker_addresses = []
        worker_http_addresses = []

        base_grpc_port = py_env_configs.server_config.rpc_server_port
        base_rdma_port = py_env_configs.vit_config.output_transport.rdma.port

        # Per-worker we consume two ports (grpc + http). Fail fast if the
        # range would walk past the 16-bit TCP port ceiling — otherwise
        # bind() errors only surface inside the spawned worker and look like
        # health-check timeouts.
        max_port = base_grpc_port + vit_server_count * 2
        if max_port >= 65536:
            raise ValueError(
                f"VIT worker port range exceeds 65535: base={base_grpc_port}, "
                f"vit_server_count={vit_server_count}, max={max_port}"
            )

        if base_rdma_port > 0:
            max_rdma_port = base_rdma_port + vit_server_count - 1
            if max_rdma_port >= 65536:
                raise ValueError(
                    f"VIT worker RDMA port range exceeds 65535: "
                    f"base={base_rdma_port}, vit_server_count={vit_server_count}, "
                    f"max={max_rdma_port}"
                )

        for i in range(vit_server_count):
            internal_grpc_port = base_grpc_port + i * 2 + 1
            internal_http_port = base_grpc_port + i * 2 + 2
            worker_rdma_port = base_rdma_port + i if base_rdma_port > 0 else None
            worker_addresses.append(f"127.0.0.1:{internal_grpc_port}")
            worker_http_addresses.append(f"127.0.0.1:{internal_http_port}")

            logging.info(
                f"[PROCESS_SPAWN] Start vit worker process worker_{i} "
                f"(internal grpc_port={internal_grpc_port}, "
                f"internal http_port={internal_http_port})"
            )
            process = torch.multiprocessing.Process(
                target=vit_start_server,
                args=(
                    i,
                    py_env_configs,
                    internal_grpc_port,  # grpc_port
                    internal_http_port,  # http_port
                    True,  # is_proxy_mode (proxy 模式下的 worker 进程)
                    worker_rdma_port,
                ),
                kwargs={"service_draining": service_draining},
                name=f"vit_worker_{i}",
            )
            start_vit_process(process)
            worker_processes.append(process)

        external_grpc_port = base_grpc_port  # 主进程使用基础 gRPC 端口
        external_http_port = py_env_configs.server_config.server_port

        # 2. 启动主进程（代理服务器）
        logging.info(
            f"[PROCESS_SPAWN] Start vit proxy process "
            f"(external grpc_port={external_grpc_port}, http_port={external_http_port})"
        )
        proxy_process = torch.multiprocessing.Process(
            target=vit_proxy_start_server,
            args=(
                py_env_configs,
                worker_addresses,
                external_grpc_port,  # grpc_port
                external_http_port,  # http_port
                worker_http_addresses,  # worker_http_addresses
            ),
            kwargs={"service_draining": service_draining},
            name="vit_proxy",
        )
        start_vit_process(proxy_process)

        vit_processes = [proxy_process] + worker_processes

        # 健康检查：检查代理服务器的端口（代理模式只在 VIT 角色时启用）
        vit_server_port = py_env_configs.server_config.server_port
        # 保存 worker 地址列表，用于健康检查

    else:
        grpc_port = py_env_configs.server_config.rpc_server_port
        http_port = py_env_configs.server_config.server_port
        vit_server_port = http_port
        logging.info(
            f"[PROCESS_SPAWN] Start vit server process "
            f"(grpc_port={grpc_port}, http_port={http_port})"
        )
        process = torch.multiprocessing.Process(
            target=vit_start_server,
            args=(
                0,
                py_env_configs,
                grpc_port,  # grpc_port
                http_port,  # http_port
                False,  # is_proxy_mode (standalone 模式，需要记录 QPS)
            ),
            kwargs={"service_draining": service_draining},
            name="vit_server",
        )
        start_vit_process(process)
        vit_processes = [process]

    if process_manager is not None and vit_processes:
        logging.info(
            f"[VIT_SERVER] Registering health check for {len(vit_processes)} VIT processes, "
            f"current_managed_processes={len(process_manager.processes)}"
        )

        def check_vit_ready():
            return check_server_health(vit_server_port)

        process_manager.register_health_check(
            processes=vit_processes,
            process_name="vit_server",
            check_ready_fn=check_vit_ready,
            retry_interval_seconds=1,
        )
        logging.info(
            f"[VIT_SERVER] Health check registered, after_registration: "
            f"managed_processes={len(process_manager.processes)}, "
            f"health_check_processes={len(process_manager.health_check_processes)}"
        )

    return vit_processes


@timer_wrapper(description="start frontend server")
def start_frontend_server_impl(
    global_controller,
    py_env_configs: PyEnvConfigs,
    process_manager=None,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    from rtp_llm.start_frontend_server import start_frontend_server

    frontend_server_count = py_env_configs.server_config.frontend_server_count
    if frontend_server_count < 1:
        logging.info(
            "frontend server's count is {frontend_server_count}, this may be a mistake"
        )

    frontend_processes = []

    pc = py_env_configs.parallelism_config
    # The shared iterator applies TP/PP filtering and the per-node heartbeat exception.
    for world_rank in _iter_serving_world_ranks(py_env_configs):
        local_rank = world_rank % pc.local_world_size
        for i in range(frontend_server_count):
            logging.info(
                f"[PROCESS_SPAWN]Start frontend server process rank_{local_rank}_server_{i} outer"
            )
            process = multiprocessing.Process(
                target=start_frontend_server,
                args=(
                    world_rank,
                    i,
                    global_controller,
                    py_env_configs,
                    service_draining,
                    scr_manifest,
                ),
                name=f"frontend_server_{i}",
            )
            frontend_processes.append(process)
            process.start()
            if process_manager:
                process_manager.add_process(process, shutdown_group="frontend")

    if process_manager and frontend_processes:

        def check_frontend_ready():
            return check_server_health(
                py_env_configs.server_config.start_port, path="/frontend_health"
            )

        process_manager.register_health_check(
            processes=frontend_processes,
            process_name="frontend_server",
            check_ready_fn=check_frontend_ready,
            retry_interval_seconds=1,
        )

    return frontend_processes


def _role_is_prefill(py_env_configs: PyEnvConfigs) -> bool:
    return py_env_configs.role_config.role_type == RoleType.PREFILL


def _is_startup_real_warmup_entry_rank(py_env_configs: PyEnvConfigs) -> bool:
    parallelism_config = py_env_configs.parallelism_config
    world_rank = int(parallelism_config.world_rank)
    world_size = int(parallelism_config.world_size)
    tp_size = int(parallelism_config.tp_size)
    if world_size <= 1:
        return True
    if tp_size <= 0:
        raise ValueError(
            f"parallelism_config.tp_size should be positive, got {tp_size}"
        )

    layout = RankLayout.from_parallelism_config(parallelism_config)
    coord = layout.coord_of(world_rank)
    return coord.pp == 0 and coord.tp == 0


def _should_run_startup_real_warmup(py_env_configs: PyEnvConfigs) -> bool:
    runtime_config = py_env_configs.runtime_config
    if not runtime_config.warm_up or not runtime_config.model_warm_up:
        return False

    role_is_prefill = _role_is_prefill(py_env_configs)
    if not role_is_prefill:
        return False

    if not _is_startup_real_warmup_entry_rank(py_env_configs):
        parallelism_config = py_env_configs.parallelism_config
        logging.info(
            "skip startup real warmup on non-entry rank, "
            "world_rank=%s, tp_size=%s, world_size=%s",
            parallelism_config.world_rank,
            parallelism_config.tp_size,
            parallelism_config.world_size,
        )
        return False

    return getattr(py_env_configs.model_args, "model_type", "") == "deepseek_v4"


def _setup_startup_warmup_health_gate(py_env_configs: PyEnvConfigs, force=False):
    # Backend restarts reuse this gate: /health stays 503 until a generation is ready.
    if not force and not _should_run_startup_real_warmup(py_env_configs):
        os.environ.pop(STARTUP_WARMUP_HEALTH_GATE_FILE_ENV, None)
        return None

    gate_file = os.path.join(
        tempfile.gettempdir(),
        "rtp_llm_startup_warmup_ready_"
        f"{os.getpid()}_{int(py_env_configs.server_config.start_port)}",
    )
    try:
        os.remove(gate_file)
    except FileNotFoundError:
        pass
    os.environ[STARTUP_WARMUP_HEALTH_GATE_FILE_ENV] = gate_file
    logging.info("startup warmup health gate enabled, gate_file=%s", gate_file)
    return gate_file


def _mark_startup_warmup_health_gate_ready(gate_file):
    if not gate_file:
        return
    try:
        with open(gate_file, "w") as f:
            f.write("ready\n")
        logging.info("startup warmup health gate marked ready, gate_file=%s", gate_file)
    except Exception:
        logging.error(
            "failed to mark startup warmup health gate ready, gate_file=%s, trace=%s",
            gate_file,
            traceback.format_exc(),
        )
        raise


def _start_parent_scr_arrival(
    scr_manifest: ScrParticipantManifest | None,
) -> int | None:
    """Synchronously enter the same Epsilon quorum as every spawned process.

    The parent has no listener to defer.  Waiting synchronously prevents the
    parent from running health checks and marking the service ready before the
    controller has captured the complete process tree.
    """

    if scr_manifest is None or not template_phase_active():
        return None
    worker_id = scr_manifest.worker_id("start_server", "0")
    result = arrive_scr_checkpoint_barrier(
        worker_id=worker_id,
        worker_num=scr_manifest.worker_num,
        fail_closed=True,
    )
    logging.info(
        "sCR parent reached pre-service arrival worker_id=%d worker_num=%d result=%r",
        worker_id,
        scr_manifest.worker_num,
        result,
    )
    return result


RESIDENT_STORE_ENV = "RTP_LLM_RESIDENT_STORE"


def _owns_instance_resident_store(py_env_configs: PyEnvConfigs) -> bool:
    """prod mode: this start_server owns its resident store and stops it on a clean exit."""
    return (
        py_env_configs.load_config.resident_weights_config.mode == "prod"
        and py_env_configs.role_config.role_type
        not in (RoleType.FRONTEND, RoleType.VIT)
    )


def _claim_instance_resident_store(py_env_configs: PyEnvConfigs) -> str:
    """Name the resident store this instance stops on a clean exit.

    An operator-provided name is kept as is and must then be exclusive to this instance.
    """
    from rtp_llm.resident_weights.store import instance_store_name

    name = os.environ.get(RESIDENT_STORE_ENV) or instance_store_name(
        py_env_configs.server_config.start_port
    )
    os.environ[RESIDENT_STORE_ENV] = name
    return name


def _stop_instance_resident_store(store_name: str) -> None:
    from rtp_llm.resident_weights import store

    try:
        store.stop_store(store_name)
        logging.info("stopped resident weight store %s", store_name)
    except (ConnectionRefusedError, FileNotFoundError):
        logging.info("no resident weight store %s to stop", store_name)
    except Exception:
        logging.exception("failed to stop resident weight store %s", store_name)


def _engine_restart_enabled(py_env_configs: PyEnvConfigs) -> bool:
    if resolve_engine_restart_limit(py_env_configs) <= 0:
        return False
    if py_env_configs.profiling_debug_logging_config.debug_load_server:
        return False
    if template_phase_active():
        # The row coordinator opens a TCPStore and a heartbeat thread before the
        # backend starts, which a quiescent checkpoint must not capture. A failed
        # template or restored Pod exits and is replaced from the snapshot.
        logging.info("engine in-place restart is disabled during an SCR template phase")
        return False
    return py_env_configs.role_config.role_type not in (
        RoleType.FRONTEND,
        RoleType.VIT,
    )


def _startup_health_check_timeout(py_env_configs: PyEnvConfigs) -> Optional[int]:
    """Seconds a backend generation may take to become ready; None means no bound.

    Only -1 is the unbounded opt-out; other non-positive values fall back to 3600.
    """
    timeout = py_env_configs.server_config.startup_health_check_timeout
    if timeout == -1:
        return None
    if timeout <= 0:
        logging.warning("invalid startup_health_check_timeout=%s; using 3600", timeout)
        return 3600
    return timeout


def _backend_service_draining(service_draining, process_manager, restart_enabled):
    """The drain event to hand the next backend generation.

    A backend sets its drain event when it fails, which also marks every process sharing it
    as no longer serving. Without in-place restart a failure ends the instance, so the whole
    instance shares one event. With it, each generation gets its own: the instance's event is
    set only when the instance stops, and the process manager forwards that to the current
    generation.
    """
    if not restart_enabled:
        return service_draining
    event = DrainFlag()
    process_manager.backend_service_draining = event
    if service_draining.is_set():
        event.set()
    return event


def _create_backend_restarter(
    global_controller,
    py_env_configs: PyEnvConfigs,
    process_manager,
    gate_file,
    service_draining,
):
    from rtp_llm.distribute.distributed_server import get_master
    from rtp_llm.utils.backend_restart import (
        DEFAULT_HEARTBEAT_INTERVAL_S,
        ROW_COORDINATOR_PORT_OFFSET,
        BackendRestarter,
        RowCoordinator,
    )

    pc = py_env_configs.parallelism_config
    num_nodes = max(1, (pc.world_size + pc.local_world_size - 1) // pc.local_world_size)
    node_index = pc.world_rank // pc.local_world_size
    host, port = "", 0
    if num_nodes > 1:
        host, master_port = get_master(py_env_configs.distribute_config, pc)
        base_port = (
            int(master_port) if master_port else py_env_configs.server_config.start_port
        )
        port = base_port - ROW_COORDINATOR_PORT_OFFSET
    startup_timeout = _startup_health_check_timeout(py_env_configs)
    heartbeat_timeout = py_env_configs.server_config.engine_restart_heartbeat_timeout_s
    # nan or inf would never time out (no fail-closed); at or below the beat interval a
    # healthy row could look lost between two beats.
    if not math.isfinite(heartbeat_timeout) or heartbeat_timeout <= (
        DEFAULT_HEARTBEAT_INTERVAL_S
    ):
        raise ValueError(
            f"engine_restart_heartbeat_timeout_s must be a finite number of seconds above the "
            f"{DEFAULT_HEARTBEAT_INTERVAL_S:g}s heartbeat interval, got {heartbeat_timeout}"
        )
    coordinator = RowCoordinator(
        num_nodes,
        node_index,
        host,
        port,
        connect_timeout_s=3600 if startup_timeout is None else max(startup_timeout, 60),
        heartbeat_timeout_s=heartbeat_timeout,
    )
    coordinator.start(should_abort=lambda: process_manager.shutdown_requested)
    backend_startup_status = {}

    def spawn_backend():
        nonlocal backend_startup_status
        # A restarted generation is never part of a checkpoint. Start it as if
        # the template had ended: otherwise its ranks would wait on a barrier no
        # controller drives and keep native metrics deferred forever.
        with _without_scr():
            process, check_ready, backend_startup_status = _spawn_backend_process(
                global_controller,
                py_env_configs,
                _backend_service_draining(service_draining, process_manager, True),
            )
        return process, check_ready

    return BackendRestarter(
        restart_limit=resolve_engine_restart_limit(py_env_configs),
        spawn_backend=spawn_backend,
        coordinator=coordinator,
        is_shutdown_requested=lambda: process_manager.shutdown_requested,
        gate_file=gate_file,
        after_ready=lambda: _maybe_run_startup_real_warmup(
            py_env_configs, backend_startup_status.get("max_seq_len")
        ),
        ready_timeout_s=startup_timeout,
    )


def main():
    # Ranks must survive a closed helper/RPC pipe: a SIGPIPE death here would
    # still be captured by the checkpoint and break the restored process group.
    ignore_sigpipe("at server start")
    py_env_configs: PyEnvConfigs = setup_args()
    _install_hot_hook_runtime("main", py_env_configs)
    setup_and_configure_server(py_env_configs)
    start_server(py_env_configs)


def start_server(py_env_configs: PyEnvConfigs):
    logging.info(f"[PROCESS_START]Start server")
    configure_warmup(
        py_env_configs.runtime_config.warm_up,
        py_env_configs.runtime_config.model_warm_up,
    )
    start_time = time.time()
    barrier_return_time = None
    try:
        multiprocessing.set_start_method("spawn", force=True)
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError as e:
        logging.warning(str(e))

    # 仅补全进程身份；各子进程独立解析继承的 JSON Trace 配置。
    from rtp_llm.telemetry import resolve_pod_ip

    resolve_pod_ip()

    logging.info(
        f"dp_size:  parallelism_config={py_env_configs.parallelism_config.dp_size}"
    )
    global_controller = init_controller(
        py_env_configs.concurrency_config,
        dp_size=py_env_configs.parallelism_config.dp_size,
    )
    _sync_server_shutdown_timeout(py_env_configs)

    service_draining = DrainFlag()
    # Create process manager with config values
    process_manager = ProcessManager(
        service_draining=service_draining,
        shutdown_timeout=py_env_configs.server_config.shutdown_timeout,
        monitor_interval=py_env_configs.server_config.monitor_interval,
        frontend_pre_stop_drain_seconds=(
            py_env_configs.server_config.frontend_pre_stop_drain_seconds
        ),
        dash_sc_grpc_pre_stop_drain_seconds=(
            py_env_configs.server_config.dash_sc_grpc_pre_stop_drain_seconds
        ),
        pre_stop_drain_headroom_seconds=(
            py_env_configs.server_config.pre_stop_drain_headroom_seconds
        ),
        pre_stop_drain_signal=py_env_configs.server_config.pre_stop_drain_signal,
        backend_post_frontend_drain_seconds=(
            py_env_configs.server_config.backend_post_frontend_drain_seconds
        ),
    )
    # Backward compat: VIT_SEPARATION=ROLE without ROLE_TYPE=VIT
    if (
        py_env_configs.vit_config.vit_separation == VitSeparation.VIT_SEPARATION_ROLE
        and py_env_configs.role_config.role_type == RoleType.PDFUSION
    ):
        logging.warning(
            "VIT_SEPARATION=ROLE detected without ROLE_TYPE=VIT. "
            "Auto-setting ROLE_TYPE=VIT for backward compatibility. "
            "Please migrate to ROLE_TYPE=VIT explicitly."
        )
        py_env_configs.role_config.role_type = RoleType.VIT

    dash_sc_enabled = py_env_configs.role_config.role_type != RoleType.VIT
    py_env_configs.server_config.validate_port_layout(dash_sc_enabled=dash_sc_enabled)

    if (
        template_phase_active()
        and py_env_configs.role_config.role_type != RoleType.VIT
    ):
        # Children derive local rank from the launcher-resolved topology.
        os.environ["LOCAL_WORLD_SIZE"] = str(
            py_env_configs.parallelism_config.local_world_size
        )
    scr_manifest = _build_scr_participant_manifest(py_env_configs)
    resident_store_name = (
        _claim_instance_resident_store(py_env_configs)
        if _owns_instance_resident_store(py_env_configs)
        else None
    )
    restart_enabled = _engine_restart_enabled(py_env_configs)
    # Impls register spawned processes right after start, so later failures still reach them in the finally cleanup.
    startup_warmup_gate_file = _setup_startup_warmup_health_gate(
        py_env_configs, force=restart_enabled
    )
    backend_restarter = None
    backend_startup_status = {}

    try:
        if restart_enabled:
            backend_restarter = _create_backend_restarter(
                global_controller,
                py_env_configs,
                process_manager,
                startup_warmup_gate_file,
                service_draining,
            )
            process_manager.backend_restarter = backend_restarter

        if py_env_configs.role_config.role_type == RoleType.VIT:
            logging.info("start vit server")
            with _without_scr():
                start_vit_server_impl(py_env_configs, process_manager, service_draining)

        if (
            py_env_configs.role_config.role_type != RoleType.FRONTEND
            and py_env_configs.role_config.role_type != RoleType.VIT
        ):
            # For backend server, vit_process_engine is None when vit is separated
            logging.info("start backend server")
            backend_startup_status = start_backend_server_impl(
                global_controller,
                py_env_configs,
                process_manager,
                _backend_service_draining(
                    service_draining, process_manager, restart_enabled
                ),
                scr_manifest,
            )

        if py_env_configs.role_config.role_type != RoleType.VIT:
            # vit has its own frontend server
            logging.info("start frontend server")
            start_frontend_server_impl(
                global_controller, py_env_configs, process_manager, service_draining, scr_manifest
            )

            logging.info("start dash_sc server")
            start_dash_sc_server_impl(
                global_controller, py_env_configs, process_manager, service_draining, scr_manifest
            )

        # All actual children now have stable identities.  The parent joins
        # the same Epsilon wait_mode=1 quorum; no local UDS/barrier is needed.
        _start_parent_scr_arrival(scr_manifest)
        if scr_manifest is not None and template_phase_active():
            # Include runtime fixup/release, health checks and real warmup, but
            # not the checkpoint's saved startup or the time spent in storage.
            barrier_return_time = get_scr_barrier_return_time()

        # Start parallel health checks and wait; the bound is total (shared deadline across checks).
        startup_timeout = _startup_health_check_timeout(py_env_configs)
        if not process_manager.run_health_checks(timeout=startup_timeout):
            logging.error("[START_SERVER] Health checks failed")
            raise Exception("Health checks failed")

        _maybe_run_startup_real_warmup(
            py_env_configs,
            (
                backend_startup_status["max_seq_len"]
                if backend_startup_status and "max_seq_len" in backend_startup_status
                else None
            ),
        )
        _mark_startup_warmup_health_gate_ready(startup_warmup_gate_file)
        if backend_restarter is not None:
            backend_restarter.arm()

        logging.info(
            f"Backend RPC service is listening on 0.0.0.0, IP/IP range can be customized as needed"
        )
        if barrier_return_time is not None:
            consume_s = time.monotonic() - barrier_return_time
            logging.info(
                f"start server took {consume_s:.2f}s (timing_scope=post_scr_barrier)"
            )
        else:
            consume_s = time.time() - start_time
            logging.info(f"start server took {consume_s:.2f}s")
    except ShutdownRequested:
        # Stopped while waiting for the row's part0: no backend was started; take the normal stop.
        logging.info("stop requested while connecting to the row coordinator")
    except Exception as e:
        logging.error(f"start failed, trace: {traceback.format_exc()}")
        # If a SIGTERM/SIGINT already triggered shutdown before this exception,
        # the exception is a side-effect of the signal (health check tripped on
        # shutdown_requested), not a real failure — preserve graceful exit
        # semantics. Otherwise mark failure so the process manager uses bounded
        # timeouts and the parent exits non-zero.
        if not process_manager.shutdown_requested:
            process_manager.request_failure_shutdown()
    finally:
        # A failure exits the process with code 1 inside; only a clean stop returns.
        process_manager.monitor_and_release_processes()
        if backend_restarter is not None:
            backend_restarter.coordinator.close()
    if resident_store_name:
        _stop_instance_resident_store(resident_store_name)


def _get_startup_real_warmup_token_lens(prompt_limit: int) -> list[int]:
    token_lens = []
    value = STARTUP_REAL_WARMUP_MIN_TOKEN_LEN
    while value <= prompt_limit:
        token_lens.append(value)
        value *= 2
    if not token_lens or token_lens[-1] != prompt_limit:
        token_lens.append(prompt_limit)
    return token_lens


def _get_startup_real_warmup_grpc_addresses(py_env_configs: PyEnvConfigs):
    from rtp_llm.distribute.distributed_server import get_dp_rpc_addresses

    parallelism_config = py_env_configs.parallelism_config
    resolve_trace = None
    try:
        addrs = get_dp_rpc_addresses(py_env_configs)
        if addrs:
            return addrs
    except Exception:
        resolve_trace = traceback.format_exc()

    world_size = int(parallelism_config.world_size)
    if world_size > 1:
        if resolve_trace:
            logging.warning(
                "failed to resolve startup real warmup grpc addrs from world info, "
                "trace=%s",
                resolve_trace,
            )
        raise StartupRealWarmupAddressResolutionError(
            "failed to resolve startup real warmup grpc entry address "
            "in multi-rank mode; refusing to fallback to local rpc_server_port"
        )
    if resolve_trace:
        logging.warning(
            "failed to resolve startup real warmup grpc addrs from world info, "
            "fallback to local rpc_server_port, trace=%s",
            resolve_trace,
        )
    return [f"127.0.0.1:{int(py_env_configs.server_config.rpc_server_port)}"]


def _new_startup_real_warmup_request_id(index: int) -> int:
    return (int(time.time() * 1000000) + index) & 0x7FFFFFFFFFFFFFFF


def _get_startup_real_warmup_speculative_reserve_step(
    py_env_configs: PyEnvConfigs,
) -> int:
    sp_config = getattr(py_env_configs, "sp_config", None)
    if sp_config is None:
        return 0
    sp_type = getattr(sp_config, "type", SpeculativeType.NONE)
    if sp_type in (None, "", SpeculativeType.NONE):
        return 0
    gamma = int(getattr(sp_config, "gen_num_per_cycle", 0) or 0)
    if sp_type in (SpeculativeType.DSPARK, SpeculativeType.DFLASH):
        # Keep startup request sizing identical to NormalEngine's fixed DSpARK
        # reserve, including async rounds whose host bookkeeping can lag.
        return 3 * gamma
    # Match GenerateStream::useStreamAsyncReserveTokens(): one verify window
    # in synchronous mode, or two in-flight proposal windows when async
    # bookkeeping is on.
    stream_async = str_to_bool(os.environ.get("RTP_LLM_STREAM_ASYNC", "0") or "0")
    return 2 * gamma + 1 if stream_async else gamma + 1


def _get_startup_real_warmup_kv_prompt_limit(
    total_tokens: int,
    block_size: int,
    local_block_size: int,
    reserve_block_ratio: int,
    reserve_step: int,
) -> int:
    if block_size <= 0 or local_block_size <= 0:
        return 0
    total_blocks = total_tokens // block_size
    reserved_blocks = total_blocks * max(0, reserve_block_ratio) // 100
    speculative_tokens = reserve_step
    if block_size > local_block_size:
        # CP allocates the speculative tokens in whole local blocks after the prompt.
        local_reserve_blocks = (reserve_step + local_block_size - 1) // local_block_size
        speculative_tokens = local_reserve_blocks * block_size
    return (
        (total_blocks - reserved_blocks) * block_size
        - speculative_tokens
        - STARTUP_REAL_WARMUP_MAX_NEW_TOKENS
    )


def _get_startup_real_warmup_timeout_s() -> float:
    timeout_s = float(
        os.environ.get(
            "DSV4_STARTUP_REAL_WARMUP_TIMEOUT_S", STARTUP_REAL_WARMUP_TIMEOUT_S
        )
    )
    if timeout_s <= 0:
        raise ValueError(
            f"DSV4_STARTUP_REAL_WARMUP_TIMEOUT_S should be positive, got {timeout_s}"
        )
    return timeout_s


def _run_startup_real_warmup_async(coroutine):
    import asyncio

    if hasattr(asyncio, "run"):
        return asyncio.run(coroutine)
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(coroutine)


async def _run_startup_real_warmup_grpc(py_env_configs: PyEnvConfigs, max_len: int):
    import torch

    from rtp_llm.config.generate_config import GenerateConfig
    from rtp_llm.cpp.model_rpc.model_rpc_client import ModelRpcClient
    from rtp_llm.utils.base_model_datatypes import GenerateInput
    from rtp_llm.utils.grpc_client_wrapper import GrpcClientWrapper

    if max_len < STARTUP_REAL_WARMUP_MIN_TOKEN_LEN:
        raise ValueError(
            "model max_seq_len should be at least "
            f"{STARTUP_REAL_WARMUP_MIN_TOKEN_LEN}, got {max_len}"
        )
    reserve_step = _get_startup_real_warmup_speculative_reserve_step(py_env_configs)
    max_new_tokens = STARTUP_REAL_WARMUP_MAX_NEW_TOKENS
    model_prompt_limit = max_len - reserve_step - max_new_tokens
    if model_prompt_limit < 1:
        raise ValueError(
            "model max_seq_len cannot hold one startup warmup input and its reserved "
            f"tokens, got max_seq_len={max_len}, reserve_step={reserve_step}, "
            f"max_new_tokens={max_new_tokens}"
        )
    addresses = _get_startup_real_warmup_grpc_addresses(py_env_configs)
    timeout_s = _get_startup_real_warmup_timeout_s()
    timeout_ms = int(timeout_s * 1000)

    client_config = (
        py_env_configs.grpc_config.get_client_config()
        if py_env_configs.grpc_config is not None
        else {}
    )
    cache_client = GrpcClientWrapper(
        py_env_configs.server_config.rpc_server_port,
        dp_addresses=addresses,
        client_config=client_config,
    )
    try:
        cache_status = await cache_client.get_cache_status({"need_cache_keys": False})
    finally:
        await cache_client.close()
    kv_config = py_env_configs.kv_cache_config
    kv_prompt_limits = {
        result["address"]: _get_startup_real_warmup_kv_prompt_limit(
            int(result["total_kv_cache"]),
            int(result["block_size"]),
            kv_config.seq_size_per_block,
            kv_config.reserve_block_ratio,
            reserve_step,
        )
        for result in cache_status.get("results", [])
    }
    if set(kv_prompt_limits) != set(addresses):
        raise RuntimeError(
            "startup real warmup could not read every backend's KV capacity"
        )
    kv_prompt_limit = min(kv_prompt_limits.values())
    if kv_prompt_limit < 1:
        raise ValueError(
            "backend KV capacity cannot hold one startup warmup input and its reserved tokens"
        )
    token_lens = _get_startup_real_warmup_token_lens(
        min(model_prompt_limit, kv_prompt_limit)
    )
    logging.info(
        "running startup real warmup via backend grpc, addrs=%s, "
        "token_lens=%s, token_id=%d, max_new_tokens=%d, reserve_step=%d, timeout=%.1fs",
        addresses,
        token_lens,
        STARTUP_REAL_WARMUP_TOKEN_ID,
        max_new_tokens,
        reserve_step,
        timeout_s,
    )

    begin_all = time.time()
    total_requests = 0
    for addr_idx, addr in enumerate(addresses):
        client = ModelRpcClient(
            addresses=[addr],
            client_config=client_config,
            max_rpc_timeout_ms=timeout_ms,
        )
        try:
            for len_idx, request_token_len in enumerate(token_lens):
                total_requests += 1
                request_id = _new_startup_real_warmup_request_id(
                    addr_idx * len(token_lens) + len_idx
                )
                generate_config = GenerateConfig(
                    max_new_tokens=max_new_tokens,
                    top_k=1,
                    top_p=1.0,
                    temperature=0.0,
                    do_sample=False,
                    can_use_pd_separation=False,
                    reuse_cache=False,
                    enable_device_cache=False,
                    enable_memory_cache=False,
                    enable_disk_cache=False,
                    enable_remote_cache=False,
                    aux_info=True,
                    timeout_ms=timeout_ms,
                )
                generate_input = GenerateInput(
                    request_id=request_id,
                    token_ids=torch.full(
                        (request_token_len,),
                        STARTUP_REAL_WARMUP_TOKEN_ID,
                        dtype=torch.int32,
                    ),
                    mm_inputs=[],
                    generate_config=generate_config,
                )

                begin = time.time()
                last_aux = None
                chunk_count = 0
                logging.info(
                    "startup grpc warmup request begin, "
                    "addr=%s, request_id=%d, "
                    "request_token_len=%d, max_new_tokens=%d, reserve_step=%d",
                    addr,
                    request_id,
                    request_token_len,
                    max_new_tokens,
                    reserve_step,
                )
                async for outputs in client.enqueue(generate_input):
                    chunk_count += 1
                    if outputs.generate_outputs:
                        last_aux = outputs.generate_outputs[0].aux_info
                if last_aux is not None:
                    logging.info(
                        "startup grpc warmup request finished, addr=%s, request_id=%d, "
                        "request_token_len=%d, max_new_tokens=%d, "
                        "chunks=%d, input_len=%s, "
                        "reuse_len=%s, output_len=%s, cost=%.2fs",
                        addr,
                        request_id,
                        request_token_len,
                        max_new_tokens,
                        chunk_count,
                        getattr(last_aux, "input_len", None),
                        getattr(last_aux, "reuse_len", None),
                        getattr(last_aux, "output_len", None),
                        time.time() - begin,
                    )
                else:
                    logging.info(
                        "startup grpc warmup request finished, addr=%s, request_id=%d, "
                        "request_token_len=%d, max_new_tokens=%d, "
                        "chunks=%d, aux_info=None, cost=%.2fs",
                        addr,
                        request_id,
                        request_token_len,
                        max_new_tokens,
                        chunk_count,
                        time.time() - begin,
                    )
        finally:
            try:
                await client.close()
            except Exception:
                logging.warning(
                    "failed to close startup grpc warmup client, addr=%s, trace=%s",
                    addr,
                    traceback.format_exc(),
                )

    logging.info(
        "startup grpc warmup finished, requests=%d, addrs=%d, token_lens=%d, cost=%.2fs",
        total_requests,
        len(addresses),
        len(token_lens),
        time.time() - begin_all,
    )


def _maybe_run_startup_real_warmup(py_env_configs: PyEnvConfigs, max_seq_len) -> bool:
    if not _should_run_startup_real_warmup(py_env_configs):
        return False

    try:
        _run_startup_real_warmup_async(
            _run_startup_real_warmup_grpc(py_env_configs, int(max_seq_len))
        )
        return True
    except StartupRealWarmupAddressResolutionError:
        logging.error(
            "startup real warmup address resolution failed, trace: %s",
            traceback.format_exc(),
        )
        raise
    except Exception:
        logging.error(
            "startup real warmup failed, trace: %s",
            traceback.format_exc(),
        )
        # This warmup owns the startup health gate. Propagate the failure so
        # the caller cannot mark an unhealthy process ready.
        raise


if __name__ == "__main__":
    main()
