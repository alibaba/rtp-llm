import asyncio
import fcntl
import gc
import json
import logging
import math
import os
import queue
import secrets
import signal
import socket
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from anyio import CapacityLimiter
from anyio.lowlevel import RunVar
from fastapi import Body, FastAPI, HTTPException
from fastapi import Request
from fastapi import Request as RawRequest
from fastapi import status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware import Middleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse, StreamingResponse
from typing_extensions import override
from uvicorn import Config, Server
from uvicorn.loops.auto import auto_loop_setup

from rtp_llm.anthropic.api_datatype import (
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
)
from rtp_llm.anthropic.errors import (
    anthropic_error_payload,
    format_validation_error_message,
)
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.uvicorn_config import get_uvicorn_logging_config
from rtp_llm.distribute.distributed_server import (
    get_dp_addrs_from_world_info,
    get_frontend_world_info,
)
from rtp_llm.embedding.embedding_type import TYPE_STR, EmbeddingType
from rtp_llm.frontend.frontend_server import FrontendServer
from rtp_llm.frontend.shutdown_manager import FrontendShutdownManager
from rtp_llm.metrics import AccMetrics, kmonitor
from rtp_llm.openai.api_datatype import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from rtp_llm.server.misc import format_exception
from rtp_llm.telemetry import init_telemetry, shutdown_telemetry
from rtp_llm.utils.concurrency_controller import ConcurrencyException
from rtp_llm.utils.grpc_client_wrapper import GrpcClientWrapper
from rtp_llm.utils.scr.template_utils import register_server_config_template_hook
from rtp_llm.utils.shutdown_config import (
    AUTO_PRE_STOP_DRAIN_HEADROOM_SECONDS,
    DEFAULT_PRE_STOP_DRAIN_SECONDS,
    effective_pre_stop_drain_seconds,
    normalize_non_negative_seconds,
    pre_stop_drain_headroom_seconds,
)
from rtp_llm.utils.version_info import VersionInfo

# make buffer larger to avoid throw exception "RemoteProtocolError Receive buffer too long"
MAX_INCOMPLETE_EVENT_SIZE = 1024 * 1024


class _PayloadTooLargeError(Exception):
    pass


class _GunzipRequestMiddleware:
    """Decompresses incoming gzip-encoded HTTP request bodies with size bounds."""

    MAX_COMPRESSED_BYTES, MAX_DECOMPRESSED_BYTES = 64 << 20, 256 << 20

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _strip_gzip_headers(headers: List[Tuple[bytes, bytes]], raw_len: int) -> List[Tuple[bytes, bytes]]:
        out = []
        for k, v in headers:
            kl = k.lower()
            if kl == b"content-encoding":
                rest = [p.strip() for p in v.split(b",") if p.strip() and p.strip().lower() != b"gzip"]
                if rest:
                    out.append((k, b", ".join(rest)))
            elif kl != b"content-length":
                out.append((k, v))
        return out + [(b"content-length", str(raw_len).encode("ascii"))]

    async def __call__(self, scope, receive, send):
        headers = scope.get("headers") or []
        if scope.get("type") != "http" or not any(
            k.lower() == b"content-encoding" and b"gzip" in {p.strip() for p in v.lower().split(b",")}
            for k, v in headers
        ):
            return await self.app(scope, receive, send)

        decomp, parts, comp_n, dec_n, saw, done = zlib.decompressobj(16 + zlib.MAX_WBITS), [], 0, 0, False, False

        def _feed(buf: bytes, flush: bool = False) -> None:
            nonlocal decomp, dec_n, done
            while buf or flush:
                if buf:
                    done, chunk = False, decomp.decompress(buf, self.MAX_DECOMPRESSED_BYTES - dec_n + 1)
                else:
                    chunk = decomp.flush()
                if chunk:
                    dec_n += len(chunk)
                    if dec_n > self.MAX_DECOMPRESSED_BYTES:
                        raise _PayloadTooLargeError()
                    parts.append(chunk)
                if not buf:
                    if not done:
                        raise EOFError()
                    return
                if not decomp.eof:
                    return
                done, buf = True, decomp.unused_data
                if buf:
                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)

        try:
            while True:
                msg = await receive()
                if msg.get("type") == "http.disconnect":
                    return
                if msg.get("type") == "http.request":
                    body = msg.get("body", b"")
                    if body:
                        saw, comp_n = True, comp_n + len(body)
                        if comp_n > self.MAX_COMPRESSED_BYTES:
                            raise _PayloadTooLargeError()
                        await asyncio.to_thread(_feed, body)
                    if not msg.get("more_body", False):
                        break
            if saw:
                await asyncio.to_thread(_feed, b"", True)
            raw = b"".join(parts)
        except _PayloadTooLargeError:
            err = (413, b"Request body too large")
        except (zlib.error, EOFError, OSError, ValueError):
            err = (400, b"Invalid gzip request body")
        else:
            err = None
        if err is not None:
            hdrs = [(b"content-type", b"text/plain"), (b"content-length", str(len(err[1])).encode("ascii"))]
            await send({"type": "http.response.start", "status": err[0], "headers": hdrs})
            return await send({"type": "http.response.body", "body": err[1]})

        sent_body = False

        async def gunzip_receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await receive()

        await self.app({**scope, "headers": self._strip_gzip_headers(headers, len(raw))}, gunzip_receive, send)


STARTUP_WARMUP_HEALTH_GATE_FILE_ENV = "RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE"


def _pre_stop_drain_seconds(
    configured_seconds: float = DEFAULT_PRE_STOP_DRAIN_SECONDS,
) -> float:
    return normalize_non_negative_seconds(
        configured_seconds,
        DEFAULT_PRE_STOP_DRAIN_SECONDS,
        "frontend_pre_stop_drain_seconds",
    )


def _pre_stop_drain_headroom_seconds(
    shutdown_timeout: float,
    configured_headroom_seconds: float = AUTO_PRE_STOP_DRAIN_HEADROOM_SECONDS,
) -> float:
    return pre_stop_drain_headroom_seconds(
        configured_headroom_seconds,
        shutdown_timeout,
    )


def _allocator_dump_runtime_dir() -> Path:
    return Path(
        os.environ.get("LOG_PATH")
        or os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
        or "logs"
    )


class _AllocatorDumpRequestGuard:
    _STATE_FILE = ".torch_allocator_dump.state"

    def __init__(
        self,
        cooldown_seconds: float,
        runtime_dir: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0:
            raise ValueError("allocator dump cooldown must be finite and non-negative")
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._runtime_dir = runtime_dir or _allocator_dump_runtime_dir()
        self._thread_lock = threading.Lock()
        self._fd: Optional[int] = None

    def _release(self, fd: int) -> None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            try:
                os.close(fd)
            finally:
                self._thread_lock.release()

    def try_begin(self) -> Tuple[str, float]:
        if not self._thread_lock.acquire(blocking=False):
            return "in_flight", 0.0
        fd: Optional[int] = None
        try:
            self._runtime_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(
                self._runtime_dir / self._STATE_FILE,
                os.O_RDWR | os.O_CREAT,
                0o600,
            )
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                self._thread_lock.release()
                return "in_flight", 0.0

            now = self._clock()
            os.lseek(fd, 0, os.SEEK_SET)
            raw_timestamp = os.read(fd, 128).decode("ascii", errors="ignore").strip()
            try:
                last_completed_at = float(raw_timestamp) if raw_timestamp else None
            except ValueError:
                last_completed_at = None
            if last_completed_at is not None and math.isfinite(last_completed_at):
                elapsed = max(0.0, now - last_completed_at)
                remaining = self._cooldown_seconds - elapsed
                if remaining > 0:
                    self._release(fd)
                    return "cooldown", remaining
            self._fd = fd
            return "ok", 0.0
        except OSError:
            logging.exception("Allocator dump admission state is unavailable")
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._thread_lock.release()
            return "unavailable", 0.0

    def finish(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            timestamp = f"{self._clock():.9f}\n".encode("ascii")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, timestamp)
        except OSError:
            logging.exception("Failed to persist allocator dump cooldown state")
        finally:
            self._release(fd)


class GracefulShutdownServer(Server):
    def set_server(
        self,
        frontend_server: FrontendServer,
        shutdown_manager: FrontendShutdownManager,
        grpc_client: Optional[GrpcClientWrapper] = None,
        pre_stop_drain_seconds: float = DEFAULT_PRE_STOP_DRAIN_SECONDS,
        pre_stop_drain_headroom_seconds: float = AUTO_PRE_STOP_DRAIN_HEADROOM_SECONDS,
    ):
        self.frontend_server = frontend_server
        self.shutdown_manager = shutdown_manager
        self.grpc_client = grpc_client
        self._pre_stop_drain_seconds = pre_stop_drain_seconds
        self._pre_stop_drain_headroom_seconds = pre_stop_drain_headroom_seconds
        self._pre_stop_lock = threading.RLock()
        self._pre_stop_timer: Optional[threading.Timer] = None
        self._shutdown_requested = False
        self._shutdown_timeout_budget = self.config.timeout_graceful_shutdown
        # Signal handlers run on the main thread, so anything they touch can be
        # re-entered mid-update. Two concrete hazards here, and buffering the
        # logging is not enough to cover either:
        #
        #  - FrontendShutdownManager guards its state with a plain threading.Lock
        #    and takes it in try_begin_request/finish_request, i.e. on every
        #    request. A signal landing inside that window, whose handler then
        #    calls start_unavailable or active_request_count, deadlocks the
        #    process on a non-reentrant lock it already holds.
        #  - That manager also logs while holding the lock, so the handler can
        #    re-enter the stderr writer and raise
        #    "reentrant call inside <_io.BufferedWriter ...>", which escapes the
        #    handler and takes the shutdown path with it.
        #
        # So the handlers do no work at all: they hand the signal to this queue
        # and return. SimpleQueue.put is documented as reentrant-safe and usable
        # from a signal handler; everything else runs on the worker below, off
        # the handler, where locks and logging are ordinary operations.
        self._signal_events: "queue.SimpleQueue" = queue.SimpleQueue()
        self._signal_worker = threading.Thread(
            target=self._dispatch_signal_events,
            name="frontend-signal-dispatch",
            daemon=True,
        )
        self._signal_worker.start()

    @staticmethod
    def _signal_name(sig: int) -> str:
        try:
            return signal.Signals(sig).name
        except ValueError:
            return str(sig)

    def _dispatch_signal_events(self) -> None:
        while True:
            kind, sig, frame = self._signal_events.get()
            try:
                if kind == "barrier":
                    sig.set()
                    continue
                sig_name = self._signal_name(sig)
                if kind == "exit":
                    if not self._defer_sigterm_for_pre_stop_drain(sig, frame, sig_name):
                        self._begin_shutdown(sig, frame, sig_name)
                else:
                    self.shutdown_manager.start_unavailable(f"signal {sig_name}")
                    if not self._schedule_shutdown_after_pre_stop(sig, frame, sig_name):
                        self._begin_shutdown(sig, frame, sig_name)
            except Exception:
                # Never let the dispatcher die: a lost signal means a frontend
                # that ignores SIGTERM.
                logging.exception("Frontend signal dispatch failed for %s", sig)

    def wait_for_signal_dispatch(self, timeout: float = 5.0) -> bool:
        """Block until every signal handed over before this call was dispatched.

        The queue is FIFO with a single consumer, so a barrier that has been
        processed proves everything enqueued ahead of it was processed too. That
        is what makes it sound to assert a *negative* post-condition after
        signalling -- polling the positive one would let the negative pass while
        the dispatcher simply had not run yet.
        """
        done = threading.Event()
        self._signal_events.put(("barrier", done, None))
        return done.wait(timeout)

    def install_pre_stop_drain_signal_handler(self) -> None:
        pre_stop_signal = getattr(signal, "SIGUSR1", None)
        if pre_stop_signal is None:
            return
        try:
            signal.signal(pre_stop_signal, self.handle_pre_stop_drain_signal)
        except ValueError:
            logging.warning(
                "Frontend pre-stop drain signal handler not installed "
                "(not on main thread)"
            )

    def handle_pre_stop_drain_signal(self, sig: int, frame) -> None:
        # Signal-handler context: hand off and return. See set_server.
        self._signal_events.put(("pre_stop", sig, frame))

    @override
    def handle_exit(self, sig: int, frame) -> None:
        # Signal-handler context: hand off and return. See set_server.
        self._signal_events.put(("exit", sig, frame))

    def _defer_sigterm_for_pre_stop_drain(self, sig: int, frame, sig_name: str) -> bool:
        if sig != signal.SIGTERM:
            return False
        if self.should_exit:
            return False
        return self._schedule_shutdown_after_pre_stop(sig, frame, sig_name)

    def _schedule_shutdown_after_pre_stop(self, sig: int, frame, sig_name: str) -> bool:
        drain_seconds = self._effective_pre_stop_drain_seconds()
        if drain_seconds <= 0:
            return False
        elapsed = self.shutdown_manager.drain_elapsed_seconds()
        remaining = max(0.0, drain_seconds - elapsed)
        if remaining <= 0:
            return False

        with self._pre_stop_lock:
            if self._shutdown_requested:
                return True
            if self._pre_stop_timer is not None:
                logging.info(
                    "Frontend received duplicate %s during pre-stop drain; "
                    "continuing pre-stop drain before uvicorn shutdown",
                    sig_name,
                )
                return True

            self.shutdown_manager.start_unavailable(f"signal {sig_name}")
            logging.info(
                "Frontend entering pre-stop unavailable window before uvicorn shutdown: "
                "remaining=%.3fs, elapsed=%.3fs, active_requests=%s",
                remaining,
                elapsed,
                self.shutdown_manager.active_request_count(),
            )
            timer = threading.Timer(
                remaining,
                self._begin_shutdown,
                args=(sig, frame, sig_name, False),
            )
            timer.daemon = True
            self._pre_stop_timer = timer
            timer.start()
            return True

    def _begin_shutdown(
        self,
        sig: int,
        frame,
        sig_name: str,
        force_on_duplicate: bool = True,
    ) -> None:
        with self._pre_stop_lock:
            if self._shutdown_requested:
                if force_on_duplicate:
                    Server.handle_exit(self, sig, frame)
                return
            self._shutdown_requested = True
            timer = self._pre_stop_timer
            self._pre_stop_timer = None
        if timer is not None:
            timer.cancel()
        self.shutdown_manager.start_draining(f"signal {sig_name}")
        self._limit_graceful_shutdown_to_remaining_budget()
        Server.handle_exit(self, sig, frame)

    def _remaining_shutdown_timeout_after_pre_stop(self) -> Optional[float]:
        shutdown_timeout = self._shutdown_timeout_budget
        if shutdown_timeout is None or shutdown_timeout <= 0:
            return shutdown_timeout
        elapsed = self.shutdown_manager.drain_elapsed_seconds()
        return max(0.0, float(shutdown_timeout) - elapsed)

    def _limit_graceful_shutdown_to_remaining_budget(self) -> None:
        remaining_timeout = self._remaining_shutdown_timeout_after_pre_stop()
        if remaining_timeout is None:
            return
        current_timeout = self.config.timeout_graceful_shutdown
        if current_timeout is None or current_timeout <= remaining_timeout:
            return
        logging.info(
            "Limit frontend graceful shutdown timeout from %.3fs to remaining "
            "pre-stop budget %.3fs",
            float(current_timeout),
            remaining_timeout,
        )
        self.config.timeout_graceful_shutdown = remaining_timeout

    def _effective_pre_stop_drain_seconds(self) -> float:
        return effective_pre_stop_drain_seconds(
            configured_drain_seconds=self._pre_stop_drain_seconds,
            shutdown_timeout=self.config.timeout_graceful_shutdown,
            configured_headroom_seconds=self._pre_stop_drain_headroom_seconds,
            component="frontend",
        )

    @override
    async def shutdown(self, sockets: Optional[List[socket.socket]] = None) -> None:
        self.shutdown_manager.start_draining("uvicorn shutdown")
        try:
            await super().shutdown(sockets)
        finally:
            await self._close_with_remaining_shutdown_budget(
                "frontend server", self.frontend_server.close
            )
            if self.grpc_client is not None:
                await self._close_with_remaining_shutdown_budget(
                    "gRPC client", self.grpc_client.close
                )

    async def _close_with_remaining_shutdown_budget(self, name, close) -> None:
        remaining = self._remaining_shutdown_timeout_after_pre_stop()
        try:
            close_awaitable = close()
            if remaining is None:
                await close_awaitable
            else:
                await asyncio.wait_for(close_awaitable, timeout=max(0.0, remaining))
        except asyncio.TimeoutError:
            logging.warning(
                "Timed out closing %s after remaining shutdown budget %.3fs",
                name,
                max(0.0, remaining),
            )
        except Exception as e:
            logging.warning("Failed to close %s: %s", name, e, exc_info=True)


class FrontendApp(object):
    _on_ready: Optional[Callable[[], None]] = None

    def __init__(
        self,
        py_env_configs: PyEnvConfigs,
        separated_frontend: bool = False,
    ):
        self.py_env_configs = py_env_configs
        self.server_config = py_env_configs.server_config
        register_server_config_template_hook(py_env_configs)
        self.frontend_server = FrontendServer(
            self.server_config.rank_id,
            self.server_config.frontend_server_id,
            py_env_configs,
        )
        self.shutdown_manager = FrontendShutdownManager()
        self.separated_frontend = separated_frontend
        self.client_config = self.py_env_configs.grpc_config.get_client_config()
        # Built after the SCR prebind barrier: the restored pod must resolve
        # backend addresses from the refreshed config, not from the snapshot.
        self._grpc_client: Optional[GrpcClientWrapper] = None

        logging.info(
            f"frontend app rank_id = {self.server_config.rank_id}, "
            f"server_port = {self.server_config.server_port}, frontend_server_id = {self.server_config.frontend_server_id}"
        )

    @property
    def grpc_client(self) -> GrpcClientWrapper:
        if self._grpc_client is None:
            raise RuntimeError("frontend gRPC client is not initialized")
        return self._grpc_client

    @grpc_client.setter
    def grpc_client(self, client: Optional[GrpcClientWrapper]) -> None:
        # Tests and embedders inject a client; start() builds it after on_prebind.
        self._grpc_client = client

    async def _wait_backend_health_ready_impl(self) -> None:
        """Loop until backend gRPC health_check returns ok (used when PD 不分离)."""
        timeout_s = 3600
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                if self.frontend_server.is_embedding:
                    # Each worker must reconnect its own pooled channel before
                    # accepting requests; another worker's health is insufficient.
                    ready = await self.frontend_server._embedding_endpoint.health_check()
                else:
                    response = await self.grpc_client.post_request("health_check", {})
                    ready = response.get("status") == "ok"
                if ready:
                    logging.info(
                        "Backend health_check ready, starting frontend rank_id=%s frontend_server_id=%s",
                        self.server_config.rank_id,
                        self.server_config.frontend_server_id,
                    )
                    return
            except Exception as e:
                logging.debug(
                    "Backend not ready, starting frontend rank_id=%s frontend_server_id=%s: %s",
                    self.server_config.rank_id,
                    self.server_config.frontend_server_id,
                    e,
                )
            await asyncio.sleep(1)
        raise RuntimeError(
            "Backend health_check did not become ready within %ds" % timeout_s
        )

    def _init_grpc_client(self) -> None:
        """Resolve backend addresses and build the RPC client.

        Deferred until after ``on_prebind`` so a restored pod uses the
        addresses refreshed by the SCR fixup hook instead of the ones frozen
        into the snapshot.
        """
        # Compute all DP addresses for broadcast operations (e.g. update_scheduler_info)
        world_info = get_frontend_world_info(
            server_config=self.py_env_configs.server_config,
            distribute_config=self.py_env_configs.distribute_config,
            parallelism_config=self.py_env_configs.parallelism_config,
        )
        dp_addresses = get_dp_addrs_from_world_info(
            world_info=world_info,
            parallelism_config=self.py_env_configs.parallelism_config,
        )
        self._grpc_client = GrpcClientWrapper(
            self.server_config.rpc_server_port,
            dp_addresses=dp_addresses,
            client_config=self.client_config,
        )

    def start(
        self,
        on_ready: Optional[Callable[[], None]] = None,
        on_prebind: Optional[Callable[[], None]] = None,
    ):
        """Start the HTTP server and block on its main-thread service loop.

        ``on_prebind`` runs after application initialization but before the
        listening socket is created.  A checkpoint/template barrier belongs
        here: the process must remain out of service until the control plane
        releases the barrier.

        ``on_ready`` is invoked by the ASGI startup hook, after the socket has
        been bound and (for a colocated backend) the backend health check has
        completed.  It must be installed before ``server.run``: this method
        intentionally blocks and therefore callers cannot reliably run a
        readiness callback after it returns.
        """
        self._on_ready = on_ready
        if on_prebind is not None:
            on_prebind()
        self._init_grpc_client()
        self.frontend_server.start()
        app = self.create_app()
        init_telemetry("frontend", 0)

        loop = "auto"
        if threading.current_thread() != threading.main_thread():
            # NOTE: asyncio
            loop = "none"
            auto_loop_setup()
            asyncio.set_event_loop(asyncio.new_event_loop())

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        logging.info(
            f"server_config.ip = {self.server_config.ip}, port = {self.server_config.server_port}, rank id = {self.server_config.rank_id}, server_id = {self.server_config.frontend_server_id}, separated_frontend = {self.separated_frontend}"
        )
        sock.bind(("0.0.0.0", self.server_config.server_port))
        sock.listen()
        fd = sock.fileno()
        timeout_keep_alive = self.server_config.timeout_keep_alive

        config = Config(
            app,
            fd=fd,
            loop=loop,
            log_config=get_uvicorn_logging_config(),
            timeout_keep_alive=timeout_keep_alive,
            timeout_graceful_shutdown=(
                None
                if self.server_config.shutdown_timeout < 0
                else self.server_config.shutdown_timeout
            ),
            h11_max_incomplete_event_size=MAX_INCOMPLETE_EVENT_SIZE,
        )
        logging.info(
            f"Starting Uvicorn server on port {self.server_config.server_port} with timeout_keep_alive={timeout_keep_alive}"
        )
        try:
            server = GracefulShutdownServer(config)
            server.set_server(
                self.frontend_server,
                self.shutdown_manager,
                self.grpc_client,
                pre_stop_drain_seconds=(
                    self.server_config.frontend_pre_stop_drain_seconds
                ),
                pre_stop_drain_headroom_seconds=(
                    self.server_config.pre_stop_drain_headroom_seconds
                ),
            )
            server.install_pre_stop_drain_signal_handler()
            # freeze all current tracked objects to reduce gc cost
            gc.collect()
            gc.freeze()
            server.run()
        except BaseException as e:
            raise e
        finally:
            kmonitor.set_serving(False)
            # bounded flush; drops remaining spans past the deadline (fail-open)
            shutdown_telemetry()

    def create_app(self):
        middleware = [
            Middleware(_GunzipRequestMiddleware),
            Middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )
        ]
        app = FastAPI(middleware=middleware)

        @app.exception_handler(RequestValidationError)
        async def validation_exception_handler(
            request: Request, exc: RequestValidationError
        ):
            if request.url.path.startswith("/v1/messages"):
                return ORJSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content=anthropic_error_payload(
                        "invalid_request_error",
                        format_validation_error_message(list(exc.errors())),
                    ),
                )
            return await request_validation_exception_handler(request, exc)

        allocator_dump_enabled = bool(
            getattr(self.server_config, "enable_torch_allocator_dump", False)
        )
        allocator_dump_auth_token = str(
            getattr(self.server_config, "torch_allocator_dump_auth_token", "")
        )
        allocator_dump_auth_header = str(
            getattr(
                self.server_config,
                "torch_allocator_dump_auth_header",
                "X-RTP-LLM-Allocator-Dump-Token",
            )
        )
        if allocator_dump_enabled and not allocator_dump_auth_token:
            raise ValueError(
                "allocator dump authentication token is required when enabled"
            )
        allocator_dump_guard = _AllocatorDumpRequestGuard(
            float(
                getattr(
                    self.server_config,
                    "torch_allocator_dump_cooldown_seconds",
                    60.0,
                )
            )
        )

        @app.on_event("startup")
        async def startup():
            # PD 不分离时在 Uvicorn 的 loop 里等后端就绪，channel 在此 loop 创建并一直复用
            if not self.separated_frontend:
                await self._wait_backend_health_ready_impl()
            RunVar("_default_thread_limiter").set(
                CapacityLimiter(
                    self.frontend_server._global_controller.max_concurrency * 2
                )
            )
            kmonitor.start_serving_when_ready()
            on_ready = self._on_ready
            if on_ready is not None:
                on_ready()

        def draining_response(is_anthropic: bool = False):
            reason = (
                "frontend is draining"
                if self.shutdown_manager.is_draining()
                else "frontend is unavailable"
            )
            if is_anthropic:
                return ORJSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content=anthropic_error_payload("overloaded_error", reason),
                    headers={"Retry-After": "1"},
                )
            return ORJSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "error": reason,
                    "reason": self.shutdown_manager.drain_reason(),
                    "active_requests": self.shutdown_manager.active_request_count(),
                },
                headers={"Retry-After": "1"},
            )

        async def track_business_request(call, *, is_anthropic: bool = False):
            if not self.shutdown_manager.try_begin_request():
                return draining_response(is_anthropic=is_anthropic)
            should_finish = True
            try:
                response = await call()
                if isinstance(response, StreamingResponse):
                    tracking_finished = False

                    def finish_tracking() -> None:
                        nonlocal tracking_finished
                        if tracking_finished:
                            return
                        tracking_finished = True
                        self.shutdown_manager.finish_request()

                    response.body_iterator = self._track_streaming_response(
                        response.body_iterator, finish_tracking
                    )
                    add_close_callback = getattr(response, "add_close_callback", None)
                    if callable(add_close_callback):
                        add_close_callback(finish_tracking)
                    should_finish = False
                return response
            except ConcurrencyException as e:
                # Safety net: never let concurrency-limit overflow surface as 500.
                kmonitor.report(AccMetrics.CONFLICT_QPS_METRIC, 1)
                if is_anthropic:
                    return ORJSONResponse(
                        anthropic_error_payload(
                            "overloaded_error",
                            "Concurrency limit exceeded",
                        ),
                        status_code=429,
                    )
                return ORJSONResponse(format_exception(e), status_code=429)
            finally:
                if should_finish:
                    self.shutdown_manager.finish_request()

        def check_not_draining(request: Request):
            if request.url.path == "/liveness":
                return
            if self.shutdown_manager.is_unavailable():
                detail = (
                    "frontend is draining"
                    if self.shutdown_manager.is_draining()
                    else "frontend is unavailable"
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=detail,
                    headers={"Retry-After": "1"},
                )

        async def check_all_health():
            if not self.frontend_server.check_health():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="inference service is not ready",
                )

        def check_startup_warmup_ready(request: Request):
            if request.url.path == "/liveness":
                return
            gate_file = os.environ.get(STARTUP_WARMUP_HEALTH_GATE_FILE_ENV, "").strip()
            if gate_file and not os.path.exists(gate_file):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="startup warmup is not ready",
                )

        @app.post("/frontend_health")
        @app.get("/frontend_health")
        async def frontend_health():
            if self.shutdown_manager.is_unavailable():
                return draining_response()
            return "ok"

        @app.get("/health")
        @app.post("/health")
        @app.get("/liveness")
        @app.post("/liveness")
        @app.get("/GraphService/cm2_status")
        @app.post("/GraphService/cm2_status")
        @app.get("/SearchService/cm2_status")
        @app.post("/SearchService/cm2_status")
        @app.get("/status")
        @app.post("/status")
        @app.post("/health_check")
        async def health_check(request: Request):
            check_not_draining(request)
            check_startup_warmup_ready(request)
            if request.url.path == "/liveness":
                return "ok"
            if self.shutdown_manager.is_unavailable():
                return draining_response()
            if self.separated_frontend:
                await check_all_health()
                return "ok"
            if self.frontend_server.is_embedding:
                if await self.frontend_server._embedding_endpoint.health_check():
                    return "ok"
                return ORJSONResponse(
                    status_code=400,
                    content={"error": f" HTTP health check failed"},
                )
            response = await self.grpc_client.post_request("health_check", {})
            if response.get("status", "") != "ok":
                return ORJSONResponse(
                    status_code=400,
                    content={"error": f" HTTP health check failed"},
                )
            return "ok"

        @app.get("/")
        async def health(request: Request):
            check_not_draining(request)
            if self.shutdown_manager.is_unavailable():
                return draining_response()
            if self.separated_frontend:
                await check_all_health()
                return {"status": "home"}
            response = await self.grpc_client.post_request("health_check", {})
            if response.get("status", "") != "ok":
                return ORJSONResponse(
                    status_code=400,
                    content={"error": f" HTTP health check failed"},
                )
            return "ok"

        @app.get("/cache_status")
        @app.post("/cache_status")
        @app.get("/rtp_llm/cache_status")
        @app.post("/rtp_llm/cache_status")
        async def cache_status(
            request: Request, data: Optional[Dict[Any, Any]] = Body(None)
        ):
            check_not_draining(request)
            query_params = (
                dict(request.query_params) if request.method == "GET" else (data or {})
            )

            logging.info(f"cache_status request {data}")
            response = await self.grpc_client.post_request("cache_status", query_params)
            if "error" not in response:
                response["frontend_available_concurrency"] = (
                    self.frontend_server._global_controller.get_available_concurrency()
                )
            logging.info(f"cache_status response {response}")
            if "error" in response:
                return ORJSONResponse(
                    status_code=500,
                    content=response,
                )
            return response

        @app.get("/worker_status")
        @app.post("/worker_status")
        @app.get("/rtp_llm/worker_status")
        @app.post("/rtp_llm/worker_status")
        async def worker_status(
            request: Request, data: Optional[Dict[Any, Any]] = Body(None)
        ):
            check_not_draining(request)
            query_params = (
                dict(request.query_params) if request.method == "GET" else (data or {})
            )
            response = await self.grpc_client.post_request(
                "worker_status", query_params
            )
            if "error" not in response:
                response["frontend_available_concurrency"] = (
                    self.frontend_server._global_controller.get_available_concurrency()
                )
                response["frontend_concurrency_limit"] = (
                    self.frontend_server._global_controller.max_concurrency
                )
            else:
                return ORJSONResponse(
                    status_code=500,
                    content=response,
                )
            return response

        @app.get("/v1/models")
        async def list_models(request: Request):
            check_not_draining(request)
            assert self.frontend_server._openai_endpoint != None
            return await self.frontend_server._openai_endpoint.list_models()

        # request format: {"log_level": "DEBUG"}, {"log_level": "info"}
        @app.post("/set_log_level")
        async def set_log_level(req: Union[str, Dict[Any, Any]], request: Request):
            check_not_draining(request)
            result = await self.grpc_client.post_request("set_log_level", req)
            return result

        # request format: '{"trace_name":"normal_profiler", "start_step": 0, "num_steps": 3, "enable_all_rank": false}'
        @app.post("/rtp_llm/start_profile")
        @app.post("/start_profile")
        async def start_profile(
            request: Request, req: Union[str, Dict[Any, Any]] = Body(default={})
        ):
            check_not_draining(request)
            if self.frontend_server.is_embedding:
                return await self.frontend_server._embedding_endpoint.start_profile(req)
            result = await self.grpc_client.post_request("start_profile", req)
            return result

        @app.post("/rtp_llm/dump_torch_allocator")
        @app.post("/dump_torch_allocator")
        async def dump_torch_allocator(request: Request):
            check_not_draining(request)
            if not allocator_dump_enabled:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
            supplied_token = request.headers.get(allocator_dump_auth_header, "")
            if not secrets.compare_digest(
                supplied_token.encode("utf-8"),
                allocator_dump_auth_token.encode("utf-8"),
            ):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="allocator dump authentication failed",
                )

            guard_status, retry_after = allocator_dump_guard.try_begin()
            if guard_status == "in_flight":
                return ORJSONResponse(
                    status_code=status.HTTP_409_CONFLICT,
                    content={
                        "status": "busy",
                        "error": "allocator dump already in progress",
                    },
                )
            if guard_status == "cooldown":
                return ORJSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "status": "cooldown",
                        "error": "allocator dump cooldown active",
                    },
                    headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
                )
            if guard_status != "ok":
                return ORJSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={
                        "status": "unavailable",
                        "error": "allocator dump admission is unavailable",
                    },
                    headers={"Retry-After": "1"},
                )

            dump_id = secrets.token_hex(12)
            try:
                result = await asyncio.wait_for(
                    self.grpc_client.post_request(
                        "dump_torch_allocator",
                        {
                            "auth_token": allocator_dump_auth_token,
                            "dump_id": dump_id,
                        },
                    ),
                    timeout=95,
                )
                if result.get("status") != "ok":
                    logging.error(
                        "Allocator dump failed: dump_id=%s backend_result=%r",
                        dump_id,
                        result,
                    )
                    return ORJSONResponse(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        content={
                            "status": "error",
                            "dump_id": dump_id,
                            "error": "allocator dump failed; see server logs",
                        },
                    )
                return {"status": "ok", "dump_id": dump_id}
            except Exception:
                logging.exception("Allocator dump request failed: dump_id=%s", dump_id)
                return ORJSONResponse(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content={
                        "status": "error",
                        "dump_id": dump_id,
                        "error": "allocator dump failed; see server logs",
                    },
                )
            finally:
                allocator_dump_guard.finish()

        @app.post("/")
        async def inference(req: Union[str, Dict[Any, Any]], raw_request: RawRequest):
            # compat for huggingface-pipeline request endpoint
            async def call():
                if self.frontend_server.is_embedding:
                    return await self.frontend_server.embedding(req, raw_request)
                return await self.frontend_server.inference(req, raw_request)

            return await track_business_request(call)

        @app.post("/chat/completions")
        @app.post("/v1/chat/completions")
        async def chat_completion(
            request: ChatCompletionRequest, raw_request: RawRequest
        ):
            async def call():
                return await self.frontend_server.chat_completion(request, raw_request)

            return await track_business_request(call)

        if not self.frontend_server.is_embedding:

            @app.post("/v1/messages")
            async def anthropic_messages(
                request: AnthropicMessagesRequest, raw_request: RawRequest
            ):
                async def call():
                    return await self.frontend_server.anthropic_messages(
                        request, raw_request
                    )

                return await track_business_request(call, is_anthropic=True)

            @app.post("/v1/messages/count_tokens")
            async def anthropic_count_tokens(
                request: AnthropicCountTokensRequest, raw_request: RawRequest
            ):
                async def call():
                    return await self.frontend_server.anthropic_count_tokens(
                        request, raw_request
                    )

                return await track_business_request(call, is_anthropic=True)

        @app.post("/v1/batch/chat/completions")
        async def batch_chat_completion(
            request: BatchChatCompletionRequest, raw_request: RawRequest
        ):
            async def call():
                return await self.frontend_server.batch_chat_completion(
                    request, raw_request
                )

            return await track_business_request(call)

        @app.post("/batch_infer")
        async def batch_infer(req: Union[str, Dict[Any, Any]], raw_request: RawRequest):
            async def call():
                if isinstance(req, str):
                    parsed_req = json.loads(req)
                else:
                    parsed_req = req
                return await self.frontend_server.batch_infer(parsed_req, raw_request)

            return await track_business_request(call)

        @app.post("/update_scheduler_info")
        async def update_scheduler_info(
            req: Union[str, Dict[Any, Any]], request: Request
        ):
            check_not_draining(request)
            result = await self.grpc_client.post_request("update_scheduler_info", req)
            return result

        @app.post("/chat/render")
        @app.post("/v1/chat/render")
        async def chat_render(request: ChatCompletionRequest, raw_request: RawRequest):
            async def call():
                return await self.frontend_server.chat_render(request, raw_request)

            return await track_business_request(call)

        # example {"prompt": "abcde"}
        @app.post("/tokenizer/encode")
        async def tokenizer_encode(req: Union[str, Dict[Any, Any]], request: Request):
            check_not_draining(request)
            return self.frontend_server.tokenizer_encode(req)

        # example {"prompt": "abcde"}
        # example openai_request
        @app.post("/tokenize")
        async def encode(req: Union[str, Dict[Any, Any]], request: Request):
            check_not_draining(request)
            return self.frontend_server.tokenize(req)

        if self.frontend_server.is_embedding:
            # embedding
            @app.post("/v1/embeddings/similarity")
            @app.post("/v1/reranker")
            @app.post("/v1/classifier")
            @app.post("/v1/embeddings")
            async def embedding(request: Dict[str, Any], raw_request: RawRequest):
                return await track_business_request(
                    lambda: self.frontend_server.embedding(request, raw_request)
                )

            @app.post("/v1/embeddings/dense")
            async def embedding_dense(request: Dict[str, Any], raw_request: RawRequest):
                request[TYPE_STR] = EmbeddingType.DENSE
                return await track_business_request(
                    lambda: self.frontend_server.embedding(request, raw_request)
                )

            @app.post("/v1/embeddings/sparse")
            async def embedding_sparse(
                request: Dict[str, Any], raw_request: RawRequest
            ):
                request[TYPE_STR] = EmbeddingType.SPARSE
                return await track_business_request(
                    lambda: self.frontend_server.embedding(request, raw_request)
                )

            @app.post("/v1/embeddings/colbert")
            async def embedding_colbert(
                request: Dict[str, Any], raw_request: RawRequest
            ):
                request[TYPE_STR] = EmbeddingType.COLBERT
                return await track_business_request(
                    lambda: self.frontend_server.embedding(request, raw_request)
                )

        return app

    async def _track_streaming_response(self, body_iterator, finish_callback=None):
        finish = finish_callback or self.shutdown_manager.finish_request
        try:
            async for chunk in body_iterator:
                yield chunk
        finally:
            try:
                aclose = getattr(body_iterator, "aclose", None)
                if callable(aclose):
                    await aclose()
            except Exception:
                logging.debug("Failed to close streaming body iterator", exc_info=True)
            finally:
                finish()
