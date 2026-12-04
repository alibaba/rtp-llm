import collections
import json
import logging
import os
import random
import shlex
import signal as signal_mod
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import psutil
import requests

from rtp_llm.config.py_config_modules import MIN_WORKER_INFO_PORT_NUM
from rtp_llm.test.utils.port_util import PortManager
from rtp_llm.utils.jit_cache_env import configure_cache_env

CHECKPOINT_PATH = "CHECKPOINT_PATH"
MODEL_TYPE = "MODEL_TYPE"
TOKENIZER_PATH = "TOKENIZER_PATH"
LORA_INFO = "LORA_INFO"
PTUNING_PATH = "PTUNING_PATH"
LOG_PATH = "LOG_PATH"

long_live_port_locks = []


class ServerExitedError(RuntimeError):
    """Raised when the managed inference server dies unexpectedly."""


class MagaServerManager(object):
    _FATAL_LOG_MARKERS = (
        "Some processes died unexpectedly",
        "Child process failure cleanup completed, exiting parent",
    )
    _HEALTH_PROBE_TIMEOUT_S = 3.0
    _HEALTH_PROBE_RETRY_DELAY_S = 1.0

    def __init__(
        self,
        env_args: Optional[Dict[str, Any]] = {},
        port: Optional[str] = None,
        device_ids: List[int] = [],
        role_name: str = "main",
        process_file_name: str = "process.log",
        smoke_args_str: str = "",
        health_check_path: str = "/health",
        process_prefix: Optional[List[str]] = None,
        inherited_env_exclude: Optional[Iterable[str]] = None,
    ):
        self._username = os.getenv("USER")
        self._env_args = env_args
        self._log_file = None
        self._device_ids = device_ids
        self._server_process = None
        self._server_identity = None
        self._role_name = role_name
        self._file_stream = None
        self._process_file_name = process_file_name
        self._port = port
        self._smoke_args_str = smoke_args_str
        self._health_check_path = health_check_path
        self._process_prefix = list(process_prefix or [])
        self._inherited_env_exclude = frozenset(inherited_env_exclude or ())
        self._exit_code: Optional[int] = None
        self._state_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._stop_requested = False
        self._log_scan_offset: int = 0
        self._log_scan_tail: str = ""
        self._fatal_log_marker: Optional[str] = None
        self._crash_log_printed: bool = False
        if self._port is None:
            self._port = MagaServerManager.get_free_port()

    def __del__(self):
        self.stop_server()

    @staticmethod
    def get_free_port() -> str:
        # just make sure more than enough ports
        ports, locks = PortManager().get_consecutive_ports(200)
        long_live_port_locks.extend(locks)
        return str(ports[0] + 100)

    @property
    def port(self) -> int:
        return int(self._port)

    @property
    def exit_code(self) -> Optional[int]:
        with self._state_lock:
            return self._exit_code

    @property
    def log_file_path(self) -> Optional[str]:
        return self._log_file

    @property
    def server_pid(self) -> Optional[int]:
        with self._state_lock:
            server_process = self._server_process
        if server_process is not None:
            return server_process.pid
        return None

    @property
    def server_proc_status(self) -> Optional[str]:
        """Pre-captured /proc/<pid>/status snapshot for diagnostics.

        Returns None when no snapshot is available (e.g. the server process
        has already been reaped or its /proc entry is unreadable). Callers
        such as smoke gpu_diagnostics.dump_gpu_state will fall back to
        reading /proc/<server_pid>/status live when this is None.
        """
        pid = self.server_pid
        if pid is None:
            return None
        try:
            with open(f"/proc/{pid}/status", "r") as f:
                return f.read()
        except Exception:
            return None

    @staticmethod
    def _format_exit_status(pid: Optional[int], rc: int) -> str:
        if rc < 0:
            sig = -rc
            sig_name = (
                signal_mod.Signals(sig).name
                if sig in signal_mod.Signals._value2member_map_
                else f"signal {sig}"
            )
            return f"Server process pid={pid} killed by {sig_name} (exit code {rc})"
        return f"Server process pid={pid} exited with code {rc}"

    def _log_crash_once(self) -> None:
        with self._state_lock:
            if self._crash_log_printed:
                return
            self._crash_log_printed = True
        self.print_process_log()

    @staticmethod
    def _read_new_log_bytes(
        log_file: str, offset: int, file_stream: Any
    ) -> Optional[Tuple[bytes, int, bool]]:
        if file_stream is not None:
            try:
                file_stream.flush()
            except Exception:
                pass
        try:
            with open(log_file, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                truncated = size < offset
                start = 0 if truncated else offset
                if size == start:
                    return None
                fh.seek(start)
                return fh.read(), fh.tell(), truncated
        except OSError:
            return None

    def _scan_fatal_log_marker(self) -> Optional[str]:
        """Incrementally scan newly appended bytes of process.log for fatal crash markers."""
        with self._state_lock:
            if self._fatal_log_marker is not None:
                return self._fatal_log_marker
            log_file = self._log_file
            offset = self._log_scan_offset
            prev_tail = self._log_scan_tail
            file_stream = self._file_stream

        if not log_file:
            return None
        read_res = self._read_new_log_bytes(log_file, offset, file_stream)
        if read_res is None:
            return None
        raw, new_offset, truncated = read_res

        window = ("" if truncated else prev_tail) + raw.decode(
            "utf-8", errors="replace"
        )
        matched_marker = next((m for m in self._FATAL_LOG_MARKERS if m in window), None)
        keep = max(len(m) for m in self._FATAL_LOG_MARKERS) - 1
        new_tail = window[-keep:] if keep > 0 else ""
        with self._state_lock:
            if log_file == self._log_file and (
                truncated or new_offset >= self._log_scan_offset
            ):
                self._log_scan_offset = new_offset
                self._log_scan_tail = new_tail
            if matched_marker is not None and self._fatal_log_marker is None:
                self._fatal_log_marker = matched_marker
            return self._fatal_log_marker

    def poll(self) -> Optional[int]:
        """Return server process exit code if exited, or None if running/not started."""
        with self._state_lock:
            server_process = self._server_process
        if server_process is None:
            return self._exit_code
        rc = server_process.poll()
        if rc is not None:
            with self._state_lock:
                self._exit_code = rc
        return rc

    def is_alive(self) -> bool:
        """Return True iff the managed server process is running with no fatal crash marker."""
        with self._state_lock:
            server_process = self._server_process
        if server_process is None:
            return False
        rc = server_process.poll()
        if rc is not None:
            with self._state_lock:
                self._exit_code = rc
            return False
        return self._scan_fatal_log_marker() is None

    def _probe_http_health(self) -> Tuple[bool, str]:
        url = f"http://127.0.0.1:{self.port}{self._health_check_path}"
        try:
            resp = requests.get(url, timeout=self._HEALTH_PROBE_TIMEOUT_S)
            if resp.status_code == 200:
                return True, "ok"
            return False, f"HTTP {resp.status_code} from {url}"
        except Exception as e:
            return False, f"health probe error for {url}: {e!r}"

    def _raise_if_process_or_log_dead(self) -> None:
        with self._state_lock:
            server_process = self._server_process
            stop_requested = self._stop_requested
            cached_exit_code = self._exit_code
        if server_process is not None:
            rc = server_process.poll()
            if rc is not None:
                with self._state_lock:
                    self._exit_code = rc
                msg = self._format_exit_status(server_process.pid, rc)
                logging.error("Server health check failed: %s", msg)
                self._log_crash_once()
                raise ServerExitedError(msg)
        elif stop_requested or cached_exit_code is not None:
            msg = (
                f"Server process is not running (exit code {cached_exit_code})"
                if cached_exit_code is not None
                else "Server process is not running (already stopped)"
            )
            logging.error("Server health check failed: %s", msg)
            self._log_crash_once()
            raise ServerExitedError(msg)

        marker = self._scan_fatal_log_marker()
        if marker is not None:
            pid = server_process.pid if server_process is not None else None
            msg = (
                f"Server process pid={pid} logged fatal crash marker "
                f"'{marker}' in {self._log_file}"
            )
            logging.error("Server health check failed: %s", msg)
            self._log_crash_once()
            raise ServerExitedError(msg)

    def check_alive(self, probe_http: bool = False) -> None:
        """Raise ServerExitedError immediately if the server has died.

        Checks:
          1. server_process.poll() is not None (process exited or signaled).
          2. Incremental scan of process.log for fatal process_manager markers.
          3. When probe_http=True (intended only after a 0-success batch), probes
             GET http://127.0.0.1:{port}{health_check_path} with a short timeout,
             re-checking process/log status and retrying once before raising.
        """
        self._raise_if_process_or_log_dead()
        if not probe_http:
            return

        healthy, detail = self._probe_http_health()
        if healthy:
            return

        self._raise_if_process_or_log_dead()
        time.sleep(self._HEALTH_PROBE_RETRY_DELAY_S)
        self._raise_if_process_or_log_dead()

        healthy, retry_detail = self._probe_http_health()
        if healthy:
            return

        pid = self.server_pid
        msg = (
            f"Server process pid={pid} failed HTTP health probe after retry: "
            f"{retry_detail} (initial: {detail})"
        )
        logging.error("Server health check failed: %s", msg)
        self._log_crash_once()
        raise ServerExitedError(msg)

    def wait_sever_done(self, timeout: int = 1600):
        from rtp_llm.utils.util import wait_sever_done

        # Keep the process being probed even if stop_server clears shared state.
        with self._state_lock:
            server_process = self._server_process
        # Health check uses START_PORT (self._port). The VIT server (VIT_SEPARATION==1)
        # exposes /health on its http port only after its preprocess engine and gRPC
        # server finish initializing, so it goes through the same readiness probe as the
        # LLM server instead of being assumed ready.
        result = server_process is not None and wait_sever_done(
            server_process, int(self._port), timeout, self._health_check_path
        )
        if not result:
            with self._state_lock:
                rc = server_process.poll() if server_process is not None else None
                # A concurrent stop may have detached this same process already.
                # Do not overwrite diagnostics for a subsequently launched child.
                if (
                    self._server_process is None
                    or self._server_process is server_process
                ):
                    self._exit_code = rc
            pid = server_process.pid if server_process is not None else None
            if server_process is None:
                logging.warning(
                    "Server process is unavailable; health check was not started"
                )
            elif rc is not None:
                logging.warning(self._format_exit_status(pid, rc))
            else:
                logging.warning(
                    f"Server process pid={pid} still alive, health check timed out after {timeout}s"
                )
            self.print_process_log()
        return result

    def start_server(
        self,
        model_path: Optional[str] = None,
        model_type: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        lora_infos: Optional[Dict[str, Any]] = None,
        ptuning_path: Optional[str] = None,
        log_to_file: bool = True,
        timeout: int = 1600,
        *,
        wait_ready: bool = True,
        server_module: str = "rtp_llm.start_server",
    ):
        role_log_name = self._role_name + "_logs"
        current_env: Dict[str, str] = {
            name: value
            for name, value in os.environ.items()
            if name not in self._inherited_env_exclude
        }
        if model_path is None:
            model_path = current_env.get("CHECKPOINT_PATH")
        if model_type is None:
            model_type = current_env.get("MODEL_TYPE")
        if tokenizer_path is None:
            tokenizer_path = current_env.get("TOKENIZER_PATH", model_path)

        for k, v in self._env_args.items():
            if v is not None:
                current_env[k] = v

        if model_type is not None:
            current_env[MODEL_TYPE] = model_type
        if model_path is not None:
            current_env[CHECKPOINT_PATH] = model_path
        current_env[LOG_PATH] = role_log_name

        effective_tok = tokenizer_path if tokenizer_path is not None else model_path
        if effective_tok is not None:
            current_env[TOKENIZER_PATH] = effective_tok
        if lora_infos is not None:
            current_env[LORA_INFO] = json.dumps(lora_infos)
        if ptuning_path is not None:
            current_env[PTUNING_PATH] = ptuning_path

        current_env["START_PORT"] = str(self._port)
        if self._device_ids:
            current_env["CUDA_VISIBLE_DEVICES"] = ",".join(
                [str(_) for _ in self._device_ids]
            )

        # Set DeepGEMM JIT cache directory to use a persistent global cache
        # instead of the temporary test.outputs directory. This allows kernel
        # cache reuse across test runs, avoiding expensive JIT compilation overhead.
        # Skip when the JIT cache manager is active (REMOTE_JIT_DIR set): a preset
        # DG_JIT_CACHE_DIR makes jit_cache_manager.resolve_scope drop the deep_gemm
        # component inside the server process, forking the scope_id away from the
        # one out-of-server callers compute (breaks jit_cache_deepseek_v2_lite,
        # which asserts the publisher uploads under the test-computed scope).
        if (
            "DG_JIT_CACHE_DIR" not in current_env
            and not current_env.get("REMOTE_JIT_DIR", "").strip()
        ):
            home_dir = os.environ.get("HOME", os.path.expanduser("~"))
            configure_cache_env(
                "DG_JIT_CACHE_DIR",
                os.path.join(home_dir, ".deep_gemm"),
                automatic=False,
                environ=current_env,
            )

        bazel_outputs_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", os.getcwd())
        cwd_path = os.environ.get("MAGA_SERVER_WORK_DIR", bazel_outputs_dir)
        with self._state_lock:
            self._exit_code = None
            self._log_scan_offset = 0
            self._log_scan_tail = ""
            self._fatal_log_marker = None
            self._crash_log_printed = False
        # 创建一个文件来存储子进程的日志
        self._log_file = (
            f"{bazel_outputs_dir}/{role_log_name}/{self._process_file_name}"
        )
        logging.info(f"日志文件:{self._log_file}")
        if log_to_file:
            os.makedirs(f"{bazel_outputs_dir}/{role_log_name}/", exist_ok=True)
            self._log_file = (
                f"{bazel_outputs_dir}/{role_log_name}/{self._process_file_name}"
            )
            self._file_stream = open(self._log_file, "w")
        logging.info(f"smoke_args_str: {self._smoke_args_str}")
        # Parse smoke_args_str (single string with all arguments) into list
        parsed_args = shlex.split(self._smoke_args_str)

        # Handle --multi_task_prompt argument: convert relative path to absolute path
        for i in range(len(parsed_args)):
            if parsed_args[i] == "--multi_task_prompt" and i + 1 < len(parsed_args):
                path = parsed_args[i + 1]
                if not os.path.isabs(path):
                    parsed_args[i + 1] = os.path.join(os.getcwd(), path)
                    logging.info(
                        f"Converted --multi_task_prompt path from '{path}' to '{parsed_args[i + 1]}'"
                    )
                break

        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception as e:
            logging.warning(
                "failed to disable core dumps for server subprocesses: %s", e
            )

        logging.info(
            "[%s] CUDA_VISIBLE_DEVICES for subprocess: %s",
            self._role_name,
            current_env.get("CUDA_VISIBLE_DEVICES", "<not set>"),
        )
        python_bin = os.environ.get("RTP_PYTHON_BIN", sys.executable)
        # Defer Python handlers until the new child is registered. Otherwise a
        # handler raising between Popen and assignment loses the only handle to
        # the child. Unlike a blocked signal mask, this is not inherited by exec.
        handlers = {}
        pending_signals = []

        def defer_signal(signal_number, _frame):
            pending_signals.append(signal_number)

        try:
            if threading.current_thread() is threading.main_thread():
                for signal_number in (signal_mod.SIGINT, signal_mod.SIGTERM):
                    handler = signal_mod.getsignal(signal_number)
                    if handler != signal_mod.SIG_IGN:
                        handlers[signal_number] = handler
                        signal_mod.signal(signal_number, defer_signal)
            with self._state_lock:
                p = subprocess.Popen(
                    self._process_prefix
                    + [python_bin, "-m", server_module]
                    + parsed_args,
                    env=current_env,
                    stdout=self._file_stream,
                    stderr=self._file_stream,
                    cwd=cwd_path,
                )
                self._server_process = p
                # Keep psutil's PID + creation-time identity from launch. Never
                # reconstruct a process from a possibly recycled PID at stop.
                try:
                    self._server_identity = psutil.Process(p.pid)
                except psutil.NoSuchProcess:
                    self._server_identity = None
                self._exit_code = None
                stop_requested = self._stop_requested
        finally:
            for signal_number, handler in handlers.items():
                signal_mod.signal(signal_number, handler)
            if pending_signals:
                # Re-deliver only the first interruption; repeated signals must
                # not replace the original exception during stack unwinding.
                os.kill(os.getpid(), pending_signals[0])

        if stop_requested:
            logging.warning(
                "Server pid=%d was started after a stop request; stopping it now",
                p.pid,
            )
            self.stop_server()
            return False

        if not wait_ready:
            return True

        return self.wait_sever_done(timeout)

    def stop_server(self):
        # Serialize shutdowns without holding the state lock across process waits.
        with self._stop_lock:
            return self._stop_server()

    def _stop_server(self):
        with self._state_lock:
            self._stop_requested = True
            server_process = self._server_process
            parent = self._server_identity
            rc = server_process.poll() if server_process is not None else None
            if server_process is not None and rc is not None:
                self._exit_code = rc
                self._server_process = None
                self._server_identity = None

        if server_process is not None and rc is None:
            try:
                if parent is None or not parent.is_running():
                    raise psutil.NoSuchProcess(server_process.pid)
                # 只 kill start_server 会残留 frontend/dash_sc/vit；测试侧须在此递归 kill。
                logging.info("stop server and children: %d", server_process.pid)
                children = list(
                    parent.children(recursive=True)
                )  # 获取所有子进程（递归）
                for child in children:
                    child.terminate()  # 先尝试优雅终止
                _, alive = psutil.wait_procs(children, timeout=5)
                for child in alive:
                    child.kill()  # 强制终止未退出的进程
                parent.terminate()
                # 添加超时机制，避免永久阻塞
                try:
                    server_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logging.warning(
                        "Parent process did not exit gracefully, force killing"
                    )
                    parent.kill()
                    server_process.wait(timeout=5)
            except Exception as e:
                logging.error(
                    "stop_server: pid=%s already gone (%s); its children are "
                    "orphaned and will not be reclaimed here",
                    getattr(server_process, "pid", "?"),
                    e,
                )
            finally:
                # Popen must reap its own child. psutil.Process.wait() can consume
                # waitpid first, causing Popen to report a fabricated zero code.
                with self._state_lock:
                    if self._server_process is server_process:
                        rc = server_process.poll()
                        self._exit_code = rc
                        if rc is not None:
                            self._server_process = None
                            self._server_identity = None
        if self._file_stream is not None:
            self._file_stream.close()
            self._file_stream = None
        return True

    def visit(
        self,
        query: Dict[str, Any],
        retry_times: int,
        endpoint: str = "/",
        expected_status_code: Any = 200,
    ):
        logging.info(f"retry times: {retry_times}")
        if isinstance(expected_status_code, (list, tuple, set)):
            expected_status_codes = set(expected_status_code)
        else:
            expected_status_codes = {expected_status_code}
        port_offset = 0
        # for dp test, random select dp for visit
        if int(self._env_args.get("DP_SIZE", 1)) > 1:
            port_offset = (
                random.randint(0, int(self._env_args.get("DP_SIZE", 1)) - 1)
                * MIN_WORKER_INFO_PORT_NUM
                + port_offset
            )

        url = f"http://0.0.0.0:{int(self._port) + port_offset}{endpoint}"

        for _ in range(retry_times):
            try:
                logging.info(f"curl {url} -d '{json.dumps(query)}'")
                response = requests.post(url, json=query, timeout=self._REQUEST_TIMEOUT)
                if response.status_code in expected_status_codes:
                    logging.debug("%s", response.text)
                else:
                    logging.warning(
                        f"POST请求失败，状态码：{response.status_code}, 错误信息{response.text}"
                    )
                    time.sleep(1)
                    continue

                is_streaming = (
                    response.headers.get("Transfer-Encoding", None) == "chunked"
                )

                if is_streaming:
                    return True, [x for x in response.iter_lines()]
                else:
                    return True, response.text
            except Exception as e:
                logging.warning(f"请求错误:[{str(e)}]")
            finally:
                sys.stdout.flush()
        logging.warning("超过重试次数")
        self.print_process_log()
        return False, None

    # Emit at most this many lines per logging record. A single huge record is
    # what CI log-size caps truncate, and the traceback usually sits early in a
    # server log, so it is the first thing lost.
    _LOG_CHUNK_LINES = 200
    # (connect, read) socket timeouts so a stalled engine surfaces as an exception, not an infinite recv.
    _REQUEST_TIMEOUT = (30, 600)
    # Hard ceiling for a "full" dump so a multi-GB engine log cannot blow up the
    # CI log. Head is kept for load-time errors, tail for shutdown state.
    _FULL_DUMP_MAX_LINES = 4000

    def _scan_log_bounded(self, path: str, tail_lines: int, head_lines: int):
        """One streaming pass, memory bounded by the caps rather than file size.

        readlines() over the whole file defeated the point of the caps below: an
        engine log can reach gigabytes, and the process doing the diagnosing would
        die of memory exhaustion before any truncation applied, losing exactly the
        diagnostic this function exists to print.

        Returns (head, tail, total, blocks): the first head_lines, the last
        tail_lines, the true line count, and at most the last 3 traceback blocks.
        """
        head = []
        tail = collections.deque(maxlen=max(tail_lines, 1))
        blocks = collections.deque(maxlen=3)
        cur = []
        total = 0
        with open(path, "r") as fh:
            for line in fh:
                total += 1
                if len(head) < head_lines:
                    head.append(line)
                tail.append(line)
                # Same block rule as _traceback_blocks, applied streaming: a
                # header opens a block, indented frames continue it, and the first
                # non-indented line closes it.
                if "Traceback (most recent call last)" in line:
                    if cur:
                        blocks.append("".join(cur))
                    cur = [line]
                elif cur:
                    cur.append(line)
                    if not (line.startswith((" ", "\t")) or line.strip() == ""):
                        blocks.append("".join(cur))
                        cur = []
        if cur:
            blocks.append("".join(cur))
        return head, list(tail), total, list(blocks)

    @staticmethod
    def _traceback_blocks(lines: List[str]) -> List[str]:
        """Pull out complete Python traceback blocks, newest last.

        Frame lines are indented continuations, so any line-by-line filter
        shreds them; collect each block whole so the root cause stays readable.
        """
        out: List[str] = []
        i, n = 0, len(lines)
        while i < n:
            if "Traceback (most recent call last)" not in lines[i]:
                i += 1
                continue
            block = [lines[i].rstrip()]
            i += 1
            while i < n and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].rstrip())
                i += 1
            if i < n:  # terminating "SomeError: msg" line
                block.append(lines[i].rstrip())
                i += 1
            out.append("\n".join(block))
        return out

    def _emit_chunked(self, lines: List[str]) -> None:
        for start in range(0, len(lines), self._LOG_CHUNK_LINES):
            chunk = lines[start : start + self._LOG_CHUNK_LINES]
            logging.warning("".join(chunk).rstrip())

    def print_process_log(self, max_lines: int = 0):
        """Print server process log. If max_lines > 0, only print last N lines."""
        if self._log_file is None:
            return
        if self._file_stream is not None:
            try:
                self._file_stream.flush()
            except Exception:
                pass
        try:
            if not os.path.exists(self._log_file):
                logging.warning(f"Log file {self._log_file} does not exist")
                return
            if max_lines > 0:
                want_head, want_tail = 0, max_lines
            else:
                want_head = self._FULL_DUMP_MAX_LINES // 2
                want_tail = self._FULL_DUMP_MAX_LINES - want_head
            head, tail, total, blocks = self._scan_log_bounded(
                self._log_file, want_tail, want_head
            )
            if total == 0:
                logging.warning(f"Log file {self._log_file} is empty")
                return

            logging.warning("=" * 80)
            logging.warning(f"Server process log ({self._log_file}):")
            logging.warning("=" * 80)

            # Root cause first, so truncation downstream cannot hide it, and
            # chunked like everything else: a traceback emitted as a single record
            # is exactly what a CI log-size cap eats, which is the failure this
            # reordering existed to avoid.
            if blocks:
                logging.warning(
                    f"--- root cause candidates: showing last {len(blocks)} "
                    f"traceback(s) ---"
                )
                for block in blocks:
                    self._emit_chunked(block.splitlines(keepends=True))
                    logging.warning("-" * 40)

            if max_lines > 0:
                if total > max_lines:
                    logging.warning(f"... ({total - max_lines} lines truncated)")
            elif total > self._FULL_DUMP_MAX_LINES:
                logging.warning(f"--- first {len(head)} lines ---")
                self._emit_chunked(head)
                logging.warning(
                    f"... ({total - self._FULL_DUMP_MAX_LINES} lines omitted) ..."
                )
                logging.warning(f"--- last {len(tail)} lines ---")

            self._emit_chunked(tail)
            logging.warning("=" * 80)
        except Exception as e:
            logging.warning(f"Failed to read log file {self._log_file}: {e}")
