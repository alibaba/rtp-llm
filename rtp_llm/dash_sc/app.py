"""DashScApp: standalone process hosting the DashSc gRPC server.

Parallel to ``FrontendApp`` but only serves the predict_v2 gRPC wire. Owns its own
asyncio event loop (the ``enqueue`` coroutine needs one) and its own
``BackendRPCServerVisitor`` so the two protocols can iterate independently.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import signal
import threading
import time
import traceback
from typing import TYPE_CHECKING, Callable, List, Optional

from rtp_llm.config.engine_config import derive_grammar_compile_threads
from rtp_llm.config.grammar_tokenizer_info import (
    build_model_grammar_tokenizer_info_json,
)
from rtp_llm.config.log_config import get_log_path
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.response_format import normalize_think_tag
from rtp_llm.dash_sc.inference.grammar_validator import GrammarValidator
from rtp_llm.dash_sc.inference.servicer import (
    DashScInferenceServicer,
    ImagePlaceholderMapping,
    build_think_runtime,
)
from rtp_llm.dash_sc.proxy.servicer import DashScProxyServicer
from rtp_llm.dash_sc.repetition_monitor import (
    OutputRepetitionConfig,
    RequestRepetitionMonitorConfig,
    ToolCallLoopConfig,
    ToolCallMarkerConfig,
)
from rtp_llm.dash_sc.server import DashScGrpcServer
from rtp_llm.frontend.tokenizer_factory.tokenizer_factory import TokenizerFactory
from rtp_llm.metrics import kmonitor
from rtp_llm.model_factory import ModelFactory
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.ops import TaskType
from rtp_llm.server.backend_rpc_server_visitor import create_backend_rpc_server_visitor
from rtp_llm.telemetry import init_telemetry, shutdown_telemetry
from rtp_llm.utils.scr.template_utils import register_server_config_template_hook

if TYPE_CHECKING:
    from rtp_llm.config.model_config import ModelConfig
    from rtp_llm.config.py_config_modules import (
        GenerateEnvConfig,
        RepetitionDetectionConfig,
    )
    from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer

_PROXY_MODE_ENV_KEY = "DASH_SC_GRPC_PROXY_MODE"
_FORWARD_ENV_KEY = "DASH_SC_GRPC_FORWARD_ADDR"

_PROXY_SERVICER_STARTUP_TIMEOUT_S = 30.0
_SERVICER_CLOSE_TIMEOUT_S = 10.0
_BIND_BARRIER_TIMEOUT_S = 600.0
_PRE_STOP_DRAIN_SECONDS_ENV = "DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS"
_PRE_STOP_DRAIN_HEADROOM_SECONDS_ENV = "RTP_LLM_PRE_STOP_DRAIN_HEADROOM_SECONDS"
_DEFAULT_PRE_STOP_DRAIN_SECONDS = 120.0


def _init_trace_telemetry() -> None:
    try:
        # Every DashScApp process is an external server owner. Unlike the
        # multi-rank engine, it must initialize its own process-level provider.
        init_telemetry("dash_sc", 0)
    except Exception as e:
        logging.warning("[DashScApp] telemetry init failed: %s", e)


def _shutdown_trace_telemetry() -> None:
    try:
        shutdown_telemetry()
    except Exception as e:
        logging.warning("[DashScApp] telemetry shutdown failed: %s", e)


def _pre_stop_drain_seconds() -> float:
    raw = os.environ.get(_PRE_STOP_DRAIN_SECONDS_ENV, "")
    if not raw:
        return _DEFAULT_PRE_STOP_DRAIN_SECONDS
    try:
        seconds = float(raw)
    except ValueError:
        return _DEFAULT_PRE_STOP_DRAIN_SECONDS
    return max(0.0, seconds)


def _pre_stop_drain_headroom_seconds(shutdown_timeout: float) -> float:
    raw = os.environ.get(_PRE_STOP_DRAIN_HEADROOM_SECONDS_ENV, "")
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            logging.warning(
                "Invalid %s=%r, using default pre-stop drain headroom",
                _PRE_STOP_DRAIN_HEADROOM_SECONDS_ENV,
                raw,
            )
    return min(60.0, max(1.0, float(shutdown_timeout) * 0.10))


def _is_proxy_mode_enabled() -> bool:
    return os.environ.get(_PROXY_MODE_ENV_KEY, "").strip() == "1" or bool(
        os.environ.get(_FORWARD_ENV_KEY, "").strip()
    )


def _wait_for_bind_barrier(bind_barrier, rank_id: int, server_id: int) -> None:
    if bind_barrier is None:
        return
    logging.info(
        "[DashScApp] waiting at gRPC bind barrier rank_id=%s server_id=%s",
        rank_id,
        server_id,
    )
    try:
        arrival_index = bind_barrier.wait(timeout=_BIND_BARRIER_TIMEOUT_S)
    except threading.BrokenBarrierError as e:
        raise RuntimeError(
            f"DashSc gRPC bind barrier failed for rank {rank_id} server {server_id}"
        ) from e
    logging.info(
        "[DashScApp] gRPC bind barrier released rank_id=%s server_id=%s "
        "arrival_index=%s",
        rank_id,
        server_id,
        arrival_index,
    )


def _abort_bind_barrier(bind_barrier) -> None:
    if bind_barrier is None:
        return
    try:
        bind_barrier.abort()
    except Exception as e:
        logging.warning("[DashScApp] failed to abort gRPC bind barrier: %s", e)


def _image_placeholder_mapping(
    model_config: ModelConfig, tokenizer: BaseTokenizer
) -> ImagePlaceholderMapping | None:
    mm_config = model_config.mm_model_config
    if not mm_config.is_multimodal:
        return None
    mm_params = model_config.mm_related_params
    special_tokens = mm_params.special_tokens
    special_token_ids = mm_params.special_token_ids
    if (
        "image_placeholder" not in special_tokens
        or "image_token_index" not in special_token_ids
    ):
        return None
    source = special_tokens["image_placeholder"]
    target = special_token_ids["image_token_index"]
    if not source or target is None or mm_config.mm_sep_tokens != [[target]]:
        return None

    source_ids = tuple(tokenizer.encode(source))
    if source_ids == (target,):
        return None
    if not source_ids or target in source_ids:
        raise ValueError("Invalid tokenizer IDs for the upstream image placeholder")
    return ImagePlaceholderMapping(source_ids=source_ids, target_id=target)


def _v41_image_processor_config(model_config):
    if model_config.model_type not in ("deepseek_v41", "deepseek_v41_dspark"):
        return None
    from rtp_llm.config.dsv41_config import V41Config
    from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_processor import (
        V41ImageProcessorConfig,
    )

    # deepseek_v41_config is the flattened text execution config. Vision
    # preprocessing consumes the full checkpoint config owned by the MM mixin.
    raw = model_config.mm_related_params.config["v41_config"]
    return V41ImageProcessorConfig.from_model_config(V41Config.from_dict(raw))


class DashScShutdownManager:
    """Tracks DashSc draining state and accepted in-flight RPCs."""

    def __init__(self) -> None:
        self._lock = threading.Condition(threading.Lock())
        self._unavailable = False
        self._draining = False
        self._drain_reason = ""
        self._drain_started_at: Optional[float] = None
        self._active_requests = 0

    def start_unavailable(self, reason: str) -> None:
        kmonitor.set_serving(False)
        with self._lock:
            if self._unavailable:
                return
            self._unavailable = True
            self._drain_reason = reason
            self._drain_started_at = time.time()
            active_requests = self._active_requests
        logging.info(
            "[DashScApp] entering pre-stop unavailable state, reason=%s, active_requests=%s",
            reason,
            active_requests,
        )

    def start_draining(self, reason: str) -> None:
        kmonitor.set_serving(False)
        with self._lock:
            if self._draining:
                return
            self._unavailable = True
            self._draining = True
            self._drain_reason = reason
            if self._drain_started_at is None:
                self._drain_started_at = time.time()
            active_requests = self._active_requests
        logging.info(
            "[DashScApp] entering graceful shutdown drain, reason=%s, active_requests=%s",
            reason,
            active_requests,
        )

    def is_draining(self) -> bool:
        with self._lock:
            return self._draining

    def is_unavailable(self) -> bool:
        with self._lock:
            return self._unavailable

    def drain_reason(self) -> str:
        with self._lock:
            return self._drain_reason

    def drain_elapsed_seconds(self) -> float:
        with self._lock:
            if self._drain_started_at is None:
                return 0.0
            return time.time() - self._drain_started_at

    def try_begin_request(self) -> bool:
        with self._lock:
            if self._unavailable:
                return False
            self._active_requests += 1
            return True

    def finish_request(self) -> int:
        with self._lock:
            if self._active_requests <= 0:
                logging.warning("[DashScApp] active RPC counter underflow during drain")
                self._active_requests = 0
                return 0
            self._active_requests -= 1
            active_requests = self._active_requests
            if active_requests == 0:
                self._lock.notify_all()
            return active_requests

    def active_request_count(self) -> int:
        with self._lock:
            return self._active_requests

    def wait_for_no_active_requests(self, timeout: Optional[float]) -> bool:
        deadline = (
            None if timeout is None or timeout < 0 else time.monotonic() + timeout
        )
        with self._lock:
            while self._active_requests > 0:
                if deadline is None:
                    wait_s = 1.0
                else:
                    wait_s = deadline - time.monotonic()
                    if wait_s <= 0:
                        return False
                    wait_s = min(1.0, wait_s)
                self._lock.wait(wait_s)
            return True


async def _create_proxy_servicer_on_loop(
    *,
    dash_sc_grpc_config=None,
    rank_id: Optional[int] = None,
    server_id: str = "",
) -> DashScProxyServicer:
    """Construct proxy servicer inside the running asyncio owner loop.

    Outbound ``grpc.aio.Channel`` objects are event-loop affine, but the shared
    channel cache builds them lazily when a request first uses an address.
    """
    return DashScProxyServicer(
        dash_sc_grpc_config=dash_sc_grpc_config, rank_id=rank_id, server_id=server_id
    )


DashScAppServicer = DashScInferenceServicer | DashScProxyServicer


def _derive_echo_prefix_ids(
    generate_env_config: GenerateEnvConfig, base_tok: BaseTokenizer
) -> List[int]:
    """Encode ``generate_env_config.think_start_tag`` once to produce the prefill token ids.

    DashSC resolves an omitted request mode to adaptive independently of
    ``THINK_MODE``, so the startup metadata must not be gated by that OpenAI
    default. An empty ``think_start_tag`` disables the prefix. Fail-open
    tokenizer errors return ``[]`` and log a warning.
    """
    tag = normalize_think_tag(generate_env_config.think_start_tag or "")
    if not tag:
        return []
    try:
        ids = list(base_tok.tokenizer.encode(tag, add_special_tokens=False))
    except Exception as e:
        logging.warning("[DashScApp] echo_prefix derive failed: %s", e)
        return []
    logging.info("[DashScApp] echo_prefix_ids=%s (think_start_tag=%r)", ids, tag)
    return ids


def _tokenize_marker_text(base_tok: BaseTokenizer, text: str) -> List[int]:
    tokenizer = base_tok.tokenizer
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(text)
    return [int(token_id) for token_id in token_ids]


def _build_repetition_monitor_config(
    config: RepetitionDetectionConfig, base_tok: BaseTokenizer | None = None
) -> RequestRepetitionMonitorConfig:
    output_config = OutputRepetitionConfig(
        enabled=config.output_repetition_monitor,
        min_repeats=config.output_repetition_min_repeats,
        min_duplicate_tokens=config.output_repetition_min_dup_tokens,
        max_period=config.output_repetition_max_period,
        non_contiguous_min_span=config.noncontig_repeat_min_span_tokens,
        non_contiguous_min_occurrences=config.noncontig_repeat_min_occurrences,
        non_contiguous_max_span=config.noncontig_repeat_max_span_tokens,
    )
    tool_loop_config = ToolCallLoopConfig(
        enabled=config.tool_call_loop_monitor,
        repeat_threshold=config.tool_call_loop_threshold,
        max_span_tokens=config.tool_call_loop_max_span_tokens,
    )
    # Tool-call begin/end markers are a service-level constant: tokenize the
    # configured strings once here. Monitoring stays off unless both are set.
    tool_markers: tuple[ToolCallMarkerConfig, ...] = ()
    if (
        base_tok is not None
        and config.tool_call_loop_begin_marker
        and (config.tool_call_loop_end_marker)
    ):
        begin_ids = tuple(
            _tokenize_marker_text(base_tok, config.tool_call_loop_begin_marker)
        )
        end_ids = tuple(
            _tokenize_marker_text(base_tok, config.tool_call_loop_end_marker)
        )
        if begin_ids and end_ids:
            tool_markers = (ToolCallMarkerConfig(begin_ids=begin_ids, end_ids=end_ids),)
    return RequestRepetitionMonitorConfig(
        output_config=output_config,
        tool_loop_config=tool_loop_config,
        tool_markers=tool_markers,
    )


def _derive_stop_word_ids_list(
    model_config: ModelConfig, py_env_configs: PyEnvConfigs, base_tok: BaseTokenizer
) -> List[List[int]]:
    """Mirror ``openai_endpoint.__init__`` (rtp_llm/openai/openai_endpoint.py:75-150)
    stop-words assembly so the dash-sc gRPC path -- which bypasses the OpenAI endpoint
    because input is pre-tokenized upstream by dashscope-serving -- ends up with the
    same stop list. Sources merged in this order:
      1. model special_tokens (stop_words_id_list / stop_words_str_list);
      2. renderer-injected extras (e.g. GLM-5's <|user|>/<|observation|> via
         ChatGlm45Renderer._setup_stop_words);
      3. env-supplied stop_words_str / stop_words_list (with force_stop_words
         override, mirroring HTTP path semantics);
      4. str<->id bidirectional sync;
      5. dedup.
    Fail-open: any error returns [] and logs a warning so a renderer or env
    misconfiguration cannot break dash-sc startup.
    """
    try:
        gec = py_env_configs.generate_env_config
        special_tokens = model_config.special_tokens

        # Step 1: baseline from model config
        stop_words_id_list: List[List[int]] = [
            list(w) for w in (special_tokens.stop_words_id_list or [])
        ]
        stop_words_str_list: List[str] = list(special_tokens.stop_words_str_list or [])

        # Step 2: renderer extras
        params = RendererParams(
            model_type=model_config.model_type,
            max_seq_len=model_config.max_seq_len,
            eos_token_id=base_tok.eos_token_id or special_tokens.eos_token_id,
            stop_word_ids_list=list(stop_words_id_list),
            template_type=model_config.template_type,
            ckpt_path=model_config.ckpt_path,
        )
        renderer = ChatRendererFactory.get_renderer(
            base_tok,
            params,
            gec,
            py_env_configs.render_config,
            model_config.ckpt_path,
            py_env_configs.misc_config,
            py_env_configs.vit_config,
        )
        stop_words_id_list.extend(
            [list(w) for w in (renderer.get_all_extra_stop_word_ids_list() or [])]
        )

        # Step 3: env-supplied (mirror openai_endpoint.py:114-130 incl force_stop_words)
        env_str_list = json.loads(gec.stop_words_str) if gec.stop_words_str else []
        env_id_list = json.loads(gec.stop_words_list) if gec.stop_words_list else []
        if gec.force_stop_words:
            stop_words_str_list = list(env_str_list)
            stop_words_id_list = [list(w) for w in env_id_list]
        else:
            stop_words_str_list = stop_words_str_list + list(env_str_list)
            stop_words_id_list = stop_words_id_list + [list(w) for w in env_id_list]

        # Step 4: str<->id sync (mirror openai_endpoint.py:132-146)
        for ids in list(stop_words_id_list):
            try:
                w = base_tok.decode(ids)
                if w:
                    stop_words_str_list.append(w)
            except Exception:
                pass
        for s in list(stop_words_str_list):
            try:
                ids = base_tok.encode(s)
                if ids:
                    stop_words_id_list.append(list(ids))
            except Exception:
                pass

        # Step 5: dedup
        seen = set()
        out: List[List[int]] = []
        for ids in stop_words_id_list:
            t = tuple(ids)
            if t and t not in seen:
                seen.add(t)
                out.append(list(ids))
    except Exception as e:
        logging.warning("[DashScApp] stop_word derive failed: %s", e)
        return []
    logging.info("[DashScApp] derived stop_word_ids_list=%s", out)
    return out


class DashScApp:
    """Self-contained lifecycle for a per-rank DashSc gRPC server.

    Startup prepares model/tokenizer state and registers metrics, then waits at
    the local bind barrier and optional checkpoint barrier. Once released, it
    creates discovery clients, the enqueue loop, grammar workers and servicer,
    binds gRPC, notifies the parent, and waits for shutdown.
    """

    def __init__(self, py_env_configs: PyEnvConfigs):
        self.py_env_configs = py_env_configs
        self.server_config = py_env_configs.server_config
        register_server_config_template_hook(py_env_configs)
        self.dash_sc_grpc_config = py_env_configs.dash_sc_grpc_config

        self._enqueue_loop: Optional[asyncio.AbstractEventLoop] = None
        self._enqueue_loop_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        self._shutdown_started_at: Optional[float] = None
        self._shutdown_requested = False
        self._pre_stop_lock = threading.RLock()
        self._pre_stop_timer: Optional[threading.Timer] = None
        self._shutdown_manager = DashScShutdownManager()
        self._grpc_server = DashScGrpcServer(
            dash_sc_grpc_config=self.dash_sc_grpc_config
        )

    def _start_enqueue_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=_run, name="dash_sc_enqueue_loop", daemon=True)
        thread.start()
        if not ready.wait(timeout=5.0):
            raise RuntimeError("dash_sc enqueue asyncio loop failed to start")
        self._enqueue_loop = loop
        self._enqueue_loop_thread = thread
        return loop

    def _stop_enqueue_loop(self) -> None:
        loop = self._enqueue_loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        thread = self._enqueue_loop_thread
        if thread is not None:
            thread.join(timeout=5.0)
        try:
            loop.close()
        except Exception as e:
            logging.warning("[DashScApp] close enqueue loop failed: %s", e)
        self._enqueue_loop = None
        self._enqueue_loop_thread = None

    def _dispatch_signal_events(self) -> None:
        while True:
            kind, payload = self._signal_events.get()
            try:
                if kind == "barrier":
                    payload.set()
                    continue
                signum = payload
                if kind == "pre_stop":
                    logging.info(
                        "[DashScApp] received pre-stop drain signal %s", signum
                    )
                    self._start_pre_stop_watchdog(signum)
                else:
                    logging.info(
                        "[DashScApp] received signal %s, shutting down", signum
                    )
                    keep_unavailable = (
                        signum == signal.SIGTERM
                        and self._effective_pre_stop_drain_seconds() > 0
                    )
                    self._begin_shutdown(signum, start_draining=not keep_unavailable)
            except Exception:
                # Never let the dispatcher die: a lost signal means a server that
                # ignores SIGTERM.
                logging.exception("[DashScApp] signal dispatch failed for %s", payload)

    def wait_for_signal_dispatch(self, timeout: float = 5.0) -> bool:
        """Block until every signal handed over before this call was dispatched.

        The queue is FIFO with a single consumer, so a barrier that has been
        processed proves everything enqueued ahead of it was processed too. That
        is what makes it sound to assert a post-condition after signalling
        instead of racing the dispatcher.
        """
        done = threading.Event()
        self._signal_events.put(("barrier", done))
        return done.wait(timeout)

    def _install_signal_handlers(self) -> None:
        # Signal handlers run on the main thread and can be entered mid-update,
        # so they must not log or take locks: _begin_shutdown's logging can
        # re-enter the stderr writer and raise "reentrant call inside
        # <_io.BufferedWriter ...>", which escapes the handler and takes the
        # shutdown path with it. SimpleQueue.put is reentrant-safe and usable
        # from a handler, so the handlers only hand the signal over and return;
        # the worker below does the real work off the handler. Same approach as
        # FrontendApp.
        self._signal_events: "queue.SimpleQueue" = queue.SimpleQueue()
        self._signal_worker = threading.Thread(
            target=self._dispatch_signal_events,
            name="dash-sc-signal-dispatch",
            daemon=True,
        )
        self._signal_worker.start()

        def _drain_only_handler(signum, frame):
            # Signal-handler context: hand off and return.
            self._signal_events.put(("pre_stop", signum))

        def _handler(signum, frame):
            # Signal-handler context: hand off and return.
            self._signal_events.put(("exit", signum))

        try:
            try:
                pre_stop_signal = signal.SIGUSR1
            except AttributeError:
                pre_stop_signal = None
            if pre_stop_signal is not None:
                signal.signal(pre_stop_signal, _drain_only_handler)
            signal.signal(signal.SIGTERM, _handler)
            signal.signal(signal.SIGINT, _handler)
        except ValueError:
            # signal handlers can only be installed on the main thread
            logging.warning(
                "[DashScApp] signal handlers not installed (not on main thread)"
            )

    def _start_pre_stop_watchdog(self, signum: int) -> None:
        self._shutdown_manager.start_unavailable(f"signal {signum}")
        begin_shutdown_now = False
        with self._pre_stop_lock:
            if self._shutdown_requested or self._pre_stop_timer is not None:
                return
            if self._shutdown_started_at is None:
                self._shutdown_started_at = time.monotonic()
            drain_seconds = self._effective_pre_stop_drain_seconds()
            elapsed = self._shutdown_manager.drain_elapsed_seconds()
            remaining = max(0.0, drain_seconds - elapsed)
            if remaining <= 0:
                begin_shutdown_now = True
            else:
                logging.info(
                    "[DashScApp] pre-stop watchdog will force shutdown in %.3fs",
                    remaining,
                )
                timer = threading.Timer(
                    remaining,
                    self._begin_shutdown,
                    args=(signum,),
                )
                timer.daemon = True
                self._pre_stop_timer = timer
                timer.start()
        if begin_shutdown_now:
            self._begin_shutdown(signum)

    def _begin_shutdown(self, signum: int, start_draining: bool = True) -> None:
        with self._pre_stop_lock:
            if self._shutdown_requested:
                return
            self._shutdown_requested = True
            timer = self._pre_stop_timer
            self._pre_stop_timer = None
            if self._shutdown_started_at is None:
                self._shutdown_started_at = time.monotonic()
        if timer is not None:
            timer.cancel()
        if start_draining:
            self._shutdown_manager.start_draining(f"signal {signum}")
        else:
            self._shutdown_manager.start_unavailable(f"signal {signum}")
        self._shutdown_event.set()

    def _close_servicer_on_loop(self, servicer: DashScAppServicer) -> None:
        loop = self._enqueue_loop
        if loop is None:
            return

        async def _do_close() -> None:
            await servicer.close()

        try:
            asyncio.run_coroutine_threadsafe(_do_close(), loop).result(
                timeout=_SERVICER_CLOSE_TIMEOUT_S
            )
        except Exception as e:
            logging.warning("[DashScApp] servicer cleanup failed: %s", e, exc_info=True)

    def start(
        self,
        ready_pipe_writer=None,
        bind_barrier=None,
        on_ready: Optional[Callable[[], None]] = None,
        on_prebind: Optional[Callable[[], None]] = None,
    ) -> None:
        """Start the gRPC server and block on the process service loop.

        ``on_prebind`` runs after local process initialization and the local
        bind barrier, but before the network listener is created.  It is used
        by the SCR template path to make the control-plane barrier the last
        startup gate before serving.

        ``on_ready`` runs after ``start_on_loop`` has successfully bound the
        gRPC endpoint, but before this method enters its shutdown wait.  The
        callback is deliberately here (rather than in the launcher after
        ``start``) because ``start`` is a blocking, main-thread lifecycle.
        """
        servicer: DashScAppServicer | None = None
        try:
            port = self.server_config.dash_sc_grpc_server_port
            is_proxy = _is_proxy_mode_enabled()

            # Proxy mode skips model / weight loading / visitor construction;
            # the servicer is opened below on the owner loop for a consistent
            # async lifecycle.
            if not is_proxy:
                from rtp_llm.multimodal.multimodal_util import (
                    configure_oss_internal_endpoint_rewrite,
                )

                configure_oss_internal_endpoint_rewrite(
                    self.py_env_configs.vit_config.enable_oss_internal_endpoint_rewrite
                )
                model_config = ModelFactory.create_model_config(
                    model_args=self.py_env_configs.model_args,
                    lora_config=self.py_env_configs.lora_config,
                    kv_cache_config=self.py_env_configs.kv_cache_config,
                    profiling_debug_logging_config=self.py_env_configs.profiling_debug_logging_config,
                    generate_env_config=self.py_env_configs.generate_env_config,
                    embedding_config=self.py_env_configs.embedding_config,
                    quantization_config=self.py_env_configs.quantization_config,
                    render_config=self.py_env_configs.render_config,
                )

                base_tok = TokenizerFactory.create(
                    model_config.ckpt_path,
                    model_config.tokenizer_path,
                    model_config.model_type,
                )
                echo_prefix_ids = _derive_echo_prefix_ids(
                    self.py_env_configs.generate_env_config, base_tok
                )
                extra_stop_word_ids = _derive_stop_word_ids_list(
                    model_config, self.py_env_configs, base_tok
                )
                repetition_monitor_config = _build_repetition_monitor_config(
                    self.py_env_configs.repetition_detection_config,
                    base_tok,
                )
                # ``think_terminate_token_id`` <= 0 means the operator turned off
                # the in-stream "stop thinking" branch via env/args; carry that
                # through as ``None`` so the servicer skips the path entirely.
                env_terminate_id = (
                    self.py_env_configs.generate_env_config.think_terminate_token_id
                )
                think_runtime = build_think_runtime(
                    base_tok,
                    self.py_env_configs.generate_env_config,
                    model_config.model_type,
                    terminate_token_id=(
                        env_terminate_id if env_terminate_id > 0 else None
                    ),
                )
                # Admission-time grammar validation only makes sense on an LM task
                # (xgrammar is the only grammar engine; the removed backend selector
                # is gone).  Other task types leave the validator off and the engine
                # keeps its old mid-stream rejection behaviour.
                grammar_config = self.py_env_configs.grammar_config
                # Engine setup normally resolves this first, but the sandbox consumes
                # the same fanout and must not depend on that side effect.
                derive_grammar_compile_threads(
                    grammar_config, self.py_env_configs.parallelism_config
                )
                v41_processor_config = _v41_image_processor_config(model_config)

            # Register py_rtp_* metrics so ``grpc_metrics``' kmonitor.report
            # calls find their metric objects. Idempotent — matches FrontendServer.__init__
            # so dashboards/alerts see gRPC and HTTP paths under the same metric family
            # (split via the ``protocol`` tag ``grpc_metrics`` injects).
            kmonitor.init()

            _wait_for_bind_barrier(
                bind_barrier,
                self.server_config.rank_id,
                self.server_config.frontend_server_id,
            )
            if on_prebind is not None:
                on_prebind()
            # Restore resumes here with repaired identity. Create serving
            # workers and their threads only after the checkpoint barrier.
            loop = self._start_enqueue_loop()
            if is_proxy:
                fut = asyncio.run_coroutine_threadsafe(
                    _create_proxy_servicer_on_loop(
                        dash_sc_grpc_config=self.dash_sc_grpc_config,
                        rank_id=self.server_config.rank_id,
                        server_id=self.server_config.frontend_server_id,
                    ),
                    loop,
                )
                try:
                    servicer = fut.result(timeout=_PROXY_SERVICER_STARTUP_TIMEOUT_S)
                except BaseException:
                    fut.cancel()
                    raise
            else:
                backend_visitor = create_backend_rpc_server_visitor(
                    py_env_configs=self.py_env_configs,
                    model_config=model_config,
                    source_role="dash",
                )

                grammar_validator = None
                if model_config.task_type == TaskType.LANGUAGE_MODEL:
                    try:
                        grammar_validator = GrammarValidator(
                            build_model_grammar_tokenizer_info_json(
                                base_tok, model_config
                            ),
                            grammar_config,
                            self.py_env_configs.grammar_admission_config,
                        )
                    except Exception as e:
                        # xgrammar (a soft dependency) may be uninstalled or its
                        # bindings unloadable; admission validation stays off and
                        # the engine keeps its mid-stream rejection behaviour.
                        logging.warning(
                            "[DashScApp] grammar admission validator disabled: %s", e
                        )
                        grammar_validator = None
                servicer = DashScInferenceServicer(
                    backend_visitor=backend_visitor,
                    ip=self.server_config.ip,
                    port=port,
                    server_id=self.server_config.frontend_server_id,
                    echo_prefix_ids=echo_prefix_ids,
                    extra_stop_word_ids=extra_stop_word_ids,
                    tokenizer=base_tok,
                    generate_env_config=self.py_env_configs.generate_env_config,
                    think_runtime=think_runtime,
                    rank_id=self.server_config.rank_id,
                    repetition_monitor_config=repetition_monitor_config,
                    grammar_validator=grammar_validator,
                    image_placeholder_mapping=_image_placeholder_mapping(
                        model_config, base_tok
                    ),
                    v41_processor_config=v41_processor_config,
                    max_seq_len=model_config.max_seq_len,
                    monitor_interval_s=max(
                        float(self.server_config.monitor_interval or 1),
                        0.1,
                    ),
                )
            _init_trace_telemetry()
            logging.info(
                "[DashScApp] starting gRPC server rank_id=%s server_id=%s port=%s mode=%s",
                self.server_config.rank_id,
                self.server_config.frontend_server_id,
                port,
                "proxy" if is_proxy else "inference",
            )
            self._grpc_server.start_on_loop(
                loop,
                port=port,
                servicer=servicer,
                shutdown_manager=self._shutdown_manager,
                server_id=self.server_config.frontend_server_id,
                log_path=get_log_path(),
                backup_count=self.py_env_configs.profiling_debug_logging_config.log_file_backup_count,
                rank_id=self.server_config.rank_id,
            )
            if not is_proxy:
                servicer.start_metrics()
            logging.info("[DashScApp] gRPC server bound on port %s", port)
            kmonitor.start_serving_when_ready()
            if on_ready is not None:
                on_ready()
        except BaseException as e:
            kmonitor.set_serving(False)
            _abort_bind_barrier(bind_barrier)
            error_trace = traceback.format_exc()
            logging.error("[DashScApp] start failed: %s\n%s", e, error_trace)
            if ready_pipe_writer is not None:
                try:
                    ready_pipe_writer.send(
                        {
                            "status": "failed",
                            "message": str(e),
                            "traceback": error_trace,
                        }
                    )
                    ready_pipe_writer.close()
                except Exception as pipe_error:
                    logging.warning(
                        "[DashScApp] failed to send failure via pipe: %s",
                        pipe_error,
                    )
            if servicer is not None:
                self._close_servicer_on_loop(servicer)
            self._stop_enqueue_loop()
            _shutdown_trace_telemetry()
            raise

        if ready_pipe_writer is not None:
            try:
                ready_pipe_writer.send(
                    {
                        "status": "success",
                        "message": (
                            f"DashSc gRPC server started on rank "
                            f"{self.server_config.rank_id} "
                            f"server {self.server_config.frontend_server_id}"
                        ),
                    }
                )
                ready_pipe_writer.close()
            except Exception as e:
                logging.warning("[DashScApp] failed to send success via pipe: %s", e)

        self._install_signal_handlers()
        logging.info("[DashScApp] entering service loop (SIGTERM/SIGINT to stop)")
        try:
            self._shutdown_event.wait()
        finally:
            try:
                self.stop()
            finally:
                _shutdown_trace_telemetry()

    def stop(self) -> None:
        self._shutdown_manager.start_unavailable("grpc stop")
        self._sleep_before_stop_for_drain()
        grace = self._remaining_grpc_stop_grace_seconds()
        if self._shutdown_manager.active_request_count() > 0:
            logging.info(
                "[DashScApp] waiting active gRPC requests before stop: "
                "active_requests=%s, timeout=%s",
                self._shutdown_manager.active_request_count(),
                grace,
            )
            drained = self._shutdown_manager.wait_for_no_active_requests(grace)
            if drained:
                logging.info("[DashScApp] active gRPC requests drained before stop")
            else:
                logging.warning(
                    "[DashScApp] timed out waiting active gRPC requests before stop: "
                    "active_requests=%s",
                    self._shutdown_manager.active_request_count(),
                )
        self._shutdown_manager.start_draining("grpc stop")
        grace = self._remaining_grpc_stop_grace_seconds()
        logging.info(
            "[DashScApp] stopping gRPC server, active_requests=%s, grace=%s",
            self._shutdown_manager.active_request_count(),
            grace,
        )
        try:
            self._grpc_server.stop(grace)
        except Exception as e:
            logging.warning("[DashScApp] grpc_server.stop failed: %s", e)
        self._stop_enqueue_loop()

    def _remaining_grpc_stop_grace_seconds(self) -> Optional[float]:
        to = self.server_config.shutdown_timeout
        if to < 0:
            return None
        elapsed = self._shutdown_manager.drain_elapsed_seconds()
        if self._shutdown_started_at is not None:
            elapsed = max(elapsed, time.monotonic() - self._shutdown_started_at)
        return max(0.0, float(to) - elapsed)

    def _sleep_before_stop_for_drain(self) -> None:
        if self._shutdown_started_at is None:
            return
        if self._shutdown_manager.is_draining():
            return
        drain_seconds = self._effective_pre_stop_drain_seconds()
        if drain_seconds <= 0:
            return
        elapsed = self._shutdown_manager.drain_elapsed_seconds()
        remaining = drain_seconds - elapsed
        if remaining <= 0:
            return
        active_requests = self._shutdown_manager.active_request_count()
        if active_requests > 0:
            logging.info(
                "[DashScApp] pre-stop active RPC drain before grpc stop: "
                "remaining=%.3fs, active_requests=%s",
                remaining,
                active_requests,
            )
            drained = self._shutdown_manager.wait_for_no_active_requests(remaining)
            if drained:
                logging.info(
                    "[DashScApp] active gRPC requests drained in pre-stop window"
                )
            else:
                logging.warning(
                    "[DashScApp] pre-stop active RPC drain timed out: "
                    "active_requests=%s",
                    self._shutdown_manager.active_request_count(),
                )
                return

        elapsed = self._shutdown_manager.drain_elapsed_seconds()
        remaining = drain_seconds - elapsed
        if remaining <= 0:
            return
        logging.info(
            "[DashScApp] pre-stop route convergence linger before grpc stop: "
            "remaining=%.3fs",
            remaining,
        )
        time.sleep(remaining)

    def _effective_pre_stop_drain_seconds(self) -> float:
        drain_seconds = _pre_stop_drain_seconds()
        shutdown_timeout = self.server_config.shutdown_timeout
        if shutdown_timeout <= 0:
            return drain_seconds
        headroom_seconds = _pre_stop_drain_headroom_seconds(float(shutdown_timeout))
        max_drain_seconds = max(0.0, float(shutdown_timeout) - headroom_seconds)
        if drain_seconds <= max_drain_seconds:
            return drain_seconds
        logging.warning(
            "[DashScApp] clamp pre-stop drain %.3fs to %.3fs "
            "(shutdown_timeout=%ss, headroom=%.3fs)",
            drain_seconds,
            max_drain_seconds,
            shutdown_timeout,
            headroom_seconds,
        )
        return max_drain_seconds
