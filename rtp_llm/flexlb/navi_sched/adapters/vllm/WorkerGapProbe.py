"""Bounded, opt-in Worker-local engine boundary capture."""
import inspect
import itertools
import json
import os
import re
import stat
import threading
import time
from functools import wraps
from pathlib import Path

DIRECTORY = Path("/tmp/navi-sched-worker-gap")
MAX_EVENTS = 25000
MAX_SECONDS = 45
MAX_IDS = 16


class _Sink:
    def __init__(self, path):
        self.path = path
        self.fd = None

    def info(self, message, *args):
        if self.fd is None:
            self.fd = os.open(
                self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
        data = (message + "\n").encode()
        if os.write(self.fd, data) != len(data):
            raise OSError("Short Worker gap diagnostic write")
        if '"stage":"capture_end"' in message:
            os.close(self.fd)
            self.fd = None


class _Probe:
    def __init__(self, observer, core, emitter_factory):
        self.observer, self.core = observer, core
        self.emitter_factory = emitter_factory
        self.next_check_ns = 0
        self.deadline_ns = 0
        self.seen = None
        self.emitter = self.sink = None
        self.events = self.losses = self.overhead_ns = 0
        self.sequence = itertools.count()
        self.failures = 0
        self.hooks = []
        self.owner_thread = threading.get_ident()

    def _active(self):
        now = time.monotonic_ns()
        if self.emitter is not None:
            if now < self.deadline_ns and self.events < MAX_EVENTS:
                return True
            if threading.get_ident() == self.owner_thread:
                self._finish()
            return False
        if threading.get_ident() != self.owner_thread:
            return False
        if now < self.next_check_ns:
            return False
        self.next_check_ns = now + 1_000_000_000
        try:
            directory = DIRECTORY.lstat()
            marker = DIRECTORY / "enable.json"
            entry = marker.lstat()
            if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.getuid()
                    or directory.st_mode & 0o022 or not stat.S_ISREG(entry.st_mode)
                    or entry.st_uid != os.getuid() or entry.st_size > 1024):
                return False
            config = json.loads(marker.read_text())
            capture = config["capture_id"]
            seconds = min(MAX_SECONDS, float(config["until_unix"]) - time.time())
            if (not isinstance(capture, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", capture)
                    or capture == self.seen or not 0 < seconds <= MAX_SECONDS):
                return False
            self.seen = capture
            self.sink = _Sink(DIRECTORY / ("%s-%s.jsonl" % (capture, os.getpid())))
            self.emitter = self.emitter_factory(DIRECTORY)
            self.deadline_ns = now + int(seconds * 1e9)
            self.events = self.losses = self.overhead_ns = 0
            self._emit("capture_begin", {"capture_id": capture, "hooks": self.hooks})
            return True
        except Exception:
            return False

    @staticmethod
    def _queue(queue):
        if queue is None:
            return {"count": -1, "ids": [], "statuses": [], "truncated": False}
        values = list(itertools.islice(iter(queue), MAX_IDS))
        ids, statuses = [], []
        for value in values:
            ids.append(str(getattr(value, "request_id", value))[:128])
            status_ = getattr(value, "status", None)
            statuses.append(str(getattr(status_, "name", status_))[:64])
        return {"count": len(queue), "ids": ids, "statuses": statuses,
                "truncated": len(queue) > len(values)}

    def _snapshot(self):
        scheduler = self.core.scheduler
        result = {
            "running": self._queue(getattr(scheduler, "running", None)),
            "waiting": self._queue(getattr(scheduler, "waiting", None)),
            "requests_count": len(getattr(scheduler, "requests", {})),
            "batch_queue_count": len(getattr(self.core, "batch_queue", None) or ()),
        }
        queue = getattr(self.core, "input_queue", None)
        if queue is not None:
            result["input_queue_qsize_approximate"] = queue.qsize()
        return result

    def _emit(self, stage, extra):
        row = {"version": 1, "stage": stage, "sequence": next(self.sequence),
               "pid": os.getpid(), "tid": threading.get_native_id(),
               "mono_ns": time.monotonic_ns(), "perf_ns": time.perf_counter_ns(),
               "wall_ns": time.time_ns(),
               "probe_overhead_ns_before": self.overhead_ns, **extra}
        if not self.emitter.submit(self.sink, json.dumps(row, separators=(",", ":")), ()):
            self.losses += 1
        self.events += 1

    def event(self, stage, edge, args, result=None, succeeded=None):
        started = time.monotonic_ns()
        try:
            if not self._active():
                return False
            extra = {"edge": edge, "actual_scheduler": self._snapshot()}
            if succeeded is not None:
                extra["succeeded"] = succeeded
            if stage == "input_get" and edge == "end" and isinstance(result, tuple):
                extra["input_type"] = str(result[0])[:64]
                payload = result[1] if len(result) > 1 else None
                request = payload[0] if isinstance(payload, tuple) and payload else payload
                extra["input_request_id"] = str(getattr(request, "request_id", ""))[:128]
            if stage == "schedule" and edge == "end" and result is not None:
                tokens = getattr(result, "num_scheduled_tokens", {})
                extra["scheduled_request_count"] = len(tokens)
                extra["scheduled_request_ids"] = list(itertools.islice(tokens, MAX_IDS))
                extra["scheduled_ids_truncated"] = len(tokens) > MAX_IDS
                extra["total_num_scheduled_tokens"] = getattr(result, "total_num_scheduled_tokens", -1)
                extra["scheduler_output_key"] = id(result)
            if stage in ("execute_submit", "prepare_execution") and args:
                extra["scheduler_output_key"] = id(args[0])
            if stage in ("forward_prepare", "enqueue_forward") and args:
                batch = args[0]
                extra["native_batch_id"] = getattr(batch, "batch_id", 0)
                extra["schedule_batch_id"] = getattr(batch, "schedule_batch_id", 0)
                extra["native_ready_time_ns"] = getattr(batch, "ready_time_ns", 0)
                ids = getattr(batch, "request_ids", ())
                extra["native_request_count"] = len(ids)
                extra["native_request_ids"] = list(itertools.islice(ids, MAX_IDS))
                if stage == "enqueue_forward" and len(args) > 1:
                    extra["request_id_mapping"] = [
                        [key, str(getattr(request, "request_id", ""))[:128]]
                        for key, request in itertools.islice(args[1], MAX_IDS)
                    ]
            if stage == "backend_end" and args:
                step = args[0]
                extra["scheduler_output_key"] = getattr(step, "scheduler_output_key", 0)
                for key in ("started_ns", "submitted_ns", "future_completed_ns"):
                    extra[key] = getattr(step, key, 0)
                tokens = getattr(step, "scheduled_tokens_by_request", {})
                extra["executed_request_ids"] = list(itertools.islice(tokens, MAX_IDS))
            self._emit(stage, extra)
            return True
        except Exception:
            self.failures += 1
            return False
        finally:
            self.overhead_ns += time.monotonic_ns() - started

    def _finish(self):
        emitter = self.emitter
        if emitter is None:
            return
        try:
            self._emit("capture_end", {"events_before": self.events,
                                       "lost_events": self.losses, "probe_failures": self.failures,
                                       "probe_overhead_ns": self.overhead_ns})
        finally:
            self.emitter = self.sink = None
            emitter.close()


def install(observer, core, emitter_factory):
    if getattr(observer, "_worker_gap_probe", None) is not None:
        return observer._worker_gap_probe
    probe = _Probe(observer, core, emitter_factory)
    installed = []

    def wrap(owner, name, stage):
        original = getattr(owner, name, None)
        if not callable(original):
            return

        if inspect.iscoroutinefunction(original):
            @wraps(original)
            async def call(*args, **kwargs):
                probe.event(stage, "begin", args)
                result, succeeded = None, False
                try:
                    result = await original(*args, **kwargs)
                    succeeded = True
                    return result
                finally:
                    probe.event(stage, "end", args, result, succeeded)
        else:
            @wraps(original)
            def call(*args, **kwargs):
                probe.event(stage, "begin", args)
                result, succeeded = None, False
                try:
                    result = original(*args, **kwargs)
                    succeeded = True
                    return result
                finally:
                    probe.event(stage, "end", args, result, succeeded)
        setattr(owner, name, call)
        installed.append((owner, name, original))
        probe.hooks.append(stage)

    try:
        for owner, name, stage in (
            (core, "_process_input_queue", "process_input"),
            (core, "_process_engine_step", "engine_round"),
            (core.input_queue, "get", "input_get"),
            (core.scheduler, "schedule", "schedule"),
            (core.scheduler, "update_from_output", "update_output"),
            (observer, "_prepare_execution_step", "prepare_execution"),
            (getattr(core, "model_executor", None), "execute_model", "execute_submit"),
            (observer, "_end_backend_execution", "backend_end"),
            (observer, "_prepare_rendered_batch", "forward_prepare"),
            (observer, "_enqueue_forward_batch", "enqueue_forward"),
        ):
            wrap(owner, name, stage)
    except Exception:
        for owner, name, original in reversed(installed):
            setattr(owner, name, original)
        raise
    observer._worker_gap_probe = probe
    return probe
