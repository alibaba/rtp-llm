# -*- coding: utf-8 -*-
"""Dual-port single-process TPU WorkerServer launcher (L3)."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path
from typing import List, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rtp_llm.tpu.worker import server as _worker_server  # noqa: E402


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-port TPU WorkerServer (Prefill + Decode)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--prefill-port", type=int, required=True)
    p.add_argument("--decode-port", type=int, required=True)
    p.add_argument("--runner", default="qwen35")
    p.add_argument("--conn-timeout", type=float, default=None)
    p.add_argument("--max-connections", type=int, default=0)
    p.add_argument("--log-level", default="INFO", dest="log_level")
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.prefill_port == args.decode_port:
        raise ValueError(f"--prefill-port and --decode-port must differ (got {args.prefill_port})")
    return args


def _serve_pair(args: argparse.Namespace) -> int:
    rf = _worker_server._resolve_runner_factory(args.runner)
    servers: List[_worker_server.WorkerServer] = [
        _worker_server.WorkerServer(
            host=args.host, port=port, runner_factory=rf,
            conn_timeout_s=args.conn_timeout, max_connections=args.max_connections,
        )
        for port in (args.prefill_port, args.decode_port)
    ]
    errors: List[BaseException] = []
    threads: List[threading.Thread] = []
    try:
        for srv in servers:
            srv._bind()

        def _stop_all(*_args: object) -> None:
            for srv in servers:
                srv.shutdown()

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, _stop_all)

        for name, srv in zip(("prefill", "decode"), servers):
            def _run(target: _worker_server.WorkerServer = srv, role: str = name) -> None:
                try:
                    target.serve_forever()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                    _worker_server.LOGGER.exception("%s worker server loop failed", role)
                    _stop_all()

            t = threading.Thread(target=_run, name=f"tpu-multi-port-{name}", daemon=True)
            threads.append(t)
            t.start()

        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    finally:
        for srv in servers:
            srv.shutdown()
        for t in threads:
            t.join(timeout=2.0)
    return 1 if errors else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=_worker_server._LOG_LEVELS.get(args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s",
    )
    from rtp_llm.tpu.protocol import install_soft_watchdog

    install_soft_watchdog()
    return _serve_pair(args)


if __name__ == "__main__":
    raise SystemExit(main())
