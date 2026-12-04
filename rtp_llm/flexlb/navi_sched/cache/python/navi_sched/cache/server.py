"""Standalone Python-wrapped Navi cache server."""

import argparse
import copy
import json
import signal

from . import _navi_sched_cache_core as core
from .config import NaviSchedCacheServerConfig, runtime_config
from .memory import container_memory_bytes


class NaviSchedCacheServer:
    def __init__(self, config: NaviSchedCacheServerConfig | None = None):
        config = copy.deepcopy(config if config is not None else NaviSchedCacheServerConfig.from_env())
        config.validate()
        self._config = config
        self._runtime = core._Runtime()
        self._closed = False
        self._closing = False
        self._drain_result = None
        limit = container_memory_bytes()
        if limit <= config.execution_reserve_bytes:
            raise ValueError("container memory is smaller than execution reserve")
        try:
            options = core._MigrationOptions()
            options.enabled = config.migration_enabled
            for name in ("rpc_timeout_ms", "max_chunks", "max_bytes", "per_target_chunks",
                         "per_target_bytes", "max_targets", "max_pending_deletes", "max_delete_bytes"):
                setattr(options, name, getattr(config, "migration_" + name))
            self._runtime.configure_migration(options)
            self._runtime.start("navi_sched_cache_server", config.server_biz,
                                runtime_config(config, server=True, container_bytes=limit),
                                config.port, config.http_port)
        except BaseException:
            self._runtime.close()
            raise

    @property
    def port(self):
        return self._runtime.port

    def drain(self):
        if self._drain_result is None and not self._closed:
            self._drain_result = dict(self._runtime.drain())
        return dict(self._drain_result or {})

    def close(self):
        if self._closed or self._closing:
            return
        self._closing = True
        try:
            self.drain()
        finally:
            try:
                self._runtime.close()
            finally:
                self._closed = True


def main():
    parser = argparse.ArgumentParser(description="NaviSched distributed memory cache")
    parser.parse_args()
    # Block signals before native startup; sigwait avoids a Python polling loop
    # and cannot miss a termination arriving between readiness and wait.
    signals = {signal.SIGUSR1, signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT}
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    server = None
    try:
        server = NaviSchedCacheServer()
        print(json.dumps({"ready": True, "port": server.port}), flush=True)
        signal.sigwait(signals)
    finally:
        try:
            if server:
                server.close()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)


if __name__ == "__main__":
    main()
