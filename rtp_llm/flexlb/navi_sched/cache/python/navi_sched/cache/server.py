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
        limit = container_memory_bytes()
        if limit <= config.execution_reserve_bytes:
            raise ValueError("container memory is smaller than execution reserve")
        try:
            self._runtime.start("navi_sched_cache_server", config.server_biz,
                                runtime_config(config, server=True, container_bytes=limit),
                                config.port, config.http_port)
        except BaseException:
            self._runtime.close()
            raise

    @property
    def port(self):
        return self._runtime.port

    def close(self):
        if self._closed:
            return
        self._runtime.close()
        self._closed = True


def main():
    parser = argparse.ArgumentParser(description="NaviSched distributed memory cache")
    parser.parse_args()
    # Block signals before native startup; sigwait avoids a Python polling loop
    # and cannot miss a termination arriving between readiness and wait.
    signals = {signal.SIGINT, signal.SIGTERM}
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
