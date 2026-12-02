# -*- coding: utf-8 -*-
"""Self-contained sys.path and soft-watchdog bootstrap for the engine CPU test lane."""

import importlib
import os
import pkgutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
for _p in (_REPO_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    _rtp_pkg = importlib.import_module("rtp_llm")
    _rtp_pkg.__path__ = pkgutil.extend_path(_rtp_pkg.__path__, _rtp_pkg.__name__)
    _rtp_pkg.pytest_plugins = []
    _rtp_pkg.setup_module = None
    _rtp_pkg.setUpModule = None
    _rtp_pkg.teardown_module = None
    _rtp_pkg.tearDownModule = None
except ImportError:
    pass

try:
    from rtp_llm.tpu import protocol as _tpu_protocol

    _tpu_protocol.install_soft_watchdog()
except (ImportError, OSError, RuntimeError, ValueError):
    pass
