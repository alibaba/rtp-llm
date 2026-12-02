"""Run the TPU engine CPU contract tests without loading a TPU runtime."""

import importlib
import os
import pkgutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _lane_main  # noqa: E402

ENV_SKIP_PREFIX = _lane_main.ENV_SKIP_PREFIX
_is_env_skip = _lane_main._is_env_skip


class ExecutionCount(_lane_main.ExecutionCount):
    def __init__(self):
        super().__init__("tpu-engine-cpu")


def main():
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.path.insert(0, str(Path(__file__).absolute().parents[4]))
    package = importlib.import_module("rtp_llm")
    package.__path__ = pkgutil.extend_path(package.__path__, package.__name__)
    package.pytest_plugins = []
    package.setup_module = None
    package.setUpModule = None
    package.teardown_module = None
    package.tearDownModule = None
    import pytest

    tests = sorted(str(p) for p in Path(__file__).parent.glob("test_*.py"))
    if not tests:
        raise RuntimeError("engine lane contains no test modules")
    args = tests + ["-ra", "-p", "no:cacheprovider"] + sys.argv[1:]
    if os.environ.get("XML_OUTPUT_FILE"):
        args += ["--junitxml", os.environ["XML_OUTPUT_FILE"]]
    return pytest.main(args, plugins=[ExecutionCount()])


if __name__ == "__main__":
    sys.exit(main())
