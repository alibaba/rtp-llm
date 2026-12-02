# -*- coding: utf-8 -*-
"""Drift checker: catalog.py single-source registry <-> disk test_*.py, lane_main weights, BUILD.bzl & BUILD."""
import ast
import importlib.util
from pathlib import Path
import re
import sys

from _test_helpers import run_py_snippet

_HERE = Path(__file__).resolve().parent


def _load_by_path(path, name, register=False):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_CATALOG = _load_by_path(_HERE / "catalog.py", "catalog", register=True)
_LANE_MAIN = _load_by_path(_HERE / "lane_main.py", "lane_main_under_test")
_BZL_TEXT = (_HERE / "BUILD.bzl").read_text(encoding="utf-8")


def _bzl_list(text, name):
    m = re.search(r"^" + name + r"\s*=\s*(\[[^\]]*\])", text, re.MULTILINE | re.DOTALL)
    if m is None:
        return None
    try:
        v = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        return None
    return v if type(v) is list and all(type(x) is str for x in v) else None


_glob_matches = lambda pattern, path: re.match(
    "^" + re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*") + "$", path
) is not None


def test_catalog_bijection_schema_weights_and_bazel_globs():
    assert _CATALOG.LANES == ("cpu", "device")
    paths = [e.path for e in _CATALOG.CATALOG]
    disk = {p.relative_to(_HERE).as_posix() for p in _HERE.rglob("test_*.py") if "__pycache__" not in p.parts}
    assert len(paths) == len(set(paths)) and set(paths) == disk, f"diff={sorted(set(paths) ^ disk)}"
    for e in _CATALOG.CATALOG:
        assert e.lane in _CATALOG.LANES and not e.path.startswith(("/", "./")) and ".." not in e.path and "\\" not in e.path
        assert (
            (e.remote_target == "" and e.note == "")
            if e.lane == "cpu"
            else (e.remote_target == "worker_device_remote_test" and e.note != "")
        )
    assert _CATALOG.CPU_FILES == tuple(x.path for x in _CATALOG.CATALOG if x.lane == "cpu")
    assert _CATALOG.DEVICE_FILES == tuple(x.path for x in _CATALOG.CATALOG if x.lane == "device")
    assert _CATALOG.EXCLUDED == {x.path: x.note for x in _CATALOG.CATALOG if x.lane != "cpu"}
    assert _LANE_MAIN._CPU_FILES == _CATALOG.CPU_FILES and _LANE_MAIN._EXCLUDED == _CATALOG.EXCLUDED
    assert set(_LANE_MAIN._CPU_FILE_WEIGHTS) == set(_CATALOG.CPU_FILES), (
        f"weight_diff={sorted(set(_LANE_MAIN._CPU_FILE_WEIGHTS) ^ set(_CATALOG.CPU_FILES))}"
    )
    _LANE_MAIN._verify_registry(_HERE)

    srcs_globs = _bzl_list(_BZL_TEXT, "CPU_TEST_SRCS_GLOBS")
    data_globs = _bzl_list(_BZL_TEXT, "WORKER_TEST_DATA_GLOBS")
    assert srcs_globs is not None and data_globs is not None
    assert not [e.path for e in _CATALOG.CATALOG if e.lane == "cpu" and not any(_glob_matches(g, e.path) for g in srcs_globs)]
    assert not [e.path for e in _CATALOG.CATALOG if not any(_glob_matches(g, e.path) for g in data_globs)]
    build = _HERE / "BUILD"
    assert build.is_file(), "tests/worker/BUILD missing"
    worker_build = build.read_text(encoding="utf-8")
    assert "glob(CPU_TEST_SRCS_GLOBS)" in worker_build and "glob(WORKER_TEST_DATA_GLOBS" in worker_build
    assert '"no-remote"' not in worker_build
    declared = set(re.findall(r'name\s*=\s*"([^"]+)"', worker_build)) | set(
        re.findall(r'"([A-Za-z0-9_]+_remote_test)"', worker_build)
    )
    assert not sorted({e.remote_target for e in _CATALOG.CATALOG if e.remote_target} - declared)


def test_clean_room_zero_jax_framework_imports():
    run_py_snippet(
        "import sys\n"
        "for m in ('server', 'server_helpers', 'multi_node_spmd', 'spmd_async_proxy', 'multi_node_pipeline',\n"
        "          'runtime.batch_meta', 'runtime.kv_pools', 'runtime.pd_wire', 'runtime.bf16_wire',\n"
        "          'runtime.async_chain', 'runtime.async_spec_pipeline', 'runtime.spmd_mesh',\n"
        "          'runtime.layer_compile', 'runtime.spmd_runner', 'runtime.distributed', 'runtime.aot_compile',\n"
        "          'kernels.nvfp4_moe', 'kernels.mxfp_moe', 'vit', 'modules.base.multimodal',\n"
        "          'quant.fp8', 'quant.mxfp', 'weights.spec_bind', 'weights.ple_mmap',\n"
        "          'modules.speculative.mtp', 'modules.speculative.mtp_mixin', 'modules.speculative.dspark'):\n"
        "    __import__('rtp_llm.tpu.worker.' + m)\n"
        "for bad in ('jax', 'jaxlib', 'torch', 'torchax', 'libtpu'):\n"
        "    assert bad not in sys.modules, bad + ' leaked'\n"
    )
