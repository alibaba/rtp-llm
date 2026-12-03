# -*- coding: utf-8 -*-
"""Drift checker: catalog.py single-source registry <-> disk test_*.py, lane_main weights, BUILD.bzl & BUILD."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest import mock

import pytest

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


def _kw_map(call_node):
    return {kw.arg: kw.value for kw in call_node.keywords if kw.arg is not None}


def test_remote_targets_set_tpu_node_exclusive_and_4gpu_exec_props():
    build_text = (_HERE / "BUILD").read_text(encoding="utf-8")
    tree = ast.parse(build_text, "BUILD")
    assigns = {}
    py_test_calls = []
    comp_py_tests = []
    for stmt in tree.body:
        if type(stmt) is ast.Assign and len(stmt.targets) == 1 and type(stmt.targets[0]) is ast.Name:
            assigns[stmt.targets[0].id] = stmt.value
        elif type(stmt) is ast.Expr and type(stmt.value) is ast.Call:
            if type(stmt.value.func) is ast.Name and stmt.value.func.id == "py_test":
                py_test_calls.append(stmt.value)
        elif type(stmt) is ast.Expr and type(stmt.value) is ast.ListComp:
            elt = stmt.value.elt
            if type(elt) is ast.Call and type(elt.func) is ast.Name and elt.func.id == "py_test":
                comp_py_tests.append((stmt.value, elt))

    exec_props_expr = assigns["_TPU_EXEC_PROPS_4GPU"]
    assert type(exec_props_expr) is ast.IfExp and type(exec_props_expr.body) is ast.Call
    exec_kw = _kw_map(exec_props_expr.body)
    assert ast.literal_eval(exec_kw["gpu_count"]) == "4"

    fp8_targets = ast.literal_eval(assigns["_FP8_FOCUS_REMOTE_TESTS"])
    assert [name for name, _ in fp8_targets] == [
        "worker_fp8_kv_pool_remote_test",
        "worker_mxfp_moe_remote_test",
        "worker_nvfp4_moe_remote_test",
    ]

    device_calls = [
        call
        for call in py_test_calls
        if "name" in _kw_map(call) and ast.literal_eval(_kw_map(call)["name"]) == "worker_device_remote_test"
    ]
    assert len(device_calls) == 1
    dev_kw = _kw_map(device_calls[0])
    assert type(dev_kw["exec_properties"]) is ast.Name and dev_kw["exec_properties"].id == "_TPU_EXEC_PROPS_4GPU"
    assert ast.literal_eval(dev_kw["env"]) == {"RTP_TPU_NODE": "1"}
    dev_tags = ast.literal_eval(dev_kw["tags"])
    assert "manual" in dev_tags and "exclusive-if-local" in dev_tags and "exclusive" not in dev_tags

    fp8_comp = [
        call
        for comp, call in comp_py_tests
        if len(comp.generators) == 1
        and type(comp.generators[0].iter) is ast.Name
        and comp.generators[0].iter.id == "_FP8_FOCUS_REMOTE_TESTS"
    ]
    assert len(fp8_comp) == 1
    fp8_kw = _kw_map(fp8_comp[0])
    assert type(fp8_kw["exec_properties"]) is ast.Name and fp8_kw["exec_properties"].id == "_TPU_EXEC_PROPS_4GPU"
    assert ast.literal_eval(fp8_kw["env"]) == {"RTP_TPU_NODE": "1"}
    fp8_tags = ast.literal_eval(fp8_kw["tags"])
    assert "manual" in fp8_tags and "exclusive-if-local" in fp8_tags and "exclusive" not in fp8_tags


def test_lane_main_rejects_env_skip_only_and_empty_sessions(tmp_path: Path):
    lane_text = (_HERE / "lane_main.py").read_text(encoding="utf-8")
    assert "allow_env_skip_only" not in lane_text

    env_skip_only = tmp_path / "test_env_skip_only.py"
    env_skip_only.write_text(
        "import pytest\ndef test_only():\n    pytest.skip('ENV-SKIP: simulated busy /dev/vfio/4')\n",
        encoding="utf-8",
    )
    module_env_skip = tmp_path / "test_module_env_skip.py"
    module_env_skip.write_text(
        "import pytest\npytest.skip('ENV-SKIP: module unavailable', allow_module_level=True)\n",
        encoding="utf-8",
    )
    mixed = tmp_path / "test_mixed_env_skip.py"
    mixed.write_text(
        "import pytest\ndef test_ok():\n    assert 1 == 1\ndef test_skip():\n    pytest.skip('ENV-SKIP: partial')\n",
        encoding="utf-8",
    )
    empty = tmp_path / "test_empty_collected.py"
    empty.write_text("def helper():\n    return 1\n", encoding="utf-8")
    passing = tmp_path / "test_all_pass.py"
    passing.write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")

    cases = (
        (env_skip_only, 1, {"collected": 1, "passed": 0, "env_skipped": 1, "skipped": 0, "failed": 0}),
        (module_env_skip, 1, {"collected": 0, "passed": 0, "env_skipped": 1, "skipped": 0, "failed": 0}),
        (mixed, 1, {"collected": 2, "passed": 1, "env_skipped": 1, "skipped": 0, "failed": 0}),
        (empty, 1, {"collected": 0, "passed": 0, "env_skipped": 0, "skipped": 0, "failed": 0}),
        (passing, 0, {"collected": 1, "passed": 1, "env_skipped": 0, "skipped": 0, "failed": 0}),
    )
    for test_path, expected_rc, expected_summary in cases:
        counter = _LANE_MAIN.ExecutionCount("tpu-worker-focus", fail_on_env_skip=True)
        rc = int(pytest.main([str(test_path), "-p", "no:cacheprovider", "-q"], plugins=[counter]))
        assert rc == expected_rc, f"{test_path.name}: rc={rc} summary={counter.summary}"
        assert counter.summary == expected_summary

    cpu_empty_counter = _LANE_MAIN.ExecutionCount("tpu-worker-cpu", fail_on_env_skip=False)
    assert int(pytest.main([str(empty), "-p", "no:cacheprovider", "-q"], plugins=[cpu_empty_counter])) == 1
    assert cpu_empty_counter.summary == {"collected": 0, "passed": 0, "env_skipped": 0, "skipped": 0, "failed": 0}

    cpu_mixed_counter = _LANE_MAIN.ExecutionCount("tpu-worker-cpu", fail_on_env_skip=False)
    assert int(pytest.main([str(mixed), "-p", "no:cacheprovider", "-q"], plugins=[cpu_mixed_counter])) == 0
    assert cpu_mixed_counter.summary == {"collected": 2, "passed": 1, "env_skipped": 1, "skipped": 0, "failed": 0}


def test_run_isolated_lane_fails_on_env_skip_only(tmp_path: Path):
    lane_dir = Path(__file__).absolute().parent
    repo_root = lane_dir.parents[3]

    class _FakeProc:
        def __init__(self, cmd, **_kwargs):
            self.pid = 999999
            idx = cmd.index("--summary-json")
            Path(cmd[idx + 1]).write_text(
                json.dumps({"collected": 1, "passed": 0, "env_skipped": 1, "skipped": 0, "failed": 0}),
                encoding="utf-8",
            )

        def wait(self, timeout=None):
            del timeout
            return 0

    with (
        mock.patch.dict(os.environ, {"TPU_CI_MODEL_DIR_KIMI_SLICE": str(tmp_path)}, clear=False),
        mock.patch.object(_LANE_MAIN.subprocess, "Popen", side_effect=_FakeProc),
    ):
        rc = _LANE_MAIN._run_isolated_lane(lane_dir, repo_root, ["test_nvfp4_pallas_device_node.py"], [])
    assert rc == 1


def test_focus_mode_tpu_node_env_and_cpu_negative_control():
    lane_dir = Path(__file__).absolute().parent
    repo_root = lane_dir.parents[3]
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("JAX_PLATFORMS", "RTP_TPU_NODE", "PYTEST_DISABLE_PLUGIN_AUTOLOAD")
    }
    base_env["PYTHONPATH"] = os.pathsep.join([str(repo_root), *(p for p in sys.path if p)])

    with mock.patch.dict(os.environ, base_env, clear=True):
        assert _LANE_MAIN._should_set_tpu_node_for_focus() is True
    with mock.patch.dict(os.environ, {**base_env, "JAX_PLATFORMS": "tpu"}, clear=True):
        assert _LANE_MAIN._should_set_tpu_node_for_focus() is True
    with mock.patch.dict(os.environ, {**base_env, "JAX_PLATFORMS": "cpu"}, clear=True):
        assert _LANE_MAIN._should_set_tpu_node_for_focus() is False
    with mock.patch.dict(os.environ, {**base_env, "JAX_PLATFORMS": "cpu", "RTP_TPU_NODE": "1"}, clear=True):
        assert _LANE_MAIN._should_set_tpu_node_for_focus() is True

    probe_code = (
        "import importlib.util, os\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('lm', {str(lane_dir / 'lane_main.py')!r})\n"
        "lm = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(lm)\n"
        f"lm._bootstrap_rtp_llm(Path({str(repo_root)!r}), set_tpu_node=lm._should_set_tpu_node_for_focus())\n"
        "assert os.environ.get('RTP_TPU_NODE') == '1'\n"
    )
    for extra in ({}, {"JAX_PLATFORMS": "tpu"}):
        proc_tpu = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(repo_root),
            env={**base_env, **extra},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc_tpu.returncode == 0, f"stdout={proc_tpu.stdout}\nstderr={proc_tpu.stderr}"

    cpu_neg_env = {**base_env, "JAX_PLATFORMS": "cpu"}
    proc_neg = subprocess.run(
        [sys.executable, str(lane_dir / "lane_main.py"), "--focus-file=test_nvfp4_pallas_device_node.py"],
        cwd=str(repo_root),
        env=cpu_neg_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_neg.returncode != 0
    assert "ENV-SKIP:" in (proc_neg.stdout + proc_neg.stderr)
