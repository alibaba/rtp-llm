# -*- coding: utf-8 -*-
"""Unified TPU worker pytest lane: CPU (sharded), isolated device (--isolate-files), and focus (--focus-file/--files)."""
from __future__ import annotations

import argparse, heapq, importlib, json, os, pkgutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
import xml.etree.ElementTree as ET

_HERE = Path(__file__).absolute().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _lane_main  # noqa: E402
import catalog  # noqa: E402

_CPU_FILES, _DEVICE_FILES, _EXCLUDED = catalog.CPU_FILES, catalog.DEVICE_FILES, catalog.EXCLUDED
ENV_SKIP_PREFIX, _is_env_skip, _DEFAULT_FILE_WEIGHT = _lane_main.ENV_SKIP_PREFIX, _lane_main._is_env_skip, 0.20
_CPU_FILE_WEIGHTS = {
    "test_dsv41_zero_recompile.py": 430.0,
    "test_secondary_zero_recompile.py": 150.0,
    "test_all_models_pd_cpep_dpep_handoff.py": 110.0,
    "test_exec_disk_cache.py": 120.0,
    "test_qwen35_zero_recompile.py": 110.0,
    "test_qwen38_critical.py": 95.0,
    "test_mxfp_moe.py": 45.0,
    "test_qwen35_state_and_mixed.py": 35.0,
    "test_qwen35_slo.py": 25.0,
    "test_qwen38_zero_recompile_e2e.py": 45.0,
    "test_qwen38_c3_decode_rs.py": 20.0,
    "test_worker_server_seams.py": 18.0,
    "test_glm53_pd_and_weights.py": 15.0,
    "test_qwen38_qsa_paged_attn.py": 12.0,
    "test_qwen38_pool_sharding.py": 10.0,
    "test_nvfp4_moe.py": 10.0,
    "test_qwen38_tp_dense_sharding.py": 8.0,
    "test_qwen38_prefix_ckpt_tap.py": 6.0,
    "test_gmm_counting_sort.py": 6.0,
    "test_layer_compile_and_sampling.py": 5.0,
    "test_moe_dispatch.py": 5.0,
    "test_common_shard_stream.py": 4.5,
    "test_multi_node_pipeline.py": 3.5,
    "test_pd_kv_wire_formats.py": 3.0,
    "test_qwen38_slot_lifecycle.py": 2.5,
    "test_dspark_draft.py": 2.1,
    "test_models_common.py": 2.0,
    "test_spmd_coordinator_runner.py": 2.0,
    "test_multihost_spmd_placement.py": 1.0,
    "test_trackb_worker_sampling.py": 1.0,
    "test_aot_dispatch.py": 1.0,
    "test_async_chain.py": 1.0,
    "test_fp8_kv_pool.py": 1.0,
    "test_compile_cache.py": 0.5,
    "test_catalog.py": 0.5,
}

def clear_manifest_env_for_cpu_lane(env=None) -> list[str]:
    target = os.environ if env is None else env
    if str(target["TPU_WORKER_LANE_KEEP_MANIFEST_ENV"] if "TPU_WORKER_LANE_KEEP_MANIFEST_ENV" in target else "").strip() == "1":
        return []
    removed = [k for k in sorted(target) if k == "TPU_MODEL_MANIFEST_URL" or k.startswith("TPU_CI_MANIFEST_")]
    for k in removed:
        target.pop(k, None)
    return removed

def shard_cpu_files(cpu_files, shard_idx: int, shard_n: int, weights=None) -> list[str]:
    if shard_n <= 0 or not (0 <= shard_idx < shard_n):
        raise ValueError(f"invalid shard {shard_idx}/{shard_n}")
    wmap, heap, bins = (_CPU_FILE_WEIGHTS if weights is None else weights), [(0.0, i) for i in range(shard_n)], [[] for _ in range(shard_n)]
    heapq.heapify(heap)
    for name in sorted(cpu_files, key=lambda f: (-float(wmap[f] if f in wmap else _DEFAULT_FILE_WEIGHT), f)):
        load, bin_id = heapq.heappop(heap)
        bins[bin_id].append(name)
        heapq.heappush(heap, (load + float(wmap[name] if name in wmap else _DEFAULT_FILE_WEIGHT), bin_id))
    return bins[shard_idx]

class ExecutionCount(_lane_main.ExecutionCount):
    def __init__(self, label: str = "tpu-worker-cpu", *, fail_on_env_skip: bool = False) -> None:
        super().__init__(label)
        self._fail_on_env_skip, self.summary = fail_on_env_skip, None

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        collected = int(session.testscollected)
        failed = int(session.testsfailed) + self.collect_errors
        self.summary = {
            "collected": collected,
            "passed": self.passed,
            "env_skipped": self.env_skipped,
            "skipped": self.skipped,
            "failed": failed,
        }
        if self._fail_on_env_skip:
            print(
                f"[{self.label}] collected={collected} passed={self.passed} "
                f"env_skipped={self.env_skipped} skipped={self.skipped} "
                f"failed={failed} collect_errors={self.collect_errors}",
                flush=True,
            )
            if self.collect_errors > 0 or self.passed == 0 or self.skipped > 0 or self.env_skipped > 0:
                print(
                    f"ERROR: [{self.label}] requires executed tests with zero skips and zero ENV-SKIP "
                    f"(passed={self.passed}, env_skipped={self.env_skipped}, skipped={self.skipped}, collect_errors={self.collect_errors})",
                    flush=True,
                )
                session.exitstatus = 1
            return
        super().pytest_sessionfinish(session, exitstatus)
        if session.exitstatus in (0, 5) and (self.passed == 0 or self.skipped > 0):
            print(
                f"ERROR: [{self.label}] requires executed tests with no unexpected skips "
                f"(exitstatus={session.exitstatus}, passed={self.passed}, skipped={self.skipped})",
                flush=True,
            )
            session.exitstatus = 1

def _verify_registry(directory: Path) -> None:
    if missing := [n for n in _CPU_FILES if not (directory / n).is_file()]:
        raise RuntimeError("registered CPU files missing on disk: " + ", ".join(sorted(missing)))
    known = set(_CPU_FILES) | set(_EXCLUDED)
    if uncls := sorted(p.relative_to(directory).as_posix() for p in directory.rglob("test_*.py") if p.relative_to(directory).as_posix() not in known):
        raise RuntimeError("unclassified worker test files; add each to catalog.CATALOG: " + ", ".join(uncls))

def _bootstrap_rtp_llm(repo_root: Path, *, set_tpu_node: bool = False) -> None:
    os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    if set_tpu_node and not (os.environ["RTP_TPU_NODE"] if "RTP_TPU_NODE" in os.environ else "").strip():
        os.environ["RTP_TPU_NODE"] = "1"
    if (rs := str(repo_root)) not in sys.path:
        sys.path.insert(0, rs)
    pkg = importlib.import_module("rtp_llm")
    pkg.__path__ = pkgutil.extend_path(pkg.__path__, pkg.__name__)
    pkg.pytest_plugins = []
    pkg.setup_module = None
    pkg.setUpModule = None
    pkg.teardown_module = None
    pkg.tearDownModule = None

_pytest_args = lambda paths, passthrough, include_junit=False: [str(p) for p in paths] + ["-ra", "-p", "no:cacheprovider", *passthrough, *(["--junitxml", os.environ["XML_OUTPUT_FILE"]] if (include_junit and "XML_OUTPUT_FILE" in os.environ and os.environ["XML_OUTPUT_FILE"]) else [])]

def _shard_spec_and_touch() -> str:
    if ssf := (os.environ["TEST_SHARD_STATUS_FILE"] if "TEST_SHARD_STATUS_FILE" in os.environ else "").strip():
        Path(ssf).parent.mkdir(parents=True, exist_ok=True)
        Path(ssf).touch()
    if spec := (os.environ["TPU_LANE_SHARD"] if "TPU_LANE_SHARD" in os.environ else "").strip():
        return spec
    tot_env = (os.environ["TEST_TOTAL_SHARDS"] if "TEST_TOTAL_SHARDS" in os.environ else "").strip()
    idx_env = os.environ["TEST_SHARD_INDEX"] if "TEST_SHARD_INDEX" in os.environ else "0"
    return f"{int(idx_env)}/{total}" if (tot_env and (total := int(tot_env)) > 1) else ""

def _stage_device_models() -> None:
    from rtp_llm.tpu import _oss_io
    kimi_vars = ("TPU_CI_MODEL_DIR_KIMI_SLICE", "TPU_CI_MODEL_DIR_KIMI", "RTP_TPU_KIMI_MODEL_DIR", "RTP_TPU_KIMI_MODEL")
    if _oss_io.explicit_dir(kimi_vars) is not None:
        return
    if (fuse_kimi := _oss_io.resolve_fuse_model_root("kimi-48b")) is not None:
        _oss_io.export_envs(fuse_kimi / "worker", kimi_vars)
        print(f"[STAGE] kimi_slice -> OSS FUSE {fuse_kimi / 'worker'}", flush=True)
    elif _oss_io.resolve_fuse_slice_tar("kimi-slice-0-1-3.tar") is not None or (os.environ["TPU_CI_KIMI_SLICE_URL"] if "TPU_CI_KIMI_SLICE_URL" in os.environ else "").strip() or (_oss_io.KIMI_SLICE_CACHE_DIR / "config.json").is_file():
        _oss_io.stage_kimi_slice(exit_on_error=False)

def _merge_junit_xml(xml_paths: list[Path], out_path: str) -> None:
    root = ET.Element("testsuites")
    for xp in xml_paths:
        if xp.is_file():
            try:
                parsed = ET.parse(xp).getroot()
                for child in (list(parsed) if parsed.tag == "testsuites" else ([parsed] if parsed.tag == "testsuite" else [])):
                    root.append(child)
            except ET.ParseError:
                pass
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)

def _kill_proc_group(proc: subprocess.Popen, label: str) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=5)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue
    print(f"[tpu-worker-device] {label} WARN: child pid={proc.pid} unkillable", flush=True)

def _should_set_tpu_node_for_focus() -> bool:
    is_cpu_focus = (
        (os.environ["JAX_PLATFORMS"] if "JAX_PLATFORMS" in os.environ else "").strip().lower() == "cpu"
        and (os.environ["RTP_TPU_NODE"] if "RTP_TPU_NODE" in os.environ else "").strip() != "1"
    )
    return not is_cpu_focus

def _run_isolated_lane(directory: Path, repo_root: Path, explicit_files: list[str], passthrough: list[str]) -> int:
    _bootstrap_rtp_llm(repo_root, set_tpu_node=((os.environ["JAX_PLATFORMS"] if "JAX_PLATFORMS" in os.environ else "").strip().lower() != "cpu"))
    _stage_device_models()
    target_files = tuple(explicit_files) if explicit_files else _DEVICE_FILES
    if not target_files or [n for n in target_files if not (directory / n).is_file()]:
        raise RuntimeError("missing device test files" if target_files else "catalog.DEVICE_FILES is empty")
    if shard_spec := _shard_spec_and_touch():
        shard_idx, shard_n = (int(x) for x in shard_spec.split("/", 1))
        target_files = tuple(f for j, f in enumerate(sorted(target_files)) if j % shard_n == shard_idx)
    file_to, suite_to, xml_out = int(os.environ["TPU_DEVICE_FILE_TIMEOUT_S"] if "TPU_DEVICE_FILE_TIMEOUT_S" in os.environ else "240"), int(os.environ["TPU_DEVICE_SUITE_TIMEOUT_S"] if "TPU_DEVICE_SUITE_TIMEOUT_S" in os.environ else "900"), (os.environ["XML_OUTPUT_FILE"] if "XML_OUTPUT_FILE" in os.environ else "").strip()
    totals, failed_files, suite_t0 = {"collected": 0, "passed": 0, "env_skipped": 0, "skipped": 0, "failed": 0}, [], time.monotonic()
    py_entries = list(dict.fromkeys(e for e in (str(repo_root), str(directory), str(directory.parent), *sys.path, *(os.environ["PYTHONPATH"] if "PYTHONPATH" in os.environ else "").split(os.pathsep)) if e))
    with tempfile.TemporaryDirectory(prefix="tpu_device_lane_") as tmp_dir:
        tmp, xml_parts = Path(tmp_dir), []
        child_env = {**{k: v for k, v in os.environ.items() if k not in ("XML_OUTPUT_FILE", "TEST_SHARD_STATUS_FILE", "TEST_TOTAL_SHARDS", "TEST_SHARD_INDEX")}, "PYTHONUNBUFFERED": "1", "PYTHONPATH": os.pathsep.join(py_entries)}
        for idx, name in enumerate(target_files, 1):
            rem = suite_to - (time.monotonic() - suite_t0)
            if rem <= 15:
                failed_files.append((name, 124, 0.0))
                totals["failed"] += 1
                break
            eff_to, spath = min(float(file_to), max(15.0, rem - 10.0)), tmp / f"summary_{idx}.json"
            cmd = [sys.executable, str(Path(__file__).absolute()), "--single-file", name, "--summary-json", str(spath), *passthrough]
            if xml_out:
                px = tmp / f"junit_{idx}.xml"
                xml_parts.append(px)
                cmd.extend(["--junitxml", str(px)])
            t0, timed_out, proc = time.monotonic(), False, subprocess.Popen(cmd, env=child_env, start_new_session=True)
            try:
                rc = int(proc.wait(timeout=eff_to))
            except subprocess.TimeoutExpired:
                timed_out, rc = True, 124
                _kill_proc_group(proc, f"({idx}/{len(target_files)}) {name}")
            elapsed = time.monotonic() - t0
            summary = json.loads(spath.read_text(encoding="utf-8")) if spath.is_file() else {"collected": 0, "passed": 0, "env_skipped": 0, "skipped": 0, "failed": 1}
            for k in totals:
                totals[k] += int(summary[k] if k in summary else 0)
            if rc != 0 or timed_out:
                failed_files.append((name, rc, elapsed))
            print(f"[tpu-worker-device] ({idx}/{len(target_files)}) {name} rc={rc} passed={summary['passed']} env_skipped={summary['env_skipped']} skipped={summary['skipped']} failed={summary['failed']} {elapsed:.1f}s", flush=True)
            if timed_out:
                break
        if xml_out:
            _merge_junit_xml(xml_parts, xml_out)
    print(f"[tpu-worker-device] {totals} elapsed={time.monotonic() - suite_t0:.1f}s", flush=True)
    return 1 if (failed_files or totals["failed"] > 0 or totals["skipped"] > 0 or totals["env_skipped"] > 0 or totals["passed"] == 0) else 0

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TPU worker pytest lane.")
    for fl, kw in (("--isolate-files", {"action": "store_true"}), ("--focus-file", {"action": "append", "default": []}), ("--files", {"action": "append", "default": []}), ("--single-file", {"default": "", "help": argparse.SUPPRESS}), ("--summary-json", {"default": "", "help": argparse.SUPPRESS})):
        p.add_argument(fl, **kw)
    directory, repo_root = Path(__file__).absolute().parent, Path(__file__).absolute().parents[4]
    known, passthrough = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    if known.single_file:
        _bootstrap_rtp_llm(repo_root, set_tpu_node=((os.environ["JAX_PLATFORMS"] if "JAX_PLATFORMS" in os.environ else "").strip().lower() != "cpu"))
        import pytest
        counter = ExecutionCount("tpu-worker-device", fail_on_env_skip=True)
        rc = int(pytest.main(_pytest_args([directory / known.single_file], passthrough), plugins=[counter]))
        summary = counter.summary or {"collected": 0, "passed": counter.passed, "env_skipped": counter.env_skipped, "skipped": counter.skipped, "failed": max(counter.collect_errors, 1 if rc != 0 else 0)}
        if known.summary_json:
            Path(known.summary_json).write_text(json.dumps(summary), encoding="utf-8")
        return rc
    explicit = [s for raw in (*known.focus_file, *known.files) for item in raw.split(",") if (s := item.strip())]
    if known.isolate_files:
        return _run_isolated_lane(directory, repo_root, explicit, passthrough)
    if explicit:
        _bootstrap_rtp_llm(repo_root, set_tpu_node=_should_set_tpu_node_for_focus())
        import pytest
        tests = [directory / name for name in explicit]
        if missing := [str(pt) for pt in tests if not pt.is_file()]:
            raise FileNotFoundError(f"focus file not found: {missing[0]}")
        return int(pytest.main(_pytest_args(tests, passthrough, True), plugins=[ExecutionCount("tpu-worker-focus", fail_on_env_skip=True)]))
    clear_manifest_env_for_cpu_lane()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
    _bootstrap_rtp_llm(repo_root)
    import pytest
    _verify_registry(directory)
    cpu_files = _CPU_FILES
    if shard_spec := _shard_spec_and_touch():
        shard_idx, shard_n = (int(x) for x in shard_spec.split("/", 1))
        total_n, cpu_files = len(cpu_files), shard_cpu_files(cpu_files, shard_idx, shard_n)
        print(f"[tpu-worker-cpu] shard {shard_spec}: {len(cpu_files)}/{total_n} files (est={sum(_CPU_FILE_WEIGHTS[f] if f in _CPU_FILE_WEIGHTS else _DEFAULT_FILE_WEIGHT for f in cpu_files):.1f}s)")
    return int(pytest.main(_pytest_args([directory / name for name in cpu_files], passthrough, True), plugins=[ExecutionCount()]))

if __name__ == "__main__":
    _lane_main.reexec_py312_if_needed()
    sys.exit(main())
