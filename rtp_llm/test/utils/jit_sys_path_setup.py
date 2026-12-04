"""
FlashInfer Path Setup Utility

This module ensures flashinfer is imported from the specified custom path
by inserting it at the beginning of sys.path before any imports.

This is particularly useful in testing environments where you want to use
a specific version of flashinfer different from the system-installed one.
"""

import hashlib
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from filelock import FileLock, Timeout

from rtp_llm.utils import jit_cache_env as cache_env


def _meta_package_name(package_name):
    if package_name == "tvm_ffi":
        return "apache-tvm-ffi"
    if package_name == "flashinfer":
        # the wheel that provides the flashinfer module is flashinfer-python
        return "flashinfer-python"
    return package_name


def _normalize_dist_name(name):
    return re.sub(r"[-_.]+", "_", name).lower()


def _extra_package_entries(source_path, package_name):
    """Discover sibling packages/modules/libs belonging to the same wheel."""
    source = Path(source_path)
    source_parent = source.parent
    primary_name = source.name
    target_dist = _normalize_dist_name(_meta_package_name(package_name))

    entries = []
    seen = {primary_name}

    if source_parent.is_dir():
        for dist_info in sorted(source_parent.glob("*.dist-info")):
            if not dist_info.is_dir():
                continue
            dist_prefix = dist_info.name.split("-", 1)[0]
            if _normalize_dist_name(dist_prefix) != target_dist:
                continue
            top_level = dist_info / "top_level.txt"
            if not top_level.is_file():
                continue
            for line in top_level.read_text(encoding="utf-8", errors="ignore").splitlines():
                entry = line.strip()
                if (
                    not entry
                    or entry == primary_name
                    or "/" in entry
                    or "\\" in entry
                    or entry in (".", "..")
                ):
                    continue
                pkg_dir = source_parent / entry
                mod_file = source_parent / f"{entry}.py"
                candidate = (
                    pkg_dir
                    if pkg_dir.is_dir()
                    else (mod_file if mod_file.is_file() else None)
                )
                if candidate is not None and candidate.name not in seen:
                    seen.add(candidate.name)
                    entries.append(candidate)

    for libs_dir_name in (f"{package_name}.libs", f"{package_name}_libs"):
        libs_source = source_parent / libs_dir_name
        if libs_source.is_dir() and libs_source.name not in seen:
            seen.add(libs_source.name)
            entries.append(libs_source)

    return entries


def _remove_path(path):
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _copy_entry_atomically(src, dst):
    """Copy a directory or file into dst via a unique staging sibling and os.replace."""
    if dst.is_symlink() and not dst.exists():
        dst.unlink(missing_ok=True)
    if dst.exists():
        return
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        if src.is_dir():
            shutil.copytree(src, tmp, symlinks=True)
        else:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        _remove_path(tmp)
        raise


def get_package_info(package_name):
    """Get the version, installation path, and RECORD fingerprint."""
    try:
        import importlib

        runfiles_dir = os.environ.get("RUNFILES_DIR") or os.environ.get("TEST_SRCDIR")
        meta_package_name = _meta_package_name(package_name)

        saved_path = list(sys.path)
        try:
            if runfiles_dir and os.path.exists(runfiles_dir):
                if runfiles_dir not in sys.path:
                    sys.path.insert(0, runfiles_dir)

                for item in os.listdir(runfiles_dir):
                    if item.startswith("pip_"):
                        pip_path = os.path.join(runfiles_dir, item, "site-packages")
                        if os.path.exists(pip_path) and pip_path not in sys.path:
                            sys.path.insert(0, pip_path)

            # Probe via metadata only: importing the module here would pin the
            # runfiles copy in sys.modules for the rest of the process, and any
            # JIT rules that process generates would then anchor include paths
            # to the per-action runfiles tree, which dangles for every other
            # consumer of the shared JIT workspace.
            dist = importlib.metadata.distribution(meta_package_name)
            version = dist.version
            package_path = dist.locate_file(package_name)
            record = dist.read_text("RECORD")
        finally:
            sys.path[:] = saved_path
        if Path(str(package_path)).exists():
            record_hash = (
                hashlib.sha256(record.encode("utf-8")).hexdigest() if record else None
            )
            return version, str(package_path), record_hash
        return None, None, None
    except Exception as e:
        logging.info(f"[Package Copy] Failed to get info for {package_name}: {e}")
        return None, None, None


def _build_variant(source_path):
    """The bazel external repo a package came from, e.g. pip_gpu_rocm_torch_torch.

    A version string is not a build identity. The same version is built per
    platform into separate external repos -- pip_gpu_cuda12_9_torch_torch,
    pip_gpu_rocm_torch_torch, the ppu and arm variants -- while the cache below
    lives in ~/.cache, shared by every job that lands on the host. Keyed on
    version alone, whichever job populates the cache first decides which build
    every later job on that host imports, and it does so silently, because the
    staged directory is prepended to sys.path.

    Returns None when the layout is unrecognised, in which case the caller keeps
    the old version-only key rather than guessing.
    """
    for part in Path(source_path).parts:
        if part.startswith("pip_"):
            return part
    return None


def _python_source_digest(source_path):
    """Identify patched Python sources independently of action paths and mtimes."""
    root = Path(source_path)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _cache_key(package_name, version, source_path, record_hash):
    # The interpreter ABI is part of the build identity too: a host can serve
    # jobs running different Python versions from the same pip variant (the
    # 2026-10-23 ppu312 pool swap ran cp312 jobs alongside the cp310 bazel
    # lane), and a cached copy materialized under one interpreter breaks the
    # other (cp312-abi3 tvm_ffi core.abi3.so references Py_Version, undefined
    # on 3.10). Key on it so each interpreter stages its own copy.
    py_tag = "cp%d%d" % sys.version_info[:2]
    variant = _build_variant(source_path)
    key = f"{package_name}_python-{version}-{py_tag}"
    if variant is not None:
        key += f"__{variant}"
    # Wheel patches change RECORD while keeping the version and repo name.
    if record_hash is not None:
        key += f"__{record_hash}"
    if package_name == "flashinfer":
        # Wheel patches retain the upstream version. Reusing an older stable
        # copy would hide the patched CuTe kernels from the very tests using it.
        key += "__" + _python_source_digest(source_path)
    return key


def copy_package_with_lock(package_name, cache_dir):
    """
    Copy a Python package to cache directory with version in name.
    Uses file lock to prevent concurrent copies.
    Returns the path to the copied package's site-packages directory.
    """
    logging.info(f"[Package Copy] Processing {package_name}...")

    # Get package version and source path
    version, source_path, record_hash = get_package_info(package_name)
    if not version or not source_path:
        logging.info(f"[Package Copy] Package {package_name} not found, skipping")
        return None

    logging.info(f"[Package Copy] Found {package_name} v{version} at {source_path}")

    cache_key = _cache_key(package_name, version, source_path, record_hash)
    target_base = Path(cache_dir) / cache_key
    target_site_packages = target_base / "site-packages"
    target_package_path = target_site_packages / Path(source_path).name
    extra_sources = _extra_package_entries(source_path, package_name)

    def _missing_extras():
        return [
            src
            for src in extra_sources
            if not (target_site_packages / src.name).exists()
        ]

    # Lock file for this specific package and version
    lock_file = Path(cache_dir) / f".{cache_key}.lock"
    completion_marker = target_base / ".copy_complete"

    # Check if already copied and complete (primary package and all sibling entries)
    if (
        completion_marker.exists()
        and target_package_path.exists()
        and not _missing_extras()
    ):
        logging.info(
            f"[Package Copy] {package_name} v{version} already cached at {target_base}"
        )
        return str(target_site_packages)

    # Use file lock to prevent concurrent copies
    with FileLock(str(lock_file), timeout=300):
        missing_extras = _missing_extras()
        # Double check after acquiring lock
        if (
            completion_marker.exists()
            and target_package_path.exists()
            and not missing_extras
        ):
            logging.info(
                f"[Package Copy] {package_name} v{version} already cached (confirmed after lock)"
            )
            return str(target_site_packages)

        # Heal existing complete cache missing newly required sibling entries
        # in-place without touching target_package_path so concurrent readers remain safe.
        if completion_marker.exists() and target_package_path.exists():
            try:
                for extra_src in missing_extras:
                    logging.info(
                        f"[Package Copy] Staging missing sibling {extra_src.name} for {package_name} v{version}..."
                    )
                    _copy_entry_atomically(
                        extra_src, target_site_packages / extra_src.name
                    )
                if _missing_extras():
                    raise RuntimeError(
                        f"Sibling verification failed for {package_name}"
                    )
                logging.info(
                    f"[Package Copy] Healed cached {package_name} v{version}"
                )
                return str(target_site_packages)
            except Exception as e:
                logging.info(
                    f"[Package Copy] Failed to heal sibling entries for {package_name}: {e}"
                )
                return None

        logging.info(
            f"[Package Copy] Copying {package_name} to {target_package_path}..."
        )

        # Create target directories
        target_site_packages.mkdir(parents=True, exist_ok=True)

        # Remove incomplete copy if exists (primary + stale siblings)
        _remove_path(target_package_path)
        for extra_src in extra_sources:
            _remove_path(target_site_packages / extra_src.name)

        # Copy the package and any sibling entries belonging to this wheel
        try:
            if Path(source_path).is_dir():
                shutil.copytree(source_path, target_package_path, symlinks=True)
            else:
                shutil.copy2(source_path, target_package_path)

            for extra_src in extra_sources:
                logging.info(
                    f"[Package Copy] Copying sibling {extra_src.name}..."
                )
                _copy_entry_atomically(
                    extra_src, target_site_packages / extra_src.name
                )

            # Verify copy
            if not target_package_path.exists() or _missing_extras():
                raise RuntimeError(f"Copy verification failed for {package_name}")

            # Create completion marker
            completion_marker.write_text(f"{package_name}=={version}\n")

            logging.info(
                f"[Package Copy] Successfully copied {package_name} v{version}"
            )
            return str(target_site_packages)

        except Exception as e:
            logging.info(f"[Package Copy] Failed to copy {package_name}: {e}")
            # Clean up incomplete copy
            _remove_path(target_package_path)
            for extra_src in extra_sources:
                _remove_path(target_site_packages / extra_src.name)
            return None


def modify_bazel_wrapper_pythonpath(wrapper_path):
    """
    Modify Bazel-generated wrapper to inject _JIT_CACHE_PATHS at the beginning of PYTHONPATH.

    Args:
        wrapper_path: Path to the Bazel-generated wrapper file
    """
    try:
        with open(wrapper_path, "r") as f:
            lines = f.readlines()
        # Find the line index where new_env['PYTHONPATH'] = python_path (line 479)
        target_line_idx = None
        for i, line in enumerate(lines):
            if "new_env['PYTHONPATH'] = python_path" in line:
                target_line_idx = i
                break
        if target_line_idx is None:
            logging.warning(
                f"[Package Setup] Could not find target line in wrapper: {wrapper_path}"
            )
            return False

        # Create injection code to insert before line 479
        injection_lines = [
            "  # Inject _JIT_CACHE_PATHS at the beginning of PYTHONPATH\n",
            "  jit_cache_paths = os.environ.get('_JIT_CACHE_PATHS', '')\n",
            "  if jit_cache_paths:\n",
            "    jit_cache_entries = jit_cache_paths.split(os.pathsep)\n",
            "    # Prepend cache paths to the beginning of python_path\n",
            "    python_path = os.pathsep.join(jit_cache_entries) + os.pathsep + python_path\n",
        ]

        # Insert the code before the target line
        lines[target_line_idx:target_line_idx] = injection_lines

        import stat

        if os.path.exists(wrapper_path):
            # Make file writable
            current_permissions = os.stat(wrapper_path).st_mode
            os.chmod(wrapper_path, current_permissions | stat.S_IWRITE)

        # Write back to file
        with open(wrapper_path, "w") as f:
            f.writelines(lines)

        logging.info(f"[Package Setup] Modified Bazel wrapper: {wrapper_path}")
        logging.info(
            f"[Package Setup] Injected _JIT_CACHE_PATHS at the beginning of PYTHONPATH"
        )
        return True

    except Exception as e:
        logging.warning(
            f"[Package Setup] Failed to modify Bazel wrapper {wrapper_path}: {e}"
        )
        return False


def _flashinfer_op_is_stale(op_dir: Path) -> bool:
    rules_path = op_dir / "build.ninja"
    try:
        rules = rules_path.read_text(errors="ignore")
    except OSError:
        return False
    # FlashInfer embeds the absolute include paths of the package instance that
    # generated the rules (both -I and -isystem forms). A bazel action's runfiles
    # tree only lives for that action, so rules anchored there dangle for every
    # later consumer of the shared workspace -- whether or not the tree still
    # exists at eviction time -- and only rules anchored to stable locations
    # (package-copy cache, toolkit dirs) are safe to keep.
    include_paths = re.findall(r"(?:-I|-isystem\s+)(/\S+)", rules)
    if any(".runfiles" in path for path in include_paths):
        return True
    if any(not Path(path).exists() for path in include_paths):
        return True
    # Ninja files survive changes to CC/CXX. FlashInfer reuses existing rules,
    # so a removed toolchain must invalidate them just like a missing header.
    compilers = re.findall(r"^\s*(?:cxx|nvcc)\s*=\s*(/\S+)", rules, re.MULTILINE)
    compilers += re.findall(r"-ccbin(?:=|\s+)(/\S+)", rules)
    if any(not Path(compiler).is_file() for compiler in compilers):
        return True
    src_link = op_dir / "src"
    return src_link.is_symlink() and not src_link.exists()


def _evict_dangling_flashinfer_ops(workspace: Path) -> None:
    """Drop cached FlashInfer ops whose build rules anchor to include paths that
    are not stable for later consumers of the shared workspace.

    FlashInfer's generated FMHA ninja rules embed the absolute include paths of the
    flashinfer package instance that generated them. A bazel test action's runfiles
    sandbox is per-action, so rules generated from a runfiles import dangle for every
    later action that reuses the shared workspace and fail with missing-header
    errors -- including when the generating action is still alive at eviction time,
    because its sandbox disappears when the action completes. Evicting the affected
    ops makes FlashInfer regenerate them against the current stable package copy.

    FlashInfer serializes each op's build and load with a FileLock at
    ``cached_ops/tmp/<op_name>.lock``; eviction takes that same lock and re-judges
    staleness only inside it, so it cannot delete an op directory that a concurrent
    compile or load is using or has just refreshed.

    The lock wait is deliberately near-non-blocking: a stale op left behind only
    costs its consumer one rebuild, while blocking behind a long compile here
    silently stalls test startup (observed as a 664s pre-test gap).
    """
    started = time.monotonic()
    stale_candidates = []
    # FlashInfer layout only: cached_ops/<op_name>/build.ninja. Scan that one
    # directory directly instead of walking the workspace tree: the workspace
    # root must never be treated as enumerable (a HOME-sized root once dragged
    # the whole FUSE-mounted model library into this scan).
    # flashinfer >= 0.6.9 nests the ops dir as
    # <workspace>/.cache/flashinfer/<version>/<arch>/cached_ops (jit/env.py),
    # so scan both layouts: missing the nested one is how poisoned
    # runfiles-anchored ops survived eviction in CI run 85083250.
    cached_ops_roots = [workspace / "cached_ops"]
    try:
        cached_ops_roots += sorted(
            (workspace / ".cache" / "flashinfer").glob("*/*/cached_ops")
        )
    except OSError:
        pass  # neighbor scope vanished or is not listable
    for cached_ops_root in cached_ops_roots:
        try:
            if not cached_ops_root.is_dir():
                continue
            op_dirs = sorted(cached_ops_root.iterdir())
        except OSError:
            continue  # cross-UID shared tree: neighbor scope not listable, or deleted mid-scan
        for op_dir in op_dirs:
            if (op_dir / "build.ninja").is_file() and _flashinfer_op_is_stale(op_dir):
                stale_candidates.append(op_dir)
    logging.info(
        f"[Package Setup] FlashInfer eviction scan found "
        f"{len(stale_candidates)} stale candidate(s) under {workspace}"
    )
    evicted = 0
    skipped = 0
    for op_dir in sorted(stale_candidates):
        lock_dir = op_dir.parent / "tmp"
        try:
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock = FileLock(str(lock_dir / f"{op_dir.name}.lock"), timeout=3)
            with lock:
                # Re-read the rules under the op's own lock: a compile that ran
                # since the first pass may have replaced the stale rules already.
                if _flashinfer_op_is_stale(op_dir):
                    shutil.rmtree(op_dir, ignore_errors=True)
                    evicted += 1
                    logging.info(
                        f"[Package Setup] Evicted stale FlashInfer cache op: {op_dir}"
                    )
        except Timeout:
            # Somebody else owns the op (likely recompiling it); leave it alone.
            skipped += 1
            logging.info(f"[Package Setup] Skipped eviction of {op_dir}: lock busy")
        except OSError as error:
            # Cross-UID shared tree: a neighbor scope with restrictive
            # permissions, or the tree was deleted by a concurrent
            # commit_restore. Skipping one candidate only costs a rebuild.
            skipped += 1
            logging.info(f"[Package Setup] Skipped eviction of {op_dir}: {error}")
    logging.info(
        f"[Package Setup] FlashInfer eviction done in "
        f"{time.monotonic() - started:.1f}s: evicted={evicted} skipped={skipped} "
        f"of {len(stale_candidates)} candidate(s)"
    )


def _prepend_wheel_ninja_to_path(runfiles_dir):
    """Prepend Bazel-packaged pip_*_ninja/bin directories to PATH if missing."""
    if not runfiles_dir or not os.path.isdir(runfiles_dir):
        return
    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    ninja_bins = []
    for search_root in (runfiles_dir, os.path.join(runfiles_dir, "external")):
        if not os.path.isdir(search_root):
            continue
        for item in sorted(os.listdir(search_root)):
            if item.startswith("pip_") and item.endswith("_ninja"):
                candidate = os.path.join(search_root, item, "bin")
                if os.path.isdir(candidate) and candidate not in path_parts:
                    ninja_bins.append(candidate)
    if ninja_bins:
        os.environ["PATH"] = os.pathsep.join(ninja_bins + path_parts)


def setup_jit_cache(cache_dir=None, packages=None):
    logging.info("[Package Setup] setup_jit_cache starting")
    # 缓存基根前置唯一确定：传入 cache_dir 直接用，未传回落 HOME。路径解析
    # （auto 等）只在 server 参数解析（jit_group_args 的 --remote_jit_dir）
    # 一处；本函数不做任何派生，组件目录一律简单 join。
    base = Path(cache_dir) if cache_dir else Path.home()
    base.mkdir(parents=True, exist_ok=True)

    # workspace 必须是真实 FlashInfer 缓存目录，驱逐只扫其 cached_ops 子目录，
    # 不会爬基根本体。
    cache_env.configure_writable_cache_env(
        "FLASHINFER_WORKSPACE_BASE",
        base / "flashinfer",
        "flashinfer",
    )
    _evict_dangling_flashinfer_ops(Path(os.environ["FLASHINFER_WORKSPACE_BASE"]))
    # server 侧 jit_cache_manager 会把 flashinfer op 重定向到受管 v2 scope 工
    # 作区，上面的默认根扫描看不到它们：build.ninja 内嵌 per-action runfiles
    # include 路径的陈旧 op 会存活并毒化下一个冷启动消费者（run 85063732：
    # fused_moe_trtllm_sm100 从已销毁的 runfiles 树带出 include）。也扫每个
    # scope 的 flashinfer 工作区。树是跨 UID 共享的：邻居 scope 可能不可读或
    # 整树在扫描中被删，glob 有守卫。
    try:
        v2_scopes = sorted(Path("/tmp/rtp-llm/.jit_cache/v2").glob("*/flashinfer"))
    except OSError:
        v2_scopes = []
    for scope_workspace in v2_scopes:
        _evict_dangling_flashinfer_ops(scope_workspace)

    # triton 自带内容寻址 key（kernel 源/constexpr/目标 arch），只需解释器 ABI
    # tag 目录（launcher 嵌入 CPython ABI，同机 cp310/cp312 lane 并存）。
    cache_env.configure_writable_cache_env(
        "TRITON_CACHE_DIR",
        base / "triton_disk" / ("cp%d%d" % sys.version_info[:2]),
        "triton",
    )

    package_dir = cache_env.ensure_writable_directory(base / "python_packages")
    if package_dir is None:
        package_dir = cache_env.ensure_writable_directory(
            cache_env.local_jit_fallback("python_packages")
        )
    if package_dir is None:
        raise OSError("no writable Python package cache directory")

    # DeepGEMM 的 NVCC 编译前会 chdir 进 JIT tmp 目录：相对缓存路径会被二次
    # 解析导致 kernel.cu 不可达。默认与传入路径都先归一化再启动测试进程。
    cache_env.configure_writable_cache_env(
        "DG_JIT_CACHE_DIR",
        base / "deep_gemm",
        "deep_gemm",
    )
    logging.info(
        f"[Package Setup] Set DG_JIT_CACHE_DIR: {os.environ['DG_JIT_CACHE_DIR']}"
    )

    if packages is None:
        # flashinfer_cubin carries the flashInferMetaInfo.h / csrc headers that
        # fmha_gen ops embed as -I paths: without a stable package copy those
        # anchors point into per-action runfiles and poison the shared cache.
        packages = ["flashinfer", "flashinfer_cubin", "torch", "deep_gemm", "tvm_ffi"]

    # Copy packages to cache with file locking
    copied_paths = []
    for package_name in packages:
        site_packages_path = copy_package_with_lock(package_name, package_dir)
        if site_packages_path:
            copied_paths.append(site_packages_path)

    if not copied_paths:
        logging.info("[Package Setup] Warning: No packages were successfully copied")
        return None

    # Store cached package paths in environment variable for bootstrap script
    os.environ["_JIT_CACHE_PATHS"] = ":".join(copied_paths)
    logging.info(
        f"[Package Setup] Set _JIT_CACHE_PATHS: {os.environ['_JIT_CACHE_PATHS']}"
    )
    runfiles_dir = os.environ.get("RUNFILES_DIR") or os.environ.get("TEST_SRCDIR")
    _prepend_wheel_ninja_to_path(runfiles_dir)
    test_binary = sys.argv[1] if len(sys.argv) > 1 else ""
    if not runfiles_dir or not test_binary:
        logging.warning(
            "[Package Setup] Bazel wrapper unavailable; skip cache path injection"
        )
        return None
    bazel_wrapper_path = Path(runfiles_dir) / "rtp_llm" / test_binary
    suffix = f"_new_{os.getpid()}"
    bazel_wrapper_path_new = bazel_wrapper_path.with_name(
        bazel_wrapper_path.name + suffix
    )
    try:
        bazel_wrapper_path_new.unlink(missing_ok=True)
        shutil.copy2(bazel_wrapper_path, bazel_wrapper_path_new)
        if not modify_bazel_wrapper_pythonpath(bazel_wrapper_path_new):
            raise OSError("wrapper injection failed")
    except Exception as error:
        with suppress(OSError):
            bazel_wrapper_path_new.unlink()
        logging.warning(f"[Package Setup] wrapper setup failed ({error})")
        return None
    logging.info(f"[Package Setup] Copied Bazel wrapper to: {bazel_wrapper_path_new}")
    sys.argv[1] = test_binary + suffix
