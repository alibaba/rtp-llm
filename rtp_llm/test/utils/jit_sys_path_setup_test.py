import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from filelock import FileLock

from rtp_llm.test.utils import jit_sys_path_setup as setup


class FlashinferCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_same_version_patch_gets_a_distinct_stable_copy(self):
        source = self.root / "pip_cuda13_torch_flashinfer" / "flashinfer"
        source.mkdir(parents=True)
        kernel = source / "kernel.py"
        kernel.write_text("allocate = 'make_fragment'\n")
        cache = self.root / "cache"
        cache.mkdir()
        with patch.object(
            setup, "get_package_info", return_value=("0.6.9", str(source), None)
        ):
            old = Path(setup.copy_package_with_lock("flashinfer", cache))
            kernel.write_text("allocate = 'make_rmem_tensor'\n")
            new = Path(setup.copy_package_with_lock("flashinfer", cache))
            self.assertNotEqual(old, new)
            self.assertIn("make_fragment", (old / "flashinfer/kernel.py").read_text())
            self.assertIn(
                "make_rmem_tensor", (new / "flashinfer/kernel.py").read_text()
            )
            self.assertEqual(
                str(new), setup.copy_package_with_lock("flashinfer", cache)
            )

    def test_source_identity_ignores_action_path_and_bytecode(self):
        sources = [
            self.root / action / "pip_flashinfer" / "flashinfer"
            for action in ("a", "b")
        ]
        for source in sources:
            source.mkdir(parents=True)
            (source / "kernel.py").write_text("allocate = 'make_rmem_tensor'\n")
        (sources[0] / "__pycache__").mkdir()
        (sources[0] / "__pycache__/kernel.pyc").write_bytes(b"cached")
        self.assertEqual(
            setup._cache_key("flashinfer", "0.6.9", sources[0], None),
            setup._cache_key("flashinfer", "0.6.9", sources[1], None),
        )

    def make_op(self, relative, compiler=None):
        op = self.root / relative
        op.mkdir(parents=True)
        (op / "build.ninja").write_text(
            f"cxx = {compiler or sys.executable}\ncflags = -I{self.root}\n"
        )
        return op

    def test_versioned_workspace_drops_removed_compiler_only(self):
        prefix = ".cache/flashinfer/0.6.9/100a/cached_ops"
        stale = self.make_op(f"{prefix}/stale", self.root / "removed-g++")
        valid = self.make_op(f"{prefix}/valid")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertFalse(stale.exists())
        self.assertTrue((valid / "build.ninja").exists())

    def test_resolved_workspace_drops_missing_nvcc_host_compiler(self):
        op = self.make_op("cached_ops/stale")
        with (op / "build.ninja").open("a") as f:
            f.write(f"cuda_cflags = -ccbin {self.root}/removed-gcc\n")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertFalse(op.exists())

    def test_keeps_busy_op(self):
        op = self.make_op("cached_ops/stale", self.root / "removed-g++")
        lock_path = op.parent / "tmp" / "stale.lock"
        lock_path.parent.mkdir()
        with FileLock(str(lock_path)):
            with patch.object(
                setup, "FileLock", side_effect=lambda p, **kw: FileLock(p, timeout=0)
            ):
                setup._evict_dangling_flashinfer_ops(self.root)
        self.assertTrue(op.exists())

    def test_does_not_scan_unrelated_directories(self):
        op = self.make_op("models/model/cached_ops/stale", self.root / "removed-g++")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertTrue(op.exists())

    def test_drops_runfiles_includes(self):
        op = self.make_op("cached_ops/stale")
        include = self.root / "action.runfiles" / "include"
        include.mkdir(parents=True)
        with (op / "build.ninja").open("a") as f:
            f.write(f"cflags = -isystem {include}\n")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertFalse(op.exists())

    def test_patched_wheel_uses_its_own_cached_copy(self):
        paths = []
        cache = self.root / "cache"
        cache.mkdir()
        for contents in ("original", "patched"):
            runfiles = self.root / contents
            site = runfiles / "pip_gpu_cuda13_torch_flashinfer_python" / "site-packages"
            package = site / "flashinfer"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text(contents)
            metadata = site / "flashinfer_python-0.7.5.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text(
                "Name: flashinfer-python\nVersion: 0.7.5\n"
            )
            (metadata / "RECORD").write_text(f"flashinfer/__init__.py,{contents}\n")
            with patch.dict(os.environ, {"RUNFILES_DIR": str(runfiles)}):
                cached_site = Path(setup.copy_package_with_lock("flashinfer", cache))
            self.assertEqual(
                (cached_site / "flashinfer/__init__.py").read_text(), contents
            )
            paths.append(cached_site)
        self.assertNotEqual(*paths)

    def test_interrupted_libs_copy_is_redone(self):
        cache = self.root / "cache"
        cache.mkdir()
        runfiles = self.root / "runfiles"
        site = runfiles / "pip_gpu_cuda13_torch_flashinfer_python" / "site-packages"
        package = site / "flashinfer"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("package")
        libs = site / "flashinfer.libs"
        libs.mkdir()
        (libs / "libdep.so").write_text("lib")
        metadata = site / "flashinfer_python-0.7.5.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Name: flashinfer-python\nVersion: 0.7.5\n")
        (metadata / "RECORD").write_text("flashinfer/__init__.py,package\n")
        real_copy = setup._copy_companion_tree

        def interrupted(source, target):
            if Path(source).name == "flashinfer.libs":
                Path(target).mkdir(parents=True)
                raise OSError("interrupted")
            return real_copy(source, target)

        with patch.dict(os.environ, {"RUNFILES_DIR": str(runfiles)}):
            with patch.object(setup, "_copy_companion_tree", side_effect=interrupted):
                self.assertIsNone(setup.copy_package_with_lock("flashinfer", cache))
            cached_site = Path(setup.copy_package_with_lock("flashinfer", cache))
        self.assertEqual(
            (cached_site / "flashinfer.libs" / "libdep.so").read_text(), "lib"
        )

    def _make_mock_deep_gemm_runfiles(self) -> Path:
        runfiles = self.root / "deep_gemm_runfiles"
        site = runfiles / "pip_gpu_cuda13_torch_deep_gemm" / "site-packages"
        package = site / "deep_gemm"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("__version__ = '2.8.2'\n")
        sm120_header = site / "deep_gemm_sm120" / "shim" / "include" / "header.cuh"
        sm120_header.parent.mkdir(parents=True)
        sm120_header.write_text("#pragma once\n")
        sm120_helper = site / "deep_gemm_sm120" / "shim" / "include" / "helper.cuh"
        sm120_helper.write_text("#define HELPER 1\n")
        metadata = site / "deep_gemm-2.8.2.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Name: deep-gemm\nVersion: 2.8.2\n")
        (metadata / "RECORD").write_text(
            "deep_gemm/__init__.py,abc\n"
            "deep_gemm_sm120/shim/include/header.cuh,def\n"
            "deep_gemm_sm120/shim/include/helper.cuh,ghi\n"
        )
        return runfiles

    def test_deep_gemm_copies_sm120_companion_dir(self):
        cache = self.root / "cache"
        cache.mkdir()
        runfiles = self._make_mock_deep_gemm_runfiles()
        with patch.dict(os.environ, {"RUNFILES_DIR": str(runfiles)}):
            cached_site = Path(setup.copy_package_with_lock("deep_gemm", cache))
        self.assertTrue((cached_site / "deep_gemm" / "__init__.py").is_file())
        self.assertEqual(
            (
                cached_site / "deep_gemm_sm120" / "shim" / "include" / "header.cuh"
            ).read_text(),
            "#pragma once\n",
        )

    def test_deep_gemm_materializes_external_and_preserves_internal_symlinks(self):
        cache = self.root / "cache"
        cache.mkdir()
        external_dir = self.root / "external_runfiles_src"
        external_dir.mkdir()
        ext_header = external_dir / "external.cuh"
        ext_header.write_text("#define EXT_HEADER 42\n")

        runfiles = self._make_mock_deep_gemm_runfiles()
        src_companion = (
            runfiles
            / "pip_gpu_cuda13_torch_deep_gemm"
            / "site-packages"
            / "deep_gemm_sm120"
        )
        os.symlink(ext_header, src_companion / "shim" / "include" / "external.cuh")
        os.symlink("shim/include/helper.cuh", src_companion / "alias.cuh")

        with patch.dict(os.environ, {"RUNFILES_DIR": str(runfiles)}):
            first_site = Path(setup.copy_package_with_lock("deep_gemm", cache))
            shutil.rmtree(external_dir)

        staged_ext = (
            first_site / "deep_gemm_sm120" / "shim" / "include" / "external.cuh"
        )
        self.assertFalse(staged_ext.is_symlink())
        self.assertEqual(staged_ext.read_text(), "#define EXT_HEADER 42\n")
        self.assertTrue((first_site / "deep_gemm_sm120" / "alias.cuh").is_symlink())
        self.assertEqual(
            (first_site / "deep_gemm_sm120" / "alias.cuh").read_text(),
            "#define HELPER 1\n",
        )


if __name__ == "__main__":
    unittest.main()
