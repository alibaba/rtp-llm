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

    def test_copies_sibling_top_level_packages_and_modules(self):
        runfiles = self.root / "runfiles"
        site = runfiles / "pip_gpu_cuda13_torch_deep_gemm" / "site-packages"
        pkg = site / "deep_gemm"
        sibling_hdr = site / "deep_gemm_sm120" / "vendor" / "sm120.cuh"
        sibling_mod = site / "deep_gemm_helper.py"
        dist_info = site / "deep_gemm-2.8.2.dist-info"
        pkg.mkdir(parents=True)
        sibling_hdr.parent.mkdir(parents=True)
        dist_info.mkdir(parents=True)
        (pkg / "__init__.py").write_text("# deep_gemm\n")
        sibling_hdr.write_text("// sm120 header\n")
        sibling_mod.write_text("VALUE = 1\n")
        (dist_info / "METADATA").write_text("Name: deep-gemm\nVersion: 2.8.2\n")
        (dist_info / "top_level.txt").write_text(
            "deep_gemm\ndeep_gemm_sm120\ndeep_gemm_helper\n../ignored\nsub/ignored\n"
        )
        cache = self.root / "cache"
        cache.mkdir()

        with patch.object(
            setup, "get_package_info", return_value=("2.8.2", str(pkg), None)
        ):
            cached_site = Path(setup.copy_package_with_lock("deep_gemm", cache))

        self.assertTrue((cached_site / "deep_gemm" / "__init__.py").is_file())
        self.assertEqual(
            (cached_site / "deep_gemm_sm120" / "vendor" / "sm120.cuh").read_text(),
            "// sm120 header\n",
        )
        self.assertEqual((cached_site / "deep_gemm_helper.py").read_text(), "VALUE = 1\n")
        self.assertEqual(list(cached_site.glob(".*.tmp.*")), [])

    def test_heals_existing_cache_missing_sibling_without_touching_primary(self):
        runfiles = self.root / "runfiles"
        site = runfiles / "pip_gpu_cuda13_torch_deep_gemm" / "site-packages"
        pkg = site / "deep_gemm"
        sibling_hdr = site / "deep_gemm_sm120" / "vendor" / "sm120.cuh"
        dist_info = site / "deep_gemm-2.8.2.dist-info"
        pkg.mkdir(parents=True)
        sibling_hdr.parent.mkdir(parents=True)
        dist_info.mkdir(parents=True)
        (pkg / "__init__.py").write_text("# deep_gemm\n")
        sibling_hdr.write_text("// sm120 header\n")
        (dist_info / "METADATA").write_text("Name: deep-gemm\nVersion: 2.8.2\n")
        (dist_info / "top_level.txt").write_text("deep_gemm\ndeep_gemm_sm120\n")

        cache = self.root / "cache"
        cache.mkdir()
        with patch.object(
            setup, "get_package_info", return_value=("2.8.2", str(pkg), None)
        ):
            cached_site = Path(setup.copy_package_with_lock("deep_gemm", cache))
            self.assertTrue(
                (cached_site / "deep_gemm_sm120" / "vendor" / "sm120.cuh").is_file()
            )
            # Simulate an older cached tree that has .copy_complete + primary package
            # with an active reader sentinel, but lacks deep_gemm_sm120.
            shutil.rmtree(cached_site / "deep_gemm_sm120")
            sentinel = cached_site / "deep_gemm" / "sentinel.txt"
            sentinel.write_text("keep-me\n")

            healed_site = Path(setup.copy_package_with_lock("deep_gemm", cache))

        self.assertEqual(healed_site, cached_site)
        self.assertEqual(sentinel.read_text(), "keep-me\n")
        self.assertEqual(
            (healed_site / "deep_gemm_sm120" / "vendor" / "sm120.cuh").read_text(),
            "// sm120 header\n",
        )

    def test_copy_entry_atomically_replaces_dangling_symlink(self):
        src = self.root / "src.py"
        src.write_text("OK = True\n")
        dst = self.root / "dst.py"
        dst.symlink_to(self.root / "missing_target.py")
        self.assertTrue(dst.is_symlink() and not dst.exists())

        setup._copy_entry_atomically(src, dst)

        self.assertTrue(dst.is_file() and not dst.is_symlink())
        self.assertEqual(dst.read_text(), "OK = True\n")


if __name__ == "__main__":
    unittest.main()
