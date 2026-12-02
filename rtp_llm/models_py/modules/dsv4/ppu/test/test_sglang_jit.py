"""PPU JIT device selection and content-addressed module names."""

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from rtp_llm.models_py.kernels.ppu.jit import sglang_jit


class SglangJitTest(unittest.TestCase):
    def test_isolated_header_only_invalidates_its_own_kernel(self):
        shared = "compat/batch_invariant_attention.cuh"
        isolated = "compat/optimized_attention.cuh"
        gather = ("invariant_attention_gather", shared, "InvariantAttentionKernels::gather", (8, 9), ("--fmad=false",))
        forward = ("invariant_attention_forward", isolated, "OptimizedAttention::forward", (8, 9), ("--fmad=false",))

        def clear_caches():
            sglang_jit.load_sglang_kernel.cache_clear()
            sglang_jit._source_bundle.cache_clear()

        self.addCleanup(clear_caches)
        cpp = SimpleNamespace(load_inline=lambda name, **kwargs: name)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tvm_ffi.cpp": cpp}), patch.object(
            sglang_jit, "__file__", str(Path(tmp) / "sglang_jit.py")
        ):
            root = Path(tmp) / "dsv4_ppu" / "fp4_indexer"
            (root / "compat").mkdir(parents=True)
            (root / shared).write_bytes(b"shared SWA source")
            manifest = {
                "sources": {shared: hashlib.sha256(b"shared SWA source").hexdigest()},
                "isolated_sources": {},
            }

            def restart_with_isolated_source(source):
                (root / isolated).write_bytes(source)
                manifest["isolated_sources"][isolated] = hashlib.sha256(source).hexdigest()
                (root / "source-manifest.json").write_text(json.dumps(manifest))
                clear_caches()

            restart_with_isolated_source(b"first forward")
            first = sglang_jit.load_sglang_kernel(*forward)
            # Module name produced by the original shared-bundle loader for this fixture.
            legacy_gather = "rtp_sg_invariant_attention_gather_89_3476474c49067187_4a444a0c67c8"
            self.assertEqual(sglang_jit.load_sglang_kernel(*gather), legacy_gather)

            restart_with_isolated_source(b"second forward")
            self.assertNotEqual(sglang_jit.load_sglang_kernel(*forward), first)
            self.assertEqual(sglang_jit.load_sglang_kernel(*gather), legacy_gather)

            (root / isolated).unlink()
            clear_caches()
            self.assertEqual(sglang_jit.load_sglang_kernel(*gather), legacy_gather)
            (root / isolated).write_bytes(b"unverified update")
            with self.assertRaisesRegex(RuntimeError, "Modified frozen SGLang source"):
                sglang_jit.load_sglang_kernel(*forward)

    def test_architecture_and_environment_restoration(self):
        for previous in (None, "9.0"):
            for fail in (False, True):
                with self.subTest(previous=previous, fail=fail):
                    ffi = ModuleType("tvm_ffi")
                    cpp = ModuleType("tvm_ffi.cpp")
                    result = object()

                    def build(*args, **kwargs):
                        self.assertEqual(os.environ["TVM_FFI_CUDA_ARCH_LIST"], "8.9")
                        if fail:
                            raise RuntimeError("compile failed")
                        return result

                    cpp.load_inline = build
                    ffi.cpp = cpp
                    sglang_jit.load_sglang_kernel.cache_clear()
                    with patch.dict(sys.modules, {"tvm_ffi": ffi, "tvm_ffi.cpp": cpp}), patch.dict(os.environ):
                        if previous is None:
                            os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)
                        else:
                            os.environ["TVM_FFI_CUDA_ARCH_LIST"] = previous
                        args = ("test", "test.cuh", "test", (8, 9))
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                                sglang_jit.load_sglang_kernel(*args)
                        else:
                            self.assertIs(sglang_jit.load_sglang_kernel(*args), result)
                        self.assertEqual(os.environ.get("TVM_FFI_CUDA_ARCH_LIST"), previous)
        sglang_jit.load_sglang_kernel.cache_clear()


if __name__ == "__main__":
    unittest.main()
