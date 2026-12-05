"""Check K3 versus generic buffer protocols without CUDA or RTP bindings."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_module(filename: str, module_name: str):
    path = Path(__file__).resolve().parents[1] / "mega_moe" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    # These tests exercise allocation dispatch and size metadata. Tensor
    # operations are deliberately outside this CPU-only contract boundary.
    with patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
        spec.loader.exec_module(module)
    return module


class _Group:
    def size(self):
        return 8


class _Backend:
    def __init__(self):
        self.calls = []
        self.size_calls = []
        self._C = types.SimpleNamespace(
            get_token_alignment_for_mega_moe_k3=lambda: 16,
            get_symm_buffer_size_for_mega_moe_k3=self._k3_size,
            get_symm_buffer_size_for_mega_moe=self._generic_size,
        )

    def _k3_size(self, ranks, experts, capacity, topk, hidden, inter, mma, activation):
        self.size_calls.append(("k3", capacity, mma, activation))
        return (capacity * hidden, None)

    def _generic_size(
        self, ranks, experts, capacity, topk, hidden, inter, fp8, activation
    ):
        self.size_calls.append(("generic", capacity, fp8, activation))
        return (capacity * hidden, None)

    # Strict signatures catch accidentally passing the generic bool dispatch
    # argument to the separate K3 API, or vice versa.
    def get_symm_buffer_for_mega_moe_k3(
        self,
        *,
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        mma_type,
        activation,
        shared_intermediate_hidden=None,
    ):
        self.calls.append(
            (
                "k3",
                num_max_tokens_per_rank,
                mma_type,
                activation,
                shared_intermediate_hidden,
            )
        )
        if shared_intermediate_hidden is not None:
            return types.SimpleNamespace(
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                shared_l2_acts=types.SimpleNamespace(
                    shape=(num_max_tokens_per_rank, shared_intermediate_hidden)
                ),
            )
        return object()

    def get_symm_buffer_for_mega_moe(
        self,
        *,
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        use_fp8_dispatch,
        activation,
    ):
        self.calls.append(
            ("generic", num_max_tokens_per_rank, use_fp8_dispatch, activation)
        )
        return object()


class K3BufferContractTest(unittest.TestCase):
    def setUp(self):
        self.k3_module = _load_module("k3_buffer.py", "mega_moe_k3_buffer_contract")
        self.generic_module = _load_module("buffer.py", "mega_moe_buffer_contract")
        self.backend = _Backend()
        backend_patch = patch.dict(sys.modules, {"deep_gemm": self.backend})
        backend_patch.start()
        self.addCleanup(backend_patch.stop)
        self.group = _Group()
        self.k3_shape = dict(
            group=self.group,
            num_experts=384,
            num_max_tokens_per_rank=17,
            num_topk=8,
            hidden=3584,
            intermediate_hidden=3072,
        )
        self.generic_shape = dict(self.k3_shape, use_fp8_dispatch=True)

    def test_k3_uses_its_factory_and_aligned_size_query(self):
        first = self.k3_module._get_or_create_mega_k3_buf(
            **self.k3_shape, activation="situ"
        )
        reused = self.k3_module._get_or_create_mega_k3_buf(
            **self.k3_shape, activation="situ"
        )
        self.assertIs(first, reused)
        self.assertEqual(self.backend.calls, [("k3", 17, "fp8xfp4", "situ", None)])
        self.assertEqual(self.backend.size_calls, [("k3", 32, "fp8xfp4", "situ")])

    def test_different_shapes_and_shared_intermediate_do_not_collide(self):
        first = self.k3_module._get_or_create_mega_k3_buf(
            **self.k3_shape, activation="situ"
        )
        other_tokens = self.k3_module._get_or_create_mega_k3_buf(
            **dict(self.k3_shape, num_max_tokens_per_rank=33), activation="situ"
        )
        with_shared = self.k3_module._get_or_create_mega_k3_buf(
            **self.k3_shape, activation="situ", shared_intermediate_hidden=2048
        )
        self.assertIsNot(first, other_tokens)
        self.assertIsNot(first, with_shared)
        self.assertEqual(
            self.backend.calls,
            [
                ("k3", 17, "fp8xfp4", "situ", None),
                ("k3", 33, "fp8xfp4", "situ", None),
                ("k3", 17, "fp8xfp4", "situ", 2048),
            ],
        )

    def test_generic_api_and_cache_remain_independent(self):
        generic = self.generic_module._get_or_create_mega_buf(
            **self.generic_shape, activation="swiglu"
        )
        k3 = self.k3_module._get_or_create_mega_k3_buf(
            **self.k3_shape, activation="situ"
        )
        self.assertIsNot(generic, k3)
        self.assertEqual(
            self.backend.calls,
            [
                ("generic", 17, True, "swiglu"),
                ("k3", 17, "fp8xfp4", "situ", None),
            ],
        )
        self.assertEqual(self.backend.size_calls[0], ("generic", 17, True, "swiglu"))

    def test_missing_k3_api_does_not_fall_back_to_generic_layout(self):
        backend = types.SimpleNamespace(
            _C=self.backend._C,
            get_symm_buffer_for_mega_moe=self.backend.get_symm_buffer_for_mega_moe,
        )
        with patch.dict(sys.modules, {"deep_gemm": backend}):
            with self.assertRaisesRegex(
                AttributeError, "get_symm_buffer_for_mega_moe_k3"
            ):
                self.k3_module._get_or_create_mega_k3_buf(
                    **self.k3_shape, activation="situ"
                )
        self.assertEqual(self.backend.calls, [])


if __name__ == "__main__":
    unittest.main()
