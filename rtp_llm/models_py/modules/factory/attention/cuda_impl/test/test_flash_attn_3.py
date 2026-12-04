import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_impl import flash_attn_3
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flash_attn_3 import (
    _MAX_QUERY_WIDTH,
    FlashAttn3PagedShortGraphImpl,
    _fixed_width_active_prefix,
    _rope_capture_inputs,
    _short_graph_num_splits,
)
from rtp_llm.ops import KvCacheDataType, fused_rope_kvcache_op
from rtp_llm.ops.fused_rope_kvcache_op import FusedRopeKVCachePrefillOpQOut


class FlashAttn3SupportTest(unittest.TestCase):
    def _make_inputs(self):
        return SimpleNamespace(
            is_prefill=True,
            is_cuda_graph=True,
            input_lengths=torch.tensor([8], dtype=torch.int32),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            kv_cache_kernel_block_id_device=torch.ones((1, 1), dtype=torch.int32),
        )

    def _make_config(self, *, need_rope_kv_cache: bool):
        return SimpleNamespace(
            use_mla=False,
            need_rope_kv_cache=need_rope_kv_cache,
            kv_cache_dtype=KvCacheDataType.BASE,
            dtype=torch.bfloat16,
            size_per_head=128,
            kernel_tokens_per_block=64,
        )

    def test_rejects_graphs_without_paged_kv_cache(self) -> None:
        with (
            mock.patch.object(flash_attn_3, "_HAS_FLASH_ATTN_3", True),
            mock.patch.object(flash_attn_3, "is_sm90", return_value=True),
        ):
            self.assertFalse(
                FlashAttn3PagedShortGraphImpl.support(
                    self._make_config(need_rope_kv_cache=False), self._make_inputs()
                )
            )
            self.assertTrue(
                FlashAttn3PagedShortGraphImpl.support(
                    self._make_config(need_rope_kv_cache=True), self._make_inputs()
                )
            )


class FusedRopeKernelImportTest(unittest.TestCase):
    def setUp(self) -> None:
        fused_rope_kvcache_op._get_fused_rope_kvcache.cache_clear()

    def tearDown(self) -> None:
        fused_rope_kvcache_op._get_fused_rope_kvcache.cache_clear()

    def test_optional_package_import_failure_uses_standalone_wrapper(self) -> None:
        standalone_wrapper = mock.Mock()
        with (
            mock.patch.dict(sys.modules, {"rtp_kernel": None}),
            mock.patch.object(
                fused_rope_kvcache_op,
                "_load_fused_rope_kvcache_without_package_init",
                return_value=standalone_wrapper,
            ) as loader,
        ):
            result = fused_rope_kvcache_op._get_fused_rope_kvcache()

        self.assertIs(result, standalone_wrapper)
        loader.assert_called_once_with()

    def test_standalone_wrapper_failure_preserves_package_error(self) -> None:
        with (
            mock.patch.dict(sys.modules, {"rtp_kernel": None}),
            mock.patch.object(
                fused_rope_kvcache_op,
                "_load_fused_rope_kvcache_without_package_init",
                side_effect=ImportError("standalone wrapper is unavailable"),
            ),
            self.assertRaisesRegex(ModuleNotFoundError, "rtp_kernel"),
        ):
            fused_rope_kvcache_op._get_fused_rope_kvcache()


class FlashAttn3GraphGeometryTest(unittest.TestCase):
    def test_one_cache_block_query_limit(self) -> None:
        self.assertEqual(_MAX_QUERY_WIDTH, 64)

    def test_unpadded_fixed_width(self) -> None:
        self.assertEqual(
            _fixed_width_active_prefix(torch.tensor([8, 8, 8], dtype=torch.int32)),
            (3, 8),
        )

    def test_padded_fixed_width_active_prefix(self) -> None:
        self.assertEqual(
            _fixed_width_active_prefix(
                torch.tensor([8, 8, 8, 0, 0, 0], dtype=torch.int32)
            ),
            (3, 8),
        )

    def test_single_active_row(self) -> None:
        self.assertEqual(
            _fixed_width_active_prefix(torch.tensor([8, 0, 0], dtype=torch.int32)),
            (1, 8),
        )

    def test_rejects_non_prefix_activity(self) -> None:
        self.assertIsNone(
            _fixed_width_active_prefix(torch.tensor([8, 0, 8], dtype=torch.int32))
        )

    def test_rejects_mixed_positive_widths(self) -> None:
        self.assertIsNone(
            _fixed_width_active_prefix(torch.tensor([8, 7, 0], dtype=torch.int32))
        )

    def test_rejects_empty_or_inactive_geometry(self) -> None:
        self.assertIsNone(_fixed_width_active_prefix(None))
        self.assertIsNone(_fixed_width_active_prefix(torch.empty(0, dtype=torch.int32)))
        self.assertIsNone(
            _fixed_width_active_prefix(torch.tensor([0, 0], dtype=torch.int32))
        )


class FlashAttn3CudaGraphPrepareTest(unittest.TestCase):
    def test_chunk_forward_uses_prefix_plus_new_tokens(self) -> None:
        impl = object.__new__(FlashAttn3PagedShortGraphImpl)
        impl.attn_configs = SimpleNamespace(
            head_num=2,
            kv_head_num=1,
            size_per_head=128,
            kernel_tokens_per_block=64,
            is_causal=True,
        )
        impl.attn_inputs = SimpleNamespace(
            prefix_lengths_device=torch.tensor([64], device="cuda", dtype=torch.int32),
            input_lengths_device=torch.tensor([8], device="cuda", dtype=torch.int32),
            kv_cache_kernel_block_id_device=torch.tensor([[0, 1]], device="cuda", dtype=torch.int32),
        )
        impl.batch_size = 1
        impl.query_width = 8
        impl.num_splits = 1
        impl.softmax_scale = 128**-0.5
        impl.cache_sequence_lengths = torch.empty(1, device="cuda", dtype=torch.int32)
        impl.rope_kvcache_impl = mock.Mock()
        impl.rope_kvcache_impl.forward.return_value = torch.zeros((8, 256), device="cuda")
        impl.rope_params = mock.Mock()
        impl.write_cache_store_impl = None
        cache = SimpleNamespace(
            kv_cache_base=torch.zeros((2, 2, 1, 64, 128), device="cuda")
        )
        with (
            mock.patch.object(flash_attn_3.common, "apply_write_cache_store"),
            mock.patch.object(
                flash_attn_3,
                "flash_attn_with_kvcache",
                return_value=torch.zeros((1, 8, 2, 128), device="cuda"),
            ) as kernel,
        ):
            output = impl.forward(torch.empty(0, device="cuda"), cache)

        self.assertEqual(output.shape, (8, 256))
        self.assertEqual(kernel.call_args.kwargs["cache_seqlens"].tolist(), [72])
        self.assertEqual(kernel.call_args.args[0].shape, (1, 8, 2, 128))

    def test_device_only_offset_helper_is_a_real_operator_contract(self) -> None:
        impl = object.__new__(FusedRopeKVCachePrefillOpQOut)
        block_ids = torch.tensor([[3, 7]], dtype=torch.int32)
        attn_inputs = SimpleNamespace(kv_cache_kernel_block_id_device=block_ids)
        fused_op = mock.Mock()
        converted = torch.tensor([[9, 11]], dtype=torch.int32)
        fused_op.convert_offset_to_block_array.return_value = converted

        with mock.patch.object(
            fused_rope_kvcache_op,
            "_get_fused_rope_kvcache",
            return_value=fused_op,
        ):
            result = impl.prepare_kv_cache_offset(attn_inputs)

        self.assertIs(result, converted)
        fused_op.convert_offset_to_block_array.assert_called_once_with(block_ids)

    def test_rope_capture_retains_device_length_buffers(self) -> None:
        host_input = torch.tensor([8], dtype=torch.int32)
        host_prefix = torch.tensor([11], dtype=torch.int32)
        device_input = torch.tensor([8], dtype=torch.int32, device="cuda")
        device_prefix = torch.tensor([11], dtype=torch.int32, device="cuda")
        inputs = SimpleNamespace(
            input_lengths=host_input,
            prefix_lengths=host_prefix,
            input_lengths_device=device_input,
            prefix_lengths_device=device_prefix,
        )

        rope_inputs = _rope_capture_inputs(inputs)

        self.assertIs(rope_inputs.input_lengths, device_input)
        self.assertIs(rope_inputs.prefix_lengths, device_prefix)
        self.assertIs(inputs.input_lengths, host_input)
        self.assertIs(inputs.prefix_lengths, host_prefix)

    def test_replay_refreshes_only_kv_offset(self) -> None:
        impl = object.__new__(FlashAttn3PagedShortGraphImpl)
        impl.rope_kvcache_impl = mock.Mock()
        impl.rope_kvcache_impl.prepare_kv_cache_offset.return_value = torch.tensor(
            [7], dtype=torch.int32
        )
        impl.rope_params = mock.Mock()
        impl.rope_params.kv_cache_offset = torch.zeros(1, dtype=torch.int32)
        attn_inputs = mock.Mock()

        impl.prepare_cuda_graph(attn_inputs)

        impl.rope_kvcache_impl.prepare_kv_cache_offset.assert_called_once_with(
            attn_inputs
        )
        impl.rope_kvcache_impl.prepare.assert_not_called()
        self.assertEqual(impl.rope_params.kv_cache_offset.item(), 7)
        self.assertTrue(impl.cuda_graph_uses_device_metadata)
        self.assertTrue(impl.skip_host_block_table_mirror_d2h)


class FlashAttn3SplitSchedulerTest(unittest.TestCase):
    def test_h20_qwen3_dspark_tp2_capture_buckets(self) -> None:
        expected = {1: 32, 8: 4, 16: 2, 24: 1, 32: 1}
        for batch_size, num_splits in expected.items():
            with self.subTest(batch_size=batch_size):
                self.assertEqual(
                    _short_graph_num_splits(batch_size, 10, 78), num_splits
                )

    def test_caps_tiny_grids_and_rejects_invalid_geometry(self) -> None:
        self.assertEqual(_short_graph_num_splits(1, 1, 120), 32)
        for args in ((0, 1, 78), (1, 0, 78), (1, 1, 0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    _short_graph_num_splits(*args)


if __name__ == "__main__":
    unittest.main()
