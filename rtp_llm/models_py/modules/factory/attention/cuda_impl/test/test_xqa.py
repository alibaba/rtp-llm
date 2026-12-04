import logging
import os
import unittest
from types import SimpleNamespace
from typing import List
from unittest import mock
from unittest.mock import patch

# DeepJIT derives its on-disk kernel cache from $HOME and asserts when it is
# empty ("HOME environment variable must not be empty", cache/disk.hpp). Some
# CI test actions run without HOME, which flaked the decode cases; give the
# process a writable fallback before any rtp-kernel/JIT import runs.
if not os.environ.get("HOME"):
    os.environ["HOME"] = os.environ.get("TEST_TMPDIR") or "/tmp"

import torch
from base_attention_test import BaseAttentionTest, fill_paged_kv_cache

from rtp_llm.models_py.modules.factory.attention import attn_factory
from rtp_llm.models_py.modules.factory.attention.cuda_impl import xqa
from rtp_llm.models_py.modules.factory.attention.cuda_impl.xqa import (
    XQADecodeImpl,
    XQASpecVerifyImpl,
    _load_xqa_fn,
)
from rtp_llm.models_py.utils.arch import get_sm, is_sm12x
from rtp_llm.ops import AttentionConfigs, KvCacheDataType, RopeStyle
from rtp_llm.ops.compute_ops import PyAttentionInputs
from rtp_llm.ops.fused_rope_kvcache_op import (
    DecodeRopeContractError,
    FusedRopeAttnParams,
    FusedRopeKVCacheDecodeOp,
)
from rtp_llm.test.utils.cuda_graph_util import record_graph_capture

logging.basicConfig(level=logging.INFO, format="%(message)s")


class TestFusedRopeKVCacheDecodeSequenceLengths(BaseAttentionTest):
    """Test the shared decode-RoPE sequence-length buffer contract."""

    def _real_kernel_case(self, sequence_lengths: List[int]):
        config = self._create_config()
        config.attn_configs.need_rope_kv_cache = True
        config.attn_configs.max_seq_len = 128
        config.attn_configs.rope_config.style = RopeStyle.Base
        config.attn_configs.rope_config.dim = config.size_per_head
        config.attn_configs.rope_config.base = 10000
        config.attn_configs.rope_config.max_pos = 128

        inputs = self._create_attention_inputs_base(
            len(sequence_lengths), sequence_lengths, config.seq_size_per_block
        )
        inputs.is_cuda_graph = True

        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        params = op.prepare(inputs)
        qkv_width = (config.head_num + 2 * config.head_num_kv) * config.size_per_head
        qkv = torch.randn(
            len(sequence_lengths),
            qkv_width,
            dtype=torch.float16,
            device=self.device,
        )
        kv_cache, _, _ = self._create_kv_cache(
            self._calculate_total_blocks(sequence_lengths, config.seq_size_per_block),
            config.seq_size_per_block,
            config.head_num_kv,
            config.size_per_head,
        )
        return config, inputs, op, params, qkv, kv_cache

    @staticmethod
    def _base_rope_reference(
        qkv: torch.Tensor,
        positions: torch.Tensor,
        head_num: int,
        head_dim: int,
        rope_base: int,
    ) -> torch.Tensor:
        q = qkv[:, : head_num * head_dim].reshape(-1, head_num, head_dim)
        q_float = q.float()
        half_dim = head_dim // 2
        inv_freq = 1.0 / (
            rope_base
            ** (torch.arange(0, head_dim, 2, device=q.device).float() / head_dim)
        )
        freqs = positions.to(device=q.device, dtype=torch.float32)[:, None] * inv_freq
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1)[:, None, :]
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1)[:, None, :]
        rotated_half = torch.cat(
            (-q_float[..., half_dim:], q_float[..., :half_dim]), dim=-1
        )
        return (q_float * cos + rotated_half * sin).to(q.dtype)

    def _inputs(
        self,
        values: List[int],
        *,
        is_cuda_graph: bool = True,
        pinned: bool = True,
        dtype: torch.dtype = torch.int32,
        with_target: bool = True,
    ) -> PyAttentionInputs:
        inputs = PyAttentionInputs()
        inputs.is_cuda_graph = is_cuda_graph
        source = torch.tensor(values, dtype=dtype)
        inputs.sequence_lengths = source.pin_memory() if pinned else source
        if with_target:
            # Deliberately unrelated values: the op must mirror the authoritative
            # host tensor. CudaGraphRunner, not this op, owns padding-tail zeroing.
            inputs.sequence_lengths_plus_1_device = torch.full(
                (len(values),), 901, dtype=torch.int32, device=self.device
            )
        return inputs

    def _params(
        self,
        sequence_lengths: torch.Tensor,
        kv_cache_offset: torch.Tensor | None,
    ) -> FusedRopeAttnParams:
        empty = torch.empty(0, dtype=torch.int32, device=self.device)
        return FusedRopeAttnParams(
            kv_cache_offset=kv_cache_offset,
            kv_cache_offset_h=None,
            padding_offset=None,
            position_ids=None,
            cu_seqlens=empty,
            cu_kv_seqlens=empty,
            input_lengths=empty,
            prefix_lengths=empty,
            sequence_lengths=sequence_lengths,
            max_seq_len=0,
            max_prefix_length=0,
            context_total_kv_length=0,
            decode_plan=True,
            attn_type=torch.float16,
        )

    def test_replay_reuses_buffer_and_mirrors_source_values(self):
        config = self._create_config()
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)

        capture_inputs = self._inputs([10, 20, 30, 40])
        capture_buffer = op.refresh_sequence_lengths(capture_inputs)
        capture_ptr = capture_buffer.data_ptr()

        replay_inputs = self._inputs([100, 200, 0, 0])
        replay_buffer = op.refresh_sequence_lengths(replay_inputs)
        torch.cuda.synchronize()

        self.assertIs(replay_buffer, capture_buffer)
        self.assertEqual(replay_buffer.data_ptr(), capture_ptr)
        self.assertTrue(replay_buffer.is_cuda)
        self.assertEqual(replay_buffer.dtype, torch.int32)
        torch.testing.assert_close(
            replay_buffer.cpu(), torch.tensor([100, 200, 0, 0], dtype=torch.int32)
        )

    def test_cuda_source_is_copied_into_owned_buffer(self):
        config = self._create_config()
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        inputs = PyAttentionInputs()
        inputs.is_cuda_graph = False
        inputs.sequence_lengths = torch.tensor(
            [7], dtype=torch.int32, device=self.device
        )

        sequence_lengths = op.refresh_sequence_lengths(inputs)

        self.assertTrue(sequence_lengths.is_cuda)
        self.assertNotEqual(
            sequence_lengths.data_ptr(), inputs.sequence_lengths.data_ptr()
        )
        torch.testing.assert_close(sequence_lengths, inputs.sequence_lengths)

    def test_pageable_cpu_source_uses_sync_copy_outside_graph(self):
        config = self._create_config()
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        inputs = self._inputs([1], is_cuda_graph=False, pinned=False)

        sequence_lengths = op.refresh_sequence_lengths(inputs, self.device)

        torch.testing.assert_close(sequence_lengths.cpu(), inputs.sequence_lengths)

    def test_contract_errors(self):
        config = self._create_config()

        missing = PyAttentionInputs()
        missing.is_cuda_graph = False

        cases = [
            ("missing", missing, None, "non-empty"),
            (
                "empty",
                self._inputs([], is_cuda_graph=False),
                None,
                "non-empty",
            ),
            (
                "dtype",
                self._inputs([1], is_cuda_graph=False, dtype=torch.int64),
                None,
                "torch.int32",
            ),
            (
                "pageable_graph_source",
                self._inputs([1], pinned=False),
                self.device,
                "CUDA or pinned",
            ),
            (
                "missing_target",
                self._inputs([1], is_cuda_graph=False, with_target=False),
                None,
                "CUDA target device",
            ),
        ]
        for name, inputs, device, message in cases:
            with self.subTest(name=name):
                op = FusedRopeKVCacheDecodeOp(config.attn_configs)
                with self.assertRaisesRegex(DecodeRopeContractError, message):
                    op.refresh_sequence_lengths(inputs, device)

        pageable_replay = self._inputs([1], is_cuda_graph=False, pinned=False)
        with self.assertRaisesRegex(DecodeRopeContractError, "CUDA or pinned"):
            FusedRopeKVCacheDecodeOp(config.attn_configs).refresh_sequence_lengths(
                pageable_replay,
                self.device,
                forbid_reallocation=True,
            )

    def test_prepare_reuses_owned_sequence_lengths_buffer(self):
        config = self._create_config()
        config.attn_configs.need_rope_kv_cache = True
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        inputs = self._create_attention_inputs_base(1, [2], 64)
        inputs.is_cuda_graph = True

        first = op.prepare(inputs)
        first_ptr = first.sequence_lengths.data_ptr()
        inputs.sequence_lengths.fill_(7)
        second = op.prepare(inputs)
        torch.cuda.synchronize()

        self.assertIs(first.sequence_lengths, second.sequence_lengths)
        self.assertEqual(second.sequence_lengths.data_ptr(), first_ptr)
        torch.testing.assert_close(
            second.sequence_lengths.cpu(), torch.tensor([7], dtype=torch.int32)
        )

    def test_real_kernel_uses_owned_device_sequence_lengths(self):
        cases = ([5], [5, 9, 1, 1])
        for sequence_lengths in cases:
            with self.subTest(sequence_lengths=sequence_lengths):
                config, inputs, op, params, qkv, kv_cache = self._real_kernel_case(
                    list(sequence_lengths)
                )

                actual = op.forward(qkv, kv_cache, params)
                expected = self._base_rope_reference(
                    qkv,
                    inputs.sequence_lengths,
                    config.head_num,
                    config.size_per_head,
                    config.attn_configs.rope_config.base,
                )

                self.assertTrue(params.sequence_lengths.is_cuda)
                self.assertIs(params.sequence_lengths, op._sequence_lengths_device)
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_real_kernel_graph_replay_observes_refreshed_lengths(self):
        capture_lengths = [3, 6, 1, 1]
        config, inputs, op, params, qkv, kv_cache = self._real_kernel_case(
            capture_lengths
        )
        sequence_lengths_ptr = params.sequence_lengths.data_ptr()

        # Materialize lazy kernel/rope-cache state before graph capture.
        op.forward(qkv, kv_cache, params)
        torch.cuda.synchronize()
        with record_graph_capture() as graph:
            graph_output = op.forward(qkv, kv_cache, params)
        graph.replay()
        torch.cuda.synchronize()
        capture_output = graph_output.clone()
        capture_expected = self._base_rope_reference(
            qkv,
            inputs.sequence_lengths,
            config.head_num,
            config.size_per_head,
            config.attn_configs.rope_config.base,
        )
        torch.testing.assert_close(
            capture_output, capture_expected, rtol=1e-2, atol=1e-2
        )

        # Keep the graph-batch tail at zero, matching CudaGraphRunner padding.
        replay_positions = torch.tensor([11, 19, 0, 0], dtype=torch.int32)
        inputs.sequence_lengths.copy_(replay_positions)
        replay_buffer = op.refresh_sequence_lengths(inputs, forbid_reallocation=True)
        self.assertIs(replay_buffer, params.sequence_lengths)
        self.assertEqual(replay_buffer.data_ptr(), sequence_lengths_ptr)

        graph.replay()
        torch.cuda.synchronize()
        replay_output = graph_output.clone()
        replay_expected = self._base_rope_reference(
            qkv,
            replay_positions,
            config.head_num,
            config.size_per_head,
            config.attn_configs.rope_config.base,
        )
        torch.testing.assert_close(replay_output, replay_expected, rtol=1e-2, atol=1e-2)
        self.assertFalse(torch.allclose(capture_output[:2], replay_output[:2]))
        torch.testing.assert_close(capture_output[2:], replay_output[2:])

    def test_prepare_skips_unused_rope_buffer_for_pageable_input(self):
        config = self._create_config()
        config.attn_configs.need_rope_kv_cache = False
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        inputs = self._create_attention_inputs_base(1, [2], 64)
        inputs.sequence_lengths = torch.tensor([1], dtype=torch.int32)
        inputs.is_cuda_graph = True

        params = op.prepare(inputs)

        self.assertIs(params.sequence_lengths, inputs.sequence_lengths)
        self.assertIsNone(op._sequence_lengths_device)

    def test_graph_shape_change_is_rejected(self):
        config = self._create_config()
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        op.refresh_sequence_lengths(self._inputs([1, 2], is_cuda_graph=False))

        with self.assertRaisesRegex(DecodeRopeContractError, "cannot resize or move"):
            op.refresh_sequence_lengths(
                self._inputs([3], is_cuda_graph=False), forbid_reallocation=True
            )

    def test_indexless_device_reuses_buffer_and_eager_resize_rebinds(self):
        config = self._create_config()
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        first_inputs = self._inputs([1, 2], is_cuda_graph=False)
        first = op.refresh_sequence_lengths(first_inputs, torch.device("cuda"))
        first_ptr = first.data_ptr()

        second = op.refresh_sequence_lengths(first_inputs, self.device)
        self.assertIs(second, first)
        self.assertEqual(second.data_ptr(), first_ptr)

        resized_inputs = self._inputs([3], is_cuda_graph=False)
        resized = op.refresh_sequence_lengths(resized_inputs, self.device)
        self.assertIsNot(resized, first)
        self.assertEqual(tuple(resized.shape), (1,))
        torch.testing.assert_close(resized.cpu(), torch.tensor([3], dtype=torch.int32))

    def test_forward_rejects_missing_offset_and_non_owned_lengths(self):
        config = self._create_config()
        op = FusedRopeKVCacheDecodeOp(config.attn_configs)
        qkv = torch.empty(0, device=self.device)
        host_lengths = torch.tensor([1], dtype=torch.int32).pin_memory()

        with self.assertRaisesRegex(DecodeRopeContractError, "kv_cache_offset"):
            op.forward(qkv, None, self._params(host_lengths, None))

        offset = torch.empty(0, dtype=torch.int32, device=self.device)
        with self.assertRaisesRegex(DecodeRopeContractError, "must be on CUDA"):
            op.forward(qkv, None, self._params(host_lengths, offset))

        foreign_device_lengths = torch.tensor(
            [1], dtype=torch.int32, device=self.device
        )
        with self.assertRaisesRegex(DecodeRopeContractError, "op-owned"):
            op.forward(qkv, None, self._params(foreign_device_lengths, offset))

    def test_factory_reraises_decode_rope_contract_errors(self):
        class ContractFailImpl:
            accepts_fmha_config = False

            @classmethod
            def support(cls, attn_configs, attn_inputs):
                return True

            @classmethod
            def support_parallelism_config(cls, parallelism_config):
                return True

            def __init__(self, *args, **kwargs):
                raise DecodeRopeContractError("invalid decode RoPE input")

        class FallbackImpl:
            accepts_fmha_config = False
            construction_calls = 0

            @classmethod
            def support(cls, attn_configs, attn_inputs):
                return True

            @classmethod
            def support_parallelism_config(cls, parallelism_config):
                return True

            def __init__(self, *args, **kwargs):
                type(self).construction_calls += 1

        inputs = PyAttentionInputs()
        inputs.is_prefill = False
        config = self._create_config().attn_configs

        with patch.object(
            attn_factory,
            "DECODE_MHA_IMPS",
            [ContractFailImpl, FallbackImpl],
        ):
            with self.assertRaisesRegex(
                DecodeRopeContractError, "invalid decode RoPE input"
            ):
                attn_factory.get_fmha_impl(config, None, inputs)

        self.assertEqual(FallbackImpl.construction_calls, 0)


class TestXQAOutputBufferNoZeroParity(BaseAttentionTest):
    """Verify XQA Decode & SpecVerify produce exact output without .zero_()."""

    def setUp(self):
        super().setUp()
        if is_sm12x() or get_sm()[0] not in (9, 10):
            self.skipTest("XQA GPU parity requires SM90 or SM100")
        try:
            _load_xqa_fn()
        except Exception as exc:
            self.skipTest(f"FlashInfer XQA unavailable: {exc}")

    def _assert_dirty_parity(self, run_fn, get_out_buf, label: str) -> None:
        buf = get_out_buf()
        buf.zero_()
        out_zero = run_fn().clone()
        for fill_val in (float("nan"), 999.0):
            buf.fill_(fill_val)
            out_dirty = run_fn().clone()
            torch.cuda.synchronize()
            self.assertFalse(torch.isnan(out_dirty).any().item(), label)
            self.assertEqual((out_dirty - out_zero).abs().max().item(), 0.0, label)

    def test_xqa_decode_and_spec_verify_dirty_output_buffer_parity(self):
        self.kv_cache_dtype = KvCacheDataType.FP8
        cfg = self._create_config(head_num=6, head_num_kv=1, size_per_head=256, seq_size_per_block=64, data_type="bf16")
        cfg.attn_configs.need_rope_kv_cache = False
        cfg.attn_configs.is_causal = True
        cfg.attn_configs.rope_config.style = RopeStyle.No
        cfg.attn_configs.max_seq_len = 4096
        bs, seq_len = 4, 2048
        cache_dtype = self.cache_dtype(cfg.attn_configs)
        bt = self._create_kv_cache_block_ids(bs, [seq_len] * bs, 64)
        k_l = [torch.randn(seq_len, 1, 256, dtype=torch.bfloat16, device=self.device).to(cache_dtype) for _ in range(bs)]
        v_l = [torch.randn(seq_len, 1, 256, dtype=torch.bfloat16, device=self.device).to(cache_dtype) for _ in range(bs)]
        kv_cache = fill_paged_kv_cache(k_l, v_l, [seq_len] * bs, bt, 64, 1, 256, cache_dtype, self.device)
        dec_in = self._create_attention_inputs_base(bs, [seq_len] * bs, 64, torch.bfloat16)
        dec_in.sequence_lengths = torch.full((bs,), seq_len - 1, dtype=torch.int32).pin_memory()
        dec_in.decode_cu_seqlens = torch.arange(0, bs + 1, dtype=torch.int32)
        dec_in.input_lengths = torch.ones((bs,), dtype=torch.int32)
        impl = XQADecodeImpl(cfg.attn_configs, dec_in, cfg.parallelism_config)
        q = torch.randn(bs, 6, 256, dtype=torch.bfloat16, device=self.device)
        with patch.object(xqa, "_compute_xqa_nb_sub_seq", return_value=16):
            self._assert_dirty_parity(lambda: impl.forward(q, kv_cache), lambda: impl.fmha_impl._output_buffer, "decode")

        cfg.attn_configs.need_rope_kv_cache = True
        spec_in = self._create_chunked_prefill_attention_inputs(bs, [seq_len - 5] * bs, [5] * bs, 64, torch.bfloat16)
        spec_in.is_target_verify = True
        spec_in.cu_kv_seqlens_device = torch.arange(0, (bs + 1) * seq_len, seq_len, dtype=torch.int32, device=self.device)
        spec_in.padding_offset = torch.zeros(bs * 5, dtype=torch.int32, device=self.device)
        skv, _, _ = self._create_kv_cache(self._calculate_total_blocks([seq_len] * bs, 64), 64, 1, 256, dtype=cache_dtype)
        skv_snap = skv.kv_cache_base.clone()
        s_snap = skv.kv_scale_base.clone() if skv.kv_scale_base is not None else None
        spec_impl = XQASpecVerifyImpl(cfg.attn_configs, spec_in, cfg.parallelism_config)
        spec_impl._nb_sub_seq = 16
        qkv = torch.randn(bs * 5, 8 * 256, dtype=torch.bfloat16, device=self.device)

        def _run_spec():
            skv.kv_cache_base.copy_(skv_snap)
            if s_snap is not None:
                skv.kv_scale_base.copy_(s_snap)
            return spec_impl.forward(qkv, skv)

        self._assert_dirty_parity(_run_spec, lambda: spec_impl._output_buffer, "spec")


class TestXQAUnitSelection(unittest.TestCase):
    @staticmethod
    def _make_cfg(head_num: int = 6, kv_head_num: int = 1) -> AttentionConfigs:
        cfg = AttentionConfigs()
        cfg.dtype = torch.bfloat16
        cfg.kv_cache_dtype = KvCacheDataType.BASE
        cfg.head_num, cfg.kv_head_num, cfg.size_per_head = head_num, kv_head_num, 256
        cfg.is_causal, cfg.q_scaling, cfg.softmax_extra_scale = True, 1.0, 1.0
        cfg.use_mla, cfg.sliding_window, cfg.use_logn_attn, cfg.kernel_tokens_per_block = False, 0, False, 64
        cfg.rope_config.style = RopeStyle.Base
        return cfg

    @staticmethod
    def _make_decode_inputs(batch_size: int, q_len: int = 1, is_cg: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            is_prefill=False,
            is_cuda_graph=is_cg,
            decode_cu_seqlens=torch.arange(batch_size + 1, dtype=torch.int32) * q_len,
            sequence_lengths=torch.full((batch_size,), 512, dtype=torch.int32),
            input_lengths=torch.full((batch_size,), q_len, dtype=torch.int32),
        )

    def test_xqa_splits_wrapper_and_support(self):
        with mock.patch.object(xqa, "get_sm", return_value=(9, 0)):
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 93), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 94), 32)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 8, 2, 128), 4)
        with mock.patch.object(xqa, "get_sm", return_value=(10, 0)):
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(132, 1, 1, 125), 125)

        cfg = self._make_cfg()
        cfg.need_rope_kv_cache = False
        mock_xqa = mock.MagicMock()
        with (
            mock.patch.object(xqa, "get_sm", return_value=(9, 0)),
            mock.patch.object(xqa, "get_num_device_sms", return_value=78),
            mock.patch.object(xqa, "get_xqa_workspace_buffer", return_value=torch.zeros(16)),
            mock.patch.object(xqa, "get_xqa_semaphores_buffer", return_value=torch.zeros(16)),
            mock.patch.object(xqa, "_load_xqa_fn", return_value=(mock_xqa, {"nb_sub_seq_per_seq", "use_qgmma"})),
            mock.patch.object(xqa, "_init_decode_cg_params", None),
            mock.patch.object(xqa.torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            inp = self._make_decode_inputs(1)
            inp.cu_seqlens_device = None
            inp.kv_cache_kernel_block_id_device = torch.zeros((1, 256), dtype=torch.int32)
            w = xqa.XQAWrapper(cfg, inp)
            w._batch_size, w._q_len_per_req, w._spec_mask = 1, 1, None
            w._output_buffer = mock.MagicMock(wraps=torch.zeros((1, 1, 1, 6, 256)))
            w._seq_lens_4d = torch.tensor([[6000]], dtype=torch.uint32)
            w.forward(
                torch.zeros((1, 6, 256), dtype=torch.bfloat16),
                SimpleNamespace(kv_cache_base=torch.zeros((200, 2, 1, 64, 256), dtype=torch.bfloat16)),
                xqa.XQAParams(torch.zeros((1, 256), dtype=torch.int32), torch.tensor([5999], dtype=torch.int32), 1, 6000),
            )
            self.assertEqual(mock_xqa.call_args.kwargs["nb_sub_seq_per_seq"], 32)
            w._output_buffer.zero_.assert_not_called()

        impl = XQADecodeImpl.__new__(XQADecodeImpl)
        impl.need_rope_kv_cache, impl._cg, impl.rope_kvcache_impl = True, SimpleNamespace(N=4), None
        self.assertIsNone(impl._get_fusable_rope_seq_lens_buffer())

        with mock.patch.object(xqa, "is_sm12x", return_value=False), mock.patch.object(xqa, "get_sm", return_value=(9, 0)):
            self.assertTrue(xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(4)))
            self.assertFalse(xqa.XQADecodeImpl.support(self._make_cfg(6, 4), self._make_decode_inputs(1)))
            self.assertFalse(xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(0)))
        with mock.patch.object(xqa, "is_sm12x", return_value=True):
            self.assertFalse(xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(1)))


if __name__ == "__main__":
    unittest.main()
