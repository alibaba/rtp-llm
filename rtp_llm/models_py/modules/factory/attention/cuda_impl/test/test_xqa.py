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

    _HEAD_NUM = 6
    _KV_HEAD_NUM = 1
    _HEAD_DIM = 256
    _BLOCK_SIZE = 64
    _SEQ_LEN = 2048  # 32 blocks so nb_sub_seq in (1, 8, 16, 32) all map cleanly
    _BATCH_SIZES = (1, 4, 8, 16, 32)
    _Q_LENS = (1, 5)
    _NB_SUB_SEQS = (1, 8, 16, 32)

    def setUp(self):
        super().setUp()
        if is_sm12x() or get_sm()[0] not in (9, 10):
            self.skipTest("XQA GPU parity requires SM90 or SM100")
        try:
            _load_xqa_fn()
        except Exception as exc:
            self.skipTest(f"FlashInfer XQA unavailable: {exc}")

    def _assert_dirty_fill_parity(
        self,
        run_fn,
        get_out_buf,
        *,
        case_label: str,
        active_rows: int | None = None,
    ) -> None:
        buf = get_out_buf()
        buf.zero_()
        out_zero = run_fn().clone()

        buf.fill_(float("nan"))
        out_nan = run_fn().clone()

        buf.fill_(999.0)
        out_999 = run_fn().clone()
        torch.cuda.synchronize()

        if active_rows is not None:
            out_zero = out_zero[:active_rows]
            out_nan = out_nan[:active_rows]
            out_999 = out_999[:active_rows]

        self.assertFalse(torch.isnan(out_zero).any().item(), f"{case_label}: zero NaN")
        self.assertFalse(torch.isnan(out_nan).any().item(), f"{case_label}: nan NaN")
        self.assertFalse(torch.isnan(out_999).any().item(), f"{case_label}: 999 NaN")
        self.assertFalse(torch.isinf(out_nan).any().item(), f"{case_label}: nan Inf")
        self.assertFalse(torch.isinf(out_999).any().item(), f"{case_label}: 999 Inf")
        self.assertGreater(
            out_zero.abs().max().item(),
            0.0,
            f"{case_label}: unexpectedly all-zero output",
        )
        diff_nan = (out_nan - out_zero).abs().max().item()
        diff_999 = (out_999 - out_zero).abs().max().item()
        self.assertEqual(diff_nan, 0.0, f"{case_label}: nan fill diff={diff_nan}")
        self.assertEqual(diff_999, 0.0, f"{case_label}: 999 fill diff={diff_999}")

    def _make_xqa_config(
        self,
        *,
        kv_cache_dtype: KvCacheDataType,
        need_rope_kv_cache: bool,
    ):
        self.kv_cache_dtype = kv_cache_dtype
        cfg = self._create_config(
            head_num=self._HEAD_NUM,
            head_num_kv=self._KV_HEAD_NUM,
            size_per_head=self._HEAD_DIM,
            seq_size_per_block=self._BLOCK_SIZE,
            data_type="bf16",
        )
        cfg.attn_configs.need_rope_kv_cache = need_rope_kv_cache
        cfg.attn_configs.is_causal = True
        cfg.attn_configs.rope_config.style = RopeStyle.No
        cfg.attn_configs.max_seq_len = 4096
        return cfg

    def test_xqa_decode_dirty_output_buffer_parity(self):
        for kv_dtype_enum in (KvCacheDataType.BASE, KvCacheDataType.FP8):
            cfg = self._make_xqa_config(
                kv_cache_dtype=kv_dtype_enum, need_rope_kv_cache=False
            )
            cache_dtype = self.cache_dtype(cfg.attn_configs)
            for bs in self._BATCH_SIZES:
                seq_lens_full = [self._SEQ_LEN] * bs
                block_table = self._create_kv_cache_block_ids(
                    bs, seq_lens_full, self._BLOCK_SIZE
                )
                k_list = [
                    torch.randn(
                        self._SEQ_LEN,
                        self._KV_HEAD_NUM,
                        self._HEAD_DIM,
                        dtype=torch.bfloat16,
                        device=self.device,
                    ).to(cache_dtype)
                    for _ in range(bs)
                ]
                v_list = [
                    torch.randn(
                        self._SEQ_LEN,
                        self._KV_HEAD_NUM,
                        self._HEAD_DIM,
                        dtype=torch.bfloat16,
                        device=self.device,
                    ).to(cache_dtype)
                    for _ in range(bs)
                ]
                kv_cache = fill_paged_kv_cache(
                    k_list,
                    v_list,
                    seq_lens_full,
                    block_table,
                    self._BLOCK_SIZE,
                    self._KV_HEAD_NUM,
                    self._HEAD_DIM,
                    cache_dtype,
                    self.device,
                )

                for q_len in self._Q_LENS:
                    inputs = self._create_attention_inputs_base(
                        bs, seq_lens_full, self._BLOCK_SIZE, torch.bfloat16
                    )
                    inputs.sequence_lengths = torch.full(
                        (bs,), self._SEQ_LEN - q_len, dtype=torch.int32
                    ).pin_memory()
                    inputs.decode_cu_seqlens = (
                        torch.arange(0, bs + 1, dtype=torch.int32) * q_len
                    )
                    inputs.input_lengths = torch.full((bs,), q_len, dtype=torch.int32)
                    self.assertTrue(XQADecodeImpl.support(cfg.attn_configs, inputs))
                    impl = XQADecodeImpl(
                        cfg.attn_configs, inputs, cfg.parallelism_config
                    )
                    q = torch.randn(
                        bs * q_len,
                        self._HEAD_NUM,
                        self._HEAD_DIM,
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    for nb in self._NB_SUB_SEQS:
                        label = f"decode kv={kv_dtype_enum} bs={bs} q={q_len} nb={nb}"
                        with (
                            self.subTest(case=label),
                            patch.object(
                                xqa, "_compute_xqa_nb_sub_seq", return_value=nb
                            ) as mock_splits,
                        ):
                            self._assert_dirty_fill_parity(
                                lambda: impl.forward(q, kv_cache),
                                lambda: impl.fmha_impl._output_buffer,
                                case_label=label,
                            )
                            if "nb_sub_seq_per_seq" in impl.fmha_impl._xqa_parameters:
                                self.assertGreaterEqual(mock_splits.call_count, 1)

            # Padded CUDA graph decode batch (padding rows have seq_len == 0 -> +1 >= q_len=1).
            pad_bs, active_bs = 4, 2
            pad_kv_lens = [self._SEQ_LEN, self._SEQ_LEN, 1, 1]
            pad_inputs = self._create_attention_inputs_base(
                pad_bs, pad_kv_lens, self._BLOCK_SIZE, torch.bfloat16
            )
            pad_inputs.is_cuda_graph = True
            pad_inputs.decode_cu_seqlens = torch.arange(
                0, pad_bs + 1, dtype=torch.int32
            )
            pad_kv_cache, _, _ = self._create_kv_cache(
                self._calculate_total_blocks(pad_kv_lens, self._BLOCK_SIZE),
                self._BLOCK_SIZE,
                self._KV_HEAD_NUM,
                self._HEAD_DIM,
                dtype=cache_dtype,
            )
            pad_impl = XQADecodeImpl(
                cfg.attn_configs, pad_inputs, cfg.parallelism_config
            )
            pad_q = torch.randn(
                pad_bs,
                self._HEAD_NUM,
                self._HEAD_DIM,
                dtype=torch.bfloat16,
                device=self.device,
            )
            with patch.object(xqa, "_compute_xqa_nb_sub_seq", return_value=16):
                self._assert_dirty_fill_parity(
                    lambda: pad_impl.forward(pad_q, pad_kv_cache),
                    lambda: pad_impl.fmha_impl._output_buffer,
                    case_label=f"decode_padded kv={kv_dtype_enum}",
                    active_rows=active_bs,
                )

    def test_xqa_spec_verify_dirty_output_buffer_parity(self):
        qkv_cols = (self._HEAD_NUM + 2 * self._KV_HEAD_NUM) * self._HEAD_DIM
        for kv_dtype_enum in (KvCacheDataType.BASE, KvCacheDataType.FP8):
            cfg = self._make_xqa_config(
                kv_cache_dtype=kv_dtype_enum, need_rope_kv_cache=True
            )
            cache_dtype = self.cache_dtype(cfg.attn_configs)
            for bs in self._BATCH_SIZES:
                for q_len in self._Q_LENS:
                    prefix_len = self._SEQ_LEN - q_len
                    inputs = self._create_chunked_prefill_attention_inputs(
                        bs,
                        [prefix_len] * bs,
                        [q_len] * bs,
                        self._BLOCK_SIZE,
                        torch.bfloat16,
                    )
                    inputs.is_target_verify = True
                    inputs.cu_kv_seqlens_device = torch.arange(
                        0,
                        (bs + 1) * self._SEQ_LEN,
                        self._SEQ_LEN,
                        dtype=torch.int32,
                        device=self.device,
                    )
                    inputs.padding_offset = torch.zeros(
                        bs * q_len, dtype=torch.int32, device=self.device
                    )
                    if q_len > 1:
                        self.assertTrue(
                            XQASpecVerifyImpl.support(cfg.attn_configs, inputs)
                        )

                    kv_cache, _, _ = self._create_kv_cache(
                        self._calculate_total_blocks(
                            [self._SEQ_LEN] * bs, self._BLOCK_SIZE
                        ),
                        self._BLOCK_SIZE,
                        self._KV_HEAD_NUM,
                        self._HEAD_DIM,
                        dtype=cache_dtype,
                    )
                    kv_base_snapshot = kv_cache.kv_cache_base.clone()
                    kv_scale_snapshot = (
                        kv_cache.kv_scale_base.clone()
                        if kv_cache.kv_scale_base is not None
                        else None
                    )

                    impl = XQASpecVerifyImpl(
                        cfg.attn_configs, inputs, cfg.parallelism_config
                    )
                    qkv = torch.randn(
                        bs * q_len, qkv_cols, dtype=torch.bfloat16, device=self.device
                    )

                    def _run_spec():
                        kv_cache.kv_cache_base.copy_(kv_base_snapshot)
                        if kv_scale_snapshot is not None:
                            kv_cache.kv_scale_base.copy_(kv_scale_snapshot)
                        return impl.forward(qkv, kv_cache)

                    for nb in self._NB_SUB_SEQS:
                        label = f"spec kv={kv_dtype_enum} bs={bs} q={q_len} nb={nb}"
                        with self.subTest(case=label):
                            impl._nb_sub_seq = nb
                            self._assert_dirty_fill_parity(
                                _run_spec,
                                lambda: impl._output_buffer,
                                case_label=label,
                            )

            # Padded CUDA graph spec-verify batch (trailing 0 input/prefix rows clamped to q_len=5).
            pad_bs, active_bs, q_len = 4, 2, 5
            pad_prefix = [self._SEQ_LEN - q_len, self._SEQ_LEN - q_len, 0, 0]
            pad_input = [q_len, q_len, 0, 0]
            pad_inputs = self._create_chunked_prefill_attention_inputs(
                pad_bs,
                pad_prefix,
                pad_input,
                self._BLOCK_SIZE,
                torch.bfloat16,
            )
            pad_inputs.is_cuda_graph = True
            pad_inputs.is_target_verify = True
            pad_inputs.cu_kv_seqlens_device = torch.tensor(
                [
                    0,
                    self._SEQ_LEN,
                    2 * self._SEQ_LEN,
                    2 * self._SEQ_LEN,
                    2 * self._SEQ_LEN,
                ],
                dtype=torch.int32,
                device=self.device,
            )
            pad_inputs.padding_offset = torch.zeros(
                pad_bs * q_len, dtype=torch.int32, device=self.device
            )
            # Re-pad block table so all pad_bs rows have valid page ids (zeroed tail pages).
            pad_bt = self._create_kv_cache_block_ids(
                pad_bs, [self._SEQ_LEN, self._SEQ_LEN, q_len, q_len], self._BLOCK_SIZE
            )
            pad_inputs.kv_cache_block_id = pad_bt
            pad_inputs.kv_cache_block_id_device = pad_bt.to(self.device)
            pad_inputs.kv_cache_kernel_block_id = pad_bt
            pad_inputs.kv_cache_kernel_block_id_device = pad_bt.to(self.device)

            pad_kv, _, _ = self._create_kv_cache(
                self._calculate_total_blocks(
                    [self._SEQ_LEN, self._SEQ_LEN, q_len, q_len], self._BLOCK_SIZE
                ),
                self._BLOCK_SIZE,
                self._KV_HEAD_NUM,
                self._HEAD_DIM,
                dtype=cache_dtype,
            )
            pad_base_snap = pad_kv.kv_cache_base.clone()
            pad_scale_snap = (
                pad_kv.kv_scale_base.clone()
                if pad_kv.kv_scale_base is not None
                else None
            )
            pad_impl = XQASpecVerifyImpl(
                cfg.attn_configs, pad_inputs, cfg.parallelism_config
            )
            pad_impl._nb_sub_seq = 16
            pad_qkv = torch.randn(
                pad_bs * q_len, qkv_cols, dtype=torch.bfloat16, device=self.device
            )

            def _run_pad_spec():
                pad_kv.kv_cache_base.copy_(pad_base_snap)
                if pad_scale_snap is not None:
                    pad_kv.kv_scale_base.copy_(pad_scale_snap)
                return pad_impl.forward(pad_qkv, pad_kv).view(
                    pad_bs, q_len, self._HEAD_NUM * self._HEAD_DIM
                )

            self._assert_dirty_fill_parity(
                _run_pad_spec,
                lambda: pad_impl._output_buffer,
                case_label=f"spec_padded kv={kv_dtype_enum}",
                active_rows=active_bs,
            )


class TestXQAUnitSelection(unittest.TestCase):
    @staticmethod
    def _make_attn_configs(
        *,
        dtype: torch.dtype = torch.bfloat16,
        kv_cache_dtype: KvCacheDataType = KvCacheDataType.BASE,
        head_num: int = 6,
        kv_head_num: int = 1,
        head_dim: int = 256,
        is_causal: bool = True,
        rope_style: RopeStyle = RopeStyle.Base,
        tokens_per_block: int = 64,
    ) -> AttentionConfigs:
        cfg = AttentionConfigs()
        cfg.dtype = dtype
        cfg.kv_cache_dtype = kv_cache_dtype
        cfg.head_num = head_num
        cfg.kv_head_num = kv_head_num
        cfg.size_per_head = head_dim
        cfg.is_causal = is_causal
        cfg.q_scaling = 1.0
        cfg.softmax_extra_scale = 1.0
        cfg.use_mla = False
        cfg.sliding_window = 0
        cfg.use_logn_attn = False
        cfg.kernel_tokens_per_block = tokens_per_block
        cfg.rope_config.style = rope_style
        return cfg

    @staticmethod
    def _make_decode_inputs(
        batch_size: int,
        q_len: int = 1,
        is_cuda_graph: bool = False,
    ) -> SimpleNamespace:
        cu = torch.arange(batch_size + 1, dtype=torch.int32) * q_len
        return SimpleNamespace(
            is_prefill=False,
            is_cuda_graph=is_cuda_graph,
            decode_cu_seqlens=cu,
            sequence_lengths=torch.full((batch_size,), 512, dtype=torch.int32),
            input_lengths=torch.full((batch_size,), q_len, dtype=torch.int32),
        )

    def test_xqa_adaptive_splits_and_bs1_long_cap(self):
        self.assertEqual(xqa.SM90_XQA_BS1_LONG_MIN_BLOCKS, 94)

        with mock.patch.object(xqa, "get_sm", return_value=(9, 0)):
            # SM90 adaptive splits for short/medium context (< 94 blocks): 16 (bs<=4), 12 (5..7), 8 (bs>=8).
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 63), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 93), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 4, 1, 128), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 6, 1, 128), 12)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 8, 1, 128), 8)
            # TP2 (num_kv_heads=2): SM-bounded below cap.
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 4, 2, 128), 9)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 8, 2, 128), 4)
            # Respects max_blocks upper bound.
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 4), 4)

            # L>=6000 (94 blocks) activates cap=32 for bs=1; SM-bounded below 32 when num_kv_heads=4.
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 94), 32)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 125), 32)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 188), 32)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 4, 125), 19)
            # bs>=2 unaffected even with max_blocks >= 94.
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 2, 1, 125), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 4, 1, 125), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 8, 1, 125), 8)

        # Non-SM90 uses unbounded SM/block split computation.
        with mock.patch.object(xqa, "get_sm", return_value=(10, 0)):
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(132, 1, 1, 125), 125)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(132, 8, 1, 128), 16)

    def test_xqa_wrappers_wire_bs1_long_cap_and_skip_zero(self):
        cfg = self._make_attn_configs(head_num=6, kv_head_num=1, head_dim=256)
        cfg.need_rope_kv_cache = False
        mock_xqa_fn = mock.MagicMock(name="flashinfer_xqa")

        class _FakeCudaTensor:
            def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
                self.shape = shape
                self.dtype = dtype
                self.is_cuda = True
                self.device = torch.device("cpu")
                self._buf = torch.zeros(shape, dtype=dtype)

            def dim(self) -> int:
                return self._buf.dim()

            def size(self, dim: int) -> int:
                return self._buf.size(dim)

            def numel(self) -> int:
                return self._buf.numel()

            def __getitem__(self, item):
                return self._buf[item]

        kv_cache_5d = torch.zeros((200, 2, 1, 64, 256), dtype=torch.bfloat16)
        fake_kv_cache = SimpleNamespace(kv_cache_base=kv_cache_5d)

        with (
            mock.patch.object(xqa, "get_sm", return_value=(9, 0)),
            mock.patch.object(xqa, "get_num_device_sms", return_value=78),
            mock.patch.object(
                xqa, "get_xqa_workspace_buffer", return_value=torch.zeros(16)
            ),
            mock.patch.object(
                xqa, "get_xqa_semaphores_buffer", return_value=torch.zeros(16)
            ),
            mock.patch.object(
                xqa,
                "_load_xqa_fn",
                return_value=(mock_xqa_fn, {"nb_sub_seq_per_seq", "use_qgmma"}),
            ),
            mock.patch.object(xqa, "_init_decode_cg_params", None),
            mock.patch.object(
                xqa.torch.cuda, "get_device_capability", return_value=(9, 0)
            ),
        ):
            decode_inputs = self._make_decode_inputs(1, q_len=1, is_cuda_graph=False)
            decode_inputs.cu_seqlens_device = None
            decode_inputs.sequence_lengths = torch.tensor([3999], dtype=torch.int32)
            decode_inputs.kv_cache_kernel_block_id_device = torch.zeros(
                (1, 256), dtype=torch.int32
            )

            wrapper = xqa.XQAWrapper(cfg, decode_inputs)
            wrapper._batch_size = 1
            wrapper._q_len_per_req = 1
            wrapper._spec_mask = None
            out_buf = mock.MagicMock(wraps=torch.zeros((1, 1, 1, 6, 256)))
            wrapper._output_buffer = out_buf
            wrapper._seq_lens_4d = torch.tensor([[4000]], dtype=torch.uint32)
            q = torch.zeros((1, 6, 256), dtype=torch.bfloat16)

            params_4k = xqa.XQAParams(
                page_table=torch.zeros((1, 256), dtype=torch.int32),
                seq_lens=torch.tensor([3999], dtype=torch.int32),
                batch_size=1,
                max_seq_len=4000,
            )
            wrapper.forward(q, fake_kv_cache, params_4k)
            self.assertEqual(mock_xqa_fn.call_args.kwargs["nb_sub_seq_per_seq"], 16)
            out_buf.zero_.assert_not_called()

            params_6k = xqa.XQAParams(
                page_table=torch.zeros((1, 256), dtype=torch.int32),
                seq_lens=torch.tensor([5999], dtype=torch.int32),
                batch_size=1,
                max_seq_len=6000,
            )
            wrapper.forward(q, fake_kv_cache, params_6k)
            self.assertEqual(mock_xqa_fn.call_args.kwargs["nb_sub_seq_per_seq"], 32)
            out_buf.zero_.assert_not_called()

            wrapper.attn_inputs = SimpleNamespace(is_cuda_graph=True)
            wrapper.forward(q, fake_kv_cache, params_4k)
            self.assertEqual(mock_xqa_fn.call_args.kwargs["nb_sub_seq_per_seq"], 32)

            mock_rope_op = mock.MagicMock()
            mock_rope_op.prepare.return_value = SimpleNamespace(
                max_prefix_length=0, kv_cache_offset=None
            )
            mock_rope_op.forward.return_value = torch.zeros(
                (5, 6 * 256), dtype=torch.bfloat16
            )
            spec_cfg = self._make_attn_configs(
                head_num=6, kv_head_num=1, head_dim=256, rope_style=RopeStyle.No
            )
            spec_cfg.need_rope_kv_cache = False
            with (
                mock.patch.object(
                    xqa, "FusedRopeKVCachePrefillOpQOut", return_value=mock_rope_op
                ),
                mock.patch.object(
                    xqa.common, "create_write_cache_store_impl", return_value=None
                ),
                mock.patch.object(xqa.common, "apply_write_cache_store"),
            ):
                for pfx_len, pt_cols, cg, expected_nb in (
                    (3995, 256, False, 16),
                    (5995, 256, False, 32),
                    (3995, 256, True, 32),
                ):
                    spec_inputs = SimpleNamespace(
                        is_prefill=True,
                        is_target_verify=True,
                        is_cuda_graph=cg,
                        input_lengths=torch.tensor([5], dtype=torch.int32),
                        prefix_lengths=torch.tensor([pfx_len], dtype=torch.int32),
                        input_lengths_device=None,
                        prefix_lengths_device=None,
                        kv_cache_kernel_block_id_device=_FakeCudaTensor(
                            (1, pt_cols), torch.int32
                        ),
                    )
                    spec_inputs.kv_cache_kernel_block_id_device.is_cuda = False
                    spec_impl = xqa.XQASpecVerifyImpl(spec_cfg, spec_inputs)
                    self.assertEqual(spec_impl._nb_sub_seq, expected_nb)
                    spec_out_buf = mock.MagicMock(wraps=spec_impl._output_buffer)
                    spec_impl._output_buffer = spec_out_buf
                    spec_impl.forward(
                        torch.zeros((5, 8 * 256), dtype=torch.bfloat16),
                        fake_kv_cache,
                    )
                    self.assertEqual(
                        mock_xqa_fn.call_args.kwargs["nb_sub_seq_per_seq"], expected_nb
                    )
                    spec_out_buf.zero_.assert_not_called()

        # FlashInfer >= 0.7.5 omits nb_sub_seq_per_seq, use_qgmma, and sf_cache kwargs.
        mock_v075_xqa_fn = mock.MagicMock(name="flashinfer_xqa_v075")
        with (
            mock.patch.object(xqa, "get_sm", return_value=(9, 0)),
            mock.patch.object(xqa, "get_num_device_sms", return_value=78),
            mock.patch.object(
                xqa, "get_xqa_workspace_buffer", return_value=torch.zeros(16)
            ),
            mock.patch.object(
                xqa, "get_xqa_semaphores_buffer", return_value=torch.zeros(16)
            ),
            mock.patch.object(xqa, "_load_xqa_fn", return_value=(mock_v075_xqa_fn, set())),
            mock.patch.object(xqa, "_init_decode_cg_params", None),
            mock.patch.object(
                xqa.torch.cuda, "get_device_capability", return_value=(9, 0)
            ),
        ):
            v075_inputs = self._make_decode_inputs(1, q_len=1, is_cuda_graph=False)
            v075_inputs.cu_seqlens_device = None
            v075_inputs.sequence_lengths = torch.tensor([5999], dtype=torch.int32)
            v075_inputs.kv_cache_kernel_block_id_device = torch.zeros(
                (1, 256), dtype=torch.int32
            )
            wrapper = xqa.XQAWrapper(cfg, v075_inputs)
            wrapper._batch_size = 1
            wrapper._q_len_per_req = 1
            wrapper._spec_mask = None
            wrapper._output_buffer = torch.zeros((1, 1, 1, 6, 256), dtype=torch.bfloat16)
            wrapper._seq_lens_4d = torch.tensor([[6000]], dtype=torch.uint32)
            wrapper.forward(
                torch.zeros((1, 6, 256), dtype=torch.bfloat16),
                fake_kv_cache,
                xqa.XQAParams(
                    page_table=torch.zeros((1, 256), dtype=torch.int32),
                    seq_lens=torch.tensor([5999], dtype=torch.int32),
                    batch_size=1,
                    max_seq_len=6000,
                ),
            )
            for omitted_kwarg in (
                "nb_sub_seq_per_seq",
                "use_qgmma",
                "k_sf_cache",
                "v_sf_cache",
            ):
                self.assertNotIn(omitted_kwarg, mock_v075_xqa_fn.call_args.kwargs)

    def test_xqa_decode_impl_support(self):
        cfg = self._make_attn_configs(head_num=6, kv_head_num=1, head_dim=256)
        for sm in ((9, 0), (10, 0)):
            with (
                mock.patch.object(xqa, "is_sm12x", return_value=False),
                mock.patch.object(xqa, "get_sm", return_value=sm),
            ):
                self.assertTrue(
                    xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(1))
                )
                self.assertTrue(
                    xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(4))
                )
                self.assertTrue(
                    xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(8))
                )
                self.assertTrue(
                    xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(2, q_len=3))
                )

        with mock.patch.object(xqa, "is_sm12x", return_value=True):
            self.assertFalse(
                xqa.XQADecodeImpl.support(cfg, self._make_decode_inputs(1))
            )


if __name__ == "__main__":
    unittest.main()
