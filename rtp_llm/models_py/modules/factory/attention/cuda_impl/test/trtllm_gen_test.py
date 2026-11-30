import math
import os
import random
import sys
from types import SimpleNamespace
from typing import List, Optional
from unittest import SkipTest, TestCase, main
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_impl import trtllm_gen
from rtp_llm.models_py.modules.factory.attention.cuda_impl.test.atten_test_util import (
    attention_prefill_ref,
    gen_attention_inputs,
    write_kv_cache,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.trtllm_gen import (
    FlashInferTRTLLMDecodeImpl,
    FlashInferTRTLLMDecodeOp,
    FlashInferTRTLLMPrefillImpl,
    FlashInferTRTLLMPrefillOp,
    FlashInferTRTLLMSpecDecodeImpl,
    _compute_cg_grid,
    _prepare_cg_decode_kernel,
    _prepare_cg_prefill_kernel,
    _prepare_cg_spec_decode_kernel,
)
from rtp_llm.models_py.utils.arch import is_sm10x
from rtp_llm.test.utils.numeric_util import assert_close_with_mismatch_tolerance

device = torch.device("cuda")

from rtp_llm.ops import AttentionConfigs, KvCacheDataType, RopeConfig, RopeStyle
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOp,
    FusedRopeKVCachePrefillOpQOut,
    LayerKVCache,
    PyAttentionInputs,
    get_typemeta,
    rtp_llm_ops,
)


class FlashInferTRTLLMDecodeImplReplayTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        self.device = torch.device("cuda")

    def test_refreshes_and_rebinds_rope_buffer(self):
        host_lengths = torch.tensor([8], dtype=torch.int32).pin_memory()
        replay_inputs = PyAttentionInputs()
        replay_inputs.sequence_lengths = host_lengths
        replay_inputs.sequence_lengths_plus_1_device = torch.tensor(
            [9], dtype=torch.int32, device=self.device
        )
        replay_inputs.kv_cache_kernel_block_id_device = torch.zeros(
            (1, 1), dtype=torch.int32, device=self.device
        )

        class FakeKernel:
            def __init__(self):
                self.calls = 0

            def __getitem__(self, grid):
                def run(*args, **kwargs):
                    self.calls += 1

                return run

        class FakeRope:
            def __init__(self, device):
                self.calls = 0
                self.buffer = torch.empty(1, dtype=torch.int32, device=device)

            def refresh_sequence_lengths(self, inputs, *, forbid_reallocation=False):
                self.calls += 1
                assert forbid_reallocation
                self.buffer.copy_(inputs.sequence_lengths)
                return self.buffer

        fake_kernel = FakeKernel()
        fake_rope = FakeRope(self.device)
        impl = FlashInferTRTLLMDecodeImpl.__new__(FlashInferTRTLLMDecodeImpl)
        impl._cg = SimpleNamespace(
            grid=(1,),
            seq_lens=torch.empty(1, dtype=torch.int32, device=self.device),
            kv_cache_offset=torch.empty(1, dtype=torch.int32, device=self.device),
            N=1,
            M=1,
            total_bm=1,
            BLOCK_SIZE=1,
        )
        impl.need_rope_kv_cache = True
        impl.rope_kvcache_impl = fake_rope
        impl.rope_params = SimpleNamespace(
            sequence_lengths=torch.empty(1, dtype=torch.int32, device=self.device)
        )

        with patch.object(trtllm_gen, "_prepare_cg_decode_kernel", fake_kernel):
            impl.prepare_cuda_graph(replay_inputs)

        self.assertEqual(fake_kernel.calls, 1)
        self.assertEqual(fake_rope.calls, 1)
        self.assertIs(impl.rope_params.sequence_lengths, fake_rope.buffer)
        torch.testing.assert_close(fake_rope.buffer.cpu(), host_lengths)
        self.assertTrue(impl.requires_host_mirrors)

    def test_fuses_rope_seq_lens_when_device_buffer_present(self):
        # Simulate padded graph capacity N=4 with 2 live requests (lengths 8, 15 -> plus1 9, 16)
        # and 2 padded rows (plus1 = 1 -> clamped max(1 - 1, 0) = 0 for RoPE).
        replay_inputs = PyAttentionInputs()
        replay_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
        replay_inputs.sequence_lengths_plus_1_device = torch.tensor(
            [9, 16, 1, 1], dtype=torch.int32, device=self.device
        )
        replay_inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2], [3, 4], [0, 0], [0, 0]], dtype=torch.int32, device=self.device
        )

        class FusableRope:
            def __init__(self, device):
                self.calls = 0
                self._sequence_lengths_device = torch.full(
                    (4,), 99, dtype=torch.int32, device=device
                )

            def refresh_sequence_lengths(self, inputs, *, forbid_reallocation=False):
                self.calls += 1
                raise AssertionError(
                    "refresh_sequence_lengths should be bypassed when fused into _prepare_cg_decode_kernel"
                )

        rope_impl = FusableRope(self.device)
        impl = FlashInferTRTLLMDecodeImpl.__new__(FlashInferTRTLLMDecodeImpl)
        impl._cg = trtllm_gen._init_decode_cg_params(
            4,
            replay_inputs.kv_cache_kernel_block_id_device,
            torch.empty(4, dtype=torch.int32, device=self.device),
            torch.empty((4, 2, 2), dtype=torch.int32, device=self.device),
        )
        impl.need_rope_kv_cache = True
        impl.rope_kvcache_impl = rope_impl
        impl.rope_params = SimpleNamespace(
            sequence_lengths=torch.empty(4, dtype=torch.int32, device=self.device)
        )

        self.assertFalse(impl.requires_host_mirrors)
        impl.prepare_cuda_graph(replay_inputs)
        torch.cuda.synchronize()

        self.assertEqual(rope_impl.calls, 0)
        self.assertIs(impl.rope_params.sequence_lengths, rope_impl._sequence_lengths_device)
        torch.testing.assert_close(
            impl._cg.seq_lens.cpu(),
            torch.tensor([9, 16, 1, 1], dtype=torch.int32),
        )
        torch.testing.assert_close(
            rope_impl._sequence_lengths_device.cpu(),
            torch.tensor([8, 15, 0, 0], dtype=torch.int32),
        )
        expected_offset = torch.tensor(
            [
                [[2, 4], [3, 5]],
                [[6, 8], [7, 9]],
                [[0, 0], [1, 1]],
                [[0, 0], [1, 1]],
            ],
            dtype=torch.int32,
        )
        torch.testing.assert_close(impl._cg.kv_cache_offset.cpu(), expected_offset)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FlashInferPythonMHATest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        self.device = torch.device("cuda")
        set_seed(25536)
        self.num_pages = 1024
        self.page_size = 64
        self.head_dim = 128
        self.num_kv_heads = 8
        self.num_heads = 64

    def _init_kv_cache(self, dtype: torch.dtype = torch.float8_e4m3fn) -> LayerKVCache:
        k_cache = (
            torch.rand(
                self.num_pages,
                self.num_kv_heads,
                self.page_size,
                self.head_dim,
                dtype=torch.bfloat16,
                device="cuda:0",
            )
            * 2
            - 1
        ).to(dtype)
        v_cache = (
            torch.rand(
                self.num_pages,
                self.num_kv_heads,
                self.page_size,
                self.head_dim,
                dtype=torch.bfloat16,
                device="cuda:0",
            )
            * 2
            - 1
        ).to(dtype)
        kv_cache: LayerKVCache = LayerKVCache()
        kv_cache.kv_cache_base = torch.stack([k_cache, v_cache], dim=1)
        return kv_cache

    def _create_config(self, dtype) -> AttentionConfigs:
        """Create a standard AttentionConfigs config for testing."""
        config = AttentionConfigs()
        config.head_num = self.num_heads
        config.kv_head_num = self.num_kv_heads
        config.size_per_head = self.head_dim
        config.tokens_per_block = self.page_size
        config.kernel_tokens_per_block = self.page_size
        config.kv_cache_dtype = (
            KvCacheDataType.FP8
            if dtype is torch.float8_e4m3fn
            else KvCacheDataType.BASE
        )
        config.use_mla = False
        config.is_causal = True
        config.fuse_qkv_add_bias = True
        config.q_scaling = 1.0
        return config

    def _test_flashinfer_trtllm_base(
        self,
        dtype: torch.dtype,
        lengths: List[int],
        is_prefill: bool,
        use_prefill_op: bool,
    ):
        """Test FlashInferTRTLLM attention with reference comparison.

        Args:
            lengths: sequence lengths for each request.
            is_prefill: if True, treat lengths as input_lengths (prefill data);
                        if False, treat as sequence_lengths (decode data).
            use_prefill_op: if True, use FlashInferTRTLLMPrefillOp;
                            if False, use FlashInferTRTLLMDecodeOp.
        """
        if not is_sm10x():
            raise SkipTest("FlashInferTRTLLM requires SM_100 (compute capability 10.0)")

        config = self._create_config(dtype)
        q_size = self.head_dim * self.num_heads
        k_size = self.head_dim * self.num_kv_heads
        v_size = self.head_dim * self.num_kv_heads
        qkv_dim = self.head_dim * self.num_heads + 2 * self.num_kv_heads * self.head_dim
        num_tokens = sum(lengths)
        if is_prefill:
            attn_inputs = gen_attention_inputs(
                self.page_size, self.num_pages, input_lengths=lengths
            )
        else:
            attn_inputs = gen_attention_inputs(
                self.page_size, self.num_pages, sequence_lengths=lengths
            )

        qkv = (
            torch.rand([num_tokens, qkv_dim], dtype=torch.bfloat16, device=self.device)
            * 2
            - 1
        )
        q_ref = qkv[:, :q_size].reshape(num_tokens, self.num_heads, self.head_dim)
        k_ref = qkv[:, q_size : q_size + k_size].reshape(
            num_tokens, self.num_kv_heads, self.head_dim
        )
        v_ref = qkv[:, q_size + k_size : q_size + k_size + v_size].reshape(
            num_tokens, self.num_kv_heads, self.head_dim
        )

        kv_cache = self._init_kv_cache(dtype)
        kv_write_lengths = (
            attn_inputs.input_lengths if is_prefill else attn_inputs.sequence_lengths
        )
        write_kv_cache(
            k_ref, v_ref, kv_cache, kv_write_lengths, attn_inputs.kv_cache_block_id
        )

        out_ref = attention_prefill_ref(
            q_ref,
            k_ref,
            v_ref,
            attn_inputs.sequence_lengths,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            causal=True,
        )

        if use_prefill_op:
            op = FlashInferTRTLLMPrefillOp(config)
            input_params = op.prepare(attn_inputs)
            out_trtllm = op.forward(q_ref, kv_cache, input_params)

            out_trtllm_f32 = out_trtllm.reshape(
                num_tokens, self.num_heads, self.head_dim
            ).float()
            out_ref_f32 = out_ref.float()
            allowed_mismatch_rate = 1e-5
        else:
            last_token_idx = attn_inputs.cu_seqlens_device[1:] - 1
            if is_prefill:
                q_len_per_req = 6
                attn_inputs.prefix_lengths = attn_inputs.input_lengths - q_len_per_req
                attn_inputs.input_lengths = (
                    torch.ones_like(
                        attn_inputs.input_lengths, dtype=attn_inputs.input_lengths.dtype
                    )
                    * q_len_per_req
                )
                last_token_idx = last_token_idx.unsqueeze(-1).repeat(
                    1, q_len_per_req
                ) - torch.arange(q_len_per_req).flip([0]).view(1, q_len_per_req)
                last_token_idx = last_token_idx.reshape(-1)
            out_ref = out_ref[last_token_idx]
            op = FlashInferTRTLLMDecodeOp(config)
            q = q_ref[last_token_idx]
            attn_inputs.sequence_lengths -= 1
            input_params = op.prepare(attn_inputs)
            out_trtllm = op.forward(q, kv_cache, input_params)

            out_trtllm_f32 = out_trtllm.reshape(
                -1, self.num_heads, self.head_dim
            ).float()
            out_ref_f32 = out_ref.float()
            allowed_mismatch_rate = 1e-3
        assert_close_with_mismatch_tolerance(
            out_trtllm_f32,
            out_ref_f32,
            atol=0.04,
            rtol=0.04,
            max_mismatched_elements=int(allowed_mismatch_rate * out_ref_f32.numel()),
        )

    def test_flashinfer_trtllm_prefill_op_bf16(self):
        self._test_flashinfer_trtllm_base(
            torch.bfloat16, [2, 129, 255, 63], is_prefill=True, use_prefill_op=True
        )

    def test_flashinfer_trtllm_prefill_op_fp8(self):
        self._test_flashinfer_trtllm_base(
            torch.float8_e4m3fn, [2, 129, 255, 63], is_prefill=True, use_prefill_op=True
        )

    def test_flashinfer_trtllm_spec_op_bf16(self):
        self._test_flashinfer_trtllm_base(
            torch.bfloat16, [11, 129, 255, 63], is_prefill=True, use_prefill_op=False
        )

    def test_flashinfer_trtllm_spec_op_fp8(self):
        self._test_flashinfer_trtllm_base(
            torch.float8_e4m3fn,
            [11, 129, 255, 63],
            is_prefill=True,
            use_prefill_op=False,
        )

    def test_flashinfer_trtllm_decode_op_bf16(self):
        self._test_flashinfer_trtllm_base(
            torch.bfloat16, [2, 129, 255, 63], is_prefill=False, use_prefill_op=False
        )

    def test_flashinfer_trtllm_decode_op_fp8(self):
        self._test_flashinfer_trtllm_base(
            torch.float8_e4m3fn,
            [11, 129, 255, 63],
            is_prefill=False,
            use_prefill_op=False,
        )

    def test_shared_workspace_buffer_per_device(self):
        """Verify live Decode/Prefill ops share one 512 MiB workspace per CUDA device."""
        config = self._create_config(torch.float8_e4m3fn)
        decode_ops = [FlashInferTRTLLMDecodeOp(config) for _ in range(4)]
        prefill_ops = [FlashInferTRTLLMPrefillOp(config) for _ in range(4)]
        ptrs = {op.workspace_buffer.data_ptr() for op in (*decode_ops, *prefill_ops)}
        self.assertEqual(len(ptrs), 1)
        expected_ptr = next(iter(ptrs))
        self.assertEqual(
            decode_ops[0].workspace_buffer.numel(),
            trtllm_gen.DEFAULT_TRT_WORKSPACE_SIZE_MB * 1024 * 1024,
        )
        del decode_ops, prefill_ops
        next_op = FlashInferTRTLLMDecodeOp(config)
        self.assertEqual(next_op.workspace_buffer.data_ptr(), expected_ptr)


class PrepareCudaGraphKernelTest(TestCase):
    """Tests for the _prepare_cg_*_kernel Triton kernels."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        self.device = torch.device("cuda")
        set_seed(42)

    def _run_kernel(
        self,
        src1,
        src2,
        seq_lens_out,
        cu_kv_seqlens_out,
        block_id,
        kv_offset_out,
        page_size,
        N,
        M,
        mode,
    ):
        grid, _, _, total_bm, BLOCK_SIZE = _compute_cg_grid(N, M)
        if mode == 0:
            _prepare_cg_decode_kernel[grid](
                src1,
                seq_lens_out,
                block_id,
                kv_offset_out,
                N,
                M,
                total_bm,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        elif mode == 1:
            _prepare_cg_spec_decode_kernel[grid](
                src1,
                src2,
                seq_lens_out,
                block_id,
                kv_offset_out,
                N,
                M,
                total_bm,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            _prepare_cg_prefill_kernel[grid](
                src1,
                src2,
                seq_lens_out,
                cu_kv_seqlens_out,
                block_id,
                kv_offset_out,
                page_size,
                N,
                M,
                total_bm,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        torch.cuda.synchronize()

    def _make_block_id(self, N, M):
        return torch.randint(0, 512, (N, M), dtype=torch.int32, device=self.device)

    def _reference_kv_offset(self, block_id):
        """Reference: block_id[B,M] -> kv_offset[B,2,M] with K=id*2, V=id*2+1."""
        B, M = block_id.shape
        kv_offset = torch.zeros(B, 2, M, dtype=torch.int32, device=self.device)
        for b in range(B):
            for m in range(M):
                bid = block_id[b, m].item()
                kv_offset[b, 0, m] = bid * 2
                kv_offset[b, 1, m] = bid * 2 + 1
        return kv_offset

    # -- decode: seq_lens = copy(src1) --

    def test_mode0_base(self):
        N, M = 4, 8
        src1 = torch.tensor([10, 20, 30, 40], dtype=torch.int32, device=self.device)
        src2 = torch.zeros(N, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            src1, src2, seq_lens_out, cu_kv, block_id, kv_offset, 0, N, M, mode=0
        )
        expected_kv = self._reference_kv_offset(block_id)
        torch.testing.assert_close(kv_offset, expected_kv)
        torch.testing.assert_close(seq_lens_out, src1)

    def test_mode0_large_batch(self):
        N, M = 128, 16
        src1 = torch.randint(1, 1000, (N,), dtype=torch.int32, device=self.device)
        src2 = torch.zeros(N, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            src1, src2, seq_lens_out, cu_kv, block_id, kv_offset, 0, N, M, mode=0
        )

        torch.testing.assert_close(seq_lens_out, src1)
        torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))

    # -- spec-decode prefill: seq_lens = prefix + q_len --

    def test_mode1_base(self):
        N, M = 4, 8
        prefix = torch.tensor(
            [100, 200, 300, 400], dtype=torch.int32, device=self.device
        )
        q_len_tensor = torch.full((N,), 5, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            prefix,
            q_len_tensor,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            0,
            N,
            M,
            mode=1,
        )

        expected = prefix + 5
        torch.testing.assert_close(seq_lens_out, expected)
        torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))

    def test_mode1_large_batch(self):
        N, M = 64, 32
        prefix = torch.randint(50, 500, (N,), dtype=torch.int32, device=self.device)
        q_len_tensor = torch.full((N,), 7, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            prefix,
            q_len_tensor,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            0,
            N,
            M,
            mode=1,
        )

        torch.testing.assert_close(seq_lens_out, prefix + 7)
        torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))

    def test_mode1_padding_rows_stay_zero(self):
        N, M = 4, 8
        prefix = torch.tensor([100, 200, 0, 0], dtype=torch.int32, device=self.device)
        q_len_tensor = torch.tensor([5, 5, 0, 0], dtype=torch.int32, device=self.device)
        seq_lens_out = torch.full((N,), -1, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            prefix,
            q_len_tensor,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            0,
            N,
            M,
            mode=1,
        )

        torch.testing.assert_close(
            seq_lens_out,
            torch.tensor([105, 205, 0, 0], dtype=torch.int32, device=self.device),
        )

    # -- prefill: seq_lens = input + prefix, cu_kv_seqlens --

    def test_mode2_base(self):
        N, M = 4, 8
        page_size = 64
        input_lens = torch.tensor(
            [10, 20, 30, 40], dtype=torch.int32, device=self.device
        )
        prefix_lens = torch.tensor(
            [5, 15, 25, 35], dtype=torch.int32, device=self.device
        )
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            input_lens,
            prefix_lens,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            page_size,
            N,
            M,
            mode=2,
        )

        expected_seq = input_lens + prefix_lens
        torch.testing.assert_close(seq_lens_out, expected_seq)
        torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))
        total_seq = (input_lens + prefix_lens).cpu()
        pages_per_seq = (total_seq + page_size - 1) // page_size
        expected_cu = torch.zeros(N + 1, dtype=torch.int32)
        expected_cu[1:] = torch.cumsum(pages_per_seq, dim=0)
        torch.testing.assert_close(cu_kv.cpu(), expected_cu)

    def test_mode2_large_batch(self):
        N, M = 128, 32
        page_size = 128
        input_lens = torch.randint(1, 500, (N,), dtype=torch.int32, device=self.device)
        prefix_lens = torch.randint(0, 200, (N,), dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            input_lens,
            prefix_lens,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            page_size,
            N,
            M,
            mode=2,
        )

        expected_seq = input_lens + prefix_lens
        torch.testing.assert_close(seq_lens_out, expected_seq)

        total_cpu = expected_seq.cpu()
        pages = (total_cpu + page_size - 1) // page_size
        expected_cu = torch.zeros(N + 1, dtype=torch.int32)
        expected_cu[1:] = torch.cumsum(pages, dim=0)
        torch.testing.assert_close(cu_kv.cpu(), expected_cu)
        torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))

    # -- Edge cases --

    def test_single_batch(self):
        """Single-element batch for all modes."""
        M = 4
        for mode in [0, 1, 2]:
            src1 = torch.tensor([42], dtype=torch.int32, device=self.device)
            src2 = torch.tensor([10], dtype=torch.int32, device=self.device)
            seq_lens_out = torch.zeros(1, dtype=torch.int32, device=self.device)
            cu_kv = torch.zeros(2, dtype=torch.int32, device=self.device)
            block_id = self._make_block_id(1, M)
            kv_offset = torch.zeros(1, 2, M, dtype=torch.int32, device=self.device)
            page_size = 64 if mode == 2 else 0

            self._run_kernel(
                src1,
                src2,
                seq_lens_out,
                cu_kv,
                block_id,
                kv_offset,
                page_size,
                1,
                M,
                mode=mode,
            )

            if mode == 0:
                self.assertEqual(seq_lens_out.item(), 42)
            elif mode == 1:
                self.assertEqual(seq_lens_out.item(), 42 + 10)
            else:
                self.assertEqual(seq_lens_out.item(), 42 + 10)
                expected_pages = (52 + 64 - 1) // 64
                self.assertEqual(cu_kv[0].item(), 0)
                self.assertEqual(cu_kv[1].item(), expected_pages)

            torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))

    def test_mode2_page_boundary(self):
        """Sequences exactly on page boundaries."""
        N, M = 3, 4
        page_size = 64
        input_lens = torch.tensor([64, 128, 192], dtype=torch.int32, device=self.device)
        prefix_lens = torch.zeros(N, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            input_lens,
            prefix_lens,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            page_size,
            N,
            M,
            mode=2,
        )

        torch.testing.assert_close(seq_lens_out, input_lens)
        # Exact page boundaries: 1, 2, 3 pages
        expected_cu = torch.tensor([0, 1, 3, 6], dtype=torch.int32)
        torch.testing.assert_close(cu_kv.cpu(), expected_cu)

    def test_mode2_one_over_page_boundary(self):
        """Sequences one token over page boundaries need an extra page."""
        N, M = 3, 8
        page_size = 64
        input_lens = torch.tensor([65, 129, 193], dtype=torch.int32, device=self.device)
        prefix_lens = torch.zeros(N, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            input_lens,
            prefix_lens,
            seq_lens_out,
            cu_kv,
            block_id,
            kv_offset,
            page_size,
            N,
            M,
            mode=2,
        )

        # 65 -> 2 pages, 129 -> 3 pages, 193 -> 4 pages
        expected_cu = torch.tensor([0, 2, 5, 9], dtype=torch.int32)
        torch.testing.assert_close(cu_kv.cpu(), expected_cu)

    def test_large_M_multi_block(self):
        """total_bm exceeds BLOCK_SIZE, exercising multi-block grid."""
        N, M = 8, 256
        src1 = torch.randint(1, 100, (N,), dtype=torch.int32, device=self.device)
        src2 = torch.zeros(N, dtype=torch.int32, device=self.device)
        seq_lens_out = torch.zeros(N, dtype=torch.int32, device=self.device)
        cu_kv = torch.zeros(N + 1, dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        kv_offset = torch.zeros(N, 2, M, dtype=torch.int32, device=self.device)

        self._run_kernel(
            src1, src2, seq_lens_out, cu_kv, block_id, kv_offset, 0, N, M, mode=0
        )

        torch.testing.assert_close(seq_lens_out, src1)
        torch.testing.assert_close(kv_offset, self._reference_kv_offset(block_id))

    def test_prefill_impl_routes_short_ragged_cuda_graph_to_spec_prepare(self):
        N, M = 4, 4
        prefix_dev = torch.tensor([10, 20, 0, 0], dtype=torch.int32, device=self.device)
        input_dev = torch.tensor([5, 2, 0, 0], dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        replay_inputs = SimpleNamespace(
            prefix_lengths_device=prefix_dev,
            input_lengths_device=input_dev,
            kv_cache_kernel_block_id_device=block_id,
        )

        impl = trtllm_gen.FlashInferTRTLLMPrefillImpl.__new__(
            trtllm_gen.FlashInferTRTLLMPrefillImpl
        )
        cu_kv_sentinel = torch.full((N + 1,), -7, dtype=torch.int32, device=self.device)
        impl._cg = trtllm_gen._init_prefill_cg_params(
            N,
            block_id,
            torch.zeros(N, dtype=torch.int32, device=self.device),
            cu_kv_sentinel,
            torch.zeros((N, 2, M), dtype=torch.int32, device=self.device),
            64,
        )
        impl.fmha_params = trtllm_gen.FlashInferTRTLLMParams(batch_size=N, max_q_len=5)
        impl.prepare_cuda_graph(replay_inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            impl._cg.seq_lens.cpu(), torch.tensor([15, 22, 0, 0], dtype=torch.int32)
        )
        self.assertTrue(torch.equal(impl._cg.cu_kv_seqlens.cpu(), cu_kv_sentinel.cpu()))

    def test_prefill_impl_routes_q11_cuda_graph_to_spec_prepare_and_forgen(self):
        import flashinfer

        N, M = 4, 4
        prefix_dev = torch.tensor([100, 200, 0, 0], dtype=torch.int32, device=self.device)
        input_dev = torch.tensor([11, 11, 0, 0], dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        replay_inputs = SimpleNamespace(
            prefix_lengths_device=prefix_dev,
            input_lengths_device=input_dev,
            kv_cache_kernel_block_id_device=block_id,
        )

        impl = trtllm_gen.FlashInferTRTLLMPrefillImpl.__new__(
            trtllm_gen.FlashInferTRTLLMPrefillImpl
        )
        cu_kv_sentinel = torch.full((N + 1,), -7, dtype=torch.int32, device=self.device)
        impl._cg = trtllm_gen._init_prefill_cg_params(
            N,
            block_id,
            torch.zeros(N, dtype=torch.int32, device=self.device),
            cu_kv_sentinel.clone(),
            torch.zeros((N, 2, M), dtype=torch.int32, device=self.device),
            64,
        )
        class _KernelSpy:
            def __init__(self, target):
                self.target = target
                self.calls = 0

            def __getitem__(self, grid):
                self.calls += 1
                return self.target[grid]

        for q_len in (11, 15):
            input_dev.copy_(
                torch.tensor([q_len, q_len, 0, 0], dtype=torch.int32, device=self.device)
            )
            impl._cg.cu_kv_seqlens.copy_(cu_kv_sentinel)
            impl.fmha_params = trtllm_gen.FlashInferTRTLLMParams(
                batch_size=N, max_q_len=q_len
            )
            spy_spec_cg = _KernelSpy(trtllm_gen._prepare_cg_spec_decode_kernel)
            spy_prefill_cg = _KernelSpy(trtllm_gen._prepare_cg_prefill_kernel)
            with patch.object(
                trtllm_gen, "_prepare_cg_spec_decode_kernel", spy_spec_cg
            ), patch.object(
                trtllm_gen, "_prepare_cg_prefill_kernel", spy_prefill_cg
            ):
                impl.prepare_cuda_graph(replay_inputs)
            torch.cuda.synchronize()
            self.assertEqual(spy_spec_cg.calls, 1)
            self.assertEqual(spy_prefill_cg.calls, 0)
            torch.testing.assert_close(
                impl._cg.seq_lens.cpu(),
                torch.tensor([100 + q_len, 200 + q_len, 0, 0], dtype=torch.int32),
            )
            self.assertTrue(
                torch.equal(impl._cg.cu_kv_seqlens.cpu(), cu_kv_sentinel.cpu())
            )

        # Boundary q_len=16 must route to _prepare_cg_prefill_kernel.
        input_dev.copy_(torch.tensor([16, 16, 0, 0], dtype=torch.int32, device=self.device))
        impl.fmha_params = trtllm_gen.FlashInferTRTLLMParams(batch_size=N, max_q_len=16)
        spy_spec_cg = _KernelSpy(trtllm_gen._prepare_cg_spec_decode_kernel)
        spy_prefill_cg = _KernelSpy(trtllm_gen._prepare_cg_prefill_kernel)
        with patch.object(
            trtllm_gen, "_prepare_cg_spec_decode_kernel", spy_spec_cg
        ), patch.object(
            trtllm_gen, "_prepare_cg_prefill_kernel", spy_prefill_cg
        ):
            impl.prepare_cuda_graph(replay_inputs)
        torch.cuda.synchronize()
        self.assertEqual(spy_spec_cg.calls, 0)
        self.assertEqual(spy_prefill_cg.calls, 1)
        self.assertFalse(
            torch.equal(impl._cg.cu_kv_seqlens.cpu(), cu_kv_sentinel.cpu())
        )

        # Verify FlashInferTRTLLMPrefillOp.forward dispatches q=11, 15 (even in CUDA graph) to ForGen.
        config = AttentionConfigs()
        config.head_num = 24
        config.kv_head_num = 4
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.kv_cache_dtype = KvCacheDataType.FP8
        config.is_causal = True
        config.q_scaling = 1.0
        with patch.object(
            trtllm_gen, "get_trt_workspace_buffer", return_value=torch.empty(0)
        ):
            op = FlashInferTRTLLMPrefillOp(config)
        kv_cache = LayerKVCache()
        kv_cache.kv_cache_base = torch.zeros(
            (4, 2, 4, 64, 256), dtype=torch.float8_e4m3fn, device=self.device
        )
        for q_len, expect_forgen in ((11, True), (15, True), (16, False)):
            q = torch.zeros(
                (2 * q_len, 24, 256), dtype=torch.bfloat16, device=self.device
            )
            params = trtllm_gen.FlashInferTRTLLMParams(
                batch_size=2,
                max_q_len=q_len,
                max_kv_len=128,
                seq_lens=torch.tensor([128, 128], dtype=torch.int32, device=self.device),
                block_tables=torch.zeros((2, 2), dtype=torch.int32, device=self.device),
                cu_seqlens=torch.tensor(
                    [0, q_len, 2 * q_len], dtype=torch.int32, device=self.device
                ),
                cu_kv_seqlens=torch.tensor(
                    [0, 2, 4], dtype=torch.int32, device=self.device
                ),
                is_cuda_graph=True,
            )
            with patch.object(
                flashinfer.decode,
                "trtllm_batch_decode_with_kv_cache",
                return_value=torch.zeros(
                    (2 * q_len, 24, 256), dtype=torch.bfloat16, device=self.device
                ),
            ) as mock_decode, patch.object(
                flashinfer.prefill,
                "trtllm_batch_context_with_kv_cache",
                return_value=torch.zeros(
                    (2 * q_len, 24, 256), dtype=torch.bfloat16, device=self.device
                ),
            ) as mock_ctx:
                op.forward(q, kv_cache, params, out_dtype=torch.bfloat16)
            self.assertEqual(mock_decode.call_count, 1 if expect_forgen else 0)
            self.assertEqual(mock_ctx.call_count, 0 if expect_forgen else 1)


class FlashInferTRTLLMRaggedShortPrefillTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        if not is_sm10x():
            raise SkipTest("FlashInferTRTLLM requires SM10x Blackwell")
        self.device = torch.device("cuda")
        set_seed(2026)

    def test_ragged_short_prefill_uses_decode_kernel_and_matches_context(self):
        import flashinfer

        config = AttentionConfigs()
        config.head_num = 16
        config.kv_head_num = 2
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.kv_cache_dtype = KvCacheDataType.FP8
        config.use_mla = False
        config.is_causal = True
        config.q_scaling = 1.0

        num_pages = 512
        kv_cache = LayerKVCache()
        kv_cache.kv_cache_base = (
            torch.rand(
                num_pages,
                2,
                config.kv_head_num,
                config.kernel_tokens_per_block,
                config.size_per_head,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 2
            - 1
        ).to(torch.float8_e4m3fn)

        op = FlashInferTRTLLMPrefillOp(config)
        attn_inputs = gen_attention_inputs(
            config.kernel_tokens_per_block,
            num_pages,
            input_lengths=[5, 2, 1, 4],
        )
        params = op.prepare(attn_inputs)
        q = (
            torch.rand(
                sum([5, 2, 1, 4]),
                config.head_num,
                config.size_per_head,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 2
            - 1
        )
        with patch.object(
            flashinfer.decode,
            "trtllm_batch_decode_with_kv_cache",
            wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache,
        ) as spy_decode:
            out_short = op.forward(q, kv_cache, params)
            self.assertEqual(spy_decode.call_count, 1)

        out_ctx = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q.to(torch.float8_e4m3fn),
            kv_cache=kv_cache.kv_cache_base.view(
                num_pages,
                2,
                config.kv_head_num,
                config.kernel_tokens_per_block,
                config.size_per_head,
            ),
            workspace_buffer=op.workspace_buffer,
            block_tables=params.block_tables,
            seq_lens=params.seq_lens,
            max_q_len=params.max_q_len,
            max_kv_len=params.max_kv_len,
            bmm1_scale=op.scaling,
            bmm2_scale=1.0,
            batch_size=params.batch_size,
            cum_seq_lens_q=params.cu_seqlens,
            cum_seq_lens_kv=params.cu_kv_seqlens,
            window_left=-1,
            sinks=None,
            out_dtype=torch.bfloat16,
        ).view(-1, config.head_num * config.size_per_head)
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out_short).all())
        torch.testing.assert_close(out_short, out_ctx, atol=0.04, rtol=0.04)


class FlashInferTRTLLMDraftPrefillRoutingTest(TestCase):
    def test_spec_decode_op_rejects_non_verify_prefill_cuda_graph(self):
        config = AttentionConfigs()
        config.head_num = 24
        config.kv_head_num = 4
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.is_causal = True
        config.q_scaling = 1.0

        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ), patch.object(
            trtllm_gen, "get_trt_workspace_buffer", return_value=torch.empty(0)
        ):
            decode_op = FlashInferTRTLLMDecodeOp(config)
            prefill_op = FlashInferTRTLLMPrefillOp(config)

            attn_inputs = SimpleNamespace(
                is_prefill=True,
                is_cuda_graph=True,
                is_target_verify=False,
                input_lengths=torch.tensor([5, 5, 5, 5], dtype=torch.int32),
                kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
            )
            self.assertFalse(decode_op.support(attn_inputs))
            self.assertTrue(prefill_op.support(attn_inputs))

            attn_inputs.is_target_verify = True
            self.assertTrue(decode_op.support(attn_inputs))

            attn_inputs.is_cuda_graph = False
            attn_inputs.is_target_verify = False
            self.assertTrue(decode_op.support(attn_inputs))

    def test_qwen3_next_mtp_uses_request_lanes(self):
        from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel

        self.assertTrue(Qwen3NextMTPModel.cuda_graph_draft_prefill_uses_request_lanes(None))

    def test_draft_prefill_cg_fixed_width_and_compact_parity(self):
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        if not is_sm10x():
            raise SkipTest("FlashInferTRTLLM requires SM10x Blackwell")

        dev = torch.device("cuda")
        set_seed(123)
        config = AttentionConfigs()
        config.head_num = 24
        config.kv_head_num = 4
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.kv_cache_dtype = KvCacheDataType.FP8
        config.use_mla = False
        config.need_rope_kv_cache = False
        config.is_causal = True
        config.q_scaling = 1.0

        num_pages = 300
        kv_cache = LayerKVCache()
        kv_cache.kv_cache_base = (
            torch.randn(
                num_pages,
                2,
                config.kv_head_num,
                config.kernel_tokens_per_block,
                config.size_per_head,
                dtype=torch.bfloat16,
                device=dev,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)

        for batch_size in (1, 4):
            from rtp_llm.ops.compute_ops import get_typemeta

            q_len = 5
            max_kv = 4096
            max_blocks = max_kv // config.kernel_tokens_per_block + 1
            cap_inputs = PyAttentionInputs()
            cap_inputs.is_prefill = True
            cap_inputs.is_target_verify = False
            cap_inputs.is_cuda_graph = True
            cap_inputs.dtype = get_typemeta(torch.empty(0, dtype=torch.bfloat16))
            cap_inputs.input_lengths = torch.full(
                (batch_size,), q_len, dtype=torch.int32
            ).pin_memory()
            cap_inputs.prefix_lengths = torch.full(
                (batch_size,), max_kv - q_len, dtype=torch.int32
            ).pin_memory()
            cap_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
            cap_inputs.cu_seqlens_device = torch.arange(
                0, (batch_size + 1) * q_len, q_len, dtype=torch.int32, device=dev
            )
            cap_inputs.cu_kv_seqlens_device = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=dev
            )
            cap_inputs.kv_cache_kernel_block_id_device = torch.randint(
                0, num_pages, (batch_size, max_blocks), dtype=torch.int32, device=dev
            )
            cap_inputs.context_total_kv_length = batch_size * max_kv

            input_dev = torch.full((batch_size,), q_len, dtype=torch.int32, device=dev)
            prefix_dev = torch.full(
                (batch_size,), max_kv - q_len, dtype=torch.int32, device=dev
            )
            replay_inputs = SimpleNamespace(
                input_lengths_device=input_dev,
                prefix_lengths_device=prefix_dev,
                kv_cache_kernel_block_id_device=cap_inputs.kv_cache_kernel_block_id_device,
            )

            impl = trtllm_gen.FlashInferTRTLLMPrefillImpl(config, cap_inputs)
            q_buf = torch.randn(
                batch_size * q_len,
                config.head_num * config.size_per_head,
                dtype=torch.bfloat16,
                device=dev,
            )
            for _ in range(2):
                impl.prepare_cuda_graph(replay_inputs)
                impl.forward(q_buf, kv_cache, 0)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_out = impl.forward(q_buf, kv_cache, 0)

            for kv_len in (64, 4096):
                prefix = kv_len - q_len
                cap_inputs.input_lengths.fill_(q_len)
                cap_inputs.prefix_lengths.fill_(prefix)
                input_dev.fill_(q_len)
                prefix_dev.fill_(prefix)
                cap_inputs.cu_seqlens_device.copy_(
                    torch.arange(0, (batch_size + 1) * q_len, q_len, dtype=torch.int32)
                )
                q_buf.copy_(torch.randn_like(q_buf) * 0.5)
                impl.prepare_cuda_graph(replay_inputs)
                graph.replay()
                torch.cuda.synchronize()

                # Compare against FlashInferTRTLLMSpecDecodeImpl (Target Verify kernel)
                verify_inputs = PyAttentionInputs()
                verify_inputs.is_prefill = True
                verify_inputs.is_target_verify = True
                verify_inputs.dtype = cap_inputs.dtype
                verify_inputs.input_lengths = cap_inputs.input_lengths
                verify_inputs.prefix_lengths = cap_inputs.prefix_lengths
                verify_inputs.sequence_lengths = cap_inputs.sequence_lengths
                verify_inputs.kv_cache_kernel_block_id_device = (
                    cap_inputs.kv_cache_kernel_block_id_device
                )
                verify_op = FlashInferTRTLLMDecodeOp(config)
                verify_out = verify_op.forward(
                    q_buf, kv_cache, verify_op.prepare(verify_inputs)
                )
                torch.cuda.synchronize()
                max_diff = (cg_out - verify_out).abs().max().item()
                self.assertLess(max_diff, 5e-3)

            if batch_size == 4:
                ragged_q = torch.tensor([1, 3, 2, 5], dtype=torch.int32).pin_memory()
                prefixes = torch.tensor([63, 127, 511, 1023], dtype=torch.int32).pin_memory()
                cu_q = torch.zeros(batch_size + 1, dtype=torch.int32)
                cu_q[1:] = torch.cumsum(ragged_q, 0)
                total_live = int(cu_q[-1].item())
                cap_inputs.input_lengths.copy_(ragged_q)
                cap_inputs.prefix_lengths.copy_(prefixes)
                input_dev.copy_(ragged_q)
                prefix_dev.copy_(prefixes)
                cap_inputs.cu_seqlens_device.copy_(cu_q)
                q_buf[:total_live].copy_(
                    torch.randn(
                        (total_live, q_buf.shape[1]), dtype=torch.bfloat16, device=dev
                    )
                    * 0.5
                )
                q_buf[total_live:].zero_()
                impl.prepare_cuda_graph(replay_inputs)
                graph.replay()
                torch.cuda.synchronize()

                eager_inputs = PyAttentionInputs()
                eager_inputs.is_prefill = True
                eager_inputs.dtype = cap_inputs.dtype
                eager_inputs.input_lengths = ragged_q
                eager_inputs.prefix_lengths = prefixes
                eager_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
                eager_inputs.cu_seqlens_device = cu_q.to(dev)
                eager_inputs.cu_kv_seqlens_device = torch.zeros(
                    batch_size + 1, dtype=torch.int32, device=dev
                )
                eager_inputs.kv_cache_kernel_block_id_device = (
                    cap_inputs.kv_cache_kernel_block_id_device
                )
                eager_op = FlashInferTRTLLMPrefillOp(config)
                eager_out = eager_op.forward(
                    q_buf[:total_live], kv_cache, eager_op.prepare(eager_inputs)
                )
                torch.cuda.synchronize()
                self.assertLess((cg_out[:total_live] - eager_out).abs().max().item(), 5e-3)


class FusedRopeFp8KvCacheTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        if not is_sm10x():
            raise SkipTest("FlashInferTRTLLM requires SM10x Blackwell")
        self.device = torch.device("cuda")
        set_seed(2026)

    @staticmethod
    def _make_qwen35_attn_config(
        dtype: torch.dtype = torch.bfloat16,
        style: RopeStyle = RopeStyle.Mrope,
        max_seq_len: int = 8192,
    ) -> AttentionConfigs:
        config = AttentionConfigs()
        config.head_num = 24
        config.kv_head_num = 4
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.kv_cache_dtype = KvCacheDataType.FP8
        config.dtype = dtype
        config.use_mla = False
        config.is_causal = True
        config.q_scaling = 1.0
        config.need_rope_kv_cache = True
        config.max_seq_len = max_seq_len
        rope = RopeConfig()
        rope.style = style
        rope.dim = 64
        rope.base = 10000000
        rope.scale = 1.0
        rope.is_neox_style = True
        if style == RopeStyle.Mrope:
            rope.mrope_dim1 = 11
            rope.mrope_dim2 = 11
            rope.mrope_dim3 = 10
            rope.mrope_interleaved = True
            rope.index_factor = 3
        elif style == RopeStyle.Yarn:
            rope.scale = 2.0
            rope.max_pos = 4096
            rope.factor1 = 32.0
            rope.factor2 = 1.0
            rope.mscale = 1.0
            rope.extrapolation_factor = 1.0
        config.rope_config = rope
        return config

    def test_fused_rope_fp8_kvcache_matches_reference_decode_verify_prefill(self):
        mode_specs = {
            "decode_mrope": (
                4096,
                RopeStyle.Mrope,
                [1, 1, 1],
                [7, 130, 511],
                [],
                False,
                1,
            ),
            "verify_mrope": (4096, RopeStyle.Mrope, [4, 4], [0, 0], [12, 195], True, 4),
            "prefill_mrope": (4096, RopeStyle.Mrope, [5, 3], [0, 0], [7, 128], True, 0),
            "decode_long_base": (
                262144,
                RopeStyle.Base,
                [1, 1],
                [128, 260000],
                [],
                False,
                1,
            ),
        }
        for dtype in (torch.bfloat16, torch.float16):
            for mode, (
                max_seq,
                style,
                input_lens,
                seq_lens,
                prefix_lens,
                is_prefill,
                uniform_q,
            ) in mode_specs.items():
                with self.subTest(dtype=dtype, mode=mode):
                    config = self._make_qwen35_attn_config(
                        dtype=dtype, style=style, max_seq_len=max_seq
                    )
                    num_pages = 32

                    total_tokens = sum(input_lens)
                    qkv_cols = (
                        config.head_num + 2 * config.kv_head_num
                    ) * config.size_per_head
                    qkv = (
                        torch.randn(
                            (total_tokens, qkv_cols), dtype=dtype, device=self.device
                        )
                        * 0.5
                    )
                    kv_ref = torch.zeros(
                        (
                            num_pages,
                            2,
                            config.kv_head_num,
                            config.kernel_tokens_per_block,
                            config.size_per_head,
                        ),
                        dtype=torch.float8_e4m3fn,
                        device=self.device,
                    )
                    kv_fused = torch.zeros_like(kv_ref)
                    layer_kv_ref = LayerKVCache()
                    layer_kv_ref.kv_cache_base = kv_ref
                    layer_kv_ref.kv_scale_base = torch.ones(
                        (
                            num_pages,
                            2,
                            config.kv_head_num,
                            config.kernel_tokens_per_block,
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )

                    max_kv_len = (
                        max(s + 1 for s in seq_lens)
                        if not is_prefill
                        else max(p + q for p, q in zip(prefix_lens, input_lens))
                    )
                    blocks_needed = (
                        (max_kv_len + config.kernel_tokens_per_block - 1)
                        // config.kernel_tokens_per_block
                        if mode != "decode_long_base"
                        else 4096
                    )
                    # For long 260K position test, map upper block indices back into valid small num_pages
                    bs = len(input_lens)
                    block_tables = torch.zeros(
                        (bs, blocks_needed), dtype=torch.int32, device=self.device
                    )
                    for b in range(bs):
                        if mode == "decode_long_base":
                            blk = seq_lens[b] // config.kernel_tokens_per_block
                            block_tables[b, blk] = b * 2 + 1
                        else:
                            for k in range(blocks_needed):
                                block_tables[b, k] = b * 8 + k + 1

                    attn_inputs = PyAttentionInputs()
                    attn_inputs.is_prefill = is_prefill
                    attn_inputs.is_target_verify = mode == "verify_mrope"
                    attn_inputs.input_lengths = torch.tensor(
                        input_lens, dtype=torch.int32
                    )
                    if is_prefill:
                        attn_inputs.prefix_lengths = torch.tensor(
                            prefix_lens, dtype=torch.int32, device=self.device
                        )
                        cu_q = [0]
                        cu_kv = [0]
                        for q_l, p_l in zip(input_lens, prefix_lens):
                            cu_q.append(cu_q[-1] + q_l)
                            cu_kv.append(cu_kv[-1] + q_l + p_l)
                        attn_inputs.cu_seqlens = torch.tensor(cu_q, dtype=torch.int32)
                        attn_inputs.cu_seqlens_device = attn_inputs.cu_seqlens.cuda()
                        attn_inputs.cu_kv_seqlens_device = torch.tensor(
                            cu_kv, dtype=torch.int32, device=self.device
                        )
                        attn_inputs.padding_offset = torch.zeros(
                            total_tokens, dtype=torch.int32, device=self.device
                        )
                    else:
                        attn_inputs.sequence_lengths = torch.tensor(
                            seq_lens, dtype=torch.int32
                        )
                        attn_inputs.sequence_lengths_plus_1_device = (
                            attn_inputs.sequence_lengths.cuda() + 1
                        )
                        attn_inputs.decode_cu_seqlens_device = torch.arange(
                            bs + 1, dtype=torch.int32, device=self.device
                        )
                        attn_inputs.prefix_lengths = torch.empty(0, dtype=torch.int32)
                    attn_inputs.kv_cache_kernel_block_id = block_tables.cpu()
                    attn_inputs.kv_cache_kernel_block_id_device = block_tables
                    attn_inputs.dtype = get_typemeta(qkv)
                    if style == RopeStyle.Mrope:
                        if is_prefill:
                            attn_inputs.combo_position_ids = torch.randint(
                                0,
                                512,
                                (total_tokens * 3,),
                                dtype=torch.int32,
                                device=self.device,
                            )
                        else:
                            # Decode text tokens advance all 3 MRoPE axes equally ([pos, pos, pos]).
                            attn_inputs.combo_position_ids = torch.randint(
                                0,
                                512,
                                (total_tokens,),
                                dtype=torch.int32,
                                device=self.device,
                            ).repeat_interleave(3)
                    elif not is_prefill:
                        # If an earlier Mrope subtest cached RopeCache{used=False} in C++,
                        # the decode reference op falls back to combo_position_ids.
                        attn_inputs.combo_position_ids = (
                            attn_inputs.sequence_lengths.cuda()
                        )

                    if is_prefill:
                        ref_op = FusedRopeKVCachePrefillOpQOut(config)
                        ref_params = ref_op.prepare(attn_inputs)
                        q_ref = ref_op.forward(qkv, layer_kv_ref, ref_params).to(
                            torch.float8_e4m3fn
                        )
                        seq_tensor = attn_inputs.prefix_lengths
                        cu_tensor = (
                            attn_inputs.cu_seqlens_device if uniform_q == 0 else None
                        )
                    else:
                        ref_op = FusedRopeKVCacheDecodeOp(config)
                        ref_params = ref_op.prepare(attn_inputs)
                        q_ref = ref_op.forward(qkv, layer_kv_ref, ref_params).to(
                            torch.float8_e4m3fn
                        )
                        seq_tensor = attn_inputs.sequence_lengths.cuda()
                        cu_tensor = None

                    q_fused = rtp_llm_ops.fused_rope_fp8_kvcache(
                        qkv,
                        kv_fused,
                        block_tables,
                        seq_tensor,
                        cu_tensor,
                        (
                            attn_inputs.combo_position_ids
                            if style == RopeStyle.Mrope
                            else None
                        ),
                        None,
                        config.head_num,
                        config.kv_head_num,
                        config.size_per_head,
                        config.kernel_tokens_per_block,
                        is_prefill,
                        uniform_q,
                        int(style),
                        config.rope_config.dim,
                        float(config.rope_config.base),
                        float(config.rope_config.scale),
                        int(config.rope_config.offset),
                        int(config.rope_config.index_factor),
                        int(config.rope_config.mrope_dim1),
                        int(config.rope_config.mrope_dim2),
                        int(config.rope_config.mrope_dim3),
                        bool(config.rope_config.mrope_interleaved),
                    )
                    torch.cuda.synchronize()

                    self.assertEqual(q_fused.dtype, torch.float8_e4m3fn)
                    self.assertEqual(
                        tuple(q_fused.shape),
                        (total_tokens, config.head_num, config.size_per_head),
                    )
                    # Single BF16/FP16->FP8 round vs F32->BF16->FP8 double round
                    # differs by at most 1 FP8 ulp on rare boundary values.
                    torch.testing.assert_close(
                        q_fused.to(torch.float32),
                        q_ref.to(torch.float32),
                        atol=0.25,
                        rtol=0.125,
                    )
                    exact_frac = (
                        (q_fused.view(torch.uint8) == q_ref.view(torch.uint8))
                        .float()
                        .mean()
                        .item()
                    )
                    self.assertGreater(exact_frac, 0.97)
                    torch.testing.assert_close(
                        kv_fused.to(torch.float32),
                        kv_ref.to(torch.float32),
                        atol=0.125,
                        rtol=0.125,
                    )

    def test_trtllm_impl_fused_rope_fp8_end_to_end_and_cuda_graph(self):
        config = self._make_qwen35_attn_config(
            dtype=torch.bfloat16, style=RopeStyle.Mrope, max_seq_len=2048
        )
        num_pages = 32
        qkv_cols = (config.head_num + 2 * config.kv_head_num) * config.size_per_head
        page_shape = (
            num_pages,
            2,
            config.kv_head_num,
            config.kernel_tokens_per_block,
            config.size_per_head,
        )

        # 1. Decode CUDA Graph impl: verify fused path skips kv_cache_offset and matches unfused.
        bs = 2
        seq_lens = [15, 79]
        qkv_dec = (
            torch.randn((bs, qkv_cols), dtype=torch.bfloat16, device=self.device) * 0.5
        )
        kv_dec_fused = LayerKVCache()
        kv_dec_fused.kv_cache_base = torch.zeros(
            page_shape, dtype=torch.float8_e4m3fn, device=self.device
        )
        kv_dec_ref = LayerKVCache()
        kv_dec_ref.kv_cache_base = torch.zeros_like(kv_dec_fused.kv_cache_base)
        scale_shape = (
            num_pages,
            2,
            config.kv_head_num,
            config.kernel_tokens_per_block,
        )
        kv_dec_ref.kv_scale_base = torch.ones(
            scale_shape, dtype=torch.float32, device=self.device
        )

        attn_dec = PyAttentionInputs()
        attn_dec.is_prefill = False
        attn_dec.is_target_verify = False
        attn_dec.is_cuda_graph = True
        attn_dec.input_lengths = torch.ones(bs, dtype=torch.int32)
        attn_dec.sequence_lengths = torch.tensor(
            seq_lens, dtype=torch.int32
        ).pin_memory()
        attn_dec.sequence_lengths_plus_1_device = attn_dec.sequence_lengths.cuda() + 1
        attn_dec.decode_cu_seqlens_device = torch.arange(
            bs + 1, dtype=torch.int32, device=self.device
        )
        attn_dec.prefix_lengths = torch.empty(0, dtype=torch.int32)
        attn_dec.kv_cache_kernel_block_id = torch.tensor(
            [[1, 2, 0, 0], [3, 4, 0, 0]], dtype=torch.int32
        )
        attn_dec.kv_cache_kernel_block_id_device = (
            attn_dec.kv_cache_kernel_block_id.cuda()
        )
        attn_dec.combo_position_ids = torch.randint(
            0, 128, (bs,), dtype=torch.int32, device=self.device
        ).repeat_interleave(3)
        attn_dec.dtype = get_typemeta(qkv_dec)

        impl_dec = FlashInferTRTLLMDecodeImpl(config, attn_dec)
        self.assertTrue(impl_dec._use_fused_rope_fp8)
        self.assertIsNone(impl_dec._cg.kv_cache_offset)
        impl_dec.prepare_cuda_graph(attn_dec)

        g = torch.cuda.CUDAGraph()
        out_fused_buf = torch.empty(
            (bs, config.head_num * config.size_per_head),
            dtype=torch.bfloat16,
            device=self.device,
        )
        # Warmup then capture replay
        impl_dec.forward(qkv_dec, kv_dec_fused, attn_dec)
        kv_dec_fused.kv_cache_base.zero_()
        with torch.cuda.graph(g):
            out_fused_buf.copy_(impl_dec.forward(qkv_dec, kv_dec_fused, attn_dec))
        g.replay()
        torch.cuda.synchronize()

        with patch.object(
            trtllm_gen, "_supports_fused_rope_fp8_config", return_value=False
        ):
            impl_dec_ref = FlashInferTRTLLMDecodeImpl(config, attn_dec)
            self.assertFalse(impl_dec_ref._use_fused_rope_fp8)
            self.assertIsNotNone(impl_dec_ref._cg.kv_cache_offset)
            impl_dec_ref.prepare_cuda_graph(attn_dec)
            out_ref_dec = impl_dec_ref.forward(qkv_dec, kv_dec_ref, attn_dec)
        torch.cuda.synchronize()
        self.assertEqual(out_fused_buf.dtype, torch.bfloat16)
        torch.testing.assert_close(out_fused_buf, out_ref_dec, atol=0.05, rtol=0.05)

        # 2. Target-Verify (SpecDecodeImpl) end-to-end check with uniform q=4.
        q_len = 4
        qkv_spec = (
            torch.randn(
                (bs * q_len, qkv_cols), dtype=torch.bfloat16, device=self.device
            )
            * 0.5
        )
        kv_spec_fused = LayerKVCache()
        kv_spec_fused.kv_cache_base = torch.zeros(
            page_shape, dtype=torch.float8_e4m3fn, device=self.device
        )
        kv_spec_ref = LayerKVCache()
        kv_spec_ref.kv_cache_base = torch.zeros_like(kv_spec_fused.kv_cache_base)
        kv_spec_ref.kv_scale_base = torch.ones(
            scale_shape, dtype=torch.float32, device=self.device
        )

        attn_spec = PyAttentionInputs()
        attn_spec.is_prefill = True
        attn_spec.is_target_verify = True
        attn_spec.is_cuda_graph = True
        attn_spec.input_lengths = torch.full((bs,), q_len, dtype=torch.int32)
        attn_spec.prefix_lengths = torch.tensor(
            [12, 70], dtype=torch.int32, device=self.device
        )
        attn_spec.cu_seqlens = torch.arange(0, bs * q_len + 1, q_len, dtype=torch.int32)
        attn_spec.cu_seqlens_device = attn_spec.cu_seqlens.cuda()
        attn_spec.sequence_lengths = torch.empty(0, dtype=torch.int32)
        attn_spec.kv_cache_kernel_block_id = attn_dec.kv_cache_kernel_block_id.clone()
        attn_spec.kv_cache_kernel_block_id_device = (
            attn_spec.kv_cache_kernel_block_id.cuda()
        )
        attn_spec.combo_position_ids = torch.randint(
            0, 128, (bs * q_len * 3,), dtype=torch.int32, device=self.device
        )
        attn_spec.dtype = get_typemeta(qkv_spec)

        cg_spec = SimpleNamespace(
            is_prefill=True,
            prefix_lengths_device=attn_spec.prefix_lengths.cuda(),
            input_lengths_device=attn_spec.input_lengths.cuda(),
            kv_cache_kernel_block_id_device=attn_spec.kv_cache_kernel_block_id_device,
        )

        impl_spec = FlashInferTRTLLMSpecDecodeImpl(config, attn_spec)
        self.assertTrue(impl_spec._use_fused_rope_fp8)
        self.assertIsNone(impl_spec._cg.kv_cache_offset)
        impl_spec.prepare_cuda_graph(cg_spec)
        out_spec_fused = impl_spec.forward(qkv_spec, kv_spec_fused, attn_spec)

        with patch.object(
            trtllm_gen, "_supports_fused_rope_fp8_config", return_value=False
        ):
            impl_spec_ref = FlashInferTRTLLMSpecDecodeImpl(config, attn_spec)
            impl_spec_ref.prepare_cuda_graph(cg_spec)
            out_spec_ref = impl_spec_ref.forward(qkv_spec, kv_spec_ref, attn_spec)
        torch.cuda.synchronize()
        self.assertEqual(out_spec_fused.dtype, torch.bfloat16)
        torch.testing.assert_close(out_spec_fused, out_spec_ref, atol=0.05, rtol=0.05)

        # 3. Prefill (non-graph ragged) end-to-end check.
        attn_prefill = PyAttentionInputs()
        attn_prefill.is_prefill = True
        attn_prefill.is_target_verify = False
        attn_prefill.is_cuda_graph = False
        attn_prefill.input_lengths = torch.tensor([5, 3], dtype=torch.int32)
        attn_prefill.prefix_lengths = torch.tensor([10, 65], dtype=torch.int32)
        attn_prefill.cu_seqlens = torch.tensor([0, 5, 8], dtype=torch.int32)
        attn_prefill.cu_seqlens_device = attn_prefill.cu_seqlens.cuda()
        attn_prefill.cu_kv_seqlens_device = torch.tensor(
            [0, 15, 83], dtype=torch.int32, device=self.device
        )
        attn_prefill.kv_cache_kernel_block_id = (
            attn_dec.kv_cache_kernel_block_id.clone()
        )
        attn_prefill.kv_cache_kernel_block_id_device = (
            attn_prefill.kv_cache_kernel_block_id.cuda()
        )
        attn_prefill.combo_position_ids = torch.randint(
            0, 128, (8 * 3,), dtype=torch.int32, device=self.device
        )
        attn_prefill.dtype = get_typemeta(qkv_spec)

        kv_pre_fused = LayerKVCache()
        kv_pre_fused.kv_cache_base = torch.zeros(
            page_shape, dtype=torch.float8_e4m3fn, device=self.device
        )
        kv_pre_ref = LayerKVCache()
        kv_pre_ref.kv_cache_base = torch.zeros_like(kv_pre_fused.kv_cache_base)
        kv_pre_ref.kv_scale_base = torch.ones(
            scale_shape, dtype=torch.float32, device=self.device
        )

        impl_pre = FlashInferTRTLLMPrefillImpl(config, attn_prefill)
        self.assertTrue(impl_pre._use_fused_rope_fp8)
        out_pre_fused = impl_pre.forward(qkv_spec, kv_pre_fused, attn_prefill)

        with patch.object(
            trtllm_gen, "_supports_fused_rope_fp8_config", return_value=False
        ):
            attn_prefill_ref = PyAttentionInputs()
            attn_prefill_ref.is_prefill = True
            attn_prefill_ref.is_target_verify = False
            attn_prefill_ref.is_cuda_graph = False
            attn_prefill_ref.input_lengths = attn_prefill.input_lengths.cuda()
            attn_prefill_ref.prefix_lengths = attn_prefill.prefix_lengths.cuda()
            attn_prefill_ref.cu_seqlens = attn_prefill.cu_seqlens
            attn_prefill_ref.cu_seqlens_device = attn_prefill.cu_seqlens_device
            attn_prefill_ref.cu_kv_seqlens_device = attn_prefill.cu_kv_seqlens_device
            attn_prefill_ref.kv_cache_kernel_block_id = (
                attn_prefill.kv_cache_kernel_block_id
            )
            attn_prefill_ref.kv_cache_kernel_block_id_device = (
                attn_prefill.kv_cache_kernel_block_id_device
            )
            attn_prefill_ref.combo_position_ids = attn_prefill.combo_position_ids
            attn_prefill_ref.dtype = attn_prefill.dtype
            impl_pre_ref = FlashInferTRTLLMPrefillImpl(config, attn_prefill_ref)
            out_pre_ref = impl_pre_ref.forward(qkv_spec, kv_pre_ref, attn_prefill_ref)
        torch.cuda.synchronize()
        self.assertEqual(out_pre_fused.dtype, torch.bfloat16)
        torch.testing.assert_close(out_pre_fused, out_pre_ref, atol=0.05, rtol=0.05)


class FlashInferTRTLLMQSplitAndForGenTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available() or not is_sm10x():
            raise SkipTest("SM10x CUDA required")
        self.device = torch.device("cuda")
        set_seed(42)

    def _make_config(
        self, dtype: torch.dtype, head_num: int = 24, kv_head_num: int = 4, head_dim: int = 256
    ) -> AttentionConfigs:
        config = AttentionConfigs()
        config.head_num = head_num
        config.kv_head_num = kv_head_num
        config.size_per_head = head_dim
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.kv_cache_dtype = (
            KvCacheDataType.FP8 if dtype is torch.float8_e4m3fn else KvCacheDataType.BASE
        )
        config.use_mla = False
        config.is_causal = True
        config.fuse_qkv_add_bias = True
        config.q_scaling = 1.0
        return config

    def _run_prefill_case(
        self, q_len: int, pfx_len: int, kv_dtype: torch.dtype
    ):
        head_num, kv_head_num, head_dim, page_size = 24, 4, 256, 64
        total_kv = q_len + pfx_len
        num_blocks = (total_kv + page_size - 1) // page_size
        config = self._make_config(kv_dtype, head_num, kv_head_num, head_dim)
        op = FlashInferTRTLLMPrefillOp(config)

        kv_cache = LayerKVCache()
        kv_cache.kv_cache_base = (
            torch.randn(
                num_blocks + 4,
                2,
                kv_head_num,
                page_size,
                head_dim,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.2
        ).to(kv_dtype)
        q = torch.randn(q_len, head_num, head_dim, dtype=torch.bfloat16, device=self.device) * 0.2

        attn_inputs = PyAttentionInputs()
        attn_inputs.is_prefill = True
        attn_inputs.is_cuda_graph = False
        attn_inputs.input_lengths = torch.tensor([q_len], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([pfx_len], dtype=torch.int32)
        attn_inputs.cu_seqlens = torch.tensor([0, q_len], dtype=torch.int32)
        attn_inputs.cu_seqlens_device = attn_inputs.cu_seqlens.cuda()
        attn_inputs.kv_cache_kernel_block_id_device = torch.arange(
            num_blocks, dtype=torch.int32, device=self.device
        ).unsqueeze(0)

        params = op.prepare(attn_inputs)
        out = op.forward(q, kv_cache, params, out_dtype=torch.bfloat16)

        # Unsplit context kernel reference with matching quantized Q dtype.
        import flashinfer

        q_ctx = q.to(kv_dtype) if q.dtype != kv_dtype else q
        out_ctx = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q_ctx,
            kv_cache=kv_cache.kv_cache_base,
            workspace_buffer=op.workspace_buffer,
            block_tables=params.block_tables,
            seq_lens=params.seq_lens,
            max_q_len=params.max_q_len,
            max_kv_len=params.max_kv_len,
            bmm1_scale=op.scaling,
            bmm2_scale=1.0,
            batch_size=1,
            cum_seq_lens_q=params.cu_seqlens,
            cum_seq_lens_kv=params.cu_kv_seqlens,
            window_left=-1,
            sinks=None,
            out_dtype=torch.bfloat16,
        ).view(-1, head_num * head_dim)
        torch.cuda.synchronize()
        cos = float(
            torch.nn.functional.cosine_similarity(
                out.float().flatten(), out_ctx.float().flatten(), dim=0
            ).item()
        )
        max_diff = float((out - out_ctx).abs().max().item())
        return params, cos, max_diff

    def test_small_q_long_prefix_forgen_dispatch(self):
        import flashinfer

        for kv_dtype, min_cos, max_tol in [
            (torch.bfloat16, 0.99995, 2e-3),
            (torch.float8_e4m3fn, 0.9993, 1e-2),
        ]:
            with patch.object(
                flashinfer.decode,
                "trtllm_batch_decode_with_kv_cache",
                wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache,
            ) as mock_decode, patch.object(
                flashinfer.prefill,
                "trtllm_batch_context_with_kv_cache",
                wraps=flashinfer.prefill.trtllm_batch_context_with_kv_cache,
            ) as mock_ctx:
                params, cos, max_diff = self._run_prefill_case(128, 9000, kv_dtype)
            self.assertEqual(params.q_split_head, 0)
            self.assertEqual(mock_decode.call_count, 1)
            self.assertEqual(mock_ctx.call_count, 1)  # reference call only
            self.assertGreater(cos, min_cos)
            self.assertLess(max_diff, max_tol)

    def test_wave_aligned_q_split_long_prefix(self):
        import flashinfer

        config = self._make_config(torch.bfloat16, 24, 4, 256)
        op = FlashInferTRTLLMPrefillOp(config)
        tiles_per_wave = op.num_sms // 24
        if tiles_per_wave < 2:
            raise SkipTest(f"Need >= 48 SMs for multi-tile wave, got {op.num_sms}")
        q_wave = tiles_per_wave * 128
        q_len = q_wave + 83
        for kv_dtype, min_cos, max_tol in [
            (torch.bfloat16, 0.99995, 2e-3),
            (torch.float8_e4m3fn, 0.9993, 1e-2),
        ]:
            with patch.object(
                flashinfer.decode,
                "trtllm_batch_decode_with_kv_cache",
                wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache,
            ) as mock_decode, patch.object(
                flashinfer.prefill,
                "trtllm_batch_context_with_kv_cache",
                wraps=flashinfer.prefill.trtllm_batch_context_with_kv_cache,
            ) as mock_ctx:
                params, cos, max_diff = self._run_prefill_case(q_len, 9000, kv_dtype)
            self.assertEqual(params.q_split_head, q_wave)
            self.assertEqual(params.max_kv_len_head, 9000 + q_wave)
            self.assertEqual(mock_decode.call_count, 1)
            self.assertEqual(mock_ctx.call_count, 2)  # split head + reference
            self.assertGreater(cos, min_cos)
            self.assertLess(max_diff, max_tol)

    def test_no_q_split_for_short_kv_or_cuda_graph(self):
        config = self._make_config(torch.float8_e4m3fn, 24, 4, 256)
        op = FlashInferTRTLLMPrefillOp(config)
        q_wave = (op.num_sms // 24) * 128
        if q_wave <= 0:
            raise SkipTest("Unexpected SM count")
        for is_cg, pfx in [(True, 9000), (False, 1024)]:
            attn_inputs = PyAttentionInputs()
            attn_inputs.is_prefill = True
            attn_inputs.is_cuda_graph = is_cg
            attn_inputs.input_lengths = torch.tensor([q_wave + 83], dtype=torch.int32)
            attn_inputs.prefix_lengths = torch.tensor([pfx], dtype=torch.int32)
            attn_inputs.cu_seqlens = torch.tensor([0, q_wave + 83], dtype=torch.int32)
            attn_inputs.cu_seqlens_device = attn_inputs.cu_seqlens.cuda()
            attn_inputs.kv_cache_kernel_block_id_device = torch.zeros(
                (1, 200), dtype=torch.int32, device=self.device
            )
            params = op.prepare(attn_inputs)
            self.assertEqual(params.q_split_head, 0)

    def test_spec_decode_q11_and_q15_forgen_dispatch_and_parity(self):
        import flashinfer

        head_num, kv_head_num, head_dim, page_size = 24, 4, 256, 64
        bs = 2
        pfx_lens = [1024, 2048]
        for q_len in (11, 15):
            for kv_dtype, min_cos, max_tol in [
                (torch.bfloat16, 0.99995, 2e-3),
                (torch.float8_e4m3fn, 0.999, 1e-2),
            ]:
                max_kv = max(pfx_lens) + q_len
                pages_per_req = (max_kv + page_size - 1) // page_size
                total_pages = bs * pages_per_req + 4
                config = self._make_config(kv_dtype, head_num, kv_head_num, head_dim)
                config.need_rope_kv_cache = False

                kv_cache = LayerKVCache()
                kv_cache.kv_cache_base = (
                    torch.randn(
                        total_pages,
                        2,
                        kv_head_num,
                        page_size,
                        head_dim,
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.2
                ).to(kv_dtype)
                qkv = (
                    torch.randn(
                        bs * q_len,
                        head_num,
                        head_dim,
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.2
                )

                block_table = torch.arange(
                    bs * pages_per_req, dtype=torch.int32, device=self.device
                ).view(bs, pages_per_req)
                attn_inputs = PyAttentionInputs()
                attn_inputs.is_prefill = True
                attn_inputs.is_target_verify = True
                attn_inputs.is_cuda_graph = True
                attn_inputs.input_lengths = torch.full(
                    (bs,), q_len, dtype=torch.int32
                )
                attn_inputs.prefix_lengths = torch.tensor(
                    pfx_lens, dtype=torch.int32
                )
                attn_inputs.cu_seqlens = torch.arange(
                    0, bs * q_len + 1, q_len, dtype=torch.int32
                )
                attn_inputs.cu_seqlens_device = attn_inputs.cu_seqlens.cuda()
                attn_inputs.kv_cache_kernel_block_id = block_table.cpu()
                attn_inputs.kv_cache_kernel_block_id_device = block_table
                attn_inputs.dtype = get_typemeta(qkv)

                self.assertTrue(
                    FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs)
                )
                impl = FlashInferTRTLLMSpecDecodeImpl(config, attn_inputs)
                cg_inputs = SimpleNamespace(
                    is_prefill=True,
                    prefix_lengths_device=attn_inputs.prefix_lengths.cuda(),
                    input_lengths_device=attn_inputs.input_lengths.cuda(),
                    kv_cache_kernel_block_id_device=block_table,
                )
                impl.prepare_cuda_graph(cg_inputs)
                torch.testing.assert_close(
                    impl._cg.seq_lens.cpu(),
                    torch.tensor([p + q_len for p in pfx_lens], dtype=torch.int32),
                )

                with patch.object(
                    flashinfer.decode,
                    "trtllm_batch_decode_with_kv_cache",
                    wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache,
                ) as mock_decode, patch.object(
                    flashinfer.prefill,
                    "trtllm_batch_context_with_kv_cache",
                    wraps=flashinfer.prefill.trtllm_batch_context_with_kv_cache,
                ) as mock_ctx:
                    out_spec = impl.forward(qkv, kv_cache, 0)
                self.assertEqual(mock_decode.call_count, 1)
                self.assertEqual(mock_ctx.call_count, 0)

                seq_lens_dev = torch.tensor(
                    [p + q_len for p in pfx_lens],
                    dtype=torch.int32,
                    device=self.device,
                )
                cu_kv = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
                cu_kv[1:] = torch.cumsum(
                    (seq_lens_dev + page_size - 1) // page_size,
                    dim=0,
                    dtype=torch.int32,
                )
                q_ctx = qkv.to(kv_dtype) if qkv.dtype != kv_dtype else qkv
                out_ctx = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                    query=q_ctx,
                    kv_cache=kv_cache.kv_cache_base,
                    workspace_buffer=impl.fmha_impl.workspace_buffer,
                    block_tables=block_table,
                    seq_lens=seq_lens_dev,
                    max_q_len=q_len,
                    max_kv_len=max_kv,
                    bmm1_scale=impl.fmha_impl.scaling,
                    bmm2_scale=1.0,
                    batch_size=bs,
                    cum_seq_lens_q=attn_inputs.cu_seqlens_device,
                    cum_seq_lens_kv=cu_kv,
                    window_left=-1,
                    sinks=None,
                    out_dtype=torch.bfloat16,
                ).view(-1, head_num * head_dim)
                torch.cuda.synchronize()
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        out_spec.float().flatten(), out_ctx.float().flatten(), dim=0
                    ).item()
                )
                max_diff = float((out_spec - out_ctx).abs().max().item())
                self.assertGreater(cos, min_cos)
                self.assertLess(max_diff, max_tol)

        # Also verify PrefillOp routes q=11 with is_cuda_graph=True to ForGen without q_split_head.
        prefill_op = FlashInferTRTLLMPrefillOp(
            self._make_config(torch.float8_e4m3fn, head_num, kv_head_num, head_dim)
        )
        attn_cg = PyAttentionInputs()
        attn_cg.is_prefill = True
        attn_cg.is_cuda_graph = True
        attn_cg.input_lengths = torch.tensor([11], dtype=torch.int32)
        attn_cg.prefix_lengths = torch.tensor([9000], dtype=torch.int32)
        attn_cg.cu_seqlens = torch.tensor([0, 11], dtype=torch.int32)
        attn_cg.cu_seqlens_device = attn_cg.cu_seqlens.cuda()
        num_blk = (9011 + page_size - 1) // page_size
        attn_cg.kv_cache_kernel_block_id_device = torch.arange(
            num_blk, dtype=torch.int32, device=self.device
        ).unsqueeze(0)
        params_cg = prefill_op.prepare(attn_cg)
        self.assertEqual(params_cg.q_split_head, 0)
        kv_cg = LayerKVCache()
        kv_cg.kv_cache_base = (
            torch.randn(
                num_blk + 2,
                2,
                kv_head_num,
                page_size,
                head_dim,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.2
        ).to(torch.float8_e4m3fn)
        q_cg = (
            torch.randn(11, head_num, head_dim, dtype=torch.bfloat16, device=self.device)
            * 0.2
        )
        with patch.object(
            flashinfer.decode,
            "trtllm_batch_decode_with_kv_cache",
            wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache,
        ) as mock_decode, patch.object(
            flashinfer.prefill,
            "trtllm_batch_context_with_kv_cache",
            wraps=flashinfer.prefill.trtllm_batch_context_with_kv_cache,
        ) as mock_ctx:
            out_cg = prefill_op.forward(q_cg, kv_cg, params_cg, out_dtype=torch.bfloat16)
        self.assertEqual(mock_decode.call_count, 1)
        self.assertEqual(mock_ctx.call_count, 0)
        self.assertTrue(torch.isfinite(out_cg).all())


class FlashInferTRTLLMSupportAndPrepareSyncTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        self.device = torch.device("cuda")

    def _make_config(self) -> AttentionConfigs:
        config = AttentionConfigs()
        config.head_num = 24
        config.kv_head_num = 4
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.use_mla = False
        config.is_causal = True
        config.q_scaling = 1.0
        return config

    def test_impl_support_avoids_workspace_alloc_and_caches_cuda_checks(self):
        config = self._make_config()
        cuda_in = torch.tensor([5, 5, 5, 5], dtype=torch.int32, device=self.device)
        attn_inputs = SimpleNamespace(
            is_prefill=True,
            is_cuda_graph=False,
            is_target_verify=False,
            input_lengths=cuda_in,
            kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
        )
        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ), patch.object(
            trtllm_gen,
            "get_trt_workspace_buffer",
            side_effect=AssertionError("support() should not acquire workspace"),
        ):
            self.assertTrue(FlashInferTRTLLMPrefillImpl.support(config, attn_inputs))
            self.assertTrue(FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs))
            self.assertTrue(FlashInferTRTLLMDecodeImpl.support(config, attn_inputs))

            with patch.object(
                torch,
                "stack",
                side_effect=AssertionError("cached support() should not re-reduce"),
            ):
                self.assertTrue(
                    FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs)
                )

            # In-place mutation increments _version and invalidates the cache.
            cuda_in.fill_(16)
            self.assertFalse(
                FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs)
            )

    def test_prepare_uses_host_scalars_and_handles_mixed_devices(self):
        config = self._make_config()
        op = FlashInferTRTLLMPrefillOp(config)

        # 1. Batch=1 non-graph CUDA lengths with host total_tokens/context_total_kv_length.
        cuda_inputs = PyAttentionInputs()
        cuda_inputs.is_prefill = True
        cuda_inputs.is_cuda_graph = False
        cuda_inputs.is_s_padded = False
        cuda_inputs.total_tokens = 2723
        cuda_inputs.context_total_kv_length = 188416
        cuda_inputs.input_lengths = torch.tensor(
            [2723], dtype=torch.int32, device=self.device
        )
        cuda_inputs.prefix_lengths = torch.tensor(
            [188416 - 2723], dtype=torch.int32, device=self.device
        )
        cuda_inputs.kv_cache_kernel_block_id_device = torch.zeros(
            (1, 1), dtype=torch.int32, device=self.device
        )
        with patch.object(
            torch,
            "stack",
            side_effect=AssertionError("host scalars should avoid CUDA stack/sync"),
        ):
            params = op.prepare(cuda_inputs)
        self.assertEqual(params.max_q_len, 2723)
        self.assertEqual(params.max_kv_len, 188416)

        # 2. Mixed device (CUDA input_lengths + CPU prefix_lengths) still succeeds.
        mixed = PyAttentionInputs()
        mixed.is_prefill = True
        mixed.is_cuda_graph = False
        mixed.input_lengths = torch.tensor(
            [32, 48], dtype=torch.int32, device=self.device
        )
        mixed.prefix_lengths = torch.tensor([64, 128], dtype=torch.int32)
        mixed.kv_cache_kernel_block_id_device = torch.zeros(
            (2, 4), dtype=torch.int32, device=self.device
        )
        mixed_params = op.prepare(mixed)
        self.assertEqual(mixed_params.max_q_len, 48)
        self.assertEqual(mixed_params.max_kv_len, 176)

    def test_decode_op_prepare_reuses_cached_cuda_q_len(self):
        config = self._make_config()
        decode_op = FlashInferTRTLLMDecodeOp(config)
        attn_inputs = PyAttentionInputs()
        attn_inputs.is_prefill = True
        attn_inputs.is_target_verify = True
        attn_inputs.input_lengths = torch.tensor(
            [5, 5], dtype=torch.int32, device=self.device
        )
        attn_inputs.prefix_lengths = torch.tensor([100, 200], dtype=torch.int32)
        attn_inputs.kv_cache_kernel_block_id_device = torch.zeros(
            (2, 4), dtype=torch.int32, device=self.device
        )
        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ):
            self.assertTrue(decode_op.support(attn_inputs))
            params = decode_op.prepare(attn_inputs)
        self.assertEqual(params.max_seq_len, 205)
        torch.testing.assert_close(
            params.seq_lens.cpu(), torch.tensor([105, 205], dtype=torch.int32)
        )

    def test_decode_op_prepare_bs1_both_cuda_inputs(self):
        config = self._make_config()
        decode_op = FlashInferTRTLLMDecodeOp(config)
        attn_inputs = PyAttentionInputs()
        attn_inputs.is_prefill = True
        attn_inputs.is_target_verify = True
        attn_inputs.input_lengths = torch.tensor(
            [4], dtype=torch.int32, device=self.device
        )
        attn_inputs.prefix_lengths = torch.tensor(
            [100], dtype=torch.int32, device=self.device
        )
        attn_inputs.kv_cache_kernel_block_id_device = torch.zeros(
            (1, 4), dtype=torch.int32, device=self.device
        )
        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ):
            self.assertTrue(decode_op.support(attn_inputs))
            params = decode_op.prepare(attn_inputs)
        self.assertEqual(params.max_seq_len, 104)
        torch.testing.assert_close(
            params.seq_lens.cpu(), torch.tensor([104], dtype=torch.int32)
        )

    def test_support_and_prepare_handle_inference_mode_tensors(self):
        config = self._make_config()
        decode_op = FlashInferTRTLLMDecodeOp(config)
        with torch.inference_mode(), patch.object(
            trtllm_gen, "is_blackwell", return_value=True
        ), patch.object(trtllm_gen, "is_sm12x", return_value=False):
            for dev in (torch.device("cpu"), self.device):
                in_len = torch.tensor([5, 5], dtype=torch.int32, device=dev)
                self.assertTrue(in_len.is_inference())
                attn_inputs = PyAttentionInputs()
                attn_inputs.is_prefill = True
                attn_inputs.is_target_verify = True
                attn_inputs.input_lengths = in_len
                attn_inputs.prefix_lengths = torch.tensor(
                    [100, 200], dtype=torch.int32
                )
                attn_inputs.kv_cache_kernel_block_id_device = torch.zeros(
                    (2, 4), dtype=torch.int32, device=self.device
                )

                self.assertTrue(
                    FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs)
                )
                params = decode_op.prepare(attn_inputs)
                self.assertEqual(params.max_seq_len, 205)

                in_len.fill_(16)
                self.assertFalse(
                    FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs)
                )
                params_16 = decode_op.prepare(attn_inputs)
                self.assertEqual(params_16.max_seq_len, 216)

    def test_spec_decode_support_accepts_q9_q11_q15_and_rejects_q16(self):
        config = self._make_config()
        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ), patch.object(
            trtllm_gen,
            "get_trt_workspace_buffer",
            side_effect=AssertionError("support() should not acquire workspace"),
        ):
            for is_cuda_graph in (False, True):
                for dev in (torch.device("cpu"), self.device):
                    for q_len, expected in ((9, True), (11, True), (15, True), (16, False), (0, False)):
                        attn_inputs = SimpleNamespace(
                            is_prefill=True,
                            is_cuda_graph=is_cuda_graph,
                            is_target_verify=True,
                            input_lengths=torch.full((4,), q_len, dtype=torch.int32, device=dev),
                            kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
                        )
                        self.assertEqual(
                            trtllm_gen._decode_op_support(attn_inputs),
                            expected,
                            f"is_cg={is_cuda_graph} dev={dev} q_len={q_len}",
                        )
                        self.assertEqual(
                            FlashInferTRTLLMSpecDecodeImpl.support(config, attn_inputs),
                            expected,
                            f"SpecDecodeImpl is_cg={is_cuda_graph} dev={dev} q_len={q_len}",
                        )

                    non_uniform = SimpleNamespace(
                        is_prefill=True,
                        is_cuda_graph=is_cuda_graph,
                        is_target_verify=True,
                        input_lengths=torch.tensor([11, 10], dtype=torch.int32, device=dev),
                        kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
                    )
                    self.assertFalse(FlashInferTRTLLMSpecDecodeImpl.support(config, non_uniform))

            # Verify cached CUDA in-place transition across 9 -> 11 -> 15 -> 16.
            cuda_in = torch.full((4,), 9, dtype=torch.int32, device=self.device)
            mut_inputs = SimpleNamespace(
                is_prefill=True,
                is_cuda_graph=True,
                is_target_verify=True,
                input_lengths=cuda_in,
                kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
            )
            self.assertTrue(FlashInferTRTLLMSpecDecodeImpl.support(config, mut_inputs))
            cuda_in.fill_(11)
            self.assertTrue(FlashInferTRTLLMSpecDecodeImpl.support(config, mut_inputs))
            cuda_in.fill_(15)
            self.assertTrue(FlashInferTRTLLMSpecDecodeImpl.support(config, mut_inputs))
            cuda_in.fill_(16)
            self.assertFalse(FlashInferTRTLLMSpecDecodeImpl.support(config, mut_inputs))


class FlashInferTRTLLMLongPrefixPrefillPlanTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available() or not is_sm10x():
            raise SkipTest("SM10x CUDA required")
        self.device = torch.device("cuda")
        set_seed(42)

    def _make_config(self, kv_dtype: torch.dtype, is_causal: bool = True) -> AttentionConfigs:
        config = AttentionConfigs()
        config.head_num = 24
        config.kv_head_num = 4
        config.size_per_head = 256
        config.tokens_per_block = 64
        config.kernel_tokens_per_block = 64
        config.kv_cache_dtype = (
            KvCacheDataType.FP8 if kv_dtype is torch.float8_e4m3fn else KvCacheDataType.BASE
        )
        config.use_mla = False
        config.is_causal = is_causal
        config.fuse_qkv_add_bias = True
        config.q_scaling = 1.0
        return config

    def _alloc_sharp_kv(self, max_kv_pages: int, kv_dtype: torch.dtype) -> LayerKVCache:
        kv_cache = LayerKVCache()
        base = torch.randn(
            max_kv_pages, 2, 4, 64, 256, dtype=torch.bfloat16, device=self.device
        ) * 0.2
        base[::4, 0, :, 0, :32] = 2.0
        base[::4, 1, :, 0, :] = (
            torch.randn(
                (max_kv_pages + 3) // 4,
                4,
                256,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 1.0
        )
        kv_cache.kv_cache_base = base.to(kv_dtype)
        return kv_cache

    def _make_attn_inputs(
        self,
        q_lens: list[int],
        kv_lens: list[int],
        *,
        is_cuda_graph: bool = False,
        is_s_padded: bool = False,
    ) -> PyAttentionInputs:
        bs = len(q_lens)
        pfx_lens = [k - q for k, q in zip(kv_lens, q_lens)]
        max_blk = (max(kv_lens) + 63) // 64
        bt = torch.stack(
            [
                torch.arange(
                    b * max_blk, (b + 1) * max_blk, dtype=torch.int32, device=self.device
                )
                for b in range(bs)
            ],
            dim=0,
        )
        attn_inputs = PyAttentionInputs()
        attn_inputs.is_prefill = True
        attn_inputs.is_cuda_graph = is_cuda_graph
        attn_inputs.is_s_padded = is_s_padded
        attn_inputs.input_lengths = torch.tensor(q_lens, dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor(pfx_lens, dtype=torch.int32)
        cu_q = torch.tensor(
            [0] + [sum(q_lens[: i + 1]) for i in range(bs)], dtype=torch.int32
        )
        attn_inputs.cu_seqlens = cu_q
        attn_inputs.cu_seqlens_device = cu_q.to(self.device)
        attn_inputs.kv_cache_kernel_block_id_device = bt
        return attn_inputs

    def _run_with_ctx_ref(
        self,
        q_lens: list[int],
        kv_lens: list[int],
        kv_dtype: torch.dtype,
    ):
        import flashinfer

        max_blk = (max(kv_lens) + 63) // 64
        kv_cache = self._alloc_sharp_kv(len(q_lens) * max_blk + 4, kv_dtype)
        op = FlashInferTRTLLMPrefillOp(self._make_config(kv_dtype))
        attn_inputs = self._make_attn_inputs(q_lens, kv_lens)
        q = (
            torch.randn(sum(q_lens), 24, 256, dtype=torch.bfloat16, device=self.device)
            * 0.2
        )
        q[:, :, :32] = 2.0

        with patch.object(
            flashinfer.decode,
            "trtllm_batch_decode_with_kv_cache",
            wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache,
        ) as mock_decode, patch.object(
            flashinfer.prefill,
            "trtllm_batch_context_with_kv_cache",
            wraps=flashinfer.prefill.trtllm_batch_context_with_kv_cache,
        ) as mock_ctx:
            params = op.prepare(attn_inputs)
            out = op.forward(q, kv_cache, params, out_dtype=torch.bfloat16)

        decode_calls = mock_decode.call_count
        ctx_calls = mock_ctx.call_count
        q_ctx = q.to(kv_dtype) if q.dtype != kv_dtype else q
        out_ctx = op._run_context_call(
            q_ctx,
            kv_cache,
            params.block_tables,
            params.seq_lens,
            params.max_q_len,
            params.max_kv_len,
            params.batch_size,
            params.cu_seqlens,
            params.cu_kv_seqlens,
            op.scaling,
            1.0,
            torch.bfloat16,
        ).view(-1, 24 * 256)
        torch.cuda.synchronize()
        cos = float(
            torch.nn.functional.cosine_similarity(
                out.float().flatten(), out_ctx.float().flatten(), dim=0
            ).item()
        )
        max_diff = float((out - out_ctx).abs().max().item())
        return op, params, cos, max_diff, decode_calls, ctx_calls

    def test_single_2ch_forgen_dispatch_and_parity(self):
        for q_len, kv_len in [(300, 32768), (384, 32768)]:
            for kv_dtype, min_cos, max_tol in [
                (torch.bfloat16, 0.99998, 5e-3),
                (torch.float8_e4m3fn, 0.9996, 2.5e-2),
            ]:
                op, params, cos, max_diff, decode_calls, ctx_calls = (
                    self._run_with_ctx_ref([q_len], [kv_len], kv_dtype)
                )
                if op.num_sms == 148:
                    self.assertEqual(params.prefill_plan.mode, "single_2ch")
                    self.assertEqual(decode_calls, 2)
                    self.assertEqual(ctx_calls, 0)
                self.assertGreater(cos, min_cos)
                self.assertLess(max_diff, max_tol)

    def test_single_wave_with_2ch_tail_dispatch_and_parity(self):
        for kv_dtype, min_cos, max_tol in [
            (torch.bfloat16, 0.99998, 5e-3),
            (torch.float8_e4m3fn, 0.99985, 2.5e-2),
        ]:
            op, params, cos, max_diff, decode_calls, ctx_calls = (
                self._run_with_ctx_ref([1024], [32768], kv_dtype)
            )
            if op.num_sms == 148:
                self.assertEqual(params.prefill_plan.mode, "single_wave")
                self.assertEqual(params.prefill_plan.q_split_head, 768)
                self.assertGreater(params.prefill_plan.tail_plan.chunk1_q, 0)
                self.assertEqual(decode_calls, 2)
                self.assertEqual(ctx_calls, 1)
            self.assertGreater(cos, min_cos)
            self.assertLess(max_diff, max_tol)

    def test_multibatch_forgen_dispatch_and_parity(self):
        cases = [
            ([128, 189], [16384, 32768]),
            ([64, 32, 16, 84], [8192, 16384, 24576, 32768]),
        ]
        for q_lens, kv_lens in cases:
            for kv_dtype, min_cos, max_tol in [
                (torch.bfloat16, 0.99998, 5e-3),
                (torch.float8_e4m3fn, 0.9997, 2.5e-2),
            ]:
                op, params, cos, max_diff, decode_calls, ctx_calls = (
                    self._run_with_ctx_ref(q_lens, kv_lens, kv_dtype)
                )
                if op.num_sms == 148:
                    self.assertEqual(params.prefill_plan.mode, "forgen")
                    self.assertEqual(decode_calls, 1)
                    self.assertEqual(ctx_calls, 0)
                self.assertGreater(cos, min_cos)
                self.assertLess(max_diff, max_tol)

    def test_multibatch_wave_split_dispatch_and_parity(self):
        cases = [
            ([512, 480], [32768, 32768]),
            ([192, 192, 192, 192], [32768] * 4),
            ([903, 903, 903, 903], [32768] * 4),
        ]
        for q_lens, kv_lens in cases:
            for kv_dtype, min_cos, max_tol in [
                (torch.bfloat16, 0.99998, 5e-3),
                (torch.float8_e4m3fn, 0.99985, 2.5e-2),
            ]:
                op, params, cos, max_diff, decode_calls, ctx_calls = (
                    self._run_with_ctx_ref(q_lens, kv_lens, kv_dtype)
                )
                if op.num_sms == 148:
                    self.assertEqual(params.prefill_plan.mode, "batch_wave")
                    self.assertEqual(ctx_calls, 1)
                    self.assertEqual(decode_calls, 1)
                self.assertGreater(cos, min_cos)
                self.assertLess(max_diff, max_tol)

    def test_req_split_contiguous_and_interleaved_dispatch_and_parity(self):
        cases = [
            ([903, 1, 1, 1], [32768, 16384, 20000, 32768], True, True),
            ([1, 1, 1, 903], [16384, 20000, 8192, 32768], True, False),
            ([1, 903, 1, 1], [16384, 32768, 20000, 8192], False, False),
            ([512, 512, 1, 1], [32768, 32768, 16384, 16384], True, True),
            ([256, 1, 1, 1], [32768, 16384, 16384, 16384], True, True),
        ]
        for q_lens, kv_lens, exp_contig, exp_long_first in cases:
            for kv_dtype, min_cos, max_tol in [
                (torch.bfloat16, 0.99998, 5e-3),
                (torch.float8_e4m3fn, 0.9996, 2.5e-2),
            ]:
                op, params, cos, max_diff, decode_calls, ctx_calls = (
                    self._run_with_ctx_ref(q_lens, kv_lens, kv_dtype)
                )
                if op.num_sms == 148:
                    plan = params.prefill_plan
                    self.assertEqual(type(plan).__name__, "_ReqSplitPlan")
                    self.assertEqual(plan.is_contiguous, exp_contig)
                    if exp_contig:
                        self.assertEqual(plan.long_first, exp_long_first)
                    self.assertEqual(plan.short_plan.mode, "forgen")
                    self.assertGreaterEqual(decode_calls, 2)
                    if max(q_lens) <= 256:
                        self.assertEqual(ctx_calls, 0)
                self.assertGreater(cos, min_cos)
                self.assertLess(max_diff, max_tol)

    def test_prefill_plan_guards_and_fallbacks(self):
        import flashinfer

        op_nc = FlashInferTRTLLMPrefillOp(self._make_config(torch.float8_e4m3fn, is_causal=False))
        p_nc = op_nc.prepare(self._make_attn_inputs([64], [32768]))
        self.assertIsNone(p_nc.prefill_plan)
        self.assertEqual(p_nc.q_split_head, 0)

        op = FlashInferTRTLLMPrefillOp(self._make_config(torch.float8_e4m3fn, is_causal=True))
        for q_len, kv_len, kw in [
            (64, 32768, {"is_cuda_graph": True}),
            (64, 32768, {"is_s_padded": True}),
            (64, 4096, {}),
        ]:
            params = op.prepare(self._make_attn_inputs([q_len], [kv_len], **kw))
            self.assertIsNone(params.prefill_plan)
            self.assertEqual(params.q_split_head, 0)

        # Even when prepare() creates a plan, unsupported KV dtype (e.g. uint8) must fall back to Context.
        params_good = op.prepare(self._make_attn_inputs([64], [32768]))
        if op.num_sms == 148:
            self.assertIsNotNone(params_good.prefill_plan)
        kv_cache = self._alloc_sharp_kv(516, torch.float8_e4m3fn)
        q_ok = torch.randn(64, 24, 256, dtype=torch.bfloat16, device=self.device).to(
            torch.float8_e4m3fn
        )
        with patch.object(
            op,
            "_execute_homogeneous_plan",
            side_effect=AssertionError("should not use homogeneous plan on dtype fallback"),
        ), patch.object(
            flashinfer.decode,
            "trtllm_batch_decode_with_kv_cache",
            side_effect=AssertionError("should not use ForGen on unsupported KV dtype"),
        ), patch.object(
            flashinfer.prefill,
            "trtllm_batch_context_with_kv_cache",
            return_value=torch.zeros(64, 24, 256, dtype=torch.bfloat16, device=self.device),
        ) as mock_ctx_call:
            kv_cache.kv_cache_base = kv_cache.kv_cache_base.view(torch.uint8)
            out = op.forward(q_ok.view(torch.uint8), kv_cache, params_good, out_dtype=torch.bfloat16)
            self.assertEqual(mock_ctx_call.call_count, 1)
            self.assertEqual(out.shape, (64, 24 * 256))

    def test_cuda_resident_lengths_resolve_prefix_and_plans(self):
        op = FlashInferTRTLLMPrefillOp(self._make_config(torch.float8_e4m3fn, is_causal=True))

        # Case 1: bs=1 with CUDA-resident lengths where PyWrappedModel sets context_total_kv_length == total_tokens.
        attn1 = self._make_attn_inputs([903], [131975])
        attn1.input_lengths = attn1.input_lengths.to(self.device)
        attn1.prefix_lengths = attn1.prefix_lengths.to(self.device)
        attn1.total_tokens = 903
        attn1.context_total_kv_length = 903
        params1 = op.prepare(attn1)
        self.assertEqual(params1.max_q_len, 903)
        self.assertEqual(params1.max_kv_len, 131975)
        if op.num_sms == 148:
            self.assertIsNotNone(params1.prefill_plan)
            self.assertEqual(params1.prefill_plan.mode, "single_wave")
            self.assertEqual(params1.q_split_head, 768)

        # Case 2: bs=2 mixed lengths with CUDA-resident input_lengths & prefix_lengths.
        attn2 = self._make_attn_inputs([903, 1], [33671, 16385])
        attn2.input_lengths = attn2.input_lengths.to(self.device)
        attn2.prefix_lengths = attn2.prefix_lengths.to(self.device)
        attn2.total_tokens = 904
        attn2.context_total_kv_length = 904
        params2 = op.prepare(attn2)
        self.assertEqual(params2.max_q_len, 903)
        self.assertEqual(params2.max_kv_len, 33671)
        if op.num_sms == 148:
            self.assertEqual(type(params2.prefill_plan).__name__, "_ReqSplitPlan")


if __name__ == "__main__":
    main()
