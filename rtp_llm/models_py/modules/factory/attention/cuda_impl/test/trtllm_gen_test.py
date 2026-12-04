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
                self._sequence_lengths_device = None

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

    def test_prefill_impl_routes_short_and_q11_cuda_graph_to_spec_prepare(self):
        N, M = 4, 4
        prefix_dev = torch.tensor([100, 200, 0, 0], dtype=torch.int32, device=self.device)
        input_dev = torch.tensor([5, 2, 0, 0], dtype=torch.int32, device=self.device)
        block_id = self._make_block_id(N, M)
        replay = SimpleNamespace(prefix_lengths_device=prefix_dev, input_lengths_device=input_dev, kv_cache_kernel_block_id_device=block_id)
        impl = trtllm_gen.FlashInferTRTLLMPrefillImpl.__new__(trtllm_gen.FlashInferTRTLLMPrefillImpl)
        cu_kv_sentinel = torch.full((N + 1,), -7, dtype=torch.int32, device=self.device)
        impl._cg = trtllm_gen._init_prefill_cg_params(
            N, block_id, torch.zeros(N, dtype=torch.int32, device=self.device), cu_kv_sentinel.clone(),
            torch.zeros((N, 2, M), dtype=torch.int32, device=self.device), 64,
        )

        class _Spy:
            def __init__(self, target):
                self.target, self.calls = target, 0
            def __getitem__(self, grid):
                self.calls += 1
                return self.target[grid]

        for q_len, exp_spec, exp_pre in ((11, 1, 0), (16, 0, 1)):
            input_dev.copy_(torch.tensor([q_len, q_len, 0, 0], dtype=torch.int32, device=self.device))
            impl.fmha_params = trtllm_gen.FlashInferTRTLLMParams(batch_size=N, max_q_len=q_len)
            s_spec, s_pre = _Spy(trtllm_gen._prepare_cg_spec_decode_kernel), _Spy(trtllm_gen._prepare_cg_prefill_kernel)
            with patch.object(trtllm_gen, "_prepare_cg_spec_decode_kernel", s_spec), patch.object(
                trtllm_gen, "_prepare_cg_prefill_kernel", s_pre
            ):
                impl.prepare_cuda_graph(replay)
            torch.cuda.synchronize()
            self.assertEqual((s_spec.calls, s_pre.calls), (exp_spec, exp_pre))


class FlashInferTRTLLMRaggedShortPrefillTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available() or not is_sm10x():
            raise SkipTest("FlashInferTRTLLM requires SM10x Blackwell")
        self.device = torch.device("cuda")
        set_seed(2026)

    def test_ragged_short_prefill_uses_decode_kernel_and_matches_context(self):
        import flashinfer

        cfg = AttentionConfigs()
        cfg.head_num, cfg.kv_head_num, cfg.size_per_head = 16, 2, 256
        cfg.tokens_per_block, cfg.kernel_tokens_per_block = 64, 64
        cfg.kv_cache_dtype, cfg.use_mla, cfg.is_causal, cfg.q_scaling = KvCacheDataType.FP8, False, True, 1.0
        kv = LayerKVCache()
        kv.kv_cache_base = (torch.rand(512, 2, 2, 64, 256, dtype=torch.bfloat16, device=self.device) * 2 - 1).to(torch.float8_e4m3fn)
        op = FlashInferTRTLLMPrefillOp(cfg)
        params = op.prepare(gen_attention_inputs(64, 512, input_lengths=[5, 2, 1, 4]))
        q = torch.rand(12, 16, 256, dtype=torch.bfloat16, device=self.device) * 2 - 1
        with patch.object(flashinfer.decode, "trtllm_batch_decode_with_kv_cache", wraps=flashinfer.decode.trtllm_batch_decode_with_kv_cache) as spy_dec:
            out_short = op.forward(q, kv, params)
            self.assertEqual(spy_dec.call_count, 1)
        out_ctx = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q.to(torch.float8_e4m3fn), kv_cache=kv.kv_cache_base, workspace_buffer=op.workspace_buffer,
            block_tables=params.block_tables, seq_lens=params.seq_lens, max_q_len=params.max_q_len, max_kv_len=params.max_kv_len,
            bmm1_scale=op.scaling, bmm2_scale=1.0, batch_size=params.batch_size, cum_seq_lens_q=params.cu_seqlens,
            cum_seq_lens_kv=params.cu_kv_seqlens, window_left=-1, sinks=None, out_dtype=torch.bfloat16,
        ).view(-1, 16 * 256)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_short, out_ctx, atol=0.04, rtol=0.04)


class FlashInferTRTLLMDraftPrefillRoutingTest(TestCase):
    def test_spec_decode_op_routing_and_request_lanes(self):
        cfg = AttentionConfigs()
        cfg.head_num, cfg.kv_head_num, cfg.size_per_head = 24, 4, 256
        cfg.tokens_per_block, cfg.kernel_tokens_per_block, cfg.is_causal, cfg.q_scaling = 64, 64, True, 1.0
        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ), patch.object(trtllm_gen, "get_trt_workspace_buffer", return_value=torch.empty(0)):
            dec_op, pre_op = FlashInferTRTLLMDecodeOp(cfg), FlashInferTRTLLMPrefillOp(cfg)
            inp = SimpleNamespace(
                is_prefill=True, is_cuda_graph=True, is_target_verify=False,
                input_lengths=torch.tensor([5, 5, 5, 5], dtype=torch.int32), input_lengths_host=None,
                kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
            )
            self.assertFalse(dec_op.support(inp))
            self.assertTrue(pre_op.support(inp))
            inp.is_target_verify = True
            self.assertTrue(dec_op.support(inp))
        from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel

        self.assertTrue(Qwen3NextMTPModel.cuda_graph_draft_prefill_uses_request_lanes(None))


class FusedRopeFp8KvCacheTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available() or not is_sm10x():
            raise SkipTest("FlashInferTRTLLM requires SM10x Blackwell")
        self.device = torch.device("cuda")
        set_seed(2026)

    @staticmethod
    def _make_cfg() -> AttentionConfigs:
        cfg = AttentionConfigs()
        cfg.head_num, cfg.kv_head_num, cfg.size_per_head = 24, 4, 256
        cfg.tokens_per_block, cfg.kernel_tokens_per_block = 64, 64
        cfg.kv_cache_dtype, cfg.dtype, cfg.use_mla, cfg.is_causal = KvCacheDataType.FP8, torch.bfloat16, False, True
        cfg.q_scaling, cfg.need_rope_kv_cache, cfg.max_seq_len = 1.0, True, 8192
        rope = RopeConfig()
        rope.style, rope.dim, rope.base, rope.scale, rope.is_neox_style = RopeStyle.Mrope, 64, 10000000, 1.0, True
        rope.mrope_dim1, rope.mrope_dim2, rope.mrope_dim3, rope.mrope_interleaved, rope.index_factor = 11, 11, 10, True, 3
        cfg.rope_config = rope
        return cfg

    def test_fused_rope_fp8_kvcache_matches_reference_decode_verify_prefill(self):
        cfg = self._make_cfg()
        for mode, in_lens, seq_lens, pfx_lens, is_pre, uni_q in (
            ("decode", [1, 1, 1], [7, 130, 511], [], False, 1),
            ("verify", [4, 4], [0, 0], [12, 195], True, 4),
            ("prefill", [5, 3], [0, 0], [7, 128], True, 0),
        ):
            with self.subTest(mode=mode):
                tot, cols, bs = sum(in_lens), (cfg.head_num + 2 * cfg.kv_head_num) * cfg.size_per_head, len(in_lens)
                qkv = torch.randn((tot, cols), dtype=torch.bfloat16, device=self.device) * 0.5
                kv_ref = torch.zeros((32, 2, 4, 64, 256), dtype=torch.float8_e4m3fn, device=self.device)
                kv_fused = torch.zeros_like(kv_ref)
                lkv = LayerKVCache()
                lkv.kv_cache_base, lkv.kv_scale_base = kv_ref, torch.ones((32, 2, 4, 64), dtype=torch.float32, device=self.device)
                bt = torch.arange(bs * 8, dtype=torch.int32, device=self.device).view(bs, 8) + 1
                ai = PyAttentionInputs()
                ai.is_prefill, ai.is_target_verify = is_pre, mode == "verify"
                ai.input_lengths = torch.tensor(in_lens, dtype=torch.int32)
                if is_pre:
                    ai.prefix_lengths = torch.tensor(pfx_lens, dtype=torch.int32, device=self.device)
                    cu_q = [0]
                    for x in in_lens:
                        cu_q.append(cu_q[-1] + x)
                    ai.cu_seqlens = torch.tensor(cu_q, dtype=torch.int32)
                    ai.cu_seqlens_device = ai.cu_seqlens.cuda()
                    ai.padding_offset = torch.zeros(tot, dtype=torch.int32, device=self.device)
                    ai.combo_position_ids = torch.randint(0, 512, (tot * 3,), dtype=torch.int32, device=self.device)
                    ref_op = FusedRopeKVCachePrefillOpQOut(cfg)
                    seq_t, cu_t = ai.prefix_lengths, (ai.cu_seqlens_device if uni_q == 0 else None)
                else:
                    ai.sequence_lengths = torch.tensor(seq_lens, dtype=torch.int32)
                    ai.sequence_lengths_plus_1_device = ai.sequence_lengths.cuda() + 1
                    ai.decode_cu_seqlens_device = torch.arange(bs + 1, dtype=torch.int32, device=self.device)
                    ai.prefix_lengths = torch.empty(0, dtype=torch.int32)
                    ai.combo_position_ids = torch.randint(0, 512, (tot,), dtype=torch.int32, device=self.device).repeat_interleave(3)
                    ref_op = FusedRopeKVCacheDecodeOp(cfg)
                    seq_t, cu_t = ai.sequence_lengths.cuda(), None
                ai.kv_cache_kernel_block_id, ai.kv_cache_kernel_block_id_device, ai.dtype = bt.cpu(), bt, get_typemeta(qkv)
                q_ref = ref_op.forward(qkv, lkv, ref_op.prepare(ai)).to(torch.float8_e4m3fn)
                rc = cfg.rope_config
                q_fused = rtp_llm_ops.fused_rope_fp8_kvcache(
                    qkv, kv_fused, bt, seq_t, cu_t, ai.combo_position_ids, None,
                    cfg.head_num, cfg.kv_head_num, cfg.size_per_head, cfg.kernel_tokens_per_block,
                    is_pre, uni_q, int(rc.style), rc.dim, float(rc.base), float(rc.scale), int(rc.offset),
                    int(rc.index_factor), int(rc.mrope_dim1), int(rc.mrope_dim2), int(rc.mrope_dim3), bool(rc.mrope_interleaved),
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(q_fused.float(), q_ref.float(), atol=0.25, rtol=0.125)
                torch.testing.assert_close(kv_fused.float(), kv_ref.float(), atol=0.125, rtol=0.125)


class FlashInferTRTLLMSupportAndPrepareSyncTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        self.device = torch.device("cuda")

    @staticmethod
    def _make_config() -> AttentionConfigs:
        cfg = AttentionConfigs()
        cfg.head_num, cfg.kv_head_num, cfg.size_per_head = 24, 4, 256
        cfg.tokens_per_block, cfg.kernel_tokens_per_block = 64, 64
        cfg.use_mla, cfg.is_causal, cfg.q_scaling, cfg.dtype = False, True, 1.0, torch.bfloat16
        return cfg

    def test_support_cache_no_workspace_and_spec_q_bounds(self):
        cfg = self._make_config()
        cuda_in = torch.tensor([5, 5, 5, 5], dtype=torch.int32, device=self.device)
        ai = SimpleNamespace(
            is_prefill=True, is_cuda_graph=False, is_target_verify=False,
            input_lengths=cuda_in, input_lengths_host=None, kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
        )
        with patch.object(trtllm_gen, "is_blackwell", return_value=True), patch.object(
            trtllm_gen, "is_sm12x", return_value=False
        ), patch.object(trtllm_gen, "get_trt_workspace_buffer", side_effect=AssertionError("no workspace")):
            self.assertTrue(FlashInferTRTLLMSpecDecodeImpl.support(cfg, ai))
            with patch.object(torch, "stack", side_effect=AssertionError("cached")):
                self.assertTrue(FlashInferTRTLLMSpecDecodeImpl.support(cfg, ai))
            cuda_in.fill_(16)
            self.assertFalse(FlashInferTRTLLMSpecDecodeImpl.support(cfg, ai))
            for q_len, exp in ((9, True), (15, True), (16, False)):
                spec_in = SimpleNamespace(
                    is_prefill=True, is_cuda_graph=True, is_target_verify=True,
                    input_lengths=torch.full((4,), q_len, dtype=torch.int32, device=self.device),
                    input_lengths_host=None, kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
                )
                self.assertEqual(FlashInferTRTLLMSpecDecodeImpl.support(cfg, spec_in), exp)

    def test_prepare_mixed_devices_empty_prefill_and_rope_none(self):
        cfg = self._make_config()
        pre_op, dec_op = FlashInferTRTLLMPrefillOp(cfg), FlashInferTRTLLMDecodeOp(cfg)
        mixed = PyAttentionInputs()
        mixed.is_prefill, mixed.is_cuda_graph = True, False
        mixed.input_lengths = torch.tensor([32, 48], dtype=torch.int32, device=self.device)
        mixed.prefix_lengths = torch.tensor([64, 128], dtype=torch.int32)
        mixed.kv_cache_kernel_block_id_device = torch.zeros((2, 4), dtype=torch.int32, device=self.device)
        p = pre_op.prepare(mixed)
        self.assertEqual((p.max_q_len, p.max_kv_len), (48, 176))
        empty = PyAttentionInputs()
        empty.is_prefill = True
        empty.input_lengths = torch.empty(0, dtype=torch.int32, device=self.device)
        empty.prefix_lengths = torch.empty(0, dtype=torch.int32, device=self.device)
        empty.kv_cache_kernel_block_id_device = torch.empty((0, 1), dtype=torch.int32, device=self.device)
        empty.dtype = get_typemeta(torch.empty(0, dtype=torch.bfloat16, device=self.device))
        self.assertEqual(dec_op.prepare(empty).batch_size, 0)
        impl = FlashInferTRTLLMDecodeImpl.__new__(FlashInferTRTLLMDecodeImpl)
        impl.need_rope_kv_cache, impl._cg, impl.rope_kvcache_impl = True, SimpleNamespace(N=4), None
        self.assertIsNone(impl._get_fusable_rope_seq_lens_buffer())


if __name__ == "__main__":
    main()
