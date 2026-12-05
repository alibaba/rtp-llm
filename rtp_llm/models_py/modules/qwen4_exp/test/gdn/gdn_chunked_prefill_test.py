import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNet,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_adapter import (
    _DEFAULT_GDN_PREFILL_CHUNK_TOKENS,
    _GDN_PREFILL_CHUNK_TOKENS_ENV,
    _build_gdn_chunk_windows,
    _gdn_prefill_chunk_tokens,
    install_qwen4_gdn_backends,
)
from rtp_llm.models_py.triton_kernels.causal_conv1d import (
    prepare_causal_conv1d_metadata,
)
from rtp_llm.ops import DataType, ParallelismConfig
from rtp_llm.utils.model_weight import W


def _is_sm100_cuda() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] == 10
    )


def _build_qwen4_flashinfer_gdn(
    *,
    hidden_size: int = 512,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    head_dim: int = 128,
    conv_kernel: int = 4,
    seed: int = 123,
) -> Qwen3NextGatedDeltaNet:
    torch.manual_seed(seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    config = ModelConfig()
    config.hidden_size = hidden_size
    config.layernorm_eps = 1e-6
    lac = config.linear_attention_config
    lac.linear_num_key_heads = num_k_heads
    lac.linear_num_value_heads = num_v_heads
    lac.linear_key_head_dim = head_dim
    lac.linear_value_head_dim = head_dim
    lac.linear_conv_kernel_dim = conv_kernel
    lac.ssm_state_dtype = DataType.TYPE_FP32
    lac.conv_state_dtype = DataType.TYPE_BF16

    key_dim = num_k_heads * head_dim
    val_dim = num_v_heads * head_dim
    qkv_dim = 2 * key_dim + val_dim
    weights = {
        W.linear_attn_qkvz_w: (
            torch.randn(hidden_size, qkv_dim + val_dim, device=device, dtype=dtype)
            * 0.02
        ).contiguous(),
        W.linear_attn_ba_w: (
            torch.randn(hidden_size, 2 * num_v_heads, device=device, dtype=dtype) * 0.02
        ).contiguous(),
        W.linear_attn_conv1d_w: (
            torch.randn(qkv_dim, conv_kernel, device=device, dtype=dtype) * 0.1
        ).contiguous(),
        W.linear_attn_dt_b: torch.randn(num_v_heads, device=device, dtype=torch.float32)
        * 0.1,
        W.linear_attn_alog: torch.randn(num_v_heads, device=device, dtype=torch.float32)
        * 0.1
        - 1.0,
        W.linear_attn_norm_w: torch.ones(head_dim, device=device, dtype=dtype),
        W.linear_attn_out_w: (
            torch.randn(val_dim, hidden_size, device=device, dtype=dtype) * 0.02
        ).contiguous(),
    }
    parallelism_config = ParallelismConfig()
    parallelism_config.tp_size = 1
    parallelism_config.dp_size = 1
    parallelism_config.ep_size = 1
    parallelism_config.world_size = 1
    gdn = Qwen3NextGatedDeltaNet(
        lac,
        parallelism_config,
        weights,
        config.layernorm_eps,
        norm_activation="sigmoid",
    )
    with patch.dict(os.environ, {"QWEN4_GDN_BACKEND": "flashinfer"}):
        install_qwen4_gdn_backends(gdn)
    return gdn


def _make_prefill_case(
    gdn: Qwen3NextGatedDeltaNet,
    hidden_size: int,
    lengths: list[int],
    prefixes: list[int],
    *,
    sparse_intermediate: bool = False,
    seed: int = 456,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    page_size = 128
    max_pages = max(
        (pref + length + page_size - 1) // page_size
        for pref, length in zip(prefixes, lengths)
    )
    block_map = torch.zeros((len(lengths), max_pages), dtype=torch.int32)
    next_block = 1
    allocated_blocks: list[int] = []
    prefix_blocks: list[int] = []
    for req_idx, (pref, length) in enumerate(zip(prefixes, lengths)):
        total_pages = (pref + length + page_size - 1) // page_size
        pref_pages = pref // page_size
        for p in range(total_pages):
            is_prefix_tail = pref_pages > 0 and p == pref_pages - 1
            is_final_page = p == total_pages - 1
            if not sparse_intermediate or is_prefix_tail or is_final_page:
                block_map[req_idx, p] = next_block
                allocated_blocks.append(next_block)
                if is_prefix_tail:
                    prefix_blocks.append(next_block)
                next_block += 1

    converter = gdn.prefill_gdn.linear_cache_converter
    cache_bytes_per_block = converter.block_size_bytes
    assert cache_bytes_per_block % 2 == 0
    kv_cache_base = torch.zeros(
        (next_block, cache_bytes_per_block // 2), device=device, dtype=torch.bfloat16
    )
    # Seed non-zero initial conv + SSM states for any prefix pages.
    if prefix_blocks:
        flat = kv_cache_base.reshape(next_block, -1)
        conv_states = gdn.prefill_gdn._get_conv_states(flat)
        ssm_states = gdn.prefill_gdn._get_ssm_states(flat)
        for blk in prefix_blocks:
            conv_states[blk].copy_(torch.randn_like(conv_states[blk]) * 0.25)
            ssm_states[blk].copy_(torch.randn_like(ssm_states[blk]) * 0.05)

    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    cu_dev = torch.tensor(cu, dtype=torch.int32, device=device)
    inputs = SimpleNamespace(
        is_prefill=True,
        is_cuda_graph=False,
        is_target_verify=False,
        input_lengths=torch.tensor(lengths, dtype=torch.int32),
        prefix_lengths=torch.tensor(prefixes, dtype=torch.int32),
        prefix_lengths_device=torch.tensor(prefixes, dtype=torch.int32, device=device),
        cu_seqlens_device=cu_dev,
        kv_cache_kernel_block_id_device=block_map.to(device),
        cache_store_inputs=None,
        cache_store_writer=None,
    )
    hidden_states = (
        torch.randn(sum(lengths), hidden_size, device=device, dtype=torch.bfloat16)
        * 0.5
    )
    return hidden_states, kv_cache_base, inputs, allocated_blocks


class GdnChunkedPrefillUnitTest(unittest.TestCase):
    def test_env_var_validation(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(_GDN_PREFILL_CHUNK_TOKENS_ENV, None)
            self.assertEqual(
                _gdn_prefill_chunk_tokens(), _DEFAULT_GDN_PREFILL_CHUNK_TOKENS
            )
        with patch.dict(os.environ, {_GDN_PREFILL_CHUNK_TOKENS_ENV: "0"}):
            self.assertEqual(_gdn_prefill_chunk_tokens(), 0)
        with patch.dict(os.environ, {_GDN_PREFILL_CHUNK_TOKENS_ENV: "4096"}):
            self.assertEqual(_gdn_prefill_chunk_tokens(), 4096)
        for bad in ("-128", "100", "2000"):
            with patch.dict(os.environ, {_GDN_PREFILL_CHUNK_TOKENS_ENV: bad}):
                with self.assertRaises(ValueError):
                    _gdn_prefill_chunk_tokens()

    def test_build_gdn_chunk_windows_single_long_request(self):
        windows = _build_gdn_chunk_windows([5000], [0], 2048)
        self.assertEqual(
            windows,
            [
                (0, 2048, 0, 1, [2048], [0], False, True),
                (2048, 4096, 0, 1, [2048], [2048], True, True),
                (4096, 5000, 0, 1, [904], [4096], True, False),
            ],
        )

    def test_build_gdn_chunk_windows_packed_mid_request_split(self):
        windows = _build_gdn_chunk_windows([300, 4000, 200], [128, 0, 256], 2048)
        # Window 0: req0=300 (rem=1748 -> 1664 page-aligned from req1)
        # Window 1: req1 next 2048 (offset 1664..3712)
        # Window 2: req1 tail 288 (offset 3712) + req2=200
        self.assertEqual(
            windows,
            [
                (0, 1964, 0, 2, [300, 1664], [128, 0], False, True),
                (1964, 4012, 1, 2, [2048], [1664], True, True),
                (4012, 4500, 1, 3, [288, 200], [3712, 256], True, False),
            ],
        )

    def test_build_gdn_chunk_windows_subpage_remainder_starts_fresh_window(self):
        windows = _build_gdn_chunk_windows([2000, 500], [0, 0], 2048)
        self.assertEqual(
            windows,
            [
                (0, 2000, 0, 1, [2000], [0], False, False),
                (2000, 2500, 1, 2, [500], [0], False, False),
            ],
        )

    @unittest.skipUnless(_is_sm100_cuda(), "SM100/SM103 CUDA GPU required")
    def test_chunked_prefill_parity_dense_and_sparse_block_map(self):
        hidden_size = 512
        gdn = _build_qwen4_flashinfer_gdn(hidden_size=hidden_size)
        cases = [
            ("single_dense", [6000], [0], False, 2048),
            ("packed_prefix_dense", [300, 5000, 450], [128, 256, 0], False, 2048),
            ("packed_prefix_sparse", [300, 5000, 450], [128, 256, 0], True, 2048),
        ]
        for name, lengths, prefixes, sparse, chunk_tokens in cases:
            with self.subTest(case=name):
                hidden, init_cache, inputs, allocated = _make_prefill_case(
                    gdn, hidden_size, lengths, prefixes, sparse_intermediate=sparse
                )
                ref_cache = init_cache.clone()
                ref_kv = SimpleNamespace(
                    kv_cache_base=ref_cache, seq_size_per_block=128
                )
                ref_meta = Qwen3NextMetadata(
                    prefill_conv1d_meta=prepare_causal_conv1d_metadata(
                        query_start_loc=inputs.cu_seqlens_device, device=hidden.device
                    ),
                )
                with patch.dict(os.environ, {_GDN_PREFILL_CHUNK_TOKENS_ENV: "0"}):
                    ref_out = gdn(hidden, None, ref_kv, inputs, ref_meta)

                chunk_cache = init_cache.clone()
                chunk_kv = SimpleNamespace(
                    kv_cache_base=chunk_cache, seq_size_per_block=128
                )
                chunk_meta = Qwen3NextMetadata(
                    prefill_conv1d_meta=prepare_causal_conv1d_metadata(
                        query_start_loc=inputs.cu_seqlens_device, device=hidden.device
                    ),
                )
                with patch.dict(
                    os.environ, {_GDN_PREFILL_CHUNK_TOKENS_ENV: str(chunk_tokens)}
                ):
                    plan = gdn.prefill_gdn.get_chunk_plan(
                        hidden, inputs, chunk_kv, chunk_meta
                    )
                    self.assertIsNotNone(plan)
                    self.assertGreater(len(plan), 1)
                    chunk_out = gdn(hidden, None, chunk_kv, inputs, chunk_meta)

                torch.testing.assert_close(chunk_out, ref_out, atol=2e-2, rtol=2e-2)
                ref_flat = ref_cache.reshape(ref_cache.shape[0], -1)
                chunk_flat = chunk_cache.reshape(chunk_cache.shape[0], -1)
                ref_conv = gdn.prefill_gdn._get_conv_states(ref_flat)
                chunk_conv = gdn.prefill_gdn._get_conv_states(chunk_flat)
                ref_ssm = gdn.prefill_gdn._get_ssm_states(ref_flat)
                chunk_ssm = gdn.prefill_gdn._get_ssm_states(chunk_flat)
                for blk in allocated:
                    torch.testing.assert_close(
                        chunk_conv[blk], ref_conv[blk], atol=0.0, rtol=0.0
                    )
                    torch.testing.assert_close(
                        chunk_ssm[blk], ref_ssm[blk], atol=2e-3, rtol=2e-3
                    )


if __name__ == "__main__":
    unittest.main()
