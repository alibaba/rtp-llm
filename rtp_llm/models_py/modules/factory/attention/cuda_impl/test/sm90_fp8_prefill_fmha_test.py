"""CPU + H20 SM90 GPU unit tests for SM90 FP8 ragged prefill FMHA."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha, sm90_fp8_prefill_fmha, trt
from rtp_llm.ops import AttentionConfigs, FMHAConfig, KvCacheDataType, RopeStyle


def _make_cfg(head_num: int = 6, kv_head_num: int = 1, head_dim: int = 256) -> AttentionConfigs:
    cfg = AttentionConfigs()
    cfg.dtype, cfg.kv_cache_dtype, cfg.is_causal, cfg.q_scaling, cfg.softmax_extra_scale = torch.bfloat16, KvCacheDataType.BASE, True, 1.0, 1.0
    cfg.head_num, cfg.kv_head_num, cfg.size_per_head, cfg.kernel_tokens_per_block = head_num, kv_head_num, head_dim, 64
    cfg.use_mla, cfg.sliding_window, cfg.use_logn_attn, cfg.rope_config.style = False, 0, False, RopeStyle.No
    return cfg


def _make_inputs(seq_lens: list[int], device: str | torch.device = "cpu") -> SimpleNamespace:
    inp = torch.tensor(seq_lens, dtype=torch.int32)
    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
    if seq_lens:
        torch.cumsum(inp.to(device=device), dim=0, out=cu[1:])
    return SimpleNamespace(
        is_prefill=True, is_cuda_graph=False, input_lengths=inp, prefix_lengths=torch.zeros(len(seq_lens), dtype=torch.int32),
        cu_seqlens_device=cu, sequence_lengths=torch.empty(0, dtype=torch.int32),
        kv_cache_kernel_block_id=torch.empty(0, dtype=torch.int32), kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
    )


class TestSM90FP8Prefill(unittest.TestCase):
    def test_gating_and_impl_routing(self):
        cfg, inputs = _make_cfg(), _make_inputs([4096])
        fmha_off, fmha_on = FMHAConfig(), FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True
        with (
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(sm90_fp8_prefill_fmha, "BatchPrefillWithRaggedKVCacheWrapper", mock.MagicMock()),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            self.assertFalse(sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(cfg, inputs, fmha_off))
            self.assertTrue(sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(cfg, inputs, fmha_on))
            self.assertFalse(sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(cfg, _make_inputs([1024]), fmha_on))
            mock_bf16, mock_fp8 = mock.MagicMock(), mock.MagicMock()
            with (
                mock.patch.object(trt, "TRTLLMFMHAv2PrefillOp", return_value=mock_bf16),
                mock.patch.object(trt, "FusedRopeKVCachePrefillOpQKVOut"),
                mock.patch.object(trt.common, "create_write_cache_store_impl", return_value=None),
                mock.patch.object(trt.common, "apply_write_cache_store"),
                mock.patch.object(trt, "SM90FP8RaggedPrefillOp", return_value=mock_fp8) as fp8_cls,
                mock.patch.object(py_flashinfer_mha, "PyFlashinferPrefillAttnOp", return_value=mock_bf16),
                mock.patch.object(py_flashinfer_mha, "KVCacheWriteOp"),
                mock.patch.object(py_flashinfer_mha, "SM90FP8RaggedPrefillOp", return_value=mock_fp8),
            ):
                qkv = torch.empty(4096, 8 * 256, dtype=torch.bfloat16)
                trt.FlashInferTRTLLMFMHAv2PrefillImpl(cfg, inputs, fmha_config=fmha_off).forward(qkv, None, layer_idx=0)
                fp8_cls.assert_not_called()
                trt.FlashInferTRTLLMFMHAv2PrefillImpl(cfg, inputs, fmha_config=fmha_on).forward(qkv, None, layer_idx=0)
                self.assertEqual(mock_fp8.forward.call_count, 1)
                py_flashinfer_mha.PyFlashinferPrefillImpl(cfg, inputs, fmha_config=fmha_on).forward(qkv, None, layer_idx=0)
                self.assertEqual(mock_fp8.forward_qkv.call_count, 1)
        with mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=False):
            self.assertFalse(sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(cfg, inputs, fmha_on))

    def test_sm90_fp8_ragged_prefill_parity(self):
        if not torch.cuda.is_available() or not sm90_fp8_prefill_fmha.is_sm90():
            self.skipTest("Requires SM90 CUDA GPU")
        dev = torch.device("cuda", torch.cuda.current_device())
        for head_num, kv_head_num, head_dim, seq_lens in ((6, 1, 256, [2048, 512]), (16, 4, 128, [2048])):
            cfg, total = _make_cfg(head_num=head_num, kv_head_num=kv_head_num, head_dim=head_dim), sum(seq_lens)
            q = torch.randn(total, head_num, head_dim, dtype=torch.bfloat16, device=dev)
            k = torch.randn(total, kv_head_num, head_dim, dtype=torch.bfloat16, device=dev)
            v = torch.randn(total, kv_head_num, head_dim, dtype=torch.bfloat16, device=dev)
            q[:, 1, :] = 0.0
            op = sm90_fp8_prefill_fmha.SM90FP8RaggedPrefillOp(cfg)
            op.prepare(_make_inputs(seq_lens, device=dev))
            out_qkv = op.forward_qkv(q, k, v)
            out_packed = op.forward(torch.cat([q.reshape(total, -1), k.reshape(total, -1), v.reshape(total, -1)], dim=-1)).reshape(total, head_num, head_dim)
            torch.testing.assert_close(out_packed, out_qkv, atol=0, rtol=0)
            ref, off = [], 0
            for s in seq_lens:
                ref.append(F.scaled_dot_product_attention(q[off : off + s].unsqueeze(0).transpose(1, 2), k[off : off + s].unsqueeze(0).transpose(1, 2), v[off : off + s].unsqueeze(0).transpose(1, 2), is_causal=True, enable_gqa=(head_num != kv_head_num)).transpose(1, 2).squeeze(0))
                off += s
            self.assertGreater(F.cosine_similarity(out_qkv.float().flatten(), torch.cat(ref).float().flatten(), dim=0).item(), 0.995)


if __name__ == "__main__":
    unittest.main()
