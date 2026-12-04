import unittest
from unittest.mock import patch

import torch

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import ModelOptFp4Config, W4a8Mxfp4QuantConfig
from rtp_llm.model_loader.ffn_weight import FfnWeight
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.per_group_fp4_quant_weight import W4a8Mxfp4Weight
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.qwen3_next.qwen3_next_weight import Qwen35DenseWeight
from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextAttention
from rtp_llm.ops import HWKernelConfig, HybridAttentionType, ParallelismConfig
from rtp_llm.utils.model_weight import W


class Qwen3NextHybridQuantTest(unittest.TestCase):
    @staticmethod
    def _hybrid_w4a8_config() -> W4a8Mxfp4QuantConfig:
        return W4a8Mxfp4QuantConfig(
            bits=4,
            group_size=32,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules={"*down_proj*", "*self_attn.o_proj*", "*linear_attn.out_proj*", "*in_proj_a*", "*in_proj_b*", "*conv1d*", "lm_head*", "mtp.*", "*visual*"},
        )

    def test_try_fuse_qkv_gate_w4a8_and_hybrid_fp8_and_mixed_dtype_guard(self):
        k, qkv_n, gate_n = 256, 256, 128
        w4a8_hybrid = self._hybrid_w4a8_config()
        mopt_hybrid = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True, mixed_attention=False, hybrid_attn_quant_method="FP8_PER_BLOCK")
        plain_w4a8 = W4a8Mxfp4QuantConfig(bits=4, group_size=32, is_quanted=True)

        def _make_w4a8():
            return {
                W.attn_qkv_w: torch.randint(-127, 127, (qkv_n, k // 2), dtype=torch.int8),
                W.attn_gate_w: torch.randint(-127, 127, (gate_n, k // 2), dtype=torch.int8),
                W.attn_qkv_s: torch.randint(120, 134, (qkv_n, k // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu),
                W.attn_gate_s: torch.randint(120, 134, (gate_n, k // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu),
            }

        def _make_fp8():
            return {
                W.attn_qkv_w: torch.randn(qkv_n, k).to(torch.float8_e4m3fn),
                W.attn_gate_w: torch.randn(gate_n, k).to(torch.float8_e4m3fn),
                W.attn_qkv_s: torch.ones(qkv_n // 128, k // 128, dtype=torch.float32),
                W.attn_gate_s: torch.ones(gate_n // 128, k // 128, dtype=torch.float32),
            }

        with patch("rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used", return_value=True):
            weights = _make_w4a8()
            merged = Qwen3NextAttention._try_fuse_qkv_gate(weights, w4a8_hybrid)
            self.assertIsNotNone(merged)
            mw, ms, qs, gs = merged
            self.assertEqual((qs, gs), (qkv_n, gate_n))
            self.assertEqual((mw.shape, ms.shape, ms.dtype), ((qkv_n + gate_n, k // 2), (qkv_n + gate_n, k // 32), torch.float8_e8m0fnu))
            self.assertEqual(weights[W.attn_qkv_w].untyped_storage().data_ptr(), mw.untyped_storage().data_ptr())
            self.assertEqual(weights[W.attn_gate_w].untyped_storage().data_ptr(), mw.untyped_storage().data_ptr())
            self.assertIsNone(Qwen3NextAttention._try_fuse_qkv_gate(_make_fp8(), plain_w4a8))

        for qcfg in (w4a8_hybrid, mopt_hybrid):
            for use_e8m0 in (True, False):
                with self.subTest(qcfg=qcfg.get_method(), use_e8m0=use_e8m0), patch("rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used", return_value=use_e8m0):
                    w = _make_fp8()
                    if not use_e8m0:
                        w = {W.attn_qkv_w: w[W.attn_qkv_w].reshape(k, qkv_n), W.attn_gate_w: w[W.attn_gate_w].reshape(k, gate_n), W.attn_qkv_s: w[W.attn_qkv_s].reshape(k // 128, qkv_n // 128), W.attn_gate_s: w[W.attn_gate_s].reshape(k // 128, gate_n // 128)}
                    self.assertIsNotNone(Qwen3NextAttention._try_fuse_qkv_gate(w, qcfg))

        w4a8_s, fp8_s = _make_w4a8(), _make_fp8()
        mixed_cases = [
            {W.attn_qkv_w: w4a8_s[W.attn_qkv_w], W.attn_qkv_s: w4a8_s[W.attn_qkv_s], W.attn_gate_w: fp8_s[W.attn_gate_w], W.attn_gate_s: fp8_s[W.attn_gate_s]},
            {W.attn_qkv_w: w4a8_s[W.attn_qkv_w], W.attn_qkv_s: w4a8_s[W.attn_qkv_s], W.attn_gate_w: torch.randn(k, gate_n, dtype=torch.bfloat16)},
            {W.attn_qkv_w: fp8_s[W.attn_qkv_w], W.attn_qkv_s: fp8_s[W.attn_qkv_s], W.attn_gate_w: torch.randn(k, gate_n, dtype=torch.bfloat16)},
        ]
        for case in mixed_cases:
            qp, gp = case[W.attn_qkv_w].data_ptr(), case[W.attn_gate_w].data_ptr()
            for use_e8m0 in (True, False):
                with patch("rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used", return_value=use_e8m0):
                    self.assertIsNone(Qwen3NextAttention._try_fuse_qkv_gate(case, w4a8_hybrid))
                    self.assertEqual((case[W.attn_qkv_w].data_ptr(), case[W.attn_gate_w].data_ptr()), (qp, gp))

    def test_qwen35_dense_rec_a4_full_64_layer_weight_binding(self):
        qc, cfg, par = self._hybrid_w4a8_config(), ModelConfig(), ParallelismConfig()
        cfg.num_layers, cfg.hidden_size, cfg.inter_size = 64, 5120, 17408
        cfg.attn_config.head_num, cfg.attn_config.kv_head_num, cfg.attn_config.size_per_head = 24, 4, 256
        cfg.linear_attention_config.linear_num_key_heads, cfg.linear_attention_config.linear_num_value_heads = 16, 48
        cfg.linear_attention_config.linear_key_head_dim, cfg.linear_attention_config.linear_value_head_dim = 128, 128
        cfg.hybrid_attention_config.hybrid_attention_types = [HybridAttentionType.NONE if (i + 1) % 4 == 0 else HybridAttentionType.LINEAR for i in range(64)]
        cfg.quant_config = qc
        cfg.quant_algo.setQuantAlgo(qc.get_algo(), qc.bits, qc.group_size())
        par.tp_size, par.tp_rank = 1, 0

        wd = Qwen35DenseWeight(cfg, par, HWKernelConfig(), KVCacheConfig())
        wd.prefix = "model.language_model."
        qinfo = wd._get_weight_info().to_quant_weight_info(qc)
        for gw in qinfo.weights:
            self.assertIs(type(gw), AtomicWeight, msg=gw.name)
        self.assertEqual(len(qinfo.layer_weights), 64)
        fp8_cnt = {W.ffn_w2: 0, W.linear_attn_out_w: 0, W.attn_o_w: 0}
        w4_cnt = {W.ffn_w13: 0, W.linear_attn_qkvz_w: 0, W.attn_qkv_w: 0, W.attn_gate_w: 0}
        for lid, lw_list in enumerate(qinfo.layer_weights):
            by = {w.name: w for w in lw_list}
            self.assertIsInstance(by[W.ffn], FfnWeight)
            self.assertIsInstance(by[W.ffn].w13, W4a8Mxfp4Weight)
            self.assertIsInstance(by[W.ffn].w2, PerBlockFp8Weight)
            w4_cnt[W.ffn_w13] += 1
            fp8_cnt[W.ffn_w2] += 1
            if (lid + 1) % 4 == 0:
                self.assertIsInstance(by[W.attn_qkv_w], W4a8Mxfp4Weight)
                self.assertIsInstance(by[W.attn_gate_w], W4a8Mxfp4Weight)
                self.assertIsInstance(by[W.attn_o_w], PerBlockFp8Weight)
                w4_cnt[W.attn_qkv_w] += 1
                w4_cnt[W.attn_gate_w] += 1
                fp8_cnt[W.attn_o_w] += 1
            else:
                self.assertIsInstance(by[W.linear_attn_qkvz_w], W4a8Mxfp4Weight)
                self.assertIsInstance(by[W.linear_attn_out_w], PerBlockFp8Weight)
                self.assertNotIsInstance(by[W.linear_attn_ba_w], (W4a8Mxfp4Weight, PerBlockFp8Weight))
                w4_cnt[W.linear_attn_qkvz_w] += 1
                fp8_cnt[W.linear_attn_out_w] += 1
        self.assertEqual(fp8_cnt, {W.ffn_w2: 64, W.linear_attn_out_w: 48, W.attn_o_w: 16})
        self.assertEqual(w4_cnt, {W.ffn_w13: 64, W.linear_attn_qkvz_w: 48, W.attn_qkv_w: 16, W.attn_gate_w: 16})


if __name__ == "__main__":
    unittest.main()
