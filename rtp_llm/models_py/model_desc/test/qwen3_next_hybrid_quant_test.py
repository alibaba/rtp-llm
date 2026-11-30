import unittest
from unittest.mock import patch

import torch

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import (
    ModelOptFp4Config,
    QuantizationConfig,
    W4a8Mxfp4QuantConfig,
)
from rtp_llm.model_loader.ffn_weight import FfnWeight
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.per_group_fp4_quant_weight import (
    PerGroupFp4Weight,
    W4a8Mxfp4Weight,
)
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
            exclude_modules={
                "*down_proj*",
                "*self_attn.o_proj*",
                "*linear_attn.out_proj*",
                "*in_proj_a*",
                "*in_proj_b*",
                "*conv1d*",
                "lm_head*",
                "mtp.*",
                "*visual*",
            },
        )

    def test_try_fuse_qkv_gate_w4a8_and_hybrid_fp8_and_mixed_dtype_guard(self):
        k = 256
        qkv_n = 256
        gate_n = 128

        w4a8_hybrid = self._hybrid_w4a8_config()
        mopt_hybrid = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            mixed_attention=False,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
        )
        plain_w4a8 = W4a8Mxfp4QuantConfig(bits=4, group_size=32, is_quanted=True)

        def _make_w4a8_weights():
            qkv_w = torch.randint(-127, 127, (qkv_n, k // 2), dtype=torch.int8)
            gate_w = torch.randint(-127, 127, (gate_n, k // 2), dtype=torch.int8)
            qkv_s = torch.randint(120, 134, (qkv_n, k // 32), dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )
            gate_s = torch.randint(120, 134, (gate_n, k // 32), dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )
            return {
                W.attn_qkv_w: qkv_w,
                W.attn_gate_w: gate_w,
                W.attn_qkv_s: qkv_s,
                W.attn_gate_s: gate_s,
            }

        def _make_fp8_weights():
            qkv_w = torch.randn(qkv_n, k).to(torch.float8_e4m3fn)
            gate_w = torch.randn(gate_n, k).to(torch.float8_e4m3fn)
            qkv_s = torch.ones(qkv_n // 128, k // 128, dtype=torch.float32)
            gate_s = torch.ones(gate_n // 128, k // 128, dtype=torch.float32)
            return {
                W.attn_qkv_w: qkv_w,
                W.attn_gate_w: gate_w,
                W.attn_qkv_s: qkv_s,
                W.attn_gate_s: gate_s,
            }

        # 1. Both W4A8_MXFP4 under SM100 DeepGEMM -> fuses cleanly.
        with patch(
            "rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used",
            return_value=True,
        ):
            weights = _make_w4a8_weights()
            merged = Qwen3NextAttention._try_fuse_qkv_gate(weights, w4a8_hybrid)
            self.assertIsNotNone(merged)
            merged_w, merged_s, qkv_sz, gate_sz = merged
            self.assertEqual((qkv_sz, gate_sz), (qkv_n, gate_n))
            self.assertEqual(merged_w.shape, (qkv_n + gate_n, k // 2))
            self.assertEqual(merged_s.shape, (qkv_n + gate_n, k // 32))
            self.assertEqual(merged_s.dtype, torch.float8_e8m0fnu)
            self.assertEqual(
                weights[W.attn_qkv_w].untyped_storage().data_ptr(),
                merged_w.untyped_storage().data_ptr(),
            )
            self.assertEqual(
                weights[W.attn_gate_w].untyped_storage().data_ptr(),
                merged_w.untyped_storage().data_ptr(),
            )

        # 2. Both FP8_PER_BLOCK under hybrid W4A8 or hybrid ModelOpt (SM100 & SM90).
        for qcfg in (w4a8_hybrid, mopt_hybrid):
            for use_e8m0 in (True, False):
                with (
                    self.subTest(qcfg=qcfg.get_method(), use_e8m0=use_e8m0),
                    patch(
                        "rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used",
                        return_value=use_e8m0,
                    ),
                ):
                    weights = _make_fp8_weights()
                    if not use_e8m0:
                        # Non-E8M0 path reshapes [N, K] -> [K, N] and [sn, sk] -> [sk, sn].
                        weights[W.attn_qkv_w] = weights[W.attn_qkv_w].reshape(k, qkv_n)
                        weights[W.attn_gate_w] = weights[W.attn_gate_w].reshape(
                            k, gate_n
                        )
                        weights[W.attn_qkv_s] = weights[W.attn_qkv_s].reshape(
                            k // 128, qkv_n // 128
                        )
                        weights[W.attn_gate_s] = weights[W.attn_gate_s].reshape(
                            k // 128, gate_n // 128
                        )
                    merged = Qwen3NextAttention._try_fuse_qkv_gate(weights, qcfg)
                    self.assertIsNotNone(merged)

        # 3. Non-hybrid W4A8_MXFP4 must reject FP8 weights.
        with patch(
            "rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used",
            return_value=True,
        ):
            self.assertIsNone(
                Qwen3NextAttention._try_fuse_qkv_gate(_make_fp8_weights(), plain_w4a8)
            )

        # 4. Mixed dtype guards: never fuse W4A8 + FP8 or W4A8/FP8 + BF16,
        # and leave caller's weights dict unmodified.
        w4a8_sample = _make_w4a8_weights()
        fp8_sample = _make_fp8_weights()
        mixed_cases = [
            {
                W.attn_qkv_w: w4a8_sample[W.attn_qkv_w],
                W.attn_qkv_s: w4a8_sample[W.attn_qkv_s],
                W.attn_gate_w: fp8_sample[W.attn_gate_w],
                W.attn_gate_s: fp8_sample[W.attn_gate_s],
            },
            {
                W.attn_qkv_w: fp8_sample[W.attn_qkv_w],
                W.attn_qkv_s: fp8_sample[W.attn_qkv_s],
                W.attn_gate_w: w4a8_sample[W.attn_gate_w],
                W.attn_gate_s: w4a8_sample[W.attn_gate_s],
            },
            {
                W.attn_qkv_w: w4a8_sample[W.attn_qkv_w],
                W.attn_qkv_s: w4a8_sample[W.attn_qkv_s],
                W.attn_gate_w: torch.randn(k, gate_n, dtype=torch.bfloat16),
            },
            {
                W.attn_qkv_w: fp8_sample[W.attn_qkv_w],
                W.attn_qkv_s: fp8_sample[W.attn_qkv_s],
                W.attn_gate_w: torch.randn(k, gate_n, dtype=torch.bfloat16),
            },
        ]
        for idx, case in enumerate(mixed_cases):
            orig_qkv_ptr = case[W.attn_qkv_w].data_ptr()
            orig_gate_ptr = case[W.attn_gate_w].data_ptr()
            for use_e8m0 in (True, False):
                with (
                    self.subTest(case_idx=idx, use_e8m0=use_e8m0),
                    patch(
                        "rtp_llm.models_py.model_desc.qwen3_next.is_deep_gemm_e8m0_used",
                        return_value=use_e8m0,
                    ),
                ):
                    self.assertIsNone(
                        Qwen3NextAttention._try_fuse_qkv_gate(case, w4a8_hybrid)
                    )
                    self.assertEqual(case[W.attn_qkv_w].data_ptr(), orig_qkv_ptr)
                    self.assertEqual(case[W.attn_gate_w].data_ptr(), orig_gate_ptr)

    def test_qwen35_dense_rec_a4_full_64_layer_weight_binding(self):
        qc = self._hybrid_w4a8_config()
        model_cfg = ModelConfig()
        model_cfg.num_layers = 64
        model_cfg.hidden_size = 5120
        model_cfg.inter_size = 17408
        model_cfg.attn_config.head_num = 24
        model_cfg.attn_config.kv_head_num = 4
        model_cfg.attn_config.size_per_head = 256
        model_cfg.linear_attention_config.linear_num_key_heads = 16
        model_cfg.linear_attention_config.linear_num_value_heads = 48
        model_cfg.linear_attention_config.linear_key_head_dim = 128
        model_cfg.linear_attention_config.linear_value_head_dim = 128
        model_cfg.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE if (i + 1) % 4 == 0 else HybridAttentionType.LINEAR
            for i in range(64)
        ]
        model_cfg.quant_config = qc
        model_cfg.quant_algo.setQuantAlgo(qc.get_algo(), qc.bits, qc.group_size())

        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0

        weight_deploy = Qwen35DenseWeight(
            model_cfg, par, HWKernelConfig(), KVCacheConfig()
        )
        weight_deploy.prefix = "model.language_model."
        raw_info = weight_deploy._get_weight_info()
        quant_info = raw_info.to_quant_weight_info(qc)

        # Globals stay unquantized BF16 atomic weights.
        for gw in quant_info.weights:
            self.assertIs(type(gw), AtomicWeight, msg=gw.name)

        self.assertEqual(len(quant_info.layer_weights), 64)
        fp8_protected_counts = {W.ffn_w2: 0, W.linear_attn_out_w: 0, W.attn_o_w: 0}
        w4a8_counts = {
            W.ffn_w13: 0,
            W.linear_attn_qkvz_w: 0,
            W.attn_qkv_w: 0,
            W.attn_gate_w: 0,
        }

        for layer_id, lw_list in enumerate(quant_info.layer_weights):
            by_name = {w.name: w for w in lw_list}
            ffn = by_name[W.ffn]
            self.assertIsInstance(ffn, FfnWeight)
            self.assertIsInstance(
                ffn.w13, W4a8Mxfp4Weight, msg=f"layer {layer_id} gate_up"
            )
            self.assertIsInstance(
                ffn.w2,
                PerBlockFp8Weight,
                msg=f"layer {layer_id} down_proj fell back from PerBlockFp8Weight",
            )
            self.assertEqual(ffn.w2.group_size, 128)
            w4a8_counts[W.ffn_w13] += 1
            fp8_protected_counts[W.ffn_w2] += 1

            if (layer_id + 1) % 4 == 0:
                self.assertIsInstance(by_name[W.attn_qkv_w], W4a8Mxfp4Weight)
                self.assertIsInstance(by_name[W.attn_gate_w], W4a8Mxfp4Weight)
                self.assertIsInstance(
                    by_name[W.attn_o_w],
                    PerBlockFp8Weight,
                    msg=f"layer {layer_id} o_proj fell back from PerBlockFp8Weight",
                )
                self.assertEqual(by_name[W.attn_o_w].group_size, 128)
                w4a8_counts[W.attn_qkv_w] += 1
                w4a8_counts[W.attn_gate_w] += 1
                fp8_protected_counts[W.attn_o_w] += 1
            else:
                self.assertIsInstance(by_name[W.linear_attn_qkvz_w], W4a8Mxfp4Weight)
                self.assertIsInstance(
                    by_name[W.linear_attn_out_w],
                    PerBlockFp8Weight,
                    msg=f"layer {layer_id} linear_attn.out_proj fell back from PerBlockFp8Weight",
                )
                self.assertEqual(by_name[W.linear_attn_out_w].group_size, 128)
                self.assertNotIsInstance(
                    by_name[W.linear_attn_ba_w], (W4a8Mxfp4Weight, PerBlockFp8Weight)
                )
                w4a8_counts[W.linear_attn_qkvz_w] += 1
                fp8_protected_counts[W.linear_attn_out_w] += 1

        self.assertEqual(
            fp8_protected_counts,
            {W.ffn_w2: 64, W.linear_attn_out_w: 48, W.attn_o_w: 16},
        )
        self.assertEqual(
            w4a8_counts,
            {
                W.ffn_w13: 64,
                W.linear_attn_qkvz_w: 48,
                W.attn_qkv_w: 16,
                W.attn_gate_w: 16,
            },
        )

    def test_modelopt_nvfp4_presets_weight_binding(self):
        preset_specs = {
            "nvfp4_gate_up": {
                "ignore": [
                    "*down_proj*",
                    "*self_attn*",
                    "*linear_attn*",
                    "lm_head*",
                    "mtp.*",
                    "*visual*",
                    "*embed_tokens*",
                    "*in_proj_a*",
                    "*in_proj_b*",
                    "*conv1d*",
                ],
                "fp4_counts": {
                    W.ffn_w13: 64,
                    W.ffn_w2: 0,
                    W.linear_attn_qkvz_w: 0,
                    W.linear_attn_out_w: 0,
                    W.attn_qkv_w: 0,
                    W.attn_gate_w: 0,
                    W.attn_o_w: 0,
                },
                "fp8_counts": {
                    W.ffn_w2: 64,
                    W.linear_attn_qkvz_w: 48,
                    W.linear_attn_out_w: 48,
                    W.attn_qkv_w: 16,
                    W.attn_gate_w: 16,
                    W.attn_o_w: 16,
                },
            },
            "nvfp4_mlp": {
                "ignore": [
                    "*self_attn*",
                    "*linear_attn*",
                    "lm_head*",
                    "mtp.*",
                    "*visual*",
                    "*embed_tokens*",
                    "*in_proj_a*",
                    "*in_proj_b*",
                    "*conv1d*",
                ],
                "fp4_counts": {
                    W.ffn_w13: 64,
                    W.ffn_w2: 64,
                    W.linear_attn_qkvz_w: 0,
                    W.linear_attn_out_w: 0,
                    W.attn_qkv_w: 0,
                    W.attn_gate_w: 0,
                    W.attn_o_w: 0,
                },
                "fp8_counts": {
                    W.ffn_w2: 0,
                    W.linear_attn_qkvz_w: 48,
                    W.linear_attn_out_w: 48,
                    W.attn_qkv_w: 16,
                    W.attn_gate_w: 16,
                    W.attn_o_w: 16,
                },
            },
            "nvfp4_full": {
                "ignore": [
                    "lm_head*",
                    "mtp.*",
                    "*visual*",
                    "*embed_tokens*",
                    "*in_proj_a*",
                    "*in_proj_b*",
                    "*conv1d*",
                ],
                "fp4_counts": {
                    W.ffn_w13: 64,
                    W.ffn_w2: 64,
                    W.linear_attn_qkvz_w: 48,
                    W.linear_attn_out_w: 48,
                    W.attn_qkv_w: 16,
                    W.attn_gate_w: 16,
                    W.attn_o_w: 16,
                },
                "fp8_counts": {
                    W.ffn_w2: 0,
                    W.linear_attn_qkvz_w: 0,
                    W.linear_attn_out_w: 0,
                    W.attn_qkv_w: 0,
                    W.attn_gate_w: 0,
                    W.attn_o_w: 0,
                },
            },
        }

        import json
        import os
        import tempfile

        for preset_name, spec in preset_specs.items():
            with self.subTest(
                preset=preset_name
            ), tempfile.TemporaryDirectory() as tmpdir:
                cfg_payload = {
                    "quantization_config": {
                        "quant_method": "modelopt",
                        "quant_algo": "NVFP4",
                        "group_size": 16,
                        "with_input_scale": True,
                        "mixed_attention": False,
                        "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                        "ignore": spec["ignore"],
                    }
                }
                with open(os.path.join(tmpdir, "config.json"), "w") as f:
                    json.dump(cfg_payload, f)
                qc = QuantizationConfig.load_from_ckpt(tmpdir)
                self.assertIsInstance(qc, ModelOptFp4Config)
                self.assertFalse(qc.mixed_attention)
                model_cfg = ModelConfig()
                model_cfg.num_layers = 64
                model_cfg.hidden_size = 5120
                model_cfg.inter_size = 17408
                model_cfg.attn_config.head_num = 24
                model_cfg.attn_config.kv_head_num = 4
                model_cfg.attn_config.size_per_head = 256
                model_cfg.linear_attention_config.linear_num_key_heads = 16
                model_cfg.linear_attention_config.linear_num_value_heads = 48
                model_cfg.linear_attention_config.linear_key_head_dim = 128
                model_cfg.linear_attention_config.linear_value_head_dim = 128
                model_cfg.hybrid_attention_config.hybrid_attention_types = [
                    (
                        HybridAttentionType.NONE
                        if (i + 1) % 4 == 0
                        else HybridAttentionType.LINEAR
                    )
                    for i in range(64)
                ]
                model_cfg.quant_config = qc
                model_cfg.quant_algo.setQuantAlgo(
                    qc.get_algo(), qc.bits, qc.group_size()
                )

                par = ParallelismConfig()
                par.tp_size = 1
                par.tp_rank = 0
                weight_deploy = Qwen35DenseWeight(
                    model_cfg, par, HWKernelConfig(), KVCacheConfig()
                )
                weight_deploy.prefix = "model.language_model."
                quant_info = weight_deploy._get_weight_info().to_quant_weight_info(qc)

                for gw in quant_info.weights:
                    self.assertIs(type(gw), AtomicWeight, msg=gw.name)

                fp4_seen = {k: 0 for k in spec["fp4_counts"]}
                fp8_seen = {k: 0 for k in spec["fp8_counts"]}

                def _record(w_name, mod, layer_id):
                    if isinstance(mod, PerGroupFp4Weight):
                        fp4_seen[w_name] += 1
                    elif isinstance(mod, PerBlockFp8Weight):
                        fp8_seen[w_name] += 1
                    else:
                        self.fail(
                            f"{preset_name} layer {layer_id} {w_name} fell back to {type(mod).__name__}"
                        )

                for layer_id, lw_list in enumerate(quant_info.layer_weights):
                    by_name = {w.name: w for w in lw_list}
                    ffn = by_name[W.ffn]
                    self.assertIsInstance(ffn, FfnWeight)
                    _record(W.ffn_w13, ffn.w13, layer_id)
                    _record(W.ffn_w2, ffn.w2, layer_id)
                    if (layer_id + 1) % 4 == 0:
                        for w_name in (W.attn_qkv_w, W.attn_gate_w, W.attn_o_w):
                            _record(w_name, by_name[w_name], layer_id)
                    else:
                        for w_name in (W.linear_attn_qkvz_w, W.linear_attn_out_w):
                            _record(w_name, by_name[w_name], layer_id)
                        self.assertNotIsInstance(
                            by_name[W.linear_attn_ba_w],
                            (PerGroupFp4Weight, PerBlockFp8Weight),
                        )

                self.assertEqual(fp4_seen, spec["fp4_counts"])
                self.assertEqual(fp8_seen, spec["fp8_counts"])

    def test_modelopt_nvfp4_hadamard_metadata_wiring(self):
        import json
        import os
        import tempfile

        from rtp_llm.models_py.modules.hybrid.dense_mlp import (
            hydrate_nvfp4_hadamard_config,
            resolve_nvfp4_hadamard_16,
        )

        # Absent metadata defaults cleanly to False
        qc_default = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        self.assertFalse(resolve_nvfp4_hadamard_16(qc_default, "gate_up"))
        self.assertFalse(resolve_nvfp4_hadamard_16(qc_default, "down_proj"))

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                            "with_input_scale": True,
                            "mixed_attention": False,
                            "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                            "nvfp4_hadamard_block_size": 16,
                            "nvfp4_hadamard_modules": ["gate_up"],
                        }
                    },
                    f,
                )
            qc = QuantizationConfig.load_from_ckpt(tmpdir)
            hydrate_nvfp4_hadamard_config(qc, tmpdir)
            self.assertEqual(qc.nvfp4_hadamard_block_size, 16)
            self.assertEqual(qc.nvfp4_hadamard_modules, ("gate_up",))
            self.assertTrue(resolve_nvfp4_hadamard_16(qc, "gate_up"))
            self.assertFalse(resolve_nvfp4_hadamard_16(qc, "down_proj"))

        qc_invalid = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        qc_invalid.nvfp4_hadamard_block_size = 32
        with self.assertRaises(ValueError):
            resolve_nvfp4_hadamard_16(qc_invalid, "gate_up")

    def test_residual_norm_omits_hadamard_16_when_disabled(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextDecoderLayer
        from rtp_llm.models_py.modules.base.common.norm import RMSResNormTorch

        weight = torch.ones(16, dtype=torch.float32)
        norm_torch = RMSResNormTorch(weight, eps=1e-6, hadamard_16=False)
        normed, res = norm_torch(
            torch.ones(2, 16, dtype=torch.float32),
            torch.zeros(2, 16, dtype=torch.float32),
        )
        self.assertEqual(normed.shape, (2, 16))
        self.assertEqual(res.shape, (2, 16))
        with self.assertRaises(NotImplementedError):
            RMSResNormTorch(weight, eps=1e-6, hadamard_16=True)

        calls = []

        def _strict_rocm_like_norm(w, eps=1e-6, **kwargs):
            calls.append((w, eps, dict(kwargs)))
            if "hadamard_16" in kwargs and kwargs["hadamard_16"] is False:
                raise TypeError("unexpected hadamard_16 when disabled")
            return SimpleNamespace(weight=w, eps=eps, kwargs=kwargs)

        cfg = ModelConfig()
        weights = {
            W.pre_ln_gamma: torch.ones(16),
            W.post_ln_gamma: torch.ones(16),
        }

        with patch(
            "rtp_llm.models_py.model_desc.qwen3_next.RMSResNorm",
            side_effect=_strict_rocm_like_norm,
        ):
            layer_no_hadamard = SimpleNamespace(
                mlp=SimpleNamespace(nvfp4_hadamard_16=False)
            )
            Qwen3NextDecoderLayer._build_residual_modules(
                layer_no_hadamard, cfg, weights
            )
            self.assertEqual(calls[0][2], {})
            self.assertEqual(calls[1][2], {})

            calls.clear()
            layer_with_hadamard = SimpleNamespace(
                mlp=SimpleNamespace(nvfp4_hadamard_16=True)
            )
            Qwen3NextDecoderLayer._build_residual_modules(
                layer_with_hadamard, cfg, weights
            )
            self.assertEqual(calls[0][2], {})
            self.assertEqual(calls[1][2], {"hadamard_16": True})


if __name__ == "__main__":
    unittest.main()
