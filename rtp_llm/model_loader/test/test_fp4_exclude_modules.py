import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from rtp_llm.config.quant_config import ModelOptFp4Config, W4a8Mxfp4QuantConfig
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, AttnConfig
from rtp_llm.model_loader.ffn_weight import FfnAtomicWeight, FfnConfig, MoeAtomicWeight, MoeConfig
from rtp_llm.model_loader.linear_attn_weight import (
    LinearAttnAtomicWeight,
    LinearAttnConfig,
)
from rtp_llm.model_loader.mixed_fp4_quant_weight import MixedFp4Weight
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.per_group_fp4_quant_weight import (
    PerGroupFp4Weight,
    W4a8Mxfp4Weight,
)
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.ops import LinearAttentionConfig
from rtp_llm.utils.model_weight import CkptWeightInfo, W, stack_moe_w1


class Fp4ExcludeModulesTest(unittest.TestCase):
    wrapper_cases = (
        (PerGroupFp4Weight, False),
        (MixedFp4Weight, True),
    )
    checkpoint_names = (
        "model.layers.{i}.mlp.gate_proj.weight",
        "model.layers.{i}.mlp.up_proj.weight",
    )

    def _config(self, mixed_attention, exclude_modules):
        config = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            mixed_attention=mixed_attention,
        )
        config.exclude_modules = set(exclude_modules)
        return config

    def _weight(self):
        return FfnAtomicWeight(
            name=W.ffn_w13,
            weights=[CkptWeightInfo(name) for name in self.checkpoint_names],
            config=FfnConfig(align_size=16),
        )

    def test_no_match_keeps_original_fp4_wrapper(self):
        for wrapper, mixed_attention in self.wrapper_cases:
            for exclude_modules in (set(), {"cross_attn"}):
                with self.subTest(
                    wrapper=wrapper.__name__, exclude_modules=exclude_modules
                ):
                    config = self._config(mixed_attention, exclude_modules)
                    weight = self._weight()

                    self.assertTrue(wrapper.support(config, weight))
                    self.assertIsInstance(WeightModule.create(weight, config), wrapper)

    def test_all_substring_matches_fall_back_to_atomic_weight(self):
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {"mlp"})
                weight = self._weight()

                self.assertFalse(wrapper.support(config, weight))
                self.assertIs(WeightModule.create(weight, config), weight)

    def test_all_regex_matches_fall_back_to_atomic_weight(self):
        pattern = r"re:\.mlp\.(gate|up)_proj\.weight$"
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {pattern})
                weight = self._weight()

                self.assertFalse(wrapper.support(config, weight))

    def test_invalid_regex_raises_descriptive_value_error(self):
        pattern = r"re:["
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {pattern})

                with self.assertRaisesRegex(
                    ValueError, r"invalid compressed-tensors ignore regex"
                ) as context:
                    wrapper.support(config, self._weight())

                self.assertIsInstance(context.exception.__cause__, re.error)

    def test_modelopt_glob_matches_parameter_suffixes(self):
        pattern = "model.layers.*.mlp"
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {pattern})
                weight = self._weight()

                self.assertFalse(wrapper.support(config, weight))

    def test_multiple_globs_continue_after_non_match(self):
        patterns = (
            "model.layers.*.attention",
            "model.layers.*.mlp",
        )
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, patterns)
                config.exclude_modules = patterns
                weight = self._weight()

                self.assertFalse(wrapper.support(config, weight))

    def test_modelopt_glob_partial_fused_match_is_rejected(self):
        pattern = "model.layers.*.gate_proj"
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {pattern})
                with self.assertRaisesRegex(
                    ValueError, r"Cannot partially exclude fused FP4 weight"
                ):
                    wrapper.support(config, self._weight())

    def test_partial_match_raises_descriptive_error(self):
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {"gate_proj"})

                with self.assertRaisesRegex(
                    ValueError,
                    r"Cannot partially exclude fused FP4 weight.*"
                    r"excluded=.*gate_proj.*quantized=.*up_proj",
                ):
                    wrapper.support(config, self._weight())

    def test_public_matcher_with_empty_exclude_modules(self):
        for wrapper, mixed_attention in self.wrapper_cases:
            for matches in ((False, False), (True, True), (True, False)):
                with self.subTest(wrapper=wrapper.__name__, matches=matches):
                    config = self._config(mixed_attention, set())
                    config.is_module_excluded = Mock(side_effect=matches)
                    weight = self._weight()

                    if any(matches) and not all(matches):
                        with self.assertRaisesRegex(
                            ValueError,
                            r"Cannot partially exclude fused FP4 weight.*"
                            r"excluded=.*gate_proj.*quantized=.*up_proj",
                        ):
                            wrapper.support(config, weight)
                    else:
                        self.assertEqual(
                            wrapper.support(config, weight), not all(matches)
                        )
                    self.assertEqual(
                        [
                            call.args[0]
                            for call in config.is_module_excluded.call_args_list
                        ],
                        list(self.checkpoint_names),
                    )

    def test_public_matcher_is_preferred_when_available(self):
        for wrapper, mixed_attention in self.wrapper_cases:
            with self.subTest(wrapper=wrapper.__name__):
                config = self._config(mixed_attention, {"mlp"})
                config.is_module_excluded = Mock(return_value=False)

                self.assertTrue(wrapper.support(config, self._weight()))
                self.assertEqual(
                    [call.args[0] for call in config.is_module_excluded.call_args_list],
                    list(self.checkpoint_names),
                )

    def test_rec_a4_selective_w4a8_and_fp8_per_block_weight_binding(self):
        import torch

        ignore = {
            "*down_proj*",
            "*linear_attn.out_proj*",
            "*self_attn.o_proj*",
            "*in_proj_a*",
            "*in_proj_b*",
            "*conv1d*",
            "lm_head*",
            "mtp.*",
        }
        config = W4a8Mxfp4QuantConfig(
            bits=4,
            group_size=32,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules=ignore,
        )
        attn_cfg = AttnConfig(hidden_size=5120, size_per_head=256, head_num=24, head_num_kv=4)
        la_raw = LinearAttentionConfig()
        la_raw.linear_num_key_heads = 16
        la_raw.linear_num_value_heads = 48
        la_raw.linear_key_head_dim = 128
        la_raw.linear_value_head_dim = 128
        la_cfg = LinearAttnConfig(la_raw)
        ffn_cfg = FfnConfig(is_gated_activation=True, align_size=32)

        w13 = FfnAtomicWeight(
            W.ffn_w13,
            [
                CkptWeightInfo("model.language_model.layers.{i}.mlp.gate_proj.weight"),
                CkptWeightInfo("model.language_model.layers.{i}.mlp.up_proj.weight"),
            ],
            config=ffn_cfg,
        )
        w2_down = FfnAtomicWeight(
            W.ffn_w2,
            [CkptWeightInfo("model.language_model.layers.{i}.mlp.down_proj.weight")],
            config=ffn_cfg,
        )
        la_qkvz = LinearAttnAtomicWeight(
            W.linear_attn_qkvz_w,
            [
                CkptWeightInfo("model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight"),
                CkptWeightInfo("model.language_model.layers.{i}.linear_attn.in_proj_z.weight"),
            ],
            lambda ts: ts[0],
            la_cfg,
        )
        la_out = LinearAttnAtomicWeight(
            W.linear_attn_out_w,
            [CkptWeightInfo("model.language_model.layers.{i}.linear_attn.out_proj.weight")],
            lambda ts: ts[0],
            la_cfg,
        )
        la_ba = LinearAttnAtomicWeight(
            W.linear_attn_ba_w,
            [
                CkptWeightInfo("model.language_model.layers.{i}.linear_attn.in_proj_b.weight"),
                CkptWeightInfo("model.language_model.layers.{i}.linear_attn.in_proj_a.weight"),
            ],
            lambda ts: ts[0],
            la_cfg,
        )
        attn_qkv = AttnAtomicWeight(
            W.attn_qkv_w,
            [
                CkptWeightInfo("model.language_model.layers.{i}.self_attn.q_proj.weight"),
                CkptWeightInfo("model.language_model.layers.{i}.self_attn.k_proj.weight"),
                CkptWeightInfo("model.language_model.layers.{i}.self_attn.v_proj.weight"),
            ],
            config=attn_cfg,
        )
        attn_gate = AttnAtomicWeight(
            W.attn_gate_w,
            [CkptWeightInfo("model.language_model.layers.{i}.self_attn.q_proj.weight")],
            config=attn_cfg,
        )
        attn_o = AttnAtomicWeight(
            W.attn_o_w,
            [CkptWeightInfo("model.language_model.layers.{i}.self_attn.o_proj.weight")],
            config=attn_cfg,
        )
        lm_head = AtomicWeight(W.lm_head, [CkptWeightInfo("lm_head.weight")])

        for src_w in (w13, la_qkvz, attn_qkv, attn_gate):
            wrapped = WeightModule.create(src_w, config)
            self.assertIsInstance(wrapped, W4a8Mxfp4Weight, msg=src_w.name)
            self.assertEqual(wrapped.group_size, 32)
            self.assertEqual(wrapped.scale.data_type, torch.float8_e8m0fnu)

        # Crucially verify NONE of the protected layers fall back to BF16 atomic weights.
        for protected_w, expected_s in (
            (w2_down, W.ffn_s2),
            (la_out, W.linear_attn_out_s),
            (attn_o, W.attn_o_s),
        ):
            wrapped = WeightModule.create(protected_w, config)
            self.assertIsInstance(wrapped, PerBlockFp8Weight, msg=protected_w.name)
            self.assertEqual(wrapped.group_size, 128)
            self.assertEqual(wrapped.qs_suffix, ".weight_scale_inv")
            self.assertIsNotNone(wrapped.scale)
            self.assertEqual(wrapped.scale.name, expected_s)
            self.assertEqual(wrapped.scale.data_type, torch.float32)

        # Unlisted weights stay BF16 atomic.
        self.assertIs(WeightModule.create(la_ba, config), la_ba)
        self.assertIs(WeightModule.create(lm_head, config), lm_head)

        # Without hybrid_attn_quant_method, excluded weights keep BF16 atomic fallback.
        plain_w4a8 = W4a8Mxfp4QuantConfig(
            bits=4,
            group_size=32,
            is_quanted=True,
            exclude_modules=ignore,
        )
        for protected_w in (w2_down, la_out, attn_o):
            self.assertIs(WeightModule.create(protected_w, plain_w4a8), protected_w)

    def test_modelopt_fp4_hybrid_fp8_per_block_weight_binding(self):
        ignore = {"*down_proj*", "*linear_attn.out_proj*", "*self_attn.o_proj*"}
        cfg = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            mixed_attention=False,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules=ignore,
        )
        ffn_cfg = FfnConfig(is_gated_activation=True, align_size=16)
        w13 = self._weight()
        w2 = FfnAtomicWeight(
            W.ffn_w2,
            [CkptWeightInfo("model.layers.{i}.mlp.down_proj.weight")],
            config=ffn_cfg,
        )
        self.assertIsInstance(WeightModule.create(w13, cfg), PerGroupFp4Weight)
        wrapped_w2 = WeightModule.create(w2, cfg)
        self.assertIsInstance(wrapped_w2, PerBlockFp8Weight)
        self.assertEqual(wrapped_w2.group_size, 128)

        # mixed_attention=True routes through MixedFp4Weight rather than PerBlockFp8Weight.
        mixed_cfg = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            mixed_attention=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules=ignore,
        )
        self.assertFalse(PerBlockFp8Weight.support(mixed_cfg, w2))

    def test_merged_fp4_subweights_rescale_scales_to_shared_scale2(self):
        class _DictTensorSource(TensorSource):
            def __init__(self, tensors):
                self._tensors = tensors

            def load_tensor(self, name, data_type=torch.bfloat16):
                t = self._tensors[name]
                if data_type == torch.float8_e4m3fn and t.dtype == torch.float8_e4m3fn:
                    return [t]
                return [t.to(data_type)]

            def has_tensor(self, name):
                return name in self._tensors

            def get_database(self):
                return None

        load_cfg = SimpleNamespace(
            compute_dtype=torch.bfloat16,
            moe_pure_tp_preshard=False,
            get_selected_experts=lambda layer, count: list(range(count)),
        )

        # 1. Dense FFN W13 (PerGroupFp4Weight & MixedFp4Weight)
        raw_gate_s = torch.full((4, 2), 8.0, dtype=torch.float32).to(torch.float8_e4m3fn)
        raw_up_s = torch.full((4, 2), 8.0, dtype=torch.float32).to(torch.float8_e4m3fn)
        tensors = {
            "model.layers.0.mlp.gate_proj.weight": torch.zeros((4, 16), dtype=torch.uint8),
            "model.layers.0.mlp.gate_proj.weight_scale": raw_gate_s,
            "model.layers.0.mlp.gate_proj.weight_scale_2": torch.tensor([0.2], dtype=torch.float32),
            "model.layers.0.mlp.gate_proj.input_scale": torch.tensor([0.1], dtype=torch.float32),
            "model.layers.0.mlp.up_proj.weight": torch.zeros((4, 16), dtype=torch.uint8),
            "model.layers.0.mlp.up_proj.weight_scale": raw_up_s,
            "model.layers.0.mlp.up_proj.weight_scale_2": torch.tensor([0.05], dtype=torch.float32),
            "model.layers.0.mlp.up_proj.input_scale": torch.tensor([0.1], dtype=torch.float32),
        }
        src = _DictTensorSource(tensors)
        w13 = self._weight()
        for mixed in (False, True):
            wrapped = WeightModule.create(w13, self._config(mixed, set()))
            loaded = wrapped._load_raw_tensor(src, 0, "cpu", load_cfg)
            self.assertEqual(loaded[W.ffn_s13].shape, (32, 2))
            self.assertAlmostEqual(float(loaded[W.ffn_w13_s2].item()), 0.2, places=6)
            eff_all = loaded[W.ffn_s13].float() * float(loaded[W.ffn_w13_s2].item())
            torch.testing.assert_close(eff_all[:4], torch.full((4, 2), 8.0 * 0.2))
            torch.testing.assert_close(eff_all[4:16], torch.zeros((12, 2)))
            torch.testing.assert_close(eff_all[16:20], torch.full((4, 2), 8.0 * 0.05))
            torch.testing.assert_close(eff_all[20:], torch.zeros((12, 2)))

        # 2. SelfAttn QKV with split-q-gate merge_fun and 3 distinct weight_scale_2
        def _split_q_gate_part0(ts):
            dim0, dim1 = ts[0].shape
            return ts[0].reshape(1, 2, dim0 // 2, dim1)[:, 0].reshape(-1, dim1)

        attn_cfg = AttnConfig(hidden_size=32, size_per_head=16, head_num=1, head_num_kv=1)
        attn_qkv = AttnAtomicWeight(
            W.attn_qkv_w,
            [
                CkptWeightInfo(
                    "model.layers.{i}.self_attn.q_proj.weight",
                    _split_q_gate_part0,
                ),
                CkptWeightInfo("model.layers.{i}.self_attn.k_proj.weight"),
                CkptWeightInfo("model.layers.{i}.self_attn.v_proj.weight"),
            ],
            config=attn_cfg,
        )
        qkv_src = _DictTensorSource(
            {
                "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                    (32, 16), dtype=torch.uint8
                ),
                "model.layers.0.self_attn.q_proj.weight_scale": torch.full(
                    (32, 2), 4.0, dtype=torch.float32
                ).to(torch.float8_e4m3fn),
                "model.layers.0.self_attn.q_proj.weight_scale_2": torch.tensor(
                    [0.1], dtype=torch.float32
                ),
                "model.layers.0.self_attn.q_proj.input_scale": torch.tensor(
                    [0.1], dtype=torch.float32
                ),
                "model.layers.0.self_attn.k_proj.weight": torch.zeros(
                    (16, 16), dtype=torch.uint8
                ),
                "model.layers.0.self_attn.k_proj.weight_scale": torch.full(
                    (16, 2), 8.0, dtype=torch.float32
                ).to(torch.float8_e4m3fn),
                "model.layers.0.self_attn.k_proj.weight_scale_2": torch.tensor(
                    [0.4], dtype=torch.float32
                ),
                "model.layers.0.self_attn.k_proj.input_scale": torch.tensor(
                    [0.2], dtype=torch.float32
                ),
                "model.layers.0.self_attn.v_proj.weight": torch.zeros(
                    (16, 16), dtype=torch.uint8
                ),
                "model.layers.0.self_attn.v_proj.weight_scale": torch.full(
                    (16, 2), 4.0, dtype=torch.float32
                ).to(torch.float8_e4m3fn),
                "model.layers.0.self_attn.v_proj.weight_scale_2": torch.tensor(
                    [0.2], dtype=torch.float32
                ),
                "model.layers.0.self_attn.v_proj.input_scale": torch.tensor(
                    [0.3], dtype=torch.float32
                ),
            }
        )
        wrapped_qkv = WeightModule.create(attn_qkv, self._config(False, set()))
        loaded_qkv = wrapped_qkv._load_raw_tensor(qkv_src, 0, "cpu", load_cfg)
        self.assertAlmostEqual(float(loaded_qkv[W.attn_qkv_s2].item()), 0.4, places=6)
        s_qkv = loaded_qkv[W.attn_qkv_s].float() * float(loaded_qkv[W.attn_qkv_s2].item())
        torch.testing.assert_close(s_qkv[:16], torch.full((16, 2), 4.0 * 0.1))
        torch.testing.assert_close(s_qkv[16:32], torch.full((16, 2), 8.0 * 0.4))
        torch.testing.assert_close(s_qkv[32:], torch.full((16, 2), 4.0 * 0.2))

        # 3. LinearAttn QKVZ with 2 distinct weight_scale_2
        la_raw = LinearAttentionConfig()
        la_raw.linear_num_key_heads = 1
        la_raw.linear_num_value_heads = 1
        la_raw.linear_key_head_dim = 4
        la_raw.linear_value_head_dim = 4
        la_qkvz = LinearAttnAtomicWeight(
            W.linear_attn_qkvz_w,
            [
                CkptWeightInfo("model.layers.{i}.linear_attn.in_proj_qkv.weight"),
                CkptWeightInfo("model.layers.{i}.linear_attn.in_proj_z.weight"),
            ],
            lambda ts: ts[0],
            LinearAttnConfig(la_raw),
        )
        qkvz_src = _DictTensorSource(
            {
                "model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros(
                    (12, 16), dtype=torch.uint8
                ),
                "model.layers.0.linear_attn.in_proj_qkv.weight_scale": torch.full(
                    (12, 2), 8.0, dtype=torch.float32
                ).to(torch.float8_e4m3fn),
                "model.layers.0.linear_attn.in_proj_qkv.weight_scale_2": torch.tensor(
                    [0.4], dtype=torch.float32
                ),
                "model.layers.0.linear_attn.in_proj_qkv.input_scale": torch.tensor(
                    [0.5], dtype=torch.float32
                ),
                "model.layers.0.linear_attn.in_proj_z.weight": torch.zeros(
                    (4, 16), dtype=torch.uint8
                ),
                "model.layers.0.linear_attn.in_proj_z.weight_scale": torch.full(
                    (4, 2), 8.0, dtype=torch.float32
                ).to(torch.float8_e4m3fn),
                "model.layers.0.linear_attn.in_proj_z.weight_scale_2": torch.tensor(
                    [0.1], dtype=torch.float32
                ),
                "model.layers.0.linear_attn.in_proj_z.input_scale": torch.tensor(
                    [0.5], dtype=torch.float32
                ),
            }
        )
        wrapped_qkvz = WeightModule.create(la_qkvz, self._config(False, set()))
        loaded_qkvz = wrapped_qkvz._load_raw_tensor(qkvz_src, 0, "cpu", load_cfg)
        s_qkvz = loaded_qkvz[W.linear_attn_qkvz_s].float() * float(
            loaded_qkvz["linear_attn.in_proj_qkvz.weight_scale_2"].item()
        )
        torch.testing.assert_close(s_qkvz[:12], torch.full((12, 2), 8.0 * 0.4))
        torch.testing.assert_close(s_qkvz[12:], torch.full((4, 2), 8.0 * 0.1))

        # 4. MoE W1 with per-expert asymmetric gate/up weight_scale_2
        moe_w1 = MoeAtomicWeight(
            W.moe_w1,
            [
                CkptWeightInfo("model.layers.{i}.experts.{expert_id}.gate_proj.weight"),
                CkptWeightInfo("model.layers.{i}.experts.{expert_id}.up_proj.weight"),
            ],
            process_fun=stack_moe_w1,
            config=MoeConfig(expert_num=2),
        )
        moe_tensors = {}
        for e, (gs2, us2) in enumerate(((0.4, 0.1), (0.1, 0.2))):
            moe_tensors[f"model.layers.0.experts.{e}.gate_proj.weight"] = torch.zeros(
                (4, 16), dtype=torch.uint8
            )
            moe_tensors[f"model.layers.0.experts.{e}.gate_proj.weight_scale"] = (
                torch.full((4, 2), 8.0, dtype=torch.float32).to(torch.float8_e4m3fn)
            )
            moe_tensors[f"model.layers.0.experts.{e}.gate_proj.weight_scale_2"] = (
                torch.tensor([gs2], dtype=torch.float32)
            )
            moe_tensors[f"model.layers.0.experts.{e}.gate_proj.input_scale"] = (
                torch.tensor([0.1], dtype=torch.float32)
            )
            moe_tensors[f"model.layers.0.experts.{e}.up_proj.weight"] = torch.zeros(
                (4, 16), dtype=torch.uint8
            )
            moe_tensors[f"model.layers.0.experts.{e}.up_proj.weight_scale"] = (
                torch.full((4, 2), 8.0, dtype=torch.float32).to(torch.float8_e4m3fn)
            )
            moe_tensors[f"model.layers.0.experts.{e}.up_proj.weight_scale_2"] = (
                torch.tensor([us2], dtype=torch.float32)
            )
            moe_tensors[f"model.layers.0.experts.{e}.up_proj.input_scale"] = (
                torch.tensor([0.1], dtype=torch.float32)
            )
        wrapped_moe = WeightModule.create(moe_w1, self._config(False, set()))
        loaded_moe = wrapped_moe._load_raw_tensor(_DictTensorSource(moe_tensors), 0, "cpu", load_cfg)
        s2_moe = loaded_moe[W.moe_w1_s2].reshape(2, 1, 1)
        eff_moe = loaded_moe[W.moe_s1].float() * s2_moe
        torch.testing.assert_close(eff_moe[0, :4], torch.full((4, 2), 8.0 * 0.4))
        torch.testing.assert_close(eff_moe[0, 4:], torch.full((4, 2), 8.0 * 0.1))
        torch.testing.assert_close(eff_moe[1, :4], torch.full((4, 2), 8.0 * 0.1))
        torch.testing.assert_close(eff_moe[1, 4:], torch.full((4, 2), 8.0 * 0.2))


if __name__ == "__main__":
    unittest.main()
