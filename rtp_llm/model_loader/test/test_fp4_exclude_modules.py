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
        ignore = {"*down_proj*", "*linear_attn.out_proj*", "*self_attn.o_proj*", "*in_proj_a*", "*in_proj_b*", "lm_head*"}
        config = W4a8Mxfp4QuantConfig(bits=4, group_size=32, is_quanted=True, hybrid_attn_quant_method="FP8_PER_BLOCK", exclude_modules=ignore)
        attn_cfg = AttnConfig(hidden_size=5120, size_per_head=256, head_num=24, head_num_kv=4)
        la_raw = LinearAttentionConfig()
        la_raw.linear_num_key_heads, la_raw.linear_num_value_heads, la_raw.linear_key_head_dim, la_raw.linear_value_head_dim = 16, 48, 128, 128
        la_cfg, ffn_cfg = LinearAttnConfig(la_raw), FfnConfig(is_gated_activation=True, align_size=32)
        w13 = FfnAtomicWeight(W.ffn_w13, [CkptWeightInfo("model.language_model.layers.{i}.mlp.gate_proj.weight"), CkptWeightInfo("model.language_model.layers.{i}.mlp.up_proj.weight")], config=ffn_cfg)
        w2 = FfnAtomicWeight(W.ffn_w2, [CkptWeightInfo("model.language_model.layers.{i}.mlp.down_proj.weight")], config=ffn_cfg)
        la_qkvz = LinearAttnAtomicWeight(W.linear_attn_qkvz_w, [CkptWeightInfo("model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight"), CkptWeightInfo("model.language_model.layers.{i}.linear_attn.in_proj_z.weight")], lambda ts: ts[0], la_cfg)
        la_out = LinearAttnAtomicWeight(W.linear_attn_out_w, [CkptWeightInfo("model.language_model.layers.{i}.linear_attn.out_proj.weight")], lambda ts: ts[0], la_cfg)
        attn_o = AttnAtomicWeight(W.attn_o_w, [CkptWeightInfo("model.language_model.layers.{i}.self_attn.o_proj.weight")], config=attn_cfg)
        lm_head = AtomicWeight(W.lm_head, [CkptWeightInfo("lm_head.weight")])
        for w in (w13, la_qkvz):
            wrapped = WeightModule.create(w, config)
            self.assertIsInstance(wrapped, W4a8Mxfp4Weight)
            self.assertEqual(wrapped.scale.data_type, torch.float8_e8m0fnu)
        for pw, exp_s in ((w2, W.ffn_s2), (la_out, W.linear_attn_out_s), (attn_o, W.attn_o_s)):
            wrapped = WeightModule.create(pw, config)
            self.assertIsInstance(wrapped, PerBlockFp8Weight)
            self.assertEqual(wrapped.scale.name, exp_s)
        self.assertIs(WeightModule.create(lm_head, config), lm_head)

        fp4_cfg = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True, mixed_attention=False, hybrid_attn_quant_method="FP8_PER_BLOCK", exclude_modules=ignore)
        self.assertIsInstance(WeightModule.create(w2, fp4_cfg), PerBlockFp8Weight)
        mixed_cfg = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True, mixed_attention=True, hybrid_attn_quant_method="FP8_PER_BLOCK", exclude_modules=ignore)
        self.assertFalse(PerBlockFp8Weight.support(mixed_cfg, w2))

    def test_merged_fp4_subweights_rescale_scales_to_shared_scale2(self):
        class _DictTensorSource(TensorSource):
            def __init__(self, tensors):
                self._tensors = tensors
            def load_tensor(self, name, data_type=torch.bfloat16):
                t = self._tensors[name]
                return [t] if (data_type == torch.float8_e4m3fn and t.dtype == torch.float8_e4m3fn) else [t.to(data_type)]
            def has_tensor(self, name):
                return name in self._tensors
            def get_database(self):
                return None

        load_cfg = SimpleNamespace(compute_dtype=torch.bfloat16, moe_pure_tp_preshard=False, get_selected_experts=lambda l, c: list(range(c)))
        s8 = torch.full((4, 2), 8.0, dtype=torch.float32).to(torch.float8_e4m3fn)
        src = _DictTensorSource({
            "model.layers.0.mlp.gate_proj.weight": torch.zeros((4, 16), dtype=torch.uint8),
            "model.layers.0.mlp.gate_proj.weight_scale": s8,
            "model.layers.0.mlp.gate_proj.weight_scale_2": torch.tensor([0.2], dtype=torch.float32),
            "model.layers.0.mlp.gate_proj.input_scale": torch.tensor([0.1], dtype=torch.float32),
            "model.layers.0.mlp.up_proj.weight": torch.zeros((4, 16), dtype=torch.uint8),
            "model.layers.0.mlp.up_proj.weight_scale": s8,
            "model.layers.0.mlp.up_proj.weight_scale_2": torch.tensor([0.05], dtype=torch.float32),
            "model.layers.0.mlp.up_proj.input_scale": torch.tensor([0.1], dtype=torch.float32),
        })
        loaded = WeightModule.create(self._weight(), self._config(False, set()))._load_raw_tensor(src, 0, "cpu", load_cfg)
        eff = loaded[W.ffn_s13].float() * float(loaded[W.ffn_w13_s2].item())
        torch.testing.assert_close(eff[:4], torch.full((4, 2), 8.0 * 0.2))
        torch.testing.assert_close(eff[16:20], torch.full((4, 2), 8.0 * 0.05))

        moe_w1 = MoeAtomicWeight(W.moe_w1, [CkptWeightInfo("model.layers.{i}.experts.{expert_id}.gate_proj.weight"), CkptWeightInfo("model.layers.{i}.experts.{expert_id}.up_proj.weight")], process_fun=stack_moe_w1, config=MoeConfig(expert_num=2))
        moe_t = {}
        for e, (gs2, us2) in enumerate(((0.4, 0.1), (0.1, 0.2))):
            for p, s2 in (("gate_proj", gs2), ("up_proj", us2)):
                moe_t[f"model.layers.0.experts.{e}.{p}.weight"] = torch.zeros((4, 16), dtype=torch.uint8)
                moe_t[f"model.layers.0.experts.{e}.{p}.weight_scale"] = s8
                moe_t[f"model.layers.0.experts.{e}.{p}.weight_scale_2"] = torch.tensor([s2], dtype=torch.float32)
                moe_t[f"model.layers.0.experts.{e}.{p}.input_scale"] = torch.tensor([0.1], dtype=torch.float32)
        loaded_moe = WeightModule.create(moe_w1, self._config(False, set()))._load_raw_tensor(_DictTensorSource(moe_t), 0, "cpu", load_cfg)
        eff_moe = loaded_moe[W.moe_s1].float() * loaded_moe[W.moe_w1_s2].reshape(2, 1, 1)
        torch.testing.assert_close(eff_moe[0, :4], torch.full((4, 2), 8.0 * 0.4))
        torch.testing.assert_close(eff_moe[1, 4:], torch.full((4, 2), 8.0 * 0.2))


if __name__ == "__main__":
    unittest.main()
