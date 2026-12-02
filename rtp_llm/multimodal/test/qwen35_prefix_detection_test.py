import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Moe
from rtp_llm.models.qwen3_next.qwen3_next_weight import Qwen35MoeWeight
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_mixin import (
    Qwen3_5MoeImageEmbedding,
    Qwen3_5MoeVitWeight,
)


class Qwen35PrefixDetectionTest(unittest.TestCase):
    @staticmethod
    def _new_model_config():
        return SimpleNamespace(
            ckpt_path="/models/qwen35",
            mm_model_config=SimpleNamespace(
                is_multimodal=False,
                mm_sep_tokens=[],
            ),
            mm_related_params=SimpleNamespace(config={}),
        )

    def test_language_model_only_skips_multimodal_config(self):
        for language_model_only in (True, 1, "true", "1"):
            with self.subTest(language_model_only=language_model_only):
                config = self._new_model_config()

                Qwen35Moe._parse_mm_config(
                    {"language_model_only": language_model_only}, config
                )

                self.assertFalse(config.mm_model_config.is_multimodal)
                self.assertEqual([], config.mm_model_config.mm_sep_tokens)
                self.assertEqual({}, config.mm_related_params.config)

    def test_false_or_missing_language_model_only_keeps_vlm_config(self):
        for language_model_only in (False, 0, "false", "0", None):
            with self.subTest(language_model_only=language_model_only):
                config = self._new_model_config()
                config_json = {
                    "vision_start_token_id": 151652,
                    "vision_end_token_id": 151653,
                }
                if language_model_only is not None:
                    config_json["language_model_only"] = language_model_only

                Qwen35Moe._parse_mm_config(config_json, config)

                self.assertTrue(config.mm_model_config.is_multimodal)
                self.assertEqual(
                    [[151652, 151653]], config.mm_model_config.mm_sep_tokens
                )
                self.assertEqual(
                    "/models/qwen35",
                    config.mm_related_params.config["ckpt_path"],
                )

    def test_invalid_language_model_only_is_rejected(self):
        config = self._new_model_config()

        with self.assertRaisesRegex(ValueError, "language_model_only"):
            Qwen35Moe._parse_mm_config(
                {
                    "language_model_only": "maybe",
                    "vision_start_token_id": 151652,
                    "vision_end_token_id": 151653,
                },
                config,
            )

    def test_image_position_ids_follow_thw_order_and_handle_empty_grid(self):
        embedding = SimpleNamespace(visual=SimpleNamespace(spatial_merge_size=2))
        grid_thw = torch.tensor([[2, 4, 2], [0, 4, 2]], dtype=torch.int32)

        position_ids = Qwen3_5MoeImageEmbedding.get_position_ids(embedding, grid_thw)

        self.assertEqual((4, 3), tuple(position_ids[0].shape))
        torch.testing.assert_close(
            position_ids[0],
            torch.tensor(
                [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]],
                dtype=torch.int32,
            ),
        )
        self.assertEqual((0, 3), tuple(position_ids[1].shape))

    def test_detects_legacy_checkpoint_prefixes(self):
        llm_weight = object.__new__(Qwen35MoeWeight)
        llm_weight._has_stacked_ckpt = False
        llm_weight._process_meta(
            {},
            {
                "mtp.layers.0.input_layernorm.weight",
                "model.language_model.layers.0.input_layernorm.weight",
            },
        )
        self.assertEqual("model.language_model.", llm_weight.prefix)

        vit_weight = object.__new__(Qwen3_5MoeVitWeight)
        vit_weight.detect_ckpt_prefix(
            ["model.visual.blocks.0.norm1.weight"],
        )
        self.assertEqual("model.visual.", vit_weight._ckpt_prefix)

    def test_detects_qwen4_exp_hyper_connection_anchor(self):
        """qwen4_exp multimodal wrapper: no plain per-layer layernorm, so the
        text-tower prefix anchors on the layer-0 attention hyper-connection
        norm; mtp draft mirrors are skipped and vision/mtp keys are counted
        (logged) rather than crashing the meta scan."""
        llm_weight = object.__new__(Qwen35MoeWeight)
        llm_weight._has_stacked_ckpt = False
        llm_weight._process_meta(
            {},
            {
                "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.visual.blocks.0.attn.qkv.weight",
                "model.visual.patch_embed.proj.weight",
            },
        )
        self.assertEqual("model.language_model.", llm_weight.prefix)
        self.assertFalse(llm_weight._has_stacked_ckpt)

    def test_detects_transformers_540_converted_checkpoint_prefixes(self):
        llm_weight = object.__new__(Qwen35MoeWeight)
        llm_weight._has_stacked_ckpt = False
        llm_weight._process_meta(
            {},
            {
                "model.language_model.language_model.language_model.layers.0.input_layernorm.weight",
                "model.language_model.language_model.language_model.layers.0.mlp.experts.gate_up_proj",
            },
        )
        self.assertEqual(
            "model.language_model.language_model.language_model.",
            llm_weight.prefix,
        )
        self.assertTrue(llm_weight._has_stacked_ckpt)

        vit_weight = object.__new__(Qwen3_5MoeVitWeight)
        vit_weight.detect_ckpt_prefix(
            ["model.language_model.visual.blocks.0.norm1.weight"],
        )
        self.assertEqual("model.language_model.visual.", vit_weight._ckpt_prefix)

    def test_detects_visual_prefix_from_nearest_visual_anchor(self):
        vit_weight = object.__new__(Qwen3_5MoeVitWeight)
        vit_weight.detect_ckpt_prefix(
            ["model.visual.language_model.visual.blocks.0.norm1.weight"],
        )
        self.assertEqual(
            "model.visual.language_model.visual.",
            vit_weight._ckpt_prefix,
        )

    def test_raises_when_required_prefix_anchor_is_missing(self):
        llm_weight = object.__new__(Qwen35MoeWeight)
        llm_weight._has_stacked_ckpt = False
        with self.assertRaisesRegex(ValueError, "cannot determine prefix"):
            llm_weight._process_meta({}, {"mtp.layers.0.input_layernorm.weight"})

        vit_weight = object.__new__(Qwen3_5MoeVitWeight)
        with self.assertRaisesRegex(ValueError, "cannot determine visual prefix"):
            vit_weight.detect_ckpt_prefix(["model.text.blocks.0.norm1.weight"])


if __name__ == "__main__":
    unittest.main()
