"""Regression tests for Qwen3DSpark speculative target alias validation."""

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.qwen_3_dspark import Qwen3DSpark


def _make_config(*, is_mtp: bool) -> ModelConfig:
    cfg = ModelConfig()
    cfg.is_mtp = is_mtp
    cfg.hidden_size = 64
    cfg.vocab_size = 128
    cfg.input_vocab_size = 128
    cfg.enable_fp32_lm_head = False
    cfg.normalize_lm_head_weight = False
    cfg.enable_output_vocab_pruning = False
    return cfg


class Qwen3DSparkAliasContractTest(unittest.TestCase):
    def test_target_with_weight_but_missing_py_model_cannot_bypass_validation(self):
        target_cfg = _make_config(is_mtp=False)
        draft_cfg = _make_config(is_mtp=True)
        draft_cfg.dspark_share_target_lm_head = True
        object.__setattr__(draft_cfg, "_dspark_shared_target_weights", None)
        mock_weight = SimpleNamespace(
            get_global_weight_or_none=lambda role: torch.empty(1)
        )

        # Config-only compatibility query without a loaded weight attribute returns roles.
        self.assertEqual(
            Qwen3DSpark.speculative_weight_alias_names(
                SimpleNamespace(model_config=target_cfg), draft_cfg
            ),
            ("lm_head",),
        )
        # Presence of weight without py_model must fail rather than taking the early return.
        with self.assertRaisesRegex(ValueError, "loaded target"):
            Qwen3DSpark.speculative_weight_alias_names(
                SimpleNamespace(model_config=target_cfg, weight=mock_weight),
                draft_cfg,
            )
        with self.assertRaisesRegex(ValueError, "loaded target"):
            Qwen3DSpark.speculative_weight_alias_names(
                SimpleNamespace(
                    model_config=target_cfg, weight=mock_weight, py_model=None
                ),
                draft_cfg,
            )
        with self.assertRaisesRegex(ValueError, "loaded target"):
            Qwen3DSpark.speculative_weight_alias_names(
                SimpleNamespace(
                    model_config=target_cfg, weight=None, py_model=object()
                ),
                draft_cfg,
            )
        self.assertEqual(
            Qwen3DSpark.speculative_weight_alias_names(
                SimpleNamespace(
                    model_config=target_cfg, weight=mock_weight, py_model=object()
                ),
                draft_cfg,
            ),
            ("lm_head",),
        )


if __name__ == "__main__":
    unittest.main()
