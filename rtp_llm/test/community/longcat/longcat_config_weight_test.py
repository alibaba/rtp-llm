"""Unit tests for LongCat-2.5 weight meta scanning."""

from __future__ import annotations

import unittest

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.longcat.longcat_weight import LongCat25Weight
from rtp_llm.ops import HWKernelConfig, KVCacheConfig, ParallelismConfig


class LongCatWeightMetaTest(unittest.TestCase):
    def _make_model_config(self) -> ModelConfig:
        cfg = ModelConfig()
        cfg.num_layers = 2
        cfg.hidden_size = 64
        cfg.vocab_size = 256
        cfg.moe_layer_index = [0, 1]
        cfg.expert_num = 4
        cfg.moe_k = 2
        cfg.moe_inter_size = 32
        cfg.inter_size = 64
        cfg.attn_config.head_num = 2
        cfg.attn_config.kv_head_num = 2
        cfg.attn_config.size_per_head = 16
        cfg.attn_config.nope_head_dim = 8
        cfg.attn_config.rope_head_dim = 8
        cfg.attn_config.kv_lora_rank = 16
        cfg.attn_config.v_head_dim = 16
        cfg.attn_config.q_lora_rank = 16
        cfg.longcat_extra_config = {
            "use_scmoe": False,
            "enable_over_embedding": False,
        }
        return cfg

    def test_process_meta_secondary_ptuning_call_preserves_flags(self) -> None:
        cfg = self._make_model_config()
        pc = ParallelismConfig()
        w = LongCat25Weight(cfg, pc, HWKernelConfig(), KVCacheConfig())
        w._process_meta(
            {},
            {
                "model.layers.0.self_attn.1.q_a_proj.weight",
            },
        )
        self.assertTrue(w.has_lane1)
        self.assertFalse(w.has_oe)

        # Secondary ptuning metadata pass contains no model.layers.* keys.
        w._process_meta({}, {"prompt_embedding.weight"})
        self.assertTrue(w.has_lane1)
        self.assertFalse(w.has_oe)


if __name__ == "__main__":
    unittest.main()
