import unittest
from types import SimpleNamespace

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.glm5 import Glm5, Glm5Weight
from rtp_llm.utils.dsa_indexing import build_dsa_indexer_groups, dsa_layer_has_indexer
from rtp_llm.utils.model_weight import W


def config():
    value = ModelConfig()
    value.num_layers = 78
    value.attn_config.use_mla = True
    value.attn_config.is_sparse = True
    value.attn_config.indexer_head_dim = 128
    value.attn_config.indexer_topk = 2048
    value.attn_config.tokens_per_block = 128
    value.index_topk_freq = 4
    value.index_skip_topk_offset = 3
    return value


class GlmIndexShareTest(unittest.TestCase):
    def test_reference_glm53_groups(self):
        # The official checkpoint's explicit indexer_types and indexer weights
        # both use these source layers (layer 78 is the separate MTP layer):
        # https://huggingface.co/zai-org/GLM-5.3/tree/ba32f8c19c8738e2c57c71798c601d477a7bf844
        value = config()
        groups = build_dsa_indexer_groups(value, 78)
        self.assertEqual(list(groups), [0, 1, 2, *range(6, 78, 4)])
        self.assertEqual(groups[2], (2, 3, 4, 5))
        self.assertEqual(groups[74], (74, 75, 76, 77))
        self.assertEqual(sum(map(len, groups.values())), 78)

    def test_explicit_pattern_precedence_and_invalid_first_layer(self):
        value = config()
        value.indexer_types = ["full", "shared", "compute", "skip"]
        self.assertEqual(build_dsa_indexer_groups(value, 4), {0: (0, 1), 2: (2, 3)})
        value.indexer_types = None
        value.index_topk_pattern = "FSFS"
        self.assertEqual(build_dsa_indexer_groups(value, 4), {0: (0, 1), 2: (2, 3)})
        value.index_topk_pattern = "SFFF"
        with self.assertRaisesRegex(ValueError, "layer 0"):
            build_dsa_indexer_groups(value, 4)
        value.index_topk_pattern = "XFFF"
        with self.assertRaisesRegex(ValueError, "Unsupported DSA"):
            build_dsa_indexer_groups(value, 4)

    def test_frequency_without_explicit_sharing_semantics_is_rejected(self):
        value = config()
        value.index_skip_topk_offset = None
        with self.assertRaisesRegex(ValueError, "requires explicit"):
            build_dsa_indexer_groups(value, 78)
        # An explicit offset preserves the old supported formula where intended.
        value.index_skip_topk_offset = 2
        self.assertEqual(list(build_dsa_indexer_groups(value, 8)), [0, 1, 5])
        value.indexer_types = ["full", "shared", "full", "shared"]
        value.index_skip_topk_offset = None
        self.assertEqual(build_dsa_indexer_groups(value, 4), {0: (0, 1), 2: (2, 3)})

    def test_old_models_and_mtp_keep_per_layer_indexer(self):
        value = config()
        value.index_topk_freq = 1
        self.assertEqual(
            build_dsa_indexer_groups(value, 3), {0: (0,), 1: (1,), 2: (2,)}
        )
        value.is_mtp = True
        value.indexer_types = ["shared"]
        self.assertTrue(dsa_layer_has_indexer(value, 0))
        value.attn_config.is_sparse = False
        self.assertFalse(dsa_layer_has_indexer(value, 0))

    def test_short_explicit_pattern_cannot_fall_back_to_frequency(self):
        with self.subTest(field="indexer_types"):
            value = config()
            value.indexer_types = ["full", "shared"]
            with self.assertRaisesRegex(
                ValueError, "indexer_types does not cover layer 2"
            ):
                build_dsa_indexer_groups(value, 4)
        with self.subTest(field="index_topk_pattern"):
            value = config()
            value.index_topk_pattern = "FS"
            with self.assertRaisesRegex(
                ValueError, "index_topk_pattern does not cover layer 2"
            ):
                build_dsa_indexer_groups(value, 4)

    def test_hot_capacity_scales_with_requests_and_speculative_queries(self):
        self.assertEqual(
            BaseModel._sparse_kv_offload_max_selected_rows(2048, 512, 150, 3),
            150 * 4 * 2048,
        )
        self.assertEqual(
            BaseModel._sparse_kv_offload_max_selected_rows(4096, 2048, 2, 0), 8192
        )
        for rows in (0, -1, 1024):
            with self.subTest(rows=rows), self.assertRaisesRegex(
                ValueError, "hot_rows"
            ):
                BaseModel._sparse_kv_offload_max_selected_rows(rows, 2048, 2, 3)
        with self.assertRaisesRegex(ValueError, "positive int32"):
            BaseModel._sparse_kv_offload_max_selected_rows(2**31, 2048, 1, 0)

    def test_source_only_cache_descriptors_and_offload(self):
        value = config()
        Glm5._post_build_model_config(value)
        sources = [
            layer
            for layer, descs in enumerate(value.kv_cache_spec_descs)
            if any(desc.tag == "indexer_kv" for desc in descs)
        ]
        self.assertEqual(sources, [0, 1, 2, *range(6, 78, 4)])
        model = SimpleNamespace(
            model_config=value,
            max_generate_batch_size=2,
            kv_cache_config=SimpleNamespace(
                sparse_kv_offload_hot_rows=2048,
                sparse_kv_offload_policy="rr",
            ),
        )
        Glm5._configure_sparse_kv_offload(model)
        runtime_groups = {
            layer: source
            for source, layers in build_dsa_indexer_groups(value, 78).items()
            for layer in layers
        }
        for layer, descs in enumerate(value.kv_cache_spec_descs):
            for desc in descs:
                if desc.tag == "default":
                    self.assertTrue(desc.offload.enabled)
                    self.assertEqual(desc.offload.max_selected_rows, 4096)
                    self.assertEqual(desc.offload.runtime_group, runtime_groups[layer])
                else:
                    self.assertIsNone(desc.offload)

    def test_shared_layers_do_not_request_missing_indexer_weights(self):
        weight = Glm5Weight.__new__(Glm5Weight)
        weight.model_config = config()
        weight._head_num = 128
        weight.nope_head_dim = weight.v_head_dim = 128
        weight.rope_head_dim = 64
        weight.kv_lora_rank = 512
        weight.q_use_lora = True
        weight._get_hf_ffn_layer_weight_info = lambda _: []
        indexer_names = {
            W.mla_indexer_qb_w,
            W.mla_indexer_k_w,
            W.mla_indexer_k_norm_w,
            W.mla_indexer_k_norm_b,
            W.mla_indexer_weights_proj_w,
        }
        for layer in (0, 2, 3, 5, 6, 77):
            names = {item.name for item in weight._get_hf_layer_weight_info(layer)}
            self.assertEqual(
                names & indexer_names, indexer_names if layer in (0, 2, 6) else set()
            )


if __name__ == "__main__":
    unittest.main()
