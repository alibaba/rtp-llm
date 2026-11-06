import unittest

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.minimax_m3pro_config import finalize_m3pro_kv_cache
from rtp_llm.models.minimax_m3pro_kv_cache import (
    INDEX_K_TAG,
    MAIN_KV_TAG,
    build_m3pro_kv_cache_descs,
)
from rtp_llm.ops import DataType, KVCacheSpecType


class MiniMaxM3ProKVCacheTest(unittest.TestCase):
    def test_native_default_page_size_is_set_to_checkpoint_block_size(self):
        config = ModelConfig()
        self.assertEqual(
            (
                config.attn_config.tokens_per_block,
                config.attn_config.kernel_tokens_per_block,
            ),
            (8, 0),
        )
        config.num_layers = 68
        config.attn_config.kv_head_num = 1
        config.attn_config.size_per_head = 256
        config.m3pro_sparse_config = {"index_dim": 128}
        finalize_m3pro_kv_cache(config)
        self.assertEqual(
            (
                config.attn_config.tokens_per_block,
                config.attn_config.kernel_tokens_per_block,
            ),
            (16, 16),
        )

    def test_checkpoint_geometry_has_only_shared_kv_and_index_k(self):
        layers = build_m3pro_kv_cache_descs(68, 1, 256, 128)
        self.assertEqual(len(layers), 68)
        for layer in layers:
            self.assertEqual([desc.tag for desc in layer], [MAIN_KV_TAG, INDEX_K_TAG])
            self.assertEqual([desc.entry_elems for desc in layer], [260, 72])
            self.assertTrue(
                all(desc.cache_type == KVCacheSpecType.OPAQUE_KV for desc in layer)
            )
            self.assertTrue(all(desc.dtype == DataType.TYPE_UINT8 for desc in layer))

    def test_rejects_invalid_geometry(self):
        for dims in (
            (0, 1, 256, 128),
            (68, 0, 256, 128),
            (68, 1, 0, 128),
            (68, 1, 256, 127),
        ):
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                build_m3pro_kv_cache_descs(*dims)


if __name__ == "__main__":
    unittest.main()
