import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.minimax_m3pro import MiniMaxM3Pro
from rtp_llm.models.minimax_m3pro_config import finalize_m3pro_kv_cache
from rtp_llm.models.minimax_m3pro_kv_cache import (
    INDEX_K_TAG,
    INDEX_TAIL_TAG,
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

    def test_m4_compressed_index_and_tail_geometry(self):
        layers = build_m3pro_kv_cache_descs(68, 1, 256, 128)
        self.assertEqual(len(layers), 68)
        for layer in layers:
            self.assertEqual([desc.tag for desc in layer], [MAIN_KV_TAG, INDEX_K_TAG, INDEX_TAIL_TAG])
            self.assertEqual([desc.entry_elems for desc in layer], [260, 18, 128])
            self.assertTrue(
                all(desc.cache_type == KVCacheSpecType.OPAQUE_KV for desc in layer[:2])
            )
            self.assertTrue(all(desc.dtype == DataType.TYPE_UINT8 for desc in layer[:2]))
            self.assertEqual(layer[2].cache_type, KVCacheSpecType.OPAQUE_STATE)
            self.assertEqual(layer[2].dtype, DataType.TYPE_BF16)

    def test_host_main_kv_rejects_cuda_graph_before_model_load(self):
        for host_blocks, enable_cuda_graph, pp_size in (
            (0, True, 1), (32, False, 1), (32, True, 1), (32, True, 2)
        ):
            with self.subTest(
                host_blocks=host_blocks, enable_cuda_graph=enable_cuda_graph, pp_size=pp_size
            ), patch.dict(
                os.environ, {"RTP_LLM_M3PRO_HOST_MAIN_BLOCKS": str(host_blocks)}
            ):
                model = MiniMaxM3Pro.__new__(MiniMaxM3Pro)
                model.hw_kernel_config = SimpleNamespace(
                    enable_cuda_graph=enable_cuda_graph
                )
                model.parallelism_config = SimpleNamespace(pp_size=pp_size)
                model.model_config = SimpleNamespace(
                    kv_cache_spec_descs=build_m3pro_kv_cache_descs(1, 1, 256, 128)
                )
                with patch.object(BaseModel, "load") as load:
                    if host_blocks and enable_cuda_graph and pp_size == 1:
                        with self.assertRaisesRegex(
                            ValueError, "Host Main KV requires eager"
                        ):
                            model.load()
                        load.assert_not_called()
                    else:
                        model.load()
                        load.assert_called_once_with(skip_python_model=False)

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
