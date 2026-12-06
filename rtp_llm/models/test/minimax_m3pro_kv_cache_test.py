import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.minimax_m3pro import MiniMaxM3Pro
from rtp_llm.models.minimax_m3pro_config import finalize_m3pro_kv_cache
from rtp_llm.models.minimax_m3pro_dspark import (
    DSPARK_WINDOW_KV_TAG,
    MiniMaxM3ProDSpark,
)
from rtp_llm.models.minimax_m3pro_kv_cache import (
    INDEX_K_TAG,
    INDEX_TAIL_TAG,
    MAIN_KV_TAG,
    build_m3pro_kv_cache_descs,
)
from rtp_llm.ops import (
    CacheGroupType,
    CpBlockMappingMode,
    DataType,
    KVCacheSpecType,
    RoleType,
)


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

    def test_dspark_window_tag_matches_across_sharded_prefill_and_decode(self):
        with patch.dict(os.environ, {"RTP_LLM_M3PRO_DSPARK_WINDOW_POOL_BLOCKS": "512"}):
            for role, tp_size in ((RoleType.PREFILL, 8), (RoleType.DECODE, 1)):
                with self.subTest(role=role, tp_size=tp_size):
                    config = ModelConfig()
                    config.num_layers = 1
                    config.attn_config.sliding_window = 1024
                    model = MiniMaxM3ProDSpark.__new__(MiniMaxM3ProDSpark)
                    model.model_config = config
                    model.kv_cache_config = None
                    model.parallelism_config = SimpleNamespace(
                        role_type=role,
                        tp_size=tp_size,
                        prefill_cp_config=SimpleNamespace(
                            is_enabled=lambda: True, kv_cache_sharded=True
                        ),
                    )
                    model._apply_kv_cache_config(config, model.kv_cache_config)
                    with patch.object(MiniMaxM3Pro, "load"):
                        model.load()
                    desc = config.kv_cache_spec_descs[0][0]
                    self.assertEqual(desc.tag, DSPARK_WINDOW_KV_TAG)
                    self.assertEqual(desc.dtype, DataType.TYPE_BF16)
                    self.assertEqual(config.attn_config.tokens_per_block, 16)
                    if role == RoleType.PREFILL:
                        self.assertEqual(desc.group_type, CacheGroupType.FULL)
                        self.assertEqual(desc.capacity.explicit_block_num, 512)
                        self.assertIsNone(desc.cp)
                        self.assertTrue(desc.reuse.enable_prefix_reuse)
                    else:
                        self.assertEqual(desc.group_type, CacheGroupType.SWA)
                        self.assertEqual(desc.capacity.explicit_block_num, 512)
                        self.assertEqual(desc.cp.mapping, CpBlockMappingMode.NONE)
                        self.assertFalse(desc.reuse.enable_prefix_reuse)
                        self.assertEqual(desc.tail.active_tail_blocks, 65)

    def test_dspark_window_rejects_unsharded_prefill_before_loading(self):
        model = MiniMaxM3ProDSpark.__new__(MiniMaxM3ProDSpark)
        model.model_config = ModelConfig()
        model.model_config.num_layers = 1
        model.model_config.attn_config.sliding_window = 1024
        model.kv_cache_config = None
        model.parallelism_config = SimpleNamespace(
            role_type=RoleType.PREFILL,
            tp_size=1,
            prefill_cp_config=SimpleNamespace(
                is_enabled=lambda: False, kv_cache_sharded=False
            ),
        )
        with patch.dict(os.environ, {"RTP_LLM_M3PRO_DSPARK_WINDOW_POOL_BLOCKS": "512"}):
            model._apply_kv_cache_config(model.model_config, model.kv_cache_config)
            with patch.object(MiniMaxM3Pro, "load") as load:
                with self.assertRaisesRegex(ValueError, "requires sharded CP Prefill"):
                    model.load()
                load.assert_not_called()

    def test_dspark_rejects_empty_cache_descriptors(self):
        for specs in ([], [[]]):
            with self.subTest(specs=specs):
                with self.assertRaisesRegex(ValueError, "requires a draft KV cache spec"):
                    MiniMaxM3ProDSpark._configure_sharded_prefill_cache(
                        SimpleNamespace(kv_cache_spec_descs=specs),
                        None,
                        SimpleNamespace(role_type=RoleType.PREFILL),
                    )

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
