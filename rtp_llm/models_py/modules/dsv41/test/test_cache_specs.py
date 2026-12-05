"""V4.1 cache ownership and byte-layout contracts on the main descriptors."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class Descriptor:
    pass


def _load_specs():
    root = Path(__file__).resolve().parents[5]
    modules = {}
    for name in ("rtp_llm", "rtp_llm.models"):
        module = ModuleType(name)
        module.__path__ = [str(root.joinpath(*name.split(".")))]
        modules[name] = module
    ops = ModuleType("rtp_llm.ops")
    for name in (
        "CacheCapacityPolicyDesc",
        "CacheCpPolicyDesc",
        "CacheMemoryPolicyDesc",
        "CacheReusePolicyDesc",
        "CacheTailPolicyDesc",
        "KVCacheSpecDesc",
    ):
        setattr(ops, name, Descriptor)
    for name, members in {
        "CacheMemoryPlacement": ("HOST_PINNED",),
        "CpBlockSliceMode": ("PAYLOAD_BYTES", "EQUAL_BYTES"),
        "CpPrefillSliceLayout": ("PAYLOAD", "BLOCK_STRIDE"),
        "DataType": ("TYPE_UINT8", "TYPE_FP32"),
        "KVCacheSpecType": ("OPAQUE_KV", "OPAQUE_STATE"),
        "OpaqueBlockEntryCountMode": ("KERNEL_BLOCK_COMPRESSED", "STATE_RING"),
        "HybridAttentionType": ("NONE",),
    }.items():
        setattr(ops, name, SimpleNamespace(**{member: member for member in members}))
    modules[ops.__name__] = ops
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(
            "v41_specs_contract", root / "rtp_llm/models/dsv41_kv_cache.py"
        )
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result


SPECS = _load_specs()


class CacheSpecsTest(unittest.TestCase):
    def test_only_producer_layers_allocate_global_and_indexer_storage(self):
        descs = SPECS.build_v41_kv_cache_spec_descs(5, [0, 2, 2, 1, 1], [1, 3], 512)
        self.assertEqual(
            [[d.tag for d in layer] for layer in descs],
            [
                ["swa_kv"],
                ["swa_kv", "csa_kv", "indexer_kv_c2", "csa_state"],
                ["swa_kv"],
                ["swa_kv", "hca_kv", "indexer_kv"],
                ["swa_kv"],
            ],
        )
        self.assertEqual(descs[1][1].entry_elems, 288)
        self.assertEqual(descs[1][1].compression_ratio, 2)
        self.assertEqual(descs[3][1].compression_ratio, 1)
        self.assertEqual(descs[1][2].entry_elems, 68)
        self.assertEqual(descs[1][2].compression_ratio, 2)
        self.assertEqual(descs[3][2].compression_ratio, 1)
        self.assertIsNot(descs[1][2], descs[3][2])
        self.assertEqual(descs[1][3].entry_elems, 1024)
        self.assertEqual(descs[1][3].compression_ratio, 2)
        self.assertEqual(descs[1][3].state_ring_overlap, 0)

    def test_legacy_indexer_storage_is_an_explicit_compatibility_path(self):
        descs = SPECS.build_v41_kv_cache_spec_descs(
            2, [2, 1], [0, 1], 512, compact_indexer=False
        )
        self.assertEqual([layer[2].tag for layer in descs], ["indexer_kv"] * 2)
        self.assertEqual([layer[2].compression_ratio for layer in descs], [1, 1])

    def test_bounded_decoder_does_not_publish_swa_prefix(self):
        descs = SPECS.build_v41_kv_cache_spec_descs(
            5, [0, 2, 2, 1, 1], [1, 3], 512, bounded_replay=True
        )
        self.assertEqual(descs[2][0].tag, "swa_kv")
        self.assertEqual(descs[2][0].compression_ratio, 128)
        self.assertIs(descs[3][0], descs[4][0])
        self.assertEqual([d.tag for d in descs[3][1:]], ["hca_kv", "indexer_kv"])
        self.assertEqual(descs[4][0].tag, "decoder_swa_kv")
        self.assertEqual(descs[4][0].compression_ratio, 129)
        self.assertFalse(descs[4][0].reuse.enable_prefix_reuse)
        self.assertEqual(descs[4][0].entry_elems, 528)
        self.assertEqual(descs[4][0].block_stride_bytes_alignment, 16896)
        self.assertEqual(descs[4][0].cp.slice, "EQUAL_BYTES")
        self.assertTrue(descs[4][0].cp.scale_seq_size)

    def test_small_window_keeps_both_ring_strides_tma_aligned(self):
        descs = SPECS.build_v41_kv_cache_spec_descs(
            2, [0, 1], [1], 512, sliding_window=63, bounded_replay=True
        )
        for desc, entries in ((descs[0][0], 63), (descs[1][0], 64)):
            self.assertEqual(desc.compression_ratio, entries)
            self.assertFalse(desc.state_ring_include_gen_num_per_cycle)
            self.assertEqual(desc.block_stride_alignment_min_entries, 0)
            self.assertEqual(desc.block_stride_bytes_alignment, 16896)

    def test_nonpositive_window_cannot_describe_a_ring(self):
        for window in (0, -1):
            with (
                self.subTest(window=window),
                self.assertRaisesRegex(ValueError, "sliding_window"),
            ):
                SPECS.build_v41_kv_cache_spec_descs(
                    2, [0, 1], [1], 512, sliding_window=window
                )

    def test_cache_format_and_replay_modes_have_independent_namespaces(self):
        bounded = ModuleType("rtp_llm.models_py.modules.dsv41.bounded_replay")
        seeds = []
        for enabled in (False, True):
            bounded.enabled = lambda: enabled
            config = SimpleNamespace(
                attn_config=SimpleNamespace(
                    tokens_per_block=128,
                    kernel_tokens_per_block=128,
                    layer_compress_ratios=[0, 2],
                    v41_kv_source_layer_ids=[1],
                    size_per_head=512,
                    sliding_window=256,
                ),
                kv_cache_spec_descs=[],
                is_mtp=False,
                gen_num_per_cycle=5,
                num_layers=2,
                hybrid_attention_config=SimpleNamespace(),
            )
            with patch.dict(sys.modules, {bounded.__name__: bounded}), patch.dict(
                os.environ, {"DSV41_COMPACT_INDEXER_KV": "1"}
            ):
                SPECS.configure_v41_kv_cache(config)
            seeds.append(config.cache_key_hash_seed)
            self.assertNotIn(config.cache_key_hash_seed, (0, 0x4453563431525031))
            self.assertEqual(config.cache_min_replay_tokens, 262 if enabled else 1)
            self.assertEqual(config.kv_cache_spec_descs[0][0].compression_ratio, 261)
            self.assertEqual(
                config.kv_cache_spec_descs[1][0].compression_ratio,
                262 if enabled else 261,
            )
        self.assertNotEqual(*seeds)

    def test_compact_and_legacy_indexer_caches_cannot_share_reuse_keys(self):
        bounded = ModuleType("rtp_llm.models_py.modules.dsv41.bounded_replay")
        bounded.enabled = lambda: True
        seeds = []
        for compact in ("0", "1"):
            config = SimpleNamespace(
                attn_config=SimpleNamespace(
                    tokens_per_block=128,
                    kernel_tokens_per_block=128,
                    layer_compress_ratios=[2],
                    v41_kv_source_layer_ids=[0],
                    size_per_head=512,
                    sliding_window=128,
                ),
                kv_cache_spec_descs=[],
                is_mtp=False,
                gen_num_per_cycle=5,
                num_layers=1,
                hybrid_attention_config=SimpleNamespace(),
            )
            with patch.dict(sys.modules, {bounded.__name__: bounded}), patch.dict(
                os.environ, {"DSV41_COMPACT_INDEXER_KV": compact}
            ):
                SPECS.configure_v41_kv_cache(config)
            seeds.append(config.cache_key_hash_seed)
        self.assertNotEqual(*seeds)
        self.assertTrue(all(0 < seed < 2**63 for seed in seeds))

    def test_cache_geometry_has_a_role_independent_namespace(self):
        bounded = ModuleType("rtp_llm.models_py.modules.dsv41.bounded_replay")
        bounded.enabled = lambda: True

        def seed(window, gamma, *, draft=False):
            config = SimpleNamespace(
                attn_config=SimpleNamespace(
                    tokens_per_block=128,
                    kernel_tokens_per_block=128,
                    layer_compress_ratios=[2],
                    v41_kv_source_layer_ids=[0],
                    size_per_head=512,
                    sliding_window=window,
                ),
                kv_cache_spec_descs=[],
                is_mtp=draft,
                gen_num_per_cycle=gamma,
                num_layers=1,
                hybrid_attention_config=SimpleNamespace(),
            )
            SPECS.configure_v41_kv_cache(config)
            return config.cache_key_hash_seed

        with patch.dict(sys.modules, {bounded.__name__: bounded}):
            common = seed(128, 3)
            self.assertEqual(common, seed(128, 3, draft=True))
            self.assertNotEqual(common, seed(128, 0))
            self.assertNotEqual(common, seed(192, 3))

    def test_all_draft_layers_share_nonreusable_swa_spec(self):
        descs = SPECS.build_v41_kv_cache_spec_descs(
            3, [0, 0, 0], [], 512, bounded_replay=True, draft=True
        )
        self.assertEqual(
            [[d.tag for d in layer] for layer in descs], [["decoder_swa_kv"]] * 3
        )


if __name__ == "__main__":
    unittest.main()
