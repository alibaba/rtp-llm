import unittest
from collections import Counter
from types import SimpleNamespace

from rtp_llm.utils.dsa_indexing import build_dsa_indexer_kv_slot_mapping
from rtp_llm.utils.glm5_layer_repeat import (
    build_execution_layers,
    checkpoint_layer_config,
    configure_glm5_layer_repeat,
    expand_repeated_layer_weights,
    glm5_loop_pass2_source_layer,
)


def config():
    return SimpleNamespace(
        model_type="glm_5",
        num_layers=78,
        is_mtp=False,
        attn_config=SimpleNamespace(use_mla=True, is_sparse=True),
        moe_layer_index=list(range(3, 78)),
        index_topk_freq=4,
        index_skip_topk_offset=3,
        eplb_config=SimpleNamespace(enable_eplb=lambda: False),
    )


class Glm5LayerRepeatTest(unittest.TestCase):
    def expand(self, c, block=(26, 54)):
        c._glm5_loop_layer_range = block
        configure_glm5_layer_repeat(c)
        return c

    def test_106_execution_layers_and_78_checkpoint_layers(self):
        c = self.expand(config())
        counts = Counter(c._glm5_layer_source_ids)
        block = range(26, 54)
        self.assertEqual(c.num_layers, 106)
        self.assertEqual([i for i in range(78) if counts[i] == 2], list(block))
        self.assertEqual(c.moe_layer_index, list(range(3, 106)))
        self.assertEqual(
            c._glm5_layer_source_ids,
            (*range(26), *block, *block, *range(54, 78)),
        )
        source = checkpoint_layer_config(c)
        self.assertEqual(source.num_layers, 78)
        self.assertEqual(source.moe_layer_index, list(range(3, 78)))
        self.assertEqual(len(source.indexer_types), 78)
        source.embedding_size = 123
        self.assertEqual(c.embedding_size, 123)
        self.expand(c)
        self.assertEqual(c.num_layers, 106)

    def test_second_pass_reads_first_pass_layers_without_owning_an_indexer(self):
        c = self.expand(config())
        mapping = build_dsa_indexer_kv_slot_mapping(c, c.num_layers)
        self.assertEqual(len(mapping), 106)
        self.assertEqual(max(mapping) + 1, 21)
        self.assertEqual(c.indexer_types[54:82], ["shared"] * 28)
        self.assertEqual(
            [glm5_loop_pass2_source_layer(c, layer_idx) for layer_idx in range(54, 82)],
            list(range(26, 54)),
        )
        for layer_idx in (0, 26, 53, 82, 105):
            self.assertIsNone(glm5_loop_pass2_source_layer(c, layer_idx))
        self.assertEqual(c.attn_config.indexer_topk, 2048)
        self.assertEqual(c.attn_config.sliding_window, 128)

    def test_loader_aliases_weights_and_initializes_each_source_once(self):
        c = self.expand(config())
        original = [{"weight": object()} for _ in range(78)]
        weights = SimpleNamespace(weights=original)
        expand_repeated_layer_weights(c, weights)
        self.assertEqual(len(weights.weights), 106)
        self.assertEqual(len({id(w) for w in weights.weights}), 78)
        created = []

        def create(i):
            created.append(i)
            return SimpleNamespace(logical_id=i, weights=weights.weights[i])

        def repeat(source, i):
            return SimpleNamespace(logical_id=i, weights=source.weights)

        layers = build_execution_layers(c, create, repeat)
        self.assertEqual(len(created), 78)
        for i, layer in enumerate(layers):
            self.assertEqual(layer.logical_id, i)
            self.assertIs(layer.weights, original[c._glm5_layer_source_ids[i]])
        with self.assertRaises(ValueError):
            expand_repeated_layer_weights(c, weights)

    def test_disabled_and_mtp_are_unchanged(self):
        c = config()
        self.expand(c, None)
        self.assertEqual(c.num_layers, 78)
        self.assertIs(checkpoint_layer_config(c), c)
        c.is_mtp = True
        c.num_layers = 1
        c.mtp_layer_offset = 78
        self.expand(c)
        self.assertEqual((c.num_layers, c.mtp_layer_offset), (1, 78))
        self.assertFalse(hasattr(c, "_glm5_layer_source_ids"))

    def test_invalid_selections_fail_before_config_mutation(self):
        for value in [
            [26, 53],
            [26, 26],
            [-1, 27],
            [58, 86],
            [False, 28],
            [26, 54.0],
            [0, 28],
            [27, 55],
            "26,54",
        ]:
            c = config()
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.expand(c, value)
            self.assertEqual(c.num_layers, 78)
            self.assertFalse(hasattr(c, "_glm5_layer_source_ids"))
        for change in [dict(num_layers=4), dict(model_type="deepseek3")]:
            c = config()
            c.__dict__.update(change)
            with self.assertRaises(ValueError):
                self.expand(c)

    def test_unsupported_attention_and_eplb_fail_without_mutation(self):
        for mode in ("dense_attention", "non_sparse", "eplb"):
            c = config()
            if mode == "dense_attention":
                c.attn_config.use_mla = False
            elif mode == "non_sparse":
                c.attn_config.is_sparse = False
            else:
                c.eplb_config.enable_eplb = lambda: True
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.expand(c)
            self.assertEqual(c.num_layers, 78)
            self.assertFalse(hasattr(c, "_glm5_layer_source_ids"))

    def test_prebuilt_kv_specs_are_rejected_without_mutation(self):
        c = config()
        c.kv_cache_spec_descs = [object()]
        with self.assertRaisesRegex(ValueError, "before building KV cache specs"):
            self.expand(c)
        self.assertEqual(c.num_layers, 78)

    def test_explicit_pattern_is_preserved_through_repeat_and_checkpoint_view(self):
        c = config()
        c.indexer_types = [
            "full" if i < 2 or (i - 2) % 4 == 0 else "shared" for i in range(78)
        ]
        pattern = c.indexer_types.copy()
        self.expand(c)
        self.assertEqual(c.indexer_types[:54], pattern[:54])
        self.assertEqual(c.indexer_types[54:82], ["shared"] * 28)
        self.assertEqual(c.indexer_types[82:], pattern[54:])
        self.assertEqual(checkpoint_layer_config(c).indexer_types, pattern)

    def test_checkpoint_python_helpers_use_source_layer_count(self):
        class SizingConfig(SimpleNamespace):
            def layer_size(self):
                return self.num_layers * 10

            def total_size(self):
                return self.layer_size() + 1

        c = self.expand(SizingConfig(**vars(config())))
        source = checkpoint_layer_config(c)
        self.assertEqual(source.total_size(), 781)
        self.assertEqual(c.total_size(), 1061)
        source.num_layers = 77
        self.assertEqual(c.num_layers, 106)

    def test_invalid_execution_plan_and_checkpoint_weight_count(self):
        c = self.expand(config())
        c.num_layers = 104
        with self.assertRaisesRegex(ValueError, "execution plan"):
            self.expand(c)
        with self.assertRaisesRegex(ValueError, "execution plan"):
            build_execution_layers(c, lambda i: i, lambda s, i: i)
        with self.assertRaisesRegex(ValueError, "original checkpoint"):
            expand_repeated_layer_weights(c, SimpleNamespace(weights=[{}] * 77))

    def test_disabled_helpers_preserve_normal_model(self):
        c = config()
        weights = SimpleNamespace(weights=[{} for _ in range(78)])
        original = weights.weights
        expand_repeated_layer_weights(c, weights)
        self.assertIs(weights.weights, original)
        self.assertEqual(build_execution_layers(c, lambda i: i, None), list(range(78)))

    def test_rejects_other_ranges_and_attention_geometry(self):
        with self.assertRaisesRegex(ValueError, "checkpoint layers"):
            self.expand(config(), [30, 58])
        c = config()
        c.attn_config.indexer_topk = 1024
        with self.assertRaisesRegex(ValueError, "index_topk"):
            self.expand(c)
        c = config()
        c.attn_config.sliding_window = 64
        with self.assertRaisesRegex(ValueError, "128-token"):
            self.expand(c)
        c = config()
        c.index_topk_freq = 2
        with self.assertRaisesRegex(ValueError, "indexer layout"):
            self.expand(c)

    def test_runtime_override_cannot_restore_pass2_indexer_or_change_window(self):
        c = self.expand(config())
        c.indexer_types[54] = "full"
        with self.assertRaisesRegex(ValueError, "indexer layout"):
            self.expand(c)
        c.indexer_types[54] = "shared"
        c.attn_config.sliding_window = 256
        with self.assertRaisesRegex(ValueError, "attention geometry"):
            self.expand(c)


if __name__ == "__main__":
    unittest.main()
