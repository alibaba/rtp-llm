import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.models.minimax_m3pro_kv_cache import INDEX_K_TAG, MAIN_KV_TAG
from rtp_llm.models_py.modules.minimax_m3pro.kv_cache_utils import (
    create_m3pro_cache_store_writer,
)


class _Cache:
    def __init__(self):
        self.layers = [
            [SimpleNamespace(tag=MAIN_KV_TAG), SimpleNamespace(tag=INDEX_K_TAG)]
        ]

    def get_layer_cache_groups(self, layer_id):
        return self.layers[layer_id]


class M3ProCacheStoreTest(unittest.TestCase):
    def test_writer_publishes_both_layer_tags(self):
        calls = []

        def create_writer(inputs, _kv_cache):
            return lambda cache: calls.append((inputs.name, cache.tag))

        inputs = {
            MAIN_KV_TAG: SimpleNamespace(name="main"),
            INDEX_K_TAG: SimpleNamespace(name="index"),
        }
        with patch(
            "rtp_llm.models_py.modules.minimax_m3pro.kv_cache_utils."
            "_create_write_cache_store_impl",
            side_effect=create_writer,
        ):
            writer = create_m3pro_cache_store_writer(_Cache(), inputs)
            self.assertIsNotNone(writer)
            writer(0)
        self.assertEqual(calls, [("main", MAIN_KV_TAG), ("index", INDEX_K_TAG)])

    def test_writer_rejects_one_sided_store_plan(self):
        inputs = {
            MAIN_KV_TAG: SimpleNamespace(name="main"),
            INDEX_K_TAG: SimpleNamespace(name="index"),
        }
        with patch(
            "rtp_llm.models_py.modules.minimax_m3pro.kv_cache_utils."
            "_create_write_cache_store_impl",
            side_effect=[object(), None],
        ):
            with self.assertRaisesRegex(RuntimeError, "publish main and index"):
                create_m3pro_cache_store_writer(_Cache(), inputs)


if __name__ == "__main__":
    unittest.main()
