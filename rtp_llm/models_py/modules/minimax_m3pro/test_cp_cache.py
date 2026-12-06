import unittest

import numpy as np

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import PAGE_SIZE
from rtp_llm.models_py.modules.minimax_m3pro.cp_cache import _plan_pages


class M3ProShardedPrefillPlanTest(unittest.TestCase):
    def test_cp8_chunked_history_and_current_page_mapping(self):
        cp_size = 8
        main = np.array([[11, 22, 33]], dtype=np.int32)
        index = np.array([[44, 55, 66]], dtype=np.int32)
        for prefix, end in ((0, 109), (109, 251), (251, 369)):
            with self.subTest(prefix=prefix, end=end):
                plans = [
                    _plan_pages([prefix], np.array([end - prefix]), main, index, cp_size, rank)
                    for rank in range(cp_size)
                ]
                table, _, reader_pages = plans[0]
                for other_table, _, other_pages in plans[1:]:
                    np.testing.assert_array_equal(table, other_table)
                    self.assertEqual(reader_pages, other_pages)
                history = np.concatenate([plan[1] for plan in plans], axis=1)
                prefix_pages = (prefix + PAGE_SIZE - 1) // PAGE_SIZE
                total_pages = (end + PAGE_SIZE - 1) // PAGE_SIZE
                logical_pages = np.arange(prefix_pages)
                np.testing.assert_array_equal(
                    history[:, table[0, :prefix_pages]],
                    np.vstack((main[0, logical_pages // cp_size], index[0, logical_pages // cp_size])),
                )
                np.testing.assert_array_equal(
                    table[0, prefix_pages:total_pages],
                    np.arange(history.shape[1], reader_pages),
                )
                self.assertEqual(len(set(table[0])), total_pages)

    def test_cp8_reuse_deduplicates_only_complete_stripes(self):
        cp_size = 8
        prefix = cp_size * PAGE_SIZE + 1
        main = np.array([[11, 22], [11, 22]], dtype=np.int32)
        index = np.array([[44, 55], [44, 55]], dtype=np.int32)
        table, history, _ = _plan_pages(
            [prefix, prefix], np.array([PAGE_SIZE, PAGE_SIZE]), main, index, cp_size, 0
        )
        np.testing.assert_array_equal(table[0, :cp_size], table[1, :cp_size])
        self.assertNotEqual(table[0, cp_size], table[1, cp_size])
        self.assertNotEqual(table[0, cp_size + 1], table[1, cp_size + 1])
        np.testing.assert_array_equal(history, [[11, 22, 22], [44, 55, 55]])


if __name__ == "__main__":
    unittest.main()
