import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.minimax_m3pro.attention import (
    _split_config,
    m3pro_sparse_attention,
    m3pro_sparse_attention_out,
    m3pro_sparse_attention_reference,
    m3pro_sparse_attention_workspace,
)
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
    main_k_views,
    write_main_k,
)


def _quantize_e4m3(values):
    scale = (values.float().abs().amax(-1) / 448.0).clamp_min(1e-12)
    quantized = (
        (values.float() / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    return quantized, scale


class M3ProSplitConfigTest(unittest.TestCase):
    def test_split_boundaries(self):
        device = torch.device("cuda:0")
        shapes = {
            0: None, 1: 16, 2: 16, 3: 8, 4: 8, 5: 16,
            13: 16, 14: 4, 18: 4, 19: 16, 32: 16, 33: 2,
            37: 8, 38: 16, 56: 16, 57: 8, 112: 8, 113: 8,
            120: 8, 121: 4, 240: 4, 241: 4, 249: 4, 250: 2,
            256: 2, 257: None,
        }
        _split_config.cache_clear()
        self.addCleanup(_split_config.cache_clear)
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            for queries, expected_split_count in shapes.items():
                with self.subTest(queries=queries):
                    config = _split_config(device, queries, 128)
                    self.assertEqual(config.count if config else None, expected_split_count)
                    if config is not None:
                        self.assertEqual(128 % config.count, 0)
            self.assertIsNone(_split_config(device, 16, 127))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProAttentionTest(unittest.TestCase):
    def test_sparse_attention_matches_fp32_oracle(self):
        torch.manual_seed(37)
        pages = 7
        main_values = torch.randn(
            pages * PAGE_SIZE, 256, device="cuda", dtype=torch.bfloat16
        )
        cache = torch.zeros(
            pages, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        slots = torch.arange(pages * PAGE_SIZE, device="cuda", dtype=torch.int64)
        write_main_k(main_values, slots, cache)
        main_k, main_scale = main_k_views(cache)

        q_values = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)
        q, q_scale = _quantize_e4m3(q_values)
        block_table = torch.tensor(
            [[3, 1, 6, 0, 5], [2, 4, 0, 6, 1]],
            device="cuda",
            dtype=torch.int32,
        )
        selected = torch.empty(2, 16, 4, device="cuda", dtype=torch.int32)
        selected[0, 0::2] = torch.tensor([0, 2, 1, 3], device="cuda")
        selected[0, 1::2] = torch.tensor([0, 2, -1, -1], device="cuda")
        selected[1, 0::2] = torch.tensor([1, 0, 2, -1], device="cuda")
        selected[1, 1::2] = torch.tensor([1, 2, -1, -1], device="cuda")
        batch_ids = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        positions = torch.tensor([61, 36], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([62, 37], device="cuda", dtype=torch.int32)
        actual = m3pro_sparse_attention(
            q,
            main_k,
            block_table,
            selected,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
            output_dtype=torch.float32,
        )

        q_ref = q.float() * q_scale.unsqueeze(-1)
        k_ref = main_k.float() * main_scale.unsqueeze(-1)
        expected = torch.zeros_like(actual)
        for row in range(2):
            batch = int(batch_ids[row])
            for index_head in range(16):
                logical = selected[row, index_head]
                tokens = []
                for block in logical.tolist():
                    if block < 0:
                        continue
                    page = int(block_table[batch, block])
                    base = block * PAGE_SIZE
                    count = min(PAGE_SIZE, int(positions[row]) + 1 - base)
                    if count > 0:
                        tokens.extend((page, offset) for offset in range(count))
                physical_pages = torch.tensor(
                    [page for page, _ in tokens], device="cuda", dtype=torch.long
                )
                offsets = torch.tensor(
                    [offset for _, offset in tokens], device="cuda", dtype=torch.long
                )
                keys = k_ref[physical_pages, offsets]
                for local_head in range(8):
                    head = index_head * 8 + local_head
                    logits = (q_ref[row, head] @ keys.T) / (256**0.5)
                    expected[row, head] = torch.softmax(logits, -1) @ keys[:, :192]
        torch.testing.assert_close(actual, expected, rtol=4e-3, atol=4e-3)

    def test_invalid_batch_rows_are_zero(self):
        pages = 2
        cache = torch.zeros(
            pages, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        values = torch.randn(
            pages * PAGE_SIZE, 256, dtype=torch.bfloat16, device="cuda"
        )
        slots = torch.arange(values.shape[0], dtype=torch.int64, device="cuda")
        write_main_k(values, slots, cache)
        main_k, main_scale = main_k_views(cache)
        q_values = torch.randn(2, 128, 256, dtype=torch.bfloat16, device="cuda")
        q, q_scale = _quantize_e4m3(q_values)
        block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        selected = torch.zeros(2, 16, 1, dtype=torch.int32, device="cuda")
        batch_ids = torch.tensor([-1, 1], dtype=torch.int32, device="cuda")
        positions = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
        lengths = torch.tensor([1], dtype=torch.int32, device="cuda")
        actual = m3pro_sparse_attention(
            q,
            main_k,
            block_table,
            selected,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
            output_dtype=torch.float32,
        )
        expected = m3pro_sparse_attention_reference(
            q,
            main_k,
            block_table,
            selected,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue((actual == 0).all())

    def test_top128_out_replays_in_cuda_graph(self):
        torch.manual_seed(43)
        queries = 2
        pages = 128
        main_values = torch.randn(
            pages * PAGE_SIZE, 256, device="cuda", dtype=torch.bfloat16
        )
        cache = torch.zeros(
            pages, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        slots = torch.arange(pages * PAGE_SIZE, device="cuda", dtype=torch.int64)
        write_main_k(main_values, slots, cache)
        main_k, main_scale = main_k_views(cache)
        q_values = torch.randn(queries, 128, 256, device="cuda", dtype=torch.bfloat16)
        q, q_scale = _quantize_e4m3(q_values)
        block_table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(
            queries, 1
        )
        selected = (
            torch.arange(pages, device="cuda", dtype=torch.int32)
            .view(1, 1, pages)
            .repeat(queries, 16, 1)
        )
        batch_ids = torch.arange(queries, device="cuda", dtype=torch.int32)
        positions = torch.full(
            (queries,), pages * PAGE_SIZE - 1, device="cuda", dtype=torch.int32
        )
        lengths = positions + 1
        output = torch.empty(queries, 128, 192, device="cuda", dtype=torch.bfloat16)
        workspace = m3pro_sparse_attention_workspace(q, selected)
        if torch.cuda.get_device_capability(q.device) == (10, 3):
            self.assertIsNotNone(workspace)
        else:
            self.assertIsNone(workspace)
        m3pro_sparse_attention(
            q,
            main_k,
            block_table,
            selected,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
            output=output,
            workspace=workspace,
        )

        def run():
            m3pro_sparse_attention_out(
                q,
                main_k,
                block_table,
                selected,
                batch_ids,
                positions,
                lengths,
                page_size=PAGE_SIZE,
                query_scale=q_scale,
                key_scale_cache=main_scale,
                output=output,
                workspace=workspace,
            )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        replacement_q, replacement_scale = _quantize_e4m3(torch.randn_like(q_values))
        q.copy_(replacement_q)
        q_scale.copy_(replacement_scale)
        graph.replay()
        replay_output = output.clone()
        run()
        torch.testing.assert_close(output, replay_output, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
