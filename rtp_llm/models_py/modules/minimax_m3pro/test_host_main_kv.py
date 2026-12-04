import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import PAGE_SIZE
from rtp_llm.models_py.modules.minimax_m3pro.host_main_kv import (
    HostMainKVHotPages,
    begin_host_main_kv,
    stage_host_main_kv,
)


class HostMainKVPrefetchTest(unittest.TestCase):
    def _prepare(self, device):
        host = torch.arange(6 * PAGE_SIZE, dtype=torch.uint8).view(6, PAGE_SIZE, 1)
        slots = torch.tensor([3 * PAGE_SIZE + 2, -1], dtype=torch.int32, device=device)
        kwargs = dict(
            block_table=torch.tensor([[3, 1, 5, 2]], dtype=torch.int32, device=device),
            selected=torch.tensor([[1, 1, -1], [3, 0, 4]], dtype=torch.int32, device=device),
            query_batch_ids=torch.tensor([0, 0], dtype=torch.int32, device=device),
            query_positions=torch.tensor([PAGE_SIZE, 3 * PAGE_SIZE], device=device),
        )
        return host, slots, kwargs

    def _check_write_through(self, device):
        producer = torch.cuda.Stream(device) if device.type == "cuda" else None
        consumer = torch.cuda.Stream(device) if device.type == "cuda" else None
        with torch.cuda.stream(producer):
            host, slots, kwargs = self._prepare(device)
            reference = host.clone()
            hot_pages = HostMainKVHotPages(capacity=4)
            prefetch = begin_host_main_kv(host, slots, device, hot_pages=hot_pages, **kwargs)
            with stage_host_main_kv(reference, slots, device, **kwargs) as sync:
                expected_cache = sync.cache.cpu().clone()
                expected_slots = sync.write_slots.cpu()
                expected_table = sync.block_table.cpu()
                sync.cache.view(-1)[expected_slots[0]] = 255
        with torch.cuda.stream(consumer):
            with prefetch.consume() as stage:
                torch.testing.assert_close(stage.cache.cpu(), expected_cache)
                torch.testing.assert_close(stage.write_slots.cpu(), expected_slots)
                torch.testing.assert_close(stage.block_table.cpu(), expected_table)
                stage.cache.view(-1)[expected_slots[0]] = 255
            # Repopulation must see the committed bytes even on a hot hit.
            followup = begin_host_main_kv(host, slots, device, hot_pages=hot_pages, **kwargs)
            with followup.consume() as stage:
                self.assertEqual(stage.cache.view(-1)[expected_slots[0]].item(), 255)
        torch.testing.assert_close(host, reference)
        prefetch.cancel()
        with self.assertRaisesRegex(RuntimeError, "already consumed or canceled"):
            with prefetch.consume():
                self.fail("a prefetch can only be consumed once")

    def test_cpu_write_through(self):
        self._check_write_through(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_stream_handoff(self):
        self._check_write_through(torch.device("cuda"))

    def test_abandoned_stage_does_not_write(self):
        device = torch.device("cpu")
        host, slots, kwargs = self._prepare(device)
        reference = host.clone()
        cancelled = begin_host_main_kv(host, slots, device, **kwargs)
        cancelled.cancel()
        cancelled.cancel()
        with self.assertRaisesRegex(RuntimeError, "already consumed or canceled"):
            with cancelled.consume():
                self.fail("canceled prefetch must not produce a frame")

        prefetch = begin_host_main_kv(host, slots, device, **kwargs)
        with self.assertRaisesRegex(ValueError, "abort after write"):
            with prefetch.consume() as stage:
                stage.cache.fill_(255)
                raise ValueError("abort after write")
        torch.testing.assert_close(host, reference)


if __name__ == "__main__":
    unittest.main()
