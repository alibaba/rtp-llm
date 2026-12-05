"""C4 prefill output and retained state across aligned chunks and short tails."""

import unittest
from types import SimpleNamespace as NS

import torch

from rtp_llm.device.device_type import is_ppu


@unittest.skipUnless(is_ppu(), "requires a PPU")
class ChunkStateTest(unittest.TestCase):
    @torch.inference_mode()
    def test_reused_fp4_pages_preserve_payload_and_scales(self):
        from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import (
            gather_k,
        )

        ent, lens = 64, (63, 65, 129)
        cache = torch.randint(0, 256, (10, ent, 68), device="cuda", dtype=torch.uint8)
        tbl = torch.tensor(
            [[4, 2, 6], [4, 3, 7], [8, 5, 1]], device="cuda", dtype=torch.int32
        )
        cu = torch.tensor([0, 63, 128, 257], device="cuda", dtype=torch.int32)
        raw = cache.view(10, ent * 68)
        payload, scales = raw[:, : ent * 64].reshape(10, ent, 64).view(torch.int8), raw[
            :, ent * 64 :
        ].contiguous().view(torch.int32)
        ek, es = [], []
        for row, length in enumerate(lens):
            pos = torch.arange(length, device="cuda")
            blks = tbl[row, pos // ent].long()
            ek.append(payload[blks, pos % ent])
            es.append(scales[blks, pos % ent])
        cache[9].copy_(cache[4])
        tbl[1, 0] = 9
        k, s = gather_k(cache, tbl, cu, sum(lens), ent)
        torch.testing.assert_close(k, torch.cat(ek), rtol=0, atol=0)
        torch.testing.assert_close(s[:, 0], torch.cat(es), rtol=0, atol=0)

    def test_whole_and_chunk_state(self):
        from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import (
            build_plans,
        )
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import compress4

        torch.manual_seed(42)
        for rows in (8193, 16384, 16448, 16960, 65541):
            with self.subTest(rows=rows):
                x, ape = torch.randn(rows, 512, device="cuda"), torch.randn(
                    8, 128, device="cuda"
                )
                blks = (rows + 255) // 256
                tbl = torch.full((1, blks), -1, device="cuda", dtype=torch.int32)
                tbl[0, -2:] = torch.tensor([1, 2], device="cuda")
                whole = torch.zeros(
                    2 * ((rows + 8191) // 8192) + 3, 8, 512, device="cuda"
                )
                split = torch.zeros_like(whole)

                def run(pool, bt, start, end):
                    pos = torch.arange(start, end, device="cuda", dtype=torch.int64)
                    ids = bt[0, pos // 256].long()
                    bend = torch.minimum(
                        (pos // 256 + 1) * 256, torch.full_like(pos, end)
                    )
                    slots = torch.where(
                        (ids > 0) & (pos + 8 >= bend), ids * 8 + pos % 8, -1
                    )
                    st = torch.tensor([start], device="cuda")
                    meta = NS(
                        positions=pos,
                        b_idx=torch.zeros_like(pos),
                        is_batched=True,
                        seq_start_per_req=st,
                        state_slots=slots,
                        kv_slots=pos // 4,
                    )
                    c, w, _ = build_plans(meta, bt, 8, 256, None)
                    return compress4(pool, x[start:end], ape, c, w)[3::4].clone()

                exp = run(whole, tbl, 0, rows)
                ctbl, nid, outs = tbl.clone(), 3, []
                for start in range(0, rows, 8192):
                    end = min(start + 8192, rows)
                    last = (end + 255) // 256
                    for col in range(max(0, last - 2), last):
                        if int(ctbl[0, col]) < 0:
                            ctbl[0, col] = nid
                            nid += 1
                    outs.append(run(split, ctbl, start, end))
                torch.testing.assert_close(torch.cat(outs), exp, rtol=0, atol=0)
                torch.testing.assert_close(split[1:3], whole[1:3], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
