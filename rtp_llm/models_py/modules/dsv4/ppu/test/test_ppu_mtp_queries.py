import dataclasses
import unittest

import torch

from rtp_llm.device.device_type import is_ppu


@dataclasses.dataclass(frozen=True)
class Metadata:
    positions: torch.Tensor
    b_idx: torch.Tensor
    state_slots: torch.Tensor
    kv_slots: torch.Tensor
    token_to_req: torch.Tensor
    has_prefix: bool = True
    is_batched: bool = True
    seq_start_per_req: torch.Tensor = None
    cu_seq_per_req: torch.Tensor = None
    compressed_lens_per_token: torch.Tensor = None


@unittest.skipUnless(torch.cuda.is_available(), "requires a PPU test allocation")
class C4SpeculativeRingTest(unittest.TestCase):
    def test_native_compression_across_blocks_and_mtp_rollback(self):
        if not is_ppu():
            self.skipTest("requires PPU native kernels")
        from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import (
            build_decode_plan,
        )
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import compress4_decode

        torch.manual_seed(701)
        raw = torch.randn(2, 524, 512, device="cuda") * 0.2
        ape = torch.randn(8, 128, device="cuda") * 0.1
        tbl, starts = torch.tensor(
            [[5, 2], [3, 4]], device="cuda", dtype=torch.int32
        ), [254, 510]
        for ent in (8, 12):
            state = torch.zeros(6, ent, 512, device="cuda")
            for b, start in enumerate(starts):
                for p in range(start):
                    state[
                        ([5, 2] if b == 0 else [3, 4])[(p // 256) % 2], p % ent
                    ].copy_(raw[b, p])
            prefix_st, orig_raw = state.clone(), raw.clone()

            def step(off):
                pos = torch.tensor([s + off for s in starts], device="cuda")
                req = torch.arange(2, device="cuda")
                slots = tbl[req, (pos // 256) % 2].long() * ent + pos % ent
                plan, _ = build_decode_plan(
                    Metadata(pos, req, slots, slots, req.int()), tbl, ent, 256
                )
                ap = plan.view(torch.int32).cpu()
                for b, p in enumerate(pos.tolist()):
                    self.assertEqual(ap[b, 1].item(), slots[b].item())
                    if (p + 1) % 4 == 0:
                        for part in range(2):
                            w = p + 1 - 8 + 4 * part
                            blk = tbl[b, (w // 256) % 2].item()
                            exp_w = blk * (ent // 4) + (w % ent) // 4
                            self.assertEqual(ap[b, 2 + part].item(), exp_w)
                xs = torch.stack([raw[b, s + off] for b, s in enumerate(starts)])
                out = compress4_decode(state, xs, ape, plan)
                for b, p in enumerate(pos.tolist()):
                    if (p + 1) % 4 == 0:
                        h = raw[b, p - 7 : p + 1]
                        v = torch.cat([h[:4, :128], h[4:, 128:256]])
                        sc = torch.cat([h[:4, 256:384], h[4:, 384:512]]) + ape
                        exp = (sc.softmax(dim=0) * v).sum(dim=0)
                        torch.testing.assert_close(out[b], exp, atol=2e-6, rtol=2e-5)

            for off in range(4):
                step(off)
            if ent == 12:
                for width in (2, 3, 4):
                    for acc in range(1, width + 1):
                        with self.subTest(width=width, accepted=acc):
                            state.copy_(prefix_st)
                            raw.copy_(orig_raw)
                            for off in range(width):
                                step(off)
                            for b, start in enumerate(starts):
                                raw[b, start + acc].add_(0.15)
                            for off in range(acc, acc + 4):
                                step(off)


if __name__ == "__main__":
    unittest.main()
