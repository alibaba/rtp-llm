"""Stage 5b-1 — per-iteration KV all_gather restore-indices builder UT."""

import unittest

import torch
from dsv4_test_utils import eq, load_cp_module

CP = load_cp_module()


def _ctx(
    cp_size, chunk_len, padded, seq_full, *, gp=None, unpad=None, prefix=False, dev=None
):
    el = torch.empty(0, dtype=torch.long, device=dev)
    return CP.CPContext(
        cp_size,
        0,
        chunk_len,
        padded,
        seq_full,
        el,
        0,
        el if gp is None else gp,
        torch.empty(0, dtype=torch.bool, device=dev),
        el if unpad is None else unpad,
        seq_full,
        object(),
        unpad_restore_is_prefix=prefix,
    )


class CpKvAllgatherRestoreTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_triton_gather_cuda_parity(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(20261125)
        for h, dt in (
            (512, torch.bfloat16),
            (512, torch.float16),
            (1024, torch.float32),
            (2048, torch.float32),
            (13, torch.bfloat16),
        ):
            gat, res = (
                torch.randn(140, h, dtype=dt, device=dev),
                torch.randperm(140, device=dev)[:123],
            )
            ctx, ref = _ctx(4, 35, 140, 123, unpad=res, dev=dev), gat.index_select(
                0, res
            )
            out_buf = torch.empty_like(ref)
            got = CP._cp_restore_gathered_full_2d(gat, ctx, out=out_buf)
            self.assertTrue(
                eq(CP._cp_restore_gathered_full_2d(gat, ctx), ref)
                and got.data_ptr() == out_buf.data_ptr()
                and eq(got, ref)
            )
        freqs, gp = torch.complex(
            torch.randn(128, 32, device=dev), torch.randn(128, 32, device=dev)
        ), torch.randint(0, 150, (64,), dtype=torch.int64, device=dev)
        self.assertTrue(
            eq(
                CP.cp_freqs_cis_local(
                    freqs,
                    _ctx(
                        2,
                        64,
                        128,
                        64,
                        gp=gp,
                        unpad=torch.arange(64, device=dev),
                        prefix=True,
                        dev=dev,
                    ),
                ),
                freqs.index_select(0, gp.clamp_max(freqs.size(0) - 1)),
            )
        )


if __name__ == "__main__":
    unittest.main()
