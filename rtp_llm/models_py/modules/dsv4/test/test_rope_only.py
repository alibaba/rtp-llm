from __future__ import annotations

import unittest

import torch
from dsv4_test_utils import load_dsv4_module, make_freqs_cis


def _eager_apply_rope_inplace(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    xc = torch.view_as_complex(x.float().unflatten(-1, (x.size(-1) // 2, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    freqs_flat = freqs_cis.reshape(-1, freqs_cis.shape[-1])
    if xc.ndim == 4:
        shape = (
            (xc.size(0), 1, 1, xc.size(-1))
            if freqs_flat.shape[0] == xc.size(0)
            else (xc.size(0), xc.size(1), 1, xc.size(-1))
        )
    else:
        shape = (
            (xc.size(0), 1, xc.size(-1))
            if freqs_flat.shape[0] == xc.size(0)
            else (xc.size(0), xc.size(1), xc.size(-1))
        )
    x.copy_(torch.view_as_real(xc * freqs_flat.view(*shape)).flatten(-2))
    return x


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class RopeOnlyTest(unittest.TestCase):
    def test_rope_shapes(self):
        rope_only = load_dsv4_module(
            "_rope_only_triton.py", "_rope_only_triton"
        ).rope_only_inplace
        cases = [
            ("prefill_grouped", (1, 128, 64, 128), 128, False, 8, 130),
            ("prefill_scalar", (1, 96, 7, 128), 96, False, 1, 130),
            ("inverse", (1, 64, 16, 128), 64, True, 4, 131),
            ("decode_spec", (3, 2, 8, 128), 6, False, 4, 125),
            ("decode_flat", (6, 8, 128), 6, False, 4, 124),
        ]
        for label, shape, freq_rows, inv, gh, seed in cases:
            with self.subTest(case=label):
                torch.manual_seed(seed)
                base = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
                ref, cand = base.clone(), base.clone()
                freqs = make_freqs_cis(freq_rows, 64)
                _eager_apply_rope_inplace(ref[..., -64:], freqs, inverse=inv)
                rope_only(cand[..., -64:], freqs, inverse=inv, group_heads=gh)
                torch.cuda.synchronize()
                torch.testing.assert_close(cand, ref, rtol=0, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
