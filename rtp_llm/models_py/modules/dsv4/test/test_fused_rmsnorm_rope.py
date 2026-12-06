"""UT for fused Q/KV-RMSNorm + partial RoPE (single Triton/CUDA kernel)."""

from __future__ import annotations

import unittest

import torch
from dsv4_test_utils import close

from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import (
    _fused_rmsnorm_rope_triton,
    _get_cuda_rmsnorm_rope_op,
    fused_rmsnorm_rope,
)
from rtp_llm.models_py.modules.dsv4.rope import (
    apply_rotary_emb_batched,
    precompute_freqs_cis,
)


def _ref_rmsnorm_rope(x, w, freqs, rd, *, eps=1e-6, inverse=False):
    x32 = x.clone().float()
    y = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    out = (y * w.float() if w is not None else y).to(x.dtype)
    rv, n_freq = out[..., -rd:], freqs.shape[0]
    if rv.shape[0] == n_freq:
        apply_rotary_emb_batched(rv, freqs, inverse=inverse)
    else:
        sh = (n_freq, 1, rv.size(2), rd) if rv.ndim == 4 else (n_freq, 1, rd)
        rt = rv.reshape(*sh).contiguous()
        apply_rotary_emb_batched(rt, freqs, inverse=inverse)
        rv.copy_(rt.reshape(rv.shape))
    return out


def _make_freqs(n: int, rd: int = 64, *, prefill: bool = False) -> torch.Tensor:
    fq = precompute_freqs_cis(
        dim=rd,
        seqlen=n + 16,
        original_seq_len=4096,
        base=10000.0,
        factor=1.0,
        beta_fast=32,
        beta_slow=1,
    ).to("cuda")
    return fq[:n] if prefill else fq[torch.randint(0, n + 16, (n,), device="cuda")]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedRmsnormRopeTest(unittest.TestCase):
    def test_cuda_triton_and_eager_parity(self):
        self.assertIsNotNone(_get_cuda_rmsnorm_rope_op())
        torch.manual_seed(123)
        for t in (1, 16, 256, 11548):
            fd, fp = _make_freqs(t, prefill=True), _make_freqs(
                max(t + 32, 2048), prefill=True
            )
            for h, d in ((64, 512), (1, 512), (64, 128)):
                sh = (1, t, h, d) if h > 1 else (1, t, d)
                x, wb = (
                    torch.randn(*sh, dtype=torch.bfloat16, device="cuda") * 0.4,
                    torch.rand(d, dtype=torch.bfloat16, device="cuda") + 0.5,
                )
                for use_w, use_pos, inv in (
                    (False, False, False),
                    (True, True, False),
                    (True, False, True),
                ):
                    w = wb if use_w else None
                    pos = (
                        torch.randint(
                            0, fp.shape[0], (t,), dtype=torch.int32, device="cuda"
                        )
                        if use_pos
                        else None
                    )
                    fq = fp if use_pos else fd
                    yc = fused_rmsnorm_rope(
                        x.clone(),
                        w,
                        fq,
                        64,
                        inverse=inv,
                        inplace=True,
                        position_ids=pos,
                    )
                    yt = _fused_rmsnorm_rope_triton(
                        x, w, fq, 64, inverse=inv, position_ids=pos
                    )
                    close(yc.float(), yt.float(), rtol=1e-2, atol=2e-2)
                    if t <= 256:
                        ye = _ref_rmsnorm_rope(
                            x, w, fq[pos] if pos is not None else fq, 64, inverse=inv
                        )
                        self.assertLessEqual(
                            float((yc.float() - ye.float()).abs().max()), 5e-2
                        )
        x384, w32, f10 = (
            torch.randn(2, 5, 8, 384, dtype=torch.bfloat16, device="cuda") * 0.4,
            torch.rand(384, dtype=torch.float32, device="cuda") + 0.5,
            _make_freqs(10),
        )
        self.assertLessEqual(
            float(
                (
                    fused_rmsnorm_rope(x384.clone(), w32, f10, 64, inplace=True).float()
                    - _fused_rmsnorm_rope_triton(x384, w32, f10, 64).float()
                )
                .abs()
                .max()
            ),
            2e-2,
        )


if __name__ == "__main__":
    unittest.main()
