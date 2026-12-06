"""UT for ``indexer_q_fp8_quant_fold``, ``indexer_q_rope_fp8_quant_fold``, and flat 2D Q."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

try:
    from rtp_llm.models_py.modules.dsv4._rope_only_triton import rope_only_inplace
    from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
        INDEXER_HEAD_DIM as D,
    )
    from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
        indexer_q_fp8_quant_fold as q_fold,
    )
    from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
        indexer_q_rope_fp8_quant_fold as q_rope_fold,
    )
except Exception as exc:
    if "libth_transformer_config.so" not in str(exc):
        raise
    _qm = fu.load_fp8_submodule(
        "dsv4_indexer_q_quant_triton", "_indexer_q_quant_triton.py"
    )
    _rm = fu.load_fp8_submodule("dsv4_rope_only_triton", "../_rope_only_triton.py")
    D, q_fold, q_rope_fold = (
        _qm.INDEXER_HEAD_DIM,
        _qm.indexer_q_fp8_quant_fold,
        _qm.indexer_q_rope_fp8_quant_fold,
    )
    rope_only_inplace = _rm.rope_only_inplace


def _freqs(T: int, rhd: int) -> torch.Tensor:
    th = torch.randn(T, rhd // 2, dtype=torch.float32, device="cuda")
    return torch.complex(th.cos(), th.sin()).contiguous()


def _assert_fused(
    q: torch.Tensor, w: torch.Tensor, freqs: torch.Tensor, rd: int
) -> None:
    qo = q.clone()
    rope_only_inplace(qo[..., -rd:], freqs)
    rf, rw = q_fold(qo.contiguous(), w)
    cf, cw = q_rope_fold(q.contiguous(), w, freqs, rd)
    d = (
        cf.view(torch.uint8).to(torch.int16) - rf.view(torch.uint8).to(torch.int16)
    ).abs()
    assert int(d.max().item()) <= 1 and torch.allclose(cw, rw, rtol=1e-3, atol=1e-4)


def test_quant_round_trip_zero_and_score_equivalence():
    torch.manual_seed(0)
    q = torch.randn(1, 1, 64, D, dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn(1, 1, 64, dtype=torch.bfloat16, device="cuda")
    qf, wf = q_fold(q, w)
    sw = torch.where(w.float().abs() > 1e-3, w.float(), 1.0)
    assert (
        (qf.float() * (wf / sw).unsqueeze(-1) - q.float()).abs()
        / (q.float().abs() + 1e-6)
    ).amax().item() < 0.15

    for seed, T, H in ((1, 32, 8), (2, 16, 4)):
        torch.manual_seed(seed)
        qs = torch.randn(1, 1, H, D, dtype=torch.bfloat16, device="cuda") * 0.4
        ks = torch.randn(1, T, D, dtype=torch.bfloat16, device="cuda") * 0.4
        ws = torch.randn(1, 1, H, dtype=torch.float32, device="cuda")
        q2, w2 = q_fold(qs, ws)
        ref = (
            torch.relu(torch.einsum("bshd,btd->bsht", qs.float(), ks.float()))
            * ws.unsqueeze(-1)
        ).sum(2)
        cnd = (
            torch.relu(torch.einsum("bshd,btd->bsht", q2.float(), ks.float()))
            * w2.unsqueeze(-1)
        ).sum(2)
        assert (ref - cnd).abs().mean().item() < 0.10 * ref.abs().amax().item()
        kk = min(8, T)
        assert (
            len(
                set(ref.topk(kk, -1)[1].squeeze().tolist())
                & set(cnd.topk(kk, -1)[1].squeeze().tolist())
            )
            >= kk - 2
        )

    qz, _ = q_fold(
        torch.zeros(1, 1, 4, D, dtype=torch.bfloat16, device="cuda"),
        torch.ones(1, 1, 4, dtype=torch.bfloat16, device="cuda"),
    )
    assert (qz.view(torch.uint8) == 0).all()


def test_fused_rope_quant_shapes_group_heads_and_cuda_parity():
    from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
        _get_cuda_indexer_q_rope_op,
        _indexer_q_rope_fp8_quant_fold_impl,
    )

    torch.manual_seed(3)
    for sh, wdt, rd in (
        ((1, 17, 64), torch.bfloat16, 64),
        ((3, 1, 64), torch.float32, 64),
        ((2, 5, 7), torch.bfloat16, 32),
    ):
        _assert_fused(
            torch.randn(*sh, D, dtype=torch.bfloat16, device="cuda") * 0.25,
            torch.randn(*sh, dtype=wdt, device="cuda"),
            _freqs(sh[0] * sh[1], rd),
            rd,
        )

    q = torch.randn(1, 17, 64, D, dtype=torch.bfloat16, device="cuda") * 0.25
    w, freqs = torch.randn(1, 17, 64, dtype=torch.bfloat16, device="cuda"), _freqs(
        17, 64
    )
    rf, rw = q_rope_fold(q, w, freqs, 64, group_heads=1)
    for gh in (2, 4, 8, 16):
        cf, cw = q_rope_fold(q, w, freqs, 64, group_heads=gh)
        assert torch.equal(cf.view(torch.uint8), rf.view(torch.uint8)) and torch.equal(
            cw, rw
        )

    qb = torch.randn(1, 1024, 64, D, dtype=torch.bfloat16, device="cuda") * 0.25
    wb, fb = torch.randn(1, 1024, 64, dtype=torch.bfloat16, device="cuda"), _freqs(
        1024, 64
    )
    af, aw = q_rope_fold(qb, wb, fb, 64)
    sf, sw = q_rope_fold(qb, wb, fb, 64, group_heads=1)
    assert torch.equal(af.view(torch.uint8), sf.view(torch.uint8)) and torch.equal(
        aw, sw
    )

    assert _get_cuda_indexer_q_rope_op() is not None
    torch.manual_seed(99)
    for T in (1, 16, 256, 11548):
        for wdt in (torch.bfloat16, torch.float32):
            qt = torch.randn(1, T, 64, D, dtype=torch.bfloat16, device="cuda") * 0.25
            wt, ft = torch.randn(1, T, 64, dtype=wdt, device="cuda"), _freqs(T, 64)
            cf, cw = q_rope_fold(qt, wt, ft, 64)
            tf, tw = _indexer_q_rope_fp8_quant_fold_impl(
                qt, wt, ft, 64, allow_cuda=False
            )
            d = (
                cf.view(torch.uint8).to(torch.int16)
                - tf.view(torch.uint8).to(torch.int16)
            ).abs()
            assert int(d.max().item()) == 0 and torch.equal(cw, tw)


if __name__ == "__main__":
    test_quant_round_trip_zero_and_score_equivalence()
    test_fused_rope_quant_shapes_group_heads_and_cuda_parity()
