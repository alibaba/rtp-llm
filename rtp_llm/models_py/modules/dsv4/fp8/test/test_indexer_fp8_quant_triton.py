"""UT for ``_indexer_quant_triton`` (quantize, dequantize, and score integration)."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

D, EB, FMAX = fu.INDEXER_HEAD_DIM, fu.INDEXER_ENTRY_BYTES, fu.FP8_E4M3_MAX


def ref_quantize_into_pool(
    k: torch.Tensor, sl: torch.Tensor, pool: torch.Tensor
) -> None:
    bs = pool.shape[1]
    sc = (k.abs().float().amax(-1).clamp(min=1e-12) / FMAX).contiguous()
    qf = (
        (k.float() / sc.unsqueeze(-1))
        .clamp(-FMAX, FMAX)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    flat = pool.view(pool.shape[0], bs * EB)
    for t, s in enumerate(sl.tolist()):
        if s >= 0:
            b, off = s // bs, s % bs
            flat[b, off * D : (off + 1) * D] = qf[t]
            flat[b, bs * D + off * 4 : bs * D + off * 4 + 4] = (
                sc[t : t + 1].contiguous().view(torch.uint8)
            )


def ref_dequantize_from_pool(
    pool: torch.Tensor, sl: torch.Tensor, out_dtype=torch.float32
) -> torch.Tensor:
    bs, flat = pool.shape[1], pool.view(pool.shape[0], pool.shape[1] * EB)
    out = torch.zeros(sl.shape[0], D, dtype=out_dtype, device=pool.device)
    for t, s in enumerate(sl.tolist()):
        if s >= 0:
            b, off = s // bs, s % bs
            q = flat[b, off * D : (off + 1) * D].view(torch.float8_e4m3fn).float()
            sc = (
                flat[b, bs * D + off * 4 : bs * D + off * 4 + 4]
                .view(torch.float32)
                .item()
            )
            out[t] = (q * sc).to(out_dtype)
    return out


def _mk(nb: int, bs: int) -> torch.Tensor:
    return torch.zeros(nb, bs, EB, dtype=torch.uint8, device="cuda")


def test_quantize_and_dequantize_round_trip():
    torch.manual_seed(0)
    for T, bs, nb, slots in (
        (8, 64, 2, None),
        (200, 64, 5, None),
        (4, 8, 2, [8, -1, 10, -1]),
        (6, 4, 3, [7, 11, 5, 9, 6, 10]),
    ):
        k = torch.randn(T, D, dtype=torch.bfloat16, device="cuda") * 0.5
        sm = (
            torch.arange(T, dtype=torch.int64, device="cuda") + bs
            if slots is None
            else fu.t64(slots, "cuda")
        )
        c, ref = _mk(nb, bs), _mk(nb, bs)
        fu.quantize_indexer_k(k, sm, c)
        ref_quantize_into_pool(k, sm, ref)
        assert torch.equal(c, ref)

    c0 = _mk(1, 8)
    c0_pre = c0.clone()
    fu.quantize_indexer_k(
        torch.empty(0, D, dtype=torch.bfloat16, device="cuda"),
        torch.empty(0, dtype=torch.int64, device="cuda"),
        c0,
    )
    assert torch.equal(c0, c0_pre)

    for T, bs, dt, tol in ((16, 32, torch.float32, 0.15), (8, 16, torch.bfloat16, 0.2)):
        k = torch.randn(T, D, dtype=torch.bfloat16, device="cuda") * 0.4
        sm, cache = torch.arange(T, dtype=torch.int64, device="cuda") + bs, _mk(2, bs)
        fu.quantize_indexer_k(k, sm, cache)
        rec = fu.dequantize_indexer_k(cache, sm, out_dtype=dt)
        assert (
            rec.dtype == dt
            and ((rec.float() - k.float()).abs() / (k.float().abs() + 1e-6))
            .amax()
            .item()
            < tol
        )
        if dt == torch.float32:
            assert torch.equal(
                rec, ref_dequantize_from_pool(cache, sm, out_dtype=torch.float32)
            )

    c_neg = _mk(2, 8)
    fu.quantize_indexer_k(
        torch.randn(4, D, dtype=torch.bfloat16, device="cuda"),
        fu.t64([8, 9, 10, 11], "cuda"),
        c_neg,
    )
    r_neg = fu.dequantize_indexer_k(
        c_neg, fu.t64([8, -1, 10, -1], "cuda"), out_dtype=torch.float32
    )
    assert (r_neg[1] == 0).all() and (r_neg[3] == 0).all()


def bench_quantize_decode():
    for B in (1, 4, 16, 64):
        k = torch.randn(B, D, dtype=torch.bfloat16, device="cuda")
        slots = torch.arange(B, dtype=torch.int64, device="cuda") + 64
        cache = _mk(max(1, (B + 63) // 64) + 1, 64)
        t_t = fu.bench_cuda_ms(
            ref_quantize_into_pool, k, slots, cache, warmup=10, iters=50
        )
        t_k = fu.bench_cuda_ms(
            fu.quantize_indexer_k, k, slots, cache, warmup=20, iters=200
        )
        assert t_k < t_t, f"quantize_indexer_k slower at B={B}: {t_k} vs {t_t}"


if __name__ == "__main__":
    test_quantize_and_dequantize_round_trip()
    bench_quantize_decode()
