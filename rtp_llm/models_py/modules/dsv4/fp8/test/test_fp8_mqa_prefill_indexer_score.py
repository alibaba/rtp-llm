"""UT for DeepGEMM / Triton-fallback FP8 prefill & paged indexer score paths."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4._indexer_score_triton import v4_indexer_score
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_q_quant_triton as iqq
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as isc
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.ops.compute_ops import rtp_llm_ops

D, EB = fu.INDEXER_HEAD_DIM, fu.INDEXER_ENTRY_BYTES


def _setup_prefill(seed: int, S: int, T: int):
    torch.manual_seed(seed)
    bs, nb = 64, (T + 63) // 64
    q = torch.randn(1, S, 64, D, dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn(1, S, 64, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(T, D, dtype=torch.bfloat16, device="cuda") * 0.5
    pu8 = torch.zeros((nb + 1) * bs, EB, dtype=torch.uint8, device="cuda")
    p3d = pu8.view(nb + 1, bs, EB)
    sl = torch.arange(T, dtype=torch.int64, device="cuda") + bs
    fu.quantize_indexer_k(k, sl, p3d)
    kr = fu.dequantize_indexer_k(p3d, sl, out_dtype=torch.bfloat16)
    return q, w, pu8, kr.view(1, T, D).contiguous()


def _fp8_path(q, w, pu8, T: int, q_pos, ratio: int, bs: int = 64):
    B, S, H, _ = q.shape
    nb = (T + bs - 1) // bs
    kq = torch.empty((T, D), dtype=torch.float8_e4m3fn, device="cuda")
    ksu = torch.empty((T, 4), dtype=torch.uint8, device="cuda")
    bt = torch.arange(1, nb + 1, dtype=torch.int32, device="cuda").view(1, nb)
    rtp_llm_ops.cp_gather_indexer_k_quant_cache(
        pu8.view(pu8.shape[0] // bs, bs, EB), kq, ksu, bt, fu.t32([0, T], "cuda")
    )
    ks = ksu.view(torch.float32).squeeze(-1)
    qf, wf = iqq.indexer_q_fp8_quant_fold(q.contiguous(), w)
    ke = (
        ((q_pos.to(torch.int32) + 1) // ratio).clamp_max(T).reshape(S)
        if q_pos is not None
        else torch.full((S,), T, dtype=torch.int32, device="cuda")
    )
    z = torch.zeros(S, dtype=torch.int32, device="cuda")
    return isc.fp8_mqa_indexer_score(
        qf.view(S, H, D), wf.view(S, H), kq, ks, z, ke, clean_logits=True
    ).view(B, S, T)


def _compare(label: str, ref, cand, k_topk: int, q_pos=None, ratio: int = 1):
    if q_pos is not None:
        thr = ((q_pos.to(torch.int32) + 1) // ratio).clamp_max(cand.shape[-1])
        ok = torch.arange(cand.shape[-1], device="cuda").view(1, 1, -1) < thr.view(
            *thr.shape, 1
        )
        cand = torch.where(ok, cand, float("-inf"))
    rf = torch.where(torch.isfinite(ref), ref, 0.0)
    cf = torch.where(torch.isfinite(cand), cand, 0.0)
    smax = rf.abs().amax().item()
    assert smax == 0 or (rf - cf).abs().mean().item() < 0.10 * smax, label
    S, k_eff, bad, cnt = ref.shape[1], min(k_topk, ref.shape[2]), 0, 0
    for s in range(S):
        fin = torch.isfinite(ref[0, s]) & (ref[0, s] > float("-inf"))
        kr = min(k_eff, max(int(fin.sum().item()), 0))
        if kr < 16:
            continue
        cnt += 1
        ov = len(
            set(ref[0, s].topk(kr)[1].tolist()) & set(cand[0, s].topk(kr)[1].tolist())
        )
        bad += ov < int(kr * 0.95)
    assert bad <= max(1, cnt // 10), f"{label}: {bad}/{cnt}"


def test_prefill_fresh_continuation_and_long():
    cases = (
        ("fresh", 0, 128, 128, True, 16),
        ("continuation", 1, 8, 200, False, 32),
        ("long", 2, 4096, 4096, True, 64),
    )
    for lbl, seed, S, T, causal, kk in cases:
        q, w, pool, kr = _setup_prefill(seed, S, T)
        qp = (
            torch.arange(S, device="cuda", dtype=torch.int32).view(1, S)
            if causal
            else None
        )
        ref = v4_indexer_score(q, kr, w, q_pos=qp, compress_ratio=4)
        with fu.count_indexer_dispatch() as (cnt, fb):
            cand = _fp8_path(q, w, pool, T, qp, 4)
        _compare(lbl, ref, cand, kk, q_pos=qp, ratio=4)
        fu.assert_indexer_dispatch(cnt, fb, mode="mqa", expected_calls=1)


def _pack_pool(ks: list[torch.Tensor], bs: int):
    T, B = ks[0].shape[0], len(ks)
    bpr = (T + bs - 1) // bs
    tb = 1 + B * bpr
    pu8 = torch.zeros(tb * bs, EB, dtype=torch.uint8, device="cuda")
    p3d = pu8.view(tb, bs, EB)
    bt = torch.empty(B, bpr, dtype=torch.int32, device="cuda")
    kr = torch.empty(B, T, D, dtype=torch.bfloat16, device="cuda")
    for b, kb in enumerate(ks):
        base = 1 + b * bpr
        bt[b] = torch.arange(base, base + bpr, device="cuda", dtype=torch.int32)
        sl = torch.arange(T, device="cuda", dtype=torch.int64) + base * bs
        fu.quantize_indexer_k(kb, sl, p3d)
        kr[b] = fu.dequantize_indexer_k(p3d, sl, out_dtype=torch.bfloat16)
    return pu8, bt, kr


def _run_paged(seed: int, ctx: list[list[int]], tc: int, kk0: int, dk=False):
    torch.manual_seed(seed)
    B, S, H, bs = len(ctx), len(ctx[0]), 64, 64
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda")
    ks = [
        torch.randn(tc, D, dtype=torch.bfloat16, device="cuda") * 0.5
        + (float(b) if dk else 0.0)
        for b in range(B)
    ]
    pu8, bt, kr = _pack_pool(ks, bs)
    sr = v4_indexer_score(
        q.contiguous(), kr.contiguous(), w.contiguous(), q_pos=None, compress_ratio=4
    )
    qf, wf = iqq.indexer_q_fp8_quant_fold(q.contiguous(), w)
    ct = torch.tensor(ctx, dtype=torch.int32, device="cuda")
    with fu.count_indexer_dispatch() as (cnt, fb):
        sf = isc.fp8_paged_indexer_score(
            qf, wf.view(B * S, H), pu8, bt, ct, bs, max_ctx_len=tc
        ).view(B, S, tc)
    for b in range(B):
        for s in range(S):
            lv = ctx[b][s]
            r, c = sr[b, s, :lv], sf[b, s, :lv]
            assert (r - c).abs().mean().item() < 0.10 * r.abs().amax().item()
            kk = min(kk0, lv)
            ov = len(set(r.topk(kk)[1].tolist()) & set(c.topk(kk)[1].tolist()))
            assert ov >= kk - 2, f"row b={b} s={s}: overlap {ov}/{kk}"
    fu.assert_indexer_dispatch(cnt, fb, mode="paged", expected_calls=1, block_size=bs)


def test_decode_paged_variants():
    _run_paged(0, [[256]], 256, 32)
    _run_paged(1, [[100]], 512, 16)
    _run_paged(2, [[100], [200], [256], [64]], 256, 16)
    _run_paged(3, [[64, 129, 256], [33, 128, 200]], 256, 16, dk=True)


def bench_decode():
    if not isc.supports_paged_mqa_logits(torch.device("cuda"), 64):
        return
    for T in (256, 512, 1024, 2048, 4096):
        q = torch.randn(1, 1, 64, D, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(1, 1, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(T, D, dtype=torch.bfloat16, device="cuda")
        pu8, bt, _ = _pack_pool([k], 64)
        p3d = pu8.view(-1, 64, EB)
        sl = torch.arange(T, dtype=torch.int64, device="cuda") + 64
        ct = torch.tensor([[T]], dtype=torch.int32, device="cuda")
        qf, wf = iqq.indexer_q_fp8_quant_fold(q, w)
        t_bf = fu.bench_cuda_ms(
            lambda: v4_indexer_score(
                q,
                fu.dequantize_indexer_k(p3d, sl, out_dtype=torch.bfloat16)
                .view(1, T, D)
                .contiguous(),
                w,
                q_pos=None,
                compress_ratio=4,
            ),
            warmup=20,
            iters=200,
        )
        t_fp = fu.bench_cuda_ms(
            lambda: isc.fp8_paged_indexer_score(
                qf, wf.view(1, 64), pu8, bt, ct, 64, max_ctx_len=T
            ),
            warmup=20,
            iters=200,
        )
        print(f"    {T:5d} {t_bf*1e3:8.2f}us {t_fp*1e3:8.2f}us {t_bf/t_fp:6.2f}x")


if __name__ == "__main__":
    test_prefill_fresh_continuation_and_long()
    test_decode_paged_variants()
    bench_decode()
