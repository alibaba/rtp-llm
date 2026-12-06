"""UT: 132B quantized indexer pool -> DeepGEMM / Triton ``fp8_paged_mqa_logits`` parity."""

from __future__ import annotations

import pytest
import torch

from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
    indexer_q_fp8_quant_fold,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import fp8_paged_indexer_score
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

D, EB = fu.INDEXER_HEAD_DIM, fu.INDEXER_ENTRY_BYTES


def _ue8m0_quant_k(kb: torch.Tensor):
    kf = kb.float()
    am = torch.clamp(kf.abs().max(-1, keepdim=True).values, min=1e-4)
    exp = torch.ceil(torch.log2(am / fu.FP8_E4M3_MAX))
    q = torch.clamp(kf * torch.exp2(-exp), -fu.FP8_E4M3_MAX, fu.FP8_E4M3_MAX)
    return q.to(torch.float8_e4m3fn).view(torch.uint8), torch.exp2(exp).squeeze(-1)


def _pack_132b(fb: torch.Tensor, sc: torch.Tensor, nb: int, bs: int) -> torch.Tensor:
    pool = torch.zeros(nb, bs, EB, dtype=torch.uint8, device=fb.device)
    p2d, sb = pool.view(nb, bs * EB), bs * D
    for i in range(fb.shape[0]):
        blk, off = i // bs, i % bs
        p2d[blk, off * D : (off + 1) * D] = fb[i]
        p2d[blk, sb + off * 4 : sb + (off + 1) * 4] = (
            sc[i : i + 1].view(torch.uint8).flatten()
        )
    return pool


@pytest.mark.parametrize("block_size", [32, 64])
def test_fp8_paged_indexer_score_via_deepgemm(block_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0xDEAD)
    dev, B, S, H, Tr = torch.device("cuda"), 2, 1, 64, 32
    K = torch.randn(B * Tr, D, dtype=torch.bfloat16, device=dev) * 0.5
    fb, sc = _ue8m0_quant_k(K)
    tslots = (B * Tr + block_size - 1) // block_size * block_size
    pf = _pack_132b(fb, sc, tslots // block_size, block_size).view(tslots, EB)
    bpr = (Tr + block_size - 1) // block_size
    bt = torch.arange(B * bpr, dtype=torch.int32, device=dev).view(B, bpr)
    Q = torch.randn(B, S, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    W = torch.randn(B, S, H, dtype=torch.bfloat16, device=dev) * 0.1
    qf, wf = indexer_q_fp8_quant_fold(Q, W)
    mc = ((Tr + 31) // 32) * 32
    ct = torch.full((B, S), Tr, dtype=torch.int32, device=dev)
    with fu.count_indexer_dispatch() as (cnt, fbk):
        got = fp8_paged_indexer_score(qf, wf.view(B * S, H), pf, bt, ct, block_size, mc)
    got = got.view(B, S, mc)[..., :Tr]
    kd = (
        (fb.view(torch.float8_e4m3fn).float() * sc.unsqueeze(-1))
        .bfloat16()
        .view(B, Tr, D)
    )
    ref = (
        torch.relu(torch.einsum("bnhd,btd->bnht", Q.float(), kd.float()))
        * W.float().unsqueeze(-1)
    ).sum(2)
    diff = (got - ref).abs()
    assert (
        diff.max().item() < 5.0
        or (diff / ref.abs().clamp(min=1e-6)).max().item() < 0.10
    )
    fu.assert_indexer_dispatch(
        cnt, fbk, mode="paged", expected_calls=1, block_size=block_size
    )


if __name__ == "__main__":
    for bs in (32, 64):
        test_fp8_paged_indexer_score_via_deepgemm(bs)
