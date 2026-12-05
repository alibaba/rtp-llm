"""UT + perf sweep for ``rtp_llm_ops.topk_v3``."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.ops.compute_ops import rtp_llm_ops

_HAS_OP, WORKSPACE_BYTES, _C = fu.has_rtp_op("topk_v3"), fu.TOPK_WORKSPACE_BYTES, "cuda"
_ws = lambda dev=_C: torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
_rng = lambda s: torch.Generator(device=_C).manual_seed(s)
_ti = lambda v: torch.tensor(v, dtype=torch.int32, device=_C)
_fi = lambda r, v: torch.full((r,), v, dtype=torch.int32, device=_C)


def _run(lg: torch.Tensor, ln: torch.Tensor, k: int, msl: int) -> torch.Tensor:
    out = torch.full((lg.shape[0], k), -1, dtype=torch.int32, device=lg.device)
    rtp_llm_ops.topk_v3(lg, ln, out, _ws(lg.device), k, msl)
    return out


def _chk(lg, ln, k, msl=None, *, tag="", ties=False):
    m = lg.shape[1] if msl is None else msl
    fu.assert_topk_equiv(_run(lg, ln, k, m), lg, ln, k, tag=tag, allow_ties=ties)


def _coarse(N: int, T: int, *, neg: bool = False):
    ar = torch.arange(T, dtype=torch.int64, device=_C)
    b = (0xBFD00000 - ar if neg else 0x3F800000 + ar).to(torch.int32)
    return b.view(torch.float32).unsqueeze(0).expand(N, -1).contiguous(), _fi(N, T)


def _neg_mid(T: int):
    v = torch.tensor((-1.0 + -0.99951171875) * 0.5, dtype=torch.float32).item()
    lg = torch.full((1, T), -2.0, dtype=torch.float32, device=_C)
    lg[0, :3000] = v
    ar = 0xBF814000 + torch.arange(3000, dtype=torch.int64, device=_C)
    lg[0, 3000:6000] = ar.to(torch.int32).view(torch.float32)
    return lg, _ti([T])


def test_cluster_replay_and_candidate_overflow_exact():
    rows, stride, valid, k, ws = 8, 262592, 262144, 2048, _ws()
    for seed, lens in (
        (20260731, [valid] * rows),
        (2026073104, [valid, 1024, valid, 1, valid, k, valid, 17]),
    ):
        pg = torch.randn((rows, 64), device=_C, generator=_rng(seed))
        lg = pg.repeat(1, (stride + 63) // 64)[:, :stride].contiguous()
        lg[:, valid:] = -torch.inf
        ln, out = _ti(lens), torch.empty((rows, k), dtype=torch.int32, device=_C)
        for r in range(100):
            out.fill_(torch.iinfo(torch.int32).min)
            rtp_llm_ops.topk_v3(lg, ln, out, ws, k, valid)
            if r in (0, 99):
                torch.cuda.synchronize()
                fu.assert_topk_equiv(out, lg, ln, k, tag=f"r {seed}", allow_ties=True)

    cands = (
        (0xBFD00000 - torch.arange(4096, dtype=torch.int64, device=_C))
        .to(torch.int32)
        .view(torch.float32)
    )
    for rc, cs in ((1, 8), (17, 4), (37, 2)):
        lg = torch.full((rc, valid), -2.0, dtype=torch.float32, device=_C)
        lg[0, valid // cs : valid // cs + 4096] = cands
        ln = torch.ones(rc, dtype=torch.int32, device=_C)
        ln[0] = valid
        for kk in (512, 1024, 2048):
            _chk(lg, ln, kk, valid, tag=f"cluster{cs}", ties=True)

    sent = -123456789
    lg_m, ln_m = _neg_mid(8193)
    stor = torch.full((3, 2048), sent, dtype=torch.int32, device=_C)
    rtp_llm_ops.topk_v3(lg_m, ln_m, stor[:1], ws, 2048, 8193)
    torch.cuda.synchronize()
    assert (stor[1:] == sent).all()
    fu.assert_topk_equiv(stor[:1], lg_m, ln_m, 2048, tag="neg-mid", allow_ties=True)
    _chk(*_neg_mid(262144), 2048, tag="cluster neg-mid", ties=True)

    bins = (
        (1, 4095, (512, 1024, 2048), False),
        (1, 8193, (512, 1024, 2048), False),
        (1, 8193, (512,), True),
        (33, 32768, (512, 1024, 2048), False),
        (1, 65536, (512,), False),
    )
    for N, T, ks, neg in bins:
        lg_b, ln_b = _coarse(N, T, neg=neg)
        for kk in ks:
            _chk(lg_b, ln_b, kk, tag=f"bin {N}x{T}")
    lg_p, ln_p = _coarse(1, 8193)
    lg_p[:, 8193 - 768 : 8193 - 256] = lg_p[0, 8193 - 512].clone()
    _chk(lg_p, ln_p, 512, tag="pivot ties", ties=True)


def test_length_clamp_cuda_graph_and_device_guard():
    max_seq, k, ws = 3072, 512, _ws()
    lg, _ = fu.make_topk_inputs(3, 4096, seed=2026080302)
    lg[:, max_seq:] = torch.inf
    rlen = _ti([-17, 2048, torch.iinfo(torch.int32).max])
    sent = torch.iinfo(torch.int32).min
    stor = torch.full((5, k), sent, dtype=torch.int32, device=_C)
    rtp_llm_ops.topk_v3(lg, rlen, stor[:3], ws, k, max_seq)
    torch.cuda.synchronize()
    assert (stor[3:] == sent).all()
    fu.assert_topk_equiv(
        stor[:3],
        lg[:, :max_seq],
        rlen.clamp(0, max_seq),
        k,
        tag="clamp",
        allow_ties=True,
    )

    lg_g, ln_g = fu.make_topk_inputs(8, 65536, seed=2026080304, lengths_mode="varied")
    ln_g.clamp_(min=2048)
    out_g, s = torch.empty((8, 2048), dtype=torch.int32, device=_C), torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            rtp_llm_ops.topk_v3(lg_g, ln_g, out_g, ws, 2048, 65536)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        rtp_llm_ops.topk_v3(lg_g, ln_g, out_g, ws, 2048, 65536)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    fu.assert_topk_equiv(out_g, lg_g, ln_g, 2048, tag="CUDA Graph", allow_ties=True)

    if torch.cuda.device_count() < 2:
        return
    prev = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        lg0, ln0 = fu.make_topk_inputs(1, 4096, seed=2026080303)
        torch.cuda.set_device(1)
        o0 = _run(lg0, ln0, 512, 4096)
        torch.cuda.synchronize(0)
        fu.assert_topk_equiv(o0, lg0, ln0, 512, tag="CUDA device guard")
        try:
            rtp_llm_ops.topk_v3(lg0, ln0.to("cuda:1"), o0, _ws("cuda:0"), 512, 4096)
            raise AssertionError("mixed-device TopK inputs were accepted")
        except RuntimeError as err:
            assert "same CUDA device" in str(err)
    finally:
        torch.cuda.set_device(prev)


# ---------------------------------------------------------------------------
def _finite_reference(logits, raw_indices):
    values = logits.gather(1, raw_indices.long().clamp(min=0))
    return raw_indices.masked_fill((raw_indices < 0) | ~values.isfinite(), -1)


def _assert_bf16_matches_fp32_cast(logits, lengths, k, max_seq_len, *, tag):
    """Check exact indices, including tie order, against the previous consumer."""
    assert logits.dtype == torch.bfloat16
    reference = _run(logits.float(), lengths, k, max_seq_len)
    raw = _run(logits, lengths, k, max_seq_len)
    assert torch.equal(raw, reference), f"{tag}: BF16 differs from explicit FP32 cast"
    # Guard both sides of the output to catch writes past the requested K.
    sentinel = -1234567
    storage = torch.full(
        (raw.numel() + 16,), sentinel, dtype=torch.int32, device=logits.device
    )
    finite = storage[8:-8].view_as(raw)
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=logits.device)
    rtp_llm_ops.dsv41_topk_v3_finite(logits, lengths, finite, workspace, k, max_seq_len)
    expected = _finite_reference(logits.float(), reference)
    assert torch.equal(finite, expected), f"{tag}: finite epilogue differs"
    assert (storage[:8] == sentinel).all() and (storage[-8:] == sentinel).all()
    for row, requested in enumerate(lengths.cpu().flatten().tolist()):
        valid = max(0, min(requested, max_seq_len))
        keep = min(k, valid)
        assert (raw[row, keep:] == -1).all(), f"{tag}: short-row padding"
        assert ((raw[row, :keep] >= 0) & (raw[row, :keep] < valid)).all()
        assert torch.unique(raw[row, :keep]).numel() == keep


def test_bf16_dispatch_boundaries_match_fp32_cast():
    """Cover register, streaming, direct-cluster and persistent-cluster paths."""
    cases = [
        (1, 4095),
        (1, 4096),
        (1, 4097),
        (1, 8192),
        (1, 8193),
        (1, 16384),
        (1, 16385),
        (9, 32769),
        (17, 65536),
        (73, 65537),
        (145, 131073),
        (128, 393217),
    ]
    for batch, width in cases:
        generator = torch.Generator(device="cuda").manual_seed(width + batch)
        # Direct BF16 generation makes ties common; exact equality additionally
        # checks that changing the load width did not change traversal order.
        logits = torch.randn(
            (batch, width), dtype=torch.bfloat16, device="cuda", generator=generator
        )
        lengths = torch.full((batch,), width, dtype=torch.int32, device="cuda")
        for k in (512, 1024, 2048):
            _assert_bf16_matches_fp32_cast(
                logits, lengths, k, width, tag=f"BF16 B{batch}/T{width}/K{k}"
            )


def test_bf16_ragged_padded_stride_and_short_rows():
    for width in (4097, 8193, 32769):
        for offset, pad in ((0, (-width) % 4 + 4), (1, 3)):
            batch = 10
            storage = torch.randn(
                (batch, width + pad), dtype=torch.bfloat16, device="cuda"
            )
            logits = storage[:, offset : offset + width]
            # Poison storage outside the view and the declared maximum prefix.
            storage[:, :offset] = float("inf")
            storage[:, offset + width :] = float("nan")
            logits[:, -3:] = float("inf")
            max_seq_len = width - 3
            for k in (512, 1024, 2048):
                lengths = torch.tensor(
                    [-17, 0, 1, k - 1, k, k + 1, 4095, width // 2, width, 2**31 - 1],
                    dtype=torch.int32,
                    device="cuda",
                )
                _assert_bf16_matches_fp32_cast(
                    logits, lengths, k, max_seq_len, tag=f"BF16 stride {width}/{offset}"
                )


def test_bf16_special_values_ties_and_finite_epilogue():
    width = 8193
    logits = torch.ones((9, width), dtype=torch.bfloat16, device="cuda")
    logits[0].fill_(float("nan"))
    logits[1].fill_(float("inf"))
    logits[2].fill_(-float("inf"))
    # More than the shared candidate limit of 2048 exact ties triggers the
    # fallback scan, including negative values, signed zero and BF16 subnormals.
    logits[3].fill_(-1.625)
    logits[4, ::2] = -0.0
    logits[4, 1::2] = 0.0
    logits[5].fill_(torch.finfo(torch.bfloat16).tiny / 128)
    logits[5, ::2] *= -1
    logits[6, :2500] = float("nan")
    logits[6, 2500:5000] = float("inf")
    logits[6, 5000:7500] = -float("inf")
    logits[7, ::4] = torch.finfo(torch.bfloat16).max
    logits[7, 1::4] = -torch.finfo(torch.bfloat16).max
    logits[8, :4] = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 1],
        device="cuda",
        dtype=torch.bfloat16,
    )
    lengths = torch.full((9,), width, dtype=torch.int32, device="cuda")
    lengths[-1] = 4
    for k in (512, 1024, 2048):
        _assert_bf16_matches_fp32_cast(logits, lengths, k, width, tag="BF16 specials")
        # The new finite entry also preserves FP32 select-then-filter semantics.
        fp32 = logits.float()
        raw = _run(fp32, lengths, k, width)
        result = torch.empty_like(raw)
        workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
        rtp_llm_ops.dsv41_topk_v3_finite(fp32, lengths, result, workspace, k, width)
        assert torch.equal(result, _finite_reference(fp32, raw))
        assert (result[:3] == -1).all(), "Nonfinite slots must not be refilled"
        assert torch.equal(result[-1, :4], torch.tensor([-1, -1, -1, 3], device="cuda"))


def test_bf16_cuda_graph_replay_updates_scores_and_lengths():
    batch, width, k = 17, 32769, 512
    storage = torch.randn((batch, width + 3), dtype=torch.bfloat16, device="cuda")
    logits = storage[:, 1 : width + 1]
    lengths = torch.full((batch,), width, dtype=torch.int32, device="cuda")
    raw = torch.empty((batch, k), dtype=torch.int32, device="cuda")
    finite = torch.empty_like(raw)
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            rtp_llm_ops.topk_v3(logits, lengths, raw, workspace, k, width)
            rtp_llm_ops.dsv41_topk_v3_finite(
                logits, lengths, finite, workspace, k, width
            )
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        rtp_llm_ops.topk_v3(logits, lengths, raw, workspace, k, width)
        rtp_llm_ops.dsv41_topk_v3_finite(logits, lengths, finite, workspace, k, width)
    for iteration in range(6):
        logits.normal_()
        logits[:, iteration::257] = float("nan")
        lengths.copy_(
            torch.tensor(
                [
                    (-3, 0, 1, 511, 512, 513, width, width + 99)[(r + iteration) % 8]
                    for r in range(batch)
                ],
                device="cuda",
                dtype=torch.int32,
            )
        )
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        reference = _run(logits.float(), lengths, k, width)
        assert torch.equal(raw, reference), f"BF16 graph stale data at {iteration}"
        assert torch.equal(finite, _finite_reference(logits.float(), reference))


def bench_decode_sweep():
    print("\n  decode sweep — kernel vs torch.topk")
    fail, ws = [], _ws()
    for B, T, K in (
        (1, 512, 512),
        (1, 1024, 512),
        (1, 2048, 512),
        (1, 2048, 1024),
        (1, 2048, 2048),
        (4, 2048, 512),
        (16, 2048, 512),
        (64, 2048, 512),
    ):
        lg, ln = fu.make_topk_inputs(B, T, seed=100)
        out = torch.full((B, K), -1, dtype=torch.int32, device=_C)
        t_t = fu.bench_cuda_ms(lambda: lg.topk(K, dim=-1)[1])
        t_k = fu.bench_cuda_ms(lambda: rtp_llm_ops.topk_v3(lg, ln, out, ws, K, T))
        print(
            f"    {B:4d} {T:5d} {K:5d} {t_t*1e3:8.2f}us {t_k*1e3:8.2f}us {t_t/t_k:8.2f}x"
        )
        if t_k >= t_t:
            fail.append((B, T, K))
    assert not fail, f"topk_v3 slower than torch.topk at: {fail}"


if __name__ == "__main__":
    if not _HAS_OP:
        raise RuntimeError("rtp_llm_ops.topk_v3 is required")
    test_cluster_replay_and_candidate_overflow_exact()
    test_length_clamp_cuda_graph_and_device_guard()
    test_bf16_dispatch_boundaries_match_fp32_cast()
    test_bf16_ragged_padded_stride_and_short_rows()
    test_bf16_special_values_ties_and_finite_epilogue()
    test_bf16_cuda_graph_replay_updates_scores_and_lengths()
    bench_decode_sweep()
