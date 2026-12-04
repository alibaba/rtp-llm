"""UT + perf sweep for ``rtp_llm_ops.dsv4_persistent_topk``."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import (
    TOPK_WORKSPACE_BYTES,
    assert_topk_equiv,
    bench_cuda_ms,
    has_rtp_op,
    make_topk_inputs,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops

_HAS_OP = has_rtp_op("dsv4_persistent_topk")
WORKSPACE_BYTES = TOPK_WORKSPACE_BYTES


def _run(
    logits: torch.Tensor, lengths: torch.Tensor, k: int, max_seq_len: int
) -> torch.Tensor:
    out = torch.full((logits.shape[0], k), -1, dtype=torch.int32, device=logits.device)
    ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=logits.device)
    rtp_llm_ops.dsv4_persistent_topk(logits, lengths, out, ws, k, max_seq_len)
    return out


def test_decode_matrix_stride_mtp_and_2d_lengths():
    for N, T, K, seed, mode in (
        (1, 2048, 512, 0, "full"),
        (1, 2048, 512, 1, "small"),
        (1, 2048, 1024, 2, "full"),
        (1, 2048, 2048, 3, "full"),
        (4, 2048, 512, 4, "varied"),
        (16, 2048, 512, 5, "half"),
        (64, 2048, 512, 6, "varied"),
        (2, 65536, 2048, 7, "full"),
    ):
        logits, lengths = make_topk_inputs(N, T, seed=seed, lengths_mode=mode)
        assert_topk_equiv(
            _run(logits, lengths, K, T), logits, lengths, K, tag=f"N={N},T={T},K={K}"
        )

    base = torch.randn(
        3, 2065, device="cuda", generator=torch.Generator(device="cuda").manual_seed(56)
    )
    l3 = torch.full((3,), 2048, dtype=torch.int32, device="cuda")
    assert_topk_equiv(
        _run(base[:, :2048], l3, 512, 2048),
        base[:, :2048],
        l3,
        512,
        tag="padded stride",
    )

    score = torch.randn(
        4,
        3,
        2048,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(55),
    )
    lens_m = torch.tensor(
        [[1, 2, 17], [511, 512, 513], [1024, 1536, 2048], [7, 129, 777]],
        dtype=torch.int32,
        device="cuda",
    )
    assert_topk_equiv(
        _run(score.view(12, 2048), lens_m.view(12), 512, 2048),
        score.view(12, 2048),
        lens_m.view(12),
        512,
        tag="MTP",
    )

    lg2, l2 = make_topk_inputs(2, 1024, seed=8)
    l2[1] = 0
    assert_topk_equiv(_run(lg2, l2, 512, 1024), lg2, l2, 512, tag="zero-row")

    lg2d, l1d = make_topk_inputs(4, 1024, seed=9, lengths_mode="varied")
    assert_topk_equiv(
        _run(lg2d, l1d.view(4, 1).view(-1), 512, 1024), lg2d, l1d, 512, tag="2D-len"
    )


def test_long_seq_radix_stress_mixed_and_cuda_graph():
    ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    for n, t, k, sbase in ((32, 77184, 512, 100), (4, 262144, 512, 200)):
        out = torch.full((n, k), -1, dtype=torch.int32, device="cuda")
        logits, lengths = make_topk_inputs(n, t, seed=sbase)
        for it in range(64):
            if it > 0:
                logits.normal_(
                    generator=torch.Generator(device="cuda").manual_seed(sbase + it)
                )
            rtp_llm_ops.dsv4_persistent_topk(logits, lengths, out, ws, k, t)
            if it in (0, 63):
                torch.cuda.synchronize()
                assert_topk_equiv(
                    out, logits, lengths, k, tag=f"stress N={n} iter={it}"
                )

    base_lens = [0, 128, 2048, 8192, 16384, 49152, 77184]
    lengths_l = [base_lens[(i * 3 + 1) % len(base_lens)] for i in range(32)]
    lengths = torch.tensor(lengths_l, dtype=torch.int32, device="cuda")
    for k in (512, 2048):
        logits, _ = make_topk_inputs(32, 77184, seed=300 + k)
        out = torch.full((32, k), -1, dtype=torch.int32, device="cuda")
        for it in range(16):
            if it > 0:
                logits.normal_(
                    generator=torch.Generator(device="cuda").manual_seed(400 + k + it)
                )
                lengths.copy_(
                    torch.tensor(
                        [lengths_l[(i + it) % 32] for i in range(32)],
                        dtype=torch.int32,
                        device="cuda",
                    )
                )
            rtp_llm_ops.dsv4_persistent_topk(logits, lengths, out, ws, k, 77184)
            if it in (0, 7, 15):
                torch.cuda.synchronize()
                assert_topk_equiv(out, logits, lengths, k, tag=f"mixed K={k} it={it}")

    n, t, k = 32, 77184, 512
    logits_g, lengths_g = make_topk_inputs(n, t, seed=500)
    out_g = torch.full((n, k), -1, dtype=torch.int32, device="cuda")
    run4 = lambda: [
        rtp_llm_ops.dsv4_persistent_topk(logits_g, lengths_g, out_g, ws, k, t)
        for _ in range(4)
    ]
    run4()
    run4()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run4()
    for it in range(32):
        logits_g.normal_(generator=torch.Generator(device="cuda").manual_seed(600 + it))
        lengths_g.fill_(t - (it % 7) * 1024)
        g.replay()
        if it in (0, 31):
            torch.cuda.synchronize()
            assert_topk_equiv(out_g, logits_g, lengths_g, k, tag=f"graph replay={it}")


def _assert_raises_runtime(fn, substr: str) -> None:
    try:
        fn()
    except RuntimeError as exc:
        assert substr in str(exc), f"expected {substr!r} in {exc}"
        return
    raise AssertionError(f"expected RuntimeError containing {substr!r}")


def test_bucketed_large_stride_negative_lengths_and_workspace_edges():
    stride = 65536
    # Multi-row bucketed launches (max_seq_len << stride) with +inf poisoned tails
    # verify row addressing uses physical stride and tails never leak into top-k.
    for bucket_max, raw_lens, seed in (
        (2048, [2048, 17, 512, 513, 1024, 0, 2047, 1500], 701),
        (4096, [4096, 2049, 3000, 128, 4095, 512, 0, 3500], 702),
    ):
        n_rows = len(raw_lens)
        logits = torch.full(
            (n_rows, stride), float("inf"), dtype=torch.float32, device="cuda"
        )
        g = torch.Generator(device="cuda").manual_seed(seed)
        for r, sl in enumerate(raw_lens):
            if sl > 0:
                logits[r, :sl] = torch.randn(sl, device="cuda", generator=g)
        assert logits.stride() == (stride, 1)
        lengths = torch.tensor(raw_lens, dtype=torch.int32, device="cuda")
        for k in (512, 1024, 2048):
            out = _run(logits, lengths, k, bucket_max)
            assert_topk_equiv(out, logits, lengths, k, tag=f"bucket={bucket_max},K={k}")

    # Negative lengths clamp to 0 across non-cooperative, cooperative, and FilteredTopK paths.
    for n_rows, width, neg_lens, seed in (
        (6, 2048, [-1, 0, 17, 1500, -100, 2048], 711),
        (4, 40960, [-1, 0, 1024, 40960], 712),
        (
            36,
            2048,
            [
                -1 if i % 5 == 0 else (0 if i % 5 == 1 else 200 + i * 40)
                for i in range(36)
            ],
            713,
        ),
    ):
        logits, _ = make_topk_inputs(n_rows, width, seed=seed)
        lengths = torch.tensor(neg_lens, dtype=torch.int32, device="cuda")
        out = _run(logits, lengths, 512, width)
        assert_topk_equiv(
            out,
            logits,
            lengths.clamp_min(0),
            512,
            tag=f"neg_lens N={n_rows},T={width}",
        )

    # Workspace validation edge cases (P0-4): 0D rejected, too-small rejected on
    # cooperative path, multi-dim uint8 with enough total numel accepted.
    lg_coop, lens_coop = make_topk_inputs(2, 65536, seed=720)
    out_coop = torch.full((2, 512), -1, dtype=torch.int32, device="cuda")
    ws_0d = torch.empty((), dtype=torch.uint8, device="cuda")
    _assert_raises_runtime(
        lambda: rtp_llm_ops.dsv4_persistent_topk(
            lg_coop, lens_coop, out_coop, ws_0d, 512, 65536
        ),
        "at least 1 dimension",
    )
    ws_small = torch.empty(16, dtype=torch.uint8, device="cuda")
    _assert_raises_runtime(
        lambda: rtp_llm_ops.dsv4_persistent_topk(
            lg_coop, lens_coop, out_coop, ws_small, 512, 65536
        ),
        "workspace too small",
    )
    ws_2d = torch.empty((2, WORKSPACE_BYTES // 2), dtype=torch.uint8, device="cuda")
    out_coop.fill_(-1)
    rtp_llm_ops.dsv4_persistent_topk(lg_coop, lens_coop, out_coop, ws_2d, 512, 65536)
    assert_topk_equiv(out_coop, lg_coop, lens_coop, 512, tag="ws_2d_coop")


def bench_decode_sweep():
    print("\n  decode sweep — kernel vs torch.topk")
    fail = []
    ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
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
        logits, lengths = make_topk_inputs(B, T, seed=100)
        out = torch.full((B, K), -1, dtype=torch.int32, device="cuda")
        t_t = bench_cuda_ms(lambda: logits.topk(K, dim=-1)[1])
        t_k = bench_cuda_ms(
            lambda: rtp_llm_ops.dsv4_persistent_topk(logits, lengths, out, ws, K, T)
        )
        print(
            f"    {B:4d}  {T:5d}  {K:5d}  {t_t*1e3:8.2f}us  {t_k*1e3:8.2f}us  {t_t/t_k:8.2f}x"
        )
        if t_k >= t_t:
            fail.append((B, T, K))
    assert not fail, f"dsv4_persistent_topk slower than torch.topk at: {fail}"


if __name__ == "__main__":
    if not _HAS_OP:
        raise RuntimeError("rtp_llm_ops.dsv4_persistent_topk is required")
    test_decode_matrix_stride_mtp_and_2d_lengths()
    test_long_seq_radix_stress_mixed_and_cuda_graph()
    test_bucketed_large_stride_negative_lengths_and_workspace_edges()
    bench_decode_sweep()
