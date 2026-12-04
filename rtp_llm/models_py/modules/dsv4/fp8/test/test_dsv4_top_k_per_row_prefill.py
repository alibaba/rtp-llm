"""UT + perf sweep for ``rtp_llm_ops.dsv4_top_k_per_row_prefill``."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import (
    bench_cuda_ms,
    has_rtp_op,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops

_HAS_OP = has_rtp_op("dsv4_top_k_per_row_prefill")
_HAS_FAST_TOPK = has_rtp_op("fast_topk_v2_variable")


def _make(num_rows: int, max_T: int, lens, *, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(num_rows, max_T, device="cuda", generator=g),
        torch.zeros(num_rows, dtype=torch.int32, device="cuda"),
        torch.tensor(list(lens), dtype=torch.int32, device="cuda"),
    )


def _run(
    logits,
    rs,
    re,
    K,
    *,
    force_radix_sort: bool = False,
    row_indices=None,
    num_rows: int | None = None,
    init_val: int = -1,
):
    total_rows = logits.size(0)
    n_launch = total_rows if num_rows is None else num_rows
    out = torch.full((total_rows, K), init_val, dtype=torch.int32, device=logits.device)
    rtp_llm_ops.dsv4_top_k_per_row_prefill(
        logits,
        rs,
        re,
        out,
        n_launch,
        logits.stride(0),
        logits.stride(1),
        K,
        force_radix_sort,
        row_indices,
    )
    return out


def _assert_row_equiv(out_row, logits_row, s: int, e: int, K: int, *, tag: str):
    keep = min(K, max(0, e - s))
    assert (out_row[keep:] == -1).all(), f"{tag}: pad not -1"
    valid = out_row[:keep].tolist()
    assert -1 not in valid and len(set(valid)) == len(valid), f"{tag}: bad indices"
    if keep == 0:
        return
    ref_vals, ref_idx = logits_row[s:e].topk(keep, dim=-1)
    if set(valid) != set(ref_idx.tolist()):
        kv = logits_row[s:e].cpu()[valid].sort(descending=True).values
        torch.testing.assert_close(
            kv, ref_vals.cpu().sort(descending=True).values, atol=0.0, rtol=0.0
        )


def _assert_equiv(out, logits, rs, re, K, *, tag: str):
    out_h, rs_h, re_h = out.cpu(), rs.cpu().tolist(), re.cpu().tolist()
    for r, (s, e) in enumerate(zip(rs_h, re_h)):
        _assert_row_equiv(out_h[r], logits[r], s, e, K, tag=f"{tag}: row {r}")


def _assert_raises_runtime(fn, substr: str):
    try:
        fn()
    except RuntimeError as exc:
        assert substr in str(exc), f"expected {substr!r} in {exc}"
        return
    raise AssertionError(f"expected RuntimeError containing {substr!r}")


def test_strided_windows_fast_topk_and_relu_ties():
    starts, lengths = [1, 7, 23, 61, 127, 255], [1024, 65, 64, 7, 1, 0]
    rs = torch.tensor(starts, dtype=torch.int32, device="cuda")
    re = rs + torch.tensor(lengths, dtype=torch.int32, device="cuda")
    logits = torch.full((len(starts), 4096), 1e6, device="cuda")[:, ::2]
    g = torch.Generator(device="cuda").manual_seed(43)
    for row, (s, ln) in enumerate(zip(starts, lengths)):
        logits[row, s : s + ln] = torch.randn(ln, device="cuda", generator=g)
    for fr in (False, True):
        _assert_equiv(
            _run(logits, rs, re, 64, force_radix_sort=fr),
            logits,
            rs,
            re,
            64,
            tag=f"strided fr={fr}",
        )

    assert _HAS_FAST_TOPK, "rtp_llm_ops.fast_topk_v2_variable must be built"
    f_rs = torch.tensor([0, 17, 256, 2048], dtype=torch.int32, device="cuda")
    f_lens = torch.tensor([1536, 1200, 2048, 64], dtype=torch.int32, device="cuda")
    f_re = f_rs + f_lens
    f_lg = torch.randn(
        4,
        int(f_re.max().item()),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(42),
    )
    for K in (512, 1024):
        out_f = torch.full((4, K), -1, dtype=torch.int32, device="cuda")
        rtp_llm_ops.fast_topk_v2_variable(f_lg, out_f, f_lens, f_rs, K)
        _assert_equiv(out_f, f_lg, f_rs, f_re, K, tag=f"fast_topk K={K}")

    N, T, K = 16, 10240, 2048
    g77 = torch.Generator(device="cuda").manual_seed(77)
    lg_t = torch.zeros((N, T), device="cuda", dtype=torch.float32)
    lg_t[:, ::5] = torch.randn((N, T // 5), device="cuda", generator=g77).clamp_min(0.0)
    lg_t[0, 3000:6000] = -0.0
    lg_t[1, :5000] = -0.0
    lg_t[1, 5000:5200] = 1e-8
    lg_t[2, :4000] = float("-inf")
    lg_t[3, :3500] = 1.0
    lg_t[3, 3500:3600] = 1.1
    lg_t[4, :3000] = 1.0 + torch.arange(3000, device="cuda", dtype=torch.float32) * 1e-7
    rs_t, re_t = torch.zeros(N, dtype=torch.int32, device="cuda"), torch.full(
        (N,), T, dtype=torch.int32, device="cuda"
    )
    re_t[-1] = 1234
    for fr in (False, True):
        _assert_equiv(
            _run(lg_t, rs_t, re_t, K, force_radix_sort=fr),
            lg_t,
            rs_t,
            re_t,
            K,
            tag=f"relu ties fr={fr}",
        )

    strided = torch.full((4, 16384), 1e6, device="cuda", dtype=torch.float32)[:, ::2]
    strided.zero_()
    strided[:, 10:1510] = torch.randn((4, 1500), device="cuda", generator=g77).relu()
    srs, sre = torch.full((4,), 10, dtype=torch.int32, device="cuda"), torch.full(
        (4,), 6010, dtype=torch.int32, device="cuda"
    )
    for fr in (False, True):
        _assert_equiv(
            _run(strided, srs, sre, 2048, force_radix_sort=fr),
            strided,
            srs,
            sre,
            2048,
            tag=f"strided relu fr={fr}",
        )


def test_row_indices_mapping_subset_and_validation():
    starts = [0, 3, 10, 7, 1, 15, 0, 31, 4, 2]
    lens = [16, 4096, 0, 512, 8192, 64, 2048, 128, 300, 1024]
    n_rows, max_t, k = len(lens), max(s + ln for s, ln in zip(starts, lens)) + 8, 64
    g = torch.Generator(device="cuda").manual_seed(91)
    logits = torch.randn(n_rows, max_t, device="cuda", generator=g)
    rs = torch.tensor(starts, dtype=torch.int32, device="cuda")
    re = rs + torch.tensor(lens, dtype=torch.int32, device="cuda")
    desc = torch.argsort(re - rs, descending=True).to(torch.int32).contiguous()
    shuf = torch.tensor(
        [5, 0, 9, 2, 7, 1, 8, 4, 6, 3], dtype=torch.int32, device="cuda"
    )

    for fr in (False, True):
        for name, row_idx in (("desc", desc), ("shuf", shuf)):
            out = _run(logits, rs, re, k, force_radix_sort=fr, row_indices=row_idx)
            _assert_equiv(out, logits, rs, re, k, tag=f"row_indices={name} fr={fr}")

    # Partial subset: num_rows < logits.size(0); unselected rows must keep sentinel.
    total_rows = 12
    sub_lens = [1024, 0, 512, 16, 2048, 300, 4096, 64, 900, 7, 1500, 256]
    lg_sub, rs_sub, re_sub = _make(total_rows, 4096, sub_lens, seed=92)
    subset = [10, 3, 7, 1, 9, 0]
    sub_t = torch.tensor(subset, dtype=torch.int32, device="cuda")
    sub_set = set(subset)
    for fr in (False, True):
        out_sub = _run(
            lg_sub,
            rs_sub,
            re_sub,
            k,
            force_radix_sort=fr,
            row_indices=sub_t,
            num_rows=len(subset),
            init_val=-7,
        )
        out_h = out_sub.cpu()
        rs_h, re_h = rs_sub.cpu().tolist(), re_sub.cpu().tolist()
        for r in range(total_rows):
            if r in sub_set:
                _assert_row_equiv(
                    out_h[r],
                    lg_sub[r],
                    rs_h[r],
                    re_h[r],
                    k,
                    tag=f"subset r={r} fr={fr}",
                )
            else:
                assert (out_h[r] == -7).all(), f"unselected row {r} mutated (fr={fr})"

    # Invalid row_indices TORCH_CHECK validation.
    out_v = torch.full((n_rows, k), -1, dtype=torch.int32, device="cuda")
    call = lambda ri, nr=n_rows: rtp_llm_ops.dsv4_top_k_per_row_prefill(
        logits, rs, re, out_v, nr, logits.stride(0), logits.stride(1), k, False, ri
    )
    bad_cases = (
        (torch.arange(n_rows, dtype=torch.int64, device="cuda"), "int32"),
        (torch.arange(2 * n_rows, dtype=torch.int32, device="cuda")[::2], "contiguous"),
        (torch.arange(n_rows - 1, dtype=torch.int32, device="cuda"), "row_indices"),
        (torch.arange(n_rows, dtype=torch.int32, device="cuda").view(2, -1), "1D"),
        (torch.arange(n_rows, dtype=torch.int32), "CUDA"),
    )
    for bad_ri, msg in bad_cases:
        _assert_raises_runtime(lambda ri=bad_ri: call(ri), msg)


def bench_prefill_sweep():
    print("\n  prefill sweep — kernel vs torch.topk")
    for N, T, K in (
        (8, 2048, 64),
        (32, 2048, 128),
        (128, 2048, 64),
        (512, 2048, 64),
        (4096, 2048, 64),
        (16384, 2048, 64),
    ):
        lg, rs, re = _make(N, T, [T] * N, seed=100)
        out = torch.full((N, K), -1, dtype=torch.int32, device="cuda")
        t_t = bench_cuda_ms(lambda: lg.topk(K, dim=-1)[1], warmup=20, iters=100)
        t_k = bench_cuda_ms(
            lambda: rtp_llm_ops.dsv4_top_k_per_row_prefill(
                lg, rs, re, out, N, lg.stride(0), lg.stride(1), K
            ),
            warmup=20,
            iters=100,
        )
        print(
            f"    {N:5d}  {T:6d}  {K:5d}  {t_t*1e3:8.2f}us  {t_k*1e3:8.2f}us  {t_t/t_k:8.2f}x"
        )


if __name__ == "__main__":
    if not _HAS_OP:
        raise RuntimeError("rtp_llm_ops.dsv4_top_k_per_row_prefill is required")
    test_strided_windows_fast_topk_and_relu_ties()
    test_row_indices_mapping_subset_and_validation()
    bench_prefill_sweep()
