"""Compare both legacy cache layouts against FP32 scores on SM100/SM103."""

import unittest
from unittest import mock

import torch

import rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score as score_mod
from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    legacy_fp8_mqa_logits,
    legacy_fp8_paged_mqa_logits,
)


def _pack_paged_kv(keys: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    pages, page = keys.shape[0], keys.shape[1]
    packed = torch.empty(pages, page * 132, dtype=torch.uint8, device=keys.device)
    packed[:, : page * 128] = keys.view(torch.uint8).reshape(pages, page * 128)
    packed[:, page * 128 :] = scales.view(torch.uint8).reshape(pages, page * 4)
    return packed.view(pages, page, 1, 132)


def _make_mqa(queries: int, heads: int, keys: int, *, noncontig_w: bool = False):
    q = torch.randn(queries, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn(keys, 128, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand(keys, device="cuda") * 0.01 + 0.0005
    weights = (
        torch.randn(queries, heads, 2, device="cuda")[..., 0]
        if noncontig_w
        else torch.randn(queries, heads, device="cuda", dtype=torch.float32)
    )
    return q, k, scales, weights


def _make_paged(
    batch: int, next_n: int, heads: int, page: int, table_width: int, *, pages=None
):
    pages = batch * table_width if pages is None else pages
    q = torch.randn(batch, next_n, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    keys = torch.randn(pages, page, 128, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand(pages, page, device="cuda") * 0.005 + 0.0001
    if pages >= batch * table_width:
        table = (
            torch.randperm(pages, device="cuda", dtype=torch.int32)[
                : batch * table_width
            ]
            .reshape(batch, table_width)
            .contiguous()
        )
    else:
        table = torch.randint(
            0, pages, (batch, table_width), device="cuda", dtype=torch.int32
        )
    weights = torch.randn(batch * next_n, heads, device="cuda", dtype=torch.float32)
    return q, keys, scales, weights, table


class _RecordingTritonKernel:
    """Thin Triton JIT launcher spy that records constexpr launch kwargs."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.launch_kwargs = []

    def __getitem__(self, grid):
        launcher = self._kernel[grid]

        def _run(*args, **kwargs):
            self.launch_kwargs.append(dict(kwargs))
            return launcher(*args, **kwargs)

        return _run


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class LegacyFP8IndexerScoreTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4021)
        torch.backends.cuda.matmul.allow_tf32 = False

    def reference(self, q, k, scale, weight):
        return (
            torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu()
            * weight.unsqueeze(-1)
        ).sum(1) * scale

    def _assert_mqa_matches(
        self, q, k, scales, weights, starts, ends, *, clean=False, repeats=1
    ):
        actual = legacy_fp8_mqa_logits(
            q, (k, scales), weights, starts, ends, clean_logits=clean
        )
        for _ in range(repeats - 1):
            self.assertTrue(
                torch.equal(
                    legacy_fp8_mqa_logits(
                        q, (k, scales), weights, starts, ends, clean_logits=clean
                    ),
                    actual,
                )
            )
        cols = torch.arange(k.shape[0], device="cuda")
        expected = self.reference(q, k, scales, weights).masked_fill(
            (cols < starts[:, None]) | (cols >= ends[:, None]),
            float("-inf") if clean else 0.0,
        )
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def _assert_paged_valid_matches(
        self, q, keys, scales, weights, lens, table, max_ctx, *, repeats=1
    ):
        packed = _pack_paged_kv(keys, scales)
        actual = legacy_fp8_paged_mqa_logits(q, packed, weights, lens, table, max_ctx)
        for _ in range(repeats - 1):
            self.assertTrue(
                torch.equal(
                    legacy_fp8_paged_mqa_logits(
                        q, packed, weights, lens, table, max_ctx
                    ),
                    actual,
                )
            )
        batch, next_n = q.shape[0], q.shape[1]
        cols = torch.arange(max_ctx, device="cuda")
        for b in range(batch):
            phys = table[b].long()
            expected = self.reference(
                q[b],
                keys[phys].reshape(-1, 128),
                scales[phys].reshape(-1),
                weights[b * next_n : (b + 1) * next_n],
            )
            expected.masked_fill_(cols >= lens[b, :, None], 0.0)
            torch.testing.assert_close(
                actual[b * next_n : (b + 1) * next_n], expected, rtol=2e-5, atol=2e-5
            )

    def test_ragged_fp32_weights_scales_and_mask(self):
        for heads, queries, keys in [(1, 1, 3), (7, 5, 67), (64, 17, 131)]:
            with self.subTest(heads=heads, queries=queries, keys=keys):
                q, k, scales, weights = _make_mqa(
                    queries, heads, keys, noncontig_w=True
                )
                starts = torch.arange(queries, device="cuda", dtype=torch.int32) % keys
                ends = torch.minimum(
                    starts + keys // 2 + 1, torch.full_like(starts, keys)
                )
                self._assert_mqa_matches(q, k, scales, weights, starts, ends)

    def test_prefill_packed_causal_clean_and_edge_windows(self):
        def run_case(heads, queries, keys, clean):
            q, k, scales, weights = _make_mqa(queries, heads, keys)
            starts = torch.zeros(queries, device="cuda", dtype=torch.int32)
            ends = torch.linspace(0, keys, queries, device="cuda", dtype=torch.int32)
            if queries >= 4:
                starts[0], ends[0] = 5, 5
                starts[1], ends[1] = 30, 10
                starts[2], ends[2] = keys - 17, keys
            self._assert_mqa_matches(q, k, scales, weights, starts, ends, clean=clean)

        cases = [
            (64, 1, 65, False),
            (64, 17, 131, True),
            (64, 146, 400, False),
            (64, 298, 520, True),
            (64, 301, 513, False),
            (64, 301, 513, True),
            (32, 37, 257, False),
            (32, 260, 640, True),
            (16, 25, 193, True),
            (16, 260, 640, False),
        ]
        for heads, queries, keys, clean in cases:
            with self.subTest(heads=heads, queries=queries, keys=keys, clean=clean):
                run_case(heads, queries, keys, clean)

        # Exercise BQ=2 with MASK_H=True (heads=7) across clean modes.
        prefill_spy = _RecordingTritonKernel(score_mod._score_prefill_kernel)
        with (
            mock.patch.object(score_mod, "_get_num_sms", return_value=16),
            mock.patch.object(score_mod, "_score_prefill_kernel", prefill_spy),
        ):
            for clean in (False, True):
                with self.subTest(kernel="prefill_bq2_mask_h", clean=clean):
                    run_case(7, 37, 385, clean)
        for clean in (False, True):
            self.assertTrue(
                any(
                    kw["BQ"] == 2 and kw["MASK_H"] and kw["CLEAN"] is clean
                    for kw in prefill_spy.launch_kwargs
                )
            )

    def test_paged_next_n_permutation_and_context_lengths(self):
        q, keys, scales, weights, table = _make_paged(3, 2, 64, 16, 4, pages=12)
        lens = torch.tensor(
            [[0, 3], [31, 42], [63, 64]], device="cuda", dtype=torch.int32
        )
        self._assert_paged_valid_matches(q, keys, scales, weights, lens, table, 64)

    def _assert_paged_invalid_pages_case(self, batch, next_n, heads, page, table_width):
        pages, max_ctx = batch * table_width + 2, table_width * page + 16
        q, keys, scales, weights, table = _make_paged(
            batch, next_n, heads, page, table_width, pages=pages
        )
        table[0, 1], table[-1, -1] = -1, pages + 5
        lens = torch.randint(
            0, max_ctx + 1, (batch, next_n), device="cuda", dtype=torch.int32
        )
        lens[0, 0] = 0
        actual = legacy_fp8_paged_mqa_logits(
            q, _pack_paged_kv(keys, scales), weights, lens, table, max_ctx
        )
        cols = torch.arange(max_ctx, device="cuda")
        for b in range(batch):
            for s in range(next_n):
                row = b * next_n + s
                valid_cols = cols[: min(int(lens[b, s].item()), max_ctx)]
                lp = valid_cols // page
                in_tbl = lp < table_width
                expected_row = torch.zeros(max_ctx, dtype=torch.float32, device="cuda")
                if in_tbl.any():
                    pp = table[b, lp[in_tbl]].long()
                    pp_ok = (pp >= 0) & (pp < pages)
                    sel_cols, sel_pp = valid_cols[in_tbl][pp_ok], pp[pp_ok]
                    expected_row[sel_cols] = self.reference(
                        q[b : b + 1, s],
                        keys[sel_pp, sel_cols % page],
                        scales[sel_pp, sel_cols % page],
                        weights[row : row + 1],
                    )[0]
                torch.testing.assert_close(
                    actual[row], expected_row, rtol=2e-5, atol=2e-5
                )

    def test_paged_single_page_fast_path_and_invalid_pages(self):
        cases = [
            (2, 4, 64, 64, 4),
            (2, 3, 64, 64, 4),
            (3, 1, 64, 64, 4),
            (2, 4, 32, 32, 4),
            (4, 4, 32, 32, 8),
            (4, 2, 7, 64, 4),
            (4, 3, 7, 32, 8),
        ]
        paged_spy = _RecordingTritonKernel(score_mod._score_paged_kernel)
        with mock.patch.object(score_mod, "_score_paged_kernel", paged_spy):
            for case in cases:
                with self.subTest(case=case):
                    self._assert_paged_invalid_pages_case(*case)

        for single_page, mask_h in ((False, False), (True, True), (False, True)):
            self.assertTrue(
                any(
                    kw["BQ"] == 2
                    and kw["SINGLE_PAGE"] is single_page
                    and kw["MASK_H"] is mask_h
                    for kw in paged_spy.launch_kwargs
                )
            )

    def test_bf16_dot_fallback_guard_and_zero_pool(self):
        mqa_cases = [
            (
                4,
                64,
                70,
                torch.tensor([1, 17, 64, 70], device="cuda", dtype=torch.int32),
                True,
            ),
            (
                260,
                64,
                520,
                torch.arange(1, 261, device="cuda", dtype=torch.int32),
                False,
            ),
        ]
        paged_cases = [
            (
                2,
                2,
                64,
                32,
                2,
                64,
                torch.tensor([[12, 45], [0, 64]], device="cuda", dtype=torch.int32),
            ),
            (4, 4, 64, 32, 8, 256, None),
            (4, 3, 7, 64, 4, 256, None),
        ]
        prefill_spy = _RecordingTritonKernel(score_mod._score_prefill_kernel)
        paged_spy = _RecordingTritonKernel(score_mod._score_paged_kernel)
        with (
            mock.patch.object(score_mod, "_use_native_fp8_dot", return_value=False),
            mock.patch.object(score_mod, "_get_num_sms", return_value=16),
            mock.patch.object(score_mod, "_score_prefill_kernel", prefill_spy),
            mock.patch.object(score_mod, "_score_paged_kernel", paged_spy),
        ):
            for queries, heads, keys, ends, clean in mqa_cases:
                q, k, scales, weights = _make_mqa(queries, heads, keys)
                starts = torch.zeros(queries, device="cuda", dtype=torch.int32)
                self._assert_mqa_matches(
                    q, k, scales, weights, starts, ends, clean=clean
                )
            for batch, next_n, heads, page, tw, max_ctx, lens in paged_cases:
                q, keys, scales, weights, table = _make_paged(
                    batch, next_n, heads, page, tw
                )
                if lens is None:
                    lens = torch.randint(
                        0,
                        max_ctx + 1,
                        (batch, next_n),
                        device="cuda",
                        dtype=torch.int32,
                    )
                    lens[0, 0] = 0
                self._assert_paged_valid_matches(
                    q, keys, scales, weights, lens, table, max_ctx
                )

        self.assertTrue(
            any(
                kw["BQ"] == 2 and not kw["USE_FP8_DOT"]
                for kw in prefill_spy.launch_kwargs
            )
        )
        for single_page, mask_h in ((False, False), (True, True)):
            self.assertTrue(
                any(
                    kw["BQ"] == 2
                    and not kw["USE_FP8_DOT"]
                    and kw["SINGLE_PAGE"] is single_page
                    and kw["MASK_H"] is mask_h
                    for kw in paged_spy.launch_kwargs
                )
            )

        q_p, keys, p_scales, w_p, table = _make_paged(2, 2, 64, 32, 2)
        lens = torch.tensor([[12, 45], [0, 64]], device="cuda", dtype=torch.int32)
        for kv_arg, tbl_arg in (
            (
                _pack_paged_kv(keys, p_scales),
                torch.empty((2, 0), device="cuda", dtype=torch.int32),
            ),
            (torch.empty((0, 32, 1, 132), device="cuda", dtype=torch.uint8), table),
        ):
            out = legacy_fp8_paged_mqa_logits(q_p, kv_arg, w_p, lens, tbl_arg, 64)
            torch.testing.assert_close(out, torch.zeros_like(out))

    def test_empty_tensors_and_validation_errors(self):
        for m, n in ((0, 8), (4, 0)):
            q, k, s, w = _make_mqa(m, 64, n)
            se = torch.zeros(m, device="cuda", dtype=torch.int32)
            out = legacy_fp8_mqa_logits(q, (k, s), w, se, se)
            self.assertEqual((out.shape, out.dtype), ((m, n), torch.float32))

        packed = torch.zeros((2, 32, 1, 132), device="cuda", dtype=torch.uint8)
        for b, ctx in ((0, 16), (2, 0)):
            q = torch.empty((b, 2, 64, 128), device="cuda").to(torch.float8_e4m3fn)
            w = torch.empty((b * 2, 64), device="cuda")
            lt = torch.zeros((b, 2), device="cuda", dtype=torch.int32)
            self.assertEqual(
                legacy_fp8_paged_mqa_logits(q, packed, w, lt, lt, ctx).shape,
                (b * 2, ctx),
            )

        vq, vk, vs, vw = _make_mqa(2, 16, 4)
        vse = torch.zeros(2, device="cuda", dtype=torch.int32)
        for bad_call in (
            lambda: legacy_fp8_mqa_logits(vq[0], (vk, vs), vw, vse, vse),
            lambda: legacy_fp8_mqa_logits(vq, (vk, vs[:2]), vw, vse, vse),
            lambda: legacy_fp8_mqa_logits(
                torch.randn(2, 16, 64, device="cuda").to(torch.float8_e4m3fn),
                (torch.randn(4, 64, device="cuda").to(torch.float8_e4m3fn), vs),
                vw,
                vse,
                vse,
            ),
        ):
            with self.assertRaises(ValueError):
                bad_call()

        pq = torch.randn(2, 2, 16, 128, device="cuda").to(torch.float8_e4m3fn)
        pw = torch.randn(4, 16, device="cuda")
        pl = torch.ones((2, 2), device="cuda", dtype=torch.int32)
        pt = torch.zeros((2, 2), device="cuda", dtype=torch.int32)
        for bad_call in (
            lambda: legacy_fp8_paged_mqa_logits(pq[0], packed, pw, pl, pt, 16),
            lambda: legacy_fp8_paged_mqa_logits(
                pq,
                torch.zeros((2, 32, 1, 132), device="cuda", dtype=torch.float16),
                pw,
                pl,
                pt,
                16,
            ),
            lambda: legacy_fp8_paged_mqa_logits(pq, packed, pw[:3], pl, pt, 16),
        ):
            with self.assertRaises(ValueError):
                bad_call()

    def test_scalar_one_specialization_edge_cases(self):
        for heads, queries, clean in [
            (1, 1, False),
            (64, 1, True),
            (64, 3, False),
            (64, 3, True),
        ]:
            with self.subTest(
                kernel="prefill_bq1", heads=heads, queries=queries, clean=clean
            ):
                q, k, scales, weights = _make_mqa(queries, heads, 1)
                starts = torch.zeros(queries, device="cuda", dtype=torch.int32)
                ends = torch.ones(queries, device="cuda", dtype=torch.int32)
                if queries >= 3:
                    ends[1] = 0
                self._assert_mqa_matches(
                    q, k, scales, weights, starts, ends, clean=clean
                )

        with mock.patch.object(score_mod, "_get_num_sms", return_value=1):
            for clean in (False, True):
                with self.subTest(kernel="prefill_bq2", clean=clean):
                    q, k, scales, weights = _make_mqa(16, 64, 1)
                    starts = torch.zeros(16, device="cuda", dtype=torch.int32)
                    ends = torch.arange(16, device="cuda", dtype=torch.int32) % 2
                    ends[0] = 1
                    self._assert_mqa_matches(
                        q, k, scales, weights, starts, ends, clean=clean
                    )

        for heads, page in [(1, 64), (64, 16)]:
            q, keys, scales, weights, _ = _make_paged(1, 1, heads, page, 1, pages=1)
            packed = _pack_paged_kv(keys, scales)
            table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
            for lval in (1, 0):
                actual = legacy_fp8_paged_mqa_logits(
                    q,
                    packed,
                    weights,
                    torch.full((1, 1), lval, device="cuda", dtype=torch.int32),
                    table,
                    1,
                )
                expected = (
                    torch.zeros_like(actual)
                    if lval == 0
                    else self.reference(q[0], keys[0, :1], scales[0, :1], weights)
                )
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

        q, keys, scales, weights, _ = _make_paged(16, 2, 64, 64, 1, pages=1)
        lens = torch.randint(0, 2, (16, 2), device="cuda", dtype=torch.int32)
        lens[0, 0], lens[1, 0] = 1, 0
        actual = legacy_fp8_paged_mqa_logits(
            q,
            _pack_paged_kv(keys, scales),
            weights,
            lens,
            torch.zeros((16, 1), device="cuda", dtype=torch.int32),
            1,
        )
        expected = self.reference(
            q.view(32, 64, 128), keys[0, :1], scales[0, :1], weights
        ).masked_fill(lens.reshape(-1, 1) == 0, 0.0)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_bq2_multi_split_odd_even_row_determinism(self):
        q, k, scales, weights = _make_mqa(577, 64, 2560)
        starts = torch.arange(577, device="cuda", dtype=torch.int32) // 4
        ends = torch.minimum(starts + 2560 // 2 + 129, torch.full_like(starts, 2560))
        for clean in (False, True):
            with self.subTest(kernel="prefill_bq2", clean=clean):
                self._assert_mqa_matches(
                    q, k, scales, weights, starts, ends, clean=clean, repeats=5
                )

        qp, pk, ps, wp, table = _make_paged(8, 3, 64, 64, 32)
        max_ctx = 32 * 64
        lens = torch.randint(
            max_ctx // 2, max_ctx + 1, (8, 3), device="cuda", dtype=torch.int32
        )
        self._assert_paged_valid_matches(
            qp, pk, ps, wp, lens, table, max_ctx, repeats=5
        )


if __name__ == "__main__":
    unittest.main()
