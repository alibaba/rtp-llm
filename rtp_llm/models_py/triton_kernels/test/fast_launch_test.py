"""Unit tests for Triton low-overhead ``fast_launch``."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.fast_launch import (
    _clear_fast_launch_cache,
    fast_launch,
    fast_launch_capture_scope,
    get_fast_fn,
    get_fast_launch_entries,
    is_cuda_stream_capturing,
)
from rtp_llm.models_py.triton_kernels.sparse_mla.block_index_to_global import (
    triton_convert_req_index_to_global_index,
)


@triton.jit(do_not_specialize=["n_elems", "stride0"])
def _scale_add_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    n_elems,
    stride0,
    scale,
    USE_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elems
    val = tl.load(x_ptr + offs * stride0, mask=mask, other=0.0).to(tl.float32)
    if USE_BIAS and bias_ptr is not None:
        val = val + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (val * scale).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _specialized_ptr_int_kernel(in_ptr, out_ptr, val_mult, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(out_ptr + offs, tl.load(in_ptr + offs) * val_mult)


@triton.jit
def _sum_tuple_kernel(in_ptr, out_ptr, pair, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(out_ptr + offs, tl.load(in_ptr + offs) + pair[0])


@triton.jit
def _grid2d_kernel(out_ptr, stride0, scale, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(out_ptr + row * stride0 + col, (row * 100 + col).to(tl.float32) * scale)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FastLaunchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        for fn in (
            _scale_add_kernel,
            _specialized_ptr_int_kernel,
            _sum_tuple_kernel,
            _grid2d_kernel,
        ):
            _clear_fast_launch_cache(fn)

    def test_parity_with_various_types_constexpr_none_and_alignment(self) -> None:
        def cb_grid(meta):
            return (triton.cdiv(meta["n_elems"], meta["BLOCK_SIZE"]),)

        ac = torch.testing.assert_close
        for dtype in (torch.bfloat16, torch.float32):
            for n in (1, 16, 17, 128, 255):
                x = torch.randn(n, dtype=dtype, device=self.device)
                bias = torch.randn(n, dtype=dtype, device=self.device)
                of, oref = torch.empty_like(x), torch.empty_like(x)
                g = (triton.cdiv(n, 64),)
                variants = (
                    (
                        g,
                        (x, bias),
                        (n, 1, 1.5),
                        dict(USE_BIAS=True, BLOCK_SIZE=64, num_warps=4),
                    ),
                    (
                        cb_grid,
                        (x, None),
                        (),
                        dict(
                            n_elems=n,
                            stride0=1,
                            scale=0.5,
                            USE_BIAS=True,
                            BLOCK_SIZE=64,
                        ),
                    ),
                )
                for fg, pre, post, kw in variants:
                    fast_launch(_scale_add_kernel, fg, *pre, of, *post, **kw)
                    _scale_add_kernel[g](*pre, oref, *post, **kw)
                    ac(of, oref)

        # Aligned vs 4-byte unaligned slice, and int==1 / %16==0 / %16!=0 / >int32
        base = torch.arange(64, dtype=torch.float32, device=self.device)
        of, oref = torch.empty(16, device=self.device), torch.empty(
            16, device=self.device
        )
        for ptr_in in (base[:16], base[1:17]):
            for mult in (1, 16, 17, 1 << 33):
                fast_launch(_specialized_ptr_int_kernel, (1,), ptr_in, of, mult, N=16)
                _specialized_ptr_int_kernel[(1,)](ptr_in, oref, mult, N=16)
                ac(of, oref)

    def test_no_recompile_and_cache_clear_invalidation(self) -> None:
        k, dev = _specialized_ptr_int_kernel, torch.cuda.current_device()
        k.device_caches.clear()
        _clear_fast_launch_cache(k)
        x = torch.randn(32, device=self.device)
        x2 = torch.randn(32, device=self.device)
        out, out2 = torch.empty_like(x), torch.empty_like(x2)
        ac = torch.testing.assert_close

        for inp, dst, mult in ((x, out, 3), (x2, out2, 5)):
            fast_launch(k, (1,), inp, dst, mult, N=32)
            self.assertEqual(len(k.device_caches[dev][0]), 1)

        for clear_fn, mult in (
            (k.device_caches.clear, 7),
            (lambda: k.device_caches[dev][0].clear(), 9),
        ):
            clear_fn()
            fast_launch(k, (1,), x2, out2, mult, N=32)
            self.assertEqual(len(k.device_caches[dev][0]), 1)
            ac(out2, x2 * mult)

        for mult in (16, 3, 16):
            fast_launch(k, (1,), x2, out2, mult, N=32)
            ac(out2, x2 * mult)
            self.assertEqual(len(k.device_caches[dev][0]), 2)

    def test_cuda_graph_capture_and_special_fallbacks(self) -> None:
        x = torch.arange(16, dtype=torch.float32, device=self.device)
        out, ac, k = (
            torch.empty_like(x),
            torch.testing.assert_close,
            _specialized_ptr_int_kernel,
        )

        fast_launch(_sum_tuple_kernel, (1,), x, out, (3, 0), N=16)
        ac(out, x + 3)

        fast_launch(k, (1,), x, out, 2, N=16)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fast_launch(k, (1,), x, out, 4, N=16)
        g.replay()
        torch.cuda.synchronize()
        ac(out, x * 4)

        scope = fast_launch_capture_scope(False)
        with scope:
            self.assertFalse(is_cuda_stream_capturing())
            fast_launch(k, (1,), x, out, 5, N=16)
        self.assertFalse(is_cuda_stream_capturing())
        ac(out, x * 5)
        with scope:
            with fast_launch_capture_scope(True):
                self.assertTrue(is_cuda_stream_capturing())
                fast_launch(k, (1,), x, out, 6, N=16)
            self.assertFalse(is_cuda_stream_capturing())
        ac(out, x * 6)

        fast_launch(k, (1,), x, out, 7, N=16)
        self.assertIsNotNone(get_fast_fn(k))
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ) as mc:
            self.assertTrue(is_cuda_stream_capturing())
            fast_launch(k, (1,), x, out, 8, N=16)
            self.assertGreaterEqual(mc.call_count, 1)
        ac(out, x * 8)

        mock_fn = MagicMock()
        fast_launch(mock_fn, (1,), x, out)
        mock_fn.__getitem__.assert_called_once_with((1,))

    def test_zero_grid_noop_2d_grid_and_u32_i64_buckets(self) -> None:
        ac, k = torch.testing.assert_close, _specialized_ptr_int_kernel
        x = torch.arange(16, dtype=torch.float32, device=self.device)
        out = torch.full((16,), -7.0, dtype=torch.float32, device=self.device)

        # Warm to slow dispatcher (1st call) and MRU fast closure (2nd call), then test 0-dim grids.
        fast_launch(k, (1,), x, out, 3, N=16)
        ac(out, x * 3)
        out.fill_(-7.0)
        fast_launch(k, (0,), x, out, 3, N=16)
        ac(out, torch.full_like(out, -7.0))

        fast_launch(k, (1,), x, out, 3, N=16)
        self.assertIsNotNone(get_fast_fn(k))
        out.fill_(-7.0)
        for zero_grid in ((0,), (0, 1), (1, 0), (1, 1, 0), lambda _m: (0,)):
            fast_launch(k, zero_grid, x, out, 3, N=16)
            ac(out, torch.full_like(out, -7.0))

        # 2D grid launch across cold, slow-dispatcher, and hot MRU closure.
        out2d = torch.empty((4, 32), dtype=torch.float32, device=self.device)
        ref2d = torch.empty_like(out2d)
        for scale in (1.5, 2.5, 3.5):
            fast_launch(
                _grid2d_kernel, (4, 2), out2d, out2d.stride(0), scale, BLOCK_N=16
            )
            _grid2d_kernel[(4, 2)](ref2d, ref2d.stride(0), scale, BLOCK_N=16)
            ac(out2d, ref2d)
        self.assertIsNotNone(get_fast_fn(_grid2d_kernel))
        out2d.fill_(-9.0)
        for zg in ((0, 2), (4, 0)):
            fast_launch(_grid2d_kernel, zg, out2d, out2d.stride(0), 2.0, BLOCK_N=16)
            ac(out2d, torch.full_like(out2d, -9.0))

        # u32 ([2**31, 2**32-1]) vs i64 bucket separation (P1-4).
        _clear_fast_launch_cache(k)
        dev = torch.cuda.current_device()
        x64 = torch.ones(16, dtype=torch.float64, device=self.device)
        o64, oref64 = torch.empty_like(x64), torch.empty_like(x64)
        for vals, expected_buckets in (
            (
                (
                    (1 << 31) + 17,
                    (1 << 31) + 17,
                    (1 << 33) + 17,
                    (1 << 33) + 17,
                    -(1 << 31) - 17,
                    (1 << 31) + 17,
                ),
                2,
            ),
            ((1 << 31, 1 << 31, 1 << 33, 1 << 33), 4),
        ):
            for val in vals:
                fast_launch(k, (1,), x64, o64, val, N=16)
                k[(1,)](x64, oref64, val, N=16)
                ac(o64, oref64, rtol=0.0, atol=0.0)
            self.assertEqual(len(get_fast_launch_entries(k, dev)), expected_buckets)

    def test_convert_req_index_to_global_out_strided_and_validation(self) -> None:
        num_tokens, topk, tpb, epb = 4, 256, 64, 64
        req_id = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=self.device)
        block_table = torch.tensor(
            [[3, 7, 0, 11], [5, 0, 9, 13]], dtype=torch.int32, device=self.device
        )
        ti_backing = torch.full(
            (num_tokens, 320), 999999, dtype=torch.int32, device=self.device
        )
        base_row = torch.arange(topk, dtype=torch.int32, device=self.device)
        for r in range(num_tokens):
            row = (base_row + r * 17) % (4 * tpb)
            row[0], row[1] = -1, 5 * tpb
            ti_backing[r, :topk] = row
        ti_strided = ti_backing[:, :topk]
        self.assertEqual(ti_strided.stride(), (320, 1))

        def call(ti, out=None):
            return triton_convert_req_index_to_global_index(
                req_id,
                block_table,
                ti,
                tpb,
                epb,
                NUM_TOPK_TOKENS=topk,
                BLOCK_N=128,
                out=out,
            )

        ref = call(ti_strided.contiguous())
        self.assertTrue(torch.equal(call(ti_strided), ref))
        ref_h = ref.cpu()
        self.assertEqual(
            (int(ref_h[0, 0]), int(ref_h[0, 1]), int(ref_h[0, 2]), int(ref_h[0, 128])),
            (-1, -1, 3 * epb + 2, -1),
        )

        # Preallocated contiguous & row-strided out= buffer reuse.
        prealloc = torch.full(
            (num_tokens, topk), -999, dtype=torch.int32, device=self.device
        )
        got_out = call(ti_strided, out=prealloc)
        self.assertIs(got_out, prealloc)
        self.assertEqual(got_out.data_ptr(), prealloc.data_ptr())
        self.assertTrue(torch.equal(got_out, ref))

        out_backing = torch.full(
            (num_tokens, 320), -555, dtype=torch.int32, device=self.device
        )
        out_view = out_backing[:, :topk]
        got_view = call(ti_strided, out=out_view)
        self.assertIs(got_view, out_view)
        self.assertTrue(torch.equal(got_view, ref))
        self.assertTrue(bool((out_backing[:, topk:] == -555).all()))

        bad_outs = (
            torch.empty((num_tokens + 1, topk), dtype=torch.int32, device=self.device),
            torch.empty((num_tokens, topk // 2), dtype=torch.int32, device=self.device),
            torch.empty((num_tokens * topk,), dtype=torch.int32, device=self.device),
            torch.empty((num_tokens, topk), dtype=torch.int64, device=self.device),
            torch.empty((num_tokens, topk), dtype=torch.int32, device="cpu"),
            torch.empty((num_tokens, topk * 2), dtype=torch.int32, device=self.device)[
                :, ::2
            ],
        )
        for bad_out in bad_outs:
            with self.assertRaises(AssertionError):
                call(ti_strided, out=bad_out)

    def test_cpu_tensor_raises_error_cleanly(self) -> None:
        x_cpu = torch.zeros(16, dtype=torch.float32)
        with self.assertRaises(ValueError):
            fast_launch(
                _specialized_ptr_int_kernel,
                (1,),
                x_cpu,
                torch.empty_like(x_cpu),
                2,
                N=16,
            )


if __name__ == "__main__":
    unittest.main()
