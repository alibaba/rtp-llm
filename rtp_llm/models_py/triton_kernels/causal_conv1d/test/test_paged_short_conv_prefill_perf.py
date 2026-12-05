import statistics
import unittest

import torch

from rtp_llm.models_py.triton_kernels.causal_conv1d.paged_short_conv_prefill import (
    paged_short_conv_prefill,
    prepare_paged_short_conv_metadata,
)


def _fp64_reference_cold_w4(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: list[int],
    normalize_qk: bool,
):
    """FP64 reference for cold (prefix=0) W=4 causal conv1d + SiLU + optional Q/K L2Norm."""
    x = mixed_qkv.to(torch.float64)
    w = weight.to(torch.float64)
    t_total, channels = x.shape
    proj = channels // 3
    out = torch.empty((3, t_total, proj), dtype=torch.float64, device=x.device)
    for b in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[b], cu_seqlens[b + 1]
        if e == s:
            continue
        seg = x[s:e]  # [L, 3D]
        L = e - s
        padded = torch.zeros((L + 3, channels), dtype=torch.float64, device=x.device)
        padded[3:] = seg
        y = (
            padded[0:L] * w[:, 0]
            + padded[1 : L + 1] * w[:, 1]
            + padded[2 : L + 2] * w[:, 2]
            + padded[3 : L + 3] * w[:, 3]
        )
        y = y * torch.sigmoid(y)
        y3 = y.view(L, 3, proj).permute(1, 0, 2).contiguous()
        if normalize_qk:
            qk = y3[:2].view(2, L, proj // 128, 128)
            rstd = torch.rsqrt((qk * qk).sum(dim=-1, keepdim=True) + 1e-6)
            y3[:2] = (qk * rstd).view(2, L, proj)
        out[:, s:e, :] = y3
    return out[0], out[1], out[2]


class TestPagedShortConvPrefillPerf(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        torch.manual_seed(42)
        self.device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(
            f"[DEVICE] name={props.name} sm={props.major}.{props.minor} "
            f"sms={props.multi_processor_count}"
        )

    def _run_pair(
        self,
        lengths: list[int],
        *,
        proj: int = 1536,
        in_stride: int = 6560,
        aux_heads: int | None = 12,
        page_size: int = 64,
        has_cache: bool = True,
        normalize_qk: bool = True,
        width: int = 4,
    ):
        cu = [0]
        for ln in lengths:
            cu.append(cu[-1] + ln)
        tokens = cu[-1]
        channels = 3 * proj
        stride = max(in_stride, channels + (aux_heads or 0))
        in_proj = torch.randn((tokens, stride), dtype=torch.bfloat16, device=self.device)
        mixed_qkv = in_proj[:, :channels]
        aux = in_proj[:, stride - aux_heads : stride] if aux_heads else None
        weight = torch.randn((channels, width), dtype=torch.bfloat16, device=self.device)

        cu_host = torch.tensor(cu, dtype=torch.int32)
        cu_dev = cu_host.to(self.device)
        prefix_dev = torch.zeros(len(lengths), dtype=torch.int32, device=self.device)
        meta = prepare_paged_short_conv_metadata(cu_host, self.device)

        if has_cache:
            max_pages = max(1, max((ln + page_size - 1) // page_size for ln in lengths))
            num_blocks = len(lengths) * max_pages + 4
            block_map = torch.zeros(
                (len(lengths), max_pages), dtype=torch.int32, device=self.device
            )
            nxt = 1
            for b, ln in enumerate(lengths):
                n_pages = (ln + page_size - 1) // page_size
                for p in range(n_pages):
                    block_map[b, p] = nxt
                    nxt += 1
            state_ref = torch.full(
                (num_blocks, width - 1, channels),
                -7.0,
                dtype=torch.bfloat16,
                device=self.device,
            )
            state_fast = state_ref.clone()
        else:
            block_map = None
            state_ref = None
            state_fast = None

        out_ref = paged_short_conv_prefill(
            mixed_qkv,
            weight,
            state_ref,
            block_map,
            prefix_dev,
            cu_dev,
            page_size,
            meta,
            aux=aux,
            normalize_qk=normalize_qk,
            has_prefix=True,
        )
        out_fast = paged_short_conv_prefill(
            mixed_qkv,
            weight,
            state_fast,
            block_map,
            prefix_dev,
            cu_dev,
            page_size,
            meta,
            aux=aux,
            normalize_qk=normalize_qk,
            has_prefix=False,
        )
        return (mixed_qkv, weight, cu, out_ref, out_fast, state_ref, state_fast)

    def test_ragged_and_edge_cases(self):
        cases = [
            # Ragged lengths spanning 0, <W, ==W, page boundaries, multi-page
            dict(
                lengths=[0, 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 0],
                page_size=64,
                has_cache=True,
                normalize_qk=False,
            ),
            dict(
                lengths=[0, 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 0],
                page_size=64,
                has_cache=True,
                normalize_qk=True,
            ),
            dict(
                lengths=[17, 128, 193],
                page_size=128,
                has_cache=True,
                normalize_qk=True,
            ),
            dict(
                lengths=[1, 64, 130],
                page_size=64,
                has_cache=False,
                normalize_qk=True,
            ),
            dict(
                lengths=[0, 0],
                page_size=64,
                has_cache=True,
                normalize_qk=True,
            ),
            # Fallback paths: non-128 proj, small page_size, W=3, aux=None
            dict(
                lengths=[10, 70],
                proj=192,
                in_stride=768,
                aux_heads=None,
                page_size=64,
                has_cache=True,
                normalize_qk=False,
            ),
            dict(
                lengths=[10, 70],
                page_size=16,
                has_cache=True,
                normalize_qk=True,
            ),
            dict(
                lengths=[10, 70],
                width=3,
                page_size=64,
                has_cache=True,
                normalize_qk=True,
            ),
        ]
        for idx, kw in enumerate(cases):
            mixed_qkv, weight, cu, out_ref, out_fast, s_ref, s_fast = self._run_pair(
                **kw
            )
            self.assertEqual(len(out_ref), len(out_fast))
            q_ref, k_ref, v_ref = out_ref[:3]
            q_fast, k_fast, v_fast = out_fast[:3]
            if v_ref.numel() > 0:
                self.assertEqual(
                    (v_ref - v_fast).abs().max().item(),
                    0.0,
                    f"case {idx}: V mismatch",
                )
            if len(out_ref) == 4 and out_ref[3].numel() > 0:
                self.assertEqual(
                    (out_ref[3] - out_fast[3]).abs().max().item(),
                    0.0,
                    f"case {idx}: aux mismatch",
                )
            if s_ref is not None:
                self.assertEqual(
                    (s_ref - s_fast).abs().max().item(),
                    0.0,
                    f"case {idx}: conv_state mismatch",
                )
            if q_ref.numel() > 0:
                if not kw.get("normalize_qk", True):
                    self.assertEqual(
                        (q_ref - q_fast).abs().max().item(),
                        0.0,
                        f"case {idx}: Q unnormalized mismatch",
                    )
                    self.assertEqual(
                        (k_ref - k_fast).abs().max().item(),
                        0.0,
                        f"case {idx}: K unnormalized mismatch",
                    )
                else:
                    dq = (q_ref - q_fast).abs().max().item()
                    dk = (k_ref - k_fast).abs().max().item()
                    self.assertLessEqual(dq, 5e-3, f"case {idx}: Q diff={dq}")
                    self.assertLessEqual(dk, 5e-3, f"case {idx}: K diff={dk}")
                    if kw.get("width", 4) == 4:
                        q64, k64, _ = _fp64_reference_cold_w4(
                            mixed_qkv, weight, cu, normalize_qk=True
                        )
                        err_fast_q = (q_fast.to(torch.float64) - q64).abs().max().item()
                        err_ref_q = (q_ref.to(torch.float64) - q64).abs().max().item()
                        err_fast_k = (k_fast.to(torch.float64) - k64).abs().max().item()
                        err_ref_k = (k_ref.to(torch.float64) - k64).abs().max().item()
                        self.assertLessEqual(
                            err_fast_q,
                            err_ref_q + 4e-3,
                            f"case {idx}: fast Q worse than ref vs fp64",
                        )
                        self.assertLessEqual(
                            err_fast_k,
                            err_ref_k + 4e-3,
                            f"case {idx}: fast K worse than ref vs fp64",
                        )
        print(f"[PASS] All {len(cases)} ragged/fallback/edge cases verified.")

    def test_exact_k31_prefill_perf_and_accuracy(self):
        T = 71680
        proj = 1536
        channels = 3 * proj
        in_stride = 6560
        aux_heads = 12
        width = 4

        in_proj = torch.randn((T, in_stride), dtype=torch.bfloat16, device=self.device)
        mixed_qkv = in_proj[:, :channels]
        aux = in_proj[:, 6272 : 6272 + aux_heads]
        weight = torch.randn((channels, width), dtype=torch.bfloat16, device=self.device)
        cu_host = torch.tensor([0, T], dtype=torch.int32)
        cu_dev = cu_host.to(self.device)
        prefix_dev = torch.zeros(1, dtype=torch.int32, device=self.device)
        meta = prepare_paged_short_conv_metadata(cu_host, self.device)

        for page_size in (64, 4096):
            n_pages = (T + page_size - 1) // page_size
            block_map = (
                torch.arange(1, n_pages + 1, dtype=torch.int32, device=self.device)
                .unsqueeze(0)
                .contiguous()
            )
            state_ref = torch.zeros(
                (n_pages + 2, width - 1, channels),
                dtype=torch.bfloat16,
                device=self.device,
            )
            state_fast = torch.zeros_like(state_ref)

            q_r, k_r, v_r, b_r = paged_short_conv_prefill(
                mixed_qkv,
                weight,
                state_ref,
                block_map,
                prefix_dev,
                cu_dev,
                page_size,
                meta,
                aux=aux,
                normalize_qk=True,
                has_prefix=True,
            )
            q_f, k_f, v_f, b_f = paged_short_conv_prefill(
                mixed_qkv,
                weight,
                state_fast,
                block_map,
                prefix_dev,
                cu_dev,
                page_size,
                meta,
                aux=aux,
                normalize_qk=True,
                has_prefix=False,
            )

            dv = (v_r - v_f).abs().max().item()
            db = (b_r - b_f).abs().max().item()
            ds = (state_ref - state_fast).abs().max().item()
            dq = (q_r - q_f).abs().max().item()
            dk = (k_r - k_f).abs().max().item()
            self.assertEqual(dv, 0.0)
            self.assertEqual(db, 0.0)
            self.assertEqual(ds, 0.0)
            self.assertLessEqual(dq, 5e-3)
            self.assertLessEqual(dk, 5e-3)

            # Benchmark
            def bench(has_prefix_flag: bool) -> float:
                for _ in range(10):
                    paged_short_conv_prefill(
                        mixed_qkv,
                        weight,
                        state_fast,
                        block_map,
                        prefix_dev,
                        cu_dev,
                        page_size,
                        meta,
                        aux=aux,
                        normalize_qk=True,
                        has_prefix=has_prefix_flag,
                    )
                torch.cuda.synchronize()
                times = []
                for _ in range(30):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    paged_short_conv_prefill(
                        mixed_qkv,
                        weight,
                        state_fast,
                        block_map,
                        prefix_dev,
                        cu_dev,
                        page_size,
                        meta,
                        aux=aux,
                        normalize_qk=True,
                        has_prefix=has_prefix_flag,
                    )
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e) * 1000.0)
                return statistics.median(times)

            base_us = bench(True)
            fast_us = bench(False)
            speedup = base_us / fast_us
            saved_69l_ms = (base_us - fast_us) * 69.0 / 1000.0
            print(
                f"[K3.1 T={T} D={channels} stride={in_stride} page={page_size}] "
                f"base={base_us:.1f} us  fast={fast_us:.1f} us  "
                f"speedup={speedup:.2f}x  saved_69L={saved_69l_ms:.2f} ms  "
                f"(dv={dv}, db={db}, ds={ds}, dq={dq:.6f}, dk={dk:.6f})"
            )


    def test_cuda_vs_triton_tp8_and_tp4_benchmark(self):
        from unittest.mock import patch
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        self.assertTrue(
            hasattr(rtp_llm_ops, "paged_short_conv_cold_w4"),
            "CUDA AOT paged_short_conv_cold_w4 must be registered",
        )
        for label, T, proj, stride, aux_heads, w_dtype in (
            ("TP8_L71680_F32W", 71680, 1536, 6560, 12, torch.float32),
            ("TP8_L71680_BF16W", 71680, 1536, 6560, 12, torch.bfloat16),
            ("TP4_L71680_F32W", 71680, 3072, 12608, 24, torch.float32),
            ("TP8_L8960_F32W", 8960, 1536, 6560, 12, torch.float32),
        ):
            channels = 3 * proj
            page_size = 64
            in_proj = torch.randn((T, stride), dtype=torch.bfloat16, device=self.device)
            mixed_qkv = in_proj[:, :channels]
            aux = in_proj[:, stride - aux_heads : stride]
            weight = torch.randn((channels, 4), dtype=w_dtype, device=self.device)
            cu_host = torch.tensor([0, T], dtype=torch.int32)
            cu_dev = cu_host.to(self.device)
            prefix_dev = torch.zeros(1, dtype=torch.int32, device=self.device)
            meta = prepare_paged_short_conv_metadata(cu_host, self.device)
            n_pages = (T + page_size - 1) // page_size
            block_map = torch.arange(1, n_pages + 1, dtype=torch.int32, device=self.device).view(1, -1)
            state_tri = torch.zeros((n_pages + 2, 3, channels), dtype=torch.bfloat16, device=self.device)
            state_cu = torch.zeros_like(state_tri)

            def run_cuda():
                return paged_short_conv_prefill(
                    mixed_qkv, weight, state_cu, block_map, prefix_dev, cu_dev,
                    page_size, meta, aux=aux, normalize_qk=True, has_prefix=False,
                )

            import rtp_llm.models_py.triton_kernels.causal_conv1d.paged_short_conv_prefill as psc_mod

            def run_triton():
                with patch.object(psc_mod, "_CUDA_COLD_W4_OP", None):
                    return paged_short_conv_prefill(
                        mixed_qkv, weight, state_tri, block_map, prefix_dev, cu_dev,
                        page_size, meta, aux=aux, normalize_qk=True, has_prefix=False,
                    )

            out_tri = run_triton()
            out_cu = run_cuda()
            torch.cuda.synchronize()
            dq = (out_tri[0] - out_cu[0]).abs().max().item()
            dk = (out_tri[1] - out_cu[1]).abs().max().item()
            dv = (out_tri[2] - out_cu[2]).abs().max().item()
            da = (out_tri[3] - out_cu[3]).abs().max().item()
            ds = (state_tri - state_cu).abs().max().item()

            def bench(fn):
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(25):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    fn()
                    e.record()
                    torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e) * 1000.0)
                return statistics.median(ts)

            out_pre = torch.empty((3, T, proj), dtype=torch.bfloat16, device=self.device)
            aux_pre = torch.empty((T, aux_heads), dtype=torch.bfloat16, device=self.device)
            def run_cuda_raw():
                rtp_llm_ops.paged_short_conv_cold_w4(
                    mixed_qkv, weight, state_cu, block_map, cu_dev,
                    meta.batch_ptr, meta.token_chunk_offset_ptr,
                    out_pre, aux, aux_pre, proj, page_size, True,
                )
            t_tri = bench(run_triton)
            t_cu = bench(run_cuda)
            t_raw = bench(run_cuda_raw)
            total_mb = (T * channels * 4 + n_pages * 3 * channels * 2) / 1e6
            print(
                f"[CUDA vs TRITON {label:11s}] triton={t_tri:6.1f}us ({total_mb/t_tri:4.2f}TB/s) "
                f"| cuda={t_cu:6.1f}us ({total_mb/t_cu:4.2f}TB/s) "
                f"| raw_kernel={t_raw:6.1f}us ({total_mb/t_raw:4.2f}TB/s) "
                f"| speedup={t_tri/t_cu:.2f}x | save_69L={(t_tri-t_cu)*69/1000:+.2f}ms "
                f"(dq={dq:.5f}, dk={dk:.5f}, dv={dv:.5f}, da={da:.5f}, ds={ds:.5f})",
                flush=True,
            )
            self.assertLessEqual(dv, 0.0625)
            self.assertEqual(da, 0.0)
            self.assertEqual(ds, 0.0)
            self.assertLessEqual(dq, 5e-3)
            self.assertLessEqual(dk, 5e-3)

    def test_cuda_multi_request_and_edge_cases(self):
        from rtp_llm.models_py.triton_kernels.causal_conv1d.paged_short_conv_prefill import (
            _paged_short_conv_cold_w4_kernel,
        )
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        self.assertTrue(hasattr(rtp_llm_ops, "paged_short_conv_cold_w4"))
        torch.manual_seed(123)
        # Multi-request batch mixing full 64-token chunks, short tails (<64),
        # multi-page sequences crossing chunks_per_cta=4 boundaries, and exact page multiples.
        seq_lens = [1, 3, 64, 65, 193, 320, 515, 256, 77]
        T = sum(seq_lens)
        proj = 1536
        channels = 3 * proj
        stride_t = 6560
        aux_heads = 12
        page_size = 64
        full = torch.randn((T, stride_t), dtype=torch.bfloat16, device=self.device) * 0.5
        mixed_qkv = full[:, :channels]
        aux = full[:, channels : channels + aux_heads]
        weight = torch.randn((channels, 4), dtype=torch.float32, device=self.device) * 0.25

        cu_list = [0]
        for s in seq_lens:
            cu_list.append(cu_list[-1] + s)
        cu_dev = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        cu_cpu = torch.tensor(cu_list, dtype=torch.int32)
        pref_dev = torch.zeros((len(seq_lens),), dtype=torch.int32, device=self.device)
        meta = prepare_paged_short_conv_metadata(cu_cpu, device=self.device)

        max_pages = max((s + page_size - 1) // page_size for s in seq_lens)
        block_map = torch.zeros((len(seq_lens), max_pages), dtype=torch.int32, device=self.device)
        next_blk = 1
        for b, s in enumerate(seq_lens):
            npages = (s + page_size - 1) // page_size
            for p in range(npages):
                block_map[b, p] = next_blk
                next_blk += 1

        for normalize_qk in (True, False):
            for with_cache in (True, False):
                state_tri = torch.zeros((next_blk, 3, channels), dtype=torch.bfloat16, device=self.device) if with_cache else None
                state_cu = torch.zeros((next_blk, 3, channels), dtype=torch.bfloat16, device=self.device) if with_cache else None
                bmap = block_map if with_cache else None

                out_tri = torch.empty((3, T, proj), dtype=torch.bfloat16, device=self.device)
                aux_tri = torch.empty((T, aux_heads), dtype=torch.bfloat16, device=self.device)
                grid = (meta.total_chunks, channels // 128)
                cache_arg = state_tri if with_cache else mixed_qkv
                block_arg = bmap if with_cache else cu_dev
                _paged_short_conv_cold_w4_kernel[grid](
                    mixed_qkv, weight, cache_arg, block_arg, cu_dev,
                    meta.batch_ptr, meta.token_chunk_offset_ptr,
                    out_tri, aux, aux_tri,
                    mixed_qkv.stride(0), mixed_qkv.stride(1),
                    weight.stride(0), weight.stride(1),
                    *(state_tri.stride() if with_cache else (0, 0, 0)),
                    *(bmap.stride() if with_cache else (0, 0)),
                    out_tri.stride(0), out_tri.stride(1), out_tri.stride(2),
                    aux.stride(0), aux.stride(1),
                    aux_tri.stride(0), aux_tri.stride(1),
                    bmap.shape[1] if with_cache else 0,
                    state_tri.shape[0] if with_cache else 0,
                    PROJECTION_SIZE=proj, BT=64, BD=128, PAGE_SIZE=page_size,
                    HAS_CACHE=with_cache, HAS_RAW_AUX=True,
                    AUX_HEADS=aux_heads, AUX_BLOCK=16, NORM_QK=normalize_qk,
                    num_warps=1, num_stages=2,
                )
                q_cu, k_cu, v_cu, a_cu = paged_short_conv_prefill(
                    mixed_qkv, weight, state_cu, bmap, pref_dev, cu_dev,
                    page_size, meta, aux=aux, normalize_qk=normalize_qk, has_prefix=False,
                )
                torch.testing.assert_close(q_cu, out_tri[0], atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(k_cu, out_tri[1], atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(v_cu, out_tri[2], atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(a_cu, aux_tri, atol=0.0, rtol=0.0)
                if with_cache:
                    torch.testing.assert_close(state_cu, state_tri, atol=0.0, rtol=0.0)
        print("[CUDA MULTI-REQ EDGE CASES] ALL PASSED (norm=True/False x cache=True/False)!", flush=True)

if __name__ == "__main__":
    unittest.main()
