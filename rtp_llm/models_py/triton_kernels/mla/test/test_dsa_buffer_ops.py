import unittest
import torch
import triton

from rtp_llm.models_py.triton_kernels.mla.dsa_buffer_ops import (
    _absorb_query_with_suffix,
    absorbed_query,
)


def _legacy_fused_absorbed_query(q, weight, latent_dim, kernel_heads):
    rows, heads, qdim = q.shape
    nope = weight.shape[1]
    suffix = qdim - nope
    output = torch.empty(
        (rows, kernel_heads, latent_dim + suffix), device=q.device, dtype=q.dtype
    )
    if not rows:
        return output
    block_m, block_n, block_k = 64, 128, 64
    grid = (triton.cdiv(rows, block_m), latent_dim // block_n, kernel_heads)
    _absorb_query_with_suffix[grid](
        q,
        weight,
        output,
        rows,
        q.stride(0),
        q.stride(1),
        *weight.stride(),
        heads,
        kernel_heads,
        nope,
        latent_dim,
        suffix,
        block_m,
        block_n,
        block_k,
        num_warps=4,
    )
    return output


def _bench_us(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


class DsaBufferOpsTest(unittest.TestCase):
    def setUp(self):
        cap = torch.cuda.get_device_capability()
        print(f"[GPU] {torch.cuda.get_device_name()} sm={cap[0]}.{cap[1]}", flush=True)
        torch.manual_seed(2026)

    def test_parity_across_row_thresholds_and_strided_q(self):
        for rows in (0, 1, 32, 128, 512, 513, 1024, 2048):
            for heads, kheads in ((96, 128), (128, 128), (16, 32)):
                with self.subTest(rows=rows, heads=heads, kheads=kheads):
                    q = torch.randn((rows, heads, 192), dtype=torch.bfloat16, device="cuda") * 0.2
                    w = torch.randn((heads, 128, 512), dtype=torch.bfloat16, device="cuda") * 0.2
                    ref = _legacy_fused_absorbed_query(q, w, 512, kheads)
                    opt = absorbed_query(q, w, 512, kheads, fuse_suffix=True)
                    torch.testing.assert_close(opt, ref, atol=1e-2, rtol=1e-2)
                    # Suffix & padded zero heads must be 0-ULP bit-exact.
                    if rows > 0:
                        torch.testing.assert_close(opt[:, :heads, 512:], ref[:, :heads, 512:], atol=0, rtol=0)
                        if kheads > heads:
                            torch.testing.assert_close(opt[:, heads:, :], torch.zeros_like(opt[:, heads:, :]), atol=0, rtol=0)

        # Strided Q slice (non-contiguous row/head strides, contiguous inner dim).
        big_q = torch.randn((600, 112, 192), dtype=torch.bfloat16, device="cuda") * 0.2
        q_slice = big_q[:, :96, :]
        w = torch.randn((96, 128, 512), dtype=torch.bfloat16, device="cuda") * 0.2
        ref = _legacy_fused_absorbed_query(q_slice, w, 512, 128)
        opt = absorbed_query(q_slice, w, 512, 128, fuse_suffix=True)
        torch.testing.assert_close(opt, ref, atol=1e-2, rtol=1e-2)
        print("[PARITY] All row thresholds (0..2048), head configs, and strided Q passed!", flush=True)

    def test_k31_prefill_and_crossover_benchmark(self):
        for label, rows, heads, kheads in [
            ("Small_128", 128, 96, 128),
            ("Cross_512", 512, 96, 128),
            ("Cross_1024", 1024, 96, 128),
            ("Prefill_8960_96_128", 8960, 96, 128),
            ("Prefill_8960_128_128", 8960, 128, 128),
        ]:
            q = torch.randn((rows, heads, 192), dtype=torch.bfloat16, device="cuda") * 0.2
            w = torch.randn((heads, 128, 512), dtype=torch.bfloat16, device="cuda") * 0.2
            ref = _legacy_fused_absorbed_query(q, w, 512, kheads)
            opt = absorbed_query(q, w, 512, kheads, fuse_suffix=True)
            max_diff = (opt.float() - ref.float()).abs().max().item()
            self.assertLessEqual(max_diff, 1e-2)
            t_base = _bench_us(lambda: _legacy_fused_absorbed_query(q, w, 512, kheads))
            t_opt = _bench_us(lambda: absorbed_query(q, w, 512, kheads, fuse_suffix=True))
            print(
                f"[BENCH E4 {label}] base={t_base:.1f}us ({t_base*24/1000:.2f}ms/24L) -> "
                f"opt={t_opt:.1f}us ({t_opt*24/1000:.2f}ms/24L, {t_base/t_opt:.2f}x, "
                f"saved={(t_base-t_opt)*24/1000:.2f}ms/24L) max_diff={max_diff:.4f}",
                flush=True,
            )



    def test_pdl_normalize_partial_and_cuda_graph(self):
        from rtp_llm.models_py.triton_kernels.mla.dsa_kv_chunk import (
            normalize_sparse_partial,
        )

        rows, heads, dim = 128, 96, 512
        out = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device="cuda")
        lse = torch.randn((rows, heads), dtype=torch.float32, device="cuda")
        lse[0, 3] = float("inf")
        lse[5, 7] = float("nan")
        lengths = torch.full((rows,), 1024, dtype=torch.int32, device="cuda")
        lengths[2] = 0
        normal_lse = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
        out_cg = out.clone()
        normal_lse_cg = torch.empty_like(normal_lse)

        normalize_sparse_partial(out, lse, heads, normal_lse, lengths, lse_scale=1.442695)
        for _ in range(2):
            out_cg.copy_(out)
            normalize_sparse_partial(out_cg, lse, heads, normal_lse_cg, lengths, lse_scale=1.442695)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            normalize_sparse_partial(out_cg, lse, heads, normal_lse_cg, lengths, lse_scale=1.442695)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(normal_lse_cg, normal_lse, atol=0, rtol=0, equal_nan=True)
        self.assertEqual(normal_lse[0, 3].item(), float("-inf"))
        self.assertEqual(normal_lse[5, 7].item(), float("-inf"))
        self.assertTrue((normal_lse[2] == float("-inf")).all().item())
        self.assertTrue((out[2] == 0).all().item())
        self.assertTrue((out[0, 3] == 0).all().item())
        self.assertTrue((out[5, 7] == 0).all().item())
        print("[PARITY] normalize_sparse_partial PDL + CUDA Graph PASSED!", flush=True)


if __name__ == "__main__":
    unittest.main()
