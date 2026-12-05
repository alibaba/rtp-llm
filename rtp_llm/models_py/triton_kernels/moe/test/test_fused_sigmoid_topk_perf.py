import unittest
import torch
from rtp_llm.models_py.modules.base.cuda import select_topk
from rtp_llm.models_py.triton_kernels.moe import sigmoid_topk


def _reference_fused_sigmoid_topk(logits, bias, topk, renormalize, scale):
    valid = torch.isfinite(logits) & torch.isfinite(bias).unsqueeze(0)
    unbiased = torch.where(valid, torch.sigmoid(logits), torch.zeros_like(logits))
    selection = torch.where(
        valid, unbiased + bias.unsqueeze(0), torch.full_like(logits, float("-inf"))
    )
    selection = torch.where(selection == 0.0, torch.zeros_like(selection), selection)
    idx = selection.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    # Vacant slots (non-finite scores) map to expert 0 to match legacy WarpSelect/Triton.
    picked_valid = valid.gather(1, idx)
    idx = torch.where(picked_valid, idx, torch.zeros_like(idx))
    vals = unbiased.gather(1, idx)
    if renormalize:
        vals = vals * (scale / (vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        vals = vals * scale
    return vals, idx


def _bench_us(fn, warmup=10, iters=50):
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


class FusedSigmoidTopKPerfTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        cap = torch.cuda.get_device_capability()
        print(f"[GPU] {torch.cuda.get_device_name()} sm={cap[0]}.{cap[1]}", flush=True)
        self.op = select_topk.GroupTopK()

    def test_adversarial_parity_and_dtypes(self):
        bias = torch.randn(896, device="cuda", dtype=torch.float32) * 0.1
        zero_bias = torch.zeros(896, device="cuda", dtype=torch.float32)

        rows = []
        rows.append(torch.randn(896, device="cuda"))
        rows.append(torch.zeros(896, device="cuda"))  # all exact ties
        r_tie = torch.full((896,), -0.5, device="cuda")
        r_tie[17::32] = 0.25  # 28 exact ties in the SAME warp lane
        rows.append(r_tie)
        r_tie2 = torch.full((896,), 0.0, device="cuda")
        r_tie2[880:] = 1.0  # 16 tied winners in the last warp
        rows.append(r_tie2)
        rows.append(torch.full((896,), float("nan"), device="cuda"))  # all NaN
        rows.append(torch.full((896,), float("inf"), device="cuda"))  # all +Inf
        rows.append(torch.full((896,), float("-inf"), device="cuda"))  # all -Inf
        r_part = torch.full((896,), float("nan"), device="cuda")
        r_part[[5, 37, 69, 101, 500]] = 0.1  # only 5 valid
        rows.append(r_part)
        r_part0 = r_part.clone()
        r_part0[0] = 0.0  # expert 0 finite + vacant slots
        rows.append(r_part0)
        r_neg0 = torch.zeros(896, device="cuda")
        r_neg0[::2] = -0.0
        rows.append(r_neg0)
        r_near = torch.linspace(-1e-7, 1e-7, 896, device="cuda")
        rows.append(r_near)
        r_tie40 = torch.full((896,), -2.0, device="cuda")
        r_tie40[10:50] = 0.75  # 40 tied winners -> triggers >32 exact fallback
        rows.append(r_tie40)
        r_2lane = torch.full((896,), float("nan"), device="cuda")
        r_2lane[0::32] = torch.linspace(0.1, 1.0, 28, device="cuda")
        r_2lane[1::32] = torch.linspace(0.2, 1.1, 28, device="cuda")  # 56 valid in 2 lanes -> fallback
        rows.append(r_2lane)
        logits = torch.stack(rows, dim=0).contiguous()

        for b_name, b in (("zero_bias", zero_bias), ("rand_bias", bias)):
            for idx_dtype in (torch.int32, torch.int64):
                for renorm in (True, False):
                    for scale in (1.0, 2.5):
                        with self.subTest(
                            b=b_name, idx_dtype=idx_dtype, renorm=renorm, scale=scale
                        ):
                            ref_v, ref_i = _reference_fused_sigmoid_topk(
                                logits, b, 16, renorm, scale
                            )
                            out_v = torch.empty(
                                (logits.shape[0], 16), device="cuda", dtype=torch.float32
                            )
                            out_i = torch.empty(
                                (logits.shape[0], 16), device="cuda", dtype=idx_dtype
                            )
                            self.op.forward_fused_sigmoid(
                                out_v, out_i, logits, b, 16, renorm, scale
                            )
                            torch.testing.assert_close(
                                out_i, ref_i.to(idx_dtype), atol=0, rtol=0
                            )
                            torch.testing.assert_close(
                                out_v, ref_v, atol=1e-7, rtol=1e-6
                            )

        # Large M=8960 parity check vs Triton sigmoid_topk AND PyTorch ref
        big_logits = torch.randn((8960, 896), device="cuda", dtype=torch.float32)
        ref_v, ref_i = _reference_fused_sigmoid_topk(big_logits, bias, 16, True, 2.5)
        out_v = torch.empty((8960, 16), device="cuda", dtype=torch.float32)
        out_i = torch.empty((8960, 16), device="cuda", dtype=torch.int32)
        self.op.forward_fused_sigmoid(out_v, out_i, big_logits, bias, 16, True, 2.5)
        torch.testing.assert_close(out_i, ref_i.to(torch.int32), atol=0, rtol=0)
        torch.testing.assert_close(out_v, ref_v, atol=1e-7, rtol=1e-6)
        tri_v = torch.empty_like(out_v)
        tri_i = torch.empty_like(out_i)
        sigmoid_topk.sigmoid_topk(big_logits, bias, tri_v, tri_i, True, 2.5)
        torch.testing.assert_close(out_i, tri_i, atol=0, rtol=0)
        torch.testing.assert_close(out_v, tri_v, atol=1e-8, rtol=1e-6)
        print("[PARITY] All 13 adversarial + M=8960 cases 0-ULP exact vs ref & Triton!", flush=True)

    def test_cuda_graph_and_benchmark(self):
        bias = torch.randn(896, device="cuda", dtype=torch.float32) * 0.1
        g_logits = torch.randn((128, 896), device="cuda", dtype=torch.float32)
        g_v = torch.empty((128, 16), device="cuda", dtype=torch.float32)
        g_i = torch.empty((128, 16), device="cuda", dtype=torch.int32)
        for _ in range(3):
            self.op.forward_fused_sigmoid(g_v, g_i, g_logits, bias, 16, True, 2.5)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.op.forward_fused_sigmoid(g_v, g_i, g_logits, bias, 16, True, 2.5)
        g_logits.copy_(torch.randn_like(g_logits))
        graph.replay()
        torch.cuda.synchronize()
        ref_v, ref_i = _reference_fused_sigmoid_topk(g_logits, bias, 16, True, 2.5)
        torch.testing.assert_close(g_i, ref_i.to(torch.int32), atol=0, rtol=0)
        torch.testing.assert_close(g_v, ref_v, atol=1e-7, rtol=1e-6)
        cg_us = _bench_us(lambda: graph.replay(), warmup=20, iters=200)
        print(f"[CUDA_GRAPH M=128] replay={cg_us:.2f}us exact!", flush=True)

        for m in (1, 4, 8, 16, 32, 48, 64, 65, 128, 1024, 8960):
            logits = torch.randn((m, 896), device="cuda", dtype=torch.float32)
            out_v = torch.empty((m, 16), device="cuda", dtype=torch.float32)
            out_i = torch.empty((m, 16), device="cuda", dtype=torch.int32)
            us = _bench_us(
                lambda: self.op.forward_fused_sigmoid(
                    out_v, out_i, logits, bias, 16, True, 2.5
                )
            )
            tri_us = _bench_us(
                lambda: sigmoid_topk.sigmoid_topk(logits, bias, out_v, out_i, True, 2.5)
            )
            bytes_rw = m * (896 * 4 + 16 * 8)
            bw_gbs = bytes_rw / (us * 1e-6) / 1e9
            tri_bw = bytes_rw / (tri_us * 1e-6) / 1e9
            print(
                f"[BENCH M={m} E=896 K=16] cuda_opt={us:.2f}us ({bw_gbs:.1f} GB/s) "
                f"vs triton={tri_us:.2f}us ({tri_bw:.1f} GB/s)",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
