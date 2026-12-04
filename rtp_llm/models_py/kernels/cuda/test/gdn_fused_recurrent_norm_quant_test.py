import unittest

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    quant_weight_ue8m0_packed,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated
from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
from rtp_llm.ops.compute_ops import rtp_llm_ops


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.to(torch.float32).reshape(-1), b.to(torch.float32).reshape(-1)
    if torch.all(af == 0) and torch.all(bf == 0):
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None,
    "NVIDIA CUDA is required",
)
class GdnFusedRecurrentNormQuantTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1707)
        torch.cuda.manual_seed(1707)
        self.device = torch.device("cuda", torch.cuda.current_device())

    def _run_reference_unfused(
        self, *, q, k, v, z, a, b, a_log, dt_bias, ssm_states, block_map,
        sequence_lengths, norm_weight, seq_size_per_block: int,
        is_sigmoid: bool, output_ue8m0: bool, use_qk_l2norm: bool = True,
    ):
        batch, seq, _, dim = q.shape
        hv = v.shape[2]
        y_rec, _ = fused_recurrent_gated_delta_rule(
            q=q, k=k, v=v, g=None, beta=None, scale=None,
            initial_state=ssm_states, inplace_final_state=True,
            block_map=block_map, seq_size_per_block=seq_size_per_block,
            sequence_lengths=sequence_lengths, use_qk_l2norm_in_kernel=use_qk_l2norm,
            A_log=a_log, a=a, b=b, dt_bias=dt_bias,
        )
        y_norm = RmsNormGated(
            norm_weight, group_size=dim, eps=1e-6,
            activation="sigmoid" if is_sigmoid else "silu",
        )(y_rec.reshape(batch * seq, hv * dim), z)
        if not output_ue8m0:
            return None, None, y_norm
        y_fp8, y_scales = sgl_per_token_group_quant_fp8(
            y_norm, group_size=dim, eps=1e-4, column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True,
        )
        return y_fp8, y_scales, y_norm

    def test_parity_across_dtypes_shapes_activations_and_ue8m0(self) -> None:
        configs = [
            (1, 1, 4, 16, torch.float32, torch.bfloat16, False, True, torch.bfloat16, False),
            (4, 1, 4, 16, torch.bfloat16, torch.bfloat16, True, True, torch.float32, False),
            (8, 1, 4, 16, torch.float16, torch.float16, False, False, torch.float16, False),
            (16, 1, 4, 16, torch.float32, torch.bfloat16, True, True, torch.bfloat16, True),
            (4, 4, 4, 16, torch.bfloat16, torch.bfloat16, False, True, torch.float32, True),
            (8, 1, 2, 6, torch.float16, torch.bfloat16, True, False, torch.bfloat16, True),
        ]
        dim, seq_size_per_block = 128, 64
        for idx, (B, T, H, HV, ssm_dt, val_dt, is_sig, shared_w, w_dt, out_ue8) in enumerate(configs):
            with self.subTest(idx=idx, B=B, T=T, HV=HV, ssm_dt=ssm_dt, out_ue8=out_ue8):
                torch.manual_seed(200 + idx)
                M, cols = B * T, 3 + T
                q = torch.randn(B, T, H, dim, device=self.device, dtype=val_dt) * 0.25
                k = torch.randn(B, T, H, dim, device=self.device, dtype=val_dt) * 0.25
                v = torch.randn(B, T, HV, dim, device=self.device, dtype=val_dt) * 0.25
                z = torch.randn(M, HV * dim, device=self.device, dtype=val_dt) * 0.5
                a = torch.randn(B, T, HV, device=self.device, dtype=val_dt) * 0.2
                b = torch.randn(B, T, HV, device=self.device, dtype=val_dt) * 0.2
                a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
                dt_bias = torch.randn(HV, device=self.device, dtype=val_dt) * 0.2
                norm_w = torch.randn(dim if shared_w else HV * dim, device=self.device, dtype=w_dt) * 0.5 + 1.0
                ssm_seed = torch.randn(1 + B * cols, HV, dim, dim, device=self.device, dtype=ssm_dt) * 0.1
                ssm_seed[0].zero_()
                block_map = torch.arange(1, 1 + B * cols, device=self.device, dtype=torch.int32).reshape(B, cols)
                seq_lens = torch.randint(1, 140, (B,), device=self.device, dtype=torch.int32)
                ssm_ref, ssm_fused = ssm_seed.clone(), ssm_seed.clone()
                ref_q, ref_s, ref_y = self._run_reference_unfused(
                    q=q, k=k, v=v, z=z, a=a, b=b, a_log=a_log, dt_bias=dt_bias,
                    ssm_states=ssm_ref, block_map=block_map, sequence_lengths=seq_lens,
                    norm_weight=norm_w, seq_size_per_block=seq_size_per_block,
                    is_sigmoid=is_sig, output_ue8m0=out_ue8,
                )
                fused_q, fused_s, fused_y = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q, k, v, z, a, b, a_log, dt_bias, ssm_fused, block_map, seq_lens,
                    norm_w, seq_size_per_block, 0.0, 1e-6, is_sig, out_ue8, True,
                )
                self.assertGreaterEqual(_cos_sim(ssm_fused, ssm_ref), 0.9999)
                self.assertLess(float((ssm_fused.float() - ssm_ref.float()).abs().max().item()), 5e-2)
                if not out_ue8:
                    self.assertIsNone(fused_q)
                    self.assertIsNone(fused_s)
                    self.assertGreaterEqual(_cos_sim(fused_y, ref_y), 0.9999)
                else:
                    self.assertIsNone(fused_y)
                    shifts = torch.tensor([0, 8, 16, 24], device=self.device, dtype=torch.int64)
                    f_u8 = ((fused_s[:M].to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(M, -1)
                    r_u8 = ((ref_s[:M].to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(M, -1)
                    if HV % 4 != 0:
                        self.assertTrue(torch.all(f_u8[:, HV:] == 0))
                    self.assertGreaterEqual(float((f_u8[:, :HV] == r_u8[:, :HV]).float().mean().item()), 0.95)
                    self.assertGreaterEqual(float(((f_u8[:, :HV] - r_u8[:, :HV]).abs() <= 1).float().mean().item()), 0.999)
                    deq = fused_q.float().view(M, HV, dim) * torch.pow(2.0, (f_u8[:, :HV].float() - 127.0).unsqueeze(-1))
                    self.assertGreaterEqual(_cos_sim(deq.reshape(M, HV * dim), ref_y), 0.999)
                    if has_deep_gemm() and is_deep_gemm_e8m0_used() and (HV * dim) % 128 == 0:
                        w_fp8, w_s = quant_weight_ue8m0_packed(torch.randn(256, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.02)
                        out_ref = torch.empty((M, 256), device=self.device, dtype=torch.bfloat16)
                        out_fus = torch.empty((M, 256), device=self.device, dtype=torch.bfloat16)
                        fp8_gemm_nt((ref_q, ref_s), (w_fp8, w_s), out_ref, disable_ue8m0_cast=False)
                        fp8_gemm_nt((fused_q, fused_s), (w_fp8, w_s), out_fus, disable_ue8m0_cast=False)
                        self.assertGreaterEqual(_cos_sim(out_fus, out_ref), 0.9995)

    def test_padding_dummy_blocks_seq1_and_narrow_block_map(self) -> None:
        B, T, H, HV, dim, sbp = 4, 2, 2, 8, 128, 128
        narrow_bm = torch.tensor([[0, 1, 2], [0, 2, 3], [3, 4, 5], [5, 6, 7]], device=self.device, dtype=torch.int32)[:, :1]
        seq_lens = torch.tensor([0, 1, 1, 129], device=self.device, dtype=torch.int32)
        q = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.3
        k = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.3
        v = torch.randn(B, T, HV, dim, device=self.device, dtype=torch.bfloat16) * 0.3
        z = torch.randn(B * T, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.3
        a = torch.randn(B * T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(B * T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0
        ssm_seed = torch.randn(10, HV, dim, dim, device=self.device, dtype=torch.float32) * 0.1
        ssm_seed[0].zero_()
        ssm_ref, ssm_fused, ssm_u8 = ssm_seed.clone(), ssm_seed.clone(), ssm_seed.clone()
        _, _, ref_y = self._run_reference_unfused(
            q=q, k=k, v=v, z=z, a=a, b=b, a_log=a_log, dt_bias=dt_bias,
            ssm_states=ssm_ref, block_map=narrow_bm, sequence_lengths=seq_lens,
            norm_weight=norm_w, seq_size_per_block=sbp, is_sigmoid=True, output_ue8m0=False,
        )
        fq, fs, fy = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
            q, k, v, z, a, b, a_log, dt_bias, ssm_fused, narrow_bm, seq_lens, norm_w, sbp, 0.0, 1e-6, True, False, True,
        )
        self.assertIsNone(fq)
        self.assertIsNone(fs)
        self.assertTrue(torch.all(fy[:4] == 0))
        for blk in (0, 1, 2):
            self.assertTrue(torch.equal(ssm_fused[blk], ssm_seed[blk]))
        self.assertGreaterEqual(_cos_sim(fy, ref_y), 0.9999)
        self.assertGreaterEqual(_cos_sim(ssm_fused, ssm_ref), 0.9999)
        fq8, _, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
            q, k, v, z, a, b, a_log, dt_bias, ssm_u8, narrow_bm, seq_lens, norm_w, sbp, 0.0, 1e-6, True, True, True,
        )
        self.assertTrue(torch.all(fq8[:4].view(torch.uint8) == 0))
        self.assertGreaterEqual(_cos_sim(ssm_u8, ssm_ref), 0.9999)

    def test_cuda_graph_capture_and_live_replay(self) -> None:
        B, T, H, HV, dim, sbp = 4, 1, 4, 16, 128, 64
        q = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.25
        k = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.25
        v = torch.randn(B, T, HV, dim, device=self.device, dtype=torch.bfloat16) * 0.25
        z = torch.randn(B * T, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.5
        a = torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0
        ssm_seed = torch.randn(16, HV, dim, dim, device=self.device, dtype=torch.float32) * 0.1
        ssm_seed[0].zero_()
        ssm_graph = ssm_seed.clone()
        block_map = torch.arange(1, 1 + B * 2, device=self.device, dtype=torch.int32).reshape(B, 2)
        seq_lens = torch.tensor([5, 10, 15, 20], device=self.device, dtype=torch.int32)
        for _ in range(3):
            rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q, k, v, z, a, b, a_log, dt_bias, ssm_seed.clone(), block_map, seq_lens, norm_w, sbp, 0.0, 1e-6, True, True,
            )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gq, gs, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q, k, v, z, a, b, a_log, dt_bias, ssm_graph, block_map, seq_lens, norm_w, sbp, 0.0, 1e-6, True, True,
            )
        try:
            for step in range(3):
                q.normal_(0, 0.2 * (step + 1))
                k.normal_(0, 0.2 * (step + 1))
                v.normal_(0, 0.2 * (step + 1))
                z.normal_(0, 0.4 * (step + 1))
                norm_w.normal_(1.0, 0.2)
                ssm_graph.copy_(ssm_seed)
                ssm_eager = ssm_seed.clone()
                eq, es, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q, k, v, z, a, b, a_log, dt_bias, ssm_eager, block_map, seq_lens, norm_w, sbp, 0.0, 1e-6, True, True,
                )
                g.replay()
                self.assertTrue(torch.equal(gq.view(torch.uint8), eq.view(torch.uint8)))
                self.assertTrue(torch.equal(gs, es) and torch.equal(ssm_graph, ssm_eager))
        finally:
            g.reset()

    def test_split_v_t8_and_t9_parity(self) -> None:
        dim, sbp, B, H, HV = 128, 64, 1, 2, 12
        for T in (8, 9):
            with self.subTest(T=T):
                torch.manual_seed(900 + T)
                q = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.25
                k = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.25
                v = torch.randn(B, T, HV, dim, dtype=torch.bfloat16, device=self.device) * 0.25
                z = torch.randn(B * T, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.5
                a = torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
                b = torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
                a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
                dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
                norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0
                ssm_seed = torch.randn(1 + B * (3 + T), HV, dim, dim, device=self.device, dtype=torch.bfloat16) * 0.1
                ssm_seed[0].zero_()
                block_map = torch.arange(1, 1 + B * (3 + T), device=self.device, dtype=torch.int32).reshape(B, 3 + T)
                seq_lens = torch.tensor([10], device=self.device, dtype=torch.int32)
                ssm_ref, ssm_fused = ssm_seed.clone(), ssm_seed.clone()
                _, _, ref_y = self._run_reference_unfused(
                    q=q, k=k, v=v, z=z, a=a, b=b, a_log=a_log, dt_bias=dt_bias,
                    ssm_states=ssm_ref, block_map=block_map, sequence_lengths=seq_lens,
                    norm_weight=norm_w, seq_size_per_block=sbp, is_sigmoid=True, output_ue8m0=False,
                )
                _, _, fy = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q, k, v, z, a, b, a_log, dt_bias, ssm_fused, block_map, seq_lens,
                    norm_w, sbp, 0.0, 1e-6, True, False, True, False, True,
                )
                self.assertGreaterEqual(_cos_sim(fy, ref_y), 0.9999)
                self.assertGreaterEqual(_cos_sim(ssm_fused, ssm_ref), 0.9999)


if __name__ == "__main__":
    unittest.main()
