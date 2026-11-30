import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    quant_weight_ue8m0_packed,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNet,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_norm import Qwen4PrefillGatedNorm
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated
from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
from rtp_llm.models_py.utils.typed_storage_view import LinearCacheConverter
from rtp_llm.ops import DataType, LinearAttentionConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import rtp_llm_ops
from rtp_llm.utils.model_weight import W


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32).reshape(-1)
    bf = b.to(torch.float32).reshape(-1)
    if torch.all(af == 0) and torch.all(bf == 0):
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _bench_cuda_us(
    fn,
    warmup: int = 10,
    iters: int = 50,
    use_graph: bool = True,
    unroll_in_graph: int = 16,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if use_graph:
        warmup_stream = torch.cuda.Stream()
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(warmup_stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(unroll_in_graph):
                fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        us = start.elapsed_time(end) * 1000.0 / (iters * unroll_in_graph)
        g.reset()
        return us
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None,
    "NVIDIA CUDA is required",
)
class GdnFusedRecurrentNormQuantTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1707)
        torch.cuda.manual_seed(1707)
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)
        props = torch.cuda.get_device_properties(self.device)
        self.cc = (props.major, props.minor)
        print(
            f"[R15-K3 ENV] device={props.name}, cc={props.major}.{props.minor}, "
            f"SMs={props.multi_processor_count}"
        )

    def tearDown(self) -> None:
        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)

    def _run_reference_unfused(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        block_map: torch.Tensor,
        sequence_lengths: torch.Tensor,
        norm_weight: torch.Tensor,
        seq_size_per_block: int,
        is_sigmoid: bool,
        output_ue8m0: bool,
        use_qk_l2norm: bool = True,
        norm_eps: float = 1e-6,
    ):
        batch, seq, _, dim = q.shape
        hv = v.shape[2]
        y_rec, _ = fused_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=None,
            beta=None,
            scale=None,
            initial_state=ssm_states,
            inplace_final_state=True,
            block_map=block_map,
            seq_size_per_block=seq_size_per_block,
            sequence_lengths=sequence_lengths,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            A_log=a_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            defer_state_commit=False,
        )
        norm = RmsNormGated(
            norm_weight,
            group_size=dim,
            eps=norm_eps,
            activation="sigmoid" if is_sigmoid else "silu",
        )
        y_norm = norm(y_rec.reshape(batch * seq, hv * dim), z)
        if not output_ue8m0:
            return None, None, y_norm
        y_fp8, y_scales = sgl_per_token_group_quant_fp8(
            y_norm,
            group_size=dim,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        return y_fp8, y_scales, y_norm

    def test_parity_across_dtypes_shapes_activations_and_ue8m0(self) -> None:
        configs = [
            # (B, T, H, HV, ssm_dtype, val_dtype, act_sig, shared_w, w_dtype, out_ue8m0)
            (
                1,
                1,
                4,
                16,
                torch.float32,
                torch.bfloat16,
                False,
                True,
                torch.bfloat16,
                False,
            ),
            (
                4,
                1,
                4,
                16,
                torch.bfloat16,
                torch.bfloat16,
                True,
                True,
                torch.float32,
                False,
            ),
            (
                8,
                1,
                4,
                16,
                torch.float16,
                torch.float16,
                False,
                False,
                torch.float16,
                False,
            ),
            (
                4,
                4,
                4,
                16,
                torch.float32,
                torch.bfloat16,
                True,
                False,
                torch.bfloat16,
                False,
            ),
            (
                16,
                1,
                4,
                16,
                torch.float32,
                torch.bfloat16,
                True,
                True,
                torch.bfloat16,
                True,
            ),
            (
                4,
                4,
                4,
                16,
                torch.bfloat16,
                torch.bfloat16,
                False,
                True,
                torch.float32,
                True,
            ),
            (
                32,
                1,
                2,
                6,
                torch.float32,
                torch.bfloat16,
                True,
                False,
                torch.bfloat16,
                True,
            ),
            (
                2,
                8,
                2,
                8,
                torch.float16,
                torch.bfloat16,
                False,
                True,
                torch.bfloat16,
                True,
            ),
        ]
        dim = 128
        seq_size_per_block = 64

        for idx, (
            B,
            T,
            H,
            HV,
            ssm_dtype,
            val_dtype,
            is_sigmoid,
            shared_w,
            w_dtype,
            output_ue8m0,
        ) in enumerate(configs):
            with self.subTest(
                idx=idx, B=B, T=T, HV=HV, ssm_dtype=ssm_dtype, output_ue8m0=output_ue8m0
            ):
                torch.manual_seed(200 + idx)
                M = B * T
                cols_per_row = 3 + T
                total_blocks = 1 + B * cols_per_row
                q = (
                    torch.randn(B, T, H, dim, device=self.device, dtype=val_dtype)
                    * 0.25
                )
                k = (
                    torch.randn(B, T, H, dim, device=self.device, dtype=val_dtype)
                    * 0.25
                )
                v = (
                    torch.randn(B, T, HV, dim, device=self.device, dtype=val_dtype)
                    * 0.25
                )
                z = torch.randn(M, HV * dim, device=self.device, dtype=val_dtype) * 0.5
                a = torch.randn(B, T, HV, device=self.device, dtype=val_dtype) * 0.2
                b = torch.randn(B, T, HV, device=self.device, dtype=val_dtype) * 0.2
                a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
                dt_bias = torch.randn(HV, device=self.device, dtype=val_dtype) * 0.2
                w_len = dim if shared_w else HV * dim
                norm_w = (
                    torch.randn(w_len, device=self.device, dtype=w_dtype) * 0.5 + 1.0
                )

                ssm_seed = (
                    torch.randn(
                        total_blocks, HV, dim, dim, device=self.device, dtype=ssm_dtype
                    )
                    * 0.1
                )
                ssm_seed[0].zero_()
                block_map = torch.arange(
                    1, 1 + B * cols_per_row, device=self.device, dtype=torch.int32
                ).reshape(B, cols_per_row)
                seq_lens = torch.randint(
                    1, 140, (B,), device=self.device, dtype=torch.int32
                )

                ssm_ref = ssm_seed.clone()
                ssm_fused = ssm_seed.clone()

                ref_q, ref_s, ref_y = self._run_reference_unfused(
                    q=q,
                    k=k,
                    v=v,
                    z=z,
                    a=a,
                    b=b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    ssm_states=ssm_ref,
                    block_map=block_map,
                    sequence_lengths=seq_lens,
                    norm_weight=norm_w,
                    seq_size_per_block=seq_size_per_block,
                    is_sigmoid=is_sigmoid,
                    output_ue8m0=output_ue8m0,
                )

                fused_q, fused_s, fused_y = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    ssm_fused,
                    block_map,
                    seq_lens,
                    norm_w,
                    seq_size_per_block,
                    0.0,
                    1e-6,
                    is_sigmoid,
                    output_ue8m0,
                    True,
                    False,
                )

                state_cos = _cos_sim(ssm_fused, ssm_ref)
                state_max_err = float(
                    (ssm_fused.float() - ssm_ref.float()).abs().max().item()
                )
                self.assertGreaterEqual(state_cos, 0.9999, f"state_cos={state_cos}")
                self.assertLess(state_max_err, 5e-2, f"state_max_err={state_max_err}")

                if not output_ue8m0:
                    self.assertIsNone(fused_q)
                    self.assertIsNone(fused_s)
                    self.assertIsNotNone(fused_y)
                    y_cos = _cos_sim(fused_y, ref_y)
                    y_max_err = float(
                        (fused_y.float() - ref_y.float()).abs().max().item()
                    )
                    self.assertGreaterEqual(y_cos, 0.9999, f"y_cos={y_cos}")
                    self.assertLess(y_max_err, 5e-2, f"y_max_err={y_max_err}")
                else:
                    self.assertIsNotNone(fused_q)
                    self.assertIsNotNone(fused_s)
                    self.assertIsNone(fused_y)
                    # Check per-head UE8M0 bytes (+/-1 exponent shifts possible between FP32 and BF16).
                    shifts = torch.tensor(
                        [0, 8, 16, 24], device=self.device, dtype=torch.int64
                    )
                    fused_u8 = (
                        (fused_s[:M].to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF
                    ).reshape(M, -1)
                    ref_u8 = (
                        (ref_s[:M].to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF
                    ).reshape(M, -1)
                    if HV % 4 != 0:
                        self.assertTrue(torch.all(fused_u8[:, HV:] == 0))
                    scale_match = float(
                        (fused_u8[:, :HV] == ref_u8[:, :HV]).float().mean().item()
                    )
                    within_1_exp = float(
                        ((fused_u8[:, :HV] - ref_u8[:, :HV]).abs() <= 1)
                        .float()
                        .mean()
                        .item()
                    )
                    self.assertGreaterEqual(
                        scale_match, 0.95, f"scale_match={scale_match}"
                    )
                    self.assertGreaterEqual(
                        within_1_exp, 0.999, f"within_1_exp={within_1_exp}"
                    )
                    # Verify dequantized FP8 matches reference RMSNorm+gate output closely.
                    deq_fused = fused_q.float().view(M, HV, dim) * torch.pow(
                        2.0, (fused_u8[:, :HV].float() - 127.0).unsqueeze(-1)
                    )
                    self.assertGreaterEqual(
                        _cos_sim(deq_fused.reshape(M, HV * dim), ref_y), 0.999
                    )
                    if (
                        has_deep_gemm()
                        and is_deep_gemm_e8m0_used()
                        and (HV * dim) % 128 == 0
                    ):
                        dg_n = 256
                        w_fp8, w_s = quant_weight_ue8m0_packed(
                            torch.randn(
                                dg_n, HV * dim, device=self.device, dtype=torch.bfloat16
                            )
                            * 0.02
                        )
                        out_ref = torch.empty(
                            (M, dg_n), device=self.device, dtype=torch.bfloat16
                        )
                        out_fused = torch.empty(
                            (M, dg_n), device=self.device, dtype=torch.bfloat16
                        )
                        fp8_gemm_nt(
                            (ref_q, ref_s),
                            (w_fp8, w_s),
                            out_ref,
                            disable_ue8m0_cast=False,
                        )
                        fp8_gemm_nt(
                            (fused_q, fused_s),
                            (w_fp8, w_s),
                            out_fused,
                            disable_ue8m0_cast=False,
                        )
                        gemm_cos = _cos_sim(out_fused, out_ref)
                        self.assertGreaterEqual(
                            gemm_cos, 0.9995, f"gemm_cos={gemm_cos}"
                        )

    def test_padding_dummy_blocks_seq1_and_narrow_block_map(self) -> None:
        B, T, H, HV, dim = 4, 2, 2, 8, 128
        seq_size_per_block = 128
        block_map_full = torch.tensor(
            [
                [0, 1, 2],  # seq_len = 0 -> padding row
                [
                    0,
                    2,
                    3,
                ],  # seq_len = 1 -> dummy block_id == 0 at load_off=0 -> dummy row
                [3, 4, 5],  # seq_len = 1 -> valid no init state
                [
                    5,
                    6,
                    7,
                ],  # seq_len = 129 -> load_off=0 (blk 5), write_off=1..2 (blk 6, 7)
            ],
            device=self.device,
            dtype=torch.int32,
        )
        # Verify narrow 1-column graph view reads across full row stride!
        narrow_block_map = block_map_full[:, :1]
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

        ssm_seed = (
            torch.randn(10, HV, dim, dim, device=self.device, dtype=torch.float32) * 0.1
        )
        ssm_seed[0].zero_()
        ssm_ref = ssm_seed.clone()
        ssm_fused = ssm_seed.clone()

        _, _, ref_y = self._run_reference_unfused(
            q=q,
            k=k,
            v=v,
            z=z,
            a=a,
            b=b,
            a_log=a_log,
            dt_bias=dt_bias,
            ssm_states=ssm_ref,
            block_map=narrow_block_map,
            sequence_lengths=seq_lens,
            norm_weight=norm_w,
            seq_size_per_block=seq_size_per_block,
            is_sigmoid=True,
            output_ue8m0=False,
        )
        fused_q, fused_s, fused_y = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
            q,
            k,
            v,
            z,
            a,
            b,
            a_log,
            dt_bias,
            ssm_fused,
            narrow_block_map,
            seq_lens,
            norm_w,
            seq_size_per_block,
            0.0,
            1e-6,
            True,
            False,
            True,
            False,
        )
        self.assertIsNone(fused_q)
        self.assertIsNone(fused_s)
        # Rows 0..3 (batch 0 & 1) must be exact zero and block 0/1/2 untouched.
        self.assertTrue(torch.all(fused_y[:4] == 0))
        self.assertTrue(torch.equal(ssm_fused[0], ssm_seed[0]))
        self.assertTrue(torch.equal(ssm_fused[1], ssm_seed[1]))
        self.assertTrue(torch.equal(ssm_fused[2], ssm_seed[2]))
        self.assertGreaterEqual(_cos_sim(fused_y, ref_y), 0.9999)
        self.assertGreaterEqual(_cos_sim(ssm_fused, ssm_ref), 0.9999)

        # Also check output_ue8m0=True zeros padding rows identically.
        ssm_u8 = ssm_seed.clone()
        fq, fs, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
            q,
            k,
            v,
            z,
            a,
            b,
            a_log,
            dt_bias,
            ssm_u8,
            narrow_block_map,
            seq_lens,
            norm_w,
            seq_size_per_block,
            0.0,
            1e-6,
            True,
            True,
            True,
            False,
        )
        self.assertTrue(torch.all(fq[:4].view(torch.uint8) == 0))
        self.assertGreaterEqual(_cos_sim(ssm_u8, ssm_ref), 0.9999)

    def test_deferred_state_commit_matches_eager_and_commit_active(self) -> None:
        batch, T, H, HV, dim = 4, 5, 4, 16, 128
        sbp = 64
        seq_list = [62, 64, 127, 129]
        accept_list = [1, 2, 5, 3]
        num_blocks = 1 + batch * (4 + T)

        q = (
            torch.randn(batch, T, H, dim, device=self.device, dtype=torch.bfloat16)
            * 0.25
        )
        k = (
            torch.randn(batch, T, H, dim, device=self.device, dtype=torch.bfloat16)
            * 0.25
        )
        v = (
            torch.randn(batch, T, HV, dim, device=self.device, dtype=torch.bfloat16)
            * 0.25
        )
        z = (
            torch.randn(batch * T, HV * dim, device=self.device, dtype=torch.bfloat16)
            * 0.4
        )
        a = torch.randn(batch, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(batch, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.4
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0

        ssm_seed = (
            torch.randn(
                num_blocks, HV, dim, dim, device=self.device, dtype=torch.float32
            )
            * 0.1
        )
        ssm_seed[0].zero_()
        conv_dummy = torch.zeros(
            num_blocks, 3, (H * 2 + HV) * dim, device=self.device, dtype=torch.bfloat16
        )

        block_map_spec = torch.zeros(
            batch, 3 + T, dtype=torch.int32, device=self.device
        )
        next_blk = 1
        for row, sl in enumerate(seq_list):
            cols = (sl - 1) // sbp + T + 1
            block_map_spec[row, :cols] = torch.arange(
                next_blk, next_blk + cols, dtype=torch.int32, device=self.device
            )
            next_blk += cols

        seq_t = torch.tensor(seq_list, dtype=torch.int32, device=self.device)
        accept_t = torch.tensor(accept_list, dtype=torch.int32, device=self.device)

        ssm_def = ssm_seed.clone()
        handle, _, stash_k, stash_v, stash_g, stash_beta = (
            torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                -1,
                ssm_def,
                conv_dummy,
                torch.bfloat16,
                H,
                HV,
                dim,
                dim,
                (H * 2 + HV) * dim,
                3,
                batch,
                T,
            )
        )
        try:
            _, _, y_def = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                ssm_def,
                block_map_spec,
                seq_t,
                norm_w,
                sbp,
                0.0,
                1e-6,
                True,
                False,
                True,
                True,
                stash_k,
                stash_v,
                stash_g,
                stash_beta,
            )
            # Deferred verify must NOT mutate ssm_states before commit_active!
            self.assertTrue(torch.equal(ssm_def, ssm_seed))

            committed = torch.ops.rtp_gdn_deferred.commit_active(
                accept_t, seq_t, block_map_spec, sbp, 1, True
            )
            self.assertEqual(committed, 1)

            # Verify both speculative output y_def (against eager verify) and committed state!
            ssm_eager = ssm_seed.clone()
            _, _, y_eager = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                ssm_eager,
                block_map_spec,
                seq_t,
                norm_w,
                sbp,
                0.0,
                1e-6,
                True,
                False,
                True,
                False,
            )
            self.assertLess(
                float((y_def.float() - y_eager.float()).abs().max().item()), 1e-2
            )

            for row, (sl, acc) in enumerate(zip(seq_list, accept_list)):
                ssm_row = ssm_seed.clone()
                rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q[row : row + 1, :acc],
                    k[row : row + 1, :acc],
                    v[row : row + 1, :acc],
                    z.view(batch, T, -1)[row : row + 1, :acc].reshape(acc, -1),
                    a[row : row + 1, :acc],
                    b[row : row + 1, :acc],
                    a_log,
                    dt_bias,
                    ssm_row,
                    block_map_spec[row : row + 1],
                    seq_t[row : row + 1],
                    norm_w,
                    sbp,
                    0.0,
                    1e-6,
                    True,
                    False,
                    True,
                    False,
                )
                base_off = (sl - 1) // sbp
                for step in range(acc):
                    bid = int(block_map_spec[row, base_off + step].item())
                    is_last = step == acc - 1
                    is_cp = ((sl + step) % sbp) == 0
                    if is_last or is_cp:
                        self.assertGreaterEqual(
                            _cos_sim(ssm_def[bid], ssm_row[bid]), 0.9999
                        )
        finally:
            torch.ops.rtp_gdn_deferred.unregister_layer(int(handle))

    def test_cuda_graph_capture_and_live_replay(self) -> None:
        B, T, H, HV, dim = 4, 1, 4, 16, 128
        sbp = 64
        q = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.25
        k = torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16) * 0.25
        v = torch.randn(B, T, HV, dim, device=self.device, dtype=torch.bfloat16) * 0.25
        z = torch.randn(B * T, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.5
        a = torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0
        ssm_seed = (
            torch.randn(16, HV, dim, dim, device=self.device, dtype=torch.float32) * 0.1
        )
        ssm_seed[0].zero_()
        ssm_graph = ssm_seed.clone()
        block_map = torch.arange(
            1, 1 + B * 2, device=self.device, dtype=torch.int32
        ).reshape(B, 2)
        seq_lens = torch.tensor([5, 10, 15, 20], device=self.device, dtype=torch.int32)

        for _ in range(3):
            ssm_tmp = ssm_seed.clone()
            rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                ssm_tmp,
                block_map,
                seq_lens,
                norm_w,
                sbp,
                0.0,
                1e-6,
                True,
                True,
            )

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gq, gs, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                ssm_graph,
                block_map,
                seq_lens,
                norm_w,
                sbp,
                0.0,
                1e-6,
                True,
                True,
            )

        for step in range(3):
            q.normal_(0, 0.2 * (step + 1))
            k.normal_(0, 0.2 * (step + 1))
            v.normal_(0, 0.2 * (step + 1))
            z.normal_(0, 0.4 * (step + 1))
            norm_w.normal_(1.0, 0.2)
            ssm_graph.copy_(ssm_seed)
            ssm_eager = ssm_seed.clone()
            eq, es, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                ssm_eager,
                block_map,
                seq_lens,
                norm_w,
                sbp,
                0.0,
                1e-6,
                True,
                True,
            )
            g.replay()
            self.assertTrue(torch.equal(gq.view(torch.uint8), eq.view(torch.uint8)))
            self.assertTrue(torch.equal(gs, es))
            self.assertTrue(torch.equal(ssm_graph, ssm_eager))
        g.reset()

    def _build_qwen3_next_gdn_fixture(
        self,
        *,
        use_fp8: bool = True,
        wrap_qwen4_norm: bool = False,
        deferred: bool = False,
        H: int = 4,
        HV: int = 16,
        hidden: int = 512,
        batch: int = 4,
        seq: int = 1,
        seed: int = 99,
    ):
        torch.manual_seed(seed)
        dim = 128
        conv_width = 4
        qkv_dim = H * dim * 2 + HV * dim
        z_dim = HV * dim
        qkvz_dim = qkv_dim + z_dim
        ba_dim = HV * 2

        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads = H
        cfg.linear_num_value_heads = HV
        cfg.linear_key_head_dim = dim
        cfg.linear_value_head_dim = dim
        cfg.linear_conv_kernel_dim = conv_width
        cfg.ssm_state_dtype = DataType.TYPE_FP32
        cfg.conv_state_dtype = DataType.TYPE_BF16

        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0

        dev = self.device
        out_w_bf16 = torch.randn(hidden, z_dim, device=dev, dtype=torch.bfloat16) * 0.02
        weights = {
            W.linear_attn_conv1d_w: torch.randn(
                qkv_dim, 1, conv_width, dtype=torch.bfloat16, device=dev
            )
            * 0.1,
            W.linear_attn_dt_b: torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.2,
            W.linear_attn_alog: torch.randn(HV, dtype=torch.float32, device=dev) * 0.3,
            W.linear_attn_norm_w: torch.randn(dim, dtype=torch.bfloat16, device=dev)
            * 0.5
            + 1.0,
            W.linear_attn_qkvz_w: torch.randn(
                hidden, qkvz_dim, dtype=torch.bfloat16, device=dev
            )
            * 0.02,
            W.linear_attn_qkvz_s: None,
            W.linear_attn_ba_w: torch.randn(
                hidden, ba_dim, dtype=torch.bfloat16, device=dev
            )
            * 0.02,
            W.linear_attn_out_w: out_w_bf16.t().contiguous(),
            W.linear_attn_out_s: None,
        }
        qcfg = None
        if use_fp8 and has_deep_gemm() and is_deep_gemm_e8m0_used():
            w_fp8, w_s = quant_weight_ue8m0_packed(out_w_bf16)
            weights[W.linear_attn_out_w] = w_fp8
            weights[W.linear_attn_out_s] = w_s
            qcfg = Fp8BlockWiseQuantConfig(is_quanted=True)

        mod = Qwen3NextGatedDeltaNet(
            cfg,
            par,
            weights,
            layernorm_eps=1e-6,
            quant_config=qcfg,
            norm_activation="sigmoid",
            max_verify_batch_size=8 if deferred else 0,
            max_verify_tokens=8 if deferred else 0,
        ).to(dev)
        if wrap_qwen4_norm:
            mod.norm = Qwen4PrefillGatedNorm(mod.norm, role="DECODE")
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

        converter = LinearCacheConverter(
            local_num_v_heads=HV,
            head_v_dim=dim,
            head_k_dim=dim,
            ssm_state_dtype=torch.float32,
            linear_conv_kernel_dim=conv_width,
            qkv_size=qkv_dim,
            conv_state_dtype=torch.bfloat16,
        )
        sbp = 64
        block_elems = converter.block_size_bytes // torch.bfloat16.itemsize
        num_blocks = 1 + batch * (4 + seq)
        kv_seed = torch.zeros(num_blocks, block_elems, dtype=torch.bfloat16, device=dev)
        mod.decode_gdn._get_ssm_states(kv_seed.reshape(num_blocks, -1))[1:].normal_(
            0, 0.05
        )
        mod.decode_gdn._get_conv_states(kv_seed.reshape(num_blocks, -1))[1:].normal_(
            0, 0.05
        )

        block_map = torch.arange(
            1, 1 + batch * (3 + seq), dtype=torch.int32, device=dev
        ).reshape(batch, 3 + seq)
        seq_lens = torch.randint(5, 130, (batch,), dtype=torch.int32, device=dev)
        attn_inputs = SimpleNamespace(
            is_cuda_graph=False,
            is_prefill=False,
            is_target_verify=(seq > 1),
            kv_cache_kernel_block_id_device=block_map,
            sequence_lengths_plus_1_device=seq_lens,
            prefix_lengths=(
                (seq_lens.cpu() - 1) if seq > 1 else torch.empty(0, dtype=torch.int32)
            ),
        )
        attn_meta = Qwen3NextMetadata(is_target_verify=(seq > 1))
        hidden_in = (
            torch.randn(batch * seq, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        )
        return mod, kv_seed, block_map, seq_lens, sbp, attn_inputs, attn_meta, hidden_in

    def test_qwen3_next_gdn_e2e_bf16_ue8m0_qwen4_and_deferred(self) -> None:
        for name, use_fp8, wrap_qwen4, deferred, batch, hv, seq in (
            ("bf16_decode", False, False, False, 4, 16, 1),
            ("ue8m0_decode", True, False, False, 4, 16, 1),
            ("qwen4_norm_decode", True, True, False, 4, 16, 1),
            ("ue8m0_deferred_verify", True, False, True, 8, 32, 4),
        ):
            if use_fp8 and not (has_deep_gemm() and is_deep_gemm_e8m0_used()):
                continue
            with self.subTest(case=name):
                (
                    mod,
                    kv_seed,
                    block_map,
                    seq_lens,
                    sbp,
                    attn_inputs,
                    attn_meta,
                    hidden_in,
                ) = self._build_qwen3_next_gdn_fixture(
                    use_fp8=use_fp8,
                    wrap_qwen4_norm=wrap_qwen4,
                    deferred=deferred,
                    HV=hv,
                    batch=batch,
                    seq=seq,
                )
                kv_fused = kv_seed.clone()
                kv_ref = kv_seed.clone()
                orig_op = rtp_llm_ops.gdn_fused_recurrent_norm_quant
                call_count = 0

                def counted_op(*a, **kw):
                    nonlocal call_count
                    call_count += 1
                    return orig_op(*a, **kw)

                with torch.inference_mode():
                    with patch(
                        "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                        return_value=counted_op,
                    ):
                        out_fused = mod(
                            hidden_in,
                            None,
                            SimpleNamespace(kv_cache_base=kv_fused, seq_size_per_block=sbp),
                            attn_inputs,
                            attn_meta,
                        )
                    self.assertEqual(call_count, 1)
                    if deferred:
                        # Clear deferred registry before reference run with disabled fast path
                        torch.ops.rtp_gdn_deferred.commit_active(
                            torch.full((batch,), 2, dtype=torch.int32, device=self.device),
                            seq_lens,
                            block_map,
                            sbp,
                            1,
                            True,
                        )
                        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)
                        mod.decode_gdn._deferred_handle = -1
                        mod.decode_gdn._deferred_stash = None

                    with patch(
                        "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                        return_value=None,
                    ):
                        out_ref = mod(
                            hidden_in,
                            None,
                            SimpleNamespace(
                                kv_cache_base=kv_ref, seq_size_per_block=sbp
                            ),
                            attn_inputs,
                            attn_meta,
                        )
                        if deferred:
                            torch.ops.rtp_gdn_deferred.commit_active(
                                torch.full(
                                    (batch,), 2, dtype=torch.int32, device=self.device
                                ),
                                seq_lens,
                                block_map,
                                sbp,
                                1,
                                True,
                            )

                self.assertGreaterEqual(_cos_sim(out_fused, out_ref), 0.9995)
                ssm_f = mod.decode_gdn._get_ssm_states(
                    kv_fused.reshape(kv_fused.shape[0], -1)
                )
                ssm_r = mod.decode_gdn._get_ssm_states(
                    kv_ref.reshape(kv_ref.shape[0], -1)
                )
                self.assertGreaterEqual(_cos_sim(ssm_f, ssm_r), 0.9998)

        # Verify low-BS verify (T=4, BS=2) and oversized T=1 (BS=16, HV=32 -> 512 > 384) fall back to Triton cleanly.
        if has_deep_gemm() and is_deep_gemm_e8m0_used():
            orig_op = rtp_llm_ops.gdn_fused_recurrent_norm_quant
            for fb_batch, fb_hv, fb_seq in ((2, 16, 4), (16, 32, 1)):
                with self.subTest(fallback_shape=(fb_batch, fb_hv, fb_seq)):
                    fb_calls = 0

                    def fb_counted_op(*a, **kw):
                        nonlocal fb_calls
                        fb_calls += 1
                        return orig_op(*a, **kw)

                    mod, kv_seed, _, _, sbp, ai, am, hin = self._build_qwen3_next_gdn_fixture(
                        use_fp8=True,
                        deferred=(fb_seq > 1),
                        HV=fb_hv,
                        batch=fb_batch,
                        seq=fb_seq,
                    )
                    with torch.inference_mode():
                        with patch(
                            "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                            return_value=fb_counted_op,
                        ):
                            out_fb = mod(
                                hin,
                                None,
                                SimpleNamespace(
                                    kv_cache_base=kv_seed.clone(), seq_size_per_block=sbp
                                ),
                                ai,
                                am,
                            )
                        if fb_seq > 1:
                            torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)
                    self.assertEqual(fb_calls, 0)
                    self.assertEqual(out_fb.shape, hin.shape)

    def test_qwen3_next_gdn_hooks_and_overrides_fallback(self) -> None:
        use_fp8 = has_deep_gemm() and is_deep_gemm_e8m0_used()
        mod, kv_seed, _, _, sbp, attn_inputs, attn_meta, hidden_in = (
            self._build_qwen3_next_gdn_fixture(use_fp8=use_fp8, seq=1)
        )

        def fail_op(*a, **kw):
            self.fail("fused GDN op must be bypassed under hooks/overrides")

        # 1. norm forward hook must bypass fused GDN op (even if forward_project skips norm.__call__)
        calls = []
        h = mod.norm.register_forward_hook(lambda *args: calls.append("norm_hook"))
        try:
            with patch(
                "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                return_value=fail_op,
            ):
                out_norm_hook = mod(
                    hidden_in,
                    None,
                    SimpleNamespace(
                        kv_cache_base=kv_seed.clone(), seq_size_per_block=sbp
                    ),
                    attn_inputs,
                    attn_meta,
                )
            self.assertEqual(out_norm_hook.shape, hidden_in.shape)
        finally:
            h.remove()

        # 2. out_proj hook:
        #    - BF16 out_proj still executes out_proj.__call__ in Python even on the fused path.
        #    - FP8 out_proj bypasses the fused UE8M0 shortcut so out_proj hooks/overrides are honored.
        mod_bf16, kv_bf16, _, _, sbp_bf16, ai_bf16, am_bf16, hid_bf16 = (
            self._build_qwen3_next_gdn_fixture(use_fp8=False, seq=1)
        )
        calls.clear()
        h = mod_bf16.out_proj.register_forward_hook(
            lambda *args: calls.append("proj_hook")
        )
        try:
            mod_bf16(
                hid_bf16,
                None,
                SimpleNamespace(
                    kv_cache_base=kv_bf16.clone(), seq_size_per_block=sbp_bf16
                ),
                ai_bf16,
                am_bf16,
            )
            self.assertEqual(calls, ["proj_hook"])
        finally:
            h.remove()

        if use_fp8:
            h = mod.out_proj.register_forward_hook(
                lambda *args: calls.append("fp8_proj_hook")
            )
            try:
                with patch(
                    "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                    return_value=fail_op,
                ):
                    mod(
                        hidden_in,
                        None,
                        SimpleNamespace(
                            kv_cache_base=kv_seed.clone(), seq_size_per_block=sbp
                        ),
                        attn_inputs,
                        attn_meta,
                    )
            finally:
                h.remove()

        # 3. instance-level norm.forward & class-level RmsNormGated.forward patches
        calls.clear()
        orig_inst_fwd = mod_bf16.norm.forward
        with patch.object(
            mod_bf16.norm,
            "forward",
            lambda x, g: (calls.append("inst_norm_fwd"), orig_inst_fwd(x, g))[1],
        ):
            with patch(
                "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                return_value=fail_op,
            ):
                mod_bf16(
                    hid_bf16,
                    None,
                    SimpleNamespace(
                        kv_cache_base=kv_bf16.clone(), seq_size_per_block=sbp_bf16
                    ),
                    ai_bf16,
                    am_bf16,
                )
        self.assertEqual(calls, ["inst_norm_fwd"])

        orig_fwd = RmsNormGated.forward
        with patch.object(
            RmsNormGated, "forward", lambda self_, x, g: orig_fwd(self_, x, g)
        ):
            with patch(
                "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                return_value=fail_op,
            ):
                mod(
                    hidden_in,
                    None,
                    SimpleNamespace(
                        kv_cache_base=kv_seed.clone(), seq_size_per_block=sbp
                    ),
                    attn_inputs,
                    attn_meta,
                )

        # 4. global hook bypasses fused GDN op cleanly
        gh = torch.nn.modules.module.register_module_forward_hook(
            lambda m, inp, out: None
        )
        try:
            with patch(
                "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                return_value=fail_op,
            ):
                mod(
                    hidden_in,
                    None,
                    SimpleNamespace(
                        kv_cache_base=kv_seed.clone(), seq_size_per_block=sbp
                    ),
                    attn_inputs,
                    attn_meta,
                )
        finally:
            gh.remove()

    def test_bench_r15_k3_fused_vs_unfused_bs1_to_16(self) -> None:
        H, HV, dim = 16, 32, 128
        sbp = 64
        out_k = HV * dim
        out_n = 2560
        has_dg = has_deep_gemm() and is_deep_gemm_e8m0_used()
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        norm = RmsNormGated(norm_w, group_size=dim, eps=1e-6, activation="sigmoid")
        if has_dg:
            w_fp8, w_s = quant_weight_ue8m0_packed(
                torch.randn(out_n, out_k, device=self.device, dtype=torch.bfloat16)
                * 0.02
            )
            proj = CudaFp8DeepGEMMLinear(w_fp8, weight_scales=w_s)
        else:
            proj = None

        print("[R15-K3 BENCH] H=16, HV=32, K=V=128 (out_K=4096, out_N=2560)")
        for T in (1, 4):
            bs_list = (1, 2, 4, 8, 16) if T == 1 else (1, 2, 4, 8)
            for B in bs_list:
                M = B * T
                cols = 2 + T
                total_blocks = 1 + B * cols
                q = (
                    torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                k = (
                    torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                v = (
                    torch.randn(B, T, HV, dim, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                z = (
                    torch.randn(M, out_k, device=self.device, dtype=torch.bfloat16)
                    * 0.4
                )
                a = (
                    torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                b = (
                    torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                ssm = torch.zeros(
                    total_blocks, HV, dim, dim, device=self.device, dtype=torch.float32
                )
                block_map = torch.arange(
                    1, total_blocks, device=self.device, dtype=torch.int32
                ).reshape(B, cols)
                seq_lens = torch.full((B,), 65, device=self.device, dtype=torch.int32)

                if has_dg:

                    def run_unfused():
                        y_rec, _ = fused_recurrent_gated_delta_rule(
                            q=q,
                            k=k,
                            v=v,
                            g=None,
                            beta=None,
                            scale=None,
                            initial_state=ssm,
                            inplace_final_state=True,
                            block_map=block_map,
                            seq_size_per_block=sbp,
                            sequence_lengths=seq_lens,
                            use_qk_l2norm_in_kernel=True,
                            A_log=a_log,
                            a=a,
                            b=b,
                            dt_bias=dt_bias,
                        )
                        return norm.forward_project(y_rec.reshape(M, out_k), z, proj)

                    def run_fused():
                        yq, ys, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                            q,
                            k,
                            v,
                            z,
                            a,
                            b,
                            a_log,
                            dt_bias,
                            ssm,
                            block_map,
                            seq_lens,
                            norm_w,
                            sbp,
                            0.0,
                            1e-6,
                            True,
                            True,
                            True,
                            False,
                        )
                        return proj.forward_quantized(yq, ys)

                    def run_fused_kernel_only():
                        return rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                            q,
                            k,
                            v,
                            z,
                            a,
                            b,
                            a_log,
                            dt_bias,
                            ssm,
                            block_map,
                            seq_lens,
                            norm_w,
                            sbp,
                            0.0,
                            1e-6,
                            True,
                            True,
                            True,
                            False,
                        )

                    def run_unfused_kernel_only():
                        y_rec, _ = fused_recurrent_gated_delta_rule(
                            q=q,
                            k=k,
                            v=v,
                            g=None,
                            beta=None,
                            scale=None,
                            initial_state=ssm,
                            inplace_final_state=True,
                            block_map=block_map,
                            seq_size_per_block=sbp,
                            sequence_lengths=seq_lens,
                            use_qk_l2norm_in_kernel=True,
                            A_log=a_log,
                            a=a,
                            b=b,
                            dt_bias=dt_bias,
                        )
                        y_n = norm(y_rec.reshape(M, out_k), z)
                        return proj.quantize_input(y_n)

                    us_u_k = _bench_cuda_us(run_unfused_kernel_only)
                    us_f_k = _bench_cuda_us(run_fused_kernel_only)
                    us_u_e2e = _bench_cuda_us(run_unfused)
                    us_f_e2e = _bench_cuda_us(run_fused)
                    print(
                        f"[R15-K3 BENCH] T={T} BS={B:2d}: "
                        f"kernel unfused={us_u_k:6.2f}us fused={us_f_k:6.2f}us ({us_u_k / us_f_k:.2f}x) | "
                        f"+o_proj unfused={us_u_e2e:6.2f}us fused={us_f_e2e:6.2f}us ({us_u_e2e / us_f_e2e:.2f}x)"
                    )

    def test_pdl_pairs_equivalence_and_bench(self) -> None:
        # Check DeepGEMM PDL wrapper initialization.
        has_dg = has_deep_gemm() and is_deep_gemm_e8m0_used()
        if not has_dg:
            self.skipTest("DeepGEMM UE8M0 required for PDL producer->DeepGEMM bench")
        import deep_gemm

        if self.cc[0] >= 9 and hasattr(deep_gemm, "get_pdl"):
            self.assertTrue(deep_gemm.get_pdl())

        M, K, N = 8, 4096, 2560
        w_fp8, w_s = quant_weight_ue8m0_packed(
            torch.randn(N, K, device=self.device, dtype=torch.bfloat16) * 0.02
        )
        proj = CudaFp8DeepGEMMLinear(w_fp8, weight_scales=w_s)

        # Pair 1: rms_res_norm_ue8m0_quant -> DeepGEMM
        hs = torch.randn(M, K, device=self.device, dtype=torch.bfloat16)
        res = torch.randn(M, K, device=self.device, dtype=torch.bfloat16)
        nw = torch.randn(K, device=self.device, dtype=torch.bfloat16) + 1.0

        def pair_resnorm():
            yq, ys, _, _ = rtp_llm_ops.rms_res_norm_ue8m0_quant(
                hs, res, nw, 1e-6, False
            )
            return proj.forward_quantized(yq, ys)

        # Pair 2: rms_norm_gated_ue8m0_quant -> DeepGEMM
        gate = torch.randn(M, K, device=self.device, dtype=torch.bfloat16)
        gnw = torch.randn(128, device=self.device, dtype=torch.bfloat16) + 1.0

        def pair_norm_gated():
            yq, ys = rtp_llm_ops.rms_norm_gated_ue8m0_quant(
                hs, gate, gnw, 1e-6, True, True
            )
            return proj.forward_quantized(yq, ys)

        # Pair 3: draft_embed_dual_norm_ue8m0_quant -> DeepGEMM (K = 2 * 2048)
        input_ids = torch.randint(0, 64, (M,), device=self.device, dtype=torch.int32)
        embed_w = torch.randn(64, 2048, device=self.device, dtype=torch.bfloat16)
        hid = torch.randn(M, 2048, device=self.device, dtype=torch.bfloat16)
        ew = torch.randn(2048, device=self.device, dtype=torch.bfloat16) + 1.0
        hw = torch.randn(2048, device=self.device, dtype=torch.bfloat16) + 1.0

        def pair_draft():
            yq, ys = rtp_llm_ops.draft_embed_dual_norm_ue8m0_quant(
                input_ids, embed_w, hid, ew, hw, None, 1e-6, False
            )
            return proj.forward_quantized(yq, ys)

        # Pair 4: fused_silu_mul_per_token_group_quant_fp8_ue8m0 -> DeepGEMM
        gate_up = torch.randn(M, K * 2, device=self.device, dtype=torch.bfloat16)

        def pair_silu():
            yq, ys = rtp_llm_ops.fused_silu_mul_per_token_group_quant_fp8_ue8m0(
                gate_up, 1e-4
            )
            return proj.forward_quantized(yq, ys)

        # Pair 5: gdn_fused_recurrent_norm_quant -> DeepGEMM
        H, HV, dim = 16, 32, 128
        gdn_q = (
            torch.randn(M, 1, H, dim, device=self.device, dtype=torch.bfloat16) * 0.2
        )
        gdn_k = (
            torch.randn(M, 1, H, dim, device=self.device, dtype=torch.bfloat16) * 0.2
        )
        gdn_v = (
            torch.randn(M, 1, HV, dim, device=self.device, dtype=torch.bfloat16) * 0.2
        )
        gdn_z = torch.randn(M, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.3
        gdn_a = torch.randn(M, 1, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        gdn_b = torch.randn(M, 1, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        gdn_alog = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
        gdn_dt = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        gdn_ssm = torch.zeros(
            1 + M * 2, HV, dim, dim, device=self.device, dtype=torch.float32
        )
        gdn_bm = torch.arange(
            1, 1 + M * 2, device=self.device, dtype=torch.int32
        ).reshape(M, 2)
        gdn_sl = torch.full((M,), 65, device=self.device, dtype=torch.int32)

        def pair_gdn():
            yq, ys, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                gdn_q,
                gdn_k,
                gdn_v,
                gdn_z,
                gdn_a,
                gdn_b,
                gdn_alog,
                gdn_dt,
                gdn_ssm,
                gdn_bm,
                gdn_sl,
                gnw,
                64,
                0.0,
                1e-6,
                True,
                True,
                True,
                False,
            )
            return proj.forward_quantized(yq, ys)

        pairs = [
            ("rms_res_norm->DeepGEMM", pair_resnorm),
            ("rms_norm_gated->DeepGEMM", pair_norm_gated),
            ("draft_dual_norm->DeepGEMM", pair_draft),
            ("silu_mul_quant->DeepGEMM", pair_silu),
            ("gdn_fused_norm_quant->DeepGEMM", pair_gdn),
        ]

        res_init = res.clone()
        gdn_ssm_init = gdn_ssm.clone()

        def reset_mutable_state():
            res.copy_(res_init)
            gdn_ssm.copy_(gdn_ssm_init)

        if hasattr(deep_gemm, "set_pdl") and hasattr(deep_gemm, "get_pdl"):
            orig_pdl = deep_gemm.get_pdl()
            try:
                for label, fn in pairs:
                    deep_gemm.set_pdl(False)
                    reset_mutable_state()
                    out_off = fn().clone()
                    deep_gemm.set_pdl(True)
                    reset_mutable_state()
                    out_on = fn().clone()
                    cos = _cos_sim(out_on, out_off)
                    self.assertGreaterEqual(cos, 0.99999, f"{label}: cos={cos}")

                    deep_gemm.set_pdl(False)
                    reset_mutable_state()
                    us_off = _bench_cuda_us(fn)
                    deep_gemm.set_pdl(True)
                    reset_mutable_state()
                    us_on = _bench_cuda_us(fn)
                    print(
                        f"[F2 PDL] {label}: dg_pdl=False {us_off:.2f}us | "
                        f"dg_pdl=True {us_on:.2f}us ({us_off / us_on:.3f}x), cos={cos:.6f}"
                    )
            finally:
                deep_gemm.set_pdl(orig_pdl)


if __name__ == "__main__":
    unittest.main()
