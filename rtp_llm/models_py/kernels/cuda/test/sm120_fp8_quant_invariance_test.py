import itertools
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from rtp_llm.models_py.kernels.cuda.fp8_kernel import fp8_kernel as fp8_kernel_mod
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.ops.compute_ops import (
    per_token_group_quant_fp8,
    per_token_group_quant_fp8_v2,
)


class Sm120Fp8QuantInvarianceTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not is_sm120():
            self.skipTest("requires SM120")

    def test_explicit_v2_across_batch_threshold(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        layouts = (
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (True, True, True),
        )
        for width, group, layout, dtype in itertools.product(
            (1024, 4096),
            (16, 32, 64, 128),
            layouts,
            (torch.float16, torch.bfloat16),
        ):
            values = torch.randn(
                (11, width), generator=generator, device="cuda", dtype=dtype
            )
            values[0].zero_()
            options = dict(
                group_size=group,
                eps=1e-4,
                column_major_scales=layout[0],
                scale_tma_aligned=layout[1],
                scale_ue8m0=layout[2],
            )
            threshold = 4 * 1024 * 1024 // width
            with patch.object(fp8_kernel_mod, "_FP8_QUANT_V2_MIN_ELEMENTS", 0):
                expected_q, expected_s = sgl_per_token_group_quant_fp8(
                    values, **options
                )
                for rows in (1, 17, threshold - 1, threshold, threshold + 1):
                    with self.subTest(
                        width=width, group=group, layout=layout, rows=rows, dtype=dtype
                    ):
                        order = torch.arange(rows, device="cuda") % len(values)
                        x = values[order].contiguous()
                        actual_q, actual_s = sgl_per_token_group_quant_fp8(x, **options)
                        self.assertTrue(
                            torch.equal(
                                actual_q.view(torch.uint8),
                                expected_q.view(torch.uint8)[order],
                            )
                        )
                        self.assertTrue(torch.equal(actual_s, expected_s[order]))

    def test_explicit_v2_graph_replay(self):
        generator = torch.Generator(device="cuda").manual_seed(43)
        values = torch.randn(
            (17, 4096), generator=generator, device="cuda", dtype=torch.bfloat16
        )
        options = dict(group_size=128, column_major_scales=True, eps=1e-4)
        with patch.object(fp8_kernel_mod, "_FP8_QUANT_V2_MIN_ELEMENTS", 0):
            expected_q, expected_s = sgl_per_token_group_quant_fp8(values, **options)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual_q, actual_s = sgl_per_token_group_quant_fp8(values, **options)
        for _ in range(20):
            graph.replay()
            self.assertTrue(
                torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
            )
            self.assertTrue(torch.equal(actual_s, expected_s))

    def test_partial_packed_ue8m0_words_zero_padded(self):
        # group_size=16 with width=80 gives 5 groups/token -> remainder 1 in the
        # final int32 word, leaving 3 padding bytes that must be zeroed.
        x = torch.randn((7, 80), device="cuda", dtype=torch.bfloat16)
        with patch.object(fp8_kernel_mod, "_FP8_QUANT_V2_MIN_ELEMENTS", 0):
            _, first_s = sgl_per_token_group_quant_fp8(
                x,
                group_size=16,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            _, second_s = sgl_per_token_group_quant_fp8(
                x,
                group_size=16,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
        self.assertTrue(torch.equal(first_s, second_s))
        tail_bytes = (
            first_s[:, -1].contiguous().view(torch.uint8).view(x.shape[0], 4)[:, 1:]
        )
        self.assertTrue(torch.equal(tail_bytes, torch.zeros_like(tail_bytes)))

    def test_v1_partial_packed_ue8m0_words_zero_padded(self):
        # Directly exercise the <4M-element v1 kernel with 5 groups/row (group_size=128,
        # width=640) on pre-poisoned scale storage so remainder=1 trailing bytes are tested.
        rows, width, group_size = 4, 640, 128
        num_packed_groups = ((width // group_size) + 3) // 4
        tma_aligned_m = ((rows + 3) // 4) * 4
        x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
        q = torch.empty((rows, width), device="cuda", dtype=torch.float8_e4m3fn)
        s = torch.full(
            (num_packed_groups, tma_aligned_m),
            0x12345678,
            device="cuda",
            dtype=torch.int32,
        ).T[:rows, :]
        finfo = torch.finfo(torch.float8_e4m3fn)
        per_token_group_quant_fp8(
            x,
            q,
            s,
            group_size,
            1e-4,
            finfo.min,
            finfo.max,
            True,
        )
        tail_bytes = s[:, -1].contiguous().view(torch.uint8).view(rows, 4)[:, 1:]
        self.assertTrue(torch.equal(tail_bytes, torch.zeros_like(tail_bytes)))

    def test_v1_rejects_mismatched_output_q_and_fused_silu_matches_reference(self):
        x = torch.randn((4, 1024), device="cuda", dtype=torch.bfloat16)
        half_q = torch.empty((4, 512), device="cuda", dtype=torch.float8_e4m3fn)
        scales = torch.empty((4, 8), device="cuda", dtype=torch.float32)
        with self.assertRaisesRegex(
            RuntimeError, "output_q numel must match input numel"
        ):
            per_token_group_quant_fp8(
                x, half_q, scales, 128, 1e-4, -448.0, 448.0, False
            )

        q_actual, s_actual = sgl_per_token_group_quant_fp8(
            x,
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            fuse_silu_and_mul=True,
        )
        gate, up = x.float().chunk(2, dim=-1)
        ref = torch.nn.functional.silu(gate) * up
        from rtp_llm.models_py.modules.base.cuda.indexer_op import _unpack_ue8m0_scale

        # Check reconstructed scales on group 0 against quantized reference.
        s0 = _unpack_ue8m0_scale(s_actual[:, :1])
        deq0 = q_actual[:, :128].float() * s0
        rel_err = (deq0 - ref[:, :128]).norm() / ref[:, :128].norm().clamp_min(1e-6)
        self.assertLess(float(rel_err), 0.12)

    def test_masked_m_contract_and_device_bounds_clamp(self):
        x = torch.randn((2, 2, 4096), device="cuda", dtype=torch.bfloat16)
        kwargs = dict(
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            fuse_silu_and_mul=True,
        )
        ref_q, ref_s = sgl_per_token_group_quant_fp8(
            x.view(4, 4096).contiguous(), **kwargs
        )
        ref_q = ref_q.view(2, 2, 2048)
        ref_s = ref_s.view(2, 2, 4)

        valid_m = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
        q_valid, s_valid = sgl_per_token_group_quant_fp8(x, masked_m=valid_m, **kwargs)
        self.assertTrue(
            torch.equal(
                q_valid[0, :1].view(torch.uint8), ref_q[0, :1].view(torch.uint8)
            )
        )
        self.assertTrue(torch.equal(s_valid[0, :1], ref_s[0, :1]))
        self.assertTrue(
            torch.equal(q_valid[1].view(torch.uint8), ref_q[1].view(torch.uint8))
        )
        self.assertTrue(torch.equal(s_valid[1], ref_s[1]))

        wrong_dtype_m = torch.tensor([1, 1], device="cuda", dtype=torch.int64)
        with self.assertRaisesRegex(RuntimeError, "contiguous int32"):
            sgl_per_token_group_quant_fp8(x, masked_m=wrong_dtype_m, **kwargs)
        with self.assertRaisesRegex(RuntimeError, "contiguous int32"):
            per_token_group_quant_fp8_v2(
                x,
                q_valid,
                s_valid,
                128,
                1e-4,
                -448.0,
                448.0,
                True,
                True,
                wrong_dtype_m,
                False,
            )

        noncontig_m = torch.tensor([1, 9, 2, 9], device="cuda", dtype=torch.int32)[::2]
        self.assertFalse(noncontig_m.is_contiguous())
        with self.assertRaisesRegex(RuntimeError, "contiguous int32"):
            sgl_per_token_group_quant_fp8(x, masked_m=noncontig_m, **kwargs)
        with self.assertRaisesRegex(RuntimeError, "contiguous int32"):
            per_token_group_quant_fp8_v2(
                x,
                q_valid,
                s_valid,
                128,
                1e-4,
                -448.0,
                448.0,
                True,
                True,
                noncontig_m,
                False,
            )

        # Counts exceeding per-expert capacity (5 > 2) or negative (-3 < 0)
        # must clamp safely without out-of-bounds memory access.
        oob_m = torch.tensor([5, -3], device="cuda", dtype=torch.int32)
        q_oob, s_oob = sgl_per_token_group_quant_fp8(x, masked_m=oob_m, **kwargs)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(q_oob[0].view(torch.uint8), ref_q[0].view(torch.uint8))
        )
        self.assertTrue(torch.equal(s_oob[0], ref_s[0]))

    def test_v1_large_matrix_even_and_odd_half_warp_groups_match_reference(self):
        # [4096, 1024] with group_size=128 launches groups_per_block=16 (8 warps x 2 groups/warp),
        # exercising both low half-warp (lanes 0..15) and high half-warp (lanes 16..31) groups.
        rows, width, group_size = 4096, 1024, 128
        groups_per_row = width // group_size
        num_groups = rows * groups_per_row
        eps = 1e-4
        finfo = torch.finfo(torch.float8_e4m3fn)

        base = torch.linspace(
            -0.5, 0.5, group_size, device="cuda", dtype=torch.float32
        ).repeat(num_groups, 1)
        # Put distinct group peaks across all 16 vector lanes (group_size/16 = 8 elems/lane)
        # and give adjacent even/odd groups distinct magnitudes so half-warp mixups fail loudly.
        group_ids = torch.arange(num_groups, device="cuda")
        peak_lanes = (group_ids * 5 + 3) % 16
        vec_width = group_size // 16
        peak_cols = peak_lanes * vec_width + ((group_ids * 3) % vec_width)
        peak_vals = (
            1.0
            + ((group_ids % 2) * 19.0)
            + ((group_ids * 7) % 17).to(torch.float32) * 0.75
        )
        peak_signs = torch.where((group_ids % 3) == 0, -1.0, 1.0)
        base[group_ids, peak_cols] = peak_vals * peak_signs
        base_2d = base.view(rows, width)

        # Compute expected per-group scale & quantized values using IEEE-rounded float32 math.
        def _ref_quant(tensor: torch.Tensor):
            grouped = tensor.float().view(rows, groups_per_row, group_size)
            absmax = grouped.abs().amax(dim=-1).clamp_min(eps)
            scale = (absmax.double() / finfo.max).float()
            quant = (
                (grouped.double() / scale.double().unsqueeze(-1))
                .float()
                .clamp(finfo.min, finfo.max)
                .to(torch.float8_e4m3fn)
                .view(rows, width)
            )
            return quant, scale

        ref_q, _ = _ref_quant(base_2d)

        for label, inp, min_elements in (
            ("fp32_default_dispatch", base_2d, None),
            ("bf16_forced_v1", base_2d.to(torch.bfloat16), 10**18),
        ):
            with self.subTest(case=label):
                exp_q, exp_s = _ref_quant(inp)
                threshold_ctx = (
                    patch.object(
                        fp8_kernel_mod, "_FP8_QUANT_V2_MIN_ELEMENTS", min_elements
                    )
                    if min_elements is not None
                    else nullcontext()
                )
                with threshold_ctx:
                    act_q, act_s = sgl_per_token_group_quant_fp8(
                        inp,
                        group_size=group_size,
                        eps=eps,
                        column_major_scales=False,
                        scale_tma_aligned=False,
                        scale_ue8m0=False,
                    )
                self.assertEqual(tuple(act_s.shape), (rows, groups_per_row))
                # Verify both even (col%2==0) and odd (col%2==1) half-warp groups match reference scales.
                torch.testing.assert_close(
                    act_s[:, 0::2], exp_s[:, 0::2], rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    act_s[:, 1::2], exp_s[:, 1::2], rtol=1e-5, atol=1e-6
                )
                self.assertTrue(
                    torch.equal(act_q.view(torch.uint8), exp_q.view(torch.uint8))
                )
                if label == "fp32_default_dispatch":
                    self.assertTrue(
                        torch.equal(act_q.view(torch.uint8), ref_q.view(torch.uint8))
                    )

    def test_rejects_overlapping_column_major_and_masked_expert_scales(self):
        # V1 column-major layout must reject overlapping columns (stride(1) < num_rows).
        inp_v1 = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
        out_q_v1 = torch.empty((4, 256), device="cuda", dtype=torch.float8_e4m3fn)
        overlap_s_v1 = torch.empty((8,), device="cuda", dtype=torch.float32).as_strided(
            (4, 2), (1, 2)
        )
        finfo = torch.finfo(torch.float8_e4m3fn)
        with self.assertRaises(RuntimeError):
            per_token_group_quant_fp8(
                inp_v1,
                out_q_v1,
                overlap_s_v1,
                128,
                1e-4,
                finfo.min,
                finfo.max,
                False,
            )

        # V2 masked layout must reject overlapping expert planes (e.g. expanded stride(0) == 0).
        inp_v2 = torch.randn((2, 4, 1024), device="cuda", dtype=torch.bfloat16)
        out_q_v2 = torch.empty((2, 4, 512), device="cuda", dtype=torch.float8_e4m3fn)
        masked_m = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
        base_s = torch.empty((1, 1, 4), device="cuda", dtype=torch.int32).transpose(
            1, 2
        )
        overlap_s_v2 = base_s.expand(2, 4, 1)
        with self.assertRaises(RuntimeError):
            per_token_group_quant_fp8_v2(
                inp_v2,
                out_q_v2,
                overlap_s_v2,
                128,
                1e-4,
                finfo.min,
                finfo.max,
                True,
                True,
                masked_m,
                False,
            )


if __name__ == "__main__":
    unittest.main()
