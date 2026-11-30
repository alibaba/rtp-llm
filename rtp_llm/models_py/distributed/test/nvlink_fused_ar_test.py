# SPDX-License-Identifier: Apache-2.0

import gc
import multiprocessing as mp
import os
import time
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import nvlink_fused_ar
from rtp_llm.test.utils.port_util import PortManager


def _get_rms_res_norm_cls():
    from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm

    return RMSResNorm


def _ref_rms_norm_f32(
    x_sum_f32: torch.Tensor,
    residual_f32: torch.Tensor | None,
    weight_bf16: torch.Tensor,
    eps: float,
    plus_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_f32 = (
        x_sum_f32 + residual_f32 if residual_f32 is not None else x_sum_f32.clone()
    )
    inv_rms = torch.rsqrt(res_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    w_f32 = weight_bf16.float() + (1.0 if plus_one else 0.0)
    norm_bf16 = (res_f32 * inv_rms * w_f32).to(torch.bfloat16)
    return norm_bf16, res_f32.to(torch.bfloat16)


def _dequantize_fp8_1x128(
    y_fp8: torch.Tensor,
    scales: torch.Tensor,
    scale_ue8m0: bool,
) -> torch.Tensor:
    m, k = y_fp8.shape
    ngroups = k // 128
    y_blocks = y_fp8.float().view(m, ngroups, 128)
    if scale_ue8m0:
        cols_contig = scales.contiguous().to(torch.int64)
        g_idx = torch.arange(ngroups, device=scales.device, dtype=torch.int64)
        word_idx = g_idx // 4
        shift = (g_idx % 4) * 8
        exps = (cols_contig[:, word_idx] >> shift.unsqueeze(0)) & 0xFF
        s_inv = torch.pow(2.0, exps.float() - 127.0)
    else:
        s_inv = scales.float()
    return (y_blocks * s_inv.unsqueeze(-1)).reshape(m, k)


def _assert_tma_col_major_scale_layout(
    scales: torch.Tensor, m: int, k: int, scale_ue8m0: bool
) -> None:
    ngroups = k // 128
    aligned_m = ((m + 3) // 4) * 4 if m > 0 else 1
    expected_cols = ((ngroups + 3) // 4) if scale_ue8m0 else ngroups
    expected_dtype = torch.int32 if scale_ue8m0 else torch.float32
    assert (
        scales.dtype == expected_dtype
    ), f"got {scales.dtype}, expected {expected_dtype}"
    assert scales.shape == (
        m,
        expected_cols,
    ), f"got {scales.shape}, expected {(m, expected_cols)}"
    assert scales.stride() == (
        1,
        aligned_m,
    ), f"got stride {scales.stride()}, expected {(1, aligned_m)}"


class _DummyFp8Consumer(torch.nn.Module):
    def __init__(self, supports_fp32: bool, supports_ue8m0: bool, needs_bf16: bool):
        super().__init__()
        self._supports_fp32 = supports_fp32
        self._supports_ue8m0 = supports_ue8m0
        self.needs_quantized_bf16_input = needs_bf16

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return self._supports_fp32

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return self._supports_ue8m0

    def forward_quantized_input(self, *args, **kwargs):
        return None


class _SpBaConsumer(_DummyFp8Consumer):
    def __init__(self, w_ba_local_nk: torch.Tensor):
        super().__init__(True, False, True)
        self._w_ba_local_nk = w_ba_local_nk

    def can_use_replicated_ba_weight(self) -> bool:
        return True

    def get_replicated_ba_weight(self) -> torch.Tensor:
        ws = dist.get_world_size()
        if ws <= 1:
            return self._w_ba_local_nk
        w_full = torch.empty(
            (ws * self._w_ba_local_nk.shape[0], self._w_ba_local_nk.shape[1]),
            dtype=self._w_ba_local_nk.dtype,
            device=self._w_ba_local_nk.device,
        )
        dist.all_gather_into_tensor(w_full, self._w_ba_local_nk)
        return w_full


def _run_prefill_sp_nccl_tests(
    rank: int, world_size: int, hidden_size: int, eps: float, device: torch.device
) -> None:
    RMSResNorm = _get_rms_res_norm_cls()
    # ------------------------------------------------------------------
    # 7) Prefill SP NCCL v2 (Coalesced AG, Scratch Reuse, GDN BA, Fallback)
    # ------------------------------------------------------------------
    nvlink_fused_ar.clear_prefill_sp_nccl_scratch_pool()
    ba_local_dim = 16
    torch.manual_seed(7777)
    w_ba_full = (
        torch.randn((world_size * ba_local_dim, hidden_size), device=device) * 0.05
    ).to(torch.bfloat16)
    w_ba_local = w_ba_full[rank * ba_local_dim : (rank + 1) * ba_local_dim].contiguous()

    pure_consumer = _DummyFp8Consumer(True, False, False)
    ba_consumer = _SpBaConsumer(w_ba_local)

    with mock.patch.object(nvlink_fused_ar, "_prefill_sp_nccl_min_m", return_value=64):
        # Hold outputs across growing/shrinking M to verify zero scratch aliasing.
        retained: list[
            tuple[
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
            ]
        ] = []
        refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for m in (128, 305, 199, 65):
            torch.manual_seed(6000 + m)
            w0 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            w1 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            n0 = RMSResNorm(w0, eps=eps)
            n1 = RMSResNorm(w1, eps=eps)

            torch.manual_seed(6500 + m * 11 + rank)
            x0 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )
            x1 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )

            plan0 = nvlink_fused_ar.probe_prefill_sp_nccl(
                x0, None, n0, pure_consumer, world_size, True
            )
            assert plan0 is not None and plan0["mode"] == "sp_nccl"
            q0, s0, ba0, r0_sharded = nvlink_fused_ar.run_prefill_sp_nccl(
                x0, None, w0, eps, plan0, consumer=pure_consumer
            )
            assert ba0 is None

            plan1 = nvlink_fused_ar.probe_prefill_sp_nccl(
                x1, r0_sharded, n1, ba_consumer, world_size, True
            )
            assert plan1 is not None and plan1["needs_bf16"] is True
            assert plan1["residual_is_sharded"] is True
            q1, s1, ba1, r1_sharded = nvlink_fused_ar.run_prefill_sp_nccl(
                x1, r0_sharded, w1, eps, plan1, consumer=ba_consumer
            )
            assert r1_sharded.data_ptr() == r0_sharded.data_ptr()
            assert ba1 is not None and ba1.shape == (m, ba_local_dim)
            assert ba1.is_contiguous()
            r1_full = nvlink_fused_ar.maybe_materialize_sharded_residual(r1_sharded, m)
            assert r1_full is not None and r1_full.shape == (m, hidden_size)
            retained.append((m, q0, s0, q1, s1, ba1, r1_full))

            ref_x0 = x0.float().clone()
            dist.all_reduce(ref_x0, op=dist.ReduceOp.SUM)
            ref_y0_bf16, ref_r0 = _ref_rms_norm_f32(ref_x0, None, w0, eps, False)
            ref_x1 = x1.float().clone()
            dist.all_reduce(ref_x1, op=dist.ReduceOp.SUM)
            ref_y1_bf16, ref_r1 = _ref_rms_norm_f32(
                ref_x1, ref_r0.float(), w1, eps, False
            )
            ref_ba1 = torch.nn.functional.linear(ref_y1_bf16, w_ba_local)
            refs.append((ref_y0_bf16, ref_y1_bf16, ref_ba1, ref_r1))

        torch.cuda.synchronize()
        for (m, q0, s0, q1, s1, ba1, r1_full), (
            ref_y0_bf16,
            ref_y1_bf16,
            ref_ba1,
            ref_r1,
        ) in zip(retained, refs):
            assert ba1 is not None
            _assert_tma_col_major_scale_layout(s0, m, hidden_size, False)
            _assert_tma_col_major_scale_layout(s1, m, hidden_size, False)
            deq0 = _dequantize_fp8_1x128(q0, s0, False)
            deq1 = _dequantize_fp8_1x128(q1, s1, False)
            torch.testing.assert_close(
                deq0, ref_y0_bf16.float(), rtol=1.5e-1, atol=3e-2
            )
            torch.testing.assert_close(
                deq1, ref_y1_bf16.float(), rtol=1.5e-1, atol=3e-2
            )
            torch.testing.assert_close(r1_full, ref_r1, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(ba1, ref_ba1, rtol=5e-2, atol=1e-1)
            ba_cos = torch.nn.functional.cosine_similarity(
                ba1.float().reshape(1, -1), ref_ba1.float().reshape(1, -1)
            ).item()
            assert ba_cos > 0.9999, f"ba_cos={ba_cos}"

        # Verify coalesced, sequential (_coalescing_manager=None), and RuntimeError fallback parity.
        m_cmp = 199
        w_cmp = torch.ones((hidden_size,), device=device, dtype=torch.bfloat16)
        n_cmp = RMSResNorm(w_cmp, eps=eps)
        torch.manual_seed(7900 + rank)
        x_cmp = (
            torch.randn((m_cmp, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
        )
        plan_cmp = nvlink_fused_ar.probe_prefill_sp_nccl(
            x_cmp, None, n_cmp, ba_consumer, world_size, True
        )
        assert plan_cmp is not None

        q_c1, s_c1, ba_c1, r_c1 = nvlink_fused_ar.run_prefill_sp_nccl(
            x_cmp, None, w_cmp, eps, plan_cmp, consumer=ba_consumer
        )
        with mock.patch.object(dist, "_coalescing_manager", None):
            q_c0, s_c0, ba_c0, r_c0 = nvlink_fused_ar.run_prefill_sp_nccl(
                x_cmp, None, w_cmp, eps, plan_cmp, consumer=ba_consumer
            )

        def _failing_cm(*args, **kwargs):
            raise RuntimeError("mock coalescing failure")

        prev_warned = nvlink_fused_ar._WARNED_SP_NCCL_COALESCE_FALLBACK
        nvlink_fused_ar._WARNED_SP_NCCL_COALESCE_FALLBACK = False
        try:
            with mock.patch.object(dist, "_coalescing_manager", _failing_cm):
                q_fb, s_fb, ba_fb, r_fb = nvlink_fused_ar.run_prefill_sp_nccl(
                    x_cmp, None, w_cmp, eps, plan_cmp, consumer=ba_consumer
                )
        finally:
            nvlink_fused_ar._WARNED_SP_NCCL_COALESCE_FALLBACK = prev_warned

        torch.cuda.synchronize()
        assert torch.equal(q_c1, q_c0) and torch.equal(q_c1, q_fb)
        assert torch.equal(s_c1, s_c0) and torch.equal(s_c1, s_fb)
        assert ba_c1 is not None and ba_c0 is not None and ba_fb is not None
        assert torch.equal(ba_c1, ba_c0) and torch.equal(ba_c1, ba_fb)
        assert torch.equal(r_c1, r_c0) and torch.equal(r_c1, r_fb)

    assert len(nvlink_fused_ar._SP_SCRATCH_POOL) > 0
    nvlink_fused_ar.clear_prefill_sp_nccl_scratch_pool()
    assert len(nvlink_fused_ar._SP_SCRATCH_POOL) == 0
    assert len(nvlink_fused_ar._SP_BASE_WS) == 0
    assert len(nvlink_fused_ar._SP_BA_WS) == 0


def _run_prefill_sp_nccl_padded_tests(
    rank: int, world_size: int, hidden_size: int, eps: float, device: torch.device
) -> None:
    RMSResNorm = _get_rms_res_norm_cls()
    # ------------------------------------------------------------------
    # 8) Prefill SP NCCL Row-Padded Unaligned M Coverage
    # ------------------------------------------------------------------
    nvlink_fused_ar.clear_prefill_sp_nccl_scratch_pool()
    ba_local_dim = 16
    torch.manual_seed(8888)
    w_ba_full = (
        torch.randn((world_size * ba_local_dim, hidden_size), device=device) * 0.05
    ).to(torch.bfloat16)
    w_ba_local = w_ba_full[rank * ba_local_dim : (rank + 1) * ba_local_dim].contiguous()

    pure_consumer = _DummyFp8Consumer(True, False, False)
    ba_consumer = _SpBaConsumer(w_ba_local)

    padded_ms = (1, 2, 3, 5, 7, 17, 63, 65, 127, 129, 3899, 3999, 4000, 8071, 11997)
    retain_ms = {129, 3999, 63, 17, 5, 3, 1}
    retained_outputs: list[
        tuple[
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ] = []

    with mock.patch.object(nvlink_fused_ar, "_prefill_sp_nccl_min_m", return_value=1):
        for m in padded_ms:
            m_pad = nvlink_fused_ar._sp_padded_rows(m, world_size)
            m_s_pad = m_pad // world_size
            m_aligned = ((m + 3) // 4) * 4
            rem = m % world_size
            use_p2p_tail = (
                rem > 0 and m >= world_size and nvlink_fused_ar.nvlink_ar_is_ready()
            )
            expected_sharded_rows = (
                nvlink_fused_ar._sp_p2p_tail_res_rows(m, world_size)
                if use_p2p_tail
                else m_s_pad
            )

            torch.manual_seed(8100 + m)
            w0 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            w1 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            n0 = RMSResNorm(w0, eps=eps)
            n1 = RMSResNorm(w1, eps=eps)

            torch.manual_seed(8500 + m * 13 + rank)
            x0 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )
            x1 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )

            # Reference: Layer 0 (residual=None, pure) -> Layer 1 (full residual, BA)
            ref_x0 = x0.float().clone()
            dist.all_reduce(ref_x0, op=dist.ReduceOp.SUM)
            ref_y0_bf16, ref_r0 = _ref_rms_norm_f32(ref_x0, None, w0, eps, False)

            ref_x1 = x1.float().clone()
            dist.all_reduce(ref_x1, op=dist.ReduceOp.SUM)
            ref_y1_bf16, ref_r1 = _ref_rms_norm_f32(
                ref_x1, ref_r0.float(), w1, eps, False
            )
            ref_ba1 = torch.nn.functional.linear(ref_y1_bf16, w_ba_local)

            # (a) residual=None multi-layer chaining + maybe_materialize_sharded_residual
            plan0 = nvlink_fused_ar.probe_prefill_sp_nccl(
                x0, None, n0, pure_consumer, world_size, True
            )
            assert plan0 is not None and plan0["mode"] == "sp_nccl"
            assert (
                plan0["needs_bf16"] is False and plan0["residual_is_sharded"] is False
            )
            q0, s0, ba0, r0_sharded = nvlink_fused_ar.run_prefill_sp_nccl(
                x0, None, w0, eps, plan0, consumer=pure_consumer
            )
            assert ba0 is None
            assert q0.shape == (m, hidden_size) and q0.is_contiguous()
            assert r0_sharded.shape == (expected_sharded_rows, hidden_size)
            assert r0_sharded.shape[0] != m
            _assert_tma_col_major_scale_layout(s0, m, hidden_size, False)

            plan1 = nvlink_fused_ar.probe_prefill_sp_nccl(
                x1, r0_sharded, n1, ba_consumer, world_size, True
            )
            assert plan1 is not None and plan1["mode"] == "sp_nccl"
            assert plan1["needs_bf16"] is True and plan1["residual_is_sharded"] is True
            q1, s1, ba1, r1_sharded = nvlink_fused_ar.run_prefill_sp_nccl(
                x1, r0_sharded, w1, eps, plan1, consumer=ba_consumer
            )
            assert r1_sharded.data_ptr() == r0_sharded.data_ptr()
            assert q1.shape == (m, hidden_size) and q1.is_contiguous()
            assert ba1 is not None and ba1.shape == (m, ba_local_dim)
            assert ba1.is_contiguous()
            _assert_tma_col_major_scale_layout(s1, m, hidden_size, False)

            r1_full = nvlink_fused_ar.maybe_materialize_sharded_residual(r1_sharded, m)
            torch.cuda.synchronize()
            assert r1_full is not None and r1_full.shape == (m, hidden_size)
            assert r1_full.is_contiguous()

            scratch_ptrs = {
                t.data_ptr() for t in nvlink_fused_ar._SP_SCRATCH_POOL.values()
            }
            assert q0.data_ptr() not in scratch_ptrs
            assert s0.data_ptr() not in scratch_ptrs
            assert q1.data_ptr() not in scratch_ptrs
            assert s1.data_ptr() not in scratch_ptrs
            assert ba1.data_ptr() not in scratch_ptrs
            assert r1_sharded.data_ptr() not in scratch_ptrs
            assert r1_full.data_ptr() not in scratch_ptrs

            res_cos = torch.nn.functional.cosine_similarity(
                r1_full.float().reshape(1, -1), ref_r1.float().reshape(1, -1)
            ).item()
            assert res_cos >= 0.99999, f"M={m} res_cos={res_cos}"
            torch.testing.assert_close(r1_full, ref_r1, rtol=2e-2, atol=2e-2)

            deq0 = _dequantize_fp8_1x128(q0, s0, False)
            deq1 = _dequantize_fp8_1x128(q1, s1, False)
            for tag, deq, ref_bf16 in (
                ("deq0", deq0, ref_y0_bf16),
                ("deq1", deq1, ref_y1_bf16),
            ):
                ref_f32 = ref_bf16.float()
                cos = torch.nn.functional.cosine_similarity(
                    deq.reshape(1, -1), ref_f32.reshape(1, -1)
                ).item()
                rel_l2 = (
                    torch.norm(deq - ref_f32) / (torch.norm(ref_f32) + 1e-6)
                ).item()
                assert cos > 0.999, f"M={m} {tag}_cos={cos}"
                assert rel_l2 < 0.035, f"M={m} {tag}_rel_l2={rel_l2}"
                torch.testing.assert_close(deq, ref_f32, rtol=1.5e-1, atol=6e-2)
            ba_cos = torch.nn.functional.cosine_similarity(
                ba1.float().reshape(1, -1), ref_ba1.float().reshape(1, -1)
            ).item()
            assert ba_cos > 0.9999, f"M={m} ba_cos={ba_cos}"
            torch.testing.assert_close(ba1, ref_ba1, rtol=5e-2, atol=1e-1)

            if m in retain_ms:
                retained_outputs.append(
                    (
                        m,
                        q0,
                        s0,
                        q1,
                        s1,
                        ba1,
                        r1_full,
                        ref_y0_bf16,
                        ref_y1_bf16,
                        ref_ba1,
                        ref_r1,
                    )
                )

            # (b) Full (m, k) residual provided -> both needs_bf16=False and needs_bf16=True,
            #     plus coalesced vs sequential (_coalescing_manager=None) bitwise parity.
            torch.manual_seed(8900 + m)
            res_full_in = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.3
            )
            ref_y_full_bf16, ref_r_full = _ref_rms_norm_f32(
                ref_x1, res_full_in.float(), w1, eps, False
            )
            ref_ba_full = torch.nn.functional.linear(ref_y_full_bf16, w_ba_local)

            plan_full_pure = nvlink_fused_ar.probe_prefill_sp_nccl(
                x1, res_full_in, n1, pure_consumer, world_size, True
            )
            assert plan_full_pure is not None
            assert plan_full_pure["residual_is_sharded"] is False
            assert plan_full_pure["needs_bf16"] is False
            qf_p, sf_p, baf_p, rf_p_sharded = nvlink_fused_ar.run_prefill_sp_nccl(
                x1, res_full_in, w1, eps, plan_full_pure, consumer=pure_consumer
            )
            assert baf_p is None
            assert rf_p_sharded.shape == (expected_sharded_rows, hidden_size)
            _assert_tma_col_major_scale_layout(sf_p, m, hidden_size, False)
            rf_p_full = nvlink_fused_ar.maybe_materialize_sharded_residual(
                rf_p_sharded, m
            )
            assert rf_p_full is not None and rf_p_full.shape == (m, hidden_size)
            res_full_cos = torch.nn.functional.cosine_similarity(
                rf_p_full.float().reshape(1, -1), ref_r_full.float().reshape(1, -1)
            ).item()
            assert res_full_cos >= 0.99999, f"M={m} res_full_cos={res_full_cos}"

            plan_full_ba = nvlink_fused_ar.probe_prefill_sp_nccl(
                x1, res_full_in, n1, ba_consumer, world_size, True
            )
            assert plan_full_ba is not None
            assert plan_full_ba["residual_is_sharded"] is False
            assert plan_full_ba["needs_bf16"] is True
            qf_c1, sf_c1, baf_c1, rf_c1_sharded = nvlink_fused_ar.run_prefill_sp_nccl(
                x1, res_full_in, w1, eps, plan_full_ba, consumer=ba_consumer
            )
            with mock.patch.object(dist, "_coalescing_manager", None):
                qf_c0, sf_c0, baf_c0, rf_c0_sharded = (
                    nvlink_fused_ar.run_prefill_sp_nccl(
                        x1, res_full_in, w1, eps, plan_full_ba, consumer=ba_consumer
                    )
                )
            torch.cuda.synchronize()
            assert torch.equal(qf_c1, qf_c0) and torch.equal(qf_c1, qf_p)
            assert torch.equal(sf_c1, sf_c0) and torch.equal(sf_c1, sf_p)
            assert torch.equal(rf_c1_sharded, rf_c0_sharded)
            assert torch.equal(rf_c1_sharded, rf_p_sharded)
            assert baf_c1 is not None and baf_c0 is not None
            assert torch.equal(baf_c1, baf_c0)
            ba_full_cos = torch.nn.functional.cosine_similarity(
                baf_c1.float().reshape(1, -1), ref_ba_full.float().reshape(1, -1)
            ).item()
            assert ba_full_cos > 0.9999, f"M={m} ba_full_cos={ba_full_cos}"

            # (c) Padded full (m_pad, k) residual input on representative unaligned M
            if m in (1, 3, 65, 3999) and m < m_pad:
                res_padded_in = torch.zeros(
                    (m_pad, hidden_size), device=device, dtype=torch.bfloat16
                )
                res_padded_in[:m].copy_(res_full_in)
                plan_padded = nvlink_fused_ar.probe_prefill_sp_nccl(
                    x1, res_padded_in, n1, ba_consumer, world_size, True
                )
                assert (
                    plan_padded is not None
                    and plan_padded["residual_is_sharded"] is False
                )
                qp_c1, sp_c1, bap_c1, rp_c1 = nvlink_fused_ar.run_prefill_sp_nccl(
                    x1, res_padded_in, w1, eps, plan_padded, consumer=ba_consumer
                )
                torch.cuda.synchronize()
                assert torch.equal(qp_c1, qf_c1)
                assert torch.equal(sp_c1, sf_c1)
                assert bap_c1 is not None and torch.equal(bap_c1, baf_c1)
                assert torch.equal(rp_c1, rf_c1_sharded)

            # (c2) Legacy sharded (m // tp + rem, k) residual input compatibility
            rem = m % world_size
            m_main = m - rem
            m_s = m_main // world_size
            legacy_shard_rows = m_s + rem
            if rem > 0 and legacy_shard_rows < m and legacy_shard_rows != m_s_pad:
                res_legacy = torch.empty(
                    (legacy_shard_rows, hidden_size),
                    device=device,
                    dtype=torch.bfloat16,
                )
                res_legacy[:m_s].copy_(res_full_in[rank * m_s : (rank + 1) * m_s])
                res_legacy[m_s:].copy_(res_full_in[m_main:])
                plan_leg = nvlink_fused_ar.probe_prefill_sp_nccl(
                    x1, res_legacy, n1, ba_consumer, world_size, True
                )
                assert plan_leg is not None and plan_leg["residual_is_sharded"] is True
                ql, sl, bal, rl = nvlink_fused_ar.run_prefill_sp_nccl(
                    x1, res_legacy, w1, eps, plan_leg, consumer=ba_consumer
                )
                torch.cuda.synchronize()
                assert rl.shape == (expected_sharded_rows, hidden_size)
                assert torch.equal(ql, qf_c1)
                assert torch.equal(sl, sf_c1)
                assert bal is not None and torch.equal(bal, baf_c1)
                assert torch.equal(rl, rf_c1_sharded)
                if (
                    not nvlink_fused_ar.nvlink_ar_is_ready()
                    or legacy_shard_rows != (m + world_size - 1) // world_size
                ):
                    r_leg_mat = nvlink_fused_ar.maybe_materialize_sharded_residual(
                        res_legacy, m
                    )
                    assert r_leg_mat is not None and torch.equal(r_leg_mat, res_full_in)

            # (d) Direct _finalize_sp_scales layout check (fast padded path & fallback path)
            ngroups = hidden_size // 128
            s_row_pad = torch.arange(
                m_pad * ngroups, device=device, dtype=torch.float32
            ).reshape(m_pad, ngroups)
            s_col_fast = nvlink_fused_ar._finalize_sp_scales(
                s_row_pad, m, m_aligned, ngroups, device
            )
            _assert_tma_col_major_scale_layout(s_col_fast, m, hidden_size, False)
            assert s_col_fast.data_ptr() != s_row_pad.data_ptr()
            torch.testing.assert_close(s_col_fast, s_row_pad[:m], rtol=0, atol=0)

            s_col_fb = nvlink_fused_ar._finalize_sp_scales(
                s_row_pad[:m], m, m_aligned, ngroups, device
            )
            _assert_tma_col_major_scale_layout(s_col_fb, m, hidden_size, False)
            torch.testing.assert_close(s_col_fb, s_row_pad[:m], rtol=0, atol=0)

        # Re-verify retained outputs across growing/shrinking M after all runs.
        torch.cuda.synchronize()
        for (
            m,
            q0,
            s0,
            q1,
            s1,
            ba1,
            r1_full,
            ref_y0_bf16,
            ref_y1_bf16,
            ref_ba1,
            ref_r1,
        ) in retained_outputs:
            _assert_tma_col_major_scale_layout(s0, m, hidden_size, False)
            _assert_tma_col_major_scale_layout(s1, m, hidden_size, False)
            torch.testing.assert_close(
                _dequantize_fp8_1x128(q0, s0, False),
                ref_y0_bf16.float(),
                rtol=1.5e-1,
                atol=6e-2,
            )
            torch.testing.assert_close(
                _dequantize_fp8_1x128(q1, s1, False),
                ref_y1_bf16.float(),
                rtol=1.5e-1,
                atol=6e-2,
            )
            torch.testing.assert_close(ba1, ref_ba1, rtol=5e-2, atol=1e-1)
            torch.testing.assert_close(r1_full, ref_r1, rtol=2e-2, atol=2e-2)

        # (e) Edge case: m == 0
        x_zero = torch.empty((0, hidden_size), device=device, dtype=torch.bfloat16)
        n_zero = RMSResNorm(
            torch.ones((hidden_size,), device=device, dtype=torch.bfloat16), eps=eps
        )
        assert (
            nvlink_fused_ar.probe_prefill_sp_nccl(
                x_zero, None, n_zero, ba_consumer, world_size, True
            )
            is None
        )
        q_z, s_z, ba_z, r_z = nvlink_fused_ar.run_prefill_sp_nccl(
            x_zero,
            None,
            n_zero.weight.data,
            eps,
            {
                "mode": "sp_nccl",
                "tp_size": world_size,
                "needs_bf16": True,
                "residual_is_sharded": False,
            },
            consumer=ba_consumer,
        )
        assert q_z.shape == (0, hidden_size) and q_z.dtype == torch.float8_e4m3fn
        _assert_tma_col_major_scale_layout(s_z, 0, hidden_size, False)
        assert ba_z is not None and ba_z.shape == (0, ba_local_dim)
        assert r_z.shape == (0, hidden_size)
        r_z_mat = nvlink_fused_ar.maybe_materialize_sharded_residual(r_z, 0)
        assert r_z_mat is not None and r_z_mat.shape == (0, hidden_size)

    nvlink_fused_ar.clear_prefill_sp_nccl_scratch_pool()
    assert len(nvlink_fused_ar._SP_SCRATCH_POOL) == 0
    assert len(nvlink_fused_ar._SP_BASE_WS) == 0
    assert len(nvlink_fused_ar._SP_BA_WS) == 0


def _run_sp_triton_helper_tests(device: torch.device, hidden_size: int = 5120) -> None:
    ngroups = hidden_size // 128
    # 1) _fast_pad_bf16 parity
    for m in (1, 17, 65, 3899):
        m_pad = nvlink_fused_ar._sp_padded_rows(m, 4)
        torch.manual_seed(9100 + m)
        src = torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16)
        dst = torch.full(
            (m_pad, hidden_size), -1.0, device=device, dtype=torch.bfloat16
        )
        nvlink_fused_ar._fast_pad_bf16(src, dst, m, m_pad, hidden_size)
        ref = torch.zeros((m_pad, hidden_size), device=device, dtype=torch.bfloat16)
        ref[:m].copy_(src)
        torch.cuda.synchronize()
        assert torch.equal(dst, ref), f"_fast_pad_bf16 mismatch at M={m}"

    # 2) _fast_col2row_scales and _finalize_sp_scales parity + zero padding check
    for m in (1, 17, 65, 3899, 6000, 8071):
        m_aligned = ((m + 3) // 4) * 4
        s_storage = torch.randn(
            (ngroups, m_aligned), device=device, dtype=torch.float32
        )
        s_col_view = s_storage[:, :m].t()
        s_row_dst = torch.empty((m, ngroups), device=device, dtype=torch.float32)
        s_row_out = nvlink_fused_ar._fast_col2row_scales(s_col_view, s_row_dst)
        torch.cuda.synchronize()
        assert torch.equal(
            s_row_out, s_col_view.contiguous()
        ), f"col2row mismatch M={m}"

        s_col_final = nvlink_fused_ar._finalize_sp_scales(
            s_row_out, m, m_aligned, ngroups, device
        )
        torch.cuda.synchronize()
        _assert_tma_col_major_scale_layout(s_col_final, m, hidden_size, False)
        assert torch.equal(s_col_final, s_row_out), f"finalize mismatch M={m}"
        assert s_col_final.data_ptr() != s_row_out.data_ptr()
        raw_pad = torch.as_strided(
            s_col_final,
            size=(m_aligned, ngroups),
            stride=(1, m_aligned),
        )
        if m_aligned > m:
            assert torch.all(raw_pad[m:] == 0), f"finalize tail not zeroed M={m}"

    # 3) _extract_sp_ba_local parity (covers Qwen3.5 ba_local_dim=24 and 16, 96)
    for ba_local_dim in (16, 24, 96):
        ba_full = torch.randn(
            (305, 4 * ba_local_dim), device=device, dtype=torch.bfloat16
        )
        for r in range(4):
            got_ba = nvlink_fused_ar._extract_sp_ba_local(
                ba_full, 199, r, ba_local_dim, device
            )
            ref_ba = ba_full[
                :199, r * ba_local_dim : (r + 1) * ba_local_dim
            ].contiguous()
            torch.cuda.synchronize()
            assert got_ba.is_contiguous()
            assert torch.equal(
                got_ba, ref_ba
            ), f"ba_local mismatch dim={ba_local_dim} r={r}"


def _run_prefill_sp_fastpath_and_overlap_tests(
    rank: int, world_size: int, hidden_size: int, eps: float, device: torch.device
) -> None:
    RMSResNorm = _get_rms_res_norm_cls()
    # ------------------------------------------------------------------
    # 9) Fast Padding and FlashInfer P2P Tail
    # ------------------------------------------------------------------
    if rank == 0:
        _run_sp_triton_helper_tests(device, hidden_size=hidden_size)
    dist.barrier()

    nvlink_fused_ar.clear_prefill_sp_nccl_scratch_pool()
    ba_local_dim = 24
    torch.manual_seed(9777)
    w_ba_full = (
        torch.randn((world_size * ba_local_dim, hidden_size), device=device) * 0.05
    ).to(torch.bfloat16)
    w_ba_local = w_ba_full[rank * ba_local_dim : (rank + 1) * ba_local_dim].contiguous()

    pure_consumer = _DummyFp8Consumer(True, False, False)
    ba_consumer = _SpBaConsumer(w_ba_local)

    # 9a) Pure-NCCL Triton copy-pad fallback (no P2P tail backend)
    with mock.patch.object(
        nvlink_fused_ar, "_prefill_sp_nccl_min_m", return_value=1
    ), mock.patch.object(
        nvlink_fused_ar, "_select_p2p_tail_backend", return_value=None
    ):
        for m in (3, 65, 129, 3899, 4000, 11997):
            m_pad = nvlink_fused_ar._sp_padded_rows(m, world_size)
            m_s_pad = m_pad // world_size
            torch.manual_seed(9200 + m)
            w0 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            w1 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            n0, n1 = RMSResNorm(w0, eps=eps), RMSResNorm(w1, eps=eps)
            torch.manual_seed(9300 + m * 13 + rank)
            x0 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )
            x1 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )

            ref_x0 = x0.float().clone()
            dist.all_reduce(ref_x0, op=dist.ReduceOp.SUM)
            ref_y0_bf16, ref_r0 = _ref_rms_norm_f32(ref_x0, None, w0, eps, False)
            ref_x1 = x1.float().clone()
            dist.all_reduce(ref_x1, op=dist.ReduceOp.SUM)
            ref_y1_bf16, ref_r1 = _ref_rms_norm_f32(
                ref_x1, ref_r0.float(), w1, eps, False
            )
            ref_ba1 = torch.nn.functional.linear(ref_y1_bf16, w_ba_local)

            p0 = nvlink_fused_ar.probe_prefill_sp_nccl(
                x0, None, n0, pure_consumer, world_size, True
            )
            assert p0 is not None
            q0, s0, ba0, r0 = nvlink_fused_ar.run_prefill_sp_nccl(
                x0, None, w0, eps, p0, consumer=pure_consumer
            )
            assert ba0 is None and r0.shape == (m_s_pad, hidden_size)
            p1 = nvlink_fused_ar.probe_prefill_sp_nccl(
                x1, r0, n1, ba_consumer, world_size, True
            )
            assert p1 is not None and p1["residual_is_sharded"] is True
            q1, s1, ba1, r1 = nvlink_fused_ar.run_prefill_sp_nccl(
                x1, r0, w1, eps, p1, consumer=ba_consumer
            )
            assert r1.data_ptr() == r0.data_ptr()
            r1_full = nvlink_fused_ar.maybe_materialize_sharded_residual(r1, m)
            torch.cuda.synchronize()
            assert r1_full is not None
            res_cos = torch.nn.functional.cosine_similarity(
                r1_full.float().reshape(1, -1), ref_r1.float().reshape(1, -1)
            ).item()
            assert res_cos >= 0.99999, f"copy_pad M={m} res_cos={res_cos}"
            for tag, q_t, s_t, ref_t in (
                ("q0", q0, s0, ref_y0_bf16),
                ("q1", q1, s1, ref_y1_bf16),
            ):
                deq = _dequantize_fp8_1x128(q_t, s_t, False)
                ref_f32 = ref_t.float()
                cos = torch.nn.functional.cosine_similarity(
                    deq.reshape(1, -1), ref_f32.reshape(1, -1)
                ).item()
                rel_l2 = (
                    torch.norm(deq - ref_f32) / (torch.norm(ref_f32) + 1e-6)
                ).item()
                assert (
                    cos > 0.999 and rel_l2 < 0.035
                ), f"copy_pad M={m} {tag} cos={cos} rel_l2={rel_l2}"
            assert ba1 is not None
            ba_cos = torch.nn.functional.cosine_similarity(
                ba1.float().reshape(1, -1), ref_ba1.float().reshape(1, -1)
            ).item()
            assert ba_cos > 0.9999, f"copy_pad M={m} ba_cos={ba_cos}"

    # 9b) Mocked FlashInferAllReduce P2P tail path (independent of nvlink_fused_ar IPC)
    class _MockFlashInferTailComm:
        disabled = False
        group = dist.group.WORLD

        @staticmethod
        def should_use(t: torch.Tensor) -> bool:
            return t.is_cuda and t.dtype == torch.bfloat16 and t.ndim == 2

        @staticmethod
        def all_reduce_into(tensor: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
            output.copy_(tensor)
            dist.all_reduce(output, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
            return output

    from rtp_llm.models_py.distributed import all_reduce as _all_reduce_mod

    with mock.patch.object(
        nvlink_fused_ar, "_prefill_sp_nccl_min_m", return_value=1
    ), mock.patch.object(
        nvlink_fused_ar, "nvlink_ar_is_ready", return_value=False
    ), mock.patch.object(
        _all_reduce_mod, "get_all_reduce", return_value=_MockFlashInferTailComm()
    ):
        for m in (129, 3899):
            p2p_rows = nvlink_fused_ar._sp_p2p_tail_res_rows(m, world_size)
            torch.manual_seed(9400 + m)
            w0 = (
                torch.randn((hidden_size,), device=device, dtype=torch.bfloat16) * 0.2
                + 1.0
            )
            n0 = RMSResNorm(w0, eps=eps)
            torch.manual_seed(9450 + m * 7 + rank)
            x0 = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
            )
            ref_x0 = x0.float().clone()
            dist.all_reduce(ref_x0, op=dist.ReduceOp.SUM)
            ref_y0, ref_r0 = _ref_rms_norm_f32(ref_x0, None, w0, eps, False)
            ref_ba0 = torch.nn.functional.linear(ref_y0, w_ba_local)

            p_fi = nvlink_fused_ar.probe_prefill_sp_nccl(
                x0, None, n0, ba_consumer, world_size, True
            )
            assert p_fi is not None
            q_fi, s_fi, ba_fi, r_fi = nvlink_fused_ar.run_prefill_sp_nccl(
                x0, None, w0, eps, p_fi, consumer=ba_consumer
            )
            assert r_fi.shape == (p2p_rows, hidden_size)
            r_fi_full = nvlink_fused_ar.maybe_materialize_sharded_residual(r_fi, m)
            torch.cuda.synchronize()
            deq = _dequantize_fp8_1x128(q_fi, s_fi, False)
            ref_f32 = ref_y0.float()
            assert (
                torch.nn.functional.cosine_similarity(
                    deq.reshape(1, -1), ref_f32.reshape(1, -1)
                ).item()
                > 0.999
            )
            assert ba_fi is not None and (
                torch.nn.functional.cosine_similarity(
                    ba_fi.float().reshape(1, -1), ref_ba0.float().reshape(1, -1)
                ).item()
                > 0.9999
            )
            assert r_fi_full is not None
            torch.testing.assert_close(r_fi_full, ref_r0, rtol=2e-2, atol=2e-2)

    nvlink_fused_ar.clear_prefill_sp_nccl_scratch_pool()
    assert len(nvlink_fused_ar._SP_SCRATCH_POOL) == 0
    assert len(nvlink_fused_ar._SP_BASE_WS) == 0
    assert len(nvlink_fused_ar._SP_BA_WS) == 0


def _triton_helper_single_gpu_worker() -> None:
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    _run_sp_triton_helper_tests(device, hidden_size=5120)
    torch.cuda.synchronize()


def _nvlink_worker(rank: int, port: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )

    graphs: list[torch.cuda.CUDAGraph] = []
    stress_graph = argmax_graph = None
    try:
        ready = nvlink_fused_ar.init_nvlink_fused_ar(
            dist.group.WORLD, device, rank, world_size, force=True
        )
        assert ready, f"init_nvlink_fused_ar failed on rank {rank}/{world_size}"
        assert nvlink_fused_ar.nvlink_ar_is_ready()
        ops = nvlink_fused_ar._get_compute_ops()
        assert ops is not None

        hidden_size = 5120
        eps = 1e-6

        # ------------------------------------------------------------------
        # 1) 1-shot Fused AR + ResAdd + RMSNorm + 1x128 Dynamic FP8 Quant
        # ------------------------------------------------------------------
        for m in (1, 4, 8, 16, 64, 128):
            for has_residual in (True, False):
                for plus_one in (False, True):
                    for return_bf16 in (False, True):
                        for scale_ue8m0 in (False, True):
                            torch.manual_seed(1000 + m * 17 + rank)
                            x_local = (
                                torch.randn(
                                    (m, hidden_size),
                                    device=device,
                                    dtype=torch.bfloat16,
                                )
                                * 0.25
                            )
                            torch.manual_seed(9000 + m)
                            weight = (
                                torch.randn(
                                    (hidden_size,), device=device, dtype=torch.bfloat16
                                )
                                * 0.3
                                + 1.0
                            )
                            res_init = (
                                torch.randn(
                                    (m, hidden_size),
                                    device=device,
                                    dtype=torch.bfloat16,
                                )
                                * 0.4
                                if has_residual
                                else None
                            )
                            res_work = (
                                res_init.clone() if res_init is not None else None
                            )

                            ref_sum = x_local.float().clone()
                            dist.all_reduce(ref_sum, op=dist.ReduceOp.SUM)
                            ref_norm_bf16, ref_res_bf16 = _ref_rms_norm_f32(
                                ref_sum,
                                res_init.float() if res_init is not None else None,
                                weight,
                                eps,
                                plus_one,
                            )

                            y_q, scales, y_bf16, r_out = (
                                ops.nvlink_fused_ar_res_norm_quant(
                                    x_local,
                                    res_work,
                                    weight,
                                    eps,
                                    return_bf16,
                                    scale_ue8m0,
                                    plus_one,
                                )
                            )
                            torch.cuda.synchronize()

                            _assert_tma_col_major_scale_layout(
                                scales, m, hidden_size, scale_ue8m0
                            )
                            if has_residual:
                                assert r_out.data_ptr() == res_work.data_ptr()
                            torch.testing.assert_close(
                                r_out, ref_res_bf16, rtol=2e-2, atol=2e-2
                            )

                            if return_bf16:
                                assert y_bf16 is not None
                                torch.testing.assert_close(
                                    y_bf16, ref_norm_bf16, rtol=3e-2, atol=3e-2
                                )
                            else:
                                assert y_bf16 is None

                            deq = _dequantize_fp8_1x128(y_q, scales, scale_ue8m0)
                            torch.testing.assert_close(
                                deq, ref_norm_bf16.float(), rtol=1.5e-1, atol=3e-2
                            )
                            rel_l2 = torch.norm(deq - ref_norm_bf16.float()) / (
                                torch.norm(ref_norm_bf16.float()) + 1e-6
                            )
                            assert rel_l2.item() < 0.035, f"rel_l2={rel_l2.item()}"

        # ------------------------------------------------------------------
        # 2) Ch3 Argmax [2, B] IPC AllGather (eager + CUDA Graph)
        # ------------------------------------------------------------------
        for b in (1, 8, 64, 512):
            local_packed = torch.empty((2, b), device=device, dtype=torch.int32)
            local_packed[0].copy_(
                torch.arange(b, device=device, dtype=torch.int32) * 10 + rank
            )
            local_packed[1].copy_(
                torch.arange(b, device=device, dtype=torch.int32) + rank * 100000
            )
            ref_gather = torch.empty(
                (world_size, 2, b), device=device, dtype=torch.int32
            )
            dist.all_gather_into_tensor(ref_gather, local_packed)
            got_gather = ops.nvlink_argmax_allgather(local_packed, None)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                got_gather, ref_gather.view(world_size * 2, b), rtol=0, atol=0
            )

        # ------------------------------------------------------------------
        # 3) CUDA Graph Capture + 200x Replay Stress Test (multi-slot wrap!)
        # ------------------------------------------------------------------
        m_g = 16
        g_x = torch.empty((m_g, hidden_size), device=device, dtype=torch.bfloat16)
        g_res_in = torch.empty((m_g, hidden_size), device=device, dtype=torch.bfloat16)
        g_res_work = torch.empty(
            (m_g, hidden_size), device=device, dtype=torch.bfloat16
        )
        g_w = torch.full((hidden_size,), 1.0, device=device, dtype=torch.bfloat16)

        b_g = 32
        g_arg_in = torch.empty((2, b_g), device=device, dtype=torch.int32)
        g_arg_out = torch.empty((world_size * 2, b_g), device=device, dtype=torch.int32)

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(4):
                g_res_work.copy_(g_res_in)
                for step_i in range(6):
                    ops.nvlink_fused_ar_res_norm_quant(
                        g_x,
                        g_res_work,
                        g_w,
                        eps,
                        (step_i % 2 == 0),
                        (step_i % 3 == 0),
                        False,
                    )
                ops.nvlink_argmax_allgather(g_arg_in, g_arg_out)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()
        dist.barrier()

        stress_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(stress_graph, stream=capture_stream):
            g_res_work.copy_(g_res_in)
            g_last_q = g_last_s = g_last_bf16 = None
            for step_i in range(6):
                g_last_q, g_last_s, g_last_bf16, _ = ops.nvlink_fused_ar_res_norm_quant(
                    g_x,
                    g_res_work,
                    g_w,
                    eps,
                    (step_i % 2 == 0),
                    (step_i % 3 == 0),
                    False,
                )
            ops.nvlink_argmax_allgather(g_arg_in, g_arg_out)
        graphs.append(stress_graph)

        rank_sum = world_size * (world_size + 1) // 2
        for it in range(200):
            base_v = float((it % 7) - 3)
            g_x.fill_(base_v * (rank + 1))
            g_res_in.fill_(0.5)
            g_arg_in[0].fill_(it + rank * 10)
            g_arg_in[1].fill_(1000 + it * 2 + rank)
            # Only spot-check outputs periodically to keep synchronization tight and fast
            stress_graph.replay()
            if it in (0, 3, 4, 5, 99, 199):
                torch.cuda.synchronize()
                expected_res = torch.full_like(
                    g_res_work, 0.5 + 6.0 * base_v * rank_sum
                )
                torch.testing.assert_close(
                    g_res_work, expected_res, rtol=2e-2, atol=2e-2
                )
                for p in range(world_size):
                    assert torch.all(g_arg_out[p * 2] == (it + p * 10))
                    assert torch.all(g_arg_out[p * 2 + 1] == (1000 + it * 2 + p))
        torch.cuda.synchronize()
        dist.barrier()

        _run_prefill_sp_nccl_tests(rank, world_size, hidden_size, eps, device)
        _run_prefill_sp_nccl_padded_tests(rank, world_size, hidden_size, eps, device)
        _run_prefill_sp_fastpath_and_overlap_tests(
            rank, world_size, hidden_size, eps, device
        )
        dist.barrier()
    finally:
        stress_graph = argmax_graph = None
        graphs.clear()
        gc.collect()
        torch.cuda.synchronize()
        nvlink_fused_ar.destroy_nvlink_fused_ar()
        dist.barrier()
        dist.destroy_process_group()


class NvlinkFusedArUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_active_tp = nvlink_fused_ar._ACTIVE_TP_SIZE

    def tearDown(self) -> None:
        nvlink_fused_ar._ACTIVE_TP_SIZE = self._prev_active_tp

    def test_init_consensus_failure_destroys_and_resets_active_tp_size(self) -> None:
        nvlink_fused_ar._ACTIVE_TP_SIZE = 4
        fake_ops = mock.MagicMock()
        fake_ops.nvlink_ar_create_handle.return_value = torch.zeros(
            16, dtype=torch.uint8
        )
        fake_ops.nvlink_ar_connect_peers.return_value = True

        def fake_all_reduce(flag, op=None, group=None):
            # Another rank failed connect_peers; MIN reduction produces 0.
            flag.zero_()

        with (
            mock.patch.object(
                nvlink_fused_ar.torch.cuda, "is_available", return_value=True
            ),
            mock.patch.object(
                nvlink_fused_ar.torch.cuda, "current_device", return_value=0
            ),
            mock.patch.object(
                nvlink_fused_ar.dist, "is_initialized", return_value=True
            ),
            mock.patch.object(
                nvlink_fused_ar, "_get_compute_ops", return_value=fake_ops
            ),
            mock.patch.object(nvlink_fused_ar.dist, "all_gather_into_tensor"),
            mock.patch.object(
                nvlink_fused_ar.dist, "all_reduce", side_effect=fake_all_reduce
            ),
        ):
            ok = nvlink_fused_ar.init_nvlink_fused_ar(
                process_group=object(),
                device=torch.device("cpu"),
                tp_rank=0,
                tp_size=4,
                force=True,
            )

        self.assertFalse(ok)
        self.assertEqual(nvlink_fused_ar._ACTIVE_TP_SIZE, 0)
        fake_ops.nvlink_ar_destroy.assert_called_once()

    def test_init_early_gates(self) -> None:
        with mock.patch.object(
            nvlink_fused_ar, "_is_sm90_plus_device", return_value=False
        ):
            self.assertFalse(
                nvlink_fused_ar.init_nvlink_fused_ar(
                    object(), torch.device("cpu"), tp_rank=0, tp_size=4, force=False
                )
            )
        self.assertFalse(
            nvlink_fused_ar.init_nvlink_fused_ar(
                object(), torch.device("cpu"), tp_rank=0, tp_size=3, force=True
            )
        )
        self.assertFalse(
            nvlink_fused_ar.init_nvlink_fused_ar(
                None, torch.device("cpu"), tp_rank=0, tp_size=4, force=True
            )
        )


class NvlinkFusedArIntegrationTest(unittest.TestCase):
    def _run_mp(self, target_fn, world_size: int) -> None:
        port_manager = PortManager()
        ports, locks = port_manager.get_consecutive_ports(1)
        processes: list[mp.Process] = []
        exitcodes: list[int | None] = []
        try:
            context = mp.get_context("spawn")
            processes = [
                context.Process(target=target_fn, args=(rank, ports[0], world_size))
                for rank in range(world_size)
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=300)
            grace_deadline = time.monotonic() + 60
            for process in processes:
                if process.is_alive():
                    process.join(timeout=max(0.0, grace_deadline - time.monotonic()))
            exitcodes = [process.exitcode for process in processes]
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=5)
            for process in processes:
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
            for lock in locks:
                lock.__exit__(None, None, None)
        self.assertEqual(exitcodes, [0] * world_size)

    def test_sp_triton_helpers_single_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA GPU")
        context = mp.get_context("spawn")
        proc = context.Process(target=_triton_helper_single_gpu_worker)
        proc.start()
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        self.assertEqual(proc.exitcode, 0)

    def test_tp2_nvlink_fused_ar_and_argmax(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")
        self._run_mp(_nvlink_worker, world_size=2)

    def test_tp4_nvlink_fused_ar_and_argmax(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        self._run_mp(_nvlink_worker, world_size=4)


if __name__ == "__main__":
    unittest.main()
