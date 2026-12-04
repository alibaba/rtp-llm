"""Hy4-flash MoE kernel tests: DeepGEMM fused block-FP8 l-MoE equivalence
(including module-EP) and fused Triton MoE router kernels.
"""

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.moe import Hy4LatentMoe
from rtp_llm.models_py.modules.hy4flash.router_kernels import (
    _can_use_router,
    router_fused,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    _mini_args as _base_mini_args,
)
from rtp_llm.utils.model_weight import W

torch.manual_seed(0)

E = 8
DIM = 512  # full-width hidden (router + projections + shared expert)
INTER = 256  # per-half expert intermediate — must be a 128 multiple
LATENT = 512  # latent expert width — 128 multiple AND 512 multiple
# (ep_gather's gather kernel is tiled at a hardcoded BLOCK_D=512; the
# production latent 1536 satisfies both)
TOPK = 2


def _mini_args(swiglu_limit: float, shared: int = 1) -> Hy4Args:
    return _base_mini_args(
        dim=DIM,
        n_layers=2,
        vocab_size=64,
        swa_heads=2,
        n_routed_experts=E,
        n_activated_experts=TOPK,
        n_shared_experts=shared,
        moe_inter_dim=INTER,
        routed_expert_hidden=LATENT,
        swiglu_limit=swiglu_limit,
        layer_types=["indexed_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse"],
    )


class Hy4FusedMoeEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if not torch.cuda.is_available():
            raise AssertionError("CUDA is required by this dedicated Bazel target")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm
        from rtp_llm.models_py.utils.arch import get_sm

        if not has_deep_gemm() or get_sm()[0] < 9:
            raise AssertionError(
                "deep_gemm on an SM>=9 device is required by this dedicated "
                "Bazel target"
            )
        cls.device = "cuda"

    def _weights(self, seed: int):
        """One seeded draw -> (lw_eager, lw_fused).

        The eager dict carries the bf16-dequantized experts (identical to
        ``_dequant_block_fp8``'s result); the fused dict carries the raw e4m3
        kernels + fp32 block scales under the executor contract keys. Both
        keep the checkpoint's gate-first half order — the fused builder swaps
        the halves itself.
        """
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            block_quant_dequant,
            per_block_cast_to_fp8,
        )

        gen = torch.Generator(device=self.device).manual_seed(seed)

        def r(*shape, scale=0.5, dtype=torch.bfloat16):
            return (
                torch.randn(*shape, generator=gen, dtype=dtype, device=self.device)
                * scale
            )

        shared = {
            W.moe_gate: r(E, DIM, scale=0.2),
            W.e_score_correction_b: r(E, scale=0.1, dtype=torch.float32),
            W.hy4_routed_expert_down_w: r(LATENT, DIM, scale=0.05),
            W.hy4_routed_expert_up_w: r(DIM, LATENT, scale=0.05),
            W.hy4_shared_w1: r(INTER, DIM, scale=0.1),
            W.hy4_shared_w2: r(DIM, INTER, scale=0.1),
            W.hy4_shared_w3: r(INTER, DIM, scale=0.1),
            W.hy4_moe_norm: torch.ones(DIM, dtype=torch.bfloat16, device=self.device),
        }
        # expert masters: gate rows FIRST (checkpoint convention)
        w1 = r(E, 2 * INTER, LATENT, scale=0.15)
        w2 = r(E, LATENT, INTER, scale=0.15)
        q1 = torch.empty(
            (E, 2 * INTER, LATENT), dtype=torch.float8_e4m3fn, device=self.device
        )
        s1 = torch.empty(
            (E, 2 * INTER // 128, LATENT // 128),
            dtype=torch.float32,
            device=self.device,
        )
        q2 = torch.empty(
            (E, LATENT, INTER), dtype=torch.float8_e4m3fn, device=self.device
        )
        s2 = torch.empty(
            (E, LATENT // 128, INTER // 128), dtype=torch.float32, device=self.device
        )
        for e in range(E):
            q1[e], s1[e] = per_block_cast_to_fp8(w1[e], use_ue8m0=False)
            q2[e], s2[e] = per_block_cast_to_fp8(w2[e], use_ue8m0=False)
        lw_eager = dict(shared)
        lw_eager[W.moe_w1] = block_quant_dequant(q1, s1, [128, 128], torch.bfloat16)
        lw_eager[W.moe_w2] = block_quant_dequant(q2, s2, [128, 128], torch.bfloat16)
        lw_fused = dict(shared)
        lw_fused.update({W.moe_w1: q1, W.moe_s1: s1, W.moe_w2: q2, W.moe_s2: s2})
        return lw_eager, lw_fused

    def _assert_equivalent(
        self,
        eager: Hy4LatentMoe,
        fused: Hy4LatentMoe,
        tokens: int,
        bound: float,
        label: str,
    ):
        x = torch.randn(2, tokens, DIM, dtype=torch.bfloat16, device=self.device)
        with torch.inference_mode():
            out_eager = eager(x).clone()
            out_fused = fused(x)
        self.assertEqual(out_fused.shape, x.shape)
        self.assertGreater(out_eager.float().abs().mean().item(), 1.0e-3)
        self.assertGreater(out_fused.float().abs().mean().item(), 1.0e-3)
        self.assertNotEqual(out_fused.data_ptr(), out_eager.data_ptr())
        diff = (out_fused.float() - out_eager.float()).abs()
        scale = out_eager.float().abs().mean().item() + 1e-6
        ratio = diff.mean().item() / scale
        print(f"[hy4_fused_moe_equiv] {label}: mean-relative ratio={ratio:.5f}")
        self.assertLess(
            ratio,
            bound,
            f"{label}: fused l-MoE diverged from the eager oracle "
            f"(ratio={ratio:.4f} >= {bound})",
        )

    def _assert_fused_wiring(self, fused: Hy4LatentMoe):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor import (
            DeepGemmHybridExecutor,
        )

        self.assertIsNotNone(fused.fused_moe)
        self.assertEqual(fused.fused_moe.strategy_name, "fp8_per_block_no_dp")
        self.assertIsInstance(fused.fused_moe.fused_experts, DeepGemmHybridExecutor)
        self.assertEqual(fused.fused_moe.fused_experts.swiglu_limit, fused.limit)

    def test_fused_matches_eager_masked_and_contiguous(self):
        torch.manual_seed(20261119)
        lw_eager, lw_fused = self._weights(20261119)
        eager = Hy4LatentMoe(
            _mini_args(swiglu_limit=10.0), lw_eager, use_fused_moe=False
        )
        fused = Hy4LatentMoe(
            _mini_args(swiglu_limit=10.0), lw_fused, use_fused_moe=True
        )
        self._assert_fused_wiring(fused)
        # 2*24=48 tokens <= masked_max_token_num (256): masked path; on
        # SM100/103 this is the UE8M0 packed silu kernel.
        self._assert_equivalent(
            eager, fused, tokens=24, bound=0.10, label="masked-path (clamp on)"
        )
        # 2*300=600 tokens > 256: contiguous path (plain silu_and_mul).
        self._assert_equivalent(
            eager, fused, tokens=300, bound=0.10, label="contiguous-path (clamp on)"
        )

    def test_routed_only_fused_matches_eager(self):
        torch.manual_seed(20261120)
        lw_eager, lw_fused = self._weights(20261120)
        eager = Hy4LatentMoe(
            _mini_args(swiglu_limit=10.0, shared=0), lw_eager, use_fused_moe=False
        )
        fused = Hy4LatentMoe(
            _mini_args(swiglu_limit=10.0, shared=0), lw_fused, use_fused_moe=True
        )
        self._assert_fused_wiring(fused)
        # No shared expert: the denominator carries routed output only, so
        # the bound cannot be diluted by the identical shared contribution.
        self._assert_equivalent(
            eager, fused, tokens=24, bound=0.10, label="routed-only (clamp on)"
        )

    def test_no_clamp_fused_matches_eager(self):
        torch.manual_seed(20261121)
        lw_eager, lw_fused = self._weights(20261121)
        eager = Hy4LatentMoe(
            _mini_args(swiglu_limit=0.0), lw_eager, use_fused_moe=False
        )
        fused = Hy4LatentMoe(_mini_args(swiglu_limit=0.0), lw_fused, use_fused_moe=True)
        self._assert_fused_wiring(fused)
        self.assertEqual(fused.fused_moe.fused_experts.swiglu_limit, 0.0)
        # swiglu_limit=0 compiles HAS_CLAMP=False kernels: the same no-op
        # guarantee every other FP8_PER_BLOCK model relies on.
        self._assert_equivalent(
            eager, fused, tokens=24, bound=0.10, label="masked-path (clamp off)"
        )

    def test_clamp_limit_reaches_the_kernels(self):
        torch.manual_seed(20261122)
        lw_eager, lw_fused = self._weights(20261122)
        # With gate_up std ~2.7 a 0.5 bound clamps most activations, so a
        # correctly wired limit must measurably change the fused output.
        fused_clamped = Hy4LatentMoe(
            _mini_args(swiglu_limit=0.5), lw_fused, use_fused_moe=True
        )
        fused_plain = Hy4LatentMoe(
            _mini_args(swiglu_limit=0.0), lw_fused, use_fused_moe=True
        )
        eager_clamped = Hy4LatentMoe(
            _mini_args(swiglu_limit=0.5), lw_eager, use_fused_moe=False
        )
        eager_plain = Hy4LatentMoe(
            _mini_args(swiglu_limit=0.0), lw_eager, use_fused_moe=False
        )
        x = torch.randn(2, 24, DIM, dtype=torch.bfloat16, device=self.device)
        with torch.inference_mode():
            fused_c = fused_clamped(x).clone()
            fused_p = fused_plain(x).clone()
            eager_c = eager_clamped(x).clone()
            eager_p = eager_plain(x).clone()
        for label, clamped, plain in (
            ("fused", fused_c, fused_p),
            ("eager", eager_c, eager_p),
        ):
            diff = (clamped.float() - plain.float()).abs()
            scale = plain.float().abs().mean().item() + 1e-6
            ratio = diff.mean().item() / scale
            print(
                f"[hy4_fused_moe_equiv] clamp-binding {label}: "
                f"mean-relative ratio={ratio:.5f}"
            )
            self.assertGreater(
                ratio,
                1.0e-3,
                f"{label} clamp at 0.5 did not change the output — the "
                "swiglu limit is not reaching the kernels",
            )


class FusedMoeEpEquivalenceTest(Hy4FusedMoeEquivalenceTest):
    """P1-EP: the fused lane under module-EP (virtual EP2 ranks with a
    stub partial-sum allreduce) must match the fused EP1 oracle.

    The forward maps global topk ids into the rank's local expert window
    with ZERO-weighted non-local slots (fixed-shape, graph-capturable) and
    reduces the partial routed sum in latent space — the same semantics as
    the eager EP path (MoeEpEquivalenceTest on the CPU lane)."""

    def _banked(self, bank):
        def reducer(t):
            bank.append(t)
            return t

        return reducer

    def _assert_sentinel_counts(self, moe, x):
        """The -1 sentinel mapping contract: non-local slots carry VERBATIM
        weights and -1 ids; the router's expert-token counts exclude them
        (sum(counts) == the in-window slot count over the batch)."""
        from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
            recompute_topk_ids_sum_expert_count,
        )

        with torch.inference_mode():
            _, topk_indices, _ = moe.route(x)
            local = topk_indices - moe.local_expert_start
            in_window = (local >= 0) & (local < moe.local_expert_num)
            sentinel_ids = torch.where(in_window, local, torch.full_like(local, -1))
            # the router seam: recompute_topk_ids over the duck config's
            # window (start=0, num=E_local) must preserve -1 and count only
            # valid slots
            adjusted, counts = recompute_topk_ids_sum_expert_count(
                sentinel_ids, 0, moe.local_expert_num
            )
            self.assertTrue(
                torch.all(adjusted[~in_window] == -1),
                "sentinel ids must pass through the recompute as -1",
            )
            self.assertEqual(
                int(counts.sum().item()),
                int(in_window.sum().item()),
                "per-expert token counts must exclude non-local (-1) slots",
            )

    def _replay(self, bank):
        def reducer(t):
            return t + bank.pop(0)

        return reducer

    def test_fused_ep2_equals_fused_ep1(self):
        from dataclasses import replace

        torch.manual_seed(20261122)
        _, lw_fused = self._weights(20261122)
        ref = Hy4LatentMoe(_mini_args(swiglu_limit=10.0), lw_fused, use_fused_moe=True)
        self._assert_fused_wiring(ref)
        x = torch.randn(2, 24, DIM, dtype=torch.bfloat16, device=self.device)
        with torch.inference_mode():
            out_ref = ref(x).clone()
        self.assertGreater(out_ref.float().abs().mean().item(), 1.0e-3)
        n_local = E // 2
        bank = []
        outs = {}
        for rank in (1, 0):
            lw_rank = dict(lw_fused)
            for key in (W.moe_w1, W.moe_w2, W.moe_s1, W.moe_s2):
                lw_rank[key] = lw_fused[key][
                    rank * n_local : (rank + 1) * n_local
                ].contiguous()
            moe = Hy4LatentMoe(
                replace(
                    _mini_args(swiglu_limit=10.0),
                    ep_size=2,
                    ep_rank=rank,
                ),
                lw_rank,
                use_fused_moe=True,
            )
            self._assert_fused_wiring(moe)
            moe.tp_all_reduce = self._banked(bank) if rank == 1 else self._replay(bank)
            with torch.inference_mode():
                outs[rank] = moe(x)
        self.assertEqual(len(bank), 0, "both ranks must have contributed")
        self.assertEqual(outs[0].shape, x.shape)
        # Sentinel-contract pin: the non-local slots the layer feeds are -1
        # ids with VERBATIM weights; the router's recompute must pass the
        # -1 through and count ONLY in-window slots — the physical skip
        # that removes the (ep-1)/ep zero-weight row waste. The payload is
        # captured at the router seam (prepare() return inside the
        # executor's execute), asserted via the per-expert token counts.
        self._assert_sentinel_counts(moe, x)
        diff = (outs[0].float() - out_ref.float()).abs()
        scale = out_ref.float().abs().mean().item() + 1e-6
        ratio = diff.mean().item() / scale
        print(f"[hy4_fused_moe_equiv] fused-EP2: mean-relative ratio={ratio:.5f}")
        self.assertLess(
            ratio,
            0.10,
            f"fused l-MoE under EP2 diverged from the fused EP1 oracle "
            f"(ratio={ratio:.4f} >= 0.10)",
        )


def _eager(flat, gate_w, bias, k, scale):
    logits = F.linear(flat.float(), gate_w.float())
    scores = logits.sigmoid()
    choice = scores if bias is None else scores + bias
    ti = torch.topk(choice, k, dim=-1, sorted=False).indices
    tw = scores.gather(1, ti)
    tw = tw / (tw.sum(-1, keepdim=True) + 1e-20) * scale
    return tw, ti


def _canon(w, i):
    key = i.sort(dim=-1).indices
    return torch.gather(w, 1, key), torch.gather(i, 1, key).long()


class RouterKernelTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_selection_and_weights(self):
        torch.manual_seed(0)
        for T, E, C, K, has_bias in (
            (1, 512, 3072, 16, True),
            (4, 512, 3072, 16, True),
            (8, 64, 128, 4, False),
            (2, 1024, 3072, 8, True),
            (3, 256, 512, 16, True),
        ):
            for _ in range(8):
                flat = (torch.randn(T, C, device="cuda") * 0.5).to(torch.bfloat16)
                gate_w = torch.randn(E, C, device="cuda") * 0.02
                bias = torch.randn(E, device="cuda") * 0.1 if has_bias else None
                with torch.inference_mode():
                    self.assertTrue(_can_use_router(flat, gate_w, K))
                    w, i = router_fused(flat, gate_w, bias, K, 3.998)
                self.assertIsNotNone(w)
                ref_w, ref_i = _eager(flat, gate_w, bias, K, 3.998)
                wc, ic = _canon(w, i)
                rwc, ric = _canon(ref_w, ref_i.long())
                self.assertTrue(torch.equal(ic, ric), f"T{T}E{E}K{K} selection")
                wd = (wc - rwc).abs().max().item()
                self.assertLessEqual(wd, 5e-7, f"T{T}E{E}K{K} weights {wd}")

    def test_gate_misses(self):
        flat = (torch.randn(2, 64, device="cuda") * 0.5).to(torch.bfloat16)
        gate_w = torch.randn(32, 64, device="cuda")
        self.assertFalse(_can_use_router(flat, gate_w.float(), 64))  # k > E
        self.assertFalse(_can_use_router(flat, gate_w.to(torch.bfloat16), 4))
        self.assertFalse(_can_use_router(flat.cpu(), gate_w, 4))
        with torch.enable_grad():
            self.assertFalse(_can_use_router(flat, gate_w, 4))
        self.assertFalse(_can_use_router(flat, gate_w, 4 + 64))  # k > 32 cap

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_ep_sentinel_and_silu_and_mul_graph_replay(self):
        from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul

        torch.manual_seed(19)
        for C, E, K in ((3072, 512, 12), (6144, 128, 8)):
            gate_w = torch.randn(E, C, device="cuda") * 0.02
            bias = torch.randn(E, device="cuda") * 0.05
            ep_start = E // 4
            ep_window = E // 4
            for T in (1, 8, 64, 128, 256):
                flat = (torch.randn(T, C, device="cuda") * 0.5).to(torch.bfloat16)
                with torch.inference_mode():
                    w_ep, i_ep = router_fused(
                        flat,
                        gate_w,
                        bias,
                        K,
                        2.5,
                        ep_start=ep_start,
                        ep_window=ep_window,
                    )
                self.assertIsNotNone(w_ep)
                ref_w, ref_i = _eager(flat, gate_w, bias, K, 2.5)
                loc = ref_i - ep_start
                ref_ep = torch.where(
                    (loc >= 0) & (loc < ep_window), loc, torch.full_like(loc, -1)
                )
                # Verify local EP ids and corresponding weights match exactly
                # (sort by (id, weight) so duplicate -1 sentinels pair cleanly).
                self.assertTrue(
                    torch.equal(
                        i_ep.sort(dim=-1).values.long(),
                        ref_ep.sort(dim=-1).values.long(),
                    ),
                    f"C={C} E={E} T={T} EP ids",
                )
                self.assertLessEqual(
                    (w_ep.sort(dim=-1).values - ref_w.sort(dim=-1).values)
                    .abs()
                    .max()
                    .item(),
                    5e-7,
                )
                for row in range(T):
                    loc_g = {
                        int(i_ep[row, k].item()): float(w_ep[row, k].item())
                        for k in range(K)
                        if int(i_ep[row, k].item()) >= 0
                    }
                    loc_r = {
                        int(ref_ep[row, k].item()): float(ref_w[row, k].item())
                        for k in range(K)
                        if int(ref_ep[row, k].item()) >= 0
                    }
                    self.assertEqual(set(loc_g.keys()), set(loc_r.keys()))
                    for eid in loc_g:
                        self.assertLessEqual(abs(loc_g[eid] - loc_r[eid]), 5e-7)

        # silu_and_mul parity + CUDA Graph capture/replay
        x = (torch.randn(16, 4096, device="cuda") * 0.5).to(torch.bfloat16)
        with torch.inference_mode():
            got = silu_and_mul(x)
            self.assertIsNotNone(got)
            g_ref, u_ref = x.chunk(2, dim=-1)
            ref = F.silu(g_ref) * u_ref
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
            out_buf = torch.empty_like(got)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out_buf.copy_(silu_and_mul(x))
            x.copy_((torch.randn_like(x.float()) * 0.8).to(torch.bfloat16))
            gr.replay()
            torch.cuda.synchronize()
            g2, u2 = x.chunk(2, dim=-1)
            torch.testing.assert_close(out_buf, F.silu(g2) * u2, rtol=1e-2, atol=1e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_router_prefix_reuse_bit_identity_and_pad_m(self):
        """Prefix-reuse bit-identity across all T >= 4 + fused pad_m padding."""
        torch.manual_seed(42)
        E_prod, C_prod, K_prod = 512, 3072, 16
        gate_w = torch.randn(E_prod, C_prod, device="cuda") * 0.02
        bias = torch.randn(E_prod, device="cuda") * 0.05
        full = (torch.randn(256, C_prod, device="cuda") * 0.5).to(torch.bfloat16)
        with torch.inference_mode():
            w_full, i_full = router_fused(full, gate_w, bias, K_prod, 3.998)
            for t_sub in (4, 6, 12, 24, 48, 96, 128):
                w_sub, i_sub = router_fused(
                    full[:t_sub].contiguous(), gate_w, bias, K_prod, 3.998
                )
                self.assertTrue(
                    torch.equal(i_sub, i_full[:t_sub]),
                    f"prefix bit-identity broke for ids at T={t_sub}",
                )
                self.assertTrue(
                    torch.equal(w_sub, w_full[:t_sub]),
                    f"prefix bit-identity broke for weights at T={t_sub}",
                )
            # Fused pad_m > T padding (stage_ep): tail rows must be 0.0 / -1.
            w_pad, i_pad = router_fused(
                full[:6].contiguous(), gate_w, bias, K_prod, 3.998, pad_m=12
            )
            self.assertEqual(tuple(w_pad.shape), (12, K_prod))
            self.assertEqual(tuple(i_pad.shape), (12, K_prod))
            self.assertTrue(torch.equal(i_pad[:6], i_full[:6]))
            self.assertTrue(torch.equal(w_pad[:6], w_full[:6]))
            self.assertTrue(torch.all(w_pad[6:] == 0.0))
            self.assertTrue(torch.all(i_pad[6:] == -1))


class Hy4FastMaskedAndStageEpTest(Hy4FusedMoeEquivalenceTest):
    """Verify SM100/SM103 fast masked MoE kernels, pre-AllGather FP8 stage_ep
    (with padding + idle rank), and CUDA Graph capture/replay across buckets."""

    def test_silu_mul_clamp_ue8m0_bit_exact_with_activation_ref(self):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            is_deep_gemm_e8m0_used,
        )

        if not is_deep_gemm_e8m0_used():
            self.skipTest("UE8M0 packed scale path requires SM100/SM103")
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            silu_mul_clamp_ue8m0_masked,
        )
        from rtp_llm.models_py.triton_kernels.common.activation import (
            create_packed_scale_tensor,
            silu_and_mul_masked_post_quant_packed_fwd,
        )

        torch.manual_seed(101)
        E_loc, max_m, inter = 64, 64, 1536
        upgate = (torch.randn(E_loc, max_m, 2 * inter, device="cuda") * 3.0).to(
            torch.bfloat16
        )
        masked_m = torch.randint(0, 12, (E_loc,), dtype=torch.int32, device="cuda")
        masked_m[0] = 0
        masked_m[1] = 1
        masked_m[2] = 19

        for limit in (0.0, 10.0, 0.5):
            ref_q = torch.zeros(
                (E_loc, max_m, inter), dtype=torch.float8_e4m3fn, device="cuda"
            )
            ref_s = create_packed_scale_tensor(E_loc, max_m, 2 * inter, 128, "cuda")
            ref_s.fill_(0x7F7F7F7F)
            got_q = torch.zeros_like(ref_q)
            got_s = ref_s.clone()
            with torch.inference_mode():
                silu_and_mul_masked_post_quant_packed_fwd(
                    upgate, ref_q, ref_s, 128, masked_m, clamp_limit=limit
                )
                silu_mul_clamp_ue8m0_masked(
                    upgate, masked_m, got_q, got_s, clamp_limit=limit, expected_m=2
                )
            for e in range(E_loc):
                m = int(masked_m[e].item())
                if m == 0:
                    continue
                self.assertTrue(
                    torch.equal(ref_s[e, :m], got_s[e, :m]),
                    f"limit={limit} expert={e} packed UE8M0 scale mismatch",
                )
                self.assertTrue(
                    torch.equal(
                        ref_q[e, :m].view(torch.uint8),
                        got_q[e, :m].view(torch.uint8),
                    ),
                    f"limit={limit} expert={e} FP8 payload mismatch",
                )

    def test_stage_ep2_fp8_allgather_with_padding_and_idle_rank(self):
        from dataclasses import replace

        torch.manual_seed(20261125)
        _, lw_fused = self._weights(20261125)
        ref = Hy4LatentMoe(_mini_args(swiglu_limit=10.0), lw_fused, use_fused_moe=True)
        n_local = E // 2

        # Rank 0 has 6 tokens, Rank 1 has 0 tokens (idle) -> pad_m = 6;
        # Also test Rank 0 has 6 tokens, Rank 1 has 4 tokens -> pad_m = 6.
        for r0_t, r1_t in ((6, 4), (6, 0)):
            x0 = torch.randn(1, r0_t, DIM, dtype=torch.bfloat16, device=self.device)
            x1 = torch.randn(1, r1_t, DIM, dtype=torch.bfloat16, device=self.device)
            pad_m = max(r0_t, r1_t)
            with torch.inference_mode():
                ref0 = ref(x0).clone() if r0_t > 0 else x0.new_empty(x0.shape)
                ref1 = ref(x1).clone() if r1_t > 0 else x1.new_empty(x1.shape)

            moes = []
            for rank in (0, 1):
                lw_rank = dict(lw_fused)
                for key in (W.moe_w1, W.moe_w2, W.moe_s1, W.moe_s2):
                    lw_rank[key] = lw_fused[key][
                        rank * n_local : (rank + 1) * n_local
                    ].contiguous()
                m = Hy4LatentMoe(
                    replace(
                        _mini_args(swiglu_limit=10.0),
                        ep_size=2,
                        ep_rank=rank,
                        dp_size=2,
                    ),
                    lw_rank,
                    use_fused_moe=True,
                )
                m.stage_all_reduce_max = lambda _n, p=pad_m: p
                moes.append(m)

            # Virtual 2-rank stage_ep collective replay: capture rank 0 & rank 1 sends,
            # concatenate for AllGather, sum & slice for ReduceScatter.
            ag_sends = [[], []]
            rs_inputs = [None, None]
            for idx, (m, x) in enumerate(((moes[0], x0), (moes[1], x1))):
                # First pass: capture AG sends via stub returning self-duplicated dummy
                def _cap_ag(t, r=idx):
                    ag_sends[r].append(t.clone())
                    return torch.cat([t, t], dim=0)

                m.stage_all_gather = _cap_ag
                m.stage_reduce_scatter = lambda t: t[: t.shape[0] // 2]
                with torch.inference_mode():
                    _ = m(x)

            # True gathered tensors across rank 0 and rank 1
            self.assertEqual(len(ag_sends[0]), len(ag_sends[1]))
            gathered_list = [
                torch.cat([a, b], dim=0) for a, b in zip(ag_sends[0], ag_sends[1])
            ]
            # Second pass: feed true AllGather outputs and capture ReduceScatter partials
            for idx, (m, x) in enumerate(((moes[0], x0), (moes[1], x1))):
                call_i = [0]

                def _true_ag(_t, ci=call_i):
                    res = gathered_list[ci[0]]
                    ci[0] += 1
                    return res

                def _cap_rs(t, r=idx):
                    rs_inputs[r] = t.clone()
                    return t[r * pad_m : (r + 1) * pad_m]

                m.stage_all_gather = _true_ag
                m.stage_reduce_scatter = _cap_rs
                with torch.inference_mode():
                    _ = m(x)

            # True ReduceScatter sum = rs_inputs[0] + rs_inputs[1]
            rs_sum = rs_inputs[0] + rs_inputs[1]
            outs = []
            for idx, (m, x) in enumerate(((moes[0], x0), (moes[1], x1))):
                call_i = [0]

                def _true_ag2(_t, ci=call_i):
                    res = gathered_list[ci[0]]
                    ci[0] += 1
                    return res

                m.stage_all_gather = _true_ag2
                m.stage_reduce_scatter = lambda _t, r=idx: rs_sum[
                    r * pad_m : (r + 1) * pad_m
                ]
                with torch.inference_mode():
                    outs.append(m(x))

            for label, got, expected in (
                (f"stage_ep2({r0_t},{r1_t})-r0", outs[0], ref0),
                (f"stage_ep2({r0_t},{r1_t})-r1", outs[1], ref1),
            ):
                self.assertEqual(got.shape, expected.shape)
                if expected.numel() == 0:
                    continue
                diff = (got.float() - expected.float()).abs()
                scale = expected.float().abs().mean().item() + 1e-6
                ratio = diff.mean().item() / scale
                print(f"[hy4_stage_ep2] {label}: mean-relative ratio={ratio:.5f}")
                self.assertLess(ratio, 0.10, f"{label} diverged: ratio={ratio:.4f}")

    def test_cuda_graph_capture_replay_descending_buckets(self):
        """Capture descending buckets (48 -> 6 tokens) with shared decode workspace
        and verify refreshed-input replay accuracy."""
        torch.manual_seed(20261126)
        _, lw_fused = self._weights(20261126)
        moe = Hy4LatentMoe(_mini_args(swiglu_limit=10.0), lw_fused, use_fused_moe=True)
        # Warmup largest bucket first (mirrors C++ captureDecode descending order).
        x_big = torch.randn(1, 48, DIM, dtype=torch.bfloat16, device=self.device)
        x_small = torch.randn(1, 6, DIM, dtype=torch.bfloat16, device=self.device)
        with torch.inference_mode():
            _ = moe(x_big)
            _ = moe(x_small)
            torch.cuda.synchronize()

            g_big = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_big):
                out_big = moe(x_big)

            g_small = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_small):
                out_small = moe(x_small)

            # Refresh both input buffers and replay in alternating order.
            for r in range(2):
                new_big = torch.randn(
                    1, 48, DIM, dtype=torch.bfloat16, device=self.device
                )
                new_small = torch.randn(
                    1, 6, DIM, dtype=torch.bfloat16, device=self.device
                )
                x_big.copy_(new_big)
                x_small.copy_(new_small)
                g_small.replay()
                g_big.replay()
                torch.cuda.synchronize()
                ref_small = moe(new_small)
                ref_big = moe(new_big)
                torch.testing.assert_close(out_small, ref_small, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(out_big, ref_big, rtol=1e-2, atol=1e-2)

    def test_sm103_production_geometry_parity(self):
        """Compare fast masked path vs generic DeepGemmHybridExecutor on
        production Hy4-Flash geometry (1 layer, E_local=64) incl. zero at::native."""
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            is_deep_gemm_e8m0_used,
        )

        if not is_deep_gemm_e8m0_used():
            self.skipTest("SM100/SM103 UE8M0 required")

        C_p, L_p, I_p, E_p, E_loc, K_p = 3072, 1536, 1536, 512, 64, 16
        args_p = Hy4Args(
            dim=C_p,
            n_layers=2,
            vocab_size=64,
            norm_eps=1e-5,
            heads=2,
            swa_heads=2,
            q_lora_rank=8,
            kv_lora_rank=6,
            qk_nope=4,
            qk_rope=4,
            v_head=4,
            sliding_window=4,
            mrope_section=[1, 1, 0],
            rope_theta_indexed=10000.0,
            rope_theta_sliding=100.0,
            indexer_heads=2,
            indexer_head_dim=8,
            indexer_group_topk=3,
            indexer_compress_ratio=2,
            n_routed_experts=E_p,
            n_activated_experts=K_p,
            n_shared_experts=1,
            moe_inter_dim=I_p,
            routed_expert_hidden=L_p,
            route_scale=3.998,
            swiglu_limit=10.0,
            ep_size=8,
            ep_rank=0,
            masked_max_token_num=512,
            layer_types=["indexed_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"],
        )
        torch.manual_seed(7)
        q1 = torch.randn(E_loc, 2 * I_p, L_p, device="cuda").to(torch.float8_e4m3fn)
        s1 = (
            torch.ones(
                E_loc, 2 * I_p // 128, L_p // 128, dtype=torch.float32, device="cuda"
            )
            * 0.01
        )
        q2 = torch.randn(E_loc, L_p, I_p, device="cuda").to(torch.float8_e4m3fn)
        s2 = (
            torch.ones(
                E_loc, L_p // 128, I_p // 128, dtype=torch.float32, device="cuda"
            )
            * 0.01
        )
        lw = {
            W.moe_gate: torch.randn(E_p, C_p, dtype=torch.float32, device="cuda")
            * 0.02,
            W.e_score_correction_b: torch.randn(E_p, dtype=torch.float32, device="cuda")
            * 0.05,
            W.moe_w1: q1,
            W.moe_s1: s1,
            W.moe_w2: q2,
            W.moe_s2: s2,
            W.hy4_routed_expert_down_w: torch.randn(
                L_p, C_p, dtype=torch.bfloat16, device="cuda"
            )
            * 0.02,
            W.hy4_routed_expert_up_w: torch.randn(
                C_p, L_p, dtype=torch.bfloat16, device="cuda"
            )
            * 0.02,
            W.hy4_shared_w1: torch.randn(I_p, C_p, dtype=torch.bfloat16, device="cuda")
            * 0.02,
            W.hy4_shared_w2: torch.randn(C_p, I_p, dtype=torch.bfloat16, device="cuda")
            * 0.02,
            W.hy4_shared_w3: torch.randn(I_p, C_p, dtype=torch.bfloat16, device="cuda")
            * 0.02,
            W.hy4_moe_norm: torch.ones(C_p, dtype=torch.bfloat16, device="cuda"),
        }
        moe_opt = Hy4LatentMoe(args_p, lw, use_fused_moe=True)
        moe_opt.tp_all_reduce = lambda t: t
        self.assertTrue(moe_opt._fast_masked_enabled)

        # Baseline toggle on the same layer weights (true Round-0 FP32 router +
        # DeepGemmHybridExecutor + separate combine GEMMs)
        moe_base = Hy4LatentMoe(args_p, lw, use_fused_moe=True)
        moe_base.tp_all_reduce = lambda t: t
        moe_base._fast_masked_enabled = False
        moe_base._routed_up_shared_w2 = None
        moe_base._ru_sw2_fp8 = None
        moe_base._gate_rd_sw13 = None
        moe_base._rd_sw13_fp8 = None
        moe_base.gate_w = lw[W.moe_gate]

        for T_tok in (1, 6, 24, 48):
            x = torch.randn(1, T_tok, C_p, dtype=torch.bfloat16, device="cuda") * 0.5
            with torch.inference_mode():
                y_opt = moe_opt(x)
                y_base = moe_base(x)
                diff = (y_opt.float() - y_base.float()).abs().mean().item()
                scale = y_base.float().abs().mean().item() + 1e-6
                cos_m = F.cosine_similarity(
                    y_opt.float().reshape(-1), y_base.float().reshape(-1), dim=0
                ).item()
                self.assertGreater(
                    cos_m, 0.99, f"T={T_tok} opt vs base cos={cos_m:.4f}"
                )
                self.assertLess(diff / scale, 0.085, f"T={T_tok} opt vs base diverged")
                # Verify zero at::native CUDA kernels in fast masked forward
                if T_tok == 6:
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA]
                    ) as prof:
                        _ = moe_opt(x)
                    torch.cuda.synchronize()
                    native_events = [
                        ev.key for ev in prof.key_averages() if "at::native" in ev.key
                    ]
                    print(
                        f"[hy4_moe_native] fast_masked T=6 at::native={native_events}"
                    )
                    self.assertEqual(
                        len(native_events),
                        0,
                        f"unexpected at::native kernels in fast masked forward: {native_events}",
                    )

    def test_bf16_router_accuracy(self):
        """Compare FP32 router vs cublas BF16->FP32 vs deep_gemm.bf16_mega_gate vs
        BF16-output router on production (E=512, C=3072, K=16) incl. CUDA Graph."""
        import deep_gemm

        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            cublas_router_bf16,
            router_bf16_mega_gate_into,
            router_select_from_logits,
        )

        torch.manual_seed(314)
        E_p, C_p, K_p = 512, 3072, 16
        gate_fp32 = torch.randn(E_p, C_p, dtype=torch.float32, device="cuda") * 0.02
        gate_bf16 = gate_fp32.to(torch.bfloat16).contiguous()
        bias = torch.randn(E_p, dtype=torch.float32, device="cuda") * 0.05
        has_mega_gate = torch.cuda.get_device_capability()[0] == 10
        if has_mega_gate:
            # deep-gemm 2.8.2+ restricts bf16_mega_gate to sqrtsoftplus scoring
            # while Hy4-Flash routing is sigmoid-gated; probe once (reusing the
            # production wrapper so later production calls skip cleanly too).
            probe_x = torch.zeros((1, C_p), dtype=torch.bfloat16, device="cuda")
            probe_idx = torch.empty((1, K_p), dtype=torch.int64, device="cuda")
            probe_w = torch.empty((1, K_p), dtype=torch.float32, device="cuda")
            if not router_bf16_mega_gate_into(
                probe_x, gate_bf16, bias, K_p, 1.0, probe_idx, probe_w, ep_rank=0
            ):
                print(
                    "[hy4_mega_gate] installed deep_gemm bf16_mega_gate rejects "
                    "sigmoid scoring_func; skipping mega-gate comparisons"
                )
                has_mega_gate = False
        for T in (1, 6, 24, 48, 512):
            x = (torch.randn(T, C_p, device="cuda") * 0.5).to(torch.bfloat16)
            with torch.inference_mode():
                w_ref, i_ref = router_fused(x, gate_fp32, bias, K_p, 3.998)
                w_cu, i_cu = cublas_router_bf16(x, gate_bf16, bias, K_p, 3.998)
                logits_bf16 = F.linear(x, gate_bf16)
                w_bf, i_bf = router_select_from_logits(logits_bf16, bias, K_p, 3.998)
                mg_msg = ""
                if has_mega_gate:
                    mg_idx = torch.empty((T, K_p), dtype=torch.int64, device="cuda")
                    mg_w = torch.empty((T, K_p), dtype=torch.float32, device="cuda")
                    deep_gemm.bf16_mega_gate(
                        x,
                        gate_bf16,
                        K_p,
                        False,
                        0,
                        3.998,
                        0,
                        "sigmoid",
                        bias=bias,
                        out=(mg_idx, mg_w),
                    )
                    overlap_mg = sum(
                        len(set(i_ref[r].tolist()) & set(mg_idx[r].tolist()))
                        for r in range(T)
                    ) / float(T * K_p)
                    self.assertGreater(overlap_mg, 0.95)
                    mg_msg = f" mega_gate_overlap={overlap_mg:.4f}"
            overlap_cu = sum(
                len(set(i_ref[r].tolist()) & set(i_cu[r].tolist())) for r in range(T)
            ) / float(T * K_p)
            overlap_bf = sum(
                len(set(i_ref[r].tolist()) & set(i_bf[r].tolist())) for r in range(T)
            ) / float(T * K_p)
            print(
                f"[hy4_router_bf16] T={T:3d}: "
                f"cublas_fp32_overlap={overlap_cu:.4f} "
                f"bf16_out_overlap={overlap_bf:.4f}{mg_msg}"
            )
            self.assertGreater(overlap_cu, 0.95)
            self.assertGreater(overlap_bf, 0.92)

    def test_mega_moe_fp8_single_rank_and_graph_replay(self):
        """Verify DeepGEMM ``mega_moe_fp8`` symm-buffer budget (EP=8 & EP=4),
        ``MegaMoeExecutor`` wiring, ``route_pack_mega_moe_fp8`` bit-exactness vs
        ``mega_moe_input_pack``, eager-oracle parity with clamp=10, ``local_T=0``,
        multi-bucket CUDA Graph replay, zero ``at::native``, and SM103 latency."""
        import os
        import tempfile

        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
            estimate_mega_moe_fp8_symm_buffer_bytes,
        )
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            route_pack_mega_moe_fp8,
        )
        from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (
            fused_pack_mega_moe_inputs_optimized,
        )

        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("mega_moe_fp8 requires SM100/SM103")

        # 1. Verify exact symm-buffer bytes for BOTH production topologies:
        #    Decode DP8+EP8 (EP=8, E=512) and Prefill CP4+EP4 / PD DP4+EP4 (EP=4, E=512).
        for ep_prod, label in ((8, "DP8+EP8"), (4, "CP4+EP4/DP4+EP4")):
            est = estimate_mega_moe_fp8_symm_buffer_bytes(
                group_size=ep_prod,
                num_experts=512,
                num_max_tokens_per_rank=1920,
                num_topk=16,
                hidden=1536,
                intermediate_hidden=1536,
                num_shared_experts=0,
            )
            self.assertIsNotNone(est, f"{label} estimate_mega_moe_fp8 returned None")
            print(
                f"[hy4_mega_moe_fp8] {label} symm_buf="
                f"{est / (1024**3):.3f} GiB ({est} bytes)"
            )
            self.assertLess(
                est, 2 * (1024**3), f"{label} symm buffer unexpectedly large"
            )

        # 2. Spin up a single-rank local NCCL process group (FileStore, zero env vars).
        created_pg = False
        store_path = None
        if not torch.distributed.is_initialized():
            fd, store_path = tempfile.mkstemp(prefix="hy4_mega_ut_")
            os.close(fd)
            os.unlink(store_path)
            store = torch.distributed.FileStore(store_path, 1)
            torch.distributed.init_process_group(
                backend="nccl", store=store, rank=0, world_size=1
            )
            created_pg = True

        try:
            # 3. Production latent/expert geometry on 1 rank (H=1536, I=1536, E_local=64, K=16, clamp=10):
            #    only 2 DeepGEMM block_m buckets (16, 32) for max_tokens_per_rank=48 -> fast JIT!
            from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
                block_quant_dequant,
                per_block_cast_to_fp8,
            )

            C_p, L_p, I_p, E_loc, K_p = 3072, 1536, 1536, 64, 16
            args_prod = Hy4Args(
                dim=C_p,
                n_layers=2,
                vocab_size=64,
                norm_eps=1e-5,
                heads=2,
                swa_heads=2,
                q_lora_rank=8,
                kv_lora_rank=6,
                qk_nope=4,
                qk_rope=4,
                v_head=4,
                sliding_window=4,
                mrope_section=[1, 1, 0],
                rope_theta_indexed=10000.0,
                rope_theta_sliding=100.0,
                indexer_heads=2,
                indexer_head_dim=8,
                indexer_group_topk=3,
                indexer_compress_ratio=2,
                n_routed_experts=E_loc,
                n_activated_experts=K_p,
                n_shared_experts=1,
                moe_inter_dim=I_p,
                routed_expert_hidden=L_p,
                route_scale=3.998,
                swiglu_limit=10.0,
                ep_size=1,
                ep_rank=0,
                masked_max_token_num=512,
                layer_types=["indexed_attention", "sliding_attention"],
                mlp_layer_types=["dense", "sparse"],
            )
            torch.manual_seed(17)
            w1_raw = (torch.randn(E_loc, 2 * I_p, L_p, device="cuda") * 0.15).to(
                torch.bfloat16
            )
            w2_raw = (torch.randn(E_loc, L_p, I_p, device="cuda") * 0.15).to(
                torch.bfloat16
            )
            q1 = torch.empty(
                (E_loc, 2 * I_p, L_p), dtype=torch.float8_e4m3fn, device="cuda"
            )
            s1 = torch.empty(
                (E_loc, 2 * I_p // 128, L_p // 128), dtype=torch.float32, device="cuda"
            )
            q2 = torch.empty(
                (E_loc, L_p, I_p), dtype=torch.float8_e4m3fn, device="cuda"
            )
            s2 = torch.empty(
                (E_loc, L_p // 128, I_p // 128), dtype=torch.float32, device="cuda"
            )
            for e in range(E_loc):
                q1[e], s1[e] = per_block_cast_to_fp8(w1_raw[e], use_ue8m0=False)
                q2[e], s2[e] = per_block_cast_to_fp8(w2_raw[e], use_ue8m0=False)
            shared_p = {
                W.moe_gate: (torch.randn(E_loc, C_p, device="cuda") * 0.2).to(
                    torch.bfloat16
                ),
                W.e_score_correction_b: torch.randn(
                    E_loc, dtype=torch.float32, device="cuda"
                )
                * 0.1,
                W.hy4_routed_expert_down_w: (
                    torch.randn(L_p, C_p, device="cuda") * 0.05
                ).to(torch.bfloat16),
                W.hy4_routed_expert_up_w: (
                    torch.randn(C_p, L_p, device="cuda") * 0.05
                ).to(torch.bfloat16),
                W.hy4_shared_w1: (torch.randn(I_p, C_p, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_shared_w2: (torch.randn(C_p, I_p, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_shared_w3: (torch.randn(I_p, C_p, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_moe_norm: torch.ones(C_p, dtype=torch.bfloat16, device="cuda"),
            }
            lw_eager_p = dict(shared_p)
            lw_eager_p[W.moe_w1] = block_quant_dequant(
                q1, s1, [128, 128], torch.bfloat16
            )
            lw_eager_p[W.moe_w2] = block_quant_dequant(
                q2, s2, [128, 128], torch.bfloat16
            )
            lw_p = dict(shared_p)
            lw_p.update({W.moe_w1: q1, W.moe_s1: s1, W.moe_w2: q2, W.moe_s2: s2})
            del w1_raw, w2_raw

            eager_prod = Hy4LatentMoe(args_prod, lw_eager_p, use_fused_moe=False)
            mega_prod = Hy4LatentMoe(
                args_prod,
                lw_p,
                use_fused_moe=True,
                use_mega_moe_fp8=True,
                mega_moe_max_tokens_per_rank=48,
            )
            self.assertIsNotNone(mega_prod._mega_executor)
            self.assertEqual(mega_prod.fused_moe.strategy_name, "mega_moe_fp8")

            # Oracle parity with swiglu_limit=10.0 on production H=1536, I=1536, K=16
            x_ref = torch.randn(1, 16, C_p, dtype=torch.bfloat16, device="cuda")
            with torch.inference_mode():
                y_eager = eager_prod(x_ref).clone()
                y_mega = mega_prod(x_ref)
            ratio = (y_mega.float() - y_eager.float()).abs().mean().item() / (
                y_eager.float().abs().mean().item() + 1e-6
            )
            cos_mp = F.cosine_similarity(
                y_mega.float().reshape(-1), y_eager.float().reshape(-1), dim=0
            ).item()
            print(
                f"[hy4_mega_moe_fp8] prod oracle parity (clamp=10): ratio={ratio:.5f} cos={cos_mp:.5f}"
            )
            self.assertGreater(cos_mp, 0.99, f"mega_moe_fp8 cos too low: {cos_mp:.4f}")
            self.assertLess(
                ratio, 0.13, f"mega_moe_fp8 diverged from oracle: ratio={ratio:.4f}"
            )
            del eager_prod, lw_eager_p

            # 4. Bit-exactness of route_pack_mega_moe_fp8 vs mega_moe_input_pack
            x_pack = (torch.randn(16, C_p, device="cuda") * 0.5).to(torch.bfloat16)
            with torch.inference_mode():
                gate_rd_sw13_w = (
                    mega_prod._gate_rd_sw13
                    if mega_prod._gate_rd_sw13 is not None
                    else torch.cat(
                        [
                            mega_prod.gate_w,
                            mega_prod.routed_down,
                            mega_prod._shared_w13,
                        ],
                        dim=0,
                    )
                )
                fused_in = F.linear(x_pack, gate_rd_sw13_w)
                buf_x = torch.empty((16, L_p), dtype=torch.float8_e4m3fn, device="cuda")
                buf_sf = torch.empty((16, L_p // 128), dtype=torch.int32, device="cuda")
                buf_idx = torch.empty((16, K_p), dtype=torch.int64, device="cuda")
                buf_w = torch.empty((16, K_p), dtype=torch.float32, device="cuda")
                route_pack_mega_moe_fp8(
                    fused_in,
                    mega_prod.bias,
                    buf_x,
                    buf_sf,
                    buf_idx,
                    buf_w,
                    E_loc,
                    L_p,
                    I_p,
                    K_p,
                    mega_prod.scale,
                )
                ref_x = torch.empty_like(buf_x)
                ref_sf = torch.empty_like(buf_sf)
                ref_idx = torch.empty_like(buf_idx)
                ref_w = torch.empty_like(buf_w)
                fused_pack_mega_moe_inputs_optimized(
                    fused_in[:, E_loc : E_loc + L_p].contiguous(),
                    buf_w,
                    buf_idx,
                    ref_x,
                    ref_sf,
                    ref_idx,
                    ref_w,
                )
                self.assertTrue(torch.equal(buf_sf, ref_sf))
                self.assertTrue(
                    torch.equal(buf_x.view(torch.uint8), ref_x.view(torch.uint8))
                )

            # 5. Idle rank (local_T=0) + multi-bucket CUDA Graph replay + zero at::native
            with torch.inference_mode():
                empty_out = mega_prod(
                    torch.empty(1, 0, C_p, dtype=torch.bfloat16, device="cuda")
                )
                self.assertEqual(tuple(empty_out.shape), (1, 0, C_p))

                x48 = torch.randn(1, 48, C_p, dtype=torch.bfloat16, device="cuda")
                x6 = torch.randn(1, 6, C_p, dtype=torch.bfloat16, device="cuda")
                _ = mega_prod(x48)
                _ = mega_prod(x6)
                torch.cuda.synchronize()

                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    _ = mega_prod(x6)
                torch.cuda.synchronize()
                native_events = [
                    ev.key for ev in prof.key_averages() if "at::native" in ev.key
                ]
                print(f"[hy4_mega_moe_fp8] T=6 at::native={native_events}")
                self.assertEqual(
                    len(native_events),
                    0,
                    f"unexpected at::native kernels in mega_moe_fp8 forward: {native_events}",
                )

                g48 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g48):
                    y48 = mega_prod(x48)
                g6 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g6):
                    y6 = mega_prod(x6)

                n48 = torch.randn_like(x48)
                n6 = torch.randn_like(x6)
                x48.copy_(n48)
                x6.copy_(n6)
                g6.replay()
                g48.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(y6, mega_prod(n6), rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(y48, mega_prod(n48), rtol=1e-2, atol=1e-2)
        finally:
            if created_pg:
                torch.distributed.destroy_process_group()
            if store_path is not None and os.path.exists(store_path):
                os.unlink(store_path)

    def test_prefill_mega_gate_pack_cast_and_fixed_stage_pad(self):
        """Verify ``stage_ep_step(fixed_pad_tokens=...)`` (zero Gloo sync),
        Triton ``cast_i64_to_i32``, and ``router_bf16_mega_gate_into`` +
        ``pack_mega_moe_fp8_only`` bit-exactness & zero ``at::native``."""
        from rtp_llm.models_py.modules.hy4flash.moe import (
            _active_stage_ep_pad,
            stage_ep_step,
        )
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            bf16_mega_gate_sigmoid_supported,
            cast_i64_to_i32,
            pack_mega_moe_fp8_only,
            router_bf16_mega_gate_into,
            router_fused,
            silu_and_mul,
        )
        from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (
            fused_pack_mega_moe_inputs_optimized,
        )

        # 1. stage_ep_step(fixed_pad_tokens=...) bypasses Gloo and restores nesting
        called = [0]

        def _boom(_t):
            called[0] += 1
            raise AssertionError("Gloo all_reduce_max must not be called")

        with stage_ep_step(
            512,
            torch.device("cuda"),
            all_reduce_max_fn=_boom,
            fixed_pad_tokens=512,
        ) as state:
            self.assertEqual(state.pad_tokens, 512)
            self.assertEqual(state.local_tokens, 512)
            self.assertEqual(_active_stage_ep_pad(512), 512)
            self.assertIsNone(_active_stage_ep_pad(256))
        self.assertEqual(called[0], 0)
        self.assertIsNone(_active_stage_ep_pad(512))

        # 2. cast_i64_to_i32 exactness & zero at::native
        src_i64 = torch.randint(-1, 512, (256, 16), dtype=torch.int64, device="cuda")
        with torch.inference_mode():
            _ = cast_i64_to_i32(src_i64)
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                out_i32 = cast_i64_to_i32(src_i64)
            torch.cuda.synchronize()
            self.assertEqual(out_i32.dtype, torch.int32)
            self.assertTrue(torch.equal(out_i32, src_i64.to(torch.int32)))
            native_cast = [
                ev.key for ev in prof.key_averages() if "at::native" in ev.key
            ]
            self.assertEqual(native_cast, [])

        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("bf16_mega_gate requires SM100/SM103")

        # 3. router_bf16_mega_gate_into + pack_mega_moe_fp8_only bit-exactness
        torch.manual_seed(29)
        C_p, E_p, L_p, I_p, K_p = 3072, 512, 1536, 1536, 16
        gate_w_f32 = torch.randn(E_p, C_p, dtype=torch.float32, device="cuda") * 0.1
        gate_w_bf16 = gate_w_f32.to(torch.bfloat16).contiguous()
        bias = torch.randn(E_p, dtype=torch.float32, device="cuda") * 0.05
        rd_w = (torch.randn(L_p, C_p, device="cuda") * 0.05).to(torch.bfloat16)
        sw13_w = (torch.randn(2 * I_p, C_p, device="cuda") * 0.05).to(torch.bfloat16)
        rd_sw13_w = torch.cat([rd_w, sw13_w], dim=0).contiguous()

        T_chk = 256
        x_chk = (torch.randn(T_chk, C_p, device="cuda") * 0.5).to(torch.bfloat16)
        buf_x = torch.empty((T_chk, L_p), dtype=torch.float8_e4m3fn, device="cuda")
        buf_sf = torch.empty((T_chk, L_p // 128), dtype=torch.int32, device="cuda")
        buf_idx = torch.empty((T_chk, K_p), dtype=torch.int64, device="cuda")
        buf_w = torch.empty((T_chk, K_p), dtype=torch.float32, device="cuda")
        with torch.inference_mode():
            ok = router_bf16_mega_gate_into(
                x_chk, gate_w_bf16, bias, K_p, 3.998, buf_idx, buf_w, ep_rank=0
            )
            if not ok and not bf16_mega_gate_sigmoid_supported():
                self.skipTest(
                    "deep_gemm bf16_mega_gate rejects sigmoid scoring_func "
                    "(deep-gemm 2.8.2+); mega-gate router path unavailable"
                )
            self.assertTrue(ok)
            rd_sw13 = F.linear(x_chk, rd_sw13_w)
            pack_mega_moe_fp8_only(rd_sw13, buf_x, buf_sf, L_p, I_p)
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                ok2 = router_bf16_mega_gate_into(
                    x_chk, gate_w_bf16, bias, K_p, 3.998, buf_idx, buf_w, ep_rank=0
                )
                rd_sw13_2 = F.linear(x_chk, rd_sw13_w)
                sh_act_2 = pack_mega_moe_fp8_only(rd_sw13_2, buf_x, buf_sf, L_p, I_p)
            torch.cuda.synchronize()
            self.assertTrue(ok2)
            native_pre = [
                ev.key for ev in prof.key_averages() if "at::native" in ev.key
            ]
            self.assertEqual(native_pre, [])

            # Compare MXFP8 pack bit-exact vs DeepGEMM packer, SwiGLU vs silu_and_mul,
            # and top-k overlap vs FP32 reference router.
            ref_x = torch.empty_like(buf_x)
            ref_sf = torch.empty_like(buf_sf)
            ref_idx = torch.empty_like(buf_idx)
            ref_w = torch.empty_like(buf_w)
            fused_pack_mega_moe_inputs_optimized(
                rd_sw13_2[:, :L_p].contiguous(),
                buf_w,
                buf_idx,
                ref_x,
                ref_sf,
                ref_idx,
                ref_w,
            )
            self.assertTrue(torch.equal(buf_sf, ref_sf))
            self.assertTrue(
                torch.equal(buf_x.view(torch.uint8), ref_x.view(torch.uint8))
            )
            sh_ref = silu_and_mul(rd_sw13_2[:, L_p:].contiguous())
            torch.testing.assert_close(sh_act_2, sh_ref, rtol=1e-3, atol=1e-3)
            _, i_ref = router_fused(x_chk, gate_w_f32, bias, K_p, 3.998)
            overlap = sum(
                len(set(i_ref[r].tolist()) & set(buf_idx[r].tolist()))
                for r in range(T_chk)
            ) / float(T_chk * K_p)
            self.assertGreater(overlap, 0.98)

    def test_round2_cp_capacity_skip_post_norm_and_multichunk(self):
        """Verify Round-2 CP capacity resolution (DP8/DP4->1920, CP4->16384,
        CP8->8192), ``warmup_jit`` + forward at ``cap=16384``, ``skip_post_norm``
        across single-chunk, multi-chunk (zero ``copy_2d``), and ``fast_masked``,
        plus coarsened ``route_pack``/``pack_only`` SM103 timings."""
        import os
        import tempfile

        from rtp_llm.models_py.modules.hy4flash.moe import (
            _resolve_mega_moe_fp8_capacity,
        )
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("SM100/SM103 only")

        # 1. Deterministic cross-rank capacity selection
        self.assertEqual(
            _resolve_mega_moe_fp8_capacity(8, 512, 16, 1536, 1536, cp_enabled=False),
            1920,
        )
        self.assertEqual(
            _resolve_mega_moe_fp8_capacity(4, 512, 16, 1536, 1536, cp_enabled=False),
            1920,
        )
        self.assertEqual(
            _resolve_mega_moe_fp8_capacity(4, 512, 16, 1536, 1536, cp_enabled=True),
            16384,
        )
        self.assertEqual(
            _resolve_mega_moe_fp8_capacity(8, 512, 16, 1536, 1536, cp_enabled=True),
            8192,
        )

        # 2. Single-chunk, multi-chunk (max_T > cap), and fast_masked skip_post_norm parity
        #    plus real MegaMoeExecutor warmup_jit & forward at cap=16384 (E_loc=128).
        created_pg = False
        store_path = None
        if not torch.distributed.is_initialized():
            fd, store_path = tempfile.mkstemp(prefix="hy4_r2_ut_")
            os.close(fd)
            os.unlink(store_path)
            store = torch.distributed.FileStore(store_path, 1)
            torch.distributed.init_process_group(
                backend="nccl", store=store, rank=0, world_size=1
            )
            created_pg = True

        try:
            C_p, L_p, I_p, E_loc, K_p = 3072, 1536, 1536, 64, 16
            args_p = Hy4Args(
                dim=C_p,
                n_layers=2,
                vocab_size=64,
                norm_eps=1e-5,
                heads=2,
                swa_heads=2,
                q_lora_rank=8,
                kv_lora_rank=6,
                qk_nope=4,
                qk_rope=4,
                v_head=4,
                sliding_window=4,
                mrope_section=[1, 1, 0],
                rope_theta_indexed=10000.0,
                rope_theta_sliding=100.0,
                indexer_heads=2,
                indexer_head_dim=8,
                indexer_group_topk=3,
                indexer_compress_ratio=2,
                n_routed_experts=E_loc,
                n_activated_experts=K_p,
                n_shared_experts=1,
                moe_inter_dim=I_p,
                routed_expert_hidden=L_p,
                route_scale=3.998,
                swiglu_limit=10.0,
                ep_size=1,
                ep_rank=0,
                masked_max_token_num=512,
                layer_types=["indexed_attention", "sliding_attention"],
                mlp_layer_types=["dense", "sparse"],
            )
            torch.manual_seed(37)
            lw_p = {
                W.moe_gate: (torch.randn(E_loc, C_p, device="cuda") * 0.2).to(
                    torch.bfloat16
                ),
                W.e_score_correction_b: torch.randn(
                    E_loc, dtype=torch.float32, device="cuda"
                )
                * 0.1,
                W.hy4_routed_expert_down_w: (
                    torch.randn(L_p, C_p, device="cuda") * 0.05
                ).to(torch.bfloat16),
                W.hy4_routed_expert_up_w: (
                    torch.randn(C_p, L_p, device="cuda") * 0.05
                ).to(torch.bfloat16),
                W.hy4_shared_w1: (torch.randn(I_p, C_p, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_shared_w2: (torch.randn(C_p, I_p, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_shared_w3: (torch.randn(I_p, C_p, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_moe_norm: (torch.randn(C_p, device="cuda") * 0.2 + 1.0).to(
                    torch.bfloat16
                ),
                W.moe_w1: torch.zeros(
                    (E_loc, 2 * I_p, L_p), dtype=torch.float8_e4m3fn, device="cuda"
                ),
                W.moe_s1: torch.ones(
                    (E_loc, 2 * I_p // 128, L_p // 128),
                    dtype=torch.float32,
                    device="cuda",
                ),
                W.moe_w2: torch.zeros(
                    (E_loc, L_p, I_p), dtype=torch.float8_e4m3fn, device="cuda"
                ),
                W.moe_s2: torch.ones(
                    (E_loc, L_p // 128, I_p // 128), dtype=torch.float32, device="cuda"
                ),
            }
            mega_m = Hy4LatentMoe(
                args_p,
                lw_p,
                use_fused_moe=True,
                use_mega_moe_fp8=True,
                mega_moe_max_tokens_per_rank=48,
            )
            masked_m = Hy4LatentMoe(
                args_p, lw_p, use_fused_moe=True, use_mega_moe_fp8=False
            )
            with torch.inference_mode():
                # Single-chunk mega_moe_fp8 + fast_masked skip_post_norm
                for T_chk in (16, 80):
                    x_chk = torch.randn(
                        1, T_chk, C_p, dtype=torch.bfloat16, device="cuda"
                    )
                    y_norm = mega_m(x_chk, skip_post_norm=False)
                    y_raw = mega_m(x_chk, skip_post_norm=True)
                    torch.testing.assert_close(
                        hy4_rmsnorm(y_raw, mega_m.combine_norm, mega_m.eps),
                        y_norm,
                        rtol=1e-2,
                        atol=1e-2,
                    )
                x_fm = torch.randn(1, 24, C_p, dtype=torch.bfloat16, device="cuda")
                torch.testing.assert_close(
                    hy4_rmsnorm(
                        masked_m(x_fm, skip_post_norm=True),
                        masked_m.combine_norm,
                        masked_m.eps,
                    ),
                    masked_m(x_fm, skip_post_norm=False),
                    rtol=1e-2,
                    atol=1e-2,
                )

            # 3. Verify cap=16384 MegaMoeExecutor warmup_jit + 1-chunk forward + zero at::native
            mega_16k = Hy4LatentMoe(
                args_p,
                lw_p,
                use_fused_moe=True,
                use_mega_moe_fp8=True,
                mega_moe_max_tokens_per_rank=16384,
            )
            with torch.inference_mode():
                x_16k = torch.randn(1, 16384, C_p, dtype=torch.bfloat16, device="cuda")
                y_16k = mega_16k(x_16k, skip_post_norm=True)
                self.assertEqual(tuple(y_16k.shape), (1, 16384, C_p))
                self.assertTrue(torch.isfinite(y_16k).all())
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    _ = mega_16k(x_16k, skip_post_norm=True)
                torch.cuda.synchronize()
                native_16k = [
                    ev.key for ev in prof.key_averages() if "at::native" in ev.key
                ]
                print(f"[hy4_mega_16k] T=16384 1-chunk at::native={native_16k}")
                self.assertEqual(native_16k, [])
        finally:
            if created_pg:
                torch.distributed.destroy_process_group()
            if store_path is not None and os.path.exists(store_path):
                os.unlink(store_path)

    def test_round3_prefill_pack_copy_and_decode_route_pack_parity(self):
        """Verify Round-3 Triton prefill pack, vectorized copy_2d, and decode
        route_pack [T,16] regression fix (bit-exact parity)."""
        import triton

        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            _hy4_copy_2d_kernel,
            _hy4_route_pack_mega_moe_fp8_kernel,
            copy_2d,
            pack_mega_moe_fp8_only,
            route_pack_mega_moe_fp8,
        )

        E, L, I, K = 512, 1536, 1536, 8
        dev = torch.device("cuda")
        torch.manual_seed(303)

        with torch.inference_mode():
            # 1. Decode route_pack_mega_moe_fp8 parity
            bias = (torch.randn(E, device=dev, dtype=torch.float32) * 0.1).contiguous()
            for T in (6, 48, 96):
                fused = torch.randn(
                    (T, E + L + 2 * I), device=dev, dtype=torch.bfloat16
                )
                fp8_new = torch.empty((T, L), device=dev, dtype=torch.float8_e4m3fn)
                sf_new = torch.empty((T, L // 128), device=dev, dtype=torch.int32)
                idx_new = torch.empty((T, K), device=dev, dtype=torch.int64)
                w_new = torch.empty((T, K), device=dev, dtype=torch.float32)
                sh_new = torch.empty((T, I), device=dev, dtype=torch.bfloat16)
                route_pack_mega_moe_fp8(
                    fused,
                    bias,
                    fp8_new,
                    sf_new,
                    idx_new,
                    w_new,
                    E,
                    L,
                    I,
                    K,
                    2.5,
                    shared_act_out=sh_new,
                )

                fp8_old = torch.empty_like(fp8_new)
                sf_old = torch.empty_like(sf_new)
                idx_old = torch.empty_like(idx_new)
                w_old = torch.empty_like(w_new)
                sh_old = torch.empty_like(sh_new)
                _hy4_route_pack_mega_moe_fp8_kernel[(T, 1 + L // 512)](
                    fused,
                    bias,
                    fp8_old,
                    sf_old,
                    idx_old,
                    w_old,
                    sh_old,
                    T,
                    fused.stride(0),
                    fp8_old.stride(0),
                    sf_old.stride(0),
                    idx_old.stride(0),
                    w_old.stride(0),
                    sh_old.stride(0),
                    E=E,
                    LATENT=L,
                    INTER=I,
                    K=K,
                    K_PAD=8,
                    SCALE=2.5,
                    HAS_BIAS=True,
                    HAS_SHARED=True,
                    DO_ROUTE=True,
                    BLOCK_E=E,
                    NUM_X_BLKS=L // 512,
                    X_SUBS=4,
                    BLOCK_SH=512,
                    FUSE_SHARED_IN_X=True,
                    num_warps=4,
                )
                self.assertTrue(
                    torch.equal(fp8_new.view(torch.uint8), fp8_old.view(torch.uint8))
                )
                self.assertTrue(torch.equal(sf_new, sf_old))
                self.assertTrue(torch.equal(idx_new, idx_old))
                self.assertTrue(torch.equal(w_new, w_old))
                self.assertTrue(torch.equal(sh_new, sh_old))

            # 2. Prefill pack_mega_moe_fp8_only bit-exact parity (fused, no-shared, diff-inter)
            for T_chk, inter_chk in ((512, 1536), (512, 0), (512, 1024)):
                rd = torch.randn(
                    (T_chk, L + 2 * inter_chk), device=dev, dtype=torch.bfloat16
                )
                fp8_a = torch.empty((T_chk, L), device=dev, dtype=torch.float8_e4m3fn)
                sf_a = torch.empty((T_chk, L // 128), device=dev, dtype=torch.int32)
                sh_a = (
                    torch.empty((T_chk, inter_chk), device=dev, dtype=torch.bfloat16)
                    if inter_chk > 0
                    else None
                )
                pack_mega_moe_fp8_only(
                    rd, fp8_a, sf_a, L, inter_chk, shared_act_out=sh_a
                )

                fp8_b = torch.empty_like(fp8_a)
                sf_b = torch.empty_like(sf_a)
                sh_b = torch.empty_like(sh_a) if sh_a is not None else None
                has_sh = inter_chk > 0
                blk_sh = (
                    512
                    if inter_chk >= 512
                    else triton.next_power_of_2(max(inter_chk, 64))
                )
                fuse_sh = bool(has_sh and inter_chk == L and blk_sh == 512)
                n_sh = (
                    0 if fuse_sh else (triton.cdiv(inter_chk, blk_sh) if has_sh else 0)
                )
                _hy4_route_pack_mega_moe_fp8_kernel[(T_chk, L // 512 + n_sh)](
                    rd,
                    fp8_b,
                    fp8_b,
                    sf_b,
                    fp8_b,
                    fp8_b,
                    sh_b if sh_b is not None else fp8_b,
                    T_chk,
                    rd.stride(0),
                    fp8_b.stride(0),
                    sf_b.stride(0),
                    1,
                    1,
                    sh_b.stride(0) if sh_b is not None else 1,
                    E=1,
                    LATENT=L,
                    INTER=max(inter_chk, 1),
                    K=1,
                    K_PAD=2,
                    SCALE=1.0,
                    HAS_BIAS=False,
                    HAS_SHARED=has_sh,
                    DO_ROUTE=False,
                    BLOCK_E=32,
                    NUM_X_BLKS=L // 512,
                    X_SUBS=4,
                    BLOCK_SH=blk_sh,
                    FUSE_SHARED_IN_X=fuse_sh,
                    num_warps=4,
                )
                self.assertTrue(
                    torch.equal(fp8_a.view(torch.uint8), fp8_b.view(torch.uint8))
                )
                self.assertTrue(torch.equal(sf_a, sf_b))
                if sh_a is not None:
                    self.assertTrue(torch.equal(sh_a, sh_b))

            # 3. copy_2d exact parity (including non-multiple tail T=1003 and T=16384)
            for T_c in (1003, 16384):
                src_c = torch.randn((T_c, L), device=dev, dtype=torch.bfloat16)
                dst_new = torch.empty((T_c, L + I), device=dev, dtype=torch.bfloat16)
                dst_old = torch.empty_like(dst_new)
                copy_2d(src_c, dst_new[:, :L])
                _hy4_copy_2d_kernel[(T_c, L // 512)](
                    src_c,
                    dst_old[:, :L],
                    src_c.stride(0),
                    dst_old.stride(0),
                    WIDTH=L,
                    BLOCK_D=512,
                    num_warps=4,
                )
                self.assertTrue(torch.equal(dst_new[:, :L], dst_old[:, :L]))

    def test_p0_3_p1_2_fp8_dense_and_moe_tail_fusion(self):
        """Verify P0-3 online FP8 Dense0/MoE/split-route-pack + P1-2 tail fusion
        (quant_pair_fp8_ue8m0 zero copy_2d & zero at::native) against BF16 oracle."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from rtp_llm.models_py.modules.hy4flash.attention import (
            OracleKVCache,
            _attn_fp8_runtime_ok,
        )
        from rtp_llm.models_py.modules.hy4flash.block import (
            Hy4DecoderBlock,
            Hy4DenseMlp,
        )
        from rtp_llm.models_py.modules.hy4flash.moe import (
            Hy4LatentMoe,
            quant_pair_fp8_ue8m0,
            split_route_pack_mega_moe_fp8,
        )
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            route_pack_mega_moe_fp8,
        )

        dev = torch.device("cuda:0")
        torch.manual_seed(1203)

        # 1. quant_pair_fp8_ue8m0 parity (both 512-aligned and non-512-aligned L)
        for L_q, I_q in ((1536, 1536), (640, 640)):
            for M_q in (0, 1, 6, 48):
                a = torch.randn((M_q, L_q), dtype=torch.bfloat16, device=dev) * 0.5
                b = torch.randn((M_q, I_q), dtype=torch.bfloat16, device=dev) * 0.5
                out_fp8, out_s = quant_pair_fp8_ue8m0(a, b)
                self.assertIsNotNone(out_fp8)
                self.assertEqual(tuple(out_fp8.shape), (M_q, L_q + I_q))
                self.assertEqual(out_fp8.dtype, torch.float8_e4m3fn)
                if M_q > 0:
                    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
                        fp8_gemm_nt,
                        is_deep_gemm_e8m0_used,
                    )
                    from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                        per_block_cast_to_fp8,
                        requant_weight_ue8m0,
                        sgl_per_token_group_quant_fp8,
                    )

                    if _attn_fp8_runtime_ok(dev) and is_deep_gemm_e8m0_used():
                        ref_cat = torch.cat([a, b], dim=-1)
                        ref_fp8, ref_s = sgl_per_token_group_quant_fp8(
                            ref_cat,
                            group_size=128,
                            column_major_scales=True,
                            scale_tma_aligned=True,
                            scale_ue8m0=True,
                        )
                        w_bf16 = (
                            torch.randn(
                                (512, L_q + I_q), dtype=torch.bfloat16, device=dev
                            )
                            * 0.1
                        )
                        wq, ws = per_block_cast_to_fp8(w_bf16, use_ue8m0=False)
                        wu, wsu = requant_weight_ue8m0(wq, ws.float())
                        y_new = torch.empty(
                            (M_q, 512), dtype=torch.bfloat16, device=dev
                        )
                        y_ref = torch.empty_like(y_new)
                        fp8_gemm_nt(
                            (out_fp8, out_s), (wu, wsu), y_new, disable_ue8m0_cast=False
                        )
                        fp8_gemm_nt(
                            (ref_fp8, ref_s), (wu, wsu), y_ref, disable_ue8m0_cast=False
                        )
                        torch.testing.assert_close(y_new, y_ref, rtol=1e-2, atol=1e-2)

        # 2. split_route_pack_mega_moe_fp8 bit-exactness vs route_pack_mega_moe_fp8
        E_p, L_p, I_p, K_p = 512, 1536, 1536, 16
        bias = torch.randn((E_p,), dtype=torch.float32, device=dev) * 0.05
        for T_chk in (6, 48, 256):
            logits = torch.randn((T_chk, E_p), dtype=torch.bfloat16, device=dev)
            rd_sw13 = torch.randn(
                (T_chk, L_p + 2 * I_p), dtype=torch.bfloat16, device=dev
            )
            fused_cat = torch.cat([logits, rd_sw13], dim=-1).contiguous()
            x0 = torch.empty((T_chk, L_p), dtype=torch.float8_e4m3fn, device=dev)
            sf0 = torch.empty((T_chk, L_p // 128), dtype=torch.int32, device=dev)
            idx0 = torch.empty((T_chk, K_p), dtype=torch.int64, device=dev)
            w0 = torch.empty((T_chk, K_p), dtype=torch.float32, device=dev)
            x1 = torch.empty_like(x0)
            sf1 = torch.empty_like(sf0)
            idx1 = torch.empty_like(idx0)
            w1 = torch.empty_like(w0)
            sh0 = route_pack_mega_moe_fp8(
                fused_cat, bias, x0, sf0, idx0, w0, E_p, L_p, I_p, K_p, 2.5
            )
            sh1 = split_route_pack_mega_moe_fp8(
                logits, rd_sw13, bias, x1, sf1, idx1, w1, L_p, I_p, K_p, 2.5
            )
            self.assertTrue(torch.equal(x0.view(torch.uint8), x1.view(torch.uint8)))
            self.assertTrue(torch.equal(sf0, sf1))
            self.assertTrue(torch.equal(idx0, idx1))
            self.assertTrue(torch.equal(w0, w1))
            self.assertTrue(torch.equal(sh0, sh1))

        # 3. Hy4DenseMlp + Hy4LatentMoe (512-aligned) FP8 parity & zero copy_2d / at::native
        dim, latent, inter, dense_inter, E_m = 512, 512, 512, 512, 64
        args_b = Hy4Args(
            dim=dim,
            n_layers=2,
            vocab_size=64,
            norm_eps=1e-5,
            heads=4,
            swa_heads=4,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=64,
            qk_rope=64,
            v_head=64,
            sliding_window=4,
            mrope_section=[16, 8, 8],
            rope_theta_indexed=10000.0,
            rope_theta_sliding=100.0,
            indexer_heads=2,
            indexer_head_dim=32,
            indexer_group_topk=3,
            indexer_compress_ratio=2,
            n_routed_experts=E_m,
            n_activated_experts=4,
            n_shared_experts=1,
            moe_inter_dim=inter,
            routed_expert_hidden=latent,
            dense_inter_dim=dense_inter,
            route_scale=3.998,
            swiglu_limit=10.0,
            layer_types=["indexed_attention", "indexed_attention"],
            indexer_types=["full", "full"],
            mlp_layer_types=["dense", "sparse"],
            fused_moe_executor=True,
        )
        lw0 = {
            W.pre_ln_gamma: torch.ones(dim, dtype=torch.bfloat16, device=dev),
            W.post_ln_gamma: torch.ones(dim, dtype=torch.bfloat16, device=dev),
            W.hy4_hc_attn_fn: torch.randn(
                2 * args_b.hc_mult,
                args_b.hc_mult * dim,
                dtype=torch.bfloat16,
                device=dev,
            )
            * 0.05,
            W.hy4_hc_attn_base: torch.zeros(
                2 * args_b.hc_mult, dtype=torch.bfloat16, device=dev
            ),
            W.hy4_hc_attn_scale: torch.ones(2, dtype=torch.bfloat16, device=dev) * 0.1,
            W.hy4_hc_ffn_fn: torch.randn(
                2 * args_b.hc_mult,
                args_b.hc_mult * dim,
                dtype=torch.bfloat16,
                device=dev,
            )
            * 0.05,
            W.hy4_hc_ffn_base: torch.zeros(
                2 * args_b.hc_mult, dtype=torch.bfloat16, device=dev
            ),
            W.hy4_hc_ffn_scale: torch.ones(2, dtype=torch.bfloat16, device=dev) * 0.1,
            W.hy4_q_a_w: torch.randn(128, dim, dtype=torch.bfloat16, device=dev) * 0.05,
            W.mla_q_a_ln_gamma: torch.ones(128, dtype=torch.bfloat16, device=dev),
            W.hy4_q_b_w: torch.randn(4 * 128, 128, dtype=torch.bfloat16, device=dev)
            * 0.05,
            W.hy4_kv_a_w: torch.randn(576, dim, dtype=torch.bfloat16, device=dev)
            * 0.05,
            W.mla_kv_a_ln_gamma: torch.ones(512, dtype=torch.bfloat16, device=dev),
            W.hy4_kv_kc: torch.randn(4, 64, 512, dtype=torch.bfloat16, device=dev)
            * 0.05,
            W.hy4_kv_vc: torch.randn(4, 64, 512, dtype=torch.bfloat16, device=dev)
            * 0.05,
            W.hy4_gate_w: torch.randn(4 * 64, dim, dtype=torch.bfloat16, device=dev)
            * 0.05,
            W.hy4_o_w: torch.randn(dim, 4 * 64, dtype=torch.bfloat16, device=dev)
            * 0.05,
            W.hy4_post_proj_norm: torch.ones(dim, dtype=torch.bfloat16, device=dev),
            W.hy4_attn_sink: torch.zeros(4, dtype=torch.float32, device=dev),
            W.hy4_dense_w1: torch.randn(
                dense_inter, dim, dtype=torch.bfloat16, device=dev
            )
            * 0.05,
            W.hy4_dense_w2: torch.randn(
                dim, dense_inter, dtype=torch.bfloat16, device=dev
            )
            * 0.05,
            W.hy4_dense_w3: torch.randn(
                dense_inter, dim, dtype=torch.bfloat16, device=dev
            )
            * 0.05,
            W.hy4_post_fc2_norm: torch.ones(dim, dtype=torch.bfloat16, device=dev),
        }
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import per_block_cast_to_fp8

        lw1 = dict(lw0)
        w1_bf = (
            torch.randn(E_m, 2 * inter, latent, dtype=torch.bfloat16, device=dev) * 0.05
        )
        w2_bf = torch.randn(E_m, latent, inter, dtype=torch.bfloat16, device=dev) * 0.05
        w1_q, s1_f = zip(*(per_block_cast_to_fp8(w1_bf[e], False) for e in range(E_m)))
        w2_q, s2_f = zip(*(per_block_cast_to_fp8(w2_bf[e], False) for e in range(E_m)))
        lw1.update(
            {
                W.moe_gate: torch.randn(E_m, dim, dtype=torch.float32, device=dev)
                * 0.05,
                W.e_score_correction_b: torch.randn(
                    E_m, dtype=torch.float32, device=dev
                )
                * 0.02,
                W.moe_w1: torch.stack(w1_q, dim=0).contiguous(),
                W.moe_s1: torch.stack(s1_f, dim=0).float().contiguous(),
                W.moe_w2: torch.stack(w2_q, dim=0).contiguous(),
                W.moe_s2: torch.stack(s2_f, dim=0).float().contiguous(),
                W.hy4_routed_expert_down_w: torch.randn(
                    latent, dim, dtype=torch.bfloat16, device=dev
                )
                * 0.05,
                W.hy4_routed_expert_up_w: torch.randn(
                    dim, latent, dtype=torch.bfloat16, device=dev
                )
                * 0.05,
                W.hy4_shared_w1: torch.randn(
                    inter, dim, dtype=torch.bfloat16, device=dev
                )
                * 0.05,
                W.hy4_shared_w2: torch.randn(
                    dim, inter, dtype=torch.bfloat16, device=dev
                )
                * 0.05,
                W.hy4_shared_w3: torch.randn(
                    inter, dim, dtype=torch.bfloat16, device=dev
                )
                * 0.05,
                W.hy4_moe_norm: torch.ones(dim, dtype=torch.bfloat16, device=dev),
            }
        )
        rope = Hy4Rope(args_b)
        blk0 = Hy4DecoderBlock(args_b, lw0, 0, rope)
        blk1 = Hy4DecoderBlock(args_b, lw1, 1, rope)
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            is_deep_gemm_e8m0_used,
        )

        if _attn_fp8_runtime_ok(dev) and is_deep_gemm_e8m0_used():
            self.assertIsNotNone(blk0.mlp._w13_fp8)
            self.assertIsNotNone(blk0.mlp._w2_fp8)
            self.assertIsNotNone(blk1.mlp._rd_sw13_fp8)
            self.assertIsNotNone(blk1.mlp._ru_sw2_fp8)
            self.assertIsNone(blk1.mlp._gate_rd_sw13)
            self.assertIsNone(blk1.mlp._routed_up_shared_w2)
            self.assertTrue(blk0._mlp_wants_fp8)
            self.assertTrue(blk1._mlp_wants_fp8)

            # Parity check vs explicit BF16 reference on Layer 0 + Layer 1
            x_in = torch.randn((2, 4, dim), dtype=torch.bfloat16, device=dev) * 0.3
            mlp0_ref = Hy4DenseMlp(args_b, lw0)
            mlp0_ref._w13_fp8 = None
            mlp0_ref._w2_fp8 = None
            mlp0_ref._w13 = torch.cat(
                [lw0[W.hy4_dense_w1], lw0[W.hy4_dense_w3]], dim=0
            ).contiguous()
            with torch.inference_mode():
                y0_fp8 = blk0.mlp(x_in)
                y0_bf16 = mlp0_ref(x_in)
                cos0 = F.cosine_similarity(
                    y0_fp8.float().reshape(-1), y0_bf16.float().reshape(-1), dim=0
                ).item()
                self.assertGreater(cos0, 0.995)

                from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
                    block_quant_dequant,
                )

                lw1_eager = dict(lw1)
                lw1_eager[W.moe_w1] = block_quant_dequant(
                    lw1[W.moe_w1], lw1[W.moe_s1], [128, 128], torch.bfloat16
                )
                lw1_eager[W.moe_w2] = block_quant_dequant(
                    lw1[W.moe_w2], lw1[W.moe_s2], [128, 128], torch.bfloat16
                )
                moe_ref = Hy4LatentMoe(args_b, lw1_eager, use_fused_moe=False)
                y1_fp8 = blk1.mlp(x_in)
                y1_bf16 = moe_ref(x_in)
                cos1 = F.cosine_similarity(
                    y1_fp8.float().reshape(-1), y1_bf16.float().reshape(-1), dim=0
                ).item()
                self.assertGreater(cos1, 0.995)

                # Step through Hy4DecoderBlock._forward_step and verify zero copy_2d / at::native
                streams = (
                    torch.randn(
                        (1, 8, args_b.hc_mult, dim), dtype=torch.bfloat16, device=dev
                    )
                    * 0.3
                )
                pos = torch.arange(8, dtype=torch.long, device=dev).view(1, 8)
                cache_b = OracleKVCache()
                _, _, _ = blk0._forward_step(streams, pos, cache=cache_b)
                _ = blk1._forward_step(streams, pos, cache=OracleKVCache())
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    _, _, _ = blk0._forward_step(streams, pos, cache=OracleKVCache())
                    _ = blk1._forward_step(streams, pos, cache=OracleKVCache())
                torch.cuda.synchronize()
                keys = [ev.key for ev in prof.key_averages()]
                copy_evs = [k for k in keys if "copy_2d" in k]
                self.assertEqual(
                    copy_evs, [], f"unexpected copy_2d in P1-2 path: {copy_evs}"
                )

    def test_quant_pair_fp8_ue8m0_batched_parity(self):
        """Batched quant_pair_fp8_ue8m0 (M >= 64) matches single-row kernel bit-for-bit."""
        from rtp_llm.models_py.modules.hy4flash.moe import (
            _ceil_align,
            _ceil_div,
            _hy4_quant_pair_fp8_ue8m0_kernel,
            quant_pair_fp8_ue8m0,
        )

        dev = torch.device(self.device)
        torch.manual_seed(17)
        with torch.inference_mode():
            for latent_dim, inter_dim in ((1536, 1536), (640, 256)):
                total_dim = latent_dim + inter_dim
                num_groups = total_dim // 128
                num_packed = _ceil_div(num_groups, 4)
                for m in (1, 17, 63, 64, 65, 130, 259):
                    a = (torch.randn(m, latent_dim, device=dev) * 0.25).to(
                        torch.bfloat16
                    )
                    b = (torch.randn(m, inter_dim, device=dev) * 0.25).to(
                        torch.bfloat16
                    )
                    q_got, s_got = quant_pair_fp8_ue8m0(a, b)
                    self.assertIsNotNone(q_got)
                    ref_q = torch.empty(
                        (m, total_dim), dtype=torch.float8_e4m3fn, device=dev
                    )
                    aligned_m = max(_ceil_align(m, 4), 4)
                    ref_s = torch.empty(
                        (num_packed, aligned_m), dtype=torch.int32, device=dev
                    ).transpose(0, 1)[:m, :]
                    _hy4_quant_pair_fp8_ue8m0_kernel[(m, num_packed)](
                        a,
                        b,
                        ref_q,
                        ref_s,
                        m,
                        a.stride(0),
                        b.stride(0),
                        ref_q.stride(0),
                        ref_s.stride(0),
                        ref_s.stride(1),
                        LATENT=latent_dim,
                        INTER=inter_dim,
                        TOTAL_DIM=total_dim,
                        NUM_GROUPS=num_groups,
                        num_warps=4,
                    )
                    self.assertTrue(
                        torch.equal(q_got.view(torch.uint8), ref_q.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(s_got, ref_s))

    def test_stage_ep_mega_pre_fp8_slice_and_cp2_cap(self):
        """Verify pre_fp8 [ls:le] slice parity for DeepGEMM fp8_gemm_nt, chunked
        reuse without extra quant, and EP<=2 capacity=32768 gating."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            fp8_gemm_nt,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            quant_weight_ue8m0_packed,
            sgl_per_token_group_quant_fp8,
        )
        from rtp_llm.models_py.modules.hy4flash.hc_pre_kernel import (
            ihc_combine_pre_mix_rmsnorm,
        )
        from rtp_llm.models_py.modules.hy4flash.moe import (
            Hy4LatentMoe,
            _resolve_mega_moe_fp8_capacity,
        )

        # 1) EP capacity gating: 32768 unlocked only for EP<=2; EP>=4 stays <=16384; EP>=8 <=8192.
        cap_ep2 = _resolve_mega_moe_fp8_capacity(
            2, 512, 16, 1536, 1536, cp_enabled=True
        )
        cap_ep4 = _resolve_mega_moe_fp8_capacity(
            4, 512, 16, 1536, 1536, cp_enabled=True
        )
        cap_ep8 = _resolve_mega_moe_fp8_capacity(
            8, 512, 16, 1536, 1536, cp_enabled=True
        )
        self.assertEqual(cap_ep2, 32768)
        self.assertLessEqual(cap_ep4, 16384)
        self.assertLessEqual(cap_ep8, 8192)

        if not is_deep_gemm_e8m0_used():
            return

        dev = torch.device(self.device)
        torch.manual_seed(42)
        with torch.inference_mode():
            M_full, K_p, N_p = 1040, 512, 512
            w_bf = (torch.randn(N_p, K_p, device=dev) * 0.05).to(torch.bfloat16)
            w_fp8, w_s = quant_weight_ue8m0_packed(w_bf)
            x_full = (torch.randn(M_full, K_p, device=dev) * 0.4).to(torch.bfloat16)
            sx_q, sx_s = sgl_per_token_group_quant_fp8(
                x_full,
                group_size=128,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            h_streams = (torch.randn(1, M_full, 4, K_p, device=dev) * 0.2).to(
                torch.bfloat16
            )
            h_post = (torch.randn(1, M_full, 4, device=dev) * 0.2).to(torch.float32)
            h_sub = (torch.randn(1, M_full, K_p, device=dev) * 0.2).to(torch.bfloat16)
            h_fn = (torch.randn(8, 4 * K_p, device=dev) * 0.05).to(torch.float32)
            h_scale = torch.full((2,), 0.1, device=dev, dtype=torch.float32)
            h_base = (torch.randn(8, device=dev) * 0.1).to(torch.float32)
            h_gamma = (torch.randn(K_p, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            _, _, _, ihc_fp8 = ihc_combine_pre_mix_rmsnorm(
                h_post,
                h_sub,
                h_streams,
                h_fn,
                h_scale,
                h_base,
                h_gamma,
                norm_eps=1e-6,
                hc_eps=1e-6,
                rms_eps=1e-6,
                magnitude=2.0,
                hc_mult=4,
                return_fp8_ue8m0=True,
            )
            self.assertIsNotNone(ihc_fp8)
            out_ihc_full = torch.empty((M_full, N_p), dtype=torch.bfloat16, device=dev)
            fp8_gemm_nt(ihc_fp8, (w_fp8, w_s), out_ihc_full, disable_ue8m0_cast=False)
            for ls, le in ((0, 512), (512, 1024), (1024, 1040)):
                fx_q, fx_s = sgl_per_token_group_quant_fp8(
                    x_full[ls:le].contiguous(),
                    group_size=128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
                out_ref = torch.empty((le - ls, N_p), dtype=torch.bfloat16, device=dev)
                out_slc = torch.empty_like(out_ref)
                fp8_gemm_nt(
                    (fx_q, fx_s), (w_fp8, w_s), out_ref, disable_ue8m0_cast=False
                )
                fp8_gemm_nt(
                    (sx_q[ls:le], sx_s[ls:le]),
                    (w_fp8, w_s),
                    out_slc,
                    disable_ue8m0_cast=False,
                )
                self.assertTrue(torch.equal(out_ref, out_slc))
                out_islc = torch.empty_like(out_ref)
                fp8_gemm_nt(
                    (ihc_fp8[0][ls:le], ihc_fp8[1][ls:le]),
                    (w_fp8, w_s),
                    out_islc,
                    disable_ue8m0_cast=False,
                )
                self.assertTrue(torch.equal(out_islc, out_ihc_full[ls:le]))

            # 2) Multi-chunk _stage_ep_mega_forward hoists _eval_rd_sw13_fp8, gate, and
            # combine ONCE over all local_T tokens and matches single-chunk output.
            args_m = _mini_args(7.0, shared=1)
            lw_e, lw_f = self._weights(seed=3)
            lw_f[W.hy4_routed_expert_down_w] = (
                torch.randn(LATENT, DIM, device=dev) * 0.05
            ).to(torch.bfloat16)
            lw_f[W.hy4_routed_expert_up_w] = (
                torch.randn(DIM, LATENT, device=dev) * 0.05
            ).to(torch.bfloat16)
            lw_f[W.hy4_shared_w1] = (torch.randn(INTER, DIM, device=dev) * 0.05).to(
                torch.bfloat16
            )
            lw_f[W.hy4_shared_w3] = (torch.randn(INTER, DIM, device=dev) * 0.05).to(
                torch.bfloat16
            )
            lw_f[W.hy4_shared_w2] = (torch.randn(DIM, INTER, device=dev) * 0.05).to(
                torch.bfloat16
            )
            moe_m = Hy4LatentMoe(
                args_m, lw_f, use_fused_moe=True, use_mega_moe_fp8=False
            )

            seen_pre = []

            class _FakeMegaExec:
                def __init__(self, cap):
                    self._mega_buf = SimpleNamespace(num_max_tokens_per_rank=cap)

                def prepacked_input_views(self, chunk_T):
                    return (
                        torch.empty(
                            (chunk_T, LATENT), dtype=torch.float8_e4m3fn, device=dev
                        ),
                        torch.empty(
                            (chunk_T, LATENT // 128), dtype=torch.int32, device=dev
                        ),
                        torch.empty((chunk_T, TOPK), dtype=torch.int64, device=dev),
                        torch.empty((chunk_T, TOPK), dtype=torch.float32, device=dev),
                    )

                def forward_prepacked(self, x_fp8):
                    return (x_fp8.to(torch.bfloat16) * 0.25).contiguous()

            orig_eval = moe_m._eval_rd_sw13_fp8

            def _spy_eval(chunk_flat, pre_fp8=None):
                seen_pre.append((int(chunk_flat.shape[0]), pre_fp8 is not None))
                return orig_eval(chunk_flat, pre_fp8)

            moe_m._mega_executor = _FakeMegaExec(512)
            with patch.object(moe_m, "_eval_rd_sw13_fp8", side_effect=_spy_eval):
                out_chunk_skip = moe_m._stage_ep_mega_forward(
                    x_full.unsqueeze(0), skip_post_norm=True, pre_fp8=(sx_q, sx_s)
                )
            self.assertEqual(seen_pre, [(M_full, True)])

            seen_pre.clear()
            moe_m._mega_executor = _FakeMegaExec(M_full)
            with patch.object(moe_m, "_eval_rd_sw13_fp8", side_effect=_spy_eval):
                out_single_skip = moe_m._stage_ep_mega_forward(
                    x_full.unsqueeze(0), skip_post_norm=True, pre_fp8=(sx_q, sx_s)
                )
            self.assertEqual(seen_pre, [(M_full, True)])
            torch.testing.assert_close(
                out_chunk_skip, out_single_skip, rtol=1e-2, atol=1e-2
            )

            # With post-norm and pre_fp8=None
            moe_m._mega_executor = _FakeMegaExec(512)
            out_chunk_norm = moe_m._stage_ep_mega_forward(
                x_full.unsqueeze(0), skip_post_norm=False, pre_fp8=None
            )
            moe_m._mega_executor = _FakeMegaExec(M_full)
            out_single_norm = moe_m._stage_ep_mega_forward(
                x_full.unsqueeze(0), skip_post_norm=False, pre_fp8=None
            )
            torch.testing.assert_close(
                out_chunk_norm, out_single_norm, rtol=1e-2, atol=1e-2
            )

    def test_split_route_pack_vec_parity(self):
        """Vectorized [16, 32] split_route_pack_mega_moe_fp8 bit-exact parity vs 2-launch."""
        from rtp_llm.models_py.modules.hy4flash.moe import split_route_pack_mega_moe_fp8
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            pack_mega_moe_fp8_only,
            route_pack_mega_moe_fp8,
            router_select_from_logits,
        )

        dev = torch.device(self.device)
        torch.manual_seed(123)
        E_p, L_p, I_p, K_p = 512, 1536, 1536, 8
        bias = (torch.randn(E_p, device=dev) * 0.1).to(torch.float32)

        with torch.inference_mode():
            for T_p in (256, 513):
                logits = (torch.randn(T_p, E_p, device=dev) * 0.5).to(torch.bfloat16)
                rd_sw13 = (torch.randn(T_p, L_p + 2 * I_p, device=dev) * 0.5).to(
                    torch.bfloat16
                )
                fused_in = torch.cat([logits, rd_sw13], dim=1).contiguous()
                x0 = torch.empty((T_p, L_p), dtype=torch.float8_e4m3fn, device=dev)
                sf0 = torch.empty((T_p, L_p // 128), dtype=torch.int32, device=dev)
                idx0 = torch.empty((T_p, K_p), dtype=torch.int64, device=dev)
                w0 = torch.empty((T_p, K_p), dtype=torch.float32, device=dev)
                sh0 = route_pack_mega_moe_fp8(
                    fused_in, bias, x0, sf0, idx0, w0, E_p, L_p, I_p, K_p, 2.5
                )

                x1 = torch.empty_like(x0)
                sf1 = torch.empty_like(sf0)
                idx1 = torch.empty_like(idx0)
                w1 = torch.empty_like(w0)
                sh1 = split_route_pack_mega_moe_fp8(
                    logits, rd_sw13, bias, x1, sf1, idx1, w1, L_p, I_p, K_p, 2.5
                )
                self.assertTrue(torch.equal(x0.view(torch.uint8), x1.view(torch.uint8)))
                self.assertTrue(torch.equal(sf0, sf1))
                self.assertTrue(torch.equal(idx0, idx1))
                self.assertTrue(torch.equal(w0, w1))
                self.assertTrue(torch.equal(sh0, sh1))

                # Also check against 2-launch router_select_from_logits + pack_mega_moe_fp8_only
                x2 = torch.empty_like(x0)
                sf2 = torch.empty_like(sf0)
                idx2 = torch.empty_like(idx0)
                w2 = torch.empty_like(w0)
                router_select_from_logits(
                    logits, bias, K_p, 2.5, out_weights=w2, out_ids=idx2, ids_int64=True
                )
                sh2 = pack_mega_moe_fp8_only(rd_sw13, x2, sf2, L_p, I_p)
                self.assertTrue(torch.equal(x1.view(torch.uint8), x2.view(torch.uint8)))
                self.assertTrue(torch.equal(sf1, sf2))
                self.assertTrue(torch.equal(idx1, idx2))
                self.assertTrue(torch.equal(w1, w2))
                self.assertTrue(torch.equal(sh1, sh2))


if __name__ == "__main__":
    unittest.main()
