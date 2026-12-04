import unittest
import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.moe import Hy4LatentMoe
from rtp_llm.models_py.modules.hy4flash.router_kernels import (_can_use_router, router_fused,)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (_mini_args as _base_mini_args)
from rtp_llm.utils.model_weight import W
torch.manual_seed(0)
E = 8
DIM = 512  # full-width hidden (router + projections + shared expert)
INTER = 256  # per-half expert intermediate — must be a 128 multiple
LATENT = 512  # latent expert width — 128 multiple AND 512 multiple
TOPK = 2
def _mini_args(swiglu_limit: float, shared: int = 1) -> Hy4Args:
    return _base_mini_args(dim=DIM, n_layers=2, vocab_size=64, swa_heads=2, n_routed_experts=E,
        n_activated_experts=TOPK, n_shared_experts=shared, moe_inter_dim=INTER, routed_expert_hidden=LATENT,
        swiglu_limit=swiglu_limit, layer_types=["indexed_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse"])
class Hy4FusedMoeEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if not torch.cuda.is_available():
            raise AssertionError("CUDA is required by this dedicated Bazel target")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm
        from rtp_llm.models_py.utils.arch import get_sm
        if not has_deep_gemm() or get_sm()[0] < 9:
            raise AssertionError("deep_gemm on an SM>=9 device is required by this dedicated " "Bazel target")
        cls.device = "cuda"
    def _weights(self, seed: int):
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (block_quant_dequant, per_block_cast_to_fp8,)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        def r(*shape, scale=0.5, dtype=torch.bfloat16):
            return (torch.randn(*shape, generator=gen, dtype=dtype, device=self.device) * scale)
        shared = {W.moe_gate: r(E, DIM, scale=0.2), W.e_score_correction_b: r(E, scale=0.1, dtype=torch.float32),
            W.hy4_routed_expert_down_w: r(LATENT, DIM, scale=0.05),
            W.hy4_routed_expert_up_w: r(DIM, LATENT, scale=0.05), W.hy4_shared_w1: r(INTER, DIM, scale=0.1),
            W.hy4_shared_w2: r(DIM, INTER, scale=0.1), W.hy4_shared_w3: r(INTER, DIM, scale=0.1),
            W.hy4_moe_norm: torch.ones(DIM, dtype=torch.bfloat16, device=self.device)}
        w1 = r(E, 2 * INTER, LATENT, scale=0.15)
        w2 = r(E, LATENT, INTER, scale=0.15)
        q1 = torch.empty((E, 2 * INTER, LATENT), dtype=torch.float8_e4m3fn, device=self.device)
        s1 = torch.empty((E, 2 * INTER // 128, LATENT // 128), dtype=torch.float32, device=self.device,)
        q2 = torch.empty((E, LATENT, INTER), dtype=torch.float8_e4m3fn, device=self.device)
        s2 = torch.empty((E, LATENT // 128, INTER // 128), dtype=torch.float32, device=self.device)
        for e in range(E):
            q1[e], s1[e] = per_block_cast_to_fp8(w1[e], use_ue8m0=False)
            q2[e], s2[e] = per_block_cast_to_fp8(w2[e], use_ue8m0=False)
        lw_eager = dict(shared)
        lw_eager[W.moe_w1] = block_quant_dequant(q1, s1, [128, 128], torch.bfloat16)
        lw_eager[W.moe_w2] = block_quant_dequant(q2, s2, [128, 128], torch.bfloat16)
        lw_fused = dict(shared)
        lw_fused.update({W.moe_w1: q1, W.moe_s1: s1, W.moe_w2: q2, W.moe_s2: s2})
        return lw_eager, lw_fused
    def _assert_equivalent(self, eager: Hy4LatentMoe, fused: Hy4LatentMoe, tokens: int, bound: float, label: str,):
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
        eager = Hy4LatentMoe(_mini_args(swiglu_limit=10.0), lw_eager, use_fused_moe=False)
        fused = Hy4LatentMoe(_mini_args(swiglu_limit=10.0), lw_fused, use_fused_moe=True)
        self._assert_fused_wiring(fused)
        self._assert_equivalent(eager, fused, tokens=24, bound=0.10, label="masked-path (clamp on)")
        self._assert_equivalent(eager, fused, tokens=300, bound=0.10, label="contiguous-path (clamp on)")
class FusedMoeEpEquivalenceTest(Hy4FusedMoeEquivalenceTest):
    def _banked(self, bank):
        def reducer(t):
            bank.append(t)
            return t
        return reducer
    def _assert_sentinel_counts(self, moe, x):
        from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (recompute_topk_ids_sum_expert_count,)
        with torch.inference_mode():
            _, topk_indices, _ = moe.route(x)
            local = topk_indices - moe.local_expert_start
            in_window = (local >= 0) & (local < moe.local_expert_num)
            sentinel_ids = torch.where(in_window, local, torch.full_like(local, -1))
            adjusted, counts = recompute_topk_ids_sum_expert_count(sentinel_ids, 0, moe.local_expert_num)
            self.assertTrue(
                torch.all(adjusted[~in_window] == -1),
                "sentinel ids must pass through the recompute as -1",
            )
            self.assertEqual(int(counts.sum().item()), int(in_window.sum().item()),
                "per-expert token counts must exclude non-local (-1) slots")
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
                lw_rank[key] = lw_fused[key][rank * n_local : (rank + 1) * n_local].contiguous()
            moe = Hy4LatentMoe(replace(_mini_args(swiglu_limit=10.0), ep_size=2, ep_rank=rank,), lw_rank,
                use_fused_moe=True)
            self._assert_fused_wiring(moe)
            moe.tp_all_reduce = self._banked(bank) if rank == 1 else self._replay(bank)
            with torch.inference_mode():
                outs[rank] = moe(x)
        self.assertEqual(len(bank), 0, "both ranks must have contributed")
        self.assertEqual(outs[0].shape, x.shape)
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
class Hy4FastMaskedAndStageEpTest(Hy4FusedMoeEquivalenceTest):
    def test_sm103_production_geometry_parity(self):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (is_deep_gemm_e8m0_used,)
        if not is_deep_gemm_e8m0_used():
            self.skipTest("SM100/SM103 UE8M0 required")
        C_p, L_p, I_p, E_p, E_loc, K_p = 3072, 1536, 1536, 512, 64, 16
        args_p = Hy4Args(dim=C_p, n_layers=2, vocab_size=64, norm_eps=1e-5, heads=2, swa_heads=2, q_lora_rank=8,
            kv_lora_rank=6, qk_nope=4, qk_rope=4, v_head=4, sliding_window=4, mrope_section=[1, 1, 0],
            rope_theta_indexed=10000.0, rope_theta_sliding=100.0, indexer_heads=2, indexer_head_dim=8,
            indexer_group_topk=3, indexer_compress_ratio=2, n_routed_experts=E_p, n_activated_experts=K_p,
            n_shared_experts=1, moe_inter_dim=I_p, routed_expert_hidden=L_p, route_scale=3.998, swiglu_limit=10.0,
            ep_size=8, ep_rank=0, masked_max_token_num=512, layer_types=["indexed_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"])
        torch.manual_seed(7)
        q1 = torch.randn(E_loc, 2 * I_p, L_p, device="cuda").to(torch.float8_e4m3fn)
        s1 = torch.ones(E_loc, 2 * I_p // 128, L_p // 128, dtype=torch.float32, device="cuda") * 0.01
        q2 = torch.randn(E_loc, L_p, I_p, device="cuda").to(torch.float8_e4m3fn)
        s2 = torch.ones(E_loc, L_p // 128, I_p // 128, dtype=torch.float32, device="cuda") * 0.01
        lw = {W.moe_gate: torch.randn(E_p, C_p, dtype=torch.float32, device="cuda") * 0.02,
            W.e_score_correction_b: torch.randn(E_p, dtype=torch.float32, device="cuda") * 0.05, W.moe_w1: q1,
            W.moe_s1: s1, W.moe_w2: q2, W.moe_s2: s2,
            W.hy4_routed_expert_down_w: torch.randn(L_p, C_p, dtype=torch.bfloat16, device="cuda") * 0.02,
            W.hy4_routed_expert_up_w: torch.randn(C_p, L_p, dtype=torch.bfloat16, device="cuda") * 0.02,
            W.hy4_shared_w1: torch.randn(I_p, C_p, dtype=torch.bfloat16, device="cuda") * 0.02,
            W.hy4_shared_w2: torch.randn(C_p, I_p, dtype=torch.bfloat16, device="cuda") * 0.02,
            W.hy4_shared_w3: torch.randn(I_p, C_p, dtype=torch.bfloat16, device="cuda") * 0.02,
            W.hy4_moe_norm: torch.ones(C_p, dtype=torch.bfloat16, device="cuda")}
        moe_opt = Hy4LatentMoe(args_p, lw, use_fused_moe=True)
        moe_opt.tp_all_reduce = lambda t: t
        self.assertTrue(moe_opt._fast_masked_enabled)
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
                cos_m = F.cosine_similarity(y_opt.float().reshape(-1), y_base.float().reshape(-1), dim=0).item()
                self.assertGreater(cos_m, 0.99, f"T={T_tok} opt vs base cos={cos_m:.4f}")
                self.assertLess(diff / scale, 0.085, f"T={T_tok} opt vs base diverged")
                if T_tok == 6:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                        _ = moe_opt(x)
                    torch.cuda.synchronize()
                    native_events = [ev.key for ev in prof.key_averages() if "at::native" in ev.key]
                    print(f"[hy4_moe_native] fast_masked T=6 at::native={native_events}")
                    self.assertEqual(len(native_events), 0,
                        f"unexpected at::native kernels in fast masked forward: {native_events}")
    def test_mega_moe_fp8_single_rank_and_graph_replay(self):
        import os
        import tempfile
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
            estimate_mega_moe_fp8_symm_buffer_bytes,
        )
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (route_pack_mega_moe_fp8,)
        from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (fused_pack_mega_moe_inputs_optimized,)
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("mega_moe_fp8 requires SM100/SM103")
        for ep_prod, label in ((8, "DP8+EP8"), (4, "CP4+EP4/DP4+EP4")):
            est = estimate_mega_moe_fp8_symm_buffer_bytes(group_size=ep_prod, num_experts=512,
                num_max_tokens_per_rank=1920, num_topk=16, hidden=1536, intermediate_hidden=1536,
                num_shared_experts=0)
            self.assertIsNotNone(est, f"{label} estimate_mega_moe_fp8 returned None")
            print(f"[hy4_mega_moe_fp8] {label} symm_buf=" f"{est / (1024**3):.3f} GiB ({est} bytes)")
            self.assertLess(est, 2 * (1024**3), f"{label} symm buffer unexpectedly large")
        created_pg = False
        store_path = None
        if not torch.distributed.is_initialized():
            fd, store_path = tempfile.mkstemp(prefix="hy4_mega_ut_")
            os.close(fd)
            os.unlink(store_path)
            store = torch.distributed.FileStore(store_path, 1)
            torch.distributed.init_process_group(backend="nccl", store=store, rank=0, world_size=1)
            created_pg = True
        try:
            from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
                block_quant_dequant,
                per_block_cast_to_fp8,
            )
            C_p, L_p, I_p, E_loc, K_p = 3072, 1536, 1536, 64, 16
            args_prod = Hy4Args(dim=C_p, n_layers=2, vocab_size=64, norm_eps=1e-5, heads=2, swa_heads=2,
                q_lora_rank=8, kv_lora_rank=6, qk_nope=4, qk_rope=4, v_head=4, sliding_window=4,
                mrope_section=[1, 1, 0], rope_theta_indexed=10000.0, rope_theta_sliding=100.0, indexer_heads=2,
                indexer_head_dim=8, indexer_group_topk=3, indexer_compress_ratio=2, n_routed_experts=E_loc,
                n_activated_experts=K_p, n_shared_experts=1, moe_inter_dim=I_p, routed_expert_hidden=L_p,
                route_scale=3.998, swiglu_limit=10.0, ep_size=1, ep_rank=0, masked_max_token_num=512,
                layer_types=["indexed_attention", "sliding_attention"], mlp_layer_types=["dense", "sparse"])
            torch.manual_seed(17)
            w1_raw = (torch.randn(E_loc, 2 * I_p, L_p, device="cuda") * 0.15).to(torch.bfloat16)
            w2_raw = (torch.randn(E_loc, L_p, I_p, device="cuda") * 0.15).to(torch.bfloat16)
            q1 = torch.empty((E_loc, 2 * I_p, L_p), dtype=torch.float8_e4m3fn, device="cuda")
            s1 = torch.empty((E_loc, 2 * I_p // 128, L_p // 128), dtype=torch.float32, device="cuda")
            q2 = torch.empty((E_loc, L_p, I_p), dtype=torch.float8_e4m3fn, device="cuda")
            s2 = torch.empty((E_loc, L_p // 128, I_p // 128), dtype=torch.float32, device="cuda")
            for e in range(E_loc):
                q1[e], s1[e] = per_block_cast_to_fp8(w1_raw[e], use_ue8m0=False)
                q2[e], s2[e] = per_block_cast_to_fp8(w2_raw[e], use_ue8m0=False)
            shared_p = {W.moe_gate: (torch.randn(E_loc, C_p, device="cuda") * 0.2).to(torch.bfloat16),
                W.e_score_correction_b: torch.randn(E_loc, dtype=torch.float32, device="cuda") * 0.1,
                W.hy4_routed_expert_down_w: (torch.randn(L_p, C_p, device="cuda") * 0.05).to(torch.bfloat16),
                W.hy4_routed_expert_up_w: (torch.randn(C_p, L_p, device="cuda") * 0.05).to(torch.bfloat16),
                W.hy4_shared_w1: (torch.randn(I_p, C_p, device="cuda") * 0.1).to(torch.bfloat16),
                W.hy4_shared_w2: (torch.randn(C_p, I_p, device="cuda") * 0.1).to(torch.bfloat16),
                W.hy4_shared_w3: (torch.randn(I_p, C_p, device="cuda") * 0.1).to(torch.bfloat16),
                W.hy4_moe_norm: torch.ones(C_p, dtype=torch.bfloat16, device="cuda")}
            lw_eager_p = dict(shared_p)
            lw_eager_p[W.moe_w1] = block_quant_dequant(q1, s1, [128, 128], torch.bfloat16)
            lw_eager_p[W.moe_w2] = block_quant_dequant(q2, s2, [128, 128], torch.bfloat16)
            lw_p = dict(shared_p)
            lw_p.update({W.moe_w1: q1, W.moe_s1: s1, W.moe_w2: q2, W.moe_s2: s2})
            del w1_raw, w2_raw
            eager_prod = Hy4LatentMoe(args_prod, lw_eager_p, use_fused_moe=False)
            mega_prod = Hy4LatentMoe(args_prod, lw_p, use_fused_moe=True, use_mega_moe_fp8=True,
                mega_moe_max_tokens_per_rank=48)
            self.assertIsNotNone(mega_prod._mega_executor)
            self.assertEqual(mega_prod.fused_moe.strategy_name, "mega_moe_fp8")
            x_ref = torch.randn(1, 16, C_p, dtype=torch.bfloat16, device="cuda")
            with torch.inference_mode():
                y_eager = eager_prod(x_ref).clone()
                y_mega = mega_prod(x_ref)
            ratio = (
                (y_mega.float() - y_eager.float()).abs().mean().item()
                / (y_eager.float().abs().mean().item() + 1e-6)
            )
            cos_mp = F.cosine_similarity(y_mega.float().reshape(-1), y_eager.float().reshape(-1), dim=0).item()
            print(f"[hy4_mega_moe_fp8] prod oracle parity (clamp=10): ratio={ratio:.5f} cos={cos_mp:.5f}")
            self.assertGreater(cos_mp, 0.99, f"mega_moe_fp8 cos too low: {cos_mp:.4f}")
            self.assertLess(ratio, 0.13, f"mega_moe_fp8 diverged from oracle: ratio={ratio:.4f}")
            del eager_prod, lw_eager_p
            x_pack = (torch.randn(16, C_p, device="cuda") * 0.5).to(torch.bfloat16)
            with torch.inference_mode():
                gate_rd_sw13_w = (
                    mega_prod._gate_rd_sw13
                    if mega_prod._gate_rd_sw13 is not None
                    else torch.cat([mega_prod.gate_w, mega_prod.routed_down, mega_prod._shared_w13], dim=0,)
                )
                fused_in = F.linear(x_pack, gate_rd_sw13_w)
                buf_x = torch.empty((16, L_p), dtype=torch.float8_e4m3fn, device="cuda")
                buf_sf = torch.empty((16, L_p // 128), dtype=torch.int32, device="cuda")
                buf_idx = torch.empty((16, K_p), dtype=torch.int64, device="cuda")
                buf_w = torch.empty((16, K_p), dtype=torch.float32, device="cuda")
                route_pack_mega_moe_fp8(fused_in, mega_prod.bias, buf_x, buf_sf, buf_idx, buf_w, E_loc, L_p, I_p, K_p,
                    mega_prod.scale)
                ref_x = torch.empty_like(buf_x)
                ref_sf = torch.empty_like(buf_sf)
                ref_idx = torch.empty_like(buf_idx)
                ref_w = torch.empty_like(buf_w)
                fused_pack_mega_moe_inputs_optimized(fused_in[:, E_loc : E_loc + L_p].contiguous(), buf_w, buf_idx,
                    ref_x, ref_sf, ref_idx, ref_w)
                self.assertTrue(torch.equal(buf_sf, ref_sf))
                self.assertTrue(torch.equal(buf_x.view(torch.uint8), ref_x.view(torch.uint8)))
            with torch.inference_mode():
                empty_out = mega_prod(torch.empty(1, 0, C_p, dtype=torch.bfloat16, device="cuda"))
                self.assertEqual(tuple(empty_out.shape), (1, 0, C_p))
                x48 = torch.randn(1, 48, C_p, dtype=torch.bfloat16, device="cuda")
                x6 = torch.randn(1, 6, C_p, dtype=torch.bfloat16, device="cuda")
                _ = mega_prod(x48)
                _ = mega_prod(x6)
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    _ = mega_prod(x6)
                torch.cuda.synchronize()
                native_events = [ev.key for ev in prof.key_averages() if "at::native" in ev.key]
                print(f"[hy4_mega_moe_fp8] T=6 at::native={native_events}")
                self.assertEqual(len(native_events), 0,
                    f"unexpected at::native kernels in mega_moe_fp8 forward: {native_events}")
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
    def test_round3_prefill_pack_copy_and_decode_route_pack_parity(self):
        import triton
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (_hy4_copy_2d_kernel,
            _hy4_route_pack_mega_moe_fp8_kernel, copy_2d, pack_mega_moe_fp8_only, route_pack_mega_moe_fp8)
        E, L, I, K = 512, 1536, 1536, 8
        dev = torch.device("cuda")
        torch.manual_seed(303)
        with torch.inference_mode():
            bias = (torch.randn(E, device=dev, dtype=torch.float32) * 0.1).contiguous()
            for T in (6, 48, 96):
                fused = torch.randn((T, E + L + 2 * I), device=dev, dtype=torch.bfloat16)
                fp8_new = torch.empty((T, L), device=dev, dtype=torch.float8_e4m3fn)
                sf_new = torch.empty((T, L // 128), device=dev, dtype=torch.int32)
                idx_new = torch.empty((T, K), device=dev, dtype=torch.int64)
                w_new = torch.empty((T, K), device=dev, dtype=torch.float32)
                sh_new = torch.empty((T, I), device=dev, dtype=torch.bfloat16)
                route_pack_mega_moe_fp8(
                    fused, bias, fp8_new, sf_new, idx_new, w_new, E, L, I, K, 2.5,
                    shared_act_out=sh_new,
                )
                fp8_old = torch.empty_like(fp8_new)
                sf_old = torch.empty_like(sf_new)
                idx_old = torch.empty_like(idx_new)
                w_old = torch.empty_like(w_new)
                sh_old = torch.empty_like(sh_new)
                _hy4_route_pack_mega_moe_fp8_kernel[(T, 1 + L // 512)](
                    fused, bias, fp8_old, sf_old, idx_old, w_old, sh_old, T,
                    fused.stride(0), fp8_old.stride(0), sf_old.stride(0),
                    idx_old.stride(0), w_old.stride(0), sh_old.stride(0),
                    E=E, LATENT=L, INTER=I, K=K, K_PAD=8, SCALE=2.5,
                    HAS_BIAS=True, HAS_SHARED=True, DO_ROUTE=True, BLOCK_E=E,
                    NUM_X_BLKS=L // 512, X_SUBS=4, BLOCK_SH=512, FUSE_SHARED_IN_X=True, num_warps=4)
                self.assertTrue(torch.equal(fp8_new.view(torch.uint8), fp8_old.view(torch.uint8)))
                self.assertTrue(torch.equal(sf_new, sf_old))
                self.assertTrue(torch.equal(idx_new, idx_old))
                self.assertTrue(torch.equal(w_new, w_old))
                self.assertTrue(torch.equal(sh_new, sh_old))
            for T_chk, inter_chk in ((512, 1536), (512, 0), (512, 1024)):
                rd = torch.randn((T_chk, L + 2 * inter_chk), device=dev, dtype=torch.bfloat16)
                fp8_a = torch.empty((T_chk, L), device=dev, dtype=torch.float8_e4m3fn)
                sf_a = torch.empty((T_chk, L // 128), device=dev, dtype=torch.int32)
                sh_a = (torch.empty((T_chk, inter_chk), device=dev, dtype=torch.bfloat16) if inter_chk > 0 else None)
                pack_mega_moe_fp8_only(rd, fp8_a, sf_a, L, inter_chk, shared_act_out=sh_a)
                fp8_b = torch.empty_like(fp8_a)
                sf_b = torch.empty_like(sf_a)
                sh_b = torch.empty_like(sh_a) if sh_a is not None else None
                has_sh = inter_chk > 0
                blk_sh = 512 if inter_chk >= 512 else triton.next_power_of_2(max(inter_chk, 64))
                fuse_sh = bool(has_sh and inter_chk == L and blk_sh == 512)
                n_sh = 0 if fuse_sh else (triton.cdiv(inter_chk, blk_sh) if has_sh else 0)
                _hy4_route_pack_mega_moe_fp8_kernel[(T_chk, L // 512 + n_sh)](rd, fp8_b, fp8_b, sf_b, fp8_b, fp8_b,
                    sh_b if sh_b is not None else fp8_b, T_chk, rd.stride(0), fp8_b.stride(0), sf_b.stride(0), 1, 1,
                    sh_b.stride(0) if sh_b is not None else 1,
                    E=1, LATENT=L, INTER=max(inter_chk, 1), K=1, K_PAD=2, SCALE=1.0,
                    HAS_BIAS=False, HAS_SHARED=has_sh, DO_ROUTE=False, BLOCK_E=32,
                    NUM_X_BLKS=L // 512, X_SUBS=4, BLOCK_SH=blk_sh, FUSE_SHARED_IN_X=fuse_sh, num_warps=4)
                self.assertTrue(torch.equal(fp8_a.view(torch.uint8), fp8_b.view(torch.uint8)))
                self.assertTrue(torch.equal(sf_a, sf_b))
                if sh_a is not None:
                    self.assertTrue(torch.equal(sh_a, sh_b))
            for T_c in (1003, 16384):
                src_c = torch.randn((T_c, L), device=dev, dtype=torch.bfloat16)
                dst_new = torch.empty((T_c, L + I), device=dev, dtype=torch.bfloat16)
                dst_old = torch.empty_like(dst_new)
                copy_2d(src_c, dst_new[:, :L])
                _hy4_copy_2d_kernel[(T_c, L // 512)](
                    src_c, dst_old[:, :L], src_c.stride(0), dst_old.stride(0),
                    WIDTH=L, BLOCK_D=512, num_warps=4,
                )
                self.assertTrue(torch.equal(dst_new[:, :L], dst_old[:, :L]))
if __name__ == "__main__":
    unittest.main()
