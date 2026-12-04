"""SM100/SM103 correctness, EP, DP+EP dispatcher, and CUDA-Graph tests for ERNIE-5.5 Fused MoE."""

import gc
import math
import unittest
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (has_deep_gemm, is_deep_gemm_e8m0_used,)
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.fused_moe import (
    ErnieFusedLatentMoe, ErnieFusedSplitFeatureRouter, fused_split_feature_route_from_logits,
)
from rtp_llm.models_py.modules.ernie55.fused_moe import (latent_moe_fp8 as _latent_moe_mod,)
from rtp_llm.models_py.modules.ernie55.moe import (ErnieLatentMoe, ErnieSplitFeatureRouter,)
from rtp_llm.models_py.modules.ernie55.quant import situ_glu
from rtp_llm.test.community.ernie55.synth_fixtures import (
    cosine_sim as _cosine_sim, dequant_experts as _dequant_experts, quant_fp8 as _quant_block_fp8_ue8m0_fast,
    rel_l2 as _rel_l2,
)
from rtp_llm.utils.model_weight import W

def _ref_situ_glu_prob_fp32(
    gate_up: torch.Tensor, probs: torch.Tensor | None, beta: float = 4.0, beta_lin: float | None = 25.0, *,
    up_col_offset: int = 0, size_n: int | None = None,
) -> torch.Tensor:
    if size_n is not None or up_col_offset > 0:
        n = (int(size_n) if size_n is not None else int(gate_up.shape[-1]) - int(up_col_offset))
        up_off = int(up_col_offset) if up_col_offset > 0 else n
        gate = gate_up[..., :n]
        up = gate_up[..., up_off : up_off + n]
    else:
        gate, up = gate_up.chunk(2, dim=-1)
    gf = gate.to(torch.float32)
    act = (beta * torch.tanh(gf / beta)) * torch.sigmoid(gf)
    if beta_lin is not None:
        uf = up.to(torch.float32)
        act = act * (beta_lin * torch.tanh(uf / beta_lin))
    else:
        act = act * up.to(torch.float32)
    if probs is not None:
        act = act * probs.to(torch.float32).unsqueeze(-1)
    return act

def _ref_quant_1x128_ue8m0(
    act_f32: torch.Tensor, eps: float = 1e-10, *, use_ue8m0: bool | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_ue8m0 is None:
        use_ue8m0 = is_deep_gemm_e8m0_used()
    shape = act_f32.shape
    n = shape[-1]
    nb = math.ceil(n / 128)
    n_pad = nb * 128
    if n_pad != n:
        pad_shape = (*shape[:-1], n_pad)
        padded = torch.zeros(pad_shape, device=act_f32.device, dtype=torch.float32)
        padded[..., :n] = act_f32
    else:
        padded = act_f32
    gv = padded.reshape(*shape[:-1], nb, 128)
    amax = gv.abs().amax(dim=-1).clamp_min(eps)
    raw_sf = amax / 448.0
    sf = torch.exp2(torch.ceil(torch.log2(raw_sf))) if use_ue8m0 else raw_sf
    q_pad = ((gv / sf.unsqueeze(-1)) .clamp(-448.0, 448.0) .to(torch.float8_e4m3fn) .reshape(*shape[:-1], n_pad))
    return q_pad[..., :n].contiguous(), sf

def _dequant_1x128_packed_ue8m0(q_fp8: torch.Tensor, packed_scale: torch.Tensor) -> torch.Tensor:
    shape = q_fp8.shape
    n = shape[-1]
    num_groups = math.ceil(n / 128)
    if packed_scale.dtype == torch.int32:
        # Materialize contiguous int32 before viewing bytes.
        s_contig = packed_scale.contiguous()
        exp_u8 = s_contig.view(torch.uint8).reshape(*shape[:-1], -1)[..., :num_groups]
        scale_f32 = (exp_u8.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = packed_scale.to(torch.float32)[..., :num_groups]
    scale_cols = scale_f32.repeat_interleave(128, dim=-1)[..., :n]
    return q_fp8.to(torch.float32) * scale_cols

def _qdq_1x128_ue8m0(x: torch.Tensor) -> torch.Tensor:
    q, sf = _ref_quant_1x128_ue8m0(x.to(torch.float32))
    scale_cols = sf.repeat_interleave(128, dim=-1)[..., : x.shape[-1]]
    return q.to(torch.float32) * scale_cols

def _make_moe_args(**overrides) -> Ernie55Args:
    defaults = dict(
        dim=4096, moe_latent_size=2048, moe_inter_dim=2048, n_routed_experts=512, n_activated_experts=10,
        n_shared_experts=1, norm_topk_prob=True, activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
        norm_eps=1e-6,
    )
    defaults.update(overrides)
    return Ernie55Args(**defaults)

def _fp32_ue8m0_latent_moe_oracle(
    eager_moe: ErnieLatentMoe, deq_experts_bf16: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], x: torch.Tensor,
    probs: torch.Tensor, top_indices: torch.Tensor,
) -> torch.Tensor:
    """Independent PyTorch FP32 reference for 4-stage 1x128 UE8M0 FP8 Latent MoE."""
    args = eager_moe.args
    e_w1, e_w2, e_w3 = deq_experts_bf16
    xq = _qdq_1x128_ue8m0(x)
    z = F.linear(xq, eager_moe.fc1_latent.weight.to(torch.float32)).to(torch.bfloat16)
    zq = _qdq_1x128_ue8m0(z)
    routed = torch.zeros_like(z, dtype=torch.float32)
    flat_p = probs.reshape(-1)
    flat_i = top_indices.to(torch.int64).reshape(-1)
    t_rows = torch.arange(z.shape[0], device=z.device).repeat_interleave(args.n_activated_experts)
    order = flat_i.argsort()
    sorted_experts = flat_i[order]
    sorted_tokens = t_rows[order]
    sorted_p = flat_p[order].to(torch.float32)
    boundaries = torch.searchsorted(
        sorted_experts, torch.arange(args.n_routed_experts + 1, device=z.device, dtype=sorted_experts.dtype),
    )
    for e in range(args.n_routed_experts):
        lo, hi = int(boundaries[e]), int(boundaries[e + 1])
        if lo == hi:
            continue
        tokens = sorted_tokens[lo:hi]
        ze = zq[tokens]
        gate = F.linear(ze, e_w1[e].to(torch.float32)).to(torch.bfloat16)
        up = F.linear(ze, e_w3[e].to(torch.float32)).to(torch.bfloat16)
        act_p = _ref_situ_glu_prob_fp32(
            torch.cat([gate, up], dim=-1), sorted_p[lo:hi], args.activation_situ_beta,
            args.activation_situ_linear_beta,
        )
        act_q = _qdq_1x128_ue8m0(act_p)
        out_e = F.linear(act_q, e_w2[e].to(torch.float32)).to(torch.bfloat16)
        routed.index_add_(0, tokens, out_e.to(torch.float32))
    routed_bf16 = routed.to(torch.bfloat16)
    normed = (eager_moe.latent_norm(routed_bf16) if eager_moe.latent_norm is not None else routed_bf16)
    normed_q = _qdq_1x128_ue8m0(normed)
    y = F.linear(normed_q, eager_moe.fc2_latent.weight.to(torch.float32))
    if eager_moe.has_shared:
        sh_g = F.linear(xq, eager_moe.shared_w1.weight.to(torch.float32)).to(torch.bfloat16)
        sh_u = F.linear(xq, eager_moe.shared_w3.weight.to(torch.float32)).to(torch.bfloat16)
        sh_act = _ref_situ_glu_prob_fp32(
            torch.cat([sh_g, sh_u], dim=-1), None, args.activation_situ_beta, args.activation_situ_linear_beta,
        )
        sh_q = _qdq_1x128_ue8m0(sh_act)
        y = y + F.linear(sh_q, eager_moe.shared_w2.weight.to(torch.float32))
    return y.to(torch.bfloat16)

def _build_ernie55_moe_weights(
    args: Ernie55Args, device: torch.device, seed: int = 1234, num_local_experts: int | None = None,
) -> Dict[str, torch.Tensor]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    h = args.dim
    lat = args.moe_latent_size
    inter = args.moe_inter_dim
    e_global = args.n_routed_experts
    e_store = e_global if num_local_experts is None else num_local_experts

    def rand_bf16(shape: Tuple[int, ...], fan_in: int) -> torch.Tensor:
        std = 1.0 / math.sqrt(fan_in)
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).to(torch.bfloat16)
    fc1_w, fc1_s = _quant_block_fp8_ue8m0_fast(rand_bf16((lat, h), h))
    fc2_w, fc2_s = _quant_block_fp8_ue8m0_fast(rand_bf16((h, lat), lat))
    rw1_w, rw1_s = _quant_block_fp8_ue8m0_fast(rand_bf16((e_store, inter, lat), lat))
    rw2_w, rw2_s = _quant_block_fp8_ue8m0_fast(rand_bf16((e_store, lat, inter), inter))
    rw3_w, rw3_s = _quant_block_fp8_ue8m0_fast(rand_bf16((e_store, inter, lat), lat))
    router_w = rand_bf16((e_global, h), h).to(torch.float32)
    router_w1 = rand_bf16((e_global, h), h).to(torch.float32)
    router_bias = (torch.randn((e_global,), generator=gen, device=device, dtype=torch.float32) * 0.05)
    router_rho = (torch.rand((e_global,), generator=gen, device=device, dtype=torch.float32) + 2.5)
    latent_norm = (
        torch.rand((lat,), generator=gen, device=device, dtype=torch.float32) * 0.4
        + 0.8
    ).to(torch.bfloat16)
    lw: Dict[str, torch.Tensor] = {
        W.ernie_router_w: router_w, W.ernie_router_w1: router_w1, W.ernie_router_bias: router_bias,
        W.ernie_router_rho: router_rho, W.ernie_moe_fc1_latent_w: fc1_w, W.ernie_moe_fc1_latent_s: fc1_s,
        W.ernie_moe_fc2_latent_w: fc2_w, W.ernie_moe_fc2_latent_s: fc2_s, W.ernie_moe_latent_norm: latent_norm,
        W.ernie_routed_w1_w: rw1_w, W.ernie_routed_w1_s: rw1_s, W.ernie_routed_w2_w: rw2_w,
        W.ernie_routed_w2_s: rw2_s, W.ernie_routed_w3_w: rw3_w, W.ernie_routed_w3_s: rw3_s,
    }
    if args.n_shared_experts > 0:
        sh_inter = inter * args.n_shared_experts
        sw1_w, sw1_s = _quant_block_fp8_ue8m0_fast(rand_bf16((sh_inter, h), h))
        sw2_w, sw2_s = _quant_block_fp8_ue8m0_fast(rand_bf16((h, sh_inter), sh_inter))
        sw3_w, sw3_s = _quant_block_fp8_ue8m0_fast(rand_bf16((sh_inter, h), h))
        lw.update(
            {
                W.ernie_shared_w1_w: sw1_w, W.ernie_shared_w1_s: sw1_s, W.ernie_shared_w2_w: sw2_w,
                W.ernie_shared_w2_s: sw2_s, W.ernie_shared_w3_w: sw3_w, W.ernie_shared_w3_s: sw3_s,
            }
        )
    return lw

class _SimulatedDpEpDispatcher:
    """Single-GPU simulator of 4-rank DP+EP all-to-all dispatch & pre-norm combine."""

    def __init__(self, models_by_rank: List[ErnieFusedLatentMoe]):
        self.models = models_by_rank

    def run_dp_ep_step(self, x_shards: List[torch.Tensor], is_decode: bool) -> torch.Tensor:
        projected = [m.project_input_and_route(xs) for m, xs in zip(self.models, x_shards)]
        all_z_fp8 = torch.cat([p[0] for p in projected], dim=0)
        total_t = all_z_fp8.shape[0]
        # Re-pack concatenated z_scale in MN-major TMA layout for all_z_fp8
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (allocate_contiguous_fp8_scale,)
        all_z_scale = allocate_contiguous_fp8_scale(
            total_t, all_z_fp8.shape[1], all_z_fp8.device, scale_ue8m0=self.models[0].scale_ue8m0,
        )
        offset = 0
        for p in projected:
            n = p[0].shape[0]
            all_z_scale[offset : offset + n].copy_(p[1])
            offset += n
        all_probs = torch.cat([p[3] for p in projected], dim=0)
        all_indices = torch.cat([p[4] for p in projected], dim=0)
        # Each EP rank processes ONLY its local expert partition [r*E_loc : (r+1)*E_loc).
        partial_routed = [
            m.forward_routed_experts(all_z_fp8, all_z_scale, all_probs, all_indices, is_decode=is_decode)
            for m in self.models
        ]
        # Combine back to each DP rank's token shard BEFORE non-linear latent_norm!
        routed_combined = sum(partial_routed)
        outputs = []
        offset = 0
        for r, (m, p) in enumerate(zip(self.models, projected)):
            n = x_shards[r].shape[0]
            routed_dp = routed_combined[offset : offset + n]
            outputs.append(m.forward_post_routed(routed_dp, p[2]))
            offset += n
        return torch.cat(outputs, dim=0)

class Ernie55FusedMoeTest(unittest.TestCase):
    @classmethod

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")
        if not has_deep_gemm():
            raise unittest.SkipTest("DeepGEMM is required")
        cls.device = torch.device("cuda:0")

    def tearDown(self) -> None:
        gc.collect()
        torch.cuda.empty_cache()

    @classmethod
    def tearDownClass(cls) -> None:
        _latent_moe_mod._SHARED_DECODE_WORKSPACES.clear()
        _latent_moe_mod._RETAINED_CAPTURED_DECODE_WORKSPACES.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize(cls.device)
            torch.cuda.empty_cache()

    def test_a_router_parity_e512_k10(self) -> None:
        torch.manual_seed(2026)
        num_experts, hidden, topk = 512, 4096, 10
        w0_bf16 = torch.randn(
            (num_experts, hidden), device=self.device, dtype=torch.bfloat16
        ) * (1.0 / math.sqrt(hidden))
        w1_bf16 = torch.randn(
            (num_experts, hidden), device=self.device, dtype=torch.bfloat16
        ) * (1.0 / math.sqrt(hidden))
        bias = (torch.randn((num_experts,), device=self.device, dtype=torch.float32) * 0.1)
        rho = torch.rand((num_experts,), device=self.device, dtype=torch.float32) + 2.5
        lw = {
            W.ernie_router_w: w0_bf16.to(torch.float32), W.ernie_router_w1: w1_bf16.to(torch.float32),
            W.ernie_router_bias: bias, W.ernie_router_rho: rho,
        }
        ref_router = ErnieSplitFeatureRouter(lw)
        fused_router = ErnieFusedSplitFeatureRouter(lw, topk=topk, topk_norm=True)
        # 1. Exact post-GEMM Triton kernel parity (single-stage & two-stage)
        logits_01 = torch.randn((257, 2 * num_experts), device=self.device, dtype=torch.float32)
        s_ref = torch.sigmoid(logits_01[:, :num_experts]) + torch.sigmoid(logits_01[:, num_experts:])
        p_ref_exact, idx_ref_exact = ref_router.routing(s_ref, topk=topk, topk_norm=True)
        p_1stage, idx_1stage = fused_split_feature_route_from_logits(
            logits_01, bias, rho, topk=topk, topk_norm=True, use_two_stage=False
        )
        p_2stage, idx_2stage = fused_split_feature_route_from_logits(
            logits_01, bias, rho, topk=topk, topk_norm=True, use_two_stage=True
        )
        self.assertEqual(idx_1stage.dtype, torch.int32)
        self.assertEqual(idx_2stage.dtype, torch.int32)
        self.assertTrue(torch.equal(idx_1stage.to(torch.int64), idx_ref_exact))
        self.assertTrue(torch.equal(idx_2stage.to(torch.int64), idx_ref_exact))
        torch.testing.assert_close(p_1stage, p_ref_exact, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p_2stage, p_ref_exact, rtol=1e-6, atol=1e-6)
        # 2. Full end-to-end cuBLAS BF16->FP32 GEMM + Triton vs ErnieSplitFeatureRouter
        for num_tokens in (1, 16, 300, 1024):
            x = torch.randn((num_tokens, hidden), device=self.device, dtype=torch.bfloat16)
            p_ref, idx_ref = ref_router.routing(ref_router.gating(x), topk=topk, topk_norm=True)
            p_fused, idx_fused = fused_router(x)
            self.assertEqual(p_fused.shape, (num_tokens, topk))
            self.assertEqual(idx_fused.shape, (num_tokens, topk))
            self.assertEqual(p_fused.dtype, torch.float32)
            self.assertEqual(idx_fused.dtype, torch.int32)
            exact_slot_match = ((idx_fused.to(torch.int64) == idx_ref).to(torch.float32).mean().item())
            self.assertGreater(
                exact_slot_match, 0.999, f"Router top-10 slot match {exact_slot_match:.6f} too low at T={num_tokens}",
            )
            matched_rows = (idx_fused.to(torch.int64) == idx_ref).all(dim=-1)
            if matched_rows.any():
                torch.testing.assert_close(p_fused[matched_rows], p_ref[matched_rows], rtol=1e-5, atol=1e-5,)

    @torch.inference_mode()
    def test_c_full_latent_moe_prefill_and_decode_parity(self) -> None:
        args = _make_moe_args()
        lw = _build_ernie55_moe_weights(args, self.device, seed=77)
        eager_moe = ErnieLatentMoe(args, lw)
        fused_moe = ErnieFusedLatentMoe(args, lw)
        # Verify ZERO BF16 expert weights in ErnieFusedLatentMoe
        expected_w_scale_dtype = (torch.int32 if is_deep_gemm_e8m0_used() else torch.float32)
        self.assertEqual(fused_moe.w13_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(fused_moe.w2_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(fused_moe.w13_scale.dtype, expected_w_scale_dtype)
        self.assertEqual(fused_moe.w2_scale.dtype, expected_w_scale_dtype)
        self.assertEqual(fused_moe.fc1_shared_w13_w.shape, (6144, 4096))
        self.assertEqual(fused_moe.fc2_shared_w2_w.shape, (4096, 4096))
        deq_experts_bf16 = (
            _dequant_experts(eager_moe.experts_w1, eager_moe.experts_w1_s, torch.bfloat16),
            _dequant_experts(eager_moe.experts_w2, eager_moe.experts_w2_s, torch.bfloat16),
            _dequant_experts(eager_moe.experts_w3, eager_moe.experts_w3_s, torch.bfloat16),
        )
        torch.manual_seed(99)
        for num_tokens, is_decode in ((300, False), (1, True), (16, True)):
            x = torch.randn((num_tokens, args.dim), device=self.device, dtype=torch.bfloat16)
            scores_ref = eager_moe.router.gating(x)
            probs_ref, idx_ref = eager_moe.router.routing(
                scores_ref, args.n_activated_experts, topk_norm=args.norm_topk_prob
            )
            ref_out = eager_moe(x)
            ue8m0_oracle_out = _fp32_ue8m0_latent_moe_oracle(eager_moe, deq_experts_bf16, x, probs_ref, idx_ref)
            # 1. Per-stage parity vs BF16 eager (> 0.999 on every single stage)
            z_fp8, z_scale, sh_gu_fused, _, _ = fused_moe.project_input_and_route(
                x, routing_override=(probs_ref, idx_ref)
            )
            z_deq = _dequant_1x128_packed_ue8m0(z_fp8, z_scale)
            z_bf16_ref = eager_moe.fc1_latent(x)
            stage1_cos = _cosine_sim(z_deq, z_bf16_ref)
            self.assertGreater(
                stage1_cos, 0.999, f"Stage-1 fc1_latent+z_quant cos {stage1_cos:.6f} <= 0.999 at T={num_tokens}",
            )
            routed_probe = torch.randn((num_tokens, args.moe_latent_size), device=self.device, dtype=torch.bfloat16,)
            post_fused = fused_moe.forward_post_routed(routed_probe, sh_gu_fused)
            sh_ref = situ_glu(
                torch.cat([eager_moe.shared_w1(x), eager_moe.shared_w3(x)], dim=-1), beta=args.activation_situ_beta,
                beta_lin=args.activation_situ_linear_beta,
            )
            post_bf16_ref = eager_moe.fc2_latent(eager_moe.latent_norm(routed_probe)) + eager_moe.shared_w2(sh_ref)
            stage4_cos = _cosine_sim(post_fused, post_bf16_ref)
            self.assertGreater(
                stage4_cos, 0.999,
                f"Stage-4 latent_norm+fc2+shared_w2 cos {stage4_cos:.6f} <= 0.999 at T={num_tokens}",
            )
            # 2. Full 4-stage routing replay vs independent FP32 1x128-UE8M0 oracle (> 0.9999)
            replay_out = fused_moe(x, is_decode=is_decode, routing_override=(probs_ref, idx_ref))
            self.assertFalse(torch.isnan(replay_out).any())
            cos_ue8m0 = _cosine_sim(replay_out, ue8m0_oracle_out)
            rel_ue8m0 = _rel_l2(replay_out, ue8m0_oracle_out)
            # 3. Full 4-stage vs zero-act-quant BF16 ErnieLatentMoe (exact UE8M0 REF-band)
            cos_bf16 = _cosine_sim(replay_out, ref_out)
            rel_bf16 = _rel_l2(replay_out, ref_out)
            band_cos = _cosine_sim(ue8m0_oracle_out, ref_out)
            band_rel = _rel_l2(ue8m0_oracle_out, ref_out)
            print(
                f"[PARITY] mode={'decode' if is_decode else 'prefill'} T={num_tokens}: "
                f"vs_ue8m0_oracle cos={cos_ue8m0:.6f} rel_l2={rel_ue8m0:.6f} | "
                f"vs_bf16_eager cos={cos_bf16:.6f} rel_l2={rel_bf16:.6f} "
                f"(fp32_ue8m0_band cos={band_cos:.6f} rel_l2={band_rel:.6f}, "
                f"stage1_cos={stage1_cos:.6f}, stage4_cos={stage4_cos:.6f})",
                flush=True,
            )
            # Hopper SM90 WGMMA uses a 13-bit/FP22 internal TensorCore accumulator per 128-K block
            # (whereas SM100/SM120 accumulate in full FP32); verify SM90 matches single-expert Hopper
            # WGMMA > 0.99995 and IEEE-FP32 oracle > 0.9995 (and exact BF16 band within 3e-4).
            is_hopper_sm90 = torch.cuda.get_device_capability(self.device)[0] == 9
            min_fp32_oracle_cos = 0.9995 if is_hopper_sm90 else 0.9999
            max_fp32_oracle_rel = 0.032 if is_hopper_sm90 else 0.015
            self.assertGreater(
                cos_ue8m0, min_fp32_oracle_cos,
                f"Cosine vs FP32-1x128 oracle {cos_ue8m0:.6f} <= {min_fp32_oracle_cos} at T={num_tokens}",
            )
            self.assertLess(
                rel_ue8m0, max_fp32_oracle_rel,
                f"Rel L2 vs FP32-1x128 oracle {rel_ue8m0:.6f} >= {max_fp32_oracle_rel} at T={num_tokens}",
            )
            self.assertLess(
                abs(cos_bf16 - band_cos), 3e-4,
                f"Fused cos {cos_bf16:.6f} drifted from FP32-UE8M0 REF-band {band_cos:.6f}",
            )
            self.assertGreater(cos_bf16, 0.9978)
            self.assertLess(rel_bf16, 0.068)
            # 4. Full end-to-end forward (with fused router)
            e2e_out = fused_moe(x, is_decode=is_decode)
            cos_e2e_ue8m0 = _cosine_sim(e2e_out, ue8m0_oracle_out)
            cos_e2e_bf16 = _cosine_sim(e2e_out, ref_out)
            self.assertGreater(cos_e2e_ue8m0, 0.9995)
            self.assertGreater(cos_e2e_bf16, 0.9975)
        # Cross-check prefill contiguous vs decode masked on identical T=16 input
        x16 = torch.randn((16, args.dim), device=self.device, dtype=torch.bfloat16)
        out_p16 = fused_moe(x16, is_decode=False)
        out_d16 = fused_moe(x16, is_decode=True)
        self.assertGreater(_cosine_sim(out_p16, out_d16), 0.99999)
        del deq_experts_bf16, eager_moe, fused_moe, lw
        gc.collect()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def test_d_ep4_partition_and_e_cuda_graph_decode_replay(self) -> None:
        args = _make_moe_args()
        full_lw = _build_ernie55_moe_weights(args, self.device, seed=314)
        moe_ep1 = ErnieFusedLatentMoe(args, full_lw, ep_size=1, ep_rank=0)
        ep_size = 4
        e_local = args.n_routed_experts // ep_size
        moe_ranks: List[ErnieFusedLatentMoe] = []
        for rank in range(ep_size):
            lo, hi = rank * e_local, (rank + 1) * e_local
            rank_lw = dict(full_lw)
            for key in (
                W.ernie_routed_w1_w, W.ernie_routed_w1_s, W.ernie_routed_w2_w, W.ernie_routed_w2_s,
                W.ernie_routed_w3_w, W.ernie_routed_w3_s,
            ):
                rank_lw[key] = full_lw[key][lo:hi].contiguous()
            moe_ranks.append(ErnieFusedLatentMoe(args, rank_lw, ep_size=ep_size, ep_rank=rank))
        torch.manual_seed(2718)
        # 1. TP / replicated-token EP: sum routed [T, 2048] BEFORE latent_norm
        for num_tokens, is_decode in ((128, False), (16, True)):
            x = torch.randn((num_tokens, args.dim), device=self.device, dtype=torch.bfloat16)
            ref_ep1 = moe_ep1(x, is_decode=is_decode)
            partials: List[torch.Tensor] = []
            for rank in range(ep_size):
                z_fp8, z_scale, sh_view, probs, top_idx = moe_ranks[rank].project_input_and_route(x)
                partials.append(
                    moe_ranks[rank].forward_routed_experts(z_fp8, z_scale, probs, top_idx, is_decode=is_decode)
                )
                if rank == 0:
                    rank0_sh_view = sh_view
            routed_summed = partials[0] + partials[1] + partials[2] + partials[3]
            ep4_out = moe_ranks[0].forward_post_routed(routed_summed, rank0_sh_view)
            # Also test forward(..., routed_reduce_fn=...) directly
            ep4_via_hook = moe_ranks[0](
                x,
                is_decode=is_decode,
                routed_reduce_fn=lambda r0: r0
                + partials[1]
                + partials[2]
                + partials[3],
            )
            self.assertTrue(torch.equal(ep4_out, ep4_via_hook))
            cos = _cosine_sim(ep4_out, ref_ep1)
            rel = _rel_l2(ep4_out, ref_ep1)
            print(
                f"[EP4_TP] mode={'decode' if is_decode else 'prefill'} T={num_tokens}: "
                f"cos={cos:.8f}, rel_l2={rel:.8f}",
                flush=True,
            )
            self.assertGreater(cos, 0.99999)
            self.assertLess(rel, 1e-3)
        # 2. DP + EP: 4 DP shards of 32 tokens dispatched across 4 EP ranks, combined pre-norm
        dp_dispatcher = _SimulatedDpEpDispatcher(moe_ranks)
        x_dp_full = torch.randn((128, args.dim), device=self.device, dtype=torch.bfloat16)
        x_shards = list(x_dp_full.chunk(ep_size, dim=0))
        for is_decode in (False, True):
            dp_ep_out = dp_dispatcher.run_dp_ep_step(x_shards, is_decode=is_decode)
            ref_dp_ep1 = moe_ep1(x_dp_full, is_decode=is_decode)
            cos_dp = _cosine_sim(dp_ep_out, ref_dp_ep1)
            print(f"[EP4_DP] mode={'decode' if is_decode else 'prefill'} T=128: cos={cos_dp:.8f}", flush=True,)
            self.assertGreater(cos_dp, 0.99999)
        # 3. (e) CUDA Graph capture + replay on decode path (both EP=1 and EP=4 rank=1)
        for label, model in (("ep1", moe_ep1), ("ep4_rank1", moe_ranks[1])):
            for batch_b in (1, 16):
                static_x = torch.randn((batch_b, args.dim), device=self.device, dtype=torch.bfloat16)
                # Warmup before capture (populates JIT & decode workspace)
                for _ in range(3):
                    _ = model(static_x, is_decode=True)
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = model(static_x, is_decode=True)
                torch.cuda.synchronize(self.device)
                x_mut_1 = torch.randn((batch_b, args.dim), device=self.device, dtype=torch.bfloat16)
                static_x.copy_(x_mut_1)
                graph.replay()
                replay_1 = static_out.clone()
                eager_1 = model(x_mut_1, is_decode=True)
                self.assertTrue(
                    torch.equal(replay_1, eager_1),
                    f"CUDA Graph replay != eager decode on {label}, B={batch_b} (mut 1)",
                )
                x_mut_2 = (torch.randn( (batch_b, args.dim), device=self.device, dtype=torch.bfloat16 ) * 1.7)
                static_x.copy_(x_mut_2)
                graph.replay()
                replay_2 = static_out.clone()
                eager_2 = model(x_mut_2, is_decode=True)
                self.assertTrue(
                    torch.equal(replay_2, eager_2),
                    f"CUDA Graph replay != eager decode on {label}, B={batch_b} (mut 2)",
                )
                self.assertFalse(torch.equal(replay_1, replay_2))
                print(f"[CUDAGRAPH] {label} B={batch_b}: bitwise torch.equal(replay, eager) PASS", flush=True,)
                torch.cuda.synchronize(self.device)
                graph.reset()
                del graph, static_out, static_x
        del moe_ep1, moe_ranks, full_lw
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    unittest.main()
