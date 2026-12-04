"""SM100/SM103 correctness, EP, DP+EP dispatcher, and CUDA-Graph tests for ERNIE-5.5 Fused MoE."""

import copy
import gc
import math
import threading
import unittest
from typing import Dict, List, Optional, Tuple
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.fused_moe import (
    ErnieDpEpDispatcher,
    ErnieFusedLatentMoe,
    ErnieFusedSplitFeatureRouter,
)
from rtp_llm.models_py.modules.ernie55.fused_moe import dp_ep_dispatcher as _disp_mod
from rtp_llm.models_py.modules.ernie55.fused_moe import (
    fused_situ_glu_fp8_quant,
    fused_situ_glu_prob_fp8_quant_contiguous,
    fused_situ_glu_prob_fp8_quant_masked,
    fused_split_feature_route_from_logits,
)
from rtp_llm.models_py.modules.ernie55.fused_moe import (
    latent_moe_fp8 as _latent_moe_mod,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    _situ_glu_prob_fp8_quant_2d_kernel,
    allocate_contiguous_fp8_scale,
    allocate_masked_fp8_scale,
)
from rtp_llm.models_py.modules.ernie55.moe import (
    ErnieLatentMoe,
    ErnieSplitFeatureRouter,
)
from rtp_llm.models_py.modules.ernie55.quant import situ_glu
from rtp_llm.ops.compute_ops import rtp_llm_ops
from rtp_llm.test.community.ernie55.synth_fixtures import cosine_sim as _cosine_sim
from rtp_llm.test.community.ernie55.synth_fixtures import (
    dequant_experts as _dequant_experts,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    find_free_port as _find_free_port,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    quant_fp8 as _quant_block_fp8_ue8m0_fast,
)
from rtp_llm.test.community.ernie55.synth_fixtures import rel_l2 as _rel_l2
from rtp_llm.test.community.ernie55.synth_fixtures import (
    triton_cache_size as _triton_cache_size,
)
from rtp_llm.utils.model_weight import W


def _ref_situ_glu_prob_fp32(
    gate_up: torch.Tensor,
    probs: torch.Tensor | None,
    beta: float = 4.0,
    beta_lin: float | None = 25.0,
    *,
    up_col_offset: int = 0,
    size_n: int | None = None,
) -> torch.Tensor:
    if size_n is not None or up_col_offset > 0:
        n = (
            int(size_n)
            if size_n is not None
            else int(gate_up.shape[-1]) - int(up_col_offset)
        )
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
    act_f32: torch.Tensor,
    eps: float = 1e-10,
    *,
    use_ue8m0: bool | None = None,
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
    q_pad = (
        (gv / sf.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(*shape[:-1], n_pad)
    )
    return q_pad[..., :n].contiguous(), sf


def _dequant_1x128_packed_ue8m0(
    q_fp8: torch.Tensor, packed_scale: torch.Tensor
) -> torch.Tensor:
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


def _count_triton_compiled(jit_fn) -> int:
    try:
        device_caches = jit_fn.device_caches
    except AttributeError:
        return len(jit_fn.cache)
    return sum(len(v[0]) for v in device_caches.values())


def _qdq_1x128_ue8m0(x: torch.Tensor) -> torch.Tensor:
    q, sf = _ref_quant_1x128_ue8m0(x.to(torch.float32))
    scale_cols = sf.repeat_interleave(128, dim=-1)[..., : x.shape[-1]]
    return q.to(torch.float32) * scale_cols


def _make_moe_args(**overrides) -> Ernie55Args:
    defaults = dict(
        dim=4096,
        moe_latent_size=2048,
        moe_inter_dim=2048,
        n_routed_experts=512,
        n_activated_experts=10,
        n_shared_experts=1,
        norm_topk_prob=True,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        norm_eps=1e-6,
    )
    defaults.update(overrides)
    return Ernie55Args(**defaults)


def _fp32_ue8m0_latent_moe_oracle(
    eager_moe: ErnieLatentMoe,
    deq_experts_bf16: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    probs: torch.Tensor,
    top_indices: torch.Tensor,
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
    t_rows = torch.arange(z.shape[0], device=z.device).repeat_interleave(
        args.n_activated_experts
    )
    order = flat_i.argsort()
    sorted_experts = flat_i[order]
    sorted_tokens = t_rows[order]
    sorted_p = flat_p[order].to(torch.float32)
    boundaries = torch.searchsorted(
        sorted_experts,
        torch.arange(
            args.n_routed_experts + 1, device=z.device, dtype=sorted_experts.dtype
        ),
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
            torch.cat([gate, up], dim=-1),
            sorted_p[lo:hi],
            args.activation_situ_beta,
            args.activation_situ_linear_beta,
        )
        act_q = _qdq_1x128_ue8m0(act_p)
        out_e = F.linear(act_q, e_w2[e].to(torch.float32)).to(torch.bfloat16)
        routed.index_add_(0, tokens, out_e.to(torch.float32))

    routed_bf16 = routed.to(torch.bfloat16)
    normed = (
        eager_moe.latent_norm(routed_bf16)
        if eager_moe.latent_norm is not None
        else routed_bf16
    )
    normed_q = _qdq_1x128_ue8m0(normed)
    y = F.linear(normed_q, eager_moe.fc2_latent.weight.to(torch.float32))
    if eager_moe.has_shared:
        sh_g = F.linear(xq, eager_moe.shared_w1.weight.to(torch.float32)).to(
            torch.bfloat16
        )
        sh_u = F.linear(xq, eager_moe.shared_w3.weight.to(torch.float32)).to(
            torch.bfloat16
        )
        sh_act = _ref_situ_glu_prob_fp32(
            torch.cat([sh_g, sh_u], dim=-1),
            None,
            args.activation_situ_beta,
            args.activation_situ_linear_beta,
        )
        sh_q = _qdq_1x128_ue8m0(sh_act)
        y = y + F.linear(sh_q, eager_moe.shared_w2.weight.to(torch.float32))
    return y.to(torch.bfloat16)


def _build_ernie55_moe_weights(
    args: Ernie55Args,
    device: torch.device,
    seed: int = 1234,
    num_local_experts: int | None = None,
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
        return (
            torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std
        ).to(torch.bfloat16)

    fc1_w, fc1_s = _quant_block_fp8_ue8m0_fast(rand_bf16((lat, h), h))
    fc2_w, fc2_s = _quant_block_fp8_ue8m0_fast(rand_bf16((h, lat), lat))
    rw1_w, rw1_s = _quant_block_fp8_ue8m0_fast(rand_bf16((e_store, inter, lat), lat))
    rw2_w, rw2_s = _quant_block_fp8_ue8m0_fast(rand_bf16((e_store, lat, inter), inter))
    rw3_w, rw3_s = _quant_block_fp8_ue8m0_fast(rand_bf16((e_store, inter, lat), lat))

    router_w = rand_bf16((e_global, h), h).to(torch.float32)
    router_w1 = rand_bf16((e_global, h), h).to(torch.float32)
    router_bias = (
        torch.randn((e_global,), generator=gen, device=device, dtype=torch.float32)
        * 0.05
    )
    router_rho = (
        torch.rand((e_global,), generator=gen, device=device, dtype=torch.float32) + 2.5
    )
    latent_norm = (
        torch.rand((lat,), generator=gen, device=device, dtype=torch.float32) * 0.4
        + 0.8
    ).to(torch.bfloat16)

    lw: Dict[str, torch.Tensor] = {
        W.ernie_router_w: router_w,
        W.ernie_router_w1: router_w1,
        W.ernie_router_bias: router_bias,
        W.ernie_router_rho: router_rho,
        W.ernie_moe_fc1_latent_w: fc1_w,
        W.ernie_moe_fc1_latent_s: fc1_s,
        W.ernie_moe_fc2_latent_w: fc2_w,
        W.ernie_moe_fc2_latent_s: fc2_s,
        W.ernie_moe_latent_norm: latent_norm,
        W.ernie_routed_w1_w: rw1_w,
        W.ernie_routed_w1_s: rw1_s,
        W.ernie_routed_w2_w: rw2_w,
        W.ernie_routed_w2_s: rw2_s,
        W.ernie_routed_w3_w: rw3_w,
        W.ernie_routed_w3_s: rw3_s,
    }
    if args.n_shared_experts > 0:
        sh_inter = inter * args.n_shared_experts
        sw1_w, sw1_s = _quant_block_fp8_ue8m0_fast(rand_bf16((sh_inter, h), h))
        sw2_w, sw2_s = _quant_block_fp8_ue8m0_fast(rand_bf16((h, sh_inter), sh_inter))
        sw3_w, sw3_s = _quant_block_fp8_ue8m0_fast(rand_bf16((sh_inter, h), h))
        lw.update(
            {
                W.ernie_shared_w1_w: sw1_w,
                W.ernie_shared_w1_s: sw1_s,
                W.ernie_shared_w2_w: sw2_w,
                W.ernie_shared_w2_s: sw2_s,
                W.ernie_shared_w3_w: sw3_w,
                W.ernie_shared_w3_s: sw3_s,
            }
        )
    return lw


class _InProcessEpCommHub:
    """Deterministic barrier-synchronized multi-rank EP communicator on 1 GPU."""

    def __init__(self, ep_size: int):
        self.ep_size = ep_size
        self.launch_lock = threading.Lock()
        self._b1 = threading.Barrier(ep_size)
        self._b2 = threading.Barrier(ep_size)
        self._slots: List[Optional[torch.Tensor]] = [None] * ep_size
        self._ag_out: Optional[torch.Tensor] = None
        self._rs_out: Optional[torch.Tensor] = None
        self.int64_token_count_allgathers: int = 0
        self.total_allgathers: int = 0
        self.total_reducescatters: int = 0

    def abort(self) -> None:
        self._b1.abort()
        self._b2.abort()

    def rank_comm(self, rank: int) -> "_RankEpComm":
        return _RankEpComm(self, rank)


class _RankEpComm:
    def __init__(self, hub: _InProcessEpCommHub, rank: int):
        self.hub = hub
        self.rank = rank

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        assert (
            tensor.is_contiguous()
        ), f"all_gather input must be contiguous, got {tensor.stride()}"
        self.hub._slots[self.rank] = tensor
        torch.cuda.synchronize()
        self.hub.launch_lock.release()
        try:
            leader = self.hub._b1.wait()
            if leader == 0:
                self.hub.total_allgathers += 1
                if tensor.dtype == torch.int64 and tensor.numel() == 1:
                    self.hub.int64_token_count_allgathers += 1
                self.hub._ag_out = torch.cat(
                    [t for t in self.hub._slots if t is not None], dim=0
                ).contiguous()
                torch.cuda.synchronize()
            self.hub._b2.wait()
            assert self.hub._ag_out is not None
            out = self.hub._ag_out.clone()
        finally:
            self.hub.launch_lock.acquire()
        return out

    def reduce_scatter(self, tensor: torch.Tensor) -> torch.Tensor:
        assert (
            tensor.is_contiguous()
        ), f"reduce_scatter input must be contiguous, got {tensor.stride()}"
        self.hub._slots[self.rank] = tensor
        torch.cuda.synchronize()
        self.hub.launch_lock.release()
        try:
            leader = self.hub._b1.wait()
            if leader == 0:
                self.hub.total_reducescatters += 1
                stacked = torch.stack(
                    [t for t in self.hub._slots if t is not None], dim=0
                )
                self.hub._rs_out = stacked.sum(dim=0).contiguous()
                torch.cuda.synchronize()
            self.hub._b2.wait()
            assert self.hub._rs_out is not None
            chunk = self.hub._rs_out.shape[0] // self.hub.ep_size
            out = self.hub._rs_out[
                self.rank * chunk : (self.rank + 1) * chunk
            ].contiguous()
        finally:
            self.hub.launch_lock.acquire()
        return out


class _GraphSafePeerReplayComm:
    """Single-stream CUDA-Graph-safe comm_override backed by pre-staged peer GPU buffers."""

    def __init__(
        self,
        ep_size: int,
        rank: int,
        peer_z_u8: Dict[int, torch.Tensor],
        peer_scale: Dict[int, torch.Tensor],
        peer_probs: Dict[int, torch.Tensor],
        peer_indices: Dict[int, torch.Tensor],
        peer_routed: List[torch.Tensor],
    ):
        self.ep_size = ep_size
        self.rank = rank
        self.peer_z_u8 = peer_z_u8
        self.peer_scale = peer_scale
        self.peer_probs = peer_probs
        self.peer_indices = peer_indices
        other_sum = torch.zeros_like(peer_routed[0])
        for r, pr in enumerate(peer_routed):
            if r != rank:
                other_sum = other_sum + pr
        chunk = other_sum.shape[0] // ep_size
        self.other_rank_chunk = other_sum[
            rank * chunk : (rank + 1) * chunk
        ].contiguous()
        self._ag_step = 0

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        slot = self._ag_step % 4
        self._ag_step += 1
        peer_map = (
            self.peer_z_u8,
            self.peer_scale,
            self.peer_probs,
            self.peer_indices,
        )[slot]
        parts = [tensor if r == self.rank else peer_map[r] for r in range(self.ep_size)]
        return torch.cat(parts, dim=0)

    def reduce_scatter(self, tensor: torch.Tensor) -> torch.Tensor:
        chunk = tensor.shape[0] // self.ep_size
        my_chunk = tensor[self.rank * chunk : (self.rank + 1) * chunk]
        return my_chunk + self.other_rank_chunk


class _SimulatedDpEpDispatcher:
    """Single-GPU simulator of 4-rank DP+EP all-to-all dispatch & pre-norm combine."""

    def __init__(self, models_by_rank: List[ErnieFusedLatentMoe]):
        self.models = models_by_rank

    def run_dp_ep_step(
        self, x_shards: List[torch.Tensor], is_decode: bool
    ) -> torch.Tensor:
        projected = [
            m.project_input_and_route(xs) for m, xs in zip(self.models, x_shards)
        ]
        all_z_fp8 = torch.cat([p[0] for p in projected], dim=0)
        total_t = all_z_fp8.shape[0]
        # Re-pack concatenated z_scale in MN-major TMA layout for all_z_fp8
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            allocate_contiguous_fp8_scale,
        )

        all_z_scale = allocate_contiguous_fp8_scale(
            total_t,
            all_z_fp8.shape[1],
            all_z_fp8.device,
            scale_ue8m0=self.models[0].scale_ue8m0,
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
            m.forward_routed_experts(
                all_z_fp8, all_z_scale, all_probs, all_indices, is_decode=is_decode
            )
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
        _disp_mod._STAGE_GLOO_GROUPS.clear()
        _disp_mod._STAGE_GLOO_WORLD_REF = None
        _latent_moe_mod._SHARED_DECODE_WORKSPACES.clear()
        _latent_moe_mod._RETAINED_CAPTURED_DECODE_WORKSPACES.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize(cls.device)
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # (a) Router parity vs ErnieSplitFeatureRouter on E=512, k=10
    # ------------------------------------------------------------------
    def test_a_router_parity_e512_k10(self) -> None:
        torch.manual_seed(2026)
        num_experts, hidden, topk = 512, 4096, 10
        w0_bf16 = torch.randn(
            (num_experts, hidden), device=self.device, dtype=torch.bfloat16
        ) * (1.0 / math.sqrt(hidden))
        w1_bf16 = torch.randn(
            (num_experts, hidden), device=self.device, dtype=torch.bfloat16
        ) * (1.0 / math.sqrt(hidden))
        bias = (
            torch.randn((num_experts,), device=self.device, dtype=torch.float32) * 0.1
        )
        rho = torch.rand((num_experts,), device=self.device, dtype=torch.float32) + 2.5
        lw = {
            W.ernie_router_w: w0_bf16.to(torch.float32),
            W.ernie_router_w1: w1_bf16.to(torch.float32),
            W.ernie_router_bias: bias,
            W.ernie_router_rho: rho,
        }

        ref_router = ErnieSplitFeatureRouter(lw)
        fused_router = ErnieFusedSplitFeatureRouter(lw, topk=topk, topk_norm=True)

        # 1. Exact post-GEMM Triton kernel parity (single-stage & two-stage)
        logits_01 = torch.randn(
            (257, 2 * num_experts), device=self.device, dtype=torch.float32
        )
        s_ref = torch.sigmoid(logits_01[:, :num_experts]) + torch.sigmoid(
            logits_01[:, num_experts:]
        )
        p_ref_exact, idx_ref_exact = ref_router.routing(
            s_ref, topk=topk, topk_norm=True
        )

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
            x = torch.randn(
                (num_tokens, hidden), device=self.device, dtype=torch.bfloat16
            )
            p_ref, idx_ref = ref_router.routing(
                ref_router.gating(x), topk=topk, topk_norm=True
            )
            p_fused, idx_fused = fused_router(x)
            self.assertEqual(p_fused.shape, (num_tokens, topk))
            self.assertEqual(idx_fused.shape, (num_tokens, topk))
            self.assertEqual(p_fused.dtype, torch.float32)
            self.assertEqual(idx_fused.dtype, torch.int32)

            exact_slot_match = (
                (idx_fused.to(torch.int64) == idx_ref).to(torch.float32).mean().item()
            )
            self.assertGreater(
                exact_slot_match,
                0.999,
                f"Router top-10 slot match {exact_slot_match:.6f} too low at T={num_tokens}",
            )
            matched_rows = (idx_fused.to(torch.int64) == idx_ref).all(dim=-1)
            if matched_rows.any():
                torch.testing.assert_close(
                    p_fused[matched_rows],
                    p_ref[matched_rows],
                    rtol=1e-5,
                    atol=1e-5,
                )

    # ------------------------------------------------------------------
    # (b) situ_quant Triton kernel parity vs FP32 reference + DeepGEMM pack
    # ------------------------------------------------------------------
    def test_b_situ_quant_parity_and_no_m_specialization(self) -> None:
        use_ue8m0 = is_deep_gemm_e8m0_used()
        from deep_gemm.utils.layout import (
            get_mn_major_tma_aligned_packed_ue8m0_tensor,
            get_mn_major_tma_aligned_tensor,
        )

        def _pack_ref_scale(sf: torch.Tensor) -> torch.Tensor:
            if use_ue8m0:
                return get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)
            return get_mn_major_tma_aligned_tensor(sf)

        torch.manual_seed(42)
        # 1. Contiguous layout with routing probs (including zero-prob padded rows)
        compiled_after_first_m: int | None = None
        for m_rows in (1, 5, 7, 16, 33, 64, 128, 300):
            n = 2048
            gate_up = torch.randn(
                (m_rows, 2 * n), device=self.device, dtype=torch.bfloat16
            )
            probs = torch.rand((m_rows,), device=self.device, dtype=torch.float32) * 0.5
            if m_rows >= 16:
                probs[-4:] = 0.0
                # Put NaNs in gate_up on zero-prob padded rows to verify safe skip!
                gate_up[-4:] = float("nan")

            q_out, s_out = fused_situ_glu_prob_fp8_quant_contiguous(
                gate_up, probs, beta=4.0, beta_lin=25.0
            )
            if compiled_after_first_m is None:
                compiled_after_first_m = _count_triton_compiled(
                    _situ_glu_prob_fp8_quant_2d_kernel
                )

            gate_up_clean = torch.where(
                torch.isnan(gate_up), torch.zeros_like(gate_up), gate_up
            )
            ref_act = _ref_situ_glu_prob_fp32(gate_up_clean, probs, 4.0, 25.0)
            ref_q, ref_sf = _ref_quant_1x128_ue8m0(ref_act, use_ue8m0=use_ue8m0)
            ref_packed = _pack_ref_scale(ref_sf)

            self.assertEqual(s_out.shape, ref_packed.shape)
            self.assertEqual(s_out.stride(), ref_packed.stride())
            if use_ue8m0:
                self.assertTrue(
                    torch.equal(s_out, ref_packed),
                    f"Contiguous packed UE8M0 scale mismatch at M={m_rows}",
                )
                self.assertTrue(
                    torch.equal(q_out.view(torch.uint8), ref_q.view(torch.uint8)),
                    f"Contiguous FP8 byte mismatch at M={m_rows}",
                )
            else:
                torch.testing.assert_close(s_out, ref_packed, rtol=1e-6, atol=1e-7)
            deq = _dequant_1x128_packed_ue8m0(q_out, s_out)
            self.assertFalse(torch.isnan(deq).any())
            if ref_act.norm().item() > 0:
                self.assertGreater(_cosine_sim(deq, ref_act), 0.999)

        # Verify ZERO new kernel compilations across all remaining 7 M values (1 cubin)
        compiled_after_all_m = _count_triton_compiled(
            _situ_glu_prob_fp8_quant_2d_kernel
        )
        self.assertEqual(
            compiled_after_all_m,
            compiled_after_first_m,
            f"Expected 0 M-specializations across 8 M values, got {compiled_after_first_m} -> {compiled_after_all_m}",
        )

        # 2. Masked 3D layout (including empty experts masked_m=0 and partial experts)
        e_loc, m_max, n = 16, 128, 2048
        gate_up_3d = torch.randn(
            (e_loc, m_max, 2 * n), device=self.device, dtype=torch.bfloat16
        )
        probs_3d = torch.rand((e_loc, m_max), device=self.device, dtype=torch.float32)
        masked_m = torch.tensor(
            [0, 1, 0, 5, 16, 33, 64, 128, 0, 2, 7, 19, 0, 48, 99, 12],
            device=self.device,
            dtype=torch.int32,
        )

        for beta_lin in (25.0, None):
            q_3d, s_3d = fused_situ_glu_prob_fp8_quant_masked(
                gate_up_3d, probs_3d, masked_m, beta=4.0, beta_lin=beta_lin
            )
            ref_act_3d = _ref_situ_glu_prob_fp32(gate_up_3d, probs_3d, 4.0, beta_lin)
            ref_q_3d, ref_sf_3d = _ref_quant_1x128_ue8m0(
                ref_act_3d, use_ue8m0=use_ue8m0
            )
            ref_packed_3d = _pack_ref_scale(ref_sf_3d)

            self.assertEqual(s_3d.shape, ref_packed_3d.shape)
            self.assertEqual(s_3d.stride(), ref_packed_3d.stride())
            for e in range(e_loc):
                vm = int(masked_m[e].item())
                if vm == 0:
                    continue
                if use_ue8m0:
                    self.assertTrue(torch.equal(s_3d[e, :vm], ref_packed_3d[e, :vm]))
                    # With exact power-of-2 UE8M0 scale, verify <= 1 FP8 bin at libdevice vs Sleef tie midpoints
                    q_u8 = q_3d[e, :vm].view(torch.uint8).to(torch.int32)
                    rq_u8 = ref_q_3d[e, :vm].view(torch.uint8).to(torch.int32)
                    q_ord = torch.where(
                        (q_u8 & 0x7F) == 0,
                        0,
                        torch.where(q_u8 >= 0x80, -(q_u8 & 0x7F), q_u8),
                    )
                    rq_ord = torch.where(
                        (rq_u8 & 0x7F) == 0,
                        0,
                        torch.where(rq_u8 >= 0x80, -(rq_u8 & 0x7F), rq_u8),
                    )
                    self.assertLessEqual(int((q_ord - rq_ord).abs().max().item()), 1)
                    # Triton "/" lowers to div.full.f32 (<=2-ulp approximate,
                    # MUFU.RCP-based; per-target SASS even from byte-identical
                    # PTX) while this torch reference divides exactly (div.rn
                    # / mul-by-reciprocal), so the kernel activation differs
                    # from the reference by 1-2 fp32 ulps on ~9.5% of
                    # elements on every architecture.  A FP8 byte flips only
                    # when an element sits within that distance of a
                    # quantization tie midpoint (<=4 such near-tie elements
                    # per expert on this seed-42 data, <=8 even for an
                    # 8-ulp divergence), and which of them flips is
                    # arch-dependent: measured 0-1 flips on sm89/sm103 vs
                    # 1-3 (rate 1.48e-5) on sm120.  The absolute budget of 8
                    # gives >=2x headroom over the at-risk census and ~2.7x
                    # over the observed worst; a real quantization bug shows
                    # up as ordinal violations (caught by the <=1-bin assert
                    # above), scale inequality, or mismatch rates >= 1e-2.
                    mismatches = int((q_u8 != rq_u8).sum().item())
                    self.assertLessEqual(mismatches, 8)
                else:
                    torch.testing.assert_close(
                        s_3d[e, :vm], ref_packed_3d[e, :vm], rtol=1e-6, atol=1e-7
                    )
                    deq_e = _dequant_1x128_packed_ue8m0(q_3d[e, :vm], s_3d[e, :vm])
                    self.assertGreater(_cosine_sim(deq_e, ref_act_3d[e, :vm]), 0.999)

        # 3. Shared expert & layer-0 dense MLP (N=14336) p=1 FP8 quant
        dense_gu = torch.randn(
            (64, 2 * 14336), device=self.device, dtype=torch.bfloat16
        )
        q_dense, s_dense = fused_situ_glu_fp8_quant(dense_gu, beta=4.0, beta_lin=25.0)
        ref_dense_act = _ref_situ_glu_prob_fp32(dense_gu, None, 4.0, 25.0)
        ref_dense_q, ref_dense_sf = _ref_quant_1x128_ue8m0(
            ref_dense_act, use_ue8m0=use_ue8m0
        )
        ref_dense_packed = _pack_ref_scale(ref_dense_sf)
        if use_ue8m0:
            self.assertTrue(torch.equal(s_dense, ref_dense_packed))
            self.assertTrue(
                torch.equal(q_dense.view(torch.uint8), ref_dense_q.view(torch.uint8))
            )
        else:
            torch.testing.assert_close(s_dense, ref_dense_packed, rtol=1e-6, atol=1e-7)
            self.assertGreater(
                _cosine_sim(
                    _dequant_1x128_packed_ue8m0(q_dense, s_dense), ref_dense_act
                ),
                0.999,
            )

    # ------------------------------------------------------------------
    # (c) Full ErnieFusedLatentMoe prefill (T=300) & decode (T=1, 16) vs ErnieLatentMoe
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def test_c_full_latent_moe_prefill_and_decode_parity(self) -> None:
        args = _make_moe_args()
        lw = _build_ernie55_moe_weights(args, self.device, seed=77)
        eager_moe = ErnieLatentMoe(args, lw)
        fused_moe = ErnieFusedLatentMoe(args, lw)

        # Verify ZERO BF16 expert weights in ErnieFusedLatentMoe
        expected_w_scale_dtype = (
            torch.int32 if is_deep_gemm_e8m0_used() else torch.float32
        )
        self.assertEqual(fused_moe.w13_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(fused_moe.w2_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(fused_moe.w13_scale.dtype, expected_w_scale_dtype)
        self.assertEqual(fused_moe.w2_scale.dtype, expected_w_scale_dtype)
        self.assertEqual(fused_moe.fc1_shared_w13_w.shape, (6144, 4096))
        self.assertEqual(fused_moe.fc2_shared_w2_w.shape, (4096, 4096))

        deq_experts_bf16 = (
            _dequant_experts(
                eager_moe.experts_w1, eager_moe.experts_w1_s, torch.bfloat16
            ),
            _dequant_experts(
                eager_moe.experts_w2, eager_moe.experts_w2_s, torch.bfloat16
            ),
            _dequant_experts(
                eager_moe.experts_w3, eager_moe.experts_w3_s, torch.bfloat16
            ),
        )

        torch.manual_seed(99)
        for num_tokens, is_decode in ((300, False), (1, True), (16, True)):
            x = torch.randn(
                (num_tokens, args.dim), device=self.device, dtype=torch.bfloat16
            )
            scores_ref = eager_moe.router.gating(x)
            probs_ref, idx_ref = eager_moe.router.routing(
                scores_ref, args.n_activated_experts, topk_norm=args.norm_topk_prob
            )
            ref_out = eager_moe(x)
            ue8m0_oracle_out = _fp32_ue8m0_latent_moe_oracle(
                eager_moe, deq_experts_bf16, x, probs_ref, idx_ref
            )

            # 1. Per-stage parity vs BF16 eager (> 0.999 on every single stage)
            z_fp8, z_scale, sh_gu_fused, _, _ = fused_moe.project_input_and_route(
                x, routing_override=(probs_ref, idx_ref)
            )
            z_deq = _dequant_1x128_packed_ue8m0(z_fp8, z_scale)
            z_bf16_ref = eager_moe.fc1_latent(x)
            stage1_cos = _cosine_sim(z_deq, z_bf16_ref)
            self.assertGreater(
                stage1_cos,
                0.999,
                f"Stage-1 fc1_latent+z_quant cos {stage1_cos:.6f} <= 0.999 at T={num_tokens}",
            )

            routed_probe = torch.randn(
                (num_tokens, args.moe_latent_size),
                device=self.device,
                dtype=torch.bfloat16,
            )
            post_fused = fused_moe.forward_post_routed(routed_probe, sh_gu_fused)
            sh_ref = situ_glu(
                torch.cat([eager_moe.shared_w1(x), eager_moe.shared_w3(x)], dim=-1),
                beta=args.activation_situ_beta,
                beta_lin=args.activation_situ_linear_beta,
            )
            post_bf16_ref = eager_moe.fc2_latent(
                eager_moe.latent_norm(routed_probe)
            ) + eager_moe.shared_w2(sh_ref)
            stage4_cos = _cosine_sim(post_fused, post_bf16_ref)
            self.assertGreater(
                stage4_cos,
                0.999,
                f"Stage-4 latent_norm+fc2+shared_w2 cos {stage4_cos:.6f} <= 0.999 at T={num_tokens}",
            )

            # 2. Full 4-stage routing replay vs independent FP32 1x128-UE8M0 oracle (> 0.9999)
            replay_out = fused_moe(
                x, is_decode=is_decode, routing_override=(probs_ref, idx_ref)
            )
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
                cos_ue8m0,
                min_fp32_oracle_cos,
                f"Cosine vs FP32-1x128 oracle {cos_ue8m0:.6f} <= {min_fp32_oracle_cos} at T={num_tokens}",
            )
            self.assertLess(
                rel_ue8m0,
                max_fp32_oracle_rel,
                f"Rel L2 vs FP32-1x128 oracle {rel_ue8m0:.6f} >= {max_fp32_oracle_rel} at T={num_tokens}",
            )
            self.assertLess(
                abs(cos_bf16 - band_cos),
                3e-4,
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

    # ------------------------------------------------------------------
    # (d) Simulated 4-rank EP partition (ep_size=4, ep_rank=0..3) & CUDA Graph (e)
    # ------------------------------------------------------------------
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
                W.ernie_routed_w1_w,
                W.ernie_routed_w1_s,
                W.ernie_routed_w2_w,
                W.ernie_routed_w2_s,
                W.ernie_routed_w3_w,
                W.ernie_routed_w3_s,
            ):
                rank_lw[key] = full_lw[key][lo:hi].contiguous()
            moe_ranks.append(
                ErnieFusedLatentMoe(args, rank_lw, ep_size=ep_size, ep_rank=rank)
            )

        torch.manual_seed(2718)
        # 1. TP / replicated-token EP: sum routed [T, 2048] BEFORE latent_norm
        for num_tokens, is_decode in ((128, False), (16, True)):
            x = torch.randn(
                (num_tokens, args.dim), device=self.device, dtype=torch.bfloat16
            )
            ref_ep1 = moe_ep1(x, is_decode=is_decode)

            partials: List[torch.Tensor] = []
            for rank in range(ep_size):
                z_fp8, z_scale, sh_view, probs, top_idx = moe_ranks[
                    rank
                ].project_input_and_route(x)
                partials.append(
                    moe_ranks[rank].forward_routed_experts(
                        z_fp8, z_scale, probs, top_idx, is_decode=is_decode
                    )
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
        x_dp_full = torch.randn(
            (128, args.dim), device=self.device, dtype=torch.bfloat16
        )
        x_shards = list(x_dp_full.chunk(ep_size, dim=0))
        for is_decode in (False, True):
            dp_ep_out = dp_dispatcher.run_dp_ep_step(x_shards, is_decode=is_decode)
            ref_dp_ep1 = moe_ep1(x_dp_full, is_decode=is_decode)
            cos_dp = _cosine_sim(dp_ep_out, ref_dp_ep1)
            print(
                f"[EP4_DP] mode={'decode' if is_decode else 'prefill'} T=128: cos={cos_dp:.8f}",
                flush=True,
            )
            self.assertGreater(cos_dp, 0.99999)

        # 3. (e) CUDA Graph capture + replay on decode path (both EP=1 and EP=4 rank=1)
        for label, model in (("ep1", moe_ep1), ("ep4_rank1", moe_ranks[1])):
            for batch_b in (1, 16):
                static_x = torch.randn(
                    (batch_b, args.dim), device=self.device, dtype=torch.bfloat16
                )
                # Warmup before capture (populates JIT & decode workspace)
                for _ in range(3):
                    _ = model(static_x, is_decode=True)
                torch.cuda.synchronize(self.device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = model(static_x, is_decode=True)
                torch.cuda.synchronize(self.device)

                x_mut_1 = torch.randn(
                    (batch_b, args.dim), device=self.device, dtype=torch.bfloat16
                )
                static_x.copy_(x_mut_1)
                graph.replay()
                replay_1 = static_out.clone()
                eager_1 = model(x_mut_1, is_decode=True)
                self.assertTrue(
                    torch.equal(replay_1, eager_1),
                    f"CUDA Graph replay != eager decode on {label}, B={batch_b} (mut 1)",
                )

                x_mut_2 = (
                    torch.randn(
                        (batch_b, args.dim), device=self.device, dtype=torch.bfloat16
                    )
                    * 1.7
                )
                static_x.copy_(x_mut_2)
                graph.replay()
                replay_2 = static_out.clone()
                eager_2 = model(x_mut_2, is_decode=True)
                self.assertTrue(
                    torch.equal(replay_2, eager_2),
                    f"CUDA Graph replay != eager decode on {label}, B={batch_b} (mut 2)",
                )
                self.assertFalse(torch.equal(replay_1, replay_2))
                print(
                    f"[CUDAGRAPH] {label} B={batch_b}: bitwise torch.equal(replay, eager) PASS",
                    flush=True,
                )
                torch.cuda.synchronize(self.device)
                graph.reset()
                del graph, static_out, static_x

        del moe_ep1, moe_ranks, full_lw
        gc.collect()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def test_g_mixed_dp_ep_prefill_decode_guard_and_zero_aten_ws(self) -> None:
        args = _make_moe_args(n_routed_experts=64, n_activated_experts=8)
        full_lw = _build_ernie55_moe_weights(args, self.device, seed=2026)
        moe_ep1 = ErnieFusedLatentMoe(args, full_lw, ep_size=1, ep_rank=0).eval()
        ep_size = 8
        e_local = args.n_routed_experts // ep_size
        moe_ranks: List[ErnieFusedLatentMoe] = []
        for r in range(ep_size):
            lo, hi = r * e_local, (r + 1) * e_local
            rank_lw = dict(full_lw)
            for key in (
                W.ernie_routed_w1_w,
                W.ernie_routed_w1_s,
                W.ernie_routed_w2_w,
                W.ernie_routed_w2_s,
                W.ernie_routed_w3_w,
                W.ernie_routed_w3_s,
            ):
                rank_lw[key] = full_lw[key][lo:hi].contiguous()
            moe_ranks.append(
                ErnieFusedLatentMoe(args, rank_lw, ep_size=ep_size, ep_rank=r).eval()
            )

        # 1. Mixed DP+EP guard: outside CUDA graph capture, num_tokens > decode_threshold
        # must NEVER enter _execute_routed_decode_masked even if a peer DP rank passed is_decode=True.
        self.assertFalse(moe_ranks[0]._should_use_decode(65536, is_decode=True))
        self.assertTrue(moe_ranks[0]._should_use_decode(16, is_decode=True))

        # 2. Cross-layer shared _DecodeMaskedWorkspace + zero at::native fresh allocation.
        ws_shared_0 = moe_ranks[0]._get_decode_workspace(self.device, 128)
        ws_shared_1 = moe_ranks[1]._get_decode_workspace(self.device, 128)
        self.assertIs(ws_shared_0, ws_shared_1)
        moe_ranks[0]._decode_workspaces.clear()
        torch.cuda.synchronize(self.device)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            ws = moe_ranks[0]._get_decode_workspace(self.device, 128)
            torch.cuda.synchronize(self.device)
        events = list(prof.events())
        del prof
        gc.collect()
        bad_aten = [
            e.name
            for e in events
            if e.device_type == torch.autograd.DeviceType.CUDA
            and ("at::native" in e.name.lower() or "elementwise" in e.name.lower())
        ]
        del events
        self.assertEqual(
            bad_aten,
            [],
            f"_get_decode_workspace emitted forbidden at::native GPU kernels: {bad_aten}",
        )
        self.assertEqual(int(ws.masked_m.abs().max().item()), 0)
        self.assertEqual(float(ws.probs_masked.abs().max().item()), 0.0)

        # 3. EP=8 exact m_padded shrink when worst_m > 16384 matches EP=1 reference.
        x_big = torch.randn((2560, args.dim), device=self.device, dtype=torch.bfloat16)
        ref_out = moe_ep1(x_big, is_decode=False)
        partials = []
        sh0 = None
        for r in range(ep_size):
            zf, zs, sh, pr, ti = moe_ranks[r].project_input_and_route(x_big)
            partials.append(
                moe_ranks[r].forward_routed_experts(zf, zs, pr, ti, is_decode=True)
            )
            if r == 0:
                sh0 = sh
        ep8_out = moe_ranks[0].forward_post_routed(sum(partials), sh0)
        self.assertGreater(_cosine_sim(ep8_out, ref_out), 0.99999)
        del moe_ep1, moe_ranks, full_lw

    @torch.inference_mode()
    def test_h_non_128_aligned_inter960_and_consume_weights(self) -> None:
        args_960 = Ernie55Args(
            dim=2048,
            moe_latent_size=1024,
            moe_inter_dim=960,
            n_routed_experts=32,
            n_activated_experts=6,
            n_shared_experts=1,
            norm_topk_prob=True,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            norm_eps=1e-6,
        )
        lw = _build_ernie55_moe_weights(args_960, self.device, seed=960)
        eager_moe = ErnieLatentMoe(args_960, lw).eval()
        fused_moe = ErnieFusedLatentMoe.from_layer_weights(
            dict(lw), args_960, consume_weights=False
        ).eval()

        self.assertEqual(fused_moe.moe_inter_dim, 960)
        self.assertEqual(fused_moe.moe_inter_dim_padded, 1024)
        self.assertEqual(fused_moe.w13_weight.shape, (32, 2048, 1024))
        self.assertEqual(fused_moe.w2_weight.shape, (32, 1024, 960))
        self.assertEqual(fused_moe.fc1_shared_w13_w.shape, (3072, 2048))

        deq_experts_bf16 = (
            _dequant_experts(
                eager_moe.experts_w1, eager_moe.experts_w1_s, torch.bfloat16
            ),
            _dequant_experts(
                eager_moe.experts_w2, eager_moe.experts_w2_s, torch.bfloat16
            ),
            _dequant_experts(
                eager_moe.experts_w3, eager_moe.experts_w3_s, torch.bfloat16
            ),
        )

        torch.manual_seed(9601)
        for num_tokens, is_decode in ((96, False), (1, True), (12, True)):
            x = torch.randn(
                (num_tokens, args_960.dim), device=self.device, dtype=torch.bfloat16
            )
            scores_ref = eager_moe.router.gating(x)
            probs_ref, idx_ref = eager_moe.router.routing(
                scores_ref, args_960.n_activated_experts, topk_norm=True
            )
            ref_out = eager_moe(x)
            oracle_out = _fp32_ue8m0_latent_moe_oracle(
                eager_moe, deq_experts_bf16, x, probs_ref, idx_ref
            )
            replay_out = fused_moe(
                x, is_decode=is_decode, routing_override=(probs_ref, idx_ref)
            )
            self.assertFalse(torch.isnan(replay_out).any())
            min_960_oracle_cos = (
                # Hopper SM90 WGMMA FP8 fast-accum uses a ~13-bit mantissa
                # (FP22) per-128-K-block adder, promoting to FP32 only once
                # per BLOCK_K=128 (sm90_fp8_gemm_1d2d.cuh), so each GEMM
                # output deviates from the exact-FP32 oracle by ~0.1-0.25%
                # (fp8_linear exact bound, rel <= 0.0025). Through this MoE
                # chain's 3-4 e4m3 1x128 requant boundaries (grid step ~6-12%
                # relative) the replay-vs-oracle distance lands at ~0.03-0.045
                # rel L2 on the small-T/inter-960 config: measured 0.0355
                # (cos 0.99937) on H20, with the same-run aligned test_c
                # showing the uniform ~2.9x Hopper penalty (0.022-0.029 on
                # H20 vs 0.010 on SM103/SM120; intrinsic fp8 band ~0.062 on
                # all archs). 0.9990 = rel 0.0447 keeps 1.26x margin over the
                # observed noise and still fails any systematic error >= ~1.5x
                # the noise floor. SM100/SM120 tensor cores accumulate in
                # full FP32 and keep the 0.9998 bar.
                0.9990
                if torch.cuda.get_device_capability(self.device)[0] == 9
                else 0.9998
            )
            self.assertGreater(_cosine_sim(replay_out, oracle_out), min_960_oracle_cos)
            self.assertGreater(_cosine_sim(replay_out, ref_out), 0.9975)

        # Verify consume_weights=True pops all copied/consumed source keys and matches bitwise
        lw_consume = {k: v.clone() for k, v in lw.items()}
        moe_consumed = ErnieFusedLatentMoe.from_layer_weights(
            lw_consume, args_960, consume_weights=True
        ).eval()
        self.assertEqual(len(lw_consume), 0)
        x12 = torch.randn((12, args_960.dim), device=self.device, dtype=torch.bfloat16)
        self.assertTrue(
            torch.equal(
                moe_consumed(x12, is_decode=True), fused_moe(x12, is_decode=True)
            )
        )

        # CUDA Graph capture + mutated replay on non-128-aligned inter=960
        static_x = torch.randn(
            (8, args_960.dim), device=self.device, dtype=torch.bfloat16
        )
        for _ in range(2):
            _ = moe_consumed(static_x, is_decode=True)
        torch.cuda.synchronize(self.device)
        g960 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g960):
            static_y = moe_consumed(static_x, is_decode=True)
        torch.cuda.synchronize(self.device)
        x_mut = torch.randn((8, args_960.dim), device=self.device, dtype=torch.bfloat16)
        static_x.copy_(x_mut)
        g960.replay()
        self.assertTrue(
            torch.equal(static_y.clone(), moe_consumed(x_mut, is_decode=True))
        )
        torch.cuda.synchronize(self.device)
        g960.reset()
        del g960, static_y, static_x
        del deq_experts_bf16, eager_moe, fused_moe, moe_consumed, lw

    @torch.inference_mode()
    def test_i_dp_ep_dispatcher_multirank_eager_and_cudagraph(self) -> None:
        """ErnieDpEpDispatcher ep_size=4: [3,1,7,0] eager (with dynamic scratch reuse) & [4,1,8,1] fixed_pad=16 CUDA-Graph."""
        ep_size = 4
        args = _make_moe_args(n_routed_experts=32)
        moe_lw = _build_ernie55_moe_weights(args, self.device, seed=540)
        moe_lw_2 = _build_ernie55_moe_weights(args, self.device, seed=550)

        ref_moe_1 = ErnieFusedLatentMoe(args, moe_lw, ep_size=1, ep_rank=0)
        ref_moe_2 = ErnieFusedLatentMoe(args, moe_lw_2, ep_size=1, ep_rank=0)
        _ = ref_moe_1(
            torch.randn((4, args.dim), device=self.device, dtype=torch.bfloat16),
            is_decode=True,
        )
        _ = ref_moe_1(
            torch.randn((128, args.dim), device=self.device, dtype=torch.bfloat16),
            is_decode=False,
        )
        torch.cuda.synchronize(self.device)

        hub = _InProcessEpCommHub(ep_size=ep_size)
        rank_disps: List[ErnieDpEpDispatcher] = []
        rank_moe1: List[ErnieFusedLatentMoe] = []
        rank_moe2: List[ErnieFusedLatentMoe] = []
        for r in range(ep_size):
            r_args = copy.copy(args)
            r_args.ep_size = ep_size
            r_args.ep_rank = r
            disp = ErnieDpEpDispatcher(
                ep_size=ep_size,
                ep_rank=r,
                latent_dim=args.moe_latent_size,
                topk=args.n_activated_experts,
                max_generate_batch_size=16,
                max_q_len=2,
                comm_override=hub.rank_comm(r),
                device=self.device,
            )
            m1 = ErnieFusedLatentMoe(
                r_args, moe_lw, ep_size=ep_size, ep_rank=r, dp_ep_dispatcher=disp
            )
            m2 = ErnieFusedLatentMoe(
                r_args, moe_lw_2, ep_size=ep_size, ep_rank=r, dp_ep_dispatcher=disp
            )
            m1.ensure_decode_workspace(self.device, 128)
            m2.ensure_decode_workspace(self.device, 128)
            disp._get_fixed_workspace(self.device, 16)
            rank_disps.append(disp)
            rank_moe1.append(m1)
            rank_moe2.append(m2)

        def _run_4rank_step(
            local_counts: List[int],
            *,
            is_cuda_graph: bool,
            fixed_pad_tokens: Optional[int],
            is_decode: bool,
            seed: int,
        ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
            g = torch.Generator(device=self.device)
            g.manual_seed(seed)
            total_toks = sum(local_counts)
            x_all = torch.randn(
                (total_toks, args.dim),
                device=self.device,
                dtype=torch.float32,
                generator=g,
            ).to(torch.bfloat16)
            splits = list(torch.split(x_all, local_counts, dim=0))

            outs_1: List[Optional[torch.Tensor]] = [None] * ep_size
            outs_2: List[Optional[torch.Tensor]] = [None] * ep_size
            errors: List[BaseException] = []

            def _worker(r: int) -> None:
                self.assertTrue(hub.launch_lock.acquire(timeout=60.0))
                try:
                    disp = rank_disps[r]
                    disp.begin_step(
                        local_counts[r],
                        is_cuda_graph=is_cuda_graph,
                        fixed_pad_tokens=fixed_pad_tokens,
                    )
                    try:
                        y1 = disp.forward_moe(
                            rank_moe1[r], splits[r], is_decode=is_decode
                        )
                        y2 = disp.forward_moe(rank_moe2[r], y1, is_decode=is_decode)
                        outs_1[r] = y1
                        outs_2[r] = y2
                    finally:
                        disp.end_step()
                except BaseException as exc:
                    errors.append(exc)
                    hub.abort()
                finally:
                    hub.launch_lock.release()

            threads = [
                threading.Thread(target=_worker, args=(r,)) for r in range(ep_size)
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=60.0)
            if errors:
                raise errors[0]

            return (
                [o for o in outs_1 if o is not None],
                [o for o in outs_2 if o is not None],
                x_all,
            )

        # (a) Eager Dynamic mode: local_tokens = [3, 1, 7, 0] (including 0-token rank)
        hub.int64_token_count_allgathers = 0
        outs1_eager, outs2_eager, x_all_eager = _run_4rank_step(
            [3, 1, 7, 0],
            is_cuda_graph=False,
            fixed_pad_tokens=None,
            is_decode=False,
            seed=5501,
        )
        self.assertEqual(hub.int64_token_count_allgathers, 1)
        self.assertEqual(outs1_eager[3].shape, (0, args.dim))
        self.assertEqual(outs2_eager[3].shape, (0, args.dim))
        # Verify grow-only dynamic scratch workspace is populated and reused across layers
        dyn0 = (
            rank_disps[0]._dynamic_workspaces[self.device]
            if self.device in rank_disps[0]._dynamic_workspaces
            else None
        )
        self.assertIsNotNone(dyn0)
        assert dyn0 is not None
        self.assertGreaterEqual(dyn0.cap_pad_m, 7)
        self.assertIs(rank_disps[0]._get_dynamic_workspace(self.device, 5), dyn0)

        cand1_eager = torch.cat(outs1_eager, dim=0)
        cand2_eager = torch.cat(outs2_eager, dim=0)
        eager_splits = [
            s for s in torch.split(x_all_eager, [3, 1, 7, 0], dim=0) if s.shape[0] > 0
        ]
        ref1_per_rank = torch.cat(
            [ref_moe_1(s, is_decode=False) for s in eager_splits], dim=0
        )
        ref1_splits = [
            s for s in torch.split(ref1_per_rank, [3, 1, 7, 0], dim=0) if s.shape[0] > 0
        ]
        ref2_per_rank = torch.cat(
            [ref_moe_2(s, is_decode=False) for s in ref1_splits], dim=0
        )
        self.assertLess(
            float((cand1_eager.float() - ref1_per_rank.float()).abs().max().item()),
            1e-3,
        )
        self.assertLess(
            float((cand2_eager.float() - ref2_per_rank.float()).abs().max().item()),
            1e-3,
        )

        ref1_eager = ref_moe_1(x_all_eager, is_decode=False)
        ref2_eager = ref_moe_2(ref1_eager, is_decode=False)
        is_blackwell_arch = torch.cuda.get_device_capability(self.device)[0] >= 10
        self.assertLess(
            float((cand1_eager.float() - ref1_eager.float()).abs().max().item()),
            4e-3 if is_blackwell_arch else 1e-3,
        )
        self.assertGreater(
            _cosine_sim(cand1_eager, ref1_eager),
            0.9995 if is_blackwell_arch else 0.9999,
        )
        self.assertLess(
            float((cand2_eager.float() - ref2_eager.float()).abs().max().item()),
            2e-2 if is_blackwell_arch else 1e-3,
        )
        self.assertGreater(
            _cosine_sim(cand2_eager, ref2_eager),
            0.9995 if is_blackwell_arch else 0.9999,
        )

        # Prove reduction BEFORE non-linear latent_norm is load-bearing
        z_fp8, z_scale, sh_view, probs, top_idx = ref_moe_1.project_input_and_route(
            x_all_eager
        )
        wrong_post_norm_sum = torch.zeros_like(x_all_eager)
        for r in range(ep_size):
            part_routed = rank_moe1[r].forward_routed_experts(
                z_fp8, z_scale, probs, top_idx, is_decode=False
            )
            part_y = rank_moe1[r].forward_post_routed(
                part_routed, sh_view if r == 0 else torch.zeros_like(sh_view)
            )
            wrong_post_norm_sum = wrong_post_norm_sum + part_y
        self.assertGreater(
            float(
                (wrong_post_norm_sum.float() - ref1_eager.float()).abs().max().item()
            ),
            5e-2,
        )
        self.assertLess(_cosine_sim(wrong_post_norm_sum, ref1_eager), 0.98)

        # (b) CUDA-Graph / Fixed-Capacity mode: [4, 1, 8, 1], fixed_pad_tokens = 16
        hub.int64_token_count_allgathers = 0
        outs1_fixed, outs2_fixed, x_all_fixed = _run_4rank_step(
            [4, 1, 8, 1],
            is_cuda_graph=True,
            fixed_pad_tokens=16,
            is_decode=True,
            seed=5502,
        )
        self.assertEqual(hub.int64_token_count_allgathers, 0)
        cand1_fixed = torch.cat(outs1_fixed, dim=0)
        cand2_fixed = torch.cat(outs2_fixed, dim=0)
        ref1_fixed = ref_moe_1(x_all_fixed, is_decode=True)
        ref2_fixed = ref_moe_2(ref1_fixed, is_decode=True)
        self.assertLess(
            float((cand1_fixed.float() - ref1_fixed.float()).abs().max().item()),
            4e-3 if is_blackwell_arch else 1e-3,
        )
        self.assertGreater(
            _cosine_sim(cand1_fixed, ref1_fixed),
            0.9995 if is_blackwell_arch else 0.9999,
        )
        self.assertLess(
            float((cand2_fixed.float() - ref2_fixed.float()).abs().max().item()),
            8e-3 if is_blackwell_arch else 1e-3,
        )
        self.assertGreater(
            _cosine_sim(cand2_fixed, ref2_fixed),
            0.9995 if is_blackwell_arch else 0.9999,
        )

        # Verify recv_z_scale TMA MN-major strides (1, 64) and zero-recompile of pack/unpack
        ws0 = rank_disps[0]._get_fixed_workspace(self.device, 16)
        self.assertEqual(ws0.recv_z_scale.shape, (64, rank_disps[0].scale_cols))
        self.assertEqual(ws0.recv_z_scale.stride(), (1, 64))
        self.assertEqual(_triton_cache_size(_disp_mod._dp_ep_pack_dispatch_kernel), 1)
        self.assertEqual(_triton_cache_size(_disp_mod._dp_ep_unpack_scale_kernel), 1)

        # Real torch.cuda.CUDAGraph capture + mutated-input replay on rank 0
        splits_fixed = list(torch.split(x_all_fixed, [4, 1, 8, 1], dim=0))
        peer_z_u8: Dict[int, torch.Tensor] = {}
        peer_scale: Dict[int, torch.Tensor] = {}
        peer_probs: Dict[int, torch.Tensor] = {}
        peer_indices: Dict[int, torch.Tensor] = {}
        for r in (1, 2, 3):
            zf, zs, _, pr, ti = rank_moe1[r].project_input_and_route(splits_fixed[r])
            ws_r = rank_disps[r]._get_fixed_workspace(self.device, 16)
            rank_disps[r]._pack_send_buffers(
                zf,
                zs,
                pr,
                ti,
                ws_r.send_z_fp8,
                ws_r.send_z_scale,
                ws_r.send_probs,
                ws_r.send_indices,
                splits_fixed[r].shape[0],
                16,
            )
            peer_z_u8[r] = ws_r.send_z_fp8.view(torch.uint8).clone()
            peer_scale[r] = ws_r.send_z_scale.clone()
            peer_probs[r] = ws_r.send_probs.clone()
            peer_indices[r] = ws_r.send_indices.clone()

        g_mut = torch.Generator(device=self.device)
        g_mut.manual_seed(5599)
        x0_mut = torch.randn(
            (4, args.dim), device=self.device, dtype=torch.float32, generator=g_mut
        ).to(torch.bfloat16)
        zf0_m, zs0_m, _, pr0_m, ti0_m = rank_moe1[0].project_input_and_route(x0_mut)
        ws0_tmp = rank_disps[0]._get_fixed_workspace(self.device, 16)
        rank_disps[0]._pack_send_buffers(
            zf0_m,
            zs0_m,
            pr0_m,
            ti0_m,
            ws0_tmp.send_z_fp8,
            ws0_tmp.send_z_scale,
            ws0_tmp.send_probs,
            ws0_tmp.send_indices,
            4,
            16,
        )
        full_z_m = torch.cat(
            [ws0_tmp.send_z_fp8.view(torch.uint8)] + [peer_z_u8[r] for r in (1, 2, 3)],
            dim=0,
        ).view(torch.float8_e4m3fn)
        full_s_m = torch.cat(
            [ws0_tmp.send_z_scale] + [peer_scale[r] for r in (1, 2, 3)], dim=0
        )
        rank_disps[0]._unpack_gathered_scale(full_s_m, ws0_tmp.recv_z_scale)
        full_p_m = torch.cat(
            [ws0_tmp.send_probs] + [peer_probs[r] for r in (1, 2, 3)], dim=0
        )
        full_i_m = torch.cat(
            [ws0_tmp.send_indices] + [peer_indices[r] for r in (1, 2, 3)], dim=0
        )
        peer_routed = [
            rank_moe1[r].forward_routed_experts(
                full_z_m, ws0_tmp.recv_z_scale, full_p_m, full_i_m, is_decode=True
            )
            for r in range(ep_size)
        ]

        r0_args = copy.copy(args)
        r0_args.ep_size = ep_size
        r0_args.ep_rank = 0
        graph_comm = _GraphSafePeerReplayComm(
            ep_size, 0, peer_z_u8, peer_scale, peer_probs, peer_indices, peer_routed
        )
        graph_disp = ErnieDpEpDispatcher(
            ep_size=ep_size,
            ep_rank=0,
            latent_dim=args.moe_latent_size,
            topk=args.n_activated_experts,
            comm_override=graph_comm,
            device=self.device,
        )
        graph_disp._get_fixed_workspace(self.device, 16)
        graph_moe = ErnieFusedLatentMoe(
            r0_args, moe_lw, ep_size=ep_size, ep_rank=0, dp_ep_dispatcher=graph_disp
        )
        graph_moe.ensure_decode_workspace(self.device, 128)

        static_x0 = splits_fixed[0].clone()

        def _dp_ep_graph_step(x_in=static_x0):
            graph_disp.begin_step(4, is_cuda_graph=True, fixed_pad_tokens=16)
            out = graph_disp.forward_moe(graph_moe, x_in, is_decode=True)
            graph_disp.end_step()
            return out

        for _ in range(2):
            _ = _dp_ep_graph_step()
        torch.cuda.synchronize(self.device)

        dp_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(dp_graph):
            g_y0 = _dp_ep_graph_step()
        torch.cuda.synchronize(self.device)

        static_x0.copy_(x0_mut)
        dp_graph.replay()
        torch.cuda.synchronize(self.device)
        replay_y0 = g_y0.clone()
        eager_y0 = _dp_ep_graph_step()
        torch.cuda.synchronize(self.device)
        self.assertEqual(
            float((replay_y0.float() - eager_y0.float()).abs().max().item()), 0.0
        )

        ref_mut_all = ref_moe_1(
            torch.cat(
                [x0_mut, splits_fixed[1], splits_fixed[2], splits_fixed[3]], dim=0
            ),
            is_decode=True,
        )
        self.assertLess(
            float((replay_y0.float() - ref_mut_all[:4].float()).abs().max().item()),
            4e-3 if is_blackwell_arch else 1e-3,
        )
        self.assertGreater(
            _cosine_sim(replay_y0, ref_mut_all[:4]),
            0.9995 if is_blackwell_arch else 0.9999,
        )
        torch.cuda.synchronize(self.device)
        dp_graph.reset()
        del dp_graph, g_y0, static_x0
        rank_disps.clear()
        rank_moe1.clear()
        rank_moe2.clear()
        del ref_moe_1, ref_moe_2, moe_lw, moe_lw_2
        gc.collect()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def test_j_dp_ep_cpu_process_group_and_pg_resolution(self) -> None:
        """ErnieDpEpDispatcher Gloo cpu_process_group (0 CUDA ops in begin_step) and PG resolution."""
        was_init = dist.is_initialized()
        if not was_init:
            free_port = _find_free_port()
            dist.init_process_group(
                backend="gloo",
                init_method=f"tcp://127.0.0.1:{free_port}",
                rank=0,
                world_size=1,
            )
        gloo_pg = None
        disp = None
        try:
            gloo_pg = dist.new_group(ranks=[0], backend="gloo")
            disp = ErnieDpEpDispatcher(
                ep_size=4,
                ep_rank=0,
                latent_dim=2048,
                topk=10,
                cpu_process_group=gloo_pg,
                device=self.device,
            )
            self.assertIs(disp._cpu_group, gloo_pg)
            self.assertEqual(disp._cpu_n_buf.device.type, "cpu")
            self.assertEqual(disp._cpu_n_buf.dtype, torch.int64)
            self.assertIsNone(disp._symm_ag)

            disp.begin_step(5, is_cuda_graph=False)
            disp.end_step()
            torch.cuda.synchronize(self.device)

            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
            ) as prof:
                disp.begin_step(19, is_cuda_graph=False)
                pad_19 = disp._step_pad_tokens
                disp.end_step()
                disp.begin_step(0, is_cuda_graph=False)
                pad_0 = disp._step_pad_tokens
                disp.end_step()
                torch.cuda.synchronize(self.device)

            events = list(prof.events())
            del prof

            self.assertEqual(pad_19, 19)
            self.assertEqual(pad_0, 1)
            cuda_events = [
                e for e in events if e.device_type == torch.autograd.DeviceType.CUDA
            ]
            self.assertEqual(cuda_events, [])
            cpu_names = [e.name for e in events]
            del events
            self.assertTrue(any("allreduce" in n.lower() for n in cpu_names))
            bad_cuda_rt = [
                n
                for n in cpu_names
                if any(
                    tok in n.lower()
                    for tok in ("cudamemcpy", "cudamemset", "cudalaunchkernel")
                )
            ]
            self.assertEqual(bad_cuda_rt, [])
        finally:
            disp = None
            _disp_mod._STAGE_GLOO_GROUPS.clear()
            _disp_mod._STAGE_GLOO_WORLD_REF = None
            gc.collect()
            torch.cuda.synchronize(self.device)
            if not was_init and dist.is_initialized():
                if gloo_pg is not None:
                    dist.destroy_process_group(gloo_pg)
                    gloo_pg = None
                dist.destroy_process_group()
            gloo_pg = None

        # Verify stage Gloo caching, collective_torch PG auto-resolution, and 4-rank CPU MAX
        sentinel_pg = mock.MagicMock(spec=dist.ProcessGroup)
        stage_pg = mock.MagicMock(spec=dist.ProcessGroup)
        _disp_mod._STAGE_GLOO_GROUPS.clear()
        try:
            with (
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(dist, "get_world_size", return_value=4),
                mock.patch.object(
                    dist, "new_group", return_value=sentinel_pg
                ) as mock_ng,
                mock.patch.object(
                    _disp_mod.collective_torch, "_get_group", return_value=stage_pg
                ),
            ):
                d_main = ErnieDpEpDispatcher(
                    ep_size=4, ep_rank=0, latent_dim=2048, topk=10, device=self.device
                )
                d_mtp = ErnieDpEpDispatcher(
                    ep_size=4, ep_rank=0, latent_dim=2048, topk=10, device=self.device
                )
                self.assertEqual(mock_ng.call_count, 1)
                mock_ng.assert_called_once_with(ranks=[0, 1, 2, 3], backend="gloo")
                self.assertIs(d_main._cpu_group, sentinel_pg)
                self.assertIs(d_mtp._cpu_group, sentinel_pg)
                self.assertIs(d_main.process_group, stage_pg)
                self.assertIsNone(d_main._symm_ag)

            with (
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(dist, "get_world_size", return_value=8),
            ):
                self.assertIsNone(_disp_mod._get_or_create_stage_gloo_group(4))

            ep_size = 4
            b_in = threading.Barrier(ep_size)
            b_out = threading.Barrier(ep_size)
            cpu_vals = [0] * ep_size
            reduced_max = [0]

            def _mock_cpu_all_reduce(tensor: torch.Tensor, op=None, group=None):
                self.assertEqual(tensor.device.type, "cpu")
                self.assertEqual(tensor.dtype, torch.int64)
                self.assertEqual(op, dist.ReduceOp.MAX)
                self.assertIs(group, sentinel_pg)
                idx = threading.current_thread()._ep_rank  # type: ignore[attr-defined]
                cpu_vals[idx] = int(tensor[0].item())
                if b_in.wait() == 0:
                    reduced_max[0] = max(cpu_vals)
                b_out.wait()
                tensor[0] = reduced_max[0]

            disps_4 = [
                ErnieDpEpDispatcher(
                    ep_size=ep_size,
                    ep_rank=r,
                    latent_dim=2048,
                    topk=10,
                    cpu_process_group=sentinel_pg,
                    device=self.device,
                )
                for r in range(ep_size)
            ]
            with mock.patch.object(
                dist, "all_reduce", side_effect=_mock_cpu_all_reduce
            ):
                for counts, expected_pad in (([3, 1, 9, 0], 9), ([0, 0, 0, 0], 1)):
                    observed = [0] * ep_size
                    errs: List[BaseException] = []

                    def _rank_fn(r: int) -> None:
                        threading.current_thread()._ep_rank = r  # type: ignore[attr-defined]
                        try:
                            disps_4[r].begin_step(counts[r], is_cuda_graph=False)
                            observed[r] = disps_4[r]._step_pad_tokens
                            disps_4[r].end_step()
                        except BaseException as exc:
                            errs.append(exc)
                            b_in.abort()
                            b_out.abort()

                    ths = [
                        threading.Thread(target=_rank_fn, args=(r,))
                        for r in range(ep_size)
                    ]
                    for t in ths:
                        t.start()
                    for t in ths:
                        t.join(timeout=15.0)
                    if errs:
                        raise errs[0]
                    self.assertEqual(observed, [expected_pad] * ep_size)
        finally:
            _disp_mod._STAGE_GLOO_GROUPS.clear()
            _disp_mod._STAGE_GLOO_WORLD_REF = None

    @torch.inference_mode()
    def test_k_nvlink_packed_ag_ar_combine_and_psum_prefill(self) -> None:
        """Verify NVLink all_gather_packed + AR combine parity (eager & CUDA graph) and zero-sync PSUM prefill."""
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )

        ep_size = 4
        latent_dim = 2048
        topk = 10
        pad_m = 8
        local_n = 5

        class _MockNvlinkComm:
            def __init__(self, world_size: int) -> None:
                self.world_size = world_size
                self.group = None
                self.ag_max_bytes = 8 << 20
                self.ar_max_bytes = 8 << 20
                self.ag_packed_calls = 0
                self.ar_calls = 0

            def can_all_gather(self, total_bytes: int) -> bool:
                return 0 < total_bytes <= self.ag_max_bytes

            def can_all_reduce(self, tensor: torch.Tensor) -> bool:
                return (
                    tensor.is_cuda
                    and tensor.is_contiguous()
                    and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and tensor.nbytes <= self.ar_max_bytes
                    and (tensor.nbytes % 16) == 0
                )

            def all_gather_packed(self, tensors, outs=None):
                self.ag_packed_calls += 1
                results = []
                for idx, t in enumerate(tensors):
                    if outs is not None:
                        out = outs[idx]
                        for r in range(self.world_size):
                            out[r * t.shape[0] : (r + 1) * t.shape[0]].copy_(t)
                    else:
                        out = t.repeat(self.world_size, *([1] * (t.ndim - 1)))
                    results.append(out)
                return results

            def all_reduce(self, tensor: torch.Tensor, out=None) -> torch.Tensor:
                self.ar_calls += 1
                if out is not None:
                    out.copy_(tensor * float(self.world_size))
                    return out
                return tensor * float(self.world_size)

        class _RefCommOverride:
            def __init__(self, world_size: int, rank: int) -> None:
                self.world_size = world_size
                self.rank = rank
                self.ag_calls = 0
                self.rs_calls = 0

            def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
                self.ag_calls += 1
                return tensor.repeat(self.world_size, *([1] * (tensor.ndim - 1)))

            def reduce_scatter(self, tensor: torch.Tensor) -> torch.Tensor:
                self.rs_calls += 1
                chunk = tensor.shape[0] // self.world_size
                start = self.rank * chunk
                return tensor[start : start + chunk] * float(self.world_size)

        mock_nvl = _MockNvlinkComm(ep_size)
        ref_comm = _RefCommOverride(ep_size, rank=1)

        disp_nvl = ErnieDpEpDispatcher(
            ep_size=ep_size,
            ep_rank=1,
            latent_dim=latent_dim,
            topk=topk,
            device=self.device,
        )
        disp_ref = ErnieDpEpDispatcher(
            ep_size=ep_size,
            ep_rank=1,
            latent_dim=latent_dim,
            topk=topk,
            comm_override=ref_comm,
            device=self.device,
        )

        g = torch.Generator(device=self.device)
        g.manual_seed(7711)
        z_bf16 = torch.randn(
            (local_n, latent_dim), device=self.device, dtype=torch.bfloat16, generator=g
        )
        z_fp8, z_scale = fp8_group_quant_1x128(z_bf16, scale_ue8m0=disp_nvl.scale_ue8m0)
        probs = torch.rand(
            (local_n, topk), device=self.device, dtype=torch.float32, generator=g
        )
        top_idx = torch.randint(
            0, 512, (local_n, topk), device=self.device, dtype=torch.int32, generator=g
        )

        with mock.patch.object(
            _disp_mod.collective_torch, "get_nvlink_comm", return_value=mock_nvl
        ):
            # 1. Fixed mode (bit-identical vs per-tensor AG + RS, single packed AG call)
            disp_nvl.begin_step(local_n, is_cuda_graph=True, fixed_pad_tokens=pad_m)
            disp_ref.begin_step(local_n, is_cuda_graph=True, fixed_pad_tokens=pad_m)
            n_z, n_s, n_p, n_i, n_h = disp_nvl.dispatch(z_fp8, z_scale, probs, top_idx)
            r_z, r_s, r_p, r_i, r_h = disp_ref.dispatch(z_fp8, z_scale, probs, top_idx)
            self.assertEqual(mock_nvl.ag_packed_calls, 1)
            self.assertEqual(ref_comm.ag_calls, 4)
            self.assertTrue(torch.equal(n_z.view(torch.uint8), r_z.view(torch.uint8)))
            self.assertTrue(torch.equal(n_s, r_s))
            self.assertEqual(n_s.stride(), r_s.stride())
            self.assertTrue(torch.equal(n_p, r_p))
            self.assertTrue(torch.equal(n_i, r_i))

            routed_recv = torch.randn(
                (ep_size * pad_m, latent_dim),
                device=self.device,
                dtype=torch.float32,
                generator=g,
            )
            n_comb = disp_nvl.combine(routed_recv, n_h)
            r_comb = disp_ref.combine(routed_recv, r_h)
            self.assertEqual(mock_nvl.ar_calls, 1)
            self.assertTrue(torch.equal(n_comb, r_comb))
            disp_nvl.end_step()
            disp_ref.end_step()

            # 2. Dynamic eager mode
            disp_nvl._step_is_fixed = False
            disp_nvl._step_local_tokens = local_n
            disp_nvl._step_pad_tokens = pad_m
            disp_nvl._step_valid_tokens = ep_size * local_n
            disp_nvl._in_step = True
            d_z, d_s, d_p, d_i, d_h = disp_nvl.dispatch(z_fp8, z_scale, probs, top_idx)
            self.assertEqual(mock_nvl.ag_packed_calls, 2)
            self.assertTrue(torch.equal(d_z.view(torch.uint8), r_z.view(torch.uint8)))
            self.assertTrue(torch.equal(d_s, r_s))
            self.assertEqual(d_s.stride(), r_s.stride())
            self.assertTrue(torch.equal(d_p, r_p))
            self.assertTrue(torch.equal(d_i, r_i))
            d_comb = disp_nvl.combine(routed_recv, d_h)
            self.assertTrue(torch.equal(d_comb, r_comb))
            disp_nvl.end_step()

            # 3. CUDA Graph capture + live replay with mutated inputs
            disp_nvl.begin_step(local_n, is_cuda_graph=True, fixed_pad_tokens=pad_m)
            _ = disp_nvl.dispatch(z_fp8, z_scale, probs, top_idx)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_z, cg_s, cg_p, cg_i, cg_h = disp_nvl.dispatch(
                    z_fp8, z_scale, probs, top_idx
                )
                cg_comb = disp_nvl.combine(routed_recv, cg_h)
            # Mutate live inputs and replay
            z_bf16_2 = torch.randn(
                (local_n, latent_dim),
                device=self.device,
                dtype=torch.bfloat16,
                generator=g,
            )
            z_fp8_2, z_scale_2 = fp8_group_quant_1x128(
                z_bf16_2, scale_ue8m0=disp_nvl.scale_ue8m0
            )
            z_fp8.view(torch.uint8).copy_(z_fp8_2.view(torch.uint8))
            z_scale.copy_(z_scale_2)
            probs.uniform_(0.1, 0.9)
            top_idx.random_(0, 512)
            routed_recv.normal_()
            graph.replay()
            torch.cuda.synchronize(self.device)

            disp_ref.begin_step(local_n, is_cuda_graph=True, fixed_pad_tokens=pad_m)
            e_z, e_s, e_p, e_i, e_h = disp_ref.dispatch(z_fp8, z_scale, probs, top_idx)
            e_comb = disp_ref.combine(routed_recv, e_h)
            self.assertTrue(torch.equal(cg_z.view(torch.uint8), e_z.view(torch.uint8)))
            self.assertTrue(torch.equal(cg_s, e_s))
            self.assertTrue(torch.equal(cg_p, e_p))
            self.assertTrue(torch.equal(cg_i, e_i))
            self.assertTrue(torch.equal(cg_comb, e_comb))
            disp_nvl.end_step()
            disp_ref.end_step()
            torch.cuda.synchronize(self.device)
            graph.reset()
            del graph, cg_z, cg_s, cg_p, cg_i, cg_h, cg_comb

        # 4. Zero-.item() PSUM prefill on SM90/SM100 (including empty local experts!)
        args = _make_moe_args(n_routed_experts=64, n_activated_experts=8)
        full_lw = _build_ernie55_moe_weights(args, self.device, seed=2029)
        moe_ep1 = ErnieFusedLatentMoe(args, full_lw, ep_size=1, ep_rank=0).eval()
        e_local = 8
        rank_lw = dict(full_lw)
        for key in (
            W.ernie_routed_w1_w,
            W.ernie_routed_w1_s,
            W.ernie_routed_w2_w,
            W.ernie_routed_w2_s,
            W.ernie_routed_w3_w,
            W.ernie_routed_w3_s,
        ):
            rank_lw[key] = full_lw[key][:e_local].contiguous()
        moe_r0 = ErnieFusedLatentMoe(args, rank_lw, ep_size=8, ep_rank=0).eval()
        x_big = torch.randn((2560, args.dim), device=self.device, dtype=torch.bfloat16)
        # Force all tokens to route to non-local experts [8..63] to test all-empty PSUM rank!
        zf, zs, _, pr, _ = moe_r0.project_input_and_route(x_big)
        non_local_ids = torch.full((2560, 8), 16, device=self.device, dtype=torch.int32)
        empty_routed = moe_r0.forward_routed_experts(
            zf, zs, pr, non_local_ids, is_decode=False
        )
        self.assertEqual(float(empty_routed.abs().max().item()), 0.0)
        # Also assert zero D2H sync (.item) on SM100+ EP=8 prefill
        major, _ = torch.cuda.get_device_capability(self.device)
        if major in (9, 10):
            orig_item = torch.Tensor.item

            def _forbid_cuda_item(t_self: torch.Tensor):
                if t_self.is_cuda:
                    raise AssertionError(
                        "Unexpected CUDA .item() host sync in EP prefill!"
                    )
                return orig_item(t_self)

            with mock.patch.object(torch.Tensor, "item", _forbid_cuda_item):
                _ = moe_r0.forward_routed_experts(
                    zf,
                    zs,
                    pr,
                    torch.randint(
                        0, 64, (2560, 8), device=self.device, dtype=torch.int32
                    ),
                    is_decode=False,
                )
        del moe_ep1, moe_r0, full_lw
        gc.collect()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # (l) H-7: MXFP4 routed experts fail-fast arch_major == 10 guard
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def test_l_mxfp4_sm100_fail_fast_guard(self) -> None:
        from rtp_llm.models_py.kernels.cuda.quant_layouts import (
            FP4_BLOCK,
            quantize_moe_weight_to_fp4_ue8m0,
        )

        args_fp4 = _make_moe_args(
            dim=512,
            moe_latent_size=256,
            moe_inter_dim=256,
            n_routed_experts=8,
            n_activated_experts=2,
            expert_weight_dtype="mxfp4",
        )
        lw_base = _build_ernie55_moe_weights(args_fp4, self.device, seed=7001)

        def _make_synthetic_mxfp4_lw(
            dev: torch.device, base_lw: Dict[str, torch.Tensor] = lw_base
        ) -> Dict[str, torch.Tensor]:
            lw = {k: v.to(dev) for k, v in base_lw.items()}
            e_cnt = args_fp4.n_routed_experts
            lat = args_fp4.moe_latent_size
            inter = args_fp4.moe_inter_dim
            lw[W.ernie_routed_w1_w] = torch.zeros(
                (e_cnt, inter, lat // 2), device=dev, dtype=torch.int8
            )
            lw[W.ernie_routed_w3_w] = torch.zeros(
                (e_cnt, inter, lat // 2), device=dev, dtype=torch.int8
            )
            lw[W.ernie_routed_w2_w] = torch.zeros(
                (e_cnt, lat, inter // 2), device=dev, dtype=torch.int8
            )
            lw[W.ernie_routed_w1_s] = torch.ones(
                (e_cnt, inter, lat // FP4_BLOCK), device=dev, dtype=torch.float32
            )
            lw[W.ernie_routed_w3_s] = torch.ones(
                (e_cnt, inter, lat // FP4_BLOCK), device=dev, dtype=torch.float32
            )
            lw[W.ernie_routed_w2_s] = torch.ones(
                (e_cnt, lat, inter // FP4_BLOCK), device=dev, dtype=torch.float32
            )
            return lw

        # 1. SM120 (arch_major=12) MUST fail fast at __init__ even though scale_ue8m0=True
        lw_cuda = _make_synthetic_mxfp4_lw(self.device)
        with (
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(12, 0)
            ),
            mock.patch.object(
                _latent_moe_mod, "is_deep_gemm_e8m0_used", return_value=True
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError, r"SM100/SM103.*arch_major == 10.*sm_120"
            ):
                _ = ErnieFusedLatentMoe(args_fp4, lw_cuda)

        # 2. SM90 (arch_major=9) MUST also fail fast at __init__
        with (
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(
                _latent_moe_mod, "is_deep_gemm_e8m0_used", return_value=False
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError, r"SM100/SM103.*arch_major == 10.*sm_90"
            ):
                _ = ErnieFusedLatentMoe(args_fp4, lw_cuda)

        # 3. Non-CUDA MXFP4 weights MUST fail fast at __init__
        lw_cpu = _make_synthetic_mxfp4_lw(torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, r"CUDA SM100/SM103"):
            _ = ErnieFusedLatentMoe(args_fp4, lw_cpu)

        # 4. On real SM100/SM103 (arch_major == 10), MXFP4 init + prefill/decode forward succeed
        major, _ = torch.cuda.get_device_capability(self.device)
        if major == 10:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(7002)
            e_cnt = args_fp4.n_routed_experts
            lat = args_fp4.moe_latent_size
            inter = args_fp4.moe_inter_dim
            w1_bf16 = (
                torch.randn((e_cnt, inter, lat), generator=gen, device=self.device)
                * (1.0 / math.sqrt(lat))
            ).to(torch.bfloat16)
            w3_bf16 = (
                torch.randn((e_cnt, inter, lat), generator=gen, device=self.device)
                * (1.0 / math.sqrt(lat))
            ).to(torch.bfloat16)
            w2_bf16 = (
                torch.randn((e_cnt, lat, inter), generator=gen, device=self.device)
                * (1.0 / math.sqrt(inter))
            ).to(torch.bfloat16)
            lw_real = dict(lw_base)
            lw_real[W.ernie_routed_w1_w], lw_real[W.ernie_routed_w1_s] = (
                quantize_moe_weight_to_fp4_ue8m0(w1_bf16, FP4_BLOCK)
            )
            lw_real[W.ernie_routed_w3_w], lw_real[W.ernie_routed_w3_s] = (
                quantize_moe_weight_to_fp4_ue8m0(w3_bf16, FP4_BLOCK)
            )
            lw_real[W.ernie_routed_w2_w], lw_real[W.ernie_routed_w2_s] = (
                quantize_moe_weight_to_fp4_ue8m0(w2_bf16, FP4_BLOCK)
            )
            moe_fp4 = ErnieFusedLatentMoe(args_fp4, lw_real).eval()
            self.assertTrue(moe_fp4.is_mxfp4_routed)
            x_pf = torch.randn(
                (300, args_fp4.dim), device=self.device, dtype=torch.bfloat16
            )
            y_pf = moe_fp4(x_pf, is_decode=False)
            self.assertFalse(torch.isnan(y_pf).any())
            self.assertGreater(float(y_pf.abs().max().item()), 0.0)

            x_dec = torch.randn(
                (16, args_fp4.dim), device=self.device, dtype=torch.bfloat16
            )
            y_dec = moe_fp4(x_dec, is_decode=True)
            self.assertFalse(torch.isnan(y_dec).any())
            # Force prefill path on same 16 tokens by overriding decode_threshold
            moe_fp4.decode_threshold = 0
            y_dec_pf = moe_fp4(x_dec, is_decode=False)
            self.assertGreater(_cosine_sim(y_dec, y_dec_pf), 0.9999)
            del moe_fp4, lw_real
        del lw_base, lw_cuda, lw_cpu

    # ------------------------------------------------------------------
    # (m) H-8: Signature/capability PSUM probe & zero-sync non-PSUM EP prefill
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def test_m_psum_capability_probe_and_zero_sync_non_psum_ep_prefill(self) -> None:
        # 1. Explicit signature detection ignores __doc__ completely
        def _sig_with_psum(
            a,
            b,
            d,
            grouped_layout,
            use_psum_layout: bool = False,
            expected_m_for_psum_layout: Optional[int] = None,
        ):
            pass

        _sig_with_psum.__doc__ = ""

        def _sig_without_psum(a, b, d, grouped_layout):
            """Mentions use_psum_layout and expected_m_for_psum_layout only in doc."""

        self.assertTrue(
            _latent_moe_mod._callable_supports_psum_layout(_sig_with_psum, self.device)
        )
        self.assertFalse(
            _latent_moe_mod._callable_supports_psum_layout(
                _sig_without_psum, self.device
            )
        )

        # 2. Real pybind11 deep_gemm zero-work m==0 capability probe on SM90/SM100
        major, _ = torch.cuda.get_device_capability(self.device)
        saved_psum_checked = _latent_moe_mod._DG_PSUM_CHECKED
        saved_psum_fn = _latent_moe_mod._DG_PSUM_FN
        saved_fp4_checked = _latent_moe_mod._DG_FP8_FP4_PSUM_CHECKED
        saved_fp4_fn = _latent_moe_mod._DG_FP8_FP4_PSUM_FN
        try:
            _latent_moe_mod._DG_PSUM_CHECKED = False
            _latent_moe_mod._DG_PSUM_FN = None
            _latent_moe_mod._DG_FP8_FP4_PSUM_CHECKED = False
            _latent_moe_mod._DG_FP8_FP4_PSUM_FN = None
            probed_fp8 = _latent_moe_mod._get_deepgemm_psum_grouped_fn(self.device)
            if major in (9, 10):
                self.assertIsNotNone(probed_fp8)
            if major == 10:
                probed_fp4 = _latent_moe_mod._get_deepgemm_fp8_fp4_psum_grouped_fn(
                    self.device
                )
                self.assertIsNotNone(probed_fp4)
        finally:
            _latent_moe_mod._DG_PSUM_CHECKED = saved_psum_checked
            _latent_moe_mod._DG_PSUM_FN = saved_psum_fn
            _latent_moe_mod._DG_FP8_FP4_PSUM_CHECKED = saved_fp4_checked
            _latent_moe_mod._DG_FP8_FP4_PSUM_FN = saved_fp4_fn

        # 3. Zero CUDA .item() D2H sync on non-PSUM EP=8 prefill (worst_m > 16384)
        args = _make_moe_args(n_routed_experts=64, n_activated_experts=8)
        full_lw = _build_ernie55_moe_weights(args, self.device, seed=8001)
        moe_ep1 = ErnieFusedLatentMoe(args, full_lw, ep_size=1, ep_rank=0).eval()
        ep_size = 8
        e_local = args.n_routed_experts // ep_size
        moe_ranks: List[ErnieFusedLatentMoe] = []
        for r in range(ep_size):
            lo, hi = r * e_local, (r + 1) * e_local
            rank_lw = dict(full_lw)
            for key in (
                W.ernie_routed_w1_w,
                W.ernie_routed_w1_s,
                W.ernie_routed_w2_w,
                W.ernie_routed_w2_s,
                W.ernie_routed_w3_w,
                W.ernie_routed_w3_s,
            ):
                rank_lw[key] = full_lw[key][lo:hi].contiguous()
            moe_ranks.append(
                ErnieFusedLatentMoe(args, rank_lw, ep_size=ep_size, ep_rank=r).eval()
            )

        x_big = torch.randn((2560, args.dim), device=self.device, dtype=torch.bfloat16)
        ref_out = moe_ep1(x_big, is_decode=False)

        orig_item = torch.Tensor.item

        def _forbid_cuda_item(t_self: torch.Tensor):
            if t_self.is_cuda:
                raise AssertionError(
                    "Unexpected CUDA .item() D2H host sync on non-PSUM EP prefill!"
                )
            return orig_item(t_self)

        try:
            _latent_moe_mod._DG_PSUM_CHECKED = True
            _latent_moe_mod._DG_PSUM_FN = None
            partials = []
            sh0 = None
            with mock.patch.object(torch.Tensor, "item", _forbid_cuda_item):
                for r in range(ep_size):
                    zf, zs, sh, pr, ti = moe_ranks[r].project_input_and_route(x_big)
                    partials.append(
                        moe_ranks[r].forward_routed_experts(
                            zf, zs, pr, ti, is_decode=False
                        )
                    )
                    if r == 0:
                        sh0 = sh
                # Also verify all-empty non-local expert rank has ZERO D2H syncs
                zf0, zs0, _, pr0, ti0 = moe_ranks[0].project_input_and_route(x_big)
                non_local_ids = torch.full(
                    (2560, 8), 16, device=self.device, dtype=torch.int32
                )
                empty_r = moe_ranks[0].forward_routed_experts(
                    zf0, zs0, pr0, non_local_ids, is_decode=False
                )
                # Also verify chunked prefill path matches single-pass with ZERO D2H syncs
                chunked_r0 = moe_ranks[0]._execute_routed_prefill_chunked(
                    zf0, zs0, pr0, ti0, chunk_tokens=700
                )
            self.assertEqual(float(empty_r.abs().max().item()), 0.0)
            self.assertGreater(_cosine_sim(chunked_r0, partials[0]), 0.99999)
            ep8_out = moe_ranks[0].forward_post_routed(sum(partials), sh0)
            self.assertGreater(_cosine_sim(ep8_out, ref_out), 0.99999)
        finally:
            _latent_moe_mod._DG_PSUM_CHECKED = saved_psum_checked
            _latent_moe_mod._DG_PSUM_FN = saved_psum_fn

        del moe_ep1, moe_ranks, full_lw

    # ------------------------------------------------------------------
    # (n) H-10: Zero Triton recompilations across dynamic lengths/batches + zero-sync
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def test_n_triton_no_recompile_and_non_psum_zero_sync(self) -> None:
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            _fp8_group_quant_2d_kernel,
            _rmsnorm_fp8_quant_2d_kernel,
            _situ_glu_prob_fp8_quant_masked_kernel,
        )

        args = _make_moe_args()
        lw_ep8 = _build_ernie55_moe_weights(
            args, self.device, seed=8801, num_local_experts=64
        )
        moe_ep8 = ErnieFusedLatentMoe(args, lw_ep8, ep_size=8, ep_rank=1).eval()

        # 1. Prefill (> 256 tokens so every T enters prefill path, covering %16==0 & non-16-aligned).
        # Warm up both ends of the range so any SM120 ALIGN_M constexpr bucket (64/128) is cached.
        for t_warm in (260, 600):
            _ = moe_ep8(
                torch.randn((t_warm, 4096), device=self.device, dtype=torch.bfloat16),
                is_decode=False,
            )
        torch.cuda.synchronize(self.device)

        tracked_prefill = {
            "prefill_count": _latent_moe_mod._prefill_count_and_offset_kernel,
            "prefill_layout": _latent_moe_mod._prefill_expert_layout_kernel,
            "prefill_init": _latent_moe_mod._prefill_init_m_indices_and_pad_kernel,
            "prefill_scatter": _latent_moe_mod._prefill_scatter_tokens_kernel,
            "gather_sum": _latent_moe_mod._gather_sum_routed_kernel,
            "situ_2d": _situ_glu_prob_fp8_quant_2d_kernel,
            "fp8_quant": _fp8_group_quant_2d_kernel,
            "rmsnorm_quant": _rmsnorm_fp8_quant_2d_kernel,
        }
        before_prefill_c = {
            k: _triton_cache_size(v) for k, v in tracked_prefill.items()
        }
        for t_len in (257, 260, 272, 289, 300, 320, 512, 600):
            x_t = torch.randn((t_len, 4096), device=self.device, dtype=torch.bfloat16)
            _ = moe_ep8(x_t, is_decode=False)
        torch.cuda.synchronize(self.device)
        after_prefill_c = {k: _triton_cache_size(v) for k, v in tracked_prefill.items()}
        prefill_deltas = {
            k: after_prefill_c[k] - before_prefill_c[k] for k in tracked_prefill
        }
        for name, delta in prefill_deltas.items():
            self.assertEqual(
                delta,
                0,
                f"Prefill kernel {name} recompiled +{delta} times across dynamic T values",
            )

        # 2. Decode across varying B and growing buf_m (128 -> 256) within CHUNK_TK=1024 bucket
        _ = moe_ep8(
            torch.randn((105, 4096), device=self.device, dtype=torch.bfloat16),
            is_decode=True,
        )
        torch.cuda.synchronize(self.device)

        tracked_decode = {
            "decode_layout": _latent_moe_mod._decode_deterministic_layout_kernel,
            "decode_scatter": _latent_moe_mod._decode_scatter_tokens_kernel,
            "gather_sum": _latent_moe_mod._gather_sum_routed_kernel,
            "situ_masked": _situ_glu_prob_fp8_quant_masked_kernel,
        }
        before_decode_c = {k: _triton_cache_size(v) for k, v in tracked_decode.items()}
        for b_len in (105, 112, 113, 128, 129, 144, 150, 160):
            x_b = torch.randn((b_len, 4096), device=self.device, dtype=torch.bfloat16)
            _ = moe_ep8(x_b, is_decode=True)
        torch.cuda.synchronize(self.device)
        after_decode_c = {k: _triton_cache_size(v) for k, v in tracked_decode.items()}
        decode_deltas = {
            k: after_decode_c[k] - before_decode_c[k] for k in tracked_decode
        }
        for name, delta in decode_deltas.items():
            self.assertEqual(
                delta,
                0,
                f"Decode kernel {name} recompiled +{delta} times across dynamic B/max_m values",
            )

        # 3. Direct masked situ_quant across non-16-aligned max_m values
        masked_m_small = torch.ones((16,), device=self.device, dtype=torch.int32)
        gu_warm = torch.randn((16, 16, 4096), device=self.device, dtype=torch.bfloat16)
        pr_warm = torch.rand((16, 16), device=self.device, dtype=torch.float32)
        _ = fused_situ_glu_prob_fp8_quant_masked(gu_warm, pr_warm, masked_m_small)
        torch.cuda.synchronize(self.device)
        before_sm = _triton_cache_size(_situ_glu_prob_fp8_quant_masked_kernel)
        for mm in (1, 5, 7, 16, 33, 64, 128, 256):
            gu_m = torch.randn((16, mm, 4096), device=self.device, dtype=torch.bfloat16)
            pr_m = torch.rand((16, mm), device=self.device, dtype=torch.float32)
            _ = fused_situ_glu_prob_fp8_quant_masked(gu_m, pr_m, masked_m_small)
        torch.cuda.synchronize(self.device)
        delta_sm_direct = (
            _triton_cache_size(_situ_glu_prob_fp8_quant_masked_kernel) - before_sm
        )
        self.assertEqual(
            delta_sm_direct,
            0,
            f"_situ_glu_prob_fp8_quant_masked_kernel recompiled +{delta_sm_direct} times across max_m",
        )

        print(
            f"[W3B_BENCH_RECOMPILE] prefill_deltas={prefill_deltas} "
            f"decode_deltas={decode_deltas} situ_masked_direct_delta={delta_sm_direct}",
            flush=True,
        )

        # 4. Non-PSUM EP=8 Prefill (T=2560) zero CUDA .item() sync check
        x_pf = torch.randn((2560, 4096), device=self.device, dtype=torch.bfloat16)
        zf_pf, zs_pf, _, pr_pf, ti_pf = moe_ep8.project_input_and_route(x_pf)

        orig_item = torch.Tensor.item
        cuda_item_count = [0]

        def _count_cuda_item(t_self: torch.Tensor):
            if t_self.is_cuda:
                cuda_item_count[0] += 1
            return orig_item(t_self)

        saved_psum_fn = _latent_moe_mod._DG_PSUM_FN
        saved_psum_checked = _latent_moe_mod._DG_PSUM_CHECKED
        try:
            _latent_moe_mod._DG_PSUM_CHECKED = True
            _latent_moe_mod._DG_PSUM_FN = None
            for _ in range(3):
                _ = moe_ep8.forward_routed_experts(
                    zf_pf, zs_pf, pr_pf, ti_pf, is_decode=False
                )
            torch.cuda.synchronize(self.device)
            with mock.patch.object(torch.Tensor, "item", _count_cuda_item):
                _ = moe_ep8.forward_routed_experts(
                    zf_pf, zs_pf, pr_pf, ti_pf, is_decode=False
                )
                torch.cuda.synchronize(self.device)
        finally:
            _latent_moe_mod._DG_PSUM_FN = saved_psum_fn
            _latent_moe_mod._DG_PSUM_CHECKED = saved_psum_checked

        self.assertEqual(cuda_item_count[0], 0)
        del moe_ep8, lw_ep8

    @torch.inference_mode()
    def test_o_router_aot_cuda_parity(self) -> None:
        """Router split-feature + topk + norm + rho: Triton vs AOT CUDA kernel & tie-breaking."""
        self.assertIsNotNone(rtp_llm_ops)
        torch.manual_seed(202611)
        for dtype in (torch.float32, torch.bfloat16):
            for num_experts, topk in (
                (64, 8),
                (128, 10),
                (256, 10),
                (512, 10),
                (37, 5),
            ):
                for topk_norm in (True, False):
                    for num_tokens in (0, 1, 8, 65, 256):
                        logits = torch.randn(
                            (num_tokens, 2 * num_experts),
                            device=self.device,
                            dtype=dtype,
                        )
                        bias = (
                            torch.randn(
                                (num_experts,), device=self.device, dtype=torch.float32
                            )
                            * 0.25
                        )
                        rho = (
                            torch.rand(
                                (num_experts,), device=self.device, dtype=torch.float32
                            )
                            + 0.5
                        )
                        p_tri, idx_tri = fused_split_feature_route_from_logits(
                            logits,
                            bias,
                            rho,
                            topk=topk,
                            topk_norm=topk_norm,
                            use_cuda_kernel=False,
                        )
                        p_cuda, idx_cuda = fused_split_feature_route_from_logits(
                            logits,
                            bias,
                            rho,
                            topk=topk,
                            topk_norm=topk_norm,
                            use_cuda_kernel=True,
                        )
                        self.assertEqual(idx_cuda.dtype, torch.int32)
                        self.assertEqual(p_cuda.dtype, torch.float32)
                        torch.testing.assert_close(idx_cuda, idx_tri, rtol=0, atol=0)
                        torch.testing.assert_close(p_cuda, p_tri, rtol=1e-5, atol=1e-6)

        # Tie-breaking contract: identical scores must pick lowest expert indices first.
        for num_experts, topk in ((128, 10), (512, 10)):
            logits_tie = torch.zeros(
                (16, 2 * num_experts), device=self.device, dtype=torch.float32
            )
            bias_tie = torch.zeros(
                (num_experts,), device=self.device, dtype=torch.float32
            )
            rho_tie = torch.ones(
                (num_experts,), device=self.device, dtype=torch.float32
            )
            p_tri, idx_tri = fused_split_feature_route_from_logits(
                logits_tie, bias_tie, rho_tie, topk=topk, use_cuda_kernel=False
            )
            p_cuda, idx_cuda = fused_split_feature_route_from_logits(
                logits_tie, bias_tie, rho_tie, topk=topk, use_cuda_kernel=True
            )
            torch.testing.assert_close(idx_cuda, idx_tri, rtol=0, atol=0)
            torch.testing.assert_close(p_cuda, p_tri, rtol=1e-6, atol=1e-6)

        # Full router module parity against eager reference
        args_hidden = 4096
        num_experts = 128
        topk = 10
        w01 = (
            torch.randn(
                (2 * num_experts, args_hidden), device=self.device, dtype=torch.bfloat16
            )
            * 0.02
        )
        bias = (
            torch.randn((num_experts,), device=self.device, dtype=torch.float32) * 0.1
        )
        rho = torch.rand((num_experts,), device=self.device, dtype=torch.float32) + 0.2
        weights = {
            W.ernie_router_w: w01[:num_experts].to(torch.float32),
            W.ernie_router_w1: w01[num_experts:].to(torch.float32),
            W.ernie_router_bias: bias,
            W.ernie_router_rho: rho,
        }
        ref_router = ErnieSplitFeatureRouter(weights).to(self.device)
        fused_router = ErnieFusedSplitFeatureRouter(weights, topk=topk, topk_norm=True)
        x = torch.randn((512, args_hidden), device=self.device, dtype=torch.bfloat16)
        p_ref, idx_ref = ref_router.routing(
            ref_router.gating(x), topk=topk, topk_norm=True
        )
        p_fused, idx_fused = fused_router(x)
        torch.testing.assert_close(idx_fused, idx_ref.to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(
            p_fused, p_ref.to(torch.float32), rtol=1e-4, atol=1e-5
        )

    @torch.inference_mode()
    def test_p_gather_sum_cta_parity(self) -> None:
        """GatherSum routed combine AOT CTA kernel vs FP32 reference."""
        self.assertIsNotNone(rtp_llm_ops)
        op = rtp_llm_ops.ernie55_moe_gather_sum_routed
        torch.manual_seed(202611)
        for out_dtype in (torch.float32, torch.bfloat16):
            for num_tokens, hidden_d, topk, total_rows in (
                (0, 2048, 10, 16),
                (17, 2048, 10, 64),
                (512, 2048, 10, 1024),
                (1024, 1536, 12, 2048),
            ):
                down = torch.randn(
                    (total_rows, hidden_d), device=self.device, dtype=torch.bfloat16
                )
                slot_idx = torch.randint(
                    -3,
                    total_rows + 2,
                    (num_tokens, topk),
                    device=self.device,
                    dtype=torch.int32,
                )
                out_cta = torch.empty(
                    (num_tokens, hidden_d), device=self.device, dtype=out_dtype
                )
                self.assertTrue(op(down, slot_idx, out_cta))
                ref = torch.zeros(
                    (num_tokens, hidden_d), device=self.device, dtype=torch.float32
                )
                for t in range(num_tokens):
                    for k in range(topk):
                        r = int(slot_idx[t, k].item())
                        if 0 <= r < total_rows:
                            ref[t] += down[r].to(torch.float32)
                ref = ref.to(out_dtype)
                torch.testing.assert_close(out_cta, ref, rtol=1e-2, atol=1e-2)

    @torch.inference_mode()
    def test_q_situ_2d_and_masked_aot_cuda_parity(self) -> None:
        """SharedSiTU strided 2D & routed 2D/masked 3D AOT CUDA parity + CG replay."""
        self.assertIsNotNone(rtp_llm_ops)
        self.assertTrue(rtp_llm_ops.ernie55_ensure_situ_lut_g(4.0))
        op_2d = rtp_llm_ops.ernie55_situ_glu_prob_fp8_quant_2d
        op_masked = rtp_llm_ops.ernie55_situ_glu_prob_fp8_quant_masked
        torch.manual_seed(202611)

        # 1. SharedSiTU strided layout parity across small, medium, large & odd token counts
        for T in (0, 1, 17, 512, 2048, 4096, 8192):
            for beta_lin in (None, 8.0, 25.0):
                proj_out = torch.randn(
                    (T, 6144), device=self.device, dtype=torch.bfloat16
                )
                if beta_lin is not None and T >= 1024:
                    proj_out[17, 2048:] = 20.0
                shared_view = proj_out[:, 2048:]
                comb_ref = torch.empty(
                    (T, 4096), device=self.device, dtype=torch.float8_e4m3fn
                )
                scale_ref = allocate_contiguous_fp8_scale(
                    T, 4096, self.device, 128, True
                )
                comb_cuda = torch.empty_like(comb_ref)
                scale_cuda = allocate_contiguous_fp8_scale(
                    T, 4096, self.device, 128, True
                )

                fused_situ_glu_fp8_quant(
                    shared_view,
                    beta=4.0,
                    beta_lin=beta_lin,
                    out_fp8=comb_ref[:, 2048:],
                    out_scale=scale_ref[:, 4:],
                    scale_ue8m0=True,
                    up_col_offset=2048,
                    size_n=2048,
                )
                self.assertTrue(
                    op_2d(
                        shared_view,
                        None,
                        None,
                        comb_cuda[:, 2048:],
                        scale_cuda[:, 4:],
                        4.0,
                        beta_lin,
                        1e-10,
                        True,
                        2048,
                        2048,
                        False,
                    )
                )
                if T > 0:
                    torch.testing.assert_close(
                        comb_cuda[:, 2048:].view(torch.uint8),
                        comb_ref[:, 2048:].view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        scale_cuda[:, 4:], scale_ref[:, 4:], rtol=0, atol=0
                    )

        # 2. Routed 2D parity across M regimes
        for T in (0, 1, 64, 3552, 8192, 40960):
            gu = torch.randn((T, 4096), device=self.device, dtype=torch.bfloat16)
            probs = torch.rand((T,), device=self.device, dtype=torch.float32) * 0.5
            if T > 0:
                probs[0] = 0.0
            q_ref = torch.empty(
                (T, 2048), device=self.device, dtype=torch.float8_e4m3fn
            )
            s_ref = allocate_contiguous_fp8_scale(T, 2048, self.device, 128, True)
            q_exact = torch.empty_like(q_ref)
            s_exact = torch.empty_like(s_ref)
            self.assertTrue(
                op_2d(
                    gu,
                    probs,
                    None,
                    q_ref,
                    s_ref,
                    4.0,
                    25.0,
                    1e-10,
                    True,
                    2048,
                    2048,
                    False,
                )
            )
            self.assertTrue(
                op_2d(
                    gu,
                    probs,
                    None,
                    q_exact,
                    s_exact,
                    4.0,
                    25.0,
                    1e-10,
                    True,
                    2048,
                    2048,
                    False,
                )
            )
            if T > 0:
                self.assertTrue(
                    torch.equal(q_exact.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(s_exact, s_ref))

        # 3. Decode 3D Masked SiTU parity (eager + CUDA Graph capture)
        def _check_masked_parity(
            e_loc, m_max, size_n, up_off, masked_vals, beta, beta_lin, expected_m
        ):
            two_n = up_off + size_n
            gu = (
                torch.randn(
                    (e_loc, m_max, two_n), device=self.device, dtype=torch.bfloat16
                )
                * 2.0
            )
            probs = torch.rand((e_loc, m_max), device=self.device, dtype=torch.float32)
            probs[0, 0] = 0.0
            masked_m = torch.tensor(masked_vals, device=self.device, dtype=torch.int32)
            out_q = torch.empty(
                (e_loc, m_max, size_n), device=self.device, dtype=torch.float8_e4m3fn
            )
            out_s = allocate_masked_fp8_scale(
                e_loc, m_max, size_n, self.device, 128, True
            )
            self.assertTrue(
                op_masked(
                    gu,
                    probs,
                    masked_m,
                    out_q,
                    out_s,
                    beta,
                    beta_lin,
                    1e-10,
                    True,
                    up_off,
                    size_n,
                    expected_m,
                    False,
                )
            )
            for e in range(e_loc):
                vm = min(max(int(masked_m[e].item()), 0), m_max)
                if vm == 0:
                    continue
                g = gu[e, :vm, :size_n].float()
                u = gu[e, :vm, up_off : up_off + size_n].float()
                sg = (beta * torch.tanh(g / beta)) * torch.sigmoid(g)
                ut = beta_lin * torch.tanh(u / beta_lin) if beta_lin is not None else u
                act = sg * ut * probs[e, :vm].unsqueeze(1)
                act_grp = act.view(vm, size_n // 128, 128)
                amax = act_grp.abs().amax(dim=-1).clamp_min(1e-10)
                raw_s = amax / 448.0
                s_bits = raw_s.view(torch.int32)
                ue_exp = (
                    ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(torch.int32)
                ).clamp(1, 254)
                inv_scale = (ue_exp << 23).view(torch.float32)
                ref_q = (
                    (act_grp / inv_scale.unsqueeze(-1))
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(vm, size_n)
                )
                num_groups = size_n // 128
                num_packed = (num_groups + 3) // 4
                pad_groups = num_packed * 4 - num_groups
                ue_pad = F.pad(ue_exp, (0, pad_groups)) if pad_groups > 0 else ue_exp
                shifts = (
                    torch.arange(4, device=self.device, dtype=torch.int32) * 8
                ).view(1, 1, 4)
                ref_s = (
                    (ue_pad.view(vm, num_packed, 4) << shifts)
                    .sum(dim=-1)
                    .to(torch.int32)
                )
                self.assertTrue(torch.equal(out_s[e, :vm], ref_s))
                q_u8 = out_q[e, :vm].view(torch.uint8).to(torch.int32)
                rq_u8 = ref_q.view(torch.uint8).to(torch.int32)
                q_ord = torch.where(
                    (q_u8 & 0x7F) == 0,
                    0,
                    torch.where(q_u8 >= 0x80, -(q_u8 & 0x7F), q_u8),
                )
                rq_ord = torch.where(
                    (rq_u8 & 0x7F) == 0,
                    0,
                    torch.where(rq_u8 >= 0x80, -(rq_u8 & 0x7F), rq_u8),
                )
                self.assertLessEqual(int((q_ord - rq_ord).abs().max().item()), 1)
                both_zero = ((q_u8 & 0x7F) == 0) & ((rq_u8 & 0x7F) == 0)
                n_diff = int(((q_u8 != rq_u8) & ~both_zero).sum().item())
                self.assertLessEqual(n_diff, 8)

        _check_masked_parity(8, 16, 512, 512, [0, 3, 0, 7, 16, 1, 0, 20], 4.0, 25.0, 1)
        _check_masked_parity(
            64,
            32,
            2048,
            2048,
            [0 if i % 3 == 0 else (i % 9) for i in range(64)],
            4.0,
            25.0,
            2,
        )
        _check_masked_parity(64, 32, 2048, 2048, [0] * 64, 4.0, None, 1)
        _check_masked_parity(16, 8, 768, 1024, [1, 0, 5, 2] * 4, 4.0, 25.0, 2)

        # Single CG capture + mutated replay correctness check on op_masked
        gu_cg = torch.randn((16, 32, 4096), device=self.device, dtype=torch.bfloat16)
        pr_cg = torch.rand((16, 32), device=self.device, dtype=torch.float32)
        mm_cg = torch.tensor(
            [4 if i % 2 == 0 else 0 for i in range(16)],
            device=self.device,
            dtype=torch.int32,
        )
        oq_cg = torch.empty(
            (16, 32, 2048), device=self.device, dtype=torch.float8_e4m3fn
        )
        os_cg = allocate_masked_fp8_scale(16, 32, 2048, self.device, 128, True)
        oq_eager = torch.empty_like(oq_cg)
        os_eager = allocate_masked_fp8_scale(16, 32, 2048, self.device, 128, True)
        op_masked(
            gu_cg,
            pr_cg,
            mm_cg,
            oq_cg,
            os_cg,
            4.0,
            25.0,
            1e-10,
            True,
            2048,
            2048,
            2,
            False,
        )
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            op_masked(
                gu_cg,
                pr_cg,
                mm_cg,
                oq_cg,
                os_cg,
                4.0,
                25.0,
                1e-10,
                True,
                2048,
                2048,
                2,
                False,
            )
        gu_cg.normal_()
        pr_cg.uniform_()
        g.replay()
        op_masked(
            gu_cg,
            pr_cg,
            mm_cg,
            oq_eager,
            os_eager,
            4.0,
            25.0,
            1e-10,
            True,
            2048,
            2048,
            2,
            False,
        )
        torch.cuda.synchronize(self.device)
        for e in range(16):
            vm = int(mm_cg[e].item())
            if vm > 0:
                self.assertTrue(
                    torch.equal(
                        oq_cg[e, :vm].view(torch.uint8),
                        oq_eager[e, :vm].view(torch.uint8),
                    )
                )
                self.assertTrue(torch.equal(os_cg[e, :vm], os_eager[e, :vm]))
        g.reset()

    @torch.inference_mode()
    def test_r_gather_sum_and_prefill_scatter_aot_parity(self) -> None:
        """AOT CUDA GatherSum and PrefillScatter parity on large uniform & skewed batches."""
        self.assertIsNotNone(rtp_llm_ops)
        op_gs = rtp_llm_ops.ernie55_moe_gather_sum_routed
        op_sc = rtp_llm_ops.ernie55_moe_prefill_scatter_tokens
        torch.manual_seed(202611)

        for label, num_tokens, down_rows, density_mode in (
            ("uniform_64k", 65536, 81920, "unif"),
            ("skewed_64k", 65536, 220000, "skew"),
        ):
            topk = 10
            hidden_d = 2048
            down_out = torch.randn(
                (down_rows, hidden_d), device=self.device, dtype=torch.bfloat16
            )
            if density_mode == "unif":
                slot_row_idx = torch.randint(
                    -down_rows * 7,
                    down_rows,
                    (num_tokens, topk),
                    device=self.device,
                    dtype=torch.int32,
                )
                slot_row_idx = torch.where(slot_row_idx < 0, -1, slot_row_idx)
            else:
                slot_row_idx = torch.randint(
                    0,
                    down_rows,
                    (num_tokens, topk),
                    device=self.device,
                    dtype=torch.int32,
                )
                slot_row_idx[:, 4:] = -1
            routed = torch.empty(
                (num_tokens, hidden_d), device=self.device, dtype=torch.bfloat16
            )
            self.assertTrue(op_gs(down_out, slot_row_idx, routed))

            ref = torch.zeros((256, hidden_d), device=self.device, dtype=torch.float32)
            for t in range(256):
                for k in range(topk):
                    r = int(slot_row_idx[t, k].item())
                    if r >= 0:
                        ref[t] += down_out[r].float()
            torch.testing.assert_close(
                routed[:256], ref.to(torch.bfloat16), rtol=0, atol=0
            )

        num_tokens = 65536
        topk = 10
        hidden_k = 2048
        num_local_experts = 64
        m_buf = 220000
        z_fp8 = torch.randint(
            -120, 120, (num_tokens, hidden_k), device=self.device, dtype=torch.int8
        ).view(torch.float8_e4m3fn)
        z_scale = allocate_contiguous_fp8_scale(
            num_tokens, hidden_k, self.device, 128, True
        )
        probs = torch.rand((num_tokens, topk), device=self.device, dtype=torch.float32)
        vals = torch.arange(
            num_tokens * topk, device=self.device, dtype=torch.int32
        ).view(num_tokens, topk)
        num_global_experts = 8 * num_local_experts
        gid = (vals * 17) % num_global_experts
        local_ids = torch.where(gid < num_local_experts, gid, -1)
        slot_intra = vals // num_global_experts
        expert_starts = (
            torch.arange(num_local_experts, device=self.device, dtype=torch.int32)
            * 3200
        )
        perm_z = torch.empty(
            (m_buf, hidden_k), device=self.device, dtype=torch.float8_e4m3fn
        )
        perm_s = allocate_contiguous_fp8_scale(m_buf, hidden_k, self.device, 128, True)
        perm_p = torch.empty((m_buf,), device=self.device, dtype=torch.float32)
        slot_row_idx = torch.empty(
            (num_tokens, topk), device=self.device, dtype=torch.int32
        )
        self.assertTrue(
            op_sc(
                z_fp8,
                z_scale,
                probs,
                local_ids,
                slot_intra,
                expert_starts,
                perm_z,
                perm_s,
                perm_p,
                slot_row_idx,
            )
        )
        for t in range(128):
            for k in range(topk):
                lid = int(local_ids[t, k].item())
                if 0 <= lid < num_local_experts:
                    dst = int(expert_starts[lid].item() + slot_intra[t, k].item())
                    self.assertEqual(int(slot_row_idx[t, k].item()), dst)
                    self.assertTrue(
                        torch.equal(
                            perm_z[dst].view(torch.uint8), z_fp8[t].view(torch.uint8)
                        )
                    )
                    self.assertAlmostEqual(
                        float(perm_p[dst].item()), float(probs[t, k].item()), places=6
                    )
                else:
                    self.assertEqual(int(slot_row_idx[t, k].item()), -1)


if __name__ == "__main__":
    unittest.main()
