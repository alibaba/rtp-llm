"""FUNCTIONAL UT: ERNIE-5.5 prefill MegaMoE production-kernel parity on SM103.

Asserts the COMMITTED production prefill MoE kernel path —
``fused_pack_mega_moe_inputs_optimized`` + ``deep_gemm.fp8_fp4_mega_moe`` +
``run_moe_chunks``, the exact call chain of
``ErnieFusedLatentMoe._forward_routed_mega_moe`` in
``rtp_llm/models_py/modules/ernie55/fused_moe/latent_moe_fp8.py``, including
the shape-gated water-filling EP input redistribution
(``MegaMoePrefillRebalancer``) — against an
exact FP32 dequantized-oracle MoE reference on a 4-GPU EP4 cluster at
PRODUCTION token distributions:

  * DP4/EP4 asymmetric prefill ``[65536, 0, 0, 0]`` (64K-context prefill
    concentrated on one DP rank; exercises chunked execution, the
    single-chunk full-cap path, 0-token idle ranks, AND the rebalanced
    exchange path that ships for imbalanced prefill shapes).
  * CP4/EP4 balanced prefill ``[16384] * 4`` (input-balanced topology stays
    on the plain path).
  * Cheap edge shapes (``[128]*4``, ``[512,0,0,0]``, ``[257,13,0,111]``) for
    0-token ranks, unaligned token counts, small-M boundaries, and the
    rebalancer's minimal-exchange plan at irregular splits.

Routing uses both ``uniform`` and hot-expert ``skewed`` distributions at the
production shapes. Tolerances are hard and documented at ``_COS_FLOOR`` /
``_MEAN_ABS_CEIL`` / ``_MAX_ABS_CEIL`` below.
"""

from __future__ import annotations

import gc
import math
import time
import traceback
import unittest
from typing import List, Optional, Tuple

import deep_gemm
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import (
    destroy_distributed_environment,
    init_distributed_environment,
)
from rtp_llm.models_py.kernels.cuda.quant_layouts import (
    FP4_BLOCK,
    dequantize_fp4_weight,
    prepare_fp4_weight_scale_for_deepgemm,
    quantize_moe_weight_to_fp4_ue8m0,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    _activate_mega_moe_rank_nvcc_tmpdir,
    _restore_tmpdir,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    run_moe_chunks,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.rebalance import (
    MegaMoePrefillRebalancer,
    needs_ep_input_rebalance,
)
from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (
    fused_pack_mega_moe_inputs_optimized,
)
from rtp_llm.ops import NcclCommConfig, ParallelismConfig
from rtp_llm.test.community.ernie55.synth_fixtures import cosine_sim as _cosine_sim
from rtp_llm.test.community.ernie55.synth_fixtures import (
    find_free_port as _find_free_port,
)

_LATENT_DIM = 2048
_INTER_DIM = 2048
_NUM_EXPERTS = 512
_TOPK = 10
_EP_SIZE = 4
_LOCAL_EXPERTS = _NUM_EXPERTS // _EP_SIZE
_SITU_BETA = 4.0
_SITU_LIN_BETA = 25.0


def _interleave_w13_fp4(
    w1_q: torch.Tensor,
    w1_s_f32: torch.Tensor,
    w3_q: torch.Tensor,
    w3_s_f32: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate [w1 (gate) ; w3 (up)] along dim=1 matching ErnieFusedLatentMoe."""
    w13_q = torch.cat([w1_q, w3_q], dim=1).contiguous()
    w13_s = torch.cat([w1_s_f32, w3_s_f32], dim=1).contiguous()
    return w13_q, w13_s


def _build_local_mxfp4_weights(
    ep_rank: int, device: torch.device, seed: int = 2026
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build deterministic MXFP4 local weights [128, ...] for rank `ep_rank`."""
    g = torch.Generator(device="cpu").manual_seed(seed + ep_rank * 97)
    s1 = 1.0 / math.sqrt(_LATENT_DIM)
    s2 = 1.0 / math.sqrt(_INTER_DIM)
    w1_bf16 = (
        torch.randn((_LOCAL_EXPERTS, _INTER_DIM, _LATENT_DIM), generator=g) * s1
    ).to(device=device, dtype=torch.bfloat16)
    w3_bf16 = (
        torch.randn((_LOCAL_EXPERTS, _INTER_DIM, _LATENT_DIM), generator=g) * s1
    ).to(device=device, dtype=torch.bfloat16)
    w2_bf16 = (
        torch.randn((_LOCAL_EXPERTS, _LATENT_DIM, _INTER_DIM), generator=g) * s2
    ).to(device=device, dtype=torch.bfloat16)

    w1_q, w1_s = quantize_moe_weight_to_fp4_ue8m0(w1_bf16, block_size=FP4_BLOCK)
    w3_q, w3_s = quantize_moe_weight_to_fp4_ue8m0(w3_bf16, block_size=FP4_BLOCK)
    w2_q, w2_s = quantize_moe_weight_to_fp4_ue8m0(w2_bf16, block_size=FP4_BLOCK)

    w13_q, w13_s_f32 = _interleave_w13_fp4(w1_q, w1_s, w3_q, w3_s)
    w13_s_packed = prepare_fp4_weight_scale_for_deepgemm(
        w13_s_f32, 2 * _INTER_DIM, _LATENT_DIM, num_groups=_LOCAL_EXPERTS
    )
    w2_s_packed = prepare_fp4_weight_scale_for_deepgemm(
        w2_s, _LATENT_DIM, _INTER_DIM, num_groups=_LOCAL_EXPERTS
    )
    return w13_q, w13_s_packed, w2_q, w2_s_packed, w13_s_f32, w2_s


def _make_routing(
    num_tokens: int,
    mode: str,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (z_bf16, top_indices [T,10] int32, probs [T,10] float32)."""
    if num_tokens == 0:
        return (
            torch.empty((0, _LATENT_DIM), device=device, dtype=torch.bfloat16),
            torch.empty((0, _TOPK), device=device, dtype=torch.int32),
            torch.empty((0, _TOPK), device=device, dtype=torch.float32),
        )
    g = torch.Generator(device="cpu").manual_seed(seed)
    z_bf16 = (torch.randn((num_tokens, _LATENT_DIM), generator=g) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    if mode == "uniform":
        logits = torch.randn(
            (num_tokens, _NUM_EXPERTS), generator=g, dtype=torch.float32
        )
    elif mode == "skewed":
        logits = torch.randn(
            (num_tokens, _NUM_EXPERTS), generator=g, dtype=torch.float32
        )
        bias = torch.zeros((_NUM_EXPERTS,), dtype=torch.float32)
        hot = [3, 11, 27, 45, 71, 102, 260, 275, 290, 310, 140, 410]
        for idx, e in enumerate(hot):
            bias[e] = 3.2 - 0.12 * idx
        logits += bias.unsqueeze(0)
    else:
        raise ValueError(f"Unknown routing mode: {mode}")

    logits_gpu = logits.to(device)
    vals, top_idx = torch.topk(logits_gpu, _TOPK, dim=-1, largest=True, sorted=False)
    probs = torch.softmax(vals, dim=-1, dtype=torch.float32)
    return z_bf16, top_idx.to(torch.int32).contiguous(), probs.contiguous()


def _situ_glu_fp32(gu: torch.Tensor) -> torch.Tensor:
    gate, up = gu[..., :_INTER_DIM], gu[..., _INTER_DIM:]
    g = torch.sigmoid(gate) * _SITU_BETA * torch.tanh(gate / _SITU_BETA)
    u = _SITU_LIN_BETA * torch.tanh(up / _SITU_LIN_BETA)
    return g * u


def _fp32_oracle_distributed(
    z_bf16: torch.Tensor,
    top_indices: torch.Tensor,
    probs: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s_f32: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s_f32: torch.Tensor,
    ep_rank: int,
    ep_size: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Compute exact 512-expert FP32 dequantized reference across EP=4 ranks."""
    device = z_bf16.device
    local_n = torch.tensor([z_bf16.shape[0]], device=device, dtype=torch.int64)
    all_n = [torch.zeros_like(local_n) for _ in range(ep_size)]
    dist.all_gather(all_n, local_n, group=group)
    counts = [int(x.item()) for x in all_n]
    max_n = max(max(counts), 1)
    total_n = sum(counts)

    z_pad = torch.zeros((max_n, _LATENT_DIM), device=device, dtype=torch.bfloat16)
    idx_pad = torch.full((max_n, _TOPK), -1, device=device, dtype=torch.int32)
    pr_pad = torch.zeros((max_n, _TOPK), device=device, dtype=torch.float32)
    if z_bf16.shape[0] > 0:
        z_pad[: z_bf16.shape[0]].copy_(z_bf16)
        idx_pad[: z_bf16.shape[0]].copy_(top_indices)
        pr_pad[: z_bf16.shape[0]].copy_(probs)

    g_z = [torch.empty_like(z_pad) for _ in range(ep_size)]
    g_idx = [torch.empty_like(idx_pad) for _ in range(ep_size)]
    g_pr = [torch.empty_like(pr_pad) for _ in range(ep_size)]
    dist.all_gather(g_z, z_pad, group=group)
    dist.all_gather(g_idx, idx_pad, group=group)
    dist.all_gather(g_pr, pr_pad, group=group)

    x_all = torch.cat([g_z[r][: counts[r]] for r in range(ep_size)], dim=0).float()
    idx_all = torch.cat([g_idx[r][: counts[r]] for r in range(ep_size)], dim=0)
    pr_all = torch.cat([g_pr[r][: counts[r]] for r in range(ep_size)], dim=0)

    local_out = torch.zeros((total_n, _LATENT_DIM), device=device, dtype=torch.float32)
    e_start = ep_rank * _LOCAL_EXPERTS
    for loc_e in range(_LOCAL_EXPERTS):
        gid = e_start + loc_e
        tok_pos, slot_pos = torch.where(idx_all == gid)
        if tok_pos.numel() == 0:
            continue
        w13_f = dequantize_fp4_weight(w13_q[loc_e], w13_s_f32[loc_e])
        w2_f = dequantize_fp4_weight(w2_q[loc_e], w2_s_f32[loc_e])
        gu = x_all[tok_pos] @ w13_f.t()
        act = _situ_glu_fp32(gu) * pr_all[tok_pos, slot_pos].unsqueeze(-1)
        down = act @ w2_f.t()
        local_out.index_add_(0, tok_pos, down)

    dist.all_reduce(local_out, op=dist.ReduceOp.SUM, group=group)
    start = sum(counts[:ep_rank])
    end = start + counts[ep_rank]
    return local_out[start:end].to(torch.bfloat16)


def _run_megamoe_v1(
    z_bf16: torch.Tensor,
    probs: torch.Tensor,
    top_indices: torch.Tensor,
    l1_w_s: Tuple[torch.Tensor, torch.Tensor],
    l2_w_s: Tuple[torch.Tensor, torch.Tensor],
    sym_buf: deep_gemm.SymmBuffer,
    y_scratch: torch.Tensor,
    *,
    fast_math: bool,
    rebalancer: Optional[MegaMoePrefillRebalancer] = None,
) -> torch.Tensor:
    """Drive the production MegaMoE v1 call chain."""

    def _call_mega(t: int) -> torch.Tensor:
        y_chunk = y_scratch[:t]
        deep_gemm.fp8_fp4_mega_moe(
            y=y_chunk,
            l1_weights=l1_w_s,
            l2_weights=l2_w_s,
            sym_buffer=sym_buf,
            recipe=(1, 1, FP4_BLOCK),
            activation="situ",
            fast_math=fast_math,
            activation_beta=_SITU_BETA,
            activation_linear_beta=_SITU_LIN_BETA,
        )
        return y_chunk

    if rebalancer is not None:
        counts = rebalancer.gather_counts(int(z_bf16.shape[0]))
        if needs_ep_input_rebalance(counts):
            return rebalancer.redistribute_forward(
                z_bf16,
                probs,
                top_indices,
                sym_buf=sym_buf,
                call_mega=_call_mega,
                counts=counts,
            )

    def _call_chunk(start: int, end: int, _out: Optional[torch.Tensor]) -> torch.Tensor:
        t = end - start
        if t > 0:
            fused_pack_mega_moe_inputs_optimized(
                z_bf16[start:end],
                probs[start:end],
                top_indices[start:end],
                sym_buf.x[:t],
                sym_buf.x_sf[:t],
                sym_buf.topk_idx[:t],
                sym_buf.topk_weights[:t],
                allow_int32_indices=True,
            )
        return _call_mega(t)

    return run_moe_chunks(
        z_bf16,
        int(sym_buf.num_max_tokens_per_rank),
        _call_chunk,
    )


# ---------------------------------------------------------------------------
# Scenarios: (name, per-rank token counts, routing mode).
# ---------------------------------------------------------------------------
_PARITY_SCENARIOS = [
    # Production shapes (lane baseline contract): both routings.
    ("asym_65536", [65536, 0, 0, 0], "uniform"),
    ("asym_65536", [65536, 0, 0, 0], "skewed"),
    ("bal_16384x4", [16384, 16384, 16384, 16384], "uniform"),
    ("bal_16384x4", [16384, 16384, 16384, 16384], "skewed"),
    # Edge coverage (cheap): 0-token ranks, unaligned counts, small M.
    ("bal_128x4", [128, 128, 128, 128], "uniform"),
    ("asym_512_0_0_0", [512, 0, 0, 0], "uniform"),
    ("irreg_257_13_0_111", [257, 13, 0, 111], "uniform"),
]

# Symm-buffer capacity (requested max tokens per rank) each scenario runs at.
# The production 64K asymmetric prefill runs BOTH chunked (cap 16384 ->
# aligned 17280, four chunks) and single-chunk full-cap (cap 65536 ->
# aligned 66240); everything else runs at the prefill chunk cap.
_SCENARIO_CAPS = {
    "asym_65536": (16384, 65536),
    "bal_16384x4": (16384,),
    "bal_128x4": (16384,),
    "asym_512_0_0_0": (16384,),
    "irreg_257_13_0_111": (16384,),
}

# ---------------------------------------------------------------------------
# Hard parity tolerance vs the exact FP32 dequantized oracle.
#
# The production kernel quantizes activations to FP8 e4m3 with 1x128 UE8M0
# scales and keeps experts in MXFP4, so its output carries bounded quant
# noise. Measured on the production shapes themselves (remote SM103_CU13 /
# SM103_CU13 pool, deep_gemm 2.8.2+b86e7f0.cu132, 2026-11-26, runs
# ernie55_megamoe_bench_4 and ernie55_megamoe_baseline_1, all PASSED):
# cos_vs_fp32 in [0.998909, 0.998919], mean_abs <= 1.95e-3, and
# max_abs <= 2.54e-2 across every shape/routing/cap/fastmath combination.
# The bounds below keep >= 2.3x margin over that measured worst case, while
# a genuinely broken kernel (wrong routing, missing expert contributions,
# scale corruption) lands at cos << 0.99 or mean_abs on the order of the
# output scale and fails hard.
# ---------------------------------------------------------------------------
_COS_FLOOR = 0.995
_MEAN_ABS_CEIL = 5.0e-3
_MAX_ABS_CEIL = 6.0e-2


def _gather_full(
    local: torch.Tensor,
    counts: List[int],
    group: dist.ProcessGroup,
    device: torch.device,
) -> torch.Tensor:
    """Gather every rank's [counts[rank], latent] slice into the full cluster tensor."""
    max_n = max(max(counts), 1)
    pad = torch.zeros((max_n, _LATENT_DIM), device=device, dtype=torch.bfloat16)
    if local.shape[0] > 0:
        pad[: local.shape[0]].copy_(local)
    gathered = [torch.empty_like(pad) for _ in range(_EP_SIZE)]
    dist.all_gather(gathered, pad, group=group)
    return torch.cat([gathered[r][: counts[r]] for r in range(_EP_SIZE)], dim=0)


def _parity_worker_main(rank: int, port: int, queue) -> None:
    try:
        dev = torch.device("cuda", rank)
        torch.cuda.set_device(dev)

        pc = ParallelismConfig()
        pc.dp_size = _EP_SIZE
        pc.dp_rank = rank
        pc.ep_size = _EP_SIZE
        pc.ep_rank = rank
        pc.tp_size = 1
        pc.tp_rank = 0
        pc.ffn_tp_size = 1
        pc.ffn_tp_rank = 0
        pc.world_size = _EP_SIZE
        pc.world_rank = rank
        pc.local_rank = rank
        pc.local_world_size = _EP_SIZE
        nccl_cfg = NcclCommConfig(
            nccl_ip="127.0.0.1",
            tp_nccl_port=port + 1,
            dp_tp_nccl_port=port + 2,
            ffn_tp_nccl_port=port + 3,
        )
        init_distributed_environment(
            pc,
            nccl_comm_config=nccl_cfg,
            nccl_init_port=port,
            backend="nccl",
            timeout=180,
        )
        group = dist.group.WORLD

        if rank == 0:
            props = torch.cuda.get_device_properties(dev)
            print(
                f"[HW] device={props.name} sms={props.multi_processor_count} "
                f"total_mem_gb={props.total_memory / (1024**3):.1f} "
                f"deep_gemm={deep_gemm.__file__}",
                flush=True,
            )

        # Deterministic local MXFP4 weights [128, ...] (same recipe as the bench).
        w13_q, w13_s_packed, w2_q, w2_s_packed, w13_s_f32, w2_s_f32 = (
            _build_local_mxfp4_weights(rank, dev, seed=2026)
        )
        (l1_w_mm, l1_s_mm), (l2_w_mm, l2_s_mm) = (
            deep_gemm.transform_weights_for_mega_moe(
                (w13_q, w13_s_packed), (w2_q, w2_s_packed), activation="situ"
            )
        )
        l1_w_s = (l1_w_mm, l1_s_mm)
        l2_w_s = (l2_w_mm, l2_s_mm)
        # Production prefill rebalancer: mirrors the lazy instance
        # ErnieFusedLatentMoe builds for eager prefill forwards.
        rebalancer = MegaMoePrefillRebalancer(
            rank,
            _EP_SIZE,
            group,
            dev,
            latent_dim=_LATENT_DIM,
            topk=_TOPK,
            num_experts=_NUM_EXPERTS,
        )

        failures: List[str] = []
        for cap_req in (16384, 65536):
            sym_buf = deep_gemm.get_symm_buffer_for_mega_moe(
                group,
                _NUM_EXPERTS,
                cap_req,
                _TOPK,
                _LATENT_DIM,
                _INTER_DIM,
                num_shared_experts=0,
                mma_type="fp8xfp4",
                activation="situ",
            )
            aligned_cap = int(sym_buf.num_max_tokens_per_rank)
            y_scratch = torch.empty(
                (aligned_cap, _LATENT_DIM), device=dev, dtype=torch.bfloat16
            )
            _, prev_tmpdir = _activate_mega_moe_rank_nvcc_tmpdir(rank)
            try:
                for sname, counts, rmode in _PARITY_SCENARIOS:
                    if cap_req not in _SCENARIO_CAPS[sname]:
                        continue
                    z_bf, top_idx, probs = _make_routing(
                        counts[rank], rmode, 7000 + rank, dev
                    )
                    oracle = _fp32_oracle_distributed(
                        z_bf,
                        top_idx,
                        probs,
                        w13_q,
                        w13_s_f32,
                        w2_q,
                        w2_s_f32,
                        rank,
                        _EP_SIZE,
                        group,
                    )
                    ref_all = _gather_full(oracle, counts, group, dev)
                    for fast_math in (False, True):
                        cand = _run_megamoe_v1(
                            z_bf,
                            probs,
                            top_idx,
                            l1_w_s,
                            l2_w_s,
                            sym_buf,
                            y_scratch,
                            fast_math=fast_math,
                            rebalancer=rebalancer,
                        )
                        got_all = _gather_full(cand, counts, group, dev)
                        if rank == 0:
                            diff = (got_all.float() - ref_all.float()).abs()
                            cos_ref = _cosine_sim(got_all, ref_all)
                            mean_abs = diff.mean().item()
                            max_abs = diff.max().item()
                            tag = f"{sname} {rmode} cap{aligned_cap} mega_v1_fm{int(fast_math)}"
                            print(
                                f"[PARITY {tag}] cos_vs_fp32={cos_ref:.6f} "
                                f"mean_abs={mean_abs:.4e} max_abs={max_abs:.4e}",
                                flush=True,
                            )
                            if cos_ref < _COS_FLOOR:
                                failures.append(
                                    f"{tag} cos_vs_fp32={cos_ref:.6f} < {_COS_FLOOR}"
                                )
                            if mean_abs > _MEAN_ABS_CEIL:
                                failures.append(
                                    f"{tag} mean_abs={mean_abs:.4e} > {_MEAN_ABS_CEIL}"
                                )
                            if max_abs > _MAX_ABS_CEIL:
                                failures.append(
                                    f"{tag} max_abs={max_abs:.4e} > {_MAX_ABS_CEIL}"
                                )
                        del cand, got_all
                    del z_bf, top_idx, probs, oracle, ref_all
                    gc.collect()
                    torch.cuda.empty_cache()
                dist.barrier(group=group)
            finally:
                _restore_tmpdir(prev_tmpdir)
                sym_buf.destroy()
                del sym_buf, y_scratch
                gc.collect()
                torch.cuda.empty_cache()

        if failures:
            raise AssertionError(
                "MegaMoE prefill parity failures: " + "; ".join(failures)
            )

        dist.barrier(device_ids=[rank])
        destroy_distributed_environment()
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise


def _quantize_block_ue8m0_fp8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, N, K] BF16 weights to 128x128 UE8M0 FP8 (e4m3fn) + float32 scales."""
    e, n, k = w_bf16.shape
    wf = w_bf16.float().view(e, n // 128, 128, k // 128, 128)
    amax = wf.abs().amax(dim=(2, 4)).clamp_min(1e-10)
    raw_sf = amax / 448.0
    sf = torch.exp2(torch.ceil(torch.log2(raw_sf))).contiguous()
    q = (wf / sf[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(e, n, k).contiguous(), sf


def _dequantize_block_fp8(q_fp8: torch.Tensor, sf_f32: torch.Tensor) -> torch.Tensor:
    s_exp = sf_f32.repeat_interleave(128, dim=-2).repeat_interleave(128, dim=-1)
    return q_fp8.float() * s_exp


def _qdq_act_1x128_ue8m0(x_bf16: torch.Tensor) -> torch.Tensor:
    xf = x_bf16.float()
    t, d = xf.shape
    xv = xf.view(t, d // 128, 128)
    amax = xv.abs().amax(dim=-1).clamp_min(1e-10)
    sf = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (xv / sf.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * sf.unsqueeze(-1)).view(t, d)


def _fp32_fp8_oracle_distributed(
    z_bf16: torch.Tensor,
    top_indices: torch.Tensor,
    probs: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s_f32: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s_f32: torch.Tensor,
    ep_rank: int,
    ep_size: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    device = z_bf16.device
    local_n = torch.tensor([z_bf16.shape[0]], device=device, dtype=torch.int64)
    all_n = [torch.zeros_like(local_n) for _ in range(ep_size)]
    dist.all_gather(all_n, local_n, group=group)
    counts = [int(x.item()) for x in all_n]
    max_n = max(max(counts), 1)
    total_n = sum(counts)

    z_pad = torch.zeros((max_n, _LATENT_DIM), device=device, dtype=torch.bfloat16)
    idx_pad = torch.full((max_n, _TOPK), -1, device=device, dtype=torch.int32)
    pr_pad = torch.zeros((max_n, _TOPK), device=device, dtype=torch.float32)
    if z_bf16.shape[0] > 0:
        z_pad[: z_bf16.shape[0]].copy_(z_bf16)
        idx_pad[: z_bf16.shape[0]].copy_(top_indices)
        pr_pad[: z_bf16.shape[0]].copy_(probs)

    g_z = [torch.empty_like(z_pad) for _ in range(ep_size)]
    g_idx = [torch.empty_like(idx_pad) for _ in range(ep_size)]
    g_pr = [torch.empty_like(pr_pad) for _ in range(ep_size)]
    dist.all_gather(g_z, z_pad, group=group)
    dist.all_gather(g_idx, idx_pad, group=group)
    dist.all_gather(g_pr, pr_pad, group=group)

    x_all = _qdq_act_1x128_ue8m0(
        torch.cat([g_z[r][: counts[r]] for r in range(ep_size)], dim=0)
    )
    idx_all = torch.cat([g_idx[r][: counts[r]] for r in range(ep_size)], dim=0)
    pr_all = torch.cat([g_pr[r][: counts[r]] for r in range(ep_size)], dim=0)

    local_out = torch.zeros((total_n, _LATENT_DIM), device=device, dtype=torch.float32)
    local_e = _NUM_EXPERTS // ep_size
    e_start = ep_rank * local_e
    for loc_e in range(local_e):
        gid = e_start + loc_e
        tok_pos, slot_pos = torch.where(idx_all == gid)
        if tok_pos.numel() == 0:
            continue
        w13_f = _dequantize_block_fp8(w13_q[loc_e], w13_s_f32[loc_e])
        w2_f = _dequantize_block_fp8(w2_q[loc_e], w2_s_f32[loc_e])
        gu = x_all[tok_pos] @ w13_f.t()
        act = _situ_glu_fp32(gu) * pr_all[tok_pos, slot_pos].unsqueeze(-1)
        down = act @ w2_f.t()
        local_out.index_add_(0, tok_pos, down)

    dist.all_reduce(local_out, op=dist.ReduceOp.SUM, group=group)
    start = sum(counts[:ep_rank])
    end = start + counts[ep_rank]
    return local_out[start:end].to(torch.bfloat16)


def _fp8_parity_worker_main(rank: int, port: int, queue) -> None:
    try:
        import math

        from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
        from rtp_llm.models_py.modules.ernie55.fused_moe.latent_moe_fp8 import (
            ErnieFusedLatentMoe,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
            _MEGA_FP8_BUF_CACHE,
        )
        from rtp_llm.utils.model_weight import W

        dev = torch.device("cuda", rank)
        torch.cuda.set_device(dev)
        cap_major, _ = torch.cuda.get_device_capability(dev)

        pc = ParallelismConfig()
        pc.dp_size = _EP_SIZE
        pc.dp_rank = rank
        pc.ep_size = _EP_SIZE
        pc.ep_rank = rank
        pc.tp_size = 1
        pc.tp_rank = 0
        pc.ffn_tp_size = 1
        pc.ffn_tp_rank = 0
        pc.world_size = _EP_SIZE
        pc.world_rank = rank
        pc.local_rank = rank
        pc.local_world_size = _EP_SIZE
        nccl_cfg = NcclCommConfig(
            nccl_ip="127.0.0.1",
            tp_nccl_port=port + 1,
            dp_tp_nccl_port=port + 2,
            ffn_tp_nccl_port=port + 3,
        )
        init_distributed_environment(
            pc,
            nccl_comm_config=nccl_cfg,
            nccl_init_port=port,
            backend="nccl",
            timeout=180,
        )
        group = dist.group.WORLD
        if cap_major != 10:
            dist.barrier(device_ids=[rank])
            destroy_distributed_environment()
            return

        local_e = _NUM_EXPERTS // _EP_SIZE
        g = torch.Generator(device="cpu").manual_seed(3031 + rank * 97)
        s1 = 1.0 / math.sqrt(_LATENT_DIM)
        s2 = 1.0 / math.sqrt(_INTER_DIM)
        w1_bf16 = (
            torch.randn((local_e, _INTER_DIM, _LATENT_DIM), generator=g) * s1
        ).to(device=dev, dtype=torch.bfloat16)
        w3_bf16 = (
            torch.randn((local_e, _INTER_DIM, _LATENT_DIM), generator=g) * s1
        ).to(device=dev, dtype=torch.bfloat16)
        w2_bf16 = (
            torch.randn((local_e, _LATENT_DIM, _INTER_DIM), generator=g) * s2
        ).to(device=dev, dtype=torch.bfloat16)
        w1_q, w1_s = _quantize_block_ue8m0_fp8(w1_bf16)
        w3_q, w3_s = _quantize_block_ue8m0_fp8(w3_bf16)
        w2_q, w2_s = _quantize_block_ue8m0_fp8(w2_bf16)
        w13_q = torch.cat([w1_q, w3_q], dim=1).contiguous()
        w13_s_f32 = torch.cat([w1_s, w3_s], dim=1).contiguous()
        del w1_bf16, w3_bf16, w2_bf16

        args = Ernie55Args(
            dim=4096,
            moe_latent_size=_LATENT_DIM,
            moe_inter_dim=_INTER_DIM,
            n_routed_experts=_NUM_EXPERTS,
            n_activated_experts=_TOPK,
            n_shared_experts=0,
            norm_topk_prob=True,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            ep_size=_EP_SIZE,
            ep_rank=rank,
        )
        layer_weights = {
            W.ernie_router_w: torch.zeros(
                (_NUM_EXPERTS, 4096), device=dev, dtype=torch.bfloat16
            ),
            W.ernie_router_w1: torch.zeros(
                (_NUM_EXPERTS, 4096), device=dev, dtype=torch.bfloat16
            ),
            W.ernie_router_bias: torch.zeros(
                (_NUM_EXPERTS,), device=dev, dtype=torch.float32
            ),
            W.ernie_router_rho: torch.zeros(
                (_NUM_EXPERTS,), device=dev, dtype=torch.float32
            ),
            W.ernie_routed_w1_w: w1_q,
            W.ernie_routed_w1_s: w1_s,
            W.ernie_routed_w3_w: w3_q,
            W.ernie_routed_w3_s: w3_s,
            W.ernie_routed_w2_w: w2_q,
            W.ernie_routed_w2_s: w2_s,
            W.ernie_moe_fc1_latent_w: torch.zeros(
                (_LATENT_DIM, 4096), device=dev, dtype=torch.float8_e4m3fn
            ),
            W.ernie_moe_fc1_latent_s: torch.ones(
                (_LATENT_DIM // 128, 4096 // 128), device=dev, dtype=torch.float32
            ),
            W.ernie_moe_fc2_latent_w: torch.zeros(
                (4096, _LATENT_DIM), device=dev, dtype=torch.float8_e4m3fn
            ),
            W.ernie_moe_fc2_latent_s: torch.ones(
                (4096 // 128, _LATENT_DIM // 128), device=dev, dtype=torch.float32
            ),
            W.ernie_moe_latent_norm: torch.ones(
                (_LATENT_DIM,), device=dev, dtype=torch.bfloat16
            ),
        }
        moe = ErnieFusedLatentMoe(
            args,
            layer_weights,
            ep_size=_EP_SIZE,
            ep_rank=rank,
            ep_group=group,
            consume_weights=True,
            use_mega_moe=True,
            mega_moe_max_tokens_per_rank=8192,
            mega_moe_prefill_rebalance=True,
        )
        assert (
            moe._mega_moe_enabled and moe._mega_moe_is_fp8
        ), f"Expected ErnieFusedLatentMoe FP8 MegaMoE enabled on SM100/103 rank={rank}"
        # ernie55_cp_ep_test already covers maybe_warmup_mega_moe_jit_once(); keep this
        # distributed parity test focused on scenario coverage + fast_math=(False, True).
        scenarios = [
            (
                "fp8_bal_16384x4_uni",
                [16384, 16384, 16384, 16384],
                "uniform",
                (False, True),
            ),
            ("fp8_bal_16384x4_skew", [16384, 16384, 16384, 16384], "skewed", (True,)),
            ("fp8_asym_65536_skew", [65536, 0, 0, 0], "skewed", (True,)),
            ("fp8_irreg_257_13_0_111", [257, 13, 0, 111], "uniform", (False, True)),
            ("fp8_asym_512_0_0_0", [512, 0, 0, 0], "uniform", (True,)),
            ("fp8_empty_0x4", [0, 0, 0, 0], "uniform", (False, True)),
        ]
        failures: List[str] = []
        _, prev_tmpdir = _activate_mega_moe_rank_nvcc_tmpdir(rank)
        try:
            for sname, counts, rmode, fm_modes in scenarios:
                z_bf, top_idx, probs = _make_routing(
                    counts[rank], rmode, 8000 + rank, dev
                )
                if sum(counts) == 0:
                    for fm in fm_modes:
                        moe.mega_moe_fast_math = fm
                        cand = moe._forward_routed_mega_moe(
                            z_bf, probs, top_idx, is_decode=False
                        )
                        assert cand.shape == (0, _LATENT_DIM)
                    continue
                oracle = _fp32_fp8_oracle_distributed(
                    z_bf,
                    top_idx,
                    probs,
                    w13_q,
                    w13_s_f32,
                    w2_q,
                    w2_s,
                    rank,
                    _EP_SIZE,
                    group,
                )
                ref_all = _gather_full(oracle, counts, group, dev)
                for fm in fm_modes:
                    moe.mega_moe_fast_math = fm
                    cand = moe._forward_routed_mega_moe(
                        z_bf, probs, top_idx, is_decode=False
                    )
                    got_all = _gather_full(cand, counts, group, dev)
                    if rank == 0:
                        diff = (got_all.float() - ref_all.float()).abs()
                        cos_ref = _cosine_sim(got_all, ref_all)
                        mean_abs = diff.mean().item()
                        max_abs = diff.max().item()
                        tag = f"{sname} fm={int(fm)}"
                        print(
                            f"[FP8-PARITY {tag}] cos_vs_fp32={cos_ref:.6f} "
                            f"mean_abs={mean_abs:.4e} max_abs={max_abs:.4e}",
                            flush=True,
                        )
                        if cos_ref < _COS_FLOOR:
                            failures.append(f"{tag} cos={cos_ref:.6f} < {_COS_FLOOR}")
                        if mean_abs > _MEAN_ABS_CEIL:
                            failures.append(
                                f"{tag} mean_abs={mean_abs:.4e} > {_MEAN_ABS_CEIL}"
                            )
                        if max_abs > _MAX_ABS_CEIL:
                            failures.append(
                                f"{tag} max_abs={max_abs:.4e} > {_MAX_ABS_CEIL}"
                            )
                    del cand, got_all
                del z_bf, top_idx, probs, oracle, ref_all
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            _restore_tmpdir(prev_tmpdir)
            for b in list(_MEGA_FP8_BUF_CACHE.values()):
                b.destroy()
            _MEGA_FP8_BUF_CACHE.clear()
            del moe
            gc.collect()
            torch.cuda.empty_cache()

        if failures:
            raise AssertionError("FP8 MegaMoE parity failures: " + "; ".join(failures))
        dist.barrier(device_ids=[rank])
        destroy_distributed_environment()
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise


class Ernie55MegaMoePrefillParityTest(unittest.TestCase):
    def test_01_decode_topk_and_situ_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fused_rmsnorm_fp8_quant_1x128,
            fused_situ_glu_prob_fp8_quant_contiguous,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
            _run_sm10x_zero_offset_topk,
            _select_remote_topk,
        )

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        g = torch.Generator(device=dev).manual_seed(2026)
        topk = 2048
        nk = 65536
        ws = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, device=dev)

        for nq in (8, 64):
            for mode in (
                "randn",
                "bf16",
                "relu_sparse_1k",
                "small_pos_ties",
                "all_zero",
                "varlen_small",
            ):
                if mode == "all_zero":
                    sc = torch.zeros((nq, nk), dtype=torch.float32, device=dev)
                elif mode == "bf16":
                    sc = torch.randn(
                        (nq, nk), dtype=torch.bfloat16, device=dev, generator=g
                    ).float()
                elif mode == "relu_sparse_1k":
                    sc = torch.relu(
                        torch.randn(
                            (nq, nk), dtype=torch.float32, device=dev, generator=g
                        )
                        - 2.1
                    )
                elif mode == "small_pos_ties":
                    sc = (
                        torch.relu(
                            torch.randn(
                                (nq, nk), dtype=torch.float32, device=dev, generator=g
                            )
                        )
                        * 0.05
                    )
                else:
                    sc = torch.randn(
                        (nq, nk), dtype=torch.float32, device=dev, generator=g
                    )
                lens = torch.full((nq,), nk, dtype=torch.int32, device=dev)
                if mode == "varlen_small":
                    lens[0] = 1024
                    lens[1] = 2048
                zo = torch.zeros((nq,), dtype=torch.int32, device=dev)
                out = torch.empty((nq, topk), dtype=torch.int32, device=dev)
                _run_sm10x_zero_offset_topk(sc, lens, out, topk, nk, topk_workspace=ws)
                out_sel = _select_remote_topk(
                    sc, zo, lens, lens, topk, ks_is_zero=True, topk_workspace=ws
                )
                torch.cuda.synchronize(dev)
                for fn_name, cand_t in (("run_sm10x", out), ("select_remote", out_sel)):
                    for r in range(nq):
                        vl = int(lens[r].item())
                        got = cand_t[r]
                        if vl <= topk:
                            self.assertEqual(
                                got[:vl].tolist(),
                                list(range(vl)),
                                f"{fn_name} varlen head nq={nq} r={r}",
                            )
                            self.assertTrue(
                                (got[vl:] == -1).all().item(),
                                f"{fn_name} varlen tail nq={nq} r={r}",
                            )
                        else:
                            self.assertEqual(
                                int(torch.unique(got).numel()),
                                topk,
                                f"{fn_name} dup {mode}",
                            )
                            got_v = torch.sort(sc[r, :vl].index_select(0, got.long()))[
                                0
                            ]
                            ref_v = torch.sort(torch.topk(sc[r, :vl], topk).values)[0]
                            self.assertTrue(
                                torch.equal(got_v, ref_v),
                                f"{fn_name} mismatch {mode} nq={nq} r={r}",
                            )

        for m_p in (56, 64, 512):
            for n_p in (512, 2048):
                gx = torch.randn(
                    (m_p, 2 * n_p), dtype=torch.bfloat16, device=dev, generator=g
                )
                pr = torch.rand((m_p,), dtype=torch.float32, device=dev, generator=g)
                out_q, out_s = fused_situ_glu_prob_fp8_quant_contiguous(
                    gx, pr, beta=4.0, beta_lin=25.0, scale_ue8m0=True
                )
                gf = gx[:, :n_p].float()
                uf = gx[:, n_p:].float()
                ref_act = (
                    (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf))
                    * (25.0 * torch.tanh(uf / 25.0))
                    * pr[:, None]
                )
                s_u8 = (
                    out_s.t().contiguous().view(torch.uint8).reshape(n_p // 512, m_p, 4)
                )
                sc_f32 = (
                    s_u8.permute(1, 0, 2)
                    .contiguous()
                    .reshape(m_p, n_p // 128)
                    .to(torch.int32)
                    << 23
                ).view(torch.float32)
                deq = out_q.float().view(m_p, n_p // 128, 128) * sc_f32.unsqueeze(-1)
                cos_s = torch.nn.functional.cosine_similarity(
                    deq.reshape(-1), ref_act.reshape(-1), dim=0
                ).item()
                self.assertGreater(
                    cos_s,
                    0.999,
                    f"SiTU quant parity failed M={m_p} N={n_p}: cos={cos_s}",
                )

        for m_r in (56, 64):
            for d_r in (2048, 4096):
                xr = torch.randn(
                    (m_r, d_r), dtype=torch.bfloat16, device=dev, generator=g
                )
                wr = torch.randn((d_r,), dtype=torch.bfloat16, device=dev, generator=g)
                oq_r, os_r = fused_rmsnorm_fp8_quant_1x128(
                    xr, wr, norm_eps=1e-6, scale_ue8m0=True
                )
                xf = xr.float()
                inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ref_n = (xf * inv_rms * wr.float()).to(torch.bfloat16).float()
                s_u8 = (
                    os_r.t().contiguous().view(torch.uint8).reshape(d_r // 512, m_r, 4)
                )
                sc_f32 = (
                    s_u8.permute(1, 0, 2)
                    .contiguous()
                    .reshape(m_r, d_r // 128)
                    .to(torch.int32)
                    << 23
                ).view(torch.float32)
                deq_r = oq_r.float().view(m_r, d_r // 128, 128) * sc_f32.unsqueeze(-1)
                cos_r = torch.nn.functional.cosine_similarity(
                    deq_r.reshape(-1), ref_n.reshape(-1), dim=0
                ).item()
                self.assertGreater(
                    cos_r,
                    0.999,
                    f"RMSNorm FP8 parity failed M={m_r} D={d_r}: cos={cos_r}",
                )

        # Extra topk_v3 edge cases via d_indexer_attn._run_sm10x_zero_offset_topk
        neg_zero = (
            torch.tensor(0x80000000, dtype=torch.int64, device=dev)
            .to(torch.int32)
            .view(torch.float32)
        )
        qnan_pos = (
            torch.tensor(0x7FC00001, dtype=torch.int64, device=dev)
            .to(torch.int32)
            .view(torch.float32)
        )
        qnan_neg = (
            torch.tensor(0xFFC00001, dtype=torch.int64, device=dev)
            .to(torch.int32)
            .view(torch.float32)
        )
        for nq in (8, 64):
            for mode in ("signed_neg_zero_mix", "tiny_subnormal_pos_3k", "nan_inf_mix"):
                if mode == "signed_neg_zero_mix":
                    sc = torch.full((nq, nk), -1.0, dtype=torch.float32, device=dev)
                    for r in range(nq):
                        perm = torch.randperm(nk, device=dev, generator=g)
                        n_p0 = 2200 if (r % 2 == 0) else 900
                        sc[r, perm[:400]] = (
                            torch.rand((400,), device=dev, generator=g) + 0.1
                        )
                        sc[r, perm[400 : 400 + n_p0]] = 0.0
                        sc[r, perm[400 + n_p0 : 2900 + n_p0]] = neg_zero
                elif mode == "tiny_subnormal_pos_3k":
                    sc = torch.zeros((nq, nk), dtype=torch.float32, device=dev)
                    bits = torch.arange(1, 3001, dtype=torch.int32, device=dev).view(
                        torch.float32
                    )
                    for r in range(nq):
                        perm = torch.randperm(nk, device=dev, generator=g)
                        sc[r, perm[:3000]] = bits
                else:
                    sc = torch.relu(
                        torch.randn(
                            (nq, nk), dtype=torch.float32, device=dev, generator=g
                        )
                        - 2.3
                    )
                    sc[:, 7] = float("inf")
                    sc[:, 19] = float("-inf")
                    sc[:, 101] = qnan_pos
                    sc[:, 203] = qnan_neg
                lens = torch.full((nq,), nk, dtype=torch.int32, device=dev)
                out0 = torch.empty((nq, topk), dtype=torch.int32, device=dev)
                _run_sm10x_zero_offset_topk(sc, lens, out0, topk, nk, topk_workspace=ws)
                torch.cuda.synchronize(dev)
                for r in range(nq):
                    got = out0[r].long()
                    self.assertEqual(int(torch.unique(got).numel()), topk)
                    rb = sc[r].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    ab = rb & 0x7FFFFFFF
                    ok_key = torch.where(
                        ab > 0x7F800000,
                        torch.full_like(rb, 0xFFFFFFFF),
                        torch.where(
                            (rb & 0x80000000) != 0, (~rb) & 0xFFFFFFFF, rb | 0x80000000
                        ),
                    )
                    self.assertTrue(
                        torch.equal(
                            ok_key[got].sort().values,
                            ok_key.topk(topk, sorted=False).values.sort().values,
                        ),
                        f"d_indexer_attn topk mismatch {mode} nq={nq} r={r}",
                    )
                for _ in range(5):
                    out_r = torch.empty((nq, topk), dtype=torch.int32, device=dev)
                    _run_sm10x_zero_offset_topk(
                        sc, lens, out_r, topk, nk, topk_workspace=ws
                    )
                    torch.cuda.synchronize(dev)
                    self.assertTrue(
                        torch.equal(out0, out_r), f"nondeterministic {mode} nq={nq}"
                    )

    def test_4gpu_ep4_prefill_megamoe_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < _EP_SIZE:
            self.skipTest(
                f"Requires >= {_EP_SIZE} GPUs for ERNIE-5.5 EP4 prefill parity test"
            )
        port = _find_free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        spawn_ctx = mp.spawn(
            _parity_worker_main, args=(port, q), nprocs=_EP_SIZE, join=False
        )
        deadline = time.monotonic() + 1600.0
        try:
            while not spawn_ctx.join(timeout=1.0):
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out in 4-GPU ERNIE-5.5 prefill MegaMoE parity test"
                    )
        finally:
            for p in spawn_ctx.processes:
                if p.is_alive():
                    p.terminate()
        if not q.empty():
            _, rank, tb = q.get_nowait()
            self.fail(f"Worker rank {rank} failed:\n{tb}")

    def test_02_4gpu_ep4_prefill_fp8_megamoe_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < _EP_SIZE:
            self.skipTest(
                f"Requires >= {_EP_SIZE} GPUs for ERNIE-5.5 EP4 FP8 MegaMoE parity test"
            )
        if torch.cuda.get_device_capability(0)[0] != 10:
            self.skipTest(
                "Requires SM100/SM103 for fp8_fp8_mega_moe(activation='situ')"
            )
        port = _find_free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        spawn_ctx = mp.spawn(
            _fp8_parity_worker_main, args=(port, q), nprocs=_EP_SIZE, join=False
        )
        deadline = time.monotonic() + 1600.0
        try:
            while not spawn_ctx.join(timeout=1.0):
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out in 4-GPU ERNIE-5.5 FP8 prefill MegaMoE parity test"
                    )
        finally:
            for p in spawn_ctx.processes:
                if p.is_alive():
                    p.terminate()
        if not q.empty():
            _, rank, tb = q.get_nowait()
            self.fail(f"Worker rank {rank} failed:\n{tb}")


if __name__ == "__main__":
    unittest.main()
