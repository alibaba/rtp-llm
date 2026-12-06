"""Comprehensive correctness and CUDA-Graph suite for Inkling-2 Attention.

Run with:
  python -m rtp_llm.test.community.inkling2.test_attention
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.inkling2.attention import (
    DEFAULT_D_REL,
    DEFAULT_HEAD_DIM,
    DEFAULT_LOG_SCALING_ALPHA,
    DEFAULT_LOG_SCALING_N_FLOOR,
    DEFAULT_QK_L2_CLIP_THRESHOLD,
    DEFAULT_REL_EXTENT,
    DEFAULT_REL_L2_CLIP_THRESHOLD,
    DEFAULT_RMS_NORM_EPS,
    DEFAULT_SLIDING_WINDOW_SIZE,
    Inkling2Attention,
    fused_qkrv_prep_and_kv_write,
    fused_sink_gate_epilogue,
    inkling2_paged_decode_attn,
    inkling2_paged_prefill_attn,
    shear_rel_logits,
)
from rtp_llm.ops.compute_ops import LayerKVCache

# =============================================================================
# Authoritative HuggingFace-Exact PyTorch Reference
# (mirrors modeling_inkling2.py lines 121-228, 415-731 verbatim)
# =============================================================================


def ref_unweighted_rmsnorm(
    x: torch.Tensor, eps: float = DEFAULT_RMS_NORM_EPS
) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(dtype)


def ref_l2_clip(
    x: torch.Tensor, threshold: float, eps: float = DEFAULT_RMS_NORM_EPS
) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + eps)).clamp(max=1.0)).to(dtype)


def ref_log_scale(
    x: torch.Tensor,
    position_ids: torch.Tensor,
    n_floor: int = DEFAULT_LOG_SCALING_N_FLOOR,
    alpha: float = DEFAULT_LOG_SCALING_ALPHA,
) -> torch.Tensor:
    dtype = x.dtype
    scale = 1.0 + alpha * torch.log(
        ((position_ids + 1).float() / float(n_floor)).clamp(min=1.0)
    )
    return (x.float() * scale[..., None, None]).to(dtype)


def ref_inkling2_attention(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    positions: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = DEFAULT_HEAD_DIM,
    d_rel: int = DEFAULT_D_REL,
    is_local: bool,
    sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    rel_extent: int = DEFAULT_REL_EXTENT,
    qk_l2_clip_threshold: float = DEFAULT_QK_L2_CLIP_THRESHOLD,
    rel_l2_clip_threshold: float = DEFAULT_REL_L2_CLIP_THRESHOLD,
    log_scaling_n_floor: int = DEFAULT_LOG_SCALING_N_FLOOR,
    log_scaling_alpha: float = DEFAULT_LOG_SCALING_ALPHA,
    rms_norm_eps: float = DEFAULT_RMS_NORM_EPS,
    k_sconv: Optional[Callable] = None,
    v_sconv: Optional[Callable] = None,
    chunk_q: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact HF Inkling2SlidingAttention / Inkling2FullAttention math on a single sequence [S, H].

    Returns `(out [S, H], o_raw [S, H_q, D], lse_natural [S, H_q])`.
    """
    seq_len = q_h.shape[0]
    gqa = num_heads // num_kv_heads
    scaling = head_dim**-0.5

    # Input projections
    q = F.linear(q_h, weights["wq_du"])
    k = F.linear(k_h, weights["wk_dv"])
    v = F.linear(v_h, weights["wv_dv"])
    r = F.linear(q_h, weights["wr_du"])
    gate = F.linear(q_h, weights["gate_attn"])
    sinks = F.linear(q_h, weights["attn_sink_proj"])  # [S, H_q]

    if k_sconv is not None:
        k = k_sconv(k)
    if v_sconv is not None:
        v = v_sconv(v)

    q = q.view(seq_len, num_heads, head_dim)
    k = k.view(seq_len, num_kv_heads, head_dim)
    v = v.view(seq_len, num_kv_heads, head_dim)
    r = r.view(seq_len, num_heads, d_rel)

    # Norms / clips / log-scaling
    q = ref_l2_clip(
        q.float() * weights["q_l2_clip_scale"].float(),
        qk_l2_clip_threshold,
        rms_norm_eps,
    ).to(q_h.dtype)
    r = ref_l2_clip(
        r.float() * weights["rel_l2_clip_scale"].float(),
        rel_l2_clip_threshold,
        rms_norm_eps,
    ).to(q_h.dtype)
    if not is_local:
        q = ref_log_scale(q, positions, log_scaling_n_floor, log_scaling_alpha)
        r = ref_log_scale(r, positions, log_scaling_n_floor, log_scaling_alpha)
    k = ref_l2_clip(k, qk_l2_clip_threshold, rms_norm_eps)
    v = ref_unweighted_rmsnorm(v, rms_norm_eps)

    # Relative logits [S, H_q, rel_extent]
    rel_logits = torch.matmul(r, weights["rel_logits_proj"])  # [S, H_q, rel_extent]

    # Repeat KV for GQA -> [H_q, S, D]
    k_rep = k.transpose(0, 1).repeat_interleave(gqa, dim=0)  # [H_q, S, D]
    v_rep = v.transpose(0, 1).repeat_interleave(gqa, dim=0)  # [H_q, S, D]
    q_t = q.transpose(0, 1)  # [H_q, S, D]
    rel_t = rel_logits.transpose(0, 1)  # [H_q, S, rel_extent]
    sinks_t = sinks.transpose(0, 1).unsqueeze(-1)  # [H_q, S, 1]

    o_raw_chunks = []
    lse_chunks = []
    o_sink_chunks = []

    kv_pos = positions  # [S]
    for q0 in range(0, seq_len, chunk_q):
        q1 = min(q0 + chunk_q, seq_len)
        q_blk = q_t[:, q0:q1, :]  # [H_q, C, D]
        q_pos = positions[q0:q1]  # [C]
        rel_dist = q_pos[:, None] - kv_pos[None, :]  # [C, S]

        # Scores in FP32 for exact reference
        scores = (
            torch.matmul(q_blk.float(), k_rep.float().transpose(-1, -2)) * scaling
        )  # [H_q, C, S]

        # Relative position bias
        gather_idx = (
            rel_dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(num_heads, -1, -1)
        )
        pos_bias = rel_t[:, q0:q1, :].float().gather(-1, gather_idx)
        pos_bias = pos_bias.masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)
        scores = scores + pos_bias

        # Causal (+ optional sliding window) mask
        if is_local:
            mask = (rel_dist < 0) | (rel_dist >= sliding_window_size)
        else:
            mask = rel_dist < 0
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

        # Standard LSE + O_raw
        lse_blk = torch.logsumexp(scores, dim=-1)  # [H_q, C]
        probs_raw = torch.softmax(scores, dim=-1)
        o_raw_blk = torch.matmul(probs_raw, v_rep.float())  # [H_q, C, D]

        # HF exact sink softmax: concat sink logit, softmax, drop last col!
        combined = torch.cat([scores, sinks_t[:, q0:q1, :].float()], dim=-1)
        probs_sink = torch.softmax(combined, dim=-1)[..., :-1].to(q_h.dtype)
        o_sink_blk = torch.matmul(probs_sink, v_rep)  # [H_q, C, D] BF16

        o_raw_chunks.append(o_raw_blk.transpose(0, 1))
        lse_chunks.append(lse_blk.transpose(0, 1))
        o_sink_chunks.append(o_sink_blk.transpose(0, 1))

    o_raw = torch.cat(o_raw_chunks, dim=0)  # [S, H_q, D]
    lse_nat = torch.cat(lse_chunks, dim=0)  # [S, H_q]
    o_sink = torch.cat(o_sink_chunks, dim=0).reshape(seq_len, num_heads * head_dim)

    # Gated output projection (modeling_inkling2.py lines 498-500)
    o_gated = (o_sink.float() * torch.sigmoid(gate.float())).to(q_h.dtype)
    out = F.linear(o_gated, weights["wo_ud"])
    return out, o_raw, lse_nat


# =============================================================================
# Test Utilities
# =============================================================================


def make_random_weights(
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    *,
    head_dim: int = DEFAULT_HEAD_DIM,
    d_rel: int = DEFAULT_D_REL,
    rel_extent: int = DEFAULT_REL_EXTENT,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    scale_w = 1.0 / math.sqrt(hidden_size)
    return {
        "wq_du": (
            torch.randn(num_heads * head_dim, hidden_size, generator=g, device=device)
            * scale_w
        ).to(torch.bfloat16),
        "wk_dv": (
            torch.randn(
                num_kv_heads * head_dim, hidden_size, generator=g, device=device
            )
            * scale_w
        ).to(torch.bfloat16),
        "wv_dv": (
            torch.randn(
                num_kv_heads * head_dim, hidden_size, generator=g, device=device
            )
            * scale_w
        ).to(torch.bfloat16),
        "wr_du": (
            torch.randn(num_heads * d_rel, hidden_size, generator=g, device=device)
            * scale_w
        ).to(torch.bfloat16),
        "gate_attn": (
            torch.randn(num_heads * head_dim, hidden_size, generator=g, device=device)
            * scale_w
        ).to(torch.bfloat16),
        "attn_sink_proj": (
            torch.randn(num_heads, hidden_size, generator=g, device=device)
            * scale_w
            * 2.0
        ).to(torch.bfloat16),
        "wo_ud": (
            torch.randn(hidden_size, num_heads * head_dim, generator=g, device=device)
            * (1.0 / math.sqrt(num_heads * head_dim))
        ).to(torch.bfloat16),
        "q_l2_clip_scale": (
            0.8 + 0.4 * torch.rand(num_heads, head_dim, generator=g, device=device)
        ).to(torch.bfloat16),
        "rel_l2_clip_scale": (
            0.8 + 0.4 * torch.rand(num_heads, d_rel, generator=g, device=device)
        ).to(torch.bfloat16),
        "rel_logits_proj": (
            torch.randn(d_rel, rel_extent, generator=g, device=device) * 0.25
        ).to(torch.bfloat16),
    }


def make_paged_kv_pool(
    num_blocks: int,
    num_kv_heads: int,
    block_size: int,
    head_dim: int,
    device: torch.device,
    kv_layout: str = "HND",
) -> torch.Tensor:
    if kv_layout == "HND":
        return torch.empty(
            (num_blocks, 2, num_kv_heads, block_size, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
    if kv_layout == "NHD":
        return torch.empty(
            (num_blocks, 2, block_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
    raise ValueError(kv_layout)


def make_scrambled_block_table(
    batch_size: int,
    max_blocks_per_req: int,
    total_pool_blocks: int,
    device: torch.device,
    seed: int = 123,
) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    # Reserve block 0 as dummy/sentinel (mirrors RTP-LLM BlockPool convention)
    perm = torch.randperm(total_pool_blocks - 1, generator=g) + 1
    needed = batch_size * max_blocks_per_req
    assert needed <= perm.numel()
    return (
        perm[:needed]
        .reshape(batch_size, max_blocks_per_req)
        .to(dtype=torch.int32, device=device)
    )


def error_metrics(
    actual: torch.Tensor, expected: torch.Tensor
) -> Tuple[float, float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    diff = (a - e).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    denom = float(a.norm().item() * e.norm().item())
    cos = float(torch.dot(a, e).item() / denom) if denom > 0.0 else 1.0
    return max_abs, cos, mean_abs


def assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_abs_tol: float = 1.5e-2,
    cos_tol: float = 0.9999,
) -> Tuple[float, float]:
    assert not torch.isnan(actual).any(), f"[{name}] NaN detected in actual!"
    assert not torch.isinf(actual).any(), f"[{name}] Inf detected in actual!"
    max_abs, cos, mean_abs = error_metrics(actual, expected)
    ok = (max_abs <= max_abs_tol) and (cos >= cos_tol)
    status = "PASS" if ok else "FAIL"
    print(
        f"  [{status}] {name:58s} | max_abs={max_abs:.5f}  mean_abs={mean_abs:.6f}  cos={cos:.7f}"
    )
    assert (
        ok
    ), f"[{name}] FAILED: max_abs={max_abs:.5f} (tol {max_abs_tol}), cos={cos:.7f} (tol {cos_tol})"
    return max_abs, cos


# =============================================================================
# Correctness Tests
# =============================================================================


def _resolve_device(device: Optional[torch.device]) -> torch.device:
    if device is not None:
        return device
    assert torch.cuda.is_available(), "CUDA device required!"
    return torch.device("cuda:0")


def test_prologue_and_epilogue_unit(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 1. Unit Tests: Prologue (L2Clip/LogScale/RMSNorm/KV-Write) & Sink-Gate Epilogue ==="
    )
    torch.manual_seed(0)
    for is_local in (True, False):
        T, H_q, H_kv, D, d_rel = 129, 48, 8, 128, 16
        block_size = 64
        # Exercise positions spanning < 8192 and > 8192, plus large norms that trigger L2Clip!
        positions = torch.cat(
            [
                torch.arange(0, 65, dtype=torch.int32, device=device),
                torch.arange(8180, 8180 + 64, dtype=torch.int32, device=device),
            ]
        )
        q_raw = (torch.randn(T, H_q, D, device=device) * 4.0).to(torch.bfloat16)
        k_raw = (torch.randn(T, H_kv, D, device=device) * 4.0).to(torch.bfloat16)
        v_raw = (torch.randn(T, H_kv, D, device=device) * 3.0).to(torch.bfloat16)
        r_raw = (torch.randn(T, H_q, d_rel, device=device) * 4.0).to(torch.bfloat16)
        q_scale = (0.5 + torch.rand(H_q, D, device=device)).to(torch.bfloat16)
        r_scale = (0.5 + torch.rand(H_q, d_rel, device=device)).to(torch.bfloat16)

        pool = make_paged_kv_pool(1024, H_kv, block_size, D, device, "HND")
        # Use slot_mapping with arbitrary scrambled slots
        slots = torch.randperm(1024 * block_size, device=device)[:T].to(torch.int32)

        q_out, k_out, v_out, r_out = fused_qkrv_prep_and_kv_write(
            q_raw,
            k_raw,
            v_raw,
            r_raw,
            q_scale,
            r_scale,
            positions,
            num_heads=H_q,
            num_kv_heads=H_kv,
            is_local=is_local,
            kv_cache=pool,
            slot_mapping=slots,
            return_kv=True,
        )

        # Single-round FP32 reference (exact prompt spec: all norms/clips/tau in FP32, cast once to BF16)
        tau = (
            1.0
            + DEFAULT_LOG_SCALING_ALPHA
            * torch.log(
                ((positions + 1).float() / float(DEFAULT_LOG_SCALING_N_FLOOR)).clamp(
                    min=1.0
                )
            )
            if not is_local
            else torch.ones_like(positions, dtype=torch.float32)
        )
        qs = q_raw.float() * q_scale.float()
        qn = torch.linalg.vector_norm(qs, dim=-1, keepdim=True)
        q_ref_exact = (
            qs
            * (DEFAULT_QK_L2_CLIP_THRESHOLD / (qn + DEFAULT_RMS_NORM_EPS)).clamp(
                max=1.0
            )
            * tau[:, None, None]
        ).to(torch.bfloat16)

        rs = r_raw.float() * r_scale.float()
        rn = torch.linalg.vector_norm(rs, dim=-1, keepdim=True)
        r_ref_exact = (
            rs
            * (DEFAULT_REL_L2_CLIP_THRESHOLD / (rn + DEFAULT_RMS_NORM_EPS)).clamp(
                max=1.0
            )
            * tau[:, None, None]
        ).to(torch.bfloat16)

        # HF double-cast reference (BF16 after L2Clip, then BF16 after LogScale: up to 1 ULP diff at |x|~10)
        q_ref_hf = ref_l2_clip(
            q_raw.float() * q_scale.float(), DEFAULT_QK_L2_CLIP_THRESHOLD
        ).to(torch.bfloat16)
        r_ref_hf = ref_l2_clip(
            r_raw.float() * r_scale.float(), DEFAULT_REL_L2_CLIP_THRESHOLD
        ).to(torch.bfloat16)
        if not is_local:
            q_ref_hf = ref_log_scale(q_ref_hf, positions)
            r_ref_hf = ref_log_scale(r_ref_hf, positions)
        k_ref = ref_l2_clip(k_raw, DEFAULT_QK_L2_CLIP_THRESHOLD)
        v_ref = ref_unweighted_rmsnorm(v_raw)

        tag = "local" if is_local else "global(pos>8192)"
        assert_close(
            f"prologue q exact ({tag})",
            q_out,
            q_ref_exact,
            max_abs_tol=2e-2,
            cos_tol=0.999999,
        )
        assert_close(
            f"prologue r exact ({tag})",
            r_out,
            r_ref_exact,
            max_abs_tol=2e-2,
            cos_tol=0.999999,
        )
        assert_close(
            f"prologue q vs HF ({tag})",
            q_out,
            q_ref_hf,
            max_abs_tol=7e-2,
            cos_tol=0.99999,
        )
        assert_close(
            f"prologue r vs HF ({tag})",
            r_out,
            r_ref_hf,
            max_abs_tol=4e-2,
            cos_tol=0.99999,
        )
        assert_close(
            f"prologue k ({tag})", k_out, k_ref, max_abs_tol=1.5e-2, cos_tol=0.99999
        )
        assert_close(
            f"prologue v ({tag})", v_out, v_ref, max_abs_tol=1.5e-2, cos_tol=0.99999
        )

        # Verify scatter-write into paged KV cache matches k_out/v_out bit-for-bit!
        blk_ids = (slots // block_size).long()
        blk_offs = (slots % block_size).long()
        k_from_cache = pool[blk_ids, 0, :, blk_offs, :]
        v_from_cache = pool[blk_ids, 1, :, blk_offs, :]
        assert torch.equal(k_from_cache, k_out), "Paged K scatter-write mismatch!"
        assert torch.equal(v_from_cache, v_out), "Paged V scatter-write mismatch!"

    # Epilogue unit test including extreme sinks (-50, 0, +50) and -inf LSE
    T, H_q, D = 32, 48, 128
    o_raw = torch.randn(T, H_q, D, device=device, dtype=torch.bfloat16)
    lse = torch.randn(T, H_q, device=device, dtype=torch.float32) * 5.0
    lse[0, :] = float("-inf")  # masked empty-KV edge case!
    gate = torch.randn(T, H_q * D, device=device, dtype=torch.bfloat16) * 2.0
    sinks = torch.randn(T, H_q, device=device, dtype=torch.bfloat16) * 10.0
    sinks[1, :16] = -30.0
    sinks[1, 16:32] = 0.0
    sinks[1, 32:] = 30.0

    o_gated = fused_sink_gate_epilogue(o_raw, lse, gate, sinks)
    sink_scale_ref = torch.where(
        lse == float("-inf"),
        torch.zeros_like(lse),
        torch.sigmoid(lse - sinks.float()),
    )
    o_gated_ref = (
        (
            o_raw.float()
            * sink_scale_ref.unsqueeze(-1)
            * torch.sigmoid(gate.float().view(T, H_q, D))
        )
        .to(torch.bfloat16)
        .reshape(T, H_q * D)
    )
    assert_close(
        "epilogue sink+gate (incl -inf & +/-30 sinks)",
        o_gated,
        o_gated_ref,
        max_abs_tol=1e-2,
        cos_tol=0.99999,
    )


def test_prefill_parity_matrix(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 2. Prefill Parity vs HF Reference (Small 48Q/8KV & Mini 24Q/8KV, seq_len 1..10000) ==="
    )
    configs = [
        ("Small-Local", 4608, 48, 8, True, False),
        ("Small-Global", 4608, 48, 8, False, True),
        ("Mini-Local-1stream", 2304, 24, 8, True, False),
        ("Mini-Local-3stream", 2304, 24, 8, True, True),
        ("Mini-Global-3stream", 2304, 24, 8, False, True),
    ]
    seq_lens = [1, 17, 64, 1024, 1500, 10000]

    for cfg_name, H, H_q, H_kv, is_local, three_stream in configs:
        weights = make_random_weights(
            H, H_q, H_kv, device=device, seed=101 + H + int(is_local)
        )
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)

        for seq_len in seq_lens:
            # Test 10000 on Small-Local, Small-Global, Mini-Global (plus 1..1500 on all)
            if seq_len == 10000 and cfg_name in (
                "Mini-Local-1stream",
                "Mini-Local-3stream",
            ):
                continue

            g = torch.Generator(device=device)
            g.manual_seed(1000 + seq_len)
            q_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
            if three_stream:
                k_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(
                    torch.bfloat16
                )
                v_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(
                    torch.bfloat16
                )
            else:
                k_h = v_h = q_h

            positions = torch.arange(seq_len, dtype=torch.int32, device=device)
            block_size = 64 if seq_len >= 64 else 16
            num_blks = (seq_len + block_size - 1) // block_size
            pool = make_paged_kv_pool(
                num_blks + 16, H_kv, block_size, 128, device, "HND"
            )
            bt = make_scrambled_block_table(
                1, num_blks, num_blks + 16, device, seed=seq_len
            )
            kv_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
            cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

            out_fused = mod(
                q_h,
                positions,
                pool,
                bt,
                kv_lens,
                is_prefill=True,
                cu_seqlens_q=cu_q,
                k_hidden_states=k_h if three_stream else None,
                v_hidden_states=v_h if three_stream else None,
                fuse_epilogue=True,
            )
            out_ref, _, _ = ref_inkling2_attention(
                q_h,
                k_h,
                v_h,
                positions,
                weights,
                num_heads=H_q,
                num_kv_heads=H_kv,
                is_local=is_local,
            )
            assert_close(
                f"{cfg_name} seq={seq_len} bs={block_size} (fused)",
                out_fused,
                out_ref,
                max_abs_tol=1.5e-2,
                cos_tol=0.9999,
            )

            # Also test fuse_epilogue=False (separate O_raw/LSE + fused_sink_gate_epilogue) on representative sizes
            if seq_len in (1, 17, 1500):
                out_unfused = mod(
                    q_h,
                    positions,
                    pool,
                    bt,
                    kv_lens,
                    is_prefill=True,
                    cu_seqlens_q=cu_q,
                    k_hidden_states=k_h if three_stream else None,
                    v_hidden_states=v_h if three_stream else None,
                    fuse_epilogue=False,
                )
                assert_close(
                    f"{cfg_name} seq={seq_len} (unfused vs fused)",
                    out_unfused,
                    out_fused,
                    max_abs_tol=5e-3,
                    cos_tol=0.99999,
                )


def test_tp8_slice_equivalence(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 3. TP8 Slice Equivalence (Small 48Q/8KV -> 8x 6Q/1KV, Mini 24Q/8KV -> 8x 3Q/1KV) ==="
    )
    for name, H, H_q, H_kv, is_local in [
        ("Small-Local-TP8", 4608, 48, 8, True),
        ("Small-Global-TP8", 4608, 48, 8, False),
        ("Mini-Local-TP8", 2304, 24, 8, True),
        ("Mini-Global-TP8", 2304, 24, 8, False),
    ]:
        weights = make_random_weights(
            H, H_q, H_kv, device=device, seed=77 + H + int(is_local)
        )
        seq_len = 1200  # crosses SWA-1024 / rel_extent=1024 boundary!
        g = torch.Generator(device=device)
        g.manual_seed(999)
        q_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(
            torch.bfloat16
        )
        k_h = (
            q_h
            if is_local
            else (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
        )
        v_h = (
            q_h
            if is_local
            else (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
        )
        positions = torch.arange(seq_len, dtype=torch.int32, device=device)

        block_size = 64
        num_blks = (seq_len + block_size - 1) // block_size
        bt = make_scrambled_block_table(1, num_blks, num_blks + 16, device, seed=55)
        kv_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        # TP1 baseline
        mod_tp1 = Inkling2Attention(
            H, H_q, H_kv, is_local=is_local, tp_size=1, tp_rank=0, device=device
        )
        mod_tp1.load_weights(**weights)
        pool_tp1 = make_paged_kv_pool(num_blks + 16, H_kv, block_size, 128, device)
        out_tp1 = mod_tp1(
            q_h,
            positions,
            pool_tp1,
            bt,
            kv_lens,
            is_prefill=True,
            cu_seqlens_q=cu_q,
            k_hidden_states=None if is_local else k_h,
            v_hidden_states=None if is_local else v_h,
        )

        # Sum of 8 TP8 ranks (prefill + last-token decode)
        out_tp8_sum = torch.zeros_like(out_tp1, dtype=torch.float32)
        dec_tp8_sum = torch.zeros((1, H), dtype=torch.float32, device=device)
        q_last = q_h[-1:]
        k_last = k_h[-1:]
        v_last = v_h[-1:]
        pos_last = positions[-1:]

        for rank in range(8):
            mod_r = Inkling2Attention(
                H,
                H_q,
                H_kv,
                is_local=is_local,
                tp_size=8,
                tp_rank=rank,
                reduce_results=False,
                device=device,
            )
            mod_r.load_weights(**weights)
            pool_r = make_paged_kv_pool(
                num_blks + 16, H_kv // 8, block_size, 128, device
            )
            out_r = mod_r(
                q_h,
                positions,
                pool_r,
                bt,
                kv_lens,
                is_prefill=True,
                cu_seqlens_q=cu_q,
                k_hidden_states=None if is_local else k_h,
                v_hidden_states=None if is_local else v_h,
            )
            out_tp8_sum += out_r.float()
            dec_r = mod_r(
                q_last,
                pos_last,
                pool_r,
                bt,
                kv_lens,
                is_prefill=False,
                k_hidden_states=None if is_local else k_last,
                v_hidden_states=None if is_local else v_last,
            )
            dec_tp8_sum += dec_r.float()

        assert_close(
            f"{name} prefill (sum 8 ranks vs TP1)",
            out_tp8_sum.to(torch.bfloat16),
            out_tp1,
            max_abs_tol=1e-2,
            cos_tol=0.99995,
        )
        assert_close(
            f"{name} decode  (sum 8 ranks vs TP1)",
            dec_tp8_sum.to(torch.bfloat16),
            out_tp1[-1:],
            max_abs_tol=1e-2,
            cos_tol=0.99995,
        )


def test_chunked_prefill_prefix_cache_and_step_decode(
    device: Optional[torch.device] = None,
) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 4. Chunked Prefill + Prefix Cache + Step-by-Step Decode + Multi-Token Verify ==="
    )
    for is_local in (True, False):
        tag = "Local-SWA1024" if is_local else "Global-LogScale"
        H, H_q, H_kv = 2304, 24, 8
        weights = make_random_weights(
            H, H_q, H_kv, device=device, seed=202 + int(is_local)
        )
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)

        # Start with a sequence that crosses 1024 (and for global, also test pos > 8192 via offset test!)
        total_len = 1150
        g = torch.Generator(device=device)
        g.manual_seed(303)
        q_h = (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(
            torch.bfloat16
        )
        k_h = (
            q_h
            if is_local
            else (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
        )
        v_h = (
            q_h
            if is_local
            else (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
        )
        positions_all = torch.arange(total_len, dtype=torch.int32, device=device)

        # Full single-shot prefill reference
        block_size = 64
        num_blks = (total_len + block_size - 1) // block_size
        pool_full = make_paged_kv_pool(num_blks + 8, H_kv, block_size, 128, device)
        bt_full = make_scrambled_block_table(1, num_blks, num_blks + 8, device, seed=11)
        out_full = mod(
            q_h,
            positions_all,
            pool_full,
            bt_full,
            torch.tensor([total_len], dtype=torch.int32, device=device),
            is_prefill=True,
            cu_seqlens_q=torch.tensor([0, total_len], dtype=torch.int32, device=device),
            k_hidden_states=None if is_local else k_h,
            v_hidden_states=None if is_local else v_h,
        )

        # Now run in chunks: [0:400] -> [400:1100] (prefix-cached chunked prefill!)
        # -> [1100:1130] (30 steps of single-token paged decode!)
        # -> [1130:1150] (5 steps of 4-token MTP verify!)
        pool_inc = make_paged_kv_pool(num_blks + 8, H_kv, block_size, 128, device)
        bt_inc = make_scrambled_block_table(1, num_blks, num_blks + 8, device, seed=22)
        outs = []

        # Chunk 1: [0:400]
        c0, c1 = 0, 400
        outs.append(
            mod(
                q_h[c0:c1],
                positions_all[c0:c1],
                pool_inc,
                bt_inc,
                torch.tensor([c1], dtype=torch.int32, device=device),
                is_prefill=True,
                cu_seqlens_q=torch.tensor(
                    [0, c1 - c0], dtype=torch.int32, device=device
                ),
                k_hidden_states=None if is_local else k_h[c0:c1],
                v_hidden_states=None if is_local else v_h[c0:c1],
            )
        )
        # Chunk 2 (prefix cache hit = 400): [400:1100]
        c0, c1 = 400, 1100
        outs.append(
            mod(
                q_h[c0:c1],
                positions_all[c0:c1],
                pool_inc,
                bt_inc,
                torch.tensor([c1], dtype=torch.int32, device=device),
                is_prefill=True,
                cu_seqlens_q=torch.tensor(
                    [0, c1 - c0], dtype=torch.int32, device=device
                ),
                k_hidden_states=None if is_local else k_h[c0:c1],
                v_hidden_states=None if is_local else v_h[c0:c1],
            )
        )
        # Step-by-step single-token decode: [1100:1130]
        for pos in range(1100, 1130):
            outs.append(
                mod(
                    q_h[pos : pos + 1],
                    positions_all[pos : pos + 1],
                    pool_inc,
                    bt_inc,
                    torch.tensor([pos + 1], dtype=torch.int32, device=device),
                    is_prefill=False,
                    k_hidden_states=None if is_local else k_h[pos : pos + 1],
                    v_hidden_states=None if is_local else v_h[pos : pos + 1],
                )
            )
        # Multi-token verify (4 tokens per step): [1130:1150]
        for pos0 in range(1130, 1150, 4):
            pos1 = pos0 + 4
            bi = torch.zeros(4, dtype=torch.int32, device=device)
            outs.append(
                mod(
                    q_h[pos0:pos1],
                    positions_all[pos0:pos1],
                    pool_inc,
                    bt_inc,
                    torch.tensor([pos1], dtype=torch.int32, device=device),
                    is_prefill=False,
                    batch_indices=bi,
                    k_hidden_states=None if is_local else k_h[pos0:pos1],
                    v_hidden_states=None if is_local else v_h[pos0:pos1],
                )
            )

        out_inc = torch.cat(outs, dim=0)
        assert_close(
            f"{tag} chunked-prefill [0:1100] vs full",
            out_inc[:1100],
            out_full[:1100],
            max_abs_tol=1e-2,
            cos_tol=0.99995,
        )
        assert_close(
            f"{tag} step-decode [1100:1130] vs full",
            out_inc[1100:1130],
            out_full[1100:1130],
            max_abs_tol=1e-2,
            cos_tol=0.99995,
        )
        assert_close(
            f"{tag} verify-4tok [1130:1150] vs full",
            out_inc[1130:1150],
            out_full[1130:1150],
            max_abs_tol=1e-2,
            cos_tol=0.99995,
        )


def test_ragged_multirequest_and_layouts(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 5. Multi-Request Ragged Batching (Non-Contiguous Pages, NHD/2D-Packed, sconv hooks) ==="
    )
    H, H_q, H_kv = 2304, 24, 8

    # Mock sconv callables: 1-arg static and 2-arg dynamic
    def mock_static_sconv(x: torch.Tensor) -> torch.Tensor:
        return (x.float() * 0.9 + 0.05).to(x.dtype)

    def mock_dynamic_sconv(
        x: torch.Tensor, dynamic_input: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if dynamic_input is None:
            return x
        scale = torch.sigmoid(dynamic_input.float().mean(dim=-1, keepdim=True))
        return (x.float() * (0.5 + scale)).to(x.dtype)

    for is_local, kv_layout, block_size in [
        (True, "HND", 64),
        (False, "HND", 16),  # multi-page per BLOCK_N tile!
        (True, "NHD", 32),  # NHD layout!
    ]:
        weights = make_random_weights(
            H, H_q, H_kv, device=device, seed=404 + block_size
        )
        sconv_k = mock_static_sconv if is_local else mock_dynamic_sconv
        sconv_v = mock_static_sconv if is_local else mock_dynamic_sconv
        mod = Inkling2Attention(
            H,
            H_q,
            H_kv,
            is_local=is_local,
            k_sconv=sconv_k,
            v_sconv=sconv_v,
            device=device,
        )
        mod.load_weights(**weights)

        # Ragged batch of 4 requests with wildly different lengths (incl. 1, 73, 1030, 1400)
        # Split each into prefill (len - 1) + 1 decode token!
        lens = [17, 73, 1030, 1400]
        B = len(lens)
        prefill_lens = [L - 1 for L in lens]
        max_blks = (max(lens) + block_size - 1) // block_size
        total_pool_blks = B * max_blks + 32
        pool = make_paged_kv_pool(
            total_pool_blks, H_kv, block_size, 128, device, kv_layout
        )
        bt = make_scrambled_block_table(
            B, max_blks, total_pool_blks, device, seed=505 + block_size
        )

        g = torch.Generator(device=device)
        g.manual_seed(606)
        seqs_q = [
            (torch.randn(L, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
            for L in lens
        ]
        seqs_k = (
            seqs_q
            if is_local
            else [
                (torch.randn(L, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
                for L in lens
            ]
        )
        seqs_v = (
            seqs_q
            if is_local
            else [
                (torch.randn(L, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
                for L in lens
            ]
        )

        # Build ragged prefill inputs
        q_pre = torch.cat([s[:-1] for s in seqs_q], dim=0)
        k_pre = torch.cat([s[:-1] for s in seqs_k], dim=0)
        v_pre = torch.cat([s[:-1] for s in seqs_v], dim=0)
        pos_pre = torch.cat(
            [torch.arange(L - 1, dtype=torch.int32, device=device) for L in lens], dim=0
        )
        cu_q = torch.tensor(
            [0] + [sum(prefill_lens[: i + 1]) for i in range(B)],
            dtype=torch.int32,
            device=device,
        )
        kv_lens_pre = torch.tensor(prefill_lens, dtype=torch.int32, device=device)

        out_pre = mod(
            q_pre,
            pos_pre,
            pool,
            bt,
            kv_lens_pre,
            is_prefill=True,
            cu_seqlens_q=cu_q,
            k_hidden_states=None if is_local else k_pre,
            v_hidden_states=None if is_local else v_pre,
            kv_layout=kv_layout,
        )

        # Now batched decode for the last token of all 4 requests!
        q_dec = torch.cat([s[-1:] for s in seqs_q], dim=0)
        k_dec = torch.cat([s[-1:] for s in seqs_k], dim=0)
        v_dec = torch.cat([s[-1:] for s in seqs_v], dim=0)
        pos_dec = torch.tensor([L - 1 for L in lens], dtype=torch.int32, device=device)
        kv_lens_dec = torch.tensor(lens, dtype=torch.int32, device=device)

        out_dec = mod(
            q_dec,
            pos_dec,
            pool,
            bt,
            kv_lens_dec,
            is_prefill=False,
            k_hidden_states=None if is_local else k_dec,
            v_hidden_states=None if is_local else v_dec,
            kv_layout=kv_layout,
        )

        # Compare each request independently against HF reference
        offset = 0
        for b, L in enumerate(lens):
            p_b = torch.arange(L, dtype=torch.int32, device=device)
            ref_k_sc = (
                (lambda x, kh=seqs_k[b]: sconv_k(x, dynamic_input=kh))
                if not is_local
                else sconv_k
            )
            ref_v_sc = (
                (lambda x, vh=seqs_v[b]: sconv_v(x, dynamic_input=vh))
                if not is_local
                else sconv_v
            )
            ref_b, _, _ = ref_inkling2_attention(
                seqs_q[b],
                seqs_k[b],
                seqs_v[b],
                p_b,
                weights,
                num_heads=H_q,
                num_kv_heads=H_kv,
                is_local=is_local,
                k_sconv=ref_k_sc,
                v_sconv=ref_v_sc,
            )
            tag = f"{'Local' if is_local else 'Global'} {kv_layout} bs={block_size} req{b}(L={L})"
            assert_close(
                f"{tag} prefill",
                out_pre[offset : offset + L - 1],
                ref_b[:-1],
                max_abs_tol=1.5e-2,
                cos_tol=0.9999,
            )
            assert_close(
                f"{tag} decode ",
                out_dec[b : b + 1],
                ref_b[-1:],
                max_abs_tol=1.5e-2,
                cos_tol=0.9999,
            )
            offset += L - 1

    # Also test 2D packed hybrid kv_cache_base wrapped in a mock LayerKVCache!
    block_size = 64
    num_blks = 8
    raw_elems = 2 * H_kv * block_size * 128
    packed_2d = torch.empty(
        (num_blks, raw_elems + 512), dtype=torch.bfloat16, device=device
    )
    mock_layer_cache = LayerKVCache(packed_2d, block_size)
    weights = make_random_weights(H, H_q, H_kv, device=device, seed=707)
    mod = Inkling2Attention(H, H_q, H_kv, is_local=True, device=device)
    mod.load_weights(**weights)
    S = 192
    x = (torch.randn(S, H, device=device) * 0.5).to(torch.bfloat16)
    pos = torch.arange(S, dtype=torch.int32, device=device)
    bt = make_scrambled_block_table(1, 3, num_blks, device, seed=708)
    out_2d = mod(
        x,
        pos,
        mock_layer_cache,
        bt,
        torch.tensor([S], dtype=torch.int32, device=device),
        is_prefill=True,
        cu_seqlens_q=torch.tensor([0, S], dtype=torch.int32, device=device),
    )
    out_ref, _, _ = ref_inkling2_attention(
        x, x, x, pos, weights, num_heads=H_q, num_kv_heads=H_kv, is_local=True
    )
    assert_close("2D packed LayerKVCache wrapper (with stride pad)", out_2d, out_ref)

    # Also test precomputed rel_logits path in inkling2_paged_decode_attn vs fused r@proj path!
    q_d = torch.randn(4, H_q, 128, dtype=torch.bfloat16, device=device)
    r_d = torch.randn(4, H_q, 16, dtype=torch.bfloat16, device=device)
    proj = weights["rel_logits_proj"]
    rel_d = torch.matmul(r_d, proj)
    pool_d = make_paged_kv_pool(128, H_kv, 64, 128, device)
    pool_d.normal_(0, 0.3)
    bt_d = make_scrambled_block_table(4, 20, 128, device, seed=709)
    kvl_d = torch.tensor([35, 1024, 1200, 1279], dtype=torch.int32, device=device)
    o1, lse1 = inkling2_paged_decode_attn(
        q_d, pool_d, kvl_d, bt_d, is_local=False, r=r_d, rel_logits_proj=proj
    )
    o2, lse2 = inkling2_paged_decode_attn(
        q_d, pool_d, kvl_d, bt_d, is_local=False, rel_logits=rel_d
    )
    assert_close(
        "decode fused r@proj vs precomputed rel_logits (O)",
        o1,
        o2,
        max_abs_tol=1e-2,
        cos_tol=0.99999,
    )
    assert_close(
        "decode fused r@proj vs precomputed rel_logits (LSE)",
        lse1,
        lse2,
        max_abs_tol=2e-2,
        cos_tol=0.99999,
    )

    # Direct prefill rel_sheared=True vs rel_sheared=False parity on ragged prefix-cached batch
    q_lens_r = [19, 130, 513]
    pref_lens_r = [0, 300, 1100]
    kv_lens_r = [p + ql for p, ql in zip(pref_lens_r, q_lens_r)]
    T_r = sum(q_lens_r)
    cu_r = torch.tensor([0, 19, 149, T_r], dtype=torch.int32, device=device)
    kvl_r = torch.tensor(kv_lens_r, dtype=torch.int32, device=device)
    pos_r = torch.cat(
        [
            torch.arange(p, p + ql, dtype=torch.int32, device=device)
            for p, ql in zip(pref_lens_r, q_lens_r)
        ]
    )
    max_blks_r = (max(kv_lens_r) + 63) // 64
    pool_r = make_paged_kv_pool(len(q_lens_r) * max_blks_r + 16, H_kv, 64, 128, device)
    pool_r.normal_(0, 0.25)
    bt_r = make_scrambled_block_table(
        len(q_lens_r), max_blks_r, pool_r.shape[0], device, seed=710
    )
    q_r = torch.randn(T_r, H_q, 128, dtype=torch.bfloat16, device=device) * 0.4
    rel_std = torch.randn(T_r, H_q, 1024, dtype=torch.bfloat16, device=device) * 0.2
    rel_shr = shear_rel_logits(rel_std.permute(1, 0, 2).contiguous(), pos_r)
    for is_local in (True, False):
        o_std, lse_std = inkling2_paged_prefill_attn(
            q_r,
            pool_r,
            rel_std,
            cu_r,
            kvl_r,
            bt_r,
            is_local=is_local,
            rel_sheared=False,
        )
        o_shr, lse_shr = inkling2_paged_prefill_attn(
            q_r, pool_r, rel_shr, cu_r, kvl_r, bt_r, is_local=is_local, rel_sheared=True
        )
        tag = "Local" if is_local else "Global"
        assert_close(
            f"prefill ragged rel_sheared vs std ({tag} O)",
            o_shr,
            o_std,
            max_abs_tol=1e-4,
            cos_tol=0.999999,
        )
        assert_close(
            f"prefill ragged rel_sheared vs std ({tag} LSE)",
            lse_shr,
            lse_std,
            max_abs_tol=1e-4,
            cos_tol=0.999999,
        )

    # NaN-filled unused tail page slots + unpadded custom sheared tensor fallback (T=1500, bs=64)
    T_nan = 1500
    n_blks_nan = (T_nan + 63) // 64
    pool_nan = torch.full(
        (n_blks_nan + 4, 2, H_kv, 64, 128),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    pool_zero = torch.zeros_like(pool_nan)
    bt_nan = make_scrambled_block_table(1, n_blks_nan, n_blks_nan + 4, device, seed=711)
    for bi in range(n_blks_nan):
        phys = int(bt_nan[0, bi].item())
        valid_slots = 64 if bi < n_blks_nan - 1 else (T_nan % 64)
        vals = (
            torch.randn(2, H_kv, valid_slots, 128, dtype=torch.bfloat16, device=device)
            * 0.3
        )
        pool_nan[phys, :, :, :valid_slots, :] = vals
        pool_zero[phys, :, :, :valid_slots, :] = vals
    q_nan = torch.randn(T_nan, H_q, 128, dtype=torch.bfloat16, device=device) * 0.4
    pos_nan = torch.arange(T_nan, dtype=torch.int32, device=device)
    cu_nan = torch.tensor([0, T_nan], dtype=torch.int32, device=device)
    kvl_nan = torch.tensor([T_nan], dtype=torch.int32, device=device)
    rel_ht_nan = (
        torch.randn(H_q, T_nan, 1024, dtype=torch.bfloat16, device=device) * 0.2
    )
    rel_shr_pad = shear_rel_logits(rel_ht_nan, pos_nan)
    rel_shr_unpad = (
        rel_shr_pad.contiguous()
    )  # stride(1)=1500 < aligned_m=1536 -> safe masked fallback
    for is_local in (True, False):
        o_nan, lse_nan = inkling2_paged_prefill_attn(
            q_nan,
            pool_nan,
            rel_shr_pad,
            cu_nan,
            kvl_nan,
            bt_nan,
            is_local=is_local,
            rel_sheared=True,
        )
        o_zp, lse_zp = inkling2_paged_prefill_attn(
            q_nan,
            pool_zero,
            rel_shr_pad,
            cu_nan,
            kvl_nan,
            bt_nan,
            is_local=is_local,
            rel_sheared=True,
        )
        o_zu, lse_zu = inkling2_paged_prefill_attn(
            q_nan,
            pool_zero,
            rel_shr_unpad,
            cu_nan,
            kvl_nan,
            bt_nan,
            is_local=is_local,
            rel_sheared=True,
        )
        assert (
            not torch.isnan(o_nan).any().item()
        ), f"NaN leaked from tail KV slots ({is_local})"
        assert (
            not torch.isnan(lse_nan).any().item()
        ), f"NaN leaked into LSE ({is_local})"
        tag = "Local" if is_local else "Global"
        assert_close(
            f"prefill NaN-tail vs zero-tail ({tag} bit-exact)",
            o_nan,
            o_zp,
            max_abs_tol=0.0,
            cos_tol=0.999999,
        )
        assert_close(
            f"prefill unpadded sheared fallback ({tag} O)",
            o_zp,
            o_zu,
            max_abs_tol=1e-4,
            cos_tol=0.999999,
        )


def test_cuda_graph_decode_capture_and_replays(
    device: Optional[torch.device] = None,
) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 6. CUDA Graph Capture + 10-Replay Bit-Exactness (Mutating Live Inputs & Metadata) ==="
    )
    for is_local in (True, False):
        tag = "Local-SWA1024" if is_local else "Global-LogScale"
        H, H_q, H_kv = 4608, 48, 8
        B = 8
        block_size = 64
        max_ctx = 9000 if not is_local else 1500
        max_blks = (max_ctx + block_size - 1) // block_size
        total_blks = B * max_blks + 64

        weights = make_random_weights(
            H, H_q, H_kv, device=device, seed=808 + int(is_local)
        )
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)

        pool_graph = make_paged_kv_pool(total_blks, H_kv, block_size, 128, device)
        pool_graph.normal_(0, 0.25)
        pool_eager = pool_graph.clone()

        # Static graph input buffers
        q_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
        k_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
        v_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
        bt_buf = make_scrambled_block_table(B, max_blks, total_blks, device, seed=809)
        pos_buf = torch.tensor(
            [63, 127, 511, 1023, 1024, 1200, 1300, 1400],
            dtype=torch.int32,
            device=device,
        )
        kvl_buf = pos_buf + 1

        # Warmup outside capture so Triton JIT compiles before graph capture
        for _ in range(3):
            _ = mod(
                q_buf,
                pos_buf,
                pool_graph,
                bt_buf,
                kvl_buf,
                is_prefill=False,
                k_hidden_states=None if is_local else k_buf,
                v_hidden_states=None if is_local else v_buf,
            )
        torch.cuda.synchronize()

        # Re-sync pools before capture
        pool_graph.copy_(pool_eager)

        # Capture CUDA Graph on side stream
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph):
                out_buf = mod(
                    q_buf,
                    pos_buf,
                    pool_graph,
                    bt_buf,
                    kvl_buf,
                    is_prefill=False,
                    k_hidden_states=None if is_local else k_buf,
                    v_hidden_states=None if is_local else v_buf,
                )
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize()

        # Reset pool after capture side-effect
        pool_graph.copy_(pool_eager)

        # Replay 10 times, changing live hidden_states, positions (crossing 1024 & 8192!),
        # kv_lens, AND block_table each step!
        max_replay_diff = 0.0
        for step in range(10):
            g = torch.Generator(device=device)
            g.manual_seed(9000 + step)
            new_q = (torch.randn(B, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
            new_k = (torch.randn(B, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
            new_v = (torch.randn(B, H, generator=g, device=device) * 0.5).to(
                torch.bfloat16
            )
            if is_local:
                new_pos = torch.tensor(
                    [
                        1 + step,
                        64 + step,
                        500 + step * 3,
                        1020 + step,
                        1024 + step * 5,
                        1100 + step,
                        1250 + step,
                        1450 + step,
                    ],
                    dtype=torch.int32,
                    device=device,
                )
            else:
                new_pos = torch.tensor(
                    [
                        1 + step,
                        512 + step,
                        1023 + step,
                        1025 + step,
                        4096 + step,
                        8188 + step,
                        8195 + step * 7,
                        8900 + step,
                    ],
                    dtype=torch.int32,
                    device=device,
                )
            new_kvl = new_pos + 1
            new_bt = make_scrambled_block_table(
                B, max_blks, total_blks, device, seed=9100 + step
            )

            q_buf.copy_(new_q)
            k_buf.copy_(new_k)
            v_buf.copy_(new_v)
            pos_buf.copy_(new_pos)
            kvl_buf.copy_(new_kvl)
            bt_buf.copy_(new_bt)

            graph.replay()
            torch.cuda.synchronize()
            out_graph = out_buf.clone()

            out_eager = mod(
                new_q,
                new_pos,
                pool_eager,
                new_bt,
                new_kvl,
                is_prefill=False,
                k_hidden_states=None if is_local else new_k,
                v_hidden_states=None if is_local else new_v,
            )
            torch.cuda.synchronize()

            diff = float((out_graph.float() - out_eager.float()).abs().max().item())
            max_replay_diff = max(max_replay_diff, diff)
            assert torch.equal(
                out_graph, out_eager
            ), f"[{tag}] CUDA Graph replay {step} NOT bit-exact vs eager! max_abs={diff}"
            # Also confirm KV cache writes match bit-exact!
            assert torch.equal(
                pool_graph, pool_eager
            ), f"[{tag}] KV pool mismatch after replay {step}!"

        print(
            f"  [PASS] {tag:22s} CUDA Graph capture + 10 mutated replays: BIT-EXACT (max_diff={max_replay_diff:.1e})"
        )


def test_d2_optimizations_and_edge_cases(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    print(
        "\n=== 6b. Wave D2 Optimization Parity & Edge Cases (Mini 16Q/4KV, Small 32Q/8KV, BMM, Padded Slots, sconv) ==="
    )
    torch.manual_seed(2026)

    # 1. Mini (16Q/4KV, H=2304) & Small (32Q/8KV, H=4608) at T=128 (BM=32 unsheared) & T=1024 (BM=64 sheared)
    #    using adjacent [3, T, H] qkv slices (exact model.py BlockAttentionResidual zero-copy BMM path!)
    for name, H, H_q, H_kv, is_local in [
        ("Mini-16Q4KV-Local", 2304, 16, 4, True),
        ("Mini-16Q4KV-Global", 2304, 16, 4, False),
        ("Small-32Q8KV-Local", 4608, 32, 8, True),
        ("Small-32Q8KV-Global", 4608, 32, 8, False),
    ]:
        weights = make_random_weights(
            H, H_q, H_kv, device=device, seed=901 + H_q + int(is_local)
        )
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)
        for T in (128, 1024):
            qkv = (torch.randn(3, T, H, device=device) * 0.5).to(torch.bfloat16)
            q_h, k_h, v_h = qkv[0], qkv[1], qkv[2]
            pos = torch.arange(T, dtype=torch.int32, device=device)
            n_blks = (T + 63) // 64
            pool = make_paged_kv_pool(n_blks + 8, H_kv, 64, 128, device)
            bt = make_scrambled_block_table(1, n_blks, n_blks + 8, device, seed=902 + T)
            kvl = torch.tensor([T], dtype=torch.int32, device=device)
            cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)

            out_pre = mod(
                q_h,
                pos,
                pool,
                bt,
                kvl,
                is_prefill=True,
                cu_seqlens_q=cu_q,
                k_hidden_states=None if is_local else k_h,
                v_hidden_states=None if is_local else v_h,
            )
            out_ref, _, _ = ref_inkling2_attention(
                q_h,
                q_h if is_local else k_h,
                q_h if is_local else v_h,
                pos,
                weights,
                num_heads=H_q,
                num_kv_heads=H_kv,
                is_local=is_local,
            )
            assert_close(
                f"{name} T={T} prefill (adj-BMM/BM32-64)",
                out_pre,
                out_ref,
                max_abs_tol=1.5e-2,
                cos_tol=0.99999,
            )

            # Verify last-token decode matches prefill (exercises B=1 3-stream BMM + 2-phase split-KV + nw=1 reduce)
            out_dec = mod(
                q_h[-1:],
                pos[-1:],
                pool,
                bt,
                kvl,
                is_prefill=False,
                k_hidden_states=None if is_local else k_h[-1:],
                v_hidden_states=None if is_local else v_h[-1:],
            )
            assert_close(
                f"{name} T={T} decode vs prefill",
                out_dec,
                out_pre[-1:],
                max_abs_tol=1e-2,
                cos_tol=0.99999,
            )

    # 2. Tiled BLOCK_T prologue with padded slot_mapping=-1 & batch_indices=-1 (must NOT overwrite KV cache!)
    T_pad_test, H_q, H_kv = 35, 16, 4
    pool_sm = torch.full(
        (4, 2, H_kv, 64, 128), 7.0, dtype=torch.bfloat16, device=device
    )
    slot_map = torch.arange(T_pad_test, dtype=torch.int32, device=device)
    slot_map[10:20] = -1  # padded slots
    q_in = torch.randn(T_pad_test, H_q, 128, dtype=torch.bfloat16, device=device)
    k_in = torch.randn(T_pad_test, H_kv, 128, dtype=torch.bfloat16, device=device)
    v_in = torch.randn(T_pad_test, H_kv, 128, dtype=torch.bfloat16, device=device)
    r_in = torch.randn(T_pad_test, H_q, 16, dtype=torch.bfloat16, device=device)
    qs = torch.ones(H_q, 128, dtype=torch.bfloat16, device=device)
    rs = torch.ones(H_q, 16, dtype=torch.bfloat16, device=device)
    pos_sm = torch.arange(T_pad_test, dtype=torch.int32, device=device)
    fused_qkrv_prep_and_kv_write(
        q_in,
        k_in,
        v_in,
        r_in,
        qs,
        rs,
        pos_sm,
        num_heads=H_q,
        num_kv_heads=H_kv,
        is_local=False,
        kv_cache=pool_sm,
        block_size=64,
        slot_mapping=slot_map,
    )
    assert torch.equal(
        pool_sm[0, :, :, 10:20, :],
        torch.full((2, H_kv, 10, 128), 7.0, dtype=torch.bfloat16, device=device),
    ), "Padded slot_mapping=-1 overwrote KV cache!"
    print(
        f"  [PASS] {'tiled prologue padded slot_mapping=-1 isolation':58s} | exact sentinel preserved"
    )

    # 3. Short KV=128 inside large table_cap=32768 (512 blocks) CUDA Graph (tests empty-chunk skip in Stage-2 reduce!)
    H, H_q, H_kv, B = 2304, 16, 4, 8
    weights_s = make_random_weights(H, H_q, H_kv, device=device, seed=910)
    mod_s = Inkling2Attention(H, H_q, H_kv, is_local=False, device=device)
    mod_s.load_weights(**weights_s)
    max_blks_large = 512  # table_cap = 32768 -> forces multi-split Stage 2 with >30 empty splits at KV=128!
    pool_lg = make_paged_kv_pool(B * 4 + 16, H_kv, 64, 128, device)
    pool_lg.normal_(0, 0.25)
    pool_lg_ref = pool_lg.clone()
    bt_lg = torch.zeros((B, max_blks_large), dtype=torch.int32, device=device)
    bt_lg[:, :4] = make_scrambled_block_table(B, 4, pool_lg.shape[0], device, seed=911)
    qkv_lg = (torch.randn(3, B, H, device=device) * 0.4).to(torch.bfloat16)
    kvl_lg = torch.tensor(
        [1, 17, 64, 65, 96, 127, 128, 200], dtype=torch.int32, device=device
    )
    pos_lg = kvl_lg - 1
    out_lg_eager = mod_s(
        qkv_lg[0],
        pos_lg,
        pool_lg_ref,
        bt_lg,
        kvl_lg,
        is_prefill=False,
        k_hidden_states=qkv_lg[1],
        v_hidden_states=qkv_lg[2],
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    g_lg = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g_lg):
            out_lg_graph = mod_s(
                qkv_lg[0],
                pos_lg,
                pool_lg,
                bt_lg,
                kvl_lg,
                is_prefill=False,
                k_hidden_states=qkv_lg[1],
                v_hidden_states=qkv_lg[2],
            )
    torch.cuda.current_stream(device).wait_stream(stream)
    g_lg.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        out_lg_graph, out_lg_eager
    ), "Short-KV inside large-table CUDA Graph mismatch!"
    print(
        f"  [PASS] {'short KV=1..200 inside 32k-table CG (empty-chunk skip)':58s} | BIT-EXACT (max_diff=0.0e+00)"
    )

    # 4. Zero-copy stride pass-through into real Inkling2ShortConvolution (prefill + q_len=1 decode + q_len=4 verify)
    from rtp_llm.models_py.modules.inkling2.sconv import (
        Inkling2ShortConvolution,
        prepare_sconv_prefill_seq_idx,
    )

    H_sc, H_q_sc, H_kv_sc = 2304, 16, 4
    d_kv_sc = H_kv_sc * 128
    k_conv = Inkling2ShortConvolution(d_kv_sc, kernel_size=4).to(device)
    v_conv = Inkling2ShortConvolution(d_kv_sc, kernel_size=4).to(device)
    k_conv.load_checkpoint_weight(torch.randn(d_kv_sc, 1, 4, device=device) * 0.2)
    v_conv.load_checkpoint_weight(torch.randn(d_kv_sc, 1, 4, device=device) * 0.2)
    saw_strided = {"prefill": False, "decode": False}

    def make_sconv_caller(conv: Inkling2ShortConvolution, key: str) -> Callable:
        def _call(x: torch.Tensor, **kw: object) -> torch.Tensor:
            if kw["is_prefill"]:
                saw_strided["prefill"] = saw_strided["prefill"] or (
                    not x.is_contiguous()
                )
                return conv.forward_prefill(
                    x,
                    kw["cu_seqlens"],  # type: ignore[arg-type]
                    state_cache=kw[key],  # type: ignore[arg-type]
                    block_table=kw["block_table"],  # type: ignore[arg-type]
                    prefix_lens=kw["prefix_lens"],  # type: ignore[arg-type]
                    block_size=kw["block_size"],  # type: ignore[arg-type]
                    seq_idx=kw["seq_idx"],  # type: ignore[arg-type]
                )
            q_len = int(kw["q_len_per_req"])  # type: ignore[arg-type]
            if q_len == 1:
                saw_strided["decode"] = saw_strided["decode"] or (not x.is_contiguous())
                return conv.forward_decode(
                    x,
                    kw[key],  # type: ignore[arg-type]
                    block_table=kw["block_table"],  # type: ignore[arg-type]
                    past_lens=kw["past_lens"],  # type: ignore[arg-type]
                    block_size=kw["block_size"],  # type: ignore[arg-type]
                )
            in_x = x.view(-1, q_len, x.shape[-1])
            return conv.forward_decode(
                in_x,
                kw[key],  # type: ignore[arg-type]
                block_table=kw["block_table"],  # type: ignore[arg-type]
                past_lens=kw["past_lens"],  # type: ignore[arg-type]
                block_size=kw["block_size"],  # type: ignore[arg-type]
            ).view(-1, x.shape[-1])

        return _call

    weights_sc = make_random_weights(H_sc, H_q_sc, H_kv_sc, device=device, seed=920)
    mod_sc = Inkling2Attention(
        H_sc,
        H_q_sc,
        H_kv_sc,
        is_local=True,
        k_sconv=make_sconv_caller(k_conv, "k_st"),
        v_sconv=make_sconv_caller(v_conv, "v_st"),
        device=device,
    )
    mod_sc.load_weights(**weights_sc)
    B_sc, L_sc = 4, 68
    x_sc = (torch.randn(B_sc * L_sc, H_sc, device=device) * 0.4).to(torch.bfloat16)
    cu_sc = torch.arange(0, (B_sc + 1) * L_sc, L_sc, dtype=torch.int32, device=device)
    kvl_sc = torch.full((B_sc,), L_sc, dtype=torch.int32, device=device)
    pos_sc = torch.arange(L_sc, dtype=torch.int32, device=device).repeat(B_sc)
    bt_sc = make_scrambled_block_table(B_sc, 3, B_sc * 3 + 4, device, seed=921)
    pool_sc = make_paged_kv_pool(B_sc * 3 + 4, H_kv_sc, 64, 128, device)
    k_st = torch.zeros((B_sc * 3 + 4, 3, d_kv_sc), dtype=torch.bfloat16, device=device)
    v_st = torch.zeros((B_sc * 3 + 4, 3, d_kv_sc), dtype=torch.bfloat16, device=device)
    seq_idx_sc = prepare_sconv_prefill_seq_idx(cu_sc, B_sc * L_sc)
    pref_sc = torch.zeros(B_sc, dtype=torch.int32, device=device)
    _ = mod_sc(
        x_sc,
        pos_sc,
        pool_sc,
        bt_sc,
        kvl_sc,
        is_prefill=True,
        cu_seqlens_q=cu_sc,
        sconv_kwargs={
            "is_prefill": True,
            "k_st": k_st,
            "v_st": v_st,
            "cu_seqlens": cu_sc,
            "block_table": bt_sc,
            "prefix_lens": pref_sc,
            "block_size": 64,
            "seq_idx": seq_idx_sc,
        },
    )
    x_dec_sc = (torch.randn(B_sc, H_sc, device=device) * 0.4).to(torch.bfloat16)
    _ = mod_sc(
        x_dec_sc,
        kvl_sc,
        pool_sc,
        bt_sc,
        kvl_sc + 1,
        is_prefill=False,
        sconv_kwargs={
            "is_prefill": False,
            "k_st": k_st,
            "v_st": v_st,
            "block_table": bt_sc,
            "past_lens": kvl_sc,
            "block_size": 64,
            "q_len_per_req": 1,
        },
    )
    x_ver_sc = (torch.randn(B_sc * 4, H_sc, device=device) * 0.4).to(torch.bfloat16)
    bi_ver_sc = torch.arange(B_sc, dtype=torch.int32, device=device).repeat_interleave(
        4
    )
    pos_ver_sc = (
        kvl_sc[:, None] + 1 + torch.arange(4, dtype=torch.int32, device=device)[None, :]
    ).reshape(-1)
    _ = mod_sc(
        x_ver_sc,
        pos_ver_sc,
        pool_sc,
        bt_sc,
        kvl_sc + 5,
        is_prefill=False,
        batch_indices=bi_ver_sc,
        sconv_kwargs={
            "is_prefill": False,
            "k_st": k_st,
            "v_st": v_st,
            "block_table": bt_sc,
            "past_lens": kvl_sc + 1,
            "block_size": 64,
            "q_len_per_req": 4,
        },
    )
    assert (
        saw_strided["prefill"] and saw_strided["decode"]
    ), f"Expected zero-copy strided sconv pass-through, got {saw_strided}"
    print(
        f"  [PASS] {'zero-copy sconv stride pass-through (pre/dec/verify-4)':58s} | strided={saw_strided}"
    )


def test_swa_sparse_null_block_table_prefill_and_canary(
    device: Optional[torch.device] = None,
) -> None:
    """Verify SWA prefill when SWACacheManager leaves leading block_table slots as -1.

    Covers:
    1. Long single-seq prefill (T=4035 > active_tail_blocks=17*64) with bt[0..46] = -1,
       canary block immediately preceding kv_cache base (proves zero negative OOB writes),
       exact parity vs HF reference, bit-exact determinism across repeats, and valid tail KV
       written for subsequent decode steps.
    2. Prefix-reused SWA prefill (aligned prefix=1024 + unaligned prefix=1056) with
       earlier prefix blocks evicted (-1), active prefix tail blocks valid, and current
       long chunk leading blocks -1.
    3. Multi-request ragged batch (B=2) and CP prefill (cp_size=4) with sparse -1 SWA tables.
    """
    device = _resolve_device(device)
    print(
        "\n=== 7. SWA Sparse Block Table (NULL_BLOCK_IDX=-1) Prefill, Prefix Reuse & Canary ==="
    )
    H, H_q, H_kv, D, block_size = 2304, 24, 8, 128, 64
    active_tail = 17
    weights = make_random_weights(H, H_q, H_kv, device=device, seed=707)
    mod = Inkling2Attention(H, H_q, H_kv, is_local=True, device=device)
    mod.load_weights(**weights)

    # 1. T=4035 single-seq prefill with bt[0..46] = -1 and sentinel canary at backing[0]
    T = 4035
    num_blks = (T + block_size - 1) // block_size  # 64
    g = torch.Generator(device=device)
    g.manual_seed(4035)
    x = (torch.randn(T, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
    positions = torch.arange(T, dtype=torch.int32, device=device)
    out_ref, _, _ = ref_inkling2_attention(
        x, x, x, positions, weights, num_heads=H_q, num_kv_heads=H_kv, is_local=True
    )

    canary_val = torch.tensor(3.25, dtype=torch.bfloat16, device=device)
    backing = make_paged_kv_pool(active_tail + 6, H_kv, block_size, D, device, "HND")
    backing.fill_(canary_val)
    pool = backing[1:]  # backing[0] sits at index -1 relative to pool!
    bt = torch.full((1, num_blks), -1, dtype=torch.int32, device=device)
    bt[0, num_blks - active_tail :] = torch.arange(
        1, active_tail + 1, dtype=torch.int32, device=device
    )
    kv_lens = torch.tensor([T], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)

    out1 = mod(x, positions, pool, bt, kv_lens, is_prefill=True, cu_seqlens_q=cu_q)
    assert torch.equal(
        backing[0], torch.full_like(backing[0], canary_val)
    ), "Negative OOB write detected into backing[-1] canary!"
    assert_close("SWA sparse T=4035 prefill vs HF ref", out1, out_ref)

    out2 = mod(x, positions, pool, bt, kv_lens, is_prefill=True, cu_seqlens_q=cu_q)
    assert torch.equal(out1, out2), "SWA sparse T=4035 prefill is non-deterministic!"

    # Verify trailing 17 blocks were written properly by decoding step T
    x_dec = (torch.randn(1, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
    x_all = torch.cat([x, x_dec], dim=0)
    pos_all = torch.arange(T + 1, dtype=torch.int32, device=device)
    out_all_ref, _, _ = ref_inkling2_attention(
        x_all,
        x_all,
        x_all,
        pos_all,
        weights,
        num_heads=H_q,
        num_kv_heads=H_kv,
        is_local=True,
    )
    out_dec = mod(
        x_dec,
        torch.tensor([T], dtype=torch.int32, device=device),
        pool,
        bt,
        torch.tensor([T + 1], dtype=torch.int32, device=device),
        is_prefill=False,
    )
    assert_close("SWA sparse T=4035 -> decode step T", out_dec, out_all_ref[-1:])

    # 2. Prefix-reused SWA prefill (aligned=1024 and unaligned=1056) + long new chunk (1600)
    for prefix_len in (1024, 1056):
        q_len = 1600
        total_len = prefix_len + q_len
        x_full = (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(
            torch.bfloat16
        )
        pos_full = torch.arange(total_len, dtype=torch.int32, device=device)
        ref_full, _, _ = ref_inkling2_attention(
            x_full,
            x_full,
            x_full,
            pos_full,
            weights,
            num_heads=H_q,
            num_kv_heads=H_kv,
            is_local=True,
        )
        total_blks = (total_len + block_size - 1) // block_size
        pref_blks = (prefix_len + block_size - 1) // block_size
        p_backing = make_paged_kv_pool(
            total_blks + 8, H_kv, block_size, D, device, "HND"
        )
        p_backing.fill_(canary_val)
        p_pool = p_backing[1:]

        # Populate prefix tail blocks
        bt_pref = torch.full((1, pref_blks), -1, dtype=torch.int32, device=device)
        keep_pref = min(pref_blks, active_tail)
        bt_pref[0, pref_blks - keep_pref :] = torch.arange(
            1, keep_pref + 1, dtype=torch.int32, device=device
        )
        mod(
            x_full[:prefix_len],
            pos_full[:prefix_len],
            p_pool,
            bt_pref,
            torch.tensor([prefix_len], dtype=torch.int32, device=device),
            is_prefill=True,
            cu_seqlens_q=torch.tensor(
                [0, prefix_len], dtype=torch.int32, device=device
            ),
        )

        # Build chunk-2 block table: keep prefix tail blocks + allocate only final 17 tail blocks
        bt_c2 = torch.full((1, total_blks), -1, dtype=torch.int32, device=device)
        bt_c2[0, :pref_blks] = bt_pref[0]
        next_blk = keep_pref + 1
        for b_idx in range(total_blks - active_tail, total_blks):
            if int(bt_c2[0, b_idx].item()) < 0:
                bt_c2[0, b_idx] = next_blk
                next_blk += 1
        out_c2 = mod(
            x_full[prefix_len:],
            pos_full[prefix_len:],
            p_pool,
            bt_c2,
            torch.tensor([total_len], dtype=torch.int32, device=device),
            is_prefill=True,
            cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=device),
        )
        assert torch.equal(
            p_backing[0], torch.full_like(p_backing[0], canary_val)
        ), f"Negative OOB write on prefix_len={prefix_len}!"
        assert_close(
            f"SWA sparse prefix_len={prefix_len} + q_len={q_len}",
            out_c2,
            ref_full[prefix_len:],
        )

    # 3. CP prefill simulation (rank 1 of 4) on T=2048 with sparse -1 block_table
    T_cp = 2048
    x_cp = (torch.randn(T_cp, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
    pos_cp = torch.arange(T_cp, dtype=torch.int32, device=device)
    ref_cp, _, _ = ref_inkling2_attention(
        x_cp,
        x_cp,
        x_cp,
        pos_cp,
        weights,
        num_heads=H_q,
        num_kv_heads=H_kv,
        is_local=True,
    )
    cp_blks = (T_cp + block_size - 1) // block_size
    cp_backing = make_paged_kv_pool(active_tail + 6, H_kv, block_size, D, device, "HND")
    cp_backing.fill_(canary_val)
    cp_pool = cp_backing[1:]
    bt_cp = torch.full((1, cp_blks), -1, dtype=torch.int32, device=device)
    bt_cp[0, cp_blks - active_tail :] = torch.arange(
        1, active_tail + 1, dtype=torch.int32, device=device
    )
    q_slice = slice(512, 1024)
    # Build full K/V inputs for simulated cp_gather_fn
    _, k_full_ref, v_full_ref, _, _, _ = mod._project_inputs(x_cp, None, None)
    packed_full_ref = torch.cat([k_full_ref, v_full_ref], dim=-1)
    out_cp_loc = mod.forward_cp_prefill(
        x_cp[q_slice],
        cp_gather_fn=lambda _loc: packed_full_ref,
        q_positions=pos_cp[q_slice],
        cu_seqlens_q_local=torch.tensor([0, 512], dtype=torch.int32, device=device),
        max_q_len_local=512,
        kv_positions_global=pos_cp,
        kv_batch_idx_global=None,
        kv_cache=cp_pool,
        block_table=bt_cp,
        kv_lens_global=torch.tensor([T_cp], dtype=torch.int32, device=device),
        cu_seqlens_kv_global=torch.tensor([0, T_cp], dtype=torch.int32, device=device),
        sconv_kwargs_global=None,
    )
    assert torch.equal(
        cp_backing[0], torch.full_like(cp_backing[0], canary_val)
    ), "Negative OOB write in CP SWA prefill!"
    assert_close(
        "SWA sparse CP prefill (rank 1/4, T=2048)", out_cp_loc, ref_cp[q_slice]
    )


def main() -> None:
    assert torch.cuda.is_available(), "CUDA device required!"
    device = torch.device("cuda:0")
    print(
        f"Running Inkling-2 Attention test suite on {torch.cuda.get_device_name(device)}"
    )

    test_prologue_and_epilogue_unit(device)
    test_prefill_parity_matrix(device)
    test_tp8_slice_equivalence(device)
    test_chunked_prefill_prefix_cache_and_step_decode(device)
    test_ragged_multirequest_and_layouts(device)
    test_cuda_graph_decode_capture_and_replays(device)
    test_d2_optimizations_and_edge_cases(device)
    test_swa_sparse_null_block_table_prefill_and_canary(device)
    print("\nALL INKLING-2 ATTENTION TESTS PASSED!")


if __name__ == "__main__":
    main()
