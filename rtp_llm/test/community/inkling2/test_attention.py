"""Core correctness and CUDA-Graph suite for Inkling-2 Attention."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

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
)


def ref_unweighted_rmsnorm(x: torch.Tensor, eps: float = DEFAULT_RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def ref_l2_clip(x: torch.Tensor, threshold: float, eps: float = DEFAULT_RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * (threshold / (torch.linalg.vector_norm(xf, dim=-1, keepdim=True) + eps)).clamp(max=1.0)).to(x.dtype)


def ref_log_scale(
    x: torch.Tensor, position_ids: torch.Tensor,
    n_floor: int = DEFAULT_LOG_SCALING_N_FLOOR, alpha: float = DEFAULT_LOG_SCALING_ALPHA,
) -> torch.Tensor:
    scale = 1.0 + alpha * torch.log(((position_ids + 1).float() / float(n_floor)).clamp(min=1.0))
    return (x.float() * scale[..., None, None]).to(x.dtype)


def ref_inkling2_attention(
    q_h: torch.Tensor, k_h: torch.Tensor, v_h: torch.Tensor, positions: torch.Tensor, weights: Dict[str, torch.Tensor],
    *, num_heads: int, num_kv_heads: int, head_dim: int = DEFAULT_HEAD_DIM, d_rel: int = DEFAULT_D_REL,
    is_local: bool, sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE, rel_extent: int = DEFAULT_REL_EXTENT,
    qk_l2_clip_threshold: float = DEFAULT_QK_L2_CLIP_THRESHOLD, rel_l2_clip_threshold: float = DEFAULT_REL_L2_CLIP_THRESHOLD,
    log_scaling_n_floor: int = DEFAULT_LOG_SCALING_N_FLOOR, log_scaling_alpha: float = DEFAULT_LOG_SCALING_ALPHA,
    rms_norm_eps: float = DEFAULT_RMS_NORM_EPS, chunk_q: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len, gqa, scaling = q_h.shape[0], num_heads // num_kv_heads, head_dim**-0.5
    q = F.linear(q_h, weights["wq_du"]).view(seq_len, num_heads, head_dim)
    k = F.linear(k_h, weights["wk_dv"]).view(seq_len, num_kv_heads, head_dim)
    v = F.linear(v_h, weights["wv_dv"]).view(seq_len, num_kv_heads, head_dim)
    r = F.linear(q_h, weights["wr_du"]).view(seq_len, num_heads, d_rel)
    gate = F.linear(q_h, weights["gate_attn"])
    sinks = F.linear(q_h, weights["attn_sink_proj"])

    q = ref_l2_clip(q.float() * weights["q_l2_clip_scale"].float(), qk_l2_clip_threshold, rms_norm_eps).to(q_h.dtype)
    r = ref_l2_clip(r.float() * weights["rel_l2_clip_scale"].float(), rel_l2_clip_threshold, rms_norm_eps).to(q_h.dtype)
    if not is_local:
        q = ref_log_scale(q, positions, log_scaling_n_floor, log_scaling_alpha)
        r = ref_log_scale(r, positions, log_scaling_n_floor, log_scaling_alpha)
    k = ref_l2_clip(k, qk_l2_clip_threshold, rms_norm_eps)
    v = ref_unweighted_rmsnorm(v, rms_norm_eps)

    rel_t = torch.matmul(r, weights["rel_logits_proj"]).transpose(0, 1)
    k_rep = k.transpose(0, 1).repeat_interleave(gqa, dim=0)
    v_rep = v.transpose(0, 1).repeat_interleave(gqa, dim=0)
    q_t, sinks_t = q.transpose(0, 1), sinks.transpose(0, 1).unsqueeze(-1)
    o_raw_chunks, lse_chunks, o_sink_chunks = [], [], []
    for q0 in range(0, seq_len, chunk_q):
        q1 = min(q0 + chunk_q, seq_len)
        rel_dist = positions[q0:q1, None] - positions[None, :]
        scores = torch.matmul(q_t[:, q0:q1, :].float(), k_rep.float().transpose(-1, -2)) * scaling
        gather_idx = rel_dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(num_heads, -1, -1)
        pos_bias = rel_t[:, q0:q1, :].float().gather(-1, gather_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)
        mask = ((rel_dist < 0) | (rel_dist >= sliding_window_size)) if is_local else (rel_dist < 0)
        scores = (scores + pos_bias).masked_fill(mask.unsqueeze(0), float("-inf"))
        lse_chunks.append(torch.logsumexp(scores, dim=-1).transpose(0, 1))
        o_raw_chunks.append(torch.matmul(torch.softmax(scores, dim=-1), v_rep.float()).transpose(0, 1))
        probs_sink = torch.softmax(torch.cat([scores, sinks_t[:, q0:q1, :].float()], dim=-1), dim=-1)[..., :-1].to(q_h.dtype)
        o_sink_chunks.append(torch.matmul(probs_sink, v_rep).transpose(0, 1))

    o_sink = torch.cat(o_sink_chunks, dim=0).reshape(seq_len, num_heads * head_dim)
    out = F.linear((o_sink.float() * torch.sigmoid(gate.float())).to(q_h.dtype), weights["wo_ud"])
    return out, torch.cat(o_raw_chunks, dim=0), torch.cat(lse_chunks, dim=0)


def make_random_weights(
    hidden_size: int, num_heads: int, num_kv_heads: int, *,
    head_dim: int = DEFAULT_HEAD_DIM, d_rel: int = DEFAULT_D_REL, rel_extent: int = DEFAULT_REL_EXTENT,
    device: torch.device, seed: int = 42,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    sw = 1.0 / math.sqrt(hidden_size)
    bf = lambda *s, sc=sw: (torch.randn(*s, generator=g, device=device) * sc).to(torch.bfloat16)
    return {
        "wq_du": bf(num_heads * head_dim, hidden_size),
        "wk_dv": bf(num_kv_heads * head_dim, hidden_size),
        "wv_dv": bf(num_kv_heads * head_dim, hidden_size),
        "wr_du": bf(num_heads * d_rel, hidden_size),
        "gate_attn": bf(num_heads * head_dim, hidden_size),
        "attn_sink_proj": bf(num_heads, hidden_size, sc=sw * 2.0),
        "wo_ud": bf(hidden_size, num_heads * head_dim, sc=1.0 / math.sqrt(num_heads * head_dim)),
        "q_l2_clip_scale": (0.8 + 0.4 * torch.rand(num_heads, head_dim, generator=g, device=device)).to(torch.bfloat16),
        "rel_l2_clip_scale": (0.8 + 0.4 * torch.rand(num_heads, d_rel, generator=g, device=device)).to(torch.bfloat16),
        "rel_logits_proj": bf(d_rel, rel_extent, sc=0.25),
    }


def make_paged_kv_pool(num_blocks: int, num_kv_heads: int, block_size: int, head_dim: int, device: torch.device) -> torch.Tensor:
    return torch.empty((num_blocks, 2, num_kv_heads, block_size, head_dim), dtype=torch.bfloat16, device=device)


def make_scrambled_block_table(batch_size: int, max_blocks: int, total_blocks: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_blocks - 1, generator=g) + 1
    return perm[: batch_size * max_blocks].reshape(batch_size, max_blocks).to(dtype=torch.int32, device=device)


def assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor, *, max_abs_tol: float = 1.5e-2, cos_tol: float = 0.9999) -> None:
    assert not torch.isnan(actual).any() and not torch.isinf(actual).any(), f"[{name}] NaN/Inf!"
    a, e = actual.float().reshape(-1), expected.float().reshape(-1)
    max_abs = float((a - e).abs().max().item()) if a.numel() else 0.0
    denom = float(a.norm().item() * e.norm().item())
    cos = float(torch.dot(a, e).item() / denom) if denom > 0.0 else 1.0
    assert (max_abs <= max_abs_tol) and (cos >= cos_tol), f"[{name}] max_abs={max_abs:.5f}, cos={cos:.7f}"


def _resolve_device(device: Optional[torch.device]) -> torch.device:
    if device is not None:
        return device
    assert torch.cuda.is_available(), "CUDA device required!"
    return torch.device("cuda:0")


def test_prefill_parity_matrix(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    configs = [
        ("Small-Local", 4608, 48, 8, True, False),
        ("Small-Global", 4608, 48, 8, False, True),
        ("Mini-Local-3stream", 2304, 24, 8, True, True),
        ("Mini-Global-3stream", 2304, 24, 8, False, True),
    ]
    for cfg_name, H, H_q, H_kv, is_local, three_stream in configs:
        weights = make_random_weights(H, H_q, H_kv, device=device, seed=101 + H + int(is_local))
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)
        for seq_len in (1, 17, 64, 1024, 1500, 10000):
            if seq_len == 10000 and cfg_name == "Mini-Local-3stream":
                continue
            g = torch.Generator(device=device).manual_seed(1000 + seq_len)
            q_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
            k_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16) if three_stream else q_h
            v_h = (torch.randn(seq_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16) if three_stream else q_h
            positions = torch.arange(seq_len, dtype=torch.int32, device=device)
            bs = 64 if seq_len >= 64 else 16
            num_blks = (seq_len + bs - 1) // bs
            pool = make_paged_kv_pool(num_blks + 16, H_kv, bs, 128, device)
            bt = make_scrambled_block_table(1, num_blks, num_blks + 16, device, seed=seq_len)
            out_fused = mod(
                q_h, positions, pool, bt, torch.tensor([seq_len], dtype=torch.int32, device=device),
                is_prefill=True, cu_seqlens_q=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
                k_hidden_states=k_h if three_stream else None, v_hidden_states=v_h if three_stream else None, fuse_epilogue=True,
            )
            out_ref, _, _ = ref_inkling2_attention(q_h, k_h, v_h, positions, weights, num_heads=H_q, num_kv_heads=H_kv, is_local=is_local)
            assert_close(f"{cfg_name} seq={seq_len} bs={bs}", out_fused, out_ref)


def test_chunked_prefill_prefix_cache_and_step_decode(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    for is_local in (True, False):
        tag = "Local-SWA1024" if is_local else "Global-LogScale"
        H, H_q, H_kv, total_len, bs = 2304, 24, 8, 1150, 64
        weights = make_random_weights(H, H_q, H_kv, device=device, seed=202 + int(is_local))
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)
        g = torch.Generator(device=device).manual_seed(303)
        q_h = (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
        k_h = q_h if is_local else (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
        v_h = q_h if is_local else (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
        pos_all = torch.arange(total_len, dtype=torch.int32, device=device)
        num_blks = (total_len + bs - 1) // bs
        pool_full = make_paged_kv_pool(num_blks + 8, H_kv, bs, 128, device)
        bt_full = make_scrambled_block_table(1, num_blks, num_blks + 8, device, seed=11)
        out_full = mod(
            q_h, pos_all, pool_full, bt_full, torch.tensor([total_len], dtype=torch.int32, device=device),
            is_prefill=True, cu_seqlens_q=torch.tensor([0, total_len], dtype=torch.int32, device=device),
            k_hidden_states=None if is_local else k_h, v_hidden_states=None if is_local else v_h,
        )
        pool_inc = make_paged_kv_pool(num_blks + 8, H_kv, bs, 128, device)
        bt_inc = make_scrambled_block_table(1, num_blks, num_blks + 8, device, seed=22)
        outs = []
        for c0, c1 in ((0, 400), (400, 1100)):
            outs.append(mod(
                q_h[c0:c1], pos_all[c0:c1], pool_inc, bt_inc, torch.tensor([c1], dtype=torch.int32, device=device),
                is_prefill=True, cu_seqlens_q=torch.tensor([0, c1 - c0], dtype=torch.int32, device=device),
                k_hidden_states=None if is_local else k_h[c0:c1], v_hidden_states=None if is_local else v_h[c0:c1],
            ))
        for pos in range(1100, 1130):
            outs.append(mod(
                q_h[pos : pos + 1], pos_all[pos : pos + 1], pool_inc, bt_inc, torch.tensor([pos + 1], dtype=torch.int32, device=device),
                is_prefill=False, k_hidden_states=None if is_local else k_h[pos : pos + 1], v_hidden_states=None if is_local else v_h[pos : pos + 1],
            ))
        for pos0 in range(1130, 1150, 4):
            pos1 = pos0 + 4
            outs.append(mod(
                q_h[pos0:pos1], pos_all[pos0:pos1], pool_inc, bt_inc, torch.tensor([pos1], dtype=torch.int32, device=device),
                is_prefill=False, batch_indices=torch.zeros(4, dtype=torch.int32, device=device),
                k_hidden_states=None if is_local else k_h[pos0:pos1], v_hidden_states=None if is_local else v_h[pos0:pos1],
            ))
        out_inc = torch.cat(outs, dim=0)
        assert_close(f"{tag} chunked-prefill", out_inc[:1100], out_full[:1100], max_abs_tol=1e-2, cos_tol=0.99995)
        assert_close(f"{tag} step-decode", out_inc[1100:1130], out_full[1100:1130], max_abs_tol=1e-2, cos_tol=0.99995)
        assert_close(f"{tag} verify-4tok", out_inc[1130:1150], out_full[1130:1150], max_abs_tol=1e-2, cos_tol=0.99995)


def test_cuda_graph_decode_capture_and_replays(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    for is_local in (True, False):
        tag = "Local-SWA1024" if is_local else "Global-LogScale"
        H, H_q, H_kv, B, bs = 4608, 48, 8, 8, 64
        max_ctx = 1500 if is_local else 9000
        max_blks = (max_ctx + bs - 1) // bs
        total_blks = B * max_blks + 64
        weights = make_random_weights(H, H_q, H_kv, device=device, seed=808 + int(is_local))
        mod = Inkling2Attention(H, H_q, H_kv, is_local=is_local, device=device)
        mod.load_weights(**weights)
        pool_graph = make_paged_kv_pool(total_blks, H_kv, bs, 128, device)
        pool_graph.normal_(0, 0.25)
        pool_eager = pool_graph.clone()
        q_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
        k_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
        v_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
        bt_buf = make_scrambled_block_table(B, max_blks, total_blks, device, seed=809)
        pos_buf = torch.tensor([63, 127, 511, 1023, 1024, 1200, 1300, 1400], dtype=torch.int32, device=device)
        kvl_buf = pos_buf + 1
        for _ in range(3):
            mod(q_buf, pos_buf, pool_graph, bt_buf, kvl_buf, is_prefill=False, k_hidden_states=None if is_local else k_buf, v_hidden_states=None if is_local else v_buf)
        torch.cuda.synchronize()
        pool_graph.copy_(pool_eager)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph):
                out_buf = mod(q_buf, pos_buf, pool_graph, bt_buf, kvl_buf, is_prefill=False, k_hidden_states=None if is_local else k_buf, v_hidden_states=None if is_local else v_buf)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize()
        pool_graph.copy_(pool_eager)
        for step in range(10):
            g = torch.Generator(device=device).manual_seed(9000 + step)
            new_q = (torch.randn(B, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
            new_k = (torch.randn(B, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
            new_v = (torch.randn(B, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
            pts = [1 + step, 64 + step, 500 + step * 3, 1020 + step, 1024 + step * 5, 1100 + step, 1250 + step, 1450 + step] if is_local else [1 + step, 512 + step, 1023 + step, 1025 + step, 4096 + step, 8188 + step, 8195 + step * 7, 8900 + step]
            new_pos = torch.tensor(pts, dtype=torch.int32, device=device)
            new_kvl = new_pos + 1
            new_bt = make_scrambled_block_table(B, max_blks, total_blks, device, seed=9100 + step)
            q_buf.copy_(new_q); k_buf.copy_(new_k); v_buf.copy_(new_v)
            pos_buf.copy_(new_pos); kvl_buf.copy_(new_kvl); bt_buf.copy_(new_bt)
            graph.replay()
            torch.cuda.synchronize()
            out_graph = out_buf.clone()
            out_eager = mod(new_q, new_pos, pool_eager, new_bt, new_kvl, is_prefill=False, k_hidden_states=None if is_local else new_k, v_hidden_states=None if is_local else new_v)
            torch.cuda.synchronize()
            assert torch.equal(out_graph, out_eager), f"[{tag}] CG replay {step} mismatch"
            assert torch.equal(pool_graph, pool_eager), f"[{tag}] KV pool mismatch after replay {step}"


def test_swa_sparse_null_block_table_prefill_and_canary(device: Optional[torch.device] = None) -> None:
    device = _resolve_device(device)
    H, H_q, H_kv, D, block_size, active_tail, T = 2304, 24, 8, 128, 64, 17, 4035
    weights = make_random_weights(H, H_q, H_kv, device=device, seed=707)
    mod = Inkling2Attention(H, H_q, H_kv, is_local=True, device=device)
    mod.load_weights(**weights)
    g = torch.Generator(device=device).manual_seed(4035)
    x = (torch.randn(T, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
    positions = torch.arange(T, dtype=torch.int32, device=device)
    out_ref, _, _ = ref_inkling2_attention(x, x, x, positions, weights, num_heads=H_q, num_kv_heads=H_kv, is_local=True)
    num_blks = (T + block_size - 1) // block_size
    canary_val = torch.tensor(3.25, dtype=torch.bfloat16, device=device)
    backing = make_paged_kv_pool(active_tail + 6, H_kv, block_size, D, device)
    backing.fill_(canary_val)
    pool = backing[1:]
    bt = torch.full((1, num_blks), -1, dtype=torch.int32, device=device)
    bt[0, num_blks - active_tail :] = torch.arange(1, active_tail + 1, dtype=torch.int32, device=device)
    out1 = mod(x, positions, pool, bt, torch.tensor([T], dtype=torch.int32, device=device), is_prefill=True, cu_seqlens_q=torch.tensor([0, T], dtype=torch.int32, device=device))
    assert torch.equal(backing[0], torch.full_like(backing[0], canary_val)), "Negative OOB write!"
    assert_close("SWA sparse T=4035 prefill", out1, out_ref)

    x_dec = (torch.randn(1, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
    x_all = torch.cat([x, x_dec], dim=0)
    out_all_ref, _, _ = ref_inkling2_attention(x_all, x_all, x_all, torch.arange(T + 1, dtype=torch.int32, device=device), weights, num_heads=H_q, num_kv_heads=H_kv, is_local=True)
    out_dec = mod(x_dec, torch.tensor([T], dtype=torch.int32, device=device), pool, bt, torch.tensor([T + 1], dtype=torch.int32, device=device), is_prefill=False)
    assert_close("SWA sparse T=4035 decode", out_dec, out_all_ref[-1:])

    for prefix_len in (1024, 1056):
        q_len = 1600
        total_len = prefix_len + q_len
        x_full = (torch.randn(total_len, H, generator=g, device=device) * 0.5).to(torch.bfloat16)
        pos_full = torch.arange(total_len, dtype=torch.int32, device=device)
        ref_full, _, _ = ref_inkling2_attention(x_full, x_full, x_full, pos_full, weights, num_heads=H_q, num_kv_heads=H_kv, is_local=True)
        total_blks, pref_blks = (total_len + block_size - 1) // block_size, (prefix_len + block_size - 1) // block_size
        p_backing = make_paged_kv_pool(total_blks + 8, H_kv, block_size, D, device)
        p_backing.fill_(canary_val)
        p_pool = p_backing[1:]
        bt_pref = torch.full((1, pref_blks), -1, dtype=torch.int32, device=device)
        keep_pref = min(pref_blks, active_tail)
        bt_pref[0, pref_blks - keep_pref :] = torch.arange(1, keep_pref + 1, dtype=torch.int32, device=device)
        mod(x_full[:prefix_len], pos_full[:prefix_len], p_pool, bt_pref, torch.tensor([prefix_len], dtype=torch.int32, device=device), is_prefill=True, cu_seqlens_q=torch.tensor([0, prefix_len], dtype=torch.int32, device=device))
        bt_c2 = torch.full((1, total_blks), -1, dtype=torch.int32, device=device)
        bt_c2[0, :pref_blks] = bt_pref[0]
        next_blk = keep_pref + 1
        for b_idx in range(total_blks - active_tail, total_blks):
            if int(bt_c2[0, b_idx].item()) < 0:
                bt_c2[0, b_idx] = next_blk
                next_blk += 1
        out_c2 = mod(x_full[prefix_len:], pos_full[prefix_len:], p_pool, bt_c2, torch.tensor([total_len], dtype=torch.int32, device=device), is_prefill=True, cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=device))
        assert torch.equal(p_backing[0], torch.full_like(p_backing[0], canary_val)), f"OOB write prefix={prefix_len}"
        assert_close(f"SWA sparse prefix={prefix_len}", out_c2, ref_full[prefix_len:])


def main() -> None:
    device = _resolve_device(None)
    test_prefill_parity_matrix(device)
    test_chunked_prefill_prefix_cache_and_step_decode(device)
    test_cuda_graph_decode_capture_and_replays(device)
    test_swa_sparse_null_block_table_prefill_and_canary(device)


if __name__ == "__main__":
    main()
