# -*- coding: utf-8 -*-

import logging
import math
import random
from typing import List

import torch
import torch.nn.functional as F
from einops import repeat

from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating
from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s", force=True)


def recurrent_gated_delta_rule_ref(q, k, v, beta, g, scale=None, initial_state=None, output_final_state=False):
    q, k, v, beta, g = map(lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g])
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros(B, H, T, V, device=v.device, dtype=v.dtype)
    h = torch.zeros(B, H, K, V, device=v.device, dtype=v.dtype) if initial_state is None else initial_state
    q = q * (1 / (q.shape[-1] ** 0.5) if scale is None else scale)
    hs = []
    for i in range(T):
        b_q, b_k, b_v = q[:, :, i], k[:, :, i], v[:, :, i].clone()
        h = h.clone() * g[:, :, i].exp()[..., None, None]
        b_v = (b_v - (h.clone() * b_k[..., None]).sum(-2)) * beta[:, :, i][..., None]
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        if output_final_state:
            hs.append(h.detach().clone())
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)
    return o.transpose(1, 2).contiguous(), (torch.stack(hs, dim=1) if output_final_state else None)


def _run_fused_recurrent_continuous_batching(B, S, H, HV, D, scale, gate_norm, dtype, sequence_lengths=None, use_narrow_block_map=False):
    device = "cuda"
    torch.manual_seed(42)
    q = torch.randn(B, S, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, S, H, D, dtype=torch.float32, device=device)
    v = torch.randn(B, S, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, S, HV, dtype=dtype, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, S, HV, dtype=torch.float32, device=device)) / gate_norm
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    ref, ref_ht = recurrent_gated_delta_rule_ref(
        q=F.normalize(repeat(q, "b t h d -> b t (h g) d", g=HV // H), p=2, dim=-1).to(dtype),
        k=F.normalize(repeat(k, "b t h d -> b t (h g) d", g=HV // H), p=2, dim=-1).to(dtype),
        v=v, beta=beta, g=g, scale=scale, initial_state=h0.clone(), output_final_state=True,
    )
    seq_sz = 128
    sequence_lengths = sequence_lengths or [random.randint(10, 1024) for _ in range(B)]
    block_num = [math.ceil(sequence_lengths[i] / seq_sz) + (S - 1) for i in range(B)]
    tot_blk = sum(block_num) + 1
    bmap = torch.zeros([B, 2 if use_narrow_block_map else tot_blk], dtype=torch.int32)
    off = 1
    for i in range(B):
        bmap[i, : block_num[i]] = torch.arange(off, off + block_num[i], dtype=torch.int32)
        off += block_num[i]
    bmap = (bmap[:, :1] if use_narrow_block_map else bmap).to(device)
    ssm = torch.zeros(tot_blk, HV, D, D, dtype=torch.float32, device=device)
    for bs in range(B):
        ssm[int(bmap[bs, (sequence_lengths[bs] - 2) // seq_sz])] = h0[bs].transpose(-1, -2).contiguous()
    tri, _ = fused_recurrent_gated_delta_rule(
        q=q.reshape(B, S, H, D), k=k.reshape(B, S, H, D), v=v.reshape(B, S, HV, D),
        beta=beta.reshape(B, S, HV), g=g.reshape(B, S, HV), scale=scale, initial_state=ssm,
        block_map=bmap, sequence_lengths=torch.tensor(sequence_lengths, dtype=torch.int32, device=device),
        seq_size_per_block=seq_sz, use_qk_l2norm_in_kernel=True, inplace_final_state=True,
    )
    assert_close("o", ref.reshape(B, S, HV, D), tri.reshape(B, S, HV, D), 0.005)
    tri_ht = torch.zeros(B, S, HV, D, D, dtype=torch.float32, device=device)
    for bs in range(B):
        wb = (sequence_lengths[bs] - 1) // seq_sz
        for seq in range(S):
            tri_ht[bs, seq] = ssm[int(bmap[bs, wb + seq])].transpose(-1, -2)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    return tri.detach().clone(), ssm.detach().clone()


def test_fused_recurrent_narrow_block_map_view():
    kw = dict(B=4, S=1, H=16, HV=32, D=128, scale=1, gate_norm=0.1, dtype=torch.bfloat16, sequence_lengths=[10, 11, 12, 13])
    o1, c1 = _run_fused_recurrent_continuous_batching(**kw)
    o2, c2 = _run_fused_recurrent_continuous_batching(**kw, use_narrow_block_map=True)
    assert_close("narrow output", o1, o2, 0.0)
    assert_close("narrow cache", c1, c2, 0.0)


def test_fused_recurrent_cuda_graph_padding_and_dummy_page():
    device, dtype, valid_b, graph_b, seqlen, h, hv, dim, seq_sz = "cuda", torch.bfloat16, 3, 4, 8, 2, 2, 32, 64
    lens = [130, 193, 257]
    torch.manual_seed(23)
    q, v = torch.randn(graph_b, seqlen, h, dim, dtype=dtype, device=device), torch.randn(graph_b, seqlen, hv, dim, dtype=dtype, device=device)
    k, beta = torch.randn_like(q), torch.rand(graph_b, seqlen, hv, dtype=dtype, device=device)
    g = F.logsigmoid(torch.rand(graph_b, seqlen, hv, dtype=torch.float32, device=device))
    bmap, nxt = torch.zeros(graph_b, 16, dtype=torch.int32, device=device), 1
    for r, sl in enumerate(lens):
        bc = math.ceil(sl / seq_sz) + seqlen
        bmap[r, :bc] = torch.arange(nxt, nxt + bc, dtype=torch.int32, device=device)
        nxt += bc
    vc = torch.randn(nxt, hv, dim, dim, dtype=torch.float32, device=device)
    pc = vc.clone()
    vo, _ = fused_recurrent_gated_delta_rule(q=q[:valid_b], k=k[:valid_b], v=v[:valid_b], beta=beta[:valid_b], g=g[:valid_b], initial_state=vc, block_map=bmap[:valid_b], sequence_lengths=torch.tensor(lens, dtype=torch.int32, device=device), seq_size_per_block=seq_sz, use_qk_l2norm_in_kernel=True, inplace_final_state=True)
    po, _ = fused_recurrent_gated_delta_rule(q=q, k=k, v=v, beta=beta, g=g, initial_state=pc, block_map=bmap, sequence_lengths=torch.tensor(lens + [0], dtype=torch.int32, device=device), seq_size_per_block=seq_sz, use_qk_l2norm_in_kernel=True, inplace_final_state=True)
    torch.cuda.synchronize()
    assert_close("padding output", vo, po[:valid_b], 0.0)
    assert_close("padding cache", vc, pc, 0.0)
    assert_close("padding row zero", po[valid_b:], torch.zeros_like(po[valid_b:]), 0.0)

    # Dummy page 0 must zero output and never touch cache under CUDAGraph
    from unittest import mock

    B, T, H, HV, D = 7, 4, 8, 24, 128
    dq, dv = torch.randn(B, T, H, D, device=device, dtype=dtype), torch.randn(B, T, HV, D, device=device, dtype=dtype)
    dk, dg, db = torch.randn_like(dq), -torch.ones(B, T, HV, device=device), torch.ones(B, T, HV, device=device, dtype=dtype) * 0.5
    state = torch.randn(2, HV, D, D, device=device)
    before, blk0, dlen = state.clone(), torch.zeros(B, 64, device=device, dtype=torch.int32), torch.full((B,), 8191, device=device, dtype=torch.int32)
    orig_ne = torch.Tensor.new_empty

    def poisoned(t, *a, **kw):
        v_t = orig_ne(t, *a, **kw)
        v_t.fill_(float("nan"))
        return v_t

    with mock.patch.object(torch.Tensor, "new_empty", poisoned):
        got, _ = fused_recurrent_gated_delta_rule(dq, dk, dv, dg, db, initial_state=state, block_map=blk0, seq_size_per_block=128, sequence_lengths=dlen, use_qk_l2norm_in_kernel=True)
    assert_close("dummy output", got, torch.zeros_like(got), 0.0)
    assert_close("dummy cache", state, before, 0.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rep, _ = fused_recurrent_gated_delta_rule(dq, dk, dv, dg, db, initial_state=state, block_map=blk0, seq_size_per_block=128, sequence_lengths=dlen, use_qk_l2norm_in_kernel=True)
    graph.replay()
    torch.cuda.synchronize()
    assert_close("dummy cg output", rep, torch.zeros_like(rep), 0.0)
    assert_close("dummy cg cache", state, before, 0.0)


def test_fused_recurrent_qwen35_fused_gating_and_mtp_states():
    torch.manual_seed(2026)
    device, H, HV, D, seq_sz = "cuda", 16, 48, 128, 2048
    A_log = torch.empty(HV, dtype=torch.float32, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.1
    for ssm_dtype in (torch.float32, torch.bfloat16):
        for T, N in ((1, 4), (1, 26), (5, 8)):
            q = torch.randn(N, T, H, D, dtype=torch.bfloat16, device=device) * 0.2
            k = torch.randn(N, T, H, D, dtype=torch.bfloat16, device=device) * 0.2
            v = torch.randn(N, T, HV, D, dtype=torch.bfloat16, device=device) * 0.2
            a = torch.randn(N, T, HV, dtype=torch.bfloat16, device=device) * 0.2
            b = torch.randn(N, T, HV, dtype=torch.bfloat16, device=device) * 0.2
            slots = 1 + T
            bmap = torch.arange(1, N * slots + 1, dtype=torch.int32, device=device).view(N, slots)
            lens = [100] * N
            lens[0], lens[1], lens[2] = 1, 2048, 0
            bmap[3, :] = 0
            seq_t = torch.tensor(lens, dtype=torch.int32, device=device)
            s_seed = torch.randn(N * slots + 4, HV, D, D, dtype=ssm_dtype, device=device) * 0.1
            s_un, s_fu = s_seed.clone(), s_seed.clone()
            g_ref, b_ref = fused_gdn_gating(A_log, a.view(N * T, HV), b.view(N * T, HV), dt_bias)
            o_un, _ = fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g_ref.view(N, T, HV), beta=b_ref.view(N, T, HV), initial_state=s_un, inplace_final_state=True, block_map=bmap, seq_size_per_block=seq_sz, sequence_lengths=seq_t, use_qk_l2norm_in_kernel=True)
            o_fu, _ = fused_recurrent_gated_delta_rule(q=q, k=k, v=v, A_log=A_log, a=a, b=b, dt_bias=dt_bias, initial_state=s_fu, inplace_final_state=True, block_map=bmap, seq_size_per_block=seq_sz, sequence_lengths=seq_t, use_qk_l2norm_in_kernel=True)
            torch.cuda.synchronize()
            assert_close(f"o T={T} N={N} {ssm_dtype}", o_un, o_fu, 1e-4, err_atol=1e-4)
            assert_close(f"ssm T={T} N={N} {ssm_dtype}", s_un, s_fu, 1e-4, err_atol=1e-4)
            if ssm_dtype == torch.float32 and N > 4:
                idx = N - 1
                h_init = s_seed[int(bmap[idx, 0].item()) : int(bmap[idx, 0].item()) + 1].transpose(2, 3)
                o_ref_s, hs_ref = recurrent_gated_delta_rule_ref(
                    q=F.normalize(q[idx : idx + 1].float(), p=2, dim=-1).repeat_interleave(HV // H, dim=2),
                    k=F.normalize(k[idx : idx + 1].float(), p=2, dim=-1).repeat_interleave(HV // H, dim=2),
                    v=v[idx : idx + 1], beta=b_ref.view(N, T, HV)[idx : idx + 1].float(), g=g_ref.view(N, T, HV)[idx : idx + 1].float(),
                    scale=D**-0.5, initial_state=h_init.clone(), output_final_state=True,
                )
                assert_close("ref o", o_ref_s.squeeze(0).to(o_fu.dtype), o_fu[idx], 1e-3, err_atol=1e-3)
                for step in range(1, T + 1):
                    assert_close(f"ref state step={step}", hs_ref[0, step - 1].transpose(1, 2), s_fu[int(bmap[idx, step - 1].item())], 1e-4, err_atol=1e-4)


if __name__ == "__main__":
    for bs in (1, 4, 16, 32):
        for seq in (1, 2, 5):
            _run_fused_recurrent_continuous_batching(bs, seq, 16, 32, 128, 1, 0.1, torch.bfloat16)
    _run_fused_recurrent_continuous_batching(24, 5, 16, 48, 128, 1, 0.1, torch.bfloat16)
    test_fused_recurrent_narrow_block_map_view()
    test_fused_recurrent_cuda_graph_padding_and_dummy_page()
    test_fused_recurrent_qwen35_fused_gating_and_mtp_states()
