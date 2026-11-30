# -*- coding: utf-8 -*-

import logging
import math
import os
import random
import statistics
import sys
from typing import List

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating
from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

logging.basicConfig(
    level="INFO",
    format="[process-%(process)d][%(name)s][%(asctime)s.%(msecs)03d][%(filename)s:%(funcName)s():%(lineno)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)


def recurrent_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
):
    q, k, v, beta, g = map(
        lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g]
    )
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros(B, H, T, V).to(v)
    h = torch.zeros(B, H, K, V).to(v)
    if initial_state is not None:
        h = initial_state
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale
    hs = []
    for i in range(T):
        b_q = q[:, :, i]
        b_k = k[:, :, i]
        b_v = v[:, :, i].clone()
        h = h.clone() * g[:, :, i].exp()[..., None, None]
        b_beta = beta[:, :, i]
        b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
        b_v = b_v * b_beta[..., None]
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        hs.append(h.detach().clone())
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)
    if not output_final_state:
        hs = None
    else:
        hs = torch.stack(hs, dim=1)
    o = o.transpose(1, 2).contiguous()
    return o, hs


def _run_fused_recurrent_continuous_batching(
    B: int,
    S: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
    sequence_lengths: List[int] = None,
    use_narrow_block_map: bool = False,
):
    device = "cuda"
    torch.manual_seed(42)
    q = torch.randn(B, S, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, S, H, D, dtype=torch.float32, device=device)
    v = torch.randn(B, S, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, S, HV, dtype=dtype, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, S, HV, dtype=torch.float32, device=device))
    g = g / gate_logit_normalizer
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    q, k, v, beta, g, h0 = map(
        lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0)
    )
    ref, ref_ht = recurrent_gated_delta_rule_ref(
        q=F.normalize(
            repeat(q.clone(), "b t h d -> b t (h g) d", g=HV // H), p=2, dim=-1
        ).to(dtype),
        k=F.normalize(
            repeat(k.clone(), "b t h d -> b t (h g) d", g=HV // H), p=2, dim=-1
        ).to(dtype),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )

    seq_size_per_block = 128
    sequence_lengths = sequence_lengths or [random.randint(10, 1024) for _ in range(B)]
    block_num = [
        math.ceil(sequence_lengths[i] / seq_size_per_block) + (S - 1) for i in range(B)
    ]
    total_block_num = sum(block_num) + 1
    block_map_width = 2 if use_narrow_block_map else total_block_num
    block_map = torch.zeros([B, block_map_width], dtype=torch.int32)
    offset = 1
    for i in range(B):
        # start from 1 to avoid treated as padding batch in kernel
        block_map[i, : block_num[i]] = torch.arange(
            offset, offset + block_num[i], dtype=torch.int32
        )
        offset += block_num[i]
    block_map = block_map.to(device)
    if use_narrow_block_map:
        # Preserve the production shape while retaining the padded row stride.
        # The kernel must use stride(0), not shape[1], to address this view.
        block_map = block_map[:, :1]
    load_block_offset = [(x - 2) // seq_size_per_block for x in sequence_lengths]
    # ssm_cache is the kernel's V-first (..., V, K) cache (see refactor commit
    # 5f271c1b). h0 above comes from recurrent_gated_delta_rule_ref which still
    # uses the FLA-style K-first (..., K, V) convention, so transpose at the
    # boundary when seeding the cache.
    ssm_cache = torch.zeros(
        total_block_num, HV, D, D, dtype=torch.float32, device=device
    )
    for bs in range(B):
        ssm_cache[int(block_map[bs, load_block_offset[bs]])] = (
            h0[bs].transpose(-1, -2).contiguous()
        )

    sequence_lengths_t = torch.tensor(
        sequence_lengths, dtype=torch.int32, device=device
    )
    tri, _ = fused_recurrent_gated_delta_rule(
        q=q.clone().reshape(B, S, H, D),
        k=k.clone().reshape(B, S, H, D),
        v=v.clone().reshape(B, S, HV, D),
        beta=beta.clone().reshape(B, S, HV),
        g=g.clone().reshape(B, S, HV),
        scale=scale,
        initial_state=ssm_cache,
        block_map=block_map,
        sequence_lengths=sequence_lengths_t,
        seq_size_per_block=seq_size_per_block,
        use_qk_l2norm_in_kernel=True,
        inplace_final_state=True,
    )
    assert_close("o", ref.reshape(B, S, HV, D), tri.reshape(B, S, HV, D), 0.005)
    write_block_offset = [(x - 1) // seq_size_per_block for x in sequence_lengths]
    tri_ht = torch.zeros(B, S, HV, D, D, dtype=torch.float32, device=device)
    for bs in range(B):
        for seq in range(S):
            # ssm_cache is V-first (V, K); transpose back to K-first before
            # comparing with the reference ht.
            tri_ht[bs, seq] = ssm_cache[
                int(block_map[bs, write_block_offset[bs] + seq])
            ].transpose(-1, -2)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    return tri.detach().clone(), ssm_cache.detach().clone()


def test_fused_recurrent_narrow_block_map_view():
    kwargs = dict(
        B=4,
        S=1,
        H=16,
        HV=32,
        D=128,
        scale=1,
        gate_logit_normalizer=0.1,
        dtype=torch.bfloat16,
        sequence_lengths=[10, 11, 12, 13],
    )
    contiguous_output, contiguous_cache = _run_fused_recurrent_continuous_batching(
        **kwargs
    )
    narrow_output, narrow_cache = _run_fused_recurrent_continuous_batching(
        **kwargs, use_narrow_block_map=True
    )
    assert_close("narrow output", contiguous_output, narrow_output, 0.0)
    assert_close("narrow cache", contiguous_cache, narrow_cache, 0.0)


def test_fused_recurrent_cuda_graph_padding_row_does_not_touch_cache():
    device = "cuda"
    dtype = torch.bfloat16
    valid_batch = 3
    graph_batch = 4
    seqlen = 8
    heads = 2
    value_heads = 2
    dim = 32
    seq_size_per_block = 64
    sequence_lengths = [130, 193, 257]

    torch.manual_seed(23)
    q = torch.randn(graph_batch, seqlen, heads, dim, dtype=dtype, device=device)
    k = torch.randn_like(q)
    v = torch.randn(graph_batch, seqlen, value_heads, dim, dtype=dtype, device=device)
    beta = torch.rand(graph_batch, seqlen, value_heads, dtype=dtype, device=device)
    g = F.logsigmoid(
        torch.rand(
            graph_batch,
            seqlen,
            value_heads,
            dtype=torch.float32,
            device=device,
        )
    )

    block_map = torch.zeros(graph_batch, 16, dtype=torch.int32, device=device)
    next_block = 1
    for row, sequence_length in enumerate(sequence_lengths):
        block_count = math.ceil(sequence_length / seq_size_per_block) + seqlen
        block_map[row, :block_count] = torch.arange(
            next_block,
            next_block + block_count,
            dtype=torch.int32,
            device=device,
        )
        next_block += block_count

    cache_seed = torch.randn(
        next_block,
        value_heads,
        dim,
        dim,
        dtype=torch.float32,
        device=device,
    )
    valid_cache = cache_seed.clone()
    padded_cache = cache_seed.clone()

    valid_out, _ = fused_recurrent_gated_delta_rule(
        q=q[:valid_batch],
        k=k[:valid_batch],
        v=v[:valid_batch],
        beta=beta[:valid_batch],
        g=g[:valid_batch],
        initial_state=valid_cache,
        block_map=block_map[:valid_batch],
        sequence_lengths=torch.tensor(
            sequence_lengths, dtype=torch.int32, device=device
        ),
        seq_size_per_block=seq_size_per_block,
        use_qk_l2norm_in_kernel=True,
        inplace_final_state=True,
    )
    padded_out, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        beta=beta,
        g=g,
        initial_state=padded_cache,
        block_map=block_map,
        sequence_lengths=torch.tensor(
            sequence_lengths + [0], dtype=torch.int32, device=device
        ),
        seq_size_per_block=seq_size_per_block,
        use_qk_l2norm_in_kernel=True,
        inplace_final_state=True,
    )
    torch.cuda.synchronize()

    assert_close("padding output", valid_out, padded_out[:valid_batch], 0.0)
    assert_close("padding cache", valid_cache, padded_cache, 0.0)
    assert_close(
        "padding row initialized",
        padded_out[valid_batch:],
        torch.zeros_like(padded_out[valid_batch:]),
        0.0,
    )


def test_fused_recurrent_dummy_page_output_is_initialized():
    from unittest import mock

    B, T, H, HV, D = 7, 4, 8, 24, 128
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.bfloat16)
    g = -torch.ones(B, T, HV, device="cuda")
    beta = torch.ones(B, T, HV, device="cuda", dtype=torch.bfloat16) * 0.5
    state = torch.randn(2, HV, D, D, device="cuda")
    before = state.clone()
    blocks = torch.zeros(B, 64, device="cuda", dtype=torch.int32)
    lengths = torch.full((B,), 8191, device="cuda", dtype=torch.int32)
    original = torch.Tensor.new_empty

    def poisoned(tensor, *args, **kwargs):
        value = original(tensor, *args, **kwargs)
        value.fill_(float("nan"))
        return value

    with mock.patch.object(torch.Tensor, "new_empty", poisoned):
        got, _ = fused_recurrent_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            block_map=blocks,
            seq_size_per_block=128,
            sequence_lengths=lengths,
            use_qk_l2norm_in_kernel=True,
        )
    torch.cuda.synchronize()
    assert_close("dummy output initialized", got, torch.zeros_like(got), 0.0)
    assert_close("dummy cache untouched", state, before, 0.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed, _ = fused_recurrent_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            block_map=blocks,
            seq_size_per_block=128,
            sequence_lengths=lengths,
            use_qk_l2norm_in_kernel=True,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert_close(
        "dummy graph output initialized", replayed, torch.zeros_like(replayed), 0.0
    )
    assert_close("dummy graph cache untouched", state, before, 0.0)


def _make_seq_block_map(
    sequence_lengths: List[int],
    T: int,
    seq_size_per_block: int,
    device: str = "cuda",
    extra_cols: int = 0,
) -> tuple[torch.Tensor, int]:
    """Allocate 1-based block IDs per sequence covering read + T write offsets."""
    cols_needed = []
    for seq_len in sequence_lengths:
        if seq_len <= 0:
            cols_needed.append(1)
        else:
            write_base = (seq_len - 1) // seq_size_per_block
            cols_needed.append(write_base + max(T, 1))
    max_cols = max(cols_needed) + extra_cols
    block_map = torch.zeros(
        (len(sequence_lengths), max_cols), dtype=torch.int32, device=device
    )
    next_block = 1
    for i, seq_len in enumerate(sequence_lengths):
        if seq_len <= 0:
            continue
        # Ensure distinct write blocks if T > 1, and handle read_block == write_block vs != write_block
        read_off = (seq_len - 2) // seq_size_per_block if seq_len >= 2 else 0
        write_base = (seq_len - 1) // seq_size_per_block
        end_off = write_base + T
        count = end_off - read_off
        ids = torch.arange(
            next_block, next_block + count, dtype=torch.int32, device=device
        )
        block_map[i, read_off:end_off] = ids
        next_block += count
    return block_map, next_block


def test_fused_recurrent_with_fused_gating():
    device = "cuda"
    dtype = torch.bfloat16
    H, HV, D = 16, 48, 128
    seq_size_per_block = 2048
    torch.manual_seed(123)

    A_log = torch.empty(HV, dtype=torch.float32, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=dtype, device=device) * 0.1

    base_lengths = [0, 1, 2047, 2048, 2049, 4096, 4097, 17]
    for ssm_dtype in (torch.float32, torch.bfloat16):
        for T in (1, 5):
            for N in (1, 3, 8, 16, 32):
                lengths = [
                    base_lengths[(i * 3 + T) % len(base_lengths)] for i in range(N)
                ]
                # Guarantee at least one 0, 1, 2047, 2048, 2049 when N >= 5
                if N >= 5:
                    lengths[:5] = [0, 1, 2047, 2048, 2049]
                block_map, total_blocks = _make_seq_block_map(
                    lengths, T, seq_size_per_block, device=device
                )
                # Inject a dummy page (read_block_id == 0) on row 1 if N >= 8
                if N >= 8:
                    block_map[5, :] = 0

                q = torch.randn(N, T, H, D, dtype=dtype, device=device) * 0.2
                k = torch.randn(N, T, H, D, dtype=dtype, device=device) * 0.2
                v = torch.randn(N, T, HV, D, dtype=dtype, device=device) * 0.2

                # Strided (a, b) mimicking fused qkvz+ba projection slice
                backing_ba = (
                    torch.randn(N * T, 256 + 2 * HV, dtype=dtype, device=device) * 0.2
                )
                b, a = torch.split(backing_ba[:, 256:], [HV, HV], dim=1)

                state_seed = (
                    torch.randn(total_blocks, HV, D, D, dtype=ssm_dtype, device=device)
                    * 0.1
                )
                state_unfused = state_seed.clone()
                state_fused = state_seed.clone()
                seq_t = torch.tensor(lengths, dtype=torch.int32, device=device)

                g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
                g = g.view(N, T, HV)
                beta = beta.view(N, T, HV)
                out_unfused, _ = fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=state_unfused,
                    inplace_final_state=True,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )

                out_fused, _ = fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    A_log=A_log,
                    a=a,
                    b=b,
                    dt_bias=dt_bias,
                    initial_state=state_fused,
                    inplace_final_state=True,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )
                torch.cuda.synchronize()

                assert_close(
                    f"fused_gating_recurrent o T={T} N={N} {ssm_dtype}",
                    out_unfused,
                    out_fused,
                    1e-4,
                    err_atol=1e-4,
                )
                assert_close(
                    f"fused_gating_recurrent ssm T={T} N={N} {ssm_dtype}",
                    state_unfused,
                    state_fused,
                    1e-4,
                    err_atol=1e-4,
                )

                # Also verify 3D [N, T, HV] (a, b) input
                state_fused_3d = state_seed.clone()
                out_fused_3d, _ = fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    A_log=A_log,
                    a=a.view(N, T, HV),
                    b=b.view(N, T, HV),
                    dt_bias=dt_bias,
                    initial_state=state_fused_3d,
                    inplace_final_state=True,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(out_fused_3d, out_fused, rtol=0, atol=0)
                torch.testing.assert_close(state_fused_3d, state_fused, rtol=0, atol=0)


def test_fused_recurrent_qwen38_mtp_states_and_evict_thresholds():
    """Verify Qwen3.8-27B shapes (H=16, HV=48, D=128) across BV/STATIC_T/evict thresholds."""
    torch.manual_seed(2026)
    device = "cuda"
    H, HV, D = 16, 48, 128
    seq_size_per_block = 2048
    A_log = torch.empty(HV, dtype=torch.float32, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.1

    for ssm_dtype in (torch.float32, torch.bfloat16):
        # Cover T=1 (STATIC_T=1) & T=5 (MTP K=4 verify), below and above evict_first L2 cutoffs
        for T, batch_sizes in ((1, (4, 16, 26, 32)), (5, (4, 8, 26))):
            for N in batch_sizes:
                q = torch.randn(N, T, H, D, dtype=torch.bfloat16, device=device) * 0.2
                k = torch.randn(N, T, H, D, dtype=torch.bfloat16, device=device) * 0.2
                v = torch.randn(N, T, HV, D, dtype=torch.bfloat16, device=device) * 0.2
                a = torch.randn(N, T, HV, dtype=torch.bfloat16, device=device) * 0.2
                b = torch.randn(N, T, HV, dtype=torch.bfloat16, device=device) * 0.2

                slots_per_req = 1 + T
                total_blocks = N * slots_per_req + 4
                block_map = torch.arange(
                    1, N * slots_per_req + 1, dtype=torch.int32, device=device
                ).view(N, slots_per_req)
                seq_lengths = [100] * N
                if N >= 4:
                    # Include prefix block=1 write, dummy page 0 skip, and empty padding row
                    seq_lengths[0] = 1
                    seq_lengths[1] = 2048
                    seq_lengths[2] = 0
                    block_map[3, :] = 0
                seq_t = torch.tensor(seq_lengths, dtype=torch.int32, device=device)

                state_seed = (
                    torch.randn(total_blocks, HV, D, D, dtype=ssm_dtype, device=device)
                    * 0.1
                )
                state_unfused = state_seed.clone()
                state_fused = state_seed.clone()

                g_ref, beta_ref = fused_gdn_gating(
                    A_log, a.view(N * T, HV), b.view(N * T, HV), dt_bias
                )
                out_unfused, _ = fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g_ref.view(N, T, HV),
                    beta=beta_ref.view(N, T, HV),
                    initial_state=state_unfused,
                    inplace_final_state=True,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )
                out_fused, _ = fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    A_log=A_log,
                    a=a,
                    b=b,
                    dt_bias=dt_bias,
                    initial_state=state_fused,
                    inplace_final_state=True,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )
                torch.cuda.synchronize()

                assert_close(
                    f"qwen38 o T={T} N={N} {ssm_dtype}",
                    out_unfused,
                    out_fused,
                    1e-4,
                    err_atol=1e-4,
                )
                assert_close(
                    f"qwen38 ssm T={T} N={N} {ssm_dtype}",
                    state_unfused,
                    state_fused,
                    1e-4,
                    err_atol=1e-4,
                )

                # Verify against exact PyTorch FP32 reference for active requests
                if ssm_dtype == torch.float32:
                    g_f = g_ref.view(N, T, HV).float()
                    b_f = beta_ref.view(N, T, HV).float()
                    q_n = F.normalize(q.float(), p=2, dim=-1).repeat_interleave(
                        HV // H, dim=2
                    )
                    k_n = F.normalize(k.float(), p=2, dim=-1).repeat_interleave(
                        HV // H, dim=2
                    )
                    # Check normal request slot N-1 (all written step states for T=5 verify)
                    idx = N - 1 if N > 4 else 0
                    if seq_lengths[idx] >= 2 and N > 4:
                        read_blk = int(block_map[idx, 0].item())
                        h_init = state_seed[read_blk : read_blk + 1].transpose(2, 3)
                        o_ref_s, hs_ref = recurrent_gated_delta_rule_ref(
                            q=q_n[idx : idx + 1],
                            k=k_n[idx : idx + 1],
                            v=v[idx : idx + 1],
                            beta=b_f[idx : idx + 1],
                            g=g_f[idx : idx + 1],
                            scale=D**-0.5,
                            initial_state=h_init.clone(),
                            output_final_state=True,
                        )
                        assert_close(
                            f"qwen38 ref o T={T} N={N}",
                            o_ref_s.squeeze(0).to(out_fused.dtype),
                            out_fused[idx],
                            1e-3,
                            err_atol=1e-3,
                        )
                        for step in range(1, T + 1):
                            w_blk = int(block_map[idx, step - 1].item())
                            assert_close(
                                f"qwen38 ref state step={step} T={T} N={N}",
                                hs_ref[0, step - 1].transpose(1, 2),
                                state_fused[w_blk],
                                1e-4,
                                err_atol=1e-4,
                            )


def test_fused_recurrent_qwen38_multi_token_bv16_and_evict():
    """Verify Qwen3.8 multi-token shapes across BV=16 band and evict threshold."""
    torch.manual_seed(2027)
    device = "cuda"
    H, HV, D = 16, 48, 128
    seq_size_per_block = 2048
    A_log = torch.empty(HV, dtype=torch.float32, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.1

    for T in (4, 7, 9, 11):
        for N in (1, 2, 4, 8):
            q = torch.randn(N, T, H, D, dtype=torch.bfloat16, device=device) * 0.2
            k = torch.randn(N, T, H, D, dtype=torch.bfloat16, device=device) * 0.2
            v = torch.randn(N, T, HV, D, dtype=torch.bfloat16, device=device) * 0.2
            a = torch.randn(N, T, HV, dtype=torch.bfloat16, device=device) * 0.2
            b = torch.randn(N, T, HV, dtype=torch.bfloat16, device=device) * 0.2

            slots_per_req = 1 + T
            total_blocks = N * slots_per_req + 4
            block_map = torch.arange(
                1, N * slots_per_req + 1, dtype=torch.int32, device=device
            ).view(N, slots_per_req)
            seq_t = torch.full((N,), 100, dtype=torch.int32, device=device)
            state_seed = (
                torch.randn(total_blocks, HV, D, D, dtype=torch.float32, device=device)
                * 0.1
            )
            state_fused = state_seed.clone()
            state_unfused = state_seed.clone()

            g_ref, beta_ref = fused_gdn_gating(
                A_log, a.view(N * T, HV), b.view(N * T, HV), dt_bias
            )
            out_unfused, _ = fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g_ref.view(N, T, HV),
                beta=beta_ref.view(N, T, HV),
                initial_state=state_unfused,
                inplace_final_state=True,
                block_map=block_map,
                seq_size_per_block=seq_size_per_block,
                sequence_lengths=seq_t,
                use_qk_l2norm_in_kernel=True,
            )
            out_fused, _ = fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                A_log=A_log,
                a=a,
                b=b,
                dt_bias=dt_bias,
                initial_state=state_fused,
                inplace_final_state=True,
                block_map=block_map,
                seq_size_per_block=seq_size_per_block,
                sequence_lengths=seq_t,
                use_qk_l2norm_in_kernel=True,
            )
            torch.cuda.synchronize()
            assert_close(
                f"qwen38 mt bv16 o T={T} N={N}",
                out_unfused,
                out_fused,
                1e-4,
                err_atol=1e-4,
            )
            assert_close(
                f"qwen38 mt bv16 ssm T={T} N={N}",
                state_unfused,
                state_fused,
                1e-4,
                err_atol=1e-4,
            )

            q_n = F.normalize(q.float(), p=2, dim=-1).repeat_interleave(HV // H, dim=2)
            k_n = F.normalize(k.float(), p=2, dim=-1).repeat_interleave(HV // H, dim=2)
            read_blk = int(block_map[0, 0].item())
            o_ref_s, hs_ref = recurrent_gated_delta_rule_ref(
                q=q_n[:1],
                k=k_n[:1],
                v=v[:1],
                beta=beta_ref.view(N, T, HV).float()[:1],
                g=g_ref.view(N, T, HV).float()[:1],
                scale=D**-0.5,
                initial_state=state_seed[read_blk : read_blk + 1]
                .transpose(2, 3)
                .clone(),
                output_final_state=True,
            )
            assert_close(
                f"qwen38 mt ref o T={T} N={N}",
                o_ref_s.squeeze(0).to(out_fused.dtype),
                out_fused[0],
                1e-3,
                err_atol=1e-3,
            )
            for step in range(1, T + 1):
                w_blk = int(block_map[0, step - 1].item())
                assert_close(
                    f"qwen38 mt ref state step={step} T={T} N={N}",
                    hs_ref[0, step - 1].transpose(1, 2),
                    state_fused[w_blk],
                    1e-4,
                    err_atol=1e-4,
                )


def test_fused_recurrent_qwen38_k8_to_k15_parity_and_cudagraph():
    """Verify Qwen3.8-27B K=8..15 configs across SM10x BV/maxnreg/launcher paths."""
    torch.manual_seed(2028)
    device = "cuda"
    H, HV, K = 16, 48, 128
    seq_size_per_block = 64
    A_log = torch.empty(HV, dtype=torch.bfloat16, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.1

    for state_dtype in (torch.float32, torch.bfloat16):
        for N in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12):
            for T in (1, 9, 11, 13):
                mixed_qkv = (
                    torch.randn(
                        N, T, H * K * 2 + HV * K, dtype=torch.bfloat16, device=device
                    )
                    * 0.2
                )
                q, k, v = torch.split(
                    mixed_qkv.view(N, T, H * 2 + HV, K), [H, H, HV], dim=2
                )
                ba_backing = (
                    torch.randn(
                        N * T, 256 + 2 * HV, dtype=torch.bfloat16, device=device
                    )
                    * 0.2
                )
                b, a = torch.split(ba_backing[:, 256:], [HV, HV], dim=1)
                slots_per_req = 4 + T
                total_blocks = N * slots_per_req + 4
                block_map = torch.arange(
                    1, N * slots_per_req + 1, dtype=torch.int32, device=device
                ).view(N, slots_per_req)
                seq_t = torch.full((N,), 128, dtype=torch.int32, device=device)
                state_seed = (
                    torch.randn(
                        total_blocks, HV, K, K, dtype=state_dtype, device=device
                    )
                    * 0.1
                )

                state_inf = state_seed.clone()
                state_grad = state_seed.clone()
                with torch.inference_mode():
                    out_inf, _ = fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                        initial_state=state_inf,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=seq_t,
                        use_qk_l2norm_in_kernel=True,
                    )
                with torch.enable_grad():
                    out_grad, _ = fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                        initial_state=state_grad,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=seq_t,
                        use_qk_l2norm_in_kernel=True,
                    )
                torch.cuda.synchronize()
                torch.testing.assert_close(out_inf, out_grad, rtol=0.0, atol=0.0)
                torch.testing.assert_close(state_inf, state_grad, rtol=0.0, atol=0.0)

                # Reference check on all written intermediate state blocks (steps 0..T-1)
                g_ref, beta_ref = fused_gdn_gating(A_log, a, b, dt_bias)
                q_n = F.normalize(q.float(), p=2, dim=-1).repeat_interleave(
                    HV // H, dim=2
                )
                k_n = F.normalize(k.float(), p=2, dim=-1).repeat_interleave(
                    HV // H, dim=2
                )
                wb_off = (128 - 1) // seq_size_per_block
                read_blk = int(block_map[0, (128 - 2) // seq_size_per_block].item())
                o_ref_s, hs_ref = recurrent_gated_delta_rule_ref(
                    q=q_n[:1],
                    k=k_n[:1],
                    v=v[:1],
                    beta=beta_ref.view(N, T, HV).float()[:1],
                    g=g_ref.view(N, T, HV).float()[:1],
                    scale=K**-0.5,
                    initial_state=state_seed[read_blk : read_blk + 1]
                    .float()
                    .transpose(2, 3)
                    .clone(),
                    output_final_state=True,
                )
                o_ref_0 = o_ref_s.squeeze(0).to(out_inf.dtype)
                o_cos = F.cosine_similarity(
                    out_inf[0].float().reshape(-1),
                    o_ref_0.float().reshape(-1),
                    dim=0,
                ).item()
                assert o_cos > 0.99999, f"o_cos={o_cos} at N={N} T={T} {state_dtype}"
                o_tol = 1e-3 if state_dtype == torch.float32 else 2e-3
                assert (out_inf[0].float() - o_ref_0.float()).abs().max().item() < o_tol
                for step in range(T):
                    w_blk = int(block_map[0, wb_off + step].item())
                    s_ref = hs_ref[0, step].transpose(1, 2).to(state_dtype)
                    s_diff = (
                        (state_inf[w_blk].float() - s_ref.float()).abs().max().item()
                    )
                    s_cos = F.cosine_similarity(
                        state_inf[w_blk].float().reshape(-1),
                        s_ref.float().reshape(-1),
                        dim=0,
                    ).item()
                    assert (
                        s_diff < o_tol and s_cos > 0.99999
                    ), f"step={step} diff={s_diff} cos={s_cos} N={N} T={T} {state_dtype}"

        # CUDA Graph capture/replay verification on BV/maxnreg-tuned shapes
        N_cg, T_cg = (4, 11) if state_dtype == torch.float32 else (6, 11)
        q_cg = torch.randn(N_cg, T_cg, H, K, dtype=torch.bfloat16, device=device) * 0.2
        k_cg = torch.randn(N_cg, T_cg, H, K, dtype=torch.bfloat16, device=device) * 0.2
        v_cg = torch.randn(N_cg, T_cg, HV, K, dtype=torch.bfloat16, device=device) * 0.2
        a_cg = torch.randn(N_cg, T_cg, HV, dtype=torch.bfloat16, device=device) * 0.2
        b_cg = torch.randn(N_cg, T_cg, HV, dtype=torch.bfloat16, device=device) * 0.2
        bmap_cg = torch.arange(
            1, N_cg * (4 + T_cg) + 1, dtype=torch.int32, device=device
        ).view(N_cg, 4 + T_cg)
        sl_cg = torch.full((N_cg,), 128, dtype=torch.int32, device=device)
        st_seed = (
            torch.randn(
                N_cg * (4 + T_cg) + 4, HV, K, K, dtype=state_dtype, device=device
            )
            * 0.1
        )
        st_eager = st_seed.clone()
        st_graph = st_seed.clone()
        with torch.inference_mode():
            out_eager, _ = fused_recurrent_gated_delta_rule(
                q=q_cg,
                k=k_cg,
                v=v_cg,
                A_log=A_log,
                a=a_cg,
                b=b_cg,
                dt_bias=dt_bias,
                initial_state=st_eager,
                inplace_final_state=True,
                block_map=bmap_cg,
                seq_size_per_block=seq_size_per_block,
                sequence_lengths=sl_cg,
                use_qk_l2norm_in_kernel=True,
            )
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                out_graph, _ = fused_recurrent_gated_delta_rule(
                    q=q_cg,
                    k=k_cg,
                    v=v_cg,
                    A_log=A_log,
                    a=a_cg,
                    b=b_cg,
                    dt_bias=dt_bias,
                    initial_state=st_graph,
                    inplace_final_state=True,
                    block_map=bmap_cg,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=sl_cg,
                    use_qk_l2norm_in_kernel=True,
                )
            st_graph.copy_(st_seed)
            cg.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_eager, rtol=0.0, atol=0.0)
        torch.testing.assert_close(st_graph, st_eager, rtol=0.0, atol=0.0)


def _make_qwen38_inputs(
    bs: int,
    t: int,
    seq_lengths: List[int],
    *,
    H: int = 16,
    HV: int = 48,
    D: int = 128,
    seq_size_per_block: int = 64,
    state_dtype: torch.dtype = torch.float32,
    device: str = "cuda",
):
    """Allocate Qwen3.8-27B GDN decode/verify tensors, strided (a, b), and paged block_map."""
    mixed_qkv = (
        torch.randn(bs, t, H * 2 + HV, D, dtype=torch.bfloat16, device=device) * 0.2
    )
    q, k, v = torch.split(mixed_qkv, [H, H, HV], dim=2)
    ba_backing = (
        torch.randn(bs * t, 256 + 2 * HV, dtype=torch.bfloat16, device=device) * 0.2
    )
    b, a = torch.split(ba_backing[:, 256:], [HV, HV], dim=1)
    max_sl = max([s for s in seq_lengths if s > 0], default=1)
    slots_per_req = max(2, (max_sl - 1) // seq_size_per_block + t + 2)
    total_blocks = bs * slots_per_req + 4
    block_map = torch.arange(
        1, bs * slots_per_req + 1, dtype=torch.int32, device=device
    ).view(bs, slots_per_req)
    seq_t = torch.tensor(seq_lengths, dtype=torch.int32, device=device)
    ssm_seed = (
        torch.randn(total_blocks, HV, D, D, dtype=state_dtype, device=device) * 0.1
    )
    return q, k, v, a, b, block_map, seq_t, ssm_seed


def test_fused_recurrent_qwen38_sm103_parity_and_cudagraph():
    """Verify Qwen3.8-27B (HK=16, HV=48, K=128, V=128, FP32 state) parity across T={1,5,9},
    BS={1,4,8,16}, variable/boundary lengths, zero-block padding, narrow block_map, and CG replay.
    """
    torch.manual_seed(2031)
    device = "cuda"
    H, HV, K, V = 16, 48, 128, 128
    seq_size_per_block = 64
    A_log = torch.empty(HV, dtype=torch.float32, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.1

    for T in (1, 5, 9):
        for BS in (1, 4, 8, 16):
            if BS == 1:
                len_cases = ([1], [64], [65])
            else:
                pattern = [1, 64, 65, 128]
                len_cases = (
                    [pattern[i % len(pattern)] for i in range(BS - 2)] + [0, 64],
                )

            for seq_lengths in len_cases:
                q, k, v, a, b, block_map, seq_t, ssm_seed = _make_qwen38_inputs(
                    BS,
                    T,
                    seq_lengths,
                    H=H,
                    HV=HV,
                    D=K,
                    seq_size_per_block=seq_size_per_block,
                    state_dtype=torch.float32,
                    device=device,
                )
                has_dummy_row = BS >= 4
                if has_dummy_row:
                    # Last row tests valid seq_len with dummy page 0; BS-2 tests seq_len == 0
                    block_map[BS - 1, :] = 0

                state_inf = ssm_seed.clone()
                state_grad = ssm_seed.clone()
                state_unfused = ssm_seed.clone()

                with torch.inference_mode():
                    out_inf, _ = fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                        initial_state=state_inf,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=seq_t,
                        use_qk_l2norm_in_kernel=True,
                    )
                with torch.enable_grad():
                    out_grad, _ = fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                        initial_state=state_grad,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=seq_t,
                        use_qk_l2norm_in_kernel=True,
                    )

                g_ref, beta_ref = fused_gdn_gating(A_log, a, b, dt_bias)
                out_unfused, _ = fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g_ref.view(BS, T, HV),
                    beta=beta_ref.view(BS, T, HV),
                    initial_state=state_unfused,
                    inplace_final_state=True,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )
                torch.cuda.synchronize()

                torch.testing.assert_close(out_inf, out_grad, rtol=0.0, atol=0.0)
                torch.testing.assert_close(state_inf, state_grad, rtol=0.0, atol=0.0)
                assert_close(
                    f"qwen38 fused/unfused o BS={BS} T={T}",
                    out_unfused,
                    out_inf,
                    1e-4,
                    err_atol=1e-4,
                )
                assert_close(
                    f"qwen38 fused/unfused ssm BS={BS} T={T}",
                    state_unfused,
                    state_inf,
                    1e-4,
                    err_atol=1e-4,
                )

                # Block 0 sentinel and padded/dummy rows must stay zeroed / untouched
                torch.testing.assert_close(
                    state_inf[0], ssm_seed[0], rtol=0.0, atol=0.0
                )
                if has_dummy_row:
                    torch.testing.assert_close(
                        out_inf[BS - 2],
                        torch.zeros_like(out_inf[BS - 2]),
                        rtol=0.0,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        out_inf[BS - 1],
                        torch.zeros_like(out_inf[BS - 1]),
                        rtol=0.0,
                        atol=0.0,
                    )

                # Exact FP32 reference check across every active request and step
                q_n = F.normalize(q.float(), p=2, dim=-1).repeat_interleave(
                    HV // H, dim=2
                )
                k_n = F.normalize(k.float(), p=2, dim=-1).repeat_interleave(
                    HV // H, dim=2
                )
                g_f = g_ref.view(BS, T, HV).float()
                b_f = beta_ref.view(BS, T, HV).float()
                active_rows = range(BS) if not has_dummy_row else range(BS - 2)
                for req_idx in active_rows:
                    sl = seq_lengths[req_idx]
                    if sl >= 2:
                        read_blk = int(
                            block_map[req_idx, (sl - 2) // seq_size_per_block].item()
                        )
                        h_init = (
                            ssm_seed[read_blk : read_blk + 1]
                            .float()
                            .transpose(2, 3)
                            .clone()
                        )
                    else:
                        h_init = torch.zeros(
                            1, HV, K, V, dtype=torch.float32, device=device
                        )
                    o_ref_s, hs_ref = recurrent_gated_delta_rule_ref(
                        q=q_n[req_idx : req_idx + 1],
                        k=k_n[req_idx : req_idx + 1],
                        v=v[req_idx : req_idx + 1],
                        beta=b_f[req_idx : req_idx + 1],
                        g=g_f[req_idx : req_idx + 1],
                        scale=K**-0.5,
                        initial_state=h_init,
                        output_final_state=True,
                    )
                    o_ref_req = o_ref_s.squeeze(0).to(out_inf.dtype)
                    o_cos = F.cosine_similarity(
                        out_inf[req_idx].float().reshape(-1),
                        o_ref_req.float().reshape(-1),
                        dim=0,
                    ).item()
                    o_diff = (
                        (out_inf[req_idx].float() - o_ref_req.float())
                        .abs()
                        .max()
                        .item()
                    )
                    assert (
                        o_diff < 1e-3 and o_cos > 0.99999
                    ), f"BS={BS} T={T} req={req_idx} sl={sl}: o_diff={o_diff} cos={o_cos}"
                    wb_off = (sl - 1) // seq_size_per_block
                    for step in range(T):
                        w_blk = int(block_map[req_idx, wb_off + step].item())
                        s_ref = hs_ref[0, step].transpose(1, 2)
                        s_diff = (
                            (state_inf[w_blk].float() - s_ref.float())
                            .abs()
                            .max()
                            .item()
                        )
                        s_cos = F.cosine_similarity(
                            state_inf[w_blk].float().reshape(-1),
                            s_ref.float().reshape(-1),
                            dim=0,
                        ).item()
                        assert (
                            s_diff < 1e-4 and s_cos > 0.99999
                        ), f"BS={BS} T={T} req={req_idx} step={step}: s_diff={s_diff} cos={s_cos}"

            # T==1 narrow block_map[:, :1] view parity (CUDA Graph decode pattern)
            if T == 1:
                narrow_lens = [1] + [64] * (BS - 1)
                qn, kn, vn, an, bn, bm_n, sl_n, st_n_seed = _make_qwen38_inputs(
                    BS,
                    T,
                    narrow_lens,
                    H=H,
                    HV=HV,
                    D=K,
                    seq_size_per_block=seq_size_per_block,
                )
                st_full = st_n_seed.clone()
                st_narrow = st_n_seed.clone()
                with torch.inference_mode():
                    o_full, _ = fused_recurrent_gated_delta_rule(
                        q=qn,
                        k=kn,
                        v=vn,
                        A_log=A_log,
                        a=an,
                        b=bn,
                        dt_bias=dt_bias,
                        initial_state=st_full,
                        inplace_final_state=True,
                        block_map=bm_n,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=sl_n,
                        use_qk_l2norm_in_kernel=True,
                    )
                    o_narrow, _ = fused_recurrent_gated_delta_rule(
                        q=qn,
                        k=kn,
                        v=vn,
                        A_log=A_log,
                        a=an,
                        b=bn,
                        dt_bias=dt_bias,
                        initial_state=st_narrow,
                        inplace_final_state=True,
                        block_map=bm_n[:, :1],
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=sl_n,
                        use_qk_l2norm_in_kernel=True,
                    )
                torch.cuda.synchronize()
                torch.testing.assert_close(o_narrow, o_full, rtol=0.0, atol=0.0)
                torch.testing.assert_close(st_narrow, st_full, rtol=0.0, atol=0.0)

            # CUDA Graph capture + dynamic metadata replay verification
            cg_lens = [64] * BS if BS < 4 else [1, 64] * (BS // 2 - 1) + [0, 64]
            qc, kc, vc, ac, bc, bmc, slc, st_seed_cg = _make_qwen38_inputs(
                BS, T, cg_lens, H=H, HV=HV, D=K, seq_size_per_block=seq_size_per_block
            )
            if BS >= 4:
                bmc[BS - 1, :] = 0
            st_eager = st_seed_cg.clone()
            st_graph = st_seed_cg.clone()
            with torch.inference_mode():
                out_eager, _ = fused_recurrent_gated_delta_rule(
                    q=qc,
                    k=kc,
                    v=vc,
                    A_log=A_log,
                    a=ac,
                    b=bc,
                    dt_bias=dt_bias,
                    initial_state=st_eager,
                    inplace_final_state=True,
                    block_map=bmc,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=slc,
                    use_qk_l2norm_in_kernel=True,
                )
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    out_graph, _ = fused_recurrent_gated_delta_rule(
                        q=qc,
                        k=kc,
                        v=vc,
                        A_log=A_log,
                        a=ac,
                        b=bc,
                        dt_bias=dt_bias,
                        initial_state=st_graph,
                        inplace_final_state=True,
                        block_map=bmc,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=slc,
                        use_qk_l2norm_in_kernel=True,
                    )
                st_graph.copy_(st_seed_cg)
                cg.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_graph, out_eager, rtol=0.0, atol=0.0)
            torch.testing.assert_close(st_graph, st_eager, rtol=0.0, atol=0.0)

            # Mutate inputs + sequence_lengths in place and replay the captured graph
            qc.mul_(0.5).add_(0.1)
            vc.mul_(-0.75)
            ac.add_(0.05)
            slc.fill_(65)
            if BS >= 4:
                slc[BS - 2] = 0
            st_eager.copy_(st_seed_cg)
            st_graph.copy_(st_seed_cg)
            with torch.inference_mode():
                out_eager2, _ = fused_recurrent_gated_delta_rule(
                    q=qc,
                    k=kc,
                    v=vc,
                    A_log=A_log,
                    a=ac,
                    b=bc,
                    dt_bias=dt_bias,
                    initial_state=st_eager,
                    inplace_final_state=True,
                    block_map=bmc,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=slc,
                    use_qk_l2norm_in_kernel=True,
                )
                cg.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_graph, out_eager2, rtol=0.0, atol=0.0)
            torch.testing.assert_close(st_graph, st_eager, rtol=0.0, atol=0.0)


def test_fused_recurrent_qwen38_sm103_latency():
    """Measure Qwen3.8-27B (HK=16, HV=48, K=128, V=128, FP32 state) latency across
    BS={1,4,8,16} x T={1,5,9}, assert 0 register spills on SM10x, and print before/after table.
    """
    import rtp_llm.models_py.triton_kernels.fla.fused_recurrent as fr_mod

    device = "cuda"
    props = torch.cuda.get_device_properties(0)
    H, HV, K, V = 16, 48, 128, 128
    seq_size_per_block = 64
    torch.manual_seed(2032)
    A_log = torch.empty(HV, dtype=torch.float32, device=device).uniform_(-3.0, 0.0)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.1
    l2_flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)

    # Unmodified pre-optimization baseline measured on NVIDIA L20D sm_103 (hot_us, cold_us)
    sm103_baseline_us = {
        (1, 1): (10.32, 10.14),
        (4, 1): (10.46, 12.32),
        (8, 1): (12.16, 18.43),
        (16, 1): (17.98, 26.66),
        (1, 5): (11.12, 14.46),
        (4, 5): (19.95, 22.74),
        (8, 5): (34.05, 37.10),
        (16, 5): (60.66, 67.58),
        (1, 9): (15.46, 20.61),
        (4, 9): (30.14, 34.85),
        (8, 9): (50.62, 57.47),
        (16, 9): (93.36, 104.43),
    }

    def _time_cg(fn, warmup=15, hot_iters=40, cold_iters=20):
        with torch.inference_mode():
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                fn()
            for _ in range(warmup):
                cg.replay()
            torch.cuda.synchronize()
            hot_us, cold_us = [], []
            for _ in range(hot_iters):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                cg.replay()
                e_ev.record()
                torch.cuda.synchronize()
                hot_us.append(s_ev.elapsed_time(e_ev) * 1000.0)
            for _ in range(cold_iters):
                l2_flush_buf.zero_()
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                cg.replay()
                e_ev.record()
                torch.cuda.synchronize()
                cold_us.append(s_ev.elapsed_time(e_ev) * 1000.0)
        return statistics.median(hot_us), statistics.median(cold_us)

    is_sm10x = props.major >= 10
    print(
        f"\n[Latency] {props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} "
        "(HK=16, HV=48, K=128, V=128, FP32 state)",
        flush=True,
    )
    if is_sm10x:
        print(
            "BS  T | cfg(BV,nw,st,reg,sT) | regs spills | hot_us (base -> opt, speedup) | cold_us (base -> opt, speedup)",
            flush=True,
        )
    else:
        print(
            "BS  T | cfg(BV,nw,st,reg,sT) | regs spills |   hot_us |  cold_us",
            flush=True,
        )
    for T in (1, 5, 9):
        for BS in (1, 4, 8, 16):
            q, k, v, a, b, block_map, seq_t, ssm_state = _make_qwen38_inputs(
                BS,
                T,
                [128] * BS,
                H=H,
                HV=HV,
                D=K,
                seq_size_per_block=seq_size_per_block,
            )
            bmap_arg = block_map[:, :1] if T == 1 else block_map
            cfg = fr_mod._select_cuda_decode_config(
                BS, T, HV, V, ssm_state.element_size(), None, q.device
            )
            fr_mod._FUSED_RECURRENT_LAUNCHER_CACHE.clear()

            def run_fn(
                q=q, k=k, v=v, a=a, b=b, ssm=ssm_state, bmap=bmap_arg, seq_t=seq_t
            ):
                return fused_recurrent_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    A_log=A_log,
                    a=a,
                    b=b,
                    dt_bias=dt_bias,
                    initial_state=ssm,
                    inplace_final_state=True,
                    block_map=bmap,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                )

            with torch.inference_mode():
                run_fn()
            torch.cuda.synchronize()
            n_regs, n_spills = -1, -1
            for entry in fr_mod._FUSED_RECURRENT_LAUNCHER_CACHE.values():
                ck = entry[1]
                n_regs = getattr(ck, "n_regs", -1)
                n_spills = getattr(ck, "n_spills", -1)
            if is_sm10x:
                assert (
                    n_spills == 0
                ), f"Unexpected spills={n_spills} at BS={BS} T={T} cfg={cfg}"

            hot_us, cold_us = _time_cg(run_fn)
            assert hot_us > 0.0 and cold_us > 0.0
            if is_sm10x and (BS, T) in sm103_baseline_us:
                base_hot, base_cold = sm103_baseline_us[(BS, T)]
                hot_spd = base_hot / hot_us
                cold_spd = base_cold / cold_us
                print(
                    f"{BS:2d} {T:2d} | {str(cfg):20s} | {n_regs:4d} {n_spills:6d} | "
                    f"{base_hot:6.2f} -> {hot_us:6.2f} ({hot_spd:4.2f}x) | "
                    f"{base_cold:6.2f} -> {cold_us:6.2f} ({cold_spd:4.2f}x)",
                    flush=True,
                )
            else:
                print(
                    f"{BS:2d} {T:2d} | {str(cfg):20s} | {n_regs:4d} {n_spills:6d} | "
                    f"{hot_us:8.2f} | {cold_us:8.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    if "--bench-only" in sys.argv:
        test_fused_recurrent_qwen38_sm103_parity_and_cudagraph()
        test_fused_recurrent_qwen38_sm103_latency()
        sys.exit(0)
    H = 16
    HV = 32
    D = 128
    scale = 1
    gate_logit_normalizer = 0.1
    for bs in [1, 2, 4, 8, 16, 24, 32, 64]:
        for seq in [1, 2, 4, 5]:
            logging.info(f"Testing with batch size: {bs}, sequence length: {seq}")
            _run_fused_recurrent_continuous_batching(
                bs, seq, H, HV, D, scale, gate_logit_normalizer, torch.bfloat16
            )
    # Also verify GVA HV=48 (Qwen3.8-27B geometry) at N=24 (evict_first regime)
    _run_fused_recurrent_continuous_batching(
        24, 5, 16, 48, 128, scale, gate_logit_normalizer, torch.bfloat16
    )
    test_fused_recurrent_narrow_block_map_view()
    test_fused_recurrent_cuda_graph_padding_row_does_not_touch_cache()
    test_fused_recurrent_dummy_page_output_is_initialized()
    test_fused_recurrent_with_fused_gating()
    test_fused_recurrent_qwen38_mtp_states_and_evict_thresholds()
    test_fused_recurrent_qwen38_multi_token_bv16_and_evict()
    test_fused_recurrent_qwen38_k8_to_k15_parity_and_cudagraph()
    test_fused_recurrent_qwen38_sm103_parity_and_cudagraph()
    test_fused_recurrent_qwen38_sm103_latency()
