import statistics
import time
from types import SimpleNamespace
import unittest

import torch

from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNetPrefill,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.triton_kernels.common.scatter_qkv import scatter_qkv
from rtp_llm.models_py.triton_kernels.fla.block import load_initial_state_from_block_map
from rtp_llm.models_py.triton_kernels.fla.chunk import (
    chunk_gated_delta_rule_cuda_with_cache_store,
)
from rtp_llm.models_py.triton_kernels.fla.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h_o_cache,
)
from rtp_llm.models_py.triton_kernels.fla.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from rtp_llm.models_py.triton_kernels.fla.cumsum import (
    chunk_local_cumsum,
)
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import (
    fused_gdn_gating,
    fused_gdn_gating_chunk_cumsum,
)
from rtp_llm.models_py.triton_kernels.fla.l2norm import (
    fused_l2norm_qk,
    fused_scatter_qkv_l2norm,
)
from rtp_llm.models_py.triton_kernels.fla.solve_tril import solve_tril
from rtp_llm.models_py.triton_kernels.fla.wy_fast import recompute_w_u_fwd
from rtp_llm.ops import DataType, LinearAttentionConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W


def _time_gpu_and_cpu(fn, warmup: int = 8, iters: int = 30) -> tuple[float, float]:
    """Return (median_gpu_ms, median_cpu_launch_ms) using CUDA events + perf_counter."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    gpu_ms = []
    cpu_ms = []
    for _ in range(iters):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        end_ev.record()
        torch.cuda.synchronize()
        cpu_ms.append((t1 - t0) / 1e6)
        gpu_ms.append(start_ev.elapsed_time(end_ev))
    return statistics.median(gpu_ms), statistics.median(cpu_ms)


def _baseline_prefill_step_stock_jit(
    module: Qwen3NextGatedDeltaNetPrefill,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    ssm_states: torch.Tensor,
    seq_size_per_block: int,
    prefix_lengths_dev: torch.Tensor,
    block_map_dev: torch.Tensor,
    cu_seqlens_dev: torch.Tensor,
    context_batch_size: int,
):
    """Pre-R2-A baseline path via stock Triton @jit/@heuristics kernel dispatch."""
    g, beta = fused_gdn_gating(module.alog, a, b, module.dt_bias)
    initial_states = torch.empty(
        context_batch_size,
        module.local_num_v_heads,
        module.head_v_dim,
        module.head_k_dim,
        device=mixed_qkv.device,
        dtype=module.ssm_state_dtype,
    )
    load_initial_state_from_block_map(
        prefix_lengths_dev,
        block_map_dev,
        ssm_states,
        initial_states,
        seq_size_per_block,
    )
    if mixed_qkv.shape[0] >= 2048:
        query, key, value = scatter_qkv(
            mixed_qkv,
            module.local_num_k_heads,
            module.local_num_v_heads,
            module.head_k_dim,
            module.head_v_dim,
        )
    else:
        query, key, value = torch.split(
            mixed_qkv,
            [
                module.local_num_k_heads * module.head_k_dim,
                module.local_num_k_heads * module.head_k_dim,
                module.local_num_v_heads * module.head_v_dim,
            ],
            dim=-1,
        )
        query = query.view(
            1, query.shape[0], module.local_num_k_heads, module.head_k_dim
        )
        key = key.view(1, key.shape[0], module.local_num_k_heads, module.head_k_dim)
        value = value.view(
            1, value.shape[0], module.local_num_v_heads, module.head_v_dim
        )
    query, key = fused_l2norm_qk(query.contiguous(), key.contiguous())
    value = value.contiguous()
    g_c = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens_dev)
    A = chunk_scaled_dot_kkt_fwd(
        k=key,
        beta=beta,
        g_cumsum=g_c,
        cu_seqlens=cu_seqlens_dev,
        output_dtype=torch.float32,
    )
    Ai = solve_tril(A=A, cu_seqlens=cu_seqlens_dev, output_dtype=key.dtype)
    w, u = recompute_w_u_fwd(
        k=key,
        v=value,
        beta=beta,
        A=Ai,
        g_cumsum=g_c,
        cu_seqlens=cu_seqlens_dev,
    )
    attn_out, _ = chunk_gated_delta_rule_fwd_h_o_cache(
        q=query,
        k=key,
        w=w,
        u=u,
        g=g_c,
        scale=module.head_k_dim**-0.5,
        initial_state=initial_states,
        output_final_state=False,
        chunk_size=64,
        cu_seqlens=cu_seqlens_dev,
        prefix_lengths=prefix_lengths_dev,
        block_map=block_map_dev,
        ssm_states=ssm_states,
        seq_size_per_block=seq_size_per_block,
    )
    return attn_out.squeeze_(0)


def _baseline_prefill_step_unoptimized(
    module: Qwen3NextGatedDeltaNetPrefill,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    ssm_states: torch.Tensor,
    seq_size_per_block: int,
    prefix_lengths_dev: torch.Tensor,
    block_map_dev: torch.Tensor,
    cu_seqlens_dev: torch.Tensor,
    context_batch_size: int,
):
    """Simulate pre-R2-A dispatch (with per-layer gating, load, split+l2norm, stock JIT)."""
    # Force fallback through chunk_gated_delta_rule / stock JIT helpers as baseline
    g, beta = fused_gdn_gating(module.alog, a, b, module.dt_bias)
    initial_states = torch.empty(
        context_batch_size,
        module.local_num_v_heads,
        module.head_v_dim,
        module.head_k_dim,
        device=mixed_qkv.device,
        dtype=module.ssm_state_dtype,
    )
    load_initial_state_from_block_map(
        prefix_lengths_dev,
        block_map_dev,
        ssm_states,
        initial_states,
        seq_size_per_block,
    )
    if mixed_qkv.shape[0] >= 2048:
        query, key, value = scatter_qkv(
            mixed_qkv,
            module.local_num_k_heads,
            module.local_num_v_heads,
            module.head_k_dim,
            module.head_v_dim,
        )
    else:
        query, key, value = torch.split(
            mixed_qkv,
            [
                module.local_num_k_heads * module.head_k_dim,
                module.local_num_k_heads * module.head_k_dim,
                module.local_num_v_heads * module.head_v_dim,
            ],
            dim=-1,
        )
        query = query.view(
            1, query.shape[0], module.local_num_k_heads, module.head_k_dim
        )
        key = key.view(1, key.shape[0], module.local_num_k_heads, module.head_k_dim)
        value = value.view(
            1, value.shape[0], module.local_num_v_heads, module.head_v_dim
        )
    attn_out, _ = chunk_gated_delta_rule_cuda_with_cache_store(
        query,
        key,
        value,
        g,
        beta,
        prefix_lengths=prefix_lengths_dev,
        block_map=block_map_dev,
        ssm_states=ssm_states,
        seq_size_per_block=seq_size_per_block,
        initial_state=initial_states,
        output_final_state=False,
        cu_seqlens=cu_seqlens_dev,
        use_qk_l2norm_in_kernel=True,
    )
    return attn_out.squeeze_(0)


class BenchGdnPrefillSm103(unittest.TestCase):
    def test_sm103_benchmarks(self):
        props = torch.cuda.get_device_properties(0)
        print(f"\n=== GPU: {props.name} sm_{props.major}{props.minor} ===", flush=True)

        # 1) Decode gating fusion sweep across batch=1..32, seq=1,5
        print(
            "\n[Bench 1] fused_recurrent decode gating: fused vs unfused (Hg=16, HV=48, D=128)",
            flush=True,
        )
        print(
            "batch seq | fused_gpu_ms | unfused_gpu_ms | max_out_diff | max_ssm_diff",
            flush=True,
        )
        Hg, H = 16, 48
        A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.5
        dt_bias = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.2
        for seq in (1, 5):
            for batch in (1, 2, 3, 4, 5, 6, 8, 16, 26, 32):
                q = (
                    torch.randn(
                        batch, seq, Hg, 128, dtype=torch.bfloat16, device="cuda"
                    )
                    * 0.25
                )
                k = (
                    torch.randn(
                        batch, seq, Hg, 128, dtype=torch.bfloat16, device="cuda"
                    )
                    * 0.25
                )
                v = (
                    torch.randn(batch, seq, H, 128, dtype=torch.bfloat16, device="cuda")
                    * 0.25
                )
                ba = (
                    torch.randn(batch * seq, 2 * H, dtype=torch.bfloat16, device="cuda")
                    * 0.2
                )
                b, a = torch.split(ba, [H, H], dim=1)
                cols_needed = (32 - 1) // 16 + seq + 2
                ssm_f = torch.zeros(
                    batch * cols_needed + 4,
                    H,
                    128,
                    128,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                ssm_u = torch.zeros_like(ssm_f)
                block_map = torch.arange(
                    1, 1 + batch * cols_needed, dtype=torch.int32, device="cuda"
                ).view(batch, cols_needed)
                seq_lens = torch.full((batch,), 32, dtype=torch.int32, device="cuda")

                def run_fused():
                    return fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        g=None,
                        beta=None,
                        scale=None,
                        initial_state=ssm_f,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=16,
                        sequence_lengths=seq_lens,
                        use_qk_l2norm_in_kernel=True,
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                    )

                def run_unfused():
                    g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
                    return fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        g=g.view(batch, seq, H),
                        beta=beta.view(batch, seq, H),
                        scale=None,
                        initial_state=ssm_u,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=16,
                        sequence_lengths=seq_lens,
                        use_qk_l2norm_in_kernel=True,
                    )

                o_f, _ = run_fused()
                o_u, _ = run_unfused()
                out_diff = (o_f.float() - o_u.float()).abs().max().item()
                ssm_diff = (ssm_f.float() - ssm_u.float()).abs().max().item()
                self.assertLessEqual(out_diff, 1e-2)
                self.assertLessEqual(ssm_diff, 1e-2)

                fused_gpu, _ = _time_gpu_and_cpu(run_fused, warmup=5, iters=25)
                unfused_gpu, _ = _time_gpu_and_cpu(run_unfused, warmup=5, iters=25)
                print(
                    f"{batch:5d} {seq:3d} | {fused_gpu:12.4f} | {unfused_gpu:14.4f} "
                    f"| {out_diff:12.6f} | {ssm_diff:12.6f}",
                    flush=True,
                )

        # 2) fused_scatter_qkv_l2norm tuning & comparison (M=64..8192)
        print(
            "\n[Bench 2] fused_scatter_qkv_l2norm vs baseline (Hg=16, HV=48, D=128)",
            flush=True,
        )
        print(
            "    M | split+l2norm_ms | scatter+l2norm_ms "
            "| fused(bt4,w4) | fused(bt8,w4) | fused(bt8,w2)",
            flush=True,
        )
        dim = 2 * 16 * 128 + 48 * 128
        for M in (64, 256, 512, 851, 1600, 2048, 8192):
            x = torch.randn(M, dim, dtype=torch.bfloat16, device="cuda") * 0.2

            def base_split(x=x, M=M):
                q_s, k_s, v_s = torch.split(x, [16 * 128, 16 * 128, 48 * 128], dim=-1)
                q_v = q_s.view(1, M, 16, 128)
                k_v = k_s.view(1, M, 16, 128)
                v_c = v_s.view(1, M, 48, 128).contiguous()
                q_n, k_n = fused_l2norm_qk(q_v, k_v)
                return q_n, k_n, v_c

            def base_scatter(x=x):
                q_s, k_s, v_s = scatter_qkv(x, 16, 48, 128, 128)
                q_n, k_n = fused_l2norm_qk(q_s, k_s)
                return q_n, k_n, v_s

            t_split, _ = _time_gpu_and_cpu(base_split)
            t_scat, _ = _time_gpu_and_cpu(base_scatter)
            t_bt4w4, _ = _time_gpu_and_cpu(
                lambda x=x: fused_scatter_qkv_l2norm(
                    x, 16, 48, 128, 128, block_t=4, num_warps=4
                )
            )
            t_bt8w4, _ = _time_gpu_and_cpu(
                lambda x=x: fused_scatter_qkv_l2norm(
                    x, 16, 48, 128, 128, block_t=8, num_warps=4
                )
            )
            t_bt8w2, _ = _time_gpu_and_cpu(
                lambda x=x: fused_scatter_qkv_l2norm(
                    x, 16, 48, 128, 128, block_t=8, num_warps=2
                )
            )
            print(
                f"{M:5d} | {t_split:15.4f} | {t_scat:17.4f} | {t_bt4w4:13.4f} | {t_bt8w4:13.4f} | {t_bt8w2:13.4f}",
                flush=True,
            )

        # 3) fused_gdn_gating_chunk_cumsum tuning & comparison
        print(
            "\n[Bench 3] fused_gdn_gating_chunk_cumsum vs gating+cumsum (H=48)",
            flush=True,
        )
        print(
            "    M | base_gpu_ms | fused(bh8,w4) | fused(bh16,w4) | fused(bh8,w2)",
            flush=True,
        )
        for M in (256, 512, 2048, 8192):
            ba = torch.randn(M, 2 * H, dtype=torch.bfloat16, device="cuda") * 0.2
            b, a = torch.split(ba, [H, H], dim=1)
            cu = torch.tensor([0, M], dtype=torch.int32, device="cuda")
            ci = torch.stack(
                [
                    torch.zeros((M + 63) // 64, dtype=torch.int32, device="cuda"),
                    torch.arange((M + 63) // 64, dtype=torch.int32, device="cuda"),
                ],
                dim=1,
            )

            def base_gc(a=a, b=b, cu=cu):
                g_r, bt = fused_gdn_gating(A_log, a, b, dt_bias)
                g_c = chunk_local_cumsum(g_r, chunk_size=64, cu_seqlens=cu)
                return g_c, bt

            tb, _ = _time_gpu_and_cpu(base_gc)
            tf1, _ = _time_gpu_and_cpu(
                lambda a=a, b=b, cu=cu, ci=ci: fused_gdn_gating_chunk_cumsum(
                    A_log,
                    a,
                    b,
                    dt_bias,
                    cu_seqlens=cu,
                    chunk_indices=ci,
                    block_h=8,
                    num_warps=4,
                )
            )
            tf2, _ = _time_gpu_and_cpu(
                lambda a=a, b=b, cu=cu, ci=ci: fused_gdn_gating_chunk_cumsum(
                    A_log,
                    a,
                    b,
                    dt_bias,
                    cu_seqlens=cu,
                    chunk_indices=ci,
                    block_h=16,
                    num_warps=4,
                )
            )
            tf3, _ = _time_gpu_and_cpu(
                lambda a=a, b=b, cu=cu, ci=ci: fused_gdn_gating_chunk_cumsum(
                    A_log,
                    a,
                    b,
                    dt_bias,
                    cu_seqlens=cu,
                    chunk_indices=ci,
                    block_h=8,
                    num_warps=2,
                )
            )
            print(
                f"{M:5d} | {tb:11.4f} | {tf1:13.4f} | {tf2:14.4f} | {tf3:13.4f}",
                flush=True,
            )

        # 4) 48-layer Qwen3NextGatedDeltaNetPrefill CPU launch + GPU wall time
        print(
            "\n[Bench 4] 48-layer GDN Prefill _fla (Hg=16, HV=48, D=128): Stock-JIT vs R2-A",
            flush=True,
        )
        print(
            "seqlens              prefixes | jit_gpu_ms jit_cpu_ms | r2a_gpu_ms r2a_cpu_ms | gpu_speedup cpu_speedup",
            flush=True,
        )
        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads = 16
        cfg.linear_num_value_heads = 48
        cfg.linear_key_head_dim = 128
        cfg.linear_value_head_dim = 128
        cfg.linear_conv_kernel_dim = 4
        cfg.ssm_state_dtype = DataType.TYPE_BF16
        cfg.conv_state_dtype = DataType.TYPE_BF16
        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0
        qkv_size = 128 * 16 * 2 + 128 * 48
        weights = {
            W.linear_attn_conv1d_w: torch.randn(
                qkv_size, 1, 4, dtype=torch.bfloat16, device="cuda"
            ),
            W.linear_attn_dt_b: torch.randn(48, dtype=torch.bfloat16, device="cuda")
            * 0.2,
            W.linear_attn_alog: torch.randn(48, dtype=torch.float32, device="cuda")
            * 0.5,
        }
        mod = Qwen3NextGatedDeltaNetPrefill(cfg, par, weights).to("cuda")

        for seqlens, prefixes in (
            ([512], [0]),
            ([512], [64]),
            ([2048], [0]),
            ([512, 512, 512, 512], [0, 0, 0, 0]),
            ([512, 512, 512, 512], [0, 32, 0, 64]),
        ):
            B = len(seqlens)
            M = sum(seqlens)
            cu_cpu = torch.tensor(
                [0] + [sum(seqlens[: i + 1]) for i in range(B)],
                dtype=torch.int32,
                pin_memory=True,
            )
            cu_dev = cu_cpu.to(device="cuda")
            in_cpu = torch.tensor(seqlens, dtype=torch.int32)
            pref_cpu = torch.tensor(prefixes, dtype=torch.int32)
            pref_dev = pref_cpu.to(device="cuda")
            blocks_per_seq = max(
                (p + s + 15) // 16 + 2 for p, s in zip(prefixes, seqlens)
            )
            block_map = torch.arange(
                1, 1 + B * blocks_per_seq, dtype=torch.int32, device="cuda"
            ).view(B, blocks_per_seq)
            ssm = torch.zeros(
                B * blocks_per_seq + 4,
                48,
                128,
                128,
                dtype=torch.bfloat16,
                device="cuda",
            )
            qkv = torch.randn(M, qkv_size, dtype=torch.bfloat16, device="cuda") * 0.2
            ba = torch.randn(M, 96, dtype=torch.bfloat16, device="cuda") * 0.2
            b, a = torch.split(ba, [48, 48], dim=1)
            kv_dummy = torch.zeros(1, device="cuda")
            mod._get_ssm_states = lambda _t, s=ssm: s

            def run_48_jit():
                for _ in range(48):
                    _baseline_prefill_step_stock_jit(
                        mod, qkv, b, a, ssm, 16, pref_dev, block_map, cu_dev, B
                    )

            def run_48_r2a():
                attn_inputs = SimpleNamespace(
                    input_lengths=in_cpu,
                    cu_seqlens=cu_cpu,
                    cu_seqlens_device=cu_dev,
                    prefix_lengths=pref_cpu,
                    prefix_lengths_device=pref_dev,
                    kv_cache_kernel_block_id_device=block_map,
                    is_cuda_graph=False,
                )
                attn_meta = Qwen3NextMetadata()
                for _ in range(48):
                    mod._fla(qkv, b, a, kv_dummy, 16, attn_inputs, attn_meta)

            old_gpu, old_cpu = _time_gpu_and_cpu(run_48_jit, warmup=3, iters=10)
            r2a_gpu, r2a_cpu = _time_gpu_and_cpu(run_48_r2a, warmup=3, iters=10)
            print(
                f"{str(seqlens):20s} {str(prefixes):8s} | {old_gpu:10.3f} {old_cpu:10.3f} | "
                f"{r2a_gpu:10.3f} {r2a_cpu:10.3f} | {old_gpu / r2a_gpu:10.2f}x {old_cpu / r2a_cpu:10.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
