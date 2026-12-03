import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

import rtp_llm.models_py.model_desc.qwen3_next as qwen3_next_mod
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNetDecode,
    Qwen3NextGatedDeltaNetPrefill,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.triton_kernels.common.scatter_qkv import scatter_qkv
from rtp_llm.models_py.triton_kernels.fla.block import load_initial_state_from_block_map
from rtp_llm.models_py.triton_kernels.fla.chunk import chunk_gated_delta_rule_cuda_with_cache_store
from rtp_llm.models_py.triton_kernels.fla.cumsum import chunk_local_cumsum
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import fused_recurrent_gated_delta_rule
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating, fused_gdn_gating_chunk_cumsum
from rtp_llm.models_py.triton_kernels.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_indices_from_host,
    prepare_chunk_offsets,
    prepare_chunk_offsets_from_host,
)
from rtp_llm.models_py.triton_kernels.fla.l2norm import fused_l2norm_qk, fused_scatter_qkv_l2norm
from rtp_llm.ops import DataType, LinearAttentionConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W


def _build_prefill_gdn(num_k_heads: int = 4, num_v_heads: int = 12, head_k_dim: int = 128, head_v_dim: int = 128, device: str = "cuda"):
    cfg, par = LinearAttentionConfig(), ParallelismConfig()
    cfg.linear_num_key_heads, cfg.linear_num_value_heads = num_k_heads, num_v_heads
    cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim = head_k_dim, head_v_dim, 4
    cfg.ssm_state_dtype, cfg.conv_state_dtype = DataType.TYPE_BF16, DataType.TYPE_BF16
    par.tp_size, par.tp_rank = 1, 0
    qkv_size = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads
    weights = {
        W.linear_attn_conv1d_w: torch.randn(qkv_size, 1, 4, dtype=torch.bfloat16, device=device),
        W.linear_attn_dt_b: torch.randn(num_v_heads, dtype=torch.bfloat16, device=device) * 0.2,
        W.linear_attn_alog: torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.5,
    }
    return Qwen3NextGatedDeltaNetPrefill(cfg, par, weights).to(device)


def _baseline_prefill_fla(module, mixed_qkv, b, a, ssm_states, seq_size_per_block, prefix_dev, block_map_dev, cu_dev, B):
    g, beta = fused_gdn_gating(module.alog, a, b, module.dt_bias)
    init = None
    if ssm_states is not None:
        init = torch.empty(B, module.local_num_v_heads, module.head_v_dim, module.head_k_dim, device=mixed_qkv.device, dtype=module.ssm_state_dtype)
        load_initial_state_from_block_map(prefix_dev, block_map_dev, ssm_states, init, seq_size_per_block)
    if mixed_qkv.shape[0] >= 2048 and module.head_k_dim == module.head_v_dim:
        q, k, v = scatter_qkv(mixed_qkv, module.local_num_k_heads, module.local_num_v_heads, module.head_k_dim, module.head_v_dim)
    else:
        q, k, v = torch.split(mixed_qkv, [module.local_num_k_heads * module.head_k_dim, module.local_num_k_heads * module.head_k_dim, module.local_num_v_heads * module.head_v_dim], dim=-1)
        q, k, v = q.view(1, q.shape[0], module.local_num_k_heads, module.head_k_dim), k.view(1, k.shape[0], module.local_num_k_heads, module.head_k_dim), v.view(1, v.shape[0], module.local_num_v_heads, module.head_v_dim)
    out, _ = chunk_gated_delta_rule_cuda_with_cache_store(
        q, k, v, g, beta,
        prefix_lengths=prefix_dev if ssm_states is not None else None,
        block_map=block_map_dev if ssm_states is not None else None,
        ssm_states=ssm_states,
        seq_size_per_block=seq_size_per_block if ssm_states is not None else None,
        initial_state=init,
        output_final_state=(ssm_states is None),
        cu_seqlens=cu_dev,
        use_qk_l2norm_in_kernel=True,
    )
    return out.squeeze_(0)


class TestGdnPrefillDispatch(unittest.TestCase):
    def test_host_chunk_indices_and_offsets_zero_sync(self):
        cu_warm = torch.tensor([0, 64, 192], dtype=torch.int32)
        _ = prepare_chunk_indices_from_host(cu_warm, 64, device=torch.device("cuda"), dtype=torch.int32)
        _ = prepare_chunk_offsets_from_host(cu_warm, 64, device=torch.device("cuda"), dtype=torch.int32)
        torch.cuda.synchronize()
        for cu_list in ([0], [0, 0], [0, 1], [0, 64], [0, 65], [0, 17, 0, 129, 256]):
            host_cu = torch.tensor(cu_list, dtype=torch.int32, pin_memory=True)
            dev_cu = host_cu.to(device="cuda")
            exp_idx, exp_off = prepare_chunk_indices(dev_cu, 64), prepare_chunk_offsets(dev_cu, 64)
            torch.cuda.synchronize()
            prev = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                gi = prepare_chunk_indices_from_host(host_cu, 64, device=dev_cu.device, dtype=dev_cu.dtype, device_cu_seqlens=dev_cu)
                go = prepare_chunk_offsets_from_host(host_cu, 64, device=dev_cu.device, dtype=dev_cu.dtype, device_cu_seqlens=dev_cu)
            finally:
                torch.cuda.set_sync_debug_mode(prev)
            self.assertTrue(torch.equal(gi, exp_idx) and torch.equal(go, exp_off))

    def test_fused_scatter_qkv_l2norm_and_gating_cumsum_parity(self):
        torch.manual_seed(42)
        for Hg, H, K, V in ((16, 48, 128, 128), (4, 12, 128, 128), (2, 8, 64, 128)):
            for M in (0, 1, 17, 851):
                x = torch.randn(M, 2 * Hg * K + H * V, dtype=torch.bfloat16, device="cuda") * 0.5
                qs, ks, vs = torch.split(x, [Hg * K, Hg * K, H * V], dim=-1)
                qr, kr, vr = qs.view(1, M, Hg, K), ks.view(1, M, Hg, K), vs.view(1, M, H, V).contiguous()
                if M > 0:
                    qr, kr = fused_l2norm_qk(qr, kr)
                qo, ko, vo = fused_scatter_qkv_l2norm(x, Hg, H, K, V)
                self.assertTrue(torch.equal(vo, vr))
                if M > 0:
                    self.assertLessEqual((qo.float() - qr.float()).abs().max().item(), 4e-3)
                    self.assertLessEqual((ko.float() - kr.float()).abs().max().item(), 4e-3)
        for H in (4, 12, 48):
            A_log, dt_bias = torch.randn(H, dtype=torch.float32, device="cuda") * 0.5, torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.2
            for seq_lens in ([0], [1], [64], [17, 128, 255]):
                T = sum(seq_lens)
                b, a = torch.split(torch.randn(T, 2 * H, dtype=torch.bfloat16, device="cuda") * 0.4, [H, H], dim=1)
                cu = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))], dtype=torch.int32, device="cuda")
                for scale, varlen in ((None, False), (0.5, True)):
                    cu_arg = cu if varlen else None
                    g_f, b_f = fused_gdn_gating_chunk_cumsum(A_log, a, b, dt_bias, cu_seqlens=cu_arg, scale=scale)
                    if T == 0:
                        self.assertEqual((g_f.shape, b_f.shape), ((1, 0, H), (1, 0, H)))
                    else:
                        g_raw, b_ref = fused_gdn_gating(A_log, a, b, dt_bias)
                        g_ref = chunk_local_cumsum(g_raw, chunk_size=64, scale=scale, cu_seqlens=cu_arg)
                        self.assertTrue(torch.equal(b_f, b_ref))
                        self.assertLessEqual((g_f - g_ref).abs().max().item(), 5e-5)

    def test_fast_launch_triton_profiler_hooks(self):
        H, M = 12, 128
        A_log, dt_bias = torch.randn(H, dtype=torch.float32, device="cuda"), torch.randn(H, dtype=torch.bfloat16, device="cuda")
        b, a = torch.split(torch.randn(M, 2 * H, dtype=torch.bfloat16, device="cuda"), [H, H], dim=1)
        x = torch.randn(M, 2 * 4 * 128 + H * 128, dtype=torch.bfloat16, device="cuda")
        fused_gdn_gating(A_log, a, b, dt_bias)
        fused_gdn_gating_chunk_cumsum(A_log, a, b, dt_bias)
        fused_scatter_qkv_l2norm(x, 4, H, 128, 128)
        torch.cuda.synchronize()
        enters, exits = [], []
        on_enter, on_exit = (lambda *a, **kw: enters.append(len(a))), (lambda *a, **kw: exits.append(len(a)))
        triton.knobs.runtime.launch_enter_hook.add(on_enter)
        triton.knobs.runtime.launch_exit_hook.add(on_exit)
        try:
            fused_gdn_gating(A_log, a, b, dt_bias)
            fused_gdn_gating_chunk_cumsum(A_log, a, b, dt_bias)
            fused_scatter_qkv_l2norm(x, 4, H, 128, 128)
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(on_enter)
            triton.knobs.runtime.launch_exit_hook.remove(on_exit)
        self.assertEqual((len(enters), len(exits)), (3, 3))

    def test_qwen3_next_prefill_dispatch_and_decode_fused_gating_parity(self):
        torch.manual_seed(123)
        mod, bsz = _build_prefill_gdn(4, 12, 128, 128), 16
        for seqlens, prefixes in (([256], [0]), ([851], [16]), ([128, 257, 129], [0, 32, 17])):
            B, M = len(seqlens), sum(seqlens)
            cu_cpu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(B)], dtype=torch.int32, pin_memory=True)
            cu_dev, in_cpu, pref_cpu = cu_cpu.to("cuda"), torch.tensor(seqlens, dtype=torch.int32), torch.tensor(prefixes, dtype=torch.int32)
            pref_dev = pref_cpu.to("cuda")
            bps = max((p + s + bsz - 1) // bsz + 2 for p, s in zip(prefixes, seqlens))
            bmap = torch.arange(1, 1 + B * bps, dtype=torch.int32, device="cuda").view(B, bps)
            qkv = torch.randn(M, mod.qkv_size, dtype=torch.bfloat16, device="cuda") * 0.25
            b, a = torch.split(torch.randn(M, 2 * mod.local_num_v_heads, dtype=torch.bfloat16, device="cuda") * 0.2, [mod.local_num_v_heads, mod.local_num_v_heads], dim=1)
            for with_cache in (False, True):
                ssm_ref = torch.randn(B * bps + 4, mod.local_num_v_heads, mod.head_v_dim, mod.head_k_dim, dtype=torch.bfloat16, device="cuda") * 0.1 if with_cache else None
                ssm_new = ssm_ref.clone() if with_cache else None
                orig_get = mod._get_ssm_states
                try:
                    if with_cache:
                        mod._get_ssm_states = lambda _t, s=ssm_new: s
                    ai = SimpleNamespace(input_lengths=in_cpu, input_lengths_host=None, cu_seqlens=cu_cpu, cu_seqlens_device=cu_dev, prefix_lengths=pref_cpu, prefix_lengths_host=None, prefix_lengths_device=pref_dev, context_parallel_info=None, kv_cache_kernel_block_id_device=bmap, is_cuda_graph=False)
                    with patch.object(qwen3_next_mod, "load_initial_state_from_block_map_kernel", side_effect=AssertionError("inline expected")):
                        out_new = mod._fla(qkv, b, a, torch.zeros(1, device="cuda") if with_cache else None, bsz, ai, Qwen3NextMetadata())
                finally:
                    mod._get_ssm_states = orig_get
                out_ref = _baseline_prefill_fla(mod, qkv, b, a, ssm_ref, bsz, pref_dev if with_cache else None, bmap if with_cache else None, cu_dev, B)
                self.assertLessEqual((out_new.float() - out_ref.float()).abs().max().item(), 1e-2)
                if with_cache:
                    self.assertLessEqual((ssm_new.float() - ssm_ref.float()).abs().max().item(), 1e-2)

        # Decode fused gating batch=4,5 target-verify
        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim = 4, 12, 128, 128, 4
        cfg.ssm_state_dtype, cfg.conv_state_dtype = DataType.TYPE_BF16, DataType.TYPE_BF16
        par = ParallelismConfig()
        par.tp_size, par.tp_rank = 1, 0
        dec = Qwen3NextGatedDeltaNetDecode(cfg, par, {W.linear_attn_conv1d_w: torch.randn(4 * 128 * 2 + 12 * 128, 1, 4, dtype=torch.bfloat16, device="cuda"), W.linear_attn_dt_b: torch.randn(12, dtype=torch.bfloat16, device="cuda") * 0.2, W.linear_attn_alog: torch.randn(12, dtype=torch.float32, device="cuda") * 0.5}).to("cuda")
        for batch in (4, 5):
            seq, cols = 5, (24 - 1) // 16 + 7
            ssm = torch.zeros(batch * cols + 4, 12, 128, 128, dtype=torch.bfloat16, device="cuda")
            dec._get_ssm_states = lambda _t, s=ssm: s
            qkv = torch.randn(batch * seq, 4 * 128 * 2 + 12 * 128, dtype=torch.bfloat16, device="cuda") * 0.2
            b_t, a_t = torch.split(torch.randn(batch * seq, 24, dtype=torch.bfloat16, device="cuda") * 0.2, [12, 12], dim=1)
            sp1 = torch.full((batch,), 24, dtype=torch.int32, device="cuda")
            ai = SimpleNamespace(is_cuda_graph=False, kv_cache_kernel_block_id_device=torch.arange(1, 1 + batch * cols, dtype=torch.int32, device="cuda").view(batch, cols), sequence_lengths_plus_1_device=sp1, sequence_lengths_plus_1=sp1.cpu(), decode_cu_seqlens_d=torch.arange(batch + 1, dtype=torch.int32, device="cuda") * seq, prefix_lengths=torch.zeros(batch, dtype=torch.int32))
            with patch.object(qwen3_next_mod, "fused_gdn_gating", side_effect=AssertionError("fused_gdn_gating must not be called")):
                out = dec._fla(qkv, b_t, a_t, torch.zeros(1, device="cuda"), 16, ai, Qwen3NextMetadata(is_target_verify=True))
                self.assertEqual(out.shape, (batch * seq, 12, 128))


if __name__ == "__main__":
    unittest.main()
