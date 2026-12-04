"""Decoder construction and forwarding into the real generic routed-only and overlapped MoE/GDN layers."""

from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Moe, Qwen3Next
from rtp_llm.models_py.model_desc import generic_moe, qwen3_next
from rtp_llm.ops import DataType, HybridAttentionType, LinearAttentionConfig, MoeConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import PyAttentionInputs
from rtp_llm.utils.model_weight import W


class _Attention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states


class _Norm(nn.Module):
    def forward(self, hidden_states, residual):
        return hidden_states, residual


class _RoutedBackend(nn.Module):
    includes_shared_expert = False
    topk_ids_dtype = torch.int32
    supports_cuda_graph_clone = False
    router = SimpleNamespace(tp_collective_size=1, supports_skip_tp_allreduce=False, supports_prequantized_ue8m0_input=False, is_fp8_fp4_router=False)

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, hidden_states, topk_ids, topk_weights, **kwargs):
        self.calls += 1
        return hidden_states + topk_weights.sum(dim=-1, keepdim=True).to(hidden_states.dtype)


def _select_topk(logits, ids, weights):
    vals, sel = logits.softmax(dim=-1).topk(ids.shape[-1])
    ids.copy_(sel)
    weights.copy_(vals / vals.sum(dim=-1, keepdim=True))


class Qwen3NextRoutedOnlyTest(TestCase):
    def test_routed_only_decoder_and_nonzero_layer_idx(self):
        for model_cls in (Qwen3Next, Qwen35Moe):
            cfg = ModelConfig()
            cfg.num_layers, cfg.hidden_size, cfg.max_seq_len, cfg.activation_type = 1, 8, 16, "SiGLU"
            cfg.hybrid_attention_config.hybrid_attention_types = [HybridAttentionType.LINEAR]
            model_cls._parse_moe_config({"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 4}, cfg)
            weights = {W.pre_ln_gamma: torch.ones(8), W.post_ln_gamma: torch.ones(8), W.moe_gate: torch.ones(4, 8), W.moe_w1: torch.ones(4, 8, 8), W.moe_w2: torch.ones(4, 8, 4)}
            backend = _RoutedBackend()
            with patch.object(qwen3_next, "Qwen3NextGatedDeltaNet", return_value=_Attention()), patch.object(qwen3_next, "RMSResNorm", side_effect=lambda *a, **kw: _Norm()), patch.object(generic_moe.LinearFactory, "create_linear_from_weights", return_value=nn.Linear(8, 4, bias=False)), patch.object(generic_moe, "SelectTopk", return_value=_select_topk), patch.object(qwen3_next.FusedMoeFactory, "create_fused_moe", return_value=backend), patch.object(generic_moe, "DenseMLP") as shared_mlp:
                layer = qwen3_next.Qwen3NextDecoderLayer(cfg, ParallelismConfig(), weights, 0, MoeConfig())
                self.assertIsInstance(layer.mlp, generic_moe.GenericMoeLayer)
                self.assertIsNone(layer.mlp.shared_expert)
                h = torch.randn(3, 8)
                res = torch.randn_like(h)
                out, res_out = layer(h, res, None)
            shared_mlp.assert_not_called()
            self.assertEqual(backend.calls, 1)
            torch.testing.assert_close(out, h + 1)
            self.assertIs(res_out, res)

        cfg2 = ModelConfig()
        cfg2.num_layers, cfg2.hidden_size, cfg2.max_seq_len, cfg2.activation_type, cfg2.moe_layer_index = 4, 8, 16, "SiGLU", [3]
        Qwen35Moe._parse_moe_config({"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 4}, cfg2)
        with patch.object(generic_moe, "CausalAttention", return_value=_Attention()), patch.object(generic_moe, "RMSResNorm", side_effect=lambda *a, **kw: _Norm()), patch.object(generic_moe.LinearFactory, "create_linear_from_weights", return_value=nn.Linear(8, 4, bias=False)), patch.object(generic_moe, "SelectTopk", return_value=_select_topk), patch.object(generic_moe.FusedMoeFactory, "create_fused_moe", return_value=_RoutedBackend()):
            gl = generic_moe.GenericMoeDecoderLayer(config=cfg2, parallelism_config=ParallelismConfig(), weights={W.pre_ln_gamma: torch.ones(8), W.post_ln_gamma: torch.ones(8), W.moe_gate: torch.ones(4, 8), W.moe_w1: torch.ones(4, 8, 8), W.moe_w2: torch.ones(4, 8, 4)}, global_weights={}, layer_idx=3, moe_config=MoeConfig())
        self.assertEqual((gl.layer_idx, gl.mlp.layer_idx), (3, 3))


class Qwen3NextFullAttentionMetadataTest(TestCase):
    def test_full_attention_preserves_flags_without_linear_metadata(self):
        for cp, graph, verify in ((False, False, False), (True, True, True)):
            attn = qwen3_next.PyAttentionInputs()
            attn.is_prefill, attn.is_target_verify, attn.prefix_lengths = True, verify, torch.zeros(1, dtype=torch.int32)
            model = SimpleNamespace(kv_cache=None, layers=[SimpleNamespace(layer_type=HybridAttentionType.NONE)], parallelism_config=SimpleNamespace(prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp)))
            with patch.object(qwen3_next, "prepare_causal_conv1d_metadata", side_effect=AssertionError("unexpected")), patch.object(qwen3_next, "_is_aiter_flydsl_gdn_prefill_enabled", return_value=False):
                meta = qwen3_next.Qwen3NextModel._build_attn_meta(model, SimpleNamespace(attention_inputs=attn), torch.device("cpu"), is_cuda_graph=graph)
            self.assertEqual((meta.is_cuda_graph, meta.is_target_verify), (graph, verify))
            self.assertIsNone(meta.prefill_conv1d_meta)
            self.assertIsNone(meta.cp_restore_indices)


class Qwen3NextMoeAndOverlapTest(TestCase):
    @skipUnless(torch.cuda.is_available(), "CUDA required for Triton TopK check")
    def test_qwen35_256_k8_uses_fused_triton_topk_and_matches_select_topk(self):
        cfg = ModelConfig()
        cfg.num_layers, cfg.hidden_size, cfg.max_seq_len, cfg.activation_type = 1, 8, 16, "SiGLU"
        cfg.expert_num, cfg.moe_k, cfg.inter_size, cfg.moe_inter_size, cfg.has_moe_norm, cfg.moe_style = 256, 8, 4, 4, True, 1
        with patch.object(generic_moe.LinearFactory, "create_linear_from_weights", return_value=nn.Linear(8, 256, bias=False).cuda()), patch.object(qwen3_next.FusedMoeFactory, "create_fused_moe", return_value=_RoutedBackend()):
            layer = qwen3_next.Qwen3NextMoeLayer(cfg, ParallelismConfig(), {W.moe_gate: torch.ones(256, 8)}, MoeConfig())
        self.assertIsInstance(layer.select_topk, qwen3_next._Qwen3NextMoeTopk)
        self.assertIs(layer.clone_for_cuda_graph().select_topk, layer.select_topk)
        for rows, id_dtype in ((4, torch.int32), (4093, torch.int64)):
            logits = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
            logits[0] = 0
            f_ids, f_w = torch.empty(rows, 8, device="cuda", dtype=id_dtype), torch.empty(rows, 8, device="cuda", dtype=torch.float32)
            r_ids, r_w = torch.empty(rows, 8, device="cuda", dtype=torch.int32), torch.empty_like(f_w)
            layer.select_topk(logits, f_ids, f_w)
            layer.select_topk.native(logits, r_ids, r_w)
            torch.testing.assert_close(f_ids, r_ids.to(id_dtype), atol=0, rtol=0)
            torch.testing.assert_close(f_w, r_w, atol=2e-7, rtol=2e-6)

    @skipUnless(torch.cuda.is_available(), "CUDA required for side-stream overlap")
    def test_shared_expert_overlap_eager_and_gdn_ba_overlap_graph_parity(self):
        for mode in ("single_gpu", "ep_shared_ar", "ep_shared_replicated"):
            cfg = ModelConfig()
            cfg.num_layers, cfg.hidden_size, cfg.max_seq_len, cfg.activation_type = 1, 8, 16, "SiGLU"
            cfg.expert_num, cfg.moe_k, cfg.inter_size, cfg.moe_inter_size, cfg.moe_style = 4, 2, 4, 4, 2
            par = ParallelismConfig()
            if mode != "single_gpu":
                par.tp_size, par.dp_size, par.ep_size, par.world_size = 2, 2, 4, 4
                par.ffn_tp_size = 2 if mode == "ep_shared_ar" else 1
            gate_proj, moe_gate, shared_proj = nn.Linear(8, 1, bias=False).cuda().to(torch.bfloat16), nn.Linear(8, 4, bias=False).cuda().to(torch.bfloat16), nn.Linear(8, 8, bias=False).cuda().to(torch.bfloat16)
            seen_skip = []

            class _SharedMlp(nn.Module):
                def forward(self, x, skip_allreduce=False, **_kw):
                    seen_skip.append(skip_allreduce)
                    return shared_proj(x)

            weights = {W.moe_gate: torch.ones(4, 8), W.moe_w1: torch.ones(4, 8, 8), W.moe_w2: torch.ones(4, 8, 4), W.ffn_w13: torch.ones(8, 8), W.ffn_w2: torch.ones(4, 8), W.shared_expert_gate: torch.ones(1, 8)}
            with patch.object(generic_moe.LinearFactory, "create_linear_from_weights", side_effect=lambda _w, k, *a, **kw: gate_proj if k == W.shared_expert_gate else moe_gate), patch.object(generic_moe, "SelectTopk", return_value=_select_topk), patch.object(generic_moe, "DenseMLP", return_value=_SharedMlp()), patch.object(qwen3_next.FusedMoeFactory, "create_fused_moe", return_value=_RoutedBackend()):
                layer = qwen3_next.Qwen3NextMoeLayer(cfg, par, weights, MoeConfig())
            self.assertEqual(layer.use_ep_shared_allreduce, mode == "ep_shared_ar")
            ar_mock = Mock(side_effect=lambda t, group=None: t * 2)
            layer.tp_all_reduce = ar_mock
            x = torch.randn(16, 8, device="cuda", dtype=torch.bfloat16)
            out_eager = layer(x)
            out_ref = generic_moe.GenericMoeLayer.forward(layer, x)
            torch.testing.assert_close(out_eager, out_ref, atol=1e-2, rtol=1e-2)
            self.assertEqual(ar_mock.call_count, 2 if mode == "ep_shared_ar" else 0)
            if mode != "ep_shared_ar":
                self.assertTrue(all(not f for f in seen_skip))

        # GDN in_proj ba side-stream overlap + CUDAGraph clone parity
        dev_idx = torch.cuda.current_device()
        dev, bf16 = torch.device("cuda", dev_idx), torch.bfloat16
        hi_s = torch.cuda.Stream(device=dev_idx, priority=-1)
        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim = 2, 4, 128, 128, 4
        cfg.ssm_state_dtype, cfg.conv_state_dtype = DataType.TYPE_BF16, DataType.TYPE_BF16
        par = ParallelismConfig()
        par.tp_size, par.tp_rank = 1, 0
        hidden_size, qkv_dim, qkvz_dim, ba_dim = 256, 8 * 128, 12 * 128, 8
        qkvz_w = torch.randn(hidden_size, qkvz_dim, dtype=bf16, device=dev) * 0.05
        ba_proj, out_proj = nn.Linear(hidden_size, ba_dim, bias=False).to(device=dev, dtype=bf16), nn.Linear(4 * 128, hidden_size, bias=False).to(device=dev, dtype=bf16)
        obs_ba, obs_qkvz = [], []

        class _QuantQkvz(nn.Module):
            def forward(self, x):
                obs_qkvz.append(torch.cuda.current_stream(dev))
                return x @ qkvz_w

            def forward_quantized(self, x_fp8, x_scales):
                obs_qkvz.append(torch.cuda.current_stream(dev))
                return x_fp8.to(bf16) @ qkvz_w

            def supports_forward_quantized_ue8m0(self, m, k):
                return m > 0 and k == hidden_size

        class _BaTracker(nn.Module):
            def enable_skinny_gemm(self):
                pass

            def forward(self, x):
                obs_ba.append(torch.cuda.current_stream(dev))
                return ba_proj(x)

        weights = {W.linear_attn_conv1d_w: torch.randn(qkv_dim, 1, 4, dtype=bf16, device=dev), W.linear_attn_dt_b: torch.randn(4, dtype=torch.float32, device=dev), W.linear_attn_alog: torch.randn(4, dtype=torch.float32, device=dev), W.linear_attn_norm_w: torch.ones(128, dtype=bf16, device=dev), W.linear_attn_qkvz_w: qkvz_w, W.linear_attn_qkvz_s: torch.ones(qkvz_dim // 128, hidden_size // 128, dtype=torch.float32, device=dev), W.linear_attn_ba_w: torch.empty(hidden_size, ba_dim, dtype=bf16, device=dev), W.linear_attn_out_w: torch.empty(512, hidden_size, dtype=bf16, device=dev)}
        with patch.object(qwen3_next.LinearFactory, "create_linear_from_weights", side_effect=lambda _w, k, *a, **kw: _QuantQkvz() if k == W.linear_attn_qkvz_w else (_BaTracker() if k == W.linear_attn_ba_w else out_proj)):
            gdn = qwen3_next.Qwen3NextGatedDeltaNet(cfg, par, weights, 1e-6)
        bs = 8
        ai = PyAttentionInputs()
        ai.is_prefill, ai.is_target_verify = False, False
        ai.sequence_lengths = torch.full((bs,), 4, dtype=torch.int32, device="cpu")
        ai.sequence_lengths_plus_1_device = ai.sequence_lengths.to(dev) + 1
        ai.kv_cache_kernel_block_id = torch.arange(1, bs + 1, dtype=torch.int32, device="cpu").reshape(bs, 1)
        ai.kv_cache_kernel_block_id_device = ai.kv_cache_kernel_block_id.to(dev)
        am = qwen3_next.Qwen3NextMetadata(is_target_verify=False)

        class _FakeDecode(nn.Module):
            head_k_dim, head_v_dim, local_num_k_heads, local_num_v_heads = 128, 128, 2, 4

            def forward(self, mixed_qkv, b, a, *_args, **_kw):
                return mixed_qkv[:, :512].reshape(bs, 4, 128) + (a + b).unsqueeze(-1).to(bf16)

        gdn.decode_gdn = _FakeDecode()
        x_bf16 = torch.randn(bs, hidden_size, device=dev, dtype=bf16)
        x_scales = torch.empty(0, device=dev)

        def _ref(inp):
            mq, z, b, a = gdn.fix_query_key_value_ordering(inp @ qkvz_w, ba_proj(inp))
            return gdn._output_project(gdn.decode_gdn(mq, b, a, ai, None, am), z)

        with torch.cuda.stream(hi_s):
            out_e = gdn.forward_quantized_input(x_bf16, x_scales, None, None, ai, am, x_bf16=x_bf16)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_e, _ref(x_bf16), atol=1e-2, rtol=1e-2)
        self.assertEqual(obs_ba[0].priority, hi_s.priority)
        self.assertNotEqual(obs_ba[0].cuda_stream, hi_s.cuda_stream)
        self.assertEqual(obs_qkvz[0].cuda_stream, hi_s.cuda_stream)
        cloned = gdn.clone_for_cuda_graph()
        with torch.cuda.stream(hi_s):
            _ = cloned.forward_quantized_input(x_bf16, x_scales, None, None, ai, am, x_bf16=x_bf16)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=hi_s):
            g_out = cloned.forward_quantized_input(x_bf16, x_scales, None, None, ai, am, x_bf16=x_bf16)
        rep = torch.randn(bs, hidden_size, device=dev, dtype=bf16)
        x_bf16.copy_(rep)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(g_out, _ref(rep), atol=1e-2, rtol=1e-2)
        g.reset()


if __name__ == "__main__":
    main()
