import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F
import rtp_llm.models_py.modules.hy4flash.flash_mla_decode as flash_mla_decode
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (make_attn_weights, make_indexer_weights as _indexer_weights, make_kernel_args as _kernel_args)
_CUDA = torch.cuda.is_available()
TOL = dict(rtol=1e-2, atol=1e-2)
_REAL_TOL = dict(rtol=2e-2, atol=2e-2)
def _unsplit_flash_mla_ref(
    native_sparse,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float,
    *,
    sigmoid_gate_mul_fp8_fn=None,
):
    B, S, H, _ = q_nope.shape
    T = B * S
    q_heads = ((H + 63) // 64) * 64
    q_ref = torch.zeros((T, q_heads, 576), dtype=torch.bfloat16, device=q_nope.device)
    q_ref[:, :H, :512] = torch.bmm(q_nope.view(T, H, 192).transpose(0, 1), kc).transpose(0, 1)
    q_pe_r, _ = apply_hy4_rope(q_pe, q_pe, cos, sin)
    q_ref[:, :H, 512:] = q_pe_r.view(T, H, 64)
    sink_ref = (F.pad(sink, (0, q_heads - H), value=float("inf")) if q_heads != H else sink)
    o_ref_pad, _, _ = native_sparse(q_ref, kv, indices, scale, d_v=512, attn_sink=sink_ref, topk_length=topk_length)
    attn_hv = torch.bmm(o_ref_pad[:, :H, :].transpose(0, 1), vc.transpose(1, 2))
    v_dim = int(vc.shape[1])
    bf16_out = (
        attn_hv.transpose(0, 1).reshape(T, H, v_dim)
        * torch.sigmoid(gate.float()).to(torch.bfloat16).reshape(T, H, v_dim)
    ).reshape(B, S, H * v_dim)
    if sigmoid_gate_mul_fp8_fn is None:
        return bf16_out
    fp8_out = sigmoid_gate_mul_fp8_fn(attn_hv, gate.reshape(B, S, H * v_dim), B, S, allow_large_t=True)
    return bf16_out, fp8_out
def _attn_weights(args, layer_id=0, device="cpu", sink_scale=1.0, seed=0):
    return make_attn_weights(
        args, layer_id=layer_id, device=device, seed=seed, sink_scale=sink_scale
    )


def _sliding_module(args=None, device="cpu", use_flash=True, sink_scale=1.0, seed=0):
    args = args or _kernel_args()
    lw = _attn_weights(args, sink_scale=sink_scale, seed=seed, device=device)
    module = Hy4GatedMla(args, lw, 0, Hy4Rope(args))
    module.use_flash_mla_decode = use_flash
    return module


def _skip_unless_real_kernel(testcase):
    if torch.cuda.get_device_capability()[0] != 10:
        testcase.skipTest("FlashMLA sparse fwd: SM100-family CI lane")
    try:
        from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

        get_legacy_flash_mla()
    except ImportError:
        testcase.skipTest("flash-mla wheel not importable")
@unittest.skipUnless(_CUDA, "requires CUDA")
class SparseGatherDsaAndStepIndexCacheTest(unittest.TestCase):
    def test_compressed_and_token_dsa_sparse_paged_zero_full_read_and_graph_replay(self,):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.indexer import (Hy4CompressedIndexer, Hy4TokenIndexer,)
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W
        torch.manual_seed(23)
        device = torch.device("cuda")
        B, K_hist = 2, 2300  # > candidate_topk (2048) -> sparse recall active!
        args_fl = Hy4Args(n_layers=1, dim=256, q_lora_rank=128, kv_lora_rank=512, qk_nope=192, qk_rope=64, v_head=256,
            heads=4, swa_heads=4, layer_types=["indexed_attention"], indexer_types=["full"],
            mlp_layer_types=["dense"], indexer_heads=16, indexer_head_dim=128, indexer_compress_ratio=4,
            indexer_group_topk=512, use_compressed_indexer=True, sliding_window=512, engram_layer_ids=[])
        rope_fl = Hy4Rope(args_fl)
        lw_fl = {W.hy4_q_a_w: (torch.randn(128, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_q_a_ln_gamma: torch.ones(128, device=device, dtype=torch.bfloat16),
            args_fl.q_b_key(0): (torch.randn(4 * 256, 128, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4, 192, 512, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_kv_vc: (torch.randn(4, 256, 512, device=device) * 0.04).to(torch.bfloat16),
            args_fl.gate_key(0): (torch.randn(4 * 256, 256, device=device) * 0.04).to(torch.bfloat16),
            args_fl.o_key(0): (torch.randn(256, 4 * 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_post_proj_norm: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.randn(4, device=device) * 0.3,
            W.hy4_indexer_wq: (torch.randn(16 * 128, 128, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_indexer_token_norm: torch.ones(128, device=device, dtype=torch.bfloat16),
            W.hy4_indexer_kv_proj: torch.randn(128, 128, device=device) * 0.04,
            W.hy4_indexer_kgate: torch.randn(128, 128, device=device) * 0.04,
            W.hy4_indexer_key_norm: torch.ones(128, device=device),
            W.hy4_indexer_ape: torch.randn(4, 128, device=device) * 0.04}
        idx_fl = Hy4CompressedIndexer(args_fl, lw_fl, rope_fl)
        attn_fl = Hy4GatedMla(args_fl, lw_fl, 0, rope_fl, indexer=idx_fl)
        for S in (1, 4):
            starts_list = [1200, K_hist]  # ragged mixed batch: 1 short + 1 long
            kv_cache = build_paged_test_cache(args_fl, tokens_per_block=64, num_blocks=120, device=device)
            for g in kv_cache.get_layer_cache_groups(0):
                g.kv_cache_base.copy_((torch.randn_like(g.kv_cache_base.float()) * 0.2).to(torch.bfloat16))
            attn_in = build_paged_test_attention_inputs(
                [s + S for s in starts_list], tokens_per_block=64, device=device
            )
            hidden = (torch.randn(B, S, 256, device=device) * 0.3).to(torch.bfloat16)
            starts_t = torch.tensor(starts_list, dtype=torch.long, device=device)
            pos = ((starts_t[:, None] + torch.arange(S, device=device)) .unsqueeze(0) .expand(3, -1, -1))
            cache_sparse = PagedHy4Cache(args_fl, kv_cache, attn_in, starts_t, S, device)
            full_reads = []
            orig_read_full = cache_sparse.read_full
            def spy_read_full(*a, **k):
                full_reads.append(1)
                return orig_read_full(*a, **k)
            cache_sparse.read_full = spy_read_full
            with torch.inference_mode():
                attn_fl.use_flash_mla_decode = True
                got, _ = attn_fl._forward_impl(hidden, pos, cache=cache_sparse,
                    indexer_position_ids=cache_sparse.indexer_position_ids)
            if S == 1:
                self.assertEqual(len(full_reads), 0, "sparse decode must NEVER call read_full!")
            cache_eager = PagedHy4Cache(args_fl, kv_cache, attn_in, starts_t, S, device)
            with torch.inference_mode():
                attn_fl.use_flash_mla_decode = False
                ref, _ = attn_fl._forward_impl(hidden, pos, cache=cache_eager,
                    indexer_position_ids=cache_eager.indexer_position_ids)
            attn_fl.use_flash_mla_decode = True
            torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)
        args_fp8 = Hy4Args(n_layers=2, dim=256, q_lora_rank=128, kv_lora_rank=512, qk_nope=192, qk_rope=64,
            v_head=256, heads=4, swa_heads=4, layer_types=["indexed_attention", "indexed_attention"],
            indexer_types=["full", "shared"], mlp_layer_types=["dense", "dense"], indexer_heads=32,
            indexer_head_dim=128, index_topk=2048, use_compressed_indexer=False, sandwich_norm=False,
            sliding_window=0, engram_layer_ids=[])
        rope_fp8 = Hy4Rope(args_fp8)
        lw0 = {W.hy4_q_a_w: (torch.randn(128, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_q_a_ln_gamma: torch.ones(128, device=device, dtype=torch.bfloat16),
            args_fp8.q_b_key(0): (torch.randn(4 * 256, 128, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4, 192, 512, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_kv_vc: (torch.randn(4, 256, 512, device=device) * 0.04).to(torch.bfloat16),
            args_fp8.gate_key(0): (torch.randn(4 * 256, 256, device=device) * 0.04).to(torch.bfloat16),
            args_fp8.o_key(0): (torch.randn(256, 4 * 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_attn_sink: torch.randn(4, device=device) * 0.3,
            W.hy4_indexer_wq: (torch.randn(32 * 128, 128, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_indexer_key_norm: torch.ones(128, device=device, dtype=torch.bfloat16),
            W.hy4_indexer_key_norm_b: torch.zeros(128, device=device, dtype=torch.bfloat16),
            W.hy4_indexer_head_w: (torch.randn(32, 256, device=device) * 0.04).to(torch.bfloat16)}
        lw1 = dict(lw0)
        lw1[args_fp8.q_b_key(1)] = lw0[args_fp8.q_b_key(0)]
        lw1[args_fp8.gate_key(1)] = lw0[args_fp8.gate_key(0)]
        lw1[args_fp8.o_key(1)] = lw0[args_fp8.o_key(0)]
        idx_tok = Hy4TokenIndexer(args_fp8, lw0, rope_fp8)
        attn0 = Hy4GatedMla(args_fp8, lw0, 0, rope_fp8, indexer=idx_tok)
        attn1 = Hy4GatedMla(args_fp8, lw1, 1, rope_fp8, indexer=None)
        starts_list = [1200, 2300]
        kv_cache2 = build_paged_test_cache(args_fp8, tokens_per_block=64, num_blocks=120, device=device)
        for lid in (0, 1):
            for g in kv_cache2.get_layer_cache_groups(lid):
                g.kv_cache_base.copy_((torch.randn_like(g.kv_cache_base.float()) * 0.2).to(torch.bfloat16))
        attn_in2 = build_paged_test_attention_inputs([s + 1 for s in starts_list], tokens_per_block=64, device=device)
        starts_t = torch.tensor(starts_list, dtype=torch.long, device=device)
        hidden = (torch.randn(B, 1, 256, device=device) * 0.3).to(torch.bfloat16)
        pos = starts_t.view(1, B, 1).expand(3, B, 1).contiguous()
        cache_g = PagedHy4Cache(args_fp8, kv_cache2, attn_in2, starts_t, 1, device, graph_mode=True)
        full_reads2 = []
        orig_rf2 = cache_g.read_full
        cache_g.read_full = lambda *a, **k: (full_reads2.append(1), orig_rf2(*a, **k))[1]
        with torch.inference_mode():
            o0, shared = attn0._forward_impl(hidden, pos, cache=cache_g)
            o1, _ = attn1._forward_impl(o0, pos, cache=cache_g, shared_topk_indices=shared)
            self.assertEqual(len(full_reads2), 0)
            out_buf = torch.empty_like(o1)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                t0, sh = attn0._forward_impl(hidden, pos, cache=cache_g)
                t1, _ = attn1._forward_impl(t0, pos, cache=cache_g, shared_topk_indices=sh)
                out_buf.copy_(t1)
            hidden.copy_((torch.randn_like(hidden.float()) * 0.4).to(torch.bfloat16))
            cache_g.write_starts_t.copy_(torch.tensor([1100, 2250], dtype=torch.long, device=device))
            cache_g.ends.copy_(cache_g.write_starts_t + 1)
            pos.copy_(cache_g.write_starts_t.view(1, B, 1).expand(3, B, 1))
            g.replay()
            torch.cuda.synchronize()
            ref0, sh_ref = attn0._forward_impl(hidden, pos, cache=cache_g)
            ref1, _ = attn1._forward_impl(ref0, pos, cache=cache_g, shared_topk_indices=sh_ref)
            torch.testing.assert_close(out_buf, ref1, rtol=1e-2, atol=1e-2)
    def test_step_index_cache_hoists_under_inference_and_cuda_graph(self):
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode
        device = torch.device("cuda")
        ends = torch.tensor([128, 512, 300, 512], dtype=torch.long, device=device)
        table = torch.arange(4 * 4, dtype=torch.int32, device=device).view(4, 4)
        calls = []
        orig = flash_mla_decode._hy4_window_to_phys_slots_kernel
        class _SpyKernel:
            def __getitem__(self, grid):
                calls.append(1)
                return orig[grid]
        flash_mla_decode._hy4_window_to_phys_slots_kernel = _SpyKernel()
        try:
            with torch.inference_mode():
                sc_warm = {}
                for _ in range(4):
                    i_w, l_w = flash_mla_decode._build_window_phys_slots(
                        ends, table, 1, 512, 512, 128, 128, 16, step_index_cache=sc_warm
                    )
                self.assertEqual(len(calls), 1)
                calls.clear()
                idx_buf = torch.empty_like(i_w)
                len_buf = torch.empty_like(l_w)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    sc_cap = {}
                    for _ in range(4):
                        gi, gl = flash_mla_decode._build_window_phys_slots(
                            ends, table, 1, 512, 512, 128, 128, 16, step_index_cache=sc_cap
                        )
                    idx_buf.copy_(gi)
                    len_buf.copy_(gl)
                self.assertEqual(len(calls), 1)
                ends.copy_(torch.tensor([64, 250, 512, 17], dtype=torch.long, device=device))
                g.replay()
                torch.cuda.synchronize()
                flash_mla_decode._hy4_window_to_phys_slots_kernel = orig
                ref_i, ref_l = flash_mla_decode._build_window_phys_slots(ends, table, 1, 512, 512, 128, 128, 16)
                self.assertTrue(torch.equal(idx_buf, ref_i))
                self.assertTrue(torch.equal(len_buf, ref_l))
        finally:
            flash_mla_decode._hy4_window_to_phys_slots_kernel = orig
    def test_wave_c_q_rope_into_and_gate_fp8_ue8m0_and_direct_paged_graph(self):
        from rtp_llm.models_py.modules.hy4flash import (fused_kv_write, ihc_epilogue_kernels,)
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W
        device = torch.device("cuda")
        torch.manual_seed(11)
        for B, S, H in ((1, 1, 64), (4, 1, 32), (1, 128, 64), (2, 3, 4)):
            q_full = (torch.randn(B, S, H, 256, device=device) * 0.3).to(torch.bfloat16)
            q_rot = q_full[..., 192:]
            cos = torch.randn(B, S, 64, device=device, dtype=torch.float32)
            sin = torch.randn(B, S, 64, device=device, dtype=torch.float32)
            q_abs = torch.empty(B * S, H, 576, device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                hit = fused_kv_write.fused_q_rope_into(q_rot, cos, sin, q_abs[..., 512:])
                self.assertTrue(hit)
                ref, _ = apply_hy4_rope(q_rot, q_rot.new_empty(B, S, 0, 64), cos, sin)
            self.assertTrue(
                torch.equal(q_abs[..., 512:], ref.reshape(B * S, H, 64)),
                f"fused_q_rope_into mismatch at B={B} S={S} H={H}",
            )
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (sgl_per_token_group_quant_fp8,)
        for B, S, H in ((1, 1, 32), (16, 1, 64)):
            T = B * S
            attn_hv = (torch.randn(H, T, 256, device=device) * 0.4).to(torch.bfloat16)
            gate = (torch.randn(B, S, H * 256, device=device) * 0.4).to(torch.bfloat16)
            with torch.inference_mode():
                res = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(attn_hv, gate, B, S)
                self.assertIsNotNone(res)
                got_q, got_s = res
                bf16_g = ihc_epilogue_kernels.sigmoid_gate_mul_flash(attn_hv, gate, B, S)
                ref_q, ref_s = sgl_per_token_group_quant_fp8(bf16_g.reshape(T, H * 256), group_size=128,
                    column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
            self.assertTrue(torch.equal(got_s, ref_s))
            self.assertEqual((got_q.float() - ref_q.float()).abs().max().item(), 0.0)
        with torch.inference_mode():
            big_hv = torch.randn(4, 128, 256, device=device, dtype=torch.bfloat16)
            big_g = torch.randn(1, 128, 4 * 256, device=device, dtype=torch.bfloat16)
            self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(big_hv, big_g, 1, 128))
        args = Hy4Args(n_layers=1, dim=256, q_lora_rank=512, kv_lora_rank=512, qk_nope=192, qk_rope=64, v_head=256,
            heads=4, swa_heads=4, layer_types=["sliding_attention"], mlp_layer_types=["dense"], sliding_window=64,
            engram_layer_ids=[])
        rope = Hy4Rope(args)
        lw = {W.hy4_q_a_w: (torch.randn(512, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_q_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_q_b_w: (torch.randn(4 * 256, 512, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4 * 192 * 512, device=device) * 0.03).to(torch.bfloat16),
            W.hy4_kv_vc: (torch.randn(4 * 256 * 512, device=device) * 0.03).to(torch.bfloat16),
            W.hy4_gate_w: (torch.randn(4 * 256, 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_o_w: (torch.randn(256, 4 * 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_post_proj_norm: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.zeros(4, device=device, dtype=torch.float32)}
        mod = Hy4GatedMla(args, lw, 0, rope)
        B = 2
        kv_cache = build_paged_test_cache(args, tokens_per_block=64, num_blocks=16, device=device)
        for grp in kv_cache.get_layer_cache_groups(0):
            grp.kv_cache_base.normal_(0, 0.05)
        attn_in = build_paged_test_attention_inputs([128, 128], tokens_per_block=64, device=device)
        starts_t = torch.tensor([40, 80], dtype=torch.long, device=device)
        pos = starts_t.view(1, B, 1).expand(3, B, 1).clone()
        hidden = (torch.randn(B, 1, 256, device=device) * 0.3).to(torch.bfloat16)
        out_buf = torch.empty_like(hidden)
        with torch.inference_mode():
            cache_g = PagedHy4Cache(args, kv_cache, attn_in, starts_t, 1, device, graph_mode=True)
            mod._forward_impl(hidden, pos, cache=cache_g, step_index_cache={})
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cache_cap = PagedHy4Cache(args, kv_cache, attn_in, starts_t, 1, device, graph_mode=True)
                res, _ = mod._forward_impl(hidden, pos, cache=cache_cap, step_index_cache={})
                out_buf.copy_(res)
            hidden.normal_(0, 0.3)
            starts_t.copy_(torch.tensor([55, 95], dtype=torch.long, device=device))
            pos.copy_(starts_t.view(1, B, 1).expand(3, B, 1))
            g.replay()
            torch.cuda.synchronize()
            cache_ref = PagedHy4Cache(args, kv_cache, attn_in, starts_t, 1, device)
            mod.use_flash_mla_decode = False
            ref, _ = mod._forward_impl(hidden, pos, cache=cache_ref)
            mod.use_flash_mla_decode = True
        torch.testing.assert_close(out_buf, ref, rtol=3e-2, atol=3e-2)
@unittest.skipUnless(_CUDA, "requires CUDA")
class SplitKvAndFusedAttentionCoreTest(unittest.TestCase):
    def test_splitkv_and_fused_core_parity_fp8_edge_sinks_and_graph(self):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.utils.flash_mla_legacy import (
            flash_mla_sparse_fwd as native_sparse,
        )
        from rtp_llm.models_py.modules.hy4flash.ihc_epilogue_kernels import (sigmoid_gate_mul_flash_fp8_ue8m0,)
        device = torch.device("cuda")
        torch.manual_seed(42)
        def dequant_ue8m0(q_fp8: torch.Tensor, s_i32: torch.Tensor) -> torch.Tensor:
            T_in, D_in = q_fp8.shape
            s_u8 = s_i32.contiguous().view(torch.uint8)[:, : (D_in // 128)]
            s_f32 = (s_u8.to(torch.int32) << 23).view(torch.float32)
            return (q_fp8.to(torch.float32).view(T_in, D_in // 128, 128) * s_f32.unsqueeze(-1)).view(T_in, D_in)
        for H, topk, kv_list, force_ns in (
            (5, 2048, [2048, 300, 17, 1], 4),
            (32, 2048, [2048, 512, 17, 1], 2),
            (32, 2112, [2112, 512, 17, 1], 3),
            (32, 2048, [2048, 300, 17, 1], 8),
            (64, 512, [512, 130, 5, 1], 4),
            (32, 4608, [4500, 700, 17, 1], 24),
            (32, 4608, [4500, 700, 17, 1], 3),
        ):
            B, S = len(kv_list), 1
            T = B * S
            q_heads = ((H + 63) // 64) * 64
            ns = force_ns
            chunk = topk // ns
            q_nope = (torch.randn(B, S, H, 192, device=device) * 0.25).to(torch.bfloat16)
            q_pe = (torch.randn(B, S, H, 64, device=device) * 0.25).to(torch.bfloat16)
            kc = (torch.randn(H, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc = (torch.randn(H, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            gate = (torch.randn(B, S, H, 256, device=device) * 0.5).to(torch.bfloat16)
            pos = torch.tensor(kv_list, device=device, dtype=torch.long).view(B, 1)
            rope = Hy4Rope(_kernel_args())
            cos, sin = rope.cos_sin(pos, "indexed_attention")
            s_kv = topk * B
            kv = (torch.randn(s_kv, 1, 576, device=device) * 0.3).to(torch.bfloat16)
            indices = torch.full((T, 1, topk), -1, dtype=torch.int32, device=device)
            topk_len = torch.tensor(kv_list, dtype=torch.int32, device=device)
            for bi, ln in enumerate(kv_list):
                indices[bi, 0, :ln] = (torch.arange(ln, dtype=torch.int32, device=device) + bi * topk)
            scale = 256.0**-0.5
            for sink_mode in ("normal", "heavy", "neg_inf", "pos_inf"):
                if sink_mode == "normal":
                    sink = torch.randn(H, device=device, dtype=torch.float32) * 0.8
                elif sink_mode == "heavy":
                    sink = torch.randn(H, device=device, dtype=torch.float32) * 8.0
                elif sink_mode == "neg_inf":
                    sink = torch.full((H,), float("-inf"), device=device, dtype=torch.float32)
                else:
                    sink = torch.full((H,), float("inf"), device=device, dtype=torch.float32)
                with torch.inference_mode():
                    bf16_ref, fp8_ref = _unsplit_flash_mla_ref(native_sparse, q_nope, q_pe, kc, vc, gate, sink, kv,
                        indices, topk_len, cos, sin, scale, sigmoid_gate_mul_fp8_fn=sigmoid_gate_mul_flash_fp8_ue8m0)
                    fp8_ref_deq = (dequant_ue8m0(fp8_ref[0], fp8_ref[1]) if fp8_ref is not None else None)
                    q_nope_abs = torch.empty((T, H, 512), dtype=torch.bfloat16, device=device)
                    torch.bmm(q_nope.view(T, H, 192).transpose(0, 1), kc, out=q_nope_abs.transpose(0, 1))
                    q_sp, slen_sp = flash_mla_decode._q_rope_split_pack(
                        q_nope_abs, q_pe, q_pe_cos_sin=(cos, sin),
                        q_heads=q_heads, ns=ns, chunk=chunk, topk_length=topk_len,
                    )
                    o_sp, _, lse_sp = native_sparse(q_sp, kv, indices.view(T * ns, 1, chunk), scale, d_v=512,
                        attn_sink=None, topk_length=slen_sp)
                    attn_ht = flash_mla_decode._splitkv_lse_sink_combine(
                        o_sp, lse_sp, sink, topk_len, T, H, ns, chunk
                    )
                    attn_hv_got = torch.bmm(attn_ht, vc.transpose(1, 2))
                    bf16_got = (
                        attn_hv_got.transpose(0, 1).reshape(T, H, 256)
                        * torch.sigmoid(gate.float()).to(torch.bfloat16).reshape(T, H, 256)
                    ).reshape(B, S, H * 256)
                    fp8_got = sigmoid_gate_mul_flash_fp8_ue8m0(
                        attn_hv_got, gate.reshape(B, S, H * 256), B, S, allow_large_t=True
                    )
                    fp8_got_deq = (dequant_ue8m0(fp8_got[0], fp8_got[1]) if fp8_got is not None else None)
                self.assertFalse(torch.isnan(bf16_got).any(), f"NaN in bf16 H={H} ns={ns} sink={sink_mode}")
                if fp8_got_deq is not None:
                    self.assertFalse(torch.isnan(fp8_got_deq).any(), f"NaN in fp8 H={H} ns={ns} sink={sink_mode}")
                if sink_mode == "pos_inf":
                    self.assertEqual(bf16_got.abs().max().item(), 0.0)
                    if fp8_got_deq is not None:
                        self.assertEqual(fp8_got_deq.abs().max().item(), 0.0)
                else:
                    torch.testing.assert_close(bf16_got, bf16_ref, rtol=1.5e-2, atol=1.5e-2)
                    if fp8_got_deq is not None and fp8_ref_deq is not None:
                        torch.testing.assert_close(fp8_got_deq, fp8_ref_deq, rtol=8e-2, atol=2e-2)
        B_g, S_g, H_g, topk_g = 2, 6, 32, 2048
        T_g = B_g * S_g
        q_nope_g = (torch.randn(B_g, S_g, H_g, 192, device=device) * 0.25).to(torch.bfloat16)
        q_pe_g = (torch.randn(B_g, S_g, H_g, 64, device=device) * 0.25).to(torch.bfloat16)
        kc_g = (torch.randn(H_g, 192, 512, device=device) * 0.05).to(torch.bfloat16)
        vc_g = (torch.randn(H_g, 256, 512, device=device) * 0.05).to(torch.bfloat16)
        gate_g = (torch.randn(B_g, S_g, H_g, 256, device=device) * 0.5).to(torch.bfloat16)
        sink_g = torch.randn(H_g, device=device, dtype=torch.float32) * 0.5
        kv_g = (torch.randn(B_g * topk_g, 1, 576, device=device) * 0.3).to(torch.bfloat16)
        dummy_lat = kv_g[:1, 0, :512].expand(B_g, 1, 512)
        dummy_rope = kv_g[:1, 0, 512:].expand(B_g, 1, 64)
        idx_g = torch.full((T_g, 1, topk_g), -1, dtype=torch.int32, device=device)
        tlen_g = torch.tensor([2048] * S_g + [200] * S_g, dtype=torch.int32, device=device)
        for ti in range(T_g):
            ln = int(tlen_g[ti].item())
            idx_g[ti, 0, :ln] = torch.arange(ln, dtype=torch.int32, device=device) + (ti // S_g) * topk_g
        lens_g = torch.tensor([2048, 200], dtype=torch.long, device=device)
        pos_g = (lens_g[:, None] - S_g + torch.arange(S_g, device=device)).contiguous()
        cos_g, sin_g = rope.cos_sin(pos_g, "indexed_attention")
        def run_graph_step():
            return flash_mla_decode._flash_mla_decode(q_nope=q_nope_g, q_pe=q_pe_g, kc=kc_g, vc=vc_g, gate=gate_g,
                sink=sink_g, latent_full=dummy_lat, rope_full=dummy_rope, kv_lens=lens_g, q_len=S_g, window=None,
                scale=256.0**-0.5, indices_override=(idx_g, tlen_g), kv_override=kv_g, q_pe_cos_sin=(cos_g, sin_g),
                return_fp8_ue8m0=True)
        with torch.inference_mode():
            for _ in range(3):
                run_graph_step()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap_q, cap_s = run_graph_step()
            q_nope_g.normal_(0, 0.25)
            q_pe_g.normal_(0, 0.25)
            gate_g.normal_(0, 0.5)
            tlen_g.copy_(torch.tensor([15] * S_g + [1900] * S_g, dtype=torch.int32, device=device))
            idx_g.fill_(-1)
            for ti in range(T_g):
                ln = int(tlen_g[ti].item())
                idx_g[ti, 0, :ln] = torch.arange(ln, dtype=torch.int32, device=device) + (ti // S_g) * topk_g
            g.replay()
            torch.cuda.synchronize()
            ref_q, ref_s = run_graph_step()
        self.assertTrue(torch.equal(cap_q, ref_q))
        self.assertTrue(torch.equal(cap_s, ref_s))
        B_w, S_w, H_w, seq_w, raw_w = 1, 6, 32, 128, 4126
        n_pages_w = (raw_w + seq_w - 1) // seq_w
        n_blocks_w = n_pages_w + 2
        kv_w = (torch.randn(n_blocks_w * seq_w, 1, 576, device=device) * 0.25).to(torch.bfloat16)
        tbl_w = torch.arange(n_pages_w, dtype=torch.int32, device=device).view(1, n_pages_w)
        ends_w = torch.tensor([raw_w], dtype=torch.long, device=device)
        qn_w = (torch.randn(B_w, S_w, H_w, 192, device=device) * 0.2).to(torch.bfloat16)
        qp_w = (torch.randn(B_w, S_w, H_w, 64, device=device) * 0.2).to(torch.bfloat16)
        kc_w = (torch.randn(H_w, 192, 512, device=device) * 0.05).to(torch.bfloat16)
        vc_w = (torch.randn(H_w, 256, 512, device=device) * 0.05).to(torch.bfloat16)
        gt_w = (torch.randn(B_w, S_w, H_w, 256, device=device) * 0.4).to(torch.bfloat16)
        sk_w = torch.randn(H_w, device=device, dtype=torch.float32) * 0.5
        pos_w = (ends_w[:, None] - S_w + torch.arange(S_w, device=device)).contiguous()
        cs_w, sn_w = rope.cos_sin(pos_w, "indexed_attention")
        with torch.inference_mode():
            idx_w, len_w = flash_mla_decode._build_window_phys_slots(
                ends_w, tbl_w, S_w, None, raw_w, seq_w, seq_w, n_blocks_w
            )
            ns_w = flash_mla_decode._choose_split_kv(B_w * S_w, int(idx_w.shape[-1]))
            self.assertGreater(ns_w, 1)
            out_sp_w = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=qn_w, q_pe=qp_w, kc=kc_w, vc=vc_w, gate=gt_w, sink=sk_w,
                kv_3d=kv_w, table=tbl_w, seq=seq_w, stride_slots=seq_w,
                n_blocks=n_blocks_w, ends=ends_w, q_len=S_w, window=None,
                max_width=raw_w, scale=256.0**-0.5, q_pe_cos_sin=(cs_w, sn_w))
            ref_w = _unsplit_flash_mla_ref(
                native_sparse, qn_w, qp_w, kc_w, vc_w, gt_w, sk_w,
                kv_w, idx_w, len_w, cs_w, sn_w, 256.0**-0.5,
            )
        torch.testing.assert_close(out_sp_w, ref_w, rtol=1.5e-2, atol=1.5e-2)
    def test_head128_folded_dense_dfly_and_swa_prefill(self):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.utils.flash_mla_legacy import (
            flash_mla_sparse_fwd as native_sparse,
        )
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
        device = torch.device("cuda")
        torch.manual_seed(7)
        rope = Hy4Rope(_kernel_args())
        seq = 128
        def _ref_head64(
            qn, qp, kc, vc, gate, sink, kv_3d, tbl, n_blocks, ends, S, window, max_w, cos_sin=None, q_pos=None
        ):
            B, _, H, _ = qn.shape
            T = B * S
            idx, tlen = flash_mla_decode._build_window_phys_slots(
                ends, tbl, S, window, max_w, seq, seq, n_blocks, q_positions=q_pos
            )
            q_ref = torch.zeros((T, 64, 576), dtype=torch.bfloat16, device=device)
            q_ref[:, :H, :512] = torch.bmm(qn.view(T, H, 192).transpose(0, 1), kc).transpose(0, 1)
            if cos_sin is not None:
                qp_r, _ = apply_hy4_rope(qp, qp, cos_sin[0], cos_sin[1])
                q_ref[:, :H, 512:] = qp_r.view(T, H, 64)
            else:
                q_ref[:, :H, 512:] = qp.view(T, H, 64)
            sk_pad = F.pad(sink, (0, 64 - H), value=float("inf"))
            o_r, _, _ = native_sparse(q_ref, kv_3d, idx, 256.0**-0.5, d_v=512, attn_sink=sk_pad, topk_length=tlen)
            ahv = torch.bmm(o_r[:, :H, :].transpose(0, 1), vc.transpose(1, 2))
            return (
                ahv.transpose(0, 1).reshape(T, H, 256)
                * torch.sigmoid(gate.float()).to(torch.bfloat16).reshape(T, H, 256)
            ).reshape(B, S, H * 256)
        for H, ends_list, max_w, sink_mode in [
            (32, [6, 7, 130, 4126], 4126, "normal"),
            (32, [6, 1024], 1024, "neg_inf"),
            (32, [1200, 6], 1200, "pos_inf"),
            (64, [6, 1500], 1500, "normal"),
        ]:
            B, S = len(ends_list), 6
            n_pages = (max_w + seq - 1) // seq
            n_blocks = B * n_pages + 4
            kv = (torch.randn(n_blocks * seq, 1, 576, device=device) * 0.2).to(torch.bfloat16)
            tbl = torch.arange(B * n_pages, dtype=torch.int32, device=device).view(B, n_pages)
            ends = torch.tensor(ends_list, dtype=torch.long, device=device)
            qn = (torch.randn(B, S, H, 192, device=device) * 0.2).to(torch.bfloat16)
            qp = (torch.randn(B, S, H, 64, device=device) * 0.2).to(torch.bfloat16)
            kc = (torch.randn(H, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc = (torch.randn(H, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            gt = (torch.randn(B, S, H, 256, device=device) * 0.4).to(torch.bfloat16)
            if sink_mode == "normal":
                sk = torch.randn(H, device=device, dtype=torch.float32) * 0.8
            elif sink_mode == "neg_inf":
                sk = torch.full((H,), float("-inf"), device=device, dtype=torch.float32)
            else:
                sk = torch.full((H,), float("inf"), device=device, dtype=torch.float32)
            pos = (ends[:, None] - S + torch.arange(S, device=device)).clamp(min=0).contiguous()
            cs, sn = rope.cos_sin(pos, "indexed_attention")
            scache = {}
            with torch.inference_mode():
                got = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn, q_pe=qp, kc=kc, vc=vc, gate=gt, sink=sk,
                    kv_3d=kv, table=tbl, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                    ends=ends, q_len=S, window=None, max_width=max_w, scale=256.0**-0.5,
                    step_index_cache=scache, q_pe_cos_sin=(cs, sn))
                got2 = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn, q_pe=qp, kc=kc, vc=vc, gate=gt, sink=sk,
                    kv_3d=kv, table=tbl, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                    ends=ends, q_len=S, window=None, max_width=max_w, scale=256.0**-0.5,
                    step_index_cache=scache, q_pe_cos_sin=(cs, sn))
                ref = _ref_head64(qn, qp, kc, vc, gt, sk, kv, tbl, n_blocks, ends, S, None, max_w, cos_sin=(cs, sn))
            self.assertFalse(torch.isnan(got).any())
            self.assertTrue(torch.equal(got, got2))
            self.assertTrue(any(k[0] == "phys_dense_fold" for k in scache if k != "_keepalive"))
            if sink_mode == "pos_inf":
                self.assertEqual(got.abs().max().item(), 0.0)
            else:
                torch.testing.assert_close(got, ref, rtol=1.5e-2, atol=1.5e-2)
        B_g, S_g, H_g, max_w_g = 2, 6, 32, 2048
        n_pages_g = (max_w_g + seq - 1) // seq
        n_blocks_g = B_g * n_pages_g + 2
        kv_g = (torch.randn(n_blocks_g * seq, 1, 576, device=device) * 0.2).to(torch.bfloat16)
        tbl_g = torch.arange(B_g * n_pages_g, dtype=torch.int32, device=device).view(B_g, n_pages_g)
        ends_g = torch.tensor([2048, 300], dtype=torch.long, device=device)
        qn_g = (torch.randn(B_g, S_g, H_g, 192, device=device) * 0.2).to(torch.bfloat16)
        qp_g = (torch.randn(B_g, S_g, H_g, 64, device=device) * 0.2).to(torch.bfloat16)
        kc_g = (torch.randn(H_g, 192, 512, device=device) * 0.05).to(torch.bfloat16)
        vc_g = (torch.randn(H_g, 256, 512, device=device) * 0.05).to(torch.bfloat16)
        gt_g = (torch.randn(B_g, S_g, H_g, 256, device=device) * 0.4).to(torch.bfloat16)
        sk_g = torch.randn(H_g, device=device, dtype=torch.float32) * 0.5
        pos_g = (ends_g[:, None] - S_g + torch.arange(S_g, device=device)).contiguous()
        cs_g, sn_g = rope.cos_sin(pos_g, "indexed_attention")
        def _run_dfly_graph():
            sc = {}
            return flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=qn_g, q_pe=qp_g, kc=kc_g, vc=vc_g, gate=gt_g, sink=sk_g,
                kv_3d=kv_g, table=tbl_g, seq=seq, stride_slots=seq, n_blocks=n_blocks_g,
                ends=ends_g, q_len=S_g, window=None, max_width=max_w_g, scale=256.0**-0.5,
                step_index_cache=sc, q_pe_cos_sin=(cs_g, sn_g), return_fp8_ue8m0=True)
        with torch.inference_mode():
            for _ in range(3):
                _run_dfly_graph()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap_q, cap_s = _run_dfly_graph()
            qn_g.normal_(0, 0.2)
            qp_g.normal_(0, 0.2)
            gt_g.normal_(0, 0.4)
            ends_g.copy_(torch.tensor([6, 1800], dtype=torch.long, device=device))
            g.replay()
            torch.cuda.synchronize()
            ref_q, ref_s = _run_dfly_graph()
        self.assertTrue(torch.equal(cap_q, ref_q))
        self.assertTrue(torch.equal(cap_s, ref_s))
        H_s, W_s = 32, 512
        for S_s, total_kv, use_cp_zigzag in [(652, 652, False), (1024, 4096, True)]:
            n_pages_s = (total_kv + seq - 1) // seq
            n_blocks_s = n_pages_s + 2
            kv_s = (torch.randn(n_blocks_s * seq, 1, 576, device=device) * 0.2).to(torch.bfloat16)
            tbl_s = torch.arange(n_pages_s, dtype=torch.int32, device=device).view(1, n_pages_s)
            ends_s = torch.tensor([total_kv], dtype=torch.long, device=device)
            qn_s = (torch.randn(1, S_s, H_s, 192, device=device) * 0.2).to(torch.bfloat16)
            qp_s = (torch.randn(1, S_s, H_s, 64, device=device) * 0.2).to(torch.bfloat16)
            kc_s = (torch.randn(H_s, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc_s = (torch.randn(H_s, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            gt_s = (torch.randn(1, S_s, H_s, 256, device=device) * 0.4).to(torch.bfloat16)
            sk_s = torch.randn(H_s, device=device, dtype=torch.float32) * 0.6
            if use_cp_zigzag:
                half = S_s // 2
                q_pos_s = torch.cat([
                    torch.arange(0, half, dtype=torch.long, device=device),
                    torch.arange(total_kv - half, total_kv, dtype=torch.long, device=device),
                ]).view(1, S_s)
                align_s = 4
            else:
                q_pos_s = None
                align_s = 0
            pos_s = q_pos_s if q_pos_s is not None else torch.arange(S_s, dtype=torch.long, device=device).view(1, S_s)
            cs_s, sn_s = rope.cos_sin(pos_s, "sliding_attention")
            sc_swa = {}
            with torch.inference_mode():
                got_s = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn_s, q_pe=qp_s, kc=kc_s, vc=vc_s, gate=gt_s, sink=sk_s,
                    kv_3d=kv_s, table=tbl_s, seq=seq, stride_slots=seq, n_blocks=n_blocks_s,
                    ends=ends_s, q_len=S_s, window=W_s, max_width=W_s, scale=256.0**-0.5,
                    step_index_cache=sc_swa, q_pe_cos_sin=(cs_s, sn_s),
                    q_positions=q_pos_s, consecutive_group_align=align_s)
                ref_s = _ref_head64(
                    qn_s, qp_s, kc_s, vc_s, gt_s, sk_s, kv_s, tbl_s, n_blocks_s,
                    ends_s, S_s, W_s, W_s, cos_sin=(cs_s, sn_s), q_pos=q_pos_s,
                )
            self.assertFalse(torch.isnan(got_s).any())
            self.assertTrue(any(k[0] == "phys_swa_fold" for k in sc_swa if k != "_keepalive"))
            torch.testing.assert_close(got_s, ref_s, rtol=1.5e-2, atol=1.5e-2)
class UnifiedRaggedCpAttentionParityTest(unittest.TestCase):
    @staticmethod
    def _run_cp_pair(
        args,
        mla,
        prefix_lens,
        segs_spec,
        S_local,
        device,
        *,
        tokens_per_block=64,
        shared_in_fast=None,
        shared_in_ref=None,
        step_cache_fast=None,
        step_cache_ref=None,
    ):
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        B_req = len(prefix_lens)
        new_lens = [sum(int(rq) for _, _, _, rq, _ in segs_b) for segs_b in segs_spec]
        req_totals = [p + l for p, l in zip(prefix_lens, new_lens)]
        req_ranges = []
        off = 0
        for p, l in zip(prefix_lens, new_lens):
            req_ranges.append((off, l, p, p + l))
            off += l
        req_segs = tuple(
            tuple(
                _CpSeg(
                    req_idx=b,
                    s0=s0,
                    s1=s1,
                    q_start=qs,
                    real_q=rq,
                    kv_end=ke,
                )
                for (s0, s1, qs, rq, ke) in segs_b
            )
            for b, segs_b in enumerate(segs_spec)
        )
        plan = CpPrefillPlan(
            cp_ctx=None,
            B_req=B_req,
            req_ranges=tuple(req_ranges),
            req_totals=tuple(req_totals),
            req_segs=req_segs,
        )

        max_tot = max(max(req_totals, default=1), 1)
        blocks_per_req = (max_tot + tokens_per_block - 1) // tokens_per_block
        n_blocks = max(B_req * blocks_per_req + 8, 16)
        kv_fast = build_paged_test_cache(
            args, tokens_per_block=tokens_per_block, num_blocks=n_blocks, device="cuda"
        )
        attn_fast = build_paged_test_attention_inputs(
            [max(t, 1) for t in req_totals],
            tokens_per_block=tokens_per_block,
            device="cuda",
        )
        # Seed pre-existing prefix pages deterministically for all tags.
        torch.manual_seed(4242)
        for tag in ("hy_kv", "swa_kv", "indexer_kv"):
            entry = 576 if tag != "indexer_kv" else 128
            for layer_id in range(args.n_layers):
                g_list = [g for g in kv_fast.get_layer_cache_groups(layer_id) if g.tag == tag]
                if not g_list:
                    continue
                pool_b = g_list[0].kv_cache_base
                tbl = attn_fast[tag].kv_cache_kernel_block_id
                for b, pref in enumerate(prefix_lens):
                    if pref <= 0:
                        continue
                    nb = (pref + tokens_per_block - 1) // tokens_per_block
                    for p in range(nb):
                        bid = int(tbl[b, p].item())
                        pool_b[bid].copy_(
                            (torch.randn(tokens_per_block * entry, device=device) * 0.15).to(
                                torch.bfloat16
                            )
                        )

        # Clone exact KV pools for eager reference path.
        kv_ref = build_paged_test_cache(
            args, tokens_per_block=tokens_per_block, num_blocks=n_blocks, device="cuda"
        )
        for layer_id in range(args.n_layers):
            gf = {g.tag: g for g in kv_fast.get_layer_cache_groups(layer_id)}
            gr = {g.tag: g for g in kv_ref.get_layer_cache_groups(layer_id)}
            for tag, grp in gr.items():
                grp.kv_cache_base.copy_(gf[tag].kv_cache_base)

        starts = torch.tensor(prefix_lens, dtype=torch.long, device=device)
        cache_fast = PagedHy4Cache(
            args, kv_fast, attn_fast, starts, 1, device, cp_plan=plan
        )
        cache_ref = PagedHy4Cache(
            args, kv_ref, attn_fast, starts, 1, device, cp_plan=plan
        )

        hidden = (torch.randn(1, S_local, args.dim, device=device) * 0.25).to(
            torch.bfloat16
        )
        pos_1d = torch.zeros(S_local, dtype=torch.long, device=device)
        for segs_b in req_segs:
            for sg in segs_b:
                pos_1d[sg.s0 : sg.s1] = torch.arange(
                    sg.q_start, sg.q_start + sg.real_q, device=device, dtype=torch.long
                )
        pos = pos_1d.view(1, 1, S_local).expand(3, 1, S_local).contiguous()
        rope = Hy4Rope(args)
        lt = "indexed_attention" if mla.layer_type == "indexed_attention" else "sliding_attention"
        cos, sin = rope.cos_sin(pos, lt)

        with torch.inference_mode():
            mla.use_flash_mla_decode = True
            out_fast, sh_fast = mla._forward_cp_impl(
                hidden,
                pos,
                cache_fast,
                cos=cos,
                sin=sin,
                shared_topk_indices=shared_in_fast,
                step_index_cache=step_cache_fast,
            )
            mla.use_flash_mla_decode = False
            out_ref, sh_ref = mla._forward_cp_impl(
                hidden,
                pos,
                cache_ref,
                cos=cos,
                sin=sin,
                shared_topk_indices=shared_in_ref,
                step_index_cache=step_cache_ref,
            )
        return out_fast, out_ref, sh_fast, sh_ref, kv_fast, kv_ref

    def test_unified_ragged_cp_parity_all_regimes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda")
        torch.manual_seed(2027)
        args = _kernel_args(
            dim=128,
            n_layers=3,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=64,
            sliding_window=256,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=512,
            index_topk=2048,
            use_compressed_indexer=True,
            layer_types=[
                "sliding_attention",
                "indexed_attention",
                "indexed_attention",
            ],
            indexer_types=["full", "full", "shared"],
            mlp_layer_types=["dense", "dense", "dense"],
        )
        mla_swa = _sliding_module(args=args, device=device, use_flash=True, seed=1)
        lw_idx = _attn_weights(args, layer_id=1, seed=2, device=device)
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer

        lw_idx.update(_indexer_weights(args, device=device, seed=3))
        idx_mod = Hy4CompressedIndexer(args, lw_idx, Hy4Rope(args))
        mla_idx = Hy4GatedMla(args, lw_idx, 1, Hy4Rope(args), indexer=idx_mod)
        lw_shared = _attn_weights(args, layer_id=2, seed=4, device=device)
        mla_shared = Hy4GatedMla(args, lw_shared, 2, Hy4Rope(args))

        # Regime A: B=1, 2 ZigZag segments (> candidate_topk)
        out_f, out_r, _, _, _, _ = self._run_cp_pair(
            args,
            mla_idx,
            [2176],
            [[(0, 64, 2176, 64, 2240), (64, 128, 2240, 64, 2304)]],
            128,
            device,
        )
        torch.testing.assert_close(out_f, out_r, rtol=3e-2, atol=3e-2)

        # Regime B: B=3 uniform contiguous > candidate_topk (SWA + Indexed + Shared)
        segs_uni = [
            [(0, 96, 2048, 96, 2144)],
            [(96, 192, 2200, 96, 2296)],
            [(192, 288, 2500, 96, 2596)],
        ]
        sc_f, sc_r = {}, {}
        sf, sr, _, _, _, _ = self._run_cp_pair(
            args, mla_swa, [2048, 2200, 2500], segs_uni, 288, device,
            step_cache_fast=sc_f, step_cache_ref=sc_r,
        )
        self.assertTrue(
            any(k[0] in ("phys_win_ragged", "swa_fold_g2") for k in sc_f if k != "_keepalive")
        )
        torch.testing.assert_close(sf, sr, **_REAL_TOL)

        if_out, ir_out, sh_f, sh_r, kv_f, kv_r = self._run_cp_pair(
            args, mla_idx, [2048, 2200, 2500], segs_uni, 288, device,
            step_cache_fast=sc_f, step_cache_ref=sc_r,
        )
        self.assertIn("__ragged__", sh_f)
        torch.testing.assert_close(if_out, ir_out, rtol=3e-2, atol=3e-2)
        # Verify KV + indexer pools match bit-for-bit vs per-req write
        for tag in ("hy_kv", "indexer_kv"):
            gf = [g for g in kv_f.get_layer_cache_groups(1) if g.tag == tag][0]
            gr = [g for g in kv_r.get_layer_cache_groups(1) if g.tag == tag][0]
            self.assertTrue(torch.equal(gf.kv_cache_base, gr.kv_cache_base))

        # Shared-indexer consumer (layer 2 sharing layer 1's recalled indices on same cache)
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        plan_sh = CpPrefillPlan(
            cp_ctx=None,
            B_req=3,
            req_ranges=((0, 96, 2048, 2144), (96, 96, 2200, 2296), (192, 96, 2500, 2596)),
            req_totals=(2144, 2296, 2596),
            req_segs=tuple((_CpSeg(b, s0, s1, qs, rq, ke),) for b, seg in enumerate(segs_uni) for s0, s1, qs, rq, ke in seg),
        )
        attn_sh = build_paged_test_attention_inputs([2144, 2296, 2596], tokens_per_block=64, device="cuda")
        kv_sh_f = build_paged_test_cache(args, tokens_per_block=64, num_blocks=160, device="cuda")
        kv_sh_r = build_paged_test_cache(args, tokens_per_block=64, num_blocks=160, device="cuda")
        torch.manual_seed(777)
        for lid in (1, 2):
            for tag in ("hy_kv", "indexer_kv"):
                gf_l = [g for g in kv_sh_f.get_layer_cache_groups(lid) if g.tag == tag]
                gr_l = [g for g in kv_sh_r.get_layer_cache_groups(lid) if g.tag == tag]
                if gf_l and gr_l:
                    gf_l[0].kv_cache_base.copy_((torch.randn_like(gf_l[0].kv_cache_base.float()) * 0.1).to(torch.bfloat16))
                    gr_l[0].kv_cache_base.copy_(gf_l[0].kv_cache_base)
        starts_sh = torch.tensor([2048, 2200, 2500], dtype=torch.long, device=device)
        cf_sh = PagedHy4Cache(args, kv_sh_f, attn_sh, starts_sh, 1, device, cp_plan=plan_sh)
        cr_sh = PagedHy4Cache(args, kv_sh_r, attn_sh, starts_sh, 1, device, cp_plan=plan_sh)
        hid_sh = (torch.randn(1, 288, args.dim, device=device) * 0.25).to(torch.bfloat16)
        pos_sh = torch.cat([torch.arange(qs, qs + 96, device=device) for _, _, qs, _, _ in (s[0] for s in segs_uni)]).view(1, 1, 288).expand(3, 1, 288).contiguous()
        cos_sh, sin_sh = Hy4Rope(args).cos_sin(pos_sh, "indexed_attention")
        with torch.inference_mode():
            mla_idx.use_flash_mla_decode = True
            _, sh_fast_1 = mla_idx._forward_cp_impl(hid_sh, pos_sh, cf_sh, cos=cos_sh, sin=sin_sh, step_index_cache={})
            mla_shared.use_flash_mla_decode = True
            out_sh_f, _ = mla_shared._forward_cp_impl(hid_sh, pos_sh, cf_sh, cos=cos_sh, sin=sin_sh, shared_topk_indices=sh_fast_1, step_index_cache={})

            mla_idx.use_flash_mla_decode = False
            _, sh_ref_1 = mla_idx._forward_cp_impl(hid_sh, pos_sh, cr_sh, cos=cos_sh, sin=sin_sh)
            mla_shared.use_flash_mla_decode = False
            out_sh_r, _ = mla_shared._forward_cp_impl(hid_sh, pos_sh, cr_sh, cos=cos_sh, sin=sin_sh, shared_topk_indices=sh_ref_1)
        torch.testing.assert_close(out_sh_f, out_sh_r, rtol=3e-2, atol=3e-2)

        # Regime C: Heterogeneous ragged B=4 (2-seg + short cold dense < cand + 0-local-req + padding slots)
        segs_het = [
            [(0, 48, 2100, 48, 2148), (64, 96, 2148, 32, 2180)],
            [(96, 160, 0, 64, 64)],
            [],
            [(170, 266, 2400, 96, 2496)],
        ]
        # Total padded S_local = 280; slots [48:64], [160:170], [266:280] are padding
        sf_h, sr_h, _, _, _, _ = self._run_cp_pair(
            args, mla_swa, [2100, 0, 128, 2400], segs_het, 280, device
        )
        torch.testing.assert_close(sf_h, sr_h, **_REAL_TOL)
        self.assertTrue(torch.equal(sf_h[:, 48:64], torch.zeros_like(sf_h[:, 48:64])))
        self.assertTrue(torch.equal(sf_h[:, 160:170], torch.zeros_like(sf_h[:, 160:170])))

        if_h, ir_h, _, _, _, _ = self._run_cp_pair(
            args, mla_idx, [2100, 0, 128, 2400], segs_het, 280, device
        )
        torch.testing.assert_close(if_h, ir_h, rtol=3e-2, atol=3e-2)
        self.assertTrue(torch.equal(if_h[:, 266:280], torch.zeros_like(if_h[:, 266:280])))

        # Regime D: Skewed lengths (triggers multi-bucket ragged indexer)
        segs_skew = [
            [(0, 256, 2100, 256, 2356)],
            [(256, 264, 2200, 8, 2208)],
            [(264, 272, 16, 8, 24)],
            [(272, 280, 2300, 8, 2308)],
        ]
        if_sk, ir_sk, _, _, _, _ = self._run_cp_pair(
            args, mla_idx, [2100, 2200, 16, 2300], segs_skew, 280, device
        )
        torch.testing.assert_close(if_sk, ir_sk, rtol=3e-2, atol=3e-2)

        # Regime E (Opt 2): SWA Head128 folded (H=32, G=4) on BOTH zero_copy AND unaligned split
        args_h32 = _kernel_args(
            dim=128,
            n_layers=3,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=32,
            sliding_window=256,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=512,
            index_topk=2048,
            use_compressed_indexer=True,
            layer_types=[
                "sliding_attention",
                "indexed_attention",
                "indexed_attention",
            ],
            indexer_types=["full", "full", "shared"],
            mlp_layer_types=["dense", "dense", "dense"],
        )
        mla_swa_h32 = _sliding_module(args=args_h32, device=device, use_flash=True, seed=5)
        segs_unaligned_swa = [
            [(0, 65, 0, 65, 65), (65, 95, 2100, 30, 2130)],
            [(95, 225, 128, 130, 258)],
            [(225, 242, 0, 17, 17)],
            [(242, 245, 512, 3, 515)],
        ]
        sc_f_u, sc_r_u = {}, {}
        sf_u, sr_u, _, _, _, _ = self._run_cp_pair(
            args_h32, mla_swa_h32, [2100, 128, 0, 512], segs_unaligned_swa, 248, device,
            step_cache_fast=sc_f_u, step_cache_ref=sc_r_u,
        )
        self.assertTrue(any(k[0] == "phys_swa_fold" for k in sc_f_u if k != "_keepalive"))
        self.assertTrue(any(k[0] == "phys_win_ragged" for k in sc_f_u if k != "_keepalive"))
        torch.testing.assert_close(sf_u, sr_u, **_REAL_TOL)
        self.assertTrue(torch.equal(sf_u[:, 245:248], torch.zeros_like(sf_u[:, 245:248])))

        # Zero-copy multi-req SWA Head128 (cold start p0=0 + warm high-reuse)
        segs_zc_swa = [
            [(0, 68, 0, 68, 68)],
            [(68, 132, 2048, 64, 2112)],
            [(132, 260, 2300, 128, 2428)],
        ]
        sc_f_zc, sc_r_zc = {}, {}
        sf_zc, sr_zc, _, _, _, _ = self._run_cp_pair(
            args_h32, mla_swa_h32, [0, 2048, 2300], segs_zc_swa, 260, device,
            step_cache_fast=sc_f_zc, step_cache_ref=sc_r_zc,
        )
        self.assertTrue(any(k[0] == "phys_swa_fold" for k in sc_f_zc if k != "_keepalive"))
        self.assertFalse(any(k[0] == "phys_win_ragged" for k in sc_f_zc if k != "_keepalive"))
        torch.testing.assert_close(sf_zc, sr_zc, **_REAL_TOL)

        # Verify H=64 SWA cleanly skips Head128 folding without extra work
        sc_f_h64, _ = {}, {}
        sf_h64, sr_h64, _, _, _, _ = self._run_cp_pair(
            args, mla_swa, [0, 2048, 2300], segs_zc_swa, 260, device,
            step_cache_fast=sc_f_h64,
        )
        self.assertFalse(any(k[0] == "phys_swa_fold" for k in sc_f_h64 if k != "_keepalive"))
        torch.testing.assert_close(sf_h64, sr_h64, **_REAL_TOL)

        # Regime F (Opt 2): Batch-first chunked Hy4CompressedIndexer (zero-copy B-chunks + S-chunks)
        import rtp_llm.models_py.modules.hy4flash.indexer as _hy4_idx_mod
        segs_b5 = [
            [(0, 40, 2100, 40, 2140)],
            [(40, 80, 2150, 40, 2190)],
            [(80, 120, 2200, 40, 2240)],
            [(120, 160, 2250, 40, 2290)],
            [(160, 200, 2300, 40, 2340)],
        ]
        orig_idx_max = _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS
        try:
            # Force B-chunking (chunk_b = 2 out of B=5): 40 * (2500//4) ~ 25K elems/req
            _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS = 55_000
            if_bc, ir_bc, _, _, _, _ = self._run_cp_pair(
                args, mla_idx, [2100, 2150, 2200, 2250, 2300], segs_b5, 200, device
            )
            torch.testing.assert_close(if_bc, ir_bc, rtol=3e-2, atol=3e-2)
            # Force S-chunking (S * n_groups > max_elems -> chunk_b=1, chunk_s=16)
            _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS = 10_000
            if_sc, ir_sc, _, _, _, _ = self._run_cp_pair(
                args, mla_idx, [2100, 2150, 2200, 2250, 2300], segs_b5, 200, device
            )
            torch.testing.assert_close(if_sc, ir_sc, rtol=3e-2, atol=3e-2)
        finally:
            _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS = orig_idx_max


    def test_swa_h64_g2_folded_mla_and_fp8_prefill_unified_cp(self):
        """Verify SWA G=2 (H=64 -> Head128) folding for BF16/FP8 (zero_copy + split)
        AND indexed H=32 656 B FP8 native chunked prefill / ragged CP without
        width_limit BF16 upconversion."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import swa_folded_mla
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
            make_mla_layer_setup,
        )

        device = torch.device("cuda")
        torch.manual_seed(109)
        seq = 64

        def _make_swa_h64(fp8: bool, num_blocks: int = 32):
            args, _, _, _, mod, kv = make_mla_layer_setup(
                device,
                heads=32,
                swa_heads=64,
                layer_type="sliding_attention",
                fp8_kv_cache=fp8,
                num_blocks=num_blocks,
                tpb=seq,
            )
            return args, mod, kv

        # 1) SWA H=64 CP unified G=2 (zero_copy S=[32,32] and split S=[35,19,25])
        for fp8 in (False, True):
            args_f, mod_f, kv_f = _make_swa_h64(fp8, num_blocks=32)
            # Zero-copy G=2 case (2 requests, both even-length, prefix=520 > sliding_window)
            pref = [520, 400]
            lens_zc = [32, 32]
            tot_zc = sum(lens_zc)
            attn_zc = build_paged_test_attention_inputs(
                [p + l for p, l in zip(pref, lens_zc)], tokens_per_block=seq, device=str(device)
            )
            # Populate prefix caches deterministically
            with torch.inference_mode():
                for b_idx, p_len in enumerate(pref):
                    hp = (torch.randn(1, p_len, 128, device=device) * 0.2).to(torch.bfloat16)
                    pp = torch.arange(p_len, device=device).view(1, 1, p_len).expand(3, 1, p_len).clone()
                    a_b = build_paged_test_attention_inputs([p_len], tokens_per_block=seq, device=str(device))
                    a_b["swa_kv"].kv_cache_kernel_block_id_device.copy_(
                        attn_zc["swa_kv"].kv_cache_kernel_block_id_device[b_idx : b_idx + 1, : a_b["swa_kv"].kv_cache_kernel_block_id_device.shape[1]]
                    )
                    mod_f.forward(hp, pp, cache=PagedHy4Cache(args_f, kv_f, a_b, torch.zeros(1, dtype=torch.long, device=device), p_len, device))
                # Clone kv for eager oracle comparison (using use_flash_mla_decode=False)
                kv_ref = build_paged_test_cache(args_f, tokens_per_block=seq, num_blocks=32, device=str(device))
                kv_ref.get_layer_cache_groups(0)[0].kv_cache_base.copy_(kv_f.get_layer_cache_groups(0)[0].kv_cache_base)
                h_zc = (torch.randn(1, tot_zc, 128, device=device) * 0.25).to(torch.bfloat16)
                p_zc = torch.cat(
                    [
                        torch.arange(pref[0], pref[0] + lens_zc[0], device=device),
                        torch.arange(pref[1], pref[1] + lens_zc[1], device=device),
                    ]
                ).view(1, 1, tot_zc).expand(3, 1, tot_zc).clone()
                cp_zc = CpPrefillPlan(
                    cp_ctx=None,
                    B_req=2,
                    req_ranges=((0, 32, pref[0], pref[0] + 32), (32, 32, pref[1], pref[1] + 32)),
                    req_totals=(pref[0] + 32, pref[1] + 32),
                    req_segs=(
                        (_CpSeg(0, 0, 32, pref[0], 32, pref[0] + 32),),
                        (_CpSeg(1, 32, 64, pref[1], 32, pref[1] + 32),),
                    ),
                )
                ws_zc = torch.tensor(pref, dtype=torch.long, device=device)
                c_fast = PagedHy4Cache(args_f, kv_f, attn_zc, ws_zc, tot_zc, device, cp_plan=cp_zc)
                meta_zc = c_fast.get_cp_swa_fold_meta(tot_zc, ratio=4, fold_g=2)
                self.assertEqual(meta_zc["mode"], "zero_copy")
                self.assertEqual(meta_zc["fold_g"], 2)
                cos_zc, sin_zc = mod_f.rope.cos_sin(p_zc, "sliding_attention")
                with patch.object(
                    swa_folded_mla,
                    "direct_paged_swa_folded_g2_flash_mla",
                    wraps=swa_folded_mla.direct_paged_swa_folded_g2_flash_mla,
                ) as g2_spy:
                    out_fast, _ = mod_f._forward_cp_impl(
                        h_zc, p_zc, c_fast, cos=cos_zc, sin=sin_zc, step_index_cache={}
                    )
                    if fp8:
                        self.assertGreater(g2_spy.call_count, 0)
                    else:
                        self.assertEqual(g2_spy.call_count, 0)
                c_ref = PagedHy4Cache(args_f, kv_ref, attn_zc, ws_zc, tot_zc, device, cp_plan=cp_zc)
                mod_f.use_flash_mla_decode = False
                out_ref, _ = mod_f._forward_cp_impl(
                    h_zc, p_zc, c_ref, cos=cos_zc, sin=sin_zc, step_index_cache={}
                )
                mod_f.use_flash_mla_decode = True
                torch.testing.assert_close(out_fast, out_ref, rtol=3e-2, atol=3e-2)

                # Split G=2 case (3 requests, odd lengths [35, 19, 25])
                lens_sp = [35, 19, 25]
                pref_sp = [60, 10, 520]
                tot_sp = sum(lens_sp)
                attn_sp = build_paged_test_attention_inputs(
                    [p + l for p, l in zip(pref_sp, lens_sp)], tokens_per_block=seq, device=str(device)
                )
                kv_sp = build_paged_test_cache(args_f, tokens_per_block=seq, num_blocks=40, device=str(device))
                kv_sp_r = build_paged_test_cache(args_f, tokens_per_block=seq, num_blocks=40, device=str(device))
                for b_idx, p_len in enumerate(pref_sp):
                    hp = (torch.randn(1, p_len, 128, device=device) * 0.2).to(torch.bfloat16)
                    pp = torch.arange(p_len, device=device).view(1, 1, p_len).expand(3, 1, p_len).clone()
                    a_b = build_paged_test_attention_inputs([p_len], tokens_per_block=seq, device=str(device))
                    a_b["swa_kv"].kv_cache_kernel_block_id_device.copy_(
                        attn_sp["swa_kv"].kv_cache_kernel_block_id_device[b_idx : b_idx + 1, : a_b["swa_kv"].kv_cache_kernel_block_id_device.shape[1]]
                    )
                    mod_f.forward(hp, pp, cache=PagedHy4Cache(args_f, kv_sp, a_b, torch.zeros(1, dtype=torch.long, device=device), p_len, device))
                kv_sp_r.get_layer_cache_groups(0)[0].kv_cache_base.copy_(kv_sp.get_layer_cache_groups(0)[0].kv_cache_base)
                h_sp = (torch.randn(1, tot_sp, 128, device=device) * 0.25).to(torch.bfloat16)
                p_sp = torch.cat(
                    [torch.arange(p0, p0 + l0, device=device) for p0, l0 in zip(pref_sp, lens_sp)]
                ).view(1, 1, tot_sp).expand(3, 1, tot_sp).clone()
                cp_sp = CpPrefillPlan(
                    cp_ctx=None,
                    B_req=3,
                    req_ranges=((0, 35, pref_sp[0], pref_sp[0] + 35), (35, 19, pref_sp[1], pref_sp[1] + 19), (54, 25, pref_sp[2], pref_sp[2] + 25)),
                    req_totals=tuple(p0 + l0 for p0, l0 in zip(pref_sp, lens_sp)),
                    req_segs=(
                        (_CpSeg(0, 0, 35, pref_sp[0], 35, pref_sp[0] + 35),),
                        (_CpSeg(1, 35, 54, pref_sp[1], 19, pref_sp[1] + 19),),
                        (_CpSeg(2, 54, 79, pref_sp[2], 25, pref_sp[2] + 25),),
                    ),
                )
                ws_sp = torch.tensor(pref_sp, dtype=torch.long, device=device)
                c_sp_f = PagedHy4Cache(args_f, kv_sp, attn_sp, ws_sp, tot_sp, device, cp_plan=cp_sp)
                self.assertEqual(c_sp_f.get_cp_swa_fold_meta(tot_sp, ratio=4, fold_g=2)["mode"], "split")
                cos_sp, sin_sp = mod_f.rope.cos_sin(p_sp, "sliding_attention")
                out_sp_f, _ = mod_f._forward_cp_impl(
                    h_sp, p_sp, c_sp_f, cos=cos_sp, sin=sin_sp, step_index_cache={}
                )
                c_sp_r = PagedHy4Cache(args_f, kv_sp_r, attn_sp, ws_sp, tot_sp, device, cp_plan=cp_sp)
                mod_f.use_flash_mla_decode = False
                out_sp_r, _ = mod_f._forward_cp_impl(
                    h_sp, p_sp, c_sp_r, cos=cos_sp, sin=sin_sp, step_index_cache={}
                )
                mod_f.use_flash_mla_decode = True
                torch.testing.assert_close(out_sp_f, out_sp_r, rtol=3e-2, atol=3e-2)

        # 2) Indexed H=32 656B FP8 native sparse prefill (S=64, zero full width_limit upconvert!)
        args_i8, lw_i, rope_i, idx_m, mod_i8, kv_i8 = make_mla_layer_setup(
            device,
            heads=32,
            swa_heads=64,
            layer_type="indexed_attention",
            fp8_kv_cache=True,
            with_indexer=True,
            indexer_heads=16,
            indexer_group_topk=64,
            indexer_compress_ratio=4,
            index_topk=256,
            num_blocks=24,
            tpb=seq,
        )
        args_ib, _, _, _, mod_ib, kv_ib = make_mla_layer_setup(
            device,
            heads=32,
            swa_heads=64,
            layer_type="indexed_attention",
            fp8_kv_cache=False,
            with_indexer=True,
            indexer_heads=16,
            indexer_group_topk=64,
            indexer_compress_ratio=4,
            index_topk=256,
            num_blocks=24,
            tpb=seq,
            lw=lw_i,
        )
        attn_i = build_paged_test_attention_inputs([400, 350], tokens_per_block=seq, device=str(device))
        h_p0 = (torch.randn(2, 300, 128, device=device) * 0.2).to(torch.bfloat16)
        p_p0 = torch.arange(300, device=device).view(1, 1, 300).expand(3, 2, 300).clone()
        with torch.inference_mode():
            mod_i8.forward(h_p0, p_p0, cache=PagedHy4Cache(args_i8, kv_i8, attn_i, torch.zeros(2, dtype=torch.long, device=device), 300, device))
            mod_ib.forward(h_p0, p_p0, cache=PagedHy4Cache(args_ib, kv_ib, attn_i, torch.zeros(2, dtype=torch.long, device=device), 300, device))
            h_q64 = (torch.randn(2, 40, 128, device=device) * 0.2).to(torch.bfloat16)
            p_q64 = torch.arange(300, 340, device=device).view(1, 1, 40).expand(3, 2, 40).clone()
            ws_64 = torch.full((2,), 300, dtype=torch.long, device=device)
            c_i8 = PagedHy4Cache(args_i8, kv_i8, attn_i, ws_64, 40, device)
            c_ib = PagedHy4Cache(args_ib, kv_ib, attn_i, ws_64, 40, device)
            with patch.object(
                flash_mla_decode,
                "_upconvert_fp8_kv_to_bf16",
                wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
            ) as up_spy:
                out_i8, _ = mod_i8._forward_impl(
                    h_q64, p_q64, cache=c_i8, indexer_position_ids=c_i8.indexer_position_ids, step_index_cache={}
                )
                self.assertEqual(up_spy.call_count, 0)
            out_ib, _ = mod_ib._forward_impl(
                h_q64, p_q64, cache=c_ib, indexer_position_ids=c_ib.indexer_position_ids, step_index_cache={}
            )
            cos_i8 = float(torch.nn.functional.cosine_similarity(out_i8.float().reshape(-1), out_ib.float().reshape(-1), dim=0).item())
            self.assertGreater(cos_i8, 0.997, f"FP8 prefill indexed cos={cos_i8}")


    def test_h64_swa_cp_unified_evicted_prefix_swa_req_kvs(self):
        """Cold/evicted-prefix SWA (swa_needs_cur_kv=True) stays on _try_forward_cp_unified for BF16 & FP8."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        device = torch.device("cuda")
        torch.manual_seed(808)
        seq = 64
        for fp8 in (False, True):
            args = _kernel_args(
                dim=64,
                swa_heads=64,
                q_lora_rank=96,
                kv_lora_rank=512,
                qk_nope=192,
                qk_rope=64,
                v_head=256,
                sliding_window=128,
                n_layers=1,
                mlp_layer_types=["dense"],
                layer_types=["sliding_attention"],
                engram_layer_ids=[],
                fp8_kv_cache=fp8,
            )
            lw = _attn_weights(args, layer_id=0, device=device)
            rope = Hy4Rope(args)
            mod = Hy4GatedMla(args, lw, layer_id=0, rope=rope)
            kv = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=16, device=str(device))
            kv_ref = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=16, device=str(device))

            # Evicted-prefix cold prefill S=256 with -1 SWA prefix col 0 and valid window tail blocks
            S = 256
            attn = build_paged_test_attention_inputs([S], tokens_per_block=seq, device=str(device))
            attn["swa_kv"].kv_cache_kernel_block_id_device[:, :1] = -1
            attn["swa_kv"].kv_cache_kernel_block_id = attn["swa_kv"].kv_cache_kernel_block_id_device.cpu()
            cp = CpPrefillPlan(
                cp_ctx=None,
                B_req=1,
                req_ranges=((0, S, 0, S),),
                req_totals=(S,),
                req_segs=((_CpSeg(0, 0, S // 2, 0, S // 2, S // 2), _CpSeg(0, S // 2, S, S // 2, S // 2, S)),),
            )
            ws = torch.zeros(1, dtype=torch.long, device=device)
            h = (torch.randn(1, S, args.dim, device=device) * 0.25).to(torch.bfloat16)
            p = torch.arange(S, device=device).view(1, 1, S).expand(3, 1, S).clone()
            with torch.inference_mode():
                c_fast = PagedHy4Cache(args, kv, attn, ws, S, device, cp_plan=cp)
                self.assertTrue(c_fast.swa_needs_cur_kv(0))
                cos, sin = mod.rope.cos_sin(p, "sliding_attention")
                with patch.object(
                    mod, "_try_forward_cp_unified", wraps=mod._try_forward_cp_unified
                ) as uni_spy:
                    out_fast, _ = mod._forward_cp_impl(
                        h, p, c_fast, cos=cos, sin=sin, step_index_cache={}
                    )
                    self.assertEqual(uni_spy.call_count, 1)
                c_ref = PagedHy4Cache(args, kv_ref, attn, ws, S, device, cp_plan=cp)
                mod.use_flash_mla_decode = False
                out_ref, _ = mod._forward_cp_impl(
                    h, p, c_ref, cos=cos, sin=sin, step_index_cache={}
                )
                mod.use_flash_mla_decode = True
                torch.testing.assert_close(out_fast, out_ref, rtol=3e-2, atol=3e-2)


    def test_fp8_kvcache_direct_paged_decode_prefill_and_graph(self):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (build_paged_test_attention_inputs,
            build_paged_test_cache, make_mla_layer_setup)
        device = torch.device("cuda")
        torch.manual_seed(73)
        seq = 64  # P = n_blocks * seq divisible by 64 for direct 656B FlashMLA view
        def _make_pair_caches(layer_type: str, heads: int, num_blocks: int = 24, tpb: int = 64):
            args_f8, lw, rope, indexer, mod_f8, kv_f8 = make_mla_layer_setup(device, heads=heads,
                layer_type=layer_type, fp8_kv_cache=True, with_indexer=(layer_type == "indexed_attention"),
                num_blocks=num_blocks, tpb=tpb)
            args_bf, _, _, _, mod_bf, kv_bf = make_mla_layer_setup(device, heads=heads, layer_type=layer_type,
                fp8_kv_cache=False, with_indexer=(layer_type == "indexed_attention"), num_blocks=num_blocks, tpb=tpb,
                lw=lw)
            return args_f8, args_bf, mod_f8, mod_bf, kv_f8, kv_bf
        def _assert_deq_and_cos(
            out_f8, mod_bf, args_bf, kv_f8, kv_deq, kv_bf, attn_in, starts, q_len, tag, n_blk, t_pb, h_in, p_in, label, *, pass_idx_pos=False
        ):
            def _ro_deq_cache():
                c_ro = PagedHy4Cache(args_bf, kv_deq, attn_in, starts, q_len, device)
                c_ro.write_only = lambda *a, **k: None
                c_ro.write_indexer_only = lambda *a, **k: None
                return c_ro
            _copy_deq_u8_to_bf(kv_f8, kv_deq, tag, n_blk, t_pb)
            c_ro = _ro_deq_cache()
            c_bf_step = PagedHy4Cache(args_bf, kv_bf, attn_in, starts, q_len, device)
            kw_ro = {"indexer_position_ids": c_ro.indexer_position_ids} if pass_idx_pos else {}
            kw_bf = {"indexer_position_ids": c_bf_step.indexer_position_ids} if pass_idx_pos else {}
            mod_bf.use_flash_mla_decode = False
            mod_bf.use_fused_kv_write = False
            out_deq, _ = mod_bf._forward_impl(h_in, p_in, cache=c_ro, **kw_ro)
            mod_bf.use_fused_kv_write = True
            out_bf_eager, _ = mod_bf._forward_impl(h_in, p_in, cache=c_bf_step, **kw_bf)
            mod_bf.use_flash_mla_decode = True
            torch.testing.assert_close(out_f8, out_deq, rtol=2e-2, atol=2e-2)
            cos = float(torch.nn.functional.cosine_similarity(out_f8.float().reshape(-1), out_bf_eager.float().reshape(-1), dim=0).item())
            self.assertGreater(cos, 0.998, f"{label} cos={cos}")
        def _copy_deq_u8_to_bf(kv_u8_cache, kv_bf_deq_cache, layer_tag: str, n_blk: int, t_pb: int):
            src_pool = [g for g in kv_u8_cache.get_layer_cache_groups(0) if g.tag == layer_tag][0].kv_cache_base
            dst_pool = [g for g in kv_bf_deq_cache.get_layer_cache_groups(0) if g.tag == layer_tag][0].kv_cache_base
            deq = paged_kernels.unpack_mla_kv_fp8(src_pool.view(n_blk * t_pb, 656))
            dst_pool.copy_(deq.view(n_blk, t_pb * 576))
            if layer_tag == "hy_kv":
                s_idx = [g for g in kv_u8_cache.get_layer_cache_groups(0) if g.tag == "indexer_kv"][0].kv_cache_base
                d_idx = [g for g in kv_bf_deq_cache.get_layer_cache_groups(0) if g.tag == "indexer_kv"][0].kv_cache_base
                d_idx.copy_(s_idx)
        for heads in (64, 32, 4):
            args_f8, args_bf, mod_f8, mod_bf, kv_f8, kv_bf = _make_pair_caches("sliding_attention", heads, num_blocks=24)
            kv_deq = build_paged_test_cache(args_bf, tokens_per_block=seq, num_blocks=24, device=str(device))
            B, init_len = 2, 600  # crosses window=512!
            attn_in = build_paged_test_attention_inputs([init_len + 160, init_len + 160], tokens_per_block=seq, device=str(device))
            prefix_h = (torch.randn(B, init_len, 128, device=device) * 0.25).to(torch.bfloat16)
            prefix_p = torch.arange(init_len, device=device).view(1, 1, init_len).expand(3, B, init_len).clone()
            with torch.inference_mode():
                c_f8_seed = PagedHy4Cache(args_f8, kv_f8, attn_in, torch.zeros(B, dtype=torch.long, device=device), init_len, device)
                c_bf_seed = PagedHy4Cache(args_bf, kv_bf, attn_in, torch.zeros(B, dtype=torch.long, device=device), init_len, device)
                mod_f8.forward(prefix_h, prefix_p, cache=c_f8_seed)
                mod_bf.forward(prefix_h, prefix_p, cache=c_bf_seed)
                for S_step, start_off in ((1, init_len), (4, init_len + 1), (10, init_len + 5)):
                    h_s = (torch.randn(B, S_step, 128, device=device) * 0.25).to(torch.bfloat16)
                    p_s = (torch.arange(start_off, start_off + S_step, device=device).view(1, 1, S_step)).expand(3, B, S_step).clone()
                    st = torch.full((B,), start_off, dtype=torch.long, device=device)
                    c_f8 = PagedHy4Cache(args_f8, kv_f8, attn_in, st, S_step, device)
                    kv_3d_u8 = c_f8.kv_pool_meta(0)[1]
                    self.assertTrue(flash_mla_decode.can_use_fp8_kvcache_direct_paged(kv_3d_u8, B, S_step))
                    with patch.object(
                        flash_mla_decode,
                        "_upconvert_fp8_kv_to_bf16",
                        wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
                    ) as up_spy:
                        out_f8, _ = mod_f8._forward_impl(h_s, p_s, cache=c_f8, step_index_cache={})
                        self.assertEqual(up_spy.call_count, 0)
                    _assert_deq_and_cos(
                        out_f8, mod_bf, args_bf, kv_f8, kv_deq, kv_bf, attn_in, st, S_step,
                        "swa_kv", 24, seq, h_s, p_s, f"SWA FP8 H={heads} S={S_step}",
                    )
                start_pf = init_len + 15
                S_pf = 64
                h_pf = (torch.randn(B, S_pf, 128, device=device) * 0.25).to(torch.bfloat16)
                p_pf = torch.arange(start_pf, start_pf + S_pf, device=device).view(1, 1, S_pf).expand(3, B, S_pf).clone()
                st_pf = torch.full((B,), start_pf, dtype=torch.long, device=device)
                c_f8_pf = PagedHy4Cache(args_f8, kv_f8, attn_in, st_pf, S_pf, device)
                c_bf_pf = PagedHy4Cache(args_bf, kv_bf, attn_in, st_pf, S_pf, device)
                with patch.object(
                    flash_mla_decode,
                    "_upconvert_fp8_kv_to_bf16",
                    wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
                ) as up_spy_pf:
                    out_f8_pf, _ = mod_f8._forward_impl(h_pf, p_pf, cache=c_f8_pf, step_index_cache={})
                    if heads in (32, 64):
                        self.assertEqual(up_spy_pf.call_count, 0)
                    else:
                        self.assertGreater(up_spy_pf.call_count, 0)
                def _ro_deq_pf_cache():
                    c_ro = PagedHy4Cache(args_bf, kv_deq, attn_in, st_pf, S_pf, device)
                    c_ro.write_only = lambda *a, **k: None
                    c_ro.write_indexer_only = lambda *a, **k: None
                    return c_ro
                _copy_deq_u8_to_bf(kv_f8, kv_deq, "swa_kv", 24, seq)
                mod_bf.use_fused_kv_write = False
                mod_bf.use_flash_mla_decode = True
                out_deq_flash_pf, _ = mod_bf._forward_impl(h_pf, p_pf, cache=_ro_deq_pf_cache())
                mod_bf.use_flash_mla_decode = False
                out_deq_pf, _ = mod_bf._forward_impl(h_pf, p_pf, cache=_ro_deq_pf_cache())
                mod_bf.use_fused_kv_write = True
                out_eager_pf, _ = mod_bf._forward_impl(h_pf, p_pf, cache=c_bf_pf)
                mod_bf.use_flash_mla_decode = True
                pf_tol = 2e-2 if heads in (32, 64) else 1e-3
                torch.testing.assert_close(out_f8_pf, out_deq_flash_pf, rtol=pf_tol, atol=pf_tol)
                cos_deq_pf = float(torch.nn.functional.cosine_similarity(out_f8_pf.float().reshape(-1), out_deq_pf.float().reshape(-1), dim=0).item())
                cos_pf = float(torch.nn.functional.cosine_similarity(out_f8_pf.float().reshape(-1), out_eager_pf.float().reshape(-1), dim=0).item())
                self.assertGreater(cos_deq_pf, 0.999, f"SWA prefill FP8 vs deq eager H={heads} cos={cos_deq_pf}")
                self.assertGreater(cos_pf, 0.998, f"SWA prefill FP8 vs bf16 eager H={heads} cos={cos_pf}")
        args_i8, args_ib, mod_i8, mod_ib, kv_i8, kv_ib = _make_pair_caches("indexed_attention", 32, num_blocks=24)
        kv_ideq = build_paged_test_cache(args_ib, tokens_per_block=seq, num_blocks=24, device=str(device))
        B_i, L_i = 2, 300  # crosses group_topk*4=256!
        attn_i = build_paged_test_attention_inputs([L_i + 16, L_i + 16], tokens_per_block=seq, device=str(device))
        h_pref = (torch.randn(B_i, L_i, 128, device=device) * 0.25).to(torch.bfloat16)
        p_pref = torch.arange(L_i, device=device).view(1, 1, L_i).expand(3, B_i, L_i).clone()
        with torch.inference_mode():
            c_i8_p = PagedHy4Cache(args_i8, kv_i8, attn_i, torch.zeros(B_i, dtype=torch.long, device=device), L_i, device)
            c_ib_p = PagedHy4Cache(args_ib, kv_ib, attn_i, torch.zeros(B_i, dtype=torch.long, device=device), L_i, device)
            mod_i8.forward(h_pref, p_pref, cache=c_i8_p, indexer_position_ids=c_i8_p.indexer_position_ids)
            mod_ib.forward(h_pref, p_pref, cache=c_ib_p, indexer_position_ids=c_ib_p.indexer_position_ids)
            h_dec = (torch.randn(B_i, 4, 128, device=device) * 0.25).to(torch.bfloat16)
            p_dec = torch.arange(L_i, L_i + 4, device=device).view(1, 1, 4).expand(3, B_i, 4).clone()
            st_dec = torch.full((B_i,), L_i, dtype=torch.long, device=device)
            c_i8 = PagedHy4Cache(args_i8, kv_i8, attn_i, st_dec, 4, device)
            with patch.object(
                flash_mla_decode,
                "_upconvert_fp8_kv_to_bf16",
                wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
            ) as up_spy_i:
                out_i8, _ = mod_i8._forward_impl(
                    h_dec, p_dec, cache=c_i8, indexer_position_ids=c_i8.indexer_position_ids, step_index_cache={}
                )
                self.assertEqual(up_spy_i.call_count, 0)
            _assert_deq_and_cos(
                out_i8, mod_ib, args_ib, kv_i8, kv_ideq, kv_ib, attn_i, st_dec, 4,
                "hy_kv", 24, seq, h_dec, p_dec, "Indexed FP8 verify", pass_idx_pos=True,
            )
        args_m8, args_mb, mod_m8, mod_mb, kv_m8, kv_mb = _make_pair_caches("sliding_attention", 64, num_blocks=14, tpb=5)
        kv_mdeq = build_paged_test_cache(args_mb, tokens_per_block=5, num_blocks=14, device=str(device))
        attn_m = build_paged_test_attention_inputs([25, 25], tokens_per_block=5, device=str(device))
        h_mp = (torch.randn(B_i, 20, 128, device=device) * 0.25).to(torch.bfloat16)
        p_mp = torch.arange(20, device=device).view(1, 1, 20).expand(3, B_i, 20).clone()
        with torch.inference_mode():
            mod_m8.forward(h_mp, p_mp, cache=PagedHy4Cache(args_m8, kv_m8, attn_m, torch.zeros(B_i, dtype=torch.long, device=device), 20, device))
            mod_mb.forward(h_mp, p_mp, cache=PagedHy4Cache(args_mb, kv_mb, attn_m, torch.zeros(B_i, dtype=torch.long, device=device), 20, device))
            st_m = torch.full((B_i,), 20, dtype=torch.long, device=device)
            hm_1 = (torch.randn(B_i, 1, 128, device=device) * 0.25).to(torch.bfloat16)
            pm_1 = torch.full((3, B_i, 1), 20, dtype=torch.long, device=device)
            out_m8, _ = mod_m8._forward_impl(hm_1, pm_1, cache=PagedHy4Cache(args_m8, kv_m8, attn_m, st_m, 1, device))
            _assert_deq_and_cos(
                out_m8, mod_mb, args_mb, kv_m8, kv_mdeq, kv_mb, attn_m, st_m, 1,
                "swa_kv", 14, 5, hm_1, pm_1, "SWA fallback FP8",
            )
        args_g, _, mod_g, _, kv_g, _ = _make_pair_caches("sliding_attention", 64, num_blocks=16)
        for grp in kv_g.get_layer_cache_groups(0):
            raw_lat = (torch.randn(16 * seq, 512, device=device) * 0.2).to(torch.bfloat16)
            raw_rp = (torch.randn(16 * seq, 64, device=device) * 0.2).to(torch.bfloat16)
            grp.kv_cache_base.copy_(paged_kernels.pack_mla_kv_fp8(raw_lat, raw_rp).view(16, seq * 656))
        attn_g = build_paged_test_attention_inputs([128, 128], tokens_per_block=seq, device=str(device))
        starts_g = torch.tensor([40, 80], dtype=torch.long, device=device)
        pos_g = starts_g.view(1, B_i, 1).expand(3, B_i, 1).clone()
        hid_g = (torch.randn(B_i, 1, 128, device=device) * 0.25).to(torch.bfloat16)
        out_buf = torch.empty_like(hid_g)
        with torch.inference_mode():
            mod_g._forward_impl(hid_g, pos_g,
                cache=PagedHy4Cache(args_g, kv_g, attn_g, starts_g, 1, device, graph_mode=True), step_index_cache={})
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                res_g, _ = mod_g._forward_impl(hid_g, pos_g,
                    cache=PagedHy4Cache(args_g, kv_g, attn_g, starts_g, 1, device, graph_mode=True),
                    step_index_cache={})
                out_buf.copy_(res_g)
            for new_starts in ([25, 95], [105, 52]):
                starts_g.copy_(torch.tensor(new_starts, dtype=torch.long, device=device))
                pos_g.copy_(starts_g.view(1, B_i, 1).expand(3, B_i, 1))
                hid_g.normal_(0, 0.25)
                cg.replay()
                torch.cuda.synchronize()
                ref_g, _ = mod_g._forward_impl(hid_g, pos_g,
                    cache=PagedHy4Cache(args_g, kv_g, attn_g, starts_g, 1, device, graph_mode=True),
                    step_index_cache={})
                torch.testing.assert_close(out_buf, ref_g, rtol=0, atol=0)
    def test_direct_paged_folded_fp8_dense_and_dfly_reuse(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        native_fp8 = flash_mla_decode._probe_unpatched_native_fp8_with_kvcache()
        native_sp = flash_mla_decode._probe_unpatched_native_sparse()
        if native_fp8 is None or native_sp is None:
            self.skipTest("native flash_mla kernels not available")
        device = torch.device("cuda")
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            capture_cuda_graph,
            make_fp8_kv_pool_and_deq,
        )
        torch.manual_seed(2026)
        B, S, H, nope, rope_d, v, kv_lora = 2, 6, 32, 128, 64, 128, 512
        seq = 64
        n_blocks = 140  # 140 * 64 = 8960 slots (P divisible by 64!)
        total_slots = n_blocks * seq
        kv_fp8_u8, kv_bf_deq, _ = make_fp8_kv_pool_and_deq(device, total_slots, kv_lora, rope_d)
        tbl_w = 64
        perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
        table = torch.stack([perm[:tbl_w], perm[tbl_w : 2 * tbl_w]], dim=0).contiguous()
        ends = torch.tensor([3100, 1450], dtype=torch.long, device=device)
        q_nope = (torch.randn(B, S, H, nope, device=device) * 0.15).to(torch.bfloat16)
        q_pe = (torch.randn(B, S, H, rope_d, device=device) * 0.15).to(torch.bfloat16)
        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.08).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.08).to(torch.bfloat16)
        gate = (torch.randn(B, S, H, v, device=device) * 0.25).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.1).to(torch.float32)
        cos = torch.ones(1, S, rope_d, dtype=torch.float32, device=device)
        sin = torch.zeros(1, S, rope_d, dtype=torch.float32, device=device)
        scale = float((nope + rope_d) ** -0.5)
        with torch.inference_mode():
            out_df8 = flash_mla_decode.direct_paged_window_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                gate=gate, sink=sink, kv_3d=kv_fp8_u8, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                ends=ends, q_len=S, window=None, max_width=tbl_w * seq, scale=scale, step_index_cache={},
                q_pe_cos_sin=(cos, sin))
            out_dbf = flash_mla_decode.direct_paged_window_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                gate=gate, sink=sink, kv_3d=kv_bf_deq, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                ends=ends, q_len=S, window=None, max_width=tbl_w * seq, scale=scale, step_index_cache={},
                q_pe_cos_sin=(cos, sin))
            self.assertIsNotNone(out_df8)
            self.assertIsNotNone(out_dbf)
            cos_dense = float(
                F.cosine_similarity(out_df8.float().reshape(-1), out_dbf.float().reshape(-1), dim=0).item()
            )
            self.assertGreater(cos_dense, 0.9999, f"dense folded FP8 vs deq BF16 cos={cos_dense}")
            topk = 512
            hist = torch.full((B, topk), -1, dtype=torch.int32, device=device)
            hist[0, :384] = torch.randperm(3000, device=device, dtype=torch.int32)[:384]
            hist[1, :300] = torch.randperm(1400, device=device, dtype=torch.int32)[:300]
            for kv_cur, label in ((kv_bf_deq, "bf16"), (kv_fp8_u8, "fp8")):
                out_reuse = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                    gate=gate, sink=sink, kv_3d=kv_cur, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                    ends=ends, q_len=S, history_indices=hist, dfly_window=0, max_visible=tbl_w * seq, scale=scale,
                    step_index_cache={}, q_pe_cos_sin=(cos, sin))
                self.assertIsNotNone(out_reuse, label)
                hist_dense = torch.full((B, topk), -1, dtype=torch.int32, device=device)
                hist_dense[:, 0] = -2
                ends_small = torch.tensor([500, 400], dtype=torch.long, device=device)
                out_sent_dense = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc,
                    vc=vc, gate=gate, sink=sink, kv_3d=kv_cur, table=table, seq=seq, stride_slots=seq,
                    n_blocks=n_blocks, ends=ends_small, q_len=S, history_indices=hist_dense, dfly_window=0,
                    max_visible=tbl_w * seq, scale=scale, step_index_cache={}, q_pe_cos_sin=(cos, sin))
                out_ref_dense = flash_mla_decode.direct_paged_window_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                    gate=gate, sink=sink, kv_3d=kv_cur, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                    ends=ends_small, q_len=S, window=None, max_width=512, scale=scale, step_index_cache={},
                    q_pe_cos_sin=(cos, sin))
                self.assertIsNotNone(out_sent_dense)
                torch.testing.assert_close(out_sent_dense, out_ref_dense, rtol=1e-3, atol=1e-3)
                out_s1 = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(q_nope=q_nope[:, :1], q_pe=q_pe[:, :1],
                    kc=kc, vc=vc, gate=gate[:, :1], sink=sink, kv_3d=kv_cur, table=table, seq=seq, stride_slots=seq,
                    n_blocks=n_blocks, ends=ends, q_len=1, history_indices=hist, dfly_window=0,
                    max_visible=tbl_w * seq, scale=scale, step_index_cache={}, q_pe_cos_sin=(cos[:, :1], sin[:, :1]))
                self.assertIsNotNone(out_s1, f"unfolded S=1 {label}")
                self.assertTrue(torch.isfinite(out_s1.float()).all())
            out_r_fp8 = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                gate=gate, sink=sink, kv_3d=kv_fp8_u8, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                ends=ends, q_len=S, history_indices=hist, dfly_window=0, max_visible=tbl_w * seq, scale=scale,
                step_index_cache={}, q_pe_cos_sin=(cos, sin))
            out_r_bf = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                gate=gate, sink=sink, kv_3d=kv_bf_deq, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                ends=ends, q_len=S, history_indices=hist, dfly_window=0, max_visible=tbl_w * seq, scale=scale,
                step_index_cache={}, q_pe_cos_sin=(cos, sin))
            cos_reuse = float(
                F.cosine_similarity(out_r_fp8.float().reshape(-1), out_r_bf.float().reshape(-1), dim=0).item()
            )
            self.assertGreater(cos_reuse, 0.999, f"reuse folded FP8 vs deq BF16 cos={cos_reuse}")
            def _run_dfly_reuse_fp8():
                return flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink,
                    kv_3d=kv_fp8_u8, table=table, seq=seq, stride_slots=seq,
                    n_blocks=n_blocks, ends=ends, q_len=S, history_indices=hist,
                    dfly_window=0, max_visible=tbl_w * seq, scale=scale,
                    step_index_cache={}, q_pe_cos_sin=(cos, sin))
            cg_buf = torch.empty_like(out_r_fp8)
            cg, _ = capture_cuda_graph(lambda: cg_buf.copy_(_run_dfly_reuse_fp8()), warmup_fn=_run_dfly_reuse_fp8,)
            ends.copy_(torch.tensor([2600, 1200], dtype=torch.long, device=device))
            hist[0, :256] = torch.randperm(2500, device=device, dtype=torch.int32)[:256]
            hist[1, :200] = torch.randperm(1100, device=device, dtype=torch.int32)[:200]
            cg.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(cg_buf, _run_dfly_reuse_fp8(), rtol=0, atol=0)
    def test_h64_swa_g2_decode_multibatch_and_cg(self):
        _skip_unless_real_kernel(self)
        from unittest.mock import patch
        from rtp_llm.models_py.modules.hy4flash import swa_folded_mla
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import make_fp8_kv_pool_and_deq
        device = torch.device("cuda")
        torch.manual_seed(919)
        B, S, H, nope, rope_d, v, kv_lora, seq, window = 4, 6, 64, 192, 64, 256, 512, 64, 512
        scale = float((nope + rope_d) ** -0.5)
        tbl_w = 32
        n_blocks = B * tbl_w + 16
        total_slots = n_blocks * seq
        perm = torch.randperm(n_blocks, dtype=torch.int32, device=device)
        table = perm[: B * tbl_w].view(B, tbl_w).contiguous()
        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.25).to(torch.float32)
        q_nope = (torch.randn(B, S, H, nope, device=device) * 0.15).to(torch.bfloat16)
        q_pe = (torch.randn(B, S, H, rope_d, device=device) * 0.15).to(torch.bfloat16)
        gate = (torch.randn(B, S, H, v, device=device) * 0.25).to(torch.bfloat16)
        cos = torch.ones(1, S, rope_d, dtype=torch.float32, device=device)
        sin = torch.zeros(1, S, rope_d, dtype=torch.float32, device=device)
        ends = torch.tensor([128, 512, 1024, 2048], dtype=torch.long, device=device)
        kv_fp8, _, kv_bf = make_fp8_kv_pool_and_deq(device, total_slots, kv_lora, rope_d)
        with torch.inference_mode():
            for kv_buf in (kv_bf, kv_fp8):
                with patch.object(
                    swa_folded_mla,
                    "direct_paged_swa_folded_g2_flash_mla",
                    wraps=swa_folded_mla.direct_paged_swa_folded_g2_flash_mla,
                ) as g2_spy:
                    out_g2 = swa_folded_mla.dispatch_direct_paged_window(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                        gate=gate, sink=sink, kv_3d=kv_buf, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                        ends=ends, q_len=S, window=window, max_width=window, scale=scale, step_index_cache={},
                        q_pe_cos_sin=(cos, sin), q_positions=None, consecutive_group_align=2)
                    self.assertEqual(g2_spy.call_count, 1)
                out_unfold = flash_mla_decode.direct_paged_window_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                    gate=gate, sink=sink, kv_3d=kv_buf, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                    ends=ends, q_len=S, window=window, max_width=window, scale=scale, step_index_cache={},
                    q_pe_cos_sin=(cos, sin), q_positions=None, consecutive_group_align=0)
                self.assertIsNotNone(out_g2)
                self.assertIsNotNone(out_unfold)
                torch.testing.assert_close(out_g2, out_unfold, rtol=2e-2, atol=2e-2)
            _ = swa_folded_mla.dispatch_direct_paged_window(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate,
                sink=sink, kv_3d=kv_fp8, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks, ends=ends,
                q_len=S, window=window, max_width=window, scale=scale, step_index_cache=None, q_pe_cos_sin=(cos, sin),
                q_positions=None, consecutive_group_align=2)
            cg_buf = torch.empty((B, S, H * v), dtype=torch.bfloat16, device=device)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                res_cg = swa_folded_mla.dispatch_direct_paged_window(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                    gate=gate, sink=sink, kv_3d=kv_fp8, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                    ends=ends, q_len=S, window=window, max_width=window, scale=scale, step_index_cache=None,
                    q_pe_cos_sin=(cos, sin), q_positions=None, consecutive_group_align=2)
                cg_buf.copy_(res_cg)
            ends.copy_(torch.tensor([2000, 64, 514, 1500], dtype=torch.long, device=device))
            table.copy_(table.index_select(0, torch.tensor([3, 1, 0, 2], device=device)))
            cg.replay()
            torch.cuda.synchronize()
            ref_g2 = swa_folded_mla.dispatch_direct_paged_window(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate,
                sink=sink, kv_3d=kv_fp8, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks, ends=ends,
                q_len=S, window=window, max_width=window, scale=scale, step_index_cache=None, q_pe_cos_sin=(cos, sin),
                q_positions=None, consecutive_group_align=2)
            ref_unfold = flash_mla_decode.direct_paged_window_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc,
                gate=gate, sink=sink, kv_3d=kv_fp8, table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks,
                ends=ends, q_len=S, window=window, max_width=window, scale=scale, step_index_cache=None,
                q_pe_cos_sin=(cos, sin), q_positions=None, consecutive_group_align=0)
            torch.testing.assert_close(cg_buf, ref_g2, rtol=0, atol=0)
            torch.testing.assert_close(cg_buf, ref_unfold, rtol=2e-2, atol=2e-2)

    def test_direct_paged_topk_nvfp4_upconvert_and_chunked_s_b_parity(self):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import nvfp4_kv_kernels

        device = torch.device("cuda")
        torch.manual_seed(977)
        B, H, nope, rope_d, v, kv_lora, seq = 4, 64, 192, 64, 256, 512, 64
        scale = float((nope + rope_d) ** -0.5)
        tbl_w = 8
        n_blocks = B * tbl_w + 4
        perm = torch.randperm(n_blocks, dtype=torch.int32, device=device)
        table = perm[: B * tbl_w].view(B, tbl_w).contiguous()
        lat_raw = (torch.randn(n_blocks * seq, kv_lora, device=device) * 0.2).to(torch.bfloat16)
        rp_raw = (torch.randn(n_blocks * seq, rope_d, device=device) * 0.2).to(torch.bfloat16)
        kv_nv4 = nvfp4_kv_kernels.pack_mla_kv_nvfp4(lat_raw, rp_raw).view(n_blocks * seq, 1, 432).contiguous()
        kv_bf_deq = nvfp4_kv_kernels.unpack_mla_kv_nvfp4(kv_nv4.view(n_blocks * seq, 432)).view(
            n_blocks * seq, 1, 576
        ).contiguous()
        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.2).to(torch.float32)

        with torch.inference_mode():
            # 1) Upconvert shortcut (1 <= width_limit < S * padded_topk)
            S_up, topk_raw = 4, 64
            kv_lens_up = torch.tensor([120, 90, 110, 80], dtype=torch.long, device=device)
            topk_up = torch.arange(topk_raw, device=device, dtype=torch.int32).view(1, 1, topk_raw).expand(
                B, S_up, topk_raw
            ).contiguous()
            q_nope_u = (torch.randn(B, S_up, H, nope, device=device) * 0.15).to(torch.bfloat16)
            q_pe_u = (torch.randn(B, S_up, H, rope_d, device=device) * 0.15).to(torch.bfloat16)
            gate_u = (torch.randn(B, S_up, H, v, device=device) * 0.2).to(torch.bfloat16)
            with patch.object(
                flash_mla_decode, "_upconvert_nvfp4_kv_to_bf16", wraps=flash_mla_decode._upconvert_nvfp4_kv_to_bf16
            ) as up_spy:
                out_nv4_u = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=q_nope_u, q_pe=q_pe_u, kc=kc, vc=vc, gate=gate_u, sink=sink, kv_3d=kv_nv4,
                    table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks, kv_lens=kv_lens_up,
                    topk_indices=topk_up, scale=scale, width_limit=120,
                )
                self.assertEqual(up_spy.call_count, 1)
            out_bf_u = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_nope_u, q_pe=q_pe_u, kc=kc, vc=vc, gate=gate_u, sink=sink, kv_3d=kv_bf_deq,
                table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks, kv_lens=kv_lens_up,
                topk_indices=topk_up, scale=scale, width_limit=120,
            )
            self.assertIsNotNone(out_nv4_u)
            torch.testing.assert_close(out_nv4_u, out_bf_u, rtol=2e-2, atol=2e-2)

            # 2) Memory-bounded chunking along S (S > 1) and along B (S == 1, B > 1)
            kv_lens_c = torch.tensor([480, 420, 460, 400], dtype=torch.long, device=device)
            for S_c in (4, 1):
                topk_c = torch.arange(topk_raw, device=device, dtype=torch.int32).view(1, 1, topk_raw).expand(
                    B, S_c, topk_raw
                ).contiguous()
                q_nope_c = (torch.randn(B, S_c, H, nope, device=device) * 0.15).to(torch.bfloat16)
                q_pe_c = (torch.randn(B, S_c, H, rope_d, device=device) * 0.15).to(torch.bfloat16)
                gate_c = (torch.randn(B, S_c, H, v, device=device) * 0.2).to(torch.bfloat16)
                cos_c = torch.ones(1, S_c, rope_d, dtype=torch.float32, device=device)
                sin_c = torch.zeros(1, S_c, rope_d, dtype=torch.float32, device=device)
                tok_real = torch.ones(B * S_c, dtype=torch.bool, device=device)
                tok_real[0] = False
                with patch.object(flash_mla_decode, "_DIRECT_PAGED_WINDOW_MAX_ELEMS", 288 * 128):
                    out_chunk = flash_mla_decode.direct_paged_topk_flash_mla(
                        q_nope=q_nope_c, q_pe=q_pe_c, kc=kc, vc=vc, gate=gate_c, sink=sink, kv_3d=kv_nv4,
                        table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks, kv_lens=kv_lens_c,
                        topk_indices=topk_c, scale=scale, width_limit=480, q_pe_cos_sin=(cos_c, sin_c),
                        tok_is_real=tok_real,
                    )
                out_ref = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=q_nope_c, q_pe=q_pe_c, kc=kc, vc=vc, gate=gate_c, sink=sink, kv_3d=kv_bf_deq,
                    table=table, seq=seq, stride_slots=seq, n_blocks=n_blocks, kv_lens=kv_lens_c,
                    topk_indices=topk_c, scale=scale, width_limit=480, q_pe_cos_sin=(cos_c, sin_c),
                    tok_is_real=tok_real,
                )
                self.assertIsNotNone(out_chunk)
                self.assertEqual(float(out_chunk.view(B * S_c, -1)[0].abs().max()), 0.0)
                torch.testing.assert_close(out_chunk, out_ref, rtol=2e-2, atol=2e-2)
if __name__ == "__main__":
    unittest.main()
