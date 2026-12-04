"""Unit, parity, and CUDA Graph tests for LongCat-2.5 Triton kernels."""

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.longcat import (
    build_oe_hash_tables,
    compute_oe_ngram_ids_ragged,
    fused_indexer_q_k_norm_rope,
    fused_indexer_qk_norm_rope_fp8_quant_cache,
    fused_longcat_router,
    fused_mtp_enorm_hnorm_cat,
    fused_oe_17way_mean,
    fused_oe_partial_mean,
    fused_scmoe_3way_add,
    fused_scmoe_3way_add_rmsnorm,
    write_and_compute_oe_ngram_ids_paged,
)
from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
    lookup_merged_sharded_oe,
    lookup_quantized_oe,
    quantize_oe_table,
)
from rtp_llm.ops import ParallelismConfig


def _ref_longcat_router(logits, bias, top_k=12, n_routed=768, zero_num=128, scale=9.0, sentinel=-1, ztype="identity"):
    t = logits.shape[0]
    if t == 0:
        return (torch.empty((0, top_k), device=logits.device, dtype=torch.float32),
                torch.empty((0, top_k), device=logits.device, dtype=torch.int32),
                torch.empty((0, 1), device=logits.device, dtype=torch.bfloat16))
    sig = torch.softmax(logits.float(), dim=-1)
    choice = sig + bias.float().unsqueeze(0) if bias is not None else sig
    top_idx = torch.topk(choice, k=top_k, dim=-1, sorted=True).indices
    w = sig.gather(-1, top_idx) * scale
    is_zero = (top_idx >= n_routed) & (top_idx < n_routed + zero_num)
    z_scale = (w.to(torch.bfloat16).float().masked_fill(~is_zero, 0.0).sum(dim=-1, keepdim=True).to(torch.bfloat16)
               if ztype == "identity" else torch.zeros((t, 1), device=logits.device, dtype=torch.bfloat16))
    return w.masked_fill(is_zero, 0.0).float(), torch.where(is_zero, sentinel, top_idx).to(torch.int32), z_scale


def _ref_oe_ngram_ids_ragged(input_ids, cu_seqlens, mods, weights, offsets, eos_id=None):
    n_grams, oe_n = weights.shape
    ids_l, cu_l = input_ids.tolist(), cu_seqlens.tolist()
    out = torch.empty((n_grams, len(ids_l)), dtype=torch.int64, device=input_ids.device)
    m_l, w_l, o_l = mods.tolist(), weights.tolist(), offsets.tolist()
    for b in range(len(cu_l) - 1):
        s, e = cu_l[b], cu_l[b + 1]
        for pos in range(s, e):
            win = []
            for d in range(oe_n):
                p = pos - d
                if p < s or (d > 0 and eos_id is not None and ids_l[p] == eos_id):
                    break
                win.append(ids_l[p])
            for g in range(n_grams):
                out[g, pos] = (sum(tok * w_l[g][d] for d, tok in enumerate(win)) % m_l[g]) + o_l[g]
    return out


def _ref_oe_17way_mean(w_emb, proj_out, in_ids, ig_min, ig_max):
    out = ((w_emb.float() + proj_out.float().sum(dim=0)) / float(proj_out.shape[0] + 1)).to(w_emb.dtype)
    return torch.where(((in_ids >= ig_min) & (in_ids < ig_max)).unsqueeze(-1), w_emb, out)


def _ref_mtp_enorm_hnorm_cat(embed, target_h, ew, hw, eps=1e-5, raw_ids=None, vocab_limit=0):
    def _rms(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)
    en = _rms(embed, ew)
    if raw_ids is not None:
        en = en.masked_fill(((raw_ids < 0) | (raw_ids >= vocab_limit)).unsqueeze(-1), 0)
    return torch.cat([en, _rms(target_h, hw)], dim=-1)


class LongCatTritonKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device is required")
        torch.manual_seed(42)

    def _make_oe_test_bundle(self, *, vocab=2048, hidden=64, oe_dim=48, n_grams=16, ratio=3.125, merged_offsets=False, on_cuda_tables=False):
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.utils.model_weight import W

        dev = "cuda" if on_cuda_tables else "cpu"
        cfg = ModelConfig()
        cfg.ckpt_path, cfg.vocab_size, cfg.hidden_size = "", vocab, hidden
        cfg.longcat_extra_config = {
            "oe_neighbor_num": 5, "oe_split_num": 4, "oe_vocab_size_ratio": ratio,
            "eos_token_id": 2, "oe_ignore_tokens": (199, 224), "enable_over_embedding": True,
        }
        mods, _, offs = build_oe_hash_tables(vocab_size=vocab, oe_vocab_size_ratio=ratio, oe_n=5, oe_k=4, merged_offsets=merged_offsets, device=dev)
        tables = [(torch.randn((int(mods[j]), oe_dim), device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16).clone() for j in range(n_grams)]
        weights = {
            W.embedding: (torch.randn((vocab, hidden), dtype=torch.float32) * 0.05).to(torch.bfloat16).cuda(),
            W.lc_oe_proj_stacked: (torch.randn((n_grams, oe_dim, hidden), dtype=torch.float32) * 0.05).to(torch.bfloat16).cuda().contiguous(),
        }
        return cfg, ParallelismConfig(), weights, tables, mods, offs

    def test_router_zero_expert_parity_and_edges(self) -> None:
        for t_tokens in (0, 1, 17, 256, 2300):
            for dtype in (torch.float32, torch.bfloat16):
                for has_bias in (True, False):
                    for zero_type in ("identity", "drop"):
                        for sentinel in (-1, 0):
                            logits = torch.randn((t_tokens, 896), device="cuda", dtype=dtype)
                            bias = torch.randn((896,), device="cuda", dtype=torch.float32) * 0.1 if has_bias else None
                            w_tri, id_tri, z_tri = fused_longcat_router(
                                logits, bias, top_k=12, n_routed_experts=768, zero_expert_num=128,
                                routed_scaling_factor=9.0, zero_id_sentinel=sentinel, zero_expert_type=zero_type,
                            )
                            w_ref, id_ref, z_ref = _ref_longcat_router(logits, bias, 12, 768, 128, 9.0, sentinel, zero_type)
                            self.assertEqual((w_tri.dtype, id_tri.dtype, z_tri.dtype), (torch.float32, torch.int32, torch.bfloat16))
                            if t_tokens == 0:
                                self.assertEqual(w_tri.shape, (0, 12))
                                continue
                            scores_f = torch.softmax(logits.float(), dim=-1)
                            choice = scores_f + bias.float().unsqueeze(0) if bias is not None else scores_f
                            top_vals = torch.topk(choice, k=13, dim=-1, sorted=True).values
                            tie_free = (top_vals[:, :12] - top_vals[:, 1:13]).abs().min(dim=-1).values > 1e-6
                            if tie_free.any():
                                self.assertTrue(torch.equal(id_tri[tie_free], id_ref[tie_free]))
                                torch.testing.assert_close(w_tri[tie_free], w_ref[tie_free], rtol=1e-4, atol=1e-4)
                                torch.testing.assert_close(z_tri[tie_free].float(), z_ref[tie_free].float(), rtol=1e-2, atol=2e-2)
                            torch.testing.assert_close(w_tri.sum(dim=-1) + z_tri.float().squeeze(-1), w_ref.sum(dim=-1) + z_ref.float().squeeze(-1), rtol=1e-2, atol=5e-2)

    def test_over_embedding_ragged_paged_and_merge(self) -> None:
        vocab_size, eos_id = 163968, 2
        mods, weights, offsets = build_oe_hash_tables(vocab_size=vocab_size, oe_vocab_size_ratio=100.567, oe_n=5, oe_k=4, merged_offsets=True, device="cuda")
        seq1, seq2 = [10, 200, eos_id, 300, 400, 500, eos_id, 600, 210], [15, 25, 35, 45, 55, 65]
        packed = torch.tensor(seq1 + seq2, device="cuda", dtype=torch.int64)
        cu = torch.tensor([0, len(seq1), len(seq1), len(seq1) + len(seq2)], device="cuda", dtype=torch.int32)
        self.assertEqual(compute_oe_ngram_ids_ragged(packed[:0], None, mods, weights, offsets, eos_token_id=eos_id).shape, (16, 0))
        tri_ids = compute_oe_ngram_ids_ragged(packed, cu, mods, weights, offsets, eos_token_id=eos_id)
        ref_ids = _ref_oe_ngram_ids_ragged(packed, cu, mods, weights, offsets, eos_id)
        self.assertTrue(torch.equal(tri_ids, ref_ids))

        oe_kv = torch.full((16, 4), -1, device="cuda", dtype=torch.int32)
        block_table = torch.tensor([[0, 2, 5, 7], [1, 3, 6, 8]], device="cuda", dtype=torch.int32)
        s1_pref, s2_pref = 6, 3
        toks_a = torch.tensor(seq1[:s1_pref] + seq2[:s2_pref], device="cuda", dtype=torch.int64)
        cu_a = torch.tensor([0, s1_pref, s1_pref + s2_pref], device="cuda", dtype=torch.int32)
        ids_a = write_and_compute_oe_ngram_ids_paged(toks_a, cu_a, torch.tensor([0, 0], device="cuda", dtype=torch.int32), oe_kv, block_table, mods, weights, offsets, eos_id)
        self.assertTrue(torch.equal(ids_a[:, :s1_pref], ref_ids[:, :s1_pref]))
        self.assertTrue(torch.equal(ids_a[:, s1_pref:], ref_ids[:, len(seq1) : len(seq1) + s2_pref]))

        toks_b = torch.tensor(seq1[s1_pref:] + seq2[s2_pref:], device="cuda", dtype=torch.int64)
        cu_b = torch.tensor([0, len(seq1) - s1_pref, len(seq1) - s1_pref + len(seq2) - s2_pref], device="cuda", dtype=torch.int32)
        ids_b = write_and_compute_oe_ngram_ids_paged(toks_b, cu_b, torch.tensor([s1_pref, s2_pref], device="cuda", dtype=torch.int32), oe_kv, block_table, mods, weights, offsets, eos_id)
        self.assertTrue(torch.equal(ids_b[:, : len(seq1) - s1_pref], ref_ids[:, s1_pref : len(seq1)]))
        self.assertTrue(torch.equal(ids_b[:, len(seq1) - s1_pref :], ref_ids[:, len(seq1) + s2_pref :]))

        for t_tokens in (0, 1, 17, 256):
            w_emb = torch.randn((t_tokens, 256), device="cuda", dtype=torch.bfloat16)
            proj_out = torch.randn((16, t_tokens, 256), device="cuda", dtype=torch.bfloat16)
            in_ids = torch.randint(180, 260, (t_tokens,), device="cuda", dtype=torch.int64)
            tri_m = fused_oe_17way_mean(w_emb, proj_out, in_ids, 199, 224)
            torch.testing.assert_close(tri_m, _ref_oe_17way_mean(w_emb, proj_out, in_ids, 199, 224), rtol=1e-2, atol=2e-2)
            ignored = (in_ids >= 199) & (in_ids < 224)
            if ignored.any():
                self.assertTrue(torch.equal(tri_m[ignored], w_emb[ignored]))

    def test_sharded_merged_oe_lookup_and_bf16_collective_parity_and_cudagraph(self) -> None:
        from rtp_llm.models_py.modules.longcat.over_embedding import FusedOverEmbedding
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(131)
        dev, n_grams, oe_dim, hidden = torch.device("cuda"), 16, 64, 256
        owned_list, row_counts = [0, 4, 8, 12], [512, 600, 700, 800]
        k_owned = len(owned_list)
        raw_tables = [(torch.randn((rc, oe_dim), device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16) for rc in row_counts]
        proj = (torch.randn((k_owned, oe_dim, hidden), device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        proj_2d = proj.reshape(k_owned * oe_dim, hidden).contiguous()
        offsets, acc = [], 0
        for rc in row_counts:
            offsets.append(acc)
            acc += rc
        offsets_t = torch.tensor(offsets, device=dev, dtype=torch.int64)
        owned_t = torch.tensor(owned_list, device=dev, dtype=torch.int64)

        for mode in ("int8", "fp8", "none"):
            if mode == "none":
                q_tables, scales_list, merged_scales = raw_tables, None, None
            else:
                q_tables, scales_list = zip(*(quantize_oe_table(tbl, mode) for tbl in raw_tables))
                merged_scales = torch.cat(list(scales_list), dim=0).contiguous()
            merged_tbl = torch.cat(list(q_tables), dim=0).contiguous()
            for t_tokens in (0, 1, 17, 256):
                all_ids = torch.zeros((n_grams, t_tokens), device=dev, dtype=torch.int64)
                for idx_k, g_id in enumerate(owned_list):
                    all_ids[g_id] = torch.randint(0, row_counts[idx_k], (t_tokens,), device=dev, dtype=torch.int64)
                for ids_view in (all_ids, all_ids.transpose(0, 1).contiguous().transpose(0, 1)):
                    emb_2d = lookup_merged_sharded_oe(ids_view, offsets_t, merged_tbl, out_dtype=torch.bfloat16, scales=merged_scales, owned_indices=owned_t)
                    self.assertEqual(emb_2d.shape, (t_tokens, k_owned * oe_dim))
                    if t_tokens == 0:
                        continue
                    got_sum = torch.mm(emb_2d, proj_2d)
                    ref_parts = [lookup_quantized_oe(all_ids[g_id], q_tables[i], scales_list[i], torch.bfloat16) if scales_list is not None
                                 else F.embedding(all_ids[g_id], q_tables[i]) for i, g_id in enumerate(owned_list)]
                    ref_sum = torch.bmm(torch.stack(ref_parts, dim=0), proj).float().sum(dim=0)
                    self.assertGreater(F.cosine_similarity(got_sum.float().flatten(), ref_sum.flatten(), dim=0).item(), 0.99995)

        q_tbls, sc_list = zip(*(quantize_oe_table(t, "int8") for t in raw_tables))
        m_tbl, m_sc = torch.cat(q_tbls, dim=0).contiguous(), torch.cat(sc_list, dim=0).contiguous()
        ids_g = torch.zeros((n_grams, 32), device=dev, dtype=torch.int64)
        for idx_k, g_id in enumerate(owned_list):
            ids_g[g_id] = torch.randint(0, row_counts[idx_k], (32,), device=dev)
        _ = torch.mm(lookup_merged_sharded_oe(ids_g, offsets_t, m_tbl, torch.bfloat16, scales=m_sc, owned_indices=owned_t), proj_2d)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = torch.mm(lookup_merged_sharded_oe(ids_g, offsets_t, m_tbl, torch.bfloat16, scales=m_sc, owned_indices=owned_t), proj_2d)
        for idx_k, g_id in enumerate(owned_list):
            ids_g[g_id].random_(0, row_counts[idx_k])
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_g, torch.mm(lookup_merged_sharded_oe(ids_g, offsets_t, m_tbl, torch.bfloat16, scales=m_sc, owned_indices=owned_t), proj_2d)))

        vocab = 1024
        cfg, pc1, weights, full_tables, _, _ = self._make_oe_test_bundle(vocab=vocab, hidden=hidden, oe_dim=oe_dim, n_grams=n_grams, ratio=1.0, merged_offsets=True, on_cuda_tables=True)
        word_w, oe_proj_w = weights[W.embedding], weights[W.lc_oe_proj_stacked]
        oe_full = FusedOverEmbedding(cfg, pc1, {W.embedding: word_w, W.lc_oe_proj_stacked: oe_proj_w, W.lc_oe_embed_merged: torch.cat(full_tables, dim=0).contiguous()}, oe_quant_mode="int8", oe_gpu_shard=False)
        captured_dtypes, partials = [], []
        def _capture_ar(t: torch.Tensor) -> torch.Tensor:
            captured_dtypes.append(t.dtype)
            partials.append(t.clone())
            return t
        ranks = [FusedOverEmbedding(cfg, ParallelismConfig(), {W.embedding: word_w, W.lc_oe_proj_stacked: oe_proj_w},
                                    sharded_oe_tables={j: full_tables[j].clone() for j in range(n_grams) if j % 2 == r},
                                    shard_rank=r, shard_world_size=2, all_reduce_fn=_capture_ar, oe_quant_mode="int8") for r in range(2)]
        for r_mod in ranks:
            assert r_mod._sharded_merged_table is not None and r_mod._sharded_merged_scales is not None
            ptr = r_mod._sharded_merged_table.untyped_storage().data_ptr()
            for tbl_view in r_mod.sharded_oe_tables.values():
                self.assertEqual(tbl_view.untyped_storage().data_ptr(), ptr)
        tokens = torch.randint(0, vocab, (97,), device=dev, dtype=torch.int64)
        ref_out = oe_full(tokens)
        for r_mod in ranks:
            _ = r_mod(tokens)
        self.assertEqual(captured_dtypes, [torch.bfloat16, torch.bfloat16])
        sharded_out = fused_oe_partial_mean(oe_full.embed_tokens(tokens.to(torch.int32)), (partials[0].float() + partials[1].float()).to(torch.bfloat16), tokens, n_grams=n_grams, ignore_min=199, ignore_max=224)
        self.assertGreater(F.cosine_similarity(sharded_out.float().flatten(), ref_out.float().flatten(), dim=0).item(), 0.9999)

    def test_sparse_mla_triton_bf16_fp8_parity_and_cudagraph(self) -> None:
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import _FLASH_MLA_AVAILABLE
        from rtp_llm.models_py.triton_kernels.sparse_mla.triton_sparse_mla_fwd import (
            _torch_sparse_mla_ref, is_flash_mla_gpu_supported, triton_sparse_mla_bf16_fwd, triton_sparse_mla_fp8_ds_fwd,
        )
        from rtp_llm.ops.compute_ops import concat_and_cache_mla

        sm_scale = 576**-0.5
        for topk in (128, 2048):
            num_tokens, num_slots = (3 if topk == 128 else 2), 4096
            q = torch.randn((num_tokens, 64, 576), device="cuda", dtype=torch.bfloat16)
            kv_c = torch.randn((num_slots, 512), device="cuda", dtype=torch.bfloat16)
            k_pe = torch.randn((num_slots, 64), device="cuda", dtype=torch.bfloat16)
            kv_bf16 = torch.cat([kv_c, k_pe], dim=-1).view(num_slots, 1, 576)
            idx_rows = []
            for t in range(num_tokens):
                row = torch.full((topk,), -1, device="cuda", dtype=torch.int32)
                if not (t == num_tokens - 1 and topk == 128):
                    vc = 73 if topk == 128 else 1537
                    row[:vc] = torch.randperm(num_slots, device="cuda", dtype=torch.int32)[:vc]
                idx_rows.append(row)
            global_idx = torch.stack(idx_rows, dim=0).unsqueeze(1).contiguous()
            out_tri_bf16 = triton_sparse_mla_bf16_fwd(q, kv_bf16, global_idx, sm_scale, d_v=512)
            ref_bf16 = _torch_sparse_mla_ref(q, kv_bf16.view(-1, 576), global_idx[:, 0, :], sm_scale, d_v=512)
            self.assertFalse(torch.isnan(out_tri_bf16).any().item())
            active = slice(0, num_tokens - 1) if topk == 128 else slice(0, num_tokens)
            if topk == 128:
                self.assertEqual(out_tri_bf16[-1].abs().max().item(), 0.0)
            self.assertGreater(F.cosine_similarity(out_tri_bf16[active].float().flatten(), ref_bf16[active].float().flatten(), dim=0).item(), 0.9999)
            if _FLASH_MLA_AVAILABLE and is_flash_mla_gpu_supported():
                from rtp_llm.models_py.utils.flash_mla_legacy import (
                    flash_mla_sparse_fwd,
                )
                out_fm, _, _ = flash_mla_sparse_fwd(q, kv_bf16, global_idx, sm_scale, d_v=512)
                self.assertGreater(F.cosine_similarity(out_tri_bf16[active].float().flatten(), out_fm[active].float().flatten(), dim=0).item(), 0.9999)

            kv_fp8 = torch.zeros((64, 64, 656), device="cuda", dtype=torch.uint8)
            concat_and_cache_mla(kv_c, k_pe, kv_fp8, torch.arange(num_slots, device="cuda", dtype=torch.int64), "fp8_ds_mla", torch.tensor(1.0, device="cuda", dtype=torch.float32))
            out_tri_fp8 = triton_sparse_mla_fp8_ds_fwd(q, kv_fp8.view(-1, 1, 656), global_idx, sm_scale, d_v=512)
            self.assertFalse(torch.isnan(out_tri_fp8).any().item())
            kv_u8 = kv_fp8.view(-1, 656)
            dq_nope = torch.empty((num_slots, 512), device="cuda", dtype=torch.float32)
            s_v, fp8_v = kv_u8[:, 512:528].contiguous().view(torch.float32), kv_u8[:, :512].contiguous().view(torch.float8_e4m3fn)
            for ti in range(4):
                dq_nope[:, ti * 128 : (ti + 1) * 128] = fp8_v[:, ti * 128 : (ti + 1) * 128].float() * s_v[:, ti : ti + 1]
            ref_fp8 = _torch_sparse_mla_ref(q, torch.cat([dq_nope, kv_u8[:, 528:656].contiguous().view(torch.bfloat16).float()], dim=-1), global_idx[:, 0, :], sm_scale, d_v=512)
            self.assertGreater(F.cosine_similarity(out_tri_fp8[active].float().flatten(), ref_fp8[active].float().flatten(), dim=0).item(), 0.9999)

        q_g = torch.randn((2, 64, 576), device="cuda", dtype=torch.bfloat16)
        kv_gc, kv_gp = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16), torch.randn((256, 64), device="cuda", dtype=torch.bfloat16)
        kv_gbf = torch.cat([kv_gc, kv_gp], dim=-1).view(256, 1, 576)
        kv_gfp = torch.zeros((4, 64, 656), device="cuda", dtype=torch.uint8)
        concat_and_cache_mla(kv_gc, kv_gp, kv_gfp, torch.arange(256, device="cuda", dtype=torch.int64), "fp8_ds_mla", torch.tensor(1.0, device="cuda", dtype=torch.float32))
        idx_g = torch.arange(128, device="cuda", dtype=torch.int32).view(1, 1, 128).repeat(2, 1, 1)
        e_bf, e_fp = triton_sparse_mla_bf16_fwd(q_g, kv_gbf, idx_g, sm_scale, d_v=512), triton_sparse_mla_fp8_ds_fwd(q_g, kv_gfp.view(-1, 1, 656), idx_g, sm_scale, d_v=512)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            c_bf = triton_sparse_mla_bf16_fwd(q_g, kv_gbf, idx_g, sm_scale, d_v=512)
            c_fp = triton_sparse_mla_fp8_ds_fwd(q_g, kv_gfp.view(-1, 1, 656), idx_g, sm_scale, d_v=512)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(c_bf, e_bf) and torch.equal(c_fp, e_fp))

    def test_fused_indexer_qk_norm_rope_fp8_quant_cache_and_fast_topk_cudagraph(self) -> None:
        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            fp8_indexer_paged_score_topk, indexer_fp8_available, quantize_k_into_cache, quantize_k_rows, quantize_q_fold,
        )

        torch.manual_seed(149)
        dev, d_head, sub_bs, max_pos = torch.device("cuda"), 128, 128, 2047
        k_norm_w = torch.randn((d_head,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
        cos_sin = torch.randn((max_pos + 1, 64), device=dev, dtype=torch.float32) * 0.5
        for t_tok, n_heads, write_contig in ((0, 32, False), (1, 32, False), (16, 32, False), (97, 32, True), (13, 2, True)):
            q = torch.randn((t_tok, n_heads, d_head), device=dev, dtype=torch.bfloat16)
            k = torch.randn((t_tok, d_head), device=dev, dtype=torch.bfloat16)
            w = torch.randn((t_tok, n_heads), device=dev, dtype=torch.float32)
            pos = torch.randint(-3, max_pos + 10, (t_tok,), device=dev, dtype=torch.int32)
            slots = torch.arange(t_tok, device=dev, dtype=torch.int32)
            if t_tok >= 3:
                slots[1] = -1
            nb = max(2, (t_tok + sub_bs - 1) // sub_bs + 1)
            cache_ref, cache_new = torch.zeros((nb, sub_bs, 132), device=dev, dtype=torch.uint8), torch.zeros((nb, sub_bs, 132), device=dev, dtype=torch.uint8)
            qo, ko = fused_indexer_q_k_norm_rope(q, k, k_norm_w, cos_sin, pos.clamp(min=0, max=max_pos), eps=1e-5)
            if t_tok > 0:
                quantize_k_into_cache(ko, slots, cache_ref)
            qfp8_ref, wf_ref = quantize_q_fold(qo, w) if t_tok > 0 else (torch.empty((0, n_heads, d_head), device=dev, dtype=torch.float8_e4m3fn), torch.empty((0, n_heads), device=dev, dtype=torch.float32))
            kfp8_ref, ksc_ref = quantize_k_rows(ko) if write_contig else (None, None)
            qfp8_new, wf_new, kfp8_new, ksc_new = fused_indexer_qk_norm_rope_fp8_quant_cache(
                q=q, k=k, k_norm_weight=k_norm_w, cos_sin_cache=cos_sin, q_positions=pos, weights=w,
                packed_cache=cache_new, slot_mapping=slots, eps=1e-5, return_contig_k=write_contig,
            )
            assert qfp8_new is not None and wf_new is not None
            self.assertTrue(torch.equal(qfp8_new.view(torch.uint8), qfp8_ref.view(torch.uint8)))
            torch.testing.assert_close(wf_new, wf_ref, rtol=0.0, atol=0.0)
            self.assertTrue(torch.equal(cache_new, cache_ref))
            if write_contig:
                assert kfp8_new is not None and ksc_new is not None and kfp8_ref is not None and ksc_ref is not None
                torch.testing.assert_close(ksc_new, ksc_ref, rtol=1e-5, atol=1e-6)
                deq_new, deq_ref = kfp8_new.float() * ksc_new[:, None], kfp8_ref.float() * ksc_ref[:, None]
                torch.testing.assert_close(deq_new, deq_ref, rtol=0.15, atol=0.2)
                self.assertGreater(F.cosine_similarity(deq_new.flatten(), deq_ref.flatten(), dim=0).item(), 0.9999)

        k_fast = torch.randn((19, d_head), device=dev, dtype=torch.bfloat16)
        pos_fast = torch.randint(-2, max_pos + 5, (19,), device=dev, dtype=torch.int32)
        slots_fast = torch.arange(19, device=dev, dtype=torch.int32)
        slots_fast[4] = -1
        c_fast_ref, c_fast_new = torch.zeros((2, sub_bs, 132), device=dev, dtype=torch.uint8), torch.zeros((2, sub_bs, 132), device=dev, dtype=torch.uint8)
        _, ko_fast = fused_indexer_q_k_norm_rope(torch.empty((0, 32, d_head), device=dev, dtype=torch.bfloat16), k_fast, k_norm_w, cos_sin, torch.empty((0,), device=dev, dtype=torch.int32), eps=1e-5, k_positions=pos_fast.clamp(0, max_pos))
        quantize_k_into_cache(ko_fast, slots_fast, c_fast_ref)
        qf_n, wf_n, kf_n, ksc_n = fused_indexer_qk_norm_rope_fp8_quant_cache(q=None, k=k_fast, k_norm_weight=k_norm_w, cos_sin_cache=cos_sin, q_positions=None, weights=None, packed_cache=c_fast_new, slot_mapping=slots_fast, eps=1e-5, k_positions=pos_fast)
        self.assertTrue(qf_n is None and wf_n is None and kf_n is None and ksc_n is None and torch.equal(c_fast_new, c_fast_ref))

        if indexer_fp8_available(dev):
            bsz, kv_len, topk = 4, 2560, 2048
            nb_req = (kv_len + sub_bs - 1) // sub_bs
            packed = torch.zeros((bsz * nb_req + 4, sub_bs, 132), device=dev, dtype=torch.uint8)
            packed[:, :, :128] = torch.randint(0, 120, (bsz * nb_req + 4, sub_bs, 128), device=dev, dtype=torch.uint8)
            packed[:, :, 128:] = torch.full((bsz * nb_req + 4, sub_bs), 0.1, device=dev, dtype=torch.float32).view(torch.uint8).view(bsz * nb_req + 4, sub_bs, 4)
            q_g, k_g, w_g = torch.randn((bsz, 32, d_head), device=dev, dtype=torch.bfloat16), torch.randn((bsz, d_head), device=dev, dtype=torch.bfloat16), torch.randn((bsz, 32), device=dev, dtype=torch.float32)
            bt_g = torch.arange(bsz * nb_req, device=dev, dtype=torch.int32).view(bsz, nb_req)
            kv_lens_g = torch.tensor([2200, 2400, 1500, 2560], device=dev, dtype=torch.int32)
            pos_g = (kv_lens_g - 1).clone()
            slots_g = (bt_g[:, -1] * sub_bs + (kv_lens_g - 1) % sub_bs).to(torch.int32)
            def _run_graph_body():
                shared: dict = {}
                qf, wf, _, _ = fused_indexer_qk_norm_rope_fp8_quant_cache(q=q_g, k=k_g, k_norm_weight=k_norm_w, cos_sin_cache=cos_sin, q_positions=pos_g, weights=w_g, packed_cache=packed, slot_mapping=slots_g, eps=1e-5)
                assert qf is not None and wf is not None
                return fp8_indexer_paged_score_topk(qf, wf, packed, kv_lens=kv_lens_g, block_table=bt_g, index_topk=topk, cu_seqlens_q=None, num_init_tokens=16, num_local_tokens=512, is_cuda_graph=True, engine_block_size=sub_bs, valid_lengths=kv_lens_g, shared_cache=shared)
            _ = _run_graph_body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = _run_graph_body()
            q_g.normal_()
            k_g.normal_()
            w_g.normal_()
            kv_lens_g.copy_(torch.tensor([2500, 1200, 2300, 2100], device=dev, dtype=torch.int32))
            pos_g.copy_(kv_lens_g - 1)
            slots_g.copy_((bt_g[:, -1] * sub_bs + (kv_lens_g - 1) % sub_bs).to(torch.int32))
            g.replay()
            torch.cuda.synchronize()
            ref_out = _run_graph_body()
            for r in range(bsz):
                self.assertEqual(set(out_g[r].tolist()), set(ref_out[r].tolist()))

    def test_fused_scmoe_3way_add_rmsnorm_and_cross_layer_chaining(self) -> None:
        from rtp_llm.models_py.modules import RMSNorm

        torch.manual_seed(157)
        dev = torch.device("cuda")
        for hidden in (256, 6144):
            norm_w = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
            rms = RMSNorm(norm_w, eps=1e-5)
            for t_tok in (0, 1, 16, 137):
                a, b, c = (torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16) for _ in range(3))
                u, zs = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16), torch.rand((t_tok, 1), device=dev, dtype=torch.bfloat16)
                for use_zero in (False, True):
                    sum_out, norm_out = fused_scmoe_3way_add_rmsnorm(a, b, c, norm_w, eps=1e-5, zero_x=u if use_zero else None, zero_scale=zs if use_zero else None)
                    ref_sum = fused_scmoe_3way_add(a, b, c, zero_x=u if use_zero else None, zero_scale=zs if use_zero else None)
                    self.assertTrue(torch.equal(sum_out, ref_sum))
                    if t_tok > 0:
                        torch.testing.assert_close(norm_out.float(), rms(ref_sum).float(), rtol=1e-2, atol=2e-2)

        hidden = 6144
        norm_w = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
        a_g, b_g, c_g, u_g = (torch.randn((16, hidden), device=dev, dtype=torch.bfloat16) for _ in range(4))
        zs_g = torch.rand((16, 1), device=dev, dtype=torch.bfloat16)
        _ = fused_scmoe_3way_add_rmsnorm(a_g, b_g, c_g, norm_w, eps=1e-5, zero_x=u_g, zero_scale=zs_g)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sum_g, norm_g = fused_scmoe_3way_add_rmsnorm(a_g, b_g, c_g, norm_w, eps=1e-5, zero_x=u_g, zero_scale=zs_g)
        for t in (a_g, b_g, c_g, u_g):
            t.normal_()
        zs_g.uniform_(0.0, 2.0)
        g.replay()
        torch.cuda.synchronize()
        ref_s, ref_n = fused_scmoe_3way_add_rmsnorm(a_g, b_g, c_g, norm_w, eps=1e-5, zero_x=u_g, zero_scale=zs_g)
        self.assertTrue(torch.equal(sum_g, ref_s) and torch.equal(norm_g, ref_n))

    def test_mtp_single_pass_inline_invalid_mask_and_cudagraph(self) -> None:
        torch.manual_seed(167)
        dev, vocab = torch.device("cuda"), 1024
        for hidden in (256, 6144, 9216):
            ew, hw = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0, torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
            for t_tok in (0, 1, 16, 67):
                embed, target_h = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16), torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
                raw_ids = torch.randint(0, vocab, (t_tok,), device=dev, dtype=torch.int32)
                if t_tok >= 1:
                    raw_ids[0] = -1
                if t_tok >= 3:
                    raw_ids[2] = vocab + 5
                out = fused_mtp_enorm_hnorm_cat(embed, target_h, ew, hw, eps=1e-5, raw_ids=raw_ids, vocab_limit=vocab)
                ref = _ref_mtp_enorm_hnorm_cat(embed, target_h, ew, hw, eps=1e-5, raw_ids=raw_ids, vocab_limit=vocab)
                self.assertEqual(out.shape, (t_tok, 2 * hidden))
                if t_tok > 0:
                    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=2e-2)
                    self.assertTrue((out[0, :hidden] == 0).all())
                    if t_tok >= 3:
                        self.assertTrue((out[2, :hidden] == 0).all())

        hidden = 6144
        ew, hw = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0, torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
        embed_g, target_g, ids_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16), torch.randn((16, hidden), device=dev, dtype=torch.bfloat16), torch.arange(16, device=dev, dtype=torch.int32)
        ids_g[0] = -1
        _ = fused_mtp_enorm_hnorm_cat(embed_g, target_g, ew, hw, eps=1e-5, raw_ids=ids_g, vocab_limit=vocab)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = fused_mtp_enorm_hnorm_cat(embed_g, target_g, ew, hw, eps=1e-5, raw_ids=ids_g, vocab_limit=vocab)
        embed_g.normal_()
        target_g.normal_()
        ids_g.copy_(torch.tensor([5, -1, 1024, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, -7, 999], device=dev, dtype=torch.int32))
        g.replay()
        torch.cuda.synchronize()
        ref_g = _ref_mtp_enorm_hnorm_cat(embed_g, target_g, ew, hw, eps=1e-5, raw_ids=ids_g, vocab_limit=vocab)
        torch.testing.assert_close(out_g.float(), ref_g.float(), rtol=1e-2, atol=2e-2)
        self.assertTrue((out_g[1, :hidden] == 0).all() and (out_g[2, :hidden] == 0).all() and (out_g[14, :hidden] == 0).all() and not (out_g[0, :hidden] == 0).all())

    def test_bf16_indexer_device_paged_parity_and_cudagraph(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from rtp_llm.models_py.modules.longcat.indexer_bf16 import (
            LongCatBf16Indexer,
            _device_bf16_paged_score_topk,
            _eager_bf16_paged_score_topk,
        )
        from rtp_llm.ops import AttentionConfigs, HWKernelConfig
        from rtp_llm.ops.compute_ops import LayerKVCache
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(173)
        dev = torch.device("cuda")
        hidden, q_lora_dim, n_heads, head_dim, bs, topk = 256, 128, 32, 128, 64, 128
        num_blocks, bsz = 20, 4
        max_pages = 4

        attn_cfg = AttentionConfigs()
        attn_cfg.indexer_head_num = n_heads
        attn_cfg.indexer_head_dim = head_dim
        attn_cfg.indexer_topk = topk
        attn_cfg.rope_config.indexer_is_neox_style = False

        weights = {
            W.mla_indexer_qb_w: (torch.randn(q_lora_dim, n_heads * head_dim, device=dev) * 0.05).to(torch.bfloat16),
            W.mla_indexer_k_w: (torch.randn(hidden, head_dim, device=dev) * 0.05).to(torch.bfloat16),
            W.mla_indexer_k_norm_w: torch.ones(head_dim, device=dev, dtype=torch.bfloat16),
            W.mla_indexer_weights_proj_w: (torch.randn(hidden, n_heads, device=dev) * 0.1).to(torch.bfloat16),
        }
        cos_sin = torch.randn(1024, 64, device=dev, dtype=torch.float32) * 0.4
        indexer = LongCatBf16Indexer(
            attn_cfg,
            weights,
            {W.rope_cos_sin_cache: cos_sin},
            layer_idx=0,
            layernorm_eps=1e-5,
            quant_config=None,
            hw_kernel_config=HWKernelConfig(),
        )
        kv_pool = (torch.randn((num_blocks, bs * head_dim), device=dev) * 0.25).to(torch.bfloat16)
        kv_view = kv_pool.view(num_blocks, bs, head_dim)
        layer_cache = LayerKVCache(kv_pool, bs, 0, "indexer_kv")

        perm = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
        bt = perm[: bsz * max_pages].view(bsz, max_pages).contiguous()

        # 1) Direct kernel parity on decode (q_per_req=1) and uniform target_verify (q_per_req=3).
        for q_per_req in (1, 3):
            t_q = bsz * q_per_req
            q_in = (torch.randn(t_q, n_heads, head_dim, device=dev) * 0.3).to(torch.bfloat16)
            w_in = torch.randn(t_q, n_heads, device=dev, dtype=torch.float32) * 0.4
            kv_lens = torch.tensor([19, 96, 150, 240], device=dev, dtype=torch.int32)
            expanded = torch.repeat_interleave(kv_lens, q_per_req)
            cu_q = torch.arange(0, t_q + 1, q_per_req, device=dev, dtype=torch.int32) if q_per_req > 1 else None
            got = _device_bf16_paged_score_topk(
                q_in, kv_view, w_in, topk, kv_lens, bt, num_init_tokens=16, num_local_tokens=64, valid_lengths=expanded
            )
            ref = _eager_bf16_paged_score_topk(
                q_in,
                kv_view,
                w_in,
                topk,
                kv_lens,
                bt,
                cu_seqlens_q=cu_q,
                num_init_tokens=16,
                num_local_tokens=64,
                valid_lengths=expanded,
            )
            self.assertEqual(tuple(got.shape), (t_q, topk))
            for r in range(t_q):
                got_set = {x for x in got[r].tolist() if x >= 0}
                ref_set = {x for x in ref[r].tolist() if x >= 0}
                self.assertEqual(got_set, ref_set)

        # 2) Zero host-sync check + CUDA graph capture/replay through LongCatBf16Indexer.forward.
        h_dec = (torch.randn(bsz, hidden, device=dev) * 0.25).to(torch.bfloat16)
        ql_dec = (torch.randn(bsz, q_lora_dim, device=dev) * 0.25).to(torch.bfloat16)
        kv_lens_dec = torch.tensor([40, 110, 175, 220], device=dev, dtype=torch.int32)
        pos_dec = (kv_lens_dec - 1).clone()
        slots_dec = (bt[torch.arange(bsz, device=dev), pos_dec // bs] * bs + (pos_dec % bs)).to(torch.int32)
        fmha_dec = SimpleNamespace(positions_d=pos_dec, slot_mapping=slots_dec, expanded_seq_lens=kv_lens_dec)
        attn_dec = SimpleNamespace(
            is_prefill=False,
            is_target_verify=False,
            sequence_lengths_plus_1_device=kv_lens_dec,
            kv_cache_kernel_block_id_device=bt,
        )

        with (
            mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError("CUDA graph .cpu()")),
            mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("CUDA graph .item()")),
            mock.patch.object(torch.Tensor, "tolist", side_effect=AssertionError("CUDA graph .tolist()")),
        ):
            _ = indexer.forward(h_dec, ql_dec, layer_cache, fmha_dec, attn_dec, is_cuda_graph=True)

            q_ver = 2
            h_ver = (torch.randn(bsz * q_ver, hidden, device=dev) * 0.25).to(torch.bfloat16)
            ql_ver = (torch.randn(bsz * q_ver, q_lora_dim, device=dev) * 0.25).to(torch.bfloat16)
            cu_kv_ver = torch.tensor([0, 40, 150, 325, 545], device=dev, dtype=torch.int32)
            pos_ver = torch.tensor([38, 39, 108, 109, 173, 174, 218, 219], device=dev, dtype=torch.int32)
            slots_ver = torch.full((bsz * q_ver,), -1, device=dev, dtype=torch.int32)
            fmha_ver = SimpleNamespace(positions_d=pos_ver, slot_mapping=slots_ver, expanded_seq_lens=None)
            attn_ver = SimpleNamespace(
                is_prefill=True,
                is_target_verify=True,
                cu_kv_seqlens_device=cu_kv_ver,
                cu_seqlens_device=torch.arange(0, bsz * q_ver + 1, q_ver, device=dev, dtype=torch.int32),
                kv_cache_kernel_block_id_device=bt,
            )
            out_ver = indexer.forward(h_ver, ql_ver, layer_cache, fmha_ver, attn_ver, is_cuda_graph=True)
            self.assertEqual(tuple(out_ver.shape), (bsz * q_ver, topk))

        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = indexer.forward(h_dec, ql_dec, layer_cache, fmha_dec, attn_dec, is_cuda_graph=True)
        h_dec.normal_()
        ql_dec.normal_()
        kv_lens_dec.copy_(torch.tensor([95, 130, 64, 240], device=dev, dtype=torch.int32))
        pos_dec.copy_(kv_lens_dec - 1)
        slots_dec.copy_((bt[torch.arange(bsz, device=dev), pos_dec // bs] * bs + (pos_dec % bs)).to(torch.int32))
        g.replay()
        torch.cuda.synchronize()
        ref_dec = indexer.forward(h_dec, ql_dec, layer_cache, fmha_dec, attn_dec, is_cuda_graph=False)
        for r in range(bsz):
            self.assertEqual({x for x in out_g[r].tolist() if x >= 0}, {x for x in ref_dec[r].tolist() if x >= 0})

        # 3) Ragged prefill under CUDA graph capture must fail fast instead of calling .cpu().
        attn_rag = SimpleNamespace(
            is_prefill=True,
            is_target_verify=False,
            cu_kv_seqlens_device=torch.tensor([0, 40], device=dev, dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 40], device=dev, dtype=torch.int32),
            kv_cache_kernel_block_id_device=bt,
        )
        with self.assertRaisesRegex(RuntimeError, "CUDA graph"):
            indexer.forward(h_dec, ql_dec, layer_cache, fmha_dec, attn_rag, is_cuda_graph=True)


if __name__ == "__main__":
    unittest.main()
