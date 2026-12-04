import unittest
import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.hy4flash.indexer import _select_recall_set
from rtp_llm.models_py.modules.hy4flash.indexer_pool_kernels import (_can_use_pool_epilogue, pool_epilogue_fused,)
_CUDA = torch.cuda.is_available()
class TokenIndexerFp8ParityTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fp8_token_topk_matches_fp32_oracle(self):
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4TokenIndexer
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (_mini_args,)
        from rtp_llm.utils.model_weight import W
        torch.manual_seed(0)
        for topk, B, S, K, kv_lens_list in (
            (2048, 1, 1, 3072, [3072]),
            (2048, 2, 1, 3072, [512, 3000]),
            (512, 1, 4, 1536, [1536]),
        ):
            args = _mini_args(dim=256, q_lora_rank=128, qk_nope=64, qk_rope=64, mrope_section=[12, 10, 10],
                indexer_heads=32, indexer_head_dim=128, index_topk=topk, use_compressed_indexer=False,
                layer_types=["indexed_attention"], indexer_types=["full"], n_layers=1)
            lw = {W.hy4_indexer_wq: (torch.randn(32 * 128, 128, device="cuda") * 0.1).to(torch.bfloat16),
                W.hy4_indexer_wk: (torch.randn(128, 256, device="cuda") * 0.1).to(torch.bfloat16),
                W.hy4_indexer_key_norm: torch.ones(128, device="cuda", dtype=torch.bfloat16),
                W.hy4_indexer_key_norm_b: torch.zeros(128, device="cuda", dtype=torch.bfloat16),
                W.hy4_indexer_head_w: (torch.randn(32, 256, device="cuda") * 0.1).to(torch.bfloat16)}
            idx = Hy4TokenIndexer(args, lw, Hy4Rope(args))
            hidden = (torch.randn(B, S, 256, device="cuda") * 0.3).to(torch.bfloat16)
            q_resid = (torch.randn(B, S, 128, device="cuda") * 0.3).to(torch.bfloat16)
            keys = (torch.randn(B, K, 128, device="cuda") * 0.3).to(torch.bfloat16)
            kv_lens = torch.tensor(kv_lens_list, dtype=torch.long, device="cuda")
            q_pos = kv_lens[:, None] - S + torch.arange(S, device="cuda")
            pos_ids = q_pos.unsqueeze(0).expand(3, B, S)
            with torch.inference_mode():
                fast = idx.topk_indices(hidden, q_resid, keys, pos_ids, kv_lens, kv_limit=K,
                    allow_dense_shortcut=False, use_fp8_kernel=True)
                ref = idx.topk_indices(hidden, q_resid, keys, pos_ids, kv_lens, kv_limit=K,
                    allow_dense_shortcut=False, use_fp8_kernel=False)
            self.assertEqual(tuple(fast.shape), (B, S, topk))
            self.assertEqual(fast.dtype, torch.int32)
            for b in range(B):
                for s in range(S):
                    rlen = int(q_pos[b, s].item()) + 1
                    f_row = fast[b, s].tolist()
                    r_row = ref[b, s].tolist()
                    if rlen <= topk:
                        self.assertEqual(f_row, r_row)
                    else:
                        self.assertTrue(all(0 <= v < rlen for v in f_row))
                        overlap = len(set(f_row) & set(r_row))
                        self.assertGreaterEqual(overlap, int(topk * 0.85),
                            f"topk={topk} B={B} S={S} row=({b},{s}): overlap {overlap}/{topk}")
@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Wave C indexer kernel parity")
class WaveCIndexerKernelsTest(unittest.TestCase):
    @staticmethod
    def _make_idx_setup(
        device,
        *,
        heads=32,
        swa_heads=64,
        q_lora_rank=128,
        w_in_dim=128,
        w_proj_scale=0.08,
        w_proj_dtype=torch.float32,
        key_norm_rand=False,
        ape_scale=0.1,
        idx_group_topk=64,
        vocab_size=None,
        sliding_window=None,
        mrope_section=None,
        indexer_heads=None,
        indexer_head_dim=None,
        indexer_compress_ratio=None,
        index_topk=None,
        fp8_kv_cache=False,
        build_mod=True,
    ):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.utils.model_weight import W
        kw = dict(n_layers=1, dim=256, q_lora_rank=q_lora_rank, kv_lora_rank=512, qk_nope=192, qk_rope=64, v_head=256,
            heads=heads, swa_heads=swa_heads, layer_types=["indexed_attention"], mlp_layer_types=["dense"],
            engram_layer_ids=[], indexer_group_topk=idx_group_topk, fp8_kv_cache=fp8_kv_cache)
        for k, v in (
            ("vocab_size", vocab_size),
            ("sliding_window", sliding_window),
            ("mrope_section", mrope_section),
            ("indexer_heads", indexer_heads),
            ("indexer_head_dim", indexer_head_dim),
            ("indexer_compress_ratio", indexer_compress_ratio),
            ("index_topk", index_topk),
        ):
            if v is not None:
                kw[k] = v
        args = Hy4Args(**kw)
        rope = Hy4Rope(args)
        if not build_mod:
            return args, rope, None, None
        lw = {
            W.hy4_indexer_wq: (torch.randn(16 * 128, w_in_dim, device=device) * 0.05).to(torch.bfloat16),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.05).to(torch.bfloat16),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.05).to(torch.bfloat16),
            W.hy4_indexer_token_norm: torch.ones(128, device=device, dtype=torch.bfloat16),
            W.hy4_indexer_kv_proj: (
                torch.randn(128, 128, device=device, dtype=torch.float32) * w_proj_scale
            ).to(w_proj_dtype),
            W.hy4_indexer_kgate: (
                torch.randn(128, 128, device=device, dtype=torch.float32) * w_proj_scale
            ).to(w_proj_dtype),
            W.hy4_indexer_key_norm: (
                torch.randn(128, device=device, dtype=torch.float32) * 0.2 + 1.0
                if key_norm_rand
                else torch.ones(128, device=device, dtype=torch.float32)
            ),
            W.hy4_indexer_ape: (torch.randn(4, 128, device=device, dtype=torch.float32) * ape_scale),
        }
        return args, rope, lw, Hy4CompressedIndexer(args, lw, rope)
    def test_paged_and_batched_bf16_mqa_parity_and_cuda_graph(self):
        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            batched_bf16_mqa_logits,
            paged_bf16_mqa_logits,
        )
        device = torch.device("cuda")
        torch.manual_seed(42)
        for seq in (64, 3):
            for B, S, H, K in ((1, 1, 32, 300), (4, 1, 32, 260), (2, 12, 16, 192)):
                n_pages = (K + seq - 1) // seq
                n_blocks = B * n_pages + 4
                row_stride = seq * 128
                pool_flat = (torch.randn(n_blocks * row_stride, device=device) * 0.2).to(torch.bfloat16)
                perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
                table = perm[: B * n_pages].view(B, n_pages).contiguous()
                q = (torch.randn(B, S, H, 128, device=device) * 0.2).to(torch.bfloat16)
                w = torch.randn(B, S, H, device=device, dtype=torch.float32) * 0.1
                rl = torch.randint(1, K + 1, (B, S), device=device, dtype=torch.int32)
                if S >= 8:
                    base = torch.randint(1, K - S + 1, (B, 1), device=device, dtype=torch.int32)
                    rl = (base + torch.arange(S, device=device, dtype=torch.int32)).clamp(max=K)
                k_dense = torch.zeros(B, K, 128, device=device, dtype=torch.bfloat16)
                for b in range(B):
                    for pos in range(K):
                        bid = int(table[b, pos // seq].item())
                        off = pos % seq
                        k_dense[b, pos] = pool_flat[bid * row_stride + off * 128 : bid * row_stride + (off + 1) * 128]
                with torch.inference_mode():
                    got_paged = paged_bf16_mqa_logits(q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks)
                    got_batched = batched_bf16_mqa_logits(q, k_dense, w, rl)
                    scores = torch.relu(torch.matmul(q.float(), k_dense.float().unsqueeze(1).transpose(-1, -2)))
                    ref = (torch.matmul(w.unsqueeze(-2), scores) .squeeze(-2) .reshape(B * S, K))
                    col = torch.arange(K, device=device)
                    ref = ref.masked_fill(col[None, :] >= rl.reshape(-1, 1), float("-inf"))
                for label, got in (("paged", got_paged), ("batched", got_batched)):
                    self.assertIsNotNone(got)
                    self.assertTrue(
                        torch.equal(torch.isinf(got), torch.isinf(ref)),
                        f"{label} seq={seq} B={B} S={S} inf mask mismatch",
                    )
                    finite = torch.isfinite(ref)
                    if finite.any():
                        diff = (got[finite] - ref[finite]).abs().max().item()
                        self.assertLess(diff, 2e-3, f"{label} seq={seq} B={B} S={S} max_diff={diff}",)
        B, S, H, K, seq = 4, 1, 32, 256, 64
        n_pages = K // seq
        n_blocks = B * n_pages + 4
        row_stride = seq * 128
        pool_flat = (torch.randn(n_blocks * row_stride, device=device) * 0.2).to(torch.bfloat16)
        table = torch.arange(B * n_pages, device=device, dtype=torch.int32).view(B, n_pages)
        q = (torch.randn(B, S, H, 128, device=device) * 0.2).to(torch.bfloat16)
        w = torch.randn(B, S, H, device=device, dtype=torch.float32) * 0.1
        rl = torch.tensor([[64], [128], [200], [256]], device=device, dtype=torch.int32)
        out_buf = torch.empty(B * S, K, device=device, dtype=torch.float32)
        with torch.inference_mode():
            paged_bf16_mqa_logits(q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                res = paged_bf16_mqa_logits(q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks)
                out_buf.copy_(res)
            q.normal_(0, 0.2)
            pool_flat.normal_(0, 0.2)
            rl.copy_(torch.tensor([[32], [256], [96], [17]], device=device, dtype=torch.int32))
            g.replay()
            torch.cuda.synchronize()
            eager = paged_bf16_mqa_logits(q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks)
        torch.testing.assert_close(out_buf, eager, rtol=0, atol=0)
    def test_paged_mxfp8_mqa_logits_dual_deep_gemm_abi_kwargs(self):
        from unittest import mock
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        device = torch.device("cuda")
        n_groups = 96
        def _make_fake_dg(legacy_10arg: bool):
            records = {}
            class _FakeDG:
                @staticmethod
                def get_num_sms():
                    return 132
                @staticmethod
                def get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms, indices=None):
                    records["meta_indices"] = indices
                    return torch.zeros((133, 2), dtype=torch.int32, device=context_lens.device)
            if legacy_10arg:
                def fp8_fp4_paged_mqa_logits(
                    q,
                    kv_cache,
                    weights,
                    context_lens,
                    block_table,
                    schedule_meta,
                    max_context_len,
                    clean_logits=False,
                    logits_dtype=torch.float32,
                    indices=None,
                ):
                    if type(clean_logits) is not bool:
                        raise TypeError("clean_logits must be bool")
                    records["logits_indices"] = indices
                    return torch.full((weights.shape[0], max_context_len), 1.5, dtype=logits_dtype,
                        device=weights.device)
            else:
                def fp8_fp4_paged_mqa_logits(
                    q,
                    kv_cache,
                    weights,
                    context_lens,
                    block_table,
                    schedule_meta,
                    max_context_len,
                    indices=None,
                ):
                    records["logits_indices"] = indices
                    return torch.full((weights.shape[0], max_context_len), 1.5, dtype=torch.bfloat16,
                        device=weights.device)
            _FakeDG.fp8_fp4_paged_mqa_logits = staticmethod(fp8_fp4_paged_mqa_logits)
            return _FakeDG(), records
        cols = torch.arange(n_groups, device=device, dtype=torch.int32).unsqueeze(0)
        for B, S, row_lens_data in ((2, 2, [[30, 55], [40, 20]]), (4, 1, [[30], [55], [40], [20]]),):
            q = torch.randn((B, S, 16, 128), dtype=torch.bfloat16, device=device)
            gk_buf = torch.zeros((B * 2 * 32, 132), dtype=torch.uint8, device=device).view(-1, 32 * 132)
            table = torch.arange(B * 2, dtype=torch.int32, device=device).view(B, 2)
            weights = torch.ones((B, S, 16), dtype=torch.bfloat16, device=device)
            row_lens = torch.tensor(row_lens_data, dtype=torch.int32, device=device)
            in_bounds = cols < row_lens.reshape(-1, 1)
            for legacy_10arg in (False, True):
                fake_dg, records = _make_fake_dg(legacy_10arg)
                with (
                    mock.patch.object(indexer_score_kernels, "_get_deep_gemm_mqa", return_value=fake_dg),
                    mock.patch.object(indexer_score_kernels, "_supports_mxfp8_paged_mqa", return_value=True),
                    torch.inference_mode(),
                ):
                    got = indexer_score_kernels.paged_mxfp8_mqa_logits(q, gk_buf, table, weights, row_lens, seq=128,
                        n_groups=n_groups, head_scale=1.0, skip_oob_fill=False)
                self.assertIsNotNone(got, f"B={B} S={S} legacy_10arg={legacy_10arg}")
                self.assertEqual(got.dtype, torch.float32)
                self.assertEqual(tuple(got.shape), (B * S, n_groups))
                self.assertTrue(torch.equal(torch.isneginf(got), ~in_bounds))
                self.assertTrue(torch.all(got[in_bounds] == 1.5))
                self.assertIn("meta_indices", records)
                self.assertIn("logits_indices", records)
                self.assertIsInstance(records["meta_indices"], torch.Tensor)
                self.assertIsInstance(records["logits_indices"], torch.Tensor)
                self.assertEqual(records["logits_indices"].dtype, torch.int32)
                self.assertEqual(records["logits_indices"].numel(), B * S)
                self.assertTrue(torch.equal(records["meta_indices"], records["logits_indices"]))
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_q_rope_mxfp8_quant_fused_weights_and_step_index_cache_cg(self):
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        device = torch.device("cuda")
        torch.manual_seed(505)
        args, rope, _, _ = self._make_idx_setup(device, q_lora_rank=256, vocab_size=64, sliding_window=512,
            mrope_section=(12, 10, 10), indexer_heads=16, indexer_head_dim=128, idx_group_topk=512,
            indexer_compress_ratio=4, index_topk=2048, fp8_kv_cache=True, build_mod=False)
        B, S = 4, 6
        q_raw = (torch.randn(B, S, 16, 128, device=device) * 0.3).to(torch.bfloat16)
        pos = torch.randint(0, 512, (B, S), device=device)
        cos_b, sin_b = rope.cos_sin(pos, "indexed_attention")
        cos_1, sin_1 = rope.cos_sin(pos[:1], "indexed_attention")
        head_scale = 0.0220970869
        with torch.inference_mode():
            res2 = indexer_score_kernels.q_rope_mxfp8_quant(q_raw, cos_b, sin_b)
            self.assertIsNotNone(res2)
            self.assertEqual(len(res2), 2)
            w_parent = torch.randn(B, S * 2, 16, device=device, dtype=torch.bfloat16)
            w_strided = w_parent[:, ::2, :]  # non-contiguous stride
            for rot in (True, False):
                for c_arg in ((cos_b, sin_b), (cos_1, sin_1)):
                    for w_in in (w_strided, w_strided.float()):
                        c_in, s_in = c_arg if rot else (None, None)
                        ref_q, ref_sf = indexer_score_kernels.q_rope_mxfp8_quant(q_raw, c_in, s_in)
                        got_q, got_sf, got_hw = indexer_score_kernels.q_rope_mxfp8_quant(
                            q_raw, c_in, s_in, weights=w_in, head_scale=head_scale
                        )
                        ref_hw = (w_in.reshape(B * S, 16).float() * head_scale).to(torch.bfloat16)
                        torch.testing.assert_close(got_q.view(torch.uint8), ref_q.view(torch.uint8), rtol=0, atol=0)
                        torch.testing.assert_close(got_sf, ref_sf, rtol=0, atol=0)
                        torch.testing.assert_close(got_hw, ref_hw, rtol=0, atol=0)
            q_emp = torch.empty((0, S, 16, 128), dtype=torch.bfloat16, device=device)
            w_emp = torch.empty((0, S, 16), dtype=torch.bfloat16, device=device)
            self.assertEqual(len(indexer_score_kernels.q_rope_mxfp8_quant(q_emp, weights=w_emp)), 3)
            B_i, S_i = 2, 300
            ctx_test = torch.full((B_i, S_i), 100, dtype=torch.int32, device=device)
            ctx_test[0, 50:120] = 40  # drop inside first BLOCK_S=256
            ctx_test[0, 256:280] = 10  # drop exactly at BLOCK_S=256 boundary
            ctx_test[1, 200] = 20  # single non-monotonic drop in req 1
            ind_triton = torch.empty((B_i * S_i,), dtype=torch.int32, device=device)
            indexer_score_kernels._hy4_mxfp8_indices_1cta_kernel[(1,)](
                ctx_test.contiguous(), ind_triton, B_i, S_i, BLOCK_S=256, num_warps=4
            )
            dec = ctx_test[:, 1:] < ctx_test[:, :-1]
            req_ids = torch.arange(B_i, dtype=torch.int32, device=device).unsqueeze(1).expand(B_i, S_i)
            b_shifts = dec.sum(dim=1, dtype=torch.int32)
            b_base = torch.cumsum(b_shifts, dim=0, dtype=torch.int32) - b_shifts
            in_req = torch.nn.functional.pad(torch.cumsum(dec, dim=1, dtype=torch.int32), (1, 0))
            ind_ref = (req_ids + b_base.unsqueeze(1) + in_req).to(torch.int32).reshape(-1)
            torch.testing.assert_close(ind_triton, ind_ref, rtol=0, atol=0)
            if indexer_score_kernels._supports_mxfp8_paged_mqa(device):
                _, _, _, idx_mod = self._make_idx_setup(device, q_lora_rank=256, w_in_dim=256, w_proj_scale=0.05,
                    w_proj_dtype=torch.bfloat16, ape_scale=0.05, vocab_size=64, sliding_window=512,
                    mrope_section=(12, 10, 10), indexer_heads=16, indexer_head_dim=128, idx_group_topk=512,
                    indexer_compress_ratio=4, index_topk=2048, fp8_kv_cache=True)
                idx_mod._refresh_pool_weight_state()
                from rtp_llm.models_py.modules.hy4flash import paged_kernels
                K, seq = 1024, 128
                ng = K // 4
                width = K // seq
                n_blocks = 2 * B * width + 4
                gk_bf = (torch.randn(n_blocks * (seq // 4), 128, device=device) * 0.25).to(torch.bfloat16)
                gk_fp8 = gk_bf.to(torch.float8_e4m3fn).view(n_blocks, seq // 4, 128)
                gk_buf = torch.empty((n_blocks, (seq // 4) * 132), dtype=torch.uint8, device=device)
                gk_buf[:, : (seq // 4) * 128].copy_(gk_fp8.view(torch.uint8).reshape(n_blocks, -1))
                gk_buf[:, (seq // 4) * 128 :].view(torch.int32).fill_(0x7F7F7F7F)
                tbl_all = torch.arange(2 * B * width, dtype=torch.int32, device=device).view(2 * B, width)
                tbl_buf = tbl_all[:B].clone()
                rl_buf = torch.tensor(
                    [[100, 101, 102, 103, 104, 105], [240, 241, 60, 61, 62, 63], [ng - 5, ng - 4, ng - 3, ng - 2, ng - 1, ng], [150, 151, 152, 80, 81, 82]],
                    dtype=torch.int32, device=device,
                )
                w_in = torch.randn(B, S, 16, dtype=torch.bfloat16, device=device)
                sc = {}
                _ = indexer_score_kernels.paged_mxfp8_mqa_logits(
                    q_raw, gk_buf, tbl_buf, w_in, rl_buf, seq=seq, n_groups=ng,
                    head_scale=head_scale, q_cos=cos_b, q_sin=sin_b, skip_oob_fill=True, step_index_cache=sc,
                )
                out_l0 = torch.empty((B * S, ng), dtype=torch.float32, device=device)
                out_l1 = torch.empty((B * S, ng), dtype=torch.float32, device=device)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    sc_cg = {}
                    r0 = indexer_score_kernels.paged_mxfp8_mqa_logits(
                        q_raw, gk_buf, tbl_buf, w_in, rl_buf, seq=seq, n_groups=ng,
                        head_scale=head_scale, q_cos=cos_b, q_sin=sin_b, skip_oob_fill=True, step_index_cache=sc_cg,
                    )
                    r1 = indexer_score_kernels.paged_mxfp8_mqa_logits(
                        q_raw, gk_buf, tbl_buf, w_in, rl_buf, seq=seq, n_groups=ng,
                        head_scale=head_scale, q_cos=cos_b, q_sin=sin_b, skip_oob_fill=True, step_index_cache=sc_cg,
                    )
                    out_l0.copy_(r0)
                    out_l1.copy_(r1)
                rl_buf.copy_(torch.tensor(
                    [[200, 201, 50, 51, 52, 53], [10, 11, 12, 13, 14, 15], [120, 121, 122, 123, 32, 33], [250, 251, 252, 253, 254, 255]],
                    dtype=torch.int32, device=device,
                ))
                tbl_buf.copy_(tbl_all[B:2 * B])
                cg.replay()
                torch.cuda.synchronize()
                ref = indexer_score_kernels.paged_mxfp8_mqa_logits(
                    q_raw, gk_buf, tbl_buf, w_in, rl_buf, seq=seq, n_groups=ng,
                    head_scale=head_scale, q_cos=cos_b, q_sin=sin_b, skip_oob_fill=True, step_index_cache=None,
                )
                cols_m = torch.arange(ng, dtype=torch.int32, device=device).unsqueeze(0)
                mask_m = cols_m < rl_buf.reshape(-1, 1)
                self.assertTrue(torch.equal(out_l0[mask_m], ref[mask_m]))
                self.assertTrue(torch.equal(out_l1[mask_m], ref[mask_m]))
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_bf16_topk_v3_stride_and_chunked_b_step_index_cache(self):
        from types import SimpleNamespace
        from unittest import mock
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        from rtp_llm.models_py.modules.hy4flash.indexer import _fast_topk_raw
        from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool
        device = torch.device("cuda")
        torch.manual_seed(808)
        rows, n_groups, stride0 = 16, 16384, 16896
        buf_bf16 = torch.randn((rows, stride0), dtype=torch.bfloat16, device=device)
        bf16_view = buf_bf16[:, :n_groups]
        rlens = torch.randint(4096, n_groups + 1, (rows,), dtype=torch.int32, device=device)
        with torch.inference_mode():
            idx_bf16 = _fast_topk_raw(bf16_view, 2048, n_groups, row_lens=rlens)
            idx_fp32 = _fast_topk_raw(bf16_view.float().contiguous(), 2048, n_groups, row_lens=rlens)
        self.assertIsNotNone(idx_bf16)
        self.assertIsNotNone(idx_fp32)
        for r in range(rows):
            rlen = int(rlens[r].item())
            got_ids = idx_bf16[r]
            self.assertTrue((got_ids >= 0).all() and (got_ids < rlen).all())
            self.assertEqual(torch.unique(got_ids).numel(), 2048)
            got_vals = bf16_view[r, got_ids.long()].float().sort().values
            ref_vals = bf16_view[r, idx_fp32[r].long()].float().sort().values
            self.assertTrue(torch.equal(got_vals, ref_vals))
        uniq_vals = torch.linspace(-10.0, 10.0, n_groups, dtype=torch.bfloat16, device=device)
        uniq_buf = torch.empty((rows, stride0), dtype=torch.bfloat16, device=device)
        for r in range(rows):
            uniq_buf[r, :n_groups] = uniq_vals[torch.randperm(n_groups, device=device)]
        uniq_view = uniq_buf[:, :n_groups]
        with torch.inference_mode():
            uidx_bf16 = _fast_topk_raw(uniq_view, 2048, n_groups, row_lens=rlens)
            uidx_fp32 = _fast_topk_raw(uniq_view.float().contiguous(), 2048, n_groups, row_lens=rlens)
            uv_bf16 = uniq_view.gather(1, uidx_bf16.long()).float().sort(dim=-1).values
            uv_fp32 = uniq_view.gather(1, uidx_fp32.long()).float().sort(dim=-1).values
        self.assertTrue(torch.equal(uv_bf16, uv_fp32))
        if not indexer_score_kernels._supports_mxfp8_paged_mqa(device):
            return
        dg = indexer_score_kernels._get_deep_gemm_mqa()
        if dg is None:
            return
        args, rope, _, idx_mod = self._make_idx_setup(device, q_lora_rank=256, w_in_dim=256, w_proj_scale=0.05,
            w_proj_dtype=torch.bfloat16, ape_scale=0.05, vocab_size=64, sliding_window=512,
            mrope_section=(12, 10, 10), indexer_heads=16, indexer_head_dim=128, idx_group_topk=512,
            indexer_compress_ratio=4, index_topk=2048)
        B, S, K, seq = 4, 8, 4096, 128
        width = K // seq
        n_blocks = B * width + 2
        tbl = torch.arange(B * width, dtype=torch.int32, device=device).view(B, width).contiguous()
        pool_buf = torch.zeros((n_blocks, seq * 132), dtype=torch.uint8, device=device)
        lp = _LayerPool("indexer_kv",
            SimpleNamespace(layer_id=0, seq_size_per_block=seq, tag="indexer_kv", kv_cache_base=pool_buf), tbl, 132)
        hid = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
        qres = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
        pq = torch.arange(K - S, K, device=device).view(1, 1, S).expand(3, B, S).clone()
        pk = torch.arange(K, device=device).view(1, 1, K).expand(3, B, K).clone()
        kv_lens = torch.full((B,), K, dtype=torch.long, device=device)
        step_cache = {}
        from rtp_llm.models_py.modules.hy4flash import indexer as indexer_mod
        chunk_calls = [0]
        orig_batched = indexer_score_kernels.batched_bf16_mqa_logits
        def _count_batched(*a, **kw):
            chunk_calls[0] += 1
            return orig_batched(*a, **kw)
        with (
            torch.inference_mode(),
            mock.patch.object(indexer_mod, "_INDEXER_LOGITS_MAX_ELEMS", 2 * S * (K // 4)),
            mock.patch.object(indexer_score_kernels, "batched_bf16_mqa_logits", side_effect=_count_batched),
        ):
            r1_idx, r1_len = idx_mod.topk_indices(
                hid, qres, None, pq, pk, kv_lens, kv_limit=K, indexer_pool=lp, k_max=K, step_index_cache=step_cache
            )
            r2_idx, r2_len = idx_mod.topk_indices(
                hid, qres, None, pq, pk, kv_lens, kv_limit=K, indexer_pool=lp, k_max=K, step_index_cache=step_cache
            )
            ref_idx, ref_len = idx_mod.topk_indices(
                hid, qres, None, pq, pk, kv_lens, kv_limit=K, indexer_pool=lp, k_max=K, step_index_cache=None
            )
        self.assertEqual(chunk_calls[0], 6)
        self.assertTrue(torch.equal(r1_idx, ref_idx))
        self.assertTrue(torch.equal(r1_len, ref_len))
        self.assertTrue(torch.equal(r2_idx, ref_idx))
        self.assertTrue(torch.equal(r2_len, ref_len))
if __name__ == "__main__":
    unittest.main()
