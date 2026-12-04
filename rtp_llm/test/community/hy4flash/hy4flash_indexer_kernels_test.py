"""Hy4-flash compressed indexer kernel tests:
  * fused group-pooling epilogue (true 2D [ratio, D] ape + 1D [D] ape, 1-ulp bf16 bound);
  * persistent_topk recall-set selection + gate fallbacks;
  * FP8 token-level & compressed BF16/FP8 paged MQA kernels + adversarial cache invariance.
"""

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash.indexer import _select_recall_set
from rtp_llm.models_py.modules.hy4flash.indexer_pool_kernels import (
    _can_use_pool_epilogue,
    pool_epilogue_fused,
)

_CUDA = torch.cuda.is_available()


def _pool_gemms(keys, wv, wg, ratio):
    B, K, D = keys.shape
    ng = K // ratio
    grouped = keys[:, : ng * ratio].reshape(B, ng, ratio, D).float()
    return F.linear(grouped, wv), F.linear(grouped, wg)


def _eager_pool(keys, wv, wg, ape, kn, ratio, eps):
    B, K, D = keys.shape
    ng = K // ratio
    grouped = keys[:, : ng * ratio].reshape(B, ng, ratio, D).float()
    values = F.linear(grouped, wv)
    gates = F.linear(grouped, wg) + ape
    pooled = (values * gates.softmax(dim=2)).sum(dim=2)
    pooled = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + eps)
    return (pooled * kn).to(keys.dtype)


class IndexerPoolKernelTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_one_ulp_bound_2d_ape_all_geometries(self):
        """Production ape is 2D [ratio, D] with distinct rows per slot."""
        torch.manual_seed(0)
        for B, ng, ratio, D in (
            (2, 100, 4, 128),
            (1, 4000, 4, 128),
            (3, 50, 4, 64),
            (2, 20, 2, 128),
            (1, 512, 8, 128),
        ):
            for _ in range(4):
                K = ng * ratio
                keys = (torch.randn(B, K, D, device="cuda") * 0.5).to(torch.bfloat16)
                wv = torch.randn(D, D, device="cuda") * 0.05
                wg = torch.randn(D, D, device="cuda") * 0.05
                # Distinct per-slot rows (plus a slot-index offset so a broken
                # row-0 broadcast fails loudly instead of passing by luck).
                slot_bias = (
                    torch.arange(ratio, device="cuda", dtype=torch.float32)[:, None]
                    * 1.5
                )
                ape = torch.randn(ratio, D, device="cuda") * 0.5 + slot_bias
                kn = torch.randn(D, device="cuda") * 0.5 + 1.0
                values, gates = _pool_gemms(keys, wv, wg, ratio)
                with torch.inference_mode():
                    self.assertTrue(
                        _can_use_pool_epilogue(
                            values, gates, ratio, ape=ape, key_norm=kn
                        )
                    )
                    got = pool_epilogue_fused(values, gates, ape, kn, ratio, 1e-5)
                self.assertIsNotNone(got)
                self.assertEqual(tuple(got.shape), (B, ng, D))
                self.assertEqual(got.dtype, torch.bfloat16)
                ref = _eager_pool(keys, wv, wg, ape, kn, ratio, 1e-5)
                gf, rf = got.float(), ref.float()
                ulp = rf.abs() * (2.0**-8) + 2**-10
                bad = ((gf - rf).abs() > ulp * 1.5).float().mean().item()
                self.assertLessEqual(
                    bad, 1e-4, f"2D ape ulp violations {bad} at B{B}ng{ng}r{ratio}D{D}"
                )
                maxabs = (gf - rf).abs().max().item()
                scale = rf.abs().mean().item()
                self.assertLessEqual(
                    maxabs,
                    max(scale * 2**-7, 2**-6),
                    f"2D ape absolute bound at B{B}ng{ng}r{ratio}D{D}",
                )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_one_ulp_bound_1d_ape_defensive(self):
        """1D [D] ape remains defensively supported via stride_ape_r == 0."""
        torch.manual_seed(1)
        B, ng, ratio, D = 2, 64, 4, 128
        keys = (torch.randn(B, ng * ratio, D, device="cuda") * 0.5).to(torch.bfloat16)
        wv = torch.randn(D, D, device="cuda") * 0.05
        wg = torch.randn(D, D, device="cuda") * 0.05
        ape = torch.randn(D, device="cuda") * 0.5
        kn = torch.randn(D, device="cuda") * 0.5 + 1.0
        values, gates = _pool_gemms(keys, wv, wg, ratio)
        with torch.inference_mode():
            self.assertTrue(
                _can_use_pool_epilogue(values, gates, ratio, ape=ape, key_norm=kn)
            )
            got = pool_epilogue_fused(values, gates, ape, kn, ratio, 1e-5)
        self.assertIsNotNone(got)
        ref = _eager_pool(keys, wv, wg, ape, kn, ratio, 1e-5)
        gf, rf = got.float(), ref.float()
        ulp = rf.abs() * (2.0**-8) + 2**-10
        bad = ((gf - rf).abs() > ulp * 1.5).float().mean().item()
        self.assertLessEqual(bad, 1e-4)

    def test_gate_misses(self):
        values = torch.randn(2, 16, 4, 128)
        gates = torch.randn(2, 16, 4, 128)
        self.assertFalse(_can_use_pool_epilogue(values, gates, 4))  # CPU
        if _CUDA:
            v = torch.randn(2, 16, 4, 128, device="cuda")
            g = torch.randn(2, 16, 4, 128, device="cuda")
            self.assertFalse(_can_use_pool_epilogue(v.to(torch.bfloat16), g, 4))
            self.assertFalse(_can_use_pool_epilogue(v, g[:, :, :, :64], 4))
            bad_ape = torch.randn(3, 128, device="cuda")
            self.assertFalse(_can_use_pool_epilogue(v, g, 4, ape=bad_ape))
            with torch.enable_grad():
                self.assertFalse(_can_use_pool_epilogue(v, g, 4))


class RecallSetSelectionTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_set_equality_steady_state(self):
        torch.manual_seed(0)
        for rows, L, topk in ((4, 16384, 511), (8, 16384, 511), (2, 32768, 2047)):
            logits = torch.randn(rows, L, device="cuda") * 3.0
            with torch.inference_mode():
                got = _select_recall_set(logits, topk)
            ref = logits.topk(topk, dim=-1, sorted=True).indices
            self.assertEqual(tuple(got.shape), (rows, topk))
            for r in range(rows):
                self.assertEqual(
                    set(got[r].tolist()),
                    set(ref[r].tolist()),
                    f"row {r} recall set differs (steady state, no ties)",
                )
            self.assertTrue((got >= 0).all() and (got < L).all())

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_masked_inf_entries_equivalence(self):
        torch.manual_seed(1)
        rows, L, own, topk = 3, 16384, 600, 511
        logits = torch.randn(rows, L, device="cuda") * 3.0
        logits[:, own:] = float("-inf")
        with torch.inference_mode():
            got = _select_recall_set(logits, topk)
        ref = logits.topk(topk, dim=-1, sorted=True).indices
        for r in range(rows):
            g = set(got[r].tolist())
            t = set(ref[r].tolist())
            g_fin = {i for i in g if logits[r, i] != float("-inf")}
            t_fin = {i for i in t if logits[r, i] != float("-inf")}
            self.assertEqual(g_fin, t_fin, "finite recall set differs")
            self.assertTrue(all(logits[r, i] == float("-inf") for i in g - g_fin))

    def test_gate_fallbacks(self):
        logits = torch.randn(2, 100)
        got = _select_recall_set(logits, 37)
        ref = logits.topk(37, dim=-1).indices
        self.assertTrue(torch.equal(got, ref))
        with torch.enable_grad():
            cpu = torch.randn(2, 16384)
            got2 = _select_recall_set(cpu, 511)
            self.assertTrue(torch.equal(got2, cpu.topk(511, dim=-1).indices))


class TokenIndexerFp8ParityTest(unittest.TestCase):
    """Hy4-FP8 token-level DSA fast CUDA lane (_fp8_token_topk:
    sgl_per_token_group_quant_fp8 + legacy_fp8_mqa_logits(clean_logits=True)
    + fast_topk_v2 / fast_topk_v2_variable) vs exact FP32 eager oracle."""

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fp8_token_topk_matches_fp32_oracle(self):
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4TokenIndexer
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import _mini_args
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(0)
        for topk, B, S, K, kv_lens_list in (
            (2048, 1, 1, 3072, [3072]),
            (2048, 2, 1, 3072, [512, 3000]),
            (512, 1, 4, 1536, [1536]),
        ):
            args = _mini_args(
                dim=256,
                q_lora_rank=128,
                qk_nope=64,
                qk_rope=64,
                mrope_section=[12, 10, 10],
                indexer_heads=32,
                indexer_head_dim=128,
                index_topk=topk,
                use_compressed_indexer=False,
                layer_types=["indexed_attention"],
                indexer_types=["full"],
                n_layers=1,
            )
            lw = {
                W.hy4_indexer_wq: (torch.randn(32 * 128, 128, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_indexer_wk: (torch.randn(128, 256, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
                W.hy4_indexer_key_norm: torch.ones(
                    128, device="cuda", dtype=torch.bfloat16
                ),
                W.hy4_indexer_key_norm_b: torch.zeros(
                    128, device="cuda", dtype=torch.bfloat16
                ),
                W.hy4_indexer_head_w: (torch.randn(32, 256, device="cuda") * 0.1).to(
                    torch.bfloat16
                ),
            }
            idx = Hy4TokenIndexer(args, lw, Hy4Rope(args))
            hidden = (torch.randn(B, S, 256, device="cuda") * 0.3).to(torch.bfloat16)
            q_resid = (torch.randn(B, S, 128, device="cuda") * 0.3).to(torch.bfloat16)
            keys = (torch.randn(B, K, 128, device="cuda") * 0.3).to(torch.bfloat16)
            kv_lens = torch.tensor(kv_lens_list, dtype=torch.long, device="cuda")
            q_pos = kv_lens[:, None] - S + torch.arange(S, device="cuda")
            pos_ids = q_pos.unsqueeze(0).expand(3, B, S)

            with torch.inference_mode():
                fast = idx.topk_indices(
                    hidden,
                    q_resid,
                    keys,
                    pos_ids,
                    kv_lens,
                    kv_limit=K,
                    allow_dense_shortcut=False,
                    use_fp8_kernel=True,
                )
                ref = idx.topk_indices(
                    hidden,
                    q_resid,
                    keys,
                    pos_ids,
                    kv_lens,
                    kv_limit=K,
                    allow_dense_shortcut=False,
                    use_fp8_kernel=False,
                )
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
                        self.assertGreaterEqual(
                            overlap,
                            int(topk * 0.85),
                            f"topk={topk} B={B} S={S} row=({b},{s}): overlap {overlap}/{topk}",
                        )


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA required for Wave C indexer kernel parity"
)
class WaveCIndexerKernelsTest(unittest.TestCase):
    """Parity and CUDA-graph capture/replay verification for Wave C kernels:
    direct-paged & batched BF16 MQA scoring, Ozaki 2xBF16 group pooling + RoPE,
    1-launch prune-one & group-recall expansion, and Hy4TokenIndexer paged write."""

    @staticmethod
    def _dense_k_from_paged(pool_flat, table, B, K, seq, row_stride, device):
        n_pages = table.shape[1]
        k_dense = torch.empty((B, K, 128), dtype=torch.bfloat16, device=device)
        for b_i in range(B):
            for p_i in range(n_pages):
                bid = int(table[b_i, p_i].item())
                start_t = p_i * seq
                take = min(seq, K - start_t)
                k_dense[b_i, start_t : start_t + take] = pool_flat[
                    bid * row_stride : bid * row_stride + take * 128
                ].view(take, 128)
        return k_dense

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

        kw = dict(
            n_layers=1,
            dim=256,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=heads,
            swa_heads=swa_heads,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
            indexer_group_topk=idx_group_topk,
            fp8_kv_cache=fp8_kv_cache,
        )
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
            W.hy4_indexer_wq: (
                torch.randn(16 * 128, w_in_dim, device=device) * 0.05
            ).to(torch.bfloat16),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_token_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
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
            W.hy4_indexer_ape: (
                torch.randn(4, 128, device=device, dtype=torch.float32) * ape_scale
            ),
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
                pool_flat = (
                    torch.randn(n_blocks * row_stride, device=device) * 0.2
                ).to(torch.bfloat16)
                perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
                table = perm[: B * n_pages].view(B, n_pages).contiguous()
                q = (torch.randn(B, S, H, 128, device=device) * 0.2).to(torch.bfloat16)
                w = torch.randn(B, S, H, device=device, dtype=torch.float32) * 0.1
                rl = torch.randint(1, K + 1, (B, S), device=device, dtype=torch.int32)
                if S >= 8:
                    # Prefill kernel relies on monotonically non-decreasing row_lens along S.
                    base = torch.randint(
                        1, K - S + 1, (B, 1), device=device, dtype=torch.int32
                    )
                    rl = (
                        base + torch.arange(S, device=device, dtype=torch.int32)
                    ).clamp(max=K)

                # Build dense keys from paged pool for oracle comparison
                k_dense = torch.zeros(B, K, 128, device=device, dtype=torch.bfloat16)
                for b in range(B):
                    for pos in range(K):
                        bid = int(table[b, pos // seq].item())
                        off = pos % seq
                        k_dense[b, pos] = pool_flat[
                            bid * row_stride
                            + off * 128 : bid * row_stride
                            + (off + 1) * 128
                        ]

                with torch.inference_mode():
                    got_paged = paged_bf16_mqa_logits(
                        q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks
                    )
                    got_batched = batched_bf16_mqa_logits(q, k_dense, w, rl)
                    scores = torch.relu(
                        torch.matmul(
                            q.float(), k_dense.float().unsqueeze(1).transpose(-1, -2)
                        )
                    )
                    ref = (
                        torch.matmul(w.unsqueeze(-2), scores)
                        .squeeze(-2)
                        .reshape(B * S, K)
                    )
                    col = torch.arange(K, device=device)
                    ref = ref.masked_fill(
                        col[None, :] >= rl.reshape(-1, 1), float("-inf")
                    )

                for label, got in (("paged", got_paged), ("batched", got_batched)):
                    self.assertIsNotNone(got)
                    self.assertTrue(
                        torch.equal(torch.isinf(got), torch.isinf(ref)),
                        f"{label} seq={seq} B={B} S={S} inf mask mismatch",
                    )
                    finite = torch.isfinite(ref)
                    if finite.any():
                        diff = (got[finite] - ref[finite]).abs().max().item()
                        self.assertLess(
                            diff,
                            2e-3,
                            f"{label} seq={seq} B={B} S={S} max_diff={diff}",
                        )

        # CUDA Graph capture + live replay with mutated q, pool, table, and row_lens
        B, S, H, K, seq = 4, 1, 32, 256, 64
        n_pages = K // seq
        n_blocks = B * n_pages + 4
        row_stride = seq * 128
        pool_flat = (torch.randn(n_blocks * row_stride, device=device) * 0.2).to(
            torch.bfloat16
        )
        table = torch.arange(B * n_pages, device=device, dtype=torch.int32).view(
            B, n_pages
        )
        q = (torch.randn(B, S, H, 128, device=device) * 0.2).to(torch.bfloat16)
        w = torch.randn(B, S, H, device=device, dtype=torch.float32) * 0.1
        rl = torch.tensor([[64], [128], [200], [256]], device=device, dtype=torch.int32)
        out_buf = torch.empty(B * S, K, device=device, dtype=torch.float32)
        with torch.inference_mode():
            # Warmup
            paged_bf16_mqa_logits(
                q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                res = paged_bf16_mqa_logits(
                    q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks
                )
                out_buf.copy_(res)
            # Mutate live inputs and replay
            q.normal_(0, 0.2)
            pool_flat.normal_(0, 0.2)
            rl.copy_(
                torch.tensor(
                    [[32], [256], [96], [17]], device=device, dtype=torch.int32
                )
            )
            g.replay()
            torch.cuda.synchronize()
            eager = paged_bf16_mqa_logits(
                q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks
            )
        torch.testing.assert_close(out_buf, eager, rtol=0, atol=0)

    def test_ozaki_pool_rope_direct_paged_parity_and_expand_recall(self):
        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            expand_group_recall_to_token_topk,
        )

        device = torch.device("cuda")
        torch.manual_seed(7)
        _, rope, _, idx = self._make_idx_setup(device, heads=4, swa_heads=4)
        B, K = 3, 256
        n_groups = K // 4
        toks = (torch.randn(B, K, 128, device=device) * 0.3).to(torch.bfloat16)
        gpos = torch.arange(0, K, 4, device=device).unsqueeze(0).expand(B, -1)
        gcos, gsin = rope.cos_sin(gpos, "indexed_attention")

        with torch.inference_mode():
            got_roped, was_roped = idx._pool_groups_maybe_rope(
                toks, g_cos=gcos, g_sin=gsin
            )
            self.assertTrue(was_roped)
            # FP32 eager oracle
            grouped = toks.reshape(B, n_groups, 4, 128).float()
            val = torch.nn.functional.linear(grouped, idx.key_value_w)
            gat = torch.nn.functional.linear(grouped, idx.key_gate_w)
            pooled = (val * (gat + idx.ape).softmax(dim=2)).sum(dim=2)
            pooled = pooled * torch.rsqrt(
                pooled.pow(2).mean(dim=-1, keepdim=True) + idx.eps
            )
            pooled = (pooled * idx.key_norm).to(torch.bfloat16)
            ref_roped = idx._partial_rope(pooled.unsqueeze(2), gcos, gsin).squeeze(2)

        cos_sim = torch.nn.functional.cosine_similarity(
            got_roped.float().flatten(), ref_roped.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_sim, 0.99995, f"Ozaki+RoPE cos_sim={cos_sim}")

        # Test expand_group_recall_to_token_topk bit-exactness on mixed short + long batch
        B_e, S_e, K_e, cand = 3, 4, 3000, 2048
        kv_lens = torch.tensor([120, 2050, 2999], device=device, dtype=torch.long)
        q_slots = kv_lens[:, None] - S_e + torch.arange(S_e, device=device)
        q_grp = q_slots // 4
        rec_prefix = torch.randint(
            0, 600, (B_e, S_e, 511), device=device, dtype=torch.long
        )
        recall = torch.cat([rec_prefix, q_grp.unsqueeze(-1)], dim=-1)
        with torch.inference_mode():
            got_i, got_l = expand_group_recall_to_token_topk(
                recall, kv_lens, K_e, 4, cand
            )
            # Eager reference
            j_cand = torch.arange(cand, device=device, dtype=torch.int32).view(
                1, 1, cand
            )
            qs32 = q_slots.to(torch.int32)
            dense_idx = torch.where(
                j_cand <= qs32.unsqueeze(-1), j_cand, torch.full_like(j_cand, -1)
            )
            offsets = torch.arange(4, device=device, dtype=torch.long)
            recalled = (recall.unsqueeze(-1) * 4 + offsets).flatten(-2)
            vg = (recall >= 0) & (recall < q_grp.unsqueeze(-1))
            vg[..., -1] = True
            valid = vg.unsqueeze(-1).expand(-1, -1, -1, 4).reshape(B_e, S_e, -1)
            valid = valid & (recalled <= q_slots.unsqueeze(-1)) & (recalled < K_e)
            sparse_idx = torch.where(
                valid,
                recalled.to(torch.int32),
                torch.full_like(recalled, -1, dtype=torch.int32),
            )
            short_q = q_slots < cand
            ref_i = torch.where(short_q.unsqueeze(-1), dense_idx, sparse_idx)
            own_in = (q_slots - q_grp * 4 + 1).to(torch.int32)
            ref_l = torch.where(
                short_q,
                (qs32 + 1).clamp(min=1, max=cand),
                (511 * 4 + own_in).clamp(min=1, max=cand),
            )
        self.assertTrue(torch.equal(got_i, ref_i))
        self.assertTrue(torch.equal(got_l, ref_l))

    def test_indexer_chunked_s_bit_exact(self):
        """Regression: chunking long-context indexer logits along S must be
        bit-exact vs unchunked for both Hy4CompressedIndexer.group_recall and
        _bf16_token_topk (including non-multiple-of-8 tail chunks)."""
        from rtp_llm.models_py.modules.hy4flash import indexer as idx_mod
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.indexer import (
            Hy4CompressedIndexer,
            _bf16_token_topk,
        )
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        torch.manual_seed(77)
        args = Hy4Args(
            dim=256,
            n_layers=2,
            heads=4,
            swa_heads=4,
            qk_nope=64,
            qk_rope=64,
            v_head=64,
            q_lora_rank=128,
            kv_lora_rank=64,
            mrope_section=[16, 8, 8],
            layer_types=["indexed_attention", "indexed_attention"],
            mlp_layer_types=["dense", "dense"],
            indexer_compress_ratio=4,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_group_topk=512,
        )
        lw = {
            W.hy4_indexer_wq: (torch.randn(16 * 128, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_token_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_kv_proj: torch.randn(
                128, 128, device=device, dtype=torch.float32
            )
            * 0.05,
            W.hy4_indexer_kgate: torch.randn(
                128, 128, device=device, dtype=torch.float32
            )
            * 0.05,
            W.hy4_indexer_key_norm: torch.ones(128, device=device, dtype=torch.float32),
            W.hy4_indexer_ape: torch.randn(4, 128, device=device, dtype=torch.float32)
            * 0.05,
        }
        rope = Hy4Rope(args)
        idx = Hy4CompressedIndexer(args, lw, rope)

        # 1) Compressed indexer group_recall with S=19 (2x8 + 3 tail) and G=600 (>512).
        B, S, G = 1, 19, 600
        hidden = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
        q_resid = (torch.randn(B, S, 128, device=device) * 0.2).to(torch.bfloat16)
        gkeys = (torch.randn(B, G, 128, device=device) * 0.2).to(torch.bfloat16)
        gpos = torch.arange(0, G * 4, 4, device=device).unsqueeze(0)
        qpos = torch.arange(550 * 4, 550 * 4 + S, device=device).unsqueeze(0)
        qgi = qpos // 4

        orig_lim = idx_mod._INDEXER_LOGITS_MAX_ELEMS
        with torch.inference_mode():
            ref_rec = idx.group_recall(hidden, q_resid, gkeys, gpos, qpos, qgi)
            try:
                idx_mod._INDEXER_LOGITS_MAX_ELEMS = 8 * G
                got_rec = idx.group_recall(hidden, q_resid, gkeys, gpos, qpos, qgi)
            finally:
                idx_mod._INDEXER_LOGITS_MAX_ELEMS = orig_lim
        self.assertTrue(torch.equal(got_rec, ref_rec))

        # 2) Token-level _bf16_token_topk with S=19, K=600, topk=512.
        q_tok = (torch.randn(B, S, 32, 128, device=device) * 0.2).to(torch.bfloat16)
        k_tok = (torch.randn(B, G, 128, device=device) * 0.2).to(torch.bfloat16)
        hw_tok = (torch.randn(B, S, 32, device=device) * 0.2).to(torch.bfloat16)
        row_lens = torch.arange(
            540, 540 + S, device=device, dtype=torch.long
        ).unsqueeze(0)
        with torch.inference_mode():
            ref_tok = _bf16_token_topk(
                q_tok, k_tok, hw_tok, row_lens, 512, B, S, G, head_scale=0.05
            )
            try:
                idx_mod._INDEXER_LOGITS_MAX_ELEMS = 8 * G
                got_tok = _bf16_token_topk(
                    q_tok, k_tok, hw_tok, row_lens, 512, B, S, G, head_scale=0.05
                )
            finally:
                idx_mod._INDEXER_LOGITS_MAX_ELEMS = orig_lim
        self.assertIsNotNone(ref_tok)
        self.assertIsNotNone(got_tok)
        self.assertTrue(torch.equal(got_tok, ref_tok))

    def test_ozaki_4slot_qrope_mqa_and_prune_expand_phys_parity_and_cuda_graph(self):
        """Parity + CUDA Graph capture/replay for 4-slot Ozaki pooler
        (seq=3/64/128, SINGLE_PAGE/TWO_PAGE/general + contiguous),
        batched_bf16_mqa_logits with fused trailing-64 Q-RoPE & BN=64/128,
        non-monotonic row_lens, fast_topk_v2_variable (row_starts=None),
        and 3-in-1 prune_expand_group_recall_to_topk (logical & physical)."""
        from types import SimpleNamespace

        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.flash_mla_decode import (
            _translate_topk_to_phys_slots,
        )
        from rtp_llm.models_py.modules.hy4flash.indexer import (
            Hy4CompressedIndexer,
            _fast_topk_raw,
        )
        from rtp_llm.models_py.modules.hy4flash.indexer_pool_kernels import (
            pool_groups_fused_bf16,
        )
        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            batched_bf16_mqa_logits,
            expand_group_recall_to_token_topk,
            fast_topk_prune_one_triton,
            paged_bf16_mqa_logits,
            prune_expand_group_recall_to_topk,
        )
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        torch.manual_seed(123)
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=64,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
        )
        lw = {
            W.hy4_indexer_wq: (torch.randn(16 * 128, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_token_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_kv_proj: torch.randn(
                128, 128, device=device, dtype=torch.float32
            )
            * 0.08,
            W.hy4_indexer_kgate: torch.randn(
                128, 128, device=device, dtype=torch.float32
            )
            * 0.08,
            W.hy4_indexer_key_norm: torch.ones(128, device=device, dtype=torch.float32),
            W.hy4_indexer_ape: torch.randn(4, 128, device=device, dtype=torch.float32)
            * 0.1,
        }
        rope = Hy4Rope(args)
        idx = Hy4CompressedIndexer(args, lw, rope)
        wv_hi, wv_lo, wg_hi, wg_lo = idx._ozaki_weights

        # 1) Non-monotonic row_lens parity for S=3 and S=6 K-reuse in paged & batched MQA
        for seq in (64, 128):
            B, S, H, K = 2, 6, 16, 384
            n_pages = K // seq
            n_blocks = B * n_pages + 3
            row_stride = seq * 128
            pool_flat = (torch.randn(n_blocks * row_stride, device=device) * 0.2).to(
                torch.bfloat16
            )
            perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
            table = perm[: B * n_pages].view(B, n_pages).contiguous()
            k_dense = self._dense_k_from_paged(
                pool_flat, table, B, K, seq, row_stride, device
            )
            q = (torch.randn(B, S, H, 128, device=device) * 0.2).to(torch.bfloat16)
            w = (torch.randn(B, S, H, device=device) * 0.1).to(torch.float32)
            # Deliberately non-monotonic row_lens (e.g., tree-verify / custom q_pos)
            rl = torch.tensor(
                [[310, 64, 384, 17, 250, 128], [200, 384, 0, 95, 350, 5]],
                device=device,
                dtype=torch.int32,
            )
            with torch.inference_mode():
                gp = paged_bf16_mqa_logits(
                    q, pool_flat, table, w, rl, K, seq, row_stride, n_blocks
                )
                gb = batched_bf16_mqa_logits(q, k_dense, w, rl)
                scores = torch.relu(
                    torch.matmul(
                        q.float(), k_dense.float().unsqueeze(1).transpose(-1, -2)
                    )
                )
                ref = (
                    torch.matmul(w.unsqueeze(-2), scores).squeeze(-2).reshape(B * S, K)
                )
                col = torch.arange(K, device=device)
                ref = ref.masked_fill(col[None, :] >= rl.reshape(-1, 1), float("-inf"))
            for label, got in (("paged", gp), ("batched", gb)):
                self.assertIsNotNone(got)
                self.assertTrue(torch.equal(torch.isinf(got), torch.isinf(ref)), label)
                fin = torch.isfinite(ref)
                self.assertLess((got[fin] - ref[fin]).abs().max().item(), 2e-3, label)

        # 2) 4-slot pool_groups_fused_bf16 (seq=3/64/128, SINGLE_PAGE/TWO_PAGE/
        #    general & contiguous) + batched_bf16_mqa_logits(q_cos, q_sin) parity
        head_scale = 16**-0.5 * 128**-0.5
        for seq in (3, 64, 128):
            for S in (1, 2, 6):
                B, K = 3, 2560
                n_groups = K // 4
                n_pages = (K + seq - 1) // seq
                n_blocks = B * n_pages + 5
                row_stride = seq * 128
                pool_flat = (
                    torch.randn(n_blocks * row_stride, device=device) * 0.25
                ).to(torch.bfloat16)
                perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
                table = perm[: B * n_pages].view(B, n_pages).contiguous()
                toks = self._dense_k_from_paged(
                    pool_flat, table, B, K, seq, row_stride, device
                )
                q = (torch.randn(B, S, 16, 128, device=device) * 0.2).to(torch.bfloat16)
                w = (torch.randn(B, S, 16, device=device) * 0.1).to(torch.bfloat16)
                kv_lens = torch.tensor(
                    [160, 2050, 2560], device=device, dtype=torch.long
                )
                q_slots = kv_lens[:, None] - S + torch.arange(S, device=device)
                own_lens = q_slots // 4
                gpos = torch.arange(0, K, 4, device=device).unsqueeze(0).expand(B, -1)
                gcos, gsin = rope.cos_sin(
                    gpos, "indexed_attention", allow_broadcast=True
                )
                qpos = q_slots.unsqueeze(0).expand(3, -1, -1).contiguous()
                qcos, qsin = rope.cos_sin(qpos, "indexed_attention")
                with torch.inference_mode():
                    q_roped = idx._partial_rope(q, qcos, qsin, inplace=False)
                    gk_paged = pool_groups_fused_bf16(
                        pool_flat,
                        wv_hi,
                        wv_lo,
                        wg_hi,
                        wg_lo,
                        idx.ape,
                        idx.key_norm,
                        idx.eps,
                        B=B,
                        n_groups=n_groups,
                        table=table,
                        seq=seq,
                        row_stride=row_stride,
                        n_blocks=n_blocks,
                        g_cos=gcos,
                        g_sin=gsin,
                    )
                    gk_contig = pool_groups_fused_bf16(
                        toks,
                        wv_hi,
                        wv_lo,
                        wg_hi,
                        wg_lo,
                        idx.ape,
                        idx.key_norm,
                        idx.eps,
                        B=B,
                        n_groups=n_groups,
                        k_stride=K,
                        g_cos=gcos,
                        g_sin=gsin,
                    )
                    self.assertTrue(torch.equal(gk_paged, gk_contig))
                    if seq == 64 and S == 6:
                        # Exercise TWO_PAGE branch (bg=32 -> 128 tok across 2x 64-tok pages)
                        gk_two = pool_groups_fused_bf16(
                            pool_flat,
                            wv_hi,
                            wv_lo,
                            wg_hi,
                            wg_lo,
                            idx.ape,
                            idx.key_norm,
                            idx.eps,
                            B=B,
                            n_groups=n_groups,
                            table=table,
                            seq=seq,
                            row_stride=row_stride,
                            n_blocks=n_blocks,
                            g_cos=gcos,
                            g_sin=gsin,
                            bg=32,
                            num_warps=8,
                        )
                        self.assertLess(
                            (gk_two.float() - gk_paged.float()).abs().max().item(), 2e-2
                        )
                    ref_logits_qrope = batched_bf16_mqa_logits(
                        q_roped, gk_paged, w, own_lens, head_scale=head_scale
                    )
                    got_batched_qrope = batched_bf16_mqa_logits(
                        q,
                        gk_paged,
                        w,
                        own_lens,
                        head_scale=head_scale,
                        q_cos=qcos,
                        q_sin=qsin,
                        bn=64,
                    )
                    got_batched_qrope_bn128 = batched_bf16_mqa_logits(
                        q,
                        gk_paged,
                        w,
                        own_lens,
                        head_scale=head_scale,
                        q_cos=qcos,
                        q_sin=qsin,
                        bn=128,
                    )
                for lbl, got in (
                    ("batched_qrope_bn64", got_batched_qrope),
                    ("batched_qrope_bn128", got_batched_qrope_bn128),
                ):
                    self.assertIsNotNone(got)
                    self.assertTrue(
                        torch.equal(torch.isinf(got), torch.isinf(ref_logits_qrope)),
                        f"{lbl} seq={seq} S={S} inf mismatch",
                    )
                    fin = torch.isfinite(ref_logits_qrope)
                    self.assertLess(
                        (got[fin] - ref_logits_qrope[fin]).abs().max().item(),
                        5e-4,
                        f"{lbl} seq={seq} S={S}",
                    )

        # 3) prune_expand_group_recall_to_topk (logical & physical) bit-exact vs 3-kernel chain
        B, S, K, seq = 3, 6, 3072, 128
        n_groups = K // 4
        n_pages = K // seq
        n_blocks = B * n_pages + 6
        stride_slots = seq
        kv_table = (
            torch.randperm(n_blocks, device=device, dtype=torch.int32)[: B * n_pages]
            .view(B, n_pages)
            .contiguous()
        )
        kv_lens = torch.tensor([140, 2050, 3071], device=device, dtype=torch.long)
        q_slots = kv_lens[:, None] - S + torch.arange(S, device=device)
        own_lens = q_slots // 4
        logits = torch.randn(B * S, n_groups, device=device, dtype=torch.float32)
        col_g = torch.arange(n_groups, device=device)
        logits = logits.masked_fill(
            col_g[None, :] >= own_lens.reshape(-1, 1), float("-inf")
        )
        with torch.inference_mode():
            topk_ids = _fast_topk_raw(logits, 512, n_groups, row_lens=own_lens)
            self.assertIsNotNone(topk_ids)
            ref_rec = fast_topk_prune_one_triton(
                logits, topk_ids, append_val=own_lens.reshape(-1)
            ).view(B, S, 512)
            ref_log_idx, ref_log_len = expand_group_recall_to_token_topk(
                ref_rec, kv_lens, K, 4, 2048
            )
            ref_phys_idx, ref_phys_len = _translate_topk_to_phys_slots(
                ref_log_idx,
                kv_lens,
                kv_table,
                seq,
                stride_slots,
                n_blocks,
                K,
                topk_length_in=ref_log_len,
            )
            got_log_idx, got_log_len = prune_expand_group_recall_to_topk(
                logits, topk_ids, kv_lens, B, S, K, 4, 2048
            )
            got_phys_idx, got_phys_len = prune_expand_group_recall_to_topk(
                logits,
                topk_ids,
                kv_lens,
                B,
                S,
                K,
                4,
                2048,
                table=kv_table,
                seq=seq,
                stride_slots=stride_slots,
                n_blocks=n_blocks,
            )
        self.assertTrue(torch.equal(got_log_idx, ref_log_idx))
        self.assertTrue(torch.equal(got_log_len, ref_log_len))
        self.assertTrue(torch.equal(got_phys_idx, ref_phys_idx))
        self.assertTrue(torch.equal(got_phys_len, ref_phys_len))

        # 4) End-to-end Hy4CompressedIndexer.topk_phys_indices CUDA Graph capture/replay
        B_g, S_g, K_g, seq_g = 2, 6, 2560, 128
        n_pages_g = K_g // seq_g
        n_blocks_g = B_g * n_pages_g + 4
        idx_pool_flat = (
            torch.randn(n_blocks_g * seq_g * 128, device=device) * 0.25
        ).to(torch.bfloat16)
        idx_tbl = torch.arange(B_g * n_pages_g, device=device, dtype=torch.int32).view(
            B_g, n_pages_g
        )
        idx_pool = SimpleNamespace(
            flat=idx_pool_flat,
            table=idx_tbl,
            seq=seq_g,
            row=seq_g * 128,
            n_blocks=n_blocks_g,
        )
        kv_tbl_g = (
            torch.randperm(n_blocks_g, device=device, dtype=torch.int32)[
                : B_g * n_pages_g
            ]
            .view(B_g, n_pages_g)
            .contiguous()
        )
        hidden_g = (torch.randn(B_g, S_g, 256, device=device) * 0.2).to(torch.bfloat16)
        q_resid_g = (torch.randn(B_g, S_g, 128, device=device) * 0.2).to(torch.bfloat16)
        kv_lens_g = torch.tensor([2100, 2500], device=device, dtype=torch.long)
        pos_g = (
            (kv_lens_g[:, None] - S_g + torch.arange(S_g, device=device))
            .unsqueeze(0)
            .expand(3, -1, -1)
            .contiguous()
        )
        idx_pos_g = torch.arange(K_g, device=device).unsqueeze(0).expand(B_g, -1)
        out_p_buf = torch.empty((B_g * S_g, 1, 2048), dtype=torch.int32, device=device)
        out_l_buf = torch.empty((B_g * S_g,), dtype=torch.int32, device=device)
        with torch.inference_mode():
            w_res = idx.topk_phys_indices(
                hidden_g,
                q_resid_g,
                None,
                pos_g,
                idx_pos_g,
                kv_lens_g,
                kv_limit=K_g,
                kv_phys_meta=(kv_tbl_g, seq_g, seq_g, n_blocks_g),
                allow_dense_shortcut=True,
                indexer_pool=idx_pool,
                k_max=K_g,
                sequential_group_positions=True,
            )
            self.assertIsNotNone(w_res)
            self.assertTrue(w_res[2])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                c_p, c_l, c_is_p = idx.topk_phys_indices(
                    hidden_g,
                    q_resid_g,
                    None,
                    pos_g,
                    idx_pos_g,
                    kv_lens_g,
                    kv_limit=K_g,
                    kv_phys_meta=(kv_tbl_g, seq_g, seq_g, n_blocks_g),
                    allow_dense_shortcut=True,
                    indexer_pool=idx_pool,
                    k_max=K_g,
                    sequential_group_positions=True,
                )
                out_p_buf.copy_(c_p)
                out_l_buf.copy_(c_l)
            self.assertTrue(c_is_p)
            # Mutate live inputs & replay (including one request crossing into short_q)
            hidden_g.normal_(0, 0.2)
            q_resid_g.normal_(0, 0.2)
            idx_pool_flat.normal_(0, 0.25)
            kv_lens_g.copy_(torch.tensor([300, 2400], device=device, dtype=torch.long))
            g.replay()
            torch.cuda.synchronize()
            e_p, e_l, e_is_p = idx.topk_phys_indices(
                hidden_g,
                q_resid_g,
                None,
                pos_g,
                idx_pos_g,
                kv_lens_g,
                kv_limit=K_g,
                kv_phys_meta=(kv_tbl_g, seq_g, seq_g, n_blocks_g),
                allow_dense_shortcut=True,
                indexer_pool=idx_pool,
                k_max=K_g,
                sequential_group_positions=True,
            )
            self.assertTrue(e_is_p)
        self.assertTrue(torch.equal(out_p_buf, e_p))
        self.assertTrue(torch.equal(out_l_buf, e_l))

    def test_r3_trans_split_fp16_and_mqa_m64_parity_and_cuda_graph(self):
        """R3A parity & CUDA Graph capture/replay for:
        1. Transposed W @ X^T + 2-level pure-register tl.split group pooler
           (both dynamically scaled FP16 2-GEMM across 4 weight scales +
           clamped large inputs AND exact 2xBF16 4-GEMM across SEQ=3/32/64/128,
           PAGED=True/False, HAS_ROPE=True/False);
        2. Native M=64/128 single-dot batched_bf16_mqa_logits (H=16, S>=2,
           both monotonic and non-monotonic row_lens, ROTATE_Q=True/False).
        """
        from types import SimpleNamespace

        from rtp_llm.models_py.modules.hy4flash.indexer_pool_kernels import (
            pool_groups_fused_bf16,
        )
        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            batched_bf16_mqa_logits,
        )

        device = torch.device("cuda")
        torch.manual_seed(2026)
        args, rope, _, _ = self._make_idx_setup(
            device, heads=32, swa_heads=32, build_mod=False
        )
        eps = args.norm_eps

        # 1) Pooler parity across 4 weight scales, 4 page sizes, paged & contiguous
        for wscale in (1e-4, 0.05, 0.5, 20.0):
            _, _, _, idx = self._make_idx_setup(
                device,
                heads=32,
                swa_heads=32,
                w_proj_scale=wscale,
                key_norm_rand=True,
                ape_scale=0.3,
            )
            self.assertIsNotNone(idx._fp16_pool_weights)
            wv_hi, wv_lo, wg_hi, wg_lo = idx._ozaki_weights
            B, K = 2, 512
            ng = K // 4
            raw_tok = torch.randn(B, K, 128, device=device)
            toks = (
                raw_tok * torch.rsqrt(raw_tok.pow(2).mean(-1, keepdim=True) + eps)
            ).to(torch.bfloat16)
            gpos = torch.arange(0, K, 4, device=device).unsqueeze(0).expand(B, -1)
            gcos, gsin = rope.cos_sin(gpos, "indexed_attention", allow_broadcast=True)

            with torch.inference_mode():
                grp = toks.reshape(B, ng, 4, 128).float()
                val = torch.nn.functional.linear(grp, idx.key_value_w)
                gat = torch.nn.functional.linear(grp, idx.key_gate_w) + idx.ape
                pooled = (val * gat.softmax(dim=2)).sum(dim=2)
                pooled = (
                    pooled
                    * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + eps)
                    * idx.key_norm
                ).to(torch.bfloat16)
                ref_roped = idx._partial_rope(pooled.unsqueeze(2), gcos, gsin).squeeze(
                    2
                )

                got_fp16_contig, was_r = idx._pool_groups_maybe_rope(
                    toks, g_cos=gcos, g_sin=gsin
                )
                self.assertTrue(was_r)
                got_2bf_contig = pool_groups_fused_bf16(
                    toks,
                    wv_hi,
                    wv_lo,
                    wg_hi,
                    wg_lo,
                    idx.ape,
                    idx.key_norm,
                    eps,
                    B=B,
                    n_groups=ng,
                    k_stride=K,
                    g_cos=gcos,
                    g_sin=gsin,
                    fp16_weights=None,
                )
                for lbl, got in (
                    ("fp16_contig", got_fp16_contig),
                    ("2bf_contig", got_2bf_contig),
                ):
                    cs = torch.nn.functional.cosine_similarity(
                        got.float().flatten(), ref_roped.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cs, 0.99998, f"{lbl} wscale={wscale} cos={cs}")

                if wscale == 0.05:
                    for seq in (3, 32, 64, 128):
                        n_pages = (K + seq - 1) // seq
                        n_blocks = B * n_pages + 4
                        row = seq * 128
                        pool = torch.zeros(
                            (n_blocks, seq, 128), dtype=torch.bfloat16, device=device
                        )
                        perm = torch.randperm(
                            n_blocks, dtype=torch.int32, device=device
                        )
                        tbl = perm[: B * n_pages].view(B, n_pages).contiguous()
                        for bi in range(B):
                            for pi in range(n_pages):
                                s0 = pi * seq
                                s1 = min(K, s0 + seq)
                                pool[int(tbl[bi, pi].item()), : s1 - s0] = toks[
                                    bi, s0:s1
                                ]
                        pool_meta = SimpleNamespace(
                            flat=pool.reshape(-1),
                            table=tbl,
                            seq=seq,
                            row=row,
                            n_blocks=n_blocks,
                        )
                        got_p_r, wr = idx._pool_groups_maybe_rope(
                            None,
                            paged_pool=pool_meta,
                            B=B,
                            k_max=K,
                            g_cos=gcos,
                            g_sin=gsin,
                        )
                        self.assertTrue(wr)
                        torch.testing.assert_close(
                            got_p_r, got_fp16_contig, rtol=0, atol=0
                        )
                        got_p_nr, wnr = idx._pool_groups_maybe_rope(
                            None, paged_pool=pool_meta, B=B, k_max=K
                        )
                        self.assertFalse(wnr)
                        cs_nr = torch.nn.functional.cosine_similarity(
                            got_p_nr.float().flatten(),
                            pooled.float().flatten(),
                            dim=0,
                        ).item()
                        self.assertGreater(
                            cs_nr, 0.99998, f"seq={seq} no-rope cos={cs_nr}"
                        )

                    # Guard extreme >65504 BF16 input magnitude (must clamp cleanly, no NaN/Inf)
                    huge = toks.clone()
                    huge[0, 0, 0] = torch.tensor(
                        1e5, dtype=torch.bfloat16, device=device
                    )
                    huge_out, _ = idx._pool_groups_maybe_rope(
                        huge, g_cos=gcos, g_sin=gsin
                    )
                    self.assertTrue(torch.isfinite(huge_out).all())

        # 2) MQA M=64/128 kernel parity (H=16, S=6/11, monotonic & non-monotonic,
        #    ROTATE_Q=True/False) + CUDA Graph capture/replay
        for B_m, S_m, K_m, rot in (
            (1, 6, 512, True),
            (4, 6, 512, True),
            (2, 11, 300, False),
            (2, 6, 300, True),
        ):
            q = (torch.randn(B_m, S_m, 16, 128, device=device) * 0.2).to(torch.bfloat16)
            k = (torch.randn(B_m, K_m, 128, device=device) * 0.2).to(torch.bfloat16)
            w = (torch.randn(B_m, S_m, 16, device=device) * 0.1).to(torch.bfloat16)
            # Non-monotonic row_lens across S (exercises CP ZigZag & arbitrary lengths)
            rl = torch.randint(1, K_m + 1, (B_m, S_m), device=device, dtype=torch.int32)
            pos = torch.randint(0, 1024, (B_m, S_m), device=device)
            qc, qs = rope.cos_sin(pos, "indexed_attention")
            with torch.inference_mode():
                got = batched_bf16_mqa_logits(
                    q,
                    k,
                    w,
                    rl,
                    head_scale=16**-0.5 * 128**-0.5,
                    q_cos=qc if rot else None,
                    q_sin=qs if rot else None,
                )
                self.assertIsNotNone(got)
                q_ref = q.clone()
                if rot:
                    q_ref = idx._partial_rope(q_ref, qc, qs)
                dots = torch.relu(
                    torch.matmul(
                        q_ref.float(), k.float().unsqueeze(1).transpose(-1, -2)
                    )
                )
                hw = w.float() * (16**-0.5 * 128**-0.5)
                ref = (
                    torch.matmul(hw.unsqueeze(-2), dots)
                    .squeeze(-2)
                    .reshape(B_m * S_m, K_m)
                )
                cols = torch.arange(K_m, device=device)
                ref = ref.masked_fill(cols[None, :] >= rl.reshape(-1, 1), float("-inf"))
            self.assertTrue(torch.equal(torch.isinf(got), torch.isinf(ref)))
            fin = torch.isfinite(ref)
            if fin.any():
                md = (got[fin] - ref[fin]).abs().max().item()
                self.assertLess(
                    md, 2e-3, f"MQA M64 B={B_m} S={S_m} rot={rot} max_diff={md}"
                )

        # CUDA Graph capture & live mutation replay on MQA M64 + FP16 pooler
        B_g, S_g, K_g = 4, 6, 512
        q_g = (torch.randn(B_g, S_g, 16, 128, device=device) * 0.2).to(torch.bfloat16)
        k_g = (torch.randn(B_g, K_g, 128, device=device) * 0.2).to(torch.bfloat16)
        w_g = (torch.randn(B_g, S_g, 16, device=device) * 0.1).to(torch.bfloat16)
        rl_g = torch.randint(64, K_g + 1, (B_g, S_g), device=device, dtype=torch.int32)
        pos_g = torch.arange(S_g, device=device).unsqueeze(0).expand(B_g, -1)
        qc_g, qs_g = rope.cos_sin(pos_g, "indexed_attention")
        out_g = torch.empty((B_g * S_g, K_g), dtype=torch.float32, device=device)
        with torch.inference_mode():
            batched_bf16_mqa_logits(
                q_g, k_g, w_g, rl_g, head_scale=0.022, q_cos=qc_g, q_sin=qs_g
            )
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                res_g = batched_bf16_mqa_logits(
                    q_g, k_g, w_g, rl_g, head_scale=0.022, q_cos=qc_g, q_sin=qs_g
                )
                out_g.copy_(res_g)
            q_g.normal_(0, 0.2)
            k_g.normal_(0, 0.2)
            rl_g.copy_(
                torch.randint(16, K_g + 1, (B_g, S_g), device=device, dtype=torch.int32)
            )
            cg.replay()
            torch.cuda.synchronize()
            eager_g = batched_bf16_mqa_logits(
                q_g, k_g, w_g, rl_g, head_scale=0.022, q_cos=qc_g, q_sin=qs_g
            )
        torch.testing.assert_close(out_g, eager_g, rtol=0, atol=0)

    def test_batched_mqa_tma_does_not_retain_key_tensors(self):
        """Regression test: TMA descriptor creation must not retain k tensors."""
        import gc
        import weakref

        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            batched_bf16_mqa_logits,
        )

        device = torch.device("cuda")
        B, S, H, K = 4, 6, 16, 2048
        q = (torch.randn(B, S, H, 128, device=device) * 0.2).to(torch.bfloat16)
        w = (torch.randn(B, S, H, device=device) * 0.1).to(torch.bfloat16)
        rl = torch.full((B, S), K, device=device, dtype=torch.int32)
        with torch.inference_mode():
            k_warm = torch.empty(B, K, 128, device=device, dtype=torch.bfloat16)
            k_warm.zero_()
            out_warm = batched_bf16_mqa_logits(q, k_warm, w, rl)
            del k_warm, out_warm
            gc.collect()
            torch.cuda.synchronize()
            alloc_before = torch.cuda.memory_allocated(device)

            refs = []
            for _ in range(12):
                k = torch.empty(B, K, 128, device=device, dtype=torch.bfloat16)
                k.uniform_(-0.2, 0.2)
                refs.append(weakref.ref(k))
                out = batched_bf16_mqa_logits(q, k, w, rl)
                del k, out
            gc.collect()
            torch.cuda.synchronize()
        self.assertTrue(all(r() is None for r in refs))
        self.assertLessEqual(torch.cuda.memory_allocated(device), alloc_before)

    def test_batched_mqa_large_s_and_ragged_prefill(self):
        """Verify S >= 32 QR=4/BN=128 & QR=2/BN=64 MQA batch kernels (contiguous and paged)."""
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            batched_bf16_mqa_logits,
            paged_group_bf16_mqa_logits,
        )
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope

        def _partial_rope_ref(
            xq: torch.Tensor, qc_t: torch.Tensor, qs_t: torch.Tensor
        ) -> torch.Tensor:
            passthrough, rotary = xq.split([xq.shape[-1] - 64, 64], dim=-1)
            rotary, _ = apply_hy4_rope(rotary, rotary, qc_t, qs_t)
            return torch.cat([passthrough, rotary], dim=-1)

        device = torch.device("cuda")
        torch.manual_seed(2027)
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=32,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)

        for B_m, S_m, H_m, K_m, rot, skip_oob in (
            (1, 32, 16, 256, True, True),
            (3, 33, 16, 512, True, False),
            (7, 129, 16, 640, False, True),
        ):
            q = (torch.randn(B_m, S_m, H_m, 128, device=device) * 0.2).to(
                torch.bfloat16
            )
            k = (torch.randn(B_m, K_m, 128, device=device) * 0.2).to(torch.bfloat16)
            w = (torch.randn(B_m, S_m, H_m, device=device) * 0.1).to(torch.bfloat16)
            rl = torch.randint(1, K_m + 1, (B_m, S_m), device=device, dtype=torch.int32)
            pos = torch.randint(0, 1024, (B_m, S_m), device=device)
            qc, qs = rope.cos_sin(pos, "indexed_attention")
            q_ref = _partial_rope_ref(q.clone(), qc, qs) if rot else q
            dots = torch.relu(
                torch.matmul(q_ref.float(), k.float().unsqueeze(1).transpose(-1, -2))
            )
            scale = 16**-0.5 * 128**-0.5
            ref = (
                torch.matmul((w.float() * scale).unsqueeze(-2), dots)
                .squeeze(-2)
                .reshape(B_m * S_m, K_m)
            )
            cols = torch.arange(K_m, device=device)[None, :]
            in_bounds = cols < rl.reshape(-1, 1)
            if not skip_oob:
                ref = ref.masked_fill(~in_bounds, float("-inf"))
            for am in (0, 3):
                with torch.inference_mode():
                    got = batched_bf16_mqa_logits(
                        q,
                        k,
                        w,
                        rl,
                        head_scale=scale,
                        q_cos=qc if rot else None,
                        q_sin=qs if rot else None,
                        skip_oob_fill=skip_oob,
                        algo_mode=am,
                    )
                self.assertIsNotNone(got)
                if not skip_oob:
                    self.assertTrue(torch.equal(torch.isinf(got), torch.isinf(ref)))
                md = (got[in_bounds] - ref[in_bounds]).abs().max().item()
                self.assertLess(
                    md, 2e-3, f"MQA S>=32 contig B={B_m} S={S_m} am={am} max_diff={md}"
                )

        # Paged S >= 32 (seq=256 -> g_per_blk=64 -> n_sub=2 inside BN=128)
        B_p, S_p, seq_p, gpb_p = 3, 65, 256, 64
        K_p = 3 * gpb_p + 17
        n_pages = (K_p + gpb_p - 1) // gpb_p
        n_blocks = B_p * n_pages + 3
        k_seq = (torch.randn(B_p, K_p, 128, device=device) * 0.2).to(torch.bfloat16)
        gk_pool = torch.zeros(
            (n_blocks, gpb_p, 128), dtype=torch.bfloat16, device=device
        )
        perm = torch.randperm(n_blocks, dtype=torch.int32, device=device)
        tbl = perm[: B_p * n_pages].view(B_p, n_pages).contiguous()
        for bi in range(B_p):
            for pi in range(n_pages):
                s0 = pi * gpb_p
                s1 = min(K_p, s0 + gpb_p)
                gk_pool[int(tbl[bi, pi].item()), : s1 - s0].copy_(k_seq[bi, s0:s1])
        q_p = (torch.randn(B_p, S_p, 16, 128, device=device) * 0.2).to(torch.bfloat16)
        w_p = (torch.randn(B_p, S_p, 16, device=device) * 0.1).to(torch.bfloat16)
        rl_p = torch.randint(8, K_p + 1, (B_p, S_p), device=device, dtype=torch.int32)
        pos_p = torch.randint(0, 1024, (B_p, S_p), device=device)
        qc_p, qs_p = rope.cos_sin(pos_p, "indexed_attention")
        q_pref = _partial_rope_ref(q_p.clone(), qc_p, qs_p)
        scale = 16**-0.5 * 128**-0.5
        dots_p = torch.relu(
            torch.matmul(q_pref.float(), k_seq.float().unsqueeze(1).transpose(-1, -2))
        )
        ref_p = (
            torch.matmul((w_p.float() * scale).unsqueeze(-2), dots_p)
            .squeeze(-2)
            .reshape(B_p * S_p, K_p)
        )
        cols_p = torch.arange(K_p, device=device)[None, :]
        ref_p = ref_p.masked_fill(cols_p >= rl_p.reshape(-1, 1), float("-inf"))
        for am in (0, 3):
            with torch.inference_mode():
                got_p = paged_group_bf16_mqa_logits(
                    q_p,
                    gk_pool.view(-1, 128),
                    tbl,
                    w_p,
                    rl_p,
                    seq=seq_p,
                    n_groups=K_p,
                    head_scale=scale,
                    q_cos=qc_p,
                    q_sin=qs_p,
                    skip_oob_fill=False,
                    algo_mode=am,
                )
            self.assertIsNotNone(got_p)
            self.assertTrue(torch.equal(torch.isinf(got_p), torch.isinf(ref_p)))
            fin_p = torch.isfinite(ref_p)
            md_p = (got_p[fin_p] - ref_p[fin_p]).abs().max().item()
            self.assertLess(md_p, 2e-3, f"MQA paged S={S_p} am={am} max_diff={md_p}")

    def test_prune_expand_out_width_padding_arbitrary_shapes(self):
        """Verify out_width > cand pads tail [-1] without altering [:cand] or out_len
        across non-power-of-two/prime (B, S), physical translation, and short_q."""
        from rtp_llm.models_py.modules.hy4flash.indexer_score_kernels import (
            prune_expand_group_recall_to_topk,
        )

        device = torch.device("cuda")
        torch.manual_seed(303)
        k_in, ratio, cand, seq = 512, 4, 2048, 64
        n_groups = 1024
        K = n_groups * ratio
        n_pages_per_req = (K + seq - 1) // seq

        with torch.inference_mode():
            for B, S, kv_list in (
                (1, 1, [500]),  # short_q=True (< cand=2048)
                (3, 1, [3500, 1200, 4096]),  # prime B, ragged short+long
                (3, 6, [4096, 2050, 1500]),  # MTP verify mixed boundary
                (5, 2, [4096, 3001, 2049, 2048, 700]),  # odd B, S=2
            ):
                T = B * S
                logits = torch.randn((T, n_groups), device=device, dtype=torch.float32)
                ids = torch.stack(
                    [
                        torch.randperm(n_groups, device=device, dtype=torch.int32)[
                            :k_in
                        ]
                        for _ in range(T)
                    ],
                    dim=0,
                ).contiguous()
                kv_lens = torch.tensor(kv_list, device=device, dtype=torch.int64)
                n_blocks = B * n_pages_per_req + 5
                perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
                table = (
                    perm[: B * n_pages_per_req].view(B, n_pages_per_req).contiguous()
                )

                for translate_phys in (False, True):
                    kwargs = dict(
                        table=table if translate_phys else None,
                        seq=seq if translate_phys else 0,
                        stride_slots=seq if translate_phys else 0,
                        n_blocks=n_blocks if translate_phys else 0,
                    )
                    ref_idx, ref_len = prune_expand_group_recall_to_topk(
                        logits, ids, kv_lens, B, S, K, ratio, cand, **kwargs
                    )
                    for width in (cand + 64, cand + 128, cand + 256):
                        got_idx, got_len = prune_expand_group_recall_to_topk(
                            logits,
                            ids,
                            kv_lens,
                            B,
                            S,
                            K,
                            ratio,
                            cand,
                            out_width=width,
                            **kwargs,
                        )
                        exp_shape = (T, 1, width) if translate_phys else (B, S, width)
                        self.assertEqual(tuple(got_idx.shape), exp_shape)
                        self.assertTrue(torch.equal(got_len, ref_len))
                        self.assertTrue(torch.equal(got_idx[..., :cand], ref_idx))
                        self.assertTrue((got_idx[..., cand:] == -1).all())

                        # Explicit caller buffer with matching (T, width) vs mismatched shape.
                        out_buf = torch.empty(
                            (T, width), dtype=torch.int32, device=device
                        )
                        got2_idx, got2_len = prune_expand_group_recall_to_topk(
                            logits,
                            ids,
                            kv_lens,
                            B,
                            S,
                            K,
                            ratio,
                            cand,
                            out_idx=out_buf,
                            out_width=width,
                            **kwargs,
                        )
                        self.assertTrue(torch.equal(got2_idx, got_idx))
                        self.assertTrue(torch.equal(got2_len, got_len))
                        bad_buf = torch.empty(
                            (T, cand), dtype=torch.int32, device=device
                        )
                        self.assertIsNone(
                            prune_expand_group_recall_to_topk(
                                logits,
                                ids,
                                kv_lens,
                                B,
                                S,
                                K,
                                ratio,
                                cand,
                                out_idx=bad_buf,
                                out_width=width,
                                **kwargs,
                            )
                        )

    def test_fp8_132b_indexer_pool_and_mxfp8_mqa_parity_and_qr2(self):
        """Verify 132B FP8 indexer_kv -> hy4_indexer_cache_update -> MXFP8 gk_buf ->
        deep_gemm.fp8_fp4_paged_mqa_logits end-to-end top-2048 recall parity, plus
        QR=2 wave-balanced hy4_tma_mqa_logits_cuda parity on SM103."""
        from rtp_llm.models_py.modules.hy4flash import (
            indexer_score_kernels,
            paged_kernels,
        )
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool

        device = torch.device("cuda")
        if not indexer_score_kernels._supports_hy4_score_cuda(device):
            self.skipTest("hy4 CUDA indexer kernels require SM100+")
        if not indexer_score_kernels._supports_mxfp8_paged_mqa(device):
            self.skipTest("DeepGEMM MXFP8 paged MQA unavailable on this device")

        torch.manual_seed(404)
        args, rope, lw, idx_mod = self._make_idx_setup(
            device,
            q_lora_rank=256,
            w_in_dim=256,
            w_proj_scale=0.08,
            w_proj_dtype=torch.bfloat16,
            ape_scale=0.05,
            vocab_size=64,
            sliding_window=512,
            mrope_section=(12, 10, 10),
            indexer_heads=16,
            indexer_head_dim=128,
            idx_group_topk=512,
            indexer_compress_ratio=4,
            index_topk=2048,
        )

        B, K, seq = 2, 4096, 128
        width = K // seq
        n_blocks = B * width + 4
        perm = torch.randperm(n_blocks, dtype=torch.int32, device=device)
        tbl = perm[: B * width].view(B, width).contiguous()

        tk_bf16 = (torch.randn(B, K, 128, device=device) * 0.4).to(torch.bfloat16)
        pool_bf_buf = torch.zeros(
            (n_blocks, seq * 128), dtype=torch.bfloat16, device=device
        )
        pool_f8_buf = torch.zeros(
            (n_blocks, seq * 132), dtype=torch.uint8, device=device
        )
        from types import SimpleNamespace

        lp_bf = _LayerPool(
            "indexer_kv",
            SimpleNamespace(
                layer_id=0,
                seq_size_per_block=seq,
                tag="indexer_kv",
                kv_cache_base=pool_bf_buf,
            ),
            tbl,
            128,
        )
        lp_f8 = _LayerPool(
            "indexer_kv",
            SimpleNamespace(
                layer_id=0,
                seq_size_per_block=seq,
                tag="indexer_kv",
                kv_cache_base=pool_f8_buf,
            ),
            tbl,
            132,
        )

        with torch.inference_mode():
            starts = torch.zeros(B, dtype=torch.long, device=device)
            lp_bf.write(starts, tk_bf16, validate=True)
            lp_f8.write(
                starts, paged_kernels.pack_indexer_kv_fp8(tk_bf16), validate=True
            )

            S = 32
            q_resid = (torch.randn(B, S, 256, device=device) * 0.25).to(torch.bfloat16)
            hidden = (torch.randn(B, S, 256, device=device) * 0.25).to(torch.bfloat16)
            pos_q = (
                torch.arange(K - S, K, device=device)
                .view(1, 1, S)
                .expand(3, B, S)
                .clone()
            )
            pos_k = torch.arange(K, device=device).view(1, 1, K).expand(3, B, K).clone()
            kv_lens = torch.full((B,), K, dtype=torch.long, device=device)

            # Force BF16 path as oracle reference
            with torch.inference_mode():
                idx_mod_bf = Hy4CompressedIndexer(args, lw, rope)
                idx_bf, len_bf = idx_mod_bf.topk_indices(
                    hidden,
                    q_resid,
                    None,
                    pos_q,
                    pos_k,
                    kv_lens,
                    kv_limit=K,
                    indexer_pool=lp_bf,
                    k_max=K,
                )
                idx_f8, len_f8 = idx_mod.topk_indices(
                    hidden,
                    q_resid,
                    None,
                    pos_q,
                    pos_k,
                    kv_lens,
                    kv_limit=K,
                    indexer_pool=lp_f8,
                    k_max=K,
                )
            self.assertTrue(torch.equal(len_bf, len_f8))
            overlaps = []
            for b in range(B):
                for s in range(S):
                    s_ref = set(idx_bf[b, s, : int(len_bf[b, s])].tolist())
                    s_got = set(idx_f8[b, s, : int(len_f8[b, s])].tolist())
                    overlaps.append(len(s_ref & s_got) / max(len(s_ref), 1))
            min_rec = min(overlaps)
            self.assertGreaterEqual(
                min_rec, 0.85, f"FP8+MXFP8 top-2048 min recall={min_rec}"
            )

            # Verify cl=0 & non-multiple-of-32 n_groups edge cases in paged_mxfp8_mqa_logits (SM100+)
            q_c = torch.randn(1, 4, 16, 128, dtype=torch.bfloat16, device=device)
            hw_c = torch.randn(1, 4, 16, dtype=torch.bfloat16, device=device)
            qgi_zero = torch.tensor(
                [[0, 17, 137, 200]], dtype=torch.int32, device=device
            )
            if indexer_score_kernels._supports_mxfp8_paged_mqa(device):
                gk_buf, _, _, _, _ = idx_mod._get_or_alloc_group_cache(
                    lp_f8, is_mxfp8_gk=True
                )
                logits_edge = indexer_score_kernels.paged_mxfp8_mqa_logits(
                    q_c,
                    gk_buf,
                    tbl[:1],
                    hw_c,
                    qgi_zero,
                    seq=seq,
                    n_groups=205,
                    head_scale=1.0,
                    skip_oob_fill=False,
                )
                self.assertIsNotNone(logits_edge)
                self.assertEqual(tuple(logits_edge.shape), (4, 205))
                self.assertTrue(torch.isfinite(logits_edge[1, :17]).all())
            else:
                gk_dummy = torch.zeros(
                    (n_blocks, 32 * 132), dtype=torch.uint8, device=device
                )
                self.assertIsNone(
                    indexer_score_kernels.paged_mxfp8_mqa_logits(
                        q_c,
                        gk_dummy,
                        tbl[:1],
                        hw_c,
                        qgi_zero,
                        seq=seq,
                        n_groups=205,
                        head_scale=1.0,
                        skip_oob_fill=False,
                    )
                )

            # Verify QR=2 occupancy path (algo_mode=2) vs standard path (algo_mode=0) in TMA MQA
            B4, S4, ng4 = 4, 64, 512
            q4 = torch.randn(B4, S4, 16, 128, dtype=torch.bfloat16, device=device)
            hw4 = torch.randn(B4, S4, 16, dtype=torch.bfloat16, device=device)
            gk4 = torch.randn(B4 * ng4, 128, dtype=torch.bfloat16, device=device)
            tbl4 = torch.arange(
                B4 * (ng4 // 32), dtype=torch.int32, device=device
            ).view(B4, ng4 // 32)
            rlen4 = torch.full((B4, S4), ng4, dtype=torch.int32, device=device)
            out_a0 = indexer_score_kernels.paged_group_bf16_mqa_logits(
                q4, gk4, tbl4, hw4, rlen4, seq=128, n_groups=ng4, algo_mode=0
            )
            out_a2 = indexer_score_kernels.paged_group_bf16_mqa_logits(
                q4, gk4, tbl4, hw4, rlen4, seq=128, n_groups=ng4, algo_mode=2
            )
            torch.testing.assert_close(out_a0, out_a2, rtol=1e-4, atol=1e-4)

    def test_paged_mxfp8_mqa_logits_dual_deep_gemm_abi_kwargs(self):
        """Ensure paged_mxfp8_mqa_logits passes indices by keyword for both
        deep-gemm 2.8.2 (8-arg) and 2.8.0 (10-arg with clean_logits/logits_dtype).
        """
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
                def get_paged_mqa_logits_metadata(
                    context_lens, block_kv, num_sms, indices=None
                ):
                    records["meta_indices"] = indices
                    return torch.zeros(
                        (133, 2), dtype=torch.int32, device=context_lens.device
                    )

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
                    return torch.full(
                        (weights.shape[0], max_context_len),
                        1.5,
                        dtype=logits_dtype,
                        device=weights.device,
                    )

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
                    return torch.full(
                        (weights.shape[0], max_context_len),
                        1.5,
                        dtype=torch.bfloat16,
                        device=weights.device,
                    )

            _FakeDG.fp8_fp4_paged_mqa_logits = staticmethod(fp8_fp4_paged_mqa_logits)
            return _FakeDG(), records

        cols = torch.arange(n_groups, device=device, dtype=torch.int32).unsqueeze(0)
        for B, S, row_lens_data in (
            (2, 2, [[30, 55], [40, 20]]),
            (4, 1, [[30], [55], [40], [20]]),
        ):
            q = torch.randn((B, S, 16, 128), dtype=torch.bfloat16, device=device)
            gk_buf = torch.zeros(
                (B * 2 * 32, 132), dtype=torch.uint8, device=device
            ).view(-1, 32 * 132)
            table = torch.arange(B * 2, dtype=torch.int32, device=device).view(B, 2)
            weights = torch.ones((B, S, 16), dtype=torch.bfloat16, device=device)
            row_lens = torch.tensor(row_lens_data, dtype=torch.int32, device=device)
            in_bounds = cols < row_lens.reshape(-1, 1)
            for legacy_10arg in (False, True):
                fake_dg, records = _make_fake_dg(legacy_10arg)
                with (
                    mock.patch.object(
                        indexer_score_kernels,
                        "_get_deep_gemm_mqa",
                        return_value=fake_dg,
                    ),
                    mock.patch.object(
                        indexer_score_kernels,
                        "_supports_mxfp8_paged_mqa",
                        return_value=True,
                    ),
                    torch.inference_mode(),
                ):
                    got = indexer_score_kernels.paged_mxfp8_mqa_logits(
                        q,
                        gk_buf,
                        table,
                        weights,
                        row_lens,
                        seq=128,
                        n_groups=n_groups,
                        head_scale=1.0,
                        skip_oob_fill=False,
                    )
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
                self.assertTrue(
                    torch.equal(records["meta_indices"], records["logits_indices"])
                )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_q_rope_mxfp8_quant_fused_weights_and_step_index_cache_cg(self):
        """Verify fused head-weight scaling in q_rope_mxfp8_quant (2-tuple & 3-tuple),
        Triton multi-chunk MXFP8 index prep, and step_index_cache CG varlen replay."""
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels

        device = torch.device("cuda")
        torch.manual_seed(505)
        args, rope, _, _ = self._make_idx_setup(
            device,
            q_lora_rank=256,
            vocab_size=64,
            sliding_window=512,
            mrope_section=(12, 10, 10),
            indexer_heads=16,
            indexer_head_dim=128,
            idx_group_topk=512,
            indexer_compress_ratio=4,
            index_topk=2048,
            fp8_kv_cache=True,
            build_mod=False,
        )
        B, S = 4, 6
        q_raw = (torch.randn(B, S, 16, 128, device=device) * 0.3).to(torch.bfloat16)
        pos = torch.randint(0, 512, (B, S), device=device)
        cos_b, sin_b = rope.cos_sin(pos, "indexed_attention")
        cos_1, sin_1 = rope.cos_sin(pos[:1], "indexed_attention")
        head_scale = 0.0220970869

        with torch.inference_mode():
            # 1) Backward compat 2-tuple when weights is None
            res2 = indexer_score_kernels.q_rope_mxfp8_quant(q_raw, cos_b, sin_b)
            self.assertIsNotNone(res2)
            self.assertEqual(len(res2), 2)

            # 2) Fused 3-tuple across bf16/fp32, strided views, ROTATE_Q=True/False, C_HAS_B=True/False
            w_parent = torch.randn(B, S * 2, 16, device=device, dtype=torch.bfloat16)
            w_strided = w_parent[:, ::2, :]  # non-contiguous stride
            for rot in (True, False):
                for c_arg in ((cos_b, sin_b), (cos_1, sin_1)):
                    for w_in in (w_strided, w_strided.float()):
                        c_in, s_in = c_arg if rot else (None, None)
                        ref_q, ref_sf = indexer_score_kernels.q_rope_mxfp8_quant(
                            q_raw, c_in, s_in
                        )
                        got_q, got_sf, got_hw = (
                            indexer_score_kernels.q_rope_mxfp8_quant(
                                q_raw, c_in, s_in, weights=w_in, head_scale=head_scale
                            )
                        )
                        ref_hw = (w_in.reshape(B * S, 16).float() * head_scale).to(
                            torch.bfloat16
                        )
                        torch.testing.assert_close(
                            got_q.view(torch.uint8),
                            ref_q.view(torch.uint8),
                            rtol=0,
                            atol=0,
                        )
                        torch.testing.assert_close(got_sf, ref_sf, rtol=0, atol=0)
                        torch.testing.assert_close(got_hw, ref_hw, rtol=0, atol=0)

            # Empty M=0 edge case
            q_emp = torch.empty((0, S, 16, 128), dtype=torch.bfloat16, device=device)
            w_emp = torch.empty((0, S, 16), dtype=torch.bfloat16, device=device)
            self.assertEqual(
                len(indexer_score_kernels.q_rope_mxfp8_quant(q_emp, weights=w_emp)), 3
            )

            # 3) Multi-chunk _hy4_mxfp8_indices_1cta_kernel check for S > 256 (crosses BLOCK_S=256)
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
            req_ids = (
                torch.arange(B_i, dtype=torch.int32, device=device)
                .unsqueeze(1)
                .expand(B_i, S_i)
            )
            b_shifts = dec.sum(dim=1, dtype=torch.int32)
            b_base = torch.cumsum(b_shifts, dim=0, dtype=torch.int32) - b_shifts
            in_req = torch.nn.functional.pad(
                torch.cumsum(dec, dim=1, dtype=torch.int32), (1, 0)
            )
            ind_ref = (
                (req_ids + b_base.unsqueeze(1) + in_req).to(torch.int32).reshape(-1)
            )
            torch.testing.assert_close(ind_triton, ind_ref, rtol=0, atol=0)

            # 4) step_index_cache CG capture & replay in paged_mxfp8_mqa_logits (SM100+)
            if indexer_score_kernels._supports_mxfp8_paged_mqa(device):
                _, _, _, idx_mod = self._make_idx_setup(
                    device,
                    q_lora_rank=256,
                    w_in_dim=256,
                    w_proj_scale=0.05,
                    w_proj_dtype=torch.bfloat16,
                    ape_scale=0.05,
                    vocab_size=64,
                    sliding_window=512,
                    mrope_section=(12, 10, 10),
                    indexer_heads=16,
                    indexer_head_dim=128,
                    idx_group_topk=512,
                    indexer_compress_ratio=4,
                    index_topk=2048,
                    fp8_kv_cache=True,
                )
                idx_mod._refresh_pool_weight_state()
                from types import SimpleNamespace

                from rtp_llm.models_py.modules.hy4flash import paged_kernels

                K, seq = 1024, 128
                ng = K // 4
                width = K // seq
                n_blocks = 2 * B * width + 4
                tk_bf = (torch.randn(n_blocks * seq, 128, device=device) * 0.25).to(
                    torch.bfloat16
                )
                src_f8 = (
                    paged_kernels.pack_indexer_kv_fp8(tk_bf)
                    .view(n_blocks, seq * 132)
                    .contiguous()
                )
                tbl_all = torch.arange(
                    2 * B * width, dtype=torch.int32, device=device
                ).view(2 * B, width)
                tbl_buf = tbl_all[:B].clone()
                rl_buf = torch.tensor(
                    [
                        [100, 101, 102, 103, 104, 105],
                        [240, 241, 60, 61, 62, 63],
                        [ng - 5, ng - 4, ng - 3, ng - 2, ng - 1, ng],
                        [150, 151, 152, 80, 81, 82],
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                pool = SimpleNamespace(
                    flat=src_f8,
                    table=tbl_all,
                    seq=seq,
                    row=seq * 132,
                    n_blocks=n_blocks,
                )
                gk_buf, bt, pn, dl, dm = idx_mod._get_or_alloc_group_cache(
                    pool, is_mxfp8_gk=True
                )
                wvu, wgu, sg, epsv = idx_mod._fp16_pool_weights
                indexer_score_kernels._get_score_cuda_ops().hy4_indexer_cache_update(
                    src_f8,
                    tbl_all,
                    torch.full((2 * B, 1), ng, dtype=torch.int32, device=device),
                    None,
                    gk_buf,
                    bt,
                    pn,
                    dl,
                    dm,
                    wvu,
                    wgu,
                    idx_mod.ape,
                    idx_mod.key_norm,
                    None,
                    rope._inv_for("indexed_attention", device),
                    idx_mod._get_rope_plane_ids(device),
                    float(sg),
                    float(epsv),
                    seq,
                    seq * 132,
                    n_blocks,
                    ng,
                    int(idx_mod._weight_pool_sig),
                    True,
                )
                w_in = torch.randn(B, S, 16, dtype=torch.bfloat16, device=device)
                sc = {}
                _ = indexer_score_kernels.paged_mxfp8_mqa_logits(
                    q_raw,
                    gk_buf,
                    tbl_buf,
                    w_in,
                    rl_buf,
                    seq=seq,
                    n_groups=ng,
                    head_scale=head_scale,
                    q_cos=cos_b,
                    q_sin=sin_b,
                    skip_oob_fill=True,
                    step_index_cache=sc,
                )
                out_l0 = torch.empty((B * S, ng), dtype=torch.float32, device=device)
                out_l1 = torch.empty((B * S, ng), dtype=torch.float32, device=device)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    sc_cg = {}
                    r0 = indexer_score_kernels.paged_mxfp8_mqa_logits(
                        q_raw,
                        gk_buf,
                        tbl_buf,
                        w_in,
                        rl_buf,
                        seq=seq,
                        n_groups=ng,
                        head_scale=head_scale,
                        q_cos=cos_b,
                        q_sin=sin_b,
                        skip_oob_fill=True,
                        step_index_cache=sc_cg,
                    )
                    r1 = indexer_score_kernels.paged_mxfp8_mqa_logits(
                        q_raw,
                        gk_buf,
                        tbl_buf,
                        w_in,
                        rl_buf,
                        seq=seq,
                        n_groups=ng,
                        head_scale=head_scale,
                        q_cos=cos_b,
                        q_sin=sin_b,
                        skip_oob_fill=True,
                        step_index_cache=sc_cg,
                    )
                    out_l0.copy_(r0)
                    out_l1.copy_(r1)
                rl_buf.copy_(
                    torch.tensor(
                        [
                            [200, 201, 50, 51, 52, 53],
                            [10, 11, 12, 13, 14, 15],
                            [120, 121, 122, 123, 32, 33],
                            [250, 251, 252, 253, 254, 255],
                        ],
                        dtype=torch.int32,
                        device=device,
                    )
                )
                tbl_buf.copy_(tbl_all[B : 2 * B])
                cg.replay()
                torch.cuda.synchronize()
                ref = indexer_score_kernels.paged_mxfp8_mqa_logits(
                    q_raw,
                    gk_buf,
                    tbl_buf,
                    w_in,
                    rl_buf,
                    seq=seq,
                    n_groups=ng,
                    head_scale=head_scale,
                    q_cos=cos_b,
                    q_sin=sin_b,
                    skip_oob_fill=True,
                    step_index_cache=None,
                )
                cols_m = torch.arange(ng, dtype=torch.int32, device=device).unsqueeze(0)
                mask_m = cols_m < rl_buf.reshape(-1, 1)
                self.assertTrue(torch.equal(out_l0[mask_m], ref[mask_m]))
                self.assertTrue(torch.equal(out_l1[mask_m], ref[mask_m]))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_compressed_indexer_fp8_small_s_enables_use_phys_and_padding(self):
        """With fp8_kv_cache=True and S <= 16, topk_phys_indices enables direct
        physical-slot translation (use_phys=True) and Split-KV -1 tail padding
        via choose_sparse_padded_topk(..., is_fp8_kv=True), matching
        _translate_topk_to_phys_slots bit-exactly."""
        from types import SimpleNamespace

        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        torch.manual_seed(606)
        base_kw = dict(
            dim=256,
            n_layers=1,
            vocab_size=64,
            heads=32,
            swa_heads=64,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            sliding_window=512,
            mrope_section=(12, 10, 10),
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_group_topk=512,
            indexer_compress_ratio=4,
            index_topk=2048,
        )
        args_fp8 = Hy4Args(**base_kw, fp8_kv_cache=True)
        args_bf16 = Hy4Args(**base_kw, fp8_kv_cache=False)
        rope = Hy4Rope(args_fp8)
        lw = {
            W.hy4_indexer_wq: (torch.randn(16 * 128, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_token_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_kv_proj: (torch.randn(128, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_kgate: (torch.randn(128, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_indexer_key_norm: torch.ones(128, device=device, dtype=torch.float32),
            W.hy4_indexer_ape: (torch.randn(4, 128, device=device) * 0.05).to(
                torch.float32
            ),
        }

        with torch.inference_mode():
            idx_fp8 = Hy4CompressedIndexer(args_fp8, lw, rope)
            idx_bf16 = Hy4CompressedIndexer(args_bf16, lw, rope)
            K, seq = 4096, 128
            width = K // seq
            for B, S in ((2, 6), (4, 6), (2, 32)):
                n_blocks = B * width + 4
                tbl = (
                    torch.randperm(n_blocks, dtype=torch.int32, device=device)[
                        : B * width
                    ]
                    .view(B, width)
                    .contiguous()
                )
                tk_bf = (
                    (torch.randn(n_blocks * seq, 128, device=device) * 0.2)
                    .to(torch.bfloat16)
                    .view(n_blocks, seq * 128)
                )
                lp = _LayerPool(
                    "indexer_kv",
                    SimpleNamespace(
                        layer_id=0,
                        seq_size_per_block=seq,
                        tag="indexer_kv",
                        kv_cache_base=tk_bf,
                    ),
                    tbl,
                    128,
                )
                kv_phys_meta = (tbl, seq, seq, n_blocks)
                kv_lens = torch.full((B,), K, dtype=torch.long, device=device)
                hid = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
                qres = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
                pq = (
                    torch.arange(K - S, K, device=device)
                    .view(1, 1, S)
                    .expand(3, B, S)
                    .clone()
                )
                pk = (
                    torch.arange(K, device=device).view(1, 1, K).expand(3, B, K).clone()
                )
                for is_fp8, mod in ((True, idx_fp8), (False, idx_bf16)):
                    log_idx, log_len = mod.topk_indices(
                        hid,
                        qres,
                        None,
                        pq,
                        pk,
                        kv_lens,
                        kv_limit=K,
                        indexer_pool=lp,
                        k_max=K,
                    )
                    for ap in (False, True):
                        p_idx, p_len, use_phys = mod.topk_phys_indices(
                            hid,
                            qres,
                            None,
                            pq,
                            pk,
                            kv_lens,
                            kv_limit=K,
                            indexer_pool=lp,
                            k_max=K,
                            kv_phys_meta=kv_phys_meta,
                            allow_pad_split_kv=ap,
                        )
                        exp_w = (
                            flash_mla_decode.choose_sparse_padded_topk(
                                B * S, 2048, is_fp8_kv=is_fp8
                            )
                            if ap
                            else 2048
                        )
                        self.assertTrue(use_phys, f"fp8={is_fp8} B={B} S={S} ap={ap}")
                        self.assertEqual(tuple(p_idx.shape), (B * S, 1, exp_w))
                        self.assertEqual(tuple(p_len.shape), (B * S,))
                        if ap:
                            ref_p, ref_l = (
                                flash_mla_decode._translate_topk_to_phys_slots(
                                    log_idx,
                                    kv_lens,
                                    tbl,
                                    seq,
                                    seq,
                                    n_blocks,
                                    K,
                                    topk_length_in=log_len,
                                    is_fp8_kv=is_fp8,
                                )
                            )
                            self.assertTrue(
                                torch.equal(p_idx[..., :2048], ref_p[..., :2048]),
                                f"phys idx[:2048] mismatch fp8={is_fp8} B={B} S={S}",
                            )
                            if exp_w > 2048:
                                self.assertTrue(
                                    (p_idx[..., 2048:] == -1).all(),
                                    f"phys tail not -1 fp8={is_fp8} B={B} S={S}",
                                )
                            if is_fp8:
                                self.assertTrue(
                                    torch.equal(p_idx, ref_p),
                                    f"fp8 full phys idx mismatch B={B} S={S}",
                                )
                            self.assertTrue(
                                torch.equal(p_len, ref_l),
                                f"phys len mismatch fp8={is_fp8} B={B} S={S}",
                            )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_bf16_topk_v3_stride_and_chunked_b_step_index_cache(self):
        """Verify (1) topk_v3 handles BF16 padded-stride scores bit-identically
        to FP32 without aten::to casts, and (2) B-chunked prefill shares
        step_index_cache across layers while S-chunked prefill respects the cap."""
        from types import SimpleNamespace
        from unittest import mock

        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        from rtp_llm.models_py.modules.hy4flash.indexer import _fast_topk_raw
        from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool

        device = torch.device("cuda")
        torch.manual_seed(808)

        # 1. Non-contiguous [rows, 16384] viewed from [rows, 16896] BF16 vs FP32 topk_v3
        rows, n_groups, stride0 = 16, 16384, 16896
        buf_bf16 = torch.randn((rows, stride0), dtype=torch.bfloat16, device=device)
        bf16_view = buf_bf16[:, :n_groups]
        rlens = torch.randint(
            4096, n_groups + 1, (rows,), dtype=torch.int32, device=device
        )
        with torch.inference_mode():
            idx_bf16 = _fast_topk_raw(bf16_view, 2048, n_groups, row_lens=rlens)
            idx_fp32 = _fast_topk_raw(
                bf16_view.float().contiguous(), 2048, n_groups, row_lens=rlens
            )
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

        # Unique-value scores (0 threshold ties) must select the exact same sorted index set
        uniq_vals = torch.linspace(
            -10.0, 10.0, n_groups, dtype=torch.bfloat16, device=device
        )
        uniq_buf = torch.empty((rows, stride0), dtype=torch.bfloat16, device=device)
        for r in range(rows):
            uniq_buf[r, :n_groups] = uniq_vals[torch.randperm(n_groups, device=device)]
        uniq_view = uniq_buf[:, :n_groups]
        with torch.inference_mode():
            uidx_bf16 = _fast_topk_raw(uniq_view, 2048, n_groups, row_lens=rlens)
            uidx_fp32 = _fast_topk_raw(
                uniq_view.float().contiguous(), 2048, n_groups, row_lens=rlens
            )
            uv_bf16 = uniq_view.gather(1, uidx_bf16.long()).float().sort(dim=-1).values
            uv_fp32 = uniq_view.gather(1, uidx_fp32.long()).float().sort(dim=-1).values
        self.assertTrue(torch.equal(uv_bf16, uv_fp32))

        # 2. Chunked-B step_index_cache reuse across 2 indexed calls (when DG MXFP8 active)
        if not indexer_score_kernels._supports_mxfp8_paged_mqa(device):
            return
        dg = indexer_score_kernels._get_deep_gemm_mqa()
        if dg is None:
            return
        args, rope, _, idx_mod = self._make_idx_setup(
            device,
            q_lora_rank=256,
            w_in_dim=256,
            w_proj_scale=0.05,
            w_proj_dtype=torch.bfloat16,
            ape_scale=0.05,
            vocab_size=64,
            sliding_window=512,
            mrope_section=(12, 10, 10),
            indexer_heads=16,
            indexer_head_dim=128,
            idx_group_topk=512,
            indexer_compress_ratio=4,
            index_topk=2048,
        )
        B, S, K, seq = 4, 8, 4096, 128
        width = K // seq
        n_blocks = B * width + 2
        tbl = (
            torch.arange(B * width, dtype=torch.int32, device=device)
            .view(B, width)
            .contiguous()
        )
        pool_buf = torch.zeros((n_blocks, seq * 132), dtype=torch.uint8, device=device)
        lp = _LayerPool(
            "indexer_kv",
            SimpleNamespace(
                layer_id=0,
                seq_size_per_block=seq,
                tag="indexer_kv",
                kv_cache_base=pool_buf,
            ),
            tbl,
            132,
        )
        hid = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
        qres = (torch.randn(B, S, 256, device=device) * 0.2).to(torch.bfloat16)
        pq = torch.arange(K - S, K, device=device).view(1, 1, S).expand(3, B, S).clone()
        pk = torch.arange(K, device=device).view(1, 1, K).expand(3, B, K).clone()
        kv_lens = torch.full((B,), K, dtype=torch.long, device=device)
        step_cache = {}
        from rtp_llm.models_py.modules.hy4flash import indexer as indexer_mod

        meta_calls = [0]
        orig_meta = dg.get_paged_mqa_logits_metadata

        def _count_meta(*a, **kw):
            meta_calls[0] += 1
            return orig_meta(*a, **kw)

        with (
            torch.inference_mode(),
            mock.patch.object(
                indexer_mod, "_INDEXER_LOGITS_MAX_ELEMS", 2 * S * (K // 4)
            ),
            mock.patch.object(
                dg, "get_paged_mqa_logits_metadata", side_effect=_count_meta
            ),
        ):
            r1_idx, r1_len = idx_mod.topk_indices(
                hid,
                qres,
                None,
                pq,
                pk,
                kv_lens,
                kv_limit=K,
                indexer_pool=lp,
                k_max=K,
                step_index_cache=step_cache,
            )
            r2_idx, r2_len = idx_mod.topk_indices(
                hid,
                qres,
                None,
                pq,
                pk,
                kv_lens,
                kv_limit=K,
                indexer_pool=lp,
                k_max=K,
                step_index_cache=step_cache,
            )
            ref_idx, ref_len = idx_mod.topk_indices(
                hid,
                qres,
                None,
                pq,
                pk,
                kv_lens,
                kv_limit=K,
                indexer_pool=lp,
                k_max=K,
                step_index_cache=None,
            )
        # 2 B-chunks for layer 1 populate cache (2 calls), layer 2 hits both (0 new calls).
        self.assertEqual(meta_calls[0], 2 + 2)
        self.assertTrue(torch.equal(r1_idx, ref_idx))
        self.assertTrue(torch.equal(r1_len, ref_len))
        self.assertTrue(torch.equal(r2_idx, ref_idx))
        self.assertTrue(torch.equal(r2_len, ref_len))


class AdversarialIndexerPagedCacheTest(unittest.TestCase):
    """Migrated from test_hy4_w6_opt.py::test_03_adversarial_paged_cache_correctness:
    adversarial paged group-key cache correctness under growing partial tail blocks,
    MTP speculative verify rollback, eviction/reallocation + PD RDMA overwrite,
    prefix cache sharing, position shift, mid-block mutation, CUDA Graph capture +
    live replay, and non-sequential 3-plane M-RoPE phase shifts."""

    @classmethod
    def _make_hy4_args(cls):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args

        return Hy4Args(
            dim=3072,
            n_layers=1,
            vocab_size=32000,
            norm_eps=1e-6,
            heads=32,
            swa_heads=64,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope=128,
            qk_rope=64,
            v_head=128,
            sliding_window=512,
            mrope_section=[16, 8, 8],
            rope_theta_indexed=10000000.0,
            rope_theta_sliding=10000.0,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_group_topk=512,
            indexer_compress_ratio=4,
            index_topk=2048,
            n_routed_experts=8,
            n_activated_experts=2,
            n_shared_experts=1,
            moe_inter_dim=1536,
            routed_expert_hidden=1536,
            route_scale=1.0,
            swiglu_limit=10.0,
            dense_inter_dim=3072,
            hc_mult=4,
            hc_eps=1e-6,
            hc_magnitude=2.0,
            engram_layer_ids=[],
            engram_max_ngram=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=8,
            engram_head_vocab_sizes={},
            engram_pad_id=2,
            engram_lookup_table_size=10,
            engram_fp8_embedding=False,
            engram_seed=0,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
        )

    @classmethod
    def _make_fake_indexer(cls, device: torch.device, seed: int = 123):
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.utils.model_weight import W

        args = cls._make_hy4_args()
        g = torch.Generator(device="cpu").manual_seed(seed)
        lw = {
            W.hy4_indexer_wq: (
                torch.randn(16 * 128, args.q_lora_rank, generator=g) * 0.02
            )
            .to(torch.bfloat16)
            .to(device),
            W.hy4_indexer_head_w: (torch.randn(16, args.dim, generator=g) * 0.02)
            .to(torch.bfloat16)
            .to(device),
            W.hy4_indexer_wk: (torch.randn(128, args.dim, generator=g) * 0.02)
            .to(torch.bfloat16)
            .to(device),
            W.hy4_indexer_token_norm: (torch.randn(128, generator=g) * 0.1 + 1.0)
            .to(torch.bfloat16)
            .to(device),
            W.hy4_indexer_kv_proj: (torch.randn(128, 128, generator=g) * 0.02).to(
                device
            ),
            W.hy4_indexer_kgate: (torch.randn(128, 128, generator=g) * 0.02).to(device),
            W.hy4_indexer_key_norm: (torch.randn(128, generator=g) * 0.1 + 1.0).to(
                device
            ),
            W.hy4_indexer_ape: (torch.randn(4, 128, generator=g) * 0.02).to(device),
        }
        return Hy4CompressedIndexer(args, lw, Hy4Rope(args))

    @staticmethod
    def _make_layer_pool(kv_base: torch.Tensor, table: torch.Tensor, seq: int):
        from types import SimpleNamespace

        from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool

        lc = SimpleNamespace(layer_id=0, kv_cache_base=kv_base, seq_size_per_block=seq)
        return _LayerPool("indexer_kv", lc, table, 128)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    @torch.inference_mode()
    def test_03_adversarial_paged_cache_correctness(self):
        dev = torch.device("cuda:0")
        torch.manual_seed(42)
        idx = self._make_fake_indexer(dev, seed=99)
        seq = 64
        B = 2
        width = 8  # 512 tokens max
        n_blocks = 24
        kv_base = torch.zeros((n_blocks, seq * 128), dtype=torch.bfloat16, device=dev)
        # Allocate disjoint blocks: req0 -> [0..7], req1 -> [8..15], spare pool -> [16..23]
        tbl = torch.stack(
            [
                torch.arange(0, 8, dtype=torch.int32, device=dev),
                torch.arange(8, 16, dtype=torch.int32, device=dev),
            ]
        )

        def fill_block(bid, seed_val):
            g = torch.Generator(device="cpu").manual_seed(seed_val)
            kv_base[bid].copy_(
                (torch.randn(seq * 128, generator=g) * 0.5).to(torch.bfloat16).to(dev)
            )

        for i in range(16):
            fill_block(i, 1000 + i)

        K_m = width * seq
        idx_pos = (
            torch.arange(K_m, dtype=torch.long, device=dev)
            .view(1, 1, K_m)
            .expand(3, B, K_m)
            .contiguous()
        )

        def ref_uncached(h, qr, pos, kv_l):
            fresh = self._make_fake_indexer(dev, seed=99)
            pool = self._make_layer_pool(kv_base, tbl, seq)
            pool_tok = pool.flat.view(n_blocks, seq, 128)[tbl.long()].reshape(
                B, K_m, 128
            )
            return fresh.topk_indices(
                h,
                qr,
                pool_tok,
                pos,
                idx_pos,
                kv_l,
                indexer_pool=None,
                k_max=K_m,
                sequential_group_positions=False,
            )

        h = (torch.randn(B, 1, 3072, device=dev) * 0.2).to(torch.bfloat16)
        qr = (torch.randn(B, 1, 1536, device=dev) * 0.2).to(torch.bfloat16)
        pool = self._make_layer_pool(kv_base, tbl, seq)

        def _assert_topk_match(got_i, exp_i, L, label):
            g_set = set(got_i[:L].tolist())
            e_set = set(exp_i[:L].tolist())
            overlap = len(g_set & e_set) / max(len(e_set), 1)
            self.assertGreaterEqual(overlap, 0.99, f"{label}: overlap={overlap:.4f}")

        # Scenario 1: Initial population + growing tail block across group boundaries (64 -> 65 -> 66 -> 68 -> 69 -> 73 -> 129)
        for kv_val in (64, 65, 66, 68, 69, 73, 129):
            kv_l = torch.tensor([kv_val, kv_val], dtype=torch.long, device=dev)
            ws = kv_l - 1
            for b in range(B):
                slot = int(ws[b].item())
                bid = int(tbl[b, slot // seq].item())
                in_b = slot % seq
                g = torch.Generator(device="cpu").manual_seed(5000 + b * 1000 + slot)
                kv_base[bid, in_b * 128 : (in_b + 1) * 128].copy_(
                    (torch.randn(128, generator=g) * 0.5).to(torch.bfloat16).to(dev)
                )
            pos = torch.full((3, B, 1), kv_val - 1, dtype=torch.long, device=dev)
            got_idx, got_len = idx.topk_indices(
                h,
                qr,
                None,
                pos,
                idx_pos,
                kv_l,
                indexer_pool=pool,
                k_max=K_m,
                sequential_group_positions=True,
                write_starts=ws,
            )
            exp_idx, exp_len = ref_uncached(h, qr, pos, kv_l)
            self.assertTrue(torch.equal(got_len, exp_len))
            for b in range(B):
                L = int(got_len[b, 0].item())
                _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, f"kv_val={kv_val}")

        # Scenario 2: MTP Speculative verify S=6 rollback overwriting tokens 66..71 without advancing group count!
        S_ver = 6
        h_v = (torch.randn(B, S_ver, 3072, device=dev) * 0.2).to(torch.bfloat16)
        qr_v = (torch.randn(B, S_ver, 1536, device=dev) * 0.2).to(torch.bfloat16)
        for step in range(2):
            ws_v = torch.tensor([66, 66], dtype=torch.long, device=dev)
            kv_v = ws_v + S_ver
            for b in range(B):
                for s in range(S_ver):
                    slot = 66 + s
                    bid = int(tbl[b, slot // seq].item())
                    in_b = slot % seq
                    kv_base[bid, in_b * 128 : (in_b + 1) * 128].copy_(
                        torch.randn(128, device=dev).to(torch.bfloat16)
                    )
            pos_v = (
                torch.arange(66, 66 + S_ver, device=dev)
                .view(1, 1, S_ver)
                .expand(3, B, S_ver)
                .contiguous()
            )
            got_idx, got_len = idx.topk_indices(
                h_v,
                qr_v,
                None,
                pos_v,
                idx_pos,
                kv_v,
                indexer_pool=pool,
                k_max=K_m,
                sequential_group_positions=True,
                write_starts=ws_v,
            )
            exp_idx, exp_len = ref_uncached(h_v, qr_v, pos_v, kv_v)
            self.assertTrue(torch.equal(got_len, exp_len))
            for b in range(B):
                for s in range(S_ver):
                    L = int(got_len[b, s].item())
                    _assert_topk_match(
                        got_idx[b, s], exp_idx[b, s], L, f"MTP rollback step={step}"
                    )

        # Scenario 3: Block eviction & reallocation + PD RDMA arrival WITHOUT write_starts!
        fill_block(1, 99999)
        tbl[1, 2] = tbl[0, 0].item()
        fill_block(int(tbl[1, 2].item()), 77777)
        tbl[0, 0] = 18
        fill_block(18, 88888)
        kv_l = torch.tensor([260, 260], dtype=torch.long, device=dev)
        pos = torch.full((3, B, 1), 259, dtype=torch.long, device=dev)
        got_idx, got_len = idx.topk_indices(
            h,
            qr,
            None,
            pos,
            idx_pos,
            kv_l,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=True,
            write_starts=None,
        )
        exp_idx, exp_len = ref_uncached(h, qr, pos, kv_l)
        for b in range(B):
            L = int(got_len[b, 0].item())
            _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, "PD RDMA / eviction")

        # Scenario 4: Same tokens moved to DIFFERENT logical page p (pos change) AND prefix cache sharing!
        tbl[1, 0] = tbl[0, 0].item()
        got_idx, got_len = idx.topk_indices(
            h,
            qr,
            None,
            pos,
            idx_pos,
            kv_l,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=True,
            write_starts=None,
        )
        exp_idx, exp_len = ref_uncached(h, qr, pos, kv_l)
        for b in range(B):
            L = int(got_len[b, 0].item())
            _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, "Prefix share")

        fill_block(19, 55555)
        tbl[0, 1] = 19
        idx.topk_indices(
            h,
            qr,
            None,
            pos,
            idx_pos,
            kv_l,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=True,
            write_starts=None,
        )
        tbl[0, 3] = 19
        tbl[0, 1] = 20
        fill_block(20, 44444)
        got_idx, got_len = idx.topk_indices(
            h,
            qr,
            None,
            pos,
            idx_pos,
            kv_l,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=True,
            write_starts=None,
        )
        exp_idx, exp_len = ref_uncached(h, qr, pos, kv_l)
        for b in range(B):
            L = int(got_len[b, 0].item())
            _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, "Position shift")

        # Scenario 5: Arbitrary single-token direct mutation inside a previously-cached block (no write_starts)
        kv_base[20, 17 * 128 : 18 * 128].copy_(
            torch.randn(128, device=dev).to(torch.bfloat16) * 2.0
        )
        got_idx, got_len = idx.topk_indices(
            h,
            qr,
            None,
            pos,
            idx_pos,
            kv_l,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=True,
            write_starts=None,
        )
        exp_idx, exp_len = ref_uncached(h, qr, pos, kv_l)
        for b in range(B):
            L = int(got_len[b, 0].item())
            _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, "Mid-block mutation")

        # Scenario 6: CUDA Graph capture + live replay with PD RDMA block overwrite & kv_len advance!
        ws_g = torch.tensor([260, 260], dtype=torch.long, device=dev)
        kv_g = torch.tensor([261, 261], dtype=torch.long, device=dev)
        pos_g = torch.full((3, B, 1), 260, dtype=torch.long, device=dev)
        out_holders = []
        rope_cache = {}
        idx.topk_indices(
            h,
            qr,
            None,
            pos_g,
            idx_pos,
            kv_g,
            rope_cache=rope_cache,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=True,
            write_starts=ws_g,
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_holders.append(
                idx.topk_indices(
                    h,
                    qr,
                    None,
                    pos_g,
                    idx_pos,
                    kv_g,
                    rope_cache=rope_cache,
                    indexer_pool=pool,
                    k_max=K_m,
                    sequential_group_positions=True,
                    write_starts=ws_g,
                )
            )
        ws_g.fill_(264)
        kv_g.fill_(265)
        pos_g.fill_(264)
        fill_block(20, 31337)
        g.replay()
        torch.cuda.synchronize()
        got_idx, got_len = out_holders[0]
        exp_idx, exp_len = ref_uncached(h, qr, pos_g, kv_g)
        for b in range(B):
            L = int(got_len[b, 0].item())
            _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, "CUDA Graph replay")

        # Scenario 7: Non-sequential 3-plane M-RoPE phase shift across cached blocks (must invalidate digest & recompute on the fly)
        idx_pos_mrope = idx_pos.clone()
        idx_pos_mrope[1, 0, 64:128] += 13
        idx_pos_mrope[2, 1, 128:192] += 29
        got_idx, got_len = idx.topk_indices(
            h,
            qr,
            None,
            pos_g,
            idx_pos_mrope,
            kv_g,
            indexer_pool=pool,
            k_max=K_m,
            sequential_group_positions=False,
            write_starts=None,
        )
        fresh2 = self._make_fake_indexer(dev, seed=99)
        pool_tok2 = pool.flat.view(n_blocks, seq, 128)[tbl.long()].reshape(B, K_m, 128)
        exp_idx, exp_len = fresh2.topk_indices(
            h,
            qr,
            pool_tok2,
            pos_g,
            idx_pos_mrope,
            kv_g,
            indexer_pool=None,
            k_max=K_m,
            sequential_group_positions=False,
        )
        for b in range(B):
            L = int(got_len[b, 0].item())
            _assert_topk_match(got_idx[b, 0], exp_idx[b, 0], L, "3-plane M-RoPE shift")


@unittest.skipUnless(_CUDA, "CUDA required for fast_topk edge-case tests")
class FastTopkEdgeCaseTest(unittest.TestCase):
    @staticmethod
    def _get_ops():
        try:
            from rtp_llm.ops import rtp_llm_ops

            _ = rtp_llm_ops.fast_topk_v2
            _ = rtp_llm_ops.fast_topk_v2_variable
            _ = rtp_llm_ops.fast_topk_transform_fused
            _ = rtp_llm_ops.fast_topk_transform_ragged_fused
            return rtp_llm_ops
        except (ImportError, AttributeError):
            return None

    def test_fast_topk_zero_batch_no_launch_error(self):
        ops = self._get_ops()
        if ops is None:
            self.skipTest("fast_topk ops not available")

        dev = torch.device("cuda:0")
        score = torch.empty((0, 4096), device=dev, dtype=torch.float32)
        lengths = torch.empty((0,), device=dev, dtype=torch.int32)
        out_2048 = torch.empty((0, 2048), device=dev, dtype=torch.int32)
        cu_seqlens_q = torch.zeros((1,), device=dev, dtype=torch.int32)
        offsets = torch.empty((0,), device=dev, dtype=torch.int32)

        ops.fast_topk_v2(score, out_2048, lengths, None)
        for top_k in (512, 1024, 2048):
            out_k = torch.empty((0, top_k), device=dev, dtype=torch.int32)
            ops.fast_topk_v2_variable(score, out_k, lengths, None, top_k)
        ops.fast_topk_transform_fused(
            score, lengths, out_2048, None, cu_seqlens_q, None
        )
        ops.fast_topk_transform_ragged_fused(score, lengths, out_2048, offsets, None)
        torch.cuda.synchronize(dev)

    def test_fast_topk_tied_bin_overflow_tail_winners(self):
        ops = self._get_ops()
        if ops is None:
            self.skipTest("fast_topk ops not available")

        devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        for dev in devices[:2]:
            # Stage-1 bin [1.0, 1.25) shares top 11 FP32 bits.
            # Case A: >16384 exact 1.0 elements in head, winners in [18000, 20000).
            # Case B: >16384 elements sharing top 20 bits (1.0 vs 1.0+1e-4) -> overflows Stage 1 AND Stage 2 Round 0.
            # Case C: >16384 exact ties across all elements -> lowest indices [0..k-1].
            cases = [
                ("stage1_overflow", 21000, 18000, 1.0, 1.1),
                ("stage1_overflow_mixed", 20000, 19000, 1.0, 1.1),
                ("stage2_round0_overflow", 24000, 20000, 1.0, 1.0 + 1e-4),
                ("all_exact_tie_overflow", 20000, 20000, 1.0, 1.0),
            ]
            for name, L, cutoff, head_val, tail_val in cases:
                row = torch.full((1, L), head_val, device=dev, dtype=torch.float32)
                if cutoff < L:
                    row[0, cutoff:] = tail_val
                lengths = torch.tensor([L], device=dev, dtype=torch.int32)

                for top_k in (512, 1024, 2048):
                    out = torch.empty((1, top_k), device=dev, dtype=torch.int32)
                    if top_k == 2048:
                        ops.fast_topk_v2(row, out, lengths, None)
                    else:
                        ops.fast_topk_v2_variable(row, out, lengths, None, top_k)

                    n_tail = max(0, L - cutoff)
                    if n_tail >= top_k:
                        exp = torch.arange(
                            cutoff, cutoff + top_k, device=dev, dtype=torch.int64
                        )
                    elif n_tail > 0:
                        exp = torch.cat(
                            [
                                torch.arange(
                                    0, top_k - n_tail, device=dev, dtype=torch.int64
                                ),
                                torch.arange(cutoff, L, device=dev, dtype=torch.int64),
                            ]
                        )
                    else:
                        exp = torch.arange(0, top_k, device=dev, dtype=torch.int64)
                    got_sorted = torch.sort(out[0].to(torch.int64)).values
                    self.assertTrue(
                        torch.equal(got_sorted, exp),
                        f"{name} top_k={top_k} on {dev} mismatched: got {got_sorted[:8].tolist()}..{got_sorted[-4:].tolist()}",
                    )


if __name__ == "__main__":
    unittest.main()
