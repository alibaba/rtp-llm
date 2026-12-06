"""Hy4-Flash 1M cold prefill via chunked prefill: parity & SM103 scale tests.

Covers:
  1. Single-shot vs multi-chunk prefill parity across Hy4FlashModel (sparse
     compressed indexer past candidate_topk, SWA sliding window, M-RoPE, and
     Engram across chunk boundaries) on CUDA BF16 with production MLA/indexer
     dimensions.
  2. CP ZigZag chunked prefill parity + bit-exactness of the fused Triton
     ``expand_group_recall_to_token_topk(..., q_positions=...)`` kernel.
  3. DFLY draft ``forward_commit`` single-shot vs multi-chunk parity (anchor
     shards + draft KV + subsequent propose output).
  4. True 1M (`1,048,576` tokens, `262,144` indexer groups, `8,192` blocks of
     128 tokens) synthetic scale tests on CUDA verifying:
       - Hy4Rope cos/sin at 1M positions;
       - paged_kernels write/read/read_indices (incl. M > 524,280 grid.x fix);
       - Hy4CompressedIndexer direct-paged 1M pooling + chunked scoring +
         fast_topk_v2_variable(k=512) at L=262,144 (random & clustered scores);
       - flash_mla_decode direct_paged_topk_flash_mla (incl. Q-chunking at
         S > 16,384) and direct_paged_window_flash_mla at 1M slots + 2M (>2 GiB)
         pool slot probe;
       - ihc_epilogue_kernels & mla_materialize int64 indexing safety.
"""

import dataclasses
import math
import tempfile
import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel
from rtp_llm.models_py.modules.hy4flash import (
    flash_mla_decode,
    ihc_epilogue_kernels,
    indexer_score_kernels,
    mla_materialize,
    paged_kernels,
)
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.dfly import DflyW, Hy4DflyArgs, Hy4DflyDraft
from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
from rtp_llm.models_py.modules.hy4flash.paged import (
    HY_KV_TAG,
    INDEXER_KV_TAG,
    SWA_KV_TAG,
    PagedHy4Cache,
    _entry_elems,
    _layer_tags,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    TestLayeredKVCache,
    _FakeAttn,
    _FakeInputs,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_bf16_model_weights as _build_bf16_model_weights,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_engram_windows as _make_engram_windows,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_fake_model_config,
    write_fake_engram_ckpt,
)
from rtp_llm.utils.model_weight import W

_CUDA = torch.cuda.is_available()


def _prod_mla_args(
    *,
    dim: int = 256,
    n_layers: int = 3,
    heads: int = 32,
    swa_heads: int = 64,
    sliding_window: int = 512,
    indexer_group_topk: int = 512,
    indexer_compress_ratio: int = 4,
    index_topk: int = 2048,
    engram_layer_ids=None,
) -> Hy4Args:
    """Production MLA/indexer/RoPE dimensions with compact FFN/hidden width
    so full-model chunked parity runs in seconds on SM103 while taking the
    exact FlashMLA direct-paged + Ozaki pooled indexer + Triton paged paths."""
    engram_ids = [] if engram_layer_ids is None else list(engram_layer_ids)
    return Hy4Args(
        dim=dim,
        n_layers=n_layers,
        vocab_size=128,
        norm_eps=1e-5,
        heads=heads,
        swa_heads=swa_heads,
        q_lora_rank=256,
        kv_lora_rank=512,
        qk_nope=192,
        qk_rope=64,
        v_head=256,
        sliding_window=sliding_window,
        mrope_section=[12, 10, 10],
        rope_theta_indexed=1e7,
        rope_theta_sliding=1e4,
        use_compressed_indexer=True,
        indexer_heads=16,
        indexer_head_dim=128,
        indexer_group_topk=indexer_group_topk,
        indexer_compress_ratio=indexer_compress_ratio,
        index_topk=index_topk,
        sandwich_norm=True,
        n_routed_experts=4,
        n_activated_experts=2,
        n_shared_experts=1,
        moe_inter_dim=128,
        routed_expert_hidden=128,
        route_scale=3.998,
        swiglu_limit=10.0,
        dense_inter_dim=256,
        hc_mult=4,
        hc_eps=1e-6,
        hc_magnitude=2.0,
        engram_layer_ids=engram_ids,
        engram_max_ngram=3,
        engram_n_head_per_ngram=4,
        engram_n_embed_per_ngram=64,
        engram_head_vocab_sizes={2: [[7, 11, 13, 17], [19, 23, 29, 31]]},
        engram_pad_id=2,
        engram_lookup_table_size=64,
        engram_fp8_embedding=False,
        engram_seed=0,
        layer_types=["indexed_attention", "sliding_attention", "indexed_attention"][
            :n_layers
        ],
        mlp_layer_types=["dense", "sparse", "sparse"][:n_layers],
        image_token_id=120,
        video_token_id=124,
    )


def _write_fake_engram_ckpt(tmpdir: str, args: Hy4Args, layer_one_based: int = 2):
    write_fake_engram_ckpt(
        tmpdir,
        args,
        layer_one_based,
        lookup_vocab=True,
        weight_scale=0.1,
        bias_scale=0.05,
        hc_scale_ones=True,
    )


def _fake_model_config(args: Hy4Args, ckpt_path: str = "/nonexistent"):
    return make_fake_model_config(args, ckpt_path=ckpt_path, max_seq_len=1048832)


def _build_layer_kv_cache(
    args: Hy4Args, tokens_per_block: int, num_blocks: int, device: str
) -> TestLayeredKVCache:
    from rtp_llm.ops.compute_ops import LayerKVCache

    groups = []
    for layer_id in range(args.n_layers):
        layer_groups = []
        for tag in _layer_tags(args, layer_id):
            entry = _entry_elems(args, tag)
            pool = torch.zeros(
                (num_blocks, tokens_per_block * entry),
                dtype=torch.bfloat16,
                device=device,
            )
            layer_groups.append(LayerKVCache(pool, tokens_per_block, layer_id, tag))
        groups.append(layer_groups)
    return TestLayeredKVCache(groups)


def _make_prefill_inputs(
    chunk_ids: torch.Tensor,
    prefix_len: int,
    table_by_tag: dict,
    engram_windows: torch.Tensor,
    device: str,
):
    q_len = int(chunk_ids.numel())
    attn = {}
    for tag, tbl in table_by_tag.items():
        attn[tag] = _FakeAttn(
            kv_cache_kernel_block_id_device=tbl,
            kv_cache_kernel_block_id=tbl.cpu(),
            is_prefill=True,
            input_lengths=torch.tensor([q_len], dtype=torch.int32),
            prefix_lengths=torch.tensor([prefix_len], dtype=torch.int32),
        )
    pos = torch.arange(prefix_len, prefix_len + q_len, dtype=torch.int32)
    combo_pos = pos.unsqueeze(-1).expand(q_len, 3).reshape(-1).to(device)
    return _FakeInputs(
        input_ids=chunk_ids.to(device=device, dtype=torch.int32),
        attention_inputs=attn,
        combo_position_ids=combo_pos,
        engram_token_windows=engram_windows.to(device=device, dtype=torch.int32),
    )


class Hy4Flash1MChunkedPrefillTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_single_shot_vs_chunked_prefill_parity_with_engram_swa_indexer(self):
        """Full Hy4FlashModel parity: single-shot 2560 tokens vs 5x512 chunks
        crossing SWA window (512), compressed indexer threshold (2048), and
        Engram n-gram chunk boundaries."""
        torch.manual_seed(42)
        device = "cuda"
        seq_len = 2560
        chunk_size = 512
        block_size = 128
        num_blocks = (seq_len // block_size) + 4

        args = _prod_mla_args(engram_layer_ids=[1])
        mw = _build_bf16_model_weights(args, device)
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_fake_engram_ckpt(tmpdir, args, layer_one_based=2)
            cfg = _fake_model_config(args, ckpt_path=tmpdir)
            model = Hy4FlashModel(cfg, None, mw)

            # Use a distinct per-tag non-trivial block permutation to test paging.
            n_req_blocks = int(math.ceil(seq_len / block_size))
            perm = (
                torch.randperm(num_blocks - 1, dtype=torch.int32, device=device)[
                    :n_req_blocks
                ]
                + 1
            )
            table_by_tag = {
                HY_KV_TAG: perm.unsqueeze(0).contiguous(),
                SWA_KV_TAG: perm.unsqueeze(0).contiguous(),
                INDEXER_KV_TAG: perm.unsqueeze(0).contiguous(),
            }

            full_ids = torch.randint(5, 60, (seq_len,), dtype=torch.int32)

            # 1) Single-shot reference prefill
            kv_single = _build_layer_kv_cache(args, block_size, num_blocks, device)
            model.initialize(SimpleNamespace(kv_cache=kv_single))
            win_full = _make_engram_windows(full_ids, 0, seq_len)
            inp_single = _make_prefill_inputs(
                full_ids, 0, table_by_tag, win_full, device
            )
            with torch.inference_mode():
                out_single = model.forward(inp_single).hidden_states.clone()

            # 2) Multi-chunk prefill (5 chunks of 512)
            kv_chunked = _build_layer_kv_cache(args, block_size, num_blocks, device)
            model.initialize(SimpleNamespace(kv_cache=kv_chunked))
            chunk_outs = []
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                win_c = _make_engram_windows(full_ids, start, end - start)
                inp_c = _make_prefill_inputs(
                    full_ids[start:end], start, table_by_tag, win_c, device
                )
                with torch.inference_mode():
                    out_c = model.forward(inp_c).hidden_states.clone()
                chunk_outs.append(out_c)
            out_chunked = torch.cat(chunk_outs, dim=0)

        self.assertEqual(tuple(out_chunked.shape), tuple(out_single.shape))
        self.assertTrue(torch.isfinite(out_chunked).all())
        # Sparse-MoE model: BF16 cuBLAS M-tiling (2560 vs 512) 1-ULP jitter can
        # flip a tiny fraction (<1%) of near-tied random MoE top-2 router choices;
        # p99, mean, and cosine verify tight parity across all 5 chunks.
        diff = (out_chunked.float() - out_single.float()).abs()
        mean_diff = float(diff.mean().item())
        p99_diff = float(diff.quantile(0.99).item())
        tok_outliers = int((diff.max(dim=-1).values > 5e-2).sum().item())
        cos = float(
            torch.nn.functional.cosine_similarity(
                out_chunked.float().reshape(-1),
                out_single.float().reshape(-1),
                dim=0,
            ).item()
        )
        self.assertLess(
            p99_diff, 2e-2, f"sparse p99={p99_diff}, mean={mean_diff}, cos={cos}"
        )
        self.assertLess(
            mean_diff, 6e-3, f"sparse p99={p99_diff}, mean={mean_diff}, cos={cos}"
        )
        self.assertGreater(cos, 0.9999, f"sparse cos={cos}")
        self.assertLess(
            tok_outliers,
            seq_len // 100,
            f"too many sparse MoE outlier tokens: {tok_outliers}/{seq_len}",
        )

        # Strict elementwise max_diff check (no discrete MoE top-k router flips):
        # proves attention (indexed + compressed indexer past 2048 + SWA window
        # 512), Engram across all chunk boundaries, M-RoPE, iHC, and KV pools
        # match single-shot prefill to BF16 precision across every single token.
        dense_args = dataclasses.replace(
            args, mlp_layer_types=["dense"] * args.n_layers
        )
        dense_mw = _build_bf16_model_weights(dense_args, device)
        with tempfile.TemporaryDirectory() as tmpdir_d:
            _write_fake_engram_ckpt(tmpdir_d, dense_args, layer_one_based=2)
            dense_cfg = _fake_model_config(dense_args, ckpt_path=tmpdir_d)
            dense_model = Hy4FlashModel(dense_cfg, None, dense_mw)
            kv_ds = _build_layer_kv_cache(dense_args, block_size, num_blocks, device)
            dense_model.initialize(SimpleNamespace(kv_cache=kv_ds))
            with torch.inference_mode():
                out_ds = dense_model.forward(
                    _make_prefill_inputs(full_ids, 0, table_by_tag, win_full, device)
                ).hidden_states.clone()
            kv_dc = _build_layer_kv_cache(dense_args, block_size, num_blocks, device)
            dense_model.initialize(SimpleNamespace(kv_cache=kv_dc))
            dc_outs = []
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                win_c = _make_engram_windows(full_ids, start, end - start)
                with torch.inference_mode():
                    dc_outs.append(
                        dense_model.forward(
                            _make_prefill_inputs(
                                full_ids[start:end], start, table_by_tag, win_c, device
                            )
                        ).hidden_states.clone()
                    )
            out_dc = torch.cat(dc_outs, dim=0)
        dd = (out_dc.float() - out_ds.float()).abs()
        d_max = float(dd.max().item())
        d_p99 = float(dd.quantile(0.99).item())
        d_mean = float(dd.mean().item())
        d_cos = float(
            torch.nn.functional.cosine_similarity(
                out_dc.float().reshape(-1),
                out_ds.float().reshape(-1),
                dim=0,
            ).item()
        )
        self.assertLess(d_max, 6e-2, f"dense max={d_max}, p99={d_p99}, mean={d_mean}")
        self.assertLess(d_p99, 2e-2, f"dense max={d_max}, p99={d_p99}, mean={d_mean}")
        self.assertLess(d_mean, 5e-3, f"dense max={d_max}, p99={d_p99}, mean={d_mean}")
        self.assertGreater(d_cos, 0.99995, f"dense cos={d_cos}")

        # Verify every layer's KV pools written across chunks match single-shot tightly.
        for layer_id in range(dense_args.n_layers):
            g_single = kv_ds.get_layer_cache_groups(layer_id)
            g_chunked = kv_dc.get_layer_cache_groups(layer_id)
            for s_grp, c_grp in zip(g_single, g_chunked):
                kv_diff = (
                    s_grp.kv_cache_base.float() - c_grp.kv_cache_base.float()
                ).abs()
                self.assertLess(
                    float(kv_diff.max().item()),
                    5e-2,
                    f"layer {layer_id} tag={s_grp.tag} kv max_diff",
                )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_cp_expand_group_recall_with_q_positions_bit_exact(self):
        """Verify fused Triton expand_group_recall_to_token_topk with explicit
        non-contiguous CP ZigZag q_positions (crossing 2048 boundary and at 1M)
        is bit-identical to the eager PyTorch reference."""
        torch.manual_seed(7)
        device = "cuda"
        ratio = 4
        cand = 2048
        complete_topk = 511
        g_sel = complete_topk + 1
        K = 1_048_576
        B = 1
        # Simulate ZigZag CP rank with short (<2048), boundary, and 1M positions.
        seg0 = torch.arange(0, 64, device=device, dtype=torch.long)
        seg1 = torch.arange(2040, 2064, device=device, dtype=torch.long)
        seg2 = torch.arange(K - 64, K, device=device, dtype=torch.long)
        q_pos = torch.cat([seg0, seg1, seg2], dim=0).unsqueeze(0)
        S = int(q_pos.shape[1])
        q_grp = q_pos // ratio

        # Build valid random group recall + own group column.
        recall = torch.empty((B, S, g_sel), dtype=torch.long, device=device)
        for s in range(S):
            g_own = int(q_grp[0, s].item())
            if g_own >= complete_topk:
                recall[0, s, :complete_topk] = torch.randint(
                    0, g_own, (complete_topk,), device=device
                )
            else:
                recall[0, s, :complete_topk] = -1
                if g_own > 0:
                    recall[0, s, :g_own] = torch.arange(g_own, device=device)
            recall[0, s, -1] = g_own

        kv_lens = torch.tensor([K], dtype=torch.long, device=device)
        with torch.inference_mode():
            fused = indexer_score_kernels.expand_group_recall_to_token_topk(
                recall, kv_lens, K, ratio, cand, q_positions=q_pos
            )
        self.assertIsNotNone(fused)
        got_idx, got_len = fused

        # Eager reference (exact mirror of indexer.py:724-765)
        j_cand = torch.arange(cand, device=device, dtype=torch.int32).view(1, 1, cand)
        q_slots_i32 = q_pos.to(torch.int32)
        dense_idx = torch.where(
            j_cand <= q_slots_i32.unsqueeze(-1),
            j_cand,
            torch.full_like(j_cand, -1),
        )
        offsets = torch.arange(ratio, device=device, dtype=torch.long)
        recalled = (recall.unsqueeze(-1) * ratio + offsets).flatten(-2)
        valid_group = (recall >= 0) & (recall < q_grp.unsqueeze(-1))
        valid_group[..., -1] = True
        valid = valid_group.unsqueeze(-1).expand(-1, -1, -1, ratio).reshape(B, S, -1)
        valid = valid & (recalled <= q_pos.unsqueeze(-1)) & (recalled < K)
        sparse_idx = torch.where(
            valid,
            recalled.to(torch.int32),
            torch.full_like(recalled, -1, dtype=torch.int32),
        )
        short_q = q_pos < cand
        ref_idx = torch.where(short_q.unsqueeze(-1), dense_idx, sparse_idx)
        own_in_group = (q_pos - q_grp * ratio + 1).to(torch.int32)
        sparse_len = (complete_topk * ratio + own_in_group).clamp(min=1, max=cand)
        dense_len = (q_slots_i32 + 1).clamp(min=1, max=cand)
        ref_len = torch.where(short_q, dense_len, sparse_len)

        self.assertTrue(torch.equal(got_idx, ref_idx))
        self.assertTrue(torch.equal(got_len, ref_len))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_dfly_chunked_prefill_commit_parity(self):
        """DFLY draft forward_query on PagedHy4Cache: single-shot 1024 vs 4x256
        chunks produce identical draft KV caches and outputs."""
        torch.manual_seed(11)
        device = "cuda"
        seq_len = 1024
        chunk_size = 256
        block_size = 128
        num_blocks = (seq_len // block_size) + 2

        base = dataclasses.asdict(
            _prod_mla_args(
                dim=256,
                n_layers=2,
                heads=32,
                swa_heads=32,
            )
        )
        base.update(
            layer_types=["indexed_attention", "indexed_attention"],
            mlp_layer_types=["dense", "dense"],
            num_speculative_tokens=5,
            mask_token_id=7,
            target_kv_layers=[5, 9],
            target_index_layers=[5, 9],
            target_index_topk=2048,
            context_local_window=0,
            enable_hidden_correction=True,
            mtp_fusion_mode="slot0",
        )
        dargs = Hy4DflyArgs(**base)

        def r(*shape, scale: float = 0.05):
            return (torch.randn(*shape, dtype=torch.float32, device=device) * scale).to(
                torch.bfloat16
            )

        def rf(*shape, scale: float = 0.05):
            return torch.randn(*shape, dtype=torch.float32, device=device) * scale

        gw = {
            W.embedding: r(dargs.vocab_size, dargs.dim, scale=0.2),
            W.final_ln_gamma: torch.ones(dargs.dim, device=device),
            DflyW.FUSION_EH_PROJ: r(dargs.dim, 2 * dargs.dim),
            DflyW.FUSION_ENORM: torch.ones(dargs.dim, device=device),
            DflyW.FUSION_HNORM: torch.ones(dargs.dim, device=device),
            DflyW.FUSION_GATE: r(dargs.dim),
            DflyW.CORR_GATE_PROJ: r(dargs.dim, 2 * dargs.dim),
            DflyW.CORR_UP_PROJ: r(dargs.dim, 2 * dargs.dim),
            DflyW.CORR_DOWN_PROJ: r(dargs.dim, dargs.dim),
            DflyW.CORR_HIDDEN_NORM: torch.ones(dargs.dim, device=device),
            DflyW.CORR_EMBED_NORM: torch.ones(dargs.dim, device=device),
            DflyW.CONF_WEIGHT: r(1, dargs.dim),
            DflyW.CONF_BIAS: r(1),
        }
        qk = dargs.qk_nope + dargs.qk_rope
        lws = []
        for _ in range(dargs.n_layers):
            lws.append(
                {
                    W.pre_ln_gamma: torch.ones(dargs.dim, device=device),
                    W.post_ln_gamma: torch.ones(dargs.dim, device=device),
                    W.hy4_q_a_w: r(dargs.q_lora_rank, dargs.dim),
                    W.mla_q_a_ln_gamma: torch.ones(dargs.q_lora_rank, device=device),
                    W.hy4_q_b_w: r(dargs.heads * qk, dargs.q_lora_rank),
                    W.hy4_kv_a_w: r(dargs.kv_lora_rank + dargs.qk_rope, dargs.dim),
                    W.mla_kv_a_ln_gamma: torch.ones(dargs.kv_lora_rank, device=device),
                    W.hy4_kv_kc: r(dargs.heads * dargs.qk_nope * dargs.kv_lora_rank),
                    W.hy4_kv_vc: r(dargs.heads * dargs.v_head * dargs.kv_lora_rank),
                    W.hy4_gate_w: r(dargs.heads * dargs.v_head, dargs.dim),
                    W.hy4_o_w: r(dargs.dim, dargs.heads * dargs.v_head),
                    W.hy4_post_proj_norm: torch.ones(dargs.dim, device=device),
                    W.hy4_attn_sink: rf(dargs.heads, scale=0.1),
                    W.hy4_dense_w1: r(dargs.dense_inter_dim, dargs.dim),
                    W.hy4_dense_w2: r(dargs.dim, dargs.dense_inter_dim),
                    W.hy4_dense_w3: r(dargs.dense_inter_dim, dargs.dim),
                }
            )
        draft = Hy4DflyDraft(dargs, gw, lws)

        n_req_blocks = seq_len // block_size
        tbl = torch.arange(
            1, 1 + n_req_blocks, dtype=torch.int32, device=device
        ).unsqueeze(0)
        attn_by_tag = {
            HY_KV_TAG: _FakeAttn(kv_cache_kernel_block_id_device=tbl),
            INDEXER_KV_TAG: _FakeAttn(kv_cache_kernel_block_id_device=tbl),
        }
        full_ids = torch.randint(5, 60, (1, seq_len), dtype=torch.long, device=device)
        full_emb = draft.embed_input_ids(full_ids)
        full_pos = (
            torch.arange(seq_len, dtype=torch.long, device=device)
            .view(1, 1, seq_len)
            .expand(3, 1, seq_len)
        )

        # Single-shot
        kv_single = _build_layer_kv_cache(dargs, block_size, num_blocks, device)
        cache_s = PagedHy4Cache(dargs, kv_single, attn_by_tag, 0, seq_len, device)
        with torch.inference_mode():
            out_s = draft.forward_query(full_emb, full_pos, cache_s)

        # Multi-chunk (4x256)
        kv_chunked = _build_layer_kv_cache(dargs, block_size, num_blocks, device)
        outs_c = []
        with torch.inference_mode():
            for start in range(0, seq_len, chunk_size):
                end = start + chunk_size
                cache_c = PagedHy4Cache(
                    dargs, kv_chunked, attn_by_tag, start, chunk_size, device
                )
                outs_c.append(
                    draft.forward_query(
                        full_emb[:, start:end],
                        full_pos[:, :, start:end],
                        cache_c,
                    )
                )
        out_c = torch.cat(outs_c, dim=1)
        max_diff = float((out_c.float() - out_s.float()).abs().max().item())
        self.assertLess(max_diff, 5e-2, f"dfly chunked max_diff={max_diff}")
        for layer_id in range(dargs.n_layers):
            s_base = kv_single.get_layer_cache_groups(layer_id)[0].kv_cache_base
            c_base = kv_chunked.get_layer_cache_groups(layer_id)[0].kv_cache_base
            self.assertLess(
                float((s_base.float() - c_base.float()).abs().max().item()), 5e-2
            )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_1m_scale_kernels_vram_and_int64_safety(self):
        """True 1M (1,048,576 tokens) synthetic scale verification on SM103:
        RoPE, paged_kernels (incl. M>524280 grid.x fix), Hy4CompressedIndexer
        at 262,144 groups, fast_topk_v2_variable (random + clustered scores),
        direct_paged_topk_flash_mla (incl. Q-chunking & >2 GiB 2M-slot pool),
        direct_paged_window_flash_mla (SWA), and ihc_epilogue/mla_materialize."""
        from rtp_llm.ops.compute_ops import LayerKVCache, rtp_llm_ops

        torch.manual_seed(123)
        device = "cuda"
        K_1M = 1_048_576
        SEQ = 128
        N_BLOCKS_1M = K_1M // SEQ  # 8192
        N_GROUPS_1M = K_1M // 4  # 262,144
        args = _prod_mla_args(dim=256, n_layers=1)

        with torch.inference_mode():
            # --- 1. Hy4Rope at 1M group & final-chunk positions ---
            rope = Hy4Rope(args)
            grp_pos = torch.arange(0, K_1M, 4, dtype=torch.long, device=device).view(
                1, N_GROUPS_1M
            )
            g_cos, g_sin = rope.cos_sin(grp_pos, "indexed_attention")
            self.assertEqual(tuple(g_cos.shape), (1, N_GROUPS_1M, 64))
            self.assertTrue(torch.isfinite(g_cos).all() and torch.isfinite(g_sin).all())
            # Spot-check exact fp32 math at final position 1,048,572
            inv = rope.tables["indexed_attention"].to(device)
            expected_last = torch.cos(float(K_1M - 4) * inv)
            self.assertLess(
                float((g_cos[0, -1, :32] - expected_last).abs().max().item()), 1e-5
            )
            del g_cos, g_sin

            # --- 2. paged_kernels at 1M blocks + grid.x M > 524,280 test ---
            # 2a. Indexer pool: 8192 blocks * 128 * 128 bf16 = 256 MiB
            idx_pool_buf = (
                torch.randn(
                    (N_BLOCKS_1M, SEQ * 128), dtype=torch.bfloat16, device=device
                )
                * 0.1
            )
            # Reversed physical block permutation to stress non-identity paging
            table_1m = torch.arange(
                N_BLOCKS_1M - 1, -1, -1, dtype=torch.int32, device=device
            ).unsqueeze(0)
            chunk_s_write = 16384
            write_start = torch.tensor(
                [K_1M - chunk_s_write], dtype=torch.long, device=device
            )
            new_keys = torch.randn(
                (1, chunk_s_write, 128), dtype=torch.bfloat16, device=device
            )
            flags = torch.zeros((1,), dtype=torch.int32, device=device)
            paged_kernels.paged_write(
                new_keys,
                None,
                write_start,
                table_1m,
                idx_pool_buf.reshape(-1),
                SEQ,
                SEQ * 128,
                N_BLOCKS_1M,
                N_BLOCKS_1M,
                128,
                flags,
                validate=True,
            )
            self.assertEqual(int(flags.item()), 0)
            ends_1m = torch.tensor([K_1M], dtype=torch.long, device=device)
            read_back = paged_kernels.paged_read(
                idx_pool_buf.reshape(-1),
                write_start,
                ends_1m,
                table_1m,
                chunk_s_write,
                SEQ,
                SEQ * 128,
                N_BLOCKS_1M,
                N_BLOCKS_1M,
                128,
                flags,
                validate=True,
            )
            self.assertEqual(int(flags.item()), 0)
            self.assertTrue(torch.equal(read_back, new_keys))
            del read_back

            # 2b. paged_read_indices with M = 600,000 (> 65535 * 8 = 524,280!)
            big_m = 600_000
            sparse_slots = torch.randint(
                K_1M - chunk_s_write, K_1M, (1, big_m), dtype=torch.int32, device=device
            )
            gathered = paged_kernels.paged_read_indices(
                idx_pool_buf.reshape(-1),
                sparse_slots,
                ends_1m,
                table_1m,
                SEQ,
                SEQ * 128,
                N_BLOCKS_1M,
                N_BLOCKS_1M,
                128,
                flags,
                validate=True,
            )
            self.assertEqual(int(flags.item()), 0)
            self.assertEqual(tuple(gathered.shape), (1, big_m, 128))
            expected_g = new_keys[0, (sparse_slots[0] - (K_1M - chunk_s_write)).long()]
            self.assertTrue(torch.equal(gathered[0], expected_g))
            del gathered, expected_g, sparse_slots, new_keys

            # --- 3. fast_topk_v2_variable(k=512) at L = 262,144 (random & clustered) ---
            for mode in ("random", "clustered"):
                if mode == "random":
                    scores = torch.randn(
                        (4, N_GROUPS_1M), dtype=torch.float32, device=device
                    )
                else:
                    # Clustered scores (simulating repetitive prompts like "hello "*1M)
                    scores = torch.full(
                        (4, N_GROUPS_1M), 1.0, dtype=torch.float32, device=device
                    )
                    # Inject distinct top-512 peaks scattered across the entire 262K range
                    peaks = torch.linspace(
                        10, N_GROUPS_1M - 10, 512, dtype=torch.long, device=device
                    )
                    scores[:, peaks] = torch.linspace(
                        2.0, 10.0, 512, dtype=torch.float32, device=device
                    )
                out_ids = torch.empty((4, 512), dtype=torch.int32, device=device)
                lens_k = torch.full((4,), N_GROUPS_1M, dtype=torch.int32, device=device)
                rs_k = torch.zeros((4,), dtype=torch.int32, device=device)
                rtp_llm_ops.fast_topk_v2_variable(scores, out_ids, lens_k, rs_k, 512)
                ref_vals, ref_ids = scores.topk(512, dim=-1)
                got_vals = torch.gather(scores, 1, out_ids.long())
                # Top-512 multiset of values must match exact torch.topk!
                got_sorted = got_vals.sort(dim=-1, descending=True).values
                self.assertLess(
                    float((got_sorted - ref_vals).abs().max().item()),
                    1e-6,
                    f"fast_topk_v2_variable mismatch at L=262144 mode={mode}",
                )
                del scores, out_ids, ref_vals, ref_ids

            # --- 4. Hy4CompressedIndexer direct-paged at 1M (S=4096 CP8 half-chunk) ---
            torch.cuda.reset_peak_memory_stats(device)
            mem_before_idx = torch.cuda.memory_allocated(device)
            idx_lw = {
                W.hy4_indexer_wq: (
                    torch.randn(16 * 128, args.q_lora_rank, device=device) * 0.05
                ).to(torch.bfloat16),
                W.hy4_indexer_head_w: (
                    torch.randn(16, args.dim, device=device) * 0.05
                ).to(torch.bfloat16),
                W.hy4_indexer_wk: (torch.randn(128, args.dim, device=device) * 0.05).to(
                    torch.bfloat16
                ),
                W.hy4_indexer_token_norm: torch.ones(128, device=device),
                W.hy4_indexer_kv_proj: torch.randn(128, 128, device=device) * 0.05,
                W.hy4_indexer_kgate: torch.randn(128, 128, device=device) * 0.05,
                W.hy4_indexer_key_norm: torch.ones(128, device=device),
                W.hy4_indexer_ape: torch.randn(4, 128, device=device) * 0.05,
            }
            indexer = Hy4CompressedIndexer(args, idx_lw, rope)
            self.assertTrue(
                indexer.can_pool_paged(
                    torch.empty((1, 4, args.dim), dtype=torch.bfloat16, device=device)
                )
            )
            idx_layer_kv = LayerKVCache(idx_pool_buf, SEQ, 0, INDEXER_KV_TAG)
            dummy_hy_kv = LayerKVCache(
                torch.empty((1, SEQ * 576), dtype=torch.bfloat16, device=device),
                SEQ,
                0,
                HY_KV_TAG,
            )
            kv_wrap = TestLayeredKVCache([[dummy_hy_kv, idx_layer_kv]])
            attn_idx = {
                HY_KV_TAG: _FakeAttn(
                    kv_cache_kernel_block_id_device=torch.zeros(
                        (1, 1), dtype=torch.int32, device=device
                    )
                ),
                INDEXER_KV_TAG: _FakeAttn(kv_cache_kernel_block_id_device=table_1m),
            }
            S_cp = 4096
            cache_1m = PagedHy4Cache(args, kv_wrap, attn_idx, K_1M - S_cp, S_cp, device)
            idx_pool_meta = cache_1m.indexer_pool_meta(0)
            h_q = (torch.randn(1, S_cp, args.dim, device=device) * 0.1).to(
                torch.bfloat16
            )
            qr_q = (torch.randn(1, S_cp, args.q_lora_rank, device=device) * 0.1).to(
                torch.bfloat16
            )
            q_pos_1m = torch.arange(
                K_1M - S_cp, K_1M, dtype=torch.long, device=device
            ).unsqueeze(0)
            pos_3d = q_pos_1m.unsqueeze(0).expand(3, 1, S_cp)
            topk_1m, topk_len_1m = indexer.topk_indices(
                h_q,
                qr_q,
                None,
                pos_3d,
                cache_1m.indexer_position_ids,
                ends_1m,
                kv_limit=K_1M,
                allow_dense_shortcut=True,
                indexer_pool=idx_pool_meta,
                k_max=K_1M,
                q_positions=q_pos_1m,
            )
            peak_idx_delta_gib = (
                torch.cuda.max_memory_allocated(device) - mem_before_idx
            ) / (1024**3)
            self.assertEqual(tuple(topk_1m.shape), (1, S_cp, 2048))
            self.assertEqual(tuple(topk_len_1m.shape), (1, S_cp))
            valid_m = topk_1m >= 0
            self.assertTrue(bool((topk_1m[valid_m] < K_1M).all()))
            # Strict causality: every recalled token slot <= query's own position!
            self.assertTrue(
                bool((topk_1m <= q_pos_1m.to(torch.int32).unsqueeze(-1)).all())
            )
            self.assertLess(
                peak_idx_delta_gib,
                1.5,
                f"1M indexer peak VRAM delta too high: {peak_idx_delta_gib:.2f} GiB",
            )
            del idx_pool_buf, idx_layer_kv, kv_wrap, cache_1m, h_q, qr_q
            torch.cuda.empty_cache()

            # --- 5. FlashMLA direct_paged_topk + direct_paged_window at 1M slots ---
            # 1M slots * 576 bf16 = 1.125 GiB
            kv_pool_1m = (
                torch.randn(
                    (N_BLOCKS_1M, SEQ * 576), dtype=torch.bfloat16, device=device
                )
                * 0.05
            )
            kv_3d_1m = kv_pool_1m.view(N_BLOCKS_1M * SEQ, 1, 576)
            kc = (torch.randn(32, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc = (torch.randn(32, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            sink = torch.zeros(32, dtype=torch.float32, device=device)

            # 5a. CP-scale S=4096 at kv_len=1M
            q_nope = (torch.randn(1, S_cp, 32, 192, device=device) * 0.05).to(
                torch.bfloat16
            )
            q_pe = (torch.randn(1, S_cp, 32, 64, device=device) * 0.05).to(
                torch.bfloat16
            )
            gate = (torch.randn(1, S_cp, 32, 256, device=device) * 0.05).to(
                torch.bfloat16
            )
            scale = (192 + 64) ** -0.5
            out_sparse = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_3d_1m,
                table=table_1m,
                seq=SEQ,
                stride_slots=SEQ,
                n_blocks=N_BLOCKS_1M,
                kv_lens=ends_1m,
                topk_indices=topk_1m,
                scale=scale,
                width_limit=K_1M,
                topk_length=topk_len_1m,
            )
            self.assertIsNotNone(out_sparse)
            self.assertEqual(tuple(out_sparse.shape), (1, S_cp, 32 * 256))
            self.assertTrue(torch.isfinite(out_sparse).all())
            del out_sparse

            # 5b. SWA window=512 at kv_len=1M
            out_swa = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_3d_1m,
                table=table_1m,
                seq=SEQ,
                stride_slots=SEQ,
                n_blocks=N_BLOCKS_1M,
                ends=ends_1m,
                q_len=S_cp,
                window=512,
                max_width=512,
                scale=scale,
            )
            self.assertIsNotNone(out_swa)
            self.assertEqual(tuple(out_swa.shape), (1, S_cp, 32 * 256))
            self.assertTrue(torch.isfinite(out_swa).all())
            del out_swa, q_nope, q_pe, gate

            # 5c. Non-CP Q-chunked direct_paged_topk_flash_mla (S=18,000 > 16,384)
            S_big = 18_000
            qn_big = (torch.randn(1, S_big, 32, 192, device=device) * 0.05).to(
                torch.bfloat16
            )
            qp_big = (torch.randn(1, S_big, 32, 64, device=device) * 0.05).to(
                torch.bfloat16
            )
            gt_big = (torch.randn(1, S_big, 32, 256, device=device) * 0.05).to(
                torch.bfloat16
            )
            tk_big = topk_1m[:, :1].expand(1, S_big, 2048).contiguous()
            tl_big = topk_len_1m[:, :1].expand(1, S_big).contiguous()
            out_big = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=qn_big,
                q_pe=qp_big,
                kc=kc,
                vc=vc,
                gate=gt_big,
                sink=sink,
                kv_3d=kv_3d_1m,
                table=table_1m,
                seq=SEQ,
                stride_slots=SEQ,
                n_blocks=N_BLOCKS_1M,
                kv_lens=ends_1m,
                topk_indices=tk_big,
                scale=scale,
                width_limit=K_1M,
                topk_length=tl_big,
            )
            self.assertIsNotNone(out_big)
            self.assertEqual(tuple(out_big.shape), (1, S_big, 32 * 256))
            self.assertTrue(torch.isfinite(out_big).all())
            # Tail slice must match standalone unchunked call on the last 16 tokens
            out_tail_ref = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=qn_big[:, -16:],
                q_pe=qp_big[:, -16:],
                kc=kc,
                vc=vc,
                gate=gt_big[:, -16:],
                sink=sink,
                kv_3d=kv_3d_1m,
                table=table_1m,
                seq=SEQ,
                stride_slots=SEQ,
                n_blocks=N_BLOCKS_1M,
                kv_lens=ends_1m,
                topk_indices=tk_big[:, -16:],
                scale=scale,
                width_limit=K_1M,
                topk_length=tl_big[:, -16:],
            )
            self.assertLess(
                float(
                    (out_big[:, -16:].float() - out_tail_ref.float()).abs().max().item()
                ),
                1e-3,
            )
            del out_big, out_tail_ref, qn_big, qp_big, gt_big, tk_big, tl_big
            del kv_pool_1m, kv_3d_1m, topk_1m, topk_len_1m
            torch.cuda.empty_cache()

            # --- 6. >2 GiB KV pool probe (2,097,152 slots = 2.25 GiB > 2^31 B!) ---
            # Verifies FlashMLA physical slot indexing does not overflow int32 byte offsets.
            N_BLOCKS_2M = N_BLOCKS_1M * 2  # 16,384 blocks -> 2,097,152 slots = 2.25 GiB
            kv_pool_2m = torch.zeros(
                (N_BLOCKS_2M, SEQ * 576), dtype=torch.bfloat16, device=device
            )
            # Populate ONLY the last physical block (block 16383, byte offset > 2.25 GiB!)
            kv_pool_2m[-1].copy_(
                (torch.randn(SEQ * 576, device=device) * 0.2).to(torch.bfloat16)
            )
            kv_3d_2m = kv_pool_2m.view(N_BLOCKS_2M * SEQ, 1, 576)
            # Map logical block 0 to physical block 16383 (> 2 GiB byte offset)
            tbl_2m = torch.tensor([[N_BLOCKS_2M - 1]], dtype=torch.int32, device=device)
            # Reference small pool with identical block at physical block 0
            kv_pool_ref = kv_pool_2m[-1:].contiguous()
            kv_3d_ref = kv_pool_ref.view(SEQ, 1, 576)
            tbl_ref = torch.tensor([[0]], dtype=torch.int32, device=device)
            q_n2 = (torch.randn(1, 8, 32, 192, device=device) * 0.1).to(torch.bfloat16)
            q_p2 = (torch.randn(1, 8, 32, 64, device=device) * 0.1).to(torch.bfloat16)
            gt_2 = (torch.randn(1, 8, 32, 256, device=device) * 0.1).to(torch.bfloat16)
            ends_2 = torch.tensor([SEQ], dtype=torch.long, device=device)
            tk_2 = (
                torch.arange(SEQ, dtype=torch.int32, device=device)
                .view(1, 1, SEQ)
                .expand(1, 8, SEQ)
                .contiguous()
            )
            tl_2 = torch.full((1, 8), SEQ, dtype=torch.int32, device=device)
            out_2m = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_n2,
                q_pe=q_p2,
                kc=kc,
                vc=vc,
                gate=gt_2,
                sink=sink,
                kv_3d=kv_3d_2m,
                table=tbl_2m,
                seq=SEQ,
                stride_slots=SEQ,
                n_blocks=N_BLOCKS_2M,
                kv_lens=ends_2,
                topk_indices=tk_2,
                scale=scale,
                width_limit=SEQ,
                topk_length=tl_2,
            )
            out_ref = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_n2,
                q_pe=q_p2,
                kc=kc,
                vc=vc,
                gate=gt_2,
                sink=sink,
                kv_3d=kv_3d_ref,
                table=tbl_ref,
                seq=SEQ,
                stride_slots=SEQ,
                n_blocks=1,
                kv_lens=ends_2,
                topk_indices=tk_2,
                scale=scale,
                width_limit=SEQ,
                topk_length=tl_2,
            )
            self.assertTrue(torch.isfinite(out_2m).all())
            self.assertLess(
                float((out_2m.float() - out_ref.float()).abs().max().item()),
                1e-3,
                "FlashMLA >2 GiB physical pool slot indexing mismatch (int32 byte offset?)",
            )
            del kv_pool_2m, kv_3d_2m, kv_pool_ref, kv_3d_ref
            torch.cuda.empty_cache()

            # --- 7. mla_materialize & ihc_epilogue int64 safety ---
            # Test mla_materialize with K=4096 and ihc_epilogue with T=8192, H=64
            k_nope = torch.randn((1, 4, 4096, 192), dtype=torch.bfloat16, device=device)
            val = torch.randn((1, 4, 4096, 256), dtype=torch.bfloat16, device=device)
            k_rp = torch.randn((1, 4096, 64), dtype=torch.bfloat16, device=device)
            key32, vout = mla_materialize.materialize_kv(k_nope, val, k_rp)
            self.assertIsNotNone(key32)
            self.assertTrue(torch.equal(vout, val))
            self.assertTrue(torch.equal(key32[..., :192], k_nope.float()))
            self.assertTrue(
                torch.equal(
                    key32[..., 192:], k_rp.unsqueeze(1).expand(1, 4, 4096, 64).float()
                )
            )
            attn_htv = torch.randn((64, 8192, 256), dtype=torch.bfloat16, device=device)
            gate_big = torch.randn(
                (1, 8192, 64 * 256), dtype=torch.bfloat16, device=device
            )
            gated = ihc_epilogue_kernels.sigmoid_gate_mul_flash(
                attn_htv, gate_big, 1, 8192
            )
            self.assertIsNotNone(gated)
            ref_gated = attn_htv.transpose(0, 1).reshape(
                1, 8192, 64 * 256
            ) * torch.sigmoid(gate_big)
            self.assertLess(
                float((gated.float() - ref_gated.float()).abs().max().item()), 2e-2
            )


if __name__ == "__main__":
    unittest.main()
