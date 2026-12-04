"""Unit, parity, CUDA Graph, UVA, /dev/shm, and FP8 indexer tests for LongCat-2.5."""

import base64
import io
import json
import os
import tempfile
import types
import unittest
from typing import Optional
from unittest import mock

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils._python_dispatch import TorchDispatchMode

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.models_py.modules.longcat import (
    build_oe_hash_tables,
    compute_oe_ngram_ids_ragged,
    fused_add_rmsnorm,
    fused_bmm_reshape,
    fused_indexer_q_k_norm_rope,
    fused_indexer_qk_norm_rope_fp8_quant_cache,
    fused_indexer_weights_proj,
    fused_longcat_router,
    fused_mtp_enorm_hnorm_cat,
    fused_oe_17way_mean,
    fused_oe_partial_mean,
    fused_router_linear_fp32,
    fused_rvq_embed_layernorm,
    fused_scmoe_3way_add,
    fused_scmoe_3way_add_rmsnorm,
    fused_zero_expert_residual,
    gather_oe_host_uva,
    resolve_oe_placement,
    resolve_oe_quant_mode,
    use_fp8_indexer,
    write_and_compute_oe_ngram_ids_paged,
)
from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
    _eager_indexer_q_k_norm_rope,
)
from rtp_llm.models_py.modules.longcat._mla_prep_triton import (
    _eager_split_qk_rmsnorm,
    fused_split_qk_rmsnorm,
)
from rtp_llm.models_py.modules.longcat._mtp_eh_norm_triton import (
    _eager_mtp_enorm_hnorm_cat,
)
from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
    _eager_compute_oe_ngram_ids_ragged,
    _eager_fused_oe_17way_mean,
    _eager_fused_oe_partial_mean,
    lookup_quantized_oe,
    quantize_oe_table,
    quantize_oe_table_host,
)
from rtp_llm.models_py.modules.longcat._router_zero_expert_triton import (
    _eager_add_rmsnorm,
    _eager_longcat_router,
    _eager_scmoe_3way_add,
    _eager_zero_expert_residual,
)
from rtp_llm.models_py.modules.longcat._vision_bridge_triton import (
    _eager_rvq_embed_layernorm,
)
from rtp_llm.models_py.modules.longcat.indexer_bf16 import (
    _eager_bf16_paged_score_topk,
    _eager_bf16_ragged_score_topk,
)
from rtp_llm.models_py.modules.longcat.over_embedding import (
    _get_cudart,
    _get_uva_dev_ptr,
    _register_host_table_uva,
    _sweep_orphan_shm_dirs,
    _unregister_uva_addrs,
)
from rtp_llm.multimodal.multimodal_mixins.longcat_vl.longcat_vl_vit import (
    LongcatImageProcessor,
    LongcatVisionEncoder,
    LongcatVLImageEmbedding,
    _triton_varlen_bidirectional_attn,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput, ParallelismConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType


class LongCatTritonKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device is required")
        torch.manual_seed(42)

    def test_router_zero_expert_parity_and_edges(self) -> None:
        for t_tokens in (0, 1, 17, 256, 2300):
            for dtype in (torch.float32, torch.bfloat16):
                for has_bias in (True, False):
                    for zero_type in ("identity", "drop"):
                        for sentinel in (-1, 0):
                            logits = torch.randn(
                                (t_tokens, 896), device="cuda", dtype=dtype
                            )
                            bias = (
                                torch.randn((896,), device="cuda", dtype=torch.float32)
                                * 0.1
                                if has_bias
                                else None
                            )
                            w_tri, id_tri, z_tri = fused_longcat_router(
                                logits,
                                bias,
                                top_k=12,
                                n_routed_experts=768,
                                zero_expert_num=128,
                                routed_scaling_factor=9.0,
                                zero_id_sentinel=sentinel,
                                zero_expert_type=zero_type,
                            )
                            w_ref, id_ref, z_ref = _eager_longcat_router(
                                logits,
                                bias,
                                12,
                                768,
                                128,
                                9.0,
                                sentinel,
                                zero_type,
                            )
                            self.assertEqual(w_tri.dtype, torch.float32)
                            self.assertEqual(id_tri.dtype, torch.int32)
                            self.assertEqual(z_tri.dtype, torch.bfloat16)
                            if t_tokens == 0:
                                self.assertEqual(w_tri.shape, (0, 12))
                                continue
                            scores_f = torch.softmax(logits.float(), dim=-1)
                            choice = (
                                scores_f + bias.float().unsqueeze(0)
                                if bias is not None
                                else scores_f
                            )
                            top_vals = torch.topk(
                                choice, k=13, dim=-1, sorted=True
                            ).values
                            tie_free = (top_vals[:, :12] - top_vals[:, 1:13]).abs().min(
                                dim=-1
                            ).values > 1e-6
                            if tie_free.any():
                                self.assertTrue(
                                    torch.equal(id_tri[tie_free], id_ref[tie_free])
                                )
                                torch.testing.assert_close(
                                    w_tri[tie_free],
                                    w_ref[tie_free],
                                    rtol=1e-4,
                                    atol=1e-4,
                                )
                                torch.testing.assert_close(
                                    z_tri[tie_free].float(),
                                    z_ref[tie_free].float(),
                                    rtol=1e-2,
                                    atol=2e-2,
                                )
                            total_tri = w_tri.sum(dim=-1) + z_tri.float().squeeze(-1)
                            total_ref = w_ref.sum(dim=-1) + z_ref.float().squeeze(-1)
                            torch.testing.assert_close(
                                total_tri, total_ref, rtol=1e-2, atol=5e-2
                            )

    def test_router_routing_flash_cuda_matches_reference(self) -> None:
        try:
            from rtp_llm.ops import rtp_llm_ops

            _ = rtp_llm_ops.longcat_routing_flash
            has_op = True
        except (ImportError, AttributeError):
            has_op = False
        if not has_op:
            self.skipTest("longcat_routing_flash op not available")

        torch.manual_seed(31)
        t_tokens, n_routed, n_zero, top_k = 997, 768, 128, 12
        rsf = 9.0
        num_experts = n_routed + n_zero
        logits = torch.randn(t_tokens, num_experts, device="cuda") * 3.0
        bias = (torch.randn(num_experts, device="cuda") * 0.01).float()

        w_cuda = torch.empty(t_tokens, top_k, device="cuda", dtype=torch.float32)
        ids_cuda = torch.empty(t_tokens, top_k, device="cuda", dtype=torch.int32)
        z_cuda = torch.empty(t_tokens, 1, device="cuda", dtype=torch.bfloat16)
        handled = rtp_llm_ops.longcat_routing_flash(
            logits, bias, ids_cuda, w_cuda, z_cuda, n_routed, rsf
        )
        self.assertTrue(handled)

        w_tri, ids_tri, z_tri = fused_longcat_router(
            logits,
            e_score_correction_bias=bias,
            top_k=top_k,
            n_routed_experts=n_routed,
            zero_expert_num=n_zero,
            routed_scaling_factor=rsf,
        )
        w_ref, ids_ref, z_ref = _eager_longcat_router(
            logits, bias, top_k, n_routed, n_zero, rsf, -1, "identity"
        )
        torch.testing.assert_close(w_cuda.float(), w_ref.float(), rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(ids_cuda.to(torch.int64), ids_ref.to(torch.int64)))
        torch.testing.assert_close(z_cuda.float(), z_ref.float(), rtol=1e-2, atol=2e-2)
        self.assertTrue(torch.equal(ids_tri, ids_cuda))
        torch.testing.assert_close(w_tri, w_cuda, rtol=0, atol=0)

    def test_router_routing_flash_validation_and_fallback(self) -> None:
        try:
            from rtp_llm.ops import rtp_llm_ops

            routing_flash_op = rtp_llm_ops.longcat_routing_flash
        except (ImportError, AttributeError):
            self.skipTest("longcat_routing_flash op not available")

        torch.manual_seed(37)
        t_tokens, n_routed, n_zero, top_k = 17, 768, 128, 12
        rsf = 9.0
        num_experts = n_routed + n_zero
        logits = torch.randn(t_tokens, num_experts, device="cuda", dtype=torch.float32)
        bias = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.01
        w_out = torch.empty(t_tokens, top_k, device="cuda", dtype=torch.float32)
        ids_out = torch.empty(t_tokens, top_k, device="cuda", dtype=torch.int32)
        z_out = torch.empty(t_tokens, 1, device="cuda", dtype=torch.bfloat16)

        # Unaligned float32 input and bias (1-float shift -> not 16B aligned) must fall back cleanly.
        unaligned_logits = torch.cat(
            [torch.zeros(1, device="cuda", dtype=torch.float32), logits.reshape(-1)]
        )[1:].view(t_tokens, num_experts)
        self.assertFalse(
            routing_flash_op(unaligned_logits, bias, ids_out, w_out, z_out, n_routed, rsf)
        )
        unaligned_bias = torch.cat(
            [torch.zeros(1, device="cuda", dtype=torch.float32), bias]
        )[1:]
        self.assertFalse(
            routing_flash_op(logits, unaligned_bias, ids_out, w_out, z_out, n_routed, rsf)
        )

        # Unsupported dtypes / shapes / devices must return False rather than launching UB.
        self.assertFalse(
            routing_flash_op(logits.bfloat16(), bias, ids_out, w_out, z_out, n_routed, rsf)
        )
        self.assertFalse(
            routing_flash_op(logits, bias.bfloat16(), ids_out, w_out, z_out, n_routed, rsf)
        )
        self.assertFalse(
            routing_flash_op(logits, bias[:64], ids_out, w_out, z_out, n_routed, rsf)
        )
        self.assertFalse(
            routing_flash_op(
                logits, bias, ids_out[:, :8], w_out, z_out, n_routed, rsf
            )
        )
        self.assertFalse(
            routing_flash_op(logits, bias, ids_out, w_out, z_out.cpu(), n_routed, rsf)
        )
        if torch.cuda.device_count() > 1:
            self.assertFalse(
                routing_flash_op(
                    logits,
                    bias,
                    ids_out,
                    w_out,
                    z_out.to("cuda:1"),
                    n_routed,
                    rsf,
                )
            )

        # Full router API falls back to Triton cleanly on BF16 and unaligned FP32 inputs.
        for cand_logits, cand_bias in (
            (logits.bfloat16(), bias),
            (unaligned_logits, unaligned_bias),
        ):
            w_tri, ids_tri, z_tri = fused_longcat_router(
                cand_logits,
                e_score_correction_bias=cand_bias,
                top_k=top_k,
                n_routed_experts=n_routed,
                zero_expert_num=n_zero,
                routed_scaling_factor=rsf,
            )
            w_ref, ids_ref, z_ref = _eager_longcat_router(
                cand_logits, cand_bias, top_k, n_routed, n_zero, rsf, -1, "identity"
            )
            torch.testing.assert_close(w_tri.float(), w_ref.float(), rtol=1e-2, atol=2e-3)
            self.assertTrue(torch.equal(ids_tri.to(torch.int64), ids_ref.to(torch.int64)))
            torch.testing.assert_close(z_tri.float(), z_ref.float(), rtol=1e-2, atol=2e-2)

    def test_router_routing_flash_extreme_negative_bias_no_duplicates(self) -> None:
        try:
            from rtp_llm.ops import rtp_llm_ops

            routing_flash_op = rtp_llm_ops.longcat_routing_flash
        except (ImportError, AttributeError):
            self.skipTest("longcat_routing_flash op not available")

        torch.manual_seed(41)
        t_tokens, n_routed, n_zero, top_k = 16, 768, 128, 12
        rsf = 9.0
        num_experts = n_routed + n_zero
        logits = torch.randn(t_tokens, num_experts, device="cuda", dtype=torch.float32)

        # Case 1: Mix of biases well below -100000 and -inf, plus plenty of finite experts.
        bias_mixed = torch.full(
            (num_experts,), -200000.0, device="cuda", dtype=torch.float32
        )
        bias_mixed[:64] = 0.01 * torch.randn(64, device="cuda", dtype=torch.float32)
        bias_mixed[64:128] = float("-inf")

        # Case 2: Fewer finite-normal experts (6) than top_k (12), forcing selection
        # among distinct extreme negative biases well below -100000 and -inf.
        bias_forced = torch.full(
            (num_experts,), float("-inf"), device="cuda", dtype=torch.float32
        )
        bias_forced[:6] = 0.05
        bias_forced[6:24] = torch.linspace(
            -150000.0, -400000.0, 18, device="cuda", dtype=torch.float32
        )

        # Case 3: Fewer finite experts (4) than top_k (12), forcing -inf experts to be selected.
        bias_mostly_inf = torch.full(
            (num_experts,), float("-inf"), device="cuda", dtype=torch.float32
        )
        bias_mostly_inf[:4] = 0.05

        for idx, bias in enumerate((bias_mixed, bias_forced, bias_mostly_inf)):
            w_cuda = torch.empty(t_tokens, top_k, device="cuda", dtype=torch.float32)
            ids_cuda = torch.empty(t_tokens, top_k, device="cuda", dtype=torch.int32)
            z_cuda = torch.empty(t_tokens, 1, device="cuda", dtype=torch.bfloat16)
            self.assertTrue(
                routing_flash_op(logits, bias, ids_cuda, w_cuda, z_cuda, n_routed, rsf)
            )
            self.assertFalse(torch.isnan(w_cuda).any().item())
            self.assertFalse(torch.isnan(z_cuda).any().item())

            w_ref, ids_ref, z_ref = _eager_longcat_router(
                logits, bias, top_k, n_routed, n_zero, rsf, -1, "identity"
            )
            if idx < 2:
                self.assertTrue(
                    torch.equal(ids_cuda.to(torch.int64), ids_ref.to(torch.int64))
                )
                torch.testing.assert_close(w_cuda, w_ref, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(
                    z_cuda.float(), z_ref.float(), rtol=1e-2, atol=2e-2
                )
            for row in ids_cuda.tolist():
                routed_row = [eid for eid in row if eid >= 0]
                self.assertEqual(len(routed_row), len(set(routed_row)))
            # Even with -inf forced picks, selected softmax scores must match logits semantics.
            self.assertTrue(((ids_cuda >= -1) & (ids_cuda < n_routed)).all().item())

    def test_router_matches_reference_softmax_semantics(self) -> None:
        torch.manual_seed(23)
        t_tokens, n_routed, n_zero, top_k = 33, 768, 128, 12
        rsf = 9.0
        num_experts = n_routed + n_zero
        logits = (torch.randn(t_tokens, num_experts, device="cuda") * 3.0).to(
            torch.bfloat16
        )
        bias = (torch.randn(num_experts, device="cuda") * 0.01).to(torch.float32)

        scores = torch.softmax(logits.float(), dim=-1)
        choice = scores + bias.unsqueeze(0)
        _, topk_idx = torch.topk(choice, k=top_k, dim=-1, sorted=True)
        w_ref = scores.gather(1, topk_idx) * rsf
        zero_mask = topk_idx >= n_routed
        z_ref = (
            torch.where(zero_mask, w_ref.bfloat16().float(), 0.0)
            .sum(dim=-1, keepdim=True)
            .bfloat16()
        )
        ids_ref = torch.where(zero_mask, -1, topk_idx).to(torch.int32)
        w_expected = torch.where(zero_mask, torch.zeros_like(w_ref), w_ref)

        for impl_name, impl_out in (
            ("triton", fused_longcat_router(logits, e_score_correction_bias=bias)),
            (
                "eager",
                _eager_longcat_router(
                    logits, bias, top_k, n_routed, n_zero, rsf, -1, "identity"
                ),
            ),
        ):
            w_tri, ids_tri, z_tri = impl_out
            torch.testing.assert_close(
                w_tri.float(), w_expected.float(), rtol=1e-3, atol=1e-4
            )
            self.assertTrue(
                torch.equal(ids_tri.to(torch.int64), ids_ref.to(torch.int64)),
                f"{impl_name}: id mismatch",
            )
            torch.testing.assert_close(
                z_tri.float(), z_ref.float(), rtol=1e-2, atol=2e-2
            )

    def test_oe_ngram_ignore_token_boundaries(self) -> None:
        torch.manual_seed(29)
        vocab_size, eos_id = 163968, 2
        mods, _, offsets = build_oe_hash_tables(
            vocab_size=vocab_size, oe_vocab_size_ratio=0.5, device="cuda"
        )
        weights = torch.ones((16, 5), device="cuda", dtype=torch.int64)
        seq = [5, 199, 200, 7, 221, 223, 8, 9, 224, 10, 11, 12]
        input_ids = torch.tensor(seq, device="cuda", dtype=torch.int64)

        out = compute_oe_ngram_ids_ragged(
            input_ids,
            cu_seqlens=None,
            mods=mods,
            weights=weights,
            table_offsets=offsets,
            eos_token_id=eos_id,
            ignore_min=199,
            ignore_max=224,
        )
        out_eager = _eager_compute_oe_ngram_ids_ragged(
            input_ids, None, mods, weights, offsets, eos_id, 199, 224
        )
        torch.testing.assert_close(out, out_eager)

        def _ref_row(pos):
            toks = [int(seq[pos])]
            alive = True
            for step in range(1, 5):
                prev = pos - step
                if not alive or prev < 0:
                    toks.append(0)
                    continue
                t = seq[prev]
                if t == eos_id or 199 <= t < 224:
                    toks.append(0)
                    alive = False
                else:
                    toks.append(t)
            tok_vec = torch.tensor(toks, dtype=torch.int64, device=weights.device)
            return (weights * tok_vec.unsqueeze(0)).sum(dim=1)

        for pos in (3, 6, 7, 9, 11):
            torch.testing.assert_close(out[:, pos], _ref_row(pos) % mods + offsets)

    def test_over_embedding_ragged_paged_and_merge(self) -> None:
        vocab_size, eos_id = 163968, 2
        mods, weights, offsets = build_oe_hash_tables(
            vocab_size=vocab_size,
            oe_vocab_size_ratio=100.567,
            oe_n=5,
            oe_k=4,
            merged_offsets=True,
            device="cuda",
        )
        seq1 = [10, 200, eos_id, 300, 400, 500, eos_id, 600, 210]
        seq2 = [15, 25, 35, 45, 55, 65]
        packed = torch.tensor(seq1 + seq2, device="cuda", dtype=torch.int64)
        cu = torch.tensor(
            [0, len(seq1), len(seq1), len(seq1) + len(seq2)],
            device="cuda",
            dtype=torch.int32,
        )

        empty_ids = compute_oe_ngram_ids_ragged(
            packed[:0], None, mods, weights, offsets, eos_token_id=eos_id
        )
        self.assertEqual(empty_ids.shape, (16, 0))

        tri_ids = compute_oe_ngram_ids_ragged(
            packed, cu, mods, weights, offsets, eos_token_id=eos_id
        )
        ref_ids = _eager_compute_oe_ngram_ids_ragged(
            packed, cu, mods, weights, offsets, eos_id
        )
        self.assertTrue(torch.equal(tri_ids, ref_ids))

        block_size = 4
        oe_kv = torch.full((16, block_size), -1, device="cuda", dtype=torch.int32)
        block_table = torch.tensor(
            [[0, 2, 5, 7], [1, 3, 6, 8]], device="cuda", dtype=torch.int32
        )
        pref = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
        s1_pref, s2_pref = 6, 3
        toks_a = torch.tensor(
            seq1[:s1_pref] + seq2[:s2_pref], device="cuda", dtype=torch.int64
        )
        cu_a = torch.tensor(
            [0, s1_pref, s1_pref + s2_pref], device="cuda", dtype=torch.int32
        )
        ids_a = write_and_compute_oe_ngram_ids_paged(
            toks_a, cu_a, pref, oe_kv, block_table, mods, weights, offsets, eos_id
        )
        self.assertTrue(torch.equal(ids_a[:, :s1_pref], ref_ids[:, :s1_pref]))
        self.assertTrue(
            torch.equal(ids_a[:, s1_pref:], ref_ids[:, len(seq1) : len(seq1) + s2_pref])
        )

        toks_b = torch.tensor(
            seq1[s1_pref:] + seq2[s2_pref:], device="cuda", dtype=torch.int64
        )
        cu_b = torch.tensor(
            [0, len(seq1) - s1_pref, len(seq1) - s1_pref + len(seq2) - s2_pref],
            device="cuda",
            dtype=torch.int32,
        )
        pref_b = torch.tensor([s1_pref, s2_pref], device="cuda", dtype=torch.int32)
        ids_b = write_and_compute_oe_ngram_ids_paged(
            toks_b, cu_b, pref_b, oe_kv, block_table, mods, weights, offsets, eos_id
        )
        self.assertTrue(
            torch.equal(
                ids_b[:, : len(seq1) - s1_pref], ref_ids[:, s1_pref : len(seq1)]
            )
        )
        self.assertTrue(
            torch.equal(
                ids_b[:, len(seq1) - s1_pref :], ref_ids[:, len(seq1) + s2_pref :]
            )
        )

        for t_tokens in (0, 1, 17, 256):
            w_emb = torch.randn((t_tokens, 256), device="cuda", dtype=torch.bfloat16)
            proj_out = torch.randn(
                (16, t_tokens, 256), device="cuda", dtype=torch.bfloat16
            )
            in_ids = torch.randint(
                180, 260, (t_tokens,), device="cuda", dtype=torch.int64
            )
            tri_m = fused_oe_17way_mean(w_emb, proj_out, in_ids, 199, 224)
            ref_m = _eager_fused_oe_17way_mean(w_emb, proj_out, in_ids, 199, 224, None)
            torch.testing.assert_close(tri_m, ref_m, rtol=1e-2, atol=2e-2)
            ignored = (in_ids >= 199) & (in_ids < 224)
            if ignored.any():
                self.assertTrue(torch.equal(tri_m[ignored], w_emb[ignored]))

    def test_indexer_common_helpers_and_bmm_reshape_bounds(self) -> None:
        max_pos, rope_dim = 4096, 64
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, rope_dim, 2, device="cuda").float() / rope_dim)
        )
        freqs = torch.outer(
            torch.arange(max_pos, device="cuda", dtype=torch.float32), inv_freq
        )
        cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()
        k_norm_w = torch.randn((128,), device="cuda", dtype=torch.bfloat16) + 1.0

        for t_tokens in (0, 1, 17, 256):
            q = torch.randn((t_tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((t_tokens, 128), device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(t_tokens, device="cuda", dtype=torch.int64) % max_pos
            q_tri, k_tri = fused_indexer_q_k_norm_rope(
                q, k, k_norm_w, cos_sin_cache, pos, eps=1e-5
            )
            q_ref, k_ref = _eager_indexer_q_k_norm_rope(
                q, k, k_norm_w, cos_sin_cache, pos, eps=1e-5
            )
            torch.testing.assert_close(q_tri, q_ref, rtol=1e-2, atol=3e-2)
            torch.testing.assert_close(k_tri, k_ref, rtol=1e-2, atol=3e-2)
            if t_tokens > 0:
                self.assertTrue(torch.equal(q_tri[:, :, 64:], q[:, :, 64:]))

        hidden, n_heads = 512, 32
        weights_proj_w = torch.randn(
            (n_heads, hidden), device="cuda", dtype=torch.float32
        )
        for t_tokens in (0, 1, 17, 256):
            h = torch.randn((t_tokens, hidden), device="cuda", dtype=torch.bfloat16)
            w_tri = fused_indexer_weights_proj(h, weights_proj_w)
            w_ref = torch.matmul(h.float(), weights_proj_w.t())
            self.assertEqual(w_tri.dtype, torch.float32)
            if t_tokens > 0:
                torch.testing.assert_close(w_tri, w_ref, rtol=1e-4, atol=1e-4)

        # fused_bmm_reshape parity including non-power-of-2 K and D bounds masks
        for t_tokens, heads, k_dim, d_dim in (
            (0, 8, 512, 128),
            (17, 8, 512, 128),
            (35, 4, 192, 96),
            (9, 4, 48, 24),
        ):
            attn = torch.randn(
                (t_tokens, heads, k_dim), device="cuda", dtype=torch.bfloat16
            )
            w = (
                torch.randn((heads, k_dim, d_dim), device="cuda", dtype=torch.bfloat16)
                * 0.1
            )
            out_tri = fused_bmm_reshape(attn, w)
            out_ref = (
                torch.bmm(attn.transpose(0, 1), w)
                .transpose(0, 1)
                .reshape(t_tokens, heads * d_dim)
            )
            self.assertEqual(out_tri.shape, (t_tokens, heads * d_dim))
            self.assertTrue(out_tri.is_contiguous())
            if t_tokens > 0:
                torch.testing.assert_close(out_tri, out_ref, rtol=2e-2, atol=3e-2)

    def test_mtp_eh_norm_and_vision_bridge_parity(self) -> None:
        hidden = 8192
        ew = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16) + 1.0
        hw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16) + 1.0
        for t_tokens in (0, 1, 17, 256):
            emb = torch.randn((t_tokens, hidden), device="cuda", dtype=torch.bfloat16)
            hid = torch.randn((t_tokens, hidden), device="cuda", dtype=torch.bfloat16)
            tri = fused_mtp_enorm_hnorm_cat(emb, hid, ew, hw, eps=1e-5)
            ref = _eager_mtp_enorm_hnorm_cat(emb, hid, ew, hw, eps=1e-5)
            self.assertEqual(tri.shape, (t_tokens, 2 * hidden))
            if t_tokens > 0:
                torch.testing.assert_close(tri, ref, rtol=1e-2, atol=2e-2)

        depth, codebook = 8, 64
        stacked = torch.randn(
            (depth, codebook, hidden), device="cuda", dtype=torch.bfloat16
        )
        ln_w = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16) + 1.0
        ln_b = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16) * 0.1
        for n_tokens in (0, 1, 17, 256):
            idx = torch.randint(
                0, codebook, (n_tokens, depth), device="cuda", dtype=torch.int64
            )
            norm_tri, res_tri = fused_rvq_embed_layernorm(
                idx, stacked, ln_w, ln_b, eps=1e-5
            )
            norm_ref, res_ref = _eager_rvq_embed_layernorm(
                idx, stacked, ln_w, ln_b, eps=1e-5
            )
            self.assertEqual(norm_tri.shape, (n_tokens, hidden))
            if n_tokens > 0:
                torch.testing.assert_close(res_tri, res_ref, rtol=1e-2, atol=2e-2)
                torch.testing.assert_close(norm_tri, norm_ref, rtol=1e-2, atol=2e-2)

    def test_cuda_graph_capture_and_replay(self) -> None:
        bs, block_size, hidden = 4, 64, 512
        logits = torch.randn((bs, 896), device="cuda", dtype=torch.bfloat16)
        bias = torch.randn((896,), device="cuda", dtype=torch.float32) * 0.1

        mods, weights, offsets = build_oe_hash_tables(
            163968, 100.567, 5, 4, merged_offsets=True, device="cuda"
        )
        toks = torch.randint(10, 5000, (bs,), device="cuda", dtype=torch.int64)
        cu_dec = torch.arange(bs + 1, device="cuda", dtype=torch.int32)
        pref_dec = torch.full((bs,), 16, device="cuda", dtype=torch.int32)
        oe_kv = torch.randint(
            10, 5000, (32, block_size), device="cuda", dtype=torch.int32
        )
        bt = torch.tensor(
            [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
            device="cuda",
            dtype=torch.int32,
        )
        word_emb = torch.randn((bs, hidden), device="cuda", dtype=torch.bfloat16)
        oe_proj = torch.randn((16, bs, hidden), device="cuda", dtype=torch.bfloat16)

        q_idx = torch.randn((bs, 32, 128), device="cuda", dtype=torch.bfloat16)
        k_idx = torch.randn((bs, 128), device="cuda", dtype=torch.bfloat16)
        k_nw = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
        cs_cache = torch.randn((256, 64), device="cuda", dtype=torch.float32)
        pos = torch.full((bs,), 16, device="cuda", dtype=torch.int64)
        idx_kv = torch.randn((32, block_size, 128), device="cuda", dtype=torch.bfloat16)
        slots = torch.tensor(
            [16, 3 * block_size + 16, 6 * block_size + 16, 9 * block_size + 16],
            device="cuda",
            dtype=torch.int64,
        )

        emb = torch.randn((bs, hidden), device="cuda", dtype=torch.bfloat16)
        hid = torch.randn((bs, hidden), device="cuda", dtype=torch.bfloat16)
        ew = torch.ones((hidden,), device="cuda", dtype=torch.bfloat16)
        hw = torch.ones((hidden,), device="cuda", dtype=torch.bfloat16)
        rvq_idx = torch.randint(0, 16, (bs, 8), device="cuda", dtype=torch.int64)
        rvq_emb = torch.randn((8, 16, hidden), device="cuda", dtype=torch.bfloat16)
        ln_w = torch.ones((hidden,), device="cuda", dtype=torch.bfloat16)
        ln_b = torch.zeros((hidden,), device="cuda", dtype=torch.bfloat16)

        def step():
            rw, ri, rz = fused_longcat_router(
                logits, bias, 12, 768, 128, 9.0, 0, "identity"
            )
            ngram = write_and_compute_oe_ngram_ids_paged(
                toks, cu_dec, pref_dec, oe_kv, bt, mods, weights, offsets, 2
            )
            oe_m = fused_oe_17way_mean(word_emb, oe_proj, toks, 199, 224)
            qr, kr = fused_indexer_q_k_norm_rope(
                q_idx,
                k_idx,
                k_nw,
                cs_cache,
                pos,
                eps=1e-5,
                indexer_kv_cache=idx_kv,
                slot_mapping=slots,
            )
            eh = fused_mtp_enorm_hnorm_cat(emb, hid, ew, hw, eps=1e-5)
            vn, vr = fused_rvq_embed_layernorm(rvq_idx, rvq_emb, ln_w, ln_b, eps=1e-5)
            return rw, ri, rz, ngram, oe_m, qr, kr, eh, vn, vr

        for _ in range(3):
            step()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = step()

        logits.normal_()
        toks.copy_(torch.tensor([111, 205, 333, 444], device="cuda", dtype=torch.int64))
        emb.normal_()
        rvq_idx.fill_(3)
        g.replay()
        torch.cuda.synchronize()

        ref = step()
        for tri_t, ref_t in zip(out, ref):
            if tri_t.is_floating_point():
                torch.testing.assert_close(
                    tri_t.float(), ref_t.float(), rtol=1e-2, atol=2e-2
                )
            else:
                self.assertTrue(torch.equal(tri_t, ref_t))

    def test_router_fp32_linear_out_ids_dtype_and_epilogue_fusions(self) -> None:
        hidden, num_experts = 512, 896
        gate_w = torch.randn((num_experts, hidden), device="cuda", dtype=torch.float32)
        for m_tokens in (0, 1, 2, 4, 8, 17, 64, 256):
            x = torch.randn((m_tokens, hidden), device="cuda", dtype=torch.bfloat16)
            tri = fused_router_linear_fp32(x, gate_w)
            ref = torch.matmul(x.float(), gate_w.t())
            self.assertEqual(tri.dtype, torch.float32)
            self.assertEqual(tri.shape, (m_tokens, num_experts))
            if m_tokens > 0:
                cos = F.cosine_similarity(tri.flatten(), ref.flatten(), dim=0)
                self.assertGreater(cos.item(), 0.99999)
                torch.testing.assert_close(tri, ref, rtol=1e-4, atol=2e-3)

        logits = torch.randn((64, num_experts), device="cuda", dtype=torch.bfloat16)
        bias = torch.randn((num_experts,), device="cuda", dtype=torch.float32) * 0.1
        w32, i32, z32 = fused_longcat_router(
            logits, bias, 12, 768, 128, 9.0, -1, "identity", out_ids_dtype=torch.int32
        )
        w64, i64, z64 = fused_longcat_router(
            logits, bias, 12, 768, 128, 9.0, -1, "identity", out_ids_dtype=torch.int64
        )
        self.assertEqual(i32.dtype, torch.int32)
        self.assertEqual(i64.dtype, torch.int64)
        self.assertTrue(torch.equal(i64, i32.to(torch.int64)))
        torch.testing.assert_close(w64, w32)
        torch.testing.assert_close(z64, z32)

        for dtype in (torch.bfloat16, torch.float32):
            w_rms = torch.randn((hidden,), device="cuda", dtype=dtype) + 1.0
            for t_tokens in (0, 1, 17, 256):
                a = torch.randn((t_tokens, hidden), device="cuda", dtype=dtype)
                b = torch.randn((t_tokens, hidden), device="cuda", dtype=dtype)
                c = torch.randn((t_tokens, hidden), device="cuda", dtype=dtype)
                a_orig, b_orig = a.clone(), b.clone()

                norm_tri, res_tri = fused_add_rmsnorm(a, b, w_rms, eps=1e-5)
                self.assertTrue(torch.equal(a, a_orig))
                self.assertTrue(torch.equal(b, b_orig))
                norm_ref, res_ref = _eager_add_rmsnorm(a, b, w_rms, eps=1e-5)

                z_scale_2d = torch.rand((t_tokens, 1), device="cuda", dtype=dtype)
                zres_tri_2d = fused_zero_expert_residual(a, b, z_scale_2d)
                zres_tri_1d = fused_zero_expert_residual(a, b, z_scale_2d.squeeze(-1))
                zres_ref = _eager_zero_expert_residual(a, b, z_scale_2d)

                add3_tri = fused_scmoe_3way_add(a, b, c)
                add3_ref = _eager_scmoe_3way_add(a, b, c)

                if t_tokens > 0:
                    rtol, atol = (
                        (1e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
                    )
                    torch.testing.assert_close(res_tri, res_ref, rtol=rtol, atol=atol)
                    torch.testing.assert_close(norm_tri, norm_ref, rtol=rtol, atol=atol)
                    torch.testing.assert_close(
                        zres_tri_2d, zres_ref, rtol=rtol, atol=atol
                    )
                    torch.testing.assert_close(
                        zres_tri_1d, zres_ref, rtol=rtol, atol=atol
                    )
                    torch.testing.assert_close(add3_tri, add3_ref, rtol=rtol, atol=atol)

    def test_oe_auto_placement_and_quant_selection(self) -> None:
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

        gib = 1024**3
        # 8xB300 (275 GiB HBM/GPU) with 270 GiB BF16 OE -> GPU-sharded INT8 (16.9 GiB <= 41.25 GiB)
        offload_b300, shard_b300 = resolve_oe_placement(
            world_size=8,
            oe_num=16,
            est_table_bytes=270 * gib,
            device_total_mem_bytes=275 * gib,
        )
        self.assertFalse(offload_b300)
        self.assertTrue(shard_b300)

        # 8x96 GiB HBM with 270 GiB BF16 OE -> CPU offload (16.9 GiB > 14.4 GiB)
        offload_h20, shard_h20 = resolve_oe_placement(
            world_size=8,
            oe_num=16,
            est_table_bytes=270 * gib,
            device_total_mem_bytes=96 * gib,
        )
        self.assertTrue(offload_h20)
        self.assertFalse(shard_h20)

        # 1xGPU with 270 GiB OE -> CPU offload
        offload_1g, shard_1g = resolve_oe_placement(
            world_size=1,
            oe_num=16,
            est_table_bytes=270 * gib,
            device_total_mem_bytes=275 * gib,
        )
        self.assertTrue(offload_1g)
        self.assertFalse(shard_1g)

        # Auto quant selection: int8 for FP8 model or >4 GiB OE tables, none otherwise
        cfg_bf16 = ModelConfig()
        cfg_bf16.quant_config = None
        self.assertEqual(resolve_oe_quant_mode(cfg_bf16, 16 * 1024**2), "none")
        self.assertEqual(resolve_oe_quant_mode(cfg_bf16, 8 * gib), "int8")
        self.assertEqual(resolve_oe_quant_mode(cfg_bf16, 8 * gib, "none"), "none")

        cfg_fp8 = ModelConfig()
        cfg_fp8.quant_config = Fp8BlockWiseQuantConfig(is_quanted=True)
        self.assertEqual(resolve_oe_quant_mode(cfg_fp8, 16 * 1024**2), "int8")

    def test_oe_partial_mean_and_host_uva_gather(self) -> None:
        hidden, n_grams = 512, 16
        for t_tokens in (0, 1, 17, 128):
            w_emb = torch.randn((t_tokens, hidden), device="cuda", dtype=torch.bfloat16)
            oe_sum = torch.randn((t_tokens, hidden), device="cuda", dtype=torch.float32)
            in_ids = torch.randint(
                180, 260, (t_tokens,), device="cuda", dtype=torch.int64
            )
            tri = fused_oe_partial_mean(w_emb, oe_sum, in_ids, n_grams, 199, 224)
            ref = _eager_fused_oe_partial_mean(
                w_emb, oe_sum, in_ids, n_grams, 199, 224, None
            )
            torch.testing.assert_close(tri, ref, rtol=1e-2, atol=2e-2)

            mask = (in_ids == 180) | ((in_ids >= 199) & (in_ids < 224))
            tri_m = fused_oe_partial_mean(
                w_emb, oe_sum, in_ids, n_grams, 199, 224, ignore_mask=mask
            )
            ref_m = _eager_fused_oe_partial_mean(
                w_emb, oe_sum, in_ids, n_grams, 199, 224, mask
            )
            torch.testing.assert_close(tri_m, ref_m, rtol=1e-2, atol=2e-2)

        # HMM unregistered pointer path returns (host_ptr, False) directly without
        # calling cudaHostGetDevicePointer.
        fake_cudart = mock.MagicMock()
        unpinned_tbl = torch.randint(-127, 127, (16, 32), dtype=torch.int8).contiguous()
        with mock.patch(
            "rtp_llm.models_py.modules.longcat.over_embedding._device_pageable_memory_access",
            return_value=True,
        ):
            dev_ptr, was_reg = _register_host_table_uva(
                fake_cudart,
                unpinned_tbl,
                allow_register=False,
                device=torch.device("cuda"),
                allow_unregistered=True,
            )
        self.assertEqual(dev_ptr, int(unpinned_tbl.data_ptr()))
        self.assertFalse(was_reg)
        fake_cudart.cudaHostGetDevicePointer.assert_not_called()

        cudart = _get_cudart()
        if cudart is None:
            self.skipTest("libcudart not available for UVA test")
        rows_per_tbl, oe_dim = 256, 128
        cpu_tables = [
            torch.randn((rows_per_tbl, oe_dim), dtype=torch.bfloat16).pin_memory()
            for _ in range(n_grams)
        ]
        dev_ptrs = []
        for tbl in cpu_tables:
            dp = _get_uva_dev_ptr(cudart, int(tbl.data_ptr()))
            if dp is None:
                self.skipTest("cudaHostGetDevicePointer unavailable on this host")
            dev_ptrs.append(dp)
        ptrs_gpu = torch.tensor(dev_ptrs, device="cuda", dtype=torch.int64)
        ids_gpu = torch.randint(
            0, rows_per_tbl, (n_grams, 16), device="cuda", dtype=torch.int64
        )
        uva_buf = torch.empty(
            (n_grams, 16, oe_dim), device="cuda", dtype=torch.bfloat16
        )

        for _ in range(2):
            gather_oe_host_uva(ids_gpu, ptrs_gpu, oe_dim, torch.bfloat16, out=uva_buf)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gather_oe_host_uva(ids_gpu, ptrs_gpu, oe_dim, torch.bfloat16, out=uva_buf)
        ids_gpu.random_(0, rows_per_tbl)
        g.replay()
        torch.cuda.synchronize()

        ids_cpu = ids_gpu.cpu()
        ref = torch.stack(
            [cpu_tables[j][ids_cpu[j]] for j in range(n_grams)], dim=0
        ).cuda()
        self.assertTrue(torch.equal(uva_buf, ref))

    def test_oe_host_int8_fp8_uva_dequant_gather(self) -> None:
        torch.manual_seed(61)
        cudart = _get_cudart()
        if cudart is None:
            self.skipTest("libcudart not available for UVA test")
        n_grams, rows_per_tbl, oe_dim = 4, 512, 128
        bf16_tables = [
            (torch.randn((rows_per_tbl, oe_dim), dtype=torch.float32) * 0.05)
            .to(torch.bfloat16)
            .contiguous()
            for _ in range(n_grams)
        ]
        ids_gpu = torch.randint(
            0, rows_per_tbl, (n_grams, 97), device="cuda", dtype=torch.int64
        )

        for mode in ("int8", "fp8"):
            if mode == "fp8":
                try:
                    _ = torch.float8_e4m3fn
                except AttributeError:
                    continue
            q_tables, scales_parts, offsets = [], [], []
            total = 0
            for tbl in bf16_tables:
                q_tbl, q_sc = quantize_oe_table(tbl.cuda(), mode)
                q_tables.append(q_tbl.cpu().contiguous())
                scales_parts.append(q_sc)
                offsets.append(total)
                total += rows_per_tbl
            scales = torch.cat(scales_parts).contiguous()
            scale_offsets = torch.tensor(offsets, device="cuda", dtype=torch.int64)

            dev_ptrs, registered = [], []
            ok = True
            for q_tbl in q_tables:
                dp, was_reg = _register_host_table_uva(
                    cudart, q_tbl, allow_register=True, device=torch.device("cuda")
                )
                if dp == 0:
                    ok = False
                    break
                if was_reg:
                    registered.append(int(q_tbl.data_ptr()))
                dev_ptrs.append(dp)
            if not ok:
                _unregister_uva_addrs(cudart, registered)
                self.skipTest("cudaHostRegister unavailable for quantized host tables")
            ptrs_gpu = torch.tensor(dev_ptrs, device="cuda", dtype=torch.int64)
            try:
                out = gather_oe_host_uva(
                    ids_gpu,
                    ptrs_gpu,
                    oe_dim,
                    q_tables[0].dtype,
                    scales=scales,
                    scale_offsets=scale_offsets,
                    out_dtype=torch.bfloat16,
                )
                self.assertEqual(out.dtype, torch.bfloat16)
                ids_cpu = ids_gpu.cpu()
                ref = torch.empty_like(out)
                for g in range(n_grams):
                    rows = q_tables[g][ids_cpu[g]].cuda()
                    sc = scales_parts[g][ids_cpu[g]]
                    ref[g] = (rows.float() * sc.unsqueeze(-1)).to(torch.bfloat16)
                self.assertTrue(torch.equal(out, ref), f"{mode} dequant mismatch")

                bf16_ref = torch.stack(
                    [bf16_tables[g][ids_cpu[g]] for g in range(n_grams)], dim=0
                ).cuda()
                row_cos = (
                    F.cosine_similarity(
                        out.float().reshape(-1, oe_dim),
                        bf16_ref.float().reshape(-1, oe_dim),
                        dim=-1,
                    )
                    .mean()
                    .item()
                )
                self.assertGreater(row_cos, 0.999, f"{mode} row_cos={row_cos}")

                out_buf = torch.empty_like(out)
                gather_oe_host_uva(
                    ids_gpu,
                    ptrs_gpu,
                    oe_dim,
                    q_tables[0].dtype,
                    out=out_buf,
                    scales=scales,
                    scale_offsets=scale_offsets,
                    out_dtype=torch.bfloat16,
                )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gather_oe_host_uva(
                        ids_gpu,
                        ptrs_gpu,
                        oe_dim,
                        q_tables[0].dtype,
                        out=out_buf,
                        scales=scales,
                        scale_offsets=scale_offsets,
                        out_dtype=torch.bfloat16,
                    )
                ids_gpu.random_(0, rows_per_tbl)
                graph.replay()
                torch.cuda.synchronize()
                ids_cpu2 = ids_gpu.cpu()
                ref2 = torch.empty_like(out_buf)
                for g in range(n_grams):
                    rows = q_tables[g][ids_cpu2[g]].cuda()
                    sc = scales_parts[g][ids_cpu2[g]]
                    ref2[g] = (rows.float() * sc.unsqueeze(-1)).to(torch.bfloat16)
                self.assertTrue(
                    torch.equal(out_buf, ref2), f"{mode} cudagraph mismatch"
                )

                big = (torch.randn((70000, 64), dtype=torch.float32) * 0.05).to(
                    torch.bfloat16
                )
                qh, sch = quantize_oe_table_host(big, mode, torch.device("cuda"))
                qg, scg = quantize_oe_table(big.cuda(), mode)
                self.assertTrue(torch.equal(qh, qg.cpu()), f"{mode} host q mismatch")
                self.assertTrue(
                    torch.equal(sch, scg.cpu()), f"{mode} host scales mismatch"
                )
            finally:
                _unregister_uva_addrs(cudart, registered)

    def _make_oe_test_bundle(
        self,
        *,
        vocab: int = 2048,
        hidden: int = 64,
        oe_dim: int = 48,
        n_grams: int = 16,
        ratio: float = 3.125,
        merged_offsets: bool = False,
        on_cuda_tables: bool = False,
    ):
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.utils.model_weight import W

        dev = "cuda" if on_cuda_tables else "cpu"
        cfg = ModelConfig()
        cfg.ckpt_path = ""
        cfg.vocab_size = vocab
        cfg.hidden_size = hidden
        cfg.longcat_extra_config = {
            "oe_neighbor_num": 5,
            "oe_split_num": 4,
            "oe_vocab_size_ratio": ratio,
            "eos_token_id": 2,
            "oe_ignore_tokens": (199, 224),
            "enable_over_embedding": True,
        }
        pc = ParallelismConfig()
        mods, _, offs = build_oe_hash_tables(
            vocab_size=vocab,
            oe_vocab_size_ratio=ratio,
            oe_n=5,
            oe_k=4,
            merged_offsets=merged_offsets,
            device=dev if on_cuda_tables else "cpu",
        )
        tables = [
            (
                torch.randn((int(mods[j]), oe_dim), device=dev, dtype=torch.float32)
                * 0.05
            )
            .to(torch.bfloat16)
            .clone()
            for j in range(n_grams)
        ]
        weights = {
            W.embedding: (torch.randn((vocab, hidden), dtype=torch.float32) * 0.05)
            .to(torch.bfloat16)
            .cuda(),
            W.lc_oe_proj_stacked: (
                torch.randn((n_grams, oe_dim, hidden), dtype=torch.float32) * 0.05
            )
            .to(torch.bfloat16)
            .cuda()
            .contiguous(),
        }
        return cfg, pc, weights, tables, mods, offs

    def _make_oe_cpu_offload_module(
        self,
        oe_quant_mode: Optional[str] = None,
        uva_mode: str = "auto",
        shm_dir: Optional[str] = None,
    ):
        from rtp_llm.models_py.modules.longcat.over_embedding import FusedOverEmbedding

        torch.manual_seed(4242)
        vocab = 2048
        cfg, pc, weights, tables, _, _ = self._make_oe_test_bundle()
        oe = FusedOverEmbedding(
            cfg,
            pc,
            weights,
            cpu_oe_tables=[t.clone() for t in tables],
            oe_quant_mode=oe_quant_mode,
            uva_mode=uva_mode,
            shm_dir=shm_dir,
        )
        return oe, cfg, pc, weights, tables, vocab

    def test_over_embedding_cpu_offload_int8(self) -> None:
        from safetensors.torch import save_file

        from rtp_llm.models_py.modules.longcat.over_embedding import FusedOverEmbedding

        torch.manual_seed(71)
        oe_bf16, _, _, _, _, vocab = self._make_oe_cpu_offload_module()
        oe_q, cfg, pc, weights, tables, _ = self._make_oe_cpu_offload_module("int8")
        tokens = torch.randint(0, vocab, (37,), device="cuda", dtype=torch.int64)

        self.assertEqual(oe_q._cpu_oe_tables[0].dtype, torch.int8)
        self.assertIsNotNone(oe_q._cpu_oe_scales)
        assert oe_q._cpu_oe_scales is not None
        self.assertTrue(oe_q._cpu_oe_scales.is_cuda)
        bf16_bytes = sum(t.numel() * t.element_size() for t in tables)
        q_bytes = sum(t.numel() * t.element_size() for t in oe_q._cpu_oe_tables)
        self.assertAlmostEqual(q_bytes * 2, bf16_bytes)

        out_bf16 = oe_bf16(tokens)
        out_q = oe_q(tokens)
        cos = F.cosine_similarity(
            out_q.float().flatten(), out_bf16.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.999, f"int8 host quant global cos={cos}")

        # Explicit uva_mode='off' fallback must match UVA gather bit-for-bit.
        oe_nouva = FusedOverEmbedding(
            cfg,
            pc,
            weights,
            cpu_oe_tables=[t.clone() for t in tables],
            oe_quant_mode="int8",
            uva_mode="off",
        )
        out_nouva = oe_nouva(tokens)
        self.assertFalse(oe_nouva.uva_enabled)
        self.assertTrue(torch.equal(out_q, out_nouva))

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            tempfile.TemporaryDirectory() as shmdir,
        ):
            weight_map = {}
            for j, tbl in enumerate(tables):
                fname = f"oe{j}.safetensors"
                save_file(
                    {f"model.oe_embed_tokens{j}.weight": tbl},
                    os.path.join(tmpdir, fname),
                )
                weight_map[f"model.oe_embed_tokens{j}.weight"] = fname
            with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": weight_map}, f)
            cfg.ckpt_path = tmpdir
            oe_lazy = FusedOverEmbedding(
                cfg, pc, weights, oe_quant_mode="int8", shm_dir=shmdir
            )
            self.assertIsNone(oe_lazy._cpu_oe_tables)
            out_lazy = oe_lazy(tokens)
            self.assertEqual(oe_lazy._cpu_oe_tables[0].dtype, torch.int8)
            self.assertTrue(torch.equal(out_q, out_lazy))
            root = oe_lazy._oe_shm_root()
            self.assertIsNotNone(root)
            oe_lazy.close()
            # Last holder closed -> zero-leak cleanup removed shm directory!
            assert root is not None
            self.assertFalse(os.path.exists(root))

    def test_oe_prefetch_side_stream_matches_inline(self) -> None:
        torch.manual_seed(81)
        oe, _, _, _, _, vocab = self._make_oe_cpu_offload_module("int8")
        tokens = torch.randint(0, vocab, (1024,), device="cuda", dtype=torch.int64)
        other = torch.randint(0, vocab, (1024,), device="cuda", dtype=torch.int64)

        out_ref = oe(tokens)
        out_other_ref = oe(other)

        state = oe.start_oe_prefetch(tokens)
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(state["oe_emb"].is_cuda)
        out = oe(tokens, oe_prefetch=state)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, out_ref))
        self.assertIsNone(oe._prefetch_state)

        state = oe.start_oe_prefetch(tokens)
        self.assertIsNotNone(state)
        out = oe(tokens)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, out_ref))

        state = oe.start_oe_prefetch(tokens)
        out = oe(other, oe_prefetch=state)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, out_other_ref))
        self.assertIsNone(oe._prefetch_state)

        self.assertIsNone(oe.start_oe_prefetch(tokens[:64]))

        oe_bf16, _, _, _, _, _ = self._make_oe_cpu_offload_module()
        out_bf16_ref = oe_bf16(tokens)
        state = oe_bf16.start_oe_prefetch(tokens)
        self.assertIsNotNone(state)
        out_bf16 = oe_bf16(tokens, oe_prefetch=state)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_bf16, out_bf16_ref))

    def test_fp8_indexer_paged_ragged_cp_and_cudagraph(self) -> None:
        """FP8 DeepGEMM indexer parity (decode, verify, multi-req ragged, CP, graph)."""
        try:
            import deep_gemm

            _ = deep_gemm.fp8_paged_mqa_logits
            _ = deep_gemm.fp8_mqa_logits
            has_dg = True
        except (ImportError, AttributeError):
            has_dg = False
        if not has_dg:
            self.skipTest("deep_gemm wheel unavailable for FP8 indexer test")

        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            INDEXER_ENTRY_BYTES,
        )
        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            fp8_indexer_paged_score_topk as fp8_paged_topk,
        )
        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            fp8_indexer_ragged_score_topk as fp8_ragged_topk,
        )
        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            quantize_k_into_cache,
            quantize_k_rows,
            quantize_q_fold,
        )

        # Verify unified use_fp8_indexer check
        self.assertTrue(
            use_fp8_indexer(
                types.SimpleNamespace(indexer_head_dim=128, indexer_head_num=32)
            )
            == (torch.cuda.get_device_capability()[0] >= 9)
        )
        self.assertFalse(
            use_fp8_indexer(
                types.SimpleNamespace(indexer_head_dim=64, indexer_head_num=32)
            )
        )
        self.assertFalse(
            use_fp8_indexer(
                types.SimpleNamespace(indexer_head_dim=128, indexer_head_num=12)
            )
        )

        torch.manual_seed(101)
        H, D = 16, 128
        topk, num_init, num_local = 320, 16, 256
        B, cache_bs, num_blocks = 4, 256, 64
        dev = torch.device("cuda")

        def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
            total, same = 0, 0
            for ra, rb in zip(a.tolist(), b.tolist()):
                sa = {x for x in ra if x >= 0}
                sb = {x for x in rb if x >= 0}
                total += len(sa)
                same += len(sa & sb)
            return same / max(total, 1)

        total_slots = cache_bs * num_blocks
        k_all = (torch.randn(total_slots, D, device=dev, dtype=torch.float32) * 0.5).to(
            torch.bfloat16
        )
        bf16_cache = k_all.view(num_blocks, cache_bs, D)
        packed = torch.zeros(
            (total_slots, INDEXER_ENTRY_BYTES), device=dev, dtype=torch.uint8
        ).view(-1, 128, INDEXER_ENTRY_BYTES)
        slot_ids = torch.arange(total_slots, device=dev, dtype=torch.int64)
        quantize_k_into_cache(k_all, slot_ids, packed)

        kv_lens = torch.tensor([400, 900, 1500, 2100], device=dev, dtype=torch.int32)
        max_blocks = int((int(kv_lens.max()) + cache_bs - 1) // cache_bs)
        bt = torch.zeros((B, max_blocks), device=dev, dtype=torch.int32)
        for b in range(B):
            nb = (int(kv_lens[b]) + cache_bs - 1) // cache_bs
            bt[b, :nb] = torch.arange(
                b * 12, b * 12 + nb, device=dev, dtype=torch.int32
            )

        q_bf16 = torch.randn(B, H, D, device=dev, dtype=torch.bfloat16)
        w = torch.rand(B, H, device=dev, dtype=torch.float32)

        # 1. Decode parity
        ref = _eager_bf16_paged_score_topk(
            q_bf16,
            bf16_cache,
            w,
            topk,
            kv_lens,
            bt,
            None,
            max_blocks * cache_bs,
            num_init,
            num_local,
        )
        q_fp8, w_fold = quantize_q_fold(q_bf16, w)
        got = fp8_paged_topk(
            q_fp8,
            w_fold,
            packed,
            kv_lens,
            bt,
            topk,
            None,
            num_init,
            num_local,
            engine_block_size=cache_bs,
        )
        for b in range(B):
            klen = int(kv_lens[b])
            forced = [
                x for x in range(klen) if x < num_init or x > (klen - 1) - num_local
            ][:topk]
            got_set = {x for x in got[b].tolist() if x >= 0}
            for x in forced:
                self.assertIn(x, got_set)
        self.assertGreater(overlap(ref, got), 0.70)

        # 2. Target-verify paged parity
        cu_q = torch.tensor([0, 3, 6, 9, 12], device=dev, dtype=torch.int32)
        q_v = torch.randn(12, H, D, device=dev, dtype=torch.bfloat16)
        w_v = torch.rand(12, H, device=dev, dtype=torch.float32)
        ref_v = _eager_bf16_paged_score_topk(
            q_v,
            bf16_cache,
            w_v,
            topk,
            kv_lens,
            bt,
            cu_q,
            max_blocks * cache_bs,
            num_init,
            num_local,
        )
        q_v_fp8, w_v_fold = quantize_q_fold(q_v, w_v)
        got_v = fp8_paged_topk(
            q_v_fp8,
            w_v_fold,
            packed,
            kv_lens,
            bt,
            topk,
            cu_q,
            num_init,
            num_local,
            engine_block_size=cache_bs,
        )
        self.assertGreater(overlap(ref_v, got_v), 0.70)

        # 3. Multi-request ragged prefill + causal future-token leak regression test
        # Request 0 has 50 tokens, Request 1 has 80 tokens (both < topk=320 so any
        # causal leak or wrong k_off / cu_q indexing immediately surfaces).
        req_lens = [50, 80]
        cu_rk = torch.tensor([0, 50, 130], device=dev, dtype=torch.int32)
        k_r = k_all[:130].contiguous()
        q_r = torch.randn(130, H, D, device=dev, dtype=torch.bfloat16)
        w_r = torch.rand(130, H, device=dev, dtype=torch.float32)
        k_fp8, k_sc = quantize_k_rows(k_r)
        q_r_fp8, w_r_fold = quantize_q_fold(q_r, w_r)
        got_r = fp8_ragged_topk(
            q_r_fp8,
            w_r_fold,
            k_fp8,
            k_sc,
            k_cu_seqlens=cu_rk,
            q_cu_seqlens=cu_rk,
            index_topk=topk,
            num_init_tokens=num_init,
            num_local_tokens=num_local,
            max_kv_len=max(req_lens),
        )
        # Verify EVERY row in both request 0 AND request 1 strictly obeys causality:
        # row at local position p has exactly p+1 valid indices in [0, p] and -1 elsewhere.
        for r_idx, rlen in enumerate(req_lens):
            base = 0 if r_idx == 0 else req_lens[0]
            for p in range(rlen):
                vals = [x for x in got_r[base + p].tolist() if x >= 0]
                self.assertEqual(
                    sorted(vals),
                    list(range(p + 1)),
                    f"req={r_idx} pos={p} causal/k_off mismatch: got {vals[:10]}",
                )

        # 4. CP prefill ragged path (explicit q_req_ids, q_positions, valid_lengths)
        cp_req_ids = torch.tensor([0, 0, 1, 1], device=dev, dtype=torch.int64)
        cp_q_pos = torch.tensor([10, 45, 5, 70], device=dev, dtype=torch.int64)
        cp_valid_lens = cp_q_pos + 1
        q_cp = torch.randn(4, H, D, device=dev, dtype=torch.bfloat16)
        w_cp = torch.rand(4, H, device=dev, dtype=torch.float32)
        q_cp_fp8, w_cp_fold = quantize_q_fold(q_cp, w_cp)
        got_cp = fp8_ragged_topk(
            q_cp_fp8,
            w_cp_fold,
            k_fp8,
            k_sc,
            k_cu_seqlens=cu_rk,
            q_cu_seqlens=None,
            index_topk=topk,
            num_init_tokens=num_init,
            num_local_tokens=num_local,
            q_req_ids=cp_req_ids,
            q_positions=cp_q_pos,
            valid_lengths=cp_valid_lens,
        )
        ref_cp = _eager_bf16_ragged_score_topk(
            q_cp,
            k_r,
            w_cp,
            topk,
            k_cu_seqlens=cu_rk,
            num_init_tokens=num_init,
            num_local_tokens=num_local,
            q_req_ids=cp_req_ids,
            q_positions=cp_q_pos,
            valid_lengths=cp_valid_lens,
        )
        for row_i, p in enumerate(cp_q_pos.tolist()):
            got_valid = sorted(x for x in got_cp[row_i].tolist() if x >= 0)
            ref_valid = sorted(x for x in ref_cp[row_i].tolist() if x >= 0)
            self.assertEqual(got_valid, list(range(p + 1)))
            self.assertEqual(got_valid, ref_valid)

        # 5. CUDA Graph capture/replay of paged decode
        _ = fp8_paged_topk(
            q_fp8,
            w_fold,
            packed,
            kv_lens,
            bt,
            topk,
            None,
            num_init,
            num_local,
            engine_block_size=cache_bs,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got_g = fp8_paged_topk(
                q_fp8,
                w_fold,
                packed,
                kv_lens,
                bt,
                topk,
                None,
                num_init,
                num_local,
                is_cuda_graph=True,
                engine_block_size=cache_bs,
            )
        kv_lens.copy_(
            torch.tensor([500, 850, 1400, 1900], device=dev, dtype=torch.int32)
        )
        g.replay()
        torch.cuda.synchronize()
        ref_g = fp8_paged_topk(
            q_fp8,
            w_fold,
            packed,
            kv_lens,
            bt,
            topk,
            None,
            num_init,
            num_local,
            engine_block_size=cache_bs,
        )
        self.assertTrue(torch.equal(got_g, ref_g), "graph replay mismatch")

    def test_oe_shm_node_sharing_and_zero_leak_lifecycle(self) -> None:
        from safetensors.torch import save_file

        from rtp_llm.models_py.modules.longcat.over_embedding import (
            FusedOverEmbedding,
            _device_pageable_memory_access,
        )

        torch.manual_seed(91)
        vocab, n_grams = 2048, 16
        cfg, pc, weights, tables, _, _ = self._make_oe_test_bundle()
        tokens = torch.randint(0, vocab, (600,), device="cuda", dtype=torch.int64)

        with (
            tempfile.TemporaryDirectory() as ckpt,
            tempfile.TemporaryDirectory() as shmdir,
        ):
            weight_map = {}
            for j, tbl in enumerate(tables):
                fname = f"oe{j}.safetensors"
                save_file(
                    {f"model.oe_embed_tokens{j}.weight": tbl}, os.path.join(ckpt, fname)
                )
                weight_map[f"model.oe_embed_tokens{j}.weight"] = fname
            with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": weight_map}, f)
            cfg.ckpt_path = ckpt

            # Seed an unreferenced orphan dir to verify startup sweep cleans it.
            orphan = os.path.join(shmdir, "longcat_oe_deadbeef00000000")
            os.makedirs(orphan, exist_ok=True)
            open(os.path.join(orphan, "live.lock"), "w").close()

            writer = FusedOverEmbedding(
                cfg, pc, weights, oe_quant_mode="int8", shm_dir=shmdir
            )
            out_w = writer(tokens)
            self.assertFalse(os.path.exists(orphan), "startup orphan sweep failed")
            root = writer._oe_shm_root()
            self.assertIsNotNone(root)
            assert root is not None
            for fname in (
                "READY",
                "meta.json",
                "live.lock",
                "table0.bin",
                "scales0.bin",
                f"table{n_grams - 1}.bin",
            ):
                self.assertTrue(os.path.exists(os.path.join(root, fname)))
            self.assertTrue(writer._shm_written)

            # Sibling reader maps purely from shm without reading safetensors.
            reader = FusedOverEmbedding(
                cfg, pc, weights, oe_quant_mode="int8", shm_dir=shmdir
            )
            with mock.patch.object(
                reader,
                "_load_cpu_oe_tables",
                side_effect=AssertionError("reader should map from shm"),
            ):
                out_r = reader(tokens)
            self.assertTrue(reader._tables_from_shm)
            self.assertTrue(torch.equal(out_r, out_w))
            if _device_pageable_memory_access():
                self.assertTrue(reader.uva_enabled)

            # Ref-counting: closing writer while reader holds live.lock keeps shm intact.
            writer.close()
            self.assertTrue(os.path.isdir(root))
            self.assertEqual(_sweep_orphan_shm_dirs(shmdir), 0)

            # Closing the final holder (reader) removes the shm directory completely.
            reader.close()
            self.assertFalse(os.path.exists(root))

            # Modifying checkpoint changes (st_mtime_ns, st_size) fingerprint.
            probe1 = FusedOverEmbedding(
                cfg, pc, weights, oe_quant_mode="int8", shm_dir=shmdir
            )
            root_before = probe1._oe_shm_root()
            save_file(
                {"model.oe_embed_tokens0.weight": tables[0] * 2.0},
                os.path.join(ckpt, "oe0.safetensors"),
            )
            probe2 = FusedOverEmbedding(
                cfg, pc, weights, oe_quant_mode="int8", shm_dir=shmdir
            )
            root_after = probe2._oe_shm_root()
            self.assertNotEqual(root_before, root_after)
            probe1.close()
            probe2.close()

    def test_vit_triton_varlen_attn_and_video_embedding(self) -> None:
        seg_lens = [12, 37, 196, 65, 310]
        total = sum(seg_lens)
        num_heads, head_dim = 16, 64
        cu = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seg_lens), dim=0).tolist()),
            device="cuda",
            dtype=torch.int32,
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            q = torch.randn((total, num_heads, head_dim), device="cuda", dtype=dtype)
            k = torch.randn((total, num_heads, head_dim), device="cuda", dtype=dtype)
            v = torch.randn((total, num_heads, head_dim), device="cuda", dtype=dtype)

            torch.cuda.synchronize()
            prev_sync_mode = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                out_tri = _triton_varlen_bidirectional_attn(q, k, v, cu)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync_mode)

            outs_ref = []
            start = 0
            for slen in seg_lens:
                end = start + slen
                seg_out = F.scaled_dot_product_attention(
                    q[start:end].transpose(0, 1).unsqueeze(0).float(),
                    k[start:end].transpose(0, 1).unsqueeze(0).float(),
                    v[start:end].transpose(0, 1).unsqueeze(0).float(),
                    is_causal=False,
                )
                outs_ref.append(seg_out.squeeze(0).transpose(0, 1).to(dtype))
                start = end
            out_ref = torch.cat(outs_ref, dim=0)
            rtol, atol = (1e-2, 2e-2) if dtype != torch.float32 else (1e-4, 1e-4)
            torch.testing.assert_close(out_tri, out_ref, rtol=rtol, atol=atol)

        proc = LongcatImageProcessor(
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=2,
            min_pixels=28 * 28,
            max_pixels=56 * 56,
        )
        frames = [Image.new("RGB", (56, 56), color=(i * 40, 20, 80)) for i in range(3)]
        pix, thw, n_tok = proc.process_video(frames)
        self.assertEqual(tuple(thw[0].tolist()), (2, 4, 4))
        self.assertEqual(n_tok, 2 * (4 // 2) * (4 // 2))

        mm_params = types.SimpleNamespace(
            config={
                "hidden_size": 128,
                "rms_norm_eps": 1e-5,
                "vision_config": {
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "out_hidden_size": 256,
                    "depth": 2,
                    "num_heads": 4,
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "min_pixels": 28 * 28,
                    "max_pixels": 56 * 56,
                    "fullatt_block_indexes": [1],
                    "window_size": 56,
                },
                "quantizer_config": {
                    "depth": 4,
                    "codebook_size": 32,
                    "codebook_dim": 256,
                    "in_channels": 256,
                },
                "bridge_config": {"intermediate_size": 128},
            }
        )
        mm_emb = LongcatVLImageEmbedding(mm_params)
        mm_emb.vision_tower.to(device="cuda", dtype=torch.bfloat16).eval()
        torch.nn.init.normal_(mm_emb.vision_tower.quantizer.codebook.embed, std=0.02)
        mm_emb.visual_embedding_bridge.to(device="cuda", dtype=torch.bfloat16).eval()
        pix_cuda = pix.to(device="cuda", dtype=torch.bfloat16)
        thw_cuda = thw.to(device="cuda")
        enc_tri, win_tri = mm_emb.vision_tower.encoder(
            pix_cuda, thw_cuda, use_fused=True
        )
        enc_ref, win_ref = mm_emb.vision_tower.encoder(
            pix_cuda, thw_cuda, use_fused=False
        )
        self.assertTrue(torch.equal(win_tri, win_ref))
        torch.testing.assert_close(enc_tri, enc_ref, rtol=2e-2, atol=4e-2)

        embs_tri = mm_emb.video_embedding([frames])
        self.assertEqual(len(embs_tri), 1)
        self.assertEqual(embs_tri[0].shape, (n_tok, 128))
        self.assertTrue(torch.isfinite(embs_tri[0]).all())
        self.assertIs(mm_emb.video_processor, mm_emb.image_processor)

    def test_video_processor_uses_video_config_bounds(self) -> None:
        mm_params = types.SimpleNamespace(
            config={
                "hidden_size": 128,
                "rms_norm_eps": 1e-5,
                "vision_config": {
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "out_hidden_size": 256,
                    "depth": 2,
                    "num_heads": 4,
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "min_pixels": 50176,
                    "max_pixels": 3211264,
                    "fullatt_block_indexes": [1],
                    "window_size": 112,
                },
                "video_config": {
                    "min_pixels": 100352,
                    "max_pixels": 150528,
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                },
                "quantizer_config": {
                    "depth": 4,
                    "codebook_size": 32,
                    "codebook_dim": 256,
                    "in_channels": 256,
                },
                "bridge_config": {"intermediate_size": 128},
            }
        )
        mm_emb = LongcatVLImageEmbedding(mm_params)
        self.assertIsNot(mm_emb.video_processor, mm_emb.image_processor)
        self.assertEqual(mm_emb.image_processor.max_pixels, 3211264)
        self.assertEqual(mm_emb.video_processor.min_pixels, 100352)
        self.assertEqual(mm_emb.video_processor.max_pixels, 150528)

        frames_16 = [Image.new("RGB", (1656, 1076), color=(30, 60, 90))] * 16
        _, vid_thw, vid_tok = mm_emb.video_processor.process_video(frames_16)
        self.assertEqual(vid_thw.tolist(), [[8, 22, 34]])
        self.assertEqual(vid_tok, 1496)

        _, img_thw, img_tok = mm_emb.image_processor.process_image(frames_16[0])
        self.assertEqual(img_thw.tolist(), [[1, 76, 118]])
        self.assertEqual(img_tok, (76 // 2) * (118 // 2))

        mm_emb.vision_tower.to(device="cuda", dtype=torch.bfloat16).eval()
        torch.nn.init.normal_(mm_emb.vision_tower.quantizer.codebook.embed, std=0.02)
        mm_emb.visual_embedding_bridge.to(device="cuda", dtype=torch.bfloat16).eval()
        batched = mm_emb.batched_embedding(
            [frames_16, frames_16[0]],
            [MMUrlType.VIDEO, MMUrlType.IMAGE],
        )
        self.assertEqual(
            [emb.shape for emb, _ in batched],
            [(vid_tok, 128), (img_tok, 128)],
        )
        self.assertTrue(all(torch.isfinite(emb).all() for emb, _ in batched))

    def test_fused_split_qk_rmsnorm_strided_and_scales(self) -> None:
        torch.manual_seed(11)
        m_tokens, q_lora_rank, kv_lora_rank, qk_rope_head_dim = 19, 1536, 512, 64
        total_dim = q_lora_rank + kv_lora_rank + qk_rope_head_dim
        eps, q_scale, kv_scale = 1e-5, 1.35, 0.75

        backing = (
            torch.randn(
                m_tokens * 2, total_dim + 128, device="cuda", dtype=torch.bfloat16
            )
            * 0.5
        )
        fused_qkv = backing[::2, :total_dim]
        self.assertFalse(fused_qkv.is_contiguous())
        q_w = torch.rand(q_lora_rank, device="cuda", dtype=torch.bfloat16) + 0.5
        kv_w = torch.rand(kv_lora_rank, device="cuda", dtype=torch.bfloat16) + 0.5

        q_ref, qu_ref, kv_ref, kpe_ref = _eager_split_qk_rmsnorm(
            fused_qkv,
            q_w,
            kv_w,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim,
            eps,
            q_scale,
            kv_scale,
            True,
        )
        q_out, qu_none, kv_out, kpe_out = fused_split_qk_rmsnorm(
            fused_qkv,
            q_w,
            kv_w,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim,
            eps=eps,
            q_scale=q_scale,
            kv_scale=kv_scale,
            return_unscaled_q=False,
        )
        self.assertIsNone(qu_none)
        self.assertLessEqual((q_out.float() - q_ref.float()).abs().max().item(), 2e-2)
        self.assertLessEqual((kv_out.float() - kv_ref.float()).abs().max().item(), 2e-2)
        self.assertEqual((kpe_out.float() - kpe_ref.float()).abs().max().item(), 0.0)

        q_out2, qu_out2, kv_out2, kpe_out2 = fused_split_qk_rmsnorm(
            fused_qkv,
            q_w,
            kv_w,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim,
            eps=eps,
            q_scale=q_scale,
            kv_scale=kv_scale,
            return_unscaled_q=True,
        )
        assert qu_out2 is not None and qu_ref is not None
        self.assertLessEqual((q_out2.float() - q_ref.float()).abs().max().item(), 2e-2)
        self.assertLessEqual(
            (qu_out2.float() - qu_ref.float()).abs().max().item(), 2e-2
        )
        self.assertLessEqual(
            (kv_out2.float() - kv_ref.float()).abs().max().item(), 2e-2
        )

    def test_moe_align_block_size_sentinel_safety(self) -> None:
        from rtp_llm.models_py.triton_kernels.moe.fused_moe_kernel import (
            moe_align_block_size_torch,
        )

        torch.manual_seed(11)
        num_experts, top_k = 32, 12
        for t_tokens in (1, 5, 33):
            ids = torch.randint(0, num_experts, (t_tokens, top_k), dtype=torch.int64)
            ids[:, :8] = -1
            topk_ids = ids.to(device="cuda", dtype=torch.int32)
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_block_size_torch(
                    topk_ids, block_size=16, num_experts=num_experts
                )
            )
            num_valid = t_tokens * top_k
            self.assertTrue(
                ((sorted_token_ids >= 0) & (sorted_token_ids <= num_valid)).all()
            )
            padded_count = int(num_tokens_post_padded.item())
            self.assertEqual(padded_count % 16, 0)
            self.assertTrue(((expert_ids >= 0) & (expert_ids <= num_experts)).all())

    def test_executor_type_values_distinct(self) -> None:
        from rtp_llm.models_py.modules.factory.fused_moe.defs.type import ExecutorType

        values = [member.value for member in ExecutorType]
        self.assertEqual(len(values), len(set(values)))

    @staticmethod
    def _make_scmoe_test_cfg(
        hidden: int = 128, n_routed: int = 64, n_zero: int = 16, top_k: int = 12
    ):
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.utils.model_weight import W

        total_experts = n_routed + n_zero
        cfg = ModelConfig()
        cfg.expert_num = n_routed
        cfg.moe_k = top_k
        cfg.moe_topk_group = 1
        cfg.hidden_size = hidden
        cfg.moe_inter_size = 256
        cfg.inter_size = 256
        cfg.moe_style = 1
        cfg.routed_scaling_factor = 9.0
        cfg.quant_config = None
        cfg.longcat_extra_config = {
            "zero_expert_num": n_zero,
            "zero_expert_type": "identity",
        }
        weights = {
            W.moe_gate: torch.randn(
                (hidden, total_experts), device="cuda", dtype=torch.float32
            )
            * 0.2,
            W.e_score_correction_b: torch.randn(
                (total_experts,), device="cuda", dtype=torch.float32
            )
            * 0.1,
        }
        return cfg, weights

    def test_scmoe_zero_sentinel_matches_executor_type(self) -> None:
        from rtp_llm.models_py.modules.factory import FusedMoeFactory
        from rtp_llm.models_py.modules.factory.fused_moe.defs.type import (
            ExecutorType,
            RouterType,
        )
        from rtp_llm.models_py.modules.longcat.scmoe_layer import LongCatScMoE
        from rtp_llm.ops import MoeConfig

        torch.manual_seed(71)
        cfg, weights = self._make_scmoe_test_cfg()

        class _FakeFusedMoe:
            def __init__(self, exec_type: ExecutorType) -> None:
                self.fused_experts = types.SimpleNamespace(
                    executor_type=lambda: exec_type
                )
                self.router = types.SimpleNamespace(
                    tp_collective_size=1,
                    MAX_SUPPORTED_TOPK=0,
                    max_dispatch_tokens_per_rank=0,
                    router_type=lambda: RouterType.PURE_TP,
                )
                self.topk_ids_dtype = torch.int32

        def _build(par_cfg: ParallelismConfig, exec_type: ExecutorType):
            with mock.patch.object(
                FusedMoeFactory,
                "create_fused_moe",
                return_value=_FakeFusedMoe(exec_type),
            ):
                return LongCatScMoE(
                    config=cfg,
                    parallelism_config=par_cfg,
                    weights=weights,
                    moe_config=MoeConfig(),
                )

        par1 = ParallelismConfig()
        par1.tp_size = par1.dp_size = par1.ep_size = par1.world_size = 1
        self.assertEqual(_build(par1, ExecutorType.FUSED_MOE).zero_id_sentinel, 0)
        self.assertEqual(
            _build(par1, ExecutorType.DEEPGEMM_MASKED).zero_id_sentinel, -1
        )
        par8 = ParallelismConfig()
        par8.tp_size = 1
        par8.dp_size = par8.ep_size = par8.world_size = 8
        self.assertEqual(_build(par8, ExecutorType.FUSED_MOE).zero_id_sentinel, -1)

    def test_fused_longcat_router_pad_topk_to(self) -> None:
        torch.manual_seed(37)
        t_tokens, n_routed, n_zero, top_k = 65, 768, 128, 12
        logits = torch.randn(
            t_tokens, n_routed + n_zero, device="cuda", dtype=torch.float32
        )
        bias = torch.randn(n_routed + n_zero, device="cuda", dtype=torch.float32) * 0.1

        w_unpad, ids_unpad, z_unpad = fused_longcat_router(
            logits,
            e_score_correction_bias=bias,
            top_k=top_k,
            n_routed_experts=n_routed,
            zero_expert_num=n_zero,
            routed_scaling_factor=9.0,
            zero_id_sentinel=-1,
            zero_expert_type="identity",
            out_ids_dtype=torch.int32,
            use_routing_flash=False,
        )
        w_ref = F.pad(w_unpad, (0, 16 - top_k), value=0.0)
        ids_ref = F.pad(ids_unpad, (0, 16 - top_k), value=-1)

        w_pad, ids_pad, z_pad = fused_longcat_router(
            logits,
            e_score_correction_bias=bias,
            top_k=top_k,
            n_routed_experts=n_routed,
            zero_expert_num=n_zero,
            routed_scaling_factor=9.0,
            zero_id_sentinel=-1,
            zero_expert_type="identity",
            out_ids_dtype=torch.int32,
            pad_topk_to=16,
        )
        self.assertTrue(torch.equal(ids_pad, ids_ref))
        self.assertTrue(torch.equal(w_pad, w_ref))
        self.assertTrue(torch.equal(z_pad, z_unpad))

    def test_oe_quantize_and_lookup_int8_fp8(self) -> None:
        torch.manual_seed(41)
        vocab, oe_dim = 1024, 64
        tbl = torch.randn(vocab, oe_dim, device="cuda", dtype=torch.bfloat16) * 0.05
        ids = torch.randint(0, vocab, (257,), device="cuda", dtype=torch.int64)
        ref = F.embedding(ids, tbl).float()
        ref_rms = torch.sqrt(torch.mean(ref.pow(2))).item()

        for mode, max_rel_rmse in (("int8", 0.02), ("fp8", 0.08)):
            q_tbl, scales = quantize_oe_table(tbl, mode)
            out = lookup_quantized_oe(ids, q_tbl, scales, torch.bfloat16)
            self.assertEqual(out.shape, (257, oe_dim))
            out_f = out.float()
            global_cos = F.cosine_similarity(
                out_f.reshape(-1), ref.reshape(-1), dim=0
            ).item()
            rmse = torch.sqrt(F.mse_loss(out_f, ref)).item()
            self.assertGreater(global_cos, 0.999)
            self.assertLess(rmse / ref_rms, max_rel_rmse)

    def test_vit_grid_cache_flash_attn_and_gif_video_preprocess(self) -> None:
        torch.manual_seed(53)
        try:
            flash_default = torch.ops.aten._flash_attention_forward.default
        except AttributeError:
            flash_default = None

        class _FlashAttnSDPAMode(TorchDispatchMode):
            def __init__(self, emulate_sdpa: bool) -> None:
                super().__init__()
                self.emulate_sdpa = emulate_sdpa
                self.flash_calls = 0

            def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
                kwargs = kwargs or {}
                if flash_default is not None and func == flash_default:
                    self.flash_calls += 1
                    if not self.emulate_sdpa:
                        return func(*args, **kwargs)
                    q, k, v = args[0], args[1], args[2]
                    cum_q, cum_k = args[3], args[4]
                    is_causal = bool(args[8])
                    scale = kwargs["scale"] if "scale" in kwargs else None
                    out = torch.empty_like(q)
                    if cum_q is not None and cum_k is not None:
                        cq, ck = cum_q.tolist(), cum_k.tolist()
                        for i in range(len(cq) - 1):
                            qs, qe, ks, ke = cq[i], cq[i + 1], ck[i], ck[i + 1]
                            oi = F.scaled_dot_product_attention(
                                q[qs:qe].transpose(0, 1).unsqueeze(0),
                                k[ks:ke].transpose(0, 1).unsqueeze(0),
                                v[ks:ke].transpose(0, 1).unsqueeze(0),
                                is_causal=is_causal,
                                scale=scale,
                            )
                            out[qs:qe] = oi.squeeze(0).transpose(0, 1)
                    dummy = torch.empty((0,), device=q.device, dtype=torch.float32)
                    rng = torch.empty((0,), device=q.device, dtype=torch.uint8)
                    return out, dummy, rng, rng, dummy
                return func(*args, **kwargs)

        vision_cfg = {
            "hidden_size": 128,
            "depth": 2,
            "num_heads": 4,
            "intermediate_size": 256,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "window_size": 56,
            "fullatt_block_indexes": [1],
            "out_hidden_size": 256,
            "bridge_intermediate_size": 512,
            "min_pixels": 3136,
            "max_pixels": 25088,
        }
        encoder = LongcatVisionEncoder(vision_cfg).to(
            device="cuda", dtype=torch.bfloat16
        )
        encoder.eval()

        grid_thw = torch.tensor(
            [[1, 4, 4], [2, 4, 4]], device="cuda", dtype=torch.int32
        )
        seq_len = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
        patch_dim = 3 * 2 * 14 * 14
        pixel_values = (
            torch.randn(seq_len, patch_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        )

        with torch.no_grad():
            with _FlashAttnSDPAMode(emulate_sdpa=False) as mode1:
                out1, win1 = encoder(pixel_values, grid_thw)
            self.assertGreater(mode1.flash_calls, 0)
            self.assertEqual(len(encoder._grid_cache), 1)
            with _FlashAttnSDPAMode(emulate_sdpa=True):
                out_sdpa, win_sdpa = encoder(pixel_values, grid_thw)
            self.assertTrue(torch.equal(win1, win_sdpa))
            self.assertLessEqual(
                (out1.float() - out_sdpa.float()).abs().max().item(), 2e-2
            )

        gif_frames = [
            Image.new(
                "RGB", (56, 56), color=(40 * idx + 20, 180 - 30 * idx, 70 + 35 * idx)
            )
            for idx in range(4)
        ]
        buf = io.BytesIO()
        gif_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=100,
            loop=0,
        )
        data_url = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
        full_cfg = {
            "hidden_size": 256,
            "vision_config": vision_cfg,
            "quantizer_config": {
                "depth": 4,
                "codebook_size": 64,
                "codebook_dim": 256,
                "in_channels": 256,
                "quant_conv": True,
            },
            "bridge_config": {"intermediate_size": 512, "hidden_size": 256},
        }
        mm_emb = LongcatVLImageEmbedding(types.SimpleNamespace(config=full_cfg))
        mm_emb.vision_tower = mm_emb.vision_tower.to(
            device="cuda", dtype=torch.bfloat16
        )
        mm_emb.vision_tower.quantizer.codebook.embed.data.normal_(std=0.05)
        mm_emb.visual_embedding_bridge = mm_emb.visual_embedding_bridge.to(
            device="cuda", dtype=torch.bfloat16
        )
        default_mm_cfg = MMPreprocessConfig(
            width=-1,
            height=-1,
            min_pixels=-1,
            max_pixels=-1,
            fps=-1,
            min_frames=-1,
            max_frames=-1,
            crop_positions=[],
            mm_timeout_ms=30000,
        )
        mm_input = MultimodalInput(
            data_url, MMUrlType.VIDEO, torch.empty(0), default_mm_cfg
        )
        frames_out = mm_emb.preprocess_input([mm_input], VitConfig())
        self.assertEqual(len(frames_out), 4)
        with torch.no_grad():
            emb_res = mm_emb.embedding(frames_out)
        match emb_res:
            case (emb_tensor, *_):
                video_embedding = emb_tensor
            case _:
                video_embedding = emb_res
        self.assertEqual(video_embedding.shape, (8, 256))

    def test_scmoe_low_latency_topk_slice_and_token_chunking(self) -> None:
        from rtp_llm.models_py.modules.factory import FusedMoeFactory
        from rtp_llm.models_py.modules.factory.fused_moe.defs.type import (
            ExecutorType,
            RouterType,
        )
        from rtp_llm.models_py.modules.longcat.scmoe_layer import LongCatScMoE
        from rtp_llm.ops import MoeConfig

        torch.manual_seed(61)
        hidden, n_routed, n_zero, top_k = 128, 64, 16, 12
        cfg, weights = self._make_scmoe_test_cfg(
            hidden=hidden, n_routed=n_routed, n_zero=n_zero, top_k=top_k
        )
        par_cfg = ParallelismConfig()
        par_cfg.tp_size = 1
        par_cfg.dp_size = par_cfg.ep_size = par_cfg.world_size = 8
        expert_scales = (
            torch.arange(1, n_routed + 1, device="cuda", dtype=torch.float32) * 0.01
        )
        recorded_calls: list[tuple[int, int]] = []

        def _fake_routed_sum(h, tw, ti):
            if h.shape[0] == 0:
                return h.clone()
            valid = ti >= 0
            safe_ids = ti.clamp(min=0, max=n_routed - 1)
            scale = torch.where(valid, tw.float() * expert_scales[safe_ids], 0.0).sum(
                dim=-1, keepdim=True
            )
            return (h.float() * scale).to(h.dtype)

        class _FakeFusedMoe:
            router = types.SimpleNamespace(
                tp_collective_size=1,
                MAX_SUPPORTED_TOPK=11,
                max_dispatch_tokens_per_rank=8,
                router_type=lambda: RouterType.DEEPEP_LOW_LATENCY,
            )
            fused_experts = types.SimpleNamespace(
                executor_type=lambda: ExecutorType.DEEPGEMM_MASKED
            )
            topk_ids_dtype = torch.int64

            def __call__(
                self, *, hidden_states, topk_weights, topk_ids, activation="SiGLU"
            ):
                recorded_calls.append(
                    (int(hidden_states.shape[0]), int(topk_ids.shape[1]))
                )
                assert activation == "SiGLU"
                assert int(hidden_states.shape[0]) <= 8
                assert 0 < int(topk_ids.shape[1]) <= 11
                return _fake_routed_sum(hidden_states, topk_weights, topk_ids)

        with mock.patch.object(
            FusedMoeFactory, "create_fused_moe", return_value=_FakeFusedMoe()
        ):
            scmoe = LongCatScMoE(
                config=cfg,
                parallelism_config=par_cfg,
                weights=weights,
                moe_config=MoeConfig(),
                enable_cuda_graph=True,
            )

        self.assertEqual(scmoe._topk_slices, ((0, 6), (6, 12)))
        self.assertEqual(scmoe.ll_max_tokens, 8)
        h_in = torch.randn((19, hidden), device="cuda", dtype=torch.float32)
        out_chunked = scmoe(h_in, moe_token_chunks=3)
        self.assertEqual(
            recorded_calls, [(8, 6), (8, 6), (8, 6), (8, 6), (3, 6), (3, 6)]
        )
        logits = fused_router_linear_fp32(h_in, scmoe.gate_weight_t)
        tw_ref, ti_ref, zs_ref = fused_longcat_router(
            logits=logits,
            e_score_correction_bias=scmoe.e_score_correction_bias,
            top_k=top_k,
            n_routed_experts=n_routed,
            zero_expert_num=n_zero,
            routed_scaling_factor=9.0,
            zero_id_sentinel=-1,
            zero_expert_type="identity",
            out_ids_dtype=torch.int64,
        )
        out_ref = fused_zero_expert_residual(
            _fake_routed_sum(h_in, tw_ref, ti_ref), h_in, zs_ref
        )
        torch.testing.assert_close(out_chunked, out_ref, atol=1e-5, rtol=1e-5)

        recorded_calls.clear()
        empty_out = scmoe(h_in[:0], moe_token_chunks=3)
        self.assertEqual(empty_out.shape, (0, hidden))
        self.assertEqual(recorded_calls, [(0, 6)] * 6)

    def test_sparse_mla_triton_bf16_fp8_parity_and_cudagraph(self) -> None:
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            _FLASH_MLA_AVAILABLE,
        )
        from rtp_llm.models_py.triton_kernels.sparse_mla.triton_sparse_mla_fwd import (
            _torch_sparse_mla_ref,
            is_flash_mla_gpu_supported,
            triton_sparse_mla_bf16_fwd,
            triton_sparse_mla_fp8_ds_fwd,
        )
        from rtp_llm.ops.compute_ops import concat_and_cache_mla

        sm_scale = 576**-0.5
        for topk in (128, 2048):
            num_tokens = 3 if topk == 128 else 2
            num_slots = 4096
            q = torch.randn((num_tokens, 64, 576), device="cuda", dtype=torch.bfloat16)
            kv_c = torch.randn((num_slots, 512), device="cuda", dtype=torch.bfloat16)
            k_pe = torch.randn((num_slots, 64), device="cuda", dtype=torch.bfloat16)
            kv_bf16 = torch.cat([kv_c, k_pe], dim=-1).view(num_slots, 1, 576)

            idx_rows = []
            for t in range(num_tokens):
                if t == num_tokens - 1 and topk == 128:
                    idx_rows.append(
                        torch.full((topk,), -1, device="cuda", dtype=torch.int32)
                    )
                else:
                    valid_cnt = 73 if topk == 128 else 1537
                    row = torch.full((topk,), -1, device="cuda", dtype=torch.int32)
                    row[:valid_cnt] = torch.randperm(
                        num_slots, device="cuda", dtype=torch.int32
                    )[:valid_cnt]
                    idx_rows.append(row)
            global_idx = torch.stack(idx_rows, dim=0).unsqueeze(1).contiguous()

            out_tri_bf16 = triton_sparse_mla_bf16_fwd(
                q, kv_bf16, global_idx, sm_scale, d_v=512
            )
            ref_bf16 = _torch_sparse_mla_ref(
                q, kv_bf16.view(-1, 576), global_idx[:, 0, :], sm_scale, d_v=512
            )
            self.assertFalse(torch.isnan(out_tri_bf16).any().item())
            active = slice(0, num_tokens - 1) if topk == 128 else slice(0, num_tokens)
            if topk == 128:
                self.assertEqual(out_tri_bf16[-1].abs().max().item(), 0.0)
            cos_bf16 = F.cosine_similarity(
                out_tri_bf16[active].float().flatten(),
                ref_bf16[active].float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos_bf16, 0.9999)

            if _FLASH_MLA_AVAILABLE and is_flash_mla_gpu_supported():
                from rtp_llm.models_py.utils.flash_mla_legacy import (
                    flash_mla_sparse_fwd,
                )

                out_fm, _, _ = flash_mla_sparse_fwd(
                    q, kv_bf16, global_idx, sm_scale, d_v=512
                )
                cos_fm = F.cosine_similarity(
                    out_tri_bf16[active].float().flatten(),
                    out_fm[active].float().flatten(),
                    dim=0,
                ).item()
                self.assertGreater(cos_fm, 0.9999)

            kv_fp8 = torch.zeros((64, 64, 656), device="cuda", dtype=torch.uint8)
            slots = torch.arange(num_slots, device="cuda", dtype=torch.int64)
            concat_and_cache_mla(
                kv_c,
                k_pe,
                kv_fp8,
                slots,
                "fp8_ds_mla",
                torch.tensor(1.0, device="cuda", dtype=torch.float32),
            )
            out_tri_fp8 = triton_sparse_mla_fp8_ds_fwd(
                q, kv_fp8.view(-1, 1, 656), global_idx, sm_scale, d_v=512
            )
            self.assertFalse(torch.isnan(out_tri_fp8).any().item())
            kv_u8_flat = kv_fp8.view(-1, 656)
            dq_nope = torch.empty((num_slots, 512), device="cuda", dtype=torch.float32)
            s_view = kv_u8_flat[:, 512:528].contiguous().view(torch.float32)
            fp8_view = kv_u8_flat[:, :512].contiguous().view(torch.float8_e4m3fn)
            for ti in range(4):
                dq_nope[:, ti * 128 : (ti + 1) * 128] = (
                    fp8_view[:, ti * 128 : (ti + 1) * 128].float()
                    * s_view[:, ti : ti + 1]
                )
            dq_pe = kv_u8_flat[:, 528:656].contiguous().view(torch.bfloat16).float()
            ref_fp8 = _torch_sparse_mla_ref(
                q,
                torch.cat([dq_nope, dq_pe], dim=-1),
                global_idx[:, 0, :],
                sm_scale,
                d_v=512,
            )
            cos_fp8 = F.cosine_similarity(
                out_tri_fp8[active].float().flatten(),
                ref_fp8[active].float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos_fp8, 0.9999)

        q_g = torch.randn((2, 64, 576), device="cuda", dtype=torch.bfloat16)
        kv_g_c = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16)
        kv_g_pe = torch.randn((256, 64), device="cuda", dtype=torch.bfloat16)
        kv_g_bf16 = torch.cat([kv_g_c, kv_g_pe], dim=-1).view(256, 1, 576)
        kv_g_fp8 = torch.zeros((4, 64, 656), device="cuda", dtype=torch.uint8)
        concat_and_cache_mla(
            kv_g_c,
            kv_g_pe,
            kv_g_fp8,
            torch.arange(256, device="cuda", dtype=torch.int64),
            "fp8_ds_mla",
            torch.tensor(1.0, device="cuda", dtype=torch.float32),
        )
        idx_g = (
            torch.arange(128, device="cuda", dtype=torch.int32)
            .view(1, 1, 128)
            .repeat(2, 1, 1)
        )
        eager_bf16 = triton_sparse_mla_bf16_fwd(
            q_g, kv_g_bf16, idx_g, sm_scale, d_v=512
        )
        eager_fp8 = triton_sparse_mla_fp8_ds_fwd(
            q_g, kv_g_fp8.view(-1, 1, 656), idx_g, sm_scale, d_v=512
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap_bf16 = triton_sparse_mla_bf16_fwd(
                q_g, kv_g_bf16, idx_g, sm_scale, d_v=512
            )
            cap_fp8 = triton_sparse_mla_fp8_ds_fwd(
                q_g, kv_g_fp8.view(-1, 1, 656), idx_g, sm_scale, d_v=512
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cap_bf16, eager_bf16))
        self.assertTrue(torch.equal(cap_fp8, eager_fp8))

    def test_fused_quantize_k_rows_and_gather_full_k_fp8_parity_and_cudagraph(
        self,
    ) -> None:
        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            INDEXER_ENTRY_BYTES,
            _eager_gather_full_k_fp8,
            _eager_quantize_k_rows,
            gather_full_k_fp8,
            quantize_k_into_cache,
            quantize_k_rows,
        )

        torch.manual_seed(109)
        dev = torch.device("cuda")

        # 1. Single-pass Triton quantize_k_rows parity across shapes, edges, and strides
        for t_rows in (0, 1, 7, 16, 17, 256, 4096):
            k = (torch.randn((t_rows, 128), device=dev, dtype=torch.float32) * 3.0).to(
                torch.bfloat16
            )
            if t_rows >= 4:
                k[0].zero_()
                k[1].fill_(1e4)
                k[2].fill_(-1e4)
            fp8_tri, sc_tri = quantize_k_rows(k)
            fp8_ref, sc_ref = _eager_quantize_k_rows(k)
            self.assertEqual(fp8_tri.dtype, torch.float8_e4m3fn)
            self.assertEqual(sc_tri.dtype, torch.float32)
            self.assertEqual(fp8_tri.shape, (t_rows, 128))
            self.assertEqual(sc_tri.shape, (t_rows,))
            if t_rows > 0:
                self.assertTrue(
                    torch.equal(fp8_tri.view(torch.uint8), fp8_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(sc_tri, sc_ref))

        # Non-contiguous row stride (stride(-1) == 1)
        k_wide = torch.randn((32, 192), device=dev, dtype=torch.bfloat16)[:, :128]
        fp8_s, sc_s = quantize_k_rows(k_wide)
        fp8_sr, sc_sr = _eager_quantize_k_rows(k_wide)
        self.assertTrue(torch.equal(fp8_s.view(torch.uint8), fp8_sr.view(torch.uint8)))
        self.assertTrue(torch.equal(sc_s, sc_sr))

        # 2. Coalesced Triton gather_full_k_fp8 parity (including empty reqs & sub_bs < eng_bs)
        for sub_bs, eng_bs in ((128, 128), (128, 256), (64, 256)):
            num_eng_blocks = 40
            reps = eng_bs // sub_bs
            total_slots = num_eng_blocks * eng_bs
            k_all = (
                torch.randn((total_slots, 128), device=dev, dtype=torch.float32) * 0.5
            ).to(torch.bfloat16)
            packed = torch.zeros(
                (num_eng_blocks * reps, sub_bs, INDEXER_ENTRY_BYTES),
                device=dev,
                dtype=torch.uint8,
            )
            quantize_k_into_cache(
                k_all, torch.arange(total_slots, device=dev, dtype=torch.int64), packed
            )
            # Include empty requests to verify searchsorted right=True boundary parity.
            cu = torch.tensor([0, 0, 50, 50, 310, 620], device=dev, dtype=torch.int32)
            total_kv = int(cu[-1].item())
            num_reqs = int(cu.numel()) - 1
            max_blks = 4
            bt = torch.full((num_reqs, max_blks), -1, device=dev, dtype=torch.int32)
            bt[1, :1] = torch.tensor([3], device=dev, dtype=torch.int32)
            bt[3, :3] = torch.tensor([7, 2, 13], device=dev, dtype=torch.int32)
            bt[4, :3] = torch.tensor([11, 5, 19], device=dev, dtype=torch.int32)

            gk_tri, gs_tri = gather_full_k_fp8(packed, bt, cu, total_kv, eng_bs)
            gk_ref, gs_ref = _eager_gather_full_k_fp8(packed, bt, cu, total_kv, eng_bs)
            self.assertTrue(
                torch.equal(gk_tri.view(torch.uint8), gk_ref.view(torch.uint8))
            )
            self.assertTrue(torch.equal(gs_tri, gs_ref))

            # Empty total_kv_len == 0
            ek, es = gather_full_k_fp8(packed, bt, cu, 0, eng_bs)
            self.assertEqual(ek.shape, (0, 128))
            self.assertEqual(es.shape, (0,))

        # 3. CUDA Graph capture + replay with live mutated inputs
        k_g = torch.randn((128, 128), device=dev, dtype=torch.bfloat16)
        _ = quantize_k_rows(k_g)
        _ = gather_full_k_fp8(packed, bt, cu, total_kv, 256)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            q_fp8_g, q_sc_g = quantize_k_rows(k_g)
            g_fp8_g, g_sc_g = gather_full_k_fp8(packed, bt, cu, total_kv, 256)

        k_g.normal_()
        bt[1, 0] = 9
        bt[4, 1] = 25
        g.replay()
        torch.cuda.synchronize()

        q_fp8_ref, q_sc_ref = _eager_quantize_k_rows(k_g)
        g_fp8_ref, g_sc_ref = _eager_gather_full_k_fp8(packed, bt, cu, total_kv, 256)
        self.assertTrue(
            torch.equal(q_fp8_g.view(torch.uint8), q_fp8_ref.view(torch.uint8))
        )
        self.assertTrue(torch.equal(q_sc_g, q_sc_ref))
        self.assertTrue(
            torch.equal(g_fp8_g.view(torch.uint8), g_fp8_ref.view(torch.uint8))
        )
        self.assertTrue(torch.equal(g_sc_g, g_sc_ref))

    def test_fused_scmoe_3way_add_with_zero_scale_parity_and_cudagraph(self) -> None:
        torch.manual_seed(113)
        dev = torch.device("cuda")
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for t_tokens, hidden in ((0, 512), (1, 512), (17, 4096), (256, 4096)):
                a = torch.randn((t_tokens, hidden), device=dev, dtype=dtype)
                b = torch.randn((t_tokens, hidden), device=dev, dtype=dtype)
                c = torch.randn((t_tokens, hidden), device=dev, dtype=dtype)
                u0 = torch.randn((t_tokens, hidden), device=dev, dtype=dtype)
                zs_2d = torch.rand((t_tokens, 1), device=dev, dtype=torch.bfloat16)
                zs_1d = zs_2d.squeeze(-1)

                out_2d = fused_scmoe_3way_add(a, b, c, zero_x=u0, zero_scale=zs_2d)
                out_1d = fused_scmoe_3way_add(a, b, c, zero_x=u0, zero_scale=zs_1d)
                ref = _eager_scmoe_3way_add(a, b, c, zero_x=u0, zero_scale=zs_2d)
                two_step = fused_scmoe_3way_add(
                    a, b, fused_zero_expert_residual(c, u0, zs_2d)
                )
                self.assertEqual(out_2d.shape, (t_tokens, hidden))
                self.assertEqual(out_2d.dtype, dtype)
                if t_tokens > 0:
                    rtol, atol = (
                        (1e-2, 2e-2) if dtype != torch.float32 else (1e-5, 1e-5)
                    )
                    torch.testing.assert_close(out_2d, ref, rtol=rtol, atol=atol)
                    self.assertTrue(torch.equal(out_2d, out_1d))
                    cos = F.cosine_similarity(
                        out_2d.float().flatten(), two_step.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.99995)

        # Non-contiguous strided inputs
        backing = torch.randn((32, 1024), device=dev, dtype=torch.bfloat16)
        a_nc = backing[::2, ::2]
        b_nc = backing[1::2, ::2]
        c_nc = backing[::2, 1::2]
        x_nc = backing[1::2, 1::2]
        zs_nc = torch.rand((16, 1), device=dev, dtype=torch.bfloat16)
        self.assertFalse(a_nc.is_contiguous())
        out_nc = fused_scmoe_3way_add(a_nc, b_nc, c_nc, zero_x=x_nc, zero_scale=zs_nc)
        ref_nc = _eager_scmoe_3way_add(a_nc, b_nc, c_nc, zero_x=x_nc, zero_scale=zs_nc)
        torch.testing.assert_close(out_nc, ref_nc, rtol=1e-2, atol=2e-2)

        # CUDA Graph capture + replay with mutated live inputs
        a_g = torch.randn((32, 4096), device=dev, dtype=torch.bfloat16)
        b_g = torch.randn((32, 4096), device=dev, dtype=torch.bfloat16)
        c_g = torch.randn((32, 4096), device=dev, dtype=torch.bfloat16)
        x_g = torch.randn((32, 4096), device=dev, dtype=torch.bfloat16)
        zs_g = torch.rand((32, 1), device=dev, dtype=torch.bfloat16)
        _ = fused_scmoe_3way_add(a_g, b_g, c_g, zero_x=x_g, zero_scale=zs_g)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = fused_scmoe_3way_add(a_g, b_g, c_g, zero_x=x_g, zero_scale=zs_g)

        a_g.normal_()
        b_g.normal_()
        c_g.normal_()
        x_g.normal_()
        zs_g.uniform_(0.0, 2.0)
        g.replay()
        torch.cuda.synchronize()
        ref_g = _eager_scmoe_3way_add(a_g, b_g, c_g, zero_x=x_g, zero_scale=zs_g)
        torch.testing.assert_close(out_g, ref_g, rtol=1e-2, atol=2e-2)

    def test_hoisted_indexer_shared_cache_and_zero_sync_prefill_meta(self) -> None:
        from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
            resolve_cp_max_kv_len,
            resolve_prefill_length_meta,
        )

        # 1. Host-CPU prefill length meta caching: zero CUDA syncs & computed once across 38 layers
        attn_inputs = types.SimpleNamespace(
            prefix_lengths=torch.tensor([0, 0, 0], dtype=torch.int32, device="cpu"),
            input_lengths=torch.tensor(
                [128, 512, 256], dtype=torch.int32, device="cpu"
            ),
            context_parallel_info=types.SimpleNamespace(
                prefill_actual_input_lengths_cpu=torch.tensor(
                    [128, 512, 256], dtype=torch.int32, device="cpu"
                ),
                prefill_prefix_lengths_cpu=torch.tensor(
                    [0, 64, 32], dtype=torch.int32, device="cpu"
                ),
            ),
        )
        cp_params = types.SimpleNamespace(
            cu_kv_seqlens_global=torch.tensor(
                [0, 128, 704, 992], dtype=torch.int32, device="cuda"
            )
        )
        shared_cache: dict = {}
        torch.cuda.synchronize()
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            for _ in range(38):
                has_pref, max_in = resolve_prefill_length_meta(
                    attn_inputs, fallback_max_input=999, shared_cache=shared_cache
                )
                cp_max = resolve_cp_max_kv_len(
                    attn_inputs, cp_params, shared_cache=shared_cache
                )
                self.assertFalse(has_pref)
                self.assertEqual(max_in, 512)
                self.assertEqual(cp_max, 576)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)

        # 2. FP8 paged + ragged shared_cache hoisting (38x -> 1x) + CUDA Graph replay
        try:
            import deep_gemm

            _ = deep_gemm.fp8_paged_mqa_logits
            _ = deep_gemm.fp8_mqa_logits
            has_dg = True
        except (ImportError, AttributeError):
            has_dg = False
        if not has_dg:
            return

        from rtp_llm.models_py.modules.longcat import _indexer_fp8_triton as idx_fp8

        torch.manual_seed(127)
        dev = torch.device("cuda")
        bsz, h_idx, d_idx, topk = 4, 16, 128, 128
        eng_bs, sub_bs, num_eng_blks = 256, 128, 32
        reps = eng_bs // sub_bs
        total_slots = num_eng_blks * eng_bs

        packed_layers = []
        for _ in range(4):
            k_l = (
                torch.randn((total_slots, d_idx), device=dev, dtype=torch.float32) * 0.5
            ).to(torch.bfloat16)
            p_l = torch.zeros(
                (num_eng_blks * reps, sub_bs, idx_fp8.INDEXER_ENTRY_BYTES),
                device=dev,
                dtype=torch.uint8,
            )
            idx_fp8.quantize_k_into_cache(
                k_l, torch.arange(total_slots, device=dev, dtype=torch.int64), p_l
            )
            packed_layers.append(p_l)

        kv_lens = torch.tensor([300, 600, 900, 1200], device=dev, dtype=torch.int32)
        bt = torch.arange(bsz * 6, device=dev, dtype=torch.int32).view(bsz, 6)
        qs = [
            idx_fp8.quantize_q_fold(
                torch.randn((bsz, h_idx, d_idx), device=dev, dtype=torch.bfloat16),
                torch.rand((bsz, h_idx), device=dev, dtype=torch.float32),
            )
            for _ in range(4)
        ]

        # Count _remap_block_table and _paged_schedule invocations across 4 layers: must be 1!
        layer_cache: dict = {}
        with (
            mock.patch.object(
                idx_fp8, "_remap_block_table", wraps=idx_fp8._remap_block_table
            ) as m_remap,
            mock.patch.object(
                idx_fp8, "_paged_schedule", wraps=idx_fp8._paged_schedule
            ) as m_sched,
        ):
            cached_outs = [
                idx_fp8.fp8_indexer_paged_score_topk(
                    qs[i][0],
                    qs[i][1],
                    packed_layers[i],
                    kv_lens,
                    bt,
                    topk,
                    engine_block_size=eng_bs,
                    valid_lengths=kv_lens,
                    shared_cache=layer_cache,
                )
                for i in range(4)
            ]
            self.assertEqual(m_remap.call_count, 1)
            self.assertEqual(m_sched.call_count, 1)

        uncached_outs = [
            idx_fp8.fp8_indexer_paged_score_topk(
                qs[i][0],
                qs[i][1],
                packed_layers[i],
                kv_lens,
                bt,
                topk,
                engine_block_size=eng_bs,
                valid_lengths=kv_lens,
                shared_cache=None,
            )
            for i in range(4)
        ]
        for o_c, o_u in zip(cached_outs, uncached_outs):
            self.assertTrue(torch.equal(o_c, o_u))

        # CUDA Graph capture of multi-layer hoisted forward + replay with live mutated kv_lens & bt
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_cache: dict = {}
            graph_outs = [
                idx_fp8.fp8_indexer_paged_score_topk(
                    qs[i][0],
                    qs[i][1],
                    packed_layers[i],
                    kv_lens,
                    bt,
                    topk,
                    is_cuda_graph=True,
                    engine_block_size=eng_bs,
                    valid_lengths=kv_lens,
                    shared_cache=graph_cache,
                )
                for i in range(4)
            ]
        kv_lens.copy_(
            torch.tensor([450, 750, 1050, 1400], device=dev, dtype=torch.int32)
        )
        bt.copy_(
            torch.arange(4, 4 + bsz * 6, device=dev, dtype=torch.int32).view(bsz, 6)
        )
        g.replay()
        torch.cuda.synchronize()
        for i in range(4):
            ref_i = idx_fp8.fp8_indexer_paged_score_topk(
                qs[i][0],
                qs[i][1],
                packed_layers[i],
                kv_lens,
                bt,
                topk,
                engine_block_size=eng_bs,
                valid_lengths=kv_lens,
            )
            self.assertTrue(torch.equal(graph_outs[i], ref_i))

        # Ragged shared_cache parity across 4 layers
        cu_r = torch.tensor([0, 64, 160], device=dev, dtype=torch.int32)
        t_r = int(cu_r[-1].item())
        qr_fp8, wr_fold = idx_fp8.quantize_q_fold(
            torch.randn((t_r, h_idx, d_idx), device=dev, dtype=torch.bfloat16),
            torch.rand((t_r, h_idx), device=dev, dtype=torch.float32),
        )
        kr_list = [
            idx_fp8.quantize_k_rows(
                torch.randn((t_r, d_idx), device=dev, dtype=torch.bfloat16) * 0.5
            )
            for _ in range(4)
        ]
        rag_cache: dict = {}
        for i in range(4):
            out_rc = idx_fp8.fp8_indexer_ragged_score_topk(
                qr_fp8,
                wr_fold,
                kr_list[i][0],
                kr_list[i][1],
                k_cu_seqlens=cu_r,
                q_cu_seqlens=cu_r,
                index_topk=topk,
                max_kv_len=96,
                shared_cache=rag_cache,
            )
            out_ru = idx_fp8.fp8_indexer_ragged_score_topk(
                qr_fp8,
                wr_fold,
                kr_list[i][0],
                kr_list[i][1],
                k_cu_seqlens=cu_r,
                q_cu_seqlens=cu_r,
                index_topk=topk,
                max_kv_len=96,
                shared_cache=None,
            )
            self.assertTrue(torch.equal(out_rc, out_ru))

    def test_sharded_merged_oe_lookup_and_bf16_collective_parity_and_cudagraph(
        self,
    ) -> None:
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
            lookup_merged_sharded_oe,
        )
        from rtp_llm.models_py.modules.longcat.over_embedding import FusedOverEmbedding
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(131)
        dev = torch.device("cuda")

        # 1. Direct kernel parity for INT8, FP8, and BF16 merged sharded tables
        n_grams, oe_dim, hidden = 16, 64, 256
        owned_list = [0, 4, 8, 12]
        k_owned = len(owned_list)
        row_counts = [512, 600, 700, 800]
        raw_tables = [
            (torch.randn((rc, oe_dim), device=dev, dtype=torch.float32) * 0.05).to(
                torch.bfloat16
            )
            for rc in row_counts
        ]
        proj = (
            torch.randn((k_owned, oe_dim, hidden), device=dev, dtype=torch.float32)
            * 0.05
        ).to(torch.bfloat16)
        proj_2d = proj.reshape(k_owned * oe_dim, hidden).contiguous()
        offsets = []
        acc = 0
        for rc in row_counts:
            offsets.append(acc)
            acc += rc
        offsets_t = torch.tensor(offsets, device=dev, dtype=torch.int64)
        owned_t = torch.tensor(owned_list, device=dev, dtype=torch.int64)

        for mode in ("int8", "fp8", "none"):
            if mode == "fp8":
                try:
                    _ = torch.float8_e4m3fn
                except AttributeError:
                    continue
            if mode == "none":
                q_tables = raw_tables
                scales_list = None
                merged_tbl = torch.cat(q_tables, dim=0).contiguous()
                merged_scales = None
            else:
                q_tables, scales_list = [], []
                for tbl in raw_tables:
                    qt, qs = quantize_oe_table(tbl, mode)
                    q_tables.append(qt)
                    scales_list.append(qs)
                merged_tbl = torch.cat(q_tables, dim=0).contiguous()
                merged_scales = torch.cat(scales_list, dim=0).contiguous()

            for t_tokens in (0, 1, 17, 256):
                # Build [n_grams, T] with valid per-table ranges for owned heads
                all_ids = torch.zeros(
                    (n_grams, t_tokens), device=dev, dtype=torch.int64
                )
                for idx_k, g_id in enumerate(owned_list):
                    all_ids[g_id] = torch.randint(
                        0, row_counts[idx_k], (t_tokens,), device=dev, dtype=torch.int64
                    )
                # Test both [n_grams, T] AND strided [T, n_grams].transpose(0, 1)
                for ids_view in (
                    all_ids,
                    all_ids.transpose(0, 1).contiguous().transpose(0, 1),
                ):
                    emb_2d = lookup_merged_sharded_oe(
                        ids_view,
                        offsets_t,
                        merged_tbl,
                        out_dtype=torch.bfloat16,
                        scales=merged_scales,
                        owned_indices=owned_t,
                    )
                    self.assertEqual(emb_2d.shape, (t_tokens, k_owned * oe_dim))
                    if t_tokens == 0:
                        continue
                    got_sum = torch.mm(emb_2d, proj_2d)
                    ref_parts = []
                    for idx_k, g_id in enumerate(owned_list):
                        if scales_list is not None:
                            ref_parts.append(
                                lookup_quantized_oe(
                                    all_ids[g_id],
                                    q_tables[idx_k],
                                    scales_list[idx_k],
                                    torch.bfloat16,
                                )
                            )
                        else:
                            ref_parts.append(
                                F.embedding(all_ids[g_id], q_tables[idx_k])
                            )
                    ref_sum = (
                        torch.bmm(torch.stack(ref_parts, dim=0), proj)
                        .float()
                        .sum(dim=0)
                    )
                    cos = F.cosine_similarity(
                        got_sum.float().flatten(), ref_sum.flatten(), dim=0
                    ).item()
                    self.assertGreater(
                        cos, 0.99995, f"mode={mode} T={t_tokens} cos={cos}"
                    )

        # 2. CUDA Graph capture + replay of merged lookup + GEMM with mutated ids
        q_tbls, sc_list = zip(*(quantize_oe_table(t, "int8") for t in raw_tables))
        m_tbl = torch.cat(q_tbls, dim=0).contiguous()
        m_sc = torch.cat(sc_list, dim=0).contiguous()
        ids_g = torch.zeros((n_grams, 32), device=dev, dtype=torch.int64)
        for idx_k, g_id in enumerate(owned_list):
            ids_g[g_id] = torch.randint(0, row_counts[idx_k], (32,), device=dev)
        _ = torch.mm(
            lookup_merged_sharded_oe(
                ids_g,
                offsets_t,
                m_tbl,
                torch.bfloat16,
                scales=m_sc,
                owned_indices=owned_t,
            ),
            proj_2d,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            emb_g = lookup_merged_sharded_oe(
                ids_g,
                offsets_t,
                m_tbl,
                torch.bfloat16,
                scales=m_sc,
                owned_indices=owned_t,
            )
            out_g = torch.mm(emb_g, proj_2d)
        for idx_k, g_id in enumerate(owned_list):
            ids_g[g_id].random_(0, row_counts[idx_k])
        g.replay()
        torch.cuda.synchronize()
        ref_g = torch.mm(
            lookup_merged_sharded_oe(
                ids_g,
                offsets_t,
                m_tbl,
                torch.bfloat16,
                scales=m_sc,
                owned_indices=owned_t,
            ),
            proj_2d,
        )
        self.assertTrue(torch.equal(out_g, ref_g))

        # 3. End-to-end FusedOverEmbedding GPU-sharded INT8 (2-rank simulated) vs full merged
        vocab = 1024
        cfg, pc1, weights, full_tables, _, _ = self._make_oe_test_bundle(
            vocab=vocab,
            hidden=hidden,
            oe_dim=oe_dim,
            n_grams=n_grams,
            ratio=1.0,
            merged_offsets=True,
            on_cuda_tables=True,
        )
        word_w = weights[W.embedding]
        oe_proj_w = weights[W.lc_oe_proj_stacked]
        full_merged = torch.cat(full_tables, dim=0).contiguous()

        oe_full = FusedOverEmbedding(
            cfg,
            pc1,
            {
                W.embedding: word_w,
                W.lc_oe_proj_stacked: oe_proj_w,
                W.lc_oe_embed_merged: full_merged.clone(),
            },
            oe_quant_mode="int8",
            oe_gpu_shard=False,
        )

        # Simulate 2-rank sharded mode via capturing each rank's BF16 partial and summing
        pc2 = ParallelismConfig()
        captured_dtypes: list[torch.dtype] = []
        partials: list[torch.Tensor] = []

        def _capture_ar(t: torch.Tensor) -> torch.Tensor:
            captured_dtypes.append(t.dtype)
            partials.append(t.clone())
            return t

        ranks = [
            FusedOverEmbedding(
                cfg,
                pc2,
                {W.embedding: word_w, W.lc_oe_proj_stacked: oe_proj_w},
                sharded_oe_tables={
                    j: full_tables[j].clone() for j in range(n_grams) if j % 2 == r
                },
                shard_rank=r,
                shard_world_size=2,
                all_reduce_fn=_capture_ar,
                oe_quant_mode="int8",
            )
            for r in range(2)
        ]
        for r_mod in ranks:
            self.assertIsNotNone(r_mod._sharded_merged_table)
            self.assertIsNotNone(r_mod._sharded_merged_scales)
            assert r_mod._sharded_merged_table is not None
            # Verify zero-copy views share the single contiguous merged storage
            merged_storage = r_mod._sharded_merged_table.untyped_storage().data_ptr()
            for tbl_view in r_mod.sharded_oe_tables.values():
                self.assertEqual(tbl_view.untyped_storage().data_ptr(), merged_storage)

        tokens = torch.randint(0, vocab, (97,), device=dev, dtype=torch.int64)
        ref_out = oe_full(tokens)
        for r_mod in ranks:
            _ = r_mod(tokens)
        self.assertEqual(captured_dtypes, [torch.bfloat16, torch.bfloat16])
        summed_partial = (partials[0].float() + partials[1].float()).to(torch.bfloat16)
        sharded_out = fused_oe_partial_mean(
            oe_full.embed_tokens(tokens.to(torch.int32)),
            summed_partial,
            tokens,
            n_grams=n_grams,
            ignore_min=199,
            ignore_max=224,
        )
        cos_e2e = F.cosine_similarity(
            sharded_out.float().flatten(), ref_out.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_e2e, 0.9999)

        # Also verify streaming disk-backed GPU shard loading (no W.lc_oe_embed_merged).
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmpdir:
            weight_map = {}
            for j in range(n_grams):
                fname = f"oe_shard_{j}.safetensors"
                save_file(
                    {f"model.oe_embed_tokens{j}.weight": full_tables[j].cpu()},
                    os.path.join(tmpdir, fname),
                )
                weight_map[f"model.oe_embed_tokens{j}.weight"] = fname
            with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": weight_map}, f)

            cfg_ckpt = ModelConfig()
            cfg_ckpt.vocab_size = vocab
            cfg_ckpt.hidden_size = hidden
            cfg_ckpt.ckpt_path = tmpdir
            cfg_ckpt.longcat_extra_config = dict(cfg.longcat_extra_config)

            stream_partials: list[torch.Tensor] = []

            def _capture_stream_ar(t: torch.Tensor) -> torch.Tensor:
                stream_partials.append(t.clone())
                return t

            stream_ranks = [
                FusedOverEmbedding(
                    cfg_ckpt,
                    pc2,
                    {W.embedding: word_w, W.lc_oe_proj_stacked: oe_proj_w},
                    shard_rank=r,
                    shard_world_size=2,
                    all_reduce_fn=_capture_stream_ar,
                    oe_quant_mode="int8",
                    oe_gpu_shard=True,
                )
                for r in range(2)
            ]
            for r_mod in stream_ranks:
                self.assertIsNotNone(r_mod._sharded_merged_table)
                self.assertIsNotNone(r_mod._sharded_merged_scales)
                self.assertIsNone(r_mod._cpu_oe_tables)
                _ = r_mod(tokens)
            summed_stream = (
                stream_partials[0].float() + stream_partials[1].float()
            ).to(torch.bfloat16)
            stream_out = fused_oe_partial_mean(
                oe_full.embed_tokens(tokens.to(torch.int32)),
                summed_stream,
                tokens,
                n_grams=n_grams,
                ignore_min=199,
                ignore_max=224,
            )
            cos_stream = F.cosine_similarity(
                stream_out.float().flatten(), ref_out.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_stream, 0.9999)

    def test_router_linear_fp32_all_regimes_and_cudagraph(self) -> None:
        torch.manual_seed(137)
        dev = torch.device("cuda")
        num_experts = 896
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            for hidden in (512, 4096):
                gate_w = (
                    torch.randn((num_experts, hidden), device=dev, dtype=torch.float32)
                    * 0.05
                )
                for dtype in (torch.bfloat16, torch.float16):
                    for m_tokens in (
                        0,
                        1,
                        2,
                        4,
                        8,
                        12,
                        16,
                        32,
                        64,
                        128,
                        256,
                        512,
                        1024,
                    ):
                        x = torch.randn((m_tokens, hidden), device=dev, dtype=dtype)
                        out = fused_router_linear_fp32(x, gate_w)
                        ref = F.linear(x.float(), gate_w)
                        self.assertEqual(out.dtype, torch.float32)
                        self.assertEqual(out.shape, (m_tokens, num_experts))
                        if m_tokens > 0:
                            cos = F.cosine_similarity(
                                out.flatten(), ref.flatten(), dim=0
                            ).item()
                            self.assertGreater(cos, 0.99999)
                            torch.testing.assert_close(out, ref, rtol=1e-4, atol=2e-3)

            # CUDA Graph capture + replay across small-M (T=4), split-K (T=32), and large-M (T=640)
            gate_w = (
                torch.randn((num_experts, 4096), device=dev, dtype=torch.float32) * 0.05
            )
            for m_tokens in (4, 32, 640):
                x_g = torch.randn((m_tokens, 4096), device=dev, dtype=torch.bfloat16)
                _ = fused_router_linear_fp32(x_g, gate_w)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_g = fused_router_linear_fp32(x_g, gate_w)
                x_g.normal_()
                g.replay()
                torch.cuda.synchronize()
                ref_g = F.linear(x_g.float(), gate_w)
                torch.testing.assert_close(out_g, ref_g, rtol=1e-4, atol=2e-3)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def test_fused_indexer_qk_norm_rope_fp8_quant_cache_and_fast_topk_cudagraph(
        self,
    ) -> None:
        from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
            fp8_indexer_paged_score_topk,
            indexer_fp8_available,
            quantize_k_into_cache,
            quantize_k_rows,
            quantize_q_fold,
        )

        torch.manual_seed(149)
        dev = torch.device("cuda")
        d_head, sub_bs, max_pos = 128, 128, 2047
        k_norm_w = torch.randn((d_head,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
        cos_sin = torch.randn((max_pos + 1, 64), device=dev, dtype=torch.float32) * 0.5

        for t_tok, n_heads, write_contig in (
            (0, 32, False),
            (1, 32, False),
            (16, 32, False),
            (97, 32, True),
            (13, 2, True),
        ):
            q = torch.randn((t_tok, n_heads, d_head), device=dev, dtype=torch.bfloat16)
            k = torch.randn((t_tok, d_head), device=dev, dtype=torch.bfloat16)
            w = torch.randn((t_tok, n_heads), device=dev, dtype=torch.float32)
            pos = torch.randint(
                -3, max_pos + 10, (t_tok,), device=dev, dtype=torch.int32
            )
            slots = torch.arange(t_tok, device=dev, dtype=torch.int32)
            if t_tok >= 3:
                slots[1] = -1
            nb = max(2, (t_tok + sub_bs - 1) // sub_bs + 1)
            cache_ref = torch.zeros((nb, sub_bs, 132), device=dev, dtype=torch.uint8)
            cache_new = torch.zeros((nb, sub_bs, 132), device=dev, dtype=torch.uint8)

            pos_clamped = pos.clamp(min=0, max=max_pos)
            qo, ko = fused_indexer_q_k_norm_rope(
                q, k, k_norm_w, cos_sin, pos_clamped, eps=1e-5
            )
            if t_tok > 0:
                quantize_k_into_cache(ko, slots, cache_ref)
            qfp8_ref, wf_ref = (
                quantize_q_fold(qo, w)
                if t_tok > 0
                else (
                    torch.empty(
                        (0, n_heads, d_head), device=dev, dtype=torch.float8_e4m3fn
                    ),
                    torch.empty((0, n_heads), device=dev, dtype=torch.float32),
                )
            )
            kfp8_ref, ksc_ref = quantize_k_rows(ko) if write_contig else (None, None)

            qfp8_new, wf_new, kfp8_new, ksc_new = (
                fused_indexer_qk_norm_rope_fp8_quant_cache(
                    q=q,
                    k=k,
                    k_norm_weight=k_norm_w,
                    cos_sin_cache=cos_sin,
                    q_positions=pos,
                    weights=w,
                    packed_cache=cache_new,
                    slot_mapping=slots,
                    eps=1e-5,
                    return_contig_k=write_contig,
                )
            )
            assert qfp8_new is not None and wf_new is not None
            self.assertTrue(
                torch.equal(qfp8_new.view(torch.uint8), qfp8_ref.view(torch.uint8))
            )
            torch.testing.assert_close(wf_new, wf_ref, rtol=0.0, atol=0.0)
            self.assertTrue(torch.equal(cache_new, cache_ref))
            if write_contig:
                assert (
                    kfp8_new is not None
                    and ksc_new is not None
                    and kfp8_ref is not None
                    and ksc_ref is not None
                )
                self.assertTrue(
                    torch.equal(kfp8_new.view(torch.uint8), kfp8_ref.view(torch.uint8))
                )
                torch.testing.assert_close(ksc_new, ksc_ref, rtol=0.0, atol=0.0)

        # K-only fast path (q=None) matches cache write bit-for-bit
        k_fast = torch.randn((19, d_head), device=dev, dtype=torch.bfloat16)
        pos_fast = torch.randint(-2, max_pos + 5, (19,), device=dev, dtype=torch.int32)
        slots_fast = torch.arange(19, device=dev, dtype=torch.int32)
        slots_fast[4] = -1
        c_fast_ref = torch.zeros((2, sub_bs, 132), device=dev, dtype=torch.uint8)
        c_fast_new = torch.zeros((2, sub_bs, 132), device=dev, dtype=torch.uint8)
        _, ko_fast = fused_indexer_q_k_norm_rope(
            torch.empty((0, 32, d_head), device=dev, dtype=torch.bfloat16),
            k_fast,
            k_norm_w,
            cos_sin,
            torch.empty((0,), device=dev, dtype=torch.int32),
            eps=1e-5,
            k_positions=pos_fast.clamp(0, max_pos),
        )
        quantize_k_into_cache(ko_fast, slots_fast, c_fast_ref)
        qf_none, wf_none, kf_none, ksc_none = (
            fused_indexer_qk_norm_rope_fp8_quant_cache(
                q=None,
                k=k_fast,
                k_norm_weight=k_norm_w,
                cos_sin_cache=cos_sin,
                q_positions=None,
                weights=None,
                packed_cache=c_fast_new,
                slot_mapping=slots_fast,
                eps=1e-5,
                k_positions=pos_fast,
            )
        )
        self.assertIsNone(qf_none)
        self.assertIsNone(wf_none)
        self.assertIsNone(kf_none)
        self.assertIsNone(ksc_none)
        self.assertTrue(torch.equal(c_fast_new, c_fast_ref))

        # CUDA Graph capture + live-mutated replay with topk=2048 (fast_topk_v2 path)
        if indexer_fp8_available(dev):
            bsz, kv_len, topk = 4, 2560, 2048
            nb_req = (kv_len + sub_bs - 1) // sub_bs
            packed = torch.zeros(
                (bsz * nb_req + 4, sub_bs, 132), device=dev, dtype=torch.uint8
            )
            packed[:, :, :128] = torch.randint(
                0, 120, (bsz * nb_req + 4, sub_bs, 128), device=dev, dtype=torch.uint8
            )
            sc_bytes = (
                torch.full(
                    (bsz * nb_req + 4, sub_bs), 0.1, device=dev, dtype=torch.float32
                )
                .view(torch.uint8)
                .view(bsz * nb_req + 4, sub_bs, 4)
            )
            packed[:, :, 128:] = sc_bytes

            q_g = torch.randn((bsz, 32, d_head), device=dev, dtype=torch.bfloat16)
            k_g = torch.randn((bsz, d_head), device=dev, dtype=torch.bfloat16)
            w_g = torch.randn((bsz, 32), device=dev, dtype=torch.float32)
            bt_g = torch.arange(bsz * nb_req, device=dev, dtype=torch.int32).view(
                bsz, nb_req
            )
            kv_lens_g = torch.tensor(
                [2200, 2400, 1500, 2560], device=dev, dtype=torch.int32
            )
            pos_g = (kv_lens_g - 1).clone()
            slots_g = (bt_g[:, -1] * sub_bs + (kv_lens_g - 1) % sub_bs).to(torch.int32)

            def _run_graph_body():
                shared: dict = {}
                qf, wf, _, _ = fused_indexer_qk_norm_rope_fp8_quant_cache(
                    q=q_g,
                    k=k_g,
                    k_norm_weight=k_norm_w,
                    cos_sin_cache=cos_sin,
                    q_positions=pos_g,
                    weights=w_g,
                    packed_cache=packed,
                    slot_mapping=slots_g,
                    eps=1e-5,
                )
                assert qf is not None and wf is not None
                return fp8_indexer_paged_score_topk(
                    qf,
                    wf,
                    packed,
                    kv_lens=kv_lens_g,
                    block_table=bt_g,
                    index_topk=topk,
                    cu_seqlens_q=None,
                    num_init_tokens=16,
                    num_local_tokens=512,
                    is_cuda_graph=True,
                    engine_block_size=sub_bs,
                    valid_lengths=kv_lens_g,
                    shared_cache=shared,
                )

            _ = _run_graph_body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = _run_graph_body()

            # Mutate ALL live inputs and metadata before replay
            q_g.normal_()
            k_g.normal_()
            w_g.normal_()
            kv_lens_g.copy_(
                torch.tensor([2500, 1200, 2300, 2100], device=dev, dtype=torch.int32)
            )
            pos_g.copy_(kv_lens_g - 1)
            slots_g.copy_(
                (bt_g[:, -1] * sub_bs + (kv_lens_g - 1) % sub_bs).to(torch.int32)
            )
            g.replay()
            torch.cuda.synchronize()

            ref_out = _run_graph_body()
            for r in range(bsz):
                self.assertEqual(
                    set(out_g[r].tolist()),
                    set(ref_out[r].tolist()),
                )

    def test_fused_indexer_weights_proj_all_regimes_and_cudagraph(self) -> None:
        torch.manual_seed(151)
        dev = torch.device("cuda")
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            for hidden, n_heads in ((256, 8), (640, 2), (4096, 32)):
                w = (
                    torch.randn((n_heads, hidden), device=dev, dtype=torch.float32)
                    * 0.02
                )
                for dtype in (torch.bfloat16, torch.float16):
                    for t_tok in (
                        0,
                        1,
                        4,
                        8,
                        16,
                        64,
                        140,
                        4100 if hidden == 4096 and dtype == torch.bfloat16 else 32,
                    ):
                        x = torch.randn((t_tok, hidden), device=dev, dtype=dtype)
                        out = fused_indexer_weights_proj(x, w)
                        ref = F.linear(x.float(), w)
                        self.assertEqual(out.shape, (t_tok, n_heads))
                        self.assertEqual(out.dtype, torch.float32)
                        if t_tok > 0:
                            cos = F.cosine_similarity(
                                out.flatten(), ref.flatten(), dim=0
                            ).item()
                            self.assertGreater(cos, 0.99999)
                            torch.testing.assert_close(out, ref, rtol=1e-4, atol=2e-4)

            w_g = torch.randn((32, 4096), device=dev, dtype=torch.float32) * 0.02
            for t_tok in (4, 32, 200):
                x_g = torch.randn((t_tok, 4096), device=dev, dtype=torch.bfloat16)
                _ = fused_indexer_weights_proj(x_g, w_g)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_g = fused_indexer_weights_proj(x_g, w_g)
                x_g.normal_()
                g.replay()
                torch.cuda.synchronize()
                ref_g = F.linear(x_g.float(), w_g)
                torch.testing.assert_close(out_g, ref_g, rtol=1e-4, atol=2e-4)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def test_fused_scmoe_3way_add_rmsnorm_and_cross_layer_chaining(self) -> None:
        from rtp_llm.models_py.modules import RMSNorm

        torch.manual_seed(157)
        dev = torch.device("cuda")
        for hidden in (256, 6144):
            norm_w = (
                torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
            )
            rms = RMSNorm(norm_w, eps=1e-5)
            for t_tok in (0, 1, 16, 137):
                a = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
                b = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
                c = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
                u = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
                zs = torch.rand((t_tok, 1), device=dev, dtype=torch.bfloat16)

                for use_zero in (False, True):
                    sum_out, norm_out = fused_scmoe_3way_add_rmsnorm(
                        a,
                        b,
                        c,
                        norm_w,
                        eps=1e-5,
                        zero_x=u if use_zero else None,
                        zero_scale=zs if use_zero else None,
                    )
                    ref_sum = fused_scmoe_3way_add(
                        a,
                        b,
                        c,
                        zero_x=u if use_zero else None,
                        zero_scale=zs if use_zero else None,
                    )
                    ref_norm = rms(ref_sum) if t_tok > 0 else torch.empty_like(ref_sum)
                    self.assertTrue(torch.equal(sum_out, ref_sum))
                    if t_tok > 0:
                        torch.testing.assert_close(
                            norm_out.float(), ref_norm.float(), rtol=1e-2, atol=2e-2
                        )

        # CUDA Graph capture + live-mutated replay
        hidden = 6144
        norm_w = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
        a_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16)
        b_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16)
        c_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16)
        u_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16)
        zs_g = torch.rand((16, 1), device=dev, dtype=torch.bfloat16)
        _ = fused_scmoe_3way_add_rmsnorm(
            a_g, b_g, c_g, norm_w, eps=1e-5, zero_x=u_g, zero_scale=zs_g
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sum_g, norm_g = fused_scmoe_3way_add_rmsnorm(
                a_g, b_g, c_g, norm_w, eps=1e-5, zero_x=u_g, zero_scale=zs_g
            )
        a_g.normal_()
        b_g.normal_()
        c_g.normal_()
        u_g.normal_()
        zs_g.uniform_(0.0, 2.0)
        g.replay()
        torch.cuda.synchronize()
        ref_s, ref_n = fused_scmoe_3way_add_rmsnorm(
            a_g, b_g, c_g, norm_w, eps=1e-5, zero_x=u_g, zero_scale=zs_g
        )
        self.assertTrue(torch.equal(sum_g, ref_s))
        self.assertTrue(torch.equal(norm_g, ref_n))

    @staticmethod
    def _make_stub_decoder_layer(
        dev: torch.device, hidden: int, tp_size: int, use_scmoe: bool = True
    ):
        from rtp_llm.models_py.modules import RMSNorm
        from rtp_llm.models_py.modules.longcat.scmoe_layer import LongCatDecoderLayer

        def _make_linear_fn(weight: torch.Tensor):
            def _fn(x, skip_allreduce=False):
                out = x @ weight
                return out * tp_size if (not skip_allreduce and tp_size > 1) else out

            return _fn

        def _make_attn_fn(weight: torch.Tensor):
            def _fn(
                h,
                fmha_impl=None,
                kv_cache=None,
                shared_topk_indices=None,
                indexer_shared_cache=None,
                *,
                skip_allreduce=False,
            ):
                out = h @ weight
                if not skip_allreduce and tp_size > 1:
                    out = out * tp_size
                return out, None

            return _fn

        layer = object.__new__(LongCatDecoderLayer)
        torch.nn.Module.__init__(layer)
        pc = ParallelismConfig()
        pc.tp_size = pc.ffn_tp_size = pc.world_size = pc.local_world_size = tp_size
        pc.dp_size = pc.ep_size = 1
        layer.layer_idx = 0
        layer.parallelism_config = pc
        layer.layernorm_eps = 1e-5
        layer.is_moe = use_scmoe
        layer.use_scmoe = use_scmoe
        layer.is_cp = False
        layer.alt_stream = None
        layer._can_overlap_mlp = False
        layer._can_overlap_attn = False
        layer.can_overlap_alt_stream = False

        layer.input_layernorm_0 = RMSNorm(
            torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0,
            eps=1e-5,
        )
        layer.post_attention_layernorm_0 = RMSNorm(
            torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0,
            eps=1e-5,
        )
        w_a0 = torch.randn((hidden, hidden), device=dev, dtype=torch.bfloat16) * 0.05
        w_m0 = torch.randn((hidden, hidden), device=dev, dtype=torch.bfloat16) * 0.05
        layer.self_attn_0 = _make_attn_fn(w_a0)
        layer.mlp_0 = _make_linear_fn(w_m0)
        if use_scmoe:
            layer.input_layernorm_1 = RMSNorm(
                torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0,
                eps=1e-5,
            )
            layer.post_attention_layernorm_1 = RMSNorm(
                torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0,
                eps=1e-5,
            )
            w_a1 = (
                torch.randn((hidden, hidden), device=dev, dtype=torch.bfloat16) * 0.05
            )
            w_m1 = (
                torch.randn((hidden, hidden), device=dev, dtype=torch.bfloat16) * 0.05
            )
            w_moe = (
                torch.randn((hidden, hidden), device=dev, dtype=torch.bfloat16) * 0.05
            )
            layer.self_attn_1 = _make_attn_fn(w_a1)
            layer.mlp_1 = _make_linear_fn(w_m1)

            def _moe(u, moe_token_chunks=1, *, return_zero_scale=False):
                z = torch.full((u.shape[0], 1), 0.25, device=dev, dtype=u.dtype)
                out = u @ w_moe
                return (out, z) if return_zero_scale else out

            layer.moe = _moe
        else:
            layer.moe = None
        return layer

    def test_decoder_layer_nvlink_fused_ar_rmsnorm_and_chaining_dispatch(self) -> None:
        from rtp_llm.models_py.modules import RMSNorm
        from rtp_llm.models_py.modules.longcat import scmoe_layer as scmoe_mod

        torch.manual_seed(163)
        dev = torch.device("cuda")
        hidden, t_tok = 256, 8

        # 1. Verify NVLink fused all_reduce_residual_rmsnorm is invoked on all 3 TP sites
        layer_tp2 = self._make_stub_decoder_layer(
            dev, hidden, tp_size=2, use_scmoe=True
        )
        x = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
        next_w = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0

        fused_calls = []

        class _FakeNvlink:
            def __init__(self, ar_slot_bytes: int) -> None:
                self.ar_slot_bytes = ar_slot_bytes

            def can_all_reduce(self, t: torch.Tensor) -> bool:
                return t.numel() > 0

        def _fake_fused_ar_rmsnorm(partial, residual, weight, eps, group):
            fused_calls.append(tuple(partial.shape))
            reduced = partial * 2
            added, normed = fused_add_rmsnorm(residual, reduced, weight, eps=eps)
            return normed, added

        def _fake_ar(partial, group=None):
            return partial * 2

        with (
            mock.patch.object(
                scmoe_mod, "get_nvlink_comm", return_value=_FakeNvlink(1 << 20)
            ),
            mock.patch.object(
                scmoe_mod,
                "all_reduce_residual_rmsnorm",
                side_effect=_fake_fused_ar_rmsnorm,
            ),
            mock.patch.object(scmoe_mod, "all_reduce", side_effect=_fake_ar),
        ):
            out_fused, norm_fused = layer_tp2(
                x, fmha_impl=None, next_norm_weight=next_w, next_norm_eps=1e-5
            )
        self.assertEqual(len(fused_calls), 3)

        # Compare against fallback (payload > ar_slot_bytes -> all_reduce + fused_add_rmsnorm)
        fused_calls.clear()
        with (
            mock.patch.object(
                scmoe_mod, "get_nvlink_comm", return_value=_FakeNvlink(16)
            ),
            mock.patch.object(
                scmoe_mod,
                "all_reduce_residual_rmsnorm",
                side_effect=_fake_fused_ar_rmsnorm,
            ),
            mock.patch.object(scmoe_mod, "all_reduce", side_effect=_fake_ar),
        ):
            out_fb = layer_tp2(x, fmha_impl=None)
        self.assertEqual(len(fused_calls), 0)
        self.assertTrue(torch.equal(out_fused, out_fb))
        torch.testing.assert_close(
            norm_fused.float(),
            RMSNorm(next_w, eps=1e-5)(out_fb).float(),
            rtol=1e-2,
            atol=2e-2,
        )

        # 2. Verify MTP single-lane dense layer fuses mlp_0 + final norm too
        layer_mtp = self._make_stub_decoder_layer(
            dev, hidden, tp_size=2, use_scmoe=False
        )
        fused_calls.clear()
        with (
            mock.patch.object(
                scmoe_mod, "get_nvlink_comm", return_value=_FakeNvlink(1 << 20)
            ),
            mock.patch.object(
                scmoe_mod,
                "all_reduce_residual_rmsnorm",
                side_effect=_fake_fused_ar_rmsnorm,
            ),
            mock.patch.object(scmoe_mod, "all_reduce", side_effect=_fake_ar),
        ):
            mtp_res, mtp_norm = layer_mtp(
                x, fmha_impl=None, next_norm_weight=next_w, next_norm_eps=1e-5
            )
        self.assertEqual(len(fused_calls), 2)  # self_attn_0 + mlp_0
        with (
            mock.patch.object(scmoe_mod, "get_nvlink_comm", return_value=None),
            mock.patch.object(scmoe_mod, "all_reduce", side_effect=_fake_ar),
        ):
            mtp_ref = layer_mtp(x, fmha_impl=None)
        torch.testing.assert_close(
            mtp_res.float(), mtp_ref.float(), rtol=1e-2, atol=2e-2
        )
        torch.testing.assert_close(
            mtp_norm.float(),
            RMSNorm(next_w, eps=1e-5)(mtp_ref).float(),
            rtol=1e-2,
            atol=2e-2,
        )

    def test_mtp_single_pass_inline_invalid_mask_and_cudagraph(self) -> None:
        torch.manual_seed(167)
        dev = torch.device("cuda")
        vocab = 1024
        for hidden in (256, 6144, 9216):
            ew = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
            hw = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
            for t_tok in (0, 1, 16, 67):
                embed = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16)
                target_h = torch.randn(
                    (t_tok, hidden), device=dev, dtype=torch.bfloat16
                )
                raw_ids = torch.randint(
                    0, vocab, (t_tok,), device=dev, dtype=torch.int32
                )
                if t_tok >= 1:
                    raw_ids[0] = -1
                if t_tok >= 3:
                    raw_ids[2] = vocab + 5

                out = fused_mtp_enorm_hnorm_cat(
                    embed,
                    target_h,
                    ew,
                    hw,
                    eps=1e-5,
                    raw_ids=raw_ids,
                    vocab_limit=vocab,
                )
                ref = _eager_mtp_enorm_hnorm_cat(
                    embed,
                    target_h,
                    ew,
                    hw,
                    eps=1e-5,
                    raw_ids=raw_ids,
                    vocab_limit=vocab,
                )
                self.assertEqual(out.shape, (t_tok, 2 * hidden))
                if t_tok > 0:
                    torch.testing.assert_close(
                        out.float(), ref.float(), rtol=1e-2, atol=2e-2
                    )
                    self.assertTrue((out[0, :hidden] == 0).all())
                    if t_tok >= 3:
                        self.assertTrue((out[2, :hidden] == 0).all())

        # CUDA Graph capture + live-mutated replay with raw_ids mutation
        hidden = 6144
        ew = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
        hw = torch.randn((hidden,), device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
        embed_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16)
        target_g = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16)
        ids_g = torch.arange(16, device=dev, dtype=torch.int32)
        ids_g[0] = -1
        _ = fused_mtp_enorm_hnorm_cat(
            embed_g, target_g, ew, hw, eps=1e-5, raw_ids=ids_g, vocab_limit=vocab
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = fused_mtp_enorm_hnorm_cat(
                embed_g, target_g, ew, hw, eps=1e-5, raw_ids=ids_g, vocab_limit=vocab
            )
        embed_g.normal_()
        target_g.normal_()
        ids_g.copy_(
            torch.tensor(
                [5, -1, 1024, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, -7, 999],
                device=dev,
                dtype=torch.int32,
            )
        )
        g.replay()
        torch.cuda.synchronize()
        ref_g = _eager_mtp_enorm_hnorm_cat(
            embed_g, target_g, ew, hw, eps=1e-5, raw_ids=ids_g, vocab_limit=vocab
        )
        torch.testing.assert_close(out_g.float(), ref_g.float(), rtol=1e-2, atol=2e-2)
        self.assertTrue((out_g[1, :hidden] == 0).all())
        self.assertTrue((out_g[2, :hidden] == 0).all())
        self.assertTrue((out_g[14, :hidden] == 0).all())
        self.assertFalse((out_g[0, :hidden] == 0).all())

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
            W.mla_indexer_qb_w: (
                torch.randn(q_lora_dim, n_heads * head_dim, device=dev) * 0.05
            ).to(torch.bfloat16),
            W.mla_indexer_k_w: (torch.randn(hidden, head_dim, device=dev) * 0.05).to(
                torch.bfloat16
            ),
            W.mla_indexer_k_norm_w: torch.ones(
                head_dim, device=dev, dtype=torch.bfloat16
            ),
            W.mla_indexer_weights_proj_w: (
                torch.randn(hidden, n_heads, device=dev) * 0.1
            ).to(torch.bfloat16),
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
        kv_pool = (torch.randn((num_blocks, bs * head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        kv_view = kv_pool.view(num_blocks, bs, head_dim)
        layer_cache = LayerKVCache(kv_pool, bs, 0, "indexer_kv")

        perm = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
        bt = perm[: bsz * max_pages].view(bsz, max_pages).contiguous()

        # 1) Direct kernel parity on decode (q_per_req=1) and uniform target_verify (q_per_req=3).
        for q_per_req in (1, 3):
            t_q = bsz * q_per_req
            q_in = (torch.randn(t_q, n_heads, head_dim, device=dev) * 0.3).to(
                torch.bfloat16
            )
            w_in = torch.randn(t_q, n_heads, device=dev, dtype=torch.float32) * 0.4
            kv_lens = torch.tensor([19, 96, 150, 240], device=dev, dtype=torch.int32)
            expanded = torch.repeat_interleave(kv_lens, q_per_req)
            cu_q = (
                torch.arange(0, t_q + 1, q_per_req, device=dev, dtype=torch.int32)
                if q_per_req > 1
                else None
            )
            got = _device_bf16_paged_score_topk(
                q_in,
                kv_view,
                w_in,
                topk,
                kv_lens,
                bt,
                num_init_tokens=16,
                num_local_tokens=64,
                valid_lengths=expanded,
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
        slots_dec = (
            bt[torch.arange(bsz, device=dev), pos_dec // bs] * bs + (pos_dec % bs)
        ).to(torch.int32)
        fmha_dec = SimpleNamespace(
            positions_d=pos_dec, slot_mapping=slots_dec, expanded_seq_lens=kv_lens_dec
        )
        attn_dec = SimpleNamespace(
            is_prefill=False,
            is_target_verify=False,
            sequence_lengths_plus_1_device=kv_lens_dec,
            kv_cache_kernel_block_id_device=bt,
        )

        with (
            mock.patch.object(
                torch.Tensor, "cpu", side_effect=AssertionError("CUDA graph .cpu()")
            ),
            mock.patch.object(
                torch.Tensor, "item", side_effect=AssertionError("CUDA graph .item()")
            ),
            mock.patch.object(
                torch.Tensor,
                "tolist",
                side_effect=AssertionError("CUDA graph .tolist()"),
            ),
        ):
            _ = indexer.forward(
                h_dec, ql_dec, layer_cache, fmha_dec, attn_dec, is_cuda_graph=True
            )

            q_ver = 2
            h_ver = (torch.randn(bsz * q_ver, hidden, device=dev) * 0.25).to(
                torch.bfloat16
            )
            ql_ver = (torch.randn(bsz * q_ver, q_lora_dim, device=dev) * 0.25).to(
                torch.bfloat16
            )
            cu_kv_ver = torch.tensor(
                [0, 40, 150, 325, 545], device=dev, dtype=torch.int32
            )
            pos_ver = torch.tensor(
                [38, 39, 108, 109, 173, 174, 218, 219], device=dev, dtype=torch.int32
            )
            slots_ver = torch.full((bsz * q_ver,), -1, device=dev, dtype=torch.int32)
            fmha_ver = SimpleNamespace(
                positions_d=pos_ver, slot_mapping=slots_ver, expanded_seq_lens=None
            )
            attn_ver = SimpleNamespace(
                is_prefill=True,
                is_target_verify=True,
                cu_kv_seqlens_device=cu_kv_ver,
                cu_seqlens_device=torch.arange(
                    0, bsz * q_ver + 1, q_ver, device=dev, dtype=torch.int32
                ),
                kv_cache_kernel_block_id_device=bt,
            )
            out_ver = indexer.forward(
                h_ver, ql_ver, layer_cache, fmha_ver, attn_ver, is_cuda_graph=True
            )
            self.assertEqual(tuple(out_ver.shape), (bsz * q_ver, topk))

        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = indexer.forward(
                h_dec, ql_dec, layer_cache, fmha_dec, attn_dec, is_cuda_graph=True
            )
        h_dec.normal_()
        ql_dec.normal_()
        kv_lens_dec.copy_(
            torch.tensor([95, 130, 64, 240], device=dev, dtype=torch.int32)
        )
        pos_dec.copy_(kv_lens_dec - 1)
        slots_dec.copy_(
            (bt[torch.arange(bsz, device=dev), pos_dec // bs] * bs + (pos_dec % bs)).to(
                torch.int32
            )
        )
        g.replay()
        torch.cuda.synchronize()
        ref_dec = indexer.forward(
            h_dec, ql_dec, layer_cache, fmha_dec, attn_dec, is_cuda_graph=False
        )
        for r in range(bsz):
            self.assertEqual(
                {x for x in out_g[r].tolist() if x >= 0},
                {x for x in ref_dec[r].tolist() if x >= 0},
            )

        # 3) Ragged prefill under CUDA graph capture must fail fast instead of calling .cpu().
        attn_rag = SimpleNamespace(
            is_prefill=True,
            is_target_verify=False,
            cu_kv_seqlens_device=torch.tensor([0, 40], device=dev, dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 40], device=dev, dtype=torch.int32),
            kv_cache_kernel_block_id_device=bt,
        )
        with self.assertRaisesRegex(RuntimeError, "CUDA graph"):
            indexer.forward(
                h_dec, ql_dec, layer_cache, fmha_dec, attn_rag, is_cuda_graph=True
            )

    def test_bf16_indexer_variable_q_cu_seqlens_and_draft_prefill_cudagraph(
        self,
    ) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from rtp_llm.models_py.modules.longcat.indexer_bf16 import (
            LongCatBf16Indexer,
            _device_bf16_paged_score_topk,
            _eager_bf16_paged_score_topk,
        )
        from rtp_llm.ops import AttentionConfigs, HWKernelConfig, RopeConfig
        from rtp_llm.ops.compute_ops import LayerKVCache
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(151)
        dev = torch.device("cuda")
        bsz, max_pages, bs, d_head, n_heads, topk = 3, 4, 32, 64, 8, 8
        kv_view = torch.randn((bsz * max_pages, bs, d_head), device=dev, dtype=torch.bfloat16)
        bt = torch.arange(bsz * max_pages, device=dev, dtype=torch.int32).view(bsz, max_pages)
        # Non-uniform variable q_cu_seqlens (including empty req 1 + padding tail tokens [7..9]).
        q_cu = torch.tensor([0, 3, 3, 7], device=dev, dtype=torch.int32)
        kv_lens = torch.tensor([25, 10, 48], device=dev, dtype=torch.int32)
        t_pad = 10
        q = torch.randn((t_pad, n_heads, d_head), device=dev, dtype=torch.bfloat16)
        weights = torch.randn((t_pad, n_heads), device=dev, dtype=torch.float32)

        with (
            mock.patch.object(
                torch.Tensor, "cpu", side_effect=AssertionError("CUDA graph .cpu()")
            ),
            mock.patch.object(
                torch.Tensor, "item", side_effect=AssertionError("CUDA graph .item()")
            ),
            mock.patch.object(
                torch.Tensor,
                "tolist",
                side_effect=AssertionError("CUDA graph .tolist()"),
            ),
        ):
            got = _device_bf16_paged_score_topk(
                q,
                kv_view,
                weights,
                topk,
                kv_lens,
                bt,
                num_init_tokens=2,
                num_local_tokens=8,
                q_cu_seqlens=q_cu,
            )

        ref_active = _eager_bf16_paged_score_topk(
            q[:7],
            kv_view,
            weights[:7],
            topk,
            kv_lens,
            bt,
            cu_seqlens_q=q_cu,
            num_init_tokens=2,
            num_local_tokens=8,
        )
        self.assertEqual(tuple(got.shape), (t_pad, topk))
        self.assertTrue(torch.equal(got[:7], ref_active))
        self.assertTrue((got[7:] == -1).all().item())

        # Full LongCatBf16Indexer.forward draft-prefill under CUDA graph capture.
        rope_cfg = RopeConfig()
        rope_cfg.indexer_is_neox_style = True
        attn_cfg = AttentionConfigs()
        attn_cfg.indexer_head_num = n_heads
        attn_cfg.indexer_head_dim = d_head
        attn_cfg.indexer_topk = topk
        attn_cfg.rope_config = rope_cfg

        hidden, q_lora = 32, 16
        weights_dict = {
            W.mla_indexer_qb_w: torch.randn((q_lora, n_heads * d_head), device=dev, dtype=torch.bfloat16) * 0.05,
            W.mla_indexer_k_w: torch.randn((hidden, d_head), device=dev, dtype=torch.bfloat16) * 0.05,
            W.mla_indexer_k_norm_w: torch.ones((d_head,), device=dev, dtype=torch.bfloat16),
            W.mla_indexer_weights_proj_w: torch.randn((hidden, n_heads), device=dev, dtype=torch.bfloat16) * 0.05,
        }
        cos_sin = torch.randn((256, d_head // 2), device=dev, dtype=torch.float32) * 0.5
        bf16_indexer = LongCatBf16Indexer(
            attn_cfg,
            weights_dict,
            {W.rope_cos_sin_cache: cos_sin},
            layer_idx=0,
            layernorm_eps=1e-5,
            quant_config=None,
            hw_kernel_config=HWKernelConfig(),
        )
        layer_cache = LayerKVCache(
            kv_view.reshape(bsz * max_pages, bs * d_head), bs, 0, "indexer_kv"
        )
        h_dp = torch.randn((t_pad, hidden), device=dev, dtype=torch.bfloat16)
        ql_dp = torch.randn((t_pad, q_lora), device=dev, dtype=torch.bfloat16)
        pos_dp = torch.tensor([22, 23, 24, 0, 0, 0, 0, 0, 0, 0], device=dev, dtype=torch.int32)
        slots_dp = torch.full((t_pad,), -1, device=dev, dtype=torch.int32)
        cu_kv_dp = torch.cat([torch.zeros((1,), device=dev, dtype=torch.int32), kv_lens.cumsum(0).to(torch.int32)])
        fmha_dp = SimpleNamespace(
            positions_d=pos_dp, slot_mapping=slots_dp, expanded_seq_lens=None
        )
        attn_dp = SimpleNamespace(
            is_prefill=True,
            is_target_verify=False,
            is_draft_extend=True,
            cu_kv_seqlens_device=cu_kv_dp,
            cu_seqlens_device=q_cu,
            kv_cache_kernel_block_id_device=bt,
        )
        out_dp = bf16_indexer.forward(
            h_dp, ql_dp, layer_cache, fmha_dp, attn_dp, is_cuda_graph=True
        )
        self.assertEqual(tuple(out_dp.shape), (t_pad, topk))
        self.assertTrue((out_dp[7:] == -1).all().item())

    def test_over_embedding_negative_dummy_token_ids_clamped(self) -> None:
        from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
            build_oe_hash_tables,
            compute_oe_ngram_ids_ragged,
            lookup_quantized_oe,
            write_and_compute_oe_ngram_ids_paged,
        )

        dev = torch.device("cuda")
        mods, weights, table_offsets = build_oe_hash_tables(
            vocab_size=1024,
            oe_vocab_size_ratio=0.5,
            oe_n=5,
            oe_k=4,
            device=dev,
            merged_offsets=True,
        )
        total_rows = int((table_offsets[-1] + mods[-1]).item())
        ids = torch.tensor([-1, 10, -42, 7, 15, -3], device=dev, dtype=torch.int32)
        cu = torch.tensor([0, 3, 6], device=dev, dtype=torch.int32)
        out_rag = compute_oe_ngram_ids_ragged(ids, cu, mods, weights, table_offsets)
        self.assertTrue((out_rag >= table_offsets[:, None]).all().item())
        self.assertTrue(
            (out_rag < (table_offsets + mods)[:, None]).all().item()
        )

        q_tbl = torch.randint(-127, 127, (total_rows, 16), device=dev, dtype=torch.int8)
        scales = torch.ones((total_rows,), device=dev, dtype=torch.float32)
        emb = lookup_quantized_oe(out_rag[0], q_tbl, scales, out_dtype=torch.bfloat16)
        self.assertEqual(tuple(emb.shape), (6, 16))
        self.assertFalse(torch.isnan(emb).any().item())

        oe_kv = torch.zeros((2, 8), device=dev, dtype=torch.int32)
        bt = torch.tensor([[0], [1]], device=dev, dtype=torch.int32)
        pref = torch.tensor([0, 0], device=dev, dtype=torch.int32)
        out_paged = write_and_compute_oe_ngram_ids_paged(
            ids, cu, pref, oe_kv, bt, mods, weights, table_offsets
        )
        self.assertTrue((out_paged >= table_offsets[:, None]).all().item())
        self.assertTrue(
            (out_paged < (table_offsets + mods)[:, None]).all().item()
        )


if __name__ == "__main__":
    unittest.main()
