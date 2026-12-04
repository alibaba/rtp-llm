"""Hy4-flash module oracle and module-TP/EP equivalence CPU tests.

Oracle formulas are transcribed independently from the reference implementation
(transformers PR #50903 @ c2ec850): iHC unit + head, gated MLA + sinks, 3D
M-RoPE, compressed Lightning indexer, l-MoE, Engram, and two-rank TP/EP
virtual-rank equivalence.
"""

import math
import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla, OracleKVCache
from rtp_llm.models_py.modules.hy4flash.engram import (
    Hy4EngramLayer,
    draw_hash_multipliers,
    fp8_round_trip,
    hash_ngrams,
)
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection, Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
from rtp_llm.models_py.modules.hy4flash.moe import Hy4LatentMoe
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.models_py.modules.hy4flash.transformer import tp_gather_hidden
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import _mini_args, _r
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    banked_reducer as _banked_reducer,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    replay_reducer as _replay_reducer,
)
from rtp_llm.utils.model_weight import W, sp_0, sp_id, sp_neg1

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# iHC
# ---------------------------------------------------------------------------


class HcOracleTest(unittest.TestCase):
    def _lw(self, args):
        n, c = args.hc_mult, args.dim
        return {
            W.hy4_hc_attn_fn: _r(2 * n, n * c),
            W.hy4_hc_attn_base: _r(2 * n),
            W.hy4_hc_attn_scale: _r(2),
            W.hy4_hc_ffn_fn: _r(2 * n, n * c),
            W.hy4_hc_ffn_base: _r(2 * n),
            W.hy4_hc_ffn_scale: _r(2),
        }

    def test_hc_matches_reference(self):
        args = _mini_args()
        lw = self._lw(args)
        hc = Hy4HyperConnection(args, lw, "attn")
        n, c, eps, mag = args.hc_mult, args.dim, args.hc_eps, args.hc_magnitude
        streams = _r(5, n, c)

        # --- oracle: transcription of REF HYV4HyperConnection.forward ---
        flat = streams.flatten(1)
        inv_rms = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + args.norm_eps)
        mixes = F.linear(flat, lw[W.hy4_hc_attn_fn]) * inv_rms
        pre_b, post_b = lw[W.hy4_hc_attn_base].split(n, dim=-1)
        pre_scale, post_scale = lw[W.hy4_hc_attn_scale].unbind(0)
        pre_logits, post_logits = mixes.split(n, dim=-1)
        pre_ref = torch.sigmoid(pre_logits * pre_scale + pre_b) + eps
        post_ref = mag * torch.sigmoid(post_logits * post_scale + post_b) + eps
        out_ref = (pre_ref.unsqueeze(-1) * streams).sum(dim=1)

        post, out = hc(streams)
        torch.testing.assert_close(post, post_ref, rtol=0, atol=0)
        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)

    def test_hc_head_matches_reference(self):
        args = _mini_args()
        n, c, eps = args.hc_mult, args.dim, args.hc_eps
        gw = {
            W.hy4_hc_head_fn: _r(n, n * c),
            W.hy4_hc_head_base: _r(n),
            W.hy4_hc_head_scale: _r(1),
        }
        head = Hy4HyperHead(args, gw)
        streams = _r(4, n, c)
        flat = streams.flatten(1)
        inv_rms = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + args.norm_eps)
        mixes = F.linear(flat, gw[W.hy4_hc_head_fn]) * inv_rms
        pre = (
            torch.sigmoid(mixes * gw[W.hy4_hc_head_scale] + gw[W.hy4_hc_head_base])
            + eps
        )
        out_ref = (pre.unsqueeze(-1) * streams).sum(dim=1)
        torch.testing.assert_close(head(streams), out_ref, rtol=0, atol=0)

    def test_combine_matches_reference(self):
        post = _r(3, 2)
        sub = _r(3, 16)
        residual = _r(3, 2, 16)
        merged = Hy4HyperConnection.combine(post, sub, residual)
        expected = post.unsqueeze(-1) * sub.unsqueeze(-2) + residual
        torch.testing.assert_close(merged, expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# rope
# ---------------------------------------------------------------------------


class RopeOracleTest(unittest.TestCase):
    def test_duplicated_halves_and_recomposition(self):
        args = _mini_args()  # rope dim 4, section [1,1,0]
        rope = Hy4Rope(args)
        pos = torch.stack(
            [
                torch.arange(5).view(1, 5).expand(1, 5),
                torch.arange(100, 105).view(1, 5).expand(1, 5),
                torch.arange(200, 205).view(1, 5).expand(1, 5),
            ]
        )  # [3, 1, 5]: t=0..4, h=100.., w=200..
        cos, sin = rope.cos_sin(pos, "indexed_attention")
        # duplicated halves: [f0..f1 | f0..f1]
        torch.testing.assert_close(cos[..., :2], cos[..., 2:], rtol=0, atol=0)
        # recomposition: plane h (100..) lands in slot 1 of each triple;
        # section [1,1,0] -> h covers slot 1, w covers slot 2 (length 3).
        # freqs dims: rope/2 = 2 slots: slot0=t, slot1=h, slot2=w? With
        # section [1,1,0]: h length 1*3=3 idx 1..3 step3 -> idx 1; w idx 2.
        # slot0 = t freq, slot1 = h freq (overwritten), no w slot (0).
        base = 10000.0
        inv = 1.0 / (base ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
        # token 0: t=0, h=100, w=200. slot0 = t freq (0 * inv[0] = 0);
        # slot1 = h freq (100 * inv[1]).
        expected_slot0 = 0.0
        expected_slot1 = 100.0 * inv[1]
        self.assertLess(abs(float(cos[0, 0, 0]) - math.cos(expected_slot0)), 1e-6)
        self.assertLess(abs(float(cos[0, 0, 1]) - math.cos(expected_slot1)), 1e-6)

    def test_apply_matches_ref_interleaved(self):
        """apply_hy4_rope must reproduce the REFERENCE apply_rotary_pos_emb
        (modeling_hy_v4_flash.py:290-330, transformers PR #50903) verbatim:
        interleaved pairing + first-half repeat_interleave(2) + fp32 rotation.

        The original transcription misread the rotation as half-split
        (chunk(2) NeoX pairing) — every layer's attention math then deviated
        from the trained weights while self-consistent tests stayed green
        (review 2026-11-19, P0). This test pins the convention from TWO
        independent sources: a verbatim REF transcription and a
        first-principles rotation identity.
        """
        from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

        q = _r(2, 3, 2, 8)  # [B, S, H, D]
        k = _r(2, 3, 1, 8)
        raw = _r(2, 3, 8)
        cos = raw.cos().unsqueeze(2)  # duplicated-halves [B, S, 1, D]
        sin = raw.sin().unsqueeze(2)

        q_out, k_out = apply_hy4_rope(q, k, cos, sin)

        # --- reference: verbatim transcription of REF apply_rotary_pos_emb ---
        def ref_rotate_half(x):  # REF modeling_hy_v4_flash.py:290-294
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            return torch.stack((-x2, x1), dim=-1).flatten(-2)

        def ref_apply(q_, k_, cos_, sin_):  # REF :297-330 (glm rope style)
            original_dtype = q_.dtype
            cos_ = cos_[..., : cos_.shape[-1] // 2].repeat_interleave(2, dim=-1)
            sin_ = sin_[..., : sin_.shape[-1] // 2].repeat_interleave(2, dim=-1)
            q_embed = (q_.float() * cos_) + (ref_rotate_half(q_).float() * sin_)
            k_embed = (k_.float() * cos_) + (ref_rotate_half(k_).float() * sin_)
            return q_embed.to(original_dtype), k_embed.to(original_dtype)

        q_ref, k_ref = ref_apply(q, k, cos, sin)
        torch.testing.assert_close(q_out, q_ref, rtol=0, atol=0)
        torch.testing.assert_close(k_out, k_ref, rtol=0, atol=0)

        # --- first principles: a uniform angle rotates each (2i, 2i+1) pair
        # by itself. A duplicated-halves table with equal halves gives every
        # lane the same angle, so the 2x2 rotation identity must hold per
        # pair — impossible under the half-split pairing. ---
        d = 8
        angle = 0.7
        x = _r(1, 1, 1, d)
        cos_u = torch.full((1, 1, 1, d), math.cos(angle))
        sin_u = torch.full((1, 1, 1, d), math.sin(angle))
        out, _ = apply_hy4_rope(x, x, cos_u, sin_u)
        c, s = math.cos(angle), math.sin(angle)
        for i in range(0, d, 2):
            self.assertAlmostEqual(
                float(out[0, 0, 0, i]),
                float(x[0, 0, 0, i]) * c - float(x[0, 0, 0, i + 1]) * s,
                places=5,
            )
            self.assertAlmostEqual(
                float(out[0, 0, 0, i + 1]),
                float(x[0, 0, 0, i + 1]) * c + float(x[0, 0, 0, i]) * s,
                places=5,
            )


# ---------------------------------------------------------------------------
# gated MLA attention
# ---------------------------------------------------------------------------


class AttentionOracleTest(unittest.TestCase):
    def _lw(self, args, layer_id):
        heads = args.heads_for(layer_id)
        qk = args.qk_nope + args.qk_rope
        lw = {
            W.hy4_q_a_w: _r(args.q_lora_rank, args.dim),
            W.mla_q_a_ln_gamma: torch.ones(args.q_lora_rank),
            W.hy4_kv_a_w: _r(args.kv_lora_rank + args.qk_rope, args.dim),
            W.mla_kv_a_ln_gamma: torch.ones(args.kv_lora_rank),
            W.hy4_kv_kc: _r(heads * args.qk_nope * args.kv_lora_rank),
            W.hy4_kv_vc: _r(heads * args.v_head * args.kv_lora_rank),
            W.hy4_post_proj_norm: torch.ones(args.dim),
            W.hy4_attn_sink: _r(heads),
        }
        key = args.q_b_key(layer_id)
        lw[key] = _r(heads * qk, args.q_lora_rank)
        lw[args.gate_key(layer_id)] = _r(heads * args.v_head, args.dim)
        lw[args.o_key(layer_id)] = _r(args.dim, heads * args.v_head)
        return lw

    def _reference_forward(self, args, lw, layer_id, hidden, positions, sink):
        """Brute-force REF transcription (indexed shape, no cache)."""
        heads = args.heads_for(layer_id)
        nope, rope_d, v = args.qk_nope, args.qk_rope, args.v_head
        kv_lora = args.kv_lora_rank
        B, S, _ = hidden.shape
        q_resid = F.linear(hidden, lw[W.hy4_q_a_w])
        q_resid = q_resid * torch.rsqrt(
            q_resid.pow(2).mean(-1, keepdim=True) + args.norm_eps
        )
        q = F.linear(q_resid, lw[args.q_b_key(layer_id)]).view(
            B, S, heads, nope + rope_d
        )
        gate = F.linear(hidden, lw[args.gate_key(layer_id)]).view(B, S, heads, v)
        ckv = F.linear(hidden, lw[W.hy4_kv_a_w])
        latent, k_rope = ckv.split([kv_lora, rope_d], dim=-1)
        latent = latent * torch.rsqrt(
            latent.pow(2).mean(-1, keepdim=True) + args.norm_eps
        )
        # rope (indexed, rotate_half)
        inv = 1.0 / (
            args.rope_theta_indexed
            ** (torch.arange(0, rope_d, 2, dtype=torch.float32) / rope_d)
        )
        freqs = positions[..., None].float() * inv
        cos = torch.cat((freqs, freqs), dim=-1).cos()  # [B,S,rope]
        sin = torch.cat((freqs, freqs), dim=-1).sin()
        q_rot = q[..., nope:]
        k_rot = k_rope
        # REF interleaved rotation (modeling_hy_v4_flash.py apply_rotary_pos_emb):
        # fold the duplicated halves to the interleaved layout, rotate (2i,2i+1)
        # pairs in fp32. The old half-split rh() was the P0 misreading.
        cos_i = cos[..., : rope_d // 2].repeat_interleave(2, dim=-1)
        sin_i = sin[..., : rope_d // 2].repeat_interleave(2, dim=-1)
        rh = lambda x: torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
        q_rot = (
            q_rot.float() * cos_i.unsqueeze(2) + rh(q_rot).float() * sin_i.unsqueeze(2)
        ).to(q_rot.dtype)
        k_rot = (k_rot.float() * cos_i + rh(k_rot).float() * sin_i).to(k_rot.dtype)
        # expand kv
        kc = lw[W.hy4_kv_kc].view(heads, nope, kv_lora)
        vc = lw[W.hy4_kv_vc].view(heads, v, kv_lora)
        k_nope = torch.einsum("bkl,hol->bhko", latent, kc)
        value = torch.einsum("bkl,hvl->bhkv", latent, vc)
        key = torch.cat(
            [k_nope, k_rot.unsqueeze(1).expand(B, heads, S, rope_d)], dim=-1
        )
        q_full = torch.cat([q[..., :nope], q_rot], dim=-1).transpose(1, 2)
        scores = torch.matmul(q_full.float(), key.float().transpose(-1, -2)) * (
            (nope + rope_d) ** -0.5
        )
        q_pos = torch.arange(S).unsqueeze(-1)
        k_pos = torch.arange(S)
        mask = k_pos > q_pos
        scores = scores.masked_fill(mask, float("-inf"))
        sink_col = sink.view(1, heads, 1, 1).expand(B, heads, S, 1)
        combined = torch.cat([scores, sink_col], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = torch.softmax(combined, dim=-1)[..., :-1]
        attn = torch.matmul(probs, value.float()).to(value.dtype)
        attn = attn * torch.sigmoid(gate).transpose(1, 2)
        attn = attn.transpose(1, 2).reshape(B, S, heads * v)
        out = F.linear(attn, lw[args.o_key(layer_id)])
        return out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + args.norm_eps)

    def test_indexed_attention_matches_reference(self):
        args = _mini_args()
        layer_id = 0  # indexed, 2 heads
        lw = self._lw(args, layer_id)
        rope = Hy4Rope(args)
        attn = Hy4GatedMla(args, lw, layer_id, rope, indexer=None)
        hidden = _r(2, 5, args.dim)
        positions = torch.arange(5).view(1, 5).expand(1, 5)
        out = attn(hidden, positions, cache=None)
        ref = self._reference_forward(
            args, lw, layer_id, hidden, positions, lw[W.hy4_attn_sink].float()
        )
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    def test_layer0_bf16_exception_via_absent_scales(self):
        """Layer 0 rides the same hy4 fp8-trio keys as every other layer
        (identical split strategies); the BF16 exception is expressed by the
        checkpoint carrying no scale companions — the model layer's
        dequant helper falls back to the raw (already BF16) tensor."""
        args = _mini_args()
        lw = self._lw(args, 0)
        self.assertIn(args.q_b_key(0), lw)
        self.assertEqual(args.q_b_key(0), W.hy4_q_b_w)
        self.assertEqual(args.q_b_key(2), W.hy4_q_b_w)

    def test_sliding_window_mask_semantics(self):
        args = _mini_args()
        layer_id = 1  # sliding, 3 heads, window 4
        lw = self._lw(args, layer_id)
        rope = Hy4Rope(args)
        attn = Hy4GatedMla(args, lw, layer_id, rope)
        # inspect the mask directly: window 4, query global pos p in [0..6)
        mask = attn._sliding_mask(6, 6, torch.float32, torch.device("cpu"))
        # query pos 5 (last) sees keys 2..5 (window includes own position)
        self.assertFalse(bool(mask[0, 0, 5, 5]))
        self.assertFalse(bool(mask[0, 0, 5, 2]))
        self.assertTrue(bool(mask[0, 0, 5, 1]))
        # query pos 3 sees 0..3
        self.assertFalse(bool(mask[0, 0, 3, 0]))
        self.assertTrue(bool(mask[0, 0, 3, 4]))

    def test_cache_incremental_equals_full(self):
        """Prefill vs incremental decode with the oracle cache must agree on
        the last-token output (attention is causal)."""
        args = _mini_args()
        layer_id = 2  # indexed
        lw = self._lw(args, layer_id)
        rope = Hy4Rope(args)
        hidden = _r(1, 6, args.dim)
        positions = torch.arange(6).view(1, 6)
        # full
        attn_full = Hy4GatedMla(args, lw, layer_id, rope)
        out_full = attn_full(hidden, positions, cache=None)
        # incremental
        attn_inc = Hy4GatedMla(args, lw, layer_id, rope)
        cache = OracleKVCache()
        outs = []
        for step in range(6):
            out = attn_inc(
                hidden[:, step : step + 1],
                positions[:, step : step + 1],
                cache=cache,
            )
            outs.append(out)
        out_inc = torch.cat(outs, dim=1)
        torch.testing.assert_close(out_inc, out_full, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# compressed Lightning indexer
# ---------------------------------------------------------------------------


class IndexerOracleTest(unittest.TestCase):
    def _lw(self, args):
        return {
            W.hy4_indexer_wq: _r(
                args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
            ),
            W.hy4_indexer_head_w: _r(args.indexer_heads, args.dim),
            W.hy4_indexer_wk: _r(args.indexer_head_dim, args.dim),
            W.hy4_indexer_token_norm: torch.ones(args.indexer_head_dim),
            W.hy4_indexer_kv_proj: _r(args.indexer_head_dim, args.indexer_head_dim),
            W.hy4_indexer_kgate: _r(args.indexer_head_dim, args.indexer_head_dim),
            W.hy4_indexer_key_norm: torch.ones(args.indexer_head_dim),
            W.hy4_indexer_ape: _r(args.indexer_compress_ratio, args.indexer_head_dim),
        }

    def test_pool_groups_matches_reference(self):
        args = _mini_args()
        idx = Hy4CompressedIndexer(args, self._lw(args), Hy4Rope(args))
        token_keys = _r(2, 6, args.indexer_head_dim)  # 3 groups of 2
        pooled = idx.pool_groups(token_keys)
        # --- oracle ---
        grouped = token_keys.reshape(2, 3, 2, args.indexer_head_dim).float()
        values = F.linear(grouped, idx.key_value_w)
        gates = F.linear(grouped, idx.key_gate_w) + idx.ape
        ref = (values * gates.softmax(dim=2)).sum(dim=2)
        ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + args.norm_eps)
        ref = ref * idx.key_norm
        torch.testing.assert_close(pooled, ref.to(pooled.dtype), rtol=1e-6, atol=1e-6)

    def test_group_recall_matches_bruteforce(self):
        args = _mini_args()
        lw = self._lw(args)
        rope = Hy4Rope(args)
        idx = Hy4CompressedIndexer(args, lw, rope)
        B, S, K = 1, 4, 8  # 4 groups
        hidden = _r(B, S, args.dim)
        q_resid = _r(B, S, args.q_lora_rank)
        group_keys = _r(B, K // 2, args.indexer_head_dim)
        positions = torch.arange(S).view(1, S)
        group_positions = torch.arange(K // 2).view(1, K // 2)
        ratio = args.indexer_compress_ratio
        query_group_index = (torch.arange(S) // ratio).expand(B, -1)
        recall = idx.group_recall(
            hidden, q_resid, group_keys, group_positions, positions, query_group_index
        )
        # --- brute force: recompute scores and topk by hand ---
        heads, D = args.indexer_heads, args.indexer_head_dim
        query = F.linear(q_resid, lw[W.hy4_indexer_wq]).view(B, S, heads, D)
        q_cos, q_sin = rope.cos_sin(positions, "indexed_attention")
        passthrough, rotary = query.split([D - args.qk_rope, args.qk_rope], dim=-1)
        inv = 1.0 / (
            args.rope_theta_indexed
            ** (torch.arange(0, args.qk_rope, 2, dtype=torch.float32) / args.qk_rope)
        )
        freqs = positions[..., None].float() * inv
        # interleaved-layout cos/sin: first half + repeat_interleave(2)
        cos = torch.cat((freqs, freqs), dim=-1).cos()
        cos = cos[..., : args.qk_rope // 2].repeat_interleave(2, dim=-1).unsqueeze(2)
        sin = torch.cat((freqs, freqs), dim=-1).sin()
        sin = sin[..., : args.qk_rope // 2].repeat_interleave(2, dim=-1).unsqueeze(2)
        rh = lambda x: torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
        q_rot = rotary * cos + rh(rotary) * sin
        query = torch.cat([passthrough, q_rot], dim=-1).float()
        g_cos, g_sin = rope.cos_sin(group_positions, "indexed_attention")
        g_cos = (
            g_cos[..., : args.qk_rope // 2].repeat_interleave(2, dim=-1).unsqueeze(2)
        )
        g_sin = (
            g_sin[..., : args.qk_rope // 2].repeat_interleave(2, dim=-1).unsqueeze(2)
        )
        gk = group_keys.unsqueeze(2)
        _, g_rot = gk.split([D - args.qk_rope, args.qk_rope], dim=-1)
        g_rot = g_rot * g_cos + rh(g_rot) * g_sin
        keys = (
            torch.cat([gk[..., : D - args.qk_rope], g_rot], dim=-1).squeeze(2).float()
        )
        head_w = F.linear(hidden, lw[W.hy4_indexer_head_w]).float() * (
            heads**-0.5 * D**-0.5
        )
        scores = F.relu(torch.matmul(query, keys.unsqueeze(1).transpose(-1, -2)))
        logits = torch.matmul(head_w.unsqueeze(-2), scores).squeeze(-2)
        group_ids = torch.arange(K // 2)
        logits = logits.masked_fill(
            group_ids >= query_group_index.unsqueeze(-1), float("-inf")
        )
        ref = logits.topk(min(args.indexer_group_topk - 1, K // 2), dim=-1).indices
        ref = torch.cat([ref, query_group_index.unsqueeze(-1)], dim=-1)
        torch.testing.assert_close(recall, ref, rtol=0, atol=0)

    def test_token_mask_own_group_always_recalled_and_dense_below(self):
        args = _mini_args()
        # candidate_topk = 3 * 2 = 6; use kv_len 8 > 6
        idx = Hy4CompressedIndexer(args, self._lw(args), Hy4Rope(args))
        hidden = _r(1, 1, args.dim)
        q_resid = _r(1, 1, args.q_lora_rank)
        token_keys = _r(1, 8, args.indexer_head_dim)
        positions = torch.arange(1).view(1, 1)
        mask = idx.token_mask(hidden, q_resid, token_keys, positions, positions, 8)
        # query at global slot 7 -> own group 3 -> its 2 tokens always kept
        self.assertTrue(bool(mask[0, 0, 6]))
        self.assertTrue(bool(mask[0, 0, 7]))
        # group 0 closed before the query, but recall is score-based: just
        # check the count is exactly the recall budget (4 groups * 2 tokens).
        self.assertEqual(int(mask.sum()), 3 * 2)  # 3 recalled groups x 2 tokens
        # dense below threshold
        mask_small = idx.token_mask(
            hidden, q_resid, token_keys, positions, positions, 6
        )
        self.assertEqual(int(mask_small.sum()), 6)


# ---------------------------------------------------------------------------
# P2 batched overloads: per-request kv_lens vs the scalar forms, row-exact
# ---------------------------------------------------------------------------


class BatchedMaskTest(unittest.TestCase):
    """Per-request [B, 1, S, K] masks vs the scalar version, row-exact
    (bool, atol=0) — including early-window lengths and pad columns."""

    def _lw(self, args, layer_id):
        heads = args.heads_for(layer_id)
        qk = args.qk_nope + args.qk_rope
        return {
            W.hy4_q_a_w: _r(args.q_lora_rank, args.dim),
            W.mla_q_a_ln_gamma: torch.ones(args.q_lora_rank),
            W.hy4_kv_a_w: _r(args.kv_lora_rank + args.qk_rope, args.dim),
            W.mla_kv_a_ln_gamma: torch.ones(args.kv_lora_rank),
            W.hy4_kv_kc: _r(heads * args.qk_nope * args.kv_lora_rank),
            W.hy4_kv_vc: _r(heads * args.v_head * args.kv_lora_rank),
            W.hy4_post_proj_norm: torch.ones(args.dim),
            W.hy4_attn_sink: _r(heads),
            args.q_b_key(layer_id): _r(heads * qk, args.q_lora_rank),
            args.gate_key(layer_id): _r(heads * args.v_head, args.dim),
            args.o_key(layer_id): _r(args.dim, heads * args.v_head),
        }

    def test_sliding_mask_batched_equals_scalar_rows(self):
        args = _mini_args()  # layer 1: sliding, window 4
        attn = Hy4GatedMla(args, self._lw(args, 1), 1, Hy4Rope(args))
        S, K = 2, 9  # K > every kv_len: pad columns exist in every row
        kv_lens = torch.tensor([9, 4, 3])  # full, early-frame, early window
        batched = attn._sliding_mask(kv_lens, S, K, torch.device("cpu"))
        self.assertEqual(tuple(batched.shape), (3, 1, S, K))
        for i, kv in enumerate((9, 4, 3)):
            scalar = attn._sliding_mask(int(kv), S, K, torch.device("cpu"))
            self.assertEqual(tuple(scalar.shape), (1, 1, S, K))
            self.assertTrue(torch.equal(batched[i], scalar[0]))

    def test_causal_mask_batched_equals_scalar_rows(self):
        args = _mini_args()  # layer 0: indexed
        attn = Hy4GatedMla(args, self._lw(args, 0), 0, Hy4Rope(args))
        S, K = 2, 9
        kv_lens = torch.tensor([9, 4, 3])
        batched = attn._causal_mask(kv_lens, S, K, torch.device("cpu"))
        self.assertEqual(tuple(batched.shape), (3, 1, S, K))
        for i, kv in enumerate((9, 4, 3)):
            scalar = attn._causal_mask(int(kv), S, K, torch.device("cpu"))
            self.assertTrue(torch.equal(batched[i], scalar[0]))

    def test_sliding_mask_legacy_dtype_call_unchanged(self):
        """The M1-oracle call form ``_sliding_mask(kv_len, S, dtype,
        device)`` (dtype in the K slot, historically unused) must keep its
        exact semantics — the frozen oracle tests call it verbatim."""
        args = _mini_args()
        attn = Hy4GatedMla(args, self._lw(args, 1), 1, Hy4Rope(args))
        mask = attn._sliding_mask(6, 6, torch.float32, torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (1, 1, 6, 6))
        # query pos 5 (last) sees keys 2..5 (window includes own position)
        self.assertFalse(bool(mask[0, 0, 5, 5]))
        self.assertFalse(bool(mask[0, 0, 5, 2]))
        self.assertTrue(bool(mask[0, 0, 5, 1]))
        # query pos 3 sees 0..3
        self.assertFalse(bool(mask[0, 0, 3, 0]))
        self.assertTrue(bool(mask[0, 0, 3, 4]))


class TokenMaskBatchedTest(unittest.TestCase):
    """token_mask's kv_lens [B] overload vs the scalar path, row-exact,
    with mixed above/below candidate_topk (=6) lengths — pinning the
    dense-on-max short-circuit and the mixed-batch all-True correction."""

    def _lw(self, args):
        return {
            W.hy4_indexer_wq: _r(
                args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
            ),
            W.hy4_indexer_head_w: _r(args.indexer_heads, args.dim),
            W.hy4_indexer_wk: _r(args.indexer_head_dim, args.dim),
            W.hy4_indexer_token_norm: torch.ones(args.indexer_head_dim),
            W.hy4_indexer_kv_proj: _r(args.indexer_head_dim, args.indexer_head_dim),
            W.hy4_indexer_kgate: _r(args.indexer_head_dim, args.indexer_head_dim),
            W.hy4_indexer_key_norm: torch.ones(args.indexer_head_dim),
            W.hy4_indexer_ape: _r(args.indexer_compress_ratio, args.indexer_head_dim),
        }

    def _idx(self):
        args = _mini_args()
        return args, Hy4CompressedIndexer(args, self._lw(args), Hy4Rope(args))

    def test_batched_matches_scalar_mixed_lengths(self):
        args, idx = self._idx()
        B, S, K = 3, 2, 10
        hidden = _r(B, S, args.dim)
        q_resid = _r(B, S, args.q_lora_rank)
        token_keys = _r(B, K, args.indexer_head_dim)
        kv_lens = torch.tensor([10, 5, 7])  # sparse, dense, sparse
        positions = (
            kv_lens[:, None] - S + torch.arange(S)
        ).long()  # per-request absolute query positions
        indexer_pos = torch.arange(K).view(1, -1).expand(B, -1)
        batched = idx.token_mask(
            hidden, q_resid, token_keys, positions, indexer_pos, kv_lens
        )
        self.assertEqual(tuple(batched.shape), (B, S, K))
        for i, kv in enumerate((10, 5, 7)):
            scalar = idx.token_mask(
                hidden[i : i + 1],
                q_resid[i : i + 1],
                token_keys[i : i + 1],
                positions[i : i + 1],
                indexer_pos[i : i + 1],
                int(kv),
            )
            if int(kv) <= args.candidate_topk:
                # dense row: scalar width is its kv_len; the batched mixed
                # correction pins all-True on the live prefix
                self.assertEqual(tuple(scalar.shape), (1, S, int(kv)))
                self.assertTrue(bool(scalar.all()))
                self.assertTrue(bool(batched[i, :, :kv].all()))
            else:
                self.assertTrue(torch.equal(batched[i], scalar[0]))
                # own (tail) group always recalled, also under padding —
                # per query row (S > 1 spans multiple groups)
                for s in range(S):
                    qgi = (kv - S + s) // args.indexer_compress_ratio
                    lo = qgi * args.indexer_compress_ratio
                    hi = min(lo + args.indexer_compress_ratio, kv)
                    self.assertTrue(bool(batched[i, s, lo:hi].all()))

    def test_dense_short_circuit_on_batch_max(self):
        """max(kv_lens) <= candidate_topk short-circuits the whole batch
        into the dense all-True mask at the padded read width."""
        args, idx = self._idx()
        B, S, K = 2, 1, 8
        hidden = _r(B, S, args.dim)
        q_resid = _r(B, S, args.q_lora_rank)
        token_keys = _r(B, K, args.indexer_head_dim)
        positions = torch.zeros(B, S, dtype=torch.long)
        indexer_pos = torch.arange(K).view(1, -1)
        mask = idx.token_mask(
            hidden,
            q_resid,
            token_keys,
            positions,
            indexer_pos,
            torch.tensor([5, 4]),
        )
        self.assertEqual(tuple(mask.shape), (B, S, K))
        self.assertTrue(bool(mask.all()))


# ---------------------------------------------------------------------------
# ℓ-MoE
# ---------------------------------------------------------------------------


class MoeOracleTest(unittest.TestCase):
    def _lw(self, args):
        E, inter, latent = (
            args.n_routed_experts,
            args.moe_inter_dim,
            args.routed_expert_hidden,
        )
        return {
            W.moe_gate: _r(E, args.dim),
            W.e_score_correction_b: _r(E),
            W.moe_w1: _r(E, 2 * inter, latent),
            W.moe_w2: _r(E, latent, inter),
            W.hy4_routed_expert_down_w: _r(latent, args.dim),
            W.hy4_routed_expert_up_w: _r(args.dim, latent),
            W.hy4_shared_w1: _r(inter, args.dim),
            W.hy4_shared_w2: _r(args.dim, inter),
            W.hy4_shared_w3: _r(inter, args.dim),
            W.hy4_moe_norm: torch.ones(args.dim),
        }

    def test_route_matches_reference(self):
        args = _mini_args()
        moe = Hy4LatentMoe(args, self._lw(args), use_fused_moe=False)
        hidden = _r(2, 3, args.dim)
        weights, indices, _ = moe.route(hidden)
        flat = hidden.reshape(-1, args.dim)
        logits = F.linear(flat.float(), moe.gate_w.float())
        scores = logits.sigmoid()
        choice = scores + moe.bias
        ref_w, ref_i = torch.topk(
            choice, args.n_activated_experts, dim=-1, sorted=False
        )
        ref_w = scores.gather(1, ref_i)
        ref_w = ref_w / (ref_w.sum(-1, keepdim=True) + 1e-20) * args.route_scale
        torch.testing.assert_close(indices, ref_i, rtol=0, atol=0)
        torch.testing.assert_close(weights, ref_w, rtol=1e-6, atol=1e-6)

    def test_forward_matches_reference(self):
        args = _mini_args()
        lw = self._lw(args)
        moe = Hy4LatentMoe(args, lw, use_fused_moe=False)
        hidden = _r(1, 4, args.dim)
        out = moe(hidden)
        # --- oracle ---
        flat = hidden.reshape(-1, args.dim)
        logits = F.linear(flat.float(), lw[W.moe_gate].float())
        scores = logits.sigmoid()
        choice = scores + lw[W.e_score_correction_b].float()
        _, top_i = torch.topk(choice, args.n_activated_experts, dim=-1, sorted=False)
        top_w = scores.gather(1, top_i)
        top_w = top_w / (top_w.sum(-1, keepdim=True) + 1e-20) * args.route_scale
        latent_in = F.linear(flat, lw[W.hy4_routed_expert_down_w])
        routed = torch.zeros_like(latent_in)
        for t in range(flat.shape[0]):
            for slot in range(args.n_activated_experts):
                e = int(top_i[t, slot])
                gu = F.linear(latent_in[t : t + 1], lw[W.moe_w1][e])
                gate, up = gu.chunk(2, dim=-1)
                gate = gate.clamp(max=args.swiglu_limit)
                up = up.clamp(min=-args.swiglu_limit, max=args.swiglu_limit)
                act = F.silu(gate) * up
                routed[t] += F.linear(act, lw[W.moe_w2][e]).squeeze(0) * top_w[t, slot]
        routed_out = F.linear(routed, lw[W.hy4_routed_expert_up_w])
        shared = F.linear(
            F.silu(F.linear(flat, lw[W.hy4_shared_w1]))
            * F.linear(flat, lw[W.hy4_shared_w3]),
            lw[W.hy4_shared_w2],
        )
        combined = (routed_out + shared).view(1, 4, args.dim)
        ref = combined * torch.rsqrt(
            combined.pow(2).mean(-1, keepdim=True) + args.norm_eps
        )
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    def test_swiglu_clamp_active(self):
        args = _mini_args(swiglu_limit=0.5)
        lw = self._lw(args)
        moe = Hy4LatentMoe(args, lw, use_fused_moe=False)
        x = torch.randn(1, 3, args.dim)
        out = moe(x)
        self.assertFalse(torch.isnan(out).any())


# ---------------------------------------------------------------------------
# engram
# ---------------------------------------------------------------------------


class EngramOracleTest(unittest.TestCase):
    def _weights(self, args):
        n, c = args.hc_mult, args.dim
        head_dim = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        flat_dim = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
        return {
            "value_proj_w": _r(c, flat_dim),
            "value_proj_b": _r(c),
            "key_projs": [_r(c, flat_dim) for _ in range(n)],
            "key_biases": [_r(c) for _ in range(n)],
            "norm_key": [torch.ones(c) for _ in range(n)],
            "norm_query": [torch.ones(c) for _ in range(n)],
            "head_norms": [torch.ones(head_dim) for _ in range(4)],
            "pre_gamma": torch.ones(c),
            "per_hc_scales": [_r(c) for _ in range(n)],
        }

    def test_multipliers_match_reference_draw(self):
        # REF: default_rng(seed + 10007 * layer_id_one_based), bounded odd
        import numpy as np

        seed, layer, vocab = 0, 2, 10
        half = max(1, np.iinfo(np.int64).max // vocab // 2)
        gen = np.random.default_rng(seed + 10007 * layer)
        drawn = gen.integers(0, half, size=3, dtype=np.int64)
        ref = torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)
        torch.testing.assert_close(
            draw_hash_multipliers(seed, layer, vocab), ref, rtol=0, atol=0
        )

    def test_hash_matches_manual(self):
        primes = [3, 5, 7, 11]
        lookup = torch.arange(10, dtype=torch.int32)
        mult = torch.tensor([11, 13, 17], dtype=torch.int64)
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64)
        ids = hash_ngrams(ngram, lookup, mult, torch.tensor(primes), 3, 2, lookup[2])
        # order 2: id[t]*m0 ^ id[t-1]*m1, mod 3 and 5
        m0, m1, m2 = 11, 13, 17
        for t in range(3):
            a, b, c = int(ngram[0, t, 0]), int(ngram[0, t, 1]), int(ngram[0, t, 2])
            o2 = (a * m0) ^ (b * m1)
            o3 = (a * m0) ^ (b * m1) ^ (c * m2)
            self.assertEqual(int(ids[0, t, 0]), o2 % 3)
            self.assertEqual(int(ids[0, t, 1]), o2 % 5)
            self.assertEqual(int(ids[0, t, 2]), o3 % 7)
            self.assertEqual(int(ids[0, t, 3]), o3 % 11)

    def test_fp8_round_trip_formula(self):
        x = _r(4, 8)
        out = fp8_round_trip(x)
        info = torch.finfo(torch.float8_e4m3fn)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
        q = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(
            x.dtype
        ) * scale
        torch.testing.assert_close(out, q, rtol=0, atol=0)

    def test_forward_matches_reference(self):
        args = _mini_args()
        weights = self._weights(args)
        primes = [3, 5, 7, 11]
        head_dim = 4
        table = _r(sum(primes), head_dim)
        lookup = torch.arange(10, dtype=torch.int32)
        layer = Hy4EngramLayer(args, 1, weights, table, lookup)
        B, S, N, C = 1, 3, args.hc_mult, args.dim
        streams = _r(B, S, N, C)
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64)
        mask = torch.tensor([[True, True, False]])
        out = layer(streams, ngram, mask)
        # masked position (S index 2) contributes zero on every stream
        self.assertTrue(torch.all(out[:, 2, :, :] == 0))
        self.assertFalse(torch.all(out[:, 0, :, :] == 0))

    def test_prequant_bit_identical_to_round_trip(self):
        """Tier-A pre-quant (quantize once, dequant on read) must be
        bit-identical to the per-read fp8_round_trip path — the ~2x host
        memory saving buys zero numerical change."""
        import torch as _t

        from rtp_llm.models_py.modules.hy4flash.engram import fp8_round_trip

        args = _mini_args(engram_fp8_embedding=False)
        weights = self._weights(args)
        primes = [3, 5, 7, 11]
        head_dim = 4
        table = _r(sum(primes), head_dim)
        lookup = _t.arange(10, dtype=_t.int32)
        ngram = _t.tensor(
            [[[1, 3, 4], [2, 5, 6], [4, 4, 4], [7, 1, 2]]], dtype=_t.int64
        )

        # pre-quant layer: same quantization applied once at init
        args_q = _mini_args(engram_fp8_embedding=True)
        layer_q = Hy4EngramLayer(args_q, 1, weights, table.clone(), lookup)
        self.assertIsNone(layer_q.table, "pre-quant frees the bf16 table")
        self.assertIsNotNone(layer_q.table_q)

        # reference: the per-read round-trip over the gathered bf16 rows,
        # hashed with the LAYER's own multipliers and read at its offsets
        ids = hash_ngrams(
            ngram,
            lookup,
            layer_q.multipliers,
            layer_q.head_vocab_sizes,
            layer_q.max_ngram,
            layer_q.n_head_per_ngram,
            layer_q.pad_compressed,
        )
        ref_rows = table[(ids + layer_q.offsets).reshape(-1)].view(*ids.shape, head_dim)
        ref = fp8_round_trip(ref_rows.float()).to(ref_rows.dtype)
        got = layer_q._lookup(ids)
        self.assertTrue(_t.equal(got, ref), "pre-quant read must be bit-identical")

    def test_forward_gate_and_branch_formula(self):
        """Spot-check the gate + branch math on the unmasked positions."""
        args = _mini_args(engram_fp8_embedding=False)
        weights = self._weights(args)
        primes = [3, 5, 7, 11]
        head_dim = 4
        table = _r(sum(primes), head_dim)
        lookup = torch.arange(10, dtype=torch.int32)
        layer = Hy4EngramLayer(args, 1, weights, table, lookup)
        B, S, N, C = 1, 2, args.hc_mult, args.dim
        streams = _r(B, S, N, C)
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6]]], dtype=torch.int64)
        mask = torch.ones(B, S, dtype=torch.bool)
        out = layer(streams, ngram, mask)
        # rebuild the oracle at one position/channel
        ids = hash_ngrams(
            ngram,
            lookup,
            layer.multipliers,
            layer.head_vocab_sizes,
            3,
            2,
            layer.pad_compressed,
        )
        rows = table[(ids + layer.offsets).reshape(-1)].view(*ids.shape, head_dim)
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

        normed = torch.stack(
            [
                hy4_rmsnorm(rows[..., h, :], layer.head_norms[h], args.norm_eps)
                for h in range(4)
            ],
            dim=-2,
        ).flatten(-2)
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

        flat = normed
        c = 0
        key = hy4_rmsnorm(
            F.linear(flat, layer.key_projs[c]) + layer.key_biases[c],
            layer.norm_key[c],
            args.norm_eps,
        )
        query = hy4_rmsnorm(streams[:, :, c, :], layer.norm_query[c], args.norm_eps)
        gate = (key.float() * query.float()).sum(dim=-1) * (C**-0.5)
        gate = torch.sigmoid(gate.abs().clamp(min=1e-6).sqrt() * torch.sign(gate))
        main = F.linear(flat, layer.value_proj_w) + layer.value_proj_b
        main = layer.pre_gamma * (
            main
            * torch.rsqrt(main.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(
                main.dtype
            )
        )
        expected_c = gate.unsqueeze(-1) * main + layer.per_hc_scales[c] * main
        torch.testing.assert_close(out[:, :, c, :], expected_c, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# weight builders + the rank slicers (the loader-strategy transcripts)
# ---------------------------------------------------------------------------


def _attn_lw(args: Hy4Args, layer_id: int):
    heads = args.heads_for(layer_id)
    qk = args.qk_nope + args.qk_rope
    lw = {
        W.hy4_q_a_w: _r(args.q_lora_rank, args.dim),
        W.mla_q_a_ln_gamma: torch.ones(args.q_lora_rank),
        W.hy4_kv_a_w: _r(args.kv_lora_rank + args.qk_rope, args.dim),
        W.mla_kv_a_ln_gamma: torch.ones(args.kv_lora_rank),
        W.hy4_kv_kc: _r(heads * args.qk_nope * args.kv_lora_rank),
        W.hy4_kv_vc: _r(heads * args.v_head * args.kv_lora_rank),
        W.hy4_post_proj_norm: torch.ones(args.dim),
        W.hy4_attn_sink: _r(heads),
    }
    lw[args.q_b_key(layer_id)] = _r(heads * qk, args.q_lora_rank)
    lw[args.gate_key(layer_id)] = _r(heads * args.v_head, args.dim)
    lw[args.o_key(layer_id)] = _r(args.dim, heads * args.v_head)
    return lw


def _slice_attn_lw(args: Hy4Args, lw, layer_id: int, tp: int, rank: int):
    """Rank slice of the head-major attention weights — the exact tensor the
    loader hands the module under the corrected hy4 strategies (q_b/kc/vc/
    gate/sink row head-blocks, o_w input-column head-blocks)."""
    heads = args.heads if args.is_indexed(layer_id) else args.swa_heads
    local = heads // tp
    qk, nope, v = args.qk_nope + args.qk_rope, args.qk_nope, args.v_head
    out = dict(lw)
    out[args.q_b_key(layer_id)] = lw[args.q_b_key(layer_id)][
        rank * local * qk : (rank + 1) * local * qk
    ].contiguous()
    out[args.gate_key(layer_id)] = lw[args.gate_key(layer_id)][
        rank * local * v : (rank + 1) * local * v
    ].contiguous()
    out[args.o_key(layer_id)] = lw[args.o_key(layer_id)][
        :, rank * local * v : (rank + 1) * local * v
    ].contiguous()
    out[W.hy4_kv_kc] = (
        lw[W.hy4_kv_kc]
        .view(heads, nope, args.kv_lora_rank)[rank * local : (rank + 1) * local]
        .reshape(-1)
        .contiguous()
    )
    out[W.hy4_kv_vc] = (
        lw[W.hy4_kv_vc]
        .view(heads, v, args.kv_lora_rank)[rank * local : (rank + 1) * local]
        .reshape(-1)
        .contiguous()
    )
    out[W.hy4_attn_sink] = lw[W.hy4_attn_sink][rank * local : (rank + 1) * local]
    return out


def _moe_lw(args: Hy4Args):
    E, inter, latent = (
        args.n_routed_experts,
        args.moe_inter_dim,
        args.routed_expert_hidden,
    )
    return {
        W.moe_gate: _r(E, args.dim),
        W.e_score_correction_b: _r(E),
        W.moe_w1: _r(E, 2 * inter, latent),
        W.moe_w2: _r(E, latent, inter),
        W.hy4_routed_expert_down_w: _r(latent, args.dim),
        W.hy4_routed_expert_up_w: _r(args.dim, latent),
        W.hy4_shared_w1: _r(inter, args.dim),
        W.hy4_shared_w2: _r(args.dim, inter),
        W.hy4_shared_w3: _r(inter, args.dim),
        W.hy4_moe_norm: torch.ones(args.dim),
    }


def _slice_moe_lw(args: Hy4Args, lw, ep: int, rank: int):
    """Contiguous expert-window slice (get_selected_experts mapping)."""
    out = dict(lw)
    n_local = args.n_routed_experts // ep
    out[W.moe_w1] = lw[W.moe_w1][rank * n_local : (rank + 1) * n_local].contiguous()
    out[W.moe_w2] = lw[W.moe_w2][rank * n_local : (rank + 1) * n_local].contiguous()
    return out


def _tp_args(args: Hy4Args, **kw) -> Hy4Args:
    return replace(args, **kw)


# ---------------------------------------------------------------------------
# args: local head counts + loud failures
# ---------------------------------------------------------------------------


class HeadsForTpTest(unittest.TestCase):
    def test_local_counts_per_layer_type(self):
        args = _mini_args(heads=4, swa_heads=2)
        self.assertEqual(args.heads_for(0), 4)  # indexed, full at tp=1
        self.assertEqual(args.heads_for(1), 2)  # sliding, full at tp=1
        tp2 = _tp_args(args, tp_size=2)
        self.assertEqual(tp2.heads_for(0), 2)  # indexed local
        self.assertEqual(tp2.heads_for(1), 1)  # sliding local

    def test_non_divisible_heads_fail_loud(self):
        bad = _tp_args(_mini_args(heads=4, swa_heads=3), tp_size=2)
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_HEADS"):
            bad.heads_for(1)  # sliding 3 heads not divisible by 2


# ---------------------------------------------------------------------------
# attention module-TP
# ---------------------------------------------------------------------------


class AttentionTpEquivalenceTest(unittest.TestCase):
    def _case(self, layer_id: int):
        args = _mini_args(heads=4, swa_heads=2)
        lw = _attn_lw(args, layer_id)
        rope = Hy4Rope(args)
        hidden = _r(2, 5, args.dim)
        positions = torch.arange(5).view(1, 5)
        ref = Hy4GatedMla(args, lw, layer_id, rope)(hidden, positions)

        bank = []
        outputs = {}
        # rank 1 first (capture), rank 0 second (replay-sum) — see the
        # module docstring for why the order matters.
        for rank in (1, 0):
            attn = Hy4GatedMla(
                _tp_args(args, tp_size=2, tp_rank=rank),
                _slice_attn_lw(args, lw, layer_id, 2, rank),
                layer_id,
                rope,
            )
            attn.tp_all_reduce = (
                _banked_reducer(bank) if rank == 1 else _replay_reducer(bank)
            )
            outputs[rank] = attn(hidden, positions)
        self.assertEqual(len(bank), 0)  # every banked partial was consumed
        torch.testing.assert_close(outputs[0], ref, rtol=1e-5, atol=1e-5)

    def test_indexed_layer_tp2_equals_tp1(self):
        self._case(0)  # indexed: 4 heads -> 2 local

    def test_sliding_layer_tp2_equals_tp1(self):
        self._case(1)  # sliding: 2 heads -> 1 local

    def test_unsliced_weights_fail_loud(self):
        args = _mini_args(heads=4, swa_heads=2)
        lw = _attn_lw(args, 0)
        # full-head weights + local-head args: the view/linear shape checks
        # must raise (a tp_size that the loader did not shard for).
        with self.assertRaises(RuntimeError):
            Hy4GatedMla(_tp_args(args, tp_size=2, tp_rank=0), lw, 0, Hy4Rope(args))


# ---------------------------------------------------------------------------
# MoE module-EP
# ---------------------------------------------------------------------------


class MoeEpEquivalenceTest(unittest.TestCase):
    def _case(self, n_activated: int):
        args = _mini_args(heads=4, swa_heads=2, n_activated_experts=n_activated)
        lw = _moe_lw(args)
        hidden = _r(2, 3, args.dim)
        ref = Hy4LatentMoe(args, lw, use_fused_moe=False)(hidden)

        bank = []
        outputs = {}
        for rank in (1, 0):
            moe = Hy4LatentMoe(
                _tp_args(args, ep_size=2, ep_rank=rank),
                _slice_moe_lw(args, lw, 2, rank),
                use_fused_moe=False,
            )
            moe.tp_all_reduce = (
                _banked_reducer(bank) if rank == 1 else _replay_reducer(bank)
            )
            outputs[rank] = moe(hidden)
        self.assertEqual(len(bank), 0)
        torch.testing.assert_close(outputs[0], ref, rtol=1e-5, atol=1e-5)

    def test_full_coverage_ep2_equals_ep1(self):
        # topk == E: every expert is routed on every token — both ranks
        # contribute deterministically, the reduce is always exercised.
        self._case(4)

    def test_random_topk_ep2_equals_ep1(self):
        # topk 2 of 4: whatever the router picks, non-local slots
        # contribute zero locally and the replayed sum restores them.
        self._case(2)

    def test_fused_moe_needs_fp8_weights(self):
        # The DEFAULT fused arm with a correctly rank-sliced bf16 (non-fp8)
        # weight dict fails loud on the executor contract keys BEFORE any
        # CUDA import (the layout invariant passes; the missing fp8/scale
        # keys are what fire); the EP mapping itself is equivalence-tested
        # on the GPU lane
        # (hy4flash_fused_moe_equivalence_test.FusedMoeEpEquivalenceTest).
        args = _tp_args(_mini_args(heads=4, swa_heads=2), ep_size=2)
        lw = _slice_moe_lw(args, _moe_lw(args), 2, 0)
        with self.assertRaisesRegex(KeyError, "HY4_FUSED_MOE_WEIGHTS"):
            Hy4LatentMoe(args, lw)

    def test_unsplit_expert_stack_refused(self):
        args = _mini_args(heads=4, swa_heads=2)
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_EP_LAYOUT"):
            Hy4LatentMoe(
                _tp_args(args, ep_size=2, ep_rank=0), _moe_lw(args)
            )  # full 4-expert stack; ep wants 2 local

    def test_indivisible_expert_num_refused(self):
        args = _mini_args(heads=4, swa_heads=2, n_routed_experts=5)
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_EP_EXPERTS"):
            Hy4LatentMoe(_tp_args(args, ep_size=2), {})


# ---------------------------------------------------------------------------
# embedding hidden-dim gather
# ---------------------------------------------------------------------------


class TpGatherHiddenTest(unittest.TestCase):
    def test_gather_rebuilds_full_rows(self):
        args = _mini_args(heads=4, swa_heads=2)
        vocab, C, tp = args.vocab_size, args.dim, 2
        full = _r(vocab, C)
        ids = torch.randint(0, vocab, (2, 5))
        local_r0 = full[:, : C // 2][ids]
        local_r1 = full[:, C // 2 :][ids]
        # rank-major all_gather replay: [tp * rows, C / tp]
        gathered = tp_gather_hidden(
            local_r0,
            tp,
            gather=lambda f: torch.cat([f, local_r1.reshape(-1, C // 2)], dim=0),
        )
        torch.testing.assert_close(gathered, full[ids], rtol=0, atol=0)

    def test_tp1_passthrough(self):
        local = _r(3, 4, 8)
        self.assertIs(tp_gather_hidden(local, 1), local)


# ---------------------------------------------------------------------------
# loader strategy table: the pinned module-TP decomposition
# ---------------------------------------------------------------------------


class StrategyTablePinsTest(unittest.TestCase):
    def test_hy4_entries_pin_module_tp_decomposition(self):
        pins = {
            # head-split rows / input cols + per-head sink
            W.hy4_q_b_w: sp_0,
            W.hy4_q_b_s: sp_0,
            W.hy4_gate_w: sp_0,
            W.hy4_gate_s: sp_0,
            W.hy4_o_w: sp_neg1,
            W.hy4_o_s: sp_neg1,
            W.hy4_kv_kc: sp_0,
            W.hy4_kv_vc: sp_0,
            W.hy4_attn_sink: sp_0,
            # replicated (MLA shared projections / norms)
            W.hy4_q_a_w: sp_id,
            W.hy4_kv_a_w: sp_id,
            W.hy4_post_proj_norm: sp_id,
            # replicated ℓ-MoE wrapper + shared/dense experts (EP owns the
            # expert memory; SiLU forbids input-side partial splits)
            W.hy4_routed_expert_down_w: sp_id,
            W.hy4_routed_expert_up_w: sp_id,
            W.hy4_shared_w1: sp_id,
            W.hy4_shared_w2: sp_id,
            W.hy4_shared_w3: sp_id,
            W.hy4_dense_w1: sp_id,
            W.hy4_dense_w2: sp_id,
            W.hy4_dense_w3: sp_id,
            # raw expert tensors + scales: EP window via MoeAtomicWeight /
            # model-side window slicing — never ffn-tp
            W.hy4_moe_gate_up_w: sp_id,
            W.hy4_moe_gate_up_s: sp_id,
            W.hy4_moe_down_w: sp_id,
            W.hy4_moe_down_s: sp_id,
        }
        for key, want in pins.items():
            self.assertIs(W.gpt_style_tp_strategy[key], want, f"strategy for {key}")

    def test_pinned_strategies_slice_head_blocks(self):
        """The pinned strategies must produce EXACTLY the module-expected
        slices (the same blocks _slice_attn_lw feeds the equivalence tests
        above) — on both layer shapes."""
        args = _mini_args(heads=4, swa_heads=2)
        for layer_id in (0, 1):
            heads = args.heads if args.is_indexed(layer_id) else args.swa_heads
            qk, v = args.qk_nope + args.qk_rope, args.v_head
            q_b = _r(heads * qk, args.q_lora_rank)
            gate = _r(heads * v, args.dim)
            o = _r(args.dim, heads * v)
            sink = _r(heads)
            local = heads // 2
            for rank in range(2):
                kw = dict(tp=2, tp_rank=rank)
                self.assertTrue(
                    torch.equal(
                        sp_0(q_b, **kw),
                        q_b[rank * local * qk : (rank + 1) * local * qk],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        sp_0(gate, **kw),
                        gate[rank * local * v : (rank + 1) * local * v],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        sp_neg1(o, **kw),
                        o[:, rank * local * v : (rank + 1) * local * v],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        sp_0(sink, **kw), sink[rank * local : (rank + 1) * local]
                    )
                )


class Hy4TokenDsaAndFullWidthMoeOracleTest(unittest.TestCase):
    """CPU math oracles for Hy4-FP8 extensions:
    * token-level DSA indexer (Hy4TokenIndexer: LayerNorm eps=1e-6,
      trailing-64 interleaved M-RoPE on k before caching and on q,
      H^-0.5 * D^-0.5 head weighting, causal top-k with -1 short-row tail);
    * index sharing across full -> shared layers in Hy4Transformer (and
      fail-loud HY4_INDEXER_SHARE if layer 0 is shared);
    * full-width non-latent MoE (routed_expert_hidden=0, no combine_output_norm)
      and non-sandwich attention / dense MLP (post_proj_norm=None, post_fc2_norm=None).
    """

    def _hy4_args(self, **kw) -> Hy4Args:
        base = dict(
            n_layers=3,
            layer_types=["indexed_attention"] * 3,
            indexer_types=["full", "shared", "full"],
            mlp_layer_types=["dense", "sparse", "sparse"],
            use_compressed_indexer=False,
            sandwich_norm=False,
            routed_expert_hidden=0,
            sliding_window=0,
            indexer_heads=4,
            indexer_head_dim=8,
            index_topk=4,
        )
        base.update(kw)
        args = _mini_args(**base)
        args.fused_moe_executor = False
        return args

    def _indexer_lw(self, args: Hy4Args):
        return {
            W.hy4_indexer_wq: _r(
                args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
            ),
            W.hy4_indexer_wk: _r(args.indexer_head_dim, args.dim),
            W.hy4_indexer_key_norm: torch.ones(args.indexer_head_dim)
            + _r(args.indexer_head_dim) * 0.1,
            W.hy4_indexer_key_norm_b: _r(args.indexer_head_dim) * 0.1,
            W.hy4_indexer_head_w: _r(args.indexer_heads, args.dim),
        }

    def test_token_indexer_keys_and_topk_match_reference(self):
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4TokenIndexer
        from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

        torch.manual_seed(11)
        args = self._hy4_args(index_topk=4)
        lw = self._indexer_lw(args)
        rope = Hy4Rope(args)
        idx = Hy4TokenIndexer(args, lw, rope)

        B, S, K = 2, 3, 10
        hidden_k = _r(B, K, args.dim)
        pos_k = torch.arange(K).view(1, 1, K).expand(3, B, K)
        keys = idx.token_keys(hidden_k, pos_k)

        # Manual oracle for token_keys: LayerNorm(eps=1e-6) + trailing-rope M-RoPE
        k_ref = F.linear(hidden_k, lw[W.hy4_indexer_wk])
        k_ref = F.layer_norm(
            k_ref.float(),
            (args.indexer_head_dim,),
            lw[W.hy4_indexer_key_norm].float(),
            lw[W.hy4_indexer_key_norm_b].float(),
            1e-6,
        ).to(hidden_k.dtype)
        cos_k, sin_k = rope.cos_sin(pos_k, "indexed_attention")
        kp, kr = k_ref.split(
            [args.indexer_head_dim - args.qk_rope, args.qk_rope], dim=-1
        )
        kr_rot, _ = apply_hy4_rope(kr.unsqueeze(2), kr.unsqueeze(2), cos_k, sin_k)
        k_ref = torch.cat([kp, kr_rot.squeeze(2)], dim=-1)
        torch.testing.assert_close(keys, k_ref, rtol=0, atol=0)

        # Mixed-length batch: req 0 has kv_len=3 (short <= topk=4), req 1 has kv_len=10 (long > topk=4).
        hidden_q = _r(B, S, args.dim)
        q_resid = _r(B, S, args.q_lora_rank)
        pos_q = (
            torch.stack([torch.arange(0, 3), torch.arange(7, 10)], dim=0)
            .unsqueeze(0)
            .expand(3, B, S)
        )
        kv_lens = torch.tensor([3, 10], dtype=torch.long)

        got = idx.topk_indices(
            hidden_q,
            q_resid,
            keys,
            pos_q,
            kv_lens,
            kv_limit=10,
            allow_dense_shortcut=False,
            use_fp8_kernel=False,
        )
        self.assertEqual(tuple(got.shape), (B, S, 4))
        self.assertEqual(got.dtype, torch.int32)
        # Req 0 (short rows: causal lengths 1, 2, 3 <= topk=4): exact [0..len-1, -1...]
        self.assertEqual(got[0, 0].tolist(), [0, -1, -1, -1])
        self.assertEqual(got[0, 1].tolist(), [0, 1, -1, -1])
        self.assertEqual(got[0, 2].tolist(), [0, 1, 2, -1])

        # Req 1 (long rows: causal lengths 8, 9, 10 > topk=4): manual FP32 score oracle.
        q_ref = F.linear(q_resid, lw[W.hy4_indexer_wq]).view(
            B, S, args.indexer_heads, args.indexer_head_dim
        )
        cos_q, sin_q = rope.cos_sin(pos_q, "indexed_attention")
        qp, qr = q_ref.split(
            [args.indexer_head_dim - args.qk_rope, args.qk_rope], dim=-1
        )
        qr_rot, _ = apply_hy4_rope(qr, qr, cos_q, sin_q)
        q_ref = torch.cat([qp, qr_rot], dim=-1)
        hw = F.linear(hidden_q, lw[W.hy4_indexer_head_w]).float() * (
            args.indexer_heads**-0.5 * args.indexer_head_dim**-0.5
        )
        scores = F.relu(
            torch.matmul(q_ref.float(), k_ref.float().unsqueeze(1).transpose(-1, -2))
        )
        logits = torch.matmul(hw.unsqueeze(-2), scores).squeeze(-2)
        for s_idx, rlen in enumerate((8, 9, 10)):
            row_logits = logits[1, s_idx].clone()
            row_logits[rlen:] = float("-inf")
            ref_top = row_logits.topk(4, dim=-1).indices.to(torch.int32)
            self.assertEqual(got[1, s_idx].tolist(), ref_top.tolist())
            self.assertTrue(((got[1, s_idx] >= 0) & (got[1, s_idx] < rlen)).all())

        # Dense shortcut when kv_limit <= topk.
        self.assertIsNone(
            idx.topk_indices(
                hidden_q[:, :1],
                q_resid[:, :1],
                keys[:, :3],
                pos_q[:, :, :1],
                torch.tensor([3, 3]),
                kv_limit=3,
                allow_dense_shortcut=True,
                use_fp8_kernel=False,
            )
        )

    def test_full_width_moe_and_no_sandwich_norm_oracle(self):
        """routed_expert_hidden=0 + combine_output_norm=None + post_fc2_norm=None
        + post_proj_norm=None match the reference equations directly."""
        from rtp_llm.models_py.modules.hy4flash.block import Hy4DenseMlp

        torch.manual_seed(13)
        args = self._hy4_args(routed_expert_hidden=0, sandwich_norm=False)
        C, inter, E = args.dim, args.moe_inter_dim, args.n_routed_experts
        lw_moe = {
            W.moe_gate: _r(E, C),
            W.e_score_correction_b: _r(E),
            W.moe_w1: _r(E, 2 * inter, C),
            W.moe_w2: _r(E, C, inter),
            W.hy4_shared_w1: _r(inter, C),
            W.hy4_shared_w2: _r(C, inter),
            W.hy4_shared_w3: _r(inter, C),
        }
        moe = Hy4LatentMoe(args, lw_moe, use_fused_moe=False)
        self.assertIsNone(moe.routed_down)
        self.assertIsNone(moe.routed_up)
        self.assertIsNone(moe.combine_norm)
        x = _r(2, 4, C)
        got = moe(x)
        # Oracle: route + per-expert directly in C space + shared expert (no norm).
        flat = x.reshape(-1, C)
        scores = F.linear(flat.float(), lw_moe[W.moe_gate].float()).sigmoid()
        _, topk_idx = torch.topk(
            scores + lw_moe[W.e_score_correction_b].float(),
            args.n_activated_experts,
            dim=-1,
        )
        w = scores.gather(1, topk_idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * args.route_scale
        routed_ref = torch.zeros_like(flat)
        for t in range(flat.shape[0]):
            for slot in range(args.n_activated_experts):
                e = int(topk_idx[t, slot])
                gu = F.linear(flat[t : t + 1], lw_moe[W.moe_w1][e])
                g, u = gu.chunk(2, dim=-1)
                g = g.clamp(max=args.swiglu_limit)
                u = u.clamp(min=-args.swiglu_limit, max=args.swiglu_limit)
                out_e = F.linear(F.silu(g) * u, lw_moe[W.moe_w2][e])
                routed_ref[t] += (out_e[0] * w[t, slot]).to(routed_ref.dtype)
        shared_ref = F.linear(
            F.silu(F.linear(flat, lw_moe[W.hy4_shared_w1]))
            * F.linear(flat, lw_moe[W.hy4_shared_w3]),
            lw_moe[W.hy4_shared_w2],
        )
        torch.testing.assert_close(
            got, (routed_ref + shared_ref).view_as(x), rtol=1e-5, atol=1e-5
        )

        # Non-sandwich dense MLP (no post_fc2_norm).
        lw_dense = {
            W.hy4_dense_w1: _r(args.dense_inter_dim, C),
            W.hy4_dense_w2: _r(C, args.dense_inter_dim),
            W.hy4_dense_w3: _r(args.dense_inter_dim, C),
        }
        dense = Hy4DenseMlp(args, lw_dense)
        self.assertIsNone(dense.post_fc2_norm)
        ref_dense = F.linear(
            F.silu(F.linear(x, lw_dense[W.hy4_dense_w1]))
            * F.linear(x, lw_dense[W.hy4_dense_w3]),
            lw_dense[W.hy4_dense_w2],
        )
        torch.testing.assert_close(dense(x), ref_dense, rtol=0, atol=0)

    def test_transformer_index_sharing_and_layer0_guard(self):
        """Full -> shared layers share exact topk_indices and shared layers
        never call cache.update_indexer; layer 0 shared raises HY4_INDEXER_SHARE."""
        from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer

        torch.manual_seed(17)
        args = self._hy4_args(
            n_layers=3,
            layer_types=["indexed_attention"] * 3,
            indexer_types=["full", "shared", "full"],
            mlp_layer_types=["dense", "sparse", "sparse"],
            index_topk=3,
        )
        C, H, qk, v = args.dim, args.heads, args.qk_nope + args.qk_rope, args.v_head
        gw = {
            W.embedding: _r(args.vocab_size, C),
            W.final_ln_gamma: torch.ones(C),
            W.hy4_hc_head_fn: _r(args.hc_mult, args.hc_mult * C),
            W.hy4_hc_head_base: _r(args.hc_mult),
            W.hy4_hc_head_scale: _r(1),
        }
        lws = []
        for lid in range(3):
            lw = {
                W.hy4_q_a_w: _r(args.q_lora_rank, C),
                W.mla_q_a_ln_gamma: torch.ones(args.q_lora_rank),
                args.q_b_key(lid): _r(H * qk, args.q_lora_rank),
                W.hy4_kv_a_w: _r(args.kv_lora_rank + args.qk_rope, C),
                W.mla_kv_a_ln_gamma: torch.ones(args.kv_lora_rank),
                W.hy4_kv_kc: _r(H, args.qk_nope, args.kv_lora_rank),
                W.hy4_kv_vc: _r(H, v, args.kv_lora_rank),
                args.gate_key(lid): _r(H * v, C),
                args.o_key(lid): _r(C, H * v),
                W.hy4_attn_sink: _r(H),
                W.pre_ln_gamma: torch.ones(C),
                W.post_ln_gamma: torch.ones(C),
                W.hy4_hc_attn_fn: _r(2 * args.hc_mult, args.hc_mult * C),
                W.hy4_hc_attn_base: _r(2 * args.hc_mult),
                W.hy4_hc_attn_scale: _r(2),
                W.hy4_hc_ffn_fn: _r(2 * args.hc_mult, args.hc_mult * C),
                W.hy4_hc_ffn_base: _r(2 * args.hc_mult),
                W.hy4_hc_ffn_scale: _r(2),
            }
            if args.has_own_indexer(lid):
                lw.update(self._indexer_lw(args))
            if args.is_sparse_mlp(lid):
                lw.update(
                    {
                        W.moe_gate: _r(args.n_routed_experts, C),
                        W.e_score_correction_b: _r(args.n_routed_experts),
                        W.moe_w1: _r(args.n_routed_experts, 2 * args.moe_inter_dim, C),
                        W.moe_w2: _r(args.n_routed_experts, C, args.moe_inter_dim),
                        W.hy4_shared_w1: _r(args.moe_inter_dim, C),
                        W.hy4_shared_w2: _r(C, args.moe_inter_dim),
                        W.hy4_shared_w3: _r(args.moe_inter_dim, C),
                    }
                )
            else:
                lw.update(
                    {
                        W.hy4_dense_w1: _r(args.dense_inter_dim, C),
                        W.hy4_dense_w2: _r(C, args.dense_inter_dim),
                        W.hy4_dense_w3: _r(args.dense_inter_dim, C),
                    }
                )
            lws.append(lw)

        tr = Hy4Transformer(args, gw, lws)
        self.assertIsNotNone(tr.blocks[0].attn.indexer)
        self.assertIsNone(tr.blocks[1].attn.indexer)
        self.assertTrue(tr.blocks[1].attn.is_shared_indexer)
        self.assertIsNotNone(tr.blocks[2].attn.indexer)
        self.assertIsNone(tr.blocks[0].attn.post_norm)

        # Spy on layer 1's received shared_topk_indices & cache.update_indexer calls.
        seen_by_layer1 = []
        orig_l1 = tr.blocks[1].attn._forward_impl

        def _spy_l1(*a, **kw):
            seen_by_layer1.append(
                kw["shared_topk_indices"] if "shared_topk_indices" in kw else None
            )
            return orig_l1(*a, **kw)

        tr.blocks[1].attn._forward_impl = _spy_l1

        cache = OracleKVCache()
        ids = torch.randint(0, args.vocab_size, (1, 6))  # S=6 > index_topk=3
        out = tr(input_ids=ids, cache=cache)
        self.assertEqual(tuple(out.shape), (1, 6, C))
        # Only full layers (0 and 2) wrote to cache.token_keys; layer 1 never touched it.
        self.assertEqual(sorted(cache.token_keys.keys()), [0, 2])
        self.assertEqual(len(seen_by_layer1), 1)
        self.assertIsNotNone(seen_by_layer1[0])
        self.assertEqual(tuple(seen_by_layer1[0].shape), (1, 6, 3))

        # Incremental decode step (S=1, K=7 > index_topk=3).
        next_id = torch.randint(0, args.vocab_size, (1, 1))
        pos = torch.full((3, 1, 1), 6, dtype=torch.long)
        out_dec = tr(input_ids=next_id, position_ids=pos, cache=cache)
        self.assertEqual(tuple(out_dec.shape), (1, 1, C))
        self.assertEqual(sorted(cache.token_keys.keys()), [0, 2])
        self.assertEqual(tuple(seen_by_layer1[1].shape), (1, 1, 3))

        # Layer 0 cannot be "shared" without a preceding full indexer.
        bad_args = self._hy4_args(indexer_types=["shared", "full", "full"])
        with self.assertRaisesRegex(ValueError, "HY4_INDEXER_SHARE"):
            Hy4Transformer(bad_args, gw, lws)


if __name__ == "__main__":
    unittest.main()
