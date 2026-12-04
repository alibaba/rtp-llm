"""Hy4-flash DFLY draft module CPU oracle tests.

Tests the draft module math against independent transcriptions of the
reference DFLY formulas (fusion, hidden correction, plain-residual draft
layer, reuse-mask attention, and propose loop) on seeded random weights.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash.attention import OracleKVCache
from rtp_llm.models_py.modules.hy4flash.dfly import (
    DflyW,
    Hy4DflyArgs,
    Hy4DflyAttention,
    Hy4DflyConfidenceHead,
    Hy4DflyDenseMlp,
    Hy4DflyDraft,
    Hy4DflyFusion,
    Hy4DflyHiddenCorrection,
    Hy4DflyLayer,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import _mini_args, _r
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_dfly_args as _mini_dfly_args,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_dfly_global_weights as _gw,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_dfly_layer_weights as _layer_lw,
)
from rtp_llm.utils.model_weight import W

torch.manual_seed(3)


# ---------------------------------------------------------------------------
# independent vLLM-formula transcriptions
# ---------------------------------------------------------------------------


def _rms(x, gamma, eps):
    """hy4_rmsnorm transcription: fp32 interior, gamma multiply, cast back."""
    dtype = x.dtype
    out = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * gamma.float()).to(dtype)


def _rope_cos_sin(theta, rope_dim, positions):
    """Plain (equal-plane) rope table — with [B, S] positions Hy4Rope's
    3-plane recomposition is the identity, so this matches the module."""
    inv = 1.0 / (
        theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)
    )
    freqs = positions[..., None].float() * inv
    # REF interleaved layout (modeling_hy_v4_flash.py apply_rotary_pos_emb):
    # the duplicated halves are folded to first-half + repeat_interleave(2);
    # the rotation pairs (2i, 2i+1). The old half-split helpers transcribed
    # the P0 misreading (review 2026-11-19).
    cos = torch.cat((freqs, freqs), dim=-1).cos()
    sin = torch.cat((freqs, freqs), dim=-1).sin()
    cos = cos[..., : rope_dim // 2].repeat_interleave(2, dim=-1)
    sin = sin[..., : rope_dim // 2].repeat_interleave(2, dim=-1)
    return cos, sin


def _rotate_half(x, rope_dim):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _fusion_ref(gw, eps, anchors, target_hidden):
    """vLLM HYV4DFlyFusion.forward (dfly.py:93-99)."""
    e = _rms(anchors, gw[DflyW.FUSION_ENORM], eps)
    h = _rms(target_hidden, gw[DflyW.FUSION_HNORM], eps)
    fused = F.linear(torch.cat((e, h), dim=-1), gw[DflyW.FUSION_EH_PROJ])
    return anchors + gw[DflyW.FUSION_GATE] * fused


def _correction_ref(gw, eps, hidden, prev_embed):
    """vLLM HYV4DFlyHiddenCorrection.forward (dfly.py:130-138), gate/up
    split form (checkpoint layout)."""
    hn = _rms(hidden, gw[DflyW.CORR_HIDDEN_NORM], eps)
    en = _rms(prev_embed, gw[DflyW.CORR_EMBED_NORM], eps)
    combined = torch.cat((hn, en), dim=-1)
    gate = F.linear(combined, gw[DflyW.CORR_GATE_PROJ])
    up = F.linear(combined, gw[DflyW.CORR_UP_PROJ])
    return hidden + F.linear(F.silu(gate) * up, gw[DflyW.CORR_DOWN_PROJ])


def _dfly_attention_ref(
    args, lw, layer_id, hidden, positions, latent_hist, rope_hist, history_indices
):
    """Brute-force draft-attention transcription: gated MLA + sinks with the
    DFly reuse mask over a pre-populated shared history (latent_hist /
    rope_hist carry the target's POST-rope history rows)."""
    heads = args.heads_for(layer_id)
    nope, rope_d, v = args.qk_nope, args.qk_rope, args.v_head
    kv_lora = args.kv_lora_rank
    B, S, C = hidden.shape
    q_resid = _rms(
        F.linear(hidden, lw[W.hy4_q_a_w]), lw[W.mla_q_a_ln_gamma], args.norm_eps
    )
    q = F.linear(q_resid, lw[W.hy4_q_b_w]).view(B, S, heads, nope + rope_d)
    gate = F.linear(hidden, lw[W.hy4_gate_w]).view(B, S, heads, v)
    ckv = F.linear(hidden, lw[W.hy4_kv_a_w])
    latent, k_rope = ckv.split([kv_lora, rope_d], dim=-1)
    latent = _rms(latent, lw[W.mla_kv_a_ln_gamma], args.norm_eps)
    cos, sin = _rope_cos_sin(args.rope_theta_indexed, rope_d, positions)
    q_rot = q[..., nope:]
    q_rot = q_rot * cos.unsqueeze(2) + _rotate_half(q_rot, rope_d) * sin.unsqueeze(2)
    k_rot = k_rope * cos + _rotate_half(k_rope, rope_d) * sin

    latent_full = torch.cat((latent_hist, latent), dim=1)
    rope_full = torch.cat((rope_hist, k_rot), dim=1)
    K = latent_full.shape[1]
    kc = lw[W.hy4_kv_kc].view(heads, nope, kv_lora)
    vc = lw[W.hy4_kv_vc].view(heads, v, kv_lora)
    k_nope = torch.einsum("bkl,hol->bhko", latent_full, kc)
    value = torch.einsum("bkl,hvl->bhkv", latent_full, vc)
    key = torch.cat(
        [k_nope, rope_full.unsqueeze(1).expand(B, heads, K, rope_d)], dim=-1
    )
    q_full = torch.cat([q[..., :nope], q_rot], dim=-1).transpose(1, 2)
    scores = torch.matmul(q_full.float(), key.float().transpose(-1, -2)) * (
        (nope + rope_d) ** -0.5
    )

    # reuse mask (dfly_inputs.py:161-213): history ids + local window + block
    block_start = K - S
    window = int(args.context_local_window)
    rows = torch.arange(K)
    visible = torch.zeros(B, S, K, dtype=torch.bool)
    visible[:, :, block_start:] = rows[None, None, block_start:] <= (
        block_start + torch.arange(S).view(1, S, 1)
    )
    visible |= ((rows >= block_start - window) & (rows < block_start))[None, None, :]
    if history_indices is None:
        visible |= (rows < block_start - window)[None, None, :]
    else:
        idx = history_indices.long()
        ok = (idx >= 0) & (idx < block_start - window)
        for b in range(B):
            visible[b][:, idx[b][ok[b]]] = True
    scores = scores.masked_fill(~visible[:, None, :, :], float("-inf"))

    sink = lw[W.hy4_attn_sink].float()
    sink_col = sink.view(1, heads, 1, 1).expand(B, heads, S, 1)
    combined = torch.cat([scores, sink_col], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probs = torch.softmax(combined, dim=-1)[..., :-1]
    attn = torch.matmul(probs, value.float())
    attn = attn * torch.sigmoid(gate).transpose(1, 2)
    attn = attn.transpose(1, 2).reshape(B, S, heads * v)
    out = F.linear(attn, lw[W.hy4_o_w])
    return _rms(out, lw[W.hy4_post_proj_norm], args.norm_eps)


def _dfly_layer_ref(
    args, lw, layer_id, hidden, positions, latent_hist, rope_hist, history_indices
):
    """Plain pre-norm residual draft layer (dfly.py:297-312)."""
    normed = _rms(hidden, lw[W.pre_ln_gamma], args.norm_eps)
    attn_out = _dfly_attention_ref(
        args, lw, layer_id, normed, positions, latent_hist, rope_hist, history_indices
    )
    hidden = hidden + attn_out
    normed = _rms(hidden, lw[W.post_ln_gamma], args.norm_eps)
    mlp = F.linear(
        F.silu(F.linear(normed, lw[W.hy4_dense_w1]))
        * F.linear(normed, lw[W.hy4_dense_w3]),
        lw[W.hy4_dense_w2],
    )
    return hidden + mlp


def _history_for(args, B, K, layer_ids):
    """Random shared-history cache rows: latent [B, K, kv_lora] and
    post-rope rope keys [B, K, rope] at positions 0..K-1."""
    out = {}
    for layer_id in layer_ids:
        latent = _r(B, K, args.kv_lora_rank)
        k_raw = _r(B, K, args.qk_rope)
        cos, sin = _rope_cos_sin(
            args.rope_theta_indexed,
            args.qk_rope,
            torch.arange(K).view(1, K).expand(B, K),
        )
        rope = k_raw * cos + _rotate_half(k_raw, args.qk_rope) * sin
        out[layer_id] = (latent, rope)
    return out


def _seeded_cache(history, layer_ids):
    cache = OracleKVCache()
    for layer_id in layer_ids:
        latent, rope = history[layer_id]
        cache.latent[layer_id] = latent.clone()
        cache.rope[layer_id] = rope.clone()
    return cache


# ---------------------------------------------------------------------------
# args + key contract
# ---------------------------------------------------------------------------


class DflyArgsTest(unittest.TestCase):
    def test_generic_fp8_keys_on_every_layer(self):
        args = _mini_dfly_args()
        for layer_id in range(args.n_layers):
            self.assertEqual(args.q_b_key(layer_id), W.hy4_q_b_w)
            self.assertEqual(args.gate_key(layer_id), W.hy4_gate_w)
            self.assertEqual(args.o_key(layer_id), W.hy4_o_w)

    def test_draft_schedule_invariants(self):
        args = _mini_dfly_args()
        self.assertEqual(args.layer_types, ["indexed_attention"] * args.n_layers)
        self.assertEqual(args.mlp_layer_types, ["dense"] * args.n_layers)
        self.assertEqual(args.query_width, args.num_speculative_tokens + 1)
        self.assertEqual(args.heads_for(0), args.heads)

    def test_fail_loud_schedule(self):
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_LAYER_TYPES"):
            _mini_dfly_args(layer_types=["sliding_attention", "indexed_attention"])
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_MLP_TYPES"):
            _mini_dfly_args(mlp_layer_types=["sparse", "dense"])
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_TARGET_LAYERS"):
            _mini_dfly_args(target_kv_layers=[5])
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_FUSION_MODE"):
            _mini_dfly_args(mtp_fusion_mode="slot1")
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_CONFIG"):
            _mini_dfly_args(num_speculative_tokens=0)


def _fake_model_config(text):
    def _opt(key, default=None):
        return text[key] if key in text else default

    attn = SimpleNamespace(
        head_num=int(_opt("num_attention_heads", 32)),
        q_lora_rank=int(_opt("q_lora_rank", 1024)),
        kv_lora_rank=int(_opt("kv_lora_rank", 512)),
        nope_head_dim=int(_opt("qk_nope_head_dim", 192)),
        rope_head_dim=int(_opt("qk_rope_head_dim", 64)),
        v_head_dim=int(_opt("v_head_dim", 256)),
    )
    return SimpleNamespace(
        hy4_config=text,
        attn_config=attn,
        num_layers=int(text["num_hidden_layers"]),
        hidden_size=int(text["hidden_size"]),
        vocab_size=int(_opt("vocab_size", 120832)),
        layernorm_eps=1e-5,
        expert_num=int(_opt("n_routed_experts", 512)),
        moe_k=int(_opt("num_experts_per_tok", 16)),
        n_shared_experts=int(_opt("n_shared_experts", 1)),
        moe_inter_size=int(_opt("moe_intermediate_size", 1536)),
        routed_scaling_factor=3.998,
        hc_mult=int(_opt("hc_mult", 4)),
        hc_eps=float(_opt("hc_eps", 1e-6)),
        gen_num_per_cycle=0,
        is_mtp=False,
        mm_model_config=SimpleNamespace(mm_sep_tokens=[]),
    )


def _real_text_config():
    """The dfly-relevant slice of the released config.json (top-level dfly_*
    keys + the target geometry the derivation validates against)."""
    return {
        "num_hidden_layers": 42,
        "hidden_size": 3072,
        "vocab_size": 120832,
        "num_attention_heads": 32,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "sliding_window": 512,
        "mrope_section": [12, 10, 10],
        "routed_expert_hidden_size": 1536,
        "moe_intermediate_size": 1536,
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        "dfly_target_index_layer": [25, 29, 33, 37, 41],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "dfly_enable_hidden_correction": True,
        "dfly_mtp_fusion": "slot0",
        "dfly_context_local_window": None,
    }


class DflyFromModelConfigTest(unittest.TestCase):
    def test_derives_real_config(self):
        args = Hy4DflyArgs.from_model_config(
            _fake_model_config(_real_text_config()), num_speculative_tokens=5
        )
        self.assertEqual(args.n_layers, 5)
        self.assertEqual(args.query_width, 6)
        self.assertEqual(args.target_kv_layers, [25, 29, 33, 37, 41])
        self.assertEqual(args.target_index_layers, [25, 29, 33, 37, 41])
        self.assertEqual(args.target_index_topk, 2048)
        self.assertEqual(args.mask_token_id, 120009)
        self.assertEqual(args.context_local_window, 0)
        self.assertTrue(args.enable_hidden_correction)
        self.assertEqual(args.heads, 32)
        self.assertEqual(args.dim, 3072)
        self.assertEqual(args.q_b_key(0), W.hy4_q_b_w)

    def test_fail_loud_missing_key(self):
        text = _real_text_config()
        del text["dfly_mask_token_id"]
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_CONFIG"):
            Hy4DflyArgs.from_model_config(_fake_model_config(text))

    def test_fail_loud_target_out_of_range(self):
        text = _real_text_config()
        text["dfly_target_kv_layers"] = [25, 29, 33, 37, 42]
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_TARGET_LAYERS"):
            Hy4DflyArgs.from_model_config(_fake_model_config(text))


# ---------------------------------------------------------------------------
# module oracles (random weights)
# ---------------------------------------------------------------------------


class FusionOracleTest(unittest.TestCase):
    def test_fusion_matches_vllm_formula(self):
        args = _mini_dfly_args()
        gw = _gw(args)
        fusion = Hy4DflyFusion(args, gw)
        anchors = _r(4, args.dim)
        target_hidden = _r(4, args.dim)
        out = fusion(anchors, target_hidden)
        ref = _fusion_ref(gw, args.norm_eps, anchors, target_hidden)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_fusion_fail_loud_shapes(self):
        args = _mini_dfly_args()
        gw = _gw(args)
        gw[DflyW.FUSION_EH_PROJ] = _r(args.dim, args.dim)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_SHAPE"):
            Hy4DflyFusion(args, gw)


class HiddenCorrectionOracleTest(unittest.TestCase):
    def test_correction_matches_vllm_formula(self):
        args = _mini_dfly_args()
        gw = _gw(args)
        correction = Hy4DflyHiddenCorrection(args, gw)
        hidden = _r(4, args.dim)
        prev_embed = _r(4, args.dim)
        out = correction(hidden, prev_embed)
        ref = _correction_ref(gw, args.norm_eps, hidden, prev_embed)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_correction_fail_loud_shapes(self):
        args = _mini_dfly_args()
        gw = _gw(args)
        gw[DflyW.CORR_DOWN_PROJ] = _r(2 * args.dim, args.dim)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_SHAPE"):
            Hy4DflyHiddenCorrection(args, gw)


class ConfidenceHeadTest(unittest.TestCase):
    def test_confidence_sigmoid_linear(self):
        args = _mini_dfly_args()
        gw = _gw(args)
        head = Hy4DflyConfidenceHead(args, gw)
        hidden = _r(4, args.dim)
        logits = head.logits(hidden)
        self.assertEqual(tuple(logits.shape), (4, 1))
        ref = F.linear(hidden, gw[DflyW.CONF_WEIGHT], gw[DflyW.CONF_BIAS])
        torch.testing.assert_close(logits, ref, rtol=0, atol=0)
        conf = head.confidence(hidden)
        self.assertEqual(tuple(conf.shape), (4,))
        self.assertTrue(((conf > 0) & (conf < 1)).all())
        torch.testing.assert_close(conf, torch.sigmoid(ref).squeeze(-1), rtol=0, atol=0)

    def test_confidence_fail_loud_shapes(self):
        args = _mini_dfly_args()
        gw = _gw(args)
        gw[DflyW.CONF_WEIGHT] = _r(2, args.dim)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_SHAPE"):
            Hy4DflyConfidenceHead(args, gw)


class DenseMlpOracleTest(unittest.TestCase):
    def test_mlp_matches_reference(self):
        args = _mini_dfly_args()
        lw = _layer_lw(args, 0)
        mlp = Hy4DflyDenseMlp(args, lw)
        x = _r(3, 5, args.dim)
        ref = F.linear(
            F.silu(F.linear(x, lw[W.hy4_dense_w1])) * F.linear(x, lw[W.hy4_dense_w3]),
            lw[W.hy4_dense_w2],
        )
        torch.testing.assert_close(mlp(x), ref, rtol=0, atol=0)
        self.assertEqual(mlp.inter, args.dense_inter_dim)

    def test_mlp_fail_loud_shapes(self):
        args = _mini_dfly_args()
        lw = _layer_lw(args, 0)
        lw[W.hy4_dense_w2] = _r(args.dim, 2 * args.dense_inter_dim)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_SHAPE"):
            Hy4DflyDenseMlp(args, lw)


class ReuseMaskTest(unittest.TestCase):
    def _attn(self, args, layer_id=0):
        lw = _layer_lw(args, layer_id)
        return Hy4DflyAttention(args, lw, layer_id, Hy4Rope(args))

    def test_history_window_block_visibility(self):
        # B=2, S=3, K=10 -> block rows 7..9; history ids in [0, 7).
        args = _mini_dfly_args()
        attn = self._attn(args)
        history = torch.tensor([[0, 5, 9, -1], [1, 2, 8, 3]])
        mask = attn._reuse_mask(2, 3, 10, history, torch.device("cpu"))  # [B,1,S,K]
        visible = ~mask[:, 0]
        expected = {
            (0, 0): {0, 5, 7},
            (0, 1): {0, 5, 7, 8},
            (0, 2): {0, 5, 7, 8, 9},
            (1, 0): {1, 2, 3, 7},
            (1, 1): {1, 2, 3, 7, 8},
            (1, 2): {1, 2, 3, 7, 8, 9},
        }
        for (b, s), want in expected.items():
            got = {int(k) for k in visible[b, s].nonzero().flatten()}
            self.assertEqual(got, want, f"request {b} query offset {s}")

    def test_local_window_semantics(self):
        # w=2, block rows 7..9: window rows 5,6 always visible; history ids
        # are kept only if < 5 (dfly_inputs.py:200-204).
        args = _mini_dfly_args(context_local_window=2)
        attn = self._attn(args)
        self.assertEqual(attn.dfly_window, 2)
        history = torch.tensor([[3, 4, 5, 6, 9]])
        mask = attn._reuse_mask(1, 3, 10, history, torch.device("cpu"))
        visible = ~mask[0, 0]
        got = {int(k) for k in visible[0].nonzero().flatten()}
        self.assertEqual(got, {3, 4, 5, 6, 7})

    def test_none_history_sees_full_history(self):
        args = _mini_dfly_args()
        attn = self._attn(args)
        mask = attn._reuse_mask(1, 3, 10, None, torch.device("cpu"))
        visible = ~mask[0, 0]
        got = {int(k) for k in visible[2].nonzero().flatten()}
        self.assertEqual(got, set(range(10)))

    def test_fail_loud_bad_history_shape(self):
        args = _mini_dfly_args()
        attn = self._attn(args)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
            attn._reuse_mask(
                2, 3, 10, torch.zeros(3, 4, dtype=torch.long), torch.device("cpu")
            )


class DraftAttentionOracleTest(unittest.TestCase):
    def test_attention_with_history_matches_reference(self):
        args = _mini_dfly_args()
        layer_id = 0
        lw = _layer_lw(args, layer_id)
        rope = Hy4Rope(args)
        attn = Hy4DflyAttention(args, lw, layer_id, rope)
        B, K, S = 2, 6, 3
        history = _history_for(args, B, K, [layer_id])
        latent_hist, rope_hist = history[layer_id]
        history_indices = torch.tensor([[0, 3, 5, -1], [1, 2, 4, 5]])
        cache = _seeded_cache(history, [layer_id])
        hidden = _r(B, S, args.dim)
        positions = torch.arange(K, K + S).view(1, S).expand(B, S)
        out = attn(hidden, positions, cache=cache, history_indices=history_indices)
        ref = _dfly_attention_ref(
            args,
            lw,
            layer_id,
            hidden,
            positions,
            latent_hist,
            rope_hist,
            history_indices,
        )
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        # the query block rows were appended to the shared cache
        self.assertEqual(cache.kv_len(layer_id), K + S)

    def test_attention_none_history_matches_reference(self):
        args = _mini_dfly_args()
        layer_id = 1
        lw = _layer_lw(args, layer_id)
        attn = Hy4DflyAttention(args, lw, layer_id, Hy4Rope(args))
        B, K, S = 1, 5, 2
        history = _history_for(args, B, K, [layer_id])
        latent_hist, rope_hist = history[layer_id]
        cache = _seeded_cache(history, [layer_id])
        hidden = _r(B, S, args.dim)
        positions = torch.arange(K, K + S).view(1, S).expand(B, S)
        out = attn(hidden, positions, cache=cache, history_indices=None)
        ref = _dfly_attention_ref(
            args, lw, layer_id, hidden, positions, latent_hist, rope_hist, None
        )
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    def test_attention_fail_loud_missing_weight(self):
        args = _mini_dfly_args()
        lw = _layer_lw(args, 0)
        del lw[W.hy4_o_w]
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_MISSING"):
            Hy4DflyAttention(args, lw, 0, Hy4Rope(args))


class DraftLayerOracleTest(unittest.TestCase):
    def test_layer_matches_reference(self):
        args = _mini_dfly_args()
        layer_id = 0
        lw = _layer_lw(args, layer_id)
        layer = Hy4DflyLayer(args, lw, layer_id, Hy4Rope(args))
        B, K, S = 2, 6, 3
        history = _history_for(args, B, K, [layer_id])
        latent_hist, rope_hist = history[layer_id]
        history_indices = torch.tensor([[0, 3, 5, -1], [1, 2, 4, 5]])
        cache = _seeded_cache(history, [layer_id])
        hidden = _r(B, S, args.dim)
        positions = torch.arange(K, K + S).view(1, S).expand(B, S)
        out = layer(hidden, positions, cache, history_indices)
        ref = _dfly_layer_ref(
            args,
            lw,
            layer_id,
            hidden,
            positions,
            latent_hist,
            rope_hist,
            history_indices,
        )
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


class ProposeLoopTest(unittest.TestCase):
    def _draft(self, args, vocab=32):
        gw = _gw(args, vocab)
        layer_weights = [_layer_lw(args, i) for i in range(args.n_layers)]
        return Hy4DflyDraft(args, gw, layer_weights), gw

    def _inputs(self, args, B, K, vocab):
        Q = args.query_width
        ids = torch.full((B, Q), args.mask_token_id, dtype=torch.long)
        ids[:, 0] = 3
        positions = torch.arange(K, K + Q).view(1, Q).expand(B, Q)
        target_hidden = _r(B, args.dim)
        lm_head = _r(vocab, args.dim)
        return ids, positions, target_hidden, lm_head

    def test_propose_matches_manual_orchestration(self):
        args = _mini_dfly_args(n_layers=2, num_speculative_tokens=3)
        draft, gw = self._draft(args)
        B, K = 2, 6
        ids, positions, target_hidden, lm_head = self._inputs(args, B, K, 32)
        history = _history_for(args, B, K, range(args.n_layers))
        cache = _seeded_cache(history, range(args.n_layers))
        history_indices = [
            torch.tensor([[0, 3, 5, -1], [1, 2, 4, 5]]) for _ in range(args.n_layers)
        ]
        result = draft.propose(
            ids, positions, target_hidden, lm_head, cache, history_indices
        )

        # manual orchestration of the vLLM HYV4DFlyQueryModel loop (a fresh
        # cache: propose already appended its query-block rows)
        embeddings = draft.embed_input_ids(ids)
        embeddings = draft.fuse_slot0(embeddings, target_hidden)
        manual_cache = _seeded_cache(history, range(args.n_layers))
        hidden = draft.forward_query(
            embeddings, positions, manual_cache, history_indices
        )
        torch.testing.assert_close(result.query_hiddens, hidden, rtol=0, atol=0)
        previous = ids[:, 0].long()
        for step in range(args.num_speculative_tokens):
            corrected = draft.apply_hidden_correction(hidden[:, step + 1], previous)
            torch.testing.assert_close(
                result.step_hiddens[:, step], corrected, rtol=0, atol=0
            )
            logits = F.linear(corrected, lm_head)
            torch.testing.assert_close(
                result.step_logits[:, step], logits, rtol=0, atol=0
            )
            self.assertTrue(
                torch.equal(result.draft_tokens[:, step], logits.argmax(dim=-1))
            )
            previous = result.draft_tokens[:, step]
        conf = draft.confidence_head.confidence(result.step_hiddens[:, 0])
        torch.testing.assert_close(result.step_confidence[:, 0], conf, rtol=0, atol=0)

    def test_propose_matches_from_scratch_single_layer(self):
        args = _mini_dfly_args(n_layers=1, num_speculative_tokens=2)
        gw = _gw(args)
        layer_weights = [_layer_lw(args, i) for i in range(args.n_layers)]
        draft = Hy4DflyDraft(args, gw, layer_weights)
        B, K = 1, 5
        ids, positions, target_hidden, lm_head = self._inputs(args, B, K, 32)
        history = _history_for(args, B, K, range(args.n_layers))
        cache = _seeded_cache(history, range(args.n_layers))
        history_indices = [torch.tensor([[0, 2, 4]])]
        result = draft.propose(
            ids, positions, target_hidden, lm_head, cache, history_indices
        )

        # fully-manual vLLM transcription with the reference formulas
        layer_id = 0
        lw = layer_weights[layer_id]
        latent_hist, rope_hist = history[layer_id]
        embeddings = gw[W.embedding][ids]
        embeddings = embeddings.clone()
        embeddings[:, 0, :] = _fusion_ref(
            gw, args.norm_eps, embeddings[:, 0, :], target_hidden
        )
        hidden = _dfly_layer_ref(
            args,
            lw,
            layer_id,
            embeddings,
            positions,
            latent_hist,
            rope_hist,
            history_indices[0],
        )
        hidden = _rms(hidden, gw[W.final_ln_gamma], args.norm_eps)
        previous = ids[:, 0].long()
        for step in range(args.num_speculative_tokens):
            corrected = _correction_ref(
                gw, args.norm_eps, hidden[:, step + 1], gw[W.embedding][previous]
            )
            logits = F.linear(corrected, lm_head)
            self.assertTrue(
                torch.equal(result.draft_tokens[:, step], logits.argmax(dim=-1))
            )
            torch.testing.assert_close(
                result.step_logits[:, step], logits, rtol=1e-5, atol=1e-5
            )
            previous = result.draft_tokens[:, step]

    def test_propose_without_history_runs(self):
        args = _mini_dfly_args(n_layers=2, num_speculative_tokens=2)
        draft, _ = self._draft(args)
        B, K = 2, 4
        ids, positions, target_hidden, lm_head = self._inputs(args, B, K, 32)
        cache = _seeded_cache(
            _history_for(args, B, K, range(args.n_layers)), range(args.n_layers)
        )
        result = draft.propose(ids, positions, target_hidden, lm_head, cache, None)
        self.assertEqual(
            tuple(result.draft_tokens.shape), (B, args.num_speculative_tokens)
        )
        self.assertTrue(((result.draft_tokens >= 0) & (result.draft_tokens < 32)).all())
        self.assertTrue(
            ((result.step_confidence > 0) & (result.step_confidence < 1)).all()
        )

    def test_propose_fail_loud_validations(self):
        args = _mini_dfly_args(n_layers=1, num_speculative_tokens=2)
        draft, _ = self._draft(args)
        B, K = 1, 4
        ids, positions, target_hidden, lm_head = self._inputs(args, B, K, 32)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_QUERY_WIDTH"):
            draft.propose(ids[:, :1], positions[:, :1], target_hidden, lm_head)
        bad_ids = ids.clone()
        bad_ids[:, 1] = 11
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_QUERY_BLOCK"):
            draft.propose(bad_ids, positions, target_hidden, lm_head)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_TARGET_HIDDEN"):
            draft.propose(ids, positions, _r(B + 1, args.dim), lm_head)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_LM_HEAD"):
            draft.propose(ids, positions, target_hidden, _r(32, 2 * args.dim))

    def test_draft_fail_loud_globals(self):
        args = _mini_dfly_args(n_layers=2)
        gw = _gw(args)
        layer_weights = [_layer_lw(args, i) for i in range(args.n_layers)]
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_LAYERS"):
            Hy4DflyDraft(args, gw, layer_weights[:1])
        del gw[DflyW.FUSION_GATE]
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_MISSING"):
            Hy4DflyDraft(args, gw, layer_weights)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_ARGS"):
            Hy4DflyDraft(_mini_args(), _gw(args), layer_weights)


if __name__ == "__main__":
    unittest.main()
