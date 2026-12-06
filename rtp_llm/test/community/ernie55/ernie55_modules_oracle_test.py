"""ERNIE-5.5 module oracle tests: module math vs reference formulas.

Oracle formulas are transcribed independently from Megatron-Bridge
``modeling_ernie55`` and mcore ``hyper_connection.py``
(``learned_output_contract``) using synthetic small random weights on CPU:
  * mHC unit + Sinkhorn + learned contraction head
  * Split-feature router
  * MultiMax logit correction
  * H-layer and D-layer attention (including top-k allowed mask)
"""

import math
import unittest

import torch

from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.hc import ErnieHcHead, ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.moe import ErnieSplitFeatureRouter
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.utils.model_weight import W


def _mini_args(**kw) -> Ernie55Args:
    base = dict(
        dim=16,
        n_layers=4,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        norm_eps=1e-6,
        h_heads=2,
        h_head_dim=8,
        h_q_lora_rank=6,
        h_rope_head_dim=4,
        o_groups=2,
        o_lora_rank=5,
        window_size=3,
        d_heads=2,
        d_q_lora_rank=6,
        d_kv_lora_rank=8,
        d_qk_nope_head_dim=4,
        d_qk_rope_head_dim=4,
        d_v_head_dim=6,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=5,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_factor=16.0,
        beta_fast=32,
        beta_slow=1,
        original_seq_len=64,
        moe_inter_dim=8,
        moe_latent_size=8,
        n_routed_experts=4,
        n_activated_experts=2,
        n_shared_experts=1,
        route_scale=3.0,
        inter_dim=12,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        vha_rank=4,
        compress_ratios=[128, -2, 128, -2],
        first_k_dense=1,
    )
    base.update(kw)
    return Ernie55Args(**base)


# ---------------------------------------------------------------------------
# mHC
# ---------------------------------------------------------------------------


class MhcOracleTest(unittest.TestCase):
    def _weights(self, args):
        torch.manual_seed(0)
        n, c = args.hc_mult, args.dim
        width = n * c
        out = args.hc_mult * args.hc_mult + 2 * args.hc_mult
        return {
            W.ernie_hc_attn_mapping: torch.randn(width, out, dtype=torch.float32),
            W.ernie_hc_attn_alpha_pre: torch.randn(1, dtype=torch.float32),
            W.ernie_hc_attn_alpha_post: torch.randn(1, dtype=torch.float32),
            W.ernie_hc_attn_alpha_res: torch.randn(1, dtype=torch.float32),
            W.ernie_hc_attn_bias: torch.randn(out, dtype=torch.float32),
        }

    def test_compute_mappings_matches_reference(self):
        args = _mini_args()
        lw = self._weights(args)
        hc = ErnieHyperConnection(args, lw, "attn")
        n, c = args.hc_mult, args.dim
        x = torch.randn(3, n * c, dtype=torch.float32)

        # --- oracle: transcription of REF hyper_connection.py ---
        Wm = lw[W.ernie_hc_attn_mapping].t()  # [n^2+2n, n*C]
        proj = torch.matmul(x, Wm.t().contiguous())
        r = 1.0 / (x.norm(dim=-1, keepdim=True) / math.sqrt(x.shape[-1]) + 1e-6)
        alpha = torch.cat(
            [
                lw[W.ernie_hc_attn_alpha_pre].expand(n),
                lw[W.ernie_hc_attn_alpha_post].expand(n),
                lw[W.ernie_hc_attn_alpha_res].expand(n * n),
            ]
        )
        h = r * proj * alpha + lw[W.ernie_hc_attn_bias]
        h_pre_ref = h[..., :n].sigmoid() + 1e-6
        h_post_ref = h[..., n : 2 * n].sigmoid() * 2
        logits = h[..., 2 * n :].reshape(3, n, n)
        m = logits.softmax(dim=-1) + args.hc_eps
        m = m / (m.sum(dim=-2, keepdim=True) + args.hc_eps)
        for _ in range(args.hc_sinkhorn_iters - 1):
            m = m / (m.sum(dim=-1, keepdim=True) + args.hc_eps)
            m = m / (m.sum(dim=-2, keepdim=True) + args.hc_eps)
        h_res_ref = m

        h_pre, h_post, h_res = hc.compute_mappings(x)
        torch.testing.assert_close(h_pre, h_pre_ref)
        torch.testing.assert_close(h_post, h_post_ref)
        torch.testing.assert_close(h_res, h_res_ref)

        # aggregate + residual update oracle
        streams = x.view(3, n, c)
        a_ref = (streams * h_pre_ref.unsqueeze(-1)).sum(dim=-2)
        torch.testing.assert_close(hc.aggregate(x, h_pre), a_ref)
        y = torch.randn(3, c, dtype=torch.float32)
        mixed_ref = torch.einsum("...ji,...jc->...ic", h_res_ref, streams)
        out_ref = h_post_ref.unsqueeze(-1) * y.unsqueeze(1) + mixed_ref
        out = hc.residual_update(h_res_ref, x, h_post_ref, y)
        torch.testing.assert_close(out, out_ref.reshape(3, n * c))

    def test_hc_head_matches_learned_output_contract(self):
        args = _mini_args()
        n, c = args.hc_mult, args.dim
        torch.manual_seed(1)
        fn_t = torch.randn(n * c, n, dtype=torch.float32)
        base = torch.randn(n, dtype=torch.float32)
        scale = torch.randn(1, dtype=torch.float32)
        head = ErnieHcHead(fn_t, base, scale, dim=c, n=n)
        streams = torch.randn(5, n, c, dtype=torch.bfloat16)
        out = head.head(streams)
        # oracle: mcore learned_output_contract
        xs = streams.to(torch.float32)
        flat = xs.reshape(5, n * c)
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
        mixes = torch.matmul(flat, fn_t) * rsqrt
        pre = torch.sigmoid(mixes * scale + base) + 1e-6
        # mcore rounds the contraction to the input dtype (learned_output_contract
        # returns y.to(dtype)); compare with bf16 output-rounding tolerance.
        y_ref = (xs * pre.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        torch.testing.assert_close(out, y_ref, rtol=1.6e-2, atol=1.6e-2)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class RouterOracleTest(unittest.TestCase):
    def test_split_feature_routing_matches_reference(self):
        torch.manual_seed(2)
        E, h, k = 7, 16, 3
        lw = {
            W.ernie_router_w: torch.randn(E, h, dtype=torch.bfloat16).float(),
            W.ernie_router_w1: torch.randn(E, h, dtype=torch.bfloat16).float(),
            W.ernie_router_bias: torch.randn(E, dtype=torch.float32),
            W.ernie_router_rho: torch.rand(E, dtype=torch.float32) + 0.5,
        }
        router = ErnieSplitFeatureRouter(lw)
        x = torch.randn(6, h, dtype=torch.bfloat16)
        probs, idx = router.routing(router.gating(x), topk=k)
        # oracle
        xf = x.to(torch.float32)
        s = torch.sigmoid(
            torch.nn.functional.linear(xf, lw[W.ernie_router_w])
        ) + torch.sigmoid(torch.nn.functional.linear(xf, lw[W.ernie_router_w1]))
        i_ref = torch.topk(s + lw[W.ernie_router_bias], k=k, dim=-1).indices
        p_ref = s.gather(-1, i_ref)
        p_ref = p_ref / (p_ref.sum(-1, keepdim=True) + 1e-20)
        p_ref = p_ref * lw[W.ernie_router_rho][i_ref]
        torch.testing.assert_close(idx, i_ref)
        torch.testing.assert_close(probs, p_ref)


# ---------------------------------------------------------------------------
# multimax
# ---------------------------------------------------------------------------


class MultimaxTest(unittest.TestCase):
    def test_identity_when_zero(self):
        x = torch.randn(4, 100)
        self.assertTrue(torch.equal(multimax(x, torch.zeros(4), torch.zeros(4)), x))

    def test_formula(self):
        torch.manual_seed(3)
        x = torch.randn(3, 50, dtype=torch.bfloat16)
        r = torch.randn(4, dtype=torch.bfloat16)
        t = torch.randn(4, dtype=torch.bfloat16)
        out = multimax(x, r, t)
        xf = x.to(torch.float32)
        r0, r1, r2, r3 = r.float().unbind()
        t0, t1, t2, t3 = t.float().unbind()
        ref = (
            xf
            + t0 * torch.relu(r0 - xf)
            + t1 * torch.relu(xf - r1)
            + t2 * torch.relu(r2 - xf).square()
            + t3 * torch.relu(xf - r3).square()
        ).to(torch.bfloat16)
        torch.testing.assert_close(out, ref)


# ---------------------------------------------------------------------------
# H / D attention oracles (independent reference transcription, small dims)
# ---------------------------------------------------------------------------


def _mk_fp8_pair(out_dim, in_dim, seed):
    """Random fp8 kernel + power-of-two block scale (realistic pair)."""
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(out_dim, in_dim, generator=g) * 0.05).to(torch.float8_e4m3fn)
    exp = torch.randint(
        -3, 1, (math.ceil(out_dim / 128), math.ceil(in_dim / 128)), generator=g
    )
    scale = 2.0 ** exp.float()
    return w, scale


def _bf(w, scale=None):
    """Dequant helper for the oracle (Fp8BlockLinear semantics)."""
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        n, k = w.shape
        sr = scale.repeat_interleave(128, dim=0)[:n]
        sc = sr.repeat_interleave(128, dim=1)[:, :k]
        return (w.to(torch.float32) * sc).to(torch.bfloat16)
    return w


class _LayerWeights(dict):
    """dict subclass so module code can call .get()."""


def _h_layer_weights(args, seed=7):
    torch.manual_seed(seed)
    H, D = args.h_heads, args.h_head_dim
    q_lora = args.h_q_lora_rank
    lw = _LayerWeights()
    lw[W.ernie_attn_q_down_w], lw[W.ernie_attn_q_down_s] = _mk_fp8_pair(
        q_lora, args.dim, 1
    )
    lw[W.ernie_attn_q_up_w], lw[W.ernie_attn_q_up_s] = _mk_fp8_pair(H * D, q_lora, 2)
    lw[W.ernie_attn_kv_w], lw[W.ernie_attn_kv_s] = _mk_fp8_pair(D, args.dim, 3)
    lw[W.ernie_attn_q_norm] = torch.randn(q_lora, dtype=torch.bfloat16)
    lw[W.ernie_attn_kv_norm] = torch.randn(D, dtype=torch.bfloat16)
    lw[W.ernie_attn_sink] = torch.randn(H, dtype=torch.float32)
    lw[W.ernie_compressor_wkv] = torch.randn(D, args.dim, dtype=torch.bfloat16)
    lw[W.ernie_compressor_wgate] = torch.randn(D, args.dim, dtype=torch.bfloat16)
    lw[W.ernie_compressor_norm] = torch.randn(D, dtype=torch.bfloat16)
    lw[W.ernie_compressor_ape] = torch.randn(128, D, dtype=torch.float32)
    lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s] = _mk_fp8_pair(
        args.o_groups * args.o_lora_rank, q_lora, 4
    )
    lw[W.ernie_vha_u] = torch.randn(H, args.vha_rank, dtype=torch.bfloat16)
    lw[W.ernie_vha_v] = torch.randn(H, args.vha_rank, dtype=torch.bfloat16)
    lw[W.ernie_attn_ogroup_w], lw[W.ernie_attn_ogroup_s] = _mk_fp8_pair(
        args.o_groups * args.o_lora_rank, (H // args.o_groups) * D, 5
    )
    lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s] = _mk_fp8_pair(
        args.dim, args.o_groups * args.o_lora_rank, 6
    )
    return lw


def _rms_ref(x, w=None, eps=1e-6):
    xf = x.to(torch.float32)
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is None:
        return normed.to(x.dtype)
    return (normed * w.to(torch.float32)).to(w.dtype)


def _rot_ref(x, pos, base):
    """Adjacent-pair complex rotation oracle (fp32, REF oracle test code).

    ``pos``: [T, 1, 1] for 3-d inputs, [T, 1] for 2-d inputs.
    """
    dtype = x.dtype
    xf = x.to(torch.float32)
    dim = xf.shape[-1]
    even, odd = xf[..., 0::2], xf[..., 1::2]
    inv = base ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    ang = pos.to(torch.float32) * inv
    if ang.ndim > xf.ndim:
        ang = ang.reshape(xf.shape[0], *([1] * (xf.ndim - 2)), ang.shape[-1])
    cos, sin = ang.cos(), ang.sin()
    oe = even * cos - odd * sin
    oo = odd * cos + even * sin
    return torch.stack((oe, oo), dim=-1).flatten(-2).to(dtype)


class HAttentionOracleTest(unittest.TestCase):
    def test_h_attention_matches_reference(self):
        from rtp_llm.models_py.modules.ernie55.attention import ErnieHAttention

        # original_seq_len=0: plain rope so the module's reused dsv4
        # precompute_freqs_cis (yarn) path reduces to the oracle's plain
        # rotation.  The yarn interpolation itself is dsv4-tested reused code.
        args = _mini_args(window_size=3, original_seq_len=0)
        lw = _h_layer_weights(args)
        attn = ErnieHAttention(args, lw)
        T = 300  # covers 2 complete compressor blocks + tail
        torch.manual_seed(11)
        x = torch.randn(T, args.dim, dtype=torch.bfloat16)
        positions = torch.arange(T)
        cu = torch.tensor([0, T], dtype=torch.int64)
        out = attn(x, positions, cu)

        # --- oracle: 7-step REF recipe (ref_attention_math.md) ---
        H, D, rope = args.h_heads, args.h_head_dim, args.h_rope_head_dim
        nope = D - rope
        base = args.compress_rope_theta
        # 1-2. q path
        c_q = _rms_ref(
            torch.nn.functional.linear(
                x, _bf(lw[W.ernie_attn_q_down_w], lw[W.ernie_attn_q_down_s])
            ),
            lw[W.ernie_attn_q_norm],
        )
        q = torch.nn.functional.linear(
            c_q, _bf(lw[W.ernie_attn_q_up_w], lw[W.ernie_attn_q_up_s])
        ).view(T, H, D)
        q = _rms_ref(q)  # weightless per-head
        # 3. kv
        kv = _rms_ref(
            torch.nn.functional.linear(
                x, _bf(lw[W.ernie_attn_kv_w], lw[W.ernie_attn_kv_s])
            ),
            lw[W.ernie_attn_kv_norm],
        )
        # 4. rope
        pos = positions.view(T, 1, 1)
        q_rot = torch.cat([q[..., :nope], _rot_ref(q[..., nope:], pos, base)], dim=-1)
        kv_rot = torch.cat(
            [kv[..., :nope], _rot_ref(kv[..., nope:], positions.view(T, 1), base)],
            dim=-1,
        )
        # 5. compressor
        nb = T // 128
        xb = x[: nb * 128].view(nb, 128, args.dim)
        values = torch.nn.functional.linear(xb, lw[W.ernie_compressor_wkv])
        scores = torch.nn.functional.linear(xb, lw[W.ernie_compressor_wgate])
        # REF mcore Compressor: score + fp32 ape promotes to fp32; fp32
        # softmax weights, fp32 products and sum, rounded once.
        score = scores.float() + lw[W.ernie_compressor_ape].float()
        weights = torch.softmax(score, dim=1, dtype=torch.float32)
        pooled = (values.float() * weights).sum(dim=1).to(values.dtype)
        pooled = _rms_ref(pooled, lw[W.ernie_compressor_norm])
        bpos = (torch.arange(nb) * 128).view(nb, 1, 1)
        block_rows = torch.cat(
            [pooled[..., :nope], _rot_ref(pooled[..., nope:], bpos.view(nb, 1), base)],
            dim=-1,
        )
        keys = torch.cat([kv_rot, block_rows], dim=0)
        # 6. attention
        # Independent matmul dot-product (guards against einsum outer-sum bugs).
        logits = torch.matmul(
            q_rot.to(torch.float32).permute(1, 0, 2),
            keys.to(torch.float32).transpose(0, 1),
        ) / math.sqrt(D)
        t_idx = torch.arange(T)
        k_idx = torch.arange(keys.shape[0])
        tok_ok = (t_idx.view(T, 1) - k_idx[:T].view(1, T)) < args.window_size
        tok_ok &= k_idx[:T].view(1, T) <= t_idx.view(T, 1)
        blk_ok = (k_idx[T:] - T).view(1, -1) < ((t_idx + 1) // 128).view(T, 1)
        allowed = torch.cat([tok_ok, blk_ok], dim=1)
        logits = logits.masked_fill(~allowed.view(1, T, -1), float("-inf"))
        sink = lw[W.ernie_attn_sink].view(H, 1, 1)
        peak = torch.maximum(logits.max(dim=-1, keepdim=True).values, sink)
        exp_ = torch.exp(logits - peak)
        probs = exp_ / (exp_.sum(dim=-1, keepdim=True) + torch.exp(sink - peak))
        o = torch.einsum("hts,sc->htc", probs, keys.to(torch.float32)).permute(1, 0, 2)
        # inverse rope
        inv = torch.cat([o[..., :nope], _rot_ref_inv(o[..., nope:], pos, base)], dim=-1)
        # VHA
        U = lw[W.ernie_vha_u].to(torch.float32)
        V = lw[W.ernie_vha_v].to(torch.float32)
        M = torch.eye(H) + V @ U.t()
        vha_out = torch.einsum("kh,thd->tkd", M, inv.to(torch.float32))
        # o-groups + gate + o_proj (per-group projection)
        G = args.o_groups
        Dg = (H // G) * D
        # round the fp32 core to the activation dtype before the output
        # projections (module contract; REF bf16 VHA mix)
        grouped = vha_out.to(torch.bfloat16).reshape(T, G, Dg)
        w_og = _bf(lw[W.ernie_attn_ogroup_w], lw[W.ernie_attn_ogroup_s]).view(
            G, args.o_lora_rank, Dg
        )
        z = torch.einsum("tgd,god->tgo", grouped, w_og).reshape(T, G * args.o_lora_rank)
        gate = torch.sigmoid(
            torch.nn.functional.linear(
                c_q, _bf(lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s])
            ).to(torch.float32)
        ).to(z.dtype)
        z = z * gate
        y_ref = torch.nn.functional.linear(
            z, _bf(lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s])
        )
        torch.testing.assert_close(
            out.to(torch.float32), y_ref.to(torch.float32), rtol=5e-2, atol=5e-2
        )


def _rot_ref_inv(x, pos, base):
    dtype = x.dtype
    xf = x.to(torch.float32)
    dim = xf.shape[-1]
    even, odd = xf[..., 0::2], xf[..., 1::2]
    inv = base ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    ang = pos.to(torch.float32) * inv
    cos, sin = ang.cos(), ang.sin()
    oe = even * cos + odd * sin
    oo = odd * cos - even * sin
    return torch.stack((oe, oo), dim=-1).flatten(-2).to(dtype)


def _d_layer_weights(args, seed=13):
    torch.manual_seed(seed)
    H = args.d_heads
    nope = args.d_qk_nope_head_dim
    rope = args.d_qk_rope_head_dim
    v = args.d_v_head_dim
    C = args.d_kv_lora_rank
    q_lora = args.d_q_lora_rank
    lw = _LayerWeights()
    lw[W.ernie_attn_q_a_w], lw[W.ernie_attn_q_a_s] = _mk_fp8_pair(q_lora, args.dim, 21)
    lw[W.ernie_attn_q_b_w], lw[W.ernie_attn_q_b_s] = _mk_fp8_pair(
        H * (nope + rope), q_lora, 22
    )
    lw[W.ernie_attn_qa_norm] = torch.randn(q_lora, dtype=torch.bfloat16)
    lw[W.ernie_attn_kv_a_w], lw[W.ernie_attn_kv_a_s] = _mk_fp8_pair(
        C + rope, args.dim, 23
    )
    lw[W.ernie_attn_kva_norm] = torch.randn(C, dtype=torch.bfloat16)
    lw[W.ernie_attn_kv_b_w], lw[W.ernie_attn_kv_b_s] = _mk_fp8_pair(
        H * (nope + v), C, 24
    )
    lw[W.ernie_attn_softmax_offset] = torch.randn(H, dtype=torch.float32)
    lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s] = _mk_fp8_pair(H * v, q_lora, 25)
    lw[W.ernie_vha_u] = torch.randn(H, args.vha_rank, dtype=torch.bfloat16)
    lw[W.ernie_vha_v] = torch.randn(H, args.vha_rank, dtype=torch.bfloat16)
    lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s] = _mk_fp8_pair(args.dim, H * v, 26)
    lw[W.ernie_indexer_wq_b_w], lw[W.ernie_indexer_wq_b_s] = _mk_fp8_pair(
        args.index_n_heads * args.index_head_dim, q_lora, 27
    )
    lw[W.ernie_indexer_wk] = torch.randn(
        args.index_head_dim, args.dim, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_k_norm_w] = torch.randn(
        args.index_head_dim, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_k_norm_b] = torch.randn(
        args.index_head_dim, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_weights_proj_w] = torch.randn(
        args.index_n_heads, args.dim, dtype=torch.bfloat16
    )
    return lw


class TopkAllowedMaskTest(unittest.TestCase):
    """Regression guard for duplicate-index scatter: invalid top-k slots must
    not clear a valid column 0.  ``scatter_(1, idx.clamp(min=0), valid)``
    writes False onto column 0 after its True write (sequential on CPU,
    unspecified order on GPU) and fails this test.
    """

    def test_invalid_slots_do_not_clear_column0(self):
        from rtp_llm.models_py.modules.ernie55.attention import _topk_allowed

        # row 0: valid {0, 2}, two invalid trailing slots (-1)
        # row 1: no valid slots
        top_idx = torch.tensor([[2, 0, -1, -1], [-1, -1, -1, -1]])
        valid = top_idx >= 0
        got = _topk_allowed(top_idx, valid, 5)
        want = torch.tensor([[True, False, True, False, False], [False] * 5])
        self.assertTrue(torch.equal(got, want), got)
        # the buggy form, for the record, drops column 0
        bad = torch.zeros(2, 5, dtype=torch.bool)
        bad.scatter_(1, top_idx.clamp(min=0), valid)
        self.assertFalse(bool(bad[0, 0]))


class DAttentionOracleTest(unittest.TestCase):
    def test_d_attention_matches_reference(self):
        from rtp_llm.models_py.modules.ernie55.attention import ErnieDAttention

        args = _mini_args(window_size=3)
        lw = _d_layer_weights(args)
        attn = ErnieDAttention(args, lw)
        T = 20
        torch.manual_seed(17)
        x = torch.randn(T, args.dim, dtype=torch.bfloat16)
        positions = torch.arange(T)
        cu = torch.tensor([0, T], dtype=torch.int64)
        out = attn(x, positions, cu)

        # --- oracle: REF D recipe (absorbed MLA + DSA topk) ---
        H, nope, rope = args.d_heads, args.d_qk_nope_head_dim, args.d_qk_rope_head_dim
        v, C = args.d_v_head_dim, args.d_kv_lora_rank
        base = args.rope_theta
        pos = positions.view(T, 1, 1)
        c_q = _rms_ref(
            torch.nn.functional.linear(
                x, _bf(lw[W.ernie_attn_q_a_w], lw[W.ernie_attn_q_a_s])
            ),
            lw[W.ernie_attn_qa_norm],
        )
        q = torch.nn.functional.linear(
            c_q, _bf(lw[W.ernie_attn_q_b_w], lw[W.ernie_attn_q_b_s])
        ).view(T, H, nope + rope)
        q_pe = _rot_ref(q[..., nope:], pos, base)
        kv = torch.nn.functional.linear(
            x, _bf(lw[W.ernie_attn_kv_a_w], lw[W.ernie_attn_kv_a_s])
        )
        c_kv = _rms_ref(kv[..., :C], lw[W.ernie_attn_kva_norm])
        k_pe = _rot_ref(kv[..., C:], pos, base)
        kv_b = _bf(lw[W.ernie_attn_kv_b_w], lw[W.ernie_attn_kv_b_s]).to(torch.float32)
        per_head = kv_b.view(H, nope + v, C)
        w_uk = per_head[:, :nope].transpose(1, 2)  # [H, C, nope]
        w_uv = per_head[:, nope:]  # [H, v, C]
        q_abs = torch.cat(
            [
                torch.einsum("thd,hcd->thc", q[..., :nope].to(torch.float32), w_uk),
                q_pe.to(torch.float32),
            ],
            dim=-1,
        )
        latent_key = torch.cat([c_kv, k_pe], dim=-1).to(torch.float32)
        # indexer (oracle): q_idx/k_idx, half-split rope, relu-weighted scores
        d = args.index_head_dim
        Hidx = args.index_n_heads
        q_idx = torch.nn.functional.linear(
            c_q, _bf(lw[W.ernie_indexer_wq_b_w], lw[W.ernie_indexer_wq_b_s])
        ).view(T, Hidx, d)
        k_idx = _layernorm_ref(
            torch.nn.functional.linear(x, lw[W.ernie_indexer_wk]),
            lw[W.ernie_indexer_k_norm_w],
            lw[W.ernie_indexer_k_norm_b],
        )
        q_rot = _rope_half_oracle(q_idx, positions, base)
        k_rot = _rope_half_oracle(k_idx.view(T, 1, d), positions, base).view(T, d)
        w = (
            torch.nn.functional.linear(x, lw[W.ernie_indexer_weights_proj_w]).to(
                torch.float32
            )
            * (Hidx**-0.5)
            * (d**-0.5)
        )
        scores = torch.relu(
            torch.einsum(
                "thd,sd->hts", q_rot.to(torch.float32), k_rot.to(torch.float32)
            )
        )
        idx_scores = torch.einsum("th,hts->ts", w, scores) * (d**-0.5)
        t_idx = torch.arange(T)
        # REF boundary: remote keys are s <= p - W (mcore ends = t-W+1
        # exclusive); the window covers [p-W+1, p].
        remote = t_idx.view(1, T) <= (t_idx.view(T, 1) - args.window_size)
        idx_scores = idx_scores.masked_fill(~remote, float("-inf"))
        k_avail = min(args.index_topk, T)
        top_s, top_i = torch.topk(idx_scores, k=k_avail, dim=-1)
        valid = torch.isfinite(top_s)
        top_i = torch.where(valid, top_i, torch.full_like(top_i, -1))
        # explicit per-row construction (no duplicate-index scatter)
        allowed = torch.zeros(T, T, dtype=torch.bool)
        for t in range(T):
            allowed[t, top_i[t][valid[t]]] = True
        win = (t_idx.view(1, T) <= t_idx.view(T, 1)) & (
            t_idx.view(1, T) > (t_idx.view(T, 1) - args.window_size)
        )
        allowed |= win
        logits = torch.einsum("thc,sc->hts", q_abs, latent_key) / math.sqrt(nope + rope)
        logits = logits.masked_fill(~allowed.view(1, T, -1), float("-inf"))
        sink = lw[W.ernie_attn_softmax_offset].view(H, 1, 1)
        peak = torch.maximum(logits.max(dim=-1, keepdim=True).values, sink)
        exp_ = torch.exp(logits - peak)
        probs = exp_ / (exp_.sum(dim=-1, keepdim=True) + torch.exp(sink - peak))
        latent_out = torch.einsum("hts,sc->htc", probs, latent_key[:, :C])
        proj = (
            torch.einsum("htc,hdc->htd", latent_out, w_uv)
            .permute(1, 0, 2)
            .to(torch.bfloat16)
        )
        U = lw[W.ernie_vha_u].to(torch.float32)
        V = lw[W.ernie_vha_v].to(torch.float32)
        M = torch.eye(H) + V @ U.t()
        vha = torch.einsum("kh,thd->tkd", M, proj.to(torch.float32)).to(torch.bfloat16)
        flat = vha.reshape(T, H * v)
        gate = torch.sigmoid(
            torch.nn.functional.linear(
                c_q, _bf(lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s])
            ).to(torch.float32)
        ).to(flat.dtype)
        y_ref = torch.nn.functional.linear(
            (flat.to(torch.bfloat16) * gate),
            _bf(lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s]),
        )
        torch.testing.assert_close(
            out.to(torch.float32), y_ref.to(torch.float32), rtol=5e-2, atol=5e-2
        )


def _layernorm_ref(x, w, b, eps=1e-6):
    xf = x.to(torch.float32)
    mean = xf.mean(-1, keepdim=True)
    var = xf.pow(2).mean(-1, keepdim=True) - mean.pow(2)
    normed = (xf - mean) / torch.sqrt(var + eps)
    return (normed * w.to(torch.float32) + b.to(torch.float32)).to(x.dtype)


def _rope_half_oracle(t, pos, base):
    """Indexer rope oracle (REF test_ernie55_latent_mqa._rope_half_split):
    first ROPE=64 channels, pairs (i, i+32) with freqs base^(-2i/64); the
    rest of the 128 channels pass through unchanged."""
    R = t.shape[-1] // 2  # first-ROPE channels (half the indexer dim)
    half = R // 2
    dtype = t.dtype
    tf = t.to(torch.float32)
    inv = base ** (-torch.arange(0, R, 2, dtype=torch.float32) / R)  # [32]
    ang = pos.to(torch.float32).reshape(-1, 1) * inv  # [T, 32]
    cos, sin = ang.cos(), ang.sin()
    if tf.ndim == 3:
        cos = cos.view(t.shape[0], 1, half)
        sin = sin.view(t.shape[0], 1, half)
    first, second, rest = tf[..., :half], tf[..., half:R], tf[..., R:]
    out = torch.cat(
        [first * cos - second * sin, second * cos + first * sin, rest], dim=-1
    )
    return out.to(dtype)


if __name__ == "__main__":
    unittest.main()
