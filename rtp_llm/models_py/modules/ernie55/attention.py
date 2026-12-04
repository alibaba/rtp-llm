"""ERNIE-5.5 H/D attention — eager math shared by the oracle and the paged path."""

import math

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.ernie55.args import rope_table_len as _rope_table_len
from rtp_llm.models_py.modules.ernie55.quant import (ErnieRMSNorm, Fp8BlockLinear, LayerNormFp32, weightless_rms)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (flashindexer_select_heads_ref,)
from rtp_llm.utils.model_weight import W

def _apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Adjacent-pair complex rotation on the last dim of ``x``."""
    k = x.shape[-1] // 2
    dtype = x.dtype
    xc = torch.view_as_complex(x.to(torch.float32).unflatten(-1, (k, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    # broadcast [T, k] over [..., T, k]
    # xc: [..., T, k]? x is [T, ..., 2k] — position axis is 0.
    if xc.ndim == 2:  # [T, k]
        rot = xc * fc
    else:  # [T, H, k]
        rot = xc * fc.view(x.shape[0], 1, k)
    return torch.view_as_real(rot).flatten(-2).to(dtype)

class ErnieVhaPostmix(torch.nn.Module):
    """``o' = (I + V U^T) o`` head mix; V=0 ⇒ identity (REF ops.vha_postmix)."""

    def __init__(self, u: torch.Tensor, v: torch.Tensor):
        super().__init__()
        self.u = u.to(torch.float32)  # [H, R]
        self.v = v.to(torch.float32)  # [H, R]

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        # o: [T, H, D] → out[t, k, d] = sum_h M[k, h] * o[t, h, d]
        v = self.v.to(o.dtype)
        u = self.u.to(o.dtype)
        mix = torch.addmm(torch.eye(v.shape[0], device=o.device, dtype=o.dtype), v, u.t())
        return torch.einsum("kh,thd->tkd", mix, o)

def _doc_bounds(cu_seqlens, T: int):
    """[(start, length)] per document from ``cu_seqlens`` [B+1]."""
    B = int(cu_seqlens.numel()) - 1
    bounds = []
    for d in range(B):
        start = int(cu_seqlens[d])
        end = int(cu_seqlens[d + 1])
        bounds.append((start, end - start))
    return bounds

def _same_doc_mask(cu_seqlens, T: int, device) -> torch.Tensor:
    """[T, T] bool: token rows and key columns belong to the same document."""
    doc = torch.zeros(T, dtype=torch.long, device=device)
    for d, (start, length) in enumerate(_doc_bounds(cu_seqlens, T)):
        doc[start : start + length] = d
    return doc.view(T, 1) == doc.view(1, T)

def _h_rope_table(attn, max_pos: int, device) -> torch.Tensor:
    a = attn.args
    if attn.use_plain_rope:
        return precompute_freqs_cis(attn.rope_dim, _rope_table_len(max_pos), 0, a.rope_theta, 1.0, 1, 32,
            device=device,
        )
    return precompute_freqs_cis(attn.rope_dim, _rope_table_len(max_pos), a.original_seq_len, a.compress_rope_theta,
        a.rope_factor, a.beta_fast, a.beta_slow, device=device,
    )

def _d_rope_table(attn, max_pos: int, device) -> torch.Tensor:
    return precompute_freqs_cis(attn.rope, _rope_table_len(max_pos), 0, attn.args.rope_theta, 1.0, 1, 32,
        device=device,
    )

def _d_idx_rope_table(attn, max_pos: int, device) -> torch.Tensor:
    return precompute_freqs_cis(attn.args.index_head_dim // 2, _rope_table_len(max_pos), 0, attn.args.rope_theta, 1.0,
        1, 32, device=device,
    )

def _rope_tail(t: torch.Tensor, nope: int, freqs_row: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """RoPE on the channels past ``nope`` (adjacent pairs); others pass."""
    return torch.cat([t[..., :nope], _apply_rope(t[..., nope:], freqs_row, inverse=inverse)], dim=-1)

# ---------------------------------------------------------------------------
# H-layer stages
# ---------------------------------------------------------------------------

def _h_project(attn, x: torch.Tensor, freqs_row: torch.Tensor):
    """q path + kv latent: returns ``(c_q [T,1024], q_rot [T,H,D],."""
    T = x.shape[0]
    c_q = attn.q_norm(attn.q_down(x))
    q = weightless_rms(attn.q_up(c_q).view(T, attn.heads, attn.head_dim))
    kv = attn.kv_norm(attn.kv_proj(x))
    q_rot = _rope_tail(q, attn.nope_dim, freqs_row)
    kv_rot = _rope_tail(kv, attn.nope_dim, freqs_row)
    return c_q, q_rot, kv_rot

def _h_comp_state(attn, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Per-token compressor state ``[T, 2*D]`` fp32 =."""
    values = F.linear(x, attn.comp_wkv)
    scores = F.linear(x, attn.comp_wgate)
    ape = attn.comp_ape.to(torch.float32)[pos.to(torch.long) % attn.block]
    return torch.cat([values.to(torch.float32), scores.to(torch.float32) + ape], dim=-1)

def _h_comp_reduce(attn, state: torch.Tensor, block_starts: torch.Tensor, freqs_table: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Pool complete blocks ``state [nb, block, 2*D]`` → rotated block rows."""
    D = attn.head_dim
    weights = torch.softmax(state[..., D:], dim=1, dtype=torch.float32)
    pooled = (state[..., :D] * weights).sum(dim=1).to(dtype)
    pooled = attn.comp_norm(pooled)
    return _rope_tail(pooled, attn.nope_dim, freqs_table[block_starts])

def _topk_allowed(top_idx: torch.Tensor, valid: torch.Tensor, S: int) -> torch.Tensor:
    """Boolean [rows, S] mask of the VALID top-k columns."""
    rows = top_idx.shape[0]
    mask = torch.zeros(rows, S + 1, dtype=torch.int8, device=top_idx.device)
    cols = torch.where(valid, top_idx, torch.full_like(top_idx, S))
    mask.scatter_(1, cols, 1)
    return mask[:, :S].bool()

def _sink_softmax(logits: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """Softmax with per-head sink in the denominator only."""
    sink_col = sink.view(-1, 1, 1)  # align with the head axis (dim 0)
    peak = torch.maximum(logits.max(dim=-1, keepdim=True).values, sink_col)
    exp = torch.exp(logits - peak)
    denom = exp.sum(dim=-1, keepdim=True) + torch.exp(sink_col - peak)
    return exp / denom

def _h_attend(attn, q_rot: torch.Tensor, keys: torch.Tensor, allowed, freqs_row: torch.Tensor) -> torch.Tensor:
    """Core H attention over ``keys [S, D]`` (token rows ∪ block rows)."""
    logits = (torch.einsum("thd,sd->hts", q_rot.to(torch.float32), keys.to(torch.float32)) * attn.scale)
    if allowed is not None:
        logits = logits.masked_fill(~allowed.view(1, allowed.shape[0], -1), float("-inf"))
    probs = _sink_softmax(logits, attn.attn_sink)  # [H, T, S]
    out = torch.einsum("hts,sc->htc", probs, keys.to(torch.float32))
    out = out.permute(1, 0, 2)  # [T, H, D]
    return _rope_tail(out, attn.nope_dim, freqs_row, inverse=True)

def _h_output(attn, out: torch.Tensor, c_q: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """VHA → o_groups → gate → o_proj on the attention core ``[T, H, D]``."""
    T = out.shape[0]
    H, D = attn.heads, attn.head_dim
    # round the fp32 core to the activation dtype once, then VHA postmix
    out = attn.vha(out.to(dtype))
    # o_groups: G consecutive-head groups; W viewed [G, o_lora, Dg] projects
    # each group's Dg=(H/G)*D channels to o_lora (REF hca_attention:
    # z_g = o_g W_oa,g^T).
    G = attn.args.o_groups
    Dg = (H // G) * D
    grouped = out.reshape(T, G, Dg)
    w_og = attn.o_group.weight.view(G, attn.args.o_lora_rank, Dg)
    z = torch.einsum("tgd,god->tgo", grouped.to(w_og.dtype), w_og).reshape(T, G * attn.args.o_lora_rank)
    gate = torch.sigmoid(attn.gate(c_q).to(torch.float32)).to(z.dtype)
    return attn.o_proj(z * gate)

class ErnieHAttention(torch.nn.Module):
    """H layer: heavily compressed attention (compress ratio 128)."""

    def __init__(self, args, layer_weights):
        super().__init__()
        self.args = args
        a = args
        self.q_down = Fp8BlockLinear(
            layer_weights[W.ernie_attn_q_down_w],
            layer_weights[W.ernie_attn_q_down_s] if W.ernie_attn_q_down_s in layer_weights else None,
        )
        self.q_up = Fp8BlockLinear(
            layer_weights[W.ernie_attn_q_up_w],
            layer_weights[W.ernie_attn_q_up_s] if W.ernie_attn_q_up_s in layer_weights else None,
        )
        self.q_norm = ErnieRMSNorm(layer_weights[W.ernie_attn_q_norm], a.norm_eps)
        self.kv_proj = Fp8BlockLinear(
            layer_weights[W.ernie_attn_kv_w],
            layer_weights[W.ernie_attn_kv_s] if W.ernie_attn_kv_s in layer_weights else None,
        )
        self.kv_norm = ErnieRMSNorm(layer_weights[W.ernie_attn_kv_norm], a.norm_eps)
        self.has_compressor = bool(a.has_compressor)
        self.use_plain_rope = bool(a.use_plain_rope)
        if self.has_compressor:
            # compressor: BF16 weights (no scale), F32 ape
            self.comp_wkv = layer_weights[W.ernie_compressor_wkv]
            self.comp_wgate = layer_weights[W.ernie_compressor_wgate]
            self.comp_norm = ErnieRMSNorm(layer_weights[W.ernie_compressor_norm], a.norm_eps)
            self.comp_ape = layer_weights[W.ernie_compressor_ape]
        else:
            self.comp_wkv = None
            self.comp_wgate = None
            self.comp_norm = None
            self.comp_ape = None
        self.attn_sink = layer_weights[W.ernie_attn_sink].to(torch.float32)
        self.gate = Fp8BlockLinear(
            layer_weights[W.ernie_attn_gate_w],
            layer_weights[W.ernie_attn_gate_s] if W.ernie_attn_gate_s in layer_weights else None,
        )
        self.vha = ErnieVhaPostmix(layer_weights[W.ernie_vha_u], layer_weights[W.ernie_vha_v])
        self.o_group = Fp8BlockLinear(
            layer_weights[W.ernie_attn_ogroup_w],
            layer_weights[W.ernie_attn_ogroup_s] if W.ernie_attn_ogroup_s in layer_weights else None,
        )
        self.o_proj = Fp8BlockLinear(
            layer_weights[W.ernie_attn_o_w],
            layer_weights[W.ernie_attn_o_s] if W.ernie_attn_o_s in layer_weights else None,
        )
        self.heads = a.h_heads
        self.head_dim = a.h_head_dim
        self.rope_dim = a.h_rope_head_dim
        self.nope_dim = a.h_head_dim - a.h_rope_head_dim
        self.window = a.window_size
        self.block = 128
        self.scale = 1.0 / math.sqrt(a.h_head_dim)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """x: [T, hidden]; positions: [T] document-relative; cu_seqlens [B+1]."""
        T = x.shape[0]
        device = x.device
        pos = positions.to(device=device, dtype=torch.long)
        # rope table over the largest doc-relative position (yarn for H);
        # rows are indexed by POSITION, not row order.
        max_pos = int(pos.max().item()) + 1 if T > 0 else 1
        freqs_table = _h_rope_table(self, max_pos, device)
        freqs_row = freqs_table[pos]  # [T, rope/2] complex
        c_q, q_rot, kv_rot = _h_project(self, x, freqs_row)
        bounds = _doc_bounds(cu_seqlens, T)
        if self.has_compressor:
            # compressor: one pooled row per complete 128-token block of EACH
            # document (blocks never cross request boundaries)
            state = _h_comp_state(self, x, pos)
            rows_all = []
            for start_d, len_d in bounds:
                n_blocks_d = len_d // self.block
                if n_blocks_d == 0:
                    continue
                st = state[start_d : start_d + n_blocks_d * self.block].view(n_blocks_d, self.block, state.shape[-1])
                starts = torch.arange(n_blocks_d, device=device) * self.block
                rows_all.append(_h_comp_reduce(self, st, starts, freqs_table, x.dtype))
            block_rows = torch.cat(rows_all, dim=0) if rows_all else None
        else:
            block_rows = None
        n_blocks_total = block_rows.shape[0] if block_rows is not None else 0
        # core attention: window ∪ complete blocks (per document)
        keys = torch.cat([kv_rot, block_rows], dim=0) if block_rows is not None else kv_rot
        same_doc = _same_doc_mask(cu_seqlens, T, device)
        tok_ok = same_doc & (pos.view(T, 1) - pos.view(1, T) < self.window)
        tok_ok &= pos.view(1, T) <= pos.view(T, 1)
        if block_rows is not None:
            # block j (doc-relative, within doc d) is visible to a query at
            # doc-relative position p iff j < (p+1)//block AND same doc.
            # Blocks were appended per doc in order, so doc d's block j sits
            # at global column offset_d + j.
            blk_ok = torch.zeros(T, n_blocks_total, dtype=torch.bool, device=device)
            offset = 0
            for start_d, len_d in bounds:
                n_blocks_d = len_d // self.block
                if n_blocks_d == 0:
                    continue
                rows = torch.arange(start_d, start_d + len_d, device=device)
                cols = torch.arange(offset, offset + n_blocks_d, device=device)
                j_rel = cols - offset
                visible = j_rel.view(1, -1) < ((pos[rows] + 1) // self.block).view(-1, 1)
                blk_ok[rows.view(-1, 1), cols.view(1, -1)] = visible
                offset += n_blocks_d
            allowed = torch.cat([tok_ok, blk_ok], dim=1)
        else:
            allowed = tok_ok
        out = _h_attend(self, q_rot, keys, allowed, freqs_row)
        return _h_output(self, out, c_q, x.dtype)

    def forward_decode(self, x_new: torch.Tensor, pos: int, cache) -> torch.Tensor:
        """Single-token incremental decode (see _h_forward_decode)."""
        return _h_forward_decode(self, x_new, pos, cache)

class ErnieDAttention(torch.nn.Module):
    """D layer: latent MQA with DSA top-k (absorbed-MLA form)."""

    def __init__(self, args, layer_weights):
        super().__init__()
        self.args = args
        a = args
        self.q_a = Fp8BlockLinear(
            layer_weights[W.ernie_attn_q_a_w],
            layer_weights[W.ernie_attn_q_a_s] if W.ernie_attn_q_a_s in layer_weights else None,
        )
        self.q_b = Fp8BlockLinear(
            layer_weights[W.ernie_attn_q_b_w],
            layer_weights[W.ernie_attn_q_b_s] if W.ernie_attn_q_b_s in layer_weights else None,
        )
        self.q_a_norm = ErnieRMSNorm(layer_weights[W.ernie_attn_qa_norm], a.norm_eps)
        self.kv_a = Fp8BlockLinear(
            layer_weights[W.ernie_attn_kv_a_w],
            layer_weights[W.ernie_attn_kv_a_s] if W.ernie_attn_kv_a_s in layer_weights else None,
        )
        self.kv_a_norm = ErnieRMSNorm(layer_weights[W.ernie_attn_kva_norm], a.norm_eps)
        self.kv_b = Fp8BlockLinear(
            layer_weights[W.ernie_attn_kv_b_w],
            layer_weights[W.ernie_attn_kv_b_s] if W.ernie_attn_kv_b_s in layer_weights else None,
        )
        self.softmax_offset = layer_weights[W.ernie_attn_softmax_offset].to(torch.float32)
        self.gate = Fp8BlockLinear(
            layer_weights[W.ernie_attn_gate_w],
            layer_weights[W.ernie_attn_gate_s] if W.ernie_attn_gate_s in layer_weights else None,
        )
        self.vha = ErnieVhaPostmix(layer_weights[W.ernie_vha_u], layer_weights[W.ernie_vha_v])
        self.o_proj = Fp8BlockLinear(
            layer_weights[W.ernie_attn_o_w],
            layer_weights[W.ernie_attn_o_s] if W.ernie_attn_o_s in layer_weights else None,
        )
        # indexer
        self.idx_wq_b = Fp8BlockLinear(layer_weights[W.ernie_indexer_wq_b_w],
            layer_weights[W.ernie_indexer_wq_b_s] if W.ernie_indexer_wq_b_s in layer_weights else None,
        )
        self.idx_wk = layer_weights[W.ernie_indexer_wk]
        self.idx_k_norm = LayerNormFp32(layer_weights[W.ernie_indexer_k_norm_w],
            layer_weights[W.ernie_indexer_k_norm_b],
        )
        self.idx_weights_proj = layer_weights[W.ernie_indexer_weights_proj_w]
        if bool(a.has_flashindexer):
            self.idx_gate_w = layer_weights[W.ernie_indexer_gate_w]
            self.idx_gate_bias = (
                layer_weights[W.ernie_indexer_gate_bias]
                if W.ernie_indexer_gate_bias in layer_weights
                else None
            )
        else:
            self.idx_gate_w = None
            self.idx_gate_bias = None
        self.flashindexer_topk_heads = int(a.flashindexer_topk_heads)
        # geometry
        self.heads = a.d_heads
        self.nope = a.d_qk_nope_head_dim
        self.rope = a.d_qk_rope_head_dim
        self.v_dim = a.d_v_head_dim
        self.c_kv = a.d_kv_lora_rank
        self.window = a.window_size
        self.topk = a.index_topk
        self.scale = 1.0 / math.sqrt(a.d_qk_nope_head_dim + a.d_qk_rope_head_dim)
        self.apply_latent_fp8_qdq = bool(a.is_nvfp4_kv)
        self._split_kv_b()

    def _split_kv_b(self):
        """Fused kv_b [H*(nope+v), C] → W_UK [H, C, nope], W_UV [H, v, C]."""
        w = self.kv_b.weight
        H, nope, v, C = self.heads, self.nope, self.v_dim, self.c_kv
        per_head = w.view(H, nope + v, C)
        self.w_uk = per_head[:, :nope].transpose(1, 2).contiguous()
        self.w_uv = per_head[:, nope:].contiguous()

    def _rope_half_split(self, t: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Indexer rope: pairs ``(i, i + R/2)`` over the first ``R`` channels."""
        R = freqs_cis.shape[-1] * 2
        half = R // 2
        dtype = t.dtype
        tf = t.to(torch.float32)
        first, second, rest = tf[..., :half], tf[..., half:R], tf[..., R:]
        cos = torch.view_as_real(freqs_cis)[..., 0]  # [T, half]
        sin = torch.view_as_real(freqs_cis)[..., 1]
        if tf.ndim == 3:
            cos = cos.view(t.shape[0], 1, half)
            sin = sin.view(t.shape[0], 1, half)
        sign = -1.0 if inverse else 1.0
        out_first = first * cos - sign * second * sin
        out_second = second * cos + sign * first * sin
        out = torch.cat([out_first, out_second, rest], dim=-1)
        return out.to(dtype)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        device = x.device
        pos = positions.to(device=device, dtype=torch.long)
        # plain rope (no yarn) for D, adjacent pairs; rows indexed by
        # document-relative POSITION (multi-request support)
        max_pos = int(pos.max().item()) + 1 if T > 0 else 1
        freqs_row = _d_rope_table(self, max_pos, device)[pos]
        idx_freqs_row = _d_idx_rope_table(self, max_pos, device)[pos]
        c_q, q_abs, latent = _d_project(self, x, freqs_row)
        q_idx_rot, w = _d_index_query(self, x, c_q, idx_freqs_row)
        k_idx_rot = _d_index_key(self, x, idx_freqs_row)
        if (
            self.args.has_flashindexer and self.idx_gate_w is not None
            and self.idx_gate_bias is not None and self.flashindexer_topk_heads < self.args.index_n_heads):
            q_idx_rot, w = flashindexer_select_heads_ref(q_idx_rot, w, self.idx_gate_w, self.idx_gate_bias, x,
                topk_heads=self.flashindexer_topk_heads,
            )
        idx_scores = _d_index_scores(self, q_idx_rot, w, k_idx_rot)  # [T, T]
        # multi-request + REF boundary: remote keys are same-document keys s
        # with s <= p - W (mcore ends = t - W + 1 exclusive); the window
        # covers [p - W + 1, p]; their union is every same-doc causal key.
        same_doc = _same_doc_mask(cu_seqlens, T, device)
        remote_ok = same_doc & (pos.view(1, T) <= pos.view(T, 1) - self.window)
        window_ok = same_doc & (pos.view(1, T) <= pos.view(T, 1)) & (pos.view(1, T) > (pos.view(T, 1) - self.window))
        allowed = _d_allowed(self, idx_scores, remote_ok, window_ok)
        latent_out = _d_attend(self, q_abs, latent, allowed)
        return _d_output(self, latent_out, c_q, x.dtype)

# ---------------------------------------------------------------------------
# D-layer stages
# ---------------------------------------------------------------------------

def _d_project(attn, x: torch.Tensor, freqs_row: torch.Tensor):
    """Absorbed-MLA projections: ``(c_q [T,1024], q_abs [T,H,C+rope] fp32,."""
    T = x.shape[0]
    H, nope, rope, C = attn.heads, attn.nope, attn.rope, attn.c_kv
    c_q = attn.q_a_norm(attn.q_a(x))  # [T, 1024]
    q = attn.q_b(c_q).view(T, H, nope + rope)
    q_pe = _apply_rope(q[..., nope:], freqs_row)
    kv = attn.kv_a(x)  # [T, 576]
    c_kv = attn.kv_a_norm(kv[..., :C])  # [T, 512]
    k_pe = _apply_rope(kv[..., C:], freqs_row)
    # absorbed query [q_nope W_UK | q_pe] and latent key [c_kv | k_pe]
    q_nope = q[..., :nope]
    try:
        apply_qdq = bool(attn.apply_latent_fp8_qdq)
    except AttributeError:
        apply_qdq = False
    if apply_qdq:
        from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (fp8_group128_ue8m0_qdq,)

        q_nope = fp8_group128_ue8m0_qdq(q_nope)
    q_abs = torch.cat([torch.einsum("thd,hcd->thc", q_nope.to(torch.float32), attn.w_uk.to(torch.float32)),
            q_pe.to(torch.float32),
        ],
        dim=-1,
    )  # [T, H, C+rope]
    latent = torch.cat([c_kv, k_pe], dim=-1)  # [T, 576]
    return c_q, q_abs, latent

def _d_index_query(attn, x: torch.Tensor, c_q: torch.Tensor, idx_freqs_row):
    """Indexer query (rotated, ``[T, HI, DI]``) and head weights ``[T, HI]``."""
    T = x.shape[0]
    Hidx = attn.args.index_n_heads
    d = attn.args.index_head_dim
    q_idx = attn.idx_wq_b(c_q).view(T, Hidx, d)
    q_rot = attn._rope_half_split(q_idx, idx_freqs_row)
    w = F.linear(x, attn.idx_weights_proj).to(torch.float32)
    w = w * (Hidx ** -0.5) * (d ** -0.5)
    return q_rot, w

def _d_index_key(attn, x: torch.Tensor, idx_freqs_row) -> torch.Tensor:
    """Rotated single-head indexer key ``[T, DI]`` (the."""
    T = x.shape[0]
    d = attn.args.index_head_dim
    k_idx = attn.idx_k_norm(F.linear(x, attn.idx_wk))  # [T, d]
    return attn._rope_half_split(k_idx.view(T, 1, d), idx_freqs_row).view(T, d)

def _d_index_scores(attn, q_rot, w, idx_keys) -> torch.Tensor:
    """``score(t, s) = DI^-1/2 sum_h w_t^h relu(q_t^h . k_s)`` → ``[T, S]``."""
    d = attn.args.index_head_dim
    scores = torch.relu(torch.einsum("thd,sd->hts", q_rot.to(torch.float32), idx_keys.to(torch.float32)))
    return torch.einsum("th,hts->ts", w, scores) * (d ** -0.5)

def _d_allowed(attn, idx_scores, remote_ok, window_ok) -> torch.Tensor:
    """TopK over remote keys ∪ window → allowed ``[T, S]`` bool."""
    idx_scores = idx_scores.masked_fill(~remote_ok, float("-inf"))
    S = idx_scores.shape[-1]
    k_avail = min(attn.topk, S)
    top_scores, top_idx = torch.topk(idx_scores, k=k_avail, dim=-1)
    valid = torch.isfinite(top_scores)
    top_idx = torch.where(valid, top_idx, torch.full_like(top_idx, -1))
    allowed = _topk_allowed(top_idx, valid, S)
    allowed |= window_ok
    return allowed

def _d_attend(attn, q_abs, latent_keys, allowed) -> torch.Tensor:
    """Sparse attention on the allowed set over ALL 576 channels; value =."""
    latent_key = latent_keys.to(torch.float32)
    logits = torch.einsum("thc,sc->hts", q_abs, latent_key) * attn.scale
    logits = logits.masked_fill(~allowed.view(1, allowed.shape[0], -1), float("-inf"))
    probs = _sink_softmax(logits, attn.softmax_offset)  # [H, T, S]
    return torch.einsum("hts,sc->htc", probs, latent_key[:, : attn.c_kv])

def _d_output(attn, latent_out, c_q, dtype) -> torch.Tensor:
    """V-up projection + VHA + gate + o_proj."""
    T = latent_out.shape[1]
    lat_in = latent_out
    try:
        apply_qdq = bool(attn.apply_latent_fp8_qdq)
    except AttributeError:
        apply_qdq = False
    if apply_qdq:
        from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (fp8_group128_ue8m0_qdq,)

        lat_in = fp8_group128_ue8m0_qdq(lat_in.to(dtype)).to(torch.float32)
    projected = torch.einsum(
        "htc,hdc->htd", lat_in, attn.w_uv.to(torch.float32)
    ).permute(1, 0, 2)  # [T, H, v]
    # round the fp32 core to the activation dtype before the VHA mix
    projected = attn.vha(projected.to(dtype))
    flat = projected.reshape(T, attn.heads * attn.v_dim)
    gate = torch.sigmoid(attn.gate(c_q).to(torch.float32)).to(flat.dtype)
    return attn.o_proj(flat * gate)

class ErnieDecodeCache:
    """Per-layer in-RAM key cache for single-request incremental decode."""

    def __init__(self):
        self.kv_rot = None  # H
        self.comp_state = None  # H
        self.blocks = None  # H
        self.latent = None  # D
        self.idx_k = None  # D
        self.seq_len = 0

    @staticmethod
    def _cat(prev, row):
        return row if prev is None else torch.cat([prev, row], dim=0)

    def append_h(self, kv_rot_row, state_row, block_row):
        self.kv_rot = self._cat(self.kv_rot, kv_rot_row)
        if state_row is not None:
            self.comp_state = self._cat(self.comp_state, state_row)
        if block_row is not None:
            self.blocks = self._cat(self.blocks, block_row)
        self.seq_len += 1

    def append_d(self, latent_row, idx_k_row):
        self.latent = self._cat(self.latent, latent_row)
        self.idx_k = self._cat(self.idx_k, idx_k_row)
        self.seq_len += 1

def _h_forward_decode(attn, x_new: torch.Tensor, pos: int, cache: ErnieDecodeCache) -> torch.Tensor:
    """H-layer single-token incremental decode (module-level oracle)."""
    device = x_new.device
    pos_t = torch.tensor([pos], dtype=torch.long, device=device)
    freqs_table = _h_rope_table(attn, pos + 1, device)
    freqs_row = freqs_table[pos_t]
    c_q, q_rot, kv_rot = _h_project(attn, x_new, freqs_row)
    if attn.has_compressor:
        state_new = _h_comp_state(attn, x_new, pos_t)  # [1, 1024] fp32
        # compressor block completion: block j = (pos+1)/128 - 1 completes with
        # this token when (pos+1) % 128 == 0; its rows are the last (block-1)
        # cached states + this token's (appended only after this branch).
        block_row = None
        if (pos + 1) % attn.block == 0:
            j = (pos + 1) // attn.block - 1
            prev = cache.comp_state[-(attn.block - 1) :] if attn.block > 1 else state_new[:0]
            st = torch.cat([prev, state_new], dim=0).unsqueeze(0)  # [1, 128, 1024]
            assert st.shape[1] == attn.block, (st.shape, pos)
            starts = torch.tensor([j * attn.block], dtype=torch.long, device=device)
            block_row = _h_comp_reduce(attn, st, starts, freqs_table, x_new.dtype)
        cache.append_h(kv_rot, state_new, block_row)
    else:
        cache.append_h(kv_rot, None, None)
    lo = max(0, pos - attn.window + 1)
    keys = cache.kv_rot[lo : pos + 1]
    if attn.has_compressor:
        n_done = (pos + 1) // attn.block
        if n_done and cache.blocks is not None:
            keys = torch.cat([keys, cache.blocks[:n_done]], dim=0)
    out = _h_attend(attn, q_rot, keys, None, freqs_row)
    return _h_output(attn, out, c_q, x_new.dtype)

def _d_forward_decode(attn, x_new: torch.Tensor, pos: int, cache: ErnieDecodeCache) -> torch.Tensor:
    """D-layer single-token incremental decode (module-level oracle)."""
    device = x_new.device
    pos_t = torch.tensor([pos], dtype=torch.long, device=device)
    freqs_row = _d_rope_table(attn, pos + 1, device)[pos_t]
    idx_freqs_row = _d_idx_rope_table(attn, pos + 1, device)[pos_t]
    c_q, q_abs, latent = _d_project(attn, x_new, freqs_row)
    q_idx_rot, w = _d_index_query(attn, x_new, c_q, idx_freqs_row)
    k_idx_rot = _d_index_key(attn, x_new, idx_freqs_row)
    cache.append_d(latent, k_idx_rot)
    S = cache.latent.shape[0]
    idx_scores = _d_index_scores(attn, q_idx_rot, w, cache.idx_k)  # [1, S]
    remote_ok, window_ok = _d_decode_masks(attn, pos, S, device)
    allowed = _d_allowed(attn, idx_scores, remote_ok, window_ok)
    latent_out = _d_attend(attn, q_abs, cache.latent, allowed)
    return _d_output(attn, latent_out, c_q, x_new.dtype)

def _d_decode_masks(attn, pos: int, S: int, device):
    """``(remote_ok, window_ok) [1, S]`` for a query at ``pos`` over keys at."""
    remote_ok = torch.zeros(1, S, dtype=torch.bool, device=device)
    remote_ok[0, : max(0, pos - attn.window + 1)] = True
    window_ok = torch.zeros(1, S, dtype=torch.bool, device=device)
    window_ok[0, max(0, pos - attn.window + 1) : pos + 1] = True
    return remote_ok, window_ok

def _d_attention_forward_decode(self, x_new, pos, cache):
    return _d_forward_decode(self, x_new, pos, cache)

ErnieDAttention.forward_decode = _d_attention_forward_decode
