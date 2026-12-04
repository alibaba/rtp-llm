"""Hy4-flash compressed and token-level Lightning indexers."""
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.hy4flash import flash_mla_decode
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.utils.model_weight import W
_FAST_TOPK_SUPPORTED = {512, 1024, 2048}
_TOPK_V3_WORKSPACES: Dict[torch.device, torch.Tensor] = {}
_INDEXER_LOGITS_MAX_ELEMS = 256_000_000
def _partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int, *, inplace: bool = False,
    ) -> torch.Tensor:
    """Rotate the trailing ``rope_dim`` channels of ``x [..., heads, D>=rope]``."""
    if inplace:
        from rtp_llm.models_py.modules.hy4flash import fused_kv_write
        if fused_kv_write.fused_partial_rope_inplace(x, cos, sin, rope_dim):
            return x
    passthrough, rotary = x.split([x.shape[-1] - rope_dim, rope_dim], dim=-1)
    rotary, _ = apply_hy4_rope(rotary, rotary, cos, sin)
    return torch.cat([passthrough, rotary], dim=-1)
def _get_topk_v3_workspace(device: torch.device) -> torch.Tensor:
    if device not in _TOPK_V3_WORKSPACES:
        _TOPK_V3_WORKSPACES[device] = torch.empty((64,), dtype=torch.uint8, device=device)
    return _TOPK_V3_WORKSPACES[device]
def _fast_topk_raw(flat_c: torch.Tensor, k: int, row_len: int, row_lens: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None, *, lens_cache: Optional[Dict] = None,) -> Optional[torch.Tensor]:
    'Select top-``k`` (``k in {512, 1024, 2048}``) int32 indices ``[rows, k]``.'
    if (k not in _FAST_TOPK_SUPPORTED or row_len < k or not flat_c.is_cuda
        or flat_c.dtype not in (torch.float32, torch.bfloat16) or torch.is_grad_enabled()):
        return None
    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops
        try:
            op_v3 = rtp_llm_ops.topk_v3
        except AttributeError:
            op_v3 = None
        op = (rtp_llm_ops.fast_topk_v2 if k == 2048 else rtp_llm_ops.fast_topk_v2_variable)
    except (ImportError, AttributeError):
        return None
    if op_v3 is None and op is None:
        return None
    if (op_v3 is None or row_starts is not None or flat_c.stride(-1) != 1) and (
        flat_c.dtype != torch.float32 or op is None):
        return None
    rows = int(flat_c.shape[0])
    device = flat_c.device
    out = torch.empty((rows, k), dtype=torch.int32, device=device)
    if rows == 0:
        return out
    if row_lens is not None:
        lens_i32 = (row_lens.reshape(rows).to(device=device, dtype=torch.int32).contiguous())
    else:
        lens_i32 = None
        if lens_cache is not None:
            lkey = ("fast_topk_lens", rows, int(row_len), device)
            lens_i32 = lens_cache[lkey] if lkey in lens_cache else None
            if lens_i32 is None:
                from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
                lens_i32 = indexer_score_kernels.fill_i32_triton(rows, int(row_len), device)
                lens_cache[lkey] = lens_i32
        if lens_i32 is None:
            from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
            lens_i32 = indexer_score_kernels.fill_i32_triton(rows, int(row_len), device)
    if op_v3 is not None and row_starts is None and flat_c.stride(-1) == 1:
        op_v3(flat_c, lens_i32, out, _get_topk_v3_workspace(device), k, int(row_len))
        return out
    rs = (None if row_starts is None else row_starts.reshape(rows).to(device=device, dtype=torch.int32).contiguous())
    flat_fb = flat_c if flat_c.is_contiguous() else flat_c.contiguous()
    if k == 2048:
        op(flat_fb, out, lens_i32, rs)
    else:
        op(flat_fb, out, lens_i32, rs, k)
    return out
def _fast_topk_prune_one(flat: torch.Tensor, topk: int, row_len: int, row_starts: Optional[torch.Tensor] = None,
    append_col: Optional[torch.Tensor] = None, row_lens: Optional[torch.Tensor] = None, *,
    lens_cache: Optional[Dict] = None,) -> Optional[torch.Tensor]:
    'Capture-safe fast top-k selection for ``k = topk + 1 in {512, 1024, 2048}``.'
    k = topk + 1
    if (k not in _FAST_TOPK_SUPPORTED or row_len < k or not flat.is_cuda or flat.dtype != torch.float32
        or torch.is_grad_enabled()):
        return None
    flat_c = flat.contiguous()
    rows = flat_c.shape[0]
    device = flat_c.device
    out = _fast_topk_raw(flat_c, k, row_len, row_lens=row_lens, row_starts=row_starts, lens_cache=lens_cache,)
    if out is None:
        return None
    if row_starts is None:
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        pruned = indexer_score_kernels.fast_topk_prune_one_triton(flat_c, out, append_val=append_col)
        if pruned is not None:
            return pruned
    out_l = out.long()
    if row_starts is None:
        gather_idx = out_l.clamp(min=0, max=max(int(flat_c.shape[1]) - 1, 0))
    else:
        rs_l = row_starts.reshape(rows).to(device=device, dtype=torch.long).unsqueeze(-1)
        gather_idx = (out_l + rs_l).clamp(min=0, max=max(int(flat_c.shape[1]) - 1, 0))
    vals = torch.gather(flat_c, 1, gather_idx)
    vals = torch.where(out_l >= 0, vals, torch.full_like(vals, float("-inf")))
    min_pos = vals.argmin(dim=-1, keepdim=True)
    out_l.scatter_(1, min_pos, out_l[:, -1:].clone())
    res = out_l[:, :topk]
    if append_col is not None:
        return torch.cat([res, append_col.reshape(rows, 1).to(res.dtype)], dim=-1)
    return res
def _select_recall_set(logits: torch.Tensor, topk: int) -> torch.Tensor:
    'The recall selection (top-``topk`` indices over each logits row).'
    flat = logits.reshape(-1, logits.shape[-1])
    fast = _fast_topk_prune_one(flat, topk, flat.shape[-1])
    if fast is not None:
        return fast.view(logits.shape[:-1] + (topk,))
    return logits.topk(topk, dim=-1).indices
class Hy4CompressedIndexer:
    is_token_indexer: bool = False
    wq_b: Optional[torch.Tensor] = None
    wk: Optional[torch.Tensor] = None
    topk: int = 0
    def __init__(self, args, lw: Dict, rope: Hy4Rope):
        self.args = args
        self.ratio = args.indexer_compress_ratio
        self.heads = args.indexer_heads
        self.head_dim = args.indexer_head_dim
        self.group_topk = args.indexer_group_topk
        self.rope_dim = args.qk_rope
        self.eps = args.norm_eps
        self.rope = rope
        self.query_w = lw[W.hy4_indexer_wq]
        self.head_w = lw[W.hy4_indexer_head_w]
        self.token_key_w = lw[W.hy4_indexer_wk]
        self.token_key_norm = lw[W.hy4_indexer_token_norm]
        self.key_value_w = lw[W.hy4_indexer_kv_proj].float()
        self.key_gate_w = lw[W.hy4_indexer_kgate].float()
        self.key_norm = lw[W.hy4_indexer_key_norm].float()
        self.ape = lw[W.hy4_indexer_ape].float()
        self._ozaki_weights = None
        self._fp16_pool_weights = None
        self._pool_weight_versions = None
        self._refresh_pool_weight_state()
    def _refresh_pool_weight_state(self):
        vers = (0 if self.key_value_w.is_inference() else int(self.key_value_w._version),
            0 if self.key_gate_w.is_inference() else int(self.key_gate_w._version),
            0 if self.ape.is_inference() else int(self.ape._version),
            0 if self.key_norm.is_inference() else int(self.key_norm._version), int(self.key_value_w.data_ptr()),
            int(self.key_gate_w.data_ptr()), int(self.ape.data_ptr()), int(self.key_norm.data_ptr()),)
        if vers == self._pool_weight_versions:
            return
        self._pool_weight_versions = vers
        self._ozaki_weights = None
        self._fp16_pool_weights = None
        if (self.key_value_w.is_cuda and self.key_gate_w.is_cuda and self.ratio == 4 and self.head_dim == 128
            and tuple(self.key_value_w.shape) == (128, 128) and tuple(self.key_gate_w.shape) == (128, 128)):
            wv_t = self.key_value_w.t().contiguous()
            wv_hi = wv_t.to(torch.bfloat16)
            wv_lo = (wv_t - wv_hi.float()).to(torch.bfloat16)
            wg_t = self.key_gate_w.t().contiguous()
            wg_hi = wg_t.to(torch.bfloat16)
            wg_lo = (wg_t - wg_hi.float()).to(torch.bfloat16)
            self._ozaki_weights = (wv_hi, wv_lo, wg_hi, wg_lo)
            max_v = float(self.key_value_w.abs().max().item())
            max_g = float(self.key_gate_w.abs().max().item())
            if (1e-12 < max_v < 1e12 and 1e-12 < max_g < 1e12 and bool(torch.isfinite(self.key_value_w).all())
                and bool(torch.isfinite(self.key_gate_w).all())):
                sv = max_v / 4.0
                sg = max_g / 4.0
                eps_v = float(self.eps) / (sv * sv)
                if eps_v < 1e30:
                    wvu_f16 = (self.key_value_w / sv).to(torch.float16).contiguous()
                    wgu_f16 = (self.key_gate_w / sg).to(torch.float16).contiguous()
                    self._fp16_pool_weights = (wvu_f16, wgu_f16, sg, eps_v)
    def can_pool_paged(self, hidden: torch.Tensor) -> bool:
        """Whether direct-paged Ozaki pooling + M-RoPE can bypass paged_read."""
        return (self._ozaki_weights is not None and self.rope_dim == 64 and hidden.is_cuda
            and hidden.dtype == torch.bfloat16 and not torch.is_grad_enabled())
    def token_keys(self, hidden: torch.Tensor, *, pre_k: Optional[torch.Tensor] = None) -> torch.Tensor:
        """hidden [B, S, C] -> normed token keys [B, S, 128]."""
        if pre_k is not None:
            from rtp_llm.models_py.modules.hy4flash.norm_kernels import (rmsnorm_strided,)
            return rmsnorm_strided(pre_k, self.token_key_norm, self.eps)
        keys = F.linear(hidden, self.token_key_w)
        return hy4_rmsnorm(keys, self.token_key_norm, self.eps)
    def _pool_groups_maybe_rope(self, token_keys: Optional[torch.Tensor], *, paged_pool=None, B: Optional[int] = None,
        k_max: Optional[int] = None, g_cos: Optional[torch.Tensor] = None, g_sin: Optional[torch.Tensor] = None,):
        'Pool token keys into group keys, optionally reading directly from'
        from rtp_llm.models_py.modules.hy4flash import indexer_pool_kernels
        if self._ozaki_weights is not None and not torch.is_grad_enabled():
            wv_hi, wv_lo, wg_hi, wg_lo = self._ozaki_weights
            if paged_pool is not None and B is not None and k_max is not None:
                n_groups = int(k_max) // self.ratio
                fused = indexer_pool_kernels.pool_groups_fused_bf16(paged_pool.flat, wv_hi, wv_lo, wg_hi, wg_lo,
                    self.ape, self.key_norm, self.eps, B=int(B), n_groups=n_groups, table=paged_pool.table,
                    seq=paged_pool.seq, row_stride=paged_pool.row, n_blocks=paged_pool.n_blocks, g_cos=g_cos,
                    g_sin=g_sin, fp16_weights=self._fp16_pool_weights,)
                if fused is not None:
                    return fused, (g_cos is not None and g_sin is not None)
            elif (token_keys is not None and token_keys.is_cuda and token_keys.dtype == torch.bfloat16
                and token_keys.is_contiguous() and int(token_keys.shape[-1]) == 128):
                B_in, K, _ = token_keys.shape
                n_groups = int(K) // self.ratio
                fused = indexer_pool_kernels.pool_groups_fused_bf16(token_keys, wv_hi, wv_lo, wg_hi, wg_lo, self.ape,
                    self.key_norm, self.eps, B=int(B_in), n_groups=n_groups, k_stride=int(K), g_cos=g_cos,
                    g_sin=g_sin, fp16_weights=self._fp16_pool_weights,)
                if fused is not None:
                    return fused, (g_cos is not None and g_sin is not None)
        if token_keys is None:
            if paged_pool is not None and B is not None and k_max is not None:
                from rtp_llm.models_py.modules.hy4flash import paged_kernels
                dev = paged_pool.flat.device
                token_keys = paged_kernels.paged_read(paged_pool.flat,
                    torch.zeros((int(B),), dtype=torch.long, device=dev),
                    torch.full((int(B),), int(k_max), dtype=torch.long, device=dev), paged_pool.table, int(k_max),
                    int(paged_pool.seq), int(paged_pool.row), int(paged_pool.width), int(paged_pool.n_blocks),
                    int(paged_pool.entry), None, validate=False,)
                if (self._ozaki_weights is not None and not torch.is_grad_enabled() and token_keys.is_cuda
                    and token_keys.dtype == torch.bfloat16 and token_keys.is_contiguous()
                    and int(token_keys.shape[-1]) == 128):
                    wv_hi, wv_lo, wg_hi, wg_lo = self._ozaki_weights
                    B_in, K_in, _ = token_keys.shape
                    fused = indexer_pool_kernels.pool_groups_fused_bf16(token_keys, wv_hi, wv_lo, wg_hi, wg_lo,
                        self.ape, self.key_norm, self.eps, B=int(B_in), n_groups=int(K_in) // self.ratio,
                        k_stride=int(K_in), g_cos=g_cos, g_sin=g_sin, fp16_weights=self._fp16_pool_weights,)
                    if fused is not None:
                        return fused, (g_cos is not None and g_sin is not None)
            else:
                raise RuntimeError("HY4_INDEXER_POOL: direct-paged pool_groups_fused_bf16 declined "
                    "without a contiguous token_keys fallback tensor")
        B_in, K, D = token_keys.shape
        n_groups = K // self.ratio
        grouped = (token_keys[:, : n_groups * self.ratio].reshape(B_in, n_groups, self.ratio, D).float())
        values = F.linear(grouped, self.key_value_w)
        gates = F.linear(grouped, self.key_gate_w)
        fused = indexer_pool_kernels.pool_epilogue_fused(values, gates, self.ape, self.key_norm, self.ratio, self.eps)
        if fused is not None:
            return fused, False
        pooled = (values * (gates + self.ape).softmax(dim=2)).sum(dim=2)
        pooled = pooled * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        pooled = pooled * self.key_norm
        return pooled.to(token_keys.dtype), False
    def pool_groups(self, token_keys: torch.Tensor) -> torch.Tensor:
        """[B, K, 128] -> group keys [B, K//ratio, 128], fp32-equivalent interior."""
        group_keys, _ = self._pool_groups_maybe_rope(token_keys)
        return group_keys
    def _partial_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, inplace: bool = False,):
        """Rotate the trailing rope_dim channels of x [..., heads, D>=rope]."""
        return _partial_rope(x, cos, sin, self.rope_dim, inplace=inplace)
    def group_recall(self, hidden: torch.Tensor, q_resid: torch.Tensor, group_keys: torch.Tensor,
        group_position_ids: torch.Tensor, position_ids: torch.Tensor, query_group_index: torch.Tensor, *,
        cos_sin=None, group_cos_sin=None, keys_pre_roped: bool = False, pre_q: Optional[torch.Tensor] = None,
        pre_hw: Optional[torch.Tensor] = None, lens_cache: Optional[Dict] = None,) -> torch.Tensor:
        """-> recalled group ids [B, S, group_topk] (last column = own)."""
        B, S, _ = hidden.shape
        n_groups = group_keys.shape[1]
        q_src = pre_q if pre_q is not None else F.linear(q_resid, self.query_w)
        query = q_src.view(B, S, self.heads, self.head_dim)
        if cos_sin is not None:
            q_cos, q_sin = cos_sin
        else:
            q_cos, q_sin = self.rope.cos_sin(position_ids, "indexed_attention")
        query = self._partial_rope(query, q_cos, q_sin, inplace=True)
        if keys_pre_roped:
            keys = group_keys
        else:
            if group_cos_sin is not None:
                g_cos, g_sin = group_cos_sin
            else:
                g_cos, g_sin = self.rope.cos_sin(group_position_ids, "indexed_attention")
            keys = self._partial_rope(group_keys.unsqueeze(2), g_cos, g_sin).squeeze(2)
        hw_raw = pre_hw if pre_hw is not None else F.linear(hidden, self.head_w)
        head_scale = self.heads**-0.5 * self.head_dim**-0.5
        complete_topk = min(self.group_topk - 1, n_groups)
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        if query_group_index.numel() == B * S:
            own_lens = query_group_index.reshape(B, S)
        elif query_group_index.numel() == B:
            own_lens = query_group_index.reshape(B, 1).expand(B, S)
        else:
            own_lens = None
        if own_lens is not None:
            capturing = bool(query.is_cuda and torch.cuda.is_current_stream_capturing())
            max_elems = _INDEXER_LOGITS_MAX_ELEMS
            if (not capturing and S > 1 and n_groups > 0 and B * S * n_groups > max_elems):
                chunk_s = max(1, max_elems // max(B * n_groups, 1))
                if chunk_s >= 8:
                    chunk_s = (chunk_s // 8) * 8
                if chunk_s < S:
                    parts = []
                    all_fast = True
                    for s0 in range(0, S, chunk_s):
                        s1 = min(S, s0 + chunk_s)
                        own_c = own_lens[:, s0:s1]
                        bf16_logits = indexer_score_kernels.batched_bf16_mqa_logits(query[:, s0:s1], keys,
                            hw_raw[:, s0:s1], own_c, head_scale=head_scale,)
                        if bf16_logits is None:
                            all_fast = False
                            break
                        fast = _fast_topk_prune_one(bf16_logits, complete_topk, n_groups,
                            append_col=own_c.reshape(-1), row_lens=own_c, lens_cache=lens_cache,)
                        if fast is not None:
                            parts.append(fast.view(B, s1 - s0, complete_topk + 1))
                        else:
                            recalled = _select_recall_set(bf16_logits.view(B, s1 - s0, n_groups), complete_topk)
                            parts.append(torch.cat([recalled, own_c.unsqueeze(-1)], dim=-1))
                        del bf16_logits
                    if all_fast:
                        return torch.cat(parts, dim=1)
            bf16_logits = indexer_score_kernels.batched_bf16_mqa_logits(
                query, keys, hw_raw, own_lens, head_scale=head_scale)
            if bf16_logits is not None:
                fast = _fast_topk_prune_one(bf16_logits, complete_topk, n_groups,
                    append_col=query_group_index.reshape(-1), row_lens=own_lens, lens_cache=lens_cache,)
                if fast is not None:
                    return fast.view(B, S, complete_topk + 1)
                recalled = _select_recall_set(bf16_logits.view(B, S, n_groups), complete_topk)
                return torch.cat([recalled, query_group_index.unsqueeze(-1)], dim=-1)
        head_weights = hw_raw.float() * head_scale
        q = query.float()
        k = keys.float().unsqueeze(1)
        scores = F.relu(torch.matmul(q, k.transpose(-1, -2)))
        logits = torch.matmul(head_weights.unsqueeze(-2), scores).squeeze(-2)
        group_ids = torch.arange(n_groups, device=logits.device)
        logits = logits.masked_fill(group_ids >= query_group_index.unsqueeze(-1), float("-inf"))
        recalled = _select_recall_set(logits, complete_topk)
        return torch.cat([recalled, query_group_index.unsqueeze(-1)], dim=-1)
    def _resolve_group_cos_sin(self, indexer_position_ids: torch.Tensor, n_groups: int, rope_cache: Optional[Dict], *,
        sequential_group_positions: bool = False,):
        idx_pos = indexer_position_ids
        if idx_pos.dim() == 2:
            idx_pos = idx_pos.unsqueeze(0).expand(3, -1, -1)
        group_position_ids = idx_pos[..., : n_groups * self.ratio : self.ratio]
        if rope_cache is None:
            return group_position_ids, None
        gkey = ("group_seq" if sequential_group_positions else "group", id(self.rope), id(indexer_position_ids),
            n_groups,)
        cached = rope_cache[gkey] if gkey in rope_cache else None
        if cached is None:
            B_pos = int(group_position_ids.shape[1])
            if sequential_group_positions and B_pos > 1:
                c1, s1 = self.rope.cos_sin(group_position_ids[:, :1, :], "indexed_attention", allow_broadcast=True,)
                cached = (c1.expand(B_pos, n_groups, -1), s1.expand(B_pos, n_groups, -1))
            else:
                cached = self.rope.cos_sin(group_position_ids, "indexed_attention", allow_broadcast=True)
            rope_cache[gkey] = cached
        return group_position_ids, cached

    def token_mask(
        self,
        hidden: torch.Tensor,
        q_resid: torch.Tensor,
        token_keys_full: torch.Tensor,
        position_ids: torch.Tensor,
        indexer_position_ids: torch.Tensor,
        kv_len,
        kv_limit: int = None,
        *,
        cos_sin=None,
        rope_cache: Optional[Dict] = None,
        pre_q: Optional[torch.Tensor] = None,
        pre_hw: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """-> bool mask [B, S, K], True = recalled (keep)."""
        B, S, _ = hidden.shape
        device = hidden.device
        K = int(token_keys_full.shape[1])
        if torch.is_tensor(kv_len):
            kv_lens = kv_len.reshape(-1).to(device=device, dtype=torch.long)
            if kv_lens.shape[0] != B:
                raise ValueError(
                    f"HY4_INDEXER_KV_LENS: kv_len batch {kv_lens.shape[0]} != "
                    f"hidden batch {B}"
                )
            if kv_limit is not None:
                limit = int(kv_limit)
            elif kv_lens.is_cuda and torch.cuda.is_current_stream_capturing():
                limit = K
            else:
                limit = int(kv_lens.max())
            dense_width = K
        else:
            kv_lens = torch.full((B,), int(kv_len), dtype=torch.long, device=device)
            limit = int(kv_len)
            dense_width = limit
        if limit <= self.args.candidate_topk:
            return torch.ones(B, S, dense_width, dtype=torch.bool, device=device)
        n_groups = K // self.ratio
        query_slots = (
            q_positions.reshape(B, S).to(device=device, dtype=torch.long)
            if q_positions is not None
            else kv_lens[:, None] - S + torch.arange(S, device=device)
        )
        query_group_index = query_slots // self.ratio
        group_position_ids, group_cos_sin = self._resolve_group_cos_sin(
            indexer_position_ids, n_groups, rope_cache
        )
        if group_cos_sin is None:
            group_cos_sin = self.rope.cos_sin(
                group_position_ids, "indexed_attention", allow_broadcast=True
            )
        g_cos, g_sin = group_cos_sin
        group_keys, keys_roped = self._pool_groups_maybe_rope(
            token_keys_full, g_cos=g_cos, g_sin=g_sin
        )
        recall = self.group_recall(
            hidden,
            q_resid,
            group_keys,
            group_position_ids,
            position_ids,
            query_group_index,
            cos_sin=cos_sin,
            group_cos_sin=group_cos_sin,
            keys_pre_roped=keys_roped,
            pre_q=pre_q,
            pre_hw=pre_hw,
        )
        offsets = torch.arange(self.ratio, device=device)
        recalled = (recall.unsqueeze(-1) * self.ratio + offsets).flatten(-2)
        recalled = torch.minimum(recalled, (kv_lens - 1)[:, None, None])
        valid_group = (recall >= 0) & (recall < query_group_index.unsqueeze(-1))
        valid_group[..., -1] = True
        valid = (
            valid_group.unsqueeze(-1).expand(-1, -1, -1, self.ratio).reshape(B, S, -1)
        )
        scratch = torch.where(valid, recalled, torch.full_like(recalled, K))
        keep = torch.zeros(B, S, K + 1, dtype=torch.bool, device=device)
        keep.scatter_(-1, scratch, True)
        keep = keep[..., :K]
        keep = keep | (kv_lens <= self.args.candidate_topk).view(B, 1, 1)
        return keep

    def topk_indices(self, hidden: torch.Tensor, q_resid: torch.Tensor, token_keys_full: Optional[torch.Tensor],
        position_ids: torch.Tensor, indexer_position_ids: torch.Tensor, kv_len, kv_limit: Optional[int] = None, *,
        allow_dense_shortcut: bool = False, cos_sin=None, rope_cache: Optional[Dict] = None, indexer_pool=None,
        k_max: Optional[int] = None, pre_q: Optional[torch.Tensor] = None, pre_hw: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None, sequential_group_positions: bool = False,
        step_index_cache: Optional[Dict] = None, query_group_index_override: Optional[torch.Tensor] = None,
        write_starts: Optional[torch.Tensor] = None,):
        'Emit deduplicated, left-aligned int32 recalled token indices'
        res = self._topk_indices_core(hidden, q_resid, token_keys_full, position_ids, indexer_position_ids, kv_len,
            kv_limit=kv_limit, allow_dense_shortcut=allow_dense_shortcut, cos_sin=cos_sin, rope_cache=rope_cache,
            indexer_pool=indexer_pool, k_max=k_max, pre_q=pre_q, pre_hw=pre_hw, q_positions=q_positions,
            sequential_group_positions=sequential_group_positions, kv_phys_meta=None,
            step_index_cache=step_index_cache, query_group_index_override=query_group_index_override,
            write_starts=write_starts,)
        if res is None:
            return None
        return res[0], res[1]
    def topk_phys_indices(self, hidden: torch.Tensor, q_resid: torch.Tensor, token_keys_full: Optional[torch.Tensor],
        position_ids: torch.Tensor, indexer_position_ids: torch.Tensor, kv_len, kv_limit: Optional[int] = None, *,
        kv_phys_meta: tuple, allow_dense_shortcut: bool = False, cos_sin=None, rope_cache: Optional[Dict] = None,
        indexer_pool=None, k_max: Optional[int] = None, pre_q: Optional[torch.Tensor] = None,
        pre_hw: Optional[torch.Tensor] = None, q_positions: Optional[torch.Tensor] = None,
        sequential_group_positions: bool = False, step_index_cache: Optional[Dict] = None,
        query_group_index_override: Optional[torch.Tensor] = None, write_starts: Optional[torch.Tensor] = None,
        allow_pad_split_kv: bool = False,):
        'Direct-paged compressed-indexer recall returning'
        return self._topk_indices_core(hidden, q_resid, token_keys_full, position_ids, indexer_position_ids, kv_len,
            kv_limit=kv_limit, allow_dense_shortcut=allow_dense_shortcut, cos_sin=cos_sin, rope_cache=rope_cache,
            indexer_pool=indexer_pool, k_max=k_max, pre_q=pre_q, pre_hw=pre_hw, q_positions=q_positions,
            sequential_group_positions=sequential_group_positions, kv_phys_meta=kv_phys_meta,
            step_index_cache=step_index_cache, query_group_index_override=query_group_index_override,
            write_starts=write_starts, allow_pad_split_kv=allow_pad_split_kv,)
    def _score_mqa_chunk(self, q_c: torch.Tensor, hw_c: torch.Tensor, qgi_c: torch.Tensor, qc_c: torch.Tensor,
        qs_c: torch.Tensor, head_scale: float, *, gk_b: torch.Tensor, indexer_score_kernels, skip_oob_fill: bool,
        ) -> Optional[torch.Tensor]:
        logits = indexer_score_kernels.batched_bf16_mqa_logits(q_c, gk_b, hw_c, qgi_c, head_scale=head_scale,
            q_cos=qc_c, q_sin=qs_c, skip_oob_fill=skip_oob_fill,)
        if logits is None:
            q_cr = self._partial_rope(q_c.contiguous(), qc_c, qs_c, inplace=True)
            logits = indexer_score_kernels.batched_bf16_mqa_logits(q_cr, gk_b, hw_c, qgi_c, head_scale=head_scale,
                skip_oob_fill=skip_oob_fill,)
        return logits
    def _topk_indices_core(self, hidden: torch.Tensor, q_resid: torch.Tensor, token_keys_full: Optional[torch.Tensor],
        position_ids: torch.Tensor, indexer_position_ids: torch.Tensor, kv_len, kv_limit: Optional[int] = None, *,
        allow_dense_shortcut: bool = False, cos_sin=None, rope_cache: Optional[Dict] = None, indexer_pool=None,
        k_max: Optional[int] = None, pre_q: Optional[torch.Tensor] = None, pre_hw: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None, sequential_group_positions: bool = False,
        kv_phys_meta: Optional[tuple] = None, step_index_cache: Optional[Dict] = None,
        query_group_index_override: Optional[torch.Tensor] = None, write_starts: Optional[torch.Tensor] = None,
        allow_pad_split_kv: bool = False,):
        B, S, _ = hidden.shape
        device = hidden.device
        K = (int(k_max) if (token_keys_full is None and k_max is not None) else int(token_keys_full.shape[1]))
        cand = int(self.args.candidate_topk)
        if torch.is_tensor(kv_len):
            kv_lens = kv_len.reshape(-1).to(device=device, dtype=torch.long)
            if kv_lens.shape[0] != B:
                raise ValueError(f"HY4_INDEXER_KV_LENS: kv_len batch {kv_lens.shape[0]} != " f"hidden batch {B}")
            if kv_limit is not None:
                limit = int(kv_limit)
            elif kv_lens.is_cuda and torch.cuda.is_current_stream_capturing():
                limit = K
            else:
                limit = int(kv_lens.max())
        else:
            kv_lens = torch.full((B,), int(kv_len), dtype=torch.long, device=device)
            limit = int(kv_len)
        if allow_dense_shortcut and limit <= cand:
            return None
        if limit <= cand:
            if q_positions is not None:
                query_slots = q_positions.reshape(B, S).to(device=device, dtype=torch.long)
            elif S == 1:
                query_slots = (kv_lens - 1).unsqueeze(1)
            else:
                query_slots = kv_lens[:, None] - S + torch.arange(S, device=device, dtype=torch.long)
            j_cand = torch.arange(cand, device=device, dtype=torch.int32).view(1, 1, cand)
            q_slots_i32 = query_slots.to(torch.int32)
            dense_idx = torch.where(j_cand <= q_slots_i32.unsqueeze(-1), j_cand, torch.full_like(j_cand, -1),)
            topk_len = (q_slots_i32 + 1).clamp(min=1, max=cand)
            return dense_idx, topk_len, False
        n_groups = K // self.ratio
        complete_topk = min(self.group_topk - 1, n_groups)
        from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
        query_slots = None
        query_group_index = None
        if query_group_index_override is not None:
            query_group_index = query_group_index_override.reshape(B, S)
        elif q_positions is None and kv_lens.is_cuda:
            query_group_index = indexer_score_kernels.compute_indexer_query_lens_i32(
                kv_lens, S, ratio=self.ratio, step_index_cache=step_index_cache)
        if query_group_index is None:
            if q_positions is not None:
                query_slots = q_positions.reshape(B, S).to(device=device, dtype=torch.long)
            elif S == 1:
                query_slots = (kv_lens - 1).unsqueeze(1)
            else:
                query_slots = kv_lens[:, None] - S + torch.arange(S, device=device, dtype=torch.long)
            query_group_index = query_slots // self.ratio
        self._refresh_pool_weight_state()
        _ = write_starts
        group_position_ids, group_cos_sin = self._resolve_group_cos_sin(indexer_position_ids, n_groups, rope_cache,
            sequential_group_positions=sequential_group_positions,)
        if group_cos_sin is None:
            B_pos = int(group_position_ids.shape[1])
            if sequential_group_positions and B_pos > 1:
                c1, s1 = self.rope.cos_sin(group_position_ids[:, :1, :], "indexed_attention", allow_broadcast=True,)
                group_cos_sin = (c1.expand(B_pos, n_groups, -1), s1.expand(B_pos, n_groups, -1),)
            else:
                group_cos_sin = self.rope.cos_sin(group_position_ids, "indexed_attention", allow_broadcast=True)
        g_cos, g_sin = group_cos_sin
        group_keys, keys_roped = self._pool_groups_maybe_rope(token_keys_full, paged_pool=indexer_pool, B=B, k_max=K,
            g_cos=g_cos, g_sin=g_sin,)
        k_in = complete_topk + 1
        if (keys_roped and hidden.is_cuda and not torch.is_grad_enabled() and n_groups > 0):
            q_src = pre_q if pre_q is not None else F.linear(q_resid, self.query_w)
            query = q_src.view(B, S, self.heads, self.head_dim)
            if cos_sin is not None:
                q_cos, q_sin = cos_sin
            else:
                q_cos, q_sin = self.rope.cos_sin(position_ids, "indexed_attention")
            hw_raw = pre_hw if pre_hw is not None else F.linear(hidden, self.head_w)
            head_scale = self.heads**-0.5 * self.head_dim**-0.5
            capturing = bool(query.is_cuda and torch.cuda.is_current_stream_capturing())
            max_elems = _INDEXER_LOGITS_MAX_ELEMS
            if (not capturing and B > 1 and S * n_groups <= max_elems and B * S * n_groups > max_elems):
                max_cb = max(1, max_elems // max(S * n_groups, 1))
                n_b_chunks = (B + max_cb - 1) // max_cb
                chunk_b = (B + n_b_chunks - 1) // n_b_chunks
                chunk_s = S
            elif not capturing and S > 1 and B * S * n_groups > max_elems:
                chunk_b = 1
                raw_cs = max(1, max_elems // max(n_groups, 1))
                if raw_cs >= 8:
                    raw_cs = (raw_cs // 8) * 8
                n_s_chunks = (S + raw_cs - 1) // raw_cs
                chunk_s = max(1, min(raw_cs, (S + n_s_chunks - 1) // n_s_chunks))
                if chunk_s >= 8 and chunk_s < S:
                    chunk_s = max(8, (chunk_s // 8) * 8)
            else:
                chunk_b = B
                chunk_s = S
            can_fused_tail = (k_in in _FAST_TOPK_SUPPORTED and n_groups >= k_in and self.ratio == 4
                and cand == k_in * self.ratio and (cand % 64) == 0 and cand >= 128)
            if can_fused_tail:
                use_phys = (kv_phys_meta is not None and kv_phys_meta[0].is_cuda and kv_phys_meta[1] >= self.ratio
                    and (kv_phys_meta[1] % self.ratio) == 0 and kv_phys_meta[2] >= kv_phys_meta[1]
                    and kv_phys_meta[3] >= 1)
                kv_tbl = kv_phys_meta[0] if use_phys else None
                kv_seq = int(kv_phys_meta[1]) if use_phys else 0
                kv_stride_slots = int(kv_phys_meta[2]) if use_phys else 0
                kv_n_blocks = int(kv_phys_meta[3]) if use_phys else 0
                is_fp8_kv_topk = bool(self.args.fp8_kv_cache and not self.args.nvfp4_kv_cache)
                out_width = (flash_mla_decode.choose_sparse_padded_topk(B * S, cand, is_fp8_kv=is_fp8_kv_topk,)
                    if (allow_pad_split_kv and use_phys) else cand)
                out_idx = torch.empty((B, S, out_width), dtype=torch.int32, device=device)
                out_len = torch.empty((B, S), dtype=torch.int32, device=device)
                fused_ok = True
                for b0 in range(0, B, chunk_b):
                    b1 = min(B, b0 + chunk_b)
                    c_b = b1 - b0
                    gk_b = group_keys[b0:b1] if c_b < B else group_keys
                    kv_tbl_b = (kv_tbl[b0:b1] if (kv_tbl is not None and c_b < B) else kv_tbl)
                    kv_lens_b = kv_lens[b0:b1] if c_b < B else kv_lens
                    for s0 in range(0, S, chunk_s):
                        s1 = min(S, s0 + chunk_s)
                        c_len = s1 - s0
                        q_c = query[b0:b1, s0:s1]
                        hw_c = hw_raw[b0:b1, s0:s1]
                        qgi_c = query_group_index[b0:b1, s0:s1]
                        if q_cos.shape[0] > 1:
                            qc_c = q_cos[b0:b1, s0:s1]
                            qs_c = q_sin[b0:b1, s0:s1]
                        else:
                            qc_c = q_cos[:, s0:s1]
                            qs_c = q_sin[:, s0:s1]
                        bf16_logits = self._score_mqa_chunk(q_c, hw_c, qgi_c, qc_c, qs_c, head_scale, gk_b=gk_b,
                            indexer_score_kernels=indexer_score_kernels, skip_oob_fill=True,)
                        if bf16_logits is None:
                            fused_ok = False
                            break
                        topk_ids = _fast_topk_raw(bf16_logits, k_in, n_groups, row_lens=qgi_c,
                            lens_cache=step_index_cache,)
                        if topk_ids is None:
                            fused_ok = False
                            break
                        if c_b == 1:
                            dst_idx = out_idx[b0, s0:s1]
                            dst_len = out_len[b0, s0:s1]
                        elif c_len == S:
                            dst_idx = out_idx[b0:b1].view(c_b * c_len, out_width)
                            dst_len = out_len[b0:b1].view(c_b * c_len)
                        else:
                            dst_idx = None
                            dst_len = None
                        qp_c = (q_positions[b0:b1, s0:s1] if q_positions is not None else None)
                        lens_c = (kv_lens_b - (S - s1) if (qp_c is None and c_len < S) else kv_lens_b)
                        pe_res = indexer_score_kernels.prune_expand_group_recall_to_topk(bf16_logits, topk_ids,
                            lens_c, c_b, c_len, K, self.ratio, cand, table=kv_tbl_b, seq=kv_seq,
                            stride_slots=kv_stride_slots, n_blocks=kv_n_blocks, q_positions=qp_c, out_idx=dst_idx,
                            out_len=dst_len, out_width=out_width,)
                        if pe_res is None:
                            fused_ok = False
                            break
                        if dst_idx is None:
                            out_idx[b0:b1, s0:s1] = pe_res[0].view(c_b, c_len, out_width)
                            out_len[b0:b1, s0:s1] = pe_res[1].view(c_b, c_len)
                        del bf16_logits, topk_ids
                    if not fused_ok:
                        break
                if fused_ok:
                    if use_phys:
                        return out_idx.view(B * S, 1, out_width), out_len.view(B * S), True
                    return out_idx, out_len, False
            elif chunk_b >= B and chunk_s >= S:
                bf16_logits = self._score_mqa_chunk(query, hw_raw, query_group_index, q_cos, q_sin, head_scale,
                    gk_b=group_keys, indexer_score_kernels=indexer_score_kernels, skip_oob_fill=False,)
                if bf16_logits is not None:
                    recalled = _select_recall_set(bf16_logits.view(B, S, n_groups), complete_topk)
                    recall = torch.cat([recalled, query_group_index.unsqueeze(-1)], dim=-1)
                    fused_exp = indexer_score_kernels.expand_group_recall_to_token_topk(
                        recall, kv_lens, K, self.ratio, cand, q_positions=q_positions)
                    if fused_exp is not None:
                        return fused_exp[0], fused_exp[1], False
                    if query_slots is None:
                        query_slots = ((kv_lens - 1).unsqueeze(1) if S == 1 else kv_lens[:, None] - S
                            + torch.arange(S, device=device, dtype=torch.long))
                    return self._expand_recall_eager(recall, query_slots, query_group_index.long(), B, S, K, cand,
                        device,)
        recall = self.group_recall(hidden, q_resid, group_keys, group_position_ids, position_ids, query_group_index,
            cos_sin=cos_sin, group_cos_sin=group_cos_sin, keys_pre_roped=keys_roped, pre_q=pre_q, pre_hw=pre_hw,
            lens_cache=step_index_cache,)
        fused_exp = indexer_score_kernels.expand_group_recall_to_token_topk(
            recall, kv_lens, K, self.ratio, cand, q_positions=q_positions)
        if fused_exp is not None:
            return fused_exp[0], fused_exp[1], False
        if query_slots is None:
            query_slots = ((kv_lens - 1).unsqueeze(1) if S == 1 else kv_lens[:, None] - S
                + torch.arange(S, device=device, dtype=torch.long))
        return self._expand_recall_eager(recall, query_slots, query_group_index.long(), B, S, K, cand, device)
    def _expand_recall_eager(self, recall: torch.Tensor, query_slots: torch.Tensor, query_group_index: torch.Tensor,
        B: int, S: int, K: int, cand: int, device: torch.device,):
        j_cand = torch.arange(cand, device=device, dtype=torch.int32).view(1, 1, cand)
        q_slots_i32 = query_slots.to(torch.int32)
        dense_idx = torch.where(j_cand <= q_slots_i32.unsqueeze(-1), j_cand, torch.full_like(j_cand, -1),)
        complete_topk = int(recall.shape[-1]) - 1
        offsets = torch.arange(self.ratio, device=device, dtype=torch.long)
        recalled = (recall.unsqueeze(-1) * self.ratio + offsets).flatten(-2)
        valid_group = (recall >= 0) & (recall < query_group_index.unsqueeze(-1))
        valid_group[..., -1] = True
        valid = (valid_group.unsqueeze(-1).expand(-1, -1, -1, self.ratio).reshape(B, S, -1))
        valid = valid & (recalled <= query_slots.unsqueeze(-1)) & (recalled < K)
        sparse_idx = torch.where(valid, recalled.to(torch.int32), torch.full_like(recalled, -1, dtype=torch.int32),)
        out_w = int(sparse_idx.shape[-1])
        if out_w < cand:
            sparse_idx = F.pad(sparse_idx, (0, cand - out_w), value=-1)
        short_q = query_slots < cand
        indices = torch.where(short_q.unsqueeze(-1), dense_idx, sparse_idx)
        own_in_group = (query_slots - query_group_index * self.ratio + 1).to(torch.int32)
        sparse_len = (complete_topk * self.ratio + own_in_group).clamp(min=1, max=cand)
        dense_len = (q_slots_i32 + 1).clamp(min=1, max=cand)
        topk_len = torch.where(short_q, dense_len, sparse_len)
        return indices, topk_len, False
def _eager_select_token_topk(logits: torch.Tensor, row_lens: torch.Tensor, topk: int) -> torch.Tensor:
    'Select per-row top-k token indices [B, S, topk] int32 with -1 tail.'
    B, S, K = logits.shape
    device = logits.device
    k_eff = min(topk, K)
    out = torch.full((B, S, topk), -1, dtype=torch.int32, device=device)
    if k_eff == 0:
        return out
    idx = logits.topk(k_eff, dim=-1).indices.to(torch.int32)
    j = torch.arange(k_eff, device=device, dtype=torch.int32).view(1, 1, k_eff)
    lens_i32 = row_lens.to(torch.int32).unsqueeze(-1)
    short_mask = lens_i32 <= topk
    short_idx = torch.where(j < lens_i32, j, torch.full_like(j, -1))
    out[..., :k_eff] = torch.where(short_mask, short_idx, idx)
    return out
def _fp8_token_topk(query: torch.Tensor, keys: torch.Tensor, head_weights: torch.Tensor, row_lens: torch.Tensor,
    topk: int, B: int, S: int, K: int,) -> Optional[torch.Tensor]:
    'Fast CUDA path for token-level DSA: per-128-row FP8 quant ->'
    if not (query.is_cuda and keys.is_cuda):
        return None
    if query.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16:
        return None
    if query.shape[-1] != 128 or keys.shape[-1] != 128:
        return None
    if torch.is_grad_enabled():
        return None
    try:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (sgl_per_token_group_quant_fp8,)
        from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (legacy_fp8_mqa_logits,)
    except ImportError:
        return None
    query = query.contiguous()
    keys = keys.contiguous()
    H = int(query.shape[2])
    M = B * S
    device = query.device
    q_fp8, q_scales = sgl_per_token_group_quant_fp8(query.reshape(-1, 128), group_size=128, eps=1e-4)
    k_fp8, k_scales = sgl_per_token_group_quant_fp8(keys.reshape(-1, 128), group_size=128, eps=1e-4)
    weights = head_weights.reshape(M, H) * q_scales.reshape(M, H)
    b_ar = torch.arange(B, device=device, dtype=torch.int32)
    ks = (b_ar * K).repeat_interleave(S).contiguous()
    lens_i32 = row_lens.reshape(M).to(device=device, dtype=torch.int32).contiguous()
    ke = ks + lens_i32
    logits = legacy_fp8_mqa_logits(q_fp8.reshape(M, H, 128), (k_fp8, k_scales.reshape(-1)), weights, ks, ke,
        clean_logits=True,)
    if topk in _FAST_TOPK_SUPPORTED:
        try:
            from rtp_llm.ops.compute_ops import rtp_llm_ops
            out = torch.empty((M, topk), dtype=torch.int32, device=device)
            if topk == 2048:
                rtp_llm_ops.fast_topk_v2(logits, out, lens_i32, ks)
            else:
                rtp_llm_ops.fast_topk_v2_variable(logits, out, lens_i32, ks, topk)
            return out.view(B, S, topk)
        except (ImportError, AttributeError):
            pass
    if B == 1:
        logits_per_req = logits.view(1, S, K)
    else:
        logits_per_req = (logits.view(B, S, B, K).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous())
    return _eager_select_token_topk(logits_per_req, row_lens, topk)
def _bf16_token_topk(query: torch.Tensor, keys: Optional[torch.Tensor], head_weights: torch.Tensor,
    row_lens: torch.Tensor, topk: int, B: int, S: int, K: int, *, indexer_pool=None, head_scale: float = 1.0,
    ) -> Optional[torch.Tensor]:
    'Wave C fast CUDA path for token-level DSA: O(B * S * K) direct-paged or'
    from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
    capturing = bool(query.is_cuda and torch.cuda.is_current_stream_capturing())
    max_elems = _INDEXER_LOGITS_MAX_ELEMS
    if not capturing and S > 1 and K > 0 and B * S * K > max_elems:
        chunk_s = max(1, max_elems // max(B * K, 1))
        if chunk_s >= 8:
            chunk_s = (chunk_s // 8) * 8
        if chunk_s < S:
            parts = []
            for s0 in range(0, S, chunk_s):
                s1 = min(S, s0 + chunk_s)
                part = _bf16_token_topk(query[:, s0:s1], keys, head_weights[:, s0:s1], row_lens[:, s0:s1], topk, B,
                    s1 - s0, K, indexer_pool=indexer_pool, head_scale=head_scale,)
                if part is None:
                    return None
                parts.append(part)
            return torch.cat(parts, dim=1)
    if indexer_pool is not None:
        logits = indexer_score_kernels.paged_bf16_mqa_logits(query, indexer_pool.flat, indexer_pool.table,
            head_weights, row_lens, K, indexer_pool.seq, indexer_pool.row, indexer_pool.n_blocks,
            head_scale=head_scale,)
    elif keys is not None:
        logits = indexer_score_kernels.batched_bf16_mqa_logits(
            query, keys, head_weights, row_lens, head_scale=head_scale)
    else:
        return None
    if logits is None:
        return None
    if topk in _FAST_TOPK_SUPPORTED and K >= topk:
        out = _fast_topk_raw(logits, topk, K, row_lens=row_lens)
        if out is not None:
            return out.view(B, S, topk)
    return _eager_select_token_topk(logits.view(B, S, K), row_lens, topk)
class Hy4TokenIndexer:
    'Token-level DSA Lightning indexer (Hy4-FP8: 32 heads, dim 128, topk 2048).'
    is_token_indexer = True
    query_w: Optional[torch.Tensor] = None
    token_key_w: Optional[torch.Tensor] = None
    def __init__(self, args, lw: Dict, rope: Hy4Rope):
        self.args = args
        self.heads = int(args.indexer_heads)
        self.head_dim = int(args.indexer_head_dim)
        self.topk = int(args.index_topk)
        self.rope_dim = int(args.qk_rope)
        self.k_norm_eps = 1e-6
        self.rope = rope
        self.wq_b = lw[W.hy4_indexer_wq]
        self.wk = lw[W.hy4_indexer_wk]
        self.k_norm_w = lw[W.hy4_indexer_key_norm]
        self.k_norm_b = lw[W.hy4_indexer_key_norm_b]
        self.head_w = lw[W.hy4_indexer_head_w]
    def can_score_paged(self, hidden: torch.Tensor) -> bool:
        """Whether direct-paged BF16 MQA scoring can bypass paged_read."""
        return (hidden.is_cuda and hidden.dtype == torch.bfloat16 and not torch.is_grad_enabled()
            and self.head_dim == 128 and self.rope_dim == 64)
    def _partial_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, inplace: bool = False,
        ) -> torch.Tensor:
        """Rotate trailing ``rope_dim`` channels of ``x [..., heads, D>=rope]``."""
        return _partial_rope(x, cos, sin, self.rope_dim, inplace=inplace)
    def token_keys(self, hidden: torch.Tensor, position_ids: torch.Tensor, *, cos_sin=None,
        pre_k: Optional[torch.Tensor] = None,) -> torch.Tensor:
        """``hidden [B, S, C]`` -> LayerNorm + trailing-64 M-RoPE keys ``[B, S, D_idx]``."""
        k = pre_k if pre_k is not None else F.linear(hidden, self.wk)
        if cos_sin is not None:
            cos, sin = cos_sin
        else:
            cos, sin = self.rope.cos_sin(position_ids, "indexed_attention")
        from rtp_llm.models_py.modules.hy4flash import fused_kv_write
        fused = fused_kv_write.fused_layernorm_partial_rope(k, self.k_norm_w, self.k_norm_b, cos, sin,
            rope_dim=self.rope_dim, eps=self.k_norm_eps,)
        if fused is not None:
            return fused
        k = F.layer_norm(k.float(), (self.head_dim,), self.k_norm_w.float(), self.k_norm_b.float(), self.k_norm_eps,
            ).to(hidden.dtype)
        return self._partial_rope(k.unsqueeze(2), cos, sin).squeeze(2)
    def write_token_keys_paged(self, hidden: torch.Tensor, position_ids: torch.Tensor, paged_pool,
        starts: torch.Tensor, *, cos_sin=None, validate: bool = True, pre_k: Optional[torch.Tensor] = None,) -> None:
        'Fused ``wk -> LayerNorm + trailing-64 M-RoPE -> direct paged scatter``'
        k = pre_k if pre_k is not None else F.linear(hidden, self.wk)
        if cos_sin is not None:
            cos, sin = cos_sin
        else:
            cos, sin = self.rope.cos_sin(position_ids, "indexed_attention")
        from rtp_llm.models_py.modules.hy4flash import fused_kv_write
        flags = paged_pool._flags() if validate else None
        hit = fused_kv_write.fused_layernorm_partial_rope(k, self.k_norm_w, self.k_norm_b, cos, sin,
            rope_dim=self.rope_dim, eps=self.k_norm_eps, pool_flat=paged_pool.flat, starts=starts,
            table=paged_pool.table, flags=flags, seq=paged_pool.seq, row_stride=paged_pool.row,
            n_blocks=paged_pool.n_blocks, validate=validate,)
        if hit is not None:
            if validate and flags is not None and bool(flags.any()):
                raise RuntimeError(f"HY4_PAGED_BLOCK_ID: tag={paged_pool.tag} layer "
                    f"{paged_pool.layer_id}: invalid block id in fused "
                    f"token_keys write (pool [0, {paged_pool.n_blocks}))")
            return
        k_norm = F.layer_norm(k.float(), (self.head_dim,), self.k_norm_w.float(), self.k_norm_b.float(),
            self.k_norm_eps,).to(hidden.dtype)
        k_roped = self._partial_rope(k_norm.unsqueeze(2), cos, sin).squeeze(2)
        paged_pool.write_pair(starts, k_roped, None, validate=validate)
    def topk_indices(self, hidden: torch.Tensor, q_resid: torch.Tensor, keys_full: Optional[torch.Tensor],
        position_ids: torch.Tensor, kv_len, kv_limit: Optional[int] = None, *, allow_dense_shortcut: bool = False,
        use_fp8_kernel: bool = True, cos_sin=None, indexer_pool=None, k_max: Optional[int] = None,
        pre_q: Optional[torch.Tensor] = None, pre_hw: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None, step_index_cache: Optional[Dict] = None,
        ) -> Optional[torch.Tensor]:
        'Select per-query top-k local key indices ``[B, S, topk]`` int32.'
        B, S, _ = hidden.shape
        device = hidden.device
        K = (int(k_max) if (keys_full is None and k_max is not None) else int(keys_full.shape[1]))
        if torch.is_tensor(kv_len):
            kv_lens = kv_len.reshape(-1).to(device=device, dtype=torch.long)
            if kv_lens.shape[0] != B:
                raise ValueError(f"HY4_INDEXER_KV_LENS: kv_len batch {kv_lens.shape[0]} != " f"hidden batch {B}")
            if kv_limit is not None:
                limit = int(kv_limit)
            elif kv_lens.is_cuda and torch.cuda.is_current_stream_capturing():
                limit = K
            else:
                limit = int(kv_lens.max())
        else:
            kv_lens = torch.full((B,), int(kv_len), dtype=torch.long, device=device)
            limit = int(kv_len)
        if allow_dense_shortcut and limit <= self.topk:
            return None
        row_lens = None
        if limit > self.topk and q_positions is None and kv_lens.is_cuda:
            from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels
            row_lens = indexer_score_kernels.compute_indexer_query_lens_i32(kv_lens, S, ratio=0, k_max=K,
                step_index_cache=step_index_cache,)
        if row_lens is None:
            q_pos = (q_positions.reshape(B, S).to(device=device, dtype=torch.long) if q_positions is not None
                else kv_lens[:, None] - S + torch.arange(S, device=device, dtype=torch.long))
            row_lens = (q_pos + 1).clamp(min=0, max=K)
        if limit <= self.topk:
            j = torch.arange(self.topk, device=device, dtype=torch.int32).view(1, 1, self.topk)
            lens_i32 = row_lens.to(torch.int32).unsqueeze(-1)
            return torch.where(j < lens_i32, j, torch.full_like(j, -1))
        q_src = pre_q if pre_q is not None else F.linear(q_resid, self.wq_b)
        query = q_src.view(B, S, self.heads, self.head_dim)
        if cos_sin is not None:
            cos, sin = cos_sin
        else:
            cos, sin = self.rope.cos_sin(position_ids, "indexed_attention")
        query = self._partial_rope(query, cos, sin, inplace=True)
        hw_raw = pre_hw if pre_hw is not None else F.linear(hidden, self.head_w)
        head_scale = self.heads**-0.5 * self.head_dim**-0.5
        if use_fp8_kernel:
            fast = _bf16_token_topk(query, keys_full, hw_raw, row_lens, self.topk, B, S, K, indexer_pool=indexer_pool,
                head_scale=head_scale,)
            if fast is not None:
                return fast
            head_weights = hw_raw.float() * head_scale
            if keys_full is not None:
                fast = _fp8_token_topk(query, keys_full, head_weights, row_lens, self.topk, B, S, K)
                if fast is not None:
                    return fast
        else:
            head_weights = hw_raw.float() * head_scale
        if keys_full is None:
            raise RuntimeError("HY4_INDEXER_TOPK: direct-paged scoring declined without a "
                "contiguous keys_full fallback tensor")
        q_f = query.float()
        k_f = keys_full.float().unsqueeze(1)
        scores = F.relu(torch.matmul(q_f, k_f.transpose(-1, -2)))
        logits = torch.matmul(head_weights.unsqueeze(-2), scores).squeeze(-2)
        col = torch.arange(K, device=device, dtype=torch.long)
        logits = logits.masked_fill(col >= row_lens.unsqueeze(-1), float("-inf"))
        return _eager_select_token_topk(logits, row_lens, self.topk)
