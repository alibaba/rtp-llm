"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.block import (
    _ATTN_INIT_KEYS,
    _MOE_INIT_KEYS,
    _MOE_WEIGHT_NAMES,
)
from rtp_llm.models_py.modules.dsv4.block import Block as _BaseBlock
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.attention import (
    AttentionFP8,
    CommitOnlyAttentionFP8,
)
from rtp_llm.models_py.modules.dsv4.ppu.chunk_env import chunked_moe_enabled
from rtp_llm.models_py.modules.dsv4.ppu.hc.factory import build_hc_unit
from rtp_llm.models_py.modules.dsv4.ppu.tp_norm import tp_rms_norm
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    ChunkedFp8Fp4MoeLayer,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.weight_adapter import (
    adapt_split_moe_weights,
)
from rtp_llm.utils.model_weight import W


class _BaselinePpuMoeLayer(ChunkedFp8Fp4MoeLayer):
    forward_with_hc_pre = None
    forward_with_hc = None


def build_baseline_moe(*, tp_size=1, tp_rank=0, platform_provider=None, **kw):
    del tp_size, tp_rank
    opts = None if platform_provider is None else platform_provider.execution_options
    w, mi, ns = kw["layer_weights"], kw["moe_inter_dim"], kw["n_shared_experts"]
    adapt_split_moe_weights(w, mi, ns, _MOE_WEIGHT_NAMES)
    return _BaselinePpuMoeLayer(
        chunking_enabled=chunked_moe_enabled(opts),
        model_type="deepseek_v4",
        moe_w1_layout="gate_up",
        **kw,
    )


class Block(_BaseBlock):
    supports_ppu_prefill_fast: bool = True
    tp_size, tp_rank, dim = 1, 0, None

    def _hc_pre_norm(
        self,
        x,
        hc,
        norm,
        *,
        hc_pre_impl=None,
        ws_prefix=None,
        profiled=False,
        fast_norm=False,
        tp_size=None,
        tp_rank=None,
        dbg_tag=None,
    ):
        del ws_prefix, profiled, fast_norm, tp_size, tp_rank
        xp, post, comb = (
            hc_pre_impl(x) if hc_pre_impl is not None else hc.pre(x, dbg_tag=dbg_tag)
        )
        shp = xp.shape
        return norm(xp.reshape(-1, shp[-1])).view(shp), post, comb

    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        q_lora_rank: int,
        head_dim: int,
        rope_head_dim: int,
        o_lora_rank: int,
        o_groups: int,
        window_size: int,
        compress_ratio: int,
        compress_rope_theta: float,
        rope_theta: float,
        rope_factor: float,
        beta_fast: int,
        beta_slow: int,
        original_seq_len: int,
        max_batch_size: int,
        max_seq_len: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        moe_inter_dim: int,
        n_routed_experts: int,
        n_activated_experts: int,
        n_shared_experts: int,
        score_func: str,
        route_scale: float,
        swiglu_limit: float,
        n_hash_layers: int,
        vocab_size: int,
        hc_mult: int,
        hc_sinkhorn_iters: int,
        hc_eps: float,
        norm_eps: float = 1e-6,
        layer_weights: Optional[Dict[str, torch.Tensor]] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        world_size: Optional[int] = None,
        world_rank: Optional[int] = None,
        max_tokens_per_rank: int = 8192,
        is_decode_role: bool = False,
        moe_strategy: str = "auto",
        fp8_kv_cache: bool = False,
        platform_provider: object = None,
        commit_only: bool = False,
        n_physical_experts: Optional[int] = None,
    ):
        super(_BaseBlock, self).__init__()
        if platform_provider is None:
            raise ValueError("PPU block requires an instance-owned provider")
        loc, prov = locals(), platform_provider
        self.layer_id, self.tp_size = layer_id, int(tp_size)
        self.tp_rank, self.dim = int(tp_rank), int(dim)
        self.fp8_kv_cache, self._platform_provider = fp8_kv_cache, prov
        self._commit_only = bool(commit_only)
        acls = CommitOnlyAttentionFP8 if commit_only else AttentionFP8
        self.attn = prov.build_attention(acls, **{k: loc[k] for k in _ATTN_INIT_KEYS})
        if commit_only:
            self.ffn = self.attn_norm = self.ffn_norm = None
            self.attn_hc = self.ffn_hc = None
            return
        if layer_weights is None:
            raise ValueError("Block requires per-layer weights")
        mkw = {k: loc[k] for k in _MOE_INIT_KEYS}
        mkw.update(tp_size=tp_size, strategy=moe_strategy)
        mkw["record_function_scope"] = _profiler.moe_record_function_scope
        self.ffn = prov.build_moe(build_baseline_moe, tp_rank=tp_rank, **mkw)
        lw = layer_weights
        self.attn_norm = RMSNorm(lw[W.v4_attn_norm], norm_eps)
        self.ffn_norm = RMSNorm(lw[W.v4_ffn_norm], norm_eps)
        hkw = dict(dim=dim, hc_mult=hc_mult, hc_sinkhorn_iters=hc_sinkhorn_iters)
        hkw.update(norm_eps=norm_eps, hc_eps=hc_eps, layer_id=layer_id)
        hkw.update(tp_size=tp_size, tp_rank=tp_rank, platform_provider=prov)
        self.attn_hc, self.ffn_hc = (
            build_hc_unit(lw[f], lw[b], lw[s], **hkw, name=nm)
            for nm, f, b, s in (
                ("attn", W.v4_hc_attn_fn, W.v4_hc_attn_base, W.v4_hc_attn_scale),
                ("ffn", W.v4_hc_ffn_fn, W.v4_hc_ffn_base, W.v4_hc_ffn_scale),
            )
        )
        self._prefill_fast_hc_impls_cached = self._resolve_prefill_fast_hc_impls()

    def prefill_fast_callable(self):
        p = self.attn.prefill_fast_protocol
        return self._forward_prefill_fast_fp8 if p == "dsv4.fp8-attention.v1" else None

    def forward_decode(
        self,
        x,
        attn_metadata,
        input_ids,
        kv_cache=None,
        attn_fn=None,
        *,
        expert_load=None,
    ):
        del expert_load
        res, fa = x, self.attn.forward_decode_with_hc_pre
        tk, prep = dict(tp_size=self.tp_size, tp_rank=self.tp_rank), None
        if attn_fn is None and callable(fa):
            prep = fa(x, attn_metadata, self.attn_hc, self.attn_norm, kv_cache=kv_cache)
        if prep is not None:
            aout, post, comb = prep
        else:
            xp, post, comb = self._hc_pre_norm(x, self.attn_hc, self.attn_norm, **tk)
            if attn_fn is not None:
                aout = attn_fn(xp)
            else:
                aout = self.attn.forward_decode(xp, attn_metadata, kv_cache=kv_cache)
        x = self.attn_hc.post(aout, res, post, comb)
        res = x
        mask = None if attn_metadata is None else attn_metadata.active_token_mask
        fp = self.ffn.forward_with_hc_pre
        if callable(fp):
            fused = fp(x, input_ids, self.ffn_hc, self.ffn_norm, active_token_mask=mask)
            if fused is not None:
                return fused
        xp, post, comb = self._hc_pre_norm(x, self.ffn_hc, self.ffn_norm, **tk)
        fkw = {"active_token_mask": mask} if mask is not None else {}
        fh = self.ffn.forward_with_hc
        if callable(fh):
            fused = fh(xp, input_ids, self.ffn_hc, res, post, comb, **fkw)
            if fused is not None:
                return fused
        out = self.ffn(xp, input_ids, is_decode_forward=True, **fkw)
        return self.ffn_hc.post(out, res, post, comb)

    def _prefill_fast_hc_pre_norm(self, hc, pre_impl, norm, x: torch.Tensor):
        kw = dict(tp_size=self.tp_size, tp_rank=self.tp_rank)
        fused = hc.prefill_fast_pre_norm(x, norm, **kw)
        return (fused, True) if fused is not None else (pre_impl(x), False)

    def _fast_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        shard = self.dim is not None and x.shape[-1] != self.dim
        if self.tp_size > 1 and (shard or norm.weight.numel() != x.shape[-1]):
            kw = dict(tp_size=self.tp_size, tp_rank=self.tp_rank, global_dim=self.dim)
            return tp_rms_norm(norm, x, **kw)
        c = norm.__class__
        if c.__name__ == "RMSNorm" and c.__module__.endswith(".cuda.norm"):
            return norm(x, output=x)
        return norm(x)

    def _forward_prefill_fast_fp8(
        self,
        x,
        input_ids,
        positions,
        cu_seqlens,
        kv_cache=None,
        block_tables_by_type=None,
        *,
        expert_load=None,
    ) -> torch.Tensor:
        del cu_seqlens, expert_load
        if input_ids is None:
            raise RuntimeError("DSV4 prefill fast path requires input_ids")
        a_pre, f_pre, a_post, f_post = self._prefill_fast_hc_impls()
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
            PpuFp8Linear,
        )

        at, norm = self.attn, self.attn_norm
        akw = dict(kv_cache=kv_cache, block_tables_by_type=block_tables_by_type)
        q0, q1 = at.wq_a, at.wkv
        same_q = type(q0) is PpuFp8Linear and type(q1) is PpuFp8Linear
        qr = None
        if same_q:
            qm = q0.quantization
            if qm in ("auto", "v2_row") and q1.quantization == qm:
                kw = dict(tp_size=self.tp_size, tp_rank=self.tp_rank)
                qr = self.attn_hc.prefill_fast_pre_norm_quantized(x, norm, **kw)
        if qr is not None:
            xp, post, comb, sq = qr
            aout = at.forward_with_shared_input_quant(xp, positions, sq, **akw)
            del qr, sq
        else:
            (xp, post, comb), fused = self._prefill_fast_hc_pre_norm(
                self.attn_hc, a_pre, norm, x
            )
            w, eps = norm.weight.data, norm.variance_epsilon
            tp_ok = self.tp_size == 1 or w.numel() == xp.shape[-1]
            if fused:
                aout = at(xp, positions, **akw)
            elif tp_ok and at.can_fuse_prefill_attn_norm_input_quant(xp, w):
                xp, sq = at.prefill_fused_attn_norm_input_quant(xp, w, eps)
                aout = at.forward_with_shared_input_quant(xp, positions, sq, **akw)
            else:
                aout = at(self._fast_norm(norm, xp), positions, **akw)
        x = a_post(aout, x, post, comb)
        self._sync_after_first_cp_prefill_attention()
        fn = self.ffn_norm
        (xp, post, comb), fused = self._prefill_fast_hc_pre_norm(
            self.ffn_hc, f_pre, fn, x
        )
        if not fused:
            xp = self._fast_norm(fn, xp)
        return f_post(self.ffn(xp, input_ids), x, post, comb)

    def forward(
        self,
        x,
        input_ids,
        positions,
        cu_seqlens,
        kv_cache=None,
        block_tables_by_type=None,
        *,
        expert_load=None,
    ) -> torch.Tensor:
        del cu_seqlens, expert_load
        hkw = dict(tp_size=self.tp_size, tp_rank=self.tp_rank)
        xp, post, comb = self._hc_pre_norm(x, self.attn_hc, self.attn_norm, **hkw)
        aout = self.attn(
            xp, positions, kv_cache=kv_cache, block_tables_by_type=block_tables_by_type
        )
        x = self.attn_hc.post(aout, x, post, comb)
        self._sync_after_first_cp_prefill_attention()
        xp, post, comb = self._hc_pre_norm(x, self.ffn_hc, self.ffn_norm, **hkw)
        fids = (
            input_ids
            if input_ids is not None
            else x.new_zeros(x.size(0), dtype=torch.long)
        )
        return self.ffn_hc.post(self.ffn(xp, fids), x, post, comb)


class PpuBlock(Block):
    def _hc_pre_norm(
        self,
        x,
        hc,
        norm,
        *,
        hc_pre_impl=None,
        ws_prefix=None,
        profiled=False,
        fast_norm=False,
        tp_size=None,
        tp_rank=None,
        dbg_tag=None,
    ):
        del hc_pre_impl, ws_prefix, profiled, fast_norm
        ts = self.tp_size if tp_size is None else tp_size
        tr = self.tp_rank if tp_rank is None else tp_rank
        return hc.pre_norm(x, norm, tp_size=ts, tp_rank=tr, dbg_tag=dbg_tag)
