"""DeepSeek-V4 Transformer Block: mHC + Attention + MoE."""

import math
from contextlib import nullcontext
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.chunk_env import chunked_moe_enabled
from rtp_llm.models_py.modules.dsv4.cp import get_collective_group
from rtp_llm.models_py.modules.dsv4.fp8._fused_qnorm_quant_triton import (
    can_fuse_qnorm_fp8_ue8m0_quant,
    fused_rmsnorm_fp8_ue8m0_quant,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import (
    AttentionFP8,
    CommitOnlyAttentionFP8,
)
from rtp_llm.models_py.modules.dsv4.hc import (
    build_hc_unit,
    can_use_fused_mhc_pre_norm,
    fused_mhc_pre_norm,
    fused_mhc_pre_norm_quant,
)
from rtp_llm.models_py.modules.dsv4.hc import mega_mhc as _mega_mhc
from rtp_llm.models_py.modules.dsv4.hc._fused_mhc_pre_norm import _compute_num_split
from rtp_llm.models_py.modules.dsv4.hc.decode_transition import PendingDecodePost
from rtp_llm.models_py.modules.dsv4.hc.utils import (
    is_unpatched_method,
    is_unpatched_rmsnorm,
)
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    ChunkedFp8Fp4MoeLayer,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.weight_adapter import (
    adapt_split_moe_weights,
)
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext
from rtp_llm.utils.model_weight import W

_PrefillFastHCImpls = Tuple[Callable, Callable, Callable, Callable]
_MOE_WEIGHT_NAMES = {
    "routed_gate": W.v4_routed_w1_w,
    "routed_gate_scale": W.v4_routed_w1_s,
    "routed_up": W.v4_routed_w3_w,
    "routed_up_scale": W.v4_routed_w3_s,
    "routed_down": W.v4_routed_w2_w,
    "routed_down_scale": W.v4_routed_w2_s,
    "router": W.v4_router_w,
    "router_bias": W.v4_router_bias,
    "router_tid2eid": W.v4_router_tid2eid,
    "shared_gate_up": W.v4_shared_w13_w,
    "shared_gate_up_scale": W.v4_shared_w13_s,
    "shared_down": W.v4_shared_w2_w,
    "shared_down_scale": W.v4_shared_w2_s,
}
_ATTN_INIT_KEYS = (
    "layer_id dim n_heads q_lora_rank head_dim rope_head_dim o_lora_rank o_groups "
    "window_size compress_ratio compress_rope_theta rope_theta rope_factor beta_fast "
    "beta_slow original_seq_len max_batch_size max_seq_len index_n_heads index_head_dim "
    "index_topk norm_eps layer_weights tp_size tp_rank".split()
)
_MOE_INIT_KEYS = (
    "layer_id dim moe_inter_dim n_routed_experts n_activated_experts n_shared_experts "
    "score_func route_scale swiglu_limit n_hash_layers vocab_size layer_weights ep_size "
    "ep_rank world_size world_rank max_tokens_per_rank is_decode_role "
    "n_physical_experts".split()
)


def _apply_norm(norm: nn.Module, x: torch.Tensor, fast: bool = False) -> torch.Tensor:
    if fast and is_unpatched_rmsnorm(norm, check_module=True):
        return norm(x, output=x)
    if x.dim() > 2:
        b, q, d = x.shape
        return norm(x.reshape(b * q, d)).view(b, q, d)
    return norm(x)


def _alloc_hc_triad(ws, pfx, outer, hm, dim, ks=None, ps=None):
    kp, kpo, kc = ks or ("out_norm", "out_post_mix", "out_comb_mix")
    return {
        kp: ws.scratch(f"{pfx}_x_pre", ps or (*outer, dim), torch.bfloat16),
        kpo: ws.scratch(f"{pfx}_post", (*outer, hm, 1), torch.float32),
        kc: ws.scratch(f"{pfx}_comb", (*outer, hm, hm), torch.float32),
    }


class Block(nn.Module):
    _prefill_fast_hc_impls_cached = _prefill_ws = None
    _mega_csa_adapter = _mega_hca_adapter = None
    _cp_sync_after_attn_done, _cp_sync_after_attn_enabled = False, True
    _prefill_ws_allow_residual, _commit_only = True, False
    use_fused_hc_pre_norm: bool = True
    use_mega_mhc: bool = True
    use_fused_qkv_quant: bool = True
    supports_ppu_prefill_fast: bool = False
    _attn_hc_pre_norm_profile = "dsv4.hc.attn.pre_norm"
    _ffn_hc_pre_norm_profile = "dsv4.hc.ffn.pre_norm"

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
        commit_only: bool = False,
        n_physical_experts: Optional[int] = None,
    ):
        super().__init__()
        loc = locals()
        self.layer_id, self.fp8_kv_cache = layer_id, fp8_kv_cache
        self._commit_only = bool(commit_only)
        acls = CommitOnlyAttentionFP8 if commit_only else AttentionFP8
        self.attn = acls(**{k: loc[k] for k in _ATTN_INIT_KEYS})
        self._attn_hc_pre_norm_profile = f"dsv4.hc.L{layer_id:02d}.attn.pre_norm"
        self._ffn_hc_pre_norm_profile = f"dsv4.hc.L{layer_id:02d}.ffn.pre_norm"
        if commit_only:
            self.ffn = self.attn_norm = self.ffn_norm = None
            self.attn_hc = self.ffn_hc = None
            return
        if layer_weights is None:
            raise ValueError("Block requires per-layer weights")
        adapt_split_moe_weights(
            layer_weights, moe_inter_dim, n_shared_experts, _MOE_WEIGHT_NAMES
        )
        mkw = {k: loc[k] for k in _MOE_INIT_KEYS}
        mkw.update(strategy=moe_strategy, chunking_enabled=chunked_moe_enabled())
        mkw.update(model_type="deepseek_v4", moe_w1_layout="gate_up")
        mkw["record_function_scope"] = _profiler.moe_record_function_scope
        self.ffn = ChunkedFp8Fp4MoeLayer(**mkw)
        self.attn_norm = RMSNorm(layer_weights[W.v4_attn_norm], norm_eps)
        self.ffn_norm = RMSNorm(layer_weights[W.v4_ffn_norm], norm_eps)
        hkw = dict(dim=dim, hc_mult=hc_mult, hc_sinkhorn_iters=hc_sinkhorn_iters)
        hkw.update(norm_eps=norm_eps, hc_eps=hc_eps, layer_id=layer_id)
        lw = layer_weights
        ak = lw[W.v4_hc_attn_fn], lw[W.v4_hc_attn_base], lw[W.v4_hc_attn_scale]
        fk = lw[W.v4_hc_ffn_fn], lw[W.v4_hc_ffn_base], lw[W.v4_hc_ffn_scale]
        self.attn_hc = build_hc_unit(*ak, **hkw, name="attn")
        self.ffn_hc = build_hc_unit(*fk, **hkw, name="ffn")
        self._prefill_fast_hc_impls_cached = self._resolve_prefill_fast_hc_impls()

    def enable_mega_csa(self, runtime, layer_weights: Dict[str, torch.Tensor]) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import (
            MegaCSAAdapter,
        )
        from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_weights import (
            COMPRESS_RATIO,
        )

        if int(self.attn.compress_ratio) == COMPRESS_RATIO:
            self._mega_csa_adapter = MegaCSAAdapter(self, layer_weights, runtime)

    def enable_mega_hca(self, runtime, layer_weights: Dict[str, torch.Tensor]) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import (
            MegaHCAAdapter,
        )
        from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_weights import (
            HCA_COMPRESS_RATIO,
        )

        if int(self.attn.compress_ratio) == HCA_COMPRESS_RATIO:
            self._mega_hca_adapter = MegaHCAAdapter(self, layer_weights, runtime)

    def _is_fp8_attn(self) -> bool:
        if self._commit_only:
            return False
        proto = self.attn.prefill_fast_protocol
        if proto is not None:
            return proto in ("dsv4.fp8-attention.v1", "dsv4.ppu.fp8-attention.v1")
        return self.attn.prefill_fused_attn_norm_input_quant is not None

    def _sync_after_first_cp_prefill_attention(self) -> None:
        if self._cp_sync_after_attn_done or not self._cp_sync_after_attn_enabled:
            return
        if self.ffn is None or self.ffn.strategy_name not in (
            "mega_moe",
            "mega_moe_se",
        ):
            return
        cp_ctx = self.attn._cp_ctx
        if cp_ctx is None:
            return
        try:
            if int(cp_ctx.cp_size) <= 1:
                return
        except AttributeError:
            pass
        import torch.distributed as dist

        d_ok = dist.is_available() and dist.is_initialized()
        if not (d_ok and collective_torch._initialized):
            return
        # RTP-LLM repurposes Group.TP as the per-DP-replica CP group
        # (ConfigModules.h: PrefillCPConfig, dsv4/cp.py). Scoping the barrier
        # to Group.TP avoids deadlocking across Attn-DP replicas.
        cp_g = get_collective_group(collective_torch.Group.TP)
        if cp_g is None or dist.get_world_size(cp_g) <= 1:
            return
        torch.cuda.synchronize()
        try:
            dist.barrier(group=cp_g, device_ids=[torch.cuda.current_device()])
        except TypeError:
            dist.barrier(group=cp_g)
        self._cp_sync_after_attn_done = True

    def _resolve_prefill_fast_hc_impls(self) -> _PrefillFastHCImpls:
        ah, fh = self.attn_hc, self.ffn_hc
        return ah._pre_impl, fh._pre_impl, ah._post_impl, fh._post_impl

    def _prefill_fast_hc_impls(self) -> _PrefillFastHCImpls:
        if self._prefill_fast_hc_impls_cached is None:
            self._prefill_fast_hc_impls_cached = self._resolve_prefill_fast_hc_impls()
        return self._prefill_fast_hc_impls_cached

    def _active_prefill_workspace(self) -> Optional[PrefillWorkspace]:
        ws = self._prefill_ws
        return ws if type(ws) is PrefillWorkspace else None

    @staticmethod
    def _qkv_quant_ws_kwargs(ws: PrefillWorkspace, outer, toks: int, w: int):
        sc = ws.scratch_ue8m0_scale("attn_qkv_scale", toks, w, group_size=128)
        return {
            "out_q": ws.scratch("attn_qkv_q", (*outer, w), torch.float8_e4m3fn),
            "out_scale": sc,
        }

    @classmethod
    def _mhc_pre_out_kwargs(cls, ws, pfx: str, x: torch.Tensor, hcu, with_quant=False):
        if ws is None:
            return {}
        outer, dim, hm = tuple(x.shape[:-2]), int(hcu.dim), int(hcu.hc_mult)
        toks = math.prod(outer)
        if toks <= 0 or hm != 4 or dim <= 0:
            return {}
        ns = _compute_num_split(64, hm * dim, (toks + 63) // 64, x.device)
        kw = _alloc_hc_triad(ws, pfx, outer, hm, dim)
        kw["out_gemm_mul"] = ws.scratch("mhc_gemm_mul", (ns, toks, 24), torch.float32)
        kw["out_gemm_sqrsum"] = ws.scratch("mhc_gemm_sqrsum", (ns, toks), torch.float32)
        if with_quant:
            kw.update(cls._qkv_quant_ws_kwargs(ws, outer, toks, dim))
        return kw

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
    ):
        same = hc_pre_impl is None or hc_pre_impl == hc._pre_impl
        if same and can_use_fused_mhc_pre_norm(x, hc, norm):
            ws = self._active_prefill_workspace() if ws_prefix else None
            kw = self._mhc_pre_out_kwargs(ws, ws_prefix, x, hc) if ws else {}
            if not profiled:
                return fused_mhc_pre_norm(x, hc, norm, **kw)
            pn = (
                self._attn_hc_pre_norm_profile
                if hc is self.attn_hc
                else self._ffn_hc_pre_norm_profile
            )
            with _profiler.record_function_range(pn):
                return fused_mhc_pre_norm(x, hc, norm, **kw)
        xp, post, comb = (hc_pre_impl or hc.pre)(x)
        return _apply_norm(norm, xp, fast_norm), post, comb

    def _hc_pre_norm_profiled(self, x, hc, norm, *, ws_prefix=None):
        return self._hc_pre_norm(x, hc, norm, ws_prefix=ws_prefix, profiled=True)

    def prefill_fast_callable(self):
        return self._forward_prefill_fast_fp8 if self._is_fp8_attn() else None

    def _intra_post_pre_norm(self, aout, res, post, comb):
        ws, ex = self._active_prefill_workspace(), {}
        if ws is not None and res.dim() in (3, 4) and self.ffn_hc is not None:
            hm, dim = int(res.shape[-2]), int(res.shape[-1])
            if res.numel() // max(hm * dim, 1) > 0 and hm == int(self.ffn_hc.hc_mult):
                ks, ps = ("out_y", "out_post", "out_comb"), tuple(aout.shape)
                ex = _alloc_hc_triad(ws, "mhc_ffn", res.shape[:-2], hm, dim, ks, ps)
                if self._prefill_ws_allow_residual:
                    shp = tuple(res.shape)
                    r0 = ws.scratch("mhc_attn_post_res_0", shp, torch.bfloat16)
                    if r0.data_ptr() == res.data_ptr():
                        r0 = ws.scratch("mhc_attn_post_res_1", shp, torch.bfloat16)
                    ex["out_residual"] = r0
        kw = dict(previous=self.attn_hc, next_hc=self.ffn_hc, norm=self.ffn_norm)
        return _mega_mhc.try_fused_post_pre(aout, res, post, comb, **kw, **ex)

    def _finish_attn_post_ffn_pre(self, aout, res, post, comb):
        if (fused := self._intra_post_pre_norm(aout, res, post, comb)) is not None:
            return fused
        x = self.attn_hc.post(aout, res, post, comb)
        return x, *self._hc_pre_norm_profiled(x, self.ffn_hc, self.ffn_norm)

    def _can_fuse_mega_adapter_outputs(self, ma, device: torch.device) -> bool:
        acls = type(ma)
        if not bool(ma.supports_fused_outputs):
            return False
        if ma.forward_attention_sublayer_outputs is None:
            return False
        try:
            cls_forward = acls.forward_attention_sublayer
        except AttributeError:
            return False
        if not is_unpatched_method(ma, cls_forward, ma.forward_attention_sublayer):
            return False
        if not _mega_mhc.is_supported(self.attn_hc, self.ffn_hc, self.ffn_norm, device):
            return False
        from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import (
            MegaCSAAdapter,
            MegaHCAAdapter,
        )

    def forward_decode(
        self,
        x,
        attn_metadata,
        input_ids,
        kv_cache=None,
        attn_fn=None,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
        _prepared_attn=None,
        _defer_ffn_post=False,
    ):
        ma = (
            (self._mega_csa_adapter or self._mega_hca_adapter)
            if _prepared_attn is None
            else None
        )
        use_ma = (
            attn_fn is None
            and ma is not None
            and ma.supports_decode_shape(x, attn_metadata)
        )
        if use_ma and not self._can_fuse_mega_adapter_outputs(ma, x.device):
            res = ma.forward_attention_sublayer(
                self, x, attn_metadata, kv_cache=kv_cache
            )
            xp, post, comb = self._hc_pre_norm_profiled(res, self.ffn_hc, self.ffn_norm)
        else:
            if use_ma:
                aout, res, post, comb = ma.forward_attention_sublayer_outputs(
                    self, x, attn_metadata, kv_cache=kv_cache
                )
            else:
                res = x
                pa = _prepared_attn
                xp, post, comb = (
                    pa
                    if pa is not None
                    else self._hc_pre_norm_profiled(x, self.attn_hc, self.attn_norm)
                )
                aout = (
                    attn_fn(xp)
                    if attn_fn is not None
                    else self.attn.forward_decode(xp, attn_metadata, kv_cache=kv_cache)
                )
            res, xp, post, comb = self._finish_attn_post_ffn_pre(aout, res, post, comb)
        fout = self.ffn(xp, input_ids, is_decode_forward=True, expert_load=expert_load)
        if _defer_ffn_post:
            return PendingDecodePost(fout, res, post, comb, self.ffn_hc)
        return self.ffn_hc.post(fout, res, post, comb)

    def forward_prefill_fast(
        self,
        x,
        input_ids,
        positions,
        cu_seqlens,
        expert_load: Optional[ExpertLoadContext] = None,
        **akw,
    ):
        fn = self.prefill_fast_callable() or self.forward
        return fn(x, input_ids, positions, cu_seqlens, expert_load=expert_load, **akw)

    def _can_reuse_qkv_quant(self) -> bool:
        if not (self.use_fused_qkv_quant and self._is_fp8_attn()):
            return False
        if not self.attn._can_reuse_qkv_input_quant_ue8m0():
            return False
        at, A = self.attn, AttentionFP8
        return (
            is_unpatched_method(
                at,
                A.can_fuse_prefill_attn_norm_input_quant,
                at.can_fuse_prefill_attn_norm_input_quant,
            )
            and is_unpatched_method(
                at,
                A.prefill_fused_attn_norm_input_quant,
                at.prefill_fused_attn_norm_input_quant,
            )
            and is_unpatched_method(
                at,
                A.forward_with_shared_input_quant,
                at.forward_with_shared_input_quant,
            )
        )

    def _call_attn(self, xp, pos, sq, akw):
        if sq is not None:
            out = self.attn.forward_with_shared_input_quant(xp, pos, sq, **akw)
            del sq
            return out
        return self.attn(xp, pos, **akw)

    def _forward_attn_fp8_post_hc(
        self, xp, pos, can_reuse: bool, akw: dict, use_fast_norm: bool
    ):
        sq, ws, norm, at = (
            None,
            self._active_prefill_workspace(),
            self.attn_norm,
            self.attn,
        )
        cf = at.can_fuse_prefill_attn_norm_input_quant
        if can_reuse and is_unpatched_rmsnorm(norm, check_module=True):
            w = norm.weight.data
            if can_fuse_qnorm_fp8_ue8m0_quant(xp, w) and cf(xp, w):
                ex = {}
                if ws is not None and xp.dim() == 2 and xp.shape[0] > 0:
                    m, d = int(xp.shape[0]), int(xp.shape[1])
                    ex = self._qkv_quant_ws_kwargs(ws, (m,), m, d)
                tag = "dsv4.fp8.attn.qkv.fused_attn_norm_input_quant"
                fkw = dict(eps=norm.variance_epsilon, emit_norm=True, out_norm=xp, **ex)
                with _profiler.record_function_range(tag):
                    xp, sq = fused_rmsnorm_fp8_ue8m0_quant(xp, w, **fkw)
        if (
            sq is None
            and can_reuse
            and is_unpatched_method(norm, type(norm).forward, norm.forward)
        ):
            wd = norm.weight.data if norm.weight is not None else None
            if wd is not None and cf(xp, wd):
                xp, sq = at.prefill_fused_attn_norm_input_quant(
                    xp, wd, norm.variance_epsilon
                )
        if sq is None:
            xp = _apply_norm(norm, xp, use_fast_norm)
        return self._call_attn(xp, pos, sq, akw)

    def _finish_prefill_tail(
        self,
        aout,
        res,
        post,
        comb,
        x,
        ids,
        a_post,
        f_pre,
        f_post,
        fast,
        expert_load: Optional[ExpertLoadContext] = None,
    ):
        same = a_post == self.attn_hc._post_impl and f_pre == self.ffn_hc._pre_impl
        fused = (
            self._intra_post_pre_norm(aout, res, post, comb)
            if (not fast or same)
            else None
        )
        if fused is not None:
            res, xp, post, comb = fused
            self._sync_after_first_cp_prefill_attention()
        else:
            res = a_post(aout, res, post, comb)
            self._sync_after_first_cp_prefill_attention()
            nkw = dict(
                hc_pre_impl=f_pre,
                ws_prefix="mhc_ffn",
                profiled=not fast,
                fast_norm=fast,
            )
            xp, post, comb = self._hc_pre_norm(res, self.ffn_hc, self.ffn_norm, **nkw)
        fids = (
            ids
            if ids is not None
            else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        )
        return f_post(self.ffn(xp, fids, expert_load=expert_load), res, post, comb)

    def _forward_fp8_prefill(
        self,
        x,
        ids,
        pos,
        cu,
        *,
        fast: bool,
        expert_load: Optional[ExpertLoadContext] = None,
        **akw,
    ):
        del cu
        if fast:
            if ids is None:
                raise RuntimeError("DSV4 prefill fast path requires input_ids")
            a_pre, f_pre, a_post, f_post = self._prefill_fast_hc_impls()
        else:
            a_pre, f_pre = self.attn_hc.pre, None
            a_post, f_post = self.attn_hc.post, self.ffn_hc.post
        ws, can_reuse = self._active_prefill_workspace(), self._can_reuse_qkv_quant()
        unpatched = self.use_fused_hc_pre_norm and is_unpatched_method(
            self, Block._hc_pre_norm_profiled, self._hc_pre_norm_profiled
        )
        hc_ok = (a_pre == self.attn_hc._pre_impl) if fast else unpatched
        if hc_ok and can_use_fused_mhc_pre_norm(
            x, self.attn_hc, self.attn_norm, quant_ue8m0=can_reuse
        ):
            kw = self._mhc_pre_out_kwargs(
                ws, "mhc_attn", x, self.attn_hc, with_quant=can_reuse
            )
            ctx = (
                nullcontext()
                if fast
                else _profiler.record_function_range(self._attn_hc_pre_norm_profile)
            )
            with ctx:
                if can_reuse:
                    xp, post, comb, sq = fused_mhc_pre_norm_quant(
                        x, self.attn_hc, self.attn_norm, **kw
                    )
                else:
                    sq = None
                    xp, post, comb = fused_mhc_pre_norm(
                        x, self.attn_hc, self.attn_norm, **kw
                    )
            aout = self._call_attn(xp, pos, sq, akw)
        else:
            xp, post, comb = a_pre(x)
            aout = self._forward_attn_fp8_post_hc(
                xp, pos, can_reuse and hc_ok, akw, fast
            )
        return self._finish_prefill_tail(
            aout,
            x,
            post,
            comb,
            x,
            ids,
            a_post,
            f_pre,
            f_post,
            fast,
            expert_load=expert_load,
        )

    def _forward_prefill_fast_fp8(
        self,
        x,
        ids,
        pos,
        cu,
        expert_load: Optional[ExpertLoadContext] = None,
        **akw,
    ):
        return self._forward_fp8_prefill(
            x, ids, pos, cu, fast=True, expert_load=expert_load, **akw
        )

    def _forward_padded_attn(self, xp, pos, cu, **akw):
        cu_l = cu.to(torch.long)
        bsz, sls = int(cu_l.numel() - 1), cu_l[1:] - cu_l[:-1]
        T, D = int(xp.size(0)), int(xp.size(-1))
        max_S = int(sls.max().item()) if bsz > 0 and sls.device.type == "cpu" else T
        cpu_eq = (
            bsz > 1
            and T == bsz * max_S
            and sls.device.type == "cpu"
            and bool((sls == max_S).all().item())
        )
        dense = bsz == 1 or cpu_eq
        if dense:
            x_pad, bi, si = xp.view(bsz, max_S, D), None, None
        else:
            ti = torch.arange(T, device=xp.device, dtype=torch.long)
            bi = torch.searchsorted(cu_l[1:].contiguous(), ti, right=True)
            si = ti - cu_l[:-1][bi]
            x_pad = torch.zeros(bsz, max_S, D, dtype=xp.dtype, device=xp.device)
            x_pad[bi, si] = xp
        out_pad = self.attn(
            x_pad, pos[cu_l[:-1]].to(torch.long), sequence_lengths=sls, **akw
        )
        return out_pad.reshape(T, D) if dense else out_pad[bi, si]

    def forward(
        self,
        x,
        input_ids,
        positions,
        cu_seqlens,
        expert_load: Optional[ExpertLoadContext] = None,
        **akw,
    ):
        if self._is_fp8_attn():
            return self._forward_fp8_prefill(
                x,
                input_ids,
                positions,
                cu_seqlens,
                fast=False,
                expert_load=expert_load,
                **akw,
            )
        xp, post, comb = self._hc_pre_norm_profiled(x, self.attn_hc, self.attn_norm)
        aout = self._forward_padded_attn(xp, positions, cu_seqlens, **akw)
        ap, fp = self.attn_hc.post, self.ffn_hc.post
        return self._finish_prefill_tail(
            aout,
            x,
            post,
            comb,
            x,
            input_ids,
            ap,
            None,
            fp,
            False,
            expert_load=expert_load,
        )
