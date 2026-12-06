"""Hy4-flash decoder block: engram → iHC attention sublayer → iHC MLP
sublayer (reference HYV4FlashDecoderLayer, modular:854-905)."""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash import hc_pre_kernel
from rtp_llm.models_py.modules.hy4flash.attention import (
    Hy4GatedMla,
    OracleKVCache,
    _dequant_fp8_or_keep,
    _linear_fp8_or_bf16,
    _linear_fp8_prequant,
    _prepare_fp8_linear,
    attn_fp8_usable,
)
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection
from rtp_llm.models_py.modules.hy4flash.moe import (
    Hy4LatentMoe,
    online_quantize_fp8_linear,
)
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul
from rtp_llm.utils.model_weight import W

_CACHED_SGL_GROUP_QUANT_FP8: Optional[Any] = None


def _get_sgl_group_quant_fp8():
    global _CACHED_SGL_GROUP_QUANT_FP8
    fn = _CACHED_SGL_GROUP_QUANT_FP8
    if fn is None:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            sgl_per_token_group_quant_fp8,
        )

        _CACHED_SGL_GROUP_QUANT_FP8 = sgl_per_token_group_quant_fp8
        fn = sgl_per_token_group_quant_fp8
    return fn


class Hy4DenseMlp:
    """Layer-0 dense MLP (gate/up/down + optional post_fc2_norm sandwich)."""

    stage_ep: bool = False
    _dp_capture_pad_tokens: int = 0

    def __init__(self, args, lw: Dict):
        self.eps = args.norm_eps
        self.w1 = lw[W.hy4_dense_w1]
        self.w2 = lw[W.hy4_dense_w2]
        self.w3 = lw[W.hy4_dense_w3]
        s1 = lw[W.hy4_dense_s1] if W.hy4_dense_s1 in lw else None
        s2 = lw[W.hy4_dense_s2] if W.hy4_dense_s2 in lw else None
        s3 = lw[W.hy4_dense_s3] if W.hy4_dense_s3 in lw else None
        self._s1_raw = s1
        self._s2_raw = s2
        self._s3_raw = s3
        self.inter = int(self.w1.shape[0])
        self.post_fc2_norm = (
            lw[W.hy4_post_fc2_norm] if W.hy4_post_fc2_norm in lw else None
        )
        if s2 is not None and self.w2.dtype == torch.float8_e4m3fn:
            self.w2, self._w2_fp8 = _prepare_fp8_linear(self.w2, s2)
        else:
            self._w2_fp8 = online_quantize_fp8_linear(self.w2)
        self._w13 = None
        self._w13_fp8 = None
        if (
            s1 is not None
            and s3 is not None
            and self.w1.dtype == torch.float8_e4m3fn
            and self.w3.dtype == torch.float8_e4m3fn
        ):
            if (
                attn_fp8_usable(self.w1, s1)
                and attn_fp8_usable(self.w3, s3)
                and self.w1.shape == self.w3.shape
            ):
                w13_cat = torch.cat([self.w1, self.w3], dim=0).contiguous()
                s13_cat = torch.cat([s1, s3], dim=0).contiguous()
                w13_prep, self._w13_fp8 = _prepare_fp8_linear(w13_cat, s13_cat)
                if self._w13_fp8 is None:
                    self._w13 = w13_prep
            else:
                self.w1, _ = _prepare_fp8_linear(self.w1, s1)
                self.w3, _ = _prepare_fp8_linear(self.w3, s3)
                self._w13 = torch.cat([self.w1, self.w3], dim=0).contiguous()
        elif (
            self.w1.is_cuda
            and self.w3.is_cuda
            and self.w1.dtype == self.w3.dtype
            and self.w1.shape == self.w3.shape
        ):
            w13_cat = torch.cat([self.w1, self.w3], dim=0).contiguous()
            if self.w1.dtype == torch.bfloat16 and self._w2_fp8 is not None:
                self._w13_fp8 = online_quantize_fp8_linear(w13_cat)
            if self._w13_fp8 is None:
                self._w13 = w13_cat
        self._wants_input_fp8 = bool(
            self._w13_fp8 is not None and bool(self._w13_fp8[2])
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ) -> torch.Tensor:
        if (
            (self._w13_fp8 is not None or self._w13 is not None)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and not x.requires_grad
        ):
            if self._w13_fp8 is not None:
                if pre_fp8 is not None and bool(self._w13_fp8[2]):
                    gate_up = _linear_fp8_prequant(
                        pre_fp8[0], pre_fp8[1], self._w13_fp8, x.shape[:-1]
                    )
                else:
                    gate_up = _linear_fp8_or_bf16(x, self._w13, self._w13_fp8)
            else:
                gate_up = F.linear(x, self._w13)
            t = gate_up.numel() // (2 * self.inter) if self.inter > 0 else 0
            if (
                self._w2_fp8 is not None
                and bool(self._w2_fp8[2])
                and 0 < t <= 1024
                and (self.inter % 512) == 0
                and gate_up.is_contiguous()
            ):
                act_q, act_s = _get_sgl_group_quant_fp8()(
                    gate_up.view(t, 2 * self.inter),
                    group_size=128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                    fuse_silu_and_mul=True,
                    preserve_silu_mul_rounding=True,
                )
                out = _linear_fp8_prequant(
                    act_q, act_s, self._w2_fp8, gate_up.shape[:-1]
                )
            else:
                act = silu_and_mul(gate_up)
                if act is None:
                    g, u = gate_up.chunk(2, dim=-1)
                    act = F.silu(g) * u
                out = _linear_fp8_or_bf16(act, self.w2, self._w2_fp8, self._s2_raw)
        else:
            w1 = _dequant_fp8_or_keep(self.w1, self._s1_raw, x.dtype)
            w2 = _dequant_fp8_or_keep(self.w2, self._s2_raw, x.dtype)
            w3 = _dequant_fp8_or_keep(self.w3, self._s3_raw, x.dtype)
            out = F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)
        if not skip_post_norm and self.post_fc2_norm is not None:
            return hy4_rmsnorm(out, self.post_fc2_norm, self.eps)
        return out

    def __call__(
        self,
        x,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ):
        return self.forward(x, skip_post_norm=skip_post_norm, pre_fp8=pre_fp8)


class Hy4DecoderBlock:
    def __init__(
        self,
        args,
        lw: Dict,
        layer_id: int,
        rope,
        engram=None,
        indexer=None,
    ):
        self.args = args
        self.layer_id = layer_id
        self.eps = args.norm_eps
        self.engram = engram
        self.attn_hc = Hy4HyperConnection(args, lw, "attn")
        self.ffn_hc = Hy4HyperConnection(args, lw, "ffn")
        self.input_ln = lw[W.pre_ln_gamma]
        self.post_ln = lw[W.post_ln_gamma]
        self.attn = Hy4GatedMla(args, lw, layer_id, rope, indexer=indexer)
        self._wants_gate_fp8 = self.attn._wants_pre_gate_fp8()
        if args.is_sparse_mlp(layer_id):
            # ``fused_moe_executor`` is desc-set plumbing (never config-
            # read): _sparse_expert_weights leaves it True when it
            # passed the raw fp8 stacks and sets False when it dequantized
            # (non-FP8 checkpoint / CPU fixture / executor unavailable).
            self.mlp = Hy4LatentMoe(
                args, lw, use_fused_moe=bool(args.fused_moe_executor)
            )
            self._mlp_is_dense = False
            try:
                self._mlp_wants_fp8 = bool(self.mlp._wants_input_fp8)
            except AttributeError:
                self._mlp_wants_fp8 = False
        else:
            self.mlp = Hy4DenseMlp(args, lw)
            self._mlp_is_dense = True
            try:
                self._mlp_wants_fp8 = bool(self.mlp._wants_input_fp8)
            except AttributeError:
                self._mlp_wants_fp8 = False

    def forward(
        self,
        streams: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[Any] = None,
        ngram_tokens: Optional[torch.Tensor] = None,
        engram_mask: Optional[torch.Tensor] = None,
        indexer_position_ids: Optional[torch.Tensor] = None,
        shared_topk_indices: Optional[torch.Tensor] = None,
        write_cache_store_impl: Optional[Any] = None,
    ):
        """streams [B, S, N, C] -> [B, S, N, C]."""
        streams, _ = self._forward_impl(
            streams,
            position_ids,
            cache=cache,
            ngram_tokens=ngram_tokens,
            engram_mask=engram_mask,
            indexer_position_ids=indexer_position_ids,
            shared_topk_indices=shared_topk_indices,
            write_cache_store_impl=write_cache_store_impl,
        )
        return streams

    def _forward_impl(
        self,
        streams: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[OracleKVCache] = None,
        ngram_tokens: Optional[torch.Tensor] = None,
        engram_mask: Optional[torch.Tensor] = None,
        indexer_position_ids: Optional[torch.Tensor] = None,
        shared_topk_indices: Optional[torch.Tensor] = None,
        rope_cache: Optional[Dict] = None,
        step_index_cache: Optional[Dict] = None,
        write_cache_store_impl: Optional[Any] = None,
    ):
        """streams [B, S, N, C] -> (streams [B, S, N, C], next_shared_topk)."""
        streams, next_shared_topk, _ = self._forward_step(
            streams,
            position_ids,
            cache=cache,
            ngram_tokens=ngram_tokens,
            engram_mask=engram_mask,
            indexer_position_ids=indexer_position_ids,
            shared_topk_indices=shared_topk_indices,
            rope_cache=rope_cache,
            step_index_cache=step_index_cache,
            write_cache_store_impl=write_cache_store_impl,
        )
        return streams, next_shared_topk

    def _forward_step(
        self,
        streams: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[Any] = None,
        ngram_tokens: Optional[torch.Tensor] = None,
        engram_mask: Optional[torch.Tensor] = None,
        indexer_position_ids: Optional[torch.Tensor] = None,
        shared_topk_indices: Optional[torch.Tensor] = None,
        rope_cache: Optional[Dict] = None,
        step_index_cache: Optional[Dict] = None,
        next_attn_hc: Optional[Hy4HyperConnection] = None,
        prefused_attn_post_hidden=None,
        next_input_ln: Optional[torch.Tensor] = None,
        next_eps: Optional[float] = None,
        next_wants_gate_fp8: bool = False,
        final_head=None,
        final_ln: Optional[torch.Tensor] = None,
        final_eps: Optional[float] = None,
        prefetched_engram: Optional[Tuple[str, torch.Tensor]] = None,
        write_cache_store_impl: Optional[Any] = None,
    ):
        """streams [B, S, N, C] -> (streams, next_shared_topk, next_attn_state)."""
        # iHC IN-PLACE contract: when the kernel gates pass, combine writes
        # the merged streams back INTO the residual buffer and returns that
        # same buffer. When fused with the next sublayer's hc_pre + apply_mix
        # + RMSNorm (ihc_combine_pre_mix_rmsnorm), the transition runs in 2
        # PDL/GDC kernels with zero pre-mix HBM traffic (and optional inline
        # UE8M0 FP8 quant for the next layer's attention gate DeepGEMM).
        self_wants_fp8 = self._wants_gate_fp8
        pre_gate_fp8 = None
        if self.engram is not None and ngram_tokens is not None:
            engram_delta = self.engram(
                streams, ngram_tokens, engram_mask, prefetched=prefetched_engram
            )
            fused_eng = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                streams,
                engram_delta,
                self.attn_hc.fn,
                self.attn_hc.scale,
                self.attn_hc.base,
                self.input_ln,
                norm_eps=self.attn_hc.norm_eps,
                hc_eps=self.attn_hc.eps,
                rms_eps=self.eps,
                magnitude=self.attn_hc.magnitude,
                hc_mult=self.attn_hc.n,
                return_fp8_ue8m0=self_wants_fp8,
            )
            if fused_eng is not None:
                if self_wants_fp8:
                    streams, post, hidden, pre_gate_fp8 = fused_eng
                else:
                    streams, post, hidden = fused_eng
                residual = streams
            else:
                streams = streams + engram_delta
                residual = streams
                post, hidden = self.attn_hc.forward_norm(
                    streams, self.input_ln, self.eps
                )
        elif prefused_attn_post_hidden is not None:
            residual = streams
            if len(prefused_attn_post_hidden) == 3:
                post, hidden, pre_gate_fp8 = prefused_attn_post_hidden
            else:
                post, hidden = prefused_attn_post_hidden
        else:
            residual = streams
            fused_self = (
                hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    streams,
                    self.attn_hc.fn,
                    self.attn_hc.scale,
                    self.attn_hc.base,
                    self.input_ln,
                    norm_eps=self.attn_hc.norm_eps,
                    hc_eps=self.attn_hc.eps,
                    rms_eps=self.eps,
                    magnitude=self.attn_hc.magnitude,
                    hc_mult=self.attn_hc.n,
                    return_fp8_ue8m0=True,
                )
                if self_wants_fp8
                else None
            )
            if fused_self is not None:
                post, hidden, pre_gate_fp8 = fused_self
            else:
                post, hidden = self.attn_hc.forward_norm(
                    streams, self.input_ln, self.eps
                )
        # R6: hand attention's trailing post_norm to the attn->ffn iHC
        # transition kernel (fused with the in-place combine + ffn pre-mix).
        # TP>1 keeps attention's own fused AllReduce+RMSNorm instead.
        attn_post_norm_w = self.attn.post_norm if self.attn.tp_size == 1 else None
        dfly_ctx = (
            step_index_cache["_dfly_capture"]
            if step_index_cache is not None and "_dfly_capture" in step_index_cache
            else None
        )
        capture_this = (
            dfly_ctx is not None
            and self.layer_id in dfly_ctx[0]
            and self.attn.layer_type == "indexed_attention"
        )
        if capture_this:
            captured_rec = [None]
            idxr = self.attn.indexer
            patched_phys = False
            patched_topk = False
            orig_phys = None
            orig_topk = None
            had_phys_inst = False
            had_topk_inst = False
            if idxr is not None:
                had_phys_inst = "topk_phys_indices" in idxr.__dict__
                had_topk_inst = "topk_indices" in idxr.__dict__
                try:
                    orig_phys = idxr.topk_phys_indices
                except AttributeError:
                    orig_phys = None
                try:
                    orig_topk = idxr.topk_indices
                except AttributeError:
                    orig_topk = None
                if callable(orig_phys):

                    def _cap_phys(*a, **kw):
                        res = orig_phys(*a, **kw)
                        if captured_rec[0] is None:
                            if res is None:
                                captured_rec[0] = ("dense", None)
                            else:
                                idx_out, len_out, is_phys = res
                                captured_rec[0] = (
                                    "phys" if is_phys else "logical",
                                    idx_out,
                                    len_out,
                                )
                        return res

                    idxr.topk_phys_indices = _cap_phys
                    patched_phys = True
                if callable(orig_topk):

                    def _cap_topk(*a, **kw):
                        res = orig_topk(*a, **kw)
                        if captured_rec[0] is None:
                            if res is None:
                                captured_rec[0] = ("dense", None)
                            elif type(res) is tuple:
                                captured_rec[0] = ("logical", res[0], res[1])
                            else:
                                captured_rec[0] = ("logical", res, None)
                        return res

                    idxr.topk_indices = _cap_topk
                    patched_topk = True
            try:
                attn_out, next_shared_topk = self.attn._forward_impl(
                    hidden,
                    position_ids,
                    cache=cache,
                    indexer_position_ids=indexer_position_ids,
                    shared_topk_indices=shared_topk_indices,
                    rope_cache=rope_cache,
                    step_index_cache=step_index_cache,
                    pre_gate_fp8=pre_gate_fp8,
                    skip_post_norm=attn_post_norm_w is not None,
                )
            finally:
                if idxr is not None:
                    if patched_phys:
                        if had_phys_inst:
                            idxr.topk_phys_indices = orig_phys
                        else:
                            del idxr.topk_phys_indices
                    if patched_topk:
                        if had_topk_inst:
                            idxr.topk_indices = orig_topk
                        else:
                            del idxr.topk_indices
            if captured_rec[0] is None and self.attn.is_shared_indexer:
                captured_rec[0] = (
                    ("dense", None)
                    if shared_topk_indices is None
                    else ("logical", shared_topk_indices, None)
                )
            if captured_rec[0] is not None:
                dfly_ctx[1](self.layer_id, captured_rec[0])
        else:
            attn_out, next_shared_topk = self.attn._forward_impl(
                hidden,
                position_ids,
                cache=cache,
                indexer_position_ids=indexer_position_ids,
                shared_topk_indices=shared_topk_indices,
                rope_cache=rope_cache,
                step_index_cache=step_index_cache,
                pre_gate_fp8=pre_gate_fp8,
                skip_post_norm=attn_post_norm_w is not None,
            )
        if write_cache_store_impl is not None:
            write_cache_store_impl(self.layer_id)
        try:
            mlp_wants_fp8 = bool(self.mlp._wants_input_fp8)
        except AttributeError:
            mlp_wants_fp8 = False
        fused_ffn = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
            post,
            attn_out,
            residual,
            self.ffn_hc.fn,
            self.ffn_hc.scale,
            self.ffn_hc.base,
            self.post_ln,
            norm_eps=self.ffn_hc.norm_eps,
            hc_eps=self.ffn_hc.eps,
            rms_eps=self.eps,
            magnitude=self.ffn_hc.magnitude,
            hc_mult=self.ffn_hc.n,
            post_norm_w=attn_post_norm_w,
            post_norm_eps=self.attn.eps,
            return_fp8_ue8m0=mlp_wants_fp8,
        )
        pre_mlp_fp8 = None
        if fused_ffn is not None:
            if len(fused_ffn) == 4:
                streams, ffn_post, hidden, pre_mlp_fp8 = fused_ffn
            else:
                streams, ffn_post, hidden = fused_ffn
        else:
            if attn_post_norm_w is not None:
                attn_out = hy4_rmsnorm(attn_out, attn_post_norm_w, self.attn.eps)
            streams = Hy4HyperConnection.combine(post, attn_out, residual)
            ffn_post, hidden = self.ffn_hc.forward_norm(streams, self.post_ln, self.eps)

        residual = streams
        # R6: hand the MLP's trailing RMSNorm (dense post_fc2_norm / MoE
        # combine_norm) to the next iHC transition kernel, which fuses it with
        # the in-place combine + next-branch pre-mix (one launch fewer per
        # layer). MoE fuses only on its mega_moe_fp8 path (same dispatch test
        # as Hy4LatentMoe.forward), whose skip_post_norm output is the bare
        # K-fused GEMM result; the non-mega paths would turn their fused
        # add_rmsnorm into a standalone ATen add.
        if self._mlp_is_dense:
            mlp_post_norm_w = self.mlp.post_fc2_norm
        elif (
            self.mlp._mega_executor is not None
            and self.mlp.stage_all_gather is None
            and self.mlp.stage_reduce_scatter is None
        ):
            mlp_post_norm_w = self.mlp.combine_norm
        else:
            mlp_post_norm_w = None
        can_fuse_mlp_post_norm = mlp_post_norm_w is not None and (
            (next_attn_hc is not None and next_input_ln is not None)
            or (
                next_attn_hc is None and final_head is not None and final_ln is not None
            )
        )
        if can_fuse_mlp_post_norm:
            if pre_mlp_fp8 is not None:
                mlp_out = self.mlp(hidden, skip_post_norm=True, pre_fp8=pre_mlp_fp8)
            else:
                mlp_out = self.mlp(hidden, skip_post_norm=True)
            mlp_post_norm_eps = self.mlp.eps
        else:
            if pre_mlp_fp8 is not None:
                mlp_out = self.mlp(hidden, pre_fp8=pre_mlp_fp8)
            else:
                mlp_out = self.mlp(hidden)
            mlp_post_norm_w = None
            mlp_post_norm_eps = 0.0
        if next_attn_hc is not None and next_input_ln is not None:
            fused_next = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                ffn_post,
                mlp_out,
                residual,
                next_attn_hc.fn,
                next_attn_hc.scale,
                next_attn_hc.base,
                next_input_ln,
                norm_eps=next_attn_hc.norm_eps,
                hc_eps=next_attn_hc.eps,
                rms_eps=self.eps if next_eps is None else next_eps,
                magnitude=next_attn_hc.magnitude,
                hc_mult=next_attn_hc.n,
                return_fp8_ue8m0=next_wants_gate_fp8,
                post_norm_w=mlp_post_norm_w,
                post_norm_eps=mlp_post_norm_eps,
            )
            if fused_next is not None:
                if next_wants_gate_fp8:
                    streams, np_post, np_hidden, np_fp8 = fused_next
                    return streams, next_shared_topk, (np_post, np_hidden, np_fp8)
                streams, np_post, np_hidden = fused_next
                return streams, next_shared_topk, (np_post, np_hidden)
        if next_attn_hc is None and final_head is not None and final_ln is not None:
            fused_final = hc_pre_kernel.ihc_combine_head_rmsnorm(
                ffn_post,
                mlp_out,
                residual,
                final_head.fn,
                final_head.scale,
                final_head.base,
                final_ln,
                norm_eps=final_head.norm_eps,
                hc_eps=final_head.eps,
                rms_eps=self.eps if final_eps is None else final_eps,
                hc_mult=final_head.n,
                post_norm_w=mlp_post_norm_w,
                post_norm_eps=mlp_post_norm_eps,
            )
            if fused_final is not None:
                return residual, next_shared_topk, fused_final
        if mlp_post_norm_w is not None:
            mlp_out = hy4_rmsnorm(mlp_out, mlp_post_norm_w, mlp_post_norm_eps)
        streams = Hy4HyperConnection.combine(ffn_post, mlp_out, residual)
        return streams, next_shared_topk, None

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
