"""ERNIE-5.5 block: mHC-wrapped attention + mHC-wrapped MLP/MoE (eager + fused).

Per layer (REF stack_spec.py + hyper_connection.py):
  streams x [T, n, C] (fp32 in the decoder, bf16 in MTP)
  → attn mHC: (h_pre, h_post, H_res); a = Σ h_pre·x (fp32)
  → input_layernorm(a)  (downcast once — ErnieRMSNorm)
  → attention (H or D)
  → x ← H_resᵀ x + h_post·y   (fp32, round once)
  → ffn mHC: same pattern
  → post_attention_layernorm(a2)
  → dense MLP (layer < first_k_dense) or latent MoE
  → x ← H_resᵀ x + h_post·y
"""

import inspect
from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.ernie55.attention import ErnieDAttention, ErnieHAttention
from rtp_llm.models_py.modules.ernie55.hc import ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.moe import ErnieLatentMoe, situ_glu_cat
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm, Fp8BlockLinear
from rtp_llm.utils.model_weight import W

_FUSED_ATTN_CONSUMED_KEYS = (
    W.ernie_attn_q_down_w,
    W.ernie_attn_q_down_s,
    W.ernie_attn_q_up_w,
    W.ernie_attn_q_up_s,
    W.ernie_attn_kv_w,
    W.ernie_attn_kv_s,
    W.ernie_attn_q_norm,
    W.ernie_attn_kv_norm,
    W.ernie_attn_sink,
    W.ernie_compressor_wkv,
    W.ernie_compressor_wgate,
    W.ernie_compressor_norm,
    W.ernie_compressor_ape,
    W.ernie_attn_ogroup_w,
    W.ernie_attn_ogroup_s,
    W.ernie_attn_q_a_w,
    W.ernie_attn_q_a_s,
    W.ernie_attn_q_b_w,
    W.ernie_attn_q_b_s,
    W.ernie_attn_qa_norm,
    W.ernie_attn_kv_a_w,
    W.ernie_attn_kv_a_s,
    W.ernie_attn_kva_norm,
    W.ernie_attn_kv_b_w,
    W.ernie_attn_kv_b_s,
    W.ernie_attn_softmax_offset,
    W.ernie_indexer_wq_b_w,
    W.ernie_indexer_wq_b_s,
    W.ernie_indexer_wk,
    W.ernie_indexer_k_norm_w,
    W.ernie_indexer_k_norm_b,
    W.ernie_indexer_weights_proj_w,
    W.ernie_attn_gate_w,
    W.ernie_attn_gate_s,
    W.ernie_vha_u,
    W.ernie_vha_v,
    W.ernie_attn_o_w,
    W.ernie_attn_o_s,
)

_FUSED_HC_LN_CONSUMED_KEYS = (
    W.ernie_hc_attn_mapping,
    W.ernie_hc_attn_alpha_pre,
    W.ernie_hc_attn_alpha_post,
    W.ernie_hc_attn_alpha_res,
    W.ernie_hc_attn_bias,
    W.ernie_hc_ffn_mapping,
    W.ernie_hc_ffn_alpha_pre,
    W.ernie_hc_ffn_alpha_post,
    W.ernie_hc_ffn_alpha_res,
    W.ernie_hc_ffn_bias,
    W.pre_ln_gamma,
    W.post_ln_gamma,
)


class Ernie55Block(torch.nn.Module):
    def __init__(
        self,
        args,
        layer_weights: Any,
        layer_id: int,
        *,
        use_fused: bool = False,
        dp_ep_dispatcher: Optional[Any] = None,
        consume_weights: bool = False,
        mega_moe_max_tokens_per_rank: Optional[int] = None,
    ):
        super().__init__()
        resolved_args = args
        resolved_weights = layer_weights
        resolved_layer_id = int(layer_id)

        self.args = resolved_args
        self.layer_id = resolved_layer_id
        self.is_h = resolved_args.is_h_layer(resolved_layer_id)
        self.use_fused: bool = bool(use_fused and torch.cuda.is_available())
        self.dp_ep_dispatcher = dp_ep_dispatcher
        self._stream_dtype: torch.dtype = torch.float32
        try:
            is_mutable_weights = callable(resolved_weights.pop)
        except AttributeError:
            is_mutable_weights = False
        can_consume = bool(self.use_fused and consume_weights and is_mutable_weights)

        self.attn_hc = ErnieHyperConnection(resolved_args, resolved_weights, "attn")
        self.ffn_hc = ErnieHyperConnection(resolved_args, resolved_weights, "ffn")
        self.input_norm = ErnieRMSNorm(
            resolved_weights[W.pre_ln_gamma], resolved_args.norm_eps
        )
        self.post_norm = ErnieRMSNorm(
            resolved_weights[W.post_ln_gamma], resolved_args.norm_eps
        )
        self._mhc_pre_rmsnorm: Optional[Any] = None
        self._mhc_post: Optional[Any] = None
        self._mhc_post_pre_rmsnorm: Optional[Any] = None
        self._situ_glu_fp8_quant: Optional[Any] = None
        self._attn_map_f32: Optional[torch.Tensor] = None
        self._attn_alpha_f32: Optional[torch.Tensor] = None
        self._attn_bias_f32: Optional[torch.Tensor] = None
        self._ffn_map_f32: Optional[torch.Tensor] = None
        self._ffn_alpha_f32: Optional[torch.Tensor] = None
        self._ffn_bias_f32: Optional[torch.Tensor] = None
        self._pre_ln_gamma: Optional[torch.Tensor] = None
        self._post_ln_gamma: Optional[torch.Tensor] = None
        self._attn_map_ozaki: Optional[Any] = None
        self._ffn_map_ozaki: Optional[Any] = None
        self._attn_map_bmm: Optional[Any] = None
        self._ffn_map_bmm: Optional[Any] = None
        self.ffn_w13_fused: Optional[Any] = None
        self.ffn_w2_fused: Optional[Any] = None
        self.ffn_w1: Optional[Any] = None
        self.ffn_w3: Optional[Any] = None
        self.ffn_w2: Optional[Any] = None
        self.moe: Optional[Any] = None

        used_fused_attn_cls = False
        if self.use_fused:
            try:
                from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
                    ErnieFusedDAttention,
                    ErnieFusedHAttention,
                )

                attn_cls = ErnieFusedHAttention if self.is_h else ErnieFusedDAttention
                used_fused_attn_cls = True
            except ImportError:
                attn_cls = ErnieHAttention if self.is_h else ErnieDAttention
        else:
            attn_cls = ErnieHAttention if self.is_h else ErnieDAttention

        attn_init_params = inspect.signature(attn_cls.__init__).parameters
        if "consume_weights" in attn_init_params:
            self.attn = attn_cls(
                resolved_args, resolved_weights, consume_weights=can_consume
            )
        else:
            self.attn = attn_cls(resolved_args, resolved_weights)
        if can_consume and used_fused_attn_cls:
            for k in _FUSED_ATTN_CONSUMED_KEYS:
                resolved_weights.pop(k, None)

        self._attn_forward_accepts_prequant = (
            "x_prequant" in inspect.signature(self.attn.forward).parameters
        )

        self.is_dense_mlp = resolved_layer_id < resolved_args.first_k_dense
        if self.use_fused:
            from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
                ErnieFp8Linear,
            )
            from rtp_llm.models_py.modules.ernie55.fused_moe import (
                ErnieFusedLatentMoe,
                fused_situ_glu_fp8_quant,
            )
            from rtp_llm.models_py.modules.ernie55.hc_kernels import (
                ernie_mhc_post,
                ernie_mhc_post_pre_rmsnorm,
                ernie_mhc_pre_rmsnorm,
                pack_ernie_hc_alpha,
                pack_ernie_hc_ozaki,
            )

            self._mhc_pre_rmsnorm = ernie_mhc_pre_rmsnorm
            self._mhc_post = ernie_mhc_post
            self._mhc_post_pre_rmsnorm = ernie_mhc_post_pre_rmsnorm
            self._situ_glu_fp8_quant = fused_situ_glu_fp8_quant

            self._attn_map_f32 = (
                resolved_weights[W.ernie_hc_attn_mapping].to(torch.float32).contiguous()
            )
            self._attn_alpha_f32 = pack_ernie_hc_alpha(
                resolved_weights[W.ernie_hc_attn_alpha_pre],
                resolved_weights[W.ernie_hc_attn_alpha_post],
                resolved_weights[W.ernie_hc_attn_alpha_res],
                n=resolved_args.hc_mult,
            )
            self._attn_bias_f32 = (
                resolved_weights[W.ernie_hc_attn_bias].to(torch.float32).contiguous()
            )

            self._ffn_map_f32 = (
                resolved_weights[W.ernie_hc_ffn_mapping].to(torch.float32).contiguous()
            )
            self._ffn_alpha_f32 = pack_ernie_hc_alpha(
                resolved_weights[W.ernie_hc_ffn_alpha_pre],
                resolved_weights[W.ernie_hc_ffn_alpha_post],
                resolved_weights[W.ernie_hc_ffn_alpha_res],
                n=resolved_args.hc_mult,
            )
            self._ffn_bias_f32 = (
                resolved_weights[W.ernie_hc_ffn_bias].to(torch.float32).contiguous()
            )
            self._pre_ln_gamma = resolved_weights[W.pre_ln_gamma].contiguous()
            self._post_ln_gamma = resolved_weights[W.post_ln_gamma].contiguous()
            if (
                resolved_args.hc_mult == 4
                and resolved_args.dim == 4096
                and self._attn_map_f32.is_cuda
                and torch.cuda.get_device_capability(self._attn_map_f32.device)[0] >= 10
            ):
                self._attn_map_ozaki: Optional[Any] = pack_ernie_hc_ozaki(
                    self._attn_map_f32
                )
                self._ffn_map_ozaki: Optional[Any] = pack_ernie_hc_ozaki(
                    self._ffn_map_f32
                )
            else:
                self._attn_map_ozaki = None
                self._ffn_map_ozaki = None
            from rtp_llm.models_py.modules.ernie55.args import is_sm103_device

            if (
                resolved_args.hc_mult == 4
                and (512 <= resolved_args.dim <= 4096 or resolved_args.dim == 5120)
                and resolved_args.dim % 256 == 0
                and is_sm103_device(self._attn_map_f32.device)
            ):
                # SM103 prefill Stage-1 two-pass path: pre-packed BF16 bmm
                # mapping operand (hi/lo terms).
                from rtp_llm.models_py.modules.ernie55.hc_kernels import (
                    pack_ernie_hc_mapping_bmm,
                )

                self._attn_map_bmm: Optional[Any] = pack_ernie_hc_mapping_bmm(
                    self._attn_map_f32
                )
                self._ffn_map_bmm: Optional[Any] = pack_ernie_hc_mapping_bmm(
                    self._ffn_map_f32
                )
            else:
                self._attn_map_bmm = None
                self._ffn_map_bmm = None
            if can_consume:
                for k in _FUSED_HC_LN_CONSUMED_KEYS:
                    resolved_weights.pop(k, None)

            if self.is_dense_mlp:
                w1 = resolved_weights[W.ernie_ffn_w1_w]
                s1 = (
                    resolved_weights[W.ernie_ffn_w1_s]
                    if W.ernie_ffn_w1_s in resolved_weights
                    else None
                )
                w3 = resolved_weights[W.ernie_ffn_w3_w]
                s3 = (
                    resolved_weights[W.ernie_ffn_w3_s]
                    if W.ernie_ffn_w3_s in resolved_weights
                    else None
                )
                w2 = resolved_weights[W.ernie_ffn_w2_w]
                s2 = (
                    resolved_weights[W.ernie_ffn_w2_s]
                    if W.ernie_ffn_w2_s in resolved_weights
                    else None
                )
                if w1.dtype == torch.float8_e4m3fn:
                    w13 = (
                        torch.cat([w1.view(torch.uint8), w3.view(torch.uint8)], dim=0)
                        .contiguous()
                        .view(torch.float8_e4m3fn)
                    )
                else:
                    w13 = torch.cat([w1, w3], dim=0).contiguous()
                if s1 is not None and s3 is not None:
                    if w1.shape[0] % 128 != 0:
                        raise ValueError(
                            f"Dense MLP w1 rows {w1.shape[0]} must divide 128 for merged [w1; w3] FP8 linear"
                        )
                    s13 = torch.cat(
                        [
                            s1.to(device=w13.device, dtype=torch.float32),
                            s3.to(device=w13.device, dtype=torch.float32),
                        ],
                        dim=0,
                    ).contiguous()
                else:
                    s13 = None
                del w1, s1, w3, s3
                if can_consume:
                    for k in (
                        W.ernie_ffn_w1_w,
                        W.ernie_ffn_w1_s,
                        W.ernie_ffn_w3_w,
                        W.ernie_ffn_w3_s,
                    ):
                        resolved_weights.pop(k, None)
                self.ffn_w13_fused = ErnieFp8Linear(w13, s13)
                del w13, s13
                self.ffn_w2_fused = ErnieFp8Linear(w2, s2)
                del w2, s2
                if can_consume:
                    resolved_weights.pop(W.ernie_ffn_w2_w, None)
                    resolved_weights.pop(W.ernie_ffn_w2_s, None)
                self.moe = None
                self._moe_uses_mega_moe: bool = False
            else:
                self.moe = ErnieFusedLatentMoe.from_layer_weights(
                    resolved_weights,
                    resolved_args,
                    ep_size=resolved_args.ep_size,
                    ep_rank=resolved_args.ep_rank,
                    dp_ep_dispatcher=dp_ep_dispatcher,
                    consume_weights=can_consume,
                    mega_moe_max_tokens_per_rank=mega_moe_max_tokens_per_rank,
                )
                self._moe_uses_mega_moe = bool(self.moe._mega_moe_enabled)
        else:
            if self.is_dense_mlp:
                self.ffn_w1 = Fp8BlockLinear(
                    resolved_weights[W.ernie_ffn_w1_w],
                    (
                        resolved_weights[W.ernie_ffn_w1_s]
                        if W.ernie_ffn_w1_s in resolved_weights
                        else None
                    ),
                )
                self.ffn_w3 = Fp8BlockLinear(
                    resolved_weights[W.ernie_ffn_w3_w],
                    (
                        resolved_weights[W.ernie_ffn_w3_s]
                        if W.ernie_ffn_w3_s in resolved_weights
                        else None
                    ),
                )
                self.ffn_w2 = Fp8BlockLinear(
                    resolved_weights[W.ernie_ffn_w2_w],
                    (
                        resolved_weights[W.ernie_ffn_w2_s]
                        if W.ernie_ffn_w2_s in resolved_weights
                        else None
                    ),
                )
                self.moe = None
            else:
                self.moe = ErnieLatentMoe(resolved_args, resolved_weights)
            self._moe_uses_mega_moe = False

    @property
    def stream_dtype(self) -> torch.dtype:
        return self._stream_dtype

    @stream_dtype.setter
    def stream_dtype(self, dtype: torch.dtype) -> None:
        self._stream_dtype = dtype
        self.attn_hc.stream_dtype = dtype
        self.ffn_hc.stream_dtype = dtype

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        """x: streams [T, n*C] (fp32 decoder / bf16 MTP contract). Returns [T, n*C]."""
        if self._attn_forward_accepts_prequant:
            return self.forward_with_attn(
                x,
                lambda normed, x_prequant=None: self.attn(
                    normed, positions, cu_seqlens, x_prequant=x_prequant
                ),
                attn_accepts_prequant=True,
            )
        return self.forward_with_attn(
            x, lambda normed: self.attn(normed, positions, cu_seqlens)
        )

    def decode_step(self, x: torch.Tensor, pos: int, cache) -> torch.Tensor:
        """Single-token incremental decode.

        ``x``: streams [1, n*C]; ``cache``: per-layer ErnieDecodeCache
        (the block owns one per attention).  Returns updated [1, n*C].
        """
        return self.forward_with_attn(
            x,
            lambda normed: self.attn.forward_decode(normed, pos, cache),
            is_decode=True,
        )

    def forward_with_attn(
        self,
        x: torch.Tensor,
        attn_fn,
        *,
        is_decode: Optional[bool] = None,
        attn_accepts_prequant: bool = False,
        prefetched_attn_pre: Optional[Any] = None,
        next_attn_pre_params: Optional[Any] = None,
    ) -> Any:
        """Block body with a pluggable attention call.

        ``attn_fn(normed [T, C]) -> [T, C]`` supplies the attention sublayer
        (module forward, oracle decode, or the engine paged path); the mHC /
        norms / MLP-MoE around it are shared by all callers.
        """
        if self.use_fused:
            x_orig = x
            target_dtype = (
                self._stream_dtype
                if self.attn_hc.stream_dtype == self._stream_dtype
                else self.attn_hc.stream_dtype
            )
            if attn_accepts_prequant:
                if prefetched_attn_pre is not None:
                    normed, h_post, h_res, attn_prequant = prefetched_attn_pre
                else:
                    normed, h_post, h_res, attn_prequant = self._mhc_pre_rmsnorm(
                        x,
                        self._attn_map_f32,
                        self._attn_alpha_f32,
                        self._attn_bias_f32,
                        self._pre_ln_gamma,
                        norm_eps=self.args.norm_eps,
                        hc_eps=self.args.hc_eps,
                        sinkhorn_iters=self.args.hc_sinkhorn_iters,
                        n=self.args.hc_mult,
                        dim=self.args.dim,
                        emit_fp8_ue8m0=True,
                        mapping_ozaki=self._attn_map_ozaki,
                    )
                attn_out = attn_fn(normed, x_prequant=attn_prequant)
            else:
                if prefetched_attn_pre is not None:
                    normed, h_post, h_res = prefetched_attn_pre[:3]
                else:
                    normed, h_post, h_res = self._mhc_pre_rmsnorm(
                        x,
                        self._attn_map_f32,
                        self._attn_alpha_f32,
                        self._attn_bias_f32,
                        self._pre_ln_gamma,
                        norm_eps=self.args.norm_eps,
                        hc_eps=self.args.hc_eps,
                        sinkhorn_iters=self.args.hc_sinkhorn_iters,
                        n=self.args.hc_mult,
                        dim=self.args.dim,
                        mapping_ozaki=self._attn_map_ozaki,
                    )
                attn_out = attn_fn(normed)
            x, normed2, h_post2, h_res2, ffn_prequant = self._mhc_post_pre_rmsnorm(
                x,
                h_res,
                h_post,
                attn_out,
                self._ffn_map_f32,
                self._ffn_alpha_f32,
                self._ffn_bias_f32,
                self._post_ln_gamma,
                out_dtype=target_dtype,
                norm_eps=self.args.norm_eps,
                hc_eps=self.args.hc_eps,
                sinkhorn_iters=self.args.hc_sinkhorn_iters,
                n=self.args.hc_mult,
                dim=self.args.dim,
                emit_fp8_ue8m0=True,
                next_mapping_ozaki=self._ffn_map_ozaki,
                next_mapping_bmm=self._ffn_map_bmm,
            )
            if self.moe is not None:
                if self.dp_ep_dispatcher is not None and not self._moe_uses_mega_moe:
                    ffn_out = self.dp_ep_dispatcher.forward_moe(
                        self.moe,
                        normed2,
                        is_decode=is_decode,
                        x_prequant=ffn_prequant,
                    )
                else:
                    ffn_out = self.moe(
                        normed2,
                        is_decode=is_decode,
                        x_prequant=ffn_prequant,
                    )
            else:
                if normed2.shape[0] == 0:
                    ffn_out = torch.empty_like(normed2)
                else:
                    w13_dg = self.ffn_w13_fused._deepgemm
                    if (
                        ffn_prequant is not None
                        and w13_dg is not None
                        and ffn_prequant[0].shape == normed2.shape
                        and ffn_prequant[1].dtype
                        == (torch.int32 if w13_dg.scale_ue8m0 else torch.float32)
                    ):
                        gate_up = self.ffn_w13_fused.forward_quantized(
                            ffn_prequant[0], ffn_prequant[1]
                        )
                    else:
                        gate_up = self.ffn_w13_fused(normed2)
                    act_fp8, act_s = self._situ_glu_fp8_quant(
                        gate_up,
                        beta=self.args.activation_situ_beta,
                        beta_lin=self.args.activation_situ_linear_beta,
                        scale_ue8m0=(
                            self.ffn_w2_fused._deepgemm.scale_ue8m0
                            if self.ffn_w2_fused._deepgemm is not None
                            else None
                        ),
                    )
                    ffn_out = self.ffn_w2_fused.forward_quantized(act_fp8, act_s)
            out2 = (
                x_orig
                if x_orig.dtype == target_dtype
                else torch.empty_like(x, dtype=target_dtype)
            )
            if next_attn_pre_params is not None:
                next_map, next_alpha, next_bias, next_gamma = next_attn_pre_params[:4]
                next_ozaki = (
                    next_attn_pre_params[4] if len(next_attn_pre_params) >= 5 else None
                )
                next_bmm = (
                    next_attn_pre_params[5] if len(next_attn_pre_params) >= 6 else None
                )
                x, n_normed, n_h_post, n_h_res, n_prequant = self._mhc_post_pre_rmsnorm(
                    x,
                    h_res2,
                    h_post2,
                    ffn_out,
                    next_map,
                    next_alpha,
                    next_bias,
                    next_gamma,
                    out=out2,
                    out_dtype=target_dtype,
                    norm_eps=self.args.norm_eps,
                    hc_eps=self.args.hc_eps,
                    sinkhorn_iters=self.args.hc_sinkhorn_iters,
                    n=self.args.hc_mult,
                    dim=self.args.dim,
                    emit_fp8_ue8m0=True,
                    next_mapping_ozaki=next_ozaki,
                    next_mapping_bmm=next_bmm,
                )
                return x, (n_normed, n_h_post, n_h_res, n_prequant)
            x = self._mhc_post(x, h_res2, h_post2, ffn_out, out=out2)
            return x

        # attention sublayer (eager reference path)
        h_pre, h_post, h_res = self.attn_hc.compute_mappings(x)
        a = self.attn_hc.aggregate(x, h_pre)  # [T, C] fp32
        normed = self.input_norm(a)  # bf16 (ErnieRMSNorm rounds once)
        attn_out = attn_fn(normed)
        x = self.attn_hc.residual_update(h_res, x, h_post, attn_out)
        # ffn sublayer
        h_pre2, h_post2, h_res2 = self.ffn_hc.compute_mappings(x)
        a2 = self.ffn_hc.aggregate(x, h_pre2)
        normed2 = self.post_norm(a2)
        if self.moe is not None:
            if self.dp_ep_dispatcher is not None and not self._moe_uses_mega_moe:
                ffn_out = self.dp_ep_dispatcher.forward_moe(
                    self.moe, normed2, is_decode=is_decode
                )
            else:
                ffn_out = self.moe(normed2)
        else:
            g = self.ffn_w1(normed2)
            u = self.ffn_w3(normed2)
            h = situ_glu_cat(
                g,
                u,
                self.args.activation_situ_beta,
                self.args.activation_situ_linear_beta,
            )
            ffn_out = self.ffn_w2(h)
        x = self.ffn_hc.residual_update(h_res2, x, h_post2, ffn_out)
        return x
