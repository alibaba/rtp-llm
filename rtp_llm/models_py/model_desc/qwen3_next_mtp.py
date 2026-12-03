from typing import Any, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import (
    get_group_tags_for_layers,
    select_attention_inputs_for_layer,
    select_fmha_impl_for_layer,
)
from rtp_llm.models_py.model_desc.cp_mtp_hidden_handoff import CpMtpHiddenHandoff
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextDecoderLayer,
    Qwen3NextMetadata,
    _is_cuda_graph_forward,
    _is_qwen3_next_decoder_layer,
    _prepare_moe_forward_plan,
    _resolve_moe_chunk_plan,
)
from rtp_llm.models_py.modules import (
    AttnImplFactory,
    Embedding,
    LinearFactory,
    RMSNorm,
    RMSResNorm,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    synchronized_moe_chunk_plan,
)
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    dual_rms_norm_cat_bf16,
)
from rtp_llm.models_py.modules.base.common.norm import BaseNorm
from rtp_llm.models_py.modules.factory.linear.linear_base import LinearBase
from rtp_llm.ops import HybridAttentionType, ParallelismConfig
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

try:
    from rtp_llm.ops.compute_ops import draft_embed_dual_norm_ue8m0_quant as _draft_embed_op
except ImportError:
    _draft_embed_op = None


def _build_eh_proj_linear(weights: ModelWeights, quant_config: object, hw_kernel_config: Any):
    fc_w = weights.global_weights[W.multi_tokens_predict_eh_proj]
    if (
        quant_config is not None and quant_config.get_method() == "FP8_PER_BLOCK"
        and fc_w.is_cuda and fc_w.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and fc_w.dim() == 2 and fc_w.shape[0] % 128 == 0 and fc_w.shape[1] % 128 == 0
    ):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used
        from rtp_llm.models_py.utils.arch import is_sm90

        if is_deep_gemm_e8m0_used():
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import quant_weight_ue8m0_packed
            q_w, q_s = quant_weight_ue8m0_packed(fc_w.t().contiguous())
            return LinearFactory.create_linear(weight=q_w, bias=None, weight_scales=q_s, quant_config=quant_config, hw_kernel_config=hw_kernel_config)
        if is_sm90() and has_deep_gemm():
            k_dim, n_dim = int(fc_w.shape[0]), int(fc_w.shape[1])
            w_f32 = fc_w.t().contiguous().to(torch.float32).reshape(n_dim // 128, 128, k_dim // 128, 128)
            w_s = w_f32.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / 448.0
            q_w = (w_f32 / w_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n_dim, k_dim).contiguous()
            q_s = w_s.squeeze(3).squeeze(1).contiguous()
            return LinearFactory.create_linear(weight=q_w.reshape(k_dim, n_dim), bias=None, weight_scales=q_s.reshape(k_dim // 128, n_dim // 128), quant_config=quant_config, hw_kernel_config=hw_kernel_config)
    return LinearFactory.create_linear_from_weights(weights.global_weights, W.multi_tokens_predict_eh_proj, hw_kernel_config=hw_kernel_config)


class Qwen3NextMTPModel(CpMtpHiddenHandoff, GptModelBase):
    def __init__(
        self, model_config: ModelConfig, parallelism_config: ParallelismConfig, weights: ModelWeights,
        moe_config, max_generate_batch_size: int, fmha_config=None, py_hw_kernel_config=None,
    ):
        super().__init__(model_config, parallelism_config, weights, max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config, py_hw_kernel_config=py_hw_kernel_config)
        self.moe_config = moe_config
        self.max_generate_batch_size = max_generate_batch_size
        self.embed_tokens = Embedding(model_config, parallelism_config, weights.get_global_weight(W.embedding))
        self.pre_fc_norm_embedding = RMSNorm(weights.global_weights[W.multi_tokens_predict_enorm], eps=model_config.layernorm_eps)
        self.pre_fc_norm_hidden = RMSNorm(weights.global_weights[W.multi_tokens_predict_hnorm], eps=model_config.layernorm_eps)
        self.fc = _build_eh_proj_linear(weights, quant_config=model_config.quant_config, hw_kernel_config=py_hw_kernel_config)
        enable_cg = py_hw_kernel_config.enable_cuda_graph if py_hw_kernel_config is not None else False
        self.layers = nn.ModuleList([
            Qwen3NextDecoderLayer(model_config, parallelism_config, weights.weights[idx], idx, moe_config, max_generate_batch_size, enable_cg, hw_kernel_config=py_hw_kernel_config)
            for idx in range(self.layer_num)
        ])
        self.norm = RMSResNorm(weights.get_global_weight(W.final_ln_gamma), eps=model_config.layernorm_eps)

    def clone_for_cuda_graph(self, *, share_mega_buf: bool = False) -> "Qwen3NextMTPModel":
        clone = object.__new__(type(self))
        GptModelBase.__init__(clone, self.config, self.parallelism_config, self.weight, max_generate_batch_size=self.max_generate_batch_size, fmha_config=self.fmha_config, py_hw_kernel_config=self.py_hw_kernel_config)
        clone.device_type, clone.moe_config, clone.max_generate_batch_size = self.device_type, self.moe_config, self.max_generate_batch_size
        clone.embed_tokens, clone.pre_fc_norm_embedding, clone.pre_fc_norm_hidden, clone.fc, clone.norm = self.embed_tokens, self.pre_fc_norm_embedding, self.pre_fc_norm_hidden, self.fc, self.norm
        clone.layers = nn.ModuleList([layer.clone_for_cuda_graph(draft_prefill=True, share_mega_buf=share_mega_buf) for layer in self.layers])
        return clone

    def prepare_moe_forward(self, tokens: int, is_prefill: bool) -> bool:
        return _prepare_moe_forward_plan(self, tokens, is_prefill)

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return True

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        if self.kv_cache is None:
            return None
        return get_group_tags_for_layers(self.kv_cache, (i for i, l in enumerate(self.layers) if l.layer_type != HybridAttentionType.LINEAR))

    @staticmethod
    def _ok_bf16_16(t: torch.Tensor, ndim: int, cols: int) -> bool:
        return t.is_cuda and t.dtype == torch.bfloat16 and t.ndim == ndim and t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and (ndim != 2 or (t.shape[1] == cols and t.stride(0) % 8 == 0))

    def _try_fused_draft_embed_dual_norm_fc(self, input_ids: torch.Tensor, last_hidden_states: torch.Tensor, text_tokens_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if torch.version.hip is not None or _draft_embed_op is None:
            return None
        if (
            last_hidden_states.ndim != 2 or last_hidden_states.dtype != torch.bfloat16 or not last_hidden_states.is_cuda
            or not input_ids.is_cuda or input_ids.ndim != 1 or input_ids.stride(0) != 1
            or input_ids.dtype not in (torch.int32, torch.int64) or input_ids.shape[0] != last_hidden_states.shape[0]
        ):
            return None
        m, k = last_hidden_states.shape
        if m <= 0 or k % 128 != 0 or k > 8192:
            return None
        if (
            Embedding not in type(self.embed_tokens).__mro__
            or BaseNorm not in type(self.pre_fc_norm_embedding).__mro__
            or BaseNorm not in type(self.pre_fc_norm_hidden).__mro__
            or LinearBase not in type(self.fc).__mro__
        ):
            return None
        if (
            self.embed_tokens.tp_size != 1
            or not self.pre_fc_norm_embedding.is_rms_norm
            or not self.pre_fc_norm_hidden.is_rms_norm
            or self.pre_fc_norm_embedding.variance_epsilon != self.pre_fc_norm_hidden.variance_epsilon
        ):
            return None
        if self.fc.supports_forward_quantized_ue8m0(m, 2 * k):
            use_ue8m0 = True
        elif self.fc.supports_forward_quantized_fp32(m, 2 * k):
            use_ue8m0 = False
        else:
            return None
        ew, enw, hnw = self.embed_tokens.weight.data, self.pre_fc_norm_embedding.weight.data, self.pre_fc_norm_hidden.weight.data
        if not (self._ok_bf16_16(last_hidden_states, 2, k) and self._ok_bf16_16(ew, 2, k) and self._ok_bf16_16(enw, 1, k) and enw.shape == (k,) and self._ok_bf16_16(hnw, 1, k) and hnw.shape == (k,)):
            return None
        if text_tokens_mask is not None and text_tokens_mask.numel() > 0:
            if not text_tokens_mask.is_cuda or text_tokens_mask.ndim != 1 or text_tokens_mask.shape[0] != m or text_tokens_mask.stride(0) != 1 or text_tokens_mask.dtype != torch.int32:
                return None
        kw: dict[str, Any] = {"eps": float(self.pre_fc_norm_embedding.variance_epsilon), "plus_one": False}
        if not use_ue8m0:
            kw["scale_ue8m0"] = False
        cat_fp8, cat_scales = _draft_embed_op(input_ids, ew, last_hidden_states, enw, hnw, text_tokens_mask, **kw)
        return self.fc.forward_quantized(cat_fp8, cat_scales)

    def forward_final_norm_quantized_ue8m0(self, hidden_states: torch.Tensor, residual: Optional[torch.Tensor] = None, return_bf16: bool = True) -> Optional[tuple[torch.Tensor, ...]]:
        if self.norm is None or not self.norm.supports_quantized_ue8m0 or hidden_states.ndim != 2 or hidden_states.shape[0] <= 0 or hidden_states.shape[1] % 128 != 0:
            return None
        return self.norm.forward_quantized_ue8m0(hidden_states, residual, return_bf16=return_bf16)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        input_ids = inputs.input_ids
        text_tokens_mask = inputs.embedding_inputs.text_tokens_mask
        last_hidden = inputs.input_hiddens
        hidden_states = self._try_fused_draft_embed_dual_norm_fc(input_ids, last_hidden, text_tokens_mask)
        if hidden_states is None:
            inputs_embeds = self.embed_tokens(input_ids, None, None, text_tokens_mask)
            cat_h = (
                dual_rms_norm_cat_bf16(inputs_embeds, last_hidden, self.pre_fc_norm_embedding.weight.data, self.pre_fc_norm_hidden.weight.data, self.pre_fc_norm_embedding.variance_epsilon)
                if torch.version.hip is None and self.pre_fc_norm_embedding.is_rms_norm and self.pre_fc_norm_hidden.is_rms_norm and self.pre_fc_norm_embedding.variance_epsilon == self.pre_fc_norm_hidden.variance_epsilon
                else None
            )
            if cat_h is None:
                cat_h = torch.cat([self.pre_fc_norm_embedding(inputs_embeds), self.pre_fc_norm_hidden(last_hidden)], -1)
            hidden_states = self.fc(cat_h)
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        residual = None if (self.layers and _is_qwen3_next_decoder_layer(self.layers[0]) and self.layers[0].input_layernorm.supports_quantized_ue8m0) else torch.zeros_like(hidden_states)
        attn_meta = Qwen3NextMetadata(is_cuda_graph=_is_cuda_graph_forward(inputs, fmha_impl)) if self.layers else None
        is_decode_moe, sync_tokens = _resolve_moe_chunk_plan(self, inputs)
        pending_ar, num_layers = False, len(self.layers)
        with synchronized_moe_chunk_plan(self.layers, hidden_states.size(0), hidden_states.device, is_decode_forward=is_decode_moe, synchronized_tokens=sync_tokens):
            for i, decoder_layer in enumerate(self.layers):
                layer_ai = select_attention_inputs_for_layer(inputs, self.kv_cache, i)
                layer_fmha = None if decoder_layer.layer_type == HybridAttentionType.LINEAR else select_fmha_impl_for_layer(fmha_impl, self.kv_cache, i)
                next_layer = self.layers[i + 1] if i + 1 < num_layers else None
                defer_mlp = Qwen3NextDecoderLayer.can_defer_layer_mlp_allreduce(
                    decoder_layer, hidden_states, residual,
                    next_layer.input_layernorm if next_layer is not None else self.norm,
                    next_layer.self_attn if next_layer is not None else None,
                )
                ar_kw = {"pending_allreduce": pending_ar, "defer_mlp_allreduce": defer_mlp} if _is_qwen3_next_decoder_layer(decoder_layer) else {}
                hidden_states, residual = decoder_layer(
                    hidden_states, residual, layer_fmha, kv_cache=self.kv_cache.get_layer_cache(i) if self.kv_cache else None,
                    attention_inputs=layer_ai, attn_meta=attn_meta, **ar_kw,
                )
                pending_ar = defer_mlp
        hidden_states, residual = Qwen3NextDecoderLayer.apply_norm_or_fused_ar(self.norm, hidden_states, residual, pending_ar)
        self.capture_cp_mtp_hidden(hidden_states)
        return PyModelOutputs(hidden_states)
