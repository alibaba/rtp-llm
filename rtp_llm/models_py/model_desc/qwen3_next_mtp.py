from typing import Any, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_reduce_residual_rmsnorm,
)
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
)
from rtp_llm.models_py.modules import (
    AttnImplFactory,
    DenseMLP,
    Embedding,
    LinearFactory,
    RMSNorm,
    RMSResNorm,
)
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    dual_rms_norm_cat_bf16,
)
from rtp_llm.ops import HybridAttentionType, ParallelismConfig
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs, rtp_llm_ops
from rtp_llm.utils.model_weight import W


def _build_eh_proj_linear(
    weights: ModelWeights,
    quant_config: object,
    hw_kernel_config: Any,
):
    fc_w = weights.global_weights[W.multi_tokens_predict_eh_proj]
    if (
        quant_config is not None
        and getattr(quant_config, "get_method", lambda: None)() == "FP8_PER_BLOCK"
        and fc_w.is_cuda
        and fc_w.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and fc_w.dim() == 2
        and fc_w.shape[0] % 128 == 0
        and fc_w.shape[1] % 128 == 0
    ):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.utils.arch import is_sm90

        if is_deep_gemm_e8m0_used():
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                quant_weight_ue8m0_packed,
            )

            # global_weights[W.multi_tokens_predict_eh_proj] has shape [K, N];
            # DeepGEMM UE8M0 expects [N, K].
            q_w, q_s = quant_weight_ue8m0_packed(fc_w.t().contiguous())
            return LinearFactory.create_linear(
                weight=q_w,
                bias=None,
                weight_scales=q_s,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )
        if is_sm90() and has_deep_gemm():
            # fc_w has shape [K, N]; SM90 blockwise FP8 stores [N, K] row-major
            # viewed with shape (K, N) and FP32 scales [N//128, K//128] viewed as (K//128, N//128).
            k_dim, n_dim = int(fc_w.shape[0]), int(fc_w.shape[1])
            w_f32 = fc_w.t().contiguous().to(torch.float32).reshape(
                n_dim // 128, 128, k_dim // 128, 128
            )
            w_scales = (
                w_f32.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / 448.0
            )
            q_w = (
                (w_f32 / w_scales)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .reshape(n_dim, k_dim)
                .contiguous()
            )
            q_s = w_scales.squeeze(3).squeeze(1).contiguous()
            return LinearFactory.create_linear(
                weight=q_w.reshape(k_dim, n_dim),
                bias=None,
                weight_scales=q_s.reshape(k_dim // 128, n_dim // 128),
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )
    return LinearFactory.create_linear_from_weights(
        weights.global_weights,
        W.multi_tokens_predict_eh_proj,
        hw_kernel_config=hw_kernel_config,
    )


class Qwen3NextMTPModel(CpMtpHiddenHandoff, GptModelBase):
    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self.embed_tokens = Embedding(
            model_config, parallelism_config, weights.get_global_weight(W.embedding)
        )
        self.pre_fc_norm_embedding = RMSNorm(
            weights.global_weights[W.multi_tokens_predict_enorm],
            eps=model_config.layernorm_eps,
        )
        self.pre_fc_norm_hidden = RMSNorm(
            weights.global_weights[W.multi_tokens_predict_hnorm],
            eps=model_config.layernorm_eps,
        )
        self.fc = _build_eh_proj_linear(
            weights,
            quant_config=model_config.quant_config,
            hw_kernel_config=py_hw_kernel_config,
        )
        # Get enable_cuda_graph from py_hw_kernel_config
        enable_cuda_graph = (
            py_hw_kernel_config.enable_cuda_graph
            if py_hw_kernel_config is not None
            else False
        )
        self.layers = nn.ModuleList(
            [
                Qwen3NextDecoderLayer(
                    model_config,
                    parallelism_config,
                    weights.weights[idx],
                    idx,
                    moe_config,
                    max_generate_batch_size,
                    enable_cuda_graph,
                    hw_kernel_config=py_hw_kernel_config,
                )
                for idx in range(self.layer_num)
            ]
        )
        self.norm = RMSResNorm(
            weights.get_global_weight(W.final_ln_gamma), eps=model_config.layernorm_eps
        )

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        """Capture MTP draft prefill buckets with exact request count so FMHA uses MultiCtasKv."""
        return True

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        if self.kv_cache is None:
            return None
        full_attention_layers = (
            layer_idx
            for layer_idx, layer in enumerate(self.layers)
            if layer.layer_type != HybridAttentionType.LINEAR
        )
        return get_group_tags_for_layers(self.kv_cache, full_attention_layers)

    def _try_fused_draft_embed_dual_norm_fc(
        self,
        input_ids: torch.Tensor,
        last_hidden_states: torch.Tensor,
        text_tokens_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if torch.version.hip is not None:
            return None
        fused_op = getattr(rtp_llm_ops, "draft_embed_dual_norm_ue8m0_quant", None)
        if fused_op is None:
            return None
        if (
            not isinstance(self.embed_tokens, Embedding)
            or getattr(self.embed_tokens, "tp_size", 1) != 1
            or not isinstance(self.pre_fc_norm_embedding, RMSNorm)
            or not isinstance(self.pre_fc_norm_hidden, RMSNorm)
            or self.pre_fc_norm_embedding.variance_epsilon
            != self.pre_fc_norm_hidden.variance_epsilon
        ):
            return None
        supports_ue8m0 = getattr(self.fc, "supports_forward_quantized_ue8m0", None)
        supports_fp32 = getattr(self.fc, "supports_forward_quantized_fp32", None)
        forward_q = getattr(self.fc, "forward_quantized", None)
        if (
            not callable(forward_q)
            or last_hidden_states.ndim != 2
            or last_hidden_states.dtype != torch.bfloat16
            or not last_hidden_states.is_cuda
            or not input_ids.is_cuda
            or input_ids.ndim != 1
            or input_ids.stride(0) != 1
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.shape[0] != last_hidden_states.shape[0]
        ):
            return None
        m, k = last_hidden_states.shape
        if m <= 0 or k % 128 != 0 or k > 8192:
            return None
        if callable(supports_ue8m0) and supports_ue8m0(m, 2 * k):
            use_ue8m0 = True
        elif callable(supports_fp32) and supports_fp32(m, 2 * k):
            use_ue8m0 = False
        else:
            return None
        if (
            last_hidden_states.stride(1) != 1
            or last_hidden_states.stride(0) % 8 != 0
            or last_hidden_states.data_ptr() % 16 != 0
        ):
            return None
        embed_w = self.embed_tokens.weight.data
        e_norm_w = self.pre_fc_norm_embedding.weight.data
        h_norm_w = self.pre_fc_norm_hidden.weight.data
        if (
            not embed_w.is_cuda
            or embed_w.dtype != torch.bfloat16
            or embed_w.ndim != 2
            or embed_w.shape[1] != k
            or embed_w.stride(1) != 1
            or embed_w.stride(0) % 8 != 0
            or embed_w.data_ptr() % 16 != 0
            or not e_norm_w.is_cuda
            or e_norm_w.dtype != torch.bfloat16
            or e_norm_w.shape != (k,)
            or e_norm_w.stride(0) != 1
            or e_norm_w.data_ptr() % 16 != 0
            or not h_norm_w.is_cuda
            or h_norm_w.dtype != torch.bfloat16
            or h_norm_w.shape != (k,)
            or h_norm_w.stride(0) != 1
            or h_norm_w.data_ptr() % 16 != 0
        ):
            return None
        if text_tokens_mask is not None and text_tokens_mask.numel() > 0:
            if (
                not text_tokens_mask.is_cuda
                or text_tokens_mask.ndim != 1
                or text_tokens_mask.shape[0] != m
                or text_tokens_mask.stride(0) != 1
                or text_tokens_mask.dtype != torch.int32
            ):
                return None
        fused_kwargs = dict(
            eps=float(self.pre_fc_norm_embedding.variance_epsilon),
            plus_one=False,
        )
        if not use_ue8m0:
            fused_kwargs["scale_ue8m0"] = False
        cat_fp8, cat_scales = fused_op(
            input_ids,
            embed_w,
            last_hidden_states,
            e_norm_w,
            h_norm_w,
            text_tokens_mask,
            **fused_kwargs,
        )
        return forward_q(cat_fp8, cat_scales)

    def forward_final_norm_quantized_ue8m0(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        return_bf16: bool = True,
    ) -> Optional[tuple[torch.Tensor, ...]]:
        """Run final RMSResNorm fused with UE8M0 quantization on 128-aligned hidden states."""
        if (
            self.norm is None
            or not callable(getattr(self.norm, "forward_quantized_ue8m0", None))
            or hidden_states.ndim != 2
            or hidden_states.shape[0] <= 0
            or hidden_states.shape[1] % 128 != 0
        ):
            return None
        return self.norm.forward_quantized_ue8m0(
            hidden_states, residual, return_bf16=return_bf16
        )

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        input_ids: torch.Tensor = inputs.input_ids
        # MM-expanded input_ids carry feature hashes (not token ids) at image
        # positions (MultimodalProcessor.cc fills them for cache keying). The
        # unmasked embedding gather would read those hashes as token ids and
        # go out of bounds (embedding_kernels.cu illegal memory access). Pass
        # text_tokens_mask so the masked kernel skips the gather at image
        # positions, exactly like the main model's word_embedding does.
        text_tokens_mask = inputs.embedding_inputs.text_tokens_mask
        last_hidden_states = inputs.input_hiddens
        hidden_states = self._try_fused_draft_embed_dual_norm_fc(
            input_ids, last_hidden_states, text_tokens_mask
        )
        if hidden_states is None:
            inputs_embeds = self.embed_tokens(input_ids, None, None, text_tokens_mask)
            cat_hidden_states = None
            if (
                torch.version.hip is None
                and isinstance(self.pre_fc_norm_embedding, RMSNorm)
                and isinstance(self.pre_fc_norm_hidden, RMSNorm)
                and self.pre_fc_norm_embedding.variance_epsilon
                == self.pre_fc_norm_hidden.variance_epsilon
            ):
                cat_hidden_states = dual_rms_norm_cat_bf16(
                    inputs_embeds,
                    last_hidden_states,
                    self.pre_fc_norm_embedding.weight.data,
                    self.pre_fc_norm_hidden.weight.data,
                    self.pre_fc_norm_embedding.variance_epsilon,
                )
            if cat_hidden_states is None:
                e_norm = self.pre_fc_norm_embedding(inputs_embeds)
                h_norm = self.pre_fc_norm_hidden(last_hidden_states)
                cat_hidden_states = torch.cat([e_norm, h_norm], -1)
            hidden_states = self.fc(cat_hidden_states)

        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)

        residual = (
            None
            if (
                self.layers
                and type(self.layers[0]) is Qwen3NextDecoderLayer
                and callable(
                    getattr(
                        self.layers[0].input_layernorm,
                        "forward_quantized_ue8m0",
                        None,
                    )
                )
            )
            else torch.zeros_like(hidden_states)
        )
        attn_meta = (
            Qwen3NextMetadata(is_cuda_graph=_is_cuda_graph_forward(inputs, fmha_impl))
            if self.layers
            else None
        )
        pending_ar = False
        num_layers = len(self.layers)
        for i, decoder_layer in enumerate(self.layers):
            layer_attention_inputs = select_attention_inputs_for_layer(
                inputs, self.kv_cache, i
            )
            layer_fmha_impl = (
                None
                if decoder_layer.layer_type == HybridAttentionType.LINEAR
                else select_fmha_impl_for_layer(fmha_impl, self.kv_cache, i)
            )
            if i + 1 < num_layers:
                next_layer = self.layers[i + 1]
                next_norm = next_layer.input_layernorm
                next_consumer = next_layer.self_attn
            else:
                next_norm = self.norm
                next_consumer = None
            defer_mlp = Qwen3NextDecoderLayer.can_defer_layer_mlp_allreduce(
                decoder_layer,
                hidden_states,
                residual,
                next_norm,
                next_consumer,
            )
            hidden_states, residual = decoder_layer(
                hidden_states,
                residual,
                layer_fmha_impl,
                kv_cache=self.kv_cache.get_layer_cache(i) if self.kv_cache else None,
                attention_inputs=layer_attention_inputs,
                attn_meta=attn_meta,
                pending_allreduce=pending_ar,
                defer_mlp_allreduce=defer_mlp,
            )
            pending_ar = defer_mlp
        hidden_states, residual = Qwen3NextDecoderLayer.apply_norm_or_fused_ar(
            self.norm, hidden_states, residual, pending_ar
        )
        self.capture_cp_mtp_hidden(hidden_states)
        return PyModelOutputs(hidden_states)
