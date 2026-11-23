"""K3 projections over RTP's MLA and paged KDA implementations."""

from functools import lru_cache

import torch
from torch import nn

from rtp_llm.models.kimi_k3.kimi_k3_weight import KimiK3WeightNames as K3W
from rtp_llm.models_py.distributed.collective_torch import (
    Fp8Activation,
    Group,
    all_gather,
)
from rtp_llm.models_py.distributed.collective_torch import (
    reduce_scatter_bf16 as reduce_scatter,
)
from rtp_llm.models_py.modules import KdaAttention, KdaDecode, RMSNorm
from rtp_llm.models_py.modules.factory.attention.kda_impl import (
    KdaMetadata,
    KdaPagedPrefill,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.kimi_k3.projection import create_kimi_projection
from rtp_llm.models_py.triton_kernels.common.activation import gate_sigmoid_mul
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    FusedRMSNormGated,
    fused_q_kv_rmsnorm,
)
from rtp_llm.models_py.utils.module_profiler import profile_scope
from rtp_llm.ops import RoleType
from rtp_llm.ops.compute_ops import PyAttentionInputs
from rtp_llm.utils.model_weight import W


class _KimiK3AttentionQuantization:
    _decode_nvfp4_ag = None
    decode_head_gate_columns: int = 0

    def set_fp8_input_collective(self, collective) -> None:
        self._fp8_input_collective = collective

    def forward_with_residual(
        self,
        hidden,
        anchors,
        fmha,
        cache,
        attention_inputs,
        metadata,
        *,
        residual,
        norm,
        layer_index: int,
        num_blocks: int,
        block_write_idx: int,
        delta,
        shared_delta,
    ):
        """Produce and consume the residual activation in the attention's layout."""
        fp8_ag = self._fp8_input_collective
        produce_fp8 = (
            fp8_ag is not None
            and fp8_ag.enable_ag
            and self.supports_fp8_activation
            and hidden.is_cuda
            and hidden.shape[0] >= 4096
            and attention_inputs.is_prefill
            and not metadata.is_target_verify
            and not attention_inputs.is_draft_extend
            and fp8_ag.eligible_ag(hidden, attention_inputs, metadata)
        )
        natural_fp8, natural_nvfp4 = self.natural_residual_formats(
            hidden, attention_inputs, metadata
        )
        decode_nvfp4 = self.uses_decode_nvfp4_ag(
            hidden.shape[0], attention_inputs, metadata
        )
        produce_fp4 = (
            (decode_nvfp4 or self.eligible_nvfp4_ag(hidden, attention_inputs, metadata))
            and hidden.shape[1] == 7168
            and torch.cuda.get_device_capability(hidden.device)[0] == 10
        )
        residual_scope = (
            "attention_residual_nvfp4"
            if produce_fp4 or natural_nvfp4
            else "attention_residual"
        )
        with profile_scope(f"RTP::layers.{layer_index}.{residual_scope}"):
            residual_forward = residual.forward_fp8 if produce_fp8 else residual
            attn_input = residual_forward(
                hidden,
                anchors,
                delta=delta,
                shared_delta=shared_delta,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                output_norm_weight=norm.weight,
                output_norm_eps=norm.variance_epsilon,
                metadata=metadata,
                **({"also_quantize": True} if natural_fp8 else {}),
                **(
                    {"quantize_nvfp4": True, "split_nvfp4_quant": not decode_nvfp4}
                    if produce_fp4 or natural_nvfp4
                    else {}
                ),
                **({"rowwise_nvfp4": True} if produce_fp4 else {}),
                **(
                    {"decode_head_gate_columns": self.decode_head_gate_columns}
                    if decode_nvfp4 and self.decode_head_gate_columns
                    else {}
                ),
            )
            if natural_nvfp4:
                attn_input, encoded, packed = attn_input
            elif natural_fp8:
                attn_input, encoded = attn_input
        with profile_scope(f"RTP::layers.{layer_index}.attention"):
            return self(
                attn_input,
                fmha,
                cache,
                attention_inputs,
                metadata,
                **({"natural_fp8": encoded} if natural_fp8 else {}),
                **({"natural_nvfp4": packed} if natural_nvfp4 else {}),
            )

    def natural_residual_formats(
        self, hidden: torch.Tensor, inputs: PyAttentionInputs, metadata: KdaMetadata
    ) -> tuple[bool, bool]:
        return False, False

    def eligible_nvfp4_ag(
        self,
        hidden: torch.Tensor,
        attention_inputs: PyAttentionInputs,
        metadata: KdaMetadata,
    ) -> bool:
        return False

    def uses_decode_nvfp4_ag(
        self, rows: int, inputs: PyAttentionInputs, metadata: KdaMetadata
    ) -> bool:
        return (
            self._decode_nvfp4_ag is not None
            and (metadata.is_target_verify or not inputs.is_prefill)
            and not inputs.is_draft_extend
            and rows > 0
        )


class KimiK3KDA(KdaAttention, _KimiK3AttentionQuantization):
    """Bind K3 weights and cache policy to the shared packed KDA pipeline."""

    def __init__(self, config, parallelism, weights, hardware=None):
        cfg = config.linear_attention_config
        runtime = config.k3_runtime_config
        if not runtime.kda_use_full_rank_gate:
            raise ValueError("K3 requires a full-rank output gate")
        projections = []
        for weight_key, scale_key in (
            (K3W.KDA_INPUT, K3W.KDA_INPUT_S),
            (W.linear_attn_f_b_w, K3W.KDA_FORGET_S),
            (W.linear_attn_out_w, W.linear_attn_out_s),
        ):
            projections.append(
                create_kimi_projection(config, weights, weight_key, scale_key, hardware)
            )
        input_projection, forget_projection, output_projection = projections
        if runtime.dsa is not None:
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.bf16_comm_fusion import (
                prepare_bf16_projection,
            )

            for projection, key, alignment in (
                (input_projection, K3W.KDA_INPUT, 128),
                (output_projection, W.linear_attn_out_w, 1),
            ):
                if (
                    isinstance(projection, CudaF16Linear)
                    and projection.weight.dtype == torch.bfloat16
                ):
                    prepare_bf16_projection(projection, alignment=alignment)
                    weights[key] = projection.weight.T
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
            CudaFp8GEMMLinear,
        )

        fp8_output = weights[W.linear_attn_out_w].dtype == torch.float8_e4m3fn
        if fp8_output and (
            not isinstance(output_projection, CudaFp8GEMMLinear)
            or not output_projection.scale_ue8m0
        ):
            raise ValueError(
                "FP8 KDA output requires grouped E4M3 GEMM with UE8M0 scales"
            )
        forget_weight = weights[W.linear_attn_f_b_w]
        fa_width = (
            forget_projection.hidden_size
            if forget_weight.dtype == torch.uint8
            else forget_weight.shape[
                1 if forget_weight.dtype == torch.float8_e4m3fn else 0
            ]
        )
        strided_fp8_forget = (
            fa_width == 128
            and isinstance(forget_projection, CudaFp8GEMMLinear)
            and forget_projection.scale_ue8m0
        )
        if weights[K3W.KDA_INPUT].dtype == torch.uint8:
            local_heads = cfg.linear_num_value_heads // parallelism.tp_size
            expected = (
                4 * local_heads * cfg.linear_value_head_dim + fa_width + local_heads
            )
            if input_projection.logical_output_size != expected:
                raise ValueError(
                    "NVFP4 KDA fused F_a width does not match the forget projection"
                )
        prefill = KdaPagedPrefill(
            cfg,
            parallelism,
            weights,
            use_paged_conv=True,
        )
        decode = KdaDecode(cfg, parallelism, weights)
        # K3 keeps BF16 convolution storage and FP32 recurrent checkpoints.
        prefill.gate_lower_bound = runtime.kda_gate_lower_bound
        decode.gate_lower_bound = runtime.kda_gate_lower_bound
        super().__init__(
            input_projection=input_projection,
            forget_projection=forget_projection,
            output_projection=output_projection,
            fa_width=fa_width,
            norm=FusedRMSNormGated(
                weights[W.linear_attn_norm_w], eps=config.layernorm_eps
            ),
            prefill=prefill,
            decode=decode,
            fp8_output_norm=fp8_output,
            strided_fp8_forget=(
                strided_fp8_forget and parallelism.role_type == RoleType.DECODE
            ),
            strided_fp8_prefill_forget=strided_fp8_forget,
            ag_local_fp8_overlap=isinstance(input_projection, CudaFp8GEMMLinear),
            nvfp4_prefill_ag=getattr(input_projection, "dynamic_input_scale", False),
        )
        if (
            isinstance(forget_projection, CudaF16Linear)
            and torch.version.cuda is not None
            and int(torch.version.cuda.split(".", 1)[0]) >= 13
            and forget_projection.bias is None
            and forget_projection.weight.is_cuda
            and forget_projection.weight.dtype == torch.bfloat16
            and fa_width == self.dim == 128
            and not fp8_output
            and forget_projection.weight.shape == (self.width, 128)
            and decode.gate_lower_bound is not None
            and decode.gate_lower_bound < 0
            and decode.linear_conv_kernel_dim == 4
            and decode.conv_weights.dtype in (torch.bfloat16, torch.float32)
            and torch.cuda.get_device_capability(forget_projection.weight.device)[0] == 10
        ):
            from rtp_llm.models_py.triton_kernels.k3_native_verify import K3NativeVerify

            self._native_target_verify = K3NativeVerify(
                decode, forget_projection.weight, self.norm
            )


@lru_cache(None)
def _mla_aux_stream(device):
    return torch.cuda.Stream(device=device)


class KimiK3MLA(nn.Module, _KimiK3AttentionQuantization):
    supports_fp8_activation = True

    def __init__(self, config, parallelism, weights, layer_idx, hardware=None):
        super().__init__()
        self._fp8_collective = None
        self._fp8_input_collective = None
        self._bf16_collective = None
        self._mtp_bf16_collectives = None
        cfg = config.attn_config
        if (
            not config.k3_runtime_config.mla_use_nope
            or not config.k3_runtime_config.mla_use_output_gate
        ):
            raise ValueError("K3 requires NoPE MLA with its output gate")
        self.tp_size = parallelism.tp_size
        self.tp_rank = parallelism.tp_rank
        self.heads = cfg.head_num // self.tp_size
        self.query_heads = (
            cfg.head_num if parallelism.role_type == RoleType.DECODE else self.heads
        )
        self.q_rank, self.kv_rank = cfg.q_lora_rank, cfg.kv_lora_rank
        self.suffix_dim = (
            cfg.rope_head_dim
        )  # Physical suffix remains present under NoPE.
        self.q_dim = cfg.nope_head_dim + cfg.rope_head_dim
        self.v_dim = cfg.v_head_dim
        self.layer_idx = layer_idx
        projections = []
        for weight_key, scale_key in (
            (W.mla_fusedqkrope_w, W.mla_fusedqkrope_s),
            (W.mla_q_b_w, W.mla_q_b_s),
            (W.attn_o_w, W.attn_o_s),
        ):
            projections.append(
                create_kimi_projection(config, weights, weight_key, scale_key, hardware)
            )
        self.input, self.q_b, self.output = projections
        self.q_norm = RMSNorm(weights[W.mla_q_a_ln_gamma], config.layernorm_eps)
        self.kv_norm = RMSNorm(weights[W.mla_kv_a_ln_gamma], config.layernorm_eps)
        self._fp8_output_gate = False
        if (
            weights[W.attn_o_w].is_cuda
            and weights[W.attn_o_w].dtype == torch.float8_e4m3fn
        ):
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
                CudaFp8GEMMLinear,
            )

            self._fp8_output_gate = (
                isinstance(self.output, CudaFp8GEMMLinear) and self.output.scale_ue8m0
            )
        self._gate_stream = None
        weight = weights[W.mla_fusedqkrope_w]
        if (
            isinstance(self.input, CudaF16Linear)
            and isinstance(self.q_b, CudaF16Linear)
            and isinstance(self.output, CudaF16Linear)
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(weight.device) in ((10, 3), (10, 7))
            and (
                self.q_rank + self.kv_rank + self.suffix_dim,
                self.heads * self.v_dim,
                weight.shape[0],
            )
            == (2112, 1536, 7168)
        ):
            # One allocation supports fused prefill and contiguous split views.
            self.input.weight = self.input.weight.contiguous()
            # Keep ModelWeights on the repacked storage with its logical layout.
            weights[W.mla_fusedqkrope_w] = self.input.weight.t()
            qkv_rows = self.q_rank + self.kv_rank + self.suffix_dim
            self.qkv_input = CudaF16Linear(self.input.weight[:qkv_rows].t())
            self.gate_input = CudaF16Linear(self.input.weight[qkv_rows:].t())
            self.q_b = CudaF16Linear(weights[W.mla_q_b_w])
            self._gate_stream = _mla_aux_stream(weight.device)
            self._gate_start = torch.cuda.Event()
            self._gate_done = torch.cuda.Event()

    def _attend(self, qkv, fmha, cache):
        q, kv = qkv.split([self.q_rank, self.kv_rank + self.suffix_dim], dim=-1)
        latent, suffix = kv.split([self.kv_rank, self.suffix_dim], dim=-1)
        with profile_scope("RTP::attention.mla.qkv_norm"):
            if q.is_cuda:
                q, latent = fused_q_kv_rmsnorm(
                    q,
                    latent,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    self.q_norm.variance_epsilon,
                )
            else:
                q, latent = self.q_norm(q.contiguous()), self.kv_norm(
                    latent.contiguous()
                )
        with profile_scope("RTP::attention.mla.q_proj"):
            q = self.q_b(q).reshape(-1, self.query_heads, self.q_dim)
        with profile_scope("RTP::attention.mla.core"):
            output = fmha.forward(q, latent, suffix, cache, self.layer_idx, None)
        if output is None:
            raise RuntimeError("K3 MLA backend returned no attention output")
        return output.reshape(-1, self.heads * self.v_dim)

    def forward(self, hidden, fmha, cache, attention_inputs=None, metadata=None):
        fp8_ag = self._fp8_input_collective or self._fp8_collective
        use_fused_ag = fp8_ag is not None and fp8_ag.eligible_ag(
            hidden, attention_inputs, metadata
        )
        if isinstance(hidden, Fp8Activation) and not use_fused_ag:
            raise RuntimeError("prequantized FP8 input requires the FP8 AG/GEMM path")
        if use_fused_ag:
            with profile_scope("RTP::attention.fp8_ag_gemm"):
                fused_input = fp8_ag.all_gather_gemm(hidden, self.input)
            full_hidden = None
        elif self._bf16_collective is not None and self._bf16_collective.eligible(
            hidden.shape[0],
            attention_inputs,
            metadata,
        ):
            with profile_scope("RTP::attention.bf16_ag_gemm"):
                fused_input = self._bf16_collective.all_gather_gemm(hidden, self.input)
            full_hidden = None
            use_fused_ag = True
        else:
            with profile_scope("RTP::attention.input_all_gather"):
                full_hidden = (
                    self._mtp_bf16_collectives.all_gather(hidden)
                    if self._mtp_bf16_collectives is not None
                    else all_gather(hidden, Group.TP) if self.tp_size > 1 else hidden
                )
        qkv_rows = self.q_rank + self.kv_rank + self.suffix_dim
        if (
            full_hidden is not None
            and self._gate_stream is not None
            and full_hidden.shape[0] < 512
        ):
            # Native event fork/join: attention on current stream, gate on aux.
            self._gate_start.record()
            with profile_scope("RTP::attention.mla.qkv_input_proj"):
                qkv = self.qkv_input(full_hidden)
            output = self._attend(qkv, fmha, cache)
            with torch.cuda.stream(self._gate_stream):
                self._gate_start.wait()
                with profile_scope("RTP::attention.mla.gate_input_proj"):
                    gate = self.gate_input(full_hidden)
                self._gate_done.record()
            self._gate_done.wait()
        else:
            with profile_scope("RTP::attention.mla.qkv_gate_input_proj"):
                qkv, gate = (
                    fused_input if use_fused_ag else self.input(full_hidden)
                ).split([qkv_rows, self.heads * self.v_dim], dim=-1)
            # The projected tensors no longer depend on the gathered input.
            # Release it before MLA expands a historical KV chunk, as the
            # feat/k3_dev projection path does before entering attention.
            del full_hidden
            if use_fused_ag:
                del fused_input
            output = self._attend(qkv, fmha, cache)
        with profile_scope("RTP::attention.mla.output_gate_quant"):
            valid_mask = attention_inputs.valid_token_mask
            if valid_mask is not None:
                output = torch.where(valid_mask[:, None], output, 0)
                gate = torch.where(valid_mask[:, None], gate, 0)
            if self._fp8_output_gate:
                from rtp_llm.models_py.triton_kernels.common.activation import (
                    sigmoid_mul_per_token_group_quant_fp8,
                )

                values, scales = sigmoid_mul_per_token_group_quant_fp8(output, gate)
            else:
                output = (
                    gate_sigmoid_mul(output, gate)
                    if output.is_cuda
                    else output * gate.sigmoid()
                )
        use_fused_rs = (
            self._fp8_collective is not None
            and self._fp8_collective.eligible_rs(
                values.shape[0] if self._fp8_output_gate else 0,
                attention_inputs,
                metadata,
                self._fp8_output_gate,
            )
        )
        if use_fused_rs:
            with profile_scope("RTP::attention.fp8_gemm_rs"):
                return self._fp8_collective.gemm_reduce_scatter(
                    values, scales, self.output
                )
        if self._bf16_collective is not None and self._bf16_collective.eligible(
            output.shape[0],
            attention_inputs,
            metadata,
            gathered=True,
        ):
            with profile_scope("RTP::attention.bf16_gemm_rs"):
                return self._bf16_collective.gemm_reduce_scatter(output, self.output)
        with profile_scope("RTP::attention.mla.output_proj"):
            output = (
                self.output.forward_quantized(values, scales)
                if self._fp8_output_gate
                else self.output(output)
            )
        with profile_scope("RTP::attention.output_reduce_scatter"):
            return (
                self._mtp_bf16_collectives.reduce_scatter(output)
                if self._mtp_bf16_collectives is not None
                else reduce_scatter(output, Group.TP) if self.tp_size > 1 else output
            )
