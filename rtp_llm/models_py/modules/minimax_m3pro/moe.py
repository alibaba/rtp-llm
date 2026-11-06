"""Prepacked NVFP4 routed experts for MiniMax-M3Pro."""

from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.distributed as dist

from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    FusedMoe,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_base import (
    Fp8Fp4ExecutorBase,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    _activate_mega_moe_rank_nvcc_tmpdir,
    _get_validated_world_ep_group,
    _mega_output_capacity,
    _restore_tmpdir,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.fp8_fp4_router import (
    MegaMoeRouter,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
    _get_or_create_mega_output,
)
from rtp_llm.models_py.modules.minimax_m3pro.dense_mlp import M3ProDenseMLP
from rtp_llm.models_py.modules.minimax_m3pro.moe_pack import pack_m3pro_nvfp4_inputs
from rtp_llm.utils.model_weight import W
from rtp_llm.utils.warmup import model_warm_up_enabled

_NVFP4_BUFFERS = {}
_NVFP4_PARTIAL_OUTPUTS = {}
_NVFP4_WARMED_KEYS = set()
_M3PRO_MOE_PARTS = 2


@dataclass(frozen=True)
class M3ProPrefillChunkPlan:
    capacity: int
    chunks: int


PREFILL_CHUNK_PLAN: ContextVar[M3ProPrefillChunkPlan | None] = ContextVar(
    "m3pro_prefill_chunk_plan", default=None
)


def prepare_m3pro_prefill_chunks(layers, local_rows: int, device):
    executors = [
        layer.mlp.fused_moe.fused_experts
        for layer in layers
        if isinstance(getattr(layer, "mlp", None), M3ProMoeLayer)
    ]
    if not executors:
        return None
    capacity = int(executors[0].cfg.max_tokens_per_rank)
    if (
        capacity < 1
        or capacity > 16384
        or any(
            int(executor.cfg.max_tokens_per_rank) != capacity for executor in executors
        )
    ):
        raise ValueError("M3Pro Prefill requires equal MoE chunk capacity <=16384")
    group = _get_validated_world_ep_group(executors[0].cfg, dist)
    local_chunks = max(1, (local_rows + capacity - 1) // capacity)
    agreement = torch.tensor(
        [local_chunks, capacity, -capacity], dtype=torch.int64, device=device
    )
    dist.all_reduce(agreement, op=dist.ReduceOp.MAX, group=group)
    chunks, maximum, negative_minimum = agreement.tolist()
    if maximum != -negative_minimum:
        raise ValueError("M3Pro Prefill MoE capacity differs across EP ranks")
    return M3ProPrefillChunkPlan(capacity, chunks)


def _run_prefill_chunks(hidden, weights, ids, forward, plan):
    rows = hidden.shape[0]
    if rows > plan.capacity * plan.chunks:
        raise ValueError("M3Pro Prefill rows exceed the agreed MoE chunk plan")
    if plan.chunks == 1 and rows:
        return forward(hidden, weights, ids)
    output = torch.empty_like(hidden)
    dummy = None
    for chunk in range(plan.chunks):
        start = chunk * plan.capacity
        end = min(start + plan.capacity, rows)
        if start < rows:
            output[start:end].copy_(
                forward(hidden[start:end], weights[start:end], ids[start:end])
            )
        else:
            if dummy is None:
                dummy = (
                    hidden.new_zeros((1, hidden.shape[1])),
                    weights.new_zeros((1, weights.shape[1])),
                    torch.arange(
                        weights.shape[1], dtype=ids.dtype, device=ids.device
                    ).unsqueeze(0),
                )
            forward(*dummy)
    return output


def _nvfp4_buffer(config, intermediate_hidden: int, device: torch.device):
    import deep_gemm

    device = torch.device(device)
    group = _get_validated_world_ep_group(config, dist)
    key = (
        device,
        id(group),
        config.n_routed_experts,
        config.max_tokens_per_rank,
        config.n_activated_experts,
        config.dim,
        intermediate_hidden,
    )
    buffer = _NVFP4_BUFFERS.get(key)
    if buffer is None:
        with torch.cuda.device(device):
            buffer = deep_gemm.get_symm_buffer_for_mega_moe_nvfp4(
                group=group,
                num_experts=config.n_routed_experts,
                num_max_tokens_per_rank=max(config.max_tokens_per_rank, 1),
                num_topk=config.n_activated_experts,
                hidden=config.dim,
                intermediate_hidden=intermediate_hidden,
                activation="swiglu_oai",
            )
        _NVFP4_BUFFERS[key] = buffer
    return buffer


def _get_or_create_partial_output(capacity, hidden, dtype, device):
    key = (device, hidden, dtype)
    output = _NVFP4_PARTIAL_OUTPUTS.get(key)
    if output is None or output.shape[0] < capacity:
        output = torch.empty((max(capacity, 1), hidden), dtype=dtype, device=device)
        _NVFP4_PARTIAL_OUTPUTS[key] = output
    return output


def _nvfp4_warmup_token_counts(config, num_sms, intermediate_hidden):
    import deep_gemm

    counts = []
    previous = None
    local_experts = config.n_local_experts
    for tokens in range(1, config.max_tokens_per_rank + 1):
        block_m = deep_gemm.get_block_m_for_mega_moe_nvfp4(
            config.ep_size,
            config.n_routed_experts,
            config.max_tokens_per_rank,
            tokens,
            config.n_activated_experts,
        )
        expected = tokens * config.n_activated_experts / local_experts
        if expected < 1:
            wave = local_experts
        else:
            m_blocks = math.ceil(math.ceil(expected) / block_m)
            n_blocks = 2 * intermediate_hidden // 128
            imbalance = 3 if block_m == 192 else 6
            wave = min(
                local_experts, math.ceil(imbalance * num_sms / (m_blocks * n_blocks))
            )
            if block_m == 192:
                wave = max(wave, min(4, local_experts))
            while wave < local_experts and local_experts % wave:
                wave += 1
        signature = (block_m, wave)
        if signature != previous:
            counts.append(tokens)
            previous = signature
    return counts


def _pack_weight_scales(scale: torch.Tensor, experts: int, rows: int, cols: int):
    import deep_gemm

    expected = (experts, rows, cols // 16)
    if scale.dtype != torch.float8_e4m3fn or tuple(scale.shape) != expected:
        raise ValueError(f"M3Pro NVFP4 scale requires E4M3 {expected}")
    return deep_gemm.transform_sf_into_required_layout(
        scale.contiguous().view(torch.int32), rows, cols, (1, 16), experts
    )


def reorder_m3pro_nvfp4_checkpoint(w13, s13, g13, g2, input_g13, input_g2):
    """Convert RTP [up|gate] stacks and inverse scales to DeepGEMM order."""
    up_weight, gate_weight = w13.chunk(2, dim=1)
    up_scale, gate_scale = s13.chunk(2, dim=1)
    inverse_gsf = torch.stack((g13[:, 1], g13[:, 0]), dim=1)
    for name, value in (
        ("L1 weight global scale", inverse_gsf),
        ("L2 weight global scale", g2),
    ):
        if not bool(torch.isfinite(value).all()) or bool((value <= 0).any()):
            raise ValueError(f"M3Pro {name} must be positive finite")
    for name, value in (("L1", input_g13), ("L2", input_g2)):
        if not bool(torch.isfinite(value).all()) or not bool((value == 1.0).all()):
            raise ValueError(
                f"M3Pro {name} input global scale is unsupported unless exactly 1"
            )
    return (
        torch.cat((gate_weight, up_weight), dim=1).contiguous(),
        torch.cat((gate_scale, up_scale), dim=1).contiguous(),
        inverse_gsf.reciprocal().contiguous(),
        g2.reciprocal().contiguous(),
    )


class M3ProNVFP4MegaExecutor(Fp8Fp4ExecutorBase):
    execute_empty_inputs = True

    def setup_weights(self, weights):
        import deep_gemm

        cfg = self.cfg
        if cfg.max_tokens_per_rank < 1 or cfg.max_tokens_per_rank > 16384:
            raise ValueError("M3Pro MegaMoE requires Prefill chunking to 16384 rows")
        if cfg.ep_size <= 1 or cfg.world_size != cfg.ep_size:
            raise ValueError("M3Pro MegaMoE requires EP=WORLD>1")
        if (
            cfg.dim != 7168
            or cfg.moe_inter_dim != 5120
            or cfg.n_routed_experts != 384
            or cfg.n_activated_experts != 4
        ):
            raise ValueError("M3Pro MegaMoE geometry does not match the checkpoint")
        experts, hidden, intermediate = (
            cfg.n_local_experts,
            cfg.dim,
            cfg.moe_inter_dim,
        )
        tensors = {
            "w13": (
                weights[W.moe_w1],
                torch.int8,
                (experts, 2 * intermediate, hidden // 2),
            ),
            "s13": (
                weights[W.moe_s1],
                torch.float8_e4m3fn,
                (experts, 2 * intermediate, hidden // 16),
            ),
            "g13": (weights[W.moe_w1_s2], torch.float32, (experts, 2)),
            "i13": (weights[W.moe_w1_i_s], torch.float32, (experts, 2)),
            "w2": (weights[W.moe_w2], torch.int8, (experts, hidden, intermediate // 2)),
            "s2": (
                weights[W.moe_s2],
                torch.float8_e4m3fn,
                (experts, hidden, intermediate // 16),
            ),
            "g2": (weights[W.moe_w2_s2], torch.float32, (experts,)),
            "i2": (weights[W.moe_w2_i_s], torch.float32, (experts,)),
        }
        for name, (tensor, dtype, shape) in tensors.items():
            if tensor.dtype != dtype or tuple(tensor.shape) != shape:
                raise ValueError(f"M3Pro NVFP4 {name} requires {dtype} {shape}")
        first_device = tensors["w13"][0].device
        if any(tensor.device != first_device for tensor, _, _ in tensors.values()):
            raise ValueError("M3Pro routed weights must share a device")
        gate_up_w, gate_up_s, l1_gsf, l2_gsf = reorder_m3pro_nvfp4_checkpoint(
            tensors["w13"][0],
            tensors["s13"][0],
            tensors["g13"][0],
            tensors["g2"][0],
            tensors["i13"][0],
            tensors["i2"][0],
        )
        part_intermediate = intermediate // _M3PRO_MOE_PARTS
        gate_w, up_w = gate_up_w.chunk(2, dim=1)
        gate_s, up_s = gate_up_s.chunk(2, dim=1)
        self.l1_weights = []
        self.l2_weights = []
        with torch.cuda.device(first_device):
            for part in range(_M3PRO_MOE_PARTS):
                start = part * part_intermediate
                end = start + part_intermediate
                part_w13 = torch.cat(
                    (gate_w[:, start:end], up_w[:, start:end]), dim=1
                ).contiguous()
                part_s13 = torch.cat(
                    (gate_s[:, start:end], up_s[:, start:end]), dim=1
                ).contiguous()
                packed_s13 = _pack_weight_scales(
                    part_s13, experts, 2 * part_intermediate, hidden
                )
                packed_s2 = _pack_weight_scales(
                    tensors["s2"][0][:, :, start // 16 : end // 16],
                    experts,
                    hidden,
                    part_intermediate,
                )
                l1, l2 = deep_gemm.transform_weights_for_mega_moe_nvfp4(
                    (part_w13, packed_s13, l1_gsf),
                    (
                        tensors["w2"][0][:, :, start // 2 : end // 2].contiguous(),
                        packed_s2,
                        l2_gsf,
                    ),
                )
                self.l1_weights.append(l1)
                self.l2_weights.append(l2)
        for key in (
            W.moe_w1,
            W.moe_s1,
            W.moe_w1_s2,
            W.moe_w1_i_s,
            W.moe_w2,
            W.moe_s2,
            W.moe_w2_s2,
            W.moe_w2_i_s,
        ):
            weights.pop(key)
        with torch.cuda.device(first_device):
            self.buffer = _nvfp4_buffer(cfg, part_intermediate, first_device)
            output_capacity = _mega_output_capacity(
                self.buffer, cfg.max_tokens_per_rank
            )
            self.output = _get_or_create_mega_output(
                output_capacity,
                hidden,
                torch.bfloat16,
                first_device,
            )
            self.partial_output = _get_or_create_partial_output(
                output_capacity,
                hidden,
                torch.bfloat16,
                first_device,
            )
        self._maybe_warmup_jit_once(part_intermediate)

    @torch.inference_mode()
    def _maybe_warmup_jit_once(self, intermediate_hidden):
        import deep_gemm

        cfg = self.cfg
        device = self.l1_weights[0][0].device
        with torch.cuda.device(device):
            enabled = model_warm_up_enabled()
            if enabled and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "M3Pro NVFP4 MegaMoE warmup cannot run during graph capture"
                )
            num_sms = int(deep_gemm.get_num_sms()) if enabled else None
            alpha = cfg.model_config.swiglu_alpha
            key = (
                id(self.buffer),
                num_sms,
                cfg.dim,
                intermediate_hidden,
                cfg.n_activated_experts,
                cfg.max_tokens_per_rank,
                alpha,
                cfg.swiglu_limit,
            )
            needed = enabled and key not in _NVFP4_WARMED_KEYS
            counts = (
                _nvfp4_warmup_token_counts(cfg, num_sms, intermediate_hidden)
                if needed
                else None
            )
            group = _get_validated_world_ep_group(cfg, dist)
            signature = (
                enabled,
                needed,
                num_sms,
                cfg.n_routed_experts,
                cfg.n_local_experts,
                cfg.dim,
                intermediate_hidden,
                cfg.n_activated_experts,
                cfg.max_tokens_per_rank,
                alpha,
                cfg.swiglu_limit,
                counts,
            )
            agreement = [None] * dist.get_world_size(group)
            dist.all_gather_object(agreement, signature, group=group)
            if any(peer != signature for peer in agreement):
                raise ValueError("M3Pro NVFP4 MegaMoE warmup differs across EP ranks")
            if not needed:
                return
            rows = max(counts)
            x = torch.zeros((rows, cfg.dim), dtype=torch.bfloat16, device=device)
            weights = torch.full(
                (rows, cfg.n_activated_experts),
                1.0 / cfg.n_activated_experts,
                dtype=torch.float32,
                device=device,
            )
            ids = (
                (
                    cfg.local_expert_start
                    + torch.arange(
                        cfg.n_activated_experts, dtype=torch.int64, device=device
                    )
                    % cfg.n_local_experts
                )
                .expand(rows, -1)
                .contiguous()
            )
            rank = dist.get_rank(group)
            _, previous_tmpdir = _activate_mega_moe_rank_nvcc_tmpdir(rank)
            try:
                for count in counts:
                    dist.barrier(group=group)
                    pack_m3pro_nvfp4_inputs(
                        x[:count], weights[:count], ids[:count], self.buffer
                    )
                    for output, l1, l2 in (
                        (self.output[:count], self.l1_weights[0], self.l2_weights[0]),
                        (
                            self.partial_output[:count],
                            self.l1_weights[1],
                            self.l2_weights[1],
                        ),
                    ):
                        deep_gemm.nvfp4_nvfp4_mega_moe(
                            output,
                            l1,
                            l2,
                            self.buffer,
                            recipe=(1, 1, 16),
                            activation="swiglu_oai",
                            activation_clamp=cfg.swiglu_limit,
                            activation_alpha=alpha,
                            fast_math=True,
                            assume_all_topk_valid=True,
                        )
                    torch.cuda.synchronize(device)
            finally:
                _restore_tmpdir(previous_tmpdir)
            _NVFP4_WARMED_KEYS.add(key)
            del x, weights, ids
            torch.cuda.empty_cache()

    def execute(
        self,
        payload,
        activation,
        expert_map,
        a2_scale,
        apply_router_weight_on_input,
        extra_expert_args,
    ) -> CombineForwardPayload:
        import deep_gemm

        if activation.lower() != "swiglu_oai":
            raise ValueError("M3Pro experts require swiglu_oai")
        if (
            expert_map is not None
            or a2_scale is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("M3Pro MegaMoE does not accept expert transforms")
        args = extra_expert_args or {}
        alpha = float(args.get("swiglu_alpha", 0.0))
        limit = float(args.get("swiglu_limit", 0.0))
        if alpha <= 0 or limit <= 0:
            raise ValueError("M3Pro experts require positive OAI alpha and limit")
        x = payload.expert_x
        topk_weights = payload.expert_topk_weights
        topk_ids = payload.expert_topk_ids
        if topk_weights is None or topk_ids is None or topk_ids.dtype != torch.int64:
            raise ValueError("M3Pro MegaMoE requires FP32 weights and INT64 IDs")
        output = self.output[: x.shape[0]]
        partial_output = self.partial_output[: x.shape[0]]
        with torch.cuda.device(x.device):
            pack_m3pro_nvfp4_inputs(x, topk_weights, topk_ids, self.buffer)
            deep_gemm.nvfp4_nvfp4_mega_moe(
                output,
                self.l1_weights[0],
                self.l2_weights[0],
                self.buffer,
                recipe=(1, 1, 16),
                activation="swiglu_oai",
                activation_clamp=limit,
                activation_alpha=alpha,
                fast_math=True,
                assume_all_topk_valid=True,
            )
            deep_gemm.nvfp4_nvfp4_mega_moe(
                partial_output,
                self.l1_weights[1],
                self.l2_weights[1],
                self.buffer,
                recipe=(1, 1, 16),
                activation="swiglu_oai",
                activation_clamp=limit,
                activation_alpha=alpha,
                fast_math=True,
                assume_all_topk_valid=True,
            )
            output.add_(partial_output)
        return CombineForwardPayload(fused_expert_output=output)


class M3ProMoeLayer(GenericMoeLayer):
    def _create_shared_expert(
        self,
        activation_type,
        parallelism_config,
        weights,
        quant_config,
        hw_kernel_config,
    ):
        del activation_type, parallelism_config, quant_config, hw_kernel_config
        return M3ProDenseMLP(
            weights,
            self.config.n_shared_experts * self.config.moe_inter_size,
            self.config.swiglu_alpha,
            self.config.swiglu_limit,
        )

    def _create_fused_moe(self, config_adapter, weights):
        quant = FusedMoEQuantConfig(quant_dtype="nvfp4", block_shape=[1, 16])
        return FusedMoe(
            MegaMoeRouter(config_adapter, quant),
            M3ProNVFP4MegaExecutor(config_adapter, quant, weights),
            config_adapter.expert_num,
            "m3pro_nvfp4_mega",
        )

    def _moe_activation_args(self):
        return "swiglu_oai", {
            "swiglu_alpha": self.config.swiglu_alpha,
            "swiglu_limit": self.config.swiglu_limit,
        }

    def _run_fused_moe(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        activation,
        extra_expert_args,
        skip_tp_allreduce,
    ):
        plan = PREFILL_CHUNK_PLAN.get()
        if plan is None:
            return super()._run_fused_moe(
                hidden_states,
                topk_weights,
                topk_ids,
                activation,
                extra_expert_args,
                skip_tp_allreduce,
            )

        def forward(x, weights, ids):
            return super(M3ProMoeLayer, self)._run_fused_moe(
                x,
                weights,
                ids,
                activation,
                extra_expert_args,
                skip_tp_allreduce,
            )

        return _run_prefill_chunks(hidden_states, topk_weights, topk_ids, forward, plan)
