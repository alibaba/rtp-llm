"""Prepacked NVFP4 routed experts for MiniMax-M3Pro."""

from __future__ import annotations

import math
import os
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from rtp_llm.models.minimax_m3pro_weights import (
    DENSE_DOWN_SCALE,
    DENSE_DOWN_WEIGHT,
    DENSE_GATE_SCALE,
    DENSE_GATE_WEIGHT,
    DENSE_UP_SCALE,
    DENSE_UP_WEIGHT,
)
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
from rtp_llm.models_py.modules.minimax_m3pro.vision_routing import (
    VisualRoutingPlan,
    pack_visual_routes,
)
from rtp_llm.models_py.triton_kernels.common.router_sigmoid_bias import (
    ENABLED as ROUTER_SIGMOID_BIAS_FUSION_ENABLED,
)
from rtp_llm.models_py.utils.profiler import record_function_range
from rtp_llm.ops import RoleType
from rtp_llm.utils.model_weight import W
from rtp_llm.utils.warmup import model_warm_up_enabled

_NVFP4_BUFFERS = {}
_NVFP4_PARTIAL_OUTPUTS = {}
_NVFP4_WARMED_KEYS = set()
# The full-width experiment changes where the routed projection narrows to BF16.
_M3PRO_MOE_PARTS = (
    1 if os.environ.get("M3PRO_NVFP4_MOE_FULL_INTERMEDIATE") == "1" else 2
)


class M3ProRouterGate(nn.Module):
    """Run the checkpoint FP32 router without downcasting its weights."""

    _PREFILL_ROUTER_BLOCK_ROWS = 64

    def __init__(self, gate: nn.Module, *, is_prefill: bool = False):
        super().__init__()
        self.gate = gate
        self.is_prefill = is_prefill

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = getattr(self.gate, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise RuntimeError("M3Pro router gate must expose its checkpoint weight")
        values = hidden_states.to(weight.dtype)
        if not self.is_prefill or not values.shape[0]:
            return self.gate(values)

        # Keep the accumulation kernel stable when the number of Prefill rows
        # changes. A singleton batch can dispatch through a different GEMM.
        block_rows = self._PREFILL_ROUTER_BLOCK_ROWS
        rows = values.shape[0]
        min_rows = 2 * block_rows
        if rows < min_rows:
            padded = torch.nn.functional.pad(values, (0, 0, 0, min_rows - rows))
            return self._prefill_bmm(padded, weight)[:rows]

        tail_rows = rows % block_rows
        if not tail_rows:
            return self._prefill_bmm(values, weight)

        # Pad only the tail so long contexts do not duplicate the activations.
        aligned, tail = values.split((rows - tail_rows, tail_rows))
        padded = torch.nn.functional.pad(tail, (0, 0, 0, min_rows - tail_rows))
        return torch.cat((
            self._prefill_bmm(aligned, weight),
            self._prefill_bmm(padded, weight)[:tail_rows],
        ))

    def _prefill_bmm(self, values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        block_rows = self._PREFILL_ROUTER_BLOCK_ROWS
        groups = values.shape[0] // block_rows
        grouped_values = values.reshape(groups, block_rows, weight.shape[1])
        shared_weight = weight.T.unsqueeze(0).expand(groups, -1, -1)
        return torch.bmm(grouped_values, shared_weight).reshape(-1, weight.shape[0])


class _VisualOverflowReduction:
    """Copy the exact EP maximum without waiting for the primary MoE stream."""

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.ready = torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.device_count = torch.empty((), dtype=torch.int64, device=device)
        self.host_count = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)

    def start(self, local_rows, group):
        # The row count is already available on the host from route packing.
        # Fill on the metadata stream to avoid a host-to-device scalar copy
        # queued behind visual router work on the primary stream.
        with torch.cuda.stream(self.stream):
            self.device_count.fill_(local_rows)
            return dist.all_reduce(
                self.device_count, op=dist.ReduceOp.MAX, group=group, async_op=True
            )

    def finish(self, work):
        with torch.cuda.stream(self.stream):
            # NCCL fences the current CUDA stream in Work.wait(). Keep this
            # after primary launch even if blocking wait is configured.
            work.wait()
            self.host_count.copy_(self.device_count, non_blocking=True)
            self.ready.record(self.stream)
        # This event covers the reduction and scalar copy, not the primary
        # MegaMoE forward. Do not reuse either scalar until the copy completes.
        with record_function_range("m4.visual_moe.wait_overflow_count"):
            self.ready.synchronize()
        return int(self.host_count.item())


@dataclass(frozen=True)
class M3ProPrefillChunkPlan:
    capacity: int
    chunks: int
    cp_capacity_verified: bool = False
    visual: VisualRoutingPlan | None = None
    visual_overflow: _VisualOverflowReduction | None = None


PREFILL_CHUNK_PLAN: ContextVar[M3ProPrefillChunkPlan | None] = ContextVar(
    "m3pro_prefill_chunk_plan", default=None
)


def prepare_m3pro_prefill_chunks(
    layers,
    local_rows: int,
    device,
    *,
    cp_context=None,
    verified_cp_capacity=None,
    visual=None,
):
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
    cfg = executors[0].cfg
    group = _get_validated_world_ep_group(cfg, dist)
    local_chunks = max(1, (local_rows + capacity - 1) // capacity)
    # ZigZag pads each request to an equal number of rows per CP rank. Only
    # a CP group covering all EP ranks has one common row count.
    full_cp = cp_context is not None and cp_context.cp_size == cfg.ep_size
    if full_cp and (
        cp_context.chunk_length != local_rows
        or cp_context.padded_seq_len != local_rows * cp_context.cp_size
    ):
        raise ValueError("M3Pro Prefill rows disagree with the CP chunk plan")
    if full_cp and verified_cp_capacity is not None:
        if verified_cp_capacity != capacity:
            raise ValueError("M3Pro Prefill MoE capacity changed after initialization")
        return M3ProPrefillChunkPlan(
            capacity,
            local_chunks,
            cp_capacity_verified=True,
            visual=visual,
            visual_overflow=_VisualOverflowReduction(device) if visual is not None else None,
        )

    values = [local_chunks, capacity, -capacity, int(visual is not None)]
    if full_cp:
        values.extend((local_rows, -local_rows))
    agreement = torch.tensor(values, dtype=torch.int64, device=device)
    dist.all_reduce(agreement, op=dist.ReduceOp.MAX, group=group)
    chunks, maximum, negative_minimum, has_visual, *rows = agreement.tolist()
    if maximum != -negative_minimum:
        raise ValueError("M3Pro Prefill MoE capacity differs across EP ranks")
    if full_cp and rows[0] != -rows[1]:
        raise ValueError("M3Pro Prefill CP rows differ across EP ranks")
    return M3ProPrefillChunkPlan(
        capacity,
        chunks,
        cp_capacity_verified=full_cp,
        visual=visual,
        visual_overflow=_VisualOverflowReduction(device) if has_visual else None,
    )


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


def _nvfp4_buffer(
    config,
    intermediate_hidden: int,
    device: torch.device,
    *,
    include_shared=False,
    capacity=None,
):
    import deep_gemm

    device = torch.device(device)
    capacity = config.max_tokens_per_rank if capacity is None else capacity
    group = _get_validated_world_ep_group(config, dist)
    key = (
        device,
        id(group),
        config.n_routed_experts,
        capacity,
        config.n_activated_experts,
        config.dim,
        intermediate_hidden,
        config.n_shared_experts if include_shared else 0,
    )
    buffer = _NVFP4_BUFFERS.get(key)
    if buffer is None:
        with torch.cuda.device(device):
            buffer = deep_gemm.get_symm_buffer_for_mega_moe_nvfp4(
                group=group,
                num_experts=config.n_routed_experts,
                num_max_tokens_per_rank=max(capacity, 1),
                num_topk=config.n_activated_experts,
                hidden=config.dim,
                intermediate_hidden=intermediate_hidden,
                activation="swiglu_oai",
                **(
                    {"num_shared_experts": config.n_shared_experts}
                    if include_shared
                    else {}
                ),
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


def _m3pro_nvfp4_global_scales(g13, g2, input_g13, input_g2):
    """Convert checkpoint inverse scales to DeepGEMM gate/up order."""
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
    return inverse_gsf.reciprocal().contiguous(), g2.reciprocal().contiguous()


_FUSED_MEGA_SE_SHARED_INPUT = os.environ.get("M3PRO_MEGA_SE_FUSED_SHARED_INPUT") == "1"


class _M3ProNVFP4Executor(Fp8Fp4ExecutorBase):
    execute_empty_inputs = True

    def setup_weights(self, weights):
        cfg = self.cfg
        if cfg.max_tokens_per_rank < 1 or cfg.max_tokens_per_rank > 16384:
            raise ValueError("M3Pro NVFP4 MoE capacity must be in [1, 16384]")
        pp_size = getattr(getattr(cfg, "parallelism_config", None), "pp_size", 1) or 1
        if cfg.ep_size <= 1 or cfg.world_size != cfg.ep_size * pp_size:
            raise ValueError("M3Pro NVFP4 MoE requires EP to span one pipeline stage")
        if (
            cfg.dim != 7168
            or cfg.moe_inter_dim != 5120
            or cfg.n_routed_experts != 384
            or cfg.n_activated_experts != 4
        ):
            raise ValueError("M3Pro NVFP4 MoE geometry does not match the checkpoint")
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
        l1_gsf, l2_gsf = _m3pro_nvfp4_global_scales(
            tensors["g13"][0],
            tensors["g2"][0],
            tensors["i13"][0],
            tensors["i2"][0],
        )
        parts = 1 if self.includes_shared_expert else _M3PRO_MOE_PARTS
        part_intermediate = intermediate // parts
        # The checkpoint is [up|gate]. Reorder only the part being packed.
        up_w, gate_w = tensors["w13"][0].chunk(2, dim=1)
        up_s, gate_s = tensors["s13"][0].chunk(2, dim=1)
        self.l1_weights = []
        self.l2_weights = []
        with torch.cuda.device(first_device):
            for part in range(parts):
                start = part * part_intermediate
                end = start + part_intermediate
                part_w13 = torch.cat(
                    (gate_w[:, start:end], up_w[:, start:end]), dim=1
                ).contiguous()
                part_s13 = torch.cat(
                    (gate_s[:, start:end], up_s[:, start:end]), dim=1
                ).contiguous()
                l1, l2 = self._transform_routed(
                    (part_w13, part_s13, l1_gsf),
                    (
                        tensors["w2"][0][:, :, start // 2 : end // 2].contiguous(),
                        tensors["s2"][0][:, :, start // 16 : end // 16],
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
            self._shared_weights = {}
            if self.includes_shared_expert:
                self._setup_mxfp8_shared_weights(weights)
            self._setup_runtime(part_intermediate, first_device, parts)

    def _setup_mxfp8_shared_weights(self, weights):
        cfg = self.cfg
        if cfg.n_shared_experts != 1 or cfg.has_shared_expert_gate:
            raise ValueError("M3Pro fused SE requires one ungated MXFP8 shared expert")

        def projection(weight_key, scale_key, shape):
            weight = weights.pop(weight_key)
            scales = weights.pop(scale_key)
            n, k = shape
            if (
                tuple(weight.shape) != shape
                or weight.dtype != torch.float8_e4m3fn
                or scales.shape != (n, k // 32)
                or scales.dtype != torch.uint8
                or scales.device != weight.device
            ):
                raise ValueError(f"Invalid checkpoint MXFP8 geometry for {weight_key}")
            return weight, scales

        hidden, inter = cfg.dim, cfg.moe_inter_dim
        gate, gate_scale = projection(
            DENSE_GATE_WEIGHT, DENSE_GATE_SCALE, (inter, hidden)
        )
        up, up_scale = projection(DENSE_UP_WEIGHT, DENSE_UP_SCALE, (inter, hidden))
        down, down_scale = projection(
            DENSE_DOWN_WEIGHT, DENSE_DOWN_SCALE, (hidden, inter)
        )
        w13 = torch.cat((gate.view(torch.uint8), up.view(torch.uint8)), dim=0).view(
            gate.dtype
        )
        s13 = torch.cat((gate_scale, up_scale), dim=0)

        l1, l2 = self._transform_shared((w13, s13), (down, down_scale))
        self._shared_weights = {"shared_l1_weights": l1, "shared_l2_weights": l2}

    def _stage_shared_inputs(self, x):
        import flashinfer

        from rtp_llm.models_py.triton_kernels.moe.mega_moe_se_input_pack import (
            stage_mega_moe_se_shared_l1_scales,
            try_pack_mega_moe_se_shared_l1_input,
        )

        rows, hidden = x.shape
        buf = self.buffer
        block_m = self._shared_block_m(rows)
        if (
            (_FUSED_MEGA_SE_SHARED_INPUT and rows >= 4096)
            or (
                rows <= 128
                and x.is_cuda
                and torch.cuda.get_device_capability(x.device) == (10, 3)
            )
        ) and try_pack_mega_moe_se_shared_l1_input(
            x, buf.shared_l1_acts.view(torch.uint8), buf.shared_l1_acts_sf, block_m
        ):
            return
        q, scale = flashinfer.mxfp8_quantize(
            x,
            is_sf_swizzled_layout=False,
            alignment=32,
            backend="cuda" if x.numel() > 2**31 - 1 else "cute-dsl",
        )
        buf.shared_l1_acts[:rows].view(q.dtype).copy_(q)
        packed = (
            scale.reshape(rows, hidden // 32)
            .contiguous()
            .clamp_min(1)
            .view(torch.int32)
        )
        stage_mega_moe_se_shared_l1_scales(packed, buf.shared_l1_acts_sf, rows, block_m)

    def _stage_inputs(self, x, topk_weights, topk_ids):
        pack_m3pro_nvfp4_inputs(x, topk_weights, topk_ids, self.buffer)
        if self.includes_shared_expert and x.shape[0]:
            self._stage_shared_inputs(x)

    def execute(
        self,
        payload,
        activation,
        expert_map,
        a2_scale,
        apply_router_weight_on_input,
        extra_expert_args,
    ) -> CombineForwardPayload:
        if activation.lower() != "swiglu_oai":
            raise ValueError("M3Pro experts require swiglu_oai")
        if (
            expert_map is not None
            or a2_scale is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("M3Pro NVFP4 MoE does not accept expert transforms")
        args = extra_expert_args or {}
        alpha = float(args.get("swiglu_alpha", 0.0))
        limit = float(args.get("swiglu_limit", 0.0))
        if alpha <= 0 or limit <= 0:
            raise ValueError("M3Pro experts require positive OAI alpha and limit")
        x = payload.expert_x
        topk_weights = payload.expert_topk_weights
        topk_ids = payload.expert_topk_ids
        if topk_weights is None or topk_ids is None or topk_ids.dtype != torch.int64:
            raise ValueError("M3Pro NVFP4 MoE requires FP32 weights and INT64 IDs")
        rows = x.shape[0]
        output = self.output[:rows]
        with torch.cuda.device(x.device):
            self._stage_inputs(x, topk_weights, topk_ids)
            for destination, l1, l2 in zip(
                self.outputs, self.l1_weights, self.l2_weights, strict=True
            ):
                self._launch(destination[:rows], l1, l2, alpha, limit)
            if len(self.outputs) == 2:
                output.add_(self.outputs[1][:rows])
        return CombineForwardPayload(fused_expert_output=output)


class M3ProNVFP4MegaExecutor(_M3ProNVFP4Executor):
    @staticmethod
    def _transform_routed(l1, l2):
        import deep_gemm

        def pack(triple):
            w, scale, gsf = triple
            experts, rows, half_k = w.shape
            return w, _pack_weight_scales(scale, experts, rows, half_k * 2), gsf

        return deep_gemm.transform_weights_for_mega_moe_nvfp4(pack(l1), pack(l2))

    def _setup_runtime(self, part_intermediate, device, parts):
        cfg = self.cfg
        hidden = cfg.dim
        self.buffer = _nvfp4_buffer(
            cfg, part_intermediate, device, include_shared=self.includes_shared_expert
        )
        output_capacity = _mega_output_capacity(self.buffer, cfg.max_tokens_per_rank)
        self.output = _get_or_create_mega_output(
            output_capacity,
            hidden,
            torch.bfloat16,
            device,
        )
        self.outputs = (self.output,)
        if parts == 2:
            self.outputs += (
                _get_or_create_partial_output(
                    output_capacity, hidden, torch.bfloat16, device
                ),
            )
        self._maybe_warmup_jit_once(part_intermediate)

    def _launch(self, output, l1, l2, alpha, limit):
        plan = PREFILL_CHUNK_PLAN.get()
        self._launch_mega(
            output,
            l1,
            l2,
            alpha,
            limit,
            self.buffer,
            self._shared_weights,
            assume_all_topk_valid=plan is None or plan.visual_overflow is None,
        )

    @staticmethod
    def _launch_mega(
        output, l1, l2, alpha, limit, buffer, shared_weights, *, assume_all_topk_valid
    ):
        import deep_gemm

        deep_gemm.nvfp4_nvfp4_mega_moe(
            output,
            l1,
            l2,
            buffer,
            **shared_weights,
            recipe=(1, 1, 16),
            activation="swiglu_oai",
            activation_clamp=limit,
            activation_alpha=alpha,
            fast_math=True,
            assume_all_topk_valid=assume_all_topk_valid,
        )

    def add_visual_overflow(
        self, output, hidden, visual_rows, source_rows, weights, ids, max_rows, alpha, limit
    ):
        # Extra rows represent routed-only contributions. The first pass has
        # already evaluated the shared expert once for every original row.
        cfg = self.cfg
        # Keep the additional symmetric buffer bounded independently of text length.
        capacity = min(cfg.max_tokens_per_rank, 1024)
        rows = source_rows.numel()
        if max_rows == 0:
            return output

        # Only visual rows can receive overflow contributions. Retain the
        # FP32 accumulation order without copying unrelated text rows.
        accum = output[visual_rows].float() if rows else None
        hidden_rows = visual_rows[source_rows]
        inter = cfg.moe_inter_dim // len(self.l1_weights)
        with torch.cuda.device(hidden.device):
            buffer = _nvfp4_buffer(cfg, inter, hidden.device, capacity=capacity)
            # The primary result may be a view of the shared MegaMoE output
            # cache. Its unrelated rows must stay intact during overflow.
            destination = _get_or_create_partial_output(
                _mega_output_capacity(buffer, capacity),
                cfg.dim,
                torch.bfloat16,
                hidden.device,
            )
            dummy = None
            for start in range(0, max_rows, capacity):
                end = min(start + capacity, rows)
                if start < end:
                    sources = source_rows[start:end]
                    packed = (hidden[hidden_rows[start:end]], weights[start:end], ids[start:end])
                else:
                    if dummy is None:
                        dummy = (
                            hidden.new_zeros((1, cfg.dim)),
                            weights.new_zeros((1, cfg.n_activated_experts)),
                            torch.arange(
                                cfg.n_activated_experts,
                                dtype=ids.dtype,
                                device=ids.device,
                            ).unsqueeze(0),
                        )
                    packed = dummy
                pack_m3pro_nvfp4_inputs(*packed, buffer)
                values = destination[: packed[0].shape[0]]
                for l1, l2 in zip(self.l1_weights, self.l2_weights, strict=True):
                    self._launch_mega(
                        values,
                        l1,
                        l2,
                        alpha,
                        limit,
                        buffer,
                        {},
                        assume_all_topk_valid=False,
                    )
                    if start < end:
                        accum.index_add_(0, sources, values.float())
        if accum is not None:
            output[visual_rows] = accum.to(output.dtype)
        return output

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
                    self._stage_inputs(x[:count], weights[:count], ids[:count])
                    for output, l1, l2 in zip(
                        self.outputs, self.l1_weights, self.l2_weights, strict=True
                    ):
                        self._launch(output[:count], l1, l2, alpha, cfg.swiglu_limit)
                    torch.cuda.synchronize(device)
            finally:
                _restore_tmpdir(previous_tmpdir)
            _NVFP4_WARMED_KEYS.add(key)
            del x, weights, ids
            torch.cuda.empty_cache()


class M3ProNVFP4MegaSEExecutor(M3ProNVFP4MegaExecutor):
    includes_shared_expert = True

    @staticmethod
    def _transform_shared(l1, l2):
        import deep_gemm

        if not hasattr(deep_gemm, "transform_shared_weights_for_mega_moe_nvfp4"):
            raise RuntimeError(
                "M3Pro MegaMoE-SE requires DeepGEMM NVFP4 shared support"
            )

        def pack(weight, scale):
            n, k = weight.shape
            # Preserve the standalone M3Pro MXFP8 zero-scale normalization.
            scale = torch.exp2(scale.float().clamp_min(1) - 127.0)
            return weight, deep_gemm.transform_sf_into_required_layout(
                scale, n, k, (1, 32)
            )

        return deep_gemm.transform_shared_weights_for_mega_moe_nvfp4(
            pack(*l1), pack(l2[0].contiguous(), l2[1])
        )

    def _shared_block_m(self, rows):
        import deep_gemm

        buf = self.buffer
        return deep_gemm.get_block_m_for_mega_moe_nvfp4(
            self.cfg.ep_size,
            buf.num_experts,
            buf.num_max_tokens_per_rank,
            rows,
            buf.num_topk,
        )


class M3ProMoeLayer(GenericMoeLayer):
    # Only this layer opts in to the fused router sigmoid + correction-bias
    # launch, and only when RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION=1.
    group_topk_fuse_sigmoid_bias = ROUTER_SIGMOID_BIAS_FUSION_ENABLED

    def forward_with_router_input(
        self, hidden_states: torch.Tensor, router_input: torch.Tensor
    ) -> torch.Tensor:
        return self._forward_with_router_logits(hidden_states, self.gate(router_input))

    def forward(self, hidden_states, x_fp8=None, x_scale=None):
        plan = PREFILL_CHUNK_PLAN.get()
        if plan is None or plan.visual_overflow is None:
            return super().forward(hidden_states, x_fp8, x_scale)
        return self._forward_with_router_logits(
            hidden_states, self._gate_logits(hidden_states)
        )

    def _forward_with_router_logits(self, hidden_states, router_logits):
        plan = PREFILL_CHUNK_PLAN.get()
        if plan is None or plan.visual_overflow is None:
            return super()._forward_with_router_logits(hidden_states, router_logits)

        executor = self.fused_moe.fused_experts
        if not isinstance(executor, M3ProNVFP4MegaExecutor):
            raise RuntimeError(
                "M4 visual expert choice requires the eager MegaMoE executor"
            )
        ids, weights = self._route_from_logits(hidden_states, router_logits)
        if plan.visual is None:
            visual_rows = ids.new_empty(0)
            overflow_rows = ids.new_empty(0)
            overflow_ids = ids[:0]
            overflow_weights = weights[:0]
        else:
            gates = plan.visual.gates(
                router_logits, self.top_k, self.config.routed_scaling_factor
            )
            (
                primary_ids,
                primary_weights,
                overflow_rows,
                overflow_ids,
                overflow_weights,
            ) = pack_visual_routes(gates, self.top_k)
            visual_rows = plan.visual.local_rows
            ids[visual_rows] = primary_ids
            weights[visual_rows] = primary_weights

        # Each EP rank must issue the same number of overflow launches.
        # Start agreement while the main routed/shared expert pass can run.
        group = _get_validated_world_ep_group(executor.cfg, dist)
        agreement = plan.visual_overflow.start(overflow_rows.numel(), group)
        activation, extra_expert_args = self._moe_activation_args()
        output = self._run_fused_moe(
            hidden_states,
            weights,
            ids,
            activation,
            extra_expert_args,
            self.use_unified_tp_allreduce,
        )
        output = executor.add_visual_overflow(
            output,
            hidden_states,
            visual_rows,
            overflow_rows,
            overflow_weights,
            overflow_ids,
            plan.visual_overflow.finish(agreement),
            self.config.swiglu_alpha,
            self.config.swiglu_limit,
        )
        return self._add_shared_expert(hidden_states, output)

    def __init__(self, config, parallelism_config, weights, *args, gc_workspaces=None, **kwargs):
        self._gc_workspaces = {} if gc_workspaces is None else gc_workspaces
        super().__init__(config, parallelism_config, weights, *args, **kwargs)
        # The checkpoint deliberately stores router weights in FP32 while the
        # decoder stream is BF16. GenericMoe's plain F.linear path requires
        # equal dtypes, so keep the router calculation explicitly in FP32.
        self.gate = M3ProRouterGate(
            self.gate, is_prefill=self.parallelism_config.role_type == RoleType.PREFILL
        )
        # M3Pro shared-expert weights are replicated by the current loader.
        # Force GenericMoe's fallback: routed experts finalize their own
        # collective and the complete shared result is merged locally.
        self.use_ep_shared_allreduce = False
        self.use_unified_tp_allreduce = False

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

    def _fused_moe_from_adapter(self, config_adapter, weights):
        # Dedicated Decode only runs proposal/verify rounds. With an explicit
        # Decode token bound, reserving space for a Prefill batch wastes HBM.
        if (
            config_adapter.parallelism_config.role_type == RoleType.DECODE
            and config_adapter.decode_max_tokens_per_rank > 0
        ):
            config_adapter.prefill_max_tokens_per_rank = 0
        else:
            # Prefill admission includes cached prefix tokens. The executor
            # receives only local rows and chunks the compute at this cap.
            config_adapter.prefill_max_tokens_per_rank = min(
                config_adapter.prefill_max_tokens_per_rank, 16384
            )
        config_adapter.max_tokens_per_rank = max(
            config_adapter.decode_max_tokens_per_rank,
            config_adapter.prefill_max_tokens_per_rank,
            1,
        )
        quant = FusedMoEQuantConfig(quant_dtype="nvfp4", block_shape=[1, 16])
        from rtp_llm.models.minimax_m3pro_config import resolve_m3pro_moe_strategy

        strategy = resolve_m3pro_moe_strategy(
            config_adapter.moe_strategy, config_adapter.parallelism_config.role_type
        )
        shared = strategy in ("mega_moe_se", "gc_moe_se")
        if strategy in ("gc_moe", "gc_moe_se"):
            from rtp_llm.models_py.modules.minimax_m3pro.moe_gc import (
                M3ProGCExecutor,
                M3ProGCSEExecutor,
            )

            gc = M3ProGCSEExecutor if shared else M3ProGCExecutor
            executor = gc(
                config_adapter, quant, weights, workspaces=self._gc_workspaces
            )
            name = strategy
        else:
            mega = M3ProNVFP4MegaSEExecutor if shared else M3ProNVFP4MegaExecutor
            executor = mega(config_adapter, quant, weights)
            name = "mega_se" if shared else "mega"
        return FusedMoe(
            MegaMoeRouter(config_adapter, quant),
            executor,
            config_adapter.expert_num,
            "m3pro_nvfp4_" + name,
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
