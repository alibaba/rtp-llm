"""PPU TP MoE: local shared/routed compute followed by one BF16 reduction."""

import logging
from functools import partial

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.kernels.ppu.moe.ppu_moe_combine import combine_tp_partials
from rtp_llm.models_py.kernels.ppu.moe.ppu_shared_swiglu import silu_mul_merged_bf16
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.ppu.moe.gate import PpuGate as Gate
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_grouped_fp4 import (
    PpuGroupedFP4Strategy,
)
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_moe_config import PpuMoeConfig as MoeCfg
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_shared_expert import PpuTPSharedExpert
from rtp_llm.utils.model_weight import W


class PpuTPMoE(nn.Module):
    _STREAM_POOLS = {}
    forward_with_hc_pre = None
    forward_with_hc = None

    def __init__(
        self,
        layer_id,
        dim,
        moe_inter_dim,
        n_routed_experts,
        n_activated_experts,
        n_shared_experts,
        score_func,
        route_scale,
        swiglu_limit,
        n_hash_layers,
        vocab_size,
        layer_weights,
        tp_size,
        ep_size,
        ep_rank,
        max_tokens_per_rank,
        is_decode_role,
        *,
        tp_rank,
        platform_provider,
        n_physical_experts=None,
        **_unused,
    ):
        super().__init__()
        if is_decode_role:
            raise ValueError("PPU TP MoE requires eager Prefill resources")
        if tp_size <= 0 or ep_size <= 0 or not 0 <= ep_rank < ep_size:
            raise ValueError("Invalid PPU TP/EP size or expert rank")
        if n_shared_experts != 1 or int(max_tokens_per_rank) <= 0:
            raise ValueError(
                "PPU TP MoE requires one shared expert and positive capacity"
            )
        if platform_provider is None:
            raise ValueError("PPU TP MoE requires an instance-owned operator adapter")
        if n_physical_experts not in (None, n_routed_experts):
            raise ValueError("PPU TP MoE does not support redundant experts")
        self.layer_id, self.dim, self.max_tokens_per_rank = (
            layer_id,
            dim,
            int(max_tokens_per_rank),
        )
        self.route_scale, self._platform_provider = (
            float(route_scale),
            platform_provider,
        )
        self._fused_gather_shared = platform_provider._bool(
            "DSV4_MOE_GATHER_SHARED_FUSED", True
        )
        self.gate = Gate(
            layer_id,
            dim,
            n_routed_experts,
            n_activated_experts,
            score_func,
            route_scale,
            n_hash_layers,
            vocab_size,
            layer_weights=layer_weights,
            platform_provider=platform_provider,
        )
        cfg = MoeCfg(
            layer_id=layer_id,
            dim=dim,
            moe_inter_dim=moe_inter_dim,
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            swiglu_limit=swiglu_limit,
            ep_size=ep_size,
            ep_rank=ep_rank,
            n_local_experts=n_routed_experts,
            local_expert_start=0,
            local_expert_end=n_routed_experts,
            max_tokens_per_rank=self.max_tokens_per_rank,
            tp_size=tp_size,
        )
        scale_gather = platform_provider._bool("DSV4_MOE_SCALE_GATHER_FUSED", True)
        self._strategy = PpuGroupedFP4Strategy(
            cfg, sglang_moe=True, fused_gather=True, fused_scale_gather=scale_gather
        )
        self._strategy.setup_weights(layer_weights)
        self.strategy_name = self._strategy.name
        if self._strategy.routed_tp_size != tp_size:
            raise ValueError(
                "Shared/routed BF16 reduction requires TP-sharded routed weights"
            )
        shared_w = {
            "w13_w": layer_weights[W.v4_shared_w13_w],
            "w13_s": layer_weights[W.v4_shared_w13_s],
            "w2_w": layer_weights[W.v4_shared_w2_w],
            "w2_s": layer_weights[W.v4_shared_w2_s],
        }
        self.shared_experts = PpuTPSharedExpert(
            dim,
            moe_inter_dim,
            shared_w,
            tp_size=tp_size,
            tp_rank=tp_rank,
            swiglu_limit=swiglu_limit,
            platform_provider=platform_provider,
        )
        self._reduce = (
            partial(all_reduce, group=Group.TP, inplace=True) if tp_size > 1 else None
        )
        self._shared_phases = (
            platform_provider._bool("DSV4_PPU_PREFILL_MOE_SHARED_PHASES", True)
            and (
                tp_size,
                ep_size,
                dim,
                moe_inter_dim,
                n_routed_experts,
                n_activated_experts,
            )
            == (4, 1, 4096, 2048, 256, 8)
            and self._fused_gather_shared
        )
        self._shared_stream = None
        logging.info(
            "DSV4_PPU_TP_MOE layer=%d rank=%d shared_w13=%s shared_w2=%s",
            layer_id,
            tp_rank,
            tuple(self.shared_experts.w13.weight.shape),
            tuple(self.shared_experts.w2.weight.shape),
        )

    def _forward_local_chunk(self, x, input_ids):
        with record_function_range("dsv4.moe.gate"):
            weights, indices = self.gate(x, input_ids, include_route_scale=False)
        if (
            self._shared_phases
            and x.is_cuda
            and 1024 <= x.shape[0] <= 65536
            and not self.shared_experts.fuse_activation_quant
        ):
            local = self._forward_phased(x, weights, indices)
        else:
            local = self._forward_serial(x, weights, indices)
        with record_function_range("dsv4.moe.tp_all_reduce_bf16"):
            return self._reduce(local) if self._reduce is not None else local

    def _forward_serial(self, x, weights, indices):
        with record_function_range("dsv4.moe.shared_expert_start"):
            shared = self.shared_experts(x)
        with record_function_range("dsv4.moe.routed_experts"):
            if self._fused_gather_shared:
                return self._strategy(
                    x, weights, indices, shared=shared, route_scale=self.route_scale
                )
            routed = self._strategy(x, weights, indices)
        with record_function_range("dsv4.moe.add_shared"):
            return combine_tp_partials(routed, shared, self.route_scale)

    def _forward_phased(self, x, weights, indices):
        import weakref

        from rtp_llm.models_py.kernels.ppu.runtime import PpuStreamPool

        if self._shared_stream is None:
            provider, key = self._platform_provider, id(self._platform_provider)
            pool = self._STREAM_POOLS[key] if key in self._STREAM_POOLS else None
            if pool is None:
                pool = self._STREAM_POOLS[key] = PpuStreamPool()
                weakref.finalize(provider, self._STREAM_POOLS.pop, key, None)
            self._shared_stream = pool.get("prefill_moe_shared", x.device)
        current = torch.cuda.current_stream(x.device)
        try:
            phases = SharedPhases(self.shared_experts, x, self._shared_stream)
            with record_function_range("dsv4.moe.routed_experts"):
                return self._strategy(
                    x,
                    weights,
                    indices,
                    shared=phases.output,
                    route_scale=self.route_scale,
                    shared_schedule=phases,
                )
        finally:
            current.wait_stream(self._shared_stream)

    def forward(self, x, input_ids, *, is_decode_forward=False, positions=None):
        if is_decode_forward or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PPU TP MoE v2 supports eager Prefill only")
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.dim:
            raise ValueError(
                "PPU TP MoE requires BF16 input with the configured hidden size"
            )
        shape, flat, ids = x.shape, x.reshape(-1, self.dim), input_ids.flatten()
        if ids.numel() != flat.shape[0]:
            raise ValueError("MoE input IDs and hidden token counts differ")
        if not flat.shape[0]:
            return x
        if flat.shape[0] <= self.max_tokens_per_rank:
            return self._forward_local_chunk(flat, ids).view(shape)
        out = torch.empty_like(flat)
        for s in range(0, flat.shape[0], self.max_tokens_per_rank):
            e = min(s + self.max_tokens_per_rank, flat.shape[0])
            out[s:e].copy_(self._forward_local_chunk(flat[s:e], ids[s:e]))
        return out.view(shape)


class SharedPhases:
    def __init__(self, shared, x, stream):
        self.shared, self.stream, self.main = (
            shared,
            stream,
            torch.cuda.current_stream(x.device),
        )
        self.output = torch.empty_like(x)
        self.output.record_stream(stream)
        x.record_stream(stream)
        stream.wait_stream(self.main)
        with torch.cuda.stream(stream):
            self.gate_up = shared.w13(x)
            self.up_done = stream.record_event()

    def before_up(self):
        self.main.wait_event(self.up_done)
        with torch.cuda.stream(self.stream):
            h = silu_mul_merged_bf16(self.gate_up, self.shared.swiglu_limit)
            self.quantized = self.shared.w2.quantize_input(h)

    def after_up(self):
        self.stream.wait_stream(self.main)
        with torch.cuda.stream(self.stream):
            self.shared.w2.forward_quantized(*self.quantized, out=self.output)
            self.done = self.stream.record_event()

    def before_down(self):
        self.main.wait_event(self.done)
