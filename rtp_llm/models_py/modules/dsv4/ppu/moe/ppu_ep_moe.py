"""PPU EP MoE composition with instance-owned shared-expert scheduling."""

from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import nn

from rtp_llm.models_py.modules.dsv4.ppu.chunk_env import chunked_moe_enabled
from rtp_llm.models_py.modules.dsv4.ppu.moe.gate import PpuGate
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_moe_config import PpuMoeConfig
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_shared_expert import (
    PpuSharedExpertExecutor,
    shared_expert_weights,
)
from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import PpuFp8Linear
from rtp_llm.models_py.triton_kernels.moe.shared_expert import (
    fused_moe_epilogue as combine_routed_and_shared,
)


def _gather_tp_slices(out: torch.Tensor, original_tokens: int, tp_size: int):
    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

    tp_tokens = (original_tokens + tp_size - 1) // tp_size
    if out.size(0) < tp_tokens:
        pad = out.new_zeros((tp_tokens - out.size(0), out.size(1)))
        out = torch.cat((out, pad), dim=0)
    return all_gather(out, group=Group.TP).reshape(tp_size * tp_tokens, -1)[
        :original_tokens
    ]


def _slice_tokens_for_tp(flat, ids, pos, mask, tp_size, tp_rank):
    total = flat.size(0)
    tp_tokens = (total + tp_size - 1) // tp_size
    begin = min(tp_tokens * tp_rank, total)
    size = min(total - begin, tp_tokens)
    p = None if pos is None else pos.narrow(0, begin, size)
    m = None if mask is None else mask.narrow(0, begin, size)
    return flat.narrow(0, begin, size), ids.narrow(0, begin, size), p, m, total


class PpuEPMoE(nn.Module):
    def __init__(
        self,
        *,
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
        tp_size=1,
        tp_rank=0,
        ep_size=8,
        ep_rank=0,
        max_tokens_per_rank=8192,
        is_decode_role=False,
        n_physical_experts=None,
        platform_provider,
        strategy_type,
        strategy_kwargs=None,
        observer_factory=None,
        record_function_scope=nullcontext,
        **_unused,
    ):
        super().__init__()
        if n_shared_experts != 1:
            raise ValueError("PPU EP MoE requires one shared expert")
        if n_physical_experts not in (None, n_routed_experts):
            raise ValueError("PPU EP MoE does not support redundant experts")
        if (
            tp_size <= 0
            or not 0 <= tp_rank < tp_size
            or ep_size <= 0
            or max_tokens_per_rank <= 0
            or n_routed_experts % ep_size
            or not 0 <= ep_rank < ep_size
        ):
            raise ValueError("Invalid PPU EP capacity or expert ownership")
        self.layer_id, self.dim, self.max_tokens_per_rank = (
            int(layer_id),
            int(dim),
            int(max_tokens_per_rank),
        )
        self._tp_size, self._tp_rank, self._ep_size = (
            int(tp_size),
            int(tp_rank),
            int(ep_size),
        )
        self._is_decode_role = bool(is_decode_role)
        self._fuse_hc_sum = (
            platform_provider._decode_fusions if self._is_decode_role else False
        )
        self.chunking_enabled = chunked_moe_enabled(platform_provider.execution_options)
        self._observer_factory, self._record_function_scope = (
            observer_factory,
            record_function_scope,
        )
        self.gate = PpuGate(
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
            fuse_padding=self._fuse_hc_sum,
        )
        loc = n_routed_experts // ep_size
        cfg = PpuMoeConfig(
            layer_id,
            dim,
            moe_inter_dim,
            n_routed_experts,
            n_activated_experts,
            swiglu_limit,
            ep_size,
            ep_rank,
            loc,
            ep_rank * loc,
            (ep_rank + 1) * loc,
            self.max_tokens_per_rank,
            tp_size,
        )
        self._strategy = strategy_type(cfg, **(strategy_kwargs or {}))
        self._strategy.setup_weights(layer_weights)
        self.strategy_name = self._strategy.name
        sw = shared_expert_weights(layer_weights)
        self.shared_experts = platform_provider.build_shared_expert(
            dim,
            moe_inter_dim,
            expert_weights=sw,
            swiglu_limit=swiglu_limit,
            sglang_moe=True,
        )
        self._shared_executor = platform_provider.build_shared_expert_executor()
        self._shared_executor.prepare(self.shared_experts)

    def _route_and_start_shared(
        self, x, input_ids, active_token_mask=None, input_quantized=None
    ):
        skw = {} if input_quantized is None else {"input_quantized": input_quantized}
        early, se = self._shared_executor.start_before_routing, self._shared_executor
        if early:
            se.start(self.shared_experts, x, **skw)
        try:
            routing = self.gate.forward_with_mask(x, input_ids, active_token_mask)
        except Exception:
            if early:
                se.finish()
            raise
        if not early:
            se.start(self.shared_experts, x, **skw)
        return routing

    def _run_experts(
        self,
        x,
        input_ids,
        *,
        observer=None,
        active_token_mask=None,
        input_quantized=None,
    ):
        w, idx, rem = self._route_and_start_shared(
            x,
            input_ids,
            active_token_mask if observer is None else None,
            input_quantized,
        )
        if observer is not None:
            rem = active_token_mask
            for tag, val in (("input", x), ("topk_weights", w), ("topk_indices", idx)):
                observer(tag, val)
        try:
            kw = {} if rem is None else {"active_token_mask": rem}
            routed = self._strategy(x, w, idx, **kw)
        except Exception:
            self._shared_executor.finish()
            raise
        shared = self._shared_executor.finish()
        if observer is not None:
            observer("routed_y", routed)
            observer("shared_y", shared)
        return routed, shared

    def _run_chunk(self, x, input_ids, out, *, observer=None, active_token_mask=None):
        routed, shared = self._run_experts(
            x, input_ids, observer=observer, active_token_mask=active_token_mask
        )
        combine_routed_and_shared(routed, shared, x.dtype, out=out)
        if observer is not None:
            observer("final_y", out)

    def _can_fuse_decode_hc(self, tokens):
        obs = self._observer_factory
        return (
            self._fuse_hc_sum
            and self._is_decode_role
            and self._tp_size == 1
            and self._strategy.output_dtype == torch.bfloat16
            and tokens <= self.max_tokens_per_rank
            and not (obs and obs(None) is not None)
        )

    def forward_with_hc(
        self,
        x,
        input_ids,
        hc,
        residual,
        post,
        comb,
        *,
        active_token_mask=None,
        input_quantized=None,
    ):
        if not self._can_fuse_decode_hc(
            x.numel() // self.dim
        ) or not hc.can_fuse_moe_sum(x, residual, post, comb):
            return None
        flat, ids, m = x.reshape(-1, self.dim), input_ids.reshape(-1), active_token_mask
        if ids.numel() != flat.size(0):
            raise ValueError("MoE input_ids/token mismatch")
        if m is not None and (m.shape, m.dtype, m.device, m.is_contiguous()) != (
            (flat.size(0),),
            torch.bool,
            flat.device,
            True,
        ):
            raise ValueError("MoE active_token_mask must be one device bool per token")
        with self._record_function_scope():
            routed, shared = self._run_experts(
                flat, ids, active_token_mask=m, input_quantized=input_quantized
            )
        return hc.post_moe_sum(
            routed.view_as(x), shared.view_as(x), residual, post, comb
        )

    def forward_with_hc_pre(
        self, residual, input_ids, hc, norm, *, active_token_mask=None
    ):
        w13 = self.shared_experts.w13
        if (
            not self._can_fuse_decode_hc(residual.numel() // (4 * self.dim))
            or type(self._shared_executor) is not PpuSharedExpertExecutor
            or type(w13) is not PpuFp8Linear
            or w13.quantization != "v2_column"
            or not hc.can_fuse_pre_quant(residual, norm)
            or not hc._fuse_moe_sum
        ):
            return None
        x, post, comb, q = hc.pre_norm_quantized(residual, norm)
        res = self.forward_with_hc(
            x,
            input_ids,
            hc,
            residual,
            post,
            comb,
            active_token_mask=active_token_mask,
            input_quantized=q,
        )
        if res is not None:
            return res
        out = self.forward(
            x, input_ids, is_decode_forward=True, active_token_mask=active_token_mask
        )
        return hc.post(out, residual, post, comb)

    def forward(
        self,
        x,
        input_ids,
        *,
        is_decode_forward=False,
        positions=None,
        active_token_mask=None,
    ):
        shape, pos, m = x.shape, positions, active_token_mask
        flat, ids = x.reshape(-1, self.dim), input_ids.reshape(-1)
        if ids.numel() != flat.size(0):
            raise ValueError("MoE input_ids/token mismatch")
        if m is not None and (m.shape, m.dtype, m.device, m.is_contiguous()) != (
            (flat.size(0),),
            torch.bool,
            flat.device,
            True,
        ):
            raise ValueError("MoE active_token_mask must be one device bool per token")
        cap = self.max_tokens_per_rank
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if flat.size(0) > cap and (
            self._is_decode_role or is_decode_forward or capturing
        ):
            raise ValueError("Decode or graph MoE input exceeds max_tokens_per_rank")
        n0 = flat.size(0)
        if self._tp_size > 1:
            flat, ids, pos, m, n0 = _slice_tokens_for_tp(
                flat, ids, pos, m, self._tp_size, self._tp_rank
            )
        rounds = max((flat.size(0) + cap - 1) // cap, 1)
        if not self._is_decode_role and not is_decode_forward and not capturing:
            if not dist.is_initialized() or dist.get_world_size() != self._ep_size:
                raise RuntimeError(
                    "PPU Prefill requires the engine's WORLD-sized EP group"
                )
            common = torch.tensor(rounds, dtype=torch.int64, device=flat.device)
            dist.all_reduce(common, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
            rounds = int(common.item())
        if rounds > 1 and not self.chunking_enabled:
            raise ValueError("PPU EP MoE input exceeds capacity with chunking disabled")
        out = torch.empty_like(flat)
        for chunk in range(rounds):
            s = min(chunk * cap, flat.size(0))
            e = min(s + cap, flat.size(0))
            obs = (
                self._observer_factory(None if pos is None else pos[s:e])
                if self._observer_factory
                else None
            )
            mc = None if m is None else m[s:e]
            with self._record_function_scope():
                self._run_chunk(
                    flat[s:e], ids[s:e], out[s:e], observer=obs, active_token_mask=mc
                )
        if self._tp_size > 1:
            out = _gather_tp_slices(out, n0, self._tp_size)
        return out.view(shape)
