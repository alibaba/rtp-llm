"""Explicit DP/EP decode MoE executor (``moe_strategy=fp8_fp4_pure_dp``).

Transport, all on the WORLD EP group (no stage-local groups):

* eager: MXFP8 two-way all-to-all dispatch/combine with local FlashInfer
  CUTLASS grouped experts; oversize batches use coordinated, bounded
  dispatch rounds. CUDA graph capture, graph warmup, and symbolic row
  shapes are rejected before any communication on eager calls.
* agreed CUDA graph decode: fixed-shape all-gather + FlashInfer CUTLASS
  grouped experts + all-to-all combine over pre-reserved workspaces.
* replicated TP tokens (``attn_tp_size > 1``) are rejected at the
  condition and forward boundaries: they duplicate logical rows on
  every rank and cannot enter the DP=EP collective protocol.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from rtp_llm.config.moe_strategy_constants import SUPPORTED_PEER_SUM_WORLDS
from rtp_llm.models_py.kernels.cuda.quant_layouts import FP8_BLOCK
from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import (
    DecodeMoePlan,
    get_eager_a2a_recv_counts_cache,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.flashinfer_decode import (
    bind_graph_moe,
    flashinfer_decode_available,
    prepare_flashinfer_fp4_weights,
    require_flashinfer_decode_providers,
    run_flashinfer_cutlass_moe,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode import (
    LOCAL_FI_CHUNK_TOKENS,
    Fp8Fp4DecodeGraphWorkspace,
    decode_payload_offsets,
    fp32_peer_sum,
    local_decode_geometry,
    pack_fixed_payload,
    unpack_gathered_payload,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    workspace_for,
)
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.models_py.utils.cuda_graph_warmup import cuda_graph_warmup_forward_enabled
from rtp_llm.models_py.utils.cuda_graph_warmup import (
    stream_is_capturing as _stream_is_capturing,
)
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext

from .fp8_fp4_base import Fp8Fp4ExecutorBase, local_expert_config

_A2A_PAYLOAD_TOKEN_BOUND = 65536
_DECODE_CHUNK_TOKENS = 4096


def validate_world_ep_topology(config, dist, group) -> tuple[int, int]:
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if world != config.ep_size or rank != config.ep_rank:
        raise RuntimeError(
            "SM120 WORLD collective topology does not match the expert "
            f"partition: world/rank={world}/{rank}, "
            f"ep_size/ep_rank={config.ep_size}/{config.ep_rank}. "
            "A dedicated EP process group is required for mixed DP/TP+EP."
        )
    return world, rank


def _a2a_payload_bound_exceeded(recv_counts) -> bool:
    world = len(recv_counts)
    return world > 0 and world * max(recv_counts) > _A2A_PAYLOAD_TOKEN_BOUND


def _uses_replicated_tp_tokens(config) -> bool:
    try:
        attn_tp_size = int(config.attn_tp_size)
    except AttributeError:
        attn_tp_size = 1
    return attn_tp_size > 1


class FlashInferDecodeExperts(torch.nn.Module):
    """FlashInfer CUTLASS FP8 x FP4 experts executing local EP shard with global IDs."""

    def __init__(
        self,
        cfg,
        layer_weights: Dict,
        *,
        ep_size: Optional[int] = None,
        ep_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        if ep_size is None:
            try:
                ep_size = cfg.ep_size
            except AttributeError:
                ep_size = 1
        self._ep_size = int(ep_size)
        if ep_rank is None:
            try:
                ep_rank = cfg.ep_rank
            except AttributeError:
                ep_rank = 0
        self._ep_rank = int(ep_rank)
        (
            self._w13,
            self._w2,
            self._s13_sm120,
            self._s2_sm120,
        ) = prepare_flashinfer_fp4_weights(
            cfg,
            layer_weights,
            transform_prefix="fp8_fp4.a2a_decode.flashinfer",
        )
        device = self._w13.device
        require_flashinfer_decode_providers(device)
        self._graph_moe = bind_graph_moe(device)
        self._fake_input_scale = torch.ones(
            cfg.n_routed_experts, dtype=torch.float32, device=device
        )
        try:
            swiglu_limit = cfg.swiglu_limit
        except AttributeError:
            swiglu_limit = 0.0
        self._swiglu_limit = (
            torch.full(
                (cfg.n_routed_experts,),
                swiglu_limit,
                dtype=torch.float32,
                device=device,
            )
            if swiglu_limit > 0
            else None
        )

    def forward_quantized_bf16(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weights: torch.Tensor,
        global_ids: torch.Tensor,
        *,
        output: torch.Tensor,
        workspace_buffer: torch.Tensor,
        tune_max_num_tokens: int,
    ) -> torch.Tensor:
        """Run FlashInfer ``cutlass_fused_moe`` on pre-quantized MXFP8 rows into ``output``."""
        return run_flashinfer_cutlass_moe(
            self._graph_moe,
            x_q=x_q,
            x_sf=x_sf,
            token_selected_experts=global_ids,
            token_final_scales=weights,
            w13=self._w13,
            w2=self._w2,
            s13_sm120=self._s13_sm120,
            s2_sm120=self._s2_sm120,
            fake_input_scale=self._fake_input_scale,
            swiglu_limit=self._swiglu_limit,
            output=output,
            workspace_buffer=workspace_buffer,
            tune_max_num_tokens=tune_max_num_tokens,
            swizzled_input_sf=False,
            enable_pdl=True,
            ep_size=self._ep_size,
            ep_rank=self._ep_rank,
        )


class Fp8Fp4A2aDecodeExecutor(Fp8Fp4ExecutorBase):
    """Explicit DP/EP decode transport over the WORLD EP group."""

    preserve_output_dtype = True
    requires_oom_defrag_retry = True
    defrag_on_large_prefill = True

    # Every rank must enter the collectives, including ranks without tokens.
    execute_empty_inputs = True
    # One dispatch per layer on every rank: outer token chunking would let
    # DP ranks with different token counts issue different collective counts.
    # Oversized eager batches coordinate their rounds inside the executor.
    single_round_dispatch = True

    @classmethod
    def check_conditions(cls, checker: Any, config) -> None:
        super().check_conditions(checker, config)
        checker.check(config.ep_size in SUPPORTED_PEER_SUM_WORLDS)
        checker.check(config.world_size == config.ep_size)
        checker.check(config.world_rank == config.ep_rank)
        checker.check(config.n_routed_experts % config.ep_size == 0)
        checker.check(config.dim % FP8_BLOCK == 0)
        try:
            moe_cp_enabled = config.moe_cp_enabled
        except AttributeError:
            moe_cp_enabled = False
        checker.check(not moe_cp_enabled)
        # Replicated attention-TP duplicates logical tokens on every rank;
        # the DP=EP collective protocol requires disjoint rows.
        checker.check(not _uses_replicated_tp_tokens(config))
        checker.check(config.moe_inter_dim % FP8_BLOCK == 0)
        checker.check(torch.cuda.is_available() and is_sm120())
        checker.check(flashinfer_decode_available())

    def setup_weights(self, layer_weights: Dict) -> None:
        if _uses_replicated_tp_tokens(self.cfg):
            raise RuntimeError(
                "fp8_fp4_pure_dp does not support replicated attention-TP "
                "tokens (attn_tp_size > 1), which duplicate logical rows "
                "within each TP group and cannot enter the DP=EP collective "
                "protocol; configure a non-replicated decode topology"
            )
        self._chunk_tokens = _DECODE_CHUNK_TOKENS
        self._local_fi_chunk_tokens = LOCAL_FI_CHUNK_TOKENS
        self._experts = FlashInferDecodeExperts(
            local_expert_config(self.cfg),
            layer_weights,
            ep_size=self.cfg.ep_size,
            ep_rank=self.cfg.ep_rank,
        )

    def _validate_group(self):
        dist = torch.distributed
        if not dist.is_initialized():
            raise RuntimeError("SM120 decode requires an initialized EP group")
        group = dist.group.WORLD
        try:
            ep_rank = self.cfg.ep_rank
        except AttributeError:
            ep_rank = 0
        try:
            dp_size = self.cfg.dp_size
        except AttributeError:
            dp_size = self.cfg.ep_size
        try:
            tp_size = self.cfg.tp_size
        except AttributeError:
            tp_size = 1
        cache_key = (
            id(group),
            self.cfg.ep_size,
            ep_rank,
            dp_size,
            tp_size,
        )
        try:
            validated_key = self._validated_world_group_key
        except AttributeError:
            validated_key = None
        if validated_key != cache_key:
            validate_world_ep_topology(self.cfg, dist, group)
            self._validated_world_group_key = cache_key

    def _forward_routed(
        self,
        x,
        topk_weights,
        topk_ids,
        extra_expert_args,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ):
        plan = (
            extra_expert_args["decode_plan"]
            if extra_expert_args is not None and "decode_plan" in extra_expert_args
            else None
        )
        return self.forward(
            x, topk_weights, topk_ids, plan=plan, expert_load=expert_load
        )

    def _validate_eager_inputs(self, x, weights, indices) -> None:
        try:
            device = x.device
        except AttributeError:
            device = None
        if (
            _stream_is_capturing(device)
            or cuda_graph_warmup_forward_enabled()
            or type(x.size(0)) is not int
        ):
            raise RuntimeError(
                "fp8_fp4_pure_dp requires eager execution: CUDA graph capture, "
                "graph warmup, and symbolic row shapes are unsupported for the "
                "DP=EP decode collective protocol; set enable_cuda_graph=false"
            )
        if (
            weights.dim() != 2
            or indices.shape != weights.shape
            or weights.size(0) != x.size(0)
        ):
            raise ValueError(
                "fp8_fp4_pure_dp requires 2-D routing weights and indices with "
                f"one row per token; got x={tuple(x.shape)}, "
                f"weights={tuple(weights.shape)}, indices={tuple(indices.shape)}"
            )

    def forward(
        self,
        x,
        weights,
        indices,
        *,
        plan: Optional[DecodeMoePlan] = None,
        expert_load: Optional[ExpertLoadContext] = None,
    ):
        self._validate_group()
        if plan is not None:
            plan.validate_rows(x)
            if not plan.fixed:
                self._validate_eager_inputs(x, weights, indices)
                valid = plan.valid_rows[:, None]
                masked_weights = torch.where(valid, weights, 0.0)
                masked_indices = torch.where(valid, indices, -1)
                return self._forward_all_to_all(
                    x, masked_weights, masked_indices, expert_load=expert_load
                )
            if x.ndim != 2 or x.size(1) != self.cfg.dim or x.dtype != torch.bfloat16:
                raise ValueError(
                    "fp8_fp4_pure_dp fixed execution requires BF16 [rows, hidden] inputs"
                )
            if weights.shape != indices.shape or weights.shape != (
                x.size(0),
                self.cfg.moe_k,
            ):
                raise ValueError(
                    "fp8_fp4_pure_dp fixed routing must match planned rows and TopK"
                )
            return self._forward_fixed(
                x, weights, indices, plan, expert_load=expert_load
            )
        self._validate_eager_inputs(x, weights, indices)
        return self._forward_all_to_all(x, weights, indices, expert_load=expert_load)

    def _forward_fixed(
        self,
        x,
        weights,
        indices,
        plan: DecodeMoePlan,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        g = local_decode_geometry(self.cfg, int(x.size(0)))
        ws = (
            workspace_for(self.cfg)
            .get_or_create(Fp8Fp4DecodeGraphWorkspace)
            .get_for_plan(plan, g, x.device, ep_rank=self.cfg.ep_rank)
        )
        group = torch.distributed.group.WORLD
        pack_fixed_payload(
            x, weights, indices, plan.valid_rows, ws.payload, g.total_experts
        )
        torch.distributed.all_gather_into_tensor(ws.gathered, ws.payload, group=group)
        unpack_gathered_payload(ws, g.hidden, g.topk)
        if expert_load is not None:
            expert_load.record_ids(ws.unpacked_ids - int(self.cfg.local_expert_start))
        self._experts.forward_quantized_bf16(
            ws.unpacked_x,
            ws.unpacked_sf,
            ws.unpacked_weights,
            ws.unpacked_ids,
            output=ws.partial,
            workspace_buffer=ws.fi_workspace,
            tune_max_num_tokens=g.rows,
        )
        torch.distributed.all_to_all_single(ws.returned, ws.partial, group=group)
        return fp32_peer_sum(ws.returned, g.world, ws.output)

    def _forward_all_to_all(
        self,
        x,
        weights,
        indices,
        recv_counts=None,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        from flashinfer import mxfp8_quantize

        dist = torch.distributed
        group = dist.group.WORLD
        world = dist.get_world_size(group)
        cfg = self.cfg
        experts_per_rank = cfg.n_routed_experts // world
        send_counts = [int(x.size(0))] * world
        rank = dist.get_rank(group)
        counts_cache = None
        cache_key = None
        gathered_fresh = False
        if recv_counts is None:
            counts_cache = get_eager_a2a_recv_counts_cache()
            cache_key = (id(group), world, send_counts[0])
            if counts_cache is not None and cache_key in counts_cache:
                recv_counts = counts_cache[cache_key]
            else:
                local_count = torch.tensor(
                    [send_counts[0]], dtype=torch.int64, device=x.device
                )
                gathered = torch.empty(world, 1, dtype=torch.int64, device=x.device)
                dist.all_gather_into_tensor(gathered, local_count, group=group)
                recv_counts = [int(v) for v in gathered.view(-1).cpu().tolist()]
                gathered_fresh = True
        if (
            len(recv_counts) != world
            or any(type(c) is not int or c < 0 for c in recv_counts)
            or recv_counts[rank] != int(x.size(0))
        ):
            raise RuntimeError(
                f"SM120 MoE received invalid token counts: counts={recv_counts!r}, "
                f"world={world}, rank={rank}, local_tokens={int(x.size(0))}; "
                "all EP ranks must use the same eager collective protocol"
            )
        if gathered_fresh and counts_cache is not None and cache_key is not None:
            counts_cache[cache_key] = list(recv_counts)
        if not any(recv_counts):
            return torch.empty_like(x, dtype=torch.float32)
        if _a2a_payload_bound_exceeded(recv_counts):
            chunk_tokens = min(
                self._chunk_tokens, max(1, _A2A_PAYLOAD_TOKEN_BOUND // world)
            )
            output = torch.empty_like(x, dtype=torch.float32)
            # Every rank derives the same rounds, including ranks with no rows.
            for begin in range(0, max(recv_counts), chunk_tokens):
                end = begin + chunk_tokens
                chunk_counts = [
                    max(0, min(count - begin, chunk_tokens)) for count in recv_counts
                ]
                output[begin:end] = self._forward_all_to_all(
                    x[begin:end],
                    weights[begin:end],
                    indices[begin:end],
                    chunk_counts,
                    expert_load=expert_load,
                )
            return output
        x_end = int(x.size(1))
        scale_cols = x_end // 32
        topk = weights.size(1)
        scale_end, weight_end, payload_cols = decode_payload_offsets(x_end, topk)
        if x.size(0):
            x_fp8, x_scale = mxfp8_quantize(x.contiguous(), is_sf_swizzled_layout=False)
            if x_scale.dtype != torch.uint8:
                x_scale = x_scale.view(torch.uint8)
            x_scale = x_scale.reshape(x.size(0), scale_cols)
        else:
            # Empty ranks must still exchange and compute peer tokens, but a
            # zero-row quantizer launch is invalid on the current provider.
            x_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            x_scale = torch.empty((0, scale_cols), dtype=torch.uint8, device=x.device)
        indices_i32 = indices.to(torch.int32)
        destination = torch.div(
            indices, experts_per_rank, rounding_mode="floor"
        ).clamp_(0, world - 1)
        recv_payload = torch.empty(
            (sum(recv_counts), payload_cols), dtype=torch.uint8, device=x.device
        )
        send_payload_by_peer = torch.empty(
            (world, int(x.size(0)), payload_cols), dtype=torch.uint8, device=x.device
        )
        send_payload_by_peer[:, :, :x_end].copy_(x_fp8.view(torch.uint8))
        send_payload_by_peer[:, :, x_end:scale_end].copy_(x_scale)
        del x_fp8, x_scale
        send_weights = send_payload_by_peer[:, :, scale_end:weight_end].view(
            torch.float32
        )
        send_indices = send_payload_by_peer[:, :, weight_end:].view(torch.int32)
        for dst in range(world):
            owned = (destination == dst) & (indices >= 0)
            torch.where(
                owned, weights, torch.zeros_like(weights), out=send_weights[dst]
            )
            torch.where(
                owned,
                indices_i32,
                torch.full_like(indices_i32, -1),
                out=send_indices[dst],
            )
        del send_weights, send_indices
        send_payload = send_payload_by_peer.view(-1, payload_cols)
        dist.all_to_all_single(
            recv_payload,
            send_payload,
            output_split_sizes=recv_counts,
            input_split_sizes=send_counts,
            group=group,
        )
        del send_payload, send_payload_by_peer
        combine_payload = self._compute_received(
            recv_payload,
            sum(recv_counts),
            x,
            x_end,
            scale_end,
            weight_end,
            expert_load=expert_load,
        )
        del recv_payload
        returned_payload = torch.empty(
            (world * int(x.size(0)), int(combine_payload.size(1))),
            dtype=combine_payload.dtype,
            device=x.device,
        )
        dist.all_to_all_single(
            returned_payload,
            combine_payload,
            output_split_sizes=send_counts,
            input_split_sizes=recv_counts,
            group=group,
        )
        del combine_payload
        if not x.size(0):
            return torch.empty_like(x, dtype=torch.float32)
        output = torch.empty_like(x, dtype=torch.float32)
        return fp32_peer_sum(returned_payload, world, output)

    def _compute_received(
        self,
        recv_buf,
        n_rows,
        x,
        x_end,
        scale_end,
        weight_end,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ):
        cfg = self.cfg
        recv_x = recv_buf[:, :x_end].contiguous().view(torch.float8_e4m3fn)
        recv_scale = recv_buf[:, x_end:scale_end].contiguous()
        recv_w = recv_buf[:, scale_end:weight_end].contiguous().view(torch.float32)
        recv_i = recv_buf[:, weight_end:].contiguous().view(torch.int32)
        try:
            total_experts = int(cfg.n_routed_experts)
        except AttributeError:
            total_experts = 0
        valid = (
            (recv_i >= cfg.local_expert_start)
            & (recv_i < cfg.local_expert_start + cfg.n_local_experts)
            & (recv_w != 0)
        )
        local_w = torch.where(valid, recv_w, 0.0)
        global_ids = torch.where(valid, recv_i, -1)
        if expert_load is not None:
            expert_load.record_ids(global_ids - int(cfg.local_expert_start))
        try:
            local_fi_chunk_tokens = int(self._local_fi_chunk_tokens)
        except AttributeError:
            local_fi_chunk_tokens = LOCAL_FI_CHUNK_TOKENS
        chunk_tokens = min(local_fi_chunk_tokens, int(self._chunk_tokens))
        ws_holder = workspace_for(cfg).get_or_create(Fp8Fp4DecodeGraphWorkspace)
        out = torch.empty(
            (n_rows, int(x.size(1))), dtype=torch.bfloat16, device=x.device
        )
        for begin in range(0, n_rows, chunk_tokens):
            end = min(begin + chunk_tokens, n_rows)
            slab = ws_holder.get_eager_fi_workspace(
                end - begin,
                int(x.size(1)),
                cfg.moe_inter_dim,
                total_experts,
                int(local_w.size(1)),
                world=int(cfg.ep_size),
                ep_rank=int(cfg.ep_rank),
                device=x.device,
            )
            self._experts.forward_quantized_bf16(
                recv_x[begin:end],
                recv_scale[begin:end],
                local_w[begin:end],
                global_ids[begin:end],
                output=out[begin:end],
                workspace_buffer=slab,
                tune_max_num_tokens=end - begin,
            )
        return out
