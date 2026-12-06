"""Collective FP8-activation x MXFP4-weight MoE executor for pure-CP EP > 1.

This executor runs only for pure context-parallel prefill
(``cp_size == moe_tp_size == ep_size``): all-gather tokens over the owning
stage's TP group, compute a partial routed sum over the local experts via
:class:`GroupedFp4Executor`, and reduce-scatter back to the local
CP shard (eager only).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    _get_group,
    all_gather,
    reduce_scatter,
)
from rtp_llm.models_py.distributed.ordered_reduce_scatter import ordered_reduce_scatter
from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.models_py.kernels.cuda.quant_layouts import FP8_BLOCK
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.models_py.utils.cuda_graph_warmup import cuda_graph_warmup_forward_enabled
from rtp_llm.models_py.utils.cuda_graph_warmup import (
    stream_is_capturing as _stream_is_capturing,
)
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext
from rtp_llm.models_py.utils.profiler import record_function_range

from .fp8_fp4_base import Fp8Fp4ExecutorBase, local_expert_config
from .grouped_fp4 import GroupedFp4Executor, _has_fp8_fp4_grouped_kernel

_CP_LOGGED = False


def is_pure_cp(config) -> bool:
    try:
        cp_size = int(config.moe_cp_size)
    except AttributeError:
        cp_size = 1
    try:
        cp_enabled = config.moe_cp_enabled
    except AttributeError:
        cp_enabled = False
    if not cp_enabled or cp_size <= 1:
        return False
    try:
        moe_tp_size = int(config.moe_tp_size)
    except AttributeError:
        moe_tp_size = 1
    return bool(cp_size == moe_tp_size == int(config.ep_size))


def pure_cp_group_ranks(config) -> list[int]:
    """Resolve the ranks that share this layer's CP and expert partitions."""
    try:
        configured_layout = config.moe_rank_layout
    except AttributeError:
        configured_layout = None
    layout = configured_layout or RankLayout(
        world_size=config.world_size, tp_size=config.ep_size
    )
    if (
        layout.world_size() != config.world_size
        or layout.dp_size != 1
        or layout.tp_size != config.ep_size
        or layout.pp_size not in (1, 2)
        or (
            layout.pp_size == 2
            and (config.ep_size not in (2, 4) or config.is_decode_role)
        )
    ):
        raise ValueError(f"unsupported SM120 pure-CP rank layout {layout}")
    world_rank = config.world_rank
    expert_rank = layout.ep_rank_of(world_rank, config.ep_size)
    tp_rank = layout.rank_in_group(Group.TP, world_rank)
    if expert_rank != config.ep_rank or tp_rank != config.moe_tp_rank:
        raise ValueError(
            f"SM120 pure-CP rank {world_rank} layout disagrees with config: "
            f"expert_rank={expert_rank} (config.ep_rank={config.ep_rank}), "
            f"tp_rank={tp_rank} (config.moe_tp_rank={config.moe_tp_rank})"
        )
    return layout.group_of(Group.TP, world_rank)


def validate_cp_ep_topology(config, dist, group) -> int:
    expected = pure_cp_group_ranks(config)
    members = dist.get_process_group_ranks(group)
    world_size = dist.get_world_size()
    world_rank = dist.get_rank()
    if (
        world_size != config.world_size
        or world_rank != config.world_rank
        or members != expected
    ):
        raise RuntimeError(
            "SM120 CP/EP collective topology requires "
            f"WORLD size/rank {config.world_size}/{config.world_rank} and "
            f"stage TP members {expected}; got {world_size}/{world_rank} and {members}"
        )
    return len(expected)


def _resolve_cp_group(executor) -> tuple[Any, int]:
    process_group = _get_group(Group.TP)
    try:
        cached = executor._cp_group_binding
    except AttributeError:
        cached = None
    if cached is not None and cached[0] is process_group:
        return cached
    world = validate_cp_ep_topology(executor.cfg, torch.distributed, process_group)
    binding = (process_group, world)
    executor._cp_group_binding = binding
    return binding


def mask_to_local_experts(config, weights, indices):
    """Zero non-local slots, remap global ids to ``[0, n_local)``, and mark non-local as ``-1``."""
    n_local = int(config.n_local_experts)
    local_ids = indices.to(torch.int64) - int(config.local_expert_start)
    valid = (local_ids >= 0) & (local_ids < n_local)
    local_weights = weights * valid.to(weights.dtype)
    return local_weights, torch.where(valid, local_ids, -1)


class Fp8Fp4EpGatherReduceExecutor(Fp8Fp4ExecutorBase):
    """Collective FP8/FP4 pure-CP EP with DeepGEMM grouped local experts."""

    preserve_output_dtype = True
    use_batch_invariant_cp_gate = True

    # Keep empty execution inside this executor so empty inputs still return float32
    # (preserve_output_dtype); CP ranks enter with equal local chunk counts, so 0 rows
    # is always stage-wide.
    execute_empty_inputs = True

    @classmethod
    def check_conditions(cls, checker: Any, config) -> None:
        super().check_conditions(checker, config)
        checker.check(config.ep_size > 1)
        checker.check(is_pure_cp(config))
        try:
            pure_cp_group_ranks(config)
        except ValueError as error:
            checker.check(False, rank_layout_error=str(error))
        checker.check(config.dim % FP8_BLOCK == 0)
        checker.check(config.moe_inter_dim % FP8_BLOCK == 0)
        checker.check(0 < int(config.moe_k) <= 32)
        try:
            data_type = config.data_type
        except AttributeError:
            data_type = None
        try:
            data_type_name = data_type.name
        except AttributeError:
            data_type_name = None
        checker.check(data_type == torch.bfloat16 or data_type_name == "TYPE_BF16")
        checker.check(torch.cuda.is_available() and is_sm120())
        checker.check(_has_fp8_fp4_grouped_kernel())

    def setup_weights(self, layer_weights: Dict) -> None:
        self._cp_group_binding = None
        if not is_pure_cp(self.cfg):
            raise ValueError(
                "Fp8Fp4EpGatherReduceExecutor requires a pure context-parallel "
                "topology (moe_cp_enabled=True and cp_size == moe_tp_size == ep_size)"
            )
        self._local = GroupedFp4Executor(
            local_expert_config(self.cfg), self.quant_config, layer_weights
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        try:
            device = x.device
        except AttributeError:
            device = None
        if _stream_is_capturing(device) or cuda_graph_warmup_forward_enabled():
            raise RuntimeError(
                "SM120 CP prefill requires eager execution; disable CUDA graph "
                "capture and graph warmup for this role"
            )
        return self._forward_cp_reduce_scatter(
            x, weights, indices, expert_load=expert_load
        )

    def _forward_cp_reduce_scatter(
        self,
        x,
        weights,
        indices,
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        global _CP_LOGGED
        if not _CP_LOGGED:
            _CP_LOGGED = True
            logging.info(
                "[FP8/FP4 MoE] CP all_gather + reduce_scatter: cp_size=%d "
                "local_tokens=%d hidden=%d",
                int(self.cfg.moe_cp_size),
                x.size(0),
                x.size(1),
            )
        # Caller contract: every rank in Group.TP enters with identical rows_local
        # (guaranteed by ZigZag CP / synchronized_moe_chunk_plan), so 0 rows is stage-wide.
        if x.size(0) == 0:
            return torch.empty(x.shape, dtype=torch.float32, device=x.device)
        process_group, world = _resolve_cp_group(self)
        # The layer owns outer chunking; keep one collective/compute pass per
        # chunk.
        with record_function_range("moe.fp8_fp4.cp_gather_reduce"):
            x_full = all_gather(x, group=Group.TP)
            weights_full = all_gather(weights, group=Group.TP)
            indices_full = all_gather(indices, group=Group.TP)
            local_weights, local_ids = mask_to_local_experts(
                self.cfg, weights_full, indices_full
            )
            if world & (world - 1):
                # The fixed reduction tree needs power-of-two groups. Other
                # valid CP groups use ordinary destination order and NCCL.
                partial = self._local.forward_eager(
                    x_full, local_weights, local_ids, expert_load=expert_load
                )
                return reduce_scatter(partial, group=Group.TP)
            # The producer writes bit-reversed destination shards so the
            # fixed FP32 reduction tree needs no separate layout conversion.
            partial = self._local.forward_eager(
                x_full,
                local_weights,
                local_ids,
                output_rank_count=world,
                expert_load=expert_load,
            )
            return ordered_reduce_scatter(partial, process_group)
