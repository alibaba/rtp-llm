"""Token chunking and synchronized EP execution for FP8/FP4 MoE layers."""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import singledispatch
from typing import Callable, ContextManager, Dict, Iterable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import (
    DecodeMoePlan,
    cache_eager_a2a_recv_counts,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.layer import (
    Fp8Fp4MoeLayer,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
)
from rtp_llm.models_py.utils.cuda_graph_warmup import stream_is_capturing
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext

DEFAULT_MOE_CHUNK_TOKENS = 16384
Observer = Callable[[str, torch.Tensor], None]
ObserverFactory = Callable[[Optional[torch.Tensor]], Optional[Observer]]
_CHUNKED_MOE_LOGGED = False
_SYNCHRONIZED_CHUNK_TOKENS: ContextVar[Optional[int]] = ContextVar(
    "moe_synchronized_chunk_tokens", default=None
)

_MOE_DECODE_FORWARD: ContextVar[bool] = ContextVar("moe_decode_forward", default=False)
_STANDALONE_CHUNK_STRATEGIES = frozenset({"mega_moe", "mega_moe_se"})
_DEFAULT_MOE_WORKSPACE = MoeWorkspace()


def _requires_synchronized_chunks(
    layer: nn.Module, *, mega_strategies: frozenset[str] = _STANDALONE_CHUNK_STRATEGIES
) -> bool:
    """Whether every EP rank must run the same number of eager MoE chunks."""
    try:
        strategy_name = layer.strategy_name
    except AttributeError:
        strategy_name = None
    return strategy_name in mega_strategies


def moe_decode_forward() -> bool:
    return _MOE_DECODE_FORWARD.get()


def planned_moe_tokens() -> Optional[int]:
    return _SYNCHRONIZED_CHUNK_TOKENS.get()


def synchronize_moe_forward_plan(
    tokens: int, is_prefill: bool, device: torch.device
) -> tuple[int, bool]:
    """Plan colocated EP work outside graph capture, including decode ranks."""
    plan = torch.tensor([tokens, int(is_prefill)], dtype=torch.int64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(plan, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
    max_tokens, any_prefill = plan.tolist()
    return max_tokens, bool(any_prefill)


def synchronize_moe_chunk_tokens(tokens: int, device: torch.device) -> int:
    """Use the layer-stack plan or synchronize a standalone EP invocation."""
    if moe_decode_forward():
        return tokens
    planned = planned_moe_tokens()
    if planned is not None:
        return planned
    if not dist.is_available() or not dist.is_initialized() or stream_is_capturing():
        return tokens
    count = torch.tensor(tokens, dtype=torch.int64, device=device)
    dist.all_reduce(count, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
    return int(count.item())


def _should_chunk_moe(
    tokens: int,
    capacity: int,
    *,
    is_decode_forward: bool = False,
    chunking_enabled: bool = True,
    single_round_dispatch: bool = False,
) -> bool:
    if capacity <= 0:
        raise ValueError(f"max_tokens_per_rank must be positive, got {capacity}")
    capturing = stream_is_capturing()
    if (is_decode_forward and not single_round_dispatch) or capturing:
        if tokens > capacity:
            mode = "CUDA graph capture" if capturing else "decode"
            raise ValueError(
                f"{mode} MoE input tokens={tokens} exceeds "
                f"max_tokens_per_rank={capacity}"
            )
        return False
    return chunking_enabled and tokens > capacity and not single_round_dispatch


def run_moe_chunks(
    x: torch.Tensor,
    capacity: int,
    call_chunk: Callable[[int, int, Optional[torch.Tensor]], Optional[torch.Tensor]],
    *,
    is_decode_forward: bool = False,
    chunking_enabled: bool = True,
    synchronized_tokens: Optional[int] = None,
    single_round_dispatch: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute the same token chunks on every EP rank, including empty ranks.

    ``call_chunk(start, end, out_view)`` may write into ``out_view`` or return
    a result to copy there. With no supplied output, an unchunked invocation
    returns the callback's tensor directly; chunked calls get fresh storage.
    A supplied token plan avoids another collective at each layer.
    """
    tokens = x.size(0)
    # Validate fixed-shape calls before synchronizing or invoking the backend.
    _should_chunk_moe(
        tokens,
        capacity,
        is_decode_forward=is_decode_forward,
        chunking_enabled=chunking_enabled,
        single_round_dispatch=single_round_dispatch,
    )
    fixed_shape = is_decode_forward or stream_is_capturing()
    if fixed_shape or not chunking_enabled:
        chunk_tokens = tokens
    elif synchronized_tokens is not None:
        chunk_tokens = max(tokens, int(synchronized_tokens))
    else:
        chunk_tokens = synchronize_moe_chunk_tokens(tokens, x.device)

    def invoke(start: int, end: int, output: Optional[torch.Tensor]) -> torch.Tensor:
        result = call_chunk(start, end, output)
        if output is None:
            if result is None:
                raise ValueError("MoE chunk callback must return a tensor without out")
            return result
        if result is not None and result is not output:
            output.copy_(result)
        return output

    if not _should_chunk_moe(
        chunk_tokens,
        capacity,
        is_decode_forward=is_decode_forward,
        chunking_enabled=chunking_enabled,
        single_round_dispatch=single_round_dispatch,
    ):
        return invoke(0, tokens, out)

    global _CHUNKED_MOE_LOGGED
    if not _CHUNKED_MOE_LOGGED:
        _CHUNKED_MOE_LOGGED = True
        logging.info(
            "[MoE] chunked forward: synchronized_tokens=%d chunk_tokens=%d",
            chunk_tokens,
            capacity,
        )
    output = torch.empty_like(x) if out is None else out
    for start in range(0, chunk_tokens, capacity):
        local_start = min(start, tokens)
        end = min(start + capacity, tokens)
        invoke(local_start, end, output[local_start:end])
    return output


def cp_padded_tokens_per_rank_bound(max_seq_len: int, cp_size: int) -> int:
    cp_size = max(int(cp_size), 1)
    max_seq_len = max(int(max_seq_len), 0)
    if cp_size <= 1 or max_seq_len == 0:
        return max_seq_len
    global_alignment = cp_size * 2
    padded_seq_len = (
        (max_seq_len + global_alignment - 1) // global_alignment
    ) * global_alignment
    return padded_seq_len // cp_size


def cp_padded_batch_tokens_per_rank_bound(
    max_batch_tokens: int, cp_size: int, max_batch_size: int
) -> int:
    """Bound a batch whose requests are padded independently for ZigZag CP.

    Each nonempty request adds at most ``2 * cp_size - 1`` padding tokens.
    The sum of padded lengths is a multiple of ``2 * cp_size``, so rounding
    this upper bound down gives an even rank-local row count.
    """
    max_batch_tokens = max(int(max_batch_tokens), 0)
    cp_size = max(int(cp_size), 1)
    if cp_size == 1:
        return max_batch_tokens
    max_batch_size = min(max(int(max_batch_size), 1), max_batch_tokens)
    alignment = 2 * cp_size
    return 2 * ((max_batch_tokens + max_batch_size * (alignment - 1)) // alignment)


def resolve_moe_max_tokens_per_rank(
    max_seq_len: int,
    current_max_tokens_per_rank: int,
    cp_size: int,
    max_generate_batch_size: int,
    *,
    max_context_batch_size: int = 1,
    is_decode_role: bool = False,
    is_speculative: bool = False,
    gen_num_per_cycle: int = 0,
    chunking_enabled: bool = True,
    chunk_tokens: int = DEFAULT_MOE_CHUNK_TOKENS,
) -> int:
    max_generate_batch_size = int(max_generate_batch_size)
    if max_generate_batch_size <= 0:
        raise ValueError(
            f"max_generate_batch_size must be positive, got {max_generate_batch_size}"
        )
    if is_decode_role:
        tokens_per_batch = max(int(gen_num_per_cycle) + 1, 1) if is_speculative else 1
        return max_generate_batch_size * tokens_per_batch

    budget = int(current_max_tokens_per_rank)
    cp_size = max(int(cp_size), 1)
    if cp_size > 1:
        # The incoming scheduler budget is global, before per-request zigzag
        # padding. Each of B requests can add at most (2 * CP - 1) tokens;
        # the padded total is a multiple of 2 * CP. Bound both that total
        # and B maximum-length requests, then apply the MoE chunk limit.
        batch_size = min(max(int(max_context_batch_size), 1), max(budget, 0))
        budget = min(
            cp_padded_tokens_per_rank_bound(max_seq_len, cp_size) * batch_size,
            cp_padded_batch_tokens_per_rank_bound(budget, cp_size, batch_size),
        )
    # A disabled/zero prefill budget must not create zero-sized runtime buffers.
    return max(min(budget, chunk_tokens) if chunking_enabled else budget, 1)


@singledispatch
def _uses_chunked_mega_moe(layer: nn.Module) -> bool:
    return False


@contextmanager
def synchronized_moe_chunk_plan(
    layers: Iterable[nn.Module],
    tokens: int,
    device: torch.device,
    *,
    is_decode_forward: bool = False,
    synchronized_tokens: Optional[int] = None,
):
    """Share one EP MAX token count across all prefill layers and recipes."""
    phase_token = _MOE_DECODE_FORWARD.set(is_decode_forward)
    plan_token = None
    try:
        modules = (
            getattr(layer, "ffn", getattr(layer, "mlp", layer)) for layer in layers
        )
        # Generic model layers own a FusedMoe whose prepared executor chunks;
        # DeepSeek's specialized layers own chunking directly.
        modules = (
            (layer, getattr(getattr(layer, "fused_moe", None), "fused_experts", layer))
            for layer in modules
        )
        needs_sync = not is_decode_forward and any(
            _uses_chunked_mega_moe(layer)
            or (
                not getattr(executor, "_is_decode_role", False)
                and getattr(executor, "_prepared_policy", None) is not None
            )
            for layer, executor in modules
        )
        if needs_sync:
            plan_token = _SYNCHRONIZED_CHUNK_TOKENS.set(
                synchronized_tokens
                if synchronized_tokens is not None
                else synchronize_moe_chunk_tokens(tokens, device)
            )
        with cache_eager_a2a_recv_counts() if is_decode_forward else nullcontext():
            yield
    finally:
        if plan_token is not None:
            _SYNCHRONIZED_CHUNK_TOKENS.reset(plan_token)
        _MOE_DECODE_FORWARD.reset(phase_token)


class ChunkedFp8Fp4MoeLayer(nn.Module):
    """Run a canonical FP8/FP4 MoE layer within its per-rank token capacity."""

    def __init__(
        self,
        layer_id: int,
        dim: int,
        moe_inter_dim: int,
        n_routed_experts: int,
        n_activated_experts: int,
        n_shared_experts: int,
        score_func: str,
        route_scale: float,
        swiglu_limit: float,
        n_hash_layers: int,
        vocab_size: int,
        layer_weights: Optional[Dict] = None,
        ep_size: int = 1,
        ep_rank: int = 0,
        world_size: Optional[int] = None,
        world_rank: Optional[int] = None,
        max_tokens_per_rank: int = 8192,
        is_decode_role: bool = False,
        strategy: Optional[str] = None,
        n_physical_experts: Optional[int] = None,
        *,
        chunking_enabled: bool = True,
        model_type: str = "generic_fp8_fp4_moe",
        moe_w1_layout: str = "up_gate",
        has_shared_expert_gate: bool = False,
        observer_factory: Optional[ObserverFactory] = None,
        record_function_scope: Callable[[], ContextManager] = nullcontext,
        moe_cp_enabled: bool = False,
        moe_cp_size: int = 1,
        moe_tp_size: int = 1,
        moe_tp_rank: int = 0,
        attn_tp_size: int = 1,
        moe_workspace=None,
        moe_rank_layout: Optional[RankLayout] = None,
        allow_collective_fp8_fp4: bool = False,
        stabilize_small_batch_routing: bool = False,
    ) -> None:
        super().__init__()
        if layer_weights is None:
            raise ValueError("ChunkedFp8Fp4MoeLayer requires per-layer weights")
        self.layer_id = int(layer_id)
        self.dim = int(dim)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self._is_decode_role = bool(is_decode_role)
        self.chunking_enabled = chunking_enabled
        self._observer_factory = observer_factory
        self._record_function_scope = record_function_scope
        self._moe_workspace = (
            moe_workspace if moe_workspace is not None else _DEFAULT_MOE_WORKSPACE
        )
        self._moe = Fp8Fp4MoeLayer(
            layer_id=layer_id,
            dim=dim,
            moe_inter_dim=moe_inter_dim,
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            n_shared_experts=n_shared_experts,
            score_func=score_func,
            route_scale=route_scale,
            swiglu_limit=swiglu_limit,
            n_hash_layers=n_hash_layers,
            vocab_size=vocab_size,
            layer_weights=layer_weights,
            ep_size=ep_size,
            ep_rank=ep_rank,
            world_size=world_size,
            world_rank=world_rank,
            max_tokens_per_rank=max_tokens_per_rank,
            strategy=strategy or "auto",
            model_type=model_type,
            warmup_include_capacity=chunking_enabled and not is_decode_role,
            moe_w1_layout=moe_w1_layout,
            has_shared_expert_gate=has_shared_expert_gate,
            physical_expert_num=n_physical_experts,
            is_decode_role=is_decode_role,
            moe_cp_enabled=moe_cp_enabled,
            moe_cp_size=moe_cp_size,
            moe_tp_size=moe_tp_size,
            moe_tp_rank=moe_tp_rank,
            attn_tp_size=attn_tp_size,
            moe_rank_layout=moe_rank_layout,
            moe_workspace=self._moe_workspace,
            allow_collective_fp8_fp4=allow_collective_fp8_fp4,
            stabilize_small_batch_routing=stabilize_small_batch_routing,
        )
        self.strategy_name = self._moe.strategy_name

    @property
    def fused_moe(self):
        return self._moe.fused_moe

    @property
    def gate(self):
        return self._moe.gate

    @property
    def shared_experts(self):
        return self._moe.shared_experts

    @property
    def _fused_experts(self):
        try:
            return self._moe.fused_moe.fused_experts
        except AttributeError:
            return None

    @property
    def requires_oom_defrag_retry(self) -> bool:
        try:
            return bool(self._fused_experts.requires_oom_defrag_retry)
        except AttributeError:
            return False

    @property
    def defrag_on_large_prefill(self) -> bool:
        try:
            return bool(self._fused_experts.defrag_on_large_prefill)
        except AttributeError:
            return False

    def _single_round_dispatch(self) -> bool:
        try:
            return self._fused_experts.single_round_dispatch is True
        except AttributeError:
            return False

    def _should_chunk(self, tokens: int, *, is_decode_forward: bool = False) -> bool:
        return _should_chunk_moe(
            tokens,
            self.max_tokens_per_rank,
            is_decode_forward=self._is_decode_role or is_decode_forward,
            chunking_enabled=self.chunking_enabled,
            single_round_dispatch=self._single_round_dispatch(),
        )

    def _synchronized_chunk_tokens(
        self,
        tokens: int,
        device: torch.device,
        *,
        is_decode_forward: bool = False,
    ) -> int:
        if (
            self._is_decode_role
            or is_decode_forward
            or not self.chunking_enabled
            or not dist.is_available()
            or not dist.is_initialized()
        ):
            return tokens
        planned = planned_moe_tokens()
        if planned is not None:
            from rtp_llm.config.mega_moe import is_mega_moe_strategy

            if is_mega_moe_strategy(self.strategy_name):
                return planned
            return tokens
        if not _requires_synchronized_chunks(self):
            return tokens
        return synchronize_moe_chunk_tokens(tokens, device)

    def _get_or_create_final_out(
        self,
        capacity: int,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        try:
            workspace = self._moe_workspace
        except AttributeError:
            workspace = None
        if workspace is None:
            workspace = _DEFAULT_MOE_WORKSPACE
            self._moe_workspace = workspace
        return workspace.get_or_update(
            "fp8_fp4_final_out",
            device,
            (dim, dtype),
            is_usable=lambda cached: cached.size(0) >= capacity,
            build=lambda _prev, _capturing, _graph: torch.empty(
                (max(capacity, 1), dim), dtype=dtype, device=device
            ),
        )

    def _observer(self, positions: Optional[torch.Tensor]):
        return self._observer_factory(positions) if self._observer_factory else None

    def _call_moe(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        *,
        observer: Optional[Callable[[str, torch.Tensor], None]] = None,
        out: Optional[torch.Tensor] = None,
        expert_load: Optional[ExpertLoadContext] = None,
        decode_plan: Optional[DecodeMoePlan] = None,
    ) -> torch.Tensor:
        with self._record_function_scope():
            return self._moe(
                x,
                input_ids,
                observer=observer,
                out=out,
                expert_load=expert_load,
                **({"decode_plan": decode_plan} if decode_plan is not None else {}),
            )

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        *,
        is_decode_forward: bool = False,
        positions: Optional[torch.Tensor] = None,
        expert_load: Optional[ExpertLoadContext] = None,
        decode_plan: Optional[DecodeMoePlan] = None,
    ) -> torch.Tensor:
        is_decode_forward = is_decode_forward or moe_decode_forward()
        shape = x.shape
        flat_x = x.reshape(-1, self.dim)
        flat_ids = None if input_ids is None else input_ids.reshape(-1)
        if flat_ids is not None and flat_ids.numel() != flat_x.size(0):
            raise ValueError(
                f"input_ids has {flat_ids.numel()} tokens, expected {flat_x.size(0)}"
            )
        observer = self._observer(positions)
        if decode_plan is not None:
            # Captured layers write into their own workspace and retain the
            # output tensor needed by the next layer across replay.
            return self._call_moe(
                flat_x,
                flat_ids,
                observer=observer,
                expert_load=expert_load,
                decode_plan=decode_plan,
            ).view(shape)
        synchronized_tokens = self._synchronized_chunk_tokens(
            flat_x.size(0),
            flat_x.device,
            is_decode_forward=is_decode_forward,
        )
        chunked = self._should_chunk(
            max(flat_x.size(0), synchronized_tokens),
            is_decode_forward=is_decode_forward,
        )
        output = self._get_or_create_final_out(
            max(flat_x.size(0), self.max_tokens_per_rank),
            self.dim,
            flat_x.dtype,
            flat_x.device,
        )[: flat_x.size(0)]

        def call_chunk(start, end, out_view):
            chunk_ids = None if flat_ids is None else flat_ids[start:end]
            chunk_observer = observer
            if observer is not None and chunked:
                chunk_positions = (
                    positions[start:end] if positions is not None else None
                )
                chunk_observer = self._observer(chunk_positions)
            if chunk_observer is None:
                return self._call_moe(
                    flat_x[start:end], chunk_ids, out=out_view, expert_load=expert_load
                )
            return self._call_moe(
                flat_x[start:end],
                chunk_ids,
                observer=chunk_observer,
                out=out_view,
                expert_load=expert_load,
            )

        run_moe_chunks(
            flat_x,
            self.max_tokens_per_rank,
            call_chunk,
            is_decode_forward=self._is_decode_role or is_decode_forward,
            chunking_enabled=chunked,
            synchronized_tokens=synchronized_tokens,
            single_round_dispatch=self._single_round_dispatch(),
            out=output,
        )
        return output.view(shape)


@_uses_chunked_mega_moe.register
def _chunked_fp8_fp4_uses_mega_moe(layer: ChunkedFp8Fp4MoeLayer) -> bool:
    from rtp_llm.config.mega_moe import is_mega_moe_strategy

    return (
        not layer._is_decode_role
        and layer.chunking_enabled
        and is_mega_moe_strategy(layer.strategy_name)
    )
