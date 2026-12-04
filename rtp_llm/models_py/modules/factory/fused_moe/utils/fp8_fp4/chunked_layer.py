"""Token chunking and synchronized EP execution for FP8/FP4 MoE layers."""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import singledispatch
from typing import Callable, ContextManager, Dict, Iterable, Optional, Sequence

import torch

from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext
import torch.distributed as dist
import torch.nn as nn

from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.layer import (
    Fp8Fp4MoeLayer,
)

DEFAULT_MOE_CHUNK_TOKENS = 16384
Observer = Callable[[str, torch.Tensor], None]
ObserverFactory = Callable[[Optional[torch.Tensor]], Optional[Observer]]
_FINAL_OUT_CACHE: dict[tuple, torch.Tensor] = {}
_CHUNKED_MOE_LOGGED = False
_SYNCHRONIZED_CHUNK_TOKENS: ContextVar[Optional[int]] = ContextVar(
    "moe_synchronized_chunk_tokens", default=None
)
_SYNCHRONIZED_RANK_COUNTS: ContextVar[Optional[tuple[int, ...]]] = ContextVar(
    "moe_synchronized_rank_counts", default=None
)

_MOE_DECODE_FORWARD: ContextVar[bool] = ContextVar("moe_decode_forward", default=False)


def moe_decode_forward() -> bool:
    return _MOE_DECODE_FORWARD.get()


def planned_moe_tokens() -> Optional[int]:
    return _SYNCHRONIZED_CHUNK_TOKENS.get()


def planned_moe_rank_counts() -> Optional[tuple[int, ...]]:
    return _SYNCHRONIZED_RANK_COUNTS.get()


_PINNED_MAX_BUFFERS: Dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_pinned_max_buffers(
    device: torch.device, length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, length)
    if key in _PINNED_MAX_BUFFERS:
        return _PINNED_MAX_BUFFERS[key]
    with torch.inference_mode(False):
        host_buf = torch.empty((length,), dtype=torch.int64, pin_memory=True)
        dev_buf = torch.empty((length,), dtype=torch.int64, device=device)
    _PINNED_MAX_BUFFERS[key] = (host_buf, dev_buf)
    return host_buf, dev_buf


def _resolve_group_shape(pg: object) -> Optional[tuple[int, int]]:
    """Return ``(size, rank)`` for real process groups; mocks return ``None``."""
    try:
        size = int(pg.size())
        rank = int(pg.rank())
    except (AttributeError, ValueError, RuntimeError, TypeError):
        return None
    if size <= 0 or not (0 <= rank < size):
        return None
    return size, rank


def _all_reduce_stage_plan_int64(
    tokens: int, flags: Sequence[int], device: torch.device
) -> tuple[int, list[int], Optional[tuple[int, ...]]]:
    """All-reduce forward plan bounds and optional per-rank counts via CPU Gloo."""
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.distributed.rank_layout import Group

    header_len = 1 + len(flags)
    gloo_pg = collective_torch._stage_gloo_group
    if gloo_pg is not None:
        shape = _resolve_group_shape(gloo_pg)
        if shape is not None:
            pg_size, pg_rank = shape
            with torch.inference_mode(False):
                plan = torch.full(
                    (header_len + pg_size,), -1, dtype=torch.int64, device="cpu"
                )
                plan[0] = int(tokens)
                for idx, val in enumerate(flags):
                    plan[1 + idx] = int(val)
                plan[header_len + pg_rank] = int(tokens)
                dist.all_reduce(plan, op=dist.ReduceOp.MAX, group=gloo_pg)
                vals = [int(x) for x in plan.tolist()]
            raw_counts = vals[header_len:]
            rank_counts = tuple(raw_counts) if all(c >= 0 for c in raw_counts) else None
            return vals[0], vals[1:header_len], rank_counts

        values = [int(tokens), *(int(val) for val in flags)]
        with torch.inference_mode(False):
            plan = torch.tensor(values, dtype=torch.int64, device="cpu")
            dist.all_reduce(plan, op=dist.ReduceOp.MAX, group=gloo_pg)
            vals = [int(x) for x in plan.tolist()]
            return vals[0], vals[1:header_len], None

    values = [int(tokens), *(int(val) for val in flags)]
    pg: Optional[object] = dist.group.WORLD
    use_cpu = device.type != "cuda"
    if collective_torch._initialized:
        pg = collective_torch._get_group(Group.STAGE)
        if pg is None:
            return values[0], values[1:], None
        try:
            if pg.size() <= 1:
                return values[0], values[1:], None
        except (ValueError, RuntimeError, AttributeError):
            pass
        try:
            if dist.get_backend(pg) == "gloo":
                use_cpu = True
        except (ValueError, RuntimeError, AssertionError):
            pass
    else:
        try:
            if dist.get_world_size() <= 1:
                return values[0], values[1:], None
            if dist.get_backend() == "gloo":
                use_cpu = True
        except (ValueError, RuntimeError, AssertionError):
            # Tests may patch dist.is_initialized without creating a PG.
            pass

    if use_cpu or not torch.cuda.is_available():
        target_dev = torch.device("cpu") if use_cpu else device
        with torch.inference_mode(False):
            plan = torch.tensor(values, dtype=torch.int64, device=target_dev)
            dist.all_reduce(plan, op=dist.ReduceOp.MAX, group=pg)
            vals = [int(x) for x in plan.tolist()]
            return vals[0], vals[1:], None

    host_buf, dev_buf = _get_pinned_max_buffers(device, len(values))
    with torch.inference_mode(False):
        for idx, val in enumerate(values):
            host_buf[idx] = int(val)
        dev_buf.copy_(host_buf, non_blocking=True)
        dist.all_reduce(dev_buf, op=dist.ReduceOp.MAX, group=pg)
        host_buf.copy_(dev_buf, non_blocking=False)
        vals = [int(x) for x in host_buf.tolist()]
        return vals[0], vals[1:], None


def synchronize_moe_forward_plan_with_counts(
    tokens: int, is_prefill: bool, device: torch.device
) -> tuple[int, bool, Optional[tuple[int, ...]]]:
    """Plan colocated EP work outside graph capture and gather per-rank counts."""
    if not dist.is_available() or not dist.is_initialized():
        return int(tokens), bool(is_prefill), None
    max_tokens, flags, rank_counts = _all_reduce_stage_plan_int64(
        int(tokens), (int(is_prefill),), device
    )
    return max_tokens, bool(flags[0]), rank_counts


def synchronize_moe_forward_plan(
    tokens: int, is_prefill: bool, device: torch.device
) -> tuple[int, bool]:
    """Plan colocated EP work outside graph capture, including decode ranks.

    The reduction spans the EP stage (CPU Gloo when available), which covers
    every rank sharing the MoE collectives; single-rank worlds skip the
    collective entirely instead of paying a device round trip.
    """
    max_tokens, any_prefill, _ = synchronize_moe_forward_plan_with_counts(
        tokens, is_prefill, device
    )
    return max_tokens, any_prefill


def _synchronize_moe_chunk_plan_with_counts(
    tokens: int, device: torch.device
) -> tuple[int, Optional[tuple[int, ...]]]:
    if moe_decode_forward():
        return tokens, None
    planned = planned_moe_tokens()
    if planned is not None:
        return planned, planned_moe_rank_counts()
    if (
        not dist.is_available()
        or not dist.is_initialized()
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    ):
        return tokens, None
    max_tokens, _, rank_counts = _all_reduce_stage_plan_int64(int(tokens), (), device)
    return max_tokens, rank_counts


def synchronize_moe_chunk_tokens(tokens: int, device: torch.device) -> int:
    """Use the layer-stack plan or synchronize a standalone EP invocation."""
    max_tokens, _ = _synchronize_moe_chunk_plan_with_counts(tokens, device)
    return max_tokens


def _should_chunk_moe(
    tokens: int,
    capacity: int,
    *,
    is_decode_forward: bool = False,
    chunking_enabled: bool = True,
) -> bool:
    if capacity <= 0:
        raise ValueError(f"max_tokens_per_rank must be positive, got {capacity}")
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if is_decode_forward or capturing:
        if tokens > capacity:
            mode = "decode" if is_decode_forward else "CUDA graph capture"
            raise ValueError(
                f"{mode} MoE input tokens={tokens} exceeds "
                f"max_tokens_per_rank={capacity}"
            )
        return False
    return chunking_enabled and tokens > capacity


def run_moe_chunks(
    x: torch.Tensor,
    capacity: int,
    call_chunk: Callable[[int, int, Optional[torch.Tensor]], Optional[torch.Tensor]],
    *,
    is_decode_forward: bool = False,
    chunking_enabled: bool = True,
    synchronized_tokens: Optional[int] = None,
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
    )
    fixed_shape = is_decode_forward or (
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )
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


def _get_or_create_final_out(
    capacity: int,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    key = (device, dim, dtype)
    cached = _FINAL_OUT_CACHE.get(key)
    if cached is None or cached.size(0) < capacity:
        cached = torch.empty((max(capacity, 1), dim), dtype=dtype, device=device)
        _FINAL_OUT_CACHE[key] = cached
    return cached


@singledispatch
def _uses_chunked_mega_moe(layer: nn.Module) -> bool:
    return False


def _unwrap_moe_layer(layer: object) -> object:
    """Resolve the decoder block's MoE submodule without AST reflection."""
    try:
        ffn = layer.ffn
    except AttributeError:
        ffn = None
    if ffn is not None:
        return ffn
    try:
        mlp = layer.mlp
    except AttributeError:
        mlp = None
    if mlp is not None:
        return mlp
    try:
        moe = layer.moe
    except AttributeError:
        moe = None
    if moe is not None:
        return moe
    return layer


def _unwrap_moe_executor(module: object) -> object:
    """Resolve generic FusedMoe's prepared executor without AST reflection."""
    try:
        fused_moe = module.fused_moe
    except AttributeError:
        return module
    if fused_moe is None:
        return module
    try:
        fused_experts = fused_moe.fused_experts
    except AttributeError:
        return module
    return module if fused_experts is None else fused_experts


def _is_decode_role(obj: object) -> bool:
    try:
        return bool(obj._is_decode_role)
    except AttributeError:
        return False


def _layer_uses_chunked_mega_moe(layer: object) -> bool:
    from rtp_llm.config.mega_moe import is_mega_moe_strategy

    module = _unwrap_moe_layer(layer)
    if _uses_chunked_mega_moe(module) or (
        layer is not module and _uses_chunked_mega_moe(layer)
    ):
        return True
    executor = _unwrap_moe_executor(module)
    if not _is_decode_role(module):
        try:
            strategy_name = module.strategy_name
        except AttributeError:
            strategy_name = None
        if is_mega_moe_strategy(strategy_name):
            try:
                chunking_enabled = bool(module.chunking_enabled)
            except AttributeError:
                chunking_enabled = False
            if chunking_enabled:
                return True
        try:
            ernie_mega_moe = bool(module._mega_moe_enabled)
        except AttributeError:
            ernie_mega_moe = False
        if ernie_mega_moe:
            return True
        # ``ErnieFusedLatentMoe`` declares ``use_mega_moe`` for the chunked
        # MegaMoE EP recipe even when runtime setup skipped it (single rank,
        # non-MXFP4 checkpoint): the stack plan stays uniform, and the CPU
        # Gloo reduction is a no-op when the layer does not actually chunk.
        try:
            ernie_moe_recipe = bool(module.use_mega_moe)
        except AttributeError:
            ernie_moe_recipe = False
        if ernie_moe_recipe:
            return True
    if not _is_decode_role(executor):
        try:
            prepared_policy = executor._prepared_policy
        except AttributeError:
            prepared_policy = None
        if prepared_policy is not None:
            return True
    return False


@contextmanager
def synchronized_moe_chunk_plan(
    layers: Iterable[nn.Module],
    tokens: int,
    device: torch.device,
    *,
    is_decode_forward: bool = False,
    synchronized_tokens: Optional[int] = None,
    synchronized_rank_counts: Optional[Sequence[int]] = None,
):
    """Share one EP MAX token count and per-rank count vector across prefill layers."""
    phase_token = _MOE_DECODE_FORWARD.set(is_decode_forward)
    plan_token = None
    counts_token = None
    try:
        needs_sync = not is_decode_forward and any(
            _layer_uses_chunked_mega_moe(layer) for layer in layers
        )
        if needs_sync:
            if synchronized_tokens is not None:
                sync_tokens = synchronized_tokens
                rank_counts = (
                    tuple(int(c) for c in synchronized_rank_counts)
                    if synchronized_rank_counts is not None
                    else None
                )
            else:
                sync_tokens, rank_counts = _synchronize_moe_chunk_plan_with_counts(
                    tokens, device
                )
            plan_token = _SYNCHRONIZED_CHUNK_TOKENS.set(sync_tokens)
            counts_token = _SYNCHRONIZED_RANK_COUNTS.set(rank_counts)
        yield
    finally:
        if counts_token is not None:
            _SYNCHRONIZED_RANK_COUNTS.reset(counts_token)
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

    def _should_chunk(self, tokens: int, *, is_decode_forward: bool = False) -> bool:
        return _should_chunk_moe(
            tokens,
            self.max_tokens_per_rank,
            is_decode_forward=self._is_decode_role or is_decode_forward,
            chunking_enabled=self.chunking_enabled,
        )

    def _synchronized_chunk_tokens(
        self,
        tokens: int,
        device: torch.device,
        *,
        is_decode_forward: bool = False,
    ) -> int:
        if (
            self.strategy_name not in {"mega_moe", "mega_moe_se"}
            or self._is_decode_role
            or is_decode_forward
            or not self.chunking_enabled
            or not dist.is_available()
            or not dist.is_initialized()
        ):
            return tokens
        return synchronize_moe_chunk_tokens(tokens, device)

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
    ) -> torch.Tensor:
        with self._record_function_scope():
            return self._moe(
                x,
                input_ids,
                observer=observer,
                out=out,
                expert_load=expert_load,
            )

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        *,
        is_decode_forward: bool = False,
        positions: Optional[torch.Tensor] = None,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        shape = x.shape
        flat_x = x.reshape(-1, self.dim)
        flat_ids = None if input_ids is None else input_ids.reshape(-1)
        if flat_ids is not None and flat_ids.numel() != flat_x.size(0):
            raise ValueError(
                f"input_ids has {flat_ids.numel()} tokens, expected {flat_x.size(0)}"
            )
        observer = self._observer(positions)
        synchronized_tokens = self._synchronized_chunk_tokens(
            flat_x.size(0),
            flat_x.device,
            is_decode_forward=is_decode_forward,
        )
        output = _get_or_create_final_out(
            max(flat_x.size(0), self.max_tokens_per_rank),
            self.dim,
            flat_x.dtype,
            flat_x.device,
        )[: flat_x.size(0)]

        def call_chunk(start, end, out_view):
            chunk_ids = None if flat_ids is None else flat_ids[start:end]
            chunk_observer = observer
            if observer is not None and synchronized_tokens > self.max_tokens_per_rank:
                chunk_positions = (
                    positions[start:end] if positions is not None else None
                )
                chunk_observer = self._observer(chunk_positions)
            if chunk_observer is None:
                return self._call_moe(flat_x[start:end], chunk_ids, out=out_view, expert_load=expert_load)
            return self._call_moe(
                flat_x[start:end], chunk_ids, observer=chunk_observer, out=out_view, expert_load=expert_load
            )

        run_moe_chunks(
            flat_x,
            self.max_tokens_per_rank,
            call_chunk,
            is_decode_forward=self._is_decode_role or is_decode_forward,
            chunking_enabled=self.chunking_enabled,
            synchronized_tokens=synchronized_tokens,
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
