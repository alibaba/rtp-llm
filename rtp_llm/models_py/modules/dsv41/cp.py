"""Context-Parallel helpers for DeepSeek-V4.

RTP-LLM's CP repurposes the TP process group as the CP group (see
``ParallelismConfig::get_attn_tp_size`` — returns 1 when CP enabled).
The C++ ``ZigZagProcessor`` splits the padded prefill tokens across the
CP group with a zigzag layout and attaches
``attention_inputs.context_parallel_info`` carrying:

- ``prefill_qkv_padding_mask``  : ``[padded_seq_len] int32`` — 1 for
  real tokens, 0 for padding. Padding sits at global positions
  ``[input_len, padded_seq_len)``.
- ``prefill_qkv_restore_indice``: ``[padded_seq_len] int32`` —
  ``restore[global_pos] = gathered_flat_idx`` (where gathered is the
  concat of per-rank chunks: ``cp_rank * chunk_len + local_idx``).

V4's model-side CP work:
- Attention: rank-local Q (chunk_len tokens) × FULL KV (stripped to
  ``input_len``).  RoPE uses **global** positions.
- Compressor / Indexer: all-gather kv/score before S-pool, so every
  rank's ``kv_cache`` buffer holds the full compressed KV for decode.
- MoE: stays rank-local — DeepEP dispatches the ``chunk_len`` tokens
  naturally; no gather needed.

All derived per-forward quantities are bundled into ``CPContext`` and
stashed on each module via ``_cp_ctx`` before ``forward`` runs.  A
``None`` value means "no CP" and every module falls through to the
single-rank path unchanged.
"""

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import torch

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.dsv41._cp_collectives import (
    borrowed_all_gather,
    try_all_gather,
    try_all_gather_into,
)
from rtp_llm.models_py.modules.dsv41._profiler import record_function_range

try:
    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_cp_row_gather as _CPP_CP_ROW_GATHER,
    )
except Exception:
    _CPP_CP_ROW_GATHER = None

if TYPE_CHECKING:
    # PrefillWorkspace lives in its own module; cp.py only CONSUMES the
    # interface (gather/restore getters), with no runtime dependency or import
    # cycle.
    from rtp_llm.models_py.modules.dsv41.prefill_workspace import PrefillWorkspace
else:
    PrefillWorkspace = Any

_DEFAULT_CP_PROFILE_NAME = "dsv4.cp.all_gather"


# CP gather roles — which workspace buffer backs a given compressor gather.
# Both roles are workspace-backed (sub-region per role; sizes pre-computed from
# ``V4Args`` so no fresh allocation is needed in the hot path):
#   * ``main``        — the CSA/HCA compressor's fused ``[kv|score]`` gather.
#                       fp32, on the serialized CP communication stream.
#   * ``indexer``     — the nested indexer compressor's gather (distinct buffer
#                       so it can be in flight alongside ``main`` under overlap).
#                       fp32, same serialized CP stream as ``main``.
_CP_ROLE_MAIN = "main"
_CP_ROLE_INDEXER = "indexer"


@dataclass
class CPContext:
    """Derived CP metadata for one prefill forward."""

    cp_size: int
    cp_rank: int
    # Rank-local chunk length (== input_ids.size(1) on the adapter side;
    # framework-padded multiple of ``cp_size*2/cp_size = 2``).
    chunk_length: int
    # Total padded global seqlen = cp_size * chunk_length.
    padded_seq_len: int
    # Real un-padded global seqlen (= user's prefill input length).
    seq_len_full: int
    # [chunk_length] int64 — local idx i -> position in the padded
    # request-concat stream consumed by ``prefill_qkv_padding_mask`` /
    # ``prefill_qkv_restore_indice``.
    relative_positions: torch.Tensor
    # Prefix length already resident in KV cache for continuation prefill.
    prefix_length: int
    # [chunk_length] int64 — local idx i -> absolute sequence position
    # (prefix_length + relative_positions).  For padding local idxs, the
    # position is clamped to a valid token in the same request; their
    # attention output is discarded by the framework's strip-pad gather.
    global_positions: torch.Tensor
    # [chunk_length] bool — True if local idx maps to a real token
    # (padding_mask[relative_pos] == 1), False for padding slots.
    local_is_real: torch.Tensor
    # [seq_len_full] int64 — gathered-flat index for each real token in
    # GLOBAL order. ``gathered.index_select(0, unpad_restore)`` yields the
    # full un-padded sequence.
    unpad_restore: torch.Tensor
    # Total sequence length after this prefill step (prefix + current input).
    seq_len_total: int
    # Raw cp_info, kept for any caller needing extra fields.
    cp_info: object
    # [chunk_length] int32 — request id for each rank-local token.  Under
    # B==1 this is all zeros.  Under B>1 it mirrors the framework's flat
    # rank-local order: all local tokens for request 0, then request 1, ...
    req_id_per_token: Optional[torch.Tensor] = None
    # [B] int64 — per-request prefix/start position.  Kept because CP+B>1
    # cannot be represented by the legacy scalar ``prefix_length``.
    prefix_lengths: Optional[torch.Tensor] = None
    # ----- Pool-write side (CP "global" view) ------------------------------
    # The framework's ``attention_inputs.{cu_seqlens, input_lengths}`` are
    # rank-local (already split by ZigZagProcessor). After gather the KV tensor
    # has length ``seq_len_full`` in GLOBAL request order, so SWA paged-tail
    # slot mappings need the global per-request view.
    input_lengths_global: Optional[torch.Tensor] = None
    cu_seqlens_global: Optional[torch.Tensor] = None
    # True when unpadding is just ``gathered[:seq_len_full]``.  This is
    # computed while building CPContext from CPU restore metadata to avoid a
    # per-forward CUDA comparison on the hot path.
    unpad_restore_is_prefix: bool = False
    # Rank-local per-request chunk lengths after ZigZagProcessor splitting.
    # Each request chunk is laid out as [front half, back half] locally.
    chunk_lengths_per_req: Optional[Tuple[int, ...]] = None
    # Stage 5b: True when the prefill node's CSA / HCA / INDEXER paged pools
    # are RR-sharded across CP ranks (logical block ``b`` owned by rank
    # ``b % cp_size``). When False, attention's compressed-K read goes
    # straight to the local pool. Plumbed from
    # ``parallelism_config.prefill_cp_config.kv_cache_sharded``.
    kv_cache_sharded: bool = False
    # CPU mirrors carried from framework metadata. Buffer sizes and scalar
    # gates should use these instead of synchronizing CUDA length tensors.
    input_lengths_global_host: Optional[Tuple[int, ...]] = None
    prefix_lengths_host: Optional[Tuple[int, ...]] = None
    first_position_host: Optional[int] = None
    # CED only: gathered selected query rows scatter into the original fresh
    # KV view before cache writes. None retains ordinary full CP execution.
    gather_restore_positions: Optional[torch.Tensor] = None
    # Approximate decoder replay only: SWA may not read rows before this
    # fresh-input offset. Global KV visibility retains absolute positions.
    swa_replay_start: Optional[int] = None
    # B>1 replay offsets relative to each request's original fresh-input domain.
    swa_replay_starts_host: Optional[Tuple[int, ...]] = None
    # CSA, HCA, and the nested indexer consume identical full-sequence
    # positions during one forward. Cache the tensors after the first build.
    _full_prefill_positions_cache: Optional[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = field(default=None, init=False, repr=False, compare=False)


def cp_swa_replay_starts(cp_ctx) -> Optional[Tuple[int, ...]]:
    """Return per-request fresh offsets, including legacy single-request replay."""
    starts = getattr(cp_ctx, "swa_replay_starts_host", None)
    if starts is not None:
        return starts
    start = getattr(cp_ctx, "swa_replay_start", None)
    return (start,) if start is not None else None


@dataclass
class CPSyncGatherHandle:
    """Completed synchronous CP gather result."""

    full_2d: torch.Tensor
    profile_name: str = _DEFAULT_CP_PROFILE_NAME


@dataclass
class CPCudaAsyncGatherHandle:
    """In-flight CUDA CP gather result; Work is absent for current-stream transport."""

    cp_ctx: CPContext
    gathered: torch.Tensor
    work: Any
    stream: Any
    completion_event: Any
    local_2d: torch.Tensor
    # Per-forward scratch owner and the compressor role selecting its buffer
    # pair. Both are required before a handle can exist.
    workspace: PrefillWorkspace
    cp_role: str
    profile_name: str = _DEFAULT_CP_PROFILE_NAME


class SyncCPGatherImpl:
    """Reference implementation using the synchronous collective wrapper.

    Sync path materializes immediately; it has no workspace / cp_role / stream
    machinery (those only matter for the CUDA async path's deferred buffer
    selection).
    """

    def start(
        self,
        local_2d: torch.Tensor,
        cp_ctx: CPContext,
        *,
        profile_name: Optional[str] = None,
    ) -> CPSyncGatherHandle:
        name = profile_name or _DEFAULT_CP_PROFILE_NAME
        return CPSyncGatherHandle(
            full_2d=cp_all_gather_full(local_2d, cp_ctx, profile_name=name),
            profile_name=name,
        )

    def wait(self, handle: Any) -> torch.Tensor:
        return handle.full_2d


class CudaAsyncCPGatherImpl:
    """Production CUDA implementation.

    This path intentionally fails fast when the selected CUDA all-gather cannot
    be launched. CPU/reference execution should select ``SyncCPGatherImpl``
    explicitly instead of relying on a silent fallback.
    """

    def start(
        self,
        local_2d: torch.Tensor,
        cp_ctx: CPContext,
        stream: Optional[Any] = None,
        *,
        profile_name: Optional[str] = None,
        workspace: PrefillWorkspace,
        cp_role: str,
    ) -> CPCudaAsyncGatherHandle:
        profile_name = profile_name or f"{_DEFAULT_CP_PROFILE_NAME}.async"
        local_2d = _cp_gather_2d(local_2d, cp_ctx)

        process_group = collective_torch._get_group(Group.TP)
        world_size = torch.distributed.get_world_size(process_group)

        gather_rows = world_size * local_2d.size(0)
        # Both compressor roles draw from the per-forward workspace (a dedicated
        # pair each, reused across layers) and share the serialized compressor
        # side stream. Distinct sub-regions guarantee the roles never alias.
        with record_function_range(f"{profile_name}.alloc"):
            if cp_role == _CP_ROLE_MAIN:
                gathered = workspace.cp_gather_main(
                    gather_rows, local_2d.size(1), local_2d.dtype
                )
            else:
                gathered = workspace.cp_gather_idx(
                    gather_rows, local_2d.size(1), local_2d.dtype
                )

        current_stream = torch.cuda.current_stream(local_2d.device)
        gather_stream = stream if stream is not None else current_stream
        if stream is not None:
            gather_stream.wait_stream(current_stream)
        # ``local_2d`` stays owned by the handle until ``wait`` joins the gather
        # on the compute stream. ``gathered`` is a per-forward workspace view.
        # Together those lifetimes replace allocator ``record_stream`` calls.
        with torch.cuda.stream(gather_stream):
            with record_function_range(f"{profile_name}.launch"):
                work = None
                if not try_all_gather_into(gathered, local_2d, process_group):
                    work = torch.distributed.all_gather_into_tensor(
                        gathered, local_2d, group=process_group, async_op=True
                    )
                completion_event = torch.cuda.Event()
                completion_event.record(gather_stream)

        return CPCudaAsyncGatherHandle(
            cp_ctx=cp_ctx,
            gathered=gathered,
            work=work,
            stream=gather_stream,
            completion_event=completion_event,
            local_2d=local_2d,
            profile_name=profile_name,
            workspace=workspace,
            cp_role=cp_role,
        )

    def wait(self, handle: Any) -> torch.Tensor:
        current_stream = torch.cuda.current_stream(handle.gathered.device)
        with record_function_range(f"{handle.profile_name}.wait_host"):
            current_stream.wait_event(handle.completion_event)
            if handle.work is not None:
                handle.work.wait()
        # Restore destination: the per-forward workspace restore scratch
        # (non-prefix path) instead of a fresh per-layer ``index_select``
        # output. The prefix fast-path returns a view of ``gathered`` and
        # ignores ``out``.
        out_buf = None
        if not handle.cp_ctx.unpad_restore_is_prefix:
            rows = handle.cp_ctx.seq_len_full
            dim = handle.gathered.size(1)
            dtype = handle.gathered.dtype
            if handle.cp_role == _CP_ROLE_MAIN:
                out_buf = handle.workspace.cp_restore_main(rows, dim, dtype)
            else:
                out_buf = handle.workspace.cp_restore_idx(rows, dim, dtype)
        with record_function_range(f"{handle.profile_name}.restore"):
            full = _cp_restore_gathered_full_2d(
                handle.gathered, handle.cp_ctx, out=out_buf
            )
        # Compressor gather/restore buffers come from the per-forward
        # ``PrefillWorkspace`` union — they are reused across layers (never
        # freed mid-forward) and cross-layer reuse is serialized by the
        # ``gather_stream.wait_stream(current_stream)`` edge in ``start``. No
        # allocator-lifetime guard is needed, so we skip ``record_stream`` on
        # both ``handle.gathered`` (a workspace ``cp_gather_*`` view) and
        # ``full`` (a workspace ``cp_restore_*`` view, or a view of
        # ``handle.gathered`` on the prefix-restore path) to avoid piling
        # stream-use events on long-lived blocks.
        return full


def build_cp_context_for_forward(
    cp_info,
    cp_size: int,
    cp_rank: int,
    num_tokens: int,
    device: torch.device,
    prefix_lengths: Optional[torch.Tensor] = None,
    prefix_lengths_host: Optional[torch.Tensor] = None,
    chunk_lengths_device: Optional[torch.Tensor] = None,
    kv_cache_sharded: bool = False,
) -> CPContext:
    """`build_cp_context` plus the shared prefix->position-offset convention.

    Every per-forward caller (the transformer layer loop, the DSpark commit
    row map) must derive `position_offset` from `prefix_lengths` identically:
    absent/empty prefix means offset 0, otherwise the per-request prefix
    lengths as int64 on `device`. Getting this wrong shifts every derived
    global position, so the rule lives in exactly one place.
    """
    position_offset: Union[int, torch.Tensor] = 0
    if prefix_lengths is not None and int(prefix_lengths.numel()) > 0:
        position_offset = prefix_lengths
    return build_cp_context(
        cp_info,
        cp_size,
        cp_rank,
        num_tokens,
        device,
        position_offset=position_offset,
        position_offset_host=prefix_lengths_host,
        chunk_lengths_device=chunk_lengths_device,
        kv_cache_sharded=kv_cache_sharded,
    )


def _host_int_tuple(values: torch.Tensor) -> Tuple[int, ...]:
    host_values = values if values.device.type == "cpu" else values.cpu()
    return tuple(int(value) for value in host_values.tolist())


def build_cp_context(
    cp_info,
    cp_size: int,
    cp_rank: int,
    chunk_length: int,
    device: torch.device,
    position_offset: Union[int, torch.Tensor] = 0,
    position_offset_host: Optional[torch.Tensor] = None,
    chunk_lengths_device: Optional[torch.Tensor] = None,
    kv_cache_sharded: bool = False,
) -> CPContext:
    """Compute the per-forward derived CPContext from framework metadata."""
    padding_mask = cp_info.prefill_qkv_padding_mask
    restore_indices = cp_info.prefill_qkv_restore_indice
    if padding_mask.device != device:
        padding_mask = padding_mask.to(device, non_blocking=True)
    if restore_indices.device != device:
        restore_indices = restore_indices.to(device, non_blocking=True)
    padded_seq_len = int(padding_mask.shape[0])

    prepare_fusion_requested = False
    try:
        from rtp_llm.models_py.modules.dsv41._cp_metadata_triton import (
            cp_metadata_fusion_supported,
        )

        prepare_fusion_requested = (
            torch.device(device).type == "cuda" and cp_metadata_fusion_supported()
        )
    except (ImportError, ModuleNotFoundError):
        pass

    actual_input_lengths_cpu = getattr(
        cp_info, "prefill_actual_input_lengths_cpu", None
    )
    input_lengths_global: Optional[torch.Tensor] = None
    cu_seqlens_global: Optional[torch.Tensor] = None
    input_lengths_global_host: Optional[Tuple[int, ...]] = None
    if actual_input_lengths_cpu is not None and actual_input_lengths_cpu.numel() > 0:
        input_lengths_global_host = _host_int_tuple(actual_input_lengths_cpu)

    chunk_lengths_obj = getattr(cp_info, "prefill_cp_chunk_lengths", None)
    if input_lengths_global_host is not None:
        alignment = 2 * int(cp_size)
        chunk_lengths = [
            ((length + alignment - 1) // alignment) * 2
            for length in input_lengths_global_host
        ]
    elif chunk_lengths_obj is not None and chunk_lengths_obj.numel() > 0:
        chunk_lengths = [int(v) for v in chunk_lengths_obj.detach().cpu().tolist()]
    else:
        # Test/legacy fallback: a single stream with the caller-provided
        # aggregate rank-local chunk length.
        chunk_lengths = [chunk_length]

    if input_lengths_global_host is not None:
        B = len(input_lengths_global_host)
    else:
        B = len(chunk_lengths)

    if isinstance(position_offset, torch.Tensor):
        host_source = (
            position_offset_host
            if position_offset_host is not None
            and int(position_offset_host.numel()) > 0
            else position_offset
        )
        prefix_lengths_host_list = list(_host_int_tuple(host_source))
        if len(prefix_lengths_host_list) == 1 and B > 1:
            prefix_lengths_host_list *= B
        prefix_lengths = position_offset.to(
            device=device, non_blocking=True
        ).contiguous()
        if prefix_lengths.numel() == 1 and B > 1:
            prefix_lengths = prefix_lengths.expand(B).contiguous()
    else:
        prefix_lengths_host_list = [int(position_offset)] * B
        prefix_lengths = torch.full(
            (B,), int(position_offset), dtype=torch.long, device=device
        )
    prefix_lengths = prefix_lengths[:B].contiguous()
    prefix_lengths_host = tuple(prefix_lengths_host_list[:B])
    first_position_host = None
    if input_lengths_global_host is not None:
        first_position_host = next(
            (
                prefix + min(cp_rank * (chunk // 2), max(length - 1, 0))
                for prefix, length, chunk in zip(
                    prefix_lengths_host, input_lengths_global_host, chunk_lengths
                )
                if chunk > 0
            ),
            0,
        )

    if input_lengths_global_host is not None:
        input_lengths_global = actual_input_lengths_cpu.to(
            device=device,
            dtype=torch.int32,
            non_blocking=True,
        ).contiguous()

    seq_len_full_host = (
        sum(input_lengths_global_host)
        if input_lengths_global_host is not None
        else None
    )
    fused_metadata = None
    if (
        prepare_fusion_requested
        and input_lengths_global is not None
        and seq_len_full_host is not None
        and chunk_lengths_obj is not None
    ):
        shuffle_indices = getattr(cp_info, "prefill_shuffle_indices", None)
        if shuffle_indices is not None:
            chunks_device = (
                chunk_lengths_device
                if chunk_lengths_device is not None
                else chunk_lengths_obj
            )
            try:
                from rtp_llm.models_py.modules.dsv41._cp_metadata_triton import (
                    try_build_cp_forward_metadata,
                )

                fused_metadata = try_build_cp_forward_metadata(
                    input_lengths_global,
                    chunks_device.to(device=device).contiguous(),
                    prefix_lengths,
                    padding_mask,
                    restore_indices,
                    shuffle_indices.to(device=device).contiguous(),
                    cp_size=cp_size,
                    cp_rank=cp_rank,
                    chunk_length=chunk_length,
                    seq_len_full=seq_len_full_host,
                )
            except (ImportError, ModuleNotFoundError):
                pass

    if fused_metadata is not None:
        (
            relative_positions,
            global_positions,
            req_id_per_token,
            local_is_real,
            unpad_restore,
            cu_seqlens_global,
            prefix_lengths,
        ) = fused_metadata
        prefix_length = prefix_lengths_host[0] if prefix_lengths_host else 0
        seq_len_total = max(
            (
                prefix + length
                for prefix, length in zip(
                    prefix_lengths_host, input_lengths_global_host
                )
            ),
            default=0,
        )
        return CPContext(
            cp_size=int(cp_size),
            cp_rank=int(cp_rank),
            chunk_length=int(chunk_length),
            padded_seq_len=padded_seq_len,
            seq_len_full=seq_len_full_host,
            relative_positions=relative_positions,
            prefix_length=prefix_length,
            global_positions=global_positions,
            req_id_per_token=req_id_per_token,
            prefix_lengths=prefix_lengths,
            local_is_real=local_is_real,
            unpad_restore=unpad_restore,
            seq_len_total=seq_len_total,
            cp_info=cp_info,
            input_lengths_global=input_lengths_global,
            cu_seqlens_global=cu_seqlens_global,
            unpad_restore_is_prefix=False,
            chunk_lengths_per_req=tuple(chunk_lengths),
            kv_cache_sharded=bool(kv_cache_sharded),
            input_lengths_global_host=input_lengths_global_host,
            prefix_lengths_host=prefix_lengths_host,
            first_position_host=first_position_host,
        )

    prefix_lengths = prefix_lengths.to(device=device, dtype=torch.long).contiguous()
    if input_lengths_global is not None:
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        cu_seqlens_global = torch.cat(
            [zero, torch.cumsum(input_lengths_global, dim=0).to(torch.int32)]
        ).contiguous()

    if input_lengths_global is not None:
        real_lengths = input_lengths_global.to(device=device, dtype=torch.long)
    else:
        # No actual lengths means no padding information beyond the mask.
        # For the single-stream fallback this collapses to seq_len_full below.
        real_lengths = torch.tensor(
            [int((padding_mask == 1).sum().item())],
            dtype=torch.long,
            device=device,
        )

    # C++ ZigZagProcessor applies the zigzag plan independently per prefill
    # stream/request, then concatenates the rank-local chunks.  Generate the
    # same padded-concat coordinates here; the previous single-stream formula
    # is only valid for B==1.
    padded_positions = []
    per_req_positions = []
    req_ids = []
    padded_seq_offset = 0
    for req_id, per_req_chunk in enumerate(chunk_lengths):
        pair_size = per_req_chunk // 2
        padded_len = per_req_chunk * cp_size
        arange_pair = torch.arange(pair_size, dtype=torch.long, device=device)
        even_padded = padded_seq_offset + cp_rank * pair_size + arange_pair
        odd_padded = (
            padded_seq_offset + padded_len - (cp_rank + 1) * pair_size + arange_pair
        )
        req_relative = torch.cat(
            [even_padded - padded_seq_offset, odd_padded - padded_seq_offset]
        )
        if input_lengths_global_host is not None:
            max_real_pos = max(input_lengths_global_host[req_id] - 1, 0)
        elif req_id < int(real_lengths.numel()):
            max_real_pos = max(int(real_lengths[req_id].item()) - 1, 0)
        else:
            max_real_pos = max(padded_len - 1, 0)
        per_req_positions.append(req_relative.clamp_max(max_real_pos))
        padded_positions.append(torch.cat([even_padded, odd_padded]))
        req_ids.append(
            torch.full((per_req_chunk,), req_id, dtype=torch.int32, device=device)
        )
        padded_seq_offset += padded_len

    relative_positions = torch.cat(padded_positions).contiguous()
    local_positions = torch.cat(per_req_positions).contiguous()
    req_id_per_token = torch.cat(req_ids).contiguous()

    local_is_real = padding_mask[relative_positions] == 1  # [chunk_length] bool
    unpad_restore_is_prefix = False
    if input_lengths_global_host is not None:
        seq_len_full = sum(input_lengths_global_host)
    else:
        seq_len_full = int((padding_mask == 1).sum().item())

    if input_lengths_global is not None and int(input_lengths_global.numel()) == 1:
        # Single stream metadata stores real tokens as a prefix, so avoid
        # boolean indexing on the hot path and keep the current async gather
        # prefix fast path.
        restore_prefix = restore_indices[:seq_len_full]
        if restore_prefix.device.type == "cpu":
            expected = torch.arange(seq_len_full, dtype=restore_prefix.dtype)
            unpad_restore_is_prefix = bool(torch.equal(restore_prefix.cpu(), expected))
        unpad_restore = restore_prefix.to(torch.long)
    else:
        # Multi-request CP has padding after each request's real-token prefix,
        # so restore rows must be selected with the full concat padding mask.
        restore_host = getattr(cp_info, "prefill_qkv_restore_indice_cpu", None)
        mask_host = getattr(cp_info, "prefill_qkv_padding_mask_cpu", None)
        if (
            isinstance(restore_host, torch.Tensor)
            and isinstance(mask_host, torch.Tensor)
            and restore_host.numel() == padded_seq_len
            and mask_host.numel() == padded_seq_len
        ):
            unpad_restore = restore_host[mask_host == 1].to(
                device=device, dtype=torch.long, non_blocking=True
            )
        else:
            unpad_restore = restore_indices[padding_mask == 1].to(torch.long)
        seq_len_full = int(unpad_restore.shape[0])
    prefix_per_token = prefix_lengths.gather(0, req_id_per_token.to(torch.long))
    global_positions = (prefix_per_token + local_positions).contiguous()
    prefix_length = prefix_lengths_host[0] if prefix_lengths_host else 0
    if input_lengths_global_host is not None:
        seq_len_total = max(
            (
                prefix + length
                for prefix, length in zip(
                    prefix_lengths_host, input_lengths_global_host
                )
            ),
            default=0,
        )
    else:
        seq_len_total = prefix_length + seq_len_full

    return CPContext(
        cp_size=int(cp_size),
        cp_rank=int(cp_rank),
        chunk_length=int(chunk_length),
        padded_seq_len=padded_seq_len,
        seq_len_full=seq_len_full,
        relative_positions=relative_positions,
        prefix_length=prefix_length,
        global_positions=global_positions,
        req_id_per_token=req_id_per_token,
        prefix_lengths=prefix_lengths,
        local_is_real=local_is_real,
        unpad_restore=unpad_restore,
        seq_len_total=seq_len_total,
        cp_info=cp_info,
        input_lengths_global=input_lengths_global,
        cu_seqlens_global=cu_seqlens_global,
        unpad_restore_is_prefix=unpad_restore_is_prefix,
        chunk_lengths_per_req=tuple(chunk_lengths),
        kv_cache_sharded=bool(kv_cache_sharded),
        input_lengths_global_host=input_lengths_global_host,
        prefix_lengths_host=prefix_lengths_host,
        first_position_host=first_position_host,
    )


def _cp_gather_2d(
    local_2d: torch.Tensor,
    cp_ctx: CPContext,
) -> torch.Tensor:
    """Return contiguous token-major 2D data.

    Contract:
    - input shape is flattened ``[T_local, H]``;
    - ``T_local`` must equal ``cp_ctx.chunk_length``;
    - no batch dimension is accepted here, so callers own any
      ``[1, T, H]`` squeeze/unsqueeze at module boundaries.
    """
    if local_2d.is_contiguous():
        return local_2d
    return local_2d.contiguous()


def _fast_row_gather_2d(
    gathered: torch.Tensor,
    indices: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather rows via 128-bit AOT CUDA C++ kernel when eligible, else index_select."""
    if (
        _CPP_CP_ROW_GATHER is not None
        and gathered.is_cuda
        and gathered.dim() == 2
        and gathered.is_contiguous()
        and gathered.size(1) > 0
        and (gathered.size(1) * gathered.element_size()) % 16 == 0
        and (gathered.data_ptr() & 15) == 0
        and indices.is_cuda
        and indices.device == gathered.device
        and indices.dim() == 1
        and indices.dtype in (torch.int64, torch.int32)
        and indices.stride(0) > 0
        and (
            out is None
            or (
                out.is_cuda
                and out.device == gathered.device
                and out.dim() == 2
                and out.is_contiguous()
                and out.dtype == gathered.dtype
                and out.size(0) == indices.size(0)
                and out.size(1) == gathered.size(1)
                and (out.data_ptr() & 15) == 0
                and not torch._C._overlaps(out, gathered)
                and not torch._C._overlaps(out, indices)
            )
        )
    ):
        return _CPP_CP_ROW_GATHER(gathered, indices, out)
    if out is not None:
        torch.index_select(gathered, 0, indices, out=out)
        return out
    return gathered.index_select(0, indices)


def _cp_restore_gathered_full_2d(
    gathered: torch.Tensor,
    cp_ctx: CPContext,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Restore the per-rank gathered tensor into the unpadded full sequence.

    ``out`` is the caller-owned ``[seq_len_full, H]`` destination for the
    non-prefix ``index_select`` path. When provided, the overlap orchestrator
    can keep the buffer alive across NCCL ⇒ default-stream consumption,
    which avoids allocator churn that otherwise frees + reissues the row-
    rearranged tensor each gather. The prefix-restore path takes the view
    fast path and ignores ``out``.
    """
    try:
        restore_positions = cp_ctx.gather_restore_positions
    except AttributeError:
        restore_positions = None
    if restore_positions is not None:
        expected_shape = (cp_ctx.seq_len_full, gathered.size(1))
        if out is None:
            out = gathered.new_empty(expected_shape)
        full = out.zero_().index_copy_(
            0,
            restore_positions,
            gathered.index_select(0, cp_ctx.unpad_restore),
        )
    elif cp_ctx.unpad_restore_is_prefix:
        full = gathered[: cp_ctx.seq_len_full]  # [seq_len_full, H], view
    else:
        full = _fast_row_gather_2d(gathered, cp_ctx.unpad_restore, out=out)
    return full


def cp_all_gather_full(
    local_2d: torch.Tensor,
    cp_ctx: CPContext,
    *,
    profile_name: Optional[str] = None,
) -> torch.Tensor:
    """Synchronously gather CP-local ``[T_local, H]`` to full ``[T_full, H]``.

    The API is intentionally 2D and token-major. Sequence/batch layout belongs
    to the caller; passing ``[B, S, H]`` or arbitrary trailing dimensions is a
    contract violation.
    """
    profile_name = profile_name or f"{_DEFAULT_CP_PROFILE_NAME}.sync"
    local_2d = _cp_gather_2d(local_2d, cp_ctx)
    with record_function_range(f"{profile_name}.launch"):
        gathered = all_gather(local_2d, group=Group.TP)
    # gathered: [cp_size * chunk_length, H]
    with record_function_range(f"{profile_name}.restore"):
        return _cp_restore_gathered_full_2d(gathered, cp_ctx)


def cp_all_gather_full_async(
    local_2d: torch.Tensor,
    cp_ctx: CPContext,
    stream: Optional[Any] = None,
    *,
    profile_name: Optional[str] = None,
    workspace: PrefillWorkspace,
    cp_role: str,
) -> Any:
    """Start CP gather for flattened ``[T_local, H]`` input.

    The production implementation launches CUDA transport asynchronously.
    Callers that want side stream overlap must pass an explicit stream; otherwise the current stream is
    used so helper fallback paths do not allocate profiler-visible streams.

    ``workspace`` is the per-forward :class:`PrefillWorkspace` (required, never
    None) that backs the gather AND restore scratch for every compressor role.

    ``cp_role`` selects which workspace buffer pair backs this gather:
    ``_CP_ROLE_MAIN`` / ``_CP_ROLE_INDEXER``.
    """
    return CudaAsyncCPGatherImpl().start(
        local_2d,
        cp_ctx,
        stream=stream,
        profile_name=profile_name,
        workspace=workspace,
        cp_role=cp_role,
    )


def cp_wait_gather_full(handle: Any) -> torch.Tensor:
    """Wait for a deferred CP gather and return flattened ``[T_full, H]``."""
    if isinstance(handle, CPSyncGatherHandle):
        return SyncCPGatherImpl().wait(handle)
    return CudaAsyncCPGatherImpl().wait(handle)


def _cp_all_gather_into_empty(tensor: torch.Tensor, group: Group) -> torch.Tensor:
    """DSV4-local all-gather with an uninitialized output buffer.

    ``torch.distributed.all_gather_into_tensor`` writes every output element.
    The generic ``collective_torch.all_gather`` zero-initializes its output for
    broader safety, but the CP varlen hot path does not need that memset.
    """
    if not torch.distributed.is_initialized():
        return all_gather(tensor, group=group)
    process_group = collective_torch._get_group(group)
    world_size = torch.distributed.get_world_size(process_group)
    gathered = torch.empty(
        [world_size * tensor.shape[0]] + list(tensor.shape)[1:],
        device=tensor.device,
        dtype=tensor.dtype,
    )
    if not try_all_gather_into(gathered, tensor, process_group):
        torch.distributed.all_gather_into_tensor(gathered, tensor, group=process_group)
    return gathered


def cp_all_gather_full_varlen(
    local_flat: torch.Tensor,
    cp_ctx: CPContext,
    *,
    profile_name: Optional[str] = None,
    replay_only: bool = False,
) -> torch.Tensor:
    """**Varlen B>=1 path**:
    all-gather a flat ``[chunk_length, *F]`` rank-local tensor across the
    CP (== TP) group and strip padding → ``[seq_len_full, *F]`` in
    GLOBAL per-request-concat order. No leading B dim.

    For B==1 this is mathematically identical to
    :func:`cp_all_gather_full` (just without the extra unsqueeze). For
    B>1 ``seq_len_full`` is the sum of per-request real lengths and the
    output is the request-concatenated KV stream — every consumer in
    the FP8 prefill stack (compressor/indexer/SWA write/attention)
    treats this as a single virtual sequence (matching the existing
    non-CP B>1 behaviour documented in
    ``prefill/forward.py::forward_layers``).
    ``replay_only`` keeps each request's final min(length, 128) KV rows compact.
    Its caller must select original write slots and retain absolute positions.
    """
    profile_name = profile_name or f"{_DEFAULT_CP_PROFILE_NAME}.varlen"
    trailing = local_flat.shape[1:]
    local_2d = local_flat.reshape(cp_ctx.chunk_length, -1).contiguous()
    # A prefix restore can return a view. Borrow the transport buffer only
    # when restore materializes a private tensor before the scope ends.
    materializes = replay_only or not cp_ctx.unpad_restore_is_prefix
    if not materializes:
        try:
            materializes = cp_ctx.gather_restore_positions is not None
        except AttributeError:
            pass
    scope = borrowed_all_gather(local_2d, Group.TP) if materializes else nullcontext()
    with scope as gathered:
        if gathered is None:
            with record_function_range(f"{profile_name}.launch"):
                gathered = _cp_all_gather_into_empty(local_2d, group=Group.TP)
        with record_function_range(f"{profile_name}.restore"):
            full = (
                _fast_row_gather_2d(gathered, cp_ctx.unpad_restore)
                if replay_only
                else _cp_restore_gathered_full_2d(gathered, cp_ctx)
            )
    return full.view((full.shape[0],) + trailing)


_CP_VARLEN_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_cp_varlen_comm_stream(device: torch.device) -> torch.cuda.Stream:
    """Return per-device CUDA stream for overlapped CP varlen gather."""
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx in _CP_VARLEN_COMM_STREAMS:
        return _CP_VARLEN_COMM_STREAMS[dev_idx]
    stream = torch.cuda.Stream(device=device, priority=0)
    _CP_VARLEN_COMM_STREAMS[dev_idx] = stream
    return stream


@dataclass
class CPVarlenAsyncWorkspace:
    """Per-forward reusable CUDA scratch buffers for async CP varlen gather/restore."""

    _gathered_u8: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _full_u8: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _done_event: Optional[torch.cuda.Event] = field(default=None, init=False, repr=False)

    def acquire_event(self) -> torch.cuda.Event:
        if self._done_event is None:
            self._done_event = torch.cuda.Event()
        return self._done_event

    def _alloc_u8_view(
        self,
        existing: Optional[torch.Tensor],
        rows: int,
        cols: int,
        dtype: torch.dtype,
        elem_bytes: int,
        device: torch.device,
        comm_stream: torch.cuda.Stream,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        need_bytes = rows * cols * elem_bytes
        buf = existing
        if buf is None or buf.device != device or int(buf.numel()) < need_bytes:
            if buf is not None and buf.is_cuda:
                buf.record_stream(comm_stream)
            cap_bytes = max(((need_bytes + 511) // 512) * 512, 512)
            buf = torch.empty((cap_bytes,), dtype=torch.uint8, device=device)
        view = buf[:need_bytes].view(dtype).view(rows, cols)
        return buf, view

    def gathered_view(
        self,
        rows: int,
        cols: int,
        dtype: torch.dtype,
        elem_bytes: int,
        device: torch.device,
        comm_stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        self._gathered_u8, view = self._alloc_u8_view(
            self._gathered_u8, rows, cols, dtype, elem_bytes, device, comm_stream
        )
        return view

    def full_view(
        self,
        rows: int,
        cols: int,
        dtype: torch.dtype,
        elem_bytes: int,
        device: torch.device,
        comm_stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        self._full_u8, view = self._alloc_u8_view(
            self._full_u8, rows, cols, dtype, elem_bytes, device, comm_stream
        )
        return view


_CP_VARLEN_ASYNC_MIN_LOCAL_ROWS = 4096
_CP_VARLEN_ASYNC_MIN_GATHER_BYTES = 32 * 1024 * 1024


def should_async_overlap_cp_varlen(
    local_rows: int,
    gather_rows: int,
    cols: int,
    elem_bytes: int,
) -> bool:
    """Return True when side-stream CP varlen overlap beats cross-stream overhead."""
    if local_rows < _CP_VARLEN_ASYNC_MIN_LOCAL_ROWS or cols <= 0 or elem_bytes <= 0:
        return False
    return (gather_rows * cols * elem_bytes) >= _CP_VARLEN_ASYNC_MIN_GATHER_BYTES


@dataclass
class CPVarlenAsyncHandle:
    """In-flight handle for :func:`cp_all_gather_full_varlen_async`."""

    full_tensor: torch.Tensor
    done_event: Optional[torch.cuda.Event] = None
    work: Any = None
    local_ref: Optional[torch.Tensor] = None
    gathered_ref: Optional[torch.Tensor] = None
    profile_name: str = f"{_DEFAULT_CP_PROFILE_NAME}.varlen.async"


def cp_all_gather_full_varlen_async(
    local_flat: torch.Tensor,
    cp_ctx: CPContext,
    *,
    workspace: Optional[CPVarlenAsyncWorkspace] = None,
    profile_name: Optional[str] = None,
    replay_only: bool = False,
) -> CPVarlenAsyncHandle:
    """Launch CP varlen ``all_gather`` + ``row_gather`` restore on a side stream."""
    profile_name = profile_name or f"{_DEFAULT_CP_PROFILE_NAME}.varlen.async"
    if (
        (not local_flat.is_cuda)
        or (not torch.distributed.is_initialized())
        or cp_ctx.cp_size <= 1
        or cp_ctx.chunk_length <= 0
        or torch.cuda.is_current_stream_capturing()
    ):
        full = cp_all_gather_full_varlen(
            local_flat, cp_ctx, profile_name=profile_name, replay_only=replay_only
        )
        return CPVarlenAsyncHandle(
            full_tensor=full,
            done_event=None,
            work=None,
            local_ref=None,
            profile_name=profile_name,
        )

    process_group = collective_torch._get_group(Group.TP)
    world_size = torch.distributed.get_world_size(process_group)
    if world_size <= 1:
        full = cp_all_gather_full_varlen(
            local_flat, cp_ctx, profile_name=profile_name, replay_only=replay_only
        )
        return CPVarlenAsyncHandle(
            full_tensor=full,
            done_event=None,
            work=None,
            local_ref=None,
            profile_name=profile_name,
        )

    trailing = local_flat.shape[1:]
    local_2d = local_flat.reshape(cp_ctx.chunk_length, -1).contiguous()
    H = int(local_2d.shape[1])
    gather_rows = world_size * int(local_2d.shape[0])
    dtype = local_2d.dtype
    elem_bytes = local_2d.element_size()
    device = local_2d.device

    compute_stream = torch.cuda.current_stream(device)
    comm_stream = _get_cp_varlen_comm_stream(device)
    comm_stream.wait_stream(compute_stream)

    ws = workspace if workspace is not None else CPVarlenAsyncWorkspace()
    gathered = ws.gathered_view(
        gather_rows, H, dtype, elem_bytes, device, comm_stream
    )
    use_prefix_view = (
        (not replay_only)
        and cp_ctx.unpad_restore_is_prefix
        and cp_ctx.gather_restore_positions is None
    )
    out_rows = (
        int(cp_ctx.unpad_restore.shape[0]) if replay_only else cp_ctx.seq_len_full
    )
    out_buf = (
        None
        if use_prefix_view
        else ws.full_view(out_rows, H, dtype, elem_bytes, device, comm_stream)
    )

    local_2d.record_stream(comm_stream)
    gathered.record_stream(comm_stream)
    if out_buf is not None:
        out_buf.record_stream(comm_stream)

    with torch.cuda.stream(comm_stream):
        with record_function_range(f"{profile_name}.launch"):
            work = torch.distributed.all_gather_into_tensor(
                gathered,
                local_2d,
                group=process_group,
                async_op=True,
            )
            if work is not None:
                work.wait()
        with record_function_range(f"{profile_name}.restore"):
            if replay_only:
                full_2d = _fast_row_gather_2d(
                    gathered, cp_ctx.unpad_restore, out=out_buf
                )
            else:
                full_2d = _cp_restore_gathered_full_2d(
                    gathered, cp_ctx, out=out_buf
                )
        done_event = ws.acquire_event()
        done_event.record(comm_stream)

    return CPVarlenAsyncHandle(
        full_tensor=full_2d.view((full_2d.shape[0],) + trailing),
        done_event=done_event,
        work=work,
        local_ref=local_2d,
        gathered_ref=gathered,
        profile_name=profile_name,
    )


def cp_wait_gather_full_varlen(handle: CPVarlenAsyncHandle) -> torch.Tensor:
    """Join compute stream onto an async CP varlen gather+restore handle."""
    if handle.done_event is not None:
        compute_stream = torch.cuda.current_stream(handle.full_tensor.device)
        with record_function_range(f"{handle.profile_name}.wait"):
            compute_stream.wait_event(handle.done_event)
    handle.local_ref = None
    handle.gathered_ref = None
    handle.work = None
    return handle.full_tensor


def cp_gather_last_by_request(
    local_2d: torch.Tensor,
    cp_ctx: CPContext,
) -> torch.Tensor:
    """Gather only each request's final prefill row across CP ranks.

    ``local_2d`` is rank-local ``[chunk_length, H]`` in the same layout as the
    CP-split input.  The result is ``[B, H]`` in request order.  This avoids the
    old full-sequence all-gather used only to slice one row per request for MTP.
    """
    device = local_2d.device
    input_lengths_global = cp_ctx.input_lengths_global
    prefix_lengths = cp_ctx.prefix_lengths
    req_id_per_token = cp_ctx.req_id_per_token
    B = int(input_lengths_global.numel())  # type: ignore[union-attr]
    H = int(local_2d.size(1))

    req_ids = req_id_per_token.to(  # type: ignore[union-attr]
        device=device, dtype=torch.long
    ).reshape(-1)
    prefixes = prefix_lengths.to(  # type: ignore[union-attr]
        device=device, dtype=torch.long
    ).reshape(-1)[:B]
    input_lengths = input_lengths_global.to(  # type: ignore[union-attr]
        device=device, dtype=torch.long
    ).reshape(-1)[:B]
    target_positions = prefixes + input_lengths - 1
    target_per_token = target_positions.gather(0, req_ids)

    global_positions = cp_ctx.global_positions.to(device=device, dtype=torch.long)
    local_is_real = cp_ctx.local_is_real.to(device=device)
    owner_mask = local_is_real & (global_positions == target_per_token)

    local_last = local_2d.new_zeros((B, H))
    owner_req_ids = req_ids[owner_mask]
    local_last.index_copy_(0, owner_req_ids, local_2d[owner_mask])

    # Zigzag CP assigns each real global token to exactly one rank, so each
    # request's final token contributes from one rank only.  Summing the gathered
    # [B, H] rows is therefore equivalent to selecting the unique owner row.
    # RTP-LLM CP reuses the TP process group, matching the full hidden gather
    # path above.
    with record_function_range("dsv4.cp.all_gather.last_hidden_by_request.launch"):
        local_last = local_last.contiguous()
        gathered = try_all_gather(local_last, Group.TP)
        if gathered is None:
            gathered = all_gather(local_last, group=Group.TP)
    return gathered.view(cp_ctx.cp_size, B, H).sum(dim=0).contiguous()


def cp_freqs_cis_local(
    freqs_cis: torch.Tensor,
    cp_ctx: CPContext,
) -> torch.Tensor:
    """Select ``freqs_cis`` rows at the GLOBAL positions of this rank's
    local tokens → ``[chunk_length, rope_dim/2]`` complex tensor suitable
    for ``apply_rotary_emb`` against a rank-local Q/K of length
    ``chunk_length``.

    Padding slots pick a valid (in-range) row from ``freqs_cis``; their
    attention output is discarded by the framework after the exit
    all-gather, so the specific rotation angle doesn't matter as long as
    it doesn't NaN or OOB."""
    pos = cp_ctx.global_positions
    if pos.device != freqs_cis.device:
        pos = pos.to(freqs_cis.device)
    # freqs_cis is complex [max_seq_len, rope_dim//2].  Clamp positions
    # to a valid range — padding slots compute a RoPE that gets thrown
    # away, but must not index past the end.
    max_s = freqs_cis.size(0)
    pos = pos.clamp_max(max_s - 1)
    return freqs_cis.index_select(0, pos)


# Legacy shim kept so existing callers (old scaffold) still link while
# we move them over.  New code should use CPContext + cp_all_gather_full.
def cp_all_gather_to_full(
    local: torch.Tensor,
    cp_info,
    cp_size: int,
    cp_rank: int,
) -> torch.Tensor:
    """Deprecated: use ``build_cp_context`` + ``cp_all_gather_full``.

    ``local`` follows the same strict flattened contract:
    ``[chunk_length, H] -> [seq_len_full, H]``.
    """
    device = local.device
    chunk_length = local.size(0)
    ctx = build_cp_context(cp_info, cp_size, cp_rank, chunk_length, device)
    return cp_all_gather_full(local, ctx)


def combine_topk_swa_indices_cp_varlen(
    topk_indices: torch.Tensor,
    global_positions: torch.Tensor,
    sp_int: int,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
    req_id_per_token: Optional[torch.Tensor] = None,
    prefix_lengths: Optional[torch.Tensor] = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """**Varlen B>=1 path**:
    multi-request-aware vectorized replacement for
    ``_swa_ops_triton.combine_topk_swa_indices`` under CP.

    For B==1 single-request prefill this is bit-equal to
    :func:`combine_topk_swa_indices_cp_b1`. For B>1 it emits indices in
    the flattened workspace coordinate system:

      * compressed slots: ``req_id * M + topk_indices[t, k]``
      * SWA slots: ``req_id * M + N + local_slot``

    ``global_positions`` are absolute per-request positions
    (``prefix_lengths[req] + local_pos``), not padded-concat positions.
    """
    if req_id_per_token is None or prefix_lengths is None:
        return combine_topk_swa_indices_cp_b1(
            topk_indices=topk_indices,
            global_positions=global_positions,
            sp_int=sp_int,
            window_size=window_size,
            compress_ratio=compress_ratio,
            topk=topk,
            M=M,
            N=N,
        )

    device = topk_indices.device
    T = int(global_positions.shape[0])
    combined_topk_padded = ((topk + window_size + 127) // 128) * 128
    combined_indices = torch.full(
        (T, combined_topk_padded), -1, dtype=torch.int32, device=device
    )
    combined_lens = torch.zeros((T,), dtype=torch.int32, device=device)
    if T == 0:
        return combined_indices, combined_lens

    req = req_id_per_token.to(device=device, dtype=torch.int64)
    prefix = prefix_lengths.to(device=device, dtype=torch.int64)
    gp = global_positions.to(device=device, dtype=torch.int64)
    sp_b = prefix.gather(0, req)
    P_b = torch.clamp_max(sp_b, window_size - 1)
    gather_start = sp_b - P_b

    topk_len = torch.minimum((gp + 1) // compress_ratio, gp.new_full((), topk)).to(
        torch.int64
    )
    swa_len = torch.minimum(gp + 1, gp.new_full((), window_size)).to(torch.int64)
    combined_lens = (topk_len + swa_len).to(torch.int32).contiguous()
    req_base = req * int(M)

    if topk > 0:
        off_k = torch.arange(topk, device=device, dtype=torch.int64).unsqueeze(0)
        mask_k = off_k < topk_len.unsqueeze(1)
        topk_vals = req_base.unsqueeze(1) + topk_indices.to(torch.int64)
        combined_indices[:, :topk] = torch.where(
            mask_k,
            topk_vals.to(torch.int32),
            torch.full((T, topk), -1, dtype=torch.int32, device=device),
        )

    off_w = torch.arange(window_size, device=device, dtype=torch.int64).unsqueeze(0)
    mask_w = off_w < swa_len.unsqueeze(1)
    swa_val = (
        req_base.unsqueeze(1)
        + int(N)
        + (gp - gather_start).unsqueeze(1)
        - swa_len.unsqueeze(1)
        + 1
        + off_w
    ).to(torch.int32)
    target_col = topk_len.unsqueeze(1) + off_w
    flat_target = (
        torch.arange(T, device=device, dtype=torch.int64).unsqueeze(1)
        * combined_topk_padded
        + target_col
    )
    combined_indices.view(-1).scatter_(0, flat_target[mask_w], swa_val[mask_w])
    return combined_indices, combined_lens


def build_cp_full_prefill_positions(
    cp_ctx: CPContext,
    device: torch.device,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]":
    """Return full gathered per-token compressor metadata for CP prefill.

    Output order matches ``cp_all_gather_full[_varlen]`` after
    ``unpad_restore``: request 0 real tokens, request 1 real tokens, ...

    Returns ``(positions, b_idx, seq_start_per_req, cu_seq_per_req)``.
    """
    cached = getattr(cp_ctx, "_full_prefill_positions_cache", None)
    if cached is not None:
        target_device = torch.device(device)
        cached_device = cached[0].device
        if cached_device.type == target_device.type and (
            target_device.index is None or cached_device.index == target_device.index
        ):
            return cached
    lengths = cp_ctx.input_lengths_global.to(  # type: ignore[union-attr]
        device=device, dtype=torch.long
    )
    if cp_ctx.prefix_lengths is not None:
        prefixes = cp_ctx.prefix_lengths.to(device=device, dtype=torch.long)
    else:
        prefixes = torch.full(
            (int(lengths.numel()),),
            int(cp_ctx.prefix_length),
            dtype=torch.long,
            device=device,
        )

    total = int(cp_ctx.seq_len_full)
    batch_size = int(lengths.numel())
    fused = None
    if lengths.is_cuda and batch_size > 1:
        try:
            from rtp_llm.models_py.modules.dsv41._cp_metadata_triton import (
                try_build_cp_full_prefill_positions,
            )

            fused = try_build_cp_full_prefill_positions(
                lengths, prefixes, total_tokens=total
            )
        except (ImportError, ModuleNotFoundError):
            pass
    if fused is not None:
        pos, req = fused
    else:
        if batch_size == 1:
            req = torch.zeros(total, dtype=torch.long, device=device)
            prefix_host = getattr(cp_ctx, "prefix_lengths_host", None)
            start = (
                int(prefix_host[0])
                if prefix_host is not None and len(prefix_host) == 1
                else int(cp_ctx.prefix_length)
            )
            pos = torch.arange(start, start + total, dtype=torch.long, device=device)
        elif batch_size > 1:
            flat_offsets = torch.arange(total, dtype=torch.long, device=device)
            req = torch.repeat_interleave(
                torch.arange(batch_size, dtype=torch.long, device=device),
                lengths,
                output_size=total,
            )
            if cp_ctx.cu_seqlens_global is not None:
                starts = cp_ctx.cu_seqlens_global[:-1].to(
                    device=device, dtype=torch.long
                )
            else:
                starts = torch.zeros(batch_size, dtype=torch.long, device=device)
                starts[1:] = torch.cumsum(lengths[:-1], dim=0)
            pos = flat_offsets - starts[req] + prefixes[req]
        else:
            pos = torch.empty((0,), dtype=torch.long, device=device)
            req = torch.empty((0,), dtype=torch.long, device=device)
        pos = pos.contiguous()
        req = req.contiguous()

    if cp_ctx.cu_seqlens_global is not None:
        cu_seq = cp_ctx.cu_seqlens_global.to(
            device=device, dtype=torch.long
        ).contiguous()
    else:
        zero = torch.zeros(1, dtype=torch.long, device=device)
        cu_seq = torch.cat(
            [zero, torch.cumsum(lengths.to(torch.long), dim=0)]
        ).contiguous()
    result = (
        pos,
        req,
        prefixes.to(device=device, dtype=torch.long).contiguous(),
        cu_seq,
    )
    setattr(cp_ctx, "_full_prefill_positions_cache", result)
    return result


def combine_topk_swa_indices_cp_b1(
    topk_indices: torch.Tensor,
    global_positions: torch.Tensor,
    sp_int: int,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """B==1 scalar helper:
    vectorized replacement for ``_swa_ops_triton.combine_topk_swa_indices``.

    The Triton kernel computes ``pos = start_pos + token_idx_in_query``
    assuming Q is a contiguous sequence slice; under zigzag CP the
    rank-local Q rows correspond to non-contiguous global positions, so
    that formula breaks. This helper consumes ``cp_ctx.global_positions``
    directly to compute per-token ``pos`` and emits the same ``[T,
    align(topk+win, 128)]`` int32 layout — sentinel ``-1`` in the unused
    tail — plus ``[T]`` int32 ``combined_lens = topk_len + swa_len``.

    For each Q-row ``t`` with global position ``gp[t]``:
      * ``topk_len = min((gp+1) // ratio, topk)``
      * ``swa_len  = min(gp+1, win)``
      * row[0:topk_len]                 = topk_indices[t, 0:topk_len]
      * row[topk_len:topk_len+swa_len]  = N + (gp - gather_start) - swa_len + 1 + off
        where ``gather_start = sp_int - P``, ``P = min(sp_int, win-1)``.

    Workspace stride ``M`` is currently unused on this legacy B==1 helper
    (``M*batch_idx == 0``), but kept in the signature so callers can share the
    same dispatch shape as the B>=1 varlen helper.
    """
    device = topk_indices.device
    T = int(global_positions.shape[0])
    combined_topk_padded = ((topk + window_size + 127) // 128) * 128
    combined_indices = torch.full(
        (T, combined_topk_padded), -1, dtype=torch.int32, device=device
    )
    combined_lens = torch.zeros((T,), dtype=torch.int32, device=device)
    if T == 0:
        return combined_indices, combined_lens

    gp = global_positions.to(device=device, dtype=torch.int64)
    P = min(sp_int, window_size - 1)
    gather_start = sp_int - P

    topk_len = torch.minimum((gp + 1) // compress_ratio, gp.new_full((), topk)).to(
        torch.int64
    )
    swa_len = torch.minimum(gp + 1, gp.new_full((), window_size)).to(torch.int64)
    combined_lens = (topk_len + swa_len).to(torch.int32).contiguous()

    if topk > 0:
        off_k = torch.arange(topk, device=device, dtype=torch.int64).unsqueeze(0)
        mask_k = off_k < topk_len.unsqueeze(1)
        combined_indices[:, :topk] = torch.where(
            mask_k,
            topk_indices.to(torch.int32),
            torch.full_like(topk_indices, -1, dtype=torch.int32),
        )

    off_w = torch.arange(window_size, device=device, dtype=torch.int64).unsqueeze(0)
    mask_w = off_w < swa_len.unsqueeze(1)
    swa_val = (
        N + (gp - gather_start).unsqueeze(1) - swa_len.unsqueeze(1) + 1 + off_w
    ).to(torch.int32)
    target_col = topk_len.unsqueeze(1) + off_w
    flat_target = (
        torch.arange(T, device=device, dtype=torch.int64).unsqueeze(1)
        * combined_topk_padded
        + target_col
    )
    flat_target = flat_target[mask_w]
    flat_val = swa_val[mask_w]
    combined_indices.view(-1).scatter_(0, flat_target, flat_val)
    return combined_indices, combined_lens


# ---------------------------------------------------------------------------
# CP-sharded paged-pool block gather (Stage 5b).
#
# Under ``prefill_cp_config.kv_cache_sharded=true`` the CSA / HCA / INDEXER
# paged pools are RR-sharded across ``cp_size`` ranks: logical block ``b`` is
# physically owned by rank ``b % cp_size``. Prefill attention's
# ``_attn_via_workspace`` path needs the full request prefix to compute
# correctly, so we gather the missing (cp_size-1)/cp_size fraction from peer
# ranks via NCCL and interleave into logical order.
#
# This module ships two pieces so the interleave (pure tensor reshape) is
# unit-testable on CPU without a distributed init:
#
#   * ``cp_interleave_gathered_pool_blocks`` — pure tensor reorder
#   * ``cp_gather_request_pool_blocks``      — NCCL wrapper + interleave
# ---------------------------------------------------------------------------
def cp_interleave_gathered_pool_blocks(
    gathered: torch.Tensor,
    cp_size: int,
    total_logical_blocks: int,
) -> torch.Tensor:
    """Reorder rank-major NCCL all_gather output to logical block order.

    Args:
      gathered: ``[cp_size * L, *block_shape]`` — rank-major concatenation
                produced by ``all_gather`` of each rank's ``[L, *block_shape]``
                contribution. Rank ``r``'s contribution lives at rows
                ``[r*L, (r+1)*L)``.
      cp_size:  number of CP ranks.
      total_logical_blocks: actual logical block count for the request
                (``L * cp_size`` may overshoot when total is not divisible
                by ``cp_size``; trailing rows are dropped).

    Returns:
      ``[total_logical_blocks, *block_shape]`` in logical order.
      Logical block ``b`` is at row ``b``, sourced from rank ``b % cp_size``'s
      local block ``b // cp_size``.
    """
    n = gathered.size(0)
    L = n // cp_size
    block_shape = gathered.shape[1:]
    # Rank-major view: [cp_size, L, *block_shape] -> permute to
    # [L, cp_size, *block_shape] so flatten yields logical order
    # row[i*cp_size + r] == rank r local block i, equivalent to logical
    # block (r + i*cp_size).
    viewed = gathered.view(cp_size, L, *block_shape)
    perm_dims = (1, 0) + tuple(range(2, viewed.dim()))
    out = viewed.permute(*perm_dims).contiguous().view(cp_size * L, *block_shape)
    return out[:total_logical_blocks]


def cp_gather_request_pool_blocks(
    local_pool: torch.Tensor,
    local_block_table_for_req: torch.Tensor,
    cp_size: int,
    cp_rank: int,
    total_logical_blocks: int,
) -> torch.Tensor:
    """Gather one request's owned-block slice from each CP rank into logical order.

    Each rank packs its locally-owned blocks into a contiguous tensor, calls
    NCCL ``all_gather``, then reorders the result so logical block ``b`` is at
    row ``b``. Logical block ``b`` is owned by rank ``b % cp_size``.

    Args:
      local_pool: ``[num_pool_blocks, *block_shape]`` — this rank's full pool
                  storage (e.g. ``[N, block_size, slot_bytes]`` for FP8 paged
                  CSA / HCA / INDEXER pools).
      local_block_table_for_req: ``[L]`` int64 / int32 — physical pool block
                  ids, one per locally-owned logical position. Must be the
                  rank's view of the request's block table after Stage 5a's
                  ``HybridKVCacheAllocator`` allocation
                  (``L = ceil(total_logical_blocks / cp_size)``).
      cp_size, cp_rank: CP geometry.
      total_logical_blocks: logical block count for the request, used to
                  trim trailing padded rows when total is not a multiple of
                  ``cp_size``.

    Returns:
      ``[total_logical_blocks, *block_shape]`` logical-order assembly of the
      request's full prefix data.
    """
    # Pack owned blocks contiguously.
    local_owned = local_pool.index_select(
        0, local_block_table_for_req.to(device=local_pool.device, dtype=torch.long)
    ).contiguous()

    # NCCL all_gather. Each rank contributes [L, *block_shape] -> output is
    # [cp_size * L, *block_shape] rank-major.
    with record_function_range("dsv4.cp.all_gather.pool_blocks.launch"):
        gathered = all_gather(local_owned, group=Group.TP)

    return cp_interleave_gathered_pool_blocks(gathered, cp_size, total_logical_blocks)


# ---------------------------------------------------------------------------
# Stage 5b — per-iteration restore-indices builder (branch
# `_get_topk_ragged_cp_roundrobin` pattern).
#
# Each CP rank holds the OWNED K of every request (1/cp_size of the global
# token stream, RR by ``logical_block_idx % cp_size``). For prefill
# attention / indexer to see the full K, each layer:
#
#   1. gathers its LOCAL owned K from the local pool (one cp_gather op,
#      per-request ``cu_local_kv_seqlens`` is the count of owned tokens),
#   2. ``all_gather`` across cp_size ranks → ``[cp_size * local_kv_len, D]``
#      rank-major,
#   3. reorders into logical token order via the precomputed
#      ``restore_indices`` ``[total_kv_len]`` index tensor.
#
# This builder produces step (3)'s ``restore_indices`` once at prefill
# planning time. It is request-batched (concatenates per-request restore
# slices) so a single tensor covers the whole iteration.
# ---------------------------------------------------------------------------
def build_kv_allgather_restore_indices(
    per_req_total_kv_lens: torch.Tensor,
    cp_size: int,
    block_size: int,
    device: torch.device,
    *,
    total_kv_len: Optional[int] = None,
    total_local_kv: Optional[int] = None,
) -> torch.Tensor:
    """Compute the per-iteration restore index tensor.

    The all_gather output is laid out as ``[cp_size, sum_b L_b, D]`` (rank
    major; rank ``r``'s contribution lives at row range
    ``[r * sum_L, (r+1) * sum_L)``). We want to reorder this into logical
    token order (per request, then concatenated across requests).

    Owner rule: logical block ``b`` owned by rank ``b % cp_size``. Within a
    block, all ``block_size`` tokens have the same owner. So for request r
    with ``T_r`` total kv tokens:

      logical token ``t`` (in [0, T_r)) is owned by rank
      ``(t // block_size) % cp_size``, and lives at the rank's local
      position ``(t // block_size) // cp_size * block_size + t %
      block_size``.

    Args:
      per_req_total_kv_lens: ``[B]`` int64 — total KV tokens per request
            (== prefix_len + new_len for prefill iterations after the
            writer has written this iteration's K).
      cp_size: number of CP ranks.
      block_size: tokens per pool block (==
            ``cache_config.seq_size_per_block`` for the relevant pool;
            CSA/HCA/INDEXER pool block_size is uniform per pool).
      device: target device.

    Returns:
      ``restore_indices`` ``[total_kv_len]`` int64 — applied as
      ``flat_global = gathered_flat[restore_indices]``. Each row of
      ``flat_global`` is the K for that logical token, in
      request-concatenated logical order.
    """
    # Vectorized formulation (mirrors branch
    # ``flashmla_sparse_cp_impl.py:565-572`` plan()).
    total_kv_lens = per_req_total_kv_lens.to(dtype=torch.int64, device=device)
    if int(total_kv_lens.numel()) == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    batch_size = int(total_kv_lens.numel())
    total_real = (
        int(total_kv_len)
        if total_kv_len is not None
        else int(total_kv_lens.sum().item())
    )
    if total_real == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    if total_local_kv is None:
        if batch_size == 1 and total_kv_len is not None:
            total_local = cp_padded_local_kv_len(total_real, cp_size, block_size)
        else:
            local_per_req = cp_padded_local_kv_lens(total_kv_lens, cp_size, block_size)
            total_local = int(local_per_req.sum().item())
    else:
        total_local = int(total_local_kv)

    fused_restore = None
    if total_kv_lens.is_cuda:
        try:
            from rtp_llm.models_py.modules.dsv41._cp_metadata_triton import (
                try_build_cp_restore_indices,
            )

            fused_restore = try_build_cp_restore_indices(
                total_kv_lens,
                cp_size=cp_size,
                owner_block_size=block_size,
                total_tokens=total_real,
                total_local_kv=total_local,
            )
        except (ImportError, ModuleNotFoundError):
            pass
    if fused_restore is not None:
        return fused_restore

    local_per_req = cp_padded_local_kv_lens(total_kv_lens, cp_size, block_size)
    cu_local_per_req = torch.zeros(batch_size + 1, dtype=torch.int64, device=device)
    cu_local_per_req[1:] = torch.cumsum(local_per_req, dim=0)

    # Flat ``[total_real]`` arange of "logical token position within request".
    # Fully vectorized: positions_flat[i] = i - cu_starts[req_ids[i]] where
    # cu_starts is the exclusive prefix-sum of per-request lengths. Replaces
    # a per-request Python loop + B .item() syncs with two GPU ops.
    positions_flat = torch.arange(total_real, dtype=torch.int64, device=device)
    if batch_size == 1:
        # The production CPRR prefill path normally runs with B=1. Avoid both
        # repeat_interleave's dynamic-output synchronization and the request-id
        # metadata kernels in that case.
        cu_offsets = None
    else:
        req_ids = torch.repeat_interleave(
            torch.arange(batch_size, dtype=torch.int64, device=device),
            total_kv_lens,
            output_size=total_real,
        )
        cu_starts = torch.zeros(batch_size, dtype=torch.int64, device=device)
        cu_starts[1:] = torch.cumsum(total_kv_lens[:-1], dim=0)
        positions_flat = positions_flat - cu_starts[req_ids]
        cu_offsets = cu_local_per_req[req_ids]  # per-token rank-local request base
    global_block_idx = positions_flat // block_size
    token_in_block = positions_flat % block_size
    owner = global_block_idx % cp_size
    local_block_idx = global_block_idx // cp_size
    local_pos_in_req = local_block_idx * block_size + token_in_block
    # rank-major flat index:
    #   owner * total_local_kv + (cu_offset_of_request_for_this_rank + local_pos)
    # The cu_offset is the same value for every rank because all ranks pad
    # to identical L_r per request.
    restore = owner * total_local + local_pos_in_req
    if cu_offsets is not None:
        restore = restore + cu_offsets
    return restore.contiguous()


def cp_padded_local_kv_len(total_kv_len: int, cp_size: int, block_size: int) -> int:
    """Scalar counterpart of :func:`cp_padded_local_kv_lens`."""
    total_kv_len = int(total_kv_len)
    virtual_block_size = block_size * cp_size
    return ((total_kv_len + virtual_block_size - 1) // virtual_block_size) * block_size


def cp_actual_owned_kv_len(
    total_kv_len: int,
    cp_size: int,
    block_size: int,
    cp_rank: int,
) -> int:
    """Scalar counterpart of :func:`cp_actual_owned_kv_lens`."""
    total_kv_len = int(total_kv_len)
    full_blocks, tail = divmod(total_kv_len, block_size)
    owned_full_blocks = (
        (full_blocks - 1 - cp_rank) // cp_size + 1 if full_blocks > cp_rank else 0
    )
    owns_tail = tail > 0 and full_blocks % cp_size == cp_rank
    return owned_full_blocks * block_size + (tail if owns_tail else 0)


def cp_padded_local_kv_lens(
    per_req_total_kv_lens: torch.Tensor, cp_size: int, block_size: int
) -> torch.Tensor:
    """Uniform per-rank local KV lengths for CP all_gather.

    For request length ``T_r``, each rank contributes
    ``ceil(T_r / (block_size * cp_size)) * block_size`` rows so NCCL
    ``all_gather`` sees identical shapes. Rows past the actual owned count are
    padding and must be initialized by the caller before gather.
    """
    virtual_block_size = block_size * cp_size
    lens = per_req_total_kv_lens.to(torch.int64)
    n_virtual_blocks = (lens + virtual_block_size - 1) // virtual_block_size
    return n_virtual_blocks * block_size


def cp_actual_owned_kv_lens(
    per_req_total_kv_lens: torch.Tensor,
    cp_size: int,
    block_size: int,
    cp_rank: int,
) -> torch.Tensor:
    """Actual KV-token count written by ``cp_rank`` for each request.

    Ownership is block round-robin: logical block ``b`` belongs to
    ``b % cp_size``. The last owned block may be partial, so this can be
    smaller than :func:`cp_padded_local_kv_lens`.
    """
    T = per_req_total_kv_lens.to(torch.int64)
    total_blocks = (T + block_size - 1) // block_size
    raw = total_blocks - cp_rank
    n_owned = torch.where(
        raw > 0,
        (raw + cp_size - 1) // cp_size,
        torch.zeros_like(raw),
    )
    last_blk_idx = (n_owned - 1).clamp_min(0) * cp_size + cp_rank
    last_blk_size = torch.minimum(
        torch.full_like(T, block_size),
        (T - last_blk_idx * block_size).clamp_min(0),
    )
    return torch.where(
        n_owned > 0,
        (n_owned - 1) * block_size + last_blk_size,
        torch.zeros_like(T),
    )


def cp_should_gather(cp_ctx: Optional[CPContext], start_pos: int) -> bool:
    """Prefill-only gate: gather runs iff a CPContext is bound.

    ``start_pos`` is intentionally ignored: CP continuation prefill also
    receives only the rank-local suffix, so compressor/indexer state must still
    all-gather the current input before pooling.
    """
    return cp_ctx is not None and cp_ctx.cp_size > 1
