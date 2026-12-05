"""V4.1 decoder prefill compaction with an optional bounded replay domain.

L0--L20 retain the complete fresh input and decoder global KV. L21--L39
only evaluate the dependency windows of allocated SWA checkpoints and the
request end. The original cache geometry and wire format stay unchanged.
In opt-in bounded replay, only the final 128 rows are evaluated, with SWA
truncated to that domain. Those approximate decoder/draft pools are private
live state, excluded from prefix caching by the native cache policy.
Query rows are redistributed within CP; fresh KV is scattered back before
ordinary cache writes. No omitted row may be exposed as a prompt output.

All metadata decisions use the engine's rank-consistent host input contract.
Transport and scratch live for one forward, including the original-layout
indexer projection needed to preserve BF16 head-weight rounding.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv41 import _cp_collectives
from rtp_llm.models_py.modules.dsv41._prefill_stream import prefill_stream_is_capturing
from rtp_llm.models_py.modules.dsv41._profiler import record_function_range
from rtp_llm.models_py.modules.dsv41.attn_type import DECODER_SWA_KV, SWA_KV
from rtp_llm.models_py.modules.dsv41.cp import CPContext, cp_swa_replay_starts
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import as_attention_inputs_by_tag

_TAIL_TOKENS = 3072
_MIN_TOKENS = 32768
_MIN_L20_SPLIT_TOKENS = 65536
_DERIVED_KEYS = (
    "prefill_chunk_meta",
    "prefill_kv_workspace",
    "prefill_index_plan",
    "prefill_candidate_mask",
    "candidate_mask",
    "prefill_sparse_plans",
    "prefill_score_bounds",
    "prefill_meta_common",
)


def permits_ced(inputs) -> bool:
    """Missing/old native contracts conservatively keep all prompt rows."""
    return (
        getattr(inputs, "need_all_logits", None) is False
        and getattr(inputs, "need_all_hidden_states", None) is False
    )


def checkpoint_positions(prefix, length, block_ids, block_span, ring_entries):
    """Return fresh-concat row indices, covering every allocated ring write.

    Physical SWA columns cover block_span raw tokens (including CP scaling).
    Reserve blocks beyond the current end and prefix-only blocks do not write.
    The 19 causal windows contribute 19*127 predecessor rows. Keeping at least
    3072 also bounds padding variations to the previously validated geometry.
    """
    end = prefix + length
    halo = max(_TAIL_TOKENS, 19 * 127 + ring_entries)
    endpoints = [end]
    for column, physical_id in enumerate(block_ids):
        start = column * block_span
        stop = min(start + block_span, end)
        if physical_id > 0 and start < end and stop > prefix:
            endpoints.append(stop)
    intervals = []
    for stop in sorted(set(endpoints)):
        start = max(prefix, stop - halo)
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], stop)
        else:
            intervals.append((start, stop))
    return torch.cat(
        [
            torch.arange(start - prefix, stop - prefix, dtype=torch.int64)
            for start, stop in intervals
        ]
    )


def _supported_model(v4) -> bool:
    args = getattr(v4, "args", None)
    layers = getattr(v4, "layers", ())
    captures = tuple(getattr(v4, "capture_aux_hidden_layer_ids", ()))
    if (
        args is None
        or getattr(args, "v41_config", None) is None
        or not getattr(v4, "fp8_kv_cache", False)
        or getattr(args, "n_layers", 0) != 40
        or len(layers) != 40
        or getattr(args, "window_size", 0) != 128
        or getattr(args, "dim", 0) != 5120
        or getattr(args, "hc_mult", 0) != 4
        or getattr(args, "n_hash_layers", -1) != 0
        or len(set(captures)) != len(captures)
        or any(layer not in (37, 38, 39) for layer in captures)
        # Ordinary MTP has a different full-hidden handoff contract.
        or (not captures and getattr(v4, "_mtp_hidden_buffer", None) is not None)
    ):
        return False
    for index in range(20, 40):
        layer = layers[index]
        attn = getattr(layer, "attn", None)
        if (
            attn is None
            or getattr(attn, "layer_id", -1) != index
            or getattr(attn, "kv_source_layer_id", None) != 20
            or getattr(attn, "index_source_layer_id", None)
            != 20 + (index - 20) // 4 * 4
            or getattr(attn, "compress_ratio", 0) != 1
            or getattr(attn, "window_size", 0) != 128
            or bool(getattr(attn, "is_kv_source", False)) != (index == 20)
            or bool(getattr(attn, "is_index_source", False)) != (index % 4 == 0)
            or getattr(layer, "engram", None) is not None
        ):
            return False
    return True


def _split_matrix(source_owners, destination_owners, cp_size):
    counts = np.bincount(
        source_owners * cp_size + destination_owners, minlength=cp_size * cp_size
    ).reshape(cp_size, cp_size)
    return tuple(tuple(row) for row in counts.tolist())


@dataclass
class _RowExchange:
    """A bijection on real selected rows; padding is never sent back."""

    original_rows: int
    compact_rows: int
    send_indices: torch.Tensor
    receive_positions: torch.Tensor
    send_sizes: Tuple[int, ...]
    receive_sizes: Tuple[int, ...]
    group: Any
    splits_matrix: Tuple[Tuple[int, ...], ...]
    candidate_rows_host: Optional[Tuple[int, ...]] = None
    projection_groups_host: Tuple = ()
    receive_is_identity: bool = False
    # Keep the immutable pinned upload alive through this forward. Each layout
    # owns fresh host/device storage, including when earlier H2D is pending.
    _layout_host_buffer: Optional[torch.Tensor] = field(default=None, repr=False)

    def _exchange_into(self, received, value, rows, *, transpose=False):
        if _cp_collectives.try_all_to_all_into(
            received,
            value,
            self.group,
            self.splits_matrix,
            rows=rows,
            transpose=transpose,
        ):
            return
        send_sizes, receive_sizes = self.send_sizes, self.receive_sizes
        if transpose:
            send_sizes, receive_sizes = receive_sizes, send_sizes
        torch.distributed.all_to_all_single(
            received,
            value.index_select(0, rows),
            output_split_sizes=list(receive_sizes),
            input_split_sizes=list(send_sizes),
            group=self.group,
        )

    def compact(self, value):
        received = value.new_empty((sum(self.receive_sizes), *value.shape[1:]))
        self._exchange_into(received, value, self.send_indices)
        if self.receive_is_identity:
            return received
        output = value.new_zeros((self.compact_rows, *value.shape[1:]))
        return output.index_copy_(0, self.receive_positions, received)

    def restore(self, value, out=None):
        received = value.new_empty((sum(self.send_sizes), *value.shape[1:]))
        self._exchange_into(received, value, self.receive_positions, transpose=True)
        if out is None:
            out = value.new_empty((self.original_rows, *value.shape[1:]))
        # received is independent even when value and out alias the aux buffer.
        out.zero_()
        return out.index_copy_(0, self.send_indices, received)


def _host_cp_metadata(info, name):
    host = getattr(info, name + "_cpu", None)
    if not isinstance(host, torch.Tensor) or host.numel() == 0:
        host = getattr(info, name)
    return host.detach()


def _clear_attention_metadata(attn):
    """Release cached query views at the same boundary as their index plan."""
    try:
        meta = attn._prefill_meta_shared
    except AttributeError:
        meta = None
    try:
        workspace = meta.workspace
    except AttributeError:
        workspace = None
    if workspace is not None:
        workspace.clear_attention_metadata()


def _bounded_replay_selected(lengths, starts):
    """Build only retained per-request rows, avoiding Torch CPU thread dispatch."""
    if (
        len(lengths) == len(starts)
        and all(type(n) is int and n >= 0 for n in lengths)
        and all(type(s) is int and 0 <= s <= n for n, s in zip(lengths, starts))
    ):
        parts, offset = [], 0
        for length, start in zip(lengths, starts):
            parts.append(np.arange(offset + start, offset + length, dtype=np.int64))
            offset += length
        selected = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        return (
            torch.from_numpy(selected)
            if selected.size
            else torch.empty(0, dtype=torch.int64)
        )
    lengths_t = torch.tensor(lengths, dtype=torch.int64)
    starts_t = torch.tensor(starts, dtype=torch.int64)
    counts = lengths_t - starts_t
    total = int(counts.sum())
    request = torch.repeat_interleave(
        torch.arange(lengths_t.numel(), dtype=torch.int64), counts
    )
    count_starts = torch.cumsum(counts, 0) - counts
    within = torch.arange(total, dtype=torch.int64) - count_starts[request]
    offsets = torch.cumsum(lengths_t, 0) - lengths_t
    return offsets[request] + starts_t[request] + within


def _query_layout_reference_counts(lengths, prefixes, original_chunks, selected, cp):
    """Find per-request selection bounds and CP-padded counts on the host."""
    lengths_t = torch.tensor(lengths, dtype=torch.int64)
    prefixes_t = torch.tensor(prefixes, dtype=torch.int64)
    original_chunks_t = torch.tensor(original_chunks, dtype=torch.int64)
    original_starts = torch.cumsum(lengths_t, 0) - lengths_t
    request_ends = torch.cumsum(lengths_t, 0)
    # Both lower bounds preserve the half-open [request start, request end).
    lo = torch.searchsorted(selected, original_starts, right=False)
    hi = torch.searchsorted(selected, request_ends, right=False)
    counts = hi - lo
    padded_counts = ((counts + 2 * cp - 1) // (2 * cp)) * (2 * cp)
    return (
        lengths_t,
        prefixes_t,
        original_chunks_t,
        original_starts,
        lo,
        hi,
        counts,
        padded_counts,
    )


def _reference_query_layout_loop(
    lengths,
    prefixes,
    original_chunks,
    selected,
    cp,
    rank,
    owners,
    local,
    local_positions,
    absolute_positions,
    request_ids,
    local_real,
    chunks,
):
    """Original per-request loop layout; retained as the parity oracle."""
    original_start, padded_start, local_start = 0, 0, 0
    for request, (length, prefix, original_chunk) in enumerate(
        zip(lengths, prefixes, original_chunks)
    ):
        chosen = selected[
            (selected >= original_start) & (selected < original_start + length)
        ]
        count = chosen.numel()
        padded = ((count + 2 * cp - 1) // (2 * cp)) * (2 * cp)
        chunk, half = padded // cp, padded // (2 * cp)
        canonical = torch.arange(count, dtype=torch.int64)
        pair = canonical // half
        owner = torch.where(pair < cp, pair, 2 * cp - 1 - pair)
        row = canonical % half + torch.where(pair < cp, 0, half)
        own = owner == rank
        positions = torch.full((chunk,), length - 1, dtype=torch.int64)
        positions[row[own]] = chosen[own] - original_start
        real = torch.zeros(chunk, dtype=torch.bool)
        real[row[own]] = True
        owners.append(owner)
        local.append(row + local_start)
        local_positions.append(positions + padded_start)
        absolute_positions.append(positions + prefix)
        request_ids.append(torch.full((chunk,), request, dtype=torch.int32))
        local_real.append(real)
        chunks.append(chunk)
        original_start += length
        padded_start += original_chunk * cp
        local_start += chunk


def _vectorized_query_layout_rows(
    lengths,
    prefixes,
    original_chunks,
    selected,
    cp,
    rank,
    owners,
    local,
    local_positions,
    absolute_positions,
    request_ids,
    local_real,
    chunks,
):
    """Build the loop's row layout with batched selection and scatter."""
    (
        lengths_t,
        prefixes_t,
        original_chunks_t,
        original_starts,
        lo,
        _hi,
        counts,
        padded_counts,
    ) = _query_layout_reference_counts(lengths, prefixes, original_chunks, selected, cp)
    request_count = lengths_t.numel()
    chunks_t = padded_counts // cp
    halves_t = padded_counts // (2 * cp)
    rows = int(chunks_t.sum())

    # Expand request metadata along the selected-token axis.
    canonical_request = torch.repeat_interleave(
        torch.arange(request_count, dtype=torch.int64), counts
    )
    count_starts = torch.cumsum(counts, 0) - counts
    canonical = (
        torch.arange(int(counts.sum()), dtype=torch.int64)
        - count_starts[canonical_request]
    )
    half_of = halves_t[canonical_request]
    pair = canonical // half_of
    owner = torch.where(pair < cp, pair, 2 * cp - 1 - pair)
    row = canonical % half_of + torch.where(pair < cp, 0, half_of)
    chunk_starts = torch.cumsum(chunks_t, 0) - chunks_t
    local_rows = row + chunk_starts[canonical_request]
    own = owner == rank
    chosen = selected[lo[canonical_request] + canonical]

    # Padding retains each request's last position and is marked non-real.
    row_request = torch.repeat_interleave(
        torch.arange(request_count, dtype=torch.int64), chunks_t
    )
    positions = (lengths_t[row_request] - 1).contiguous()
    real = torch.zeros(rows, dtype=torch.bool)
    if bool(own.any()):
        own_local = local_rows[own]
        own_values = chosen[own] - original_starts[canonical_request][own]
        positions = positions.index_copy(0, own_local, own_values)
        real = real.index_copy(
            0, own_local, torch.ones(own_values.shape, dtype=torch.bool)
        )
    padded_starts = (torch.cumsum(original_chunks_t, 0) - original_chunks_t)[
        row_request
    ] * cp

    owners.append(owner)
    local.append(local_rows)
    local_positions.append(positions + padded_starts)
    absolute_positions.append(positions + prefixes_t[row_request])
    request_ids.append(row_request.to(torch.int32))
    local_real.append(real)
    chunks.extend(int(chunk) for chunk in chunks_t.tolist())


def _upload_layout_arrays(arrays, device):
    """Upload heterogeneous host metadata once, preserving exact integer types.

    Packing uses NumPy views over a Torch-owned slab, avoiding per-array Torch
    construction/copy dispatch. Typed device views share that one allocation;
    all offsets are aligned, including empty and strided source arrays.
    """
    dtypes = {
        np.dtype("int64"): torch.int64,
        np.dtype("int32"): torch.int32,
        np.dtype("bool"): torch.bool,
    }
    offsets, size = [], 0
    for array in arrays:
        # Match independently allocated tensors for downstream JIT alignment.
        alignment = 16
        size = (size + alignment - 1) // alignment * alignment
        offsets.append(size)
        size += array.nbytes
    # Every dtype view spans the entire byte slab, so round its length too.
    size = (size + 15) // 16 * 16
    host = torch.empty(size, dtype=torch.uint8, pin_memory=device.type == "cuda")
    raw = host.numpy()
    for array, offset in zip(arrays, offsets):
        raw[offset : offset + array.nbytes].view(array.dtype)[:] = array
    packed = host.to(device, non_blocking=True)
    typed = {dtype: packed.view(dtypes[dtype]) for dtype in {a.dtype for a in arrays}}
    views = tuple(
        typed[array.dtype].as_strided(
            (array.size,), (1,), offset // array.dtype.itemsize
        )
        for array, offset in zip(arrays, offsets)
    )
    return views, host


def _host_query_layout(original, selected, group, *, keep_candidate_rows):
    """Build only selected-row transport and this rank's compact CPU layout.

    The native mask is normally a real-token prefix plus padding per request.
    Validate that contract without constructing full-length long/bool tensors,
    then gather the *actual* inverse map only at selected padded positions.
    An arbitrary restore permutation is supported; unusual masks use fallback.
    One pinned upload publishes the host plan; no GPU shape reads are needed.
    """
    lengths = original.input_lengths_global_host
    prefixes = original.prefix_lengths_host
    chunks = original.chunk_lengths_per_req
    cp, rank = original.cp_size, original.cp_rank
    if (
        not lengths
        or prefixes is None
        or chunks is None
        or len(lengths) != len(prefixes)
        or len(lengths) != len(chunks)
        or type(cp) is not int
        or cp <= 0
        or type(rank) is not int
        or not 0 <= rank < cp
        or any(type(n) is not int or n <= 0 for n in lengths)
        or any(type(n) is not int or n < 0 for n in prefixes)
        or any(type(n) is not int or n <= 0 for n in chunks)
        or sum(lengths) != original.seq_len_full
        or sum(chunks) != original.chunk_length
    ):
        return None
    try:
        restore = _host_cp_metadata(original.cp_info, "prefill_qkv_restore_indice")
        mask = _host_cp_metadata(original.cp_info, "prefill_qkv_padding_mask")
    except (AttributeError, RuntimeError, TypeError):
        return None
    for tensor in (selected, restore, mask):
        if (
            not torch.is_tensor(tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.ndim != 1
            or tensor.is_conj()
            or tensor.is_neg()
        ):
            return None
    if (
        selected.dtype != torch.int64
        or selected.numel() == 0
        or restore.dtype not in (torch.int32, torch.int64)
        or mask.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64)
        or restore.numel() != original.padded_seq_len
        or mask.numel() != original.padded_seq_len
        or original.padded_seq_len != original.chunk_length * cp
    ):
        return None
    selected_np = selected.numpy()
    if (
        selected_np[0] < 0
        or selected_np[-1] >= original.seq_len_full
        or np.any(selected_np[1:] < selected_np[:-1])
    ):
        return None
    lengths_np = np.asarray(lengths, dtype=np.int64)
    prefixes_np = np.asarray(prefixes, dtype=np.int64)
    original_chunks = np.asarray(chunks, dtype=np.int64)
    padded_lengths = original_chunks * cp
    mask_np = mask.numpy()
    if (
        np.any(padded_lengths < lengths_np)
        or np.count_nonzero(mask_np) != original.seq_len_full
    ):
        return None
    padded_ends = np.cumsum(padded_lengths)
    padded_starts = padded_ends - padded_lengths
    padding = padded_lengths > lengths_np
    # With exactly sum(lengths) nonzero entries, zero padding implies every
    # real position is nonzero. Only nonempty padding intervals need separate
    # validation, including ragged requests; there is no uniform-shape branch.
    for start, stop in zip((padded_starts + lengths_np)[padding], padded_ends[padding]):
        if np.count_nonzero(mask_np[start:stop]):
            return None

    ends = np.cumsum(lengths_np)
    starts = ends - lengths_np
    lower = np.searchsorted(selected_np, starts)
    counts = np.searchsorted(selected_np, ends) - lower
    padded_counts = (counts + 2 * cp - 1) // (2 * cp) * (2 * cp)
    compact_chunks, halves = padded_counts // cp, padded_counts // (2 * cp)
    count_starts = np.cumsum(counts) - counts
    chunk_starts = np.cumsum(compact_chunks) - compact_chunks
    request = np.repeat(np.arange(len(lengths), dtype=np.int64), counts)
    canonical = np.arange(selected_np.size, dtype=np.int64) - count_starts[request]
    half = halves[request]
    pair = canonical // half
    owners = np.where(pair < cp, pair, 2 * cp - 1 - pair)
    local = canonical % half + np.where(pair < cp, 0, half) + chunk_starts[request]
    own = owners == rank
    rows = int(compact_chunks.sum())
    row_request = np.repeat(np.arange(len(lengths), dtype=np.int64), compact_chunks)
    positions = lengths_np[row_request] - 1
    positions[local[own]] = selected_np[own] - starts[request[own]]
    real = np.zeros(rows, dtype=np.bool_)
    real[local[own]] = True
    source_positions = selected_np + padded_starts[request] - starts[request]
    source_flat = restore.numpy()[source_positions].astype(np.int64, copy=False)
    source_owners = source_flat // original.chunk_length
    source_rows = source_flat % original.chunk_length

    splits_matrix = _split_matrix(source_owners, owners, cp)
    sends, receives, group_arrays = [], [], []
    projection_groups = []
    for peer in range(cp):
        outgoing = (source_owners == rank) & (owners == peer)
        incoming = (source_owners == peer) & own
        send, receive = source_rows[outgoing], local[incoming]
        source = source_rows[incoming]
        sends.append(send)
        receives.append(receive)
        if receive.size:
            group_arrays.extend((receive, source))
            if keep_candidate_rows:
                projection_groups.append(
                    (tuple(receive.tolist()), tuple(source.tolist()))
                )
    receive_positions = np.concatenate(receives)
    absolute = positions + prefixes_np[row_request]
    arrays = (
        np.concatenate(sends),
        receive_positions,
        positions + padded_starts[row_request],
        absolute,
        real,
        owners * rows + local,
        row_request.astype(np.int32),
        selected_np,
        *group_arrays,
    )
    (
        send_device,
        receive_device,
        relative_device,
        absolute_device,
        real_device,
        restore_device,
        request_device,
        selected_device,
        *group_devices,
    ), host_buffer = _upload_layout_arrays(arrays, original.global_positions.device)
    # Keep peer arrays independently aligned even for odd ragged split sizes;
    # downstream JIT kernels see the same alignment as separate allocations.
    groups = tuple(zip(group_devices[::2], group_devices[1::2]))
    send_sizes = splits_matrix[rank]
    receive_sizes = tuple(source[rank] for source in splits_matrix)
    exchange = _RowExchange(
        original.chunk_length,
        rows,
        send_device,
        receive_device,
        send_sizes,
        receive_sizes,
        group,
        splits_matrix,
        candidate_rows_host=(
            tuple(sorted(source_rows[source_owners == rank].tolist()))
            if keep_candidate_rows
            else None
        ),
        projection_groups_host=tuple(projection_groups),
        receive_is_identity=(
            sum(receive_sizes) == rows
            and np.array_equal(receive_positions, np.arange(rows, dtype=np.int64))
        ),
        _layout_host_buffer=host_buffer,
    )
    context = replace(
        original,
        chunk_length=rows,
        padded_seq_len=rows * cp,
        relative_positions=relative_device,
        global_positions=absolute_device,
        first_position_host=int(absolute[0]),
        local_is_real=real_device,
        unpad_restore=restore_device,
        unpad_restore_is_prefix=False,
        chunk_lengths_per_req=tuple(compact_chunks.tolist()),
        req_id_per_token=request_device,
        gather_restore_positions=selected_device,
    )
    return context, exchange, tuple(groups)


def _query_layout(original, selected, group, *, keep_candidate_rows=False):
    with record_function_range("dsv41.ced.query_layout"):
        if os.environ.get("DSV41_CED_VECTOR_LAYOUT", "1") == "1":
            fast = _host_query_layout(
                original, selected, group, keep_candidate_rows=keep_candidate_rows
            )
            if fast is not None:
                return fast
        return _query_layout_fallback(
            original, selected, group, keep_candidate_rows=keep_candidate_rows
        )


def _query_layout_fallback(original, selected, group, *, keep_candidate_rows=False):
    """Derive transport from the actual engine inverse map, not rank0 ownership."""
    device = original.global_positions.device
    cp, rank = original.cp_size, original.cp_rank
    lengths = original.input_lengths_global_host or (original.seq_len_full,)
    prefixes = original.prefix_lengths_host or (original.prefix_length,)
    original_chunks = original.chunk_lengths_per_req or (original.chunk_length,)
    owners, local, local_positions, absolute_positions, request_ids = [], [], [], [], []
    local_real, chunks = [], []
    if os.environ.get("DSV41_CED_VECTOR_LAYOUT", "1") == "1":
        _vectorized_query_layout_rows(
            lengths,
            prefixes,
            original_chunks,
            selected,
            cp,
            rank,
            owners,
            local,
            local_positions,
            absolute_positions,
            request_ids,
            local_real,
            chunks,
        )
    else:
        _reference_query_layout_loop(
            lengths,
            prefixes,
            original_chunks,
            selected,
            cp,
            rank,
            owners,
            local,
            local_positions,
            absolute_positions,
            request_ids,
            local_real,
            chunks,
        )
    owners, local = torch.cat(owners), torch.cat(local)
    rows = sum(chunks)
    padded = rows * cp
    info = original.cp_info
    restore = _host_cp_metadata(info, "prefill_qkv_restore_indice").long()
    mask = _host_cp_metadata(info, "prefill_qkv_padding_mask").bool()
    source_flat = restore[mask].index_select(0, selected)
    source_owners = source_flat // original.chunk_length
    source_rows = source_flat % original.chunk_length
    own = owners == rank
    splits_matrix = _split_matrix(source_owners.numpy(), owners.numpy(), cp)
    sends, receives, indexer_groups = [], [], []
    projection_groups_host = []
    for peer in range(cp):
        outgoing = (source_owners == rank) & (owners == peer)
        incoming = (source_owners == peer) & own
        sends.append(source_rows[outgoing])
        receives.append(local[incoming])
        if incoming.any():
            indexer_groups.append(
                (
                    local[incoming].to(device, non_blocking=True),
                    source_rows[incoming].to(device, non_blocking=True),
                )
            )
            if keep_candidate_rows:
                projection_groups_host.append(
                    (
                        tuple(local[incoming].tolist()),
                        tuple(source_rows[incoming].tolist()),
                    )
                )
    receive_positions_host = torch.cat(receives)
    send_sizes = splits_matrix[rank]
    receive_sizes = tuple(source[rank] for source in splits_matrix)
    exchange = _RowExchange(
        original.chunk_length,
        rows,
        torch.cat(sends).to(device, non_blocking=True),
        receive_positions_host.to(device, non_blocking=True),
        send_sizes,
        receive_sizes,
        group,
        splits_matrix,
        candidate_rows_host=(
            tuple(sorted(source_rows[source_owners == rank].tolist()))
            if keep_candidate_rows
            else None
        ),
        projection_groups_host=tuple(projection_groups_host),
        receive_is_identity=(
            sum(receive_sizes) == rows
            and torch.equal(
                receive_positions_host, torch.arange(rows, dtype=torch.int64)
            )
        ),
    )
    # Only query geometry changes. All write-side lengths and true prefixes
    # remain original; cp.py scatters gathered KV into that original fresh view.
    context = replace(
        original,
        chunk_length=rows,
        padded_seq_len=padded,
        relative_positions=torch.cat(local_positions).to(device, non_blocking=True),
        global_positions=torch.cat(absolute_positions).to(device, non_blocking=True),
        first_position_host=int(torch.cat(absolute_positions)[0]),
        local_is_real=torch.cat(local_real).to(device, non_blocking=True),
        unpad_restore=(owners * rows + local).to(device, non_blocking=True),
        unpad_restore_is_prefix=False,
        chunk_lengths_per_req=tuple(chunks),
        req_id_per_token=torch.cat(request_ids).to(device, non_blocking=True),
        gather_restore_positions=selected.to(device, non_blocking=True),
    )
    return context, exchange, tuple(indexer_groups)


@dataclass
class CEDPlan:
    """One forward's query domain and reversible CP transport."""

    original_context: CPContext
    context: CPContext
    cu_seqlens: torch.Tensor
    exchange: _RowExchange
    indexer_groups: Tuple
    _capture_ids: Tuple[int, ...]
    admission_group: Any = None
    early_indexer: bool = field(default=False, init=False)
    early_indexer_fallback: bool = field(default=False, init=False)
    _early_admission: Optional[Tuple] = field(default=None, init=False, repr=False)
    _router_groups: Optional[Tuple] = field(default=None, init=False)
    _router_chunk_rows: Optional[int] = field(default=None, init=False)
    _router_gate_groups: Optional[Tuple] = field(default=None, init=False)
    _router_groups_host: list[torch.Tensor] = field(
        default_factory=list, init=False, repr=False
    )

    @classmethod
    @torch.inference_mode()
    def create(
        cls,
        v4,
        cp_ctx,
        attn_inputs,
        kv_cache,
        *,
        prepare_hidden_fn=None,
        bounded_replay=False,
    ):
        # Host metadata and the request gate are broadcast by the engine to all
        # TP ranks. No extra device->host voting in the prefill critical path.
        if (
            not isinstance(cp_ctx, CPContext)
            or cp_ctx.cp_size < 1
            or cp_ctx.seq_len_full < (128 if bounded_replay else _MIN_TOKENS)
            or not cp_ctx.global_positions.is_cuda
            or prepare_hidden_fn is not None
            or kv_cache is None
            or not bool(getattr(attn_inputs, "is_prefill", False))
            or bool(getattr(attn_inputs, "is_target_verify", False))
            or bool(getattr(attn_inputs, "is_cuda_graph", False))
            or not _supported_model(v4)
            or not torch.distributed.is_initialized()
            or prefill_stream_is_capturing()
        ):
            return None
        lengths = cp_ctx.input_lengths_global_host
        prefixes = cp_ctx.prefix_lengths_host
        chunks = cp_ctx.chunk_lengths_per_req
        if (
            not lengths
            or prefixes is None
            or chunks is None
            or len(prefixes) != len(lengths)
            or len(chunks) != len(lengths)
            or any(n <= 0 for n in lengths)
            or any(p < 0 for p in prefixes)
            or (len(lengths) == 1 and prefixes != (cp_ctx.prefix_length,))
            or sum(lengths) != cp_ctx.seq_len_full
            or sum(chunks) != cp_ctx.chunk_length
            or (not bounded_replay and len(lengths) != 1)
        ):
            return None
        regions = tuple(getattr(kv_cache, "group_tags", ()))
        region = DECODER_SWA_KV if bounded_replay else SWA_KV
        groups = [i for i, r in enumerate(regions) if str(r) == str(region)]
        by_tag = as_attention_inputs_by_tag(attn_inputs, kv_cache)
        region_inputs = by_tag.get(str(region))
        try:
            host = region_inputs.kv_cache_block_id
        except AttributeError:
            host = None
        spans = tuple(
            kv_cache.get_seq_size_per_block(tag) for tag in kv_cache.group_tags
        )
        if len(groups) != 1:
            return None
        for tag in regions:
            region = by_tag.get(str(tag))
            try:
                block_table = region.kv_cache_block_id
            except AttributeError:
                return None
            if block_table is None:
                return None
        if (
            not isinstance(host, torch.Tensor)
            # Only exact CED reads the selected table values (``host[0].tolist()``)
            # and therefore needs a host-resident tensor. Bounded replay uses the
            # shape only, so a CUDA table (RTP_LLM_DEVICE_INPUT=1) is fine.
            or (not bounded_replay and host.device.type != "cpu")
            or host.ndim != 2
            or host.shape[0] != len(lengths)
            or len(spans) != len(regions)
            or spans[groups[0]] <= 0
        ):
            return None
        group_id = groups[0]
        base = kv_cache.get_layer_cache(21, regions[group_id]).kv_cache_base
        # V4.1 SWA is a byte-sliced 528-byte entry across CP ranks. The native
        # descriptor includes speculative lookahead in the actual ring stride.
        if base is None or base.ndim != 2 or base.numel() == 0:
            return None
        full_stride = (
            base.shape[1]
            * base.element_size()
            * (cp_ctx.cp_size if cp_ctx.kv_cache_sharded else 1)
        )
        # Native block strides include up to 511 bytes of TMA padding. Match
        # AttentionV41FP8._swa_entries_per_block, which excludes that padding.
        if full_stride < 528:
            return None
        from rtp_llm.models_py.modules.dsv41.fp8._kv_cache_utils import pool_entry_count

        ring_entries = (
            pool_entry_count(kv_cache, regions[group_id]) or full_stride // 528
        )
        if bounded_replay:
            # Only live decode state is produced. Native cache policy must
            # exclude these decoder/draft SWA pools from prefix reuse.
            starts = tuple(max(n - 128, 0) for n in lengths)
            selected = _bounded_replay_selected(lengths, starts)
        else:
            selected = checkpoint_positions(
                cp_ctx.prefix_length,
                cp_ctx.seq_len_full,
                host[0].tolist(),
                spans[group_id],
                ring_entries,
            )
        # Exact CED avoids transport for dense checkpoints. Approximate replay
        # uses the same 128-row domain even immediately above that boundary.
        if selected.numel() == cp_ctx.seq_len_full or (
            not bounded_replay and selected.numel() * 2 >= cp_ctx.seq_len_full
        ):
            return None
        group = collective_torch._get_group(Group.TP)
        context, exchange, indexer_groups = _query_layout(
            cp_ctx, selected, group, keep_candidate_rows=bounded_replay
        )
        if bounded_replay:
            if len(lengths) == 1:
                context.swa_replay_start = starts[0]
            else:
                context.swa_replay_starts_host = starts
        cumulative = [0]
        for chunk in context.chunk_lengths_per_req:
            cumulative.append(cumulative[-1] + chunk)
        cumulative_device = torch.tensor(cumulative, dtype=torch.int32).to(
            cp_ctx.global_positions.device, non_blocking=True
        )
        capture_ids = tuple(v4.capture_aux_hidden_layer_ids)
        try:
            admission_group = v4._dsv41_ced_admission_group
        except AttributeError:
            admission_group = None
        return cls(
            cp_ctx,
            context,
            cumulative_device,
            exchange,
            indexer_groups,
            capture_ids,
            admission_group=admission_group,
        )

    @contextmanager
    def candidate_publication(self, shared):
        """Limit L20 publication only when this forward will compact its consumers."""
        rows = self.exchange.candidate_rows_host
        if cp_swa_replay_starts(self.context) is None or rows is None:
            yield
            return
        shared["ced_candidate_rows"] = rows
        try:
            yield
        finally:
            shared.pop("ced_candidate_rows", None)

    def can_split_l20(self, v4):
        """Keep Stage0 publication/compaction if a split interface is absent."""
        early = self.original_context.seq_len_full < _MIN_L20_SPLIT_TOKENS
        if early and not (
            os.environ.get("DSV41_CED_EARLY_INDEXER", "0") == "1"
            and self.context.chunk_length < self.original_context.chunk_length
        ):
            return False
        block = v4.layers[20]
        interfaces = (
            cp_swa_replay_starts(self.context) is not None
            and callable(getattr(block, "forward_prefill_ced_l20", None))
            and callable(getattr(block.attn, "_prefill_produce", None))
            and callable(getattr(block.attn, "_prefill_query", None))
            and hasattr(getattr(block, "attn_hc", None), "pre_mix_out")
            and callable(getattr(getattr(block, "ffn", None), "_should_chunk", None))
            and callable(
                getattr(
                    getattr(getattr(block, "ffn", None), "gate", None),
                    "_project_scores",
                    None,
                )
            )
        )
        if not interfaces:
            return False
        # The callback maps all compact rows. A separately chunked compact FFN
        # would need its own call-local row offsets, so retain Stage0 there.
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            planned_moe_tokens,
        )

        planned = planned_moe_tokens()
        if block.ffn._should_chunk(
            self.context.chunk_length if planned is None else planned
        ):
            return False
        from rtp_llm.models_py.modules.dsv41.hc.v41_mega_mhc import (
            can_preserve_compact_mhc,
        )

        if not can_preserve_compact_mhc(
            block.attn_hc,
            getattr(block, "ffn_hc", None),
            getattr(block, "ffn_norm", None),
            use_prepared=True,
            original_tokens=self.original_context.chunk_length,
            compact_tokens=self.context.chunk_length,
        ):
            return False
        if early:
            if self.admission_group is None or block.ffn._should_chunk(
                self.original_context.chunk_length
            ):
                return False
            config = block.attn.v41_config or {}
            candidate_span = config.get("candidate_block_size", 0) * config.get(
                "candidate_topk_blocks", 0
            )
            original = self.original_context
            visible = max(
                (
                    prefix + count
                    for prefix, count in zip(
                        original.prefix_lengths_host or (),
                        original.input_lengths_global_host or (),
                    )
                ),
                default=0,
            )
            if candidate_span <= 0 or visible <= candidate_span:
                return False
            self.early_indexer = True
        else:
            self._prepare_router_projection(block.ffn)
        return True

    def _can_use_original_routing(self, ffn, x):
        from rtp_llm.models_py.modules.dsv41.moe.mega_gate import can_use_mega_gate

        try:
            strategy = ffn._strategy
            use_gate_pack = ffn._use_gate_pack()
            fake_balance_expert = strategy.fake_balance_expert
            ep_size = strategy.cfg.ep_size
            ep_rank = strategy.cfg.ep_rank
        except AttributeError:
            try:
                runtime = ffn._runtime
                if runtime is None:
                    return False
                moe = runtime._moe
                use_gate_pack = (
                    x.ndim == 2
                    and moe._model_type == "deepseek_v41"
                    and moe.eplb_stats is None
                    and moe.fused_moe.supports_gate_pack
                    and not moe.gate.hash
                    and moe.gate.can_prepare_gate_payload(x, None)
                )
                fake_balance_expert = None
                ep_size = ffn.ep_size
                ep_rank = ffn.ep_rank
            except AttributeError:
                return False
        group = self.exchange.group
        # EPLB's replica hash uses the original expert rank and row number.
        eplb = ffn.eplb_layer
        peer_ranks = torch.distributed.get_process_group_ranks(group)
        return (
            use_gate_pack
            and fake_balance_expert is None
            and (
                eplb is None
                or (
                    peer_ranks == list(range(ep_size))
                    and ep_rank == self.original_context.cp_rank
                )
            )
            and can_use_mega_gate(x, ffn.gate)
        )

    def start_early_admission(self, block, hidden, kv_cache, tables):
        """Overlap the CPU agreement with L19 and L20 source production."""
        from rtp_llm.models_py.modules.dsv41.fp8._v41_batched_prefill_select import (
            prepare_owned_references,
        )
        from rtp_llm.models_py.modules.dsv41.fp8._v41_joint_pool import (
            prepare_owned_layout,
        )
        from rtp_llm.models_py.modules.dsv41.fp8.attention import bind_attn_cache

        cp = self.original_context
        attn = block.attn
        references = None
        if (
            torch.is_tensor(hidden)
            and hidden.ndim == 3
            and hidden.shape[0] == cp.chunk_length
            and hidden.is_contiguous()
            and hidden.device == cp.global_positions.device
            and cp.kv_cache_sharded
            and kv_cache is not None
            and tables is not None
            and attn.compress_ratio == 1
            and attn.kv_source_layer_id == attn.layer_id
            and cp.prefix_lengths_host
            and cp.input_lengths_global_host
        ):
            # The L20 HC pre-mix and norm produce one dense row per token.
            # Only metadata is inspected by the routing capability predicate.
            projection_view = hidden.view(-1, hidden.shape[-1])[: cp.chunk_length]
            if self._can_use_original_routing(block.ffn, projection_view):
                widths = tuple(
                    p + n
                    for p, n in zip(
                        cp.prefix_lengths_host,
                        cp.input_lengths_global_host,
                        strict=True,
                    )
                )
                with bind_attn_cache(attn, kv_cache, tables, cp):
                    groups = prepare_owned_layout(attn, widths, hidden.device)
                if groups is not None:
                    references = prepare_owned_references(attn, self, widths, groups)
        ready = torch.tensor(references is not None, device="cpu", dtype=torch.int32)
        work = torch.distributed.all_reduce(
            ready,
            op=torch.distributed.ReduceOp.MIN,
            group=self.admission_group,
            async_op=True,
        )
        self._early_admission = (ready, work, references)

    def prepare_early_indexer(self, attn, ffn, x):
        if self._early_admission is not None:
            ready, work, references = self._early_admission
            self._early_admission = None
            work.wait()
            self.early_indexer_fallback = not bool(ready.item())
            return references if not self.early_indexer_fallback else None

        from rtp_llm.models_py.modules.dsv41.fp8._v41_batched_prefill_select import (
            prepare_retained_references,
        )

        references = (
            prepare_retained_references(attn, self)
            if self._can_use_original_routing(ffn, x)
            else None
        )
        # Host metadata decides the branch. Keep the vote off the NCCL
        # communicator and its queued CP data work.
        ready = torch.tensor(references is not None, device="cpu", dtype=torch.int32)
        torch.distributed.all_reduce(
            ready, op=torch.distributed.ReduceOp.MIN, group=self.admission_group
        )
        self.early_indexer_fallback = not bool(ready.item())
        return references if not self.early_indexer_fallback else None

    @contextmanager
    def original_native_routing(self, ffn):
        """Retain native arithmetic and EPLB with the current DeepGEMM ABI."""
        from rtp_llm.models_py.modules.dsv41.moe.mega_gate import mega_gate

        def route(x):
            gate = ffn.gate
            eplb = ffn.eplb_layer
            weights = x.new_zeros((x.shape[0], gate.topk), dtype=torch.float32)
            indices = x.new_full((x.shape[0], gate.topk), -1, dtype=torch.int64)
            peers = (
                peer for peer, count in enumerate(self.exchange.receive_sizes) if count
            )
            for owner, (compact_rows, source_rows) in zip(
                peers, self.indexer_groups, strict=True
            ):
                full_x = x.new_zeros((self.original_context.chunk_length, x.shape[1]))
                full_x.index_copy_(0, source_rows, x.index_select(0, compact_rows))
                owner_weights, owner_ids = mega_gate(
                    full_x,
                    gate,
                    owner,
                    to_physical_map=(
                        eplb.logical_to_physical if eplb is not None else None
                    ),
                    logical_count=eplb.logical_count if eplb is not None else None,
                )
                weights.index_copy_(
                    0, compact_rows, owner_weights.index_select(0, source_rows)
                )
                indices.index_copy_(
                    0, compact_rows, owner_ids.index_select(0, source_rows)
                )
            return weights, indices

        ffn._ced_native_routing = route
        try:
            yield
        finally:
            del ffn._ced_native_routing

    def _prepare_router_projection(self, ffn):
        """Prepare only eligible Stage1 maps during the pre-L0 admission check."""
        if ffn._should_chunk(self.original_context.chunk_length):
            rows = int(ffn.max_tokens_per_rank)
            if self._router_groups is None or self._router_chunk_rows != rows:
                self._router_groups = self._router_chunk_groups(rows)
                self._router_chunk_rows = rows
        else:
            self._router_groups = None
            self._router_chunk_rows = None
        gate_rows = int(getattr(ffn.gate, "_prefill_gate_chunk_rows", 0))
        outer_rows = self._router_chunk_rows or self.original_context.chunk_length
        self._router_gate_groups = (
            self._router_chunk_groups(outer_rows, gate_rows=gate_rows)
            if gate_rows > 0
            and min(outer_rows, self.original_context.chunk_length) > gate_rows
            else None
        )

    @contextmanager
    def router_projection(self, ffn):
        """Scope original-row router arithmetic to the compact L20 FFN."""
        gate = getattr(ffn, "gate", None)
        projection = self.project_indexer_weights
        if ffn._should_chunk(self.original_context.chunk_length):
            projection = partial(
                self._project_original_rows, groups=self._router_groups
            )
        if self._router_gate_groups is not None:
            projection = self._project_router_weights
        missing = object()
        previous = getattr(gate, "_ced_row_projection", missing)
        gate._ced_row_projection = projection
        try:
            yield
        finally:
            if previous is missing:
                del gate._ced_row_projection
            else:
                gate._ced_row_projection = previous

    @torch.inference_mode()
    def compact_l20(self, block, residual, post, comb, input_ids):
        """Move the current Block state after full L20 source production."""
        shared = block.attn._shared_attention
        _clear_attention_metadata(block.attn)
        residual = self.exchange.compact(residual)
        post = self.exchange.compact(post)
        comb = self.exchange.compact(comb)
        input_ids = self.exchange.compact(input_ids)
        block.attn_hc.pre_mix_out = self.exchange.compact(block.attn_hc.pre_mix_out)
        # L20 gets explicit source weights. Later index-source layers still
        # need the original-owner projection on their compact input.
        shared["ced_indexer_projection"] = self.project_indexer_weights
        for key in _DERIVED_KEYS:
            shared.pop(key, None)
        return residual, post, comb, input_ids

    def l20_query_metadata(self, common, freqs_table):
        """Replace only query fields; L20 keeps exact SWA/global visibility."""
        query_context = replace(
            self.context, swa_replay_start=None, swa_replay_starts_host=None
        )
        rows = query_context.chunk_length
        slices, start = [], 0
        for count in query_context.chunk_lengths_per_req:
            slices.append(slice(start, start + count))
            start += count
        freqs = freqs_table.index_select(0, query_context.global_positions)
        # Compact transport used to zero the padded slots.
        freqs.masked_fill_(~query_context.local_is_real[:, None], 0)
        return common._replace(
            seqlen=rows,
            cp_ctx=query_context,
            freqs_cis=freqs,
            cu_seqlens=self.cu_seqlens,
            input_lengths=self.cu_seqlens[1:] - self.cu_seqlens[:-1],
            position_ids=query_context.global_positions,
            req_id_per_token=query_context.req_id_per_token,
            max_seqlen_q=max(query_context.chunk_lengths_per_req),
            request_row_slices=tuple(slices),
            swa_meta=None,
        )

    @torch.inference_mode()
    def compact(self, v4, hidden, input_ids, shared):
        _clear_attention_metadata(v4.layers[20].attn)
        pre_mix = v4.layers[20].ffn_hc.pre_mix_out
        topk = shared["topk"][20]
        candidates = shared["candidates"]
        compact_hidden = self.exchange.compact(hidden)
        compact_ids = self.exchange.compact(input_ids)
        v4.layers[20].ffn_hc.pre_mix_out = self.exchange.compact(pre_mix)
        shared["topk"] = {20: self.exchange.compact(topk)}
        shared["candidates"] = (
            self.exchange.compact(candidates) if candidates is not None else None
        )
        shared["ced_indexer_projection"] = self.project_indexer_weights
        for key in _DERIVED_KEYS:
            shared.pop(key, None)
        return compact_hidden, compact_ids

    def _router_chunk_groups(self, rows_per_chunk, *, gate_rows=0):
        device = self.context.global_positions.device
        chunk_length = self.original_context.chunk_length
        arrays, spans = [], []
        for compact_rows, original_rows in self.exchange.projection_groups_host:
            count = min(len(compact_rows), len(original_rows))
            if not count:
                continue
            dst = np.asarray(compact_rows[:count], dtype=np.int64)
            src = np.asarray(original_rows[:count], dtype=np.int64)
            outer_start = src // rows_per_chunk * rows_per_chunk
            stop = np.minimum(outer_start + rows_per_chunk, chunk_length)
            start = outer_start
            if gate_rows > 0:
                start = start + (src - outer_start) // gate_rows * gate_rows
                stop = np.minimum(stop, start + gate_rows)
            key = start * np.int64(chunk_length + 1) + stop
            unique_keys, first_seen, inverse = np.unique(
                key, return_index=True, return_inverse=True
            )
            # Preserve first-appearance chunk order and pair order within each
            # owner; equal chunk keys from different owners must stay separate.
            for unique_slot in np.argsort(first_seen, kind="stable"):
                members = np.flatnonzero(inverse == unique_slot)
                unique_key = int(unique_keys[unique_slot])
                start_c = unique_key // (chunk_length + 1)
                stop_c = unique_key % (chunk_length + 1)
                arrays.append(dst[members])
                arrays.append(src[members] - start_c)
                spans.append(stop_c - start_c)
        if not arrays:
            return ()
        views, host = _upload_layout_arrays(arrays, device)
        # MoE and gate maps can both upload; retain each pinned slab for the plan.
        self._router_groups_host.append(host)
        return tuple(
            (views[index], views[index + 1], span)
            for index, span in zip(range(0, len(views), 2), spans)
        )

    def _project_router_weights(self, x, weight):
        # CED's gate callback precedes Gate's own chunk policy. Reproduce that
        # policy in the original owner layout, including each outer MoE tail.
        if (
            not torch.is_grad_enabled()
            and x.ndim == weight.ndim == 2
            and x.dtype == weight.dtype == torch.bfloat16
            and x.is_cuda
            and weight.is_cuda
        ):
            groups = self._router_gate_groups
        else:
            groups = self._router_groups
        if groups is None:
            return self.project_indexer_weights(x, weight)
        return self._project_original_rows(x, weight, groups)

    def project_indexer_weights(self, x, weight):
        return self._project_original_rows(
            x,
            weight,
            (
                (dst, src, self.original_context.chunk_length)
                for dst, src in self.indexer_groups
            ),
        )

    def _project_original_rows(self, x, weight, groups):
        # Original CP owners can share the same local row index. Group them
        # separately: scattering all compact rows into one M-sized matrix loses
        # values at those collisions and changes sparse attention selection.
        output = x.new_zeros((x.shape[0], weight.shape[0]))
        for compact_rows, original_rows, rows in groups:
            full_x = x.new_zeros((rows, x.shape[1]))
            full_x.index_copy_(0, original_rows, x.index_select(0, compact_rows))
            projected = F.linear(full_x, weight).index_select(0, original_rows)
            output.index_copy_(0, compact_rows, projected)
            del full_x
        return output

    @torch.inference_mode()
    def restore_rows(self, tensor):
        return self.exchange.restore(tensor)

    @torch.inference_mode()
    def restore_aux(self, v4):
        if not self._capture_ids:
            return
        buffer = v4._mtp_hidden_buffer
        self.exchange.restore(
            buffer[: self.context.chunk_length],
            out=buffer[: self.original_context.chunk_length],
        )
        v4._note_aux_hidden_rows(
            self.original_context.chunk_length, is_cuda_graph=False
        )
