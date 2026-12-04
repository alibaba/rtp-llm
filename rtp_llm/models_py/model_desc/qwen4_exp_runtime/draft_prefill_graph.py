"""Fixed-capacity MTP draft metadata and validation before graph replay."""

import threading
from collections import deque
from collections.abc import Mapping

import torch

_MAX_INFLIGHT_DRAFT_VERDICTS = 8
_INVALID_REPLAY_ERROR = "QSA draft graph has invalid raw-state pages, cu_seqlens or positions disagree with logical cache positions"

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import INDEXER_STATE_TAG

from .state_cache_inputs import prepare_state_cache_inputs


def _validated_common_pages(
    table, live_rows, token_end, pool_size, page_size, compressed
):
    entries = token_end // 4 if compressed else token_end
    columns = (entries + page_size - 1) // page_size
    if 0 < columns <= table.shape[1]:
        shared = table[:live_rows, :columns]
        if int(shared.min()) > 0 and int(shared.max()) < pool_size:
            return columns
    # Let the row scan report the first coverage or page error in request order.
    return 0


def draft_graph_lanes(inputs, token_capacity):
    batch = inputs.input_lengths_device.numel()
    if not batch or token_capacity % batch or not 1 <= token_capacity // batch <= 4:
        raise RuntimeError(
            "QSA draft graph requires one-to-four-token request capacity"
        )
    return token_capacity // batch


def draft_graph_rows(inputs, token_capacity):
    """Map packed live tokens to fixed request lanes using device metadata."""
    lengths = inputs.input_lengths_device
    prefixes = inputs.prefix_lengths_device
    cu = inputs.cu_seqlens_device
    batch = lengths.numel()
    lanes = draft_graph_lanes(inputs, token_capacity)
    if lengths.is_cuda:
        from rtp_llm.models_py.kernels.cuda.qsa.draft_metadata_triton import draft_rows

        fused = draft_rows(lengths, prefixes, cu, token_capacity)
        if fused is not None:
            return fused
    offsets = torch.arange(lanes, device=cu.device, dtype=torch.int64)
    active = offsets.unsqueeze(0) < lengths.unsqueeze(1)
    sources = cu[:-1].long().unsqueeze(1) + offsets.unsqueeze(0)
    sources = torch.where(active, sources, 0).reshape(-1)
    rows = torch.arange(token_capacity, device=cu.device, dtype=torch.int64)
    request = (rows.unsqueeze(1) >= cu[1:].unsqueeze(0)).sum(1).clamp(max=batch - 1)
    local = rows - cu.long().index_select(0, request)
    packed_valid = rows < cu[-1]
    inverse = torch.where(packed_valid, request * lanes + local, 0)
    positions = prefixes.long().index_select(0, request) + local
    positions = torch.where(packed_valid, positions, 0)
    visible = prefixes.unsqueeze(1) + offsets.unsqueeze(0) + 1
    visible = torch.where(active, visible, 0).to(torch.int32)
    return sources, inverse, packed_valid, positions, visible


def _prepare_replay_metadata_torch(
    lengths,
    prefixes,
    cu,
    table,
    transported,
    reference,
    *,
    pool_size,
    page_size,
    token_capacity,
    position_factor,
    padding_offset=None,
):
    """Prepare unsupported layouts from this replay's validated host mirrors."""
    host_lengths, host_prefixes = reference.unbind()
    expected_cu = torch.nn.functional.pad(host_lengths.cumsum(0), (1, 0))
    active = host_lengths > 0
    invalid = (
        (lengths != host_lengths).any()
        | (active & (prefixes != host_prefixes)).any()
        | (cu != expected_cu).any()
    )

    # A draft can need three preceding raw keys and up to four current keys.
    # A small or non-power-of-two page can put interior columns in that window.
    lanes = token_capacity // lengths.numel()
    first = (host_prefixes - host_prefixes.remainder(4)) // page_size
    last = (host_prefixes + (host_lengths - 1)) // page_size
    max_page_delta = (lanes + 2 + page_size - 1) // page_size
    columns = first[:, None] + torch.arange(max_page_delta + 1, device=cu.device)
    required = active[:, None] & (columns <= last[:, None])
    physical = table.gather(1, columns.clamp(0, table.shape[1] - 1))
    invalid |= (
        required
        & (
            (columns < 0)
            | (columns >= table.shape[1])
            | (physical <= 0)
            | (physical >= pool_size)
        )
    ).any()

    rows = torch.arange(token_capacity, device=cu.device)
    owners = torch.searchsorted(expected_cu[1:], rows, right=True).clamp_max(
        lengths.numel() - 1
    )
    positions = host_prefixes[owners] + (rows - expected_cu[owners])
    live = rows < expected_cu[-1]
    overflow = live & (
        (positions < 0) | (positions > torch.iinfo(transported.dtype).max)
    )
    positions = torch.where(live & ~overflow, positions, 0)
    transported.copy_(
        positions[:, None].expand(-1, position_factor).reshape_as(transported)
    )
    if padding_offset is not None:
        padding_offset.copy_(torch.where(live, owners * lanes - expected_cu[owners], 0))
    return invalid | overflow.any()


class _ReplayWorkspace:
    """One callback/stream's scratch, retained only after successful prepares."""

    def __init__(self, key):
        self.key = key
        self.ready_event = None
        self.reference_host = None
        self.reference = None
        self.invalid = None
        self.state_inputs = {}
        self.length_mirrors = None
        self.host_tables = {}

    def request_lengths(self, anchor):
        lengths = anchor.input_lengths
        prefixes = anchor.prefix_lengths
        mirrors = (
            lengths,
            prefixes,
            anchor.input_lengths_device,
            anchor.prefix_lengths_device,
        )
        if self.length_mirrors is None or any(
            current is not previous
            for current, previous in zip(mirrors, self.length_mirrors)
        ):
            if lengths.device.type != "cpu" or prefixes.device.type != "cpu":
                raise RuntimeError(
                    "QSA draft graph replay requires host length mirrors"
                )
            batch = lengths.numel()
            if not batch or any(value.shape != (batch,) for value in mirrors):
                raise RuntimeError("QSA draft graph replay has invalid length geometry")
            self.length_mirrors = mirrors
        return lengths.tolist(), prefixes.tolist()

    def host_table(self, tag, table, batch):
        layout = (table.data_ptr(), table.shape, table.stride(), batch)
        binding = self.host_tables.get(tag)
        if binding is None or binding[0] is not table or binding[1] != layout:
            if (
                table.device.type != "cpu"
                or table.dtype != torch.int32
                or table.ndim != 2
                or table.shape[0] != batch
            ):
                raise RuntimeError(
                    "QSA draft graph replay requires host int32 block tables"
                )
            binding = (table, layout, table.numpy())
            self.host_tables[tag] = binding
        return binding[2]

    def prepare_positions(
        self,
        anchor,
        lengths,
        prefixes,
        cu,
        transported,
        state_geometry,
        capacity,
        factor,
    ):
        device = transported.device
        if self.reference_host is None:
            self.reference_host = torch.empty(
                (2, len(lengths)),
                dtype=torch.int64,
                device="cpu",
                pin_memory=transported.is_cuda,
            )
            self.reference = (
                torch.empty_like(self.reference_host, device=device)
                if transported.is_cuda
                else self.reference_host
            )
        host = self.reference_host.numpy()
        host[0] = lengths
        host[1] = prefixes

        table, pool_size, page_size = state_geometry
        tensors = (
            anchor.input_lengths_device,
            anchor.prefix_lengths_device,
            cu,
            table,
            transported,
        )
        layout = dict(
            pool_size=pool_size,
            page_size=page_size,
            token_capacity=capacity,
            position_factor=factor,
        )
        padding_offset = getattr(anchor, "padding_offset", None)
        if isinstance(padding_offset, torch.Tensor) and padding_offset.is_cuda:
            if (
                padding_offset.shape != (capacity,)
                or padding_offset.dtype != torch.int32
                or padding_offset.device != device
                or not padding_offset.is_contiguous()
            ):
                raise RuntimeError("QSA draft graph has invalid RoPE padding geometry")
            layout["padding_offset"] = padding_offset
        if transported.is_cuda:
            from rtp_llm.models_py.kernels.cuda.qsa.draft_metadata_triton import (
                prepare_replay_metadata,
            )

            self.reference.copy_(self.reference_host, non_blocking=True)
            verdict = prepare_replay_metadata(
                *tensors, self.reference, self.invalid, **layout
            )
            if verdict is not None:
                self.invalid = verdict
                return verdict
        return _prepare_replay_metadata_torch(*tensors, self.reference, **layout)


class DraftPrefillGraphReplay(Mapping):
    """Validate all tagged pools before the graph runner launches any writes.

    This intentionally is not a dict: the existing graph runner calls the
    model-wide callback with all cache groups, rather than each FMHA separately.
    The graph runner owns the fixed int32 position and CU buffers. Each replay
    refreshes their contents and shares request lengths and prefixes across
    tags. The caller supplies positive raw-state page sizes and a nonempty
    physical state table. The caller also serializes prepares for each
    captured bucket before reusing its graph buffers and workspace.
    """

    def __init__(
        self,
        impls,
        bounds,
        position_factor,
        token_capacity,
        state_cache=None,
        *,
        capture_groups,
    ):
        self.impls = impls
        self.bounds = []
        state_bound = None
        for tag, pool_size, page_size, compressed in bounds:
            if tag == INDEXER_STATE_TAG:
                state_bound = (pool_size, page_size)
            else:
                self.bounds.append((tag, pool_size, page_size, compressed))
        if state_bound is None or INDEXER_STATE_TAG not in capture_groups:
            raise RuntimeError(
                "QSA draft graph capture requires a raw-state cache group"
            )
        self.state_bound = state_bound
        self.position_factor = position_factor
        self.token_capacity = token_capacity
        self.state_cache = state_cache
        self._workspace = None
        self._verdict_lock = threading.Lock()
        self._verdict_free = {}
        self._verdict_inflight = {}

    def __getitem__(self, key):
        return self.impls[key]

    def __iter__(self):
        return iter(self.impls)

    def __len__(self):
        return len(self.impls)

    def _acquire_verdict_channel(self, device):
        with self._verdict_lock:
            free = self._verdict_free.get(device)
            if free:
                return free.pop()
        return (
            torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True),
            torch.cuda.Event(),
        )

    def _release_verdict_channel(self, device, pinned, event) -> None:
        with self._verdict_lock:
            free = self._verdict_free.setdefault(device, [])
            if len(free) < _MAX_INFLIGHT_DRAFT_VERDICTS + 2:
                free.append((pinned, event))

    def _check_and_release_verdict(self, device, pinned, event) -> None:
        try:
            if int(pinned[0].item()):
                raise RuntimeError(_INVALID_REPLAY_ERROR)
        finally:
            self._release_verdict_channel(device, pinned, event)

    def _poll_completed_verdicts(self, device) -> None:
        completed = []
        with self._verdict_lock:
            queue = self._verdict_inflight.get(device)
            while queue and queue[0][1].query():
                completed.append(queue.popleft())
        first_error = None
        for pinned, event in completed:
            try:
                self._check_and_release_verdict(device, pinned, event)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _enqueue_verdict(self, device, pinned, event) -> None:
        overflow = None
        with self._verdict_lock:
            queue = self._verdict_inflight.setdefault(device, deque())
            queue.append((pinned, event))
            if len(queue) > _MAX_INFLIGHT_DRAFT_VERDICTS:
                overflow = queue.popleft()
        if overflow is not None:
            ov_pinned, ov_event = overflow
            ov_event.synchronize()
            self._check_and_release_verdict(device, ov_pinned, ov_event)

    def drain_pending_verdicts(self, device=None) -> None:
        pending = []
        with self._verdict_lock:
            if device is None:
                for dev, queue in self._verdict_inflight.items():
                    while queue:
                        pinned, event = queue.popleft()
                        pending.append((dev, pinned, event))
            else:
                queue = self._verdict_inflight.get(device)
                if queue:
                    while queue:
                        pinned, event = queue.popleft()
                        pending.append((device, pinned, event))
        first_error = None
        for dev, pinned, event in pending:
            event.synchronize()
            try:
                self._check_and_release_verdict(dev, pinned, event)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def prepare_cuda_graph(self, groups):
        anchor = groups[next(iter(self.impls))]
        transported = anchor.combo_position_ids
        cu = anchor.cu_seqlens_device
        try:
            stream_handle = (
                torch.cuda.current_stream(transported.device).cuda_stream
                if transported.is_cuda
                else None
            )
            key = (
                transported.dtype,
                transported.device,
                tuple(cu.shape),
                stream_handle,
            )
            if (
                self._workspace is None
                or self._workspace.key != key
                or (
                    self._workspace.ready_event is not None
                    and not self._workspace.ready_event.query()
                )
            ):
                self._workspace = _ReplayWorkspace(key)
            # Reuse pinned staging only after its previous H2D copy completes.
            return self._prepare_cuda_graph(groups, transported, cu, self._workspace)
        except BaseException:
            # A failed prepare may leave H2D copies pending. Drop the cache
            # reference; PyTorch's allocators retain in-flight storage safely.
            self._workspace = None
            raise

    def _prepare_cuda_graph(self, groups, transported, cu, workspace):
        groups = prepare_state_cache_inputs(
            groups, self.state_cache, workspace=workspace.state_inputs
        )
        anchor = groups[next(iter(self.impls))]
        lengths, prefixes = workspace.request_lengths(anchor)
        lanes = draft_graph_lanes(anchor, self.token_capacity)
        live_rows = 0
        for row, (length, prefix) in enumerate(zip(lengths, prefixes)):
            if length == 0:
                continue
            if row != live_rows or not 1 <= length <= lanes or prefix <= 0:
                raise RuntimeError(
                    "QSA draft graph requires positive live prefixes and lengths within request capacity followed by padding"
                )
            live_rows += 1
        # Amortize the NumPy reductions across enough live requests.
        common_end = (
            min(prefixes[row] + lengths[row] for row in range(live_rows))
            if live_rows >= 8
            else 0
        )
        for tag, pool_size, page_size, compressed in self.bounds:
            values = workspace.host_table(
                tag, groups[tag].kv_cache_kernel_block_id, len(lengths)
            )
            start = (
                _validated_common_pages(
                    values, live_rows, common_end, pool_size, page_size, compressed
                )
                if common_end
                else 0
            )
            for row in range(live_rows):
                end = prefixes[row] + lengths[row]
                if compressed:
                    end //= 4
                end = (end + page_size - 1) // page_size
                if end > values.shape[1]:
                    raise RuntimeError(
                        "QSA draft graph block table does not cover the visible tail"
                    )
                if end == start:
                    continue
                visible = values[row, start:end]
                if end - start <= 64:
                    pages = visible.tolist()
                    invalid = min(pages) <= 0 or max(pages) >= pool_size
                else:
                    invalid = int(visible.min()) <= 0 or int(visible.max()) >= pool_size
                if invalid:
                    raise RuntimeError(
                        "QSA draft graph live row resolves to an unallocated or out-of-range physical block"
                    )
        # Resolve the physical pages from this replay's refreshed kernel table.
        state_table = groups[INDEXER_STATE_TAG].kv_cache_block_id_device
        # Draft Base-RoPE uses logical coordinates even for transported media rows.
        invalid_replay = workspace.prepare_positions(
            anchor,
            lengths,
            prefixes,
            cu,
            transported,
            (state_table, *self.state_bound),
            self.token_capacity,
            self.position_factor,
        )
        if invalid_replay.is_cuda:
            device = invalid_replay.device
            self._poll_completed_verdicts(device)
            pinned, event = self._acquire_verdict_channel(device)
            src = (
                invalid_replay.reshape(1)
                if invalid_replay.dtype == torch.int32
                else invalid_replay.to(torch.int32).reshape(1)
            )
            pinned.copy_(src, non_blocking=True)
            event.record(torch.cuda.current_stream(device))
            workspace.ready_event = event
            self._enqueue_verdict(device, pinned, event)
        elif bool(invalid_replay.item()):
            raise RuntimeError(_INVALID_REPLAY_ERROR)
        copied = {transported.data_ptr()}
        for value in groups.values():
            target = value.combo_position_ids
            if target.data_ptr() not in copied:
                target.copy_(transported.reshape_as(target))
                copied.add(target.data_ptr())
        for tag, impl in self.impls.items():
            impl.prepare_cuda_graph(groups[tag])
