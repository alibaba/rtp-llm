"""Fixed-capacity MTP draft metadata and validation before graph replay."""

from collections import deque
from collections.abc import Mapping
import threading

import torch

_MAX_INFLIGHT_DRAFT_VERDICTS = 8
_INVALID_REPLAY_ERROR = (
    "QSA draft graph has invalid raw-state pages, cu_seqlens or positions disagree with logical cache positions"
)

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import INDEXER_STATE_TAG

from .state_cache_inputs import prepare_state_cache_inputs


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


class DraftPrefillGraphReplay(Mapping):
    """Validate all tagged pools before the graph runner launches any writes.

    This intentionally is not a dict: the existing graph runner calls the
    model-wide callback with all cache groups, rather than each FMHA separately.
    """

    def __init__(
        self, impls, bounds, position_factor, token_capacity, state_cache=None
    ):
        self.impls = impls
        self.bounds = bounds
        self.position_factor = position_factor
        self.token_capacity = token_capacity
        self.state_cache = state_cache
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
        groups = prepare_state_cache_inputs(groups, self.state_cache)
        anchor = groups[next(iter(self.impls))]
        lengths = anchor.input_lengths
        prefixes = anchor.prefix_lengths
        if any(value.device.type != "cpu" for value in (lengths, prefixes)):
            raise RuntimeError("QSA draft graph replay requires host length mirrors")
        lengths = lengths.tolist()
        prefixes = prefixes.tolist()
        if not lengths or len(prefixes) != len(lengths):
            raise RuntimeError("QSA draft graph replay has invalid length geometry")
        expected = [0]
        lanes = draft_graph_lanes(anchor, self.token_capacity)
        padding_started = False
        positions = []
        for length, prefix in zip(lengths, prefixes):
            if length == 0:
                padding_started = True
            elif padding_started or not 1 <= length <= lanes or prefix <= 0:
                raise RuntimeError(
                    "QSA draft graph requires positive live prefixes and lengths within request capacity followed by padding"
                )
            expected.append(expected[-1] + length)
            positions.extend(range(prefix, prefix + length))
        # Derive the host partition from the same current length mirror; a
        # device-only CU tensor must not add a public GraphRunner D2H copy.
        if expected[-1] > self.token_capacity:
            raise RuntimeError(
                "QSA draft graph cu_seqlens do not partition the live token capacity"
            )
        state_geometry = None
        for tag, pool_size, page_size, compressed in self.bounds:
            inputs = groups[tag]
            if not torch.equal(
                inputs.input_lengths, anchor.input_lengths
            ) or not torch.equal(inputs.prefix_lengths, anchor.prefix_lengths):
                raise RuntimeError("QSA draft graph cache groups disagree on lengths")
            if tag == INDEXER_STATE_TAG:
                # The model's state view derives physical pages from the
                # refreshed kernel table; do not use a stale host mirror.
                state_geometry = (inputs.kv_cache_block_id_device, pool_size, page_size)
                continue
            table = inputs.kv_cache_kernel_block_id
            if (
                table.device.type != "cpu"
                or table.dtype != torch.int32
                or table.ndim != 2
                or table.shape[0] != len(lengths)
            ):
                raise RuntimeError(
                    "QSA draft graph replay requires host int32 block tables"
                )
            values = table.numpy()
            for row, (length, prefix) in enumerate(zip(lengths, prefixes)):
                if not length:
                    continue
                if compressed:
                    first = 0
                    end = ((prefix + length) // 4 + page_size - 1) // page_size
                else:
                    first = 0
                    end = (prefix + length + page_size - 1) // page_size
                if end > table.shape[1]:
                    raise RuntimeError(
                        "QSA draft graph block table does not cover the visible tail"
                    )
                if any(
                    not 0 < int(block) < pool_size for block in values[row, first:end]
                ):
                    raise RuntimeError(
                        "QSA draft graph live row resolves to an unallocated or out-of-range physical block"
                    )
        # The draft uses logical Base-RoPE coordinates. The target transports
        # MRoPE coordinates, which differ after an image or timestamped frame;
        # normalize this graph-owned buffer just as eager draft prefill does.
        transported = anchor.combo_position_ids
        if (
            transported is None
            or transported.numel() != self.token_capacity * self.position_factor
        ):
            raise RuntimeError("QSA draft graph transported position capacity changed")
        expected_positions = torch.tensor(
            positions,
            dtype=transported.dtype,
            device="cpu",
            pin_memory=transported.is_cuda,
        ).to(device=transported.device, non_blocking=True)
        canonical = torch.zeros_like(transported).reshape(
            self.token_capacity, self.position_factor
        )
        canonical[: len(positions)] = expected_positions[:, None]
        copied = set()
        for value in groups.values():
            target = value.combo_position_ids
            if target.data_ptr() not in copied:
                target.copy_(canonical.reshape_as(target))
                copied.add(target.data_ptr())
        if state_geometry is None:
            raise RuntimeError("QSA draft graph requires a raw-state cache group")
        table, pool_size, page_size = state_geometry
        length_device = anchor.input_lengths_device
        prefix_device = anchor.prefix_lengths_device
        invalid_replay = None
        if length_device.is_cuda:
            from rtp_llm.models_py.kernels.cuda.qsa.draft_metadata_triton import (
                replay_invalid,
            )

            invalid_replay = replay_invalid(
                length_device,
                prefix_device,
                table,
                transported,
                expected_positions,
                pool_size=pool_size,
                page_size=page_size,
                token_capacity=self.token_capacity,
                position_factor=self.position_factor,
            )
        if invalid_replay is None:
            first = (prefix_device - prefix_device.remainder(4)) // page_size
            last = (prefix_device + length_device - 1) // page_size
            active = length_device > 0
            invalid = active & ((first < 0) | (last >= table.shape[1]))
            columns = (
                torch.stack((first, last), dim=1).clamp(0, table.shape[1] - 1).long()
            )
            physical = table.gather(1, columns)
            invalid_state = (
                invalid.any()
                | (
                    active.unsqueeze(1) & ((physical <= 0) | (physical >= pool_size))
                ).any()
            )
            actual = transported.reshape(self.token_capacity, self.position_factor)[
                : len(positions)
            ]
            invalid_positions = (actual != expected_positions.unsqueeze(1)).any()
            invalid_replay = invalid_state | invalid_positions
        cu = getattr(anchor, "cu_seqlens_device", None)
        if (
            not isinstance(cu, torch.Tensor)
            or cu.dtype != torch.int32
            or tuple(cu.shape) != (len(expected),)
        ):
            raise RuntimeError(
                "QSA draft graph requires int32 device cu_seqlens matching the request capacity"
            )
        expected_cu = torch.tensor(
            expected, device="cpu", dtype=cu.dtype, pin_memory=cu.is_cuda
        )
        expected_cu = expected_cu.to(device=cu.device, non_blocking=True)
        invalid_replay = invalid_replay | torch.any(cu != expected_cu)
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
            self._enqueue_verdict(device, pinned, event)
        elif bool(invalid_replay.item()):
            raise RuntimeError(_INVALID_REPLAY_ERROR)
        for tag, impl in self.impls.items():
            impl.prepare_cuda_graph(groups[tag])
