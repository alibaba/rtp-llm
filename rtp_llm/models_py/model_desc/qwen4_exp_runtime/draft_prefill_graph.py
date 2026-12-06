"""Fixed-capacity MTP draft metadata and validation before graph replay."""

from collections.abc import Mapping

import numpy as np
import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import INDEXER_STATE_TAG

from .qsa_cache_views import qsa_strict_validation_enabled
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
        self._host_pos_cache = {}
        self._dev_pos_cache = {}
        self._host_cu_cache = {}
        self._host_canonical_cache = {}

    def __getitem__(self, key):
        return self.impls[key]

    def __iter__(self):
        return iter(self.impls)

    def __len__(self):
        return len(self.impls)

    def supports_device_cuda_graph_inputs(self) -> bool:
        """Allow zero-D2H graph-captured preparation unless strict host validation is requested."""
        if (
            qsa_strict_validation_enabled()
            or not self.impls
            or self.position_factor <= 0
            or self.token_capacity <= 0
        ):
            return False
        for impl in self.impls.values():
            try:
                supports = impl.supports_device_cuda_graph_inputs
            except AttributeError:
                return False
            if not supports():
                return False
        return True

    def prepare_cuda_graph(self, groups):
        groups = prepare_state_cache_inputs(groups, self.state_cache)
        anchor = groups[next(iter(self.impls))]
        lengths = anchor.input_lengths
        prefixes = anchor.prefix_lengths
        # Under device_attention_preparation the graph runner captures this hook
        # with device-resident views. Normalize combo_position_ids in place on
        # device and refresh device RoPE page offsets without host mirrors or
        # capture-illegal CPU/.item() checks.
        cu_is_cuda = False
        if (
            lengths.is_cuda
            and prefixes.is_cuda
            and not qsa_strict_validation_enabled()
        ):
            try:
                cu = anchor.cu_seqlens
            except AttributeError:
                cu = None
            if cu is not None:
                try:
                    cu_is_cuda = bool(cu.is_cuda)
                except AttributeError:
                    cu_is_cuda = False
        if cu_is_cuda:
            # The draft uses logical Base-RoPE coordinates while the target
            # transports MRoPE coordinates. Normalize the graph-owned position
            # buffers in place on device before delegating to each cache group.
            transported = anchor.combo_position_ids
            expected_numel = self.token_capacity * self.position_factor
            if (
                not torch.is_tensor(transported)
                or transported.numel() != expected_numel
            ):
                raise RuntimeError(
                    "QSA draft graph transported position capacity changed"
                )
            _, _, _, positions, _ = draft_graph_rows(anchor, self.token_capacity)
            if (
                not torch.is_tensor(positions)
                or positions.numel() != self.token_capacity
            ):
                raise RuntimeError(
                    "QSA draft graph device positions capacity changed"
                )
            canonical = (
                positions.to(device=transported.device, dtype=transported.dtype)
                .unsqueeze(1)
                .expand(self.token_capacity, self.position_factor)
                .reshape(-1)
            )
            copied = set()
            for value in groups.values():
                target = value.combo_position_ids
                if not torch.is_tensor(target) or target.numel() != expected_numel:
                    raise RuntimeError(
                        "QSA draft graph transported position capacity changed"
                    )
                ptr = target.data_ptr()
                if ptr not in copied:
                    target.copy_(canonical.reshape_as(target))
                    copied.add(ptr)
            for tag, impl in self.impls.items():
                impl.prepare_cuda_graph(groups[tag])
            return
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
        anchor_in_np = anchor.input_lengths.numpy()
        anchor_pr_np = anchor.prefix_lengths.numpy()
        state_geometry = None
        for tag, pool_size, page_size, compressed in self.bounds:
            inputs = groups[tag]
            if (
                inputs.input_lengths is not anchor.input_lengths
                and not np.array_equal(inputs.input_lengths.numpy(), anchor_in_np)
            ) or (
                inputs.prefix_lengths is not anchor.prefix_lengths
                and not np.array_equal(inputs.prefix_lengths.numpy(), anchor_pr_np)
            ):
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
                    end = ((prefix + length) // 4 + page_size - 1) // page_size
                else:
                    end = (prefix + length + page_size - 1) // page_size
                if end > table.shape[1]:
                    raise RuntimeError(
                        "QSA draft graph block table does not cover the visible tail"
                    )
                sub = values[row, :end]
                if sub.size and (int(sub.min()) <= 0 or int(sub.max()) >= pool_size):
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
        n_pos = len(positions)
        pos_key = (n_pos, transported.dtype, transported.is_cuda)
        if pos_key not in self._host_pos_cache:
            self._host_pos_cache[pos_key] = torch.empty(
                n_pos,
                dtype=transported.dtype,
                device="cpu",
                pin_memory=transported.is_cuda,
            )
        pos_host = self._host_pos_cache[pos_key]
        if n_pos:
            pos_np = np.asarray(positions, dtype=pos_host.numpy().dtype)
            pos_host.numpy()[:] = pos_np
        else:
            pos_np = None

        can_key = (
            self.token_capacity,
            self.position_factor,
            transported.dtype,
            transported.is_cuda,
        )
        if can_key not in self._host_canonical_cache:
            self._host_canonical_cache[can_key] = torch.empty(
                (self.token_capacity, self.position_factor),
                dtype=transported.dtype,
                device="cpu",
                pin_memory=transported.is_cuda,
            )
        canonical_host = self._host_canonical_cache[can_key]
        can_np = canonical_host.numpy()
        if n_pos < self.token_capacity:
            can_np[n_pos:].fill(0)
        if n_pos:
            can_np[:n_pos] = pos_np[:, None]

        if transported.is_cuda:
            dev_pos_key = (n_pos, transported.dtype, transported.device)
            if dev_pos_key not in self._dev_pos_cache:
                self._dev_pos_cache[dev_pos_key] = torch.empty(
                    n_pos, dtype=transported.dtype, device=transported.device
                )
            expected_positions = self._dev_pos_cache[dev_pos_key]
            if n_pos:
                expected_positions.copy_(pos_host, non_blocking=True)
        else:
            expected_positions = pos_host

        copied = set()
        first_target = None
        for value in groups.values():
            target = value.combo_position_ids
            ptr = target.data_ptr()
            if ptr not in copied:
                if first_target is None:
                    target.copy_(
                        canonical_host.reshape_as(target),
                        non_blocking=transported.is_cuda,
                    )
                    first_target = target
                else:
                    target.copy_(first_target.reshape_as(target))
                copied.add(ptr)
        if state_geometry is None:
            raise RuntimeError("QSA draft graph requires a raw-state cache group")
        table, pool_size, page_size = state_geometry
        cu = getattr(anchor, "cu_seqlens_device", None)
        if (
            not isinstance(cu, torch.Tensor)
            or cu.dtype != torch.int32
            or tuple(cu.shape) != (len(expected),)
        ):
            raise RuntimeError(
                "QSA draft graph requires int32 device cu_seqlens matching the request capacity"
            )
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
                cu=cu,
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
            cu_key = (len(expected), cu.dtype, cu.is_cuda)
            if cu_key not in self._host_cu_cache:
                self._host_cu_cache[cu_key] = torch.empty(
                    len(expected), dtype=cu.dtype, device="cpu", pin_memory=cu.is_cuda
                )
            cu_host = self._host_cu_cache[cu_key]
            cu_host.numpy()[:] = np.asarray(expected, dtype=cu_host.numpy().dtype)
            expected_cu = (
                cu_host.to(device=cu.device, non_blocking=True) if cu.is_cuda else cu_host
            )
            invalid_replay = invalid_state | invalid_positions | torch.any(cu != expected_cu)
        if bool(invalid_replay.item()):
            raise RuntimeError(
                "QSA draft graph has invalid raw-state pages, cu_seqlens or positions disagree with logical cache positions"
            )
        for tag, impl in self.impls.items():
            impl.prepare_cuda_graph(groups[tag])
