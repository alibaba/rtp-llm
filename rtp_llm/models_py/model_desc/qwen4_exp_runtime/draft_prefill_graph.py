"""Fixed-capacity MTP draft metadata and validation before graph replay."""

from collections.abc import Mapping

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_cache_tags import INDEXER_STATE_TAG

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

    def __getitem__(self, key):
        return self.impls[key]

    def __iter__(self):
        return iter(self.impls)

    def __len__(self):
        return len(self.impls)

    def _host_prefix_invalid(self, inputs, pool_size, page_size, host_pages):
        """Geometry faults fail the entry; a stale lease fails only its row.

        Returns the batch-wide geometry verdict. Rows whose sealed pages have a
        missing or stale directory record are recorded in ``qsa_host_row_errors``
        so their siblings still replay.
        """
        records = host_pages.view(torch.int64).reshape(host_pages.shape[0], -1, 4)
        table = inputs.kv_cache_kernel_block_id_device
        generations = inputs.qsa_host_row_generations
        row_errors = inputs.qsa_host_row_errors
        lengths = inputs.input_lengths_device
        prefixes = inputs.prefix_lengths_device
        if table.shape[1] != records.shape[1]:
            raise RuntimeError(
                "QSA draft graph Host directory does not cover the kernel block table"
            )
        if row_errors.shape != lengths.shape or row_errors.dtype != torch.int32:
            raise RuntimeError(
                "QSA draft graph row-error buffer does not match the replay batch"
            )
        verdict = None
        if lengths.is_cuda:
            from rtp_llm.models_py.kernels.cuda.qsa.draft_metadata_triton import (
                host_prefix_invalid,
            )

            verdict = host_prefix_invalid(
                lengths,
                prefixes,
                table,
                records,
                generations,
                row_errors,
                pool_size=pool_size,
                page_size=page_size,
            )
        if verdict is None:
            columns = torch.arange(records.shape[1], device=table.device)
            end = (prefixes + lengths + page_size - 1) // page_size
            visible = (lengths > 0).unsqueeze(1) & (columns.unsqueeze(0) < end.unsqueeze(1))
            # Only whole pages strictly before the write start are sealable:
            # the page holding `prefix` still takes this step's writes.
            sealable = visible & (columns.unsqueeze(0) < (prefixes // page_size).unsqueeze(1))
            cleared = visible & (table <= 0)
            resident = visible & (table > 0) & (table < pool_size)
            present = (
                (records[..., 0] != 0) | (records[..., 1] != 0) | (records[..., 3] != 0)
            )
            current = (
                (records[..., 0] != 0)
                & (records[..., 1] > 0)
                & (records[..., 2] > 0)
                & (records[..., 3] == generations.unsqueeze(1))
            )
            width = records.shape[1]
            first_resident = torch.where(resident, columns, width).amin(dim=1)
            last_sealed = torch.where(cleared & sealable, columns, -1).amax(dim=1)
            verdict = (
                (cleared & ~sealable).any(dim=1)
                | (visible & ~cleared & ~resident).any(dim=1)
                | (last_sealed >= first_resident)
            )
            sealed = cleared & sealable
            stale = torch.where(
                (sealed & present & ~current).any(dim=1),
                torch.full_like(row_errors, 2),
                torch.zeros_like(row_errors),
            )
            broken = torch.where(
                (sealed & ~present).any(dim=1),
                torch.full_like(row_errors, 3),
                torch.zeros_like(row_errors),
            )
            row_errors.copy_(torch.maximum(row_errors, torch.maximum(stale, broken)))
        return verdict.any()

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
        if getattr(anchor, "is_s_padded", False) and all(
            not groups[tag].kv_cache_kernel_block_id.numpy().any()
            for tag, _, _, _ in self.bounds
        ):
            # The DP alignment batch carries synthetic lengths and only
            # reserved pages. Replay the same graph with empty attention rows
            # so the MoE collectives still run and QSA never writes block zero.
            for name in (
                "input_lengths",
                "prefix_lengths",
                "cu_seqlens",
                "input_lengths_device",
                "prefix_lengths_device",
                "cu_seqlens_device",
                "cu_kv_seqlens_device",
            ):
                getattr(anchor, name).zero_()
            padding_offset = getattr(anchor, "padding_offset", None)
            if (
                padding_offset is not None
                and padding_offset.numel() == self.token_capacity
            ):
                sentinel_tgt = len(lengths) * lanes
                sentinel_offsets = torch.arange(
                    sentinel_tgt,
                    sentinel_tgt - self.token_capacity,
                    -1,
                    dtype=padding_offset.dtype,
                    device=padding_offset.device,
                )
                padding_offset.copy_(sentinel_offsets, non_blocking=True)
            for tag, impl in self.impls.items():
                groups[tag].combo_position_ids.zero_()
                impl.prepare_cuda_graph(groups[tag])
            return
        state_geometry = None
        host_checks = []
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
            # A Host-backed Main group keeps its sealed prefix pages out of the
            # Device pool: the Coordinator clears those slots after the D2H
            # copy. Accept them here, but only for whole pages strictly before
            # the write start, and validate their directory identity and
            # generation on device below. The page holding the write position,
            # the rest of the suffix and every Device-only side group still
            # need live physical pages.
            host_pages = getattr(inputs, "qsa_host_pages", None)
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
                visible = values[row, first:end]
                resident = [bool(0 < int(block) < pool_size) for block in visible]
                sealable = 0 if host_pages is None else prefix // page_size
                sealed = [
                    int(block) <= 0 and column < sealable
                    for column, block in enumerate(visible)
                ]
                if any(
                    not (live or seal) for live, seal in zip(resident, sealed)
                ) or any(
                    seal and any(resident[:column])
                    for column, seal in enumerate(sealed)
                ):
                    raise RuntimeError(
                        "QSA draft graph live row resolves to an unallocated or out-of-range physical block"
                    )
            if host_pages is not None:
                host_checks.append((inputs, pool_size, page_size, host_pages))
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
        for host_inputs, host_pool, host_page, host_pages in host_checks:
            invalid_replay = invalid_replay | self._host_prefix_invalid(
                host_inputs, host_pool, host_page, host_pages
            )
        if bool(invalid_replay.item()):
            raise RuntimeError(
                "QSA draft graph has invalid raw-state pages, Host prefix records, cu_seqlens or positions disagree with logical cache positions"
            )
        for tag, impl in self.impls.items():
            impl.prepare_cuda_graph(groups[tag])
