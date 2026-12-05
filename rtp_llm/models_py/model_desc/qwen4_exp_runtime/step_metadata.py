"""Invocation-local reuse of layer-independent QSA metadata.

The model creates a new dictionary for each forward. Captured query geometry
reads live device prefixes on replay. Incremental prefill geometry uses host
lengths and prefixes and its callers restrict it to eager execution.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from typing import NamedTuple

import torch

from rtp_llm.models_py.modules.qwen4_exp.qsa.validation import DeviceChecks


def tensor_signature(tensor):
    return (
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.data_ptr(),
    )


def cached_step_value(context, key, factory):
    cache = getattr(context, "metadata_cache", None)
    if cache is None:
        return factory()
    if key not in cache:
        cache[key] = factory()
    return cache[key]


@dataclass(frozen=True)
class PrefillRequestGeometry:
    prefixes: torch.Tensor
    cu_seqlens: torch.Tensor
    logical_positions: torch.Tensor
    visible_lengths: torch.Tensor
    compressed_lengths: torch.Tensor
    device_lengths: torch.Tensor
    device_prefixes: torch.Tensor

    # These references are used only when the corresponding validation runs.
    @cached_property
    def _visible_ends(self) -> torch.Tensor:
        return self.prefixes + self.device_lengths

    @cached_property
    def cu_kv_seqlens(self) -> torch.Tensor:
        cu_kv = torch.zeros_like(self.cu_seqlens)
        cu_kv[1:] = self._visible_ends.to(torch.int32).cumsum(0)
        return cu_kv


class _PrefillGeometryEntry(NamedTuple):
    source_lengths: torch.Tensor
    source_prefixes: torch.Tensor
    geometry: PrefillRequestGeometry


def cached_prefill_geometry(context, lengths, prefixes, ratio, device):
    """Share eager prefill geometry from validated request lengths and prefixes."""
    inputs = context.main_inputs
    source_lengths, source_prefixes = inputs.input_lengths, inputs.prefix_lengths

    def materialize():
        if device.type == "cuda" and torch.version.hip is None and len(lengths) < 65536:
            from rtp_llm.models_py.kernels.cuda.qsa.qsa_validation_triton import (
                prefix_rows,
            )

            batch = len(lengths)
            packed = torch.tensor(
                [*prefixes, 0, *accumulate(lengths), *lengths],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ).to(device=device, non_blocking=True)
            device_prefixes, cu, device_lengths = packed.split(
                (batch, batch + 1, batch)
            )
            wide_prefixes = device_prefixes.long()
            logical, visible, compressed = prefix_rows(
                cu,
                wide_prefixes,
                sum(lengths),
                max(lengths),
                ratio,
            )
        else:
            device_prefixes = source_prefixes.to(
                device=device, dtype=torch.int32, non_blocking=True
            ).contiguous()
            wide_prefixes = device_prefixes.long()
            device_lengths = torch.tensor(lengths, dtype=torch.int32, device=device)
            cu = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=device)
            cu[1:] = device_lengths.cumsum(0)
            logical = torch.cat(
                [
                    torch.arange(
                        prefix, prefix + length, dtype=torch.int64, device=device
                    )
                    for prefix, length in zip(prefixes, lengths)
                ]
            )
            offsets = torch.arange(max(lengths), dtype=torch.int64, device=device)
            valid = offsets[None, :] < device_lengths[:, None]
            visible = torch.where(
                valid, wide_prefixes[:, None] + offsets[None, :] + 1, 0
            )
            compressed = (visible // ratio).to(torch.int32)
        geometry = PrefillRequestGeometry(
            wide_prefixes,
            cu,
            logical,
            visible,
            compressed,
            device_lengths,
            device_prefixes,
        )
        # Retain native tensor owners along with derived values for this
        # invocation, even if a layer-local context is released first.
        return _PrefillGeometryEntry(source_lengths, source_prefixes, geometry)

    return cached_step_value(
        context,
        (
            "prefill_geometry",
            tensor_signature(source_lengths),
            tensor_signature(source_prefixes),
            tuple(lengths),
            tuple(prefixes),
            ratio,
            device,
        ),
        materialize,
    ).geometry


def prefill_metadata_key(context, checks, key, tensors):
    if context.metadata_cache is None or not checks.prefill_metadata_readonly:
        return None
    return key, tuple(
        tensor_signature(tensor) + (None if tensor.is_inference() else tensor._version,)
        for tensor in tensors
    )


def check_prefill_metadata_once(context, checks, key, tensors, add_checks):
    """Reuse only successful read-only checks in the model's Prefill scope.

    The existing model preflight excludes hooks and keeps native metadata
    stable until forward returns. Retain tensor owners, and additionally
    invalidate ordinary tensors on in-place changes. Pending or failed
    verdicts never authorize a later writer. No receipt survives the forward.
    """
    key = prefill_metadata_key(context, checks, ("prefill_checks", key), tensors)
    if key is None:
        add_checks()
        return
    cache = context.metadata_cache
    if key in cache and cache[key][0].verified:
        return
    add_checks()
    cache[key] = (checks, tensors)


def cached_query_geometry(context, prefixes, query_len, ratio):
    """Share one query window across layers, for decode and verification."""

    def materialize():
        if prefixes.is_cuda:
            from rtp_llm.models_py.kernels.cuda.qsa.target_metadata_triton import (
                try_target_metadata,
            )

            geometry = try_target_metadata(prefixes, query_len, ratio)
            if geometry is not None:
                return geometry
        offsets = torch.arange(
            1, query_len + 1, dtype=torch.int32, device=prefixes.device
        )
        visible = prefixes[:, None] + offsets[None, :]
        # Preserve the target's layer-local handling of inactive positions.
        return visible, visible // ratio, None, None

    return cached_step_value(
        context,
        ("query_geometry", tensor_signature(prefixes), query_len, ratio),
        materialize,
    )


def cached_indexer_padding(context, visible, compressed, state_table, kv_table=None):
    """Share padding from the same indexer tables within a forward or graph."""

    def materialize():
        if visible.is_cuda:
            from rtp_llm.models_py.kernels.cuda.qsa.target_metadata_triton import (
                try_mask_paged_lengths,
            )

            result = try_mask_paged_lengths(
                visible, state_table, second=kv_table, compressed=compressed
            )
            if result is not None:
                return result
        active = state_table.ne(0).any(dim=1, keepdim=True)
        if kv_table is not None:
            active = active | kv_table.ne(0).any(dim=1, keepdim=True)
        return (
            active,
            torch.where(active, visible, 0),
            torch.where(active, compressed, 0),
        )

    return cached_step_value(
        context,
        (
            "indexer_padding",
            tensor_signature(visible),
            tensor_signature(compressed),
            tensor_signature(state_table),
            tensor_signature(kv_table) if kv_table is not None else None,
        ),
        materialize,
    )


def cached_main_padded_lengths(context, visible, main_table):
    """Use the main KV table's padding mask, independent of the side tables."""

    def materialize():
        if visible.is_cuda:
            from rtp_llm.models_py.kernels.cuda.qsa.target_metadata_triton import (
                try_mask_paged_lengths,
            )

            result = try_mask_paged_lengths(visible, main_table)
            if result is not None:
                return result[1]
        return torch.where(main_table.ne(0).any(dim=1, keepdim=True), visible, 0)

    return cached_step_value(
        context,
        ("main_padding", tensor_signature(visible), tensor_signature(main_table)),
        materialize,
    )


def rope_config_signature(config):
    # The prefill builders derive their inverse frequencies from base and dim.
    style = config.style
    return (
        type(style),
        str(style),
        config.base,
        config.dim,
        config.scale,
        config.index_factor,
        config.indexer_is_neox_style,
        config.mrope_interleaved,
        config.mrope_dim1,
        config.mrope_dim2,
        config.mrope_dim3,
    )


@dataclass
class _PrefillRopeEntry:
    positions: torch.Tensor
    rope: tuple[torch.Tensor, torch.Tensor]
    checks: DeviceChecks
    verified_by: DeviceChecks | None = None


def prefill_current_rope(
    context,
    positions,
    config,
    *,
    token_count,
    dtype,
    device,
    logical_positions,
    checks,
    share,
):
    from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import build_qsa_rope

    def build(position_checks):
        return build_qsa_rope(
            positions,
            config,
            token_count=token_count,
            dtype=dtype,
            device=device,
            logical_positions=logical_positions,
            checks=position_checks,
        )

    if not share:
        return build(checks)

    def materialize():
        position_checks = DeviceChecks()
        return _PrefillRopeEntry(positions, build(position_checks), position_checks)

    entry = cached_step_value(
        context,
        (
            "prefill_current_rope",
            tensor_signature(positions),
            None if torch.is_inference(positions) else positions._version,
            None if logical_positions is None else tensor_signature(logical_positions),
            rope_config_signature(config),
            token_count,
            dtype,
            device,
        ),
        materialize,
    )
    # Shared RoPE values still need a successful position verdict before writes.
    if not checks.prefill_metadata_readonly:
        checks.extend(entry.checks)
    elif entry.verified_by is None or not entry.verified_by.verified:
        checks.extend(entry.checks)
        entry.verified_by = checks
    return entry.rope


def prefill_group_rope(
    context, logical_positions, config, *, ratio, token_count, dtype, device, share
):
    from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
        build_qsa_rope_from_logical_positions,
    )

    def materialize():
        starts = logical_positions - logical_positions.remainder(ratio)
        return build_qsa_rope_from_logical_positions(
            starts, config, token_count=token_count, dtype=dtype, device=device
        )

    if not share:
        return materialize()

    return cached_step_value(
        context,
        (
            "prefill_group_rope",
            tensor_signature(logical_positions),
            ratio,
            rope_config_signature(config),
            token_count,
            dtype,
            device,
        ),
        materialize,
    )


def cached_text_rope(
    context, positions, rope_config, indexer, *, token_count, dtype, device
):
    """Share identical text-position cos/sin within this model forward."""
    from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
        build_qsa_rope_from_logical_positions,
    )

    get_frequency = getattr(indexer, "rope_inv_freq", None)
    frequency = get_frequency(rope_config) if callable(get_frequency) else None
    frequency_key = None
    if frequency is not None:
        recipe = getattr(indexer, "_rope_inv_freq_key", None)
        if recipe is None or (not torch.is_inference(frequency) and frequency._version):
            frequency_key = tensor_signature(frequency)
        else:
            frequency_key = (
                recipe,
                frequency.dtype,
                frequency.device,
                tuple(frequency.shape),
            )

    def materialize():
        rope = build_qsa_rope_from_logical_positions(
            positions,
            rope_config,
            token_count=token_count,
            dtype=dtype,
            device=device,
            inv_freq=frequency,
        )
        # Keep the input storage alive while its address is a cache key.
        return positions, rope

    return cached_step_value(
        context,
        (
            "text_rope",
            tensor_signature(positions),
            rope_config_signature(rope_config),
            frequency_key,
            token_count,
            dtype,
            device,
        ),
        materialize,
    )[1]
