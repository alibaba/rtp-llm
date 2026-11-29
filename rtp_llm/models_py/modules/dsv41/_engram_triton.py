# SPDX-License-Identifier: Apache-2.0
"""Graph-safe Engram hashing and reads from CUDA-registered host tables."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens", "window_stride", "dead_stride"])
def _hash_windows_kernel(
    windows,
    dead_mask,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    token_mask,
    num_tokens,
    window_stride,
    dead_stride,
    pad_id,
    image_token,
    VOCAB: tl.constexpr,
    NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DEAD_MASK: tl.constexpr,
    HAS_IMAGE_TOKEN: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    head = tl.arange(0, BLOCK_H)
    valid = token < num_tokens
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(NGRAM):
        raw = tl.load(windows + token * window_stride + shift, valid, other=-1)
        if HAS_IMAGE_TOKEN and shift == 0:
            if layer == 0:
                tl.store(
                    token_mask + token,
                    (raw >= 0) & (raw != image_token),
                    valid,
                )
        token_valid = valid & (raw >= 0) & (raw < VOCAB)
        mapped = tl.load(token_map + raw, token_valid, other=pad_id).to(tl.int64)
        dead = tl.full((BLOCK_T,), False, tl.int1)
        if HAS_DEAD_MASK:
            dead = tl.load(dead_mask + token * dead_stride + shift, valid, other=False)
        if HAS_IMAGE_TOKEN:
            dead |= raw == image_token
        blocked |= ~token_valid | dead
        value = tl.where(blocked, pad_id, mapped)
        multiplier = tl.load(multipliers + layer * NGRAM + shift)
        rolling ^= value * multiplier
        if shift > 0:
            column = (shift - 1) * HEADS + head
            param = layer * (NGRAM - 1) * HEADS + column
            prime = tl.load(primes + param, head < HEADS, other=1)
            offset = tl.load(offsets + param, head < HEADS, other=0)
            hashed = rolling[:, None] % prime[None, :] + offset[None, :]
            out = (layer * num_tokens + token.to(tl.int64))[:, None]
            out = out * ((NGRAM - 1) * HEADS) + column[None, :]
            tl.store(output + out, hashed, valid[:, None] & (head < HEADS))


def hash_token_windows(
    windows, dead_mask, buffers, layout, pad_id, *, image_token=None
):
    # Layer-major storage gives each Engram layer a contiguous [T, heads] view.
    # The public [T, layers, heads] shape is preserved by a metadata-only view.
    output = torch.empty(
        (len(layout.layer_ids), windows.shape[0], layout.n_hash_cols),
        dtype=torch.int64,
        device=windows.device,
    )
    token_mask = (
        torch.empty(windows.shape[0], dtype=torch.bool, device=windows.device)
        if image_token is not None
        else None
    )
    hashes = output.permute(1, 0, 2)
    if windows.shape[0] == 0:
        return (hashes, token_mask) if token_mask is not None else hashes
    token_map, multipliers, primes, offsets = buffers
    _hash_windows_kernel[(triton.cdiv(windows.shape[0], 32), len(layout.layer_ids))](
        windows,
        dead_mask if dead_mask is not None else windows,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        token_mask if token_mask is not None else output,
        windows.shape[0],
        windows.stride(0),
        dead_mask.stride(0) if dead_mask is not None else 0,
        pad_id,
        image_token if image_token is not None else -1,
        VOCAB=token_map.numel(),
        NGRAM=layout.max_ngram_size,
        HEADS=layout.n_heads,
        BLOCK_T=32,
        BLOCK_H=triton.next_power_of_2(layout.n_heads),
        HAS_DEAD_MASK=dead_mask is not None,
        HAS_IMAGE_TOKEN=image_token is not None,
        num_warps=4,
    )
    return (hashes, token_mask) if token_mask is not None else hashes


@triton.jit
def _lookup_host_kernel(
    weight,
    scales,
    scale_ptrs,
    shard_rows,
    indices,
    output,
    rows,
    table_rows,
    ids_stride_t,
    ids_stride_h,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GRID: tl.constexpr,
    SHARDED: tl.constexpr,
):
    columns = tl.arange(0, DIM)
    for base in tl.range(tl.program_id(0) * BLOCK_R, rows, GRID * BLOCK_R):
        row = base + tl.arange(0, BLOCK_R)
        token = row // HEADS
        head = row % HEADS
        index = tl.load(
            indices + token.to(tl.int64) * ids_stride_t + head * ids_stride_h,
            row < rows,
            other=-1,
        ).to(tl.int64)
        valid = (row < rows) & (index >= 0) & (index < table_rows)
        index = tl.where(valid, index, 0)
        raw = tl.load(
            weight + index[:, None] * DIM + columns[None, :],
            valid[:, None],
            other=0,
        )
        value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        if SHARDED:
            owner = index // shard_rows
            local_row = index - owner * shard_rows
            address = tl.load(scale_ptrs + owner, valid, other=0).to(tl.uint64)
            source = address.to(tl.pointer_type(tl.uint8))
            scale_offsets = source[:, None] + local_row[:, None] * (DIM // QUANT_BLOCK)
        else:
            scale_offsets = scales + index[:, None] * (DIM // QUANT_BLOCK)
        exponent = tl.load(
            scale_offsets + columns[None, :] // QUANT_BLOCK,
            valid[:, None],
            other=0,
        )
        scale = (exponent.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        tl.store(
            output + row.to(tl.int64)[:, None] * DIM + columns[None, :],
            (value * scale).to(tl.bfloat16),
            (row < rows)[:, None],
        )


# Reduce prefetch CTA register pressure on concurrent prefill kernels.
# The synchronous/decode launch contract remains BLOCK_R=16, num_warps=4.
PREFETCH_LOOKUP_CONFIG = (4, 4)
PREFETCH_LOOKUP_CARVEOUT = 100
_PREFETCH_LOOKUP_PREPARED = set()


def _prepare_prefetch_kernel(kernel):
    """Startup only: avoid carveout switches with large-shared-memory kernels."""
    if kernel in _PREFETCH_LOOKUP_PREPARED:
        return False
    from cuda.bindings import driver

    function = driver.CUfunction(kernel.function)
    attribute = (
        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
    )
    (status,) = driver.cuFuncSetAttribute(function, attribute, PREFETCH_LOOKUP_CARVEOUT)
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Engram prefetch carveout setup failed: {status}")
    status, value = driver.cuFuncGetAttribute(attribute, function)
    if status != driver.CUresult.CUDA_SUCCESS or value != PREFETCH_LOOKUP_CARVEOUT:
        raise RuntimeError(
            f"Engram prefetch carveout verification failed: {status}, {value}"
        )
    # Keep the compiled handle alive; a recycled CUDA function must be prepared.
    _PREFETCH_LOOKUP_PREPARED.add(kernel)
    return True


def lookup_host_rows(weight_uva, scales_uva, indices, num_sms, out=None):
    return _lookup_host_rows(weight_uva, scales_uva, indices, num_sms, 16, 4, out=out)


def lookup_prefetch_rows(weight_uva, scales_uva, indices, num_sms, out=None):
    return _lookup_host_rows(
        weight_uva, scales_uva, indices, num_sms, *PREFETCH_LOOKUP_CONFIG, out=out
    )


def warmup_lookup_prefetch_rows(weight_uva, scales_uva, indices, num_sms):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Engram prefetch kernel preparation cannot run in capture")
    return _lookup_host_rows(
        weight_uva,
        scales_uva,
        indices,
        num_sms,
        *PREFETCH_LOOKUP_CONFIG,
        prepare=True,
    )


def _lookup_host_rows(
    weight_uva,
    scales_uva,
    indices,
    num_sms,
    block_rows,
    num_warps,
    *,
    prepare=False,
    out=None,
):
    tokens, heads = indices.shape
    dim = weight_uva.shape[1]
    sharded = not isinstance(scales_uva, torch.Tensor)
    if sharded:
        from ._engram_scale_shards import ShardedScaleDescriptor

        if not isinstance(scales_uva, ShardedScaleDescriptor) or dim != 256:
            raise ValueError("Sharded Engram BF16 lookup requires 256-column rows")
        if scales_uva.validate_metadata(indices.device, weight_uva.shape[0]) is False:
            raise ValueError("Invalid sharded Engram scale metadata")
        scales = scales_uva.local_scales
        scale_ptrs = scales_uva.peer_ptrs
        shard_rows = scales_uva.rows_per_shard
    else:
        scales = scale_ptrs = scales_uva
        shard_rows = 1
    output = out
    if output is None:
        output = torch.empty(
            (tokens, heads, dim), dtype=torch.bfloat16, device=indices.device
        )
    elif (
        output.shape != (tokens, heads, dim)
        or output.dtype != torch.bfloat16
        or output.device != indices.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "Engram lookup output must be contiguous same-device BF16 [T,H,D]"
        )
    rows = tokens * heads
    if not rows:
        return output
    grid = min(triton.cdiv(rows, block_rows), num_sms)
    kernel = _lookup_host_kernel[(grid,)](
        weight_uva,
        scales,
        scale_ptrs,
        shard_rows,
        indices,
        output,
        rows,
        weight_uva.shape[0],
        indices.stride(0),
        indices.stride(1),
        HEADS=heads,
        DIM=dim,
        QUANT_BLOCK=32,
        BLOCK_R=block_rows,
        GRID=grid,
        SHARDED=sharded,
        num_warps=num_warps,
    )
    if sharded:
        scales_uva.record_stream(torch.cuda.current_stream(indices.device))
    if prepare and _prepare_prefetch_kernel(kernel):
        # Exercise the configured function before readiness is published.
        return _lookup_host_rows(
            weight_uva, scales_uva, indices, num_sms, block_rows, num_warps
        )
    return output
