"""Select a physical replica using the same row rotation as DeepGEMM MegaGate."""

import torch
import triton
import triton.language as tl


@triton.jit
def map_logical_to_physical(
    logical_ids,
    row,
    valid,
    to_physical_map,
    logical_count,
    ep_rank,
    map_stride: tl.constexpr,
    replica_stride: tl.constexpr = 1,
    count_stride: tl.constexpr = 1,
):
    if to_physical_map is not None:
        valid = valid & (logical_ids >= 0)
        logical = tl.maximum(logical_ids, 0).to(tl.int64)
        count = tl.load(logical_count + logical * count_stride, mask=valid, other=1).to(
            tl.uint32
        )
        rotation = tl.cast(ep_rank, tl.uint32) + row.to(tl.uint32) * 23333
        replica = (rotation % count).to(tl.int64)
        return tl.load(
            to_physical_map + logical * map_stride + replica * replica_stride,
            mask=valid,
            other=-1,
        )
    else:
        return logical_ids


@triton.jit
def _map_route_ids(
    ids,
    out,
    to_physical_map,
    logical_count,
    num_ids,
    ep_rank,
    TOP_K: tl.constexpr,
    MAP_STRIDE: tl.constexpr,
    REPLICA_STRIDE: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < num_ids
    logical = tl.load(ids + offsets, mask=valid, other=-1)
    physical = map_logical_to_physical(
        logical,
        offsets // TOP_K,
        valid,
        to_physical_map,
        logical_count,
        ep_rank,
        MAP_STRIDE,
        REPLICA_STRIDE,
        COUNT_STRIDE,
    )
    tl.store(out + offsets, physical, mask=valid)


def map_route_ids(
    ids: torch.Tensor,
    to_physical_map: torch.Tensor,
    logical_count: torch.Tensor,
    ep_rank: int,
) -> torch.Tensor:
    """Map materialized IDs. In [..., top_k] all columns share a replica phase."""
    ids = ids.contiguous()
    out = torch.empty_like(ids)
    if ids.numel():
        block = 256
        _map_route_ids[(triton.cdiv(ids.numel(), block),)](
            ids,
            out,
            to_physical_map,
            logical_count,
            ids.numel(),
            ep_rank,
            ids.size(-1) if ids.ndim > 1 else 1,
            to_physical_map.stride(0),
            to_physical_map.stride(1),
            logical_count.stride(0),
            block,
        )
    return out
