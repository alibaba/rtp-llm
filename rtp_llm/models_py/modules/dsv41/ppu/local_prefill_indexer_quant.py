"""Tiled Indexer-Q packing for the CP1 dense score tiles."""

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv41.backend import V41QuantizedTensor
from rtp_llm.models_py.modules.dsv41.ppu._quant import _ppu_fast_path


@triton.jit(do_not_specialize=["first_request", "request_count"])
def _pack_dense_queries(
    query, payload, scales, positions=None, requests=None, bounds=None,
    first_request=0, request_count=0, positions_stride: tl.constexpr = 0,
    requests_stride: tl.constexpr = 0, width: tl.constexpr = 0,
):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    groups = tl.arange(0, 4)
    columns = tl.arange(0, 32)
    offsets = rows[:, None, None] * 128 + groups[None, :, None] * 32 + columns[None, None, :]
    values = tl.load(query + offsets).to(tl.float32)

    # Match the existing PPU Indexer-Q group-32 floor and UE8M0 round-up.
    amax = tl.max(tl.abs(values), 2)
    floor_scaled = tl.maximum(amax, 6.0 * (2.0**-126)) * (1.0 / 6.0)
    bits = floor_scaled.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)
    exponent = tl.minimum(tl.maximum(exponent, 1), 254)
    scale = (exponent[:, :, None] << 23).to(tl.float32, bitcast=True)

    # E2M1 RNE, including a signed zero for negative sub-quantum values.
    scaled = values / scale
    magnitude = tl.minimum(tl.abs(scaled), 6.0)
    code = (magnitude >= 0.25).to(tl.uint8)
    code += (magnitude >= 0.75).to(tl.uint8)
    code += (magnitude >= 1.25).to(tl.uint8)
    code += (magnitude >= 1.75).to(tl.uint8)
    code += (magnitude >= 2.5).to(tl.uint8)
    code += (magnitude >= 3.5).to(tl.uint8)
    code += (magnitude >= 5.0).to(tl.uint8)
    halfway = (
        (magnitude == 0.25) | (magnitude == 0.75) | (magnitude == 1.25)
        | (magnitude == 1.75) | (magnitude == 2.5) | (magnitude == 3.5)
        | (magnitude == 5.0)
    )
    code = tl.where(halfway & ((code & 1) == 1), code - 1, code)
    sign = ((scaled.to(tl.int32, bitcast=True) >> 31) & 1).to(tl.uint8)
    even, odd = tl.split(tl.reshape(code | (sign << 3), (4, 64, 2)))
    packed = (even & 15) | ((odd & 15) << 4)
    scale_word = tl.sum(exponent << (groups[None, :] * 8), axis=1)

    tl.store(payload + rows[:, None] * 64 + tl.arange(0, 64)[None, :], packed)
    tl.store(scales + rows, scale_word)
    if bounds is not None:
        # Eight programs pack four heads each. The first owns token metadata.
        program = tl.program_id(0)
        if program % 8 == 0:
            token = program // 8
            req = tl.load(requests + token * requests_stride).to(tl.int64) - first_request
            pos = tl.load(positions + token * positions_stride).to(tl.int64)
            valid = (req >= 0) & (req < request_count)
            start = tl.where(valid, req * width, 0).to(tl.int32)
            visible = tl.where(valid, tl.minimum(tl.maximum(pos + 1, 0), width), 0).to(tl.int32)
            tokens = tl.num_programs(0) // 8
            tl.store(bounds + token, start)
            tl.store(bounds + tokens + token, visible)
            tl.store(bounds + 2 * tokens + token, start + visible)


def _supported_query(query, token_counts):
    return not (
        type(query) is not torch.Tensor or query.layout != torch.strided
        or query.ndim != 3 or query.shape[0] not in token_counts
        or query.shape[1:] != (32, 128) or query.dtype != torch.bfloat16
        or query.is_neg() or query.is_conj() or not _ppu_fast_path(query)
        or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()
        or query.device.index != torch.cuda.current_device()
    )


def _allocate_packed_queries(query):
    tokens, heads, _ = query.shape
    payload = torch.empty((tokens, heads, 64), dtype=torch.int8, device=query.device)
    scales = torch.empty((tokens, heads), dtype=torch.int32, device=query.device)
    return V41QuantizedTensor(payload, scales, "fp4_ue8m0")


def try_pack_dense_queries(query):
    """Return the existing FP4 payload and int32 scale ABI for admitted tiles."""
    if not _supported_query(query, (4096, 8192, 16384)):
        return None
    packed = _allocate_packed_queries(query)
    _pack_dense_queries[(query.shape[0] * 8,)](
        query.contiguous(), packed.values, packed.scales, num_warps=2,
    )
    return packed


def try_pack_l20_queries(query, positions, requests, first_request, request_count, width):
    """Pack compact Q and MQA bounds in one launch for a uniform K bank."""
    if not (
        0 < request_count <= 8 and width == 131072
        and _supported_query(query, (140 * request_count,))
        and all(type(vector) is torch.Tensor and vector.layout == torch.strided
                and vector.ndim == 1 and vector.shape[0] == query.shape[0]
                and vector.device == query.device and vector.dtype in (torch.int32, torch.int64)
                and not vector.is_neg() for vector in (positions, requests))
    ):
        return None
    packed = _allocate_packed_queries(query)
    metadata = torch.empty((3, query.shape[0]), dtype=torch.int32, device=query.device)
    _pack_dense_queries[(query.shape[0] * 8,)](
        query.contiguous(), packed.values, packed.scales, positions, requests, metadata,
        first_request, request_count, positions.stride(0), requests.stride(0), width, num_warps=2,
    )
    return packed, *metadata.unbind()
