# -*- coding: utf-8 -*-
"""DeepSeek V4.1 stateless DP KV-page rank resolution and MXFP4 wire helpers."""
from __future__ import annotations

from collections import Counter
from typing import Any, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.quant import mxfp as q_mxfp
from rtp_llm.tpu.worker.runtime import bf16_wire as bfw, spmd_mesh as sp
from rtp_llm.tpu.worker.runtime.async_spec_pipeline import PreEnqueueError


def resolve_dsv41_dp_ranks(
    block_tables: Sequence[Sequence[int]],
    seq_lens: Optional[Sequence[int]],
    q_lens: Optional[Sequence[int]],
    page_size: int,
    kv_ranks: int,
    ppr: int,
) -> List[int]:
    return sp.resolve_dp_seq_ranks(
        block_tables,
        seq_lens,
        q_lens,
        page_size,
        kv_ranks,
        ppr,
        num_blocks=max(1, int(ppr)) * max(1, int(kv_ranks)),
        exc_type=PreEnqueueError,
    )


def pack_dp_rank_slots(
    ranks: Sequence[int],
    dp_size: int,
    min_total: int,
    *,
    unit: int = 1,
    max_per_rank: Optional[int] = None,
) -> Tuple[List[Tuple[int, int]], int, int]:
    dp = max(1, int(dp_size))
    cnts, locs = [0] * dp, []
    for r_raw in ranks:
        r = int(r_raw) % dp if dp > 1 else 0
        locs.append((r, cnts[r]))
        cnts[r] += 1
    max_c = max(cnts) if cnts else 0
    if max_per_rank is not None and max_c > int(max_per_rank):
        raise PreEnqueueError(f"DP rank overflow: max_per_rank={max_c} > cap={int(max_per_rank)}")
    per_r = max(1, max_c, -(-int(min_total) // max(1, dp * unit)))
    return locs, per_r, per_r * dp


def resolve_decode_bucket_tokens(n_tok: int, ranks: Optional[Sequence[int]], dp_size: int) -> int:
    n = max(1, int(n_tok))
    dp_sz = max(1, int(dp_size))
    if dp_sz <= 1:
        return n
    if not ranks:
        return max(n, dp_sz)
    max_per_rank = max(Counter(int(r) % dp_sz for r in ranks).values())
    return max(n, max_per_rank * dp_sz)


def _pack_u16_bf16(arr: Any) -> Any:
    import numpy as np
    if str(arr.dtype) == "bfloat16":
        return np.ascontiguousarray(arr).view(np.uint16)
    return bfw.f32_to_bf16_u16(np.asarray(arr, dtype=np.float32))


def _unpack_u16_to_dtype(u16: Any, dtype_str: str) -> Any:
    import numpy as np
    if dtype_str == "bfloat16":
        return np.ascontiguousarray(u16, dtype=np.uint16)
    return bfw.bf16_u16_to_f32(np.asarray(u16, dtype=np.uint16))


def pack_mxfp4_rows(vals: Any, wire_b: int, group_sz: int) -> Any:
    import numpy as np
    f32 = np.asarray(vals, dtype=np.float32)
    n_blk, n_rows, dim = f32.shape
    if dim * 2 <= wire_b:
        out = np.zeros((n_blk, n_rows, wire_b), dtype=np.uint8)
        out[:, :, : dim * 2] = _pack_u16_bf16(vals).view(np.uint8).reshape(n_blk, n_rows, dim * 2)
        return out
    flat = f32.reshape(-1, dim)
    n_g = dim // group_sz
    grp = flat.reshape(-1, n_g, group_sz)
    amax = np.max(np.abs(grp), axis=-1, keepdims=True)
    sc_u8, _ = q_mxfp.encode_ue8m0_scale_host(amax[..., 0] / 6.0, dtype_max=1.0)
    sc_f = q_mxfp.e8m0_to_fp32_host_bits(sc_u8)[..., None]
    q = np.clip(grp / np.where(sc_f > 0, sc_f, 1.0), -6.0, 6.0)
    idx_map = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    sign = (q < 0).astype(np.uint8) << 3
    mag = np.argmin(np.abs(np.abs(q)[..., None] - idx_map), axis=-1).astype(np.uint8)
    codes = (sign | mag).reshape(-1, dim // 2, 2)
    packed = (codes[..., 0] & 0x0F) | ((codes[..., 1] & 0x0F) << 4)
    row = np.concatenate([packed, sc_u8], axis=-1).reshape(n_blk, n_rows, -1)
    if row.shape[-1] == wire_b:
        return row
    out = np.zeros((n_blk, n_rows, wire_b), dtype=np.uint8)
    w = min(wire_b, int(row.shape[-1]))
    out[:, :, :w] = row[:, :, :w]
    return out


def unpack_mxfp4_rows(raw_u8: Any, dim: int, group_sz: int, dtype_str: str) -> Any:
    import numpy as np
    n_blk, n_rows, wire_b = raw_u8.shape
    if dim * 2 <= wire_b:
        u16 = np.ascontiguousarray(raw_u8[:, :, : dim * 2]).view(np.uint16).reshape(n_blk, n_rows, dim)
        return _unpack_u16_to_dtype(u16, dtype_str)
    n_nib, n_g = dim // 2, dim // group_sz
    lut = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    flat = raw_u8.reshape(-1, wire_b)
    nib = flat[:, :n_nib]
    sc = q_mxfp.e8m0_to_fp32_host_bits(flat[:, n_nib : n_nib + n_g])[..., None]
    codes = np.stack([nib & 0x0F, (nib >> 4) & 0x0F], axis=-1).reshape(-1, n_g, group_sz)
    out = (lut[codes] * sc).reshape(n_blk, n_rows, dim)
    return _pack_u16_bf16(out) if dtype_str == "bfloat16" else out.astype(np.float32)


def pack_spmd_wire_entry(tag: str, arr_dtype: Any, sub: Any, bs: int, n_blk: int, *, csa_entries: int, swa_b: int, glob_b: int, idx_b: int) -> bytes:
    import numpy as np
    if tag == "indexer_kv":
        if int(sub.shape[1]) < bs:
            sub = np.pad(np.asarray(sub), [(0, 0), (0, bs - int(sub.shape[1])), (0, 0)])
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, idx_b, 32)).tobytes()
    if tag in ("global_kv_2", "global_kv_1"):
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, glob_b, 16)).tobytes()
    if tag == "swa_kv":
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, swa_b, 64)).tobytes()
    out = np.zeros((n_blk, csa_entries * 4096), dtype=np.uint8)
    raw_b = np.ascontiguousarray(sub, dtype=np.float32).reshape(n_blk, -1).view(np.uint8)
    w = min(out.shape[1], int(raw_b.shape[1]))
    out[:, :w] = raw_b[:, :w]
    return out.tobytes()


def unpack_spmd_wire_entry(tag: str, seg: bytes, n_blk: int, rows: int, arr_shape: Tuple[int, ...], dtype_str: str, *, idx_b: int, glob_b: int, swa_b: int = 528) -> Any:
    import numpy as np
    if tag == "csa_state":
        flat_f32 = np.zeros((n_blk, int(np.prod(arr_shape[2:]))), dtype=np.float32)
        raw_u8 = np.frombuffer(seg, dtype=np.uint8).reshape(n_blk, -1)
        f32_in = np.ascontiguousarray(raw_u8[:, : (raw_u8.shape[1] // 4) * 4]).view(np.float32)
        w = min(flat_f32.shape[1], int(f32_in.shape[1]))
        flat_f32[:, :w] = f32_in[:, :w]
        return flat_f32.reshape((n_blk,) + tuple(int(d) for d in arr_shape[2:]))
    if tag == "swa_kv":
        wb, gsz = int(swa_b), 64
    elif tag == "indexer_kv":
        wb, gsz = int(idx_b), 32
    elif tag in ("global_kv_2", "global_kv_1"):
        wb, gsz = int(glob_b), 16
    else:
        raise ValueError(f"unsupported spmd wire tag {tag!r}")
    u8 = np.frombuffer(seg, dtype=np.uint8).reshape(n_blk, rows, wb)
    row_cap = int(arr_shape[2]) if len(arr_shape) >= 4 else int(arr_shape[1])
    return np.ascontiguousarray(unpack_mxfp4_rows(u8, int(arr_shape[-1]), gsz, dtype_str)[:, :row_cap, :])
