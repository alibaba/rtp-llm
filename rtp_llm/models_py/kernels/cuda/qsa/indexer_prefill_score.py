"""Prefill indexer scoring with FP32 logits and head reduction."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "scale_rows", "start", "candidates"])
def _fp8_prefill_metadata(metadata, offsets, rows, scale_rows, start, candidates):
    tl.store(metadata, 0)
    tl.store(metadata + 1, rows)
    tl.store(metadata + 4, 0)
    tl.store(metadata + 5, scale_rows)
    tl.store(metadata + 8, start)
    tl.store(offsets, 0)
    tl.store(offsets + 1, candidates)


def fp8_prefill_metadata(device, start, end, heads):
    """Build one contiguous request window's FROST candidate and scale spans."""

    def cumulative_blocks(tokens):
        groups, tail = divmod(tokens, 4)
        return groups * (2 * (groups - 1) + tail + 1)

    rows = end - start
    candidates = cumulative_blocks(end) - cumulative_blocks(start)
    # Each view is bound independently as a 16-byte-aligned CuTe tensor.
    metadata = torch.empty((3, 4), dtype=torch.int32, device=device)
    offsets = torch.empty(2, dtype=torch.int64, device=device)
    _fp8_prefill_metadata[(1,)](
        metadata,
        offsets,
        rows,
        triton.cdiv(rows, 128 // heads) * (128 // heads),
        start,
        candidates,
        num_warps=1,
    )
    return metadata[0, :2], metadata[1, :2], metadata[2, :1], offsets, candidates


@triton.jit(do_not_specialize=["S", "N", "QB", "QS", "QH", "KB", "KN"])
def _prefill_score(
    q,
    k,
    o,
    S,
    N,
    D: tl.constexpr,
    H: tl.constexpr,
    QB,
    QS,
    QH,
    KB,
    KN,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    group = tl.program_id(1)
    col = tl.program_id(2)
    row = group * (BM // H) + tl.arange(0, BM) // H
    head = tl.arange(0, BM) % H
    d = tl.arange(0, D)
    n = col * BN + tl.arange(0, BN)
    qv = tl.load(
        q + b * QB + row[:, None] * QS + head[:, None] * QH + d[None, :],
        row[:, None] < S,
        other=0.0,
    )
    kv = tl.load(k + b * KB + n[None, :] * KN + d[:, None], n[None, :] < N, other=0.0)
    logits = tl.dot(qv, kv)
    logits = tl.maximum(logits, 0.0)
    scores = tl.sum(tl.reshape(logits, (BM // H, H, BN)), 1) * (D**-0.5)
    pos = group * (BM // H) + tl.arange(0, BM // H)
    tl.store(
        o + (b * S + pos[:, None]) * N + n[None, :],
        scores,
        (pos[:, None] < S) & (n[None, :] < N),
    )


def try_prefill_score(q, block_keys):
    """Return FP32 block scores for supported prefill, else None.

    BF16 inputs use FP32 dot accumulation. Top-k and causal masking remain
    at the caller so the selection layout and invisible sentinel stay intact.
    """
    if q.dim() != 4 or block_keys.dim() != 3:
        return None
    b, s, h, d = q.shape
    n = block_keys.shape[1]
    fp8 = q.dtype == block_keys.dtype == torch.float8_e4m3fn
    if not (
        q.is_cuda
        and q.device == block_keys.device
        and (q.dtype == block_keys.dtype == torch.bfloat16 or fp8)
        and block_keys.shape[0] == b
        and block_keys.shape[2] == d
        and (h in (4, 8, 16, 32, 64) if fp8 else h == 4)
        and d == 128
        and (s > 0 and n > 0 if fp8 else 128 <= s <= 8192 and 32 <= n <= 2048)
        and q.stride(-1) == block_keys.stride(-1) == 1
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) >= ((8, 9) if fp8 else (8, 0))
    ):
        return None
    out = torch.empty((b, s, n), device=q.device, dtype=torch.float32)
    _prefill_score[(b, triton.cdiv(s, 64 // h), triton.cdiv(n, 128))](
        q,
        block_keys,
        out,
        S=s,
        N=n,
        D=d,
        H=h,
        QB=q.stride(0),
        QS=q.stride(1),
        QH=q.stride(2),
        KB=block_keys.stride(0),
        KN=block_keys.stride(1),
        BM=64,
        BN=128,
        num_warps=4,
        num_stages=1,
    )
    return out
