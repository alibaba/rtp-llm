"""Qwen4 two/three-token hashes with exact int64 and EOS reset semantics."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hash_two_three(current, previous, oldest, head, vocab, offset, multipliers, EOS: tl.constexpr):
    oldest = tl.where(previous == EOS, EOS, oldest)
    two = (current * tl.load(multipliers)) ^ (previous * tl.load(multipliers + 1))
    three = two ^ (oldest * tl.load(multipliers + 2))
    mixed = tl.where(head < 8, two, three)
    remainder = mixed % vocab
    return tl.where(remainder < 0, remainder + vocab, remainder) + offset


@triton.jit(do_not_specialize=["BATCH", "SEQ", "TOTAL", "HISTORY_STRIDE"])
def _hash_ngram_ids(
    HISTORY,
    VOCAB,
    OFFSETS,
    MULTIPLIERS,
    OUT,
    BATCH,
    SEQ,
    TOTAL,
    HISTORY_STRIDE,
    EOS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.arange(0, 16)
    batch = row // SEQ
    position = TOTAL - SEQ + row % SEQ
    current = tl.load(
        HISTORY + batch * HISTORY_STRIDE + position, row < BATCH * SEQ, other=EOS
    )
    previous = tl.load(
        HISTORY + batch * HISTORY_STRIDE + position - 1,
        (row < BATCH * SEQ) & (position >= 1),
        other=EOS,
    )
    before_previous = tl.load(
        HISTORY + batch * HISTORY_STRIDE + position - 2,
        (row < BATCH * SEQ) & (position >= 2),
        other=EOS,
    )
    values = _hash_two_three(
        current[:, None], previous[:, None], before_previous[:, None],
        head[None, :], tl.load(VOCAB + head)[None, :],
        tl.load(OFFSETS + head)[None, :], MULTIPLIERS, EOS,
    )
    tl.store(
        OUT + row[:, None] * 16 + head[None, :], values, row[:, None] < BATCH * SEQ
    )


def try_hashed_ngram_ids(
    history,
    seq_len,
    vocab_sizes,
    offsets,
    multipliers,
    *,
    ngram_size,
    heads_per_ngram,
    eos_token_id,
):
    if not (
        history.is_cuda
        and torch.version.hip is None
        and history.dtype == torch.int64
        and history.ndim == 2
        and history.shape[0] > 0
        and history.stride(0) > 0
        and history.stride(1) == 1
        and isinstance(seq_len, int)
        and 0 < seq_len <= history.shape[1]
        and ngram_size == 3
        and heads_per_ngram == 8
        and vocab_sizes.shape == offsets.shape == (16,)
        and multipliers.shape == (3,)
        and all(
            t.device == history.device and t.dtype == torch.int64 and t.is_contiguous()
            for t in (vocab_sizes, offsets, multipliers)
        )
        and torch.cuda.get_device_capability(history.device) in ((9, 0), (12, 0))
    ):
        return None
    out = torch.empty(
        (history.shape[0], seq_len, 16), device=history.device, dtype=torch.int64
    )
    _hash_ngram_ids[(triton.cdiv(history.shape[0] * seq_len, 64),)](
        history,
        vocab_sizes,
        offsets,
        multipliers,
        out,
        BATCH=history.shape[0],
        SEQ=seq_len,
        TOTAL=history.shape[1],
        HISTORY_STRIDE=history.stride(0),
        EOS=eos_token_id,
        BLOCK=64,
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=["NUM_ROWS", "WINDOW_STRIDE"])
def _hash_engram_windows(
    WINDOWS,
    VOCAB,
    OFFSETS,
    MULTIPLIERS,
    OUT,
    NUM_ROWS,
    WINDOW_STRIDE,
    EOS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    head = tl.arange(0, 16)
    valid = row < NUM_ROWS
    base = WINDOWS + row * WINDOW_STRIDE
    raw0 = tl.load(base + 0, valid, other=-1).to(tl.int64)
    raw1 = tl.load(base + 1, valid, other=-1).to(tl.int64)
    raw2 = tl.load(base + 2, valid, other=-1).to(tl.int64)
    current = tl.where(raw0 < 0, EOS, raw0)
    previous = tl.where(raw1 < 0, EOS, raw1)
    oldest = tl.where(raw2 < 0, EOS, raw2)
    values = _hash_two_three(
        current[:, None],
        previous[:, None],
        oldest[:, None],
        head[None, :],
        tl.load(VOCAB + head)[None, :],
        tl.load(OFFSETS + head)[None, :],
        MULTIPLIERS,
        EOS,
    )
    tl.store(
        OUT + row[:, None] * 16 + head[None, :],
        values,
        valid[:, None],
    )


def try_hashed_engram_windows(
    windows,
    vocab_sizes,
    offsets,
    multipliers,
    *,
    ngram_size,
    heads_per_ngram,
    eos_token_id,
):
    """Hash packed [N, >=3] engram_token_windows ([t, t-1, t-2, ...], -1 -> EOS)."""
    if not (
        windows.is_cuda
        and torch.version.hip is None
        and windows.dtype in (torch.int32, torch.int64)
        and windows.ndim == 2
        and windows.shape[0] > 0
        and windows.shape[1] >= 3
        and windows.stride(0) > 0
        and windows.stride(1) == 1
        and ngram_size == 3
        and heads_per_ngram == 8
        and vocab_sizes.shape == offsets.shape == (16,)
        and multipliers.shape == (3,)
        and all(
            t.device == windows.device and t.dtype == torch.int64 and t.is_contiguous()
            for t in (vocab_sizes, offsets, multipliers)
        )
        and torch.cuda.get_device_capability(windows.device) in ((9, 0), (12, 0))
    ):
        return None
    num_rows = int(windows.shape[0])
    out = torch.empty((num_rows, 16), device=windows.device, dtype=torch.int64)
    _hash_engram_windows[(triton.cdiv(num_rows, 64),)](
        windows,
        vocab_sizes,
        offsets,
        multipliers,
        out,
        NUM_ROWS=num_rows,
        WINDOW_STRIDE=windows.stride(0),
        EOS=eos_token_id,
        BLOCK=64,
        num_warps=4,
    )
    return out
