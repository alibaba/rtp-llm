"""Qwen4 two/three-token hashes with exact int64 and EOS reset semantics."""

import torch
import triton
import triton.language as tl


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
    # A preceding EOS restarts both histories. If the second preceding token
    # is EOS itself, its value already equals the required reset padding.
    before_previous = tl.where(previous == EOS, EOS, before_previous)
    two = (current * tl.load(MULTIPLIERS)) ^ (previous * tl.load(MULTIPLIERS + 1))
    three = two ^ (before_previous * tl.load(MULTIPLIERS + 2))
    mixed = tl.where(head[None, :] < 8, two[:, None], three[:, None])
    vocab = tl.load(VOCAB + head)
    remainder = mixed % vocab[None, :]
    remainder = tl.where(remainder < 0, remainder + vocab[None, :], remainder)
    values = remainder + tl.load(OFFSETS + head)[None, :]
    tl.store(
        OUT + row[:, None] * 16 + head[None, :], values, row[:, None] < BATCH * SEQ
    )


# Flat SM120 Decode layout adapted from SGLang (09a22d6e51d8).
@triton.jit
def _decode_ngram_ids(
    contexts_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_outputs,
    eos_token_id,
    NGRAM_SIZE: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = output_idx < num_outputs
    token_idx = output_idx // NGRAM_HEADS
    head_idx = output_idx % NGRAM_HEADS
    context_base = token_idx * NGRAM_SIZE

    token_0 = tl.load(contexts_ptr + context_base, mask=mask, other=0)
    token_1 = tl.load(contexts_ptr + context_base + 1, mask=mask, other=0)
    token_2 = tl.load(contexts_ptr + context_base + 2, mask=mask, other=0)
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)

    # Only the final position of each three-token context is materialized.
    previous_2 = tl.where(
        (token_0 == eos_token_id) | (token_1 == eos_token_id),
        eos_token_id,
        token_0,
    )
    mixed = (token_2 * multiplier_0) ^ (token_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx, mask=mask, other=1)
    offset = tl.load(offsets_ptr + head_idx, mask=mask, other=0)
    remainder = mixed % vocab_size
    remainder = tl.where(remainder < 0, remainder + vocab_size, remainder)
    tl.store(output_ptr + output_idx, remainder + offset, mask=mask)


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
        and torch.cuda.get_device_capability(history.device) == (12, 0)
    ):
        return None
    out = torch.empty(
        (history.shape[0], seq_len, 16), device=history.device, dtype=torch.int64
    )
    if (
        seq_len == 1
        and history.shape[1] == 3
        and history.is_contiguous()
        and history.shape[0] <= 16
    ):
        _decode_ngram_ids[(1,)](
            history,
            multipliers,
            vocab_sizes,
            offsets,
            out,
            out.numel(),
            eos_token_id,
            NGRAM_SIZE=3,
            HEADS_PER_NGRAM=8,
            NGRAM_HEADS=16,
            BLOCK_SIZE=256,
            num_warps=4,
        )
        return out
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
