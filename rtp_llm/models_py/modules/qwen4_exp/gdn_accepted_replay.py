"""Replay GDN operands into exclusively owned write banks after verification."""

import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from rtp_llm.models_py.triton_kernels.causal_conv1d.causal_conv1d import (
    causal_conv1d_update,
)
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_fwd,
    gated_delta_step,
)


@triton.jit
def _validate_banks(banks, accepted, errors, Q: tl.constexpr, POOL: tl.constexpr):
    row = tl.program_id(0)
    n = tl.load(accepted + row)
    read = tl.load(banks + row * 2)
    write = tl.load(banks + row * 2 + 1)
    bad_bank = (read <= 0) | (read >= POOL) | (write <= 0) | (write >= POOL) | (read == write)
    bad = (n < 0) | (n > Q) | ((n > 0) & bad_bank)
    tl.atomic_max(errors + row, 1, mask=bad, sem="relaxed")


@triton.jit
def _replay_ssm(
    keys, values, decays, betas, state, banks, accepted, errors,
    Q: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    STATE_PAGE: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, FAST_EXP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    n = tl.load(accepted + row)
    if n <= 0 or tl.load(errors + row) != 0:
        return
    read = tl.load(banks + row * 2).to(tl.int64)
    write = tl.load(banks + row * 2 + 1).to(tl.int64)
    x = tl.arange(0, BK)
    y = tl.program_id(2) * BV + tl.arange(0, BV)
    offset = head * V * K + y[:, None] * K + x[None, :]
    valid = (x[None, :] < K) & (y[:, None] < V)
    h = tl.load(state + read * STATE_PAGE + offset, valid, other=0).to(tl.float32)
    kh = head // (HV // H)
    for j in range(n):
        k = tl.load(keys + row * KB + j * KT + kh * KH + x, x < K, other=0).to(tl.float32)
        k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        v = tl.load(values + row * VB + j * VT + head * VH + y, y < V, other=0).to(tl.float32)
        g = tl.load(decays + (row * Q + j) * HV + head).to(tl.float32)
        beta = tl.load(betas + (row * Q + j) * HV + head).to(tl.float32)
        decay = tldevice.fast_expf(g) if FAST_EXP else tl.exp(g)
        h = gated_delta_step(h, k, v, decay, beta)
    tl.store(state + write * STATE_PAGE + offset, h, valid)


@triton.jit
def _replay_conv(
    raw, state, banks, accepted, errors,
    RAW_B: tl.constexpr, RAW_T: tl.constexpr, STATE_PAGE: tl.constexpr,
    HISTORY: tl.constexpr, CHANNELS: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n = tl.load(accepted + row)
    if n <= 0 or tl.load(errors + row) != 0:
        return
    read = tl.load(banks + row * 2).to(tl.int64)
    write = tl.load(banks + row * 2 + 1).to(tl.int64)
    lane = tl.program_id(1) * TILE + tl.arange(0, TILE)
    history = lane // CHANNELS
    channel = lane % CHANNELS
    start = history + n
    old = tl.load(state + read * STATE_PAGE + start * CHANNELS + channel,
                  (history < HISTORY) & (start < HISTORY), other=0)
    new = tl.load(raw + row * RAW_B + (start - HISTORY) * RAW_T + channel,
                  (history < HISTORY) & (start >= HISTORY), other=0)
    tl.store(state + write * STATE_PAGE + lane, tl.where(start < HISTORY, old, new), history < HISTORY)


def replay_accepted_gdn(k, v, decay, beta, raw_conv, ssm, conv, banks, accepted, row_errors):
    """Write the accepted KV prefix into pending banks. Reject/error leaves both banks intact.

    All operands belong to the verification invocation. The cache transaction
    owns publication of the pending banks after this stream completes.
    """
    batch, queries, k_heads, k_dim = k.shape
    _, _, v_heads, v_dim = v.shape
    pool, history, channels = conv.shape
    if (
        v.shape[:2] != (batch, queries)
        or min(k_heads, k_dim, v_dim, channels) <= 0
        or v_heads < k_heads
        or v_heads % k_heads
        or ssm.shape != (pool, v_heads, v_dim, k_dim)
        or raw_conv.shape != (batch, queries, channels)
        or decay.shape != (batch, queries, v_heads)
        or beta.shape != decay.shape
        or banks.shape != (batch, 2)
        or accepted.shape != (batch,)
        or row_errors.shape != (batch,)
    ):
        raise ValueError("invalid Qwen GDN verification replay geometry")
    if (
        any(t.device != k.device for t in (v, decay, beta, raw_conv, ssm, conv, banks, accepted, row_errors))
        or any(t.dtype != torch.int32 or not t.is_contiguous() for t in (banks, accepted, row_errors))
        or not decay.is_contiguous()
        or not beta.is_contiguous()
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or raw_conv.stride(-1) != 1
        or ssm.stride()[1:] != (v_dim * k_dim, k_dim, 1)
        or conv.stride()[1:] != (channels, 1)
        or history <= 0
        or queries <= 0
    ):
        raise ValueError("invalid GDN accepted replay device or tensor layout")
    if batch == 0:
        return
    _validate_banks[(batch,)](banks, accepted, row_errors, queries, pool)
    bk, bv = triton.next_power_of_2(k_dim), min(triton.next_power_of_2(v_dim), 8)
    _replay_ssm[(batch, v_heads, triton.cdiv(v_dim, bv))](
        k, v, decay, beta, ssm, banks, accepted, row_errors,
        queries, k_heads, v_heads, k_dim, v_dim,
        *k.stride()[:3], *v.stride()[:3], ssm.stride(0), bk, bv,
        os.getenv("FLA_USE_FAST_OPS", "0") == "1", num_warps=1,
    )
    _replay_conv[(batch, triton.cdiv(history * channels, 128))](
        raw_conv, conv, banks, accepted, row_errors,
        raw_conv.stride(0), raw_conv.stride(1), conv.stride(0), history, channels, 128,
    )


@dataclass(frozen=True)
class GdnVerifyOperands:
    key: torch.Tensor
    value: torch.Tensor
    decay: torch.Tensor
    beta: torch.Tensor
    raw: torch.Tensor
    ssm: torch.Tensor
    conv: torch.Tensor
    banks: torch.Tensor

    def replay(self, accepted: torch.Tensor, row_errors: torch.Tensor) -> None:
        # A graph bucket retains operands for all captured rows, including
        # padding. The accepted vector names only live leading rows.
        rows = accepted.numel()
        replay_accepted_gdn(
            self.key[:rows], self.value[:rows], self.decay[:rows], self.beta[:rows],
            self.raw[:rows], self.ssm, self.conv, self.banks[:rows], accepted, row_errors,
        )


def stage_gdn_verification(
    raw, decay, beta, conv_weights, ssm, conv, banks, live_lengths, row_errors, key_heads
):
    """Run target verify without writing either bank and retain operands for accepted replay."""
    batch, queries, channels = raw.shape
    _, value_heads, vdim, width = ssm.shape
    if (
        banks.shape != (batch, 2)
        or live_lengths.shape != (batch,)
        or row_errors.shape != (batch,)
        or any(t.dtype != torch.int32 or not t.is_contiguous() for t in (banks, live_lengths, row_errors))
        or any(t.device != raw.device for t in (decay, beta, conv_weights, ssm, conv, banks, live_lengths, row_errors))
        or channels != (2 * key_heads + value_heads) * width
        or width != vdim
        or conv.shape != (ssm.shape[0], conv_weights.shape[1] - 1, channels)
    ):
        raise ValueError("invalid Qwen GDN verification bank or operand geometry")
    read, write = banks.unbind(1)
    # A fake round participates in model collectives without a request ticket.
    live = (live_lengths > 0) & ~((read == -1) & (write == -1))
    valid = (read > 0) & (read < ssm.shape[0]) & (write > 0) & (write < ssm.shape[0]) & (read != write)
    row_errors.masked_fill_(live & ~valid & (row_errors == 0), 1)
    # Stride 1 and sequence length 2 select column 0 in both readers.
    # Padding and errored rows use length 0 and never dereference a bank.
    seed_lengths = (live & (row_errors == 0)).to(torch.int32) * 2
    converted_raw = raw.to(conv.dtype)
    projected = causal_conv1d_update(
        converted_raw.transpose(1, 2), conv.transpose(1, 2), conv_weights,
        activation="silu", block_map=banks, sequence_lengths=seed_lengths, read_only=True,
    ).transpose(1, 2).to(raw.dtype)
    q, k, v = projected.reshape(batch, queries, 2 * key_heads + value_heads, width).split(
        (key_heads, key_heads, value_heads), dim=2,
    )
    decay, beta = decay.contiguous(), beta.contiguous()
    out, _ = fused_recurrent_gated_delta_rule_fwd(
        q, k, v, decay, beta, width ** -0.5, ssm, block_map=banks,
        sequence_lengths=seed_lengths, use_qk_l2norm_in_kernel=True, read_only=True,
    )
    return out, GdnVerifyOperands(k, v, decay, beta, converted_raw, ssm, conv, banks)


def reduce_gdn_row_verdict(stages, rows: int):
    """Fold every verify stage's per-row error into one per-request verdict.

    A bad row leaves its own pending bank unpublished. Reducing to a scalar and
    raising would abort the valid siblings in the same batch, and on an EP rank
    whose every local row failed it would also skip the collectives the other
    ranks still enter.
    """
    verdicts = [errors[:rows] for _, errors in stages]
    if not verdicts:
        return None
    return torch.stack(verdicts).amax(dim=0).to(torch.int32)


def prepare_gdn_verdict(stages, accepted, rows: int, *, allocate, agree, reduce_max):
    """Replay locally, agree across TP, then reduce the verdict across TP.

    The agreement is the point of this helper. Local replay and verdict
    allocation can raise (an invalid bank, an allocation failure), and the
    per-row verdict MAX is a collective: a rank that threw and jumped ahead to
    the next collective would leave its peers waiting inside that MAX. So
    every rank reports its local preparation status first, and the MAX runs
    only when all of them succeeded.

    ``allocate(rows)`` builds the all-zero verdict for a rank with no verify
    stage, ``agree(local_ok)`` is the symmetric all-ranks status reduction
    (false if any rank failed), and ``reduce_max(verdict)`` is the per-row MAX
    across TP. Returns the agreed verdict.
    """
    local_error = None
    verdict = None
    try:
        for operands, errors in stages:
            operands.replay(accepted, errors[:rows])
        verdict = reduce_gdn_row_verdict(stages, rows)
        if verdict is None:
            verdict = allocate(rows)
    except BaseException as exc:  # noqa: BLE001 - re-raised after the agreement
        local_error = exc
    # Unconditional and identical on every rank, including the failed one.
    if not agree(local_error is None):
        if local_error is not None:
            raise local_error
        raise RuntimeError(
            "GDN accepted replay or verdict allocation failed on a peer TP rank"
        )
    if local_error is not None:
        raise local_error
    return reduce_max(verdict)
