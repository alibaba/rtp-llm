"""Fused persistent HC low-rank mix + inject gate for decode-size batches.

Replaces the fragmented quantized/unmerged GatedResidual._forward_normed chain
with one SM-resident Triton kernel using software grid barriers, matching
SGLang's persistent HC design while supporting both FP8 and BF16 mix weights on
SM120 and overlapping the 4-row inject projection onto idle Phase-1 CTAs.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_PERSISTENT_MIX_MAX_ROWS = 32
_COUNTERS_CACHE = {}
_SM_COUNT_CACHE = {}


def _sm_count(device: torch.device) -> int:
    if device not in _SM_COUNT_CACHE:
        _SM_COUNT_CACHE[device] = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
    return _SM_COUNT_CACHE[device]


def get_persistent_counters(device: torch.device) -> torch.Tensor:
    """Return per-device zeroed 3-int barrier counters (pre-allocated before capture)."""
    if device not in _COUNTERS_CACHE:
        _COUNTERS_CACHE[device] = torch.zeros(3, dtype=torch.int32, device=device)
    return _COUNTERS_CACHE[device]


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    scale_down_ptr,
    w_up_ptr,
    scale_up_ptr,
    w_inj_ptr,
    t_partial_ptr,
    t_raw_ptr,
    inj_partial_ptr,
    out_ptr,
    inj_out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    IS_DOWN_FP8: tl.constexpr,
    IS_UP_FP8: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    inv_hc = inv_hc.to(tl.float32)
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    # Phase 1: deterministic split-K mix_down + inject projections into partial buffers.
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    total_tiles = n_blocks * SPLIT_K
    for tile in range(pid, total_tiles, num_ctas):
        nb = tile % n_blocks
        sp = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        mask_n = n < LOWRANK
        acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for kc in range(sp, k_chunks, SPLIT_K):
            k = kc * BLOCK_K + offs_k
            xt = tl.load(
                x_ptr + offs_m[:, None] * K + k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            if IS_DOWN_FP8:
                w = (
                    tl.load(
                        w_down_ptr.to(tl.pointer_type(tl.uint8))
                        + n[:, None] * K
                        + k[None, :],
                        mask=mask_n[:, None],
                        other=0,
                    )
                    .to(tl.float8e4nv, bitcast=True)
                    .to(x_ptr.dtype.element_ty)
                )
            else:
                w = tl.load(
                    w_down_ptr + n[:, None] * K + k[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
            acc = tl.dot(xt, tl.trans(w), acc)
        tl.store(
            t_partial_ptr
            + sp * (ROWS * LOWRANK)
            + offs_m[:, None] * LOWRANK
            + n[None, :],
            acc,
            mask=mask_n[None, :],
        )

    if HAS_INJECT:
        # Rotate start pid past total_tiles % num_ctas so CTAs with 1 fewer down tile handle inject.
        start_pid = total_tiles % num_ctas
        inj_pid = (pid - start_pid + num_ctas) % num_ctas
        offs_h16 = tl.arange(0, 16)
        mask_h16 = offs_h16 < HC
        for sp_inj in range(inj_pid, SPLIT_K, num_ctas):
            iacc = tl.zeros((ROWS, 16), dtype=tl.float32)
            for kc in range(sp_inj, k_chunks, SPLIT_K):
                k = kc * BLOCK_K + offs_k
                xt = tl.load(
                    x_ptr + offs_m[:, None] * K + k[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                )
                wi = tl.load(
                    w_inj_ptr + offs_h16[:, None] * K + k[None, :],
                    mask=mask_h16[:, None],
                    other=0.0,
                )
                iacc = tl.dot(xt, tl.trans(wi), iacc)
            tl.store(
                inj_partial_ptr
                + sp_inj * (ROWS * 16)
                + offs_m[:, None] * 16
                + offs_h16[None, :],
                iacc,
                mask=mask_h16[None, :],
            )
    _grid_barrier(counters_ptr + 0, num_ctas)

    # Phase 1.5: deterministic fixed-order split-K reduction + inject gate store.
    for nb in range(pid, n_blocks, num_ctas):
        n = nb * BLOCK_N + offs_n
        mask_n = n < LOWRANK
        acc_red = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for sp_red in tl.static_range(SPLIT_K):
            acc_red += tl.load(
                t_partial_ptr
                + sp_red * (ROWS * LOWRANK)
                + offs_m[:, None] * LOWRANK
                + n[None, :],
                mask=mask_n[None, :],
                other=0.0,
            )
        tl.store(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc_red,
            mask=mask_n[None, :],
        )

    if HAS_INJECT and pid == (n_blocks % num_ctas):
        offs_h = tl.arange(0, HC)
        inj_logits = tl.zeros((ROWS, HC), dtype=tl.float32)
        for sp_inj_red in tl.static_range(SPLIT_K):
            inj_logits += tl.load(
                inj_partial_ptr
                + sp_inj_red * (ROWS * 16)
                + offs_m[:, None] * 16
                + offs_h[None, :]
            )
        inj_gate = (2.0 * tl.sigmoid(inj_logits * inv_hc)).to(out_ptr.dtype.element_ty)
        tl.store(
            inj_out_ptr + offs_m[:, None] * HC + offs_h[None, :],
            inj_gate,
            mask=mask_m[:, None],
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    # Phase 2: mix_up + sigmoid*normed + 4-branch mean.
    scale_d = tl.load(scale_down_ptr).to(tl.float32) if IS_DOWN_FP8 else 1.0
    scale_u = tl.load(scale_up_ptr).to(tl.float32) if IS_UP_FP8 else 1.0

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * (scale_d * inv_hc)
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            if IS_UP_FP8:
                w = (
                    tl.load(
                        w_up_ptr.to(tl.pointer_type(tl.uint8))
                        + gj_flat[:, None] * LOWRANK
                        + r[None, :],
                        mask=mask_gj[:, None] & mask_r[None, :],
                        other=0,
                    )
                    .to(tl.float8e4nv, bitcast=True)
                    .to(x_ptr.dtype.element_ty)
                )
            else:
                w = tl.load(
                    w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                    mask=mask_gj[:, None] & mask_r[None, :],
                    other=0.0,
                )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc * scale_u, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    # Phase 3: last CTA resets barrier counters with GPU-scope release before next replay.
    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.atomic_xchg(counters_ptr + 0, 0, sem="release", scope="gpu")
        tl.atomic_xchg(counters_ptr + 1, 0, sem="release", scope="gpu")
        tl.atomic_xchg(counters_ptr + 2, 0, sem="release", scope="gpu")


def _valid_weight(w: Optional[torch.Tensor], expected_dtype: torch.dtype) -> bool:
    return (
        w is not None
        and w.is_cuda
        and w.dtype == expected_dtype
        and w.is_contiguous()
        and not w.requires_grad
    )


def can_use_persistent_hc_mix(
    normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_mult: int,
    *,
    scale_down: Optional[torch.Tensor] = None,
    scale_up: Optional[torch.Tensor] = None,
    w_inj: Optional[torch.Tensor] = None,
) -> bool:
    if (
        not normed.is_cuda
        or torch.version.hip is not None
        or torch.are_deterministic_algorithms_enabled()
        or hc_mult != 4
        or normed.ndim < 2
        or normed.dtype != torch.bfloat16
        or not normed.is_contiguous()
        or normed.requires_grad
    ):
        return False
    hc_hidden = normed.shape[-1]
    if hc_hidden % hc_mult != 0:
        return False
    hs = hc_hidden // hc_mult
    rows = normed.numel() // hc_hidden
    if not (1 <= rows <= _PERSISTENT_MIX_MAX_ROWS):
        return False
    if hc_hidden % 256 != 0 or hs % 32 != 0:
        return False
    if w_down.ndim != 2 or w_down.shape[1] != hc_hidden:
        return False
    lowrank = w_down.shape[0]
    if lowrank % 64 != 0 or tuple(w_up.shape) != (hc_hidden, lowrank):
        return False
    if scale_down is None:
        if not _valid_weight(w_down, torch.bfloat16):
            return False
    else:
        if (
            not _valid_weight(w_down, torch.float8_e4m3fn)
            or not scale_down.is_cuda
            or scale_down.dtype != torch.float32
            or scale_down.numel() != 1
        ):
            return False
    if scale_up is None:
        if not _valid_weight(w_up, torch.bfloat16):
            return False
    else:
        if (
            not _valid_weight(w_up, torch.float8_e4m3fn)
            or not scale_up.is_cuda
            or scale_up.dtype != torch.float32
            or scale_up.numel() != 1
        ):
            return False
    if w_inj is not None:
        if tuple(w_inj.shape) != (hc_mult, hc_hidden) or not _valid_weight(
            w_inj, torch.bfloat16
        ):
            return False
    return True


def try_persistent_hc_mix(
    normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_mult: int,
    *,
    scale_down: Optional[torch.Tensor] = None,
    scale_up: Optional[torch.Tensor] = None,
    w_inj: Optional[torch.Tensor] = None,
    counters: Optional[torch.Tensor] = None,
    validated: bool = False,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if not validated and not can_use_persistent_hc_mix(
        normed,
        w_down,
        w_up,
        hc_mult,
        scale_down=scale_down,
        scale_up=scale_up,
        w_inj=w_inj,
    ):
        return None
    device = normed.device
    if counters is None or counters.device != device:
        if torch.cuda.is_current_stream_capturing():
            return None
        counters = get_persistent_counters(device)

    orig_prefix = normed.shape[:-1]
    hc_hidden = normed.shape[-1]
    hs = hc_hidden // hc_mult
    rows = normed.numel() // hc_hidden
    rows_pad = 16 if rows <= 16 else 32
    lowrank = w_down.shape[0]
    normed_2d = normed.reshape(rows, hc_hidden)

    num_ctas = _sm_count(device)
    split_k = min(16, hc_hidden // 256)
    t_partial = torch.empty(
        (split_k, rows_pad, lowrank), dtype=torch.float32, device=device
    )
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    has_inject = w_inj is not None
    if has_inject:
        # 16 columns required for tl.dot minimum N dimension.
        inj_partial = torch.empty(
            (split_k, rows_pad, 16), dtype=torch.float32, device=device
        )
        inj_out = torch.empty((rows, hc_mult), dtype=normed.dtype, device=device)
    else:
        inj_partial = t_partial
        inj_out = normed_2d
    out = torch.empty((rows, hs), dtype=normed.dtype, device=device)

    _hc_mix_persistent_kernel[(num_ctas,)](
        normed_2d,
        w_down,
        scale_down if scale_down is not None else normed_2d,
        w_up,
        scale_up if scale_up is not None else normed_2d,
        w_inj if w_inj is not None else normed_2d,
        t_partial,
        t_raw,
        inj_partial,
        out,
        inj_out,
        counters,
        hc_hidden,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc_mult,
        IS_DOWN_FP8=scale_down is not None,
        IS_UP_FP8=scale_up is not None,
        HAS_INJECT=has_inject,
        SPLIT_K=split_k,
        ROWS=rows_pad,
        HC=hc_mult,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=4,
    )
    out_reshaped = out.reshape(*orig_prefix, hs)
    inj_reshaped = inj_out.reshape(*orig_prefix, hc_mult) if has_inject else None
    return out_reshaped, inj_reshaped
