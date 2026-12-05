"""Fused Triton kernel for :meth:`CompressorFP8.prepare_metadata`."""

from __future__ import annotations

from typing import Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit(
        do_not_specialize=[
            "N",
            "PR",
            "SEB",
            "STPB",
            "SMB",
            "KEB",
            "KMB",
            "RATIO",
            "TPB",
            "CPS",
            "CPR",
            "OTPB",
        ]
    )
    def _compressor_slot_mapping_kernel(
        pos_p,
        b_p,
        sbt_p,
        kbt_p,
        ss_p,
        cu_p,
        ssl_p,
        ksl_p,
        t2r_p,
        N,
        PR,
        SEB,
        STPB,
        SMB,
        HAS_KV: tl.constexpr,
        KEB,
        KMB,
        RATIO,
        TPB,
        CP: tl.constexpr,
        CPS,
        CPR,
        OTPB,
        BS: tl.constexpr,
    ):
        offs = tl.program_id(0) * BS + tl.arange(0, BS)
        mask = offs < N
        pos = tl.load(pos_p + offs, mask=mask, other=0).to(tl.int64)
        b = tl.load(b_p + offs, mask=mask, other=0).to(tl.int64)
        sb_raw = pos // STPB
        if CP:
            feb = SEB * CPS
            lo = pos % feb
            own = lo // SEB
            ibs = lo - own * SEB
        else:
            feb, own, ibs = SEB, tl.full((BS,), 0, tl.int64), pos % SEB
        sbid = tl.load(sbt_p + b * SMB + (sb_raw % SMB), mask=mask, other=0).to(
            tl.int64
        )
        sv = sbid > 0
        if CP:
            sv = sv & (own == CPR)
        se = (
            tl.load(ss_p + b, mask=mask, other=0).to(tl.int64)
            + tl.load(cu_p + b + 1, mask=mask, other=0).to(tl.int64)
            - tl.load(cu_p + b, mask=mask, other=0).to(tl.int64)
        )
        sv = sv & ((pos + feb) >= tl.minimum((sb_raw + 1) * STPB, se))
        tl.store(ssl_p + offs, tl.where(sv, sbid * SEB + ibs, -1), mask=mask)

        if HAS_KV:
            bnd = ((pos + 1) % RATIO) == 0
            if CP:
                ob = pos // OTPB
                kb_raw = (ob // CPS) * (OTPB // TPB) + (pos % OTPB) // TPB
                owned = (ob % CPS) == CPR
            else:
                kb_raw, owned = pos // TPB, tl.full((BS,), 1, tl.int1)
            safe_kb = tl.maximum(tl.minimum(kb_raw, KMB - 1), 0)
            kbid = tl.load(kbt_p + b * KMB + safe_kb, mask=mask, other=0).to(tl.int64)
            kslot = kbid * KEB + (pos % TPB) // RATIO
            kv_ok = bnd & owned & (kb_raw < KMB) & (kbid > 0 if CP else kbid >= 0)
            if PR > 0:
                kv_ok = kv_ok & (kslot < PR)
            tl.store(ksl_p + offs, tl.where(kv_ok, kslot, -1), mask=mask)
        else:
            tl.store(ksl_p + offs, tl.full((BS,), -1, tl.int64), mask=mask)
        tl.store(t2r_p + offs, b.to(tl.int32), mask=mask)


def fused_compressor_slot_mapping(
    positions: torch.Tensor,
    b_idx: torch.Tensor,
    state_bt: torch.Tensor,
    state_eb: int,
    kv_bt: Optional[torch.Tensor],
    kv_eb: int,
    ratio: int,
    seq_start_per_req: torch.Tensor,
    cu_seq_per_req: torch.Tensor,
    state_tokens_per_block: int,
    pool_rows: int = 0,
    *,
    kv_tokens_per_block: int = 0,
    cp_size: int = 1,
    cp_rank: int = 0,
    kv_owner_tokens_per_block: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(state_slots, kv_slots, token_to_req)`` in one fused Triton launch."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("triton unavailable")
    assert positions.dim() == 1 == b_idx.dim() and positions.shape == b_idx.shape
    assert positions.dtype == torch.int64 == b_idx.dtype
    N, dev = positions.shape[0], positions.device
    ss = torch.empty(N, dtype=torch.int64, device=dev)
    ks = torch.empty(N, dtype=torch.int64, device=dev)
    t2r = torch.empty(N, dtype=torch.int32, device=dev)
    if N == 0:
        return ss, ks, t2r
    has_kv = kv_bt is not None and kv_eb > 0
    if has_kv:
        if kv_bt.shape[0] != state_bt.shape[0]:
            raise RuntimeError(
                f"batch dim mismatch: {tuple(state_bt.shape)} vs {tuple(kv_bt.shape)}"
            )
        kmb, tpb, kbt_arg = (
            int(kv_bt.shape[1]),
            int(kv_tokens_per_block or (kv_eb * ratio)),
            kv_bt,
        )
    else:
        kmb, tpb, kbt_arg = 1, 1, state_bt
    assert (
        state_tokens_per_block > 0
        and seq_start_per_req.dim() == 1 == cu_seq_per_req.dim()
    )
    assert cu_seq_per_req.numel() == seq_start_per_req.numel() + 1
    assert 1 <= int(cp_size) and 0 <= int(cp_rank) < int(cp_size)
    cp_sh, otpb = int(cp_size) > 1, int(kv_owner_tokens_per_block or tpb)
    assert not (cp_sh and has_kv) or (otpb > 0 and otpb % tpb == 0)
    ptrs = (
        positions,
        b_idx,
        state_bt,
        kbt_arg,
        seq_start_per_req,
        cu_seq_per_req,
        ss,
        ks,
        t2r,
    )
    dims = (N, pool_rows, state_eb, state_tokens_per_block, int(state_bt.shape[1]))
    kcfg = (
        has_kv,
        max(1, kv_eb),
        kmb,
        max(1, ratio),
        tpb,
        cp_sh,
        int(cp_size),
        int(cp_rank),
        otpb,
        128,
    )
    fast_launch(
        _compressor_slot_mapping_kernel, ((N + 127) // 128,), *ptrs, *dims, *kcfg
    )
    return ss, ks, t2r
