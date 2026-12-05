# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Vendored from flashinfer-ai/flashinfer PR #4266 at 629147317d4149a12e53bcef27808bac380c283f.
# With FlashInfer #7443 (854a896b3f) applied.
"""Blackwell low-M BF16/FP16 GEMM with an in-kernel cluster split-K reduction.

Each cluster rank accumulates an exact K slice in FP32. Peers publish partials
to rank 0 through DSMEM; rank 0 reduces, casts, and stores once. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N and kernel-N carries public M.
"""

from __future__ import annotations

import dataclasses
import logging

import cuda.bindings.driver as _cuda
from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path
setup_cutlass_import_path()
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = 227 * 1024

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N tile sizes; kernel-N carries public M, which the grid tiles.
_SUPPORTED_MMA_N = (8, 16, 32, 64)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 8, 16)

#: Default bound on public M for this low-M policy; callers may raise it with ``max_m``.
_MAX_M = 64

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds.
_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 12


@dataclasses.dataclass(frozen=True, slots=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


_RMSNORM_SMEM_ALIGN_BYTES = 128
_RMSNORM_MAX_ROWS = 64


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
    *,
    has_rmsnorm: bool = False,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES

    if tactic.split_k > 1:
        cursor = (
            _align_up(
                _align_up(cursor, _MAILBOX_ALIGN_BYTES)
                + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
                _MBARRIER_BYTES,
            )
            + _MBARRIER_BYTES
        )

    if has_rmsnorm:
        cursor = _align_up(cursor, _RMSNORM_SMEM_ALIGN_BYTES)
        cursor += _RMSNORM_MAX_ROWS * _FP32_BYTES
        cursor = _align_up(cursor, _MBARRIER_BYTES)
        cursor += 2 * _MBARRIER_BYTES
        if tactic.split_k > 1:
            cursor = _align_up(cursor, _RMSNORM_SMEM_ALIGN_BYTES)
            cursor += (tactic.split_k - 1) * _RMSNORM_MAX_ROWS * _FP32_BYTES
            cursor = _align_up(cursor, _MBARRIER_BYTES)
            cursor += _MBARRIER_BYTES

    return cursor


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
    *,
    has_rmsnorm: bool = False,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages, has_rmsnorm=has_rmsnorm) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
    max_m: int = _MAX_M,
    has_rmsnorm: bool = False,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], "
            f"got {tactic.ab_stages}"
        )
    if not 1 <= m <= max_m:
        raise ValueError(f"this low-M policy requires 1 <= M <= {max_m}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K or (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across "
            f"split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages, has_rmsnorm=has_rmsnorm)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity, has_rmsnorm=has_rmsnorm)}"
        )


def default_tactic(m: int, n: int, k: int) -> SplitKTactic:
    """Choose the default occupancy-oriented tactic.

    The rules are tuned for M <= 32; a larger-M caller passes its own tactic.
    """
    if n <= 512:
        mma_m = 64
        mma_n = 16 if n == 512 and m > 24 else 8
        requested_split = 4
    else:
        mma_n = 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 64
        if n <= 3072:
            mma_m = 128 if m <= 16 else 64
            requested_split = 4 if m <= 16 else 2
        elif n < 8192:
            mma_m = 64
            requested_split = 2
        else:
            mma_m = 128 if k <= 1024 and m <= 24 else 64
            requested_split = 1

    if k <= 4 * _CTA_K:
        requested_split = 1
    split_k = next(
        split_k
        for split_k in reversed(_SUPPORTED_SPLIT_K)
        if split_k <= requested_split and (k // _CTA_K) % split_k == 0
    )
    tactic = SplitKTactic(mma_m, mma_n, split_k, _MIN_AB_STAGES)
    max_stages = _max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES)
    tactic = dataclasses.replace(
        tactic,
        ab_stages=(
            _MIN_AB_STAGES
            if k <= 2 * _CTA_K and m > 8
            else min(max_stages, 6)
            if k <= 4 * _CTA_K
            else max_stages
        ),
    )
    validate_tactic(tactic, m, n, k)
    return tactic


__all__ = [
    "SplitKTactic",
    "can_run_splitk_bf16",
    "can_run_splitk_fp32",
    "default_tactic",
    "prepare_splitk_bf16_mm",
    "prepare_splitk_bf16_mm_fp32",
    "run_splitk_bf16_mm",
    "run_splitk_bf16_mm_fp32",
    "run_splitk_dense",
    "warmup_splitk_bf16_for_weight",
    "warmup_splitk_fp32_for_weight",
]


@dsl_user_op
def _map_shared_rank(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(
                smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(
                mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_ptr: cute.Pointer,
    phase: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """``cute.arch.mbarrier_wait`` with ``.acquire.cluster`` semantics.

    The peers' ``st.async`` complete-tx operations release at cluster scope; the
    default ``.acquire.cta`` wait does not synchronize with other CTAs' threads.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "P1, [$0], $1, 10000000;\n\t"
        "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around an mbarrier hand-off of
    tcgen05 work (PTX ISA canonical tcgen05 synchronization patterns)."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0



@dsl_user_op
def _load_smem_bf16x8_sum_sq(
    smem_addr: Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Load 8 BF16 values (16B) from SMEM and return their FP32 sum of squares."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [smem_addr.ir_value(loc=loc, ip=ip)],
            (
                "{"
                ".reg .b32 v0, v1, v2, v3, t0, t1, t2, t3, t4, t5, t6, t7;"
                ".reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, a0, a1, a2, a3;"
                "ld.shared.v4.b32 {v0, v1, v2, v3}, [$1];"
                "shl.b32 t0, v0, 16; and.b32 t1, v0, 0xffff0000;"
                "shl.b32 t2, v1, 16; and.b32 t3, v1, 0xffff0000;"
                "shl.b32 t4, v2, 16; and.b32 t5, v2, 0xffff0000;"
                "shl.b32 t6, v3, 16; and.b32 t7, v3, 0xffff0000;"
                "mov.b32 f0, t0; mov.b32 f1, t1;"
                "mov.b32 f2, t2; mov.b32 f3, t3;"
                "mov.b32 f4, t4; mov.b32 f5, t5;"
                "mov.b32 f6, t6; mov.b32 f7, t7;"
                "mul.f32 a0, f0, f0; mul.f32 a1, f1, f1;"
                "mul.f32 a2, f2, f2; mul.f32 a3, f3, f3;"
                "fma.rn.f32 a0, f4, f4, a0; fma.rn.f32 a1, f5, f5, a1;"
                "fma.rn.f32 a2, f6, f6, a2; fma.rn.f32 a3, f7, f7, a3;"
                "add.f32 a0, a0, a1; add.f32 a2, a2, a3;"
                "add.f32 $0, a0, a2;"
                "}"
            ),
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )

class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        rms_eps: float | None = None,
    ) -> None:
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias
        self.has_rmsnorm = rms_eps is not None
        self.rms_eps = float(rms_eps) if rms_eps is not None else 0.0

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(
                f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                f"{values_per_thread} "
                "values per epilogue thread; remote stores require a multiple of 4"
            )
        self.mailbox_elements = (
            (tactic.split_k - 1) * self.epilog_threads * values_per_thread
        )
        self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES
        self.smem_bytes = _align_up(
            _smem_bytes(tactic, tactic.ab_stages, has_rmsnorm=self.has_rmsnorm),
            1024,
        )

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if cutlass.const_expr(self.has_rmsnorm):
            sInvRms = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(_RMSNORM_MAX_ROWS),
                alignment=_RMSNORM_SMEM_ALIGN_BYTES,
            )
            bar_rmsnorm = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
            bar_rms_local = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
            if cutlass.const_expr(self.split_k > 1):
                sRmsMailbox = cute_ext.allocate(
                    cutlass.Float32,
                    cute.AddressSpace.smem,
                    cute.make_layout((self.split_k - 1) * _RMSNORM_MAX_ROWS),
                    alignment=_RMSNORM_SMEM_ALIGN_BYTES,
                )
                bar_rmsnorm_reduce = cute_ext.allocate(
                    cutlass.Int64,
                    cute.AddressSpace.smem,
                    cute.make_layout(1),
                    alignment=_MBARRIER_BYTES,
                ).iterator
            else:
                sRmsMailbox = sInvRms
                bar_rmsnorm_reduce = bar_rmsnorm
        else:
            sInvRms = mailbox
            bar_rmsnorm = bar_mma_epilog
            bar_rms_local = bar_mma_epilog
            sRmsMailbox = mailbox
            bar_rmsnorm_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                empty_count = 5 if cutlass.const_expr(self.has_rmsnorm) else 1
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, empty_count)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)
                if cutlass.const_expr(self.has_rmsnorm):
                    cute.arch.mbarrier_init(bar_rmsnorm, 1)
                    cute.arch.mbarrier_init(bar_rms_local, 4)
                    if cutlass.const_expr(self.split_k > 1):
                        cute.arch.mbarrier_init(bar_rmsnorm_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 is unused; warps 4-7 run 4-warp parallel SMEM RMSNorm (if enabled) then epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            epi_tid = cute.arch.thread_idx()[0] - 128
            if cutlass.const_expr(self.has_rmsnorm):
                self.rmsnorm_warp(
                    bar_full,
                    bar_empty,
                    bar_rms_local,
                    bar_rmsnorm,
                    sB,
                    sInvRms,
                    sRmsMailbox,
                    bar_rmsnorm_reduce,
                    epi_tid,
                    split_rank,
                    cute.size(mA, mode=[1]),
                    k_tile_count,
                )
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                sInvRms,
                bar_rmsnorm,
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        # The release arrival must land in phase 1. Made while phase 0 is still
        # open, it counts toward phase 0, and the parity-1 wait can then pass
        # before the epilogue has read TMEM.
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def rmsnorm_warp(
        self,
        bar_full,
        bar_empty,
        bar_rms_local,
        bar_rmsnorm,
        sB: cute.Tensor,
        sInvRms,
        sRmsMailbox,
        bar_rmsnorm_reduce,
        epi_tid: cutlass.Int32,
        split_rank: cutlass.Int32,
        k_total: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        """4-warp parallel SMEM RMSNorm across epilogue warps 4..7 (0 extra L2/HBM reads)."""
        epi_warp = epi_tid >> 5  # 0..3
        lane = epi_tid & 31
        sub_row = lane >> 4  # 0 or 1: two rows processed in parallel per warp
        vec_idx = lane & 15  # 0..15: 16 x 16B = 128 BF16 elements per row per K-tile
        k_half = vec_idx >> 3  # 0 (cols 0..63) or 1 (cols 64..127)
        vec_in_atom = vec_idx & 7
        rows_per_warp = cutlass.const_expr(self.cta_n // 4)
        pairs_per_warp = cutlass.const_expr(rows_per_warp // 2)
        row_base = epi_warp * rows_per_warp
        sb_base = sB.iterator.toint()
        stage_stride_bytes = cutlass.const_expr(self.cta_n * self.cta_k * _AB_ELEMENT_BYTES)
        khalf_stride_bytes = cutlass.const_expr(self.cta_n * 128)
        lane_fixed_off = (
            k_half * khalf_stride_bytes + (row_base + sub_row) * 128 + vec_in_atom * 16
        )

        rSumSq = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.rmem,
            cute.make_layout(pairs_per_warp),
            alignment=16,
        )
        for p in cutlass.range_constexpr(pairs_per_warp):
            rSumSq[p] = cutlass.Float32(0.0)

        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            stage_addr = sb_base + stage * stage_stride_bytes + lane_fixed_off
            for p in cutlass.range_constexpr(pairs_per_warp):
                rSumSq[p] = rSumSq[p] + _load_smem_bf16x8_sum_sq(
                    stage_addr + cutlass.const_expr(p * 2 * 128)
                )
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bar_empty + stage)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        inv_k = cutlass.Float32(1.0) / cutlass.Float32(k_total)
        eps_f32 = cutlass.Float32(self.rms_eps)
        for p in cutlass.range_constexpr(pairs_per_warp):
            val = rSumSq[p]
            val = val + cute.arch.shuffle_sync_bfly(val, offset=8)
            val = val + cute.arch.shuffle_sync_bfly(val, offset=4)
            val = val + cute.arch.shuffle_sync_bfly(val, offset=2)
            val = val + cute.arch.shuffle_sync_bfly(val, offset=1)
            if vec_idx == 0:
                if cutlass.const_expr(self.split_k == 1):
                    sInvRms[row_base + p * 2 + sub_row] = cute.math.rsqrt(
                        val * inv_k + eps_f32
                    )
                else:
                    sInvRms[row_base + p * 2 + sub_row] = val
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(bar_rms_local)
        cute.arch.mbarrier_wait(bar_rms_local, 0)

        if cutlass.const_expr(self.split_k == 1):
            if epi_warp == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(bar_rmsnorm)
        else:
            # Warp 4 exchanges cta_n partial sum_sq floats across cluster ranks to OWNER_RANK via DSMEM.
            if epi_warp == 0:
                if split_rank != OWNER_RANK:
                    num_v4 = cutlass.const_expr(self.cta_n // 4)
                    if lane < num_v4:
                        base = lane * 4
                        _store_shared_remote_v4(
                            sInvRms[base],
                            sInvRms[base + 1],
                            sInvRms[base + 2],
                            sInvRms[base + 3],
                            sRmsMailbox.iterator
                            + (split_rank - Int32(1)) * self.cta_n
                            + base,
                            bar_rmsnorm_reduce,
                            Int32(OWNER_RANK),
                        )
                else:
                    expected_rms_bytes = cutlass.const_expr(
                        (self.split_k - 1) * self.cta_n * _FP32_BYTES
                    )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_rmsnorm_reduce, expected_rms_bytes
                        )
                    _mbarrier_wait_acquire_cluster(bar_rmsnorm_reduce, Int32(0))
                    iters = cutlass.const_expr((self.cta_n + 31) // 32)
                    for it in cutlass.range_constexpr(iters):
                        row_idx = it * 32 + lane
                        if row_idx < self.cta_n:
                            total = sInvRms[row_idx]
                            for peer in cutlass.range_constexpr(self.split_k - 1):
                                total = total + sRmsMailbox[peer * self.cta_n + row_idx]
                            sInvRms[row_idx] = cute.math.rsqrt(total * inv_k + eps_f32)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_rmsnorm)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        sInvRms,
        bar_rmsnorm,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        if cutlass.const_expr(self.has_bias):
            bias_dtype = gBias_tile.element_type
            rBias = cute_ext.allocate(
                bias_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rBiasAcc = cute_ext.allocate(
                self.acc_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            if split_rank == OWNER_RANK:
                cute.arch.mbarrier_wait(bar_tma_epilog, 0)
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )
                rBiasAcc.store(rBias.load().to(self.acc_dtype))

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials; only rank 0 reduces and stores.
        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(
                self.epilog_threads * values_per_thread
            )
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + epi_tid * values_per_thread
                        + value_idx,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer
                                + epi_tid * values_per_thread
                                + value_idx
                            ]
                        )

        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.has_rmsnorm):
                cute.arch.mbarrier_wait(bar_rmsnorm, 0)
                cD = cute.make_identity_tensor((self.cta_m, self.cta_n))
                tDcD = thr_t2r.partition_D(cD)
                for value_idx in cutlass.range_constexpr(cute.size(rmem_layout)):
                    m_local = tDcD[value_idx][1]
                    rAcc[value_idx] = rAcc[value_idx] * sInvRms[m_local]
            if cutlass.const_expr(self.has_bias):
                rAcc.store(rAcc.load() + rBiasAcc.load())
            rD.store(rAcc.load().to(c_dtype))
            # Preserve TMEM coordinates; the copy predicates output tails.
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

        # The reduction mbarrier covers remote stores; no cluster barrier needed.


import torch as _torch

_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        stream,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    stream: _cuda.CUstream,
):
    c_swapped = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c_swapped,
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _detect_leading_dim(tensor: _torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: _torch.dtype, leading_dim: int
) -> _torch.Tensor:
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [
        leading_dim
    ]
    return _torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device="cuda"
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    out_dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
):
    m, n, k, batch = 64, 8, _CTA_K, 1
    tensors = tuple(
        _from_dlpack_dynamic(
            _make_layout_tensor(shape, dt, leading_dim), leading_dim
        )
        for shape, dt, leading_dim in zip(
            ((batch, n, k), (batch, k, m), (batch, n, m)),
            (dtype, dtype, out_dtype),
            (a_leading, b_leading, c_leading),
            strict=True,
        )
    )
    if not has_bias:
        return (*tensors, None)
    return (
        *tensors,
        _from_dlpack_dynamic(
            _torch.empty((n,), dtype=dtype, device="cuda").as_strided(
                size=(batch, n, m), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
    )


def _to_cute_swap(a, b, out, bias):
    a_swap = b.unsqueeze(0).transpose(-2, -1)
    b_swap = a.unsqueeze(0).transpose(-2, -1)
    c_swap = out.unsqueeze(0).transpose(-2, -1)
    leading_dims = tuple(
        _detect_leading_dim(tensor) for tensor in (a_swap, b_swap, c_swap)
    )
    cute_tensors = tuple(
        _from_dlpack_dynamic(tensor, leading_dim)
        for tensor, leading_dim in zip(
            (a_swap, b_swap, c_swap), leading_dims, strict=True
        )
    )
    if bias is None:
        return (*cute_tensors, None, leading_dims)
    return (
        *cute_tensors,
        _from_dlpack_dynamic(
            bias.as_strided(
                size=(1, c_swap.shape[1], c_swap.shape[2]), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
        leading_dims,
    )


# Tactic hashes all compile-time tile, split, and stage fields.
_SPLITK_COMPILE_CACHE: dict = {}


def _compile_cache_key(
    dtype,
    out_dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    rms_eps: float | None = None,
):
    return (
        dtype,
        out_dtype,
        tactic,
        use_pdl,
        has_bias,
        *leading_dims,
        None if rms_eps is None else float(rms_eps),
    )


def _get_compiled_splitk_kernel(
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    out_dtype=None,
    rms_eps: float | None = None,
):
    if out_dtype is None:
        out_dtype = dtype
    key = _compile_cache_key(
        dtype, out_dtype, tactic, use_pdl, has_bias, leading_dims, rms_eps
    )
    cached = _SPLITK_COMPILE_CACHE.get(key)
    if cached is not None:
        return cached

    if dtype not in _SUPPORTED_TORCH_DTYPES:
        raise ValueError(
            f"split-K dense GEMM supports {_SUPPORTED_TORCH_DTYPES}; got {dtype}"
        )

    kernel = SplitKDenseGemmKernel(
        tactic=tactic,
        use_pdl=use_pdl,
        has_bias=has_bias,
        rms_eps=rms_eps,
    )
    compile_tensors = _make_compile_repr_tensors(
        dtype, out_dtype, has_bias, *leading_dims
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    if has_bias:
        compiled = cute_ext.compile(_bmm_bias, kernel, *compile_tensors, stream)
    else:
        compiled = cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors[:3], stream)
    _SPLITK_COMPILE_CACHE[key] = compiled
    return compiled


def _validate_runtime_tensors(a, b, bias, out) -> tuple[int, int, int]:
    tensors = (a, b, out) + ((bias,) if bias is not None else ())
    if any(not isinstance(tensor, _torch.Tensor) for tensor in tensors):
        raise ValueError("a, b, out, and bias must be torch tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("split-K dense GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if (
        a.dtype not in _SUPPORTED_TORCH_DTYPES
        or b.dtype != a.dtype
        or out.dtype not in (a.dtype, _torch.float32)
        or (bias is not None and bias.dtype != a.dtype)
    ):
        raise ValueError("a, b, bias must share BF16/FP16; out must be matching dtype or FP32")

    def _is_dense_2d(tensor: _torch.Tensor) -> bool:
        rows, cols = tensor.shape
        return (tensor.stride(1) == 1 and tensor.stride(0) >= cols) or (
            tensor.stride(0) == 1 and tensor.stride(1) >= rows
        )

    if any(not _is_dense_2d(tensor) for tensor in (a, b, out)):
        raise ValueError(
            "a, b, and out must be row-major or column-major matrices "
            "(padded leading strides allowed)"
        )
    if any(tensor.data_ptr() % 32 for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be 32-byte aligned")

    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(
            f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}"
        )
    n = b.shape[1]
    if out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()
    ):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )

    return m, n, k


def run_splitk_dense(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    *,
    rms_eps: float | None = None,
):
    """Run ``A[M,K] @ B[K,N]`` with optional fused RMSNorm epilogue scaling."""
    if rms_eps is not None:
        if a.dtype != _torch.bfloat16 or a.stride(1) != 1 or rms_eps < 0.0:
            raise ValueError(
                "fused RMSNorm epilogue requires row-major BF16 activation and rms_eps >= 0"
            )
    validate_tactic(
        tactic,
        *_validate_runtime_tensors(a, b, bias, out),
        has_rmsnorm=rms_eps is not None,
    )
    has_bias = bias is not None
    cute_tensors = _to_cute_swap(a, b, out, bias)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        out_dtype=out.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=has_bias,
        leading_dims=cute_tensors[4],
        rms_eps=rms_eps,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    if has_bias:
        compiled(*cute_tensors[:4], stream)
    else:
        compiled(*cute_tensors[:3], stream)
    return out



from rtp_llm.models_py.utils.arch import is_sm10x as _is_sm10x


def _select_fp32_tactic(m: int, n: int, k: int) -> SplitKTactic | None:
    if m <= 0 or m > _MAX_M or n <= 0 or n % 16 != 0 or k % _CTA_K != 0:
        return None
    k_tiles = k // _CTA_K
    if n <= 256:
        mma_n = 8 if m <= 16 else (16 if m <= 32 else 32)
        preferred = (8, 4, 2, 1)
    else:
        mma_n = 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else 64))
        preferred = (2, 1)
    for sk in preferred:
        if k_tiles % sk != 0:
            continue
        max_st = _max_ab_stages_for(
            SplitKTactic(64, mma_n, sk, 2), _SMEM_CAPACITY_BYTES
        )
        if max_st >= 2:
            return SplitKTactic(64, mma_n, sk, max_st)
    return None


def can_run_splitk_fp32(
    a: _torch.Tensor, b: _torch.Tensor, out: _torch.Tensor | None = None
) -> bool:
    if (
        not a.is_cuda
        or not b.is_cuda
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != _torch.bfloat16
        or b.dtype != _torch.bfloat16
        or not _is_sm10x(a.device)
        or a.data_ptr() % 32 != 0
        or b.data_ptr() % 32 != 0
    ):
        return False
    m, k = a.shape
    if b.shape[0] != k:
        return False
    n = b.shape[1]
    if _select_fp32_tactic(m, n, k) is None:
        return False

    def _dense2d(t: _torch.Tensor) -> bool:
        r, c = t.shape
        return (t.stride(1) == 1 and t.stride(0) >= c) or (
            t.stride(0) == 1 and t.stride(1) >= r
        )

    if not (_dense2d(a) and _dense2d(b)):
        return False
    if out is not None:
        if (
            not out.is_cuda
            or out.ndim != 2
            or out.dtype != _torch.float32
            or out.shape != (m, n)
            or out.data_ptr() % 32 != 0
            or not _dense2d(out)
        ):
            return False
    return True


def warmup_splitk_fp32_for_weight(b: _torch.Tensor, *, pdl: bool = True) -> None:
    if (
        not b.is_cuda
        or b.ndim != 2
        or b.dtype != _torch.bfloat16
        or not _is_sm10x(b.device)
    ):
        return
    if _torch.cuda.is_current_stream_capturing():
        return
    k, n = b.shape
    b_lead = _detect_leading_dim(b.unsqueeze(0).transpose(-2, -1))
    leading_dims = (b_lead, 1, 1)
    for m_sample in (8, 16, 32, 64):
        tactic = _select_fp32_tactic(m_sample, n, k)
        if tactic is not None:
            _get_compiled_splitk_kernel(
                dtype=_torch.bfloat16,
                out_dtype=_torch.float32,
                tactic=tactic,
                use_pdl=pdl,
                has_bias=False,
                leading_dims=leading_dims,
            )


def prepare_splitk_bf16_mm_fp32(b: _torch.Tensor, *, pdl: bool = True):
    """Pre-compile SM100/103 split-K BF16->FP32 GEMM for ``b`` before graph capture."""
    if (
        not b.is_cuda
        or b.ndim != 2
        or b.dtype != _torch.bfloat16
        or not _is_sm10x(b.device)
    ):
        return None
    try:
        warmup_splitk_fp32_for_weight(b, pdl=pdl)
    except Exception:
        logging.warning(
            "Failed to prepare SM100 split-K FP32 GEMM for weight %s; falling back to torch.mm",
            tuple(b.shape),
            exc_info=True,
        )
        return None
    return run_splitk_bf16_mm_fp32


def run_splitk_bf16_mm_fp32(
    a: _torch.Tensor,
    b: _torch.Tensor,
    *,
    out: _torch.Tensor | None = None,
    pdl: bool = True,
) -> _torch.Tensor | None:
    if not can_run_splitk_fp32(a, b, out):
        return None
    m, k = a.shape
    n = b.shape[1]
    tactic = _select_fp32_tactic(m, n, k)
    if tactic is None:
        return None
    if out is None:
        out = _torch.empty((m, n), dtype=_torch.float32, device=a.device)
    cute_tensors = _to_cute_swap(a, b, out, None)
    key = _compile_cache_key(
        a.dtype, out.dtype, tactic, pdl, False, cute_tensors[4]
    )
    if _torch.cuda.is_current_stream_capturing() and key not in _SPLITK_COMPILE_CACHE:
        return None
    return run_splitk_dense(a, b, None, out, pdl, tactic)


def _select_bf16_tactic(
    m: int, n: int, k: int, *, has_rmsnorm: bool = False
) -> SplitKTactic | None:
    if m <= 0 or m > _MAX_M or n <= 0 or k < _CTA_K or k % _CTA_K != 0:
        return None
    k_tiles = k // _CTA_K
    mma_n = 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else 64))
    if n >= 4096:
        # >=64 N-tiles already saturate SM100/103 in 1 wave without DSMEM split-K overhead.
        preferred = (1, 2)
    elif n > 1024:
        preferred = (2, 1)
    else:
        preferred = (4, 2, 1)
    for sk in preferred:
        if k_tiles % sk != 0:
            continue
        max_st = _max_ab_stages_for(
            SplitKTactic(64, mma_n, sk, 2),
            _SMEM_CAPACITY_BYTES,
            has_rmsnorm=has_rmsnorm,
        )
        if max_st >= 2:
            return SplitKTactic(64, mma_n, sk, max_st)
    return None


def can_run_splitk_bf16(
    a: _torch.Tensor,
    b: _torch.Tensor,
    out: _torch.Tensor | None = None,
    *,
    rms_eps: float | None = None,
) -> bool:
    if (
        not a.is_cuda
        or not b.is_cuda
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != _torch.bfloat16
        or b.dtype != _torch.bfloat16
        or not _is_sm10x(a.device)
        or a.data_ptr() % 32 != 0
        or b.data_ptr() % 32 != 0
    ):
        return False
    m, k = a.shape
    if b.shape[0] != k:
        return False
    n = b.shape[1]
    if _select_bf16_tactic(m, n, k, has_rmsnorm=rms_eps is not None) is None:
        return False

    def _dense2d(t: _torch.Tensor) -> bool:
        r, c = t.shape
        return (t.stride(1) == 1 and t.stride(0) >= c) or (
            t.stride(0) == 1 and t.stride(1) >= r
        )

    if not (_dense2d(a) and _dense2d(b)):
        return False
    if rms_eps is not None and (a.stride(1) != 1 or a.stride(0) % 8 != 0):
        return False
    if out is not None:
        if (
            not out.is_cuda
            or out.ndim != 2
            or out.dtype != _torch.bfloat16
            or out.shape != (m, n)
            or out.data_ptr() % 32 != 0
            or not _dense2d(out)
        ):
            return False
    return True


def warmup_splitk_bf16_for_weight(
    b: _torch.Tensor, *, pdl: bool = True, rms_eps: float | None = None
) -> None:
    if (
        not b.is_cuda
        or b.ndim != 2
        or b.dtype != _torch.bfloat16
        or not _is_sm10x(b.device)
    ):
        return
    if _torch.cuda.is_current_stream_capturing():
        return
    k, n = b.shape
    b_lead = _detect_leading_dim(b.unsqueeze(0).transpose(-2, -1))
    leading_dims = (b_lead, 1, 1)
    has_rmsnorm = rms_eps is not None
    for m_sample in (8, 16, 32, 64):
        tactic = _select_bf16_tactic(m_sample, n, k, has_rmsnorm=has_rmsnorm)
        if tactic is not None:
            _get_compiled_splitk_kernel(
                dtype=_torch.bfloat16,
                out_dtype=_torch.bfloat16,
                tactic=tactic,
                use_pdl=pdl,
                has_bias=False,
                leading_dims=leading_dims,
                rms_eps=rms_eps,
            )


def prepare_splitk_bf16_mm(
    b: _torch.Tensor, *, pdl: bool = True, rms_eps: float | None = None
):
    """Pre-compile SM100/103 split-K BF16->BF16 GEMM (with optional fused RMSNorm)."""
    if (
        not b.is_cuda
        or b.ndim != 2
        or b.dtype != _torch.bfloat16
        or not _is_sm10x(b.device)
    ):
        return None
    try:
        warmup_splitk_bf16_for_weight(b, pdl=pdl, rms_eps=rms_eps)
    except Exception:
        logging.warning(
            "Failed to prepare SM100 split-K BF16 GEMM for weight %s; falling back",
            tuple(b.shape),
            exc_info=True,
        )
        return None
    return run_splitk_bf16_mm


def run_splitk_bf16_mm(
    a: _torch.Tensor,
    b: _torch.Tensor,
    *,
    out: _torch.Tensor | None = None,
    pdl: bool = True,
    rms_eps: float | None = None,
) -> _torch.Tensor | None:
    if not can_run_splitk_bf16(a, b, out, rms_eps=rms_eps):
        return None
    m, k = a.shape
    n = b.shape[1]
    tactic = _select_bf16_tactic(m, n, k, has_rmsnorm=rms_eps is not None)
    if tactic is None:
        return None
    if out is None:
        out = _torch.empty((m, n), dtype=_torch.bfloat16, device=a.device)
    cute_tensors = _to_cute_swap(a, b, out, None)
    key = _compile_cache_key(
        a.dtype, out.dtype, tactic, pdl, False, cute_tensors[4], rms_eps
    )
    if _torch.cuda.is_current_stream_capturing() and key not in _SPLITK_COMPILE_CACHE:
        return None
    return run_splitk_dense(a, b, None, out, pdl, tactic, rms_eps=rms_eps)
