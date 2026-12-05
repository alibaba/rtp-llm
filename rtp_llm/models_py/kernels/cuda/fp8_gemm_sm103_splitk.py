"""SM100/SM103 low-M FP8 1D1D UE8M0 GEMM with symmetric DSMEM cluster Split-K.

Model-agnostic CuTeDSL kernel targeting Blackwell (SM100/SM103) low-M FP8
linear projections (M <= 128, split_k >= 2) using DeepGEMM-compatible packed
UE8M0 1D1D block-128 scale factors (int32 col-major, 4 K-groups per int32).

Design highlights:
- Native 4-tile packed UE8M0 -> hardware MXFP8 mapping: each col-major int32
  word already packs 4 consecutive block-128 UE8M0 scales. Copying raw int32
  scale words into 3-stage SMEM and 2-slot double-buffered TMEM once every 4
  K-tiles lets tcgen05.MmaMXF8Op select the active scale byte via sf_id =
  (k_abs & 3) in hardware (4x fewer scale loads, 4x fewer tcgen05.cp S2T ops,
  zero bit-shift/broadcast overhead, zero epilogue scale multiply).
- Swapped-AB formulation: weights W [N, K] FP8 are operand A (128-row tcgen05
  MMA atom), activations X [M, K] FP8 are operand B (cta_n in {32, 64, 128}),
  output C is (N, M) col-major == [M, N] row-major BF16.
- Split producer DMA warps + PDL:
  * dma_a_warp loads static weights W via TMA without waiting on
    griddepcontrol_wait(), overlapping HBM weight fetch with the preceding
    kernel tail, and emits griddepcontrol_launch_dependents() upon issuing
    the final weight TMA load.
  * dma_b_warp waits on griddepcontrol_wait() before TMA-loading activations X.
- Epilogue sC aliases dead mainloop sA after acc_full completion (freeing up
  to 16 KB SMEM for deeper AB staging and double-buffered TMA C stores).
- Symmetric subtile-owned DSMEM cluster Split-K (cluster = (1, split_k, 1),
  split_k in {1, 2, 4, 8}) + single-CTA TMA store epilogue with hardware
  bounds clipping for arbitrary M <= 128 and N % 8 == 0.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cuda.bindings.driver as _cuda
import torch

from rtp_llm.models_py.utils.arch import is_sm10x
from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

setup_cutlass_import_path()

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.typing import Int32
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

__all__ = [
    "Fp8SplitKTactic",
    "Sm10xFp8SplitKGemmKernel",
    "select_fp8_splitk_tactic",
    "can_run_fp8_splitk",
    "warmup_fp8_splitk",
    "run_fp8_splitk_gemm",
]

_SF_VEC_SIZE = 32
_CTA_M = 128
_CTA_K = 128
_MAX_M = 128
_MIN_K_TILES_PER_SPLIT = 3
# 3 SMEM SF slots span at least 9 K-tiles before reuse (> max ab_stages=8),
# guaranteeing previous tcgen05.cp completed via ab_empty wraparound.
_SF_SMEM_STAGES = 3
_SF_TMEM_SLOTS = 2
_MAX_SMEM_BYTES = 227 * 1024
_SUPPORTED_CTA_N: Tuple[int, ...] = (32, 64, 128)
_SUPPORTED_SPLIT_K: Tuple[int, ...] = (1, 2, 4, 8)


@dataclass(frozen=True)
class Fp8SplitKTactic:
    cta_n: int
    split_k: int
    ab_stages: int


@dsl_user_op
def _store_shared_remote_v4(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    dst_rank: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Async 128-bit store to a peer CTA SMEM mailbox with tx-byte tracking."""
    smem_addr = smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    mbar_addr = mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            smem_addr,
            mbar_addr,
            dst_rank.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .u32 rem_addr, rem_mbar;\n\t"
        "mapa.shared::cluster.u32 rem_addr, $0, $2;\n\t"
        "mapa.shared::cluster.u32 rem_mbar, $1, $2;\n\t"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[rem_addr], {$3, $4, $5, $6}, [rem_mbar];\n\t"
        "}",
        "r,r,r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    suffix = "before" if before else "after"
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{suffix}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_ptr: cute.Pointer,
    phase: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """mbarrier.try_wait with .acquire.cluster semantics for DSMEM visibility."""
    mbar_addr = mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [mbar_addr, phase.ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_wait_cluster:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1;\n\t"
        "@!p bra L_wait_cluster;\n\t"
        "}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Sm10xFp8SplitKGemmKernel:
    """SM100/SM103 FP8 1D1D UE8M0 GEMM with symmetric DSMEM cluster Split-K."""

    def __init__(
        self,
        *,
        cta_n: int,
        split_k: int,
        ab_stages: int,
        enable_pdl: bool = True,
    ):
        if cta_n not in _SUPPORTED_CTA_N:
            raise ValueError(f"Unsupported cta_n={cta_n}; expected {_SUPPORTED_CTA_N}")
        if split_k not in _SUPPORTED_SPLIT_K:
            raise ValueError(
                f"Unsupported split_k={split_k}; expected {_SUPPORTED_SPLIT_K}"
            )
        if cta_n // split_k < 8:
            raise ValueError(
                f"Unsupported (cta_n={cta_n}, split_k={split_k}): requires cta_n // split_k >= 8"
            )
        if ab_stages < 2 or ab_stages > 8:
            raise ValueError(f"Unsupported ab_stages={ab_stages}; expected 2..8")
        self.cta_m = _CTA_M
        self.cta_n = cta_n
        self.cta_k = _CTA_K
        self.split_k = split_k
        self.num_ab_stage = ab_stages
        self.enable_pdl = enable_pdl

        self.sf_vec_size = _SF_VEC_SIZE
        self.a_dtype = cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.acc_dtype = cutlass.Float32
        self.c_dtype = cutlass.BFloat16
        self.cta_group = tcgen05.CtaGroup.ONE
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.COL_MAJOR

        # 7 warps = 224 threads: 0..3 epilog, 4 mma, 5 dma_a (weights), 6 dma_b (acts)
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.dma_a_warp_id = 5
        self.dma_b_warp_id = 6
        self.threads_per_cta = 32 * 7
        self.epilog_threads = 32 * len(self.epilog_warp_id)

        self.epilog_sync_bar_id = 1
        self.tmem_ptr_sync_bar_id = 2
        self.cta_sync_bar_id = 3

        self.sfb_chunks = (self.cta_n + 127) // 128
        sf_k_chunks = self.cta_k // (4 * self.sf_vec_size)  # 1
        self.num_sfa_tmem_cols = (self.cta_m // 32) * sf_k_chunks  # 4
        self.num_sfb_tmem_cols = (self.sfb_chunks * 4) * sf_k_chunks  # 4
        self.num_accumulator_tmem_cols = self.cta_n
        # 2-slot double-buffered TMEM SF eliminates tcgen05.cp <-> mma stall.
        total_tmem_cols = (
            self.num_accumulator_tmem_cols
            + _SF_TMEM_SLOTS * (self.num_sfa_tmem_cols + self.num_sfb_tmem_cols)
        )
        self.num_tmem_alloc_cols = 1 << (total_tmem_cols - 1).bit_length()
        self.buffer_align_bytes = 1024

    def _setup_attributes(self):
        mma_inst_shape_k = 256 // self.a_dtype.width  # 32
        self.mma_inst_shape_mnk = (self.cta_m, self.cta_n, mma_inst_shape_k)
        self.mma_tiler = (self.cta_m, self.cta_n, self.cta_k)
        self.cta_tile_shape_mnk = self.mma_tiler

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk[:2],
        )

        self.cluster_layout_vmnk = cute.make_layout((1, 1, 1, 1))

        # Choose epilogue subtile so num_subtiles is divisible by split_k and
        # epi_tile_n >= 8 (minimum col-major BF16 epilogue tile width).
        epi_tile_n = min(32, self.cta_n // self.split_k)
        self.epi_tile = (cute.make_layout(self.cta_m), cute.make_layout(epi_tile_n))
        self.epi_tile_m = cute.size(self.epi_tile[0])
        self.epi_tile_n = cute.size(self.epi_tile[1])
        self.num_subtiles = (self.cta_m // self.epi_tile_m) * (
            self.cta_n // self.epi_tile_n
        )
        assert self.num_subtiles % self.split_k == 0
        self.subtiles_per_rank = self.num_subtiles // self.split_k

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            _SF_SMEM_STAGES,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            _SF_SMEM_STAGES,
        )

        # Symmetric dedicated mailbox: each rank receives (split_k - 1) peers for
        # only its owned subtiles (subtiles_per_rank).
        if self.split_k > 1:
            self.dedicated_mailbox_elems = (
                self.subtiles_per_rank
                * (self.split_k - 1)
                * self.epi_tile_m
                * self.epi_tile_n
            )
        else:
            self.dedicated_mailbox_elems = 4

        # sC aliases dead sA after acc_full completes; sA is always >= 32 KB
        # (num_ab_stage >= 2 * 16 KB), easily fitting 2-stage sC (<= 16 KB).
        self.num_c_stage = 2 if self.subtiles_per_rank >= 2 else 1
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )
        a_bytes = cute.size_in_bytes(self.a_dtype, self.a_smem_layout_staged.outer)
        c_bytes = cute.size_in_bytes(self.c_dtype, self.c_smem_layout_staged.outer)
        assert c_bytes <= a_bytes, f"sC ({c_bytes}B) exceeds sA ({a_bytes}B)"

    def mainloop_s2t_copy_and_partition(
        self, sSF: cute.Tensor, tSF: cute.Tensor
    ):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_
        )
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
    ):
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            epi_tile,
            False,
        )
        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        gC_mnl_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile
        )
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        return tiled_copy_t2r, thr_copy_t2r, tTR_tAcc, tTR_rAcc

    @cute.jit
    def __call__(
        self,
        a_tensor: cute.Tensor,
        b_tensor: cute.Tensor,
        w_sf_tensor: cute.Tensor,
        x_sf_tensor: cute.Tensor,
        c_tensor: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        self._setup_attributes()

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk[:2],
        )

        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            c_tensor,
            epi_smem_layout,
            self.epi_tile,
        )

        self.num_tma_a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        self.num_tma_b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_layout)

        n_tiles = (cute.size(a_tensor, mode=[0]) + self.cta_m - 1) // self.cta_m
        m_tiles = (cute.size(b_tensor, mode=[0]) + self.cta_n - 1) // self.cta_n
        grid = (n_tiles, self.split_k, m_tiles)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 1]
            reduce_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.subtiles_per_rank]
            tmem_holding_buf: cutlass.Int32
            # sC aliases sA after acc_full completes (zero live overlap).
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sMailbox: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.dedicated_mailbox_elems],
                128,
            ]

        self.shared_storage = SharedStorage
        smem_bytes = self.shared_storage.size_in_bytes()
        assert smem_bytes <= _MAX_SMEM_BYTES, (
            f"SharedStorage ({smem_bytes}B) exceeds SM100/103 limit ({_MAX_SMEM_BYTES}B)"
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            w_sf_tensor,
            x_sf_tensor,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, self.split_k, 1),
            smem=smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        w_sf_tensor: cute.Tensor,
        x_sf_tensor: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        if warp_idx == self.dma_a_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_c)
        if warp_idx == self.dma_b_warp_id:
            cpasync.prefetch_descriptor(tma_atom_b)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf

        ab_full_base = storage.ab_full_mbar_ptr.data_ptr()
        ab_empty_base = storage.ab_empty_mbar_ptr.data_ptr()
        acc_full_base = storage.acc_full_mbar_ptr.data_ptr()
        reduce_mbar_base = storage.reduce_mbar_ptr.data_ptr()

        if warp_idx == self.dma_a_warp_id:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(self.num_ab_stage):
                    # 2 arrivals per stage: dma_a_warp + dma_b_warp
                    cute.arch.mbarrier_init(ab_full_base + st, 2)
                    cute.arch.mbarrier_init(ab_empty_base + st, 1)
                cute.arch.mbarrier_init(acc_full_base, 1)
                if cutlass.const_expr(self.split_k > 1):
                    for ls in cutlass.range_constexpr(self.subtiles_per_rank):
                        cute.arch.mbarrier_init(reduce_mbar_base + ls, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()

        # sC aliases sA (1024B aligned, only touched after acc_full completes).
        sC = cute.make_tensor(
            cute.recast_ptr(
                storage.sA.data_ptr(),
                swizzle_=c_smem_layout_staged.inner,
                dtype=self.c_dtype,
            ),
            c_smem_layout_staged.outer,
        )
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        sfa_stage_u32 = 128
        sfb_stage_u32 = self.sfb_chunks * 128
        sSFA_u32 = cute.make_tensor(
            cute.recast_ptr(storage.sSFA.data_ptr(), dtype=cutlass.Uint32),
            cute.make_layout((_SF_SMEM_STAGES * sfa_stage_u32,)),
        )
        sSFB_u32 = cute.make_tensor(
            cute.recast_ptr(storage.sSFB.data_ptr(), dtype=cutlass.Uint32),
            cute.make_layout((_SF_SMEM_STAGES * sfb_stage_u32,)),
        )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )

        total_k_tiles = cutlass.Int32(cute.size(gA_mkl, mode=[3]))
        k_tile_count = total_k_tiles // Int32(self.split_k)
        split_rank = (
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if cutlass.const_expr(self.split_k > 1)
            else Int32(0)
        )
        k_tile_start = split_rank * k_tile_count

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        unit_cta = cute.make_layout((1,))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            unit_cta,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            unit_cta,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier(
                barrier_id=self.cta_sync_bar_id,
                number_of_threads=self.threads_per_cta,
            )

        # ---- Specialized Weight DMA warp (NO griddepcontrol_wait -> overlaps with producer!) ----
        if warp_idx == self.dma_a_warp_id:
            tAgA_slice = tAgA[(None, bidx, None, 0)]
            empty_phase = Int32(1)
            for k_rel in cutlass.range(0, k_tile_count, 1, unroll=1):
                st = k_rel % self.num_ab_stage
                cute.arch.mbarrier_wait(ab_empty_base + st, empty_phase)
                bar_ptr = ab_full_base + st
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_ptr, self.num_tma_a_bytes
                    )
                k_abs = k_tile_start + k_rel
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k_abs)],
                    tAsA[(None, st)],
                    tma_bar_ptr=bar_ptr,
                )
                if st == self.num_ab_stage - 1:
                    empty_phase = empty_phase ^ Int32(1)

            if cutlass.const_expr(self.enable_pdl):
                griddepcontrol_launch_dependents()

        # ---- Specialized Activation DMA warp (waits on PDL before reading activations) ----
        if warp_idx == self.dma_b_warp_id:
            tBgB_slice = tBgB[(None, bidz, None, 0)]
            if cutlass.const_expr(self.enable_pdl):
                griddepcontrol_wait()
            empty_phase = Int32(1)
            for k_rel in cutlass.range(0, k_tile_count, 1, unroll=1):
                st = k_rel % self.num_ab_stage
                cute.arch.mbarrier_wait(ab_empty_base + st, empty_phase)
                bar_ptr = ab_full_base + st
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_ptr, self.num_tma_b_bytes
                    )
                k_abs = k_tile_start + k_rel
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k_abs)],
                    tBsB[(None, st)],
                    tma_bar_ptr=bar_ptr,
                )
                if st == self.num_ab_stage - 1:
                    empty_phase = empty_phase ^ Int32(1)

        # ---- Specialized MMA warp (4-tile packed SF loaded once per 4 K-tiles) ----
        if warp_idx == self.mma_warp_id:
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            tCtAcc = tCtAcc_base[(None, None, None, 0)]

            sf_tmem_stride = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            sfa_tmem_ptr0 = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            sfb_tmem_ptr0 = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            sfa_tmem_ptr1 = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + sf_tmem_stride,
                dtype=self.sf_dtype,
            )
            sfb_tmem_ptr1 = cute.recast_ptr(
                acc_tmem_ptr
                + self.num_accumulator_tmem_cols
                + sf_tmem_stride
                + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFA0 = cute.make_tensor(sfa_tmem_ptr0, tCtSFA_layout)
            tCtSFB0 = cute.make_tensor(sfb_tmem_ptr0, tCtSFB_layout)
            tCtSFA1 = cute.make_tensor(sfa_tmem_ptr1, tCtSFA_layout)
            tCtSFB1 = cute.make_tensor(sfb_tmem_ptr1, tCtSFB_layout)

            tiled_copy_s2t_sfa0, tCsSFA_compact_s2t0, tCtSFA_compact_s2t0 = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA0)
            )
            tiled_copy_s2t_sfb0, tCsSFB_compact_s2t0, tCtSFB_compact_s2t0 = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB0)
            )
            tiled_copy_s2t_sfa1, tCsSFA_compact_s2t1, tCtSFA_compact_s2t1 = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA1)
            )
            tiled_copy_s2t_sfb1, tCsSFB_compact_s2t1, tCtSFB_compact_s2t1 = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB1)
            )

            lane = tidx - Int32(self.mma_warp_id * 32)
            n_limit = Int32(cute.size(w_sf_tensor, mode=[0]))
            m_limit = Int32(cute.size(x_sf_tensor, mode=[0]))
            n_base = bidx * Int32(self.cta_m)
            m_base = bidz * Int32(self.cta_n)

            # Direct PDL acquire before reading producer-written x_sf_tensor.
            if cutlass.const_expr(self.enable_pdl):
                griddepcontrol_wait()

            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            num_kphases = cute.size(tCrA, mode=[2])
            full_phase = Int32(0)

            sfa_regs = cute.make_rmem_tensor((4,), cutlass.Uint32)
            sfb_regs = cute.make_rmem_tensor((self.sfb_chunks * 4,), cutlass.Uint32)
            unit_sf = cutlass.Uint32(0x7F7F7F7F)

            sf_load_count = Int32(0)
            active_tmem_slot = Int32(0)

            for k_rel in cutlass.range(0, k_tile_count, 1, unroll=1):
                st = k_rel % self.num_ab_stage
                k_abs = k_tile_start + k_rel
                sf_id = k_abs & Int32(3)
                need_sf = (k_rel == Int32(0)) or (sf_id == Int32(0))

                if need_sf:
                    kp = k_abs >> Int32(2)
                    # Prefetch raw 4-K-tile packed UE8M0 int32 words into registers
                    # BEFORE ab_full wait, overlapping scale loads with TMA A/B.
                    for g in cutlass.range_constexpr(4):
                        r_n = n_base + Int32(g * 32) + lane
                        if r_n < n_limit:
                            sfa_regs[g] = cutlass.Uint32(w_sf_tensor[r_n, kp])
                        else:
                            sfa_regs[g] = unit_sf

                    for ch in cutlass.range_constexpr(self.sfb_chunks):
                        for g in cutlass.range_constexpr(4):
                            idx = ch * 4 + g
                            if cutlass.const_expr(ch * 128 + g * 32 < self.cta_n):
                                r_m = m_base + Int32(ch * 128 + g * 32) + lane
                                if r_m < m_limit:
                                    sfb_regs[idx] = cutlass.Uint32(x_sf_tensor[r_m, kp])
                                else:
                                    sfb_regs[idx] = unit_sf
                            else:
                                sfb_regs[idx] = unit_sf

                cute.arch.mbarrier_wait(ab_full_base + st, full_phase)

                if need_sf:
                    sf_smem_slot = sf_load_count % Int32(_SF_SMEM_STAGES)
                    active_tmem_slot = sf_load_count & Int32(1)
                    sf_load_count = sf_load_count + Int32(1)

                    sfa_base = sf_smem_slot * Int32(sfa_stage_u32) + lane * Int32(4)
                    for g in cutlass.range_constexpr(4):
                        sSFA_u32[sfa_base + Int32(g)] = sfa_regs[g]

                    sfb_stage_base = sf_smem_slot * Int32(sfb_stage_u32) + lane * Int32(4)
                    for ch in cutlass.range_constexpr(self.sfb_chunks):
                        for g in cutlass.range_constexpr(4):
                            sSFB_u32[sfb_stage_base + Int32(ch * 128 + g)] = sfb_regs[
                                ch * 4 + g
                            ]

                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    _tcgen05_fence(before=False)

                    s2t_coord = (None, None, None, None, sf_smem_slot)
                    if active_tmem_slot == Int32(0):
                        cute.copy(
                            tiled_copy_s2t_sfa0,
                            tCsSFA_compact_s2t0[s2t_coord],
                            tCtSFA_compact_s2t0,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb0,
                            tCsSFB_compact_s2t0[s2t_coord],
                            tCtSFB_compact_s2t0,
                        )
                    else:
                        cute.copy(
                            tiled_copy_s2t_sfa1,
                            tCsSFA_compact_s2t1[s2t_coord],
                            tCtSFA_compact_s2t1,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb1,
                            tCsSFB_compact_s2t1[s2t_coord],
                            tCtSFB_compact_s2t1,
                        )
                else:
                    _tcgen05_fence(before=False)

                # Select active byte (sf_id in 0..3) from the active double-buffered TMEM SF slot.
                if active_tmem_slot == Int32(0):
                    if sf_id == Int32(0):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[(None, None, 0)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB0[(None, None, 0)].iterator)
                    elif sf_id == Int32(1):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[(None, None, 1)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB0[(None, None, 1)].iterator)
                    elif sf_id == Int32(2):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[(None, None, 2)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB0[(None, None, 2)].iterator)
                    else:
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[(None, None, 3)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB0[(None, None, 3)].iterator)
                else:
                    if sf_id == Int32(0):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[(None, None, 0)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB1[(None, None, 0)].iterator)
                    elif sf_id == Int32(1):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[(None, None, 1)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB1[(None, None, 1)].iterator)
                    elif sf_id == Int32(2):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[(None, None, 2)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB1[(None, None, 2)].iterator)
                    else:
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[(None, None, 3)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB1[(None, None, 3)].iterator)

                for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                    kphase_coord = (None, None, kphase_idx, st)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[kphase_coord],
                        tCrB[kphase_coord],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(ab_empty_base + st, None, self.cta_group)
                if st == self.num_ab_stage - 1:
                    full_phase = full_phase ^ Int32(1)

            with cute.arch.elect_one():
                tcgen05.commit(acc_full_base, None, self.cta_group)

        # ---- Specialized Epilogue warps (0..3) ----
        if warp_idx < self.mma_warp_id:
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(
                    self.num_tmem_alloc_cols,
                    tmem_holding_buf,
                    is_two_cta=False,
                )
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = tidx
            tiled_copy_t2r, thr_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                self.epilog_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base, tCgC, epi_tile
                )
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            copy_atom_r2s = sm100_utils.get_smem_store_op(
                self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
            )
            tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
            thr_copy_r2s = tiled_copy_r2s.get_slice(epi_tidx)
            tRS_sC = thr_copy_r2s.partition_D(sC)
            tRS_rC = tiled_copy_r2s.retile(tTR_rC)

            gC_epi = cute.flat_divide(
                tCgC[((None, None), 0, 0, None, None, None)], epi_tile
            )
            bSG_sC, bSG_gC_part = cpasync.tma_partition(
                tma_atom_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sC, 0, 2),
                cute.group_modes(gC_epi, 0, 2),
            )
            bSG_gC = cute.group_modes(
                bSG_gC_part[(None, None, None, bidx, bidz, 0)], 1, 3
            )

            if cutlass.const_expr(self.enable_pdl):
                griddepcontrol_wait()

            # Wait for MMA accumulator completion (also guarantees sA is dead before sC writes).
            cute.arch.mbarrier_wait(acc_full_base, Int32(0))
            _tcgen05_fence(before=False)

            tTR_tAcc = cute.group_modes(
                tTR_tAcc_base[(None, None, None, None, None, 0)], 3, 5
            )
            subtile_cnt = cutlass.const_expr(cute.size(tTR_tAcc.shape, mode=[3]))
            values_per_thread = cutlass.const_expr(cute.size(tTR_rAcc))
            values_per_peer_subtile = cutlass.const_expr(
                self.epilog_threads * values_per_thread
            )
            subtile_stride = cutlass.const_expr(
                (self.split_k - 1) * values_per_peer_subtile
            )
            expected_tx_bytes = cutlass.const_expr(subtile_stride * 4)

            mailbox_ptr = storage.sMailbox.data_ptr()
            mailbox = cute.make_tensor(
                mailbox_ptr,
                cute.make_layout((self.dedicated_mailbox_elems,)),
            )

            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.epilog_threads,
                ),
            )

            # Phase 1 (split_k > 1): send non-owned subtiles to their owner rank
            # dedicated mailbox in parallel (full-duplex across cluster ranks).
            if cutlass.const_expr(self.split_k > 1):
                for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                    owner = cutlass.const_expr(subtile_idx % self.split_k)
                    local_sub = cutlass.const_expr(subtile_idx // self.split_k)
                    if split_rank != Int32(owner):
                        tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        peer_slot = (
                            split_rank
                            if split_rank < Int32(owner)
                            else split_rank - Int32(1)
                        )
                        peer_slot_base = (
                            local_sub * subtile_stride
                            + peer_slot * values_per_peer_subtile
                        )
                        for v_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                            chunk_off = (
                                (v_idx // 4) * self.epilog_threads + epi_tidx
                            ) * 4
                            _store_shared_remote_v4(
                                tTR_rAcc[v_idx],
                                tTR_rAcc[v_idx + 1],
                                tTR_rAcc[v_idx + 2],
                                tTR_rAcc[v_idx + 3],
                                mailbox_ptr + peer_slot_base + chunk_off,
                                reduce_mbar_base + local_sub,
                                Int32(owner),
                            )

            # Phase 2: reduce owned subtiles, cast FP32 -> BF16, TMA store.
            for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                owner = cutlass.const_expr(subtile_idx % self.split_k)
                local_sub = cutlass.const_expr(subtile_idx // self.split_k)
                if split_rank == Int32(owner):
                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()

                    if cutlass.const_expr(self.split_k > 1):
                        if epi_tidx == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                reduce_mbar_base + local_sub, expected_tx_bytes
                            )
                        _mbarrier_wait_acquire_cluster(
                            reduce_mbar_base + local_sub, Int32(0)
                        )
                        slot_base = local_sub * subtile_stride
                        for peer in cutlass.range_constexpr(self.split_k - 1):
                            peer_slot_base = (
                                slot_base + peer * values_per_peer_subtile
                            )
                            for v_idx in cutlass.range_constexpr(
                                0, values_per_thread, 4
                            ):
                                chunk_off = (
                                    peer_slot_base
                                    + ((v_idx // 4) * self.epilog_threads + epi_tidx)
                                    * 4
                                )
                                tTR_rAcc[v_idx] = tTR_rAcc[v_idx] + mailbox[chunk_off]
                                tTR_rAcc[v_idx + 1] = (
                                    tTR_rAcc[v_idx + 1] + mailbox[chunk_off + 1]
                                )
                                tTR_rAcc[v_idx + 2] = (
                                    tTR_rAcc[v_idx + 2] + mailbox[chunk_off + 2]
                                )
                                tTR_rAcc[v_idx + 3] = (
                                    tTR_rAcc[v_idx + 3] + mailbox[chunk_off + 3]
                                )

                    tRS_rC.store(
                        tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)
                    )

                    c_buffer = local_sub % self.num_c_stage
                    cute.copy(
                        tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)]
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.barrier(
                        barrier_id=self.epilog_sync_bar_id,
                        number_of_threads=self.epilog_threads,
                    )
                    if warp_idx == self.epilog_warp_id[0]:
                        cute.copy(
                            tma_atom_c,
                            bSG_sC[(None, c_buffer)],
                            bSG_gC[(None, subtile_idx)],
                        )
                        c_pipeline.producer_commit()
                        if cutlass.const_expr(
                            local_sub + 1 >= self.num_c_stage
                            and local_sub + 1 < self.subtiles_per_rank
                        ):
                            c_pipeline.producer_acquire()
                    if cutlass.const_expr(
                        local_sub + 1 >= self.num_c_stage
                        and local_sub + 1 < self.subtiles_per_rank
                    ):
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=self.epilog_threads,
                        )

            if warp_idx == self.epilog_warp_id[0]:
                c_pipeline.producer_tail()

            _tcgen05_fence(before=True)
            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=self.epilog_threads,
            )
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                cute.arch.dealloc_tmem(
                    acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False
                )

    @cute.jit
    def wrapper(
        self,
        mA: cute.Tensor,  # weight [N, K] uint8 (recast to Float8E4M3FN)
        mB: cute.Tensor,  # activation [M, K] uint8 (recast to Float8E4M3FN)
        mC: cute.Tensor,  # output [M, N] bf16 -> viewed as (N, M) col-major
        w_sf_tensor: cute.Tensor,  # weight scales [N, packed_k] int32 col-major
        x_sf_tensor: cute.Tensor,  # act scales [M, packed_k] int32 col-major
        stream: _cuda.CUstream,
    ):
        n = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        m = cute.size(mB, mode=[0])
        a_ptr = cute.recast_ptr(mA.iterator, dtype=cutlass.Float8E4M3FN)
        b_ptr = cute.recast_ptr(mB.iterator, dtype=cutlass.Float8E4M3FN)

        a_tensor = cute.make_tensor(
            a_ptr, cute.make_layout((n, k, 1), stride=(k, 1, 0))
        )
        b_tensor = cute.make_tensor(
            b_ptr, cute.make_layout((m, k, 1), stride=(k, 1, 0))
        )
        c_tensor = cute.make_tensor(
            mC.iterator, cute.make_layout((n, m, 1), stride=(1, n, 0))
        )
        self(
            a_tensor,
            b_tensor,
            w_sf_tensor,
            x_sf_tensor,
            c_tensor,
            stream,
        )


_COMPILE_CACHE: dict[tuple, object] = {}
_SM_COUNT_CACHE: dict[int, int] = {}

# Active split_k >= 2 tactics (all fit strictly within 227 KB SMEM on SM100/103
# because sC aliases dead sA and sSFA/sSFB use 3 fixed stages <= 3 KB).
_DEFAULT_AB_STAGES: dict[Tuple[int, int], int] = {
    (32, 2): 8,
    (32, 4): 8,
    (64, 2): 8,
    (64, 4): 8,
    (64, 8): 7,
    (128, 2): 5,
    (128, 4): 5,
    (128, 8): 4,
}


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def select_fp8_splitk_tactic(
    m: int, n: int, k: int, *, sms: int = 148
) -> Optional[Fp8SplitKTactic]:
    """Select an occupancy-oriented 1-wave low-M FP8 split-K tactic.

    Dispatches only for M <= 128 when split_k >= 2 fits within one SM wave
    (n_tiles * split_k <= sms) with sufficient K-tiles per split to amortize
    DSMEM cluster reduction; wider-N, small-K, and M > 128 shapes hand off
    cleanly to DeepGEMM.
    """
    if m <= 0 or m > _MAX_M or n <= 0 or n % 8 != 0 or k < _CTA_K or k % _CTA_K != 0:
        return None
    n_tiles = (n + _CTA_M - 1) // _CTA_M
    if n_tiles * 2 > sms:
        return None
    k_tiles = k // _CTA_K

    if m <= 32:
        cta_n = 32
    elif m <= 64:
        cta_n = 64
    else:
        cta_n = 128

    # Allow split_k=8 for tiny-N shapes (e.g., indexer wk N=128) by bumping
    # cta_n=32 -> 64 when split_k=8 fits in 1 wave and divides k_tiles.
    if (
        cta_n == 32
        and n_tiles * 8 <= sms
        and k_tiles % 8 == 0
        and (k_tiles // 8) >= _MIN_K_TILES_PER_SPLIT
    ):
        cta_n = 64

    base_ctas = n_tiles * ((m + cta_n - 1) // cta_n)
    chosen_sk = 0
    for sk in (8, 4, 2):
        if (cta_n, sk) not in _DEFAULT_AB_STAGES:
            continue
        if k_tiles % sk != 0:
            continue
        # Larger 128-row DSMEM mailbox for sk >= 4 needs >= 4 K-tiles/split.
        min_k_per_split = 4 if (cta_n >= 128 and sk >= 4) else _MIN_K_TILES_PER_SPLIT
        if (k_tiles // sk) < min_k_per_split:
            continue
        if base_ctas * sk <= sms:
            chosen_sk = sk
            break

    if chosen_sk < 2:
        return None
    ab_stages = _DEFAULT_AB_STAGES[(cta_n, chosen_sk)]
    return Fp8SplitKTactic(cta_n=cta_n, split_k=chosen_sk, ab_stages=ab_stages)


def _cache_key(tactic: Fp8SplitKTactic, *, enable_pdl: bool) -> tuple:
    return (tactic.cta_n, tactic.split_k, tactic.ab_stages, enable_pdl)


def _get_compiled_kernel(tactic: Fp8SplitKTactic, *, enable_pdl: bool):
    key = _cache_key(tactic, enable_pdl=enable_pdl)
    compiled = _COMPILE_CACHE.get(key)
    if compiled is not None:
        return compiled

    gemm = Sm10xFp8SplitKGemmKernel(
        cta_n=tactic.cta_n,
        split_k=tactic.split_k,
        ab_stages=tactic.ab_stages,
        enable_pdl=enable_pdl,
    )
    sym_m = cute.sym_int()
    sym_n = cute.sym_int()
    sym_k = cute.sym_int()
    sym_packed_k = cute.sym_int()
    sym_wsf_s1 = cute.sym_int()
    sym_xsf_s1 = cute.sym_int()

    a_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
    )
    b_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
    )
    c_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_n, sym_m), stride_order=(0, 1), assumed_align=16
    )
    w_sf_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (sym_n, sym_packed_k),
        stride=(1, sym_wsf_s1),
        assumed_align=4,
    )
    x_sf_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (sym_m, sym_packed_k),
        stride=(1, sym_xsf_s1),
        assumed_align=4,
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled = cute.compile(
        gemm.wrapper,
        a_fake,
        b_fake,
        c_fake,
        w_sf_fake,
        x_sf_fake,
        stream_fake,
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


def can_run_fp8_splitk(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    out: torch.Tensor,
    *,
    enable_pdl: bool = True,
    require_compiled: bool = False,
) -> bool:
    dev = x_fp8.device
    if (
        not x_fp8.is_cuda
        or not is_sm10x(dev)
        or w_fp8.device != dev
        or x_sf.device != dev
        or w_sf.device != dev
        or out.device != dev
        or x_fp8.dtype != torch.float8_e4m3fn
        or w_fp8.dtype != torch.float8_e4m3fn
        or x_sf.dtype != torch.int32
        or w_sf.dtype != torch.int32
        or out.dtype != torch.bfloat16
        or not x_fp8.is_contiguous()
        or not w_fp8.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    if (
        x_fp8.ndim != 2
        or w_fp8.ndim != 2
        or x_sf.ndim != 2
        or w_sf.ndim != 2
        or out.ndim != 2
    ):
        return False
    m, k = x_fp8.shape
    n, k_w = w_fp8.shape
    if k != k_w or out.shape != (m, n):
        return False
    packed_k = (k + 511) // 512
    if x_sf.shape != (m, packed_k) or w_sf.shape != (n, packed_k):
        return False
    if x_sf.stride(0) != 1 or w_sf.stride(0) != 1:
        return False
    tactic = select_fp8_splitk_tactic(m, n, k, sms=_device_sm_count(dev))
    if tactic is None:
        return False
    # Never trigger CuTeDSL JIT compilation inside CUDA Graph capture, or on
    # non-opted-in models when require_compiled=True.
    if (
        (require_compiled or torch.cuda.is_current_stream_capturing())
        and _cache_key(tactic, enable_pdl=enable_pdl) not in _COMPILE_CACHE
    ):
        return False
    if (
        x_fp8.data_ptr() % 16 != 0
        or w_fp8.data_ptr() % 16 != 0
        or out.data_ptr() % 16 != 0
        or x_sf.data_ptr() % 4 != 0
        or w_sf.data_ptr() % 4 != 0
    ):
        return False
    return True


def warmup_fp8_splitk(
    device: torch.device,
    *,
    tactics: Optional[Tuple[Fp8SplitKTactic, ...]] = None,
    weight_shapes: Optional[Tuple[Tuple[int, int], ...]] = None,
    enable_pdl: bool = True,
) -> None:
    """Pre-compile low-M FP8 split-K kernels prior to CUDA Graph capture."""
    if not torch.cuda.is_available() or not is_sm10x(device):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if tactics is None:
        if weight_shapes is not None:
            sms = _device_sm_count(device)
            seen: dict[Fp8SplitKTactic, None] = {}
            for n, k in weight_shapes:
                for m in (1, 32, 64, 128):
                    t = select_fp8_splitk_tactic(m, n, k, sms=sms)
                    if t is not None:
                        seen[t] = None
            tactics = tuple(seen.keys())
        else:
            tactics = tuple(
                Fp8SplitKTactic(cta_n=cta_n, split_k=sk, ab_stages=stages)
                for (cta_n, sk), stages in _DEFAULT_AB_STAGES.items()
            )
    for tactic in tactics:
        _get_compiled_kernel(tactic, enable_pdl=enable_pdl)


def run_fp8_splitk_gemm(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    out: torch.Tensor,
    *,
    tactic: Optional[Fp8SplitKTactic] = None,
    enable_pdl: bool = True,
) -> torch.Tensor:
    """Run SM100/SM103 FP8 1D1D UE8M0 split-K GEMM: out = x_fp8 @ w_fp8.T."""
    m, k = x_fp8.shape
    n = w_fp8.shape[0]
    if tactic is None:
        tactic = select_fp8_splitk_tactic(
            m, n, k, sms=_device_sm_count(x_fp8.device)
        )
        if tactic is None:
            raise ValueError(
                f"No FP8 split-K tactic available for shape (M={m}, N={n}, K={k})"
            )
    compiled = _get_compiled_kernel(tactic, enable_pdl=enable_pdl)
    compiled(
        w_fp8.view(torch.uint8),
        x_fp8.view(torch.uint8),
        out.t(),
        w_sf,
        x_sf,
    )
    return out
