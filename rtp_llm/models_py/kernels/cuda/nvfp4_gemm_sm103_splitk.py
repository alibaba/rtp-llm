"""SM100/SM103 low-M NVFP4 GEMM with symmetric DSMEM cluster Split-K.

Model-agnostic CuTeDSL kernel targeting Blackwell (SM100/SM103) low-M NVFP4
linear projections (M <= 128) with either per-row activation scales (RowScale)
or scalar activation scales (DualScale) plus a scalar weight scale.

Design highlights:
- Swapped-AB formulation: weights W [N, K//2] are operand A (128-row tcgen05
  MMA atom), activations X [M, K//2] are operand B (cta_n in {64, 128}),
  output C is (N, M) col-major == [M, N] row-major BF16.
- Split producer DMA warps:
  * dma_a_warp loads static weights (A + SFA) without waiting on PDL
    griddepcontrol_wait(), overlapping HBM weight fetch with the preceding
    kernel's epilogue tail, and emits griddepcontrol_launch_dependents() upon
    issuing the final weight TMA load.
  * dma_b_warp waits on griddepcontrol_wait() before loading activations
    (B + SFB).
- Symmetric subtile-owned DSMEM cluster Split-K (cluster = (1, split_k, 1)):
  * Each CTA rank r owns subtiles where (subtile_idx % split_k == r), cutting
    per-CTA DSMEM traffic, dedicated mailbox SMEM, and epilogue TMA store work
    by split_k x with zero post-mainloop cluster barrier and zero SMEM bank
    conflicts.
- Single-CTA TMA store epilogue with exact hardware bounds clipping for
  arbitrary M <= 128 (zero OOB writes).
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
    "Nvfp4SplitKTactic",
    "Sm10xNvfp4SplitKGemmKernel",
    "select_nvfp4_splitk_tactic",
    "can_run_nvfp4_splitk",
    "warmup_nvfp4_splitk",
    "run_nvfp4_splitk_gemm",
]

_SF_VEC_SIZE = 16
_CTA_M = 128
_CTA_K = 256
_MAX_M = 256
_MIN_K_TILES_PER_SPLIT = 4
_SUPPORTED_CTA_N: Tuple[int, ...] = (64, 128)
_SUPPORTED_CTA_K: Tuple[int, ...] = (128, 256)
_SUPPORTED_SPLIT_K: Tuple[int, ...] = (1, 2, 4)


@dataclass(frozen=True)
class Nvfp4SplitKTactic:
    cta_n: int
    split_k: int
    ab_stages: int
    cta_k: int = _CTA_K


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
    """Async 128-bit store to a peer CTA's SMEM mailbox with tx-byte tracking."""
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


class Sm10xNvfp4SplitKGemmKernel:
    """SM100/SM103 NVFP4 block-scaled GEMM with symmetric DSMEM cluster Split-K."""

    def __init__(
        self,
        *,
        cta_n: int,
        split_k: int,
        ab_stages: int,
        row_scale: bool,
        enable_pdl: bool = True,
        cta_k: int = _CTA_K,
    ):
        if cta_n not in _SUPPORTED_CTA_N:
            raise ValueError(f"Unsupported cta_n={cta_n}; expected {_SUPPORTED_CTA_N}")
        if cta_k not in _SUPPORTED_CTA_K:
            raise ValueError(f"Unsupported cta_k={cta_k}; expected {_SUPPORTED_CTA_K}")
        if split_k not in _SUPPORTED_SPLIT_K:
            raise ValueError(
                f"Unsupported split_k={split_k}; expected {_SUPPORTED_SPLIT_K}"
            )
        self.cta_m = _CTA_M
        self.cta_n = cta_n
        self.cta_k = cta_k
        self.split_k = split_k
        self.num_ab_stage = ab_stages
        self.row_scale = row_scale
        self.enable_pdl = enable_pdl

        self.sf_vec_size = _SF_VEC_SIZE
        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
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
        self.num_tmem_alloc_cols = 128 if cta_n == 64 else 256
        self.buffer_align_bytes = 1024

    def _setup_attributes(self):
        mma_inst_shape_k = 256 // self.a_dtype.width  # 64
        mma_inst_tile_k = self.cta_k // mma_inst_shape_k  # 4
        self.mma_inst_shape_mnk = (self.cta_m, self.cta_n, mma_inst_shape_k)
        self.mma_inst_shape_mnk_sfb = (
            self.cta_m,
            cute.round_up(self.cta_n, 128),
            mma_inst_shape_k,
        )
        self.mma_tiler = (self.cta_m, self.cta_n, self.cta_k)
        self.mma_tiler_sfb = (self.cta_m, cute.round_up(self.cta_n, 128), self.cta_k)
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cta_tile_shape_mnk_sfb = self.mma_tiler_sfb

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
        self.cluster_layout_sfb_vmnk = self.cluster_layout_vmnk

        # Choose epilogue subtile so num_subtiles is divisible by split_k.
        if self.cta_n == 64 and self.split_k == 4:
            self.epi_tile = (cute.make_layout(128), cute.make_layout(16))
        else:
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                False,
                self.c_layout,
                self.c_dtype,
            )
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
            self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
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

        a_bytes = cute.size_in_bytes(self.a_dtype, self.a_smem_layout_staged.outer)
        b_bytes = cute.size_in_bytes(self.b_dtype, self.b_smem_layout_staged.outer)
        sfa_bytes = cute.size_in_bytes(self.sf_dtype, self.sfa_smem_layout_staged)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, self.sfb_smem_layout_staged)
        ab_sf_bytes = (
            ((a_bytes + 1023) // 1024) * 1024
            + ((b_bytes + 1023) // 1024) * 1024
            + ((sfa_bytes + 1023) // 1024) * 1024
            + ((sfb_bytes + 1023) // 1024) * 1024
        )
        c_stage_bytes = self.epi_tile_m * self.epi_tile_n * 2
        mb_bytes = self.dedicated_mailbox_elems * 4
        if (
            self.subtiles_per_rank >= 2
            and ab_sf_bytes + 2 * c_stage_bytes + mb_bytes + 3072 <= 227 * 1024
        ):
            self.num_c_stage = 2
        else:
            self.num_c_stage = 1

        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_m // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (
            self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_accumulator_tmem_cols = self.cta_n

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
        sfa_tensor: cute.Tensor,
        sfb_tensor: cute.Tensor,
        c_tensor: cute.Tensor,
        s_a_tensor: cute.Tensor,
        s_w_tensor: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        self._setup_attributes()

        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            a_tensor.shape, self.sf_vec_size
        )
        sfa_tensor = cute.make_tensor(sfa_tensor.iterator, sfa_layout)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            b_tensor.shape, self.sf_vec_size
        )
        sfb_tensor = cute.make_tensor(sfb_tensor.iterator, sfb_layout)

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk_sfb[:2],
        )

        a_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        b_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        sfa_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        sfb_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)

        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_sfb_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        self.num_tma_a_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        )
        self.num_tma_b_bytes = (
            cute.size_in_bytes(self.b_dtype, b_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        )

        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            c_tensor,
            epi_smem_layout,
            self.epi_tile,
        )

        m_tiles = cute.ceil_div(cute.size(c_tensor, mode=[0]), self.cta_m)
        n_tiles = cute.ceil_div(cute.size(c_tensor, mode=[1]), self.cta_n)
        grid = (m_tiles, self.split_k, n_tiles)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 1]
            reduce_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.subtiles_per_rank]
            tmem_holding_buf: cutlass.Int32
            sRowScale: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.cta_n],
                128,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    cute.cosize(self.c_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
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
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            s_a_tensor,
            s_w_tensor,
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
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        s_a_tensor: cute.Tensor,
        s_w_tensor: cute.Tensor,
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
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_c)
        if warp_idx == self.dma_b_warp_id:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfb)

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

        sC = storage.sC.get_tensor(
            c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
        )
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sRowScale = storage.sRowScale.get_tensor(cute.make_layout((self.cta_n,)))

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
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
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        unit_cta = cute.make_layout((1,))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, unit_cta, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, unit_cta, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, 0, unit_cta, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, 0, unit_cta, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3)
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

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
            tAgSFA_slice = tAgSFA[(None, bidx, None, 0)]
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
                cute.copy(
                    tma_atom_sfa,
                    tAgSFA_slice[(None, k_abs)],
                    tAsSFA[(None, st)],
                    tma_bar_ptr=bar_ptr,
                )
                if st == self.num_ab_stage - 1:
                    empty_phase = empty_phase ^ Int32(1)

            if cutlass.const_expr(self.enable_pdl):
                griddepcontrol_launch_dependents()

        # ---- Specialized Activation DMA warp (waits on PDL before reading activations) ----
        if warp_idx == self.dma_b_warp_id:
            tBgB_slice = tBgB[(None, bidz, None, 0)]
            sfb_tile_n = (
                bidz // Int32(2) if cutlass.const_expr(self.cta_n == 64) else bidz
            )
            tBgSFB_slice = tBgSFB[(None, sfb_tile_n, None, 0)]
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
                cute.copy(
                    tma_atom_sfb,
                    tBgSFB_slice[(None, k_abs)],
                    tBsSFB[(None, st)],
                    tma_bar_ptr=bar_ptr,
                )
                if st == self.num_ab_stage - 1:
                    empty_phase = empty_phase ^ Int32(1)

        # ---- Specialized MMA warp ----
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

            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            )

            tCtSFB_mma = tCtSFB
            if cutlass.const_expr(self.cta_n == 64):
                sfb_col_offset = (bidz % Int32(2)) * Int32(2)
                shifted_sfb_ptr = cute.recast_ptr(
                    acc_tmem_ptr
                    + self.num_accumulator_tmem_cols
                    + self.num_sfa_tmem_cols
                    + sfb_col_offset,
                    dtype=self.sf_dtype,
                )
                tCtSFB_mma = cute.make_tensor(shifted_sfb_ptr, tCtSFB_layout)

            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            num_kphases = cute.size(tCrA, mode=[2])
            full_phase = Int32(0)

            for k_rel in cutlass.range(0, k_tile_count, 1, unroll=1):
                st = k_rel % self.num_ab_stage
                cute.arch.mbarrier_wait(ab_full_base + st, full_phase)
                _tcgen05_fence(before=False)
                s2t_coord = (None, None, None, None, st)
                cute.copy(
                    tiled_copy_s2t_sfa,
                    tCsSFA_compact_s2t[s2t_coord],
                    tCtSFA_compact_s2t,
                )
                cute.copy(
                    tiled_copy_s2t_sfb,
                    tCsSFB_compact_s2t[s2t_coord],
                    tCtSFB_compact_s2t,
                )
                for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                    kphase_coord = (None, None, kphase_idx, st)
                    sf_kphase_coord = (None, None, kphase_idx)
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kphase_coord].iterator)
                    tiled_mma.set(
                        tcgen05.Field.SFB, tCtSFB_mma[sf_kphase_coord].iterator
                    )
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

            cC = cute.make_identity_tensor((self.cta_m, self.cta_n))
            cC_epi = cute.flat_divide(cC, epi_tile)
            tTR_cC = cute.group_modes(thr_copy_t2r.partition_D(cC_epi), 3, 5)

            if cutlass.const_expr(self.enable_pdl):
                griddepcontrol_wait()

            w_scale = s_w_tensor[0].to(cutlass.Float32)
            dual_alpha = cutlass.Float32(1.0)
            if cutlass.const_expr(self.row_scale):
                m_limit = cute.size(s_a_tensor, mode=[0])
                m_base = bidz * self.cta_n
                for r_off in cutlass.range_constexpr(0, self.cta_n, 128):
                    local_r = epi_tidx + r_off
                    if local_r < self.cta_n:
                        row_idx = m_base + local_r
                        s_val = (
                            s_a_tensor[row_idx].to(cutlass.Float32) * w_scale
                            if row_idx < m_limit
                            else cutlass.Float32(0.0)
                        )
                        sRowScale[local_r] = s_val
                cute.arch.barrier(
                    barrier_id=self.epilog_sync_bar_id,
                    number_of_threads=self.epilog_threads,
                )
            else:
                dual_alpha = s_a_tensor[0].to(cutlass.Float32) * w_scale

            # Wait for MMA accumulator completion.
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

            # Phase 1 (split_k > 1): send non-owned subtiles to their owner rank's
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

            # Phase 2: reduce owned subtiles, apply RowScale/DualScale, TMA store.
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

                    if cutlass.const_expr(self.row_scale):
                        tTR_cC_mn = tTR_cC[(None, None, None, subtile_idx)]
                        for v_idx in cutlass.range_constexpr(values_per_thread):
                            m_local = tTR_cC_mn[v_idx][1]
                            tTR_rAcc[v_idx] = tTR_rAcc[v_idx] * sRowScale[m_local]
                        tRS_rC.store(
                            tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)
                        )
                    else:
                        acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                        tRS_rC.store((dual_alpha * acc_vec).to(self.c_dtype))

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
        mA: cute.Tensor,  # weight [N, K//2] uint8
        mB: cute.Tensor,  # activation [M, K//2] uint8
        mC: cute.Tensor,  # output [M, N] bf16 -> viewed as (N, M) col-major
        mSFA: cute.Tensor,  # weight scales flat uint8 (FP8 E4M3FN bits)
        mSFB: cute.Tensor,  # activation scales flat uint8 (FP8 E4M3FN bits)
        s_a_tensor: cute.Tensor,  # [M] or [1] float32
        s_w_tensor: cute.Tensor,  # [1] float32
        stream: _cuda.CUstream,
    ):
        n = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1]) * 2
        m = cute.size(mB, mode=[0])
        a_ptr = cute.recast_ptr(mA.iterator, dtype=cutlass.Float4E2M1FN)
        b_ptr = cute.recast_ptr(mB.iterator, dtype=cutlass.Float4E2M1FN)
        a_sf_ptr = cute.recast_ptr(mSFA.iterator, dtype=cutlass.Float8E4M3FN)
        b_sf_ptr = cute.recast_ptr(mSFB.iterator, dtype=cutlass.Float8E4M3FN)

        a_tensor = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2))
        )
        b_tensor = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2))
        )
        c_tensor = cute.make_tensor(
            mC.iterator, layout=cute.make_ordered_layout((n, m, 1), order=(0, 1, 2))
        )
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            a_tensor.shape, self.sf_vec_size
        )
        sfa_tensor = cute.make_tensor(a_sf_ptr, sfa_layout)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            b_tensor.shape, self.sf_vec_size
        )
        sfb_tensor = cute.make_tensor(b_sf_ptr, sfb_layout)
        self(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
            s_a_tensor,
            s_w_tensor,
            stream,
        )


_COMPILE_CACHE: dict[tuple, object] = {}
_SM_COUNT_CACHE: dict[int, int] = {}

_DEFAULT_AB_STAGES: dict[Tuple[int, int], int] = {
    (64, 1): 7,
    (64, 2): 6,
    (64, 4): 5,
    (128, 1): 5,
    (128, 2): 5,
    (128, 4): 4,
}


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def select_nvfp4_splitk_tactic(
    m: int, n: int, k: int, *, sms: int = 148
) -> Optional[Nvfp4SplitKTactic]:
    """Select an occupancy-oriented low-M NVFP4 split-K tactic.

    Dispatches only when the 1-CTA tile grid fits within one SM wave
    (base_ctas <= sms); wider-N / larger-M grids (e.g. TP4 DSA q_b N=36864
    or TP4 KDA input N=13312 at M>128) hand off cleanly to SM103 CUTLASS.
    """
    if m <= 0 or m > _MAX_M or n <= 0 or n % 8 != 0 or k < 128 or k % 128 != 0:
        return None
    n_tiles = (n + 127) // 128
    if n_tiles > sms:
        return None
    if k < _CTA_K * 2 or k % _CTA_K != 0:
        # Small-K low-M projections (e.g. K=128, 256, 384): 1-wave non-split-K
        # kernel with cta_k=128 (= 2 x mma_k) and PDL weight prefetch overlap.
        if m > 128:
            return None
        m_tiles_64 = (m + 63) // 64
        cta_n = 64 if (n_tiles * m_tiles_64) <= sms else 128
        return Nvfp4SplitKTactic(cta_n=cta_n, split_k=1, ab_stages=2, cta_k=128)
    # Prefer cta_n=64 when 1-wave fits (deeper AB staging & lower epilogue latency);
    # otherwise cta_n=128 if 1-wave fits; otherwise hand off to SM103 CUTLASS.
    m_tiles_64 = (m + 63) // 64
    m_tiles_128 = (m + 127) // 128
    if (n_tiles * m_tiles_64) <= sms:
        cta_n = 64
    elif (n_tiles * m_tiles_128) <= sms:
        cta_n = 128
    else:
        return None
    k_tiles = k // _CTA_K
    base_ctas = n_tiles * ((m + cta_n - 1) // cta_n)

    chosen_sk = 1
    for sk in (4, 2, 1):
        if (cta_n, sk) not in _DEFAULT_AB_STAGES:
            continue
        if k_tiles % sk != 0:
            continue
        if sk > 1 and (k_tiles // sk) < _MIN_K_TILES_PER_SPLIT:
            continue
        if base_ctas * sk <= sms:
            chosen_sk = sk
            break
    ab_stages = _DEFAULT_AB_STAGES[(cta_n, chosen_sk)]
    return Nvfp4SplitKTactic(
        cta_n=cta_n, split_k=chosen_sk, ab_stages=ab_stages, cta_k=_CTA_K
    )


def _get_compiled_kernel(
    tactic: Nvfp4SplitKTactic, *, row_scale: bool, enable_pdl: bool
):
    key = (tactic.cta_n, tactic.cta_k, tactic.split_k, tactic.ab_stages, row_scale, enable_pdl)
    compiled = _COMPILE_CACHE.get(key)
    if compiled is not None:
        return compiled

    gemm = Sm10xNvfp4SplitKGemmKernel(
        cta_n=tactic.cta_n,
        cta_k=tactic.cta_k,
        split_k=tactic.split_k,
        ab_stages=tactic.ab_stages,
        row_scale=row_scale,
        enable_pdl=enable_pdl,
    )
    sym_m = cute.sym_int()
    sym_n = cute.sym_int()
    sym_k_packed = cute.sym_int()
    sym_sfa_len = cute.sym_int()
    sym_sfb_len = cute.sym_int()

    a_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_n, sym_k_packed), stride_order=(1, 0), assumed_align=16
    )
    b_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, sym_k_packed), stride_order=(1, 0), assumed_align=16
    )
    c_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_n, sym_m), stride_order=(0, 1), assumed_align=16
    )
    sfa_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_sfa_len,), assumed_align=16
    )
    sfb_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_sfb_len,), assumed_align=16
    )
    s_a_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (sym_m,) if row_scale else (1,), assumed_align=4
    )
    s_w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled = cute.compile(
        gemm.wrapper,
        a_fake,
        b_fake,
        c_fake,
        sfa_fake,
        sfb_fake,
        s_a_fake,
        s_w_fake,
        stream_fake,
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


def can_run_nvfp4_splitk(
    a_codes: torch.Tensor,
    b_codes: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    s_a: torch.Tensor,
    s_w: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    dev = a_codes.device
    if (
        not a_codes.is_cuda
        or not is_sm10x(dev)
        or b_codes.device != dev
        or a_scales.device != dev
        or b_scales.device != dev
        or s_a.device != dev
        or s_w.device != dev
        or out.device != dev
        or a_codes.dtype != torch.uint8
        or b_codes.dtype != torch.uint8
        or a_scales.element_size() != 1
        or b_scales.element_size() != 1
        or out.dtype != torch.bfloat16
        or s_a.dtype != torch.float32
        or s_w.dtype != torch.float32
        or not a_codes.is_contiguous()
        or not b_codes.is_contiguous()
        or not a_scales.is_contiguous()
        or not b_scales.is_contiguous()
        or not out.is_contiguous()
        or not s_a.is_contiguous()
        or not s_w.is_contiguous()
    ):
        return False
    if a_codes.ndim != 2 or b_codes.ndim != 2 or out.ndim != 2:
        return False
    m, k_packed = a_codes.shape
    n, k_packed_b = b_codes.shape
    k = k_packed * 2
    if k_packed != k_packed_b or out.shape != (m, n):
        return False
    if s_w.numel() != 1 or s_a.numel() not in (1, m):
        return False
    if (
        select_nvfp4_splitk_tactic(m, n, k, sms=_device_sm_count(dev))
        is None
    ):
        return False
    sf_k = k // _SF_VEC_SIZE
    min_a_scales = ((m + 127) // 128) * 128 * sf_k
    min_b_scales = ((n + 127) // 128) * 128 * sf_k
    if a_scales.numel() < min_a_scales or b_scales.numel() < min_b_scales:
        return False
    if (
        a_codes.data_ptr() % 16 != 0
        or b_codes.data_ptr() % 16 != 0
        or a_scales.data_ptr() % 16 != 0
        or b_scales.data_ptr() % 16 != 0
        or out.data_ptr() % 16 != 0
    ):
        return False
    return True


def warmup_nvfp4_splitk(
    device: torch.device,
    *,
    row_scales: Tuple[bool, ...] = (True, False),
    tactics: Optional[Tuple[Nvfp4SplitKTactic, ...]] = None,
    enable_pdl: bool = True,
) -> None:
    """Pre-compile low-M NVFP4 split-K kernels prior to CUDA Graph capture."""
    if not torch.cuda.is_available() or not is_sm10x(device):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if tactics is None:
        tactics = tuple(
            Nvfp4SplitKTactic(cta_n=cta_n, split_k=sk, ab_stages=stages)
            for (cta_n, sk), stages in _DEFAULT_AB_STAGES.items()
        ) + (
            Nvfp4SplitKTactic(cta_n=64, split_k=1, ab_stages=2, cta_k=128),
            Nvfp4SplitKTactic(cta_n=128, split_k=1, ab_stages=2, cta_k=128),
        )
    for row_scale in row_scales:
        for tactic in tactics:
            _get_compiled_kernel(
                tactic,
                row_scale=row_scale,
                enable_pdl=enable_pdl,
            )


def run_nvfp4_splitk_gemm(
    a_codes: torch.Tensor,
    b_codes: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    s_a: torch.Tensor,
    s_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tactic: Optional[Nvfp4SplitKTactic] = None,
    enable_pdl: bool = True,
) -> Optional[torch.Tensor]:
    """Run SM100/SM103 low-M NVFP4 GEMM with symmetric DSMEM cluster split-K."""
    if not can_run_nvfp4_splitk(a_codes, b_codes, a_scales, b_scales, s_a, s_w, out):
        return None
    m, k_packed = a_codes.shape
    n = b_codes.shape[0]
    k = k_packed * 2
    row_scale = s_a.numel() != 1
    if tactic is None:
        tactic = select_nvfp4_splitk_tactic(
            m, n, k, sms=_device_sm_count(a_codes.device)
        )
    if tactic is None or k % tactic.cta_k != 0 or (k // tactic.cta_k) % tactic.split_k != 0:
        return None
    key = (tactic.cta_n, tactic.cta_k, tactic.split_k, tactic.ab_stages, row_scale, enable_pdl)
    if torch.cuda.is_current_stream_capturing() and key not in _COMPILE_CACHE:
        return None
    compiled = _get_compiled_kernel(tactic, row_scale=row_scale, enable_pdl=enable_pdl)

    c_view = out.view(torch.bfloat16).t()
    compiled(
        b_codes,
        a_codes,
        c_view,
        b_scales.view(torch.uint8).reshape(-1),
        a_scales.view(torch.uint8).reshape(-1),
        s_a.reshape(-1) if row_scale else s_a.reshape(1),
        s_w.reshape(1),
    )
    return out
