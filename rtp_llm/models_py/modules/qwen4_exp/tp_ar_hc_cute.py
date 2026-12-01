# SPDX-License-Identifier: Apache-2.0
"""Unified Multi-TP (TP=2..8) Fused AllReduce + Hyper-Connection in CuTe DSL.

Clean 2-regime architecture targeting Hopper (SM90) H-cards (H20 / H200 / H800):
  1. Latency Regime (Decode / small batches + MoE EP-Gather):
     - Unified multi-TP 3-slot zero-barrier Lamport one-way NVLink push.
     - Ring-rotated peer push avoids NVSwitch incast; canonical rank-ordered FP32
       reduction guarantees bit-exact cross-rank determinism (native bf16x2 on TP2).
     - Branch-parallel CTA grid for small batches; row-parallel for larger batches.
     - Supports single, packed_dual (pre-summed routed+shared), and fused EP-gather.
  2. Bandwidth Regime (Prefill / medium-large batches):
     - Unified 2-slot ping-pong monotonic 64-bit epoch control (CUDA Graph replay safe,
       zero per-CTA signal matrix, last-CTA single system fence broadcast).
     - NVLS Two-Shot (when multicast_ptr != 0 on TP>=4 medium batches): disjoint 1/W
       row ownership with multimem.ld_reduce + in-place multimem.st.
     - Double-Buffered One-Shot TMA PeerPull (TP=2): PeerPullMerge-style 2-stage
       cp.async.bulk + mbarrier overlapping peer pull with local HC + RMSNorm.
     - Double-Buffered Two-Shot TMA PeerPull (TP>=4 large prefill or non-NVSwitch):
       Reduce-Scatter on disjoint 1/W rows + SMEM-overlaid AllGather TMA overlapped
       with HC + RMSNorm at optimal 2*(W-1)/W P2P NVLink traffic and canonical FP32
       bit-exactness.

Both regimes share the exact same input adapters, control block, HC residual injection,
grouped RMSNorm, and fused FP8 per-tensor scale epilogue.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import math
import os
from typing import Optional

import torch
import torch.distributed as dist

from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

setup_cutlass_import_path()

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import cutlass.utils as utils  # noqa: E402
import tvm_ffi  # noqa: E402
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64  # noqa: E402
from cutlass._mlir.dialects import llvm  # noqa: E402
from cutlass.cute.nvgpu import cpasync  # noqa: E402
from cutlass.cutlass_dsl import T, dsl_user_op  # noqa: E402

# ---------------------------------------------------------------------------
# Control buffer layout: 128-byte aligned int64 slots (zero false sharing).
# Total: 384 int64 words = 3072 bytes per rank.
# ---------------------------------------------------------------------------
MAX_WORLD = 8
LAMPORT_SLOTS = 3
MAX_TOPK = 16

CTRL_EPOCH = 0           # int64 monotonic epoch for Epoch-2Slot path
CTRL_CTA_DONE0 = 16      # int32 Phase-0 grid barrier arrival count
CTRL_CTA_DONE1 = 32      # int32 Phase-1 grid barrier arrival count
CTRL_LAMP_FLAG = 48      # int32 active Lamport slot in {0, 1, 2}
CTRL_LAMP_CLEAR = 64     # int32 previous Lamport call's row count to clear
CTRL_LAMP_DONE = 80      # int32 Lamport CTA arrival count for slot advance
CTRL_AMAX_BITS = 96      # uint32 global FP32 absmax bits across grid
CTRL_AMAX_DONE = 112     # uint32 global amax CTA arrival count
CTRL_READY0 = 128        # ready[0][src] at CTRL_READY0 + src * 16 (src in 0..7)
CTRL_READY1 = 256        # ready[1][src] at CTRL_READY1 + src * 16 (src in 0..7)
CTRL_WORDS = 384         # 384 * 8 = 3072 bytes

_WAIT_TIMEOUT_NS = 30_000_000_000  # 30s trap guard against deadlocks


# ---------------------------------------------------------------------------
# Hopper SM90 PTX primitives (thin @dsl_user_op wrappers)
# ---------------------------------------------------------------------------
def _u32x4_struct():
    return llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])


def _f32x2_struct():
    return llvm.StructType.get_literal([T.f32(), T.f32()])


@dsl_user_op
def read_globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def timeout_trap(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_u4_global(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        _u32x4_struct(),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_u4_cg(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        _u32x4_struct(),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_u4_volatile(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        _u32x4_struct(),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.volatile.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_u4_global(
    addr: Int64, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            x0.ir_value(loc=loc, ip=ip),
            x1.ir_value(loc=loc, ip=ip),
            x2.ir_value(loc=loc, ip=ip),
            x3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_u4_wt(
    addr: Int64, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            x0.ir_value(loc=loc, ip=ip),
            x1.ir_value(loc=loc, ip=ip),
            x2.ir_value(loc=loc, ip=ip),
            x3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.wt.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_u4_cg(
    addr: Int64, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            x0.ir_value(loc=loc, ip=ip),
            x1.ir_value(loc=loc, ip=ip),
            x2.ir_value(loc=loc, ip=ip),
            x3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def multimem_ld_reduce_bf16x8(mc_addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        _u32x4_struct(),
        [mc_addr.ir_value(loc=loc, ip=ip)],
        "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def multimem_st_bf16x8(
    mc_addr: Int64, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            mc_addr.ir_value(loc=loc, ip=ip),
            x0.ir_value(loc=loc, ip=ip),
            x1.ir_value(loc=loc, ip=ip),
            x2.ir_value(loc=loc, ip=ip),
            x3.ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.relaxed.sys.global.v4.bf16x2 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_u64_global(addr: Int64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.u64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_u16_global(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mul_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "mul.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def max_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_bf16x2_to_f32(pair: Uint32, *, loc=None, ip=None):
    st = llvm.inline_asm(
        _f32x2_struct(),
        [pair.ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 t0, t1;\n"
        "  shl.b32 t0, $2, 16;\n"
        "  and.b32 t1, $2, 0xffff0000;\n"
        "  mov.b32 $0, t0;\n"
        "  mov.b32 $1, t1;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def f32_to_u32_bits(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [val.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [bits.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rsqrt_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [val.ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fdiv_rn_f32(num: Float32, den: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [num.ir_value(loc=loc, ip=ip), den.ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [mask.ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def ld_u4_smem(smem_ptr: cute.Pointer):
    v = cute.make_tensor(cute.recast_ptr(smem_ptr, dtype=Uint32), cute.make_layout((4,)))
    return Uint32(v[0]), Uint32(v[1]), Uint32(v[2]), Uint32(v[3])


@cute.jit
def st_u4_smem(smem_ptr: cute.Pointer, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32):
    v = cute.make_tensor(cute.recast_ptr(smem_ptr, dtype=Uint32), cute.make_layout((4,)))
    v[0] = x0
    v[1] = x1
    v[2] = x2
    v[3] = x3


# ---------------------------------------------------------------------------
# Shared @cute.jit Device Helpers (used by ALL regimes)
# ---------------------------------------------------------------------------
@cute.jit
def add_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3):
    return (
        add_bf16x2(a0, b0),
        add_bf16x2(a1, b1),
        add_bf16x2(a2, b2),
        add_bf16x2(a3, b3),
    )


@cute.jit
def mul_bf16x8_scalar(a0, a1, a2, a3, scalar_pair: Uint32):
    return (
        mul_bf16x2(a0, scalar_pair),
        mul_bf16x2(a1, scalar_pair),
        mul_bf16x2(a2, scalar_pair),
        mul_bf16x2(a3, scalar_pair),
    )


@cute.jit
def neg_zero_lane_mask(w: Uint32) -> Uint32:
    c8 = Uint32(0x80008000)
    c7 = Uint32(0x7FFF7FFF)
    d = w ^ c8
    nz = ((d & c7) + c7) | d
    return (~nz) & c8


@cute.jit
def sanitize_neg_zero_u4(x0, x1, x2, x3):
    return (
        x0 ^ neg_zero_lane_mask(x0),
        x1 ^ neg_zero_lane_mask(x1),
        x2 ^ neg_zero_lane_mask(x2),
        x3 ^ neg_zero_lane_mask(x3),
    )


@cute.jit
def has_neg_zero_u4(x0, x1, x2, x3):
    m = (
        neg_zero_lane_mask(x0)
        | neg_zero_lane_mask(x1)
        | neg_zero_lane_mask(x2)
        | neg_zero_lane_mask(x3)
    )
    return m != Uint32(0)


@cute.jit
def dup_bf16_u32(gate_u16: Uint32) -> Uint32:
    g = gate_u16 & Uint32(0xFFFF)
    return g | (g << Uint32(16))


@cute.jit
def sum_sq_u4(x0, x1, x2, x3) -> Float32:
    f0, f1 = unpack_bf16x2_to_f32(x0)
    sq = f0 * f0 + f1 * f1
    f2, f3 = unpack_bf16x2_to_f32(x1)
    sq = sq + f2 * f2 + f3 * f3
    f4, f5 = unpack_bf16x2_to_f32(x2)
    sq = sq + f4 * f4 + f5 * f5
    f6, f7 = unpack_bf16x2_to_f32(x3)
    sq = sq + f6 * f6 + f7 * f7
    return sq


@cute.jit
def norm_bf16x2_pair(
    x_pair: Uint32, g_pair: Uint32, inv_rms: Float32, amax_pair: Uint32, collect_amax: cutlass.Constexpr
):
    x0, x1 = unpack_bf16x2_to_f32(x_pair)
    g0, g1 = unpack_bf16x2_to_f32(g_pair)
    y0 = (x0 * inv_rms) * (Float32(1.0) + g0)
    y1 = (x1 * inv_rms) * (Float32(1.0) + g1)
    out = cvt_f32x2_to_bf16x2(y0, y1)
    if cutlass.const_expr(collect_amax):
        amax_pair = max_bf16x2(amax_pair, out & Uint32(0x7FFF7FFF))
    return out, amax_pair


@cute.jit
def norm_u4_bf16(
    x0, x1, x2, x3, g0, g1, g2, g3, inv_rms: Float32, amax_pair: Uint32, collect_amax: cutlass.Constexpr
):
    o0, amax_pair = norm_bf16x2_pair(x0, g0, inv_rms, amax_pair, collect_amax)
    o1, amax_pair = norm_bf16x2_pair(x1, g1, inv_rms, amax_pair, collect_amax)
    o2, amax_pair = norm_bf16x2_pair(x2, g2, inv_rms, amax_pair, collect_amax)
    o3, amax_pair = norm_bf16x2_pair(x3, g3, inv_rms, amax_pair, collect_amax)
    return o0, o1, o2, o3, amax_pair


@cute.jit
def wait_ready_u64(slot_ptr: cute.Pointer, target_epoch: Int64):
    """PeerPullMerge pattern: issue first ld.acquire.sys BEFORE reading %globaltimer."""
    if cute.arch.load(slot_ptr.llvm_ptr, Int64, sem="acquire", scope="sys") < target_epoch:
        start = read_globaltimer()
        spins = Int32(0)
        while cute.arch.load(slot_ptr.llvm_ptr, Int64, sem="acquire", scope="sys") < target_epoch:
            spins = spins + Int32(1)
            if (spins & Int32(0x3FF)) == Int32(0):
                if read_globaltimer() - start > Int64(_WAIT_TIMEOUT_NS):
                    timeout_trap()


@cute.jit
def lamport_poll_u4(addr: Int64):
    x0, x1, x2, x3 = ld_u4_volatile(addr)
    if has_neg_zero_u4(x0, x1, x2, x3):
        start = read_globaltimer()
        spins = Int32(0)
        while has_neg_zero_u4(x0, x1, x2, x3):
            spins = spins + Int32(1)
            if (spins & Int32(0xFFFF)) == Int32(0):
                if read_globaltimer() - start > Int64(_WAIT_TIMEOUT_NS):
                    timeout_trap()
            x0, x1, x2, x3 = ld_u4_volatile(addr)
    return x0, x1, x2, x3


@cute.jit
def finalize_grid_fp8_scale(
    amax_pair: Uint32,
    sh_amax,
    self_ctrl: cute.Pointer,
    scale_out: cute.Tensor,
    warp: Int32,
    lane: Int32,
    tidx: Int32,
    grid_ctas: Int32,
    num_warps: cutlass.Constexpr,
):
    a_lo, a_hi = unpack_bf16x2_to_f32(amax_pair)
    val = cute.arch.fmax(a_lo, a_hi) if hasattr(cute.arch, "fmax") else (a_lo if a_lo > a_hi else a_hi)
    val = cute.arch.warp_reduction_max(val)
    if lane == Int32(0):
        sh_amax[warp] = val
    cute.arch.sync_threads()
    if warp == Int32(0):
        v = Float32(0.0)
        if lane < Int32(num_warps):
            v = sh_amax[lane]
        v = cute.arch.warp_reduction_max(v)
        if tidx == Int32(0):
            amax_ptr = cute.recast_ptr(self_ctrl + CTRL_AMAX_BITS, dtype=Uint32)
            done_ptr = cute.recast_ptr(self_ctrl + CTRL_AMAX_DONE, dtype=Uint32)
            cute.arch.atomic_max(amax_ptr.llvm_ptr, f32_to_u32_bits(v), sem="relaxed", scope="gpu")
            done = cute.arch.atomic_add(done_ptr.llvm_ptr, Uint32(1), sem="acq_rel", scope="gpu")
            if done + Uint32(1) == Uint32(grid_ctas):
                final_bits = cute.arch.atomic_exch(
                    amax_ptr.llvm_ptr, Uint32(0), sem="relaxed", scope="gpu"
                )
                cute.arch.store(done_ptr.llvm_ptr, Uint32(0), cop="wt")
                scale_out[0] = fdiv_rn_f32(u32_bits_to_f32(final_bits), Float32(448.0))


@cute.jit
def mp_grid_barrier(
    self_ctrl: cute.Pointer,
    ctrl_peers: cute.Tensor,
    rank: Int32,
    epoch: Int64,
    tidx: Int32,
    grid_ctas: Int32,
    world: cutlass.Constexpr,
    phase: cutlass.Constexpr,
    advance_epoch: cutlass.Constexpr,
):
    """Monotonic-epoch cross-GPU barrier (PeerPullMerge / MegaMLA pattern).

    Requires grid_ctas <= max_resident_ctas so all CTAs are co-resident.
    """
    cute.arch.sync_threads()
    done_off = CTRL_CTA_DONE0 if cutlass.const_expr(phase == 0) else CTRL_CTA_DONE1
    ready_base = CTRL_READY0 if cutlass.const_expr(phase == 0) else CTRL_READY1
    if tidx == Int32(0):
        done_ptr = cute.recast_ptr(self_ctrl + done_off, dtype=Uint32)
        finished = cute.arch.atomic_add(done_ptr.llvm_ptr, Uint32(1), sem="acq_rel", scope="gpu")
        if finished + Uint32(1) == Uint32(grid_ctas):
            cute.arch.store(done_ptr.llvm_ptr, Uint32(0), cop="wt")
            if cutlass.const_expr(advance_epoch):
                cute.arch.store((self_ctrl + CTRL_EPOCH).llvm_ptr, epoch, cop="wt")
            cute.arch.fence_acq_rel_sys()
            for dst in cutlass.range_constexpr(world):
                peer_c = cute.make_ptr(Int64, ctrl_peers[dst], cute.AddressSpace.gmem, assumed_align=8)
                cute.arch.store(
                    (peer_c + ready_base + Int32(rank) * Int32(16)).llvm_ptr,
                    epoch,
                    sem="relaxed",
                    scope="sys",
                )
    if tidx < Int32(world):
        wait_ready_u64(self_ctrl + ready_base + tidx * Int32(16), epoch)
    cute.arch.sync_threads()


@cute.jit
def load_gate_u16(gates_addr: Int64, row: Int32, g: Int32, hc_mult: cutlass.Constexpr) -> Uint32:
    if cutlass.const_expr(hc_mult == 4):
        packed = ld_u64_global(gates_addr + Int64(row) * Int64(8))
        return Uint32((packed >> Uint64(g * 16)) & Uint64(0xFFFF))
    return ld_u16_global(gates_addr + (Int64(row) * Int64(hc_mult) + Int64(g)) * Int64(2))


@cute.jit
def load_local_sub_u4(
    sub_addr: Int64,
    row_byte_off: Int64,
    total_bytes: Int64,
    packed_dual: cutlass.Constexpr,
):
    v0, v1, v2, v3 = ld_u4_global(sub_addr + row_byte_off)
    if cutlass.const_expr(packed_dual):
        s0, s1, s2, s3 = ld_u4_global(sub_addr + total_bytes + row_byte_off)
        v0, v1, v2, v3 = add_bf16x8(v0, v1, v2, v3, s0, s1, s2, s3)
    return v0, v1, v2, v3


@cute.jit
def ep_gather_load_row_meta(
    topk_ids_addr: Int64,
    topk_weights_addr: Int64,
    row: Int32,
    top_k: Int32,
    global_start: Int32,
    num_local: Int32,
    ids_is_i64: cutlass.Constexpr,
    sh_slots,
    sh_weights,
    sh_num_local,
    tidx: Int32,
):
    if tidx < Int32(32):
        base = Int64(row) * Int64(top_k)
        hit = cutlass.Boolean(False)
        w = Float32(0.0)
        if tidx < top_k:
            if cutlass.const_expr(ids_is_i64):
                id_ptr = cute.make_ptr(
                    Int64, topk_ids_addr + (base + Int64(tidx)) * Int64(8), cute.AddressSpace.gmem, assumed_align=8
                )
                eid = cute.arch.load(id_ptr.llvm_ptr, Int64)
            else:
                id_ptr = cute.make_ptr(
                    Int32, topk_ids_addr + (base + Int64(tidx)) * Int64(4), cute.AddressSpace.gmem, assumed_align=4
                )
                eid = Int64(cute.arch.load(id_ptr.llvm_ptr, Int32))
            if eid >= Int64(global_start) and eid < Int64(global_start + num_local):
                hit = cutlass.Boolean(True)
                wt_ptr = cute.make_ptr(
                    Float32,
                    topk_weights_addr + (base + Int64(tidx)) * Int64(4),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                w = cute.arch.load(wt_ptr.llvm_ptr, Float32)
        mask = Uint32(cute.arch.vote_ballot_sync(hit))
        if hit:
            below = mask & ((Uint32(1) << Uint32(tidx)) - Uint32(1))
            dst = popc_u32(below)
            sh_slots[dst] = Int32(base) + tidx
            sh_weights[dst] = w
        if tidx == Int32(0):
            sh_num_local[0] = popc_u32(mask)


@cute.jit
def ep_gather_reduce_u4(
    down_addr: Int64,
    shared_addr: Int64,
    sh_slots,
    sh_weights,
    n_local: Int32,
    row_bytes: Int64,
    col_byte_off: Int64,
    row_col_byte_off: Int64,
):
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    a4 = Float32(0.0)
    a5 = Float32(0.0)
    a6 = Float32(0.0)
    a7 = Float32(0.0)
    i = Int32(0)
    while i < n_local:
        slot = sh_slots[i]
        w = sh_weights[i]
        v0, v1, v2, v3 = ld_u4_global(down_addr + Int64(slot) * row_bytes + col_byte_off)
        f0, f1 = unpack_bf16x2_to_f32(v0)
        f2, f3 = unpack_bf16x2_to_f32(v1)
        f4, f5 = unpack_bf16x2_to_f32(v2)
        f6, f7 = unpack_bf16x2_to_f32(v3)
        a0 = a0 + f0 * w
        a1 = a1 + f1 * w
        a2 = a2 + f2 * w
        a3 = a3 + f3 * w
        a4 = a4 + f4 * w
        a5 = a5 + f5 * w
        a6 = a6 + f6 * w
        a7 = a7 + f7 * w
        i = i + Int32(1)
    r0 = cvt_f32x2_to_bf16x2(a0, a1)
    r1 = cvt_f32x2_to_bf16x2(a2, a3)
    r2 = cvt_f32x2_to_bf16x2(a4, a5)
    r3 = cvt_f32x2_to_bf16x2(a6, a7)
    s0, s1, s2, s3 = ld_u4_global(shared_addr + row_col_byte_off)
    return add_bf16x8(r0, r1, r2, r3, s0, s1, s2, s3)


# ---------------------------------------------------------------------------
# Helpers for thread/occupancy geometry
# ---------------------------------------------------------------------------
def _threads_for_hidden(hidden: int) -> int:
    assert hidden > 0 and hidden % 8 == 0, f"hidden={hidden} must be a positive multiple of 8"
    row_u4 = hidden // 8
    if row_u4 <= 512 and row_u4 % 32 == 0:
        return row_u4  # e.g. 2560 -> 320 (exact 1 uint4/thread), 1024 -> 128, 2048 -> 256, 4096 -> 512
    return 256


# ---------------------------------------------------------------------------
# Regime 1: Unified Multi-TP 3-Slot Lamport Kernel (TP=2..8, Decode + EP-Gather)
# ---------------------------------------------------------------------------
class TpArHcLamportKernel:
    """Unified multi-TP 3-slot zero-barrier Lamport kernel.

    Covers:
      - TP = 2..8 (W=2 uses native add.rn.bf16x2; W>2 uses canonical FP32 order for bit-exactness)
      - Branch-parallel (hc_mult * rows CTAs) and Row-parallel (min(rows, max_res) CTAs)
      - input_mode in {"single", "packed_dual", "ep_gather"}
      - inject_only=False (Inject + Grouped RMSNorm + optional FP8 scale) and inject_only=True
    """

    def __init__(
        self,
        world: int,
        hidden: int,
        hc_mult: int,
        *,
        branch_parallel: bool,
        input_mode: str,
        inject_only: bool,
        collect_amax: bool,
        enable_pdl: bool,
        ids_is_i64: bool = False,
    ) -> None:
        self.world = world
        self.hidden = hidden
        self.hc_mult = hc_mult
        self.row_u4 = hidden // 8
        self.row_bytes = hidden * 2
        self.threads = _threads_for_hidden(hidden)
        self.num_warps = self.threads // 32
        self.single_col = self.threads == self.row_u4
        self.branch_parallel = branch_parallel and self.single_col
        self.input_mode = input_mode
        self.packed_dual = input_mode == "packed_dual"
        self.ep_gather = input_mode == "ep_gather"
        self.inject_only = inject_only
        self.collect_amax = collect_amax and (not inject_only)
        self.enable_pdl = enable_pdl
        self.ids_is_i64 = ids_is_i64
        self.use_smem_res = (
            self.single_col
            and (not self.branch_parallel)
            and (not self.inject_only)
            and (hc_mult * self.row_bytes <= 32 * 1024)
        )
        self.sh_res_bytes = (hc_mult * self.row_bytes) if self.use_smem_res else 0
        if self.branch_parallel or self.inject_only or self.use_smem_res:
            self.min_blocks_per_mp = 4
        else:
            self.min_blocks_per_mp = 3
        meta_bytes = (
            64
            + hc_mult * self.num_warps * 4
            + hc_mult * 4
            + self.num_warps * 4
            + MAX_TOPK * 8
            + 128
        )
        self.smem_bytes = ((self.sh_res_bytes + meta_bytes + 127) // 128) * 128

    @cute.jit
    def _push_to_peers(
        self,
        lamp_peers: cute.Tensor,
        peer0_lamp_addr: Int64,
        slot_byte_off: Int64,
        plane_bytes: Int64,
        row_col_byte_off: Int64,
        v0: Uint32,
        v1: Uint32,
        v2: Uint32,
        v3: Uint32,
        rank: Int32,
    ):
        world = self.world
        s0, s1, s2, s3 = sanitize_neg_zero_u4(v0, v1, v2, v3)
        if cutlass.const_expr(world == 2):
            st_u4_wt(peer0_lamp_addr + slot_byte_off + row_col_byte_off, s0, s1, s2, s3)
        else:
            for step in cutlass.range_constexpr(1, world):
                dst = rank + Int32(step)
                if dst >= Int32(world):
                    dst = dst - Int32(world)
                dst_plane = rank if rank < dst else (rank - Int32(1))
                dst_addr = (
                    lamp_peers[dst]
                    + slot_byte_off
                    + Int64(dst_plane) * plane_bytes
                    + row_col_byte_off
                )
                st_u4_wt(dst_addr, s0, s1, s2, s3)

    @cute.jit
    def _poll_and_reduce(
        self,
        self_slot_addr: Int64,
        plane_bytes: Int64,
        row_col_byte_off: Int64,
        l0: Uint32,
        l1: Uint32,
        l2: Uint32,
        l3: Uint32,
        rank: Int32,
    ):
        world = self.world
        if cutlass.const_expr(world == 2):
            p0, p1, p2, p3 = lamport_poll_u4(self_slot_addr + row_col_byte_off)
            return add_bf16x8(l0, l1, l2, l3, p0, p1, p2, p3)
        # Canonical rank-ordered FP32 accumulation (+0.0f init) -> 100% bit-exact across ranks.
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        a4 = Float32(0.0)
        a5 = Float32(0.0)
        a6 = Float32(0.0)
        a7 = Float32(0.0)
        for src in cutlass.range_constexpr(world):
            v0 = l0
            v1 = l1
            v2 = l2
            v3 = l3
            if Int32(src) != rank:
                pslot = Int32(src) if Int32(src) < rank else Int32(src - 1)
                v0, v1, v2, v3 = lamport_poll_u4(
                    self_slot_addr + Int64(pslot) * plane_bytes + row_col_byte_off
                )
            f0, f1 = unpack_bf16x2_to_f32(v0)
            f2, f3 = unpack_bf16x2_to_f32(v1)
            f4, f5 = unpack_bf16x2_to_f32(v2)
            f6, f7 = unpack_bf16x2_to_f32(v3)
            a0 = a0 + f0
            a1 = a1 + f1
            a2 = a2 + f2
            a3 = a3 + f3
            a4 = a4 + f4
            a5 = a5 + f5
            a6 = a6 + f6
            a7 = a7 + f7
        return (
            cvt_f32x2_to_bf16x2(a0, a1),
            cvt_f32x2_to_bf16x2(a2, a3),
            cvt_f32x2_to_bf16x2(a4, a5),
            cvt_f32x2_to_bf16x2(a6, a7),
        )

    @cute.jit
    def _advance_and_clear(
        self,
        self_ctrl: cute.Pointer,
        self_clear_addr: Int64,
        slot: Int32,
        rows: Int32,
        clear_rows: Int32,
        plane_bytes: Int64,
        bidx: Int32,
        tidx: Int32,
        grid_ctas: Int32,
    ):
        # Advance Lamport slot from the single last-arriving CTA.
        if tidx == Int32(0):
            done_ptr = cute.recast_ptr(self_ctrl + CTRL_LAMP_DONE, dtype=Uint32)
            done = cute.arch.atomic_add(done_ptr.llvm_ptr, Uint32(1), sem="acq_rel", scope="gpu")
            if done + Uint32(1) == Uint32(grid_ctas):
                next_slot = Int32(0) if slot == Int32(2) else (slot + Int32(1))
                flag_ptr = cute.recast_ptr(self_ctrl + CTRL_LAMP_FLAG, dtype=Int32)
                clr_ptr = cute.recast_ptr(self_ctrl + CTRL_LAMP_CLEAR, dtype=Int32)
                cute.arch.store(flag_ptr.llvm_ptr, next_slot, cop="wt")
                cute.arch.store(clr_ptr.llvm_ptr, rows, cop="wt")
                cute.arch.store(done_ptr.llvm_ptr, Uint32(0), cop="wt")

        # Cooperatively clear previous slot across all (world - 1) peer planes in local L2.
        # Flat 1D striding balances work evenly across ALL CTAs (including branch-parallel).
        if clear_rows > Int32(0):
            nz = Uint32(0x80008000)
            peers = self.world - 1
            plane_clear_u4 = Int64(clear_rows) * Int64(self.row_u4)
            gstride = Int64(grid_ctas) * Int64(self.threads)
            idx = Int64(bidx) * Int64(self.threads) + Int64(tidx)
            if cutlass.const_expr(peers == 1):
                while idx < plane_clear_u4:
                    st_u4_wt(self_clear_addr + idx * Int64(16), nz, nz, nz, nz)
                    idx = idx + gstride
            else:
                total_clear_u4 = Int64(peers) * plane_clear_u4
                while idx < total_clear_u4:
                    p = idx // plane_clear_u4
                    off_u4 = idx - p * plane_clear_u4
                    st_u4_wt(self_clear_addr + p * plane_bytes + off_u4 * Int64(16), nz, nz, nz, nz)
                    idx = idx + gstride

    @cute.jit
    def __call__(
        self,
        hyper_x: cute.Tensor,
        local_sub: cute.Tensor,
        gates: cute.Tensor,
        gamma: cute.Tensor,
        residual_out: cute.Tensor,
        norm_out: cute.Tensor,
        scale_out: cute.Tensor,
        lamp_peers: cute.Tensor,
        ctrl_peers: cute.Tensor,
        down_out: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        self_ctrl_addr: Int64,
        self_lamp_addr: Int64,
        peer0_lamp_addr: Int64,
        rows: Int32,
        rank: Int32,
        plane_bytes: Int64,
        eps: Float32,
        top_k: Int32,
        global_start: Int32,
        num_local: Int32,
        grid_ctas: Int32,
        stream,
    ):
        self.kernel(
            hyper_x,
            local_sub,
            gates,
            gamma,
            residual_out,
            norm_out,
            scale_out,
            lamp_peers,
            ctrl_peers,
            down_out,
            topk_ids,
            topk_weights,
            self_ctrl_addr,
            self_lamp_addr,
            peer0_lamp_addr,
            rows,
            rank,
            plane_bytes,
            eps,
            top_k,
            global_start,
            num_local,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            min_blocks_per_mp=self.min_blocks_per_mp,
            use_pdl=self.enable_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        hyper_x: cute.Tensor,
        local_sub: cute.Tensor,
        gates: cute.Tensor,
        gamma: cute.Tensor,
        residual_out: cute.Tensor,
        norm_out: cute.Tensor,
        scale_out: cute.Tensor,
        lamp_peers: cute.Tensor,
        ctrl_peers: cute.Tensor,
        down_out: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        self_ctrl_addr: Int64,
        self_lamp_addr: Int64,
        peer0_lamp_addr: Int64,
        rows: Int32,
        rank: Int32,
        plane_bytes: Int64,
        eps: Float32,
        top_k: Int32,
        global_start: Int32,
        num_local: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        world = self.world
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        slot_bytes = Int64(world - 1) * plane_bytes
        total_bytes = Int64(rows) * row_bytes

        smem = utils.SmemAllocator()
        sh_res_ptr = cute.recast_ptr(smem.allocate(max(16, self.sh_res_bytes), 16), dtype=Uint32)
        sh_meta = cute.make_tensor(
            cute.recast_ptr(smem.allocate(16, 16), dtype=Int32), cute.make_layout((4,))
        )
        sh_warp = cute.make_tensor(
            cute.recast_ptr(smem.allocate(hc_mult * self.num_warps * 4, 16), dtype=Float32),
            cute.make_layout((hc_mult, self.num_warps)),
        )
        sh_inv_rms = cute.make_tensor(
            cute.recast_ptr(smem.allocate(hc_mult * 4, 16), dtype=Float32),
            cute.make_layout((hc_mult,)),
        )
        sh_amax = cute.make_tensor(
            cute.recast_ptr(smem.allocate(self.num_warps * 4, 16), dtype=Float32),
            cute.make_layout((self.num_warps,)),
        )
        sh_slots = cute.make_tensor(
            cute.recast_ptr(smem.allocate(MAX_TOPK * 4, 16), dtype=Int32),
            cute.make_layout((MAX_TOPK,)),
        )
        sh_weights = cute.make_tensor(
            cute.recast_ptr(smem.allocate(MAX_TOPK * 4, 16), dtype=Float32),
            cute.make_layout((MAX_TOPK,)),
        )
        sh_num_local = cute.make_tensor(
            cute.recast_ptr(smem.allocate(4, 16), dtype=Int32),
            cute.make_layout((1,)),
        )

        x_addr = hyper_x.iterator.toint()
        sub_addr = local_sub.iterator.toint()
        gates_addr = gates.iterator.toint()
        gamma_addr = gamma.iterator.toint()
        res_addr = residual_out.iterator.toint()
        norm_addr = norm_out.iterator.toint()
        down_addr = down_out.iterator.toint()
        ids_addr = topk_ids.iterator.toint()
        wts_addr = topk_weights.iterator.toint()
        self_ctrl = cute.make_ptr(Int64, self_ctrl_addr, cute.AddressSpace.gmem, assumed_align=8)
        self_lamp_base = self_lamp_addr

        if cutlass.const_expr(self.branch_parallel):
            self._kernel_branch_parallel(
                x_addr,
                sub_addr,
                gates_addr,
                gamma_addr,
                res_addr,
                norm_addr,
                down_addr,
                ids_addr,
                wts_addr,
                scale_out,
                lamp_peers,
                self_ctrl,
                self_lamp_base,
                peer0_lamp_addr,
                sh_meta,
                sh_warp,
                sh_inv_rms,
                sh_amax,
                sh_slots,
                sh_weights,
                sh_num_local,
                rows,
                rank,
                plane_bytes,
                slot_bytes,
                total_bytes,
                eps,
                top_k,
                global_start,
                num_local,
                tidx,
                bidx,
                grid_ctas,
                warp,
                lane,
            )
        else:
            self._kernel_row_parallel(
                x_addr,
                sub_addr,
                gates_addr,
                gamma_addr,
                res_addr,
                norm_addr,
                down_addr,
                ids_addr,
                wts_addr,
                scale_out,
                lamp_peers,
                self_ctrl,
                self_lamp_base,
                peer0_lamp_addr,
                sh_res_ptr,
                sh_meta,
                sh_warp,
                sh_inv_rms,
                sh_amax,
                sh_slots,
                sh_weights,
                sh_num_local,
                rows,
                rank,
                plane_bytes,
                slot_bytes,
                total_bytes,
                eps,
                top_k,
                global_start,
                num_local,
                tidx,
                bidx,
                grid_ctas,
                warp,
                lane,
            )

    @cute.jit
    def _kernel_branch_parallel(
        self,
        x_addr: Int64,
        sub_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        down_addr: Int64,
        ids_addr: Int64,
        wts_addr: Int64,
        scale_out: cute.Tensor,
        lamp_peers: cute.Tensor,
        self_ctrl: cute.Pointer,
        self_lamp_base: Int64,
        peer0_lamp_addr: Int64,
        sh_meta,
        sh_warp,
        sh_inv_rms,
        sh_amax,
        sh_slots,
        sh_weights,
        sh_num_local,
        rows: Int32,
        rank: Int32,
        plane_bytes: Int64,
        slot_bytes: Int64,
        total_bytes: Int64,
        eps: Float32,
        top_k: Int32,
        global_start: Int32,
        num_local: Int32,
        tidx: Int32,
        bidx: Int32,
        grid_ctas: Int32,
        warp: Int32,
        lane: Int32,
    ):
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        r = bidx // Int32(hc_mult)
        g = bidx - r * Int32(hc_mult)
        col_byte_off = Int64(tidx) * Int64(16)
        branch_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off

        # Preload operands independent of preceding sublayer during PDL window.
        x0, x1, x2, x3 = ld_u4_global(x_addr + branch_off)
        gate_u16 = load_gate_u16(gates_addr, r, g, hc_mult)
        gm0 = Uint32(0)
        gm1 = Uint32(0)
        gm2 = Uint32(0)
        gm3 = Uint32(0)
        if cutlass.const_expr(not self.inject_only):
            gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + col_byte_off)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.ep_gather):
            ep_gather_load_row_meta(
                ids_addr,
                wts_addr,
                r,
                top_k,
                global_start,
                num_local,
                self.ids_is_i64,
                sh_slots,
                sh_weights,
                sh_num_local,
                tidx,
            )
        if tidx == Int32(0):
            sh_meta[0] = cute.arch.load(
                cute.recast_ptr(self_ctrl + CTRL_LAMP_FLAG, dtype=Int32).llvm_ptr, Int32, cop="cv"
            )
            sh_meta[1] = cute.arch.load(
                cute.recast_ptr(self_ctrl + CTRL_LAMP_CLEAR, dtype=Int32).llvm_ptr, Int32, cop="cv"
            )
        cute.arch.sync_threads()

        slot = sh_meta[0]
        clear_rows = sh_meta[1]
        clear_slot = Int32(2) if slot == Int32(0) else (slot - Int32(1))
        slot_byte_off = Int64(slot) * slot_bytes
        self_slot_addr = self_lamp_base + slot_byte_off
        self_clear_addr = self_lamp_base + Int64(clear_slot) * slot_bytes
        row_col_off = Int64(r) * row_bytes + col_byte_off

        l0 = Uint32(0)
        l1 = Uint32(0)
        l2 = Uint32(0)
        l3 = Uint32(0)
        if cutlass.const_expr(self.ep_gather):
            n_local = sh_num_local[0]
            w_lo = (g * Int32(self.num_warps)) // Int32(hc_mult)
            w_hi = ((g + Int32(1)) * Int32(self.num_warps)) // Int32(hc_mult)
            if warp >= w_lo and warp < w_hi:
                l0, l1, l2, l3 = ep_gather_reduce_u4(
                    down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, col_byte_off, row_col_off
                )
                self._push_to_peers(
                    lamp_peers, peer0_lamp_addr, slot_byte_off, plane_bytes, row_col_off, l0, l1, l2, l3, rank
                )
                self._advance_and_clear(
                    self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas
                )
            else:
                self._advance_and_clear(
                    self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas
                )
                l0, l1, l2, l3 = ep_gather_reduce_u4(
                    down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, col_byte_off, row_col_off
                )
        else:
            l0, l1, l2, l3 = load_local_sub_u4(sub_addr, row_col_off, total_bytes, self.packed_dual)
            push_lo = (g * Int32(self.threads)) // Int32(hc_mult)
            push_hi = ((g + Int32(1)) * Int32(self.threads)) // Int32(hc_mult)
            if tidx >= push_lo and tidx < push_hi:
                self._push_to_peers(
                    lamp_peers, peer0_lamp_addr, slot_byte_off, plane_bytes, row_col_off, l0, l1, l2, l3, rank
                )
            self._advance_and_clear(
                self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas
            )

        sub0, sub1, sub2, sub3 = self._poll_and_reduce(
            self_slot_addr, plane_bytes, row_col_off, l0, l1, l2, l3, rank
        )
        g_dup = dup_bf16_u32(gate_u16)
        i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
        r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)

        if cutlass.const_expr(self.inject_only):
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            st_u4_global(res_addr + branch_off, r0, r1, r2, r3)
        else:
            st_u4_global(res_addr + branch_off, r0, r1, r2, r3)
            # Reduce sum of squares across warps using sh_warp[0, :]
            sq = cute.arch.warp_reduction_sum(sum_sq_u4(r0, r1, r2, r3))
            if lane == Int32(0):
                sh_warp[0, warp] = sq
            cute.arch.sync_threads()
            if warp == Int32(0):
                v = Float32(0.0)
                if lane < Int32(self.num_warps):
                    v = sh_warp[0, lane]
                v = cute.arch.warp_reduction_sum(v)
                if lane == Int32(0):
                    sh_inv_rms[0] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
            cute.arch.sync_threads()
            inv_rms = sh_inv_rms[0]
            amax_pair = Uint32(0)
            n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                r0, r1, r2, r3, gm0, gm1, gm2, gm3, inv_rms, amax_pair, self.collect_amax
            )
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            st_u4_global(norm_addr + branch_off, n0, n1, n2, n3)
            if cutlass.const_expr(self.collect_amax):
                finalize_grid_fp8_scale(
                    amax_pair, sh_amax, self_ctrl, scale_out, warp, lane, tidx, grid_ctas, self.num_warps
                )

    @cute.jit
    def _kernel_row_parallel(
        self,
        x_addr: Int64,
        sub_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        down_addr: Int64,
        ids_addr: Int64,
        wts_addr: Int64,
        scale_out: cute.Tensor,
        lamp_peers: cute.Tensor,
        self_ctrl: cute.Pointer,
        self_lamp_base: Int64,
        peer0_lamp_addr: Int64,
        sh_res_ptr: cute.Pointer,
        sh_meta,
        sh_warp,
        sh_inv_rms,
        sh_amax,
        sh_slots,
        sh_weights,
        sh_num_local,
        rows: Int32,
        rank: Int32,
        plane_bytes: Int64,
        slot_bytes: Int64,
        total_bytes: Int64,
        eps: Float32,
        top_k: Int32,
        global_start: Int32,
        num_local: Int32,
        tidx: Int32,
        bidx: Int32,
        grid_ctas: Int32,
        warp: Int32,
        lane: Int32,
    ):
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        if tidx == Int32(0):
            sh_meta[0] = cute.arch.load(
                cute.recast_ptr(self_ctrl + CTRL_LAMP_FLAG, dtype=Int32).llvm_ptr, Int32, cop="cv"
            )
            sh_meta[1] = cute.arch.load(
                cute.recast_ptr(self_ctrl + CTRL_LAMP_CLEAR, dtype=Int32).llvm_ptr, Int32, cop="cv"
            )
        cute.arch.sync_threads()

        slot = sh_meta[0]
        clear_rows = sh_meta[1]
        clear_slot = Int32(2) if slot == Int32(0) else (slot - Int32(1))
        slot_byte_off = Int64(slot) * slot_bytes
        self_slot_addr = self_lamp_base + slot_byte_off
        self_clear_addr = self_lamp_base + Int64(clear_slot) * slot_bytes

        # Phase 1: Push all assigned rows over NVLink (cache first row in regs when single_col).
        ls0 = Uint32(0)
        ls1 = Uint32(0)
        ls2 = Uint32(0)
        ls3 = Uint32(0)
        r = bidx
        while r < rows:
            n_local_p1 = Int32(0)
            if cutlass.const_expr(self.ep_gather):
                ep_gather_load_row_meta(
                    ids_addr,
                    wts_addr,
                    r,
                    top_k,
                    global_start,
                    num_local,
                    self.ids_is_i64,
                    sh_slots,
                    sh_weights,
                    sh_num_local,
                    tidx,
                )
                cute.arch.sync_threads()
                n_local_p1 = sh_num_local[0]
            col = tidx
            while col < Int32(self.row_u4):
                p1_col_off = Int64(col) * Int64(16)
                p1_rc_off = Int64(r) * row_bytes + p1_col_off
                if cutlass.const_expr(self.ep_gather):
                    v0, v1, v2, v3 = ep_gather_reduce_u4(
                        down_addr, sub_addr, sh_slots, sh_weights, n_local_p1, row_bytes, p1_col_off, p1_rc_off
                    )
                else:
                    v0, v1, v2, v3 = load_local_sub_u4(sub_addr, p1_rc_off, total_bytes, self.packed_dual)
                self._push_to_peers(
                    lamp_peers, peer0_lamp_addr, slot_byte_off, plane_bytes, p1_rc_off, v0, v1, v2, v3, rank
                )
                if cutlass.const_expr(self.single_col):
                    if r == bidx:
                        ls0, ls1, ls2, ls3 = v0, v1, v2, v3
                col = col + Int32(self.threads)
            if cutlass.const_expr(self.ep_gather):
                cute.arch.sync_threads()
            r = r + grid_ctas

        # Phase 2: Advance slot + clear previous slot overlapped with NVLink flight.
        self._advance_and_clear(
            self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas
        )

        # Phase 3: Poll peer planes, reduce, and run shared HC Epilogue.
        amax_pair = Uint32(0)
        r3 = bidx
        while r3 < rows:
            n_local_p3 = Int32(0)
            if cutlass.const_expr(self.ep_gather):
                if not (cutlass.const_expr(self.single_col) and r3 == bidx):
                    ep_gather_load_row_meta(
                        ids_addr,
                        wts_addr,
                        r3,
                        top_k,
                        global_start,
                        num_local,
                        self.ids_is_i64,
                        sh_slots,
                        sh_weights,
                        sh_num_local,
                        tidx,
                    )
                    cute.arch.sync_threads()
                n_local_p3 = sh_num_local[0]

            if cutlass.const_expr(self.single_col):
                amax_pair = self._row_parallel_epilogue_single_col(
                    r3,
                    bidx,
                    rows,
                    grid_ctas,
                    ls0,
                    ls1,
                    ls2,
                    ls3,
                    x_addr,
                    sub_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    down_addr,
                    self_slot_addr,
                    sh_res_ptr,
                    sh_warp,
                    sh_inv_rms,
                    sh_slots,
                    sh_weights,
                    n_local_p3,
                    plane_bytes,
                    total_bytes,
                    eps,
                    rank,
                    amax_pair,
                    warp,
                    lane,
                    tidx,
                )
            else:
                amax_pair = self._row_parallel_epilogue_general(
                    r3,
                    x_addr,
                    sub_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    down_addr,
                    self_slot_addr,
                    sh_warp,
                    sh_inv_rms,
                    sh_slots,
                    sh_weights,
                    n_local_p3,
                    plane_bytes,
                    total_bytes,
                    eps,
                    rank,
                    amax_pair,
                    warp,
                    lane,
                    tidx,
                )
            if cutlass.const_expr(self.ep_gather):
                cute.arch.sync_threads()
            r3 = r3 + grid_ctas

        if cutlass.const_expr(self.enable_pdl and (not self.single_col or self.inject_only)):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.collect_amax):
            finalize_grid_fp8_scale(
                amax_pair, sh_amax, self_ctrl, scale_out, warp, lane, tidx, grid_ctas, self.num_warps
            )

    @cute.jit
    def _row_parallel_epilogue_single_col(
        self,
        r: Int32,
        bidx: Int32,
        rows: Int32,
        grid_ctas: Int32,
        ls0: Uint32,
        ls1: Uint32,
        ls2: Uint32,
        ls3: Uint32,
        x_addr: Int64,
        sub_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        down_addr: Int64,
        self_slot_addr: Int64,
        sh_res_ptr: cute.Pointer,
        sh_warp,
        sh_inv_rms,
        sh_slots,
        sh_weights,
        n_local: Int32,
        plane_bytes: Int64,
        total_bytes: Int64,
        eps: Float32,
        rank: Int32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
    ) -> Uint32:
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        col_byte_off = Int64(tidx) * Int64(16)
        row_col_off = Int64(r) * row_bytes + col_byte_off
        l0 = Uint32(0)
        l1 = Uint32(0)
        l2 = Uint32(0)
        l3 = Uint32(0)
        if r == bidx:
            l0, l1, l2, l3 = ls0, ls1, ls2, ls3
        elif cutlass.const_expr(self.ep_gather):
            l0, l1, l2, l3 = ep_gather_reduce_u4(
                down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, col_byte_off, row_col_off
            )
        else:
            l0, l1, l2, l3 = load_local_sub_u4(sub_addr, row_col_off, total_bytes, self.packed_dual)
        sub0, sub1, sub2, sub3 = self._poll_and_reduce(
            self_slot_addr, plane_bytes, row_col_off, l0, l1, l2, l3, rank
        )
        packed_gate = Uint64(0)
        if cutlass.const_expr(hc_mult == 4):
            packed_gate = ld_u64_global(gates_addr + Int64(r) * Int64(8))

        if cutlass.const_expr(self.inject_only):
            for g in cutlass.range_constexpr(hc_mult):
                out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
                if cutlass.const_expr(hc_mult == 4):
                    g_dup = dup_bf16_u32(Uint32((packed_gate >> Uint64(g * 16)) & Uint64(0xFFFF)))
                else:
                    g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
                x0, x1, x2, x3 = ld_u4_global(x_addr + out_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + out_off, r0, r1, r2, r3)
            return amax_pair

        if cutlass.const_expr(self.use_smem_res):
            for g in cutlass.range_constexpr(hc_mult):
                out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
                if cutlass.const_expr(hc_mult == 4):
                    g_dup = dup_bf16_u32(Uint32((packed_gate >> Uint64(g * 16)) & Uint64(0xFFFF)))
                else:
                    g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
                x0, x1, x2, x3 = ld_u4_global(x_addr + out_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + out_off, r0, r1, r2, r3)
                st_u4_smem(sh_res_ptr + (Int32(g) * Int32(self.threads) + tidx) * Int32(4), r0, r1, r2, r3)
                sq = cute.arch.warp_reduction_sum(sum_sq_u4(r0, r1, r2, r3))
                if lane == Int32(0):
                    sh_warp[g, warp] = sq
        else:
            res_rmem = cute.make_rmem_tensor(cute.make_layout((hc_mult, 4)), Uint32)
            for g in cutlass.range_constexpr(hc_mult):
                out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
                if cutlass.const_expr(hc_mult == 4):
                    g_dup = dup_bf16_u32(Uint32((packed_gate >> Uint64(g * 16)) & Uint64(0xFFFF)))
                else:
                    g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
                x0, x1, x2, x3 = ld_u4_global(x_addr + out_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + out_off, r0, r1, r2, r3)
                res_rmem[g, 0] = r0
                res_rmem[g, 1] = r1
                res_rmem[g, 2] = r2
                res_rmem[g, 3] = r3
                sq = cute.arch.warp_reduction_sum(sum_sq_u4(r0, r1, r2, r3))
                if lane == Int32(0):
                    sh_warp[g, warp] = sq
        cute.arch.sync_threads()
        if warp < Int32(hc_mult):
            v = Float32(0.0)
            if lane < Int32(self.num_warps):
                v = sh_warp[warp, lane]
            v = cute.arch.warp_reduction_sum(v)
            if lane == Int32(0):
                sh_inv_rms[warp] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
        cute.arch.sync_threads()
        for g in cutlass.range_constexpr(hc_mult):
            out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
            gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + col_byte_off)
            if cutlass.const_expr(self.use_smem_res):
                rr0, rr1, rr2, rr3 = ld_u4_smem(
                    sh_res_ptr + (Int32(g) * Int32(self.threads) + tidx) * Int32(4)
                )
            else:
                rr0, rr1, rr2, rr3 = res_rmem[g, 0], res_rmem[g, 1], res_rmem[g, 2], res_rmem[g, 3]
            n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                rr0, rr1, rr2, rr3, gm0, gm1, gm2, gm3, sh_inv_rms[g], amax_pair, self.collect_amax
            )
            if cutlass.const_expr(self.enable_pdl and g == hc_mult - 1):
                if r + grid_ctas >= rows:
                    cute.arch.griddepcontrol_launch_dependents()
            st_u4_global(norm_addr + out_off, n0, n1, n2, n3)
        return amax_pair

    @cute.jit
    def _row_parallel_epilogue_general(
        self,
        r: Int32,
        x_addr: Int64,
        sub_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        down_addr: Int64,
        self_slot_addr: Int64,
        sh_warp,
        sh_inv_rms,
        sh_slots,
        sh_weights,
        n_local: Int32,
        plane_bytes: Int64,
        total_bytes: Int64,
        eps: Float32,
        rank: Int32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
    ) -> Uint32:
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        for g in cutlass.range_constexpr(hc_mult):
            g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
            sq_acc = Float32(0.0)
            c1 = tidx
            while c1 < Int32(self.row_u4):
                c1_off = Int64(c1) * Int64(16)
                rc1_off = Int64(r) * row_bytes + c1_off
                if cutlass.const_expr(self.ep_gather):
                    l0, l1, l2, l3 = ep_gather_reduce_u4(
                        down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, c1_off, rc1_off
                    )
                else:
                    l0, l1, l2, l3 = load_local_sub_u4(sub_addr, rc1_off, total_bytes, self.packed_dual)
                sub0, sub1, sub2, sub3 = self._poll_and_reduce(
                    self_slot_addr, plane_bytes, rc1_off, l0, l1, l2, l3, rank
                )
                o1_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c1_off
                x0, x1, x2, x3 = ld_u4_global(x_addr + o1_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + o1_off, r0, r1, r2, r3)
                if cutlass.const_expr(not self.inject_only):
                    sq_acc = sq_acc + sum_sq_u4(r0, r1, r2, r3)
                c1 = c1 + Int32(self.threads)
            if cutlass.const_expr(not self.inject_only):
                sq = cute.arch.warp_reduction_sum(sq_acc)
                if lane == Int32(0):
                    sh_warp[0, warp] = sq
                cute.arch.sync_threads()
                if warp == Int32(0):
                    v = Float32(0.0)
                    if lane < Int32(self.num_warps):
                        v = sh_warp[0, lane]
                    v = cute.arch.warp_reduction_sum(v)
                    if lane == Int32(0):
                        sh_inv_rms[0] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
                cute.arch.sync_threads()
                inv_rms = sh_inv_rms[0]
                c2 = tidx
                while c2 < Int32(self.row_u4):
                    c2_off = Int64(c2) * Int64(16)
                    o2_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c2_off
                    rb0, rb1, rb2, rb3 = ld_u4_global(res_addr + o2_off)
                    gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + c2_off)
                    n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                        rb0, rb1, rb2, rb3, gm0, gm1, gm2, gm3, inv_rms, amax_pair, self.collect_amax
                    )
                    st_u4_global(norm_addr + o2_off, n0, n1, n2, n3)
                    c2 = c2 + Int32(self.threads)
        return amax_pair


# ---------------------------------------------------------------------------
# Regime 2: Unified Monotonic-Epoch 2-Slot Kernel (NVLS Two-Shot & TMA Pull)
# ---------------------------------------------------------------------------
class TpArHcEpoch2SlotKernel:
    """Unified 2-slot ping-pong monotonic-epoch kernel for TP=2..8 Prefill.

    transport == "nvls_twoshot":
      Stage -> Barrier 1 -> Disjoint 1/W (multimem.ld_reduce + multimem.st) -> Barrier 2 -> Local HC Epilogue.
    transport == "tma_pull":
      Stage -> Barrier 1 -> Double-buffered TMA cp.async.bulk peer pull overlapped with HC Epilogue.
    """

    def __init__(
        self,
        world: int,
        hidden: int,
        hc_mult: int,
        *,
        transport: str,
        packed_dual: bool,
        inject_only: bool,
        collect_amax: bool,
        enable_pdl: bool,
    ) -> None:
        assert transport in ("nvls_twoshot", "tma_pull", "tma_twoshot")
        self.world = world
        self.hidden = hidden
        self.hc_mult = hc_mult
        self.row_u4 = hidden // 8
        self.row_bytes = hidden * 2
        self.threads = _threads_for_hidden(hidden)
        self.num_warps = self.threads // 32
        self.single_col = self.threads == self.row_u4
        self.transport = transport
        self.is_tma = transport in ("tma_pull", "tma_twoshot")
        self.packed_dual = packed_dual
        self.inject_only = inject_only
        self.collect_amax = collect_amax and (not inject_only)
        self.enable_pdl = enable_pdl

        if self.is_tma:
            peer_row_bytes = (world - 1) * self.row_bytes
            self.stages = 2 if (2 * peer_row_bytes <= 180 * 1024) else 1
            self.tma_buf_bytes = self.stages * peer_row_bytes
        else:
            self.stages = 0
            self.tma_buf_bytes = 0

        if transport == "tma_twoshot":
            # Phase 1 uses stages*(W-1)*row_bytes; Phase 2 (after Barrier 2) overlays
            # stages*1*row_bytes (for single-owner AllGather) + sh_res_bytes!
            p2_tma_bytes = self.stages * self.row_bytes
            self.use_smem_res = (
                self.single_col
                and (not self.inject_only)
                and (p2_tma_bytes + hc_mult * self.row_bytes <= 64 * 1024)
            )
            self.sh_res_bytes = (hc_mult * self.row_bytes) if self.use_smem_res else 0
            self.tma_overlay_bytes = max(self.tma_buf_bytes, p2_tma_bytes + self.sh_res_bytes)
            data_smem_bytes = self.tma_overlay_bytes
        else:
            self.use_smem_res = (
                self.single_col
                and (not self.inject_only)
                and (self.tma_buf_bytes + hc_mult * self.row_bytes <= 64 * 1024)
            )
            self.sh_res_bytes = (hc_mult * self.row_bytes) if self.use_smem_res else 0
            self.tma_overlay_bytes = self.tma_buf_bytes
            data_smem_bytes = self.tma_buf_bytes + self.sh_res_bytes

        # Static/dynamic SMEM size (align to 128B)
        meta_bytes = (
            128  # epoch + 4 mbarriers
            + hc_mult * self.num_warps * 4
            + hc_mult * 4
            + self.num_warps * 4
            + 256
        )
        self.smem_bytes = ((data_smem_bytes + meta_bytes + 127) // 128) * 128

        # Co-resident min_blocks_per_mp guarantee (Hopper has 228 KB SMEM/SM):
        # NVLS / TMA Two-Shot use 3 blocks/SM (64 regs/thread -> minimal/zero stack spill);
        # One-Shot TMA PeerPull uses 4 blocks/SM when SMEM <= 40 KB (312 CTAs saturates HBM3).
        if self.transport in ("nvls_twoshot", "tma_twoshot") and not self.inject_only:
            self.min_blocks_per_mp = 3
        elif self.smem_bytes <= 40 * 1024:
            self.min_blocks_per_mp = 4
        elif self.smem_bytes <= 64 * 1024:
            self.min_blocks_per_mp = 3
        elif self.smem_bytes <= 96 * 1024:
            self.min_blocks_per_mp = 2
        else:
            self.min_blocks_per_mp = 1

    @cute.jit
    def _tma_issue_owner_row(
        self,
        buf_peers: cute.Tensor,
        tma_smem_bf16: cute.Pointer,
        barriers: cute.Pointer,
        slot_byte_off: Int64,
        row: Int32,
        chunk: Int32,
        stage: Int32,
    ):
        hidden = self.hidden
        row_bytes = self.row_bytes
        owner = row // chunk
        mbar = barriers + Int32(2) + stage
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, row_bytes)
            copy_atom = cute.make_copy_atom(
                cpasync.CopyBulkG2SOp(), BFloat16, num_bits_per_copy=row_bytes * 8
            )
            row_layout = cute.make_layout((hidden,))
            g_ptr = (
                cute.make_ptr(
                    BFloat16,
                    buf_peers[owner] + slot_byte_off,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                + Int64(row) * Int64(hidden)
            )
            s_ptr = tma_smem_bf16 + Int64(stage) * Int64(hidden)
            cute.copy(
                copy_atom,
                cute.make_tensor(g_ptr, row_layout),
                cute.make_tensor(s_ptr, row_layout),
                mbar_ptr=mbar,
            )

    @cute.jit
    def _tma_issue_row(
        self,
        buf_peers: cute.Tensor,
        tma_smem_bf16: cute.Pointer,
        barriers: cute.Pointer,
        slot_byte_off: Int64,
        row: Int32,
        stage: Int32,
        rank: Int32,
    ):
        world = self.world
        hidden = self.hidden
        row_bytes = self.row_bytes
        mbar = barriers + stage
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, (world - 1) * row_bytes)
            copy_atom = cute.make_copy_atom(
                cpasync.CopyBulkG2SOp(), BFloat16, num_bits_per_copy=row_bytes * 8
            )
            row_layout = cute.make_layout((hidden,))
            row_elem_off = Int64(row) * Int64(hidden)
            for step in cutlass.range_constexpr(1, world):
                src_rank = rank + Int32(step)
                if src_rank >= Int32(world):
                    src_rank = src_rank - Int32(world)
                pslot = src_rank if src_rank < rank else (src_rank - Int32(1))
                g_ptr = (
                    cute.make_ptr(
                        BFloat16,
                        buf_peers[src_rank] + slot_byte_off,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    + row_elem_off
                )
                s_ptr = tma_smem_bf16 + (Int64(stage) * Int64(world - 1) + Int64(pslot)) * Int64(hidden)
                cute.copy(
                    copy_atom,
                    cute.make_tensor(g_ptr, row_layout),
                    cute.make_tensor(s_ptr, row_layout),
                    mbar_ptr=mbar,
                )

    @cute.jit
    def _reduce_tma_stage_col(
        self,
        tma_smem_bf16: cute.Pointer,
        stage: Int32,
        col: Int32,
        l0: Uint32,
        l1: Uint32,
        l2: Uint32,
        l3: Uint32,
        rank: Int32,
    ):
        world = self.world
        hidden = self.hidden
        if cutlass.const_expr(world == 2):
            p_ptr = tma_smem_bf16 + Int64(stage) * Int64(hidden) + Int64(col) * Int64(8)
            p0, p1, p2, p3 = ld_u4_smem(p_ptr)
            return add_bf16x8(l0, l1, l2, l3, p0, p1, p2, p3)
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        a4 = Float32(0.0)
        a5 = Float32(0.0)
        a6 = Float32(0.0)
        a7 = Float32(0.0)
        stage_base = Int64(stage) * Int64(world - 1) * Int64(hidden) + Int64(col) * Int64(8)
        for src in cutlass.range_constexpr(world):
            v0 = l0
            v1 = l1
            v2 = l2
            v3 = l3
            if Int32(src) != rank:
                pslot = Int32(src) if Int32(src) < rank else Int32(src - 1)
                v0, v1, v2, v3 = ld_u4_smem(tma_smem_bf16 + stage_base + Int64(pslot) * Int64(hidden))
            f0, f1 = unpack_bf16x2_to_f32(v0)
            f2, f3 = unpack_bf16x2_to_f32(v1)
            f4, f5 = unpack_bf16x2_to_f32(v2)
            f6, f7 = unpack_bf16x2_to_f32(v3)
            a0 = a0 + f0
            a1 = a1 + f1
            a2 = a2 + f2
            a3 = a3 + f3
            a4 = a4 + f4
            a5 = a5 + f5
            a6 = a6 + f6
            a7 = a7 + f7
        return (
            cvt_f32x2_to_bf16x2(a0, a1),
            cvt_f32x2_to_bf16x2(a2, a3),
            cvt_f32x2_to_bf16x2(a4, a5),
            cvt_f32x2_to_bf16x2(a6, a7),
        )

    @cute.jit
    def _hc_epilogue_single_col(
        self,
        r: Int32,
        rows: Int32,
        grid_ctas: Int32,
        sub0: Uint32,
        sub1: Uint32,
        sub2: Uint32,
        sub3: Uint32,
        x_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        sh_res_ptr: cute.Pointer,
        sh_warp,
        sh_inv_rms,
        amax_pair: Uint32,
        eps: Float32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
    ) -> Uint32:
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        col_byte_off = Int64(tidx) * Int64(16)
        packed_gate = Uint64(0)
        if cutlass.const_expr(hc_mult == 4):
            packed_gate = ld_u64_global(gates_addr + Int64(r) * Int64(8))

        if cutlass.const_expr(self.inject_only):
            for g in cutlass.range_constexpr(hc_mult):
                out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
                if cutlass.const_expr(hc_mult == 4):
                    g_dup = dup_bf16_u32(Uint32((packed_gate >> Uint64(g * 16)) & Uint64(0xFFFF)))
                else:
                    g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
                x0, x1, x2, x3 = ld_u4_global(x_addr + out_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + out_off, r0, r1, r2, r3)
            return amax_pair

        if cutlass.const_expr(self.use_smem_res):
            for g in cutlass.range_constexpr(hc_mult):
                out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
                if cutlass.const_expr(hc_mult == 4):
                    g_dup = dup_bf16_u32(Uint32((packed_gate >> Uint64(g * 16)) & Uint64(0xFFFF)))
                else:
                    g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
                x0, x1, x2, x3 = ld_u4_global(x_addr + out_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + out_off, r0, r1, r2, r3)
                st_u4_smem(sh_res_ptr + (Int32(g) * Int32(self.threads) + tidx) * Int32(4), r0, r1, r2, r3)
                sq = cute.arch.warp_reduction_sum(sum_sq_u4(r0, r1, r2, r3))
                if lane == Int32(0):
                    sh_warp[g, warp] = sq
        else:
            res_rmem = cute.make_rmem_tensor(cute.make_layout((hc_mult, 4)), Uint32)
            for g in cutlass.range_constexpr(hc_mult):
                out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
                if cutlass.const_expr(hc_mult == 4):
                    g_dup = dup_bf16_u32(Uint32((packed_gate >> Uint64(g * 16)) & Uint64(0xFFFF)))
                else:
                    g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
                x0, x1, x2, x3 = ld_u4_global(x_addr + out_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + out_off, r0, r1, r2, r3)
                res_rmem[g, 0] = r0
                res_rmem[g, 1] = r1
                res_rmem[g, 2] = r2
                res_rmem[g, 3] = r3
                sq = cute.arch.warp_reduction_sum(sum_sq_u4(r0, r1, r2, r3))
                if lane == Int32(0):
                    sh_warp[g, warp] = sq
        cute.arch.sync_threads()
        if warp < Int32(hc_mult):
            v = Float32(0.0)
            if lane < Int32(self.num_warps):
                v = sh_warp[warp, lane]
            v = cute.arch.warp_reduction_sum(v)
            if lane == Int32(0):
                sh_inv_rms[warp] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
        cute.arch.sync_threads()
        for g in cutlass.range_constexpr(hc_mult):
            out_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off
            gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + col_byte_off)
            if cutlass.const_expr(self.use_smem_res):
                rr0, rr1, rr2, rr3 = ld_u4_smem(
                    sh_res_ptr + (Int32(g) * Int32(self.threads) + tidx) * Int32(4)
                )
            else:
                rr0, rr1, rr2, rr3 = res_rmem[g, 0], res_rmem[g, 1], res_rmem[g, 2], res_rmem[g, 3]
            n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                rr0, rr1, rr2, rr3, gm0, gm1, gm2, gm3, sh_inv_rms[g], amax_pair, self.collect_amax
            )
            if cutlass.const_expr(self.enable_pdl and g == hc_mult - 1):
                if r + grid_ctas >= rows:
                    cute.arch.griddepcontrol_launch_dependents()
            st_u4_global(norm_addr + out_off, n0, n1, n2, n3)
        return amax_pair

    @cute.jit
    def __call__(
        self,
        hyper_x: cute.Tensor,
        local_sub: cute.Tensor,
        gates: cute.Tensor,
        gamma: cute.Tensor,
        residual_out: cute.Tensor,
        norm_out: cute.Tensor,
        scale_out: cute.Tensor,
        buf_peers: cute.Tensor,
        ctrl_peers: cute.Tensor,
        self_ctrl_addr: Int64,
        self_buf_addr: Int64,
        mc_base: Int64,
        slot_bytes: Int64,
        rows: Int32,
        rank: Int32,
        eps: Float32,
        grid_ctas: Int32,
        stream,
    ):
        self.kernel(
            hyper_x,
            local_sub,
            gates,
            gamma,
            residual_out,
            norm_out,
            scale_out,
            buf_peers,
            ctrl_peers,
            self_ctrl_addr,
            self_buf_addr,
            mc_base,
            slot_bytes,
            rows,
            rank,
            eps,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            min_blocks_per_mp=self.min_blocks_per_mp,
            use_pdl=self.enable_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        hyper_x: cute.Tensor,
        local_sub: cute.Tensor,
        gates: cute.Tensor,
        gamma: cute.Tensor,
        residual_out: cute.Tensor,
        norm_out: cute.Tensor,
        scale_out: cute.Tensor,
        buf_peers: cute.Tensor,
        ctrl_peers: cute.Tensor,
        self_ctrl_addr: Int64,
        self_buf_addr: Int64,
        mc_base: Int64,
        slot_bytes: Int64,
        rows: Int32,
        rank: Int32,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        world = self.world
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        total_bytes = Int64(rows) * row_bytes

        smem = utils.SmemAllocator()
        tma_smem_bf16 = cute.recast_ptr(
            smem.allocate(max(128, self.tma_overlay_bytes), 128), dtype=BFloat16
        )
        if cutlass.const_expr(self.transport == "tma_twoshot"):
            sh_res_ptr = cute.recast_ptr(
                tma_smem_bf16 + Int64(self.stages) * Int64(self.hidden), dtype=Uint32
            )
        else:
            sh_res_ptr = cute.recast_ptr(
                smem.allocate(max(16, self.sh_res_bytes), 16), dtype=Uint32
            )
        barriers = cute.recast_ptr(smem.allocate(32, 8), dtype=Int64)
        sh_epoch = cute.make_tensor(
            cute.recast_ptr(smem.allocate(8, 8), dtype=Int64), cute.make_layout((1,))
        )
        sh_warp = cute.make_tensor(
            cute.recast_ptr(smem.allocate(hc_mult * self.num_warps * 4, 16), dtype=Float32),
            cute.make_layout((hc_mult, self.num_warps)),
        )
        sh_inv_rms = cute.make_tensor(
            cute.recast_ptr(smem.allocate(hc_mult * 4, 16), dtype=Float32),
            cute.make_layout((hc_mult,)),
        )
        sh_amax = cute.make_tensor(
            cute.recast_ptr(smem.allocate(self.num_warps * 4, 16), dtype=Float32),
            cute.make_layout((self.num_warps,)),
        )

        sub_addr = local_sub.iterator.toint()
        self_ctrl = cute.make_ptr(Int64, self_ctrl_addr, cute.AddressSpace.gmem, assumed_align=8)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        if tidx == Int32(0):
            sh_epoch[0] = cute.arch.load((self_ctrl + CTRL_EPOCH).llvm_ptr, Int64, cop="cv") + Int64(1)
            if cutlass.const_expr(self.is_tma):
                cute.arch.mbarrier_init(barriers, 1)
                if cutlass.const_expr(self.stages == 2):
                    cute.arch.mbarrier_init(barriers + Int32(1), 1)
                if cutlass.const_expr(self.transport == "tma_twoshot"):
                    cute.arch.mbarrier_init(barriers + Int32(2), 1)
                    if cutlass.const_expr(self.stages == 2):
                        cute.arch.mbarrier_init(barriers + Int32(3), 1)
        if cutlass.const_expr(self.is_tma):
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        epoch = sh_epoch[0]
        slot_byte_off = (epoch & Int64(1)) * slot_bytes
        self_slot_addr = self_buf_addr + slot_byte_off

        # Phase 0: Stage local (pre-summed if packed_dual) into self_slot with st.global.cg
        # (bypasses L1 for cross-GPU/NVSwitch coherency while staying hot in L2 cache!).
        ls0 = Uint32(0)
        ls1 = Uint32(0)
        ls2 = Uint32(0)
        ls3 = Uint32(0)
        if cutlass.const_expr(self.transport != "tma_pull"):
            total_u4 = Int64(rows) * Int64(self.row_u4)
            gstride = Int64(grid_ctas) * Int64(self.threads)
            u0 = Int64(bidx) * Int64(self.threads) + Int64(tidx)
            while u0 < total_u4:
                off0 = u0 * Int64(16)
                a0, a1, a2, a3 = load_local_sub_u4(sub_addr, off0, total_bytes, self.packed_dual)
                st_u4_cg(self_slot_addr + off0, a0, a1, a2, a3)
                u0 = u0 + gstride
        else:
            r = bidx
            while r < rows:
                col = tidx
                while col < Int32(self.row_u4):
                    row_col_off = Int64(r) * row_bytes + Int64(col) * Int64(16)
                    v0, v1, v2, v3 = load_local_sub_u4(sub_addr, row_col_off, total_bytes, self.packed_dual)
                    st_u4_cg(self_slot_addr + row_col_off, v0, v1, v2, v3)
                    if cutlass.const_expr(self.single_col):
                        if r == bidx:
                            ls0, ls1, ls2, ls3 = v0, v1, v2, v3
                    col = col + Int32(self.threads)
                r = r + grid_ctas

        # Barrier 1: All ranks staged + advance CTRL_EPOCH once all CTAs have read it.
        mp_grid_barrier(
            self_ctrl, ctrl_peers, rank, epoch, tidx, grid_ctas, world, phase=0, advance_epoch=True
        )

        amax_pair = Uint32(0)

        if cutlass.const_expr(self.transport == "nvls_twoshot"):
            amax_pair = self._run_nvls_twoshot(
                self_ctrl,
                ctrl_peers,
                mc_base,
                slot_byte_off,
                self_slot_addr,
                hyper_x,
                gates,
                gamma,
                residual_out,
                norm_out,
                sh_res_ptr,
                sh_warp,
                sh_inv_rms,
                rows,
                rank,
                epoch,
                eps,
                amax_pair,
                warp,
                lane,
                tidx,
                bidx,
                grid_ctas,
            )
        elif cutlass.const_expr(self.transport == "tma_twoshot"):
            amax_pair = self._run_tma_twoshot(
                self_ctrl,
                ctrl_peers,
                buf_peers,
                tma_smem_bf16,
                barriers,
                slot_byte_off,
                self_slot_addr,
                hyper_x,
                gates,
                gamma,
                residual_out,
                norm_out,
                sh_res_ptr,
                sh_warp,
                sh_inv_rms,
                rows,
                rank,
                epoch,
                eps,
                amax_pair,
                warp,
                lane,
                tidx,
                bidx,
                grid_ctas,
            )
        else:
            x_addr = hyper_x.iterator.toint()
            gates_addr = gates.iterator.toint()
            gamma_addr = gamma.iterator.toint()
            res_addr = residual_out.iterator.toint()
            norm_addr = norm_out.iterator.toint()
            amax_pair = self._run_tma_pull(
                buf_peers,
                tma_smem_bf16,
                barriers,
                slot_byte_off,
                ls0,
                ls1,
                ls2,
                ls3,
                x_addr,
                sub_addr,
                gates_addr,
                gamma_addr,
                res_addr,
                norm_addr,
                sh_res_ptr,
                sh_warp,
                sh_inv_rms,
                total_bytes,
                rows,
                rank,
                eps,
                amax_pair,
                warp,
                lane,
                tidx,
                bidx,
                grid_ctas,
            )

        if cutlass.const_expr(self.enable_pdl and (not self.single_col or self.inject_only)):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.collect_amax):
            finalize_grid_fp8_scale(
                amax_pair, sh_amax, self_ctrl, scale_out, warp, lane, tidx, grid_ctas, self.num_warps
            )

    @cute.jit
    def _run_nvls_twoshot(
        self,
        self_ctrl: cute.Pointer,
        ctrl_peers: cute.Tensor,
        mc_base: Int64,
        slot_byte_off: Int64,
        self_slot_addr: Int64,
        hyper_x: cute.Tensor,
        gates: cute.Tensor,
        gamma: cute.Tensor,
        residual_out: cute.Tensor,
        norm_out: cute.Tensor,
        sh_res_ptr: cute.Pointer,
        sh_warp,
        sh_inv_rms,
        rows: Int32,
        rank: Int32,
        epoch: Int64,
        eps: Float32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
        bidx: Int32,
        grid_ctas: Int32,
    ) -> Uint32:
        world = self.world
        row_bytes = Int64(self.row_bytes)
        mc_slot_addr = mc_base + slot_byte_off

        # Phase 1: Flat 1D disjoint 1/W partition (zero wave tail waste, low reg pressure).
        total_u4 = Int64(rows) * Int64(self.row_u4)
        u4_begin = (total_u4 * Int64(rank)) // Int64(world)
        u4_end = (total_u4 * Int64(rank + Int32(1))) // Int64(world)
        gstride = Int64(grid_ctas) * Int64(self.threads)
        u = u4_begin + Int64(bidx) * Int64(self.threads) + Int64(tidx)
        while u + gstride < u4_end:
            m0 = mc_slot_addr + u * Int64(16)
            m1 = mc_slot_addr + (u + gstride) * Int64(16)
            a0, a1, a2, a3 = multimem_ld_reduce_bf16x8(m0)
            b0, b1, b2, b3 = multimem_ld_reduce_bf16x8(m1)
            multimem_st_bf16x8(m0, a0, a1, a2, a3)
            multimem_st_bf16x8(m1, b0, b1, b2, b3)
            u = u + gstride * Int64(2)
        if u < u4_end:
            mu = mc_slot_addr + u * Int64(16)
            s0, s1, s2, s3 = multimem_ld_reduce_bf16x8(mu)
            multimem_st_bf16x8(mu, s0, s1, s2, s3)

        # Barrier 2: All ranks' NVSwitch multicast broadcasts are visible in local L2/HBM.
        mp_grid_barrier(
            self_ctrl, ctrl_peers, rank, epoch, tidx, grid_ctas, world, phase=1, advance_epoch=False
        )

        # Materialize epilogue pointers ONLY after Barrier 2 (eliminates live-across-barrier spills).
        x_addr = hyper_x.iterator.toint()
        gates_addr = gates.iterator.toint()
        gamma_addr = gamma.iterator.toint()
        res_addr = residual_out.iterator.toint()
        norm_addr = norm_out.iterator.toint()

        # Phase 2: Local coherent read (ld.global.cg hits L2!) + Shared HC Epilogue.
        r2 = bidx
        while r2 < rows:
            if cutlass.const_expr(self.single_col):
                row_col_off = Int64(r2) * row_bytes + Int64(tidx) * Int64(16)
                sub0, sub1, sub2, sub3 = ld_u4_cg(self_slot_addr + row_col_off)
                amax_pair = self._hc_epilogue_single_col(
                    r2,
                    rows,
                    grid_ctas,
                    sub0,
                    sub1,
                    sub2,
                    sub3,
                    x_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    sh_res_ptr,
                    sh_warp,
                    sh_inv_rms,
                    amax_pair,
                    eps,
                    warp,
                    lane,
                    tidx,
                )
            else:
                amax_pair = self._nvls_epilogue_general(
                    r2,
                    self_slot_addr,
                    x_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    sh_warp,
                    sh_inv_rms,
                    eps,
                    amax_pair,
                    warp,
                    lane,
                    tidx,
                )
            r2 = r2 + grid_ctas
        return amax_pair

    @cute.jit
    def _nvls_epilogue_general(
        self,
        r: Int32,
        self_slot_addr: Int64,
        x_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        sh_warp,
        sh_inv_rms,
        eps: Float32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
    ) -> Uint32:
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        for g in cutlass.range_constexpr(hc_mult):
            g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
            sq_acc = Float32(0.0)
            c1 = tidx
            while c1 < Int32(self.row_u4):
                c1_off = Int64(c1) * Int64(16)
                rc1_off = Int64(r) * row_bytes + c1_off
                sub0, sub1, sub2, sub3 = ld_u4_cg(self_slot_addr + rc1_off)
                o1_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c1_off
                x0, x1, x2, x3 = ld_u4_global(x_addr + o1_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + o1_off, r0, r1, r2, r3)
                if cutlass.const_expr(not self.inject_only):
                    sq_acc = sq_acc + sum_sq_u4(r0, r1, r2, r3)
                c1 = c1 + Int32(self.threads)
            if cutlass.const_expr(not self.inject_only):
                sq = cute.arch.warp_reduction_sum(sq_acc)
                if lane == Int32(0):
                    sh_warp[0, warp] = sq
                cute.arch.sync_threads()
                if warp == Int32(0):
                    v = Float32(0.0)
                    if lane < Int32(self.num_warps):
                        v = sh_warp[0, lane]
                    v = cute.arch.warp_reduction_sum(v)
                    if lane == Int32(0):
                        sh_inv_rms[0] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
                cute.arch.sync_threads()
                inv_rms = sh_inv_rms[0]
                c2 = tidx
                while c2 < Int32(self.row_u4):
                    c2_off = Int64(c2) * Int64(16)
                    o2_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c2_off
                    rb0, rb1, rb2, rb3 = ld_u4_global(res_addr + o2_off)
                    gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + c2_off)
                    n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                        rb0, rb1, rb2, rb3, gm0, gm1, gm2, gm3, inv_rms, amax_pair, self.collect_amax
                    )
                    st_u4_global(norm_addr + o2_off, n0, n1, n2, n3)
                    c2 = c2 + Int32(self.threads)
        return amax_pair

    @cute.jit
    def _run_tma_twoshot(
        self,
        self_ctrl: cute.Pointer,
        ctrl_peers: cute.Tensor,
        buf_peers: cute.Tensor,
        tma_smem_bf16: cute.Pointer,
        barriers: cute.Pointer,
        slot_byte_off: Int64,
        self_slot_addr: Int64,
        hyper_x: cute.Tensor,
        gates: cute.Tensor,
        gamma: cute.Tensor,
        residual_out: cute.Tensor,
        norm_out: cute.Tensor,
        sh_res_ptr: cute.Pointer,
        sh_warp,
        sh_inv_rms,
        rows: Int32,
        rank: Int32,
        epoch: Int64,
        eps: Float32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
        bidx: Int32,
        grid_ctas: Int32,
    ) -> Uint32:
        world = self.world
        row_bytes = Int64(self.row_bytes)
        chunk = (rows + Int32(world) - Int32(1)) // Int32(world)
        r_begin = rank * chunk
        if r_begin > rows:
            r_begin = rows
        r_end = r_begin + chunk
        if r_end > rows:
            r_end = rows

        # ------------------------------------------------------------------
        # Phase 1: Reduce-Scatter over disjoint [r_begin, r_end) via TMA G2S
        # (optimal (W-1)/W NVLink traffic, canonical FP32 rank order, L2-hot)
        # ------------------------------------------------------------------
        cute.arch.fence_proxy("async.global")
        st1 = Int32(0)
        p1_0 = Int32(0)
        p1_1 = Int32(0)
        r1 = r_begin + bidx
        if r1 < r_end and warp == Int32(0):
            self._tma_issue_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r1, Int32(0), rank)
        while r1 < r_end:
            r1_next = r1 + grid_ctas
            if cutlass.const_expr(self.stages == 2):
                next_st1 = st1 ^ Int32(1)
                if r1_next < r_end and warp == Int32(0):
                    self._tma_issue_row(
                        buf_peers, tma_smem_bf16, barriers, slot_byte_off, r1_next, next_st1, rank
                    )
                cur_p1 = p1_0 if st1 == Int32(0) else p1_1
                cute.arch.mbarrier_wait(barriers + st1, cur_p1)
                if st1 == Int32(0):
                    p1_0 = p1_0 ^ Int32(1)
                else:
                    p1_1 = p1_1 ^ Int32(1)
            else:
                cute.arch.mbarrier_wait(barriers, p1_0)
                p1_0 = p1_0 ^ Int32(1)

            c1 = tidx
            while c1 < Int32(self.row_u4):
                rc1_off = Int64(r1) * row_bytes + Int64(c1) * Int64(16)
                l0, l1, l2, l3 = ld_u4_cg(self_slot_addr + rc1_off)
                s0, s1, s2, s3 = self._reduce_tma_stage_col(
                    tma_smem_bf16, st1, c1, l0, l1, l2, l3, rank
                )
                st_u4_cg(self_slot_addr + rc1_off, s0, s1, s2, s3)
                c1 = c1 + Int32(self.threads)

            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            if cutlass.const_expr(self.stages == 2):
                st1 = st1 ^ Int32(1)
            else:
                if r1_next < r_end and warp == Int32(0):
                    self._tma_issue_row(
                        buf_peers, tma_smem_bf16, barriers, slot_byte_off, r1_next, Int32(0), rank
                    )
            r1 = r1_next

        # Barrier 2: All ranks' disjoint reduced chunks are visible in L2/fabric.
        mp_grid_barrier(
            self_ctrl, ctrl_peers, rank, epoch, tidx, grid_ctas, world, phase=1, advance_epoch=False
        )

        # ------------------------------------------------------------------
        # Phase 2: Double-Buffered Single-Owner AllGather TMA Overlapped with HC
        # ------------------------------------------------------------------
        cute.arch.fence_proxy("async.global")
        x_addr = hyper_x.iterator.toint()
        gates_addr = gates.iterator.toint()
        gamma_addr = gamma.iterator.toint()
        res_addr = residual_out.iterator.toint()
        norm_addr = norm_out.iterator.toint()

        st2 = Int32(0)
        p2_0 = Int32(0)
        p2_1 = Int32(0)
        r2 = bidx
        if r2 < rows and warp == Int32(0):
            self._tma_issue_owner_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r2, chunk, Int32(0))
        while r2 < rows:
            r2_next = r2 + grid_ctas
            if cutlass.const_expr(self.stages == 2):
                next_st2 = st2 ^ Int32(1)
                if r2_next < rows and warp == Int32(0):
                    self._tma_issue_owner_row(
                        buf_peers, tma_smem_bf16, barriers, slot_byte_off, r2_next, chunk, next_st2
                    )
                cur_p2 = p2_0 if st2 == Int32(0) else p2_1
                cute.arch.mbarrier_wait(barriers + Int32(2) + st2, cur_p2)
                if st2 == Int32(0):
                    p2_0 = p2_0 ^ Int32(1)
                else:
                    p2_1 = p2_1 ^ Int32(1)
            else:
                cute.arch.mbarrier_wait(barriers + Int32(2), p2_0)
                p2_0 = p2_0 ^ Int32(1)

            if cutlass.const_expr(self.single_col):
                sub0, sub1, sub2, sub3 = ld_u4_smem(
                    tma_smem_bf16 + Int64(st2) * Int64(self.hidden) + Int64(tidx) * Int64(8)
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                amax_pair = self._hc_epilogue_single_col(
                    r2,
                    rows,
                    grid_ctas,
                    sub0,
                    sub1,
                    sub2,
                    sub3,
                    x_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    sh_res_ptr,
                    sh_warp,
                    sh_inv_rms,
                    amax_pair,
                    eps,
                    warp,
                    lane,
                    tidx,
                )
            else:
                amax_pair = self._tma_twoshot_epilogue_general(
                    r2,
                    tma_smem_bf16,
                    st2,
                    x_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    sh_warp,
                    sh_inv_rms,
                    eps,
                    amax_pair,
                    warp,
                    lane,
                    tidx,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

            if cutlass.const_expr(self.stages == 2):
                st2 = st2 ^ Int32(1)
            else:
                if r2_next < rows and warp == Int32(0):
                    self._tma_issue_owner_row(
                        buf_peers, tma_smem_bf16, barriers, slot_byte_off, r2_next, chunk, Int32(0)
                    )
            r2 = r2_next
        return amax_pair

    @cute.jit
    def _tma_twoshot_epilogue_general(
        self,
        r: Int32,
        tma_smem_bf16: cute.Pointer,
        stage: Int32,
        x_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        sh_warp,
        sh_inv_rms,
        eps: Float32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
    ) -> Uint32:
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        stage_base = Int64(stage) * Int64(self.hidden)
        for g in cutlass.range_constexpr(hc_mult):
            g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
            sq_acc = Float32(0.0)
            c1 = tidx
            while c1 < Int32(self.row_u4):
                c1_off = Int64(c1) * Int64(16)
                sub0, sub1, sub2, sub3 = ld_u4_smem(tma_smem_bf16 + stage_base + Int64(c1) * Int64(8))
                o1_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c1_off
                x0, x1, x2, x3 = ld_u4_global(x_addr + o1_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + o1_off, r0, r1, r2, r3)
                if cutlass.const_expr(not self.inject_only):
                    sq_acc = sq_acc + sum_sq_u4(r0, r1, r2, r3)
                c1 = c1 + Int32(self.threads)
            if cutlass.const_expr(not self.inject_only):
                sq = cute.arch.warp_reduction_sum(sq_acc)
                if lane == Int32(0):
                    sh_warp[0, warp] = sq
                cute.arch.sync_threads()
                if warp == Int32(0):
                    v = Float32(0.0)
                    if lane < Int32(self.num_warps):
                        v = sh_warp[0, lane]
                    v = cute.arch.warp_reduction_sum(v)
                    if lane == Int32(0):
                        sh_inv_rms[0] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
                cute.arch.sync_threads()
                inv_rms = sh_inv_rms[0]
                c2 = tidx
                while c2 < Int32(self.row_u4):
                    c2_off = Int64(c2) * Int64(16)
                    o2_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c2_off
                    rb0, rb1, rb2, rb3 = ld_u4_global(res_addr + o2_off)
                    gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + c2_off)
                    n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                        rb0, rb1, rb2, rb3, gm0, gm1, gm2, gm3, inv_rms, amax_pair, self.collect_amax
                    )
                    st_u4_global(norm_addr + o2_off, n0, n1, n2, n3)
                    c2 = c2 + Int32(self.threads)
        return amax_pair

    @cute.jit
    def _run_tma_pull(
        self,
        buf_peers: cute.Tensor,
        tma_smem_bf16: cute.Pointer,
        barriers: cute.Pointer,
        slot_byte_off: Int64,
        ls0: Uint32,
        ls1: Uint32,
        ls2: Uint32,
        ls3: Uint32,
        x_addr: Int64,
        sub_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        sh_res_ptr: cute.Pointer,
        sh_warp,
        sh_inv_rms,
        total_bytes: Int64,
        rows: Int32,
        rank: Int32,
        eps: Float32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
        bidx: Int32,
        grid_ctas: Int32,
    ) -> Uint32:
        row_bytes = Int64(self.row_bytes)
        cute.arch.fence_proxy("async.global")
        stage = Int32(0)
        p0 = Int32(0)
        p1 = Int32(0)
        if bidx < rows and warp == Int32(0):
            self._tma_issue_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, bidx, Int32(0), rank)

        r = bidx
        while r < rows:
            r_next = r + grid_ctas
            if cutlass.const_expr(self.stages == 2):
                next_stage = stage ^ Int32(1)
                if r_next < rows and warp == Int32(0):
                    self._tma_issue_row(
                        buf_peers, tma_smem_bf16, barriers, slot_byte_off, r_next, next_stage, rank
                    )
                cur_parity = p0 if stage == Int32(0) else p1
                cute.arch.mbarrier_wait(barriers + stage, cur_parity)
                if stage == Int32(0):
                    p0 = p0 ^ Int32(1)
                else:
                    p1 = p1 ^ Int32(1)
            else:
                cute.arch.mbarrier_wait(barriers, p0)
                p0 = p0 ^ Int32(1)

            if cutlass.const_expr(self.single_col):
                row_col_off = Int64(r) * row_bytes + Int64(tidx) * Int64(16)
                l0 = Uint32(0)
                l1 = Uint32(0)
                l2 = Uint32(0)
                l3 = Uint32(0)
                if r == bidx:
                    l0, l1, l2, l3 = ls0, ls1, ls2, ls3
                else:
                    l0, l1, l2, l3 = load_local_sub_u4(sub_addr, row_col_off, total_bytes, self.packed_dual)
                sub0, sub1, sub2, sub3 = self._reduce_tma_stage_col(
                    tma_smem_bf16, stage, tidx, l0, l1, l2, l3, rank
                )
                # All threads done reading smem[stage]: fence before next iter refills it!
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                amax_pair = self._hc_epilogue_single_col(
                    r,
                    rows,
                    grid_ctas,
                    sub0,
                    sub1,
                    sub2,
                    sub3,
                    x_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    sh_res_ptr,
                    sh_warp,
                    sh_inv_rms,
                    amax_pair,
                    eps,
                    warp,
                    lane,
                    tidx,
                )
            else:
                amax_pair = self._tma_epilogue_general(
                    r,
                    tma_smem_bf16,
                    stage,
                    x_addr,
                    sub_addr,
                    gates_addr,
                    gamma_addr,
                    res_addr,
                    norm_addr,
                    sh_warp,
                    sh_inv_rms,
                    total_bytes,
                    rank,
                    eps,
                    amax_pair,
                    warp,
                    lane,
                    tidx,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

            if cutlass.const_expr(self.stages == 2):
                stage = stage ^ Int32(1)
            else:
                if r_next < rows and warp == Int32(0):
                    self._tma_issue_row(
                        buf_peers, tma_smem_bf16, barriers, slot_byte_off, r_next, Int32(0), rank
                    )
            r = r + grid_ctas
        return amax_pair

    @cute.jit
    def _tma_epilogue_general(
        self,
        r: Int32,
        tma_smem_bf16: cute.Pointer,
        stage: Int32,
        x_addr: Int64,
        sub_addr: Int64,
        gates_addr: Int64,
        gamma_addr: Int64,
        res_addr: Int64,
        norm_addr: Int64,
        sh_warp,
        sh_inv_rms,
        total_bytes: Int64,
        rank: Int32,
        eps: Float32,
        amax_pair: Uint32,
        warp: Int32,
        lane: Int32,
        tidx: Int32,
    ) -> Uint32:
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        for g in cutlass.range_constexpr(hc_mult):
            g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
            sq_acc = Float32(0.0)
            c1 = tidx
            while c1 < Int32(self.row_u4):
                c1_off = Int64(c1) * Int64(16)
                rc1_off = Int64(r) * row_bytes + c1_off
                l0, l1, l2, l3 = load_local_sub_u4(sub_addr, rc1_off, total_bytes, self.packed_dual)
                sub0, sub1, sub2, sub3 = self._reduce_tma_stage_col(
                    tma_smem_bf16, stage, c1, l0, l1, l2, l3, rank
                )
                o1_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c1_off
                x0, x1, x2, x3 = ld_u4_global(x_addr + o1_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + o1_off, r0, r1, r2, r3)
                if cutlass.const_expr(not self.inject_only):
                    sq_acc = sq_acc + sum_sq_u4(r0, r1, r2, r3)
                c1 = c1 + Int32(self.threads)
            if cutlass.const_expr(not self.inject_only):
                sq = cute.arch.warp_reduction_sum(sq_acc)
                if lane == Int32(0):
                    sh_warp[0, warp] = sq
                cute.arch.sync_threads()
                if warp == Int32(0):
                    v = Float32(0.0)
                    if lane < Int32(self.num_warps):
                        v = sh_warp[0, lane]
                    v = cute.arch.warp_reduction_sum(v)
                    if lane == Int32(0):
                        sh_inv_rms[0] = rsqrt_f32(v * Float32(1.0 / float(self.hidden)) + eps)
                cute.arch.sync_threads()
                inv_rms = sh_inv_rms[0]
                c2 = tidx
                while c2 < Int32(self.row_u4):
                    c2_off = Int64(c2) * Int64(16)
                    o2_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c2_off
                    rb0, rb1, rb2, rb3 = ld_u4_global(res_addr + o2_off)
                    gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + c2_off)
                    n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                        rb0, rb1, rb2, rb3, gm0, gm1, gm2, gm3, inv_rms, amax_pair, self.collect_amax
                    )
                    st_u4_global(norm_addr + o2_off, n0, n1, n2, n3)
                    c2 = c2 + Int32(self.threads)
        return amax_pair


# ---------------------------------------------------------------------------
# Lamport Buffer Initialization Kernel (fills with BF16 -0.0 = 0x80008000)
# ---------------------------------------------------------------------------
class LamportInitKernel:
    @cute.jit
    def __call__(self, lamp_peers: cute.Tensor, rank: Int32, num_u4: Int64, grid_ctas: Int32, stream):
        self.kernel(lamp_peers, rank, num_u4).launch(
            grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, lamp_peers: cute.Tensor, rank: Int32, num_u4: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        buf_addr = lamp_peers[rank]
        nz = Uint32(0x80008000)
        stride = Int64(gdim) * Int64(256)
        i = Int64(bidx) * Int64(256) + Int64(tidx)
        while i < num_u4:
            st_u4_global(buf_addr + i * Int64(16), nz, nz, nz, nz)
            i = i + stride


# ---------------------------------------------------------------------------
# Cached TVM-FFI Compilation Entrypoints
# ---------------------------------------------------------------------------
@functools.cache
def _compile_lamport_init(world: int):
    k = LamportInitKernel()
    f_peers = cute.runtime.make_fake_compact_tensor(Int64, (world,), assumed_align=16)
    return cute.compile(
        k,
        f_peers,
        Int32(0),
        Int64(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


@functools.cache
def _compile_lamport_kernel(
    world: int,
    hidden: int,
    hc_mult: int,
    branch_parallel: bool,
    input_mode: str,
    inject_only: bool,
    collect_amax: bool,
    enable_pdl: bool,
    ids_is_i64: bool = False,
):
    k = TpArHcLamportKernel(
        world,
        hidden,
        hc_mult,
        branch_parallel=branch_parallel,
        input_mode=input_mode,
        inject_only=inject_only,
        collect_amax=collect_amax,
        enable_pdl=enable_pdl,
        ids_is_i64=ids_is_i64,
    )
    f_x = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16
    )
    f_sub = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hidden), stride_order=(1, 0), assumed_align=16
    )
    f_gates = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult), stride_order=(1, 0), assumed_align=8 if hc_mult == 4 else 2
    )
    f_gamma = cute.runtime.make_fake_compact_tensor(BFloat16, (hc_mult * hidden,), assumed_align=16)
    f_res = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16
    )
    f_norm = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16
    )
    f_scale = cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    f_peers = cute.runtime.make_fake_compact_tensor(Int64, (world,), assumed_align=16)
    f_ctrls = cute.runtime.make_fake_compact_tensor(Int64, (world,), assumed_align=16)
    f_down = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hidden), stride_order=(1, 0), assumed_align=16
    )
    id_ty = Int64 if ids_is_i64 else Int32
    f_ids = cute.runtime.make_fake_compact_tensor(
        id_ty, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=8 if ids_is_i64 else 4
    )
    f_wts = cute.runtime.make_fake_compact_tensor(
        Float32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4
    )
    compiled = cute.compile(
        k,
        f_x,
        f_sub,
        f_gates,
        f_gamma,
        f_res,
        f_norm,
        f_scale,
        f_peers,
        f_ctrls,
        f_down,
        f_ids,
        f_wts,
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(0),
        Int64(hidden * 2),
        Float32(1e-6),
        Int32(1),
        Int32(0),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
    return compiled, k.min_blocks_per_mp, k.branch_parallel


@functools.cache
def _compile_epoch2slot_kernel(
    world: int,
    hidden: int,
    hc_mult: int,
    transport: str,
    packed_dual: bool,
    inject_only: bool,
    collect_amax: bool,
    enable_pdl: bool,
):
    k = TpArHcEpoch2SlotKernel(
        world,
        hidden,
        hc_mult,
        transport=transport,
        packed_dual=packed_dual,
        inject_only=inject_only,
        collect_amax=collect_amax,
        enable_pdl=enable_pdl,
    )
    f_x = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16
    )
    f_sub = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hidden), stride_order=(1, 0), assumed_align=16
    )
    f_gates = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult), stride_order=(1, 0), assumed_align=8 if hc_mult == 4 else 2
    )
    f_gamma = cute.runtime.make_fake_compact_tensor(BFloat16, (hc_mult * hidden,), assumed_align=16)
    f_res = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16
    )
    f_norm = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16
    )
    f_scale = cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    f_peers = cute.runtime.make_fake_compact_tensor(Int64, (world,), assumed_align=16)
    f_ctrls = cute.runtime.make_fake_compact_tensor(Int64, (world,), assumed_align=16)
    compiled = cute.compile(
        k,
        f_x,
        f_sub,
        f_gates,
        f_gamma,
        f_res,
        f_norm,
        f_scale,
        f_peers,
        f_ctrls,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(hidden * 2),
        Int32(1),
        Int32(0),
        Float32(1e-6),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
    return compiled, k.min_blocks_per_mp


# ---------------------------------------------------------------------------
# Unified Multi-TP Workspace (symm_mem preferred + cuda_ipc fallback)
# ---------------------------------------------------------------------------
def _default_max_rows(device: torch.device, hidden: int) -> int:
    total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    # Keep 2-slot buffer <= ~40 MiB on 95 GiB H20 and <= ~120 MiB on 140 GiB H200.
    budget_bytes = (120 if total_mem >= 110 * (1024**3) else 40) * (1024**2)
    rows = budget_bytes // (2 * hidden * 2)
    return max(128, (rows // 128) * 128)


def _default_lamport_rows(world_size: int) -> int:
    if world_size == 2:
        return 1024
    if world_size <= 4:
        return 512
    return 256


class TpArHcCuteWorkspace:
    """Unified multi-TP (TP=2..8) workspace for CuTe DSL Fused AR + HC.

    Allocates:
      - Control buffer (`CTRL_WORDS` int64 = 3 KiB) via symm_mem or cuda_ipc.
      - 2-slot ping-pong data buffer (`2 * max_rows * hidden * 2` bytes) via
        `torch.distributed._symmetric_memory` when available (exposing both peer
        unicast pointers AND NVSwitch `multicast_ptr`), falling back to `cuda_ipc`.
      - 3-slot Lamport buffer (`3 * (world - 1) * max_lamport_rows * hidden * 2` bytes)
        for zero-barrier decode & fused MoE EP-gather.
    """

    backend_name = "cute"

    def __init__(
        self,
        group,
        device: torch.device,
        *,
        hidden_size: int = 2560,
        hc_mult: int = 4,
        max_rows: Optional[int] = None,
        max_lamport_rows: Optional[int] = None,
        prefer_multicast: bool = True,
        enable_pdl: Optional[bool] = None,
    ) -> None:
        from rtp_llm.models_py.utils.device_capability import sm90_pdl_enabled

        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        assert 2 <= self.world_size <= MAX_WORLD
        assert hidden_size > 0 and hidden_size % 8 == 0
        assert 1 <= hc_mult <= 16

        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_hidden_size = self.hidden_size * self.hc_mult
        self.row_bytes = self.hidden_size * 2
        self.sm_count = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        self.enable_pdl = (
            sm90_pdl_enabled(self.device) if enable_pdl is None else bool(enable_pdl)
        )
        self.closed = False
        self._hopper_communicator = None

        if max_rows is None:
            local_max_rows = _default_max_rows(self.device, self.hidden_size)
        else:
            local_max_rows = max(1, int(max_rows))
        rows_t = torch.tensor([local_max_rows], device=self.device, dtype=torch.int64)
        dist.all_reduce(rows_t, op=dist.ReduceOp.MIN, group=group)
        self.max_rows = int(rows_t.item())
        self.max_packed_rows = self.max_rows
        self.slot_bytes = self.max_rows * self.row_bytes
        self.buffer_bytes = 2 * self.slot_bytes

        req_lamp = (
            _default_lamport_rows(self.world_size)
            if max_lamport_rows is None
            else int(max_lamport_rows)
        )
        self.max_lamport_rows = max(0, min(self.max_rows, req_lamp))
        self.lamport_plane_bytes = self.max_lamport_rows * self.row_bytes
        self.lamport_buffer_bytes = (
            LAMPORT_SLOTS * (self.world_size - 1) * self.lamport_plane_bytes
        )

        # Empirically tuned Lamport -> Epoch2Slot auto-dispatch thresholds on SM90 H20:
        # - TP2: Lamport wins up to 512 rows; TMA PeerPull wins >= 1024 rows.
        # - TP4/8 with NVLS: Two-Shot NVLS wins once (W-1)*rows > 192 (TP4: >64, TP8: >32).
        # - TP4/8 without NVLS: Lamport beats TMA up to (W-1)*rows <= 384 (TP4: <=128).
        self.lamport_nvls_max_rows = (
            min(self.max_lamport_rows, 512)
            if self.world_size == 2
            else min(self.max_lamport_rows, max(32, 192 // (self.world_size - 1)))
        )
        self.lamport_tma_max_rows = (
            min(self.max_lamport_rows, 512)
            if self.world_size == 2
            else min(self.max_lamport_rows, max(64, 384 // (self.world_size - 1)))
        )

        self._symm_buf = None
        self._symm_ctrl = None
        self._symm_handles = []
        self._ipc_bufs = None
        self._ipc_ctrls = None
        self._ipc_lamps = None
        self.buf_peers = None
        self.ctrl_peers = None
        self.lamp_peers = None
        self.multicast_ptr = 0
        self._self_ctrl_int = 0
        self._self_buf_int = 0
        self._self_lamp_int = 0
        self._peer0_lamp_int = 0

        # Dummy tensors for uniform TVM-FFI signatures (never touched when const_expr disabled).
        self._dummy_gamma = torch.empty(
            (self.hc_hidden_size,), device=self.device, dtype=torch.bfloat16
        )
        self._dummy_scale = torch.empty((1,), device=self.device, dtype=torch.float32)
        self._dummy_down = torch.empty((1, self.hidden_size), device=self.device, dtype=torch.bfloat16)
        self._dummy_ids_i32 = torch.empty((1, 1), device=self.device, dtype=torch.int32)
        self._dummy_ids_i64 = torch.empty((1, 1), device=self.device, dtype=torch.int64)
        self._dummy_wts = torch.empty((1, 1), device=self.device, dtype=torch.float32)

        try:
            with torch.cuda.device(self.device):
                self._init_buffers(prefer_multicast=prefer_multicast)
                torch.cuda.synchronize(self.device)
                dist.barrier(group=group)
        except Exception:
            self._cleanup_partial_init()
            raise

    def _init_buffers(self, *, prefer_multicast: bool) -> None:
        from flashinfer.comm import cuda_ipc

        use_symm = False
        if prefer_multicast:
            use_symm = self._try_init_symm_mem()

        if not use_symm:
            self._ipc_ctrls = cuda_ipc.create_shared_buffer(CTRL_WORDS * 8, self.group)
            cuda_ipc.cudart.cudaMemset(
                ctypes.c_void_p(self._ipc_ctrls[self.rank]), 0, CTRL_WORDS * 8
            )
            self._ipc_bufs = cuda_ipc.create_shared_buffer(self.buffer_bytes, self.group)
            self.ctrl_peers = torch.tensor(self._ipc_ctrls, dtype=torch.int64, device=self.device)
            self.buf_peers = torch.tensor(self._ipc_bufs, dtype=torch.int64, device=self.device)
            self._self_ctrl_int = int(self._ipc_ctrls[self.rank])
            self._self_buf_int = int(self._ipc_bufs[self.rank])
            self.multicast_ptr = 0

        if self.max_lamport_rows > 0:
            self._ipc_lamps = cuda_ipc.create_shared_buffer(self.lamport_buffer_bytes, self.group)
            self.lamp_peers = torch.tensor(self._ipc_lamps, dtype=torch.int64, device=self.device)
            self._self_lamp_int = int(self._ipc_lamps[self.rank])
            self._peer0_lamp_int = int(self._ipc_lamps[1 - self.rank]) if self.world_size == 2 else 0
            init_fn = _compile_lamport_init(self.world_size)
            num_u4 = self.lamport_buffer_bytes // 16
            grid = min(256, max(1, (num_u4 + 255) // 256))
            with tvm_ffi.use_torch_stream():
                init_fn(self.lamp_peers, Int32(self.rank), Int64(num_u4), Int32(grid))
        else:
            self.lamp_peers = None

    def _try_init_symm_mem(self) -> bool:
        try:
            import torch.distributed._symmetric_memory as symm_mem

            from rtp_llm.models_py.distributed.symm_mem import (
                _agree_across_group,
                _symm_mem_short_socket_dir,
            )
        except Exception:
            return False

        local_ok = True
        buf = None
        ctrl = None
        try:
            buf = symm_mem.empty(
                (self.buffer_bytes // 2,), dtype=torch.bfloat16, device=self.device
            )
            ctrl = symm_mem.empty((CTRL_WORDS,), dtype=torch.int64, device=self.device)
            ctrl.zero_()
        except Exception as exc:
            logging.info("TpArHcCuteWorkspace symm_mem alloc failed (%s); using cuda_ipc", exc)
            local_ok = False
            buf = None
            ctrl = None

        if not _agree_across_group(self.group, local_ok, "tp_ar_hc_symm_alloc"):
            return False

        sock_dir = _symm_mem_short_socket_dir()
        sock_vars = ("TMPDIR", "TEMP", "TEMPDIR")
        saved = {v: os.environ.get(v) for v in sock_vars}
        try:
            if sock_dir is not None:
                for v in sock_vars:
                    os.environ[v] = sock_dir
            h_buf = symm_mem.rendezvous(buf, group=self.group)
            h_ctrl = symm_mem.rendezvous(ctrl, group=self.group)
        except Exception as exc:
            logging.info("TpArHcCuteWorkspace symm_mem rendezvous failed (%s)", exc)
            h_buf = None
            h_ctrl = None
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old

        local_rdv_ok = (
            h_buf is not None
            and h_ctrl is not None
            and len(h_buf.buffer_ptrs) == self.world_size
            and len(h_ctrl.buffer_ptrs) == self.world_size
            and all(int(p) != 0 for p in h_buf.buffer_ptrs)
            and all(int(p) != 0 for p in h_ctrl.buffer_ptrs)
        )
        if not _agree_across_group(self.group, local_rdv_ok, "tp_ar_hc_symm_rdv"):
            return False

        mc_ok = _agree_across_group(
            self.group, int(h_buf.multicast_ptr) != 0, "tp_ar_hc_symm_mc"
        )
        self._symm_buf = buf
        self._symm_ctrl = ctrl
        self._symm_handles = [h_buf, h_ctrl]
        self.buf_peers = torch.tensor(
            [int(p) for p in h_buf.buffer_ptrs], dtype=torch.int64, device=self.device
        )
        self.ctrl_peers = torch.tensor(
            [int(p) for p in h_ctrl.buffer_ptrs], dtype=torch.int64, device=self.device
        )
        self._self_buf_int = int(h_buf.buffer_ptrs[self.rank])
        self._self_ctrl_int = int(h_ctrl.buffer_ptrs[self.rank])
        self.multicast_ptr = int(h_buf.multicast_ptr) if mc_ok else 0
        return True

    def _cleanup_partial_init(self) -> None:
        """Non-collective local teardown safe when a subset of ranks fails during init."""
        self.closed = True
        try:
            torch.cuda.synchronize(self.device)
        except Exception:
            pass
        try:
            from flashinfer.comm import cuda_ipc

            for attr in ("_ipc_lamps", "_ipc_bufs", "_ipc_ctrls"):
                ptrs = getattr(self, attr, None)
                if ptrs is not None:
                    try:
                        if len(ptrs) > self.rank and ptrs[self.rank]:
                            cuda_ipc.cudart.cudaFree(ctypes.c_void_p(ptrs[self.rank]))
                    except Exception:
                        pass
                    setattr(self, attr, None)
        except Exception:
            pass
        self._symm_handles = []
        self._symm_buf = None
        self._symm_ctrl = None
        self.buf_peers = None
        self.ctrl_peers = None
        self.lamp_peers = None

    def precompile_serving_kernels(self) -> None:
        """Precompile all runtime serving variants ahead of CUDA Graph capture & first prefill."""
        single_col = _threads_for_hidden(self.hidden_size) == (self.hidden_size // 8)
        if self.lamp_peers is not None and self.max_lamport_rows > 0:
            branch_opts = (True, False) if single_col else (False,)
            for use_branch in branch_opts:
                for input_mode in ("single", "packed_dual", "ep_gather"):
                    for collect_amax in (True, False):
                        _compile_lamport_kernel(
                            self.world_size,
                            self.hidden_size,
                            self.hc_mult,
                            use_branch,
                            input_mode,
                            False,
                            collect_amax,
                            self.enable_pdl,
                            False,
                        )
        transports = (
            ("tma_pull",)
            if self.world_size == 2
            else (("nvls_twoshot", "tma_twoshot") if self.multicast_ptr != 0 else ("tma_twoshot",))
        )
        for transport in transports:
            for packed_dual in (False, True):
                for collect_amax in (True, False):
                    _compile_epoch2slot_kernel(
                        self.world_size,
                        self.hidden_size,
                        self.hc_mult,
                        transport,
                        packed_dual,
                        False,
                        collect_amax,
                        self.enable_pdl,
                    )

    def probe(self) -> None:
        """Verify live P2P/IPC/NVLS execution and precompile serving kernels at startup."""
        with torch.cuda.device(self.device):
            probe_x = torch.zeros(
                (1, self.hc_hidden_size), device=self.device, dtype=torch.bfloat16
            )
            probe_s = torch.zeros(
                (1, self.hidden_size), device=self.device, dtype=torch.bfloat16
            )
            probe_g = torch.zeros(
                (1, self.hc_mult), device=self.device, dtype=torch.bfloat16
            )
            if self.lamp_peers is not None and self.max_lamport_rows >= 1:
                self.inject_only(probe_x, probe_s, probe_g, force_mode="lamport")
            epoch_mode = (
                "tma_pull"
                if self.world_size == 2
                else ("nvls_twoshot" if self.multicast_ptr != 0 else "tma_twoshot")
            )
            self.inject_only(probe_x, probe_s, probe_g, force_mode=epoch_mode)
            self.precompile_serving_kernels()
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            torch.cuda.synchronize(self.device)
        except Exception:
            pass
        if dist.is_initialized():
            try:
                dist.barrier(group=self.group)
            except Exception:
                pass
        try:
            from flashinfer.comm import cuda_ipc

            if self._ipc_lamps is not None:
                cuda_ipc.free_shared_buffer(self._ipc_lamps, self.group)
                self._ipc_lamps = None
            if self._ipc_bufs is not None:
                cuda_ipc.free_shared_buffer(self._ipc_bufs, self.group)
                self._ipc_bufs = None
            if self._ipc_ctrls is not None:
                cuda_ipc.free_shared_buffer(self._ipc_ctrls, self.group)
                self._ipc_ctrls = None
        except Exception:
            pass
        self._symm_handles = []
        self._symm_buf = None
        self._symm_ctrl = None
        self.buf_peers = None
        self.ctrl_peers = None
        self.lamp_peers = None

    def supports_hyper(self, hyper_x: torch.Tensor) -> bool:
        return (
            not self.closed
            and isinstance(hyper_x, torch.Tensor)
            and hyper_x.is_cuda
            and hyper_x.device == self.device
            and hyper_x.dtype == torch.bfloat16
            and hyper_x.ndim >= 2
            and hyper_x.shape[-1] == self.hc_hidden_size
            and 1 <= hyper_x.numel() // self.hc_hidden_size <= self.max_rows
            and hyper_x.is_contiguous()
            and not hyper_x.requires_grad
        )

    def can_stage_single(self, tensor: torch.Tensor) -> bool:
        return (
            not self.closed
            and isinstance(tensor, torch.Tensor)
            and tensor.is_cuda
            and tensor.device == self.device
            and tensor.dtype == torch.bfloat16
            and tensor.ndim == 2
            and 1 <= tensor.shape[0] <= self.max_rows
            and tensor.shape[1] == self.hidden_size
            and tensor.is_contiguous()
            and tensor.data_ptr() % 16 == 0
            and not tensor.requires_grad
        )

    def can_stage_packed(self, packed: torch.Tensor) -> bool:
        return (
            not self.closed
            and isinstance(packed, torch.Tensor)
            and packed.is_cuda
            and packed.device == self.device
            and packed.dtype == torch.bfloat16
            and packed.ndim == 2
            and packed.shape[0] % 2 == 0
            and 1 <= packed.shape[0] // 2 <= self.max_packed_rows
            and packed.shape[1] == self.hidden_size
            and packed.is_contiguous()
            and packed.data_ptr() % 16 == 0
            and not packed.requires_grad
        )

    def can_stage_ep_gather_rows(self, rows: int, device: torch.device) -> bool:
        return (
            not self.closed
            and device == self.device
            and 1 <= rows <= self.max_lamport_rows
            and self.lamp_peers is not None
            and self.lamport_buffer_bytes > 0
        )

    def can_stage_ep_gather(self, ep_gather, shared: torch.Tensor) -> bool:
        if not (
            not self.closed
            and isinstance(shared, torch.Tensor)
            and shared.is_cuda
            and shared.device == self.device
            and shared.dtype == torch.bfloat16
            and shared.ndim == 2
            and shared.shape[1] == self.hidden_size
            and shared.is_contiguous()
            and shared.data_ptr() % 16 == 0
            and not shared.requires_grad
        ):
            return False
        rows = int(shared.shape[0])
        if not self.can_stage_ep_gather_rows(rows, shared.device):
            return False
        down = ep_gather.down_out
        ids = ep_gather.topk_ids
        wts = ep_gather.topk_weights
        if not (isinstance(ids, torch.Tensor) and ids.ndim == 2):
            return False
        top_k = int(ids.shape[1])
        return (
            1 <= top_k <= MAX_TOPK
            and isinstance(down, torch.Tensor)
            and down.is_cuda
            and down.device == self.device
            and down.dtype == torch.bfloat16
            and down.shape == (rows * top_k, self.hidden_size)
            and down.is_contiguous()
            and down.data_ptr() % 16 == 0
            and not down.requires_grad
            and ids.is_cuda
            and ids.device == self.device
            and ids.dtype in (torch.int32, torch.int64)
            and ids.shape == (rows, top_k)
            and ids.is_contiguous()
            and isinstance(wts, torch.Tensor)
            and wts.is_cuda
            and wts.device == self.device
            and wts.dtype == torch.float32
            and wts.shape == (rows, top_k)
            and wts.is_contiguous()
        )

    def try_inject_grouped_norm(
        self,
        hyper_x: torch.Tensor,
        deferred,
        gates: torch.Tensor,
        gamma: torch.Tensor,
        eps: float,
        *,
        collect_scale: bool = True,
    ):
        from rtp_llm.models_py.utils.device_capability import cached_device_capability

        rows = (
            hyper_x.numel() // self.hc_hidden_size
            if hyper_x.ndim >= 2 and hyper_x.shape[-1] == self.hc_hidden_size
            else 0
        )
        gate_align = 8 if self.hc_mult == 4 else 2
        if not (
            not self.closed
            and cached_device_capability(self.device) == (9, 0)
            and self.supports_hyper(hyper_x)
            and hyper_x.data_ptr() % 16 == 0
            and isinstance(gates, torch.Tensor)
            and gates.shape == (*hyper_x.shape[:-1], self.hc_mult)
            and gates.dtype == torch.bfloat16
            and gates.device == self.device
            and gates.is_contiguous()
            and gates.data_ptr() % gate_align == 0
            and not gates.requires_grad
            and isinstance(gamma, torch.Tensor)
            and gamma.shape == (self.hc_hidden_size,)
            and gamma.dtype == torch.bfloat16
            and gamma.device == self.device
            and gamma.is_contiguous()
            and gamma.data_ptr() % 16 == 0
            and not gamma.requires_grad
            and isinstance(eps, (float, int))
            and math.isfinite(eps)
            and eps >= 0
        ):
            return None
        if deferred.ep_gather is not None:
            if not (
                self.can_stage_ep_gather(deferred.ep_gather, deferred.local_tensor)
                and deferred.local_tensor.shape[0] == rows
            ):
                return None
            eg = deferred.ep_gather
            return self.inject_norm_ep_gather(
                hyper_x,
                eg.down_out,
                deferred.local_tensor,
                eg.topk_ids,
                eg.topk_weights,
                gates,
                gamma,
                int(eg.global_start),
                int(eg.num_local),
                float(eps),
                collect_amax=bool(collect_scale),
            )
        expected_sub_rows = 2 * rows if deferred.packed_dual else rows
        local_t = deferred.local_tensor
        if not (
            1 <= rows <= self.max_rows
            and isinstance(local_t, torch.Tensor)
            and local_t.is_cuda
            and local_t.device == self.device
            and local_t.dtype == torch.bfloat16
            and local_t.shape == (expected_sub_rows, self.hidden_size)
            and local_t.is_contiguous()
            and local_t.data_ptr() % 16 == 0
            and not local_t.requires_grad
        ):
            return None
        return self.inject_norm(
            hyper_x,
            local_t,
            gates,
            gamma,
            float(eps),
            packed_dual=bool(deferred.packed_dual),
            collect_amax=bool(collect_scale),
        )

    def try_inject_only(
        self,
        hyper_x: torch.Tensor,
        deferred,
        gates: torch.Tensor,
    ):
        from rtp_llm.models_py.utils.device_capability import cached_device_capability

        rows = (
            hyper_x.numel() // self.hc_hidden_size
            if hyper_x.ndim >= 2 and hyper_x.shape[-1] == self.hc_hidden_size
            else 0
        )
        gate_align = 8 if self.hc_mult == 4 else 2
        if not (
            not self.closed
            and cached_device_capability(self.device) == (9, 0)
            and self.supports_hyper(hyper_x)
            and hyper_x.data_ptr() % 16 == 0
            and isinstance(gates, torch.Tensor)
            and gates.shape == (*hyper_x.shape[:-1], self.hc_mult)
            and gates.dtype == torch.bfloat16
            and gates.device == self.device
            and gates.is_contiguous()
            and gates.data_ptr() % gate_align == 0
            and not gates.requires_grad
        ):
            return None
        if deferred.ep_gather is not None:
            if not (
                self.can_stage_ep_gather(deferred.ep_gather, deferred.local_tensor)
                and deferred.local_tensor.shape[0] == rows
            ):
                return None
            eg = deferred.ep_gather
            return self.inject_only_ep_gather(
                hyper_x,
                eg.down_out,
                deferred.local_tensor,
                eg.topk_ids,
                eg.topk_weights,
                gates,
                int(eg.global_start),
                int(eg.num_local),
            )
        expected_sub_rows = 2 * rows if deferred.packed_dual else rows
        local_t = deferred.local_tensor
        if not (
            1 <= rows <= self.max_rows
            and isinstance(local_t, torch.Tensor)
            and local_t.is_cuda
            and local_t.device == self.device
            and local_t.dtype == torch.bfloat16
            and local_t.shape == (expected_sub_rows, self.hidden_size)
            and local_t.is_contiguous()
            and local_t.data_ptr() % 16 == 0
            and not local_t.requires_grad
        ):
            return None
        return self.inject_only(
            hyper_x,
            local_t,
            gates,
            packed_dual=bool(deferred.packed_dual),
        )

    def _select_transport(self, rows: int, force_mode: Optional[str] = None) -> str:
        if force_mode is not None:
            if force_mode == "lamport":
                if self.lamp_peers is None or rows > self.max_lamport_rows:
                    raise ValueError(f"Lamport unavailable for rows={rows} (max={self.max_lamport_rows})")
                return "lamport"
            if force_mode == "nvls_twoshot":
                if self.multicast_ptr == 0:
                    raise ValueError("NVLS multicast_ptr unavailable on this topology")
                return "nvls_twoshot"
            if force_mode in ("tma_pull", "tma_twoshot"):
                return force_mode
            raise ValueError(f"Unknown force_mode={force_mode!r}")

        if self.world_size == 2:
            if self.lamp_peers is not None and rows <= self.lamport_tma_max_rows:
                return "lamport"
            return "tma_pull"

        has_nvls = self.multicast_ptr != 0
        if self.lamp_peers is not None:
            lamport_limit = self.lamport_nvls_max_rows if has_nvls else self.lamport_tma_max_rows
            if rows <= lamport_limit:
                return "lamport"
        # For TP>=4: Two-Shot TMA PeerPull achieves full P2P NVLink speed (450 GB/s on H20)
        # at optimal 2*(W-1)/W traffic and canonical FP32 precision; NVLS Two-Shot wins
        # medium batches (<=1024) when NVSwitch multicast is available.
        if has_nvls and rows <= 1024:
            return "nvls_twoshot"
        return "tma_twoshot"

    def inject_norm(
        self,
        hyper_x: torch.Tensor,
        local_sub: torch.Tensor,
        gates: torch.Tensor,
        gamma: torch.Tensor,
        eps: float,
        *,
        packed_dual: bool = False,
        collect_amax: bool = True,
        force_mode: Optional[str] = None,
    ):
        rows = hyper_x.numel() // self.hc_hidden_size
        orig_shape = hyper_x.shape
        x_2d = hyper_x.view(rows, self.hc_hidden_size)
        sub_2d = local_sub.view(-1, self.hidden_size)
        g_2d = gates.view(rows, self.hc_mult)
        res = torch.empty_like(x_2d)
        normed = torch.empty_like(x_2d)
        scale = (
            torch.empty((1,), device=self.device, dtype=torch.float32)
            if collect_amax
            else self._dummy_scale
        )
        mode = self._select_transport(rows, force_mode=force_mode)
        if mode == "lamport":
            self._run_lamport(
                x_2d,
                sub_2d,
                g_2d,
                gamma,
                res,
                normed,
                scale,
                rows,
                eps,
                input_mode="packed_dual" if packed_dual else "single",
                inject_only=False,
                collect_amax=collect_amax,
            )
        else:
            self._run_epoch2slot(
                x_2d,
                sub_2d,
                g_2d,
                gamma,
                res,
                normed,
                scale,
                rows,
                eps,
                transport=mode,
                packed_dual=packed_dual,
                inject_only=False,
                collect_amax=collect_amax,
            )
        return res.view(orig_shape), normed.view(orig_shape), (scale if collect_amax else None)

    def inject_only(
        self,
        hyper_x: torch.Tensor,
        local_sub: torch.Tensor,
        gates: torch.Tensor,
        *,
        packed_dual: bool = False,
        force_mode: Optional[str] = None,
    ) -> torch.Tensor:
        rows = hyper_x.numel() // self.hc_hidden_size
        orig_shape = hyper_x.shape
        x_2d = hyper_x.view(rows, self.hc_hidden_size)
        sub_2d = local_sub.view(-1, self.hidden_size)
        g_2d = gates.view(rows, self.hc_mult)
        res = torch.empty_like(x_2d)
        mode = self._select_transport(rows, force_mode=force_mode)
        if mode == "lamport":
            self._run_lamport(
                x_2d,
                sub_2d,
                g_2d,
                self._dummy_gamma,
                res,
                res,
                self._dummy_scale,
                rows,
                0.0,
                input_mode="packed_dual" if packed_dual else "single",
                inject_only=True,
                collect_amax=False,
            )
        else:
            self._run_epoch2slot(
                x_2d,
                sub_2d,
                g_2d,
                self._dummy_gamma,
                res,
                res,
                self._dummy_scale,
                rows,
                0.0,
                transport=mode,
                packed_dual=packed_dual,
                inject_only=True,
                collect_amax=False,
            )
        return res.view(orig_shape)

    def inject_norm_ep_gather(
        self,
        hyper_x: torch.Tensor,
        down_out: torch.Tensor,
        shared_out: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        gates: torch.Tensor,
        gamma: torch.Tensor,
        global_start: int,
        num_local: int,
        eps: float,
        *,
        collect_amax: bool = True,
    ):
        rows = hyper_x.numel() // self.hc_hidden_size
        orig_shape = hyper_x.shape
        x_2d = hyper_x.view(rows, self.hc_hidden_size)
        shared_2d = shared_out.view(rows, self.hidden_size)
        down_2d = down_out.view(-1, self.hidden_size)
        ids_2d = topk_ids.view(rows, -1)
        wts_2d = topk_weights.view(rows, -1)
        g_2d = gates.view(rows, self.hc_mult)
        res = torch.empty_like(x_2d)
        normed = torch.empty_like(x_2d)
        scale = (
            torch.empty((1,), device=self.device, dtype=torch.float32)
            if collect_amax
            else self._dummy_scale
        )
        self._run_lamport(
            x_2d,
            shared_2d,
            g_2d,
            gamma,
            res,
            normed,
            scale,
            rows,
            eps,
            input_mode="ep_gather",
            inject_only=False,
            collect_amax=collect_amax,
            down_out=down_2d,
            topk_ids=ids_2d,
            topk_weights=wts_2d,
            global_start=global_start,
            num_local=num_local,
        )
        return res.view(orig_shape), normed.view(orig_shape), (scale if collect_amax else None)

    def inject_only_ep_gather(
        self,
        hyper_x: torch.Tensor,
        down_out: torch.Tensor,
        shared_out: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        gates: torch.Tensor,
        global_start: int,
        num_local: int,
    ) -> torch.Tensor:
        rows = hyper_x.numel() // self.hc_hidden_size
        orig_shape = hyper_x.shape
        x_2d = hyper_x.view(rows, self.hc_hidden_size)
        shared_2d = shared_out.view(rows, self.hidden_size)
        down_2d = down_out.view(-1, self.hidden_size)
        ids_2d = topk_ids.view(rows, -1)
        wts_2d = topk_weights.view(rows, -1)
        g_2d = gates.view(rows, self.hc_mult)
        res = torch.empty_like(x_2d)
        self._run_lamport(
            x_2d,
            shared_2d,
            g_2d,
            self._dummy_gamma,
            res,
            res,
            self._dummy_scale,
            rows,
            0.0,
            input_mode="ep_gather",
            inject_only=True,
            collect_amax=False,
            down_out=down_2d,
            topk_ids=ids_2d,
            topk_weights=wts_2d,
            global_start=global_start,
            num_local=num_local,
        )
        return res.view(orig_shape)

    def _run_lamport(
        self,
        x_2d: torch.Tensor,
        local_sub: torch.Tensor,
        g_2d: torch.Tensor,
        gamma: torch.Tensor,
        res: torch.Tensor,
        normed: torch.Tensor,
        scale: torch.Tensor,
        rows: int,
        eps: float,
        *,
        input_mode: str,
        inject_only: bool,
        collect_amax: bool,
        down_out: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        global_start: int = 0,
        num_local: int = 0,
    ) -> None:
        ids_is_i64 = topk_ids is not None and topk_ids.dtype == torch.int64
        single_col = _threads_for_hidden(self.hidden_size) == (self.hidden_size // 8)
        if input_mode == "ep_gather":
            max_branch_rows = min((self.sm_count * 7) // 8, (self.sm_count * 4) // self.hc_mult)
        else:
            max_branch_rows = (self.sm_count * 4) // self.hc_mult
        use_branch = single_col and (rows <= max_branch_rows)

        fn, min_blocks, is_branch = _compile_lamport_kernel(
            self.world_size,
            self.hidden_size,
            self.hc_mult,
            use_branch,
            input_mode,
            inject_only,
            collect_amax,
            self.enable_pdl,
            ids_is_i64,
        )
        if is_branch:
            grid_ctas = rows * self.hc_mult
        else:
            grid_ctas = max(1, min(rows, self.sm_count * min_blocks))

        d_down = down_out if down_out is not None else self._dummy_down
        d_ids = topk_ids if topk_ids is not None else (self._dummy_ids_i64 if ids_is_i64 else self._dummy_ids_i32)
        d_wts = topk_weights if topk_weights is not None else self._dummy_wts
        top_k = int(topk_ids.shape[1]) if topk_ids is not None else 1

        with tvm_ffi.use_torch_stream():
            fn(
                x_2d,
                local_sub,
                g_2d,
                gamma,
                res,
                normed,
                scale,
                self.lamp_peers,
                self.ctrl_peers,
                d_down,
                d_ids,
                d_wts,
                Int64(self._self_ctrl_int),
                Int64(self._self_lamp_int),
                Int64(self._peer0_lamp_int),
                Int32(rows),
                Int32(self.rank),
                Int64(self.lamport_plane_bytes),
                Float32(eps),
                Int32(top_k),
                Int32(global_start),
                Int32(num_local),
                Int32(grid_ctas),
            )

    def _run_epoch2slot(
        self,
        x_2d: torch.Tensor,
        local_sub: torch.Tensor,
        g_2d: torch.Tensor,
        gamma: torch.Tensor,
        res: torch.Tensor,
        normed: torch.Tensor,
        scale: torch.Tensor,
        rows: int,
        eps: float,
        *,
        transport: str,
        packed_dual: bool,
        inject_only: bool,
        collect_amax: bool,
    ) -> None:
        fn, min_blocks = _compile_epoch2slot_kernel(
            self.world_size,
            self.hidden_size,
            self.hc_mult,
            transport,
            packed_dual,
            inject_only,
            collect_amax,
            self.enable_pdl,
        )
        grid_ctas = max(1, min(rows, self.sm_count * min_blocks))
        with tvm_ffi.use_torch_stream():
            fn(
                x_2d,
                local_sub,
                g_2d,
                gamma,
                res,
                normed,
                scale,
                self.buf_peers,
                self.ctrl_peers,
                Int64(self._self_ctrl_int),
                Int64(self._self_buf_int),
                Int64(self.multicast_ptr),
                Int64(self.slot_bytes),
                Int32(rows),
                Int32(self.rank),
                Float32(eps),
                Int32(grid_ctas),
            )
