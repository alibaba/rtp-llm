# SPDX-License-Identifier: Apache-2.0
"""Unified Multi-TP (TP=2..8) Fused AllReduce + Hyper-Connection in CuTe DSL.

Two-regime architecture targeting Hopper (SM90) H-cards (H20 / H200 / H800):
  1. Latency Regime (Decode / small batches + MoE EP-Gather):
     - Unified multi-TP 3-slot zero-barrier Lamport one-way NVLink push.
     - Ring-rotated peer push + canonical rank-ordered FP32 reduction (native
       bf16x2 on TP2) for bit-exact cross-rank determinism.
     - Branch-parallel CTA grid for small batches; row-parallel for larger batches.
     - Supports single, packed_dual (routed+shared), and fused EP-gather inputs.
  2. Bandwidth Regime (Prefill / medium-large batches):
     - Unified 2-slot ping-pong monotonic 64-bit epoch control (CUDA Graph replay
       safe, zero per-CTA signal matrix, last-CTA single system fence broadcast).
     - NVLS Two-Shot (multimem.ld_reduce + multimem.st on disjoint 1/W rows).
     - Double-Buffered One-Shot TMA PeerPull (TP=2).
     - Double-Buffered Two-Shot TMA PeerPull (TP>=4 large prefill / non-NVSwitch).

Both regimes share the same PTX primitives, input adapters, control block, HC
residual injection, grouped RMSNorm, and fused FP8 per-tensor scale epilogue.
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

CTRL_EPOCH = 0       # int64 monotonic epoch for Epoch-2Slot path
CTRL_CTA_DONE0 = 16  # int32 Phase-0 grid barrier arrival count
CTRL_CTA_DONE1 = 32  # int32 Phase-1 grid barrier arrival count
CTRL_LAMP_FLAG = 48  # int32 active Lamport slot in {0, 1, 2}
CTRL_LAMP_CLEAR = 64  # int32 previous Lamport call's row count to clear
CTRL_LAMP_DONE = 80  # int32 Lamport CTA arrival count for slot advance
CTRL_AMAX_BITS = 96  # uint32 global FP32 absmax bits across grid
CTRL_AMAX_DONE = 112  # uint32 global amax CTA arrival count
CTRL_READY0 = 128    # ready[0][src] at CTRL_READY0 + src * 16 (src in 0..7)
CTRL_READY1 = 256    # ready[1][src] at CTRL_READY1 + src * 16 (src in 0..7)
CTRL_WORDS = 384     # 384 * 8 = 3072 bytes

_WAIT_TIMEOUT_NS = 30_000_000_000  # 30s trap guard against deadlocks


# ---------------------------------------------------------------------------
# Hopper SM90 PTX primitives (factory-built @dsl_user_op wrappers)
# ---------------------------------------------------------------------------
def _mk_u4_ld(ptx: str, side_effects: bool = True):
    @dsl_user_op
    def _fn(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
            ptx, "=r,=r,=r,=r,l", has_side_effects=side_effects, asm_dialect=0, loc=loc, ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))
    return _fn


def _mk_u4_st(ptx: str):
    @dsl_user_op
    def _fn(addr: Int64, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None, [v.ir_value(loc=loc, ip=ip) for v in (addr, x0, x1, x2, x3)],
            ptx, "l,r,r,r,r", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip,
        )
    return _fn


def _mk_op(ret_cls, ir_ty_fn, ptx: str, cons: str, side_effects: bool = False):
    @dsl_user_op
    def _fn(*args, loc=None, ip=None):
        res = llvm.inline_asm(
            ir_ty_fn() if ir_ty_fn is not None else None,
            [a.ir_value(loc=loc, ip=ip) for a in args],
            ptx, cons, has_side_effects=side_effects, asm_dialect=0, loc=loc, ip=ip,
        )
        return ret_cls(res) if ret_cls is not None else None
    return _fn


read_globaltimer = _mk_op(Int64, T.i64, "mov.u64 $0, %globaltimer;", "=l", True)
timeout_trap = _mk_op(None, None, "trap;", "", True)

ld_u4_global = _mk_u4_ld("ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", False)
ld_u4_cg = _mk_u4_ld("ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];")
ld_u4_volatile = _mk_u4_ld("ld.volatile.global.v4.u32 {$0, $1, $2, $3}, [$4];")
multimem_ld_reduce_bf16x8 = _mk_u4_ld("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {$0, $1, $2, $3}, [$4];")

st_u4_global = _mk_u4_st("st.global.v4.u32 [$0], {$1, $2, $3, $4};")
st_u4_wt = _mk_u4_st("st.global.wt.v4.u32 [$0], {$1, $2, $3, $4};")
st_u4_cg = _mk_u4_st("st.global.cg.v4.u32 [$0], {$1, $2, $3, $4};")
multimem_st_bf16x8 = _mk_u4_st("multimem.st.relaxed.sys.global.v4.bf16x2 [$0], {$1, $2, $3, $4};")

ld_u64_global = _mk_op(Uint64, T.i64, "ld.global.u64 $0, [$1];", "=l,l")
ld_u16_global = _mk_op(Uint32, T.i32, "ld.global.u16 $0, [$1];", "=r,l")
add_bf16x2 = _mk_op(Uint32, T.i32, "add.rn.bf16x2 $0, $1, $2;", "=r,r,r")
mul_bf16x2 = _mk_op(Uint32, T.i32, "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r")
max_bf16x2 = _mk_op(Uint32, T.i32, "max.bf16x2 $0, $1, $2;", "=r,r,r")
cvt_f32x2_to_bf16x2 = _mk_op(Uint32, T.i32, "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f")
f32_to_u32_bits = _mk_op(Uint32, T.i32, "mov.b32 $0, $1;", "=r,f")
u32_bits_to_f32 = _mk_op(Float32, T.f32, "mov.b32 $0, $1;", "=f,r")
rsqrt_f32 = _mk_op(Float32, T.f32, "rsqrt.approx.f32 $0, $1;", "=f,f")
fdiv_rn_f32 = _mk_op(Float32, T.f32, "div.rn.f32 $0, $1, $2;", "=f,f,f")
popc_u32 = _mk_op(Int32, T.i32, "popc.b32 $0, $1;", "=r,r")


@dsl_user_op
def unpack_bf16x2_to_f32(pair: Uint32, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]), [pair.ir_value(loc=loc, ip=ip)],
        "{\n  .reg .b32 t0, t1;\n  shl.b32 t0, $2, 16;\n  and.b32 t1, $2, 0xffff0000;\n"
        "  mov.b32 $0, t0;\n  mov.b32 $1, t1;\n}",
        "=f,=f,r", has_side_effects=False, asm_dialect=0, loc=loc, ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
    )


# ---------------------------------------------------------------------------
# Shared @cute.jit Device Helpers (used by ALL regimes)
# ---------------------------------------------------------------------------
@cute.jit
def ld_u4_smem(smem_ptr: cute.Pointer):
    v = cute.make_tensor(cute.recast_ptr(smem_ptr, dtype=Uint32), cute.make_layout((4,)))
    return Uint32(v[0]), Uint32(v[1]), Uint32(v[2]), Uint32(v[3])


@cute.jit
def st_u4_smem(smem_ptr: cute.Pointer, x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32):
    v = cute.make_tensor(cute.recast_ptr(smem_ptr, dtype=Uint32), cute.make_layout((4,)))
    v[0], v[1], v[2], v[3] = x0, x1, x2, x3


@cute.jit
def add_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3):
    return add_bf16x2(a0, b0), add_bf16x2(a1, b1), add_bf16x2(a2, b2), add_bf16x2(a3, b3)


@cute.jit
def mul_bf16x8_scalar(a0, a1, a2, a3, s: Uint32):
    return mul_bf16x2(a0, s), mul_bf16x2(a1, s), mul_bf16x2(a2, s), mul_bf16x2(a3, s)


@cute.jit
def acc_bf16x8_f32(a0, a1, a2, a3, a4, a5, a6, a7, v0, v1, v2, v3, w=None):
    f0, f1 = unpack_bf16x2_to_f32(v0)
    f2, f3 = unpack_bf16x2_to_f32(v1)
    f4, f5 = unpack_bf16x2_to_f32(v2)
    f6, f7 = unpack_bf16x2_to_f32(v3)
    if cutlass.const_expr(w is None):
        return a0 + f0, a1 + f1, a2 + f2, a3 + f3, a4 + f4, a5 + f5, a6 + f6, a7 + f7
    return (
        a0 + f0 * w, a1 + f1 * w, a2 + f2 * w, a3 + f3 * w,
        a4 + f4 * w, a5 + f5 * w, a6 + f6 * w, a7 + f7 * w,
    )


@cute.jit
def pack_f32x8_to_bf16x8(a0, a1, a2, a3, a4, a5, a6, a7):
    return (
        cvt_f32x2_to_bf16x2(a0, a1), cvt_f32x2_to_bf16x2(a2, a3),
        cvt_f32x2_to_bf16x2(a4, a5), cvt_f32x2_to_bf16x2(a6, a7),
    )


@cute.jit
def neg_zero_lane_mask(w: Uint32) -> Uint32:
    c8, c7 = Uint32(0x80008000), Uint32(0x7FFF7FFF)
    d = w ^ c8
    return (~(((d & c7) + c7) | d)) & c8


@cute.jit
def sanitize_neg_zero_u4(x0, x1, x2, x3):
    return (
        x0 ^ neg_zero_lane_mask(x0), x1 ^ neg_zero_lane_mask(x1),
        x2 ^ neg_zero_lane_mask(x2), x3 ^ neg_zero_lane_mask(x3),
    )


@cute.jit
def has_neg_zero_u4(x0, x1, x2, x3):
    return (
        neg_zero_lane_mask(x0) | neg_zero_lane_mask(x1)
        | neg_zero_lane_mask(x2) | neg_zero_lane_mask(x3)
    ) != Uint32(0)


@cute.jit
def dup_bf16_u32(gate_u16: Uint32) -> Uint32:
    g = gate_u16 & Uint32(0xFFFF)
    return g | (g << Uint32(16))


@cute.jit
def sum_sq_u4(x0, x1, x2, x3) -> Float32:
    f0, f1 = unpack_bf16x2_to_f32(x0)
    f2, f3 = unpack_bf16x2_to_f32(x1)
    f4, f5 = unpack_bf16x2_to_f32(x2)
    f6, f7 = unpack_bf16x2_to_f32(x3)
    return (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3) + (f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7)


@cute.jit
def _norm_pair(xp: Uint32, gp: Uint32, inv_rms: Float32, amax_pair: Uint32, collect_amax: cutlass.Constexpr):
    x0, x1 = unpack_bf16x2_to_f32(xp)
    g0, g1 = unpack_bf16x2_to_f32(gp)
    out = cvt_f32x2_to_bf16x2((x0 * inv_rms) * (Float32(1.0) + g0), (x1 * inv_rms) * (Float32(1.0) + g1))
    if cutlass.const_expr(collect_amax):
        amax_pair = max_bf16x2(amax_pair, out & Uint32(0x7FFF7FFF))
    return out, amax_pair


@cute.jit
def norm_u4_bf16(x0, x1, x2, x3, g0, g1, g2, g3, inv_rms: Float32, amax_pair: Uint32, collect_amax: cutlass.Constexpr):
    o0, amax_pair = _norm_pair(x0, g0, inv_rms, amax_pair, collect_amax)
    o1, amax_pair = _norm_pair(x1, g1, inv_rms, amax_pair, collect_amax)
    o2, amax_pair = _norm_pair(x2, g2, inv_rms, amax_pair, collect_amax)
    o3, amax_pair = _norm_pair(x3, g3, inv_rms, amax_pair, collect_amax)
    return o0, o1, o2, o3, amax_pair


@cute.jit
def block_inv_rms_single(
    sq_acc: Float32, sh_warp, sh_inv_rms, eps: Float32, warp: Int32, lane: Int32,
    hidden: cutlass.Constexpr, num_warps: cutlass.Constexpr,
) -> Float32:
    sq = cute.arch.warp_reduction_sum(sq_acc)
    if lane == Int32(0):
        sh_warp[0, warp] = sq
    cute.arch.sync_threads()
    if warp == Int32(0):
        v = Float32(0.0)
        if lane < Int32(num_warps):
            v = sh_warp[0, lane]
        v = cute.arch.warp_reduction_sum(v)
        if lane == Int32(0):
            sh_inv_rms[0] = rsqrt_f32(v * Float32(1.0 / float(hidden)) + eps)
    cute.arch.sync_threads()
    return sh_inv_rms[0]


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


try:
    _ = cute.arch.fmax
    _HAS_CUTE_ARCH_FMAX = True
except AttributeError:
    _HAS_CUTE_ARCH_FMAX = False


@cute.jit
def finalize_grid_fp8_scale(
    amax_pair: Uint32, sh_amax, self_ctrl: cute.Pointer, scale_out: cute.Tensor,
    warp: Int32, lane: Int32, tidx: Int32, grid_ctas: Int32, num_warps: cutlass.Constexpr,
):
    a_lo, a_hi = unpack_bf16x2_to_f32(amax_pair)
    if cutlass.const_expr(_HAS_CUTE_ARCH_FMAX):
        val = cute.arch.fmax(a_lo, a_hi)
    else:
        val = a_lo if a_lo > a_hi else a_hi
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
                final_bits = cute.arch.atomic_exch(amax_ptr.llvm_ptr, Uint32(0), sem="relaxed", scope="gpu")
                cute.arch.store(done_ptr.llvm_ptr, Uint32(0), cop="wt")
                scale_out[0] = fdiv_rn_f32(u32_bits_to_f32(final_bits), Float32(448.0))


@cute.jit
def mp_grid_barrier(
    self_ctrl: cute.Pointer, ctrl_peers: cute.Tensor, rank: Int32, epoch: Int64,
    tidx: Int32, grid_ctas: Int32, world: cutlass.Constexpr,
    phase: cutlass.Constexpr, advance_epoch: cutlass.Constexpr,
):
    """Monotonic-epoch cross-GPU barrier (requires co-resident grid_ctas)."""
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
                    epoch, sem="relaxed", scope="sys",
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
def load_local_sub_u4(sub_addr: Int64, row_byte_off: Int64, total_bytes: Int64, packed_dual: cutlass.Constexpr):
    v0, v1, v2, v3 = ld_u4_global(sub_addr + row_byte_off)
    if cutlass.const_expr(packed_dual):
        s0, s1, s2, s3 = ld_u4_global(sub_addr + total_bytes + row_byte_off)
        v0, v1, v2, v3 = add_bf16x8(v0, v1, v2, v3, s0, s1, s2, s3)
    return v0, v1, v2, v3


@cute.jit
def ep_gather_load_row_meta(
    topk_ids_addr: Int64, topk_weights_addr: Int64, row: Int32, top_k: Int32,
    global_start: Int32, num_local: Int32, ids_is_i64: cutlass.Constexpr,
    sh_slots, sh_weights, sh_num_local, tidx: Int32,
):
    if tidx < Int32(32):
        base = Int64(row) * Int64(top_k)
        hit = cutlass.Boolean(False)
        w = Float32(0.0)
        if tidx < top_k:
            if cutlass.const_expr(ids_is_i64):
                id_ptr = cute.make_ptr(Int64, topk_ids_addr + (base + Int64(tidx)) * Int64(8), cute.AddressSpace.gmem, assumed_align=8)
                eid = cute.arch.load(id_ptr.llvm_ptr, Int64)
            else:
                id_ptr = cute.make_ptr(Int32, topk_ids_addr + (base + Int64(tidx)) * Int64(4), cute.AddressSpace.gmem, assumed_align=4)
                eid = Int64(cute.arch.load(id_ptr.llvm_ptr, Int32))
            if eid >= Int64(global_start) and eid < Int64(global_start + num_local):
                hit = cutlass.Boolean(True)
                wt_ptr = cute.make_ptr(Float32, topk_weights_addr + (base + Int64(tidx)) * Int64(4), cute.AddressSpace.gmem, assumed_align=4)
                w = cute.arch.load(wt_ptr.llvm_ptr, Float32)
        mask = Uint32(cute.arch.vote_ballot_sync(hit))
        if hit:
            dst = popc_u32(mask & ((Uint32(1) << Uint32(tidx)) - Uint32(1)))
            sh_slots[dst] = Int32(base) + tidx
            sh_weights[dst] = w
        if tidx == Int32(0):
            sh_num_local[0] = popc_u32(mask)


@cute.jit
def ep_gather_reduce_u4(
    down_addr: Int64, shared_addr: Int64, sh_slots, sh_weights, n_local: Int32,
    row_bytes: Int64, col_byte_off: Int64, row_col_byte_off: Int64,
):
    a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Float32(0.0)
    i = Int32(0)
    while i < n_local:
        v0, v1, v2, v3 = ld_u4_global(down_addr + Int64(sh_slots[i]) * row_bytes + col_byte_off)
        a0, a1, a2, a3, a4, a5, a6, a7 = acc_bf16x8_f32(
            a0, a1, a2, a3, a4, a5, a6, a7, v0, v1, v2, v3, sh_weights[i]
        )
        i = i + Int32(1)
    r0, r1, r2, r3 = pack_f32x8_to_bf16x8(a0, a1, a2, a3, a4, a5, a6, a7)
    s0, s1, s2, s3 = ld_u4_global(shared_addr + row_col_byte_off)
    return add_bf16x8(r0, r1, r2, r3, s0, s1, s2, s3)


# ---------------------------------------------------------------------------
# Shared Kernel Geometry & Unified HC Epilogues (used by BOTH regimes)
# ---------------------------------------------------------------------------
def _threads_for_hidden(hidden: int) -> int:
    assert hidden > 0 and hidden % 8 == 0, f"hidden={hidden} must be a positive multiple of 8"
    row_u4 = hidden // 8
    return row_u4 if (row_u4 <= 512 and row_u4 % 32 == 0) else 256


class _TpArHcKernelBase:
    """Shared geometry and unified single-col / general HC+RMSNorm epilogues."""

    def _init_common(self, world: int, hidden: int, hc_mult: int, inject_only: bool, collect_amax: bool, enable_pdl: bool):
        self.world = world
        self.hidden = hidden
        self.hc_mult = hc_mult
        self.row_u4 = hidden // 8
        self.row_bytes = hidden * 2
        self.threads = _threads_for_hidden(hidden)
        self.num_warps = self.threads // 32
        self.single_col = self.threads == self.row_u4
        self.inject_only = inject_only
        self.collect_amax = collect_amax and (not inject_only)
        self.enable_pdl = enable_pdl

    @cute.jit
    def _alloc_norm_smem(self, smem):
        sh_warp = cute.make_tensor(
            cute.recast_ptr(smem.allocate(self.hc_mult * self.num_warps * 4, 16), dtype=Float32),
            cute.make_layout((self.hc_mult, self.num_warps)),
        )
        sh_inv_rms = cute.make_tensor(
            cute.recast_ptr(smem.allocate(self.hc_mult * 4, 16), dtype=Float32), cute.make_layout((self.hc_mult,))
        )
        sh_amax = cute.make_tensor(
            cute.recast_ptr(smem.allocate(self.num_warps * 4, 16), dtype=Float32), cute.make_layout((self.num_warps,))
        )
        return sh_warp, sh_inv_rms, sh_amax

    @cute.jit
    def _ep_addrs(self, ep_tensors):
        hx, gt, gm, ro, no = ep_tensors
        return hx.iterator.toint(), gt.iterator.toint(), gm.iterator.toint(), ro.iterator.toint(), no.iterator.toint()

    @cute.jit
    def _hc_epilogue_single_col(
        self, r: Int32, rows: Int32, grid_ctas: Int32, sub, ep_addrs, sh, amax_pair: Uint32, eps: Float32, tid
    ) -> Uint32:
        sub0, sub1, sub2, sub3 = sub
        x_addr, gates_addr, gamma_addr, res_addr, norm_addr = ep_addrs
        sh_res_ptr, sh_warp, sh_inv_rms = sh
        warp, lane, tidx = tid
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        col_byte_off = Int64(tidx) * Int64(16)
        packed_gate = Uint64(0)
        if cutlass.const_expr(hc_mult == 4):
            packed_gate = ld_u64_global(gates_addr + Int64(r) * Int64(8))

        if cutlass.const_expr((not self.inject_only) and (not self.use_smem_res)):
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
            if cutlass.const_expr(not self.inject_only):
                if cutlass.const_expr(self.use_smem_res):
                    st_u4_smem(sh_res_ptr + (Int32(g) * Int32(self.threads) + tidx) * Int32(4), r0, r1, r2, r3)
                else:
                    res_rmem[g, 0], res_rmem[g, 1], res_rmem[g, 2], res_rmem[g, 3] = r0, r1, r2, r3
                sq = cute.arch.warp_reduction_sum(sum_sq_u4(r0, r1, r2, r3))
                if lane == Int32(0):
                    sh_warp[g, warp] = sq

        if cutlass.const_expr(not self.inject_only):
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
                    rr0, rr1, rr2, rr3 = ld_u4_smem(sh_res_ptr + (Int32(g) * Int32(self.threads) + tidx) * Int32(4))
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
    def _hc_epilogue_general(
        self, r: Int32, ep_addrs, sh, eps: Float32, amax_pair: Uint32, tid, src_ctx
    ) -> Uint32:
        x_addr, gates_addr, gamma_addr, res_addr, norm_addr = ep_addrs
        _, sh_warp, sh_inv_rms = sh
        warp, lane, tidx = tid
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        for g in cutlass.range_constexpr(hc_mult):
            g_dup = dup_bf16_u32(load_gate_u16(gates_addr, r, g, hc_mult))
            sq_acc = Float32(0.0)
            c1 = tidx
            while c1 < Int32(self.row_u4):
                c1_off = Int64(c1) * Int64(16)
                sub0, sub1, sub2, sub3 = self._fetch_reduced_sub_col(r, c1, c1_off, src_ctx)
                o1_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + c1_off
                x0, x1, x2, x3 = ld_u4_global(x_addr + o1_off)
                i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, g_dup)
                r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)
                st_u4_global(res_addr + o1_off, r0, r1, r2, r3)
                if cutlass.const_expr(not self.inject_only):
                    sq_acc = sq_acc + sum_sq_u4(r0, r1, r2, r3)
                c1 = c1 + Int32(self.threads)
            if cutlass.const_expr(not self.inject_only):
                inv_rms = block_inv_rms_single(sq_acc, sh_warp, sh_inv_rms, eps, warp, lane, self.hidden, self.num_warps)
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
# Regime 1: Unified Multi-TP 3-Slot Lamport Kernel (TP=2..8, Decode + EP-Gather)
# ---------------------------------------------------------------------------
class TpArHcLamportKernel(_TpArHcKernelBase):
    """Unified multi-TP 3-slot zero-barrier Lamport kernel."""

    def __init__(
        self, world: int, hidden: int, hc_mult: int, *,
        branch_parallel: bool, input_mode: str, inject_only: bool,
        collect_amax: bool, enable_pdl: bool, ids_is_i64: bool = False,
    ) -> None:
        self._init_common(world, hidden, hc_mult, inject_only, collect_amax, enable_pdl)
        self.branch_parallel = branch_parallel and self.single_col
        self.input_mode = input_mode
        self.packed_dual = input_mode == "packed_dual"
        self.ep_gather = input_mode == "ep_gather"
        self.ids_is_i64 = ids_is_i64
        self.use_smem_res = (
            self.single_col
            and (not self.branch_parallel)
            and (not self.inject_only)
            and (hc_mult * self.row_bytes <= 32 * 1024)
        )
        self.sh_res_bytes = (hc_mult * self.row_bytes) if self.use_smem_res else 0
        self.min_blocks_per_mp = 4 if (self.branch_parallel or self.inject_only or self.use_smem_res) else 3
        meta_bytes = 64 + hc_mult * self.num_warps * 4 + hc_mult * 4 + self.num_warps * 4 + MAX_TOPK * 8 + 128
        self.smem_bytes = ((self.sh_res_bytes + meta_bytes + 127) // 128) * 128

    @cute.jit
    def _push_to_peers(
        self, lamp_peers: cute.Tensor, peer0_lamp_addr: Int64, slot_byte_off: Int64,
        plane_bytes: Int64, row_col_byte_off: Int64, v, rank: Int32,
    ):
        s0, s1, s2, s3 = sanitize_neg_zero_u4(v[0], v[1], v[2], v[3])
        if cutlass.const_expr(self.world == 2):
            st_u4_wt(peer0_lamp_addr + slot_byte_off + row_col_byte_off, s0, s1, s2, s3)
        else:
            for step in cutlass.range_constexpr(1, self.world):
                dst = rank + Int32(step)
                if dst >= Int32(self.world):
                    dst = dst - Int32(self.world)
                dst_plane = rank if rank < dst else (rank - Int32(1))
                dst_addr = lamp_peers[dst] + slot_byte_off + Int64(dst_plane) * plane_bytes + row_col_byte_off
                st_u4_wt(dst_addr, s0, s1, s2, s3)

    @cute.jit
    def _poll_and_reduce(
        self, self_slot_addr: Int64, plane_bytes: Int64, row_col_byte_off: Int64, lv, rank: Int32
    ):
        l0, l1, l2, l3 = lv
        if cutlass.const_expr(self.world == 2):
            p0, p1, p2, p3 = lamport_poll_u4(self_slot_addr + row_col_byte_off)
            return add_bf16x8(l0, l1, l2, l3, p0, p1, p2, p3)
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Float32(0.0)
        for src in cutlass.range_constexpr(self.world):
            v0, v1, v2, v3 = l0, l1, l2, l3
            if Int32(src) != rank:
                pslot = Int32(src) if Int32(src) < rank else Int32(src - 1)
                v0, v1, v2, v3 = lamport_poll_u4(self_slot_addr + Int64(pslot) * plane_bytes + row_col_byte_off)
            a0, a1, a2, a3, a4, a5, a6, a7 = acc_bf16x8_f32(a0, a1, a2, a3, a4, a5, a6, a7, v0, v1, v2, v3)
        return pack_f32x8_to_bf16x8(a0, a1, a2, a3, a4, a5, a6, a7)

    @cute.jit
    def _fetch_reduced_sub_col(self, r: Int32, c1: Int32, c1_off: Int64, src_ctx):
        sub_addr, down_addr, self_slot_addr, sh_slots, sh_weights, n_local, plane_bytes, total_bytes, rank = src_ctx
        row_bytes = Int64(self.row_bytes)
        rc1_off = Int64(r) * row_bytes + c1_off
        if cutlass.const_expr(self.ep_gather):
            lv = ep_gather_reduce_u4(down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, c1_off, rc1_off)
        else:
            lv = load_local_sub_u4(sub_addr, rc1_off, total_bytes, self.packed_dual)
        return self._poll_and_reduce(self_slot_addr, plane_bytes, rc1_off, lv, rank)

    @cute.jit
    def _advance_and_clear(
        self, self_ctrl: cute.Pointer, self_clear_addr: Int64, slot: Int32, rows: Int32,
        clear_rows: Int32, plane_bytes: Int64, bidx: Int32, tidx: Int32, grid_ctas: Int32,
    ):
        if tidx == Int32(0):
            done_ptr = cute.recast_ptr(self_ctrl + CTRL_LAMP_DONE, dtype=Uint32)
            done = cute.arch.atomic_add(done_ptr.llvm_ptr, Uint32(1), sem="acq_rel", scope="gpu")
            if done + Uint32(1) == Uint32(grid_ctas):
                next_slot = Int32(0) if slot == Int32(2) else (slot + Int32(1))
                cute.arch.store(cute.recast_ptr(self_ctrl + CTRL_LAMP_FLAG, dtype=Int32).llvm_ptr, next_slot, cop="wt")
                cute.arch.store(cute.recast_ptr(self_ctrl + CTRL_LAMP_CLEAR, dtype=Int32).llvm_ptr, rows, cop="wt")
                cute.arch.store(done_ptr.llvm_ptr, Uint32(0), cop="wt")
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
                    st_u4_wt(self_clear_addr + p * plane_bytes + (idx - p * plane_clear_u4) * Int64(16), nz, nz, nz, nz)
                    idx = idx + gstride

    @cute.jit
    def __call__(
        self, hyper_x: cute.Tensor, local_sub: cute.Tensor, gates: cute.Tensor, gamma: cute.Tensor,
        residual_out: cute.Tensor, norm_out: cute.Tensor, scale_out: cute.Tensor,
        lamp_peers: cute.Tensor, ctrl_peers: cute.Tensor, down_out: cute.Tensor,
        topk_ids: cute.Tensor, topk_weights: cute.Tensor, self_ctrl_addr: Int64,
        self_lamp_addr: Int64, peer0_lamp_addr: Int64, rows: Int32, rank: Int32,
        plane_bytes: Int64, eps: Float32, top_k: Int32, global_start: Int32,
        num_local: Int32, grid_ctas: Int32, stream,
    ):
        self.kernel(
            hyper_x, local_sub, gates, gamma, residual_out, norm_out, scale_out,
            lamp_peers, ctrl_peers, down_out, topk_ids, topk_weights, self_ctrl_addr,
            self_lamp_addr, peer0_lamp_addr, rows, rank, plane_bytes, eps,
            top_k, global_start, num_local,
        ).launch(
            grid=(grid_ctas, 1, 1), block=(self.threads, 1, 1), smem=self.smem_bytes,
            min_blocks_per_mp=self.min_blocks_per_mp, use_pdl=self.enable_pdl, stream=stream,
        )

    @cute.kernel
    def kernel(
        self, hyper_x: cute.Tensor, local_sub: cute.Tensor, gates: cute.Tensor, gamma: cute.Tensor,
        residual_out: cute.Tensor, norm_out: cute.Tensor, scale_out: cute.Tensor,
        lamp_peers: cute.Tensor, ctrl_peers: cute.Tensor, down_out: cute.Tensor,
        topk_ids: cute.Tensor, topk_weights: cute.Tensor, self_ctrl_addr: Int64,
        self_lamp_addr: Int64, peer0_lamp_addr: Int64, rows: Int32, rank: Int32,
        plane_bytes: Int64, eps: Float32, top_k: Int32, global_start: Int32, num_local: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        tid = (warp, lane, tidx)

        row_bytes = Int64(self.row_bytes)
        slot_bytes = Int64(self.world - 1) * plane_bytes
        total_bytes = Int64(rows) * row_bytes

        smem = utils.SmemAllocator()
        sh_res_ptr = cute.recast_ptr(smem.allocate(max(16, self.sh_res_bytes), 16), dtype=Uint32)
        sh_meta = cute.make_tensor(cute.recast_ptr(smem.allocate(16, 16), dtype=Int32), cute.make_layout((4,)))
        sh_warp, sh_inv_rms, sh_amax = self._alloc_norm_smem(smem)
        sh_slots = cute.make_tensor(cute.recast_ptr(smem.allocate(MAX_TOPK * 4, 16), dtype=Int32), cute.make_layout((MAX_TOPK,)))
        sh_weights = cute.make_tensor(cute.recast_ptr(smem.allocate(MAX_TOPK * 4, 16), dtype=Float32), cute.make_layout((MAX_TOPK,)))
        sh_num_local = cute.make_tensor(cute.recast_ptr(smem.allocate(4, 16), dtype=Int32), cute.make_layout((1,)))

        ep_addrs = self._ep_addrs((hyper_x, gates, gamma, residual_out, norm_out))
        sub_addr = local_sub.iterator.toint()
        ep_ctx = (
            down_out.iterator.toint(), topk_ids.iterator.toint(), topk_weights.iterator.toint(),
            sh_slots, sh_weights, sh_num_local, top_k, global_start, num_local,
        )
        self_ctrl = cute.make_ptr(Int64, self_ctrl_addr, cute.AddressSpace.gmem, assumed_align=8)
        sh = (sh_res_ptr, sh_warp, sh_inv_rms)
        comm_ctx = (lamp_peers, self_ctrl, self_lamp_addr, peer0_lamp_addr, plane_bytes, slot_bytes, total_bytes)
        run_ctx = (rows, rank, eps, bidx, grid_ctas, tid)

        if cutlass.const_expr(self.branch_parallel):
            self._run_branch_parallel(ep_addrs, sub_addr, ep_ctx, scale_out, comm_ctx, sh, sh_meta, sh_amax, run_ctx)
        else:
            self._run_row_parallel(ep_addrs, sub_addr, ep_ctx, scale_out, comm_ctx, sh, sh_meta, sh_amax, run_ctx)

    @cute.jit
    def _load_slot_meta(self, self_ctrl: cute.Pointer, self_lamp_base: Int64, slot_bytes: Int64, sh_meta, tidx: Int32):
        if tidx == Int32(0):
            sh_meta[0] = cute.arch.load(cute.recast_ptr(self_ctrl + CTRL_LAMP_FLAG, dtype=Int32).llvm_ptr, Int32, cop="cv")
            sh_meta[1] = cute.arch.load(cute.recast_ptr(self_ctrl + CTRL_LAMP_CLEAR, dtype=Int32).llvm_ptr, Int32, cop="cv")
        cute.arch.sync_threads()
        slot, clear_rows = sh_meta[0], sh_meta[1]
        clear_slot = Int32(2) if slot == Int32(0) else (slot - Int32(1))
        slot_byte_off = Int64(slot) * slot_bytes
        return slot, clear_rows, slot_byte_off, self_lamp_base + slot_byte_off, self_lamp_base + Int64(clear_slot) * slot_bytes

    @cute.jit
    def _run_branch_parallel(self, ep_addrs, sub_addr, ep_ctx, scale_out, comm_ctx, sh, sh_meta, sh_amax, run_ctx):
        x_addr, gates_addr, gamma_addr, res_addr, norm_addr = ep_addrs
        down_addr, ids_addr, wts_addr, sh_slots, sh_weights, sh_num_local, top_k, global_start, num_local = ep_ctx
        lamp_peers, self_ctrl, self_lamp_base, peer0_lamp_addr, plane_bytes, slot_bytes, total_bytes = comm_ctx
        _, sh_warp, sh_inv_rms = sh
        rows, rank, eps, bidx, grid_ctas, tid = run_ctx
        warp, lane, tidx = tid
        hc_mult = self.hc_mult
        row_bytes = Int64(self.row_bytes)
        r = bidx // Int32(hc_mult)
        g = bidx - r * Int32(hc_mult)
        col_byte_off = Int64(tidx) * Int64(16)
        branch_off = (Int64(r) * Int64(hc_mult) + Int64(g)) * row_bytes + col_byte_off

        # Preload operands independent of preceding sublayer during PDL window.
        x0, x1, x2, x3 = ld_u4_global(x_addr + branch_off)
        gate_u16 = load_gate_u16(gates_addr, r, g, hc_mult)
        gm0 = gm1 = gm2 = gm3 = Uint32(0)
        if cutlass.const_expr(not self.inject_only):
            gm0, gm1, gm2, gm3 = ld_u4_global(gamma_addr + Int64(g) * row_bytes + col_byte_off)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ep_gather):
            ep_gather_load_row_meta(
                ids_addr, wts_addr, r, top_k, global_start, num_local, self.ids_is_i64,
                sh_slots, sh_weights, sh_num_local, tidx,
            )
        slot, clear_rows, slot_byte_off, self_slot_addr, self_clear_addr = self._load_slot_meta(
            self_ctrl, self_lamp_base, slot_bytes, sh_meta, tidx
        )
        row_col_off = Int64(r) * row_bytes + col_byte_off

        l0 = l1 = l2 = l3 = Uint32(0)
        if cutlass.const_expr(self.ep_gather):
            n_local = sh_num_local[0]
            w_lo = (g * Int32(self.num_warps)) // Int32(hc_mult)
            w_hi = ((g + Int32(1)) * Int32(self.num_warps)) // Int32(hc_mult)
            if warp >= w_lo and warp < w_hi:
                l0, l1, l2, l3 = ep_gather_reduce_u4(
                    down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, col_byte_off, row_col_off
                )
                self._push_to_peers(
                    lamp_peers, peer0_lamp_addr, slot_byte_off, plane_bytes, row_col_off, (l0, l1, l2, l3), rank
                )
                self._advance_and_clear(self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas)
            else:
                self._advance_and_clear(self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas)
                l0, l1, l2, l3 = ep_gather_reduce_u4(
                    down_addr, sub_addr, sh_slots, sh_weights, n_local, row_bytes, col_byte_off, row_col_off
                )
        else:
            l0, l1, l2, l3 = load_local_sub_u4(sub_addr, row_col_off, total_bytes, self.packed_dual)
            push_lo = (g * Int32(self.threads)) // Int32(hc_mult)
            push_hi = ((g + Int32(1)) * Int32(self.threads)) // Int32(hc_mult)
            if tidx >= push_lo and tidx < push_hi:
                self._push_to_peers(
                    lamp_peers, peer0_lamp_addr, slot_byte_off, plane_bytes, row_col_off, (l0, l1, l2, l3), rank
                )
            self._advance_and_clear(self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas)

        sub0, sub1, sub2, sub3 = self._poll_and_reduce(self_slot_addr, plane_bytes, row_col_off, (l0, l1, l2, l3), rank)
        i0, i1, i2, i3 = mul_bf16x8_scalar(sub0, sub1, sub2, sub3, dup_bf16_u32(gate_u16))
        r0, r1, r2, r3 = add_bf16x8(x0, x1, x2, x3, i0, i1, i2, i3)

        if cutlass.const_expr(self.inject_only):
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            st_u4_global(res_addr + branch_off, r0, r1, r2, r3)
        else:
            st_u4_global(res_addr + branch_off, r0, r1, r2, r3)
            inv_rms = block_inv_rms_single(
                sum_sq_u4(r0, r1, r2, r3), sh_warp, sh_inv_rms, eps, warp, lane, self.hidden, self.num_warps
            )
            n0, n1, n2, n3, amax_pair = norm_u4_bf16(
                r0, r1, r2, r3, gm0, gm1, gm2, gm3, inv_rms, Uint32(0), self.collect_amax
            )
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            st_u4_global(norm_addr + branch_off, n0, n1, n2, n3)
            if cutlass.const_expr(self.collect_amax):
                finalize_grid_fp8_scale(
                    amax_pair, sh_amax, self_ctrl, scale_out, warp, lane, tidx, grid_ctas, self.num_warps
                )

    @cute.jit
    def _run_row_parallel(self, ep_addrs, sub_addr, ep_ctx, scale_out, comm_ctx, sh, sh_meta, sh_amax, run_ctx):
        down_addr, ids_addr, wts_addr, sh_slots, sh_weights, sh_num_local, top_k, global_start, num_local = ep_ctx
        lamp_peers, self_ctrl, self_lamp_base, peer0_lamp_addr, plane_bytes, slot_bytes, total_bytes = comm_ctx
        rows, rank, eps, bidx, grid_ctas, tid = run_ctx
        warp, lane, tidx = tid
        row_bytes = Int64(self.row_bytes)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        slot, clear_rows, slot_byte_off, self_slot_addr, self_clear_addr = self._load_slot_meta(
            self_ctrl, self_lamp_base, slot_bytes, sh_meta, tidx
        )

        # Phase 1: Push all assigned rows over NVLink (cache first row in regs when single_col).
        ls0 = ls1 = ls2 = ls3 = Uint32(0)
        r = bidx
        while r < rows:
            n_local_p1 = Int32(0)
            if cutlass.const_expr(self.ep_gather):
                ep_gather_load_row_meta(
                    ids_addr, wts_addr, r, top_k, global_start, num_local, self.ids_is_i64,
                    sh_slots, sh_weights, sh_num_local, tidx,
                )
                cute.arch.sync_threads()
                n_local_p1 = sh_num_local[0]
            col = tidx
            while col < Int32(self.row_u4):
                c_off = Int64(col) * Int64(16)
                rc_off = Int64(r) * row_bytes + c_off
                if cutlass.const_expr(self.ep_gather):
                    v0, v1, v2, v3 = ep_gather_reduce_u4(
                        down_addr, sub_addr, sh_slots, sh_weights, n_local_p1, row_bytes, c_off, rc_off
                    )
                else:
                    v0, v1, v2, v3 = load_local_sub_u4(sub_addr, rc_off, total_bytes, self.packed_dual)
                self._push_to_peers(
                    lamp_peers, peer0_lamp_addr, slot_byte_off, plane_bytes, rc_off, (v0, v1, v2, v3), rank
                )
                if cutlass.const_expr(self.single_col):
                    if r == bidx:
                        ls0, ls1, ls2, ls3 = v0, v1, v2, v3
                col = col + Int32(self.threads)
            if cutlass.const_expr(self.ep_gather):
                cute.arch.sync_threads()
            r = r + grid_ctas

        # Phase 2: Advance slot + clear previous slot overlapped with NVLink flight.
        self._advance_and_clear(self_ctrl, self_clear_addr, slot, rows, clear_rows, plane_bytes, bidx, tidx, grid_ctas)

        # Phase 3: Poll peer planes, reduce, and run shared HC Epilogue.
        amax_pair = Uint32(0)
        r3 = bidx
        while r3 < rows:
            n_local_p3 = Int32(0)
            if cutlass.const_expr(self.ep_gather):
                if not (cutlass.const_expr(self.single_col) and r3 == bidx):
                    ep_gather_load_row_meta(
                        ids_addr, wts_addr, r3, top_k, global_start, num_local, self.ids_is_i64,
                        sh_slots, sh_weights, sh_num_local, tidx,
                    )
                    cute.arch.sync_threads()
                n_local_p3 = sh_num_local[0]

            if cutlass.const_expr(self.single_col):
                c_off = Int64(tidx) * Int64(16)
                rc_off = Int64(r3) * row_bytes + c_off
                l0 = l1 = l2 = l3 = Uint32(0)
                if r3 == bidx:
                    l0, l1, l2, l3 = ls0, ls1, ls2, ls3
                elif cutlass.const_expr(self.ep_gather):
                    l0, l1, l2, l3 = ep_gather_reduce_u4(
                        down_addr, sub_addr, sh_slots, sh_weights, n_local_p3, row_bytes, c_off, rc_off
                    )
                else:
                    l0, l1, l2, l3 = load_local_sub_u4(sub_addr, rc_off, total_bytes, self.packed_dual)
                sub = self._poll_and_reduce(self_slot_addr, plane_bytes, rc_off, (l0, l1, l2, l3), rank)
                amax_pair = self._hc_epilogue_single_col(r3, rows, grid_ctas, sub, ep_addrs, sh, amax_pair, eps, tid)
            else:
                src_ctx = (sub_addr, down_addr, self_slot_addr, sh_slots, sh_weights, n_local_p3, plane_bytes, total_bytes, rank)
                amax_pair = self._hc_epilogue_general(r3, ep_addrs, sh, eps, amax_pair, tid, src_ctx)
            if cutlass.const_expr(self.ep_gather):
                cute.arch.sync_threads()
            r3 = r3 + grid_ctas

        if cutlass.const_expr(self.enable_pdl and (not self.single_col or self.inject_only)):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.collect_amax):
            finalize_grid_fp8_scale(
                amax_pair, sh_amax, self_ctrl, scale_out, warp, lane, tidx, grid_ctas, self.num_warps
            )


# ---------------------------------------------------------------------------
# Regime 2: Unified Monotonic-Epoch 2-Slot Kernel (NVLS / TMA Pull / TMA 2-Shot)
# ---------------------------------------------------------------------------
class TpArHcEpoch2SlotKernel(_TpArHcKernelBase):
    """Unified 2-slot ping-pong monotonic-epoch kernel for TP=2..8 Prefill."""

    def __init__(
        self, world: int, hidden: int, hc_mult: int, *,
        transport: str, packed_dual: bool, inject_only: bool,
        collect_amax: bool, enable_pdl: bool,
    ) -> None:
        assert transport in ("nvls_twoshot", "tma_pull", "tma_twoshot")
        self._init_common(world, hidden, hc_mult, inject_only, collect_amax, enable_pdl)
        self.transport = transport
        self.is_tma = transport in ("tma_pull", "tma_twoshot")
        self.packed_dual = packed_dual

        if self.is_tma:
            peer_row_bytes = (world - 1) * self.row_bytes
            self.stages = 2 if (2 * peer_row_bytes <= 180 * 1024) else 1
            self.tma_buf_bytes = self.stages * peer_row_bytes
        else:
            self.stages = 0
            self.tma_buf_bytes = 0

        if transport == "tma_twoshot":
            p2_tma_bytes = self.stages * self.row_bytes
            self.use_smem_res = self.single_col and (not self.inject_only) and (p2_tma_bytes + hc_mult * self.row_bytes <= 64 * 1024)
            self.sh_res_bytes = (hc_mult * self.row_bytes) if self.use_smem_res else 0
            self.tma_overlay_bytes = max(self.tma_buf_bytes, p2_tma_bytes + self.sh_res_bytes)
            data_smem_bytes = self.tma_overlay_bytes
        else:
            self.use_smem_res = self.single_col and (not self.inject_only) and (self.tma_buf_bytes + hc_mult * self.row_bytes <= 64 * 1024)
            self.sh_res_bytes = (hc_mult * self.row_bytes) if self.use_smem_res else 0
            self.tma_overlay_bytes = self.tma_buf_bytes
            data_smem_bytes = self.tma_buf_bytes + self.sh_res_bytes

        meta_bytes = 128 + hc_mult * self.num_warps * 4 + hc_mult * 4 + self.num_warps * 4 + 256
        self.smem_bytes = ((data_smem_bytes + meta_bytes + 127) // 128) * 128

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
    def _tma_copy_1d(self, g_base: Int64, row: Int32, s_ptr: cute.Pointer, mbar: cute.Pointer):
        copy_atom = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), BFloat16, num_bits_per_copy=self.row_bytes * 8)
        row_layout = cute.make_layout((self.hidden,))
        g_ptr = cute.make_ptr(BFloat16, g_base, cute.AddressSpace.gmem, assumed_align=16) + Int64(row) * Int64(self.hidden)
        cute.copy(copy_atom, cute.make_tensor(g_ptr, row_layout), cute.make_tensor(s_ptr, row_layout), mbar_ptr=mbar)

    @cute.jit
    def _tma_issue_owner_row(
        self, buf_peers: cute.Tensor, tma_smem_bf16: cute.Pointer, barriers: cute.Pointer,
        slot_byte_off: Int64, row: Int32, chunk: Int32, stage: Int32,
    ):
        mbar = barriers + Int32(2) + stage
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, self.row_bytes)
            self._tma_copy_1d(buf_peers[row // chunk] + slot_byte_off, row, tma_smem_bf16 + Int64(stage) * Int64(self.hidden), mbar)

    @cute.jit
    def _tma_issue_peers_row(
        self, buf_peers: cute.Tensor, tma_smem_bf16: cute.Pointer, barriers: cute.Pointer,
        slot_byte_off: Int64, row: Int32, stage: Int32, rank: Int32,
    ):
        mbar = barriers + stage
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, (self.world - 1) * self.row_bytes)
            for step in cutlass.range_constexpr(1, self.world):
                src_rank = rank + Int32(step)
                if src_rank >= Int32(self.world):
                    src_rank = src_rank - Int32(self.world)
                pslot = src_rank if src_rank < rank else (src_rank - Int32(1))
                s_ptr = tma_smem_bf16 + (Int64(stage) * Int64(self.world - 1) + Int64(pslot)) * Int64(self.hidden)
                self._tma_copy_1d(buf_peers[src_rank] + slot_byte_off, row, s_ptr, mbar)

    @cute.jit
    def _tma_wait_stage(self, barriers: cute.Pointer, bar_off: Int32, stage: Int32, p0: Int32, p1: Int32):
        if cutlass.const_expr(self.stages == 2):
            cur_p = p0 if stage == Int32(0) else p1
            cute.arch.mbarrier_wait(barriers + bar_off + stage, cur_p)
            if stage == Int32(0):
                p0 = p0 ^ Int32(1)
            else:
                p1 = p1 ^ Int32(1)
        else:
            cute.arch.mbarrier_wait(barriers + bar_off, p0)
            p0 = p0 ^ Int32(1)
        return p0, p1

    @cute.jit
    def _reduce_tma_stage_col(self, tma_smem_bf16: cute.Pointer, stage: Int32, col: Int32, lv, rank: Int32):
        l0, l1, l2, l3 = lv
        if cutlass.const_expr(self.world == 2):
            p0, p1, p2, p3 = ld_u4_smem(tma_smem_bf16 + Int64(stage) * Int64(self.hidden) + Int64(col) * Int64(8))
            return add_bf16x8(l0, l1, l2, l3, p0, p1, p2, p3)
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Float32(0.0)
        stage_base = Int64(stage) * Int64(self.world - 1) * Int64(self.hidden) + Int64(col) * Int64(8)
        for src in cutlass.range_constexpr(self.world):
            v0, v1, v2, v3 = l0, l1, l2, l3
            if Int32(src) != rank:
                pslot = Int32(src) if Int32(src) < rank else Int32(src - 1)
                v0, v1, v2, v3 = ld_u4_smem(tma_smem_bf16 + stage_base + Int64(pslot) * Int64(self.hidden))
            a0, a1, a2, a3, a4, a5, a6, a7 = acc_bf16x8_f32(a0, a1, a2, a3, a4, a5, a6, a7, v0, v1, v2, v3)
        return pack_f32x8_to_bf16x8(a0, a1, a2, a3, a4, a5, a6, a7)

    @cute.jit
    def _fetch_reduced_sub_col(self, r: Int32, c1: Int32, c1_off: Int64, src_ctx):
        if cutlass.const_expr(self.transport == "nvls_twoshot"):
            (self_slot_addr,) = src_ctx
            return ld_u4_cg(self_slot_addr + Int64(r) * Int64(self.row_bytes) + c1_off)
        if cutlass.const_expr(self.transport == "tma_twoshot"):
            tma_smem_bf16, stage = src_ctx
            return ld_u4_smem(tma_smem_bf16 + Int64(stage) * Int64(self.hidden) + Int64(c1) * Int64(8))
        tma_smem_bf16, stage, sub_addr, total_bytes, rank = src_ctx
        rc1_off = Int64(r) * Int64(self.row_bytes) + c1_off
        lv = load_local_sub_u4(sub_addr, rc1_off, total_bytes, self.packed_dual)
        return self._reduce_tma_stage_col(tma_smem_bf16, stage, c1, lv, rank)

    @cute.jit
    def __call__(
        self, hyper_x: cute.Tensor, local_sub: cute.Tensor, gates: cute.Tensor, gamma: cute.Tensor,
        residual_out: cute.Tensor, norm_out: cute.Tensor, scale_out: cute.Tensor,
        buf_peers: cute.Tensor, ctrl_peers: cute.Tensor, self_ctrl_addr: Int64,
        self_buf_addr: Int64, mc_base: Int64, slot_bytes: Int64, rows: Int32,
        rank: Int32, eps: Float32, grid_ctas: Int32, stream,
    ):
        self.kernel(
            hyper_x, local_sub, gates, gamma, residual_out, norm_out, scale_out,
            buf_peers, ctrl_peers, self_ctrl_addr, self_buf_addr, mc_base,
            slot_bytes, rows, rank, eps,
        ).launch(
            grid=(grid_ctas, 1, 1), block=(self.threads, 1, 1), smem=self.smem_bytes,
            min_blocks_per_mp=self.min_blocks_per_mp, use_pdl=self.enable_pdl, stream=stream,
        )

    @cute.kernel
    def kernel(
        self, hyper_x: cute.Tensor, local_sub: cute.Tensor, gates: cute.Tensor, gamma: cute.Tensor,
        residual_out: cute.Tensor, norm_out: cute.Tensor, scale_out: cute.Tensor,
        buf_peers: cute.Tensor, ctrl_peers: cute.Tensor, self_ctrl_addr: Int64,
        self_buf_addr: Int64, mc_base: Int64, slot_bytes: Int64, rows: Int32,
        rank: Int32, eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        tid = (warp, lane, tidx)

        row_bytes = Int64(self.row_bytes)
        total_bytes = Int64(rows) * row_bytes

        smem = utils.SmemAllocator()
        tma_smem_bf16 = cute.recast_ptr(smem.allocate(max(128, self.tma_overlay_bytes), 128), dtype=BFloat16)
        if cutlass.const_expr(self.transport == "tma_twoshot"):
            sh_res_ptr = cute.recast_ptr(tma_smem_bf16 + Int64(self.stages) * Int64(self.hidden), dtype=Uint32)
        else:
            sh_res_ptr = cute.recast_ptr(smem.allocate(max(16, self.sh_res_bytes), 16), dtype=Uint32)
        barriers = cute.recast_ptr(smem.allocate(32, 8), dtype=Int64)
        sh_epoch = cute.make_tensor(cute.recast_ptr(smem.allocate(8, 8), dtype=Int64), cute.make_layout((1,)))
        sh_warp, sh_inv_rms, sh_amax = self._alloc_norm_smem(smem)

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

        # Phase 0: Stage local (pre-summed if packed_dual) into self_slot with st.global.cg (L2-hot).
        ls0 = ls1 = ls2 = ls3 = Uint32(0)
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
                    rc_off = Int64(r) * row_bytes + Int64(col) * Int64(16)
                    v0, v1, v2, v3 = load_local_sub_u4(sub_addr, rc_off, total_bytes, self.packed_dual)
                    st_u4_cg(self_slot_addr + rc_off, v0, v1, v2, v3)
                    if cutlass.const_expr(self.single_col):
                        if r == bidx:
                            ls0, ls1, ls2, ls3 = v0, v1, v2, v3
                    col = col + Int32(self.threads)
                r = r + grid_ctas

        # Barrier 1: All ranks staged + advance CTRL_EPOCH once all CTAs have read it.
        mp_grid_barrier(self_ctrl, ctrl_peers, rank, epoch, tidx, grid_ctas, self.world, phase=0, advance_epoch=True)

        sh = (sh_res_ptr, sh_warp, sh_inv_rms)
        ep_tensors = (hyper_x, gates, gamma, residual_out, norm_out)
        run_ctx = (rows, rank, epoch, eps, bidx, grid_ctas, tid)

        if cutlass.const_expr(self.transport == "nvls_twoshot"):
            amax_pair = self._run_nvls_twoshot(self_ctrl, ctrl_peers, mc_base, slot_byte_off, self_slot_addr, ep_tensors, sh, run_ctx)
        elif cutlass.const_expr(self.transport == "tma_twoshot"):
            amax_pair = self._run_tma_twoshot(self_ctrl, ctrl_peers, buf_peers, tma_smem_bf16, barriers, slot_byte_off, self_slot_addr, ep_tensors, sh, run_ctx)
        else:
            amax_pair = self._run_tma_pull(buf_peers, tma_smem_bf16, barriers, slot_byte_off, (ls0, ls1, ls2, ls3), sub_addr, total_bytes, ep_tensors, sh, run_ctx)

        if cutlass.const_expr(self.enable_pdl and (not self.single_col or self.inject_only)):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.collect_amax):
            finalize_grid_fp8_scale(amax_pair, sh_amax, self_ctrl, scale_out, warp, lane, tidx, grid_ctas, self.num_warps)

    @cute.jit
    def _run_nvls_twoshot(self, self_ctrl, ctrl_peers, mc_base, slot_byte_off, self_slot_addr, ep_tensors, sh, run_ctx) -> Uint32:
        rows, rank, epoch, eps, bidx, grid_ctas, tid = run_ctx
        _, _, tidx = tid
        mc_slot_addr = mc_base + slot_byte_off

        # Phase 1: Flat 1D disjoint 1/W partition (2x unrolled multimem ld_reduce + st).
        total_u4 = Int64(rows) * Int64(self.row_u4)
        u4_begin = (total_u4 * Int64(rank)) // Int64(self.world)
        u4_end = (total_u4 * Int64(rank + Int32(1))) // Int64(self.world)
        gstride = Int64(grid_ctas) * Int64(self.threads)
        u = u4_begin + Int64(bidx) * Int64(self.threads) + Int64(tidx)
        while u + gstride < u4_end:
            m0, m1 = mc_slot_addr + u * Int64(16), mc_slot_addr + (u + gstride) * Int64(16)
            a0, a1, a2, a3 = multimem_ld_reduce_bf16x8(m0)
            b0, b1, b2, b3 = multimem_ld_reduce_bf16x8(m1)
            multimem_st_bf16x8(m0, a0, a1, a2, a3)
            multimem_st_bf16x8(m1, b0, b1, b2, b3)
            u = u + gstride * Int64(2)
        if u < u4_end:
            mu = mc_slot_addr + u * Int64(16)
            s0, s1, s2, s3 = multimem_ld_reduce_bf16x8(mu)
            multimem_st_bf16x8(mu, s0, s1, s2, s3)

        mp_grid_barrier(self_ctrl, ctrl_peers, rank, epoch, tidx, grid_ctas, self.world, phase=1, advance_epoch=False)

        # Materialize epilogue pointers ONLY after Barrier 2 (eliminates live-across-barrier spills).
        ep_addrs = self._ep_addrs(ep_tensors)

        amax_pair = Uint32(0)
        r2 = bidx
        while r2 < rows:
            if cutlass.const_expr(self.single_col):
                sub = ld_u4_cg(self_slot_addr + Int64(r2) * Int64(self.row_bytes) + Int64(tidx) * Int64(16))
                amax_pair = self._hc_epilogue_single_col(r2, rows, grid_ctas, sub, ep_addrs, sh, amax_pair, eps, tid)
            else:
                amax_pair = self._hc_epilogue_general(r2, ep_addrs, sh, eps, amax_pair, tid, (self_slot_addr,))
            r2 = r2 + grid_ctas
        return amax_pair

    @cute.jit
    def _run_tma_twoshot(
        self, self_ctrl, ctrl_peers, buf_peers, tma_smem_bf16, barriers, slot_byte_off, self_slot_addr, ep_tensors, sh, run_ctx
    ) -> Uint32:
        rows, rank, epoch, eps, bidx, grid_ctas, tid = run_ctx
        warp, _, tidx = tid
        row_bytes = Int64(self.row_bytes)
        chunk = (rows + Int32(self.world) - Int32(1)) // Int32(self.world)
        r_begin = rank * chunk
        if r_begin > rows:
            r_begin = rows
        r_end = r_begin + chunk
        if r_end > rows:
            r_end = rows

        # Phase 1: Reduce-Scatter over disjoint [r_begin, r_end) via double-buffered TMA G2S.
        cute.arch.fence_proxy("async.global")
        st1 = p1_0 = p1_1 = Int32(0)
        r1 = r_begin + bidx
        if r1 < r_end and warp == Int32(0):
            self._tma_issue_peers_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r1, Int32(0), rank)
        while r1 < r_end:
            r1_next = r1 + grid_ctas
            if cutlass.const_expr(self.stages == 2):
                if r1_next < r_end and warp == Int32(0):
                    self._tma_issue_peers_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r1_next, st1 ^ Int32(1), rank)
            p1_0, p1_1 = self._tma_wait_stage(barriers, Int32(0), st1, p1_0, p1_1)
            c1 = tidx
            while c1 < Int32(self.row_u4):
                rc1_off = Int64(r1) * row_bytes + Int64(c1) * Int64(16)
                lv = ld_u4_cg(self_slot_addr + rc1_off)
                s0, s1, s2, s3 = self._reduce_tma_stage_col(tma_smem_bf16, st1, c1, lv, rank)
                st_u4_cg(self_slot_addr + rc1_off, s0, s1, s2, s3)
                c1 = c1 + Int32(self.threads)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            if cutlass.const_expr(self.stages == 2):
                st1 = st1 ^ Int32(1)
            elif r1_next < r_end and warp == Int32(0):
                self._tma_issue_peers_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r1_next, Int32(0), rank)
            r1 = r1_next

        mp_grid_barrier(self_ctrl, ctrl_peers, rank, epoch, tidx, grid_ctas, self.world, phase=1, advance_epoch=False)

        # Phase 2: Double-buffered single-owner AllGather TMA overlapped with HC Epilogue.
        cute.arch.fence_proxy("async.global")
        ep_addrs = self._ep_addrs(ep_tensors)
        amax_pair = Uint32(0)
        st2 = p2_0 = p2_1 = Int32(0)
        r2 = bidx
        if r2 < rows and warp == Int32(0):
            self._tma_issue_owner_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r2, chunk, Int32(0))
        while r2 < rows:
            r2_next = r2 + grid_ctas
            if cutlass.const_expr(self.stages == 2):
                if r2_next < rows and warp == Int32(0):
                    self._tma_issue_owner_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r2_next, chunk, st2 ^ Int32(1))
            p2_0, p2_1 = self._tma_wait_stage(barriers, Int32(2), st2, p2_0, p2_1)
            if cutlass.const_expr(self.single_col):
                sub = ld_u4_smem(tma_smem_bf16 + Int64(st2) * Int64(self.hidden) + Int64(tidx) * Int64(8))
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                amax_pair = self._hc_epilogue_single_col(r2, rows, grid_ctas, sub, ep_addrs, sh, amax_pair, eps, tid)
            else:
                amax_pair = self._hc_epilogue_general(r2, ep_addrs, sh, eps, amax_pair, tid, (tma_smem_bf16, st2))
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
            if cutlass.const_expr(self.stages == 2):
                st2 = st2 ^ Int32(1)
            elif r2_next < rows and warp == Int32(0):
                self._tma_issue_owner_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r2_next, chunk, Int32(0))
            r2 = r2_next
        return amax_pair

    @cute.jit
    def _run_tma_pull(
        self, buf_peers, tma_smem_bf16, barriers, slot_byte_off, ls, sub_addr, total_bytes, ep_tensors, sh, run_ctx
    ) -> Uint32:
        rows, rank, _, eps, bidx, grid_ctas, tid = run_ctx
        warp, _, tidx = tid
        ep_addrs = self._ep_addrs(ep_tensors)
        cute.arch.fence_proxy("async.global")
        amax_pair = Uint32(0)
        stage = p0 = p1 = Int32(0)
        if bidx < rows and warp == Int32(0):
            self._tma_issue_peers_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, bidx, Int32(0), rank)
        r = bidx
        while r < rows:
            r_next = r + grid_ctas
            if cutlass.const_expr(self.stages == 2):
                if r_next < rows and warp == Int32(0):
                    self._tma_issue_peers_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r_next, stage ^ Int32(1), rank)
            p0, p1 = self._tma_wait_stage(barriers, Int32(0), stage, p0, p1)
            if cutlass.const_expr(self.single_col):
                rc_off = Int64(r) * Int64(self.row_bytes) + Int64(tidx) * Int64(16)
                l0 = l1 = l2 = l3 = Uint32(0)
                if r == bidx:
                    l0, l1, l2, l3 = ls[0], ls[1], ls[2], ls[3]
                else:
                    l0, l1, l2, l3 = load_local_sub_u4(sub_addr, rc_off, total_bytes, self.packed_dual)
                sub = self._reduce_tma_stage_col(tma_smem_bf16, stage, tidx, (l0, l1, l2, l3), rank)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                amax_pair = self._hc_epilogue_single_col(r, rows, grid_ctas, sub, ep_addrs, sh, amax_pair, eps, tid)
            else:
                amax_pair = self._hc_epilogue_general(
                    r, ep_addrs, sh, eps, amax_pair, tid, (tma_smem_bf16, stage, sub_addr, total_bytes, rank)
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
            if cutlass.const_expr(self.stages == 2):
                stage = stage ^ Int32(1)
            elif r_next < rows and warp == Int32(0):
                self._tma_issue_peers_row(buf_peers, tma_smem_bf16, barriers, slot_byte_off, r_next, Int32(0), rank)
            r = r_next
        return amax_pair


# ---------------------------------------------------------------------------
# Lamport Buffer Initialization Kernel & Cached TVM-FFI Compilation
# ---------------------------------------------------------------------------
class LamportInitKernel:
    @cute.jit
    def __call__(self, lamp_peers: cute.Tensor, rank: Int32, num_u4: Int64, grid_ctas: Int32, stream):
        self.kernel(lamp_peers, rank, num_u4).launch(grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream)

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


def _make_common_fake_tensors(world: int, hidden: int, hc_mult: int):
    mk = cute.runtime.make_fake_compact_tensor
    return (
        mk(BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16),
        mk(BFloat16, (cute.sym_int(), hidden), stride_order=(1, 0), assumed_align=16),
        mk(BFloat16, (cute.sym_int(), hc_mult), stride_order=(1, 0), assumed_align=8 if hc_mult == 4 else 2),
        mk(BFloat16, (hc_mult * hidden,), assumed_align=16),
        mk(BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16),
        mk(BFloat16, (cute.sym_int(), hc_mult * hidden), stride_order=(1, 0), assumed_align=16),
        mk(Float32, (1,), assumed_align=4),
        mk(Int64, (world,), assumed_align=16),
        mk(Int64, (world,), assumed_align=16),
    )


@functools.cache
def _compile_lamport_init(world: int):
    f_peers = cute.runtime.make_fake_compact_tensor(Int64, (world,), assumed_align=16)
    return cute.compile(
        LamportInitKernel(), f_peers, Int32(0), Int64(1), Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


@functools.cache
def _compile_lamport_kernel(
    world: int, hidden: int, hc_mult: int, branch_parallel: bool, input_mode: str,
    inject_only: bool, collect_amax: bool, enable_pdl: bool, ids_is_i64: bool = False,
):
    k = TpArHcLamportKernel(
        world, hidden, hc_mult, branch_parallel=branch_parallel, input_mode=input_mode,
        inject_only=inject_only, collect_amax=collect_amax, enable_pdl=enable_pdl, ids_is_i64=ids_is_i64,
    )
    mk = cute.runtime.make_fake_compact_tensor
    id_ty = Int64 if ids_is_i64 else Int32
    f_down = mk(BFloat16, (cute.sym_int(), hidden), stride_order=(1, 0), assumed_align=16)
    f_ids = mk(id_ty, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=8 if ids_is_i64 else 4)
    f_wts = mk(Float32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4)
    compiled = cute.compile(
        k, *_make_common_fake_tensors(world, hidden, hc_mult), f_down, f_ids, f_wts,
        Int64(0), Int64(0), Int64(0), Int32(1), Int32(0), Int64(hidden * 2), Float32(1e-6),
        Int32(1), Int32(0), Int32(1), Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
    return compiled, k.min_blocks_per_mp, k.branch_parallel


@functools.cache
def _compile_epoch2slot_kernel(
    world: int, hidden: int, hc_mult: int, transport: str,
    packed_dual: bool, inject_only: bool, collect_amax: bool, enable_pdl: bool,
):
    k = TpArHcEpoch2SlotKernel(
        world, hidden, hc_mult, transport=transport, packed_dual=packed_dual,
        inject_only=inject_only, collect_amax=collect_amax, enable_pdl=enable_pdl,
    )
    compiled = cute.compile(
        k, *_make_common_fake_tensors(world, hidden, hc_mult),
        Int64(0), Int64(0), Int64(0), Int64(hidden * 2), Int32(1), Int32(0), Float32(1e-6), Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
    return compiled, k.min_blocks_per_mp


# ---------------------------------------------------------------------------
# Unified Multi-TP Workspace (symm_mem preferred + cuda_ipc fallback)
# ---------------------------------------------------------------------------
def _default_max_rows(device: torch.device, hidden_size: int) -> int:
    total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    # 140 GiB H200/L20X: 12288 rows (~120 MiB); 95 GiB H20: 4096 rows (~40 MiB).
    target_bytes = (120 if total_mem >= 110 * (1024 ** 3) else 40) * 1024 * 1024
    return max(128, (target_bytes // (2 * hidden_size * 2) // 128) * 128)


def _default_lamport_rows(world_size: int) -> int:
    # Keep total 3-slot Lamport buffer <= ~24 MiB/rank on all TP sizes.
    return 512 if world_size <= 4 else 256


class CuteWorkspaceInitError(RuntimeError):
    """All ranks agreed that CuTe AR+HC initialization failed; fallback is safe."""


# Retain exported IPC allocations until process exit when a peer could not confirm
# closing its imported mapping, preventing use-after-free in a peer process.
_PROCESS_LIFETIME_CUTE_IPC: list = []


class TpArHcCuteWorkspace:
    """Unified Multi-TP (TP=2..8) Fused AllReduce + Hyper-Connection Workspace.

    API-compatible replacement for Qwen4Tp2ArHcWorkspace:
      - try_inject_grouped_norm / try_inject_only (Qwen4ExpModel / GatedResidual)
      - can_stage_single / can_stage_packed / can_stage_ep_gather(_rows) / supports_hyper
      - inject_norm / inject_only / inject_norm_ep_gather / inject_only_ep_gather
    """

    backend_name = "cute"

    def __init__(
        self, group, device: torch.device, *,
        hidden_size: int = 2560, hc_mult: int = 4,
        max_rows: Optional[int] = None, max_lamport_rows: Optional[int] = None,
        prefer_multicast: bool = True, enable_pdl: Optional[bool] = None,
    ) -> None:
        from rtp_llm.models_py.distributed.collective_utils import exchange_group_state
        from rtp_llm.models_py.utils.device_capability import sm90_pdl_enabled

        self.group = group
        self.device = torch.device(device)
        self.rank = int(dist.get_rank(group))
        self.world_size = int(dist.get_world_size(group))
        assert 2 <= self.world_size <= MAX_WORLD, f"world_size={self.world_size} must be in 2..{MAX_WORLD}"
        assert hidden_size > 0 and hidden_size % 8 == 0
        assert 1 <= hc_mult <= 16

        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_hidden_size = self.hidden_size * self.hc_mult
        self.row_bytes = self.hidden_size * 2
        self.closed = False
        self._hopper_communicator = None
        self._symm_buf = self._symm_ctrl = None
        self._symm_handles = []
        self._ipc_bufs = self._ipc_ctrls = self._ipc_lamps = None
        self._allocated_ipc: list = []
        self._opened_ipc: list = []
        self._cuda_ipc = None
        self.buf_peers = self.ctrl_peers = self.lamp_peers = None
        self.multicast_ptr = self._self_ctrl_int = self._self_buf_int = self._self_lamp_int = self._peer0_lamp_int = 0

        # Phase 0 (local-only): query device properties, check free GPU memory,
        # and verify Lamport-init JIT readiness BEFORE any collective allocation.
        pre_error: Optional[str] = None
        local_max_rows = 0
        req_lamp_cfg = _default_lamport_rows(self.world_size) if max_lamport_rows is None else int(max_lamport_rows)
        try:
            with torch.cuda.device(self.device):
                self.sm_count = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
                self.enable_pdl = sm90_pdl_enabled(self.device) if enable_pdl is None else bool(enable_pdl)
                local_max_rows = (
                    _default_max_rows(self.device, self.hidden_size)
                    if max_rows is None
                    else max(1, int(max_rows))
                )
                est_lamp_rows = max(0, min(local_max_rows, req_lamp_cfg))
                est_lamp_bytes = LAMPORT_SLOTS * (self.world_size - 1) * est_lamp_rows * self.row_bytes
                required_bytes = (
                    2 * local_max_rows * self.row_bytes
                    + CTRL_WORDS * 8
                    + est_lamp_bytes
                    + 8 * 1024 * 1024
                )
                available_bytes, _ = torch.cuda.mem_get_info(self.device)
                if available_bytes < required_bytes:
                    pre_error = (
                        f"insufficient free GPU memory for TpArHcCuteWorkspace "
                        f"(need {required_bytes}, free {available_bytes})"
                    )
                elif est_lamp_rows > 0:
                    _compile_lamport_init(self.world_size)
        except Exception as exc:
            pre_error = str(exc)

        row_peers = exchange_group_state(group, [pre_error, local_max_rows], "tp_ar_hc_rows")
        if any(peer[0] is not None for peer in row_peers):
            self.closed = True
            raise CuteWorkspaceInitError(
                f"TpArHcCuteWorkspace pre-check failed on a TP rank: {[p[0] for p in row_peers]}"
            )

        self.max_rows = min(int(peer[1]) for peer in row_peers)
        self.max_packed_rows = self.max_rows
        self.slot_bytes = self.max_rows * self.row_bytes
        self.buffer_bytes = 2 * self.slot_bytes

        self.max_lamport_rows = max(0, min(self.max_rows, req_lamp_cfg))
        self.lamport_plane_bytes = self.max_lamport_rows * self.row_bytes
        self.lamport_buffer_bytes = LAMPORT_SLOTS * (self.world_size - 1) * self.lamport_plane_bytes

        # Empirically tuned Lamport -> Epoch2Slot thresholds on SM90 H20.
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

        # Phase 1 & 2: phased symmetric-memory / raw CUDA IPC setup with bounded
        # CPU-store voting at every boundary (no unbounded NCCL all_reduce/barrier).
        with torch.cuda.device(self.device):
            self._init_buffers(prefer_multicast=prefer_multicast)

    def _init_buffers(self, *, prefer_multicast: bool) -> None:
        from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

        use_symm = bool(prefer_multicast and self._try_init_symm_mem())

        needed: list[tuple[str, int]] = []
        if not use_symm:
            needed.append(("ctrl", CTRL_WORDS * 8))
            needed.append(("buf", self.buffer_bytes))
            self.multicast_ptr = 0
        if self.max_lamport_rows > 0:
            needed.append(("lamp", self.lamport_buffer_bytes))

        # Phase 1 (local-only): allocate dummy tensors and raw IPC buffers, zero
        # ctrl, initialize local Lamport buffer, and export IPC handles BEFORE
        # any peer sees them.
        alloc_error: Optional[str] = None
        local_ptrs: dict[str, ctypes.c_void_p] = {}
        handles_hex: dict[str, str] = {}
        try:
            from flashinfer.comm import cuda_ipc

            self._cuda_ipc = cuda_ipc
            self._dummy_gamma = torch.empty((self.hc_hidden_size,), device=self.device, dtype=torch.bfloat16)
            self._dummy_scale = torch.empty((1,), device=self.device, dtype=torch.float32)
            self._dummy_down = torch.empty((1, self.hidden_size), device=self.device, dtype=torch.bfloat16)
            self._dummy_ids_i32 = torch.empty((1, 1), device=self.device, dtype=torch.int32)
            self._dummy_ids_i64 = torch.empty((1, 1), device=self.device, dtype=torch.int64)
            self._dummy_wts = torch.empty((1, 1), device=self.device, dtype=torch.float32)

            for name, nbytes in needed:
                ptr = cuda_ipc.cudart.cudaMalloc(nbytes)
                self._allocated_ipc.append(ptr)
                local_ptrs[name] = ptr
            if "ctrl" in local_ptrs:
                cuda_ipc.cudart.cudaMemset(local_ptrs["ctrl"], 0, CTRL_WORDS * 8)
            if "lamp" in local_ptrs:
                tmp_lamp = torch.zeros((self.world_size,), dtype=torch.int64, device=self.device)
                tmp_lamp[self.rank] = int(local_ptrs["lamp"].value)
                num_u4 = self.lamport_buffer_bytes // 16
                grid = min(256, max(1, (num_u4 + 255) // 256))
                with tvm_ffi.use_torch_stream():
                    _compile_lamport_init(self.world_size)(tmp_lamp, Int32(self.rank), Int64(num_u4), Int32(grid))
            for name, ptr in local_ptrs.items():
                handles_hex[name] = bytes(cuda_ipc.cudart.cudaIpcGetMemHandle(ptr)).hex()
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            alloc_error = str(exc)
            self._release_local()

        alloc_peers = exchange_group_state(
            self.group, [alloc_error, handles_hex], "tp_ar_hc_ipc_alloc"
        )
        if any(peer[0] is not None for peer in alloc_peers):
            self.closed = True
            self._release_local()
            raise CuteWorkspaceInitError(
                f"TpArHcCuteWorkspace IPC allocation failed on a TP rank: {[p[0] for p in alloc_peers]}"
            )

        # Phase 2: import peer IPC handles and construct peer pointer tables.
        # Every rank participates in the open vote so failures tear down safely.
        open_error: Optional[str] = None
        try:
            cuda_ipc = self._cuda_ipc
            shared_by_name: dict[str, list[int]] = {}
            for name, _ in needed:
                ptrs: list[int] = []
                for rank in range(self.world_size):
                    if rank == self.rank:
                        ptrs.append(int(local_ptrs[name].value))
                    else:
                        raw_handle = bytes.fromhex(alloc_peers[rank][1][name])
                        handle = cuda_ipc.cudaIpcMemHandle_t.from_buffer_copy(raw_handle)
                        opened = cuda_ipc.cudart.cudaIpcOpenMemHandle(handle)
                        self._opened_ipc.append(opened)
                        ptrs.append(int(opened.value))
                shared_by_name[name] = ptrs
            if "ctrl" in shared_by_name:
                self._ipc_ctrls = shared_by_name["ctrl"]
                self._ipc_bufs = shared_by_name["buf"]
                self.ctrl_peers = torch.tensor(self._ipc_ctrls, dtype=torch.int64, device=self.device)
                self.buf_peers = torch.tensor(self._ipc_bufs, dtype=torch.int64, device=self.device)
                self._self_ctrl_int = int(self._ipc_ctrls[self.rank])
                self._self_buf_int = int(self._ipc_bufs[self.rank])
            if "lamp" in shared_by_name:
                self._ipc_lamps = shared_by_name["lamp"]
                self.lamp_peers = torch.tensor(self._ipc_lamps, dtype=torch.int64, device=self.device)
                self._self_lamp_int = int(self._ipc_lamps[self.rank])
                self._peer0_lamp_int = int(self._ipc_lamps[1 - self.rank]) if self.world_size == 2 else 0
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            open_error = str(exc)

        open_peers = exchange_group_state(self.group, open_error, "tp_ar_hc_ipc_open")
        if any(err is not None for err in open_peers):
            self.closed = True
            self._release_shared()
            raise CuteWorkspaceInitError(
                f"TpArHcCuteWorkspace IPC open failed on a TP rank: {open_peers}"
            )

    def _try_init_symm_mem(self) -> bool:
        from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

        symm_mem = None
        short_socket_dir_fn = None
        buf = ctrl = None
        local_ok = True
        try:
            import torch.distributed._symmetric_memory as _symm_mem

            from rtp_llm.models_py.distributed.symm_mem import _symm_mem_short_socket_dir

            symm_mem = _symm_mem
            short_socket_dir_fn = _symm_mem_short_socket_dir
            buf = symm_mem.empty((self.buffer_bytes // 2,), dtype=torch.bfloat16, device=self.device)
            ctrl = symm_mem.empty((CTRL_WORDS,), dtype=torch.int64, device=self.device)
            ctrl.zero_()
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            logging.info("TpArHcCuteWorkspace symm_mem alloc failed (%s); using cuda_ipc", exc)
            local_ok = False
        if not all(exchange_group_state(self.group, local_ok, "tp_ar_hc_symm_alloc")):
            return False

        sock_dir = short_socket_dir_fn()
        sock_vars = ("TMPDIR", "TEMP", "TEMPDIR")
        saved = {v: os.environ.get(v) for v in sock_vars}
        h_buf = h_ctrl = None
        try:
            if sock_dir is not None:
                for v in sock_vars:
                    os.environ[v] = sock_dir
            try:
                h_buf = symm_mem.rendezvous(buf, group=self.group)
            except Exception as exc:
                logging.info("TpArHcCuteWorkspace symm_mem buf rendezvous failed (%s)", exc)
            buf_ok = (
                h_buf is not None
                and len(h_buf.buffer_ptrs) == self.world_size
                and all(int(p) != 0 for p in h_buf.buffer_ptrs)
            )
            if not all(exchange_group_state(self.group, buf_ok, "tp_ar_hc_symm_rdv_buf")):
                return False
            try:
                h_ctrl = symm_mem.rendezvous(ctrl, group=self.group)
            except Exception as exc:
                logging.info("TpArHcCuteWorkspace symm_mem ctrl rendezvous failed (%s)", exc)
            ctrl_ok = (
                h_ctrl is not None
                and len(h_ctrl.buffer_ptrs) == self.world_size
                and all(int(p) != 0 for p in h_ctrl.buffer_ptrs)
            )
            if not all(exchange_group_state(self.group, ctrl_ok, "tp_ar_hc_symm_rdv_ctrl")):
                return False
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old

        mc_ok = all(
            exchange_group_state(self.group, int(h_buf.multicast_ptr) != 0, "tp_ar_hc_symm_mc")
        )
        ptrs_ok = True
        try:
            buf_peers = torch.tensor([int(p) for p in h_buf.buffer_ptrs], dtype=torch.int64, device=self.device)
            ctrl_peers = torch.tensor([int(p) for p in h_ctrl.buffer_ptrs], dtype=torch.int64, device=self.device)
        except Exception as exc:
            logging.info("TpArHcCuteWorkspace symm_mem ptr table alloc failed (%s)", exc)
            buf_peers = ctrl_peers = None
            ptrs_ok = False
        if not all(exchange_group_state(self.group, ptrs_ok, "tp_ar_hc_symm_ptrs")):
            return False

        self._symm_buf, self._symm_ctrl, self._symm_handles = buf, ctrl, [h_buf, h_ctrl]
        self.buf_peers = buf_peers
        self.ctrl_peers = ctrl_peers
        self._self_buf_int = int(h_buf.buffer_ptrs[self.rank])
        self._self_ctrl_int = int(h_ctrl.buffer_ptrs[self.rank])
        self.multicast_ptr = int(h_buf.multicast_ptr) if mc_ok else 0
        return True

    def _close_local(self) -> bool:
        try:
            torch.cuda.synchronize(self.device)
        except Exception:
            pass
        closed = True
        cuda_ipc = self._cuda_ipc
        if self._opened_ipc:
            pending = []
            for pointer in self._opened_ipc:
                try:
                    if cuda_ipc is not None:
                        cuda_ipc.cudart.cudaIpcCloseMemHandle(pointer)
                except Exception:
                    closed = False
                    pending.append(pointer)
                    logging.exception("Failed to close TpArHcCuteWorkspace IPC mapping")
            self._opened_ipc = pending
        self._ipc_lamps = self._ipc_bufs = self._ipc_ctrls = None
        self._symm_handles = []
        self._symm_buf = self._symm_ctrl = None
        self.buf_peers = self.ctrl_peers = self.lamp_peers = None
        return closed

    def _free_local(self) -> None:
        cuda_ipc = self._cuda_ipc
        if not self._allocated_ipc or cuda_ipc is None:
            self._allocated_ipc = []
            return
        pending = []
        for pointer in self._allocated_ipc:
            try:
                cuda_ipc.cudart.cudaFree(pointer)
            except Exception:
                pending.append(pointer)
                logging.exception("Failed to free TpArHcCuteWorkspace IPC allocation")
        self._allocated_ipc = pending

    def _release_local(self) -> None:
        # Before handles are exchanged, no peer can have imported this memory.
        if self._close_local():
            self._free_local()

    def _release_shared(self) -> None:
        from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

        # CUDA requires every importer to close before the exporter frees.
        closed = self._close_local()
        try:
            peers_closed = exchange_group_state(self.group, closed, "tp_ar_hc_ipc_close")
        except Exception:
            peers_closed = [False]
        if all(peers_closed):
            self._free_local()
        else:
            # Retain exported IPC allocations until process exit rather than freeing
            # a segment another rank may still have mapped.
            if self._allocated_ipc:
                _PROCESS_LIFETIME_CUTE_IPC.extend(self._allocated_ipc)
                self._allocated_ipc = []
            logging.error(
                "Retaining TpArHcCuteWorkspace IPC allocations: a TP rank could not close mappings"
            )

    def _cleanup_partial_init(self) -> None:
        """Non-collective local teardown safe when a subset of ranks fails without group close."""
        self.closed = True
        self._close_local()
        if self._allocated_ipc:
            _PROCESS_LIFETIME_CUTE_IPC.extend(self._allocated_ipc)
            self._allocated_ipc = []

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if dist.is_initialized():
            self._release_shared()
        else:
            self._cleanup_partial_init()

    def precompile_serving_kernels(self) -> None:
        """Precompile all runtime serving variants ahead of CUDA Graph capture & first prefill."""
        single_col = _threads_for_hidden(self.hidden_size) == (self.hidden_size // 8)
        if self.lamp_peers is not None and self.max_lamport_rows > 0:
            for use_branch in ((True, False) if single_col else (False,)):
                for input_mode in ("single", "packed_dual", "ep_gather"):
                    for collect_amax in (True, False):
                        _compile_lamport_kernel(
                            self.world_size, self.hidden_size, self.hc_mult,
                            use_branch, input_mode, False, collect_amax, self.enable_pdl, False,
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
                        self.world_size, self.hidden_size, self.hc_mult,
                        transport, packed_dual, False, collect_amax, self.enable_pdl,
                    )

    def _precompile_probe_kernels(self, epoch_mode: str) -> None:
        single_col = _threads_for_hidden(self.hidden_size) == (self.hidden_size // 8)
        if self.lamp_peers is not None and self.max_lamport_rows >= 1:
            max_branch_rows = (self.sm_count * 4) // self.hc_mult
            _compile_lamport_kernel(
                self.world_size, self.hidden_size, self.hc_mult,
                single_col and (1 <= max_branch_rows),
                "single", True, False, self.enable_pdl, False,
            )
        _compile_epoch2slot_kernel(
            self.world_size, self.hidden_size, self.hc_mult,
            epoch_mode, False, True, False, self.enable_pdl,
        )

    def probe(self) -> None:
        """Verify live P2P/IPC/NVLS execution and precompile serving kernels at startup."""
        from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

        epoch_mode = (
            "tma_pull"
            if self.world_size == 2
            else ("nvls_twoshot" if self.multicast_ptr != 0 else "tma_twoshot")
        )
        # Phase 3 (local-only): allocate probe inputs and JIT-compile both probe
        # and serving kernels BEFORE any rank launches a cross-GPU kernel.
        prep_error: Optional[str] = None
        probe_x = probe_s = probe_g = None
        try:
            with torch.cuda.device(self.device):
                probe_x = torch.zeros((1, self.hc_hidden_size), device=self.device, dtype=torch.bfloat16)
                probe_s = torch.zeros((1, self.hidden_size), device=self.device, dtype=torch.bfloat16)
                probe_g = torch.zeros((1, self.hc_mult), device=self.device, dtype=torch.bfloat16)
                self._precompile_probe_kernels(epoch_mode)
                self.precompile_serving_kernels()
        except Exception as exc:
            prep_error = str(exc)

        prep_peers = exchange_group_state(self.group, prep_error, "tp_ar_hc_probe_prep")
        if any(err is not None for err in prep_peers):
            self.closed = True
            self._release_shared()
            raise CuteWorkspaceInitError(
                f"TpArHcCuteWorkspace probe precompile failed on a TP rank: {prep_peers}"
            )

        # Phase 4: live cross-GPU probe + bounded completion vote (no dist.barrier).
        run_error: Optional[str] = None
        try:
            with torch.cuda.device(self.device):
                if self.lamp_peers is not None and self.max_lamport_rows >= 1:
                    self.inject_only(probe_x, probe_s, probe_g, force_mode="lamport")
                self.inject_only(probe_x, probe_s, probe_g, force_mode=epoch_mode)
                torch.cuda.synchronize(self.device)
        except Exception as exc:
            run_error = str(exc)

        run_peers = exchange_group_state(self.group, run_error, "tp_ar_hc_probe_run")
        if any(err is not None for err in run_peers):
            self.closed = True
            self._release_shared()
            raise CuteWorkspaceInitError(
                f"TpArHcCuteWorkspace live probe failed on a TP rank: {run_peers}"
            )

    def _is_bf16(self, t, *, align: int = 16) -> bool:
        return (
            not self.closed
            and torch.is_tensor(t)
            and t.is_cuda
            and t.device == self.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and not t.requires_grad
            and (align <= 1 or t.data_ptr() % align == 0)
        )

    def supports_hyper(self, hyper_x: torch.Tensor) -> bool:
        return (
            self._is_bf16(hyper_x, align=1)
            and hyper_x.ndim >= 2
            and hyper_x.shape[-1] == self.hc_hidden_size
            and 1 <= hyper_x.numel() // self.hc_hidden_size <= self.max_rows
        )

    def can_stage_single(self, tensor: torch.Tensor) -> bool:
        return (
            self._is_bf16(tensor)
            and tensor.ndim == 2
            and 1 <= tensor.shape[0] <= self.max_rows
            and tensor.shape[1] == self.hidden_size
        )

    def can_stage_packed(self, packed: torch.Tensor) -> bool:
        return (
            self._is_bf16(packed)
            and packed.ndim == 2
            and packed.shape[0] % 2 == 0
            and 1 <= packed.shape[0] // 2 <= self.max_packed_rows
            and packed.shape[1] == self.hidden_size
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
        if not (self._is_bf16(shared) and shared.ndim == 2 and shared.shape[1] == self.hidden_size):
            return False
        rows = int(shared.shape[0])
        if not self.can_stage_ep_gather_rows(rows, shared.device):
            return False
        down, ids, wts = ep_gather.down_out, ep_gather.topk_ids, ep_gather.topk_weights
        if not (torch.is_tensor(ids) and ids.ndim == 2):
            return False
        top_k = int(ids.shape[1])
        return (
            1 <= top_k <= MAX_TOPK
            and self._is_bf16(down)
            and down.shape == (rows * top_k, self.hidden_size)
            and ids.is_cuda and ids.device == self.device and ids.dtype in (torch.int32, torch.int64)
            and ids.shape == (rows, top_k) and ids.is_contiguous()
            and torch.is_tensor(wts) and wts.is_cuda and wts.device == self.device
            and wts.dtype == torch.float32 and wts.shape == (rows, top_k) and wts.is_contiguous()
        )

    def _try_dispatch_deferred(
        self, hyper_x: torch.Tensor, deferred, gates: torch.Tensor, *,
        gamma: Optional[torch.Tensor] = None, eps: float = 0.0, collect_scale: bool = False,
    ):
        from rtp_llm.models_py.utils.device_capability import cached_device_capability

        gate_align = 8 if self.hc_mult == 4 else 2
        if not (
            not self.closed
            and cached_device_capability(self.device) == (9, 0)
            and self.supports_hyper(hyper_x)
            and hyper_x.data_ptr() % 16 == 0
            and self._is_bf16(gates, align=gate_align)
            and gates.shape == (*hyper_x.shape[:-1], self.hc_mult)
        ):
            return None
        if gamma is not None and not (
            self._is_bf16(gamma)
            and gamma.shape == (self.hc_hidden_size,)
            and type(eps) in (float, int)
            and math.isfinite(eps)
            and eps >= 0
        ):
            return None

        rows = hyper_x.numel() // self.hc_hidden_size
        if deferred.ep_gather is not None:
            if not (self.can_stage_ep_gather(deferred.ep_gather, deferred.local_tensor) and deferred.local_tensor.shape[0] == rows):
                return None
            eg = deferred.ep_gather
            return self._exec_inject(
                hyper_x, deferred.local_tensor, gates, gamma=gamma, eps=float(eps),
                collect_amax=bool(collect_scale), input_mode="ep_gather",
                down_out=eg.down_out, topk_ids=eg.topk_ids, topk_weights=eg.topk_weights,
                global_start=int(eg.global_start), num_local=int(eg.num_local),
            )

        expected_sub_rows = 2 * rows if deferred.packed_dual else rows
        local_t = deferred.local_tensor
        if not (self._is_bf16(local_t) and 1 <= rows <= self.max_rows and local_t.shape == (expected_sub_rows, self.hidden_size)):
            return None
        return self._exec_inject(
            hyper_x, local_t, gates, gamma=gamma, eps=float(eps), collect_amax=bool(collect_scale),
            input_mode="packed_dual" if deferred.packed_dual else "single",
        )

    def try_inject_grouped_norm(
        self, hyper_x: torch.Tensor, deferred, gates: torch.Tensor,
        gamma: torch.Tensor, eps: float, *, collect_scale: bool = True,
    ):
        return self._try_dispatch_deferred(hyper_x, deferred, gates, gamma=gamma, eps=eps, collect_scale=collect_scale)

    def try_inject_only(self, hyper_x: torch.Tensor, deferred, gates: torch.Tensor):
        return self._try_dispatch_deferred(hyper_x, deferred, gates)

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
            return "lamport" if (self.lamp_peers is not None and rows <= self.lamport_tma_max_rows) else "tma_pull"
        has_nvls = self.multicast_ptr != 0
        if self.lamp_peers is not None:
            limit = self.lamport_nvls_max_rows if has_nvls else self.lamport_tma_max_rows
            if rows <= limit:
                return "lamport"
        return "nvls_twoshot" if (has_nvls and rows <= 1024) else "tma_twoshot"

    def _exec_inject(
        self, hyper_x: torch.Tensor, local_sub: torch.Tensor, gates: torch.Tensor, *,
        gamma: Optional[torch.Tensor] = None, eps: float = 0.0,
        collect_amax: bool = False, input_mode: str = "single", force_mode: Optional[str] = None,
        down_out: Optional[torch.Tensor] = None, topk_ids: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None, global_start: int = 0, num_local: int = 0,
    ):
        inject_only = gamma is None
        rows = hyper_x.numel() // self.hc_hidden_size
        orig_shape = hyper_x.shape
        x_2d = hyper_x.view(rows, self.hc_hidden_size)
        sub_2d = local_sub.view(-1, self.hidden_size)
        g_2d = gates.view(rows, self.hc_mult)
        res = torch.empty_like(x_2d)
        normed = res if inject_only else torch.empty_like(x_2d)
        scale = torch.empty((1,), device=self.device, dtype=torch.float32) if (collect_amax and not inject_only) else self._dummy_scale
        gamma_t = self._dummy_gamma if inject_only else gamma

        mode = "lamport" if input_mode == "ep_gather" else self._select_transport(rows, force_mode=force_mode)
        if mode == "lamport":
            self._run_lamport(
                x_2d, sub_2d, g_2d, gamma_t, res, normed, scale, rows, eps,
                input_mode=input_mode, inject_only=inject_only, collect_amax=(collect_amax and not inject_only),
                down_out=down_out.view(-1, self.hidden_size) if down_out is not None else None,
                topk_ids=topk_ids.view(rows, -1) if topk_ids is not None else None,
                topk_weights=topk_weights.view(rows, -1) if topk_weights is not None else None,
                global_start=global_start, num_local=num_local,
            )
        else:
            self._run_epoch2slot(
                x_2d, sub_2d, g_2d, gamma_t, res, normed, scale, rows, eps,
                transport=mode, packed_dual=(input_mode == "packed_dual"),
                inject_only=inject_only, collect_amax=(collect_amax and not inject_only),
            )
        if inject_only:
            return res.view(orig_shape)
        return res.view(orig_shape), normed.view(orig_shape), (scale if collect_amax else None)

    def inject_norm(
        self, hyper_x: torch.Tensor, local_sub: torch.Tensor, gates: torch.Tensor,
        gamma: torch.Tensor, eps: float, *, packed_dual: bool = False,
        collect_amax: bool = True, force_mode: Optional[str] = None,
    ):
        return self._exec_inject(
            hyper_x, local_sub, gates, gamma=gamma, eps=eps, collect_amax=collect_amax,
            input_mode="packed_dual" if packed_dual else "single", force_mode=force_mode,
        )

    def inject_only(
        self, hyper_x: torch.Tensor, local_sub: torch.Tensor, gates: torch.Tensor, *,
        packed_dual: bool = False, force_mode: Optional[str] = None,
    ) -> torch.Tensor:
        return self._exec_inject(
            hyper_x, local_sub, gates, input_mode="packed_dual" if packed_dual else "single", force_mode=force_mode,
        )

    def inject_norm_ep_gather(
        self, hyper_x: torch.Tensor, down_out: torch.Tensor, shared_out: torch.Tensor,
        topk_ids: torch.Tensor, topk_weights: torch.Tensor, gates: torch.Tensor,
        gamma: torch.Tensor, global_start: int, num_local: int, eps: float, *, collect_amax: bool = True,
    ):
        return self._exec_inject(
            hyper_x, shared_out, gates, gamma=gamma, eps=eps, collect_amax=collect_amax, input_mode="ep_gather",
            down_out=down_out, topk_ids=topk_ids, topk_weights=topk_weights,
            global_start=global_start, num_local=num_local,
        )

    def inject_only_ep_gather(
        self, hyper_x: torch.Tensor, down_out: torch.Tensor, shared_out: torch.Tensor,
        topk_ids: torch.Tensor, topk_weights: torch.Tensor, gates: torch.Tensor,
        global_start: int, num_local: int,
    ) -> torch.Tensor:
        return self._exec_inject(
            hyper_x, shared_out, gates, input_mode="ep_gather",
            down_out=down_out, topk_ids=topk_ids, topk_weights=topk_weights,
            global_start=global_start, num_local=num_local,
        )

    def _run_lamport(
        self, x_2d, local_sub, g_2d, gamma, res, normed, scale, rows: int, eps: float, *,
        input_mode: str, inject_only: bool, collect_amax: bool,
        down_out=None, topk_ids=None, topk_weights=None, global_start: int = 0, num_local: int = 0,
    ) -> None:
        ids_is_i64 = topk_ids is not None and topk_ids.dtype == torch.int64
        single_col = _threads_for_hidden(self.hidden_size) == (self.hidden_size // 8)
        max_branch_rows = (
            min((self.sm_count * 7) // 8, (self.sm_count * 4) // self.hc_mult)
            if input_mode == "ep_gather"
            else (self.sm_count * 4) // self.hc_mult
        )
        fn, min_blocks, is_branch = _compile_lamport_kernel(
            self.world_size, self.hidden_size, self.hc_mult, single_col and (rows <= max_branch_rows),
            input_mode, inject_only, collect_amax, self.enable_pdl, ids_is_i64,
        )
        grid_ctas = (rows * self.hc_mult) if is_branch else max(1, min(rows, self.sm_count * min_blocks))
        d_down = down_out if down_out is not None else self._dummy_down
        d_ids = topk_ids if topk_ids is not None else (self._dummy_ids_i64 if ids_is_i64 else self._dummy_ids_i32)
        d_wts = topk_weights if topk_weights is not None else self._dummy_wts
        top_k = int(topk_ids.shape[1]) if topk_ids is not None else 1

        with tvm_ffi.use_torch_stream():
            fn(
                x_2d, local_sub, g_2d, gamma, res, normed, scale,
                self.lamp_peers, self.ctrl_peers, d_down, d_ids, d_wts,
                Int64(self._self_ctrl_int), Int64(self._self_lamp_int), Int64(self._peer0_lamp_int),
                Int32(rows), Int32(self.rank), Int64(self.lamport_plane_bytes), Float32(eps),
                Int32(top_k), Int32(global_start), Int32(num_local), Int32(grid_ctas),
            )

    def _run_epoch2slot(
        self, x_2d, local_sub, g_2d, gamma, res, normed, scale, rows: int, eps: float, *,
        transport: str, packed_dual: bool, inject_only: bool, collect_amax: bool,
    ) -> None:
        fn, min_blocks = _compile_epoch2slot_kernel(
            self.world_size, self.hidden_size, self.hc_mult, transport,
            packed_dual, inject_only, collect_amax, self.enable_pdl,
        )
        grid_ctas = max(1, min(rows, self.sm_count * min_blocks))
        with tvm_ffi.use_torch_stream():
            fn(
                x_2d, local_sub, g_2d, gamma, res, normed, scale,
                self.buf_peers, self.ctrl_peers,
                Int64(self._self_ctrl_int), Int64(self._self_buf_int), Int64(self.multicast_ptr),
                Int64(self.slot_bytes), Int32(rows), Int32(self.rank), Float32(eps), Int32(grid_ctas),
            )
