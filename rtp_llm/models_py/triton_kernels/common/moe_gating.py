"""MoE gating fusion kernels.

Provides fused elementwise operations for MoE shared-expert gating patterns,
avoiding intermediate tensor allocations and redundant memory round-trips.
"""

import torch
import triton
import triton.language as tl

_MIN_TOTAL_PROGRAMS = 512
_MIN_BLOCK_H = 128
_MAX_BLOCK_H = 4096


@triton.jit
def _SigmoidGateScaleAdd_kernel(
    gate_ptr, shared_ptr, output_ptr, T, H, stride_gate_t, stride_shared_t, stride_out_t, stride_shared_h, stride_out_h,
    BLOCK_H: tl.constexpr, EVEN_H: tl.constexpr, CONTIG_H: tl.constexpr, STRIDE_SHARED_ALIGN16: tl.constexpr, STRIDE_OUT_ALIGN16: tl.constexpr,
):
    tid, hid = tl.program_id(axis=0).to(tl.int64), tl.program_id(axis=1)
    if CONTIG_H:
        if STRIDE_SHARED_ALIGN16:
            tl.assume(stride_shared_t % 16 == 0)
        if STRIDE_OUT_ALIGN16:
            tl.assume(stride_out_t % 16 == 0)
    gate_val = tl.sigmoid(tl.load(gate_ptr + tid * stride_gate_t).to(tl.float32))
    h_offsets = hid * BLOCK_H + tl.arange(0, BLOCK_H)
    if CONTIG_H:
        h_offsets = tl.max_contiguous(tl.multiple_of(h_offsets, BLOCK_H), BLOCK_H)
        s_ptrs, o_ptrs = shared_ptr + tid * stride_shared_t + h_offsets, output_ptr + tid * stride_out_t + h_offsets
    else:
        s_ptrs = shared_ptr + tid * stride_shared_t + h_offsets.to(tl.int64) * stride_shared_h
        o_ptrs = output_ptr + tid * stride_out_t + h_offsets.to(tl.int64) * stride_out_h
    mask = None if EVEN_H else (h_offsets < H)
    s_vec = tl.load(s_ptrs, eviction_policy="evict_first") if EVEN_H else tl.load(s_ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
    e_vec = tl.load(o_ptrs) if EVEN_H else tl.load(o_ptrs, mask=mask, other=0.0)
    out = (gate_val * s_vec.to(tl.float32) + e_vec.to(tl.float32)).to(s_vec.dtype)
    if EVEN_H:
        tl.store(o_ptrs, out)
    else:
        tl.store(o_ptrs, out, mask=mask)


@triton.jit
def _SigmoidGateScaleAdd_2d_kernel(
    gate_ptr, shared_ptr, output_ptr, T, H, stride_gate_t, stride_shared_t, stride_out_t, stride_shared_h, stride_out_h,
    NUM_H_BLOCKS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, EVEN_M: tl.constexpr, EVEN_H: tl.constexpr,
    CONTIG_H: tl.constexpr, STRIDE_SHARED_ALIGN16: tl.constexpr, STRIDE_OUT_ALIGN16: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_m, pid_h = pid // NUM_H_BLOCKS, pid % NUM_H_BLOCKS
    if CONTIG_H:
        if STRIDE_SHARED_ALIGN16:
            tl.assume(stride_shared_t % 16 == 0)
        if STRIDE_OUT_ALIGN16:
            tl.assume(stride_out_t % 16 == 0)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_offs_64, h_offs = m_offs.to(tl.int64), pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    if CONTIG_H:
        h_offs = tl.max_contiguous(tl.multiple_of(h_offs, BLOCK_H), BLOCK_H)
        s_ptrs = shared_ptr + m_offs_64[:, None] * stride_shared_t + h_offs[None, :]
        o_ptrs = output_ptr + m_offs_64[:, None] * stride_out_t + h_offs[None, :]
    else:
        h64 = h_offs.to(tl.int64)
        s_ptrs = shared_ptr + m_offs_64[:, None] * stride_shared_t + h64[None, :] * stride_shared_h
        o_ptrs = output_ptr + m_offs_64[:, None] * stride_out_t + h64[None, :] * stride_out_h
    gate_raw = tl.load(gate_ptr + m_offs_64 * stride_gate_t) if EVEN_M else tl.load(gate_ptr + m_offs_64 * stride_gate_t, mask=m_offs < T, other=0.0)
    gate_vec = tl.sigmoid(gate_raw.to(tl.float32))[:, None]
    if EVEN_M and EVEN_H:
        s_vec = tl.load(s_ptrs, eviction_policy="evict_first")
        e_vec = tl.load(o_ptrs)
        tl.store(o_ptrs, (gate_vec * s_vec.to(tl.float32) + e_vec.to(tl.float32)).to(s_vec.dtype))
    else:
        mask = (h_offs < H)[None, :] if EVEN_M else ((m_offs < T)[:, None] if EVEN_H else ((m_offs < T)[:, None] & (h_offs < H)[None, :]))
        s_vec = tl.load(s_ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
        e_vec = tl.load(o_ptrs, mask=mask, other=0.0)
        tl.store(o_ptrs, (gate_vec * s_vec.to(tl.float32) + e_vec.to(tl.float32)).to(s_vec.dtype), mask=mask)


def _select_block_h(T: int, H: int) -> int:
    return max(_MIN_BLOCK_H, min(_MAX_BLOCK_H, triton.next_power_of_2(max(1, H // max(1, _MIN_TOTAL_PROGRAMS // max(T, 1))))))


def _select_2d_tile(T: int, H: int) -> tuple[int, int, int]:
    block_h = next((b for b in (1024, 512, 256, 128) if H % b == 0), max(_MIN_BLOCK_H, min(1024, triton.next_power_of_2(H))))
    if T >= 512:
        return max(1, min(4, 2048 // block_h)), block_h, 4
    block_m = min(2, max(1, 2048 // block_h)) if T * triton.cdiv(H, block_h) >= 1024 else 1
    return block_m, block_h, (4 if block_h >= 512 else 2)


def sigmoid_gate_scale_add_triton(gate: torch.Tensor, shared: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    """In-place: experts[t, :] = sigmoid(gate[t, 0]) * shared[t, :] + experts[t, :]."""
    T, H = shared.shape
    if T == 0 or H == 0:
        return experts
    sg_t, ss_t, so_t, ss_h, so_h = gate.stride(0), shared.stride(0), experts.stride(0), shared.stride(1), experts.stride(1)
    contig_h = ss_h == 1 and so_h == 1
    align_s, align_o = contig_h and (ss_t % 16 == 0), contig_h and (so_t % 16 == 0)
    if T < 128 or H < 512:
        bh = _select_block_h(T, H)
        _SigmoidGateScaleAdd_kernel[(T, triton.cdiv(H, bh))](
            gate, shared, experts, T, H, sg_t, ss_t, so_t, ss_h, so_h,
            BLOCK_H=bh, EVEN_H=(H % bh == 0), CONTIG_H=contig_h, STRIDE_SHARED_ALIGN16=align_s, STRIDE_OUT_ALIGN16=align_o,
            num_warps=1 if bh <= 128 else (2 if bh == 256 else 4),
        )
        return experts
    bm, bh, nw = _select_2d_tile(T, H)
    nhb = triton.cdiv(H, bh)
    _SigmoidGateScaleAdd_2d_kernel[(triton.cdiv(T, bm) * nhb,)](
        gate, shared, experts, T, H, sg_t, ss_t, so_t, ss_h, so_h,
        NUM_H_BLOCKS=nhb, BLOCK_M=bm, BLOCK_H=bh, EVEN_M=(T % bm == 0), EVEN_H=(H % bh == 0),
        CONTIG_H=contig_h, STRIDE_SHARED_ALIGN16=align_s, STRIDE_OUT_ALIGN16=align_o, num_warps=nw,
    )
    return experts
