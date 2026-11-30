# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/solve_tril.py
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang


import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.fla.index import prepare_chunk_indices
from rtp_llm.models_py.triton_kernels.fla.utils import input_guard, is_amd


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps, num_stages=num_stages)
#         for num_warps in [1, 2, 4, 8]
#         for num_stages in [2, 3, 4, 5]
#     ],
#     key=["BT"],
# )
@triton.jit(do_not_specialize=["T"])
def solve_tril_16x16_kernel(
    A,
    Ad,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    i_b64, i_h64 = i_b.to(tl.int64), i_h.to(tl.int64)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b64 * T, i_b64 * T + T

    bos64 = bos.to(tl.int64)
    i_t64 = i_t.to(tl.int64)

    A = A + (bos64 * H + i_h64) * BT
    Ad = Ad + (bos64 * H + i_h64) * 16

    offset = (i_t * 16) % BT
    p_A_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 16)
    p_A_m0 = (p_A_i0 >= 0) & (p_A_i0 < (T))
    p_A_i1 = tl.arange(0, 16).to(tl.int64) + (offset)
    p_A_m1 = (p_A_i1 >= 0) & (p_A_i1 < (BT))
    p_A = (A) + p_A_i0[:, None] * (H * BT) + p_A_i1[None, :] * (1)
    p_Ai_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 16)
    p_Ai_m0 = (p_Ai_i0 >= 0) & (p_Ai_i0 < (T))
    p_Ai_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_m1 = (p_Ai_i1 >= 0) & (p_Ai_i1 < (16))
    p_Ai = (Ad) + p_Ai_i0[:, None] * (H * 16) + p_Ai_i1[None, :] * (1)
    b_A = tl.load(p_A, mask=p_A_m0[:, None] & p_A_m1[None, :], other=0).to(tl.float32)
    b_A = -tl.where(tl.arange(0, 16)[:, None] > tl.arange(0, 16)[None, :], b_A, 0)

    o_i = tl.arange(0, 16)
    for i in range(1, min(16, T - i_t * 16)):
        b_a = tl.sum(tl.where(o_i[:, None] == i, b_A, 0.0), axis=0)
        b_a = b_a + tl.sum(b_a[:, None] * b_A, 0)
        mask = o_i == i
        b_A = tl.where(mask[:, None], b_a, b_A)
    b_A += o_i[:, None] == o_i[None, :]
    tl.store(
        p_Ai,
        b_A.to(p_Ai.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_m0[:, None] & p_Ai_m1[None, :],
    )


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps, num_stages=num_stages)
#         for num_warps in [1, 2, 4, 8]
#         for num_stages in [2, 3, 4, 5]
#     ],
#     key=["H", "BT", "IS_VARLEN"],
# )
@triton.jit(do_not_specialize=["T"])
def merge_16x16_to_32x32_inverse_kernel(
    A,
    Ad,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    i_b64, i_h64 = i_b.to(tl.int64), i_h.to(tl.int64)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b64 * T, i_b64 * T + T

    bos64 = bos.to(tl.int64)
    i_t64 = i_t.to(tl.int64)

    A += (bos64 * H + i_h64) * 32
    Ad += (bos64 * H + i_h64) * 16
    Ai += (bos64 * H + i_h64) * 32

    p_A_21_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 32 + 16)
    p_A_21_m0 = (p_A_21_i0 >= 0) & (p_A_21_i0 < (T))
    p_A_21_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_A_21_m1 = (p_A_21_i1 >= 0) & (p_A_21_i1 < (32))
    p_A_21 = (A) + p_A_21_i0[:, None] * (H * 32) + p_A_21_i1[None, :] * (1)
    p_Ad_11_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 32)
    p_Ad_11_m0 = (p_Ad_11_i0 >= 0) & (p_Ad_11_i0 < (T))
    p_Ad_11_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ad_11_m1 = (p_Ad_11_i1 >= 0) & (p_Ad_11_i1 < (16))
    p_Ad_11 = (Ad) + p_Ad_11_i0[:, None] * (H * 16) + p_Ad_11_i1[None, :] * (1)
    p_Ad_22_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 32 + 16)
    p_Ad_22_m0 = (p_Ad_22_i0 >= 0) & (p_Ad_22_i0 < (T))
    p_Ad_22_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ad_22_m1 = (p_Ad_22_i1 >= 0) & (p_Ad_22_i1 < (16))
    p_Ad_22 = (Ad) + p_Ad_22_i0[:, None] * (H * 16) + p_Ad_22_i1[None, :] * (1)
    p_Ai_11_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 32)
    p_Ai_11_m0 = (p_Ai_11_i0 >= 0) & (p_Ai_11_i0 < (T))
    p_Ai_11_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_11_m1 = (p_Ai_11_i1 >= 0) & (p_Ai_11_i1 < (32))
    p_Ai_11 = (Ai) + p_Ai_11_i0[:, None] * (H * 32) + p_Ai_11_i1[None, :] * (1)
    p_Ai_22_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 32 + 16)
    p_Ai_22_m0 = (p_Ai_22_i0 >= 0) & (p_Ai_22_i0 < (T))
    p_Ai_22_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_Ai_22_m1 = (p_Ai_22_i1 >= 0) & (p_Ai_22_i1 < (32))
    p_Ai_22 = (Ai) + p_Ai_22_i0[:, None] * (H * 32) + p_Ai_22_i1[None, :] * (1)
    p_Ai_21_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 32 + 16)
    p_Ai_21_m0 = (p_Ai_21_i0 >= 0) & (p_Ai_21_i0 < (T))
    p_Ai_21_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_21_m1 = (p_Ai_21_i1 >= 0) & (p_Ai_21_i1 < (32))
    p_Ai_21 = (Ai) + p_Ai_21_i0[:, None] * (H * 32) + p_Ai_21_i1[None, :] * (1)

    A_21 = tl.load(p_A_21, mask=p_A_21_m0[:, None] & p_A_21_m1[None, :], other=0).to(
        tl.float32
    )
    Ai_11 = tl.load(
        p_Ad_11, mask=p_Ad_11_m0[:, None] & p_Ad_11_m1[None, :], other=0
    ).to(tl.float32)
    Ai_22 = tl.load(
        p_Ad_22, mask=p_Ad_22_m0[:, None] & p_Ad_22_m1[None, :], other=0
    ).to(tl.float32)
    Ai_21 = -tl.dot(
        tl.dot(Ai_22, A_21, input_precision="ieee"), Ai_11, input_precision="ieee"
    )
    tl.store(
        p_Ai_11,
        Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_11_m0[:, None] & p_Ai_11_m1[None, :],
    )
    tl.store(
        p_Ai_22,
        Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_22_m0[:, None] & p_Ai_22_m1[None, :],
    )
    tl.store(
        p_Ai_21,
        Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_21_m0[:, None] & p_Ai_21_m1[None, :],
    )


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps, num_stages=num_stages)
#         for num_warps in [2, 4, 8]
#         for num_stages in [2, 3, 4, 5]
#     ],
#     key=["H", "BT", "IS_VARLEN"],
# )
@triton.jit(do_not_specialize=["T"])
def merge_16x16_to_64x64_inverse_kernel(
    A,
    Ad,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    i_b64, i_h64 = i_b.to(tl.int64), i_h.to(tl.int64)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b64 * T, i_b64 * T + T

    bos64 = bos.to(tl.int64)
    i_t64 = i_t.to(tl.int64)

    A += (bos64 * H + i_h64) * 64
    Ad += (bos64 * H + i_h64) * 16
    Ai += (bos64 * H + i_h64) * 64

    p_A_21_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 16)
    p_A_21_m0 = (p_A_21_i0 >= 0) & (p_A_21_i0 < (T))
    p_A_21_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_A_21_m1 = (p_A_21_i1 >= 0) & (p_A_21_i1 < (64))
    p_A_21 = (A) + p_A_21_i0[:, None] * (H * 64) + p_A_21_i1[None, :] * (1)
    p_A_32_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_A_32_m0 = (p_A_32_i0 >= 0) & (p_A_32_i0 < (T))
    p_A_32_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_A_32_m1 = (p_A_32_i1 >= 0) & (p_A_32_i1 < (64))
    p_A_32 = (A) + p_A_32_i0[:, None] * (H * 64) + p_A_32_i1[None, :] * (1)
    p_A_31_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_A_31_m0 = (p_A_31_i0 >= 0) & (p_A_31_i0 < (T))
    p_A_31_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_A_31_m1 = (p_A_31_i1 >= 0) & (p_A_31_i1 < (64))
    p_A_31 = (A) + p_A_31_i0[:, None] * (H * 64) + p_A_31_i1[None, :] * (1)
    p_A_43_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_A_43_m0 = (p_A_43_i0 >= 0) & (p_A_43_i0 < (T))
    p_A_43_i1 = tl.arange(0, 16).to(tl.int64) + (32)
    p_A_43_m1 = (p_A_43_i1 >= 0) & (p_A_43_i1 < (64))
    p_A_43 = (A) + p_A_43_i0[:, None] * (H * 64) + p_A_43_i1[None, :] * (1)
    p_A_42_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_A_42_m0 = (p_A_42_i0 >= 0) & (p_A_42_i0 < (T))
    p_A_42_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_A_42_m1 = (p_A_42_i1 >= 0) & (p_A_42_i1 < (64))
    p_A_42 = (A) + p_A_42_i0[:, None] * (H * 64) + p_A_42_i1[None, :] * (1)
    p_A_41_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_A_41_m0 = (p_A_41_i0 >= 0) & (p_A_41_i0 < (T))
    p_A_41_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_A_41_m1 = (p_A_41_i1 >= 0) & (p_A_41_i1 < (64))
    p_A_41 = (A) + p_A_41_i0[:, None] * (H * 64) + p_A_41_i1[None, :] * (1)
    p_Ad_11_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64)
    p_Ad_11_m0 = (p_Ad_11_i0 >= 0) & (p_Ad_11_i0 < (T))
    p_Ad_11_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ad_11_m1 = (p_Ad_11_i1 >= 0) & (p_Ad_11_i1 < (16))
    p_Ad_11 = (Ad) + p_Ad_11_i0[:, None] * (H * 16) + p_Ad_11_i1[None, :] * (1)
    p_Ad_22_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 16)
    p_Ad_22_m0 = (p_Ad_22_i0 >= 0) & (p_Ad_22_i0 < (T))
    p_Ad_22_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ad_22_m1 = (p_Ad_22_i1 >= 0) & (p_Ad_22_i1 < (16))
    p_Ad_22 = (Ad) + p_Ad_22_i0[:, None] * (H * 16) + p_Ad_22_i1[None, :] * (1)
    p_Ad_33_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_Ad_33_m0 = (p_Ad_33_i0 >= 0) & (p_Ad_33_i0 < (T))
    p_Ad_33_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ad_33_m1 = (p_Ad_33_i1 >= 0) & (p_Ad_33_i1 < (16))
    p_Ad_33 = (Ad) + p_Ad_33_i0[:, None] * (H * 16) + p_Ad_33_i1[None, :] * (1)
    p_Ad_44_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_Ad_44_m0 = (p_Ad_44_i0 >= 0) & (p_Ad_44_i0 < (T))
    p_Ad_44_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ad_44_m1 = (p_Ad_44_i1 >= 0) & (p_Ad_44_i1 < (16))
    p_Ad_44 = (Ad) + p_Ad_44_i0[:, None] * (H * 16) + p_Ad_44_i1[None, :] * (1)

    A_21 = tl.load(p_A_21, mask=p_A_21_m0[:, None] & p_A_21_m1[None, :], other=0).to(
        tl.float32
    )
    A_32 = tl.load(p_A_32, mask=p_A_32_m0[:, None] & p_A_32_m1[None, :], other=0).to(
        tl.float32
    )
    A_31 = tl.load(p_A_31, mask=p_A_31_m0[:, None] & p_A_31_m1[None, :], other=0).to(
        tl.float32
    )
    A_43 = tl.load(p_A_43, mask=p_A_43_m0[:, None] & p_A_43_m1[None, :], other=0).to(
        tl.float32
    )
    A_42 = tl.load(p_A_42, mask=p_A_42_m0[:, None] & p_A_42_m1[None, :], other=0).to(
        tl.float32
    )
    A_41 = tl.load(p_A_41, mask=p_A_41_m0[:, None] & p_A_41_m1[None, :], other=0).to(
        tl.float32
    )

    Ai_11 = tl.load(
        p_Ad_11, mask=p_Ad_11_m0[:, None] & p_Ad_11_m1[None, :], other=0
    ).to(tl.float32)
    Ai_22 = tl.load(
        p_Ad_22, mask=p_Ad_22_m0[:, None] & p_Ad_22_m1[None, :], other=0
    ).to(tl.float32)
    Ai_33 = tl.load(
        p_Ad_33, mask=p_Ad_33_m0[:, None] & p_Ad_33_m1[None, :], other=0
    ).to(tl.float32)
    Ai_44 = tl.load(
        p_Ad_44, mask=p_Ad_44_m0[:, None] & p_Ad_44_m1[None, :], other=0
    ).to(tl.float32)

    Ai_21 = -tl.dot(
        tl.dot(Ai_22, A_21, input_precision="ieee"), Ai_11, input_precision="ieee"
    )
    Ai_32 = -tl.dot(
        tl.dot(Ai_33, A_32, input_precision="ieee"), Ai_22, input_precision="ieee"
    )
    Ai_43 = -tl.dot(
        tl.dot(Ai_44, A_43, input_precision="ieee"), Ai_33, input_precision="ieee"
    )

    Ai_31 = -tl.dot(
        Ai_33,
        tl.dot(A_31, Ai_11, input_precision="ieee")
        + tl.dot(A_32, Ai_21, input_precision="ieee"),
        input_precision="ieee",
    )
    Ai_42 = -tl.dot(
        Ai_44,
        tl.dot(A_42, Ai_22, input_precision="ieee")
        + tl.dot(A_43, Ai_32, input_precision="ieee"),
        input_precision="ieee",
    )
    Ai_41 = -tl.dot(
        Ai_44,
        tl.dot(A_41, Ai_11, input_precision="ieee")
        + tl.dot(A_42, Ai_21, input_precision="ieee")
        + tl.dot(A_43, Ai_31, input_precision="ieee"),
        input_precision="ieee",
    )

    p_Ai_11_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64)
    p_Ai_11_m0 = (p_Ai_11_i0 >= 0) & (p_Ai_11_i0 < (T))
    p_Ai_11_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_11_m1 = (p_Ai_11_i1 >= 0) & (p_Ai_11_i1 < (64))
    p_Ai_11 = (Ai) + p_Ai_11_i0[:, None] * (H * 64) + p_Ai_11_i1[None, :] * (1)
    p_Ai_22_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 16)
    p_Ai_22_m0 = (p_Ai_22_i0 >= 0) & (p_Ai_22_i0 < (T))
    p_Ai_22_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_Ai_22_m1 = (p_Ai_22_i1 >= 0) & (p_Ai_22_i1 < (64))
    p_Ai_22 = (Ai) + p_Ai_22_i0[:, None] * (H * 64) + p_Ai_22_i1[None, :] * (1)
    p_Ai_33_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_Ai_33_m0 = (p_Ai_33_i0 >= 0) & (p_Ai_33_i0 < (T))
    p_Ai_33_i1 = tl.arange(0, 16).to(tl.int64) + (32)
    p_Ai_33_m1 = (p_Ai_33_i1 >= 0) & (p_Ai_33_i1 < (64))
    p_Ai_33 = (Ai) + p_Ai_33_i0[:, None] * (H * 64) + p_Ai_33_i1[None, :] * (1)
    p_Ai_44_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_Ai_44_m0 = (p_Ai_44_i0 >= 0) & (p_Ai_44_i0 < (T))
    p_Ai_44_i1 = tl.arange(0, 16).to(tl.int64) + (48)
    p_Ai_44_m1 = (p_Ai_44_i1 >= 0) & (p_Ai_44_i1 < (64))
    p_Ai_44 = (Ai) + p_Ai_44_i0[:, None] * (H * 64) + p_Ai_44_i1[None, :] * (1)
    p_Ai_21_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 16)
    p_Ai_21_m0 = (p_Ai_21_i0 >= 0) & (p_Ai_21_i0 < (T))
    p_Ai_21_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_21_m1 = (p_Ai_21_i1 >= 0) & (p_Ai_21_i1 < (64))
    p_Ai_21 = (Ai) + p_Ai_21_i0[:, None] * (H * 64) + p_Ai_21_i1[None, :] * (1)
    p_Ai_31_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_Ai_31_m0 = (p_Ai_31_i0 >= 0) & (p_Ai_31_i0 < (T))
    p_Ai_31_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_31_m1 = (p_Ai_31_i1 >= 0) & (p_Ai_31_i1 < (64))
    p_Ai_31 = (Ai) + p_Ai_31_i0[:, None] * (H * 64) + p_Ai_31_i1[None, :] * (1)
    p_Ai_32_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_Ai_32_m0 = (p_Ai_32_i0 >= 0) & (p_Ai_32_i0 < (T))
    p_Ai_32_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_Ai_32_m1 = (p_Ai_32_i1 >= 0) & (p_Ai_32_i1 < (64))
    p_Ai_32 = (Ai) + p_Ai_32_i0[:, None] * (H * 64) + p_Ai_32_i1[None, :] * (1)
    p_Ai_41_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_Ai_41_m0 = (p_Ai_41_i0 >= 0) & (p_Ai_41_i0 < (T))
    p_Ai_41_i1 = tl.arange(0, 16).to(tl.int64) + (0)
    p_Ai_41_m1 = (p_Ai_41_i1 >= 0) & (p_Ai_41_i1 < (64))
    p_Ai_41 = (Ai) + p_Ai_41_i0[:, None] * (H * 64) + p_Ai_41_i1[None, :] * (1)
    p_Ai_42_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_Ai_42_m0 = (p_Ai_42_i0 >= 0) & (p_Ai_42_i0 < (T))
    p_Ai_42_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_Ai_42_m1 = (p_Ai_42_i1 >= 0) & (p_Ai_42_i1 < (64))
    p_Ai_42 = (Ai) + p_Ai_42_i0[:, None] * (H * 64) + p_Ai_42_i1[None, :] * (1)
    p_Ai_43_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 48)
    p_Ai_43_m0 = (p_Ai_43_i0 >= 0) & (p_Ai_43_i0 < (T))
    p_Ai_43_i1 = tl.arange(0, 16).to(tl.int64) + (32)
    p_Ai_43_m1 = (p_Ai_43_i1 >= 0) & (p_Ai_43_i1 < (64))
    p_Ai_43 = (Ai) + p_Ai_43_i0[:, None] * (H * 64) + p_Ai_43_i1[None, :] * (1)
    tl.store(
        p_Ai_11,
        Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_11_m0[:, None] & p_Ai_11_m1[None, :],
    )
    tl.store(
        p_Ai_22,
        Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_22_m0[:, None] & p_Ai_22_m1[None, :],
    )
    tl.store(
        p_Ai_33,
        Ai_33.to(p_Ai_33.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_33_m0[:, None] & p_Ai_33_m1[None, :],
    )
    tl.store(
        p_Ai_44,
        Ai_44.to(p_Ai_44.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_44_m0[:, None] & p_Ai_44_m1[None, :],
    )
    tl.store(
        p_Ai_21,
        Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_21_m0[:, None] & p_Ai_21_m1[None, :],
    )
    tl.store(
        p_Ai_31,
        Ai_31.to(p_Ai_31.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_31_m0[:, None] & p_Ai_31_m1[None, :],
    )
    tl.store(
        p_Ai_32,
        Ai_32.to(p_Ai_32.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_32_m0[:, None] & p_Ai_32_m1[None, :],
    )
    tl.store(
        p_Ai_41,
        Ai_41.to(p_Ai_41.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_41_m0[:, None] & p_Ai_41_m1[None, :],
    )
    tl.store(
        p_Ai_42,
        Ai_42.to(p_Ai_42.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_42_m0[:, None] & p_Ai_42_m1[None, :],
    )
    tl.store(
        p_Ai_43,
        Ai_43.to(p_Ai_43.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_43_m0[:, None] & p_Ai_43_m1[None, :],
    )

    fill_zeros = tl.zeros((16, 16), dtype=tl.float32)
    p_Ai_12_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64)
    p_Ai_12_m0 = (p_Ai_12_i0 >= 0) & (p_Ai_12_i0 < (T))
    p_Ai_12_i1 = tl.arange(0, 16).to(tl.int64) + (16)
    p_Ai_12_m1 = (p_Ai_12_i1 >= 0) & (p_Ai_12_i1 < (64))
    p_Ai_12 = (Ai) + p_Ai_12_i0[:, None] * (H * 64) + p_Ai_12_i1[None, :] * (1)
    p_Ai_13_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64)
    p_Ai_13_m0 = (p_Ai_13_i0 >= 0) & (p_Ai_13_i0 < (T))
    p_Ai_13_i1 = tl.arange(0, 16).to(tl.int64) + (32)
    p_Ai_13_m1 = (p_Ai_13_i1 >= 0) & (p_Ai_13_i1 < (64))
    p_Ai_13 = (Ai) + p_Ai_13_i0[:, None] * (H * 64) + p_Ai_13_i1[None, :] * (1)
    p_Ai_14_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64)
    p_Ai_14_m0 = (p_Ai_14_i0 >= 0) & (p_Ai_14_i0 < (T))
    p_Ai_14_i1 = tl.arange(0, 16).to(tl.int64) + (48)
    p_Ai_14_m1 = (p_Ai_14_i1 >= 0) & (p_Ai_14_i1 < (64))
    p_Ai_14 = (Ai) + p_Ai_14_i0[:, None] * (H * 64) + p_Ai_14_i1[None, :] * (1)
    p_Ai_23_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 16)
    p_Ai_23_m0 = (p_Ai_23_i0 >= 0) & (p_Ai_23_i0 < (T))
    p_Ai_23_i1 = tl.arange(0, 16).to(tl.int64) + (32)
    p_Ai_23_m1 = (p_Ai_23_i1 >= 0) & (p_Ai_23_i1 < (64))
    p_Ai_23 = (Ai) + p_Ai_23_i0[:, None] * (H * 64) + p_Ai_23_i1[None, :] * (1)
    p_Ai_24_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 16)
    p_Ai_24_m0 = (p_Ai_24_i0 >= 0) & (p_Ai_24_i0 < (T))
    p_Ai_24_i1 = tl.arange(0, 16).to(tl.int64) + (48)
    p_Ai_24_m1 = (p_Ai_24_i1 >= 0) & (p_Ai_24_i1 < (64))
    p_Ai_24 = (Ai) + p_Ai_24_i0[:, None] * (H * 64) + p_Ai_24_i1[None, :] * (1)
    p_Ai_34_i0 = tl.arange(0, 16).to(tl.int64) + (i_t64 * 64 + 32)
    p_Ai_34_m0 = (p_Ai_34_i0 >= 0) & (p_Ai_34_i0 < (T))
    p_Ai_34_i1 = tl.arange(0, 16).to(tl.int64) + (48)
    p_Ai_34_m1 = (p_Ai_34_i1 >= 0) & (p_Ai_34_i1 < (64))
    p_Ai_34 = (Ai) + p_Ai_34_i0[:, None] * (H * 64) + p_Ai_34_i1[None, :] * (1)
    tl.store(
        p_Ai_12,
        fill_zeros.to(p_Ai_12.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_12_m0[:, None] & p_Ai_12_m1[None, :],
    )
    tl.store(
        p_Ai_13,
        fill_zeros.to(p_Ai_13.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_13_m0[:, None] & p_Ai_13_m1[None, :],
    )
    tl.store(
        p_Ai_14,
        fill_zeros.to(p_Ai_14.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_14_m0[:, None] & p_Ai_14_m1[None, :],
    )
    tl.store(
        p_Ai_23,
        fill_zeros.to(p_Ai_23.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_23_m0[:, None] & p_Ai_23_m1[None, :],
    )
    tl.store(
        p_Ai_24,
        fill_zeros.to(p_Ai_24.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_24_m0[:, None] & p_Ai_24_m1[None, :],
    )
    tl.store(
        p_Ai_34,
        fill_zeros.to(p_Ai_34.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=p_Ai_34_m0[:, None] & p_Ai_34_m1[None, :],
    )


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def solve_tril_64x64_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fused 64x64 lower-triangular inversion (I + A)^-1 without Ad global roundtrip."""
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    i_b64, i_h64 = i_b.to(tl.int64), i_h.to(tl.int64)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos = i_b64 * T

    bos64 = bos.to(tl.int64)
    i_t64 = i_t.to(tl.int64)
    stride_row = H * 64
    A_chunk = A + ((bos64 + i_t64 * 64) * H + i_h64) * 64
    Ai_chunk = Ai + ((bos64 + i_t64 * 64) * H + i_h64) * 64
    rem = T - i_t * 64
    dt = Ai.dtype.element_ty

    # Solve all four diagonal 16x16 blocks concurrently in registers before splitting.
    o_16 = tl.arange(0, 16)
    b_idx = tl.arange(0, 4)
    r_diag = b_idx[:, None, None] * 16 + o_16[None, :, None]
    c_diag = b_idx[:, None, None] * 16 + o_16[None, None, :]
    b_d = tl.load(
        A_chunk + r_diag.to(tl.int64) * stride_row + c_diag,
        mask=(r_diag < rem),
        other=0.0,
    ).to(tl.float32)

    b_d = -tl.where(o_16[None, :, None] > o_16[None, None, :], b_d, 0.0)
    for i in tl.static_range(1, 16):
        b_row = tl.sum(tl.where(o_16[None, :, None] == i, b_d, 0.0), axis=1)
        b_upd = b_row + tl.sum(b_row[:, :, None] * b_d, axis=1)
        b_d = tl.where((o_16 == i)[None, :, None], b_upd[:, None, :], b_d)
    b_d += tl.where(o_16[None, :, None] == o_16[None, None, :], 1.0, 0.0)

    b_d_4 = tl.permute(tl.reshape(b_d, (2, 2, 16, 16)), (2, 3, 0, 1))
    b_g0, b_g1 = tl.split(b_d_4)
    Ai_11, Ai_33 = tl.split(b_g0)
    Ai_22, Ai_44 = tl.split(b_g1)

    r_off = o_16.to(tl.int64) * stride_row
    c0 = o_16
    row0 = r_off
    m0 = o_16 < rem
    tl.store(
        Ai_chunk + row0[:, None] + c0[None, :],
        Ai_11.to(dt, fp_downcast_rounding="rtne"),
        mask=m0[:, None],
    )

    row1 = row0 + 16 * stride_row
    m1 = (o_16 + 16) < rem
    tl.store(
        Ai_chunk + row1[:, None] + c0[None, :] + 16,
        Ai_22.to(dt, fp_downcast_rounding="rtne"),
        mask=m1[:, None],
    )
    A_21 = tl.load(
        A_chunk + row1[:, None] + c0[None, :], mask=m1[:, None], other=0.0
    ).to(tl.float32)
    Ai_21 = -tl.dot(
        tl.dot(Ai_22, A_21, input_precision="ieee"), Ai_11, input_precision="ieee"
    )
    tl.store(
        Ai_chunk + row1[:, None] + c0[None, :],
        Ai_21.to(dt, fp_downcast_rounding="rtne"),
        mask=m1[:, None],
    )

    row2 = row0 + 32 * stride_row
    m2 = (o_16 + 32) < rem
    tl.store(
        Ai_chunk + row2[:, None] + c0[None, :] + 32,
        Ai_33.to(dt, fp_downcast_rounding="rtne"),
        mask=m2[:, None],
    )
    A_32 = tl.load(
        A_chunk + row2[:, None] + c0[None, :] + 16, mask=m2[:, None], other=0.0
    ).to(tl.float32)
    A_31 = tl.load(
        A_chunk + row2[:, None] + c0[None, :], mask=m2[:, None], other=0.0
    ).to(tl.float32)
    Ai_32 = -tl.dot(
        tl.dot(Ai_33, A_32, input_precision="ieee"), Ai_22, input_precision="ieee"
    )
    tl.store(
        Ai_chunk + row2[:, None] + c0[None, :] + 16,
        Ai_32.to(dt, fp_downcast_rounding="rtne"),
        mask=m2[:, None],
    )
    Ai_31 = -tl.dot(
        Ai_33,
        tl.dot(A_31, Ai_11, input_precision="ieee")
        + tl.dot(A_32, Ai_21, input_precision="ieee"),
        input_precision="ieee",
    )
    tl.store(
        Ai_chunk + row2[:, None] + c0[None, :],
        Ai_31.to(dt, fp_downcast_rounding="rtne"),
        mask=m2[:, None],
    )

    row3 = row0 + 48 * stride_row
    m3 = (o_16 + 48) < rem
    tl.store(
        Ai_chunk + row3[:, None] + c0[None, :] + 48,
        Ai_44.to(dt, fp_downcast_rounding="rtne"),
        mask=m3[:, None],
    )
    A_43 = tl.load(
        A_chunk + row3[:, None] + c0[None, :] + 32, mask=m3[:, None], other=0.0
    ).to(tl.float32)
    A_42 = tl.load(
        A_chunk + row3[:, None] + c0[None, :] + 16, mask=m3[:, None], other=0.0
    ).to(tl.float32)
    A_41 = tl.load(
        A_chunk + row3[:, None] + c0[None, :], mask=m3[:, None], other=0.0
    ).to(tl.float32)
    Ai_43 = -tl.dot(
        tl.dot(Ai_44, A_43, input_precision="ieee"), Ai_33, input_precision="ieee"
    )
    tl.store(
        Ai_chunk + row3[:, None] + c0[None, :] + 32,
        Ai_43.to(dt, fp_downcast_rounding="rtne"),
        mask=m3[:, None],
    )
    Ai_42 = -tl.dot(
        Ai_44,
        tl.dot(A_42, Ai_22, input_precision="ieee")
        + tl.dot(A_43, Ai_32, input_precision="ieee"),
        input_precision="ieee",
    )
    tl.store(
        Ai_chunk + row3[:, None] + c0[None, :] + 16,
        Ai_42.to(dt, fp_downcast_rounding="rtne"),
        mask=m3[:, None],
    )
    Ai_41 = -tl.dot(
        Ai_44,
        tl.dot(A_41, Ai_11, input_precision="ieee")
        + tl.dot(A_42, Ai_21, input_precision="ieee")
        + tl.dot(A_43, Ai_31, input_precision="ieee"),
        input_precision="ieee",
    )
    tl.store(
        Ai_chunk + row3[:, None] + c0[None, :],
        Ai_41.to(dt, fp_downcast_rounding="rtne"),
        mask=m3[:, None],
    )

    z = tl.zeros((16, 16), dtype=dt)
    tl.store(Ai_chunk + row0[:, None] + c0[None, :] + 16, z, mask=m0[:, None])
    tl.store(Ai_chunk + row0[:, None] + c0[None, :] + 32, z, mask=m0[:, None])
    tl.store(Ai_chunk + row0[:, None] + c0[None, :] + 48, z, mask=m0[:, None])
    tl.store(Ai_chunk + row1[:, None] + c0[None, :] + 32, z, mask=m1[:, None])
    tl.store(Ai_chunk + row1[:, None] + c0[None, :] + 48, z, mask=m1[:, None])
    tl.store(Ai_chunk + row2[:, None] + c0[None, :] + 48, z, mask=m2[:, None])


@input_guard
def solve_tril(
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float,
) -> torch.Tensor:
    """
    Compute the inverse of the lower triangular matrix
    A should be strictly lower triangular, i.e., A.triu() == 0.

    Args:
        A (torch.Tensor):
            [B, T, H, K]
        cu_seqlens (torch.Tensor):
            The cumulative sequence lengths of the input tensor.
            Default: None.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float`

    Returns:
        (I + A)^-1 with the same shape as A
    """
    assert A.shape[-1] in [16, 32, 64]

    B, T, H, BT = A.shape
    if BT == 64 and not is_amd:
        Ai = torch.empty(B, T, H, BT, device=A.device, dtype=output_dtype)
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        )
        NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)
        solve_tril_64x64_kernel[NT, B * H](
            A=A,
            Ai=Ai,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            num_warps=1,
            num_stages=3,
        )
        return Ai

    Ad = torch.empty(
        B, T, H, 16, device=A.device, dtype=torch.float if BT != 16 else output_dtype
    )

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, 16) if cu_seqlens is not None else None
    )
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, 16)
    solve_tril_16x16_kernel[NT, B * H](
        A=A,
        Ad=Ad,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        BT=BT,
        num_warps=1,
        num_stages=4,
    )
    if BT == 16:
        return Ad

    Ai = torch.empty(B, T, H, BT, device=A.device, dtype=output_dtype)
    merge_fn = (
        merge_16x16_to_32x32_inverse_kernel
        if BT == 32
        else merge_16x16_to_64x64_inverse_kernel
    )
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)
    merge_fn[NT, B * H](
        A=A,
        Ad=Ad,
        Ai=Ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        BT=BT,
        num_warps=4,
        num_stages=3,
    )
    return Ai
