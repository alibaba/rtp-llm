# Copyright (c) 2025, Tri Dao.
# Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
"""V4.1 Q/K specialization of FlashAttention's BSD-3-Clause rotary kernel.

Source: Dao-AILab/flash-attention a9a3170fc98cbd22a4cc870937b390f3d483f1eb,
flash_attn/ops/triton/rotary.py. Keep the official FP32 multiply/add rounding.
"""


import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _vision_qk_rotary_allheads_kernel(
    QK, COS, SIN, OUT, N, ROW_STRIDE: tl.constexpr, ROWS: tl.constexpr
):
    """Rotate all Q/K heads in a tile with one cosine/sine table load."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    heads = tl.arange(0, 32)
    dims = tl.arange(0, 32)
    rmask = rows[:, None] < N
    cos = tl.load(COS + rows[:, None] * 32 + dims[None, :], rmask, other=1.0)
    sin = tl.load(SIN + rows[:, None] * 32 + dims[None, :], rmask, other=0.0)
    offsets = (
        heads[None, :, None] * 64
        + rows[:, None, None] * ROW_STRIDE
        + dims[None, None, :]
    )
    valid = rmask[:, None, :]
    x0 = tl.load(QK + offsets, valid, other=0.0).to(tl.float32)
    x1 = tl.load(QK + offsets + 32, valid, other=0.0).to(tl.float32)
    out0 = x0 * cos[:, None, :] - x1 * sin[:, None, :]
    out1 = x0 * sin[:, None, :] + x1 * cos[:, None, :]
    out_offsets = (
        heads[None, :, None] * 64 + rows[:, None, None] * 2048 + dims[None, None, :]
    )
    tl.store(OUT + out_offsets, out0, valid)
    tl.store(OUT + out_offsets + 32, out1, valid)


def _enabled_or_supported(q, k, cos, sin):
    return (
        not torch.is_grad_enabled()
        and q.is_cuda
        and q.dtype == k.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape == k.shape
        and q.shape[0] > 0
        and q.shape[1:] == (16, 64)
        # view() may canonicalize the unused row stride for a single row.
        # Inner Q/K layout and the shared-storage offset still have to match;
        # for multiple rows the kernel requires the original QKV row pitch.
        and q.stride()[1:] == k.stride()[1:] == (64, 1)
        and (q.shape[0] == 1 or q.stride(0) == k.stride(0) == 3072)
        and cos.shape == sin.shape == (q.shape[0], 1, 32)
        and cos.dtype == sin.dtype == torch.float32
        and cos.is_contiguous()
        and sin.is_contiguous()
        and q.device == k.device == cos.device == sin.device
        and torch.cuda.get_device_capability(q.device)[0] == 10
        and q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
        and k.data_ptr() == q.data_ptr() + 1024 * q.element_size()
    )


def apply_vision_qk_rope(q, k, cos, sin):
    """Return fresh Q/K with the original V buffer untouched, or None."""
    if not _enabled_or_supported(q, k, cos, sin):
        return None
    n = q.shape[0]
    qk = q.as_strided((n, 32, 64), (3072, 64, 1))
    output = torch.empty((n, 32, 64), dtype=q.dtype, device=q.device)
    # Limit the input span of each launch to fit the kernel's 32-bit offsets.
    max_rows = 65535 * 8
    for start in range(0, n, max_rows):
        stop = min(n, start + max_rows)
        rows = stop - start
        _vision_qk_rotary_allheads_kernel[(triton.cdiv(rows, 4),)](
            qk[start:stop],
            cos[start:stop],
            sin[start:stop],
            output[start:stop],
            rows,
            3072,
            4,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output[:, :16], output[:, 16:]
