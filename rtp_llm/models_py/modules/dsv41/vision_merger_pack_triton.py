"""Fused heterogeneous merger pack: ViT output rows -> batched aligner input.

Replaces the per-image view/permute/F.pad/F.unfold/transpose chain (and its
copy into a packed GEMM buffer) with one pure-copy Triton kernel that writes
the [M, C * ratio**2] row-major w1 input directly. Pure copy plus zero padding:
bit-exact against the per-image pad/unfold/transpose layout it replaces.

Unlike vision_downsample_triton (homogeneous grids, column-major output), this
specialization supports heterogeneous grids and writes the transposed GEMM
layout. All per-image geometry is precomputed on the host from the planned
grids; no device-to-host synchronization (.item()) happens on the request path,
so the launch is CUDA-graph capturable when the meta table is prepared outside
capture (see packed_vision / _prepare_graph_forward).

Only BF16 SM10x inference with ratio 3 uses this path; unsupported inputs
return False/None so the caller keeps the original per-image operations.
"""

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


if triton is not None:

    @triton.jit(do_not_specialize=["NIMG"])
    def _merger_pack_kernel(
        X,
        MB,
        META,
        NIMG,
        C: tl.constexpr,
        BL: tl.constexpr,
        BC: tl.constexpr,
    ):
        pb = tl.program_id(0)
        cb = tl.program_id(1)
        # Large production batches exceed 2 GiB; keep base offsets int64.
        img = tl.program_id(2).to(tl.int64)
        xoff = tl.load(META + img * 6 + 0).to(tl.int64)
        moff = tl.load(META + img * 6 + 1).to(tl.int64)
        h = tl.load(META + img * 6 + 2)
        w = tl.load(META + img * 6 + 3)
        lw = tl.load(META + img * 6 + 4)
        length = tl.load(META + img * 6 + 5)
        p = pb * BL + tl.arange(0, BL)
        c = cb * BC + tl.arange(0, BC)
        k = tl.arange(0, 16)
        km = k < 9
        dy = k // 3
        dx = k % 3
        sy = (p // lw)[:, None, None] * 3 + dy[None, None, :]
        sx = (p % lw)[:, None, None] * 3 + dx[None, None, :]
        pm = p[:, None, None] < length
        cm = c[None, :, None] < C
        src_ok = pm & cm & km[None, None, :] & (sy < h) & (sx < w)
        src = (xoff + sy * w + sx) * C + c[None, :, None]
        v = tl.load(X + src, src_ok, other=0)
        dst = (
            (moff + p[:, None, None]) * (C * 9)
            + c[None, :, None] * 9
            + k[None, None, :]
        )
        tl.store(MB + dst, v, pm & cm & km[None, None, :])


def merger_output_lengths(grids, ratio):
    """Per-image merged patch counts, computed on the host from grids."""
    return [
        ((height + ratio - 1) // ratio) * ((width + ratio - 1) // ratio)
        for height, width in grids
    ]


def merger_meta(grids, device, ratio=3):
    """Per-image [x_off, m_off, h, w, lw, L] int64 table.

    Built from host-side grid integers only (no tensor reads), so it can be
    prepared once outside CUDA graph capture and retained with the graph.
    The fused kernel itself only supports ratio 3.
    """
    rows = []
    x_off = m_off = 0
    for height, width in grids:
        lw = (width + ratio - 1) // ratio
        length = ((height + ratio - 1) // ratio) * lw
        rows.append([x_off, m_off, height, width, lw, length])
        x_off += height * width
        m_off += length
    return torch.tensor(rows, dtype=torch.int64, device=device)


def apply_fused_merger_pack(x, mb, meta, grids, ratio=3):
    """Write the batched [M, C*9] merger GEMM input directly from packed rows.

    Bit-exact replacement of per-image view/permute/F.pad/F.unfold/transpose
    plus the buffer copy. Returns False for unsupported contracts so the
    caller keeps the original path. ``meta`` must come from merger_meta(grids).
    """
    if not (
        triton is not None
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == 1024
        and x.is_contiguous()
        and mb.is_cuda
        and mb.dtype == torch.bfloat16
        and mb.ndim == 2
        and mb.shape[1] == x.shape[1] * 9
        and mb.is_contiguous()
        and mb.device == x.device
        and ratio == 3
        and len(grids) > 0
        and torch.cuda.get_device_capability(x.device)[0] == 10
    ):
        return False
    channels = x.shape[1]
    # Host-side maximum merged length; never read device meta back (.item()
    # would synchronize and break CUDA graph capture).
    max_length = max(merger_output_lengths(grids, ratio))
    block_l, block_c = 8, 64
    with torch.cuda.device(x.device):
        _merger_pack_kernel[
            (
                triton.cdiv(max_length, block_l),
                triton.cdiv(channels, block_c),
                len(grids),
            )
        ](x, mb, meta, len(grids), channels, block_l, block_c, num_warps=4)
    return True
