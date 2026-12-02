"""Packed V4.1 vision using existing PyTorch operations and rotary kernels.

This module owns packed execution, not weights, scheduler admission, or graph
policy. Rotary layout is selected by backend/shape; CUDA norms use FlashInfer.
Exact-byte agreement with the sequential implementation is a separate
GPU acceptance gate: changing GEMM row counts or SDPA batch shape can change
floating-point results even though the mathematical operation is unchanged.

Returned aligned tensors are disjoint row views of one batch allocation. Final
request assembly owns its output; clone explicitly if separate aligned storage
is required. This module never substitutes an eager fallback after a failure.
"""

from collections import OrderedDict
from itertools import accumulate

import torch
import torch.nn.functional as F

from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_vision import (
    _vision_cos_sin,
)

# The unchanged V4.1 rotary Triton kernel launches eight rows per grid.y
# block. CUDA's grid.y limit is 65535; packed rows can exceed it even when
# each original image is valid. Keep the original kernel and its arithmetic.
_MAX_ROPE_ROWS_PER_LAUNCH = 65535 * 8


def _packed_rotary(attention, q, k, cos, sin):
    rows = q.shape[0]
    if rows <= _MAX_ROPE_ROWS_PER_LAUNCH:
        # Preserve the exact original path, allocations and launch count for
        # all previously supported packed shapes.
        return attention._apply_rotary(q, k, cos, sin)
    packed_rotary = getattr(attention, "_apply_packed_rotary", None)
    if q.is_cuda and not torch.is_grad_enabled() and packed_rotary is not None:
        result = packed_rotary(q, k, cos, sin)
        if result is not None:
            return result
    q_parts, k_parts = [], []
    for start in range(0, rows, _MAX_ROPE_ROWS_PER_LAUNCH):
        stop = min(start + _MAX_ROPE_ROWS_PER_LAUNCH, rows)
        # Row views retain the Q/K shared storage, strides and relative offset
        # required by the original specialization. Slice positional tables by
        # the same absolute rows; never restart image positions at a boundary.
        rotated_q, rotated_k = attention._apply_rotary(
            q[start:stop], k[start:stop], cos[start:stop], sin[start:stop]
        )
        q_parts.append(rotated_q)
        k_parts.append(rotated_k)
    # Only rotary launches are partitioned. V, packed GEMMs and per-image
    # attention grouping remain untouched. Failures propagate without retry.
    return torch.cat(q_parts, dim=0), torch.cat(k_parts, dim=0)


def _packed_attention(
    q,
    k,
    v,
    grids,
    lengths,
    *,
    qk_bhsd=None,
    backend="sdpa",
    cu_seqlens=None,
    tune_dyn_cross=True,
):
    if backend == "fa4":
        if qk_bhsd is not None:
            raise ValueError("FA4 consumes native BSHD rotary output, not BHSD")
        result = _packed_fa4_attention(
            q,
            k,
            v,
            grids,
            lengths,
            cu_seqlens=cu_seqlens,
            tune_dyn_cross=tune_dyn_cross,
        )
        if result is not None:
            return result
    elif backend != "sdpa":
        raise ValueError("unknown packed vision attention backend")
    # Group by full geometry, not just token count: rotary positions already
    # differ per image, and this makes the intended attention topology explicit.
    groups = OrderedDict()
    for index, grid in enumerate(grids):
        groups.setdefault(tuple(grid), []).append(index)
    if len(groups) == 1:
        batch_size, sequence_length = len(lengths), lengths[0]
        # This produces the same contiguous [B, H, S, D] input as stacking
        # transposed image slices, with one whole-batch copy per tensor. The
        # final view also canonicalizes strides on singleton dimensions.
        tensors = [
            tensor.view(batch_size, sequence_length, *tensor.shape[1:])
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, tensor.shape[1], sequence_length, tensor.shape[2])
            for tensor in ((v,) if qk_bhsd is not None else (q, k, v))
        ]
        if qk_bhsd is not None:
            # The rotary producer wrote the exact same BHSD descriptor
            # and values that the old Q/K contiguous copies produced. Keep V,
            # SDPA/backend selection and the output/GEMM boundary unchanged.
            tensors = [*qk_bhsd, *tensors]
        attended = F.scaled_dot_product_attention(*tensors)
        return attended.transpose(1, 2).contiguous().view(q.shape[0], -1)
    if qk_bhsd is not None:
        raise ValueError("BHSD rotary inputs require one homogeneous grid group")
    q_parts, k_parts, v_parts = (tensor.split(lengths, dim=0) for tensor in (q, k, v))
    outputs = [None] * len(lengths)
    for indices in groups.values():
        # Each independent image occupies a batch axis; no concatenated token
        # axis and no mask trick can allow one image to attend to another.
        tensors = [
            torch.stack([parts[i].transpose(0, 1) for i in indices], dim=0)
            for parts in (q_parts, k_parts, v_parts)
        ]
        attended = F.scaled_dot_product_attention(*tensors)
        for row, image_index in enumerate(indices):
            outputs[image_index] = (
                attended[row].transpose(0, 1).reshape(lengths[image_index], -1)
            )
    return torch.cat(outputs, dim=0)


def prepare_fa4_cu_seqlens(grids, device):
    """Small per-batch metadata; prepare outside capture and retain with a graph."""
    if not grids or all(tuple(grid) == tuple(grids[0]) for grid in grids):
        return None
    offsets = [0, *accumulate(height * width for height, width in grids)]
    return torch.tensor(offsets, dtype=torch.int32, device=device)


def _packed_fa4_attention(
    q, k, v, grids, lengths, *, cu_seqlens=None, tune_dyn_cross=True
):
    from rtp_llm.models_py.modules.dsv41.vision_attention import (
        apply_vision_fa4,
        apply_vision_fa4_varlen,
    )

    if all(tuple(grid) == tuple(grids[0]) for grid in grids):
        tensors = [t.view(len(lengths), lengths[0], *t.shape[1:]) for t in (q, k, v)]
        attended = apply_vision_fa4(*tensors)
    else:
        if cu_seqlens is None:
            cu_seqlens = prepare_fa4_cu_seqlens(grids, q.device)
        attended = apply_vision_fa4_varlen(
            q, k, v, cu_seqlens, max(lengths), tune_dyn_cross=tune_dyn_cross
        )
    return None if attended is None else attended.reshape(q.shape[0], -1)


def _packed_patch_rows(patches):
    """Return the concatenated [N, K] patch-projection input.

    When every patch is a consecutive row slice of one shared storage with a
    uniform row stride (the preprocess direct-write buffer), reuse that
    storage and skip the cat copy. The returned width is the row stride: the
    natural K for contiguous buffers (identical to the old behavior), or the
    padded GEMM K including the zero tail for K-pad buffers. Values and
    layout match the cat of the same rows either way; mixed or foreign
    storage keeps the original cat.
    """
    rows = [part.flatten(1) for part in patches]
    first = rows[0]
    width = first.shape[1]
    stride = first.stride()
    if len(stride) != 2 or stride[1] != 1 or stride[0] < width:
        return torch.cat(rows, dim=0)
    row_stride = stride[0]
    pointer = first.untyped_storage().data_ptr()
    base = first.storage_offset()
    expected = base
    total = 0
    for row in rows:
        if (
            row.untyped_storage().data_ptr() != pointer
            or row.storage_offset() != expected
            or row.shape[1] != width
            or row.stride() != (row_stride, 1)
        ):
            return torch.cat(rows, dim=0)
        expected += row.shape[0] * row_stride
        total += row.shape[0]
    return first.as_strided((total, row_stride), (row_stride, 1), base)


def forward_packed_vit(
    vision, patches, grids, *, rope_bhsd=True, rotary=None, cu_seqlens=None
):
    """ViT stage of forward_packed: patch projection -> blocks -> final norm.

    Returns the packed hidden rows, or None for empty input. Kernels and
    their order are exactly the first half of forward_packed; the split is
    exposed for multi-stream scheduling (the DS pipeline runs the aligner
    stage of chunk k on another stream while this stage runs chunk k+1).
    """
    # The production adapter supplies prepared patches and planned grids.
    # Only derive split offsets here; do not rescan model weights or metadata
    # for every forward.
    lengths = [height * width for height, width in grids]
    if not lengths:
        return None
    backend = (
        getattr(vision.blocks[0].attn, "_attention_backend", "sdpa")
        if vision.blocks
        else "sdpa"
    )
    if backend == "fa4" and cu_seqlens is None:
        cu_seqlens = prepare_fa4_cu_seqlens(grids, patches[0].device)
    min_tokens = getattr(vision, "fa4_dyn_cross_min_tokens", 0)
    tune_dyn_cross = min_tokens == 0 or (
        min_tokens is not None and sum(lengths) >= min_tokens
    )
    use_bhsd = (
        backend == "sdpa"
        and rope_bhsd
        and all(tuple(grid) == tuple(grids[0]) for grid in grids)
    )
    if use_bhsd:
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.packed_rotary import (
            apply_packed_vision_qk_rope_bhsd,
        )
    x = vision.patch_embed(_packed_patch_rows(patches))
    if rotary is None:
        rotary = [
            _vision_cos_sin(h, w, vision.rope_dim, vision.rope_theta, str(x.device))
            for h, w in grids
        ]
    cos = torch.cat([item[0] for item in rotary], dim=0)
    sin = torch.cat([item[1] for item in rotary], dim=0)
    # Retain the selected FlashInfer path's residual lifetime/order: an MLP
    # result is consumed by the next norm, which returns the fresh BF16 sum.
    pending_mlp = None
    for block in vision.blocks:
        if pending_mlp is None:
            normed = block.norm1(x)
        else:
            x, normed = block.norm1.forward_with_residual(x, pending_mlp)
            pending_mlp = None
        # NN-gated projection entry (item 15); foreign attention classes keep
        # the shipped nn.Linear call.
        qkv_proj = getattr(block.attn, "_qkv_proj", None)
        qkv = qkv_proj(normed) if qkv_proj is not None else block.attn.wqkv(normed)
        q, k, v = [
            part.view(x.shape[0], block.attn.n_heads, block.attn.head_dim)
            for part in qkv.chunk(3, dim=-1)
        ]
        qk_bhsd = None
        if use_bhsd:
            qk_bhsd = apply_packed_vision_qk_rope_bhsd(
                q, k, cos, sin, len(lengths), lengths[0]
            )
        if qk_bhsd is None:
            q, k = _packed_rotary(block.attn, q, k, cos, sin)
            attention = _packed_attention(
                q,
                k,
                v,
                grids,
                lengths,
                backend=backend,
                cu_seqlens=cu_seqlens,
                tune_dyn_cross=tune_dyn_cross,
            )
        else:
            attention = _packed_attention(q, k, v, grids, lengths, qk_bhsd=qk_bhsd)
        out_proj = getattr(block.attn, "_out_proj", None)
        attention_output = (
            out_proj(attention) if out_proj is not None else block.attn.wo(attention)
        )
        x, normed = block.norm2.forward_with_residual(x, attention_output)
        pending_mlp = block.mlp(normed)
    if pending_mlp is None:
        x = vision.norm(x)
    else:
        _, x = vision.norm.forward_with_residual(x, pending_mlp)
    return x


def forward_packed_aligner(aligner, x, grids, *, merger_meta=None):
    """Aligner stage of forward_packed: merger pack/downsample + w1/gelu/w2.

    Returns aligned tensors in original image order. Identical kernels and
    order to the second half of forward_packed; ``x`` is the packed ViT
    output (row count must match the grids). ``merger_meta`` may carry a
    precomputed table prepared outside CUDA graph capture; eager calls build
    it from grids.
    """
    lengths = [height * width for height, width in grids]
    ratio = aligner.downsample_ratio
    from rtp_llm.models_py.modules.dsv41.vision_downsample_triton import (
        apply_vision_downsample,
    )
    from rtp_llm.models_py.modules.dsv41.vision_merger_pack_triton import (
        apply_fused_merger_pack,
    )
    from rtp_llm.models_py.modules.dsv41.vision_merger_pack_triton import (
        merger_meta as build_merger_meta,
    )
    from rtp_llm.models_py.modules.dsv41.vision_merger_pack_triton import (
        merger_output_lengths,
    )

    # Batched merger form: one w1 GEMM over the packed [M, C*ratio^2]
    # rows. The fused pack kernel is a pure copy + zero pad and is
    # bit-exact against the pad/unfold/transpose + copy chain below it;
    # the batched w1 GEMM itself changes accumulation order versus the
    # per-image GEMMs (relL2 ~3.2e-3, not byte-exact vs that form).
    output_lengths = merger_output_lengths(grids, ratio)
    merged = torch.empty(
        (sum(output_lengths), x.shape[1] * ratio * ratio),
        dtype=x.dtype,
        device=x.device,
    )
    if merger_meta is None:
        merger_meta = build_merger_meta(grids, x.device, ratio)
    if not apply_fused_merger_pack(x, merged, merger_meta, grids, ratio):
        columns = apply_vision_downsample(x, grids, ratio)
        if columns is None:
            columns = []
            for part, (height, width) in zip(x.split(lengths, dim=0), grids):
                image = part.view(height, width, -1).permute(2, 0, 1)
                image = F.pad(image, (0, -width % ratio, 0, -height % ratio))
                unfolded = F.unfold(image.unsqueeze(0), ratio, stride=ratio).squeeze(0)
                columns.append(unfolded)
        offset = 0
        for column, length in zip(columns, output_lengths):
            merged[offset : offset + length].copy_(column.transpose(0, 1))
            offset += length
    hidden = F.gelu(aligner.w1(merged))
    aligned = aligner.w2(hidden)
    return list(aligned.split(output_lengths, dim=0))


def forward_packed(
    vision,
    aligner,
    patches,
    grids,
    *,
    rope_bhsd=True,
    rotary=None,
    cu_seqlens=None,
    merger_meta=None,
):
    """Return aligned tensors in original image order, without token assembly.

    Concatenated rows share patch projection, QKV/WO, norms, and MLP GEMMs.
    FA4 uses cumulative image boundaries; SDPA groups compatible grid shapes.
    Empty input returns []; a singleton uses this same packed implementation.
    No retry after execution failure or precision tolerance is applied.

    Homogeneous SDPA inputs use the BHSD rotary writer by default.
    ``rope_bhsd=False`` is an explicit reference-path override for unit tests.
    Unsupported rotary contracts retain the original path; launch errors surface.

    The aligner uses a packed batched w1 GEMM.

    Implemented as forward_packed_vit + forward_packed_aligner (same kernels
    and order); the DS pipeline scheduler calls the two stages separately on
    different streams, which is scheduling-only and bit-exact vs this path.
    """
    x = forward_packed_vit(
        vision,
        patches,
        grids,
        rope_bhsd=rope_bhsd,
        rotary=rotary,
        cu_seqlens=cu_seqlens,
    )
    if x is None:
        return []
    return forward_packed_aligner(aligner, x, grids, merger_meta=merger_meta)
