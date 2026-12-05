"""TMA prefill for the causal, four-token-block QSA indexer layout.

The indexer emits up to 512 unique complete blocks followed by up to three tail
positions, with -1 padding. A packed membership mask lets adjacent queries
share contiguous KV tiles while retaining each query's selected set.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.qsa.membership import _write_membership

# Paged TMA prefill stays on its development capability. Widening it to
# sm_103 was measured end to end on 8xB300 EP8 (48L Qwen3.8-Flash-Next,
# DP8/EP8, identical 1,536,000-token workload, runs back to back):
#
#   stock                                      879.36 and 879.57 tok/s/GPU
#   sm_103 enabled, context ceiling 4096       856.31 tok/s/GPU  (-2.6%)
#   sm_103 enabled, context ceiling 32768      827.03 tok/s/GPU  (-5.9%)
#
# The kernel itself is 8-19x faster than the general sparse kernel in a
# single-layer microbenchmark and bit-comparable against an fp32 reference,
# so the regression is not a correctness or kernel-quality problem: paged TMA
# scans every visible position in tiles of 32 and masks the non-selected ones,
# which is O(context), while the general kernel gathers only the indexer's
# top_k. Production prefill runs at context p50 6365 / p90 9185, i.e. ~9x more
# tile iterations for the masked scan, and the microbenchmark missed this
# because its synthetic selection spread blocks uniformly over the whole
# visible range instead of following the indexer's real distribution.
#
# Keep the conservative gate until the crossover is measured against a
# captured production selection distribution. `_PAGED_TMA_CAPABILITIES` stays
# as the single place to widen, and the paged tests follow it.
_PAGED_TMA_CAPABILITIES = ((12, 0),)

# Not a correctness bound: `membership_max_words` now sizes the bitmap zeroing
# width from the context, which the tests cover at 4097/4225/8192. It is the
# measured crossover above which the masked scan stops beating the general
# kernel's top_k gather (B300, batch 2 x 221 queries: 8.0x at 4K, 5.5x at 8K,
# 2.6x at 16K, 1.4x at 32K on a uniform synthetic selection), and the
# end-to-end numbers above show that crossover arrives earlier on real
# selections. Hold it at the context the entry points already shipped with.
_PAGED_TMA_MAX_CONTEXT = 4096

# FP8 KV above 1024 positions stages its pages through `_prepare_paged_kv`,
# whose in-kernel membership width is still a literal 128 words.
_PAGED_TMA_FP8_MAX_CONTEXT = 4096


@triton.jit(do_not_specialize=["S", "WORDS"])
def _build_membership(Ids, Mask, S, WORDS, MAX_WORDS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    _write_membership(Ids, Mask, row, S, WORDS, MAX_WORDS)


@triton.jit
def _tiled_prefill(
    Q,
    K,
    V,
    Mask,
    O,
    S: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    WORDS: tl.constexpr,
    QM: tl.constexpr,
    KN: tl.constexpr,
    POSITIONS: tl.constexpr,
    QH_STRIDE: tl.constexpr,
    QS_STRIDE: tl.constexpr,
    OH_STRIDE: tl.constexpr,
    OS_STRIDE: tl.constexpr,
):
    tile = tl.cdiv(S, POSITIONS) - 1 - tl.program_id(0)
    group = tl.program_id(1)
    r = tl.arange(0, QM)
    d = tl.arange(0, D)
    c = tl.arange(0, KN)
    pos = tile * POSITIONS + r // G
    live = (r < POSITIONS * G) & (pos < S)
    h = group * G + r % G
    q = tl.load(
        Q + h[:, None] * QH_STRIDE + pos[:, None] * QS_STRIDE + d[None, :],
        live[:, None],
        other=0.0,
    )
    maximum = tl.full((QM,), -float("inf"), tl.float32)
    normalizer = tl.zeros((QM,), tl.float32)
    acc = tl.zeros((QM, D), tl.float32)
    limit = tl.minimum(S, (tile + 1) * POSITIONS)
    for t in range(tl.cdiv(limit, KN)):
        column = t * KN + c
        bits = tl.load(
            Mask + pos[:, None] * WORDS + column[None, :] // 32,
            live[:, None] & (column[None, :] < S),
            other=0,
        ).to(tl.uint32)
        selected = ((bits >> (column[None, :] % 32)) & 1) != 0
        k = K.load([t * KN, 0])
        k = tl.where(column[:, None] < S, k, 0.0)
        scores = tl.dot(q, tl.trans(k)) * (D**-0.5 * 1.4426950408889634)
        v = V.load([t * KN, 0])
        v = tl.where(column[:, None] < S, v, 0.0)
        scores = tl.where(selected, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.exp2(maximum - safe_max)
        probability = tl.exp2(scores - safe_max[:, None])
        hi = probability.to(tl.bfloat16)
        lo = (probability - hi.to(tl.float32)).to(tl.bfloat16)
        acc = acc * alpha[:, None]
        acc = tl.dot(hi, v, acc)
        acc = tl.dot(lo, v, acc)
        normalizer = normalizer * alpha + tl.sum(probability, 1)
        maximum = next_max
    output = tl.where(normalizer[:, None] > 0, acc / normalizer[:, None], 0.0)
    tl.store(
        O + h[:, None] * OH_STRIDE + pos[:, None] * OS_STRIDE + d[None, :],
        output.to(O.dtype.element_ty),
        live[:, None],
    )


def try_causal_qsa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Consume the model indexer's unique causal selection, or return None.

    The caller owns the selection provenance. Arbitrary or repeated injected
    indices must keep the general sparse kernel, which preserves multiplicity.
    Q/K/V may be views into a packed QKV projection; the returned view already
    has token-major storage so its consumer can flatten it without a copy.
    """
    if not (
        q.ndim == k.ndim == v.ndim == 4
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[0] == k.shape[0] == v.shape[0] == 1
        and k.shape == v.shape
        and k.shape[1] == 1
        and q.shape[1] in (6, 12)
        and q.shape[2] == k.shape[2]
        and 1 <= q.shape[2] <= 4096
        and q.shape[3] == k.shape[3] == 256
        and all(t.device == q.device for t in (k, v, selected))
        and all(t.stride(-1) == 1 for t in (q, k, v))
        and selected.dtype == torch.int32
        and selected.shape == (1, q.shape[2], 2051)
        and selected.is_contiguous()
        and all(t.stride(2) >= 256 and t.stride(2) % 8 == 0 for t in (k, v))
        and all(t.data_ptr() % 16 == 0 for t in (k, v))
        and torch.cuda.get_device_capability(q.device) == (12, 0)
    ):
        return None
    try:
        from rtp_llm.models_py.kernels.cuda.qsa.tma_pipeline import run_prefill
    except ImportError:
        run_prefill = None
        try:
            from triton.tools.tensor_descriptor import TensorDescriptor
        except ImportError:
            return None

    _, heads, tokens, dim = q.shape
    words = triton.cdiv(tokens, 32)
    membership = torch.empty((tokens, words), dtype=torch.int32, device=q.device)
    _build_membership[(tokens,)](
        selected,
        membership,
        tokens,
        words,
        16 if tokens <= 512 else 128,
        num_warps=4,
    )
    if run_prefill is not None:
        return run_prefill(q, k, v, membership)
    # Keep the standard Triton path for installations without Gluon.
    if tokens <= 512:
        query_tile, group_heads = (16, 12) if heads == 12 else (32, 6)
    else:
        query_tile, group_heads = 32, 4 if heads == 12 else 6
    key_tile = 32
    output = torch.empty((1, tokens, heads, dim), dtype=q.dtype, device=q.device)
    output_view = output.transpose(1, 2)
    key = TensorDescriptor(k, [tokens, dim], [k.stride(2), 1], [key_tile, dim])
    value = TensorDescriptor(v, [tokens, dim], [v.stride(2), 1], [key_tile, dim])
    positions = query_tile // group_heads
    _tiled_prefill[(triton.cdiv(tokens, positions), heads // group_heads)](
        q,
        key,
        value,
        membership,
        output_view,
        tokens,
        dim,
        group_heads,
        words,
        query_tile,
        key_tile,
        positions,
        q.stride(1),
        q.stride(2),
        output_view.stride(1),
        output_view.stride(2),
        num_warps=4,
        num_stages=1,
    )
    return output_view


def try_ragged_causal_qsa_prefill(q, k, v, selected, lengths, cu_seqlens):
    """Consume packed views with the indexer's validated request partition.

    The caller owns both selection and CU provenance. Contents are not read
    back here; unrelated or injected metadata must keep the per-request path.
    """
    if not (
        2 <= len(lengths) <= 32
        and min(lengths) > 0
        and max(lengths) <= 1024
        and q.ndim == k.ndim == v.ndim == 2
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and k.shape == v.shape == (q.shape[0], 256)
        and q.shape[1] in (6 * 256, 12 * 256)
        and sum(lengths) == q.shape[0]
        and selected.shape == (q.shape[0], 2051)
        and selected.dtype == torch.int32
        and selected.is_contiguous()
        and isinstance(cu_seqlens, torch.Tensor)
        and cu_seqlens.shape == (len(lengths) + 1,)
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.is_contiguous()
        and all(t.device == q.device for t in (k, v, selected, cu_seqlens))
        and all(t.stride(1) == 1 for t in (q, k, v))
        and all(t.stride(0) >= 256 and t.stride(0) % 8 == 0 for t in (k, v))
        and all(t.data_ptr() % 16 == 0 for t in (k, v))
        and torch.cuda.get_device_capability(q.device) == (12, 0)
    ):
        return None
    try:
        from rtp_llm.models_py.kernels.cuda.qsa.tma_ragged_pipeline import run_prefill
    except ImportError:
        return None
    tokens, width = q.shape
    q = q.view(1, tokens, width // 256, 256).transpose(1, 2)
    k = k.view(1, tokens, 1, 256).transpose(1, 2)
    v = v.view(1, tokens, 1, 256).transpose(1, 2)
    return run_prefill(q, k, v, selected, cu_seqlens, lengths)


def try_paged_causal_qsa_prefill(
    q, cache, table, selected, *, prefix, page_size, kv_head_num, kv_scale=None
):
    """Consume a prevalidated indexer selection and paged request, or return None.

    The caller validates visible indices and physical pages before writing KV.
    Prefix is its CPU plan snapshot; this helper never reads metadata back from
    the device. Arbitrary injected selections retain the general sparse path.
    """
    if not (
        isinstance(prefix, int)
        and prefix >= 0
        and q.ndim == 4
        and q.shape[0] == 1
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype == torch.bfloat16
        and q.shape[1] in (6, 12)
        and q.shape[3] == 256
        and 128 <= q.shape[2]
        and prefix + q.shape[2] <= _PAGED_TMA_MAX_CONTEXT
        and (
            cache.dtype != torch.float8_e4m3fn
            or prefix + q.shape[2] <= _PAGED_TMA_FP8_MAX_CONTEXT
        )
        and q.stride(-1) == 1
        and min(q.stride()) > 0
        and kv_head_num == 1
        and page_size == 128
        and cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and cache.ndim in (2, 5)
        and cache.shape[0] > 0
        and all(t.device == q.device for t in (cache, table, selected))
        and cache.data_ptr() % 16 == 0
        and cache.stride(0) % 256 == 0
        and cache.stride(0) >= 2 * page_size * 256
        and cache.shape[0] * (cache.stride(0) // 256) < 2**31
        and table.ndim == 2
        and table.shape[0] == 1
        and table.shape[1] >= triton.cdiv(prefix + q.shape[2], page_size)
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and selected.shape == (1, q.shape[2], 2051)
        and selected.dtype == torch.int32
        and selected.is_contiguous()
        and torch.cuda.get_device_capability(q.device) in _PAGED_TMA_CAPABILITIES
    ):
        return None
    if cache.ndim == 2:
        if cache.shape[1] < 2 * page_size * 256 or cache.stride(1) != 1:
            return None
    elif cache.shape[1:] != (2, 1, page_size, 256) or cache.stride()[1:] != (
        page_size * 256,
        page_size * 256,
        256,
        1,
    ):
        return None
    if cache.dtype == torch.float8_e4m3fn:
        if not (
            kv_scale is not None
            and kv_scale.device == q.device
            and kv_scale.dtype == torch.float32
            and kv_scale.shape == (cache.shape[0], 2, 1, page_size)
            and kv_scale.stride()[1:] == (page_size, page_size, 1)
            and kv_scale.stride(0) >= 2 * page_size
        ):
            return None
    else:
        kv_scale = None
    try:
        from rtp_llm.models_py.kernels.cuda.qsa.tma_paged_pipeline import run_prefill
    except ImportError:
        return None
    return run_prefill(q, cache, table, selected, prefix, page_size, kv_scale)


def try_ragged_paged_qsa_prefill(
    q,
    cache,
    table,
    selected,
    lengths,
    prefixes,
    cu_seqlens,
    prefixes_device,
    *,
    page_size,
    kv_head_num,
    kv_scale=None,
):
    """Consume a validated batch without copying queries or joining outputs.

    CPU snapshots bound the workspace and launch grid. Their GPU counterparts
    belong to the same preflight plan and remain dynamic during graph replay.
    """
    if not (
        2 <= len(lengths) <= 32
        and len(prefixes) == len(lengths)
        and all(isinstance(p, int) and p >= 0 for p in prefixes)
        and min(lengths) >= 128
        # A request only ever reads its own prefix plus its own queries, so the
        # eager admission bound is the largest per-request context. The replay
        # workspace still uses the partition-independent `max(prefixes) +
        # max(lengths)` upper bound (see `run_prefill`), which is why the two
        # differ: repartitioning a fixed token count can move length between
        # requests, and the captured buffers must survive that.
        and max(p + s for p, s in zip(prefixes, lengths)) <= _PAGED_TMA_MAX_CONTEXT
        # FP8 staging clears 128 membership words (4096 positions), while the
        # replay workspace sizes membership to `max(prefixes) + max(lengths)`.
        # Gate FP8 on the partition-independent bound so repartitioning tokens
        # across requests cannot expose uncleared words beyond word 127.
        and (
            cache.dtype != torch.float8_e4m3fn
            or max(prefixes) + max(lengths) <= _PAGED_TMA_FP8_MAX_CONTEXT
        )
        and q.ndim == 2
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype == torch.bfloat16
        and q.shape[0] == sum(lengths)
        and q.shape[1] in (6 * 256, 12 * 256)
        and q.stride(1) == 1
        and q.stride(0) > 0
        and isinstance(cu_seqlens, torch.Tensor)
        and cu_seqlens.shape == (len(lengths) + 1,)
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.is_contiguous()
        and isinstance(prefixes_device, torch.Tensor)
        and prefixes_device.shape == (len(lengths),)
        and prefixes_device.dtype == torch.int32
        and prefixes_device.is_contiguous()
        and kv_head_num == 1
        and page_size == 128
        and cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and cache.ndim in (2, 5)
        and cache.shape[0] > 0
        and all(
            t.device == q.device
            for t in (cache, table, selected, cu_seqlens, prefixes_device)
        )
        and cache.data_ptr() % 16 == 0
        and cache.stride(0) % 256 == 0
        and cache.stride(0) >= 2 * page_size * 256
        and cache.shape[0] * (cache.stride(0) // 256) < 2**31
        and table.ndim == 2
        and table.shape[0] == len(lengths)
        and table.shape[1]
        >= triton.cdiv(max(p + s for p, s in zip(prefixes, lengths)), page_size)
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and selected.shape == (q.shape[0], 2051)
        and selected.dtype == torch.int32
        and selected.is_contiguous()
        and torch.cuda.get_device_capability(q.device) in _PAGED_TMA_CAPABILITIES
    ):
        return None
    if cache.ndim == 2:
        if cache.shape[1] < 2 * page_size * 256 or cache.stride(1) != 1:
            return None
    elif cache.shape[1:] != (2, 1, page_size, 256) or cache.stride()[1:] != (
        page_size * 256,
        page_size * 256,
        256,
        1,
    ):
        return None
    if cache.dtype == torch.float8_e4m3fn:
        if not (
            kv_scale is not None
            and kv_scale.device == q.device
            and kv_scale.dtype == torch.float32
            and kv_scale.shape == (cache.shape[0], 2, 1, page_size)
            and kv_scale.stride()[1:] == (page_size, page_size, 1)
            and kv_scale.stride(0) >= 2 * page_size
        ):
            return None
    else:
        kv_scale = None
    try:
        from rtp_llm.models_py.kernels.cuda.qsa.tma_paged_ragged_pipeline import (
            run_prefill,
        )
    except ImportError:
        return None
    return run_prefill(
        q,
        cache,
        table,
        selected,
        cu_seqlens,
        prefixes_device,
        lengths,
        prefixes,
        page_size,
        kv_scale,
    )
