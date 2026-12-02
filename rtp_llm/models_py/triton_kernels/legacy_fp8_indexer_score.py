"""Group-128 FP8 indexer scores for the pre-MX DeepSeek cache contract.

DeepGEMM's MX-only MQA API does not accept this cache or FP32 routing weights.
FP8 values are exactly representable in BF16, so converting the dot operands
preserves their values while using FP32 accumulation. Scales and routing weights
remain FP32; there is no BF16 rounding or re-quantization of those quantities.
"""

import torch
import triton
import triton.language as tl


def is_supported(q, weights):
    return (
        q.is_cuda
        and q.dtype == torch.float8_e4m3fn
        and q.shape[-1] == 128
        and weights.dtype == torch.float32
    )


@triton.jit
def _score(
    Q,
    K,
    SCALE,
    WEIGHTS,
    START,
    END,
    TABLE,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_ROW: tl.constexpr,
    S_ROW: tl.constexpr,
    W_ROW: tl.constexpr,
    W_HEAD: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    N_PAGES: tl.constexpr,
    NEXT_N: tl.constexpr,
    PAGED: tl.constexpr,
    CLEAN: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    TABLE_ROWS: tl.constexpr = -1,
    CACHE_PAGE_STRIDE: tl.constexpr = 0,
    FIRST_VALID_PAGE: tl.constexpr = 0,
    RADIX_KEYS: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    n = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    h = tl.arange(0, BH)
    d = tl.arange(0, 128)
    q = tl.load(
        Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < H, 0.0
    ).to(tl.bfloat16)
    if PAGED:
        if TABLE_ROWS >= 0:
            request = tl.load(START + row).to(tl.int64)
            request_valid = (request >= 0) & (request < TABLE_ROWS)
        else:
            request = row // NEXT_N
            request_valid = True
        length = tl.load(END + row)
        logical_page = n // PAGE
        physical_page = tl.load(
            TABLE + request * TABLE_WIDTH + logical_page,
            request_valid & (n < N) & (n < length) & (logical_page < TABLE_WIDTH),
            -1,
        )
        valid = (
            (n < N)
            & (n < length)
            & (physical_page >= FIRST_VALID_PAGE)
            & (physical_page < N_PAGES)
        )
        # DeepGEMM's fused 132-byte pool is block-planar: each page holds
        # PAGE*128 K bytes followed by PAGE*4 scale bytes. Slot (page, off)
        # therefore reads K at page*PAGE*132 + off*128 and its FP32 scale
        # at page*PAGE*132 + PAGE*128 + off*4; both are naturally aligned
        # for the page sizes DeepGEMM accepts.
        block = physical_page.to(tl.int64) * (
            CACHE_PAGE_STRIDE if CACHE_PAGE_STRIDE else PAGE * 132
        )
        off = n % PAGE
        raw = tl.load(
            K + block[None, :] + off[None, :] * 128 + d[:, None],
            valid[None, :],
            0,
        )
        k = raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        scale_ptr = (K + block + PAGE * 128 + off * 4).to(tl.pointer_type(tl.float32))
        scale = tl.load(scale_ptr, valid, 0)
    else:
        start = tl.load(START + row)
        end = tl.load(END + row)
        valid = (n < N) & (n >= start) & (n < end)
        k = tl.load(K + n[None, :] * K_ROW + d[:, None], valid[None, :], 0.0).to(
            tl.bfloat16
        )
        scale = tl.load(SCALE + n * S_ROW, valid, 0).to(tl.float32)
    dots = tl.dot(q, k, out_dtype=tl.float32)
    weight = tl.load(WEIGHTS + row * W_ROW + h * W_HEAD, h < H, 0).to(tl.float32)
    scores = tl.sum(tl.maximum(dots, 0.0) * weight[:, None], axis=0) * scale
    if RADIX_KEYS:
        # CUDA stable radix sort groups both zeros as equal. Non-finite values
        # never reach attention, but their rank can affect the last finite key.
        bits = scores.to(tl.int32, bitcast=True)
        magnitude = bits & 0x7FFFFFFF
        bits = tl.where(magnitude == 0, 0, bits)
        # Map signed NaNs to the same extreme ranks as CUDA's float radix keys.
        bits = tl.where(magnitude > 0x7F800000, bits & -0x800000, bits)
        scores = bits.to(tl.float32, bitcast=True)
    padding = float("-inf") if CLEAN else 0.0
    tl.store(OUT + row * N + n, tl.where(valid, scores, padding), n < N)


def legacy_fp8_mqa_logits(
    q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=False, max_seqlen_k=0
):
    """Score the original FP8 K + one FP32 scale per 128-wide key format."""
    k, scales = kv
    if q.dim() != 3 or k.dim() != 2 or q.shape[-1] != k.shape[-1]:
        raise ValueError("legacy MQA expects Q[M,H,D] and K[N,D]")
    if weights.shape != q.shape[:2] or scales.numel() != k.shape[0]:
        raise ValueError("legacy MQA weight or per-key scale shape mismatch")
    if q.shape[-1] != 128:
        raise ValueError(
            "group-128 legacy MQA requires a single 128-wide quantization group"
        )
    scales = scales.reshape(-1)
    m, h, _ = q.shape
    n = k.shape[0]
    output = torch.empty((m, n), dtype=torch.float32, device=q.device)
    if m == 0 or n == 0:
        return output
    if not is_supported(q, weights):
        # Reference fallback retains full precision, including FP32 scale/weights.
        for begin in range(0, m, 16):
            end = min(m, begin + 16)
            dot = torch.einsum("mhd,nd->mhn", q[begin:end].float(), k.float())
            values = (dot.relu() * weights[begin:end].float().unsqueeze(-1)).sum(
                1
            ) * scales.float()
            columns = torch.arange(n, device=q.device)
            valid = (columns >= cu_seqlen_ks[begin:end, None]) & (
                columns < cu_seqlen_ke[begin:end, None]
            )
            output[begin:end] = values.masked_fill(~valid, -float("inf"))
        return output
    q, k = q.contiguous(), k.contiguous()
    _score[(m, triton.cdiv(n, 64))](
        q,
        k,
        scales,
        weights,
        cu_seqlen_ks.contiguous(),
        cu_seqlen_ke.contiguous(),
        cu_seqlen_ks,
        output,
        n,
        h,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        scales.stride(0),
        weights.stride(0),
        weights.stride(1),
        1,
        1,
        1,
        1,
        False,
        clean_logits,
        max(16, triton.next_power_of_2(h)),
        64,
        num_warps=4,
    )
    return output


def _packed_fp8_paged_mqa_logits(
    q, kv_cache, weights, requests, lengths, block_table, radix_keys=False
):
    """Score packed query tokens with a causal extent and page table per request."""
    rows, heads, _ = q.shape
    page_size = kv_cache.size(1)
    width = block_table.size(1) * page_size
    if not is_supported(q, weights) or kv_cache.shape[2:] != (132,):
        raise ValueError("unsupported batch-invariant MLA indexer data format")
    output = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows and width:
        _score[(rows, triton.cdiv(width, 64))](
            q,
            kv_cache,
            None,
            weights,
            requests,
            lengths,
            block_table,
            output,
            width,
            heads,
            q.stride(0),
            q.stride(1),
            132,
            1,
            weights.stride(0),
            weights.stride(1),
            page_size,
            block_table.size(1),
            kv_cache.size(0),
            1,
            True,
            True,
            max(16, triton.next_power_of_2(heads)),
            64,
            TABLE_ROWS=block_table.size(0),
            CACHE_PAGE_STRIDE=kv_cache.stride(0),
            # RTP's BlockPool reserves page zero; the generic MQA API allows it.
            FIRST_VALID_PAGE=1,
            RADIX_KEYS=radix_keys,
            num_warps=4,
        )
    return output


@triton.jit
def _compact_finite_indices(SCORES, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(SCORES + row * WIDTH + col, col < WIDTH, -float("inf"))
    valid = tl.abs(value) < float("inf")
    rank = tl.cumsum(valid.to(tl.int32)) - 1
    valid_count = tl.sum(valid.to(tl.int32), axis=0)
    tl.store(OUT + row * WIDTH + rank, col, valid)
    tl.store(OUT + row * WIDTH + col, -1, (col >= valid_count) & (col < WIDTH))


@triton.jit
def _order_selected_indices(
    SCORES,
    IDS,
    OUT,
    WIDTH: tl.constexpr,
    ID_STRIDE: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    pos = tl.load(IDS + row * ID_STRIDE + i, i < K, -1).to(tl.int32)
    value = tl.load(SCORES + row * WIDTH + pos, pos >= 0, -float("inf"))
    ordered = tl.sort(tl.where(tl.abs(value) < float("inf"), pos, WIDTH))
    tl.store(OUT + row * K + i, tl.where(ordered == WIDTH, -1, ordered), i < K)


def _stable_topk_kernel(device, count, lengths):
    # The native selector is built for SM10x and these three model top-k sizes.
    if (
        device.type != "cuda"
        or count not in (512, 1024, 2048)
        or lengths.dtype != torch.int32
        or torch.cuda.get_device_capability(device)[0] != 10
    ):
        return None
    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops
    except ImportError:
        return None
    return getattr(rtp_llm_ops, "topk_v3_tie_break", None)


def packed_fp8_paged_mqa_topk(
    q, kv_cache, weights, requests, lengths, block_table, topk
):
    """Return request-local indices in a fixed order, with -1 padding."""
    block_table = block_table.contiguous()
    requests = requests.contiguous()
    lengths = lengths.contiguous()
    capacity = block_table.size(1) * kv_cache.size(1)
    count = min(topk, capacity)
    result = torch.empty((q.size(0), count), device=q.device, dtype=torch.int32)
    if not count or not q.size(0):
        return result

    # Amortize launches for short contexts. For long contexts stay within the
    # original 32-row workspace or 2M score elements, whichever is larger.
    chunk = max(32, min(512, (1 << 21) // capacity))
    native = _stable_topk_kernel(q.device, count, lengths) if count < capacity else None
    if native is not None:
        starts = torch.zeros_like(lengths[:chunk])
        selected = torch.empty_like(result[:chunk])
    for begin in range(0, q.size(0), chunk):
        rows = slice(begin, begin + chunk)
        scores = _packed_fp8_paged_mqa_logits(
            q[rows],
            kv_cache,
            weights[rows],
            requests[rows],
            lengths[rows],
            block_table,
            radix_keys=native is not None,
        )
        nrows = scores.size(0)
        if count == capacity and count <= 2048:
            # All finite keys survive. Compact them directly in position order.
            _compact_finite_indices[(nrows,)](
                scores, result[rows], count, triton.next_power_of_2(count)
            )
            continue
        if native is not None:
            indices = selected[:nrows]
            native(scores, starts[:nrows], lengths[rows], indices, count, capacity)
        else:
            indices = scores.argsort(descending=True, stable=True)[:, :count]
        # Attention always consumes the selected finite keys in position order.
        if count <= 2048:
            _order_selected_indices[(nrows,)](
                scores,
                indices,
                result[rows],
                capacity,
                indices.stride(0),
                count,
                triton.next_power_of_2(count),
            )
        else:
            unavailable = ~torch.isfinite(scores.gather(1, indices))
            ordered = indices.masked_fill(unavailable, capacity).sort(dim=-1).values
            result[rows] = ordered.masked_fill(ordered == capacity, -1)
    return result


def legacy_fp8_paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_table, max_context_len
):
    """Paged score preserving 132-byte slots and full FP32 per-head weights."""
    if q.dim() != 4 or q.shape[-1] != 128:
        raise ValueError("legacy paged MQA expects Q[B,next_n,H,128]")
    batch, next_n, heads, _ = q.shape
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.dim() != 4
        or kv_cache.shape[2:] != (1, 132)
    ):
        raise ValueError("legacy paged MQA expects uint8 cache[pages,page_size,1,132]")
    if (
        weights.shape != (batch * next_n, heads)
        or context_lens.numel() != batch * next_n
    ):
        raise ValueError("legacy paged MQA weights or context lengths mismatch")
    q, kv_cache, block_table = (
        q.contiguous(),
        kv_cache.contiguous(),
        block_table.contiguous(),
    )
    context_lens = context_lens.reshape(-1).contiguous()
    m = batch * next_n
    output = torch.empty((m, max_context_len), dtype=torch.float32, device=q.device)
    if not m or not max_context_len:
        return output
    if not is_supported(q, weights):
        page_size = kv_cache.shape[1]
        pool_2d = kv_cache.view(kv_cache.shape[0], page_size * 132)
        for row in range(m):
            length = min(int(context_lens[row]), max_context_len)
            ids = torch.arange(length, device=q.device)
            # Same validity contract as the kernel: keep only entries whose
            # logical page fits the block table and whose physical page lies
            # in [0, pool); everything else scores 0. Filtering (never
            # clamping) also handles negative table entries and zero-width
            # tables/pools, where clamped indices would silently read the
            # last row of the pool.
            page_idx = ids // page_size
            page_idx_ok = page_idx < block_table.shape[1]
            valid = torch.zeros(length, dtype=torch.bool, device=ids.device)
            valid[page_idx_ok] = True
            pages = torch.empty(0, dtype=torch.long, device=ids.device)
            table_idx = page_idx[page_idx_ok]
            if table_idx.numel():
                pages = block_table[row // next_n, table_idx].long()
                pages_ok = (pages >= 0) & (pages < kv_cache.shape[0])
                valid[page_idx_ok] = pages_ok
                pages = pages[pages_ok]
            ids = ids[valid]
            output[row].fill_(0.0)
            if not ids.numel():
                continue
            offs = ids % page_size
            # Same block-planar decode as the kernel: [page_size*128 K |
            # page_size*4 scale] per page.
            k_columns = offs[:, None] * 128 + torch.arange(128, device=q.device)
            scale_columns = (
                page_size * 128 + offs[:, None] * 4 + torch.arange(4, device=q.device)
            )
            k = (
                pool_2d[pages[:, None], k_columns]
                .contiguous()
                .view(torch.float8_e4m3fn)
            )
            scale = (
                pool_2d[pages[:, None], scale_columns]
                .contiguous()
                .view(torch.float32)
                .reshape(-1)
            )
            scores = legacy_fp8_mqa_logits(
                q.view(m, heads, 128)[row : row + 1],
                (k, scale),
                weights[row : row + 1],
                torch.zeros(1, dtype=torch.int32, device=q.device),
                torch.full((1,), int(ids.numel()), dtype=torch.int32, device=q.device),
            )[0]
            output[row, ids] = scores
        return output
    _score[(m, triton.cdiv(max_context_len, 64))](
        q,
        kv_cache,
        context_lens,
        weights,
        context_lens,
        context_lens,
        block_table,
        output,
        max_context_len,
        heads,
        q.stride(1),
        q.stride(2),
        132,
        1,
        weights.stride(0),
        weights.stride(1),
        kv_cache.shape[1],
        block_table.shape[1],
        kv_cache.shape[0],
        next_n,
        True,
        False,
        max(16, triton.next_power_of_2(heads)),
        64,
        num_warps=4,
    )
    return output
