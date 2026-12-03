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


def _score_config(rows, keys, device, max_tiles):
    props = torch.cuda.get_device_properties(device)
    use_fp8_dot = (props.major, props.minor) >= (8, 9)
    bn, tiles = (128, max_tiles) if keys >= 512 else (64, 4)
    # Small decode batches and short prefill continuations need parallelism
    # along K. Group tiles only when there is enough work to fill the SMs.
    if rows * triton.cdiv(keys, bn * tiles) < props.multi_processor_count:
        tiles = 1
    return bn, tiles, use_fp8_dot


@triton.jit
def _score_varlen(
    Q,
    K,
    SCALE,
    WEIGHTS,
    START,
    END,
    OUT,
    N,
    WIDTH,
    H: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_ROW: tl.constexpr,
    S_ROW: tl.constexpr,
    W_ROW: tl.constexpr,
    W_HEAD: tl.constexpr,
    COMPACT: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    K_TILES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    start = tl.load(START + row).to(tl.int64)
    end = tl.load(END + row).to(tl.int64)
    origin = start if COMPACT else 0
    chunk_start = origin + chunk_idx * (BN * K_TILES)
    chunk_end = tl.minimum(chunk_start + (BN * K_TILES), origin + WIDTH)

    # Skip chunks completely outside this row's [start, end) range; OUT is
    # pre-initialized with padding so off-diagonal varlen blocks do zero work.
    if (chunk_start >= end) or (chunk_end <= start):
        return

    h = tl.arange(0, BH)
    d = tl.arange(0, 128)
    q = tl.load(Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < H, 0.0)
    if not USE_FP8_DOT:
        q = q.to(tl.bfloat16)
    qt = tl.trans(q)  # [128, BH]
    weight = tl.load(WEIGHTS + row * W_ROW + h * W_HEAD, h < H, 0.0).to(tl.float32)

    eff_start = tl.maximum(chunk_start, (start // BN) * BN)
    eff_end = tl.minimum(chunk_end, tl.minimum(end, N))
    for k_base in range(eff_start, eff_end, BN):
        n = k_base + tl.arange(0, BN)
        valid = (n >= tl.maximum(start, 0)) & (n < eff_end)
        # Coalesced [BN, 128] K load; K @ Q^T -> [BN, BH] enables warp-local
        # axis=1 reduction instead of cross-warp shared-memory reduction.
        k = tl.load(K + n[:, None] * K_ROW + d[None, :], valid[:, None], 0.0)
        if not USE_FP8_DOT:
            k = k.to(tl.bfloat16)
        scale = tl.load(SCALE + n * S_ROW, valid, 0.0).to(tl.float32)
        dots = tl.dot(k, qt, out_dtype=tl.float32)
        scores = tl.sum(tl.maximum(dots, 0.0) * weight[None, :], axis=1) * scale
        tl.store(OUT + row * WIDTH + (n - origin), scores, valid)


@triton.jit
def _score_paged(
    Q,
    K,
    WEIGHTS,
    END,
    TABLE,
    OUT,
    N,
    H: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    W_ROW: tl.constexpr,
    W_HEAD: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    N_PAGES: tl.constexpr,
    NEXT_N: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    K_TILES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    chunk_start = chunk_idx * (BN * K_TILES)

    length = tl.load(END + row).to(tl.int64)
    if chunk_start >= length:
        return

    h = tl.arange(0, BH)
    d = tl.arange(0, 128)
    q = tl.load(Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < H, 0.0)
    if not USE_FP8_DOT:
        q = q.to(tl.bfloat16)
    qt = tl.trans(q)  # [128, BH]
    weight = tl.load(WEIGHTS + row * W_ROW + h * W_HEAD, h < H, 0.0).to(tl.float32)

    eff_end = tl.minimum(chunk_start + (BN * K_TILES), tl.minimum(length, N))
    for k_base in range(chunk_start, eff_end, BN):
        n = k_base + tl.arange(0, BN)
        logical_page = n // PAGE
        physical_page = tl.load(
            TABLE + (row // NEXT_N) * TABLE_WIDTH + logical_page,
            (n < N) & (n < length) & (logical_page < TABLE_WIDTH),
            -1,
        )
        valid = (
            (n < N) & (n < length) & (physical_page >= 0) & (physical_page < N_PAGES)
        )
        # DeepGEMM's fused 132-byte pool is block-planar: each page holds
        # PAGE*128 K bytes followed by PAGE*4 scale bytes.
        block = physical_page.to(tl.int64) * (PAGE * 132)
        off = n % PAGE
        raw = tl.load(
            K + block[:, None] + off[:, None] * 128 + d[None, :],
            valid[:, None],
            0,
        )
        k = raw.to(tl.float8e4nv, bitcast=True)
        if not USE_FP8_DOT:
            k = k.to(tl.bfloat16)
        scale_ptr = (K + block + PAGE * 128 + off * 4).to(tl.pointer_type(tl.float32))
        scale = tl.load(scale_ptr, valid, 0.0)
        dots = tl.dot(k, qt, out_dtype=tl.float32)
        scores = tl.sum(tl.maximum(dots, 0.0) * weight[None, :], axis=1) * scale
        tl.store(OUT + row * N + n, tl.where(valid, scores, 0.0), n < N)


def legacy_fp8_mqa_logits(
    q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=False, max_seqlen_k=0
):
    """Score group-128 keys. A positive max_seqlen_k makes output columns row-relative."""
    if max_seqlen_k < 0 or (max_seqlen_k and clean_logits):
        raise ValueError(
            "max_seqlen_k must be nonnegative and requires clean_logits=False when positive"
        )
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
    width = max_seqlen_k or n
    if m == 0 or n == 0:
        return torch.zeros((m, width), dtype=torch.float32, device=q.device)
    padding = -float("inf") if clean_logits else 0.0
    if not is_supported(q, weights):
        output = torch.empty((m, width), dtype=torch.float32, device=q.device)
        columns = torch.arange(width, device=q.device)
        # The full-width reference has historically masked unused columns with -inf.
        reference_padding = padding if max_seqlen_k else -float("inf")
        # Reference fallback retains full precision, including FP32 scale/weights.
        for begin in range(0, m, 16):
            end = min(m, begin + 16)
            starts = cu_seqlen_ks[begin:end, None]
            if max_seqlen_k:
                positions = columns + starts
                indices = positions.clamp(0, n - 1)
                keys = k.index_select(0, indices.flatten()).reshape(
                    end - begin, width, 128
                )
                key_scales = scales[indices]
            else:
                positions, keys, key_scales = columns, k, scales
            dot = q[begin:end].float() @ keys.float().transpose(-1, -2)
            values = (dot.relu() * weights[begin:end].float().unsqueeze(-1)).sum(1)
            valid = (positions >= starts.clamp_min(0)) & (
                positions < cu_seqlen_ke[begin:end, None].clamp_max(n)
            )
            output[begin:end] = (values * key_scales.float()).masked_fill(
                ~valid, reference_padding
            )
        return output
    output = torch.full((m, width), padding, dtype=torch.float32, device=q.device)
    q, k = q.contiguous(), k.contiguous()
    bn, k_tiles, use_fp8_dot = _score_config(m, width, q.device, 32)
    _score_varlen[(m, triton.cdiv(width, bn * k_tiles))](
        q,
        k,
        scales,
        weights,
        cu_seqlen_ks.contiguous(),
        cu_seqlen_ke.contiguous(),
        output,
        n,
        width,
        h,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        scales.stride(0),
        weights.stride(0),
        weights.stride(1),
        bool(max_seqlen_k),
        use_fp8_dot,
        max(16, triton.next_power_of_2(h)),
        bn,
        k_tiles,
        num_warps=4,
        num_stages=3,
    )
    return output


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
    if not m or not max_context_len:
        return torch.empty((m, max_context_len), dtype=torch.float32, device=q.device)
    if not is_supported(q, weights):
        output = torch.empty((m, max_context_len), dtype=torch.float32, device=q.device)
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
    output = torch.zeros((m, max_context_len), dtype=torch.float32, device=q.device)
    bn, k_tiles, use_fp8_dot = _score_config(m, max_context_len, q.device, 16)
    _score_paged[(m, triton.cdiv(max_context_len, bn * k_tiles))](
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        output,
        max_context_len,
        heads,
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        kv_cache.shape[1],
        block_table.shape[1],
        kv_cache.shape[0],
        next_n,
        use_fp8_dot,
        max(16, triton.next_power_of_2(heads)),
        bn,
        k_tiles,
        num_warps=4,
        num_stages=3,
    )
    return output
