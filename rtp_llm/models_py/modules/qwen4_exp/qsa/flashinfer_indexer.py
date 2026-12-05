"""FlashInfer QSA selection from contiguous prefill or paged decode keys."""

import logging
import os

import torch
import torch.nn.functional as F

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import fp8_indexer_enabled
from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

_FP8_EXECUTION_LOGGED = set()


def log_fp8_indexer_execution(phase, backend):
    key = (phase, backend)
    if key in _FP8_EXECUTION_LOGGED or os.getenv("RTP_FP8_ATTN_EXECUTION_LOG") != "1":
        return
    _FP8_EXECUTION_LOGGED.add(key)
    logging.info("FP8_QSA_INDEXER_EXECUTION phase=%s backend=%s", phase, backend)


def use_flashinfer_qsa():
    backend = os.environ.get("QWEN4_QSA_BACKEND", "native")
    if backend not in ("native", "flashinfer"):
        raise ValueError("QWEN4_QSA_BACKEND must be native or flashinfer")
    return backend == "flashinfer"


def use_flashinfer_indexer():
    backend = os.environ.get("QWEN4_QSA_INDEXER_BACKEND")
    if backend is None:
        return fp8_indexer_enabled() or use_flashinfer_qsa()
    if backend not in ("native", "flashinfer"):
        raise ValueError("QWEN4_QSA_INDEXER_BACKEND must be native or flashinfer")
    return backend == "flashinfer"


def use_fused_indexer_prep():
    enabled = os.environ.get(
        "QWEN4_QSA_FUSED_INDEXER_PREP", "1" if fp8_indexer_enabled() else "0"
    )
    return enabled == "1" and use_flashinfer_indexer()


def flashinfer_fp8_bshd_tokens(tokens, heads):
    """Return the fixed BSHD compile bucket for measured single-request shapes."""
    padded = (tokens + 3) // 4 * 4
    chunk_size = os.environ.get("QWEN4_QSA_INDEXER_CHUNK_SIZE")
    if (
        heads == 8
        and padded in (4096, 16384)
        and (chunk_size is None or int(chunk_size) == 0 or int(chunk_size) >= padded)
    ):
        return padded
    return None


def flashinfer_fp8_padded_tokens(tokens, heads):
    """Use fixed BSHD compile shapes for the measured single-request buckets."""
    padded = flashinfer_fp8_bshd_tokens(tokens, heads)
    return tokens if padded is None else padded


def select_flashinfer_prefill_blocks(q, block_keys, *, real_tokens=None):
    """Run the FROST scorer and radix TopK used by qsa_select_forward.

    QWEN4_QSA_INDEXER_CHUNK_SIZE overrides query tokens per score window.
    Zero processes all queries in one window. The FP8 BSHD fast path uses
    one window for the fixed 4K and 16K buckets when no smaller override is set.
    """
    chunk_size = int(os.environ.get("QWEN4_QSA_INDEXER_CHUNK_SIZE", "4096"))
    if chunk_size < 0 or chunk_size % 4:
        raise ValueError(
            "QWEN4_QSA_INDEXER_CHUNK_SIZE must be zero or a positive multiple of 4"
        )

    setup_cutlass_import_path()
    if q.dtype == torch.float8_e4m3fn:
        tokens, heads, _ = q.shape
        real_tokens = tokens if real_tokens is None else real_tokens
        if (
            tokens == flashinfer_fp8_bshd_tokens(real_tokens, heads)
            and block_keys.shape[1] == tokens // 4
        ):
            return _select_flashinfer_fp8_bshd(q, block_keys)[:real_tokens]
        if real_tokens != tokens:
            raise ValueError("padded FP8 prefill requires a supported BSHD shape")
        return _select_flashinfer_fp8_prefill(q, block_keys, chunk_size)
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.deepseek_sparse_attention.indexer_forward import (
        indexer_forward_top_k_wrapper,
    )
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.QSA.selection import (
        _constant_weights,
    )

    tokens, heads, dim = q.shape
    padded_tokens = tokens
    if 0 < chunk_size < tokens and tokens % 4:
        # FROST requires ratio-aligned query windows. The added key is only
        # causal for a padding row, so it never changes the real selection.
        padded_tokens = (tokens + 3) // 4 * 4
        q = F.pad(q, (0, 0, 0, 0, 0, padded_tokens - tokens))
        if block_keys.shape[1] < padded_tokens // 4:
            block_keys = F.pad(block_keys, (0, 0, 0, 1))
    weights = _constant_weights(padded_tokens * heads, q.device).view(
        1, padded_tokens, heads
    )
    result = indexer_forward_top_k_wrapper(
        q.unsqueeze(0),
        block_keys.unsqueeze(2),
        weights,
        top_k=512,
        ratio=4,
        qhead_per_kv_head=heads,
        sm_scale=dim**-0.5,
        microbatch_rows=chunk_size,
        topk_indices_global=False,
        return_softmax=False,
        deterministic=True,
    )
    return result["indices"][0, :tokens]


def _select_flashinfer_fp8_bshd(q, block_keys):
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.deepseek_sparse_attention.indexer_forward import (
        indexer_forward_top_k_wrapper,
    )
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.QSA.selection import (
        _constant_weights,
        _unit_scale_blob,
    )

    tokens, heads, dim = q.shape
    weights = _constant_weights(tokens * heads, q.device).view(1, tokens, heads)
    q_scale = _unit_scale_blob((1, tokens * heads, dim // 32), q.device)
    k_scale = _unit_scale_blob((1, tokens // 4, dim // 32), q.device)
    result = indexer_forward_top_k_wrapper(
        q.unsqueeze(0),
        block_keys.unsqueeze(2),
        weights,
        top_k=512,
        ratio=4,
        qhead_per_kv_head=heads,
        sm_scale=dim**-0.5,
        microbatch_rows=0,
        topk_indices_global=False,
        return_softmax=False,
        deterministic=True,
        precision="mxfp8",
        q_scale=q_scale,
        k_scale=k_scale,
    )
    log_fp8_indexer_execution("prefill", "flashinfer_mxfp8_bshd")
    return result["indices"][0]


def _select_flashinfer_fp8_prefill(q, block_keys, chunk_size):
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.QSA.selection import (
        qsa_select_forward,
    )

    from rtp_llm.models_py.kernels.cuda.qsa.indexer_prefill_score import (
        fp8_prefill_metadata,
    )

    tokens, heads, _ = q.shape
    selected = torch.empty((tokens, 512), device=q.device, dtype=torch.int32)
    chunk_size = chunk_size or tokens
    rows_per_chunk = min(chunk_size, tokens)
    scores = torch.empty((rows_per_chunk, 512), device=q.device, dtype=torch.float32)
    candidate_buffer = torch.empty(
        (rows_per_chunk * (tokens // 4),), device=q.device, dtype=torch.float32
    )
    for start in range(0, tokens, chunk_size):
        end = min(start + chunk_size, tokens)
        cu, scale_cu, prefix, offsets, candidates = fp8_prefill_metadata(
            q.device, start, end, heads
        )
        qsa_select_forward(
            q[start:end],
            block_keys[:, : end // 4],
            cu,
            q_pos0=prefix if start else None,
            max_seqlen_q=end - start,
            cu_seqlens_q_scale_padded=scale_cu,
            block_ids_out=selected[start:end],
            scores_out=scores[: end - start],
            cand_buffer=candidate_buffer[:candidates],
            cand_batch_offsets=offsets,
        )
    log_fp8_indexer_execution("prefill", "flashinfer_mxfp8")
    return selected


def try_flashinfer_prefill_selection(q, block_keys, *, real_tokens=None):
    fp8 = q.dtype == block_keys.dtype == torch.float8_e4m3fn
    if not (
        q.is_cuda
        and (q.dtype == block_keys.dtype == torch.bfloat16 or fp8)
        and q.device == block_keys.device
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) in ((10, 0), (10, 3), (10, 7))
        and q.shape[0] == 1
        and (q.shape[2:] == (8, 128) or (fp8 and q.shape[2:] == (4, 128)))
        and block_keys.shape[1] > 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    from rtp_llm.models_py.kernels.cuda.qsa.qsa_topk_triton import expand_qsa_block_ids

    block_ids = select_flashinfer_prefill_blocks(
        q[0], block_keys, real_tokens=real_tokens
    )
    return expand_qsa_block_ids(block_ids).unsqueeze(0)


def select_flashinfer_prefix_blocks(
    q, cache, table, cu, prefixes, kv_lens, max_q, max_k
):
    """Select logical compressed block IDs from the prefix and the new pages."""
    setup_cutlass_import_path()
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.deepseek_sparse_attention.indexer_forward import (
        indexer_forward_top_k_wrapper,
    )
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.QSA.selection import (
        _constant_weights,
    )

    rows, heads, dim = q.shape
    weights = _constant_weights(rows * heads, q.device).view(rows, heads)
    return indexer_forward_top_k_wrapper(
        q,
        cache.unsqueeze(2),
        weights,
        top_k=512,
        ratio=4,
        qhead_per_kv_head=heads,
        sm_scale=dim**-0.5,
        cu_seqlens_q=cu,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        q_causal_offsets=prefixes,
        microbatch_rows=0,
        topk_indices_global=False,
        return_softmax=False,
        deterministic=True,
        block_table=table,
        kv_lens=kv_lens,
    )["indices"]


def _prepare_flashinfer_radix(rows, cols, device):
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.gated_attention_block.qsa_topk import (
        qsa_topk_decode_kernel_module,
    )

    with torch.cuda.device(device):
        topk = qsa_topk_decode_kernel_module()
        cluster, threads = topk.default_knobs_for(rows, cols)
        capacity = topk.cols_cap_for(cols, cluster, threads)
        if capacity // (cluster * threads) > topk.MAX_EPT:
            return None
        return topk, topk.compile_qsa_topk_decode(
            cols_cap=capacity,
            top_k=512,
            cluster_ctas=cluster,
            threads_per_cta=threads,
        )


def try_flashinfer_paged_scores(scores, counts, lengths, output):
    """Radix TopK for a validated FP8 paged score window."""
    from rtp_llm.models_py.kernels.cuda.qsa.qsa_topk_triton import expand_qsa_block_ids

    rows, cols = scores.shape
    setup_cutlass_import_path()
    try:
        recipe = _prepare_flashinfer_radix(rows, cols, scores.device)
    except NotImplementedError:
        return False
    if recipe is None:
        return False
    topk, topk_recipe = recipe
    block_ids = torch.empty((rows, 512), device=scores.device, dtype=torch.int32)
    stream = torch.cuda.current_stream(scores.device).cuda_stream
    topk.run_qsa_topk_decode(topk_recipe, scores, counts, block_ids, stream=stream)
    expand_qsa_block_ids(block_ids, lengths, scores, output=output)
    return True


def prepare_flashinfer_decode_selection(
    q, cache, table, *, query_len=1, prepared_query_dtype=None
):
    dtype = q.dtype if prepared_query_dtype is None else prepared_query_dtype
    fp8 = dtype == cache.dtype == torch.float8_e4m3fn
    if not (
        q.is_cuda
        and (dtype == cache.dtype == torch.bfloat16 or fp8)
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) in ((10, 0), (10, 3), (10, 7))
        and (q.shape[1:] == (8, 128) or (fp8 and q.shape[1:] == (4, 128)))
        and cache.shape[1:] == (32, 128)
        and table.stride(1) == 1
        and 1 <= query_len <= 4
    ):
        return None

    setup_cutlass_import_path()
    from flashinfer.experimental.qwen_3_5_block._cudnn_frost.gated_attention_block.kernels.qsa_score_paged import (
        compile_qsa_score_paged,
        run_qsa_score_paged,
    )

    # Page-table capacity stays fixed while visible lengths change under replay.
    rows, heads, _ = q.shape
    cols = table.shape[1] * 32
    try:
        radix = _prepare_flashinfer_radix(rows, cols, q.device)
        if radix is None:
            return None
        score_recipe = compile_qsa_score_paged(
            h_i=heads,
            s_q=query_len,
            page_size=128,
            has_block_lens=False,
            device=q.device.index,
            **({"cache_dtype": cache.dtype} if fp8 else {}),
        )
    except NotImplementedError:
        return None
    return run_qsa_score_paged, score_recipe, *radix


def try_flashinfer_decode_selection(
    q, cache, table, lengths, *, recipe=None, kv_lengths=None, phase="decode"
):
    """Select paged blocks for one query or a contiguous query window per request."""
    query_len = lengths.shape[1] if lengths.ndim == 2 else 1
    if recipe is None:
        recipe = prepare_flashinfer_decode_selection(
            q, cache, table, query_len=query_len
        )
        if recipe is None:
            return None

    from rtp_llm.models_py.kernels.cuda.qsa.qsa_topk_triton import (
        expand_qsa_block_ids,
        mask_qsa_decode_pages,
    )

    run_qsa_score_paged, score_recipe, topk, topk_recipe = recipe
    # MTP draft windows can have trailing padding. Anchor the causal window at
    # the first query and keep the actual per-query lengths for output masking.
    lengths = lengths.reshape(-1)
    if kv_lengths is None:
        kv_lengths = (
            lengths[::query_len] + (query_len - 1) if query_len > 1 else lengths
        )
    rows, _, dim = q.shape
    cols = table.shape[1] * 32
    scores = torch.empty((rows, cols), device=q.device, dtype=torch.float32)
    counts = torch.empty_like(lengths)
    block_ids = torch.empty((rows, 512), device=q.device, dtype=torch.int32)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    run_qsa_score_paged(
        score_recipe,
        q,
        cache,
        table,
        kv_lengths,
        scores,
        counts,
        None,
        top_k=512,
        scale=dim**-0.5,
        stream=stream,
    )
    # FROST treats physical page zero as valid. Mask invalid pages before TopK;
    # expansion also drops masked IDs when fewer than 512 valid blocks remain.
    mask_qsa_decode_pages(scores, table, counts, cache.shape[0], query_len=query_len)
    topk.run_qsa_topk_decode(topk_recipe, scores, counts, block_ids, stream=stream)
    if cache.dtype == torch.float8_e4m3fn:
        log_fp8_indexer_execution(phase, "flashinfer_e4m3")
    return expand_qsa_block_ids(block_ids, lengths, scores)
