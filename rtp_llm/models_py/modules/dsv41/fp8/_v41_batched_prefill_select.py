"""Bounded request-batched index selection for high-reuse prefill."""

from __future__ import annotations

import os
from bisect import bisect_left

import torch

from .._prefill_stream import prefill_stream_is_capturing
from ..cp import cp_swa_replay_starts


def _try_publish_with_tokens(
    shared, logits, visible, rows, bounds, target, block, count, *, reuse_preflight
):
    """Return whether publication is handled and any selected token indices."""
    from . import _v41_prefill_candidates as pool
    from . import _v41_prefill_topk as topk

    retained = shared.get("ced_candidate_rows")
    if retained is not None:
        first = bisect_left(retained, rows.start)
        if first == len(retained) or retained[first] >= rows.stop:
            return True, None
    candidates = shared["candidates"]
    cache = shared.get("prefill_candidate_mask")
    flags = (
        cache[1][rows]
        if cache is not None and cache[0] is candidates and cache[2] == block
        else None
    )
    kwargs = dict(
        out=candidates[rows],
        flags=flags,
        build_bitmap=not shared.get("prefill_sparse_candidates", False),
        token_indices=target,
        token_ends=bounds[1],
    )
    if not pool.can_select_candidates(logits, visible, block, count, **kwargs):
        return False, None
    selected = topk.try_select_tokens(
        logits, visible, target.shape[1], bounds=bounds, out=target, filter_finite=False
    )
    if selected is None:
        return False, None
    if reuse_preflight:
        # Raw token selection writes the prechecked target on the same stream.
        pool._select_candidates_prechecked(
            logits, visible, block, count, mask_tail=True, **kwargs
        )
    elif (
        pool.select_candidates(logits, visible, block, count, mask_tail=True, **kwargs)
        is None
    ):
        return False, topk.finish_tokens(logits, bounds[1], selected)
    return True, selected


def try_select_batched(
    attn,
    q_payload,
    q_sf,
    weights,
    globals_by_req,
    request_row_slices,
    positions,
    out,
    *,
    candidate_source,
    publish_candidates,
    candidate_size,
    candidate_blocks,
    req_ids=None,
):
    """Finish all request rows, or reject the layout before changing outputs.

    Group boundaries bound temporary scores; they are independent of the
    number of Python request objects. Projection arithmetic remains outside
    this helper at its original local-batch M.
    """
    if not globals_by_req or request_row_slices is None or not q_payload.is_cuda:
        return False
    shared = attn._shared_attention
    cp = getattr(attn, "_cp_ctx", None)
    if (
        cp is None
        or req_ids is None
        or cp.prefix_lengths is None
        or cp.input_lengths_global is None
    ):
        return False
    # CED has already projected weights in original-owner geometry. Its compact
    # query positions/IDs change, while these write-side KV lengths stay full.
    cache = shared.setdefault("prefill_score_bounds", {})
    counts_key = ("batch_key_counts", attn.compress_ratio)
    entry = cache.get(counts_key)
    if (
        isinstance(entry, tuple)
        and len(entry) == 3
        and entry[0] is cp.prefix_lengths
        and entry[1] is cp.input_lengths_global
    ):
        key_counts = entry[2]
    else:
        # Replacing CP tensors invalidates bounds as well as the cached counts.
        if entry is not None:
            cache.clear()
            shared.pop("prefill_sparse_plans", None)
        key_counts = (
            cp.prefix_lengths + cp.input_lengths_global
        ) // attn.compress_ratio
        key_counts = key_counts.to(torch.int32)
        cache[counts_key] = (cp.prefix_lengths, cp.input_lengths_global, key_counts)
    candidates = shared.get("candidates")
    fp8_mode = getattr(q_payload, "dtype", None) == torch.float8_e4m3fn and q_sf is None
    if (
        not fp8_mode
        and candidates is not None
        and candidate_source >= 0
        and attn.layer_id > candidate_source
    ):
        from ._v41_sparse_prefill_indexer import try_batched_sparse

        return try_batched_sparse(
            q_payload,
            q_sf,
            weights,
            globals_by_req,
            request_row_slices,
            positions,
            attn.compress_ratio,
            candidates,
            candidate_size,
            attn.index_topk,
            shared,
            out,
            req_ids=req_ids,
            key_counts=key_counts,
        )

    from . import _v41_prefill_topk as topk
    from ._indexer_score import balanced_mqa_schedule_builder
    from ._v41_grouped_prefill_score import _mask_tail_kernel, try_grouped_scores
    from .attention_v41 import _apply_prefill_candidates

    return_bf16 = False if fp8_mode else topk.supports_bf16()
    grouped = try_grouped_scores(
        q_payload,
        q_sf,
        weights,
        globals_by_req,
        request_row_slices,
        positions,
        attn.compress_ratio,
        shared,
        req_ids=req_ids,
        key_counts=key_counts,
        cp_ctx=cp,
    )
    if grouped is None:
        return False
    publishing = candidates is not None and publish_candidates
    # Grouped rows can be split or compacted by CED; use the request count.
    small_batch = len(globals_by_req) <= 4
    filtering_candidates = (
        fp8_mode
        and candidates is not None
        and not publishing
        and candidate_source >= 0
        and attn.layer_id > candidate_source
    )
    # DeepInfer's compact boundary uses the dense scorer without schedule metadata.
    compact_l20 = attn.layer_id == 20 and cp_swa_replay_starts(cp) is not None
    schedule_builder = (
        not fp8_mode
        and os.environ.get("DSV41_PREFILL_INDEXER_BALANCED_SCORE", "1") == "1"
        and not compact_l20
        and return_bf16
        and (attn.layer_id, attn.compress_ratio) in ((2, 2), (8, 2), (14, 2), (20, 1))
        and torch.cuda.get_device_capability(q_payload.device) == (10, 3)
        and not prefill_stream_is_capturing()
        and balanced_mqa_schedule_builder(cache_capability=small_batch)
    )
    score_options = {"balance_kv_tiles": True} if schedule_builder else {}
    if schedule_builder and small_batch:
        score_options["cache_schedule_capability"] = True
    if filtering_candidates and candidate_size == 8 and candidates.shape[1] > 0:
        from . import _v41_sparse_prefill_indexer as sparse_prefill_indexer
        from ._v41_sm90_fp8_prefill import score_fp8_prefill_grouped, score_fp8_prefill_sparse

        plan_cache = shared.get("prefill_sparse_plans")
        if plan_cache is None or plan_cache[0] is not candidates:
            plan_cache = [candidates, {}, 0]
            shared["prefill_sparse_plans"] = plan_cache
        plan_limit = max(
            0, int(os.environ.get("DSV41_SPARSE_PREFILL_PLAN_MAX_BYTES", 256 * 1024**2))
        )
        bounds_by_group = None
        for group, q_g, w_g, target in zip(
            grouped.layout,
            grouped.split_rows(q_payload),
            grouped.split_rows(weights),
            grouped.split_rows(out),
        ):
            rows = group.rows
            row_count = rows.stop - rows.start
            cand_rows = candidates[rows]
            count = min(attn.index_topk, group.width)
            if count != target.shape[1]:
                target = target[:, :count]
            plan = None
            if (
                cand_rows.shape[1] * candidate_size < group.width
                and cand_rows.shape[1] * candidate_size >= count
                and row_count <= sparse_prefill_indexer.MAX_CHUNK_ROWS
            ):
                pkey = (
                    "sm90_fp8_batched",
                    group.first,
                    group.stop,
                    rows.start,
                    rows.stop,
                    group.scale.numel(),
                    attn.compress_ratio,
                    candidate_size,
                    cand_rows.shape[1],
                    positions,
                    positions.stride(0),
                    req_ids,
                    key_counts,
                )
                plan = plan_cache[1].get(pkey)
                if plan is None:
                    plan = sparse_prefill_indexer.prepare_plan(
                        cand_rows,
                        positions[rows],
                        group.scale.numel(),
                        candidate_size,
                        request_ids=req_ids[rows],
                        request_key_counts=key_counts,
                        request_start=group.first,
                        request_stop=group.stop,
                        positions_ratio=attn.compress_ratio,
                        sm90=True,
                    )
                    if plan is not None and plan_cache[2] + plan.nbytes <= plan_limit:
                        plan_cache[1][pkey] = plan
                        plan_cache[2] += plan.nbytes
            if plan is not None:
                logits = score_fp8_prefill_sparse(q_g, w_g, group.payload, group.scale, plan)
                sel_buf = torch.empty((logits.shape[0], count), dtype=torch.int32, device=logits.device)
                sel = topk.try_select_tokens(
                    logits, plan.end, count, bounds=(plan.row_ks, plan.end), out=sel_buf, filter_finite=False
                )
                if sel is None:
                    _mask_tail_kernel[(logits.shape[0],)](
                        logits, plan.end, logits.shape[1], logits.stride(0), 256
                    )
                    scores, sel = logits.topk(count, dim=-1)
                    sel = torch.where(scores.isfinite(), sel, -1).int()
                    del scores
                sparse_prefill_indexer.remap(sel, plan, logits=logits, out=target)
                del logits, sel
            else:
                if bounds_by_group is None:
                    bounds_by_group = list(grouped._iter_bounds())
                idx = grouped.layout.index(group)
                _, starts, ends, zeros, visible = bounds_by_group[idx]
                logits = score_fp8_prefill_grouped(
                    q_g, w_g, group.payload, group.scale, starts, ends, group.width
                )
                _apply_prefill_candidates(
                    shared, logits, visible, rows, candidate_size, candidate_blocks, False, mask_tail=True
                )
                selected = topk.try_select_tokens(
                    logits, visible, count, bounds=(zeros, visible), out=target
                )
                if selected is None:
                    _mask_tail_kernel[(logits.shape[0],)](
                        logits, visible, logits.shape[1], logits.stride(0), 256
                    )
                    scores, selected = logits.topk(count, dim=-1)
                    selected = torch.where(scores.isfinite(), selected, -1).int()
                if selected is not target:
                    target.copy_(selected)
                del logits
        return True

    targets = iter(grouped.split_rows(out))
    # Keep the score generator directly in the loop: zip/enumerate can retain
    # its previous yielded tuple while allocating the next score chunk.
    for rows, logits, visible, bounds in grouped.groups(
        mask_tail=False, return_bf16=return_bf16, **score_options
    ):
        target = next(targets)
        count = min(attn.index_topk, logits.shape[1])
        if count != target.shape[1]:
            target = target[:, :count]
        if filtering_candidates:
            _apply_prefill_candidates(
                shared,
                logits,
                visible,
                rows,
                candidate_size,
                candidate_blocks,
                False,
                mask_tail=True,
            )
        publication_handled, selected = False, None
        if publishing:
            publication_handled, selected = _try_publish_with_tokens(
                shared,
                logits,
                visible,
                rows,
                bounds,
                target,
                candidate_size,
                candidate_blocks,
                reuse_preflight=small_batch,
            )
        if selected is None:
            selected = topk.try_select_tokens(
                logits, visible, count, bounds=bounds, out=target
            )
        use_torch_topk = selected is None
        if use_torch_topk:
            # Native selectors mask at load. Share this fill with publication
            # when the token selector requires torch.topk.
            _mask_tail_kernel[(logits.shape[0],)](
                logits, visible, logits.shape[1], logits.stride(0), 256
            )
        if publishing and not publication_handled:
            _apply_prefill_candidates(
                shared,
                logits,
                visible,
                rows,
                candidate_size,
                candidate_blocks,
                True,
                mask_tail=not use_torch_topk,
            )
        if use_torch_topk:
            scores, selected = logits.topk(count, dim=-1)
            selected = torch.where(scores.isfinite(), selected, -1).int()
        if selected is not target:
            target.copy_(selected)
        del logits
    return True
