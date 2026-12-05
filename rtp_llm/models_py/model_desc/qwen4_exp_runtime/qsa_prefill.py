"""QSA prefill planning and writes; the context owns undo."""

from __future__ import annotations

import math
from typing import Any

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
    _MAX_SCORE_WORKSPACE_BYTES,
    apply_partial_rope,
    build_qsa_rope_from_logical_positions,
)

from .qsa_cache_views import (
    _block_table,
    _same_tensor_metadata,
    _typed_2d_pool,
    qsa_strict_validation_enabled,
)
from .qsa_selection import select_qsa_paged_tokens
from .qsa_step_plan import get_cold_step_plan
from .step_metadata import cached_step_value, tensor_signature


def write_prefill_indexer_cache(
    self,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
) -> tuple[list[int], torch.Tensor, torch.Tensor, dict]:
    """Write one ragged prefill projection to both side pools.

    This path requires zero prefixes. Page-aligned prefix reuse uses
    select_prefix_reuse_prefill_tokens and its paged writer instead.
    """
    token_count = int(raw_keys.shape[0]) if raw_keys.dim() == 2 else -1
    if token_count < 0:
        raise RuntimeError(
            f"qwen4_exp QSA raw keys must be rank-2, got {tuple(raw_keys.shape)}"
        )
    step = get_cold_step_plan(
        self,
        indexer=indexer,
        token_count=token_count,
        device=raw_keys.device,
        rope_config=rope_config,
        rope_dtype=raw_keys.dtype,
    )
    lengths = step.lengths
    head_dim = step.head_dim
    ratio = step.ratio
    if int(raw_keys.shape[1]) != head_dim:
        raise RuntimeError(
            f"qwen4_exp QSA raw key width is {raw_keys.shape[1]}, expected {head_dim}"
        )

    kv_tokens_per_block = step.kv_tokens_per_block
    kv_pool = _typed_2d_pool(
        self.indexer_kv_cache,
        tag=INDEXER_KV_TAG,
        storage_dtype=torch.uint8,
        payload_dtype=torch.bfloat16,
        entries=step.kv_entries_per_block,
        width=head_dim,
    )
    state_pool = _typed_2d_pool(
        self.indexer_state_cache,
        tag=INDEXER_STATE_TAG,
        storage_dtype=torch.float32,
        payload_dtype=torch.float32,
        entries=2 * ratio,
        width=head_dim,
    )
    if kv_pool.device != raw_keys.device or state_pool.device != raw_keys.device:
        raise RuntimeError("qwen4_exp QSA side pools and raw keys must share a device")

    batch_size = step.batch_size
    kv_table = _block_table(
        self.indexer_kv_inputs,
        "kv_cache_kernel_block_id_device",
        tag=INDEXER_KV_TAG,
        batch_size=batch_size,
        device=raw_keys.device,
    )
    state_table = _block_table(
        self.indexer_state_inputs,
        "kv_cache_block_id_device",
        tag=INDEXER_STATE_TAG,
        batch_size=batch_size,
        device=raw_keys.device,
    )
    cu_seqlens = self.main_inputs.cu_seqlens_device
    if (
        cu_seqlens.dim() != 1
        or cu_seqlens.dtype != torch.int32
        or int(cu_seqlens.numel()) != batch_size + 1
        or cu_seqlens.device != raw_keys.device
    ):
        raise RuntimeError("qwen4_exp QSA requires device int32 cu_seqlens [B + 1]")

    def check_cu_partition():
        if step.cu_checked:
            return
        expected_cu = torch.tensor(
            [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
            dtype=torch.int32,
            device=raw_keys.device,
        )
        if not bool(torch.equal(cu_seqlens, expected_cu)):
            raise RuntimeError("qwen4_exp QSA cu_seqlens do not match input_lengths")

    defer_cu = (
        ratio == 4
        and int(self.indexer_state_cache.seq_size_per_block) == kv_tokens_per_block
        and raw_keys.is_cuda
        and not self.main_inputs.is_s_padded
    )
    if not defer_cu:
        check_cu_partition()

    rope_cos, rope_sin = step.rope_table_cos, step.rope_table_sin
    start_positions = step.prefixes_i64
    position_state = self.positions(ratio)

    if position_state is not None:
        from rtp_llm.models_py.modules.qwen4_exp.qsa.validation import DeviceChecks

        checks = DeviceChecks()
        if position_state.add_checks(checks):
            # Cold prefill can validate other tables using CPU mirrors. Only
            # this new tag needs a device verdict, shared by all QSA layers.
            checks.verify()
        position_state.stage()

    # The fused prefill writer requires allocated pages for every request.
    # Fake/warmup batches use the transactional writer's row-level padding mask.
    if defer_cu:
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
            _writer_geometry_fingerprint,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill import (
            write_zero_prefix_prefill,
        )

        if self._side_cache_undo is not None:
            raise RuntimeError("qwen4_exp QSA side-cache transaction is already active")
        try:
            preflight_set = step.zero_prefix_preflight_keys
        except AttributeError:
            preflight_set = None
        preflight_key = (
            (
                _writer_geometry_fingerprint(cu_seqlens),
                _writer_geometry_fingerprint(state_table),
                _writer_geometry_fingerprint(kv_table),
                int(state_pool.shape[0]),
                int(kv_pool.shape[0]),
                int(kv_tokens_per_block),
            )
            if type(preflight_set) is set
            else None
        )
        try:
            fused_result = write_zero_prefix_prefill(
                raw_keys,
                cu_seqlens,
                lengths,
                rope_cos,
                rope_sin,
                indexer.k_norm_gamma,
                kv_pool,
                kv_table,
                state_pool,
                state_table,
                page_size=kv_tokens_per_block,
                norm_eps=float(indexer.norm_eps),
                emit_dense_keys=True,
                host_cu_seqlens=(
                    getattr(self.main_inputs, "cu_seqlens", None)
                    if not self.main_inputs.is_cuda_graph
                    else None
                ),
                host_kv_table=(
                    getattr(self.indexer_kv_inputs, "kv_cache_kernel_block_id", None)
                    if not self.main_inputs.is_cuda_graph
                    else None
                ),
                host_state_table=(
                    getattr(self.indexer_state_inputs, "kv_cache_block_id", None)
                    if not self.main_inputs.is_cuda_graph
                    else None
                ),
                **(
                    {"skip_preflight": True}
                    if preflight_key is not None and preflight_key in preflight_set
                    else {}
                ),
            )
        except ValueError:
            # Preserve the runtime's CU diagnostic; error-only checking
            # happens before either side pool was mutated by the writer.
            if defer_cu:
                check_cu_partition()
            raise
        if fused_result is not None:
            if preflight_key is not None:
                preflight_set.add(preflight_key)
            object.__setattr__(self, "_side_cache_undo", fused_result.pop("undo"))
            return lengths, rope_cos, rope_sin, fused_result

    # Unsupported geometry or aliased pages returned without a mutation.
    # The fallback writer still needs the ordinary partition preflight.
    if defer_cu:
        check_cu_partition()
    result = self._write_indexer_cache_transactional(
        raw_keys,
        cu_seqlens,
        start_positions,
        rope_cos,
        rope_sin,
        indexer.k_norm_gamma,
        kv_pool,
        kv_table,
        state_pool,
        state_table,
        ratio=ratio,
        kv_tokens_per_block=kv_tokens_per_block,
        state_tokens_per_block=int(self.indexer_state_cache.seq_size_per_block),
        norm_eps=float(indexer.norm_eps),
        geometry=step.writer_geometry,
    )
    return lengths, rope_cos, rope_sin, result


def select_draft_graph_tokens(
    self,
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
    raw_query: bool = False,
) -> torch.Tensor:
    """Capture a fixed-capacity draft plan; replay validates host mirrors."""
    from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
        qsa_paged_indexer_score,
    )
    from rtp_llm.models_py.model_desc.qwen4_exp_runtime.draft_prefill_graph import (
        draft_graph_lanes,
        draft_graph_rows,
    )
    from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_decode import (
        write_draft_window_with_undo_,
    )

    inputs = self.main_inputs
    if (
        not self.is_mtp_draft
        or not inputs.is_cuda_graph
        or not inputs.is_prefill
        or inputs.is_target_verify
    ):
        raise RuntimeError(
            "QSA draft graph requires an explicit MTP draft prefill context"
        )
    if int(indexer.compress_ratio) != 4 or int(indexer.head_dim) != 128:
        raise RuntimeError("QSA draft graph requires ratio 4 and head dimension 128")
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or raw_keys.dtype != q.dtype
        or raw_keys.device != q.device
    ):
        raise RuntimeError("QSA draft graph requires device-local BF16 projections")
    tokens, heads, dim = q.shape
    batch = inputs.input_lengths_device.numel()
    lanes = draft_graph_lanes(inputs, tokens)
    if tuple(raw_keys.shape) != (tokens, dim):
        raise RuntimeError("QSA draft graph raw-key projection capacity changed")
    for tagged in (
        self.main_inputs,
        self.indexer_kv_inputs,
        self.indexer_state_inputs,
    ):
        if (
            not tagged.is_cuda_graph
            or not tagged.is_prefill
            or tagged.is_target_verify
            or tagged.context_parallel_info is not None
            or tagged.cache_store_inputs is not None
        ):
            raise RuntimeError("QSA draft graph cache-region modes disagree")
        for name in (
            "input_lengths_device",
            "prefix_lengths_device",
            "cu_seqlens_device",
        ):
            if not _same_tensor_metadata(getattr(inputs, name), getattr(tagged, name)):
                raise RuntimeError("QSA draft graph cache-region metadata disagree")
    page_size = int(self.indexer_kv_cache.seq_size_per_block)
    if (
        page_size not in (64, 128)
        or self.indexer_state_cache.seq_size_per_block != page_size
    ):
        raise RuntimeError("QSA draft graph requires matching 64/128-token side pages")
    entries_per_page = page_size // 4
    kv_pool = _typed_2d_pool(
        self.indexer_kv_cache,
        tag=INDEXER_KV_TAG,
        storage_dtype=torch.uint8,
        payload_dtype=torch.bfloat16,
        entries=entries_per_page,
        width=128,
    )
    state_pool = _typed_2d_pool(
        self.indexer_state_cache,
        tag=INDEXER_STATE_TAG,
        storage_dtype=torch.float32,
        payload_dtype=torch.float32,
        entries=8,
        width=128,
    )
    kv_table = _block_table(
        self.indexer_kv_inputs,
        "kv_cache_kernel_block_id_device",
        tag=INDEXER_KV_TAG,
        batch_size=batch,
        device=q.device,
    )
    state_table = _block_table(
        self.indexer_state_inputs,
        "kv_cache_block_id_device",
        tag=INDEXER_STATE_TAG,
        batch_size=batch,
        device=q.device,
    )
    from rtp_llm.models_py.modules.qwen4_exp.qsa.draft_prepare import (
        try_prepare,
        try_prepare_metadata,
    )

    get_frequency = getattr(indexer, "rope_inv_freq", None)
    frequency = get_frequency(rope_config) if callable(get_frequency) else None
    inverse = None
    metadata = try_prepare_metadata(
        q,
        inputs.input_lengths_device,
        inputs.prefix_lengths_device,
        inputs.cu_seqlens_device,
        frequency,
        rope_config=rope_config,
        q_gamma=indexer.q_norm_gamma if raw_query else None,
        norm_eps=indexer.norm_eps,
    )
    if metadata is not None:
        padded, block_cos, block_sin, weights, compressed_lengths, visible = metadata
        prepared = metadata
    else:
        if raw_query:
            from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
                exact_head_rms_norm,
            )

            q = exact_head_rms_norm(q, indexer.q_norm_gamma, indexer.norm_eps)
        sources, inverse, valid, positions, visible = draft_graph_rows(inputs, tokens)
        prepared = try_prepare(
            q, positions, sources, visible, frequency, rope_config=rope_config
        )
        if prepared is not None:
            padded, block_cos, block_sin, weights, compressed_lengths = prepared
    if prepared is None:
        cos, sin = build_qsa_rope_from_logical_positions(
            positions,
            rope_config,
            token_count=tokens,
            dtype=q.dtype,
            device=q.device,
            inv_freq=frequency,
        )
        block_starts = positions - positions.remainder(4)
        block_cos, block_sin = build_qsa_rope_from_logical_positions(
            block_starts,
            rope_config,
            token_count=tokens,
            dtype=q.dtype,
            device=q.device,
            inv_freq=frequency,
        )
    if self._side_cache_undo is not None:
        raise RuntimeError("QSA draft graph side-cache transaction is already active")
    undo = write_draft_window_with_undo_(
        raw_keys,
        inputs.cu_seqlens_device,
        inputs.prefix_lengths_device,
        inputs.input_lengths_device,
        block_cos,
        block_sin,
        indexer.k_norm_gamma,
        kv_pool,
        kv_table,
        state_pool,
        state_table,
        norm_eps=float(indexer.norm_eps),
    )
    object.__setattr__(self, "_side_cache_undo", undo)
    if prepared is None:
        rotated = apply_partial_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
        padded = rotated.index_select(0, sources).reshape(batch, lanes, heads, dim)
        weights = torch.full(
            (batch * lanes, heads),
            1.0 / math.sqrt(dim),
            device=q.device,
            dtype=torch.float32,
        )
        compressed_lengths = visible // 4
    logits = qsa_paged_indexer_score(
        padded.contiguous(),
        weights,
        kv_pool.flatten(0, 1),
        kv_table,
        compressed_lengths,
        block_size=entries_per_page,
        max_ctx_len=int(kv_table.shape[1]) * entries_per_page,
        validate_block_table=False,
    )
    from rtp_llm.models_py.kernels.cuda.qsa.cub_topk import try_cub_draft_qsa_tokens

    if int(indexer.token_budget) == 2048:
        packed = try_cub_draft_qsa_tokens(
            logits,
            visible.reshape(-1),
            inputs.input_lengths_device,
            inputs.cu_seqlens_device,
        )
        if packed is not None:
            return packed
    selected = select_qsa_paged_tokens(
        logits,
        visible.reshape(-1),
        compress_ratio=4,
        token_budget=int(indexer.token_budget),
        validate_lengths=False,
        scores_are_masked=True,
        compressed_lengths=compressed_lengths,
    )
    from rtp_llm.models_py.kernels.cuda.qsa.draft_layout_triton import (
        try_restore_selection,
    )

    if inverse is None:
        _, inverse, valid, _, _ = draft_graph_rows(inputs, tokens)
    restored = try_restore_selection(selected, inverse, valid)
    if restored is not None:
        return restored
    packed = selected.index_select(0, inverse)
    return torch.where(valid.unsqueeze(1), packed, -1)


def select_draft_incremental_prefill_tokens(
    self,
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
) -> torch.Tensor:
    return self._incremental_prefill_selection(
        q, raw_keys, indexer=indexer, rope_config=rope_config, draft=True
    )


def select_prefix_reuse_prefill_tokens(
    self,
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
    raw_query: bool = False,
) -> torch.Tensor:
    """Selection for a page-aligned prefix-reuse target prefill.

    ``raw_query=True`` hands over an un-normed projection; the fused
    preparation writer then owns the gemma norm, and this path applies the
    exact model-level norm inline whenever that writer declines.
    """
    return self._incremental_prefill_selection(
        q,
        raw_keys,
        indexer=indexer,
        rope_config=rope_config,
        draft=False,
        raw_query=raw_query,
    )


def select_draft_prefix_reuse_prefill_tokens(
    self,
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
) -> torch.Tensor:
    """Serve a draft-model prefix hit before bounded MTP continuation.

    MTP hands this prefill to the draft model with local cu_kv coordinates,
    while prefix_lengths and the paged cache tables still describe the
    absolute target cache rows. QSA must score/write by the latter, then
    subsequent accepted-token commits use bounded draft incremental mode.
    """
    return self._incremental_prefill_selection(
        q,
        raw_keys,
        indexer=indexer,
        rope_config=rope_config,
        draft=False,
        draft_prefix_reuse=True,
    )


def _incremental_prefill_selection(
    self,
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
    draft: bool,
    draft_prefix_reuse: bool = False,
    raw_query: bool = False,
) -> torch.Tensor:
    """Shared paged selection for incremental prefill builds.

    ``draft=True`` serves the post-rejection MTP draft commit (shifted
    positions, at most ``ratio`` new tokens per row).  ``draft=False``
    serves a page-aligned prefix-reuse target prefill: the writer seals the
    request's completed blocks into both side pools first, so one paged
    score covers the reused prefix blocks and the new blocks uniformly and
    the emitted token ids are absolute KV positions.

    The per-step constants (selection padding map, packed valid rows, score
    weights and the int32 length/prefix mirrors) come from the frozen step
    plan inside ``plan``; the legacy inline rebuilds remain as the fallback
    for plans assembled without one.

    ``raw_query=True`` (target prefix reuse only) hands over an un-normed
    ``q``: the fused preparation writer then owns the gemma norm, and a
    decline falls back to the exact model-level norm plus the legacy
    staged-vectorized path.
    """
    label = "draft incremental prefill" if draft else "prefix-reuse prefill"

    token_count = int(raw_keys.shape[0]) if raw_keys.dim() == 2 else -1
    plan = self._draft_incremental_prefill_geometry(
        indexer=indexer,
        token_count=token_count,
        device=raw_keys.device,
        rope_config=rope_config,
        draft=draft,
        draft_prefix_reuse=draft_prefix_reuse,
    )
    step = plan.step
    head_num = int(plan.head_num)
    head_dim = int(plan.head_dim)
    if q.dim() != 3 or tuple(q.shape) != (token_count, head_num, head_dim):
        raise RuntimeError(
            f"qwen4_exp QSA {label} q must be packed "
            f"[{token_count}, {head_num}, {head_dim}], got {tuple(q.shape)}"
        )
    if raw_keys.dim() != 2 or tuple(raw_keys.shape) != (token_count, head_dim):
        raise RuntimeError(
            f"qwen4_exp QSA {label} raw keys must be packed "
            f"[{token_count}, {head_dim}], got {tuple(raw_keys.shape)}"
        )
    if q.dtype != torch.bfloat16 or raw_keys.dtype != torch.bfloat16:
        raise RuntimeError(
            f"qwen4_exp QSA {label} currently requires " "BF16 q/raw keys"
        )
    if q.device != raw_keys.device:
        raise RuntimeError(f"qwen4_exp QSA {label} q/raw keys must share " "a device")
    if not q.is_cuda:
        raise RuntimeError(
            f"qwen4_exp QSA {label} paged scoring requires " "CUDA tensors"
        )
    position_state = self.positions(int(plan.ratio))
    if position_state is not None:
        position_state.stage()
    fused = None
    if (
        raw_query
        and not draft
        and not draft_prefix_reuse
        and step is not None
        and step.prefix_reuse_fused_supported
        and step.selection_valid_rows is not None
        and step.padded_score_weights is not None
        and plan.batch_size * max(plan.lengths) * int(plan.max_ctx_len) * 4
        <= _MAX_SCORE_WORKSPACE_BYTES
        and not qsa_strict_validation_enabled()
    ):
        # The frozen step plan carries every table the fused preparation
        # writer consumes. Strict validation keeps the legacy staged writer
        # with its per-check host diagnostics.
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill import (
            write_prefix_reuse_prefill,
        )

        if self._side_cache_undo is not None:
            raise RuntimeError("qwen4_exp QSA side-cache transaction is already active")
        fused = write_prefix_reuse_prefill(
            q,
            raw_keys,
            plan.cu_seqlens,
            step.prefixes_i32,
            plan.lengths,
            step.prefix_values,
            plan.current_cos,
            plan.current_sin,
            plan.rope_cos,
            plan.rope_sin,
            indexer.q_norm_gamma,
            indexer.k_norm_gamma,
            plan.kv_pool,
            plan.kv_table,
            plan.state_pool,
            plan.state_table,
            kv_tokens_per_block=int(plan.kv_tokens_per_block),
            state_tokens_per_block=int(plan.state_tokens_per_block),
            norm_eps=float(indexer.norm_eps),
            trusted_geometry=True,
        )
    if fused is None and raw_query:
        # The fused writer declined this geometry: apply the model-level norm
        # here so the staged writer sees exactly the query it would have.
        from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
            exact_head_rms_norm,
        )

        q = exact_head_rms_norm(q, indexer.q_norm_gamma, indexer.norm_eps)

    from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
        qsa_paged_indexer_score,
    )

    if fused is not None:
        object.__setattr__(self, "_side_cache_undo", fused["undo"])
        # The fused kernel already emitted the padded, rotated, normed query.
        padded_q = fused["padded_q"]
        valid_rows_map = step.selection_valid_rows
        padded_weights = step.padded_score_weights
    else:
        triton_draft_window = (
            draft
            and max(plan.lengths) <= 4
            and int(plan.ratio) == 4
            and int(plan.head_dim) == 128
            and int(plan.kv_tokens_per_block) in (64, 128)
            and int(plan.state_tokens_per_block) == int(plan.kv_tokens_per_block)
        )
        if triton_draft_window:
            from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_decode import (
                write_draft_window_with_undo_,
            )

            if self._side_cache_undo is not None:
                raise RuntimeError(
                    "qwen4_exp QSA side-cache transaction is already active"
                )
            undo = write_draft_window_with_undo_(
                raw_keys,
                plan.cu_seqlens,
                (
                    step.prefixes_i32
                    if step is not None
                    else plan.prefixes.to(torch.int32).contiguous()
                ),
                (
                    step.input_lengths_i32
                    if step is not None
                    else self.main_inputs.input_lengths.to(
                        device=raw_keys.device, dtype=torch.int32
                    ).contiguous()
                ),
                plan.rope_cos,
                plan.rope_sin,
                indexer.k_norm_gamma,
                plan.kv_pool,
                plan.kv_table,
                plan.state_pool,
                plan.state_table,
                norm_eps=float(indexer.norm_eps),
            )
            object.__setattr__(self, "_side_cache_undo", undo)
        elif draft or not _try_prefix_prefill_write(self, plan, raw_keys, indexer):
            self._write_indexer_cache_transactional(
                raw_keys,
                plan.cu_seqlens,
                plan.prefixes,
                plan.rope_cos,
                plan.rope_sin,
                indexer.k_norm_gamma,
                plan.kv_pool,
                plan.kv_table,
                plan.state_pool,
                plan.state_table,
                ratio=int(plan.ratio),
                kv_tokens_per_block=int(plan.kv_tokens_per_block),
                state_tokens_per_block=int(plan.state_tokens_per_block),
                norm_eps=float(indexer.norm_eps),
                rope_is_token_aligned=True,
                geometry=None if plan.step is None else plan.step.writer_geometry,
            )

        rotated_q = apply_partial_rope(
            q,
            plan.current_cos.unsqueeze(1),
            plan.current_sin.unsqueeze(1),
        )

        # The draft has at most one compression group's worth of rows per
        # request. Pad only that short dimension so all requests share one
        # paged-score launch and one top-k selection. Invalid rows have zero
        # visible context and are removed before returning packed token IDs.
        if not draft:
            score_weights = torch.full(
                (token_count, head_num),
                1.0 / math.sqrt(head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            return _select_prefix_prefill_chunks(rotated_q, score_weights, plan)
        lengths = plan.lengths
        batch_size = len(lengths)
        max_rows = max(lengths)
        if step is not None and step.selection_row_map is not None:
            # Frozen per-step constants: the row map, the packed valid rows
            # and the padded score weights were built once for the whole step.
            row_map = step.selection_row_map
            valid_rows_map = step.selection_valid_rows
            padded_weights = step.padded_score_weights
        else:
            offsets = []
            valid_rows = []
            offset = 0
            for request_idx, length in enumerate(lengths):
                offsets.extend(offset + min(row, length - 1) for row in range(max_rows))
                valid_rows.extend(request_idx * max_rows + row for row in range(length))
                offset += length
            row_map = torch.tensor(offsets, dtype=torch.int64, device=q.device)
            valid_rows_map = torch.tensor(valid_rows, dtype=torch.int64, device=q.device)
            score_weights = torch.full(
                (token_count, head_num),
                1.0 / math.sqrt(head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            padded_weights = score_weights.index_select(0, row_map)
        padded_q = rotated_q.index_select(0, row_map).reshape(
            batch_size, max_rows, head_num, head_dim
        )
    compressed_lengths = plan.compressed_lengths
    block_logits = qsa_paged_indexer_score(
        padded_q,
        padded_weights,
        plan.kv_pool.flatten(0, 1),
        plan.kv_table,
        compressed_lengths,
        block_size=int(plan.kv_entries_per_block),
        max_ctx_len=int(plan.max_ctx_len),
        validate_block_table=False,
    )
    selected = select_qsa_paged_tokens(
        block_logits,
        (
            step.visible_lengths_i32
            if step is not None
            else plan.visible_lengths.reshape(-1).to(torch.int32)
        ),
        compress_ratio=int(plan.ratio),
        token_budget=int(plan.token_budget),
        validate_lengths=False,
        compressed_lengths=compressed_lengths,
    )
    # Uniform requests have no padding: their packed row map is the identity.
    # Reuse TopK output instead of copying the full selection matrix per layer.
    if selected.shape[0] == token_count:
        return selected
    return selected.index_select(0, valid_rows_map)


def _try_prefix_prefill_write(context, plan, raw_keys, indexer):
    gamma = indexer.k_norm_gamma
    if (
        torch.version.hip is not None
        or torch.cuda.get_device_capability(raw_keys.device) != (12, 0)
        or context.main_inputs.is_cuda_graph
        or context.main_inputs.is_s_padded
        or plan.ratio != 4
        or plan.head_dim != 128
        or plan.kv_tokens_per_block != 128
        or plan.state_tokens_per_block != 128
        or not plan.kv_pool.is_contiguous()
        or not plan.state_pool.is_contiguous()
        or gamma.dtype not in (torch.float32, torch.bfloat16)
        or not gamma.is_contiguous()
        or raw_keys.shape[0] > 4 * 262144
        or raw_keys.requires_grad
        or gamma.requires_grad
        or not math.isfinite(float(indexer.norm_eps))
        or indexer.norm_eps < 0
        or plan.rope_cos.shape != (raw_keys.shape[0], 64)
        or plan.rope_sin.shape != plan.rope_cos.shape
        or plan.rope_cos.dtype != torch.bfloat16
        or plan.rope_sin.dtype != torch.bfloat16
    ):
        return False

    from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill import (
        prepare_prefix_write_tables,
        write_prefix_prefill,
    )

    inputs = context.main_inputs
    cu = inputs.cu_seqlens_device
    pool_sizes = (plan.state_pool.shape[0], plan.kv_pool.shape[0])
    tables = cached_step_value(
        context,
        (
            "prefix_prefill_write_tables",
            tensor_signature(inputs.prefix_lengths),
            tensor_signature(cu),
            tensor_signature(plan.kv_table),
            tensor_signature(plan.state_table),
            tuple(plan.lengths),
            pool_sizes,
        ),
        lambda: prepare_prefix_write_tables(
            cu, plan.lengths, plan.prefixes, plan.kv_table, plan.state_table, pool_sizes
        ),
    )
    if tables is None:
        return False
    if context._side_cache_undo is not None:
        raise RuntimeError("qwen4_exp QSA side-cache transaction is already active")
    undo = write_prefix_prefill(
        raw_keys,
        cu,
        plan.lengths,
        plan.rope_cos,
        plan.rope_sin,
        gamma,
        plan.kv_pool,
        plan.state_pool,
        tables,
        norm_eps=float(indexer.norm_eps),
    )
    object.__setattr__(context, "_side_cache_undo", undo)
    return True


def _select_prefix_prefill_chunks(q, weights, plan):
    """Bound score storage without padding the batch to its longest request."""
    from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
        qsa_paged_indexer_score,
    )

    columns = int(plan.max_ctx_len)
    chunk_rows = max(1, _MAX_SCORE_WORKSPACE_BYTES // max(1, columns * 4))
    # Preserve the MMA producer used by a long batch even for a short tail.
    minimum_rows = min(16, chunk_rows) if max(plan.lengths) >= 16 else 1
    output = torch.empty(
        (q.shape[0], int(plan.token_budget) + int(plan.ratio) - 1),
        dtype=torch.int32,
        device=q.device,
    )
    offset = 0
    for request, length in enumerate(plan.lengths):
        table = plan.kv_table[request : request + 1]
        for start in range(0, length, chunk_rows):
            end = min(start + chunk_rows, length)
            rows = end - start
            queries = q[offset + start : offset + end]
            row_weights = weights[offset + start : offset + end]
            contexts = plan.compressed_lengths[request : request + 1, start:end]
            if rows < minimum_rows:
                padding = minimum_rows - rows
                queries = torch.cat((queries, queries[-1:].expand(padding, -1, -1)))
                row_weights = torch.cat(
                    (row_weights, row_weights[-1:].expand(padding, -1))
                )
                contexts = torch.cat(
                    (contexts, contexts.new_zeros((1, padding))), dim=1
                )
            logits = qsa_paged_indexer_score(
                queries.unsqueeze(0),
                row_weights,
                plan.kv_pool.flatten(0, 1),
                table,
                contexts.contiguous(),
                block_size=int(plan.kv_entries_per_block),
                max_ctx_len=columns,
                validate_block_table=False,
            )
            selected = select_qsa_paged_tokens(
                logits[:rows],
                plan.visible_lengths[request, start:end].to(torch.int32),
                compress_ratio=int(plan.ratio),
                token_budget=int(plan.token_budget),
                validate_lengths=False,
                scores_are_masked=True,
            )
            output[offset + start : offset + end].copy_(selected)
            del logits, selected
        offset += length
    return output
