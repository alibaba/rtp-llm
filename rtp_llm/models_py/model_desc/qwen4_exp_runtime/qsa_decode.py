"""QSA decode planning and writes; the context owns undo."""

from __future__ import annotations

import math
from typing import Any

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_cache_views import (
    _block_table,
    _typed_2d_pool,
    _validate_required_blocks,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_selection import (
    select_qsa_paged_tokens,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
    apply_partial_rope,
    build_base_rope,
    build_qsa_rope,
    is_qsa_rope_style,
)

from .step_metadata import (
    cached_query_geometry,
    cached_step_value,
    cached_text_rope,
    tensor_signature,
)


def select_decode_tokens(
    self,
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    *,
    indexer: Any,
    rope_config: Any,
    raw_query: bool = False,
) -> torch.Tensor:
    """Write/score one ordinary text decode token per request.

    ``q`` and ``raw_keys`` are the two outputs of one indexer projection.
    The raw key is first committed to the state ring (and, when it closes a
    compression group, to the compressed KV pool).  The same projected q is
    then rotated and scored against every visible compressed entry.
    """
    graph_decode = bool(self.main_inputs.is_cuda_graph)
    checks = self.take_prewrite_checks()
    input_lengths = self._validate_mode_and_metadata(
        expect_prefill=False, allow_graph_decode=graph_decode
    )
    sequence_lengths = self.main_inputs.sequence_lengths
    batch_size = int(sequence_lengths.numel())
    head_dim = int(indexer.head_dim)
    head_num = int(indexer.n_heads)
    ratio = int(indexer.compress_ratio)
    token_budget = int(indexer.token_budget)
    if batch_size <= 0 or len(input_lengths) != batch_size:
        raise RuntimeError(
            "qwen4_exp QSA ordinary decode requires non-empty, batch-aligned "
            "sequence_lengths"
        )
    if q.dim() != 3 or tuple(q.shape) != (batch_size, head_num, head_dim):
        raise RuntimeError(
            "qwen4_exp QSA decode q must be "
            f"[{batch_size}, {head_num}, {head_dim}], got {tuple(q.shape)}"
        )
    if raw_keys.dim() != 2 or tuple(raw_keys.shape) != (batch_size, head_dim):
        raise RuntimeError(
            "qwen4_exp QSA decode raw keys must be "
            f"[{batch_size}, {head_dim}], got {tuple(raw_keys.shape)}"
        )
    if q.dtype != torch.bfloat16 or raw_keys.dtype != torch.bfloat16:
        raise RuntimeError(
            "qwen4_exp QSA ordinary decode currently requires BF16 q/raw keys"
        )
    if q.device != raw_keys.device:
        raise RuntimeError("qwen4_exp QSA decode q/raw keys must share a device")
    # Row-strided views with contiguous elements (e.g. merged QKV/indexer slices)
    # are consumed directly by the Triton writer; non-unit inner strides still copy.
    if raw_keys.stride(1) != 1 or raw_keys.stride(0) < head_dim:
        raw_keys = raw_keys.contiguous()

    # Device-input eager batches share one immutable metadata snapshot across
    # sparse layers. Host-input/Graph batches read their existing host mirror.
    host_lengths = self.host_values(sequence_lengths)
    host_max_compressed = (max(host_lengths) + 1) // ratio
    invalid_lengths = any(length < 0 for length in host_lengths)
    if invalid_lengths:
        raise RuntimeError("qwen4_exp QSA sequence_lengths must be non-negative")
    position_ids = self.main_inputs.combo_position_ids
    index_factor = int(rope_config.index_factor)
    if position_ids is None or int(position_ids.numel()) != batch_size * index_factor:
        actual = 0 if position_ids is None else int(position_ids.numel())
        raise RuntimeError(
            "qwen4_exp QSA ordinary decode position ids do not match the "
            f"configured index_factor={index_factor}: got {actual} values "
            f"for batch={batch_size}"
        )

    kv_tokens_per_block = int(self.indexer_kv_cache.seq_size_per_block)
    if kv_tokens_per_block <= 0 or kv_tokens_per_block % ratio:
        raise RuntimeError(
            "qwen4_exp QSA indexer KV page size must be positive and divisible "
            f"by ratio={ratio}, got {kv_tokens_per_block}"
        )
    kv_entries_per_block = kv_tokens_per_block // ratio
    kv_pool = _typed_2d_pool(
        self.indexer_kv_cache,
        tag=INDEXER_KV_TAG,
        storage_dtype=torch.uint8,
        payload_dtype=torch.bfloat16,
        entries=kv_entries_per_block,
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
    if kv_pool.device != q.device or state_pool.device != q.device:
        raise RuntimeError(
            "qwen4_exp QSA side pools and decode projection must share a device"
        )
    kv_table = _block_table(
        self.indexer_kv_inputs,
        "kv_cache_kernel_block_id_device",
        tag=INDEXER_KV_TAG,
        batch_size=batch_size,
        device=q.device,
    )
    state_table = _block_table(
        self.indexer_state_inputs,
        "kv_cache_block_id_device",
        tag=INDEXER_STATE_TAG,
        batch_size=batch_size,
        device=q.device,
    )

    get_frequency = getattr(indexer, "rope_inv_freq", None)
    frequency = get_frequency(rope_config) if callable(get_frequency) else None
    prepared = None
    prepared_masked = False
    object.__setattr__(self, "_decode_main_kv_lens", None)
    position_state = self.positions(ratio, checks)
    if graph_decode and self.is_mtp_draft and position_state is None:
        from rtp_llm.models_py.modules.qwen4_exp.qsa.draft_decode_positions import (
            try_prepare_decode_positions,
        )

        main_block_table = getattr(
            self.main_inputs, "kv_cache_kernel_block_id_device", None
        )
        can_fuse_main = (
            isinstance(main_block_table, torch.Tensor)
            and main_block_table.is_cuda
            and main_block_table.device == q.device
            and main_block_table.dtype == torch.int32
            and main_block_table.ndim == 2
            and main_block_table.shape[0] == batch_size
            and main_block_table.shape[1] > 0
            and main_block_table.stride(1) == 1
        )
        fused_prep = try_prepare_decode_positions(
            self.main_inputs.sequence_lengths_plus_1_device,
            position_ids,
            frequency,
            rope_config,
            sub_one=True,
            state_table=state_table if self.main_inputs.is_s_padded else None,
            main_table=(
                main_block_table
                if (self.main_inputs.is_s_padded and can_fuse_main)
                else None
            ),
            compute_main_kv_lens=can_fuse_main,
        )
        if fused_prep is not None:
            (
                sequence_lengths,
                current_cos,
                current_sin,
                rope_cos,
                rope_sin,
                visible_token_lengths,
                compressed_lengths,
                main_kv_lens,
            ) = fused_prep
            prepared = True
            prepared_masked = True
            if main_kv_lens is not None:
                object.__setattr__(
                    self,
                    "_decode_main_kv_lens",
                    (
                        self.main_inputs,
                        batch_size,
                        main_block_table,
                        main_kv_lens.view(batch_size, 1),
                    ),
                )

    if prepared is None:
        # Replay refreshes this device tensor before launching the captured graph.
        # Reading the pinned mirror inside capture would freeze an H2D dependency.
        length_source = (
            self.main_inputs.sequence_lengths_plus_1_device
            if graph_decode
            else sequence_lengths
        )
        sequence_lengths = cached_step_value(
            self,
            ("decode_lengths", graph_decode, tensor_signature(length_source), q.device),
            lambda: (
                length_source - 1
                if graph_decode
                else length_source.to(
                    device=q.device, dtype=torch.int32, non_blocking=True
                )
            ).contiguous(),
        )
        # The MTP draft transports the engine's absolute positions, whose
        # bookkeeping intentionally differs from the logical cache rows, so
        # only non-draft decodes can be validated against sequence_lengths.
        decode_logical_positions = None if self.is_mtp_draft else sequence_lengths
        if graph_decode and self.is_mtp_draft:
            from rtp_llm.models_py.modules.qwen4_exp.qsa.draft_decode_positions import (
                try_prepare_decode_positions,
            )

            prepared = try_prepare_decode_positions(
                sequence_lengths, position_ids, frequency, rope_config
            )
        if position_state is not None:
            current_cos, current_sin = position_state.rope(rope_config)
        elif prepared is not None:
            (
                current_cos,
                current_sin,
                rope_cos,
                rope_sin,
                visible_token_lengths,
                compressed_lengths,
            ) = prepared
        elif graph_decode and self.is_mtp_draft:
            if not is_qsa_rope_style(rope_config, "Base"):
                raise RuntimeError("qwen4_exp draft Graph requires text-only Base RoPE")
            # MTP's text position generator repeats one scalar across its
            # axes. Eager checks equality; Graph capture cannot synchronize.
            current_cos, current_sin = build_base_rope(
                position_ids,
                rope_config,
                token_count=batch_size,
                dtype=raw_keys.dtype,
                device=raw_keys.device,
                validate_position_axes=False,
                inv_freq=frequency,
            )
        elif graph_decode:
            # Graph capture uses the engine's canonical text
            # positions. The C++ graph owner refreshes lengths before replay.
            current_cos, current_sin = cached_text_rope(
                self,
                sequence_lengths,
                rope_config,
                indexer,
                token_count=batch_size,
                dtype=raw_keys.dtype,
                device=raw_keys.device,
            )
        else:
            current_cos, current_sin = build_qsa_rope(
                position_ids,
                rope_config,
                token_count=batch_size,
                dtype=raw_keys.dtype,
                device=raw_keys.device,
                logical_positions=decode_logical_positions,
                checks=checks,
            )

    if not prepared_masked:
        active = state_table.ne(0).any(dim=1) if self.main_inputs.is_s_padded else None
        if prepared is None:
            visible, compressed, _, block_starts = cached_query_geometry(
                self, sequence_lengths, 1, ratio
            )
            visible_token_lengths = visible.reshape(-1)
            compressed_lengths = compressed.reshape(-1)
        if active is not None:
            visible_token_lengths = torch.where(active, visible_token_lengths, 0)
            compressed_lengths = torch.where(active, compressed_lengths, 0)
    compressed_capacity = int(kv_table.shape[1]) * kv_entries_per_block
    exceeds_capacity = host_max_compressed > compressed_capacity
    if exceeds_capacity:
        raise RuntimeError(
            "qwen4_exp QSA compressed decode length exceeds its tag-local "
            "indexer KV block table"
        )
    if not graph_decode:
        required_kv_columns = (
            compressed_lengths + kv_entries_per_block - 1
        ) // kv_entries_per_block
        _validate_required_blocks(
            kv_table,
            required_kv_columns,
            pool_blocks=int(kv_pool.shape[0]),
            tag=INDEXER_KV_TAG,
            checks=checks,
        )
        checks.verify()

    # Only rows that close a compression group consume these values. Build
    # one block-start RoPE row per request instead of [0, context_len).
    if prepared is None and position_state is None:
        if block_starts is None:
            block_starts = cached_step_value(
                self,
                ("decode_block_starts", tensor_signature(sequence_lengths), ratio),
                lambda: _block_starts(sequence_lengths, ratio),
            )
        rope_cos, rope_sin = cached_text_rope(
            self,
            block_starts,
            rope_config,
            indexer,
            token_count=batch_size,
            dtype=raw_keys.dtype,
            device=raw_keys.device,
        )
    if position_state is not None:
        rope_cos, rope_sin = position_state.rope(rope_config, group=True)
        position_state.stage()
    fused_writer = True
    if fused_writer:
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_decode import (
            is_supported,
            write_decode_key_with_undo_,
        )

        fused_writer = is_supported(
            raw_keys,
            sequence_lengths,
            rope_cos,
            rope_sin,
            indexer.k_norm_gamma,
            kv_pool,
            kv_table,
            state_pool,
            state_table,
            kv_tokens_per_block=kv_tokens_per_block,
            state_tokens_per_block=int(self.indexer_state_cache.seq_size_per_block),
            ratio=ratio,
        )
    if graph_decode and not fused_writer:
        raise RuntimeError(
            "qwen4_exp QSA Graph decode requires the fixed-shape Triton writer"
        )
    if fused_writer:
        if self._side_cache_undo is not None:
            raise RuntimeError("qwen4_exp QSA side-cache transaction is already active")
        undo = write_decode_key_with_undo_(
            raw_keys,
            sequence_lengths,
            rope_cos,
            rope_sin,
            indexer.k_norm_gamma,
            kv_pool,
            kv_table,
            state_pool,
            state_table,
            norm_eps=float(indexer.norm_eps),
        )
        object.__setattr__(self, "_side_cache_undo", undo)
    else:
        raw_keys = raw_keys.contiguous()
        cu_seqlens = torch.arange(batch_size + 1, dtype=torch.int32, device=q.device)
        self._write_indexer_cache_transactional(
            raw_keys,
            cu_seqlens,
            sequence_lengths.to(torch.int64),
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
            rope_is_token_aligned=True,
        )

    rotated_q = None
    if raw_query:
        from rtp_llm.models_py.kernels.cuda.qsa.indexer_norm_rope import (
            try_indexer_norm_rope,
        )

        rotated_q = try_indexer_norm_rope(
            q,
            current_cos,
            current_sin,
            indexer.q_norm_gamma,
            float(indexer.norm_eps),
        )
        if rotated_q is None:
            from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
                exact_head_rms_norm,
            )

            q = exact_head_rms_norm(q, indexer.q_norm_gamma, float(indexer.norm_eps))
    if rotated_q is None:
        rotated_q = apply_partial_rope(
            q, current_cos.unsqueeze(1), current_sin.unsqueeze(1)
        )
    get_weights = getattr(indexer, "score_weights", None)
    score_weights = get_weights(batch_size, q.device) if callable(get_weights) else None
    if score_weights is None:
        score_weights = torch.full(
            (batch_size, head_num),
            1.0 / math.sqrt(head_dim),
            dtype=torch.float32,
            device=q.device,
        )
    from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
        qsa_paged_indexer_score,
    )

    block_logits = qsa_paged_indexer_score(
        rotated_q.unsqueeze(1).contiguous(),
        score_weights,
        kv_pool.flatten(0, 1),
        kv_table,
        compressed_lengths.unsqueeze(1),
        block_size=kv_entries_per_block,
        # _validate_required_blocks checked every visible physical ID;
        # the score kernel also masks invalid IDs before reading the pool.
        validate_block_table=False,
        max_ctx_len=host_max_compressed,
    )
    return select_qsa_paged_tokens(
        block_logits,
        visible_token_lengths,
        compress_ratio=ratio,
        token_budget=token_budget,
        # Sequence lengths and required block-table capacity were checked
        # above; repeating the device-to-host check per sparse layer adds
        # a synchronization to every decode step.
        validate_lengths=False,
        scores_are_masked=True,
    )


def _block_starts(sequence_lengths, ratio):
    positions = sequence_lengths.to(torch.int64)
    return positions - positions.remainder(ratio)
