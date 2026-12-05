"""Pure validation and layout planning before projection or pool writes."""

from __future__ import annotations

from typing import Any

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
    build_qsa_rope,
    build_qsa_rope_from_logical_positions,
    is_qsa_rope_style,
)

from .qsa_cache_views import (
    _block_table,
    _required_blocks_verdict,
    _typed_2d_pool,
    _validate_required_blocks,
    _validate_state_pairs,
    qsa_assert_valid,
    qsa_strict_validation_enabled,
)
from .qsa_plans import IncrementalPrefillPlan, TargetVerifyPlan
from .qsa_step_plan import get_prefill_step_plan
from .step_metadata import (
    cached_indexer_padding,
    cached_query_geometry,
    cached_step_value,
    tensor_signature,
)


def _draft_incremental_prefill_geometry(
    self,
    *,
    indexer: Any,
    token_count: int,
    device: torch.device,
    rope_config: Any,
    draft: bool = True,
    draft_prefix_reuse: bool = False,
) -> IncrementalPrefillPlan:
    """Validate one incremental prefill build without side effects.

    ``draft=True`` is the post-rejection MTP draft commit (shifted positions,
    at most ``ratio`` new tokens).  ``draft=False`` is a page-aligned
    prefix-reuse target prefill: the request starts at its absolute prefix
    position, every reused prefix block is a complete compressed block held
    by the side pool, and the writer seals complete blocks exactly as the
    draft path does.

    The layer-independent metadata (lengths, prefixes, cu boundaries, logical
    positions, visible/compressed lengths, both indexer RoPE tables) is frozen
    once per model step in ``Qwen4ExpPrefillStepPlan`` (:mod:`.qsa_step_plan`)
    and reused by every layer.
    """
    checks = self.take_prewrite_checks()
    step = get_prefill_step_plan(
        self,
        indexer=indexer,
        token_count=token_count,
        device=device,
        rope_config=rope_config,
        draft=draft,
        draft_prefix_reuse=draft_prefix_reuse,
    )
    head_dim = step.head_dim
    kv_entries_per_block = step.kv_entries_per_block

    k_norm_gamma = indexer.k_norm_gamma
    if (
        not torch.is_tensor(k_norm_gamma)
        or tuple(k_norm_gamma.shape) != (head_dim,)
        or k_norm_gamma.device != device
    ):
        raise RuntimeError(
            "qwen4_exp QSA draft incremental prefill k-norm gamma must be a "
            f"device-local [{head_dim}] tensor"
        )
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
        entries=2 * step.ratio,
        width=head_dim,
    )
    if kv_pool.device != device or state_pool.device != device:
        raise RuntimeError(
            "qwen4_exp QSA side pools and draft projection must share a device"
        )
    kv_table = _block_table(
        self.indexer_kv_inputs,
        "kv_cache_kernel_block_id_device",
        tag=INDEXER_KV_TAG,
        batch_size=step.batch_size,
        device=device,
    )
    state_table = _block_table(
        self.indexer_state_inputs,
        "kv_cache_block_id_device",
        tag=INDEXER_STATE_TAG,
        batch_size=step.batch_size,
        device=device,
    )

    position_state = self.positions(step.ratio, checks)
    if position_state is not None:
        rope_cos, rope_sin = position_state.rope(rope_config, group=True)
    else:
        rope_cos, rope_sin = step.rope_cos, step.rope_sin

    # A completed group may read committed raw keys preceding the new rows.
    # STATE_RING keeps absolute logical-page columns (including sentinel holes
    # in retired prefix pages), so validate only the committed-tail + candidate
    # window rather than [0, required_state_columns).
    state_table_width = int(state_table.shape[1])
    state_pairs = []
    for request_idx, (prefix, length) in enumerate(
        zip(step.prefix_values, step.lengths)
    ):
        first_needed = prefix - (prefix % step.ratio)
        logical_blocks = {
            position // step.state_tokens_per_block
            for position in range(first_needed, prefix + length)
        }
        for logical_block in logical_blocks:
            if logical_block < 0 or logical_block >= state_table_width:
                raise RuntimeError(
                    "QSA cache 'indexer_state' block table does not cover the "
                    "draft incremental tail"
                )
            state_pairs.append((request_idx, logical_block))

    if (
        not kv_table.is_cuda
        or qsa_strict_validation_enabled()
        or position_state is not None
        or checks._checks
    ):
        _validate_required_blocks(
            kv_table,
            step.required_kv_columns,
            pool_blocks=int(kv_pool.shape[0]),
            tag=INDEXER_KV_TAG,
            checks=checks,
        )
        _validate_state_pairs(
            state_table,
            state_pairs,
            int(state_pool.shape[0]),
            "draft incremental tail",
            checks=checks,
        )
        checks.verify()
    else:
        kv_ok = _required_blocks_verdict(
            kv_table,
            step.required_kv_columns,
            pool_blocks=int(kv_pool.shape[0]),
        )
        if state_pairs:
            indices = torch.tensor(
                state_pairs, device="cpu", dtype=torch.long, pin_memory=True
            ).to(device=state_table.device, non_blocking=True)
            blocks = state_table[indices[:, 0], indices[:, 1]]
            state_ok = ~((blocks <= 0) | (blocks >= int(state_pool.shape[0]))).any()
            verdict = kv_ok & state_ok
        else:
            verdict = kv_ok
        qsa_assert_valid(
            verdict,
            "QSA cache 'indexer_kv'/'indexer_state' draft incremental tail "
            "resolves to an unallocated or out-of-range physical block",
        )

    return IncrementalPrefillPlan(
        **{
            "lengths": step.lengths,
            "batch_size": step.batch_size,
            "head_dim": step.head_dim,
            "head_num": step.head_num,
            "ratio": step.ratio,
            "token_budget": step.token_budget,
            "prefixes": step.prefixes_i64,
            "cu_seqlens": step.cu_seqlens,
            "current_cos": step.current_cos,
            "current_sin": step.current_sin,
            "visible_lengths": step.visible_lengths,
            "compressed_lengths": step.compressed_lengths,
            "max_ctx_len": step.max_ctx_len,
            "kv_tokens_per_block": step.kv_tokens_per_block,
            "kv_entries_per_block": kv_entries_per_block,
            "state_tokens_per_block": step.state_tokens_per_block,
            "kv_pool": kv_pool,
            "state_pool": state_pool,
            "kv_table": kv_table,
            "state_table": state_table,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "step": step,
        }
    )


def _target_verify_geometry(
    self,
    *,
    indexer: Any,
    token_count: int,
    device: torch.device,
) -> TargetVerifyPlan:
    """Validate and materialise the bounded physical-tail overwrite plan.

    The model calls this before projection and shares the verified plan with
    its side writer. Direct component calls build and verify their own plan.
    """
    graph_target = bool(self.main_inputs.is_cuda_graph)
    checks = self.take_prewrite_checks()
    lengths = self._validate_mode_and_metadata(
        expect_prefill=True,
        allow_target_verify=True,
        allow_graph_target=graph_target,
    )
    if not self._target_verify_enabled():
        raise RuntimeError("qwen4_exp QSA expected a target-verify invocation")

    ratio = int(indexer.compress_ratio)
    head_dim = int(indexer.head_dim)
    head_num = int(indexer.n_heads)
    token_budget = int(indexer.token_budget)
    if min(ratio, head_dim, head_num) <= 0:
        raise RuntimeError("qwen4_exp QSA target-verify has invalid indexer geometry")
    if token_budget <= 0 or token_budget % ratio:
        raise RuntimeError(
            "qwen4_exp QSA target-verify token budget must be positive and "
            "divisible by the compression ratio"
        )
    k_norm_gamma = indexer.k_norm_gamma
    if (
        not isinstance(k_norm_gamma, torch.Tensor)
        or tuple(k_norm_gamma.shape) != (head_dim,)
        or k_norm_gamma.device != device
    ):
        raise RuntimeError(
            "qwen4_exp QSA target-verify k-norm gamma must be a device-local "
            f"[{head_dim}] tensor"
        )
    batch_size = len(lengths)
    query_len = lengths[0]
    if any(length != query_len for length in lengths):
        raise RuntimeError(
            "qwen4_exp QSA target-verify requires one uniform gamma+1 width"
        )
    if query_len > ratio:
        raise RuntimeError(
            "qwen4_exp QSA target-verify physical-tail overwrite requires "
            f"gamma+1={query_len} <= compress_ratio={ratio}"
        )
    if device.type != "cuda":
        raise RuntimeError(
            "qwen4_exp QSA target-verify paged scoring requires CUDA tensors"
        )
    if token_count != batch_size * query_len:
        raise RuntimeError(
            "qwen4_exp QSA target-verify input lengths do not partition "
            f"the {token_count} packed tokens"
        )

    prefixes = self.main_inputs.prefix_lengths
    sequence_lengths = self.main_inputs.sequence_lengths
    if prefixes.dim() != 1 or int(prefixes.numel()) != batch_size:
        raise RuntimeError(
            "qwen4_exp QSA target-verify requires one prefix length per request"
        )
    if prefixes.dtype != torch.int32:
        raise RuntimeError("qwen4_exp QSA target-verify prefix lengths must be int32")
    # GraphRunner retains a decode-length mirror for capture bookkeeping;
    # target scoring addresses history through prefix_lengths.
    if sequence_lengths.numel() != 0 and not graph_target:
        raise RuntimeError(
            "qwen4_exp QSA target-verify requires an empty sequence_lengths tensor"
        )
    if graph_target and prefixes.device.type != "cpu":
        raise RuntimeError("qwen4_exp QSA target Graph requires host prefixes")
    prefix_values = self.host_values(prefixes)
    if any(prefix < 0 for prefix in prefix_values):
        raise RuntimeError(
            "qwen4_exp QSA target-verify prefix lengths must be non-negative"
        )
    prefix_source = prefixes
    if graph_target:
        try:
            prefix_lengths_device = self.main_inputs.prefix_lengths_device
        except AttributeError:
            prefix_lengths_device = None
        if prefix_lengths_device is not None:
            prefix_source = prefix_lengths_device
    prefixes_device = cached_step_value(
        self,
        ("verify_prefixes", tensor_signature(prefix_source), device),
        lambda: prefix_source.to(
            device=device, dtype=torch.int32, non_blocking=True
        ).contiguous(),
    )

    cu_seqlens = self.main_inputs.cu_seqlens_device
    if (
        cu_seqlens.dtype != torch.int32
        or cu_seqlens.device != device
        or tuple(cu_seqlens.shape) != (batch_size + 1,)
    ):
        raise RuntimeError(
            "qwen4_exp QSA target-verify cu_seqlens do not match gamma+1"
        )
    if not graph_target:
        expected_cu = cached_step_value(
            self,
            ("query_cu", batch_size, query_len, device),
            lambda: torch.arange(
                0,
                (batch_size + 1) * query_len,
                query_len,
                dtype=torch.int32,
                device=device,
            ),
        )
        checks.add(
            (cu_seqlens != expected_cu).any(),
            "qwen4_exp QSA target-verify cu_seqlens do not match gamma+1",
        )
    cu_kv_seqlens = self.main_inputs.cu_kv_seqlens_device
    if (
        cu_kv_seqlens.dtype != torch.int32
        or cu_kv_seqlens.device != device
        or tuple(cu_kv_seqlens.shape) != (batch_size + 1,)
    ):
        raise RuntimeError(
            "qwen4_exp QSA target-verify cu_kv_seqlens do not match prefix+gamma+1"
        )
    if not graph_target:
        expected_cu_kv = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        expected_cu_kv[1:] = (prefixes_device + query_len).cumsum(0)
        checks.add(
            (cu_kv_seqlens != expected_cu_kv).any(),
            "qwen4_exp QSA target-verify cu_kv_seqlens do not match prefix+gamma+1",
        )

    positions = self.main_inputs.combo_position_ids
    if positions is None or int(positions.numel()) != token_count * 3:
        actual = 0 if positions is None else int(positions.numel())
        raise RuntimeError(
            "qwen4_exp QSA target-verify requires three MRoPE positions per "
            f"token, got {actual} for {token_count} tokens"
        )
    offsets = None
    if not graph_target and self.position_state_cache is None:
        offsets = torch.arange(query_len, dtype=torch.int32, device=device)
        positions = positions.to(
            device=device, dtype=torch.int64, non_blocking=True
        ).reshape(batch_size, query_len, 3)
        expected_positions = prefixes_device[:, None, None] + offsets[None, :, None]
        expected_positions = expected_positions.expand(-1, -1, 3)
        checks.add(
            (positions != expected_positions).any(),
            "qwen4_exp QSA target-verify only supports contiguous text-only "
            "MRoPE whose three axes equal prefix+j",
        )
    elif positions.device.type == "cpu" and self.position_state_cache is None:
        # Graph replay cannot re-read device capture buffers per step without a
        # host sync, so validate host-resident positions for free here. Device
        # positions rely on the position generator's uniform-axis contract;
        # see docs/design/qwen3.8_flash_next_tp8_bringup_handoff.md §3.
        host_offsets = torch.arange(query_len, dtype=torch.int32)
        host_positions = positions.to(dtype=torch.int32).reshape(
            batch_size, query_len, 3
        )
        expected_positions = prefixes.to(dtype=torch.int32).reshape(
            batch_size, 1, 1
        ) + host_offsets.reshape(1, query_len, 1)
        if not bool(torch.equal(host_positions, expected_positions.expand(-1, -1, 3))):
            raise RuntimeError(
                "qwen4_exp QSA target-verify only supports contiguous text-only "
                "MRoPE whose three axes equal prefix+j"
            )

    kv_tokens_per_block = int(self.indexer_kv_cache.seq_size_per_block)
    state_tokens_per_block = int(self.indexer_state_cache.seq_size_per_block)
    if kv_tokens_per_block <= 0 or kv_tokens_per_block % ratio:
        raise RuntimeError(
            "qwen4_exp QSA indexer KV page size must be positive and divisible "
            f"by ratio={ratio}, got {kv_tokens_per_block}"
        )
    if state_tokens_per_block <= 0:
        raise RuntimeError("qwen4_exp QSA indexer state page size must be positive")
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
    if kv_pool.device != device or state_pool.device != device:
        raise RuntimeError(
            "qwen4_exp QSA target-verify projection and side pools must share a device"
        )
    kv_table = _block_table(
        self.indexer_kv_inputs,
        "kv_cache_kernel_block_id_device",
        tag=INDEXER_KV_TAG,
        batch_size=batch_size,
        device=device,
    )
    state_table = _block_table(
        self.indexer_state_inputs,
        "kv_cache_block_id_device",
        tag=INDEXER_STATE_TAG,
        batch_size=batch_size,
        device=device,
    )

    visible_lengths, compressed_lengths, query_positions, block_starts = (
        cached_query_geometry(self, prefixes_device, query_len, ratio)
    )
    if self.main_inputs.is_s_padded:
        active, visible_lengths, compressed_lengths = cached_indexer_padding(
            self, visible_lengths, compressed_lengths, state_table, kv_table
        )
    max_ctx_len = (max(prefix_values) + query_len) // ratio
    if graph_target:
        required_host = (max_ctx_len + kv_entries_per_block - 1) // kv_entries_per_block
        if required_host > int(kv_table.shape[1]):
            raise RuntimeError(
                "QSA cache 'indexer_kv' block table does not cover target verification"
            )
    else:
        required_kv_columns = (
            compressed_lengths[:, -1] + kv_entries_per_block - 1
        ) // kv_entries_per_block
        _validate_required_blocks(
            kv_table,
            required_kv_columns,
            pool_blocks=int(kv_pool.shape[0]),
            tag=INDEXER_KV_TAG,
            checks=checks,
        )

    # STATE_RING payload offsets wrap, but the framework block table keeps
    # absolute logical-page columns (including sentinel holes). Validate the
    # small committed-tail + candidate window explicitly before any write.
    state_table_width = int(state_table.shape[1])
    state_pairs = []
    active_rows = (
        self.host_values(active.reshape(-1))
        if self.main_inputs.is_s_padded and not graph_target
        else None
    )
    for request_idx, prefix in enumerate(prefix_values):
        if active_rows is not None and not active_rows[request_idx]:
            continue
        first_needed = max(0, prefix - (prefix % ratio))
        logical_blocks = {
            position // state_tokens_per_block
            for position in range(first_needed, prefix + query_len)
        }
        for logical_block in logical_blocks:
            if logical_block < 0 or logical_block >= state_table_width:
                raise RuntimeError(
                    "QSA cache 'indexer_state' block table does not cover the "
                    "target-verify tail"
                )
            if not graph_target:
                state_pairs.append((request_idx, logical_block))
    if not graph_target:
        from .qsa_cache_views import _validate_state_pairs

        _validate_state_pairs(
            state_table,
            state_pairs,
            int(state_pool.shape[0]),
            "target-verify tail",
            checks=checks,
        )

    self.positions(ratio, checks)
    checks.verify()
    return TargetVerifyPlan(
        **{
            "batch_size": batch_size,
            "query_len": query_len,
            "prefixes": prefixes_device,
            "cu_seqlens": cu_seqlens.contiguous(),
            "visible_lengths": visible_lengths,
            "compressed_lengths": compressed_lengths,
            "max_ctx_len": max_ctx_len,
            "query_positions": query_positions,
            "block_starts": block_starts,
            "kv_tokens_per_block": kv_tokens_per_block,
            "kv_entries_per_block": kv_entries_per_block,
            "state_tokens_per_block": state_tokens_per_block,
            "kv_pool": kv_pool,
            "state_pool": state_pool,
            "kv_table": kv_table,
            "state_table": state_table,
        },
        indexer_id=id(indexer),
    )
