"""PLE page planning, embedding lookup and execution for one model."""

from collections.abc import Mapping
from typing import Any

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import PLE_NGRAM_CTX_TAG, PLE_STATE_TAG
from rtp_llm.models_py.model_desc.block_map import select_attention_inputs_for_tag
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.pd_publication import (
    validate_pd_cache_inputs,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

from .ple_cache_views import PLECacheViews
from .ple_transaction import PLETransactionCoordinator


class PLEExecution:
    def __init__(
        self,
        layers: Mapping,
        cache,
        parallelism,
        eos_token_id,
        coordinator: PLETransactionCoordinator,
    ):
        self.ple_layers = layers
        self.kv_cache = cache
        self.parallelism_config = parallelism
        self.eos_token_id = eos_token_id
        self.coordinator = coordinator

    _fixed_state_pool = staticmethod(PLECacheViews._fixed_state_pool)
    _physical_blocks = staticmethod(PLECacheViews._physical_blocks)
    _physical_blocks_for_pairs = staticmethod(PLECacheViews._physical_blocks_for_pairs)
    _same_metadata = staticmethod(PLECacheViews._same_metadata)

    def _stage_ple_target_verify(self, **kwargs):
        return self.coordinator._stage_ple_target_verify(**kwargs)

    def _validate_ple_mode(
        self,
        attention_inputs: PyAttentionInputs,
        *,
        allow_target_verify: bool = False,
    ) -> None:
        is_target_verify = bool(getattr(attention_inputs, "is_target_verify", False))
        if is_target_verify and not allow_target_verify:
            raise RuntimeError("qwen4_exp PLE does not support target-verify/MTP yet")
        is_cuda_graph = bool(getattr(attention_inputs, "is_cuda_graph", False))
        if is_cuda_graph and bool(attention_inputs.is_prefill) and not is_target_verify:
            raise RuntimeError("qwen4_exp PLE prefill does not support CUDA Graph")
        if getattr(attention_inputs, "context_parallel_info", None) is not None:
            raise RuntimeError("qwen4_exp PLE does not support context parallelism yet")
        cp = self.parallelism_config.prefill_cp_config
        if cp.is_enabled() or cp.is_prefill_enabled():
            raise RuntimeError("qwen4_exp PLE does not support prefill CP yet")
        validate_pd_cache_inputs((attention_inputs,))

    def _start_eager_ple_prefetch(
        self,
        inputs: PyModelInputs,
        attention_inputs,
        ple_ids: torch.Tensor | None = None,
    ):
        """Read PLE contexts early; leave persistent state untouched."""
        enabled = [
            (int(key), ple)
            for key, ple in self.ple_layers.items()
            if getattr(getattr(ple, "ple_embedding", None), "supports_prefetch", False)
        ]
        if not enabled or self.kv_cache is None:
            return {}
        ctx_inputs = select_attention_inputs_for_tag(
            attention_inputs, PLE_NGRAM_CTX_TAG
        )
        if bool(ctx_inputs.is_cuda_graph):
            return {}
        if ple_ids is None:
            ple_ids = self._ple_input_ids(inputs)
        ids = ple_ids.reshape(-1).long()
        self._validate_ple_mode(ctx_inputs, allow_target_verify=True)
        if ctx_inputs.is_prefill:
            lengths = [int(x) for x in ctx_inputs.input_lengths.tolist()]
            raw_prefixes = ctx_inputs.prefix_lengths
            prefixes = (
                [int(x) for x in raw_prefixes.tolist()]
                if raw_prefixes is not None and raw_prefixes.numel()
                else [0] * len(lengths)
            )
            if (
                not lengths
                or any(length <= 0 for length in lengths)
                or sum(lengths) != ids.numel()
                or len(prefixes) != len(lengths)
                or any(prefix < 0 for prefix in prefixes)
            ):
                raise RuntimeError("PLE prefetch prefill metadata is inconsistent")
            if len(lengths) > 128:
                return {}
            if ctx_inputs.is_target_verify and any(
                length != lengths[0] for length in lengths
            ):
                raise RuntimeError("PLE target prefetch requires uniform query rows")
        else:
            lengths = ctx_inputs.sequence_lengths.to(
                device=ids.device, dtype=torch.long
            )
            padded = bool(ctx_inputs.is_s_padded)
            if ids.numel() != lengths.numel() or bool(
                (lengths < (0 if padded else 1)).any().item()
            ):
                raise RuntimeError("PLE decode prefetch metadata is inconsistent")
        plans = {}
        for layer_idx, ple in enabled:
            embedding = ple.ple_embedding
            cache = self.kv_cache.get_layer_cache(layer_idx, PLE_NGRAM_CTX_TAG)
            page_size = int(cache.seq_size_per_block)
            if ctx_inputs.is_prefill:
                contexts = ids.new_full(
                    (len(lengths), embedding.context_len), embedding.eos_token_id
                )
                if any(prefixes):
                    pool = self._fixed_state_pool(
                        cache, torch.int64, embedding.context_len, 1
                    ).squeeze(-1)
                    pages = torch.tensor(
                        [
                            (prefix - 1) // page_size if prefix else 0
                            for prefix in prefixes
                        ],
                        dtype=torch.long,
                    )
                    blocks = self._physical_blocks(
                        ctx_inputs,
                        PLE_NGRAM_CTX_TAG,
                        pages,
                        int(pool.shape[0]),
                        pool.device,
                    )
                    cached = pool.index_select(0, blocks)
                    mask = torch.tensor(prefixes, device=ids.device).gt(0).unsqueeze(1)
                    contexts = torch.where(mask, cached, contexts)
                if ctx_inputs.is_target_verify:
                    width = lengths[0]
                    history = torch.cat(
                        (contexts, ids.view(len(lengths), width)), dim=1
                    )
                    plans[layer_idx] = [
                        embedding.start_prefetch(embedding.hashed_ids(history, width))
                    ]
                else:
                    handles = []
                    offset = 0
                    for slot, length in enumerate(lengths):
                        history = torch.cat(
                            (
                                contexts[slot : slot + 1],
                                ids[offset : offset + length].view(1, length),
                            ),
                            dim=1,
                        )
                        handles.append(
                            embedding.start_prefetch(
                                embedding.hashed_ids(history, length), slot=slot
                            )
                        )
                        offset += length
                    plans[layer_idx] = handles
            else:
                pool = self._fixed_state_pool(
                    cache, torch.int64, embedding.context_len, 1
                ).squeeze(-1)
                pages = torch.div(lengths - 1, page_size, rounding_mode="floor")
                blocks = self._physical_blocks(
                    ctx_inputs,
                    PLE_NGRAM_CTX_TAG,
                    pages,
                    int(pool.shape[0]),
                    pool.device,
                )
                history = torch.cat(
                    (pool.index_select(0, blocks), ids.view(-1, 1)), dim=1
                )
                plans[layer_idx] = [
                    embedding.start_prefetch(embedding.hashed_ids(history, 1))
                ]
        return plans

    def _apply_ple(
        self,
        layer_idx: int,
        hyper_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_inputs: Any,
        prefetch=None,
        metadata_cache=None,
    ) -> torch.Tensor:
        ple = self.ple_layers[str(layer_idx)]
        state_inputs = select_attention_inputs_for_tag(attention_inputs, PLE_STATE_TAG)
        ctx_inputs = select_attention_inputs_for_tag(
            attention_inputs, PLE_NGRAM_CTX_TAG
        )
        self._validate_ple_mode(state_inputs, allow_target_verify=True)
        self._validate_ple_mode(ctx_inputs, allow_target_verify=True)
        is_target_verify = bool(state_inputs.is_target_verify)
        if (
            is_target_verify != bool(ctx_inputs.is_target_verify)
            or bool(state_inputs.is_prefill) != bool(ctx_inputs.is_prefill)
            or bool(state_inputs.is_s_padded) != bool(ctx_inputs.is_s_padded)
            or any(
                not self._same_metadata(
                    state_inputs, ctx_inputs, name, cache=metadata_cache
                )
                for name in (
                    "input_lengths",
                    "prefix_lengths",
                    "sequence_lengths",
                    "cu_seqlens_device",
                    "cu_kv_seqlens_device",
                    "combo_position_ids",
                )
            )
        ):
            raise RuntimeError("qwen4_exp PLE state-region metadata is inconsistent")
        state_cache = self.kv_cache.get_layer_cache(layer_idx, PLE_STATE_TAG)
        ctx_cache = self.kv_cache.get_layer_cache(layer_idx, PLE_NGRAM_CTX_TAG)
        if state_cache.seq_size_per_block != ctx_cache.seq_size_per_block:
            raise RuntimeError("qwen4_exp PLE state-region page sizes are inconsistent")
        if hyper_states.dtype != torch.bfloat16:
            raise RuntimeError(
                "qwen4_exp PLE currently requires BF16 activations, "
                f"got {hyper_states.dtype}"
            )
        state_pool = self._fixed_state_pool(
            state_cache,
            torch.bfloat16,
            ple.short_conv_state_len,
            ple.hc_hidden_size,
        )
        ctx_pool = self._fixed_state_pool(
            ctx_cache, torch.int64, ple.ple_embedding.context_len, 1
        ).squeeze(-1)
        graph_capture = bool(state_inputs.is_cuda_graph)
        graph_decode = (
            graph_capture and not state_inputs.is_prefill and not is_target_verify
        )
        ids = input_ids.reshape(-1).to(
            device=hyper_states.device,
            dtype=input_ids.dtype if graph_decode else torch.long,
        )
        if hyper_states.dim() != 2 or int(hyper_states.shape[0]) != int(ids.numel()):
            raise RuntimeError("qwen4_exp PLE expects packed [tokens, hc_hidden] input")
        eos = ple.ple_embedding.eos_token_id
        context_len = ple.ple_embedding.context_len
        page_size = int(state_cache.seq_size_per_block)
        if page_size <= 0:
            raise RuntimeError("qwen4_exp PLE cache page size must be positive")

        host_block_tables = (
            getattr(state_inputs, "kv_cache_block_id", None),
            getattr(ctx_inputs, "kv_cache_block_id", None),
        )
        device_block_tables = (
            getattr(state_inputs, "kv_cache_block_id_device", None),
            getattr(ctx_inputs, "kv_cache_block_id_device", None),
        )
        trusted_host_tables = (
            type(state_inputs) is PyAttentionInputs
            and type(ctx_inputs) is PyAttentionInputs
            and bool(state_inputs.is_prefill)
            and not is_target_verify
            and not graph_capture
            and all(
                isinstance(host, torch.Tensor)
                and isinstance(device_table, torch.Tensor)
                and host.device.type == "cpu"
                and host.dtype == torch.int32
                and host.ndim == 2
                and device_table.is_cuda
                and device_table.shape == host.shape
                for host, device_table in zip(host_block_tables, device_block_tables)
            )
        )
        pair_kwargs = {"trusted_host_table": True} if trusted_host_tables else {}
        # Eager fallback must never reuse rows prepared for a captured graph.
        with ple.ple_embedding.lookup_context(graph_capture):
            local_rows = (
                [
                    (
                        ple.ple_embedding.consume_prefetch(handle)
                        if handle is not None
                        else None
                    )
                    for handle in prefetch
                ]
                if prefetch is not None
                else None
            )
            if is_target_verify:
                prefetched = (
                    ple.ple_embedding._reduce_rows(local_rows[0])
                    if local_rows is not None and local_rows[0] is not None
                    else None
                )
                return self._stage_ple_target_verify(
                    layer_idx=layer_idx,
                    ple=ple,
                    hyper_states=hyper_states,
                    ids=ids,
                    state_inputs=state_inputs,
                    ctx_inputs=ctx_inputs,
                    state_pool=state_pool,
                    ctx_pool=ctx_pool,
                    page_size=page_size,
                    embeddings=prefetched,
                    live_rows=PLECacheViews.eager_live_rows(state_inputs, ctx_inputs),
                )

            if state_inputs.is_prefill:
                lengths = [int(x) for x in state_inputs.input_lengths.tolist()]
                if any(length <= 0 for length in lengths):
                    raise RuntimeError(
                        "qwen4_exp PLE requires positive prefill lengths"
                    )
                if sum(lengths) != int(ids.numel()):
                    raise RuntimeError(
                        "qwen4_exp PLE packed prefill lengths are inconsistent"
                    )
                raw_prefixes = getattr(state_inputs, "prefix_lengths", None)
                prefixes = (
                    [int(x) for x in raw_prefixes.tolist()]
                    if raw_prefixes is not None and int(raw_prefixes.numel()) > 0
                    else [0] * len(lengths)
                )
                if len(prefixes) != len(lengths) or any(p < 0 for p in prefixes):
                    raise RuntimeError(
                        "qwen4_exp PLE prefill prefix lengths are inconsistent"
                    )
                # Requests carry per-request new-token lengths; prefix reuse resumes
                # the side state from the page holding the last prefix token, so
                # prefixes must land on page boundaries.
                if any(prefix % page_size for prefix in prefixes):
                    raise RuntimeError(
                        "qwen4_exp PLE prefix reuse requires page-aligned prefixes"
                    )
                read_buffers = None
                read_contexts = None
                if any(prefixes):
                    read_pages = torch.tensor(
                        [
                            (prefix - 1) // page_size if prefix else 0
                            for prefix in prefixes
                        ],
                        dtype=torch.long,
                    )
                    read_buffers = state_pool.index_select(
                        0,
                        self._physical_blocks(
                            state_inputs,
                            PLE_STATE_TAG,
                            read_pages,
                            int(state_pool.shape[0]),
                            state_pool.device,
                        ),
                    )
                    read_contexts = ctx_pool.index_select(
                        0,
                        self._physical_blocks(
                            ctx_inputs,
                            PLE_NGRAM_CTX_TAG,
                            read_pages,
                            int(ctx_pool.shape[0]),
                            ctx_pool.device,
                        ),
                    )
                # Checkpoint every page, not just the request's terminal page: a
                # later request can reuse a prefix that ends at any page boundary,
                # exactly like the GDN state snapshots written by
                # store_ssm_state_to_block_map.
                packed_output = (
                    torch.empty_like(hyper_states) if len(lengths) > 1 else None
                )
                single_output = None
                write_rows = []
                write_pages = []
                write_states = []
                write_contexts = []
                terminal_indices = []
                offset = 0
                full_m11_prefill = (
                    not getattr(ple, "batch_invariant", False)
                    and hyper_states.is_cuda
                    and torch.version.hip is None
                    and ple.hc_hidden_size == 32768
                    and page_size == 128
                    and torch.cuda.get_device_capability(hyper_states.device)
                    in ((10, 0), (10, 3))
                )
                cache_commits = None
                if (
                    full_m11_prefill
                    and trusted_host_tables
                    and all(length > page_size for length in lengths)
                    and all(
                        table.shape[0] >= len(lengths) for table in host_block_tables
                    )
                ):
                    state_host, ctx_host = host_block_tables
                    max_cols = min(state_host.shape[1], ctx_host.shape[1])
                    candidate_commits = []
                    seen_state_blocks = set()
                    seen_ctx_blocks = set()
                    all_valid = True
                    for idx, (prefix, length) in enumerate(zip(prefixes, lengths)):
                        first = prefix // page_size
                        end = first + (length + page_size - 1) // page_size
                        if end > max_cols:
                            all_valid = False
                            break
                        state_ids = state_host[idx, first:end].tolist()
                        ctx_ids = ctx_host[idx, first:end].tolist()
                        if (
                            state_ids[-1] <= 0
                            or ctx_ids[-1] <= 0
                            or min(state_ids) < 0
                            or min(ctx_ids) < 0
                            or max(state_ids) >= state_pool.shape[0]
                            or max(ctx_ids) >= ctx_pool.shape[0]
                        ):
                            all_valid = False
                            break
                        live = [
                            (s, c)
                            for s, c in zip(state_ids, ctx_ids)
                            if s > 0 and c > 0
                        ]
                        req_state_blocks = {s for s, _ in live}
                        req_ctx_blocks = {c for _, c in live}
                        if (
                            len(req_state_blocks) != len(live)
                            or len(req_ctx_blocks) != len(live)
                            or not seen_state_blocks.isdisjoint(req_state_blocks)
                            or not seen_ctx_blocks.isdisjoint(req_ctx_blocks)
                        ):
                            all_valid = False
                            break
                        seen_state_blocks.update(req_state_blocks)
                        seen_ctx_blocks.update(req_ctx_blocks)
                        candidate_commits.append(
                            (
                                state_pool,
                                ctx_pool,
                                device_block_tables[0][idx, first:end],
                                device_block_tables[1][idx, first:end],
                            )
                        )
                    if all_valid:
                        cache_commits = candidate_commits
                for idx, (prefix, length) in enumerate(zip(prefixes, lengths)):
                    req_local_rows = None
                    if local_rows is not None:
                        req_local_rows = local_rows[idx]
                        local_rows[idx] = None
                    if prefix > 0:
                        state = read_buffers[idx : idx + 1]
                        context = read_contexts[idx : idx + 1]
                    else:
                        state = None
                        context = ids.new_full((1, context_len), eos)
                    if length >= 2 * page_size or (
                        full_m11_prefill and length > page_size
                    ):
                        request_ids = ids[offset : offset + length].view(1, length)
                        history = torch.cat((context, request_ids), dim=1)
                        req_embeddings = (
                            ple.ple_embedding._reduce_rows(req_local_rows)
                            if req_local_rows is not None
                            else None
                        )
                        del req_local_rows
                        dst = (
                            packed_output[offset : offset + length]
                            if packed_output is not None
                            else None
                        )
                        out_arg = (
                            dst.view(1, length, -1)
                            if dst is not None and not dst.requires_grad
                            else None
                        )
                        output, snapshots = ple.prefill_page_snapshots(
                            hyper_states[offset : offset + length].view(1, length, -1),
                            history,
                            page_size,
                            state,
                            add_residual=True,
                            cache_commit=(
                                cache_commits[idx]
                                if cache_commits is not None
                                else None
                            ),
                            embeddings=req_embeddings,
                            out=out_arg,
                        )
                        del req_embeddings
                        if dst is not None:
                            squeezed = output.squeeze(0)
                            if squeezed.data_ptr() != dst.data_ptr():
                                dst.copy_(squeezed)
                            del squeezed, output
                        else:
                            single_output = output.squeeze(0)
                        if snapshots is not None:
                            for end, snapshot in zip(
                                range(page_size, length + page_size, page_size),
                                snapshots,
                            ):
                                end = min(end, length)
                                write_rows.append(idx)
                                write_pages.append((prefix + end - 1) // page_size)
                                write_states.append(snapshot.squeeze(0))
                                write_contexts.append(
                                    history[0, end : end + context_len]
                                )
                            terminal_indices.append(len(write_rows) - 1)
                        offset += length
                        continue
                    chunk_outputs = [] if packed_output is None else None
                    start = 0
                    while start < length:
                        end = min(start + page_size, length)
                        chunk_ids = ids[offset + start : offset + end].view(
                            1, end - start
                        )
                        history = torch.cat([context, chunk_ids], dim=1)
                        chunk_hyper = hyper_states[offset + start : offset + end].view(
                            1, end - start, -1
                        )
                        chunk_embeddings = (
                            ple.ple_embedding._reduce_rows(
                                req_local_rows[:, start:end].contiguous()
                            )
                            if req_local_rows is not None
                            else None
                        )
                        if state is None:
                            output, state = ple.prefill(
                                chunk_hyper,
                                history,
                                embeddings=chunk_embeddings,
                            )
                        else:
                            output, state = ple.prefill_with_state(
                                chunk_hyper,
                                history,
                                state,
                                embeddings=chunk_embeddings,
                            )
                        del chunk_embeddings
                        if packed_output is not None:
                            packed_output[offset + start : offset + end].copy_(
                                (chunk_hyper + output).squeeze(0)
                            )
                        else:
                            chunk_outputs.append((chunk_hyper + output).squeeze(0))
                        del output
                        write_rows.append(idx)
                        write_pages.append((prefix + end - 1) // page_size)
                        write_states.append(state.squeeze(0))
                        write_contexts.append(history[0, -context_len:])
                        context = history[:, -context_len:]
                        start = end
                    del req_local_rows
                    if chunk_outputs is not None:
                        single_output = (
                            chunk_outputs[0]
                            if len(chunk_outputs) == 1
                            else torch.cat(chunk_outputs, dim=0)
                        )
                    terminal_indices.append(len(write_rows) - 1)
                    offset += length
                if not write_rows:
                    return packed_output if packed_output is not None else single_output
                write_rows_t = torch.tensor(write_rows, dtype=torch.long, device="cpu")
                write_pages_t = torch.tensor(
                    write_pages, dtype=torch.long, device="cpu"
                )
                write_state_blocks, state_writable = self._physical_blocks_for_pairs(
                    state_inputs,
                    PLE_STATE_TAG,
                    write_rows_t,
                    write_pages_t,
                    int(state_pool.shape[0]),
                    state_pool.device,
                    **pair_kwargs,
                )
                write_ctx_blocks, ctx_writable = self._physical_blocks_for_pairs(
                    ctx_inputs,
                    PLE_NGRAM_CTX_TAG,
                    write_rows_t,
                    write_pages_t,
                    int(ctx_pool.shape[0]),
                    ctx_pool.device,
                    **pair_kwargs,
                )
                # Decode resumes from the page holding each request's last token, so
                # that page must exist even when the allocator dropped the rest of
                # the checkpoint chain.
                if trusted_host_tables:
                    terminal_t = torch.tensor(
                        terminal_indices, dtype=torch.long, device="cpu"
                    )
                    terminal_rows = write_rows_t[terminal_t]
                    terminal_pages = write_pages_t[terminal_t]
                    terminal_writable = bool(
                        (
                            (host_block_tables[0][terminal_rows, terminal_pages] > 0)
                            & (host_block_tables[1][terminal_rows, terminal_pages] > 0)
                        )
                        .all()
                        .item()
                    )
                else:
                    terminal_t = torch.tensor(
                        terminal_indices,
                        dtype=torch.long,
                        device=state_writable.device,
                    )
                    terminal_writable = bool(
                        (state_writable[terminal_t] & ctx_writable[terminal_t])
                        .all()
                        .item()
                    )
                if not terminal_writable and bool(
                    getattr(state_inputs, "is_s_padded", False)
                ):
                    tables = (
                        host_block_tables
                        if trusted_host_tables
                        else device_block_tables
                    )
                    inactive_rows = write_rows_t[terminal_t].to(tables[0].device)
                    inactive = tables[0].index_select(0, inactive_rows).eq(0).all(
                        dim=1
                    ) & tables[1].index_select(0, inactive_rows).eq(0).all(dim=1)
                    valid = state_writable[terminal_t] & ctx_writable[terminal_t]
                    terminal_writable = bool(
                        (valid | inactive.to(valid.device)).all().item()
                    )
                if not terminal_writable:
                    raise RuntimeError(
                        "qwen4_exp PLE terminal page is unallocated: decode resumes "
                        "from its checkpoint"
                    )
                if trusted_host_tables:
                    # GPU boolean indexing calls nonzero to size its output and
                    # synchronizes the stream. The same C++-copied host tables
                    # already establish which checkpoint pages have storage.
                    writable_positions = [
                        index
                        for index, (row, page) in enumerate(
                            zip(write_rows, write_pages)
                        )
                        if host_block_tables[0][row, page] > 0
                        and host_block_tables[1][row, page] > 0
                    ]
                    host_positions = torch.tensor(
                        writable_positions,
                        dtype=torch.long,
                        device="cpu",
                        pin_memory=True,
                    )
                    writable = host_positions.to(
                        device=state_pool.device, non_blocking=True
                    )
                    ctx_writable_positions = (
                        writable
                        if ctx_pool.device == state_pool.device
                        else host_positions.to(
                            device=ctx_pool.device, non_blocking=True
                        )
                    )
                    state_blocks_to_write = write_state_blocks.index_select(0, writable)
                    ctx_blocks_to_write = write_ctx_blocks.index_select(
                        0, ctx_writable_positions
                    )
                    states_to_write = torch.stack(write_states).index_select(
                        0, writable
                    )
                    contexts_to_write = torch.stack(write_contexts).index_select(
                        0, ctx_writable_positions
                    )
                else:
                    writable = state_writable & ctx_writable
                    state_blocks_to_write = write_state_blocks[writable]
                    ctx_blocks_to_write = write_ctx_blocks[writable]
                    states_to_write = torch.stack(write_states)[writable]
                    contexts_to_write = torch.stack(write_contexts)[writable]
                state_pool.index_copy_(
                    0,
                    state_blocks_to_write,
                    states_to_write.to(state_pool.dtype),
                )
                ctx_pool.index_copy_(
                    0,
                    ctx_blocks_to_write,
                    contexts_to_write.to(ctx_pool.dtype),
                )
                return packed_output if packed_output is not None else single_output

            lengths = state_inputs.input_lengths
            sequence_lengths = state_inputs.sequence_lengths
            batch = int(sequence_lengths.numel())
            if batch == 0 or int(ids.numel()) != batch or int(lengths.numel()) != batch:
                raise RuntimeError("qwen4_exp PLE supports single-token decode only")
            if sequence_lengths.dim() != 1 or sequence_lengths.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise RuntimeError(
                    "qwen4_exp PLE decode sequence_lengths must be a 1-D integer tensor"
                )
            prepared = None
            decode_embeddings = None
            if graph_capture:
                sequence_plus_one_device = getattr(
                    state_inputs, "sequence_lengths_plus_1_device", None
                )
                if (
                    sequence_plus_one_device is None
                    or sequence_plus_one_device.device != state_pool.device
                    or sequence_plus_one_device.dtype != torch.int32
                    or int(sequence_plus_one_device.numel()) != batch
                ):
                    raise RuntimeError(
                        "qwen4_exp PLE decode Graph requires device sequence lengths"
                    )
                if (
                    state_pool.is_cuda
                    and torch.version.hip is None
                    and torch.cuda.get_device_capability(state_pool.device)
                    in ((10, 0), (10, 3))
                ):
                    from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit import (
                        prepare_decode_graph,
                    )
                    from rtp_llm.models_py.kernels.cuda.qwen4_ple.decode_embedding import (
                        try_prepare_decode_embedding,
                    )

                    state_table = PLECacheViews._resolve_block_table(
                        state_inputs, PLE_STATE_TAG
                    )
                    ctx_table = PLECacheViews._resolve_block_table(
                        ctx_inputs, PLE_NGRAM_CTX_TAG
                    )
                    fused_inputs = try_prepare_decode_embedding(
                        sequence_plus_one_device,
                        ids,
                        state_table,
                        ctx_table,
                        state_pool,
                        ctx_pool,
                        page_size,
                        eos,
                        ple.ple_embedding,
                    )
                    if fused_inputs is not None:
                        prepared = fused_inputs[:4]
                        decode_embeddings = fused_inputs[4]
                    else:
                        prepared = prepare_decode_graph(
                            sequence_plus_one_device,
                            ids.long(),
                            state_table,
                            ctx_table,
                            state_pool,
                            ctx_pool,
                            page_size,
                            eos,
                        )
                if prepared is None:
                    ids = ids.long()
                    sequence_lengths = sequence_plus_one_device.to(torch.long) - 1
            else:
                sequence_lengths = sequence_lengths.to(dtype=torch.long)
            if prepared is not None:
                conv_buffer, history, state_write_blocks, ctx_write_blocks = prepared
            else:
                padded = bool(state_inputs.is_s_padded)
                if not graph_capture and bool(
                    (sequence_lengths < (0 if padded else 1)).any().item()
                ):
                    raise RuntimeError(
                        "qwen4_exp PLE decode requires a non-empty prefill history"
                    )
                read_pages = torch.div(
                    sequence_lengths - 1, page_size, rounding_mode="floor"
                )
                write_pages = torch.div(
                    sequence_lengths, page_size, rounding_mode="floor"
                )
                state_read_blocks = self._physical_blocks(
                    state_inputs,
                    PLE_STATE_TAG,
                    read_pages,
                    int(state_pool.shape[0]),
                    state_pool.device,
                    graph_capture=graph_capture,
                )
                ctx_read_blocks = self._physical_blocks(
                    ctx_inputs,
                    PLE_NGRAM_CTX_TAG,
                    read_pages,
                    int(ctx_pool.shape[0]),
                    ctx_pool.device,
                    graph_capture=graph_capture,
                )
                state_write_blocks = self._physical_blocks(
                    state_inputs,
                    PLE_STATE_TAG,
                    write_pages,
                    int(state_pool.shape[0]),
                    state_pool.device,
                    graph_capture=graph_capture,
                )
                ctx_write_blocks = self._physical_blocks(
                    ctx_inputs,
                    PLE_NGRAM_CTX_TAG,
                    write_pages,
                    int(ctx_pool.shape[0]),
                    ctx_pool.device,
                    graph_capture=graph_capture,
                )
                conv_buffer = state_pool.index_select(0, state_read_blocks)
                context = ctx_pool.index_select(0, ctx_read_blocks)
                live = sequence_lengths.to(device=state_pool.device) > 0
                eager_live = PLECacheViews.eager_live_rows(state_inputs, ctx_inputs)
                if eager_live is not None:
                    live = live & eager_live.to(live.device)
                conv_buffer = torch.where(live[:, None, None], conv_buffer, 0)
                context = torch.where(live[:, None], context, eos)
                state_write_blocks = torch.where(live, state_write_blocks, 0)
                ctx_write_blocks = torch.where(live, ctx_write_blocks, 0)
                history = torch.cat([context, ids.view(batch, 1)], dim=1)
            if (
                decode_embeddings is None
                and local_rows is not None
                and local_rows[0] is not None
            ):
                decode_embeddings = ple.ple_embedding._reduce_rows(local_rows[0])
            output, new_state = ple.decode_step(
                hyper_states.view(batch, 1, -1),
                history,
                conv_buffer,
                add_residual=True,
                embeddings=decode_embeddings,
                cache_commit=(
                    (state_pool, ctx_pool, state_write_blocks, ctx_write_blocks)
                    if prepared is not None
                    else None
                ),
            )
            if new_state is None:
                return output.squeeze(1)
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit import (
                store_decode_rows,
                try_store_decode_state,
            )

            if prepared is None or not try_store_decode_state(
                state_pool,
                ctx_pool,
                state_write_blocks,
                ctx_write_blocks,
                new_state,
                history,
            ):
                store_decode_rows(state_pool, state_write_blocks, new_state)
                store_decode_rows(ctx_pool, ctx_write_blocks, history[:, -context_len:])
            return output.squeeze(1)

    def _ple_input_ids(self, inputs: PyModelInputs) -> torch.Tensor:
        return ple_input_ids(inputs, self.eos_token_id)


def semantic_token_ids(inputs: PyModelInputs) -> torch.Tensor:
    """Restore per-token vocabulary IDs from the existing multimodal sidecar."""
    mm = inputs.multimodal_inputs
    extra = mm.mm_extra_input
    locations = mm.mm_features_locs.reshape(-1)
    features = mm.multimodal_features
    if len(extra) != locations.numel() or len(features) != len(extra):
        raise ValueError("semantic IDs must match multimodal media tensors")
    result = inputs.input_ids.clone()
    for loc, ids, feature in zip(locations.unbind(), extra, features):
        if ids.dtype != torch.int32 or ids.ndim != 1 or ids.numel() != feature.shape[0]:
            raise ValueError("semantic IDs require one int32 value per media token")
        indices = torch.arange(feature.shape[0], device=result.device) + loc
        result.index_copy_(
            0,
            indices.long(),
            ids.to(device=result.device, dtype=result.dtype, non_blocking=True),
        )
    return result


def ple_input_ids(inputs: PyModelInputs, eos_token_id) -> torch.Tensor:
    """Use vocabulary IDs for PLE, independently of visual cache hashes."""

    mm = getattr(inputs, "multimodal_inputs", None)
    if mm is not None and getattr(mm, "mm_extra_input", None):
        return semantic_token_ids(inputs)
    input_ids = inputs.input_ids
    embedding_inputs = getattr(inputs, "embedding_inputs", None)
    text_mask = getattr(embedding_inputs, "text_tokens_mask", None)
    if text_mask is None or not text_mask.numel():
        return input_ids
    if text_mask.numel() != input_ids.numel():
        raise RuntimeError(
            "qwen4_exp PLE text token mask size does not match input ids: "
            f"{text_mask.numel()} != {input_ids.numel()}"
        )
    features = getattr(mm, "multimodal_features", None)
    if features is not None and not features:
        # Native text/decode batches have no visual rows. Keep size validation
        # above, but do not read their all-text device mask back to the host.
        return input_ids
    text_flags = text_mask.bool()
    if bool(text_flags.all().item()):
        return input_ids
    eos = eos_token_id
    if eos is None:
        raise RuntimeError(
            "qwen4_exp PLE needs an eos token id to hash multimodal positions"
        )
    return torch.where(text_flags, input_ids, torch.full_like(input_ids, eos))
