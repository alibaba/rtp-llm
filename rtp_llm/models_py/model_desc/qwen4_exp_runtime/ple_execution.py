"""PLE page planning, embedding lookup and execution for one model."""

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import PLE_NGRAM_CTX_TAG, PLE_STATE_TAG
from rtp_llm.models_py.model_desc.block_map import select_attention_inputs_for_tag
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.pd_publication import (
    validate_pd_cache_inputs,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_cache_views import (
    qsa_strict_validation_enabled,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_step_plan import (
    _tensor_fingerprint,
    host_input_mirror,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

from .ple_cache_views import PLECacheViews
from .ple_transaction import PLETransactionCoordinator
from .step_metadata import tensor_signature

_PLE_METADATA_AGREE_LIMIT = 8
_PLE_METADATA_AGREE_CACHE: "OrderedDict[tuple, tuple[Any, Any, tuple, tuple, bool]]" = (
    OrderedDict()
)


def _ple_attr_fingerprint(value: Any) -> tuple:
    if isinstance(value, torch.Tensor):
        return (
            "tensor",
            _tensor_fingerprint(value),
            tuple(int(d) for d in value.shape),
            tuple(int(s) for s in value.stride()),
            value.dtype,
            value.device,
        )
    return ("value", value)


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

    @staticmethod
    def _metadata_agrees(lhs, rhs, names, *, cache=None) -> bool:
        """State/context metadata agreement with at most one device readback.

        Each per-name ``torch.equal`` on CUDA tensors is its own D2H scalar
        readback; serving profiles count six of them (13-44µs each, draining
        the pipeline) in every ``qwen4.ple.apply`` window. Compare the device
        pairs into one fused verdict and read it back once; identical fast
        paths and host pairs stay sync-free. The semantics follow
        ``same_tensor_metadata`` per name.
        """
        cache_key = None
        cache_fp = None
        if not qsa_strict_validation_enabled():
            try:
                names_tuple = tuple(names)
                cache_fp = tuple(
                    (
                        _ple_attr_fingerprint(getattr(lhs, n, None)),
                        _ple_attr_fingerprint(getattr(rhs, n, None)),
                    )
                    for n in names_tuple
                )
                hash(cache_fp)
                cache_key = (id(lhs), id(rhs), names_tuple)
            except TypeError:
                cache_key = None
                cache_fp = None
        if cache_key is not None:
            cached = _PLE_METADATA_AGREE_CACHE.get(cache_key)
            if cached is not None:
                if cached[3] == cache_fp:
                    _PLE_METADATA_AGREE_CACHE.move_to_end(cache_key)
                    return cached[4]
                del _PLE_METADATA_AGREE_CACHE[cache_key]

        verdicts = {}
        compared = {}
        for name in names:
            left = getattr(lhs, name, None)
            right = getattr(rhs, name, None)
            if left is right:
                continue
            if left is None or right is None:
                return False
            if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
                if left != right:
                    return False
                continue
            if (
                left.shape != right.shape
                or left.dtype != right.dtype
                or left.device != right.device
            ):
                return False
            if left.stride() == right.stride() and left.data_ptr() == right.data_ptr():
                continue
            if left.device.type != "cuda" or right.device.type != "cuda":
                if not torch.equal(left, right):
                    return False
                continue
            if cache is not None:
                key = (
                    "ple_metadata_equal",
                    tensor_signature(left),
                    None if left.is_inference() else left._version,
                    tensor_signature(right),
                    None if right.is_inference() else right._version,
                )
                if key in cache:
                    continue
                compared[key] = (left, right)
            same = (left == right).all()
            verdict = verdicts.get(left.device)
            verdicts[left.device] = same if verdict is None else verdict & same
        agrees = all(bool(verdict.item()) for verdict in verdicts.values())
        if agrees and cache is not None:
            cache.update(compared)
        if cache_key is not None and agrees:
            _PLE_METADATA_AGREE_CACHE[cache_key] = (
                lhs,
                rhs,
                cache_key[2],
                cache_fp,
                True,
            )
            while len(_PLE_METADATA_AGREE_CACHE) > _PLE_METADATA_AGREE_LIMIT:
                _PLE_METADATA_AGREE_CACHE.popitem(last=False)
        return agrees

    @staticmethod
    def _upload_int64(values, device: torch.device) -> torch.Tensor:
        """Upload a host-built int64 list with pinned staging.

        ``torch.tensor(values, device=cuda)`` performs a synchronous pageable
        H2D copy; the serving PLE path uploads the terminal-page row list and
        the prefix mask this way once per step. Stage through pinned host
        memory and issue a non-blocking upload instead.
        """
        if not values:
            return torch.empty(0, dtype=torch.long, device=device)
        pinned = device.type == "cuda" and torch.cuda.is_available()
        host = torch.tensor(values, dtype=torch.long, pin_memory=bool(pinned))
        return host.to(device=device, non_blocking=True)

    def _stage_ple_target_verify(self, **kwargs):
        return self.coordinator._stage_ple_target_verify(**kwargs)

    @staticmethod
    def _try_decode_plan(
        state_inputs,
        ctx_inputs,
        lengths,
        ids,
        state_pool,
        ctx_pool,
        page_size,
        *,
        graph_mode,
    ):
        if (
            not ids.is_cuda
            or torch.version.hip is not None
            or (not graph_mode and getattr(state_inputs, "is_s_padded", False))
        ):
            return None
        if graph_mode:
            lengths = getattr(state_inputs, "sequence_lengths_plus_1_device", None)
            if lengths is None:
                return None
        try:
            state_table = PLECacheViews._resolve_block_table(state_inputs, PLE_STATE_TAG)
            ctx_table = PLECacheViews._resolve_block_table(ctx_inputs, PLE_NGRAM_CTX_TAG)
        except RuntimeError:
            # The original path provides the ordered cache metadata errors.
            return None
        from rtp_llm.models_py.modules.qwen4_exp.ple.ple_decode_plan_triton import (
            try_plan_decode_cache,
        )

        return try_plan_decode_cache(
            lengths,
            ids,
            state_table,
            ctx_table,
            state_pool,
            ctx_pool,
            page_size,
            graph_mode=graph_mode,
        )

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
            lengths = [int(x) for x in host_input_mirror(ctx_inputs, "input_lengths").tolist()]
            raw_prefixes = host_input_mirror(ctx_inputs, "prefix_lengths")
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
                if len(lengths) > 512:
                    continue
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
                    mask = self._upload_int64(prefixes, ids.device).gt(0).unsqueeze(1)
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
            or not self._metadata_agrees(
                state_inputs,
                ctx_inputs,
                (
                    "input_lengths",
                    "prefix_lengths",
                    "sequence_lengths",
                    "cu_seqlens_device",
                    "cu_kv_seqlens_device",
                    "combo_position_ids",
                ),
                cache=metadata_cache,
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
        ids = input_ids.reshape(-1).to(device=hyper_states.device, dtype=torch.long)
        if hyper_states.dim() != 2 or int(hyper_states.shape[0]) != int(ids.numel()):
            raise RuntimeError("qwen4_exp PLE expects packed [tokens, hc_hidden] input")
        eos = ple.ple_embedding.eos_token_id
        context_len = ple.ple_embedding.context_len
        page_size = int(state_cache.seq_size_per_block)
        if page_size <= 0:
            raise RuntimeError("qwen4_exp PLE cache page size must be positive")

        graph_capture = bool(state_inputs.is_cuda_graph)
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
                lengths = [
                    int(x)
                    for x in host_input_mirror(state_inputs, "input_lengths").tolist()
                ]
                if any(length <= 0 for length in lengths):
                    raise RuntimeError(
                        "qwen4_exp PLE requires positive prefill lengths"
                    )
                if sum(lengths) != int(ids.numel()):
                    raise RuntimeError(
                        "qwen4_exp PLE packed prefill lengths are inconsistent"
                    )
                raw_prefixes = host_input_mirror(state_inputs, "prefix_lengths")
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
                outputs = []
                write_rows = []
                write_pages = []
                write_states = []
                write_contexts = []
                offset = 0
                for idx, (prefix, length) in enumerate(zip(prefixes, lengths)):
                    if prefix > 0:
                        state = read_buffers[idx : idx + 1]
                        context = read_contexts[idx : idx + 1]
                    else:
                        state = None
                        context = ids.new_full((1, context_len), eos)
                    if length >= 2 * page_size:
                        request_ids = ids[offset : offset + length].view(1, length)
                        history = torch.cat((context, request_ids), dim=1)
                        output, snapshots = ple.prefill_page_snapshots(
                            hyper_states[offset : offset + length].view(1, length, -1),
                            history,
                            page_size,
                            state,
                            add_residual=True,
                            embeddings=(
                                ple.ple_embedding._reduce_rows(local_rows[idx])
                                if local_rows is not None
                                and local_rows[idx] is not None
                                else None
                            ),
                        )
                        for end, snapshot in zip(
                            range(page_size, length + page_size, page_size), snapshots
                        ):
                            end = min(end, length)
                            write_rows.append(idx)
                            write_pages.append((prefix + end - 1) // page_size)
                            write_states.append(snapshot.squeeze(0))
                            write_contexts.append(history[0, end : end + context_len])
                        outputs.append(output.squeeze(0))
                        offset += length
                        continue
                    chunk_outputs = []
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
                        if state is None:
                            output, state = ple.prefill(
                                chunk_hyper,
                                history,
                                add_residual=True,
                                embeddings=(
                                    ple.ple_embedding._reduce_rows(
                                        local_rows[idx][:, start:end].contiguous()
                                    )
                                    if local_rows is not None
                                    and local_rows[idx] is not None
                                    else None
                                ),
                            )
                        else:
                            output, state = ple.prefill_with_state(
                                chunk_hyper,
                                history,
                                state,
                                add_residual=True,
                                embeddings=(
                                    ple.ple_embedding._reduce_rows(
                                        local_rows[idx][:, start:end].contiguous()
                                    )
                                    if local_rows is not None
                                    and local_rows[idx] is not None
                                    else None
                                ),
                            )
                        chunk_outputs.append(output.squeeze(0))
                        write_rows.append(idx)
                        write_pages.append((prefix + end - 1) // page_size)
                        write_states.append(state.squeeze(0))
                        write_contexts.append(history[0, -context_len:])
                        context = history[:, -context_len:]
                        start = end
                    outputs.append(torch.cat(chunk_outputs, dim=0))
                    offset += length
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
                terminal_indices = []
                placed = 0
                for length in lengths:
                    placed += (length + page_size - 1) // page_size
                    terminal_indices.append(placed - 1)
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
                    terminal_t = self._upload_int64(
                        terminal_indices, state_writable.device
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
                    inactive = tables[0].eq(0).all(dim=1) & tables[1].eq(0).all(dim=1)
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
                return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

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
            state_write_mode = (
                torch.empty(batch, dtype=torch.int32, device=ids.device)
                if ids.is_cuda and 16 <= batch <= 512 and state_pool.is_contiguous()
                else None
            )
            decode_plan = self._try_decode_plan(
                state_inputs,
                ctx_inputs,
                sequence_lengths,
                ids,
                state_pool,
                ctx_pool,
                page_size,
                graph_mode=graph_capture,
            )
            conv_read_blocks = None
            direct_write = {}
            if decode_plan is not None:
                state_read_blocks, state_write_blocks, ctx_write_blocks, history = (
                    decode_plan
                )
                if batch < 16 or state_write_mode is not None:
                    conv_buffer = state_pool
                    conv_read_blocks = state_read_blocks
                    if state_write_mode is not None:
                        direct_write = dict(
                            conv_write_blocks=state_write_blocks,
                            conv_write_mode=state_write_mode,
                            context_write=(ctx_pool, ctx_write_blocks),
                        )
                else:
                    conv_buffer = state_pool.index_select(0, state_read_blocks)
            else:
                conv_buffer, history, state_write_blocks, ctx_write_blocks = (
                    self._read_decode_cache(
                        state_inputs,
                        ctx_inputs,
                        sequence_lengths,
                        ids,
                        state_pool,
                        ctx_pool,
                        page_size,
                        graph_capture,
                        eos,
                    )
                )
            output, new_state = ple.decode_step(
                hyper_states.view(batch, 1, -1),
                history,
                conv_buffer,
                add_residual=True,
                reuse_conv_buffer=conv_read_blocks is None,
                conv_read_blocks=conv_read_blocks,
                embeddings=(
                    ple.ple_embedding._reduce_rows(local_rows[0])
                    if local_rows is not None and local_rows[0] is not None
                    else None
                ),
                **direct_write,
            )
            if new_state is not None:
                from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit import (
                    store_decode_rows,
                )

                store_decode_rows(state_pool, state_write_blocks, new_state)
                store_decode_rows(ctx_pool, ctx_write_blocks, history[:, -context_len:])
            return output.squeeze(1)

    def _read_decode_cache(
        self,
        state_inputs,
        ctx_inputs,
        sequence_lengths,
        ids,
        state_pool,
        ctx_pool,
        page_size,
        graph_capture,
        eos,
    ):
        """Decode validation and cache reads for unsupported fused plans."""
        batch = int(sequence_lengths.numel())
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
            sequence_lengths = sequence_plus_one_device.to(torch.long) - 1
        else:
            sequence_lengths = sequence_lengths.to(dtype=torch.long)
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
        write_pages = torch.div(sequence_lengths, page_size, rounding_mode="floor")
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
        return conv_buffer, history, state_write_blocks, ctx_write_blocks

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
