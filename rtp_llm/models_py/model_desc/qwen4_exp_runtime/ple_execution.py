"""PLE embedding prefetch and 16-slot Token-Owning-Page ring execution."""

from collections.abc import Mapping
from typing import Any

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    PLE_CONV_RING_SIZE,
    PLE_STATE_TAG,
)
from rtp_llm.models_py.model_desc.block_map import select_attention_inputs_for_tag
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.pd_publication import (
    validate_pd_cache_inputs,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_step_plan import (
    host_input_mirror,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

from .ple_cache_views import PLECacheViews


class PLEExecution:
    def __init__(
        self,
        layers: Mapping,
        cache,
        parallelism,
        eos_token_id,
    ):
        self.ple_layers = layers
        self.kv_cache = cache
        self.parallelism_config = parallelism
        self.eos_token_id = eos_token_id

    _fixed_state_pool = staticmethod(PLECacheViews._fixed_state_pool)
    _physical_blocks = staticmethod(PLECacheViews._physical_blocks)
    _physical_blocks_for_pairs = staticmethod(PLECacheViews._physical_blocks_for_pairs)

    @staticmethod
    def _upload_int64(values, device: torch.device) -> torch.Tensor:
        if not values:
            return torch.empty(0, dtype=torch.long, device=device)
        if device.type == "cuda":
            return torch.tensor(values, dtype=torch.long, pin_memory=True).to(
                device=device, non_blocking=True
            )
        return torch.tensor(values, dtype=torch.long, device=device)

    @staticmethod
    def _has_trusted_host_table(state_inputs: PyAttentionInputs) -> bool:
        if type(state_inputs) is not PyAttentionInputs:
            return False
        try:
            host_table = state_inputs.kv_cache_block_id
            device_table = state_inputs.kv_cache_block_id_device
        except AttributeError:
            return False
        return (
            torch.is_tensor(host_table)
            and torch.is_tensor(device_table)
            and host_table.device.type == "cpu"
            and host_table.dtype == torch.int32
            and host_table.ndim == 2
            and device_table.is_cuda
            and device_table.shape == host_table.shape
        )

    def _validate_ple_mode(self, attention_inputs: PyAttentionInputs) -> None:
        try:
            cp_config = self.parallelism_config.prefill_cp_config
        except AttributeError:
            cp_config = None
        try:
            context_parallel_info = attention_inputs.context_parallel_info
        except AttributeError:
            context_parallel_info = None
        if context_parallel_info is not None or (
            cp_config is not None and cp_config.is_enabled()
        ):
            raise RuntimeError("qwen4_exp PLE does not support context parallelism")
        if attention_inputs.is_target_verify:
            if not attention_inputs.is_prefill:
                raise RuntimeError(
                    "qwen4_exp PLE target verify requires prefill-shaped attention inputs"
                )
            validate_pd_cache_inputs((attention_inputs,))
            return
        if attention_inputs.is_prefill and attention_inputs.is_cuda_graph:
            raise RuntimeError("qwen4_exp PLE does not support prefill CUDA Graph yet")
        validate_pd_cache_inputs((attention_inputs,))

    @staticmethod
    def _resolve_engram_windows(
        engram_windows: torch.Tensor | None,
        expected_rows: int,
        device: torch.device,
        *,
        min_width: int = 2,
    ) -> torch.Tensor:
        if not torch.is_tensor(engram_windows):
            raise RuntimeError(
                "qwen4_exp PLE requires PyModelInputs.engram_token_windows ([N, 4])"
            )
        if (
            engram_windows.ndim != 2
            or int(engram_windows.shape[0]) != expected_rows
            or int(engram_windows.shape[1]) < min_width
        ):
            raise RuntimeError(
                "qwen4_exp PLE engram_token_windows geometry mismatch: "
                f"got {tuple(engram_windows.shape)}, "
                f"expected ({expected_rows}, >={min_width})"
            )
        if engram_windows.device != device:
            engram_windows = engram_windows.to(device=device, non_blocking=True)
        return engram_windows.contiguous()

    def _start_eager_ple_prefetch(
        self,
        inputs: PyModelInputs,
        attention_inputs,
        engram_windows: torch.Tensor | None = None,
    ):
        if not self.ple_layers or self.kv_cache is None:
            return {}
        enabled = [
            (int(key), ple)
            for key, ple in self.ple_layers.items()
            if ple.ple_embedding.supports_prefetch
        ]
        if not enabled:
            return {}
        state_inputs = select_attention_inputs_for_tag(attention_inputs, PLE_STATE_TAG)
        if state_inputs.is_cuda_graph:
            return {}
        self._validate_ple_mode(state_inputs)
        if engram_windows is None:
            try:
                raw_windows = inputs.engram_token_windows
            except AttributeError:
                raw_windows = None
        else:
            raw_windows = engram_windows
        if raw_windows is None or raw_windows.numel() == 0:
            return {}
        device = enabled[0][1].ple_embedding.vocab_sizes.device
        min_width = max(ple.ple_embedding.ngram_size for _, ple in enabled)
        expected_rows = int(inputs.input_ids.numel())
        if expected_rows == 0:
            try:
                pp_intermediates = inputs.pp_intermediates
            except AttributeError:
                pp_intermediates = None
            if (
                issubclass(type(pp_intermediates), Mapping)
                and "hidden_states" in pp_intermediates
            ):
                pp_hidden = pp_intermediates["hidden_states"]
                if torch.is_tensor(pp_hidden) and pp_hidden.ndim >= 1:
                    expected_rows = int(pp_hidden.shape[0])
        windows = self._resolve_engram_windows(
            raw_windows,
            expected_rows,
            device,
            min_width=min_width,
        )
        lengths = None
        if state_inputs.is_prefill and not state_inputs.is_target_verify:
            lengths = [
                int(x)
                for x in host_input_mirror(state_inputs, "input_lengths").tolist()
            ]
            if (
                not lengths
                or any(length <= 0 for length in lengths)
                or sum(lengths) != int(windows.shape[0])
            ):
                raise RuntimeError("PLE prefetch prefill metadata is inconsistent")
            if len(lengths) > 128:
                return {}

        plans = {}
        for layer_idx, ple in enabled:
            embedding = ple.ple_embedding
            ngram_ids = embedding.hashed_ids_from_windows(windows)
            if lengths is not None:
                handles = []
                offset = 0
                for slot, length in enumerate(lengths):
                    handles.append(
                        embedding.start_prefetch(
                            ngram_ids[offset : offset + length].contiguous(),
                            slot=slot,
                        )
                    )
                    offset += length
                plans[layer_idx] = handles
            else:
                plans[layer_idx] = [embedding.start_prefetch(ngram_ids)]
        return plans

    def _apply_ple(
        self,
        layer_idx: int,
        hyper_states: torch.Tensor,
        engram_windows: torch.Tensor | None,
        attention_inputs: Any,
        prefetch=None,
    ) -> torch.Tensor:
        ple = self.ple_layers[str(layer_idx)]
        state_inputs = select_attention_inputs_for_tag(attention_inputs, PLE_STATE_TAG)
        self._validate_ple_mode(state_inputs)
        if hyper_states.dtype != torch.bfloat16:
            raise RuntimeError(
                "qwen4_exp PLE currently requires BF16 activations, "
                f"got {hyper_states.dtype}"
            )
        if hyper_states.dim() != 2:
            raise RuntimeError("qwen4_exp PLE expects packed [tokens, hc_hidden] input")
        num_tokens = int(hyper_states.shape[0])
        windows = self._resolve_engram_windows(
            engram_windows,
            num_tokens,
            hyper_states.device,
            min_width=ple.ple_embedding.ngram_size,
        )

        state_cache = self.kv_cache.get_layer_cache(layer_idx, PLE_STATE_TAG)
        page_size = int(state_cache.seq_size_per_block)
        if page_size <= 0:
            raise RuntimeError("qwen4_exp PLE cache page size must be positive")
        state_pool = self._fixed_state_pool(
            state_cache,
            torch.bfloat16,
            PLE_CONV_RING_SIZE,
            ple.hc_hidden_size,
        )
        graph_capture = bool(state_inputs.is_cuda_graph)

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
            if state_inputs.is_target_verify:
                return self._apply_ple_target_verify(
                    ple=ple,
                    hyper_states=hyper_states,
                    windows=windows,
                    state_inputs=state_inputs,
                    state_pool=state_pool,
                    page_size=page_size,
                    graph_capture=graph_capture,
                    prefetched=(
                        ple.ple_embedding._reduce_rows(local_rows[0])
                        if local_rows is not None and local_rows[0] is not None
                        else None
                    ),
                )

            if state_inputs.is_prefill:
                return self._apply_ple_prefill(
                    ple=ple,
                    hyper_states=hyper_states,
                    windows=windows,
                    state_inputs=state_inputs,
                    state_pool=state_pool,
                    page_size=page_size,
                    local_rows=local_rows,
                )

            return self._apply_ple_decode(
                ple=ple,
                hyper_states=hyper_states,
                windows=windows,
                state_inputs=state_inputs,
                state_pool=state_pool,
                page_size=page_size,
                graph_capture=graph_capture,
                prefetched=(
                    ple.ple_embedding._reduce_rows(local_rows[0])
                    if local_rows is not None and local_rows[0] is not None
                    else None
                ),
            )

    def _apply_ple_target_verify(
        self,
        *,
        ple,
        hyper_states: torch.Tensor,
        windows: torch.Tensor,
        state_inputs: PyAttentionInputs,
        state_pool: torch.Tensor,
        page_size: int,
        graph_capture: bool,
        prefetched: torch.Tensor | None,
    ) -> torch.Tensor:
        if state_pool.device != hyper_states.device:
            raise RuntimeError(
                "qwen4_exp PLE target verify states and pool must share a device"
            )
        num_tokens = int(hyper_states.shape[0])
        if graph_capture:
            batch_size = int(state_inputs.input_lengths.numel())
            if batch_size <= 0 or num_tokens % batch_size:
                raise RuntimeError(
                    "qwen4_exp PLE target verify graph batch/token geometry is invalid"
                )
            query_len = num_tokens // batch_size
            try:
                prefix_source = state_inputs.prefix_lengths_device
            except AttributeError:
                prefix_source = None
            if prefix_source is None or int(prefix_source.numel()) != batch_size:
                prefix_source = state_inputs.prefix_lengths
            prefixes_device = prefix_source.to(
                device=hyper_states.device, dtype=torch.int32, non_blocking=True
            ).contiguous()
        else:
            lengths = [
                int(x)
                for x in host_input_mirror(state_inputs, "input_lengths").tolist()
            ]
            if (
                not lengths
                or any(length <= 0 for length in lengths)
                or any(length != lengths[0] for length in lengths)
                or sum(lengths) != num_tokens
            ):
                raise RuntimeError(
                    "qwen4_exp PLE target verify requires uniform positive query lengths"
                )
            batch_size = len(lengths)
            query_len = lengths[0]
            raw_prefixes = host_input_mirror(state_inputs, "prefix_lengths")
            if raw_prefixes is None or int(raw_prefixes.numel()) != batch_size:
                raise RuntimeError(
                    "qwen4_exp PLE target verify requires per-request prefix lengths"
                )
            live_rows = PLECacheViews.eager_live_rows(state_inputs)
            invalid_history = raw_prefixes <= 0
            if live_rows is not None:
                invalid_history = invalid_history & live_rows.to(invalid_history.device)
            if bool(torch.any(invalid_history).item()):
                raise RuntimeError(
                    "qwen4_exp PLE target verify requires a non-empty committed history"
                )
            # Validate all logical pages touched by live rows in eager mode.
            prefixes_host = [int(x) for x in raw_prefixes.tolist()]
            live_host = (
                [bool(x) for x in live_rows.tolist()]
                if live_rows is not None
                else [True] * batch_size
            )
            check_rows = []
            check_pages = []
            for row, (prefix, is_live) in enumerate(zip(prefixes_host, live_host)):
                if not is_live:
                    continue
                p_lo = max(0, prefix - ple.short_conv_state_len) // page_size
                p_hi = (prefix + query_len - 1) // page_size
                for page in range(p_lo, p_hi + 1):
                    check_rows.append(row)
                    check_pages.append(page)
            if check_rows:
                pair_kwargs = (
                    {"trusted_host_table": True}
                    if self._has_trusted_host_table(state_inputs)
                    else {}
                )
                _, writable = self._physical_blocks_for_pairs(
                    state_inputs,
                    PLE_STATE_TAG,
                    torch.tensor(check_rows, dtype=torch.long, device="cpu"),
                    torch.tensor(check_pages, dtype=torch.long, device="cpu"),
                    int(state_pool.shape[0]),
                    state_pool.device,
                    **pair_kwargs,
                )
                if not bool(writable.all().item()):
                    raise RuntimeError(
                        "qwen4_exp PLE target verify references an unallocated logical page"
                    )
            prefixes_device = state_inputs.prefix_lengths.to(
                device=hyper_states.device, dtype=torch.int32, non_blocking=True
            ).contiguous()
            if live_rows is not None:
                prefixes_device = torch.where(
                    live_rows.to(prefixes_device.device), prefixes_device, 0
                )

        if ple.short_conv_state_len + query_len > PLE_CONV_RING_SIZE:
            raise RuntimeError(
                "qwen4_exp PLE target verify exceeds 16-slot ring capacity: "
                f"state_len={ple.short_conv_state_len}, query_len={query_len}"
            )
        block_table = PLECacheViews._resolve_block_table(state_inputs, PLE_STATE_TAG)
        if block_table.device != hyper_states.device:
            block_table = block_table.to(device=hyper_states.device, non_blocking=True)
        output = ple.target_verify_ring(
            hyper_states.view(batch_size, query_len, -1),
            windows,
            state_pool,
            block_table,
            prefixes_device,
            page_size,
            embeddings=prefetched,
            add_residual=True,
        )
        return output.reshape(num_tokens, -1)

    def _apply_ple_prefill(
        self,
        *,
        ple,
        hyper_states: torch.Tensor,
        windows: torch.Tensor,
        state_inputs: PyAttentionInputs,
        state_pool: torch.Tensor,
        page_size: int,
        local_rows,
    ) -> torch.Tensor:
        num_tokens = int(hyper_states.shape[0])
        lengths = [
            int(x) for x in host_input_mirror(state_inputs, "input_lengths").tolist()
        ]
        if any(length <= 0 for length in lengths):
            raise RuntimeError("qwen4_exp PLE requires positive prefill lengths")
        if sum(lengths) != num_tokens:
            raise RuntimeError("qwen4_exp PLE packed prefill lengths are inconsistent")
        raw_prefixes = host_input_mirror(state_inputs, "prefix_lengths")
        prefixes = (
            [int(x) for x in raw_prefixes.tolist()]
            if raw_prefixes is not None and int(raw_prefixes.numel()) > 0
            else [0] * len(lengths)
        )
        if len(prefixes) != len(lengths) or any(p < 0 for p in prefixes):
            raise RuntimeError("qwen4_exp PLE prefill prefix lengths are inconsistent")

        state_len = ple.short_conv_state_len
        try:
            host_table = state_inputs.kv_cache_block_id
        except AttributeError:
            host_table = None
        try:
            device_table = state_inputs.kv_cache_block_id_device
        except AttributeError:
            device_table = None
        trusted_host_table = self._has_trusted_host_table(state_inputs)
        pair_kwargs = {"trusted_host_table": True} if trusted_host_table else {}
        try:
            padded = bool(state_inputs.is_s_padded)
        except AttributeError:
            padded = False

        # Gather initial conv_buffer [1, state_len, hc_hidden] for any request
        # with prefix > 0 (supports page-aligned prefix reuse AND non-page-aligned
        # chunked prefill across arbitrary page_size >= 1).
        init_states: dict[int, torch.Tensor] = {}
        read_req_rows = []
        read_pages = []
        read_slots = []
        read_dest_req = []
        read_dest_pos = []
        for idx, prefix in enumerate(prefixes):
            if prefix <= 0:
                continue
            for slot_k in range(state_len):
                pos = prefix - state_len + slot_k
                if pos < 0:
                    continue
                read_req_rows.append(idx)
                read_pages.append(pos // page_size)
                read_slots.append(pos & (PLE_CONV_RING_SIZE - 1))
                read_dest_req.append(idx)
                read_dest_pos.append(slot_k)

        if read_req_rows:
            read_blocks, read_valid = self._physical_blocks_for_pairs(
                state_inputs,
                PLE_STATE_TAG,
                torch.tensor(read_req_rows, dtype=torch.long, device="cpu"),
                torch.tensor(read_pages, dtype=torch.long, device="cpu"),
                int(state_pool.shape[0]),
                state_pool.device,
                **pair_kwargs,
            )
            if not bool(read_valid.all().item()):
                if not padded:
                    raise RuntimeError(
                        "qwen4_exp PLE prefix state page is unallocated"
                    )
            slots_t = self._upload_int64(read_slots, state_pool.device)
            safe_blocks = torch.where(read_valid, read_blocks, 0)
            gathered = state_pool[safe_blocks, slots_t].to(
                device=hyper_states.device, dtype=hyper_states.dtype
            )
            gathered = torch.where(
                read_valid.to(gathered.device).unsqueeze(1), gathered, 0
            )
            for idx, prefix in enumerate(prefixes):
                if prefix > 0:
                    init_states[idx] = hyper_states.new_zeros(
                        (1, state_len, ple.hc_hidden_size)
                    )
            for k, (idx, slot_k) in enumerate(zip(read_dest_req, read_dest_pos)):
                init_states[idx][0, slot_k] = gathered[k]

        outputs = []
        # Collect per-touched-page tail slices for one batched ring scatter write.
        page_write_rows = []
        page_write_pages = []
        page_write_entries = []  # list of (slots_list, normed_slice [c, width])
        terminal_page_indices = []
        offset = 0
        for idx, (length, prefix) in enumerate(zip(lengths, prefixes)):
            req_hyper = hyper_states[offset : offset + length].view(1, length, -1)
            req_windows = windows[offset : offset + length]
            req_emb = (
                ple.ple_embedding._reduce_rows(local_rows[idx]).view(1, length, -1)
                if local_rows is not None and local_rows[idx] is not None
                else None
            )
            out, normed = ple.prefill_ring(
                req_hyper,
                req_windows,
                page_size,
                conv_buffer=init_states[idx] if idx in init_states else None,
                embeddings=req_emb,
                add_residual=True,
            )
            outputs.append(out.squeeze(0))
            normed_2d = normed.squeeze(0)

            p_first = prefix // page_size
            p_last = (prefix + length - 1) // page_size
            for page in range(p_first, p_last + 1):
                seg_start = max(prefix, page * page_size)
                seg_end = min(prefix + length - 1, (page + 1) * page_size - 1)
                tail_start = max(seg_start, seg_end - state_len + 1)
                local_start = tail_start - prefix
                local_end = seg_end - prefix + 1
                slots = [
                    pos & (PLE_CONV_RING_SIZE - 1)
                    for pos in range(tail_start, seg_end + 1)
                ]
                page_write_rows.append(idx)
                page_write_pages.append(page)
                page_write_entries.append((slots, normed_2d[local_start:local_end]))
            terminal_page_indices.append(len(page_write_rows) - 1)
            offset += length

        write_rows_t = torch.tensor(page_write_rows, dtype=torch.long, device="cpu")
        write_pages_t = torch.tensor(page_write_pages, dtype=torch.long, device="cpu")
        write_blocks, state_writable = self._physical_blocks_for_pairs(
            state_inputs,
            PLE_STATE_TAG,
            write_rows_t,
            write_pages_t,
            int(state_pool.shape[0]),
            state_pool.device,
            **pair_kwargs,
        )

        # Ensure every active request's terminal page is allocated.
        if trusted_host_table:
            term_t = torch.tensor(terminal_page_indices, dtype=torch.long, device="cpu")
            term_ok = bool(
                (host_table[write_rows_t[term_t], write_pages_t[term_t]] > 0)
                .all()
                .item()
            )
        else:
            term_t = torch.tensor(
                terminal_page_indices, dtype=torch.long, device=state_writable.device
            )
            term_ok = bool(state_writable[term_t].all().item())
        if not term_ok and padded:
            table_check = host_table if trusted_host_table else device_table
            inactive = table_check.eq(0).all(dim=1)
            valid = state_writable[
                self._upload_int64(terminal_page_indices, state_writable.device)
            ]
            term_ok = bool((valid | inactive.to(valid.device)).all().item())
        if not term_ok:
            raise RuntimeError(
                "qwen4_exp PLE terminal page is unallocated: decode resumes "
                "from its ring slots"
            )

        # Resolve which page writes are writable without unnecessary GPU syncs.
        if trusted_host_table:
            writable_flags = [
                int(host_table[r, p]) > 0
                for r, p in zip(page_write_rows, page_write_pages)
            ]
        else:
            writable_flags = state_writable.tolist()

        dst_blocks_parts = []
        dst_slots_list = []
        src_normed_parts = []
        for entry_idx, is_writable in enumerate(writable_flags):
            if not is_writable:
                continue
            slots, src_slice = page_write_entries[entry_idx]
            count = len(slots)
            dst_blocks_parts.append(write_blocks[entry_idx].expand(count))
            dst_slots_list.extend(slots)
            src_normed_parts.append(
                src_slice.to(device=state_pool.device, dtype=state_pool.dtype)
            )

        if dst_blocks_parts:
            flat_dst = torch.cat(dst_blocks_parts, dim=0) * PLE_CONV_RING_SIZE + (
                self._upload_int64(dst_slots_list, state_pool.device)
            )
            flat_src = torch.cat(src_normed_parts, dim=0)
            state_pool.view(-1, ple.hc_hidden_size).index_copy_(0, flat_dst, flat_src)

        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def _apply_ple_decode(
        self,
        *,
        ple,
        hyper_states: torch.Tensor,
        windows: torch.Tensor,
        state_inputs: PyAttentionInputs,
        state_pool: torch.Tensor,
        page_size: int,
        graph_capture: bool,
        prefetched: torch.Tensor | None,
    ) -> torch.Tensor:
        lengths = state_inputs.input_lengths
        sequence_lengths = state_inputs.sequence_lengths
        batch = int(sequence_lengths.numel())
        if (
            batch == 0
            or int(hyper_states.shape[0]) != batch
            or int(lengths.numel()) != batch
        ):
            raise RuntimeError("qwen4_exp PLE supports single-token decode only")
        if sequence_lengths.dim() != 1 or sequence_lengths.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise RuntimeError(
                "qwen4_exp PLE decode sequence_lengths must be a 1-D integer tensor"
            )
        block_table = PLECacheViews._resolve_block_table(state_inputs, PLE_STATE_TAG)
        if block_table.device != hyper_states.device:
            block_table = block_table.to(device=hyper_states.device, non_blocking=True)

        if graph_capture:
            try:
                seq_plus_one = state_inputs.sequence_lengths_plus_1_device
            except AttributeError:
                seq_plus_one = None
            if (
                seq_plus_one is None
                or seq_plus_one.device != state_pool.device
                or seq_plus_one.dtype != torch.int32
                or int(seq_plus_one.numel()) != batch
            ):
                raise RuntimeError(
                    "qwen4_exp PLE decode Graph requires device sequence lengths"
                )
            seq_arg = seq_plus_one
            pos_offset = -1
        else:
            padded = bool(state_inputs.is_s_padded)
            if bool((sequence_lengths < (0 if padded else 1)).any().item()):
                raise RuntimeError(
                    "qwen4_exp PLE decode requires a non-empty prefill history"
                )
            eager_live = PLECacheViews.eager_live_rows(state_inputs)
            if eager_live is None:
                write_pages = torch.div(
                    sequence_lengths.to(dtype=torch.long),
                    page_size,
                    rounding_mode="floor",
                )
                self._physical_blocks(
                    state_inputs,
                    PLE_STATE_TAG,
                    write_pages,
                    int(state_pool.shape[0]),
                    state_pool.device,
                )
            else:
                live_rows_idx = [
                    r for r, ok in enumerate(eager_live.tolist()) if ok
                ]
                if live_rows_idx:
                    seq_list = sequence_lengths.tolist()
                    write_pages_list = [int(seq_list[r]) // page_size for r in live_rows_idx]
                    pair_kwargs = (
                        {"trusted_host_table": True}
                        if self._has_trusted_host_table(state_inputs)
                        else {}
                    )
                    _, writable = self._physical_blocks_for_pairs(
                        state_inputs,
                        PLE_STATE_TAG,
                        torch.tensor(live_rows_idx, dtype=torch.long, device="cpu"),
                        torch.tensor(write_pages_list, dtype=torch.long, device="cpu"),
                        int(state_pool.shape[0]),
                        state_pool.device,
                        **pair_kwargs,
                    )
                    if not bool(writable.all().item()):
                        raise RuntimeError(
                            "qwen4_exp PLE decode references an unallocated logical page"
                        )
            seq_arg = sequence_lengths.to(
                device=hyper_states.device, non_blocking=True
            ).contiguous()
            if eager_live is not None:
                seq_arg = torch.where(eager_live.to(seq_arg.device), seq_arg, 0)
            pos_offset = 0

        output = ple.decode_step_ring(
            hyper_states.view(batch, 1, -1),
            windows,
            state_pool,
            block_table,
            seq_arg,
            page_size,
            pos_offset=pos_offset,
            embeddings=prefetched,
            add_residual=True,
        )
        return output.squeeze(1)
