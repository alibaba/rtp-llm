"""Translate RTP-LLM runtime inputs into MiniMax-M3Pro operator metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from rtp_llm.models.minimax_m3pro_kv_cache import INDEX_K_TAG, INDEX_TAIL_TAG, MAIN_KV_TAG
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
)
from rtp_llm.models_py.modules.minimax_m3pro.index_cache import WINDOWS_PER_PAGE, WINDOW_KEY_BYTES
from rtp_llm.models_py.modules.minimax_m3pro.kv_cache_utils import (
    M3PRO_CACHE_TAGS,
    get_m3pro_layer_caches,
)
from rtp_llm.models_py.modules.minimax_m3pro.model_attention import (
    M3ProAttentionMetadata,
)
from rtp_llm.models_py.modules.minimax_m3pro.model_metadata import (
    build_query_metadata,
)


def _required_cuda_tensor(value, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or not value.is_cuda or value.numel() == 0:
        raise RuntimeError(f"M3Pro requires non-empty CUDA {name}")
    return value


def _block_table(attention_inputs, tag: str) -> torch.Tensor:
    table = getattr(attention_inputs, "kv_cache_kernel_block_id_device", None)
    if not isinstance(table, torch.Tensor) or table.numel() == 0:
        table = getattr(attention_inputs, "kv_cache_block_id_device", None)
    table = _required_cuda_tensor(table, f"{tag} block table")
    if table.ndim != 2:
        raise RuntimeError(f"M3Pro {tag} block table must be rank 2")
    return table


def _derive_query_positions(
    inputs,
    attention_inputs,
    cu_query: torch.Tensor,
    sequence_lengths: torch.Tensor,
) -> torch.Tensor:
    """Build absolute positions from authoritative device-side lengths."""
    input_ids = getattr(inputs, "input_ids", None)
    if not isinstance(input_ids, torch.Tensor) or input_ids.numel() == 0:
        raise RuntimeError(
            "M3Pro requires input_ids when global query positions are absent"
        )
    if cu_query.ndim != 1 or sequence_lengths.ndim != 1:
        raise RuntimeError("M3Pro query geometry tensors must be rank 1")
    if cu_query.shape[0] != sequence_lengths.shape[0] + 1:
        raise RuntimeError("M3Pro cumulative query lengths disagree with batch size")

    token_rows = torch.arange(
        input_ids.shape[0], device=cu_query.device, dtype=torch.int64
    )
    cu_query_i64 = cu_query.to(torch.int64)
    request_ids = torch.bucketize(token_rows, cu_query_i64[1:], right=True)
    local_offsets = token_rows - cu_query_i64[request_ids]
    query_lengths = cu_query_i64[1:] - cu_query_i64[:-1]
    if bool(attention_inputs.is_prefill):
        prefix_lengths = _required_cuda_tensor(
            getattr(attention_inputs, "prefix_lengths_device", None),
            "Prefill prefix lengths",
        ).to(torch.int64)
        positions = prefix_lengths[request_ids] + local_offsets
    else:
        starts = sequence_lengths.to(torch.int64) - query_lengths
        positions = starts[request_ids] + local_offsets
    return positions.to(torch.int32)


def _query_geometry(inputs, attention_inputs):
    positions = getattr(inputs, "combo_position_ids", None)
    if not isinstance(positions, torch.Tensor) or positions.numel() == 0:
        positions = getattr(attention_inputs, "combo_position_ids", None)

    if bool(attention_inputs.is_prefill):
        cu_query = _required_cuda_tensor(
            getattr(attention_inputs, "cu_seqlens_device", None),
            "Prefill cumulative query lengths",
        )
        prefix = _required_cuda_tensor(
            getattr(attention_inputs, "prefix_lengths_device", None),
            "Prefill prefix lengths",
        )
        query_lengths = _required_cuda_tensor(
            getattr(attention_inputs, "input_lengths_device", None),
            "Prefill input lengths",
        )
        sequence_lengths = prefix + query_lengths
    else:
        cu_query = _required_cuda_tensor(
            getattr(attention_inputs, "decode_cu_seqlens_device", None),
            "Decode cumulative query lengths",
        )
        sequence_lengths = _required_cuda_tensor(
            getattr(attention_inputs, "sequence_lengths_plus_1_device", None),
            "Decode sequence lengths including current queries",
        )
    if not isinstance(positions, torch.Tensor) or positions.numel() == 0:
        positions = _derive_query_positions(
            inputs, attention_inputs, cu_query, sequence_lengths
        )
    positions = _required_cuda_tensor(positions, "global query positions")
    if positions.ndim != 1:
        raise RuntimeError("M3Pro requires one scalar global position per token")
    return positions, cu_query, sequence_lengths


def _cache_view(cache, entry_bytes: int, tag: str) -> torch.Tensor:
    if int(cache.seq_size_per_block) != PAGE_SIZE:
        raise RuntimeError(
            f"M3Pro {tag} cache page size must be {PAGE_SIZE}, "
            f"got {cache.seq_size_per_block}"
        )
    base = cache.kv_cache_base
    if base.device.type != "cuda" and not (tag == MAIN_KV_TAG and base.is_pinned()):
        raise RuntimeError(f"M4 {tag} cache has an unsupported memory placement")
    if base.dtype != torch.uint8 or base.numel() % (PAGE_SIZE * entry_bytes):
        raise RuntimeError(f"M3Pro {tag} cache has an invalid opaque layout")
    return base.view(-1, PAGE_SIZE, entry_bytes)


def build_runtime_metadata(
    inputs,
    kv_cache,
    layer_ids: Sequence[int],
    parallelism_config=None,
) -> list[M3ProAttentionMetadata]:
    tagged = inputs.attention_inputs
    if not isinstance(tagged, Mapping) or set(tagged) != set(M3PRO_CACHE_TAGS):
        available = list(tagged) if isinstance(tagged, Mapping) else []
        raise RuntimeError(
            "M3Pro requires tagged Main KV, Index K and Index tail attention inputs; "
            f"available={available}"
        )
    main_inputs = tagged[MAIN_KV_TAG]
    index_inputs = tagged[INDEX_K_TAG]
    main_table = _block_table(main_inputs, MAIN_KV_TAG)
    index_table = _block_table(index_inputs, INDEX_K_TAG)
    positions, cu_query, sequence_lengths = _query_geometry(inputs, main_inputs)
    tail_table = _block_table(tagged[INDEX_TAIL_TAG], INDEX_TAIL_TAG)
    write_positions = positions
    write_starts = sequence_lengths - (cu_query[1:] - cu_query[:-1])
    write_row_starts = cu_query[:-1]

    if main_table.shape[0] != index_table.shape[0]:
        raise RuntimeError("M3Pro main/index block tables disagree on batch size")

    import os as _os
    if _os.environ.get("M3PRO_VERIFY_DEBUG") and bool(
        getattr(main_inputs, "is_target_verify", False)
    ) and not torch.cuda.is_current_stream_capturing():
        try:
            import sys as _sys

            _pos = positions[:10].detach().cpu().tolist()
            _cu = cu_query[:6].detach().cpu().tolist() if cu_query is not None and cu_query.numel() else None
            _sl = sequence_lengths[:6].detach().cpu().tolist()
            _t0 = main_table[0][:8].detach().cpu().tolist() if main_table.numel() else []
            _it0 = index_table[0][:8].detach().cpu().tolist() if index_table.numel() else []
            _phys = getattr(main_inputs, "kv_cache_block_id", None)
            _phys_s = (
                f"{tuple(_phys.shape)} r0={_phys[0][:6].detach().cpu().tolist()}"
                if _phys is not None and _phys.numel()
                else "None"
            )
            _iphys = getattr(index_inputs, "kv_cache_block_id", None)
            _iphys_s = (
                f"{tuple(_iphys.shape)} r0={_iphys[0][:6].detach().cpu().tolist()}"
                if _iphys is not None and _iphys.numel()
                else "None"
            )
            _blk_s = ""
            try:
                from rtp_llm.models_py.model_desc.block_map import get_layer_caches_for_groups

                for _bidx in (int(_t0[0]), int(_t0[1]) if len(_t0) > 1 else 0):
                    _c = get_layer_caches_for_groups(kv_cache, 0, (MAIN_KV_TAG, INDEX_K_TAG))
                    _base = _c[MAIN_KV_TAG].kv_cache_base
                    if 0 <= _bidx < int(_base.shape[0]):
                        _row = _base[_bidx].view(torch.uint8).float()
                        _nz = float((_row != 0).float().mean())
                        _b = _base[_bidx].view(torch.uint8)
                        _h0 = _b[0:64].cpu().numpy().tobytes().hex()
                        _h64 = _b[64:96].cpu().numpy().tobytes().hex()
                        _h256 = _b[256:288].cpu().numpy().tobytes().hex()
                        _blk_s += f" B{_bidx}:nz{_nz:.3f}h0={_h0[:48]}h64={_h64[:16]}h256={_h256[:16]}"
            except Exception as _e:
                _blk_s = f" blkerr={_e}"
            print(
                f"[M3PRO-VERIFYDBG] verify META rows={int(positions.numel())} pos_head={_pos} "
                f"cu_query={_cu} seqlens={_sl} kernel_table={tuple(main_table.shape)} "
                f"table0={_t0} phys_table={_phys_s} idx_ktable={tuple(index_table.shape)} "
                f"idx_table0={_it0} idx_phys={_iphys_s} KVBLK:{_blk_s} "
                f"RAW_SL={sequence_lengths[:4].detach().cpu().tolist()} "
                f"RAW_CUQ={cu_query[:6].detach().cpu().tolist() if cu_query is not None and cu_query.numel() else None} "
                f"RAW_POS={positions[:12].detach().cpu().tolist()}",
                file=_sys.stderr,
                flush=True,
            )
        except Exception as _e:
            import sys as _sys

            print(f"[M3PRO-VERIFYDBG] verify META logerr={_e}", file=_sys.stderr, flush=True)

    cp_context = None
    sharded_cache = None
    cp_sharded = bool(
        parallelism_config is not None
        and parallelism_config.prefill_cp_config.is_enabled()
        and parallelism_config.prefill_cp_config.kv_cache_sharded
        and int(parallelism_config.tp_size) > 1
    )
    if cp_sharded and (
        not main_inputs.is_prefill or getattr(main_inputs, "is_target_verify", False)
    ):
        raise RuntimeError("M3Pro sharded CP requires remote Decode for generation")
    cp_enabled = bool(
        parallelism_config is not None
        and bool(main_inputs.is_prefill)
        and parallelism_config.prefill_cp_config.is_enabled()
        # m31 alignment (minimax_m31_model.forward): CP prefill additionally
        # requires the request to actually carry context_parallel_info. The
        # initCapture datatype probe and warmup forwards do not carry it and
        # take the non-CP path instead of failing model construction.
        and getattr(main_inputs, "context_parallel_info", None) is not None
        # The DSpark target verify is prefill-shaped (is_prefill=True) with a
        # fixed B*(gamma+1) row geometry that must never be CP-split: on a
        # decode engine that still carries prefill_cp args, C++ handleInputs
        # attaches context_parallel_info to the verify batch, which would
        # otherwise wrongly engage the CP all-gather path here and corrupt
        # the verify logits (PyWrappedModel.h: "the verify's B*(gamma+1)
        # rows never need chunking"). Only real prompts/commits CP-split.
        and not bool(getattr(main_inputs, "is_target_verify", False))
    )
    if cp_enabled:
        cp_info = main_inputs.context_parallel_info
        from rtp_llm.models_py.modules.dsv41.cp import (
            build_cp_context_for_forward,
            build_cp_full_prefill_positions,
        )

        cp_context = build_cp_context_for_forward(
            cp_info,
            int(parallelism_config.tp_size),
            int(parallelism_config.tp_rank),
            int(positions.numel()),
            positions.device,
            prefix_lengths=getattr(main_inputs, "prefix_lengths_device", None),
            prefix_lengths_host=getattr(
                cp_info, "prefill_prefix_lengths_cpu", None
            ),
            chunk_lengths_device=getattr(main_inputs, "input_lengths_device", None),
            kv_cache_sharded=cp_sharded,
        )
        full_positions, full_requests, prefixes, full_cu = build_cp_full_prefill_positions(
            cp_context, positions.device
        )
        sequence_lengths = (
            cp_context.prefix_lengths.to(torch.int32)
            + cp_context.input_lengths_global.to(torch.int32)
        )
        if cp_sharded:
            from rtp_llm.models_py.modules.minimax_m3pro.cp_cache import (
                M3ProShardedPrefillCache,
            )

            sharded_cache = M3ProShardedPrefillCache.build(
                cp_context, full_positions, full_requests, main_table, index_table,
                getattr(main_inputs, "kv_cache_kernel_block_id", None),
                getattr(index_inputs, "kv_cache_kernel_block_id", None),
            )
            main_slots, index_slots = sharded_cache.main_slots, sharded_cache.index_slots
        else:
            main_slots = build_query_metadata(
                main_table, full_cu, full_positions, sequence_lengths, PAGE_SIZE
            ).slot_mapping
            index_slots = build_query_metadata(
                index_table, full_cu, full_positions, sequence_lengths, PAGE_SIZE
            ).slot_mapping
        write_positions, write_requests = full_positions, full_requests
        write_starts, write_row_starts = prefixes, full_cu[:-1]
        local_batch_ids = cp_context.req_id_per_token.to(torch.int32)
        local_positions = cp_context.global_positions.to(torch.int32)
    else:
        main_query = build_query_metadata(
            main_table, cu_query, positions, sequence_lengths, PAGE_SIZE
        )
        index_query = build_query_metadata(
            index_table, cu_query, positions, sequence_lengths, PAGE_SIZE
        )
        local_batch_ids = main_query.batch_ids
        local_positions = main_query.positions
        write_positions, write_requests = local_positions, local_batch_ids
        main_slots, index_slots = main_query.slot_mapping, index_query.slot_mapping
        sequence_lengths = main_query.sequence_lengths
    result = []
    for layer_id in layer_ids:
        caches = get_m3pro_layer_caches(kv_cache, layer_id)
        index_cache = _cache_view(
            caches[INDEX_K_TAG], WINDOWS_PER_PAGE * WINDOW_KEY_BYTES // PAGE_SIZE, INDEX_K_TAG
        ).view(-1, WINDOWS_PER_PAGE, WINDOW_KEY_BYTES)
        tail = caches[INDEX_TAIL_TAG]
        tail_data = _required_cuda_tensor(tail.kv_cache_base, "Index tail cache")
        tail_data = tail_data.view(torch.bfloat16).view(tail_data.shape[0], -1, 128)
        result.append(
            M3ProAttentionMetadata(
                query_batch_ids=local_batch_ids,
                query_positions=local_positions,
                sequence_lengths=sequence_lengths,
                main_block_table=main_table,
                index_block_table=index_table,
                main_slots=main_slots,
                index_slots=index_slots,
                main_cache=_cache_view(
                    caches[MAIN_KV_TAG], MAIN_ENTRY_BYTES, MAIN_KV_TAG
                ),
                index_cache=index_cache,
                index_tail=tail_data,
                tail_block_table=tail_table,
                tail_tokens_per_block=tail.seq_size_per_block,
                write_positions=write_positions.contiguous(),
                write_requests=write_requests.contiguous(),
                write_starts=write_starts.contiguous(),
                write_row_starts=write_row_starts.contiguous(),
                cp_context=cp_context,
                sharded_cache=sharded_cache,
                is_decode=(
                    not bool(main_inputs.is_prefill)
                    or bool(getattr(main_inputs, "is_target_verify", False))
                ),
            )
        )
    return result
