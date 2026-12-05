"""DSV4 FP8 prefill metadata broadcast helpers.

Free functions (NOT methods on ``V4Transformer``) that build the
layer-invariant prefill meta once per ``compress_ratio`` bucket
(0 = SWA-only, 4 = CSA, 128 = HCA) and broadcast each bucket's meta
to its layers' ``AttentionFP8._prefill_meta_shared``.

Lives under ``dsv4/fp8/`` because the meta build hard-assumes
FP8 KV-cache pools (``_build_shared_prefill_meta`` reads FP8-only
descriptors). Caller (``prefill/forward.py``) must gate the call with
``if v4.fp8_kv_cache:`` and supply ``AttentionFP8``-compatible layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional

import torch

from rtp_llm.models_py.modules.dsv41._profiler import record_function_range
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import cached_swa_region

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rtp_llm.models_py.modules.dsv41.fp8.attention import PrefillMeta
    from rtp_llm.models_py.modules.dsv41.prefill_workspace import PrefillWorkspace
    from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer


def _flat_optional(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None or (t.ndim == 1 and t.is_contiguous()):
        return t
    return t.reshape(-1).contiguous()


class _SwaWriteSource(NamedTuple):
    cp_ctx: Any
    slot_mapping: Any
    slot_compaction: Any
    kv_cache: Any
    block_table: Any


def _clear_v41_attention_metadata(shared: Dict) -> None:
    seen = set()
    if "layers" not in shared:
        return
    for attn in shared["layers"].values():
        try:
            workspace = attn._prefill_meta_shared.workspace
        except AttributeError:
            workspace = None
        if workspace is not None and id(workspace) not in seen:
            seen.add(id(workspace))
            workspace.clear_attention_metadata()


def release_v41_prefill_shared(shared: Dict, layer_id: Optional[int] = None) -> None:
    """Release prefill tensors after their last consumer, or at forward exit.

    Calls run on the forward stream after a complete layer. Dropping references
    preserves allocator stream ordering without a device or host synchronization.
    The layer registry and paged KV pools are not per-forward scratch.
    """
    if layer_id is None:
        for key in ("prefill_pool_ready", "prefill_state_ready"):
            pending = shared.pop(key, None)
            if pending is not None:
                # On exceptional exit, protect in-place pool/table reuse as
                # well as allocator lifetime. This only queues a GPU event wait.
                pending.wait()
        _clear_v41_attention_metadata(shared)
        for key in (
            "ced_indexer_projection",
            "global",
            "topk",
            "candidates",
            "candidate_mask",
            "prefill_candidate_mask",
            "prefill_sparse_candidates",
            "prefill_sparse_plans",
            "prefill_score_bounds",
            "prefill_chunk_meta",
            "prefill_kv_workspace",
            "prefill_index_plan",
            "prefill_meta_common",
        ):
            shared.pop(key, None)
        return

    globals_by_layer = shared["global"] if "global" in shared else {}
    topk_by_layer = shared["topk"] if "topk" in shared else {}
    unused_global = set(globals_by_layer)
    unused_topk = set(topk_by_layer)
    has_future_index_source = False
    for index, attn in shared["layers"].items():
        if index <= layer_id:
            continue
        try:
            unused_global.discard(attn.kv_source_layer_id)
        except AttributeError:
            unused_global.discard(None)
        try:
            unused_topk.discard(attn.index_source_layer_id)
        except AttributeError:
            unused_topk.discard(None)
        try:
            has_future_index_source |= bool(attn.is_index_source)
        except AttributeError:
            pass
        if not unused_global and not unused_topk and has_future_index_source:
            break
    for key, values, unused_sources, dependent_keys in (
        (
            "global",
            globals_by_layer,
            unused_global,
            ("prefill_chunk_meta", "prefill_kv_workspace"),
        ),
        ("topk", topk_by_layer, unused_topk, ("prefill_index_plan",)),
    ):
        for source in unused_sources:
            del values[source]
        if not values:
            for dependent in dependent_keys:
                removed = shared.pop(dependent, None)
                if dependent == "prefill_index_plan" and removed is not None:
                    # Final views must not extend the plan's existing lifetime
                    # into the next source group's MQA workspace allocation.
                    _clear_v41_attention_metadata(shared)

    if not has_future_index_source:
        for key in (
            "candidates",
            "candidate_mask",
            "prefill_candidate_mask",
            "prefill_sparse_candidates",
            "prefill_sparse_plans",
            "prefill_score_bounds",
        ):
            shared.pop(key, None)


def build_and_propagate_prefill_meta_fp8(
    v4: "V4Transformer",
    x_first_layer: torch.Tensor,
    start_pos: int,
    kv_cache,
    block_tables_by_type,
    *,
    sp_per_req: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    batch_size: int = 1,
    input_lengths: Optional[torch.Tensor] = None,
    prefix_lengths: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    req_id_per_token: Optional[torch.Tensor] = None,
    max_seqlen_q: int = 0,
    workspace: "PrefillWorkspace",
    first_layer: int = 0,
    reuse_write_by_region: Optional[Dict] = None,
    host_swa_tables: Optional[Dict[str, torch.Tensor]] = None,
    stop_layer: Optional[int] = None,
    fill_missing: bool = False,
) -> Dict:
    """Build the layer-invariant prefill meta once per ``compress_ratio``
    bucket and broadcast each bucket's meta to its layers'
    ``AttentionFP8._prefill_meta_shared``.

    Called from ``prefill/forward.py::forward_layers`` once at the top of
    the layer loop, gated by ``if v4.fp8_kv_cache:``.

    The first layer of each unique ratio is picked as the rep to build
    the meta. ``kv_cache`` + ``block_tables_by_type`` are temporarily
    stashed on the rep attention so ``_pool_view`` /
    ``_pool_entries_per_block`` / FP8-pool-bound checks resolve without
    threading the framework handles through every signature.

    Only remaining layers are rebuilt after CED changes the query domain.
    Returned write metadata is owned by this forward and is never a global cache.

    ``stop_layer`` excludes buckets represented only at or beyond that layer.
    Their metadata stays None until the CED compact point rebuilds it. Buckets
    spanning the boundary still share their pre-boundary representative.
    Use ``fill_missing`` to resume the same query domain after declining CED.
    """
    sp_per_req = _flat_optional(sp_per_req)
    cu_seqlens = _flat_optional(cu_seqlens)
    input_lengths = _flat_optional(input_lengths)
    prefix_lengths = _flat_optional(prefix_lengths)
    position_ids = _flat_optional(position_ids)
    req_id_per_token = _flat_optional(req_id_per_token)

    representatives: Dict[tuple, Any] = {}
    layer_buckets = []
    for index, layer in enumerate(v4.layers[first_layer:], start=first_layer):
        attn = getattr(layer, "attn", None)
        if attn is not None:
            if fill_missing and attn._prefill_meta_shared is not None:
                continue
            key = (
                int(attn.compress_ratio),
                cached_swa_region(v4, kv_cache, attn.layer_id),
            )
            if stop_layer is None or index < stop_layer:
                representatives.setdefault(key, attn)
            layer_buckets.append((attn, key))

    if fill_missing and not layer_buckets:
        return {}

    # SWA-only owns the superset metadata (common + SWA Group-1 + Group-2),
    # so build it first whenever the model has one. Compressed-only models use
    # their first ratio as the common source; later ratios still reuse the
    # ratio-independent tensors and SWA write metadata.
    ordered_ratios = sorted(representatives, key=lambda key: key[0] != 0)

    meta_by_ratio: Dict[tuple, "PrefillMeta"] = {}
    reusable_common: Dict[int, "PrefillMeta"] = {}
    reusable_query: Dict[tuple, "PrefillMeta"] = {}
    reusable_freqs_by_rope_kind: Dict[bool, "PrefillMeta"] = {}
    write_by_region: Dict = {}
    try:
        bind_legacy_freqs = v4.args.v41_config is None
    except AttributeError:
        bind_legacy_freqs = True
    # V4.1 buckets (ratios 0/2/1) build through ``AttentionV41FP8``'s SWA
    # planner override, which caches the built meta per (rope kind, input
    # identity) in the shared per-forward state. Drop that cache HERE, at the
    # top of every forward's build, so a stale entry from a previous (or
    # failed) forward can never be observed — the input-tensor identities in
    # the key are only unique while the cached meta pins them alive.
    first_attn = getattr(next(iter(v4.layers), None), "attn", None)
    first_shared = getattr(first_attn, "_shared_attention", None)
    if isinstance(first_shared, dict):
        first_shared.pop("prefill_meta_common", None)
    try:
        with record_function_range("dsv4.fp8.prefill_meta.build_all_ratios"):
            for key in ordered_ratios:
                r, swa_region = key
                attn = representatives[key]
                compressed_rope = r != 0
                from rtp_llm.models_py.modules.dsv41.fp8.attention import (
                    bind_attn_cache,
                )

                with bind_attn_cache(attn, kv_cache, block_tables_by_type):
                    reuse_write = None
                    previous = (reuse_write_by_region or {}).get(swa_region)
                    cp = getattr(attn, "_cp_ctx", None)
                    query_key = (attn.window_size, id(cp))
                    table = (block_tables_by_type or {}).get(swa_region)
                    if previous is not None and hasattr(attn, "swa_bounded_replay"):
                        old_cp = previous.cp_ctx
                        if (
                            cp is not None
                            and old_cp is not None
                            and kv_cache is not None
                            and previous.kv_cache is kv_cache
                            and table is not None
                            and previous.block_table is table
                            and cp.cp_size == old_cp.cp_size
                            and cp.cp_rank == old_cp.cp_rank
                            and cp.kv_cache_sharded == old_cp.kv_cache_sharded
                            and cp.seq_len_full == old_cp.seq_len_full
                            and cp.input_lengths_global is old_cp.input_lengths_global
                            and cp.cu_seqlens_global is old_cp.cu_seqlens_global
                            and cp.prefix_lengths is old_cp.prefix_lengths
                            and cp.input_lengths_global_host
                            == old_cp.input_lengths_global_host
                            and cp.prefix_lengths_host == old_cp.prefix_lengths_host
                        ):
                            reuse_write = previous
                    write_kwargs = (
                        {"reuse_swa_write_meta": reuse_write}
                        if reuse_write is not None
                        else {}
                    )
                    host_swa_table = (host_swa_tables or {}).get(swa_region)
                    if (
                        hasattr(attn, "swa_bounded_replay")
                        and torch.is_tensor(host_swa_table)
                        and host_swa_table.device.type == "cpu"
                        and host_swa_table.ndim == 2
                    ):
                        write_kwargs["host_swa_table"] = host_swa_table
                    with record_function_range(f"dsv4.fp8.prefill_meta.ratio_{r}"):
                        meta_by_ratio[key] = attn._build_shared_prefill_meta(
                            x_first_layer,
                            start_pos,
                            sp_per_req=sp_per_req,
                            cu_seqlens=cu_seqlens,
                            batch_size=batch_size,
                            input_lengths=input_lengths,
                            prefix_lengths=prefix_lengths,
                            position_ids=position_ids,
                            req_id_per_token=req_id_per_token,
                            max_seqlen_q=max_seqlen_q,
                            reuse_common_meta=reusable_common.get(swa_region),
                            reuse_query_meta=(
                                attn.window_size,
                                reusable_query.get(query_key),
                            ),
                            reuse_freqs_meta=reusable_freqs_by_rope_kind.get(
                                compressed_rope
                            ),
                            **write_kwargs,
                        )._replace(workspace=workspace)
                if hasattr(attn, "swa_bounded_replay") and cp is not None:
                    swa = meta_by_ratio[key].swa_meta
                    write_by_region.setdefault(
                        swa_region,
                        _SwaWriteSource(
                            cp,
                            swa.slot_mapping,
                            swa.slot_compaction,
                            kv_cache,
                            table,
                        ),
                    )
                reusable_common.setdefault(swa_region, meta_by_ratio[key])
                reusable_query.setdefault(query_key, meta_by_ratio[key])
                reusable_freqs_by_rope_kind.setdefault(
                    compressed_rope, meta_by_ratio[key]
                )

        with record_function_range("dsv4.fp8.prefill_meta.propagate"):
            for attn, key in layer_buckets:
                # Each layer owns its own compressor / indexer; freqs_cis must
                # be bound per-layer (not just on the rep). Cheap idempotent
                # is-None set.
                if bind_legacy_freqs:
                    attn._ensure_freqs_cis_bound()
                attn._set_prefill_meta_shared(meta_by_ratio.get(key))
        return write_by_region
    except BaseException:
        clear_prefill_meta_shared_fp8(v4)
        raise
    finally:
        # Bucket reuse ends here; modules retain their propagated metadata.
        # Also release the cache when a later bucket or propagation fails.
        if isinstance(first_shared, dict):
            first_shared.pop("prefill_meta_common", None)


def clear_prefill_meta_shared_fp8(v4: "V4Transformer") -> None:
    """Reverse of :func:`build_and_propagate_prefill_meta_fp8` — clears
    the per-layer ``AttentionFP8._prefill_meta_shared`` slot so a stale
    meta can't leak into the next forward."""
    for layer in v4.layers:
        attn = getattr(layer, "attn", None)
        if attn is None:
            continue
        attn._set_prefill_meta_shared(None)
