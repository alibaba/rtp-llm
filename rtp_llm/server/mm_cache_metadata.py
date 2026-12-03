"""Shared ViT hash lookup/submission for HTTP and gRPC entry points."""

import logging
import sys
from array import array
from dataclasses import dataclass
from typing import Optional, Sequence

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.mm_download_domains import check_download_urls
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MultimodalHashResponsePB
from rtp_llm.metrics import AccMetrics
from rtp_llm.multimodal.greennet_hook import inspection_fields
from rtp_llm.multimodal.vit_metrics import report_vit_phase
from rtp_llm.telemetry import vit_media

MAX_METADATA_KEYS = 256
MAX_METADATA_ROWS = 1048576
MAX_METADATA_BYTES = 16 * 1024 * 1024


MM_CACHE_SNAPSHOT_MAX_KEYS = 100000
MM_CACHE_SNAPSHOT_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class MMRoutingSnapshot:
    """Frontend-side ViT expansion result for an early first packet.

    ``prompt_token_num`` is the expanded prompt length (text + media tokens);
    ``split_sizes`` holds each media item's token count and ``feature_hashes``
    is the flattened per-token hash tensor, so ``sum(split_sizes)`` must equal
    ``len(feature_hashes)``.
    """

    prompt_token_num: int
    split_sizes: tuple[int, ...]
    feature_hashes: tuple[int, ...]


def snapshot_from_metadata(
    keys: Sequence[str],
    metadata: Optional[dict],
    prompt_token_num: int,
) -> Optional[MMRoutingSnapshot]:
    """Build a snapshot only when every requested key has complete hashes."""
    if metadata is None:
        return None
    entries = {entry["key"]: entry for entry in metadata.get("entries", [])}
    split_sizes: list[int] = []
    feature_hashes: list[int] = []
    for key in keys:
        entry = entries.get(key)
        if entry is None or not entry.get("hash_hit", entry.get("hit", False)):
            return None
        sizes = entry.get("split_size") or []
        hashes = entry.get("feature_hashes") or []
        if not sizes or sum(sizes) != len(hashes):
            return None
        split_sizes.extend(int(size) for size in sizes)
        feature_hashes.extend(int(value) for value in hashes)
    if not split_sizes:
        return None
    return MMRoutingSnapshot(
        prompt_token_num=int(prompt_token_num),
        split_sizes=tuple(split_sizes),
        feature_hashes=tuple(feature_hashes),
    )


def get_mm_cache_keys(engine, max_keys=MM_CACHE_SNAPSHOT_MAX_KEYS):
    """Snapshot routing hashes and resident tiers without reading tensor data."""
    if engine is None or engine.is_proxy_mode:
        raise NotImplementedError("worker-local cache required")
    hash_key_cache = engine._hash_key_cache
    keys = hash_key_cache.keys(limit=max_keys)
    worker_instance = hash_key_cache.instance_id
    tiers = engine._embedding_cache.resident_tiers(limit=max_keys)
    # Keep recent routing hashes first, then fill the snapshot with embeddings.
    selected = set(keys)
    for key in tiers:
        if len(selected) >= max_keys:
            break
        selected.add(key)
    tiers = {key: tier for key, tier in tiers.items() if key in selected}
    return {
        "worker_instance": worker_instance,
        "keys": keys,
        "gpu_embedding_keys": [key for key, tier in tiers.items() if tier == "gpu"],
        "cpu_embedding_keys": [key for key, tier in tiers.items() if tier == "cpu"],
    }


def get_mm_cache_metadata(
    engine,
    keys,
    inputs=None,
    timeout_ms=120000,
    user_id="",
    service_name="",
    cancellation_event=None,
    binary_hashes=False,
    external_request_id="",
    region=None,
    input_inspection_enabled=None,
    defer_inspection=False,
    inspection_lifetime_ms=0,
    inspection_request_id=0,
):
    if engine is None or engine.is_proxy_mode:
        # Routing metadata belongs to the exact worker selected by FlexLB.
        raise NotImplementedError("worker-local cache required")
    if len(keys) > MAX_METADATA_KEYS:
        raise ValueError("too many multimodal cache keys")
    if any(not key or len(key) > 4096 for key in keys):
        raise ValueError("invalid multimodal cache key")
    if timeout_ms <= 0:
        raise ValueError("multimodal hash timeout must be positive")
    if inputs is not None:
        if len(inputs.multimodal_inputs) > MAX_METADATA_KEYS:
            raise ValueError("too many multimodal inputs")
        check_download_urls(item.multimodal_url for item in inputs.multimodal_inputs)
    cache = engine._hash_key_cache
    try:
        metadata = cache.metadata(
            keys, engine._embedding_cache, binary_hashes=binary_hashes
        )
    except ValueError as error:
        raise OverflowError(str(error)) from error
    # Only the key-only probe measures residency. A fill rechecks the same keys,
    # and inspection can require a new verdict even when hashes are resident.
    if inputs is None:
        key_hits = {entry["key"]: entry["hash_hit"] for entry in metadata["entries"]}
        hits = sum(key_hits.values())
        misses = len(key_hits) - hits
        if hits:
            report_vit_phase(AccMetrics.VIT_HASH_KEY_CACHE_HIT_QPS_METRIC, hits, {})
        if misses:
            report_vit_phase(AccMetrics.VIT_HASH_KEY_CACHE_MISS_QPS_METRIC, misses, {})

    greennet_enabled = (
        engine._greennet_enabled() if hasattr(engine, "_greennet_enabled") else False
    )
    # A request-level disable wins over the process configuration; enable and
    # unset both follow it (enable still requires the provider to be on).
    inspection_enabled = (
        greennet_enabled if input_inspection_enabled is not False else False
    )
    if not inspection_enabled:
        metadata["input_inspection_disabled"] = True
    fields = inspection_fields.get()
    policy_cache = (
        inspection_enabled
        and fields is not None
        and not getattr(
            getattr(engine, "mm_part", None),
            "inspection_verdict_is_request_scoped",
            False,
        )
        and hasattr(engine, "_inspection")
    )
    if policy_cache:
        for entry in metadata["entries"]:
            entry["greennet_passed"] = bool(
                entry["hash_hit"] and engine._inspection.routing_approved(entry["key"])
            )
    ticket = inputs.inspection_ticket if inputs is not None else ""
    if (
        defer_inspection
        and inputs is None
        and keys
        and inspection_enabled
        and getattr(engine, "supports_deferred_inspection", lambda: False)()
    ):
        ticket = engine._inspection.tickets.open(
            metadata["entries"], inspection_lifetime_ms / 1000, inspection_request_id
        )
    if ticket:
        if not inspection_enabled or not engine.supports_deferred_inspection():
            raise RuntimeError("Deferred inspection unavailable")
        metadata["inspection_ticket"] = ticket
        for entry in metadata["entries"]:
            if entry.get("greennet_passed"):
                engine._inspection.tickets.bind(
                    ticket,
                    entry["key"],
                    entry["entry_generation"],
                    None,
                    inputs.request_id if inputs is not None else inspection_request_id,
                )
    elif inspection_enabled:
        request_scoped = engine._request_scoped_inspection() and not policy_cache
        for entry in metadata["entries"]:
            # A scoped verdict can only authorize the call that obtained it.
            if request_scoped or not entry.get("greennet_passed", False):
                entry.update(hit=False, hash_hit=False, greennet_passed=False)
                for field in (
                    "feature_hashes",
                    "split_size",
                    "entry_generation",
                    "routing_segments",
                ):
                    entry.pop(field, None)
    missing = {entry["key"] for entry in metadata["entries"] if not entry["hash_hit"]}
    if ticket and inputs is not None:
        missing.update(
            entry["key"]
            for entry in metadata["entries"]
            if not entry.get("greennet_passed")
        )
    if not missing or inputs is None:
        return metadata

    from rtp_llm.multimodal.multimodal_util import trans_mm_input

    if any(
        not item.multimodal_url or item.multimodal_tensor.ByteSize()
        for item in inputs.multimodal_inputs
    ):
        raise ValueError("hash submission requires URL inputs without tensors")
    original_inputs = trans_mm_input(inputs)
    by_key = {item.cache_key(): item for item in original_inputs}
    if not missing.issubset(by_key) or not by_key.keys() <= set(keys):
        raise ValueError("multimodal inputs do not match requested cache keys")
    missing_keys = [key for key in dict.fromkeys(keys) if key in missing]
    kwargs = (
        {"cancellation_event": cancellation_event}
        if cancellation_event is not None
        else {}
    )
    if ticket:
        kwargs["inspection_ticket"] = ticket
    with vit_media.original_input_indices(original_inputs):
        results = engine.get_embedding_result(
            [by_key[key] for key in missing_keys],
            request_id=inputs.request_id,
            timeout_ms=timeout_ms,
            hashes_only=True,
            user_id=user_id,
            service_name=service_name,
            external_request_id=external_request_id,
            region=region,
            input_inspection_enabled=input_inspection_enabled,
            **kwargs,
        )
    if len(results) != len(missing_keys):
        raise FtRuntimeException(
            ExceptionType.MM_PROCESS_ERROR, "ViT returned incomplete feature hashes"
        )
    tiers = engine._embedding_cache.resident_tiers(missing_keys)
    completed = {}
    total_rows = sum(
        sum(entry.get("split_size", []))
        for entry in metadata["entries"]
        if entry["key"] not in missing
    )
    for key, result in zip(missing_keys, results):
        hashes = result.feature_hashes
        if not hashes or any(h.numel() == 0 for h in hashes):
            raise FtRuntimeException(
                ExceptionType.MM_PROCESS_ERROR, "ViT returned no feature hashes"
            )
        sizes = [h.numel() for h in hashes]
        total_rows += sum(sizes)
        if total_rows > MAX_METADATA_ROWS:
            raise OverflowError("multimodal metadata response exceeds row limit")
        if policy_cache and not ticket:
            engine._inspection.remember_routing_approval(by_key[key], fields)
        completed[key] = {
            "key": key,
            "hit": True,
            "hash_hit": True,
            "greennet_passed": bool(inspection_enabled and not ticket),
            "embedding_hit": key in tiers,
            "embedding_tier": tiers.get(key),
            "split_size": sizes,
            "feature_hashes": (
                b"".join(
                    tensor.numpy().astype("<i4", copy=False).tobytes()
                    for tensor in hashes
                )
                if binary_hashes
                else [int(h) for tensor in hashes for h in tensor.tolist()]
            ),
        }
        routing_segments = getattr(result, "routing_segments", ())
        if routing_segments:
            completed[key]["routing_segments"] = [
                segment.to_metadata() for segment in routing_segments
            ]
    metadata["entries"] = [
        completed.get(entry["key"], entry) for entry in metadata["entries"]
    ]
    return metadata


def metadata_to_proto(metadata):
    response = MultimodalHashResponsePB(
        worker_instance=metadata["worker_instance"],
        inspection_ticket=metadata.get("inspection_ticket", ""),
        input_inspection_disabled=metadata.get("input_inspection_disabled", False),
    )
    for entry in metadata["entries"]:
        response_entry = response.entries.add(
            key=entry["key"],
            hash_hit=entry.get("hash_hit", entry.get("hit", False)),
            embedding_hit=entry.get("embedding_hit", False),
            embedding_tier=entry.get("embedding_tier") or "",
            greennet_passed=entry.get("greennet_passed", False),
            entry_generation=entry.get("entry_generation") or "",
            split_size=entry.get("split_size", []),
            feature_hashes=entry.get("feature_hashes", b""),
        )
        for sidecar in entry.get("routing_segments", ()):
            segment = response_entry.routing_segments.add(
                prefix_ids=sidecar["prefix_ids"], suffix_ids=sidecar["suffix_ids"]
            )
            segment.position_grid.height = sidecar["grid_height"]
            segment.position_grid.width = sidecar["grid_width"]
    if response.ByteSize() > MAX_METADATA_BYTES:
        raise OverflowError("multimodal metadata response exceeds byte limit")
    return response


def metadata_from_proto(response):
    """Keep hashes in a four-byte array instead of allocating Python ints."""
    if len(response.entries) > MAX_METADATA_KEYS:
        raise ValueError("too many multimodal metadata entries")
    entries = []
    total_rows = 0
    for entry in response.entries:
        hashes = array("i")
        hashes.frombytes(entry.feature_hashes)
        if sys.byteorder != "little":
            hashes.byteswap()
        sizes = list(entry.split_size)
        if entry.hash_hit and (
            not sizes or any(n == 0 for n in sizes) or sum(sizes) != len(hashes)
        ):
            raise ValueError("invalid multimodal hash segment lengths")
        total_rows += len(hashes)
        if total_rows > MAX_METADATA_ROWS:
            raise ValueError("multimodal metadata response exceeds row limit")
        segments = []
        if entry.routing_segments:
            if not entry.hash_hit or len(entry.routing_segments) != len(sizes):
                raise ValueError("invalid ViT routing segment count")
            for count, segment in zip(sizes, entry.routing_segments):
                height, width = (
                    segment.position_grid.height,
                    segment.position_grid.width,
                )
                if height <= 0 or width <= 0 or height * width != count:
                    raise ValueError("invalid ViT routing grid")
                if any(
                    token < 0 for token in (*segment.prefix_ids, *segment.suffix_ids)
                ):
                    raise ValueError("invalid ViT routing text tokens")
                segments.append(
                    {
                        "grid_height": height,
                        "grid_width": width,
                        "prefix_ids": tuple(segment.prefix_ids),
                        "suffix_ids": tuple(segment.suffix_ids),
                    }
                )
        entries.append(
            {
                "key": entry.key,
                "hit": entry.hash_hit,
                "hash_hit": entry.hash_hit,
                "embedding_hit": entry.embedding_hit,
                "embedding_tier": entry.embedding_tier or None,
                "greennet_passed": entry.greennet_passed,
                "entry_generation": entry.entry_generation,
                "split_size": sizes,
                "feature_hashes": hashes,
            }
        )
        if segments:
            entries[-1]["routing_segments"] = segments
    return {
        "worker_instance": response.worker_instance,
        **(
            {"input_inspection_disabled": True}
            if response.input_inspection_disabled
            else {}
        ),
        **(
            {"inspection_ticket": response.inspection_ticket}
            if response.inspection_ticket
            else {}
        ),
        "entries": entries,
    }
