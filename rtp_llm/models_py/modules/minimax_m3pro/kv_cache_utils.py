"""Tagged cache routing shared by M3Pro Prefill, Decode, and CacheStore."""

from collections.abc import Mapping

from rtp_llm.models.minimax_m3pro_kv_cache import INDEX_K_TAG, INDEX_TAIL_TAG, MAIN_KV_TAG
from rtp_llm.models_py.model_desc.block_map import get_layer_caches_for_groups

M3PRO_CACHE_TAGS = (MAIN_KV_TAG, INDEX_K_TAG, INDEX_TAIL_TAG)


def _create_write_cache_store_impl(attention_inputs, kv_cache):
    from rtp_llm.models_py.modules.factory.attention.common import (
        create_write_cache_store_impl,
    )

    return create_write_cache_store_impl(attention_inputs, kv_cache)


def get_m3pro_layer_caches(kv_cache, layer_id: int):
    """Return the Main KV, compressed Index K, and Index tail caches for one local layer."""
    return get_layer_caches_for_groups(kv_cache, layer_id, M3PRO_CACHE_TAGS)


def create_m3pro_cache_store_writer(kv_cache, attention_inputs):
    """Create a layer writer that publishes all M4 cache groups.

    CacheStore keys include both the layer and group tag. If one group has a
    store plan, all must have one; otherwise Decode would wait for a cache key
    that Prefill never publishes.
    """
    if kv_cache is None:
        return None
    if not isinstance(attention_inputs, Mapping):
        raise RuntimeError(
            "M3Pro requires tagged attention inputs for all three cache groups"
        )

    missing = [tag for tag in M3PRO_CACHE_TAGS if tag not in attention_inputs]
    if missing:
        raise RuntimeError(
            f"M3Pro attention inputs are missing cache tags {missing}; "
            f"available={list(attention_inputs)}"
        )
    writers = {
        tag: _create_write_cache_store_impl(attention_inputs[tag], kv_cache)
        for tag in M3PRO_CACHE_TAGS
    }
    active = [tag for tag, writer in writers.items() if writer is not None]
    if not active:
        return None
    if len(active) != len(M3PRO_CACHE_TAGS):
        raise RuntimeError(
            "M3Pro CacheStore must publish Main KV, Index K and its tail together; "
            f"active tags={active}"
        )

    def write_layer(layer_id: int) -> None:
        caches = get_m3pro_layer_caches(kv_cache, layer_id)
        for tag in M3PRO_CACHE_TAGS:
            writers[tag](caches[tag])

    return write_layer
