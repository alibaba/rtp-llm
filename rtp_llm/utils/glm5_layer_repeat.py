"""GLM5.4's L27–54 weights run twice with separate global and local KV banks."""

import logging
from types import FunctionType, MethodType

from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer

GLM5_LOOP_LAYER_RANGE = (26, 54)
GLM5_LOOP_INDEX_TOPK = 2048
GLM5_LOOP_SWA_WINDOW = 128
GLM5_LOOP_SWA_TAG = "loop_swa_kv"
# Seven int32 TopK snapshots occupy 112 MiB at this global query budget.
GLM5_LOOP_DEFAULT_PREFILL_CHUNK_TOKENS = 2048


def glm5_loop_pass2_source_layer(config, layer_idx: int) -> int | None:
    """Identify the Pass 1 logical layer whose global KV Pass 2 reads."""
    if getattr(config, "_glm5_layer_source_ids", None) is None:
        return None
    start, stop = GLM5_LOOP_LAYER_RANGE
    if stop <= layer_idx < stop + (stop - start):
        return layer_idx - (stop - start)
    return None


def configure_glm5_layer_repeat(config):
    block = getattr(config, "_glm5_loop_layer_range", None)
    if block is None or getattr(config, "is_mtp", False):
        return
    source_ids = getattr(config, "_glm5_layer_source_ids", None)
    if source_ids is not None:
        if config.num_layers != len(source_ids):
            raise ValueError("GLM5 loop execution plan does not match num_layers")
        start, stop = GLM5_LOOP_LAYER_RANGE
        source_types = config._glm5_checkpoint_indexer_types
        if list(config.indexer_types or ()) != [
            *source_types[:stop],
            *(["shared"] * (stop - start)),
            *source_types[stop:],
        ]:
            raise ValueError("Cannot override the GLM5.4 loop DSA indexer layout")
        if (
            not config.attn_config.use_mla
            or not config.attn_config.is_sparse
            or config.attn_config.indexer_topk != GLM5_LOOP_INDEX_TOPK
            or config.attn_config.sliding_window != GLM5_LOOP_SWA_WINDOW
        ):
            raise ValueError("Cannot override the GLM5.4 loop attention geometry")
        return
    if config.model_type != "glm_5" or config.num_layers != 78:
        raise ValueError("glm5_loop_layer_range requires a 78-layer glm_5 target")
    if not config.attn_config.use_mla or not config.attn_config.is_sparse:
        raise ValueError("The GLM5 loop requires sparse MLA")
    if config.eplb_config.enable_eplb():
        raise ValueError("The GLM5 loop does not support dynamic EPLB")
    if getattr(config, "kv_cache_spec_descs", None):
        raise ValueError("Configure the GLM5 loop before building KV cache specs")
    if (
        not isinstance(block, (list, tuple))
        or len(block) != 2
        or any(type(layer_id) is not int for layer_id in block)
    ):
        raise ValueError("glm5_loop_layer_range must be a pair of integer layer IDs")
    start, stop = block
    if (start, stop) != GLM5_LOOP_LAYER_RANGE:
        raise ValueError("The GLM5.4 loop requires checkpoint layers [26, 54)")
    if getattr(config.attn_config, "indexer_topk", 0) not in (0, GLM5_LOOP_INDEX_TOPK):
        raise ValueError("The GLM5.4 loop requires index_topk=2048")
    if getattr(config.attn_config, "sliding_window", 0) not in (
        0,
        GLM5_LOOP_SWA_WINDOW,
    ):
        raise ValueError("The GLM5.4 loop requires a 128-token sliding window")
    moe_layers = list(config.moe_layer_index)
    moe_ids = set(moe_layers)
    block_ids = range(start, stop)
    if not moe_ids.issuperset(block_ids):
        raise ValueError("The GLM5 loop must contain only MoE layers")
    source_types = [
        "full" if dsa_layer_has_indexer(config, i) else "shared"
        for i in range(config.num_layers)
    ]
    # L1 and L2 have independent indexers. Starting at L3, each indexer
    # owns a four-layer group, including the first group of both Pass 1
    # and Coda. The checkpoint remains in its physical layer order.
    expected_indexer_layers = [0, 1, *range(2, config.num_layers, 4)]
    if getattr(config, "_glm_loop_checkpoint", False):
        if source_types[0] != "full":
            raise ValueError("GLM Loop requires a full indexer at physical layer 0")
        config._glm5_loop_topk_snapshots = 1 + source_types[start + 1 : stop].count(
            "full"
        )
    elif [
        i for i, kind in enumerate(source_types) if kind == "full"
    ] != expected_indexer_layers:
        raise ValueError(
            "The GLM5.4 mock loop requires the L1/L2 and L3+ four-layer DSA indexer layout"
        )
    source_ids = (*range(stop), *block_ids, *range(stop, config.num_layers))
    config._glm5_checkpoint_num_layers = config.num_layers
    config._glm5_checkpoint_moe_layers = moe_layers
    config._glm5_checkpoint_indexer_types = source_types
    config._glm5_layer_source_ids = source_ids
    config.num_layers = len(source_ids)
    config.moe_layer_index = [
        i for i, source in enumerate(source_ids) if source in moe_ids
    ]
    # Pass 2 receives the corresponding Pass 1 layer's top-k explicitly.
    # Only the checkpoint's physical layers own indexer weights and cache.
    config.indexer_types = [
        *source_types[:stop],
        *(["shared"] * (stop - start)),
        *source_types[stop:],
    ]
    config.attn_config.indexer_topk = GLM5_LOOP_INDEX_TOPK
    config.attn_config.sliding_window = GLM5_LOOP_SWA_WINDOW
    logging.info(
        "GLM5 loop layer range [%d, %d), passes=2, logical_layers=%d",
        start,
        stop,
        config.num_layers,
    )


class _CheckpointConfigView:
    """Read checkpoint topology without mutating the live C++ runtime config."""

    def __init__(self, config):
        object.__setattr__(self, "_config", config)
        object.__setattr__(
            self,
            "_overrides",
            {
                "num_layers": config._glm5_checkpoint_num_layers,
                "moe_layer_index": config._glm5_checkpoint_moe_layers,
                "indexer_types": config._glm5_checkpoint_indexer_types,
            },
        )

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        value = getattr(self._config, name)
        # Python sizing helpers must also see the checkpoint's 78 layers.
        if isinstance(value, MethodType) and isinstance(value.__func__, FunctionType):
            return value.__func__.__get__(self)
        return value

    def __setattr__(self, name, value):
        if name in self._overrides:
            self._overrides[name] = value
        else:
            setattr(self._config, name, value)


def checkpoint_layer_config(config):
    if not getattr(config, "_glm5_layer_source_ids", None):
        return config
    return _CheckpointConfigView(config)


def expand_repeated_layer_weights(config, weights):
    source_ids = getattr(config, "_glm5_layer_source_ids", None)
    if not source_ids:
        return
    if len(weights.weights) != config._glm5_checkpoint_num_layers:
        raise ValueError(
            "Load original checkpoint layers before expanding shared weights"
        )
    source_weights = weights.weights
    # Alias dictionaries too: initialization can replace/pop transformed weights.
    weights.weights = [source_weights[source] for source in source_ids]


def build_execution_layers(config, create_layer, repeat_layer):
    source_ids = getattr(config, "_glm5_layer_source_ids", None)
    if not source_ids:
        return [create_layer(i) for i in range(config.num_layers)]
    if len(source_ids) != config.num_layers:
        raise ValueError("Layer execution plan does not match runtime num_layers")
    originals = {}
    layers = []
    for logical_id, source_id in enumerate(source_ids):
        if source_id in originals:
            layer = repeat_layer(originals[source_id], logical_id)
        else:
            layer = create_layer(logical_id)
            originals[source_id] = layer
        layers.append(layer)
    return layers
