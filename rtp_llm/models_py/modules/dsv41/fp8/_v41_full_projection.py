"""One BF16 projection for FULL decode's same-input KV and index head weights."""

import torch

from rtp_llm.resident_weights import uses_resident_weights


@torch.no_grad()
def prepare(attn):
    if not (
        attn.is_kv_source
        and attn.is_index_source
        and attn.tp_size == 1
        and attn.compress_ratio in (1, 2)
        and (attn.head_dim, attn.index_n_heads) == (512, 32)
    ):
        return
    weights = [attn.global_wkv]
    if attn.compress_ratio == 2:
        weights.append(attn.global_wgate)
    weights.append(attn.index_weights)
    device = weights[0].device
    if device.type != "cuda" or any(
        w.device != device or w.dtype != torch.bfloat16 or not w.is_contiguous()
        for w in weights
    ):
        return
    if any(w.shape != (512, 5120) for w in weights[:-1]) or weights[-1].shape != (
        32,
        5120,
    ):
        return
    width = sum(w.shape[0] for w in weights)
    try:
        combined = attn._full_projection_weight
    except AttributeError:
        combined = None
    if combined is None or combined.device != device or combined.shape != (width, 5120):
        attn._full_projection_weight = torch.cat(weights)
    else:
        # Keep graph-captured weight addresses stable across weight reloads.
        for target, source in zip(
            combined.split([w.shape[0] for w in weights]), weights
        ):
            target.copy_(source)

    # Publish views into the graph-stable storage back to the authoritative
    # weight dictionary, so in-place weight updates also update this projection.
    from rtp_llm.utils.model_weight import W

    try:
        owner = attn._qb_weight_owner
    except AttributeError:
        owner = None
    if uses_resident_weights(owner):
        attn._full_projection_preserve_sources = True
    try:
        preserve = attn._full_projection_preserve_sources
    except AttributeError:
        preserve = False
    if preserve:
        # Keep registered tensors authoritative. prepare() refreshes the derived
        # graph allocation from these unchanged attributes after weight reload.
        return
    views = attn._full_projection_weight.split([weight.shape[0] for weight in weights])
    attn.global_wkv, attn.index_weights = views[0], views[-1]
    if attn.compress_ratio == 2:
        attn.global_wgate = views[1]
    if owner is not None:
        owner[W.v4_compressor_wkv] = views[0]
        if attn.compress_ratio == 2:
            owner[W.v4_compressor_wgate] = views[1]
        owner[W.v4_indexer_weights_proj_w] = views[-1]


def project(attn, x, *, defer_head_cast=False):
    try:
        weight = attn._full_projection_weight
    except AttributeError:
        weight = None
    if weight is None or weight.device != x.device:
        return None
    from .compressor import _linear_bf16_bf16_fp32

    projected = _linear_bf16_bf16_fp32(x.view(-1, 5120), weight)
    values = projected[:, :512]
    scores = projected[:, 512:1024] if attn.compress_ratio == 2 else values
    # The overlap path casts after issuing its independent KV writes.
    heads = projected[:, -32:]
    if not defer_head_cast:
        heads = heads.to(torch.bfloat16)
    return values, scores, heads
