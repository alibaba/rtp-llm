"""DSV4 decode forward helpers — extracted from ``DeepSeekV4Model``."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import DSv4DecodeFmhaImpl
from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import (
    require_pool_tokens_per_block,
)
from rtp_llm.models_py.modules.dsv4.hc.decode_transition import (
    PendingDecodePost,
    can_defer_decode_post,
    forward_decode_layer,
)
from rtp_llm.models_py.utils.expert_load_monitor import expert_load_for_layer

_DSV4_DECODE_POOL_TAGS: Tuple[str, ...] = (
    _kv.SWA_KV,
    _kv.HCA_KV,
    _kv.INDEXER_KV,
    _kv.CSA_KV,
    _kv.CSA_STATE,
    _kv.HCA_STATE,
    _kv.INDEXER_STATE,
)


def _dsv4_kernel_tokens_per_block(kv_cache: Any) -> int:
    if kv_cache is None:
        raise RuntimeError("DSV4 decode: kv_cache is None")
    tags = _kv.group_tags(kv_cache)
    for t in _kv.DSV4_KERNEL_ROW_TAGS:
        if t not in tags:
            continue
        try:
            ksb = int(kv_cache.get_kernel_seq_size_per_block(t))
        except RuntimeError:
            continue
        if ksb > 0:
            return ksb
    raise RuntimeError(f"kernel_seq_size_per_block unavailable for {tags!r}")


def _dsv4_pool_tokens_per_block(kv_cache: Any, tag: str) -> int:
    return require_pool_tokens_per_block(kv_cache, tag=str(tag))


def build_paged_pool_specs(
    kv_cache: Optional[Any], v4: Any, max_seq_len: Optional[int] = None
) -> Dict[str, Tuple[int, int, int]]:
    if kv_cache is None or not v4.layers:
        return {}
    if max_seq_len is None:
        max_seq_len = v4.max_seq_len or (
            v4.args.max_seq_len if v4.args is not None else 0
        )
        if not max_seq_len or max_seq_len <= 0:
            raise ValueError("build_paged_pool_specs: max_seq_len required")
    ksb = _dsv4_kernel_tokens_per_block(kv_cache)
    mbpr, specs, saved, ltags = (max_seq_len + ksb - 1) // ksb + 1, {}, {}, {}
    try:
        for tag in _DSV4_DECODE_POOL_TAGS:
            for layer in v4.layers:
                attn = layer.attn
                if attn.layer_id not in ltags:
                    ltags[attn.layer_id] = {
                        c.tag for c in kv_cache.get_layer_cache_groups(attn.layer_id)
                    }
                if tag not in ltags[attn.layer_id]:
                    continue
                if id(attn) not in saved:
                    saved[id(attn)], attn._kv_cache = (attn, attn._kv_cache), kv_cache
                epb = attn._pool_entries_per_block(tag)
                if epb > 0:
                    specs[tag] = (epb, _dsv4_pool_tokens_per_block(kv_cache, tag), mbpr)
                    break
        return specs
    finally:
        for attn, pkv in saved.values():
            attn._kv_cache = pkv


def build_metadata_eager(
    v4_args: Any,
    attn_inputs: Any,
    device: torch.device,
    paged_pool_specs: Dict[str, Tuple[int, int, int]],
    kv_cache: Optional[Any] = None,
    fp8_kv_cache: bool = False,
) -> Optional[Any]:
    attn = _kv.primary_attention_inputs(attn_inputs, kv_cache)
    if attn is None:
        return None
    tv = bool(attn.is_target_verify)
    ql = 1
    if tv and attn.input_lengths.numel() > 0:
        ql = int(attn.input_lengths[0])
    bs = (
        int(attn.prefix_lengths.shape[0]) if tv else int(attn.sequence_lengths.shape[0])
    )
    if bs == 0:
        return None
    ms, pbt, pep, ptp = int(v4_args.max_seq_len), {}, {}, {}
    if paged_pool_specs:
        ptp = {t: int(s[1]) for t, s in paged_pool_specs.items()}
        for t, bt in (
            _kv.build_block_tables_for_tags(
                kv_cache, attn_inputs, paged_pool_specs.keys()
            )
            or {}
        ).items():
            pbt[t], pep[t] = bt, int(paged_pool_specs[t][0])
    w, hd, ik = int(v4_args.window_size), int(v4_args.head_dim), int(v4_args.index_topk)
    ratios = list(v4_args.compress_ratios)[: v4_args.n_layers]
    kw = dict(paged_block_tables=pbt or None, paged_pool_entries_per_block=pep or None)
    args = (ql, w, hd, ms, ratios, ik, device)
    if fp8_kv_cache:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
            build_decode_metadata_fp8,
        )

        return build_decode_metadata_fp8(
            attn, *args, paged_pool_tokens_per_block=ptp or None, **kw
        )
    from rtp_llm.models_py.modules.dsv4.decode.decode_attn_metadata import (
        build_decode_metadata,
    )

    sp = (attn.prefix_lengths if tv else attn.sequence_lengths).to(
        device=device, dtype=torch.int32
    )
    return build_decode_metadata(
        torch.clamp(sp, min=0, max=max(0, ms - ql)), *args, **kw
    )


def _embed_fn(v4: Any):
    try:
        return v4._embed
    except AttributeError:
        return v4.embed


def _norm_fn(v4: Any):
    try:
        return v4._norm
    except AttributeError:
        return v4.norm


def forward_layers(
    v4: Any,
    kv_cache: Optional[Any],
    input_ids: torch.Tensor,
    attn_metadata: Any,
    expert_token_counts: Optional[torch.Tensor] = None,
    prepare_hidden_fn: Optional[Any] = None,
) -> torch.Tensor:
    B, ql = attn_metadata.batch_size, attn_metadata.q_len_per_req
    ids = input_ids.reshape(-1)
    if prepare_hidden_fn is None:
        h = _embed_fn(v4)(ids).view(B, ql, -1).unsqueeze(2).repeat(1, 1, v4.hc_mult, 1)
    else:
        h = prepare_hidden_fn(input_ids=ids, meta=attn_metadata)
    try:
        begin_decode = v4.begin_decode
    except AttributeError:
        begin_decode = None
    if begin_decode is not None:
        begin_decode(attn_metadata)
    cids, nl = frozenset(v4.capture_aux_hidden_layer_ids), len(v4.layers)
    lfr = _profiler.make_layer_forward_range()
    for li, layer in enumerate(v4.layers):
        nxt, pres = (v4.layers[li + 1] if li + 1 < nl else None), (li in cids)
        hd = h.residual.device if type(h) is PendingDecodePost else h.device
        defer = can_defer_decode_post(layer, nxt, device=hd, preserve_output=pres)
        expert_load = expert_load_for_layer(expert_token_counts, li)
        with lfr(li):
            h = forward_decode_layer(
                layer,
                h,
                attn_metadata,
                ids,
                kv_cache=kv_cache,
                defer_post=defer,
                expert_load=expert_load,
            )
            if pres:
                if type(h) is PendingDecodePost:
                    h = h.materialize()
                v4.capture_aux_hidden(li, h)
    if type(h) is PendingDecodePost:
        h = h.materialize()
    if v4._mtp_hidden_buffer is not None:
        cg = attn_metadata.is_cuda_graph
        if cids:
            v4._note_aux_hidden_rows(h.size(0) * h.size(1), is_cuda_graph=cg)
        else:
            v4._write_mtp_hidden_buffer(
                h.flatten(-2).reshape(-1, h.size(-2) * h.size(-1)), is_cuda_graph=cg
            )
    h = v4._hc_head_reduce(h)
    bsz, ql, dim = h.shape
    return _norm_fn(v4)(h.reshape(bsz * ql, dim)).view(bsz, ql, -1)


def forward_decode(
    v4: Any,
    kv_cache: Optional[Any],
    v4_args: Any,
    inputs: Any,
    fmha_impl: Any = None,
    prepare_hidden_fn: Optional[Any] = None,
) -> Any:
    from rtp_llm.ops.compute_ops import PyModelOutputs

    ai, pdev, ids = inputs.attention_inputs, v4.embed.weight.device, inputs.input_ids
    ids = (ids.unsqueeze(0) if ids.dim() == 0 else ids).to(pdev).reshape(-1)
    is_v4 = fmha_impl is not None and DSv4DecodeFmhaImpl in type(fmha_impl).__mro__
    if is_v4:
        if fmha_impl.uses_in_graph_prepare():
            fmha_impl.update_on_device(ai)
        meta = fmha_impl.metadata
    else:
        fp8_kv = bool(v4.fp8_kv_cache)
        specs = build_paged_pool_specs(
            kv_cache, v4, max_seq_len=int(v4_args.max_seq_len)
        )
        meta = build_metadata_eager(
            v4_args, ai, pdev, specs, kv_cache=kv_cache, fp8_kv_cache=fp8_kv
        )
        if meta is None:
            return PyModelOutputs(
                torch.zeros((0, v4_args.dim), dtype=torch.bfloat16, device=pdev)
            )
    h = forward_layers(
        v4,
        kv_cache,
        ids,
        meta,
        prepare_hidden_fn=prepare_hidden_fn,
        expert_token_counts=inputs.expert_token_counts,
    )
    return PyModelOutputs(h.reshape(meta.batch_size * meta.q_len_per_req, v4_args.dim))
