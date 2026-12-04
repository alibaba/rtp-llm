# -*- coding: utf-8 -*-
"""Helpers for expanding last-token-only MTP draft commit outputs and fused batch commit/propose."""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_CACHE_BLOCK_TABLES, MODE_DECODE, MODE_PREFILL, MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_PAIRED_HIDDENS_HANDLE, MTP_INPUT_PAIRED_HIDDEN_LENS, MTP_INPUT_PAIRED_HIDDEN_ROWS,
    MTP_INPUT_SEED_HIDDENS, MTP_INPUT_SEED_TOKENS, MTP_INPUT_SKIP_WIRE_HIDDENS, OUTPUT_LOGITS,
    OUTPUT_SAMPLED_PROBS, OUTPUT_SAMPLED_TOKENS, TensorPayload,
)


def _pack_outputs(hidden: Any, result: Any, aux_key: str, outputs_cls: Any) -> Any:
    if outputs_cls is None:
        from rtp_llm.ops.compute_ops import PyModelOutputs as outputs_cls
    aux = result[aux_key] if (type(result) is dict and aux_key in result) else None
    if aux is None:
        out = outputs_cls(hidden.contiguous())
    else:
        from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16
        out = outputs_cls(hidden.contiguous(), mtp_target_hidden_states=decode_wire_bfloat16(aux, aux_key, TensorPayload).contiguous())
    if type(result) is dict:
        from rtp_llm.tpu.engine.proxy.parallel import decode_wire_tensor
        if OUTPUT_LOGITS in result and result[OUTPUT_LOGITS] is not None:
            out.logits = decode_wire_tensor(result[OUTPUT_LOGITS], OUTPUT_LOGITS, TensorPayload).contiguous()
        if OUTPUT_SAMPLED_TOKENS in result and result[OUTPUT_SAMPLED_TOKENS] is not None:
            out.sampled_tokens = decode_wire_tensor(result[OUTPUT_SAMPLED_TOKENS], OUTPUT_SAMPLED_TOKENS, TensorPayload).contiguous()
        if OUTPUT_SAMPLED_PROBS in result and result[OUTPUT_SAMPLED_PROBS] is not None:
            out.sampled_probs = decode_wire_tensor(result[OUTPUT_SAMPLED_PROBS], OUTPUT_SAMPLED_PROBS, TensorPayload).contiguous()
    return out


def decode_target_outputs(proxy: Any, result: Any, outputs_cls: Any = None) -> Any:
    return _pack_outputs(proxy._decode_hidden(result), result, AUX_HIDDEN_STATES_KEY, outputs_cls)


def _publish_draft_prefill_kv(proxy: Any, attn: Any, attn_by_tag: Optional[Dict[str, Any]]) -> int:
    kv_cache = proxy.kv_cache
    if kv_cache is None:
        return 0
    bridge = proxy._native_pd_bridge
    if bridge is not None and bool(bridge.enabled):
        from rtp_llm.tpu.engine.proxy.kv_sync import proxy_forward_store_hook
        return 1 if proxy_forward_store_hook(proxy, attn_by_tag if attn_by_tag is not None else attn, mode=MODE_PREFILL) else 0
    writer = primary = None
    for c in [attn] + ([c for c in attn_by_tag.values() if c is not attn] if attn_by_tag is not None else []):
        cw, ci = c.cache_store_writer, c.cache_store_inputs
        if cw is not None and ci is not None:
            writer, primary = cw, c
            break
        writer = writer if writer is not None else cw
        primary = primary if primary is not None else (c if ci is not None else None)
    if writer is None or primary is None:
        return 0
    from rtp_llm.tpu.engine.proxy.kv_sync import layer_cache_groups, write_layer_kv_group
    written = 0
    for _lid, groups in layer_cache_groups(kv_cache, kv_cache.layer_count):
        for lkv in groups:
            write_layer_kv_group(writer, lkv, primary, attn_by_tag)
            written += 1
    if written:
        print(f"[native-pd] draft published layers={written}", flush=True)
    return written


def _pop_proxy_dev_handle(proxy: Any) -> Optional[int]:
    d = dir(proxy)
    if "_pop_target_dev_handle" in d:
        return proxy._pop_target_dev_handle()
    if "_pending_target_dev_handle" in d and proxy._pending_target_dev_handle is not None:
        hdl, proxy._pending_target_dev_handle = int(proxy._pending_target_dev_handle), None
        return hdl
    return None


def draft_forward_via_commit(
    proxy: Any, inputs: Any, outputs_cls: Any = None, attn_getter: Optional[Callable[[Any], Any]] = None,
    *, paired_hiddens_handle: Optional[int] = None, paired_hidden_rows: Optional[List[int]] = None,
    skip_wire_hiddens: bool = False,
) -> Any:
    if attn_getter is None:
        from rtp_llm.models_py.model_desc.block_map import get_attention_inputs_value as attn_getter
    raw_attn = attn_getter(inputs)
    attn_by_tag = raw_attn if type(raw_attn) is dict else None
    ptag = (proxy._kv_cache_tag if (proxy._kv_cache_tag and proxy._kv_cache_tag in raw_attn) else ("full" if "full" in raw_attn else next(iter(raw_attn)))) if attn_by_tag is not None else None
    attn = raw_attn[ptag] if attn_by_tag is not None else raw_attn
    tids, mode = [int(t) for t in inputs.input_ids.tolist()], MODE_PREFILL if attn.is_prefill else MODE_DECODE
    prefs, seqs, inps = (x.tolist() if x is not None else [] for x in (attn.prefix_lengths, attn.sequence_lengths, attn.input_lengths))
    n, seq_lens, q_lens = (len(seqs) or len(prefs), seqs, [1] * (len(seqs) or len(prefs))) if mode == MODE_DECODE else (len(inps), prefs[:len(inps)] + [0] * max(0, len(inps) - len(prefs)), [int(q) for q in inps])
    assert sum(q_lens) == len(tids), f"q_lens sum {sum(q_lens)} != token count {len(tids)} (mode={mode})"
    if not q_lens or any(q < 1 for q in q_lens):
        raise ValueError(f"MTP draft forward requires non-empty per-sequence q_lens >= 1, got {q_lens!r}")
    blocks = attn.kv_cache_kernel_block_id.tolist() if attn.kv_cache_kernel_block_id is not None else [[] for _ in range(n)]
    accepted, pos = [], 0
    for q in q_lens:
        accepted.append(tids[pos : pos + q])
        pos += q
    payload: Dict[str, Any] = {
        MTP_INPUT_ACCEPTED_TOKENS: accepted, MTP_INPUT_PAIRED_HIDDEN_LENS: q_lens,
        MTP_INPUT_DRAFT_BLOCK_TABLES: [[int(b) for b in row] for row in blocks],
        MTP_INPUT_DRAFT_KV_LENS: [int(s) for s in seq_lens],
    }
    if paired_hiddens_handle is None:
        paired_hiddens_handle = _pop_proxy_dev_handle(proxy)
    if paired_hiddens_handle is not None:
        payload[MTP_INPUT_PAIRED_HIDDENS_HANDLE] = int(paired_hiddens_handle)
        if paired_hidden_rows is not None:
            payload[MTP_INPUT_PAIRED_HIDDEN_ROWS] = [int(r) for r in paired_hidden_rows]
    else:
        if (hw := proxy._input_hiddens_wire(inputs)) is None:
            raise ValueError("MTP draft forward requires non-empty inputs.input_hiddens")
        payload[MTP_INPUT_PAIRED_HIDDENS] = hw
    payload["skip_greedy"] = True
    if mode == MODE_PREFILL and paired_hiddens_handle is not None and not skip_wire_hiddens:
        payload["last_only_rows"] = True
    if skip_wire_hiddens:
        payload[MTP_INPUT_SKIP_WIRE_HIDDENS] = True
    if attn_by_tag is not None:
        from rtp_llm.tpu.engine.proxy.mixed_pd import extract_cache_block_tables
        if (cbt := extract_cache_block_tables(attn_by_tag, ptag)):
            payload[INPUT_CACHE_BLOCK_TABLES] = cbt
    if inputs.multimodal_inputs is not None:
        from rtp_llm.tpu.engine.proxy.multimodal import extract_multimodal_payload
        from rtp_llm.tpu.protocol import INPUT_MM_FEATURES, INPUT_MM_FEATURE_LOCS
        mm_extra = extract_multimodal_payload(inputs, len(tids))
        if INPUT_MM_FEATURES in mm_extra:
            payload[INPUT_MM_FEATURES] = mm_extra[INPUT_MM_FEATURES]
            payload[INPUT_MM_FEATURE_LOCS] = mm_extra[INPUT_MM_FEATURE_LOCS]
    res = proxy.mtp_commit(payload)
    if mode == MODE_PREFILL:
        _publish_draft_prefill_kv(proxy, attn, attn_by_tag)
    return decode_draft_commit_outputs(res, q_lens, outputs_cls, _pack_outputs)


def expand_draft_last_outputs(res: Dict[str, Any], q_lens: Sequence[int], outputs_cls: Any) -> Any:
    import torch
    from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16

    if outputs_cls is None:
        from rtp_llm.ops.compute_ops import PyModelOutputs as outputs_cls
    lh = decode_wire_bfloat16(res["last_hidden"], "last_hidden", TensorPayload)
    total, b_sz = sum(int(q) for q in q_lens), len(q_lens)
    cu, pos = [], 0
    for q in q_lens:
        pos += int(q)
        cu.append(pos - 1)
    idx = torch.tensor(cu, dtype=torch.long)
    hid = torch.zeros((total, int(lh.shape[1])), dtype=lh.dtype)
    if b_sz > 0:
        hid.index_copy_(0, idx, lh[:b_sz])
    lm_raw = res["last_multi_hidden"] if "last_multi_hidden" in res else None
    if lm_raw is None:
        return outputs_cls(hid.contiguous())
    lm = decode_wire_bfloat16(lm_raw, "last_multi_hidden", TensorPayload)
    multi = torch.zeros((total, int(lm.shape[1])), dtype=lm.dtype)
    if b_sz > 0:
        multi.index_copy_(0, idx, lm[:b_sz])
    return outputs_cls(hid.contiguous(), mtp_target_hidden_states=multi.contiguous())


def decode_draft_commit_outputs(res: Dict[str, Any], q_lens: Sequence[int], outputs_cls: Any, pack_fn: Any) -> Any:
    if bool(res.get("last_only_rows_used", False)):
        return expand_draft_last_outputs(res, q_lens, outputs_cls)
    if bool(res.get("wire_hiddens_skipped", False)):
        import torch

        cls = outputs_cls
        if cls is None:
            from rtp_llm.ops.compute_ops import PyModelOutputs as cls
        return cls(torch.empty((0, 0), dtype=torch.bfloat16))
    from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16

    return pack_fn(decode_wire_bfloat16(res["hiddens"], "hiddens", TensorPayload), res, "multi_hiddens", outputs_cls)


def _select_group_row_idx(proxy: Any, group_count: int) -> Optional[int]:
    if proxy is None or group_count <= 1:
        return 0
    d = dir(proxy)
    tags, ktag, tmap = (proxy._native_pd_tags if "_native_pd_tags" in d else None), (proxy._kv_cache_tag if "_kv_cache_tag" in d else None), (proxy._native_pd_tag_map if "_native_pd_tag_map" in d else None)
    if not tags:
        mc = proxy.config if "config" in d else (proxy.model_config if "model_config" in d else None)
        descs = mc.kv_cache_spec_descs if (mc is not None and "kv_cache_spec_descs" in dir(mc)) else None
        if descs:
            tags = tuple(dict.fromkeys(str(desc.tag or "").strip() for lyr in descs for desc in (lyr or ()) if str(desc.tag or "").strip()))
    if tags and len(tags) == group_count:
        cands = ([ktag] if ktag else []) + ([tmap[ktag]] if (ktag and type(tmap) is dict and ktag in tmap) else []) + ["default", "mla_kv"]
        for cand in cands:
            if cand in tags:
                return list(tags).index(cand)
    return 0 if (ktag == "default" and group_count == 2) else None


def _clean_block_rows(kv_block_ids: Any, batch_size: int, proxy: Any = None) -> List[List[int]]:
    if kv_block_ids is None:
        return [[] for _ in range(batch_size)]
    raw = kv_block_ids.tolist() if "tolist" in dir(kv_block_ids) else list(kv_block_ids)
    if len(raw) == 0:
        return [[] for _ in range(batch_size)]
    is_3d = ("ndim" in dir(kv_block_ids) and int(kv_block_ids.ndim) == 3) or (
        type(raw[0]) in (list, tuple)
        and (
            (len(raw[0]) > 0 and type(raw[0][0]) in (list, tuple))
            or (batch_size == 0 and all(type(g) in (list, tuple) and len(g) == 0 for g in raw))
        )
    )
    if is_3d:
        if len(raw) != 1:
            idx = 0 if (batch_size == 0 and all(len(g) == 0 for g in raw)) else _select_group_row_idx(proxy, len(raw))
            if idx is None:
                raise ValueError(f"3D draft kv_block_ids must have group dim 1, got {len(raw)}")
            raw = raw[idx]
        else:
            raw = raw[0]
    if len(raw) != batch_size:
        raise ValueError(f"draft kv_block_ids row count {len(raw)} != batch {batch_size}")
    return [[int(b) for b in row] for row in raw]


def check_draft_write_span(
    block_rows: Sequence[Sequence[int]],
    seq_lens: Sequence[int],
    extra_tokens_per_row: Sequence[int],
    block_size: int,
) -> bool:
    bs = max(1, int(block_size))
    for row, sl, extra in zip(block_rows, seq_lens, extra_tokens_per_row):
        end_tok = int(sl) + int(extra)
        if end_tok <= 0:
            continue
        needed = (end_tok + bs - 1) // bs
        if len(row) < needed:
            return False
        for k in range(needed):
            if int(row[k]) < 0:
                return False
    return True


def _proxy_block_size(proxy: Any) -> int:
    d = dir(proxy)
    ps = proxy._page_size if "_page_size" in d else None
    if type(ps) is int and ps > 0:
        return ps
    mc = proxy.config if "config" in d else (proxy.model_config if "model_config" in d else None)
    ac = mc.attn_config if (mc is not None and "attn_config" in dir(mc)) else None
    tpb = ac.tokens_per_block if (ac is not None and "tokens_per_block" in dir(ac)) else None
    return int(tpb) if (type(tpb) is int and tpb > 0) else 16


def _seed_row_key(block_row: Sequence[int], kv_len: int, d0_token: int) -> Tuple[int, int, int]:
    first_blk = int(block_row[0]) if block_row else -1
    return (first_blk, int(kv_len), int(d0_token))


_MAX_PENDING_SEED_ENTRIES = 256


def _normalize_seed_wire(seed_wire: Any, batch_size: int) -> Any:
    if type(seed_wire) is not tuple or len(seed_wire) != 3:
        return seed_wire
    raw_bytes, dt_str, raw_shape = seed_wire
    shape = [int(d) for d in raw_shape]
    if len(shape) == 3 and shape[0] == 1 and shape[1] >= batch_size:
        shape = [shape[1], shape[2]]
    elif len(shape) == 3 and shape[1] == 1 and shape[0] >= batch_size:
        shape = [shape[0], shape[2]]
    return (raw_bytes, str(dt_str), shape)


def _store_pending_seed_hiddens(
    proxy: Any,
    clean_rows: Sequence[Sequence[int]],
    after_kv_lens: Sequence[int],
    d0_rows: Sequence[Sequence[int]],
    seed_wire: Any,
) -> None:
    batch_size = len(d0_rows)
    norm_wire = _normalize_seed_wire(seed_wire, batch_size)
    proxy._pending_seed_hiddens = norm_wire
    if type(norm_wire) is not tuple or len(norm_wire) != 3:
        return
    raw_bytes, dt_str, shape = norm_wire
    if batch_size <= 0 or type(raw_bytes) not in (bytes, bytearray) or not shape or int(shape[0]) < batch_size:
        return
    total_rows = int(shape[0])
    if len(raw_bytes) % total_rows != 0:
        return
    row_stride = len(raw_bytes) // total_rows
    tail_shape = [int(d) for d in shape[1:]]
    if total_rows > batch_size:
        proxy._pending_seed_hiddens = (bytes(raw_bytes[: batch_size * row_stride]), str(dt_str), [batch_size, *tail_shape])
    seed_map = proxy._pending_seed_hiddens_map if "_pending_seed_hiddens_map" in dir(proxy) else {}
    for b in range(batch_size):
        key = _seed_row_key(clean_rows[b], after_kv_lens[b], d0_rows[b][0])
        row_wire = (bytes(raw_bytes[b * row_stride : (b + 1) * row_stride]), str(dt_str), [1, *tail_shape])
        seed_map.setdefault(key, []).append(row_wire)
    while len(seed_map) > _MAX_PENDING_SEED_ENTRIES:
        seed_map.pop(next(iter(seed_map)), None)
    proxy._pending_seed_hiddens_map = seed_map


def _clear_matching_seed_keys(proxy: Any, clean_rows: Sequence[Sequence[int]], seq_lens: Sequence[int], seeds: Sequence[int]) -> None:
    if "_pending_seed_hiddens_map" in dir(proxy) and proxy._pending_seed_hiddens_map:
        seed_map = proxy._pending_seed_hiddens_map
        for b in range(len(seeds)):
            key = _seed_row_key(clean_rows[b], seq_lens[b], seeds[b])
            if key in seed_map and seed_map[key]:
                seed_map[key].pop(0)
                if not seed_map[key]:
                    seed_map.pop(key, None)
        if not seed_map and "_pending_seed_hiddens" in dir(proxy):
            proxy._pending_seed_hiddens = None
    elif "_pending_seed_hiddens" in dir(proxy):
        proxy._pending_seed_hiddens = None


def _pop_pending_seed_hiddens(
    proxy: Any, clean_rows: Sequence[Sequence[int]], seq_lens: Sequence[int], seeds: Sequence[int]
) -> Any:
    batch_size = len(seeds)
    d = dir(proxy)
    seed_map = proxy._pending_seed_hiddens_map if "_pending_seed_hiddens_map" in d else None
    if not seed_map or batch_size <= 0:
        return None
    keys = [_seed_row_key(clean_rows[b], seq_lens[b], seeds[b]) for b in range(batch_size)]
    if not all(k in seed_map and len(seed_map[k]) >= need for k, need in Counter(keys).items()):
        return None
    rows = [seed_map[k].pop(0) for k in keys]
    for k in keys:
        if k in seed_map and not seed_map[k]:
            seed_map.pop(k, None)
    if not seed_map and "_pending_seed_hiddens" in d:
        proxy._pending_seed_hiddens = None
    dt0, shp0 = rows[0][1], rows[0][2]
    if all(r[1] == dt0 and r[2] == shp0 for r in rows):
        return (b"".join(r[0] for r in rows), dt0, [batch_size, *shp0[1:]])
    return None


def _encode_bf16_wire(tensor: Any) -> Tuple[bytes, str, List[int]]:
    import torch

    cpu = tensor.detach().cpu()
    if cpu.dtype != torch.bfloat16:
        cpu = cpu.to(torch.bfloat16)
    cpu = cpu.contiguous()
    return (cpu.view(torch.uint16).numpy().tobytes(), "bfloat16", [int(d) for d in cpu.shape])


def _compact_verify_hiddens(target_hiddens: Any, accept_len_list: Sequence[int], verify_width: int) -> Any:
    import torch

    batch_size = len(accept_len_list)
    total_acc = sum(int(x) for x in accept_len_list)
    if int(target_hiddens.shape[0]) == total_acc:
        return target_hiddens
    if verify_width > 0 and int(target_hiddens.shape[0]) == batch_size * verify_width:
        slices = [target_hiddens.narrow(0, b * verify_width, int(accept_len_list[b])) for b in range(batch_size)]
        return torch.cat(slices, 0).contiguous() if slices else target_hiddens
    raise ValueError(
        f"target_hiddens rows {int(target_hiddens.shape[0])} mismatch accepted sum {total_acc} (verify_width={verify_width})"
    )


def _build_mtp_round_payload(
    proxy: Any,
    accept_tokens: Any,
    accept_len: Any,
    target_hiddens: Any,
    kv_block_ids: Any,
    seq_lens: Any,
    propose_steps: int,
) -> Tuple[Dict[str, Any], Optional[int], bool, List[List[int]], List[int], List[int], int, int]:
    acc_rows = accept_tokens.detach().cpu().tolist()
    acc_lens = [int(x) for x in accept_len.detach().cpu().reshape(-1).tolist()]
    seq_lens_list = [int(x) for x in seq_lens.detach().cpu().reshape(-1).tolist()]
    batch_size = len(acc_lens)
    if len(acc_rows) != batch_size or len(seq_lens_list) != batch_size:
        raise ValueError(
            f"mtp_commit_and_propose_batch batch mismatch: rows={len(acc_rows)} lens={batch_size} seq_lens={len(seq_lens_list)}"
        )
    accepted = [[int(t) for t in acc_rows[b][: int(acc_lens[b])]] for b in range(batch_size)]
    raw_rows = _clean_block_rows(kv_block_ids, batch_size, proxy=proxy)
    steps = int(propose_steps)
    extra_per_row = [int(acc_lens[b]) + steps for b in range(batch_size)]
    full_span_ok = check_draft_write_span(raw_rows, seq_lens_list, extra_per_row, _proxy_block_size(proxy))
    clean_rows = [[max(0, int(v)) for v in row] for row in raw_rows]
    paired_handle: Optional[int] = _pop_proxy_dev_handle(proxy)
    payload: Dict[str, Any] = {
        MTP_INPUT_ACCEPTED_TOKENS: accepted,
        MTP_INPUT_PAIRED_HIDDEN_LENS: acc_lens,
        MTP_INPUT_DRAFT_BLOCK_TABLES: clean_rows,
        MTP_INPUT_DRAFT_KV_LENS: seq_lens_list,
        MTP_INPUT_NUM_TOKENS: steps if full_span_ok else 1,
    }
    verify_width = len(acc_rows[0]) if acc_rows else 0
    if paired_handle is not None:
        payload[MTP_INPUT_PAIRED_HIDDENS_HANDLE] = paired_handle
        if verify_width > 0 and sum(acc_lens) != batch_size * verify_width:
            payload[MTP_INPUT_PAIRED_HIDDEN_ROWS] = [
                b * verify_width + j for b in range(batch_size) for j in range(acc_lens[b])
            ]
    else:
        if target_hiddens is None or int(target_hiddens.numel()) == 0:
            raise ValueError("mtp_commit_and_propose_batch requires paired_hiddens_handle or non-empty target_hiddens")
        compact_h = _compact_verify_hiddens(target_hiddens, acc_lens, verify_width)
        payload[MTP_INPUT_PAIRED_HIDDENS] = _encode_bf16_wire(compact_h)
    return payload, paired_handle, full_span_ok, clean_rows, seq_lens_list, acc_lens, batch_size, steps


def _decode_mtp_round_result(
    proxy: Any,
    res: Dict[str, Any],
    clean_rows: List[List[int]],
    seq_lens_list: List[int],
    acc_lens: List[int],
    batch_size: int,
    steps: int,
    full_span_ok: bool,
) -> Tuple[Any, bool]:
    import torch

    dt_rows = res["draft_tokens"][:batch_size]
    if not full_span_ok:
        seed_wire = res["draft_hiddens"] if ("draft_hiddens" in res and res["draft_hiddens"] is not None) else (res["last_hidden"] if "last_hidden" in res else None)
        d0_rows = [[int(row[0])] for row in dt_rows]
        after_kv_lens = [seq_lens_list[b] + acc_lens[b] for b in range(batch_size)]
        _store_pending_seed_hiddens(proxy, clean_rows, after_kv_lens, d0_rows, seed_wire)
        return torch.tensor(d0_rows, dtype=torch.int32), True
    if "_pending_seed_hiddens_map" not in dir(proxy) or not proxy._pending_seed_hiddens_map:
        proxy._pending_seed_hiddens = None
    toks = [[int(t) for t in row[:steps]] for row in dt_rows]
    return torch.tensor(toks, dtype=torch.int32), False


def mtp_commit_and_propose_batch(
    proxy: Any,
    accept_tokens: Any,
    accept_len: Any,
    target_hiddens: Any,
    kv_block_ids: Any,
    seq_lens: Any,
    propose_steps: int,
) -> Tuple[Any, bool]:
    payload, paired_handle, full_span_ok, clean_rows, seq_lens_list, acc_lens, batch_size, steps = _build_mtp_round_payload(
        proxy, accept_tokens, accept_len, target_hiddens, kv_block_ids, seq_lens, propose_steps
    )
    res = proxy.mtp_commit_and_propose(payload, skip_wire_hiddens=full_span_ok, paired_hiddens_handle=paired_handle)
    return _decode_mtp_round_result(proxy, res, clean_rows, seq_lens_list, acc_lens, batch_size, steps, full_span_ok)


def mtp_round_submit_batch(
    proxy: Any,
    accept_tokens: Any,
    accept_len: Any,
    target_hiddens: Any,
    kv_block_ids: Any,
    seq_lens: Any,
    propose_steps: int,
    *,
    seed_tokens_from_future_map: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    payload, paired_handle, full_span_ok, clean_rows, seq_lens_list, acc_lens, batch_size, steps = _build_mtp_round_payload(
        proxy, accept_tokens, accept_len, target_hiddens, kv_block_ids, seq_lens, propose_steps
    )
    ack = proxy.mtp_round_submit(
        payload, skip_wire_hiddens=full_span_ok, defer_round_ids=True,
        paired_hiddens_handle=paired_handle, seed_tokens_from_future_map=seed_tokens_from_future_map,
    )
    ctx = {
        "clean_rows": clean_rows, "seq_lens_list": seq_lens_list, "acc_lens": acc_lens,
        "batch_size": batch_size, "steps": steps, "full_span_ok": full_span_ok,
    }
    return int(ack["handle"]), ctx


def mtp_round_fetch_batch(
    proxy: Any,
    handle: int,
    round_ctx: Dict[str, Any],
    *,
    block: bool = True,
    timeout_ms: Optional[int] = None,
) -> Optional[Tuple[Any, bool]]:
    kw: Dict[str, Any] = {"block": bool(block)}
    if timeout_ms is not None:
        kw["timeout_ms"] = int(timeout_ms)
    res = proxy.mtp_round_fetch(int(handle), **kw)
    if "ready" in res and res["ready"] is False:
        return None
    round_out = res["result"] if ("result" in res and type(res["result"]) is dict) else res
    return _decode_mtp_round_result(
        proxy, round_out, round_ctx["clean_rows"], round_ctx["seq_lens_list"],
        round_ctx["acc_lens"], int(round_ctx["batch_size"]), int(round_ctx["steps"]), bool(round_ctx["full_span_ok"]),
    )


def mtp_propose_batch(
    proxy: Any,
    seed_tokens: Any,
    seed_hiddens: Any,
    kv_block_ids: Any,
    seq_lens: Any,
    propose_steps: int,
) -> Any:
    import torch

    seeds = [int(t) for t in seed_tokens.detach().cpu().reshape(-1).tolist()]
    batch_size = len(seeds)
    steps = int(propose_steps)
    if steps <= 0:
        return torch.empty((batch_size, 0), dtype=torch.int32)
    raw_rows = _clean_block_rows(kv_block_ids, batch_size, proxy=proxy)
    clean_rows = [[max(0, int(v)) for v in row] for row in raw_rows]
    seq_lens_list = [int(x) for x in seq_lens.detach().cpu().reshape(-1).tolist()]
    if seed_hiddens is not None and int(seed_hiddens.numel()) > 0:
        seed_wire = _encode_bf16_wire(seed_hiddens)
        _clear_matching_seed_keys(proxy, clean_rows, seq_lens_list, seeds)
    elif (seed_wire := _pop_pending_seed_hiddens(proxy, clean_rows, seq_lens_list, seeds)) is None:
        raise ValueError("mtp_propose_batch requires non-empty seed_hiddens or cached _pending_seed_hiddens")

    res = proxy.mtp_propose(
        {
            MTP_INPUT_SEED_TOKENS: seeds,
            MTP_INPUT_SEED_HIDDENS: seed_wire,
            MTP_INPUT_DRAFT_BLOCK_TABLES: clean_rows,
            MTP_INPUT_DRAFT_KV_LENS: seq_lens_list,
            MTP_INPUT_NUM_TOKENS: steps,
        }
    )
    toks = [[int(t) for t in row[:steps]] for row in res["draft_tokens"][:batch_size]]
    return torch.tensor(toks, dtype=torch.int32)
