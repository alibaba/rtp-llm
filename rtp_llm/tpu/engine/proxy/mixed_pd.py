# -*- coding: utf-8 -*-
"""Engine-side forward payload assembly, dispatch, and mixed prefill+decode helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import logging

import torch

from ...protocol import (
    DEVICE_HIDDEN_HANDLE_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE,
    INPUT_NEED_ALL_LOGITS, INPUT_POSITIONS, INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS, MODE_DECODE, MODE_MIXED, MODE_PREFILL, MTP_INPUT_SEED_HIDDENS,
    MTP_INPUT_SEED_HIDDENS_HANDLE, WIRE_HIDDEN_SKIPPED_KEY, SubmitAck, TensorPayload, WorkerRequestError,
)
from ..models.base import decode_target_outputs
from .kv_sync import PdSeamError, _host_seq, proxy_forward_store_hook
from .multimodal import extract_multimodal_payload, normalize_1d_positions, normalize_mrope_positions
from .parallel import encode_hiddens_wire, expand_last_token_result, should_use_last_token_only

INPUT_REQUEST_IDS, _MAX_RID = "request_ids", 1 << 62
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForwardFetchContext:
    """Host-only typed context returned by ``submit_forward_payload`` for ``fetch_forward_payload``."""

    raw_attn: Any
    mode: str
    q_lens: List[int]
    cu: List[int]
    use_last: bool
    device_hidden_handle: Optional[int] = None
    cache_device_hidden: bool = False


def extract_explicit_request_ids(inputs: Any, attn: Any, num_seqs: int) -> Optional[List[Optional[int]]]:
    del inputs
    if num_seqs <= 0 or attn is None or attn.cache_store_inputs is None:
        return None
    seq = _host_seq(attn.cache_store_inputs.request_id)
    if seq is None or len(seq) != num_seqs:
        return None
    parsed = [int(v) if (v is not None and type(v) is not bool and 0 <= int(v) < _MAX_RID) else None for v in seq]
    return parsed if any(v is not None for v in parsed) else None


def extract_cache_block_tables(raw_attn: Any, primary_tag: Optional[str], *, start: int = 0, stop: Optional[int] = None) -> Optional[Dict[str, List[List[int]]]]:
    if type(raw_attn) is not dict:
        return None
    out: Dict[str, List[List[int]]] = {}
    for tag, a in raw_attn.items():
        if tag == primary_tag or a is None:
            continue
        raw = a.kv_cache_block_id if a.kv_cache_block_id is not None else a.kv_cache_kernel_block_id
        if (seq := _host_seq(raw)):
            rows = [[int(b) for b in row] for row in (seq[start:stop] if (start or stop is not None) else seq)]
            if rows:
                out[str(tag)] = rows
    return out or None


def log_prefix_reuse_if_hit(mode: str, q_lens: Sequence[Any], seq_lens: Sequence[Any], is_prefill_rows: Optional[Sequence[bool]] = None) -> int:
    if is_prefill_rows is None and mode != "prefill":
        return 0
    toks = sum(int(seq_lens[i]) for i in range(len(seq_lens)) if int(seq_lens[i]) > 0 and (i >= len(q_lens) or int(q_lens[i]) > 0) and (is_prefill_rows is None or (i < len(is_prefill_rows) and is_prefill_rows[i])))
    if toks > 0:
        _LOGGER.info("[TPU-PREFIX-HIT] mode=%s reuse_tokens=%d", mode, toks)
    return toks


def build_forward_payload(
    model: Any, token_ids: List[int], positions: Any, block_tables: List[List[int]],
    seq_lens: List[int], q_lens: List[int], mode: str,
    *, rids: Optional[List[Optional[int]]] = None, cache_block_tables: Optional[Dict[str, List[List[int]]]] = None,
    is_target_verify: bool = False, mm_extra: Optional[Dict[str, Any]] = None, hiddens_wire: Optional[tuple] = None,
    compute_lm_head: bool = False, return_sampled_tokens: bool = False, need_all_logits: bool = False,
) -> Dict[str, Any]:
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + int(q))
    payload: Dict[str, Any] = {
        INPUT_TOKEN_IDS: token_ids, INPUT_POSITIONS: positions, INPUT_BLOCK_TABLES: block_tables,
        INPUT_SEQ_LENS: [int(s) for s in seq_lens], INPUT_CU_SEQLENS: cu,
        INPUT_Q_LENS: [int(q) for q in q_lens], INPUT_MODE: mode, "is_last_step": False,
    }
    if is_target_verify:
        payload[INPUT_IS_TARGET_VERIFY] = True
    if compute_lm_head:
        payload[INPUT_COMPUTE_LM_HEAD] = True
    if return_sampled_tokens:
        payload[INPUT_RETURN_SAMPLED_TOKENS] = True
    if need_all_logits:
        payload[INPUT_NEED_ALL_LOGITS] = True
    if rids is not None:
        payload[INPUT_REQUEST_IDS] = rids
    if cache_block_tables:
        payload[INPUT_CACHE_BLOCK_TABLES] = cache_block_tables
    if (extra := model._extra_payload_inputs(block_tables, mode, len(q_lens), seq_lens)):
        payload.update(extra)
    if hiddens_wire is not None and MTP_INPUT_SEED_HIDDENS_HANDLE not in payload:
        payload[MTP_INPUT_SEED_HIDDENS] = hiddens_wire
    if mm_extra:
        payload.update(mm_extra)
    if model._capture_aux_hidden:
        payload[INPUT_CAPTURE_AUX_HIDDEN] = True
    return payload


def submit_forward_payload(
    model: Any, payload: Dict[str, Any], raw_attn: Any, inputs: Any, attn: Any,
    mode: str, q_lens: List[int], *, client_window: int = 2, cache_device_hidden: bool = False,
) -> Tuple[SubmitAck, ForwardFetchContext]:
    cu = payload[INPUT_CU_SEQLENS]
    use_last = should_use_last_token_only(model, inputs, attn, mode, q_lens, int(cu[-1]) if cu else 0, mode_prefill=MODE_PREFILL)
    if use_last:
        payload[INPUT_LAST_TOKEN_ONLY] = True
    ack = model._client_forward_submit(payload, client_window=client_window)
    ctx = ForwardFetchContext(
        raw_attn=raw_attn, mode=mode, q_lens=list(q_lens), cu=list(cu), use_last=use_last,
        device_hidden_handle=ack.device_hidden_handle, cache_device_hidden=bool(cache_device_hidden),
    )
    return ack, ctx


def _invoke_store_hook(store_hook: Any, model: Any, raw_attn: Any, mode: str) -> None:
    try:
        store_hook(model, raw_attn, mode=mode)
    except (PdSeamError, TimeoutError, RuntimeError) as exc:
        raise WorkerRequestError(f"native TPU PD publication failed: {exc}") from exc


def fetch_forward_payload(
    model: Any, handle: int, ctx: ForwardFetchContext, outputs_cls: Any, *,
    block: bool = True, timeout_ms: Optional[int] = None, store_hook: Any = proxy_forward_store_hook,
) -> Optional[Any]:
    result = model._client_forward_fetch(handle, block=block, timeout_ms=timeout_ms)
    if type(result) is dict and ("ready" in result and result["ready"] is False):
        return None
    dev_hdl = result[DEVICE_HIDDEN_HANDLE_KEY] if (type(result) is dict and DEVICE_HIDDEN_HANDLE_KEY in result) else None
    if dev_hdl is None:
        dev_hdl = ctx.device_hidden_handle
    if dev_hdl is not None:
        model._last_device_hidden_handle = int(dev_hdl)
        if ctx.cache_device_hidden and "_record_fetched_dev_handle" in dir(model):
            model._record_fetched_dev_handle(int(handle), int(dev_hdl))
    if type(result) is dict and (WIRE_HIDDEN_SKIPPED_KEY in result and result[WIRE_HIDDEN_SKIPPED_KEY] is True):
        _invoke_store_hook(store_hook, model, ctx.raw_attn, ctx.mode)
        return decode_target_outputs(model, result, outputs_cls)
    if ctx.use_last and type(result) is dict:
        result = expand_last_token_result(result, ctx.q_lens, ctx.cu, TensorPayload)
    _invoke_store_hook(store_hook, model, ctx.raw_attn, ctx.mode)
    return decode_target_outputs(model, result, outputs_cls)


@dataclass(frozen=True)
class ChunkedPayloadSpec:
    """One chunk or split sub-batch payload dispatched via ``pipeline_chunked_payloads``."""

    payload: Any
    raw_attn: Any
    mode: str
    q_lens: List[int]
    store_hook: Any = proxy_forward_store_hook


def pipeline_chunked_payloads(
    model: Any,
    specs: Sequence[ChunkedPayloadSpec],
    inputs: Any,
    attn: Any,
    outputs_cls: Any,
    *,
    window: Optional[int] = None,
) -> List[Any]:
    """Execute multi-payload chunks/splits via depth >= 2 submit-ahead FIFO pipelining."""
    if not specs:
        return []
    sync_debug = bool(model.sync_debug) if "sync_debug" in dir(model) else False
    tp_distributed = int(model._tp_size or 1) > 1 and int(model._world_size or 1) > 1
    af = model._ensure_async_consumer() if "_ensure_async_consumer" in dir(model) else None
    af_enabled = bool(af._enabled) if (af is not None and "_enabled" in dir(af)) else True
    can_pipeline = (
        not sync_debug
        and not tp_distributed
        and len(specs) > 1
        and af is not None
        and af_enabled
        and "submit_async" in dir(af)
        and "fetch_async" in dir(af)
    )
    if not can_pipeline:
        return [
            (
                dispatch_forward_payload(model, sp.payload, sp.raw_attn, inputs, attn, sp.mode, sp.q_lens, outputs_cls)
                if sp.store_hook is proxy_forward_store_hook
                else dispatch_forward_payload(
                    model, sp.payload, sp.raw_attn, inputs, attn, sp.mode, sp.q_lens, outputs_cls, store_hook=sp.store_hook
                )
            )
            for sp in specs
        ]
    depth = max(2, int(window) if window is not None else int(af.pipeline_depth))
    pending: List[Tuple[int, ForwardFetchContext, Any]] = []
    outputs: List[Any] = []
    for sp in specs:
        ack, ctx = submit_forward_payload(
            model, sp.payload, sp.raw_attn, inputs, attn, sp.mode, sp.q_lens, client_window=depth
        )
        pending.append((ack.handle, ctx, sp.store_hook))
        if len(pending) >= depth:
            h, pctx, shook = pending.pop(0)
            outputs.append(fetch_forward_payload(model, h, pctx, outputs_cls, block=True, store_hook=shook))
    for h, pctx, shook in pending:
        outputs.append(fetch_forward_payload(model, h, pctx, outputs_cls, block=True, store_hook=shook))
    return outputs


def dispatch_forward_payload(
    model: Any, payload: Dict[str, Any], raw_attn: Any, inputs: Any, attn: Any,
    mode: str, q_lens: List[int], outputs_cls: Any, *, store_hook: Any = proxy_forward_store_hook,
) -> Any:
    if int(model._tp_size or 1) > 1 and int(model._world_size or 1) > 1:
        return model._forward_tp_outputs(payload, raw_attn, mode)
    cu = payload[INPUT_CU_SEQLENS]
    use_last = should_use_last_token_only(model, inputs, attn, mode, q_lens, int(cu[-1]) if cu else 0, mode_prefill=MODE_PREFILL)
    if use_last:
        payload[INPUT_LAST_TOKEN_ONLY] = True
    result = model._client_forward(payload)
    if use_last and type(result) is dict:
        result = expand_last_token_result(result, q_lens, cu, TensorPayload)
    _invoke_store_hook(store_hook, model, raw_attn, mode)
    return decode_target_outputs(model, result, outputs_cls)


def _merge_outputs(out_dec: Any, out_pre: Any, outputs_cls: Any) -> Any:
    hidden = torch.cat([out_dec.hidden_states, out_pre.hidden_states], dim=0).contiguous()
    da, pa = out_dec.mtp_target_hidden_states, out_pre.mtp_target_hidden_states
    if (da is None) != (pa is None):
        raise RuntimeError("inconsistent mtp_target_hidden_states between mixed split substeps")
    merged = outputs_cls(hidden, torch.cat([da, pa], dim=0).contiguous()) if da is not None else outputs_cls(hidden)
    dl, pl = out_dec.logits, out_pre.logits
    if dl is not None and pl is not None:
        merged.logits = torch.cat([dl, pl], dim=0).contiguous()
    ds, ps = out_dec.sampled_tokens, out_pre.sampled_tokens
    if ds is not None and ps is not None:
        merged.sampled_tokens = torch.cat([ds, ps], dim=0).contiguous()
    dsp, psp = out_dec.sampled_probs, out_pre.sampled_probs
    if dsp is not None and psp is not None:
        merged.sampled_probs = torch.cat([dsp, psp], dim=0).contiguous()
    dp, pp = out_dec.pp_intermediates, out_pre.pp_intermediates
    if type(dp) is dict and type(pp) is dict and (dp or pp):
        merged.pp_intermediates = {k: torch.cat([dp[k], pp[k]], dim=0).contiguous() for k in dp}
    return merged


def forward_mixed_pd(
    model: Any, inputs: Any, attn: Any, raw_attn: Any, token_ids: List[int],
    prefix_lengths: List[int], sequence_lengths: List[int], input_lengths: List[int], outputs_cls: Any,
) -> Any:
    """Execute a mixed prefill+decode batch either natively (`MODE_MIXED`) or via P-then-D split."""
    num_dec, num_ctx = len(sequence_lengths), len(input_lengths) - len(sequence_lengths)
    if num_dec <= 0 or num_ctx <= 0:
        raise ValueError(f"mixed P+D requires both decode and context rows, got D={num_dec}, C={num_ctx}")
    dec_q, ctx_q = [1] * num_dec, [int(q) for q in input_lengths[num_dec:]]
    dec_s = [int(s) for s in sequence_lengths]
    ctx_s = [int(s) for s in prefix_lengths[:num_ctx]] + [0] * max(0, num_ctx - len(prefix_lengths))
    total, all_q, all_s = len(token_ids), dec_q + ctx_q, dec_s + ctx_s
    assert sum(all_q) == total, f"q_lens sum {sum(all_q)} != token count {total} (mode={MODE_MIXED})"

    btable = attn.kv_cache_kernel_block_id.tolist() if attn.kv_cache_kernel_block_id is not None else [[] for _ in range(num_dec + num_ctx)]
    dec_b, ctx_b = btable[:num_dec], btable[num_dec : num_dec + num_ctx]
    all_b = dec_b + ctx_b
    try:
        all_pos = normalize_1d_positions(inputs.combo_position_ids, total, all_s, all_q)
        full_mrope = normalize_mrope_positions(inputs.combo_position_ids, total)
    except ValueError as exc:
        raise WorkerRequestError(str(exc)) from exc
    if (all_r := extract_explicit_request_ids(inputs, attn, num_dec + num_ctx)) is not None:
        dec_r, ctx_r = all_r[:num_dec], all_r[num_dec:]
    else:
        dec_r, ctx_r = None, extract_explicit_request_ids(inputs, attn, num_ctx)
    log_prefix_reuse_if_hit(MODE_MIXED if model.supports_mixed_pd_step else MODE_PREFILL, all_q, all_s, is_prefill_rows=[False] * num_dec + [True] * num_ctx)
    hiddens = inputs.input_hiddens
    has_h = hiddens is not None and hiddens.numel() > 0
    primary_tag = model._kv_cache_tag

    if model.supports_mixed_pd_step:
        if not model._logged_mixed_pd_mode:
            model._logged_mixed_pd_mode = True
            print("[tpu-mixed-pd] executing native single-graph MODE_MIXED", flush=True)
        pl = build_forward_payload(model, token_ids, all_pos, all_b, all_s, all_q, MODE_MIXED, rids=all_r, cache_block_tables=extract_cache_block_tables(raw_attn, primary_tag), hiddens_wire=encode_hiddens_wire(hiddens, WorkerRequestError) if has_h else None, mm_extra=extract_multimodal_payload(inputs, total, precomputed_mrope=full_mrope))
        return dispatch_forward_payload(model, pl, raw_attn, inputs, attn, MODE_MIXED, all_q, outputs_cls)

    if not model._logged_mixed_pd_mode:
        model._logged_mixed_pd_mode = True
        print("[tpu-mixed-pd] executing split prefill-then-decode fallback", flush=True)
    if has_h and hiddens.dim() == 2 and hiddens.size(0) != total:
        raise WorkerRequestError(f"input_hiddens row count {hiddens.size(0)} != total_tokens {total}")
    dec_hw, ctx_hw = (encode_hiddens_wire(hiddens[:num_dec], WorkerRequestError), encode_hiddens_wire(hiddens[num_dec:], WorkerRequestError)) if has_h else (None, None)
    ctx_pl = build_forward_payload(model, token_ids[num_dec:], all_pos[num_dec:], ctx_b, ctx_s, ctx_q, MODE_PREFILL, rids=ctx_r, cache_block_tables=extract_cache_block_tables(raw_attn, primary_tag, start=num_dec, stop=num_dec + num_ctx), hiddens_wire=ctx_hw, mm_extra=extract_multimodal_payload(inputs, total, token_offset=num_dec, token_limit=total - num_dec, precomputed_mrope=full_mrope))
    dec_pl = build_forward_payload(model, token_ids[:num_dec], all_pos[:num_dec], dec_b, dec_s, dec_q, MODE_DECODE, rids=dec_r, cache_block_tables=extract_cache_block_tables(raw_attn, primary_tag, start=0, stop=num_dec), hiddens_wire=dec_hw, mm_extra=extract_multimodal_payload(inputs, total, token_offset=0, token_limit=num_dec, precomputed_mrope=full_mrope))
    ctx_pl["is_partial_batch"] = True
    dec_pl["is_partial_batch"] = True
    specs = [
        ChunkedPayloadSpec(payload=ctx_pl, raw_attn=raw_attn, mode=MODE_PREFILL, q_lens=ctx_q),
        ChunkedPayloadSpec(payload=dec_pl, raw_attn=raw_attn, mode=MODE_DECODE, q_lens=dec_q),
    ]
    out_pre, out_dec = pipeline_chunked_payloads(model, specs, inputs, attn, outputs_cls)
    return _merge_outputs(out_dec, out_pre, outputs_cls)
