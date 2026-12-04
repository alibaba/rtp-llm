"""PPU prefill forward helpers."""

from contextlib import nullcontext
from typing import Any, Dict, Optional
from weakref import WeakKeyDictionary

import torch

from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.fp8 import prefill_meta as _pm
from rtp_llm.models_py.modules.dsv4.prefill import forward as _base_pf
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.models_py.modules.factory.attention import common as _ac
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import (
    chunked_layer as _cl,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import (
    KVCache,
    PyAttentionInputs,
    PyModelInputs,
    PyModelOutputs,
)

_FAST_CALLS: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()


def _prefill_fast_path_layer_calls(v4):
    if v4 in _FAST_CALLS:
        return _FAST_CALLS[v4]
    res = None
    if v4.fp8_kv_cache and v4.layers:
        calls = []
        for layer in v4.layers:
            ok = (
                layer.supports_ppu_prefill_fast and layer.attn.supports_ppu_prefill_fast
            )
            fc = layer.prefill_fast_callable() if ok else None
            if fc is None:
                calls = []
                break
            calls.append(fc)
        res = tuple(calls) or None
    _FAST_CALLS[v4] = res
    return res


def forward_layers(
    v4: Any,
    kv_cache: Optional[KVCache],
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_tables_by_type: Optional[Dict[str, torch.Tensor]],
    attn_inputs: Optional[PyAttentionInputs] = None,
    attention_inputs: Any = None,
    prepare_hidden_fn: Optional[Any] = None,
    capture_context: Optional[Any] = None,
) -> PyModelOutputs:
    """Run PPU prefill layer loop with max-sized per-forward workspace and cleanup."""
    ws: Optional[PrefillWorkspace] = None
    if v4.fp8_kv_cache:
        csz = int(v4._cp_size)
        rcp = v4._cp_info is not None and csz > 1 and int(v4._prefill_ws_full_rows) > 0
        # FIFO singleton fanout and preRun can exceed the scheduler chunk budget.
        q_rows = max(v4._prefill_ws_q_rows, int(input_ids.size(0)))
        cp_rows = max(v4._prefill_ws_full_rows, q_rows * csz if rcp else 0)
        ws = PrefillWorkspace(
            input_ids.device,
            q_rows=q_rows,
            q_dim=v4._prefill_ws_q_dim,
            reserve_cp=rcp,
            cp_rows=cp_rows,
            main_w=v4._prefill_ws_main_w,
            idx_w=v4._prefill_ws_idx_w,
        )

    cp_ctx = _base_pf._init_cp_ctx(v4, input_ids, attn_inputs)
    v4._propagate_cp_ctx(cp_ctx)
    if cp_ctx is not None:
        positions = cp_ctx.global_positions.to(
            device=positions.device, dtype=torch.long
        )
    positions = positions.reshape(-1).contiguous()
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.reshape(-1).contiguous()

    cs_src = attention_inputs if attention_inputs is not None else attn_inputs
    w_impl = w_tag = None
    if kv_cache is not None and cs_src is not None:
        if type(cs_src) is dict:
            w_tag = {
                str(t): wr
                for t, g in cs_src.items()
                if (wr := _ac.create_write_cache_store_impl(g, kv_cache)) is not None
            }
        else:
            w_impl = _ac.create_write_cache_store_impl(cs_src, kv_cache)

    if prepare_hidden_fn is None:
        h = v4._embed(input_ids).unsqueeze(-2).repeat(1, v4.hc_mult, 1)
    else:
        h = prepare_hidden_fn(input_ids=input_ids, positions=positions)

    cap_ids = frozenset(v4.capture_aux_hidden_layer_ids)
    fcalls = _prefill_fast_path_layer_calls(v4) if prepare_hidden_fn is None else None
    rng_ctx = _profiler.disable_record_function_ranges if fcalls else nullcontext
    capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
    with rng_ctx():
        if v4.fp8_kv_cache and h.size(0) > 0:
            assert ws is not None
            pa = (v4, h, positions, cu_seqlens, kv_cache, block_tables_by_type)
            _base_pf._prep_fp8_meta(*pa, attn_inputs, cp_ctx, ws, False, capturing)

    l_range = _profiler.make_layer_forward_range()
    lkw = dict(kv_cache=kv_cache, block_tables_by_type=block_tables_by_type)
    try:
        with rng_ctx(), _cl.synchronized_moe_chunk_plan(v4.layers, h.size(0), h.device):
            for lidx, lcall in enumerate(fcalls if fcalls is not None else v4.layers):
                with l_range(lidx):
                    h = lcall(h, input_ids, positions, cu_seqlens, **lkw)
                    if lidx in cap_ids:
                        v4.capture_aux_hidden(lidx, h)
                    if capture_context is not None:
                        capture_context.capture_layer(lidx, h)
                    _base_pf._write_layer_kv(kv_cache, lidx, w_tag, w_impl)
    finally:
        if v4.fp8_kv_cache:
            _pm.clear_prefill_meta_shared_fp8(v4)

    if v4._mtp_hidden_buffer is not None:
        if cap_ids:
            v4._note_aux_hidden_rows(h.size(0), is_cuda_graph=False)
        else:
            fh = h.flatten(-2)
            v4._write_mtp_hidden_buffer(fh, is_cuda_graph=False)
            if v4._mtp_last_hidden_buffer is not None:
                lh = _base_pf._last_hidden_by_request(fh, cu_seqlens, cp_ctx)
                v4._write_mtp_last_hidden_buffer(lh)

    try:
        norm_fn = v4._norm
    except AttributeError:
        norm_fn = v4.norm
    with rng_ctx():
        h = norm_fn(v4._hc_head_reduce(h))
    # Pack while the local workspace still owns its union allocation, so a
    # captured output retained asynchronously cannot reuse and pin that block.
    if capture_context is not None and capture_context.enabled:
        return capture_context.finalize(h)
    return PyModelOutputs(h)


def forward_prefill(
    v4: Any,
    kv_cache: Optional[KVCache],
    parallelism_config: Optional[ParallelismConfig],
    inputs: PyModelInputs,
    prepare_hidden_fn: Optional[Any] = None,
    capture_context: Optional[Any] = None,
) -> PyModelOutputs:
    """Flat prefill dispatcher for ``DeepSeekV4Model.forward``."""
    attn, attn_inputs, input_ids, positions, cu_seqlens, bt = (
        _base_pf._prepare_prefill_inputs(v4, kv_cache, parallelism_config, inputs)
    )
    fixed_mtp_buffer = v4._mtp_hidden_buffer
    temporary_mtp_buffer = None
    if fixed_mtp_buffer is not None and input_ids.numel() > fixed_mtp_buffer.size(0):
        assert not (
            input_ids.is_cuda and torch.cuda.is_current_stream_capturing()
        ), "captured prefill exceeds the bound MTP hidden capacity"
        temporary_mtp_buffer = fixed_mtp_buffer.new_empty(
            (input_ids.numel(), fixed_mtp_buffer.size(1))
        )
        fixed_valid_tokens = v4._mtp_hidden_valid_tokens
        v4._mtp_hidden_buffer = temporary_mtp_buffer
    lkw = dict(attn_inputs=attn, attention_inputs=attn_inputs)
    lkw.update(prepare_hidden_fn=prepare_hidden_fn, capture_context=capture_context)
    try:
        outputs = forward_layers(
            v4, kv_cache, input_ids, positions, cu_seqlens, bt, **lkw
        )
    finally:
        if temporary_mtp_buffer is not None:
            v4._mtp_hidden_buffer = fixed_mtp_buffer
            v4._mtp_hidden_valid_tokens = fixed_valid_tokens
    if temporary_mtp_buffer is not None:
        outputs.mtp_target_hidden_states = temporary_mtp_buffer
    return outputs
