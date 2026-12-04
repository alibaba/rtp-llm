"""DSV4 prefill forward helpers: CP setup, FP8 prefill metadata, and layer loop."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

import torch

try:
    from rtp_llm.models_py.triton_kernels.fast_launch import (
        fast_launch,
        fast_launch_capture_scope,
        is_cuda_stream_capturing,
    )
except ImportError:  # pragma: no cover

    def fast_launch(jit_fn: Any, grid: Any, *args: Any, **kwargs: Any) -> Any:
        return jit_fn[grid](*args, **kwargs)

    def fast_launch_capture_scope(_capturing: Optional[bool]):
        return nullcontext()

    def is_cuda_stream_capturing() -> bool:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = tl = None
    _TRITON_AVAILABLE = False

from rtp_llm.models_py.distributed.collective_torch import clear_grow_only_buffers
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4 import prefill_workspace as _pws_mod
from rtp_llm.models_py.modules.dsv4.cp import (
    build_cp_context_for_forward,
    cp_gather_last_by_request,
)
from rtp_llm.models_py.modules.dsv4.fp8._compressor_vllm_triton import (
    clear_hca_split_ws_cache,
)
from rtp_llm.models_py.modules.dsv4.fp8.prefill_meta import (
    build_and_propagate_prefill_meta_fp8,
    clear_prefill_meta_shared_fp8,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    build_block_tables_batched,
    primary_attention_inputs,
)
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.models_py.modules.factory.attention.common import (
    create_write_cache_store_impl,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    synchronized_moe_chunk_plan,
)
from rtp_llm.models_py.utils.expert_load_monitor import expert_load_for_layer
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import (
    KVCache,
    PyAttentionInputs,
    PyModelInputs,
    PyModelOutputs,
)

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer

_PREFILL_FAST_PROTOCOLS = ("dsv4.fp8-attention.v1", "dsv4.ppu.fp8-attention.v1")
_PrefillFastLayerCall = Callable[..., torch.Tensor]
_BROADCAST_HC_MAX_BLOCK_D = 1024


def _prefill_fast_path_layer_calls(
    v4: "V4Transformer",
) -> Optional[Tuple[_PrefillFastLayerCall, ...]]:
    if v4._dsv4_prefill_fast_layer_calls_ready:
        return v4._dsv4_prefill_fast_layer_calls
    calls: list[_PrefillFastLayerCall] = []
    layers, fp8 = v4.layers, bool(v4.fp8_kv_cache)
    if fp8 and layers:
        for layer in layers:
            attn = layer.attn
            proto = attn.prefill_fast_protocol if attn is not None else None
            if proto is not None and proto not in _PREFILL_FAST_PROTOCOLS:
                calls = []
                break
            pfc = layer.prefill_fast_callable
            fc = pfc() if callable(pfc) else None
            if fc is None:
                calls = []
                break
            calls.append(fc)
    res = tuple(calls) if calls else None
    v4._dsv4_prefill_fast_layer_calls = res
    v4._dsv4_prefill_fast_layer_calls_ready = True
    return res


def _prefill_fast_path_enabled(v4: "V4Transformer", prep_fn, calls=None) -> bool:
    if prep_fn is not None:
        return False
    c = _prefill_fast_path_layer_calls(v4) if calls is None else calls
    return c is not None


def _build_positions_from_lengths(il, pl, dev, total_tokens=None) -> torch.Tensor:
    il = _to_dev_1d(il, dev, torch.int64, False)
    pl = _to_dev_1d(pl, dev, torch.int64, False)
    bsz = int(il.numel())
    tot = int(il.sum().item()) if total_tokens is None else total_tokens
    if bsz == 0 or tot == 0:
        return torch.zeros(0, dtype=torch.int64, device=dev)
    offs = torch.arange(tot, dtype=torch.int64, device=dev)
    z = torch.zeros(1, dtype=torch.int64, device=dev)
    cu = torch.cat([z, il.cumsum(0)], dim=0)
    rids = torch.searchsorted(cu[1:], offs, right=True).clamp(max=bsz - 1)
    return pl.gather(0, rids) + (offs - cu.gather(0, rids))


def _resolve_prefill_cu_seqlens(cu_seqlens, input_lengths, device=None):
    if cu_seqlens is not None and cu_seqlens.numel() >= 2:
        td = cu_seqlens.device if device is None else device
        return _to_dev_1d(cu_seqlens, td, torch.int32)
    if input_lengths is None or input_lengths.numel() == 0:
        raise RuntimeError(
            "DSV4 prefill: no usable cu_seqlens and no non-empty input_lengths"
        )
    td = input_lengths.device if device is None else device
    lens = input_lengths.to(device=td, dtype=torch.int32).reshape(-1)
    z0 = torch.zeros(1, dtype=torch.int32, device=td)
    return torch.cat(
        (z0, torch.cumsum(lens, dim=0, dtype=torch.int32)), dim=0
    ).contiguous()


def _last_hidden_by_request(
    flat: torch.Tensor, cu_seqlens: Optional[torch.Tensor], cp_ctx: Optional[Any]
) -> torch.Tensor:
    if flat.size(0) == 0:
        return flat
    if cp_ctx is not None and cp_ctx.cp_size > 1:
        return cp_gather_last_by_request(flat, cp_ctx)
    if cu_seqlens is not None and cu_seqlens.numel() >= 2:
        bd = cu_seqlens.to(device=flat.device, dtype=torch.long)
        valid = bd[1:] > bd[:-1]
        sel = flat.index_select(0, torch.where(valid, bd[1:] - 1, 0))
        return torch.where(valid[:, None], sel, torch.zeros_like(sel)).contiguous()
    return flat[-1:].contiguous()


def set_cp_info(v4: V4Transformer, pc, attn, is_prefill: bool) -> None:
    cp_cfg = cp_info = None
    if is_prefill and pc is not None and attn is not None:
        cp_cfg = pc.prefill_cp_config
        cp_info = attn.context_parallel_info
    if cp_cfg is not None and cp_cfg.is_enabled() and cp_info is not None:
        sh = bool(cp_cfg.kv_cache_sharded)
        v4.set_cp_info(cp_info, int(pc.tp_size), int(pc.tp_rank), sh)
    else:
        v4.set_cp_info(None, 1, 0)


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["T", "dim_i32"])
    def _broadcast_hc_streams_kernel(
        in_ptr,
        out_ptr,
        T,
        dim_i32,
        HC_MULT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        if pid_t >= T:
            return
        d64 = tl.multiple_of(dim_i32.to(tl.int64), 4)
        cols = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
        ib = in_ptr + tl.multiple_of(pid_t * d64, 4)
        ob = out_ptr + tl.multiple_of(pid_t * HC_MULT * d64, 4)
        mask = None if EVEN_D else (cols < dim_i32)
        vals = tl.load(ib + cols, mask=mask)
        for s in tl.static_range(HC_MULT):
            tl.store(ob + tl.multiple_of(s * d64, 4) + cols, vals, mask=mask)


def broadcast_hc_streams(h: torch.Tensor, hm: int) -> torch.Tensor:
    ok = _TRITON_AVAILABLE and h.is_cuda and h.dim() == 2 and hm > 0 and h.numel() > 0
    bad_align = (
        not ok
        or not h.is_contiguous()
        or h.element_size() not in (1, 2, 4)
        or (h.size(1) * h.element_size()) % 16 != 0
        or h.data_ptr() % 16 != 0
    )
    if bad_align:
        return h.unsqueeze(-2).repeat(1, hm, 1)
    T, dim = int(h.shape[0]), int(h.shape[1])
    out = torch.empty((T, hm, dim), dtype=h.dtype, device=h.device)
    if out.data_ptr() % 16 != 0:
        out.copy_(h.unsqueeze(-2).expand(T, hm, dim))
        return out
    di = (dim * h.element_size()) // 4
    bd, nw = (
        (_BROADCAST_HC_MAX_BLOCK_D, 8)
        if di % _BROADCAST_HC_MAX_BLOCK_D == 0
        else (512, 4)
    )
    grid = (T, (di + bd - 1) // bd)
    args = (h.view(torch.int32), out.view(torch.int32), T, di)
    fkw = dict(HC_MULT=int(hm), BLOCK_D=bd, EVEN_D=(di % bd) == 0, num_warps=nw)
    fast_launch(_broadcast_hc_streams_kernel, grid, *args, **fkw)
    return out


def _to_dev_1d(t: torch.Tensor, dev, dt: torch.dtype, contig: bool = True):
    same_shape = not contig or (t.dim() == 1 and t.is_contiguous())
    if t.device == dev and t.dtype == dt and same_shape:
        return t
    if dev.type == "cuda" and t.device.type == "cpu" and t.dtype != dt:
        out = torch.empty(t.shape, dtype=dt, device=dev)
        out.copy_(t, non_blocking=True)
        return out.reshape(-1) if contig else out
    nb = dev.type == "cuda" and t.device.type == "cpu"
    out = t.to(device=dev, dtype=dt, non_blocking=nb)
    return out.contiguous() if contig else out


def _int64_on_device(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Keep int64 upload pinned-async for external callers/tests."""
    return _to_dev_1d(source, device, torch.int64, contig=False)


def _cpu_tuple(t: Optional[torch.Tensor]) -> Optional[Tuple[int, ...]]:
    if t is not None and t.device.type == "cpu" and t.numel() > 0:
        return tuple(int(v) for v in t.reshape(-1).tolist())
    return None


def _pick_ne(a: Optional[torch.Tensor], b: Optional[torch.Tensor]):
    return a if a is not None and a.numel() > 0 else b


def _bind_ws(layers: Any, ws: Optional[PrefillWorkspace], allow_res: bool) -> None:
    for layer in layers:
        object.__setattr__(layer, "_prefill_ws", ws)
        object.__setattr__(layer, "_prefill_ws_allow_residual", allow_res)
        attn = layer.attn
        idx = attn.indexer if attn is not None else None
        if idx is not None:
            object.__setattr__(idx, "_prefill_ws", ws)


def _opt_i32(t1, t2, dev):
    s = _pick_ne(t1, t2)
    return _to_dev_1d(s, dev, torch.int32) if s is not None and s.numel() > 0 else None


def _prep_fp8_meta(v4, h, pos, cu, kc, bt, ai, c, ws, ws_real, cap) -> None:
    dev, in_len, pf_len, h_in_t, any_c = pos.device, None, None, None, None
    cr = c.chunk_lengths_per_req if c is not None else None
    h_loc = tuple(int(v) for v in cr) if cr is not None else None
    h_glob = c.input_lengths_global_host if c is not None else None
    h_pf = c.prefix_lengths_host if c is not None else None
    if ai is not None:
        h_in_t, h_pf_t = ai.input_lengths, ai.prefix_lengths
        h_loc = h_loc if h_loc is not None else _cpu_tuple(h_in_t)
        h_pf = h_pf if h_pf is not None else _cpu_tuple(h_pf_t)
        in_len = _opt_i32(ai.input_lengths_device, h_in_t, dev)
        pf_len = _opt_i32(ai.prefix_lengths_device, h_pf_t, dev)
    if h_loc is None and (cu_c := _cpu_tuple(cu)) is not None and len(cu_c) >= 2:
        h_loc = tuple(cu_c[i + 1] - cu_c[i] for i in range(len(cu_c) - 1))
    if c is None and h_glob is None:
        h_glob = h_loc
    if h_pf:
        sp_int, any_c = int(h_pf[0]), any(p > 0 for p in h_pf)
    elif c is not None:
        sp_int, any_c = int(c.prefix_length), int(c.prefix_length) > 0
    elif dev.type == "cpu" or not cap:
        sp_int = int(pos[0].item())
    else:
        raise RuntimeError("DSV4 CUDA Graph prefill requires host prefix_lengths")

    sp_req, req_id, nt = None, None, int(h.size(0))
    if c is not None:
        sp_req = _to_dev_1d(c.prefix_lengths, dev, torch.int64)
        req_id = _to_dev_1d(c.req_id_per_token, dev, torch.int32)
    elif cu is not None and cu.numel() >= 2:
        if pf_len is not None:
            sp_req = _to_dev_1d(pf_len, dev, torch.int64)
        else:
            st = cu[:-1].to(device=dev, dtype=torch.int64)
            cl = st.clamp(max=max(pos.numel() - 1, 0))
            sp_i = pos.index_select(0, cl).to(torch.int64)
            sp_req = torch.where(st < pos.numel(), sp_i, 0).contiguous()
        if h_loc is not None and len(h_loc) == 1:
            if ws_real:
                req_id = ws.scratch("req_id_per_token", (nt,), torch.int32, zero=True)
            else:
                req_id = torch.zeros((nt,), device=dev, dtype=torch.int32)
        else:
            okw = (
                dict(out=ws.scratch("req_id_per_token", (nt,), torch.int32))
                if ws_real and nt > 0
                else {}
            )
            cu64, ar = _to_dev_1d(cu, dev, torch.int64), torch.arange(
                nt, device=dev, dtype=torch.int64
            )
            req_id = torch.searchsorted(
                cu64, ar, right=True, out_int32=True, **okw
            ).sub_(1)

    bsz = int(cu.numel() - 1) if cu is not None and cu.numel() >= 2 else 1
    max_q = max(h_loc) if h_loc else nt
    if not h_loc and c is None and h_in_t is not None:
        if h_in_t.device.type == "cpu" and h_in_t.numel() > 0:
            max_q = int(h_in_t.max().item())
    assert ws is not None
    mkw = dict(sp_per_req=sp_req, cu_seqlens=cu, batch_size=bsz, input_lengths=in_len)
    mkw.update(prefix_lengths=pf_len, position_ids=pos, req_id_per_token=req_id)
    mkw.update(max_seqlen_q=max_q, any_cont=any_c, host_input_lengths=h_loc)
    mkw.update(host_input_lengths_global=h_glob, host_prefix_lengths=h_pf, workspace=ws)
    try:
        build_and_propagate_prefill_meta_fp8(v4, h, sp_int, kc, bt, **mkw)
    except Exception:
        clear_prefill_meta_shared_fp8(v4)
        raise


def _init_prefill_ws(v4: V4Transformer, ids: torch.Tensor) -> Tuple[Any, bool]:
    if not v4.fp8_kv_cache:
        return None, False
    res_cp = (
        v4._cp_info is not None
        and int(v4._cp_size) > 1
        and int(v4._prefill_ws_full_rows) > 0
    )
    pkw = dict(
        q_rows=v4._prefill_ws_q_rows, q_dim=v4._prefill_ws_q_dim, reserve_cp=res_cp
    )
    pkw.update(cp_rows=v4._prefill_ws_full_rows, main_w=v4._prefill_ws_main_w)
    ws = PrefillWorkspace(ids.device, **pkw, idx_w=v4._prefill_ws_idx_w)
    ws_real = type(ws) is _pws_mod.PrefillWorkspace
    if ws_real:
        ws.enable_scratch_cache = ws.reuse_layer_out_scratch = int(ids.size(0)) <= 8192
    return ws, ws_real


def _init_cp_ctx(v4: V4Transformer, ids: torch.Tensor, ai: Optional[PyAttentionInputs]):
    if v4._cp_info is None or v4._cp_size <= 1:
        return None
    apl = ai.prefix_lengths if ai is not None else None
    ail = ai.input_lengths if ai is not None else None
    cp_pf_h = v4._cp_info.prefill_prefix_lengths_cpu
    if cp_pf_h is None and apl is not None and apl.device.type == "cpu":
        cp_pf_h = apl
    cp_ch_h = ail if ail is not None and ail.device.type == "cpu" else None
    ckw = dict(prefix_lengths=apl, prefix_lengths_host=cp_pf_h)
    ckw.update(chunk_lengths_device=ail, chunk_lengths_host=cp_ch_h)
    ckw["kv_cache_sharded"] = bool(v4._kv_cache_sharded)
    cp_args = (v4._cp_info, v4._cp_size, v4._cp_rank, int(ids.size(0)), ids.device)
    return build_cp_context_for_forward(*cp_args, **ckw)


def _write_layer_kv(kc, lidx: int, w_tag, w_impl) -> None:
    if w_tag:
        for lc in kc.get_layer_cache_groups(lidx):
            tag = str(lc.tag)
            if tag not in w_tag or w_tag[tag] is None:
                raise RuntimeError(
                    f"missing cache-store writer for layer {lidx} tag={lc.tag!r}"
                )
            w_tag[tag](lc)
    elif w_impl is not None:
        lcs = kc.get_layer_cache_groups(lidx)
        if len(lcs) != 1:
            raise RuntimeError(
                f"plain cache-store inputs require exactly one cache group for layer {lidx}, got {len(lcs)}"
            )
        w_impl(lcs[0])


def forward_layers(
    v4: V4Transformer,
    kv_cache: Optional[KVCache],
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_tables_by_type: Optional[Dict[str, torch.Tensor]],
    expert_token_counts: Optional[torch.Tensor] = None,
    attn_inputs: Optional[PyAttentionInputs] = None,
    attention_inputs: Any = None,
    prepare_hidden_fn: Optional[Any] = None,
    capture_context: Optional[Any] = None,
) -> PyModelOutputs:
    ws, ws_real = _init_prefill_ws(v4, input_ids)
    cp_ctx = _init_cp_ctx(v4, input_ids, attn_inputs)
    v4._propagate_cp_ctx(cp_ctx)
    if cp_ctx is not None:
        gp = cp_ctx.global_positions
        diff = gp.device != positions.device or gp.dtype != torch.long
        positions = gp.to(device=positions.device, dtype=torch.long) if diff else gp
    if positions.dim() != 1 or not positions.is_contiguous():
        positions = positions.reshape(-1).contiguous()
    if cu_seqlens is not None and (
        cu_seqlens.dim() != 1 or not cu_seqlens.is_contiguous()
    ):
        cu_seqlens = cu_seqlens.reshape(-1).contiguous()

    cs_src = attention_inputs if attention_inputs is not None else attn_inputs
    w_impl = w_tag = None
    if kv_cache is not None and cs_src is not None:
        if type(cs_src) in (dict, OrderedDict, MappingProxyType):
            w_tag = {
                str(t): wr
                for t, g in cs_src.items()
                if (wr := create_write_cache_store_impl(g, kv_cache)) is not None
            }
        else:
            w_impl = create_write_cache_store_impl(cs_src, kv_cache)

    if prepare_hidden_fn is None:
        h = broadcast_hc_streams(v4.embed(input_ids), v4.hc_mult)
    else:
        h = prepare_hidden_fn(input_ids=input_ids, positions=positions)
    cap_ids = frozenset(v4.capture_aux_hidden_layer_ids)
    fcalls = _prefill_fast_path_layer_calls(v4)
    use_fast = _prefill_fast_path_enabled(v4, prepare_hidden_fn, fcalls)
    fcalls = fcalls if use_fast else None
    rng_ctx = _profiler.disable_record_function_ranges if use_fast else nullcontext
    capturing = input_ids.is_cuda and is_cuda_stream_capturing()
    cap_ctx = (
        fast_launch_capture_scope(capturing) if input_ids.is_cuda else nullcontext()
    )
    with rng_ctx(), cap_ctx:
        if v4.fp8_kv_cache and h.size(0) > 0:
            pa = (v4, h, positions, cu_seqlens, kv_cache, block_tables_by_type)
            _prep_fp8_meta(*pa, attn_inputs, cp_ctx, ws, ws_real, capturing)

    l_range = _profiler.make_layer_forward_range()
    if ws_real:
        allow_res = not bool(capture_context is not None and capture_context.enabled)
        _bind_ws(v4.layers, ws, allow_res)
    lkw = dict(kv_cache=kv_cache, block_tables_by_type=block_tables_by_type)
    try:
        with rng_ctx(), cap_ctx, synchronized_moe_chunk_plan(
            v4.layers, h.size(0), h.device
        ):
            for lidx, lcall in enumerate(fcalls if fcalls is not None else v4.layers):
                with l_range(lidx):
                    expert_load = expert_load_for_layer(expert_token_counts, lidx)
                    h = lcall(
                        h,
                        input_ids,
                        positions,
                        cu_seqlens,
                        expert_load=expert_load,
                        **lkw,
                    )
                    if lidx in cap_ids:
                        v4.capture_aux_hidden(lidx, h)
                    if capture_context is not None:
                        capture_context.capture_layer(lidx, h)
                    _write_layer_kv(kv_cache, lidx, w_tag, w_impl)
    except Exception:
        clear_grow_only_buffers()
        clear_hca_split_ws_cache()
        raise
    finally:
        if ws_real:
            _bind_ws(v4.layers, None, True)
        if v4.fp8_kv_cache:
            clear_prefill_meta_shared_fp8(v4)

    if v4._mtp_hidden_buffer is not None:
        if cap_ids:
            v4._note_aux_hidden_rows(h.size(0), is_cuda_graph=False)
        else:
            fh = h.flatten(-2)
            v4._write_mtp_hidden_buffer(fh, is_cuda_graph=False)
            if v4._mtp_last_hidden_buffer is not None:
                last_h = _last_hidden_by_request(fh, cu_seqlens, cp_ctx)
                v4._write_mtp_last_hidden_buffer(last_h)

    with rng_ctx(), cap_ctx:
        h = v4.norm(v4._hc_head_reduce(h))
    # Pack while the local workspace still owns its union allocation, so a
    # captured output retained asynchronously cannot reuse and pin that block.
    # Layer metadata references are already cleared; ws drops on return for MTP.
    if capture_context is not None and capture_context.enabled:
        return capture_context.finalize(h)
    return PyModelOutputs(h)


def _prepare_prefill_inputs(
    v4: V4Transformer,
    kv_cache: Optional[KVCache],
    parallelism_config: Optional[ParallelismConfig],
    inputs: PyModelInputs,
):
    attn_in = inputs.attention_inputs
    attn = primary_attention_inputs(attn_in, kv_cache)
    if attn is None:
        raise RuntimeError("DSV4 prefill: PyModelInputs carries no attention inputs")
    set_cp_info(v4, parallelism_config, attn, is_prefill=True)
    ids = inputs.input_ids
    is_cap = ids.is_cuda and is_cuda_stream_capturing()
    cu_dev, h_cu = attn.cu_seqlens_device, attn.cu_seqlens
    if is_cap and cu_dev is not None and cu_dev.is_cuda and cu_dev.numel() >= 2:
        fw_cu = cu_dev
    else:
        hc_ok = h_cu if h_cu is not None and h_cu.numel() >= 2 else None
        fw_cu = _pick_ne(hc_ok, cu_dev)
    reb_in = _pick_ne(attn.input_lengths_device, attn.input_lengths)
    if fw_cu is not None and fw_cu.numel() >= 2:
        if reb_in is not None and reb_in.numel() > 0:
            req_cu = int(reb_in.numel()) + 1
            if fw_cu.numel() < req_cu:
                raise RuntimeError(
                    f"DSV4 prefill: cu_seqlens={fw_cu.numel()} requires at least {req_cu}"
                )
            if fw_cu.numel() > req_cu:
                fw_cu = fw_cu[:req_cu]
        tdev = fw_cu.device if (fw_cu.is_cuda and is_cap) else torch.device("cpu")
    else:
        tdev = reb_in.device if reb_in is not None else None
    cu_seqlens = _resolve_prefill_cu_seqlens(fw_cu, reb_in, tdev)
    pos = attn.combo_position_ids
    if pos is None or pos.numel() == 0:
        il = _pick_ne(attn.input_lengths_device, attn.input_lengths)
        pl = _pick_ne(attn.prefix_lengths_device, attn.prefix_lengths)
        pos = _build_positions_from_lengths(
            il, pl, ids.device, total_tokens=int(ids.numel())
        )
    bt = build_block_tables_batched(kv_cache, attn_in)
    return attn, attn_in, ids, pos, cu_seqlens, bt


def forward_prefill(
    v4: V4Transformer,
    kv_cache: Optional[KVCache],
    parallelism_config: Optional[ParallelismConfig],
    inputs: PyModelInputs,
    prepare_hidden_fn: Optional[Any] = None,
    capture_context: Optional[Any] = None,
) -> PyModelOutputs:
    attn, attn_in, ids, pos, cu_seqlens, bt = _prepare_prefill_inputs(
        v4, kv_cache, parallelism_config, inputs
    )
    fkw = dict(attn_inputs=attn, attention_inputs=attn_in)
    fkw.update(
        prepare_hidden_fn=prepare_hidden_fn,
        capture_context=capture_context,
        expert_token_counts=inputs.expert_token_counts,
    )
    return forward_layers(v4, kv_cache, ids, pos, cu_seqlens, bt, **fkw)
