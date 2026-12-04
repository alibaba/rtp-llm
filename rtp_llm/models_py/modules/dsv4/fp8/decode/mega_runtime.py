"""Startup capability/ABI checks and per-forward runtime state for DSV4 Mega decode."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from weakref import ReferenceType, ref

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv

from . import mega_weights as _mw

_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
_EXT_SPEC = {
    "csa": (
        "front_mixed_gemm_csa geometry_csa hc_reduce_fuse_out "
        "mla_o_inv_rope_quant mqa_logits_fp8_decode_out wq_b_proj_gemm_merged_csa"
    ),
    "hca": (
        "front_mixed_gemm_hca geometry_hca hc_reduce_fuse_out "
        "mla_o_inv_rope_quant q_rmsnorm_rope_cuda_ wq_b_proj_gemm_merged_hca"
    ),
}
_EXTENSION_SYMBOLS_BY_COMPONENT = {k: tuple(v.split()) for k, v in _EXT_SPEC.items()}
_PARAM_SPEC = {
    "hc_reduce_fuse_out": "attn_norm_w mix_out xq_out xsf_out pdl",
    "front_mixed_gemm_csa": "hc_mix main_state idx_state pdl",
    "wq_b_proj_gemm_merged_csa": "indexer_fp8 idx_cache idx_state_block_table swa_cache iq_dst pdl",
    "mqa_logits_fp8_decode_out": "schedule_meta comp_state comp_state_block_table cmp_cache query_x query_out pdl",
    "front_mixed_gemm_hca": "normalized_mix state_slot_mapping state_kv state_gate pdl",
    "wq_b_proj_gemm_merged_hca": (
        "state_ring_entries window_cache compressed_cache "
        "window_page_tokens compressed_page_tokens"
    ),
    "q_rmsnorm_rope_cuda_": "q freqs_cis positions eps",
    "mla_o_inv_rope_quant": "input positions rope_cos rope_sin output_fp8 output_scale",
}
_REQUIRED_EXTENSION_PARAMETERS = {k: tuple(v.split()) for k, v in _PARAM_SPEC.items()}
_DEEP_GEMM_SYMBOLS_BY_COMPONENT = {
    "csa": ("get_num_sms", "get_paged_mqa_logits_metadata", "tf32_hc_prenorm_gemm"),
    "hca": ("tf32_hc_prenorm_gemm",),
}
_EXT_SYMBOL_GETTERS: Dict[str, Any] = {
    "front_mixed_gemm_csa": lambda m: m.front_mixed_gemm_csa,
    "geometry_csa": lambda m: m.geometry_csa,
    "hc_reduce_fuse_out": lambda m: m.hc_reduce_fuse_out,
    "mla_o_inv_rope_quant": lambda m: m.mla_o_inv_rope_quant,
    "mqa_logits_fp8_decode_out": lambda m: m.mqa_logits_fp8_decode_out,
    "wq_b_proj_gemm_merged_csa": lambda m: m.wq_b_proj_gemm_merged_csa,
    "front_mixed_gemm_hca": lambda m: m.front_mixed_gemm_hca,
    "geometry_hca": lambda m: m.geometry_hca,
    "q_rmsnorm_rope_cuda_": lambda m: m.q_rmsnorm_rope_cuda_,
    "wq_b_proj_gemm_merged_hca": lambda m: m.wq_b_proj_gemm_merged_hca,
}
_DEEP_GEMM_SYMBOL_GETTERS: Dict[str, Any] = {
    "get_num_sms": lambda m: m.get_num_sms,
    "get_paged_mqa_logits_metadata": lambda m: m.get_paged_mqa_logits_metadata,
    "tf32_hc_prenorm_gemm": lambda m: m.tf32_hc_prenorm_gemm,
}


def _read_symbol(mod: Any, getters: Mapping[str, Any], name: str) -> Tuple[bool, Any]:
    try:
        return True, getters[name](mod)
    except AttributeError:
        return False, None


def _reqs(table: Mapping[str, Sequence[str]], comps: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({n for c in comps for n in table[c]}))


def _model_geometry_reason(args: Any) -> Optional[str]:
    dim = int(args.dim)
    if dim not in _mw.GEOMETRY_BY_DIM:
        return f"unsupported hidden size {args.dim}"
    g = _mw.GEOMETRY_BY_DIM[dim]
    exp = (
        ("q_lora_rank", args.q_lora_rank, g.q_lora_rank),
        ("n_heads", args.n_heads, g.main_heads),
        ("head_dim", args.head_dim, _mw.HEAD_DIM),
        ("rope_head_dim", args.rope_head_dim, _mw.ROPE_DIM),
        ("o_groups", args.o_groups, g.o_groups),
        ("o_lora_rank", args.o_lora_rank, _mw.O_LORA_RANK),
        ("index_n_heads", args.index_n_heads, _mw.INDEX_HEADS),
        ("index_head_dim", args.index_head_dim, _mw.INDEX_HEAD_DIM),
        ("index_topk", args.index_topk, g.index_topk),
        ("hc_mult", args.hc_mult, _mw.HC),
        ("hc_sinkhorn_iters", args.hc_sinkhorn_iters, _mw.HC_SINKHORN_ITERS),
    )
    bad = [f"{n}={a} (expected {w})" for n, a, w in exp if int(a) != w]
    return "model geometry mismatch: " + "; ".join(bad) if bad else None


def _check_extension_abi(dsv4_mega: Any, comps: Sequence[str]) -> Optional[str]:
    req_syms = _reqs(_EXTENSION_SYMBOLS_BY_COMPONENT, comps)
    resolved: Dict[str, Any] = {}
    missing = []
    for n in req_syms:
        ok, sym = _read_symbol(dsv4_mega, _EXT_SYMBOL_GETTERS, n)
        if ok and callable(sym):
            resolved[n] = sym
        else:
            missing.append(n)
    if missing:
        return "missing DSV4 Mega ABI: " + ", ".join(missing)
    incompat = []
    for fn in req_syms:
        if fn not in _REQUIRED_EXTENSION_PARAMETERS:
            continue
        ps = _REQUIRED_EXTENSION_PARAMETERS[fn]
        try:
            sig = inspect.signature(resolved[fn])
        except (TypeError, ValueError):
            continue
        absent = [p for p in ps if p not in sig.parameters]
        if absent and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            incompat.append(f"{fn} missing {','.join(absent)}")
    return "DSV4 Mega ABI is incompatible: " + "; ".join(incompat) if incompat else None


def _runtime_unavailable_reason(
    device: torch.device, comps: Sequence[str]
) -> tuple[Optional[str], Optional[Any]]:
    device = torch.device(device)
    if device.type != "cuda":
        return f"CUDA is required, got {device}", None
    try:
        cap = torch.cuda.get_device_capability(device)
    except Exception as exc:
        return f"CUDA capability query failed: {exc}", None
    if cap not in _SUPPORTED_CAPABILITIES:
        return f"sm_100a or sm_103a is required, got sm_{cap[0]}{cap[1]}", None
    try:
        from rtp_kernel import dsv4_mega
    except Exception as exc:
        return f"failed to import rtp_kernel.dsv4_mega: {exc}", None
    abi_err = _check_extension_abi(dsv4_mega, comps)
    if abi_err is not None:
        return abi_err, None
    try:
        import deep_gemm
    except Exception as exc:
        return f"failed to import DeepGEMM: {exc}", None
    mdg = [
        n
        for n in _reqs(_DEEP_GEMM_SYMBOLS_BY_COMPONENT, comps)
        if not _read_symbol(deep_gemm, _DEEP_GEMM_SYMBOL_GETTERS, n)[0]
    ]
    return (
        ("DeepGEMM missing DSV4 API: " + ", ".join(mdg), None)
        if mdg
        else (None, dsv4_mega)
    )


def _compiled_geometry_reason(
    args: Any, dsv4_mega: Any, comps: Sequence[str]
) -> Optional[str]:
    g = _mw.GEOMETRY_BY_DIM[int(args.dim)]
    cs = "" if g is _mw.PRO_GEOMETRY else "_flash"
    hs = "_pro" if g is _mw.PRO_GEOMETRY else "_flash"
    emap = {
        "csa": {
            f"n_main{cs}": g.n_main,
            "n_index": _mw.INDEX_HEADS * _mw.INDEX_HEAD_DIM,
            f"n_merged{cs}": g.n_merged,
            f"num_main_heads{cs}": g.main_heads,
            "num_index_heads": _mw.INDEX_HEADS,
            "slot_dtype_bits": 64,
        },
        "hca": {
            f"n_q{hs}": g.n_main,
            f"front_n_fp8{hs}": g.front_fp8_rows,
            "compress_ratio": _mw.HCA_COMPRESS_RATIO,
            "state_width": _mw.HCA_STATE_WIDTH,
            "slot_dtype_bits": 64,
        },
    }
    for comp in comps:
        try:
            geom_fn = (
                dsv4_mega.geometry_csa if comp == "csa" else dsv4_mega.geometry_hca
            )
            c = geom_fn()
        except Exception as exc:
            return f"failed to query DSV4 Mega ABI: {exc}"
        if type(c) is not dict:
            return f"rtp-kernel {comp.upper()} geometry is not a mapping"
        cap = c["max_m"] if "max_m" in c else None
        if type(cap) is not int or cap < _mw.MAX_BATCH:
            return f"rtp-kernel {comp.upper()} max_m={cap!r} < {_mw.MAX_BATCH}"
        bad = {
            k: (c[k] if k in c else None, w)
            for k, w in emap[comp].items()
            if k not in c or c[k] != w
        }
        if bad:
            return f"rtp-kernel {comp.upper()} geometry mismatch: {bad}"
    return None


def require_mega_runtime(device: torch.device, components: Sequence[str]) -> Any:
    """Return ``rtp_kernel.dsv4_mega`` after validating device and component ABI."""
    reason, dm = _runtime_unavailable_reason(device, components)
    if reason is not None:
        raise RuntimeError(reason)
    if dm is None:
        raise RuntimeError("DSV4 Mega runtime unavailable")
    return dm


def mega_decode_unavailable_reason(args: Any, device: torch.device) -> Optional[str]:
    """Return ``None`` when Mega decode is supported, otherwise an explanation."""
    if not bool(args.fp8_kv_cache):
        return "FP8 KV cache is required"
    if int(args.tp_size) != 1:
        return f"TP1 is required, got TP{args.tp_size}"
    r = _model_geometry_reason(args)
    if r is not None:
        return r
    if int(args.kernel_tokens_per_block) not in (128, 256, 512):
        return f"kernel_tokens_per_block={args.kernel_tokens_per_block} not in [128, 256, 512]"
    ratios = set(args.compress_ratios[: args.n_layers])
    comps = tuple(
        c
        for rk, c in ((_mw.COMPRESS_RATIO, "csa"), (_mw.HCA_COMPRESS_RATIO, "hca"))
        if rk in ratios
    )
    if not comps:
        return "no CSA or HCA layers require Mega attention"
    reason, dm = _runtime_unavailable_reason(device, comps)
    return reason if reason is not None else _compiled_geometry_reason(args, dm, comps)


@dataclass
class _MegaWsBase:
    hc_partial: torch.Tensor
    hc_sum_sq: torch.Tensor
    collapsed: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    mix: torch.Tensor
    hidden_fp8: torch.Tensor
    hidden_sf: torch.Tensor
    front_out: torch.Tensor
    o_proj_fp8: torch.Tensor
    o_proj_scale: torch.Tensor


@dataclass
class MegaCSALayerWorkspace(_MegaWsBase):
    """Per-forward scratch tensors for Mega CSA attention decode."""

    window_y: torch.Tensor
    indexer_weights: torch.Tensor
    q_lora_fp8: torch.Tensor
    q_lora_sf: torch.Tensor
    indexer_q: torch.Tensor
    indexer_folded_weights: torch.Tensor


@dataclass
class MegaHCALayerWorkspace(_MegaWsBase):
    """Per-forward scratch tensors for Mega HCA attention decode."""

    q_raw: torch.Tensor


@dataclass
class MegaCSASlotMappings:
    """Validated CUDA int64 slot-mapping views for Mega CSA decode."""

    main_state_rows: torch.Tensor
    indexer_state_rows: torch.Tensor
    main_destinations: torch.Tensor
    indexer_destinations: torch.Tensor
    swa_destinations: torch.Tensor


@dataclass
class MegaHCASlotMappings:
    """Validated CUDA int64 slot-mapping views for Mega HCA decode."""

    state_rows: torch.Tensor
    compressed_destinations: torch.Tensor
    window_destinations: torch.Tensor


class MegaCSARuntime:
    """Runtime metadata shared by Mega CSA/HCA layers in one transformer."""

    _DEVICE_SM_COUNTS: Dict[int, int] = {}

    def __init__(self) -> None:
        self._step, self._metadata_id, self._schedule_step = 0, None, -1
        self._schedule_key: Optional[Tuple[str, int, int, int]] = None
        self._schedule: Optional[torch.Tensor] = None
        self._rope_cache: Dict[
            int, Tuple[ReferenceType, Optional[int], Tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self._hca_sub16_workspaces: Dict[
            Tuple[int, int, str, _mw.CSAGeometry], MegaHCALayerWorkspace
        ] = {}
        self._hca_front_inputs: Dict[
            Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int]]
        ] = {}
        self._mqa_request_ids_cache: Dict[Tuple[str, int, int], torch.Tensor] = {}

    def begin_decode(self, metadata: Any) -> None:
        self._step += 1
        self._metadata_id = id(metadata)

    @staticmethod
    def num_hc_splits(m: int, device: torch.device, dim: int = _mw.DIM) -> int:
        dev = torch.device(device)
        if dev.type == "cuda":
            di = (
                int(dev.index) if dev.index is not None else torch.cuda.current_device()
            )
            if di in MegaCSARuntime._DEVICE_SM_COUNTS:
                ns = MegaCSARuntime._DEVICE_SM_COUNTS[di]
            else:
                ns = int(torch.cuda.get_device_properties(di).multi_processor_count)
                MegaCSARuntime._DEVICE_SM_COUNTS[di] = ns
        else:
            ns = torch.cuda.get_device_properties(dev).multi_processor_count
        return max(
            min(max(ns, 1) // max((m + 63) // 64, 1), ((_mw.HC * dim + 63) // 64) // 4),
            1,
        )

    @staticmethod
    def _alloc_common(
        m: int,
        ns: int,
        dev: torch.device,
        g: _mw.CSAGeometry,
        pm: int,
        fcols: int,
        *,
        zero_phys: bool,
    ) -> tuple:
        mk = torch.zeros if zero_phys else torch.empty
        og, ohpg = g.o_groups, g.main_heads // g.o_groups
        om = ((m + 3) // 4) * 4
        hfp8 = torch.empty(pm, g.dim, dtype=torch.float8_e4m3fn, device=dev)
        if zero_phys:
            hfp8.view(torch.uint8).zero_()
        hm, f32 = (pm if zero_phys else m), torch.float32
        osc = torch.empty(og * ohpg * om, dtype=torch.int32, device=dev)
        op = torch.empty(
            og, m, ohpg * _mw.HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev
        ).transpose(0, 1)
        os_ = osc.as_strided((og, m, ohpg), (ohpg * om, 1, om)).transpose(0, 1)
        return (
            torch.empty(ns, m, _mw.HC_MIX, dtype=f32, device=dev),
            torch.empty(ns, m, dtype=f32, device=dev),
            mk(pm, g.dim, dtype=torch.bfloat16, device=dev),
            torch.empty(m, _mw.HC, dtype=f32, device=dev),
            mk(hm, _mw.HC, dtype=f32, device=dev),
            mk(hm, _mw.HC, _mw.HC, dtype=f32, device=dev),
            mk(hm, _mw.HC_MIX, dtype=f32, device=dev),
            hfp8,
            mk(pm, g.dim // 128, dtype=torch.uint8, device=dev),
            mk(pm, fcols, dtype=torch.bfloat16, device=dev),
            op,
            os_,
        )

    def layer_workspace(
        self,
        m: int,
        num_split: int,
        device: torch.device,
        geometry: _mw.CSAGeometry = _mw.PRO_GEOMETRY,
    ) -> MegaCSALayerWorkspace:
        g, f32, fp8 = geometry, torch.float32, torch.float8_e4m3fn
        c = self._alloc_common(
            m, num_split, device, g, m, g.front_out_dim, zero_phys=False
        )
        wy = torch.empty(m, _mw.HEAD_DIM, dtype=f32, device=device)
        iw = torch.empty(m, _mw.INDEX_HEADS, dtype=f32, device=device)
        qlf = torch.empty(m, g.q_lora_rank, dtype=fp8, device=device)
        qls = torch.empty(m, g.q_lora_rank // 128, dtype=torch.uint8, device=device)
        iq = torch.empty(m, _mw.INDEX_HEADS, 128, dtype=fp8, device=device)
        ifw = torch.empty(m, _mw.INDEX_HEADS, dtype=f32, device=device)
        return MegaCSALayerWorkspace(*c, wy, iw, qlf, qls, iq, ifw)

    def hca_layer_workspace(
        self,
        m: int,
        num_split: int,
        device: torch.device,
        geometry: _mw.CSAGeometry = _mw.PRO_GEOMETRY,
    ) -> MegaHCALayerWorkspace:
        g, sub16 = geometry, m < 16
        key = (m, num_split, str(device), g)
        if sub16 and key in self._hca_sub16_workspaces:
            return self._hca_sub16_workspaces[key]
        c = self._alloc_common(
            m,
            num_split,
            device,
            g,
            16 if sub16 else m,
            g.front_fp8_rows,
            zero_phys=sub16,
        )
        ws = MegaHCALayerWorkspace(
            *c, torch.empty(m, g.n_main, dtype=torch.bfloat16, device=device)
        )
        if sub16 and not (
            ws.q_raw.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            self._hca_sub16_workspaces[key] = ws
        return ws

    def logits(self, m: int, cap: int, device: torch.device) -> torch.Tensor:
        cols = ((cap + _mw.MQA_SPLIT_KV - 1) // _mw.MQA_SPLIT_KV) * _mw.MQA_SPLIT_KV
        return torch.empty(m, cols, dtype=torch.float32, device=device)

    def _val_slots(
        self,
        meta: Any,
        m: int,
        phase: str,
        st_tags: Tuple[str, ...],
        wr_tags: Tuple[str, ...],
    ) -> tuple:
        if self._metadata_id != id(meta):
            raise RuntimeError(f"begin_decode() must run before {phase} loop")
        st, wr = meta.compressor_state_slot_mappings, meta.pool_write_slot_mappings
        out = []
        for n, src in [(t, st[t] if t in st else None) for t in st_tags] + [
            (t, wr[t] if t in wr else None) for t in wr_tags
        ]:
            if src is None or int(src.numel()) < m:
                raise RuntimeError(f"missing {n} slots")
            if not src.is_cuda or not src.is_contiguous() or src.dtype != torch.int64:
                raise TypeError(
                    f"{n} slots must be int64 (got {src.dtype}, cuda={src.is_cuda}, contig={src.is_contiguous()})"
                )
            out.append(src)
        return tuple(out)

    def slot_mappings(self, metadata: Any, m: int) -> MegaCSASlotMappings:
        return MegaCSASlotMappings(
            *self._val_slots(
                metadata,
                m,
                "CSA",
                (_kv.CSA_STATE, _kv.INDEXER_STATE),
                (_kv.CSA_KV, _kv.INDEXER_KV, _kv.SWA_KV),
            )
        )

    def hca_slot_mappings(self, metadata: Any, m: int) -> MegaHCASlotMappings:
        return MegaHCASlotMappings(
            *self._val_slots(
                metadata, m, "HCA", (_kv.HCA_STATE,), (_kv.HCA_KV, _kv.SWA_KV)
            )
        )

    def mqa_schedule(self, context_lens: torch.Tensor, epb: int) -> torch.Tensor:
        if context_lens.dim() != 2:
            raise ValueError("MQA context lengths must be [B,S]")
        c2d = context_lens.contiguous()
        key = (str(context_lens.device), int(c2d.shape[0]), int(c2d.shape[1]), epb)
        if (
            self._schedule_step == self._step
            and self._schedule_key == key
            and self._schedule is not None
        ):
            return self._schedule
        import deep_gemm

        bsz, sl = int(c2d.shape[0]), int(c2d.shape[1])
        rk = (str(c2d.device), bsz, sl)
        if rk in self._mqa_request_ids_cache:
            rids = self._mqa_request_ids_cache[rk]
        else:
            rids = torch.arange(bsz, dtype=torch.int32, device=c2d.device)
            if sl != 1:
                rids = rids.repeat_interleave(sl).contiguous()
            if not (c2d.is_cuda and torch.cuda.is_current_stream_capturing()):
                self._mqa_request_ids_cache[rk] = rids
        sched = deep_gemm.get_paged_mqa_logits_metadata(
            c2d.reshape(bsz * sl, 1), epb, deep_gemm.get_num_sms(), indices=rids
        )
        self._schedule, self._schedule_key, self._schedule_step = sched, key, self._step
        return sched

    def rope_tables(self, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if freqs_cis.dtype != torch.complex64 or freqs_cis.dim() != 2:
            raise TypeError("DSV4 mega requires 2D complex64 freqs_cis")
        key, ver = id(freqs_cis), (
            None if freqs_cis.is_inference() else freqs_cis._version
        )
        c = self._rope_cache[key] if key in self._rope_cache else None
        if c is None or c[0]() is not freqs_cis or c[1] != ver:
            tables, cache = (
                freqs_cis.real.contiguous(),
                freqs_cis.imag.contiguous(),
            ), self._rope_cache
            if not (freqs_cis.is_cuda and torch.cuda.is_current_stream_capturing()):
                cache[key] = (
                    ref(freqs_cis, lambda _: cache.pop(key, None)),
                    ver,
                    tables,
                )
            return tables
        return c[2]

    def hca_padded_front_inputs(
        self, pos_i64: torch.Tensor, sr: torch.Tensor, m: int, metadata: Any = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if m >= 16:
            return pos_i64, sr
        if metadata is not None:
            p16 = metadata.hca_front_position_ids_16
            r16 = metadata.hca_front_state_rows_16
            if (
                p16 is not None
                and r16 is not None
                and all(
                    x.data_ptr() == y.data_ptr()
                    and int(x.numel()) >= 16
                    and x.device == y.device
                    and x.dtype == y.dtype
                    for x, y in ((p16, pos_i64), (r16, sr))
                )
            ):
                return p16[:16], r16[:16]
        key = (m, str(pos_i64.device))
        sig = (self._step, int(pos_i64.data_ptr()), int(sr.data_ptr()))
        if key not in self._hca_front_inputs:
            pp = torch.zeros(16, dtype=torch.int64, device=pos_i64.device)
            rp = torch.full((16,), -1, dtype=torch.int64, device=sr.device)
            ps = None
        else:
            pp, rp, ps = self._hca_front_inputs[key]
        if ps != sig:
            pp[:m].copy_(pos_i64)
            rp[:m].copy_(sr[:m])
            if not (pos_i64.is_cuda and torch.cuda.is_current_stream_capturing()):
                self._hca_front_inputs[key] = (pp, rp, sig)
        return pp, rp


__all__ = (
    "MegaCSALayerWorkspace MegaCSARuntime MegaCSASlotMappings "
    "MegaHCALayerWorkspace MegaHCASlotMappings "
    "mega_decode_unavailable_reason require_mega_runtime"
).split()
