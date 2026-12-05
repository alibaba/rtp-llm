"""Thin TP1 DSV4 CSA & HCA attention-sublayer megakernel adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4.indexer_topk import persistent_topk_bucket_bound

from . import mega_weights as _mw
from .mega_runtime import MegaCSARuntime, MegaCSASlotMappings, MegaHCASlotMappings


@dataclass(frozen=True)
class MegaCSAPoolContext:
    """Bound device pool views and slot mappings for Mega CSA decode."""

    main_state: torch.Tensor
    indexer_state: torch.Tensor
    main_cache: torch.Tensor
    indexer_cache: torch.Tensor
    swa_cache: torch.Tensor
    main_state_block_table: torch.Tensor
    indexer_state_block_table: torch.Tensor
    indexer_block_table: torch.Tensor
    main_entries: int
    indexer_entries: int
    swa_entries: int
    main_state_entries: int
    indexer_state_entries: int
    main_state_tokens_per_block: int
    indexer_state_tokens_per_block: int
    main_stride_bytes: int
    indexer_stride_bytes: int
    swa_stride_bytes: int
    slots: MegaCSASlotMappings


@dataclass(frozen=True)
class MegaHCAPoolContext:
    """Bound device pool views and slot mappings for Mega HCA decode."""

    state_kv: torch.Tensor
    state_gate: torch.Tensor
    compressed_cache: torch.Tensor
    swa_cache: torch.Tensor
    compressed_entries: int
    swa_entries: int
    state_ring_entries: int
    slots: MegaHCASlotMappings


def _persistent_topk_chunk_bound(metadata: Any, width: int) -> int:
    try:
        cap = torch.cuda.is_current_stream_capturing()
    except Exception:
        cap = False
    graph, ms = bool(metadata.is_cuda_graph), int(metadata.max_seq_len)
    if (cap or graph) and ms > 0:
        return persistent_topk_bucket_bound(
            (ms + _mw.COMPRESS_RATIO - 1) // _mw.COMPRESS_RATIO, int(width)
        )
    return max(int(width), 1)


class _MegaAdapterBase:
    """Shared lifecycle, geometry checks, pool binding, and HC pre/post projection."""

    _COMPONENT, _CMP_TAG, _SLICE_HC_WS, _WEIGHTS_CLS = "", "", False, None
    supports_fused_outputs: bool = True

    def __init__(
        self, block: Any, layer_weights: Dict[str, torch.Tensor], rt: MegaCSARuntime
    ) -> None:
        if not self._COMPONENT or self._WEIGHTS_CLS is None:
            raise ValueError(
                f"{type(self).__name__} requires component and weights class"
            )
        self._geometry = self._validate_geometry(block)
        self.weights = self._WEIGHTS_CLS.from_layer_weights(
            layer_weights, self._geometry
        )
        self.runtime, self._runtime_checked = rt, False

    @staticmethod
    def _validate_geometry(block: Any) -> _mw.CSAGeometry:
        raise NotImplementedError

    def _bind_pools(self, block: Any, meta: Any, tc: int) -> Any:
        raise NotImplementedError

    def _alloc_layer_workspace(self, tc: int, ns: int, dev: torch.device) -> Any:
        raise NotImplementedError

    def _prepare_sublayer_inputs(
        self, attn: Any, bs: int, ql: int, tc: int, meta: Any, pools: Any
    ) -> Any:
        raise NotImplementedError

    def _run_attention_kernels(
        self, ctx: tuple, meta: Any, pools: Any, ws: Any, dm: Any, prep: Any
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @staticmethod
    def supports_decode_shape(hidden: torch.Tensor, metadata: Any) -> bool:
        if hidden.dim() != 4 or metadata is None:
            return False
        bs, ql = int(hidden.shape[0]), int(hidden.shape[1])
        try:
            mb, mq = metadata.batch_size, metadata.q_len_per_req
        except AttributeError:
            return False
        if mb is None or mq is None:
            return False
        return (
            1 <= bs
            and 1 <= ql
            and bs * ql <= _mw.MAX_BATCH
            and int(mb) == bs
            and int(mq) == ql
        )

    @staticmethod
    def _validate_base_geometry(
        attn: Any, exp_ratio: int, label: str, want_idx: bool
    ) -> _mw.CSAGeometry:
        dim = int(attn.dim)
        if dim not in _mw.GEOMETRY_BY_DIM:
            raise ValueError(f"DSV4 {label} mega dim={attn.dim}")
        g = _mw.GEOMETRY_BY_DIM[dim]
        exp = (
            ("tp_size", attn.tp_size, 1),
            ("tp_rank", attn.tp_rank, 0),
            ("compress_ratio", attn.compress_ratio, exp_ratio),
            ("q_lora_rank", attn.q_lora_rank, g.q_lora_rank),
            ("n_heads", attn.n_heads, g.main_heads),
            ("head_dim", attn.head_dim, _mw.HEAD_DIM),
            ("rope_head_dim", attn.rope_head_dim, _mw.ROPE_DIM),
            ("o_groups", attn.n_groups, g.o_groups),
            ("o_lora_rank", attn.o_lora_rank, _mw.O_LORA_RANK),
        )
        probs = [f"{n}={a}!={w}" for n, a, w in exp if int(a) != w]
        idx = attn.indexer
        if want_idx and idx is None:
            probs.append("CSA indexer missing")
        elif want_idx and idx is not None:
            if int(idx.n_heads) != _mw.INDEX_HEADS:
                probs.append(f"index_n_heads={idx.n_heads}!={_mw.INDEX_HEADS}")
            if int(idx.head_dim) != _mw.INDEX_HEAD_DIM:
                probs.append(f"index_head_dim={idx.head_dim}!={_mw.INDEX_HEAD_DIM}")
        elif not want_idx and idx is not None:
            probs.append("HCA must not have an indexer")
        if probs:
            raise ValueError(f"{label} mega mismatch: " + "; ".join(probs))
        return g

    @staticmethod
    def _require_pools(
        items: Tuple[Tuple[str, Optional[torch.Tensor]], ...],
    ) -> Tuple[torch.Tensor, ...]:
        missing = [k for k, v in items if v is None]
        if missing:
            raise RuntimeError("DSV4 mega pools unavailable: " + ", ".join(missing))
        return tuple(v for _, v in items)  # type: ignore[misc]

    @staticmethod
    def _require_block_table(meta: Any, at: str, bs: int) -> torch.Tensor:
        t = meta.pool_block_tables[at] if at in meta.pool_block_tables else None
        if t is None or int(t.shape[0]) < bs:
            raise RuntimeError(f"missing {at} block table")
        t = t[:bs]
        if t.dtype != torch.int32 or not t.is_contiguous():
            raise TypeError(f"{at} block table must be contiguous int32")
        return t

    def _require_runtime(self, device: torch.device) -> Any:
        if self._runtime_checked:
            from rtp_kernel import dsv4_mega

            return dsv4_mega
        from .mega_runtime import require_mega_runtime

        dm = require_mega_runtime(device, (self._COMPONENT,))
        self._runtime_checked = True
        return dm

    def _run_bound(
        self,
        block: Any,
        hidden: torch.Tensor,
        metadata: Any,
        *,
        kv_cache: Optional[Any],
        runner: Callable,
    ) -> Any:
        g, bs, ql = self._geometry, int(hidden.shape[0]), int(hidden.shape[1])
        tc = bs * ql
        if (
            hidden.dim() != 4
            or tuple(hidden.shape[2:]) != (_mw.HC, g.dim)
            or bs < 1
            or ql < 1
            or tc > _mw.MAX_BATCH
        ):
            raise ValueError(f"bad DSV4 mega hidden {tuple(hidden.shape)}")
        if (
            hidden.dtype != torch.bfloat16
            or not hidden.is_cuda
            or not hidden.is_contiguous()
        ):
            raise TypeError("DSV4 mega hidden must be contiguous CUDA bfloat16")
        if (
            metadata.batch_size != bs
            or metadata.q_len_per_req != ql
            or metadata.position_ids is None
            or metadata.position_ids_long is None
        ):
            raise ValueError("DSV4 mega metadata invalid")
        dm, attn = self._require_runtime(hidden.device), block.attn
        pkv, pbt = attn._kv_cache, attn._block_tables_by_type
        if kv_cache is not None:
            attn._kv_cache = kv_cache
        attn._block_tables_by_type = metadata.pool_block_tables
        try:
            attn._ensure_freqs_cis_bound()
            return runner(
                block, hidden, metadata, self._bind_pools(block, metadata, tc), dm
            )
        finally:
            attn._kv_cache, attn._block_tables_by_type = pkv, pbt

    def forward_attention_sublayer(
        self,
        block: Any,
        hidden: torch.Tensor,
        metadata: Any,
        *,
        kv_cache: Optional[Any] = None,
    ) -> torch.Tensor:
        return self._run_bound(
            block, hidden, metadata, kv_cache=kv_cache, runner=self._forward_bound
        )

    def forward_attention_sublayer_outputs(
        self,
        block: Any,
        hidden: torch.Tensor,
        metadata: Any,
        *,
        kv_cache: Optional[Any] = None,
    ) -> tuple:
        return self._run_bound(
            block,
            hidden,
            metadata,
            kv_cache=kv_cache,
            runner=self._forward_bound_outputs,
        )

    def _forward_bound(
        self,
        block: Any,
        hidden: torch.Tensor,
        metadata: Any,
        pools: Any,
        dsv4_mega: Any,
    ) -> torch.Tensor:
        return block.attn_hc.post(
            *self._forward_bound_outputs(block, hidden, metadata, pools, dsv4_mega)
        )

    def _forward_bound_outputs(
        self, block: Any, hidden: torch.Tensor, meta: Any, pools: Any, dm: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attn, bs, ql, tc, p32, p64, rope, ns = self._prep_forward(
            block, hidden, meta, self._CMP_TAG
        )
        ws = self._alloc_layer_workspace(tc, ns, hidden.device)
        prep = self._prepare_sublayer_inputs(attn, bs, ql, tc, meta, pools)
        self._run_hc_front(
            block,
            dm,
            hidden.view(tc, _mw.HC, self._geometry.dim),
            ws,
            ns,
            tc,
            slice_ws=self._SLICE_HC_WS,
        )
        q_ready, topk_arg = self._run_attention_kernels(
            (block, attn, bs, ql, tc, p32, p64, rope), meta, pools, ws, dm, prep
        )
        return self._finish_attn_and_proj(
            (attn, dm, ws, meta, p64, rope, hidden), q_ready, topk_arg, self._CMP_TAG
        )

    def _prep_forward(
        self, block: Any, hidden: torch.Tensor, meta: Any, cmp_tag: str
    ) -> tuple:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
            get_or_build_sched_meta,
        )

        g, attn = self._geometry, block.attn
        bs, ql = int(hidden.shape[0]), int(hidden.shape[1])
        tc = bs * ql
        p32, p64 = meta.position_ids[:tc], meta.position_ids_long[:tc]
        if p32.dtype != torch.int32 or p64.dtype != torch.int64:
            raise TypeError("mega positions must provide int32 and int64")
        for at in (_kv.SWA_KV, cmp_tag):
            bt = meta.pool_block_tables[at] if at in meta.pool_block_tables else None
            if attn._pool_view_3d_fp8(at) is None or bt is None or bt.numel() == 0:
                raise RuntimeError(f"FlashMLA {at} unavailable")
        if (
            None in (meta.swa_abs_idx, meta.req_id_per_token, meta.swa_global_slots)
            or cmp_tag not in meta.paged_pool_tokens_per_block
        ):
            raise RuntimeError("mega metadata incomplete for FlashMLA")
        attn._get_fp8_decode_op()
        get_or_build_sched_meta(
            meta,
            batch_size=bs,
            q_len=ql,
            num_heads=attn.n_heads,
            topk=attn.window_size,
            extra_attn_type=cmp_tag,
        )
        rope = self.runtime.rope_tables(attn.freqs_cis)
        return (
            attn,
            bs,
            ql,
            tc,
            p32,
            p64,
            rope,
            self.runtime.num_hc_splits(tc, hidden.device, g.dim),
        )

    def _run_hc_front(
        self,
        block: Any,
        dm: Any,
        hrows: torch.Tensor,
        ws: Any,
        ns: int,
        tc: int,
        *,
        slice_ws: bool,
    ) -> None:
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import tf32_hc_prenorm_gemm

        w, s = self.weights, (slice(0, tc) if slice_ws else slice(None))
        tf32_hc_prenorm_gemm(
            hrows.view(tc, _mw.HC * self._geometry.dim),
            w.hc_fn,
            ws.hc_partial,
            ws.hc_sum_sq,
            ns,
        )
        dm.hc_reduce_fuse_out(
            hrows,
            ws.hc_partial,
            ws.hc_sum_sq,
            w.hc_base,
            w.hc_scale,
            block.attn_hc.hc_eps,
            block.attn_hc.norm_eps,
            ws.collapsed[s],
            ws.pre,
            ws.post[s],
            ws.comb[s],
            with_post_comb=False,
            attn_norm_w=w.attn_norm,
            attn_norm_eps=block.attn_hc.norm_eps,
            mix_out=ws.mix[s],
            xq_out=ws.hidden_fp8[s].view(torch.uint8),
            xsf_out=ws.hidden_sf[s],
            pdl=False,
        )

    def _finish_attn_and_proj(
        self, ctx: tuple, q_ready: torch.Tensor, topk_arg: torch.Tensor, cmp_tag: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attn, dm, ws, meta, p64, rope, hidden = ctx
        g, bs, ql = self._geometry, int(hidden.shape[0]), int(hidden.shape[1])
        tc, (rcos, rsin) = bs * ql, rope
        att = attn._forward_decode_compressed(
            q_ready, topk_arg, bs, ql, meta, cmp_attn_type=cmp_tag
        )
        dm.mla_o_inv_rope_quant(
            att.view(tc, g.main_heads, _mw.HEAD_DIM),
            p64,
            rcos,
            rsin,
            ws.o_proj_fp8,
            ws.o_proj_scale,
        )
        out = attn._lin(
            attn.wo_b,
            attn._wo_a_einsum_from_fp8(ws.o_proj_fp8, ws.o_proj_scale, bs, ql).flatten(
                2
            ),
        )
        return (
            out,
            hidden,
            ws.post[:tc].view(bs, ql, _mw.HC, 1),
            ws.comb[:tc].view(bs, ql, _mw.HC, _mw.HC),
        )


class MegaCSAAdapter(_MegaAdapterBase):
    """Own per-layer CSA packed weights; orchestration and scratch stay shared."""

    _COMPONENT, _CMP_TAG, _SLICE_HC_WS = "csa", _kv.CSA_KV, False
    _WEIGHTS_CLS = _mw.MegaCSAWeights

    @staticmethod
    def _validate_geometry(block: Any) -> _mw.CSAGeometry:
        return _MegaAdapterBase._validate_base_geometry(
            block.attn, _mw.COMPRESS_RATIO, "CSA", True
        )

    def _bind_pools(self, block: Any, meta: Any, tc: int) -> MegaCSAPoolContext:
        attn, bs = block.attn, int(meta.batch_size)
        ms, idxs, mc, ic, sc = self._require_pools(
            (
                ("CSA_STATE", attn._pool_view(_kv.CSA_STATE)),
                ("INDEXER_STATE", attn._pool_view(_kv.INDEXER_STATE)),
                ("CSA_KV", attn._pool_raw_u8(_kv.CSA_KV)),
                ("INDEXER_KV", attn._pool_raw_u8(_kv.INDEXER_KV)),
                ("SWA_KV", attn._pool_raw_u8(_kv.SWA_KV)),
            )
        )
        epb = tuple(
            attn._pool_entries_per_block(t)
            for t in (
                _kv.CSA_KV,
                _kv.INDEXER_KV,
                _kv.SWA_KV,
                _kv.CSA_STATE,
                _kv.INDEXER_STATE,
            )
        )
        tpb_m = meta.paged_pool_tokens_per_block
        mst, ist = (
            int(tpb_m[t] if t in tpb_m else 0)
            for t in (_kv.CSA_STATE, _kv.INDEXER_STATE)
        )
        if epb[1] not in (32, 64, 128) or min(*epb, mst, ist) <= 0:
            raise ValueError(f"bad CSA pool geometry ie={epb[1]}")
        bts = tuple(
            self._require_block_table(meta, t, bs)
            for t in (_kv.CSA_STATE, _kv.INDEXER_STATE, _kv.INDEXER_KV)
        )
        sbs = tuple(int(x.stride(0) * x.element_size()) for x in (mc, ic, sc))
        return MegaCSAPoolContext(
            ms,
            idxs,
            mc,
            ic,
            sc,
            *bts,
            *epb,
            mst,
            ist,
            *sbs,
            self.runtime.slot_mappings(meta, tc),
        )

    def _alloc_layer_workspace(self, tc: int, ns: int, dev: torch.device) -> Any:
        return self.runtime.layer_workspace(tc, ns, dev, self._geometry)

    def _prepare_sublayer_inputs(
        self, attn: Any, bs: int, ql: int, tc: int, meta: Any, p: MegaCSAPoolContext
    ) -> tuple:
        clpt = meta.compressed_lens_per_token
        c2d = clpt[_mw.COMPRESS_RATIO] if _mw.COMPRESS_RATIO in clpt else None
        if (
            c2d is None
            or c2d.dim() != 2
            or int(c2d.shape[0]) < bs
            or int(c2d.shape[1]) < ql
        ):
            raise RuntimeError("missing per-token CSA compressed lengths")
        c2d = c2d[:bs, :ql].contiguous()
        clens = c2d.view(tc)
        if clens.dtype != torch.int32 or not clens.is_cuda or not clens.is_contiguous():
            raise TypeError("compressed lengths must be contiguous CUDA int32")
        topk, tb = int(attn.indexer.index_topk), meta.topk_buffer_compressed
        if (
            tb.dim() != 3
            or int(tb.shape[0]) < bs
            or int(tb.shape[1]) < ql
            or int(tb.shape[2]) < topk
            or tb.dtype != torch.int32
            or not tb.is_cuda
            or not tb.is_contiguous()
        ):
            raise TypeError("TopK output must be contiguous CUDA int32")
        tout = tb[:bs, :ql, :topk].reshape(tc, topk)
        logits = self.runtime.logits(
            tc, int(p.indexer_block_table.shape[1]) * p.indexer_entries, tb.device
        )
        sched = self.runtime.mqa_schedule(c2d, p.indexer_entries)
        return c2d, clens, topk, tout, logits, sched, meta.req_id_per_token[:tc]

    def _run_attention_kernels(
        self,
        ctx: tuple,
        meta: Any,
        p: MegaCSAPoolContext,
        ws: Any,
        dm: Any,
        prep: tuple,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from rtp_llm.models_py.modules.dsv4.fp8.indexer import _get_topk_workspace
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        block, attn, bs, ql, tc, p32, p64, rope = ctx
        c2d, clens, topk, tout, logits, sched, rids = prep
        g, w, sl, (rcos, rsin) = self._geometry, self.weights, p.slots, rope
        dm.front_mixed_gemm_csa(
            ws.collapsed,
            ws.hidden_fp8,
            ws.hidden_sf,
            w.front_bf16,
            w.front_fp8,
            w.front_sf,
            ws.mix,
            w.hc_base,
            w.hc_scale,
            ws.post,
            ws.comb.view(tc, _mw.HC * _mw.HC),
            out=ws.front_out,
            hc_eps=block.attn_hc.hc_eps,
            main_state=p.main_state,
            main_ape=w.main_ape,
            main_state_row=sl.main_state_rows,
            ape_phase=p32,
            idx_state=p.indexer_state,
            idx_state_row=sl.indexer_state_rows,
            idx_ape=w.indexer_ape,
            win_y2=ws.window_y,
            w64=ws.indexer_weights,
            pdl=True,
        )
        q_raw, iq, fw = dm.wq_b_proj_gemm_merged_csa(
            ws.q_lora_fp8,
            ws.q_lora_sf,
            w.wq_b_fp8,
            w.wq_b_sf,
            p32,
            rcos,
            rsin,
            mock_post=False,
            cmp_pos=p64,
            idx_norm=w.indexer_norm,
            cos_tab=rcos,
            sin_tab=rsin,
            idx_state=p.indexer_state,
            idx_state_row=sl.indexer_state_rows,
            state_ring_entries=p.indexer_state_entries,
            idx_state_block_table=p.indexer_state_block_table,
            idx_token_to_req=rids,
            idx_state_tokens_per_block=p.indexer_state_tokens_per_block,
            win_y2=ws.window_y,
            win_norm=w.window_norm,
            q_y=ws.front_out[:, : g.q_lora_rank],
            q_norm_w=w.q_norm,
            q_eps=attn.eps,
            indexer_fp8=True,
            iq_weights=ws.indexer_weights,
            idx_cache=p.indexer_cache,
            idx_dst=sl.indexer_destinations,
            idx_entries_per_block=p.indexer_entries,
            idx_block_stride_bytes=p.indexer_stride_bytes,
            swa_cache=p.swa_cache,
            swa_dst=sl.swa_destinations,
            swa_entries_per_block=p.swa_entries,
            swa_block_stride_bytes=p.swa_stride_bytes,
            iq_dst=ws.indexer_q,
            iq_dst_sf=ws.indexer_folded_weights,
            pdl=True,
        )[:3]
        dm.mqa_logits_fp8_decode_out(
            iq,
            p.indexer_cache,
            fw,
            c2d,
            p.indexer_block_table[:bs],
            sched,
            logits,
            kv_entries_per_block=p.indexer_entries,
            kv_block_stride_bytes=p.indexer_stride_bytes,
            cmp_pos=p64,
            comp_norm=w.main_compressor_norm,
            cos_tab=rcos,
            sin_tab=rsin,
            comp_state=p.main_state,
            comp_state_row=sl.main_state_rows,
            comp_state_ring_entries=p.main_state_entries,
            comp_state_block_table=p.main_state_block_table,
            comp_token_to_req=rids,
            comp_state_tokens_per_block=p.main_state_tokens_per_block,
            cmp_cache=p.main_cache,
            cmp_dst=sl.main_destinations,
            cmp_entries_per_block=p.main_entries,
            cmp_block_stride_bytes=p.main_stride_bytes,
            query_x=q_raw,
            query_positions=p64,
            query_cos=rcos,
            query_sin=rsin,
            query_out=q_raw,
            query_eps=attn.eps,
            pdl=True,
        )
        rtp_llm_ops.dsv4_persistent_topk(
            logits,
            clens,
            tout,
            _get_topk_workspace(q_raw.device),
            topk,
            _persistent_topk_chunk_bound(meta, int(logits.shape[1])),
        )
        return q_raw.view(bs, ql, g.main_heads, _mw.HEAD_DIM), tout.view(bs, ql, topk)


class MegaHCAAdapter(_MegaAdapterBase):
    """Own per-layer HCA packed weights; orchestration and scratch stay shared."""

    _COMPONENT, _CMP_TAG, _SLICE_HC_WS = "hca", _kv.HCA_KV, True
    _WEIGHTS_CLS = _mw.MegaHCAWeights

    @staticmethod
    def _validate_geometry(block: Any) -> _mw.CSAGeometry:
        return _MegaAdapterBase._validate_base_geometry(
            block.attn, _mw.HCA_COMPRESS_RATIO, "HCA", False
        )

    def _bind_pools(self, block: Any, meta: Any, tc: int) -> MegaHCAPoolContext:
        attn = block.attn
        st, cc, sc = self._require_pools(
            (
                ("HCA_STATE", attn._pool_view(_kv.HCA_STATE)),
                ("HCA_KV", attn._pool_raw_u8(_kv.HCA_KV)),
                ("SWA_KV", attn._pool_raw_u8(_kv.SWA_KV)),
            )
        )
        if (
            int(st.shape[-1]) != 2 * _mw.HCA_STATE_WIDTH
            or st.dtype != torch.float32
            or not st.is_contiguous()
        ):
            raise ValueError(
                f"HCA_STATE must be contiguous fp32 [..., {2 * _mw.HCA_STATE_WIDTH}]"
            )
        sr = st.view(-1, 2 * _mw.HCA_STATE_WIDTH)
        ce, se, re = (
            attn._pool_entries_per_block(t)
            for t in (_kv.HCA_KV, _kv.SWA_KV, _kv.HCA_STATE)
        )
        if min(ce, se) <= 0 or re < _mw.HCA_COMPRESS_RATIO:
            raise ValueError(f"invalid HCA pool entries: cmp={ce} swa={se} ring={re}")
        s_kv, s_g = sr.narrow(1, 0, _mw.HCA_STATE_WIDTH), sr.narrow(
            1, _mw.HCA_STATE_WIDTH, _mw.HCA_STATE_WIDTH
        )
        return MegaHCAPoolContext(
            s_kv, s_g, cc, sc, ce, se, re, self.runtime.hca_slot_mappings(meta, tc)
        )

    def _alloc_layer_workspace(self, tc: int, ns: int, dev: torch.device) -> Any:
        return self.runtime.hca_layer_workspace(tc, ns, dev, self._geometry)

    def _prepare_sublayer_inputs(
        self, attn: Any, bs: int, ql: int, tc: int, meta: Any, p: MegaHCAPoolContext
    ) -> tuple:
        del tc, p
        win = int(attn.window_size)
        ttr = meta.topk_total_by_ratio
        dt = ttr[_mw.HCA_COMPRESS_RATIO] if _mw.HCA_COMPRESS_RATIO in ttr else None
        if (
            dt is None
            or dt.dim() != 3
            or int(dt.shape[0]) < bs
            or int(dt.shape[1]) < ql
        ):
            raise RuntimeError("missing HCA dense compressed index")
        return win, dt

    def _run_attention_kernels(
        self,
        ctx: tuple,
        meta: Any,
        p: MegaHCAPoolContext,
        ws: Any,
        dm: Any,
        prep: tuple,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        block, attn, bs, ql, tc, _, p64, (rcos, rsin) = ctx
        win, dt = prep
        g, w, sl = self._geometry, self.weights, p.slots
        if tc < 16:
            fm, (pf, rf) = 16, self.runtime.hca_padded_front_inputs(
                p64, sl.state_rows, tc, metadata=meta
            )
        else:
            fm, pf, rf = tc, p64, sl.state_rows
        dm.front_mixed_gemm_hca(
            ws.collapsed,
            ws.hidden_fp8,
            ws.hidden_sf,
            w.front_bf16,
            w.front_fp8,
            w.front_sf,
            ws.front_out,
            ws.mix,
            w.hc_base,
            w.hc_scale,
            ws.post,
            ws.comb.view(fm, _mw.HC * _mw.HC),
            pf,
            rf,
            w.compressor_ape,
            p.state_kv,
            p.state_gate,
            fm,
            hc_eps=block.attn_hc.hc_eps,
            pdl=True,
        )
        q_raw = dm.wq_b_proj_gemm_merged_hca(
            ws.front_out,
            w.wq_b_fp8,
            w.wq_b_sf,
            w.q_norm,
            w.window_norm,
            w.compressor_norm,
            p64,
            rcos,
            rsin,
            p.state_kv,
            p.state_gate,
            sl.state_rows,
            p.swa_cache,
            sl.window_destinations,
            p.compressed_cache,
            sl.compressed_destinations,
            ws.q_raw,
            q_norm_eps=attn.eps,
            window_page_tokens=p.swa_entries,
            compressed_page_tokens=p.compressed_entries,
            state_ring_entries=p.state_ring_entries,
        )
        q_ready = dm.q_rmsnorm_rope_cuda_(
            q_raw.view(bs, ql, g.main_heads, _mw.HEAD_DIM),
            attn.freqs_cis,
            p64,
            eps=attn.eps,
        )
        return q_ready, dt[:bs, :ql, win:]


__all__ = (
    "MegaCSAAdapter MegaCSAPoolContext MegaHCAAdapter "
    "MegaHCAPoolContext _MegaAdapterBase"
).split()
