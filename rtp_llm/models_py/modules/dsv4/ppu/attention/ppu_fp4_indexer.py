"""PPU FP4 Indexer, retaining RTP's instance and pool lifecycle."""

import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.ppu.attention import ppu_fp4_indexer_cache as _cache
from rtp_llm.models_py.kernels.ppu.attention import ppu_inverse_rope as _inv_rope
from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import gather_k
from rtp_llm.models_py.kernels.ppu.jit import ppu_fp4_indexer as _jit
from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import quantize_q, topk_bf16
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range as _rec
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import INDEXER_KV, INDEXER_STATE
from rtp_llm.models_py.modules.dsv4.ppu.attention import ppu_decode_attention as _da
from rtp_llm.models_py.modules.dsv4.ppu.attention import ppu_decode_indexer as _di
from rtp_llm.models_py.modules.dsv4.ppu.attention import ppu_wo_a as _wa
from rtp_llm.models_py.modules.dsv4.ppu.attention.decode_query import (
    slice_compressor_query as _scq,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8 import attention as _fp8_a
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8 import compressor as _fp8_c
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8 import indexer as _fp8_i
from rtp_llm.models_py.modules.factory.linear.ppu_impl import fp8_linear as _fl
from rtp_llm.utils.model_weight import W


def _freqs_2d(freqs_cis):
    return torch.view_as_real(freqs_cis).flatten(-2)


def _check_no_cp(obj):
    if obj._cp_ctx is not None and obj._cp_ctx.cp_size > 1:
        raise ValueError("FP4 Indexer CP is not qualified")


class PpuFP4Compressor(_fp8_c.CompressorFP8):
    _fuse_decode_queries = False
    _fuse_decode_store = False

    def __init__(self, *args, compressor_weights, **kwargs):
        super().__init__(*args, compressor_weights=compressor_weights, **kwargs)
        if (self.head_dim, self.rope_head_dim, self.compress_ratio) != (128, 64, 4):
            raise ValueError("FP4 Indexer compressor requires head128/rope64/C4")
        self._pool_entry_bytes = 68
        nw = compressor_weights["norm"].float().contiguous()
        self.norm.weight = torch.nn.Parameter(nw, requires_grad=False)
        ape = torch.cat(self.ape.chunk(2, dim=-1), dim=0).contiguous()
        self.ape = torch.nn.Parameter(ape, requires_grad=False)

    def _scfg(self):
        return self._state_block_table, self._state_eb, self._state_tokens_per_block

    def _sargs(self):
        return self.norm.weight, self.norm_eps, _freqs_2d(self.freqs_cis)

    def try_forward_decode_queries(self, x, meta):
        """Use one warp per request for chronological MTP C4 state updates."""
        st, kv = self._state_pool_3d, self._kv_pool_view
        if not self._fuse_decode_queries or st is None or kv is None:
            return False
        bt, eb, tpb = self._scfg()
        nw, eps, f = self._sargs()
        return _jit.project_compress4_decode_queries_store(
            st,
            x,
            self._wkv_wgate_fused,
            self.ape,
            nw,
            eps,
            f,
            meta,
            bt,
            eb,
            tpb,
            kv,
            self._kv_eb,
        )

    def _store_kv(self, cmp, plan, slots, *, is_decode=False):
        kw = {"is_decode": True} if is_decode else {}
        nw, eps, f = self._sargs()
        _jit.norm_rope_store(
            cmp, plan, nw, eps, f, slots, self._kv_pool_view, self._kv_eb, **kw
        )

    def _launch(self, kv_flat, score_flat, meta, seq_start=None):
        st, kv = self._state_pool_3d, self._kv_pool_view
        if st is None or kv is None:
            return
        _check_no_cp(self)
        n = kv_flat.shape[0]
        if not n:
            return
        ok = kv_flat.stride() == (512, 1) and score_flat.stride() == (512, 1)
        if not ok or score_flat.data_ptr() != kv_flat.data_ptr() + 256 * 4:
            raise ValueError("FP4 compressor requires the fused KV/score projection")
        c, w, slots = _cache.build_plans(meta, *self._scfg(), seq_start)
        with _rec("dsv4.ppu.fp4.indexer.compress"):
            cmp = _jit.compress4(
                st, kv_flat.as_strided((n, 512), (512, 1)), self.ape, c, w
            )
        with _rec("dsv4.ppu.fp4.indexer.norm_rope_store"):
            self._store_kv(cmp, c, slots)

    def forward_decode_vectorized(self, x, start_pos, meta=None, position_ids=None):
        st, kv = self._state_pool_3d, self._kv_pool_view
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("FP4 Decode compressor requires one token per request")
        if meta is None or meta.positions.numel() != x.shape[0]:
            raise ValueError("FP4 Decode compressor requires step-level metadata")
        if st is None or kv is None:
            raise RuntimeError("FP4 Decode compressor pools were not bound")
        if not x.shape[0]:
            return
        fused = _fp8_c._linear_bf16_bf16_fp32(
            x, self._wkv_wgate_fused, linear_op=self._bf16_fp32_linear
        )
        fused = fused.reshape(x.shape[0], 512)
        plan, slots = _cache.build_decode_plan(meta, *self._scfg())
        if self._fuse_decode_store and _jit.compress4_decode_store(
            st, fused, self.ape, plan, *self._sargs(), slots, kv, self._kv_eb
        ):
            return
        self._store_kv(
            _jit.compress4_decode(st, fused, self.ape, plan),
            plan,
            slots,
            is_decode=True,
        )


class PpuFP4Indexer(_fp8_i.IndexerFP8):
    CACHE_ENTRY_BYTES = 68
    _request_local_scoring = True
    _batch_mtp_queries = False
    _fuse_query_slices = False
    _fuse_topk_order = False

    def __init__(self, *args, layer_weights, **kwargs):
        super().__init__(
            *args,
            layer_weights=layer_weights,
            compressor_factory=PpuFP4Compressor,
            **kwargs,
        )
        import deep_gemm

        try:
            score_fn = deep_gemm.fp8_fp4_mqa_logits
        except AttributeError as err:
            raise RuntimeError("PPU DeepGEMM FP4 MQA is required") from err
        if not callable(score_fn):
            raise RuntimeError("PPU DeepGEMM FP4 MQA is required")
        self._score = score_fn
        w = layer_weights[W.v4_indexer_weights_proj_w].to(torch.bfloat16).contiguous()
        self.weights_proj, self.weight_scale = (
            w,
            self.softmax_scale * self.n_heads**-0.5,
        )

    def _quant_qw(self, x, qr, positions, n):
        q = (
            self._compute_indexer_q(qr, None, apply_rope=False)
            .reshape(n, self.n_heads, 128)
            .contiguous()
        )
        w = F.linear(x.reshape(n, -1), self.weights_proj)
        return quantize_q(q, w, self.weight_scale, _freqs_2d(self.freqs_cis), positions)

    def _slice_query(self, x, queries, start_pos, meta, index):
        b, width = x.shape[:2]
        if b > 1 and self._fuse_query_slices:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_query_slice import (
                prepare_indexer_query,
            )

            prep = prepare_indexer_query(x, queries, start_pos, meta, index)
            if prep is not None:
                return prep
        step = _scq(meta, b, width, index)
        sq = None if queries is None else queries[:, index : index + 1].contiguous()
        return x[:, index : index + 1].contiguous(), sq, start_pos + index, step

    def _score_topk(self, q, qs, weights, table, meta, out_buf, n):
        lens = meta.compressed_lens_per_token
        if lens is None:
            lens = (meta.positions + 1) // self.compress_ratio
        lens = lens.reshape(n, 1).to(torch.int32).contiguous()
        cap, nh, pv = table.shape[1] * self._kv_eb, self.n_heads, self._kv_pool_view
        sw = max(32, min(cap, self._kv_cache_t or cap))
        logits = _jit.paged_score(
            q.reshape(n, 1, nh, 64), qs.reshape(n, 1, nh), weights, pv, table, lens, sw
        )
        out, canon = out_buf.reshape(n, self.index_topk), self._fuse_topk_order
        _jit.topk_decode(
            logits.reshape(n, sw), lens.reshape(n), out, canonical_in_kernel=canon
        )

    def _check_decode_pools(self):
        _check_no_cp(self)
        if self._kv_pool_view is None or self._kv_block_table is None:
            raise RuntimeError("FP4 Indexer Decode pools were not bound")

    def _with_pools(self, fn):
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            return fn()
        finally:
            self._clear_nested_pool()

    def _decode_with_pools(self, out_buf, meta, tbl, n, prep_fn):
        def _run():
            q, qs, w = prep_fn()
            self._score_topk(q, qs, w, tbl, meta, out_buf, n)
            return out_buf

        return self._with_pools(_run)

    def forward(
        self,
        x,
        qr,
        attention_inputs,
        *,
        workspace,
        cp_gather_stream=None,
        post_gather_stream=None,
    ):
        m, empty = attention_inputs, lambda: torch.empty(
            (*x.shape[:-1], 0), device=x.device, dtype=torch.int32
        )
        _check_no_cp(self)
        if None in (self._kv_pool_view, self._kv_block_table) or self._kv_eb <= 0:
            return empty()

        def _run():
            with _rec("dsv4.ppu.fp4.indexer.q_projection"):
                q = self._compute_indexer_q(qr, m.freqs_cis_slice, apply_rope=False)
                q = q.reshape(m.M, self.n_heads, 128).contiguous()
            self.compressor(x, m.sp_int, meta=m.compressor_meta, workspace=workspace)
            if m.T == 0:
                return empty()
            with _rec("dsv4.ppu.fp4.indexer.weights_quant_q"):
                w = F.linear(x.reshape(m.M, -1), self.weights_proj)
                pos, f2d = m.compressor_meta.positions, _freqs_2d(self.freqs_cis)
                q, qs, w = quantize_q(q, w, self.weight_scale, f2d, pos)
            with _rec("dsv4.ppu.fp4.indexer.gather_k"):
                pv, eb = self._kv_pool_view, self._kv_eb
                k, ks = gather_k(pv, m.block_table_i32, m.cu_kv_seqlens, m.T, eb)
            out = torch.empty(
                (m.M, self.index_topk), device=x.device, dtype=torch.int32
            )
            chunk = self._prefill_score_chunk_rows or m.M
            skw = {"clean_logits": False, "logits_dtype": torch.bfloat16}
            for qb, qe, kb, ke in m.request_score_slices or ((0, m.M, 0, m.T),):
                rk, rks = k[kb:ke], ks[kb:ke]
                for s in range(qb, qe, chunk):
                    e = min(qe, s + chunk)
                    lks, lke = m.ks[s:e] - kb, m.ke[s:e] - kb
                    with _rec("dsv4.ppu.fp4.indexer.score"):
                        logits = self._score(
                            (q[s:e], qs[s:e]), (rk, rks), w[s:e], lks, lke, **skw
                        )
                    with _rec("dsv4.ppu.fp4.indexer.topk"):
                        topk_bf16(logits, lks, lke, out[s:e])
                    del logits
            return out.view(*x.shape[:-1], self.index_topk)

        return self._with_pools(_run)

    def forward_decode_vectorized(
        self,
        x,
        qr,
        start_pos,
        out_topk_buffer,
        position_ids=None,
        compressor_meta=None,
        *,
        q_producer_stream=None,
        decode_streams=None,
    ):
        if x.ndim != 3 or x.shape[1] not in (1, 2, 3, 4):
            raise ValueError(
                "FP4 Indexer requires Decode or MTP1/MTP2/MTP3 verify queries"
            )
        ob, pids, meta = out_topk_buffer, position_ids, compressor_meta
        qps, ds = q_producer_stream, decode_streams
        if x.shape[1] == 1:
            kw = {"q_producer_stream": qps, "decode_streams": ds}
            return self._forward_decode_step(x, qr, start_pos, ob, pids, meta, **kw)
        if qps is not None or ds is not None:
            raise ValueError(
                "Multi-token Indexer requires the sequential attention path"
            )
        if meta is None:
            raise ValueError("FP4 Indexer verify requires compressor metadata")
        b, qlen = x.shape[:2]
        if not b:
            return ob
        if self._batch_mtp_queries:
            return self._forward_decode_queries_batched(x, qr, start_pos, ob, meta)
        queries, out = qr.reshape(b, qlen, -1), ob.reshape(b, qlen, self.index_topk)
        step_out = torch.empty((b, 1, self.index_topk), device=x.device, dtype=ob.dtype)
        for idx in range(qlen):
            sx, sq, sp, step = self._slice_query(x, queries, start_pos, meta, idx)
            self._forward_decode_step(
                sx, sq, sp, step_out, step.positions.reshape(b, 1), step
            )
            out[:, idx : idx + 1].copy_(step_out)
        return ob

    def _forward_decode_queries_batched(self, x, qr, start_pos, out_topk_buffer, meta):
        """Batch stateless work; retain chronological C4 state transitions."""
        b, width = x.shape[:2]
        n, x, qr = b * width, x.contiguous(), qr.contiguous()
        self._check_decode_pools()
        if meta.positions.numel() != n or not out_topk_buffer.is_contiguous():
            raise ValueError(
                "Batched Indexer requires request-major metadata and contiguous output"
            )

        def _prep():
            q, qs, w = self._quant_qw(x, qr, meta.positions, n)
            if not self.compressor.try_forward_decode_queries(x, meta):
                for idx in range(width):
                    sx, _, sp, st = self._slice_query(x, None, start_pos, meta, idx)
                    self.compressor.forward_decode_vectorized(
                        sx, sp, meta=st, position_ids=st.positions.reshape(b, 1)
                    )
            return q, qs, w

        tbl = self._kv_block_table[:b].to(torch.int32)
        tbl = tbl.repeat_interleave(width, dim=0).contiguous()
        return self._decode_with_pools(out_topk_buffer, meta, tbl, n, _prep)

    def _forward_decode_step(
        self,
        x,
        qr,
        start_pos,
        out_topk_buffer,
        position_ids=None,
        compressor_meta=None,
        *,
        q_producer_stream=None,
        decode_streams=None,
    ):
        qps, ds, meta = q_producer_stream, decode_streams, compressor_meta
        if (qps is None) != (ds is None):
            raise ValueError("Indexer overlap requires producer and auxiliary streams")
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("FP4 Indexer Decode requires one token per request")
        if meta is None:
            raise ValueError(
                "FP4 Indexer Decode requires step-level compressor metadata"
            )
        self._check_decode_pools()
        bsz = x.shape[0]
        if meta.positions.numel() != bsz:
            raise ValueError("FP4 Indexer Decode metadata row counts differ")
        if not bsz:
            return out_topk_buffer
        tbl = self._kv_block_table[:bsz].to(torch.int32).contiguous()

        def _prep():
            if ds is not None:
                a = (self, x, qr, start_pos, position_ids, meta, qps, ds)
                return _di.prepare_decode_indexer_overlap(*a)
            self.compressor.forward_decode_vectorized(
                x, start_pos, meta=meta, position_ids=position_ids
            )
            return self._quant_qw(x, qr, meta.positions, bsz)

        return self._decode_with_pools(out_topk_buffer, meta, tbl, bsz, _prep)


class PpuFP4Attention(_fp8_a.AttentionFP8):
    _fuse_qkv_quant = False

    def _wo_a_from_bf16(self, o, freqs_cis, B, S):
        if self.wo_a is None:
            raise RuntimeError("PPU grouped output projection was not bound")
        out, wo = o.view(B, S, self.n_heads, self.head_dim), self.wo_a
        ok_wo = type(wo) is _wa.PpuWoAFp8Linear and wo.fuse_inverse_rope_quant
        if ok_wo and wo.sglang_layout and wo.quantization == "v2_row":
            from rtp_llm.models_py.kernels.ppu.attention import (
                ppu_decode_fused_quant as _fq,
            )

            rd, ng = self.rope_head_dim, self.n_groups
            if _fq.supports_inverse_rope_fp8_permute(out, freqs_cis, rd, ng):
                p, s = _fq.inverse_rope_fp8_permute(
                    out, freqs_cis, rd, ng, column_major_scales=True
                )
                return wo.forward_permuted(p, s).view(B, S, ng, wo.rank)
        _inv_rope.inverse_rope_inplace(out, freqs_cis, self.rope_head_dim)
        return wo(out.reshape(B, S, self.n_groups, -1))

    def __init__(
        self,
        *args,
        decode_stream_pool=None,
        decode_qkv_mode="separate",
        decode_indexer_mode="sequential",
        decode_mtp_overlap=False,
        decode_mtp_batch_indexer=False,
        **kwargs,
    ):
        q_ok = decode_qkv_mode in ("separate", "merged")
        i_ok = decode_indexer_mode in ("sequential", "overlap")
        if not q_ok or not i_ok:
            raise ValueError("Invalid PPU Decode QKV or Indexer mode")
        pool = decode_stream_pool
        if pool is None and (
            decode_qkv_mode == "merged" or decode_indexer_mode == "overlap"
        ):
            raise ValueError(
                "Merged QKV or overlap Indexer requires model-owned streams"
            )
        self._decode_mtp_overlap = decode_mtp_overlap
        super().__init__(*args, indexer_factory=PpuFP4Indexer, **kwargs)
        if self.indexer is not None:
            self.indexer._batch_mtp_queries = bool(decode_mtp_batch_indexer)
        self._decode_streams = self._decode_indexer_streams = None
        self._decode_qkv_projection = None
        if decode_qkv_mode == "merged":
            if (self.q_lora_rank, self.head_dim, self.rope_head_dim) != (1024, 512, 64):
                raise ValueError(
                    "Merged PPU Decode QKV requires Flash 1024/512/64 geometry"
                )
            self._decode_qkv_projection = _fl.concatenate_ppu_fp8_linears(
                (self.wq_a, self.wkv)
            )
        if pool is not None:
            dev = self.wq_a.weight.device
            roles = ("kv", "compressor", "indexer")
            self._decode_streams = {r: pool.get(f"attention_{r}", dev) for r in roles}
            if decode_indexer_mode == "overlap" and self.indexer is not None:
                ds = {
                    r: pool.get(f"attention_indexer_{r}", dev) for r in ("q", "weights")
                }
                self._decode_indexer_streams = ds

    def _decode_update_indexer(
        self,
        x,
        qr,
        bsz,
        q_len,
        start_pos,
        position_ids,
        attn_metadata,
        *,
        q_producer_stream=None,
    ):
        qps, ds, md = q_producer_stream, self._decode_indexer_streams, attn_metadata
        if qps is None:
            return super()._decode_update_indexer(
                x, qr, bsz, q_len, start_pos, position_ids, md
            )
        if self.indexer is None or ds is None:
            raise ValueError("Indexer overlap was not prepared for this layer")
        st, kv = INDEXER_STATE, INDEXER_KV
        m = self._decode_compressor_meta_from_metadata(
            md, state_attn_type=st, kv_attn_type=kv, bsz=bsz, q_len=q_len
        )
        kw = {"position_ids": position_ids, "compressor_meta": m}
        kw["q_producer_stream"], kw["decode_streams"] = qps, ds
        return self.indexer.forward_decode_vectorized(
            x, qr, start_pos, md.topk_buffer_compressed[:bsz], **kw
        )

    def _forward_decode_body(self, x, attn_metadata):
        if self._decode_streams is None or (
            x.shape[1] != 1 and not self._decode_mtp_overlap
        ):
            return super()._forward_decode_body(x, attn_metadata)
        return _da.decode_attention_overlap(
            self, x, attn_metadata, self._decode_streams
        )

    def forward_decode_with_hc_pre(self, x, metadata, hc, norm, *, kv_cache=None):
        proj = self._decode_qkv_projection
        mtp_ok = x.ndim == 4 and (x.shape[1] == 1 or self._decode_mtp_overlap)
        proj_ok = type(proj) is _fl.PpuFp8Linear and proj.quantization == "v2_column"
        hc_ok = hc.can_fuse_pre_quant(x, norm)
        if (
            not self._fuse_qkv_quant
            or not mtp_ok
            or self._decode_streams is None
            or not proj_ok
            or not hc_ok
        ):
            return None
        from rtp_llm.models_py.modules.dsv4.fp8.attention import bind_attn_cache

        y, post, comb, quantized = hc.pre_norm_quantized(x, norm)
        with bind_attn_cache(self, kv_cache, metadata.pool_block_tables):
            self._set_compressor_pool_context()
            try:
                out = _da.decode_attention_overlap(
                    self, y, metadata, self._decode_streams, input_quantized=quantized
                )
            finally:
                self._clear_compressor_pool_context()
        return out, post, comb
