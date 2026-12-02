"""PPU FP4 Indexer, retaining RTP's instance and pool lifecycle."""

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor import CompressorFP8, _linear_bf16_bf16_fp32
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.indexer import IndexerFP8
from rtp_llm.utils.model_weight import W

from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import compress4, compress4_decode, norm_rope_store, paged_score, quantize_q, topk_bf16, topk_decode
from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import build_decode_plan, build_plans, gather_k
from rtp_llm.models_py.modules.dsv4.ppu.attention.decode_query import slice_compressor_query
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.attention import AttentionFP8
from rtp_llm.models_py.kernels.ppu.attention.ppu_inverse_rope import inverse_rope_inplace


class PpuFP4Compressor(CompressorFP8):
    def try_forward_decode_queries(self, x, meta):
        """Use one warp per request for chronological MTP C4 state updates."""
        if not getattr(self, "_fuse_decode_queries", False):
            return False
        if self._state_pool_3d is None or self._kv_pool_view is None:
            return False
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
            project_compress4_decode_queries_store,
        )

        return project_compress4_decode_queries_store(
            self._state_pool_3d,
            x,
            self._wkv_wgate_fused,
            self.ape,
            self.norm.weight,
            self.norm_eps,
            torch.view_as_real(self.freqs_cis).flatten(-2),
            meta,
            self._state_block_table,
            self._state_eb,
            self._state_tokens_per_block,
            self._kv_pool_view,
            self._kv_eb,
        )

    def __init__(self, *args, compressor_weights, **kwargs):
        super().__init__(*args, compressor_weights=compressor_weights, **kwargs)
        if (self.head_dim, self.rope_head_dim, self.compress_ratio) != (128, 64, 4):
            raise ValueError("FP4 Indexer compressor requires head128/rope64/C4")
        self._pool_entry_bytes = 68
        self.norm.weight = torch.nn.Parameter(
            compressor_weights["norm"].float().contiguous(), requires_grad=False
        )
        # SG reorders overlap/current APE rows once after loading, privately.
        self.ape = torch.nn.Parameter(
            torch.cat(self.ape.chunk(2, dim=-1), dim=0).contiguous(),
            requires_grad=False,
        )

    def _launch(self, kv_flat, score_flat, meta, seq_start=None):
        if self._state_pool_3d is None or self._kv_pool_view is None:
            return
        if self._cp_ctx is not None and self._cp_ctx.cp_size > 1:
            raise ValueError("FP4 Indexer CP is not qualified")
        n = kv_flat.shape[0]
        if not n:
            return
        # Parent projection supplies two views of one contiguous FP32 [N,512].
        if (
            kv_flat.stride() != (512, 1)
            or score_flat.stride() != (512, 1)
            or score_flat.data_ptr() != kv_flat.data_ptr() + 256 * 4
        ):
            raise ValueError("FP4 compressor requires the fused KV/score projection")
        fused = kv_flat.as_strided((n, 512), (512, 1))
        c, w, slots = build_plans(
            meta,
            self._state_block_table,
            self._state_eb,
            self._state_tokens_per_block,
            seq_start,
        )
        with record_function_range("dsv4.ppu.fp4.indexer.compress"):
            compressed = compress4(self._state_pool_3d, fused, self.ape, c, w)
        freqs = torch.view_as_real(self.freqs_cis).flatten(-2)
        with record_function_range("dsv4.ppu.fp4.indexer.norm_rope_store"):
            norm_rope_store(
                compressed,
                c,
                self.norm.weight,
                self.norm_eps,
                freqs,
                slots,
                self._kv_pool_view,
                self._kv_eb,
            )

    def forward_decode_vectorized(self, x, start_pos, meta=None, position_ids=None):
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("FP4 Decode compressor requires one token per request")
        if meta is None or meta.positions.numel() != x.shape[0]:
            raise ValueError("FP4 Decode compressor requires step-level metadata")
        if self._state_pool_3d is None or self._kv_pool_view is None:
            raise RuntimeError("FP4 Decode compressor pools were not bound")
        if not x.shape[0]:
            return
        fused = _linear_bf16_bf16_fp32(
            x, self._wkv_wgate_fused, linear_op=self._bf16_fp32_linear
        ).reshape(x.shape[0], 512)
        plan, slots = build_decode_plan(
            meta, self._state_block_table, self._state_eb, self._state_tokens_per_block
        )
        if getattr(self, "_fuse_decode_store", False):
            from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import compress4_decode_store

            if compress4_decode_store(
                self._state_pool_3d,
                fused,
                self.ape,
                plan,
                self.norm.weight,
                self.norm_eps,
                torch.view_as_real(self.freqs_cis).flatten(-2),
                slots,
                self._kv_pool_view,
                self._kv_eb,
            ):
                return
        compressed = compress4_decode(self._state_pool_3d, fused, self.ape, plan)
        norm_rope_store(
            compressed,
            plan,
            self.norm.weight,
            self.norm_eps,
            torch.view_as_real(self.freqs_cis).flatten(-2),
            slots,
            self._kv_pool_view,
            self._kv_eb,
            is_decode=True,
        )


class PpuFP4Indexer(IndexerFP8):
    CACHE_ENTRY_BYTES = 68
    _request_local_scoring = True
    _batch_mtp_queries = False
    _invariant_rows = 0

    def __init__(self, *args, layer_weights, **kwargs):
        super().__init__(
            *args,
            layer_weights=layer_weights,
            compressor_factory=PpuFP4Compressor,
            **kwargs,
        )
        import deep_gemm

        if not callable(getattr(deep_gemm, "fp8_fp4_mqa_logits", None)):
            raise RuntimeError("PPU DeepGEMM FP4 MQA is required")
        self._score = deep_gemm.fp8_fp4_mqa_logits
        self._invariant_rows = getattr(self._platform_provider, "invariant_gemm_rows", 0)
        self.weights_proj = (
            layer_weights[W.v4_indexer_weights_proj_w].to(torch.bfloat16).contiguous()
        )
        self.weight_scale = self.softmax_scale * self.n_heads**-0.5

    def _project_weights(self, x):
        if self._invariant_rows:
            from rtp_llm.models_py.kernels.ppu.batch_invariant import linear

            return linear(
                x, self.weights_proj, rows_per_launch=self._invariant_rows,
                output_dtype=torch.bfloat16,
            )
        return F.linear(x, self.weights_proj)

    def _prefill_invariant_topk(self, query, key, weights, starts, ends, out):
        from rtp_llm.models_py.kernels.ppu.attention.batch_invariant_topk import (
            bounded_indices,
            compact_topk,
        )
        from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import (
            bf16_radix_topk,
            canonicalize_topk_indices,
        )
        from rtp_llm.models_py.kernels.ppu.batch_invariant import pad_token_rows

        rows, width = out.size(0), key[0].size(0)
        k = out.size(1)
        if width <= k:
            # Every visible key survives selection, in ascending logical order.
            bounded_indices[(rows,)](starts, ends, out, out.stride(0), width, k)
            return

        query = tuple(pad_token_rows(t, self._invariant_rows) for t in query)
        weights = pad_token_rows(weights, self._invariant_rows)
        keys_per_launch = 1024
        scores = None
        if width > keys_per_launch:
            scores = out.new_empty((rows, width), dtype=torch.bfloat16)
        # Keep both dimensions of DeepGEMM's per-head score reduction fixed.
        # The bounds below describe logical columns within each key tile.
        for offset in range(0, width, keys_per_launch):
            stop = min(offset + keys_per_launch, width)
            padded_key = tuple(pad_token_rows(t[offset:stop], keys_per_launch) for t in key)
            tile_starts = pad_token_rows((starts - offset).clamp(0, stop - offset), self._invariant_rows)
            tile_ends = pad_token_rows((ends - offset).clamp(0, stop - offset), self._invariant_rows)
            tile = self._score(
                query, padded_key, weights, tile_starts, tile_ends,
                clean_logits=False, logits_dtype=torch.bfloat16,
            )
            if width <= keys_per_launch:
                scores = tile[:rows, :width]
            else:
                scores[:, offset:stop].copy_(tile[:rows, : stop - offset])
        if width <= 2048:
            # Small rows fit in one program; wider rows use partitioned histograms.
            compact_topk[(rows,)](
                scores, starts, ends, out, scores.stride(0), out.stride(0), width,
                k, 1 << (width - 1).bit_length(),
            )
            return
        bf16_radix_topk(scores, starts, ends, out)
        canonicalize_topk_indices(out)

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
        meta = attention_inputs
        if self._cp_ctx is not None and self._cp_ctx.cp_size > 1:
            raise ValueError("FP4 Indexer CP is not qualified")
        if (
            self._kv_pool_view is None
            or self._kv_block_table is None
            or self._kv_eb <= 0
        ):
            return torch.empty((*x.shape[:-1], 0), device=x.device, dtype=torch.int32)
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            with record_function_range("dsv4.ppu.fp4.indexer.q_projection"):
                q = (
                    self._compute_indexer_q(qr, meta.freqs_cis_slice, apply_rope=False)
                    .reshape(meta.M, self.n_heads, 128)
                    .contiguous()
                )
            self.compressor(
                x, meta.sp_int, meta=meta.compressor_meta, workspace=workspace
            )
            if meta.T == 0:
                return torch.empty(
                    (*x.shape[:-1], 0), device=x.device, dtype=torch.int32
                )
            with record_function_range("dsv4.ppu.fp4.indexer.weights_quant_q"):
                weights = self._project_weights(x.reshape(meta.M, -1))
                q, qs, weights = quantize_q(
                    q,
                    weights,
                    self.weight_scale,
                    torch.view_as_real(self.freqs_cis).flatten(-2),
                    meta.compressor_meta.positions,
                )
            with record_function_range("dsv4.ppu.fp4.indexer.gather_k"):
                k, ks = gather_k(
                    self._kv_pool_view,
                    meta.block_table_i32,
                    meta.cu_kv_seqlens,
                    meta.T,
                    self._kv_eb,
                )
            out = torch.empty(
                (meta.M, self.index_topk), device=x.device, dtype=torch.int32
            )
            chunk = self._invariant_rows or self._prefill_score_chunk_rows or meta.M
            # Varlen K is gathered once in request-concatenated order, but score
            # each request against only its own K slice. Besides matching the
            # per-request index contract, this avoids a B-times-wider logits
            # tensor for B long contexts (SGLang uses the same request-bounded
            # sparse-indexer chunking strategy). Graph capture keeps the legacy
            # fixed-shape global path through request_score_slices=None.
            request_slices = meta.request_score_slices or ((0, meta.M, 0, meta.T),)
            for q_begin, q_end, k_begin, k_end in request_slices:
                request_k = k[k_begin:k_end]
                request_k_scale = ks[k_begin:k_end]
                for start in range(q_begin, q_end, chunk):
                    end = min(q_end, start + chunk)
                    local_ks = meta.ks[start:end] - k_begin
                    local_ke = meta.ke[start:end] - k_begin
                    if self._invariant_rows:
                        with record_function_range("dsv4.ppu.fp4.indexer.invariant_score_topk"):
                            self._prefill_invariant_topk(
                                (q[start:end], qs[start:end]), (request_k, request_k_scale),
                                weights[start:end], local_ks, local_ke, out[start:end],
                            )
                        continue
                    with record_function_range("dsv4.ppu.fp4.indexer.score"):
                        logits = self._score(
                            (q[start:end], qs[start:end]),
                            (request_k, request_k_scale),
                            weights[start:end],
                            local_ks,
                            local_ke,
                            clean_logits=False,
                            logits_dtype=torch.bfloat16,
                        )
                    with record_function_range("dsv4.ppu.fp4.indexer.topk"):
                        topk_bf16(logits, local_ks, local_ke, out[start:end])
                    del logits
            return out.view(*x.shape[:-1], self.index_topk)
        finally:
            self._clear_nested_pool()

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
        if x.shape[1] == 1:
            return self._forward_decode_step(
                x,
                qr,
                start_pos,
                out_topk_buffer,
                position_ids,
                compressor_meta,
                q_producer_stream=q_producer_stream,
                decode_streams=decode_streams,
            )
        if q_producer_stream is not None or decode_streams is not None:
            raise ValueError(
                "Multi-token Indexer requires the sequential attention path"
            )
        if compressor_meta is None:
            raise ValueError("FP4 Indexer verify requires compressor metadata")
        batch, query_length = x.shape[:2]
        if not batch:
            return out_topk_buffer
        if self._batch_mtp_queries:
            return self._forward_decode_queries_batched(
                x, qr, start_pos, out_topk_buffer, compressor_meta
            )
        queries = qr.reshape(batch, query_length, -1)
        output = out_topk_buffer.reshape(batch, query_length, self.index_topk)
        # Reuse contiguous scratch across query positions. Output slices have
        # a request stride of query_length * index_topk and cannot be passed
        # directly to kernels that require contiguous per-request rows.
        step_output = torch.empty(
            (batch, 1, self.index_topk),
            device=x.device,
            dtype=out_topk_buffer.dtype,
        )
        # Tokens from one request mutate the same state ring. Process query
        # positions in order, batching independent requests at each position.
        # This also preserves the pre-rollback state in the speculative ring.
        for index in range(query_length):
            prepared = None
            # For B=1 the original slices are already contiguous views.
            if batch > 1 and getattr(self, "_fuse_query_slices", False):
                from rtp_llm.models_py.kernels.ppu.attention.ppu_query_slice import prepare_indexer_query

                prepared = prepare_indexer_query(
                    x, queries, start_pos, compressor_meta, index
                )
            if prepared is None:
                meta = slice_compressor_query(
                    compressor_meta, batch, query_length, index
                )
                step_x = x[:, index : index + 1].contiguous()
                step_q = queries[:, index : index + 1].contiguous()
                step_start = start_pos + index
            else:
                step_x, step_q, step_start, meta = prepared
            self._forward_decode_step(
                step_x,
                step_q,
                step_start,
                step_output,
                meta.positions.reshape(batch, 1),
                meta,
            )
            output[:, index : index + 1].copy_(step_output)
        return out_topk_buffer

    def _forward_decode_queries_batched(self, x, qr, start_pos, out_topk_buffer, meta):
        """Batch stateless work; retain chronological C4 state transitions."""
        batch, width = x.shape[:2]
        tokens = batch * width
        x, qr = x.contiguous(), qr.contiguous()
        if self._cp_ctx is not None and self._cp_ctx.cp_size > 1:
            raise ValueError("FP4 Indexer CP is not qualified")
        if self._kv_pool_view is None or self._kv_block_table is None:
            raise RuntimeError("FP4 Indexer Decode pools were not bound")
        if meta.positions.numel() != tokens or not out_topk_buffer.is_contiguous():
            raise ValueError(
                "Batched Indexer requires request-major metadata and contiguous output"
            )
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            q = self._compute_indexer_q(qr, None, apply_rope=False)
            q = q.reshape(tokens, self.n_heads, 128).contiguous()
            weights = F.linear(x.reshape(tokens, -1), self.weights_proj)
            q, qs, weights = quantize_q(
                q,
                weights,
                self.weight_scale,
                torch.view_as_real(self.freqs_cis).flatten(-2),
                meta.positions,
            )
            fused_compressor = self.compressor.try_forward_decode_queries(x, meta)
            for index in range(0 if fused_compressor else width):
                prepared = None
                if batch > 1 and getattr(self, "_fuse_query_slices", False):
                    from rtp_llm.models_py.kernels.ppu.attention.ppu_query_slice import prepare_indexer_query

                    prepared = prepare_indexer_query(x, None, start_pos, meta, index)
                if prepared is None:
                    step = slice_compressor_query(meta, batch, width, index)
                    step_x = x[:, index : index + 1].contiguous()
                    step_start = start_pos + index
                else:
                    step_x, _, step_start, step = prepared
                self.compressor.forward_decode_vectorized(
                    step_x,
                    step_start,
                    meta=step,
                    position_ids=step.positions.reshape(batch, 1),
                )
            # C4 writes only newly completed compressed entries. Each query's
            # own length excludes later appended entries; state writes above
            # must remain ordered even though score/TopK can now be batched.
            lengths = meta.compressed_lens_per_token
            if lengths is None:
                lengths = (meta.positions + 1) // self.compress_ratio
            lengths = lengths.reshape(tokens, 1).to(torch.int32).contiguous()
            table = self._kv_block_table[:batch].to(torch.int32)
            table = table.repeat_interleave(width, dim=0).contiguous()
            capacity = table.shape[1] * self._kv_eb
            score_width = max(32, min(capacity, self._kv_cache_t or capacity))
            logits = paged_score(
                q.reshape(tokens, 1, self.n_heads, 64),
                qs.reshape(tokens, 1, self.n_heads),
                weights,
                self._kv_pool_view,
                table,
                lengths,
                score_width,
            )
            topk_decode(
                logits.reshape(tokens, score_width),
                lengths.reshape(tokens),
                out_topk_buffer.reshape(tokens, self.index_topk),
                canonical_in_kernel=getattr(self, "_fuse_topk_order", False),
            )
            return out_topk_buffer
        finally:
            self._clear_nested_pool()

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
        if (q_producer_stream is None) != (decode_streams is None):
            raise ValueError("Indexer overlap requires producer and auxiliary streams")
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("FP4 Indexer Decode requires one token per request")
        if compressor_meta is None:
            raise ValueError(
                "FP4 Indexer Decode requires step-level compressor metadata"
            )
        if self._cp_ctx is not None and self._cp_ctx.cp_size > 1:
            raise ValueError("FP4 Indexer CP is not qualified")
        if self._kv_pool_view is None or self._kv_block_table is None:
            raise RuntimeError("FP4 Indexer Decode pools were not bound")
        bsz = x.shape[0]
        if compressor_meta.positions.numel() != bsz:
            raise ValueError("FP4 Indexer Decode metadata row counts differ")
        if not bsz:
            return out_topk_buffer
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            if decode_streams is not None:
                from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_decode_indexer import prepare_decode_indexer_overlap

                q, qs, weights = prepare_decode_indexer_overlap(
                    self,
                    x,
                    qr,
                    start_pos,
                    position_ids,
                    compressor_meta,
                    q_producer_stream,
                    decode_streams,
                )
            else:
                self.compressor.forward_decode_vectorized(
                    x, start_pos, meta=compressor_meta, position_ids=position_ids
                )
                q = (
                    self._compute_indexer_q(qr, None, apply_rope=False)
                    .reshape(bsz, self.n_heads, 128)
                    .contiguous()
                )
                weights = self._project_weights(x.reshape(bsz, -1))
                q, qs, weights = quantize_q(
                    q,
                    weights,
                    self.weight_scale,
                    torch.view_as_real(self.freqs_cis).flatten(-2),
                    compressor_meta.positions,
                )
            lengths = compressor_meta.compressed_lens_per_token
            if lengths is None:
                lengths = (compressor_meta.positions + 1) // self.compress_ratio
            lengths = lengths.reshape(bsz, 1).to(torch.int32).contiguous()
            table = self._kv_block_table[:bsz].to(torch.int32).contiguous()
            if self._invariant_rows:
                self._decode_invariant_topk(q, qs, weights, table, lengths, out_topk_buffer)
                return out_topk_buffer
            capacity = table.shape[1] * self._kv_eb
            width = max(32, min(capacity, self._kv_cache_t or capacity))
            logits = paged_score(
                q.reshape(bsz, 1, self.n_heads, 64),
                qs.reshape(bsz, 1, self.n_heads),
                weights,
                self._kv_pool_view,
                table,
                lengths,
                width,
            )
            topk_decode(
                logits.reshape(bsz, width),
                lengths.reshape(bsz),
                out_topk_buffer.reshape(bsz, self.index_topk),
                canonical_in_kernel=getattr(self, "_fuse_topk_order", False),
            )
            return out_topk_buffer
        finally:
            self._clear_nested_pool()

    def _decode_invariant_topk(self, q, scales, weights, table, lengths, out):
        from rtp_llm.models_py.kernels.ppu.batch_invariant import pad_token_rows

        width = max(32, self._kv_cache_t)
        pages = (width + self._kv_eb - 1) // self._kv_eb
        table = table[:, :pages].contiguous()
        if table.size(1) < pages:
            table = F.pad(table, (0, pages - table.size(1)))

        rows = self._invariant_rows
        output = out.view(-1, self.index_topk)
        for start in range(0, q.size(0), rows):
            end = min(start + rows, q.size(0))
            data, scale, route, table_rows, limits = (
                pad_token_rows(t[start:end], rows)
                for t in (q, scales, weights, table, lengths)
            )
            logits = paged_score(
                data.view(rows, 1, self.n_heads, 64), scale.view(rows, 1, self.n_heads),
                route, self._kv_pool_view, table_rows, limits, width,
            )
            topk_decode(
                logits.reshape(rows, width)[: end - start], lengths[start:end].flatten(),
                output[start:end], exact_ties=True,
            )


class PpuFP4Attention(AttentionFP8):
    def _wo_a_from_bf16(self, o, freqs_cis, B, S):
        if self.wo_a is None:
            raise RuntimeError("PPU grouped output projection was not bound")
        output = o.view(B, S, self.n_heads, self.head_dim)
        if getattr(self.wo_a, "fuse_inverse_rope_quant", False):
            from rtp_llm.models_py.kernels.ppu.attention.ppu_decode_fused_quant import (
                inverse_rope_fp8_permute,
                supports_inverse_rope_fp8_permute,
            )
            from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_wo_a import PpuWoAFp8Linear

            if (
                type(self.wo_a) is PpuWoAFp8Linear
                and self.wo_a.sglang_layout
                and self.wo_a.quantization == "v2_row"
                and supports_inverse_rope_fp8_permute(
                    output, freqs_cis, self.rope_head_dim, self.n_groups
                )
            ):
                payload, scale = inverse_rope_fp8_permute(
                    output,
                    freqs_cis,
                    self.rope_head_dim,
                    self.n_groups,
                    column_major_scales=True,
                )
                projected = self.wo_a.forward_permuted(payload, scale)
                return projected.view(B, S, self.n_groups, self.wo_a.rank)
        inverse_rope_inplace(output, freqs_cis, self.rope_head_dim)
        return self.wo_a(output.reshape(B, S, self.n_groups, -1))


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
        if decode_qkv_mode not in ("separate", "merged"):
            raise ValueError("PPU Decode QKV must be separate or merged")
        self._decode_mtp_overlap = decode_mtp_overlap
        if decode_qkv_mode == "merged" and decode_stream_pool is None:
            raise ValueError("Merged PPU Decode QKV requires model-owned streams")
        if decode_indexer_mode not in ("sequential", "overlap"):
            raise ValueError("PPU Decode Indexer must be sequential or overlap")
        if decode_indexer_mode == "overlap" and decode_stream_pool is None:
            raise ValueError("PPU Indexer overlap requires model-owned streams")
        super().__init__(*args, indexer_factory=PpuFP4Indexer, **kwargs)
        if self.indexer is not None:
            self.indexer._batch_mtp_queries = bool(decode_mtp_batch_indexer)
        self._decode_streams = None
        self._decode_indexer_streams = None
        self._decode_qkv_projection = None
        if decode_qkv_mode == "merged":
            from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
                concatenate_ppu_fp8_linears,
            )

            if (self.q_lora_rank, self.head_dim, self.rope_head_dim) != (1024, 512, 64):
                raise ValueError(
                    "Merged PPU Decode QKV requires Flash 1024/512/64 geometry"
                )
            self._decode_qkv_projection = concatenate_ppu_fp8_linears(
                (self.wq_a, self.wkv)
            )
        if decode_stream_pool is not None:
            self._decode_streams = {
                role: decode_stream_pool.get(
                    "attention_" + role, self.wq_a.weight.device
                )
                for role in ("kv", "compressor", "indexer")
            }
            if decode_indexer_mode == "overlap" and self.indexer is not None:
                self._decode_indexer_streams = {
                    role: decode_stream_pool.get(
                        "attention_indexer_" + role, self.wq_a.weight.device
                    )
                    for role in ("q", "weights")
                }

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
        if q_producer_stream is None:
            return super()._decode_update_indexer(
                x, qr, bsz, q_len, start_pos, position_ids, attn_metadata
            )
        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
            INDEXER_KV,
            INDEXER_STATE,
        )

        if self.indexer is None or self._decode_indexer_streams is None:
            raise ValueError("Indexer overlap was not prepared for this layer")
        meta = self._decode_compressor_meta_from_metadata(
            attn_metadata,
            state_attn_type=INDEXER_STATE,
            kv_attn_type=INDEXER_KV,
            bsz=bsz,
            q_len=q_len,
        )
        return self.indexer.forward_decode_vectorized(
            x,
            qr,
            start_pos,
            attn_metadata.topk_buffer_compressed[:bsz],
            position_ids=position_ids,
            compressor_meta=meta,
            q_producer_stream=q_producer_stream,
            decode_streams=self._decode_indexer_streams,
        )

    def _forward_decode_body(self, x, attn_metadata):
        if self._batch_invariant and x.size(1) != 1:
            raise ValueError("Batch-invariant PPU Decode requires one query per request")
        if self._decode_streams is None or (x.shape[1] != 1 and not self._decode_mtp_overlap):
            return super()._forward_decode_body(x, attn_metadata)
        from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_decode_attention import decode_attention_overlap

        return decode_attention_overlap(self, x, attn_metadata, self._decode_streams)


    def forward_decode_with_hc_pre(self, x, metadata, hc, norm, *, kv_cache=None):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import PpuFp8Linear

        if (
            not getattr(self, "_fuse_qkv_quant", False)
            or x.ndim != 4
            or self._decode_streams is None
            or (x.shape[1] != 1 and not self._decode_mtp_overlap)
            or type(self._decode_qkv_projection) is not PpuFp8Linear
            or self._decode_qkv_projection.quantization != "v2_column"
            or not callable(getattr(hc, "can_fuse_pre_quant", None))
            or not hc.can_fuse_pre_quant(x, norm)
        ):
            return None
        from rtp_llm.models_py.modules.dsv4.fp8.attention import bind_attn_cache

        from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_decode_attention import decode_attention_overlap

        y, post, comb, quantized = hc.pre_norm_quantized(x, norm)
        with bind_attn_cache(self, kv_cache, metadata.pool_block_tables):
            self._set_compressor_pool_context()
            try:
                output = decode_attention_overlap(
                    self,
                    y,
                    metadata,
                    self._decode_streams,
                    input_quantized=quantized,
                )
            finally:
                self._clear_compressor_pool_context()
        return output, post, comb
