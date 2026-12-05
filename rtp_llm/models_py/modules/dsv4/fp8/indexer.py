"""DeepSeek-V4 lightning Indexer — FP8 KV pool path (DeepGEMM + group-128 Triton)."""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4 import _rope_only_triton as _rot
from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_cp_assembler as _asm
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_cp_gather_triton as _cpg
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_prefill_meta as _pm
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_q_quant_triton as _qq
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as _sc
from rtp_llm.models_py.modules.dsv4.fp8 import _kv_cache_utils as _kv_utils
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as _comp
from rtp_llm.models_py.modules.dsv4.fp8._indexer_prefill_meta import (  # noqa: F401
    _alloc,
    _as_bf16_contig,
    _flat_1d,
    _fp8_prefill_score_chunk_rows,
    _get_topk_workspace,
    _IndexerFP8PrefillMeta,
    _run_prefill_topk,
    _run_topk_v3,
    _ws_buf,
    is_cuda_stream_capturing,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import INDEXER_HEAD_DIM
from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import PoolBackedModule
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.ops.compute_ops import rtp_llm_ops

try_gather_indexer_k_to_padded = _cpg.try_gather_indexer_k_to_padded
indexer_q_rope_fp8_quant_fold = _qq.indexer_q_rope_fp8_quant_fold
has_fp8_mqa_logits = _sc.has_fp8_mqa_logits
has_fp8_paged_mqa_logits = _sc.has_fp8_paged_mqa_logits

_DEEPGEMM_MOD = "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear"
_T, _OptT = torch.Tensor, Optional[torch.Tensor]


def _build_score_chunks(*args, **kwargs):
    if "chunk_rows" not in kwargs:
        kwargs["chunk_rows"] = _fp8_prefill_score_chunk_rows()
    return _pm._build_score_chunks(*args, **kwargs)


class IndexerFP8(PoolBackedModule):
    """FP8 lightning indexer. DeepGEMM-only score; nested CompressorFP8 writes 132B pool."""

    index_topk: int = 2048
    n_heads: int = 0
    head_dim: int = 0
    _kv_cache_t: int = 0
    _kv_cache_d: int = INDEXER_HEAD_DIM
    freqs_cis: _OptT = None
    compressor: Any = _kv_utils.OptionalModuleDefault("compressor")
    wq_b: Any = _kv_utils.OptionalModuleDefault("wq_b")
    _cp_ctx: Optional[_cp.CPContext] = None
    _prefill_ws: Optional[PrefillWorkspace] = None
    _kv_pool_view = _kv_block_table = _state_pool_3d = _state_block_table = None
    _kv_eb = _kv_tokens_per_block = _kv_owner_tokens_per_block = 0
    _state_eb = _state_tokens_per_block = 0

    def __init__(
        self,
        dim,
        q_lora_rank,
        index_n_heads,
        index_head_dim,
        rope_head_dim,
        index_topk,
        compress_ratio,
        max_batch_size,
        max_seq_len,
        norm_eps=1e-6,
        layer_weights=None,
    ):
        super().__init__()
        self.compressor, lw = None, layer_weights
        assert index_head_dim == INDEXER_HEAD_DIM and lw is not None
        assert _sc.has_fp8_paged_mqa_logits()
        self.dim, self.n_heads, self.head_dim = dim, index_n_heads, index_head_dim
        self.rope_head_dim, self.index_topk = rope_head_dim, index_topk
        self.q_lora_rank, self.compress_ratio = q_lora_rank, compress_ratio
        self.softmax_scale, self.max_batch_size = self.head_dim**-0.5, max_batch_size
        self._kv_cache_t = max_seq_len // compress_ratio

        from rtp_llm.models_py.modules.dsv4.fp8.attention import _v4_fp8_linear
        from rtp_llm.utils.model_weight import W

        self.wq_b = _v4_fp8_linear(lw[W.v4_indexer_wq_b_w], lw[W.v4_indexer_wq_b_s])
        wp_scale = self.softmax_scale * self.n_heads**-0.5
        self.weights_proj = (lw[W.v4_indexer_weights_proj_w] * wp_scale).contiguous()
        k_map = (
            ("ape", W.v4_indexer_compressor_ape),
            ("wkv", W.v4_indexer_compressor_wkv),
            ("wgate", W.v4_indexer_compressor_wgate),
            ("norm", W.v4_indexer_compressor_norm),
        )
        cw = {k: lw[wk] for k, wk in k_map}
        pos = (dim, index_head_dim, rope_head_dim, compress_ratio, max_batch_size)
        ckw = {
            "compressor_weights": cw,
            "cp_role": _cp._CP_ROLE_INDEXER,
            "norm_eps": norm_eps,
            "rotate": True,
        }
        self.compressor = _comp.CompressorFP8(*pos, **ckw)

    def _get_compressor(self):
        return self.compressor

    def _has_kv_pool(self) -> bool:
        ok = self._kv_block_table is not None and self._kv_pool_view is not None
        return ok and self._kv_eb > 0

    def _propagate_pool_to_nested(self) -> None:
        p1 = (self._kv_pool_view, self._kv_block_table, self._kv_eb)
        p2 = (self._state_pool_3d, self._state_block_table, self._state_eb)
        kw = {
            "state_tokens_per_block": self._state_tokens_per_block,
            "kv_tokens_per_block": self._kv_tokens_per_block,
            "kv_owner_tokens_per_block": self._kv_owner_tokens_per_block,
        }
        self.compressor.set_pool_context(*p1, *p2, **kw)

    def _bind_nested(self) -> None:
        if self.compressor.freqs_cis is None:
            self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()

    def _clear_nested_pool(self) -> None:
        c = self._get_compressor()
        if c is not None:
            c.clear_pool_context()

    def clear_pool_context(self) -> None:
        super().clear_pool_context()
        self._clear_nested_pool()

    def set_cp_ctx(self, cp_ctx: Optional[_cp.CPContext]) -> None:
        if cp_ctx is not None and cp_ctx.cp_size > 1:
            g = cp_ctx.input_lengths_global
            assert g is not None and g.numel() >= 1
        self._cp_ctx = cp_ctx

    def _gather_prefill_k_cache(
        self, meta, kq_out, ks_out, *, cp_gather_stream=None, post_gather_stream=None
    ):
        cp_ctx, pv = self._cp_ctx, self._kv_pool_view
        if not (cp_ctx is not None and cp_ctx.kv_cache_sharded and cp_ctx.cp_size > 1):
            bt, cu = meta.block_table_i32, meta.cu_kv_seqlens
            rtp_llm_ops.cp_gather_indexer_k_quant_cache(pv, kq_out, ks_out, bt, cu)
            return None
        return _pm._gather_cp_prefill_k(
            pv,
            meta.block_table_i32,
            meta,
            kq_out,
            ks_out,
            cp_gather_stream,
            post_gather_stream,
            rtp_llm_ops,
            try_gather_indexer_k_to_padded,
            self._discard_prefill_k_cache_gather,
        )

    @staticmethod
    def _wait_prefill_k_cache_gather(pending) -> None:
        if pending is not None:
            _asm.wait_assemble_indexer_k_async(pending)

    @staticmethod
    def _discard_prefill_k_cache_gather(pending) -> None:
        if pending is not None:
            try:
                _asm.discard_assemble_indexer_k_async(pending)
            except Exception:
                logging.exception(
                    "[IndexerFP8] Failed to discard CP communication state"
                )

    def can_use_qr_quant(self) -> bool:
        w = self.wq_b
        if w is None:
            return False
        try:
            return w.forward_quantized is not None and bool(w.scale_ue8m0)
        except AttributeError:
            return False

    def _resolve_prefill_ws(self, ws=None):
        w = ws if type(ws) is PrefillWorkspace else self._prefill_ws
        return w if type(w) is PrefillWorkspace else None

    def _compute_indexer_q(
        self,
        qr,
        freqs_cis,
        batched_rope=False,
        apply_rope=True,
        qr_quant=None,
        workspace=None,
    ):
        del batched_rope
        ws = self._resolve_prefill_ws(workspace) if not apply_rope else None
        with record_function_range("dsv4.fp8.indexer.compute_q.wq_b"):
            use_q = qr_quant is not None and self.can_use_qr_quant()
            if use_q:
                x_in, args = qr_quant[0], (qr_quant[0], qr_quant[1])
            else:
                x_in = qr.reshape(-1, qr.shape[-1]) if qr.dim() > 2 else qr
                args = (x_in,)
            rows, c, out = (
                (int(x_in.shape[0]) if x_in.dim() == 2 else 0),
                type(self.wq_b),
                None,
            )
            ok_s = ws is not None and rows > 0
            if (
                ok_s
                and c.__name__ == "CudaFp8DeepGEMMLinear"
                and c.__module__ == _DEEPGEMM_MOD
            ):
                out = ws.scratch("idx_q_raw", (rows, int(self.wq_b.N)), torch.bfloat16)
            fn = self.wq_b.forward_quantized if use_q else self.wq_b
            q = fn(*args, out=out) if out is not None else fn(*args)
            if qr is not None and qr.dim() > 2:
                q = q.view(*qr.shape[:-1], self.n_heads * self.head_dim)
            q = q.unflatten(-1, (self.n_heads, self.head_dim))
        if not apply_rope:
            return q
        with record_function_range("dsv4.fp8.indexer.compute_q.rope"):
            rv = q[..., -self.rope_head_dim :]
            if not rv.is_cuda:
                raise RuntimeError("IndexerFP8._compute_indexer_q expects CUDA tensors")
            _rot.rope_only_inplace(rv, freqs_cis)
        return q

    def _score_paged_decode(
        self,
        q_fp8: _T,
        w_fold: _T,
        pool_2d: _T,
        block_table: _T,
        context_lens: _T,
        block_size: int,
        max_ctx_len: int,
    ) -> _T:
        return _sc.fp8_paged_indexer_score(
            q_fp8, w_fold, pool_2d, block_table, context_lens, block_size, max_ctx_len
        )

    def forward_decode_vectorized(
        self, x, qr, start_pos, out_topk_buffer, position_ids=None, compressor_meta=None
    ):
        bsz, q_len, ratio, K = (
            int(x.size(0)),
            int(x.size(1)),
            self.compress_ratio,
            self.index_topk,
        )
        assert position_ids is not None or q_len == 1, "decode q_len > 1 requires pos"
        self._propagate_pool_to_nested()
        try:
            ckw = {"meta": compressor_meta, "position_ids": position_ids}
            self.compressor.forward_decode_vectorized(x, start_pos, **ckw)
            if position_ids is None:
                freqs, comp_len = self.freqs_cis[start_pos.long()], (
                    (start_pos + 1) // ratio
                ).view(bsz, 1, 1)
            else:
                assert (
                    compressor_meta is not None
                    and compressor_meta.compressed_lens_per_token is not None
                )
                cl_t, pos_f = (
                    compressor_meta.compressed_lens_per_token,
                    compressor_meta.positions.reshape(-1),
                )
                freqs, comp_len = self.freqs_cis.index_select(
                    0, pos_f
                ).contiguous(), cl_t.view(bsz, q_len, 1)

            q, weights = self._compute_indexer_q(qr, freqs, apply_rope=False), F.linear(
                x, self.weights_proj
            )
            t_c = self._kv_block_table.shape[1] * self._kv_eb
            t_max = max(32, min(t_c, self._kv_cache_t if self._kv_cache_t > 0 else t_c))
            qc, wc, rhd = (
                _as_bf16_contig(q),
                _as_bf16_contig(weights),
                self.rope_head_dim,
            )
            q_fp8, w_fold = indexer_q_rope_fp8_quant_fold(qc, wc, freqs, rhd)
            pv, bt = (
                self._kv_pool_view,
                self._kv_block_table[:bsz].to(torch.int32).contiguous(),
            )
            pool_2d = pv.flatten(0, 1) if pv.dim() == 3 else pv
            logits = self._score_paged_decode(
                q_fp8,
                w_fold.view(bsz * q_len, self.n_heads),
                pool_2d,
                bt,
                comp_len.view(bsz, q_len),
                self._kv_eb,
                t_max,
            )
            k_eff, sc_2d = min(K, t_max), logits.view(bsz * q_len, t_max)
            lens_i32, out_2d = comp_len.view(bsz * q_len), out_topk_buffer.view(
                bsz * q_len, K
            )
            if k_eff <= 0 or not _run_topk_v3(sc_2d, lens_i32, out_2d, K, t_max):
                out_topk_buffer.fill_(-1)
                if k_eff > 0:
                    _pm._fallback_topk_dense(sc_2d, lens_i32, out_2d, K, k_eff, t_max)
            return out_topk_buffer
        finally:
            self._clear_nested_pool()

    def prepare(
        self,
        bsz: int,
        seqlen: int,
        sp_int: int,
        device: torch.device,
        kv_block_table: Optional[torch.Tensor] = None,
        kv_eb: int = 0,
        *,
        use_varlen: bool,
        batch_size: int = 1,
        cu_seqlens: _OptT = None,
        input_lengths: _OptT = None,
        prefix_lengths: _OptT = None,
        position_ids: _OptT = None,
        req_id_per_token: _OptT = None,
        max_seqlen_q: int = 0,
        has_prefix: bool,
        host_input_lengths: Optional[tuple[int, ...]] = None,
        host_prefix_lengths: Optional[tuple[int, ...]] = None,
    ) -> _IndexerFP8PrefillMeta:
        del max_seqlen_q
        kw = {
            "use_varlen": use_varlen,
            "batch_size": batch_size,
            "cu_seqlens": cu_seqlens,
            "input_lengths": input_lengths,
            "prefix_lengths": prefix_lengths,
            "position_ids": position_ids,
            "req_id_per_token": req_id_per_token,
            "has_prefix": has_prefix,
            "host_input_lengths": host_input_lengths,
            "host_prefix_lengths": host_prefix_lengths,
            "chunk_rows": _fp8_prefill_score_chunk_rows(),
        }
        return _pm.prepare_indexer_prefill_meta(
            self, bsz, seqlen, sp_int, device, kv_block_table, kv_eb, kw
        )

    def _score_and_topk_prefill(
        self, q_fp8, w_fold, k_quant_flat, k_scale_flat, meta, out_shape, workspace=None
    ):
        ws = workspace if type(workspace) is PrefillWorkspace else None
        a = (q_fp8, w_fold, k_quant_flat, k_scale_flat, meta, out_shape, ws)
        b = (
            self.n_heads,
            self.index_topk,
            self.compress_ratio,
            _fp8_prefill_score_chunk_rows(),
            _sc.fp8_mqa_indexer_score,
        )
        return _pm._score_and_topk_chunks(*a, *b)

    def _forward_prefill_common(self, x, qr, meta, ws_arg, st, qq, pend, use_p):
        cpg, pg = st
        T, out_shape, empty_sh = (
            meta.T,
            (*x.shape[:-1], self.index_topk),
            (*x.shape[:-1], 0),
        )
        if not self._has_kv_pool():
            if use_p:
                self.compressor.finish_prefill(pend)
            return torch.full(empty_sh, -1, dtype=torch.int32, device=x.device)

        self._bind_nested()
        ws, k_pending = self._resolve_prefill_ws(ws_arg), None

        def _ready_and_gather():
            with record_function_range("dsv4.fp8.indexer.prefill.gather_k_cache"):
                kq = _alloc(
                    ws,
                    "idx_k_quant",
                    (T, INDEXER_HEAD_DIM),
                    torch.float8_e4m3fn,
                    x.device,
                )
                ks_b = _alloc(ws, "idx_k_scale", (T, 4), torch.uint8, x.device)
                kw = {"cp_gather_stream": cpg, "post_gather_stream": pg}
                return kq, ks_b, self._gather_prefill_k_cache(meta, kq, ks_b, **kw)

        try:
            q_kw: dict[str, Any] = {"apply_rope": False, "qr_quant": qq}
            if ws is not None:
                q_kw["workspace"] = ws
            q = self._compute_indexer_q(qr, meta.freqs_cis_slice, **q_kw)

            with record_function_range("dsv4.fp8.indexer.prefill.nested_compressor"):
                if use_p:
                    self.compressor.finish_prefill(pend)
                else:
                    self.compressor(
                        x, meta.sp_int, meta=meta.compressor_meta, workspace=ws_arg
                    )

            c, ep = self._cp_ctx, cpg is not None and pg is not None
            early = (
                T > 0 and ep and c is not None and c.kv_cache_sharded and c.cp_size > 1
            )
            if early:
                kq, ksb, k_pending = _ready_and_gather()

            ok_w = ws is not None and x.is_contiguous()
            weights = _pm._project_weights_prefill(x, self.weights_proj, ws, ok_w)
            qc = _as_bf16_contig(q if q.dim() == 4 else q.unsqueeze(0))
            wc = _as_bf16_contig(
                weights if weights.dim() == 3 else weights.unsqueeze(0)
            )
            oq, ow = _ws_buf(ws, "idx_q_fp8", qc, torch.float8_e4m3fn), _ws_buf(
                ws, "idx_w_fold", wc, torch.float32
            )
            with record_function_range("dsv4.fp8.indexer.prefill.quant_q_rope"):
                fs, rhd = meta.freqs_cis_slice, self.rope_head_dim
                q_fp8, w_fold = indexer_q_rope_fp8_quant_fold(
                    qc, wc, fs, rhd, out_q_fp8=oq, out_w_fold=ow
                )
            del q

            if not early:
                if T == 0:
                    return torch.full(empty_sh, -1, dtype=torch.int32, device=x.device)
                kq, ksb, k_pending = _ready_and_gather()

            if k_pending is not None:
                self._wait_prefill_k_cache_gather(k_pending)
                k_pending = None
            sa = (
                q_fp8,
                w_fold,
                kq,
                ksb.view(torch.float32).squeeze(-1),
                meta,
                out_shape,
                ws,
            )
            return self._score_and_topk_prefill(*sa)
        finally:
            self._discard_prefill_k_cache_gather(k_pending)
            self._clear_nested_pool()

    def forward(
        self,
        x,
        qr,
        attention_inputs,
        *,
        workspace,
        cp_gather_stream=None,
        post_gather_stream=None,
        qr_quant=None,
    ):
        a = (
            x,
            qr,
            attention_inputs,
            workspace,
            (cp_gather_stream, post_gather_stream),
            qr_quant,
        )
        return self._forward_prefill_common(*a, None, False)

    def start_prefill_nested_compressor(
        self, x, sp_int, *, meta, cp_gather_stream=None, profile_label=None, workspace
    ):
        if not self._has_kv_pool():
            return None
        self._bind_nested()
        kw = {
            "meta": meta,
            "cp_gather_stream": cp_gather_stream,
            "workspace": workspace,
        }
        if profile_label is not None:
            kw["profile_label"] = profile_label
        return self.compressor.start_prefill(x, sp_int, **kw)

    def forward_with_pending_nested(
        self,
        x,
        qr,
        attention_inputs,
        nested_pending,
        cp_gather_stream=None,
        post_gather_stream=None,
        qr_quant=None,
        workspace=None,
    ):
        a = (
            x,
            qr,
            attention_inputs,
            workspace,
            (cp_gather_stream, post_gather_stream),
            qr_quant,
            nested_pending,
            True,
        )
        return self._forward_prefill_common(*a)
