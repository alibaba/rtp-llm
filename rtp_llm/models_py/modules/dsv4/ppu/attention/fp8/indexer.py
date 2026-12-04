"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import Any, Callable, Dict, NamedTuple, Optional

import torch

from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.cp import _CP_ROLE_INDEXER
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
)
from rtp_llm.models_py.modules.dsv4.fp8.indexer import IndexerFP8 as _BaseIndexerFP8
from rtp_llm.models_py.modules.dsv4.fp8.indexer import (
    _flat_1d,
    _run_prefill_topk,
    has_fp8_paged_mqa_logits,
    is_cuda_stream_capturing,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8._indexer_score import (
    fp8_mqa_indexer_score,
    fp8_paged_indexer_score,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor import CompressorFP8
from rtp_llm.models_py.modules.dsv4.ppu.chunk_env import dsv4_chunk_tokens_from_env
from rtp_llm.models_py.modules.dsv4.ppu.utils import _v4_fp8_linear
from rtp_llm.models_py.modules.dsv4.utils import _v4_fp8_linear as _base_v4_fp8_linear


def _fp8_prefill_score_chunk_rows(options: Any = None) -> int:
    return dsv4_chunk_tokens_from_env(
        "DSV4_FP8_INDEXER_SCORE_CHUNK_ROWS",
        min_value=0,
        options=options,
    )


class _IndexerFP8PrefillMeta(NamedTuple):
    """Per-call FP8 prefill metadata extending shared DSV4 fields with request slices."""

    bsz: int
    seqlen: int
    M: int
    sp_int: int
    end_pos: int
    is_fresh_prefill: bool
    T: int
    freqs_cis_slice: torch.Tensor
    positions_d: torch.Tensor
    ks: torch.Tensor
    ke: torch.Tensor
    block_table_i32: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    cu_kv_per_token: Optional[torch.Tensor] = None
    compressor_meta: Optional[Any] = None
    indexer_cp_plan: Optional[Any] = None
    indexer_cp_local_cu: Optional[torch.Tensor] = None
    score_chunks: Optional[tuple[Any, ...]] = None
    topk_lengths: Optional[torch.Tensor] = None
    request_score_slices: Optional[tuple[tuple[int, int, int, int], ...]] = None


class IndexerFP8(_BaseIndexerFP8):
    """PPU FP8 lightning indexer delegating common prefill/lifecycle ops to DSV4."""

    CACHE_ENTRY_BYTES: int = INDEXER_ENTRY_BYTES
    _request_local_scoring: bool = False
    _platform_provider: Any = None
    _prefill_score_chunk_rows: int = 0

    def __init__(
        self,
        dim: int,
        q_lora_rank: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        compress_ratio: int,
        max_batch_size: int,
        max_seq_len: int,
        norm_eps: float = 1e-6,
        layer_weights: Optional[Dict[str, torch.Tensor]] = None,
        platform_provider: Any = None,
        compressor_factory: Optional[Callable[..., Any]] = None,
    ):
        super(_BaseIndexerFP8, self).__init__()
        assert (
            index_head_dim == INDEXER_HEAD_DIM and layer_weights is not None
        ), f"IndexerFP8 requires head_dim={INDEXER_HEAD_DIM} and layer_weights"
        assert has_fp8_paged_mqa_logits()
        self._platform_provider = platform_provider
        self._prefill_score_chunk_rows = _fp8_prefill_score_chunk_rows(
            platform_provider.execution_options
            if platform_provider is not None
            else None
        )
        self.dim = dim
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.softmax_scale = self.head_dim**-0.5
        self.compress_ratio = compress_ratio
        self.max_batch_size = max_batch_size
        self._kv_cache_t = max_seq_len // compress_ratio
        self._kv_cache_d = index_head_dim

        from rtp_llm.utils.model_weight import W

        w, s = (
            layer_weights[W.v4_indexer_wq_b_w],
            layer_weights[W.v4_indexer_wq_b_s],
        )
        self.wq_b = (
            _v4_fp8_linear(w, s, platform_provider=platform_provider)
            if platform_provider is not None
            else _base_v4_fp8_linear(w, s)
        )
        wp_scale = self.softmax_scale * self.n_heads**-0.5
        self.weights_proj = (
            layer_weights[W.v4_indexer_weights_proj_w] * wp_scale
        ).contiguous()
        inner_cmp_weights = {
            "ape": layer_weights[W.v4_indexer_compressor_ape],
            "wkv": layer_weights[W.v4_indexer_compressor_wkv],
            "wgate": layer_weights[W.v4_indexer_compressor_wgate],
            "norm": layer_weights[W.v4_indexer_compressor_norm],
        }
        self.compressor = (compressor_factory or CompressorFP8)(
            dim=dim,
            head_dim=index_head_dim,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            max_batch_size=max_batch_size,
            cp_role=_CP_ROLE_INDEXER,
            norm_eps=norm_eps,
            rotate=True,
            compressor_weights=inner_cmp_weights,
            platform_provider=platform_provider,
        )

    def _score_paged_decode(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        query_chunk_size = (
            self._platform_provider.paged_indexer_query_chunk_size
            if self._platform_provider is not None
            else None
        )
        return fp8_paged_indexer_score(
            *args, **kwargs, query_chunk_size=query_chunk_size
        )

    def prepare(self, *args: Any, **kwargs: Any) -> _IndexerFP8PrefillMeta:
        base_meta = super().prepare(*args, **kwargs)
        device = args[3] if len(args) > 3 else kwargs["device"]
        use_varlen = kwargs["use_varlen"]
        batch_size = kwargs["batch_size"] if "batch_size" in kwargs else 1
        cu_seqlens = kwargs["cu_seqlens"] if "cu_seqlens" in kwargs else None
        capturing = device.type == "cuda" and is_cuda_stream_capturing()
        request_score_slices: Optional[tuple[tuple[int, int, int, int], ...]] = None
        if self._request_local_scoring and use_varlen and not capturing:
            assert cu_seqlens is not None
            q_bounds = tuple(
                int(v) for v in _flat_1d(cu_seqlens).detach().cpu().tolist()
            )
            k_bounds = tuple(
                int(v) for v in base_meta.cu_kv_seqlens.detach().cpu().tolist()
            )
            request_score_slices = tuple(
                (q_bounds[b], q_bounds[b + 1], k_bounds[b], k_bounds[b + 1])
                for b in range(batch_size)
                if q_bounds[b] < q_bounds[b + 1]
            )
        return _IndexerFP8PrefillMeta(
            **base_meta._asdict(),
            request_score_slices=request_score_slices,
        )

    def _score_and_topk_prefill(
        self,
        q_fp8: torch.Tensor,
        w_fold: torch.Tensor,
        k_quant_flat: torch.Tensor,
        k_scale_flat: torch.Tensor,
        meta: _IndexerFP8PrefillMeta,
        out_shape: tuple[int, ...],
        workspace: Any = None,
    ) -> torch.Tensor:
        del workspace
        M, K = meta.M, self.index_topk
        q_score = q_fp8.view(M, self.n_heads, INDEXER_HEAD_DIM)
        w_score = w_fold.view(M, self.n_heads)
        step = self._prefill_score_chunk_rows
        step = M if (step <= 0 or M <= step) else step
        out_buf = torch.empty((M, K), dtype=torch.int32, device=q_fp8.device)
        for rs in range(0, M, step):
            re = min(M, rs + step)
            with record_function_range("dsv4.fp8.indexer.prefill.score"):
                logits = fp8_mqa_indexer_score(
                    q_score[rs:re],
                    w_score[rs:re],
                    k_quant_flat,
                    k_scale_flat,
                    meta.ks[rs:re],
                    meta.ke[rs:re],
                    clean_logits=False,
                    platform_provider=self._platform_provider,
                )
            with record_function_range("dsv4.fp8.indexer.prefill.topk"):
                _run_prefill_topk(
                    logits,
                    meta.ks[rs:re],
                    meta.ke[rs:re],
                    out_buf[rs:re],
                    K,
                    self.compress_ratio,
                )
            del logits
        return out_buf.view(out_shape)
