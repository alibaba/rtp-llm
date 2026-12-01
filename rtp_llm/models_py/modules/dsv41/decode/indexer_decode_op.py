"""DeepSeek-V4 decode-only Indexer op.

Mirrors the BF16 reference at ``rtp_llm/models_py/modules/dsv41/indexer.py``
(prefill+decode forward, lines 81-152) but specializes the decode path
(``q_len`` is 1 in pure decode) and exposes a faster FP8 fast path
following the V3.2 DSA pattern in ``base/cuda/indexer_op.py``
(``_get_topk_paged``).

Two implementations are gated by the env flag ``RTP_LLM_DSV4_INDEXER_DECODE_FAST_PATH``
(default ``1``):

  * **Reference path** — pure PyTorch einsum + ReLU + weighted sum + topk.
    Bit-equivalent to the BF16 reference in ``indexer.py`` for valid range.
  * **Fast path** — FP8-quantizes Q + K via ``sgl_per_token_group_quant_fp8``
    (group=128) and calls ``deep_gemm.fp8_paged_mqa_logits`` with a
    one-block-per-request paged layout, then ``score.topk(...)`` to fill
    ``out_buffer``. Note: V4 KV is BF16 in cache; we FP8-quantize K at the
    op boundary so the kernel can consume it (V4-official inference also
    FP8-quantizes Q before scoring).

"""

from __future__ import annotations

import os

import torch

from rtp_llm.models_py.modules.dsv4.decode.indexer_decode_op import (
    _fast_path_available,
    _fast_path_unavailable_reason,
    _fp8_decode_logits,
)
from rtp_llm.models_py.modules.dsv41.indexer_topk import (
    TorchIndexerTopKBackend,
    select_indexer_topk,
)

_USE_DEEP_GEMM_FAST_PATH = (
    os.environ.get("RTP_LLM_DSV4_INDEXER_DECODE_FAST_PATH", "1") != "0"
)


class IndexerDecodeV4Op:
    """Decode-time Indexer top-K op for DeepSeek-V4 CSA layers.

    Computes ``topk_idxs[b, s] = argtopk_t( sum_h ReLU(q[b,s,h] . kv[b,t]) * weights[b,s,h] )``
    over the valid compressed-K range per request, writing results
    in-place into ``out_buffer``.

    The op is *only* used by ``compress_ratio == 4`` (CSA) layers; HCA /
    SWA-only layers don't carry an indexer.
    """

    def __init__(
        self,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        softmax_scale: float,
        # FP8 quant config (matches V3.2 DSA defaults).
        block_size: int = 128,
        scale_fmt: str = "ue8m0",
        page_block_size: int = 64,
    ):
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.softmax_scale = float(softmax_scale)
        self.block_size = int(block_size)
        self.scale_fmt = str(scale_fmt)
        self.page_block_size = int(page_block_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def forward(
        self,
        q_indexer: torch.Tensor,  # [B, q_len, H_idx, D_idx] bf16
        kv_indexer: torch.Tensor,  # [B, T_max,         D_idx] bf16
        weights: torch.Tensor,  # [B, q_len, H_idx]         bf16
        compressed_len_per_req: torch.Tensor,  # [B] int32
        out_buffer: torch.Tensor,  # [B, q_len, K] int32
        force_reference: bool = False,
    ) -> torch.Tensor:
        """Fill ``out_buffer`` with topk indices and return it.

        Args:
            q_indexer: BF16 query, post-RoPE.
            kv_indexer: BF16 KV view; only ``[:, :T_max]`` is read but
                only entries with ``t < compressed_len_per_req[b]`` count;
                indices >= that bound are masked to -inf before topk.
            weights: BF16 per-(req, q-token, head) weights, already
                pre-multiplied by ``softmax_scale * H_idx ** -0.5`` by
                the caller (matches ``indexer.py:104``).
            compressed_len_per_req: int32 valid lengths per request.
            out_buffer: pre-allocated int32 buffer to write topk into.
            force_reference: if True, always take the PyTorch path (used
                by tests that need bit-equivalence with the einsum oracle).

        Returns:
            ``out_buffer`` (same tensor; in-place fill).
        """
        if (not force_reference) and _USE_DEEP_GEMM_FAST_PATH:
            if not _fast_path_available(
                q_indexer.device, self.page_block_size, q_indexer.size(-2)
            ):
                raise RuntimeError(
                    _fast_path_unavailable_reason(q_indexer, self.page_block_size)
                )
            return self._forward_fast(
                q_indexer,
                kv_indexer,
                weights,
                compressed_len_per_req,
                out_buffer,
            )
        return self._forward_reference(
            q_indexer,
            kv_indexer,
            weights,
            compressed_len_per_req,
            out_buffer,
        )

    __call__ = forward

    # ------------------------------------------------------------------
    # Reference path — pure PyTorch
    # ------------------------------------------------------------------
    def _forward_reference(
        self,
        q_indexer: torch.Tensor,
        kv_indexer: torch.Tensor,
        weights: torch.Tensor,
        compressed_len_per_req: torch.Tensor,
        out_buffer: torch.Tensor,
    ) -> torch.Tensor:
        B, q_len, H, D = q_indexer.shape
        T_max = kv_indexer.shape[1]
        device = q_indexer.device

        # Fused einsum + ReLU + weighted-sum via Triton kernel — never
        # materializes [B, q_len, H, T] fp32. No causal mask in decode
        # (the per-request compressed_len mask is applied below).
        from rtp_llm.models_py.modules.dsv41._indexer_score_triton import (
            v4_indexer_score,
        )

        score = v4_indexer_score(
            q_indexer.contiguous(),
            kv_indexer.contiguous(),
            weights,
            q_pos=None,
            compress_ratio=1,
        )

        # topk; if K > T_max we still pick top-T_max valid then -1-pad.
        k_eff = min(self.index_topk, T_max)
        idxs = TorchIndexerTopKBackend().select(
            score,
            self.index_topk,
            lengths=compressed_len_per_req.view(B, 1).expand(B, q_len).reshape(-1),
        )
        if k_eff < self.index_topk and idxs.shape[-1] != self.index_topk:
            pad = torch.full(
                (B, q_len, self.index_topk - k_eff),
                -1,
                dtype=torch.int32,
                device=device,
            )
            idxs = torch.cat([idxs, pad], dim=-1)

        out_buffer.copy_(idxs)
        return out_buffer

    # ------------------------------------------------------------------
    # Fast path — FP8-quantize Q+K and call deep_gemm.fp8_paged_mqa_logits.
    # ------------------------------------------------------------------
    def _forward_fast(
        self,
        q_indexer: torch.Tensor,
        kv_indexer: torch.Tensor,
        weights: torch.Tensor,
        compressed_len_per_req: torch.Tensor,
        out_buffer: torch.Tensor,
    ) -> torch.Tensor:
        B, q_len = q_indexer.shape[:2]
        logits = _fp8_decode_logits(
            q_indexer,
            kv_indexer,
            weights,
            compressed_len_per_req,
            self.block_size,
            self.scale_fmt,
            self.page_block_size,
            self.softmax_scale,
        )
        idxs = select_indexer_topk(
            logits,
            self.index_topk,
            lengths=compressed_len_per_req.view(B, 1).expand(B, q_len).reshape(-1),
        )

        out_buffer.copy_(idxs)
        return out_buffer
