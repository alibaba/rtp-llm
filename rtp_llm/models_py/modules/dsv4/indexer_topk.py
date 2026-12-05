"""DSV4 Indexer TopK backend selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch

_FAST_TOPK_VALUES = (2048,)
_PERSISTENT_TOPK_VALUES = (512, 1024, 2048)


def persistent_topk_bucket_bound(max_row_len: int, width: int) -> int:
    """Bucket ``max_row_len`` up to a power of two, clamped to ``[1, width]``."""
    w, v = max(int(width), 1), max(int(max_row_len), 0)
    return min(1, w) if v <= 1 else min(1 << (v - 1).bit_length(), w)


def _flatten_score(score: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    sh = tuple(score.shape)
    if score.dim() == 2:
        return score.contiguous(), sh
    if score.dim() == 3:
        return (
            score.reshape(
                score.shape[0] * score.shape[1], score.shape[-1]
            ).contiguous(),
            sh,
        )
    raise ValueError(f"score must be [rows,T] or [B,S,T], got {sh}")


def _normalize_lengths(
    score: torch.Tensor, rows: int, lengths: Optional[torch.Tensor]
) -> torch.Tensor:
    if lengths is None:
        return torch.full(
            (rows,), score.shape[-1], device=score.device, dtype=torch.int32
        )
    out = lengths.to(device=score.device, dtype=torch.int32).reshape(-1)
    if out.numel() != rows:
        raise ValueError(f"lengths rows mismatch: expected {rows}, got {out.numel()}")
    return out.clamp(min=0, max=score.shape[-1])


def _finalize_indices(
    indices: torch.Tensor, offset: int | torch.Tensor, shape: tuple[int, ...]
) -> torch.Tensor:
    if torch.is_tensor(offset):
        off = offset.to(device=indices.device, dtype=torch.int32).reshape(-1, 1)
        flat = indices.reshape(-1, indices.shape[-1])
        indices = torch.where(flat >= 0, flat + off, flat).view_as(indices)
    elif offset != 0:
        indices = torch.where(indices >= 0, indices + int(offset), indices)
    return (
        indices
        if len(shape) == 2
        else indices.view(shape[0], shape[1], indices.shape[-1])
    )


class IndexerTopKBackend(ABC):
    name: str

    @abstractmethod
    def _select_flat(
        self,
        flat: torch.Tensor,
        score: torch.Tensor,
        lengths: Optional[torch.Tensor],
        topk: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def select(
        self,
        score: torch.Tensor,
        topk: int,
        *,
        lengths: Optional[torch.Tensor] = None,
        offset: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        flat, sh = _flatten_score(score)
        return _finalize_indices(
            self._select_flat(flat, score, lengths, int(topk)), offset, sh
        )


class TorchIndexerTopKBackend(IndexerTopKBackend):
    name = "torch"

    def _select_flat(self, flat, score, lengths, k):
        lens = _normalize_lengths(score, flat.shape[0], lengths)
        k_eff, dev = min(k, flat.shape[-1]), flat.device
        out = torch.full((flat.shape[0], k), -1, dtype=torch.int32, device=dev)
        if k_eff > 0:
            if lengths is not None:
                col = torch.arange(flat.shape[-1], device=dev, dtype=torch.int32).view(
                    1, -1
                )
                f_in = torch.where(
                    col < lens.view(-1, 1), flat, torch.full_like(flat, float("-inf"))
                )
            else:
                f_in = flat
            idx = f_in.topk(k_eff, dim=-1).indices.to(torch.int32)
            out[:, :k_eff].copy_(
                torch.where(idx < lens.view(-1, 1), idx, torch.full_like(idx, -1))
            )
        return out


class FastIndexerTopKBackend(IndexerTopKBackend):
    name = "fast"

    def _select_flat(self, flat, score, lengths, k):
        if not (
            score.is_cuda and score.dtype == torch.float32 and k in _FAST_TOPK_VALUES
        ):
            raise RuntimeError(
                f"DSV4 fast indexer TopK requires CUDA float32 and topk=2048; got {score.device}, {score.dtype}, {k}"
            )
        from rtp_llm.models_py.kernels.cuda.fast_topk import fast_topk_v2

        return fast_topk_v2(flat, _normalize_lengths(score, flat.shape[0], lengths), k)


class PersistentIndexerTopKBackend(IndexerTopKBackend):
    name = "persistent"

    def _select_flat(self, flat, score, lengths, k):
        if not (
            score.is_cuda
            and score.dtype == torch.float32
            and k in _PERSISTENT_TOPK_VALUES
        ):
            raise RuntimeError(
                "DSV4 persistent indexer TopK requires CUDA float32 and topk in "
                f"{{512, 1024, 2048}}; got {score.device}, {score.dtype}, {k}"
            )
        rows, width, dev = int(flat.shape[0]), int(flat.shape[1]), flat.device
        if rows == 0:
            return torch.empty((0, k), dtype=torch.int32, device=dev)
        if width == 0:
            return torch.full((rows, k), -1, dtype=torch.int32, device=dev)
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        out = torch.empty((rows, k), dtype=torch.int32, device=dev)
        ws = torch.empty((1 << 20,), dtype=torch.uint8, device=dev)
        if lengths is None or lengths.is_cuda:
            cb = width
        else:
            cb = persistent_topk_bucket_bound(int(lengths.max().item()), width)
        lens = _normalize_lengths(score, rows, lengths)
        try:
            op = rtp_llm_ops.dsv4_persistent_topk if rtp_llm_ops else None
        except AttributeError:
            op = None
        if op is None:
            raise ImportError("dsv4_persistent_topk unavailable on rtp_llm_ops")
        op(flat, lens, out, ws, k, cb)
        return out


class AutoIndexerTopKBackend(IndexerTopKBackend):
    name = "auto"

    def __init__(self) -> None:
        self._fast = FastIndexerTopKBackend()
        self._persistent = PersistentIndexerTopKBackend()
        self._torch = TorchIndexerTopKBackend()

    def _select_flat(self, flat, score, lengths, k):
        return self._torch._select_flat(flat, score, lengths, k)

    def select(
        self,
        score: torch.Tensor,
        topk: int,
        *,
        lengths: Optional[torch.Tensor] = None,
        offset: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        ok = int(topk) > 0 and score.shape[-1] > 0 and lengths is None
        if ok and score.is_cuda and score.dtype == torch.float32:
            for allowed, be in (
                (_FAST_TOPK_VALUES, self._fast),
                (_PERSISTENT_TOPK_VALUES, self._persistent),
            ):
                if int(topk) in allowed:
                    try:
                        return be.select(score, topk, lengths=lengths, offset=offset)
                    except ImportError:
                        pass
        return self._torch.select(score, topk, lengths=lengths, offset=offset)


def get_indexer_topk_backend() -> IndexerTopKBackend:
    return AutoIndexerTopKBackend()


def select_indexer_topk(
    score: torch.Tensor,
    topk: int,
    *,
    lengths: Optional[torch.Tensor] = None,
    offset: int | torch.Tensor = 0,
) -> torch.Tensor:
    return get_indexer_topk_backend().select(
        score, topk, lengths=lengths, offset=offset
    )
