from __future__ import annotations

from typing import Optional
import torch
from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.rank_layout import Group

try:
    from rtp_llm.ops.compute_ops import fast_argmax_with_val_into, reduce_packed_argmax_int32_into
except ImportError:
    fast_argmax_with_val_into = reduce_packed_argmax_int32_into = None

try:
    from rtp_llm.models_py.distributed.nvlink_fused_ar import try_nvlink_argmax_allgather
except ImportError:
    try_nvlink_argmax_allgather = None


class DistributedArgmax:
    """TP-sharded vocab greedy argmax: local argmax -> NVLink/NCCL allgather -> packed reduce (+ fused d2t)."""

    def __init__(
        self, tp_size: int, tp_rank: int, local_vocab_size: int, global_vocab_size: int,
        device: torch.device, d2t_map: Optional[torch.Tensor] = None, max_graph_rows: int = 0,
    ) -> None:
        self.tp_size, self.tp_rank = int(tp_size), int(tp_rank)
        self.local_vocab_size = int(local_vocab_size)
        self.vocab_offset = self.tp_rank * self.local_vocab_size
        eff = int(global_vocab_size) if global_vocab_size > 0 else self.tp_size * self.local_vocab_size
        self.global_vocab_size = eff
        self.valid_cols = max(0, min(self.local_vocab_size, eff - self.vocab_offset))
        self.device, self.d2t_map = device, d2t_map
        self._graph_buffers_frozen = False
        self._local_buf: Optional[torch.Tensor] = None
        self._gathered_buf: Optional[torch.Tensor] = None
        self._ws_buf: Optional[torch.Tensor] = None
        self._out_buf: Optional[torch.Tensor] = None
        if max_graph_rows > 0:
            self.preallocate(max_graph_rows)

    def _sizes_for_rows(self, rows: int) -> tuple[int, int, int, int]:
        return 2 * rows, self.tp_size * 2 * rows, 2 * rows * 64, rows

    def preallocate(self, max_rows: int) -> None:
        if max_rows <= 0:
            return
        self._graph_buffers_frozen = True
        if self.device.type != "cuda":
            return
        self._ensure_or_alloc(max_rows, self.device, allow_during_capture=True)

    def _ensure_or_alloc(self, rows: int, device: torch.device, *, allow_during_capture: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sizes = self._sizes_for_rows(rows)
        bufs = (self._local_buf, self._gathered_buf, self._ws_buf, self._out_buf)
        ready = all(b is not None and b.device == device and b.numel() >= sz for b, sz in zip(bufs, sizes))
        if ready:
            assert self._local_buf is not None and self._gathered_buf is not None and self._ws_buf is not None and self._out_buf is not None
            return self._local_buf, self._gathered_buf, self._ws_buf, self._out_buf
        if not allow_during_capture and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DistributedArgmax scratch buffers cannot reallocate during CUDA graph capture")
        opts = {"dtype": torch.int32, "device": device}
        if self._graph_buffers_frozen and not allow_during_capture:
            return tuple(torch.empty((sz,), **opts) for sz in sizes)  # type: ignore[return-value]
        new_bufs = [
            b if (b is not None and b.device == device and b.numel() >= sz) else torch.empty((sz,), **opts)
            for b, sz in zip(bufs, sizes)
        ]
        self._local_buf, self._gathered_buf, self._ws_buf, self._out_buf = new_bufs
        return new_bufs[0], new_bufs[1], new_bufs[2], new_bufs[3]

    def forward(self, local_logits: torch.Tensor, *, apply_d2t: bool = False, out_token_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if local_logits.dim() != 2:
            raise ValueError(f"distributed argmax requires a 2D logits tensor, got shape={tuple(local_logits.shape)}")
        rows, device = int(local_logits.size(0)), local_logits.device
        if rows == 0:
            return out_token_ids.view(0, 1) if (out_token_ids is not None and out_token_ids.numel() == 0) else torch.empty((0, 1), dtype=torch.int32, device=device)
        logits_c = local_logits.contiguous()
        d2t = self.d2t_map if (apply_d2t and self.d2t_map is not None and self.d2t_map.numel() > 0) else None
        if not logits_c.is_cuda or fast_argmax_with_val_into is None or reduce_packed_argmax_int32_into is None:
            gathered = collective_torch.all_gather(logits_c, Group.TP)
            full_logits = gathered.view(self.tp_size, rows, self.local_vocab_size).permute(1, 0, 2).contiguous().view(rows, self.tp_size * self.local_vocab_size)
            if 0 < self.global_vocab_size < full_logits.size(1):
                full_logits = full_logits.narrow(1, 0, self.global_vocab_size)
            tok = torch.argmax(full_logits, dim=-1, keepdim=True).to(torch.int32)
            if d2t is not None:
                tok = d2t[tok.to(torch.long)].to(torch.int32)
            if out_token_ids is not None:
                out_token_ids.view(rows, 1).copy_(tok)
                return out_token_ids.view(rows, 1)
            return tok
        local_buf, gathered_buf, ws_buf, out_buf = self._ensure_or_alloc(rows, device)
        ln, gn, wn, _ = self._sizes_for_rows(rows)
        packed_local = local_buf.narrow(0, 0, ln).view(2, rows)
        packed_gathered = gathered_buf.narrow(0, 0, gn).view(self.tp_size * 2, rows)
        use_ext = out_token_ids is not None and out_token_ids.is_cuda and out_token_ids.dtype == torch.int32 and out_token_ids.is_contiguous() and out_token_ids.numel() >= rows
        out_tokens = (out_token_ids.view(-1) if use_ext else out_buf).narrow(0, 0, rows).view(rows, 1)
        fast_argmax_with_val_into(logits_c, self.valid_cols, self.vocab_offset, packed_local, ws_buf.narrow(0, 0, wn).view(2, rows, 64))
        gathered = try_nvlink_argmax_allgather(packed_local, packed_gathered, self.tp_size) if try_nvlink_argmax_allgather is not None else None
        if gathered is None:
            gathered = collective_torch.all_gather_into(packed_gathered, packed_local, Group.TP)
        reduce_packed_argmax_int32_into(gathered, self.tp_size, rows, out_tokens, d2t)
        return out_tokens
