"""Per-forward prefill scratch (``PrefillWorkspace``)."""

import math
from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Tuple

import torch

try:
    from rtp_llm.models_py.triton_kernels.fast_launch import is_cuda_stream_capturing
except ImportError:

    def is_cuda_stream_capturing() -> bool:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


_PREFILL_WS_ALIGN_BYTES = 1 << 30


class PrefillWorkspace:
    """Time-multiplexed per-forward scratch for prefill Q and CP gather/restore."""

    def __init__(
        self,
        device: torch.device,
        *,
        q_rows: int,
        q_dim: int,
        reserve_cp: bool,
        cp_rows: int = 0,
        main_w: int = 0,
        idx_w: int = 0,
        align_bytes: int = _PREFILL_WS_ALIGN_BYTES,
    ) -> None:
        self._device, self._q_rows, self._q_dim = device, int(q_rows), int(q_dim)
        self._q_bytes = self._q_rows * self._q_dim * 2
        hm, hi = (
            bool(reserve_cp) and int(main_w) > 0,
            bool(reserve_cp) and int(idx_w) > 0,
        )
        mb = int(cp_rows) * int(main_w) * 4 if hm else 0
        ib = int(cp_rows) * int(idx_w) * 4 if hi else 0
        self._has_main, self._main_bytes = hm, mb
        self._reg = {"gm": (hm, 0, mb), "rm": (hm, mb, mb), "gi": (hi, 2 * mb, ib)}
        self._reg["ri"] = (hi, 2 * mb + ib, ib)
        al = int(align_bytes)
        assert al > 0
        ub = max(self._q_bytes, 2 * (mb + ib))
        self._union = torch.empty(
            ((ub + al - 1) // al) * al, dtype=torch.uint8, device=device
        )
        self._hca_disjoint_gather: Optional[torch.Tensor] = None
        self._hca_disjoint_restore: Optional[torch.Tensor] = None
        self._disjoint_main_gather_buf: Optional[torch.Tensor] = None
        self._disjoint_live_q_end_bytes = self._scratch_total_bytes = 0
        self._scratch: Dict[str, torch.Tensor] = {}
        self.enable_scratch_cache, self.reuse_layer_out_scratch = True, False
        self.scratch_budget_bytes, self.scratch_max_entry_bytes = 1536 << 20, 512 << 20

    def scratch(
        self,
        key: str,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        zero: bool = False,
    ) -> torch.Tensor:
        nb = math.prod(int(d) for d in shape) * dtype.itemsize
        if nb == 0:
            return self._union[:0].view(dtype).view(shape)
        cache_ok = self.enable_scratch_cache and nb <= self.scratch_max_entry_bytes
        buf = self._scratch[key] if (cache_ok and key in self._scratch) else None
        cur = int(buf.numel()) if buf is not None else 0
        if cache_ok and (
            cur >= nb
            or (self._scratch_total_bytes - cur + nb) <= self.scratch_budget_bytes
        ):
            if cur < nb:
                if key in self._scratch:
                    del self._scratch[key], buf
                    self._scratch_total_bytes -= cur
                buf = self._scratch[key] = torch.empty(
                    nb, dtype=torch.uint8, device=self._device
                )
                self._scratch_total_bytes += nb
        else:
            buf = torch.empty(nb, dtype=torch.uint8, device=self._device)
        out = buf[:nb].view(dtype).view(shape)
        if zero:
            out.zero_()
        return out

    def scratch_ue8m0_scale(
        self, key: str, rows: int, width: int, group_size: int = 128
    ) -> torch.Tensor:
        am, ak = ((int(rows) + 3) // 4) * 4, (
            ((int(width) // int(group_size)) + 3) // 4
        ) * 4
        return self.scratch(key, (ak // 4, am), torch.int32).transpose(-1, -2)[
            : int(rows), :
        ]

    def scratch_inv_rope_scale(
        self, key: str, m_rows: int, n_groups: int, packed_sf_k: int
    ) -> torch.Tensor:
        tm, ng, psk = ((int(m_rows) + 3) // 4) * 4, int(n_groups), int(packed_sf_k)
        return self.scratch(key, (ng * psk * tm,), torch.int32).as_strided(
            (ng, tm, psk), (psk * tm, 1, tm)
        )

    def owns_tensor(self, tensor: torch.Tensor) -> bool:
        ptr = int(tensor.data_ptr())
        if ptr == 0:
            return False
        owned = [self._union, *self._scratch.values()]
        for x in (self._hca_disjoint_gather, self._hca_disjoint_restore):
            if x is not None:
                owned.append(x)
        return any(
            int(b.data_ptr()) <= ptr < int(b.data_ptr()) + int(b.numel()) for b in owned
        )

    def _tail_view(
        self, mf: int, nb: int, dt: torch.dtype, r: int, d: int, als: Tuple[int, ...]
    ) -> Optional[torch.Tensor]:
        ub = int(self._union.numel())
        for al in als:
            ts = ((mf + al - 1) // al) * al
            if ub - ts >= nb:
                return self._union[ts : ts + nb].view(dt).view(r, d)
        return None

    def try_disjoint_hca_gather(
        self, q_tokens: int, cp_rows: int, dim: int, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        qt, cr, dim = int(q_tokens), int(cp_rows), int(dim)
        if not self._has_main or not (0 <= qt <= self._q_rows) or cr < 0 or dim < 0:
            return None
        eb, nb = dtype.itemsize, cr * dim * dtype.itemsize
        if nb == 0:
            return torch.empty((cr, dim), dtype=dtype, device=self._device)
        if nb > self._main_bytes:
            return None
        v = self._tail_view(qt * self._q_dim * 2, nb, dtype, cr, dim, (max(16, eb), eb))
        if v is not None:
            return v
        if self._device.type != "cuda" or is_cuda_stream_capturing():
            return None
        hg = self._hca_disjoint_gather
        if hg is not None and int(hg.numel()) >= nb:
            return hg[:nb].view(dtype).view(cr, dim)
        if torch.cuda.mem_get_info(self._device)[0] > 2 * nb + (4 << 30):
            hg = self._hca_disjoint_gather = torch.empty(
                nb, dtype=torch.uint8, device=self._device
            )
            return hg.view(dtype).view(cr, dim)
        return None

    @contextmanager
    def use_disjoint_main_gather(
        self, buf: Optional[torch.Tensor], *, live_q_tokens: int = 0
    ) -> Iterator[None]:
        pb, pq = self._disjoint_main_gather_buf, self._disjoint_live_q_end_bytes
        self._disjoint_main_gather_buf = buf
        self._disjoint_live_q_end_bytes = (
            max(0, int(live_q_tokens)) * self._q_dim * 2 if buf is not None else 0
        )
        try:
            yield
        finally:
            self._disjoint_main_gather_buf, self._disjoint_live_q_end_bytes = pb, pq

    def prefill_q(self, num_tokens: int) -> torch.Tensor:
        nt = int(num_tokens)
        assert (
            0 <= nt <= self._q_rows
        ), f"prefill_q overflow: num_tokens={nt} > capacity {self._q_rows}"
        return (
            self._union[: self._q_bytes]
            .view(torch.bfloat16)
            .view(self._q_rows, self._q_dim)[:nt]
        )

    def _cp(self, key: str, rows: int, dim: int, dt: torch.dtype) -> torch.Tensor:
        has, off, rb = self._reg[key]
        r, d = int(rows), int(dim)
        nb = r * d * dt.itemsize
        assert has and nb <= rb, f"{key} bad region/size {nb} > {rb}"
        return self._union[off : off + nb].view(dt).view(r, d)

    def cp_gather_main(self, rows: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
        buf = self._disjoint_main_gather_buf
        if buf is not None:
            r, d = int(rows), int(dim)
            assert (
                self._has_main
                and r * d * dtype.itemsize <= self._main_bytes
                and buf.is_contiguous()
            )
            assert (
                buf.device == self._device
                and buf.dtype == dtype
                and buf.numel() >= r * d
            )
            return buf.view(-1)[: (0 if r == 0 or d == 0 else r * d)].view(r, d)
        return self._cp("gm", rows, dim, dtype)

    def cp_restore_main(self, rows: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
        buf = self._disjoint_main_gather_buf
        if buf is not None:
            r, d, eb = int(rows), int(dim), dtype.itemsize
            nb, bp, ptr = r * d * eb, int(self._union.data_ptr()), int(buf.data_ptr())
            assert self._has_main and nb <= self._main_bytes
            if nb > 0:
                b_nb, (_, rs, _) = (
                    int(buf.numel()) * buf.element_size(),
                    self._reg["rm"],
                )
                in_u = (
                    b_nb > 0
                    and bp <= ptr
                    and ptr + b_nb <= bp + int(self._union.numel())
                )
                gs, qe = (
                    (ptr - bp, ptr - bp + b_nb) if in_u else None
                ), self._disjoint_live_q_end_bytes
                if rs < qe or (gs is not None and rs < gs[1] and gs[0] < rs + nb):
                    v = self._tail_view(
                        max(qe, gs[1] if gs is not None else 0), nb, dtype, r, d, (eb,)
                    )
                    if v is not None:
                        return v
                    hr = self._hca_disjoint_restore
                    if hr is None or int(hr.numel()) < nb:
                        hr = self._hca_disjoint_restore = torch.empty(
                            nb, dtype=torch.uint8, device=self._device
                        )
                    return hr[:nb].view(dtype).view(r, d)
        return self._cp("rm", rows, dim, dtype)

    def cp_gather_idx(self, rows: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
        return self._cp("gi", rows, dim, dtype)

    def cp_restore_idx(self, rows: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
        return self._cp("ri", rows, dim, dtype)
