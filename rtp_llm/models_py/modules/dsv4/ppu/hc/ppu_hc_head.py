"""PPU HC head with an instance-owned chunk policy and FP32 reference math."""

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4.hc.base import HCHeadBase


class PpuHCHead(HCHeadBase):
    tp_size: int = 1

    def __init__(self, *args, options, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            k = "DSV4_HC_FALLBACK_CHUNK_TOKENS"
            raw = int(options[k] if k in options else "16384")
            self._chunk_tokens = max(raw, 1)
        except (TypeError, ValueError):
            self._chunk_tokens = 16384

    def _head_chunk(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.flatten(-2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        pre = torch.sigmoid((F.linear(xf, self.fn) * rsqrt) * self.scale + self.base)
        return torch.sum((pre + self.hc_eps).unsqueeze(-1) * xf.view(x.shape), dim=-2)

    def _head_impl(self, x: torch.Tensor) -> torch.Tensor:
        shape, dtype, chunk = x.size(), x.dtype, self._chunk_tokens
        if x.dim() == 3 and shape[0] > chunk:
            T = shape[0]
            y = torch.empty((T, shape[-1]), dtype=torch.float32, device=x.device)
            for s in range(0, T, chunk):
                y[s : min(s + chunk, T)] = self._head_chunk(x[s : min(s + chunk, T)])
            return y.view(*shape[:-2], shape[-1]).to(dtype)
        return self._head_chunk(x).to(dtype)


class PpuDecodeHCHead(PpuHCHead):
    def __init__(self, *args, options=None, **kwargs):
        super().__init__(*args, options={} if options is None else options, **kwargs)

    def _head_impl(self, x):
        s, ok = x.shape, x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
        ok = ok and x.ndim in (3, 4) and s[-2:] == (4, 4096)
        if not (ok and 0 < x.numel() // 16384 <= 512 and self.tp_size == 1):
            return super()._head_impl(x)
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_head_sum import hc_head_sum

        xf = x.flatten(-2).float()
        mixes = F.linear(xf, self.fn.float())
        mixes *= torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        return hc_head_sum(
            x, torch.sigmoid(mixes * self.scale + self.base), self.hc_eps
        )
