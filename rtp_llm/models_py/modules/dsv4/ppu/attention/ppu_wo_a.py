"""DeepSeek V4 grouped output projection using the common PPU FP8 ABI."""

import os
from typing import Optional

import torch
from torch import nn

from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
    FP8_BLOCK_SIZE,
    _require_dtype,
    _require_m890p,
    _resolve_deep_gemm_symbol,
    _validate_fp8_quantization,
    _validate_out,
    checkpoint_ue8m0_scale_to_fp32,
    quantize_ppu_fp8_activation,
)


class PpuWoAFp8Linear(nn.Module):
    """M890P grouped ``wo_a`` FP8 projection."""

    fuse_inverse_rope_quant = False

    def __init__(
        self,
        weight: torch.Tensor,
        checkpoint_scale: torch.Tensor,
        *,
        groups: int,
        k_local: int,
        sglang_layout: Optional[bool] = None,
        quantization: str = "auto",
    ):
        super().__init__()
        _validate_fp8_quantization(quantization)
        if quantization == "v2_column":
            raise ValueError("PPU wo_a fused permutation requires row-major scales")
        self.quantization = quantization
        env_sg = os.environ.get("DSV4_PPU_SGLANG_WO_A", "0") == "1"
        self.sglang_layout = env_sg if sglang_layout is None else bool(sglang_layout)
        if weight.ndim != 2:
            raise ValueError(f"wo_a weight must be 2D, got {weight.ndim}D")
        if weight.dtype != _require_dtype("float8_e4m3fn"):
            raise TypeError(f"wo_a weight must be float8_e4m3fn, got {weight.dtype}")
        _require_m890p(weight, "wo_a weight")
        blk = FP8_BLOCK_SIZE
        if groups not in (1, 2, 4, 8) or k_local <= 0 or k_local % blk:
            raise ValueError(
                "wo_a requires groups in (1,2,4,8) and 128-aligned k_local"
            )
        n, k = int(weight.shape[0]), int(weight.shape[1])
        rank = n // groups
        if k != k_local or n % groups or rank <= 0 or rank % blk:
            raise ValueError("wo_a weight shape mismatch with groups/k_local/rank")
        scale = checkpoint_ue8m0_scale_to_fp32(checkpoint_scale, weight.shape)
        if scale.device != weight.device:
            raise ValueError("wo_a weight and checkpoint scale must share a device")
        self.groups, self.rank, self.k_local = groups, rank, k_local
        self.register_buffer("weight", weight.view(groups, rank, k), persistent=False)
        self.register_buffer(
            "weight_scale", scale.view(groups, rank // blk, k // blk), persistent=False
        )
        self._einsum = _resolve_deep_gemm_symbol("fp8_einsum")
        self._decode_attention_gemm = False
        self._attn_gemm_ep_size = self._attn_gemm_tp_size = None
        self._attn_gemm_profile = "auto"

    def _run_bmm(self, payload, scales, out, m):
        from deep_gemm.jit_kernels.einsum import fp8_bmm

        cfg = None
        if self._decode_attention_gemm:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_attention_gemm import (
                decode_attention_gemm_config as _cfg,
            )

            kw = {
                "groups": self.groups,
                "ep_size": self._attn_gemm_ep_size,
                "tp_size": self._attn_gemm_tp_size,
                "profile": self._attn_gemm_profile,
            }
            cfg = _cfg(m, self.rank, self.k_local, **kw)
        fp8_bmm(payload, scales, self.weight, self.weight_scale, out, configs=cfg)

    def forward_permuted(self, payload, scales):
        """Consume the fused producer's group-major FP8/FP32 pair."""
        g, k, dev, p = self.groups, self.k_local, self.weight.device, payload
        m, sb = p.shape[1] if p.ndim == 3 else 0, k // FP8_BLOCK_SIZE
        ok_p = (
            self.sglang_layout
            and self.quantization == "v2_row"
            and p.ndim == 3
            and (p.shape[0], p.shape[2]) == (g, k)
            and p.dtype == torch.float8_e4m3fn
            and p.device == dev
            and p.is_contiguous()
        )
        ok_s = (
            scales.shape == (g, m, sb)
            and scales.dtype == torch.float32
            and scales.device == dev
            and (scales.is_contiguous() or scales.stride() == (m * sb, 1, m))
        )
        if not ok_p or not ok_s:
            raise ValueError("Invalid PPU group-major FP8 projection inputs")
        out = torch.empty((m, g, self.rank), device=dev, dtype=torch.bfloat16)
        if m:
            self._run_bmm(p, scales, out, m)
        return out

    def forward(
        self, x: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        g, r, k, dev = self.groups, self.rank, self.k_local, self.weight.device
        if x.ndim < 3 or tuple(x.shape[-2:]) != (g, k):
            raise ValueError(f"wo_a activation shape must end in ({g}, {k})")
        if x.dtype != torch.bfloat16:
            raise TypeError(f"wo_a activation must be torch.bfloat16, got {x.dtype}")
        _require_m890p(x, "wo_a activation")
        if x.device != dev:
            raise ValueError(f"wo_a activation device must be {dev}, got {x.device}")
        output = _validate_out(
            out, tuple(x.shape[:-2]) + (g, r), dev, (x, self.weight, self.weight_scale)
        )
        m = x.numel() // (g * k)
        if m == 0:
            return output
        xf, xs = quantize_ppu_fp8_activation(
            x.view(m * g, k), quantization=self.quantization
        )
        blk = FP8_BLOCK_SIZE
        xf, xs, out3 = xf.view(m, g, k), xs.view(m, g, k // blk), output.view(m, g, r)
        if self.sglang_layout:
            from rtp_llm.models_py.kernels.ppu.jit.ppu_sglang_permute import (
                fused_permute,
            )

            self._run_bmm(*fused_permute(xf, xs), out3, m)
            return output
        try:
            args = ("bhr,hdr->bhd", (xf, xs), (self.weight, self.weight_scale), out3)
            self._einsum(*args, recipe=(1, 1, blk))
        except TypeError as exc:
            raise RuntimeError("deep_gemm.fp8_einsum M890P DSV4 ABI mismatch") from exc
        return output


__all__ = ["PpuWoAFp8Linear"]
