"""MiniMax-M3Pro 1x32 MXFP8 projection from serialized checkpoint tensors."""

import torch
from torch import nn


class M3ProMXFP8Linear(nn.Module):
    def __init__(self, weight: torch.Tensor, scale_u8: torch.Tensor):
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
            raise ValueError("M3Pro MXFP8 weight must be a 2D E4M3 tensor")
        n, k = weight.shape
        if k % 128 or scale_u8.dtype != torch.uint8 or scale_u8.shape != (n, k // 32):
            raise ValueError(
                "M3Pro MXFP8 scale must be U8 [N, K/32] with K divisible by 128"
            )
        self.register_buffer("weight", weight)
        self.register_buffer("scale_u8", scale_u8)
        self.register_buffer("_packed_weight_scale", None, persistent=False)

    def _weight_scale(self) -> torch.Tensor:
        if self._packed_weight_scale is None:
            import deep_gemm

            n, k = self.weight.shape
            scale = torch.exp2(self.scale_u8.float() - 127.0)
            with torch.cuda.device(self.weight.device):
                self._packed_weight_scale = deep_gemm.transform_sf_into_required_layout(
                    scale, mn=n, k=k, recipe=(1, 32)
                )
        return self._packed_weight_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.weight.shape[1]:
            raise ValueError("M3Pro MXFP8 input width does not match weight")
        original_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1]).contiguous()
        if not x.is_cuda:
            scale = torch.exp2(self.scale_u8.float() - 127.0)
            w = self.weight.float().reshape(self.weight.shape[0], -1, 32)
            w = (w * scale.unsqueeze(-1)).reshape(self.weight.shape)
            return (x.float() @ w.T).to(x.dtype).reshape(*original_shape, -1)

        if x.dtype != torch.bfloat16 or x.device != self.weight.device:
            raise ValueError("M3Pro MXFP8 CUDA input must be BF16 on the weight device")
        import deep_gemm
        import flashinfer

        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_fp4_gemm_nt

        m, k = x.shape
        out = torch.empty(
            (m, self.weight.shape[0]), dtype=torch.bfloat16, device=x.device
        )
        if m:
            q, scale_u8 = flashinfer.mxfp8_quantize(
                x,
                is_sf_swizzled_layout=False,
                alignment=32,
                backend="cuda" if x.numel() > 2**31 - 1 else "cute-dsl",
            )
            scale = torch.exp2(scale_u8.reshape(m, k // 32).float() - 127.0)
            with torch.cuda.device(x.device):
                packed = deep_gemm.transform_sf_into_required_layout(
                    scale, mn=m, k=k, recipe=(1, 32)
                )
                fp8_fp4_gemm_nt(
                    (q, packed),
                    (self.weight, self._weight_scale()),
                    out,
                    recipe_a=(1, 32),
                    recipe_b=(1, 32),
                    disable_ue8m0_cast=True,
                )
        return out.reshape(*original_shape, -1)
