"""MiniMax-M3Pro 1x32 MXFP8 projection from serialized checkpoint tensors."""

import torch
from torch import nn





try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

if triton is not None:

    @triton.jit
    def _u8_scale_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        v = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.int32)
        v = tl.maximum(v, 1)
        # IEEE-754: 2^(v-127) == exponent field v<<23 (v in [1,255]).
        bits = (v << 23).to(tl.uint32)
        out = bits.to(tl.float32, bitcast=True)
        tl.store(dst_ptr + offs, out, mask=mask)

_SCALE_LUT_CACHE = {}


def _scale_lut(device) -> torch.Tensor:
    """256-entry LUT: exp2(clamp_min(u8, 1) - 127), identical to the
    elementwise chain it replaces; one gather replaces four kernels."""
    key = (device.type, device.index)
    lut = _SCALE_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(256, device=device, dtype=torch.float32)
        lut = torch.exp2(idx.clamp_min(1) - 127.0)
        _SCALE_LUT_CACHE[key] = lut
    return lut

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
            self._packed_weight_scale = pack_weight_scale(self.weight, self.scale_u8)
        return self._packed_weight_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.weight.shape[1]:
            raise ValueError("M3Pro MXFP8 input width does not match weight")
        original_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1]).contiguous()
        if not x.is_cuda:
            # scale_u8 == 0 encodes 2^-127, which faults
            # transform_sf_into_required_layout (verified: any zero entry
            # crashes the kernel and corrupts the context). 1 (2^-126) is
            # verified safe; a zero-scale block is all-zero, so the clamp
            # is numerically irrelevant.
            scale = torch.exp2(self.scale_u8.float().clamp_min(1) - 127.0)
            w = self.weight.float().reshape(self.weight.shape[0], -1, 32)
            w = (w * scale.unsqueeze(-1)).reshape(self.weight.shape)
            return (x.float() @ w.T).to(x.dtype).reshape(*original_shape, self.weight.shape[0])

        if x.dtype != torch.bfloat16 or x.device != self.weight.device:
            raise ValueError("M3Pro MXFP8 CUDA input must be BF16 on the weight device")
        if x.shape[0]:
            out = self.forward_quantized(*quantize_activation(x))
        else:
            out = x.new_empty((0, self.weight.shape[0]))
        return out.reshape(*original_shape, self.weight.shape[0])

    def forward_quantized(self, q: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        """Project a contiguous MXFP8 activation produced by quantize_activation."""
        return mxfp8_gemm(q, packed, self.weight, self._weight_scale())


def pack_weight_scale(weight: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    import deep_gemm

    n, k = weight.shape
    # UE8M0 code 0 denotes 2^-127, unsupported by the packed scale transform.
    # Only all-zero weight blocks have this code; clamping preserves their output.
    scale = torch.exp2(scale_u8.float().clamp_min(1) - 127.0)
    with torch.cuda.device(weight.device):
        return deep_gemm.transform_sf_into_required_layout(scale, mn=n, k=k, recipe=(1, 32))


def mxfp8_gemm(
    q: torch.Tensor,
    packed: torch.Tensor,
    weight: torch.Tensor,
    weight_packed: torch.Tensor,
) -> torch.Tensor:
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_fp4_gemm_nt

    out = torch.empty((q.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=q.device)
    with torch.cuda.device(q.device):
        fp8_fp4_gemm_nt(
            (q, packed),
            (weight, weight_packed),
            out,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            disable_ue8m0_cast=True,
        )
    return out


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one non-empty, contiguous BF16 CUDA activation for MXFP8 GEMMs."""
    import deep_gemm
    import flashinfer

    m, k = x.shape
    q, scale_u8 = flashinfer.mxfp8_quantize(
        x,
        is_sf_swizzled_layout=False,
        alignment=32,
        backend="cuda" if x.numel() > 2**31 - 1 else "cute-dsl",
    )
    # Clamp the zero code from all-zero blocks before the scale transform.
    scale_flat = scale_u8.reshape(-1)
    n = scale_flat.numel()
    scale = torch.empty((m, k // 32), dtype=torch.float32, device=q.device)
    _u8_scale_kernel[(triton.cdiv(n, 1024),)](scale_flat, scale, n, BLOCK=1024)
    with torch.cuda.device(x.device):
        packed = deep_gemm.transform_sf_into_required_layout(
            scale, mn=m, k=k, recipe=(1, 32)
        )
    return q, packed
