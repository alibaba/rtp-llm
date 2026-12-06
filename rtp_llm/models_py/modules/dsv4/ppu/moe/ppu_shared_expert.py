"""PPU shared expert; loader merged FP8 weights remain unchanged."""

import torch
from torch import nn

from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.shared_expert import (
    SharedExpertExecutor,
    W13SharedExpert,
)
from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import PpuFp8Linear


def shared_expert_weights(layer_weights):
    from rtp_llm.utils.model_weight import W

    return {
        "w13_w": layer_weights[W.v4_shared_w13_w],
        "w13_s": layer_weights[W.v4_shared_w13_s],
        "w2_w": layer_weights[W.v4_shared_w2_w],
        "w2_s": layer_weights[W.v4_shared_w2_s],
    }


class PpuSharedExpert(W13SharedExpert):
    fuse_activation_quant: bool = False

    def __init__(
        self,
        dim,
        inter_dim,
        expert_weights,
        swiglu_limit=0.0,
        *,
        sglang_moe=False,
        platform_provider,
    ):
        from rtp_llm.models_py.modules.dsv4.ppu.utils import _v4_fp8_linear

        nn.Module.__init__(self)
        w13, ew = expert_weights["w13_w"], expert_weights
        if w13.shape != (2 * inter_dim, dim):
            raise ValueError(
                f"PPU shared w13 shape {tuple(w13.shape)} != {(2 * inter_dim, dim)}"
            )
        self.w13 = _v4_fp8_linear(w13, ew["w13_s"], platform_provider=platform_provider)
        self.w2 = _v4_fp8_linear(
            ew["w2_w"], ew["w2_s"], platform_provider=platform_provider
        )
        self.swiglu_limit, self.preserve_output_dtype = swiglu_limit, bool(sglang_moe)

    def forward(self, x, weights=None, *, input_quantized=None):
        if input_quantized is not None and (
            not self.preserve_output_dtype or weights is not None
        ):
            raise ValueError("Quantized shared inputs require the PPU BF16 contract")
        if not self.preserve_output_dtype or weights is not None:
            return super().forward(x, weights)
        from rtp_llm.models_py.kernels.ppu.moe.ppu_shared_swiglu import (
            silu_mul_merged_bf16,
        )

        with record_function_range("dsv4.shared_expert.w13"):
            gu = (
                self._apply_layer(self.w13, x)
                if input_quantized is None
                else self.w13.forward_quantized(*input_quantized).view(
                    *x.shape[:-1], self.w13.n
                )
            )
        if self.fuse_activation_quant:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_decode_fused_quant import (
                supports_swiglu_fp8,
                swiglu_fp8,
            )

            if type(self.w2) is PpuFp8Linear and supports_swiglu_fp8(
                gu, self.w2.quantization
            ):
                with record_function_range("dsv4.shared_expert.silu_mul_quant"):
                    payload, scale = swiglu_fp8(
                        gu, self.swiglu_limit, quantization=self.w2.quantization
                    )
                with record_function_range("dsv4.shared_expert.w2"):
                    return self.w2.forward_quantized(payload, scale).view(
                        *gu.shape[:-1], self.w2.n
                    )
        with record_function_range("dsv4.shared_expert.silu_mul"):
            hidden = silu_mul_merged_bf16(gu, self.swiglu_limit)
        with record_function_range("dsv4.shared_expert.w2"):
            return self._apply_layer(self.w2, hidden)


class PpuSharedExpertExecutor(SharedExpertExecutor):
    """Execute the selected PPU FP8 path without CUDA packed-scale dispatch."""

    name = "ppu_sequential"

    def __init__(self, stream_pool=None, *, start_before_routing=False):
        if start_before_routing and stream_pool is None:
            raise ValueError("Early shared execution requires a PPU overlap stream")
        self.start_before_routing = bool(start_before_routing)
        self._shared = self._out = self._stream = None
        self._stream_pool = stream_pool
        self.name = "ppu_overlap" if stream_pool is not None else "ppu_sequential"

    def prepare(self, shared_experts):
        if self._out is not None:
            raise RuntimeError("PPU shared executor still has a pending output")
        if (
            type(shared_experts) not in (PpuSharedExpert, PpuTPSharedExpert)
            or type(shared_experts.w13) is not PpuFp8Linear
            or type(shared_experts.w2) is not PpuFp8Linear
        ):
            raise TypeError("PPU shared executor requires PPU FP8 w13/w2 linears")
        if not shared_experts.preserve_output_dtype:
            raise ValueError("PPU shared executor requires the SGLang BF16 contract")
        if self._stream_pool is not None:
            self._stream = self._stream_pool.get(
                "shared_expert", shared_experts.w13.weight.device
            )
        self._shared = shared_experts

    def _run_shared(self, se, x, iq):
        with record_function_range("dsv4.moe.shared_expert"):
            self._out = se(x) if iq is None else se(x, input_quantized=iq)

    def start(self, shared_experts, x, *, input_quantized=None):
        if self._shared is None or shared_experts is not self._shared:
            raise RuntimeError("PPU shared executor must use its prepared module")
        if self._out is not None:
            raise RuntimeError("PPU shared executor still has a pending output")
        if self._stream is None:
            self._run_shared(shared_experts, x, input_quantized)
            return
        if x.device != self._stream.device:
            raise ValueError("PPU shared input must use the prepared stream device")
        cur = torch.cuda.current_stream(x.device)
        if not torch.cuda.is_current_stream_capturing():
            x.record_stream(self._stream)
            for t in input_quantized or ():
                t.record_stream(self._stream)
        self._stream.wait_stream(cur)
        try:
            with torch.cuda.stream(self._stream):
                self._run_shared(shared_experts, x, input_quantized)
        except Exception:
            cur.wait_stream(self._stream)
            raise

    def finish(self):
        if self._out is None:
            raise RuntimeError("PPU shared executor has no pending output")
        if self._stream is not None:
            cur = torch.cuda.current_stream(self._out.device)
            cur.wait_stream(self._stream)
            if not torch.cuda.is_current_stream_capturing():
                self._out.record_stream(cur)
        out, self._out = self._out, None
        return out


class PpuTPSharedExpert(PpuSharedExpert):
    def __init__(
        self,
        dim,
        inter_dim,
        expert_weights,
        *,
        tp_size,
        tp_rank,
        swiglu_limit=0.0,
        platform_provider,
    ):
        nn.Module.__init__(self)
        if tp_size <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError(
                "PPU shared expert requires a positive TP size and valid rank"
            )
        if inter_dim <= 0 or inter_dim % (128 * tp_size) or dim <= 0 or dim % 128:
            raise ValueError("Shared expert dimensions must preserve block-128 scales")
        loc, sq = inter_dim // tp_size, platform_provider._bool(
            "DSV4_PPU_SHARED_QKV_QUANT", False
        )

        def build(key, shape):
            w, s = expert_weights[key + "_w"], expert_weights[key + "_s"]
            if tuple(w.shape) != shape:
                raise ValueError(f"Shared {key} requires loader-prepared shape {shape}")
            return PpuFp8Linear(
                w, s, scale_is_prepared=tp_size > 1, share_input_quantization=sq
            )

        self.w13, self.w2 = build("w13", (2 * loc, dim)), build("w2", (dim, loc))
        self.swiglu_limit, self.preserve_output_dtype, self.tp_size, self.tp_rank = (
            swiglu_limit,
            True,
            tp_size,
            tp_rank,
        )
