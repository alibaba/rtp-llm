"""Instance-selected V4 routed experts on the engine's PPU DeepEP LL group."""

import torch


def take_raw_routed_mxfp4_weights(
    cfg, layer_weights, *, inter_local=None, require_contiguous=False
):
    """Consume validated EP-local checkpoint nibbles and raw E8M0 scales."""
    from rtp_llm.utils.model_weight import W

    keys = (
        W.v4_routed_w1_w,
        W.v4_routed_w1_s,
        W.v4_routed_w2_w,
        W.v4_routed_w2_s,
        W.v4_routed_w3_w,
        W.v4_routed_w3_s,
    )
    w1, s1, w2, s2, w3, s3 = (layer_weights[k] for k in keys)
    e, d = cfg.n_local_experts, cfg.dim
    inter = cfg.moe_inter_dim if inter_local is None else inter_local
    shapes = ((e, inter, d // 2), (e, d, inter // 2), (e, inter, d // 2))
    for w, s, sh in zip((w1, w2, w3), (s1, s2, s3), shapes):
        bad_c = require_contiguous and not (w.is_contiguous() and s.is_contiguous())
        if (
            w.shape != sh
            or w.dtype not in (torch.uint8, torch.int8)
            or s.shape != (*sh[:-1], sh[-1] // 16)
            or s.dtype != torch.float8_e8m0fnu
            or w.device != w1.device
            or s.device != w1.device
            or bad_c
        ):
            raise ValueError(
                "PPU routed weights require EP-local MXFP4/E8M0 checkpoint geometry"
            )
    if not w1.is_cuda:
        raise RuntimeError("PPU routed MXFP4 requires PPU-resident weights")
    out = (
        torch.cat((w1.view(torch.uint8), w3.view(torch.uint8)), 1).contiguous(),
        torch.cat((s1, s3), 1).contiguous(),
        w2.view(torch.uint8).contiguous(),
        s2.contiguous(),
    )
    for k in keys:
        layer_weights.pop(k)
    return out


def prepare_routed_mxfp4_weights(
    cfg, layer_weights, *, inter_local=None, require_contiguous=False
):
    """Preserve EP-sliced checkpoint nibbles; prepare scale pairs once."""
    from rtp_llm.models_py.kernels.ppu.moe.ppu_mxfp4 import (
        prepare_fp4_weight_scale_mxfp4 as prep,
    )

    w13, s13, w2, s2 = take_raw_routed_mxfp4_weights(
        cfg,
        layer_weights,
        inter_local=inter_local,
        require_contiguous=require_contiguous,
    )
    return w13, prep(s13), w2, prep(s2)


def _ceil_expected_rows(n_tok, cfg):
    num = n_tok * cfg.ep_size * cfg.n_activated_experts + cfg.n_routed_experts - 1
    return max(1, num // cfg.n_routed_experts)


def _eager_swiglu_mxfp4(gu, inter, limit):
    from rtp_llm.models_py.kernels.ppu.moe.ppu_mxfp4 import downcast_to_mxfp4
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.expert import (
        require_silu_mul_split,
    )

    a, b = gu[:, :inter].float().contiguous(), gu[:, inter:].float().contiguous()
    h = require_silu_mul_split()(a, b, clamp_limit=limit)
    return downcast_to_mxfp4(h.to(torch.bfloat16).contiguous())


class PpuDeepEPFP4Strategy(torch.nn.Module):
    """DP/EP routed compute; selection is explicit, never process-global."""

    name = "ppu_deepep_fp4"

    @classmethod
    def can_handle(cls, cfg):
        return (
            cfg.tp_size > 0
            and cfg.ep_size > 0
            and cfg.n_local_experts > 0
            and 0 <= cfg.ep_rank < cfg.ep_size
            and cfg.local_expert_start == cfg.ep_rank * cfg.n_local_experts
            and cfg.local_expert_end == (cfg.ep_rank + 1) * cfg.n_local_experts
            and cfg.n_routed_experts == cfg.n_local_experts * cfg.ep_size
            and cfg.dim > 0
            and cfg.dim % 128 == 0
            and cfg.moe_inter_dim > 0
            and cfg.moe_inter_dim % 256 == 0
            and 0 < cfg.n_activated_experts <= min(16, cfg.n_routed_experts)
            and cfg.max_tokens_per_rank > 0
        )

    def __init__(
        self,
        cfg,
        *,
        expected_m_policy="capacity",
        output_dtype=torch.float32,
        gemm_tile="auto",
    ):
        super().__init__()
        if output_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("PPU routed output must be FP32 or BF16")
        if expected_m_policy not in ("capacity", "batch"):
            raise ValueError("PPU MoE expected rows policy must be capacity or batch")
        if gemm_tile not in ("auto", "n128"):
            raise ValueError("PPU MoE GEMM tile must be auto or n128")
        if not self.can_handle(cfg):
            raise ValueError("PPU DeepEP MXFP4 requires compatible EP-local experts")
        self.cfg, self.output_dtype = cfg, output_dtype
        self._expected_m_policy, self._gemm_tile, self._wrapper = (
            expected_m_policy,
            gemm_tile,
            None,
        )
        tp = max(cfg.tp_size, 1)
        self._expected_m = _ceil_expected_rows(
            (cfg.max_tokens_per_rank + tp - 1) // tp, cfg
        )

    def expected_rows(self, num_tokens):
        if self._expected_m_policy == "batch":
            return _ceil_expected_rows(num_tokens, self.cfg)
        return self._expected_m

    def setup_weights(self, layer_weights):
        bufs = prepare_routed_mxfp4_weights(self.cfg, layer_weights)
        for name, val in zip(("_w13", "_s13", "_w2", "_s2"), bufs):
            self.register_buffer(name, val, persistent=False)

    def _bind_wrapper(self):
        from rtp_llm.models_py.distributed.deepep_wrapper import (
            DeepEPMode,
            DeepEPWrapper,
        )

        w = DeepEPWrapper._instance
        if w is None or w.mode != DeepEPMode.LOW_LATENCY:
            raise RuntimeError(
                "PPU routed MXFP4 requires the engine's initialized DeepEP LL group"
            )
        cfg, c = self.cfg, w._config
        same = (
            c.tp_size,
            c.ep_size,
            c.ep_rank,
            c.hidden_size,
            c.expert_num,
            c.moe_k,
        ) == (
            cfg.tp_size,
            cfg.ep_size,
            cfg.ep_rank,
            cfg.dim,
            cfg.n_routed_experts,
            cfg.n_activated_experts,
        )
        if (
            not same
            or w.ll_num_max_token_per_rank * max(cfg.tp_size, 1)
            < cfg.max_tokens_per_rank
        ):
            raise RuntimeError(
                "PPU MoE configuration differs from the engine-owned DeepEP group"
            )
        self._wrapper = w
        return w

    def forward(self, x, weights, indices, *, active_token_mask=None):
        w, lim = self._wrapper or self._bind_wrapper(), self.cfg.swiglu_limit
        return low_latency_mxfp4_moe(
            w.buffer,
            x,
            weights,
            indices,
            (self._w13, self._s13),
            (self._w2, self._s2),
            num_experts=self.cfg.n_routed_experts,
            max_dispatch_tokens=w.ll_num_max_token_per_rank,
            expected_m=self.expected_rows(x.shape[0]),
            swiglu_limit=lim if lim > 0 else None,
            output_dtype=self.output_dtype,
            active_token_mask=active_token_mask,
            gemm_tile=self._gemm_tile,
        )


def pad_topk(indices, weights, active_token_mask=None):
    """Pad unsupported widths (including V4's six) with inactive routes."""
    from rtp_llm.models_py.kernels.ppu.attention.ppu_topk_padding import (
        pad_inactive_routes,
    )

    width = indices.shape[1]
    target = next((n for n in (2, 4, 8, 16) if n >= width), None)
    if target is None or width <= 0:
        raise ValueError("DeepEP topk must be in [1,16]")
    if target == width and active_token_mask is None:
        return indices, weights
    return pad_inactive_routes(indices, weights, target, active_token_mask)


def low_latency_mxfp4_moe(
    buffer,
    x,
    weights,
    indices,
    weight13,
    weight2,
    *,
    num_experts,
    max_dispatch_tokens,
    expected_m,
    swiglu_limit=None,
    output_dtype=torch.float32,
    active_token_mask=None,
    gemm_tile="auto",
):
    """Dispatch and combine every valid row without compact-prefix truncation."""
    from rtp_llm.models_py.kernels.ppu.moe.ppu_mxfp4_masked import (
        mxfp4_experts_masked,
        tensor_spans_overlap,
    )

    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("PPU routed output must be FP32 or BF16")
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.shape[0] > max_dispatch_tokens
        or indices.shape != weights.shape
        or x.shape[0] != indices.shape[0]
        or weights.dtype != torch.float32
        or indices.dtype != torch.int64
        or weights.device != x.device
        or indices.device != x.device
    ):
        raise ValueError("Invalid DeepEP LL BF16 tokens / FP32 weights / int64 routes")
    idx, w = pad_topk(indices, weights, active_token_mask)
    idx, w = idx.contiguous(), w.contiguous()
    expert_x, counts, handle, _, _ = buffer.low_latency_dispatch(
        x=x.contiguous(),
        topk_idx=idx,
        num_max_dispatch_tokens_per_rank=max_dispatch_tokens,
        num_experts=num_experts,
        use_fp8=False,
        use_mxfp4=True,
        mxfp4_scale_row_major=False,
        quant_size=32,
        async_finish=False,
        return_recv_hook=False,
    )
    if type(expert_x) is not tuple or len(expert_x) != 2:
        raise RuntimeError("DeepEP LL MXFP4 dispatch must return (data, scale)")
    slot = buffer.get_next_low_latency_combine_buffer(handle)
    direct = not any(
        tensor_spans_overlap(slot, t) for t in (*expert_x, *weight13, *weight2, counts)
    )
    res = mxfp4_experts_masked(
        expert_x,
        weight13,
        weight2,
        counts,
        expected_m=expected_m,
        swiglu_limit=swiglu_limit,
        out=slot if direct else None,
        gemm_tile=gemm_tile,
    )
    if not direct:
        if res.shape != slot.shape:
            raise ValueError("DeepEP combine slot differs from the full expert output")
        slot.copy_(res)
    combined, _, _ = buffer.low_latency_combine(
        x=slot,
        topk_idx=idx,
        topk_weights=w,
        handle=handle,
        zero_copy=True,
        async_finish=False,
        return_recv_hook=False,
    )
    if combined.dtype != torch.bfloat16:
        raise RuntimeError("PPU DeepEP LL combine must return BF16")
    return combined.to(output_dtype)
