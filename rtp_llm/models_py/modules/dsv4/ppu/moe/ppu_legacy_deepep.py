"""Legacy PPU grouped DeepEP execution, composed with common dispatch/combine."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch

from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
    _ceil_expected_rows,
    _eager_swiglu_mxfp4,
    prepare_routed_mxfp4_weights,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.warmup_sync import (
    cuda_graph_warmup_forward_enabled,
)

_DEEPEP_SUPPORTED_TOPK = (2, 4, 8, 16)


def _select_ppu_grouped_fp4_capacity(
    configured_capacity: int,
    num_recv_tokens_per_expert: Sequence[int],
    n_local_experts: int,
) -> int:
    if configured_capacity <= 0 or n_local_experts <= 0:
        raise ValueError("grouped-FP4 capacity and local expert count must be positive")
    align = 128 // math.gcd(128, n_local_experts)
    if configured_capacity % align:
        raise ValueError(
            "DSV4_PPU_GROUPED_FP4_CAPACITY must align n_local_experts*capacity to 128"
        )
    if not num_recv_tokens_per_expert:
        raise ValueError("eager grouped-FP4 requires DeepEP CPU expert counts")
    req = max(int(c) for c in num_recv_tokens_per_expert)
    if req < 0:
        raise ValueError("DeepEP expert token counts must be non-negative")
    sel = max(configured_capacity, req)
    return ((sel + align - 1) // align) * align


def _to_grouped_mxfp4(fp4: torch.Tensor, scale: torch.Tensor, e: int, capacity: int):
    gs = scale.as_strided((e, capacity, scale.size(1)), (capacity, 1, e * capacity))
    return fp4.view(e, capacity, -1), gs.permute(0, 2, 1).contiguous().permute(0, 2, 1)


class PpuLegacyDeepEPStrategy(torch.nn.Module):
    name = "ppu_legacy_deepep_fp4"

    def __init__(self, cfg, *, options):
        super().__init__()
        self.cfg = cfg
        self._grouped_capacity = int(
            options.get("DSV4_PPU_GROUPED_FP4_CAPACITY", "128")
        )

    def setup_weights(self, layer_weights):
        bufs = prepare_routed_mxfp4_weights(self.cfg, layer_weights)
        for name, value in zip(("_ppu_w13", "_ppu_s13", "_ppu_w2", "_ppu_s2"), bufs):
            self.register_buffer(name, value, persistent=False)

    def _compute_local(self, recv_x, recv_weights, recv_indices, counts):
        if recv_x.size(0) == 0:
            return recv_x.new_zeros((0, self.cfg.dim), dtype=torch.float32)
        cap = _select_ppu_grouped_fp4_capacity(
            self._grouped_capacity, counts, self.cfg.n_local_experts
        )
        return self._forward_ppu_grouped_fp4(
            recv_x.contiguous(),
            recv_weights.contiguous(),
            recv_indices.contiguous(),
            cap,
        )

    def _forward_ppu_grouped_fp4(
        self,
        recv_x: torch.Tensor,
        recv_w: torch.Tensor,
        recv_idx: torch.Tensor,
        cap: int,
    ) -> torch.Tensor:
        import deep_gemm

        from rtp_llm.models_py.kernels.ppu.moe.ppu_mxfp4 import downcast_to_mxfp4
        from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
            ep_gather,
            ep_scatter_v2,
            recompute_topk_ids_sum_expert_count,
        )

        cfg, (m, d) = self.cfg, recv_x.shape
        e, inter, total = (
            cfg.n_local_experts,
            cfg.moe_inter_dim,
            cfg.n_local_experts * cap,
        )
        adj, counts = recompute_topk_ids_sum_expert_count(
            recv_idx.to(torch.int64).contiguous(),
            current_expert_start_id=0,
            num_local_experts=e,
        )
        safe = counts.clamp(max=cap).to(torch.int32).contiguous()
        e_start, oidx = recv_x.new_empty(e, dtype=torch.int32), torch.full_like(
            adj, -1, dtype=torch.int64
        )
        sc_x = recv_x.new_zeros((total, d))
        z1, z2 = recv_x.new_zeros((m, d // 128), dtype=torch.float32), recv_x.new_zeros(
            (e, cap, d // 128), dtype=torch.float32
        )
        ep_scatter_v2(
            recv_x,
            z1,
            adj,
            cap,
            e_start,
            sc_x,
            z2,
            oidx,
            scale_ue8m0=False,
            expert_token_counts=None,
        )
        s_fp4, s_sc = downcast_to_mxfp4(sc_x.contiguous())
        gu = recv_x.new_empty((e, cap, 2 * inter), dtype=torch.bfloat16)
        exp_m, gemm = (
            _ceil_expected_rows(cfg.max_tokens_per_rank, cfg),
            deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked,
        )
        gemm(
            _to_grouped_mxfp4(s_fp4, s_sc, e, cap),
            (self._ppu_w13, self._ppu_s13),
            None,
            gu,
            safe,
            exp_m,
        )
        h_fp4, h_sc = _eager_swiglu_mxfp4(
            gu.view(total, 2 * inter), inter, cfg.swiglu_limit
        )
        down = recv_x.new_empty((e, cap, d), dtype=torch.bfloat16)
        gemm(
            _to_grouped_mxfp4(h_fp4, h_sc, e, cap),
            (self._ppu_w2, self._ppu_s2),
            None,
            down,
            safe,
            exp_m,
        )
        out = recv_x.new_empty((m, d), dtype=torch.bfloat16)
        ep_gather(down.view(total, d), adj, recv_w.contiguous(), oidx, out)
        return out.float()

    @staticmethod
    def _pad_topk_for_deepep(
        indices: torch.Tensor, weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_act = indices.size(-1)
        if n_act in _DEEPEP_SUPPORTED_TOPK:
            return indices, weights
        pad_to = next((k for k in _DEEPEP_SUPPORTED_TOPK if k > n_act), None)
        if pad_to is None:
            raise RuntimeError(
                f"n_activated_experts={n_act} exceeds max supported topk"
            )
        sh = (indices.size(0), pad_to - n_act)
        return torch.cat([indices, indices.new_full(sh, -1)], -1), torch.cat(
            [weights, weights.new_zeros(sh)], -1
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *,
        active_token_mask=None,
    ) -> torch.Tensor:
        from rtp_llm.models_py.distributed.deepep_wrapper import (
            DeepEPMode,
            DeepEPWrapper,
        )

        w = DeepEPWrapper._instance
        if w is None:
            raise RuntimeError(
                "DeepEPWrapper not initialised; enable via --use_deepep_moe 1."
            )
        if cuda_graph_warmup_forward_enabled() or (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "PPU Prefill DeepEP requires eager execution; disable CUDA graph for Prefill"
            )
        if active_token_mask is not None:
            m = active_token_mask.unsqueeze(-1)
            indices, weights = torch.where(m, indices, -1), torch.where(m, weights, 0)
        idx_p, w_p = self._pad_topk_for_deepep(indices, weights)
        if w.mode != DeepEPMode.NORMAL:
            raise RuntimeError(
                f"PPU legacy DeepEP strategy requires normal-mode dispatch; got {w.mode}"
            )
        buf = w.buffer
        nr, nrd, ne, is_in, _ = buf.get_dispatch_layout(
            idx_p, self.cfg.n_routed_experts
        )
        rx, ridx, rw, rc, handle, _ = buf.dispatch(
            x,
            None,
            nr,
            nrd,
            is_in,
            ne,
            idx_p,
            w_p,
            expert_alignment=1,
            num_worst_tokens=0,
        )
        y_combined, _, _ = buf.combine(
            self._compute_local(rx, rw, ridx, rc).to(x.dtype), handle
        )
        return y_combined.float()
