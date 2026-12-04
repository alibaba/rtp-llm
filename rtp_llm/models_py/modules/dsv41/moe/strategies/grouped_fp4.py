"""GroupedFP4Strategy: single-card DeepGEMM FP8-act x FP4-weight MoE.

This mirrors vLLM's DeepSeek-V4 ``DeepGemmFP4Experts`` backend: route tokens
by expert, run grouped ``m_grouped_fp8_fp4_gemm_nt_contiguous`` for the
gate/up projection, fuse SiLU+mul+FP8 requant, run grouped down projection,
then gather/reduce by router weight.

Single-card + DeepGEMM ≥ 2.4 + SM100 selects this path by default. Set
``DSV4_USE_GROUPED_FP4=0`` or ``DSV4_MOE_STRATEGY=local_loop`` to opt out.

Forward is the 4-opt prefill path:
  (1) quant input ONCE pre-permute (vs. ×topk on padded buffer)
  (2) Triton ep_scatter (vs. argsort + bincount + cumsum + index_copy chain)
  (3) Fused silu+mul+fp8 quant kernel (vs. clamp + silu + mul + cast + quant)
  (4) Triton ep_gather with router-weight reduce (vs. index_select +
      fp32 [N,topk,D] materialize + sum)
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_fp4_gemm_nt,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
    ep_gather,
    ep_scatter,
    recompute_topk_ids_sum_expert_count,
)
from rtp_llm.models_py.utils.math import align, ceil_div

from ...quant_layouts import FP4_BLOCK, FP8_BLOCK, prepare_fp4_weight_scale_for_deepgemm
from .._silu_mul_fp8_quant_triton import silu_mul_fp8_quant_packed
from .base import MoeCfg, RoutedExpertsStrategy, register_strategy

_GROUPED_ALIGNMENT = 128


def _has_fp8_fp4_grouped_kernel() -> bool:
    """True iff the grouped FP4 routed-expert path should be used.

    Requires deep_gemm ≥ 2.4 (ships ``m_grouped_fp8_fp4_gemm_nt_contiguous``)
    and an SM100 device.

    ``DSV4_USE_GROUPED_FP4`` semantics:
      - unset / "auto": enable when the runtime supports the vLLM-style
        DeepGEMM FP8xFP4 backend.
      - "0": disable and fall back to LocalLoopStrategy.
      - "1": request this strategy, but still require the kernel/device probe
        to pass.
    """
    flag = os.environ.get("DSV4_USE_GROUPED_FP4", "auto").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    try:
        import deep_gemm
    except Exception:
        return False
    try:
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous
        deep_gemm.get_mk_alignment_for_contiguous_layout
    except AttributeError:
        return False
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    return cap[0] == 10


@register_strategy
class GroupedFP4Strategy(RoutedExpertsStrategy):
    name = "grouped_fp4"

    @classmethod
    def can_handle(cls, cfg: MoeCfg) -> bool:
        return (
            cfg.ep_size == 1
            and cfg.dim % FP8_BLOCK == 0
            and (cfg.moe_inter_dim % FP8_BLOCK == 0)
            and _has_fp8_fp4_grouped_kernel()
        )

    def setup_weights(self, layer_weights: Dict):
        from rtp_llm.resident_weights import resident_init_tensors
        from rtp_llm.utils.model_weight import W

        names = ("_w13", "_s13", "_w2", "_s2", "_s13_dense_t", "_s2_dense_t")
        key = f"dsv41.grouped_fp4.v1:{self.cfg}"

        def build():
            self._build_weights(layer_weights)
            return (
                self._w13,
                self._s13,
                self._w2,
                self._s2,
                self._s13_dense_t,
                self._s2_dense_t,
            )

        values = resident_init_tensors(
            layer_weights,
            transform_key=key,
            output_names=tuple(f"{key}.{name}" for name in names),
            consumed_names=(
                W.v4_routed_w1_w,
                W.v4_routed_w1_s,
                W.v4_routed_w2_w,
                W.v4_routed_w2_s,
                W.v4_routed_w3_w,
                W.v4_routed_w3_s,
            ),
            builder=build,
        )
        (
            self._w13,
            self._s13,
            self._w2,
            self._s2,
            self._s13_dense_t,
            self._s2_dense_t,
        ) = values

    def _build_weights(self, layer_weights: Dict) -> None:
        """Stack EP-sliced routed-expert tensors into ``[E, ...]`` int8 +
        UE8M0 SF buffers in the layout DeepGEMM's contiguous kernel reads.

        Pops keys: ``W.v4_routed_w{1,2,3}_{w,s}`` from ``layer_weights``
        (each shaped ``[E_local, ...]``).

        Memory: pop the framework's stacked tensors so the only references
        kept alive are the repacked grouped buffers below, then bulk-copy
        in one `[:, :inter].copy_(stacked)` shot per slice (vs the legacy
        per-expert loop) — same allocation footprint, simpler code path.
        ``torch.cuda.empty_cache()`` after the copies returns the freed
        FP4 blocks to the CUDA driver so they don't sit in PyTorch's
        caching allocator while KV-pool sizing measures available HBM.
        """
        from rtp_llm.utils.model_weight import W

        cfg = self.cfg
        E, D, inter = (cfg.physical_expert_num, cfg.dim, cfg.moe_inter_dim)
        stacked_w1_w = layer_weights.pop(W.v4_routed_w1_w)
        stacked_w1_s = layer_weights.pop(W.v4_routed_w1_s)
        stacked_w2_w = layer_weights.pop(W.v4_routed_w2_w)
        stacked_w2_s = layer_weights.pop(W.v4_routed_w2_s)
        stacked_w3_w = layer_weights.pop(W.v4_routed_w3_w)
        stacked_w3_s = layer_weights.pop(W.v4_routed_w3_s)
        device = stacked_w1_w.device
        self._w13 = torch.empty((E, 2 * inter, D // 2), dtype=torch.int8, device=device)
        self._w2 = torch.empty((E, D, inter // 2), dtype=torch.int8, device=device)
        s13_raw = torch.empty(
            (E, 2 * inter, D // FP4_BLOCK), dtype=torch.float8_e8m0fnu, device=device
        )
        s2_raw = torch.empty(
            (E, D, inter // FP4_BLOCK), dtype=torch.float8_e8m0fnu, device=device
        )
        self._w13[:, :inter].copy_(stacked_w1_w)
        s13_raw[:, :inter].copy_(stacked_w1_s)
        self._w13[:, inter:].copy_(stacked_w3_w)
        s13_raw[:, inter:].copy_(stacked_w3_s)
        self._w2.copy_(stacked_w2_w)
        s2_raw.copy_(stacked_w2_s)
        del stacked_w1_w, stacked_w1_s, stacked_w2_w, stacked_w2_s
        del stacked_w3_w, stacked_w3_s
        self._s13 = prepare_fp4_weight_scale_for_deepgemm(s13_raw, 2 * inter, D, E)
        self._s2 = prepare_fp4_weight_scale_for_deepgemm(s2_raw, D, inter, E)
        s13_dense = prepare_fp4_weight_scale_for_deepgemm(
            s13_raw.reshape(E * 2 * inter, D // FP4_BLOCK), E * 2 * inter, D
        )
        self._s13_dense_t = s13_dense.as_strided(
            (E, s13_dense.size(1), 2 * inter), (2 * inter, E * 2 * inter, 1)
        )
        s2_dense = prepare_fp4_weight_scale_for_deepgemm(
            s2_raw.reshape(E * D, inter // FP4_BLOCK), E * D, inter
        )
        self._s2_dense_t = s2_dense.as_strided((E, s2_dense.size(1), D), (D, E * D, 1))
        del s13_raw, s2_raw
        torch.cuda.empty_cache()

    def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
        return (
            self._w13,
            self._s13,
            self._w2,
            self._s2,
            self._s13_dense_t,
            self._s2_dense_t,
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        expert_load=None,
        eplb_layer=None,
    ) -> torch.Tensor:
        """4-opt prefill path; returns ``[N, D] fp32``.

        Args:
          x: ``[N, D]`` BF16 flattened tokens (post-MoE-gate activation).
          weights: ``[N, topk]`` FP32 router weights.
          indices: ``[N, topk]`` int64 expert IDs.

        Returns:
          y: ``[N, D]`` float32 sum over (token, top-k) of
             ``weight * expert[idx](x)``.
        """
        cfg = self.cfg
        self.finalize_routing(indices, weights, eplb_layer)
        if expert_load is not None:
            expert_load.record_ids(indices)
        N, D = x.shape
        E = cfg.physical_expert_num
        inter = cfg.moe_inter_dim
        device = x.device
        if N == 0:
            return torch.zeros(N, D, dtype=torch.float32, device=device)
        if torch.cuda.is_current_stream_capturing():
            return self._forward_capture_topk(x, weights, indices)
        a_fp8, a_scale = sgl_per_token_group_quant_fp8(
            x.contiguous(),
            group_size=FP8_BLOCK,
            eps=0.0001,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        adjusted_topk_ids, num_recv = recompute_topk_ids_sum_expert_count(
            indices, current_expert_start_id=0, num_local_experts=E
        )
        num_recv_cpu = num_recv.cpu().tolist()
        aligned_counts_list = [align(c, _GROUPED_ALIGNMENT) for c in num_recv_cpu]
        all_tokens = sum(aligned_counts_list)
        if all_tokens == 0:
            return torch.zeros((N, D), dtype=torch.float32, device=device)
        aligned_counts = torch.tensor(
            aligned_counts_list, dtype=torch.int32, pin_memory=True, device="cpu"
        ).to(device, non_blocking=True)
        scatter_out = torch.empty(
            (all_tokens, D), dtype=torch.float8_e4m3fn, device=device
        )
        scatter_out_scale = torch.zeros(
            [ceil_div(D // FP8_BLOCK, 4), all_tokens], device=device, dtype=torch.int
        ).transpose(0, 1)
        m_indices = torch.empty(all_tokens, dtype=torch.int32, device=device)
        output_index = torch.empty_like(adjusted_topk_ids)
        expert_start_loc = torch.empty_like(aligned_counts)
        ep_scatter(
            a_fp8,
            a_scale,
            adjusted_topk_ids,
            aligned_counts,
            expert_start_loc,
            scatter_out,
            scatter_out_scale,
            m_indices,
            output_index,
            expert_token_counts=None,
            scale_ue8m0=True,
        )
        m_indices.clamp_(min=0, max=E - 1)
        del a_fp8, a_scale
        gate_up = torch.empty(
            all_tokens, 2 * inter, device=device, dtype=torch.bfloat16
        )
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (scatter_out, scatter_out_scale),
            (self._w13, self._s13),
            gate_up,
            m_indices,
            recipe_a=(1, FP8_BLOCK),
            recipe_b=(1, FP4_BLOCK),
        )
        del scatter_out, scatter_out_scale
        h_fp8, h_scale = silu_mul_fp8_quant_packed(
            gate_up, clamp_limit=cfg.swiglu_limit, group_size=FP8_BLOCK
        )
        del gate_up
        down_out = torch.empty(all_tokens, D, device=device, dtype=torch.bfloat16)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (h_fp8, h_scale),
            (self._w2, self._s2),
            down_out,
            m_indices,
            recipe_a=(1, FP8_BLOCK),
            recipe_b=(1, FP4_BLOCK),
        )
        del h_fp8, h_scale
        gather_out = torch.empty((N, D), dtype=torch.bfloat16, device=device)
        ep_gather(down_out, adjusted_topk_ids, weights, output_index, gather_out)
        return gather_out.float()

    def _forward_capture_topk(
        self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        cfg = self.cfg
        N, D = x.shape
        inter = cfg.moe_inter_dim
        K = indices.size(1)
        device = x.device
        x_2d = x.reshape(N, D).contiguous()
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        y = torch.empty((N, D), dtype=torch.float32, device=device)
        y.zero_()
        for n in range(N):
            x_n = x_2d[n : n + 1].contiguous()
            x_fp8, x_scale = sgl_per_token_group_quant_fp8(
                x_n,
                group_size=FP8_BLOCK,
                eps=0.0001,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            for k in range(K):
                eid_t = indices[n, k : k + 1]
                router_w = weights[n, k : k + 1, None]
                w13 = torch.index_select(self._w13, 0, eid_t).squeeze(0)
                s13 = (
                    torch.index_select(self._s13_dense_t, 0, eid_t)
                    .squeeze(0)
                    .transpose(0, 1)
                )
                gate_up = torch.empty(1, 2 * inter, device=device, dtype=torch.bfloat16)
                fp8_fp4_gemm_nt(
                    (x_fp8, x_scale),
                    (w13, s13),
                    gate_up,
                    recipe_a=(1, FP8_BLOCK),
                    recipe_b=(1, FP4_BLOCK),
                )
                h_fp8, h_scale = silu_mul_fp8_quant_packed(
                    gate_up, clamp_limit=cfg.swiglu_limit, group_size=FP8_BLOCK
                )
                w2 = torch.index_select(self._w2, 0, eid_t).squeeze(0)
                s2 = (
                    torch.index_select(self._s2_dense_t, 0, eid_t)
                    .squeeze(0)
                    .transpose(0, 1)
                )
                down_out = torch.empty(1, D, device=device, dtype=torch.bfloat16)
                fp8_fp4_gemm_nt(
                    (h_fp8, h_scale),
                    (w2, s2),
                    down_out,
                    recipe_a=(1, FP8_BLOCK),
                    recipe_b=(1, FP4_BLOCK),
                )
                y[n : n + 1].add_(down_out.float() * router_w)
        return y
