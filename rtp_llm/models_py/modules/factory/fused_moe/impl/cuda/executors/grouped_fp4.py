"""Single-rank DeepGEMM FP8-activation x FP4-weight MoE executor.

It routes tokens by expert, runs grouped
``m_grouped_fp8_fp4_gemm_nt_contiguous`` for the
gate/up projection, fuses SiLU+mul+FP8 requant, runs grouped down projection,
then gathers/reduces by router weight.

Supports SM100 (``act_block=128``) and exact SM120 (``act_block=32``). Pass
``moe_strategy=local_loop`` to opt out on SM100.

Forward is the 4-opt prefill path:
  (1) quant input ONCE pre-permute (vs. xtopk on padded buffer)
  (2) Triton ep_scatter (vs. argsort + bincount + cumsum + index_copy chain)
  (3) Fused silu+mul+fp8 quant kernel (vs. clamp + silu + mul + cast + quant)
  (4) Triton ep_gather with router-weight reduce (vs. index_select +
      fp32 [N,topk,D] materialize + sum)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_fp4_gemm_nt,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.kernels.cuda.quant_layouts import (
    FP4_BLOCK,
    FP8_BLOCK,
    prepare_fp4_weight_scale_for_deepgemm,
)
from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
    ep_gather,
    ep_scatter,
    recompute_topk_ids_sum_expert_count,
)
from rtp_llm.models_py.triton_kernels.moe.silu_mul_fp8_quant import (
    silu_mul_fp8_quant_packed,
    silu_mul_fp8_quant_packed_g32,
)
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.models_py.utils.cuda_graph_warmup import (
    stream_is_capturing as _stream_is_capturing,
)
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext
from rtp_llm.models_py.utils.math import align, ceil_div
from rtp_llm.resident_weights import resident_init_tensors

from .fp8_fp4_base import Fp8Fp4ExecutorBase, normalize_moe_w13_gate_up

# ep_scatter requires m_indices.shape[0] % BLOCK_E == 0 (BLOCK_E=128); also
# DeepGEMM contiguous requires per-expert M to be a multiple of the kernel's
# alignment (128). We assert compatibility in setup_weights().
_GROUPED_ALIGNMENT = 128


def _has_fp8_fp4_grouped_kernel(device: Optional[torch.device] = None) -> bool:
    """True iff the grouped FP4 routed-expert path should be used.

    Requires deep_gemm >= 2.4 (ships ``m_grouped_fp8_fp4_gemm_nt_contiguous``
    and dense ``fp8_fp4_gemm_nt``) on SM100 or SM120.
    """
    try:
        import deep_gemm
    except Exception:
        return False
    try:
        _ = deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous
        _ = deep_gemm.get_mk_alignment_for_contiguous_layout
        _ = deep_gemm.fp8_fp4_gemm_nt
        _ = deep_gemm.transform_sf_into_required_layout
    except AttributeError:
        return False
    if not torch.cuda.is_available():
        return False
    cap = (
        torch.cuda.get_device_capability()
        if device is None
        else torch.cuda.get_device_capability(device)
    )
    return cap[0] == 10 or cap == (12, 0)


def has_fp8_fp4_grouped_kernel(
    device: Optional[torch.device] = None,
) -> bool:
    """Public check for DeepGEMM grouped + dense FP8xFP4 MoE support on ``device``."""
    return _has_fp8_fp4_grouped_kernel(device)


class GroupedFp4Executor(Fp8Fp4ExecutorBase):
    @classmethod
    def check_conditions(cls, checker: Any, config) -> None:
        super().check_conditions(checker, config)
        checker.check(config.ep_size == 1)
        checker.check(config.dim % FP8_BLOCK == 0)
        checker.check(config.moe_inter_dim % FP8_BLOCK == 0)
        checker.check(_has_fp8_fp4_grouped_kernel())
        if torch.cuda.is_available() and is_sm120():
            try:
                allow_collective = config.allow_collective_fp8_fp4
            except AttributeError:
                allow_collective = False
            checker.check(bool(allow_collective))
            try:
                phy2log_path = config.phy2log_path
            except AttributeError:
                phy2log_path = None
            if not phy2log_path:
                try:
                    model_config = config.model_config
                except AttributeError:
                    model_config = None
                try:
                    phy2log_path = model_config.phy2log_path
                except AttributeError:
                    phy2log_path = None
            checker.check(not str(phy2log_path or "").strip())

    def setup_weights(self, layer_weights: Dict) -> None:
        """Stack EP-sliced routed-expert tensors into ``[E, ...]`` int8 +
        UE8M0 SF buffers in the layout DeepGEMM's contiguous kernel reads.

        Pops canonical ``W.moe_w{1,2}`` and ``W.moe_s{1,2}`` keys from
        ``layer_weights`` (each shaped ``[E_local, ...]``).

        Memory: pop the framework's stacked tensors so the only references
        kept alive are the repacked grouped buffers below, freeing staging
        buffers immediately via ``torch.cuda.empty_cache()`` so KV-pool sizing
        measures real residual HBM.
        """
        import deep_gemm

        from rtp_llm.utils.model_weight import W

        cfg = self.cfg
        group = (
            f"fp8_fp4.grouped_fp4.routed:v2:e{cfg.physical_expert_num}:d{cfg.dim}"
            f":i{cfg.moe_inter_dim}:w1_{cfg.moe_w1_layout}"
        )
        (
            self._w13,
            self._s13,
            self._w2,
            self._s2,
        ) = resident_init_tensors(
            layer_weights,
            transform_key=group,
            output_names=(
                f"{group}.w13",
                f"{group}.s13",
                f"{group}.w2",
                f"{group}.s2",
            ),
            consumed_names=(W.moe_w1, W.moe_s1, W.moe_w2, W.moe_s2),
            builder=lambda: self._build_weights(layer_weights),
        )
        if self._w13.dtype == torch.uint8:
            self._w13 = self._w13.view(torch.int8)
        if self._w2.dtype == torch.uint8:
            self._w2 = self._w2.view(torch.int8)
        device = self._w13.device if self._w13.is_cuda else None
        self._is_sm120 = bool(torch.cuda.is_available() and is_sm120(device))
        self._act_block = FP4_BLOCK if self._is_sm120 else FP8_BLOCK
        self.preserve_output_dtype = self._is_sm120
        kernel_align = int(deep_gemm.get_mk_alignment_for_contiguous_layout())
        if _GROUPED_ALIGNMENT % kernel_align != 0:
            raise RuntimeError(
                f"DeepGEMM contiguous alignment {kernel_align} must divide "
                f"{_GROUPED_ALIGNMENT}"
            )

    def _build_weights(self, layer_weights: Dict):
        from rtp_llm.utils.model_weight import W

        cfg = self.cfg
        E, D, inter = cfg.physical_expert_num, cfg.dim, cfg.moe_inter_dim
        w13 = layer_weights.pop(W.moe_w1)
        s13_raw = layer_weights.pop(W.moe_s1)
        w13, s13_raw = normalize_moe_w13_gate_up(
            w13,
            s13_raw,
            inter,
            cfg.moe_w1_layout,
        )
        w2 = layer_weights.pop(W.moe_w2)
        s2_raw = layer_weights.pop(W.moe_s2)

        s13 = prepare_fp4_weight_scale_for_deepgemm(s13_raw, 2 * inter, D, E)
        s2 = prepare_fp4_weight_scale_for_deepgemm(s2_raw, D, inter, E)
        del s13_raw, s2_raw

        # Return loader's freed FP4 blocks to CUDA so the KV-cache
        # planner sees the real residual HBM rather than what's
        # cached-but-unused inside PyTorch's allocator.
        torch.cuda.empty_cache()
        return w13, s13, w2, s2

    def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
        return (
            self._w13,
            self._s13,
            self._w2,
            self._s2,
        )

    def dense_gemm_warmup_act_block_size(self) -> int:
        return self._act_block

    def dense_gemm_warmup_weights(self):
        """Expose the two dense fallback GEMMs to model-level JIT warmup."""
        return (
            ("grouped_w13", self._w13, self._s13.transpose(1, 2)),
            ("grouped_w2", self._w2, self._s2.transpose(1, 2)),
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        """4-opt prefill path; returns ``[N, D] fp32``."""
        N, D = x.shape
        E = self.cfg.physical_expert_num
        device = x.device

        if N == 0:
            return torch.zeros(N, D, dtype=torch.float32, device=device)
        if _stream_is_capturing(device):
            if expert_load is not None:
                routed_ids = torch.where(weights != 0, indices, -1)
                _, num_recv = recompute_topk_ids_sum_expert_count(routed_ids, 0, E)
                expert_load.expert_token_counts.add_(num_recv)
            return self._forward_capture_topk(x, weights, indices)
        return self.forward_eager(x, weights, indices, expert_load=expert_load)

    def forward_eager(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *,
        output_rank_count: Optional[int] = None,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        N, D = x.shape
        E = cfg.physical_expert_num
        inter = cfg.moe_inter_dim
        device = x.device
        act_block = self._act_block

        if N == 0:
            return torch.zeros(N, D, dtype=torch.float32, device=device)

        # (1) Quant input ONCE — column-major TMA-aligned UE8M0 packed scale,
        # shape compatible with both ep_scatter input and DeepGEMM contiguous.
        a_fp8, a_scale = sgl_per_token_group_quant_fp8(
            x.contiguous(),
            group_size=act_block,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )

        # Per-expert counts in local index space (== global since ep_size==1).
        # Mask zero-weight routing slots to -1 so they cost no expert compute,
        # never enter EPLB load statistics, and cannot produce 0 * Inf = NaN.
        routed_ids = torch.where(weights != 0, indices, -1)
        adjusted_topk_ids, num_recv = recompute_topk_ids_sum_expert_count(
            routed_ids,
            current_expert_start_id=0,
            num_local_experts=E,
        )
        if expert_load is not None:
            expert_load.expert_token_counts.add_(num_recv)

        # Sum of aligned counts -> all_tokens (CPU sync, ~E ints; same kind of
        # sync the framework's contiguous executor does at deepgemm_hybrid_executor.py:445).
        num_recv_cpu = num_recv.cpu().tolist()
        aligned_counts_list = [align(c, _GROUPED_ALIGNMENT) for c in num_recv_cpu]
        all_tokens = sum(aligned_counts_list)
        if all_tokens == 0:
            return torch.zeros((N, D), dtype=torch.float32, device=device)

        # ep_scatter's kernel_1 builds expert_start_loc as the exclusive cumsum
        # of the counts it receives; pass aligned counts so experts never overlap.
        aligned_counts = torch.tensor(
            aligned_counts_list,
            dtype=torch.int32,
            pin_memory=True,
            device="cpu",
        ).to(device, non_blocking=True)

        # (2) Triton ep_scatter: per-expert padded layout in 1 kernel pair.
        scatter_out = torch.empty(
            (all_tokens, D), dtype=torch.float8_e4m3fn, device=device
        )
        scatter_out_scale = torch.zeros(
            [ceil_div(D // act_block, 4), all_tokens],
            device=device,
            dtype=torch.int,
        ).transpose(0, 1)
        # ep_scatter initializes padding rows of m_indices to a real expert id;
        # ep_gather reads only valid rows via output_index, discarding padding.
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
            scale_ue8m0=True,
            expert_token_counts=None,
            scale_block_size=act_block,
        )
        # Defensive clamp against any -1 leakage (matches framework safety guard).
        m_indices.clamp_(min=0, max=E - 1)
        del a_fp8, a_scale

        # GEMM 1: gate+up
        gate_up = torch.empty(
            all_tokens, 2 * inter, device=device, dtype=torch.bfloat16
        )
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (scatter_out, scatter_out_scale),
            (self._w13, self._s13),
            gate_up,
            m_indices,
            recipe_a=(1, act_block),
            recipe_b=(1, FP4_BLOCK),
        )
        del scatter_out, scatter_out_scale

        # (3) Fused SiLU+clamp+mul + per-token-group FP8 quant + UE8M0 packed scale.
        if act_block == FP4_BLOCK:
            h_fp8, h_scale = silu_mul_fp8_quant_packed_g32(
                gate_up,
                clamp_limit=cfg.swiglu_limit,
            )
        else:
            h_fp8, h_scale = silu_mul_fp8_quant_packed(
                gate_up,
                clamp_limit=cfg.swiglu_limit,
                group_size=act_block,
            )
        del gate_up

        # GEMM 2: down
        down_out = torch.empty(all_tokens, D, device=device, dtype=torch.bfloat16)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (h_fp8, h_scale),
            (self._w2, self._s2),
            down_out,
            m_indices,
            recipe_a=(1, act_block),
            recipe_b=(1, FP4_BLOCK),
        )
        del h_fp8, h_scale

        # (4) Triton ep_gather: accumulate weighted top-k rows directly into
        # [N, D] FP32 without materializing an [N, topk, D] intermediate.
        gather_out = torch.empty((N, D), dtype=torch.float32, device=device)
        ep_gather(
            down_out,
            adjusted_topk_ids,
            weights,
            output_index,
            gather_out,
            output_rank_count=1 if output_rank_count is None else output_rank_count,
        )
        return gather_out

    def _forward_capture_topk(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        N, D = x.shape
        E = cfg.physical_expert_num
        inter = cfg.moe_inter_dim
        K = indices.size(1)
        device = x.device
        act_block = self._act_block
        s13_dense_t = self._s13.transpose(1, 2)
        s2_dense_t = self._s2.transpose(1, 2)

        x_2d = x.reshape(N, D).contiguous()
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)

        y = torch.empty((N, D), dtype=torch.float32, device=device)
        y.zero_()
        for n in range(N):
            x_n = x_2d[n : n + 1].contiguous()
            x_fp8, x_scale = sgl_per_token_group_quant_fp8(
                x_n,
                group_size=act_block,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            for k in range(K):
                eid_t = indices[n, k : k + 1]
                raw_w = weights[n, k : k + 1, None]
                valid = (eid_t >= 0) & (eid_t < E) & (raw_w.squeeze(-1) != 0)
                safe_eid = eid_t.clamp(min=0, max=E - 1)

                w13 = torch.index_select(self._w13, 0, safe_eid).squeeze(0)
                s13 = (
                    torch.index_select(s13_dense_t, 0, safe_eid)
                    .squeeze(0)
                    .transpose(0, 1)
                )
                gate_up = torch.empty(1, 2 * inter, device=device, dtype=torch.bfloat16)
                fp8_fp4_gemm_nt(
                    (x_fp8, x_scale),
                    (w13, s13),
                    gate_up,
                    recipe_a=(1, act_block),
                    recipe_b=(1, FP4_BLOCK),
                )

                if act_block == FP4_BLOCK:
                    h_fp8, h_scale = silu_mul_fp8_quant_packed_g32(
                        gate_up,
                        clamp_limit=cfg.swiglu_limit,
                    )
                else:
                    h_fp8, h_scale = silu_mul_fp8_quant_packed(
                        gate_up,
                        clamp_limit=cfg.swiglu_limit,
                        group_size=act_block,
                    )
                w2 = torch.index_select(self._w2, 0, safe_eid).squeeze(0)
                s2 = (
                    torch.index_select(s2_dense_t, 0, safe_eid)
                    .squeeze(0)
                    .transpose(0, 1)
                )
                down_out = torch.empty(1, D, device=device, dtype=torch.bfloat16)
                fp8_fp4_gemm_nt(
                    (h_fp8, h_scale),
                    (w2, s2),
                    down_out,
                    recipe_a=(1, act_block),
                    recipe_b=(1, FP4_BLOCK),
                )
                y[n : n + 1].add_(
                    torch.where(
                        valid.unsqueeze(-1), down_out.float() * raw_w.float(), 0.0
                    )
                )

        return y
