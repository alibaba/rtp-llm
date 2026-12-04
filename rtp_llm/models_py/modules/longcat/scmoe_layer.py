"""LongCat-2.5 ScMoE layer and dual-lane decoder block."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    all_reduce,
    all_reduce_residual_rmsnorm,
    get_nvlink_comm,
    reduce_scatter,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.factory import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    ExpertForwardPayload,
    ExpertTokensMetadata,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import (
    ExecutorType,
    RouterType,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor import (
    DeepGemmHybridExecutor,
    _is_cuda_graph_warmup_or_capture,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.triton_fused_executor import (
    TritonFusedMoeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver import (
    MoeConfigResolver,
)
from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
from rtp_llm.models_py.modules.longcat._router_zero_expert_triton import (
    fused_add_rmsnorm,
    fused_longcat_router,
    fused_longcat_router_from_pair,
    fused_router_linear_fp32,
    fused_scmoe_3way_add,
    fused_scmoe_3way_add_rmsnorm,
    fused_zero_expert_residual,
)
from rtp_llm.models_py.modules.longcat.mla_attention import LongCatMlaAttention
from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
    recompute_topk_ids_sum_expert_count,
)
from rtp_llm.models_py.utils.arch import get_sm
from rtp_llm.models_py.utils.math import align
from rtp_llm.ops import HWKernelConfig, MoeConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, trt_fp8_quantize_128
from rtp_llm.utils.model_weight import W


class _DpEpRouterStub:
    """Non-Module router descriptor exposing Pure-DP metadata without cycles."""

    tp_collective_size = 1
    MAX_SUPPORTED_TOPK = 0
    max_dispatch_tokens_per_rank = 0

    @staticmethod
    def router_type() -> RouterType:
        return RouterType.PURE_TP


class LongCatDpEpFusedMoe(nn.Module):
    """NVLink ``Group.STAGE`` DP+EP MoE dispatcher/executor without DeepEP LL IBGDA.

    Uses packed single-collective ``all_gather(Group.STAGE)`` and 1-shot NVLink
    Push ``all_reduce`` (or ``reduce_scatter`` fallback), with fixed per-rank
    token padding during CUDA Graph capture/warmup so asymmetric DP batch
    buckets replay safely across ranks.
    """

    _PREFILL_CHUNK_TOKENS = 8192

    def __init__(
        self,
        moe_adapter: MoEConfigAdapter,
        weights: Dict[str, torch.Tensor],
    ) -> None:
        super().__init__()
        self.dp_size = int(moe_adapter.dp_size)
        self.dp_rank = int(moe_adapter.dp_rank)
        self.ep_size = int(moe_adapter.ep_size)
        self.ep_rank = int(moe_adapter.ep_rank)
        self.top_k = int(moe_adapter.moe_k)
        self._dp_capture_pad_tokens: int = 0
        self._synced_t_pad: Optional[int] = None
        q_method = MoeConfigResolver().get_quant_method(moe_adapter)
        if q_method is None and moe_adapter.quant_config is not None:
            q_method = moe_adapter.quant_config.get_method()
        self.is_fp8 = q_method == "FP8_PER_BLOCK" or (
            (W.moe_s1 in weights and weights[W.moe_s1] is not None)
            and W.moe_w1 in weights
            and weights[W.moe_w1].dtype == torch.float8_e4m3fn
        )
        self._fp8_executor: Optional[DeepGemmHybridExecutor] = None
        self._bf16_executor: Optional[TritonFusedMoeExecutor] = None
        if self.is_fp8:
            quant_cfg = FusedMoEQuantConfig(
                quant_dtype=torch.float8_e4m3fn,
                block_shape=[128, 128],
            )
            self._fp8_executor = DeepGemmHybridExecutor(moe_adapter, quant_cfg, weights)
            self.executor: nn.Module = self._fp8_executor
        else:
            quant_cfg = FusedMoEQuantConfig()
            self._bf16_executor = TritonFusedMoeExecutor(
                moe_adapter, quant_cfg, weights
            )
            self.executor = self._bf16_executor
        self.fused_experts = self.executor
        self.router = _DpEpRouterStub()

    @property
    def topk_ids_dtype(self) -> torch.dtype:
        return torch.int64 if self.is_fp8 else torch.int32

    def _packed_all_gather(
        self, tensors: list[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """Pack multiple dim-0 aligned tensors into one ``Group.STAGE`` all_gather."""
        slices_u8: list[torch.Tensor] = []
        layout: list[tuple[int, int, torch.dtype, tuple[int, ...]]] = []
        byte_off = 0
        for t in tensors:
            if not t.is_contiguous() or (t.ndim > 1 and t.stride(-1) != 1):
                t_c = torch.empty(t.shape, dtype=t.dtype, device=t.device)
                t_c.copy_(t)
            else:
                t_c = t
            rows = int(t_c.shape[0])
            row_elems = 1
            for dim_sz in t_c.shape[1:]:
                row_elems *= int(dim_sz)
            raw_bytes = row_elems * t_c.element_size()
            aligned_bytes = align(raw_bytes, 16)
            u8 = t_c.view(torch.uint8).reshape(rows, raw_bytes)
            if aligned_bytes > raw_bytes:
                u8 = F.pad(u8, (0, aligned_bytes - raw_bytes), value=0)
            slices_u8.append(u8)
            layout.append((byte_off, raw_bytes, t_c.dtype, tuple(t_c.shape[1:])))
            byte_off += aligned_bytes

        packed = torch.cat(slices_u8, dim=1) if len(slices_u8) > 1 else slices_u8[0]
        gathered = all_gather(packed, group=Group.STAGE)
        total_rows = int(gathered.shape[0])
        out: list[torch.Tensor] = []
        for off, raw_b, orig_dtype, tail_shape in layout:
            sub = gathered[:, off : off + raw_b].contiguous()
            out.append(sub.view(orig_dtype).reshape(total_rows, *tail_shape))
        return tuple(out)

    def _forward_chunk(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        t_pad: int,
        capturing_or_warmup: bool,
        activation: str = "SiGLU",
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        n_r = int(hidden_states.shape[0])

        if n_r < t_pad:
            pad_n = t_pad - n_r
            h_pad = F.pad(hidden_states, (0, 0, 0, pad_n), value=0)
            w_pad = F.pad(topk_weights, (0, 0, 0, pad_n), value=0)
            ids_pad = F.pad(topk_ids, (0, 0, 0, pad_n), value=-1)
        else:
            h_pad = hidden_states
            w_pad = topk_weights
            ids_pad = topk_ids

        if self.is_fp8:
            assert self._fp8_executor is not None
            fp8_executor = self._fp8_executor
            if is_deep_gemm_e8m0_used():
                h_fp8, h_scale = sgl_per_token_group_quant_fp8(
                    h_pad.contiguous(),
                    group_size=128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
            else:
                h_fp8, h_scale = trt_fp8_quantize_128(h_pad.contiguous(), False)
            h_all, scale_all, w_all, ids_all = self._packed_all_gather(
                [h_fp8, h_scale, w_pad, ids_pad]
            )
            adjusted_topk_ids, num_recv_tokens = recompute_topk_ids_sum_expert_count(
                ids_all,
                fp8_executor.start_expert_id,
                fp8_executor.num_experts_per_partition,
            )
            total_tokens = int(h_all.shape[0])
            use_masked = capturing_or_warmup or total_tokens <= 256
            num_recv_cpu = None
            if not use_masked:
                num_recv_cpu = num_recv_tokens.cpu().tolist()
            payload = ExpertForwardPayload(
                expert_x=h_all,
                expert_x_origin_dtype=dtype,
                expert_x_scale=scale_all,
                expert_tokens_meta=ExpertTokensMetadata(
                    expert_num_tokens=num_recv_tokens,
                    expert_num_tokens_cpu=num_recv_cpu,
                ),
                expert_topk_ids=adjusted_topk_ids,
                expert_topk_weights=w_all,
            )
            if use_masked:
                partial_out = fp8_executor.execute_masked(
                    payload, activation, None, None, False, None, None
                ).fused_expert_output
            else:
                saved_cg = fp8_executor.enable_cuda_graph
                fp8_executor.enable_cuda_graph = False
                try:
                    partial_out = fp8_executor.execute_contiguous(
                        payload, activation, None, None, False, None, None
                    ).fused_expert_output
                finally:
                    fp8_executor.enable_cuda_graph = saved_cg
        else:
            assert self._bf16_executor is not None
            h_all, w_all, ids_all = self._packed_all_gather([h_pad, w_pad, ids_pad])
            payload = ExpertForwardPayload(
                expert_x=h_all.contiguous(),
                expert_x_origin_dtype=dtype,
                expert_topk_ids=ids_all.contiguous(),
                expert_topk_weights=w_all.contiguous(),
            )
            partial_out = self._bf16_executor.execute(
                payload, activation, None, None, False, None
            ).fused_expert_output

        assert partial_out is not None
        partial_out = partial_out.contiguous()
        nvlink_comm = get_nvlink_comm(Group.STAGE)
        if (
            nvlink_comm is not None
            and partial_out.is_cuda
            and nvlink_comm.can_all_reduce(partial_out)
            and partial_out.numel() * partial_out.element_size()
            <= nvlink_comm.one_shot_threshold_bytes
        ):
            reduced = all_reduce(partial_out, group=Group.STAGE, inplace=True)
            start = int(nvlink_comm.rank) * t_pad
            return reduced[start : start + n_r].contiguous()
        reduced_local = reduce_scatter(partial_out, group=Group.STAGE)
        return reduced_local[:n_r].contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: str = "SiGLU",
    ) -> torch.Tensor:
        device, dtype, K, n_r = (
            hidden_states.device,
            hidden_states.dtype,
            int(hidden_states.shape[-1]),
            int(hidden_states.shape[0]),
        )
        synced_t_pad = self._synced_t_pad
        self._synced_t_pad = None
        capturing_or_warmup = _is_cuda_graph_warmup_or_capture()

        if capturing_or_warmup:
            t_pad = max(n_r, self._dp_capture_pad_tokens)
            if t_pad == 0:
                return torch.empty((0, K), device=device, dtype=dtype)
        else:
            if synced_t_pad is not None:
                t_pad = int(synced_t_pad)
            else:
                t_pad = int(
                    all_gather(
                        torch.tensor([n_r], device=device, dtype=torch.int64),
                        group=Group.STAGE,
                    )
                    .max()
                    .item()
                )
            if t_pad == 0:
                return torch.empty((0, K), device=device, dtype=dtype)
            if n_r > t_pad:
                t_pad = n_r

        if not capturing_or_warmup and t_pad > self._PREFILL_CHUNK_TOKENS:
            out = torch.empty((n_r, K), device=device, dtype=dtype)
            for start in range(0, t_pad, self._PREFILL_CHUNK_TOKENS):
                chunk_pad = min(self._PREFILL_CHUNK_TOKENS, t_pad - start)
                if start < n_r:
                    end = min(start + chunk_pad, n_r)
                    h_c = hidden_states[start:end]
                    w_c = topk_weights[start:end]
                    ids_c = topk_ids[start:end]
                else:
                    end = start
                    h_c = hidden_states[:0]
                    w_c = topk_weights[:0]
                    ids_c = topk_ids[:0]
                c_out = self._forward_chunk(
                    h_c,
                    w_c,
                    ids_c,
                    t_pad=chunk_pad,
                    capturing_or_warmup=False,
                    activation=activation,
                )
                if start < n_r:
                    out[start:end].copy_(c_out)
            return out
        return self._forward_chunk(
            hidden_states,
            topk_weights,
            topk_ids,
            t_pad=t_pad,
            capturing_or_warmup=capturing_or_warmup,
            activation=activation,
        )


def compute_moe_chunk_cap(k_dim: int, topk_width: int, ll_max_tokens: int) -> int:
    """Compute unified MoE chunk cap preventing int32 fused-MoE offset overflow."""
    int32_safe_cap = max(
        1, (2**31 - 1) // 10 * 8 // max(1, int(topk_width) * max(1, int(k_dim)))
    )
    return (
        int32_safe_cap
        if int(ll_max_tokens) <= 0
        else min(int(ll_max_tokens), int32_safe_cap)
    )


class LongCatScMoE(nn.Module):
    """LongCat-2.5 MoE block with unsliced routed+zero router and identity zero experts."""

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        moe_config: MoeConfig,
        enable_cuda_graph: bool = False,
    ):
        super().__init__()
        extra = config.longcat_extra_config or {}
        self.top_k, self.n_routed_experts = int(config.moe_k), int(config.expert_num)
        self.zero_expert_num = int(
            extra["zero_expert_num"] if "zero_expert_num" in extra else 0
        )
        self.zero_expert_type = str(
            extra["zero_expert_type"] if "zero_expert_type" in extra else "identity"
        )
        self.routed_scaling_factor = float(config.routed_scaling_factor)

        gate_w = weights[W.moe_gate]
        self.gate_weight_t = (
            gate_w.T.float() if gate_w.dtype != torch.float32 else gate_w.T
        ).contiguous()
        self._gate_w01_src_ver = (
            0 if self.gate_weight_t.is_inference() else int(self.gate_weight_t._version)
        )
        if self.gate_weight_t.dtype == torch.float32 and self.gate_weight_t.dim() == 2:
            w0 = self.gate_weight_t.to(torch.bfloat16)
            w1 = (self.gate_weight_t - w0.float()).to(torch.bfloat16)
            w01_t = torch.cat([w0, w1], dim=0).t().contiguous()
        else:
            w01_t = None
        self.register_buffer("_gate_w01_t", w01_t, persistent=False)
        self._mm_out_fp32_ok: Optional[bool] = None
        bias = (
            weights[W.e_score_correction_b]
            if W.e_score_correction_b in weights
            else None
        )
        self.e_score_correction_bias = (
            bias.float().contiguous()
            if (bias is not None and bias.dtype != torch.float32)
            else bias
        )

        moe_adapter = MoEConfigAdapter(
            model_config=config,
            parallelism_config=parallelism_config,
            moe_config=moe_config,
            quant_config=config.quant_config,
            enable_cuda_graph=enable_cuda_graph,
        )
        if (
            moe_adapter.moe_strategy == "auto"
            and moe_adapter.moe_quant_method == "FP8_PER_BLOCK"
        ):
            resolver = MoeConfigResolver()
            if (
                parallelism_config.dp_size == 1
                and resolver.is_cp_equal_ep(moe_adapter)
                and parallelism_config.ep_size > 1
                and parallelism_config.prefill_cp_config.is_enabled()
                and resolver.use_all_gather(moe_adapter)
            ):
                moe_adapter.moe_strategy = "fp8_per_block_pure_cp"
            elif (
                enable_cuda_graph
                and torch.cuda.is_available()
                and get_sm()[0] != 12
                and (
                    resolver.is_single_gpu(moe_adapter)
                    or resolver.is_tp_equal_ep(moe_adapter)
                )
                and resolver.use_all_gather(moe_adapter)
            ):
                moe_adapter.moe_strategy = "fp8_per_block_no_dp_masked"

        is_dp_equal_ep = (
            int(parallelism_config.dp_size) > 1
            and int(parallelism_config.tp_size) == 1
            and int(parallelism_config.ep_size) == int(parallelism_config.dp_size)
            and not bool(moe_config.use_deepep_low_latency)
            and moe_adapter.moe_strategy
            in ("auto", "fp8_per_block_pure_dp", "no_quant_pure_dp")
        )
        self._dp_ep_moe: Optional[LongCatDpEpFusedMoe] = None
        if is_dp_equal_ep:
            self._dp_ep_moe = LongCatDpEpFusedMoe(moe_adapter, weights)
            self.fused_moe: nn.Module = self._dp_ep_moe
        else:
            self.fused_moe = FusedMoeFactory().create_fused_moe(moe_adapter, weights)
        uses_masked_executor = (
            not is_dp_equal_ep
            and self.fused_moe.fused_experts.executor_type()
            == ExecutorType.DEEPGEMM_MASKED
        )
        self.zero_id_sentinel = (
            -1 if (parallelism_config.ep_size > 1 or uses_masked_executor) else 0
        )
        self.ep_size = int(parallelism_config.ep_size)
        self.tp_collective_size = int(self.fused_moe.router.tp_collective_size)
        self._pad_topk_to = 0
        if (
            self.fused_moe.router.router_type() == RouterType.DEEPEP_NORMAL
            and self.top_k not in (2, 4, 8, 16)
        ):
            target_k = next((k for k in (2, 4, 8, 16) if k > self.top_k), self.top_k)
            if target_k > self.top_k:
                self._pad_topk_to = target_k
        effective_topk = self._pad_topk_to if self._pad_topk_to > 0 else self.top_k
        max_router_topk = int(self.fused_moe.router.MAX_SUPPORTED_TOPK or 0)
        if (
            self.fused_moe.router.router_type() == RouterType.DEEPEP_LOW_LATENCY
            and max_router_topk > 0
            and effective_topk > max_router_topk
        ):
            num_k_chunks = (effective_topk + max_router_topk - 1) // max_router_topk
            chunk_k = (effective_topk + num_k_chunks - 1) // num_k_chunks
            self._topk_slices: tuple[tuple[int, int], ...] = tuple(
                (s, min(s + chunk_k, effective_topk))
                for s in range(0, effective_topk, chunk_k)
            )
        else:
            self._topk_slices = ((0, effective_topk),)
        if is_dp_equal_ep:
            self.ll_max_tokens = max(
                512, min(4096, 8192 // max(1, int(parallelism_config.dp_size)))
            )
        else:
            max_per_rank = int(self.fused_moe.router.max_dispatch_tokens_per_rank or 0)
            self.ll_max_tokens = (
                max_per_rank * max(1, int(parallelism_config.tp_size))
                if max_per_rank > 0
                else 0
            )

    def set_dp_capture_pad_tokens(self, pad_tokens: int) -> None:
        if self._dp_ep_moe is not None:
            self._dp_ep_moe._dp_capture_pad_tokens = int(pad_tokens)

    def chunk_cap(self, k_dim: int) -> int:
        topk_width = (
            int(self._pad_topk_to) if self._pad_topk_to > 0 else int(self.top_k)
        )
        return compute_moe_chunk_cap(k_dim, topk_width, self.ll_max_tokens)

    def _run_fused_moe_sliced(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if len(self._topk_slices) == 1:
            return self.fused_moe(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation="SiGLU",
            )
        acc: Optional[torch.Tensor] = None
        for ks, ke in self._topk_slices:
            part = self.fused_moe(
                hidden_states=hidden_states,
                topk_weights=topk_weights[:, ks:ke].contiguous(),
                topk_ids=topk_ids[:, ks:ke].contiguous(),
                activation="SiGLU",
            )
            acc = part.clone() if acc is None else (acc + part)
        assert acc is not None
        return acc

    def forward(
        self,
        hidden_states: torch.Tensor,
        moe_token_chunks: int = 1,
        *,
        return_zero_scale: bool = False,
        synced_max_tokens: Optional[int] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Optional[torch.Tensor]]:
        n_tok = int(hidden_states.shape[0])
        if n_tok == 0:
            if self.ep_size <= 1 and self.tp_collective_size <= 1:
                empty_out = torch.empty_like(hidden_states)
                return (empty_out, None) if return_zero_scale else empty_out
            eff_k = self._pad_topk_to if self._pad_topk_to > 0 else self.top_k
            topk_weights = torch.empty(
                (0, eff_k), dtype=torch.float32, device=hidden_states.device
            )
            topk_ids = torch.empty(
                (0, eff_k),
                dtype=self.fused_moe.topk_ids_dtype,
                device=hidden_states.device,
            )
            zero_scale: Optional[torch.Tensor] = None
        else:
            use_pair_mm = (
                self._mm_out_fp32_ok is not False
                and self._gate_w01_t is not None
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.dim() == 2
                and self._gate_w01_t.device == hidden_states.device
                and (
                    self.gate_weight_t.is_inference()
                    or self.gate_weight_t._version == self._gate_w01_src_ver
                )
            )
            if use_pair_mm:
                assert self._gate_w01_t is not None
                try:
                    logits_pair = torch.mm(
                        hidden_states, self._gate_w01_t, out_dtype=torch.float32
                    )
                    self._mm_out_fp32_ok = True
                except (TypeError, RuntimeError):
                    self._mm_out_fp32_ok = False
                    logits_pair = None
            else:
                logits_pair = None

            if logits_pair is not None:
                topk_weights, topk_ids, zero_scale = fused_longcat_router_from_pair(
                    logits_pair=logits_pair,
                    e_score_correction_bias=self.e_score_correction_bias,
                    top_k=self.top_k,
                    n_routed_experts=self.n_routed_experts,
                    zero_expert_num=self.zero_expert_num,
                    routed_scaling_factor=self.routed_scaling_factor,
                    zero_id_sentinel=self.zero_id_sentinel,
                    zero_expert_type=self.zero_expert_type,
                    out_ids_dtype=self.fused_moe.topk_ids_dtype,
                    pad_topk_to=self._pad_topk_to,
                )
            else:
                router_logits = fused_router_linear_fp32(
                    hidden_states, self.gate_weight_t
                )
                topk_weights, topk_ids, zero_scale = fused_longcat_router(
                    logits=router_logits,
                    e_score_correction_bias=self.e_score_correction_bias,
                    top_k=self.top_k,
                    n_routed_experts=self.n_routed_experts,
                    zero_expert_num=self.zero_expert_num,
                    routed_scaling_factor=self.routed_scaling_factor,
                    zero_id_sentinel=self.zero_id_sentinel,
                    zero_expert_type=self.zero_expert_type,
                    out_ids_dtype=self.fused_moe.topk_ids_dtype,
                    pad_topk_to=self._pad_topk_to,
                )

        # Enforce int32-safety cap so Triton fused-MoE A offsets never overflow
        # int32 on long prefills.
        k_dim = int(hidden_states.shape[-1])
        chunk_cap = self.chunk_cap(k_dim)
        synced_total = synced_max_tokens
        if (
            synced_total is None
            and self._dp_ep_moe is not None
            and self._dp_ep_moe._synced_t_pad is not None
        ):
            synced_total = int(self._dp_ep_moe._synced_t_pad)

        if (
            moe_token_chunks <= 1
            and chunk_cap > 0
            and self.ep_size <= 1
            and n_tok > chunk_cap
            and not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
        ):
            moe_token_chunks = (n_tok + chunk_cap - 1) // chunk_cap

        if moe_token_chunks <= 1 or chunk_cap <= 0:
            if (
                self._dp_ep_moe is not None
                and self._dp_ep_moe._synced_t_pad is None
                and synced_total is not None
            ):
                self._dp_ep_moe._synced_t_pad = int(synced_total)
            routed_out = self._run_fused_moe_sliced(
                hidden_states, topk_weights, topk_ids
            )
        else:
            n_local = n_tok
            empty_h = hidden_states[:0]
            empty_w = topk_weights[:0]
            empty_ids = topk_ids[:0]
            routed_out = hidden_states.new_empty(
                (n_local, hidden_states.shape[-1]),
                dtype=hidden_states.dtype,
            )
            if self._dp_ep_moe is not None:
                self._dp_ep_moe._synced_t_pad = None
                if synced_total is None and self._dp_ep_moe.dp_size > 1:
                    synced_total = int(
                        all_gather(
                            torch.tensor(
                                [n_local],
                                device=hidden_states.device,
                                dtype=torch.int64,
                            ),
                            group=Group.STAGE,
                        )
                        .max()
                        .item()
                    )
            for c in range(moe_token_chunks):
                s = c * chunk_cap
                if self._dp_ep_moe is not None and synced_total is not None:
                    self._dp_ep_moe._synced_t_pad = max(
                        0, min(chunk_cap, int(synced_total) - s)
                    )
                if s < n_local:
                    e = min(s + chunk_cap, n_local)
                    routed_out[s:e] = self._run_fused_moe_sliced(
                        hidden_states[s:e],
                        topk_weights[s:e],
                        topk_ids[s:e],
                    )
                else:
                    _ = self._run_fused_moe_sliced(empty_h, empty_w, empty_ids)
        has_identity_zero = (
            self.zero_expert_num > 0 and self.zero_expert_type == "identity"
        )
        if return_zero_scale:
            return routed_out, (zero_scale if has_identity_zero else None)
        if has_identity_zero:
            routed_out = fused_zero_expert_residual(
                routed_out, hidden_states, zero_scale
            )
        return routed_out


class LongCatDecoderLayer(nn.Module):
    """Decoder layer supporting dual-lane ScMoE (LM) and single-lane dense (MTP)."""

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        global_weights: Dict[str, torch.Tensor],
        layer_idx: int,
        moe_config: MoeConfig,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional[HWKernelConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ):
        super().__init__()
        self.layer_idx, self.parallelism_config, self.layernorm_eps = (
            layer_idx,
            parallelism_config,
            float(config.layernorm_eps),
        )
        extra, quant_config = (config.longcat_extra_config or {}), config.quant_config
        attn_kw = dict(
            attn_config=config.attn_config,
            parallelism_config=parallelism_config,
            weights=weights,
            layer_idx=layer_idx,
            hidden_size=config.hidden_size,
            layernorm_eps=config.layernorm_eps,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
            global_weights=global_weights,
            mla_scale_q_lora=bool(
                extra["mla_scale_q_lora"] if "mla_scale_q_lora" in extra else False
            ),
            mla_scale_kv_lora=bool(
                extra["mla_scale_kv_lora"] if "mla_scale_kv_lora" in extra else False
            ),
            index_init_tokens=int(
                extra["index_init_tokens"] if "index_init_tokens" in extra else 16
            ),
            index_local_tokens=int(
                extra["index_local_tokens"] if "index_local_tokens" in extra else 1024
            ),
        )
        self.is_moe = layer_idx in config.moe_layer_index
        self.use_scmoe = ("use_scmoe" in extra and bool(extra["use_scmoe"])) and (
            W.lc_attn1_fusedqkrope_w in weights
        )
        self.is_cp = bool(parallelism_config.prefill_cp_config.is_enabled())
        self.input_layernorm_0 = RMSNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.self_attn_0 = LongCatMlaAttention(lane=0, **attn_kw)
        self.post_attention_layernorm_0 = RMSNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )
        self.mlp_0 = DenseMLP(
            config.activation_type,
            parallelism_config,
            weights,
            quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.moe: Optional[LongCatScMoE] = (
            LongCatScMoE(
                config=config,
                parallelism_config=parallelism_config,
                weights=weights,
                moe_config=moe_config,
                enable_cuda_graph=enable_cuda_graph,
            )
            if self.is_moe
            else None
        )
        if self.use_scmoe:
            self.input_layernorm_1 = RMSNorm(
                weights[W.lc_pre_ln1_gamma], eps=config.layernorm_eps
            )
            self.self_attn_1 = LongCatMlaAttention(lane=1, **attn_kw)
            self.post_attention_layernorm_1 = RMSNorm(
                weights[W.lc_post_ln1_gamma], eps=config.layernorm_eps
            )
            mlp1_weights: Dict[str, torch.Tensor] = {}
            for src_key, dst_key in (
                (W.lc_ffn1_w1, W.ffn_w1),
                (W.lc_ffn1_w2, W.ffn_w2),
                (W.lc_ffn1_w3, W.ffn_w3),
                (W.lc_ffn1_s1, W.ffn_s1),
                (W.lc_ffn1_s2, W.ffn_s2),
                (W.lc_ffn1_s3, W.ffn_s3),
                (W.lc_ffn1_w13, W.ffn_w13),
                (W.lc_ffn1_s13, W.ffn_s13),
            ):
                if src_key in weights:
                    mlp1_weights[dst_key] = weights[src_key]
            self.mlp_1 = DenseMLP(
                config.activation_type,
                parallelism_config,
                mlp1_weights,
                quant_config,
                hw_kernel_config=hw_kernel_config,
            )

        # Default-on alt-stream overlap whenever alt_stream is supplied and
        # ffn_tp_size == 1 (purely local mlp_0 + norm has zero NCCL collectives).
        self._can_overlap_mlp = (
            alt_stream is not None
            and self.use_scmoe
            and self.is_moe
            and parallelism_config.get_ffn_tp_size() == 1
        )
        self._can_overlap_attn = (
            self._can_overlap_mlp
            and not self.is_cp
            and parallelism_config.get_attn_tp_size() == 1
        )
        self.can_overlap_alt_stream = self._can_overlap_mlp
        self.alt_stream = alt_stream if self._can_overlap_mlp else None
        if self.alt_stream is not None:
            self._fork_event = torch.cuda.Event()
            self._join_event = torch.cuda.Event()

    @staticmethod
    def _reduce_add_rmsnorm(
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        tp_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(added = residual + reduced(partial), RMSNorm(added, norm_weight, eps))``.

        Fuses TP AllReduce + Residual Add + RMSNorm into ONE 1-shot NVLink Push
        kernel when eligible, falling back cleanly to ``all_reduce`` + Triton
        ``fused_add_rmsnorm``.
        """
        if tp_size > 1:
            nvlink_comm = get_nvlink_comm(Group.TP)
            if (
                nvlink_comm is not None
                and partial.is_cuda
                and residual.is_cuda
                and norm_weight.is_cuda
                and partial.device == residual.device == norm_weight.device
                and partial.ndim == 2
                and residual.shape == partial.shape
                and partial.dtype == residual.dtype == norm_weight.dtype
                and partial.is_contiguous()
                and residual.is_contiguous()
                and norm_weight.is_contiguous()
                and nvlink_comm.can_all_reduce(partial)
                and partial.numel() * partial.element_size()
                <= nvlink_comm.ar_slot_bytes
                and (partial.shape[-1] * partial.element_size()) % 16 == 0
            ):
                normed, added = all_reduce_residual_rmsnorm(
                    partial,
                    residual,
                    norm_weight,
                    eps,
                    Group.TP,
                )
                return added, normed
            partial = all_reduce(partial, group=Group.TP)
        return fused_add_rmsnorm(residual, partial, norm_weight, eps=eps)

    def _run_shortcut_mlp0_norm(
        self,
        r_1: torch.Tensor,
        u_0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ffn_tp_size = int(self.parallelism_config.get_ffn_tp_size())
        if ffn_tp_size > 1:
            d_0 = self.mlp_0(u_0, skip_allreduce=True)
            return self._reduce_add_rmsnorm(
                d_0,
                r_1,
                self.input_layernorm_1.weight,
                self.layernorm_eps,
                ffn_tp_size,
            )
        d_0 = self.mlp_0(u_0)
        return fused_add_rmsnorm(
            r_1,
            d_0,
            self.input_layernorm_1.weight,
            eps=self.layernorm_eps,
        )

    def _run_shortcut_tail(
        self,
        r_2: torch.Tensor,
        h_1: torch.Tensor,
        topk_indices: Optional[torch.Tensor],
        fmha_impl: Any,
        kv_cache: Optional[LayerKVCache] | Mapping[str, Optional[LayerKVCache]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_tp_size = int(self.parallelism_config.get_attn_tp_size())
        if attn_tp_size > 1:
            a_1, _ = self.self_attn_1(
                h_1,
                fmha_impl=fmha_impl,
                kv_cache=kv_cache,
                shared_topk_indices=topk_indices,
                skip_allreduce=True,
            )
            r_3, u_1 = self._reduce_add_rmsnorm(
                a_1,
                r_2,
                self.post_attention_layernorm_1.weight,
                self.layernorm_eps,
                attn_tp_size,
            )
        else:
            a_1, _ = self.self_attn_1(
                h_1,
                fmha_impl=fmha_impl,
                kv_cache=kv_cache,
                shared_topk_indices=topk_indices,
            )
            r_3, u_1 = fused_add_rmsnorm(
                r_2,
                a_1,
                self.post_attention_layernorm_1.weight,
                eps=self.layernorm_eps,
            )
        d_1 = self.mlp_1(u_1)
        return r_3, d_1

    def _run_shortcut_branch(
        self,
        r_1: torch.Tensor,
        u_0: torch.Tensor,
        topk_indices: Optional[torch.Tensor],
        fmha_impl: Any,
        kv_cache: Optional[LayerKVCache] | Mapping[str, Optional[LayerKVCache]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_2, h_1 = self._run_shortcut_mlp0_norm(r_1, u_0)
        return self._run_shortcut_tail(r_2, h_1, topk_indices, fmha_impl, kv_cache)

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: Any,
        kv_cache: Optional[LayerKVCache] | Mapping[str, Optional[LayerKVCache]] = None,
        moe_token_chunks: int = 1,
        indexer_shared_cache: Optional[Dict[str, Any]] = None,
        *,
        prenormed_h0: Optional[torch.Tensor] = None,
        next_norm_weight: Optional[torch.Tensor] = None,
        next_norm_eps: Optional[float] = None,
        synced_moe_max_tokens: Optional[int] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attn_tp_size = int(self.parallelism_config.get_attn_tp_size())
        if hidden_states.shape[0] == 0 and not self.is_cp and attn_tp_size == 1:
            if self.is_moe and self.moe is not None:
                out = self.moe(
                    hidden_states,
                    moe_token_chunks=moe_token_chunks,
                    synced_max_tokens=synced_moe_max_tokens,
                )
            else:
                out = hidden_states
            return (out, out) if next_norm_weight is not None else out

        r_0 = hidden_states
        h_0 = prenormed_h0 if prenormed_h0 is not None else self.input_layernorm_0(r_0)
        if attn_tp_size > 1:
            a_0, topk_indices = self.self_attn_0(
                h_0,
                fmha_impl=fmha_impl,
                kv_cache=kv_cache,
                indexer_shared_cache=indexer_shared_cache,
                skip_allreduce=True,
            )
            r_1, u_0 = self._reduce_add_rmsnorm(
                a_0,
                r_0,
                self.post_attention_layernorm_0.weight,
                self.layernorm_eps,
                attn_tp_size,
            )
        else:
            a_0, topk_indices = self.self_attn_0(
                h_0,
                fmha_impl=fmha_impl,
                kv_cache=kv_cache,
                indexer_shared_cache=indexer_shared_cache,
            )
            r_1, u_0 = fused_add_rmsnorm(
                r_0,
                a_0,
                self.post_attention_layernorm_0.weight,
                eps=self.layernorm_eps,
            )

        eff_next_eps = (
            self.layernorm_eps if next_norm_eps is None else float(next_norm_eps)
        )
        if not self.use_scmoe:
            if self.moe is not None:
                moe_out, zero_scale = self.moe(
                    u_0,
                    moe_token_chunks=moe_token_chunks,
                    return_zero_scale=True,
                    synced_max_tokens=synced_moe_max_tokens,
                )
                d_0 = self.mlp_0(u_0)
                if next_norm_weight is not None:
                    return fused_scmoe_3way_add_rmsnorm(
                        r_1,
                        moe_out,
                        d_0,
                        next_norm_weight,
                        eps=eff_next_eps,
                        zero_x=u_0,
                        zero_scale=zero_scale,
                    )
                return fused_scmoe_3way_add(
                    r_1,
                    moe_out,
                    d_0,
                    zero_x=u_0,
                    zero_scale=zero_scale,
                )
            if next_norm_weight is not None:
                ffn_tp_size = int(self.parallelism_config.get_ffn_tp_size())
                if ffn_tp_size > 1:
                    d_0 = self.mlp_0(u_0, skip_allreduce=True)
                    return self._reduce_add_rmsnorm(
                        d_0,
                        r_1,
                        next_norm_weight,
                        eff_next_eps,
                        ffn_tp_size,
                    )
                return fused_add_rmsnorm(
                    r_1,
                    self.mlp_0(u_0),
                    next_norm_weight,
                    eps=eff_next_eps,
                )
            return r_1 + self.mlp_0(u_0)

        assert self.moe is not None
        moe_extra = (
            {"synced_max_tokens": synced_moe_max_tokens}
            if synced_moe_max_tokens is not None
            else {}
        )
        if self.alt_stream is not None and u_0.is_cuda:
            main_stream = torch.cuda.current_stream(u_0.device)
            self._fork_event.record(main_stream)
            self.alt_stream.wait_event(self._fork_event)
            u_0.record_stream(self.alt_stream)
            r_1.record_stream(self.alt_stream)
            if self._can_overlap_attn:
                with torch.cuda.stream(self.alt_stream):
                    r_3, d_1 = self._run_shortcut_branch(
                        r_1, u_0, topk_indices, fmha_impl, kv_cache
                    )
                self._join_event.record(self.alt_stream)
                moe_out, zero_scale = self.moe(
                    u_0,
                    moe_token_chunks=moe_token_chunks,
                    return_zero_scale=True,
                    **moe_extra,
                )
                main_stream.wait_event(self._join_event)
                r_3.record_stream(main_stream)
                d_1.record_stream(main_stream)
            else:
                with torch.cuda.stream(self.alt_stream):
                    r_2, h_1 = self._run_shortcut_mlp0_norm(r_1, u_0)
                self._join_event.record(self.alt_stream)
                moe_out, zero_scale = self.moe(
                    u_0,
                    moe_token_chunks=moe_token_chunks,
                    return_zero_scale=True,
                    **moe_extra,
                )
                main_stream.wait_event(self._join_event)
                r_2.record_stream(main_stream)
                h_1.record_stream(main_stream)
                r_3, d_1 = self._run_shortcut_tail(
                    r_2, h_1, topk_indices, fmha_impl, kv_cache
                )
        else:
            moe_out, zero_scale = self.moe(
                u_0,
                moe_token_chunks=moe_token_chunks,
                return_zero_scale=True,
                **moe_extra,
            )
            r_3, d_1 = self._run_shortcut_branch(
                r_1, u_0, topk_indices, fmha_impl, kv_cache
            )

        if next_norm_weight is not None:
            return fused_scmoe_3way_add_rmsnorm(
                r_3,
                d_1,
                moe_out,
                next_norm_weight,
                eps=eff_next_eps,
                zero_x=u_0,
                zero_scale=zero_scale,
            )
        return fused_scmoe_3way_add(
            r_3, d_1, moe_out, zero_x=u_0, zero_scale=zero_scale
        )
