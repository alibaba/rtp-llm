"""Generic FP8-activation/FP4-weight MoE layer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.models_py.kernels.cuda.quant_layouts import FP8_BLOCK
from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import DecodeMoePlan
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
)
from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import Gate
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.quantized_linear import (
    MXFP8_BLOCK,
    is_mxfp8_scale,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.shared_expert import (
    W13SharedExpert,
    combine_routed_and_shared,
    get_shared_expert_executor,
)
from rtp_llm.models_py.utils.cuda_graph_warmup import stream_is_capturing
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext
from rtp_llm.models_py.utils.profiler import record_function_range
from rtp_llm.resident_weights import resident_init_scalar
from rtp_llm.utils.model_weight import W


class Fp8Fp4MoeRuntimeConfig:
    """Configuration surface consumed by the common Router/Executor API."""

    moe_quant_method = "FP8_FP4"
    activation_type = "silu"
    enable_cuda_graph = False
    use_mori_ep = False
    use_deepep_moe = False
    ll_num_max_token = 0
    masked_max_token_num = 0

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        moe_inter_dim: int,
        expert_num: int,
        moe_k: int,
        n_shared_experts: int,
        swiglu_limit: float,
        ep_size: int,
        ep_rank: int,
        max_tokens_per_rank: int,
        moe_strategy: str,
        world_size: Optional[int] = None,
        world_rank: Optional[int] = None,
        model_type: str = "generic_fp8_fp4_moe",
        has_shared_expert_gate: bool = False,
        warmup_include_capacity: bool = False,
        route_scale: float = 1.0,
        moe_w1_layout: str = "up_gate",
        physical_expert_num: Optional[int] = None,
        shared_fp8_block_size: int = FP8_BLOCK,
        is_decode_role: bool = False,
        moe_cp_enabled: bool = False,
        moe_cp_size: int = 1,
        moe_tp_size: int = 1,
        moe_tp_rank: int = 0,
        attn_tp_size: int = 1,
        moe_rank_layout: Optional[RankLayout] = None,
        moe_workspace: Optional[MoeWorkspace] = None,
        allow_collective_fp8_fp4: bool = False,
    ) -> None:
        self.layer_id = int(layer_id)
        self.moe_workspace = (
            moe_workspace if moe_workspace is not None else MoeWorkspace()
        )
        self.allow_collective_fp8_fp4 = bool(allow_collective_fp8_fp4)
        self.hidden_size = int(hidden_size)
        self.dim = self.hidden_size
        self.moe_inter_dim = int(moe_inter_dim)
        if moe_w1_layout not in {"gate_up", "up_gate"}:
            raise ValueError(
                "moe_w1_layout must be 'gate_up' or 'up_gate', "
                f"got {moe_w1_layout!r}"
            )
        self.moe_w1_layout = moe_w1_layout
        self.expert_num = int(expert_num)
        self.physical_expert_num = int(
            self.expert_num if physical_expert_num is None else physical_expert_num
        )
        if self.physical_expert_num < self.expert_num:
            raise ValueError(
                "physical_expert_num must be at least expert_num, got "
                f"{self.physical_expert_num} < {self.expert_num}"
            )
        if self.physical_expert_num % max(ep_size, 1) != 0:
            raise ValueError(
                f"physical_expert_num={self.physical_expert_num} must be "
                f"divisible by ep_size={ep_size}"
            )
        self.has_redundant_experts = self.physical_expert_num != self.expert_num
        self.n_routed_experts = self.expert_num
        self.moe_k = int(moe_k)
        self.n_activated_experts = self.moe_k
        self.n_shared_experts = int(n_shared_experts)
        self.has_shared_expert_gate = bool(has_shared_expert_gate)
        self.warmup_include_capacity = bool(warmup_include_capacity)
        self.route_scale = float(route_scale)
        self.swiglu_limit = float(swiglu_limit)
        # Standalone shared experts are quantized either per 128 or per 32
        # activations; fused shared-expert strategies read this to pick their
        # shared recipe.
        if shared_fp8_block_size not in {FP8_BLOCK, MXFP8_BLOCK}:
            raise ValueError(
                f"unsupported shared FP8 block size {shared_fp8_block_size}"
            )
        self.shared_fp8_block_size = int(shared_fp8_block_size)
        self.is_decode_role = bool(is_decode_role)
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.n_local_experts = self.physical_expert_num // max(self.ep_size, 1)
        self.local_expert_start = self.ep_rank * self.n_local_experts
        self.local_expert_end = self.local_expert_start + self.n_local_experts
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.moe_strategy = str(moe_strategy or "auto")
        self.world_size = int(ep_size if world_size is None else world_size)
        self.world_rank = int(ep_rank if world_rank is None else world_rank)
        # Physical MoE topology for executors that own their communication.
        # ``tp_size`` below stays 1: the routed experts are EP-sharded.
        self.moe_cp_enabled = bool(moe_cp_enabled)
        self.moe_cp_size = int(moe_cp_size)
        self.moe_tp_size = int(moe_tp_size)
        self.moe_tp_rank = int(moe_tp_rank)
        self.attn_tp_size = int(attn_tp_size)
        self.moe_rank_layout = moe_rank_layout

        self.tp_size = 1
        self.tp_rank = 0
        self.dp_size = self.ep_size
        self.dp_rank = self.ep_rank
        self.local_rank = self.world_rank
        self.data_type = torch.bfloat16
        self.head_num = 0
        self.moe_topk_group = 0
        self.quant_config = None
        self.model_config = SimpleNamespace(
            model_type=model_type,
            quant_config=None,
        )
        self.parallelism_config = SimpleNamespace(tp_size=1)
        self.moe_config = SimpleNamespace(
            moe_strategy=self.moe_strategy,
            use_deepep_low_latency=False,
        )


def _shared_fp8_block_size(layer_weights: Dict[str, torch.Tensor]) -> int:
    shared_w13 = layer_weights.get(W.ffn_w13)
    shared_s13 = layer_weights.get(W.ffn_s13)
    return (
        MXFP8_BLOCK
        if shared_w13 is not None
        and shared_s13 is not None
        and is_mxfp8_scale(shared_w13, shared_s13)
        else FP8_BLOCK
    )


class Fp8Fp4MoeLayer(nn.Module):
    """Route tokens and execute canonical FP8/FP4 MoE weights via the factory."""

    def __init__(
        self,
        *,
        layer_id: int,
        dim: int,
        moe_inter_dim: int,
        n_routed_experts: int,
        n_activated_experts: int,
        n_shared_experts: int,
        score_func: str,
        route_scale: float,
        swiglu_limit: float,
        n_hash_layers: int,
        vocab_size: int,
        layer_weights: Dict[str, torch.Tensor],
        ep_size: int = 1,
        ep_rank: int = 0,
        world_size: Optional[int] = None,
        world_rank: Optional[int] = None,
        max_tokens_per_rank: int = 8192,
        strategy: str = "auto",
        model_type: str = "generic_fp8_fp4_moe",
        has_shared_expert_gate: bool = False,
        warmup_include_capacity: bool = False,
        moe_w1_layout: str = "up_gate",
        physical_expert_num: Optional[int] = None,
        is_decode_role: bool = False,
        moe_cp_enabled: bool = False,
        moe_cp_size: int = 1,
        moe_tp_size: int = 1,
        moe_tp_rank: int = 0,
        attn_tp_size: int = 1,
        moe_rank_layout: Optional[RankLayout] = None,
        moe_workspace: Optional[MoeWorkspace] = None,
        allow_collective_fp8_fp4: bool = False,
        stabilize_small_batch_routing: bool = False,
    ) -> None:
        super().__init__()
        if n_shared_experts < 0:
            raise ValueError(
                f"n_shared_experts must be non-negative, got {n_shared_experts}"
            )
        self.layer_id = int(layer_id)
        self.dim = int(dim)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.n_shared_experts = int(n_shared_experts)
        self.moe_workspace = (
            moe_workspace if moe_workspace is not None else MoeWorkspace()
        )
        # A fused executor may consume the shared weights; a resident restart reuses this size.
        shared_fp8_block_size = resident_init_scalar(
            layer_weights,
            "fp8_fp4.shared_fp8_block_size",
            lambda: _shared_fp8_block_size(layer_weights),
        )
        self.gate = Gate(
            layer_id,
            dim,
            n_routed_experts,
            n_activated_experts,
            score_func,
            route_scale,
            n_hash_layers,
            vocab_size,
            layer_weights=layer_weights,
            stabilize_small_batch_routing=stabilize_small_batch_routing,
        )
        runtime_config = Fp8Fp4MoeRuntimeConfig(
            layer_id=layer_id,
            hidden_size=dim,
            moe_inter_dim=moe_inter_dim,
            expert_num=n_routed_experts,
            moe_k=n_activated_experts,
            n_shared_experts=n_shared_experts,
            swiglu_limit=swiglu_limit,
            ep_size=ep_size,
            ep_rank=ep_rank,
            world_size=world_size,
            world_rank=world_rank,
            max_tokens_per_rank=max_tokens_per_rank,
            moe_strategy=strategy,
            model_type=model_type,
            has_shared_expert_gate=has_shared_expert_gate,
            warmup_include_capacity=warmup_include_capacity,
            route_scale=route_scale,
            moe_w1_layout=moe_w1_layout,
            physical_expert_num=physical_expert_num,
            shared_fp8_block_size=shared_fp8_block_size,
            is_decode_role=is_decode_role,
            moe_cp_enabled=moe_cp_enabled,
            moe_cp_size=moe_cp_size,
            moe_tp_size=moe_tp_size,
            moe_tp_rank=moe_tp_rank,
            attn_tp_size=attn_tp_size,
            moe_rank_layout=moe_rank_layout,
            moe_workspace=self.moe_workspace,
            allow_collective_fp8_fp4=allow_collective_fp8_fp4,
        )
        self.fused_moe = FusedMoeFactory().create_fused_moe(
            runtime_config, layer_weights
        )
        self.strategy_name = self.fused_moe.strategy_name
        try:
            executor = self.fused_moe.fused_experts
        except AttributeError:
            executor = None
        try:
            use_batch_invariant_cp_gate = bool(executor.use_batch_invariant_cp_gate)
        except AttributeError:
            use_batch_invariant_cp_gate = False
        self.gate.batch_invariant_scores = (
            use_batch_invariant_cp_gate and moe_cp_enabled
        )
        # MegaMoE formerly fused hash routing with input packing. Preserve its
        # BF16-score/Triton epilogue numerics while keeping routing in the
        # common fused-MoE layer.
        self.gate.fuse_hash_gate = self.strategy_name in {
            "mega_moe",
            "mega_moe_se",
        }

        if self.fused_moe.includes_shared_expert or n_shared_experts == 0:
            self.shared_experts = None
            self._shared_executor = None
        else:
            shared_inter_dim = moe_inter_dim * n_shared_experts
            self.shared_experts = W13SharedExpert(
                dim,
                shared_inter_dim,
                expert_weights={
                    "w13_w": layer_weights[W.ffn_w13],
                    "w13_s": layer_weights[W.ffn_s13],
                    "w2_w": layer_weights[W.ffn_w2],
                    "w2_s": layer_weights[W.ffn_s2],
                },
                swiglu_limit=swiglu_limit,
            )
            self._shared_executor = get_shared_expert_executor(
                max_tokens_per_rank=max_tokens_per_rank,
                dim=dim,
                inter_dim=shared_inter_dim,
                swiglu_limit=swiglu_limit,
                native_mxfp8=shared_fp8_block_size == MXFP8_BLOCK,
                moe_workspace=self.moe_workspace,
            )
            self._shared_executor.prepare(self.shared_experts)

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        expert_load: Optional[ExpertLoadContext] = None,
        observer: Optional[Callable[[str, torch.Tensor], None]] = None,
        out: Optional[torch.Tensor] = None,
        decode_plan: Optional[DecodeMoePlan] = None,
    ) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.dim)
        out_flat = None
        if out is not None:
            if out.shape != shape:
                raise ValueError(
                    f"output shape {tuple(out.shape)} does not match input "
                    f"shape {tuple(shape)}"
                )
            if out.dtype != x.dtype or out.device != x.device:
                raise ValueError(
                    "output buffer must use the same dtype and device as the input"
                )
            if not out.is_contiguous():
                raise ValueError("output buffer must be contiguous")
            out_flat = out.view(-1, self.dim)

        if observer is not None:
            observer("input", x)
        flat_ids = None if input_ids is None else input_ids.reshape(-1)
        if flat_ids is not None and flat_ids.numel() != x.size(0):
            raise ValueError(
                f"input_ids has {flat_ids.numel()} tokens, expected {x.size(0)}"
            )
        if decode_plan is not None:
            # Keep padding out of the token-ID hash lookup and shared expert.
            x = torch.where(decode_plan.valid_rows[:, None], x, 0.0)
            if flat_ids is not None:
                flat_ids = torch.where(decode_plan.valid_rows, flat_ids, 0)
        gate_payload = None
        topk_weights = None
        topk_ids = None
        use_gate_pack = (
            observer is None
            and self.fused_moe.supports_gate_pack
            and self.gate.can_prepare_gate_payload(x, flat_ids)
        )
        try:
            executor = self.fused_moe.fused_experts
        except AttributeError:
            executor = None
        try:
            local_chunk_limit = int(self.max_tokens_per_rank or 0)
        except AttributeError:
            local_chunk_limit = 0
        try:
            single_round_dispatch = executor.single_round_dispatch is True
        except AttributeError:
            single_round_dispatch = False
        capturing = stream_is_capturing(x.device)
        chunk_local = (
            single_round_dispatch
            and local_chunk_limit > 0
            and x.size(0) > local_chunk_limit
            and not capturing
            and not use_gate_pack
        )

        def prepare_routes() -> None:
            nonlocal gate_payload, topk_weights, topk_ids
            with record_function_range("moe.gate"):
                if use_gate_pack:
                    gate_payload = self.gate.prepare_gate_payload(x, flat_ids)
                    if gate_payload is None:
                        raise RuntimeError(
                            "fused gate packing became unavailable after selection"
                        )
                elif chunk_local:
                    tokens = x.size(0)
                    for begin in range(0, tokens, local_chunk_limit):
                        end = min(begin + local_chunk_limit, tokens)
                        chunk_ids = None if flat_ids is None else flat_ids[begin:end]
                        w_chunk, id_chunk = self.gate(x[begin:end], chunk_ids)
                        if topk_weights is None:
                            topk_weights = torch.empty(
                                (tokens, *w_chunk.shape[1:]),
                                dtype=w_chunk.dtype,
                                device=w_chunk.device,
                            )
                            topk_ids = torch.empty(
                                (tokens, *id_chunk.shape[1:]),
                                dtype=id_chunk.dtype,
                                device=id_chunk.device,
                            )
                        topk_weights[begin:end] = w_chunk
                        topk_ids[begin:end] = id_chunk
                else:
                    topk_weights, topk_ids = self.gate(x, flat_ids)
            if observer is not None and not use_gate_pack:
                assert topk_weights is not None and topk_ids is not None
                observer("topk_weights", topk_weights)
                observer("topk_indices", topk_ids)

        def run_routed_experts() -> torch.Tensor:
            # Executors may return FP32 routed sums to defer rounding until shared-expert addition.
            if gate_payload is not None:
                return self.fused_moe.forward_gate_pack(
                    hidden_states=x,
                    gate_payload=gate_payload,
                    activation="silu",
                    expert_load=expert_load,
                )
            assert topk_weights is not None and topk_ids is not None
            return self.fused_moe(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation="silu",
                expert_load=expert_load,
                **(
                    {"extra_expert_args": {"decode_plan": decode_plan}}
                    if decode_plan is not None
                    else {}
                ),
            )

        if self._shared_executor is None:
            prepare_routes()
            with record_function_range("moe.routed_experts"):
                output = run_routed_experts()
            if observer is not None:
                observer("routed_y", output)
            with record_function_range("moe.add_shared"):
                output = output.to(dtype=x.dtype)
                if out_flat is not None:
                    out_flat.copy_(output)
                    output = out_flat
                output = output.view(shape)
            if observer is not None:
                observer("final_y", output.reshape(-1, self.dim))
            return output

        if chunk_local:
            # Keep single-round A2A transport unchunked so ranks synchronize once,
            # while bounding rank-local routing and shared-expert activation memory
            # after peers have completed the collective.
            prepare_routes()
            with record_function_range("moe.routed_experts"):
                routed = run_routed_experts()
            if observer is not None:
                observer("routed_y", routed)
            output = torch.empty_like(x) if out_flat is None else out_flat
            shared_full = None
            for begin in range(0, x.size(0), local_chunk_limit):
                end = min(begin + local_chunk_limit, x.size(0))
                with record_function_range("moe.shared_expert_start"):
                    self._shared_executor.start(self.shared_experts, x[begin:end])
                with record_function_range("moe.shared_expert_finish"):
                    shared_chunk = self._shared_executor.finish()
                if observer is not None:
                    if shared_full is None:
                        shared_full = torch.empty(
                            (x.size(0), self.dim),
                            dtype=shared_chunk.dtype,
                            device=shared_chunk.device,
                        )
                    shared_full[begin:end] = shared_chunk
                with record_function_range("moe.add_shared"):
                    combine_routed_and_shared(
                        routed[begin:end], shared_chunk, x.dtype, out=output[begin:end]
                    )
                del shared_chunk
            if observer is not None:
                assert shared_full is not None
                observer("shared_y", shared_full)
            output = output.view(shape)
            if observer is not None:
                observer("final_y", output.reshape(-1, self.dim))
            return output

        # Match the original MegaMoE scheduling: its standalone shared expert
        # starts before the BF16 gate GEMM and fused route/input pack, maximizing
        # overlap. Ordinary gate paths keep gate selection ahead of shared work.
        if not use_gate_pack:
            prepare_routes()
        with record_function_range("moe.shared_expert_start"):
            self._shared_executor.start(self.shared_experts, x)
        try:
            if use_gate_pack:
                prepare_routes()
            with record_function_range("moe.routed_experts"):
                routed = run_routed_experts()
        except Exception:
            with record_function_range("moe.shared_expert_finish"):
                self._shared_executor.finish()
            raise
        if observer is not None:
            observer("routed_y", routed)
        with record_function_range("moe.shared_expert_finish"):
            shared = self._shared_executor.finish()
        if observer is not None:
            observer("shared_y", shared)
        with record_function_range("moe.add_shared"):
            output = combine_routed_and_shared(
                routed, shared, x.dtype, out=out_flat
            ).view(shape)
        if observer is not None:
            observer("final_y", output.reshape(-1, self.dim))
        return output
