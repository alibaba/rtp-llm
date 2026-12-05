"""Kimi K3/K3.1 DeepGEMM MegaMoE executors (SiTU MXFP4 routed + optional BF16 shared).

K3 uses DeepGEMM's separate ``*_mega_moe_k3`` ABI (``fp8_fp4_mega_moe_k3``,
``transform_weights_for_mega_moe_k3``, ``get_symm_buffer_for_mega_moe_k3``),
SiTU activation parameters, int32 routing IDs, and an optional BF16 shared
expert operating on full hidden activations (width ``2 * latent``).

Keeping both K3 executors in this module isolates all K3/SiTU kernel ABI,
buffer sizing, input packing, and warmup specialization details from the
generic SwiGLU ``MegaMoeExecutor`` / ``MegaMoeSEExecutor``.
"""

from __future__ import annotations

import inspect
from functools import lru_cache, partial
from typing import Any, Dict

import torch

from rtp_llm.models_py.kernels.cuda.quant_layouts import FP4_BLOCK
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.activation import (
    situ_kwargs,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
    get_or_create_mega_clone_buffer,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.input_packer import (
    FusedMegaMoEInputPacker,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.k3_buffer import (
    _get_or_create_mega_k3_buf,
    _get_or_create_mega_k3_shared_outputs,
    estimate_mega_moe_k3_symm_buffer_bytes,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.se_jit_warmup import (
    clamp_token_counts,
    generate_mega_moe_se_jit_token_counts,
    mega_moe_se_jit_warmup_enabled,
    parse_mega_moe_se_jit_warmup_tokens_override,
)
from rtp_llm.models_py.triton_kernels.moe.k3_mega_moe_input_pack import (
    fused_pack_k3_mega_moe_inputs,
    fused_router_topk_and_pack_k3,
    warmup_fused_router_topk_and_pack_k3,
)

from .mega_moe import _MEGA_INTERMEDIATE_ALIGNMENT, _MMA_TYPE, MegaMoeExecutor


@lru_cache(maxsize=None)
def _native_k3_intermediate_supported(
    group_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    activation: str,
) -> bool:
    return (
        estimate_mega_moe_k3_symm_buffer_bytes(
            group_size,
            num_experts,
            384,
            num_topk,
            hidden,
            intermediate,
            activation=activation,
        )
        is not None
    )


def _mega_k3_intermediate_size(cfg, activation: str = "situ") -> int:
    intermediate = int(cfg.moe_inter_dim)
    if intermediate % _MEGA_INTERMEDIATE_ALIGNMENT == 0 or (
        _native_k3_intermediate_supported(
            cfg.ep_size,
            cfg.n_routed_experts,
            cfg.n_activated_experts,
            cfg.dim,
            intermediate,
            activation,
        )
    ):
        return intermediate
    return (
        (intermediate + _MEGA_INTERMEDIATE_ALIGNMENT - 1)
        // _MEGA_INTERMEDIATE_ALIGNMENT
        * _MEGA_INTERMEDIATE_ALIGNMENT
    )


class MegaMoeK3Executor(MegaMoeExecutor):
    """Routed-only K3 MXFP4 MegaMoE executor with SiTU activation."""

    supported_activations = ("situ",)
    _fp4_transform_name = "transform_weights_for_mega_moe_k3"

    @staticmethod
    def _kernel_spec(config):
        return "fp8_fp4_mega_moe_k3", "get_symm_buffer_for_mega_moe_k3"

    def __init__(self, config, quant_config, weights):
        self._activation_kwargs: dict[str, Any] = {}
        super().__init__(config, quant_config, weights)

    @property
    def supports_gate_pack(self) -> bool:
        # K3 uses its own sigmoid top-k router, never the sqrtsoftplus gate packer.
        return False

    @classmethod
    def check_conditions(cls, checker: Any, config) -> None:
        try:
            mega_moe_policy = config.mega_moe_policy
        except AttributeError:
            mega_moe_policy = None
        checker.check(mega_moe_policy is None)
        try:
            moe_strategy = config.moe_strategy
        except AttributeError:
            moe_strategy = "mega_moe"
        checker.check(moe_strategy in ("auto", "mega_moe"))
        super().check_conditions(checker, config)

    def _routed_transform(self):
        import deep_gemm

        self._activation_kwargs = situ_kwargs(
            deep_gemm.fp8_fp4_mega_moe_k3,
            self.cfg.activation_beta,
            self.cfg.activation_linear_beta,
        )
        return partial(
            deep_gemm.transform_weights_for_mega_moe_k3, activation=self.activation
        )

    def _routed_transform_key_suffix(self) -> str:
        return f"{self._fp4_transform_name}:{self.activation}"

    def _intermediate_size(self) -> int:
        return _mega_k3_intermediate_size(self.cfg, self.activation)

    def _new_input_packer(self):
        return FusedMegaMoEInputPacker(pack_inputs=fused_pack_k3_mega_moe_inputs)

    def _buffer_kwargs(self):
        cfg = self.cfg
        return dict(
            group=self._mega_group,
            num_experts=cfg.n_routed_experts,
            num_max_tokens_per_rank=max(int(cfg.max_tokens_per_rank), 1),
            num_topk=cfg.n_activated_experts,
            hidden=cfg.dim,
            intermediate_hidden=self._intermediate_size(),
            activation=self.activation,
        )

    def _allocate_mega_buffer(self):
        return _get_or_create_mega_k3_buf(**self._buffer_kwargs())

    def _clone_mega_buffer(self):
        kwargs = self._buffer_kwargs()
        kwargs["mma_type"] = _MMA_TYPE
        return get_or_create_mega_clone_buffer(
            self._mega_buf, self._buffer_factory, **kwargs
        )

    def _warmup_route_indices(self, local_expert_ids: torch.Tensor) -> torch.Tensor:
        # K3's router supplies int32 expert IDs; warm the matching packer path.
        return local_expert_ids.to(torch.int32)

    def _extra_kernel_kwargs(self) -> dict[str, Any]:
        return dict(self._activation_kwargs)

    def _extra_warmup_key(self) -> tuple:
        return (self.activation, tuple(self._activation_kwargs.items()))


class MegaMoeK3SEExecutor(MegaMoeK3Executor):
    """Fused K3 MXFP4 routed + BF16 shared-expert MegaMoE executor.

    Unlike ``MegaMoeSEExecutor`` (where routed and shared experts share one
    hidden tensor and sum into one output), K3's routed branch operates in the
    latent space ``D`` while the BF16 shared branch operates in the full hidden
    space ``2 * D``, returning ``(routed_latent, shared_hidden)`` so the layer
    can apply ``routed_expert_norm`` + ``routed_expert_up_proj`` before adding.
    """

    includes_shared_expert = True
    _defer_buffer_until_shared_weights = True
    _defer_jit_until_shared_weights = True
    _shared_l1 = None
    _shared_l2 = None
    _shared_x = None
    _shared_y = None

    def __init__(
        self,
        config,
        quant_config,
        weights: Dict[str, torch.Tensor],
        *,
        shared_gate_up: torch.Tensor,
        shared_down: torch.Tensor,
        shared_hidden: int,
    ):
        import deep_gemm

        kernel = deep_gemm.fp8_fp4_mega_moe_k3
        allocate = deep_gemm.get_symm_buffer_for_mega_moe_k3
        params = inspect.signature(kernel).parameters
        required = {
            "shared_x",
            "shared_y",
            "shared_l1_weights",
            "shared_l2_weights",
            "activation_beta",
            "activation_linear_beta",
        }
        if not required.issubset(params):
            raise RuntimeError("DeepGEMM lacks BF16 fused shared-expert SiTU support")
        if "shared_intermediate_hidden" not in inspect.signature(allocate).parameters:
            raise RuntimeError("DeepGEMM lacks BF16 shared-expert workspace support")
        if config.world_size != config.ep_size:
            raise RuntimeError("fused shared expert requires EP group equal WORLD")

        self._shared_l1 = None
        self._shared_l2 = None
        self._shared_x = None
        self._shared_y = None
        self._shared_intermediate = 0
        self._shared_hidden = int(shared_hidden)
        super().__init__(config, quant_config, weights)
        self._setup_bf16_shared_expert(shared_gate_up, shared_down, self._shared_hidden)
        self.maybe_warmup_fused_shared_jit_once()

    def _intermediate_size(self) -> int:
        return int(self.cfg.moe_inter_dim)

    def _setup_bf16_shared_expert(
        self,
        shared_gate_up: torch.Tensor,
        shared_down: torch.Tensor,
        shared_hidden: int,
    ) -> None:
        import deep_gemm

        shared_intermediate = shared_gate_up.size(0) // 2
        if (
            shared_gate_up.dtype != torch.bfloat16
            or shared_down.dtype != torch.bfloat16
            or tuple(shared_gate_up.shape) != (2 * shared_intermediate, shared_hidden)
            or tuple(shared_down.shape) != (shared_intermediate, shared_hidden)
        ):
            raise ValueError("fused shared-expert BF16 weights have unexpected layout")
        self._shared_l1, self._shared_l2 = deep_gemm.transform_weights_for_mega_moe_k3(
            shared_gate_up.contiguous(),
            shared_down.T.contiguous(),
            activation=self.activation,
        )
        self._shared_intermediate = shared_intermediate
        self._num_shared_experts = 1
        self._setup_buffer_and_warmup()

    def _check_shared_expert_ready(self) -> None:
        if (
            self._shared_l1 is None
            or self._shared_l2 is None
            or self._shared_x is None
            or self._shared_y is None
        ):
            raise RuntimeError(
                "K3 BF16 fused shared-expert weights/workspace not ready"
            )

    def _buffer_kwargs(self):
        kwargs = super()._buffer_kwargs()
        kwargs["shared_intermediate_hidden"] = self._shared_intermediate
        return kwargs

    def _allocate_mega_output(self):
        capacity = int(self._mega_buf.num_max_tokens_per_rank)
        routed_y, shared_x, shared_y = _get_or_create_mega_k3_shared_outputs(
            capacity,
            self.cfg.dim,
            self._shared_hidden,
            self._mega_l1_w.device,
        )
        self._shared_x = shared_x
        self._shared_y = shared_y
        return routed_y

    def _jit_warmup_enabled(self) -> bool:
        return mega_moe_se_jit_warmup_enabled()

    def _resolve_jit_warmup_token_counts(
        self, num_sms: int, deep_gemm=None
    ) -> list[int]:
        max_tokens_per_rank = max(int(self.cfg.max_tokens_per_rank), 1)
        override = parse_mega_moe_se_jit_warmup_tokens_override()
        if override is not None:
            return clamp_token_counts(override, max_tokens_per_rank)
        cfg = self.cfg
        tokens = generate_mega_moe_se_jit_token_counts(
            num_ranks=cfg.ep_size,
            num_experts=cfg.n_routed_experts,
            num_experts_per_rank=cfg.n_local_experts,
            num_topk=cfg.n_activated_experts,
            intermediate_hidden=cfg.moe_inter_dim,
            num_sms=num_sms,
            max_tokens_per_rank=max_tokens_per_rank,
            include_cap=cfg.warmup_include_capacity,
        )
        # The K3 shared-input packer changes BLOCK_M independently of DeepGEMM's
        # bucket schedule; keep one representative on the reachable large side.
        if self._input_packer.name == "fused" and max_tokens_per_rank >= 2048:
            tokens = sorted(set(tokens) | {2048})
        return tokens

    def _extra_warmup_key(self) -> tuple:
        return (
            self.activation,
            tuple(self._activation_kwargs.items()),
            self._shared_hidden,
            self._shared_intermediate,
            int(self._mega_buf.num_max_tokens_per_rank),
            self._input_packer.name,
        )

    @torch.inference_mode()
    def warmup_jit(self, token_counts: list[int]) -> None:
        import torch.distributed as dist

        cfg = self.cfg
        maximum = max(token_counts)
        device = self._shared_x.device
        hidden = torch.zeros(
            (maximum, self._shared_x.shape[1]), device=device, dtype=torch.bfloat16
        )
        routed = torch.zeros((maximum, cfg.dim), device=device, dtype=torch.bfloat16)
        routing = torch.zeros(
            (maximum, cfg.n_activated_experts), device=device, dtype=torch.float32
        )
        local_ids = cfg.local_expert_start + torch.arange(
            cfg.n_activated_experts, device=device, dtype=torch.int32
        ) % max(cfg.n_local_experts, 1)
        ids = local_ids.unsqueeze(0).expand(maximum, -1).contiguous()
        mask = torch.ones(maximum, device=device, dtype=torch.bool)
        for tokens in token_counts:
            # HAS_VALID_MASK is a packer constexpr; compile both real layouts.
            for valid_mask in (None, mask[:tokens]):
                dist.barrier()
                self.forward(
                    hidden[:tokens],
                    routed[:tokens],
                    routing[:tokens],
                    ids[:tokens],
                    valid_mask,
                )
                torch.cuda.synchronize(device)
        if (
            self.uses_fused_input_packer
            and self._shared_x.is_cuda
            and self._shared_x.shape[1] == 2 * cfg.dim
            and cfg.dim % 128 == 0
        ):
            warmup_fused_router_topk_and_pack_k3(
                cfg.n_routed_experts,
                cfg.dim,
                cfg.n_activated_experts,
                device,
            )
            torch.cuda.synchronize(device)
        dist.barrier()

    def _run_kernel(self, y: torch.Tensor, tokens: int) -> None:
        import deep_gemm

        deep_gemm.fp8_fp4_mega_moe_k3(
            y,
            (self._mega_l1_w, self._mega_l1_sf),
            (self._mega_l2_w, self._mega_l2_sf),
            self._mega_buf,
            shared_x=self._shared_x,
            shared_y=self._shared_y,
            shared_l1_weights=self._shared_l1,
            shared_l2_weights=self._shared_l2,
            recipe=(1, 1, FP4_BLOCK),
            activation=self.activation,
            activation_clamp=None,
            fast_math=True,
            **self._activation_kwargs,
        )

    def execute(self, *args, **kwargs):
        raise NotImplementedError(
            "MegaMoeK3SEExecutor takes separate (hidden, routed_input) tensors; "
            "call forward() directly"
        )

    def forward(
        self,
        hidden: torch.Tensor,
        routed_input: torch.Tensor,
        routing: torch.Tensor,
        ids: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = int(routed_input.size(0))
        self._validate_capacity(tokens)
        if self._input_packer.name == "fused":
            fused_pack_k3_mega_moe_inputs(
                routed_input,
                routing,
                ids,
                self._mega_buf.x[:tokens],
                self._mega_buf.x_sf[:tokens],
                self._mega_buf.topk_idx[:tokens],
                self._mega_buf.topk_weights[:tokens],
                shared_input=hidden,
                shared_out=self._shared_x[:tokens],
                valid_mask=valid_mask,
            )
        else:
            if valid_mask is not None:
                ids = torch.where(valid_mask[:, None], ids, -1)
                routing = torch.where(valid_mask[:, None], routing, 0)
            self._input_packer.pack(routed_input, routing, ids, self._mega_buf, tokens)
            self._shared_x[:tokens].copy_(hidden)
            if valid_mask is not None:
                self._shared_x[:tokens].masked_fill_(~valid_mask[:, None], 0)
        y = self._mega_y[:tokens]
        self._launch(y, tokens, routed_input.device)
        return y, self._shared_y[:tokens]

    @property
    def uses_fused_input_packer(self) -> bool:
        return (
            getattr(self, "_input_packer", None) is not None
            and self._input_packer.name == "fused"
        )

    def forward_fused_router_down(
        self,
        hidden: torch.Tensor,
        combined: torch.Tensor,
        bias: torch.Tensor,
        *,
        renormalize: bool = True,
        scaling_factor: float = 1.0,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = int(hidden.size(0))
        self._validate_capacity(tokens)
        fused_router_topk_and_pack_k3(
            combined,
            bias,
            hidden,
            self._mega_buf.x[:tokens],
            self._mega_buf.x_sf[:tokens],
            self._mega_buf.topk_idx[:tokens],
            self._mega_buf.topk_weights[:tokens],
            self._shared_x[:tokens],
            renormalize=renormalize,
            scaling_factor=scaling_factor,
            valid_mask=valid_mask,
        )
        y = self._mega_y[:tokens]
        self._launch(y, tokens, hidden.device)
        return y, self._shared_y[:tokens]

    def clone_for_cuda_graph(self, *, share_mega_buf: bool = False):
        clone = super().clone_for_cuda_graph(share_mega_buf=share_mega_buf)
        if self._shared_x is not None:
            clone._shared_x = torch.empty_like(self._shared_x)
        if self._shared_y is not None:
            clone._shared_y = torch.empty_like(self._shared_y)
        return clone


__all__ = ["MegaMoeK3Executor", "MegaMoeK3SEExecutor"]
