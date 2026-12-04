"""Native NVFP4 MegaMoE and MegaMoE+SE executors for ModelOpt checkpoints."""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn

from .jit_warmup import (
    clamp_token_counts,
    format_token_counts,
    mega_moe_jit_warmup_enabled,
    parse_jit_warmup_tokens_override,
)
from .jit_warmup_se import (
    mega_moe_se_jit_warmup_enabled,
    parse_mega_moe_se_jit_warmup_tokens_override,
)
from .mega_buf import get_or_create_mega_buf_nvfp4, get_or_create_mega_output
from .mega_moe import (
    GLM5MegaMoeCfg,
    _mega_output_capacity,
    _run_jit_warmup,
    _run_pre_kernel_barrier,
    _sync_cuda_graph_warmup_ranks,
)
from .nvfp4_input_triton import pack_nvfp4_mega_moe_inputs

logger = logging.getLogger(__name__)

_WARMED: set[tuple] = set()
_INIT_LOGGED: set[str] = set()


def _log_init(mode: str, ep_rank: int, message: str, *args) -> None:
    if ep_rank == 0 and mode not in _INIT_LOGGED:
        _INIT_LOGGED.add(mode)
        logger.info(message, *args)
    else:
        logger.debug(message, *args)


def _nvfp4_num_experts_per_wave(
    num_experts_per_rank: int,
    num_tokens: int,
    num_topk: int,
    intermediate_hidden: int,
    block_m: int,
    num_sms: int,
) -> int:
    expected_tokens = num_tokens * num_topk / num_experts_per_rank
    if expected_tokens < 1.0:
        return num_experts_per_rank
    imbalance = 3 if block_m == 192 else 6
    num_m_blocks = (math.ceil(expected_tokens) + block_m - 1) // block_m
    num_l1_blocks = num_m_blocks * ((2 * intermediate_hidden) // 128)
    epw = min(
        (imbalance * num_sms + num_l1_blocks - 1) // num_l1_blocks,
        num_experts_per_rank,
    )
    if block_m == 192:
        epw = max(epw, min(4, num_experts_per_rank))
    while epw < num_experts_per_rank and num_experts_per_rank % epw != 0:
        epw += 1
    return epw


def _nvfp4_jit_warmup_token_counts(
    cfg: GLM5MegaMoeCfg,
    num_sms: int,
    max_tokens: Optional[int] = None,
) -> list[int]:
    import deep_gemm

    cap_tokens = int(cfg.max_tokens_per_rank if max_tokens is None else max_tokens)
    reps: list[int] = []
    last_sig: tuple[int, int] | None = None
    for num_tokens in range(1, cap_tokens + 1):
        block_m = int(
            deep_gemm.get_block_m_for_mega_moe_nvfp4(
                cfg.ep_size,
                cfg.n_routed_experts,
                cap_tokens,
                num_tokens,
                cfg.n_activated_experts,
            )
        )
        epw = _nvfp4_num_experts_per_wave(
            cfg.n_local_experts,
            num_tokens,
            cfg.n_activated_experts,
            cfg.moe_inter_dim,
            block_m,
            num_sms,
        )
        sig = (block_m, epw)
        if sig != last_sig:
            reps.append(num_tokens)
            last_sig = sig
    if reps:
        reps[-1] = cap_tokens
    return reps


def _resolve_world_ep_group(ep_size: int):
    import torch.distributed as dist

    if not dist.is_initialized():
        raise ValueError(
            "Native NVFP4 MegaMoE requires torch.distributed to be initialized"
        )
    group = dist.group.WORLD
    actual = dist.get_world_size(group)
    if actual != ep_size:
        raise ValueError(
            f"EP group world_size={actual} does not match ep_size={ep_size}"
        )
    return group


def prepare_native_nvfp4_weights(w1, s1, g1, w2, s2, g2):
    """Reorder [up, gate] to [gate, up] and pack scale bytes; preserve checkpoint values."""
    import deep_gemm

    def reorder(t):
        up, gate = t.chunk(2, dim=1)
        return torch.cat((gate, up), dim=1).contiguous()

    e, two_inter, packed_hidden = w1.shape
    hidden, inter = packed_hidden * 2, two_inter // 2
    device = w1.device
    w1_reordered = reorder(w1.view(torch.int8))
    w2_contig = w2.view(torch.int8).contiguous()
    # The NVFP4 layout path consumes raw packed E4M3 bytes, never UE8M0.
    s1_int = reorder(s1.view(torch.uint8)).view(torch.int32)
    s2_int = s2.contiguous().view(torch.int32)
    g1_reordered = reorder(g1)
    g2_contig = g2.reshape(e).contiguous()
    with torch.cuda.device(device):
        sf1 = deep_gemm.transform_sf_into_required_layout(
            s1_int, two_inter, hidden, (1, 16), e
        )
        del s1_int
        sf2 = deep_gemm.transform_sf_into_required_layout(
            s2_int, hidden, inter, (1, 16), e
        )
        del s2_int
        transformed = deep_gemm.transform_weights_for_mega_moe_nvfp4(
            (w1_reordered, sf1, g1_reordered), (w2_contig, sf2, g2_contig)
        )
    del w1_reordered, sf1, g1_reordered, w2_contig, sf2, g2_contig
    return transformed


def _expand_shared_fp8_scale_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor, mn: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly expand PerBlockFp8Weight 128x128 UE8M0 scales to DeepGEMM (1, 32).

    On SM100 PerBlockFp8Weight always hands over MN-major packed int32 UE8M0
    (four 128-column exponents per word), so each exponent is repeated for its
    four 32-column sub-blocks.
    """
    import deep_gemm

    k_128 = (k + 127) // 128
    k_32 = (k + 31) // 32
    # Flatten before view(uint8): MN-major scales with k_words == 1 are treated
    # as contiguous by PyTorch despite stride(-1) == mn > 1, which view() rejects.
    exp_128 = (
        scale.contiguous().reshape(-1).view(torch.uint8).reshape(mn, -1)[:, :k_128]
    )
    exp_32 = exp_128.repeat_interleave(4, dim=1)[:, :k_32].contiguous()
    sf_fp32 = exp_32.view(torch.float8_e8m0fnu).float()

    with torch.cuda.device(sf_fp32.device):
        sf_packed = deep_gemm.transform_sf_into_required_layout(
            sf_fp32, mn, k, (1, 32)
        )
    return weight.contiguous(), sf_packed


def prepare_shared_fp8_weights_for_nvfp4(
    w1_w: torch.Tensor,
    w1_s: torch.Tensor,
    w2_w: torch.Tensor,
    w2_s: torch.Tensor,
    dim: int,
    moe_inter_dim: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], int]:
    """Transform PerBlockFp8Weight shared expert weights into DeepGEMM NVFP4 SE layout."""
    import deep_gemm

    shared_intermediate = int(w2_w.shape[1])
    if shared_intermediate <= 0 or shared_intermediate % moe_inter_dim != 0:
        raise ValueError(
            "NVFP4 MegaMoE SE shared intermediate size must be a positive multiple of "
            f"moe_inter_dim={moe_inter_dim}, got {shared_intermediate}"
        )
    num_shared_experts = shared_intermediate // moe_inter_dim
    w1_w, w1_sf = _expand_shared_fp8_scale_to_mxfp8(
        w1_w, w1_s, 2 * shared_intermediate, dim
    )
    w2_w, w2_sf = _expand_shared_fp8_scale_to_mxfp8(
        w2_w, w2_s, dim, shared_intermediate
    )
    with torch.cuda.device(w1_w.device):
        shared_l1, shared_l2 = deep_gemm.transform_shared_weights_for_mega_moe_nvfp4(
            (w1_w, w1_sf), (w2_w, w2_sf)
        )
    return shared_l1, shared_l2, num_shared_experts


class GLM5MegaMoENVFP4(nn.Module):
    """Standalone native NVFP4 MegaMoE executor backed by DeepGEMM."""

    def __init__(self, cfg: GLM5MegaMoeCfg):
        super().__init__()
        self.cfg = cfg
        self._l1 = None
        self._l2 = None
        self._mega_group = None
        self._mega_buf = None
        self._mega_y: Optional[torch.Tensor] = None

    @classmethod
    def from_params(cls, *args, **kwargs) -> "GLM5MegaMoENVFP4":
        return cls(GLM5MegaMoeCfg.from_params(*args, **kwargs))

    def _shared_expert_count(self) -> int:
        return 0

    def _alloc_mega_buf(self, *, clone_key: object = None):
        cfg = self.cfg
        return get_or_create_mega_buf_nvfp4(
            self._mega_group,
            cfg.n_routed_experts,
            cfg.max_tokens_per_rank,
            cfg.n_activated_experts,
            cfg.dim,
            cfg.moe_inter_dim,
            num_shared_experts=self._shared_expert_count(),
            clone_key=clone_key,
        )

    def setup_weights_from_nvfp4(self, w1, s1, g1, w2, s2, g2):
        self._mega_group = _resolve_world_ep_group(self.cfg.ep_size)
        self._l1, self._l2 = prepare_native_nvfp4_weights(w1, s1, g1, w2, s2, g2)
        self._setup_buffer_and_warmup()

    def _parse_jit_warmup_tokens_override(self) -> list[int] | None:
        return parse_jit_warmup_tokens_override()

    def _warmup_enabled(self) -> bool:
        return mega_moe_jit_warmup_enabled()

    def _warmup_key(
        self,
        num_sms: int,
        max_tokens: int,
        override: list[int] | None,
    ) -> tuple:
        cfg = self.cfg
        return (
            "nvfp4",
            cfg.ep_size,
            cfg.n_routed_experts,
            cfg.n_activated_experts,
            cfg.dim,
            cfg.moe_inter_dim,
            max_tokens,
            num_sms,
            self._shared_expert_count(),
            None if override is None else tuple(override),
        )

    def _warmup_log_tag(self) -> str:
        return "GLM5 MegaMoE NVFP4"

    def _maybe_warmup_jit_once(self) -> None:
        if not self._warmup_enabled():
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{self._warmup_log_tag()} JIT warmup must not run inside CUDA graph capture"
            )

        import deep_gemm
        import torch.distributed as dist

        num_sms = int(deep_gemm.get_num_sms())
        max_tokens = int(self._mega_buf.num_max_tokens_per_rank)
        override = self._parse_jit_warmup_tokens_override()
        key = self._warmup_key(num_sms, max_tokens, override)
        if key in _WARMED:
            return
        counts = (
            clamp_token_counts(override, max_tokens)
            if override is not None
            else _nvfp4_jit_warmup_token_counts(self.cfg, num_sms, max_tokens)
        )
        if not counts:
            return
        rank = dist.get_rank(self._mega_group)
        if rank == 0:
            logger.info(
                "[%s] JIT warmup start: layer=%d tokens=[%s]",
                self._warmup_log_tag(),
                self.cfg.layer_id,
                format_token_counts(counts),
            )
        self._warmup_jit(counts)
        _WARMED.add(key)
        if rank == 0:
            logger.info(
                "[%s] JIT warmup done: layer=%d tokens=[%s]",
                self._warmup_log_tag(),
                self.cfg.layer_id,
                format_token_counts(counts),
            )

    def _warmup_jit(self, token_counts: list[int]) -> None:
        _run_jit_warmup(
            self.cfg,
            self._l1[0].device,
            token_counts,
            self.forward,
            group=self._mega_group,
        )

    def _setup_buffer_and_warmup(self) -> None:
        cfg = self.cfg
        self._mega_buf = self._alloc_mega_buf()
        self._mega_y = get_or_create_mega_output(
            _mega_output_capacity(self._mega_buf, cfg.max_tokens_per_rank),
            cfg.dim,
            torch.bfloat16,
            self._l1[0].device,
        )
        _log_init(
            "nvfp4",
            cfg.ep_rank,
            "Native NVFP4 MegaMoE: nvfp4_nvfp4_mega_moe, block=16, layer=%d",
            cfg.layer_id,
        )
        self._maybe_warmup_jit_once()

    def clone_for_cuda_graph(self, *, share_mega_buf: bool = False):
        if share_mega_buf and (self._mega_buf is None or self._mega_group is None):
            raise RuntimeError("Shared MegaMoE buffer must be initialized")
        clone = object.__new__(type(self))
        nn.Module.__init__(clone)
        clone.cfg = self.cfg
        clone._l1, clone._l2 = self._l1, self._l2
        clone._mega_group = self._mega_group
        clone._mega_buf = (
            self._mega_buf
            if share_mega_buf
            else self._alloc_mega_buf(clone_key=id(self._mega_buf))
        )
        clone._mega_y = torch.empty_like(self._mega_y)
        return clone

    def _maybe_pre_kernel_barrier(self, tokens: int) -> None:
        _run_pre_kernel_barrier(
            self.cfg,
            self._mega_group,
            self._l1[0].device,
            tokens,
        )

    def _pack_inputs(self, x, weights, indices, buf, tokens: int) -> None:
        pack_nvfp4_mega_moe_inputs(x, weights, indices, buf, tokens)

    def _forward_nvfp4(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *,
        activation_clamp: Optional[float],
        shared_l1: Optional[tuple[torch.Tensor, torch.Tensor]],
        shared_l2: Optional[tuple[torch.Tensor, torch.Tensor]],
        trace_prefix: str,
    ) -> torch.Tensor:
        import deep_gemm

        buf = self._mega_buf
        tokens = int(x.size(0))
        if tokens > buf.num_max_tokens_per_rank:
            raise ValueError(
                f"Input tokens={tokens} exceeds buffer capacity "
                f"{buf.num_max_tokens_per_rank}"
            )

        self._pack_inputs(x, weights, indices, buf, tokens)
        self._maybe_pre_kernel_barrier(tokens)
        _sync_cuda_graph_warmup_ranks(
            f"{trace_prefix}.layer{self.cfg.layer_id}.before_deepgemm",
            x.device,
        )
        y = self._mega_y[:tokens]
        kwargs = {}
        if shared_l1 is not None:
            kwargs["shared_l1_weights"] = shared_l1
            kwargs["shared_l2_weights"] = shared_l2
        deep_gemm.nvfp4_nvfp4_mega_moe(
            y,
            self._l1,
            self._l2,
            buf,
            recipe=(1, 1, 16),
            activation="swiglu",
            activation_clamp=activation_clamp,
            fast_math=False,
            **kwargs,
        )
        return y

    def forward(self, x, weights, indices, activation_clamp=None):
        return self._forward_nvfp4(
            x,
            weights,
            indices,
            activation_clamp=activation_clamp,
            shared_l1=None,
            shared_l2=None,
            trace_prefix="glm5.mega_moe_nvfp4",
        )


class GLM5MegaMoENVFP4SE(GLM5MegaMoENVFP4):
    """Run routed NVFP4 experts and dense shared FP8 expert in one DeepGEMM kernel."""

    def __init__(self, cfg: GLM5MegaMoeCfg):
        if cfg.n_activated_experts > 31:
            raise ValueError(
                f"mega_moe_se requires topk <= 31, got {cfg.n_activated_experts}"
            )
        super().__init__(cfg)
        self._num_shared_experts = 0
        self._shared_l1: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._shared_l2: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def _shared_expert_count(self) -> int:
        return self._num_shared_experts

    def _setup_buffer_and_warmup(self) -> None:
        if self._num_shared_experts == 0:
            return
        cfg = self.cfg
        self._mega_buf = self._alloc_mega_buf()
        self._mega_y = get_or_create_mega_output(
            _mega_output_capacity(self._mega_buf, cfg.max_tokens_per_rank),
            cfg.dim,
            torch.bfloat16,
            self._l1[0].device,
        )
        _log_init(
            "nvfp4_se",
            cfg.ep_rank,
            "Native NVFP4 MegaMoE SE: nvfp4_nvfp4_mega_moe + %d shared FP8, layer=%d",
            self._num_shared_experts,
            cfg.layer_id,
        )

    def setup_shared_expert_from_fp8(
        self,
        w1_w: torch.Tensor,
        w1_s: torch.Tensor,
        w2_w: torch.Tensor,
        w2_s: torch.Tensor,
    ) -> None:
        self._shared_l1, self._shared_l2, self._num_shared_experts = (
            prepare_shared_fp8_weights_for_nvfp4(
                w1_w,
                w1_s,
                w2_w,
                w2_s,
                self.cfg.dim,
                self.cfg.moe_inter_dim,
            )
        )
        self._setup_buffer_and_warmup()

    def _parse_jit_warmup_tokens_override(self) -> list[int] | None:
        return parse_mega_moe_se_jit_warmup_tokens_override()

    def _warmup_enabled(self) -> bool:
        return self._num_shared_experts > 0 and mega_moe_se_jit_warmup_enabled()

    def _warmup_log_tag(self) -> str:
        return "GLM5 MegaMoE NVFP4 SE"

    def maybe_warmup_fused_shared_jit_once(self) -> None:
        self._maybe_warmup_jit_once()

    def clone_for_cuda_graph(self, *, share_mega_buf: bool = False):
        clone = super().clone_for_cuda_graph(share_mega_buf=share_mega_buf)
        clone._shared_l1 = self._shared_l1
        clone._shared_l2 = self._shared_l2
        clone._num_shared_experts = self._num_shared_experts
        return clone

    def _pack_inputs(self, x, weights, indices, buf, tokens: int) -> None:
        if tokens == 0:
            block_m = 0
        else:
            import deep_gemm

            block_m = int(
                deep_gemm.get_block_m_for_mega_moe_nvfp4(
                    self.cfg.ep_size,
                    self.cfg.n_routed_experts,
                    buf.num_max_tokens_per_rank,
                    tokens,
                    self.cfg.n_activated_experts,
                )
            )
        pack_nvfp4_mega_moe_inputs(
            x,
            weights,
            indices,
            buf,
            tokens,
            shared_block_m=block_m,
            pack_shared_fp8=True,
        )

    def forward(self, x, weights, indices):
        return self._forward_nvfp4(
            x,
            weights,
            indices,
            activation_clamp=None,
            shared_l1=self._shared_l1,
            shared_l2=self._shared_l2,
            trace_prefix="glm5.mega_moe_nvfp4_se",
        )
