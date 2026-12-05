"""DeepGEMM ``fp8_fp4_mega_moe`` fused expert executor.

EP > 1 only. The Mega kernel fuses dispatch + L1 GEMM + SwiGLU + L2 GEMM +
combine into one kernel backed by a PyTorch symmetric-memory buffer for
NVLink communication. Requires SM100, PyTorch ≥ 2.9 (symmetric_memory),
DeepGEMM ≥ 2.5, and an initialised process group.

Selected by the fused-MoE factory when ``ep_size > 1`` and the Mega kernel is
available.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Dict

import torch

from rtp_llm.models_py.kernels.cuda.quant_layouts import (
    FP4_BLOCK,
    prepare_fp4_weight_scale_for_deepgemm,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import ExpertGatePayload
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
    _get_or_create_mega_buf,
    _get_or_create_mega_output,
    _mega_moe_available,
    estimate_mega_moe_symm_buffer_bytes,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.input_packer import (
    get_mega_moe_input_packer,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.jit_warmup import (
    clamp_token_counts,
    format_token_counts,
    generate_mega_moe_jit_token_counts,
    mega_moe_jit_warmup_enabled,
    parse_mega_moe_jit_warmup_tokens_override,
    resolve_mega_num_sms,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.warmup_sync import (
    sync_cuda_graph_warmup_ranks,
)
from rtp_llm.utils.model_weight import W

from .fp8_fp4_base import Fp8Fp4ExecutorBase, normalize_moe_w13_gate_up

_MEGA_MOE_JIT_WARMED_KEYS: set[tuple] = set()
_MEGA_MOE_NVCC_TMPDIR_ENV = "MEGA_MOE_NVCC_TMPDIR"
_MEGA_INTERMEDIATE_ALIGNMENT = 16 * FP4_BLOCK
_MMA_TYPE = "fp8xfp4"


@lru_cache(maxsize=None)
def _native_mega_intermediate_supported(
    group_size: int, num_experts: int, num_topk: int, hidden: int, intermediate: int
) -> bool:
    return (
        estimate_mega_moe_symm_buffer_bytes(
            group_size, num_experts, 384, num_topk, hidden, intermediate
        )
        is not None
    )


def _mega_intermediate_size(cfg) -> int:
    """Intermediate width the Mega kernel and its resident weights use.

    DeepGEMM bounds the symmetric buffer by a 384-token staging capacity. When
    the checkpoint intermediate exceeds what fits, the routed FP4 buffers are
    padded up to ``16 * FP4_BLOCK`` so the kernel sees a legal tile.
    """
    intermediate = int(cfg.moe_inter_dim)
    # Aligned widths never pad; unaligned ones pad only when DeepGEMM cannot
    # size a buffer for the native width.
    if intermediate % _MEGA_INTERMEDIATE_ALIGNMENT == 0 or (
        _native_mega_intermediate_supported(
            cfg.ep_size,
            cfg.physical_expert_num,
            cfg.n_activated_experts,
            cfg.dim,
            intermediate,
        )
    ):
        return intermediate
    return (
        (intermediate + _MEGA_INTERMEDIATE_ALIGNMENT - 1)
        // _MEGA_INTERMEDIATE_ALIGNMENT
        * _MEGA_INTERMEDIATE_ALIGNMENT
    )


def _mega_output_capacity(buf, requested_capacity: int) -> int:
    """Output rows must cover DeepGEMM's internally aligned token capacity."""
    capacity = max(int(requested_capacity), 1)
    aligned_capacity = getattr(buf, "num_max_tokens_per_rank", None)
    if aligned_capacity is not None:
        capacity = max(capacity, int(aligned_capacity))
    return capacity


def _mega_moe_rank_nvcc_tmpdir(rank: int) -> str:
    from rtp_llm.models_py.utils.deep_gemm_scratch import rank_nvcc_tmpdir

    return rank_nvcc_tmpdir(
        rank, "rtp_llm_mega_moe_nvcc", os.environ.get(_MEGA_MOE_NVCC_TMPDIR_ENV)
    )


def _activate_mega_moe_rank_nvcc_tmpdir(rank: int) -> tuple[str, str | None]:
    """Use a rank-local nvcc temp dir during MegaMoE warmup compilation."""

    previous_tmpdir = os.environ.get("TMPDIR")
    tmpdir = _mega_moe_rank_nvcc_tmpdir(rank)
    try:
        os.makedirs(tmpdir, exist_ok=True)
    except Exception:
        tmpdir = os.path.join(
            "/tmp",
            "rtp_llm_mega_moe_nvcc",
            f"rank_{int(rank)}",
        )
        os.makedirs(tmpdir, exist_ok=True)
    os.environ["TMPDIR"] = tmpdir
    return tmpdir, previous_tmpdir


def _restore_tmpdir(previous_tmpdir: str | None) -> None:
    if previous_tmpdir is None:
        os.environ.pop("TMPDIR", None)
    else:
        os.environ["TMPDIR"] = previous_tmpdir


def _get_validated_world_ep_group(cfg, dist):
    if not dist.is_initialized():
        raise RuntimeError("MegaMoE requires torch.distributed to be initialized")
    group = dist.group.WORLD
    actual_size = dist.get_world_size(group)
    actual_rank = dist.get_rank(group)
    if actual_size != cfg.ep_size or actual_rank != cfg.ep_rank:
        raise RuntimeError(
            "MegaMoE currently requires the EP group to equal WORLD: "
            f"runtime WORLD is rank {actual_rank}/{actual_size}, but "
            f"configuration EP is rank {cfg.ep_rank}/{cfg.ep_size}"
        )
    return group


def transform_mxfp4_routed_experts(
    w13: torch.Tensor,
    s13_raw: torch.Tensor,
    w2: torch.Tensor,
    s2_raw: torch.Tensor,
    *,
    source_inter: int,
    inter: int,
    moe_w1_layout: str,
    deep_gemm=None,
):
    """Production transform of checkpoint MXFP4 experts into the MegaMoE layout.

    Inputs are one rank's stacked experts as loaded: ``w13 [E, 2*I, D//2]``
    int8 and ``s13 [E, 2*I, D//32]`` UE8M0, ``w2 [E, D, I//2]`` int8 and
    ``s2 [E, D, I//32]`` UE8M0. Returns ``(l1_w, l1_sf, l2_w, l2_sf)``:

      L1 w [E, 2*inter, D//2] int8, gate/up interleaved with granularity 8 along N
      L1 sf int32 (``transform_sf_into_required_layout`` + UTCCP transpose)
      L2 w [E, D, inter//2] int8
      L2 sf int32

    When ``inter`` is padded above ``source_inter``, the tail of L1 and L2 is
    zero-filled with neutral UE8M0 scales, so the extra columns contribute
    exactly zero to the fused SwiGLU. L1 and L2 are transformed one after the
    other with the inputs released in between, keeping at most one input stack
    alive. The caller must not hold other references to the inputs.
    """
    if deep_gemm is None:
        import deep_gemm
    E = w13.shape[0]
    D = w2.shape[1]

    w13, s13_raw = normalize_moe_w13_gate_up(
        w13,
        s13_raw,
        source_inter,
        moe_w1_layout,
    )
    device = w13.device
    if inter != source_inter:
        padded_w13 = torch.zeros((E, 2 * inter, D // 2), dtype=torch.int8, device=device)
        padded_s13 = torch.empty(
            (E, 2 * inter, D // FP4_BLOCK),
            dtype=torch.float8_e8m0fnu,
            device=device,
        )
        padded_s13.view(torch.uint8).fill_(127)
        padded_w13[:, :source_inter].copy_(w13[:, :source_inter])
        padded_s13[:, :source_inter].copy_(s13_raw[:, :source_inter])
        padded_w13[:, inter : inter + source_inter].copy_(w13[:, source_inter:])
        padded_s13[:, inter : inter + source_inter].copy_(s13_raw[:, source_inter:])
        del w13, s13_raw
        w13, s13_raw = padded_w13, padded_s13
    s13_int = prepare_fp4_weight_scale_for_deepgemm(s13_raw, 2 * inter, D, E)
    del s13_raw
    torch.cuda.empty_cache()

    if inter != source_inter:
        padded_w2 = torch.zeros((E, D, inter // 2), dtype=torch.int8, device=device)
        padded_s2 = torch.empty(
            (E, D, inter // FP4_BLOCK),
            dtype=torch.float8_e8m0fnu,
            device=device,
        )
        padded_s2.view(torch.uint8).fill_(127)
        padded_w2[:, :, : source_inter // 2].copy_(w2)
        padded_s2[:, :, : source_inter // FP4_BLOCK].copy_(s2_raw)
        del w2, s2_raw
        w2, s2_raw = padded_w2, padded_s2
    s2_int = prepare_fp4_weight_scale_for_deepgemm(s2_raw, D, inter, E)
    del s2_raw
    torch.cuda.empty_cache()

    # Mega MoE transform: L1 gate/up interleave (gran=8 along N) +
    # both SFs UTCCP-transposed. Drop inputs immediately after.
    (l1_w, l1_sf), (l2_w, l2_sf) = deep_gemm.transform_weights_for_mega_moe(
        (w13, s13_int),
        (w2, s2_int),
    )
    del w13, s13_int, w2, s2_int
    torch.cuda.empty_cache()
    return l1_w, l1_sf, l2_w, l2_sf


class MegaMoeExecutor(Fp8Fp4ExecutorBase):
    execute_empty_inputs = True
    # The activation dispatch this executor's kernel consumes. The BF16
    # variant overrides both, so everything shared below -- buffer sizing, JIT
    # warmup bucket selection, capacity checks -- reads them from the class.
    mma_type = _MMA_TYPE
    use_fp8_dispatch = True

    @staticmethod
    def _intermediate_size(cfg) -> int:
        return _mega_intermediate_size(cfg)

    def _make_input_packer(self):
        return get_mega_moe_input_packer()

    @property
    def supports_gate_pack(self) -> bool:
        return (
            self._input_packer.name == "fused"
            and 1 <= self.cfg.n_activated_experts <= 32
        )

    @classmethod
    def check_conditions(cls, checker: Any, config) -> None:
        super().check_conditions(checker, config)
        checker.check(config.ep_size > 1)
        checker.check(config.world_size == config.ep_size)
        checker.check(config.world_rank == config.ep_rank)
        checker.check(_mega_moe_available())

    def setup_weights(self, layer_weights: Dict) -> None:
        """Keep the MegaMoE-resident weights and register the symm-mem buffer."""
        import deep_gemm
        import torch.distributed as dist

        cfg = self.cfg
        D = cfg.dim
        inter = self._intermediate_size(cfg)
        device = self._transform_routed_weights(layer_weights, deep_gemm, inter)

        # (4) Allocate the symmetric-memory buffer.  Uses
        # ``torch.distributed.group.WORLD`` because our DP+EP layout has
        # ``ep_size == world_size`` — every rank holds a distinct 64/256
        # slice.  ``num_max_tokens_per_rank`` caps per-rank token count
        # fed into the MoE; bounded from ``max_tokens_per_rank`` (plumbed
        # from the runtime token budget). The library aligns this internally
        # using ``get_token_alignment_for_mega_moe()``.
        group = _get_validated_world_ep_group(cfg, dist)
        self._mega_group = group
        # Symm buffer is single-layer staging — share one across all
        # MoE layers via the module-level cache (see _get_or_create_mega_buf).
        self._mega_buf = _get_or_create_mega_buf(
            group=group,
            num_experts=cfg.physical_expert_num,
            num_max_tokens_per_rank=max(cfg.max_tokens_per_rank, 1),
            num_topk=cfg.n_activated_experts,
            hidden=D,
            intermediate_hidden=inter,
            use_fp8_dispatch=self.use_fp8_dispatch,
            activation="swiglu",
            mma_type=self.mma_type,
        )
        # Single-layer staging output. All MoE layers execute sequentially, so one
        # process-local buffer is enough and avoids O(layers) persistent memory.
        self._mega_y = _get_or_create_mega_output(
            _mega_output_capacity(self._mega_buf, cfg.max_tokens_per_rank),
            D,
            torch.bfloat16,
            device,
        )
        self._input_packer = self._make_input_packer()
        self._maybe_warmup_jit_once()

    def _transform_routed_weights(
        self, layer_weights: Dict, deep_gemm, inter: int
    ) -> torch.device:
        """Move this layer's EP-local MXFP4 experts into the MegaMoE layout.

        Routed weights arrive as already-EP-sliced stacks (the loader handles
        rank slicing). They are popped so the only references kept alive are
        the kernel-consumable l1/l2 buffers.
        """
        cfg = self.cfg
        l1_w, l1_sf, l2_w, l2_sf = transform_mxfp4_routed_experts(
            layer_weights.pop(W.moe_w1),
            layer_weights.pop(W.moe_s1),
            layer_weights.pop(W.moe_w2),
            layer_weights.pop(W.moe_s2),
            source_inter=cfg.moe_inter_dim,
            inter=inter,
            moe_w1_layout=cfg.moe_w1_layout,
            deep_gemm=deep_gemm,
        )
        # Stash as plain attributes (not Parameters — the kernel reads
        # raw int8/int32 buffers with no autograd).
        self._mega_l1_w = l1_w
        self._mega_l1_sf = l1_sf
        self._mega_l2_w = l2_w
        self._mega_l2_sf = l2_sf
        return l1_w.device

    def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
        return (
            self._mega_l1_w,
            self._mega_l1_sf,
            self._mega_l2_w,
            self._mega_l2_sf,
        )

    def _resolve_jit_warmup_token_counts(
        self, num_sms: int, deep_gemm=None
    ) -> list[int]:
        cfg = self.cfg
        # Use the logical model/runtime token cap, not DeepGEMM's internally
        # aligned buffer capacity.  The JIT key is driven by request-visible T
        # buckets; the aligned capacity only needs to be large enough to hold
        # those representatives.
        max_tokens_per_rank = int(cfg.max_tokens_per_rank)
        override = parse_mega_moe_jit_warmup_tokens_override()
        if override is not None:
            return clamp_token_counts(override, max_tokens_per_rank)
        get_block_m = getattr(deep_gemm, "get_block_m_for_mega_moe", None)
        block_m_resolver = None
        if callable(get_block_m):
            block_m_resolver = lambda tokens: get_block_m(
                cfg.ep_size,
                cfg.physical_expert_num,
                max_tokens_per_rank,
                tokens,
                cfg.n_activated_experts,
                self.mma_type,
            )
        return generate_mega_moe_jit_token_counts(
            num_ranks=cfg.ep_size,
            num_experts=cfg.physical_expert_num,
            num_experts_per_rank=cfg.n_local_experts,
            num_topk=cfg.n_activated_experts,
            intermediate_hidden=self._intermediate_size(cfg),
            num_sms=num_sms,
            max_tokens_per_rank=max_tokens_per_rank,
            include_cap=cfg.warmup_include_capacity,
            block_m_resolver=block_m_resolver,
        )

    def _maybe_warmup_jit_once(self) -> None:
        if not mega_moe_jit_warmup_enabled():
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE JIT warmup must not run inside CUDA graph capture"
            )

        import deep_gemm
        import torch.distributed as dist

        cfg = self.cfg
        num_sms = resolve_mega_num_sms(deep_gemm, self._mega_l1_w.device)
        token_counts = self._resolve_jit_warmup_token_counts(num_sms, deep_gemm)
        if not token_counts:
            return

        max_tokens_per_rank = int(cfg.max_tokens_per_rank)
        warmup_key = (
            cfg.ep_size,
            cfg.physical_expert_num,
            cfg.n_local_experts,
            cfg.n_activated_experts,
            cfg.dim,
            cfg.moe_inter_dim,
            max_tokens_per_rank,
            cfg.swiglu_limit,
            cfg.route_scale,
            num_sms,
            tuple(token_counts),
            self.supports_gate_pack,
        )
        if warmup_key in _MEGA_MOE_JIT_WARMED_KEYS:
            return

        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            logging.info(
                "[MegaMoE] JIT warmup start: layer=%d tokens=[%s] "
                "max_tokens_per_rank=%d ep=%d experts=%d topk=%d hidden=%d "
                "intermediate=%d route_scale=%g num_sms=%d",
                cfg.layer_id,
                format_token_counts(token_counts),
                max_tokens_per_rank,
                cfg.ep_size,
                cfg.physical_expert_num,
                cfg.n_activated_experts,
                cfg.dim,
                cfg.moe_inter_dim,
                cfg.route_scale,
                num_sms,
            )
        tmpdir, previous_tmpdir = _activate_mega_moe_rank_nvcc_tmpdir(rank)
        try:
            if rank == 0:
                logging.info("[MegaMoE] rank-local nvcc TMPDIR=%s", tmpdir)
            self.warmup_jit(token_counts)
        finally:
            _restore_tmpdir(previous_tmpdir)
        _MEGA_MOE_JIT_WARMED_KEYS.add(warmup_key)
        if rank == 0:
            logging.info(
                "[MegaMoE] JIT warmup done: layer=%d tokens=[%s]",
                cfg.layer_id,
                format_token_counts(token_counts),
            )

    @torch.inference_mode()
    def warmup_jit(self, token_counts: list[int]) -> None:
        """Compile MegaMoE JIT buckets with synthetic rank-local tokens."""
        if not mega_moe_jit_warmup_enabled():
            return
        import torch.distributed as dist

        cfg = self.cfg
        device = self._mega_l1_w.device
        max_tokens = max(token_counts)
        x = torch.zeros((max_tokens, cfg.dim), dtype=torch.bfloat16, device=device)
        weights = torch.zeros(
            (max_tokens, cfg.n_activated_experts),
            dtype=torch.float32,
            device=device,
        )
        local_expert_ids = cfg.local_expert_start + torch.arange(
            cfg.n_activated_experts, dtype=torch.long, device=device
        ) % max(cfg.n_local_experts, 1)
        indices = local_expert_ids.view(1, -1).expand(max_tokens, -1).contiguous()
        scores = torch.zeros(
            (max_tokens, cfg.n_routed_experts),
            dtype=torch.bfloat16,
            device=device,
        )
        bias = torch.zeros(
            cfg.n_routed_experts,
            dtype=torch.float32,
            device=device,
        )
        input_ids = torch.zeros(max_tokens, dtype=torch.long, device=device)
        tid2eid = local_expert_ids.view(1, -1).contiguous()

        for token_count in token_counts:
            dist.barrier()
            self.forward(
                x[:token_count],
                weights[:token_count],
                indices[:token_count],
            )
            torch.cuda.synchronize(device)
            if (
                self.supports_gate_pack
                and cfg.physical_expert_num == cfg.n_routed_experts
            ):
                self.forward_gate_pack(
                    x[:token_count],
                    ExpertGatePayload(
                        scores=scores[:token_count],
                        topk=cfg.n_activated_experts,
                        score_func="sqrtsoftplus",
                        route_scale=cfg.route_scale,
                        bias=bias,
                    ),
                )
                torch.cuda.synchronize(device)
                self.forward_gate_pack(
                    x[:token_count],
                    ExpertGatePayload(
                        scores=scores[:token_count],
                        topk=cfg.n_activated_experts,
                        score_func="sqrtsoftplus",
                        route_scale=cfg.route_scale,
                        input_ids=input_ids[:token_count],
                        tid2eid=tid2eid,
                    ),
                )
                torch.cuda.synchronize(device)
        dist.barrier()

    def _validate_capacity(self, tokens: int) -> None:
        buf = self._mega_buf
        if tokens > buf.num_max_tokens_per_rank:
            raise RuntimeError(
                f"Mega MoE input tokens={tokens} exceeds num_max_tokens_per_rank="
                f"{buf.num_max_tokens_per_rank} (derived from max_seq_len / "
                f"max_tokens_per_rank). Raise the budget at startup."
            )
        if tokens > self._mega_y.size(0):
            raise RuntimeError(
                f"Mega MoE output buffer rows={self._mega_y.size(0)} is smaller "
                f"than input tokens={tokens}. This indicates inconsistent aligned "
                "MegaMoE buffer sizing."
            )

    def _launch(self, y: torch.Tensor, tokens: int, device: torch.device) -> None:
        import deep_gemm

        sync_cuda_graph_warmup_ranks(
            f"moe.mega_moe.layer{self.cfg.layer_id}.before_deepgemm",
            device,
        )
        deep_gemm.fp8_fp4_mega_moe(
            y,
            (self._mega_l1_w, self._mega_l1_sf),
            (self._mega_l2_w, self._mega_l2_sf),
            self._mega_buf,
            recipe=(1, 1, FP4_BLOCK),
            activation="swiglu",
            activation_clamp=(
                self.cfg.swiglu_limit if self.cfg.swiglu_limit > 0 else None
            ),
            fast_math=True,
        )

    def forward(
        self,
        x: torch.Tensor,  # [T, D] BF16 local-rank tokens
        weights: torch.Tensor,  # [T, topk] FP32 router weights
        indices: torch.Tensor,  # [T, topk] int64 GLOBAL expert IDs
    ) -> torch.Tensor:
        """Run the fused DeepGEMM Mega MoE kernel: dispatch + L1 GEMM +
        SwiGLU + L2 GEMM + combine — all fused, symm-mem backed.

        Returns the combined routed-expert output in BF16.  The MoE epilogue
        owns the final routed+shared cast.
        """
        T = x.size(0)
        buf = self._mega_buf
        self._validate_capacity(T)

        # ``deep_gemm.fp8_fp4_mega_moe`` is a peer-symmetric NVLink collective:
        # every rank in ``buf.group`` MUST enter the kernel together. The kernel
        # is symmetric — each rank both *dispatches* its ``T`` local tokens to
        # peers' experts AND *hosts* its local-expert slice to compute peers'
        # tokens routed to it.  Skipping a rank with ``T == 0`` (e.g. an EP/CP
        # rank that holds no input tokens for a given batch shape) does two
        # things, both bad:
        #   1. Strands the routed-expert work that peers dispatched to its
        #      local experts -> peers see zero contribution from those experts
        #      (silent wrong output).
        #   2. Triggers NVLink barrier timeout in the surviving peers
        #      (``deep_gemm/include/deep_gemm/comm/barrier.cuh:72``,
        #      ``DG_DEVICE_ASSERT(false and "NVLink barrier timeout")``) ->
        #      kernel-side ``asm("trap;")`` -> SIGTRAP after 30 s.  The trap is
        #      what surfaces as the prod ``CUDA_ERROR_LAUNCH_FAILED`` (719)
        #      cascading from ``sm100_fp8_fp4_mega_moe_impl``.
        # Therefore: always pack and always call the kernel, even when local
        # ``T == 0``.  ``pack`` becomes a no-op (zero-row slices), ``y[:0]``
        # signals ``num_tokens=0`` so this rank's dispatch loop iterates zero
        # times, and the rank still participates as expert host.  No control
        # flow depending on a GPU-side scalar -> CUDA-graph-capture safe.
        self._input_packer.pack(x, weights, indices, buf, T)
        y = self._mega_y[:T]
        self._launch(y, T, x.device)
        return y

    def forward_gate_pack(
        self,
        x: torch.Tensor,
        gate_payload: ExpertGatePayload,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route and pack directly into the MegaMoE symmetric buffer."""

        if not self.supports_gate_pack:
            raise RuntimeError("MegaMoE fused gate packing requires the fused packer")
        tokens = x.size(0)
        self._validate_capacity(tokens)
        weights, indices = self._pack_gate_inputs(x, gate_payload, tokens)
        y = self._mega_y[:tokens]
        self._launch(y, tokens, x.device)
        return y, weights, indices

    def _pack_gate_inputs(
        self, x: torch.Tensor, gate_payload: ExpertGatePayload, tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buf = self._mega_buf
        weights = buf.topk_weights[:tokens]
        indices = buf.topk_idx[:tokens]
        if gate_payload.score_func == "softmax":
            from rtp_llm.models_py.triton_kernels.moe.softmax_gate_pack import (
                fused_pack_mega_moe_softmax_inputs,
            )

            if (
                gate_payload.bias is not None
                or gate_payload.input_ids is not None
                or gate_payload.tid2eid is not None
                or gate_payload.route_scale != 1.0
            ):
                raise ValueError(
                    "Softmax gate pack requires unmodified normalized routing"
                )
            fused_pack_mega_moe_softmax_inputs(
                x,
                gate_payload.scores,
                buf.x[:tokens],
                buf.x_sf[:tokens],
                indices,
                weights,
                topk=gate_payload.topk,
            )
            return weights, indices

        from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (
            fused_pack_mega_moe_gate_inputs,
        )

        fused_pack_mega_moe_gate_inputs(
            x,
            gate_payload.scores,
            buf.x[:tokens],
            buf.x_sf[:tokens],
            indices,
            weights,
            topk=gate_payload.topk,
            score_func=gate_payload.score_func,
            route_scale=gate_payload.route_scale,
            norm_eps=gate_payload.norm_eps,
            bias=gate_payload.bias,
            input_ids=gate_payload.input_ids,
            tid2eid=gate_payload.tid2eid,
        )
        return weights, indices
