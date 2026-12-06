"""DeepSeek-V4 standalone Transformer.

Top-level model: embed -> hc-expand -> N Blocks -> hc_head -> lm_head.

Mirrors `inference/model.py:Transformer` for TP=1 (full vocab embed/lm_head,
all experts on one device). Used to validate end-to-end correctness with
mock per-layer KV cache before wiring into RTP-LLM's GptModelBase.
"""

import copy
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.base.common.embedding import EmbeddingTorch
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.block import Block
from rtp_llm.models_py.modules.dsv4.cp import CPContext, build_cp_context
from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
    FlashInferSparseMlaWorkspace,
)
from rtp_llm.models_py.modules.dsv4.hc import build_hc_head
from rtp_llm.models_py.modules.dsv4.pipeline import Dsv4StagePlan
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    synchronized_moe_chunk_plan,
)

_TRUE_ENV_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_ENV_VALUES = frozenset(("0", "false", "no", "off", ""))


def _optional_env_bool(name: str) -> Optional[bool]:
    if name not in os.environ:
        return None
    value = os.environ[name].strip().lower()
    if value in _TRUE_ENV_VALUES:
        return True
    if value in _FALSE_ENV_VALUES:
        return False
    raise RuntimeError(
        f"{name} must be one of {sorted(_TRUE_ENV_VALUES | _FALSE_ENV_VALUES)}, "
        f"got {os.environ[name]!r}"
    )


@dataclass
class V4Args:
    # geometry
    vocab_size: int = 129280
    dim: int = 4096
    n_heads: int = 64
    n_layers: int = 43
    n_mtp_layers: int = 1
    # attention
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    kernel_tokens_per_block: int = 128
    compress_ratios: List[int] = field(
        default_factory=lambda: [0, 0] + [4, 128] * 20 + [4, 0]
    )
    # rope
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    original_seq_len: int = 65536
    # indexer
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    # moe
    moe_inter_dim: int = 2048
    n_routed_experts: int = 256
    n_physical_experts: Optional[int] = None
    n_shared_experts: int = 1
    moe_strategy: str = "auto"
    moe_rank_layout: Optional[RankLayout] = None
    stage_plan: Optional[Dsv4StagePlan] = None
    n_activated_experts: int = 6
    score_func: str = "sqrtsoftplus"
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    n_hash_layers: int = 3
    # mhc
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # general
    norm_eps: float = 1e-6
    # runtime
    max_batch_size: int = 4
    max_seq_len: int = 4096
    # Peak per-rank token count that the routed-MoE path must budget
    # for (Mega MoE's symmetric-memory dispatch buffer is sized from
    # this at init).  Defaults to ``max_seq_len`` downstream when not
    # explicitly set; kept separate so non-MoE engines can leave the
    # buffer small.
    max_tokens_per_rank: int = 8192
    # parallelism (S7 scaffold — currently unused; populated from
    # ParallelismConfig in deepseek_v4_model.py and threaded down so
    # downstream patches can shard without re-wiring the constructor.)
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    world_size: int = 1
    world_rank: int = 0
    # Physical MoE topology. CP repurposes the TP group for sequence
    # parallelism, so ``tp_size`` above is attention-facing (1 under CP) while
    # executors that own their communication need the physical group.
    moe_tp_size: int = 1
    moe_tp_rank: int = 0
    moe_cp_enabled: bool = False
    moe_cp_size: int = 1
    is_decode_role: bool = False
    # Dedicated DSpARK prefill workers only project target features into the
    # draft SWA pools; they do not construct proposal, FFN, or mHC modules.
    commit_only: bool = False
    # KV-cache dtype switch.  True selects ``AttentionFP8`` (paged 584B
    # SWA/CSA/HCA pools, FlashMLA dual-pool decode); False keeps the BF16
    # ``Attention`` path. Resolved from
    # ``attn_config.kv_cache_dtype == KvCacheDataType.FP8`` in
    # ``DeepSeekV4Model._args_from_model_config`` — production is FP8, so
    # the default reflects that; the BF16 path remains supported for
    # debugging by callers that pass ``fp8_kv_cache=False`` explicitly.
    fp8_kv_cache: bool = True


def _block_kwargs(
    layer_id: int,
    args: V4Args,
    layer_weights: Optional[Dict[str, torch.Tensor]],
    commit_only: bool = False,
) -> Dict:
    """Kwargs common to Block construction.

    ``compress_ratios`` is sized ``n_layers + n_mtp_layers`` (44 for
    V4-Flash default) so ``compress_ratios[layer_id]`` works directly.
    """
    return dict(
        layer_id=layer_id,
        dim=args.dim,
        n_heads=args.n_heads,
        q_lora_rank=args.q_lora_rank,
        head_dim=args.head_dim,
        rope_head_dim=args.rope_head_dim,
        o_lora_rank=args.o_lora_rank,
        o_groups=args.o_groups,
        window_size=args.window_size,
        compress_ratio=args.compress_ratios[layer_id],
        compress_rope_theta=args.compress_rope_theta,
        rope_theta=args.rope_theta,
        rope_factor=args.rope_factor,
        beta_fast=args.beta_fast,
        beta_slow=args.beta_slow,
        original_seq_len=args.original_seq_len,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        index_n_heads=args.index_n_heads,
        index_head_dim=args.index_head_dim,
        index_topk=args.index_topk,
        moe_inter_dim=args.moe_inter_dim,
        n_routed_experts=args.n_routed_experts,
        n_physical_experts=args.n_physical_experts,
        n_activated_experts=args.n_activated_experts,
        n_shared_experts=args.n_shared_experts,
        moe_strategy=args.moe_strategy,
        score_func=args.score_func,
        route_scale=args.route_scale,
        swiglu_limit=args.swiglu_limit,
        n_hash_layers=args.n_hash_layers,
        vocab_size=args.vocab_size,
        hc_mult=args.hc_mult,
        hc_sinkhorn_iters=args.hc_sinkhorn_iters,
        hc_eps=args.hc_eps,
        norm_eps=args.norm_eps,
        layer_weights=layer_weights,
        tp_size=args.tp_size,
        tp_rank=args.tp_rank,
        ep_size=args.ep_size,
        ep_rank=args.ep_rank,
        world_size=args.world_size,
        world_rank=args.world_rank,
        moe_tp_size=args.moe_tp_size,
        moe_tp_rank=args.moe_tp_rank,
        moe_cp_enabled=args.moe_cp_enabled,
        moe_cp_size=args.moe_cp_size,
        max_tokens_per_rank=args.max_tokens_per_rank,
        is_decode_role=args.is_decode_role,
        fp8_kv_cache=args.fp8_kv_cache,
        commit_only=commit_only,
    )


class ShardedEmbeddingTorch(EmbeddingTorch):
    """TP-aware embedding preserving zero-overhead fast path when unsharded."""

    def __init__(
        self,
        weight: torch.Tensor,
        full_dim: int,
        *,
        expected_tp_size: Optional[int] = None,
    ) -> None:
        super().__init__(weight)
        self.full_dim = int(full_dim)
        local_dim = int(weight.size(-1))
        if weight.dim() == 2 and local_dim != self.full_dim:
            if local_dim <= 0 or self.full_dim % local_dim != 0:
                raise ValueError(
                    "DSV4 TP embedding shard has incompatible hidden size: "
                    f"local={local_dim} dim={self.full_dim}"
                )
            shard_count = self.full_dim // local_dim
            if expected_tp_size is not None and shard_count != int(expected_tp_size):
                raise ValueError(
                    f"DSV4 TP embedding shard count {shard_count} does not match "
                    f"attention TP size {expected_tp_size}"
                )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        h = super().forward(input)
        if h.size(-1) == self.full_dim:
            return h
        local_dim = h.size(-1)
        if local_dim <= 0 or self.full_dim % local_dim != 0:
            raise ValueError(
                "DSV4 TP embedding shard has incompatible hidden size: "
                f"local={local_dim} dim={self.full_dim}"
            )
        from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

        shard_count = self.full_dim // local_dim
        flat = h.reshape(-1, local_dim).contiguous()
        gathered = all_gather(flat, group=Group.TP)
        if gathered.size(0) != shard_count * flat.size(0):
            raise ValueError(
                "DSV4 TP embedding all_gather row count mismatch: "
                f"got {gathered.size(0)}, expected {shard_count * flat.size(0)}"
            )
        return (
            gathered.view(shard_count, flat.size(0), local_dim)
            .transpose(0, 1)
            .contiguous()
            .view(*h.shape[:-1], self.full_dim)
        )


def _build_block(
    layer_id: int,
    args: V4Args,
    layer_weights: Optional[Dict[str, torch.Tensor]] = None,
    commit_only: bool = False,
    attn_workspace: Optional[FlashInferSparseMlaWorkspace] = None,
    moe_workspace: Optional[MoeWorkspace] = None,
    cache_layer_id: Optional[int] = None,
) -> Block:
    try:
        moe_rank_layout = args.moe_rank_layout
    except AttributeError:
        moe_rank_layout = None
    return Block(
        **_block_kwargs(layer_id, args, layer_weights, commit_only=commit_only),
        attn_workspace=attn_workspace,
        moe_workspace=moe_workspace,
        cache_layer_id=cache_layer_id,
        moe_rank_layout=moe_rank_layout,
    )


class V4Transformer(nn.Module):
    """Build and execute DeepSeek-V4 blocks owned by this model stage."""

    def __init__(
        self,
        args: V4Args,
        mw,
        *,
        attn_workspace: Optional[FlashInferSparseMlaWorkspace] = None,
        moe_workspace: Optional[MoeWorkspace] = None,
    ):
        """``mw`` is the framework's ``ModelWeights`` (with ``.global_weights``
        ``Dict[str, Tensor]`` keyed by ``W.*`` enum and ``.weights[layer_id]``
        per-layer dicts).  Required — every dsv4 sub-module reads its
        weights from ``mw`` at construction; there is no unit-test path
        that constructs the transformer with empty weights."""
        super().__init__()
        self.args = args
        self.max_seq_len = args.max_seq_len
        self.hc_mult = args.hc_mult
        self.commit_only = bool(getattr(args, "commit_only", False))
        try:
            stage_plan = args.stage_plan
        except AttributeError:
            stage_plan = None
        self.stage_plan = stage_plan or Dsv4StagePlan(
            range(args.n_layers), args.n_layers
        )
        # Surface ``fp8_kv_cache`` as a top-level attr so
        # ``prefill/forward.py`` and ``DeepSeekV4Model.prepare_fmha_impl``
        # can dispatch via ``v4.fp8_kv_cache`` without reading args.
        self.fp8_kv_cache = args.fp8_kv_cache

        from rtp_llm.utils.model_weight import W

        gw = mw.global_weights
        self._mega_csa_runtime = None
        self._mega_decode_enabled = False
        embedding_weight = None
        if not self.commit_only and self.stage_plan.owns_embedding:
            embedding_weight = gw[W.embedding]
        if embedding_weight is not None and not self.stage_plan.partitioned:
            # Process-level deployment override, intentionally outside V4Args.
            # Set it consistently in each worker's environment.
            mega_request = _optional_env_bool("DSV4_MEGA")
            # SWA-only MTP/DSpark drafts share the process switch, but have no
            # Mega sublayers to initialize or require from the runtime.
            if mega_request is not False and any(args.compress_ratios[: args.n_layers]):
                from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_support import (
                    mega_decode_unavailable_reason,
                )

                unavailable_reason = mega_decode_unavailable_reason(
                    args,
                    embedding_weight.device,
                )
                if unavailable_reason is not None and mega_request is True:
                    raise RuntimeError(
                        f"DSV4_MEGA=1 is unsupported: {unavailable_reason}"
                    )
                if unavailable_reason is not None:
                    logging.info(
                        "DSV4 Mega decode is unavailable; using the ordinary path: %s",
                        unavailable_reason,
                    )
                else:
                    self._mega_decode_enabled = True
                    logging.info(
                        "DSV4 Mega attention decode enabled on %s (TP1, dim=%d); "
                        "set DSV4_MEGA=0 to disable",
                        embedding_weight.device,
                        args.dim,
                    )

        self._attn_workspace = (
            attn_workspace
            if attn_workspace is not None
            else FlashInferSparseMlaWorkspace()
        )
        self._moe_workspace = (
            moe_workspace if moe_workspace is not None else MoeWorkspace()
        )
        weight_ids = self.stage_plan.weight_indices(len(mw.weights))
        self.layers = nn.ModuleList(
            [
                _build_block(
                    global_id,
                    args,
                    layer_weights=mw.weights[weight_id],
                    commit_only=self.commit_only,
                    attn_workspace=self._attn_workspace,
                    moe_workspace=self._moe_workspace,
                    cache_layer_id=cache_id,
                )
                for cache_id, (global_id, weight_id) in enumerate(
                    zip(self.stage_plan.layer_ids, weight_ids)
                )
            ]
        )
        self._defrag_before_large_prefill = False
        for layer in self.layers:
            try:
                if layer.defrag_on_large_prefill:
                    self._defrag_before_large_prefill = True
                    break
            except AttributeError:
                continue

        # MTP draft is a separate model (``DeepSeekV4MtpModel``) that
        # holds its own V4Transformer — no MTP layers live on the main
        # model's transformer.  ``args.n_mtp_layers`` exists only to
        # surface that contract via an assert.
        assert args.n_mtp_layers == 0, (
            "V4Transformer does not host MTP layers; the draft is a "
            "separate DeepSeekV4MtpModel instance."
        )

        # Draft commit-only and interior stages materialize only the
        # boundaries they execute.
        if embedding_weight is None:
            self.embed = None
        else:
            # ``EmbeddingTorch`` keeps ``self.weight`` as a plain attribute (no
            # ``nn.Parameter``); the framework dict supplies the real tensor.
            try:
                attn_tp_size = int(args.tp_size or 1)
            except AttributeError:
                attn_tp_size = 1
            if (
                torch.is_tensor(embedding_weight)
                and embedding_weight.dim() == 2
                and int(embedding_weight.size(-1)) != int(args.dim)
            ):
                self.embed = ShardedEmbeddingTorch(
                    embedding_weight,
                    args.dim,
                    expected_tp_size=attn_tp_size,
                )
            else:
                self.embed = EmbeddingTorch(embedding_weight)
        self.norm = None
        self.head_weight = None
        self.head_hc = None
        if not self.commit_only and self.stage_plan.owns_head:
            self.norm = RMSNorm(gw[W.final_ln_gamma], args.norm_eps)
            if self._mega_decode_enabled:
                from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_csa_runtime import (
                    MegaCSARuntime,
                )

                self._mega_csa_runtime = MegaCSARuntime()
                for layer, weight_id in zip(self.layers, weight_ids):
                    layer.enable_mega_csa(self._mega_csa_runtime, mw.weights[weight_id])
                    layer.enable_mega_hca(self._mega_csa_runtime, mw.weights[weight_id])

            # LM head — plain weight matrix [vocab_size, dim].  Accept either
            # BF16 (ckpt-native) or FP32 (legacy path).
            self.head_weight = gw[W.lm_head]
            if self.head_weight.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(
                    f"DSV4 lm_head must be FP32 or BF16, got {self.head_weight.dtype}"
                )
            self.head_hc = build_hc_head(
                gw[W.v4_hc_head_fn],
                gw[W.v4_hc_head_base],
                gw[W.v4_hc_head_scale],
                dim=args.dim,
                hc_mult=args.hc_mult,
                norm_eps=args.norm_eps,
                hc_eps=args.hc_eps,
            )

        self.register_buffer("_mtp_hidden_buffer", None, persistent=False)
        self.register_buffer("_mtp_last_hidden_buffer", None, persistent=False)
        self._mtp_hidden_valid_tokens = 0
        self._mtp_last_hidden_valid_tokens = 0
        # Max-sized per-forward prefill workspace dims (plain ints; not buffers).
        # Filled by ``_bind_prefill_workspace_dims`` at init; read by
        # ``forward_layers`` to build a per-forward ``PrefillWorkspace``.
        self._prefill_ws_q_rows = 0
        self._prefill_ws_q_dim = 0
        self._prefill_ws_full_rows = 0
        # Separate CP gather widths for the concurrent compressor gathers — each
        # backs a dedicated workspace buffer pair:
        #   main / indexer — back-to-back on the compressor side stream.
        self._prefill_ws_main_w = 0
        self._prefill_ws_idx_w = 0

        # DSpARK target-feature export. The target model config fills this
        # with 0-based layer ids (V4-Flash uses 40/41/42); the empty tuple is
        # the no-auxiliary-tensor default for ordinary inference and MTP.
        self.capture_aux_hidden_layer_ids: tuple[int, ...] = ()

    def set_aux_hidden_capture_layer_ids(self, layer_ids: Sequence[int]) -> None:
        """Configure target residual-stream layers exported to DSpARK.

        Each selected layer is reduced over the mHC axis *after* that layer,
        matching the reference model's ``h.mean(dim=-2)`` semantics. Capture
        order follows ``layer_ids`` rather than model traversal order.
        """
        capture_ids = tuple(int(layer_id) for layer_id in layer_ids)
        if len(set(capture_ids)) != len(capture_ids):
            raise ValueError(
                "DSpARK auxiliary hidden capture layer ids must be unique, "
                f"got {capture_ids}"
            )
        try:
            stage = self.stage_plan
        except AttributeError:
            stage = None
        owned_layers = stage.layer_ids if stage is not None else range(len(self.layers))
        invalid_ids = [
            layer_id for layer_id in capture_ids if layer_id not in owned_layers
        ]
        if invalid_ids:
            raise ValueError(
                "DSpARK auxiliary hidden capture layer ids are out of range: "
                f"invalid={invalid_ids}, owned_layers={owned_layers}"
            )
        self.capture_aux_hidden_layer_ids = capture_ids

    def capture_aux_hidden(self, layer_id: int, hidden: torch.Tensor) -> None:
        """Write one selected layer's mean-pooled hidden into the shared
        runtime buffer.

        In DSpARK mode the buffer rows are ``[T, len(capture_ids)*dim]``;
        the segment index is the layer's position in
        ``capture_aux_hidden_layer_ids`` (capture order follows the
        configured ids, not model traversal order). ``hidden`` is
        ``[T, hc, H]`` in prefill and ``[B, S, hc, H]`` in decode/verify; the
        mHC lane is mean-reduced and token rows are flattened. The ``copy_``
        into the fixed-address registered buffer keeps the write inside a
        captured CUDA graph, mirroring ``_write_mtp_hidden_buffer``. In CP
        prefill the rows intentionally stay rank-local zigzag order — the
        same semantics as the MTP pre-hc rows in this buffer.
        """
        try:
            segment = self.capture_aux_hidden_layer_ids.index(layer_id)
        except ValueError:
            return
        buf = self._mtp_hidden_buffer
        assert buf is not None, (
            "DSpARK aux capture requires the shared MTP hidden buffer; "
            "the target model must request it before binding runtime buffers"
        )
        pooled = hidden.mean(dim=-2)
        flat = pooled.reshape(-1, pooled.size(-1))
        rows, dim = flat.shape
        assert (segment + 1) * dim <= buf.size(1), (
            f"aux segment overflow: segment={segment} dim={dim} "
            f"row_width={buf.size(1)}"
        )
        assert rows <= buf.size(
            0
        ), f"_mtp_hidden_buffer overflow: T={rows} > cap={buf.size(0)}"
        buf[:rows, segment * dim : (segment + 1) * dim].copy_(flat)

    def _note_aux_hidden_rows(self, rows: int, is_cuda_graph: bool) -> None:
        """Row accounting for the per-layer aux writes of one forward.

        Same contract as ``_write_mtp_hidden_buffer``: the Python-side valid
        count is only advanced outside CUDA graph capture/replay; graphed
        readers pass an explicit row count instead.
        """
        assert self._mtp_hidden_buffer is not None
        assert rows <= self._mtp_hidden_buffer.size(0), (
            f"_mtp_hidden_buffer overflow: T={rows} > "
            f"cap={self._mtp_hidden_buffer.size(0)}"
        )
        if not is_cuda_graph:
            self._mtp_hidden_valid_tokens = int(rows)

    def _bind_runtime_buffers(
        self,
        mtp_hidden_buffer: Optional[torch.Tensor],
    ) -> None:
        self.register_buffer("_mtp_hidden_buffer", mtp_hidden_buffer, persistent=False)

    def _bind_prefill_workspace_dims(
        self,
        q_rows: int,
        q_dim: int,
        full_rows: int,
        main_w: int,
        idx_w: int,
    ) -> None:
        """Stash the max-sized per-forward prefill workspace dimensions.

        These are configuration ints (derived from ``max_seq_len + cp_size +
        max_context_batch_size + model dims``), not buffers — they carry no
        cross-forward lifetime. ``forward_layers`` reads them to allocate one
        ``PrefillWorkspace`` per forward that is released when the forward
        returns.
        """
        self._prefill_ws_q_rows = int(q_rows)
        self._prefill_ws_q_dim = int(q_dim)
        self._prefill_ws_full_rows = int(full_rows)
        self._prefill_ws_main_w = int(main_w)
        self._prefill_ws_idx_w = int(idx_w)

    def _allocate_mtp_last_hidden_buffer(
        self,
        device: torch.device,
        token_capacity: int,
    ) -> None:
        token_capacity = int(token_capacity)
        assert token_capacity > 0, token_capacity
        hc_dim = self.args.hc_mult * self.args.dim
        if self._mtp_last_hidden_buffer is not None and int(
            self._mtp_last_hidden_buffer.size(0)
        ) >= int(token_capacity):
            return
        self.register_buffer(
            "_mtp_last_hidden_buffer",
            torch.empty(
                token_capacity,
                hc_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            persistent=False,
        )

    def _write_mtp_hidden_buffer(self, flat: torch.Tensor, is_cuda_graph: bool) -> None:
        if self._mtp_hidden_buffer is None:
            return
        T = flat.size(0)
        assert T <= self._mtp_hidden_buffer.size(0), (
            f"_mtp_hidden_buffer overflow: T={T} > "
            f"cap={self._mtp_hidden_buffer.size(0)}"
        )
        self._mtp_hidden_buffer[:T].copy_(flat)
        if not is_cuda_graph:
            self._mtp_hidden_valid_tokens = int(T)

    def _write_mtp_last_hidden_buffer(self, flat: torch.Tensor) -> None:
        if self._mtp_last_hidden_buffer is None:
            return
        T = flat.size(0)
        buf = self._mtp_last_hidden_buffer
        assert T <= buf.size(
            0
        ), f"_mtp_last_hidden_buffer overflow: T={T} > cap={buf.size(0)}"
        buf[:T].copy_(flat)
        self._mtp_last_hidden_valid_tokens = int(T)

    def set_cp_info(
        self, cp_info, cp_size: int, cp_rank: int, kv_cache_sharded: bool = False
    ) -> None:
        """Bind / clear the framework's Context-Parallel metadata for the
        NEXT forward. Stores a shallow snapshot without retaining the
        owning request inputs; the derived
        ``CPContext`` (global positions, stripped restore indices, etc.)
        is built inside ``forward`` once chunk_length is known and then
        propagated to every layer's attn + compressor + indexer via
        ``set_cp_ctx``.

        ``kv_cache_sharded`` is the Stage 5b switch: when True the CSA /
        HCA / INDEXER paged pools are RR-sharded across CP ranks, and
        attention's compressed-K reader takes the CP-aware path.
        """
        self._cp_info = copy.copy(cp_info)
        self._cp_size = int(cp_size)
        self._cp_rank = int(cp_rank)
        self._kv_cache_sharded = bool(kv_cache_sharded)

    def _propagate_cp_ctx(self, cp_ctx: Optional[CPContext]) -> None:
        for layer in self.layers:
            attn = getattr(layer, "attn", None)
            if attn is None:
                continue
            attn.set_cp_ctx(cp_ctx)
            c = getattr(attn, "compressor", None)
            if c is not None:
                c.set_cp_ctx(cp_ctx)
            idx = getattr(attn, "indexer", None)
            if idx is not None:
                idx.set_cp_ctx(cp_ctx)
                ic = getattr(idx, "compressor", None)
                if ic is not None:
                    ic.set_cp_ctx(cp_ctx)

    def _hc_head_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """Reduce the hc axis for ``[B, S, hc, d]`` or flat ``[T, hc, d]``."""
        return self.head_hc.head(x)

    def begin_decode(self, attn_metadata: object) -> None:
        """Advance model-wide decode state before entering the layer loop."""
        if self._mega_csa_runtime is not None:
            self._mega_csa_runtime.begin_decode(attn_metadata)

    @torch.inference_mode()
    def forward_decode(
        self,
        input_ids: torch.Tensor,  # [T_total] int (== [B] for q_len=1)
        attn_metadata: "DSv4DecodeAttnMetadata",  # type: ignore[name-defined]
        kv_cache=None,
    ) -> torch.Tensor:
        """Decode-only forward.

        Returns ``hidden [T_total, dim]`` (caller applies lm_head).
        Prefill ``forward`` is untouched — PD-disagg later splits cleanly.
        """
        B = attn_metadata.batch_size
        q_len = attn_metadata.q_len_per_req
        if input_ids.dim() == 1:
            input_ids_2d = input_ids.view(B, q_len)
        else:
            input_ids_2d = input_ids
        h = self.embed(input_ids_2d)  # [B, q_len, dim]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)  # [B, q_len, hc, dim]
        begin_decode = getattr(self, "begin_decode", None)
        if begin_decode is not None:
            begin_decode(attn_metadata)
        layer_forward_range = _profiler.make_layer_forward_range()
        for layer_idx, layer in enumerate(self.layers):
            with layer_forward_range(layer_idx):
                h = layer.forward_decode(
                    h,
                    attn_metadata,
                    input_ids_2d,
                    kv_cache=kv_cache,
                    expert_load=None,
                )
        h = self._hc_head_reduce(h)  # [B, q_len, dim]
        # Framework RMSNorm wants 2D — flatten to [T_total, dim] and
        # return that directly (the next reshape would no-op anyway).
        return self.norm(h.reshape(B * q_len, self.args.dim))

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos=0,
        apply_lm_head: bool = True,
        kv_cache=None,
        block_tables_by_type=None,
        sequence_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standalone forward.

        Returns:
          if apply_lm_head: logits of LAST token [B, vocab_size] (official behavior)
          else:            pre-lm-head hidden state of ALL tokens [B, S, d] — for
                           framework wrapper which applies lm_head externally

        Empty-batch contract: when ``input_ids`` has zero tokens (S=0),
        every downstream module — ``apply_rotary_emb`` in particular,
        which does ``view_as_complex`` on an S=0 unflatten — would
        crash.  Under DP/EP the framework routinely issues forwards to
        ranks that have no local work to do; short-circuit with a
        correctly-shaped empty output so those ranks still participate
        in any collective that other ranks trigger (DeepEP dispatch,
        all_reduce, etc.).
        """
        B = input_ids.size(0)
        S = input_ids.size(1) if input_ids.dim() > 1 else input_ids.size(0)
        # S=0 short-circuit only applies for TP=EP=1.  With ep_size>1,
        # DeepEP dispatch/combine are collectives that ALL ranks must
        # enter together, even the ones with zero local tokens — else
        # the missing rank's absence deadlocks the buffer with "CPU
        # recv timeout".  The caller is responsible for clamping /
        # padding ``start_pos`` so downstream indexing stays in range
        # (see ``DeepSeekV4Model.forward``); individual layers are
        # empty-batch-safe (``apply_rotary_emb`` and the sparse-attn
        # path both short-circuit on zero-element inputs).
        if S == 0 and self.args.ep_size <= 1:
            # No nn.Parameter anymore — pull device from a known-bound tensor.
            device = self.embed.weight.device
            if apply_lm_head:
                return torch.zeros(
                    (B, self.head_weight.size(0)), dtype=torch.float32, device=device
                )
            return torch.zeros(
                (B, 0, self.args.dim), dtype=torch.bfloat16, device=device
            )

        # Build + propagate CP context once per forward.  When CP is
        # active (set_cp_info previously called with a real cp_info +
        # cp_size>1 + this is a prefill step), every layer's attn /
        # compressor / indexer gets a fresh CPContext with the derived
        # global_positions + unpad_restore tensors.  Otherwise we clear
        # any stale context with None so the modules fall through to
        # the single-rank path unchanged.
        _cp_info = getattr(self, "_cp_info", None)
        _cp_size = getattr(self, "_cp_size", 1)
        _cp_rank = getattr(self, "_cp_rank", 0)
        cp_ctx: Optional[CPContext] = None
        if _cp_info is not None and _cp_size > 1 and start_pos == 0 and S > 0:
            device = input_ids.device
            cp_ctx = build_cp_context(
                _cp_info,
                _cp_size,
                _cp_rank,
                S,
                device,
                kv_cache_sharded=bool(getattr(self, "_kv_cache_sharded", False)),
            )
        self._propagate_cp_ctx(cp_ctx)

        h = self.embed(input_ids)  # [B, S, d]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)  # [B, S, hc, d]

        # Bridge to flat Block.forward(x:[T,hc,d], input_ids:[T], positions:[T],
        # cu_seqlens:[B+1]). Standalone tests run with B==1; we flatten before
        # the loop and restore at the end so the hc_head_reduce / norm paths
        # below see the original [B, S, hc, d] shape.
        assert B == 1, (
            f"V4Transformer.forward standalone path expects B==1; got B={B}. "
            "Production inference goes through prefill/forward.py::forward_layers, "
            "which already handles multi-request via cu_seqlens."
        )
        h_flat = h.squeeze(0)  # [S, hc, d]
        input_ids_flat = input_ids.squeeze(0)  # [S]
        _start_pos_int = (
            int(start_pos)
            if isinstance(start_pos, int)
            else int(start_pos.view(-1)[0].item())
        )
        positions = _start_pos_int + torch.arange(
            S, device=input_ids.device, dtype=torch.int64
        )  # [S]
        cu_seqlens = torch.tensor(
            [0, S], dtype=torch.int64, device=input_ids.device
        )  # [2]
        layer_forward_range = _profiler.make_layer_forward_range()
        with synchronized_moe_chunk_plan(self.layers, S, input_ids.device):
            for li, layer in enumerate(self.layers):
                with layer_forward_range(li):
                    h_flat = layer(
                        h_flat,
                        input_ids_flat,
                        positions,
                        cu_seqlens,
                        kv_cache=kv_cache,
                        block_tables_by_type=block_tables_by_type,
                        expert_load=None,
                    )
        h = h_flat.unsqueeze(0)  # [1, S, hc, d]
        h = self._hc_head_reduce(h)  # [B, S, d]
        # Framework RMSNorm wants 2D; collapse [B, S, d] → [B*S, d] and view back.
        bsz, seq, dim_ = h.shape
        h = self.norm(h.reshape(bsz * seq, dim_)).view(bsz, seq, dim_)

        if apply_lm_head:
            # Match h dtype to head_weight so F.linear works regardless of
            # load-time dtype (bf16 when enable_fp32_lm_head=False, f32
            # otherwise).  Final cast to f32 keeps logits dtype stable for
            # callers that feed into f32 sampling / softmax.
            return F.linear(
                h[:, -1].to(self.head_weight.dtype), self.head_weight
            ).float()
        return h
