"""DeepSeek-V4 DSpark draft model.

The checkpoint stores DSpark as three ordinary V4 SWA blocks under
``mtp.{0,1,2}``, plus a small target-feature projection and a Markov head.
Unlike autoregressive MTP, a DSpark step evaluates one runtime-fixed query block
in parallel::

    [anchor, noise, ..., noise]

Every query attends to the latest committed sliding-window context *and* the
whole query block (including future noise positions).  The backbone therefore
produces ``GEN_NUM_PER_CIRCLE`` base-logit rows in one pass.  A cheap Markov bias is then applied
left-to-right, beginning with the anchor, to recover intra-block dependency.

The target model supplies mean-pooled hidden states from its configured layers
through ``PyModelInputs.input_hiddens``.  Only newly committed rows are sent on
each step.  This model projects those rows once and inserts a layer-specific KV
projection into each draft layer's paged SWA cache before evaluating the next
query block.

The width is fixed for the lifetime of a service and comes only from
``GEN_NUM_PER_CIRCLE``. Decode proposal and commit calls use separate
batch-keyed decode CUDA-graph contracts (``gamma`` versus ``gamma + 1`` rows
per request); prompt seeding calls the same commit role through the standard
prefill/CP path and does not match its target-verify graph contract.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Optional, Tuple

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.deepseek_v41_base_model import DeepSeekV4Model
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv41 import _profiler
from rtp_llm.models_py.modules.dsv41._cp_collectives import (
    SUPPORTED_CP_SIZES,
    reuse_prefill_cp_collectives,
    try_commit_all_gather,
)
from rtp_llm.models_py.modules.dsv41._dspark_commit_wkv import prepare_dspark_commit_wkv
from rtp_llm.models_py.modules.dsv41._dspark_metadata_triton import (
    DSparkMetadata,
    try_build_dspark_metadata,
)
from rtp_llm.models_py.modules.dsv41.attn_type import SWA_KV
from rtp_llm.models_py.modules.dsv41.cp import build_cp_context_for_forward
from rtp_llm.models_py.modules.dsv41.fp8._kv_cache_utils import (
    pool_entry_count,
    require_pool_tokens_per_block,
)
from rtp_llm.models_py.modules.dsv41.fp8._swa_ops_triton import (
    compute_swa_slot_mapping_from_positions,
)
from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_kv import swa_kv_norm_rope
from rtp_llm.models_py.modules.dsv41.fp8.attention import BIND_KEEP, bind_attn_cache
from rtp_llm.models_py.modules.dsv41.fp8.decode.compute_qkv import decode_compute_qkv
from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_attn_metadata import (
    get_or_build_sched_meta,
)
from rtp_llm.models_py.modules.dsv41.fp8.decode.output_proj import decode_output_proj
from rtp_llm.models_py.modules.dsv41.fp8.decode.write_swa import decode_write_swa_fp8
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
    as_tagged_attention_inputs,
    build_block_tables_batched,
    cached_swa_region,
    create_tagged_cache_store_writer,
    device_attention_metadata,
    host_block_table_for_tag,
)
from rtp_llm.models_py.modules.dsv41.utils import _v4_fp8_linear
from rtp_llm.models_py.modules.factory.attention.common import (
    create_write_cache_store_impl,
)
from rtp_llm.models_py.speculative.dspark_proposer_mixin import (
    DSparkProposerMixin,
    optional_tensor,
)
from rtp_llm.models_py.utils.expert_load_monitor import expert_load_for_layer
from rtp_llm.ops import RoleType
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


def _gather_commit_shards(shard: torch.Tensor, *, retain: bool = False) -> torch.Tensor:
    """Gather contiguous rank-local commit metadata or normalized KV."""
    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

    gathered = try_commit_all_gather(shard, retain=retain)
    return all_gather(shard, group=Group.TP) if gathered is None else gathered


def _write_dspark_swa(*, kv, slot_mapping, swa_pool_3d, bsz, q_len, head_dim):
    """Proposal and commit share the writer selected by their allocated ABI."""
    if int(swa_pool_3d.shape[-1]) == 528:
        from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_triton import (
            quantize_and_insert_swa_k_cache,
        )

        quantize_and_insert_swa_k_cache(
            kv.reshape(bsz * q_len, head_dim), swa_pool_3d, slot_mapping
        )
    else:
        decode_write_swa_fp8(
            kv=kv,
            slot_mapping=slot_mapping,
            swa_pool_3d=swa_pool_3d,
            bsz=bsz,
            q_len=q_len,
            head_dim=head_dim,
        )


class DeepSeekV4DSparkModel(DSparkProposerMixin, DeepSeekV4Model):
    """DeepSeek-V4 implementation of the shared DSpark proposer.

    The engine input contract and query-block geometry are inherited from
    :class:`DSparkProposerMixin`; this class implements the
    model-specific hooks with DeepSeek-V4 specifics: mHC blocks, FP8 SWA
    paged-cache injection, FlashMLA non-causal top-k indices and the
    ``mtp.*`` checkpoint weights.

    Output is normalized ``[B * gamma, hidden_dim]``. The regular C++ model
    wrapper applies lm_head; the speculative executor then applies the Markov
    tail and the request's sampling parameters.
    """

    # Draft side: carries the capture ids for the shared-buffer row-width
    # derivation but consumes the features — only the target captures.
    _captures_aux_hidden = False
    _dspark_confidence_enabled = False

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ) -> None:
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )

        # The same DSpARK model class is used by all three serving roles.  A
        # dedicated PREFILL worker only receives target features and executes
        # ``forward_commit``; DECODE and PDFUSION must keep proposal support.
        # Record the role once at construction so both the descriptor loader
        # and V4Transformer take the identical path without consulting env
        # variables or duplicating role policy in lower modules.
        role_type = getattr(parallelism_config, "role_type", None)
        self._commit_only_prefill = (
            role_type == RoleType.PREFILL
            or str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"
        )
        self._commit_wkv_projection = None
        self._v4_args.commit_only = self._commit_only_prefill
        try:
            confidence_enabled = model_config.dspark_confidence_enabled
        except AttributeError:
            confidence_enabled = False
        self._dspark_confidence_enabled = (
            bool(confidence_enabled) and not self._commit_only_prefill
        )
        self._dspark_confidence_hidden_weight: Optional[torch.Tensor] = None
        if self._commit_only_prefill:
            logging.info(
                "[DeepSeekV4DSparkModel] PREFILL role: enabling commit-only "
                "weight/transformer path"
            )

        noise_token_id = getattr(model_config, "dspark_noise_token_id", None)
        target_layer_ids = getattr(model_config, "dspark_target_layer_ids", None)
        markov_rank = getattr(model_config, "dspark_markov_rank", None)
        if noise_token_id is None or int(noise_token_id) < 0:
            raise ValueError(
                "DeepSeekV4DSparkModel requires a non-negative " "dspark_noise_token_id"
            )
        if not target_layer_ids:
            raise ValueError("DeepSeekV4DSparkModel requires dspark_target_layer_ids")
        if not markov_rank or int(markov_rank) <= 0:
            raise ValueError(
                "DeepSeekV4DSparkModel requires a positive dspark_markov_rank"
            )

        self._dspark_target_layer_ids = tuple(int(v) for v in target_layer_ids)
        self._dspark_markov_rank = int(markov_rank)
        self.tp_size = int(getattr(parallelism_config, "tp_size", 1) or 1)
        self.tp_rank = int(getattr(parallelism_config, "tp_rank", 0) or 0)
        # Commit-side CP context. Target features remain rank-local after the
        # target model's zigzag prefill; the commit forward goes through the
        # standard CP handleInputs, so its row map is derived per call from
        # the attached context_parallel_info (see map_commit_rows).
        self._dspark_commit_cp_enabled = False
        self._dspark_kv_cache_sharded = False
        _cp_cfg = getattr(parallelism_config, "prefill_cp_config", None)
        if _cp_cfg is not None and bool(_cp_cfg.is_enabled()) and self.tp_size > 1:
            self._dspark_commit_cp_enabled = True
            self._dspark_kv_cache_sharded = bool(
                getattr(_cp_cfg, "kv_cache_sharded", False)
            )

        if self._gen_num_per_cycle <= 0:
            raise ValueError(
                "DeepSeekV4DSparkModel requires a positive "
                f"gen_num_per_cycle, got {self._gen_num_per_cycle}"
            )
        if self._v4_args.n_layers != 3:
            raise ValueError(
                "DeepSeek-V4 DSpark checkpoint requires exactly three draft "
                f"layers, got {self._v4_args.n_layers}"
            )
        if any(int(ratio) != 0 for ratio in self._v4_args.compress_ratios):
            raise ValueError(
                "DeepSeek-V4 DSpark draft layers must all use SWA "
                f"(compress_ratio=0), got {self._v4_args.compress_ratios}"
            )
        if int(self._v4_args.window_size) <= 0:
            raise ValueError("DeepSeek-V4 DSpark requires a sliding window")

        self.init_dspark_proposer(
            width=int(self._gen_num_per_cycle),
            noise_token_id=int(noise_token_id),
            aux_feature_dim=len(self._dspark_target_layer_ids) * int(self._v4_args.dim),
            hidden_dim=int(self._v4_args.dim),
        )
        # Model-level weights are attached by ``_load_extra_weights`` after
        # the inherited V4Transformer has consumed the per-layer dictionaries.
        self.main_norm: Optional[RMSNorm] = None
        self.main_proj = None

        logging.info(
            "[DeepSeekV4DSparkModel] fixed gamma=%d noise=%d target_layers=%s "
            "markov_rank=%d window=%d",
            self._gen_num_per_cycle,
            self._dspark_noise_token_id,
            self._dspark_target_layer_ids,
            self._dspark_markov_rank,
            int(self._v4_args.window_size),
        )

    # ------------------------------------------------------------------
    # Initialization / graph policy
    # ------------------------------------------------------------------

    def cuda_graph_input_hidden_size(self) -> int:
        """Return the target-feature row width consumed by commit graphs."""

        return int(self._dspark_aux_feature_dim)

    def get_draft_input_policy(self):
        from rtp_llm.models_py.speculative.draft_interface import (
            DraftInputPolicy,
            MultimodalShiftMode,
        )

        return DraftInputPolicy(
            shift_prefill_tokens=True,
            shift_prefill_positions=True,
            multimodal_shift_mode=MultimodalShiftMode.NONE,
            has_prepare_draft_prefill_hook=False,
        )

    def prepare_fmha_impl(
        self, inputs: PyModelInputs, is_cuda_graph: bool = False
    ) -> Any:
        """Build the per-graph DSpARK metadata owner.

        DSpARK does not use the regular ``DSv4DecodeFmhaImpl`` metadata: its
        attention indices include the whole non-causal query block.  It only
        needs a persistent owner for FlashMLA's scheduler tensors.  The first
        call made while the stream is capturing recreates the scheduler inside
        the graph (via ``get_or_build_sched_meta``), so the schedule-build
        kernels replay with the current device-side ``topk_length`` values.
        """
        if not is_cuda_graph:
            return None
        return SimpleNamespace(
            sched_meta_cache={},
            prepare_cuda_graph=lambda _attention_inputs: None,
            support_cuda_graph=lambda: True,
            # Commit/proposal math reads device length mirrors and block
            # tables; no host metadata values are consumed during replay.
            cuda_graph_uses_device_metadata=True,
            cuda_graph_preparation_in_graph=True,
        )

    def _load_extra_weights(self, weights: ModelWeights) -> None:
        gw = weights.global_weights
        if self._dspark_confidence_enabled:
            confidence_weight = gw[W.dspark_confidence_head]
            expected_shape = (1, int(self._v4_args.dim) + self._dspark_markov_rank)
            if (
                tuple(confidence_weight.shape) != expected_shape
                or confidence_weight.dtype != torch.float32
            ):
                raise ValueError(
                    "V4.1 confidence head requires FP32 weight "
                    f"{expected_shape}, got {tuple(confidence_weight.shape)} "
                    f"{confidence_weight.dtype}"
                )
            self._dspark_confidence_hidden_weight = confidence_weight[
                :, : int(self._v4_args.dim)
            ]
        self.main_norm = RMSNorm(
            gw[W.v4_dspark_main_norm], float(self._v4_args.norm_eps)
        )
        self.main_proj = _v4_fp8_linear(
            gw[W.v4_dspark_main_proj_w], gw[W.v4_dspark_main_proj_s]
        )
        linears = [layer.attn.wkv for layer in self.v4.layers]
        try:
            projection = self._commit_wkv_projection
        except AttributeError:
            projection = None
        if projection is not None:
            if not projection.matches(linears):
                raise RuntimeError(
                    "DSpark WKV ownership changed; rebuild model and graphs"
                )
            projection.reload(weights.weights)
        else:
            layer_weights = weights.weights
            merged_linears = []
            for layer in self.v4.layers:
                attention = layer.attn
                try:
                    merged_linear = attention.wq_a_wkv
                except AttributeError:
                    merged_linear = None
                merged_linears.append(merged_linear)
            self._commit_wkv_projection = prepare_dspark_commit_wkv(
                linears, layer_weights=layer_weights, merged_linears=merged_linears
            )

    # ------------------------------------------------------------------
    # DSparkProposerMixin hooks
    # ------------------------------------------------------------------

    def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        return self.main_norm(self.main_proj(features))  # type: ignore[operator]

    # ------------------------------------------------------------------
    # Framework/paged-cache metadata helpers
    # ------------------------------------------------------------------

    def _swa_block_table(self, attention_inputs, batch_size):
        tag = cached_swa_region(self, self.kv_cache, 0)
        tables = build_block_tables_batched(self.kv_cache, attention_inputs)
        return tables[tag][:batch_size]

    @staticmethod
    def _global_pool_slots(
        block_table: torch.Tensor,
        req_ids: torch.Tensor,
        absolute_positions: torch.Tensor,
        entries_per_block: int,
        tokens_per_block: int,
    ) -> torch.Tensor:
        """Translate request-local positions to global paged-pool slots.

        This is the same mapping as ``compute_kv_pool_slot_mapping``, but
        accepts arbitrary request ids (needed for packed target-feature rows)
        and an arbitrary trailing position shape (needed for non-causal top-k).
        Negative requests/positions and unallocated block ids become ``-1``.
        """
        if absolute_positions.numel() == 0:
            return torch.empty_like(absolute_positions, dtype=torch.long)

        entries_per_block = int(entries_per_block)
        tokens_per_block = int(tokens_per_block)

        positions = absolute_positions.to(torch.long)
        req = req_ids.to(device=positions.device, dtype=torch.long)
        while req.dim() < positions.dim():
            req = req.unsqueeze(-1)
        req = req.expand_as(positions)

        invalid = (positions < 0) | (req < 0)
        safe_req = req.clamp(0, max(int(block_table.shape[0]) - 1, 0))
        safe_pos = positions.clamp_min(0)
        block_in_request = safe_pos // tokens_per_block
        invalid = invalid | (block_in_request >= int(block_table.shape[1]))
        safe_block = block_in_request.clamp(0, max(int(block_table.shape[1]) - 1, 0))

        block_ids = block_table.to(torch.long)[safe_req, safe_block]
        invalid = invalid | (block_ids <= 0)
        slots = block_ids * entries_per_block + (safe_pos % entries_per_block)
        return torch.where(invalid, torch.full_like(slots, -1), slots)

    def _build_noncausal_indices(
        self,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        block_table: torch.Tensor,
        entries_per_block: int,
        tokens_per_block: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build latest-window + whole-query global slot ids.

        The physical index width is rounded to 128 for FlashMLA.  Valid
        entries are packed at the left, allowing ``topk_length`` to prevent
        the kernel from scanning padding.
        """
        batch_size = int(prefix_lengths.numel())
        gamma = self._gen_num_per_cycle
        window = int(self._v4_args.window_size)
        topk = ((window + gamma + 127) // 128) * 128
        device = prefix_lengths.device

        committed = torch.minimum(
            prefix_lengths.to(torch.long),
            torch.full_like(prefix_lengths, window, dtype=torch.long),
        )
        committed_start = prefix_lengths.to(torch.long) - committed
        columns = torch.arange(topk, device=device, dtype=torch.long).view(1, topk)
        in_context = columns < committed.view(batch_size, 1)
        in_query = columns < (committed + gamma).view(batch_size, 1)
        local_positions = torch.where(
            in_context,
            committed_start.view(batch_size, 1) + columns,
            torch.where(
                in_query,
                prefix_lengths.to(torch.long).view(batch_size, 1)
                + columns
                - committed.view(batch_size, 1),
                torch.full((batch_size, topk), -1, dtype=torch.long, device=device),
            ),
        )
        local_positions = torch.where(
            active_requests.to(torch.bool).view(batch_size, 1),
            local_positions,
            torch.full_like(local_positions, -1),
        )

        # Each query row sees the identical context+query set.  This is the
        # deliberate non-causal part of DSpark.
        local_positions = (
            local_positions.unsqueeze(1)
            .expand(batch_size, gamma, topk)
            .reshape(batch_size * gamma, topk)
        )
        req_ids = torch.arange(batch_size, device=device, dtype=torch.long)
        req_ids = req_ids.repeat_interleave(gamma)
        global_slots = self._global_pool_slots(
            block_table,
            req_ids,
            local_positions,
            entries_per_block,
            tokens_per_block,
        )
        topk_length = torch.where(
            active_requests.to(torch.bool),
            (committed + gamma).to(torch.int32),
            torch.zeros_like(committed, dtype=torch.int32),
        )
        return global_slots.to(torch.int32), topk_length

    def _proposal_metadata(
        self,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        block_table: torch.Tensor,
        entries_per_block: int,
        tokens_per_block: int,
        metadata_by_geometry: dict[Tuple[int, int], DSparkMetadata],
    ) -> DSparkMetadata:
        geometry = (entries_per_block, tokens_per_block)
        metadata = metadata_by_geometry.get(geometry)
        if metadata is not None:
            return metadata

        metadata = try_build_dspark_metadata(
            query_positions,
            prefix_lengths,
            active_requests,
            block_table,
            gamma=self._gen_num_per_cycle,
            window_size=int(self._v4_args.window_size),
            entries_per_block=entries_per_block,
            tokens_per_block=tokens_per_block,
        )
        if metadata is not None:
            # All layers share this forward's inputs and block table. Only
            # pool geometry can change their slot and attention indices.
            metadata_by_geometry[geometry] = metadata
            return metadata

        query_req_ids = torch.arange(
            prefix_lengths.numel(), device=query_positions.device, dtype=torch.long
        ).repeat_interleave(self._gen_num_per_cycle)
        query_slots = self._global_pool_slots(
            block_table,
            query_req_ids,
            query_positions.reshape(-1),
            entries_per_block,
            tokens_per_block,
        )
        global_indices, topk_length = self._build_noncausal_indices(
            prefix_lengths,
            active_requests,
            block_table,
            entries_per_block,
            tokens_per_block,
        )
        return DSparkMetadata(query_slots, global_indices, topk_length)

    # ------------------------------------------------------------------
    # DSpark attention / block forward
    # ------------------------------------------------------------------

    @staticmethod
    def _commit_slot_metadata(
        attn,
        block_table: torch.Tensor,
        context_req_ids: torch.Tensor,
        context_positions: torch.Tensor,
        committed_ends: torch.Tensor,
        entries_per_block: int,
        tokens_per_block: int,
        metadata_by_geometry: Optional[dict] = None,
        host_block_table: Optional[torch.Tensor] = None,
    ):
        """Share the write map only within one CP prefill commit.

        The three draft pools hold different KV values, but their write slots
        use the same request table and gathered row order. Pool geometry can
        differ between layers, so it is part of the key. The caller owns both
        the cache and all its inputs for this forward; no target-model or
        previous-forward metadata is retained on the draft modules.
        """
        byte_sliced = attn._swa_cp_byte_sliced()
        geometry = (
            entries_per_block,
            tokens_per_block,
            byte_sliced,
            int(attn._pool_raw_u8(SWA_KV).shape[0]) if byte_sliced else 0,
        )
        if metadata_by_geometry is not None:
            metadata = metadata_by_geometry.get(geometry)
            if metadata is not None:
                return metadata

        # Host request lengths and physical page ids are known before target
        # execution. Only positions/order depend on the CP GPU row map; fuse
        # their mapping into the fixed-sized slots instead of sizing nonzero
        # and unique outputs on the host after the target forward.
        if byte_sliced and host_block_table is not None:
            from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_metadata import (
                try_host_slot_metadata,
            )

            metadata = try_host_slot_metadata(
                block_table,
                host_block_table,
                attn._cp_ctx,
                entries=entries_per_block,
                span=tokens_per_block,
                num_blocks=geometry[-1],
                request_ids=context_req_ids,
                positions=context_positions,
            )
            if metadata is not None:
                if metadata_by_geometry is not None:
                    metadata_by_geometry[geometry] = metadata
                return metadata

        slots = compute_swa_slot_mapping_from_positions(
            block_table=block_table,
            req_id_per_token=context_req_ids,
            positions=context_positions,
            seq_lens=committed_ends,
            num_tokens=int(context_positions.numel()),
            pool_entries_per_block=entries_per_block,
            tokens_per_block_for_block_table=tokens_per_block,
            ring_entries=entries_per_block,
        )
        compaction = (
            attn._build_swa_cp_byte_compaction(
                slots,
                full_entries_per_block=entries_per_block,
                validation_site=f"dspark.commit.layer_{attn.layer_id}",
                negative_mode="skip_minus_one",
            )
            if byte_sliced
            else None
        )
        metadata = (slots, compaction)
        if metadata_by_geometry is not None:
            metadata_by_geometry[geometry] = metadata
        return metadata

    @contextmanager
    def _swa_cache_bound(
        self,
        layer_idx: int,
        block_table: torch.Tensor,
        cp_ctx: Any = None,
    ):
        """Temporarily point one draft layer's attention at this model's
        paged SWA cache and yield ``(attn, entries_per_block, pool)``.

        ``entries_per_block`` is the full ring-entry domain of one block
        (both CP slices together under a sharded prefill); ``pool`` is the
        packed 3-D FP8 view used by the regular writer. Byte-sliced commits
        write through the raw per-rank pool selected by
        ``attn._swa_cp_byte_sliced()``."""
        attn = self.v4.layers[layer_idx].attn
        region = cached_swa_region(self, self.kv_cache, layer_idx)
        with bind_attn_cache(
            attn,
            self.kv_cache,
            {region: block_table},
            cp_ctx=cp_ctx if cp_ctx is not None else BIND_KEEP,
        ):
            attn._ensure_freqs_cis_bound()
            logical_entries = pool_entry_count(self.kv_cache, region)
            entries_per_block = int(logical_entries or attn._swa_entries_per_block())
            pool = attn._pool_view_3d_fp8(SWA_KV)
            yield attn, entries_per_block, pool

    def _commit_layer_features(
        self,
        layer_idx: int,
        main_x: torch.Tensor,
        context_req_ids: torch.Tensor,
        context_positions: torch.Tensor,
        committed_ends: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
        batch_size: int,
        gathered_req_ids: Optional[torch.Tensor] = None,
        gathered_positions: Optional[torch.Tensor] = None,
        cp_ctx: Any = None,
        metadata_by_geometry: Optional[dict] = None,
        host_block_table: Optional[torch.Tensor] = None,
        projected_kv: Optional[torch.Tensor] = None,
    ) -> None:
        """Insert committed target features through one layer's own
        wkv/kv_norm/RoPE pipeline. Rows superseded by newer SWA ring
        generations carry a -1 slot and are ignored by the FP8 writer.

        Under CP prefill ``main_x``/``context_positions`` are the rank-local
        zigzag rows; the projected KV is all-gathered across the CP group
        (proj-then-gather: the per-row wkv/RoPE projection commutes with the
        row split, and the projected rows are much narrower than the raw
        feature rows). Replicated caches write the full gathered domain on
        every rank; byte-sharded caches write only the local slice.
        """
        with self._swa_cache_bound(layer_idx, block_table, cp_ctx=cp_ctx) as (
            attn,
            entries_per_block,
            pool,
        ):
            write_req_ids = (
                gathered_req_ids if gathered_positions is not None else context_req_ids
            )
            write_positions = (
                gathered_positions
                if gathered_positions is not None
                else context_positions
            )
            metadata = None
            if metadata_by_geometry is not None:
                # Build before this layer's RoPE/all-gather and fallback WKV.
                # Shared/stacked WKV may already be projected before the loop;
                # fallback compaction can synchronize behind that projection.
                metadata = self._commit_slot_metadata(
                    attn,
                    block_table,
                    write_req_ids,
                    write_positions,
                    committed_ends,
                    entries_per_block,
                    tokens_per_block,
                    metadata_by_geometry,
                    host_block_table=host_block_table,
                )
            safe_context_pos = context_positions.to(torch.long).clamp_min(0)
            context_freqs = attn.freqs_cis.index_select(
                0, safe_context_pos
            ).contiguous()
            context_kv = swa_kv_norm_rope(
                (
                    attn._lin(attn.wkv, main_x).contiguous()
                    if projected_kv is None
                    else projected_kv
                ),
                attn.kv_norm,
                context_freqs,
                int(attn.rope_head_dim),
                eps=float(attn.eps),
            )
            if gathered_positions is not None:
                context_kv = _gather_commit_shards(context_kv)
            context_rows = int(write_positions.numel())
            if metadata is None:
                # Dense decode / CUDA graph calls keep their existing build
                # location and recompute from the current graph input tensors.
                metadata = self._commit_slot_metadata(
                    attn,
                    block_table[:batch_size]
                    .to(device=main_x.device, dtype=torch.int32)
                    .contiguous(),
                    write_req_ids,
                    write_positions,
                    committed_ends,
                    entries_per_block,
                    tokens_per_block,
                )
            context_slots, compaction = metadata
            if attn._swa_cp_byte_sliced():
                # Sharded prefill: same full-domain slots, but each rank owns
                # only its byte slice of every block — route through the
                # target pool's CP-sliced FP8 writer (used by the target's
                # own SWA layers) instead of the plain 3-D writer.
                if int(pool.shape[-1]) == 528:
                    from rtp_llm.models_py.modules.dsv41.fp8 import (
                        _v41_swa_triton as insert_ops,
                    )
                else:
                    from rtp_llm.models_py.modules.dsv41.fp8 import (
                        _swa_kv_insert_triton as insert_ops,
                    )

                insert_ops.quantize_and_insert_k_cache_cp_byte_sliced(
                    context_kv.reshape(-1, int(attn.head_dim)).to(torch.bfloat16),
                    attn._pool_raw_u8(SWA_KV),
                    context_slots,
                    full_entries_per_block=entries_per_block,
                    cp_rank=int(attn._cp_ctx.cp_rank),
                    cp_size=int(attn._cp_ctx.cp_size),
                    compaction=compaction,
                )
            else:
                _write_dspark_swa(
                    kv=context_kv,
                    slot_mapping=context_slots,
                    swa_pool_3d=pool,
                    bsz=context_rows,
                    q_len=1,
                    head_dim=int(attn.head_dim),
                )

    def map_commit_rows(
        self,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        committed_ends: torch.Tensor,
        row_count: int,
        inputs: PyModelInputs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """CP prefill hands the commit the target's rank-local zigzag rows;
        this forward went through the same standard CP handleInputs, so the
        row -> (request, position) map is derived from the CP metadata it
        attached — the packed ``starts``/``lengths`` layout only describes
        the non-CP row order."""
        attention_inputs = as_tagged_attention_inputs(inputs.attention_inputs)
        cp_info = getattr(attention_inputs, "context_parallel_info", None)
        if not self._dspark_commit_cp_enabled or cp_info is None:
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        padding_mask = optional_tensor(
            getattr(cp_info, "prefill_qkv_padding_mask", None)
        )
        if padding_mask is None or int(padding_mask.numel()) == 0:
            # No CP-split prefill stream in this forward (e.g. a dense
            # decode-phase commit): the packed layout applies unchanged.
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        device = committed_ends.device
        prefix_lengths = optional_tensor(
            device_attention_metadata(attention_inputs, "prefix_lengths")
        )
        try:
            host_prefixes = cp_info.prefill_prefix_lengths_cpu
        except AttributeError:
            host_prefixes = None
        prefix_lengths_host = optional_tensor(host_prefixes)
        try:
            device_lengths = attention_inputs.input_lengths_device
        except AttributeError:
            device_lengths = None
        cp_ctx = build_cp_context_for_forward(
            cp_info,
            self.tp_size,
            self.tp_rank,
            row_count,
            device,
            prefix_lengths=prefix_lengths,
            prefix_lengths_host=prefix_lengths_host,
            chunk_lengths_device=optional_tensor(device_lengths),
            kv_cache_sharded=self._dspark_kv_cache_sharded,
        )
        positions = cp_ctx.global_positions
        valid = cp_ctx.local_is_real.to(positions.device)
        req = cp_ctx.req_id_per_token
        if req is None:
            req = torch.zeros_like(valid, dtype=torch.int32)
        req32 = req.to(device=positions.device, dtype=torch.int32)
        pos32 = positions.to(torch.int32)
        # Padding slots must never reach the ring: -1 rows are skipped by the
        # slot mapping / FP8 writer on every rank after the gather.
        req32 = torch.where(valid, req32, torch.full_like(req32, -1))
        pos32 = torch.where(valid, pos32, torch.full_like(pos32, -1))
        return req32.contiguous(), pos32.contiguous(), cp_ctx

    def commit_feature_rows(
        self,
        main_x: torch.Tensor,
        context_req_ids: torch.Tensor,
        context_positions: torch.Tensor,
        committed_ends: torch.Tensor,
        inputs: PyModelInputs,
        commit_ctx: Any = None,
    ) -> None:
        batch_size = int(committed_ends.numel())
        if batch_size == 0 or int(main_x.shape[0]) == 0:
            return
        attention_inputs = as_tagged_attention_inputs(inputs.attention_inputs)
        block_table = self._swa_block_table(attention_inputs, batch_size)
        tokens_per_block = int(
            require_pool_tokens_per_block(
                self.kv_cache, region=cached_swa_region(self, self.kv_cache, 0)
            )
        )
        write_cache_store_impl = create_tagged_cache_store_writer(
            self.kv_cache, attention_inputs
        )
        gathered_req_ids: Optional[torch.Tensor] = None
        gathered_positions: Optional[torch.Tensor] = None
        metadata_by_geometry = None
        host_block_table = None
        if commit_ctx is not None:
            # Proj-then-gather: the row map is gathered once here; each
            # layer's projected KV is gathered inside _commit_layer_features.
            gathered_req_ids = _gather_commit_shards(context_req_ids, retain=True)
            gathered_positions = _gather_commit_shards(context_positions, retain=True)
            block_table = (
                block_table[:batch_size]
                .to(device=main_x.device, dtype=torch.int32)
                .contiguous()
            )
            # Each layer consumes on the current forward stream; retain the
            # shared tensors until the final writer has been enqueued. A new
            # local cache also makes failures and retries unable to reuse an
            # old request's physical pages or CP row order.
            metadata_by_geometry = {}
            host_block_table = host_block_table_for_tag(
                self.kv_cache,
                attention_inputs,
                cached_swa_region(self, self.kv_cache, 0),
            )
        try:
            projection = self._commit_wkv_projection
        except AttributeError:
            projection = None
        projected = None
        if projection is not None and projection.matches(
            [layer.attn.wkv for layer in self.v4.layers]
        ):
            projected = projection.project(main_x)
        layer_forward_range = _profiler.make_layer_forward_range()
        for layer_idx in range(len(self.v4.layers)):
            with layer_forward_range(layer_idx):
                self._commit_layer_features(
                    layer_idx,
                    main_x,
                    context_req_ids,
                    context_positions,
                    committed_ends,
                    block_table,
                    tokens_per_block,
                    batch_size,
                    gathered_req_ids=gathered_req_ids,
                    gathered_positions=gathered_positions,
                    cp_ctx=commit_ctx,
                    metadata_by_geometry=metadata_by_geometry,
                    host_block_table=host_block_table,
                    projected_kv=None if projected is None else projected[layer_idx],
                )
                # PD-separated prefill publishes each committed draft-layer
                # cache from the commit call: the published range is exactly
                # the committed rows, so proposal rows never enter the store's
                # block plan.
                if write_cache_store_impl is not None:
                    write_cache_store_impl(layer_idx)

    def _forward_dspark_attention(
        self,
        layer_idx: int,
        x: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        block_table: Optional[torch.Tensor],
        tokens_per_block: int,
        graph_metadata: Any,
        metadata_by_geometry: dict[Tuple[int, int], DSparkMetadata],
    ) -> torch.Tensor:
        batch_size, gamma, _ = x.shape
        if batch_size == 0:
            return torch.empty_like(x)

        with self._swa_cache_bound(layer_idx, block_table) as (
            attn,
            entries_per_block,
            pool,
        ):
            query_slots, global_indices, topk_length = self._proposal_metadata(
                query_positions,
                prefix_lengths,
                active_requests,
                block_table,
                entries_per_block,
                tokens_per_block,
                metadata_by_geometry,
            )
            topk = int(global_indices.shape[-1])
            try:
                mega = attn._mega_attention
            except AttributeError:
                mega = None
            mega_indices = global_indices.view(batch_size * gamma, topk).contiguous()
            if mega is not None and not (
                mega.supports_input(x) and mega.supports_decode(pool, mega_indices)
            ):
                mega = None
            # Select the layout before Q projection. Both paths insert every
            # proposal KV before attention, preserving noncausal visibility.
            qkv = decode_compute_qkv(
                attn,
                x,
                query_positions.reshape(-1),
                swa_pool=pool,
                swa_slots=query_slots,
                **({"mega_attention": mega} if mega is not None else {}),
            )
            if not qkv.swa_written:
                _write_dspark_swa(
                    kv=qkv.kv,
                    slot_mapping=query_slots,
                    swa_pool_3d=pool,
                    bsz=batch_size,
                    q_len=gamma,
                    head_dim=int(attn.head_dim),
                )

            if mega is not None:
                # DSpark lengths are per request; Mega flattens query tokens.
                swa_lengths = (
                    None
                    if topk_length is None
                    else topk_length.repeat_interleave(gamma)
                )
                output = mega.decode(
                    qkv.q,
                    pool,
                    mega_indices,
                    query_positions.reshape(-1).to(torch.int32).contiguous(),
                    swa_lengths=swa_lengths,
                )
                projected = mega.project_output(output, attn.wo_b)
                attn._prefill_output_all_reduce(projected)
                return projected.reshape(batch_size, gamma, -1)

            global_indices = global_indices.view(batch_size, gamma, topk).contiguous()
            sched_meta = get_or_build_sched_meta(
                graph_metadata,
                batch_size=batch_size,
                q_len=gamma,
                num_heads=int(attn.n_heads),
                topk=topk,
                extra_attn_type=None,
            )
            output = attn._get_fp8_decode_op().forward(
                q=qkv.q,
                kv_cache=pool,
                attn_sink=attn.attn_sink,
                topk_idxs=global_indices,
                sched_meta=sched_meta,
                topk_length=topk_length,
            )
            if hasattr(attn, "_project_output"):
                # V4.1 uses block-32 MXFP8 grouped wo_a weights.
                projected = attn._project_output(output, qkv.freqs_cis)
                attn._prefill_output_all_reduce(projected)
                return projected.reshape(batch_size, gamma, -1)
            return decode_output_proj(attn, output, qkv.freqs_cis, batch_size, gamma)

    def _forward_layers(
        self,
        query_ids: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        block_table: Optional[torch.Tensor],
        tokens_per_block: int,
        graph_metadata: Any,
        expert_token_counts: Optional[torch.Tensor],
    ) -> torch.Tensor:
        hidden = self.v4.embed(query_ids)
        hidden = hidden.unsqueeze(2).repeat(1, 1, self.v4.hc_mult, 1)
        metadata_by_geometry: dict[Tuple[int, int], DSparkMetadata] = {}

        # The hyper-connection choreography lives in Block.forward_decode;
        # only the attention call is substituted with the non-causal
        # fixed-block variant.
        layer_forward_range = _profiler.make_layer_forward_range()
        from rtp_llm.models_py.modules.dsv41.hc.decode_transition import (
            forward_decode_layer,
        )
        from rtp_llm.models_py.modules.dsv41.moe.routing_metadata import (
            prepare_model_gate_routing_metadata,
        )

        routing_metadata = prepare_model_gate_routing_metadata(self.v4, query_ids)
        for layer_idx, layer in enumerate(self.v4.layers):
            with layer_forward_range(layer_idx):
                hidden = forward_decode_layer(
                    layer,
                    hidden,
                    attn_metadata=None,
                    input_ids=query_ids,
                    routing_metadata=routing_metadata,
                    next_layer=(
                        self.v4.layers[layer_idx + 1]
                        if layer_idx + 1 < len(self.v4.layers)
                        else None
                    ),
                    expert_load=expert_load_for_layer(expert_token_counts, layer_idx),
                    attn_fn=lambda x_pre, layer_idx=layer_idx: self._forward_dspark_attention(
                        layer_idx,
                        x_pre,
                        query_positions,
                        prefix_lengths,
                        active_requests,
                        block_table,
                        tokens_per_block,
                        graph_metadata,
                        metadata_by_geometry,
                    ),
                )

        return hidden

    # ------------------------------------------------------------------
    # Head / framework forward
    # ------------------------------------------------------------------

    def forward_query_block(
        self,
        query_ids: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        inputs: PyModelInputs,
        fmha_impl: Any,
    ) -> torch.Tensor:
        batch_size = int(query_ids.shape[0])
        attention_inputs = as_tagged_attention_inputs(inputs.attention_inputs)
        block_table = (
            self._swa_block_table(attention_inputs, batch_size)
            if batch_size > 0
            else None
        )
        tokens_per_block = int(
            require_pool_tokens_per_block(
                self.kv_cache, region=cached_swa_region(self, self.kv_cache, 0)
            )
        )

        # Eager forwards get a fresh owner each round, while CUDA graph capture
        # receives the persistent object created by ``prepare_fmha_impl``.
        graph_metadata = (
            fmha_impl
            if fmha_impl is not None and hasattr(fmha_impl, "sched_meta_cache")
            else SimpleNamespace(sched_meta_cache={})
        )
        return self._forward_layers(
            query_ids,
            query_positions,
            prefix_lengths,
            active_requests,
            block_table,
            tokens_per_block,
            graph_metadata,
            expert_token_counts=inputs.expert_token_counts,
        )

    def compute_draft_hidden_states(self, hidden: torch.Tensor) -> torch.Tensor:
        batch_size, gamma = int(hidden.shape[0]), int(hidden.shape[1])
        dim = int(self._v4_args.dim)

        head_hidden = self.v4._hc_head_reduce(hidden).reshape(batch_size * gamma, dim)
        return self.v4.norm(head_hidden)

    def compute_draft_outputs(self, hidden: torch.Tensor) -> PyModelOutputs:
        if not self._dspark_confidence_enabled:
            return super().compute_draft_outputs(hidden)
        batch_size, gamma = int(hidden.shape[0]), int(hidden.shape[1])
        dim = int(self._v4_args.dim)
        head_hidden = self.v4._hc_head_reduce(hidden).reshape(batch_size * gamma, dim)
        if self._dspark_confidence_hidden_weight is None:
            raise RuntimeError("V4.1 confidence head weight was not loaded")
        # The checkpoint confidence head reads pre-norm hidden. Only its scalar
        # hidden contribution crosses the Python/C++ boundary; the sampler adds
        # the previous-token Markov contribution before applying sigmoid.
        hidden_logits = torch.mm(
            head_hidden.float(), self._dspark_confidence_hidden_weight.t()
        )
        outputs = PyModelOutputs(self.v4.norm(head_hidden))
        outputs.dspark_confidence_hidden_logits = hidden_logits
        return outputs

    def dspark_empty_outputs(
        self, batch_size: int, device: torch.device
    ) -> PyModelOutputs:
        outputs = super().dspark_empty_outputs(batch_size, device)
        if self._dspark_confidence_enabled:
            outputs.dspark_confidence_hidden_logits = torch.zeros(
                (batch_size * self._dspark_query_width, 1),
                dtype=torch.float32,
                device=device,
            )
        return outputs

    def _forward_device(self) -> torch.device:
        if getattr(self, "_commit_only_prefill", False):
            # ``main_proj`` is a LinearFactory module with the actual bound
            # checkpoint tensor; commit-only transformers intentionally do not
            # materialize an embedding just to answer a device query.
            device = self.main_proj.weight.device
        else:
            device = self.v4.embed.weight.device
        return device

    @torch.inference_mode()
    def forward_propose(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        device = self._forward_device()
        # PyWrappedModel warmup intentionally has no KVCache.  Produce stable
        # shapes without invoking any paged-cache or FlashMLA kernels.
        if getattr(self, "kv_cache", None) is None:
            gamma = self._gen_num_per_cycle
            input_tokens = int(inputs.input_ids.numel())
            batch_size = max((input_tokens + gamma - 1) // gamma, 1)
            logging.warning(
                "[DeepSeekV4DSparkModel] proposal forward with kv_cache=None; "
                "returning warmup placeholders for batch=%d",
                batch_size,
            )
            return self.dspark_empty_outputs(batch_size, device)
        return self.run_propose_step(inputs, fmha_impl, device)

    @torch.inference_mode()
    def forward_commit(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        device = self._forward_device()
        if getattr(self, "kv_cache", None) is None:
            return PyModelOutputs(
                torch.zeros(
                    (0, int(self._v4_args.dim)),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )
        if (
            device.type == "cuda"
            and self._dspark_commit_cp_enabled
            and self.tp_size in SUPPORTED_CP_SIZES
        ):
            attn = as_tagged_attention_inputs(inputs.attention_inputs)
            try:
                cp_info = attn.context_parallel_info
            except AttributeError:
                cp_info = None
            try:
                padding_mask = cp_info.prefill_qkv_padding_mask
            except AttributeError:
                padding_mask = None
            try:
                is_prefill = attn.is_prefill
            except AttributeError:
                is_prefill = False
            eager_prefill = bool(is_prefill)
            if eager_prefill:
                try:
                    target_verify = attn.is_target_verify
                except AttributeError:
                    target_verify = False
                eager_prefill = not target_verify
            if eager_prefill:
                try:
                    cuda_graph = attn.is_cuda_graph
                except AttributeError:
                    cuda_graph = False
                eager_prefill = not cuda_graph
            if eager_prefill and padding_mask is not None and padding_mask.numel() > 0:
                with reuse_prefill_cp_collectives(device, cp_size=self.tp_size):
                    return self.run_commit_step(inputs, device)
        return self.run_commit_step(inputs, device)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        raise RuntimeError(
            "DeepSeekV4DSparkModel requires a fixed forward_propose or "
            "forward_commit entrypoint"
        )


__all__ = ["DeepSeekV4DSparkModel"]
