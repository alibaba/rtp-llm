"""PageRR execution policy over the unified absorbed sparse MLA implementation."""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather_into,
    get_mla_dcp,
    get_process_group,
)
from rtp_llm.models_py.utils.module_profiler import profile_scope
from rtp_llm.utils.model_weight import W

from .dsa_page_rr_params import DsaPageRRParams
from .flashmla_sparse_impl import SparseMlaImpl, SparseMlaOp, flash_mla_sparse_fwd


class QueryCpLayout:
    """Complete heads and already-local queries require no layout collective."""

    is_query_cp_layout: bool = True

    def __init__(self, heads):
        self.heads = heads
        self.decode_communicator = None

    def prepare_decode(self, kv_lora_rank, rope_head_dim):
        if self.decode_communicator is not None:
            return
        size = torch.distributed.get_world_size(get_process_group(Group.TP))
        if self.heads % size:
            raise ValueError("query CP heads must be divisible by TP")
        self.decode_communicator = get_mla_dcp(
            SimpleNamespace(
                head_num=self.heads // size,
                kv_lora_rank=kv_lora_rank,
                rope_head_dim=rope_head_dim,
            ),
            torch.device("cuda", torch.cuda.current_device()),
            torch.bfloat16,
        )

    def query_gather(self, query):
        if query.shape[0] != self.heads:
            raise ValueError("query CP decode requires every query head")
        return query

    def combine(self, partial, lse, lengths, *, output_dim=None):
        local = self.decode_communicator.combine(
            partial, lse, lengths, output_dim=output_dim
        )
        output = local.new_empty((self.heads, *local.shape[1:]))
        all_gather_into(output=output, tensor=local, group=Group.TP)
        return output

    def scatter_queries(self, query):
        if query.shape[1] != self.heads:
            raise ValueError("query CP must contain every attention head")
        return query

    def restore_queries(self, output):
        return output


class PageRRSparseMlaOp(SparseMlaOp):
    def __init__(self, *args, parallelism_config, workspace_owner=None, **kwargs):
        super().__init__(*args, parallelism_config=parallelism_config, **kwargs)
        self.workspace_owner = workspace_owner
        geometry = SimpleNamespace(
            head_num=self.num_heads,
            kv_lora_rank=self.kv_lora_rank,
            rope_head_dim=self.qk_rope_head_dim,
        )
        self.communicator = (
            QueryCpLayout(self.num_heads)
            if workspace_owner is not None and workspace_owner.prefill_query_cp
            else get_mla_dcp(
                geometry,
                torch.device("cuda", torch.cuda.current_device()),
                torch.bfloat16,
            )
        )
        # The pinned FlashMLA BF16 sparse kernel accepts 64/128 heads.
        self.kernel_heads = 64 if self.communicator.heads <= 64 else 128
        if self.communicator.heads > self.kernel_heads:
            raise ValueError(
                "BF16 sparse FlashMLA currently supports at most 128 heads"
            )
        # The metadata-free FP8 decode kernel also accepts 96 heads natively, so
        # that path keeps its own, smaller head target. The switch itself is read
        # once, by the workspace owner, so the operator and the reserved buffers
        # can never disagree.
        self.sfa_decode_backend = (
            "metadata_free"
            if workspace_owner is not None and workspace_owner.sfa_metadata_free
            else "sched"
        )
        self.decode_kernel_heads = (
            next(heads for heads in (64, 96, 128) if heads >= self.communicator.heads)
            if self.sfa_decode_backend == "metadata_free"
            else self.kernel_heads
        )
        # Retain every capture bucket's scheduler tensors across preparations.
        self._fp8_schedules = {}

    def _decode_fp8_backend(self):
        """Which FP8 sparse decode operator this phase runs, if any."""
        if self.params.is_prefill or not self.workspace_owner.sfa_use_fp8:
            return None
        return self.sfa_decode_backend

    @property
    def _pad_heads(self):
        """Query heads the operator selected for this phase requires."""
        if self._decode_fp8_backend() == "metadata_free":
            return self.decode_kernel_heads
        return self.kernel_heads

    def plan(self, params, block_table, attn_inputs=None):
        self.params = params
        if (
            not params.is_prefill
            and self.communicator is not None
            and self.communicator.is_query_cp_layout
        ):
            self.communicator.prepare_decode(self.kv_lora_rank, self.qk_rope_head_dim)
        if self._decode_fp8_backend() == "sched":
            from rtp_llm.models_py.utils.flash_mla_legacy import get_mla_metadata

            rows = params.positions_d.numel()
            key = (rows, self.kernel_heads, params.kernel_page_size, self.top_k)
            if key not in self._fp8_schedules:
                if params.forbid_realloc:
                    raise ValueError(
                        "FP8 SFA scheduler was not prepared before graph replay"
                    )
                self._fp8_schedules[key] = get_mla_metadata(
                    cache_seqlens=None,
                    num_q_tokens_per_head_k=rows * self.kernel_heads,
                    num_heads_q=self.kernel_heads,
                    num_heads_k=1,
                    is_fp8_kvcache=True,
                    topk=self.top_k,
                )
            self._fp8_metadata, self._fp8_num_splits = self._fp8_schedules[key]
        self.mega_a2a = None
        use_mega_a2a = self.workspace_owner is not None and bool(
            self.workspace_owner.mega_a2a
        )
        if not params.is_prefill and use_mega_a2a:
            from rtp_llm.models_py.distributed.collective_torch import (
                Group,
                get_process_group,
            )
            from rtp_llm.models_py.kernels.cuda.dsa_mega_a2a import get_mega_a2a_buffers

            # Symmetric sources exist before any capture: prepare runs outside the graph.
            heads = self.communicator.heads
            self.mega_a2a = get_mega_a2a_buffers(
                heads,
                heads,
                self.workspace_owner.value_dim,
                params.positions_d.numel(),
                torch.device("cuda", torch.cuda.current_device()),
                get_process_group(Group.TP),
            )

    projects_values = True

    def _attention(self, query, kv, slots, counts=None):
        # Query CP/head gather and padding happen once, outside the KV loop.
        if not query.shape[0]:
            return query.new_empty(
                (0, self._pad_heads, self.kv_lora_rank)
            ), query.new_empty((0, self._pad_heads), dtype=torch.float32)
        backend = self._decode_fp8_backend()
        if backend == "metadata_free":
            from rtp_llm.models_py.utils.flash_mla_legacy import (
                flash_mla_sparse_decode_fp8_kv,
            )

            # `counts` packs this owner's slots at the front of every row, so the
            # kernel walks only them; empty rows come back as 0 / -inf, which the
            # existing partial normalization already treats as an empty sentinel.
            output, lse = flash_mla_sparse_decode_fp8_kv(
                query.unsqueeze(1),
                kv.view(torch.uint8).view(-1, self.params.kernel_page_size, 1, 656),
                slots.unsqueeze(1),
                counts,
                head_dim_v=self.kv_lora_rank,
                softmax_scale=self.scale,
            )
            return output.squeeze(1), lse.squeeze(-1)
        if backend == "sched":
            from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_with_kvcache

            output, lse = flash_mla_with_kvcache(
                q=query.unsqueeze(1),
                k_cache=kv.view(torch.uint8).view(
                    -1, self.params.kernel_page_size, 1, 656
                ),
                block_table=self.params.block_table,
                cache_seqlens=None,
                head_dim_v=self.kv_lora_rank,
                tile_scheduler_metadata=self._fp8_metadata,
                num_splits=self._fp8_num_splits,
                is_fp8_kvcache=True,
                indices=slots.unsqueeze(1),
                softmax_scale=self.scale,
            )
            # The public decode result is natural-log LSE [rows, heads, 1].
            # Keep the existing BF16 V-up and projected-state DCP merge.
            return output.squeeze(1), lse.squeeze(-1)
        output, _, lse = flash_mla_sparse_fwd(
            query, kv, slots.unsqueeze(1), self.scale, d_v=self.kv_lora_rank
        )
        return output, lse

    def _prefill(self, query):
        return self.communicator.scatter_queries(query)

    def _decode(self, query):
        if query.shape[1] == self.communicator.heads:
            return query.contiguous()
        return self.communicator.query_gather(
            query.transpose(0, 1).contiguous()
        ).transpose(0, 1)

    def _prefill_kv_chunks(self, query, kv, topk_indices, layer_id, workspace):
        from rtp_llm.models_py.triton_kernels.mla.dsa_kv_chunk import map_dsa_chunk_slots
        from rtp_llm.models_py.triton_kernels.mla.lse_merge import (
            merge_attention_states_in_place as merge_mla_states_in_place,
        )

        params, execution = self.params, self.params.sfa_execution
        rows, heads = query.shape[0], self.communicator.heads
        latent_dim, value_dim = self.kv_lora_rank, self.workspace_owner.value_dim
        chunked = execution.plan.chunked
        fp8 = self.workspace_owner.sfa_use_fp8
        slots = workspace("slots", (rows, self.top_k), torch.int32)
        output = workspace("output", (rows, heads, value_dim), torch.bfloat16)
        value_weights = self.workspace_owner.value_weights[layer_id]

        def value_up(latent, destination):
            with profile_scope("RTP::attention.dsa.sfa.v_up"):
                torch.bmm(
                    latent.transpose(0, 1),
                    value_weights,
                    out=destination.transpose(0, 1),
                )

        with profile_scope("RTP::attention.dsa.sfa_core"):
            if chunked:
                running = workspace("running", (rows, heads, latent_dim), torch.float32)
                running_lse = workspace("running_lse", (rows, heads), torch.float32)
                running.zero_()
                running_lse.fill_(-float("inf"))
            raw_cache = kv.view(-1, params.kernel_page_size, kv.shape[-1])
            if fp8:
                raw_cache = raw_cache.view(torch.uint8)
            sfa_ingress = (
                params.ingress_plans.get("sfa") if (fp8 and params.query_cp) else None
            )
            use_direct = sfa_ingress is not None and sfa_ingress.has_direct_buffer()
            try:
                for block in execution.blocks:
                    if use_direct:
                        with profile_scope("RTP::attention.dsa.sfa.kv_cache_direct"):
                            history = sfa_ingress.materialize_sfa_block(
                                block,
                                raw_cache,
                                params.block_table,
                                params.cache_adapter,
                                workspace=workspace,
                                allow_reserved_block_zero=params.is_warmup,
                            )
                    else:
                        with profile_scope("RTP::attention.dsa.sfa.kv_cache_read"):
                            history = params.cache_adapter.read_prefix_chunk(
                                raw_cache,
                                params.block_table,
                                block.descriptor,
                                workspace=workspace,
                                allow_reserved_block_zero=params.is_warmup,
                            )
                    if fp8:
                        from rtp_llm.ops.compute_ops import rtp_llm_ops

                        dense = workspace(
                            "cache.dequant",
                            (history.shape[0], self.kv_lora_rank + self.qk_rope_head_dim),
                            torch.bfloat16,
                        )
                        table, lengths, starts = block.fp8_dequant_metadata
                        # Reuse the existing 656-byte codec on a canonical chunk;
                        # only this bounded BF16 chunk is materialized after transport.
                        with profile_scope("RTP::attention.dsa.sfa.kv_dequant"):
                            rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
                                history.view(1, history.shape[0], 656),
                                dense,
                                table,
                                lengths,
                                starts,
                                1,
                                history.shape[0],
                            )
                        history = dense
                    with profile_scope("RTP::attention.dsa.sfa.chunk_slot_map"):
                        map_dsa_chunk_slots(topk_indices, params, block, slots)
                    with profile_scope("RTP::attention.dsa.sfa.chunk_qk_pv"):
                        partial, lse = self._attention(query, history.unsqueeze(1), slots)
                    if chunked:
                        with profile_scope("RTP::attention.dsa.sfa.chunk_latent_lse_merge"):
                            merge_mla_states_in_place(
                                running,
                                running_lse,
                                partial[:, :heads],
                                lse[:, :heads],
                                raw_partial_lse=True,
                            )
                    else:
                        # BF16 sparse Prefill already writes zero for empty rows.
                        latent = partial[:, :heads]
                    del partial, lse, history
            finally:
                if sfa_ingress is not None:
                    sfa_ingress.clear_direct_buffer()
            if chunked:
                # Reuses the now-dead KV arena; only one cast and V-up per layer.
                latent = workspace("latent", (rows, heads, latent_dim), torch.bfloat16)
                with profile_scope("RTP::attention.dsa.sfa.final_latent_cast"):
                    latent.copy_(running)
        value_up(latent, output)
        output = self.communicator.restore_queries(output)
        execution.finish()
        return output

    def forward(
        self, q, kv, topk_indices, kv_scale=None, layer_id=0, prepared_query=False
    ):
        from rtp_llm.models_py.triton_kernels.mla.dsa_kv_chunk import (
            map_dsa_chunk_slots,
            normalize_sparse_partial,
        )
        from rtp_llm.models_py.triton_kernels.mla.lse_merge import (
            merge_attention_states_in_place as merge_mla_states_in_place,
        )

        params = self.params
        execution = params.sfa_execution
        workspace = execution.begin()
        heads = self.communicator.heads
        if prepared_query or (
            params.is_prefill and params.query_cp and q.shape[1] == self.kernel_heads
        ):
            # The producer has already built the kernel's final layout (Prefill query CP,
            # SparseMlaPageRRImpl.decode_query).
            query = q
        else:
            query = self._prefill(q) if params.is_prefill else self._decode(q)
            query = F.pad(query, (0, 0, 0, self._pad_heads - heads)).contiguous()
        rows, value_dim = query.shape[0], self.workspace_owner.value_dim
        if not execution.blocks:
            output = query.new_zeros((rows, heads, value_dim))
            execution.finish()
            if params.is_prefill:
                return self.communicator.restore_queries(output)
            if (
                self.mega_a2a is None
                and self.communicator is not None
                and self.communicator.is_query_cp_layout
            ):
                return output
            return output[
                :,
                params.shard_rank
                * self.num_heads : (params.shard_rank + 1)
                * self.num_heads,
            ]
        if params.is_prefill:
            return self._prefill_kv_chunks(query, kv, topk_indices, layer_id, workspace)
        chunked = len(execution.blocks) > 1
        direct_pair = getattr(execution, "_direct_mega_topk", None)
        execution._direct_mega_topk = None
        use_direct_slots = (
            not chunked
            and direct_pair is not None
            and direct_pair[0] is topk_indices
        )
        if use_direct_slots:
            slots = topk_indices
            lengths = direct_pair[1]
            counts = (
                direct_pair[1]
                if self._decode_fp8_backend() == "metadata_free"
                else None
            )
        else:
            lengths = workspace("lengths", (rows,), torch.int32)
            slots = workspace("slots", (rows, self.top_k), torch.int32)
            # The metadata-free kernel reads its per-row topk_length from the slot map.
            counts = (
                workspace("owned_slots", (rows,), torch.int32)
                if self._decode_fp8_backend() == "metadata_free"
                else None
            )
        weights = self.workspace_owner.value_weights[layer_id]
        if chunked:
            running = workspace("running", (rows, heads, value_dim), torch.float32)
            running_lse = workspace("running_lse", (rows, heads), torch.float32)
            projected = workspace("projected", (rows, heads, value_dim), torch.bfloat16)
            partial_lse = workspace("partial_lse", (rows, heads), torch.float32)
            running.zero_()
            running_lse.fill_(-float("inf"))
            lse_scale = 1.0
        elif self.mega_a2a is not None:
            projected = self.mega_a2a.output(rows)
            partial_lse = self.mega_a2a.lse(rows)
            lse_scale = 1.0 / math.log(2)
        else:
            projected = workspace("output", (rows, heads, value_dim), torch.bfloat16)
            partial_lse = workspace("partial_lse", (rows, heads), torch.float32)
            lse_scale = 1.0 / math.log(2)
        for number, block in enumerate(execution.blocks):
            # Decode retains owner-local paged reads and projected-state DCP
            # combine. The Prefill latent merge policy is selected above.
            history = kv.view(-1, kv.shape[-1])
            if not use_direct_slots:
                with profile_scope("RTP::attention.dsa.sfa.chunk_slot_map"):
                    map_dsa_chunk_slots(
                        topk_indices,
                        params,
                        block,
                        slots,
                        block_table=execution.block_ids,
                        lengths=lengths if number == 0 else None,
                        counts=counts,
                    )
            with profile_scope("RTP::attention.dsa.sfa.chunk_qk_pv"):
                partial, lse = self._attention(
                    query, history.unsqueeze(1), slots, counts
                )
                normalize_sparse_partial(
                    partial, lse, heads, partial_lse, lengths, lse_scale=lse_scale
                )
            # Linear V-up is per head and preserves the original attention LSE.
            with profile_scope("RTP::attention.dsa.sfa.chunk_v_up"):
                torch.bmm(
                    partial[:, :heads].transpose(0, 1),
                    weights,
                    out=projected.transpose(0, 1),
                )
            if chunked:
                with profile_scope("RTP::attention.dsa.sfa.chunk_lse_merge"):
                    merge_mla_states_in_place(
                        running, running_lse, projected, partial_lse
                    )
            del partial, lse, history
        if self.mega_a2a is not None:
            # MegaA2A: the merged state and its base-2 LSE (-inf without local keys) go straight to
            # the symmetric sources the peers pull from.
            with profile_scope("RTP::attention.dsa.sfa.mega_a2a"):
                if chunked:
                    self.mega_a2a.output(rows).copy_(running)
                    lse = torch.mul(
                        running_lse, 1.0 / math.log(2), out=self.mega_a2a.lse(rows)
                    )
                    lse.masked_fill_((lengths <= 0)[:, None], -float("inf"))
                output = self.mega_a2a.merge(rows).transpose(0, 1)
            execution.finish()
            return output
        if chunked:
            output = workspace("output", (rows, heads, value_dim), torch.bfloat16)
            output.copy_(running)
            # Only the DCP boundary converts to the established base-2 contract.
            lse_base2 = (running_lse / math.log(2)).contiguous()
        else:
            output, lse_base2 = projected, partial_lse
        output = self.communicator.combine(
            output, lse_base2, lengths, output_dim=value_dim
        ).transpose(0, 1)
        execution.finish()
        return output


class SparseMlaPageRRImpl(SparseMlaImpl):
    def __init__(
        self,
        config,
        parallelism,
        weights,
        inputs,
        fmha_config,
        is_cuda_graph,
        *,
        workspace_owner,
        query_rows: int,
        execution_phase=None,
    ):
        if execution_phase not in (None, "indexer", "sfa"):
            raise ValueError(f"Unknown DSA execution phase: {execution_phase}")
        self.execution_phase = execution_phase
        if workspace_owner is None:
            raise ValueError("Sparse PageRR attention requires a model-owned workspace")
        self.workspace_owner = workspace_owner
        # Query-CP weights retain every head in all phases, including local
        # Decode and target verification where no Prefill layout is prepared.
        attention = config.getAttentionConfigs(
            1 if workspace_owner.prefill_query_cp else parallelism.get_attn_tp_size()
        )
        if attention.mla_fp8_compute:
            raise ValueError(
                "DSA SFA uses BF16 computation independently of cache dtype"
            )
        self.page_rr_params = DsaPageRRParams(
            attention,
            parallelism,
            max_seq_len=int(config.max_seq_len),
            workspace_owner=workspace_owner,
            is_cuda_graph=is_cuda_graph,
            query_rows=query_rows,
        )
        super().__init__(
            attention,
            inputs,
            weights.weights,
            None,
            fmha_config,
            max_seq_len=config.max_seq_len,
            is_cuda_graph=is_cuda_graph,
            parallelism_config=parallelism,
            fmha_impl=PageRRSparseMlaOp,
            apply_rope=False,
            fmha_impl_kwargs={"workspace_owner": workspace_owner},
        )
        # SM100 sparse Decode loads FP32 scales through E8M0 conversion.
        # Prefill and Decode must therefore write the same power-of-two scales.
        self.kv_cache_write_op.use_ue8m0 = workspace_owner.sfa_use_fp8

    def decode_query(self, query, layer_id):
        """Absorbed decode query of every head [rows, heads, 192] in the kernel's head layout.

        For producers that compute all heads on every rank: the result skips
        the query all-gather and padding of forward(); kc must hold every head.
        """
        from rtp_llm.models_py.triton_kernels.mla.dsa_buffer_ops import absorbed_query

        heads = query.shape[1]
        key_up = self.weights[layer_id][W.mla_kc]
        if key_up.shape[0] != heads:
            raise ValueError("an all-head decode query needs the all-head kc weight")
        return absorbed_query(
            query, key_up, self.kv_lora_rank, self.fmha_impl.decode_kernel_heads
        )

    def write_decode_cache(self, latent, suffix, kv_cache):
        """forward()'s cache write, for producers of decode_query (K3.1 applies no RoPE here)."""
        self._write_kv_cache(latent, suffix, kv_cache)

    def forward_decode_prepared(self, query, kv_cache, layer_id, topk_indices):
        """forward() over a decode_query result whose step's cache write_decode_cache has written."""
        base = kv_cache.kv_cache_base
        return self.fmha_impl.forward(
            query,
            base.view(-1, 1, base.size(-1)),
            topk_indices,
            layer_id=layer_id,
            prepared_query=True,
        )

    def create_params(self, inputs):
        self.fmha_params = self.page_rr_params
        self.rope_params = self.page_rr_params
        self.cp_params = self.page_rr_params
        self.prepare(inputs)

    def _write_kv_cache(self, compressed_kv, k_pe, kv_cache):
        params = self.page_rr_params
        if not (params.is_prefill and params.query_cp):
            return super()._write_kv_cache(compressed_kv, k_pe, kv_cache)
        ingress = params.ingress_plans["sfa"]
        if (
            ingress.use_fp8
            and self.kv_cache_write_op.kv_cache_type == "fp8_ds_mla"
        ):
            with profile_scope("RTP::attention.mla.kv_cache_write"):
                ingress.run_fp8_sfa(
                    compressed_kv,
                    k_pe,
                    kv_cache.kv_cache_base,
                    params.kernel_page_size,
                    self.kv_cache_write_op.scale,
                    use_ue8m0=self.kv_cache_write_op.use_ue8m0,
                )
            return
        # Global positions are carried by the shared CP plan. Address mapping
        # is applied only after the projected values reach every cache owner.
        width = self.kv_lora_rank + self.rope_head_dim
        if (
            compressed_kv.stride() == (width, 1)
            and k_pe.stride() == (width, 1)
            and k_pe.untyped_storage().data_ptr()
            == compressed_kv.untyped_storage().data_ptr()
            and k_pe.storage_offset()
            == compressed_kv.storage_offset() + self.kv_lora_rank
        ):
            values = compressed_kv.as_strided(
                (compressed_kv.shape[0], width), (width, 1)
            )
        else:
            values = torch.cat((compressed_kv, k_pe), dim=-1)

        def write(value, slots):
            self.kv_cache_write_op.forward(
                value[:, : self.kv_lora_rank],
                value[:, self.kv_lora_rank :],
                kv_cache,
                SimpleNamespace(slot_mapping=slots),
            )

        with profile_scope("RTP::attention.mla.kv_cache_write"):
            params.ingress_plans["sfa"].run(values, write)

    def _apply_input_bmm(self, q, layer_id):
        params = self.page_rr_params
        query_cp = params.is_prefill and params.query_cp
        if not query_cp and q.shape[1] == self.num_heads:
            return super()._apply_input_bmm(q, layer_id)
        from rtp_llm.models_py.triton_kernels.mla.dsa_buffer_ops import absorbed_query
        from rtp_llm.utils.model_weight import W

        if q.shape[1] != self.workspace_owner.heads:
            raise ValueError("Sparse replicated Q must contain every attention head")
        with profile_scope("RTP::attention.mla.absorb_q"):
            return absorbed_query(
                q,
                self.weights[layer_id][W.mla_kc],
                self.kv_lora_rank,
                self.fmha_impl.kernel_heads if query_cp else q.shape[1],
                fuse_suffix=query_cp,
            )

    @property
    def skip_host_block_table_mirror_d2h(self) -> bool:
        return bool(
            self.page_rr_params.is_cuda_graph
            and (
                not self.attn_inputs.is_prefill
                or self.attn_inputs.is_target_verify
                or self.attn_inputs.is_draft_extend
            )
        )

    def prepare_cuda_graph(self, inputs):
        """The captured forward prepares the replay metadata."""

    def prepare_in_graph(self, inputs):
        # Page-RR owns the graph-stable Decode metadata and its update kernels.
        self.prepare(inputs, forbid_realloc=True)

    def prepare(self, inputs, forbid_realloc=False):
        self.page_rr_params.prepare(inputs, forbid_realloc=forbid_realloc)
        # Reserve the small Decode SFA arena before freezing the Graph
        # Indexer's history capacity. Actual execution still runs Indexer first.
        phases = (
            ("sfa", "indexer")
            if (
                self.page_rr_params.is_cuda_graph and not self.page_rr_params.is_prefill
            )
            else ("indexer", "sfa")
        )
        if self.execution_phase is not None and (
            self.page_rr_params.is_prefill or forbid_realloc
        ):
            phases = (self.execution_phase,)
        for phase in phases:
            self.page_rr_params.prepare_execution(phase)
        self.attn_inputs = inputs
        self.fmha_impl.plan(
            self.page_rr_params, self.page_rr_params.block_table, inputs
        )
