"""Sparse GQA FMHA impl for qwen4's full-attention layers.

The indexer picks which compressed-block tokens each query may read; this impl
consumes that selection and runs :func:`sparse_prefill_attn
<rtp_llm.models_py.kernels.cuda.qsa.sparse_fmha.sparse_prefill_attn>` instead
of the dense attention.

Routing uses checkpoint-derived ``attn_configs.is_sparse`` and the ordinary
attention metadata. Layout and publication preflights run before cache writes.

Scope of this restricted production bridge:

* the model-side indexer hands over packed ``[tokens, selected]`` indices;
* main Q/K RoPE and K/V cache writes use the same fused production op as TRT
  prefill, including the common cache-store hook;
* ordinary prefill sparse attention reads this invocation's rotated K/V;
* MTP draft incremental prefill reads the full visible
  prefix and candidate window from the main paged K/V cache;
* ordinary decode can read selected tokens from the main paged K/V cache.

Target verification is bounded by one compression group. Padded-batch decode,
target verification and bounded draft prefill support CUDA Graph. Layout and
publication preflights complete before either side or main-cache writes.
"""

import logging
import os
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, Optional, Union

import torch

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.attn_factory import (
    AttentionImpl,
    AttnImplFactory,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.ops import AttentionConfigs, FMHAConfig, ParallelismConfig, RopeStyle
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs
from rtp_llm.ops.fused_rope_kvcache_op import (
    FusedRopeKVCacheDecodeOp,
    FusedRopeKVCachePrefillOpQKVOut,
)

from . import fmha_inputs, fmha_validation
from .flashinfer_indexer import use_flashinfer_qsa
from .fmha_plans import IncrementalPrefillInputs, PagedInputs

if TYPE_CHECKING:
    from .flashinfer_qtoken import PagedQTokenG8


@cache
def _log_host_reader():
    logging.getLogger(__name__).info("[qsa-hisparse] backend=host_paged_reader")


class SparseGqaFmhaImpl(FMHAImplBase):
    """Block-sparse GQA attention for qwen4 prefill and paged decode."""

    batch_invariant = False

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
        *,
        batch_invariant: bool = False,
    ) -> None:
        self.attn_configs = attn_configs
        self.attn_inputs = attn_inputs
        self.parallelism_config = parallelism_config
        self.batch_invariant = batch_invariant
        self.head_num = attn_configs.head_num
        self.kv_head_num = attn_configs.kv_head_num
        self.head_dim = attn_configs.size_per_head
        if self.head_num % self.kv_head_num != 0:
            raise ValueError(
                f"head_num {self.head_num} not divisible by kv_head_num "
                f"{self.kv_head_num}"
            )
        self.q_width = self.head_num * self.head_dim
        self.kv_width = self.kv_head_num * self.head_dim
        self.is_prefill = bool(attn_inputs.is_prefill)
        self.is_target_verify = bool(attn_inputs.is_target_verify)
        self._is_mtp_draft = False
        self._selected_indices: Optional[torch.Tensor] = None
        self._trusted_selected_indices = False
        self._trusted_prefill_cu_seqlens: Optional[torch.Tensor] = None
        self._qsa_main_cache_mutation_started = False
        self._qsa_target_visible_lengths = None
        self._qsa_main_geometry = None
        self._flashinfer_qtoken: Optional["PagedQTokenG8"] = None
        self._qtoken_is_mtp_draft = False
        self._host_reader = None
        self._host_preflight_validated = False
        self._validate_runtime_mode()
        rope_writer_cls = (
            FusedRopeKVCachePrefillOpQKVOut
            if self.is_prefill
            else FusedRopeKVCacheDecodeOp
        )
        self.rope_kvcache_impl = rope_writer_cls(attn_configs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    def _eager_prefill_needs_host_reader(self, page_tokens: int) -> bool:
        """Return True iff eager prefill has a prefix page that may live on Host."""
        if not self._has_nonzero_prefill_prefix():
            return False
        host_table = getattr(self.attn_inputs, "kv_cache_kernel_block_id", None)
        prefixes = self.attn_inputs.prefix_lengths
        if (
            isinstance(host_table, torch.Tensor)
            and host_table.device.type == "cpu"
            and host_table.ndim == 2
            and prefixes.device.type == "cpu"
            and prefixes.numel() == host_table.shape[0]
        ):
            for row, prefix in enumerate(prefixes.tolist()):
                if prefix <= 0:
                    continue
                prefix_pages = (prefix + page_tokens - 1) // page_tokens
                if prefix_pages > host_table.shape[1]:
                    return True
                if bool((host_table[row, :prefix_pages] <= 0).any().item()):
                    return True
            return False
        return True

    def prepare_host_reader(
        self,
        kv_cache,
        tokens,
        atom_tokens,
        graph_scratch=None,
        *,
        layer_hot_caches=None,
        stats_counters=None,
        hot_pages=None,
        max_persistent_queries=1,
        is_cuda_graph=None,
    ):
        from .host_paged_reader import HostPagedReader

        inputs = self.attn_inputs
        directory = getattr(inputs, "qsa_host_pages", None)
        if directory is None or kv_cache.qsa_host_offsets is None:
            return
        ragged = self.is_prefill and not self.is_target_verify and not inputs.is_cuda_graph
        if ragged and not self._eager_prefill_needs_host_reader(kv_cache.seq_size_per_block):
            return
        _log_host_reader()
        batch, columns, _ = directory.shape
        queries = 8 if ragged else tokens // batch
        slot_cap = int(getattr(inputs, "qsa_host_cache_slot_capacity", 0) or 0)
        graph_mode = bool(inputs.is_cuda_graph if is_cuda_graph is None else is_cuda_graph)
        self._host_reader = HostPagedReader(
            batch=1 if ragged else batch,
            columns=columns,
            queries=queries,
            width=self.attn_configs.indexer_topk * atom_tokens + atom_tokens - 1,
            page_tokens=kv_cache.seq_size_per_block,
            atom_tokens=atom_tokens,
            q_heads=self.head_num,
            kv_heads=self.kv_head_num,
            head_dim=self.head_dim,
            kv_pool=kv_cache.kv_cache_base,
            hot_pages=hot_pages,
            max_slots=1 if ragged else (slot_cap if slot_cap > 0 else batch),
            max_persistent_queries=1 if ragged else max_persistent_queries,
            persistent=not ragged,
            is_cuda_graph=graph_mode,
            layer_hot_caches=layer_hot_caches,
            stats_counters=stats_counters,
            shared_scratch=graph_scratch,
        )

    def _host_metadata(self, table, visible, selected, row=None):
        inputs = self.attn_inputs
        directory = inputs.qsa_host_pages
        generations = inputs.qsa_host_row_generations
        errors = inputs.qsa_host_row_errors
        cache_slots = getattr(inputs, "qsa_host_cache_slots", None)
        if row is not None:
            directory = directory[row : row + 1]
            generations = generations[row : row + 1]
            errors = errors[row : row + 1]
            cache_slots = None
        return dict(
            selected=selected,
            visible_lengths=visible,
            device_table=table,
            expected_generations=generations,
            host_pages=directory,
            row_errors=errors,
            cache_slots=cache_slots,
        )

    def _read_host_paged(self, query, cache, table, visible, selected, gate=None, row=None):
        return self._host_reader.read(
            query, cache, output_gate=gate, **self._host_metadata(table, visible, selected, row)
        )

    def _checked_rope_params(self, kv_cache, plan):
        row_errors = getattr(self.attn_inputs, "qsa_host_row_errors", None)
        if row_errors is None:
            return self.rope_params
        if (
            not getattr(self, "_host_preflight_validated", False)
            and getattr(self.attn_inputs, "qsa_host_pages", None) is not None
            and kv_cache is not None
            and getattr(kv_cache, "qsa_host_offsets", None) is not None
        ):
            from .host_paged_reader import (
                required_host_payload_bytes,
                validate_host_preflight,
            )

            visible_lengths = None
            has_device_lengths = (
                getattr(self.attn_inputs, "prefix_lengths_device", None) is not None
                and getattr(self.attn_inputs, "input_lengths_device", None) is not None
                if self.is_prefill
                else getattr(self.attn_inputs, "sequence_lengths_plus_1_device", None) is not None
            )
            if not has_device_lengths and plan is not None and getattr(plan, "kv_lens", None) is not None:
                kv_lens = plan.kv_lens
                if kv_lens.ndim == 2:
                    visible_lengths = kv_lens.max(dim=-1).values
                elif kv_lens.ndim == 1:
                    visible_lengths = kv_lens
            validate_host_preflight(
                self.attn_inputs,
                page_tokens=int(getattr(kv_cache, "seq_size_per_block", self.attn_configs.kernel_tokens_per_block)),
                resident_pages=int(kv_cache.kv_cache_base.shape[0]),
                required_payload_bytes=required_host_payload_bytes(
                    kv_cache, self.kv_head_num, self.head_dim
                ),
                visible_lengths=visible_lengths,
            )
            self._host_preflight_validated = True
        if getattr(self.rope_params, "kv_cache_offset", None) is None:
            return self.rope_params
        return self._masked_rope_params()

    def _masked_rope_params(self):
        from .host_paged_reader import suppress_live_writes

        return replace(
            self.rope_params,
            kv_cache_offset=suppress_live_writes(self.rope_params.kv_cache_offset, self.attn_inputs.qsa_host_row_errors),
        )

    def _paged_kv_scale_args(self, cache):
        from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
            main_kv_scale_view,
        )

        if cache is None:
            return {}
        scale = getattr(cache, "kv_scale_base", None)
        view = main_kv_scale_view(
            cache.kv_cache_base,
            scale,
            kv_heads=self.kv_head_num,
            page_size=int(self.attn_configs.kernel_tokens_per_block),
        )
        return {} if view is None else {"kv_scale": view}

    def _validate_runtime_mode(self) -> None:
        """Keep the correctness bridge inside its deliberately narrow scope."""
        inputs = self.attn_inputs
        if inputs.is_target_verify and not self.is_prefill:
            raise RuntimeError(
                "qwen4_exp sparse GQA target verification must use context-style prefill"
            )
        if inputs.context_parallel_info is not None:
            raise RuntimeError(
                "qwen4_exp sparse GQA does not support context parallelism"
            )
        if self.is_prefill and inputs.cache_store_inputs is not None:
            from rtp_llm.models_py.model_desc.qwen4_exp_runtime.pd_publication import (
                validate_pd_cache_inputs,
            )

            validate_pd_cache_inputs((inputs,))

    def set_mtp_draft_mode(self, enabled: bool) -> None:
        """Explicitly select the MTP draft incremental-prefill bridge.

        The flag lives on this model-local implementation rather than on the
        pybind ``PyAttentionInputs`` object.  It must be set by the Qwen4 MTP
        model before side-cache validation/writes; a non-zero prefix alone is
        deliberately not treated as sufficient evidence that this mode is
        safe. Prefix-free draft prefill deliberately keeps the ordinary local
        sparse-prefill path; the paged bridge is selected only once a prefix
        exists.
        """
        if not isinstance(enabled, bool):
            raise TypeError("qwen4_exp MTP draft mode must be a bool")
        if enabled and (not self.is_prefill or self.is_target_verify):
            raise RuntimeError(
                "qwen4_exp MTP draft mode only supports ordinary prefill"
            )
        if self._selected_indices is not None:
            raise RuntimeError(
                "qwen4_exp MTP draft mode cannot change with an unconsumed selection"
            )
        was_mtp_draft = self._is_mtp_draft
        self._is_mtp_draft = enabled
        if (
            enabled
            and not was_mtp_draft
            and self._is_draft_graph()
            and hasattr(self.rope_kvcache_impl, "prepare_with_padding_sentinel")
        ):
            self.rope_params = self.rope_kvcache_impl.prepare_with_padding_sentinel(
                self.attn_inputs
            )

    def begin_qsa_cache_transaction(self) -> None:
        """Reset the main-cache phase before the paired side-cache write."""
        self._qsa_main_cache_mutation_started = False
        self._qsa_target_visible_lengths = None
        self._qsa_main_geometry = None

    def qsa_main_cache_mutation_started(self) -> bool:
        """Whether the fused main KV writer may have mutated its cache."""
        return self._qsa_main_cache_mutation_started

    def _is_prefix_reuse_prefill(self) -> bool:
        """Whether this prefill batch contains a nonzero prefix."""
        return (
            self.is_prefill
            and not self.is_target_verify
            and self._has_nonzero_prefill_prefix()
        )

    def _has_nonzero_prefill_prefix(self) -> bool:
        prefixes = self.attn_inputs.prefix_lengths
        return bool(prefixes.numel()) and bool(torch.any(prefixes != 0).item())

    def _validate_main_paged_geometry(
        self,
        cache: torch.Tensor,
        block_table: torch.Tensor,
        sequence_bases: torch.Tensor,
        query_lengths: torch.Tensor,
        device: torch.device,
        graph_capture: bool = False,
        checks=None,
    ) -> int:
        return fmha_validation._validate_main_paged_geometry(
            self,
            cache,
            block_table,
            sequence_bases,
            query_lengths,
            device,
            graph_capture,
            checks,
        )

    def validate_qsa_before_side_write(
        self,
        qsa_runtime,
        indexer,
        hidden_states: torch.Tensor,
    ) -> None:
        self._prepare_flashinfer_qtoken(qsa_runtime, hidden_states)
        return fmha_validation.validate_qsa_before_side_write(
            self, qsa_runtime, indexer, hidden_states
        )

    def _prepare_flashinfer_qtoken(self, runtime, hidden_states):
        if getattr(self, "_host_reader", None) is not None:
            return
        if self.batch_invariant:
            return
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context import (
            Qwen4ExpQSARuntimeContext,
        )

        if (
            getattr(self, "_flashinfer_qtoken", None) is not None
            or type(runtime) is not Qwen4ExpQSARuntimeContext
            or runtime.main_inputs is not self.attn_inputs
            or runtime.main_cache is None
        ):
            return
        pool = runtime.main_cache.kv_cache_base
        geometry = self.head_num, self.kv_head_num, self.head_dim
        # The 48L native decode writer derives physical page offsets from
        # head geometry. Its writes agree with the qtoken view on compact pages.
        supported_geometry = geometry == (64, 4, 256) or (
            geometry == (24, 2, 256)
            and pool.stride(0) == 2 * self.kv_head_num * 128 * 256
            and not self.is_prefill
            and not self.is_target_verify
        )
        if (
            pool.dtype != torch.bfloat16
            or hidden_states.dtype != torch.bfloat16
            or not pool.is_cuda
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(pool.device) not in ((10, 0), (10, 3))
            or self.attn_configs.indexer_topk != 512
            or not supported_geometry
            or self.attn_configs.kernel_tokens_per_block != 128
        ):
            return
        from .flashinfer_qtoken import PagedQTokenG8

        inputs = self.attn_inputs
        lengths = inputs.input_lengths if self.is_prefill else inputs.sequence_lengths
        tokens = hidden_states.shape[0]
        table = inputs.kv_cache_kernel_block_id_device
        batch = lengths.numel()
        if lengths.device.type != "cpu" or not batch or not tokens:
            return
        page_size, pages = fmha_validation._validate_main_cache_layout(
            self, pool, table, batch, pool.device
        )
        host_table = inputs.kv_cache_kernel_block_id
        if (
            not isinstance(host_table, torch.Tensor)
            or host_table.device.type != "cpu"
            or host_table.shape != table.shape
            or host_table.dtype != torch.int32
        ):
            return
        if self.is_prefill:
            if inputs.prefix_lengths.device.type != "cpu":
                return
            query_lengths = lengths.tolist()
            prefixes = inputs.prefix_lengths.tolist()
            if len(prefixes) != batch or (
                not self._is_draft_graph() and sum(query_lengths) != tokens
            ):
                raise ValueError(
                    "QToken prefill query lengths do not partition the projection"
                )
            ends = [p + n for p, n in zip(prefixes, query_lengths)]
        else:
            if batch != tokens:
                raise ValueError("QToken decode needs one projected query per request")
            query_lengths, prefixes = [1] * batch, lengths.tolist()
            ends = [n + 1 for n in prefixes]
        rows = host_table.numpy()
        for row, end, base, length in zip(rows, ends, prefixes, query_lengths):
            if length < 0 or base < 0 or end > row.size * page_size:
                raise ValueError("QToken visible KV exceeds the page table")
            if not length or (inputs.is_s_padded and not row.any()):
                continue
            visible = row[: (end + page_size - 1) // page_size]
            if ((visible <= 0) | (visible >= pages)).any():
                raise ValueError("QToken visible KV resolves to an invalid page")
        self._flashinfer_qtoken = PagedQTokenG8(
            inputs,
            hidden_states.shape,
            pool,
            q_heads=self.head_num,
            kv_heads=self.kv_head_num,
            split_kv=not self.is_prefill
            or self.is_target_verify
            or max(query_lengths) <= 8,
        )
        self._qtoken_is_mtp_draft = runtime.is_mtp_draft

    def set_selected_indices(self, selected_indices: torch.Tensor) -> None:
        """Set one layer's packed selection without widening the global FMHA ABI."""
        if self._selected_indices is not None:
            raise RuntimeError("qwen4_exp sparse GQA has an unconsumed selection")
        self._selected_indices = selected_indices
        self._trusted_selected_indices = False
        self._trusted_prefill_cu_seqlens = None

    def set_trusted_selected_indices(
        self,
        selected_indices: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> None:
        """Accept a selection produced by this model's causal QSA indexer."""
        self.set_selected_indices(selected_indices)
        self._trusted_selected_indices = True
        self._trusted_prefill_cu_seqlens = cu_seqlens

    def _prepare_paged_inputs(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        selected_indices: torch.Tensor,
    ) -> dict:
        return fmha_inputs._prepare_paged_inputs(self, qkv, kv_cache, selected_indices)

    def _prepare_incremental_prefill_inputs(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        selected_indices: torch.Tensor,
    ) -> dict:
        return fmha_inputs._prepare_incremental_prefill_inputs(
            self, qkv, kv_cache, selected_indices
        )

    @staticmethod
    def support(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        """Sparse GQA owns explicitly enabled sparse, non-MLA attention."""
        return bool(
            attn_configs.is_sparse
            and not attn_configs.use_mla
            and attn_configs.use_sparse_gqa_fmha
        )

    def _is_draft_graph(self) -> bool:
        return bool(
            self.attn_inputs.is_cuda_graph
            and self.is_prefill
            and not self.is_target_verify
            and self._is_mtp_draft
        )

    def _forward_draft_graph(self, qkv, kv_cache, selected_indices, output_gate=None):
        from rtp_llm.models_py.kernels.cuda.qsa.draft_layout_triton import (
            try_pack_inputs,
            try_unpack_output,
        )
        from rtp_llm.models_py.kernels.cuda.qsa.draft_paged_fmha import (
            try_draft_paged_attention,
        )
        from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
            sparse_paged_gqa_attn,
        )
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.draft_prefill_graph import (
            draft_graph_lanes,
            draft_graph_rows,
        )

        if kv_cache is None or kv_cache.kv_cache_base.dtype not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
        ):
            raise RuntimeError(
                "qwen4_exp draft Graph requires BF16 or FP8 E4M3 main KV cache"
            )
        tokens = int(qkv.shape[0])
        batch = int(self.attn_inputs.input_lengths_device.numel())
        lanes = draft_graph_lanes(self.attn_inputs, tokens)
        if (
            selected_indices.ndim != 2
            or selected_indices.shape[0] != tokens
            or selected_indices.dtype != torch.int32
        ):
            raise RuntimeError("qwen4_exp draft Graph query/selection capacity changed")
        params = self._checked_rope_params(kv_cache, None)
        self._qsa_main_cache_mutation_started = True
        qkv = self.rope_kvcache_impl.forward(qkv, kv_cache, params)
        direct = None if getattr(self, "_host_reader", None) is not None else try_draft_paged_attention(
            qkv,
            selected_indices,
            self.attn_inputs.input_lengths_device,
            self.attn_inputs.prefix_lengths_device,
            self.attn_inputs.cu_seqlens_device,
            kv_cache.kv_cache_base,
            self.attn_inputs.kv_cache_kernel_block_id_device,
            heads=self.head_num,
            kv_heads=self.kv_head_num,
            head_dim=self.head_dim,
            page_size=int(self.attn_configs.kernel_tokens_per_block),
            gate=output_gate,
            **self._paged_kv_scale_args(kv_cache),
        )
        if direct is not None:
            return direct
        sources, inverse, valid, _, visible = draft_graph_rows(self.attn_inputs, tokens)
        packed = try_pack_inputs(
            qkv,
            selected_indices,
            sources,
            visible,
            heads=self.head_num,
            head_dim=self.head_dim,
        )
        if packed is None:
            query = (
                qkv[:, : self.q_width]
                .index_select(0, sources)
                .view(batch, lanes, self.head_num, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            selected = selected_indices.index_select(0, sources).view(batch, lanes, -1)
            selected = torch.where(visible.unsqueeze(-1) > 0, selected, -1)
        else:
            query, selected = packed
        if getattr(self, "_host_reader", None) is not None:
            output = self._read_host_paged(
                query, kv_cache, self.attn_inputs.kv_cache_kernel_block_id_device, visible, selected
            )
        else:
            output = sparse_paged_gqa_attn(
                query,
                kv_cache.kv_cache_base,
                self.attn_inputs.kv_cache_kernel_block_id_device,
                visible.contiguous(),
                selected.contiguous(),
                page_size=int(self.attn_configs.kernel_tokens_per_block),
                kv_head_num=self.kv_head_num,
                **self._paged_kv_scale_args(kv_cache),
                graph_capture=True,
            )
        unpacked = try_unpack_output(output, inverse, valid, gate=output_gate)
        if unpacked is not None:
            return unpacked
        output = (
            output.transpose(1, 2)
            .reshape(tokens, self.q_width)
            .index_select(0, inverse)
        )
        output = torch.where(valid.unsqueeze(1), output, 0)
        return output if output_gate is None else output * torch.sigmoid(output_gate)

    def support_cuda_graph(self) -> bool:
        return bool(
            self.attn_inputs.is_cuda_graph
            and (not self.is_prefill or self.is_target_verify or self._is_draft_graph())
        )

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs) -> None:
        """Refresh the captured RoPE page offsets for this replay's block table."""
        if not self.support_cuda_graph():
            raise RuntimeError(
                "qwen4_exp sparse GQA graph prepare requires a graph role"
            )
        if self._is_draft_graph() and hasattr(
            self.rope_kvcache_impl, "refresh_padding_sentinel_params"
        ):
            self.rope_kvcache_impl.refresh_padding_sentinel_params(
                self.rope_params, attn_inputs
            )
            return
        if self.is_target_verify or self._is_draft_graph():
            offset = self.rope_kvcache_impl.prepare_kv_cache_offset(attn_inputs)
        else:
            # Decode also refreshes its stable sequence-length buffer.
            offset = self.rope_kvcache_impl.prepare(
                attn_inputs,
                forbid_reallocation=True,
                snapshot_host_lengths=os.getenv("RTP_LLM_DROP_BROAD_SYNC") == "1",
            ).kv_cache_offset
        captured_offset = self.rope_params.kv_cache_offset
        if (
            offset is None
            or captured_offset is None
            or offset.shape != captured_offset.shape
            or offset.dtype != captured_offset.dtype
        ):
            raise RuntimeError("qwen4_exp sparse GQA graph page geometry changed")
        captured_offset.copy_(offset, non_blocking=True)

    def forward_with_qk_norm_and_output_gate(
        self, qkv, kv_cache, layer_idx, gate, norm
    ):
        if getattr(self, "batch_invariant", False):
            return self.forward_with_output_gate(
                norm(qkv) if norm is not None else qkv, kv_cache, layer_idx, gate
            )
        if (
            norm is not None
            and self.is_target_verify
            and not self._is_mtp_draft
            and not self.attn_configs.use_logn_attn
        ):
            return self.forward(
                qkv, kv_cache, layer_idx, qk_norm=norm, output_gate=gate
            )
        if (
            self._use_qtoken_selection()
            and gate.dtype == torch.bfloat16
            and gate.is_contiguous()
        ):
            return self.forward(
                qkv, kv_cache, layer_idx, qk_norm=norm, output_gate=gate
            )
        if not (
            norm is not None
            and self.is_prefill
            and not self.is_target_verify
            and not self._is_mtp_draft
            and not self.attn_inputs.is_cuda_graph
            and 4093 <= qkv.shape[0] <= 4096
            and self.attn_inputs.input_lengths.numel() == 1
            and self.rope_params.position_ids is not None
            and self.rope_params.max_prefix_length == 0
            and not self.attn_configs.use_logn_attn
        ):
            return self.forward_with_output_gate(
                norm(qkv) if norm is not None else qkv, kv_cache, layer_idx, gate
            )
        return self.forward(qkv, kv_cache, layer_idx, qk_norm=norm) * torch.sigmoid(
            gate
        )

    def forward_with_output_gate(self, qkv, kv_cache, layer_idx, gate):
        if (
            not self.batch_invariant
            and (
                self.is_target_verify
                or not self.is_prefill
                or self._use_qtoken_selection()
                or (
                    self._is_draft_graph()
                    and gate.shape == (qkv.shape[0], self.q_width)
                    and gate.device == qkv.device
                    and not gate.requires_grad
                )
            )
            and gate.dtype == torch.bfloat16
            and gate.is_contiguous()
        ):
            return self.forward(qkv, kv_cache, layer_idx, output_gate=gate)
        return self.forward(qkv, kv_cache, layer_idx) * torch.sigmoid(gate)

    def _use_qtoken_selection(self):
        return (
            getattr(self, "_flashinfer_qtoken", None) is not None
            and self._trusted_selected_indices
            and self._selected_indices is not None
            and self._selected_indices.shape[-1] == 2051
        )

    def _forward_flashinfer_qtoken(self, qkv, kv_cache, selected, gate, norm):
        from libth_transformer_config import check_rope_cache, get_rope_cache_once

        from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
            ZeroCenteredFusedQKRMSNorm,
        )

        rope = self.attn_configs.rope_config
        pos = self.rope_params.position_ids
        base_rope = (
            self._qtoken_is_mtp_draft
            and rope.style == RopeStyle.Base
            and rope.is_neox_style
            and kv_cache.kv_cache_base.stride(0) == 2 * 4 * 128 * 256
        )
        has_row_errors = getattr(self.attn_inputs, "qsa_host_row_errors", None) is not None
        fused_writer = (
            not has_row_errors
            and self.head_num == 64
            and type(norm) is ZeroCenteredFusedQKRMSNorm
            and "forward" not in norm.__dict__
            and not self.attn_configs.use_logn_attn
            and (
                base_rope
                or (
                    rope.style == RopeStyle.Mrope
                    and (rope.mrope_dim1, rope.mrope_dim2, rope.mrope_dim3)
                    == (11, 11, 10)
                )
            )
            and (rope.dim, rope.index_factor, rope.base, rope.scale, rope.offset)
            == (64, 3, 10000000.0, 1.0, 0)
            and isinstance(pos, torch.Tensor)
            and pos.dtype == torch.int32
            and pos.device == qkv.device
            and pos.is_contiguous()
            and pos.numel() == 3 * qkv.shape[0]
            and qkv.is_contiguous()
            and all(
                weight.shape == (256,)
                and weight.device == qkv.device
                and weight.dtype in (torch.bfloat16, torch.float32)
                and weight.is_contiguous()
                for weight in (norm.q_weight, norm.k_weight)
            )
        )
        if fused_writer:
            # Match the native writer's process-wide RoPE cache initialization.
            rope_cache = get_rope_cache_once(rope, self.attn_configs.max_seq_len)
            if base_rope and check_rope_cache(rope, rope_cache):
                # If Base initialized the cache first, the native path uses
                # cached coefficients and distinct decode position handling.
                fused_writer = False
        if not fused_writer and norm is not None:
            qkv = norm(qkv)
        writer_params = self._checked_rope_params(kv_cache, None) if not fused_writer else self.rope_params
        self._qsa_main_cache_mutation_started = True
        if not fused_writer:
            qkv = self.rope_kvcache_impl.forward(qkv, kv_cache, writer_params)
        backend = self._flashinfer_qtoken
        assert backend is not None
        pool = kv_cache.kv_cache_base
        backend.prepare(
            qkv.reshape(qkv.shape[0], -1),
            selected,
            pool,
            pos.view(-1, 3) if fused_writer else None,
            norm if fused_writer else None,
            zero_tail=True,
            base_rope=fused_writer and base_rope,
        )
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        return backend.attend(pool, gate)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache] = None,
        layer_idx: int = 0,
        selected_indices: Optional[torch.Tensor] = None,
        output_gate: Optional[torch.Tensor] = None,
        qk_norm=None,
    ) -> torch.Tensor:
        """Rotate/write packed QKV, then run per-request sparse prefill attention.

        Production calls :meth:`set_selected_indices` immediately before the
        standard three-argument FMHA call. Focused component tests may pass the
        tensor directly. Both forms use packed ``[total_tokens, K]`` indices;
        the legacy uniform ``[B, S, K]`` form is accepted after validation.
        """
        use_qtoken = selected_indices is None and self._use_qtoken_selection()
        if output_gate is not None and not (
            output_gate.shape == (qkv.shape[0], self.q_width)
            and output_gate.dtype == torch.bfloat16
            and output_gate.device == qkv.device
            and output_gate.is_contiguous()
            and (
                self.is_target_verify
                or not self.is_prefill
                or self._is_draft_graph()
                or use_qtoken
            )
        ):
            raise ValueError(
                "fused QSA output gate requires a packed paged decode plan"
            )
        if selected_indices is not None and self._selected_indices is not None:
            raise RuntimeError("qwen4_exp sparse GQA received two selections")
        uses_stored_selection = selected_indices is None
        trusted_selected = uses_stored_selection and self._trusted_selected_indices
        self._trusted_selected_indices = False
        if selected_indices is None:
            selected_indices = self._selected_indices
        if selected_indices is None:
            raise ValueError(
                "SparseGqaFmhaImpl requires the indexer's selected_indices; "
                "the attention module must run the indexer and pass it in"
            )

        self._paged_kv_scale_args(kv_cache)
        if use_qtoken:
            output = self._forward_flashinfer_qtoken(
                qkv, kv_cache, selected_indices, output_gate, qk_norm
            )
            self._selected_indices = None
            self._trusted_prefill_cu_seqlens = None
            return output
        if self._is_draft_graph():
            output = self._forward_draft_graph(
                qkv, kv_cache, selected_indices, output_gate
            )
            if uses_stored_selection:
                self._selected_indices = None
                self._trusted_prefill_cu_seqlens = None
            return output
        is_paged_prefill = fmha_validation.uses_paged_prefill(self)

        paged_plan = None
        if is_paged_prefill:
            paged_plan = self._prepare_incremental_prefill_inputs(
                qkv, kv_cache, selected_indices
            )
        elif self.is_target_verify or not self.is_prefill:
            paged_plan = self._prepare_paged_inputs(qkv, kv_cache, selected_indices)

        writer = self.rope_kvcache_impl
        fused_writer = None
        if (
            qk_norm is not None
            and self.is_target_verify
            and getattr(self, "_host_reader", None) is None
            and getattr(self.attn_inputs, "qsa_host_row_errors", None) is None
        ):
            from rtp_llm.models_py.modules.qwen4_exp.qsa.main_qk_cache import (
                prepare_main_qk_cache,
            )

            fused_writer = prepare_main_qk_cache(
                qkv,
                self.rope_params.position_ids,
                qk_norm,
                self.attn_configs.rope_config,
                kv_cache.kv_cache_base,
                kv_cache.kv_scale_base,
                paged_plan,
                self.rope_params,
            )
            if fused_writer is None:
                qkv = qk_norm(qkv)
        elif qk_norm is not None:
            from rtp_llm.models_py.kernels.cuda.qsa.main_qk_norm_rope import (
                try_main_qk_norm_rope,
            )

            position_ids = self.rope_params.position_ids
            # The MRoPE fast path needs one three-axis id per token; anything
            # else must fall back to the plain norm instead of raising here.
            if int(position_ids.numel()) % 3 == 0:
                prepared = try_main_qk_norm_rope(
                    qkv,
                    position_ids.reshape(-1, 3),
                    qk_norm,
                    self.attn_configs.rope_config,
                )
            else:
                prepared = None
            if prepared is None:
                qkv = qk_norm(qkv)
            else:
                qkv = prepared
                writer = getattr(self, "_norm_rope_plain_writer", None)
                if writer is None:
                    config = AttentionConfigs()
                    for name in (
                        "head_num",
                        "kv_head_num",
                        "size_per_head",
                        "kernel_tokens_per_block",
                        "max_seq_len",
                        "use_logn_attn",
                    ):
                        setattr(config, name, getattr(self.attn_configs, name))
                    config.rope_config.style = RopeStyle.No
                    writer = FusedRopeKVCachePrefillOpQKVOut(config)
                    self._norm_rope_plain_writer = writer
        # Preparation above is read-only. Mark mutation immediately before the
        # native or fused KV/FP32-scale writer; partial launch failures retain
        # the existing fail-stop transaction contract.
        writer_params = self._checked_rope_params(kv_cache, paged_plan)
        self._qsa_main_cache_mutation_started = True
        pre_writer_shape = tuple(qkv.shape)
        if fused_writer is not None:
            from libth_transformer_config import get_rope_cache_once

            # The native writer initializes a process-wide RoPE cache policy
            # even for MRoPE, which cannot use that cache. Preserve its first
            # call here: otherwise a later Base-style MTP layer can initialize
            # the cache instead and silently switch its rotary math path.
            get_rope_cache_once(
                self.attn_configs.rope_config, self.attn_configs.max_seq_len
            )
        qkv = (
            fused_writer.run()
            if fused_writer is not None
            else writer.forward(qkv, kv_cache, writer_params)
        )
        # The production decode writer returns [tokens, q_heads, head_dim] while
        # the paged kernels consume the flat [tokens, width] view.
        if qkv.dim() == 3 and int(qkv.numel()) == int(qkv.shape[0]) * self.q_width:
            qkv = qkv.reshape(int(qkv.shape[0]), self.q_width)
        if self.is_target_verify:
            if int(qkv.shape[1]) < self.q_width:
                raise RuntimeError(
                    "qwen4_exp target-verify RoPE writer returned an undersized tensor"
                )
            common.apply_write_cache_store(
                self.write_cache_store_impl, self.attn_inputs, kv_cache
            )
            output = self._forward_paged(
                qkv[:, : self.q_width], kv_cache, paged_plan, output_gate
            )
            if uses_stored_selection:
                self._selected_indices = None
                self._trusted_prefill_cu_seqlens = None
            return output
        if is_paged_prefill:
            if int(qkv.shape[1]) < self.q_width:
                raise RuntimeError(
                    "qwen4_exp incremental-prefill RoPE writer returned an "
                    "undersized tensor"
                )
            common.apply_write_cache_store(
                self.write_cache_store_impl, self.attn_inputs, kv_cache
            )
            output = self._forward_ragged_paged(
                qkv[:, : self.q_width],
                kv_cache,
                paged_plan,
                trusted_selected=trusted_selected,
            )
            if uses_stored_selection:
                self._selected_indices = None
                self._trusted_prefill_cu_seqlens = None
            return output
        if not self.is_prefill:
            if qkv.dim() != 2 or int(qkv.shape[1]) != self.q_width:
                prefixes = getattr(self.attn_inputs, "prefix_lengths", None)
                prefix_head = prefixes[:4].tolist() if prefixes is not None else None
                raise RuntimeError(
                    "qwen4_exp decode RoPE writer returned invalid query geometry"
                    f" [qkv={tuple(qkv.shape)} in={pre_writer_shape}"
                    f" q_width={self.q_width} kv_width={self.kv_width}"
                    f" dim={qkv.dim()} writer={type(self.rope_kvcache_impl).__name__}"
                    f" verify={self.is_target_verify} draft={self._is_mtp_draft}"
                    f" prefix_head={prefix_head}]"
                )
            common.apply_write_cache_store(
                self.write_cache_store_impl, self.attn_inputs, kv_cache
            )
            output = self._forward_paged(qkv, kv_cache, paged_plan, output_gate)
            if uses_stored_selection:
                self._selected_indices = None
                self._trusted_prefill_cu_seqlens = None
            return output

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        from rtp_llm.models_py.kernels.cuda.qsa.sparse_fmha import sparse_prefill_attn
        from rtp_llm.models_py.kernels.cuda.qsa.tma_prefill import (
            try_causal_qsa_prefill,
            try_ragged_causal_qsa_prefill,
        )

        tokens = int(qkv.shape[0])
        q, k, v = torch.split(qkv, [self.q_width, self.kv_width, self.kv_width], dim=-1)

        lengths = [int(length) for length in self.attn_inputs.input_lengths.tolist()]
        if (
            not lengths
            or any(length <= 0 for length in lengths)
            or sum(lengths) != tokens
        ):
            raise ValueError(
                f"qwen4_exp sparse GQA input_lengths={lengths} do not partition "
                f"the {tokens} packed tokens"
            )
        if selected_indices.dim() == 3:
            batch, seq_len, width = selected_indices.shape
            if batch != len(lengths) or any(length != seq_len for length in lengths):
                raise ValueError(
                    "rank-3 selected_indices require uniform input lengths matching "
                    f"[{batch}, {seq_len}], got {lengths}"
                )
            selected_indices = selected_indices.reshape(tokens, width)
        if selected_indices.dim() != 2 or int(selected_indices.shape[0]) != tokens:
            raise ValueError(
                "selected_indices must be packed [total_tokens, K], got "
                f"{tuple(selected_indices.shape)} for total_tokens={tokens}"
            )

        if use_flashinfer_qsa():
            from .flashinfer_prefill import try_flashinfer_cold_prefill

            output = try_flashinfer_cold_prefill(
                self,
                q,
                k,
                v,
                selected_indices,
                lengths,
                trusted_selected=trusted_selected,
            )
            if output is not None:
                self._selected_indices = None
                self._trusted_prefill_cu_seqlens = None
                return output

        cu = getattr(self, "_trusted_prefill_cu_seqlens", None)
        owner_cu = getattr(self.attn_inputs, "cu_seqlens_device", None)
        if (
            trusted_selected
            and self.attn_configs.indexer_topk == 512
            and isinstance(cu, torch.Tensor)
            and isinstance(owner_cu, torch.Tensor)
            and cu.device == owner_cu.device
            and cu.data_ptr() == owner_cu.data_ptr()
        ):
            output = try_ragged_causal_qsa_prefill(
                q, k, v, selected_indices, lengths, cu
            )
            if output is not None:
                if uses_stored_selection:
                    self._selected_indices = None
                    self._trusted_prefill_cu_seqlens = None
                return output

        outputs = []
        offset = 0
        validation_kwargs = {"validate_selected": False} if trusted_selected else {}
        for seq_len in lengths:
            end = offset + seq_len
            seq_q = q[offset:end].reshape(1, seq_len, self.head_num, self.head_dim)
            seq_k = k[offset:end].reshape(1, seq_len, self.kv_head_num, self.head_dim)
            seq_v = v[offset:end].reshape(1, seq_len, self.kv_head_num, self.head_dim)
            seq_q = seq_q.transpose(1, 2)
            seq_k = seq_k.transpose(1, 2)
            seq_v = seq_v.transpose(1, 2)
            seq_selected = selected_indices[offset:end].unsqueeze(0).contiguous()
            seq_out = None
            # Together with the 2051-column selection, 512 scored blocks
            # identify the four-token compression layout.
            if trusted_selected and self.attn_configs.indexer_topk == 512:
                seq_out = try_causal_qsa_prefill(seq_q, seq_k, seq_v, seq_selected)
            if seq_out is None:
                seq_out = sparse_prefill_attn(
                    seq_q.contiguous(),
                    seq_k.contiguous(),
                    seq_v.contiguous(),
                    seq_selected,
                    **validation_kwargs,
                )
            outputs.append(seq_out.transpose(1, 2).reshape(seq_len, self.q_width))
            offset = end
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        if uses_stored_selection:
            self._selected_indices = None
            self._trusted_prefill_cu_seqlens = None
        return output

    def _forward_paged(
        self,
        q: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        plan: PagedInputs | IncrementalPrefillInputs,
        output_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run paged sparse GQA after the production decode RoPE/KV writer."""
        assert kv_cache is not None
        batch = int(plan.batch)
        query_len = int(plan.query_len)
        tokens = int(q.shape[0])
        if tokens != int(plan.tokens) or int(q.shape[1]) != self.q_width:
            raise ValueError(
                "decode RoPE writer returned query geometry inconsistent with preflight"
            )
        selected_indices = plan.selected_indices
        kv_lens = plan.kv_lens
        block_table = plan.block_table
        page_size = int(plan.page_size)

        if getattr(self, "_host_reader", None) is not None:
            query = q.view(batch, query_len, self.head_num, self.head_dim).transpose(1, 2)
            gate = (
                output_gate.view(batch, query_len, self.head_num, self.head_dim)
                if output_gate is not None else None
            )
            output = self._read_host_paged(query, kv_cache, block_table, kv_lens, selected_indices, gate)
            return output.transpose(1, 2).reshape(tokens, self.q_width)

        if self.batch_invariant:
            from rtp_llm.models_py.determinism.batch_invariant import paged_attention
        else:
            from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
                sparse_paged_gqa_attn as paged_attention,
            )

        q = q.view(batch, query_len, self.head_num, self.head_dim).transpose(1, 2)
        output = paged_attention(
            q.contiguous(),
            kv_cache.kv_cache_base,
            block_table,
            kv_lens,
            selected_indices.contiguous(),
            page_size=page_size,
            kv_head_num=self.kv_head_num,
            **(
                {
                    "output_gate": output_gate.view(
                        batch, query_len, self.head_num, self.head_dim
                    )
                }
                if output_gate is not None
                else {}
            ),
            **self._paged_kv_scale_args(kv_cache),
            **({"graph_capture": True} if self.attn_inputs.is_cuda_graph else {}),
            **(
                {"_validated_plan": plan}
                if plan.validated_cache_blocks is not None
                else {}
            ),
        )
        return output.transpose(1, 2).reshape(tokens, self.q_width)

    def _forward_ragged_paged_host_tiled(
        self,
        q: torch.Tensor,
        kv_cache: LayerKVCache,
        plan: PagedInputs | IncrementalPrefillInputs,
        rows: range,
        output: torch.Tensor,
    ) -> None:
        tile = self._host_reader.queries
        for row in rows:
            request = plan.requests[row]
            for begin in range(request.start, request.end, tile):
                end = min(begin + tile, request.end)
                offset = begin - request.start
                query = (
                    q[begin:end]
                    .view(1, end - begin, self.head_num, self.head_dim)
                    .transpose(1, 2)
                )
                tile_output = self._read_host_paged(
                    query,
                    kv_cache,
                    plan.block_table[row : row + 1],
                    request.kv_lens[:, offset : offset + end - begin],
                    request.selected_indices[:, offset : offset + end - begin],
                    row=row,
                )
                output[begin:end].view(
                    1, end - begin, self.head_num, self.head_dim
                ).copy_(tile_output.transpose(1, 2))

    def _forward_ragged_paged_host_staged(
        self,
        q: torch.Tensor,
        kv_cache: LayerKVCache,
        plan: PagedInputs | IncrementalPrefillInputs,
    ) -> torch.Tensor:
        """Stage missing Host prefix pages once per layer, then run full-request paged attention."""
        from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
            sparse_paged_gqa_attn,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import (
            plan_prefill_host_chunks,
            prefill_staging_max_pages,
        )

        inputs = self.attn_inputs
        requests = plan.requests
        page_size = int(plan.page_size)
        output = torch.empty_like(q)
        columns = int(inputs.qsa_host_pages.shape[1])
        can_batch_stage = (
            not self.batch_invariant
            and int(plan.block_table.shape[0]) == len(requests)
            and int(plan.block_table.shape[1]) == columns
        )
        if not can_batch_stage:
            self._forward_ragged_paged_host_tiled(
                q, kv_cache, plan, range(len(requests)), output
            )
            return output

        prefixes_device = getattr(plan, "prefixes_device", None)
        plan_prefixes_host = getattr(plan, "prefixes_host", None)
        if all(req.prefix is not None for req in requests):
            prefixes_host = [int(req.prefix) for req in requests]
        elif plan_prefixes_host is not None and all(
            x is not None for x in plan_prefixes_host
        ):
            prefixes_host = [int(x) for x in plan_prefixes_host]
        elif prefixes_device is not None:
            prefixes_host = [int(x) for x in prefixes_device.tolist()]
        else:
            prefixes_host = [0 for _ in requests]
        # Only strictly sealed full prefix pages (< floor(prefix / page_size)) can live on Host;
        # a partial active write page at prefix // page_size is always GPU-resident.
        prefix_page_counts = [max(0, p) // page_size for p in prefixes_host]
        max_staging_pages = prefill_staging_max_pages()
        chunks = plan_prefill_host_chunks(prefix_page_counts, max_staging_pages)
        if prefixes_device is not None and prefixes_device.device == q.device:
            prefix_pages_dev = torch.div(
                prefixes_device.to(dtype=torch.int32).clamp_min(0),
                page_size,
                rounding_mode="floor",
            ).contiguous()
        else:
            cache_key = (tuple(prefix_page_counts), q.device)
            cached_pref = getattr(self._host_reader, "_prefill_prefix_pages_cache", None)
            if cached_pref is not None and cached_pref[0] == cache_key:
                prefix_pages_dev = cached_pref[1]
            else:
                prefix_pages_dev = torch.tensor(
                    prefix_page_counts, dtype=torch.int32, device=q.device
                )
                self._host_reader._prefill_prefix_pages_cache = (cache_key, prefix_pages_dev)

        fit_cap = max((p for _, _, p in chunks if p <= max_staging_pages), default=0)
        kv_scale_args = self._paged_kv_scale_args(kv_cache)
        for r_begin, r_end, chunk_pages in chunks:
            if chunk_pages > max_staging_pages:
                self._forward_ragged_paged_host_tiled(
                    q, kv_cache, plan, range(r_begin, r_end), output
                )
                continue
            patched_table, scratch = self._host_reader.stage_prefill_chunk(
                kv_cache,
                device_table=plan.block_table[r_begin:r_end],
                host_pages=inputs.qsa_host_pages[r_begin:r_end],
                expected_generations=inputs.qsa_host_row_generations[r_begin:r_end],
                prefix_pages=prefix_pages_dev[r_begin:r_end],
                row_errors=inputs.qsa_host_row_errors[r_begin:r_end],
                staging_capacity=max(1, fit_cap),
            )
            for local_row, row in enumerate(range(r_begin, r_end)):
                request = requests[row]
                start, end = int(request.start), int(request.end)
                query_len = end - start
                request_q = (
                    q[start:end]
                    .view(1, query_len, self.head_num, self.head_dim)
                    .transpose(1, 2)
                    .contiguous()
                )
                request_output = sparse_paged_gqa_attn(
                    request_q,
                    kv_cache.kv_cache_base,
                    patched_table[local_row : local_row + 1].contiguous(),
                    request.kv_lens,
                    request.selected_indices,
                    page_size=page_size,
                    kv_head_num=self.kv_head_num,
                    validate_selected=False,
                    _scratch=scratch,
                    **kv_scale_args,
                )
                output[start:end].copy_(
                    request_output.transpose(1, 2).reshape(query_len, self.q_width)
                )
        return output

    def _forward_ragged_paged(
        self,
        q: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        plan: PagedInputs | IncrementalPrefillInputs,
        *,
        trusted_selected: bool = False,
    ) -> torch.Tensor:
        """Run paged attention over packed incremental-prefill requests."""
        assert kv_cache is not None
        tokens = int(plan.tokens)
        if q.dim() != 2 or tuple(q.shape) != (tokens, self.q_width):
            raise ValueError(
                "incremental-prefill RoPE writer returned query geometry "
                "inconsistent with preflight"
            )

        if (
            getattr(self, "_host_reader", None) is not None
            and self._eager_prefill_needs_host_reader(int(plan.page_size))
        ):
            return self._forward_ragged_paged_host_staged(q, kv_cache, plan)

        if self.batch_invariant:
            from rtp_llm.models_py.determinism.batch_invariant import (
                ragged_paged_attention,
            )

            return ragged_paged_attention(
                q,
                kv_cache.kv_cache_base,
                plan,
                heads=self.head_num,
                kv_heads=self.kv_head_num,
                head_dim=self.head_dim,
                trusted_selected=trusted_selected,
            )

        from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
            sparse_paged_gqa_attn,
        )

        block_table = plan.block_table
        page_size = int(plan.page_size)
        requests = plan.requests
        lengths = plan.lengths_host
        max_rows = max(lengths)
        batch_rows = self._is_mtp_draft and len(requests) > 1 and max_rows <= 4
        if batch_rows:
            # The draft's short, ragged windows share a single paged launch.
            # Invalid padded rows cannot read KV: their visible length is zero
            # and every selected index is -1. Restore packed order afterwards.
            row_map = []
            valid = []
            packed_positions = []
            for req_idx, request in enumerate(requests):
                start, end = int(request.start), int(request.end)
                length = end - start
                for row in range(max_rows):
                    row_map.append(start + min(row, length - 1))
                    valid.append(row < length)
                    if row < length:
                        packed_positions.append(req_idx * max_rows + row)
            row_map = torch.tensor(row_map, dtype=torch.long, device=q.device)
            valid = torch.tensor(valid, dtype=torch.bool, device=q.device).view(
                len(requests), max_rows
            )
            packed_positions = torch.tensor(
                packed_positions, dtype=torch.long, device=q.device
            )
            query = q.index_select(0, row_map).view(
                len(requests), max_rows, self.head_num, self.head_dim
            )
            query = query.transpose(1, 2).contiguous()
            selected = plan.selected_indices.index_select(0, row_map)
            selected = selected.view(len(requests), max_rows, -1)
            selected = torch.where(valid.unsqueeze(-1), selected, -1)
            row_offsets = torch.arange(
                1, max_rows + 1, dtype=torch.int32, device=q.device
            )
            kv_lens = plan.prefixes_device.unsqueeze(1) + row_offsets
            kv_lens = torch.where(valid, kv_lens, 0)
            output = sparse_paged_gqa_attn(
                query,
                kv_cache.kv_cache_base,
                block_table,
                kv_lens.contiguous(),
                selected.contiguous(),
                page_size=page_size,
                kv_head_num=self.kv_head_num,
                **self._paged_kv_scale_args(kv_cache),
            )
            return (
                output.transpose(1, 2)
                .reshape(len(requests) * max_rows, self.q_width)
                .index_select(0, packed_positions)
            )

        if (
            trusted_selected
            and self.attn_configs.indexer_topk == 512
            and len(requests) > 1
        ):
            from rtp_llm.models_py.kernels.cuda.qsa.tma_prefill import (
                try_ragged_paged_qsa_prefill,
            )

            output = try_ragged_paged_qsa_prefill(
                q,
                kv_cache.kv_cache_base,
                block_table,
                plan.selected_indices,
                lengths,
                plan.prefixes_host,
                plan.cu_seqlens,
                plan.prefixes_device,
                page_size=page_size,
                kv_head_num=self.kv_head_num,
                **self._paged_kv_scale_args(kv_cache),
            )
            if output is not None:
                return output

        outputs = []
        for request_idx, request in enumerate(requests):
            start, end = int(request.start), int(request.end)
            query_len = end - start
            request_q = q[start:end].view(1, query_len, self.head_num, self.head_dim)
            request_q = request_q.transpose(1, 2)
            request_output = None
            if trusted_selected and self.attn_configs.indexer_topk == 512:
                from rtp_llm.models_py.kernels.cuda.qsa.tma_prefill import (
                    try_paged_causal_qsa_prefill,
                )

                request_output = try_paged_causal_qsa_prefill(
                    request_q,
                    kv_cache.kv_cache_base,
                    block_table[request_idx : request_idx + 1],
                    request.selected_indices,
                    prefix=request.prefix,
                    page_size=page_size,
                    kv_head_num=self.kv_head_num,
                    **self._paged_kv_scale_args(kv_cache),
                )
            if request_output is None:
                request_output = sparse_paged_gqa_attn(
                    request_q.contiguous(),
                    kv_cache.kv_cache_base,
                    block_table[request_idx : request_idx + 1].contiguous(),
                    request.kv_lens,
                    request.selected_indices,
                    page_size=page_size,
                    kv_head_num=self.kv_head_num,
                    validate_selected=not trusted_selected,
                    **self._paged_kv_scale_args(kv_cache),
                )
            outputs.append(
                request_output.transpose(1, 2).reshape(query_len, self.q_width)
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def create_sparse_gqa_impl(
    attn_configs: AttentionConfigs,
    weight: ModelWeights,
    attn_inputs: PyAttentionInputs,
    fmha_config: Optional[FMHAConfig] = None,
    quant_config: Optional[object] = None,
    is_cuda_graph: bool = False,
    max_seq_len: int = 0,
    parallelism_config: Optional[ParallelismConfig] = None,
    cuda_graph_selection_mode: Optional[Union[str, CudaGraphSelectionMode]] = None,
    *,
    batch_invariant: bool = False,
) -> AttentionImpl:
    """Factory entry for the sparse GQA family (qwen4 prefill and decode).

    The model-owned backend is registered only when its implementation loads.
    """
    selection_mode = (
        CudaGraphSelectionMode(cuda_graph_selection_mode)
        if cuda_graph_selection_mode is not None
        else (
            CudaGraphSelectionMode.DECODE_GRAPH
            if is_cuda_graph
            else CudaGraphSelectionMode.EAGER
        )
    )
    if batch_invariant and attn_inputs.is_prefill and is_cuda_graph:
        raise ValueError("batch-invariant sparse GQA captures decode only")
    if (
        selection_mode != CudaGraphSelectionMode.EAGER
        and selection_mode != CudaGraphSelectionMode.DECODE_GRAPH
    ):
        raise RuntimeError(
            "qwen4_exp sparse GQA requires decode/target or opted-in draft CUDA Graph "
            f"(selection mode: {selection_mode.value}, "
            f"prefill={attn_inputs.is_prefill}, "
            f"target_verify={attn_inputs.is_target_verify})"
        )
    attn_inputs.is_cuda_graph = is_cuda_graph
    return SparseGqaFmhaImpl(
        attn_configs, attn_inputs, parallelism_config, batch_invariant=batch_invariant
    )


AttnImplFactory.register_fmha_impl("sparse_gqa", create_sparse_gqa_impl)
