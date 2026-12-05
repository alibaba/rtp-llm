"""K3 MLA with expanded prefill and absorbed paged attention."""

import torch

from rtp_llm.models_py.utils.arch import is_sm10x

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.models_py.distributed.collective_torch import get_mla_dcp
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_page_rr_cache_gather import (
    MlaPageRRCacheGather,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_mla_metadata import (
    PageRRMlaMetadata,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import MlaImplBase
from rtp_llm.models_py.modules.factory.attention.mla_prefill_plan import (
    Bf16MlaWorkspaceBudget,
    expanded_kv_bytes_per_token,
    plan_prefix_chunks,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.triton_kernels.common.activation import (
    concat_and_cast_mha_k,
    quantize_fp8,
    quantize_kv_fp8,
    quantize_qkv_fp8,
)
from rtp_llm.models_py.triton_kernels.mla.lse_merge import (
    merge_attention_states_in_place,
)
from rtp_llm.ops import FMHAConfig, KvCacheDataType, RoleType, compute_ops
from rtp_llm.utils.model_weight import W

_BF16_FLASH_MLA_WORKSPACES = {}


def _bf16_flash_mla_workspace(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _BF16_FLASH_MLA_WORKSPACES:
        _BF16_FLASH_MLA_WORKSPACES[index] = torch.empty(
            32 * 1024 * 1024, dtype=torch.uint8, device=device
        )
    return _BF16_FLASH_MLA_WORKSPACES[index]


class KimiK3MlaImpl(MlaImplBase):
    """Expanded prompt prefill; paged Decode, Target Verify and MTP updates."""

    packed_draft_update = False
    cuda_graph_selection_modes = frozenset(
        {
            CudaGraphSelectionMode.EAGER,
            CudaGraphSelectionMode.DECODE_GRAPH,
        }
    )

    @staticmethod
    def _uses_paged_attention(inputs):
        return (
            inputs.is_target_verify or inputs.is_draft_extend or not inputs.is_prefill
        )

    @staticmethod
    def support(attn_configs, inputs):
        return attn_configs.use_mla and not attn_configs.is_sparse

    @classmethod
    def support_parallelism_config(cls, parallelism):
        return (
            parallelism is not None
            and parallelism.tp_size > 1
            and parallelism.prefill_cp_config.kv_cache_sharded
            and not parallelism.prefill_cp_config.is_enabled()
        )

    def __init__(
        self,
        attn_configs,
        inputs,
        weights,
        cos_sin_cache=None,
        fmha_config=None,
        quant_config=None,
        max_seq_len=0,
        is_cuda_graph=False,
        parallelism_config=None,
        prefill_kv_workspace_budget_bytes=FMHAConfig().prefill_kv_workspace_budget_bytes,
        *,
        query_rows: int,
    ):
        self.prefill_kv_workspace_budget_bytes = prefill_kv_workspace_budget_bytes
        self._paged = self._uses_paged_attention(inputs)
        if is_cuda_graph and not self._paged:
            raise ValueError("K3 ordinary prefill requires eager planning")
        parallelism = parallelism_config
        if not (
            parallelism.tp_size > 1 and parallelism.prefill_cp_config.kv_cache_sharded
        ):
            raise ValueError("K3 MLA requires Page-RR: TP > 1 and sharded KV cache")
        if parallelism.prefill_cp_config.is_enabled():
            raise ValueError("MLA Page-RR requires Query CP disabled")
        super().__init__(
            attn_configs,
            inputs,
            weights,
            None,
            fmha_config,
            quant_config=quant_config,
            max_seq_len=max_seq_len,
            is_cuda_graph=is_cuda_graph,
            parallelism_config=parallelism,
        )
        self.num_heads = attn_configs.head_num
        self.kv_lora_rank = attn_configs.kv_lora_rank
        self.qk_rope_head_dim = attn_configs.rope_head_dim
        self.qk_nope_head_dim = attn_configs.nope_head_dim
        self.v_head_dim = attn_configs.v_head_dim
        self.token_per_block = attn_configs.kernel_tokens_per_block
        self.softmax_extra_scale = attn_configs.softmax_extra_scale
        self.kv_cache_type = attn_configs.kv_cache_dtype
        self.fp8_compute = attn_configs.mla_fp8_compute
        self.q_replicated = parallelism.role_type == RoleType.DECODE
        self.page_rr_metadata = PageRRMlaMetadata(
            int(self.attn_configs.tokens_per_block),
            int(self.token_per_block),
            int(parallelism.tp_size),
            int(parallelism.tp_rank),
        )
        if self._paged:
            self._init_paged(inputs, query_rows)
        else:
            self._init_prefill()
        self.write_cache_store_impl = common.create_write_cache_store_impl(inputs)
        self.prepare(inputs)

    def _init_prefill(self):
        if self.num_heads <= 0 or (
            self.qk_rope_head_dim + self.qk_nope_head_dim,
            self.v_head_dim,
        ) != (192, 128):
            raise ValueError(
                "K3 expanded MLA requires positive heads and QK/V dimensions 192/128"
            )
        self.scale = (
            1.0 / (self.qk_rope_head_dim + self.qk_nope_head_dim) ** 0.5
        ) * self.softmax_extra_scale
        parallelism = self.parallelism_config
        self._replicated_query_head_start = (
            parallelism.tp_rank * self.num_heads if self.q_replicated else None
        )
        self._page_rr_adapter = MlaPageRRCacheGather(
            page_tokens=int(self.attn_configs.tokens_per_block),
            kernel_page_tokens=int(self.token_per_block),
            shard_size=int(parallelism.tp_size),
            shard_rank=int(parallelism.tp_rank),
        )
        self.prefill_wrapper = None
        if self.kv_cache_type == KvCacheDataType.FP8:
            from rtp_llm.models_py.modules.kimi_k3.flashinfer_prefill import (
                FlashinferMlaPrefill,
            )

            self.prefill_wrapper = FlashinferMlaPrefill(self.num_heads, self.scale)
        self.kv_cache_write_op = MlaKVCacheWriteOp(
            kv_cache_dtype=self.kv_cache_type,
            fp8_compute=self.fp8_compute,
        )

    def _init_paged(self, inputs, query_rows):
        parallelism = self.parallelism_config
        self.query_heads = (
            self.num_heads * parallelism.tp_size
            if self.q_replicated
            else self.num_heads
        )
        self.batch = inputs.input_lengths.numel()
        self.tokens = query_rows
        if self.batch <= 0 or self.tokens <= 0:
            raise ValueError("K3 MLA requires nonempty physical rows")
        if inputs.is_target_verify and self.tokens % self.batch:
            raise ValueError("K3 target verify requires rectangular physical rows")
        device = next(w[W.mla_vc].device for w in self.weights if W.mla_vc in w)
        projection = next(w[W.mla_kc] for w in self.weights if W.mla_kc in w)
        if projection.shape[0] != self.query_heads:
            raise ValueError("K3 MLA KC heads do not match the configured query layout")
        if (self.kv_lora_rank, self.qk_nope_head_dim, self.qk_rope_head_dim) != (
            512,
            128,
            64,
        ) or self.token_per_block not in (64, 128):
            raise ValueError(
                "Native MLA requires latent512/NoPE128/PE64 and page64 or page128"
            )
        if self.fp8_compute and self.token_per_block != 128:
            raise ValueError("K3 FP8 MLA requires 128-token kernel pages")
        operand_dtype = torch.float8_e4m3fn if self.fp8_compute else torch.bfloat16
        self.scale = (
            self.qk_nope_head_dim + self.qk_rope_head_dim
        ) ** -0.5 * self.softmax_extra_scale
        # Prefill and paged attention share the unit-scale FP8 cache contract.
        self._q_scale = 1.0
        self._kv_scale_value = 1.0
        self._kv_scale = torch.full(
            (), self._kv_scale_value, dtype=torch.float32, device=device
        )
        self._query_buffer = None
        self._absorbed_query_buffer = None
        if self.fp8_compute:
            shape = (
                self.tokens,
                self.query_heads,
                self.kv_lora_rank + self.qk_rope_head_dim,
            )
            self._absorbed_query_buffer = torch.empty(
                shape, dtype=torch.bfloat16, device=device
            )
            self._query_buffer = torch.empty(
                shape, dtype=torch.float8_e4m3fn, device=device
            )
        self.page_rr_communicator = get_mla_dcp(
            self.attn_configs, device, operand_dtype
        )
        from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

        setup_cutlass_import_path()
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_fia2a_backend import (
            PageRRFIA2AMLABackend,
        )

        self.fia2a_backend = PageRRFIA2AMLABackend(
            self.attn_configs,
            self.page_rr_communicator,
            operand_dtype,
            token_major=self.q_replicated,
        )

    def support_cuda_graph(self):
        return self._paged

    @property
    def skip_host_block_table_mirror_d2h(self) -> bool:
        return bool(self._paged)

    def prepare(self, inputs, forbid_realloc=False):
        if self._uses_paged_attention(inputs) != self._paged:
            raise ValueError(
                "K3 MLA instance cannot switch between prefill and paged attention"
            )
        if self._paged:
            self._prepare_paged(inputs, forbid_realloc)
        else:
            if forbid_realloc:
                raise ValueError("MLA Page-RR Prefill uses eager metadata only")
            self._prepare_prefill(inputs)

    def prepare_cuda_graph(self, inputs):
        """The captured forward prepares the replay metadata."""

    def prepare_in_graph(self, inputs):
        if not self.support_cuda_graph():
            raise ValueError("MLA Page-RR Prefill uses eager metadata only")
        self.prepare(inputs, forbid_realloc=True)

    def forward(self, q, compressed_kv, k_pe, kv_cache, layer_id, topk_indices=None):
        if topk_indices is not None:
            raise ValueError("K3 Page-RR MLA requires dense attention")
        if self._paged:
            if kv_cache is None:
                raise ValueError("K3 MLA requires a dense paged KV cache")
            query = self._absorb_query_and_write_cache(
                q,
                compressed_kv,
                k_pe,
                kv_cache.kv_cache_base,
                self.page_rr_metadata.slot_mapping,
                self.weights[layer_id][W.mla_kc],
            )
        else:
            query = q
            if self._replicated_query_head_start is not None:
                query = q.narrow(
                    1, self._replicated_query_head_start, self.num_heads
                ).contiguous()
            self.kv_cache_write_op.forward(
                compressed_kv, k_pe, kv_cache, self.fmha_params
            )
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        if self._paged:
            return self._forward_paged(query, kv_cache, layer_id)
        return self._forward_prefill(query, compressed_kv, k_pe, kv_cache, layer_id)

    def _prepare_prefill(self, attn_inputs):
        self.page_rr_metadata.prepare_prefill(attn_inputs)
        self.attn_inputs = attn_inputs
        self.fmha_params = self.page_rr_metadata
        self._plan_prefill(self.fmha_params)

    def _prepare_paged(self, inputs, forbid_realloc=False):
        if inputs.input_lengths.numel() != self.batch:
            raise ValueError("K3 MLA replay requires the captured physical shape")
        self.attn_inputs = inputs
        self.page_rr_metadata.prepare_decode(
            inputs,
            forbid_realloc,
            query_rows=self.tokens,
            compact_queries=(
                not self.packed_draft_update
                and self.q_replicated
                and self.fp8_compute
                and (inputs.is_target_verify or inputs.is_draft_extend)
                and self.tokens > self.batch
            ),
            packed_draft_update=self.packed_draft_update,
        )
        self.fia2a_backend.prepare(
            self.page_rr_metadata,
            self.scale
            * (self._q_scale * self._kv_scale_value if self.fp8_compute else 1.0),
            self._kv_scale_value if self.fp8_compute else 1.0,
        )

    def _plan_prefill(self, mla_params):
        self.qo_indptr = mla_params.qo_indptr_d
        self._bf16_kv_indptr = mla_params.prefill_ragged_kv_len_indptr_d
        self._prefix_q_offsets = mla_params.q_offsets_host
        self._prefix_lens = tuple(mla_params.prefix_lens_host)
        self.block_table = mla_params.attn_inputs.kv_cache_kernel_block_id_device
        fp8 = self.kv_cache_type == KvCacheDataType.FP8
        self._uses_bf16_workspace_budget = (
            not fp8 and is_sm10x()
        )
        self._prefill_plan_packed = (
            self._uses_bf16_workspace_budget and self.quant_config is None
        )
        self._prefix_plan = self._make_prefix_plan(
            mla_params, self._prefill_plan_packed
        )
        self._unpacked_prefix_plan = None

    def _make_prefix_plan(self, mla_params, packed):
        fp8 = self.kv_cache_type == KvCacheDataType.FP8
        budget = self.prefill_kv_workspace_budget_bytes
        workspace_budget = None
        if self._uses_bf16_workspace_budget:
            workspace_budget = Bf16MlaWorkspaceBudget(
                budget,
                self._page_rr_adapter.shard_size,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                query_rows=mla_params.q_tokens,
                packed_projection=packed,
            )
        return plan_prefix_chunks(
            mla_params.q_lens_host,
            self._prefix_lens,
            page_tokens=self._page_rr_adapter.page_tokens,
            bytes_per_token=expanded_kv_bytes_per_token(
                self.num_heads,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.v_head_dim,
                fp8=fp8,
                packed=packed or workspace_budget is None,
                fp8_projection_input_dim=(
                    self.kv_lora_rank if self.quant_config is not None else 0
                ),
            ),
            budget_gib=budget / 1024**3,
            pack_requests=not fp8,
            workspace_budget=workspace_budget,
        )

    def _reuse_kv_cache_indexed_batched(self, compressed_kv, k_pe, kv_cache):
        if any(self._prefix_lens):
            if kv_cache is None:
                raise ValueError("MLA Page-RR prefix reuse requires a paged KV cache")
            cache = kv_cache.kv_cache_base.view(
                -1,
                self._page_rr_adapter.kernel_page_tokens,
                self.kv_lora_rank + self.qk_rope_head_dim,
            )
            restored = self._page_rr_adapter.read_prefix(
                cache,
                self.block_table,
                self._prefix_lens,
                allow_reserved_block_zero=self.attn_inputs.is_warmup,
            )
            if self.kv_cache_type == KvCacheDataType.FP8:
                restored = restored.to(torch.bfloat16)
            q_offsets = self._prefix_q_offsets
            latent_parts, suffix_parts = [], []
            prefix_offset = 0
            for i, prefix in enumerate(self._prefix_lens):
                history = restored.narrow(0, prefix_offset, prefix)
                q_start, q_end = q_offsets[i : i + 2]
                latent_parts.append(history[:, : self.kv_lora_rank])
                latent_parts.append(compressed_kv.narrow(0, q_start, q_end - q_start))
                suffix_parts.append(history[:, self.kv_lora_rank :])
                suffix_parts.append(k_pe.narrow(0, q_start, q_end - q_start))
                prefix_offset += prefix
            return torch.cat(latent_parts, dim=0), torch.cat(suffix_parts, dim=0)
        return compressed_kv, k_pe

    def _make_kv_b_proj(self, layer_id):
        weight = self.weights[layer_id][W.mla_kv_b_w]
        if weight.is_cuda and weight.dtype == torch.bfloat16:
            return CudaF16Linear(weight)
        from rtp_llm.models_py.modules.factory.linear.factory import LinearFactory

        return LinearFactory.create_linear_from_weights(
            self.weights[layer_id],
            W.mla_kv_b_w,
            W.mla_kv_b_s,
            None,
            self.quant_config,
        )

    def _project_kv(self, projection, compressed_kv, k_pe, *, packed_buffer=None):
        """Project K/V into the optional packed layout around the RoPE gap."""
        left, middle, right = (
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        )
        head_splits = (left, middle, right)
        if projection.supports_skip_head_mid(compressed_kv, head_splits):
            if packed_buffer is not None:
                packed_buffer = packed_buffer.narrow(0, 0, compressed_kv.shape[0])
            packed = projection.forward_skip_head_mid(
                compressed_kv, head_splits, output=packed_buffer
            ).view(-1, self.num_heads, left + middle + right)
            packed[..., left : left + middle].copy_(k_pe.view(-1, 1, middle))
            return packed[..., : left + middle], packed[..., -right:]

        projected = projection(compressed_kv).view(-1, self.num_heads, left + right)
        key = concat_and_cast_mha_k(
            projected[..., :left],
            k_pe.view(-1, 1, middle),
            self.num_heads,
            left,
            middle,
        )
        return key, projected[..., left:]

    def _forward_fp8_chunked(self, q, compressed_kv, k_pe, kv_cache, layer_id):
        if kv_cache is None:
            raise ValueError("chunked FP8 MLA Prefill requires a paged target KV cache")
        cache = kv_cache.kv_cache_base.view(
            -1, self.token_per_block, self.kv_lora_rank + self.qk_rope_head_dim
        )
        projection = self._make_kv_b_proj(layer_id)

        # Current Q attends causally to current K/V. Historical K/V is merged
        # from separate noncausal calls, so none of it is expanded here.
        current_k, current_v = self._project_kv(projection, compressed_kv, k_pe)
        q_fp8, current_k_fp8, current_v_fp8 = quantize_qkv_fp8(q, current_k, current_v)
        # The FP8 operands own separate storage. Release the expanded BF16
        # K/V before the attention backend reserves its workspace.
        del current_k, current_v
        output, output_lse = self.prefill_wrapper.run_partial(
            q_fp8,
            current_k_fp8,
            current_v_fp8,
            qo_indptr=self.qo_indptr,
            kv_indptr=self.qo_indptr,
            max_q=self.fmha_params.max_q,
            max_k=self.fmha_params.max_q,
            causal=True,
        )
        del current_k_fp8, current_v_fp8

        plan = self._prefix_plan
        output_dtype = output.dtype
        if plan.requires_fp32_accumulator:
            output = output.float()
        for segment in plan.slices:
            owner = segment.owner
            q_start = self._prefix_q_offsets[owner]
            q_len = self._prefix_q_offsets[owner + 1] - q_start
            if q_len == 0:
                continue
            descriptor = self._page_rr_adapter.build_prefix_chunk_descriptor(
                (owner,),
                (segment.start,),
                (segment.length,),
                feature_width=self.kv_lora_rank + self.qk_rope_head_dim,
            )
            latent, suffix = self._page_rr_adapter.read_prefix_chunk(
                cache,
                self.block_table,
                descriptor,
                allow_reserved_block_zero=self.attn_inputs.is_warmup,
                split_out=(
                    torch.empty(
                        (segment.length, self.kv_lora_rank),
                        dtype=torch.bfloat16,
                        device=q.device,
                    ),
                    torch.empty(
                        (segment.length, self.qk_rope_head_dim),
                        dtype=torch.bfloat16,
                        device=q.device,
                    ),
                ),
            )
            key, value = self._project_kv(projection, latent, suffix)
            del latent, suffix
            key_fp8, value_fp8 = quantize_kv_fp8(key, value)
            del key, value
            q_indptr = torch.tensor((0, q_len), dtype=torch.int32, device=q.device)
            kv_indptr = torch.tensor(
                (0, segment.length), dtype=torch.int32, device=q.device
            )
            partial, partial_lse = self.prefill_wrapper.run_partial(
                q_fp8.narrow(0, q_start, q_len),
                key_fp8,
                value_fp8,
                qo_indptr=q_indptr,
                kv_indptr=kv_indptr,
                max_q=q_len,
                max_k=segment.length,
                causal=False,
            )
            merge_attention_states_in_place(
                output.narrow(0, q_start, q_len),
                output_lse.narrow(0, q_start, q_len),
                partial,
                partial_lse,
            )
            del key_fp8, value_fp8
            del q_indptr, kv_indptr, partial, partial_lse
        return output.to(output_dtype).view(-1, self.num_heads, self.v_head_dim)

    def _run_bf16_partial(self, q, k, v, qo_indptr, kv_indptr, *, max_q, max_k, causal):
        import flash_mla  # noqa: F401 -- registers the stable Torch operators

        try:
            dense_prefill_fwd = torch.ops.flash_mla.dense_prefill_fwd
        except AttributeError:
            dense_prefill_fwd = None
        if dense_prefill_fwd is None:
            # Older wheels expose the same contract through a pybind module.
            from flash_mla.cuda import dense_prefill_fwd

        output = torch.empty(
            (q.shape[0], self.num_heads, self.v_head_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
        lse = torch.empty(
            (self.num_heads, q.shape[0]),
            dtype=torch.float32,
            device=q.device,
        ).transpose(0, 1)
        dense_prefill_fwd(
            _bf16_flash_mla_workspace(q.device),
            q,
            k,
            v,
            qo_indptr,
            kv_indptr,
            output,
            lse,
            int(causal),
            self.scale,
            max_q,
            max_k,
            True,
        )
        return output, lse

    def _forward_bf16_chunked(
        self, q, compressed_kv, k_pe, kv_cache, projection, plan, use_packed
    ):
        if kv_cache is None:
            raise ValueError("chunked BF16 MLA requires a paged KV cache")
        if not use_packed and not self._uses_bf16_workspace_budget:
            raise RuntimeError("chunked BF16 MLA requires packed KV-up projection")
        cache = kv_cache.kv_cache_base.view(
            -1,
            self.token_per_block,
            self.kv_lora_rank + self.qk_rope_head_dim,
        )

        # The native BF16 route reuses one buffer across current and prefix KV.
        packed_buffer = None
        if use_packed:
            width = self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim
            packed_buffer = torch.empty(
                (max(q.shape[0], plan.max_expanded_kv_tokens), self.num_heads * width),
                dtype=torch.bfloat16,
                device=q.device,
            )
        current_k, current_v = self._project_kv(
            projection, compressed_kv, k_pe, packed_buffer=packed_buffer
        )
        max_q = self.fmha_params.max_q
        output, output_lse = self._run_bf16_partial(
            q,
            current_k,
            current_v,
            self.qo_indptr,
            self.qo_indptr,
            max_q=max_q,
            max_k=max_q,
            causal=True,
        )
        output_lse = output_lse.contiguous()
        del current_k, current_v
        canonical = output.float() if plan.requires_fp32_accumulator else output

        capacity = plan.max_expanded_kv_tokens
        latent_buffer = torch.empty(
            (capacity, self.kv_lora_rank),
            dtype=torch.bfloat16,
            device=q.device,
        )
        rope_buffer = torch.empty(
            (capacity, self.qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
        for segment in plan.slices:
            owner = segment.owner
            q_start = self._prefix_q_offsets[owner]
            q_len = self._prefix_q_offsets[owner + 1] - q_start
            if not q_len:
                continue
            length = segment.length
            latent = latent_buffer.narrow(0, 0, length)
            rope = rope_buffer.narrow(0, 0, length)
            descriptor = self._page_rr_adapter.build_prefix_chunk_descriptor(
                (owner,),
                (segment.start,),
                (length,),
                feature_width=self.kv_lora_rank + self.qk_rope_head_dim,
            )
            self._page_rr_adapter.read_prefix_chunk(
                cache,
                self.block_table,
                descriptor,
                allow_reserved_block_zero=self.attn_inputs.is_warmup,
                split_out=(latent, rope),
            )
            key, value = self._project_kv(
                projection, latent, rope, packed_buffer=packed_buffer
            )
            q_part = q.narrow(0, q_start, q_len)
            q_indptr = torch.tensor((0, q_len), dtype=torch.int32, device=q.device)
            kv_indptr = torch.tensor((0, length), dtype=torch.int32, device=q.device)
            partial, partial_lse = self._run_bf16_partial(
                q_part,
                key,
                value,
                q_indptr,
                kv_indptr,
                max_q=q_len,
                max_k=length,
                causal=False,
            )
            merge_attention_states_in_place(
                canonical.narrow(0, q_start, q_len),
                output_lse.narrow(0, q_start, q_len),
                partial,
                partial_lse,
            )
            del key, value
        return canonical.to(torch.bfloat16)

    def _forward_bf16_full(self, q, compressed_kv, k_pe, kv_cache, projection):
        compressed_kv, k_pe = self._reuse_kv_cache_indexed_batched(
            compressed_kv, k_pe, kv_cache
        )
        key, value = self._project_kv(projection, compressed_kv, k_pe)
        del compressed_kv, k_pe
        output, _ = self._run_bf16_partial(
            q,
            key,
            value,
            self.qo_indptr,
            self._bf16_kv_indptr,
            max_q=self.fmha_params.max_q,
            max_k=self.fmha_params.max_k,
            causal=True,
        )
        return output

    def _forward_prefill(self, q, compressed_kv, k_pe, kv_cache, layer_id):
        if self.kv_cache_type != KvCacheDataType.FP8:
            projection = self._make_kv_b_proj(layer_id)
            splits = (self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim)
            use_packed = projection.supports_skip_head_mid(compressed_kv, splits)
            plan = self._prefix_plan
            if self._prefill_plan_packed and not use_packed:
                if self._unpacked_prefix_plan is None:
                    self._unpacked_prefix_plan = self._make_prefix_plan(
                        self.fmha_params, packed=False
                    )
                plan = self._unpacked_prefix_plan
            if plan.chunked:
                return self._forward_bf16_chunked(
                    q, compressed_kv, k_pe, kv_cache, projection, plan, use_packed
                )
            return self._forward_bf16_full(q, compressed_kv, k_pe, kv_cache, projection)
        if self._prefix_plan.chunked:
            return self._forward_fp8_chunked(q, compressed_kv, k_pe, kv_cache, layer_id)
        compressed_kv, k_pe = self._reuse_kv_cache_indexed_batched(
            compressed_kv, k_pe, kv_cache
        )
        k, v = self._project_kv(self._make_kv_b_proj(layer_id), compressed_kv, k_pe)
        q_fp8, k_fp8, v_fp8 = quantize_qkv_fp8(q, k, v)
        del k, v
        return self.prefill_wrapper.run(q_fp8, k_fp8, v_fp8, self.fmha_params).view(
            -1, self.num_heads, self.v_head_dim
        )

    def _absorb_query_and_write_cache(self, q, kv, k_pe, cache, slot_mapping, k_weight):
        """Project Q into latent space and insert this step's compressed K/V."""
        if any(t.dtype != torch.bfloat16 for t in (q, kv, k_pe, k_weight)):
            raise ValueError("MLA projection and absorption inputs require BF16")
        cache_dtype = torch.float8_e4m3fn if self.fp8_compute else torch.bfloat16
        if cache.dtype != cache_dtype:
            raise ValueError(f"MLA cache requires {cache_dtype} storage")
        if q.shape[1:] != (
            self.query_heads,
            self.qk_nope_head_dim + self.qk_rope_head_dim,
        ):
            raise ValueError("Unexpected K3 MLA query layout")
        if slot_mapping.numel() != q.shape[0] or slot_mapping.dtype != torch.int64:
            raise ValueError("K3 MLA requires one int64 cache slot per physical query")
        if self.fp8_compute:
            if (
                self._query_buffer is None
                or self._absorbed_query_buffer is None
                or q.shape[0] > self._query_buffer.shape[0]
            ):
                raise ValueError("FP8 MLA query exceeds reserved graph buffer")
            absorbed_q = self._absorbed_query_buffer[: q.shape[0]]
            # Write both parts into the graph-stable BF16 query before
            # quantization. This avoids a cat
            # allocation and its full-query copy on every Verify replay.
            absorbed_q[..., self.kv_lora_rank :].copy_(q[..., self.qk_nope_head_dim :])
            torch.bmm(
                q[..., : self.qk_nope_head_dim].transpose(0, 1),
                k_weight,
                out=absorbed_q[..., : self.kv_lora_rank].transpose(0, 1),
            )
            compute_ops.concat_and_cache_mla(
                kv,
                k_pe,
                cache.view(
                    -1, self.token_per_block, self.kv_lora_rank + self.qk_rope_head_dim
                ),
                slot_mapping,
                "fp8",
                self._kv_scale,
            )
            return quantize_fp8(
                absorbed_q,
                self._q_scale,
                self._query_buffer[: q.shape[0]],
            )
        latent_q = torch.bmm(q[..., : self.qk_nope_head_dim].transpose(0, 1), k_weight)
        absorbed_q = torch.empty(
            (q.shape[0], self.query_heads, self.kv_lora_rank + self.qk_rope_head_dim),
            dtype=q.dtype,
            device=q.device,
        )
        compute_ops.mla_decode_q_concat_cache_insert(
            latent_q.transpose(0, 1),
            q[..., self.qk_nope_head_dim :],
            kv,
            k_pe,
            absorbed_q,
            cache.view(
                -1, self.token_per_block, self.kv_lora_rank + self.qk_rope_head_dim
            ),
            slot_mapping,
        )
        return absorbed_q

    def _forward_paged(self, query, kv_cache, layer_id):
        weights = self.weights[layer_id]
        if self.q_replicated:
            # Every replicated paged phase produces token-major Q, including
            # Q1 and ragged updates that retain per-query local-length metadata.
            gathered = query.contiguous()
        else:
            local_query = query.transpose(0, 1).contiguous()
            gathered = self.page_rr_communicator.query_gather(local_query)
        dimension = self.kv_lora_rank + self.qk_rope_head_dim
        merged = self.fia2a_backend.forward(
            gathered,
            kv_cache.kv_cache_base.view(-1, self.token_per_block, dimension),
        )
        output = torch.empty(
            (self.tokens, self.num_heads, weights[W.mla_vc].shape[-1]),
            dtype=torch.bfloat16,
            device=query.device,
        )
        torch.bmm(merged, weights[W.mla_vc], out=output.transpose(0, 1))
        return output


class KimiK3PackedDraftMlaImpl(KimiK3MlaImpl):
    packed_draft_update = True
