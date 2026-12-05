"""
rtp llm custom ops
"""
from __future__ import annotations

import typing

import librtp_compute_ops
import libth_transformer_config
import torch
import typing
__all__: list[str] = ['FlashInferMlaAttnParams', 'GroupTopKOp', 'SelectTopkOp', 'SparseMlaParams', 'allocate_shared_buffer', 'attn_res', 'concat_and_cache_mla', 'cp_gather_and_upconvert_fp8_kv_cache', 'cp_gather_and_upconvert_fp8_kv_cache_padded', 'cp_gather_indexer_k_quant_cache', 'cublas_gemm_bf16_bf16_fp32', 'cuda_graph_copy_large2small', 'cuda_graph_copy_small2large', 'cuda_stream_capture_id', 'custom_all_gather_decode_nvfp4', 'custom_all_gather_direct', 'custom_all_gather_fp8_direct', 'custom_all_gather_fp8_staging', 'custom_all_gather_staging', 'custom_all_gather_transpose', 'debug_kernel', 'dispose_communicator', 'dsa_select_page_rr_candidates', 'dsa_select_topk_candidates', 'dsv4_top_k_per_row_prefill', 'embedding', 'embedding_bert', 'fast_topk_transform_fused', 'fast_topk_transform_ragged_fused', 'fast_topk_v2', 'fast_topk_v2_variable', 'fill_mla_params', 'fused_add_layernorm', 'fused_add_layernorm_quant_fp8', 'fused_bias_add', 'fused_bias_gelu', 'fused_bias_gelu_quant_fp8', 'fused_qk_rmsnorm', 'fused_router_topk_and_pack', 'indexer_k_quant_and_cache', 'init_communicator', 'is_cuda_fabric_allocation', 'layernorm', 'mega_topk', 'mega_topk_resident_clusters', 'mega_topk_workspace_bytes', 'mla_decode_q_concat_cache_insert', 'mla_k_merge', 'moe_post_reorder', 'moe_pre_reorder', 'moe_topk_softmax', 'nvfp4_quantize', 'nvfp4_quantize_strided_from_amax', 'open_ipc_handle', 'per_tensor_quant_fp8', 'per_token_group_quant_fp8', 'per_token_group_quant_fp8_v2', 'per_token_group_quant_int8', 'per_token_quant_fp8', 'prepare_sparse_mla_params', 'push_reduce_scatter', 'record_expert_load', 'register_buffer_to_communicator', 'reuse_kv_cache_indexed_batched', 'rmsnorm_sigmoid_gate_group128_fp8', 'sigmoid_mul_group128_fp8', 'scaled_fp4_experts_quant', 'silu_and_mul_scaled_fp4_experts_quant', 'trt_fp8_quantize_128', 'trt_fp8_quantize_128_inplace', 'userbuffers_recv', 'userbuffers_ring_all_gather', 'userbuffers_send']


class FlashInferMlaAttnParams(librtp_compute_ops.ParamsBase):
    def __init__(self) -> None:
        ...
    def fill_params(self, prefix_lengths: torch.Tensor, sequence_lengths: torch.Tensor, input_lengths: torch.Tensor, kv_cache_block_id_host: torch.Tensor, seq_size_per_block: int, forbid_realloc: bool = False) -> None:
        """
        Fill parameters for attention execution (forbid_realloc=true only when called from prepare_cuda_graph/replay)
        """
    def fill_decode_cuda_graph_params(self, sequence_lengths_plus_1_d: torch.Tensor, kv_cache_block_id_device: torch.Tensor, seq_size_per_block: int) -> None:
        """
        Update FlashInfer decode metadata on device during CUDA graph replay
        """
    def fill_params_mha_device(self, prefix_lengths: torch.Tensor, sequence_lengths: torch.Tensor, input_lengths: torch.Tensor, kv_cache_block_id_device: torch.Tensor, seq_size_per_block: int, forbid_realloc: bool = False) -> None:
        """
        Fill MHA attention metadata directly from device-resident inputs.
        """
    @property
    def batch_indice_d(self) -> torch.Tensor:
        """
        Batch indices on DEVICE
        """
    @property
    def batch_indice_h(self) -> torch.Tensor:
        """
        Batch indices on HOST
        """
    @property
    def batch_reuse_info_vec_d(self) -> torch.Tensor:
        """
        Batch reuse info vector on DEVICE
        """
    @property
    def batch_reuse_info_vec_h(self) -> torch.Tensor:
        """
        Batch reuse info vector on HOST
        """
    @property
    def decode_page_indptr_d(self) -> torch.Tensor:
        """
        Decode page indptr on DEVICE
        """
    @property
    def decode_page_indptr_h(self) -> torch.Tensor:
        """
        Decode page indptr on HOST
        """
    @property
    def kvlen_d(self) -> torch.Tensor:
        """
        KV length on DEVICE
        """
    @property
    def kvlen_h(self) -> torch.Tensor:
        """
        KV length on HOST
        """
    @property
    def page_indice_d(self) -> torch.Tensor:
        """
        Page indices on DEVICE
        """
    @property
    def page_indice_h(self) -> torch.Tensor:
        """
        Page indices on HOST
        """
    @property
    def paged_kv_last_page_len_d(self) -> torch.Tensor:
        """
        Paged KV last page length on DEVICE
        """
    @property
    def paged_kv_last_page_len_h(self) -> torch.Tensor:
        """
        Paged KV last page length on HOST
        """
    @property
    def positions_d(self) -> torch.Tensor:
        """
        Positions on DEVICE
        """
    @property
    def positions_h(self) -> torch.Tensor:
        """
        Positions on HOST
        """
    @property
    def prefill_ragged_kv_len_indptr_d(self) -> torch.Tensor:
        """
        Prefill page indptr on DEVICE
        """
    @property
    def prefill_ragged_kv_len_indptr_h(self) -> torch.Tensor:
        """
        Prefill page indptr on HOST
        """
    @property
    def qo_indptr_d(self) -> torch.Tensor:
        """
        Query/output indptr on DEVICE
        """
    @property
    def qo_indptr_h(self) -> torch.Tensor:
        """
        Query/output indptr on HOST
        """
    @property
    def reuse_cache_page_indice_d(self) -> torch.Tensor:
        """
        Reuse cache page indices on DEVICE
        """
    @property
    def reuse_cache_page_indice_h(self) -> torch.Tensor:
        """
        Reuse cache page indices on HOST
        """
    @property
    def slot_mapping(self) -> torch.Tensor:
        """
        Slot mapping for KV cache
        """


class GroupTopKOp:
    def __init__(self) -> None:
        ...
    def forward(self, topk_values: torch.Tensor, topk_indices: torch.Tensor, scores: torch.Tensor, scores_with_bias: torch.Tensor, n_group: int, topk_group: int, topk: int, renormalize: bool, routed_scaling_factor: float) -> None:
        ...
    def forward_fused_sigmoid(self, topk_values: torch.Tensor, topk_indices: torch.Tensor, router_logits: torch.Tensor, correction_bias: torch.Tensor, topk: int, renormalize: bool, routed_scaling_factor: float) -> None:
        ...
class SelectTopkOp:
    def __init__(self, model_config: libth_transformer_config.ModelConfig) -> None:
        ...
    def forward(self, router_logits: torch.Tensor, expert_ids: torch.Tensor, expert_scales: torch.Tensor) -> None:
        ...
class SparseMlaParams(FlashInferMlaAttnParams):
    schedule_next_n: int
    schedule_metadata: torch.Tensor
    def __init__(self) -> None:
        ...
    def fill_params(self, attention_inputs: librtp_compute_ops.PyAttentionInputs, seq_size_per_block: int, forbid_realloc: bool = False) -> None:
        ...
    @property
    def expanded_seq_lens(self) -> torch.Tensor:
        ...
    @property
    def ke(self) -> torch.Tensor:
        ...
    @property
    def ks(self) -> torch.Tensor:
        ...
    @property
    def topk_indices_offset(self) -> torch.Tensor:
        ...

    def fill_cp_plan_params(
        self,
        padding_mask: torch.Tensor,
        kv_restore_indices: torch.Tensor,
        q0_idx: list[int],
        q1_idx: list[int],
        cp_rank: int,
        local_tokens: int,
        actual_input_lengths: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> None:
        ...

    @property
    def cp_kv_restore_unpad_indices(self) -> torch.Tensor:
        ...

    @property
    def cp_total_global_ids(self) -> torch.Tensor:
        ...

    @property
    def cp_total_local_ids(self) -> torch.Tensor:
        ...

    @property
    def cp_cu_kv_seqlens_global(self) -> torch.Tensor:
        ...

    @property
    def cp_total_kv_len(self) -> int:
        ...


def allocate_shared_buffer(size: int) -> tuple[int, torch.Tensor]:
    """
    Allocate shared CUDA buffer with IPC handle for inter-process communication
    """
def concat_and_cache_mla(kv_c: torch.Tensor, k_pe: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor, kv_cache_dtype: str, scale: torch.Tensor, use_ue8m0: bool = False) -> None:
    """
    Concat and cache MLA (Multi-Head Latent Attention) kernel
    """
def cp_gather_and_upconvert_fp8_kv_cache(src_cache: torch.Tensor, dst_compressed_kv: torch.Tensor, dst_k_pe: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor, workspace_starts: torch.Tensor, batch_size: int) -> None:
    """
    Gather and upconvert FP8 KV cache to BF16 workspace (MLA DeepSeek V3 layout)
    """
def cp_gather_and_upconvert_fp8_kv_cache_padded(src_cache: torch.Tensor, dst_fused: torch.Tensor, block_table: torch.Tensor, actual_lens: torch.Tensor, padded_lens: torch.Tensor, padded_starts: torch.Tensor) -> None: ...
def cp_gather_indexer_k_quant_cache(kv_cache: torch.Tensor, dst_k: torch.Tensor, dst_scale: torch.Tensor, block_table: torch.Tensor, cu_seq_lens: torch.Tensor) -> None:
    """
    Gather indexer K quantized cache kernel
    """
def fused_multimodal_copy_(dst: torch.Tensor, srcs: list[torch.Tensor], row_offsets: list[int]) -> None: ...
def try_fused_multimodal_copy_(dst: torch.Tensor, srcs: list[torch.Tensor], row_offsets: list[int]) -> bool: ...

def cuda_graph_copy_large2small(input_tensor: torch.Tensor, output_tensor: torch.Tensor, batch_size: torch.Tensor, max_batch_size: int, max_seq_len: int, input_lengths: torch.Tensor, hidden_size: int, cu_seq_len: torch.Tensor) -> None:
    """
    CUDA Graph copy kernel: Large to Small tensor copy
    """
def cuda_graph_copy_small2large(input_tensor: torch.Tensor, output_tensor: torch.Tensor, batch_size: torch.Tensor, max_batch_size: int, max_seq_len: int, input_lengths: torch.Tensor, hidden_size: int, cu_seq_len: torch.Tensor) -> None:
    """
    CUDA Graph copy kernel: Small to Large tensor copy
    """
def cutlass_moe_mm(out_tensors: torch.Tensor, a_tensors: torch.Tensor, b_tensors: torch.Tensor, a_scales: torch.Tensor, b_scales: torch.Tensor, expert_offsets: torch.Tensor, problem_sizes: torch.Tensor, a_strides: torch.Tensor, b_strides: torch.Tensor, c_strides: torch.Tensor, per_act_token: bool, per_out_ch: bool, profile: bool = False, m_tile: int = 0, n_tile: int = 0, k_tile: int = 0, cluster_m: int = 0, cluster_n: int = 0, cluster_k: int = 0, swap_ab: bool = False) -> None:
    ...
def debug_kernel(data: torch.Tensor, start_row: int, start_col: int, m: int, n: int, row_len: int, info_id: int) -> None:
    """
    Debug kernel to print 2D data blocks from GPU tensor
    """
def dispose_communicator(comm_ptr: int) -> None:
    """
    Dispose UbCommunicator with python address and release resources
    """
def dsv4_top_k_per_row_prefill(logits: torch.Tensor, row_starts: torch.Tensor, row_ends: torch.Tensor, indices_out: torch.Tensor, num_rows: int, stride0: int, stride1: int, top_k: int, force_radix_sort: bool = False) -> None:
    """
    Per-row TopK for DSv4 indexer prefill
    """
def embedding(output: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, position_ids: torch.Tensor | None = None, token_type_ids: torch.Tensor | None = None, text_tokens_mask: torch.Tensor | None = None) -> None:
    """
    Embedding lookup kernel. position_ids and token_type_ids are retained for compatibility and ignored.
    """
def embedding_bert(output: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, combo_position_ids: torch.Tensor, position_encoding: torch.Tensor, combo_tokens_type_ids: torch.Tensor, token_type_embedding: torch.Tensor, input_embedding_scalar: float = 1.0, text_tokens_mask: torch.Tensor | None = None) -> None:
    """
    EmbeddingBert lookup kernel; text_tokens_mask=0 skips word-embedding lookup for that token
    """
def fast_topk_transform_fused(score: torch.Tensor, lengths: torch.Tensor, dst_page_table: torch.Tensor, src_page_table: torch.Tensor | None = None, cu_seqlens_q: torch.Tensor, row_starts: torch.Tensor | None = None) -> None:
    """
    Fast TopK Transform Fused kernel
    """
def fast_topk_transform_ragged_fused(score: torch.Tensor, lengths: torch.Tensor, topk_indices_ragged: torch.Tensor, topk_indices_offset: torch.Tensor, row_starts: torch.Tensor | None = None) -> None:
    """
    Fast TopK Transform Ragged Fused kernel
    """
def fast_topk_v2(score: torch.Tensor, indices: torch.Tensor, lengths: torch.Tensor, row_starts: torch.Tensor | None = None) -> None:
    """
    Fast TopK v2 kernel
    """
def fast_topk_v2_variable(score: torch.Tensor, indices: torch.Tensor, lengths: torch.Tensor, row_starts: torch.Tensor | None = None, top_k: int = 2048) -> None:
    ...
def fill_mla_params(t_prefill_lengths: torch.Tensor, t_sequence_lengths: torch.Tensor, t_input_lengths: torch.Tensor, t_kv_cache_block_id_host: torch.Tensor, seq_size_per_block: int) -> FlashInferMlaAttnParams:
    ...
def fused_add_layernorm(input: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor, weight: torch.Tensor, beta: torch.Tensor, eps: float) -> None:
    """
    Fused Add LayerNorm kernel
    """
def fused_add_layernorm_quant_fp8(input: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor, weight: torch.Tensor, beta: torch.Tensor, output: torch.Tensor, scales: torch.Tensor, eps: float) -> None:
    """Fused Add LayerNorm and per-block FP8 UE8M0 quantization."""
def fused_bias_add(input: torch.Tensor, bias: torch.Tensor) -> None:
    """In-place per-column bias add kernel."""
def fused_bias_gelu(input: torch.Tensor, bias: torch.Tensor) -> None:
    """In-place fused bias add and exact GELU kernel."""
def fused_bias_gelu_quant_fp8(input: torch.Tensor, bias: torch.Tensor, output: torch.Tensor, scales: torch.Tensor) -> None:
    """Fused bias, exact GELU, and per-block FP8 UE8M0 quantization."""
def fused_qk_rmsnorm(IO: torch.Tensor, q_gamma: torch.Tensor, k_gamma: torch.Tensor, layernorm_eps: float, q_group_num: int, k_group_num: int, m: int, n: int, norm_size: int) -> None:
    """
    Fused QK RMSNorm kernel
    """
def fused_qk_rmsnorm_v2(IO: torch.Tensor, q_gamma: torch.Tensor, k_gamma: torch.Tensor, layernorm_eps: float, q_group_num: int, k_group_num: int, m: int, n: int, norm_size: int) -> None:
    """
    Fused QK RMSNorm V2 (warp-per-head wave64 single-pass, ROCm)
    """
def get_cutlass_batched_moe_mm_data(expert_offsets: torch.Tensor, problem_sizes1: torch.Tensor, problem_sizes2: torch.Tensor, expert_num_tokens: torch.Tensor, num_local_experts: int, padded_m: int, n: int, k: int, problem_1_swap_ab: bool, problem_2_swap_ab: bool) -> None:
    ...
def get_cutlass_moe_mm_without_permute_info(topk_ids: torch.Tensor, expert_offsets: torch.Tensor, problem_sizes1: torch.Tensor, problem_sizes2: torch.Tensor, num_experts: int, n: int, k: int, problem_1_swap_ab: bool, problem_2_swap_ab: bool, blockscale_offsets: torch.Tensor | None = None) -> None:
    ...
def indexer_k_quant_and_cache(k: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor, quant_block_size: int, scale_fmt: str) -> None:
    """
    Indexer K quantization and cache kernel
    """
def init_communicator(local_rank: int, world_size: int) -> int:
    """
    Initialize UbCommunicator with IPC pointers from remote processes
    """
def layernorm(output: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, beta: torch.Tensor, eps: float) -> None:
    """
    LayerNorm kernel
    """
def mla_k_merge(k_out: torch.Tensor, k_nope: torch.Tensor, k_pe: torch.Tensor) -> None:
    """
    Fused kernel to merge k_nope and k_pe efficiently
    """
def moe_post_reorder(permuted_hidden_states: torch.Tensor, topk_weights: torch.Tensor, inv_permuted_idx: torch.Tensor, expert_first_token_offset: torch.Tensor | None = None, topk: int, hidden_states: torch.Tensor) -> None:
    """
    moe ep unpermute kernel
    """
def moe_pre_reorder(input: torch.Tensor, topk_ids: torch.Tensor, token_expert_indices: torch.Tensor, expert_map: torch.Tensor | None = None, n_expert: int, n_local_expert: int, topk: int, align_block_size: int | None = None, permuted_input: torch.Tensor, expert_first_token_offset: torch.Tensor, inv_permuted_idx: torch.Tensor, permuted_idx: torch.Tensor) -> None:
    """
    moe ep permute kernel
    """
def moe_topk_softmax(topk_weights: torch.Tensor, topk_indices: torch.Tensor, token_expert_indices: torch.Tensor, gating_output: torch.Tensor) -> None:
    """
    MoE Topk Softmax kernel
    """
def open_ipc_handle(mem_handle: torch.Tensor) -> int:
    """
    Open IPC memory handle to access shared buffer from another process
    """
def per_tensor_quant_fp8(input: torch.Tensor, output_q: torch.Tensor, output_s: torch.Tensor, is_static: bool) -> None:
    ...
def per_token_group_quant_fp8(input: torch.Tensor, output_q: torch.Tensor, output_s: torch.Tensor, group_size: int, eps: float, fp8_min: float, fp8_max: float, scale_ue8m0: bool) -> None:
    """
    Fp8 Gemm Per Token Group
    """
def per_token_group_quant_fp8_v2(input: torch.Tensor, output_q: torch.Tensor, output_s: torch.Tensor, group_size: int, eps: float, fp8_min: float, fp8_max: float, scale_ue8m0: bool, fuse_silu_and_mul: bool, masked_m: torch.Tensor | None) -> None:
    """
    Fp8 Gemm Per Token Group
    """
def per_token_group_quant_int8(input: torch.Tensor, output_q: torch.Tensor, output_s: torch.Tensor, group_size: int, eps: float, int8_min: float, int8_max: float, scale_ue8m0: bool) -> None:
    """
    Int8 Gemm Per Token Group
    """
def per_token_quant_fp8(input: torch.Tensor, output_q: torch.Tensor, output_s: torch.Tensor) -> None:
    ...
def rmsnorm_sigmoid_gate_group128_fp8(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, scale_wire: torch.Tensor, eps: float, valid_rows: torch.Tensor | None = None) -> None:
    ...
def sigmoid_mul_group128_fp8(x: torch.Tensor, gate: torch.Tensor, out: torch.Tensor, scale_wire: torch.Tensor, valid_rows: torch.Tensor | None = None) -> None:
    ...
def cublas_gemm_bf16_bf16_fp32(input: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 x BF16 GEMM with FP32 accumulation and FP32 output."""
def prepare_sparse_mla_params(attention_inputs: librtp_compute_ops.PyAttentionInputs, seq_size_per_block: int) -> SparseMlaParams:
    ...
def record_expert_load(ids: torch.Tensor, expert_token_counts: torch.Tensor) -> None:
    ...
def register_buffer_to_communicator(comm_ptr: int, buffer_ptrs: list[int]) -> int:
    """
    Register buffers to communicator for inter-process communication
    """
def reuse_kv_cache_indexed_batched(final_compressed_kv: torch.Tensor, final_k_pe: torch.Tensor, compressed_kv: torch.Tensor, k_pe: torch.Tensor, kv_cache_base: torch.Tensor, reuse_cache_page_indice: torch.Tensor, batch_reuse_info_vec: torch.Tensor, qo_indptr: torch.Tensor, tokens_per_block: int) -> None:
    """
    Reuse KV cache indexed batched kernel
    """
def scaled_fp4_experts_quant(output: torch.Tensor, output_scale: torch.Tensor, input: torch.Tensor, input_global_scale: torch.Tensor, input_offset_by_experts: torch.Tensor, output_scale_offset_by_experts: torch.Tensor) -> None:
    ...
def silu_and_mul_scaled_fp4_experts_quant(output: torch.Tensor, output_scale: torch.Tensor, input: torch.Tensor, input_global_scale: torch.Tensor, mask: torch.Tensor, use_silu_and_mul: bool) -> None:
    ...
def trt_fp8_quantize_128(input: torch.Tensor, col_major_scale: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize BF16 weight matrix to FP8 format using 128-element block processing
    """
def trt_fp8_quantize_128_inplace(input: torch.Tensor, output_q: torch.Tensor, output_s: torch.Tensor, col_major_scale: bool = False) -> None:
    """
    Quantize BF16 weight matrix to FP8 format using 128-element block processing (in-place version)
    """
def userbuffers_recv(tensor: torch.Tensor, handler: int, srcoffset: int, dstoffset: int, comm_ptr: int, peer: int, stream: int) -> None:
    """
    Receive data via user buffers from peer
    """
def userbuffers_ring_all_gather(all_gather_tensor: torch.Tensor, tensor: torch.Tensor, handler: int, rank_offsets: list[int], comm_ptr: int, send_stream_ids: list[int], recv_stream: int) -> torch.Tensor:
    """
    Ring all-gather operation via user buffers
    """
def userbuffers_send(tensor: torch.Tensor, handler: int, srcoffset: int, dstoffset: int, bytes: int, comm_ptr: int, peer: int, stream: int) -> None:
    """
    Send data via user buffers to peer
    """
class TrtllmArFusionHandle:
    """
    RAII handle for TRT-LLM AllReduce Fusion workspace.
    Manages IPC shared memory, barrier flags, data buffers, and CUDA Graph capture.
    """
    def __init__(self, device_id: int, rank: int, world_size: int, max_size_in_bytes: int, comm_ptrs_buf_len: int) -> None: ...
    def get_barrier_handle(self) -> torch.Tensor: ...
    def get_data_handle(self) -> torch.Tensor: ...
    def open_barrier_handles(self, handles: list[torch.Tensor]) -> None: ...
    def open_data_handles(self, handles: list[torch.Tensor]) -> None: ...
    def capture_clear(self) -> None: ...
    def get_captured_handles(self) -> list[torch.Tensor]: ...
    def get_captured_offsets(self) -> torch.Tensor: ...
    def open_captured_handles(self, handles: list[torch.Tensor], offsets: list[int], ptr_idx: int) -> None: ...
    def allreduce_rms(self, allreduce_in: torch.Tensor, residual_in: torch.Tensor, rms_gamma: torch.Tensor, residual_out: torch.Tensor, norm_out: torch.Tensor, scale_out: torch.Tensor, eps: float, quant_type: int) -> None:
        """
        AllReduce + Residual Add + RMSNorm fusion kernel
        """
    def allreduce(self, allreduce_in: torch.Tensor, allreduce_out: torch.Tensor) -> None:
        """
        AllReduce kernel
        """

def mla_decode_q_concat_cache_insert(
    q_latent: torch.Tensor,
    q_position: torch.Tensor,
    kv_latent: torch.Tensor,
    k_position: torch.Tensor,
    q_out: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None: ...


def dsa_select_topk_candidates(
    scores: torch.Tensor,
    positions: torch.Tensor,
    starts: typing.Optional[torch.Tensor],
    ends: typing.Optional[torch.Tensor],
    output_scores: torch.Tensor,
    output_positions: torch.Tensor,
    topk: int,
    first_position: typing.Optional[int] = None,
) -> None: ...


def dsa_select_page_rr_candidates(
    received: torch.Tensor,
    query_positions: torch.Tensor,
    output_scores: torch.Tensor,
    output_positions: torch.Tensor,
    topk: int,
    shards: int,
    shard_rank: int,
    page: int,
    start: int,
) -> None: ...


def is_cuda_fabric_allocation(tensor: torch.Tensor) -> bool: ...


def custom_all_gather_transpose(
    input: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    semaphores: torch.Tensor,
    workspace_mc_ptr: int,
    semaphore_mc_ptr: int,
    rank: int,
    blocks: int,
    threads: int,
) -> None: ...
def custom_all_gather_staging(
    input: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    counters: torch.Tensor,
    workspace_mc_ptr: int,
    rank: int,
    blocks: int,
    threads: int,
) -> None: ...


def custom_all_gather_fp8_staging(
    values: torch.Tensor,
    scales: torch.Tensor,
    output_values: torch.Tensor,
    output_scales: torch.Tensor,
    workspace: torch.Tensor,
    counters: torch.Tensor,
    workspace_mc_ptr: int,
    rank: int,
    blocks: int,
    threads: int,
) -> None: ...


def custom_all_gather_direct(
    input: torch.Tensor,
    output: torch.Tensor,
    semaphores: torch.Tensor,
    output_mc_ptr: int,
    semaphore_mc_ptr: int,
    rank: int,
    blocks: int,
    threads: int,
) -> None: ...


def custom_all_gather_decode_nvfp4(
    input: torch.Tensor,
    workspace: torch.Tensor,
    semaphores: torch.Tensor,
    output_mc_ptr: int,
    semaphore_mc_ptr: int,
    rank: int,
    blocks: int,
    local_rows: int,
    entry_barrier: bool = True,
) -> None: ...


def cuda_stream_capture_id() -> int: ...


def custom_all_gather_fp8_direct(
    values: torch.Tensor,
    scales: torch.Tensor,
    output_values: torch.Tensor,
    output_scales: torch.Tensor,
    semaphores: torch.Tensor,
    output_values_mc_ptr: int,
    output_scales_mc_ptr: int,
    semaphore_mc_ptr: int,
    rank: int,
    blocks: int,
    threads: int,
) -> None: ...


def push_reduce_scatter(
    input: torch.Tensor,
    output: torch.Tensor,
    peers: list[torch.Tensor],
    counters: torch.Tensor,
    rank: int,
    blocks: int,
    threads: int,
) -> None: ...


def mega_topk(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    rows_per_request: int,
    kv_page_tokens: int,
    output: torch.Tensor,
    count: torch.Tensor,
    peers: torch.Tensor,
    multicast_ptr: int,
    epochs: torch.Tensor,
    rank: int,
    world: int,
    k: int,
    max_local_kvlen: int,
    resident: list[int],
    global_page_tokens: int = 0,
) -> None: ...


def mega_topk_resident_clusters() -> list[int]: ...


def mega_topk_workspace_bytes(world: int, slots: int) -> int: ...


def nvfp4_quantize(
    input: torch.Tensor,
    inverse_global_scale: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
) -> None: ...


def nvfp4_quantize_strided_from_amax(
    input: torch.Tensor,
    amax_partials: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    global_scale: torch.Tensor,
    compute_amax: bool = False,
) -> None: ...


def attn_res(
    prefix: torch.Tensor,
    delta: typing.Optional[torch.Tensor],
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: typing.Optional[torch.Tensor],
    output: torch.Tensor,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    shared_delta: typing.Optional[torch.Tensor] = None,
    fp8_output: typing.Optional[torch.Tensor] = None,
    fp8_scales: typing.Optional[torch.Tensor] = None,
    amax_partials: typing.Optional[torch.Tensor] = None,
    nvfp4_packet: typing.Optional[torch.Tensor] = None,
    nvfp4_rowwise: bool = False,
) -> None: ...


def fused_router_topk_and_pack(
    combined: torch.Tensor,
    correction_bias: torch.Tensor,
    shared_in: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    shared_out: torch.Tensor,
    valid_mask: typing.Optional[torch.Tensor] = None,
    renormalize: bool = True,
    scaling_factor: float = 1.0,
    enable_pdl: bool = True,
) -> None: ...


def paged_short_conv_cold_w4(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    conv_state: typing.Optional[torch.Tensor],
    block_map: typing.Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    batch_ptr: torch.Tensor,
    token_chunk_offset_ptr: torch.Tensor,
    output: torch.Tensor,
    aux: typing.Optional[torch.Tensor],
    packed_aux: typing.Optional[torch.Tensor],
    projection_size: int,
    page_size: int,
    normalize_qk: bool,
) -> None: ...
