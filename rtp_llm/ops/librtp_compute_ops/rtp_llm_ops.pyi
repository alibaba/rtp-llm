"""
rtp llm custom ops
"""
from __future__ import annotations

import typing

import librtp_compute_ops
import libth_transformer_config
import torch
import typing
__all__: list[str] = ['FlashInferMlaAttnParams', 'GroupTopKOp', 'SelectTopkOp', 'SparseMlaParams', 'allocate_shared_buffer', 'causal_conv1d_silu_scatter_l2norm', 'concat_and_cache_mla', 'cp_gather_and_upconvert_fp8_kv_cache', 'cp_gather_indexer_k_quant_cache', 'cublas_gemm_bf16_bf16_fp32', 'cuda_graph_copy_large2small', 'cuda_graph_copy_small2large', 'debug_kernel', 'dispose_communicator', 'draft_embed_dual_norm_ue8m0_quant', 'dsv4_top_k_per_row_prefill', 'embedding', 'embedding_bert', 'fast_topk_transform_fused', 'fast_topk_transform_ragged_fused', 'fast_topk_v2', 'fast_topk_v2_variable', 'fill_mla_params', 'fused_add_layernorm', 'fused_qk_rmsnorm', 'fused_rope_fp8_kvcache', 'fused_rope_qk_rmsnorm_fp8_kvcache', 'fused_silu_mul_per_token_group_quant_fp8', 'fused_silu_mul_per_token_group_quant_fp8_ue8m0', 'gdn_fused_recurrent_norm_quant', 'gdn_linear_replay_norm_quant', 'indexer_k_quant_and_cache', 'init_communicator', 'lamport_connect_peers', 'lamport_create_handle', 'lamport_destroy', 'lamport_fused_ar_res_norm_quant', 'lamport_is_ready', 'lamport_sm_count', 'lamport_tp_size', 'layernorm', 'mla_k_merge', 'moe_post_reorder', 'moe_pre_reorder', 'moe_topk_softmax', 'nvlink_ar_connect_peers', 'nvlink_ar_create_handle', 'nvlink_ar_destroy', 'nvlink_ar_is_ready', 'nvlink_argmax_allgather', 'nvlink_fused_ar_res_norm_quant', 'open_ipc_handle', 'per_tensor_quant_fp8', 'per_token_group_quant_fp8', 'per_token_group_quant_fp8_v2', 'per_token_group_quant_int8', 'per_token_quant_fp8', 'prepare_sparse_mla_params', 'record_expert_load', 'register_buffer_to_communicator', 'reuse_kv_cache_indexed_batched', 'rms_norm_gated_fp8_quant', 'rms_norm_gated_ue8m0_quant', 'rms_res_norm_fp8_quant', 'rms_res_norm_ue8m0_quant', 'scaled_fp4_experts_quant', 'silu_and_mul_scaled_fp4_experts_quant', 'skinny_bf16_gemm', 'splitk_bf16_reduce', 'splitk_repack_ue8m0_scales', 'trt_fp8_quantize_128', 'trt_fp8_quantize_128_inplace', 'userbuffers_recv', 'userbuffers_ring_all_gather', 'userbuffers_send']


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
class SelectTopkOp:
    def __init__(self, model_config: libth_transformer_config.ModelConfig) -> None:
        ...
    def forward(self, router_logits: torch.Tensor, expert_ids: torch.Tensor, expert_scales: torch.Tensor) -> None:
        ...
class SparseMlaParams(FlashInferMlaAttnParams):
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
def concat_and_cache_mla(kv_c: torch.Tensor, k_pe: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor, kv_cache_dtype: str, scale: torch.Tensor) -> None:
    """
    Concat and cache MLA (Multi-Head Latent Attention) kernel
    """
def cp_gather_and_upconvert_fp8_kv_cache(src_cache: torch.Tensor, dst_compressed_kv: torch.Tensor, dst_k_pe: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor, workspace_starts: torch.Tensor, batch_size: int) -> None:
    """
    Gather and upconvert FP8 KV cache to BF16 workspace (MLA DeepSeek V3 layout)
    """
def cp_gather_indexer_k_quant_cache(kv_cache: torch.Tensor, dst_k: torch.Tensor, dst_scale: torch.Tensor, block_table: torch.Tensor, cu_seq_lens: torch.Tensor) -> None:
    """
    Gather indexer K quantized cache kernel
    """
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
    Embedding lookup kernel
    """
def embedding_bert(output: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, combo_position_ids: torch.Tensor, position_encoding: torch.Tensor, combo_tokens_type_ids: torch.Tensor, token_type_embedding: torch.Tensor, input_embedding_scalar: float = 1.0) -> None:
    """
    EmbeddingBert lookup kernel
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
def fused_silu_mul_per_token_group_quant_fp8(gate_up: torch.Tensor, eps: float = 1e-4, scale_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused SiLU+mul and blockwise FP8 quantization (FP32 or UE8M0 scales)
    """
def fused_silu_mul_per_token_group_quant_fp8_ue8m0(gate_up: torch.Tensor, eps: float = 1e-4, gate_second: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused SiLU+mul and UE8M0 blockwise FP8 quantization
    """
def rms_norm_gated_fp8_quant(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6, has_norm: bool = True, is_sigmoid: bool = False, scale_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused RMSNorm + gated activation + blockwise FP8 quantization (FP32 or UE8M0 scales)
    """
def rms_norm_gated_ue8m0_quant(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6, has_norm: bool = True, is_sigmoid: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused RMSNorm + gated activation + UE8M0 blockwise FP8 quantization
    """
def rms_res_norm_fp8_quant(hidden_states: torch.Tensor, residual: torch.Tensor | None = None, weight: torch.Tensor = ..., eps: float = 1e-6, return_bf16: bool = False, scale_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """
    Fused residual add + RMSNorm + blockwise FP8 quantization (FP32 or UE8M0 scales)
    """
def rms_res_norm_ue8m0_quant(hidden_states: torch.Tensor, residual: torch.Tensor | None = None, weight: torch.Tensor = ..., eps: float = 1e-6, return_bf16: bool = False, mega_fp8: torch.Tensor | None = None, mega_sf: torch.Tensor | None = None, shared_expert: torch.Tensor | None = None, shared_gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """
    Fused residual add + RMSNorm + UE8M0 blockwise FP8 quantization
    """
def scaled_fp4_experts_quant(output: torch.Tensor, output_scale: torch.Tensor, input: torch.Tensor, input_global_scale: torch.Tensor, input_offset_by_experts: torch.Tensor, output_scale_offset_by_experts: torch.Tensor) -> None:
    ...
def silu_and_mul_scaled_fp4_experts_quant(output: torch.Tensor, output_scale: torch.Tensor, input: torch.Tensor, input_global_scale: torch.Tensor, mask: torch.Tensor, use_silu_and_mul: bool) -> None:
    ...
def skinny_bf16_gemm(input: torch.Tensor, weight: torch.Tensor, sm90_opt: int = 0) -> torch.Tensor:
    """
    Split-K MMA skinny-N BF16 GEMM
    """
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
def cpu_status_size(world_size: int = 2) -> int:
    """
    Byte size of one local TP CPU status mapping
    """
def cpu_status_initialize(pointer: int, bytes: int, world_size: int = 2) -> int:
    """
    Initialize the status slot at an aligned shared mapping; returns 0 on success
    """
def cpu_status_break(pointer: int) -> int:
    """
    Publish a poisoned flag so peers observe the break; returns 0 on success
    """
def cpu_status_reduce(pointer: int, rank: int, generation: int, local_ok: int, timeout_ms: int) -> int:
    """
    Reduce local_ok across ranks by generation; negative result is an errno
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
def fused_rope_fp8_kvcache(
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    rope_cache: torch.Tensor | None,
    head_num: int,
    kv_head_num: int,
    head_dim: int,
    page_size: int,
    is_prefill: bool,
    uniform_q_len: int = 1,
    rope_style: int = 1,
    rope_dim: int = 64,
    rope_base: float = 10000.0,
    rope_scale: float = 1.0,
    rope_offset: int = 0,
    rope_index_factor: int = 1,
    rope_mrope_dim1: int = 0,
    rope_mrope_dim2: int = 0,
    rope_mrope_dim3: int = 0,
    mrope_interleaved: bool = True,
) -> torch.Tensor:
    """
    Fused RoPE, paged FP8 HND KV cache store, and direct FP8 Q cast
    """
def fused_rope_qk_rmsnorm_fp8_kvcache(
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    rope_cache: torch.Tensor | None = None,
    q_ln_gamma: torch.Tensor | None = None,
    k_ln_gamma: torch.Tensor | None = None,
    qk_norm_eps: float = 1e-6,
    qk_norm_plus_one: bool = False,
    head_num: int = ...,
    kv_head_num: int = ...,
    head_dim: int = ...,
    page_size: int = ...,
    is_prefill: bool = ...,
    uniform_q_len: int = 1,
    rope_style: int = 1,
    rope_dim: int = 64,
    rope_base: float = 10000.0,
    rope_scale: float = 1.0,
    rope_offset: int = 0,
    rope_index_factor: int = 1,
    rope_mrope_dim1: int = 0,
    rope_mrope_dim2: int = 0,
    rope_mrope_dim3: int = 0,
    mrope_interleaved: bool = True,
) -> torch.Tensor:
    """
    Fused Q/K RMSNorm, RoPE, paged FP8 HND KV cache store, and direct FP8 Q cast
    """
def draft_embed_dual_norm_ue8m0_quant(
    input_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    hidden_states: torch.Tensor,
    embed_norm_weight: torch.Tensor,
    hidden_norm_weight: torch.Tensor,
    text_tokens_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
    plus_one: bool = False,
    scale_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused MTP embedding lookup + dual RMSNorm + group FP8 quantization
    """
def splitk_repack_ue8m0_scales(
    x_scales: torch.Tensor,
    split_k: int,
    num_groups_total: int,
) -> torch.Tensor:
    """
    Repack UE8M0 col-major activation scales for DeepGEMM split-K fp8_einsum
    """
def splitk_bf16_reduce(
    partials: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Vectorized FP32-accumulated BF16 reduction over split-K GEMM partials
    """
def causal_conv1d_silu_scatter_l2norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    conv_states: torch.Tensor | None = None,
    query_start_loc: torch.Tensor = ...,
    block_map: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
    seq_size_per_block: int = 0,
    num_k_heads: int = ...,
    num_v_heads: int = ...,
    head_k_dim: int = ...,
    head_v_dim: int = ...,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-pass fused prefill causal_conv1d + SiLU + Q/K/V scatter + Q/K L2Norm
    """
def gdn_fused_recurrent_norm_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    block_map: torch.Tensor,
    sequence_lengths: torch.Tensor,
    norm_weight: torch.Tensor,
    seq_size_per_block: int,
    scale: float = 0.0,
    norm_eps: float = 1e-6,
    is_sigmoid: bool = False,
    output_ue8m0: bool = True,
    use_qk_l2norm: bool = True,
    output_fp32_scale: bool = False,
    sm90_split_occupancy: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """
    Cooperative GDN decode recurrence + gated RMSNorm + optional FP8 quant
    """
def gdn_linear_replay_norm_quant(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weights: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    ssm_states: torch.Tensor,
    conv_states: torch.Tensor,
    k_log: torch.Tensor,
    u_log: torch.Tensor,
    g_log: torch.Tensor,
    conv_inputs: torch.Tensor,
    slot_ids: torch.Tensor,
    source_block_ids: torch.Tensor,
    dest_block_ids: torch.Tensor,
    prev_accept_lengths: torch.Tensor,
    history_valid_lengths: torch.Tensor,
    init_kinds: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    scale: float = 0.0,
    norm_eps: float = 1e-6,
    is_sigmoid: bool = False,
    output_ue8m0: bool = True,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """
    Fused PDL GDN linear-replay anchor rebuild, conv1d, verify recurrence, norm, and optional UE8M0 quant
    """
def nvlink_ar_create_handle(tp_rank: int, tp_size: int, device_id: int) -> torch.Tensor:
    ...
def nvlink_ar_connect_peers(all_handles_u8: torch.Tensor, tp_rank: int, tp_size: int, device_id: int) -> bool:
    ...
def nvlink_ar_destroy() -> None:
    ...
def nvlink_ar_is_ready() -> bool:
    ...
def nvlink_fused_ar_res_norm_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor = ...,
    eps: float = 1e-6,
    return_bf16: bool = False,
    scale_ue8m0: bool = False,
    plus_one: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    ...
def nvlink_argmax_allgather(
    packed_local: torch.Tensor,
    packed_gathered: torch.Tensor | None = None,
) -> torch.Tensor:
    ...
def lamport_create_handle(
    tp_rank: int, tp_size: int, device_id: int, max_tokens: int = 128, max_hidden: int = 8192
) -> torch.Tensor:
    ...
def lamport_connect_peers(all_pkts_cpu: torch.Tensor, tp_rank: int, tp_size: int, device_id: int) -> bool:
    ...
def lamport_destroy() -> None:
    ...
def lamport_is_ready() -> bool:
    ...
def lamport_tp_size() -> int:
    ...
def lamport_sm_count() -> int:
    ...
def lamport_fused_ar_res_norm_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor = ...,
    eps: float = 1e-6,
    return_bf16: bool = False,
    scale_ue8m0: bool = False,
    plus_one: bool = False,
    cluster_mode: int = 0,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    ...
