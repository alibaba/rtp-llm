import math
from typing import Any, Optional

import aiter
import torch

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.models_py.modules.base.rocm.norm import FusedQKRMSNorm
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.models_py.modules.factory.attention.rocm_impl._attn_utils import (
    split_qkv_fp8,
    split_raw_qkv,
    unpad_kv_vectorized,
)
from rtp_llm.ops import (
    AttentionConfigs,
    FMHAConfig,
    FMHAType,
    KvCacheDataType,
    ParallelismConfig,
    RopeStyle,
)
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOpAsm,
    FusedRopeKVCacheDecodeOpNonAsm,
    FusedRopeKVCachePrefillOpAsm,
    FusedRopeKVCachePrefillOpNonAsm,
    LayerKVCache,
    ParamsBase,
    PyAttentionInputs,
    get_scalar_type,
    paged_attention_atrex,
)


def supports_qk_norm_rope(configs, device):
    return (
        configs.dtype == torch.bfloat16
        and configs.size_per_head == 128
        and configs.head_num == 16
        and configs.kv_head_num == 8
        and configs.kernel_tokens_per_block == 16
        and configs.rope_config.style == RopeStyle.Base
        and configs.rope_config.dim == 128
        and configs.rope_config.offset == 0
        and configs.rope_config.index_factor == 1
        and not configs.use_logn_attn
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx942"
    )


def supports_qk_norm_input(qkv, norm):
    return (
        type(norm) is FusedQKRMSNorm
        and (norm.head_num, norm.kv_head_num, norm.size_per_head) == (16, 8, 128)
        and qkv.dtype == torch.bfloat16
        and qkv.ndim == 2
        and qkv.size(1) == 4096
        and qkv.is_contiguous()
        and all(
            w.dtype == qkv.dtype and w.numel() == 128 and w.is_contiguous()
            for w in (norm.q_weight, norm.k_weight)
        )
    )


def _is_mrope_interleaved_supported(attn_configs: AttentionConfigs) -> bool:
    """Return whether the ROCm fused RoPE path supports this MRoPE layout."""
    return not (
        attn_configs.rope_config.style == RopeStyle.Mrope
        and not attn_configs.rope_config.mrope_interleaved
    )


def _get_verify_attention_api():
    """Import the optional Q5--Q8 ROCm verify kernel only after routing selects it.

    The kernel is written in Triton Gluon.  The pinned AMD triton wheel
    (deps/requirements_rocm.txt) is expected to provide
    ``triton.experimental.gluon``, but a wheel without it must not raise an
    ImportError inside the engine loop thread and take the whole process down:
    strict backend selection cannot degrade, so the fallback has to live here,
    inside the gate.  Mirroring the GLUON_AVAILABLE convention in
    triton_kernels/fla/chunk_delta_h_gluon.py, return None on ImportError and
    let the verify gate fall back to the batch backend.
    """
    try:
        from rtp_llm.models_py.triton_kernels.common.aiter_verify_attention import (
            VerifyAttentionWorkspace,
            is_supported_device,
            supports_shape,
        )
    except ImportError:
        return None
    return supports_shape, is_supported_device, VerifyAttentionWorkspace


# aiter.pa_fwd_asm asserts head_size == 128.
ASM_DECODE_HEAD_SIZES = {128}


def _kv_vector_width(attn_configs: AttentionConfigs) -> int:
    itemsize = (
        1
        if attn_configs.kv_cache_dtype == KvCacheDataType.FP8
        else attn_configs.dtype.itemsize
    )
    return 16 // itemsize


def _validate_v_geometry(head: int, page: int, width: int) -> None:
    if head % width or page <= 0 or page % width:
        raise ValueError(f"invalid V geometry: {head=}, {page=}, {width=}")


def prefill_writes_vectorized_v(
    attn_configs: AttentionConfigs, fmha_config: Optional[FMHAConfig]
) -> bool:
    return (
        fmha_config is None
        or fmha_config.use_asm_pa
        or (attn_configs.kv_cache_dtype == KvCacheDataType.FP8)
    )


def validate_v_layout(
    attn_configs: AttentionConfigs,
    attn_inputs: PyAttentionInputs,
    fmha_config: Optional[FMHAConfig],
) -> bool:
    if not attn_configs.need_rope_kv_cache or not _is_mrope_interleaved_supported(
        attn_configs
    ):
        return False
    if fmha_config is not None and not any(
        (fmha_config.use_aiter_pa, fmha_config.use_asm_pa, fmha_config.use_triton_pa)
    ):
        raise ValueError("every ROCm KV-cache backend is disabled")
    page = attn_configs.kernel_tokens_per_block
    head = attn_configs.size_per_head
    width = _kv_vector_width(attn_configs)
    _validate_v_geometry(head, page, width)
    if attn_inputs.is_prefill or fmha_config is None:
        return True
    prefill_vec = prefill_writes_vectorized_v(attn_configs, fmha_config)
    decode_vec = (
        prefill_vec
        if fmha_config.use_triton_pa
        else (fmha_config.use_asm_pa and head in ASM_DECODE_HEAD_SIZES)
    )
    if prefill_vec != decode_vec and page != width:
        remedy = "enable --use_triton_pa 1"
        if attn_configs.kv_cache_dtype == KvCacheDataType.BASE:
            remedy += " or set --use_asm_pa 0"
        raise ValueError(
            f"ROCm KV-cache V layout mismatch: {fmha_config.use_asm_pa=}, "
            f"{fmha_config.use_triton_pa=}, "
            f"{head=}, {page=}, {width=}, {prefill_vec=}, {decode_vec=}; "
            f"{remedy} to select matching prefill/decode implementations"
        )
    return True


class _PrefillGraphMetadata:
    """Capture-owned staging; the runner fences the previous replay before reuse."""

    def __init__(self, batch_size: int, device: torch.device):
        options = dict(
            dtype=torch.int32, device="cpu", pin_memory=device.type == "cuda"
        )
        self.q_lengths = torch.zeros(batch_size, **options)
        self.prefix_lengths = torch.zeros(batch_size, **options)
        self.kv_lengths = torch.zeros(batch_size, **options)
        self.cu_q = torch.zeros(batch_size + 1, **options)
        self.cu_k = torch.zeros(batch_size + 1, **options)
        self.cu_q_tail = self.cu_q[1:]
        self.cu_k_tail = self.cu_k[1:]
        # CPU-only views avoid allocating reduction tensors or extracting GPU
        # scalars when refreshing the host launch parameters.
        self.q_values = self.q_lengths.numpy()
        self.kv_values = self.kv_lengths.numpy()
        self.cu_q_values = self.cu_q.numpy()
        self.cu_k_values = self.cu_k.numpy()


# Pure Python implementation of FMHAParams
class FMHAParams(ParamsBase):
    """Python implementation of FMHAParams for Aiter attention operations."""

    def __init__(
        self,
        attn_inputs: PyAttentionInputs,
        is_prefill: bool = True,
        enable_cuda_graph: bool = True,
        graph_max_seq_len: Optional[int] = None,
        alloc_scale: bool = False,
    ):
        super().__init__()
        self.enable_cuda_graph = enable_cuda_graph
        self.graph_max_seq_len = graph_max_seq_len
        # avoids device alloc in forward under graph capture.
        self.kv_scale: Optional[torch.Tensor] = None

        # Prefill mode
        if is_prefill:
            input_lengths = attn_inputs.input_lengths
            prefix_lengths = attn_inputs.prefix_lengths

            self.max_seq_len = input_lengths.max().item()
            batch_size = input_lengths.size(0)

            # Create cu_seqlens on GPU directly to avoid per-layer .to(device) copies.
            # On ROCm each hipMemcpyWithStream costs ~1-8ms, so keeping these on GPU
            # from the start eliminates 28-layer × ~3ms/layer = ~84ms of sync overhead.
            # NOTE: input_lengths is CPU pinned memory in production; we must
            # explicitly target CUDA so cumsum and cu_seqlens live on GPU.
            gpu_device = torch.device("cuda")
            input_lengths_gpu = input_lengths.to(gpu_device, non_blocking=True)

            # Create cu_seqlens_q for query (based on input_lengths only)
            self.cu_seqlens_q = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=gpu_device
            )
            self.cu_seqlens_q[1:] = torch.cumsum(input_lengths_gpu, 0)

            # Create cu_seqlens_k for key/value (includes prefix_lengths)
            if prefix_lengths is not None and prefix_lengths.numel() > 0:
                prefix_lengths_gpu = prefix_lengths.to(gpu_device, non_blocking=True)
                kv_lengths_gpu = input_lengths_gpu + prefix_lengths_gpu
                self.cu_seqlens_k = torch.zeros(
                    batch_size + 1, dtype=torch.int32, device=gpu_device
                )
                self.cu_seqlens_k[1:] = torch.cumsum(kv_lengths_gpu, 0)
                # Calculate max sequence length including prefix
                max_prefix_length = (
                    prefix_lengths.max().item() if prefix_lengths.numel() > 0 else 0
                )
                self.max_seqlen_k = self.max_seq_len + max_prefix_length
                kv_lengths = input_lengths + prefix_lengths
                # Hoist FMHA-setup tensor out of the per-layer hot path: with prefix,
                # seqlen_k = input_lengths + prefix_lengths (int32, on GPU).
                self.prefill_seqlen_k_int32 = kv_lengths_gpu.to(torch.int32)
            else:
                # No prefix, kv_lengths equals input_lengths
                kv_lengths = input_lengths
                self.cu_seqlens_k = self.cu_seqlens_q.clone()
                self.max_seqlen_k = self.max_seq_len
                # Hoist FMHA-setup tensor: with no prefix, seqlen_k == input_lengths
                # (int32 on GPU). Saves a per-layer alloc + add + dtype-cast trio.
                self.prefill_seqlen_k_int32 = input_lengths_gpu.to(torch.int32)

            self.max_seqlen_q = self.max_seq_len
            self.seq_lens = None
            self.kv_cache_block_id_device = getattr(
                attn_inputs, "kv_cache_kernel_block_id_device", None
            )
            self.prefix_lengths = prefix_lengths
            self.token_q_num = input_lengths.sum().item()
            self.token_kv_num = kv_lengths.sum().item()

            if getattr(attn_inputs, "is_cuda_graph", False):
                self.graph_metadata = _PrefillGraphMetadata(batch_size, gpu_device)
                self.prefix_lengths = torch.zeros(
                    batch_size, dtype=torch.int32, device=gpu_device
                )
                if prefix_lengths is not None and prefix_lengths.numel() > 0:
                    self.prefix_lengths.copy_(prefix_lengths, non_blocking=True)

            if alloc_scale:
                self.kv_scale = torch.ones(1, dtype=torch.float32, device=gpu_device)
        # Decode mode
        else:
            input_lengths = attn_inputs.input_lengths
            sequence_lengths = getattr(attn_inputs, "sequence_lengths", None)
            kv_cache_block_id_device = getattr(
                attn_inputs, "kv_cache_kernel_block_id_device", None
            )

            self.sequence_lengths = sequence_lengths
            self.kv_cache_block_id_device = kv_cache_block_id_device

            if (
                self.enable_cuda_graph
                and self.graph_max_seq_len is not None
                and self.graph_max_seq_len > 0
            ):
                self.max_seq_len = self.graph_max_seq_len
            elif sequence_lengths is not None:
                self.max_seq_len = sequence_lengths.max().item() + 1
            else:
                self.max_seq_len = input_lengths.max().item() + 1

            self.max_seqlen_k = self.max_seq_len
            self.max_seqlen_q = 0
            self.cu_seqlens_q = None
            self.cu_seqlens_k = None

            # Create seq_lens on CUDA
            if sequence_lengths is not None:
                self.seq_lens = (sequence_lengths + 1).to(torch.device("cuda"))
            else:
                self.seq_lens = None

            bid = self.kv_cache_block_id_device
            if bid is not None and alloc_scale:
                self.kv_scale = torch.ones(1, dtype=torch.float32, device=bid.device)

    def fillParams(
        self,
        sequence_lengths,
        input_lengths,
        kv_cache_block_id_host=None,
        kv_cache_block_id_device=None,
    ):
        self.sequence_lengths = sequence_lengths
        self.input_lengths = input_lengths
        self.kv_cache_block_id = kv_cache_block_id_host
        if kv_cache_block_id_device is not None:
            self.kv_cache_block_id_device = kv_cache_block_id_device
        if self.seq_lens is not None and self.sequence_lengths is not None:
            self.seq_lens.copy_((self.sequence_lengths + 1).to(torch.device("cuda")))
            if (
                self.enable_cuda_graph
                and self.graph_max_seq_len is not None
                and self.graph_max_seq_len > 0
            ):
                self.max_seq_len = self.graph_max_seq_len
            else:
                self.max_seq_len = self.sequence_lengths.max().item() + 1
            self.max_seqlen_k = self.max_seq_len

    def check_recycle(self) -> bool:
        """Check whether the params can be recycled automatically."""
        return True


class AiterPrefillAttnOp:
    def __init__(self, attn_configs: AttentionConfigs, linear_v: bool = False):
        self.head_num = attn_configs.head_num
        self.head_dim = attn_configs.size_per_head
        self.head_num_kv = attn_configs.kv_head_num
        self.tokens_per_block = attn_configs.kernel_tokens_per_block
        self.is_causal = attn_configs.is_causal
        self.kv_cache_torch_dtype = self._get_kv_cache_torch_dtype(
            attn_configs.kv_cache_dtype, attn_configs.dtype
        )
        self.linear_v = linear_v
        self._block_positions: Optional[torch.Tensor] = None
        self._compact_arange: Optional[torch.Tensor] = None

    @staticmethod
    def _get_kv_cache_torch_dtype(kv_cache_dtype, base_dtype):
        if kv_cache_dtype == KvCacheDataType.FP8:
            return torch.float8_e4m3fn
        return base_dtype

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        return True

    def prepare(self, attn_inputs: PyAttentionInputs):
        self.fmha_params = FMHAParams(
            attn_inputs=attn_inputs,
            is_prefill=True,
        )
        self._prepare_block_table_indices(self.fmha_params)

        return self.fmha_params

    def _prepare_block_table_indices(self, fmha_params):
        """Eagerly compute sanitized block table, block indices, compact
        block table, and KV pad tensors so _forward_paged can skip them
        on every layer."""
        block_table = fmha_params.kv_cache_block_id_device
        if block_table is None:
            fmha_params.sanitized_block_table = None
            fmha_params.block_indices = None
            fmha_params.compact_block_table = None
            fmha_params.k_compact_buf = None
            fmha_params.v_compact_buf = None
            return

        seqlen_k = fmha_params.prefill_seqlen_k_int32
        max_seqlen_k = fmha_params.max_seqlen_k

        sanitized = self._sanitize_block_table(block_table, seqlen_k, max_seqlen_k)
        fmha_params.sanitized_block_table = sanitized

        block_indices = sanitized.reshape(-1).to(torch.int64)
        fmha_params.block_indices = block_indices

        num_gathered = block_indices.numel()
        cached_arange = self._compact_arange
        if (
            cached_arange is None
            or cached_arange.numel() < num_gathered
            or cached_arange.device != sanitized.device
        ):
            cached_arange = torch.arange(
                max(num_gathered, 1024), dtype=torch.int32, device=sanitized.device
            )
            self._compact_arange = cached_arange
        fmha_params.compact_block_table = cached_arange[:num_gathered].view_as(
            sanitized
        )

        if self.linear_v and self.kv_cache_torch_dtype not in (
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fn,
        ):
            # Pre-allocate compact K/V buffers with trailing zero-block for CK
            # speculative read safety. Reused every layer — forward() writes into
            # buf[:num_gathered] and the last row stays zero, eliminating per-layer
            # cat allocations and the V contiguous() intermediate.
            hk = self.head_num_kv
            ps = self.tokens_per_block
            hd = self.head_dim
            dtype = self.kv_cache_torch_dtype
            device = sanitized.device
            vs = 16 // torch.empty(0, dtype=dtype).element_size()
            n = num_gathered + 1
            fmha_params.k_compact_buf = torch.zeros(
                (n, hk, hd // vs, ps, vs), dtype=dtype, device=device
            )
            fmha_params.v_compact_buf = torch.zeros(
                (n, hk, ps // vs, hd, vs), dtype=dtype, device=device
            )
        else:
            fmha_params.k_compact_buf = None
            fmha_params.v_compact_buf = None

    def _reshape_kv_cache_vectorized(self, kv_cache_base):
        """Reshape kv_cache_base into 5D VECTORIZED_LAYOUT for mha_batch_prefill.

        Handles both 2D flat buffer and 5D pre-shaped kv_cache_base.

        Returns (k_cache_5d, v_cache_5d):
            K: [num_blocks, num_kv_heads, head_dim/vs, page_size, vs]
            V: [num_blocks, num_kv_heads, page_size/vs, head_dim, vs]

        Note on V layout:
        - V1 non-FP8 (BASE): kernel uses non-template getVLocalIdx → linear [hd, ps].
          Needs permute to convert to vectorized [ps//vs, hd, vs].
        - V1 FP8: kernel uses getVLocalIdx<FP8> → already vectorized [ps//vs, hd, vs].
        - ASM (both BASE and FP8): kernel uses getVLocalIdx<CType> → vectorized.
        """
        block_num = kv_cache_base.shape[0]
        hk = self.head_num_kv
        ps = self.tokens_per_block
        hd = self.head_dim
        vs = 16 // kv_cache_base.element_size()

        # FP8 KV cache always uses vectorized layout (getKLocalIdx<FP8>/getVLocalIdx<FP8>),
        # regardless of the linear_v flag.
        is_fp8 = kv_cache_base.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn)
        use_linear_v = self.linear_v and not is_fp8

        if kv_cache_base.ndim >= 4:
            # Already shaped as [block_num, 2, hk, ps, hd] or similar multi-dim format.
            k_4d = kv_cache_base.select(1, 0)  # [block_num, hk, ps, hd]
            v_4d = kv_cache_base.select(1, 1)  # [block_num, hk, ps, hd]
            k_cache = k_4d.view(block_num, hk, hd // vs, ps, vs)
            if use_linear_v:
                v_linear = v_4d.reshape(block_num, hk, hd, ps)
                v_cache = (
                    v_linear.reshape(block_num, hk, hd, ps // vs, vs)
                    .permute(0, 1, 3, 2, 4)
                    .contiguous()
                )
            else:
                v_cache = v_4d.view(block_num, hk, ps // vs, hd, vs)
            return k_cache, v_cache

        # 2D flat buffer path
        expected_elems = 2 * hk * ps * hd
        flat = kv_cache_base[:, :expected_elems].reshape(block_num, 2, hk, ps * hd)

        # K: kernel writes via getKLocalIdx<CType> → vectorized [hd//vs, ps, vs].
        k_cache = flat[:, 0, :, :].view(block_num, hk, hd // vs, ps, vs)

        if use_linear_v:
            # V1 non-FP8: kernel uses non-template getVLocalIdx → linear [hd, ps].
            v_linear = flat[:, 1, :, :].view(block_num, hk, hd, ps)
            v_cache = (
                v_linear.reshape(block_num, hk, hd, ps // vs, vs)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )
        else:
            # ASM or FP8: kernel uses getVLocalIdx<CType> → vectorized [ps//vs, hd, vs].
            v_cache = flat[:, 1, :, :].view(block_num, hk, ps // vs, hd, vs)

        return k_cache, v_cache

    def _sanitize_block_table(self, block_table, seqlen_k=None, max_seqlen_k=None):
        """Sanitize + pad block_table via shared helper."""
        if max_seqlen_k is None:
            max_seqlen_k = 0
        result, self._block_positions = _sanitize_and_pad_block_table(
            block_table,
            seqlen_k,
            self.tokens_per_block,
            max_seqlen_k,
            self._block_positions,
        )
        return result

    def _gather_and_reshape_kv_compact(
        self,
        kv_cache_base,
        block_indices,
        k_compact_buf,
        v_compact_buf,
    ):
        """Gather referenced blocks once, then reshape to VECTORIZED_LAYOUT.

        For the linear V (non-ASM, non-FP8) path, the V cache needs a
        permute+contiguous to convert from linear [hd, ps] to vectorized
        [ps//vs, hd, vs] layout. Doing this on the full KV cache pool is
        extremely expensive. This method gathers all referenced blocks
        (including duplicates) from the current prefill batch and writes the
        reshaped result into the caller-provided compact buffers.

        This also avoids the int32 offset overflow in aiter CK kernel when
        block_num * batch_stride_k > INT32_MAX (single-layer K cache > 2 GB).

        Args:
            kv_cache_base: Full pool — [block_num, 2, hk, ps, hd] (5D) or 2D flat.
            block_indices: int64 indices into kv_cache_base block dimension.
            k_compact_buf: Pre-allocated K buffer [num_gathered+1, hk, hd//vs, ps, vs].
                           Gathered data is written into buf[:num_gathered]; the trailing
                           row stays zero for CK speculative read safety.
            v_compact_buf: Pre-allocated V buffer [num_gathered+1, hk, ps//vs, hd, vs].

        Returns:
            (k_cache_5d, v_cache_5d) — the compact buffers with gathered data.
        """
        hk = self.head_num_kv
        ps = self.tokens_per_block
        hd = self.head_dim
        vs = 16 // kv_cache_base.element_size()

        num_gathered = block_indices.numel()

        if kv_cache_base.ndim >= 4:
            # 5D path: [block_num, 2, hk, ps, hd]
            k_4d = kv_cache_base.select(1, 0)  # [block_num, hk, ps, hd]
            v_4d = kv_cache_base.select(1, 1)  # [block_num, hk, ps, hd]
            k_used = k_4d.index_select(0, block_indices)  # [n, hk, ps, hd]
            v_used = v_4d.index_select(0, block_indices)  # [n, hk, ps, hd]
            k_compact_buf[:num_gathered] = k_used.view(
                num_gathered, hk, hd // vs, ps, vs
            )
            v_compact_buf[:num_gathered] = v_used.reshape(
                num_gathered, hk, hd, ps // vs, vs
            ).permute(0, 1, 3, 2, 4)
        else:
            # 2D flat buffer path
            block_num = kv_cache_base.shape[0]
            expected_elems = 2 * hk * ps * hd
            flat = kv_cache_base[:, :expected_elems].reshape(block_num, 2, hk, ps * hd)
            k_used = flat[:, 0, :, :].index_select(0, block_indices)
            v_used = flat[:, 1, :, :].index_select(0, block_indices)
            k_compact_buf[:num_gathered] = k_used.view(
                num_gathered, hk, hd // vs, ps, vs
            )
            v_compact_buf[:num_gathered] = v_used.view(
                num_gathered, hk, hd, ps // vs, vs
            ).permute(0, 1, 3, 2, 4)

        return k_compact_buf, v_compact_buf

    def _split_qkv_fp8(self, qkv_fp8):
        return split_qkv_fp8(qkv_fp8, self.head_num, self.head_num_kv, self.head_dim)

    def _split_raw_qkv(self, qkv, token_q_num, token_kv_num):
        return split_raw_qkv(
            qkv,
            self.head_num,
            self.head_num_kv,
            self.head_dim,
            token_q_num,
            token_kv_num,
        )

    def _forward_varlen(self, qkv, fmha_params):
        """Varlen path using flash_attn_varlen_func.

        Accepts either:
          - A packed QKV tensor (from qkv_proj): split into Q/K/V and reshape.
          - A tuple/list of (Q, K, V) tensors where Q is [tokens, H_q, D] and
            K/V may be 4D padded [B, H_kv, max_seqlen, D] (from C++ RoPE op).
            In that case, unpad K/V back to [total_tokens, H_kv, D].
        """
        if isinstance(qkv, (tuple, list)):
            query, key, value = qkv[0], qkv[1], qkv[2]
            # Ensure Q is 3D [tokens, heads, head_dim]
            if query.dim() == 2:
                query = query.view(-1, self.head_num, self.head_dim)
            # K/V from C++ FusedRopeKVCachePrefillOp are 4D padded
            # [B, H_kv, max_seqlen, D]. Unpad on device via vectorized gather to
            # avoid per-layer D2H sync and Python batch loop on the hot path.
            if key.dim() == 4 and value.dim() == 4:
                key, value = unpad_kv_vectorized(key, value, fmha_params.cu_seqlens_k)
            else:
                if key.dim() == 2:
                    key = key.view(-1, self.head_num_kv, self.head_dim)
                if value.dim() == 2:
                    value = value.view(-1, self.head_num_kv, self.head_dim)
        else:
            query, key, value = self._split_raw_qkv(
                qkv, fmha_params.token_q_num, fmha_params.token_kv_num
            )
        cu_seqlens_q = fmha_params.cu_seqlens_q
        cu_seqlens_k = fmha_params.cu_seqlens_k
        # Defensive: ensure cu_seqlens are on the same device as query
        if cu_seqlens_q.device != query.device:
            cu_seqlens_q = cu_seqlens_q.to(query.device, non_blocking=True)
        if cu_seqlens_k.device != query.device:
            cu_seqlens_k = cu_seqlens_k.to(query.device, non_blocking=True)
        res = aiter.flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            fmha_params.max_seqlen_q,
            fmha_params.max_seqlen_k,
            dropout_p=0.0,
            causal=self.is_causal,
        )
        return res.reshape(fmha_params.token_q_num, self.head_num * self.head_dim)

    def _forward_paged(self, q_tensor, kv_cache, fmha_params):
        """Paged prefill attention from paged KV cache using mha_batch_prefill_func.

        Supports BF16/FP16 Q or FP8 Q with FP8 KV cache (with descale).
        mha_batch_prefill_func handles mixed dtype via q_descale/k_descale/v_descale.
        """
        # Ensure Q is 3D [tokens, heads, head_dim] for mha_batch_prefill_func
        if q_tensor.dim() == 2:
            q_tensor = q_tensor.view(q_tensor.size(0), self.head_num, self.head_dim)

        # cu_seqlens are already created on GPU in FMHAParams.__init__
        cu_seqlens_q = fmha_params.cu_seqlens_q
        # Ensure cu_seqlens_q is on the same device as q_tensor
        if cu_seqlens_q.device != q_tensor.device:
            cu_seqlens_q = cu_seqlens_q.to(q_tensor.device, non_blocking=True)

        # FMHA-setup tensor is pre-computed once per prefill in FMHAParams.__init__,
        # so the per-layer hot path skips a kernel/alloc trio (prefix-zeros allocation
        # + cu_seqlens diff + add+to_int32). The cached tensor is bit-exact identical
        # to the per-layer recomputation.
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_k = fmha_params.prefill_seqlen_k_int32
        if seqlen_k.device != q_tensor.device:
            seqlen_k = seqlen_k.to(q_tensor.device, non_blocking=True)

        max_seqlen_q = fmha_params.max_seqlen_q
        max_seqlen_k = fmha_params.max_seqlen_k

        if self.linear_v and kv_cache.kv_cache_base.dtype not in (
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fn,
        ):
            block_table = fmha_params.compact_block_table
            k_cache, v_cache = self._gather_and_reshape_kv_compact(
                kv_cache.kv_cache_base,
                fmha_params.block_indices,
                fmha_params.k_compact_buf,
                fmha_params.v_compact_buf,
            )
        else:
            block_table = fmha_params.sanitized_block_table
            k_cache, v_cache = self._reshape_kv_cache_vectorized(kv_cache.kv_cache_base)

        softmax_scale = 1.0 / math.sqrt(self.head_dim)
        # kv_indptr must be all-zeros when kv_page_indices is empty (block_table
        # is used instead).  Previously cu_seqlens_q was passed here, causing
        # aiter to index into the empty kv_page_indices and trigger an
        # out-of-bounds assert on GPU.
        if (
            not hasattr(self, "_kv_indptr")
            or self._kv_indptr.shape[0] != batch_size + 1
        ):
            self._kv_indptr = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=cu_seqlens_q.device
            )
        kv_indptr = self._kv_indptr
        # Reuse cached empty tensor to avoid per-layer allocation
        if not hasattr(self, "_empty_kv_page_indices"):
            self._empty_kv_page_indices = torch.empty(
                0, dtype=torch.int32, device=cu_seqlens_q.device
            )
        kv_page_indices = self._empty_kv_page_indices

        # FP8 KV cache needs descale parameters for mha_batch_prefill_func
        q_descale = None
        k_descale = None
        v_descale = None
        if kv_cache.kv_cache_base.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn):
            # Reuse cached ones tensor to avoid per-layer allocation
            if not hasattr(self, "_fp8_descale"):
                self._fp8_descale = torch.ones(
                    1, dtype=torch.float32, device=cu_seqlens_q.device
                )
            q_descale = self._fp8_descale
            k_descale = self._fp8_descale
            v_descale = self._fp8_descale

        res = aiter.mha_batch_prefill_func(
            q_tensor,
            k_cache,
            v_cache,
            cu_seqlens_q,
            kv_indptr,
            kv_page_indices,
            max_seqlen_q,
            max_seqlen_k,
            causal=self.is_causal,
            block_table=block_table,
            seqlen_k=seqlen_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        return res.reshape(fmha_params.token_q_num, self.head_num * self.head_dim)

    def forward(self, qkv, kv_cache, fmha_params):
        q_tensor = qkv[0] if isinstance(qkv, (tuple, list)) else qkv

        # Paged path: only when kv_cache is a real paged cache object (has kv_cache_base).
        # When qkv is a tuple (Q, K_padded, V_padded), we always use the varlen unpad path
        # regardless of kv_cache presence — the caller provides K/V explicitly.
        # NOTE on head_dim=256: aiter.mha_batch_prefill_func supports head_dim in {64,128,256}
        # since aiter 0.1.13.dev4 (commit 9ed3e3490). No varlen fallback needed here.
        if kv_cache is not None and hasattr(kv_cache, "kv_cache_base"):
            return self._forward_paged(q_tensor, kv_cache, fmha_params)

        # FP8 non-paged path: C++ returns full qkv_buf_fp8 (Q+K+V concatenated in FP8).
        # Split into Q/K/V and use flash_attn_varlen_fp8_pertensor_func.
        # Only used when kv_cache is None (e.g., encoder-only models).
        if q_tensor.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn):
            query, key, value = self._split_qkv_fp8(q_tensor)
            # cu_seqlens are already on GPU from FMHAParams.__init__
            cu_seqlens_q = fmha_params.cu_seqlens_q
            cu_seqlens_k = fmha_params.cu_seqlens_k
            res = aiter.flash_attn_varlen_fp8_pertensor_func(
                query,
                key,
                value,
                None,
                None,
                None,
                cu_seqlens_q,
                cu_seqlens_k,
                fmha_params.max_seqlen_q,
                fmha_params.max_seqlen_k,
                causal=self.is_causal,
            )
            return res.reshape(fmha_params.token_q_num, self.head_num * self.head_dim)

        # Non-FP8 non-paged path (e.g., encoder-only BF16 models)
        return self._forward_varlen(qkv, fmha_params)


def _sanitize_and_pad_block_table(
    block_table: Optional[torch.Tensor],
    seqlen_k: Optional[torch.Tensor],
    tokens_per_block: int,
    max_seqlen_k: int,
    block_positions_cache: Optional[torch.Tensor] = None,
):
    """Shared helper: sanitize padding columns + pad for CK speculative prefetch.

    Only padding/speculative columns (beyond valid blocks per sequence) are
    filled with the last valid block id. Valid-mask entries are left untouched
    so that truly invalid block ids fail fast.

    Returns (sanitized_and_padded_block_table, updated_block_positions_cache).
    """
    if block_table is None:
        return None, block_positions_cache

    if seqlen_k is None or block_table.dim() != 2:
        return block_table, block_positions_cache

    if seqlen_k.device != block_table.device:
        seqlen_k = seqlen_k.to(block_table.device, non_blocking=True)

    max_blocks_per_seq = block_table.shape[1]
    if seqlen_k.numel() != block_table.shape[0]:
        return block_table, block_positions_cache

    # Sanitize: fill padding columns with last-valid-block-id
    if (
        block_positions_cache is None
        or block_positions_cache.numel() < max_blocks_per_seq
        or block_positions_cache.device != block_table.device
    ):
        block_positions_cache = torch.arange(
            max(max_blocks_per_seq, 1024),
            dtype=torch.int32,
            device=block_table.device,
        )

    valid_blocks = torch.div(
        seqlen_k + tokens_per_block - 1,
        tokens_per_block,
        rounding_mode="floor",
    ).to(torch.int32)
    positions = block_positions_cache[:max_blocks_per_seq].unsqueeze(0)
    valid_mask = positions < valid_blocks.unsqueeze(1)

    last_valid_col = (valid_blocks - 1).clamp(min=0).unsqueeze(1)
    last_valid_block_id = block_table.gather(1, last_valid_col.to(torch.int64))
    fill_value = last_valid_block_id.expand_as(block_table)
    block_table = torch.where(valid_mask, block_table, fill_value)

    # Pad: CK kernel speculatively prefetches V tiles beyond valid page entries.
    # Use kN0=128 (conservative upper bound for all head_dim configs).
    _CK_KN0 = 128
    extra_pages = (_CK_KN0 + tokens_per_block - 1) // tokens_per_block
    required_cols = (
        max_seqlen_k + tokens_per_block - 1
    ) // tokens_per_block + extra_pages
    if block_table.shape[1] < required_cols:
        pad_cols = required_cols - block_table.shape[1]
        last_col = block_table[:, -1:].expand(-1, pad_cols)
        block_table = torch.cat([block_table, last_col], dim=1)

    return block_table, block_positions_cache


def _infer_cuda_graph_device(
    attn_inputs: PyAttentionInputs,
    fmha_params: FMHAParams,
    fallback_tensor: Optional[torch.Tensor],
) -> torch.device:
    candidates = [
        getattr(attn_inputs, "input_lengths_device", None),
        getattr(attn_inputs, "prefix_lengths_device", None),
        getattr(attn_inputs, "decode_cu_seqlens_device", None),
        getattr(attn_inputs, "sequence_lengths_plus_1_device", None),
        getattr(attn_inputs, "kv_cache_kernel_block_id_device", None),
        getattr(attn_inputs, "kv_cache_block_id_device", None),
        getattr(fmha_params, "cu_seqlens_q", None),
        getattr(fmha_params, "cu_seqlens_k", None),
        fallback_tensor,
    ]
    for tensor in candidates:
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            return tensor.device
    raise ValueError(
        "Failed to infer CUDA/HIP graph device from attn_inputs/fmha_params tensors"
    )


class AiterPrefillAttnOpPaged:
    """Paged prefill attention"""

    def __init__(self, attn_configs: AttentionConfigs):
        self.head_num = attn_configs.head_num
        self.head_dim = attn_configs.size_per_head
        self.head_num_kv = attn_configs.kv_head_num
        self.tokens_per_block = attn_configs.kernel_tokens_per_block
        self.enable_cuda_graph = False
        self.cuda_graph_prepared = False
        self.graph_device: Optional[torch.device] = None
        self.seqlen_k_buf: Optional[torch.Tensor] = None
        self.kv_indptr_buf: Optional[torch.Tensor] = None
        self.kv_page_indices_buf: Optional[torch.Tensor] = None
        self.descale_buf: Optional[torch.Tensor] = None
        self.sanitized_bt_buf: Optional[torch.Tensor] = None
        self._block_positions: Optional[torch.Tensor] = None

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        has_prefix = (
            attn_inputs.prefix_lengths is not None
            and attn_inputs.prefix_lengths.numel() > 0
            and attn_inputs.prefix_lengths.max().item() > 0
        )
        return has_prefix

    def prepare(self, attn_inputs: PyAttentionInputs):
        fmha_params = FMHAParams(
            attn_inputs=attn_inputs,
            is_prefill=True,
        )
        self.enable_cuda_graph = bool(getattr(attn_inputs, "is_cuda_graph", False))
        self.cuda_graph_prepared = False
        if self.enable_cuda_graph:
            self.prepare_cuda_graph(fmha_params, attn_inputs)
        return fmha_params

    def prepare_cuda_graph(
        self, fmha_params: FMHAParams, attn_inputs: PyAttentionInputs
    ) -> None:
        graph_block_table = getattr(
            attn_inputs, "kv_cache_kernel_block_id_device", None
        )
        if graph_block_table is None:
            graph_block_table = getattr(attn_inputs, "kv_cache_block_id_device", None)
        self.graph_device = _infer_cuda_graph_device(
            attn_inputs, fmha_params, graph_block_table
        )
        fmha_params.cu_seqlens_q = fmha_params.cu_seqlens_q.to(
            device=self.graph_device, dtype=torch.int32
        )
        fmha_params.cu_seqlens_k = fmha_params.cu_seqlens_k.to(
            device=self.graph_device, dtype=torch.int32
        )
        fmha_params.kv_cache_block_id_device = fmha_params.kv_cache_block_id_device.to(
            device=self.graph_device, dtype=torch.int32
        )
        batch_size = fmha_params.cu_seqlens_q.shape[0] - 1
        bt = fmha_params.kv_cache_block_id_device
        extra_pages = (128 + self.tokens_per_block - 1) // self.tokens_per_block
        required_shape = (batch_size, bt.shape[1] + extra_pages)
        buffer = self.sanitized_bt_buf
        if buffer is not None and (
            buffer.shape != required_shape or buffer.device != self.graph_device
        ):
            raise ValueError("Aiter graph buffer changed; recapture required")
        if self.seqlen_k_buf is None:
            self.seqlen_k_buf = torch.empty(
                max(1, batch_size), dtype=torch.int32, device=self.graph_device
            )
        elif self.seqlen_k_buf.shape[0] < batch_size:
            raise ValueError(
                "Aiter paged-prefill CUDA graph replay exceeds the captured "
                f"seqlen_k capacity: capture={self.seqlen_k_buf.shape[0]}, "
                f"replay={batch_size}"
            )
        if self.kv_indptr_buf is None:
            self.kv_indptr_buf = torch.zeros(
                max(1, batch_size + 1), dtype=torch.int32, device=self.graph_device
            )
        elif self.kv_indptr_buf.shape[0] < batch_size + 1:
            raise ValueError(
                "Aiter paged-prefill CUDA graph replay exceeds the captured "
                f"kv_indptr capacity: capture={self.kv_indptr_buf.shape[0]}, "
                f"replay={batch_size + 1}"
            )
        if self.kv_page_indices_buf is None:
            self.kv_page_indices_buf = torch.zeros(
                1, dtype=torch.int32, device=self.graph_device
            )
        if self.descale_buf is None:
            self.descale_buf = torch.ones(
                1, dtype=torch.float32, device=self.graph_device
            )
        if self.sanitized_bt_buf is None:
            self.sanitized_bt_buf = torch.zeros(
                required_shape, dtype=torch.int32, device=self.graph_device
            )
        self.cuda_graph_prepared = True

    def forward(self, qkv, kv_cache, fmha_params) -> torch.Tensor:
        # NOTE: This is a *prefill*-stage operator (handles prefix-cache prefill).
        # The graph_ready branches below are interface-compatible scaffolding for
        # potential future CUDA-graph-captured prefill; in production, CUDA graph
        # capture only happens in the decode stage (AiterDecodeAttnOp), so the
        # graph_ready path here is never triggered and does not require dedicated
        # regression tests.
        q_tensor = qkv[0][: fmha_params.token_q_num]
        device = q_tensor.device

        key_cache = kv_cache.kv_cache_base.select(1, 0)
        value_cache = kv_cache.kv_cache_base.select(1, 1)

        x = 16 // key_cache.element_size()
        kv_sizes = key_cache.shape
        key_cache = key_cache.view(
            kv_sizes[0], kv_sizes[1], kv_sizes[3] // x, kv_sizes[2], x
        )
        value_cache = value_cache.view(
            kv_sizes[0], kv_sizes[1], kv_sizes[2] // x, kv_sizes[3], x
        )

        graph_ready = self.enable_cuda_graph and self.cuda_graph_prepared
        if graph_ready:
            cu_seqlens_q = fmha_params.cu_seqlens_q
            cu_seqlens_k = fmha_params.cu_seqlens_k
        else:
            cu_seqlens_q = fmha_params.cu_seqlens_q.to(device)
            cu_seqlens_k = fmha_params.cu_seqlens_k.to(device)
        batch_size = cu_seqlens_q.shape[0] - 1

        if graph_ready:
            torch.sub(cu_seqlens_k[1:], cu_seqlens_k[:-1], out=self.seqlen_k_buf)
            seqlen_k = self.seqlen_k_buf
        else:
            seqlen_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int32)

        if graph_ready:
            block_table = fmha_params.kv_cache_block_id_device
        else:
            block_table = fmha_params.kv_cache_block_id_device.to(
                dtype=torch.int32, device=device
            )

        max_seqlen_q = fmha_params.max_seqlen_q
        max_seqlen_k = fmha_params.max_seqlen_k

        # Apply sanitize + pad to prevent CK speculative prefetch OOB.
        sanitized_bt, self._block_positions = _sanitize_and_pad_block_table(
            block_table,
            seqlen_k,
            self.tokens_per_block,
            max_seqlen_k,
            self._block_positions,
        )
        if graph_ready:
            # CUDA graph replay requires stable tensor addresses. Copy the
            # sanitized result into the pre-allocated fixed-address buffer.
            cols = sanitized_bt.shape[1]
            self.sanitized_bt_buf[:, :cols] = sanitized_bt
            block_table = self.sanitized_bt_buf[:, :cols]
        else:
            block_table = sanitized_bt

        if graph_ready:
            self.kv_indptr_buf.zero_()
            kv_indptr = self.kv_indptr_buf
            kv_page_indices = self.kv_page_indices_buf
        else:
            kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
            kv_page_indices = torch.zeros(1, dtype=torch.int32, device=device)

        q_descale = None
        k_descale = None
        v_descale = None
        if key_cache.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn):
            if graph_ready:
                q_descale = self.descale_buf
                k_descale = self.descale_buf
                v_descale = self.descale_buf
            else:
                q_descale = torch.ones(1, dtype=torch.float32, device=device)
                k_descale = torch.ones(1, dtype=torch.float32, device=device)
                v_descale = torch.ones(1, dtype=torch.float32, device=device)

        res = aiter.mha_batch_prefill_func(
            q_tensor,
            key_cache,
            value_cache,
            cu_seqlens_q,
            kv_indptr,
            kv_page_indices,
            max_seqlen_q,
            max_seqlen_k,
            causal=True,
            block_table=block_table,
            seqlen_k=seqlen_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )

        token_num = fmha_params.token_q_num
        return res.reshape(token_num, self.head_num * self.head_dim)


def _run_triton_paged_attention(
    query: torch.Tensor,
    paged_kv_cache: torch.Tensor,
    kv_scale_base,
    num_seqs: int,
    query_length: int,
    seq_lens: torch.Tensor,
    block_tables_id_device: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    context_partition_size: int,
    *,
    linear_v: bool,
    kv_scale_buf: Optional[torch.Tensor] = None,
    workspace: Optional[dict] = None,
) -> torch.Tensor:
    key_cache = paged_kv_cache.select(1, 0)
    value_cache = paged_kv_cache.select(1, 1)

    x = 16 // key_cache.element_size()
    kv_sizes = key_cache.shape
    _validate_v_geometry(kv_sizes[3], kv_sizes[2], x)
    key_cache = key_cache.view(
        kv_sizes[0], kv_sizes[1], kv_sizes[3] // x, kv_sizes[2], x
    )
    value_cache = value_cache.view(
        (kv_sizes[0], kv_sizes[1], kv_sizes[3], kv_sizes[2])
        if linear_v
        else (kv_sizes[0], kv_sizes[1], kv_sizes[2] // x, kv_sizes[3], x)
    )

    has_kv_scale_base = kv_scale_base is not None and (
        not isinstance(kv_scale_base, torch.Tensor) or kv_scale_base.numel() > 0
    )
    key_scale, value_scale = None, None
    query_is_fp8 = query.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn)
    if has_kv_scale_base or query_is_fp8:
        if kv_scale_buf is None:
            raise ValueError(
                "kv_scale_buf is required for Triton paged attention "
                "when KV or query scales are needed; "
                "ensure FMHAParams was created with alloc_scale=True"
            )
        if kv_scale_buf.dtype != torch.float32:
            raise ValueError(f"kv_scale_buf must be float32, got {kv_scale_buf.dtype}")
        if kv_scale_buf.device != query.device:
            raise ValueError(
                f"kv_scale_buf must be on query device {query.device}, "
                f"got {kv_scale_buf.device}"
            )
        if kv_scale_buf.numel() == 0:
            raise ValueError("kv_scale_buf must not be empty")
        if has_kv_scale_base:
            key_scale = kv_scale_buf
            value_scale = kv_scale_buf

    head_size = query.shape[2]

    query_dtype = query.dtype
    compute_type = (
        torch.bfloat16
        if query_dtype
        not in (
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fn,
            torch.bfloat16,
            torch.float16,
        )
        else query_dtype
    )

    softmax_scale = 1.0 / (head_size**0.5)
    max_context_partition_num = (
        max_seq_len + context_partition_size - 1
    ) // context_partition_size

    if workspace is None:
        num_query_heads = query.shape[1]
        query_group_size = num_query_heads // num_kv_heads
        output_dtype = (
            torch.bfloat16
            if query_dtype
            in (
                torch.float8_e4m3fnuz,
                torch.float8_e4m3fn,
            )
            else query_dtype
        )
        equivalent_query_group_size = query_length * query_group_size
        output_shape = (num_seqs * query_length, num_query_heads, head_size)
        workspace_shape = (
            num_seqs,
            num_kv_heads,
            max_context_partition_num,
            equivalent_query_group_size,
        )
        temporary_shape = (*workspace_shape, head_size)
        output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
        exp_sums = torch.empty(
            workspace_shape, dtype=torch.float32, device=query.device
        )
        max_logits = torch.empty(
            workspace_shape, dtype=torch.float32, device=query.device
        )
        temporary_output = torch.empty(
            temporary_shape, dtype=output_dtype, device=query.device
        )
    else:
        output = workspace["output"]
        exp_sums = workspace["exp_sums"]
        max_logits = workspace["max_logits"]
        temporary_output = workspace["temporary_output"]

    block_tables = block_tables_id_device
    query_scale = kv_scale_buf if query_is_fp8 else None

    torch.ops.aiter.pa_decode_gluon(
        output,
        query,
        key_cache,
        value_cache,
        seq_lens,
        block_tables,
        softmax_scale,
        query_length,
        max_context_partition_num,
        context_partition_size,
        compute_type,
        query_scale,
        key_scale,
        value_scale,
        exp_sums=exp_sums,
        max_logits=max_logits,
        temporary_output=temporary_output,
        alibi_slopes=None,
        sinks=None,
        sliding_window=-1,
        ps=False,
    )
    return output


class AiterPrefillAttnOpTriton:
    def __init__(
        self,
        attn_configs: AttentionConfigs,
        *,
        linear_v: bool = False,
        use_unified_attention: bool = False,
    ):
        self.head_num = attn_configs.head_num
        self.head_dim = attn_configs.size_per_head
        self.head_num_kv = attn_configs.kv_head_num
        self.context_partition_size = 256
        self.alloc_scale = attn_configs.kv_cache_dtype == KvCacheDataType.FP8
        self.enable_cuda_graph = False
        self.linear_v = linear_v
        self.use_unified_attention = use_unified_attention

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        has_prefix = (
            attn_inputs.prefix_lengths is not None
            and attn_inputs.prefix_lengths.numel() > 0
            and attn_inputs.prefix_lengths.max().item() > 0
        )
        return has_prefix

    def prepare(self, attn_inputs: PyAttentionInputs):
        self.enable_cuda_graph = bool(getattr(attn_inputs, "is_cuda_graph", False))
        fmha_params = FMHAParams(
            attn_inputs=attn_inputs,
            is_prefill=True,
            alloc_scale=self.alloc_scale,
        )

        if self.enable_cuda_graph or self.use_unified_attention:
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if block_table is None:
                block_table = getattr(attn_inputs, "kv_cache_block_id_device", None)
            graph_device = _infer_cuda_graph_device(
                attn_inputs, fmha_params, block_table
            )
            fmha_params.graph_device = graph_device

            self._allocate_graph_workspace(
                fmha_params,
                fmha_params.cu_seqlens_q.shape[0] - 1,
                fmha_params.max_seqlen_q,
                fmha_params.max_seqlen_k,
                get_scalar_type(attn_inputs.dtype),
                fmha_params.graph_device,
            )
            if self.enable_cuda_graph:
                self.prepare_cuda_graph(fmha_params, attn_inputs)
        else:
            fmha_params.compact_indices = self._calc_compact_indices(fmha_params)

        return fmha_params

    def _graph_output_dtype(self, dtype: torch.dtype) -> torch.dtype:
        return (
            torch.bfloat16
            if dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn)
            else dtype
        )

    def _allocate_graph_workspace(
        self,
        fmha_params: FMHAParams,
        num_seqs: int,
        query_length: int,
        max_seq_len: int,
        attn_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        output_dtype = self._graph_output_dtype(attn_dtype)
        fmha_params.graph_query_length = query_length
        fmha_params.graph_token_q_capacity = fmha_params.token_q_num
        if self.use_unified_attention:
            # unified_attention consumes packed Q and reads all K/V from the
            # paged cache. The graph bucket (including its sentinel request)
            # keeps this output shape and address stable across replay.
            fmha_params.attention_output = torch.empty(
                (fmha_params.token_q_num, self.head_num, self.head_dim),
                dtype=output_dtype,
                device=device,
            )
            return

        query_group_size = self.head_num // self.head_num_kv
        max_context_partition_num = (
            max_seq_len + self.context_partition_size - 1
        ) // self.context_partition_size
        equivalent_query_group_size = query_length * query_group_size
        output_shape = (num_seqs * query_length, self.head_num, self.head_dim)
        compact_output_shape = (fmha_params.token_q_num, self.head_num, self.head_dim)
        workspace_shape = (
            num_seqs,
            self.head_num_kv,
            max_context_partition_num,
            equivalent_query_group_size,
        )
        temporary_shape = (*workspace_shape, self.head_dim)

        # Both the RoPE padding kernel and pa_decode_gluon capture query_length
        # as a host scalar. FusedRopeKVCacheOp.prepare_in_place rebuilds replay
        # padding offsets against this stride, so shorter live queries keep the
        # same padded row layout.
        fmha_params.graph_query_length = query_length
        fmha_params.graph_token_q_capacity = fmha_params.token_q_num
        fmha_params.graph_max_seqlen_k = (
            max_context_partition_num * self.context_partition_size
        )
        fmha_params.attention_output = torch.empty(
            output_shape, dtype=output_dtype, device=device
        )
        fmha_params.compact_output = torch.empty(
            compact_output_shape, dtype=output_dtype, device=device
        )
        fmha_params.exp_sums = torch.empty(
            workspace_shape, dtype=torch.float32, device=device
        )
        fmha_params.max_logits = torch.empty(
            workspace_shape, dtype=torch.float32, device=device
        )
        fmha_params.temporary_output = torch.empty(
            temporary_shape, dtype=output_dtype, device=device
        )
        fmha_params.compact_indices = torch.full(
            (fmha_params.token_q_num,), 0, dtype=torch.int32, device=device
        )

    def _calc_compact_indices(self, fmha_params: FMHAParams):
        cu_seqlens_q = fmha_params.cu_seqlens_q
        query_stride = (
            getattr(fmha_params, "graph_query_length", 0) or fmha_params.max_seqlen_q
        )
        device = cu_seqlens_q.device

        num_seqs = cu_seqlens_q.shape[0] - 1
        q_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]

        seq_ids = torch.repeat_interleave(
            torch.arange(num_seqs, device=device),
            q_lens,
            output_size=fmha_params.token_q_num,
        )
        within_seq_pos = (
            torch.arange(fmha_params.token_q_num, device=device) - cu_seqlens_q[seq_ids]
        )
        return (
            seq_ids * query_stride + (query_stride - q_lens[seq_ids]) + within_seq_pos
        )

    def prepare_cuda_graph(
        self, fmha_params: FMHAParams, attn_inputs: PyAttentionInputs
    ) -> None:
        if self.use_unified_attention:
            return
        compact_indices = self._calc_compact_indices(fmha_params)
        fmha_params.compact_indices.fill_(0)
        fmha_params.compact_indices[: compact_indices.shape[0]].copy_(
            compact_indices, non_blocking=True
        )

    def forward(self, qkv, kv_cache, fmha_params) -> torch.Tensor:
        block_tables_id_device = fmha_params.kv_cache_block_id_device
        num_seqs = (
            block_tables_id_device.shape[0] if block_tables_id_device is not None else 1
        )
        query = qkv[0]

        max_q_len = fmha_params.max_seqlen_q
        token_num = query.shape[0]
        real_token_num = fmha_params.token_q_num
        seq_lens = fmha_params.prefill_seqlen_k_int32

        if self.use_unified_attention:
            if self.linear_v:
                raise ValueError(
                    "generation-prefill Triton PA requires the shuffled ASM KV layout; "
                    "enable USE_ASM_PA together with USE_TRITON_PA"
                )
            from aiter.ops.triton.attention.unified_attention import unified_attention

            key_cache = kv_cache.kv_cache_base.select(1, 0)
            value_cache = kv_cache.kv_cache_base.select(1, 1)
            x = 16 // key_cache.element_size()
            kv_sizes = key_cache.shape
            key_cache = key_cache.view(
                kv_sizes[0], kv_sizes[1], kv_sizes[3] // x, kv_sizes[2], x
            )
            value_cache = value_cache.view(
                kv_sizes[0], kv_sizes[1], kv_sizes[2] // x, kv_sizes[3], x
            )
            output = fmha_params.attention_output
            return unified_attention(
                q=query,
                k=key_cache,
                v=value_cache,
                out=output,
                cu_seqlens_q=fmha_params.cu_seqlens_q,
                max_seqlen_q=fmha_params.max_seqlen_q,
                seqused_k=seq_lens,
                max_seqlen_k=fmha_params.max_seqlen_k,
                softmax_scale=1.0 / math.sqrt(self.head_dim),
                causal=True,
                window_size=(-1, -1),
                block_table=block_tables_id_device,
                softcap=0.0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                shuffled_kv_cache=True,
            ).reshape(fmha_params.token_q_num, -1)

        workspace = None
        if self.enable_cuda_graph:
            workspace = {
                "output": fmha_params.attention_output,
                "exp_sums": fmha_params.exp_sums,
                "max_logits": fmha_params.max_logits,
                "temporary_output": fmha_params.temporary_output,
            }

        output = _run_triton_paged_attention(
            query,
            kv_cache.kv_cache_base,
            kv_cache.kv_scale_base,
            num_seqs,
            max_q_len,
            seq_lens,
            block_tables_id_device,
            fmha_params.max_seqlen_k,
            self.head_num_kv,
            self.context_partition_size,
            linear_v=self.linear_v,
            kv_scale_buf=fmha_params.kv_scale,
            workspace=workspace,
        )

        if self.enable_cuda_graph:
            torch.index_select(
                output, 0, fmha_params.compact_indices, out=fmha_params.compact_output
            )
            return fmha_params.compact_output
        else:
            if token_num != real_token_num:
                output = output[fmha_params.compact_indices]
            return output.view(real_token_num, -1)


class AiterDecodeAttnOpBase:
    """Base class for Aiter decode attention operations."""

    def __init__(self, attn_configs: AttentionConfigs):
        self.head_num = attn_configs.head_num
        self.head_dim = attn_configs.size_per_head
        self.head_num_kv = attn_configs.kv_head_num
        self.tokens_per_block = attn_configs.kernel_tokens_per_block
        self.max_seq_len = attn_configs.max_seq_len
        self.alloc_scale = True
        # Updated per-request in prepare(); keep default false to avoid stale state
        # before first input is prepared.
        self.enable_cuda_graph = False
        # Pre-allocated output tensor for CUDA graph capture/replay stability.
        # Allocated once in prepare() when enable_cuda_graph is True, then reused
        # in every forward() call so that graph replay always writes to the same
        # device address captured during graph recording.
        self._graph_output: Optional[torch.Tensor] = None
        self._default_scale: Optional[torch.Tensor] = None

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        return True

    def prepare(self, attn_inputs: PyAttentionInputs):
        self.enable_cuda_graph = attn_inputs.is_cuda_graph
        if not self.enable_cuda_graph:
            self._graph_output = None
        # Create decode parameters using pure Python implementation
        fmha_params = FMHAParams(
            attn_inputs=attn_inputs,
            is_prefill=False,
            enable_cuda_graph=self.enable_cuda_graph,
            graph_max_seq_len=self.max_seq_len,
            alloc_scale=self.alloc_scale,
        )
        fmha_params.max_seqlen_k = fmha_params.max_seq_len

        return fmha_params

    def _get_output(self, query: torch.Tensor) -> torch.Tensor:
        """Return a pre-allocated output tensor when running under CUDA graph,
        or a freshly allocated one otherwise.

        On the first call under graph mode the tensor is lazily allocated so
        that dtype/device are derived from the actual query tensor.  Subsequent
        calls reuse the same storage so that graph replay always writes to the
        address captured during recording."""
        if self.enable_cuda_graph:
            if self._graph_output is None or self._graph_output.shape != query.shape:
                self._graph_output = torch.empty_like(query)
            return self._graph_output
        return torch.empty_like(query)

    def reshape_kv_cache(self, paged_kv_cache):
        return common.reshape_paged_kv_cache(
            paged_kv_cache, self.head_num_kv, self.tokens_per_block, self.head_dim
        )


class AiterDecodeAttnOpAsm(AiterDecodeAttnOpBase):
    """Aiter decode attention operation using ASM paged attention."""

    def __init__(self, attn_configs: AttentionConfigs):
        super().__init__(attn_configs)
        self.alloc_scale = False

    def forward(
        self, query: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_params
    ) -> torch.Tensor:
        seq_lens = fmha_params.seq_lens

        paged_kv_cache = self.reshape_kv_cache(kv_cache.kv_cache_base)
        key_cache, value_cache = paged_kv_cache.unbind(1)
        # The 4D shape is only the packed allocation's metadata: ROCm writes
        # K as [heads, head_dim/x, page, x] and V as [heads, page/x, head_dim, x].
        # Expose both physical layouts to ASM PA without moving their bytes.
        if key_cache.ndim == 4:
            vector_width = 16 // key_cache.element_size()
            if key_cache.shape[2:] != (self.tokens_per_block, self.head_dim):
                raise ValueError(
                    f"unexpected ASM PA key cache shape: {key_cache.shape}"
                )
            if value_cache.shape != key_cache.shape:
                raise ValueError(
                    f"unexpected ASM PA value cache shape: {value_cache.shape}"
                )
            key_cache = key_cache.view(
                key_cache.shape[0],
                key_cache.shape[1],
                self.head_dim // vector_width,
                self.tokens_per_block,
                vector_width,
            )
            value_cache = value_cache.view(
                value_cache.shape[0],
                value_cache.shape[1],
                self.tokens_per_block // vector_width,
                self.head_dim,
                vector_width,
            )
        block_tables_id_device = fmha_params.kv_cache_block_id_device
        max_num_blocks = block_tables_id_device.shape[1]
        K_QScale = None
        V_QScale = None
        if key_cache.dtype in (
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fn,
        ) and value_cache.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn):
            K_QScale = kv_cache.kv_scale_base.select(1, 0)
            V_QScale = kv_cache.kv_scale_base.select(1, 1)
        out_ = self._get_output(query)
        output = aiter.pa_fwd_asm(
            query,  # [num_seqs, num_heads, head_size]
            key_cache,  # physical [blocks, kv_heads, head_dim/x, page, x]
            value_cache,  # physical [blocks, kv_heads, page/x, head_dim, x]
            block_tables_id_device,
            seq_lens,
            max_num_blocks,
            1,
            K_QScale,
            V_QScale,
            out_,
            None,
            0,
        )
        output_reshaped = output.view(output.shape[0], -1)
        return output_reshaped


class AiterDecodeAttnOpNonAsm(AiterDecodeAttnOpBase):
    """Aiter decode attention operation using non-ASM paged attention."""

    def __init__(self, attn_configs: AttentionConfigs):
        super().__init__(attn_configs)
        # Non-ASM fallback scale is only needed for non-FP8 KV cache:
        # - FP8 KV cache use kv_cache.kv_scale_base directly.
        # - non-FP8 KV cache: pass a pre-allocated unit scale (1.0) as fallback.
        self.alloc_scale = attn_configs.kv_cache_dtype != KvCacheDataType.FP8
        # Per-instance so TP ranks on different devices don't share a tensor
        # pinned to the first caller's device.
        self._default_scale: Optional[torch.Tensor] = None

    def _get_default_scale(self, query: torch.Tensor) -> torch.Tensor:
        if self._default_scale is None:
            # paged_attention_rocm requires k_scale / v_scale in float32
            # (matches K_QScale / V_QScale dtype from kv_scale_base).
            self._default_scale = torch.tensor(
                1.0, device=query.device, dtype=torch.float32
            )
        return self._default_scale

    def forward(
        self, query: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_params
    ) -> torch.Tensor:
        seq_lens = fmha_params.seq_lens
        paged_kv_cache = self.reshape_kv_cache(kv_cache.kv_cache_base)
        key_cache, value_cache = paged_kv_cache.unbind(1)

        K_QScale = None
        V_QScale = None
        using_fp8_kvcache = False
        if key_cache.dtype in (
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fn,
        ) and value_cache.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn):
            K_QScale = kv_cache.kv_scale_base.select(1, 0)
            V_QScale = kv_cache.kv_scale_base.select(1, 1)
            using_fp8_kvcache = True

        block_tables_id_device = fmha_params.kv_cache_block_id_device

        max_seq_len = fmha_params.max_seq_len
        scale = 1.0 / (self.head_dim**0.5)
        alibi_slopes = None
        num_kv_heads = self.head_num_kv
        num_seqs, num_heads, head_size = query.shape
        block_size = value_cache.shape[2]
        output = self._get_output(query).view((num_seqs, num_heads, head_size))
        use_512_partition = (
            max_seq_len <= 16384 and (not using_fp8_kvcache) and head_size <= 128
        )
        _PARTITION_SIZE_ROCM = 512 if use_512_partition else 256
        if _PARTITION_SIZE_ROCM % block_size:
            raise ValueError(
                f"page={block_size} must divide the non-ASM decode partition "
                f"{_PARTITION_SIZE_ROCM}; enable --use_triton_pa 1"
            )
        max_num_partitions = (
            max_seq_len + _PARTITION_SIZE_ROCM - 1
        ) // _PARTITION_SIZE_ROCM
        if use_512_partition:
            x = 16 // key_cache.element_size()
            grp_size = num_heads // num_kv_heads
            kv_sizes = value_cache.shape
            exp_sums = torch.empty(
                size=(num_seqs, num_kv_heads, max_num_partitions, grp_size),
                dtype=torch.float32,
                device=output.device,
            )
            max_logits = torch.empty_like(exp_sums)
            # init tmp_output
            tmp_output = torch.empty(
                size=(num_seqs, num_kv_heads, max_num_partitions, grp_size, head_size),
                dtype=output.dtype,
                device=output.device,
            )
            query = query.view((num_seqs, num_heads, head_size))
            key_cache = key_cache.view(
                (kv_sizes[0], kv_sizes[1], kv_sizes[3] // x, kv_sizes[2], x)
            )
            value_cache = value_cache.view(
                (kv_sizes[0], kv_sizes[1], kv_sizes[3], kv_sizes[2])
            )
            paged_attention_atrex(
                output,
                exp_sums,
                max_logits,
                tmp_output,
                query,
                key_cache,
                value_cache,
                seq_lens,
                block_tables_id_device,
                scale,
                max_seq_len,
                alibi_slopes,
            )
        else:
            # output already allocated above via _get_output(query); reuse it here.
            # init tmp_output
            tmp_output = torch.empty(
                size=(num_seqs, num_heads, max_num_partitions, head_size),
                dtype=output.dtype,
                device=output.device,
            )

            # init exp_sums
            exp_sums = torch.empty(
                size=(num_seqs, num_heads, max_num_partitions),
                dtype=torch.float32,
                device=output.device,
            )
            fp8_out_scale = None
            cpa_fp8_out = False
            # init max_logits
            max_logits = torch.ones_like(exp_sums)

            kv_cache_dtype = "fp8" if using_fp8_kvcache else "auto"
            default_scale = self._get_default_scale(query)
            k_scale = K_QScale if kv_cache and K_QScale is not None else default_scale
            v_scale = V_QScale if kv_cache and V_QScale is not None else default_scale
            aiter.paged_attention_rocm(
                output,
                exp_sums,
                max_logits,
                tmp_output,
                query,
                key_cache,
                value_cache,
                num_kv_heads,
                float(scale),
                block_tables_id_device,
                seq_lens,
                block_size,
                max_seq_len,
                alibi_slopes,
                kv_cache_dtype,  # kv_cache_dtype
                k_scale,
                v_scale,
                fp8_out_scale if cpa_fp8_out else None,
                _PARTITION_SIZE_ROCM,
            )

        output_reshaped = output.view(output.shape[0], -1)
        return output_reshaped


class AiterDecodeAttnOpTriton(AiterDecodeAttnOpBase):

    def __init__(self, attn_configs: AttentionConfigs, *, linear_v: bool):
        super().__init__(attn_configs)
        self.alloc_scale = attn_configs.kv_cache_dtype == KvCacheDataType.FP8
        self.context_partition_size = 256
        self.linear_v = linear_v

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        return True

    def forward(
        self, query: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_params
    ) -> torch.Tensor:
        num_seqs = query.shape[0]
        paged_kv_cache = self.reshape_kv_cache(kv_cache.kv_cache_base)
        output = _run_triton_paged_attention(
            query,
            paged_kv_cache,
            kv_cache.kv_scale_base,
            num_seqs,
            1,
            fmha_params.seq_lens,
            fmha_params.kv_cache_block_id_device,
            fmha_params.max_seq_len,
            self.head_num_kv,
            self.context_partition_size,
            kv_scale_buf=fmha_params.kv_scale,
            linear_v=self.linear_v,
        )
        return output.view(num_seqs, -1)


class AiterPrefillImplAsm(FMHAImplBase):
    """Aiter prefill attention implementation using ASM."""

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        # Create implementations
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = AiterPrefillAttnOp(attn_configs)
        self.rope_kvcache_impl = FusedRopeKVCachePrefillOpAsm(attn_configs)
        self.rope_kvcache_impl.use_paged_fmha = True

        # Store input info
        self.attn_inputs = attn_inputs

        # Create params
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return _is_mrope_interleaved_supported(attn_configs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        if kv_cache is None:
            # Embedding models still need positional encoding even without a KV cache.
            if self.need_rope_kv_cache:
                fmha_input = self.rope_kvcache_impl.forward(
                    qkv, kv_cache, self.rope_params
                )
            else:
                fmha_input = qkv
            return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)

        # Apply RoPE and KV Cache processing
        if self.need_rope_kv_cache:
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Execute FMHA forward
        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)


class AiterPrefillImplNonAsm(FMHAImplBase):
    """Aiter prefill attention implementation using non-ASM."""

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        # Create implementations
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = AiterPrefillAttnOp(attn_configs, linear_v=True)
        self.rope_kvcache_impl = FusedRopeKVCachePrefillOpNonAsm(attn_configs)
        self.rope_kvcache_impl.use_paged_fmha = True

        # Store input info
        self.attn_inputs = attn_inputs

        # Create params
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return _is_mrope_interleaved_supported(attn_configs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        if kv_cache is None:
            # Embedding models still need positional encoding even without a KV cache.
            if self.need_rope_kv_cache:
                fmha_input = self.rope_kvcache_impl.forward(
                    qkv, kv_cache, self.rope_params
                )
            else:
                fmha_input = qkv
            return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)

        # Apply RoPE and KV Cache processing
        if self.need_rope_kv_cache:
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Execute FMHA forward
        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)


class AiterPrefillAttnOpVerify:
    """Fixed-geometry single-launch paged attention for DSpARK verify rows.

    The workspace is constructed while the FMHA implementation is prepared,
    before graph capture.  Its forward only consumes capture-stable tensors.
    """

    def __init__(self, attn_configs: AttentionConfigs):
        self.enable_cuda_graph = False
        self.tokens_per_block = attn_configs.kernel_tokens_per_block
        self.workspace = None

    def prepare(self, attn_inputs: PyAttentionInputs):
        self.enable_cuda_graph = bool(getattr(attn_inputs, "is_cuda_graph", False))
        fmha_params = FMHAParams(attn_inputs=attn_inputs, is_prefill=True)
        batch_size = int(attn_inputs.input_lengths.numel())
        query_length = int(attn_inputs.input_lengths.max().item())
        block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
        if not isinstance(block_table, torch.Tensor) or not block_table.is_cuda:
            raise ValueError(
                "verify attention requires a CUDA/HIP block table at prepare"
            )
        verify_api = _get_verify_attention_api()
        if verify_api is None:
            raise ValueError(
                "verify attention backend requires triton.experimental.gluon; "
                "the pinned triton wheel does not provide it"
            )
        _, _, workspace_cls = verify_api
        self.workspace = workspace_cls(batch_size, query_length, block_table.device)
        # These are graph capacities, not the 4K kernel tuning point.  Replay
        # metadata refresh uses them to reject a length that cannot be addressed
        # by this capture's original page table.
        fmha_params.graph_query_length = query_length
        fmha_params.graph_token_q_capacity = batch_size * query_length
        fmha_params.graph_max_seqlen_k = (
            int(block_table.shape[1]) * self.tokens_per_block
        )
        # FMHAParams owns the workspace for the complete graph lifetime.
        fmha_params.verify_attention_workspace = self.workspace
        return fmha_params

    def prepare_cuda_graph(
        self, fmha_params: FMHAParams, attn_inputs: PyAttentionInputs
    ) -> None:
        del fmha_params
        if self.workspace is None:
            raise RuntimeError(
                "verify attention workspace was not prepared before capture"
            )
        # The graph owns a fixed Q stride.  Padding rows may be empty, but a
        # live shorter row would change causal placement and must use CK.
        q_lens = attn_inputs.input_lengths
        if q_lens.numel() > self.workspace.batch_size or bool(
            ((q_lens != 0) & (q_lens != self.workspace.query_length)).any().item()
        ):
            raise ValueError("verify attention graph replay requires fixed uniform Q")

    def forward(self, qkv, kv_cache, fmha_params) -> torch.Tensor:
        if self.workspace is None:
            raise RuntimeError("verify attention workspace is unavailable")
        query = qkv[0] if isinstance(qkv, (tuple, list)) else qkv
        block_table = fmha_params.kv_cache_block_id_device
        kv_lengths = fmha_params.prefill_seqlen_k_int32
        if block_table is None or kv_lengths is None:
            raise RuntimeError(
                "verify attention requires stable block table and KV lengths"
            )
        output = self.workspace.forward(
            query, kv_cache.kv_cache_base, block_table, kv_lengths
        )
        # FMHA callers consume packed token rows. Graph replay is dense B*Q
        # already, while eager verify has uniform rows and the same flattening.
        return output.reshape(output.shape[0], -1)


class AiterPrefillImplPaged(FMHAImplBase):
    """Paged prefill impl: dispatches between CK batch-prefill and Triton PA at runtime.

    - seq_len <= 4: Triton PA (short query optimization)
    - uniform target-verify seq_len 5..8 on gfx942 BF16 BASE: single-launch PA
    - Otherwise: CK batch-prefill (general paged prefill)
    Full no-prefix graph uses the separate AiterPrefillImplTriton backend while
    eager prefill keeps the existing ASM/CK backend priority.
    """

    accepts_fmha_config = True
    use_unified_attention = False

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
        fmha_config: Optional[FMHAConfig] = None,
    ) -> None:
        self.attn_configs = attn_configs
        self.fmha_config = fmha_config
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.head_num = attn_configs.head_num
        self.head_num_kv = attn_configs.kv_head_num
        self.head_dim = attn_configs.size_per_head
        self.tokens_per_block = attn_configs.kernel_tokens_per_block
        query_group_size = max(1, attn_configs.head_num // max(1, self.head_num_kv))
        self.max_triton_q_len = min(4, 64 // query_group_size)

        self.batch_prefill_impl = AiterPrefillAttnOpPaged(attn_configs)
        self.linear_v = not prefill_writes_vectorized_v(attn_configs, fmha_config)
        self.verify_prefill_impl = AiterPrefillAttnOpVerify(attn_configs)

        rope_kvcache_cls = (
            FusedRopeKVCachePrefillOpNonAsm
            if self.linear_v
            else FusedRopeKVCachePrefillOpAsm
        )
        self.rope_kvcache_impl = rope_kvcache_cls(attn_configs)
        self.rope_kvcache_impl.use_paged_fmha = True

        self.attn_inputs = attn_inputs
        self.enable_cuda_graph = attn_inputs.is_cuda_graph
        self.fmha_params: Optional[FMHAParams] = None
        self.triton_fmha_params: Optional[FMHAParams] = None
        self.triton_prefill_impl = AiterPrefillAttnOpTriton(
            attn_configs,
            linear_v=self.linear_v,
            use_unified_attention=self.use_unified_attention,
        )
        self.verify_fmha_params: Optional[FMHAParams] = None
        # attn_inputs is fixed for this implementation instance. Select before
        # prepare() so only the dispatched backend owns metadata and workspace,
        # and keep all initialization out of forward().
        self.backend = self._select_backend(attn_inputs)
        self._prepare_backend(self.backend)
        # Dense Q is required for graph replay by both the original short-Q
        # Triton path and the Q5--Q8 verify kernel.  The RoPE op owns the
        # captured stride and rebuilds right-aligned padding offsets at replay.
        self.rope_kvcache_impl.pad_query = (
            self.need_rope_kv_cache
            and self.enable_cuda_graph
            and self.backend in ("triton", "verify")
            and not self.use_unified_attention
        )
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    def _use_triton_paged_prefill(self, attn_inputs: PyAttentionInputs) -> bool:
        input_lengths = attn_inputs.input_lengths
        batch_size = input_lengths.numel()
        max_q_len = int(input_lengths.max().item()) if batch_size > 0 else 0
        return batch_size > 0 and 0 < max_q_len <= self.max_triton_q_len

    def _use_verify_paged_prefill(self, attn_inputs: PyAttentionInputs) -> bool:
        """Gate the fixed-geometry Q5--Q8 kernel before it owns graph state."""
        input_lengths = attn_inputs.input_lengths
        batch_size = int(input_lengths.numel())
        if (
            not bool(getattr(attn_inputs, "is_target_verify", False))
            or batch_size < 1
            or batch_size > 32
            or not self.need_rope_kv_cache
            or self.linear_v
            or not bool(getattr(self.attn_configs, "is_causal", False))
            or getattr(self.attn_configs, "kv_cache_dtype", None)
            != KvCacheDataType.BASE
            or getattr(self.attn_configs, "dtype", None) != torch.bfloat16
            or bool(getattr(self.attn_configs, "use_logn_attn", False))
            or bool(getattr(self.attn_configs, "is_sparse", False))
            or bool(getattr(self.attn_configs, "use_attention_linear_bias", False))
            or int(getattr(self.attn_configs, "sliding_window", 0)) != 0
            or float(getattr(self.attn_configs, "softmax_extra_scale", 1.0)) != 1.0
            or float(getattr(self.attn_configs, "q_scaling", 1.0)) != 1.0
        ):
            return False
        # Query width is captured as a scalar by RoPE and the kernel.  Mixed
        # rows would require an extra packing contract, so retain CK for them.
        q_len = int(input_lengths[0].item())
        if q_len < 5 or q_len > 8 or not bool((input_lengths == q_len).all().item()):
            return False
        block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
        if not isinstance(block_table, torch.Tensor) or not block_table.is_cuda:
            return False
        api = _get_verify_attention_api()
        if api is None:
            # The pinned triton wheel lacks triton.experimental.gluon: the
            # verify kernel is unavailable, keep serving on the batch backend.
            return False
        supports_shape, is_supported_device, _ = api
        return bool(
            supports_shape(
                batch_size,
                q_len,
                self.head_num,
                self.head_num_kv,
                self.head_dim,
                self.tokens_per_block,
                self.attn_configs.dtype,
            )
            and is_supported_device(block_table.device)
        )

    def _select_backend(self, attn_inputs: PyAttentionInputs) -> str:
        if self.use_unified_attention or self._use_triton_paged_prefill(attn_inputs):
            return "triton"
        return "verify" if self._use_verify_paged_prefill(attn_inputs) else "batch"

    def support_cuda_graph(self) -> bool:
        return self.backend in ("triton", "verify", "batch")

    def _prepare_backend(self, backend: str) -> FMHAParams:
        if backend == "triton":
            if self.triton_fmha_params is None:
                self.triton_fmha_params = self.triton_prefill_impl.prepare(
                    self.attn_inputs
                )
            return self.triton_fmha_params
        if backend == "verify":
            if self.verify_fmha_params is None:
                self.verify_fmha_params = self.verify_prefill_impl.prepare(
                    self.attn_inputs
                )
            return self.verify_fmha_params
        if backend == "batch":
            if self.fmha_params is None:
                self.fmha_params = self.batch_prefill_impl.prepare(self.attn_inputs)
            return self.fmha_params
        raise ValueError(f"Unknown Aiter prefill backend: {backend}")

    def _get_fmha_params(self, backend: str) -> FMHAParams:
        if backend == "triton" and self.triton_fmha_params is not None:
            return self.triton_fmha_params
        if backend == "verify" and self.verify_fmha_params is not None:
            return self.verify_fmha_params
        if backend == "batch" and self.fmha_params is not None:
            return self.fmha_params
        raise RuntimeError(f"Aiter prefill backend was not prepared: {backend}")

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if not _is_mrope_interleaved_supported(attn_configs):
            return False

        pl = attn_inputs.prefix_lengths
        has_prefix = pl is not None and pl.numel() > 0 and int(pl.max().item()) > 0
        return has_prefix

    def supports_generation_prefill_cuda_graph(self) -> bool:
        configs = self.attn_configs
        return bool(
            self.use_unified_attention
            and self.backend == "triton"
            and not self.linear_v
            and configs.dtype == torch.bfloat16
            and configs.kv_cache_dtype == KvCacheDataType.BASE
            and configs.is_causal
        )

    def _refresh_prefill_fmha_params_for_cuda_graph(
        self, fmha_params: Any, attn_inputs: PyAttentionInputs
    ) -> None:
        """Refresh graph-captured prefill metadata in-place.

        CUDA/HIP graph replay captures tensor addresses. Any tensor consumed by an
        attention kernel must keep capture-time storage and receive new values via
        copy_ before replay.
        """
        expected_batch = fmha_params.cu_seqlens_q.numel() - 1
        if expected_batch < 0:
            raise ValueError("cu_seqlens_q must have at least one element")

        input_lengths = attn_inputs.input_lengths
        if input_lengths.numel() > expected_batch:
            raise ValueError(
                "Aiter prefill CUDA graph replay batch mismatch: "
                f"capture={expected_batch}, replay={input_lengths.numel()}"
            )

        prefix_src = getattr(attn_inputs, "prefix_lengths", None)
        if prefix_src is not None and prefix_src.numel() > 0:
            if prefix_src.numel() != input_lengths.numel():
                raise ValueError(
                    "Aiter prefill CUDA graph replay prefix/input length mismatch: "
                    f"input={input_lengths.numel()}, prefix={prefix_src.numel()}"
                )
        if input_lengths.device.type != "cpu" or (
            prefix_src is not None
            and prefix_src.numel() > 0
            and prefix_src.device.type != "cpu"
        ):
            raise ValueError("Aiter prefill CUDA graph replay requires host lengths")

        metadata = fmha_params.graph_metadata
        q_lens_host = metadata.q_lengths
        prefix_host = metadata.prefix_lengths
        kv_lens_host = metadata.kv_lengths
        q_lens_host.zero_()
        q_lens_host[: input_lengths.numel()].copy_(input_lengths)
        prefix_host.zero_()
        if prefix_src is not None and prefix_src.numel() > 0:
            prefix_host[: prefix_src.numel()].copy_(prefix_src)
        torch.add(q_lens_host, prefix_host, out=kv_lens_host)
        torch.cumsum(q_lens_host, dim=0, out=metadata.cu_q_tail)
        torch.cumsum(kv_lens_host, dim=0, out=metadata.cu_k_tail)

        prefill_seqlen_k = getattr(fmha_params, "prefill_seqlen_k_int32", None)
        if (
            prefill_seqlen_k is None
            or prefill_seqlen_k.numel() != expected_batch
            or prefill_seqlen_k.device != fmha_params.cu_seqlens_k.device
        ):
            raise ValueError(
                "Aiter prefill CUDA graph params must own a stable "
                "prefill_seqlen_k_int32 tensor"
            )
        fmha_params.max_seq_len = int(metadata.q_values.max(initial=0))
        fmha_params.max_seqlen_q = fmha_params.max_seq_len
        fmha_params.max_seqlen_k = int(metadata.kv_values.max(initial=0))
        fmha_params.token_q_num = int(metadata.cu_q_values[-1])
        fmha_params.token_kv_num = int(metadata.cu_k_values[-1])

        graph_query_length = getattr(fmha_params, "graph_query_length", None)
        if (
            graph_query_length is not None
            and fmha_params.max_seqlen_q > graph_query_length
        ):
            raise ValueError(
                "Aiter prefill CUDA graph replay query length exceeds capture "
                f"capacity: capture={graph_query_length}, "
                f"replay={fmha_params.max_seqlen_q}"
            )

        graph_token_q_capacity = getattr(fmha_params, "graph_token_q_capacity", None)
        if (
            graph_token_q_capacity is not None
            and fmha_params.token_q_num > graph_token_q_capacity
        ):
            raise ValueError(
                "Aiter prefill CUDA graph replay token count exceeds capture "
                f"capacity: capture={graph_token_q_capacity}, "
                f"replay={fmha_params.token_q_num}"
            )

        graph_max_seqlen_k = getattr(fmha_params, "graph_max_seqlen_k", None)
        if (
            graph_max_seqlen_k is not None
            and fmha_params.max_seqlen_k > graph_max_seqlen_k
        ):
            raise ValueError(
                "Aiter prefill CUDA graph replay kv length exceeds capture "
                f"capacity: capture={graph_max_seqlen_k}, replay={fmha_params.max_seqlen_k}"
            )

        kv_block_id = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
        if kv_block_id is None:
            kv_block_id = getattr(attn_inputs, "kv_cache_block_id_device", None)
        if kv_block_id is None:
            raise ValueError("Aiter prefill CUDA graph replay requires block ids")
        captured = fmha_params.kv_cache_block_id_device
        if (
            captured is None
            or captured.shape != kv_block_id.shape
            or captured.device != kv_block_id.device
        ):
            raise ValueError(
                "Aiter prefill CUDA graph block-table shape/device changed; recapture required"
            )
        fmha_params.cu_seqlens_q.copy_(metadata.cu_q, non_blocking=True)
        fmha_params.cu_seqlens_k.copy_(metadata.cu_k, non_blocking=True)
        prefill_seqlen_k.copy_(kv_lens_host, non_blocking=True)
        fmha_params.prefix_lengths.copy_(prefix_host, non_blocking=True)
        captured.copy_(kv_block_id, non_blocking=True)

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        self.attn_inputs = attn_inputs

        if self.backend == "triton":
            if self.triton_fmha_params is None:
                raise RuntimeError("Triton graph backend was not prepared at capture")
            self._refresh_prefill_fmha_params_for_cuda_graph(
                self.triton_fmha_params, attn_inputs
            )
            self.triton_prefill_impl.prepare_cuda_graph(
                self.triton_fmha_params, attn_inputs
            )
        elif self.backend == "verify":
            if self.verify_fmha_params is None:
                raise RuntimeError("verify graph backend was not prepared at capture")
            self._refresh_prefill_fmha_params_for_cuda_graph(
                self.verify_fmha_params, attn_inputs
            )
            self.verify_prefill_impl.prepare_cuda_graph(
                self.verify_fmha_params, attn_inputs
            )
        elif self.backend == "batch":
            if self.fmha_params is None:
                raise RuntimeError("Batch graph backend was not prepared at capture")
            self._refresh_prefill_fmha_params_for_cuda_graph(
                self.fmha_params, attn_inputs
            )
            self.batch_prefill_impl.prepare_cuda_graph(self.fmha_params, attn_inputs)
        else:
            raise RuntimeError(
                "Aiter prefill CUDA graph replay has no captured attention backend"
            )

        prepare_in_place = getattr(self.rope_params, "prepare_in_place", None)
        if callable(prepare_in_place):
            prepare_in_place(attn_inputs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        fmha_params = self._get_fmha_params(self.backend)

        cu_seqlens_q = fmha_params.cu_seqlens_q
        batch_size = cu_seqlens_q.shape[0] - 1
        max_q_len = int(fmha_params.max_seqlen_q) if batch_size > 0 else 0
        token_num = int(fmha_params.token_q_num) if batch_size > 0 else 0
        use_triton = self.backend == "triton"
        use_verify = self.backend == "verify"

        if self.need_rope_kv_cache:
            self.rope_kvcache_impl.pad_query = (
                (use_triton or use_verify)
                and not self.use_unified_attention
                and (self.enable_cuda_graph or token_num != batch_size * max_q_len)
            )
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        return self._attend(fmha_input, kv_cache, fmha_params)

    def _attend(self, fmha_input, kv_cache, fmha_params):
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        kv_cache.kv_cache_base = common.reshape_paged_kv_cache(
            kv_cache.kv_cache_base,
            self.head_num_kv,
            self.tokens_per_block,
            self.head_dim,
        )

        if self.backend == "triton":
            return self.triton_prefill_impl.forward(fmha_input, kv_cache, fmha_params)
        if self.backend == "verify":
            return self.verify_prefill_impl.forward(fmha_input, kv_cache, fmha_params)
        return self.batch_prefill_impl.forward(fmha_input, kv_cache, fmha_params)


class AiterPrefillImplTriton(AiterPrefillImplPaged):
    """No-prefix paged prefill backed by Triton unified_attention.

    USE_TRITON_PA enables this implementation only for generation-prefill graph
    capture. Eager prefill keeps its existing backend and can be rolled back
    independently by disabling the graph feature.
    """

    use_unified_attention = True
    cuda_graph_selection_modes = frozenset(
        {CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH}
    )

    def __init__(
        self, attn_configs, attn_inputs, parallelism_config=None, fmha_config=None
    ):
        super().__init__(attn_configs, attn_inputs, parallelism_config, fmha_config)
        from rtp_llm.models_py.triton_kernels.attention.rocm_qk_norm_rope import (
            prefill_rope_coefficients,
        )

        self.prefill_rope_coefficients = None
        padding = getattr(attn_inputs, "padding_offset", None)
        if (
            self.need_rope_kv_cache
            and not self.linear_v
            and padding is not None
            and padding.is_cuda
            and padding.is_contiguous()
            and attn_configs.rope_config.scale == 1.0
            and supports_qk_norm_rope(attn_configs, padding.device)
        ):
            capture_stride = int(attn_inputs.input_lengths.max().item())
            self.prefill_rope_coefficients = prefill_rope_coefficients(
                capture_stride, attn_configs.rope_config.base, padding.device
            )

    def forward_with_qk_norm(self, qkv, kv_cache, layer_idx, norm):
        from rtp_llm.models_py.triton_kernels.attention.rocm_qk_norm_rope import (
            prefill_qk_norm_rope_cache,
        )

        if (
            self.prefill_rope_coefficients is None
            or not supports_qk_norm_input(qkv, norm)
            or self.attn_inputs.padding_offset.numel() < qkv.size(0)
            or kv_cache is None
        ):
            return self.forward(norm(qkv), kv_cache, layer_idx)

        fmha_params = self._get_fmha_params(self.backend)
        kv = common.reshape_paged_kv_cache(
            kv_cache.kv_cache_base,
            self.head_num_kv,
            self.tokens_per_block,
            self.head_dim,
        )
        q = prefill_qk_norm_rope_cache(
            qkv,
            norm,
            self.prefill_rope_coefficients,
            self.attn_inputs.padding_offset,
            fmha_params.kv_cache_block_id_device,
            kv,
        )
        return self._attend((q, None, None), kv_cache, fmha_params)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if (
            not attn_inputs.is_cuda_graph
            or not _is_mrope_interleaved_supported(attn_configs)
            or attn_configs.dtype != torch.bfloat16
            or attn_configs.kv_cache_dtype != KvCacheDataType.BASE
            or not attn_configs.is_causal
        ):
            return False

        prefix_lengths = getattr(attn_inputs, "prefix_lengths", None)
        has_prefix = (
            prefix_lengths is not None
            and prefix_lengths.numel() > 0
            and int(prefix_lengths.max().item()) > 0
        )
        block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
        if block_table is None:
            block_table = getattr(attn_inputs, "kv_cache_block_id_device", None)
        return not has_prefix and block_table is not None and block_table.numel() > 0


class AiterDecodeImplBase(FMHAImplBase):
    fmha_params: Any
    rope_params: Any

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        # Replay path must reuse capture-time FMHA params object to keep graph memory stable.
        self.fmha_params.fillParams(
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths,
            attn_inputs.kv_cache_kernel_block_id,
            attn_inputs.kv_cache_kernel_block_id_device,
        )
        if attn_inputs.kv_cache_kernel_block_id_device is not None:
            update_kv_cache_offset = getattr(
                self.rope_params, "update_kv_cache_offset", None
            )
            if not callable(update_kv_cache_offset):
                raise TypeError(
                    "AiterDecodeImplBase.prepare_cuda_graph expects rope_params to provide "
                    "update_kv_cache_offset(kv_cache_kernel_block_id_device)"
                )
            update_kv_cache_offset(attn_inputs.kv_cache_kernel_block_id_device)


class AiterDecodeImplAsm(AiterDecodeImplBase):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        # Create implementations
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = AiterDecodeAttnOpAsm(attn_configs)
        self.rope_kvcache_impl = FusedRopeKVCacheDecodeOpAsm(attn_configs)

        # Store input info
        self.attn_inputs = attn_inputs

        # Create params
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return (
            _is_mrope_interleaved_supported(attn_configs)
            and attn_configs.size_per_head in ASM_DECODE_HEAD_SIZES
        )

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int,
    ) -> torch.Tensor:
        # Apply RoPE and KV Cache processing
        if self.need_rope_kv_cache:
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Execute FMHA forward
        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)


class AiterDecodeImplNonAsm(AiterDecodeImplBase):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        # Create implementations
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = AiterDecodeAttnOpNonAsm(attn_configs)
        self.rope_kvcache_impl = FusedRopeKVCacheDecodeOpNonAsm(attn_configs)

        # Store input info
        self.attn_inputs = attn_inputs

        # Create params
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return _is_mrope_interleaved_supported(attn_configs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int,
    ) -> torch.Tensor:
        # Apply RoPE and KV Cache processing
        if self.need_rope_kv_cache:
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Execute FMHA forward
        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)


class AiterDecodeImplTriton(AiterDecodeImplBase):
    """Aiter decode attention implementation using Triton."""

    accepts_fmha_config = True

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
        fmha_config: Optional[FMHAConfig] = None,
    ) -> None:
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        linear_v = not prefill_writes_vectorized_v(attn_configs, fmha_config)
        self.fmha_impl = AiterDecodeAttnOpTriton(attn_configs, linear_v=linear_v)
        self.rope_kvcache_impl = (
            FusedRopeKVCacheDecodeOpNonAsm if linear_v else FusedRopeKVCacheDecodeOpAsm
        )(attn_configs)

        self.attn_inputs = attn_inputs

        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return _is_mrope_interleaved_supported(attn_configs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        if self.need_rope_kv_cache:
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)
