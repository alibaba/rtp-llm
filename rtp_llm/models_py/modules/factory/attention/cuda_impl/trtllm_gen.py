import threading
import weakref
from typing import NamedTuple, Optional

import flashinfer
import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.models_py.utils.arch import is_blackwell, is_sm12x
from rtp_llm.ops import (
    AttentionConfigs,
    FMHAType,
    KvCacheDataType,
    ParallelismConfig,
    RopeStyle,
    check_rope_cache,
    get_rope_cache_once,
)
from rtp_llm.ops.attention_input_utils import select_prefill_position_ids
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOp,
    FusedRopeKVCachePrefillOpQOut,
    LayerKVCache,
    PyAttentionInputs,
    get_scalar_type,
    rtp_llm_ops,
)

# Constants
DEFAULT_TRT_WORKSPACE_SIZE_MB = (
    512  # Memory workspace size in MB, todo(Yingyi): read from config
)

# Shared per-device workspace buffer cache (one 512 MiB scratch buffer per rank
# instead of one per retained CUDA Graph bucket, as rank FMHA ops serialize on stream).
_g_trt_workspace_by_device: dict[int, torch.Tensor] = {}
_g_trt_pool_lock = threading.Lock()
_g_num_sms_by_device: dict[int, int] = {}
_g_input_lengths_support_cache: dict[int, tuple[weakref.ref, int, int, bool]] = {}
_g_support_cache_lock = threading.Lock()
_DECODE_KERNEL_MAX_Q_LEN = 16
_FORGEN_PREFILL_KV_DTYPES = (torch.float8_e4m3fn, torch.bfloat16, torch.float16)
_REQ_SPLIT_SHORT_Q_CAP = 64
_SPLIT_COPY_BLOCK_COLS = 2048


def _forgen_tokens_per_cta(head_num: int, kv_head_num: int) -> int:
    """Return query tokens grouped per CTA in KeepsMmaAbForGeneration (tileSizeQ=128)."""
    if kv_head_num <= 0 or head_num <= 0 or (head_num % kv_head_num) != 0:
        return 0
    gqa_ratio = head_num // kv_head_num
    if gqa_ratio > 64:
        return 0
    return max(1, 128 // gqa_ratio)


def _forgen_q_ctas(
    batch_size: int, max_q_len: int, head_num: int, kv_head_num: int
) -> int:
    """Return Q-head CTA count launched by TRT-LLM ForGen MultiCtasKv."""
    toks_per_cta = _forgen_tokens_per_cta(head_num, kv_head_num)
    if toks_per_cta <= 0 or batch_size <= 0 or max_q_len <= 0:
        return 1 << 30
    return (
        batch_size
        * ((max_q_len + toks_per_cta - 1) // toks_per_cta)
        * kv_head_num
    )


def _max_forgen_q_len_for_splits(
    batch_size: int,
    kv_head_num: int,
    toks_per_cta: int,
    num_sms: int,
    min_kv_splits: int,
) -> int:
    """Return max query length per request keeping at least `min_kv_splits` MultiCtasKv splits."""
    if (
        batch_size <= 0
        or kv_head_num <= 0
        or toks_per_cta <= 0
        or num_sms <= 0
        or min_kv_splits <= 0
    ):
        return 0
    q_ctas_per_req = (num_sms // min_kv_splits) // (batch_size * kv_head_num)
    return q_ctas_per_req * toks_per_cta


def _get_device_num_sms(device: torch.device) -> int:
    if not device.type == "cuda":
        return 0
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _g_num_sms_by_device.get(dev_idx)
    if sms is None:
        sms = torch.cuda.get_device_properties(dev_idx).multi_processor_count
        _g_num_sms_by_device[dev_idx] = sms
    return sms


def _get_cached_input_lengths_info(
    input_lengths: torch.Tensor,
) -> Optional[tuple[int, bool]]:
    if input_lengths.is_inference():
        return None
    key = id(input_lengths)
    version = input_lengths._version
    with _g_support_cache_lock:
        entry = _g_input_lengths_support_cache.get(key)
        if entry is not None:
            ref, cached_ver, q0, is_uniform = entry
            if ref() is input_lengths and cached_ver == version:
                return q0, is_uniform
    return None


def _inspect_uniform_q_len(input_lengths: torch.Tensor) -> tuple[int, bool]:
    is_inf = input_lengths.is_inference()
    cached = None if is_inf else _get_cached_input_lengths_info(input_lengths)
    if cached is not None:
        return cached

    n = input_lengths.numel()
    if not input_lengths.is_cuda:
        if n == 1:
            q0 = int(input_lengths.item())
            is_uniform = True
        elif n <= 128:
            vals = input_lengths.tolist()
            q0 = int(vals[0])
            is_uniform = all(v == q0 for v in vals)
        else:
            q0 = int(input_lengths[0].item())
            is_uniform = bool((input_lengths == q0).all().item())
    else:
        if n == 1:
            q0 = int(input_lengths.item())
            is_uniform = True
        else:
            q_min, q_max = torch.stack(
                [input_lengths.min(), input_lengths.max()]
            ).tolist()
            q0 = int(q_min)
            is_uniform = q_min == q_max

    if is_inf:
        return q0, is_uniform

    key = id(input_lengths)
    version = input_lengths._version

    def _evict(ref, k=key):
        with _g_support_cache_lock:
            cur = _g_input_lengths_support_cache.get(k)
            if cur is not None and cur[0] is ref:
                _g_input_lengths_support_cache.pop(k, None)

    ref = weakref.ref(input_lengths, _evict)
    with _g_support_cache_lock:
        if len(_g_input_lengths_support_cache) >= 256:
            _g_input_lengths_support_cache.clear()
        _g_input_lengths_support_cache[key] = (ref, version, q0, is_uniform)
    return q0, is_uniform


def _host_max_int(tensor: torch.Tensor) -> int:
    n = tensor.numel()
    if n == 1:
        return int(tensor.item())
    if n <= 64:
        return int(max(tensor.tolist()))
    return int(tensor.max().item())


def _prefill_op_support(attention_inputs: PyAttentionInputs) -> bool:
    # TllmGenFmhaRunner cubin covers sm_90a / sm_100a only; sm_120a
    # (Blackwell consumer, e.g. RTX 5000 Pro) has no binding and the
    # runner throws "Unsupported architecture" (fmhaRunner.cuh:37) on
    # forward. Fall through so dispatch picks the paged
    # PyFlashinferPagedPrefillImpl instead.
    if is_sm12x():
        return False
    return (
        is_blackwell()
        and attention_inputs.is_prefill
        and attention_inputs.kv_cache_kernel_block_id_device is not None
    )


def _decode_op_support(attention_inputs: PyAttentionInputs) -> bool:
    if not is_blackwell():
        return False
    # TllmGenFmhaRunner cubin covers sm_90a / sm_100a only; sm_120a
    # (Blackwell consumer, e.g. RTX 5000 Pro) has no binding and the
    # runner throws "Unsupported architecture" (fmhaRunner.cuh:37) on
    # the first decode forward. Fall through so dispatch picks the
    # ragged PyFlashinferPaged path instead.
    if is_sm12x():
        return False
    if not attention_inputs.is_prefill:
        return True
    # Note: this max q length is used for mtp decode verification.
    is_non_verify_prefill_graph = bool(
        getattr(attention_inputs, "is_cuda_graph", False)
        and not getattr(attention_inputs, "is_target_verify", False)
    )
    if is_non_verify_prefill_graph:
        return False
    input_lengths = getattr(attention_inputs, "input_lengths", None)
    if input_lengths is None or input_lengths.numel() == 0:
        return False
    q0, is_uniform = _inspect_uniform_q_len(input_lengths)
    return 0 < q0 < _DECODE_KERNEL_MAX_Q_LEN and is_uniform


def get_trt_workspace_buffer(device: str = "cuda") -> torch.Tensor:
    """Return the shared TRT workspace buffer for the target CUDA device.

    Args:
        device: CUDA device to allocate or fetch the workspace buffer on.

    Returns:
        Workspace buffer tensor of size DEFAULT_TRT_WORKSPACE_SIZE_MB MiB.
    """
    target_device = torch.device(device)
    dev_idx = (
        target_device.index
        if target_device.index is not None
        else torch.cuda.current_device()
    )
    with _g_trt_pool_lock:
        buf = _g_trt_workspace_by_device.get(dev_idx)
        if buf is None:
            buf = torch.zeros(
                DEFAULT_TRT_WORKSPACE_SIZE_MB * 1024 * 1024,
                dtype=torch.uint8,
                device=torch.device("cuda", dev_idx),
            )
            _g_trt_workspace_by_device[dev_idx] = buf
        return buf


def release_trt_workspace_buffer(buffer: Optional[torch.Tensor] = None) -> None:
    """Retain the per-device shared TRT workspace buffer across op lifecycles."""
    del buffer


class FlashInferTRTLLMParams(object):
    def __init__(
        self,
        batch_size: int,
        max_q_len: int = 0,
        max_kv_len: int = 0,
        max_seq_len: int = 0,
        seq_lens: Optional[torch.Tensor] = None,
        input_lens: Optional[torch.Tensor] = None,
        block_tables: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_kv_seqlens: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        is_cuda_graph: bool = False,
        q_split_head: int = 0,
        seq_lens_head: Optional[torch.Tensor] = None,
        max_kv_len_head: int = 0,
        cu_seqlens_head: Optional[torch.Tensor] = None,
        cu_kv_seqlens_head: Optional[torch.Tensor] = None,
        cu_seqlens_tail: Optional[torch.Tensor] = None,
        prefill_plan: Optional[object] = None,
    ):

        self.batch_size = batch_size
        self.max_q_len = max_q_len  # for prefill
        self.max_kv_len = max_kv_len  # for prefill
        self.max_seq_len = max_seq_len  # for decode
        self.seq_lens = seq_lens
        self.input_lens = input_lens
        self.block_tables = block_tables
        self.cu_seqlens = cu_seqlens
        self.cu_kv_seqlens = cu_kv_seqlens
        self.prefix_lens = prefix_lens
        self.out_dtype = out_dtype
        self.is_cuda_graph = is_cuda_graph
        self.q_split_head = q_split_head
        self.seq_lens_head = seq_lens_head
        self.max_kv_len_head = max_kv_len_head
        self.cu_seqlens_head = cu_seqlens_head
        self.cu_kv_seqlens_head = cu_kv_seqlens_head
        self.cu_seqlens_tail = cu_seqlens_tail
        self.prefill_plan = prefill_plan


def _resolve_scalar_type(
    dtype, fallback: Optional[torch.dtype] = None
) -> Optional[torch.dtype]:
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        resolved = get_scalar_type(dtype)
        if resolved in (torch.bfloat16, torch.float16, torch.float32):
            return resolved
    except Exception:
        pass
    return fallback


_FUSED_ROPE_FP8_STYLES = (RopeStyle.Base, RopeStyle.Yarn, RopeStyle.Mrope)


def _supports_fused_rope_fp8_config(attn_configs: AttentionConfigs) -> bool:
    if not hasattr(rtp_llm_ops, "fused_rope_fp8_kvcache"):
        return False
    if not attn_configs.need_rope_kv_cache or attn_configs.use_logn_attn:
        return False
    rope_config = attn_configs.rope_config
    if rope_config.style not in _FUSED_ROPE_FP8_STYLES:
        return False
    if (
        rope_config.dim < 0
        or rope_config.dim > attn_configs.size_per_head
        or (rope_config.dim % 2) != 0
    ):
        return False
    if (
        attn_configs.size_per_head % 2
    ) != 0 or attn_configs.kernel_tokens_per_block <= 0:
        return False
    if rope_config.style == RopeStyle.Yarn:
        rope_cache = get_rope_cache_once(rope_config, attn_configs.max_seq_len)
        if not check_rope_cache(rope_config, rope_cache):
            return False
    return True


def _resolve_fused_rope_cache(
    attn_configs: AttentionConfigs, graph_cache: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    rope_config = attn_configs.rope_config
    if rope_config.style not in (RopeStyle.Base, RopeStyle.Yarn):
        return None
    if graph_cache is not None:
        return graph_cache
    rope_cache = get_rope_cache_once(rope_config, attn_configs.max_seq_len)
    if check_rope_cache(rope_config, rope_cache):
        return rope_cache.data
    return None


def _run_fused_rope_fp8_kvcache(
    qkv: torch.Tensor,
    kv_cache: LayerKVCache,
    attn_configs: AttentionConfigs,
    block_tables: torch.Tensor,
    seq_lens: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    rope_cache: Optional[torch.Tensor],
    *,
    is_prefill: bool,
    uniform_q_len: int,
) -> torch.Tensor:
    rope_config = attn_configs.rope_config
    kv_cache_5d = kv_cache.kv_cache_base.view(
        kv_cache.kv_cache_base.shape[0],
        2,
        attn_configs.kv_head_num,
        attn_configs.kernel_tokens_per_block,
        attn_configs.size_per_head,
    )
    kv_cache.kv_cache_base = kv_cache_5d
    return rtp_llm_ops.fused_rope_fp8_kvcache(
        qkv=qkv,
        kv_cache=kv_cache_5d,
        block_tables=block_tables,
        seq_lens=seq_lens,
        cu_seqlens=cu_seqlens,
        position_ids=position_ids,
        rope_cache=rope_cache,
        head_num=attn_configs.head_num,
        kv_head_num=attn_configs.kv_head_num,
        head_dim=attn_configs.size_per_head,
        page_size=attn_configs.kernel_tokens_per_block,
        is_prefill=is_prefill,
        uniform_q_len=uniform_q_len,
        rope_style=int(rope_config.style),
        rope_dim=rope_config.dim,
        rope_base=float(rope_config.base),
        rope_scale=float(rope_config.scale),
        rope_offset=int(rope_config.offset),
        rope_index_factor=int(rope_config.index_factor),
        rope_mrope_dim1=int(rope_config.mrope_dim1),
        rope_mrope_dim2=int(rope_config.mrope_dim2),
        rope_mrope_dim3=int(rope_config.mrope_dim3),
        mrope_interleaved=bool(rope_config.mrope_interleaved),
    )


# ---------------------------------------------------------------------------
# Triton kernels for CUDA-graph prepare
# ---------------------------------------------------------------------------


@triton.jit
def _convert_block_id_to_kv_offset(
    pid,
    block_id_ptr,
    kv_offset_ptr,
    M,
    total_bm,
    BLOCK_SIZE: tl.constexpr,
):
    """block_id[B, M] -> kv_offset[B, 2, M] with K=id*2, V=id*2+1."""
    bm_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bm_mask = bm_offsets < total_bm
    batch_idx = bm_offsets // M
    col_idx = bm_offsets % M
    block_id = tl.load(block_id_ptr + bm_offsets, mask=bm_mask)
    out_base = batch_idx * 2 * M + col_idx
    tl.store(kv_offset_ptr + out_base, block_id * 2, mask=bm_mask)
    tl.store(kv_offset_ptr + out_base + M, block_id * 2 + 1, mask=bm_mask)


@triton.jit
def _prepare_cg_decode_kernel(
    src_ptr,
    seq_lens_out_ptr,
    block_id_ptr,
    kv_offset_ptr,
    N,
    M,
    total_bm,
    BLOCK_SIZE: tl.constexpr,
    rope_seq_lens_out_ptr=None,
    HAS_ROPE_SEQ_LENS: tl.constexpr = False,
    SKIP_KV_OFFSET: tl.constexpr = False,
):
    """Decode: seq_lens_out = copy(src), optional rope_seq_lens_out = max(src - 1, 0), block_id -> kv_offset."""
    pid = tl.program_id(0)
    if pid == 0:
        offsets_n = tl.arange(0, BLOCK_SIZE)
        mask_n = offsets_n < N
        vals = tl.load(src_ptr + offsets_n, mask=mask_n)
        tl.store(seq_lens_out_ptr + offsets_n, vals, mask=mask_n)
        if HAS_ROPE_SEQ_LENS:
            tl.store(
                rope_seq_lens_out_ptr + offsets_n,
                tl.maximum(vals - 1, 0),
                mask=mask_n,
            )
    if not SKIP_KV_OFFSET:
        _convert_block_id_to_kv_offset(
            pid,
            block_id_ptr,
            kv_offset_ptr,
            M,
            total_bm,
            BLOCK_SIZE,
        )


@triton.jit
def _prepare_cg_spec_decode_kernel(
    prefix_ptr,
    q_len_ptr,
    seq_lens_out_ptr,
    block_id_ptr,
    kv_offset_ptr,
    N,
    M,
    total_bm,
    BLOCK_SIZE: tl.constexpr,
    SKIP_KV_OFFSET: tl.constexpr = False,
):
    """Spec-decode: seq_lens_out = prefix + q_len, block_id -> kv_offset.

    Valid speculative requests in the batch share the same query length, but
    CUDA-graph padding rows are zeroed independently in `q_len_ptr`. Read
    per-row q_len so padding rows can stay fully masked out instead of
    inheriting the first request's speculative length.
    """
    pid = tl.program_id(0)
    if pid == 0:
        offsets_n = tl.arange(0, BLOCK_SIZE)
        mask_n = offsets_n < N
        q_len = tl.load(q_len_ptr + offsets_n, mask=mask_n, other=0)
        prefix = tl.load(prefix_ptr + offsets_n, mask=mask_n, other=0)
        tl.store(seq_lens_out_ptr + offsets_n, prefix + q_len, mask=mask_n)
    if not SKIP_KV_OFFSET:
        _convert_block_id_to_kv_offset(
            pid,
            block_id_ptr,
            kv_offset_ptr,
            M,
            total_bm,
            BLOCK_SIZE,
        )


@triton.jit
def _prepare_cg_prefill_kernel(
    input_lens_ptr,
    prefix_lens_ptr,
    seq_lens_out_ptr,
    cu_kv_seqlens_out_ptr,
    block_id_ptr,
    kv_offset_ptr,
    page_size,
    N,
    M,
    total_bm,
    BLOCK_SIZE: tl.constexpr,
    SKIP_KV_OFFSET: tl.constexpr = False,
):
    """Prefill: seq_lens_out = input_lens + prefix_lens,
    cu_kv_seqlens_out = [0, cumsum(ceil_div(seq_lens, page_size))],
    block_id -> kv_offset.
    """
    pid = tl.program_id(0)
    if pid == 0:
        offsets_n = tl.arange(0, BLOCK_SIZE)
        mask_n = offsets_n < N
        input_lens = tl.load(input_lens_ptr + offsets_n, mask=mask_n, other=0)
        prefix_lens = tl.load(prefix_lens_ptr + offsets_n, mask=mask_n, other=0)
        seq_lens = input_lens + prefix_lens
        tl.store(seq_lens_out_ptr + offsets_n, seq_lens, mask=mask_n)
        page_per_seq = (seq_lens + page_size - 1) // page_size
        cu_kv = tl.cumsum(page_per_seq, axis=0)
        tl.store(cu_kv_seqlens_out_ptr + offsets_n + 1, cu_kv, mask=mask_n)
        first_mask = offsets_n == 0
        tl.store(
            cu_kv_seqlens_out_ptr + offsets_n,
            tl.zeros([BLOCK_SIZE], dtype=tl.int32),
            mask=first_mask,
        )
    if not SKIP_KV_OFFSET:
        _convert_block_id_to_kv_offset(
            pid,
            block_id_ptr,
            kv_offset_ptr,
            M,
            total_bm,
            BLOCK_SIZE,
        )


# ---------------------------------------------------------------------------
# CUDA-graph launch parameter types
# ---------------------------------------------------------------------------


class _DecodeCGParams(NamedTuple):
    """Pre-computed CUDA graph launch parameters for decode / spec-decode."""

    grid: tuple
    seq_lens: torch.Tensor
    kv_cache_offset: Optional[torch.Tensor]
    N: int
    M: int
    total_bm: int
    BLOCK_SIZE: int


class _PrefillCGParams(NamedTuple):
    """Pre-computed CUDA graph launch parameters for prefill."""

    grid: tuple
    seq_lens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    kv_cache_offset: Optional[torch.Tensor]
    page_size: int
    N: int
    M: int
    total_bm: int
    BLOCK_SIZE: int


def _compute_cg_grid(
    batch_size: int, num_blocks_per_seq: int, skip_kv_offset: bool = False
):
    """Compute common CUDA graph grid dimensions and block size."""
    N = batch_size
    M = num_blocks_per_seq
    total_bm = N * M
    BS = max(triton.next_power_of_2(N), 1024)
    grid = (1,) if skip_kv_offset else (triton.cdiv(total_bm, BS),)
    return grid, N, M, total_bm, BS


def _init_decode_cg_params(
    batch_size,
    kv_cache_block_id_device,
    seq_lens,
    kv_cache_offset,
    skip_kv_offset: bool = False,
) -> _DecodeCGParams:
    """Pre-compute CUDA graph launch parameters for decode / spec-decode."""
    grid, N, M, total_bm, BS = _compute_cg_grid(
        batch_size,
        kv_cache_block_id_device.shape[1],
        skip_kv_offset=skip_kv_offset,
    )
    return _DecodeCGParams(
        grid=grid,
        seq_lens=seq_lens,
        kv_cache_offset=kv_cache_offset,
        N=N,
        M=M,
        total_bm=total_bm,
        BLOCK_SIZE=BS,
    )


def _init_prefill_cg_params(
    batch_size,
    kv_cache_block_id_device,
    seq_lens,
    cu_kv_seqlens,
    kv_cache_offset,
    page_size,
    skip_kv_offset: bool = False,
) -> _PrefillCGParams:
    """Pre-compute CUDA graph launch parameters for prefill."""
    grid, N, M, total_bm, BS = _compute_cg_grid(
        batch_size,
        kv_cache_block_id_device.shape[1],
        skip_kv_offset=skip_kv_offset,
    )
    return _PrefillCGParams(
        grid=grid,
        seq_lens=seq_lens,
        cu_kv_seqlens=cu_kv_seqlens,
        kv_cache_offset=kv_cache_offset,
        page_size=page_size,
        N=N,
        M=M,
        total_bm=total_bm,
        BLOCK_SIZE=BS,
    )


@triton.jit
def _split_qo_two_groups_kernel(
    src_ptr,
    buf0_ptr,
    buf1_ptr,
    split_meta_ptr,
    batch_size,
    row_stride,
    BLOCK_C: tl.constexpr,
):
    """Split ragged [N, row_stride] tensor into two packed buffers per request."""
    tok = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < row_stride

    # split_meta layout: [cu_q (B+1), req_head_len (B), req_buf0_start (B), req_buf1_start (B)]
    req = 0
    for r in range(1, batch_size):
        req += (tl.load(split_meta_ptr + r) <= tok).to(tl.int32)
    cu_q_start = tl.load(split_meta_ptr + req)
    h_len = tl.load(split_meta_ptr + (batch_size + 1) + req)
    local_idx = tok - cu_q_start
    val = tl.load(src_ptr + tok * row_stride + cols, mask=mask)
    if local_idx < h_len:
        dst_start = tl.load(split_meta_ptr + (2 * batch_size + 1) + req)
        tl.store(
            buf0_ptr + (dst_start + local_idx) * row_stride + cols, val, mask=mask
        )
    else:
        dst_start = tl.load(split_meta_ptr + (3 * batch_size + 1) + req)
        tl.store(
            buf1_ptr + (dst_start + (local_idx - h_len)) * row_stride + cols,
            val,
            mask=mask,
        )


@triton.jit
def _merge_o_two_groups_kernel(
    dst_ptr,
    buf0_ptr,
    buf1_ptr,
    split_meta_ptr,
    batch_size,
    row_stride,
    BLOCK_C: tl.constexpr,
):
    """Merge two packed buffers back into ragged [N, row_stride] output."""
    tok = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < row_stride

    req = 0
    for r in range(1, batch_size):
        req += (tl.load(split_meta_ptr + r) <= tok).to(tl.int32)
    cu_q_start = tl.load(split_meta_ptr + req)
    h_len = tl.load(split_meta_ptr + (batch_size + 1) + req)
    local_idx = tok - cu_q_start
    if local_idx < h_len:
        src_start = tl.load(split_meta_ptr + (2 * batch_size + 1) + req)
        val = tl.load(
            buf0_ptr + (src_start + local_idx) * row_stride + cols, mask=mask
        )
    else:
        src_start = tl.load(split_meta_ptr + (3 * batch_size + 1) + req)
        val = tl.load(
            buf1_ptr + (src_start + (local_idx - h_len)) * row_stride + cols,
            mask=mask,
        )
    tl.store(dst_ptr + tok * row_stride + cols, val, mask=mask)


class _SingleForGenTailPlan(NamedTuple):
    total_q: int
    max_kv: int
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    cu_seqlens: torch.Tensor
    chunk1_q: int = 0
    seq_lens_chunk1: Optional[torch.Tensor] = None
    max_kv_chunk1: int = 0
    cu_seqlens_pair: Optional[torch.Tensor] = None


class _BatchWaveSplitPlan(NamedTuple):
    batch_size: int
    total_tokens: int
    total_head_tokens: int
    total_tail_tokens: int
    max_q_tail: int
    max_kv_head: int
    max_kv_tail: int
    seq_lens_head: torch.Tensor
    seq_lens_tail: torch.Tensor
    block_tables: torch.Tensor
    cu_seqlens_head: torch.Tensor
    cu_kv_seqlens_head: torch.Tensor
    cu_seqlens_tail: torch.Tensor
    split_meta: torch.Tensor


class _HomogeneousPrefillPlan(NamedTuple):
    batch_size: int
    total_tokens: int
    max_q_len: int
    max_kv_len: int
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    mode: str  # "ctx", "forgen", "single_2ch", "single_wave", "batch_wave"
    q_split_head: int = 0
    seq_lens_head: Optional[torch.Tensor] = None
    max_kv_len_head: int = 0
    cu_seqlens_head: Optional[torch.Tensor] = None
    cu_kv_seqlens_head: Optional[torch.Tensor] = None
    tail_plan: Optional[_SingleForGenTailPlan] = None
    batch_wave_plan: Optional[_BatchWaveSplitPlan] = None


class _ReqSplitPlan(NamedTuple):
    batch_size: int
    total_tokens: int
    total_long_tokens: int
    total_short_tokens: int
    is_contiguous: bool
    long_first: bool
    split_meta: Optional[torch.Tensor]
    short_plan: _HomogeneousPrefillPlan
    long_plan: _HomogeneousPrefillPlan


def _build_single_forgen_tail_plan(
    q_len: int,
    kv_len: int,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens: torch.Tensor,
    head_num: int,
    kv_head_num: int,
    num_sms: int,
) -> Optional[_SingleForGenTailPlan]:
    if q_len <= 0 or kv_len < 8192 or num_sms <= 0:
        return None
    toks_per_cta = _forgen_tokens_per_cta(head_num, kv_head_num)
    if toks_per_cta <= 0:
        return None

    q_2split = _max_forgen_q_len_for_splits(1, kv_head_num, toks_per_cta, num_sms, 2)
    q_3split = _max_forgen_q_len_for_splits(1, kv_head_num, toks_per_cta, num_sms, 3)
    q_4split = _max_forgen_q_len_for_splits(1, kv_head_num, toks_per_cta, num_sms, 4)

    chunk1_q = 0
    if q_len <= q_3split:
        chunk1_q = 0
    elif q_len <= q_2split:
        if (
            kv_len >= 32768
            and q_4split > 0
            and q_len <= q_4split + 7 * toks_per_cta
            and q_len > q_4split
        ):
            chunk1_q = q_4split
        else:
            chunk1_q = 0
    elif (
        kv_len >= 32768
        and q_3split > 0
        and q_4split > 0
        and q_len <= q_3split + q_4split
    ):
        chunk1_q = q_3split
    else:
        return None

    if chunk1_q > 0:
        chunk2_q = q_len - chunk1_q
        dev = seq_lens.device
        cu_pair = torch.tensor(
            [0, chunk1_q, 0, chunk2_q], dtype=torch.int32, device=dev
        )
        return _SingleForGenTailPlan(
            total_q=q_len,
            max_kv=kv_len,
            seq_lens=seq_lens,
            block_tables=block_tables,
            cu_seqlens=cu_seqlens,
            chunk1_q=chunk1_q,
            seq_lens_chunk1=seq_lens - chunk2_q,
            max_kv_chunk1=kv_len - chunk2_q,
            cu_seqlens_pair=cu_pair,
        )

    return _SingleForGenTailPlan(
        total_q=q_len,
        max_kv=kv_len,
        seq_lens=seq_lens,
        block_tables=block_tables,
        cu_seqlens=cu_seqlens,
    )


def _build_homogeneous_prefill_plan(
    *,
    batch_size: int,
    q_list: Optional[list[int]],
    max_q_len: int,
    max_kv_len: int,
    seq_lens: torch.Tensor,
    block_tables: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    cu_kv_seqlens: torch.Tensor,
    page_size: int,
    head_num: int,
    kv_head_num: int,
    num_sms: int,
) -> Optional[_HomogeneousPrefillPlan]:
    if (
        num_sms <= 0
        or batch_size <= 0
        or max_q_len <= 0
        or max_kv_len < 8192
        or head_num <= 0
        or block_tables is None
        or not block_tables.is_cuda
        or cu_seqlens is None
        or cu_seqlens.numel() != batch_size + 1
    ):
        return None

    dev = seq_lens.device
    if batch_size == 1:
        tail_plan = _build_single_forgen_tail_plan(
            q_len=max_q_len,
            kv_len=max_kv_len,
            seq_lens=seq_lens,
            block_tables=block_tables,
            cu_seqlens=cu_seqlens,
            head_num=head_num,
            kv_head_num=kv_head_num,
            num_sms=num_sms,
        )
        if tail_plan is not None:
            mode = "single_2ch" if tail_plan.chunk1_q > 0 else "forgen"
            return _HomogeneousPrefillPlan(
                batch_size=1,
                total_tokens=max_q_len,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
                seq_lens=seq_lens,
                block_tables=block_tables,
                cu_seqlens=cu_seqlens,
                cu_kv_seqlens=cu_kv_seqlens,
                mode=mode,
                tail_plan=tail_plan,
            )

        tiles_per_wave = num_sms // head_num
        if tiles_per_wave >= 2:
            q_wave = tiles_per_wave * 128
            q_tail = max_q_len % q_wave
            if max_q_len > q_wave and q_tail > 0:
                q_head = max_q_len - q_tail
                cu_seqlens_tail = torch.tensor(
                    [0, q_tail], dtype=torch.int32, device=dev
                )
                tail_plan = _build_single_forgen_tail_plan(
                    q_len=q_tail,
                    kv_len=max_kv_len,
                    seq_lens=seq_lens,
                    block_tables=block_tables,
                    cu_seqlens=cu_seqlens_tail,
                    head_num=head_num,
                    kv_head_num=kv_head_num,
                    num_sms=num_sms,
                )
                if tail_plan is not None:
                    seq_lens_head = seq_lens - q_tail
                    max_kv_len_head = max_kv_len - q_tail
                    cu_seqlens_head = torch.tensor(
                        [0, q_head], dtype=torch.int32, device=dev
                    )
                    cu_kv_seqlens_head = torch.empty(
                        2, dtype=torch.int32, device=dev
                    )
                    cu_kv_seqlens_head[0] = 0
                    cu_kv_seqlens_head[1:] = (
                        seq_lens_head + page_size - 1
                    ) // page_size
                    return _HomogeneousPrefillPlan(
                        batch_size=1,
                        total_tokens=max_q_len,
                        max_q_len=max_q_len,
                        max_kv_len=max_kv_len,
                        seq_lens=seq_lens,
                        block_tables=block_tables,
                        cu_seqlens=cu_seqlens,
                        cu_kv_seqlens=cu_kv_seqlens,
                        mode="single_wave",
                        q_split_head=q_head,
                        seq_lens_head=seq_lens_head,
                        max_kv_len_head=max_kv_len_head,
                        cu_seqlens_head=cu_seqlens_head,
                        cu_kv_seqlens_head=cu_kv_seqlens_head,
                        tail_plan=tail_plan,
                    )
        return None

    # Multi-request batch (batch_size >= 2)
    if (
        _forgen_q_ctas(batch_size, max_q_len, head_num, kv_head_num)
        <= num_sms // 2
    ):
        total_tok = sum(q_list) if q_list is not None else 0
        return _HomogeneousPrefillPlan(
            batch_size=batch_size,
            total_tokens=total_tok,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            seq_lens=seq_lens,
            block_tables=block_tables,
            cu_seqlens=cu_seqlens,
            cu_kv_seqlens=cu_kv_seqlens,
            mode="forgen",
        )

    if q_list is None or len(q_list) != batch_size or not all(ql > 0 for ql in q_list):
        return None

    ctas_per_tile = batch_size * head_num
    total_tiles = (max_q_len + 127) // 128
    total_ctas = total_tiles * ctas_per_tile
    total_waves = (total_ctas + num_sms - 1) // num_sms
    if total_waves < 2:
        return None

    head_tiles = ((total_waves - 1) * num_sms) // ctas_per_tile
    q_head = head_tiles * 128
    q_tail = max_q_len - q_head
    spill_ctas = total_ctas - (total_waves - 1) * num_sms
    tail_fg_ctas = _forgen_q_ctas(batch_size, q_tail, head_num, kv_head_num)
    if (
        q_head <= 0
        or q_head >= min(q_list)
        or q_tail <= 0
        or spill_ctas > num_sms // 2
        or tail_fg_ctas > num_sms // 2
        or (total_waves > 2 and tail_fg_ctas > num_sms // 4)
        or max_kv_len < (32768 if tail_fg_ctas > num_sms // 3 else 16384)
    ):
        return None

    q_tails = [ql - q_head for ql in q_list]
    total_tokens = sum(q_list)
    total_head_tokens = batch_size * q_head
    total_tail_tokens = sum(q_tails)
    cu_q_vals = [0]
    for ql in q_list:
        cu_q_vals.append(cu_q_vals[-1] + ql)
    cu_tail_vals = [0]
    for qt in q_tails:
        cu_tail_vals.append(cu_tail_vals[-1] + qt)
    cu_head_vals = [i * q_head for i in range(batch_size + 1)]
    meta_vals = (
        cu_q_vals
        + [q_head] * batch_size
        + cu_head_vals[:-1]
        + cu_tail_vals[:-1]
    )
    split_meta = torch.tensor(meta_vals, dtype=torch.int32, device=dev)
    cu_seqlens_head = torch.tensor(cu_head_vals, dtype=torch.int32, device=dev)
    cu_seqlens_tail = torch.tensor(cu_tail_vals, dtype=torch.int32, device=dev)
    q_tails_t = torch.tensor(q_tails, dtype=torch.int32, device=dev)
    seq_lens_head = seq_lens - q_tails_t
    cu_kv_seqlens_head = torch.zeros(batch_size + 1, dtype=torch.int32, device=dev)
    cu_kv_seqlens_head[1:] = torch.cumsum(
        (seq_lens_head + page_size - 1) // page_size, dim=0, dtype=torch.int32
    )
    bw = _BatchWaveSplitPlan(
        batch_size=batch_size,
        total_tokens=total_tokens,
        total_head_tokens=total_head_tokens,
        total_tail_tokens=total_tail_tokens,
        max_q_tail=q_tail,
        max_kv_head=max_kv_len - min(q_tails),
        max_kv_tail=max_kv_len,
        seq_lens_head=seq_lens_head,
        seq_lens_tail=seq_lens,
        block_tables=block_tables,
        cu_seqlens_head=cu_seqlens_head,
        cu_kv_seqlens_head=cu_kv_seqlens_head,
        cu_seqlens_tail=cu_seqlens_tail,
        split_meta=split_meta,
    )
    return _HomogeneousPrefillPlan(
        batch_size=batch_size,
        total_tokens=total_tokens,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        seq_lens=seq_lens,
        block_tables=block_tables,
        cu_seqlens=cu_seqlens,
        cu_kv_seqlens=cu_kv_seqlens,
        mode="batch_wave",
        q_split_head=q_head,
        batch_wave_plan=bw,
    )


def _build_req_split_plan(
    *,
    batch_size: int,
    q_list: Optional[list[int]],
    p_list: Optional[list[int]],
    max_q_len: int,
    max_kv_len: int,
    seq_lens: torch.Tensor,
    block_tables: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    page_size: int,
    head_num: int,
    kv_head_num: int,
    num_sms: int,
) -> Optional[_ReqSplitPlan]:
    if (
        num_sms <= 0
        or batch_size < 2
        or q_list is None
        or p_list is None
        or len(q_list) != batch_size
        or len(p_list) != batch_size
        or not all(ql > 0 for ql in q_list)
        or max_kv_len < 8192
        or block_tables is None
        or not block_tables.is_cuda
        or cu_seqlens is None
        or cu_seqlens.numel() != batch_size + 1
    ):
        return None

    toks_per_cta = _forgen_tokens_per_cta(head_num, kv_head_num)
    if toks_per_cta <= 0:
        return None
    short_cap = min(
        _REQ_SPLIT_SHORT_Q_CAP,
        _max_forgen_q_len_for_splits(
            max(1, batch_size - 1), kv_head_num, toks_per_cta, num_sms, 2
        ),
    )
    if short_cap <= 0:
        return None

    short_idx = [i for i, ql in enumerate(q_list) if ql <= short_cap]
    long_idx = [i for i, ql in enumerate(q_list) if ql > short_cap]
    if not short_idx or not long_idx:
        return None

    q_short_list = [q_list[i] for i in short_idx]
    q_long_list = [q_list[i] for i in long_idx]
    max_q_short = max(q_short_list)
    max_q_long = max(q_long_list)
    bs_short = len(short_idx)
    bs_long = len(long_idx)

    if (
        _forgen_q_ctas(bs_short, max_q_short, head_num, kv_head_num)
        > num_sms // 2
    ):
        return None

    w_full = (((max_q_len + 127) // 128) * batch_size * head_num + num_sms - 1) // num_sms
    w_long = (((max_q_long + 127) // 128) * bs_long * head_num + num_sms - 1) // num_sms
    if bs_long == 1:
        if max_kv_len < 16384 and max_q_long < 128:
            return None
    else:
        if (
            max_kv_len < 16384
            or w_full <= w_long
            or min(q_long_list) < max_q_long // 2
        ):
            return None

    dev = seq_lens.device
    kv_short_list = [p_list[i] + q_list[i] for i in short_idx]
    kv_long_list = [p_list[i] + q_list[i] for i in long_idx]
    max_kv_short = max(kv_short_list)
    max_kv_long = max(kv_long_list)

    long_first = long_idx == list(range(bs_long))
    short_first = short_idx == list(range(bs_short))
    is_contiguous = long_first or short_first

    if long_first:
        seq_lens_long = seq_lens[:bs_long]
        bt_long = block_tables[:bs_long]
        seq_lens_short = seq_lens[bs_long:]
        bt_short = block_tables[bs_long:]
    elif short_first:
        seq_lens_short = seq_lens[:bs_short]
        bt_short = block_tables[:bs_short]
        seq_lens_long = seq_lens[bs_short:]
        bt_long = block_tables[bs_short:]
    else:
        idx_t = torch.tensor(long_idx + short_idx, dtype=torch.long, device=dev)
        long_idx_t = idx_t[:bs_long]
        short_idx_t = idx_t[bs_long:]
        seq_lens_long = seq_lens.index_select(0, long_idx_t)
        bt_long = block_tables.index_select(0, long_idx_t)
        seq_lens_short = seq_lens.index_select(0, short_idx_t)
        bt_short = block_tables.index_select(0, short_idx_t)

    cu_q_short_vals = [0]
    for ql in q_short_list:
        cu_q_short_vals.append(cu_q_short_vals[-1] + ql)
    cu_q_long_vals = [0]
    for ql in q_long_list:
        cu_q_long_vals.append(cu_q_long_vals[-1] + ql)

    cu_seqlens_short = torch.tensor(cu_q_short_vals, dtype=torch.int32, device=dev)
    cu_seqlens_long = torch.tensor(cu_q_long_vals, dtype=torch.int32, device=dev)
    cu_kv_seqlens_short = torch.zeros(bs_short + 1, dtype=torch.int32, device=dev)
    cu_kv_seqlens_short[1:] = torch.cumsum(
        (seq_lens_short + page_size - 1) // page_size, dim=0, dtype=torch.int32
    )
    cu_kv_seqlens_long = torch.zeros(bs_long + 1, dtype=torch.int32, device=dev)
    cu_kv_seqlens_long[1:] = torch.cumsum(
        (seq_lens_long + page_size - 1) // page_size, dim=0, dtype=torch.int32
    )

    split_meta = None
    if not is_contiguous:
        cu_q_vals = [0]
        for ql in q_list:
            cu_q_vals.append(cu_q_vals[-1] + ql)
        req_head_len = [0] * batch_size
        req_buf0_start = [0] * batch_size
        req_buf1_start = [0] * batch_size
        off0 = 0
        off1 = 0
        long_set = set(long_idx)
        for i, ql in enumerate(q_list):
            if i in long_set:
                req_head_len[i] = ql
                req_buf0_start[i] = off0
                off0 += ql
            else:
                req_head_len[i] = 0
                req_buf1_start[i] = off1
                off1 += ql
        split_meta = torch.tensor(
            cu_q_vals + req_head_len + req_buf0_start + req_buf1_start,
            dtype=torch.int32,
            device=dev,
        )

    short_plan = _HomogeneousPrefillPlan(
        batch_size=bs_short,
        total_tokens=sum(q_short_list),
        max_q_len=max_q_short,
        max_kv_len=max_kv_short,
        seq_lens=seq_lens_short,
        block_tables=bt_short,
        cu_seqlens=cu_seqlens_short,
        cu_kv_seqlens=cu_kv_seqlens_short,
        mode="forgen",
    )
    long_plan = _build_homogeneous_prefill_plan(
        batch_size=bs_long,
        q_list=q_long_list,
        max_q_len=max_q_long,
        max_kv_len=max_kv_long,
        seq_lens=seq_lens_long,
        block_tables=bt_long,
        cu_seqlens=cu_seqlens_long,
        cu_kv_seqlens=cu_kv_seqlens_long,
        page_size=page_size,
        head_num=head_num,
        kv_head_num=kv_head_num,
        num_sms=num_sms,
    )
    if long_plan is None:
        long_plan = _HomogeneousPrefillPlan(
            batch_size=bs_long,
            total_tokens=sum(q_long_list),
            max_q_len=max_q_long,
            max_kv_len=max_kv_long,
            seq_lens=seq_lens_long,
            block_tables=bt_long,
            cu_seqlens=cu_seqlens_long,
            cu_kv_seqlens=cu_kv_seqlens_long,
            mode="ctx",
        )

    return _ReqSplitPlan(
        batch_size=batch_size,
        total_tokens=sum(q_list),
        total_long_tokens=sum(q_long_list),
        total_short_tokens=sum(q_short_list),
        is_contiguous=is_contiguous,
        long_first=long_first,
        split_meta=split_meta,
        short_plan=short_plan,
        long_plan=long_plan,
    )


# ---------------------------------------------------------------------------
# Op classes (low-level prepare + forward)
# ---------------------------------------------------------------------------


class FlashInferTRTLLMPrefillOp(object):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
    ):
        self.attn_configs = attn_configs
        self.head_dim = attn_configs.size_per_head
        self.head_num = attn_configs.head_num
        self.scaling = self.head_dim**-0.5
        self.local_head_num = attn_configs.head_num
        self.local_head_kv_num = attn_configs.kv_head_num
        self.seq_size_per_block = attn_configs.kernel_tokens_per_block
        self.default_out_dtype = _resolve_scalar_type(
            getattr(attn_configs, "dtype", None), torch.bfloat16
        )
        self.workspace_buffer = get_trt_workspace_buffer()
        self.num_sms = (
            _get_device_num_sms(self.workspace_buffer.device)
            if self.workspace_buffer.is_cuda
            else 0
        )

    def __del__(self):
        release_trt_workspace_buffer(self.workspace_buffer)

    def support(self, attention_inputs: PyAttentionInputs):
        return _prefill_op_support(attention_inputs)

    def prepare(self, attention_inputs: PyAttentionInputs) -> FlashInferTRTLLMParams:
        src_prefix = attention_inputs.prefix_lengths
        src_input = attention_inputs.input_lengths
        target_dtype = src_input.dtype
        if (
            src_prefix.is_cuda
            and src_prefix.dtype == target_dtype
            and src_prefix.is_contiguous()
        ):
            prefix_lengths = src_prefix
        else:
            prefix_lengths = torch.empty_like(
                src_prefix,
                device="cuda",
                dtype=target_dtype,
            )
            prefix_lengths.copy_(src_prefix, non_blocking=True)
        if src_input.is_cuda and src_input.is_contiguous():
            input_lengths = src_input
        else:
            input_lengths = torch.empty_like(
                src_input,
                device="cuda",
                dtype=target_dtype,
            )
            input_lengths.copy_(src_input, non_blocking=True)
        sequence_lengths = input_lengths + prefix_lengths
        page_size = self.seq_size_per_block
        page_per_seq = (sequence_lengths + page_size - 1) // page_size
        batch_size = src_input.size(0)
        cu_kv_seqlens = torch.zeros(
            batch_size + 1,
            device="cuda",
            dtype=target_dtype,
        )
        cu_kv_seqlens[1:] = torch.cumsum(page_per_seq, dim=0, dtype=torch.int32)
        is_cuda_graph = bool(getattr(attention_inputs, "is_cuda_graph", False))

        q_list: Optional[list[int]] = None
        p_list: Optional[list[int]] = None
        if batch_size == 0:
            max_q_len = 0
            max_kv_len = 0
        elif not src_input.is_cuda and not src_prefix.is_cuda:
            if batch_size == 1:
                max_q_len = int(src_input.item())
                pfx0 = int(src_prefix.item())
                max_kv_len = max_q_len + pfx0
                q_list = [max_q_len]
                p_list = [pfx0]
            elif batch_size <= 64:
                q_list = src_input.tolist()
                p_list = src_prefix.tolist()
                max_q_len = int(max(q_list))
                max_kv_len = int(max(q + p for q, p in zip(q_list, p_list)))
            else:
                max_q_len = int(src_input.max().item())
                max_kv_len = int((src_prefix + src_input).max().item())
        else:
            total_tokens = int(getattr(attention_inputs, "total_tokens", 0) or 0)
            total_kv = int(
                getattr(attention_inputs, "context_total_kv_length", 0) or 0
            )
            single_eager_exact_q = (
                batch_size == 1
                and not is_cuda_graph
                and not getattr(attention_inputs, "is_s_padded", False)
                and getattr(attention_inputs, "context_parallel_info", None) is None
                and total_tokens > 0
            )
            # When prefix_lengths is CUDA-resident on non-sparse models, PyWrappedModel
            # skips the synchronous prefix sum and reports context_total_kv_length == total_tokens.
            # Only trust total_kv directly when prefix_lengths is on CPU or total_kv > total_tokens.
            has_exact_total_kv = (
                (not src_prefix.is_cuda and total_kv >= total_tokens)
                or total_kv > total_tokens
            )
            if single_eager_exact_q and has_exact_total_kv:
                max_q_len = total_tokens
                max_kv_len = total_kv
                q_list = [max_q_len]
                p_list = [max_kv_len - max_q_len]
            elif single_eager_exact_q:
                max_q_len = total_tokens
                max_kv_len = int(sequence_lengths[0].item())
                q_list = [max_q_len]
                p_list = [max(0, max_kv_len - max_q_len)]
            elif not src_input.is_cuda and not src_prefix.is_cuda:
                max_q_len = _host_max_int(src_input)
                max_kv_len = _host_max_int(src_prefix + src_input)
            elif not src_input.is_cuda:
                if batch_size == 1:
                    max_q_len = int(src_input.item())
                    q_list = [max_q_len]
                    max_kv_len = int(sequence_lengths[0].item())
                    p_list = [max(0, max_kv_len - max_q_len)]
                elif not is_cuda_graph and batch_size <= 64:
                    q_list = src_input.tolist()
                    p_list = prefix_lengths.tolist()
                    max_q_len = int(max(q_list))
                    max_kv_len = int(max(q + p for q, p in zip(q_list, p_list)))
                else:
                    max_q_len = _host_max_int(src_input)
                    max_kv_len = int(sequence_lengths.max().item())
            elif not is_cuda_graph and 1 < batch_size <= 64:
                qp = torch.cat([input_lengths, prefix_lengths]).tolist()
                q_list = qp[:batch_size]
                p_list = qp[batch_size:]
                max_q_len = int(max(q_list))
                max_kv_len = int(max(q + p for q, p in zip(q_list, p_list)))
            else:
                q_red = input_lengths[0] if batch_size == 1 else input_lengths.max()
                kv_red = (
                    sequence_lengths[0] if batch_size == 1 else sequence_lengths.max()
                )
                q_val, kv_val = torch.stack([q_red, kv_red]).tolist()
                max_q_len = int(q_val)
                max_kv_len = int(kv_val)
                if batch_size == 1:
                    q_list = [max_q_len]
                    p_list = [max(0, max_kv_len - max_q_len)]

        # Plan SM100/SM103 long-prefix prefill execution:
        # - Direct / 2-chunk ForGen MultiCtasKv when KV split count >= 2..4
        # - Wave-aligned Context head + ForGen tail (batch_size == 1 and >= 2)
        # - Mixed/jagged batch request partitioning (long prefills vs short ForGen batch)
        q_split_head = 0
        seq_lens_head = None
        max_kv_len_head = 0
        cu_seqlens_head = None
        cu_kv_seqlens_head = None
        cu_seqlens_tail = None
        prefill_plan: Optional[object] = None
        is_causal = bool(getattr(self.attn_configs, "is_causal", True))
        can_plan_long_prefix = (
            is_causal
            and not is_cuda_graph
            and self.num_sms > 0
            and max_q_len > 0
            and max_kv_len >= 8192
            and not getattr(attention_inputs, "is_s_padded", False)
            and getattr(attention_inputs, "context_parallel_info", None) is None
        )
        if can_plan_long_prefix:
            # First try direct/wave homogeneous plan; for multi-request batches that exceed
            # ForGen MultiCtasKv capacity, also check mixed-length request partitioning.
            if (
                batch_size >= 2
                and _forgen_q_ctas(
                    batch_size,
                    max_q_len,
                    self.local_head_num,
                    self.local_head_kv_num,
                )
                > self.num_sms // 2
            ):
                prefill_plan = _build_req_split_plan(
                    batch_size=batch_size,
                    q_list=q_list,
                    p_list=p_list,
                    max_q_len=max_q_len,
                    max_kv_len=max_kv_len,
                    seq_lens=sequence_lengths,
                    block_tables=attention_inputs.kv_cache_kernel_block_id_device,
                    cu_seqlens=attention_inputs.cu_seqlens_device,
                    page_size=page_size,
                    head_num=self.local_head_num,
                    kv_head_num=self.local_head_kv_num,
                    num_sms=self.num_sms,
                )
            if prefill_plan is None:
                hom_plan = _build_homogeneous_prefill_plan(
                    batch_size=batch_size,
                    q_list=q_list,
                    max_q_len=max_q_len,
                    max_kv_len=max_kv_len,
                    seq_lens=sequence_lengths,
                    block_tables=attention_inputs.kv_cache_kernel_block_id_device,
                    cu_seqlens=attention_inputs.cu_seqlens_device,
                    cu_kv_seqlens=cu_kv_seqlens,
                    page_size=page_size,
                    head_num=self.local_head_num,
                    kv_head_num=self.local_head_kv_num,
                    num_sms=self.num_sms,
                )
                if hom_plan is not None:
                    prefill_plan = hom_plan
                    if batch_size == 1 and hom_plan.mode == "single_wave":
                        q_split_head = hom_plan.q_split_head
                        seq_lens_head = hom_plan.seq_lens_head
                        max_kv_len_head = hom_plan.max_kv_len_head
                        cu_seqlens_head = hom_plan.cu_seqlens_head
                        cu_kv_seqlens_head = hom_plan.cu_kv_seqlens_head
                        cu_seqlens_tail = hom_plan.tail_plan.cu_seqlens

        return FlashInferTRTLLMParams(
            batch_size=batch_size,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            seq_lens=sequence_lengths,
            input_lens=attention_inputs.input_lengths,
            block_tables=attention_inputs.kv_cache_kernel_block_id_device,
            cu_seqlens=attention_inputs.cu_seqlens_device,
            cu_kv_seqlens=cu_kv_seqlens,
            prefix_lens=prefix_lengths,
            out_dtype=_resolve_scalar_type(
                attention_inputs.dtype, self.default_out_dtype
            ),
            is_cuda_graph=is_cuda_graph,
            q_split_head=q_split_head,
            seq_lens_head=seq_lens_head,
            max_kv_len_head=max_kv_len_head,
            cu_seqlens_head=cu_seqlens_head,
            cu_kv_seqlens_head=cu_kv_seqlens_head,
            cu_seqlens_tail=cu_seqlens_tail,
            prefill_plan=prefill_plan,
        )

    def _run_forgen_call(
        self,
        q: torch.Tensor,
        kv_cache: LayerKVCache,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_kv_len: int,
        max_q_len: int,
        cu_seqlens: torch.Tensor,
        bmm1_scale: float,
        bmm2_scale: float,
        o_type: torch.dtype,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache.kv_cache_base,
            workspace_buffer=self.workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max(max_kv_len, max_q_len),
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=-1,
            sinks=None,
            out=out,
            out_dtype=o_type,
            q_len_per_req=None,
            max_q_len=max_q_len,
            cum_seq_lens_q=cu_seqlens,
        )

    def _run_context_call(
        self,
        q: torch.Tensor,
        kv_cache: LayerKVCache,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        batch_size: int,
        cu_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        bmm1_scale: float,
        bmm2_scale: float,
        o_type: torch.dtype,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=kv_cache.kv_cache_base,
            workspace_buffer=self.workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            batch_size=batch_size,
            cum_seq_lens_q=cu_seqlens,
            cum_seq_lens_kv=cu_kv_seqlens,
            window_left=-1,
            sinks=None,
            out=out,
            out_dtype=o_type,
        )

    def _run_single_forgen_tail(
        self,
        q_slice: torch.Tensor,
        o_slice: torch.Tensor,
        kv_cache: LayerKVCache,
        tail_plan: _SingleForGenTailPlan,
        bmm1_scale: float,
        bmm2_scale: float,
        o_type: torch.dtype,
    ) -> None:
        c1 = tail_plan.chunk1_q
        if c1 <= 0:
            self._run_forgen_call(
                q_slice,
                kv_cache,
                tail_plan.block_tables,
                tail_plan.seq_lens,
                tail_plan.max_kv,
                tail_plan.total_q,
                tail_plan.cu_seqlens,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=o_slice,
            )
            return

        c2 = tail_plan.total_q - c1
        self._run_forgen_call(
            q_slice[:c1],
            kv_cache,
            tail_plan.block_tables,
            tail_plan.seq_lens_chunk1,
            tail_plan.max_kv_chunk1,
            c1,
            tail_plan.cu_seqlens_pair[:2],
            bmm1_scale,
            bmm2_scale,
            o_type,
            out=o_slice[:c1],
        )
        self._run_forgen_call(
            q_slice[c1:],
            kv_cache,
            tail_plan.block_tables,
            tail_plan.seq_lens,
            tail_plan.max_kv,
            c2,
            tail_plan.cu_seqlens_pair[2:],
            bmm1_scale,
            bmm2_scale,
            o_type,
            out=o_slice[c1:],
        )

    def _execute_homogeneous_plan(
        self,
        q: torch.Tensor,
        kv_cache: LayerKVCache,
        plan: _HomogeneousPrefillPlan,
        bmm1_scale: float,
        bmm2_scale: float,
        o_type: torch.dtype,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mode = plan.mode
        if mode == "forgen":
            return self._run_forgen_call(
                q,
                kv_cache,
                plan.block_tables,
                plan.seq_lens,
                plan.max_kv_len,
                plan.max_q_len,
                plan.cu_seqlens,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=out,
            )
        if mode == "single_2ch":
            o = (
                out
                if out is not None
                else torch.empty(
                    (q.shape[0], self.local_head_num, self.head_dim),
                    dtype=o_type,
                    device=q.device,
                )
            )
            self._run_single_forgen_tail(
                q, o, kv_cache, plan.tail_plan, bmm1_scale, bmm2_scale, o_type
            )
            return o
        if mode == "single_wave":
            o = (
                out
                if out is not None
                else torch.empty(
                    (q.shape[0], self.local_head_num, self.head_dim),
                    dtype=o_type,
                    device=q.device,
                )
            )
            q_head = plan.q_split_head
            self._run_context_call(
                q[:q_head],
                kv_cache,
                plan.block_tables,
                plan.seq_lens_head,
                q_head,
                plan.max_kv_len_head,
                1,
                plan.cu_seqlens_head,
                plan.cu_kv_seqlens_head,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=o[:q_head],
            )
            self._run_single_forgen_tail(
                q[q_head:],
                o[q_head:],
                kv_cache,
                plan.tail_plan,
                bmm1_scale,
                bmm2_scale,
                o_type,
            )
            return o
        if mode == "batch_wave":
            bw = plan.batch_wave_plan
            o = (
                out
                if out is not None
                else torch.empty(
                    (q.shape[0], self.local_head_num, self.head_dim),
                    dtype=o_type,
                    device=q.device,
                )
            )
            q_h = torch.empty(
                (bw.total_head_tokens, self.local_head_num, self.head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            q_t = torch.empty(
                (bw.total_tail_tokens, self.local_head_num, self.head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            o_h = torch.empty(
                (bw.total_head_tokens, self.local_head_num, self.head_dim),
                dtype=o_type,
                device=q.device,
            )
            o_t = torch.empty(
                (bw.total_tail_tokens, self.local_head_num, self.head_dim),
                dtype=o_type,
                device=q.device,
            )
            row_stride = self.local_head_num * self.head_dim
            grid = (
                bw.total_tokens,
                triton.cdiv(row_stride, _SPLIT_COPY_BLOCK_COLS),
            )
            _split_qo_two_groups_kernel[grid](
                q,
                q_h,
                q_t,
                bw.split_meta,
                bw.batch_size,
                row_stride,
                BLOCK_C=_SPLIT_COPY_BLOCK_COLS,
            )
            self._run_context_call(
                q_h,
                kv_cache,
                bw.block_tables,
                bw.seq_lens_head,
                plan.q_split_head,
                bw.max_kv_head,
                bw.batch_size,
                bw.cu_seqlens_head,
                bw.cu_kv_seqlens_head,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=o_h,
            )
            self._run_forgen_call(
                q_t,
                kv_cache,
                bw.block_tables,
                bw.seq_lens_tail,
                bw.max_kv_tail,
                bw.max_q_tail,
                bw.cu_seqlens_tail,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=o_t,
            )
            _merge_o_two_groups_kernel[grid](
                o,
                o_h,
                o_t,
                bw.split_meta,
                bw.batch_size,
                row_stride,
                BLOCK_C=_SPLIT_COPY_BLOCK_COLS,
            )
            return o
        return self._run_context_call(
            q,
            kv_cache,
            plan.block_tables,
            plan.seq_lens,
            plan.max_q_len,
            plan.max_kv_len,
            plan.batch_size,
            plan.cu_seqlens,
            plan.cu_kv_seqlens,
            bmm1_scale,
            bmm2_scale,
            o_type,
            out=out,
        )

    def _execute_req_split_plan(
        self,
        q: torch.Tensor,
        kv_cache: LayerKVCache,
        plan: _ReqSplitPlan,
        bmm1_scale: float,
        bmm2_scale: float,
        o_type: torch.dtype,
    ) -> torch.Tensor:
        o = torch.empty(
            (q.shape[0], self.local_head_num, self.head_dim),
            dtype=o_type,
            device=q.device,
        )
        if plan.is_contiguous:
            if plan.long_first:
                n_l = plan.total_long_tokens
                self._execute_homogeneous_plan(
                    q[:n_l],
                    kv_cache,
                    plan.long_plan,
                    bmm1_scale,
                    bmm2_scale,
                    o_type,
                    out=o[:n_l],
                )
                self._execute_homogeneous_plan(
                    q[n_l:],
                    kv_cache,
                    plan.short_plan,
                    bmm1_scale,
                    bmm2_scale,
                    o_type,
                    out=o[n_l:],
                )
            else:
                n_s = plan.total_short_tokens
                self._execute_homogeneous_plan(
                    q[:n_s],
                    kv_cache,
                    plan.short_plan,
                    bmm1_scale,
                    bmm2_scale,
                    o_type,
                    out=o[:n_s],
                )
                self._execute_homogeneous_plan(
                    q[n_s:],
                    kv_cache,
                    plan.long_plan,
                    bmm1_scale,
                    bmm2_scale,
                    o_type,
                    out=o[n_s:],
                )
            return o

        q_l = torch.empty(
            (plan.total_long_tokens, self.local_head_num, self.head_dim),
            dtype=q.dtype,
            device=q.device,
        )
        q_s = torch.empty(
            (plan.total_short_tokens, self.local_head_num, self.head_dim),
            dtype=q.dtype,
            device=q.device,
        )
        o_l = torch.empty(
            (plan.total_long_tokens, self.local_head_num, self.head_dim),
            dtype=o_type,
            device=q.device,
        )
        o_s = torch.empty(
            (plan.total_short_tokens, self.local_head_num, self.head_dim),
            dtype=o_type,
            device=q.device,
        )
        row_stride = self.local_head_num * self.head_dim
        grid = (
            plan.total_tokens,
            triton.cdiv(row_stride, _SPLIT_COPY_BLOCK_COLS),
        )
        _split_qo_two_groups_kernel[grid](
            q,
            q_l,
            q_s,
            plan.split_meta,
            plan.batch_size,
            row_stride,
            BLOCK_C=_SPLIT_COPY_BLOCK_COLS,
        )
        self._execute_homogeneous_plan(
            q_l,
            kv_cache,
            plan.long_plan,
            bmm1_scale,
            bmm2_scale,
            o_type,
            out=o_l,
        )
        self._execute_homogeneous_plan(
            q_s,
            kv_cache,
            plan.short_plan,
            bmm1_scale,
            bmm2_scale,
            o_type,
            out=o_s,
        )
        _merge_o_two_groups_kernel[grid](
            o,
            o_l,
            o_s,
            plan.split_meta,
            plan.batch_size,
            row_stride,
            BLOCK_C=_SPLIT_COPY_BLOCK_COLS,
        )
        return o

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_params: FlashInferTRTLLMParams,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        dtype = kv_cache.kv_cache_base.dtype
        q_type = q.dtype
        if q_type != dtype:
            q = q.to(dtype)
        o_type = out_dtype or (
            q_type
            if q_type in (torch.bfloat16, torch.float16, torch.float32)
            else (fmha_params.out_dtype or self.default_out_dtype)
        )
        q = q.contiguous().view(-1, self.local_head_num, self.head_dim)
        q_scale = 1.0
        k_scale = 1.0
        bmm1_scale = q_scale * k_scale * self.scaling
        bmm2_scale = 1.0
        if kv_cache:
            kv_cache.kv_cache_base = kv_cache.kv_cache_base.view(
                kv_cache.kv_cache_base.shape[0],
                2,
                self.local_head_kv_num,
                self.seq_size_per_block,
                self.head_dim,
            )

        is_cuda_graph = bool(getattr(fmha_params, "is_cuda_graph", False))
        is_causal = bool(getattr(self.attn_configs, "is_causal", True))
        can_use_forgen_plan = (
            is_causal
            and not is_cuda_graph
            and q.is_cuda
            and kv_cache is not None
            and kv_cache.kv_cache_base.is_cuda
            and dtype in _FORGEN_PREFILL_KV_DTYPES
        )
        prefill_plan = getattr(fmha_params, "prefill_plan", None)
        if can_use_forgen_plan and prefill_plan is not None:
            if isinstance(prefill_plan, _ReqSplitPlan):
                if q.shape[0] == prefill_plan.total_tokens:
                    o = self._execute_req_split_plan(
                        q, kv_cache, prefill_plan, bmm1_scale, bmm2_scale, o_type
                    )
                    return o.view(-1, self.local_head_num * self.head_dim)
            elif isinstance(prefill_plan, _HomogeneousPrefillPlan):
                if (
                    prefill_plan.total_tokens == 0
                    or q.shape[0] == prefill_plan.total_tokens
                ):
                    o = self._execute_homogeneous_plan(
                        q, kv_cache, prefill_plan, bmm1_scale, bmm2_scale, o_type
                    )
                    return o.view(-1, self.local_head_num * self.head_dim)

        q_split_head = getattr(fmha_params, "q_split_head", 0)
        if (
            can_use_forgen_plan
            and q_split_head > 0
            and fmha_params.batch_size == 1
            and q.shape[0] == fmha_params.max_q_len
        ):
            q_head = q_split_head
            q_tail = q.shape[0] - q_head
            o = torch.empty(
                (q.shape[0], self.local_head_num, self.head_dim),
                dtype=o_type,
                device=q.device,
            )
            self._run_context_call(
                q[:q_head],
                kv_cache,
                fmha_params.block_tables,
                fmha_params.seq_lens_head,
                q_head,
                fmha_params.max_kv_len_head,
                1,
                fmha_params.cu_seqlens_head,
                fmha_params.cu_kv_seqlens_head,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=o[:q_head],
            )
            self._run_forgen_call(
                q[q_head:],
                kv_cache,
                fmha_params.block_tables,
                fmha_params.seq_lens,
                fmha_params.max_kv_len,
                q_tail,
                fmha_params.cu_seqlens_tail,
                bmm1_scale,
                bmm2_scale,
                o_type,
                out=o[q_head:],
            )
            return o.view(-1, self.local_head_num * self.head_dim)

        use_forgen = (
            0 < fmha_params.max_q_len < _DECODE_KERNEL_MAX_Q_LEN
            and fmha_params.max_kv_len > 0
        ) or (
            can_use_forgen_plan
            and self.num_sms > 0
            and fmha_params.max_q_len > 0
            and fmha_params.max_kv_len >= 8192
            and _forgen_q_ctas(
                fmha_params.batch_size,
                fmha_params.max_q_len,
                self.local_head_num,
                self.local_head_kv_num,
            )
            <= self.num_sms // 2
        )
        if use_forgen:
            o = self._run_forgen_call(
                q,
                kv_cache,
                fmha_params.block_tables,
                fmha_params.seq_lens,
                fmha_params.max_kv_len,
                fmha_params.max_q_len,
                fmha_params.cu_seqlens,
                bmm1_scale,
                bmm2_scale,
                o_type,
            )
        else:
            o = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                query=q,
                kv_cache=kv_cache.kv_cache_base,
                workspace_buffer=self.workspace_buffer,
                block_tables=fmha_params.block_tables,
                seq_lens=fmha_params.seq_lens,
                max_q_len=fmha_params.max_q_len,
                max_kv_len=fmha_params.max_kv_len,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                batch_size=fmha_params.batch_size,
                cum_seq_lens_q=fmha_params.cu_seqlens,
                cum_seq_lens_kv=fmha_params.cu_kv_seqlens,
                window_left=-1,
                # TODO: add attention_sink operation or nvfp4 scale factor if needed
                sinks=None,
                out_dtype=o_type,  # model_runner.dtype
            )

        return o.view(-1, self.local_head_num * self.head_dim)


class FlashInferTRTLLMDecodeOp(object):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
    ):
        self.attn_configs = attn_configs
        self.head_dim = attn_configs.size_per_head
        self.head_num = attn_configs.head_num
        self.scaling = self.head_dim**-0.5
        self.seq_size_per_block = attn_configs.kernel_tokens_per_block
        self.local_head_num = attn_configs.head_num
        self.local_head_kv_num = attn_configs.kv_head_num
        self.default_out_dtype = _resolve_scalar_type(
            getattr(attn_configs, "dtype", None), torch.bfloat16
        )
        self.workspace_buffer = get_trt_workspace_buffer()

    def __del__(self):
        release_trt_workspace_buffer(self.workspace_buffer)

    def support(self, attention_inputs: PyAttentionInputs):
        return _decode_op_support(attention_inputs)

    def prepare(self, attention_inputs: PyAttentionInputs) -> FlashInferTRTLLMParams:
        if not attention_inputs.is_prefill:
            src_seq = attention_inputs.sequence_lengths
            batch_size = src_seq.size(0)
            if src_seq.is_cuda:
                sequence_lengths = src_seq + 1
                max_seq_len = (
                    (int((src_seq[0] if batch_size == 1 else src_seq.max()).item()) + 1)
                    if batch_size > 0
                    else 1
                )
            else:
                # need transfer to cuda, cuda graph can capture the add
                sequence_lengths = torch.empty_like(
                    src_seq,
                    device="cuda",
                    dtype=src_seq.dtype,
                )
                sequence_lengths.copy_(src_seq, non_blocking=True).add_(1)
                max_seq_len = (_host_max_int(src_seq) + 1) if batch_size > 0 else 1
            return FlashInferTRTLLMParams(
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                seq_lens=sequence_lengths,
                block_tables=attention_inputs.kv_cache_kernel_block_id_device,
                out_dtype=_resolve_scalar_type(
                    attention_inputs.dtype, self.default_out_dtype
                ),
            )
        else:
            src_input = attention_inputs.input_lengths
            src_prefix = attention_inputs.prefix_lengths
            batch_size = src_prefix.size(0)
            if src_prefix.is_cuda and src_prefix.is_contiguous():
                prefix_lengths_cuda = src_prefix
            else:
                prefix_lengths_cuda = torch.empty_like(
                    src_prefix,
                    device="cuda",
                    dtype=src_prefix.dtype,
                )
                prefix_lengths_cuda.copy_(src_prefix, non_blocking=True)

            cached_info = _get_cached_input_lengths_info(src_input)
            if cached_info is not None:
                q_len = cached_info[0]
                if batch_size == 0:
                    max_prefix = 0
                elif not src_prefix.is_cuda:
                    max_prefix = _host_max_int(src_prefix)
                else:
                    max_prefix = int(
                        (src_prefix[0] if batch_size == 1 else src_prefix.max()).item()
                    )
            elif not src_input.is_cuda:
                q_len = (
                    int(src_input.item())
                    if src_input.numel() == 1
                    else int(src_input[0].item())
                )
                if batch_size == 0:
                    max_prefix = 0
                elif not src_prefix.is_cuda:
                    max_prefix = _host_max_int(src_prefix)
                else:
                    max_prefix = int(
                        (src_prefix[0] if batch_size == 1 else src_prefix.max()).item()
                    )
            elif not src_prefix.is_cuda:
                q_len = int(
                    (src_input if src_input.numel() == 1 else src_input[0]).item()
                )
                max_prefix = _host_max_int(src_prefix) if batch_size > 0 else 0
            else:
                q_red = src_input.reshape(()) if src_input.numel() == 1 else src_input[0]
                if batch_size == 0:
                    q_len = int(q_red.item())
                    max_prefix = 0
                else:
                    p_red = src_prefix[0] if batch_size == 1 else src_prefix.max()
                    q_val, p_val = torch.stack([q_red, p_red]).tolist()
                    q_len = int(q_val)
                    max_prefix = int(p_val)

            sequence_lengths = prefix_lengths_cuda + q_len
            return FlashInferTRTLLMParams(
                batch_size=batch_size,
                max_seq_len=max_prefix + q_len,
                seq_lens=sequence_lengths,
                block_tables=attention_inputs.kv_cache_kernel_block_id_device,
                prefix_lens=prefix_lengths_cuda,
                out_dtype=_resolve_scalar_type(
                    attention_inputs.dtype, self.default_out_dtype
                ),
            )

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_params: FlashInferTRTLLMParams,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        dtype = kv_cache.kv_cache_base.dtype
        q_type = q.dtype
        if q_type != dtype:
            q = q.to(dtype)
        o_type = out_dtype or (
            q_type
            if q_type in (torch.bfloat16, torch.float16, torch.float32)
            else (fmha_params.out_dtype or self.default_out_dtype)
        )

        q = q.contiguous().view(-1, self.local_head_num, self.head_dim)
        q_scale = 1.0
        k_scale = 1.0
        bmm1_scale = q_scale * k_scale * self.scaling
        bmm2_scale = 1.0
        # sink: additional value per head in the denominator of the softmax.
        if kv_cache:
            kv_cache.kv_cache_base = kv_cache.kv_cache_base.view(
                kv_cache.kv_cache_base.shape[0],
                2,
                self.local_head_kv_num,
                self.seq_size_per_block,
                self.head_dim,
            )

        # Call TRT-LLM kernel
        # raw_out: like q, [bs, acc_q_len, num_q_heads, head_dim] but with output dtype
        o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache.kv_cache_base,
            workspace_buffer=self.workspace_buffer,
            block_tables=fmha_params.block_tables,
            seq_lens=fmha_params.seq_lens,
            max_seq_len=fmha_params.max_seq_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=-1,
            # TODO: add attention_sink operation or nvfp4 scale factor if needed
            sinks=None,
            out_dtype=o_type,  # model_runner.dtype
            q_len_per_req=q.shape[0] // fmha_params.seq_lens.shape[0],
        )
        return o.view(-1, self.local_head_num * self.head_dim)


# ---------------------------------------------------------------------------
# Impl classes (CUDA-graph-aware wrappers)
# ---------------------------------------------------------------------------


def _prepare_prefill_rope_cache(
    rope_op: FusedRopeKVCachePrefillOpQOut,
    attn_configs: AttentionConfigs,
    attn_inputs: PyAttentionInputs,
    max_kv_len: Optional[int] = None,
) -> Optional[torch.Tensor]:
    rope_config = attn_configs.rope_config
    if rope_config.style not in (RopeStyle.Base, RopeStyle.Yarn):
        return None
    cache = get_rope_cache_once(rope_config, attn_configs.max_seq_len)
    if not check_rope_cache(rope_config, cache):
        return None
    data = cache.data
    if attn_inputs.is_cuda_graph:
        if max_kv_len is not None and max_kv_len > 0:
            required = int(max_kv_len)
        else:
            required = int(
                (attn_inputs.input_lengths + attn_inputs.prefix_lengths).max().item()
            )
        if data.shape[0] < min(required, attn_configs.max_seq_len):
            raise RuntimeError("RoPE cache does not cover real request positions")
        if required > data.shape[0]:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare scratch RoPE storage before graph capture")
            data = torch.cat(
                (data, data[-1:].expand(required - data.shape[0], -1)), dim=0
            )
        rope_op._graph_rope_cache = data
    return data


def _can_run_fused_rope_fp8_runtime(
    qkv: torch.Tensor,
    kv_cache: Optional[LayerKVCache],
    block_tables: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
) -> bool:
    return (
        kv_cache is not None
        and kv_cache.kv_cache_base.dtype == torch.float8_e4m3fn
        and block_tables is not None
        and block_tables.is_cuda
        and qkv.is_cuda
        and qkv.dim() == 2
        and qkv.stride(1) == 1
        and qkv.dtype in (torch.bfloat16, torch.float16)
        and (
            position_ids is None
            or position_ids.numel() == 0
            or (
                position_ids.is_cuda
                and position_ids.is_contiguous()
                and position_ids.dtype == torch.int32
            )
        )
    )


class FlashInferTRTLLMPrefillImpl(FMHAImplBase):
    requires_host_mirrors = False

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.attn_configs = attn_configs
        self.fmha_impl = FlashInferTRTLLMPrefillOp(attn_configs)
        self.rope_kvcache_impl = FusedRopeKVCachePrefillOpQOut(attn_configs)
        self.attn_inputs = attn_inputs
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self._use_fused_rope_fp8 = (
            self.need_rope_kv_cache
            and attn_configs.kv_cache_dtype == KvCacheDataType.FP8
            and _supports_fused_rope_fp8_config(attn_configs)
            and attn_inputs.kv_cache_kernel_block_id_device is not None
            and attn_inputs.kv_cache_kernel_block_id_device.numel() > 0
        )
        if self._use_fused_rope_fp8:
            self.rope_params = None
            self._fused_rope_cache = _prepare_prefill_rope_cache(
                self.rope_kvcache_impl,
                attn_configs,
                attn_inputs,
                max_kv_len=self.fmha_params.max_kv_len,
            )
            kv_cache_offset = None
        else:
            self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
            self._fused_rope_cache = None
            kv_cache_offset = self.rope_params.kv_cache_offset
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        self._cg = _init_prefill_cg_params(
            self.fmha_params.batch_size,
            attn_inputs.kv_cache_kernel_block_id_device,
            self.fmha_params.seq_lens,
            self.fmha_params.cu_kv_seqlens,
            kv_cache_offset,
            self.fmha_impl.seq_size_per_block,
            skip_kv_offset=self._use_fused_rope_fp8,
        )

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return _prefill_op_support(attn_inputs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int,
    ) -> torch.Tensor:
        out_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16) else None
        if self.need_rope_kv_cache:
            pos_ids = select_prefill_position_ids(self.attn_inputs)
            if getattr(
                self, "_use_fused_rope_fp8", False
            ) and _can_run_fused_rope_fp8_runtime(
                qkv, kv_cache, self.fmha_params.block_tables, pos_ids
            ):
                raw_pfx_dev = getattr(self.attn_inputs, "prefix_lengths_device", None)
                pfx = (
                    raw_pfx_dev
                    if (
                        self.attn_inputs.is_cuda_graph
                        and raw_pfx_dev is not None
                        and raw_pfx_dev.is_cuda
                    )
                    else self.fmha_params.prefix_lens
                )
                rope_cache = _resolve_fused_rope_cache(
                    self.attn_configs,
                    getattr(self, "_fused_rope_cache", None),
                )
                fmha_input = _run_fused_rope_fp8_kvcache(
                    qkv,
                    kv_cache,
                    self.attn_configs,
                    self.fmha_params.block_tables,
                    pfx,
                    self.fmha_params.cu_seqlens,
                    pos_ids,
                    rope_cache,
                    is_prefill=True,
                    uniform_q_len=0,
                )
            else:
                if self.rope_params is None:
                    self.rope_params = self.rope_kvcache_impl.prepare(self.attn_inputs)
                fmha_input = self.rope_kvcache_impl.forward(
                    qkv, kv_cache, self.rope_params
                )
        else:
            fmha_input = qkv

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        return self.fmha_impl.forward(
            fmha_input, kv_cache, self.fmha_params, out_dtype=out_dtype
        )

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        skip_kv_offset = p.kv_cache_offset is None
        kv_offset_arg = (
            p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens
        )
        if 0 < self.fmha_params.max_q_len < _DECODE_KERNEL_MAX_Q_LEN:
            _prepare_cg_spec_decode_kernel[p.grid](
                attn_inputs.prefix_lengths_device,
                attn_inputs.input_lengths_device,
                p.seq_lens,
                attn_inputs.kv_cache_kernel_block_id_device,
                kv_offset_arg,
                p.N,
                p.M,
                p.total_bm,
                BLOCK_SIZE=p.BLOCK_SIZE,
                SKIP_KV_OFFSET=skip_kv_offset,
            )
            return
        _prepare_cg_prefill_kernel[p.grid](
            attn_inputs.input_lengths_device,
            attn_inputs.prefix_lengths_device,
            p.seq_lens,
            p.cu_kv_seqlens,
            attn_inputs.kv_cache_kernel_block_id_device,
            kv_offset_arg,
            p.page_size,
            p.N,
            p.M,
            p.total_bm,
            BLOCK_SIZE=p.BLOCK_SIZE,
            SKIP_KV_OFFSET=skip_kv_offset,
        )


class FlashInferTRTLLMSpecDecodeImpl(FMHAImplBase):
    requires_host_mirrors = False

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = FlashInferTRTLLMDecodeOp(attn_configs)
        self.rope_kvcache_impl = FusedRopeKVCachePrefillOpQOut(attn_configs)
        self.attn_configs = attn_configs
        self.attn_inputs = attn_inputs
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self._use_fused_rope_fp8 = (
            self.need_rope_kv_cache
            and attn_configs.kv_cache_dtype == KvCacheDataType.FP8
            and _supports_fused_rope_fp8_config(attn_configs)
            and attn_inputs.kv_cache_kernel_block_id_device is not None
            and attn_inputs.kv_cache_kernel_block_id_device.numel() > 0
        )
        if self._use_fused_rope_fp8:
            self.rope_params = None
            self._fused_rope_cache = _prepare_prefill_rope_cache(
                self.rope_kvcache_impl,
                attn_configs,
                attn_inputs,
                max_kv_len=self.fmha_params.max_seq_len,
            )
            kv_cache_offset = None
        else:
            self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
            self._fused_rope_cache = None
            kv_cache_offset = self.rope_params.kv_cache_offset
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        self._cg = _init_decode_cg_params(
            self.fmha_params.batch_size,
            attn_inputs.kv_cache_kernel_block_id_device,
            self.fmha_params.seq_lens,
            kv_cache_offset,
            skip_kv_offset=self._use_fused_rope_fp8,
        )

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if attn_configs.use_mla:
            return False
        return _decode_op_support(attn_inputs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int,
    ) -> torch.Tensor:
        out_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16) else None
        if self.need_rope_kv_cache:
            pos_ids = select_prefill_position_ids(self.attn_inputs)
            if getattr(
                self, "_use_fused_rope_fp8", False
            ) and _can_run_fused_rope_fp8_runtime(
                qkv, kv_cache, self.fmha_params.block_tables, pos_ids
            ):
                raw_pfx_dev = getattr(self.attn_inputs, "prefix_lengths_device", None)
                pfx = (
                    raw_pfx_dev
                    if (
                        self.attn_inputs.is_cuda_graph
                        and raw_pfx_dev is not None
                        and raw_pfx_dev.is_cuda
                    )
                    else self.fmha_params.prefix_lens
                )
                rope_cache = _resolve_fused_rope_cache(
                    self.attn_configs,
                    getattr(self, "_fused_rope_cache", None),
                )
                uniform_q_len = (
                    qkv.shape[0] // self.fmha_params.batch_size
                    if self.fmha_params.batch_size > 0
                    else 1
                )
                fmha_input = _run_fused_rope_fp8_kvcache(
                    qkv,
                    kv_cache,
                    self.attn_configs,
                    self.fmha_params.block_tables,
                    pfx,
                    None,
                    pos_ids,
                    rope_cache,
                    is_prefill=True,
                    uniform_q_len=uniform_q_len,
                )
            else:
                if self.rope_params is None:
                    self.rope_params = self.rope_kvcache_impl.prepare(self.attn_inputs)
                fmha_input = self.rope_kvcache_impl.forward(
                    qkv, kv_cache, self.rope_params
                )
        else:
            fmha_input = qkv

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        return self.fmha_impl.forward(
            fmha_input, kv_cache, self.fmha_params, out_dtype=out_dtype
        )

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        skip_kv_offset = p.kv_cache_offset is None
        kv_offset_arg = (
            p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens
        )
        if not attn_inputs.is_prefill:
            _prepare_cg_decode_kernel[p.grid](
                attn_inputs.sequence_lengths_plus_1_device,
                p.seq_lens,
                attn_inputs.kv_cache_kernel_block_id_device,
                kv_offset_arg,
                p.N,
                p.M,
                p.total_bm,
                BLOCK_SIZE=p.BLOCK_SIZE,
                SKIP_KV_OFFSET=skip_kv_offset,
            )
        else:
            _prepare_cg_spec_decode_kernel[p.grid](
                attn_inputs.prefix_lengths_device,
                attn_inputs.input_lengths_device,
                p.seq_lens,
                attn_inputs.kv_cache_kernel_block_id_device,
                kv_offset_arg,
                p.N,
                p.M,
                p.total_bm,
                BLOCK_SIZE=p.BLOCK_SIZE,
                SKIP_KV_OFFSET=skip_kv_offset,
            )


class FlashInferTRTLLMDecodeImpl(FMHAImplBase):

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = FlashInferTRTLLMDecodeOp(attn_configs)
        self.rope_kvcache_impl = FusedRopeKVCacheDecodeOp(attn_configs)
        self.attn_configs = attn_configs
        self.attn_inputs = attn_inputs
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self._use_fused_rope_fp8 = (
            self.need_rope_kv_cache
            and attn_configs.kv_cache_dtype == KvCacheDataType.FP8
            and _supports_fused_rope_fp8_config(attn_configs)
            and attn_inputs.kv_cache_kernel_block_id_device is not None
            and attn_inputs.kv_cache_kernel_block_id_device.numel() > 0
        )
        if self._use_fused_rope_fp8:
            block_ids = attn_inputs.kv_cache_kernel_block_id_device
            self._fused_decode_seq_lens = (
                self.rope_kvcache_impl.refresh_sequence_lengths(
                    attn_inputs,
                    block_ids.device,
                )
            )
            self.rope_params = None
            self._fused_rope_cache = _resolve_fused_rope_cache(attn_configs, None)
            kv_cache_offset = None
        else:
            self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
            self._fused_decode_seq_lens = None
            self._fused_rope_cache = None
            kv_cache_offset = self.rope_params.kv_cache_offset
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        self._cg = _init_decode_cg_params(
            self.fmha_params.batch_size,
            attn_inputs.kv_cache_kernel_block_id_device,
            self.fmha_params.seq_lens,
            kv_cache_offset,
            skip_kv_offset=self._use_fused_rope_fp8,
        )

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if attn_configs.use_mla:
            return False
        return _decode_op_support(attn_inputs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int,
    ) -> torch.Tensor:
        out_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16) else None
        if self.need_rope_kv_cache:
            pos_ids = self.attn_inputs.combo_position_ids
            if getattr(
                self, "_use_fused_rope_fp8", False
            ) and _can_run_fused_rope_fp8_runtime(
                qkv, kv_cache, self.fmha_params.block_tables, pos_ids
            ):
                seq_lens_dev = (
                    self._fused_decode_seq_lens
                    if self._fused_decode_seq_lens is not None
                    else self.rope_params.sequence_lengths
                )
                rope_cache = _resolve_fused_rope_cache(
                    self.attn_configs,
                    getattr(self, "_fused_rope_cache", None),
                )
                fmha_input = _run_fused_rope_fp8_kvcache(
                    qkv,
                    kv_cache,
                    self.attn_configs,
                    self.fmha_params.block_tables,
                    seq_lens_dev,
                    None,
                    pos_ids,
                    rope_cache,
                    is_prefill=False,
                    uniform_q_len=1,
                )
            else:
                if self.rope_params is None:
                    self.rope_params = self.rope_kvcache_impl.prepare(self.attn_inputs)
                fmha_input = self.rope_kvcache_impl.forward(
                    qkv, kv_cache, self.rope_params
                )
        else:
            fmha_input = qkv

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        return self.fmha_impl.forward(
            fmha_input, kv_cache, self.fmha_params, out_dtype=out_dtype
        )

    def _get_fusable_rope_seq_lens_buffer(self) -> Optional[torch.Tensor]:
        if not self.need_rope_kv_cache:
            return None
        buf = getattr(self.rope_kvcache_impl, "_sequence_lengths_device", None)
        if (
            isinstance(buf, torch.Tensor)
            and buf.is_cuda
            and buf.dtype == torch.int32
            and buf.is_contiguous()
            and buf.numel() == self._cg.N
        ):
            return buf
        return None

    @property
    def requires_host_mirrors(self) -> bool:
        return bool(
            self.need_rope_kv_cache and self._get_fusable_rope_seq_lens_buffer() is None
        )

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        skip_kv_offset = p.kv_cache_offset is None
        kv_offset_arg = (
            p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens
        )
        rope_buf = self._get_fusable_rope_seq_lens_buffer()
        src = attn_inputs.sequence_lengths_plus_1_device
        if rope_buf is not None and src is not None and src.is_cuda:
            _prepare_cg_decode_kernel[p.grid](
                src,
                p.seq_lens,
                attn_inputs.kv_cache_kernel_block_id_device,
                kv_offset_arg,
                p.N,
                p.M,
                p.total_bm,
                BLOCK_SIZE=p.BLOCK_SIZE,
                rope_seq_lens_out_ptr=rope_buf,
                HAS_ROPE_SEQ_LENS=True,
                SKIP_KV_OFFSET=skip_kv_offset,
            )
            self._fused_decode_seq_lens = rope_buf
            if self.rope_params is not None:
                self.rope_params.sequence_lengths = rope_buf
            return

        _prepare_cg_decode_kernel[p.grid](
            src,
            p.seq_lens,
            attn_inputs.kv_cache_kernel_block_id_device,
            kv_offset_arg,
            p.N,
            p.M,
            p.total_bm,
            BLOCK_SIZE=p.BLOCK_SIZE,
            SKIP_KV_OFFSET=skip_kv_offset,
        )
        if self.need_rope_kv_cache:
            # The fused kernel above refreshes TRT-LLM metadata but not the
            # separate CUDA buffer captured by the RoPE op.
            seq_lens_dev = self.rope_kvcache_impl.refresh_sequence_lengths(
                attn_inputs, forbid_reallocation=True
            )
            self._fused_decode_seq_lens = seq_lens_dev
            if self.rope_params is not None:
                self.rope_params.sequence_lengths = seq_lens_dev
