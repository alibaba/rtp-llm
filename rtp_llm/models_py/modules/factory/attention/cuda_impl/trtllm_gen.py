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
)

try:
    from rtp_llm.ops.compute_ops import fused_rope_fp8_kvcache as _fused_rope_fp8_kvcache_op
except ImportError:
    _fused_rope_fp8_kvcache_op = None

try:
    from rtp_llm.ops.compute_ops import fused_rope_qk_rmsnorm_fp8_kvcache as _fused_rope_qk_rmsnorm_fp8_kvcache_op
except ImportError:
    _fused_rope_qk_rmsnorm_fp8_kvcache_op = None

DEFAULT_TRT_WORKSPACE_SIZE_MB = 512
_g_trt_workspace_by_device: dict[int, torch.Tensor] = {}
_g_trt_pool_lock = threading.Lock()
_g_input_lengths_support_cache: dict[int, tuple[weakref.ref, int, int, bool]] = {}
_g_support_cache_lock = threading.Lock()
_DECODE_KERNEL_MAX_Q_LEN = 16
_FUSED_ROPE_FP8_STYLES = (RopeStyle.Base, RopeStyle.Yarn, RopeStyle.Mrope)


def _select_host_length_tensor(src: Optional[torch.Tensor], host: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if type(host) is torch.Tensor and not host.is_cuda and host.numel() > 0 and (src is None or host.numel() == src.numel()):
        return host
    return src if (type(src) is torch.Tensor and not src.is_cuda) else None


def _select_length_tensor(src: Optional[torch.Tensor], host: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    picked = _select_host_length_tensor(src, host)
    return picked if picked is not None else src


def _inspect_uniform_q_len(input_lengths: torch.Tensor) -> tuple[int, bool]:
    if not input_lengths.is_cuda:
        if (n := input_lengths.numel()) == 1:
            return int(input_lengths.item()), True
        if n <= 128:
            vals = input_lengths.tolist()
            q0 = int(vals[0])
            return q0, all(v == q0 for v in vals)
        q0 = int(input_lengths[0].item())
        return q0, bool((input_lengths == q0).all().item())
    is_inf = input_lengths.is_inference()
    key, ver = id(input_lengths), input_lengths._version
    if not is_inf:
        with _g_support_cache_lock:
            e = (
                _g_input_lengths_support_cache[key]
                if key in _g_input_lengths_support_cache
                else None
            )
            if e is not None and e[0]() is input_lengths and e[1] == ver:
                return e[2], e[3]
    if input_lengths.numel() == 1:
        q0, is_uniform = int(input_lengths.item()), True
    else:
        q_min, q_max = torch.stack([input_lengths.min(), input_lengths.max()]).tolist()
        q0, is_uniform = int(q_min), (q_min == q_max)
    if not is_inf:
        def _evict(ref, k=key):
            with _g_support_cache_lock:
                cur = (
                    _g_input_lengths_support_cache[k]
                    if k in _g_input_lengths_support_cache
                    else None
                )
                if cur is not None and cur[0] is ref:
                    _g_input_lengths_support_cache.pop(k, None)
        ref = weakref.ref(input_lengths, _evict)
        with _g_support_cache_lock:
            if len(_g_input_lengths_support_cache) >= 256:
                _g_input_lengths_support_cache.clear()
            _g_input_lengths_support_cache[key] = (ref, ver, q0, is_uniform)
    return q0, is_uniform


def _host_max_int(tensor: torch.Tensor) -> int:
    n = tensor.numel()
    return int(tensor.item()) if n == 1 else (int(max(tensor.tolist())) if n <= 64 else int(tensor.max().item()))


def _prefill_op_support(attention_inputs: PyAttentionInputs) -> bool:
    if is_sm12x() or not is_blackwell() or not attention_inputs.is_prefill or attention_inputs.kv_cache_kernel_block_id_device is None:
        return False
    il = _select_length_tensor(attention_inputs.input_lengths, attention_inputs.input_lengths_host)
    return il is not None and il.numel() > 0


def _decode_op_support(attention_inputs: PyAttentionInputs) -> bool:
    if not is_blackwell() or is_sm12x():
        return False
    if not attention_inputs.is_prefill:
        sl = _select_length_tensor(attention_inputs.sequence_lengths, attention_inputs.sequence_lengths_host)
        return sl is not None and sl.numel() > 0
    if attention_inputs.is_cuda_graph and not attention_inputs.is_target_verify:
        return False
    il = _select_length_tensor(attention_inputs.input_lengths, attention_inputs.input_lengths_host)
    if il is None or il.numel() == 0:
        return False
    q0, is_uniform = _inspect_uniform_q_len(il)
    return 0 < q0 < _DECODE_KERNEL_MAX_Q_LEN and is_uniform


def get_trt_workspace_buffer(device: str = "cuda") -> torch.Tensor:
    td = torch.device(device)
    dev_idx = td.index if td.index is not None else torch.cuda.current_device()
    with _g_trt_pool_lock:
        buf = (
            _g_trt_workspace_by_device[dev_idx]
            if dev_idx in _g_trt_workspace_by_device
            else None
        )
        if buf is None:
            buf = torch.zeros(DEFAULT_TRT_WORKSPACE_SIZE_MB * 1024 * 1024, dtype=torch.uint8, device=torch.device("cuda", dev_idx))
            _g_trt_workspace_by_device[dev_idx] = buf
        return buf


def release_trt_workspace_buffer(buffer: Optional[torch.Tensor] = None) -> None:
    del buffer


class FlashInferTRTLLMParams(object):
    def __init__(
        self, batch_size: int, max_q_len: int = 0, max_kv_len: int = 0, max_seq_len: int = 0,
        seq_lens: Optional[torch.Tensor] = None, input_lens: Optional[torch.Tensor] = None,
        block_tables: Optional[torch.Tensor] = None, cu_seqlens: Optional[torch.Tensor] = None,
        cu_kv_seqlens: Optional[torch.Tensor] = None, prefix_lens: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None, is_cuda_graph: bool = False,
    ):
        self.batch_size, self.max_q_len, self.max_kv_len, self.max_seq_len = batch_size, max_q_len, max_kv_len, max_seq_len
        self.seq_lens, self.input_lens, self.block_tables = seq_lens, input_lens, block_tables
        self.cu_seqlens, self.cu_kv_seqlens, self.prefix_lens = cu_seqlens, cu_kv_seqlens, prefix_lens
        self.out_dtype, self.is_cuda_graph = out_dtype, is_cuda_graph


def _resolve_scalar_type(dtype, fallback: Optional[torch.dtype] = None) -> Optional[torch.dtype]:
    if type(dtype) is torch.dtype:
        return dtype
    try:
        if (r := get_scalar_type(dtype)) in (torch.bfloat16, torch.float16, torch.float32):
            return r
    except Exception:
        pass
    return fallback


def _supports_fused_rope_fp8_config(attn_configs: AttentionConfigs) -> bool:
    if _fused_rope_fp8_kvcache_op is None or not attn_configs.need_rope_kv_cache or attn_configs.use_logn_attn:
        return False
    rc = attn_configs.rope_config
    if rc.style not in _FUSED_ROPE_FP8_STYLES or rc.dim < 0 or rc.dim > attn_configs.size_per_head or (rc.dim % 2) != 0 or (attn_configs.size_per_head % 2) != 0 or attn_configs.kernel_tokens_per_block <= 0:
        return False
    return rc.style != RopeStyle.Yarn or check_rope_cache(rc, get_rope_cache_once(rc, attn_configs.max_seq_len))


def _resolve_fused_rope_cache(attn_configs: AttentionConfigs, graph_cache: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    rc = attn_configs.rope_config
    if rc.style not in (RopeStyle.Base, RopeStyle.Yarn):
        return None
    if graph_cache is not None:
        return graph_cache
    rope_cache = get_rope_cache_once(rc, attn_configs.max_seq_len)
    return rope_cache.data if check_rope_cache(rc, rope_cache) else None


def _view_kv_cache_5d(kv_cache: LayerKVCache, attn_configs: AttentionConfigs) -> torch.Tensor:
    kv5 = kv_cache.kv_cache_base.view(kv_cache.kv_cache_base.shape[0], 2, attn_configs.kv_head_num, attn_configs.kernel_tokens_per_block, attn_configs.size_per_head)
    kv_cache.kv_cache_base = kv5
    return kv5


def _fused_rope_common_kwargs(attn_configs: AttentionConfigs, *, is_prefill: bool, uniform_q_len: int) -> dict[str, object]:
    rc = attn_configs.rope_config
    return {
        "head_num": attn_configs.head_num, "kv_head_num": attn_configs.kv_head_num, "head_dim": attn_configs.size_per_head,
        "page_size": attn_configs.kernel_tokens_per_block, "is_prefill": is_prefill, "uniform_q_len": uniform_q_len,
        "rope_style": int(rc.style), "rope_dim": rc.dim, "rope_base": float(rc.base), "rope_scale": float(rc.scale),
        "rope_offset": int(rc.offset), "rope_index_factor": int(rc.index_factor), "rope_mrope_dim1": int(rc.mrope_dim1),
        "rope_mrope_dim2": int(rc.mrope_dim2), "rope_mrope_dim3": int(rc.mrope_dim3), "mrope_interleaved": bool(rc.mrope_interleaved),
    }


def _run_fused_rope_fp8_kvcache(
    qkv: torch.Tensor, kv_cache: LayerKVCache, attn_configs: AttentionConfigs, block_tables: torch.Tensor,
    seq_lens: Optional[torch.Tensor], cu_seqlens: Optional[torch.Tensor], position_ids: Optional[torch.Tensor],
    rope_cache: Optional[torch.Tensor], *, is_prefill: bool, uniform_q_len: int,
) -> torch.Tensor:
    return _fused_rope_fp8_kvcache_op(
        qkv=qkv, kv_cache=_view_kv_cache_5d(kv_cache, attn_configs), block_tables=block_tables,
        seq_lens=seq_lens, cu_seqlens=cu_seqlens, position_ids=position_ids, rope_cache=rope_cache,
        **_fused_rope_common_kwargs(attn_configs, is_prefill=is_prefill, uniform_q_len=uniform_q_len),
    )


@triton.jit
def _convert_block_id_to_kv_offset(pid, block_id_ptr, kv_offset_ptr, M, total_bm, BLOCK_SIZE: tl.constexpr):
    bm_offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = bm_offs < total_bm
    bid = tl.load(block_id_ptr + bm_offs, mask=mask)
    base = (bm_offs // M) * 2 * M + (bm_offs % M)
    tl.store(kv_offset_ptr + base, bid * 2, mask=mask)
    tl.store(kv_offset_ptr + base + M, bid * 2 + 1, mask=mask)


@triton.jit
def _prepare_cg_decode_kernel(
    src_ptr, seq_lens_out_ptr, block_id_ptr, kv_offset_ptr, N, M, total_bm,
    BLOCK_SIZE: tl.constexpr, rope_seq_lens_out_ptr=None, HAS_ROPE_SEQ_LENS: tl.constexpr = False, SKIP_KV_OFFSET: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(src_ptr + offs, mask=mask)
        tl.store(seq_lens_out_ptr + offs, vals, mask=mask)
        if HAS_ROPE_SEQ_LENS:
            tl.store(rope_seq_lens_out_ptr + offs, tl.maximum(vals - 1, 0), mask=mask)
    if not SKIP_KV_OFFSET:
        _convert_block_id_to_kv_offset(pid, block_id_ptr, kv_offset_ptr, M, total_bm, BLOCK_SIZE)


@triton.jit
def _prepare_cg_spec_decode_kernel(prefix_ptr, q_len_ptr, seq_lens_out_ptr, block_id_ptr, kv_offset_ptr, N, M, total_bm, BLOCK_SIZE: tl.constexpr, SKIP_KV_OFFSET: tl.constexpr = False):
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        tl.store(seq_lens_out_ptr + offs, tl.load(prefix_ptr + offs, mask=mask, other=0) + tl.load(q_len_ptr + offs, mask=mask, other=0), mask=mask)
    if not SKIP_KV_OFFSET:
        _convert_block_id_to_kv_offset(pid, block_id_ptr, kv_offset_ptr, M, total_bm, BLOCK_SIZE)


@triton.jit
def _prepare_cg_prefill_kernel(input_lens_ptr, prefix_lens_ptr, seq_lens_out_ptr, cu_kv_seqlens_out_ptr, block_id_ptr, kv_offset_ptr, page_size, N, M, total_bm, BLOCK_SIZE: tl.constexpr, SKIP_KV_OFFSET: tl.constexpr = False):
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        sl = tl.load(input_lens_ptr + offs, mask=mask, other=0) + tl.load(prefix_lens_ptr + offs, mask=mask, other=0)
        tl.store(seq_lens_out_ptr + offs, sl, mask=mask)
        tl.store(cu_kv_seqlens_out_ptr + offs + 1, tl.cumsum((sl + page_size - 1) // page_size, axis=0), mask=mask)
        tl.store(cu_kv_seqlens_out_ptr + offs, tl.zeros([BLOCK_SIZE], dtype=tl.int32), mask=(offs == 0))
    if not SKIP_KV_OFFSET:
        _convert_block_id_to_kv_offset(pid, block_id_ptr, kv_offset_ptr, M, total_bm, BLOCK_SIZE)


class _DecodeCGParams(NamedTuple):
    grid: tuple
    seq_lens: torch.Tensor
    kv_cache_offset: Optional[torch.Tensor]
    N: int
    M: int
    total_bm: int
    BLOCK_SIZE: int


class _PrefillCGParams(NamedTuple):
    grid: tuple
    seq_lens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    kv_cache_offset: Optional[torch.Tensor]
    page_size: int
    N: int
    M: int
    total_bm: int
    BLOCK_SIZE: int


def _compute_cg_grid(batch_size: int, num_blocks_per_seq: int, skip_kv_offset: bool = False):
    total_bm, bs = batch_size * num_blocks_per_seq, max(triton.next_power_of_2(batch_size), 1024)
    return ((1,) if skip_kv_offset else (triton.cdiv(total_bm, bs),)), batch_size, num_blocks_per_seq, total_bm, bs


def _init_decode_cg_params(batch_size, kv_cache_block_id_device, seq_lens, kv_cache_offset, skip_kv_offset: bool = False) -> _DecodeCGParams:
    grid, n, m, total_bm, bs = _compute_cg_grid(batch_size, kv_cache_block_id_device.shape[1], skip_kv_offset=skip_kv_offset)
    return _DecodeCGParams(grid=grid, seq_lens=seq_lens, kv_cache_offset=kv_cache_offset, N=n, M=m, total_bm=total_bm, BLOCK_SIZE=bs)


def _init_prefill_cg_params(batch_size, kv_cache_block_id_device, seq_lens, cu_kv_seqlens, kv_cache_offset, page_size, skip_kv_offset: bool = False) -> _PrefillCGParams:
    grid, n, m, total_bm, bs = _compute_cg_grid(batch_size, kv_cache_block_id_device.shape[1], skip_kv_offset=skip_kv_offset)
    return _PrefillCGParams(grid=grid, seq_lens=seq_lens, cu_kv_seqlens=cu_kv_seqlens, kv_cache_offset=kv_cache_offset, page_size=page_size, N=n, M=m, total_bm=total_bm, BLOCK_SIZE=bs)


def _build_cu_kv_seqlens(seq_lens: torch.Tensor, page_size: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
    cu_kv = torch.zeros(seq_lens.size(0) + 1, device=seq_lens.device, dtype=dtype)
    pages = (seq_lens + page_size - 1) // page_size
    cu_kv[1:] = pages if seq_lens.size(0) == 1 else torch.cumsum(pages, dim=0, dtype=torch.int32)
    return cu_kv


def _to_cuda_i32(src: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if src.is_cuda and src.dtype == dtype and src.is_contiguous():
        return src
    dst = torch.empty_like(src, device="cuda", dtype=dtype)
    dst.copy_(src, non_blocking=True)
    return dst


class FlashInferTRTLLMPrefillOp(object):
    supports_forgen_small_q: bool = True

    def __init__(self, attn_configs: AttentionConfigs):
        self.attn_configs, self.head_dim = attn_configs, attn_configs.size_per_head
        self.scaling = self.head_dim**-0.5
        self.local_head_num, self.local_head_kv_num, self.seq_size_per_block = attn_configs.head_num, attn_configs.kv_head_num, attn_configs.kernel_tokens_per_block
        self.default_out_dtype = _resolve_scalar_type(attn_configs.dtype, torch.bfloat16)
        self.workspace_buffer = get_trt_workspace_buffer()

    def __del__(self):
        release_trt_workspace_buffer(self.workspace_buffer)

    def support(self, attention_inputs: PyAttentionInputs):
        return _prefill_op_support(attention_inputs)

    def prepare(self, attention_inputs: PyAttentionInputs) -> FlashInferTRTLLMParams:
        src_pfx, src_in = attention_inputs.prefix_lengths, attention_inputs.input_lengths
        dt, bs = src_in.dtype, src_in.size(0)
        pfx, in_l = _to_cuda_i32(src_pfx, dt), _to_cuda_i32(src_in, dt)
        seq_lens = in_l + pfx
        cu_kv = _build_cu_kv_seqlens(seq_lens, self.seq_size_per_block, dtype=dt)
        meta_in = _select_length_tensor(src_in, attention_inputs.input_lengths_host)
        meta_pfx = _select_length_tensor(src_pfx, attention_inputs.prefix_lengths_host)
        is_cg = bool(attention_inputs.is_cuda_graph)
        if bs == 0:
            max_q, max_kv = 0, 0
        elif not meta_in.is_cuda and not meta_pfx.is_cuda:
            if bs == 1:
                max_q = int(meta_in.item())
                max_kv = max_q + int(meta_pfx.item())
            elif bs <= 64:
                ql, pl = meta_in.tolist(), meta_pfx.tolist()
                max_q, max_kv = int(max(ql)), int(max(q + p for q, p in zip(ql, pl)))
            else:
                max_q, max_kv = int(meta_in.max().item()), int((meta_pfx + meta_in).max().item())
        else:
            tot_t, tot_kv = int(attention_inputs.total_tokens or 0), int(attention_inputs.context_total_kv_length or 0)
            if bs == 1 and not is_cg and not attention_inputs.is_s_padded and attention_inputs.context_parallel_info is None and tot_t > 0:
                max_q = tot_t
                max_kv = tot_kv if ((not meta_pfx.is_cuda and tot_kv >= tot_t) or tot_kv > tot_t) else int(seq_lens[0].item())
            elif not meta_in.is_cuda:
                if bs == 1:
                    max_q, max_kv = int(meta_in.item()), int(seq_lens[0].item())
                elif not is_cg and bs <= 64:
                    ql, pl = meta_in.tolist(), pfx.tolist()
                    max_q, max_kv = int(max(ql)), int(max(q + p for q, p in zip(ql, pl)))
                else:
                    max_q, max_kv = _host_max_int(meta_in), int(seq_lens.max().item())
            else:
                qv, kvv = torch.stack([in_l[0] if bs == 1 else in_l.max(), seq_lens[0] if bs == 1 else seq_lens.max()]).tolist()
                max_q, max_kv = int(qv), int(kvv)
        return FlashInferTRTLLMParams(
            batch_size=bs, max_q_len=max_q, max_kv_len=max_kv, seq_lens=seq_lens, input_lens=src_in,
            block_tables=attention_inputs.kv_cache_kernel_block_id_device, cu_seqlens=attention_inputs.cu_seqlens_device,
            cu_kv_seqlens=cu_kv, prefix_lens=pfx, out_dtype=_resolve_scalar_type(attention_inputs.dtype, self.default_out_dtype), is_cuda_graph=is_cg,
        )

    def forward(self, q: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_params: FlashInferTRTLLMParams, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        q, _, o_type, bmm1_scale, bmm2_scale = _prepare_q_and_kv_view(q, kv_cache, self.local_head_num, self.local_head_kv_num, self.head_dim, self.seq_size_per_block, fmha_params.out_dtype, self.default_out_dtype, out_dtype)
        if 0 < fmha_params.max_q_len < _DECODE_KERNEL_MAX_Q_LEN and fmha_params.max_kv_len > 0:
            o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                query=q, kv_cache=kv_cache.kv_cache_base, workspace_buffer=self.workspace_buffer,
                block_tables=fmha_params.block_tables, seq_lens=fmha_params.seq_lens, max_seq_len=max(fmha_params.max_kv_len, fmha_params.max_q_len),
                bmm1_scale=bmm1_scale, bmm2_scale=bmm2_scale, window_left=-1, sinks=None, out=None, out_dtype=o_type,
                q_len_per_req=None, max_q_len=fmha_params.max_q_len, cum_seq_lens_q=fmha_params.cu_seqlens,
            )
        else:
            o = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                query=q, kv_cache=kv_cache.kv_cache_base, workspace_buffer=self.workspace_buffer,
                block_tables=fmha_params.block_tables, seq_lens=fmha_params.seq_lens, max_q_len=fmha_params.max_q_len,
                max_kv_len=fmha_params.max_kv_len, bmm1_scale=bmm1_scale, bmm2_scale=bmm2_scale, batch_size=fmha_params.batch_size,
                cum_seq_lens_q=fmha_params.cu_seqlens, cum_seq_lens_kv=fmha_params.cu_kv_seqlens, window_left=-1, sinks=None, out=None, out_dtype=o_type,
            )
        return o.view(-1, self.local_head_num * self.head_dim)


def _prepare_q_and_kv_view(q: torch.Tensor, kv_cache: Optional[LayerKVCache], local_head_num: int, local_head_kv_num: int, head_dim: int, seq_size_per_block: int, param_out_dtype: Optional[torch.dtype], default_out_dtype: torch.dtype, out_dtype: Optional[torch.dtype]) -> tuple[torch.Tensor, torch.dtype, torch.dtype, float, float]:
    dtype, q_type = kv_cache.kv_cache_base.dtype, q.dtype
    if q_type != dtype:
        q = q.to(dtype)
    o_type = out_dtype or (q_type if q_type in (torch.bfloat16, torch.float16, torch.float32) else (param_out_dtype or default_out_dtype))
    q = q.contiguous().view(-1, local_head_num, head_dim)
    if kv_cache:
        kv_cache.kv_cache_base = kv_cache.kv_cache_base.view(kv_cache.kv_cache_base.shape[0], 2, local_head_kv_num, seq_size_per_block, head_dim)
    return q, dtype, o_type, head_dim**-0.5, 1.0


def _compute_max_prefix(meta_prefix: torch.Tensor, batch_size: int) -> int:
    if batch_size == 0:
        return 0
    return _host_max_int(meta_prefix) if not meta_prefix.is_cuda else int((meta_prefix[0] if batch_size == 1 else meta_prefix.max()).item())


class FlashInferTRTLLMDecodeOp(object):
    def __init__(self, attn_configs: AttentionConfigs):
        self.attn_configs, self.head_dim = attn_configs, attn_configs.size_per_head
        self.scaling = self.head_dim**-0.5
        self.seq_size_per_block, self.local_head_num, self.local_head_kv_num = attn_configs.kernel_tokens_per_block, attn_configs.head_num, attn_configs.kv_head_num
        self.default_out_dtype = _resolve_scalar_type(attn_configs.dtype, torch.bfloat16)
        self.workspace_buffer = get_trt_workspace_buffer()

    def __del__(self):
        release_trt_workspace_buffer(self.workspace_buffer)

    def support(self, attention_inputs: PyAttentionInputs):
        return _decode_op_support(attention_inputs)

    def prepare(self, attention_inputs: PyAttentionInputs) -> FlashInferTRTLLMParams:
        out_dt = _resolve_scalar_type(attention_inputs.dtype, self.default_out_dtype)
        bt = attention_inputs.kv_cache_kernel_block_id_device
        if not attention_inputs.is_prefill:
            src_seq = attention_inputs.sequence_lengths
            host_seq = _select_host_length_tensor(src_seq, attention_inputs.sequence_lengths_host)
            bs = src_seq.size(0)
            if src_seq.is_cuda:
                seq_lens = src_seq + 1
                max_seq = 1 if bs <= 0 else ((_host_max_int(host_seq) if host_seq is not None else int((src_seq[0] if bs == 1 else src_seq.max()).item())) + 1)
            else:
                seq_lens = torch.empty_like(src_seq, device="cuda", dtype=src_seq.dtype)
                seq_lens.copy_(src_seq, non_blocking=True).add_(1)
                max_seq = (_host_max_int(src_seq) + 1) if bs > 0 else 1
            return FlashInferTRTLLMParams(batch_size=bs, max_seq_len=max_seq, seq_lens=seq_lens, block_tables=bt, out_dtype=out_dt)
        src_in, src_pfx = attention_inputs.input_lengths, attention_inputs.prefix_lengths
        meta_in = _select_length_tensor(src_in, attention_inputs.input_lengths_host)
        meta_pfx = _select_length_tensor(src_pfx, attention_inputs.prefix_lengths_host)
        bs, pfx_cuda = src_pfx.size(0), _to_cuda_i32(src_pfx, src_pfx.dtype)
        if bs == 0:
            q_len = max_pfx = 0
        elif not meta_in.is_cuda or not meta_pfx.is_cuda:
            q_len = int(meta_in.item() if meta_in.numel() == 1 else meta_in[0].item())
            max_pfx = _compute_max_prefix(meta_pfx, bs)
        else:
            qv, pv = torch.stack([(meta_in if meta_in.numel() == 1 else meta_in[0]).reshape(()), (meta_pfx if bs == 1 else meta_pfx.max()).reshape(())]).tolist()
            q_len, max_pfx = int(qv), int(pv)
        return FlashInferTRTLLMParams(batch_size=bs, max_seq_len=max_pfx + q_len, seq_lens=pfx_cuda + q_len, block_tables=bt, prefix_lens=pfx_cuda, out_dtype=out_dt)

    def forward(self, q: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_params: FlashInferTRTLLMParams, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        q, _, o_type, bmm1_scale, bmm2_scale = _prepare_q_and_kv_view(q, kv_cache, self.local_head_num, self.local_head_kv_num, self.head_dim, self.seq_size_per_block, fmha_params.out_dtype, self.default_out_dtype, out_dtype)
        o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q, kv_cache=kv_cache.kv_cache_base, workspace_buffer=self.workspace_buffer,
            block_tables=fmha_params.block_tables, seq_lens=fmha_params.seq_lens, max_seq_len=fmha_params.max_seq_len,
            bmm1_scale=bmm1_scale, bmm2_scale=bmm2_scale, window_left=-1, sinks=None, out_dtype=o_type, q_len_per_req=q.shape[0] // fmha_params.seq_lens.shape[0],
        )
        return o.view(-1, self.local_head_num * self.head_dim)


def _prepare_prefill_rope_cache(rope_op: FusedRopeKVCachePrefillOpQOut, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs, max_kv_len: Optional[int] = None) -> Optional[torch.Tensor]:
    rc = attn_configs.rope_config
    if rc.style not in (RopeStyle.Base, RopeStyle.Yarn):
        return None
    cache = get_rope_cache_once(rc, attn_configs.max_seq_len)
    if not check_rope_cache(rc, cache):
        return None
    data = cache.data
    if attn_inputs.is_cuda_graph:
        if max_kv_len is not None and max_kv_len > 0:
            req = int(max_kv_len)
        else:
            hi, hp = _select_host_length_tensor(attn_inputs.input_lengths, attn_inputs.input_lengths_host), _select_host_length_tensor(attn_inputs.prefix_lengths, attn_inputs.prefix_lengths_host)
            req = int(((hi + hp) if (hi is not None and hp is not None) else (attn_inputs.input_lengths + attn_inputs.prefix_lengths)).max().item())
        if data.shape[0] < min(req, attn_configs.max_seq_len):
            raise RuntimeError("RoPE cache does not cover real request positions")
        if req > data.shape[0]:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare scratch RoPE storage before graph capture")
            data = torch.cat((data, data[-1:].expand(req - data.shape[0], -1)), dim=0)
        rope_op._graph_rope_cache = data
    return data


def _can_run_fused_rope_fp8_runtime(qkv: torch.Tensor, kv_cache: Optional[LayerKVCache], block_tables: Optional[torch.Tensor], position_ids: Optional[torch.Tensor]) -> bool:
    return bool(
        kv_cache is not None and kv_cache.kv_cache_base.dtype == torch.float8_e4m3fn and block_tables is not None and block_tables.is_cuda
        and qkv.is_cuda and qkv.dim() == 2 and qkv.stride(1) == 1 and qkv.dtype in (torch.bfloat16, torch.float16)
        and (position_ids is None or position_ids.numel() == 0 or (position_ids.is_cuda and position_ids.is_contiguous() and position_ids.dtype == torch.int32))
    )


class _FlashInferTRTLLMImplBase(FMHAImplBase):
    def _init_common(self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs, fmha_impl, rope_kvcache_impl) -> None:
        self.need_rope_kv_cache, self.attn_configs, self.attn_inputs = attn_configs.need_rope_kv_cache, attn_configs, attn_inputs
        self.fmha_impl, self.rope_kvcache_impl = fmha_impl, rope_kvcache_impl
        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        bt = attn_inputs.kv_cache_kernel_block_id_device
        self._use_fused_rope_fp8 = bool(self.need_rope_kv_cache and attn_configs.kv_cache_dtype == KvCacheDataType.FP8 and _supports_fused_rope_fp8_config(attn_configs) and bt is not None and bt.numel() > 0)
        self._cg = self.rope_params = self._fused_rope_cache = self._fused_decode_seq_lens = None
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    def _init_prefill_rope(self, max_kv_len: int) -> Optional[torch.Tensor]:
        if self._use_fused_rope_fp8:
            self._fused_rope_cache = _prepare_prefill_rope_cache(self.rope_kvcache_impl, self.attn_configs, self.attn_inputs, max_kv_len=max_kv_len)
            return None
        self.rope_params = self.rope_kvcache_impl.prepare(self.attn_inputs)
        return self.rope_params.kv_cache_offset

    def _get_prefill_fused_rope_args(self, cu_seqlens: Optional[torch.Tensor], uniform_q_len: int):
        raw_pfx = self.attn_inputs.prefix_lengths_device
        seq_lens = raw_pfx if (self.attn_inputs.is_cuda_graph and raw_pfx is not None and raw_pfx.is_cuda) else self.fmha_params.prefix_lens
        return select_prefill_position_ids(self.attn_inputs), seq_lens, cu_seqlens, True, uniform_q_len

    def _get_fused_rope_args(self, qkv: torch.Tensor):
        raise NotImplementedError

    def forward(self, qkv: torch.Tensor, kv_cache: Optional[LayerKVCache], layer_idx: int) -> torch.Tensor:
        del layer_idx
        out_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16) else None
        if self.need_rope_kv_cache:
            fmha_input = None
            if self._use_fused_rope_fp8:
                pos_ids, seq_lens, cu_seqlens, is_prefill, uniform_q_len = self._get_fused_rope_args(qkv)
                if seq_lens is not None and _can_run_fused_rope_fp8_runtime(qkv, kv_cache, self.fmha_params.block_tables, pos_ids):
                    fmha_input = _run_fused_rope_fp8_kvcache(
                        qkv, kv_cache, self.attn_configs, self.fmha_params.block_tables, seq_lens, cu_seqlens,
                        pos_ids, _resolve_fused_rope_cache(self.attn_configs, self._fused_rope_cache), is_prefill=is_prefill, uniform_q_len=uniform_q_len,
                    )
            if fmha_input is None:
                if self.rope_params is None:
                    self.rope_params = self.rope_kvcache_impl.prepare(self.attn_inputs)
                fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv
        common.apply_write_cache_store(self.write_cache_store_impl, self.attn_inputs, kv_cache)
        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params, out_dtype=out_dtype)

    def forward_with_qk_norm(self, raw_qkv: torch.Tensor, kv_cache: Optional[LayerKVCache], q_weight: torch.Tensor, k_weight: torch.Tensor, qk_norm_eps: float, *, qk_norm_plus_one: bool = False) -> Optional[torch.Tensor]:
        if torch.version.hip is not None or not self.need_rope_kv_cache or not self._use_fused_rope_fp8 or _fused_rope_qk_rmsnorm_fp8_kvcache_op is None:
            return None
        pos_ids, seq_lens, cu_seqlens, is_prefill, uniform_q_len = self._get_fused_rope_args(raw_qkv)
        if seq_lens is None or not _can_run_fused_rope_fp8_runtime(raw_qkv, kv_cache, self.fmha_params.block_tables, pos_ids):
            return None
        assert kv_cache is not None
        fmha_input = _fused_rope_qk_rmsnorm_fp8_kvcache_op(
            qkv=raw_qkv, kv_cache=_view_kv_cache_5d(kv_cache, self.attn_configs), block_tables=self.fmha_params.block_tables,
            seq_lens=seq_lens, cu_seqlens=cu_seqlens, position_ids=pos_ids, rope_cache=_resolve_fused_rope_cache(self.attn_configs, self._fused_rope_cache),
            q_ln_gamma=q_weight, k_ln_gamma=k_weight, qk_norm_eps=qk_norm_eps, qk_norm_plus_one=qk_norm_plus_one,
            **_fused_rope_common_kwargs(self.attn_configs, is_prefill=is_prefill, uniform_q_len=uniform_q_len),
        )
        common.apply_write_cache_store(self.write_cache_store_impl, self.attn_inputs, kv_cache)
        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params, out_dtype=raw_qkv.dtype)


class FlashInferTRTLLMPrefillImpl(_FlashInferTRTLLMImplBase):
    def __init__(self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs, parallelism_config: Optional[ParallelismConfig] = None) -> None:
        del parallelism_config
        self._init_common(attn_configs, attn_inputs, FlashInferTRTLLMPrefillOp(attn_configs), FusedRopeKVCachePrefillOpQOut(attn_configs))
        kv_offset = self._init_prefill_rope(self.fmha_params.max_kv_len)
        self._cg = _init_prefill_cg_params(self.fmha_params.batch_size, attn_inputs.kv_cache_kernel_block_id_device, self.fmha_params.seq_lens, self.fmha_params.cu_kv_seqlens, kv_offset, self.fmha_impl.seq_size_per_block, skip_kv_offset=self._use_fused_rope_fp8)

    @classmethod
    def support(cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        return _prefill_op_support(attn_inputs)

    def _get_fused_rope_args(self, qkv: torch.Tensor):
        del qkv
        return self._get_prefill_fused_rope_args(self.fmha_params.cu_seqlens, 0)

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        skip, kv_off = p.kv_cache_offset is None, (p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens)
        if 0 < self.fmha_params.max_q_len < _DECODE_KERNEL_MAX_Q_LEN:
            _prepare_cg_spec_decode_kernel[p.grid](attn_inputs.prefix_lengths_device, attn_inputs.input_lengths_device, p.seq_lens, attn_inputs.kv_cache_kernel_block_id_device, kv_off, p.N, p.M, p.total_bm, BLOCK_SIZE=p.BLOCK_SIZE, SKIP_KV_OFFSET=skip)
            return
        _prepare_cg_prefill_kernel[p.grid](attn_inputs.input_lengths_device, attn_inputs.prefix_lengths_device, p.seq_lens, p.cu_kv_seqlens, attn_inputs.kv_cache_kernel_block_id_device, kv_off, p.page_size, p.N, p.M, p.total_bm, BLOCK_SIZE=p.BLOCK_SIZE, SKIP_KV_OFFSET=skip)


class FlashInferTRTLLMSpecDecodeImpl(_FlashInferTRTLLMImplBase):
    def __init__(self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs, parallelism_config: Optional[ParallelismConfig] = None) -> None:
        del parallelism_config
        self._init_common(attn_configs, attn_inputs, FlashInferTRTLLMDecodeOp(attn_configs), FusedRopeKVCachePrefillOpQOut(attn_configs))
        kv_offset = self._init_prefill_rope(self.fmha_params.max_seq_len)
        self._cg = _init_decode_cg_params(self.fmha_params.batch_size, attn_inputs.kv_cache_kernel_block_id_device, self.fmha_params.seq_lens, kv_offset, skip_kv_offset=self._use_fused_rope_fp8)

    @classmethod
    def support(cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        return not attn_configs.use_mla and _decode_op_support(attn_inputs)

    def _get_fused_rope_args(self, qkv: torch.Tensor):
        return self._get_prefill_fused_rope_args(None, qkv.shape[0] // self.fmha_params.batch_size if self.fmha_params.batch_size > 0 else 1)

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        skip, kv_off = p.kv_cache_offset is None, (p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens)
        if not attn_inputs.is_prefill:
            _prepare_cg_decode_kernel[p.grid](attn_inputs.sequence_lengths_plus_1_device, p.seq_lens, attn_inputs.kv_cache_kernel_block_id_device, kv_off, p.N, p.M, p.total_bm, BLOCK_SIZE=p.BLOCK_SIZE, SKIP_KV_OFFSET=skip)
        else:
            _prepare_cg_spec_decode_kernel[p.grid](attn_inputs.prefix_lengths_device, attn_inputs.input_lengths_device, p.seq_lens, attn_inputs.kv_cache_kernel_block_id_device, kv_off, p.N, p.M, p.total_bm, BLOCK_SIZE=p.BLOCK_SIZE, SKIP_KV_OFFSET=skip)


class FlashInferTRTLLMDecodeImpl(_FlashInferTRTLLMImplBase):
    _supports_fused_rope_seq_lens: bool = True

    def __init__(self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs, parallelism_config: Optional[ParallelismConfig] = None) -> None:
        del parallelism_config
        self._init_common(attn_configs, attn_inputs, FlashInferTRTLLMDecodeOp(attn_configs), FusedRopeKVCacheDecodeOp(attn_configs))
        if self._use_fused_rope_fp8:
            self._fused_decode_seq_lens = self.rope_kvcache_impl.refresh_sequence_lengths(attn_inputs, attn_inputs.kv_cache_kernel_block_id_device.device)
            self._fused_rope_cache, kv_offset = _resolve_fused_rope_cache(attn_configs, None), None
        else:
            self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
            self._fused_decode_seq_lens, kv_offset = None, self.rope_params.kv_cache_offset
        self._cg = _init_decode_cg_params(self.fmha_params.batch_size, attn_inputs.kv_cache_kernel_block_id_device, self.fmha_params.seq_lens, kv_offset, skip_kv_offset=self._use_fused_rope_fp8)

    @classmethod
    def support(cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        return not attn_configs.use_mla and _decode_op_support(attn_inputs)

    def _get_fused_rope_args(self, qkv: torch.Tensor):
        del qkv
        seq_lens = self._fused_decode_seq_lens if self._fused_decode_seq_lens is not None else (self.rope_params.sequence_lengths if self.rope_params is not None else None)
        return self.attn_inputs.combo_position_ids, seq_lens, None, False, 1

    def _get_fusable_rope_seq_lens_buffer(self) -> Optional[torch.Tensor]:
        if not self.need_rope_kv_cache or self._cg is None or self.rope_kvcache_impl is None:
            return None
        buf = self.rope_kvcache_impl._sequence_lengths_device
        return buf if (buf is not None and buf.is_cuda and buf.dtype == torch.int32 and buf.is_contiguous() and buf.numel() == self._cg.N) else None

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        skip, kv_off, src = p.kv_cache_offset is None, (p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens), attn_inputs.sequence_lengths_plus_1_device
        rope_buf = self._get_fusable_rope_seq_lens_buffer()
        if rope_buf is not None and src is not None and src.is_cuda:
            _prepare_cg_decode_kernel[p.grid](src, p.seq_lens, attn_inputs.kv_cache_kernel_block_id_device, kv_off, p.N, p.M, p.total_bm, BLOCK_SIZE=p.BLOCK_SIZE, rope_seq_lens_out_ptr=rope_buf, HAS_ROPE_SEQ_LENS=True, SKIP_KV_OFFSET=skip)
            self._fused_decode_seq_lens = rope_buf
            if self.rope_params is not None:
                self.rope_params.sequence_lengths = rope_buf
            return
        _prepare_cg_decode_kernel[p.grid](src, p.seq_lens, attn_inputs.kv_cache_kernel_block_id_device, kv_off, p.N, p.M, p.total_bm, BLOCK_SIZE=p.BLOCK_SIZE, SKIP_KV_OFFSET=skip)
        if self.need_rope_kv_cache:
            self._fused_decode_seq_lens = seq_dev = self.rope_kvcache_impl.refresh_sequence_lengths(attn_inputs, forbid_reallocation=True)
            if self.rope_params is not None:
                self.rope_params.sequence_lengths = seq_dev
