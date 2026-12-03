"""SM90 FA3 FP8 ragged prefill FMHA with fused 2-stage dynamic Triton quantization."""

import logging
from typing import Any, Optional, Tuple
import torch

try:
    import triton, triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = tl = None  # type: ignore[assignment]
    HAS_TRITON = False

try:
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper
except (ImportError, AttributeError):
    BatchPrefillWithRaggedKVCacheWrapper = None  # type: ignore[assignment,misc]

from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.ops import AttentionConfigs, KvCacheDataType
from rtp_llm.ops.compute_ops import PyAttentionInputs

logger = logging.getLogger(__name__)
DEFAULT_SM90_FMHA_FP8_MIN_SEQLEN = 2048
_FP8_E4M3_MAX, _QUANT_STAGE1_SPLITS, _SUPPORTED_HEAD_DIMS = 448.0, 32, (64, 128, 256)


def is_sm90_fp8_prefill_enabled(fmha_config: Optional[Any] = None) -> bool:
    return bool(fmha_config is not None and fmha_config.enable_sm90_fp8_prefill)


def supports_sm90_fp8_prefill_config(attn_configs: AttentionConfigs) -> bool:
    return bool(
        BatchPrefillWithRaggedKVCacheWrapper is not None and HAS_TRITON and is_sm90()
        and attn_configs.dtype in (torch.bfloat16, torch.float16)
        and attn_configs.kv_cache_dtype == KvCacheDataType.BASE
        and not attn_configs.use_mla and not attn_configs.use_logn_attn
        and attn_configs.head_num > 0 and attn_configs.kv_head_num > 0 and attn_configs.head_num % attn_configs.kv_head_num == 0
        and attn_configs.size_per_head in _SUPPORTED_HEAD_DIMS
        and attn_configs.v_head_dim in (0, attn_configs.size_per_head)
    )


def _extract_prefill_seq_stats(attn_inputs: PyAttentionInputs) -> Tuple[int, int, int]:
    il = attn_inputs.input_lengths
    if il is None or il.numel() == 0 or il.is_cuda:
        return 0, 0, 0
    vals = [int(v) for v in il.detach().reshape(-1).tolist()]
    return min(vals), max(vals), sum(vals)


def should_use_sm90_fp8_prefill(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs, fmha_config: Optional[Any] = None) -> bool:
    if not is_sm90_fp8_prefill_enabled(fmha_config=fmha_config) or attn_inputs.is_cuda_graph or not supports_sm90_fp8_prefill_config(attn_configs):
        return False
    if (pl := attn_inputs.prefix_lengths) is not None and pl.numel() > 0 and (pl.is_cuda or bool(pl.any().item())):
        return False
    min_l, max_l, tot = _extract_prefill_seq_stats(attn_inputs)
    return min_l > 0 and tot > 0 and max_l >= DEFAULT_SM90_FMHA_FP8_MIN_SEQLEN


if HAS_TRITON:
    @triton.jit
    def _qkv_absmax_stage1_kernel(
        q_ptr, k_ptr, v_ptr, partial_amax_ptr, seq_len, head_dim, num_q_heads, num_kv_heads,
        sq_n, sq_h, sk_n, sk_h, sv_n, sv_h,
        NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr,
    ):
        pid_s, pid_h = tl.program_id(0), tl.program_id(1)
        is_q, is_k = pid_h < num_q_heads, (pid_h >= num_q_heads) & (pid_h < num_q_heads + num_kv_heads)
        lh = tl.where(is_q, pid_h, tl.where(is_k, pid_h - num_q_heads, pid_h - num_q_heads - num_kv_heads))
        in_base = tl.where(is_q, q_ptr + lh.to(tl.int64) * sq_h, tl.where(is_k, k_ptr + lh.to(tl.int64) * sk_h, v_ptr + lh.to(tl.int64) * sv_h))
        in_stride_n = tl.where(is_q, sq_n, tl.where(is_k, sk_n, sv_n))
        rps = tl.cdiv(seq_len, NUM_SPLITS)
        row_start = pid_s * rps
        row_end = tl.minimum(row_start + rps, seq_len)
        offs_d, acc_max = tl.arange(0, BLOCK_D), tl.zeros((), dtype=tl.float32)
        for i in range(0, tl.cdiv(tl.maximum(0, row_end - row_start), BLOCK_M)):
            offs_m = row_start + i * BLOCK_M + tl.arange(0, BLOCK_M)
            mask = (offs_m[:, None] < row_end) if EVEN_D else ((offs_m[:, None] < row_end) & (offs_d[None, :] < head_dim))
            x = tl.load(in_base + offs_m[:, None].to(tl.int64) * in_stride_n + offs_d[None, :], mask=mask, other=0.0)
            acc_max = tl.maximum(acc_max, tl.max(tl.abs(x.to(tl.float32))))
        tl.store(partial_amax_ptr + pid_h * NUM_SPLITS + pid_s, acc_max)

    @triton.jit
    def _qkv_quant_stage2_kernel(
        q_ptr, k_ptr, v_ptr, partial_amax_ptr, q_out_ptr, k_out_ptr, v_out_ptr, scales_ptr,
        seq_len, head_dim, num_q_heads, num_kv_heads, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, oq_n, oq_h, ok_n, ok_h, ov_n, ov_h,
        NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr, FP8_MAX: tl.constexpr, EPS: tl.constexpr,
    ):
        pid_m, pid_h = tl.program_id(0), tl.program_id(1)
        amax = tl.max(tl.load(partial_amax_ptr + pid_h * NUM_SPLITS + tl.arange(0, NUM_SPLITS)), axis=0)
        nz = amax > EPS
        scale, inv_scale = tl.where(nz, amax * (1.0 / FP8_MAX), 1.0), tl.where(nz, FP8_MAX / tl.maximum(amax, EPS), 0.0)
        if pid_m == 0:
            tl.store(scales_ptr + pid_h, scale)
        is_q, is_k = pid_h < num_q_heads, (pid_h >= num_q_heads) & (pid_h < num_q_heads + num_kv_heads)
        lh = tl.where(is_q, pid_h, tl.where(is_k, pid_h - num_q_heads, pid_h - num_q_heads - num_kv_heads))
        in_base = tl.where(is_q, q_ptr + lh.to(tl.int64) * sq_h, tl.where(is_k, k_ptr + lh.to(tl.int64) * sk_h, v_ptr + lh.to(tl.int64) * sv_h))
        in_sn = tl.where(is_q, sq_n, tl.where(is_k, sk_n, sv_n))
        out_base = tl.where(is_q, q_out_ptr + lh.to(tl.int64) * oq_h, tl.where(is_k, k_out_ptr + lh.to(tl.int64) * ok_h, v_out_ptr + lh.to(tl.int64) * ov_h))
        out_sn = tl.where(is_q, oq_n, tl.where(is_k, ok_n, ov_n))
        offs_m, offs_d = pid_m * BLOCK_M + tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_D)
        mask = (offs_m[:, None] < seq_len) if EVEN_D else ((offs_m[:, None] < seq_len) & (offs_d[None, :] < head_dim))
        x = tl.load(in_base + offs_m[:, None].to(tl.int64) * in_sn + offs_d[None, :], mask=mask, other=0.0)
        tl.store(out_base + offs_m[:, None].to(tl.int64) * out_sn + offs_d[None, :], tl.clamp(x.to(tl.float32) * inv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv), mask=mask)


def fused_qkv_dynamic_fp8_quant(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, partial_amax_buf: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fused_qkv_dynamic_fp8_quant")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(f"Expected 3D Q/K/V [seq_len, heads, head_dim], got {q.shape}, {k.shape}, {v.shape}")
    seq_len, nqh, hd = q.shape
    if k.shape[0] != seq_len or v.shape[0] != seq_len or k.shape[1] != v.shape[1] or k.shape[2] != hd or v.shape[2] != hd:
        raise ValueError("Q, K, V must share seq_len and head_dim, and K/V must share head count")
    nkvh, device = k.shape[1], q.device
    tot_h = nqh + 2 * nkvh
    q, k, v = (t if t.stride(2) == 1 else t.contiguous() for t in (q, k, v))
    q_out = torch.empty((seq_len, nqh, hd), dtype=torch.float8_e4m3fn, device=device)
    k_out = torch.empty((seq_len, nkvh, hd), dtype=torch.float8_e4m3fn, device=device)
    v_out = torch.empty((seq_len, nkvh, hd), dtype=torch.float8_e4m3fn, device=device)
    if seq_len == 0:
        scales = torch.ones((tot_h,), dtype=torch.float32, device=device)
        return q_out, k_out, v_out, scales[:nqh], scales[nqh : nqh + nkvh], scales[nqh + nkvh :]
    block_d = triton.next_power_of_2(hd)
    block_m = 64 if block_d <= 64 else (32 if block_d <= 128 else 16)
    splits, scales = _QUANT_STAGE1_SPLITS, torch.empty((tot_h,), dtype=torch.float32, device=device)
    if partial_amax_buf is None or partial_amax_buf.device != device or partial_amax_buf.dtype != torch.float32 or partial_amax_buf.shape != (tot_h, splits):
        partial_amax_buf = torch.empty((tot_h, splits), dtype=torch.float32, device=device)
    _qkv_absmax_stage1_kernel[(splits, tot_h)](q, k, v, partial_amax_buf, seq_len, hd, nqh, nkvh, q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), NUM_SPLITS=splits, BLOCK_M=block_m, BLOCK_D=block_d, EVEN_D=(hd == block_d), num_warps=8)
    _qkv_quant_stage2_kernel[(triton.cdiv(seq_len, block_m), tot_h)](q, k, v, partial_amax_buf, q_out, k_out, v_out, scales, seq_len, hd, nqh, nkvh, q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), q_out.stride(0), q_out.stride(1), k_out.stride(0), k_out.stride(1), v_out.stride(0), v_out.stride(1), NUM_SPLITS=splits, BLOCK_M=block_m, BLOCK_D=block_d, EVEN_D=(hd == block_d), FP8_MAX=_FP8_E4M3_MAX, EPS=1e-12, num_warps=8)
    return q_out, k_out, v_out, scales[:nqh], scales[nqh : nqh + nkvh], scales[nqh + nkvh :]


def fused_packed_qkv_dynamic_fp8_quant(qkv: torch.Tensor, num_q_heads: int, num_kv_heads: int, head_dim: int, partial_amax_buf: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    n = qkv.shape[0]
    qkv_2d = qkv.reshape(n, (num_q_heads + 2 * num_kv_heads) * head_dim)
    qe, kve = num_q_heads * head_dim, num_kv_heads * head_dim
    return fused_qkv_dynamic_fp8_quant(qkv_2d[:, :qe].view(n, num_q_heads, head_dim), qkv_2d[:, qe : qe + kve].view(n, num_kv_heads, head_dim), qkv_2d[:, qe + kve :].view(n, num_kv_heads, head_dim), partial_amax_buf=partial_amax_buf)


class SM90FP8RaggedPrefillOp:
    """SM90 Hopper FA3 FP8 ragged prefill operator with zero-sync dynamic quantization."""

    def __init__(self, attn_configs: AttentionConfigs) -> None:
        self.g_workspace_buffer: Optional[torch.Tensor] = None
        if BatchPrefillWithRaggedKVCacheWrapper is None:
            raise RuntimeError("FlashInfer BatchPrefillWithRaggedKVCacheWrapper is unavailable")
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import get_py_flashinfer_workspace_buffer
        self.attn_configs, self.head_dim, self.head_num, self.kv_head_num = attn_configs, attn_configs.size_per_head, attn_configs.head_num, attn_configs.kv_head_num
        self.q_size, self.kv_size, self.dtype, self.is_causal = self.head_num * self.head_dim, self.kv_head_num * self.head_dim, attn_configs.dtype, attn_configs.is_causal
        self.sm_scale = attn_configs.softmax_extra_scale / attn_configs.q_scaling * (self.head_dim**-0.5)
        self.g_workspace_buffer = get_py_flashinfer_workspace_buffer()
        self.prefill_wrapper = BatchPrefillWithRaggedKVCacheWrapper(self.g_workspace_buffer, kv_layout="NHD", backend="fa3")
        self._partial_amax_buf: Optional[torch.Tensor] = None

    def __del__(self) -> None:
        if self.g_workspace_buffer is not None:
            from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import release_py_flashinfer_workspace_buffer
            release_py_flashinfer_workspace_buffer(self.g_workspace_buffer)

    def _get_partial_amax_buf(self, device: torch.device, total_tokens: int = 0) -> torch.Tensor:
        del total_tokens
        shape = (self.head_num + 2 * self.kv_head_num, _QUANT_STAGE1_SPLITS)
        if self._partial_amax_buf is None or self._partial_amax_buf.device != device or self._partial_amax_buf.shape != shape:
            self._partial_amax_buf = torch.empty(shape, dtype=torch.float32, device=device)
        return self._partial_amax_buf

    def prepare(self, attn_inputs: PyAttentionInputs) -> None:
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import plan_flashinfer_wrapper_with_workspace_growth
        il = attn_inputs.input_lengths
        bs = il.size(0)
        if not il.is_cuda:
            qo_indptr = torch.zeros(bs + 1, dtype=torch.int32)
            torch.cumsum(il.to(torch.int32), dim=0, out=qo_indptr[1:])
        else:
            qo_indptr = attn_inputs.cu_seqlens_device[: bs + 1]
        self.g_workspace_buffer = plan_flashinfer_wrapper_with_workspace_growth(
            self.prefill_wrapper, self.g_workspace_buffer,
            lambda: self.prefill_wrapper.plan(qo_indptr, qo_indptr, self.head_num, self.kv_head_num, self.head_dim, self.head_dim, causal=self.is_causal, sm_scale=self.sm_scale, q_data_type=torch.float8_e4m3fn, kv_data_type=torch.float8_e4m3fn, o_data_type=self.dtype),
        )

    def forward_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        total_tokens = q.shape[0]
        if total_tokens == 0:
            return torch.empty((0, self.head_num, self.head_dim), dtype=self.dtype, device=q.device)
        q, k, v = (t if t.dtype == self.dtype else t.to(self.dtype) for t in (q, k, v))
        q_fp8, k_fp8, v_fp8, sq, sk, sv = fused_qkv_dynamic_fp8_quant(q, k, v, partial_amax_buf=self._get_partial_amax_buf(q.device, total_tokens=total_tokens))
        out = torch.empty((total_tokens, self.head_num, self.head_dim), dtype=self.dtype, device=q.device)
        self.prefill_wrapper.run(q_fp8, k_fp8, v_fp8, sq, sk, sv, out=out)
        return out

    def forward(self, fmha_input: torch.Tensor) -> torch.Tensor:
        total_tokens = fmha_input.shape[0]
        if total_tokens == 0:
            return torch.empty((0, self.q_size), dtype=self.dtype, device=fmha_input.device)
        qkv_2d = fmha_input.reshape(total_tokens, -1)
        return self.forward_qkv(
            qkv_2d[:, : self.q_size].view(total_tokens, self.head_num, self.head_dim),
            qkv_2d[:, self.q_size : self.q_size + self.kv_size].view(total_tokens, self.kv_head_num, self.head_dim),
            qkv_2d[:, self.q_size + self.kv_size :].view(total_tokens, self.kv_head_num, self.head_dim),
        ).reshape(total_tokens, self.q_size)
