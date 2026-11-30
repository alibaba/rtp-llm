"""SM90 FA3 FP8 ragged prefill FMHA with fused 2-stage dynamic Triton quantization.

Disabled by default (opt in via ``fmha_config.enable_sm90_fp8_prefill=True``). When enabled
for eligible SM90 BF16/FP16 non-prefix prefill batches with max seqlen >= 2048,
packed or strided Q/K/V tensors are dynamically quantized to ``torch.float8_e4m3fn``
on GPU with zero D2H synchronization, and dispatched to FlashInfer's Hopper FA3
``BatchPrefillWithRaggedKVCacheWrapper(backend="fa3")`` using per-head GPU scale tensors.
"""

import logging
from typing import Any, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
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
_FP8_E4M3_MAX = 448.0
_QUANT_STAGE1_SPLITS = 32
_SUPPORTED_HEAD_DIMS = (64, 128, 256)


def is_sm90_fp8_prefill_enabled(fmha_config: Optional[Any] = None) -> bool:
    """Return True only when SM90 FP8 ragged prefill is explicitly enabled."""
    if fmha_config is not None:
        cfg_val = getattr(fmha_config, "enable_sm90_fp8_prefill", None)
        if cfg_val is not None:
            return bool(cfg_val)
    return False


def supports_sm90_fp8_prefill_config(attn_configs: AttentionConfigs) -> bool:
    """Return True if ``attn_configs`` is compatible with SM90 FA3 FP8 prefill."""
    if BatchPrefillWithRaggedKVCacheWrapper is None or not HAS_TRITON or not is_sm90():
        return False
    if attn_configs.dtype not in (torch.bfloat16, torch.float16):
        return False
    if attn_configs.kv_cache_dtype != KvCacheDataType.BASE:
        return False
    if getattr(attn_configs, "use_mla", False):
        return False
    if getattr(attn_configs, "sliding_window", 0) > 0:
        return False
    if getattr(attn_configs, "logits_soft_cap", 0.0) > 0.0:
        return False
    if getattr(attn_configs, "use_logn_attn", False):
        return False
    head_num = getattr(attn_configs, "head_num", 0)
    kv_head_num = getattr(attn_configs, "kv_head_num", 0)
    if head_num <= 0 or kv_head_num <= 0 or head_num % kv_head_num != 0:
        return False
    head_dim = getattr(attn_configs, "size_per_head", 0)
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        return False
    v_head_dim = getattr(attn_configs, "v_head_dim", 0)
    if v_head_dim not in (0, head_dim):
        return False
    return True


def _extract_prefill_seq_stats(
    attn_inputs: PyAttentionInputs,
) -> Tuple[int, int, int]:
    """Return ``(min_seqlen, max_seqlen, total_tokens)`` from host ``input_lengths`` without D2H sync."""
    input_lengths = getattr(attn_inputs, "input_lengths", None)
    if input_lengths is None or input_lengths.numel() == 0 or input_lengths.is_cuda:
        return 0, 0, 0
    vals = [int(v) for v in input_lengths.detach().reshape(-1).tolist()]
    return min(vals), max(vals), sum(vals)


def should_use_sm90_fp8_prefill(
    attn_configs: AttentionConfigs,
    attn_inputs: PyAttentionInputs,
    fmha_config: Optional[Any] = None,
) -> bool:
    """Check config flag, hardware/config eligibility, prefix absence, and min seqlen."""
    if not is_sm90_fp8_prefill_enabled(fmha_config=fmha_config):
        return False
    if getattr(attn_inputs, "is_cuda_graph", False):
        return False
    if not supports_sm90_fp8_prefill_config(attn_configs):
        return False
    prefix_lengths = getattr(attn_inputs, "prefix_lengths", None)
    if prefix_lengths is not None and prefix_lengths.numel() > 0:
        if prefix_lengths.is_cuda:
            return False
        if bool(prefix_lengths.any().item()):
            return False
    min_item_len, max_seqlen, total_tokens = _extract_prefill_seq_stats(attn_inputs)
    if min_item_len <= 0 or total_tokens <= 0:
        return False
    return max_seqlen >= DEFAULT_SM90_FMHA_FP8_MIN_SEQLEN


if HAS_TRITON:

    @triton.jit
    def _qkv_absmax_stage1_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        partial_amax_ptr,
        seq_len,
        head_dim,
        num_q_heads,
        num_kv_heads,
        sq_n,
        sq_h,
        sk_n,
        sk_h,
        sv_n,
        sv_h,
        NUM_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)

        is_q = pid_h < num_q_heads
        is_k = (pid_h >= num_q_heads) & (pid_h < num_q_heads + num_kv_heads)
        local_h = tl.where(
            is_q,
            pid_h,
            tl.where(is_k, pid_h - num_q_heads, pid_h - num_q_heads - num_kv_heads),
        )
        in_base = tl.where(
            is_q,
            q_ptr + local_h.to(tl.int64) * sq_h,
            tl.where(
                is_k,
                k_ptr + local_h.to(tl.int64) * sk_h,
                v_ptr + local_h.to(tl.int64) * sv_h,
            ),
        )
        in_stride_n = tl.where(is_q, sq_n, tl.where(is_k, sk_n, sv_n))

        rows_per_split = tl.cdiv(seq_len, NUM_SPLITS)
        row_start = pid_s * rows_per_split
        row_end = tl.minimum(row_start + rows_per_split, seq_len)

        offs_d = tl.arange(0, BLOCK_D)
        acc_max = tl.zeros((), dtype=tl.float32)

        num_iters = tl.cdiv(tl.maximum(0, row_end - row_start), BLOCK_M)
        for i in range(0, num_iters):
            offs_m = row_start + i * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < row_end
            ptrs = (
                in_base + offs_m[:, None].to(tl.int64) * in_stride_n + offs_d[None, :]
            )
            if EVEN_D:
                x = tl.load(ptrs, mask=mask_m[:, None], other=0.0)
            else:
                mask = mask_m[:, None] & (offs_d[None, :] < head_dim)
                x = tl.load(ptrs, mask=mask, other=0.0)
            block_max = tl.max(tl.abs(x.to(tl.float32)))
            acc_max = tl.maximum(acc_max, block_max)

        tl.store(partial_amax_ptr + pid_h * NUM_SPLITS + pid_s, acc_max)

    @triton.jit
    def _qkv_quant_stage2_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        partial_amax_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        scales_ptr,
        seq_len,
        head_dim,
        num_q_heads,
        num_kv_heads,
        sq_n,
        sq_h,
        sk_n,
        sk_h,
        sv_n,
        sv_h,
        oq_n,
        oq_h,
        ok_n,
        ok_h,
        ov_n,
        ov_h,
        NUM_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
        FP8_MAX: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        s_offs = tl.arange(0, NUM_SPLITS)
        partial = tl.load(partial_amax_ptr + pid_h * NUM_SPLITS + s_offs)
        amax = tl.max(partial, axis=0)

        has_nonzero = amax > EPS
        scale = tl.where(has_nonzero, amax * (1.0 / FP8_MAX), 1.0)
        inv_scale = tl.where(has_nonzero, FP8_MAX / tl.maximum(amax, EPS), 0.0)

        if pid_m == 0:
            tl.store(scales_ptr + pid_h, scale)

        is_q = pid_h < num_q_heads
        is_k = (pid_h >= num_q_heads) & (pid_h < num_q_heads + num_kv_heads)
        local_h = tl.where(
            is_q,
            pid_h,
            tl.where(is_k, pid_h - num_q_heads, pid_h - num_q_heads - num_kv_heads),
        )
        in_base = tl.where(
            is_q,
            q_ptr + local_h.to(tl.int64) * sq_h,
            tl.where(
                is_k,
                k_ptr + local_h.to(tl.int64) * sk_h,
                v_ptr + local_h.to(tl.int64) * sv_h,
            ),
        )
        in_stride_n = tl.where(is_q, sq_n, tl.where(is_k, sk_n, sv_n))

        out_base = tl.where(
            is_q,
            q_out_ptr + local_h.to(tl.int64) * oq_h,
            tl.where(
                is_k,
                k_out_ptr + local_h.to(tl.int64) * ok_h,
                v_out_ptr + local_h.to(tl.int64) * ov_h,
            ),
        )
        out_stride_n = tl.where(is_q, oq_n, tl.where(is_k, ok_n, ov_n))

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_len

        in_ptrs = in_base + offs_m[:, None].to(tl.int64) * in_stride_n + offs_d[None, :]
        out_ptrs = (
            out_base + offs_m[:, None].to(tl.int64) * out_stride_n + offs_d[None, :]
        )

        if EVEN_D:
            x = tl.load(in_ptrs, mask=mask_m[:, None], other=0.0)
            q_val = tl.clamp(x.to(tl.float32) * inv_scale, -FP8_MAX, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(out_ptrs, q_val, mask=mask_m[:, None])
        else:
            mask = mask_m[:, None] & (offs_d[None, :] < head_dim)
            x = tl.load(in_ptrs, mask=mask, other=0.0)
            q_val = tl.clamp(x.to(tl.float32) * inv_scale, -FP8_MAX, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(out_ptrs, q_val, mask=mask)


def _select_block_m(block_d: int) -> int:
    if block_d <= 64:
        return 64
    if block_d <= 128:
        return 32
    return 16


def fused_qkv_dynamic_fp8_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    partial_amax_buf: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Dynamically quantize strided or contiguous Q/K/V into ``float8_e4m3fn``.

    Computes per-head dynamic scales without D2H sync:
      - ``scale_q``: ``[num_q_heads]`` float32
      - ``scale_k``: ``[num_kv_heads]`` float32
      - ``scale_v``: ``[num_kv_heads]`` float32
    FlashInfer SM90 FA3 reads ``maybe_scale_{q,k,v}[head_idx]`` directly on GPU.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fused_qkv_dynamic_fp8_quant")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(
            f"Expected 3D Q/K/V [seq_len, heads, head_dim], got {q.shape}, {k.shape}, {v.shape}"
        )
    seq_len, num_q_heads, head_dim = q.shape
    if k.shape[0] != seq_len or v.shape[0] != seq_len:
        raise ValueError("Q, K, V must share seq_len in dim 0")
    if k.shape[1] != v.shape[1] or k.shape[2] != head_dim or v.shape[2] != head_dim:
        raise ValueError("K and V head counts and head_dim must match Q head_dim")
    num_kv_heads = k.shape[1]
    total_heads = num_q_heads + 2 * num_kv_heads
    device = q.device

    if q.stride(2) != 1:
        q = q.contiguous()
    if k.stride(2) != 1:
        k = k.contiguous()
    if v.stride(2) != 1:
        v = v.contiguous()

    q_out = torch.empty(
        (seq_len, num_q_heads, head_dim), dtype=torch.float8_e4m3fn, device=device
    )
    k_out = torch.empty(
        (seq_len, num_kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device
    )
    v_out = torch.empty(
        (seq_len, num_kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device
    )

    if seq_len == 0:
        scales = torch.ones((total_heads,), dtype=torch.float32, device=device)
        return (
            q_out,
            k_out,
            v_out,
            scales[:num_q_heads],
            scales[num_q_heads : num_q_heads + num_kv_heads],
            scales[num_q_heads + num_kv_heads :],
        )

    block_d = triton.next_power_of_2(head_dim)
    even_d = head_dim == block_d
    block_m = _select_block_m(block_d)
    num_splits = _QUANT_STAGE1_SPLITS

    scales = torch.empty((total_heads,), dtype=torch.float32, device=device)
    if (
        partial_amax_buf is None
        or partial_amax_buf.device != device
        or partial_amax_buf.dtype != torch.float32
        or partial_amax_buf.shape != (total_heads, num_splits)
    ):
        partial_amax_buf = torch.empty(
            (total_heads, num_splits), dtype=torch.float32, device=device
        )

    grid1 = (num_splits, total_heads)
    _qkv_absmax_stage1_kernel[grid1](
        q,
        k,
        v,
        partial_amax_buf,
        seq_len,
        head_dim,
        num_q_heads,
        num_kv_heads,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        EVEN_D=even_d,
        num_warps=8,
    )

    grid2 = (triton.cdiv(seq_len, block_m), total_heads)
    _qkv_quant_stage2_kernel[grid2](
        q,
        k,
        v,
        partial_amax_buf,
        q_out,
        k_out,
        v_out,
        scales,
        seq_len,
        head_dim,
        num_q_heads,
        num_kv_heads,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        v_out.stride(0),
        v_out.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        EVEN_D=even_d,
        FP8_MAX=_FP8_E4M3_MAX,
        EPS=1e-12,
        num_warps=8,
    )

    scale_q = scales[:num_q_heads]
    scale_k = scales[num_q_heads : num_q_heads + num_kv_heads]
    scale_v = scales[num_q_heads + num_kv_heads :]
    return q_out, k_out, v_out, scale_q, scale_k, scale_v


def fused_packed_qkv_dynamic_fp8_quant(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    partial_amax_buf: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Slice packed QKV ``[N, (H_q + 2*H_kv)*D]`` without copy and run fused FP8 quant."""
    total_tokens = qkv.shape[0]
    qkv_2d = qkv.reshape(total_tokens, (num_q_heads + 2 * num_kv_heads) * head_dim)
    q_elems = num_q_heads * head_dim
    kv_elems = num_kv_heads * head_dim
    q = qkv_2d[:, :q_elems].view(total_tokens, num_q_heads, head_dim)
    k = qkv_2d[:, q_elems : q_elems + kv_elems].view(
        total_tokens, num_kv_heads, head_dim
    )
    v = qkv_2d[:, q_elems + kv_elems :].view(total_tokens, num_kv_heads, head_dim)
    return fused_qkv_dynamic_fp8_quant(q, k, v, partial_amax_buf=partial_amax_buf)


class SM90FP8RaggedPrefillOp:
    """SM90 Hopper FA3 FP8 ragged prefill operator with zero-sync dynamic quantization."""

    def __init__(self, attn_configs: AttentionConfigs) -> None:
        if BatchPrefillWithRaggedKVCacheWrapper is None:
            raise RuntimeError(
                "FlashInfer BatchPrefillWithRaggedKVCacheWrapper is unavailable"
            )
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
            get_py_flashinfer_workspace_buffer,
        )

        self.attn_configs = attn_configs
        self.head_dim = attn_configs.size_per_head
        self.head_num = attn_configs.head_num
        self.kv_head_num = attn_configs.kv_head_num
        self.q_size = self.head_num * self.head_dim
        self.kv_size = self.kv_head_num * self.head_dim
        self.dtype = attn_configs.dtype
        self.is_causal = attn_configs.is_causal
        self.sm_scale = (
            attn_configs.softmax_extra_scale
            / attn_configs.q_scaling
            * (self.head_dim**-0.5)
        )
        self.g_workspace_buffer = get_py_flashinfer_workspace_buffer()
        self.prefill_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            self.g_workspace_buffer,
            kv_layout="NHD",
            backend="fa3",
        )
        self._partial_amax_buf: Optional[torch.Tensor] = None

    def __del__(self) -> None:
        buf = getattr(self, "g_workspace_buffer", None)
        if buf is not None:
            from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
                release_py_flashinfer_workspace_buffer,
            )

            release_py_flashinfer_workspace_buffer(buf)

    def _get_partial_amax_buf(
        self, device: torch.device, total_tokens: int = 0
    ) -> torch.Tensor:
        del total_tokens
        total_heads = self.head_num + 2 * self.kv_head_num
        if (
            self._partial_amax_buf is None
            or self._partial_amax_buf.device != device
            or self._partial_amax_buf.shape != (total_heads, _QUANT_STAGE1_SPLITS)
        ):
            self._partial_amax_buf = torch.empty(
                (total_heads, _QUANT_STAGE1_SPLITS),
                dtype=torch.float32,
                device=device,
            )
        return self._partial_amax_buf

    def prepare(self, attn_inputs: PyAttentionInputs) -> None:
        """Plan FA3 ragged FP8 wrapper for the current prefill batch."""
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
            plan_flashinfer_wrapper_with_workspace_growth,
        )

        input_lengths = attn_inputs.input_lengths
        batch_size = input_lengths.size(0)
        if not input_lengths.is_cuda:
            qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
            torch.cumsum(input_lengths.to(torch.int32), dim=0, out=qo_indptr[1:])
        else:
            qo_indptr = attn_inputs.cu_seqlens_device[: batch_size + 1]

        self.g_workspace_buffer = plan_flashinfer_wrapper_with_workspace_growth(
            self.prefill_wrapper,
            self.g_workspace_buffer,
            lambda: self.prefill_wrapper.plan(
                qo_indptr,
                qo_indptr,
                self.head_num,
                self.kv_head_num,
                self.head_dim,
                self.head_dim,
                causal=self.is_causal,
                sm_scale=self.sm_scale,
                q_data_type=torch.float8_e4m3fn,
                kv_data_type=torch.float8_e4m3fn,
                o_data_type=self.dtype,
            ),
        )

    def forward_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Run fused dynamic FP8 quant + SM90 FA3 prefill on 3D ``[N, H, D]`` Q/K/V."""
        total_tokens = q.shape[0]
        if total_tokens == 0:
            return torch.empty(
                (0, self.head_num, self.head_dim), dtype=self.dtype, device=q.device
            )
        if q.dtype != self.dtype:
            q = q.to(self.dtype)
        if k.dtype != self.dtype:
            k = k.to(self.dtype)
        if v.dtype != self.dtype:
            v = v.to(self.dtype)

        q_fp8, k_fp8, v_fp8, scale_q, scale_k, scale_v = fused_qkv_dynamic_fp8_quant(
            q,
            k,
            v,
            partial_amax_buf=self._get_partial_amax_buf(
                q.device, total_tokens=total_tokens
            ),
        )
        out = torch.empty(
            (total_tokens, self.head_num, self.head_dim),
            dtype=self.dtype,
            device=q.device,
        )
        self.prefill_wrapper.run(
            q_fp8,
            k_fp8,
            v_fp8,
            scale_q,
            scale_k,
            scale_v,
            out=out,
        )
        return out

    def forward(self, fmha_input: torch.Tensor) -> torch.Tensor:
        """Run fused dynamic FP8 quant + SM90 FA3 prefill on packed QKV."""
        total_tokens = fmha_input.shape[0]
        if total_tokens == 0:
            return torch.empty(
                (0, self.q_size), dtype=self.dtype, device=fmha_input.device
            )
        qkv_2d = fmha_input.reshape(total_tokens, -1)
        q = qkv_2d[:, : self.q_size].view(total_tokens, self.head_num, self.head_dim)
        k = qkv_2d[:, self.q_size : self.q_size + self.kv_size].view(
            total_tokens, self.kv_head_num, self.head_dim
        )
        v = qkv_2d[:, self.q_size + self.kv_size :].view(
            total_tokens, self.kv_head_num, self.head_dim
        )
        return self.forward_qkv(q, k, v).reshape(total_tokens, self.q_size)
