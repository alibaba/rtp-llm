"""FlashAttention-4 paged attention for SM10x fixed-width non-causal CUDA graphs.

Eliminates per-replay host ``plan()`` overhead on Blackwell (SM100/SM103)
non-causal short-query graphs (e.g. DSpark/DFlash block proposals) by running:
  1. One fused Triton kernel inside the captured graph that updates
     ``cache_seqlens``, applies non-interleaved RoPE to Q and K, casts Q/K/V to
     BF16/FP16 or unit-scale FP8, and writes K/V directly to paged KV cache.
  2. FlashAttention-4 SM100 CuTe-DSL paged attention (``pack_gqa=True``,
     device-resident ``seqused_k`` and ``page_table``, optional Split-K).

Neither capture replay nor metadata updates require host synchronization or
FlashInfer ``plan()`` calls (``cuda_graph_preparation_in_graph = True``).
"""

from __future__ import annotations

import importlib
import os
import sys
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flash_attn_3 import (
    _MAX_QUERY_WIDTH,
    _fixed_width_active_prefix,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.models_py.utils.arch import get_num_device_sms, is_sm10x
from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path
from rtp_llm.ops import (
    AttentionConfigs,
    KvCacheDataType,
    ParallelismConfig,
    RopeStyle,
    get_rope_cache_once,
)
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_MAX_SPLITS = 8
_FP8_E4M3_MAX = 448.0


def _ensure_fa4_package_path() -> Optional[Path]:
    """Locate the standalone ``flash-attn-4`` package directory if installed."""
    try:
        dist = metadata.distribution("flash-attn-4")
    except metadata.PackageNotFoundError:
        return None
    fa4_pkg = Path(dist.locate_file("flash_attn"))
    if not (fa4_pkg / "cute" / "interface.py").is_file():
        return None
    return fa4_pkg


@lru_cache(maxsize=1)
def _load_fa4_fwd() -> Optional[Callable[..., Any]]:
    """Lazily resolve ``flash_attn.cute.interface._flash_attn_fwd`` from FA4."""
    try:
        setup_cutlass_import_path()
        fa4_pkg = _ensure_fa4_package_path()
        if fa4_pkg is not None:
            fa4_site = str(fa4_pkg.parent)
            if fa4_site not in sys.path:
                sys.path.insert(0, fa4_site)
            existing = sys.modules.get("flash_attn")
            if existing is not None and hasattr(existing, "__path__"):
                fa4_pkg_str = str(fa4_pkg)
                if fa4_pkg_str not in existing.__path__:
                    existing.__path__.insert(0, fa4_pkg_str)
            else:
                # Import root flash_attn first, then prioritize FA4's cute
                # submodule so FA2 root APIs remain intact alongside FA4 CuTe.
                try:
                    pkg = importlib.import_module("flash_attn")
                    if hasattr(pkg, "__path__"):
                        fa4_pkg_str = str(fa4_pkg)
                        if fa4_pkg_str not in pkg.__path__:
                            pkg.__path__.insert(0, fa4_pkg_str)
                except Exception:
                    pass
        from flash_attn.cute.interface import _flash_attn_fwd

        return _flash_attn_fwd
    except Exception:
        return None


def _sm10x_short_graph_num_splits(
    batch_size: int, kv_head_num: int, sm_count: int
) -> int:
    """Choose FA4 SM100 Split-K count targeting ~1 CTA/SM with pack_gqa=True.

    With ``pack_gqa=True`` and ``query_width * (Hq / Hkv) <= tile_m (128)``,
    FA4 schedules one M-tile CTA per ``(batch, kv_head)``. Splitting KV across
    up to 8 CTAs keeps SM10x saturated across both short (256) and long (16K+)
    contexts while bounding combine overhead.
    """
    if batch_size <= 0 or kv_head_num <= 0 or sm_count <= 0:
        raise ValueError("batch_size, kv_head_num and sm_count must be positive")
    active_ctas = batch_size * kv_head_num
    if active_ctas >= sm_count:
        return 1
    return max(1, min(_MAX_SPLITS, sm_count // active_ctas))


if triton is not None:

    @triton.jit
    def _fused_short_graph_rope_kv_write_kernel(
        qkv_ptr,
        q_out_ptr,
        cache_ptr,
        cos_sin_ptr,
        prefix_lens_ptr,
        input_lens_ptr,
        block_table_ptr,
        cache_seqlens_ptr,
        qkv_row_stride,
        q_out_batch_stride,
        q_out_seq_stride,
        q_out_head_stride,
        cos_sin_row_stride,
        table_row_stride,
        table_col_stride,
        cache_block_stride,
        cache_plane_stride,
        cache_head_stride,
        cache_slot_stride,
        MAX_POS,
        TABLE_COLS,
        CACHE_BLOCKS,
        Q_WIDTH: tl.constexpr,
        Q_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROPE_HALF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        IS_FP8: tl.constexpr,
        FP8_MAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        req = row // Q_WIDTH
        q_idx = row % Q_WIDTH

        pref_len = tl.load(prefix_lens_ptr + req).to(tl.int64)
        in_len = tl.load(input_lens_ptr + req).to(tl.int64)
        active_req = (in_len > 0) & (pref_len >= 0)
        if q_idx == 0 and head == 0:
            seq_len = tl.where(active_req, pref_len + in_len, 0).to(tl.int32)
            tl.store(cache_seqlens_ptr + req, seq_len)

        active_tok = active_req & (q_idx < in_len)
        pos = pref_len + q_idx
        d = tl.arange(0, HEAD_DIM)

        if head < Q_HEADS:
            q_out_base = (
                req * q_out_batch_stride
                + q_idx * q_out_seq_stride
                + head * q_out_head_stride
            )
            if not active_tok:
                zeros = tl.zeros((HEAD_DIM,), dtype=tl.float32)
                if IS_FP8:
                    tl.store(q_out_ptr + q_out_base + d, zeros.to(tl.float8e4nv))
                else:
                    tl.store(
                        q_out_ptr + q_out_base + d,
                        zeros.to(q_out_ptr.dtype.element_ty),
                    )
                return

            q_src_base = row * qkv_row_stride + head * HEAD_DIM
            q_raw = tl.load(qkv_ptr + q_src_base + d).to(tl.float32)
            if ROPE_HALF > 0:
                safe_pos = tl.where((pos >= 0) & (pos < MAX_POS), pos, 0)
                half_idx = tl.arange(0, ROPE_HALF)
                cos = tl.load(
                    cos_sin_ptr + safe_pos * cos_sin_row_stride + half_idx
                ).to(tl.float32)
                sin = tl.load(
                    cos_sin_ptr + safe_pos * cos_sin_row_stride + ROPE_HALF + half_idx
                ).to(tl.float32)
                q_first = tl.load(qkv_ptr + q_src_base + half_idx).to(tl.float32)
                q_second = tl.load(qkv_ptr + q_src_base + ROPE_HALF + half_idx).to(
                    tl.float32
                )
                rot_first = q_first * cos - q_second * sin
                rot_second = q_second * cos + q_first * sin
                if IS_FP8:
                    rot_first = tl.minimum(tl.maximum(rot_first, -FP8_MAX), FP8_MAX)
                    rot_second = tl.minimum(tl.maximum(rot_second, -FP8_MAX), FP8_MAX)
                    if 2 * ROPE_HALF < HEAD_DIM:
                        q_tail = tl.minimum(tl.maximum(q_raw, -FP8_MAX), FP8_MAX)
                        tl.store(
                            q_out_ptr + q_out_base + d, q_tail.to(tl.float8e4nv)
                        )
                    tl.store(
                        q_out_ptr + q_out_base + half_idx,
                        rot_first.to(tl.float8e4nv),
                    )
                    tl.store(
                        q_out_ptr + q_out_base + ROPE_HALF + half_idx,
                        rot_second.to(tl.float8e4nv),
                    )
                else:
                    out_ty = q_out_ptr.dtype.element_ty
                    if 2 * ROPE_HALF < HEAD_DIM:
                        tl.store(q_out_ptr + q_out_base + d, q_raw.to(out_ty))
                    tl.store(
                        q_out_ptr + q_out_base + half_idx, rot_first.to(out_ty)
                    )
                    tl.store(
                        q_out_ptr + q_out_base + ROPE_HALF + half_idx,
                        rot_second.to(out_ty),
                    )
            else:
                if IS_FP8:
                    q_out = tl.minimum(tl.maximum(q_raw, -FP8_MAX), FP8_MAX)
                    tl.store(q_out_ptr + q_out_base + d, q_out.to(tl.float8e4nv))
                else:
                    tl.store(
                        q_out_ptr + q_out_base + d,
                        q_raw.to(q_out_ptr.dtype.element_ty),
                    )
            return

        # KV head: apply RoPE to K, cast K/V to cache dtype, write to paged KV cache.
        if not active_tok or pos < 0:
            return
        page_idx = pos // PAGE_SIZE
        slot = pos % PAGE_SIZE
        if page_idx >= TABLE_COLS:
            return
        page_id = tl.load(
            block_table_ptr + req * table_row_stride + page_idx * table_col_stride
        ).to(tl.int64)
        if page_id < 0 or page_id >= CACHE_BLOCKS:
            return

        kv_head = head - Q_HEADS
        k_src_base = row * qkv_row_stride + (Q_HEADS + kv_head) * HEAD_DIM
        v_src_base = row * qkv_row_stride + (Q_HEADS + KV_HEADS + kv_head) * HEAD_DIM

        cache_k_base = (
            page_id * cache_block_stride
            + kv_head * cache_head_stride
            + slot * cache_slot_stride
        )
        cache_v_base = cache_k_base + cache_plane_stride

        k_raw = tl.load(qkv_ptr + k_src_base + d).to(tl.float32)
        v_raw = tl.load(qkv_ptr + v_src_base + d).to(tl.float32)

        if ROPE_HALF > 0:
            safe_pos = tl.where(pos < MAX_POS, pos, 0)
            half_idx = tl.arange(0, ROPE_HALF)
            cos = tl.load(
                cos_sin_ptr + safe_pos * cos_sin_row_stride + half_idx
            ).to(tl.float32)
            sin = tl.load(
                cos_sin_ptr + safe_pos * cos_sin_row_stride + ROPE_HALF + half_idx
            ).to(tl.float32)
            k_first = tl.load(qkv_ptr + k_src_base + half_idx).to(tl.float32)
            k_second = tl.load(qkv_ptr + k_src_base + ROPE_HALF + half_idx).to(
                tl.float32
            )
            rot_first = k_first * cos - k_second * sin
            rot_second = k_second * cos + k_first * sin
            if IS_FP8:
                rot_first = tl.minimum(tl.maximum(rot_first, -FP8_MAX), FP8_MAX)
                rot_second = tl.minimum(tl.maximum(rot_second, -FP8_MAX), FP8_MAX)
                v_out = tl.minimum(tl.maximum(v_raw, -FP8_MAX), FP8_MAX)
                if 2 * ROPE_HALF < HEAD_DIM:
                    k_tail = tl.minimum(tl.maximum(k_raw, -FP8_MAX), FP8_MAX)
                    tl.store(cache_ptr + cache_k_base + d, k_tail.to(tl.float8e4nv))
                tl.store(
                    cache_ptr + cache_k_base + half_idx,
                    rot_first.to(tl.float8e4nv),
                )
                tl.store(
                    cache_ptr + cache_k_base + ROPE_HALF + half_idx,
                    rot_second.to(tl.float8e4nv),
                )
                tl.store(cache_ptr + cache_v_base + d, v_out.to(tl.float8e4nv))
            else:
                c_ty = cache_ptr.dtype.element_ty
                if 2 * ROPE_HALF < HEAD_DIM:
                    tl.store(cache_ptr + cache_k_base + d, k_raw.to(c_ty))
                tl.store(cache_ptr + cache_k_base + half_idx, rot_first.to(c_ty))
                tl.store(
                    cache_ptr + cache_k_base + ROPE_HALF + half_idx,
                    rot_second.to(c_ty),
                )
                tl.store(cache_ptr + cache_v_base + d, v_raw.to(c_ty))
        else:
            if IS_FP8:
                k_out = tl.minimum(tl.maximum(k_raw, -FP8_MAX), FP8_MAX)
                v_out = tl.minimum(tl.maximum(v_raw, -FP8_MAX), FP8_MAX)
                tl.store(cache_ptr + cache_k_base + d, k_out.to(tl.float8e4nv))
                tl.store(cache_ptr + cache_v_base + d, v_out.to(tl.float8e4nv))
            else:
                c_ty = cache_ptr.dtype.element_ty
                tl.store(cache_ptr + cache_k_base + d, k_raw.to(c_ty))
                tl.store(cache_ptr + cache_v_base + d, v_raw.to(c_ty))


def _resolve_rope_cache(
    attn_configs: AttentionConfigs,
) -> tuple[Optional[torch.Tensor], int]:
    """Return ``(cos_sin_cache, rope_dim)`` for non-interleaved RoPE."""
    rope_config = getattr(attn_configs, "rope_config", None)
    if rope_config is None or rope_config.style == RopeStyle.No:
        return None, 0
    rope_dim = int(getattr(rope_config, "dim", attn_configs.size_per_head))
    if (
        rope_dim <= 0
        or rope_dim > attn_configs.size_per_head
        or rope_dim % 2 != 0
        or ((rope_dim // 2) & ((rope_dim // 2) - 1)) != 0
    ):
        return None, -1
    max_pos = (
        int(attn_configs.max_seq_len) + int(attn_configs.gen_num_per_cycle) + 1
    )
    try:
        rope_cache = get_rope_cache_once(
            rope_config, max_pos, is_cuda=True, interleave=False
        )
        data = rope_cache.data
        if data is None or not data.is_cuda or data.ndim != 2 or data.shape[1] < rope_dim:
            return None, -1
        return data, rope_dim
    except Exception:
        return None, -1


class FlashAttn4PagedShortGraphImpl(FMHAImplBase):
    """FA4 SM100 paged attention for SM10x non-causal short-query CUDA graphs.

    Runs RoPE, KV cache write, ``cache_seqlens`` refresh, and FlashAttention-4
    entirely on GPU inside the captured graph with zero host ``plan()`` calls.
    """

    cuda_graph_device_metadata_only = True
    cuda_graph_uses_device_metadata = True
    cuda_graph_preparation_in_graph = True
    skip_host_block_table_mirror_d2h = True

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        del parallelism_config
        graph_geometry = _fixed_width_active_prefix(attn_inputs.input_lengths)
        if graph_geometry is None:
            raise ValueError("invalid fixed-width CUDA graph input geometry")
        fa4_fwd = _load_fa4_fwd()
        if fa4_fwd is None:
            raise RuntimeError("FlashAttention-4 SM100 forward kernel is unavailable")

        self.attn_configs = attn_configs
        self.attn_inputs = attn_inputs
        self._fa4_fwd = fa4_fwd
        self.batch_size, self.query_width = graph_geometry
        self.head_num = int(attn_configs.head_num)
        self.kv_head_num = int(attn_configs.kv_head_num)
        self.head_dim = int(attn_configs.size_per_head)
        self.page_size = int(attn_configs.kernel_tokens_per_block)
        self.is_fp8 = attn_configs.kv_cache_dtype == KvCacheDataType.FP8
        self.num_splits = _sm10x_short_graph_num_splits(
            self.batch_size,
            self.kv_head_num,
            get_num_device_sms(),
        )
        self.softmax_scale = (
            attn_configs.softmax_extra_scale
            / attn_configs.q_scaling
            * (self.head_dim**-0.5)
        )

        cos_sin_cache, rope_dim = _resolve_rope_cache(attn_configs)
        if rope_dim < 0:
            raise ValueError("unsupported RoPE configuration for FA4 short graph")
        self._cos_sin_cache = cos_sin_cache
        self._rope_half = rope_dim // 2

        device = attn_inputs.kv_cache_kernel_block_id_device.device
        q_dtype = torch.float8_e4m3fn if self.is_fp8 else attn_configs.dtype
        self._q_out = torch.empty(
            (self.batch_size, self.query_width, self.head_num, self.head_dim),
            dtype=q_dtype,
            device=device,
        )
        self._out = torch.empty(
            (self.batch_size, self.query_width, self.head_num, self.head_dim),
            dtype=attn_configs.dtype,
            device=device,
        )
        self._cache_seqlens = torch.empty(
            self.batch_size, dtype=torch.int32, device=device
        )
        # Keep a tiny non-None dummy tensor for ROPE_HALF == 0 kernel launches.
        self._dummy_cos_sin = (
            torch.empty((1, 2), dtype=torch.float32, device=device)
            if self._cos_sin_cache is None
            else self._cos_sin_cache
        )
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if os.environ.get("RTP_LLM_DISABLE_FA4_SHORT_GRAPH", "0") == "1":
            return False
        if triton is None or not is_sm10x() or _load_fa4_fwd() is None:
            return False
        if (
            attn_configs.use_mla
            or attn_configs.is_causal
            or not attn_configs.need_rope_kv_cache
            or attn_configs.kv_cache_dtype
            not in (KvCacheDataType.BASE, KvCacheDataType.FP8)
            or attn_configs.size_per_head not in (64, 128)
            or attn_configs.head_num <= 0
            or attn_configs.kv_head_num <= 0
            or attn_configs.head_num % attn_configs.kv_head_num != 0
            or attn_configs.kernel_tokens_per_block <= 0
        ):
            return False
        if attn_configs.kv_cache_dtype == KvCacheDataType.FP8:
            if attn_configs.dtype != torch.bfloat16:
                return False
        elif attn_configs.dtype not in (torch.bfloat16, torch.float16):
            return False

        rope_config = getattr(attn_configs, "rope_config", None)
        if rope_config is not None and rope_config.style == RopeStyle.Mrope:
            return False
        _, rope_dim = _resolve_rope_cache(attn_configs)
        if rope_dim < 0:
            return False

        if not attn_inputs.is_prefill or not attn_inputs.is_cuda_graph:
            return False
        if (
            attn_inputs.input_lengths is None
            or attn_inputs.input_lengths.numel() == 0
            or attn_inputs.prefix_lengths is None
            or attn_inputs.prefix_lengths.numel() == 0
            or attn_inputs.kv_cache_kernel_block_id_device is None
            or attn_inputs.kv_cache_kernel_block_id_device.numel() == 0
        ):
            return False

        graph_geometry = _fixed_width_active_prefix(attn_inputs.input_lengths)
        if graph_geometry is None:
            return False
        graph_batch_size, query_width = graph_geometry
        return (
            1 < query_width <= _MAX_QUERY_WIDTH
            and attn_inputs.prefix_lengths.numel() >= graph_batch_size
            and attn_inputs.kv_cache_kernel_block_id_device.size(0) >= graph_batch_size
        )

    def support_cuda_graph(self) -> bool:
        return True

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs) -> None:
        # All metadata is refreshed in-graph from CudaGraphRunner's fixed-address
        # device tensors; no host planning or pointer copies are needed.
        del attn_inputs

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        del layer_idx
        assert kv_cache is not None
        assert triton is not None

        qkv_2d = qkv.reshape(qkv.shape[0], -1)
        if qkv_2d.stride(-1) != 1:
            qkv_2d = qkv_2d.contiguous()
        expected_rows = self.batch_size * self.query_width
        if qkv_2d.shape[0] != expected_rows:
            raise ValueError(
                f"FA4 short-graph expected {expected_rows} QKV rows, got {qkv_2d.shape[0]}"
            )

        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache,
                self.kv_head_num,
                self.page_size,
                self.head_dim,
            )

        prefix_lengths = self.attn_inputs.prefix_lengths_device
        if prefix_lengths is None or prefix_lengths.numel() == 0:
            prefix_lengths = self.attn_inputs.prefix_lengths
        prefix_lengths = prefix_lengths[: self.batch_size]

        input_lengths = self.attn_inputs.input_lengths_device
        if input_lengths is None or input_lengths.numel() == 0:
            input_lengths = self.attn_inputs.input_lengths
        input_lengths = input_lengths[: self.batch_size]

        block_table = self.attn_inputs.kv_cache_kernel_block_id_device[
            : self.batch_size
        ]

        grid = (expected_rows, self.head_num + self.kv_head_num)
        _fused_short_graph_rope_kv_write_kernel[grid](
            qkv_2d,
            self._q_out,
            paged_kv_cache,
            self._dummy_cos_sin,
            prefix_lengths,
            input_lengths,
            block_table,
            self._cache_seqlens,
            qkv_2d.stride(0),
            self._q_out.stride(0),
            self._q_out.stride(1),
            self._q_out.stride(2),
            self._dummy_cos_sin.stride(0),
            block_table.stride(0),
            block_table.stride(1),
            paged_kv_cache.stride(0),
            paged_kv_cache.stride(1),
            paged_kv_cache.stride(2),
            paged_kv_cache.stride(3),
            int(self._dummy_cos_sin.shape[0]),
            int(block_table.shape[1]),
            int(paged_kv_cache.shape[0]),
            Q_WIDTH=self.query_width,
            Q_HEADS=self.head_num,
            KV_HEADS=self.kv_head_num,
            HEAD_DIM=self.head_dim,
            ROPE_HALF=self._rope_half,
            PAGE_SIZE=self.page_size,
            IS_FP8=self.is_fp8,
            FP8_MAX=_FP8_E4M3_MAX,
            num_warps=4,
        )

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Zero-copy HND -> NHD view: [num_pages, page_size, kv_head_num, head_dim].
        k_cache = paged_kv_cache[:, 0].transpose(1, 2)
        v_cache = paged_kv_cache[:, 1].transpose(1, 2)

        out = self._fa4_fwd(
            self._q_out,
            k_cache,
            v_cache,
            seqused_k=self._cache_seqlens,
            page_table=block_table,
            softmax_scale=self.softmax_scale,
            causal=self.attn_configs.is_causal,
            num_splits=self.num_splits,
            pack_gqa=True,
            out=self._out,
        )[0]
        return out.view(expected_rows, self.head_num * self.head_dim)
