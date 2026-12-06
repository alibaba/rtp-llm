"""Sparse attention provider selection and SM120 attention/projection adapters."""

from __future__ import annotations

import logging
import sys
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache, partial
from importlib import import_module
from typing import Any, Callable, Optional

import torch

from rtp_llm.device.device_type import is_cuda
from rtp_llm.models_py.utils.arch import is_sm90, is_sm120

_FP8_KV_ENTRY_BYTES = 584
_WARNED_EINSUM_FALLBACK = False


@cache
def _is_cuda_runtime() -> bool:
    return is_cuda()


def cuda_device_index(device: torch.device) -> Optional[int]:
    if device.type != "cuda" or not _is_cuda_runtime():
        return None
    # Never cache the alias: current_device can change between model warmups.
    return device.index if device.index is not None else torch.cuda.current_device()


@dataclass
class SparsePrefillRun:
    forward: Callable[[int, int], torch.Tensor]
    request_aligned: bool = False


@dataclass(frozen=True)
class SparsePrefillInputs:
    """Optional packed pools and split index tables for sparse prefill."""

    swa_kv: Optional[torch.Tensor] = None
    extra_kv: Optional[torch.Tensor] = None
    swa_cache: Optional[torch.Tensor] = None
    extra_cache: Optional[torch.Tensor] = None
    prefix_cache: Optional[torch.Tensor] = None
    prefix_slots: Optional[torch.Tensor] = None
    prefix_lens: Optional[torch.Tensor] = None
    swa_indices: Optional[torch.Tensor] = None
    swa_lens: Optional[torch.Tensor] = None
    extra_indices: Optional[torch.Tensor] = None
    extra_lens: Optional[torch.Tensor] = None
    extra_page_size: Optional[int] = None


def _deep_gemm_layout_module():
    layout_mod = (
        sys.modules["deep_gemm.utils.layout"]
        if "deep_gemm.utils.layout" in sys.modules
        else None
    )
    if layout_mod is not None:
        return layout_mod
    try:
        return import_module("deep_gemm.utils.layout")
    except ImportError:
        return None


@cache
def _get_fp8_einsum():
    try:
        deep_gemm_mod = import_module("deep_gemm")
    except ImportError:
        return None
    try:
        return deep_gemm_mod.fp8_einsum
    except (ImportError, AttributeError):
        return None


def _should_use_deepgemm_einsum(device: torch.device, fp8_einsum: Any) -> bool:
    return (
        device.type == "cuda"
        and callable(fp8_einsum)
        and _is_cuda_runtime()
        and torch.cuda.get_device_capability(device)[0] in (9, 10, 12)
    )


def _tma_aligned_size(n: int, elem_size: int) -> int:
    layout_mod = _deep_gemm_layout_module()
    try:
        get_tma = layout_mod.get_tma_aligned_size if layout_mod is not None else None
    except AttributeError:
        get_tma = None
    if callable(get_tma):
        return int(get_tma(n, elem_size))
    align = max(16 // max(elem_size, 1), 1)
    return ((n + align - 1) // align) * align


def _unpack_packed_ue8m0_scales(
    sf_packed: torch.Tensor, num_k_groups: int
) -> torch.Tensor:
    shifts = torch.arange(4, device=sf_packed.device, dtype=torch.int32) * 8
    exps = ((sf_packed.unsqueeze(-1) >> shifts) & 0xFF).to(torch.int32)
    return (exps << 23).view(torch.float32).flatten(-2)[..., :num_k_groups]


def _validate_wo_a_weight_scales(
    weight_scales: torch.Tensor,
    groups: int,
    rank: int,
    width: int,
    *,
    require_packed_int32: bool = False,
) -> None:
    if weight_scales.dtype == torch.int32:
        packed_k = (width + 511) // 512
        ws_strides = weight_scales.stride()
        if (
            tuple(weight_scales.shape) != (groups, rank, packed_k)
            or ws_strides[1] != 1
            or ws_strides[2] < rank
            or ws_strides[0] != packed_k * ws_strides[2]
            or (ws_strides[2] * 4) % 16 != 0
            or (ws_strides[0] * 4) % 16 != 0
        ):
            raise ValueError(
                f"grouped_output expects MN-major 16-byte TMA-aligned int32 weight_scales "
                f"{(groups, rank, packed_k)}, got shape={tuple(weight_scales.shape)}, strides={ws_strides}"
            )
    elif weight_scales.dtype == torch.float32 and not require_packed_int32:
        expected = (groups, rank, width // 128)
        if tuple(weight_scales.shape) != expected:
            raise ValueError(
                f"grouped_output float32 weight_scales shape mismatch: expected {expected}, got {tuple(weight_scales.shape)}"
            )
    else:
        raise ValueError(
            f"grouped_output expects int32 or float32 weight_scales, got {weight_scales.dtype}"
        )


def _prepare_wo_a_stacked(
    weight_fp8: torch.Tensor,
    scale_raw: torch.Tensor,
    G: int,
    R: int,
    K: int,
    *,
    require_packed_int32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack V4 wo_a (``[G*R, K]`` fp8 + compact or prepacked ``int32`` scale)
    into the ``fp8_einsum``-expected layout (or SM90/portable FP32 fallback).
    """
    if R % 128 != 0 or K % 128 != 0:
        raise ValueError(
            f"_prepare_wo_a_stacked requires R % 128 == 0 and K % 128 == 0, "
            f"got R={R}, K={K}"
        )
    if weight_fp8.device != scale_raw.device:
        raise ValueError(
            f"_prepare_wo_a_stacked weight device {weight_fp8.device} != "
            f"scale device {scale_raw.device}"
        )
    layout_mod = _deep_gemm_layout_module()
    w_stk = weight_fp8.view(G, R, K).contiguous()
    sm90 = weight_fp8.is_cuda and is_sm90(weight_fp8.device)

    if scale_raw.dtype == torch.int32:
        packed_k = (K + 511) // 512
        expected_shape = (G * R, packed_k)
        if scale_raw.dim() != 2 or tuple(scale_raw.shape) != expected_shape:
            raise ValueError(
                f"packed wo_a scale shape mismatch: expected {expected_shape}, "
                f"got {tuple(scale_raw.shape)}"
            )
        src = scale_raw.contiguous().view(G, R, packed_k)
        if sm90:
            s_stk = _unpack_packed_ue8m0_scales(src, K // 128).contiguous()
            return w_stk, s_stk
        tma_r = _tma_aligned_size(R, scale_raw.element_size())
        buf = torch.zeros(
            (G, packed_k, tma_r), dtype=torch.int32, device=scale_raw.device
        )
        s_stk = buf.permute(0, 2, 1)[:, :R, :]
        s_stk.copy_(src)
        _validate_wo_a_weight_scales(
            s_stk, G, R, K, require_packed_int32=require_packed_int32
        )
        return w_stk, s_stk

    scale_fp32 = scale_raw.float().view(G, R // 128, K // 128)
    idx = torch.arange(R, device=scale_raw.device) // 128
    scale_rep = scale_fp32.index_select(-2, idx).contiguous()  # [G, R, K/128]
    if sm90:
        return w_stk, scale_rep
    if layout_mod is None:
        # Environments without deep_gemm.utils.layout keep expanded FP32 scales
        # so grouped_output can use its portable fallback path.
        return w_stk, scale_rep
    try:
        pack_fn = layout_mod.get_mn_major_tma_aligned_packed_ue8m0_tensor
    except AttributeError:
        # Environments without deep_gemm.utils.layout keep expanded FP32 scales
        # so grouped_output can use its portable fallback path.
        return w_stk, scale_rep
    dev_ctx = (
        torch.cuda.device(scale_raw.device) if scale_raw.is_cuda else nullcontext()
    )
    with dev_ctx:
        s_stk = pack_fn(scale_rep)
    _validate_wo_a_weight_scales(
        s_stk, G, R, K, require_packed_int32=require_packed_int32
    )
    return w_stk, s_stk


def grouped_output(
    activation: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    rank: int,
) -> torch.Tensor:
    rows, groups, width = activation.shape
    k_groups = width // 128
    if (
        activation.is_cuda
        and is_sm90(activation.device)
        and scales.dtype == torch.int32
    ):
        scales = _unpack_packed_ue8m0_scales(scales, k_groups).contiguous()

    fp8_einsum = _get_fp8_einsum()
    if _should_use_deepgemm_einsum(activation.device, fp8_einsum) and (
        is_sm90(activation.device) or weight_scales.dtype == torch.int32
    ):
        dev_ctx = (
            torch.cuda.device(activation.device)
            if activation.is_cuda
            else nullcontext()
        )
        with dev_ctx:
            out = torch.empty(
                rows, groups, rank, dtype=torch.bfloat16, device=activation.device
            )
            fp8_einsum(
                "bhr,hdr->bhd",
                (activation, scales),
                (weight, weight_scales),
                out,
                recipe=(1, 1, 128),
            )
            return out

    # Portable fallback when deep_gemm.fp8_einsum is absent (e.g. CUDA 12.9).
    global _WARNED_EINSUM_FALLBACK
    if activation.is_cuda and not _WARNED_EINSUM_FALLBACK:
        _WARNED_EINSUM_FALLBACK = True
        logging.warning(
            "deep_gemm.fp8_einsum is unavailable; falling back to FP32 "
            "dequantized torch.einsum in grouped_output (slow path)"
        )
    act_f = activation.float().reshape(rows, groups, k_groups, 128)
    act_s = (
        _unpack_packed_ue8m0_scales(scales, k_groups)
        if scales.dtype == torch.int32
        else scales.float()
    ).reshape(rows, groups, k_groups, 1)
    act_deq = (act_f * act_s).reshape(rows, groups, width)

    w_f = weight.float().reshape(groups, rank, k_groups, 128)
    w_s = (
        _unpack_packed_ue8m0_scales(weight_scales, k_groups)
        if weight_scales.dtype == torch.int32
        else weight_scales.float()
    ).reshape(groups, rank, k_groups, 1)
    w_deq = (w_f * w_s).reshape(groups, rank, width)
    return torch.einsum("bhr,hdr->bhd", act_deq, w_deq).to(torch.bfloat16)


def _prepare_sm120_prefill(
    *,
    q,
    kv,
    indices,
    topk_length,
    head_dim,
    softmax_scale,
    attn_sink,
    prefill_workspace,
    backend_inputs: Optional[SparsePrefillInputs] = None,
    attn_workspace: Any = None,
) -> SparsePrefillRun:
    from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
        _DUAL_PREFILL_SWA_TOPK_WIDTH,
        SM120_PREFILL_EXTRA_TOPK_WIDTHS,
        SM120_SWA_TOPK_WIDTHS,
        FlashInferSparseMlaWorkspace,
        canonical_topk,
    )
    from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
        run as run_sparse_mla,
    )

    inputs = backend_inputs if backend_inputs is not None else SparsePrefillInputs()
    # Capture pool provenance before any packed cache allocation replaces it:
    # caller-owned paged pools may have uninitialized slot 0, so canonical -1
    # tails remap to col 0; in-method packed temporary caches are contiguous
    # and simply clamp -1 to 0.
    paged_swa_pool = inputs.swa_cache is not None
    paged_extra_pool = inputs.extra_cache is not None
    sm120_cache = inputs.swa_cache
    sm120_extra_cache = inputs.extra_cache
    prefill_owner = (
        attn_workspace if attn_workspace is not None else FlashInferSparseMlaWorkspace()
    )

    if sm120_cache is None:
        from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
            quantize_and_insert_k_cache,
        )

        logical_kv = (
            (inputs.swa_kv if inputs.swa_kv is not None else kv.reshape(-1, head_dim))
            .to(torch.bfloat16)
            .contiguous()
        )
        token_count = int(logical_kv.shape[0])
        sm120_cache = prefill_workspace.packed_kv_cache(
            "swa",
            num_tokens=token_count,
            page_size=64,
            entry_bytes=_FP8_KV_ENTRY_BYTES,
        )
        quantize_and_insert_k_cache(
            logical_kv,
            sm120_cache,
            prefill_workspace.linear_slot_mapping("swa", token_count),
            prefix_cache=inputs.prefix_cache,
            prefix_slot_mapping=inputs.prefix_slots,
            prefix_gather_lens=inputs.prefix_lens,
        )
    if (
        sm120_extra_cache is None
        and inputs.extra_kv is not None
        and inputs.extra_kv.shape[0] > 0
    ):
        from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
            quantize_and_insert_k_cache,
        )

        assert inputs.extra_page_size in (2, 64)
        extra_page_size = int(inputs.extra_page_size)
        extra_kv = inputs.extra_kv.to(torch.bfloat16).contiguous()
        extra_tokens = int(extra_kv.shape[0])
        extra_role = f"extra_{extra_page_size}"
        sm120_extra_cache = prefill_workspace.packed_kv_cache(
            extra_role,
            num_tokens=extra_tokens,
            page_size=extra_page_size,
            entry_bytes=_FP8_KV_ENTRY_BYTES,
        )
        quantize_and_insert_k_cache(
            extra_kv,
            sm120_extra_cache,
            prefill_workspace.linear_slot_mapping(extra_role, extra_tokens),
        )

    swa_indices = inputs.swa_indices
    swa_lens = inputs.swa_lens
    extra_indices = inputs.extra_indices
    extra_lens = inputs.extra_lens

    def forward(start: int, end: int) -> torch.Tensor:
        assert sm120_cache is not None
        dual_cache = sm120_extra_cache is not None
        chunk_indices = (
            swa_indices[start:end] if swa_indices is not None else indices[start:end]
        )
        if chunk_indices.dim() == 3:
            chunk_indices = chunk_indices.squeeze(1)
        supported = (
            (_DUAL_PREFILL_SWA_TOPK_WIDTH,) if dual_cache else SM120_SWA_TOPK_WIDTHS
        )
        chunk_lens = (
            swa_lens[start:end] if swa_lens is not None else topk_length[start:end]
        )
        chunk_indices, chunk_lens = canonical_topk(
            chunk_indices,
            chunk_lens,
            supported,
            remap_padding=paged_swa_pool,
        )
        if not paged_swa_pool:
            chunk_indices.clamp_min_(0)

        chunk_extra_indices = chunk_extra_lens = None
        if dual_cache:
            assert extra_indices is not None
            assert extra_lens is not None
            chunk_extra_indices = extra_indices[start:end]
            if chunk_extra_indices.dim() == 3:
                chunk_extra_indices = chunk_extra_indices.squeeze(1)
            chunk_extra_indices, chunk_extra_lens = canonical_topk(
                chunk_extra_indices,
                extra_lens[start:end],
                SM120_PREFILL_EXTRA_TOPK_WIDTHS,
                remap_padding=paged_extra_pool,
            )
            if not paged_extra_pool:
                chunk_extra_indices.clamp_min_(0)

        o_part = torch.empty_like(q[start:end])
        run_sparse_mla(
            query=q[start:end].contiguous(),
            swa_cache=sm120_cache,
            swa_indices=chunk_indices,
            out=o_part,
            scale=softmax_scale,
            sinks=attn_sink.float(),
            swa_lens=chunk_lens,
            extra_cache=sm120_extra_cache if dual_cache else None,
            extra_indices=chunk_extra_indices,
            extra_lens=chunk_extra_lens,
            is_prefill=True,
            workspace_owner=prefill_owner,
        )
        return o_part

    return SparsePrefillRun(forward, request_aligned=True)


class SparseAttentionBackend(ABC):
    """Per-architecture sparse attention and grouped ``wo_a`` backend."""

    is_sm120: bool = False
    uses_tilelang_sparse: bool = True
    supports_cp_raw_q_merge: bool = True
    requires_packed_int32_scales: bool = False

    def validate_heads(self, n_heads: int) -> None:
        del n_heads

    def validate_sparse_envelope(
        self,
        *,
        window_size: int,
        max_seq_len: int,
        compress_ratios,
        index_topk: int = 0,
        dspark_gamma: int = 0,
    ) -> None:
        del window_size, max_seq_len, compress_ratios, index_topk, dspark_gamma

    def uses_packed_fp8_prefill_kv(self, n_heads: int) -> bool:
        del n_heads
        return False

    def uses_flash_mla_prefill(self, n_heads: int) -> bool:
        del n_heads
        return True

    @abstractmethod
    def prepare_decode(
        self,
        device: torch.device,
        n_heads: int,
        softmax_scale: float,
        *,
        attn_workspace: Any = None,
        workspace_factory: Optional[Callable[[], Any]] = None,
        flash_mla_loader: Optional[Callable[[], bool]] = None,
        flash_mla_forward: Optional[Callable[..., torch.Tensor]] = None,
    ) -> tuple[Callable[..., torch.Tensor], bool]:
        raise NotImplementedError

    def initialize_workspace(
        self, workspace: torch.Tensor, compressed_width: int
    ) -> None:
        del workspace, compressed_width

    def workspace_inputs(self, **kwargs: Any) -> SparsePrefillInputs:
        del kwargs
        return SparsePrefillInputs()

    @abstractmethod
    def prepare_prefill(
        self,
        *,
        q,
        kv,
        indices,
        topk_length,
        attn_sink,
        softmax_scale,
        n_heads=None,
        head_dim=None,
        prefill_workspace=None,
        backend_inputs: Optional[SparsePrefillInputs] = None,
        attn_workspace: Any = None,
    ) -> SparsePrefillRun:
        raise NotImplementedError

    def prepare_grouped_output(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        groups: int,
        rank: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare immutable per-layer weight buffers for the selected kernel."""
        return _prepare_wo_a_stacked(
            weight,
            scales,
            groups,
            rank,
            width,
            require_packed_int32=self.requires_packed_int32_scales,
        )

    def grouped_output(self, activation, scales, weight, weight_scales, rank):
        return grouped_output(activation, scales, weight, weight_scales, rank)


class FlashMlaSparseAttentionBackend(SparseAttentionBackend):
    """Default SM90/SM100 sparse attention backend via FlashMLA."""

    def prepare_decode(
        self,
        device: torch.device,
        n_heads: int,
        softmax_scale: float,
        *,
        attn_workspace: Any = None,
        workspace_factory: Optional[Callable[[], Any]] = None,
        flash_mla_loader: Optional[Callable[[], bool]] = None,
        flash_mla_forward: Optional[Callable[..., torch.Tensor]] = None,
    ) -> tuple[Callable[..., torch.Tensor], bool]:
        del device, n_heads, softmax_scale, attn_workspace, workspace_factory
        if flash_mla_loader is not None and not flash_mla_loader():
            raise RuntimeError(
                "FlashMLA is required for non-SM120 FP8 sparse decode; "
                "install the cuda12_9/cuda13 RTP-LLM dependency set"
            )
        if flash_mla_forward is None:
            raise ValueError("flash_mla_forward is required for default decode backend")
        return flash_mla_forward, True

    def prepare_prefill(
        self,
        *,
        q,
        kv,
        indices,
        topk_length,
        attn_sink,
        softmax_scale,
        n_heads=None,
        head_dim=None,
        prefill_workspace=None,
        backend_inputs: Optional[SparsePrefillInputs] = None,
        attn_workspace: Any = None,
    ) -> SparsePrefillRun:
        del n_heads, head_dim, prefill_workspace, backend_inputs, attn_workspace
        from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd

        def forward(start: int, end: int) -> torch.Tensor:
            out, _, _ = flash_mla_sparse_fwd(
                q=q[start:end],
                kv=kv,
                indices=indices[start:end],
                sm_scale=softmax_scale,
                attn_sink=attn_sink,
                topk_length=topk_length[start:end],
            )
            return out

        return SparsePrefillRun(forward)


class Sm120FlashInferSparseAttentionBackend(SparseAttentionBackend):
    """SM120 sparse attention backend via FlashInfer and dual packed pools."""

    is_sm120 = True
    uses_tilelang_sparse = False
    supports_cp_raw_q_merge = False
    requires_packed_int32_scales = True

    def validate_heads(self, n_heads: int) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
            validate_sm120_head_count,
        )

        validate_sm120_head_count(n_heads)

    def validate_sparse_envelope(
        self,
        *,
        window_size: int,
        max_seq_len: int,
        compress_ratios,
        index_topk: int = 0,
        dspark_gamma: int = 0,
    ) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
            validate_sm120_sparse_envelope,
        )

        validate_sm120_sparse_envelope(
            window_size=window_size,
            max_seq_len=max_seq_len,
            compress_ratios=compress_ratios,
            index_topk=index_topk,
            dspark_gamma=dspark_gamma,
        )

    def uses_packed_fp8_prefill_kv(self, n_heads: int) -> bool:
        from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
            SM120_HEAD_COUNTS,
        )

        return n_heads in SM120_HEAD_COUNTS

    def uses_flash_mla_prefill(self, n_heads: int) -> bool:
        del n_heads
        return False

    def prepare_decode(
        self,
        device: torch.device,
        n_heads: int,
        softmax_scale: float,
        *,
        attn_workspace: Any = None,
        workspace_factory: Optional[Callable[[], Any]] = None,
        flash_mla_loader: Optional[Callable[[], bool]] = None,
        flash_mla_forward: Optional[Callable[..., torch.Tensor]] = None,
    ) -> tuple[Callable[..., torch.Tensor], bool]:
        del flash_mla_loader, flash_mla_forward
        from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
            FlashInferSparseMlaWorkspace,
            forward_decode,
            prepare_decode,
        )

        owner = (
            attn_workspace
            if attn_workspace is not None
            else (
                workspace_factory()
                if workspace_factory is not None
                else FlashInferSparseMlaWorkspace()
            )
        )
        prepare_decode(device, n_heads, owner=owner)
        return (
            partial(forward_decode, softmax_scale=softmax_scale, workspace_owner=owner),
            False,
        )

    def initialize_workspace(
        self, workspace: torch.Tensor, compressed_width: int
    ) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8._packed_prefill_indices import (
            zero_extra_sentinel_row,
        )

        zero_extra_sentinel_row(workspace, compressed_width)

    def workspace_inputs(
        self,
        *,
        workspace,
        indices,
        lengths,
        M,
        N,
        window_size,
        extra_width,
        ratio,
        device,
        prefix_cache,
        prefix_slots,
        prefix_lens,
    ) -> SparsePrefillInputs:
        from rtp_llm.models_py.modules.dsv4.fp8._packed_prefill_indices import (
            split_swa_extra_indices,
        )

        dim = workspace.shape[-1]
        extra_kv = workspace[:, :N, :].contiguous().view(-1, dim)
        swa_kv = workspace[:, N:, :].contiguous().view(-1, dim)
        swa_indices, swa_lens, extra_indices, extra_lens, extra_page_size = (
            split_swa_extra_indices(
                indices,
                lengths,
                M=M,
                N=N,
                window_size=window_size,
                extra_width=extra_width,
                ratio=ratio,
                device=device,
            )
        )
        return SparsePrefillInputs(
            prefix_cache=prefix_cache,
            prefix_slots=prefix_slots,
            prefix_lens=prefix_lens,
            swa_kv=swa_kv,
            extra_kv=extra_kv,
            swa_indices=swa_indices,
            swa_lens=swa_lens,
            extra_indices=extra_indices,
            extra_lens=extra_lens,
            extra_page_size=extra_page_size,
        )

    def prepare_prefill(
        self,
        *,
        q,
        kv,
        indices,
        topk_length,
        attn_sink,
        softmax_scale,
        n_heads=None,
        head_dim=None,
        prefill_workspace=None,
        backend_inputs: Optional[SparsePrefillInputs] = None,
        attn_workspace: Any = None,
    ) -> SparsePrefillRun:
        self.validate_heads(n_heads)
        return _prepare_sm120_prefill(
            q=q,
            kv=kv,
            indices=indices,
            topk_length=topk_length,
            head_dim=head_dim,
            softmax_scale=softmax_scale,
            attn_sink=attn_sink,
            prefill_workspace=prefill_workspace,
            backend_inputs=backend_inputs,
            attn_workspace=attn_workspace,
        )


_DEFAULT = FlashMlaSparseAttentionBackend()
_SM120 = Sm120FlashInferSparseAttentionBackend()


def get_sparse_attention_backend(device: torch.device) -> SparseAttentionBackend:
    """Choose a stateless provider using the resolved execution-device index."""
    index = cuda_device_index(device)
    return _DEFAULT if index is None else _backend_for_cuda(index)


@cache
def _backend_for_cuda(index: int) -> SparseAttentionBackend:
    if is_sm120(torch.device("cuda", index)):
        return _SM120
    return _DEFAULT
