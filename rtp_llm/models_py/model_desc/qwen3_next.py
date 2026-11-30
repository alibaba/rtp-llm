import logging
import weakref
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    all_reduce,
    all_reduce_residual_rmsnorm,
    can_all_reduce_residual_rmsnorm,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    get_group_tags_for_layers,
    get_primary_attention_inputs,
    select_attention_inputs_for_layer,
    select_fmha_impl_for_layer,
)
from rtp_llm.models_py.model_desc.cp_mtp_hidden_handoff import CpMtpHiddenHandoff
from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    FMHAImplBase,
    FusedQKRMSNorm,
    LinearFactory,
    MultimodalEmbeddingInjector,
    RMSResNorm,
)
from rtp_llm.models_py.triton_kernels.causal_conv1d import (
    CausalConv1dMetadata,
    causal_conv1d_fn,
    causal_conv1d_update,
    prepare_causal_conv1d_metadata,
)
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    RmsNormGated,
    fused_gate_ue8m0_quant_project,
    fused_sigmoid_mul,
)
from rtp_llm.models_py.triton_kernels.common.scatter_qkv import scatter_qkv
from rtp_llm.models_py.triton_kernels.fla.aiter_flydsl_gdn_decode import (
    AiterFlydslGdnDecodeStateMetadata,
    _is_aiter_flydsl_gdn_decode_disabled,
    aiter_flydsl_gdn_decode,
    is_aiter_flydsl_gdn_decode_supported,
    prepare_aiter_flydsl_gdn_decode_state_indices,
    validate_aiter_flydsl_gdn_decode_real_state_indices,
)
from rtp_llm.models_py.triton_kernels.fla.aiter_flydsl_gdn_prefill import (
    build_aiter_flydsl_gdn_prefill_metadata,
    chunk_gated_delta_rule_aiter_flydsl_with_intermediate_states,
    is_aiter_flydsl_gdn_prefill_available,
    is_aiter_flydsl_gdn_prefill_supported,
)
from rtp_llm.models_py.triton_kernels.fla.block import (
    load_initial_state_from_block_map,
    load_initial_state_from_block_map_kernel,
    store_ssm_state_to_block_map,
)
from rtp_llm.models_py.triton_kernels.fla.chunk import (
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_cuda_with_cache_store,
    chunk_gated_delta_rule_flydsl_with_cache_store,
    is_flydsl_chunk_gdn_enabled,
    is_flydsl_chunk_gdn_shape_supported,
)
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import (
    fused_gdn_gating,
    fused_gdn_gating_chunk_cumsum,
)
from rtp_llm.models_py.triton_kernels.fla.index import (
    fast_launch_triton_kernel,
    prepare_chunk_indices,
    prepare_chunk_indices_from_host,
)
from rtp_llm.models_py.triton_kernels.fla.l2norm import fused_scatter_qkv_l2norm
from rtp_llm.models_py.triton_kernels.linear_replay import LinearReplay
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.models_py.utils.typed_storage_view import LinearCacheConverter
from rtp_llm.ops import (
    AttentionConfigs,
    HWKernelConfig,
    HybridAttentionType,
    LinearAttentionConfig,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.model_weight import W
from rtp_llm.utils.swizzle_utils import (
    can_fuse_swizzled_kn,
    should_swizzle_linear_attn_ba,
)
from rtp_llm.utils.util import to_torch_dtype

logger = logging.getLogger(__name__)
_GDN_VERIFY_MIN_HEADS = 8


@lru_cache(maxsize=None)
def _warn_qkvz_ba_swizzle_fallback(
    qkvz_shape: tuple[int, ...], ba_shape: tuple[int, ...]
) -> None:
    logger.warning(
        "Disabling Qwen3Next qkvz+ba fusion because ROCm swizzle cannot safely "
        "combine qkvz shape %s with ba shape %s; using separate swizzled qkvz "
        "and unswizzled ba GEMMs",
        qkvz_shape,
        ba_shape,
    )


@lru_cache(maxsize=1)
def _get_trtllm_fused_qk_rope_helpers():
    if torch.version.hip is not None:
        return None
    from rtp_llm.models_py.modules.factory.attention import common as _attn_common
    from rtp_llm.models_py.modules.factory.attention.cuda_impl.trtllm_gen import (
        FlashInferTRTLLMDecodeImpl,
        FlashInferTRTLLMPrefillImpl,
        FlashInferTRTLLMSpecDecodeImpl,
        _can_run_fused_rope_fp8_runtime,
        _resolve_fused_rope_cache,
        select_prefill_position_ids,
    )

    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops
    except ImportError:
        return None
    if not hasattr(_rtp_llm_ops, "fused_rope_qk_rmsnorm_fp8_kvcache"):
        return None
    return (
        _rtp_llm_ops.fused_rope_qk_rmsnorm_fp8_kvcache,
        _attn_common.apply_write_cache_store,
        FlashInferTRTLLMPrefillImpl,
        FlashInferTRTLLMSpecDecodeImpl,
        FlashInferTRTLLMDecodeImpl,
        _can_run_fused_rope_fp8_runtime,
        _resolve_fused_rope_cache,
        select_prefill_position_ids,
    )


@lru_cache(maxsize=1)
def _get_fused_conv1d_scatter_l2norm_op():
    if torch.version.hip is not None:
        return None
    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops
    except Exception:
        return None
    return getattr(_rtp_llm_ops, "causal_conv1d_silu_scatter_l2norm", None)


_ORIG_RMS_NORM_GATED_FORWARD = RmsNormGated.forward
_ORIG_RMS_NORM_GATED_FORWARD_PROJECT = RmsNormGated.forward_project


@lru_cache(maxsize=1)
def _get_gdn_fused_recurrent_norm_quant_op():
    if torch.version.hip is not None:
        return None
    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops
    except Exception:
        return None
    return getattr(_rtp_llm_ops, "gdn_fused_recurrent_norm_quant", None)


@lru_cache(maxsize=1)
def _has_sm90_cuda_resnorm_fp32_quant() -> bool:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    try:
        if not is_sm90():
            return False
        from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops
    except Exception:
        return False
    return hasattr(_rtp_llm_ops, "rms_res_norm_fp8_quant")


@lru_cache(maxsize=1)
def _get_ue8m0_linear_classes():
    try:
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
            CudaFp8DeepGEMMLinear,
        )
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
            CudaFp8GEMMLinear,
        )
    except Exception:
        return (None, None, None)
    try:
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import (
            CudaW4A8Fp4DeepGEMMLinear,
        )
    except Exception:
        CudaW4A8Fp4DeepGEMMLinear = None
    return (CudaFp8DeepGEMMLinear, CudaFp8GEMMLinear, CudaW4A8Fp4DeepGEMMLinear)


@lru_cache(maxsize=1)
def _get_qwen4_prefill_gated_norm_cls():
    try:
        from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_norm import (
            Qwen4PrefillGatedNorm,
        )

        return Qwen4PrefillGatedNorm
    except Exception:
        return None


def _module_has_no_hooks_or_overrides(
    module: object, methods: tuple[str, ...]
) -> bool:
    if isinstance(module, nn.Module):
        if module._forward_hooks or module._forward_pre_hooks:
            return False
    mod_dict = getattr(module, "__dict__", None)
    if mod_dict is None:
        return False
    return all(name not in mod_dict for name in methods)


def _resolve_gdn_fused_norm_and_consumer(
    norm: object,
    out_proj: object,
    m: int,
    k: int,
    val_dtype: torch.dtype,
    device: torch.device,
) -> Optional[tuple[torch.Tensor, float, bool, Optional[object]]]:
    if (
        torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
    ):
        return None
    if (
        RmsNormGated.forward is not _ORIG_RMS_NORM_GATED_FORWARD
        or RmsNormGated.forward_project is not _ORIG_RMS_NORM_GATED_FORWARD_PROJECT
    ):
        return None

    can_quant_project = True
    if type(norm) is RmsNormGated:
        if not _module_has_no_hooks_or_overrides(norm, ("forward", "forward_project")):
            return None
        native_norm = norm
    else:
        q4_cls = _get_qwen4_prefill_gated_norm_cls()
        if q4_cls is None or type(norm) is not q4_cls:
            return None
        if not _module_has_no_hooks_or_overrides(
            norm, ("forward", "forward_project", "_supports_prefill")
        ):
            return None
        native_norm = norm.native
        if type(native_norm) is not RmsNormGated or not _module_has_no_hooks_or_overrides(
            native_norm, ("forward", "forward_project")
        ):
            return None
        # Preserve Qwen4PrefillGatedNorm.forward_project BF16->out_proj boundary on decode.
        can_quant_project = False

    if (
        native_norm.bias is not None
        or native_norm.activation not in ("silu", "sigmoid")
        or native_norm.group_size != 128
    ):
        return None

    norm_w = native_norm.weight
    if (
        not norm_w.is_cuda
        or norm_w.device != device
        or norm_w.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or norm_w.ndim != 1
        or norm_w.stride(0) != 1
        or norm_w.shape[0] not in (128, k)
        or norm_w.requires_grad
    ):
        return None

    fp8_consumer: Optional[object] = None
    if can_quant_project and val_dtype == torch.bfloat16:
        fp8_dg_cls, fp8_gemm_cls, w4a8_cls = _get_ue8m0_linear_classes()
        if fp8_gemm_cls is not None and type(out_proj) is fp8_gemm_cls:
            if not _module_has_no_hooks_or_overrides(
                out_proj,
                (
                    "forward",
                    "quantize_input",
                    "forward_quantized",
                    "supports_forward_quantized_ue8m0",
                    "supports_forward_quantized_fp32",
                    "_can_use_flashinfer_quantized",
                    "_should_use_flashinfer",
                ),
            ):
                return None
            if out_proj.supports_forward_quantized_ue8m0(m, k):
                consumer = out_proj._deepgemm_linear
                if (
                    fp8_dg_cls is None
                    or type(consumer) is not fp8_dg_cls
                    or not _module_has_no_hooks_or_overrides(
                        consumer,
                        (
                            "forward",
                            "quantize_input",
                            "forward_quantized",
                            "supports_forward_quantized_ue8m0",
                        ),
                    )
                    or not consumer.supports_forward_quantized_ue8m0(m, k)
                    or consumer.weight.device != device
                ):
                    return None
                fp8_consumer = consumer
            elif (
                callable(getattr(out_proj, "supports_forward_quantized_fp32", None))
                and out_proj.supports_forward_quantized_fp32(m, k)
            ):
                consumer = out_proj._deepgemm_linear
                if (
                    fp8_dg_cls is None
                    or type(consumer) is not fp8_dg_cls
                    or not _module_has_no_hooks_or_overrides(
                        consumer,
                        (
                            "forward",
                            "forward_quantized",
                            "supports_forward_quantized_fp32",
                        ),
                    )
                    or not consumer.supports_forward_quantized_fp32(m, k)
                    or consumer.weight.device != device
                ):
                    return None
                fi_lin = getattr(out_proj, "_flashinfer_linear", None)
                if fi_lin is not None and not _module_has_no_hooks_or_overrides(
                    fi_lin, ("forward", "forward_quantized")
                ):
                    return None
                fp8_consumer = out_proj
        elif fp8_dg_cls is not None and type(out_proj) is fp8_dg_cls:
            if not _module_has_no_hooks_or_overrides(
                out_proj,
                (
                    "forward",
                    "quantize_input",
                    "forward_quantized",
                    "supports_forward_quantized_ue8m0",
                    "supports_forward_quantized_fp32",
                ),
            ):
                return None
            if out_proj.weight.device == device and (
                out_proj.supports_forward_quantized_ue8m0(m, k)
                or (
                    callable(
                        getattr(out_proj, "supports_forward_quantized_fp32", None)
                    )
                    and out_proj.supports_forward_quantized_fp32(m, k)
                )
            ):
                fp8_consumer = out_proj
        elif w4a8_cls is not None and type(out_proj) is w4a8_cls:
            if not _module_has_no_hooks_or_overrides(
                out_proj,
                (
                    "forward",
                    "quantize_input",
                    "forward_quantized",
                    "supports_forward_quantized_ue8m0",
                ),
            ):
                return None
            if (
                out_proj.supports_forward_quantized_ue8m0(m, k)
                and out_proj.weight.device == device
            ):
                fp8_consumer = out_proj
        elif callable(getattr(out_proj, "supports_forward_quantized_ue8m0", None)) or (
            getattr(out_proj, "scale_ue8m0", False)
            and hasattr(out_proj, "forward_quantized")
        ):
            return None

    return (
        norm_w,
        float(native_norm.eps),
        native_norm.activation == "sigmoid",
        fp8_consumer,
    )


@dataclass(frozen=True)
class _AiterFlydslGdnDecodeCacheEntry:
    state_metadata: AiterFlydslGdnDecodeStateMetadata
    read_indices: torch.Tensor
    write_indices: torch.Tensor
    invalid_row_flags: torch.Tensor


class Qwen3NextMetadata(object):
    def __init__(
        self,
        prefill_conv1d_meta: Optional[CausalConv1dMetadata] = None,
        is_target_verify: bool = False,
        full_prefill_conv1d_meta: Optional[CausalConv1dMetadata] = None,
        full_prefill_cu_seqlens: Optional[torch.Tensor] = None,
        cp_restore_indices: Optional[torch.Tensor] = None,
        cp_local_extract_indices: Optional[torch.Tensor] = None,
        cp_local_valid_mask: Optional[torch.Tensor] = None,
        is_cuda_graph: bool = False,
        aiter_gdn_prefill_metadata: (
            dict[int, tuple[torch.Tensor, object]] | None
        ) = None,
    ):
        self.prefill_conv1d_meta = prefill_conv1d_meta
        self.is_target_verify = is_target_verify
        self.full_prefill_conv1d_meta = full_prefill_conv1d_meta
        self.full_prefill_cu_seqlens = full_prefill_cu_seqlens
        self.cp_restore_indices = cp_restore_indices
        self.cp_local_extract_indices = cp_local_extract_indices
        self.cp_local_valid_mask = cp_local_valid_mask
        self.is_cuda_graph = is_cuda_graph
        self.aiter_gdn_prefill_metadata = aiter_gdn_prefill_metadata or {}
        # One metadata instance is shared by all layers in a model forward.
        # Decode state indices are layer-independent, so cache them by the
        # backing block-table/length storage and reuse them across GDN layers.
        self.aiter_flydsl_gdn_decode_indices: dict[
            tuple[object, ...], _AiterFlydslGdnDecodeCacheEntry
        ] = {}
        self.aiter_flydsl_gdn_decode_unsupported: set[tuple[object, ...]] = set()

    def get_prefill_conv1d_meta(self) -> Optional[CausalConv1dMetadata]:
        return self.prefill_conv1d_meta

    def get_aiter_gdn_prefill_metadata(self, cu_seqlens: torch.Tensor) -> object | None:
        entry = self.aiter_gdn_prefill_metadata.get(id(cu_seqlens))
        if entry is None or entry[0] is not cu_seqlens:
            return None
        return entry[1]

    @property
    def is_cp_linear_attn(self) -> bool:
        return self.cp_restore_indices is not None


def _write_cp_cache_store(
    attention_inputs: PyAttentionInputs, kv_cache: LayerKVCache
) -> None:
    """Write a CP linear layer using that layer's tag-local cache metadata."""
    cache_store_inputs = attention_inputs.cache_store_inputs
    cache_store_writer = attention_inputs.cache_store_writer
    if cache_store_inputs is None or cache_store_writer is None:
        return
    cache_store_writer.write(cache_store_inputs, kv_cache)


def _maybe_write_cp_cache_store(
    attention_inputs: PyAttentionInputs,
    kv_cache: Optional[LayerKVCache],
    attn_meta: Qwen3NextMetadata,
) -> None:
    """Keep CacheStore writes on the CP linear-attention path only."""
    if kv_cache is None or not attn_meta.is_cp_linear_attn:
        return
    _write_cp_cache_store(attention_inputs, kv_cache)


def _is_aiter_flydsl_gdn_prefill_enabled() -> bool:
    """Automatically select the complete optional ROCm backend when present."""
    return is_aiter_flydsl_gdn_prefill_available()


def _select_chunk_state_dtype(
    query: torch.Tensor, ssm_states: Optional[torch.Tensor]
) -> Optional[torch.dtype]:
    """Use query dtype for per-chunk GDN buffer h in inference when safe."""
    if (
        not torch.is_grad_enabled()
        and query.dtype in (torch.bfloat16, torch.float16)
        and (ssm_states is None or ssm_states.dtype == query.dtype)
    ):
        return query.dtype
    return None


def _cpu_sequence_lengths(lengths: torch.Tensor) -> tuple[int, ...] | None:
    """Reuse host lengths without introducing a device synchronization."""
    if lengths.device.type != "cpu":
        return None
    return tuple(int(length) for length in lengths.tolist())


def _validate_aiter_flydsl_gdn_decode_eager_state(
    state_metadata: AiterFlydslGdnDecodeStateMetadata,
    *,
    is_cuda_graph: bool,
) -> None:
    """Validate live normal-forward state without touching graph capture data.

    A disabled graph and a graph miss both call ``prepare_fmha_impl(...,
    False)`` before normal forward, so ``is_cuda_graph`` is false in both eager
    cases. Captured inputs use synthetic zero block tables and are validated
    later by the model's replay hook after live host metadata has been copied.
    """
    if not is_cuda_graph:
        validate_aiter_flydsl_gdn_decode_real_state_indices(state_metadata)


class _QwenGraphAttentionImpls(dict):
    """Keep the existing FMHA callback set and carry graph identity."""

    def __init__(self, impls, replay=None):
        super().__init__(impls)
        self.replay = replay

    def bind_graph_inputs(self, inputs):
        if self.replay is not None:
            self.replay.bind_graph_inputs(inputs)


@dataclass(frozen=True)
class _GdnReplayBuffers:
    sequence_lengths: torch.Tensor
    kv_cache_kernel_block_id: torch.Tensor
    sequence_lengths_plus_1_device: torch.Tensor


class _QwenGdnGraphDelegate:
    """Bind actual capture tensors, then validate through one FMHA callback.

    Each warmup/capture forward registers its bucket's real destination
    tensors. Replay copies into these tensors before the existing callback.
    No assumption about different buckets sharing storage is required.
    """

    def __init__(self, bounds_by_tag, anchor, delegate):
        self.bounds_by_tag = bounds_by_tag
        self.anchor = anchor
        self.delegate = delegate
        self._buckets = {}

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    @staticmethod
    def _key(lengths):
        return (lengths.data_ptr(), tuple(lengths.shape), lengths.stride())

    def bind_graph_inputs(self, inputs):
        if not self.bounds_by_tag:
            return
        groups = get_attention_inputs_value(inputs)
        if isinstance(groups, PyAttentionInputs):
            groups = {"": groups}
        anchor_lengths = groups[self.anchor].sequence_lengths
        registrations = []
        cleared = set()
        for tag, bounds in self.bounds_by_tag.items():
            group = groups[tag]
            buffers = _GdnReplayBuffers(
                group.sequence_lengths,
                group.kv_cache_kernel_block_id,
                group.sequence_lengths_plus_1_device,
            )
            clear_key = (
                self._key(buffers.sequence_lengths),
                self._key(buffers.sequence_lengths_plus_1_device),
            )
            registrations.append(
                (_GdnDecodeGraphReplay(bounds), buffers, clear_key not in cleared)
            )
            cleared.add(clear_key)
        # Retain the anchor owner too, so pointer reuse cannot match an old
        # registry entry after its original storage has been released.
        self._buckets[self._key(anchor_lengths)] = (anchor_lengths, registrations)

    def prepare_cuda_graph(self, inputs):
        if self.bounds_by_tag:
            key = self._key(inputs.sequence_lengths)
            if key not in self._buckets:
                raise RuntimeError(
                    "GDN replay bucket was not registered during capture"
                )
            _, registrations = self._buckets[key]
            for hook, buffers, clear in registrations:
                hook.prepare_cuda_graph(buffers, clear_padding=clear)
        if self.delegate is not None:
            self.delegate.prepare_cuda_graph(inputs)


class _GdnDecodeGraphReplay:
    """Qwen ROCm-only replay hook using the existing attention callback.

    Each captured implementation owns its pool bounds. The graph runner has
    already refreshed CPU lengths (zero padded) and block tables before this
    callback; no device-to-host copy or synchronization is needed here.
    """

    def __init__(self, bounds, delegate=None):
        self.bounds = tuple(sorted(set(bounds)))
        self.delegate = delegate
        self._host_views = None

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def prepare_cuda_graph(self, inputs, *, clear_padding=True):
        if not self.bounds:
            if self.delegate is not None:
                self.delegate.prepare_cuda_graph(inputs)
            return
        lengths = inputs.sequence_lengths
        blocks = inputs.kv_cache_kernel_block_id
        views = self._host_views
        if (
            views is None
            or views[0] is not blocks
            or views[1] is not lengths
            or views[2].shape != tuple(blocks.shape)
            or views[3].shape != tuple(lengths.shape)
        ):
            if (
                lengths.device.type != "cpu"
                or lengths.ndim != 1
                or lengths.dtype not in (torch.int32, torch.int64)
                or blocks.device.type != "cpu"
                or blocks.ndim != 2
                or blocks.dtype != torch.int32
                or blocks.stride(1) != 1
                or blocks.shape[0] != lengths.numel()
            ):
                raise RuntimeError(
                    "GDN graph replay requires matching CPU integer length/block mirrors"
                )
            # Keep owning tensors alive; a new capture/view must rebuild these
            # zero-copy views. Replays update their contents, never snapshots.
            # Publish one complete tuple, and use the local tuple throughout
            # this invocation if another graph bucket replaces the cache.
            views = (blocks, lengths, blocks.numpy(), lengths.numpy())
            self._host_views = views
        values = views[3].tolist()
        live_batch = next(
            (i for i, length in enumerate(values) if length == 0), len(values)
        )
        if any(length <= 0 for length in values[:live_batch]) or any(
            values[live_batch:]
        ):
            raise RuntimeError(
                "GDN graph lengths must be positive live rows followed by zero padding"
            )
        # View the existing host mirror without copying. Scalar host checks
        # avoid dispatching many tiny Torch CPU ops on the replay hot path.
        table = views[2]
        for pool_size, block_size in self.bounds:
            if pool_size <= 0 or block_size <= 0 or blocks.shape[1] <= 0:
                raise RuntimeError("GDN graph replay requires positive cache bounds")
            for row, length in enumerate(values[:live_batch]):
                read_pos = (length - 1) // block_size
                write_pos = length // block_size
                if write_pos >= blocks.shape[1]:
                    raise RuntimeError(
                        "GDN decode real request exceeds host block-table width"
                    )
                read_id = int(table[row, read_pos])
                write_id = int(table[row, write_pos])
                if not (0 < read_id < pool_size and 0 < write_id < pool_size):
                    raise RuntimeError(
                        f"GDN decode real request has invalid state block IDs at row {row}"
                    )
        # Only the tail is cleared; valid lengths were updated by the existing
        # graph input copy. Keep the captured GDN index kernel unchanged.
        if clear_padding and live_batch < len(values):
            inputs.sequence_lengths_plus_1_device[live_batch : len(values)].zero_()
        if self.delegate is not None:
            self.delegate.prepare_cuda_graph(inputs)


def _is_cuda_graph_forward(inputs: PyModelInputs, fmha_impl=None) -> bool:
    """Return the graph state propagated by any prepared attention group."""
    if torch.version.hip is not None and isinstance(
        fmha_impl,
        (_QwenGraphAttentionImpls, _QwenGdnGraphDelegate),
    ):
        # PyModelInputs crosses pybind by value; the implementation identity,
        # unlike scalar fields changed on an earlier wrapper, survives.
        return True
    attention_inputs = get_attention_inputs_value(inputs)
    if isinstance(attention_inputs, PyAttentionInputs):
        return attention_inputs.is_cuda_graph
    # Only FMHA groups are prepared by prepare_fmha_impl. In a mixed cache,
    # their true flag is the model-wide graph signal for LINEAR groups too.
    return any(group_inputs.is_cuda_graph for group_inputs in attention_inputs.values())


def _should_use_aiter_flydsl_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    prefill_metadata: object | None,
) -> bool:
    return (
        _is_aiter_flydsl_gdn_prefill_enabled()
        and prefill_metadata is not None
        and is_aiter_flydsl_gdn_prefill_supported(q, k, v, g, beta)
    )


class Qwen3NextGatedDeltaNetBase(torch.nn.Module):
    def __init__(
        self,
        linear_attn_config: LinearAttentionConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
    ):
        super().__init__()
        self.linear_attn_config = linear_attn_config
        self.parallelism_config = parallelism_config
        self.weights = weights
        # params
        self.head_k_dim: int = linear_attn_config.linear_key_head_dim
        self.head_v_dim: int = linear_attn_config.linear_value_head_dim
        assert (
            self.head_k_dim == self.head_v_dim
        ), "head_k_dim and head_v_dim must be the same now"
        attn_tp_size = parallelism_config.get_attn_tp_size()
        self.local_num_k_heads: int = (
            linear_attn_config.linear_num_key_heads // attn_tp_size
        )
        self.local_num_v_heads: int = (
            linear_attn_config.linear_num_value_heads // attn_tp_size
        )
        self.num_key_value_heads: int = self.local_num_v_heads // self.local_num_k_heads
        self.linear_conv_kernel_dim: int = (
            self.linear_attn_config.linear_conv_kernel_dim
        )
        self.ssm_state_size: int = (
            self.local_num_v_heads * self.head_k_dim * self.head_v_dim
        )
        self.qkv_size: int = (
            self.head_k_dim * self.local_num_k_heads * 2
            + self.head_v_dim * self.local_num_v_heads
        )
        self.conv_state_size: int = (self.linear_conv_kernel_dim - 1) * self.qkv_size
        self.ssm_state_dtype: torch.dtype = to_torch_dtype(
            linear_attn_config.ssm_state_dtype
        )
        self.conv_state_dtype: torch.dtype = to_torch_dtype(
            linear_attn_config.conv_state_dtype
        )
        self.linear_cache_converter = LinearCacheConverter(
            local_num_v_heads=self.local_num_v_heads,
            head_v_dim=self.head_v_dim,
            head_k_dim=self.head_k_dim,
            ssm_state_dtype=self.ssm_state_dtype,
            linear_conv_kernel_dim=self.linear_conv_kernel_dim,
            qkv_size=self.qkv_size,
            conv_state_dtype=self.conv_state_dtype,
        )
        # weights
        self.conv_weights = weights[W.linear_attn_conv1d_w].squeeze(1)
        self.dt_bias = weights[W.linear_attn_dt_b]
        self.alog = weights[W.linear_attn_alog]
        self._linear_replay: Optional[LinearReplay] = None

    def forward(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        attn_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _get_conv_states(self, kv_cache_tensor: torch.Tensor) -> torch.Tensor:
        conv_states = self.linear_cache_converter.get_conv_state_tensor(kv_cache_tensor)
        return conv_states

    def _get_ssm_states(self, kv_cache_tensor: torch.Tensor) -> torch.Tensor:
        ssm_states = self.linear_cache_converter.get_ssm_state_tensor(kv_cache_tensor)
        return ssm_states


class Qwen3NextGatedDeltaNetPrefill(Qwen3NextGatedDeltaNetBase):
    def __init__(
        self,
        linear_attn_config: LinearAttentionConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
    ):
        super().__init__(linear_attn_config, parallelism_config, weights)

    def _conv1d(
        self,
        mixed_qkv: torch.Tensor,
        kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        metadata: Optional[CausalConv1dMetadata] = None,
    ) -> torch.Tensor:
        # cu_seqlen_without_padding = attn_inputs.cu_seqlens_device[
        #     : attn_inputs.input_lengths.size(0) + 1
        # ]
        cu_seqlen_without_padding = attn_inputs.cu_seqlens_device
        conv_states = (
            self._get_conv_states(kv_cache_tensor).transpose(1, 2)
            if kv_cache_tensor is not None
            else None
        )
        out = causal_conv1d_fn(
            x=mixed_qkv.transpose(0, 1),
            weight=self.conv_weights,
            bias=None,
            conv_states=conv_states,
            query_start_loc=cu_seqlen_without_padding,
            block_map=attn_inputs.kv_cache_kernel_block_id_device,
            seq_size_per_block=seq_size_per_block,
            prefix_lengths=attn_inputs.prefix_lengths_device,
            metadata=metadata,
        ).transpose(0, 1)
        return out

    def _get_cuda_prefill_state(
        self,
        attn_inputs: PyAttentionInputs,
        attn_meta: Qwen3NextMetadata,
        cu_seqlens_without_padding: torch.Tensor,
        has_ssm_states: bool,
        context_batch_size: int,
        device: torch.device,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]:
        """Cache per-forward chunk_indices and reusable initial_states across GDN layers."""
        cache = getattr(attn_meta, "_cuda_gdn_prefill_cache", None)
        if cache is None:
            cache = {}
            setattr(attn_meta, "_cuda_gdn_prefill_cache", cache)
        prefix_lengths_dev = getattr(attn_inputs, "prefix_lengths_device", None)
        cache_key = (
            id(cu_seqlens_without_padding),
            id(attn_inputs),
            has_ssm_states,
            context_batch_size,
            self.local_num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
            self.ssm_state_dtype,
            device.index,
        )
        entry = cache.get(cache_key)
        if (
            entry is not None
            and entry[0] is cu_seqlens_without_padding
            and entry[1] is attn_inputs
            and entry[2] is prefix_lengths_dev
        ):
            return entry[3], entry[4], entry[5]

        is_cuda_graph = getattr(attn_meta, "is_cuda_graph", False) or getattr(
            attn_inputs, "is_cuda_graph", False
        )
        chunk_indices: Optional[torch.Tensor] = None
        if cu_seqlens_without_padding.numel() > 1:
            host_cu = getattr(attn_inputs, "cu_seqlens", None)
            input_lengths = getattr(attn_inputs, "input_lengths", None)
            if (
                not is_cuda_graph
                and isinstance(input_lengths, torch.Tensor)
                and input_lengths.device.type == "cpu"
                and isinstance(host_cu, torch.Tensor)
                and host_cu.device.type == "cpu"
                and host_cu.ndim == 1
                and host_cu.numel() > 0
                and host_cu.shape == cu_seqlens_without_padding.shape
                and host_cu.dtype == cu_seqlens_without_padding.dtype
            ):
                chunk_indices = prepare_chunk_indices_from_host(
                    host_cu,
                    64,
                    device=cu_seqlens_without_padding.device,
                    dtype=cu_seqlens_without_padding.dtype,
                    device_cu_seqlens=cu_seqlens_without_padding,
                )
            else:
                chunk_indices = prepare_chunk_indices(cu_seqlens_without_padding, 64)

        has_prefix = False
        initial_states: Optional[torch.Tensor] = None
        if has_ssm_states and context_batch_size > 0:
            host_prefix = getattr(attn_inputs, "prefix_lengths", None)
            if (
                not is_cuda_graph
                and isinstance(host_prefix, torch.Tensor)
                and host_prefix.device.type == "cpu"
                and host_prefix.numel() == context_batch_size
            ):
                prefix_values = (
                    host_prefix.tolist()
                    if host_prefix.ndim == 1
                    else host_prefix.reshape(-1).tolist()
                )
                has_prefix = any(prefix_values)
            else:
                has_prefix = True
            if has_prefix:
                initial_states = torch.empty(
                    context_batch_size,
                    self.local_num_v_heads,
                    self.head_v_dim,
                    self.head_k_dim,
                    device=device,
                    dtype=self.ssm_state_dtype,
                )

        if len(cache) >= 8:
            cache.clear()
        cache[cache_key] = (
            cu_seqlens_without_padding,
            attn_inputs,
            prefix_lengths_dev,
            chunk_indices,
            initial_states,
            has_prefix,
        )
        return chunk_indices, initial_states, has_prefix

    def _fla_cuda(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        attn_meta: Qwen3NextMetadata,
        precomputed_qkv: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """CUDA fast path for prefill GDN: zero-sync host metadata and fused prep."""
        ssm_states = (
            self._get_ssm_states(kv_cache_tensor)
            if kv_cache_tensor is not None
            else None
        )
        context_batch_size = attn_inputs.input_lengths.shape[0]
        cu_seqlens_without_padding = attn_inputs.cu_seqlens_device
        chunk_indices, initial_states, has_prefix = self._get_cuda_prefill_state(
            attn_inputs=attn_inputs,
            attn_meta=attn_meta,
            cu_seqlens_without_padding=cu_seqlens_without_padding,
            has_ssm_states=ssm_states is not None,
            context_batch_size=context_batch_size,
            device=mixed_qkv.device,
        )
        if has_prefix and ssm_states is not None and initial_states is not None:
            block_map = attn_inputs.kv_cache_kernel_block_id_device
            batch_blocks = block_map.shape[0]
            if batch_blocks > 0:
                prefix_dev = attn_inputs.prefix_lengths_device
                assert prefix_dev.shape[0] == batch_blocks
                _, head_num, v_dim, k_dim = ssm_states.shape
                dev_idx = (
                    mixed_qkv.device.index
                    if mixed_qkv.device.index is not None
                    else torch.cuda.current_device()
                )
                stream = torch.cuda.current_stream(dev_idx).cuda_stream
                token_stride_conv = ssm_states.stride(0)
                aligned = (
                    (
                        prefix_dev.data_ptr()
                        | block_map.data_ptr()
                        | ssm_states.data_ptr()
                        | initial_states.data_ptr()
                    )
                    & 15
                ) == 0
                fast_launch_triton_kernel(
                    load_initial_state_from_block_map_kernel,
                    (
                        "load_initial_state",
                        dev_idx,
                        prefix_dev.dtype,
                        block_map.dtype,
                        ssm_states.dtype,
                        initial_states.dtype,
                        head_num,
                        v_dim,
                        k_dim,
                        64,
                        seq_size_per_block,
                        token_stride_conv,
                        aligned,
                    ),
                    batch_blocks,
                    head_num,
                    (v_dim + 63) // 64,
                    stream,
                    (
                        prefix_dev,
                        block_map,
                        ssm_states,
                        initial_states,
                        block_map.stride(0),
                        head_num,
                        v_dim,
                        k_dim,
                        64,
                        seq_size_per_block,
                        token_stride_conv,
                    ),
                )

        g, beta = fused_gdn_gating_chunk_cumsum(
            self.alog,
            a,
            b,
            self.dt_bias,
            cu_seqlens=cu_seqlens_without_padding,
            chunk_indices=chunk_indices,
        )

        if precomputed_qkv is not None:
            query, key, value = precomputed_qkv
            use_qk_l2norm_in_kernel = False
        elif self.head_k_dim <= 256 and self.head_v_dim <= 256:
            if mixed_qkv.stride(1) != 1:
                mixed_qkv = mixed_qkv.contiguous()
            query, key, value = fused_scatter_qkv_l2norm(
                mixed_qkv,
                self.local_num_k_heads,
                self.local_num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
            )
            use_qk_l2norm_in_kernel = False
        else:
            query, key, value = torch.split(
                mixed_qkv,
                [
                    self.local_num_k_heads * self.head_k_dim,
                    self.local_num_k_heads * self.head_k_dim,
                    self.local_num_v_heads * self.head_v_dim,
                ],
                dim=-1,
            )
            query = query.view(
                1, query.shape[0], self.local_num_k_heads, self.head_k_dim
            )
            key = key.view(1, key.shape[0], self.local_num_k_heads, self.head_k_dim)
            value = value.view(
                1, value.shape[0], self.local_num_v_heads, self.head_v_dim
            )
            use_qk_l2norm_in_kernel = True

        need_final_state = ssm_states is None
        attn_out, _ = chunk_gated_delta_rule_cuda_with_cache_store(
            query,
            key,
            value,
            g,
            beta,
            prefix_lengths=(
                attn_inputs.prefix_lengths_device if ssm_states is not None else None
            ),
            block_map=(
                attn_inputs.kv_cache_kernel_block_id_device
                if ssm_states is not None
                else None
            ),
            ssm_states=ssm_states,
            seq_size_per_block=(
                seq_size_per_block if ssm_states is not None else None
            ),
            initial_state=initial_states,
            output_final_state=need_final_state,
            cu_seqlens=cu_seqlens_without_padding,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            chunk_indices=chunk_indices,
            g_is_cumsum=True,
        )
        return attn_out.squeeze_(0)

    def _fla(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        attn_meta: Qwen3NextMetadata,
        precomputed_qkv: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if torch.version.hip is None and mixed_qkv.is_cuda:
            return self._fla_cuda(
                mixed_qkv,
                b,
                a,
                kv_cache_tensor,
                seq_size_per_block,
                attn_inputs,
                attn_meta,
                precomputed_qkv=precomputed_qkv,
            )
        g, beta = fused_gdn_gating(self.alog, a, b, self.dt_bias)
        ssm_states = (
            self._get_ssm_states(kv_cache_tensor)
            if kv_cache_tensor is not None
            else None
        )
        context_batch_size = attn_inputs.input_lengths.shape[0]
        # cu_seqlens_without_padding = attn_inputs.cu_seqlens_device[: context_batch_size + 1]
        cu_seqlens_without_padding = attn_inputs.cu_seqlens_device
        initial_states: Optional[torch.Tensor] = None
        if ssm_states is not None:
            initial_states = torch.empty(
                context_batch_size,
                self.local_num_v_heads,
                self.head_v_dim,
                self.head_k_dim,
                device=mixed_qkv.device,
                dtype=self.ssm_state_dtype,
            )

            load_initial_state_from_block_map(
                attn_inputs.prefix_lengths_device,
                attn_inputs.kv_cache_kernel_block_id_device,
                ssm_states,
                initial_states,
                seq_size_per_block,
            )
        # M >= 2048: scatter_qkv (Triton, SGLang port) avoids the .view() ->
        # .contiguous() copies that torch.split + view triggers. Below 2048,
        # kernel launch overhead beats the savings (microbench measured).
        if mixed_qkv.shape[0] >= 2048 and self.head_k_dim == self.head_v_dim:
            query, key, value = scatter_qkv(
                mixed_qkv,
                self.local_num_k_heads,
                self.local_num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
            )
        else:
            query, key, value = torch.split(
                mixed_qkv,
                [
                    self.local_num_k_heads * self.head_k_dim,
                    self.local_num_k_heads * self.head_k_dim,
                    self.local_num_v_heads * self.head_v_dim,
                ],
                dim=-1,
            )
            query = query.view(
                1, query.shape[0], self.local_num_k_heads, self.head_k_dim
            )
            key = key.view(1, key.shape[0], self.local_num_k_heads, self.head_k_dim)
            value = value.view(
                1, value.shape[0], self.local_num_v_heads, self.head_v_dim
            )
        prefill_metadata = attn_meta.get_aiter_gdn_prefill_metadata(
            cu_seqlens_without_padding
        )
        use_aiter_flydsl_gdn = _should_use_aiter_flydsl_gdn_prefill(
            query,
            key,
            value,
            g,
            beta,
            prefill_metadata,
        )
        use_flydsl_chunk_gdn = (
            not use_aiter_flydsl_gdn
            and is_flydsl_chunk_gdn_enabled()
            and is_flydsl_chunk_gdn_shape_supported(query, key, value, beta)
        )
        use_cuda_cache_store_gdn = (
            torch.version.hip is None
            and not use_aiter_flydsl_gdn
            and not use_flydsl_chunk_gdn
        )
        if use_aiter_flydsl_gdn:
            attn_out, h, final_state = (
                chunk_gated_delta_rule_aiter_flydsl_with_intermediate_states(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    initial_state=initial_states,
                    output_final_state=True,
                    cu_seqlens=cu_seqlens_without_padding,
                    # Match RTP's original prefill: accumulate and expose
                    # chunk/final state in FP32, then cast only on cache store.
                    state_dtype=torch.float32,
                    snapshot_dtype=torch.float32,
                    prefill_metadata=prefill_metadata,
                    use_qk_l2norm_in_kernel=True,
                )
            )
        elif use_flydsl_chunk_gdn:
            # When ssm_states is provided the megakernel writes cache blocks
            # directly, so final_state is not consumed — skip allocation.
            need_final_state = ssm_states is None
            attn_out, final_state = chunk_gated_delta_rule_flydsl_with_cache_store(
                query,
                key,
                value,
                g,
                beta,
                prefix_lengths=(
                    attn_inputs.prefix_lengths_device
                    if ssm_states is not None
                    else None
                ),
                block_map=(
                    attn_inputs.kv_cache_kernel_block_id_device
                    if ssm_states is not None
                    else None
                ),
                ssm_states=ssm_states,
                seq_size_per_block=(
                    seq_size_per_block if ssm_states is not None else None
                ),
                initial_state=initial_states,
                output_final_state=need_final_state,
                cu_seqlens=cu_seqlens_without_padding,
                use_qk_l2norm_in_kernel=True,
            )
        elif use_cuda_cache_store_gdn:
            need_final_state = ssm_states is None
            attn_out, final_state = chunk_gated_delta_rule_cuda_with_cache_store(
                query,
                key,
                value,
                g,
                beta,
                prefix_lengths=(
                    attn_inputs.prefix_lengths_device
                    if ssm_states is not None
                    else None
                ),
                block_map=(
                    attn_inputs.kv_cache_kernel_block_id_device
                    if ssm_states is not None
                    else None
                ),
                ssm_states=ssm_states,
                seq_size_per_block=(
                    seq_size_per_block if ssm_states is not None else None
                ),
                initial_state=initial_states,
                output_final_state=need_final_state,
                cu_seqlens=cu_seqlens_without_padding,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            attn_out, h, final_state = chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                initial_state=initial_states,
                output_final_state=True,
                cu_seqlens=cu_seqlens_without_padding,
                use_qk_l2norm_in_kernel=True,
                state_dtype=_select_chunk_state_dtype(query, ssm_states),
            )
        if (
            ssm_states is not None
            and not use_flydsl_chunk_gdn
            and not use_cuda_cache_store_gdn
        ):
            store_ssm_state_to_block_map(
                h,
                final_state,
                attn_inputs.prefix_lengths_device,
                cu_seqlens_without_padding,
                attn_inputs.kv_cache_kernel_block_id_device,
                ssm_states,
                seq_size_per_block,
                chunk_size=64,
            )
        return attn_out.squeeze_(0)

    def _try_forward_fused_conv1d_qkv(
        self,
        mixed_qkv: torch.Tensor,
        kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        op = _get_fused_conv1d_scatter_l2norm_op()
        if op is None or torch.version.hip is not None or not mixed_qkv.is_cuda:
            return None
        if not (
            2 <= self.linear_conv_kernel_dim <= 4
            and self.head_k_dim <= 256
            and self.head_v_dim <= 256
            and self.head_k_dim % 8 == 0
            and self.head_v_dim % 8 == 0
            and mixed_qkv.dim() == 2
            and mixed_qkv.dtype == torch.bfloat16
            and mixed_qkv.stride(1) == 1
            and mixed_qkv.stride(0) % 8 == 0
            and (mixed_qkv.data_ptr() & 15) == 0
            and self.conv_weights.is_cuda
            and self.conv_weights.dtype in (torch.bfloat16, torch.float32)
            and self.conv_weights.is_contiguous()
            and self.conv_weights.shape == (self.qkv_size, self.linear_conv_kernel_dim)
        ):
            return None

        cu_seqlens = getattr(attn_inputs, "cu_seqlens_device", None)
        if (
            cu_seqlens is None
            or not cu_seqlens.is_cuda
            or cu_seqlens.dim() != 1
            or cu_seqlens.dtype != torch.int32
            or not cu_seqlens.is_contiguous()
            or cu_seqlens.numel() < 1
        ):
            return None
        batch = cu_seqlens.shape[0] - 1

        conv_states: Optional[torch.Tensor] = None
        block_map: Optional[torch.Tensor] = None
        prefix_lengths: Optional[torch.Tensor] = None
        if kv_cache_tensor is not None:
            conv_states = self._get_conv_states(kv_cache_tensor)
            block_map = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            prefix_lengths = getattr(attn_inputs, "prefix_lengths_device", None)
            if (
                seq_size_per_block <= 0
                or block_map is None
                or prefix_lengths is None
                or not block_map.is_cuda
                or block_map.dim() != 2
                or block_map.dtype != torch.int32
                or block_map.stride(1) != 1
                or block_map.shape[0] != batch
                or not prefix_lengths.is_cuda
                or prefix_lengths.dim() != 1
                or prefix_lengths.dtype != torch.int32
                or not prefix_lengths.is_contiguous()
                or prefix_lengths.shape[0] != batch
                or conv_states.dtype != torch.bfloat16
                or conv_states.dim() != 3
                or conv_states.shape[1] < self.linear_conv_kernel_dim - 1
                or conv_states.shape[2] != self.qkv_size
                or conv_states.stride(2) != 1
                or conv_states.stride(0) % 8 != 0
                or conv_states.stride(1) % 8 != 0
                or (conv_states.data_ptr() & 15) != 0
            ):
                return None

        return op(
            x=mixed_qkv,
            weight=self.conv_weights,
            bias=None,
            conv_states=conv_states,
            query_start_loc=cu_seqlens,
            block_map=block_map,
            prefix_lengths=prefix_lengths,
            seq_size_per_block=int(seq_size_per_block),
            num_k_heads=int(self.local_num_k_heads),
            num_v_heads=int(self.local_num_v_heads),
            head_k_dim=int(self.head_k_dim),
            head_v_dim=int(self.head_v_dim),
            eps=1e-6,
        )

    def forward(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        attn_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        kv_cache_tensor: Optional[torch.Tensor] = None
        seq_size_per_block = 1
        if kv_cache is not None:
            kv_cache_tensor = kv_cache.kv_cache_base.reshape(
                kv_cache.kv_cache_base.shape[0], -1
            )
            seq_size_per_block = kv_cache.seq_size_per_block
        precomputed_qkv = self._try_forward_fused_conv1d_qkv(
            mixed_qkv, kv_cache_tensor, seq_size_per_block, attn_inputs
        )
        if precomputed_qkv is None:
            mixed_qkv = self._conv1d(
                mixed_qkv,
                kv_cache_tensor,
                seq_size_per_block,
                attn_inputs,
                metadata=attn_meta.get_prefill_conv1d_meta(),
            )
        attn_out = self._fla(
            mixed_qkv,
            b,
            a,
            kv_cache_tensor,
            seq_size_per_block,
            attn_inputs,
            attn_meta,
            precomputed_qkv=precomputed_qkv,
        )
        cache_store_inputs = attn_inputs.cache_store_inputs
        cache_store_writer = attn_inputs.cache_store_writer
        if (
            kv_cache is not None
            and cache_store_inputs is not None
            and cache_store_writer is not None
        ):
            cache_store_writer.write(cache_store_inputs, kv_cache)
        return attn_out


def _has_gdn_deferred_ops() -> bool:
    try:
        ns = getattr(torch.ops, "rtp_gdn_deferred", None)
        return ns is not None and hasattr(ns, "ensure_layer_slot")
    except RuntimeError:
        return False


def _unregister_gdn_deferred_layer(handle: int) -> None:
    if handle >= 0 and _has_gdn_deferred_ops():
        try:
            torch.ops.rtp_gdn_deferred.unregister_layer(handle)
        except Exception:
            pass


class Qwen3NextGatedDeltaNetDecode(Qwen3NextGatedDeltaNetBase):
    def __init__(
        self,
        linear_attn_config: LinearAttentionConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        max_verify_batch_size: int = 0,
        max_verify_tokens: int = 0,
    ):
        super().__init__(linear_attn_config, parallelism_config, weights)
        self._deferred_gdn_enabled: bool = True
        self._deferred_handle: int = -1
        self._deferred_cache_key: Optional[tuple] = None
        self._deferred_cap_b: int = 0
        self._deferred_cap_t: int = 0
        self._deferred_max_batch: int = max(int(max_verify_batch_size), 0)
        self._deferred_max_seq: int = max(int(max_verify_tokens), 0)
        self._deferred_stash: Optional[tuple[torch.Tensor, ...]] = None
        self._deferred_finalizer: Optional[weakref.finalize] = None

    def _can_use_deferred_gdn_commit(
        self,
        is_target_verify: bool,
        kv_cache_tensor: torch.Tensor,
        batch: int,
        seq: int,
    ) -> bool:
        if not (
            is_target_verify
            and getattr(self, "_deferred_gdn_enabled", False)
            and torch.version.hip is None
            and batch > 0
            and seq > 0
            and kv_cache_tensor is not None
            and kv_cache_tensor.is_cuda
            and kv_cache_tensor.ndim >= 2
            and 2 <= self.linear_conv_kernel_dim <= 6
            and self.head_k_dim <= 256
        ):
            return False
        if (
            self.linear_cache_converter.get_block_size_bytes(kv_cache_tensor)
            < self.linear_cache_converter.block_size_bytes
        ):
            return False
        return _has_gdn_deferred_ops()

    def _ensure_deferred_stash(
        self,
        kv_cache_tensor: torch.Tensor,
        batch: int,
        seq: int,
        val_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ssm_states = self._get_ssm_states(kv_cache_tensor)
        conv_states = self._get_conv_states(kv_cache_tensor)
        cache_key = (
            ssm_states.data_ptr(),
            ssm_states.stride(0),
            conv_states.data_ptr(),
            conv_states.stride(0),
            val_dtype,
        )
        if (
            self._deferred_handle >= 0
            and self._deferred_cache_key == cache_key
            and batch <= self._deferred_cap_b
            and seq <= self._deferred_cap_t
            and self._deferred_stash is not None
        ):
            return self._deferred_stash

        cap_b = max(batch, self._deferred_max_batch)
        cap_t = max(seq, self._deferred_max_seq)
        handle, sx, sk, sv, sg, sb = torch.ops.rtp_gdn_deferred.ensure_layer_slot(
            self._deferred_handle,
            ssm_states,
            conv_states,
            val_dtype,
            self.local_num_k_heads,
            self.local_num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.qkv_size,
            self.linear_conv_kernel_dim - 1,
            cap_b,
            cap_t,
        )
        if handle != self._deferred_handle:
            if self._deferred_finalizer is not None:
                self._deferred_finalizer.detach()
            self._deferred_handle = int(handle)
            self._deferred_finalizer = weakref.finalize(
                self, _unregister_gdn_deferred_layer, int(handle)
            )
        self._deferred_cache_key = cache_key
        self._deferred_cap_b = int(sx.shape[0])
        self._deferred_cap_t = int(sx.shape[1])
        self._deferred_stash = (sx, sk, sv, sg, sb)
        return self._deferred_stash

    @staticmethod
    def _is_target_verify(
        attn_inputs: PyAttentionInputs, attn_meta: Qwen3NextMetadata
    ) -> bool:
        is_target_verify = attn_meta.is_target_verify
        if (
            torch.version.hip is not None
            and is_target_verify
            and attn_inputs.prefix_lengths.numel() == 0
        ):
            return False
        return is_target_verify

    def _get_fla_block_map(self, attn_inputs: PyAttentionInputs) -> torch.Tensor:
        block_map = attn_inputs.kv_cache_kernel_block_id_device
        if (
            attn_inputs.is_cuda_graph
            and block_map is not None
            and block_map.ndim == 2
            and block_map.shape[1] > 1
        ):
            # CUDA graph capture allocates a fixed-width block table, while the
            # recurrent FLA decode kernel consumes only the first logical block.
            # Keep the original row stride in this narrow view: FLA receives it
            # explicitly and uses it to advance between batch rows.
            return block_map[:, :1]
        return block_map

    def _conv1d(
        self,
        mixed_qkv: torch.Tensor,
        kv_cache_tensor: torch.Tensor,
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        is_target_verify: bool,
    ) -> torch.Tensor:
        conv_states = self._get_conv_states(kv_cache_tensor)
        batch, seq = self._get_bs_from_attenion_input(
            mixed_qkv, attn_inputs, is_target_verify
        )
        origin_shape = mixed_qkv.shape
        if torch.version.hip is None:
            defer_commit = self._can_use_deferred_gdn_commit(
                is_target_verify, kv_cache_tensor, batch, seq
            )
            stash_x = None
            if defer_commit:
                stash_x = self._ensure_deferred_stash(
                    kv_cache_tensor, batch, seq, mixed_qkv.dtype
                )[0]
            out = causal_conv1d_update(
                mixed_qkv.reshape(batch, seq, -1),
                conv_states,
                self.conv_weights,
                bias=None,
                activation="silu",
                cache_seqlens=None,
                block_map=attn_inputs.kv_cache_kernel_block_id_device,
                seq_size_per_block=seq_size_per_block,
                sequence_lengths=attn_inputs.sequence_lengths_plus_1_device,
                channel_last=True,
                defer_state_commit=defer_commit,
                stash_x=stash_x,
            )
            return out.reshape(origin_shape)
        # (batch, dim) -> # (batch, dim, 1)
        mixed_qkv = mixed_qkv.reshape(batch, seq, -1).transpose(1, 2)
        out = causal_conv1d_update(
            mixed_qkv,
            conv_states.transpose(1, 2),
            self.conv_weights,
            bias=None,
            activation="silu",
            cache_seqlens=None,
            block_map=attn_inputs.kv_cache_kernel_block_id_device,
            seq_size_per_block=seq_size_per_block,
            sequence_lengths=attn_inputs.sequence_lengths_plus_1_device,
        )
        out = out.transpose(1, 2).reshape(origin_shape)
        return out

    def _fla(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        kv_cache_tensor: torch.Tensor,
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        is_target_verify = self._is_target_verify(attn_inputs, attn_meta)
        batch, seq = self._get_bs_from_attenion_input(
            mixed_qkv, attn_inputs, is_target_verify
        )
        # asserr head_k_dim == head_v_dim
        mixed_qkv = mixed_qkv.reshape(
            batch,
            seq,
            self.local_num_k_heads * 2 + self.local_num_v_heads,
            self.head_k_dim,
        )
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.local_num_k_heads,
                self.local_num_k_heads,
                self.local_num_v_heads,
            ],
            dim=2,
        )

        ssm_states = self._get_ssm_states(kv_cache_tensor)
        block_map = attn_inputs.kv_cache_kernel_block_id_device
        cache_entry = None
        # The state-index adapter resolves one recurrent transition per request.
        # Target verification advances multiple tokens and retains Triton.
        if (
            torch.version.hip is not None
            and not is_target_verify
            and block_map is not None
        ):
            # Graph replay validation belongs to the model's per-tag hook.
            sequence_lengths = attn_inputs.sequence_lengths_plus_1_device
            state_metadata = AiterFlydslGdnDecodeStateMetadata(
                block_map=block_map,
                host_block_map=attn_inputs.kv_cache_kernel_block_id,
                # The host mirror retains the logical table width even when a
                # graph consumer later uses a narrow device view.
                block_map_width=attn_inputs.kv_cache_kernel_block_id.shape[1],
                sequence_lengths_plus_1=sequence_lengths,
                seq_size_per_block=seq_size_per_block,
                host_sequence_lengths=attn_inputs.sequence_lengths,
                state_pool_size=ssm_states.shape[0],
            )
            cache_key = state_metadata.cache_key(ssm_states.dtype)
            cache_entry = attn_meta.aiter_flydsl_gdn_decode_indices.get(cache_key)
            if (
                cache_entry is None
                and cache_key not in attn_meta.aiter_flydsl_gdn_decode_unsupported
            ):
                supported = is_aiter_flydsl_gdn_decode_supported(
                    query,
                    key,
                    value,
                    a,
                    b,
                    ssm_states,
                    self.alog,
                    self.dt_bias,
                    state_metadata=state_metadata,
                    scale=None,
                )
                if supported:
                    # Graph capture uses synthetic zero block tables and is
                    # validated by the model callback before each real replay
                    # using that capture's cache pool bounds. Both graph-off
                    # decode and a graph miss enter normal forward with this
                    # flag false, so validate their live host metadata here
                    # before selecting AITER instead of silently mapping a bad
                    # row to the kernel's skip sentinel.
                    _validate_aiter_flydsl_gdn_decode_eager_state(
                        state_metadata,
                        is_cuda_graph=attn_meta.is_cuda_graph,
                    )
                    read_indices, write_indices, invalid_row_flags = (
                        prepare_aiter_flydsl_gdn_decode_state_indices(state_metadata)
                    )
                    cache_entry = _AiterFlydslGdnDecodeCacheEntry(
                        state_metadata=state_metadata,
                        read_indices=read_indices,
                        write_indices=write_indices,
                        invalid_row_flags=invalid_row_flags,
                    )
                    attn_meta.aiter_flydsl_gdn_decode_indices[cache_key] = cache_entry
                else:
                    attn_meta.aiter_flydsl_gdn_decode_unsupported.add(cache_key)

        if cache_entry is not None:
            core_attn_out = aiter_flydsl_gdn_decode(
                A_log=self.alog,
                a=a,
                dt_bias=self.dt_bias,
                q=query,
                k=key,
                v=value,
                b=b,
                state=ssm_states,
                read_indices=cache_entry.read_indices,
                write_indices=cache_entry.write_indices,
                scale=None,
            )
        else:
            # On NVIDIA CUDA, fuse gating inside fused_recurrent across all
            # decode and target-verify batch sizes, avoiding a separate kernel launch.
            if torch.version.hip is None:
                defer_commit = self._can_use_deferred_gdn_commit(
                    is_target_verify, kv_cache_tensor, batch, seq
                )
                stash_k = stash_v = stash_exp_g = stash_beta = None
                if defer_commit:
                    _, stash_k, stash_v, stash_exp_g, stash_beta = (
                        self._ensure_deferred_stash(
                            kv_cache_tensor, batch, seq, value.dtype
                        )
                    )
                core_attn_out, _ = fused_recurrent_gated_delta_rule(
                    q=query,
                    k=key,
                    v=value,
                    g=None,
                    beta=None,
                    scale=None,
                    initial_state=ssm_states,
                    inplace_final_state=True,
                    block_map=self._get_fla_block_map(attn_inputs),
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=attn_inputs.sequence_lengths_plus_1_device,
                    use_qk_l2norm_in_kernel=True,
                    A_log=self.alog,
                    a=a,
                    b=b,
                    dt_bias=self.dt_bias,
                    defer_state_commit=defer_commit,
                    stash_k=stash_k,
                    stash_v=stash_v,
                    stash_exp_g=stash_exp_g,
                    stash_beta=stash_beta,
                )
            else:
                g, beta = fused_gdn_gating(self.alog, a, b, self.dt_bias)
                # contiguous is applied by fused_recurrent_gated_delta_rule.
                g = g.view(batch, seq, self.local_num_v_heads)
                beta = beta.view(batch, seq, self.local_num_v_heads)
                core_attn_out, _ = fused_recurrent_gated_delta_rule(
                    q=query,
                    k=key,
                    v=value,
                    g=g,
                    beta=beta,
                    scale=None,
                    initial_state=ssm_states,
                    inplace_final_state=True,
                    block_map=self._get_fla_block_map(attn_inputs),
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=attn_inputs.sequence_lengths_plus_1_device,
                    use_qk_l2norm_in_kernel=True,
                )
        res = core_attn_out.reshape(
            [-1, core_attn_out.shape[2], core_attn_out.shape[3]]
        )
        return res

    def forward(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        attn_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        assert kv_cache is not None, "kv_cache is required for decode"
        assert (
            kv_cache.kv_cache_base is not None
        ), "kv_cache_tensor is required for decode"
        kv_cache_tensor: torch.Tensor = kv_cache.kv_cache_base.reshape(
            kv_cache.kv_cache_base.shape[0], -1
        )
        is_target_verify = self._is_target_verify(attn_inputs, attn_meta)
        if is_target_verify and getattr(kv_cache, "linear_replay", None) is not None:
            if attn_inputs.linear_replay is None:
                raise RuntimeError("target LINEAR replay requires round metadata")
            self._linear_replay = LinearReplay.bind(
                self._linear_replay,
                self,
                kv_cache,
                vector_gate=False,
                state_v_first=True,
            )
            return self._linear_replay(mixed_qkv, a, b, attn_inputs.linear_replay)
        mixed_qkv = self._conv1d(
            mixed_qkv,
            kv_cache_tensor,
            kv_cache.seq_size_per_block,
            attn_inputs,
            is_target_verify,
        )
        attn_out = self._fla(
            mixed_qkv,
            b,
            a,
            kv_cache_tensor,
            kv_cache.seq_size_per_block,
            attn_inputs,
            attn_meta,
        )
        return attn_out

    def _get_bs_from_attenion_input(
        self,
        mixed_qkv: torch.Tensor,
        attention_inputs: PyAttentionInputs,
        is_target_verify: bool,
    ) -> tuple[int, int]:
        token, _ = mixed_qkv.shape
        if not is_target_verify:
            return token, 1
        assert (
            attention_inputs.prefix_lengths.size(0) > 0
        ), f"prefill_lengths size: {attention_inputs.prefix_lengths.size(0)} <=0 when target verify"
        assert (
            token % attention_inputs.prefix_lengths.size(0) == 0
        ), f"token: {token} is not divisible by prefill_lengths size: {attention_inputs.prefix_lengths.size(0)} when target verify"
        b, s = (
            attention_inputs.prefix_lengths.size(0),
            token // attention_inputs.prefix_lengths.size(0),
        )
        return b, s


class Qwen3NextAttention(CausalAttention):
    @staticmethod
    def _qkv_gate_fusion_eligible(
        weights: Dict[str, torch.Tensor], linear_factory, quant_config=None
    ) -> bool:
        return (
            (linear_factory is None or linear_factory is LinearFactory)
            and torch.version.hip is None
            and W.attn_qkv_w in weights
            and W.attn_gate_w in weights
            and weights[W.attn_qkv_w].is_cuda
            and weights[W.attn_gate_w].is_cuda
            and weights.get(W.attn_qkv_b) is None
            and weights.get(W.attn_qkv_s2) is None
            and weights.get(W.attn_qkv_i_s) is None
            and (W.attn_qkv_w + ".fp8_storage_scale") not in weights
            and (W.attn_gate_w + ".fp8_storage_scale") not in weights
        )

    @staticmethod
    def _try_fuse_qkv_gate(
        weights: Dict[str, torch.Tensor], quant_config: Optional[object] = None
    ) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor], int, int]]:
        """Merge qkv and gate weights when their layouts are compatible.

        Returns (merged_w, merged_s, qkv_size, gate_size) or None. The merged
        tensors are published back into the weights dict as views so later
        weight savers keep observing the original keys.
        """
        qkv_w = weights[W.attn_qkv_w]
        gate_w = weights[W.attn_gate_w]
        qkv_s = weights.get(W.attn_qkv_s)
        gate_s = weights.get(W.attn_gate_s)
        if not (qkv_w.ndim == 2 and gate_w.ndim == 2):
            return None

        method = None
        is_hybrid_fp8 = False
        if qkv_s is not None or gate_s is not None:
            # Quantized weights: only fuse under per-block FP8 or W4A8_MXFP4 quant.
            if quant_config is None:
                return None
            get_method = getattr(quant_config, "get_method", None)
            method = get_method() if callable(get_method) else None
            is_hybrid_fp8 = (
                method in ("W4A8_MXFP4", "modelopt_fp4")
                and getattr(quant_config, "hybrid_attn_quant_method", None)
                == "FP8_PER_BLOCK"
            )
            if method not in ("FP8_PER_BLOCK", "W4A8_MXFP4") and not is_hybrid_fp8:
                return None
        allow_fp8_fuse = method == "FP8_PER_BLOCK" or is_hybrid_fp8

        def publish(merged_w, merged_s, qkv_size, gate_size, slice_qkv, slice_gate):
            weights[W.attn_qkv_w] = slice_qkv(merged_w)
            weights[W.attn_gate_w] = slice_gate(merged_w)
            return merged_w, merged_s, qkv_size, gate_size

        if (
            method == "W4A8_MXFP4"
            and qkv_w.dtype in (torch.int8, torch.uint8)
            and qkv_s is not None
            and gate_s is not None
            and is_deep_gemm_e8m0_used()
        ):
            k_full = qkv_w.shape[1] * 2
            scales_valid = (
                qkv_s.ndim == 2
                and gate_s.ndim == 2
                and qkv_w.dtype in (torch.int8, torch.uint8)
                and gate_w.dtype == qkv_w.dtype
                and qkv_s.dtype in (torch.float8_e8m0fnu, torch.uint8)
                and gate_s.dtype == qkv_s.dtype
                and qkv_w.shape[1] == gate_w.shape[1]
                and k_full % 128 == 0
                and qkv_s.shape == (qkv_w.shape[0], k_full // 32)
                and gate_s.shape == (gate_w.shape[0], k_full // 32)
            )
            if not scales_valid:
                return None
            qkv_size = qkv_w.shape[0]
            gate_size = gate_w.shape[0]
            merged_w = torch.cat([qkv_w, gate_w], dim=0).contiguous()
            merged_s = (
                torch.cat(
                    [qkv_s.view(torch.uint8), gate_s.view(torch.uint8)], dim=0
                )
                .contiguous()
                .view(qkv_s.dtype)
            )
            return publish(
                merged_w,
                merged_s,
                qkv_size,
                gate_size,
                lambda w: w[:qkv_size],
                lambda w: w[qkv_size:],
            )
        elif (
            allow_fp8_fuse
            and qkv_s is not None
            and gate_s is not None
            and is_deep_gemm_e8m0_used()
        ):
            # DeepGEMM E8M0: per-128-row scale groups along N (dim 0).
            scales_valid = (
                qkv_s.ndim == 2
                and gate_s.ndim == 2
                and qkv_w.dtype == torch.float8_e4m3fn
                and gate_w.dtype == torch.float8_e4m3fn
                and qkv_s.dtype == gate_s.dtype
                and qkv_w.shape[1] == gate_w.shape[1]
                and qkv_s.shape[1] == gate_s.shape[1]
                and (
                    (
                        qkv_s.dtype == torch.int32
                        and qkv_s.shape[0] == qkv_w.shape[0]
                        and gate_s.shape[0] == gate_w.shape[0]
                    )
                    or (
                        qkv_s.dtype == torch.float32
                        and qkv_w.shape[0] % 128 == 0
                        and gate_w.shape[0] % 128 == 0
                        and qkv_s.shape[0] == qkv_w.shape[0] // 128
                        and gate_s.shape[0] == gate_w.shape[0] // 128
                    )
                )
            )
            if not scales_valid:
                return None
            qkv_size = qkv_w.shape[0]
            gate_size = gate_w.shape[0]
            merged_w = torch.cat([qkv_w, gate_w], dim=0).contiguous()
            if qkv_s.dtype == torch.int32:
                # Packed E8M0 scales: keep the MN-major (column-major)
                # TMA-aligned storage layout used by per_block_fp8_quant_weight.py.
                import deep_gemm

                total_n = qkv_size + gate_size
                scale_k = qkv_s.shape[1]
                aligned_mn = deep_gemm.get_tma_aligned_size(total_n, qkv_s.element_size())
                packed_storage = torch.zeros(
                    (scale_k, aligned_mn), dtype=qkv_s.dtype, device=qkv_s.device
                )
                merged_s = packed_storage.T[:total_n]
                merged_s[:qkv_size].copy_(qkv_s)
                merged_s[qkv_size:].copy_(gate_s)
            else:
                merged_s = torch.cat([qkv_s, gate_s], dim=0).contiguous()
            return publish(
                merged_w,
                merged_s,
                qkv_size,
                gate_size,
                lambda w: w[:qkv_size],
                lambda w: w[qkv_size:],
            )
        elif (
            allow_fp8_fuse
            and qkv_s is not None
            and gate_s is not None
            and not is_deep_gemm_e8m0_used()
        ):
            # Column-wise per-128 scales along N (dim 1).
            scales_valid = (
                qkv_s.ndim == 2
                and gate_s.ndim == 2
                and qkv_w.dtype == torch.float8_e4m3fn
                and gate_w.dtype == torch.float8_e4m3fn
                and qkv_s.dtype == torch.float32
                and gate_s.dtype == torch.float32
                and qkv_w.shape[0] == gate_w.shape[0]
                and qkv_s.shape[0] == gate_s.shape[0]
                and qkv_w.shape[1] % 128 == 0
                and gate_w.shape[1] % 128 == 0
                and qkv_s.shape[1] == qkv_w.shape[1] // 128
                and gate_s.shape[1] == gate_w.shape[1] // 128
            )
            if not scales_valid:
                return None
            qkv_size = qkv_w.shape[1]
            gate_size = gate_w.shape[1]
            # per_block_fp8_quant_weight.py stores physical [N, K] / [scale_N,
            # scale_K] tensors wrapped via .reshape(K, N) / .reshape(scale_K,
            # scale_N); CudaFp8DeepGEMMLinear / CudaFp8FlashinferLinear invert
            # it via .reshape(N, K). Un-reshape to physical layout, concatenate
            # along N, then wrap back.
            k = qkv_w.shape[0]
            scale_k = qkv_s.shape[0]
            qkv_sn = qkv_s.shape[1]
            gate_sn = gate_s.shape[1]
            merged_nk = torch.cat(
                [qkv_w.reshape(qkv_size, k), gate_w.reshape(gate_size, k)], dim=0
            ).contiguous()
            merged_w = merged_nk.reshape(k, qkv_size + gate_size)
            merged_snk = torch.cat(
                [qkv_s.reshape(qkv_sn, scale_k), gate_s.reshape(gate_sn, scale_k)], dim=0
            ).contiguous()
            merged_s = merged_snk.reshape(scale_k, qkv_sn + gate_sn)
            weights[W.attn_qkv_w] = merged_nk[:qkv_size].reshape(k, qkv_size)
            weights[W.attn_gate_w] = merged_nk[qkv_size:].reshape(k, gate_size)
            return merged_w, merged_s, qkv_size, gate_size
        elif (
            qkv_s is None
            and gate_s is None
            and qkv_w.dtype in (torch.bfloat16, torch.float16)
            and gate_w.dtype == qkv_w.dtype
            and qkv_w.shape[0] == gate_w.shape[0]
        ):
            qkv_size = qkv_w.shape[1]
            gate_size = gate_w.shape[1]
            merged_w = torch.cat([qkv_w, gate_w], dim=1).contiguous()
            return publish(
                merged_w,
                None,
                qkv_size,
                gate_size,
                lambda w: w[:, :qkv_size],
                lambda w: w[:, qkv_size:],
            )
        return None

    def __init__(
        self,
        attn_config: AttentionConfigs,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layernorm_eps: float,
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        linear_factory=None,
    ):
        merged = None
        if self._qkv_gate_fusion_eligible(weights, linear_factory, quant_config):
            merged = self._try_fuse_qkv_gate(weights, quant_config)
        self._qkv_gate_fused = merged is not None
        if self._qkv_gate_fused:
            merged_w, merged_s, qkv_size, gate_size = merged
            # Bypass CausalAttention.__init__ so no duplicate qkv_proj is
            # created from the (now view-based) weights entries.
            nn.Module.__init__(self)
            self.linear_factory = linear_factory or LinearFactory
            self.layer_idx = 0
            self.parallelism_config = parallelism_config
            self.tp_size = parallelism_config.get_attn_tp_size()
            self.head_num = attn_config.head_num
            self.num_key_value_groups = attn_config.head_num // attn_config.kv_head_num
            self.head_dim = attn_config.size_per_head
            self.q_size = attn_config.head_num * self.head_dim
            self._qkv_size = qkv_size
            self._gate_size = gate_size
            self.qkv_gate_proj = self.linear_factory.create_linear(
                weight=merged_w,
                bias=None,
                weight_scales=merged_s,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )
            self.qkv_proj = None
            self.gate = None
            self.o_proj = self.linear_factory.create_linear_from_weights(
                weights,
                W.attn_o_w,
                W.attn_o_s,
                W.attn_o_b,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.attn_o_s2,
                input_scale_key=W.attn_o_i_s,
            )
            self.cache_scale_len = 1024
            self.o_proj.maybe_cache_quant_scale(self.cache_scale_len)
            self.qk_fuse_norm = None
            if W.q_ln_gamma in weights and W.k_ln_gamma in weights:
                self.qk_fuse_norm = FusedQKRMSNorm(
                    weights[W.q_ln_gamma],
                    weights[W.k_ln_gamma],
                    attn_config.head_num,
                    attn_config.kv_head_num,
                    attn_config.size_per_head,
                    layernorm_eps,
                )
        else:
            super().__init__(
                attn_config,
                parallelism_config,
                weights,
                layernorm_eps,
                quant_config,
                hw_kernel_config=hw_kernel_config,
                linear_factory=linear_factory,
            )
            self._qkv_size = 0
            self._gate_size = 0
            self.qkv_gate_proj = None
            # maybe fuse gate in qkv_proj later
            self.gate = self.linear_factory.create_linear_from_weights(
                weights,
                W.attn_gate_w,
                W.attn_gate_s,
                None,
                quant_config,
                hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.attn_gate_s2,
                input_scale_key=W.attn_gate_i_s,
            )

        self._nvfp4_qkv_gate_shared_scale = False
        if not self._qkv_gate_fused:
            qkv_scale = getattr(self.qkv_proj, "input_scale_inv", None)
            gate_scale = getattr(self.gate, "input_scale_inv", None)
            if (
                isinstance(qkv_scale, torch.Tensor)
                and isinstance(gate_scale, torch.Tensor)
                and qkv_scale.device == gate_scale.device
            ):
                self._nvfp4_qkv_gate_shared_scale = bool(
                    torch.equal(qkv_scale, gate_scale)
                )

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        if self._qkv_gate_fused:
            proj_supports = getattr(
                self.qkv_gate_proj, "supports_forward_quantized_ue8m0", None
            )
            return bool(
                m > 0 and callable(proj_supports) and proj_supports(m, k)
            )
        qkv_supports = getattr(
            self.qkv_proj, "supports_forward_quantized_ue8m0", None
        )
        gate_supports = getattr(
            self.gate, "supports_forward_quantized_ue8m0", None
        )
        return bool(
            m > 0
            and callable(qkv_supports)
            and callable(gate_supports)
            and qkv_supports(m, k)
            and gate_supports(m, k)
        )

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        if self._qkv_gate_fused:
            proj_supports = getattr(
                self.qkv_gate_proj, "supports_forward_quantized_fp32", None
            )
            return bool(
                m > 0 and callable(proj_supports) and proj_supports(m, k)
            )
        qkv_supports = getattr(
            self.qkv_proj, "supports_forward_quantized_fp32", None
        )
        if not (m > 0 and callable(qkv_supports) and qkv_supports(m, k)):
            return False
        gate_supports = getattr(
            self.gate, "supports_forward_quantized_fp32", None
        )
        return bool(
            (callable(gate_supports) and gate_supports(m, k))
            or self.needs_quantized_bf16_input
        )

    @property
    def needs_quantized_bf16_input(self) -> bool:
        return bool(
            not self._qkv_gate_fused
            and not callable(getattr(self.gate, "forward_quantized", None))
        )

    def supports_forward_quantized_nvfp4(self, m: int, k: int) -> bool:
        proj = self.qkv_gate_proj if self._qkv_gate_fused else self.qkv_proj
        supports_fn = getattr(proj, "supports_forward_quantized_nvfp4", None)
        return bool(m > 0 and callable(supports_fn) and supports_fn(m, k))

    @property
    def nvfp4_input_global_scale(self) -> Optional[torch.Tensor]:
        proj = self.qkv_gate_proj if self._qkv_gate_fused else self.qkv_proj
        return getattr(proj, "input_scale_inv", None)

    @property
    def needs_quantized_bf16_input_nvfp4(self) -> bool:
        return not self._qkv_gate_fused and not getattr(
            self, "_nvfp4_qkv_gate_shared_scale", False
        )

    def _try_forward_fused_qk_norm_rope_fp8(
        self,
        raw_qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_impl: FMHAImplBase,
    ) -> Optional[torch.Tensor]:
        if (
            self.qk_fuse_norm is None
            or not isinstance(self.qk_fuse_norm, FusedQKRMSNorm)
            or getattr(self.qk_fuse_norm, "enable_pdl", False)
            or raw_qkv.ndim != 2
            or not getattr(fmha_impl, "need_rope_kv_cache", False)
            or not getattr(fmha_impl, "_use_fused_rope_fp8", False)
        ):
            return None
        helpers = _get_trtllm_fused_qk_rope_helpers()
        if helpers is None:
            return None
        (
            fused_op,
            apply_write_cache_store,
            prefill_cls,
            spec_decode_cls,
            decode_cls,
            can_run_fn,
            resolve_rope_cache_fn,
            select_pos_ids_fn,
        ) = helpers
        if not isinstance(fmha_impl, (prefill_cls, spec_decode_cls, decode_cls)):
            return None

        attn_configs = fmha_impl.attn_configs
        head_num = attn_configs.head_num
        kv_head_num = attn_configs.kv_head_num
        head_dim = attn_configs.size_per_head
        if (
            head_num != self.qk_fuse_norm.head_num
            or kv_head_num != self.qk_fuse_norm.kv_head_num
            or head_dim != self.qk_fuse_norm.size_per_head
        ):
            return None
        expected_qkv_size = (head_num + 2 * kv_head_num) * head_dim
        if raw_qkv.size(1) < expected_qkv_size or (
            self._qkv_gate_fused and self._qkv_size != expected_qkv_size
        ):
            return None

        q_weight = self.qk_fuse_norm.q_weight
        k_weight = self.qk_fuse_norm.k_weight
        if (
            not q_weight.is_cuda
            or not k_weight.is_cuda
            or q_weight.device != raw_qkv.device
            or k_weight.device != raw_qkv.device
            or q_weight.dtype != raw_qkv.dtype
            or k_weight.dtype != raw_qkv.dtype
            or q_weight.ndim != 1
            or k_weight.ndim != 1
            or q_weight.numel() != head_dim
            or k_weight.numel() != head_dim
            or not q_weight.is_contiguous()
            or not k_weight.is_contiguous()
        ):
            return None

        if isinstance(fmha_impl, decode_cls):
            pos_ids = fmha_impl.attn_inputs.combo_position_ids
            seq_lens = fmha_impl._fused_decode_seq_lens
            if seq_lens is None:
                if fmha_impl.rope_params is None:
                    return None
                seq_lens = fmha_impl.rope_params.sequence_lengths
            cu_seqlens = None
            is_prefill = False
            uniform_q_len = 1
        else:
            pos_ids = select_pos_ids_fn(fmha_impl.attn_inputs)
            raw_pfx_dev = getattr(fmha_impl.attn_inputs, "prefix_lengths_device", None)
            seq_lens = (
                raw_pfx_dev
                if (
                    fmha_impl.attn_inputs.is_cuda_graph
                    and raw_pfx_dev is not None
                    and raw_pfx_dev.is_cuda
                )
                else fmha_impl.fmha_params.prefix_lens
            )
            is_prefill = True
            if isinstance(fmha_impl, spec_decode_cls):
                cu_seqlens = None
                uniform_q_len = (
                    raw_qkv.shape[0] // fmha_impl.fmha_params.batch_size
                    if fmha_impl.fmha_params.batch_size > 0
                    else 1
                )
            else:
                cu_seqlens = fmha_impl.fmha_params.cu_seqlens
                uniform_q_len = 0

        if not can_run_fn(
            raw_qkv, kv_cache, fmha_impl.fmha_params.block_tables, pos_ids
        ):
            return None
        assert kv_cache is not None

        kv_cache_5d = kv_cache.kv_cache_base.view(
            kv_cache.kv_cache_base.shape[0],
            2,
            kv_head_num,
            attn_configs.kernel_tokens_per_block,
            head_dim,
        )
        kv_cache.kv_cache_base = kv_cache_5d
        rope_cache = resolve_rope_cache_fn(
            attn_configs,
            getattr(fmha_impl, "_fused_rope_cache", None),
        )
        rope_config = attn_configs.rope_config
        fmha_input = fused_op(
            qkv=raw_qkv,
            kv_cache=kv_cache_5d,
            block_tables=fmha_impl.fmha_params.block_tables,
            seq_lens=seq_lens,
            cu_seqlens=cu_seqlens,
            position_ids=pos_ids,
            rope_cache=rope_cache,
            q_ln_gamma=q_weight,
            k_ln_gamma=k_weight,
            qk_norm_eps=float(self.qk_fuse_norm.eps),
            qk_norm_plus_one=False,
            head_num=head_num,
            kv_head_num=kv_head_num,
            head_dim=head_dim,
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
        apply_write_cache_store(
            fmha_impl.write_cache_store_impl, fmha_impl.attn_inputs, kv_cache
        )
        return fmha_impl.fmha_impl.forward(
            fmha_input, kv_cache, fmha_impl.fmha_params, out_dtype=raw_qkv.dtype
        )

    def _forward_quantized_pair(
        self,
        x_fp8: torch.Tensor,
        x_scales: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        x_bf16: Optional[torch.Tensor] = None,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        if self._qkv_gate_fused:
            qkv_gate = self.qkv_gate_proj.forward_quantized(x_fp8, x_scales)
            gate = qkv_gate[:, self._qkv_size :]
            attn_output = self._try_forward_fused_qk_norm_rope_fp8(
                qkv_gate, kv_cache, fmha_impl
            )
            if attn_output is None:
                if self.qk_fuse_norm is not None and hasattr(
                    self.qk_fuse_norm, "forward_split_qkv"
                ):
                    qkv = self.qk_fuse_norm.forward_split_qkv(qkv_gate, self._qkv_size)
                else:
                    qkv = qkv_gate[:, : self._qkv_size].contiguous()
                    if self.qk_fuse_norm is not None:
                        qkv = self.qk_fuse_norm(qkv)
                attn_output = fmha_impl.forward(qkv, kv_cache, self.layer_idx)
        else:
            qkv = self.qkv_proj.forward_quantized(x_fp8, x_scales)
            gate = (
                self.gate(x_bf16)
                if x_bf16 is not None
                else self.gate.forward_quantized(x_fp8, x_scales)
            )
            attn_output = self._try_forward_fused_qk_norm_rope_fp8(
                qkv, kv_cache, fmha_impl
            )
            if attn_output is None:
                if self.qk_fuse_norm is not None:
                    qkv = self.qk_fuse_norm(qkv)
                attn_output = fmha_impl.forward(qkv, kv_cache, self.layer_idx)
        attn_output = attn_output.reshape(x_fp8.shape[0], -1).contiguous()
        output = fused_gate_ue8m0_quant_project(
            attn_output, gate, self.o_proj, activation="sigmoid"
        )
        if not skip_allreduce and self.tp_size > 1:
            output = all_reduce(output, group=Group.TP)
        return output

    def forward_quantized_input(
        self,
        x_fp8: torch.Tensor,
        x_scales: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        x_bf16: Optional[torch.Tensor] = None,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        """Run attention from caller-quantized UE8M0 FP8 or NVFP4 input and scales."""
        return self._forward_quantized_pair(
            x_fp8,
            x_scales,
            fmha_impl,
            kv_cache,
            x_bf16=x_bf16,
            skip_allreduce=skip_allreduce,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs],
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        skip_allreduce: bool = False,
        *,
        x_fp8: Optional[torch.Tensor] = None,
        x_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_fp8 is not None and x_scales is not None:
            return self._forward_quantized_pair(
                x_fp8,
                x_scales,
                fmha_impl,
                kv_cache,
                x_bf16=hidden_states if self.needs_quantized_bf16_input else None,
                skip_allreduce=skip_allreduce,
            )
        if (
            hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and (
                self.supports_forward_quantized_ue8m0(
                    hidden_states.shape[0], hidden_states.shape[1]
                )
                or (
                    not self._qkv_gate_fused
                    and self.supports_forward_quantized_fp32(
                        hidden_states.shape[0], hidden_states.shape[1]
                    )
                )
            )
        ):
            proj = self.qkv_gate_proj if self._qkv_gate_fused else self.qkv_proj
            x_fp8, x_scales = proj.quantize_input(hidden_states)
            return self._forward_quantized_pair(
                x_fp8,
                x_scales,
                fmha_impl,
                kv_cache,
                x_bf16=hidden_states if self.needs_quantized_bf16_input else None,
                skip_allreduce=skip_allreduce,
            )
        if self._qkv_gate_fused:
            input_shape = hidden_states.shape[:-1]
            qkv_gate = self.qkv_gate_proj(hidden_states)
            gate = qkv_gate[..., self._qkv_size :]
            attn_output = self._try_forward_fused_qk_norm_rope_fp8(
                qkv_gate, kv_cache, fmha_impl
            )
            if attn_output is None:
                if (
                    self.qk_fuse_norm is not None
                    and qkv_gate.ndim == 2
                    and hasattr(self.qk_fuse_norm, "forward_split_qkv")
                ):
                    qkv = self.qk_fuse_norm.forward_split_qkv(qkv_gate, self._qkv_size)
                else:
                    qkv = qkv_gate[..., : self._qkv_size].contiguous()
                    if self.qk_fuse_norm is not None:
                        qkv = self.qk_fuse_norm(qkv)
                attn_output = fmha_impl.forward(qkv, kv_cache, self.layer_idx)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            output = fused_gate_ue8m0_quant_project(
                attn_output, gate, self.o_proj, activation="sigmoid"
            )
            if not skip_allreduce and self.tp_size > 1:
                output = all_reduce(output, group=Group.TP)
            return output
        gate = self.gate(hidden_states)
        attn_out = super().forward(
            hidden_states,
            fmha_impl,
            kv_cache,
            gate,
            skip_allreduce=skip_allreduce,
        )
        return attn_out


class Qwen3NextGatedDeltaNet(nn.Module):
    needs_quantized_bf16_input = True

    def __init__(
        self,
        linear_attn_config: LinearAttentionConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layernorm_eps: float,
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        norm_activation: Optional[str] = None,
        linear_factory=None,
        max_verify_batch_size: int = 0,
        max_verify_tokens: int = 0,
    ):
        super().__init__()
        self.linear_factory = linear_factory or LinearFactory
        self.linear_attn_config = linear_attn_config
        self.parallelism_config = parallelism_config
        self.weights = weights
        self.quant_config = quant_config
        self.head_k_dim = linear_attn_config.linear_key_head_dim
        self.head_v_dim = linear_attn_config.linear_value_head_dim
        attn_tp_size = parallelism_config.get_attn_tp_size()
        self.local_num_k_heads = linear_attn_config.linear_num_key_heads // attn_tp_size
        self.local_num_v_heads = (
            linear_attn_config.linear_num_value_heads // attn_tp_size
        )
        self.num_key_value_heads = self.local_num_v_heads // self.local_num_k_heads

        # qkvz+ba fusion (BF16 only): combine two in-projection GEMMs into one.
        # Saves a small kernel launch on each forward; on decode (M=1) HBM-access
        # merging shaves a few us per layer (trace measurement: -0.094 ms/step
        # on Qwen3.5-9B TP=2 in the original session).
        # Fall back to two GEMMs when qkvz is quantized, or when ROCm swizzle
        # cannot represent both source weights and their fused output layout.
        qkvz_w = weights[W.linear_attn_qkvz_w]
        ba_w = weights[W.linear_attn_ba_w]
        qkvz_is_bf16 = weights.get(W.linear_attn_qkvz_s) is None
        _is_rocm = hasattr(torch.version, "hip") and torch.version.hip is not None
        rocm_swizzle_enabled = (
            _is_rocm and hw_kernel_config is not None and hw_kernel_config.use_swizzleA
        )
        rocm_fused_layout_safe = not rocm_swizzle_enabled or can_fuse_swizzled_kn(
            qkvz_w, ba_w
        )
        self._qkvz_ba_fused = qkvz_is_bf16 and rocm_fused_layout_safe
        if qkvz_is_bf16 and rocm_swizzle_enabled and not rocm_fused_layout_safe:
            _warn_qkvz_ba_swizzle_fallback(tuple(qkvz_w.shape), tuple(ba_w.shape))

        if self._qkvz_ba_fused:
            self._qkvz_size = qkvz_w.shape[1]
            self._ba_size = ba_w.shape[1]
            if _is_rocm:
                # ROCm: cat in [N, K] space then .t() to preserve column-major
                # physical layout that hipb_mm / swizzle kernels expect.
                fused_w = torch.cat([qkvz_w.t(), ba_w.t()], dim=0).t()
            else:
                # CUDA: row-major contiguous buffer (cuBLAS compatible).
                K = qkvz_w.shape[0]
                fused_w = torch.empty(
                    K,
                    self._qkvz_size + self._ba_size,
                    dtype=qkvz_w.dtype,
                    device=qkvz_w.device,
                )
                fused_w[:, : self._qkvz_size].copy_(qkvz_w)
                fused_w[:, self._qkvz_size :].copy_(ba_w)
            weights[W.linear_attn_qkvz_w] = fused_w[:, : self._qkvz_size]
            weights[W.linear_attn_ba_w] = fused_w[:, self._qkvz_size :]
            del qkvz_w, ba_w
            self.in_proj_fused = self.linear_factory.create_linear(
                fused_w, None, None, quant_config, hw_kernel_config=hw_kernel_config
            )
            self.in_proj_qkvz = None
            self.in_proj_ba = None
        else:
            self.in_proj_qkvz = self.linear_factory.create_linear_from_weights(
                weights,
                W.linear_attn_qkvz_w,
                W.linear_attn_qkvz_s,
                None,
                quant_config,
                hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.linear_attn_qkvz_s2,
                input_scale_key=W.linear_attn_qkvz_i_s,
            )
            # BA stays BF16 when qkvz is quantized. Keep runtime dispatch paired
            # with the loader's shape-based layout decision: aligned TP-local
            # BA uses WithSwizzle; unaligned BA uses NoSwizzle.
            ba_hw_kernel_config = hw_kernel_config
            if rocm_swizzle_enabled and not should_swizzle_linear_attn_ba(ba_w):
                ba_hw_kernel_config = None
            self.in_proj_ba = self.linear_factory.create_linear_from_weights(
                weights,
                W.linear_attn_ba_w,
                None,
                None,
                quant_config,
                hw_kernel_config=ba_hw_kernel_config,
            )
            if hasattr(self.in_proj_ba, "enable_skinny_gemm"):
                self.in_proj_ba.enable_skinny_gemm()
            self.in_proj_fused = None

        self.prefill_gdn = Qwen3NextGatedDeltaNetPrefill(
            linear_attn_config, parallelism_config, weights
        )
        self.decode_gdn = Qwen3NextGatedDeltaNetDecode(
            linear_attn_config,
            parallelism_config,
            weights,
            max_verify_batch_size=max_verify_batch_size,
            max_verify_tokens=max_verify_tokens,
        )
        self.norm = RmsNormGated(
            weights[W.linear_attn_norm_w],
            eps=layernorm_eps,
            group_size=linear_attn_config.linear_value_head_dim,
            activation=norm_activation or "silu",
        )
        self.out_proj = self.linear_factory.create_linear_from_weights(
            weights,
            W.linear_attn_out_w,
            W.linear_attn_out_s,
            None,
            quant_config,
            hw_kernel_config=hw_kernel_config,
            weight_scale_2_key=W.linear_attn_out_s2,
            input_scale_key=W.linear_attn_out_i_s,
        )

    def _input_project(
        self,
        hidden_states: torch.Tensor,
        *,
        x_fp8: Optional[torch.Tensor] = None,
        x_scales: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the input projection and return (projected_qkvz, projected_ba).

        Hides the fusion vs 2-GEMM dispatch from callers (forward + tests).
        Both branches produce tensors with identical shape/semantics; the
        fused branch slices a single GEMM output, the fallback runs two.
        """
        if (
            x_fp8 is not None
            and x_scales is not None
            and not self._qkvz_ba_fused
            and self.in_proj_qkvz is not None
            and self.in_proj_ba is not None
        ):
            return (
                self.in_proj_qkvz.forward_quantized(x_fp8, x_scales),
                self.in_proj_ba(hidden_states),
            )
        if self._qkvz_ba_fused:
            fused = self.in_proj_fused(hidden_states)
            return fused[..., : self._qkvz_size], fused[..., self._qkvz_size :]
        return self.in_proj_qkvz(hidden_states), self.in_proj_ba(hidden_states)

    # mixed_qkvz, mixed_ba -> q, k, v, z, b, a
    def fix_query_key_value_ordering(
        self, mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        split_arg_list_qkvz = [
            self.head_k_dim * self.local_num_k_heads
            + self.head_k_dim * self.local_num_k_heads
            + self.head_v_dim * self.local_num_v_heads,
            self.head_v_dim * self.local_num_v_heads,
        ]

        mixed_qkv, z = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=1)
        b, a = torch.split(
            mixed_ba, [self.local_num_v_heads, self.local_num_v_heads], dim=1
        )
        # reshape to [token, v_head_num, v_head_dim]
        # b,a should be contiguous for fused_gdn_gating
        return mixed_qkv, z, b, a

    # TODO: extract shared conv1d/FLA/ssm-state logic with Qwen3NextGatedDeltaNetPrefill
    # to eliminate duplication
    def _forward_cp_prefill(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        attention_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        """CP prefill path: all-gather projected states, compute on full sequence,
        extract local zigzag tokens."""
        cp_info = attention_inputs.context_parallel_info

        packed = torch.cat([mixed_qkv, b, a], dim=-1)
        full_packed = all_gather(packed, group=Group.TP)

        padding_mask = cp_info.prefill_qkv_padding_mask
        restore_indices = cp_info.prefill_qkv_restore_indice
        unpad_restore = restore_indices[padding_mask == 1]
        full_packed = full_packed[unpad_restore]

        qkv_dim = mixed_qkv.shape[-1]
        b_dim = b.shape[-1]
        full_mixed_qkv = full_packed[:, :qkv_dim].contiguous()
        full_b = full_packed[:, qkv_dim : qkv_dim + b_dim].contiguous()
        full_a = full_packed[:, qkv_dim + b_dim :].contiguous()

        gdn = self.prefill_gdn
        full_cu = attn_meta.full_prefill_cu_seqlens
        full_conv_meta = attn_meta.full_prefill_conv1d_meta

        kv_cache_tensor: Optional[torch.Tensor] = None
        seq_size_per_block = 1
        if kv_cache is not None:
            kv_cache_tensor = kv_cache.kv_cache_base.reshape(
                kv_cache.kv_cache_base.shape[0], -1
            )
            seq_size_per_block = kv_cache.seq_size_per_block

        conv_states = (
            gdn._get_conv_states(kv_cache_tensor).transpose(1, 2)
            if kv_cache_tensor is not None
            else None
        )
        full_mixed_qkv = causal_conv1d_fn(
            x=full_mixed_qkv.transpose(0, 1),
            weight=gdn.conv_weights,
            bias=None,
            conv_states=conv_states,
            query_start_loc=full_cu,
            block_map=attention_inputs.kv_cache_kernel_block_id_device,
            seq_size_per_block=seq_size_per_block,
            prefix_lengths=attention_inputs.prefix_lengths_device,
            metadata=full_conv_meta,
        ).transpose(0, 1)

        g, beta = fused_gdn_gating(gdn.alog, full_a, full_b, gdn.dt_bias)
        ssm_states = (
            gdn._get_ssm_states(kv_cache_tensor)
            if kv_cache_tensor is not None
            else None
        )
        context_batch_size = attention_inputs.input_lengths.shape[0]
        initial_states: Optional[torch.Tensor] = None
        if ssm_states is not None:
            initial_states = torch.empty(
                context_batch_size,
                gdn.local_num_v_heads,
                gdn.head_v_dim,
                gdn.head_k_dim,
                device=full_mixed_qkv.device,
                dtype=gdn.ssm_state_dtype,
            )
            load_initial_state_from_block_map(
                attention_inputs.prefix_lengths_device,
                attention_inputs.kv_cache_kernel_block_id_device,
                ssm_states,
                initial_states,
                seq_size_per_block,
            )

        if full_mixed_qkv.shape[0] >= 2048 and gdn.head_k_dim == gdn.head_v_dim:
            query, key, value = scatter_qkv(
                full_mixed_qkv,
                gdn.local_num_k_heads,
                gdn.local_num_v_heads,
                gdn.head_k_dim,
                gdn.head_v_dim,
            )
        else:
            query, key, value = torch.split(
                full_mixed_qkv,
                [
                    gdn.local_num_k_heads * gdn.head_k_dim,
                    gdn.local_num_k_heads * gdn.head_k_dim,
                    gdn.local_num_v_heads * gdn.head_v_dim,
                ],
                dim=-1,
            )
            query = query.view(1, -1, gdn.local_num_k_heads, gdn.head_k_dim)
            key = key.view(1, -1, gdn.local_num_k_heads, gdn.head_k_dim)
            value = value.view(1, -1, gdn.local_num_v_heads, gdn.head_v_dim)

        use_flydsl_chunk_gdn = (
            is_flydsl_chunk_gdn_enabled()
            and is_flydsl_chunk_gdn_shape_supported(query, key, value, beta)
        )
        use_cuda_cache_store_gdn = (
            torch.version.hip is None and not use_flydsl_chunk_gdn
        )
        if use_flydsl_chunk_gdn:
            need_final_state = ssm_states is None
            attn_out, final_state = chunk_gated_delta_rule_flydsl_with_cache_store(
                query,
                key,
                value,
                g,
                beta,
                prefix_lengths=(
                    attention_inputs.prefix_lengths_device
                    if ssm_states is not None
                    else None
                ),
                block_map=(
                    attention_inputs.kv_cache_kernel_block_id_device
                    if ssm_states is not None
                    else None
                ),
                ssm_states=ssm_states,
                seq_size_per_block=(
                    seq_size_per_block if ssm_states is not None else None
                ),
                initial_state=initial_states,
                output_final_state=need_final_state,
                cu_seqlens=full_cu,
                use_qk_l2norm_in_kernel=True,
            )
        elif use_cuda_cache_store_gdn:
            need_final_state = ssm_states is None
            attn_out, final_state = chunk_gated_delta_rule_cuda_with_cache_store(
                query,
                key,
                value,
                g,
                beta,
                prefix_lengths=(
                    attention_inputs.prefix_lengths_device
                    if ssm_states is not None
                    else None
                ),
                block_map=(
                    attention_inputs.kv_cache_kernel_block_id_device
                    if ssm_states is not None
                    else None
                ),
                ssm_states=ssm_states,
                seq_size_per_block=(
                    seq_size_per_block if ssm_states is not None else None
                ),
                initial_state=initial_states,
                output_final_state=need_final_state,
                cu_seqlens=full_cu,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            attn_out, h, final_state = chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                initial_state=initial_states,
                output_final_state=True,
                cu_seqlens=full_cu,
                use_qk_l2norm_in_kernel=True,
                state_dtype=_select_chunk_state_dtype(query, ssm_states),
            )

        if (
            ssm_states is not None
            and not use_flydsl_chunk_gdn
            and not use_cuda_cache_store_gdn
        ):
            store_ssm_state_to_block_map(
                h,
                final_state,
                attention_inputs.prefix_lengths_device,
                full_cu,
                attention_inputs.kv_cache_kernel_block_id_device,
                ssm_states,
                seq_size_per_block,
                chunk_size=64,
            )

        _maybe_write_cp_cache_store(attention_inputs, kv_cache, attn_meta)

        full_attn_out = attn_out.squeeze_(0)

        n_local = z.shape[0]
        local_attn_out = torch.zeros(
            n_local,
            *full_attn_out.shape[1:],
            device=full_attn_out.device,
            dtype=full_attn_out.dtype,
        )
        valid_mask = attn_meta.cp_local_valid_mask
        local_attn_out[valid_mask] = full_attn_out[attn_meta.cp_local_extract_indices]

        return self._output_project(local_attn_out, z)

    def _output_project(self, attn_output, gate):
        value = attn_output.reshape(-1, self.local_num_v_heads * self.head_v_dim)
        project = getattr(self.norm, "forward_project", None)
        if callable(project):
            return project(value, gate, self.out_proj)
        return self.out_proj(self.norm(value, gate))

    def _qkvz_supports_quantized(self, method_name: str, m: int, k: int) -> bool:
        qkvz_supports = getattr(self.in_proj_qkvz, method_name, None)
        return bool(
            m > 0
            and not self._qkvz_ba_fused
            and self.in_proj_qkvz is not None
            and self.in_proj_ba is not None
            and callable(qkvz_supports)
            and qkvz_supports(m, k)
        )

    def can_use_replicated_ba_weight(self) -> bool:
        if self._qkvz_ba_fused or self.in_proj_ba is None:
            return False
        if getattr(self.in_proj_ba, "bias", None) is not None:
            return False
        weight = getattr(self.in_proj_ba, "weight", None)
        return bool(
            isinstance(weight, torch.Tensor)
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and weight.shape[0] == 2 * self.local_num_v_heads
        )

    def get_replicated_ba_weight(self) -> torch.Tensor:
        cached = getattr(self, "_w_ba_full", None)
        if cached is not None:
            return cached
        w_local = self.in_proj_ba.weight.contiguous()
        tp_size = self.parallelism_config.get_attn_tp_size()
        if tp_size <= 1:
            self._w_ba_full = w_local
            return w_local
        import torch.distributed as dist

        from rtp_llm.models_py.distributed.nvlink_fused_ar import _resolve_tp_group

        tp_group = _resolve_tp_group()
        ws = dist.get_world_size(tp_group)
        if ws <= 1:
            self._w_ba_full = w_local
            return w_local
        w_full = torch.empty(
            (ws * w_local.shape[0], w_local.shape[1]),
            dtype=w_local.dtype,
            device=w_local.device,
        )
        dist.all_gather_into_tensor(w_full, w_local, group=tp_group)
        self._w_ba_full = w_full
        return w_full

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return self._qkvz_supports_quantized("supports_forward_quantized_ue8m0", m, k)

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return self._qkvz_supports_quantized("supports_forward_quantized_fp32", m, k)

    def supports_forward_quantized_nvfp4(self, m: int, k: int) -> bool:
        return self._qkvz_supports_quantized("supports_forward_quantized_nvfp4", m, k)

    @property
    def nvfp4_input_global_scale(self) -> Optional[torch.Tensor]:
        if self.in_proj_qkvz is None:
            return None
        return getattr(self.in_proj_qkvz, "input_scale_inv", None)

    @property
    def needs_quantized_bf16_input_nvfp4(self) -> bool:
        return not self._qkvz_ba_fused

    def _validate_forward_inputs(
        self,
        attention_inputs: Optional[PyAttentionInputs],
        attn_meta: Qwen3NextMetadata,
    ) -> None:
        assert attention_inputs is not None, "attention_inputs is required"
        assert (
            attention_inputs.is_target_verify
            or not attention_inputs.is_prefill
            or attn_meta.get_prefill_conv1d_meta() is not None
            or attn_meta.is_cp_linear_attn
        ), "prefill_conv1d_meta is required for prefill"

    def _try_forward_fused_decode_norm_quant(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        attention_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata,
    ) -> Optional[torch.Tensor]:
        if torch.version.hip is not None:
            return None
        op = _get_gdn_fused_recurrent_norm_quant_op()
        if op is None or kv_cache is None or kv_cache.kv_cache_base is None:
            return None
        if kv_cache.seq_size_per_block <= 0:
            return None
        if not isinstance(self, Qwen3NextGatedDeltaNet):
            return None
        decode_gdn = getattr(self, "decode_gdn", None)
        if type(decode_gdn) is not Qwen3NextGatedDeltaNetDecode:
            return None
        if not _module_has_no_hooks_or_overrides(
            self, ("_forward_from_projected", "_output_project")
        ):
            return None
        if not _module_has_no_hooks_or_overrides(
            decode_gdn,
            (
                "forward",
                "_conv1d",
                "_fla",
                "_get_ssm_states",
                "_get_conv_states",
                "_get_fla_block_map",
                "_can_use_deferred_gdn_commit",
                "_ensure_deferred_stash",
                "_is_target_verify",
                "_get_bs_from_attenion_input",
            ),
        ):
            return None
        if decode_gdn.head_k_dim != 128 or decode_gdn.head_v_dim != 128:
            return None
        num_k_heads = decode_gdn.local_num_k_heads
        num_v_heads = decode_gdn.local_num_v_heads
        if (
            num_k_heads <= 0
            or num_v_heads < num_k_heads
            or num_v_heads % num_k_heads != 0
            or self.local_num_v_heads != num_v_heads
            or self.head_v_dim != 128
        ):
            return None

        is_target_verify = decode_gdn._is_target_verify(attention_inputs, attn_meta)
        if is_target_verify and getattr(kv_cache, "linear_replay", None) is not None:
            return None
        batch, seq = decode_gdn._get_bs_from_attenion_input(
            mixed_qkv, attention_inputs, is_target_verify
        )
        total_heads = batch * num_v_heads
        if seq == 1:
            if not (1 <= batch <= 8 and total_heads <= 384):
                return None
        elif 2 <= seq <= 8:
            min_verify_heads = _GDN_VERIFY_MIN_HEADS if is_sm90() else 64
            if not (batch <= 32 and total_heads >= min_verify_heads):
                return None
        else:
            return None

        dev = mixed_qkv.device
        out_k = num_v_heads * 128
        m = batch * seq
        if (
            not mixed_qkv.is_cuda
            or mixed_qkv.dtype not in (torch.bfloat16, torch.float16)
            or mixed_qkv.ndim != 2
            or mixed_qkv.shape != (m, (2 * num_k_heads + num_v_heads) * 128)
            or mixed_qkv.stride(-1) != 1
            or mixed_qkv.requires_grad
        ):
            return None
        if (
            not z.is_cuda
            or z.device != dev
            or z.dtype != mixed_qkv.dtype
            or z.ndim != 2
            or z.shape != (m, out_k)
            or z.stride(1) != 1
            or z.requires_grad
        ):
            return None
        supported_scalar_dtypes = (torch.bfloat16, torch.float16, torch.float32)
        for gt in (a, b):
            if (
                not gt.is_cuda
                or gt.device != dev
                or gt.dtype not in supported_scalar_dtypes
                or gt.stride(-1) != 1
                or gt.requires_grad
            ):
                return None
            if gt.ndim == 2:
                if gt.shape != (m, num_v_heads):
                    return None
            elif gt.ndim == 3:
                if gt.shape != (batch, seq, num_v_heads):
                    return None
            else:
                return None

        alog = decode_gdn.alog
        dt_bias = decode_gdn.dt_bias
        if (
            not alog.is_cuda
            or alog.device != dev
            or alog.dtype not in supported_scalar_dtypes
            or alog.ndim != 1
            or alog.shape != (num_v_heads,)
            or alog.stride(0) != 1
            or not dt_bias.is_cuda
            or dt_bias.device != dev
            or dt_bias.dtype not in supported_scalar_dtypes
            or dt_bias.ndim != 1
            or dt_bias.shape != (num_v_heads,)
            or dt_bias.stride(0) != 1
        ):
            return None

        kv_cache_tensor = kv_cache.kv_cache_base.reshape(
            kv_cache.kv_cache_base.shape[0], -1
        )
        ssm_states = decode_gdn._get_ssm_states(kv_cache_tensor)
        if (
            not ssm_states.is_cuda
            or ssm_states.device != dev
            or ssm_states.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or ssm_states.ndim != 4
            or ssm_states.shape[1:] != (num_v_heads, 128, 128)
            or ssm_states.stride(3) != 1
            or ssm_states.stride(2) != 128
            or ssm_states.stride(1) != 128 * 128
        ):
            return None

        block_map = decode_gdn._get_fla_block_map(attention_inputs)
        seq_lens = attention_inputs.sequence_lengths_plus_1_device
        if (
            block_map is None
            or not block_map.is_cuda
            or block_map.device != dev
            or block_map.dtype != torch.int32
            or block_map.ndim != 2
            or block_map.shape[0] < batch
            or block_map.shape[1] < 1
            or block_map.stride(1) != 1
            or seq_lens is None
            or not seq_lens.is_cuda
            or seq_lens.device != dev
            or seq_lens.dtype != torch.int32
            or seq_lens.ndim != 1
            or seq_lens.shape[0] < batch
            or seq_lens.stride(0) != 1
        ):
            return None

        norm_resolved = _resolve_gdn_fused_norm_and_consumer(
            self.norm, self.out_proj, m, out_k, mixed_qkv.dtype, dev
        )
        if norm_resolved is None:
            return None
        norm_w, norm_eps, is_sigmoid, fp8_consumer = norm_resolved

        defer_commit = decode_gdn._can_use_deferred_gdn_commit(
            is_target_verify, kv_cache_tensor, batch, seq
        )
        stash_k = stash_v = stash_exp_g = stash_beta = None
        if defer_commit:
            _, stash_k, stash_v, stash_exp_g, stash_beta = (
                decode_gdn._ensure_deferred_stash(
                    kv_cache_tensor, batch, seq, mixed_qkv.dtype
                )
            )

        conv_out = decode_gdn._conv1d(
            mixed_qkv,
            kv_cache_tensor,
            kv_cache.seq_size_per_block,
            attention_inputs,
            is_target_verify,
        )
        if conv_out.stride(-1) != 1:
            conv_out = conv_out.contiguous()
        qkv_4d = conv_out.reshape(batch, seq, 2 * num_k_heads + num_v_heads, 128)
        q, k, v = torch.split(
            qkv_4d, [num_k_heads, num_k_heads, num_v_heads], dim=2
        )
        scale_is_fp32 = bool(
            fp8_consumer is not None
            and getattr(fp8_consumer, "scale_ue8m0", None) is False
        )
        op_kwargs: Dict[str, Any] = dict(
            scale=0.0,
            norm_eps=norm_eps,
            is_sigmoid=is_sigmoid,
            output_ue8m0=(fp8_consumer is not None and not scale_is_fp32),
            use_qk_l2norm=True,
            defer_state_commit=defer_commit,
            stash_k=stash_k,
            stash_v=stash_v,
            stash_exp_g=stash_exp_g,
            stash_beta=stash_beta,
        )
        if scale_is_fp32:
            op_kwargs["output_fp32_scale"] = True
        if is_sm90():
            op_kwargs["sm90_split_occupancy"] = True
        y_fp8, y_scales, y_out = op(
            q,
            k,
            v,
            z,
            a,
            b,
            alog,
            dt_bias,
            ssm_states,
            block_map,
            seq_lens,
            norm_w,
            kv_cache.seq_size_per_block,
            **op_kwargs,
        )
        if fp8_consumer is not None:
            return fp8_consumer.forward_quantized(y_fp8, y_scales)
        return self.out_proj(y_out)

    def _forward_from_projected(
        self,
        projected_states_qkvz: torch.Tensor,
        projected_states_ba: torch.Tensor,
        attention_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        mixed_qkv, z, b, a = self.fix_query_key_value_ordering(
            projected_states_qkvz, projected_states_ba
        )
        if attention_inputs.is_prefill and not attn_meta.is_target_verify:
            if attn_meta.is_cp_linear_attn:
                return self._forward_cp_prefill(
                    mixed_qkv, z, b, a, attention_inputs, kv_cache, attn_meta
                )
            attn_output = self.prefill_gdn(
                mixed_qkv, b, a, attention_inputs, kv_cache, attn_meta
            )
            attn_output = self._output_project(attn_output, z)
        else:
            fused_out = self._try_forward_fused_decode_norm_quant(
                mixed_qkv, z, b, a, attention_inputs, kv_cache, attn_meta
            )
            if fused_out is not None:
                attn_output = fused_out
            else:
                attn_output = self.decode_gdn(
                    mixed_qkv,
                    b,
                    a,
                    attention_inputs,
                    kv_cache,
                    attn_meta,
                )
                attn_output = self._output_project(attn_output, z)
        if not skip_allreduce and self.parallelism_config.get_attn_tp_size() > 1:
            reduce_output = getattr(self, "tp_all_reduce", all_reduce)
            attn_output = reduce_output(attn_output, group=Group.TP)
        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs],
        attn_meta: Qwen3NextMetadata,
        skip_allreduce: bool = False,
        *,
        x_fp8: Optional[torch.Tensor] = None,
        x_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_forward_inputs(attention_inputs, attn_meta)
        projected_states_qkvz, projected_states_ba = self._input_project(
            hidden_states, x_fp8=x_fp8, x_scales=x_scales
        )
        return self._forward_from_projected(
            projected_states_qkvz,
            projected_states_ba,
            attention_inputs,
            kv_cache,
            attn_meta,
            skip_allreduce=skip_allreduce,
        )

    def forward_quantized_input(
        self,
        x_fp8: torch.Tensor,
        x_scales: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        x_bf16: Optional[torch.Tensor] = None,
        skip_allreduce: bool = False,
        precomputed_ba: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_forward_inputs(attention_inputs, attn_meta)
        if precomputed_ba is not None:
            assert (
                not self._qkvz_ba_fused and self.in_proj_qkvz is not None
            ), "precomputed_ba requires separate in_proj_qkvz"
            projected_states_qkvz = self.in_proj_qkvz.forward_quantized(
                x_fp8, x_scales
            )
            projected_states_ba = precomputed_ba
        else:
            assert x_bf16 is not None, "x_bf16 is required"
            projected_states_qkvz, projected_states_ba = self._input_project(
                x_bf16, x_fp8=x_fp8, x_scales=x_scales
            )
        return self._forward_from_projected(
            projected_states_qkvz,
            projected_states_ba,
            attention_inputs,
            kv_cache,
            attn_meta,
            skip_allreduce=skip_allreduce,
        )


class Qwen3NextDecoderLayer(nn.Module):
    _linear_factory = LinearFactory
    _moe_layer_cls = GenericMoeLayer

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layer_idx: int,
        moe_config,
        max_generate_batch_size: int = 0,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.hybrid_attention_config.hybrid_attention_types[
            layer_idx
        ]
        attention_quant_config = self._attention_quant_config(config, weights)
        if self.layer_type == HybridAttentionType.LINEAR:
            self.self_attn = Qwen3NextGatedDeltaNet(
                config.linear_attention_config,
                parallelism_config,
                weights,
                config.layernorm_eps,
                attention_quant_config,
                hw_kernel_config=hw_kernel_config,
                linear_factory=self._linear_factory,
                # Qwen4-Exp gates this norm with `output_gate_type` (sigmoid);
                # Qwen3-Next checkpoints leave it unset and keep silu.
                norm_activation=getattr(config, "linear_attn_norm_activation", None),
                max_verify_batch_size=max(int(max_generate_batch_size), 0),
                max_verify_tokens=(
                    int(getattr(config, "gen_num_per_cycle", 0)) + 1
                    if int(getattr(config, "gen_num_per_cycle", 0)) > 0
                    else 0
                ),
            )
        else:
            self.self_attn = self._build_full_attention(
                config,
                parallelism_config,
                weights,
                attention_quant_config,
                hw_kernel_config,
            )

        if config.moe_style in (1, 2):
            self.mlp = self._moe_layer_cls(
                config,
                parallelism_config,
                weights,
                moe_config,
                max_generate_batch_size,
                enable_cuda_graph,
                hw_kernel_config=hw_kernel_config,
                linear_factory=self._linear_factory,
            )
        elif config.moe_style == 0:
            from rtp_llm.models_py.modules.hybrid.dense_mlp import (
                hydrate_nvfp4_hadamard_config,
            )

            hydrate_nvfp4_hadamard_config(
                config.quant_config, getattr(config, "ckpt_path", None)
            )
            self.mlp = DenseMLP(
                config.activation_type,
                parallelism_config,
                weights,
                config.quant_config,
                hw_kernel_config=hw_kernel_config,
                linear_factory=self._linear_factory,
            )

        from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled

        self._fuse_kernels_enabled = fuse_kernels_enabled(hw_kernel_config)
        self._attn_tp_size = parallelism_config.get_attn_tp_size()
        self._ffn_tp_size = parallelism_config.get_ffn_tp_size()
        self._build_residual_modules(config, weights)

    def _attention_quant_config(self, config, weights):
        return config.quant_config

    def _build_full_attention(
        self,
        config,
        parallelism_config,
        weights,
        attention_quant_config,
        hw_kernel_config,
    ):
        return Qwen3NextAttention(
            config.getAttentionConfigs(parallelism_config.get_attn_tp_size()),
            parallelism_config,
            weights,
            config.layernorm_eps,
            attention_quant_config,
            hw_kernel_config=hw_kernel_config,
            linear_factory=self._linear_factory,
        )

    def _build_residual_modules(
        self, config: ModelConfig, weights: Dict[str, torch.Tensor]
    ) -> None:
        self.input_layernorm = RMSResNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        post_norm_kwargs: Dict[str, Any] = {"eps": config.layernorm_eps}
        if bool(getattr(self.mlp, "nvfp4_hadamard_16", False)):
            post_norm_kwargs["hadamard_16"] = True
        self.post_attention_layernorm = RMSResNorm(
            weights[W.post_ln_gamma],
            **post_norm_kwargs,
        )

    @staticmethod
    def _forward_with_fused_resnorm_quant(
        norm: nn.Module,
        consumer: nn.Module,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        quant_call,
        fallback_call,
        enable_fusion: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        consumer_quant = getattr(consumer, "forward_quantized_input", None)
        if enable_fusion and callable(consumer_quant) and hidden_states.ndim == 2:
            m, k = hidden_states.shape
            q_out = None
            needs_bf16 = False

            norm_nvfp4 = getattr(norm, "forward_quantized_nvfp4", None)
            supports_nvfp4 = getattr(consumer, "supports_forward_quantized_nvfp4", None)
            nvfp4_scale = getattr(consumer, "nvfp4_input_global_scale", None)
            if (
                callable(norm_nvfp4)
                and callable(supports_nvfp4)
                and nvfp4_scale is not None
                and supports_nvfp4(m, k)
            ):
                needs_bf16 = bool(
                    getattr(consumer, "needs_quantized_bf16_input_nvfp4", False)
                )
                if getattr(consumer, "nvfp4_hadamard_16", False):
                    q_out = norm_nvfp4(
                        hidden_states,
                        nvfp4_scale,
                        residual,
                        return_bf16=needs_bf16,
                        hadamard_16=True,
                    )
                else:
                    q_out = norm_nvfp4(
                        hidden_states, nvfp4_scale, residual, return_bf16=needs_bf16
                    )

            if q_out is None:
                norm_quant = getattr(norm, "forward_quantized_ue8m0", None)
                supports_ue8m0 = getattr(
                    consumer, "supports_forward_quantized_ue8m0", None
                )
                if (
                    callable(norm_quant)
                    and callable(supports_ue8m0)
                    and supports_ue8m0(m, k)
                ):
                    needs_bf16 = bool(
                        getattr(consumer, "needs_quantized_bf16_input", False)
                    )
                    q_out = norm_quant(hidden_states, residual, return_bf16=needs_bf16)

            if q_out is None and _has_sm90_cuda_resnorm_fp32_quant():
                norm_quant_fp32 = getattr(norm, "forward_quantized_fp32", None)
                supports_fp32 = getattr(
                    consumer, "supports_forward_quantized_fp32", None
                )
                if (
                    callable(norm_quant_fp32)
                    and callable(supports_fp32)
                    and supports_fp32(m, k)
                ):
                    needs_bf16 = bool(
                        getattr(consumer, "needs_quantized_bf16_input", False)
                    )
                    q_out = norm_quant_fp32(
                        hidden_states, residual, return_bf16=needs_bf16
                    )

            if q_out is not None:
                if needs_bf16:
                    x_q, x_scales, x_bf16, residual = q_out
                    return quant_call(x_q, x_scales, x_bf16), residual
                x_q, x_scales, residual = q_out
                return quant_call(x_q, x_scales), residual
        hidden_states, residual = norm(hidden_states, residual)
        return fallback_call(hidden_states), residual

    @staticmethod
    def _consumer_uses_norm_quant(
        consumer: Optional[nn.Module], m: int, k: int, enable_fusion: bool
    ) -> bool:
        if not enable_fusion or consumer is None:
            return False
        if not callable(getattr(consumer, "forward_quantized_input", None)):
            return False
        supports_nvfp4 = getattr(consumer, "supports_forward_quantized_nvfp4", None)
        nvfp4_scale = getattr(consumer, "nvfp4_input_global_scale", None)
        if callable(supports_nvfp4) and nvfp4_scale is not None and supports_nvfp4(m, k):
            return True
        supports_ue8m0 = getattr(consumer, "supports_forward_quantized_ue8m0", None)
        return bool(callable(supports_ue8m0) and supports_ue8m0(m, k))

    @staticmethod
    def _consumer_prefers_fp32_norm_quant(
        norm: Optional[nn.Module],
        consumer: Optional[nn.Module],
        m: int,
        k: int,
        enable_fusion: bool,
    ) -> bool:
        """Return True when SM90 FP32 fused resnorm+quant should win over deferred AR."""
        if (
            not enable_fusion
            or consumer is None
            or not _has_sm90_cuda_resnorm_fp32_quant()
            or not callable(getattr(consumer, "forward_quantized_input", None))
        ):
            return False
        norm_quant_fp32 = getattr(norm, "forward_quantized_fp32", None)
        supports_fp32 = getattr(consumer, "supports_forward_quantized_fp32", None)
        if not (callable(norm_quant_fp32) and callable(supports_fp32)):
            return False
        return bool(supports_fp32(m, k))

    @staticmethod
    def _nvlink_quant_plan(
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm: Optional[nn.Module],
        consumer: Optional[nn.Module],
        tp_size: int,
        enable_fusion: bool,
    ) -> Optional[dict[str, Any]]:
        from rtp_llm.models_py.distributed.nvlink_fused_ar import (
            prefill_sp_nccl_enabled,
            probe_prefill_sp_nccl,
        )

        if prefill_sp_nccl_enabled(hidden_states.device):
            sp_plan = probe_prefill_sp_nccl(
                hidden_states, residual, norm, consumer, tp_size, enable_fusion
            )
            if sp_plan is not None:
                return sp_plan
        from rtp_llm.models_py.distributed.lamport_fused_ar_quant import (
            lamport_fused_ar_norm_quant_enabled,
            probe_lamport_fused_ar_quant,
        )

        if lamport_fused_ar_norm_quant_enabled(hidden_states.device):
            return probe_lamport_fused_ar_quant(
                hidden_states, residual, norm, consumer, tp_size, enable_fusion
            )
        return None

    @staticmethod
    def _try_forward_nvlink_fused_ar_quant(
        norm: RMSResNorm,
        consumer: nn.Module,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        quant_call: Any,
        tp_size: int,
        enable_fusion: bool,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        plan = Qwen3NextDecoderLayer._nvlink_quant_plan(
            hidden_states, residual, norm, consumer, tp_size, enable_fusion
        )
        if plan is None:
            return None
        if plan["mode"] == "sp_nccl":
            from rtp_llm.models_py.distributed.nvlink_fused_ar import (
                run_prefill_sp_nccl,
            )

            x_q, x_scales, ba_local, residual_out = run_prefill_sp_nccl(
                hidden_states,
                residual,
                norm.weight.data,
                norm.variance_epsilon,
                plan,
                consumer=consumer,
            )
            if plan["needs_bf16"]:
                return quant_call(x_q, x_scales, precomputed_ba=ba_local), residual_out
            return quant_call(x_q, x_scales), residual_out
        from rtp_llm.models_py.distributed.lamport_fused_ar_quant import (
            run_lamport_fused_ar_norm_quant,
        )

        x_q, x_scales, x_bf16, residual_out = run_lamport_fused_ar_norm_quant(
            hidden_states, residual, norm.weight.data, norm.variance_epsilon, plan
        )
        if plan["needs_bf16"]:
            return quant_call(x_q, x_scales, x_bf16), residual_out
        return quant_call(x_q, x_scales), residual_out

    @staticmethod
    def can_defer_norm_allreduce(
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm: Optional[nn.Module],
        consumer: Optional[nn.Module],
        tp_size: int,
        enable_fusion: bool,
    ) -> bool:
        if (
            tp_size <= 1
            or hidden_states.ndim != 2
            or torch.version.hip is not None
            or not isinstance(norm, RMSResNorm)
        ):
            return False
        if consumer is not None:
            if (
                Qwen3NextDecoderLayer._nvlink_quant_plan(
                    hidden_states, residual, norm, consumer, tp_size, enable_fusion
                )
                is not None
            ):
                return True
        if residual is not None and residual.shape[0] != hidden_states.shape[0]:
            return False
        if Qwen3NextDecoderLayer._consumer_uses_norm_quant(
            consumer, hidden_states.shape[0], hidden_states.shape[1], enable_fusion
        ):
            return False
        if Qwen3NextDecoderLayer._consumer_prefers_fp32_norm_quant(
            norm, consumer, hidden_states.shape[0], hidden_states.shape[1], enable_fusion
        ):
            return False
        # Layer 0 enters with residual=None before input_layernorm allocates it;
        # after input_layernorm runs, residual matches hidden_states shape/dtype.
        probe_res = residual if residual is not None else hidden_states
        return can_all_reduce_residual_rmsnorm(
            hidden_states, probe_res, norm.weight.data, Group.TP
        )

    @staticmethod
    def apply_norm_or_fused_ar(
        norm: RMSResNorm,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        pending_allreduce: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is not None and residual.shape[0] != hidden_states.shape[0]:
            from rtp_llm.models_py.distributed.nvlink_fused_ar import (
                maybe_materialize_sharded_residual,
            )

            residual = maybe_materialize_sharded_residual(
                residual, hidden_states.shape[0]
            )
        if pending_allreduce and residual is not None:
            return all_reduce_residual_rmsnorm(
                hidden_states,
                residual,
                norm.weight.data,
                rms_eps=norm.variance_epsilon,
                group=Group.TP,
            )
        return norm(hidden_states, residual)

    @staticmethod
    def can_defer_layer_mlp_allreduce(
        decoder_layer: nn.Module,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        next_norm: Optional[nn.Module],
        next_consumer: Optional[nn.Module],
        *,
        capture_enabled: bool = False,
        is_aux_captured: bool = False,
    ) -> bool:
        if (
            capture_enabled
            or is_aux_captured
            or not isinstance(decoder_layer, Qwen3NextDecoderLayer)
        ):
            return False
        attn_tp = getattr(decoder_layer, "_attn_tp_size", 1)
        ffn_tp = getattr(decoder_layer, "_ffn_tp_size", 1)
        if ffn_tp <= 1 or ffn_tp != attn_tp or not isinstance(decoder_layer.mlp, DenseMLP):
            return False
        enable_fusion = getattr(decoder_layer, "_fuse_kernels_enabled", True)
        return Qwen3NextDecoderLayer.can_defer_norm_allreduce(
            hidden_states,
            residual,
            next_norm,
            next_consumer,
            ffn_tp,
            enable_fusion,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        fmha_impl: Optional[FMHAImplBase] = None,
        kv_cache: Optional[LayerKVCache] = None,
        attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        pending_allreduce: bool = False,
        defer_mlp_allreduce: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enable_fusion = getattr(self, "_fuse_kernels_enabled", True)
        attn_tp_size = getattr(self, "_attn_tp_size", 1)
        defer_attn_types = tuple(
            t
            for t in (CausalAttention, Qwen3NextAttention, Qwen3NextGatedDeltaNet)
            if isinstance(t, type)
        )
        skip_attn_ar = (
            isinstance(self.self_attn, defer_attn_types)
            and self.can_defer_norm_allreduce(
                hidden_states,
                residual,
                self.post_attention_layernorm,
                self.mlp,
                attn_tp_size,
                enable_fusion,
            )
        )
        attn_ar_kwargs = {"skip_allreduce": True} if skip_attn_ar else {}
        if pending_allreduce:
            fused_attn_out = self._try_forward_nvlink_fused_ar_quant(
                self.input_layernorm,
                self.self_attn,
                hidden_states,
                residual,
                lambda x_fp8, x_scales, *extra, precomputed_ba=None: self.self_attn.forward_quantized_input(
                    x_fp8=x_fp8,
                    x_scales=x_scales,
                    fmha_impl=fmha_impl,
                    kv_cache=kv_cache,
                    attention_inputs=attention_inputs,
                    attn_meta=attn_meta,
                    **({"x_bf16": extra[0]} if extra else {}),
                    **(
                        {"precomputed_ba": precomputed_ba}
                        if precomputed_ba is not None
                        else {}
                    ),
                    **attn_ar_kwargs,
                ),
                tp_size=attn_tp_size,
                enable_fusion=enable_fusion,
            )
            if fused_attn_out is not None:
                hidden_states, residual = fused_attn_out
            else:
                hidden_states, residual = self.apply_norm_or_fused_ar(
                    self.input_layernorm, hidden_states, residual, True
                )
                hidden_states = self.self_attn(
                    hidden_states=hidden_states,
                    fmha_impl=fmha_impl,
                    kv_cache=kv_cache,
                    attention_inputs=attention_inputs,
                    attn_meta=attn_meta,
                    **attn_ar_kwargs,
                )
        else:
            if residual is not None and residual.shape[0] != hidden_states.shape[0]:
                from rtp_llm.models_py.distributed.nvlink_fused_ar import (
                    maybe_materialize_sharded_residual,
                )

                residual = maybe_materialize_sharded_residual(
                    residual, hidden_states.shape[0]
                )
            hidden_states, residual = self._forward_with_fused_resnorm_quant(
                self.input_layernorm,
                self.self_attn,
                hidden_states,
                residual,
                lambda x_fp8, x_scales, *extra: self.self_attn.forward_quantized_input(
                    x_fp8=x_fp8,
                    x_scales=x_scales,
                    fmha_impl=fmha_impl,
                    kv_cache=kv_cache,
                    attention_inputs=attention_inputs,
                    attn_meta=attn_meta,
                    **({"x_bf16": extra[0]} if extra else {}),
                    **attn_ar_kwargs,
                ),
                lambda h: self.self_attn(
                    hidden_states=h,
                    fmha_impl=fmha_impl,
                    kv_cache=kv_cache,
                    attention_inputs=attention_inputs,
                    attn_meta=attn_meta,
                    **attn_ar_kwargs,
                ),
                enable_fusion=enable_fusion,
            )

        skip_mlp_ar = bool(defer_mlp_allreduce)
        ffn_tp_size = getattr(self, "_ffn_tp_size", 1)
        mlp_ar_kwargs = {"skip_allreduce": True} if skip_mlp_ar else {}
        if skip_attn_ar:
            fused_mlp_out = self._try_forward_nvlink_fused_ar_quant(
                self.post_attention_layernorm,
                self.mlp,
                hidden_states,
                residual,
                lambda x_fp8, x_scales, *extra: self.mlp.forward_quantized_input(
                    x_fp8, x_scales, **mlp_ar_kwargs
                ),
                tp_size=ffn_tp_size,
                enable_fusion=enable_fusion,
            )
            if fused_mlp_out is not None:
                hidden_states, residual = fused_mlp_out
            else:
                hidden_states, residual = self.apply_norm_or_fused_ar(
                    self.post_attention_layernorm, hidden_states, residual, True
                )
                hidden_states = self.mlp(hidden_states, **mlp_ar_kwargs)
        else:
            if residual is not None and residual.shape[0] != hidden_states.shape[0]:
                from rtp_llm.models_py.distributed.nvlink_fused_ar import (
                    maybe_materialize_sharded_residual,
                )

                residual = maybe_materialize_sharded_residual(
                    residual, hidden_states.shape[0]
                )
            hidden_states, residual = self._forward_with_fused_resnorm_quant(
                self.post_attention_layernorm,
                self.mlp,
                hidden_states,
                residual,
                lambda x_fp8, x_scales: self.mlp.forward_quantized_input(
                    x_fp8, x_scales, **mlp_ar_kwargs
                ),
                lambda h: self.mlp(h, **mlp_ar_kwargs),
                enable_fusion=enable_fusion,
            )
        return hidden_states, residual


class Qwen3NextModel(CpMtpHiddenHandoff, GptModelBase):
    _decoder_layer_cls = Qwen3NextDecoderLayer

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        layer_ids = self.layer_ids()
        self.embed_tokens = (
            Embedding(
                model_config, parallelism_config, weights.get_global_weight(W.embedding)
            )
            if 0 in layer_ids
            else None
        )
        # Get enable_cuda_graph from py_hw_kernel_config
        enable_cuda_graph = (
            py_hw_kernel_config.enable_cuda_graph
            if py_hw_kernel_config is not None
            else False
        )
        self.layers = nn.ModuleList(
            [
                self._decoder_layer_cls(
                    model_config,
                    parallelism_config,
                    weights.weights[idx],
                    idx,
                    moe_config,
                    max_generate_batch_size,
                    enable_cuda_graph,
                    hw_kernel_config=py_hw_kernel_config,
                )
                for idx in layer_ids
            ]
        )
        self._build_output_head(model_config, weights)

    def _build_output_head(
        self, model_config: ModelConfig, weights: ModelWeights
    ) -> None:
        self.norm = (
            RMSResNorm(
                weights.get_global_weight(W.final_ln_gamma),
                eps=model_config.layernorm_eps,
            )
            if self.layer_num - 1 in self.layer_ids()
            else None
        )
        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        return hidden_states if residual is None else hidden_states + residual

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        # Forward owns final normalization, independently of capture.
        return hidden_states

    def forward_final_norm_quantized_ue8m0(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        return_bf16: bool = True,
    ) -> Optional[tuple[torch.Tensor, ...]]:
        """Run final RMSResNorm fused with UE8M0 quantization on 128-aligned hidden states."""
        if (
            self.norm is None
            or not callable(getattr(self.norm, "forward_quantized_ue8m0", None))
            or hidden_states.ndim != 2
            or hidden_states.shape[0] <= 0
            or hidden_states.shape[1] % 128 != 0
        ):
            return None
        return self.norm.forward_quantized_ue8m0(
            hidden_states, residual, return_bf16=return_bf16
        )

    def _prepare_cuda_deferred_gdn_verify(self, inputs: PyModelInputs) -> None:
        kv_cache = getattr(self, "kv_cache", None)
        if kv_cache is None or not _has_gdn_deferred_ops():
            return
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return
        attention_inputs = get_attention_inputs_value(inputs)
        groups = (
            [attention_inputs]
            if isinstance(attention_inputs, PyAttentionInputs)
            else list(attention_inputs.values())
        )
        verify_group = next(
            (g for g in groups if bool(getattr(g, "is_target_verify", False))),
            None,
        )
        if verify_group is None:
            return
        input_lengths = getattr(verify_group, "input_lengths", None)
        batch = int(input_lengths.shape[0]) if input_lengths is not None else 0
        total_tokens = (
            int(inputs.input_ids.shape[0]) if inputs.input_ids is not None else 0
        )
        seq = max(total_tokens // batch, 1) if batch > 0 and total_tokens > 0 else 1
        if batch <= 0:
            return
        for idx, layer in enumerate(self.layers):
            if layer.layer_type != HybridAttentionType.LINEAR:
                continue
            decode_gdn = getattr(getattr(layer, "self_attn", None), "decode_gdn", None)
            if decode_gdn is None or not getattr(
                decode_gdn, "_deferred_gdn_enabled", False
            ):
                continue
            for cache in kv_cache.get_layer_cache_groups(idx):
                if getattr(cache, "linear_replay", None) is not None:
                    continue
                base = getattr(cache, "kv_cache_base", None)
                if base is None:
                    continue
                kv_cache_tensor = base.reshape(base.shape[0], -1)
                if decode_gdn._can_use_deferred_gdn_commit(
                    True, kv_cache_tensor, batch, seq
                ):
                    val_dtype = (
                        decode_gdn.conv_weights.dtype
                        if getattr(decode_gdn, "conv_weights", None) is not None
                        else decode_gdn.conv_state_dtype
                    )
                    decode_gdn._ensure_deferred_stash(
                        kv_cache_tensor, batch, seq, val_dtype
                    )
                break

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ):
        impls = super().prepare_fmha_impl(
            inputs, is_cuda_graph, cuda_graph_selection_mode
        )
        if torch.version.hip is None:
            self._prepare_cuda_deferred_gdn_verify(inputs)
            return impls
        attention_inputs = get_attention_inputs_value(inputs)
        groups = (
            {"": attention_inputs}
            if isinstance(attention_inputs, PyAttentionInputs)
            else attention_inputs
        )
        for group in groups.values():
            group.is_cuda_graph = is_cuda_graph
        if not is_cuda_graph or self.kv_cache is None:
            return impls
        bounds_by_tag = {}
        for idx, layer in enumerate(self.layers):
            if (
                layer.layer_type != HybridAttentionType.LINEAR
                or _is_aiter_flydsl_gdn_decode_disabled()
            ):
                continue
            for cache in self.kv_cache.get_layer_cache_groups(idx):
                tag = str(cache.tag) if isinstance(impls, dict) else ""
                # Target verification retains Triton and may refresh its
                # block table again after the normal attention callback.
                if groups[tag].is_prefill or groups[tag].is_target_verify:
                    continue
                bounds_by_tag.setdefault(tag, []).append(
                    (cache.kv_cache_base.shape[0], cache.seq_size_per_block)
                )
        if isinstance(impls, dict):
            if not bounds_by_tag:
                return _QwenGraphAttentionImpls(impls)
            anchor = next(iter(impls), next(iter(bounds_by_tag)))
            replay = _QwenGdnGraphDelegate(bounds_by_tag, anchor, impls.get(anchor))
            return _QwenGraphAttentionImpls({**impls, anchor: replay}, replay)
        return _QwenGdnGraphDelegate(bounds_by_tag, "", impls)

    def make_empty_intermediate_tensors(
        self, hidden_template: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Build the same stage inputs used by runtime, without communication.

        Fused add-norm keeps hidden and residual separate across the boundary;
        dropping residual changes downstream results. The auxiliary prefix
        contains only configured layer boundaries preceding this stage.
        """
        tensors = {
            "hidden_states": hidden_template,
            "residual": torch.zeros_like(hidden_template),
        }
        previous_parts, _ = self._aux_hidden_capture_parts()
        if previous_parts:
            tensors["mtp_aux_hidden_states"] = hidden_template.new_zeros(
                (hidden_template.shape[0], previous_parts * hidden_template.shape[1])
            )
        return tensors

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        if self.kv_cache is None:
            return None
        full_attention_layers = (
            layer_idx
            for layer_idx, layer in enumerate(self.layers)
            if layer.layer_type != HybridAttentionType.LINEAR
        )
        return get_group_tags_for_layers(self.kv_cache, full_attention_layers)

    def _build_cp_linear_attn_metadata(
        self,
        attention_inputs: PyAttentionInputs,
        device: torch.device,
    ) -> tuple[
        Optional[CausalConv1dMetadata],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Precompute metadata for CP linear attention (per-layer all-gather path).

        Returns (full_conv1d_meta, full_cu_seqlens, restore_indices,
                 local_extract_indices, local_valid_mask).
        """
        cp_info = attention_inputs.context_parallel_info
        if cp_info is None:
            return None, None, None, None, None

        # In CP mode the TP group is repurposed as the CP group, so tp_size == cp_size.
        cp_size = self.parallelism_config.tp_size
        cp_rank = self.parallelism_config.tp_rank

        full_new_lengths = cp_info.prefill_actual_input_lengths_cpu
        full_cu = torch.zeros(
            full_new_lengths.shape[0] + 1, dtype=torch.int32, device=device
        )
        full_cu[1:] = full_new_lengths.cumsum(0).to(device)
        full_conv1d_meta = prepare_causal_conv1d_metadata(
            query_start_loc=full_cu, device=device
        )

        restore_indices = cp_info.prefill_qkv_restore_indice
        padding_mask = cp_info.prefill_qkv_padding_mask
        unpad_restore = restore_indices[padding_mask == 1]

        total_ag = padding_mask.shape[0]
        local_chunk_total = total_ag // cp_size
        local_start = cp_rank * local_chunk_total

        inv_restore = torch.full((total_ag,), -1, dtype=torch.long, device=device)
        inv_restore[unpad_restore.long()] = torch.arange(
            unpad_restore.shape[0], device=device
        )

        local_inv = inv_restore[local_start : local_start + local_chunk_total]
        cp_local_valid_mask = local_inv >= 0
        cp_local_extract_indices = local_inv[cp_local_valid_mask]

        return (
            full_conv1d_meta,
            full_cu,
            restore_indices,
            cp_local_extract_indices,
            cp_local_valid_mask,
        )

    def word_embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        input_ids: torch.Tensor = inputs.input_ids
        return self.embed_tokens(input_ids)

    def _build_attn_meta(
        self,
        inputs: PyModelInputs,
        device: torch.device,
        is_cuda_graph: bool = False,
        linear_attention_inputs: Optional[PyAttentionInputs] = None,
    ) -> Qwen3NextMetadata:
        attention_inputs = get_primary_attention_inputs(inputs, self.kv_cache)
        linear_layer_idx = next(
            (
                layer_idx
                for layer_idx, layer in enumerate(self.layers)
                if layer.layer_type == HybridAttentionType.LINEAR
            ),
            None,
        )
        if linear_layer_idx is not None:
            if linear_attention_inputs is None:
                linear_attention_inputs = select_attention_inputs_for_layer(
                    inputs, self.kv_cache, linear_layer_idx
                )
            if isinstance(linear_attention_inputs, list):
                raise RuntimeError(
                    "Qwen3Next LINEAR layer must map to exactly one attention-input tag"
                )
            attention_inputs = linear_attention_inputs
        prefill_conv1d_meta = None
        is_target_verify = attention_inputs.is_target_verify
        if (
            torch.version.hip is not None
            and is_target_verify
            and attention_inputs.prefix_lengths.numel() == 0
        ):
            # A genuine target-verify batch has one prefix row per request.
            # ROCm normal decode can carry the generic flag with no prefixes;
            # normalize only that impossible speculative shape.
            is_target_verify = False
        is_cp = self.parallelism_config.prefill_cp_config.is_enabled()

        full_prefill_conv1d_meta = None
        full_prefill_cu_seqlens = None
        cp_restore_indices = None
        cp_local_extract_indices = None
        cp_local_valid_mask = None
        aiter_gdn_prefill_metadata: dict[int, tuple[torch.Tensor, object]] = {}
        # Full-attention-only models (including the MTP draft) have no
        # convolution consumer. Avoid its device-to-host launch metadata copy.
        if (
            linear_layer_idx is not None
            and attention_inputs.is_prefill
            and not is_target_verify
        ):
            if is_cp:
                (
                    full_prefill_conv1d_meta,
                    full_prefill_cu_seqlens,
                    cp_restore_indices,
                    cp_local_extract_indices,
                    cp_local_valid_mask,
                ) = self._build_cp_linear_attn_metadata(attention_inputs, device)
            else:
                cu_seqlen_without_padding = attention_inputs.cu_seqlens_device
                host_cu = attention_inputs.cu_seqlens
                if (
                    torch.version.hip is None
                    and torch.device(device).type == "cuda"
                    and not is_cuda_graph
                    and not attention_inputs.is_cuda_graph
                    and attention_inputs.input_lengths.device.type == "cpu"
                    and isinstance(host_cu, torch.Tensor)
                    and host_cu.device.type == "cpu"
                    and host_cu.ndim == 1
                    and host_cu.numel() > 0
                    and host_cu.shape == cu_seqlen_without_padding.shape
                    and host_cu.dtype == cu_seqlen_without_padding.dtype
                ):
                    # PyWrappedModel builds this host prefix sum from the live
                    # host input lengths and uploads its device mirror before
                    # forward. Reuse it for host launch metadata. Graph inputs
                    # and device-only batches retain the live device fallback.
                    cu_seqlen_without_padding = host_cu
                prefill_conv1d_meta = prepare_causal_conv1d_metadata(
                    query_start_loc=cu_seqlen_without_padding,
                    device=device,
                )

        if (
            attention_inputs.is_prefill
            and not is_target_verify
            and not is_cp
            and _is_aiter_flydsl_gdn_prefill_enabled()
        ):
            for layer_idx, layer in enumerate(self.layers):
                if layer.layer_type != HybridAttentionType.LINEAR:
                    continue
                selected_inputs = select_attention_inputs_for_layer(
                    inputs, self.kv_cache, layer_idx
                )
                input_groups = (
                    selected_inputs
                    if isinstance(selected_inputs, list)
                    else [selected_inputs]
                )
                for linear_inputs in input_groups:
                    cu_seqlens = linear_inputs.cu_seqlens_device
                    if id(cu_seqlens) in aiter_gdn_prefill_metadata:
                        continue
                    sequence_lengths = _cpu_sequence_lengths(
                        linear_inputs.input_lengths
                    )
                    if sequence_lengths is None:
                        continue
                    metadata = build_aiter_flydsl_gdn_prefill_metadata(
                        sequence_lengths, cu_seqlens
                    )
                    aiter_gdn_prefill_metadata[id(cu_seqlens)] = (
                        cu_seqlens,
                        metadata,
                    )

        return Qwen3NextMetadata(
            prefill_conv1d_meta=prefill_conv1d_meta,
            is_target_verify=is_target_verify,
            full_prefill_conv1d_meta=full_prefill_conv1d_meta,
            full_prefill_cu_seqlens=full_prefill_cu_seqlens,
            cp_restore_indices=cp_restore_indices,
            cp_local_extract_indices=cp_local_extract_indices,
            cp_local_valid_mask=cp_local_valid_mask,
            is_cuda_graph=is_cuda_graph,
            aiter_gdn_prefill_metadata=aiter_gdn_prefill_metadata,
        )

    def _layer_fmha_impl(self, decoder_layer, fmha_impl, layer_idx: int):
        if decoder_layer.layer_type == HybridAttentionType.LINEAR:
            return None
        return select_fmha_impl_for_layer(fmha_impl, self.kv_cache, layer_idx)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        if torch.version.hip is not None and isinstance(
            fmha_impl, (_QwenGraphAttentionImpls, _QwenGdnGraphDelegate)
        ):
            fmha_impl.bind_graph_inputs(inputs)
        if self.embed_tokens is not None:
            hidden_states = self.word_embedding(inputs)
            residual = (
                None
                if (
                    self.layers
                    and type(self.layers[0]) is Qwen3NextDecoderLayer
                    and (
                        callable(
                            getattr(
                                self.layers[0].input_layernorm,
                                "forward_quantized_ue8m0",
                                None,
                            )
                        )
                        or callable(
                            getattr(
                                self.layers[0].input_layernorm,
                                "forward_quantized_fp32",
                                None,
                            )
                        )
                        or callable(
                            getattr(
                                self.layers[0].input_layernorm,
                                "forward_quantized_nvfp4",
                                None,
                            )
                        )
                    )
                )
                else torch.zeros_like(hidden_states)
            )
        else:
            hidden_states = inputs.pp_intermediates["hidden_states"]
            residual = inputs.pp_intermediates["residual"]

        is_cuda_graph = _is_cuda_graph_forward(inputs, fmha_impl)
        attn_meta = self._build_attn_meta(inputs, hidden_states.device, is_cuda_graph)
        capture = self.capture_context(inputs.capture_hidden_states)

        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)

        capture_aux_hidden = bool(self._mtp_aux_capture_layer_ids)
        if capture_aux_hidden:
            self.begin_aux_hidden_capture(
                hidden_states,
                attn_meta.is_target_verify,
                upstream_hidden=inputs.pp_intermediates.get("mtp_aux_hidden_states"),
            )

        layer_ids = self.layer_ids()
        pending_ar = False
        num_layers = len(self.layers)
        for local_idx, decoder_layer in enumerate(self.layers):
            layer_attention_inputs = select_attention_inputs_for_layer(
                inputs, self.kv_cache, local_idx
            )
            global_layer_id = layer_ids[local_idx]
            if local_idx + 1 < num_layers:
                next_layer = self.layers[local_idx + 1]
                next_norm = getattr(next_layer, "input_layernorm", None)
                next_consumer = getattr(next_layer, "self_attn", None)
                next_accepts_pending_ar = isinstance(next_layer, Qwen3NextDecoderLayer)
            else:
                next_norm = self.norm
                next_consumer = None
                next_accepts_pending_ar = True
            defer_mlp = (
                next_accepts_pending_ar
                and Qwen3NextDecoderLayer.can_defer_layer_mlp_allreduce(
                    decoder_layer,
                    hidden_states,
                    residual,
                    next_norm,
                    next_consumer,
                    capture_enabled=capture.enabled,
                    is_aux_captured=(
                        global_layer_id in self._mtp_aux_capture_layer_id_set
                    ),
                )
            )
            layer_ar_kwargs = (
                {
                    "pending_allreduce": pending_ar,
                    "defer_mlp_allreduce": defer_mlp,
                }
                if isinstance(decoder_layer, Qwen3NextDecoderLayer)
                else {}
            )
            hidden_states, residual = decoder_layer(
                hidden_states,
                residual,
                self._layer_fmha_impl(decoder_layer, fmha_impl, local_idx),
                kv_cache=(
                    self.kv_cache.get_layer_cache(local_idx) if self.kv_cache else None
                ),
                attention_inputs=layer_attention_inputs,
                attn_meta=attn_meta,
                **layer_ar_kwargs,
            )
            pending_ar = defer_mlp
            if (
                global_layer_id in self._mtp_aux_capture_layer_id_set
                or capture.enabled
            ) and (
                residual is not None and residual.shape[0] != hidden_states.shape[0]
            ):
                from rtp_llm.models_py.distributed.nvlink_fused_ar import (
                    maybe_materialize_sharded_residual,
                )

                residual = maybe_materialize_sharded_residual(
                    residual, hidden_states.shape[0]
                )
            if global_layer_id in self._mtp_aux_capture_layer_id_set:
                self.capture_aux_hidden(global_layer_id, hidden_states, residual)
            capture.capture_layer(global_layer_id, hidden_states, residual)
        if capture_aux_hidden:
            self.finish_aux_hidden_capture()

        if residual is not None and residual.shape[0] != hidden_states.shape[0]:
            from rtp_llm.models_py.distributed.nvlink_fused_ar import (
                maybe_materialize_sharded_residual,
            )

            residual = maybe_materialize_sharded_residual(
                residual, hidden_states.shape[0]
            )
        if self.norm is not None:
            hidden_states, residual = Qwen3NextDecoderLayer.apply_norm_or_fused_ar(
                self.norm, hidden_states, residual, pending_ar
            )
            self.capture_cp_mtp_hidden(hidden_states)
            outputs = capture.finalize(hidden_states)
            if capture_aux_hidden:
                assert self._mtp_target_hidden_states is not None
                outputs.mtp_target_hidden_states = self._mtp_target_hidden_states
            return outputs
        outputs = PyModelOutputs(hidden_states)
        intermediates = {
            "hidden_states": hidden_states,
            "residual": residual,
        }
        if capture_aux_hidden and self._mtp_aux_capture_buffer is not None:
            intermediates["mtp_aux_hidden_states"] = self._mtp_aux_capture_buffer
        outputs.pp_intermediates = intermediates
        return outputs


class Qwen35Model(Qwen3NextModel):
    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size,
            fmha_config,
            py_hw_kernel_config,
        )
        self.multimodal_embedding_injector = MultimodalEmbeddingInjector()

    def word_embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        input_ids: torch.Tensor = inputs.input_ids

        position_ids = inputs.combo_position_ids
        token_type_ids = inputs.embedding_inputs.combo_tokens_type_ids
        text_tokens_mask = inputs.embedding_inputs.text_tokens_mask
        mm_features = inputs.multimodal_inputs.multimodal_features
        mm_feature_locs = inputs.multimodal_inputs.mm_features_locs

        inputs_embeds = self.embed_tokens(
            input_ids, position_ids, token_type_ids, text_tokens_mask
        )
        hidden_states = self.multimodal_embedding_injector(
            inputs_embeds, mm_features, mm_feature_locs
        )
        return hidden_states
