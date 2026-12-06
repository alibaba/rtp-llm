import logging
import os
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather, all_reduce
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    get_group_tags_for_layers,
    get_primary_attention_inputs,
    select_attention_inputs_for_layer,
    select_fmha_impl_for_layer,
)
from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    FMHAImplBase,
    LinearFactory,
    MultimodalEmbeddingInjector,
    RMSResNorm,
)
from rtp_llm.models_py.modules.base.common.fp8_linear import Fp8Linear
from rtp_llm.models_py.triton_kernels.causal_conv1d import (
    CausalConv1dMetadata,
    causal_conv1d_fn,
    causal_conv1d_update,
    prepare_causal_conv1d_metadata,
)
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated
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
    store_ssm_state_to_block_map,
)
from rtp_llm.models_py.triton_kernels.fla.chunk import (
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_flydsl_with_cache_store,
    is_flydsl_chunk_gdn_enabled,
    is_flydsl_chunk_gdn_shape_supported,
)
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating
from rtp_llm.models_py.triton_kernels.linear_replay import LinearReplay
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
        self._canonical_cu_seqlens: dict[
            tuple[int, tuple[int, ...], torch.dtype], torch.Tensor
        ] = {}

    def canonical_cu_seqlens(self, attn_inputs: PyAttentionInputs) -> torch.Tensor:
        cu = attn_inputs.cu_seqlens_device
        if not torch.is_tensor(cu):
            return cu
        key = (int(cu.data_ptr()), tuple(cu.shape), cu.dtype)
        if key in self._canonical_cu_seqlens:
            return self._canonical_cu_seqlens[key]
        if not self.is_cuda_graph:
            try:
                inputs_is_cuda_graph = attn_inputs.is_cuda_graph
            except AttributeError:
                inputs_is_cuda_graph = False
            try:
                input_lengths = attn_inputs.input_lengths
            except AttributeError:
                input_lengths = None
            if (
                not inputs_is_cuda_graph
                and torch.is_tensor(input_lengths)
                and input_lengths.device.type == "cpu"
                and input_lengths.numel() + 1 == cu.numel()
            ):
                cu._host_lengths = _cpu_sequence_lengths(input_lengths)
        if len(self._canonical_cu_seqlens) >= 8:
            self._canonical_cu_seqlens.clear()
        self._canonical_cu_seqlens[key] = cu
        return cu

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
    _ssm_initial_states_cache: Optional[torch.Tensor] = None
    _ssm_initial_states_stream = None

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
        # Per-process reusable [B, Hv, Dv, Dk] initial-state buffer for the
        # prefill path: reallocated only when the step's shape changes.
        self._ssm_initial_states_cache: Optional[torch.Tensor] = None
        self._ssm_initial_states_stream = None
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
        block_n = 256
        if (
            mixed_qkv.is_cuda
            and torch.version.hip is None
            and mixed_qkv.dtype == torch.bfloat16
            and mixed_qkv.ndim == 2
            and mixed_qkv.shape[0] >= 4096
            and mixed_qkv.shape[1] == 5120
            and seq_size_per_block in (64, 128)
            and attn_inputs.input_lengths.numel() == 1
            and torch.cuda.get_device_capability(mixed_qkv.device) == (9, 0)
        ):
            block_n = 512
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
            block_n=block_n,
        ).transpose(0, 1)
        return out

    def _initial_states_buffer(
        self, context_batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """One [B, Hv, Dv, Dk] buffer reused across a step's layers.

        The shape is a pure function of the step (batch size, sharded head
        count, dims); ``load_initial_state_from_block_map`` overwrites every
        element the chunked recurrence later reads, so the legacy per-layer
        ``torch.empty`` dispatch only pays on shape changes.
        """
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        capturing = stream is not None and torch.cuda.is_current_stream_capturing()
        cached = self._ssm_initial_states_cache
        if (
            capturing
            or cached is None
            or cached.shape[0] != context_batch_size
            or cached.device != device
            or self._ssm_initial_states_stream != stream
        ):
            cached = torch.empty(
                context_batch_size,
                self.local_num_v_heads,
                self.head_v_dim,
                self.head_k_dim,
                device=device,
                dtype=self.ssm_state_dtype,
            )
            if not capturing:
                self._ssm_initial_states_cache = cached
                self._ssm_initial_states_stream = stream
        return cached

    def _fla(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        from rtp_llm.models_py.triton_kernels.fla.gdn_post_conv import (
            try_post_conv_gating,
        )

        prepared = try_post_conv_gating(
            mixed_qkv,
            a,
            b,
            self.alog,
            self.dt_bias,
            self.local_num_k_heads,
            self.local_num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
        )
        g, beta = (
            fused_gdn_gating(self.alog, a, b, self.dt_bias)
            if prepared is None
            else prepared[3:]
        )
        ssm_states = (
            self._get_ssm_states(kv_cache_tensor)
            if kv_cache_tensor is not None
            else None
        )
        context_batch_size = attn_inputs.input_lengths.shape[0]
        try:
            canonical_cu = attn_meta.canonical_cu_seqlens
        except AttributeError:
            canonical_cu = None
        cu_seqlens_without_padding = (
            canonical_cu(attn_inputs)
            if callable(canonical_cu)
            else attn_inputs.cu_seqlens_device
        )
        initial_states: Optional[torch.Tensor] = None
        if ssm_states is not None:
            # Reuse one buffer across the layers of a step: the shape is a
            # pure step function and load_initial_state_from_block_map fully
            # overwrites the consumed region, so the per-layer torch.empty
            # dispatch (and its allocation) only pays on shape changes.
            initial_states = self._initial_states_buffer(
                context_batch_size, mixed_qkv.device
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
        qk_l2normalized = prepared is not None
        if prepared is not None:
            query, key, value = prepared[:3]
        elif mixed_qkv.shape[0] >= 2048 and self.head_k_dim == self.head_v_dim:
            from rtp_llm.models_py.triton_kernels.common.scatter_qkv import (
                try_scatter_qkv_l2norm_sm90,
            )

            scatter_args = (
                mixed_qkv,
                self.local_num_k_heads,
                self.local_num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
            )
            prepared = try_scatter_qkv_l2norm_sm90(*scatter_args)
            qk_l2normalized = prepared is not None
            query, key, value = (
                prepared if prepared is not None else scatter_qkv(*scatter_args)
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
        page_state_store = None
        if (
            query.is_cuda
            and torch.version.hip is None
            and not use_aiter_flydsl_gdn
            and not use_flydsl_chunk_gdn
            and ssm_states is not None
            and ssm_states.dtype == torch.float32
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape[-2:] == (8, 128)
            and value.shape[-2:] == (24, 128)
            and 512 <= query.shape[1] <= 32768
            and cu_seqlens_without_padding.numel() == 2
            and seq_size_per_block in (64, 128)
            and torch.cuda.get_device_capability(query.device) == (9, 0)
        ):
            page_state_store = (
                ssm_states,
                attn_inputs.kv_cache_kernel_block_id_device,
                attn_inputs.prefix_lengths_device,
                seq_size_per_block,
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
                use_qk_l2norm_in_kernel=not qk_l2normalized,
                page_state_store=page_state_store,
            )
        if (
            ssm_states is not None
            and not use_flydsl_chunk_gdn
            and page_state_store is None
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


class Qwen3NextGatedDeltaNetDecode(Qwen3NextGatedDeltaNetBase):
    _packed_decode = None
    _packed_verify: bool = False
    _decode_conv_gate = None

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
        # (batch, dim) -> # (batch, dim, 1)
        batch, seq = self._get_bs_from_attenion_input(
            mixed_qkv, attn_inputs, is_target_verify
        )
        origin_shape = mixed_qkv.shape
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
        precomputed_gates: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        is_target_verify = self._is_target_verify(attn_inputs, attn_meta)
        batch, seq = self._get_bs_from_attenion_input(
            mixed_qkv, attn_inputs, is_target_verify
        )
        try:
            packed_decode = self._packed_decode
        except AttributeError:
            packed_decode = None
        try:
            packed_verify = self._packed_verify
        except AttributeError:
            packed_verify = False
        packed_steps = seq if not is_target_verify or packed_verify else 0
        if (
            packed_decode is not None
            and packed_steps in (1, 2, 3, 4)
            and precomputed_gates is None
        ):
            fused = packed_decode(
                mixed_qkv,
                a,
                b,
                self.alog,
                self.dt_bias,
                self._get_ssm_states(kv_cache_tensor),
                attn_inputs.kv_cache_kernel_block_id_device,
                attn_inputs.sequence_lengths_plus_1_device,
                seq_size_per_block,
                sequence_length=packed_steps,
            )
            if fused is not None:
                return fused.reshape(
                    batch * seq, self.local_num_v_heads, self.head_v_dim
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
            # NVIDIA CUDA and unsupported ROCm inputs retain the original path.
            g, beta = (
                fused_gdn_gating(self.alog, a, b, self.dt_bias)
                if precomputed_gates is None
                else precomputed_gates
            )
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
        *,
        ba_ready_stream: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        assert kv_cache is not None, "kv_cache is required for decode"
        assert (
            kv_cache.kv_cache_base is not None
        ), "kv_cache_tensor is required for decode"
        kv_cache_tensor: torch.Tensor = kv_cache.kv_cache_base.reshape(
            kv_cache.kv_cache_base.shape[0], -1
        )
        is_target_verify = self._is_target_verify(attn_inputs, attn_meta)
        try:
            linear_replay = kv_cache.linear_replay
        except AttributeError:
            linear_replay = None
        if is_target_verify and linear_replay is not None:
            if attn_inputs.linear_replay is None:
                raise RuntimeError("target LINEAR replay requires round metadata")
            if ba_ready_stream is not None:
                torch.cuda.current_stream(mixed_qkv.device).wait_stream(ba_ready_stream)
            self._linear_replay = LinearReplay.bind(
                self._linear_replay,
                self,
                kv_cache,
                vector_gate=False,
                state_v_first=True,
            )
            return self._linear_replay(mixed_qkv, a, b, attn_inputs.linear_replay)
        try:
            conv_gate = self._decode_conv_gate
        except AttributeError:
            conv_gate = None
        try:
            packed_decode = self._packed_decode
        except AttributeError:
            packed_decode = None
        if (
            conv_gate is not None
            and not is_target_verify
            and packed_decode is None
        ):
            if ba_ready_stream is not None:
                torch.cuda.current_stream(mixed_qkv.device).wait_stream(ba_ready_stream)
            fused = conv_gate(
                mixed_qkv,
                self.conv_weights,
                self._get_conv_states(kv_cache_tensor),
                attn_inputs.kv_cache_kernel_block_id_device,
                attn_inputs.sequence_lengths_plus_1_device,
                a,
                b,
                self.alog,
                self.dt_bias,
                kv_cache.seq_size_per_block,
            )
            if fused is not None:
                mixed_qkv, g, beta = fused
                return self._fla(
                    mixed_qkv,
                    b,
                    a,
                    kv_cache_tensor,
                    kv_cache.seq_size_per_block,
                    attn_inputs,
                    attn_meta,
                    precomputed_gates=(g, beta),
                )
            ba_ready_stream = None
        mixed_qkv = self._conv1d(
            mixed_qkv,
            kv_cache_tensor,
            kv_cache.seq_size_per_block,
            attn_inputs,
            is_target_verify,
        )
        if ba_ready_stream is not None:
            torch.cuda.current_stream(mixed_qkv.device).wait_stream(ba_ready_stream)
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
        super().__init__(
            attn_config,
            parallelism_config,
            weights,
            layernorm_eps,
            quant_config,
            hw_kernel_config=hw_kernel_config,
            linear_factory=linear_factory,
        )
        # maybe fuse gate in qkv_proj later
        self.gate = self.linear_factory.create_linear_from_weights(
            weights,
            W.attn_gate_w,
            W.attn_gate_s,
            None,
            quant_config,
            hw_kernel_config=hw_kernel_config,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs],
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
    ) -> torch.Tensor:
        gate = self.gate(hidden_states)
        attn_out = super().forward(hidden_states, fmha_impl, kv_cache, gate)
        return attn_out


_GDN_BA_STREAMS: Dict[int, torch.cuda.Stream] = {}


def _gdn_ba_stream_for_device(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index in _GDN_BA_STREAMS:
        return _GDN_BA_STREAMS[index]
    stream = torch.cuda.Stream(device=device)
    _GDN_BA_STREAMS[index] = stream
    return stream


class Qwen3NextGatedDeltaNet(nn.Module):
    _fp8_input_project_pair = None
    _fp8_ba_deferred: bool = False
    tp_all_reduce_decode = None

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
        projection_sources = (qkvz_w, ba_w)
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
            self.in_proj_fused = None

        self.prefill_gdn = Qwen3NextGatedDeltaNetPrefill(
            linear_attn_config, parallelism_config, weights
        )
        self.decode_gdn = Qwen3NextGatedDeltaNetDecode(
            linear_attn_config, parallelism_config, weights
        )
        self.use_sm90_gdn_fp8_decode = (
            norm_activation == "sigmoid"
            and attn_tp_size == 2
            and type(self.in_proj_ba) is Fp8Linear
            and self.in_proj_ba.weight.is_cuda
            and self.in_proj_ba.weight.shape == (48, 2560)
            and torch.version.hip is None
            and torch.cuda.get_device_capability(self.in_proj_ba.weight.device)
            == (9, 0)
        )
        self._fp8_input_project_pair = None
        self._fp8_ba_deferred = False
        if self.use_sm90_gdn_fp8_decode:
            try:
                from rtp_llm.models_py.modules.qwen4_exp.gdn_fp8_input_projection import (
                    try_project_pair,
                )
            except ImportError:
                # Keep the separate projections on older Triton builds.
                pass
            else:
                self._fp8_input_project_pair = try_project_pair
                self._fp8_input_ba_stream = _gdn_ba_stream_for_device(
                    self.in_proj_ba.weight.device
                )
        if (
            norm_activation == "sigmoid"
            and (attn_tp_size, self.local_num_k_heads, self.local_num_v_heads)
            in ((1, 16, 48), (2, 8, 24), (4, 4, 12), (8, 2, 6))
            and self.head_k_dim == self.head_v_dim == 128
            and torch.version.hip is None
        ):
            from rtp_llm.models_py.modules.qwen4_exp.gdn_decode_conv_gate_triton import (
                try_decode_conv_gate,
            )

            self.decode_gdn._decode_conv_gate = try_decode_conv_gate
            from rtp_llm.models_py.modules.qwen4_exp.gdn_decode_triton import (
                try_packed_decode,
            )

            if attn_tp_size == 2 and self.decode_gdn.ssm_state_dtype == torch.float32:
                from rtp_llm.models_py.utils.device_capability import (
                    cached_device_capability,
                )

                packed_decode = try_packed_decode
                if (
                    self.use_sm90_gdn_fp8_decode
                    and cached_device_capability(self.in_proj_ba.weight.device)
                    == (9, 0)
                ):
                    packed_decode = partial(try_packed_decode, tune_h20=True)
                elif (
                    self._qkvz_ba_fused
                    and not _is_rocm
                    and fused_w.is_cuda
                    and fused_w.dtype == torch.bfloat16
                    and cached_device_capability(fused_w.device) == (9, 0)
                    and torch.cuda.get_device_properties(
                        fused_w.device
                    ).multi_processor_count
                    == 78
                ):
                    packed_decode = partial(try_packed_decode, tune_h20_bf16=True)
                self.decode_gdn._packed_decode = packed_decode
                self.decode_gdn._packed_verify = True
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
        )

        if (
            norm_activation == "sigmoid"
            and self._qkvz_ba_fused
            and attn_tp_size == 2
            and (self.local_num_k_heads, self.local_num_v_heads) == (8, 24)
            and self.head_k_dim == self.head_v_dim == 128
            and torch.version.hip is None
        ):
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
                CudaF16Linear,
            )
            from rtp_llm.models_py.modules.qwen4_exp.gdn_projection import Sm90GdnLinear
            from rtp_llm.models_py.utils.device_capability import (
                cached_device_capability,
            )

            if (
                type(self.in_proj_fused) is CudaF16Linear
                and self.in_proj_fused.weight.is_cuda
                and self.in_proj_fused.weight.shape == (8240, 2560)
                and self.in_proj_fused.weight.dtype == torch.bfloat16
                and not self.in_proj_fused.weight.requires_grad
                and cached_device_capability(self.in_proj_fused.weight.device) == (9, 0)
                and torch.cuda.get_device_properties(
                    self.in_proj_fused.weight.device
                ).multi_processor_count
                == 78
            ):
                self.in_proj_fused = Sm90GdnLinear(self.in_proj_fused)
                if not self.in_proj_fused.weight.is_inference():
                    # RPC updates must not leave graph-bound packed weights stale.
                    for source in (
                        *projection_sources,
                        weights[W.linear_attn_qkvz_w],
                        weights[W.linear_attn_ba_w],
                    ):
                        source._rtp_requires_restart_for_update = True
                if type(self.out_proj) is CudaF16Linear:
                    self.out_proj = Sm90GdnLinear(self.out_proj)
                    if self.out_proj._refresh_weight():
                        weights[
                            W.linear_attn_out_w
                        ]._rtp_requires_restart_for_update = True

    def _input_project(
        self,
        hidden_states: torch.Tensor,
        *,
        overlap_ba: bool = False,
        defer_ba_wait: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return QKVZ and BA projections using the available BF16 or FP8 path."""
        self._fp8_ba_deferred = False
        if self._qkvz_ba_fused:
            fused = self.in_proj_fused(hidden_states)
            return fused[..., : self._qkvz_size], fused[..., self._qkvz_size :]
        if self._fp8_input_project_pair is not None:
            ba_stream = self._fp8_input_ba_stream if overlap_ba else None
            projected = self._fp8_input_project_pair(
                hidden_states,
                self.in_proj_qkvz,
                self.in_proj_ba,
                ba_stream=ba_stream,
                defer_ba_wait=defer_ba_wait,
            )
            if projected is not None:
                self._fp8_ba_deferred = (
                    defer_ba_wait
                    and ba_stream is not None
                    and torch.cuda.is_current_stream_capturing()
                )
                return projected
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
            )

        if ssm_states is not None and not use_flydsl_chunk_gdn:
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

    def _output_project(self, attn_output, gate, *, pre_ready_gate=False):
        value = attn_output.reshape(-1, self.local_num_v_heads * self.head_v_dim)
        project = getattr(self.norm, "forward_project", None)
        if callable(project):
            return project(
                value, gate, self.out_proj, pre_ready_gate=pre_ready_gate
            )
        return self.out_proj(self.norm(value, gate))

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs],
        attn_meta: Qwen3NextMetadata,
    ) -> torch.Tensor:
        assert attention_inputs is not None, "attention_inputs is required"
        assert (
            attention_inputs.is_target_verify
            or not attention_inputs.is_prefill
            or attn_meta.get_prefill_conv1d_meta() is not None
            or attn_meta.is_cp_linear_attn
        ), "prefill_conv1d_meta is required for prefill"
        is_prefill = attention_inputs.is_prefill and not attn_meta.is_target_verify
        overlap_ba = not is_prefill and hidden_states.shape[0] <= 512
        try:
            fp8_input_project_pair = self._fp8_input_project_pair
        except AttributeError:
            fp8_input_project_pair = None
        try:
            packed_decode = self.decode_gdn._packed_decode
        except AttributeError:
            packed_decode = None
        fp8_packed_decode = (
            overlap_ba
            and fp8_input_project_pair is not None
            and packed_decode is not None
        )
        defer_ba_wait = fp8_packed_decode and torch.cuda.is_current_stream_capturing()
        projected_states_qkvz, projected_states_ba = self._input_project(
            hidden_states,
            overlap_ba=overlap_ba,
            **({"defer_ba_wait": True} if defer_ba_wait else {}),
        )
        try:
            ba_deferred = self._fp8_ba_deferred
        except AttributeError:
            ba_deferred = False
        self._fp8_ba_deferred = False
        ba_ready_stream = self._fp8_input_ba_stream if ba_deferred else None
        try:
            mixed_qkv, z, b, a = self.fix_query_key_value_ordering(
                projected_states_qkvz, projected_states_ba
            )
            if is_prefill:
                if attn_meta.is_cp_linear_attn:
                    return self._forward_cp_prefill(
                        mixed_qkv, z, b, a, attention_inputs, kv_cache, attn_meta
                    )
                attn_output = self.prefill_gdn(
                    mixed_qkv, b, a, attention_inputs, kv_cache, attn_meta
                )
            else:
                attn_output = self.decode_gdn(
                    mixed_qkv,
                    b,
                    a,
                    attention_inputs,
                    kv_cache,
                    attn_meta,
                    **(
                        {"ba_ready_stream": ba_ready_stream}
                        if ba_ready_stream is not None
                        else {}
                    ),
                )
                ba_ready_stream = None
        finally:
            if ba_ready_stream is not None:
                torch.cuda.current_stream(hidden_states.device).wait_stream(
                    ba_ready_stream
                )
        # Z is already available. Compile the same PDL variant before capture.
        pre_ready_gate = defer_ba_wait or (
            fp8_packed_decode
            and os.environ.get("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD") == "1"
        )
        attn_output = self._output_project(attn_output, z, pre_ready_gate=pre_ready_gate)
        if self.parallelism_config.get_attn_tp_size() > 1:
            reduce_output = getattr(self, "tp_all_reduce", all_reduce)
            if not is_prefill:
                try:
                    decode_reduce = self.tp_all_reduce_decode
                except AttributeError:
                    decode_reduce = None
                if decode_reduce is not None:
                    reduce_output = decode_reduce
            attn_output = reduce_output(attn_output, group=Group.TP)
        return attn_output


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
                layer_id=layer_idx,
            )
        elif config.moe_style == 0:
            self.mlp = DenseMLP(
                config.activation_type,
                parallelism_config,
                weights,
                config.quant_config,
                hw_kernel_config=hw_kernel_config,
                linear_factory=self._linear_factory,
            )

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
        self.post_attention_layernorm = RMSResNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
        attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            fmha_impl=fmha_impl,
            kv_cache=kv_cache,
            attention_inputs=attention_inputs,
            attn_meta=attn_meta,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


class Qwen3NextModel(GptModelBase):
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
            if self.owns_model_input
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
            if self.owns_model_output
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
            residual = torch.zeros_like(hidden_states)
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
        for local_idx, decoder_layer in enumerate(self.layers):
            layer_attention_inputs = select_attention_inputs_for_layer(
                inputs, self.kv_cache, local_idx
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
            )
            global_layer_id = layer_ids[local_idx]
            if global_layer_id in self._mtp_aux_capture_layer_id_set:
                self.capture_aux_hidden(global_layer_id, hidden_states, residual)
            capture.capture_layer(global_layer_id, hidden_states, residual)
        if capture_aux_hidden:
            self.finish_aux_hidden_capture()

        if self.norm is not None:
            hidden_states, residual = self.norm(hidden_states, residual)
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
