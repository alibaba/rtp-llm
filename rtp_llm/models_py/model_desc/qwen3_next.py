import copy
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.mega_moe import MEGA_MOE_STRATEGIES, MegaMoeExecutionPolicy
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.device.device_type import is_cuda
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
    SelectTopk,
    SigmoidGateScaleAdd,
)
from rtp_llm.models_py.modules.base.common.norm import BaseNorm, BaseResNorm
from rtp_llm.models_py.modules.factory.linear.linear_base import LinearBase
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    moe_decode_forward,
    planned_moe_tokens,
    synchronize_moe_forward_plan,
    synchronized_moe_chunk_plan,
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
    prepare_chunk_offsets,
    prepare_chunk_offsets_from_host,
)
from rtp_llm.models_py.triton_kernels.fla.l2norm import fused_scatter_qkv_l2norm
from rtp_llm.models_py.triton_kernels.linear_replay import LinearReplay
from rtp_llm.models_py.triton_kernels.moe.qwen4_topk import (
    _moe_topk,
)
from rtp_llm.models_py.triton_kernels.moe.qwen4_topk import (
    is_supported as _is_qwen4_topk_supported,
)
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.models_py.utils.typed_storage_view import LinearCacheConverter
from rtp_llm.ops import (
    AttentionConfigs,
    HWKernelConfig,
    HybridAttentionType,
    LinearAttentionConfig,
    MoeConfig,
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
def _warn_qkvz_ba_swizzle_fallback(qkvz_shape: tuple[int, ...], ba_shape: tuple[int, ...]) -> None:
    logger.warning(
        "Disabling Qwen3Next qkvz+ba fusion because ROCm swizzle cannot safely combine "
        "qkvz shape %s with ba shape %s; using separate swizzled qkvz and unswizzled ba GEMMs",
        qkvz_shape,
        ba_shape,
    )


if torch.version.hip is None:
    try:
        from rtp_llm.ops.compute_ops import (
            causal_conv1d_silu_scatter_l2norm as _causal_conv1d_silu_scatter_l2norm_op,
            gdn_fused_recurrent_norm_quant as _gdn_fused_recurrent_norm_quant_op,
            gdn_linear_replay_norm_quant as _gdn_linear_replay_norm_quant_op,
            rms_res_norm_fp8_quant as _rms_res_norm_fp8_quant_op,
        )
    except ImportError:
        _causal_conv1d_silu_scatter_l2norm_op = _gdn_fused_recurrent_norm_quant_op = _gdn_linear_replay_norm_quant_op = _rms_res_norm_fp8_quant_op = None
else:
    _causal_conv1d_silu_scatter_l2norm_op = _gdn_fused_recurrent_norm_quant_op = _gdn_linear_replay_norm_quant_op = _rms_res_norm_fp8_quant_op = None


@lru_cache(maxsize=1)
def _get_fused_conv1d_scatter_l2norm_op():
    return _causal_conv1d_silu_scatter_l2norm_op


_ORIG_RMS_NORM_GATED_FORWARD = RmsNormGated.forward
_ORIG_RMS_NORM_GATED_FORWARD_PROJECT = RmsNormGated.forward_project


@lru_cache(maxsize=1)
def _get_gdn_fused_recurrent_norm_quant_op():
    return _gdn_fused_recurrent_norm_quant_op


@lru_cache(maxsize=1)
def _get_gdn_linear_replay_norm_quant_op():
    return _gdn_linear_replay_norm_quant_op


@lru_cache(maxsize=1)
def _has_sm90_cuda_resnorm_fp32_quant() -> bool:
    return torch.version.hip is None and torch.cuda.is_available() and is_sm90() and _rms_res_norm_fp8_quant_op is not None


@lru_cache(maxsize=1)
def _get_ue8m0_linear_classes():
    try:
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import CudaFp8DeepGEMMLinear
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import CudaFp8GEMMLinear
    except Exception:
        return (None, None, None)
    try:
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import CudaW4A8Fp4DeepGEMMLinear
    except Exception:
        CudaW4A8Fp4DeepGEMMLinear = None
    return (CudaFp8DeepGEMMLinear, CudaFp8GEMMLinear, CudaW4A8Fp4DeepGEMMLinear)


@lru_cache(maxsize=1)
def _get_qwen4_prefill_gated_norm_cls():
    try:
        from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_norm import Qwen4PrefillGatedNorm
        return Qwen4PrefillGatedNorm
    except Exception:
        return None


def _is_qwen3_next_decoder_layer(layer: Any) -> bool:
    return Qwen3NextDecoderLayer in type(layer).__mro__


def _is_moe_layer(mlp: Any) -> bool:
    return GenericMoeLayer in type(mlp).__mro__ and bool(mlp.is_moe_layer)


def _is_dense_mlp(mlp: Any) -> bool:
    return DenseMLP in type(mlp).__mro__


def _consumer_supports_quantized_input_forward(consumer: Any) -> bool:
    consumer_types = tuple(
        cls for cls in (CausalAttention, Qwen3NextGatedDeltaNet, DenseMLP, GenericMoeLayer) if type in type(cls).__mro__
    )
    mro = type(consumer).__mro__
    return any(cls in mro for cls in consumer_types) and bool(consumer.supports_quantized_input_forward)


def _fmha_supports_graph_bind(fmha_impl: Any) -> bool:
    mro = type(fmha_impl).__mro__
    return any(cls in mro for cls in (_QwenGraphAttentionImpls, _QwenGdnGraphDelegate, FMHAImplBase)) and bool(fmha_impl.supports_graph_bind)


def _module_has_no_hooks_or_overrides(module: object, methods: tuple[str, ...]) -> bool:
    if nn.Module not in type(module).__mro__:
        return False
    if module._forward_hooks or module._forward_pre_hooks:
        return False
    return all(name not in module.__dict__ for name in methods)


def _resolve_gdn_fused_norm_and_consumer(
    norm: object, out_proj: object, m: int, k: int, val_dtype: torch.dtype, device: torch.device,
) -> Optional[tuple[torch.Tensor, float, bool, Optional[object]]]:
    if torch.nn.modules.module._global_forward_pre_hooks or torch.nn.modules.module._global_forward_hooks:
        return None
    if RmsNormGated.forward is not _ORIG_RMS_NORM_GATED_FORWARD or RmsNormGated.forward_project is not _ORIG_RMS_NORM_GATED_FORWARD_PROJECT:
        return None
    can_qp = True
    if RmsNormGated in type(norm).__mro__ and type(norm).forward is _ORIG_RMS_NORM_GATED_FORWARD and type(norm).forward_project is _ORIG_RMS_NORM_GATED_FORWARD_PROJECT:
        if not _module_has_no_hooks_or_overrides(norm, ("forward", "forward_project")):
            return None
        nat = norm
    else:
        q4 = _get_qwen4_prefill_gated_norm_cls()
        if q4 is None or q4 not in type(norm).__mro__ or type(norm).forward is not q4.forward or type(norm).forward_project is not q4.forward_project or not _module_has_no_hooks_or_overrides(norm, ("forward", "forward_project", "_supports_prefill")):
            return None
        nat = norm.native
        if RmsNormGated not in type(nat).__mro__ or type(nat).forward is not _ORIG_RMS_NORM_GATED_FORWARD or type(nat).forward_project is not _ORIG_RMS_NORM_GATED_FORWARD_PROJECT or not _module_has_no_hooks_or_overrides(nat, ("forward", "forward_project")):
            return None
        can_qp = False
    nw = nat.weight
    if nat.bias is not None or nat.activation not in ("silu", "sigmoid") or nat.group_size != 128 or not nw.is_cuda or nw.device != device or nw.dtype not in (torch.bfloat16, torch.float16, torch.float32) or nw.ndim != 1 or nw.stride(0) != 1 or nw.shape[0] not in (128, k) or nw.requires_grad:
        return None
    fp8_consumer: Optional[object] = None
    if can_qp and val_dtype == torch.bfloat16:
        dg_cls, gemm_cls, w4_cls = _get_ue8m0_linear_classes()
        base_m = ("forward", "quantize_input", "forward_quantized", "supports_forward_quantized_ue8m0")
        if gemm_cls is not None and gemm_cls in type(out_proj).__mro__ and type(out_proj).forward is gemm_cls.forward:
            if not _module_has_no_hooks_or_overrides(out_proj, base_m + ("supports_forward_quantized_fp32", "_can_use_flashinfer_quantized", "_should_use_flashinfer")):
                return None
            ue = out_proj.supports_forward_quantized_ue8m0(m, k)
            fp32 = False if ue else out_proj.supports_forward_quantized_fp32(m, k)
            if ue or fp32:
                c = out_proj._deepgemm_linear
                req = base_m if ue else ("forward", "forward_quantized", "supports_forward_quantized_fp32")
                if dg_cls is None or dg_cls not in type(c).__mro__ or type(c).forward is not dg_cls.forward or not _module_has_no_hooks_or_overrides(c, req) or not (c.supports_forward_quantized_ue8m0(m, k) if ue else c.supports_forward_quantized_fp32(m, k)) or c.weight.device != device:
                    return None
                if fp32:
                    fi_lin = out_proj._flashinfer_linear
                    if fi_lin is not None and not _module_has_no_hooks_or_overrides(fi_lin, ("forward", "forward_quantized")):
                        return None
                fp8_consumer = c if ue else out_proj
        elif dg_cls is not None and dg_cls in type(out_proj).__mro__ and type(out_proj).forward is dg_cls.forward:
            if not _module_has_no_hooks_or_overrides(out_proj, base_m + ("supports_forward_quantized_fp32",)):
                return None
            if out_proj.weight.device == device and (out_proj.supports_forward_quantized_ue8m0(m, k) or out_proj.supports_forward_quantized_fp32(m, k)):
                fp8_consumer = out_proj
        elif w4_cls is not None and w4_cls in type(out_proj).__mro__ and type(out_proj).forward is w4_cls.forward:
            if not _module_has_no_hooks_or_overrides(out_proj, base_m):
                return None
            if out_proj.supports_forward_quantized_ue8m0(m, k) and out_proj.weight.device == device:
                fp8_consumer = out_proj
        elif LinearBase in type(out_proj).__mro__ and (out_proj.supports_forward_quantized_ue8m0(m, k) or (out_proj.scale_ue8m0 and out_proj.supports_quantized_forward)):
            return None
    return nw, float(nat.eps), nat.activation == "sigmoid", fp8_consumer


@dataclass(frozen=True)
class _AiterFlydslGdnDecodeCacheEntry:
    state_metadata: AiterFlydslGdnDecodeStateMetadata
    read_indices: torch.Tensor
    write_indices: torch.Tensor
    invalid_row_flags: torch.Tensor


class Qwen3NextMetadata(object):
    def __init__(
        self, prefill_conv1d_meta: Optional[CausalConv1dMetadata] = None, is_target_verify: bool = False,
        full_prefill_conv1d_meta: Optional[CausalConv1dMetadata] = None, full_prefill_cu_seqlens: Optional[torch.Tensor] = None,
        cp_restore_indices: Optional[torch.Tensor] = None, cp_local_extract_indices: Optional[torch.Tensor] = None,
        cp_local_valid_mask: Optional[torch.Tensor] = None, is_cuda_graph: bool = False,
        aiter_gdn_prefill_metadata: dict[int, tuple[torch.Tensor, object]] | None = None,
    ):
        self.prefill_conv1d_meta, self.is_target_verify = prefill_conv1d_meta, is_target_verify
        self.full_prefill_conv1d_meta, self.full_prefill_cu_seqlens = full_prefill_conv1d_meta, full_prefill_cu_seqlens
        self.cp_restore_indices, self.cp_local_extract_indices, self.cp_local_valid_mask = cp_restore_indices, cp_local_extract_indices, cp_local_valid_mask
        self.is_cuda_graph, self.aiter_gdn_prefill_metadata = is_cuda_graph, (aiter_gdn_prefill_metadata or {})
        self.aiter_flydsl_gdn_decode_indices: dict[tuple[object, ...], _AiterFlydslGdnDecodeCacheEntry] = {}
        self.aiter_flydsl_gdn_decode_unsupported: set[tuple[object, ...]] = set()
        self._cuda_gdn_prefill_cache: dict[tuple[object, ...], tuple[Any, ...]] = {}

    def get_prefill_conv1d_meta(self) -> Optional[CausalConv1dMetadata]:
        return self.prefill_conv1d_meta

    def get_aiter_gdn_prefill_metadata(self, cu_seqlens: torch.Tensor) -> object | None:
        entry = self.aiter_gdn_prefill_metadata.get(id(cu_seqlens))
        return entry[1] if (entry is not None and entry[0] is cu_seqlens) else None

    @property
    def is_cp_linear_attn(self) -> bool:
        return self.cp_restore_indices is not None


def _write_cp_cache_store(attention_inputs: PyAttentionInputs, kv_cache: LayerKVCache) -> None:
    if attention_inputs.cache_store_inputs is not None and attention_inputs.cache_store_writer is not None:
        attention_inputs.cache_store_writer.write(attention_inputs.cache_store_inputs, kv_cache)


def _maybe_write_cp_cache_store(attention_inputs: PyAttentionInputs, kv_cache: Optional[LayerKVCache], attn_meta: Qwen3NextMetadata) -> None:
    if kv_cache is not None and attn_meta.is_cp_linear_attn:
        _write_cp_cache_store(attention_inputs, kv_cache)


def _is_aiter_flydsl_gdn_prefill_enabled() -> bool:
    return is_aiter_flydsl_gdn_prefill_available()


def _select_chunk_state_dtype(query: torch.Tensor, ssm_states: Optional[torch.Tensor]) -> Optional[torch.dtype]:
    if not torch.is_grad_enabled() and query.dtype in (torch.bfloat16, torch.float16) and (ssm_states is None or ssm_states.dtype == query.dtype):
        return query.dtype
    return None


def _cpu_sequence_lengths(lengths: torch.Tensor) -> tuple[int, ...] | None:
    return tuple(int(x) for x in lengths.tolist()) if lengths.device.type == "cpu" else None


def _validate_aiter_flydsl_gdn_decode_eager_state(state_metadata: AiterFlydslGdnDecodeStateMetadata, *, is_cuda_graph: bool) -> None:
    if not is_cuda_graph:
        validate_aiter_flydsl_gdn_decode_real_state_indices(state_metadata)


class _QwenGraphAttentionImpls(dict):
    supports_graph_bind: bool = True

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
    supports_graph_bind: bool = True

    def __init__(self, bounds_by_tag, anchor, delegate):
        self.bounds_by_tag, self.anchor, self.delegate, self._buckets = bounds_by_tag, anchor, delegate, {}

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
        registrations, cleared = [], set()
        for tag, bounds in self.bounds_by_tag.items():
            g = groups[tag]
            buf = _GdnReplayBuffers(g.sequence_lengths, g.kv_cache_kernel_block_id, g.sequence_lengths_plus_1_device)
            ck = (self._key(buf.sequence_lengths), self._key(buf.sequence_lengths_plus_1_device))
            registrations.append((_GdnDecodeGraphReplay(bounds), buf, ck not in cleared))
            cleared.add(ck)
        self._buckets[self._key(anchor_lengths)] = (anchor_lengths, registrations)

    def prepare_cuda_graph(self, inputs):
        if self.bounds_by_tag:
            key = self._key(inputs.sequence_lengths)
            if key not in self._buckets:
                raise RuntimeError("GDN replay bucket was not registered during capture")
            for hook, buffers, clear in self._buckets[key][1]:
                hook.prepare_cuda_graph(buffers, clear_padding=clear)
        if self.delegate is not None:
            self.delegate.prepare_cuda_graph(inputs)


class _GdnDecodeGraphReplay:
    def __init__(self, bounds, delegate=None):
        self.bounds, self.delegate, self._host_views = tuple(sorted(set(bounds))), delegate, None

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def prepare_cuda_graph(self, inputs, *, clear_padding=True):
        if not self.bounds:
            if self.delegate is not None:
                self.delegate.prepare_cuda_graph(inputs)
            return
        lengths, blocks, views = inputs.sequence_lengths, inputs.kv_cache_kernel_block_id, self._host_views
        if views is None or views[0] is not blocks or views[1] is not lengths or views[2].shape != tuple(blocks.shape) or views[3].shape != tuple(lengths.shape):
            if lengths.device.type != "cpu" or lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64) or blocks.device.type != "cpu" or blocks.ndim != 2 or blocks.dtype != torch.int32 or blocks.stride(1) != 1 or blocks.shape[0] != lengths.numel():
                raise RuntimeError("GDN graph replay requires matching CPU integer length/block mirrors")
            views = self._host_views = (blocks, lengths, blocks.numpy(), lengths.numpy())
        values = views[3].tolist()
        live_batch = next((i for i, v in enumerate(values) if v == 0), len(values))
        if any(v <= 0 for v in values[:live_batch]) or any(values[live_batch:]):
            raise RuntimeError("GDN graph lengths must be positive live rows followed by zero padding")
        table = views[2]
        for pool_size, block_size in self.bounds:
            if pool_size <= 0 or block_size <= 0 or blocks.shape[1] <= 0:
                raise RuntimeError("GDN graph replay requires positive cache bounds")
            for row, length in enumerate(values[:live_batch]):
                if length // block_size >= blocks.shape[1]:
                    raise RuntimeError("GDN decode real request exceeds host block-table width")
                if not (0 < int(table[row, (length - 1) // block_size]) < pool_size and 0 < int(table[row, length // block_size]) < pool_size):
                    raise RuntimeError(f"GDN decode real request has invalid state block IDs at row {row}")
        if clear_padding and live_batch < len(values):
            inputs.sequence_lengths_plus_1_device[live_batch : len(values)].zero_()
        if self.delegate is not None:
            self.delegate.prepare_cuda_graph(inputs)


def _is_cuda_graph_forward(inputs: PyModelInputs, fmha_impl=None) -> bool:
    if torch.version.hip is not None and _fmha_supports_graph_bind(fmha_impl):
        return True
    ai = get_attention_inputs_value(inputs)
    return ai.is_cuda_graph if PyAttentionInputs in type(ai).__mro__ else any(g.is_cuda_graph for g in ai.values())


def _should_use_aiter_flydsl_gdn_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, prefill_metadata: object | None) -> bool:
    return _is_aiter_flydsl_gdn_prefill_enabled() and prefill_metadata is not None and is_aiter_flydsl_gdn_prefill_supported(q, k, v, g, beta)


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
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cu_seqlen_without_padding = (
            cu_seqlens if cu_seqlens is not None else attn_inputs.cu_seqlens_device
        )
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

    def _split_qkv_fallback(self, mixed_qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = torch.split(
            mixed_qkv,
            [self.local_num_k_heads * self.head_k_dim, self.local_num_k_heads * self.head_k_dim, self.local_num_v_heads * self.head_v_dim],
            dim=-1,
        )
        return (
            q.view(1, q.shape[0], self.local_num_k_heads, self.head_k_dim),
            k.view(1, k.shape[0], self.local_num_k_heads, self.head_k_dim),
            v.view(1, v.shape[0], self.local_num_v_heads, self.head_v_dim),
        )

    def _get_cuda_prefill_state(
        self, attn_inputs: PyAttentionInputs, attn_meta: Qwen3NextMetadata,
        cu_seqlens_without_padding: torch.Tensor, has_ssm_states: bool, context_batch_size: int,
        device: torch.device, need_initial_states: bool = True,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], bool]:
        cache, prefix_lengths_dev = attn_meta._cuda_gdn_prefill_cache, attn_inputs.prefix_lengths_device
        cache_key = (
            id(cu_seqlens_without_padding), id(attn_inputs), has_ssm_states, need_initial_states,
            context_batch_size, self.local_num_v_heads, self.head_v_dim, self.head_k_dim, self.ssm_state_dtype, device.index,
        )
        entry = cache[cache_key] if cache_key in cache else None
        if entry is not None and entry[0] is cu_seqlens_without_padding and entry[1] is attn_inputs and entry[2] is prefix_lengths_dev:
            return entry[3], entry[4], entry[5], entry[6]

        is_cg = attn_meta.is_cuda_graph or bool(attn_inputs.is_cuda_graph)
        chunk_indices = chunk_offsets = None
        if cu_seqlens_without_padding.numel() > 1:
            cu_dev = attn_inputs.cu_seqlens_device
            host_cu = host_lens = None
            if not is_cg and cu_seqlens_without_padding.ndim == 1:
                if cu_seqlens_without_padding is not cu_dev:
                    cp_info = attn_inputs.context_parallel_info
                    cp_lens = cp_info.prefill_actual_input_lengths_cpu if cp_info is not None else None
                    if cp_lens is not None and cp_lens.device.type == "cpu" and cp_lens.ndim == 1 and cp_lens.numel() + 1 == cu_seqlens_without_padding.numel():
                        host_lens = cp_lens
                else:
                    h_cu = attn_inputs.cu_seqlens
                    if h_cu is not None and h_cu.device.type == "cpu" and h_cu.ndim == 1 and h_cu.shape == cu_seqlens_without_padding.shape and h_cu.dtype == cu_seqlens_without_padding.dtype and h_cu.numel() > 0:
                        host_cu = h_cu
                    else:
                        h_in, s_in = attn_inputs.input_lengths_host, attn_inputs.input_lengths
                        if not (h_in is not None and h_in.device.type == "cpu" and h_in.numel() > 0 and (s_in is None or h_in.numel() == s_in.numel())):
                            h_in = s_in if s_in is not None and s_in.device.type == "cpu" else None
                        if h_in is not None and h_in.ndim == 1 and h_in.numel() + 1 == cu_seqlens_without_padding.numel():
                            host_lens = h_in
                if host_cu is None and host_lens is not None:
                    host_cu = torch.empty(cu_seqlens_without_padding.shape, dtype=cu_seqlens_without_padding.dtype, device="cpu")
                    host_cu[0] = 0
                    torch.cumsum(host_lens.to(dtype=host_cu.dtype), dim=0, out=host_cu[1:])
            if host_cu is not None:
                kw = {"device": cu_seqlens_without_padding.device, "dtype": cu_seqlens_without_padding.dtype, "device_cu_seqlens": cu_seqlens_without_padding}
                chunk_indices, chunk_offsets = prepare_chunk_indices_from_host(host_cu, 64, **kw), prepare_chunk_offsets_from_host(host_cu, 64, **kw)
            else:
                chunk_indices, chunk_offsets = prepare_chunk_indices(cu_seqlens_without_padding, 64), prepare_chunk_offsets(cu_seqlens_without_padding, 64)

        has_prefix, initial_states = False, None
        if has_ssm_states and context_batch_size > 0:
            hp, sp = attn_inputs.prefix_lengths_host, attn_inputs.prefix_lengths
            if not (hp is not None and hp.device.type == "cpu" and hp.numel() == context_batch_size):
                hp = sp
            has_prefix = True if (is_cg or hp is None or hp.device.type != "cpu" or hp.numel() != context_batch_size) else any(hp.reshape(-1).tolist())
            if has_prefix and need_initial_states:
                initial_states = torch.empty(context_batch_size, self.local_num_v_heads, self.head_v_dim, self.head_k_dim, device=device, dtype=self.ssm_state_dtype)

        if len(cache) >= 8:
            cache.clear()
        cache[cache_key] = (cu_seqlens_without_padding, attn_inputs, prefix_lengths_dev, chunk_indices, chunk_offsets, initial_states, has_prefix)
        return chunk_indices, chunk_offsets, initial_states, has_prefix

    def _fla_cuda(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, ssm_states: Optional[torch.Tensor],
        seq_size_per_block: int, attn_inputs: PyAttentionInputs, attn_meta: Qwen3NextMetadata,
        cu_seqlens_without_padding: torch.Tensor, precomputed_qkv: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        use_inline_ssm_init = ssm_states is not None and self.head_k_dim <= 128
        chunk_indices, chunk_offsets, initial_states, has_prefix = self._get_cuda_prefill_state(
            attn_inputs=attn_inputs, attn_meta=attn_meta, cu_seqlens_without_padding=cu_seqlens_without_padding,
            has_ssm_states=ssm_states is not None, context_batch_size=attn_inputs.input_lengths.shape[0],
            device=mixed_qkv.device, need_initial_states=not use_inline_ssm_init,
        )
        if not use_inline_ssm_init and has_prefix and ssm_states is not None and initial_states is not None:
            block_map = attn_inputs.kv_cache_kernel_block_id_device
            batch_blocks = block_map.shape[0]
            if batch_blocks > 0:
                prefix_dev = attn_inputs.prefix_lengths_device
                assert prefix_dev.shape[0] == batch_blocks
                _, head_num, v_dim, k_dim = ssm_states.shape
                dev_idx = mixed_qkv.device.index if mixed_qkv.device.index is not None else torch.cuda.current_device()
                stream, token_stride_conv = torch.cuda.current_stream(dev_idx).cuda_stream, ssm_states.stride(0)
                aligned = ((prefix_dev.data_ptr() | block_map.data_ptr() | ssm_states.data_ptr() | initial_states.data_ptr()) & 15) == 0
                fast_launch_triton_kernel(
                    load_initial_state_from_block_map_kernel,
                    ("load_initial_state", dev_idx, prefix_dev.dtype, block_map.dtype, ssm_states.dtype, initial_states.dtype, head_num, v_dim, k_dim, 64, seq_size_per_block, token_stride_conv, aligned),
                    batch_blocks, head_num, (v_dim + 63) // 64, stream,
                    (prefix_dev, block_map, ssm_states, initial_states, block_map.stride(0), head_num, v_dim, k_dim, 64, seq_size_per_block, token_stride_conv),
                )

        g, beta = fused_gdn_gating_chunk_cumsum(self.alog, a, b, self.dt_bias, cu_seqlens=cu_seqlens_without_padding, chunk_indices=chunk_indices)
        if precomputed_qkv is not None:
            query, key, value = precomputed_qkv
            use_qk_l2norm_in_kernel = False
        elif self.head_k_dim <= 256 and self.head_v_dim <= 256:
            if mixed_qkv.stride(1) != 1:
                mixed_qkv = mixed_qkv.contiguous()
            query, key, value = fused_scatter_qkv_l2norm(mixed_qkv, self.local_num_k_heads, self.local_num_v_heads, self.head_k_dim, self.head_v_dim)
            use_qk_l2norm_in_kernel = False
        else:
            query, key, value = self._split_qkv_fallback(mixed_qkv)
            use_qk_l2norm_in_kernel = True

        attn_out, _ = chunk_gated_delta_rule_cuda_with_cache_store(
            query, key, value, g, beta,
            prefix_lengths=attn_inputs.prefix_lengths_device if ssm_states is not None else None,
            block_map=attn_inputs.kv_cache_kernel_block_id_device if ssm_states is not None else None,
            ssm_states=ssm_states, seq_size_per_block=seq_size_per_block if ssm_states is not None else None,
            initial_state=initial_states, output_final_state=ssm_states is None, cu_seqlens=cu_seqlens_without_padding,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
            g_is_cumsum=True, load_ssm_init=use_inline_ssm_init and has_prefix,
        )
        return attn_out.squeeze_(0)

    def _fla(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int, attn_inputs: PyAttentionInputs, attn_meta: Qwen3NextMetadata,
        precomputed_qkv: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None, cu_seqlens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ssm_states = self._get_ssm_states(kv_cache_tensor) if kv_cache_tensor is not None else None
        cu_seqlens_without_padding = cu_seqlens if cu_seqlens is not None else attn_inputs.cu_seqlens_device
        if torch.version.hip is None and mixed_qkv.is_cuda:
            return self._fla_cuda(mixed_qkv, b, a, ssm_states, seq_size_per_block, attn_inputs, attn_meta, cu_seqlens_without_padding, precomputed_qkv=precomputed_qkv)
        g, beta = fused_gdn_gating(self.alog, a, b, self.dt_bias)
        initial_states = None
        if ssm_states is not None:
            initial_states = torch.empty(attn_inputs.input_lengths.shape[0], self.local_num_v_heads, self.head_v_dim, self.head_k_dim, device=mixed_qkv.device, dtype=self.ssm_state_dtype)
            load_initial_state_from_block_map(attn_inputs.prefix_lengths_device, attn_inputs.kv_cache_kernel_block_id_device, ssm_states, initial_states, seq_size_per_block)
        query, key, value = (scatter_qkv(mixed_qkv, self.local_num_k_heads, self.local_num_v_heads, self.head_k_dim, self.head_v_dim) if (mixed_qkv.shape[0] >= 2048 and self.head_k_dim == self.head_v_dim) else self._split_qkv_fallback(mixed_qkv))
        prefill_metadata = attn_meta.get_aiter_gdn_prefill_metadata(cu_seqlens_without_padding)
        use_aiter = _should_use_aiter_flydsl_gdn_prefill(query, key, value, g, beta, prefill_metadata)
        use_flydsl = not use_aiter and is_flydsl_chunk_gdn_enabled() and is_flydsl_chunk_gdn_shape_supported(query, key, value, beta)
        if use_aiter:
            attn_out, h, final_state = chunk_gated_delta_rule_aiter_flydsl_with_intermediate_states(
                query, key, value, g, beta, initial_state=initial_states, output_final_state=True, cu_seqlens=cu_seqlens_without_padding,
                state_dtype=torch.float32, snapshot_dtype=torch.float32, prefill_metadata=prefill_metadata, use_qk_l2norm_in_kernel=True,
            )
        elif use_flydsl:
            attn_out, final_state = chunk_gated_delta_rule_flydsl_with_cache_store(
                query, key, value, g, beta,
                prefix_lengths=attn_inputs.prefix_lengths_device if ssm_states is not None else None,
                block_map=attn_inputs.kv_cache_kernel_block_id_device if ssm_states is not None else None,
                ssm_states=ssm_states, seq_size_per_block=seq_size_per_block if ssm_states is not None else None,
                initial_state=initial_states, output_final_state=ssm_states is None, cu_seqlens=cu_seqlens_without_padding, use_qk_l2norm_in_kernel=True,
            )
        else:
            attn_out, h, final_state = chunk_gated_delta_rule(
                query, key, value, g, beta, initial_state=initial_states, output_final_state=True, cu_seqlens=cu_seqlens_without_padding,
                use_qk_l2norm_in_kernel=True, state_dtype=_select_chunk_state_dtype(query, ssm_states),
            )
        if ssm_states is not None and not use_flydsl:
            store_ssm_state_to_block_map(h, final_state, attn_inputs.prefix_lengths_device, cu_seqlens_without_padding, attn_inputs.kv_cache_kernel_block_id_device, ssm_states, seq_size_per_block, chunk_size=64)
        return attn_out.squeeze_(0)

    def _try_forward_fused_conv1d_qkv(
        self,
        mixed_qkv: torch.Tensor,
        kv_cache_tensor: Optional[torch.Tensor],
        seq_size_per_block: int,
        attn_inputs: PyAttentionInputs,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        op = _get_fused_conv1d_scatter_l2norm_op()
        if op is None or torch.version.hip is not None or not mixed_qkv.is_cuda:
            return None
        if not (
            2 <= self.linear_conv_kernel_dim <= 4 and self.head_k_dim <= 256 and self.head_v_dim <= 256
            and self.head_k_dim % 8 == 0 and self.head_v_dim % 8 == 0 and mixed_qkv.dim() == 2
            and mixed_qkv.dtype == torch.bfloat16 and mixed_qkv.stride(1) == 1 and mixed_qkv.stride(0) % 8 == 0
            and (mixed_qkv.data_ptr() & 15) == 0 and self.conv_weights.is_cuda
            and self.conv_weights.dtype in (torch.bfloat16, torch.float32) and self.conv_weights.is_contiguous()
            and self.conv_weights.shape == (self.qkv_size, self.linear_conv_kernel_dim)
        ):
            return None
        if cu_seqlens is None:
            cu_seqlens = attn_inputs.cu_seqlens_device
        if cu_seqlens is None or not cu_seqlens.is_cuda or cu_seqlens.dim() != 1 or cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous() or cu_seqlens.numel() < 1:
            return None
        batch = cu_seqlens.shape[0] - 1
        conv_states = block_map = prefix_lengths = None
        if kv_cache_tensor is not None:
            conv_states = self._get_conv_states(kv_cache_tensor)
            block_map = attn_inputs.kv_cache_kernel_block_id_device
            prefix_lengths = attn_inputs.prefix_lengths_device
            if (
                seq_size_per_block <= 0 or block_map is None or prefix_lengths is None
                or not block_map.is_cuda or block_map.dim() != 2 or block_map.dtype != torch.int32 or block_map.stride(1) != 1 or block_map.shape[0] != batch
                or not prefix_lengths.is_cuda or prefix_lengths.dim() != 1 or prefix_lengths.dtype != torch.int32 or not prefix_lengths.is_contiguous() or prefix_lengths.shape[0] != batch
                or conv_states.dtype != torch.bfloat16 or conv_states.dim() != 3 or conv_states.shape[1] < self.linear_conv_kernel_dim - 1
                or conv_states.shape[2] != self.qkv_size or conv_states.stride(2) != 1 or conv_states.stride(0) % 8 != 0 or conv_states.stride(1) % 8 != 0
                or (conv_states.data_ptr() & 15) != 0
            ):
                return None
        return op(
            x=mixed_qkv, weight=self.conv_weights, bias=None, conv_states=conv_states,
            query_start_loc=cu_seqlens, block_map=block_map, prefix_lengths=prefix_lengths,
            seq_size_per_block=int(seq_size_per_block), num_k_heads=int(self.local_num_k_heads),
            num_v_heads=int(self.local_num_v_heads), head_k_dim=int(self.head_k_dim), head_v_dim=int(self.head_v_dim), eps=1e-6,
        )

    def forward(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
        attn_inputs: PyAttentionInputs, kv_cache: Optional[LayerKVCache],
        attn_meta: Qwen3NextMetadata, cu_seqlens: Optional[torch.Tensor] = None,
        conv1d_meta: Optional[CausalConv1dMetadata] = None,
    ) -> torch.Tensor:
        kv_t = kv_cache.kv_cache_base.reshape(kv_cache.kv_cache_base.shape[0], -1) if kv_cache is not None else None
        sspb = kv_cache.seq_size_per_block if kv_cache is not None else 1
        pre = self._try_forward_fused_conv1d_qkv(mixed_qkv, kv_t, sspb, attn_inputs, cu_seqlens=cu_seqlens)
        if pre is None:
            meta = conv1d_meta if conv1d_meta is not None else attn_meta.get_prefill_conv1d_meta()
            mixed_qkv = self._conv1d(mixed_qkv, kv_t, sspb, attn_inputs, metadata=meta, cu_seqlens=cu_seqlens)
        out = self._fla(mixed_qkv, b, a, kv_t, sspb, attn_inputs, attn_meta, precomputed_qkv=pre, cu_seqlens=cu_seqlens)
        if kv_cache is not None and attn_inputs.cache_store_inputs is not None and attn_inputs.cache_store_writer is not None:
            attn_inputs.cache_store_writer.write(attn_inputs.cache_store_inputs, kv_cache)
        return out


class Qwen3NextGatedDeltaNetDecode(Qwen3NextGatedDeltaNetBase):
    is_gdn_decode: bool = True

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

    def _fla(self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, kv_cache_tensor: torch.Tensor, seq_size_per_block: int, attn_inputs: PyAttentionInputs, attn_meta: Qwen3NextMetadata) -> torch.Tensor:
        is_target_verify = self._is_target_verify(attn_inputs, attn_meta)
        batch, seq = self._get_bs_from_attenion_input(mixed_qkv, attn_inputs, is_target_verify)
        query, key, value = torch.split(
            mixed_qkv.reshape(batch, seq, self.local_num_k_heads * 2 + self.local_num_v_heads, self.head_k_dim),
            [self.local_num_k_heads, self.local_num_k_heads, self.local_num_v_heads], dim=2,
        )
        ssm_states, block_map, cache_entry = self._get_ssm_states(kv_cache_tensor), attn_inputs.kv_cache_kernel_block_id_device, None
        if torch.version.hip is not None and not is_target_verify and block_map is not None:
            state_meta = AiterFlydslGdnDecodeStateMetadata(
                block_map=block_map, host_block_map=attn_inputs.kv_cache_kernel_block_id,
                block_map_width=attn_inputs.kv_cache_kernel_block_id.shape[1],
                sequence_lengths_plus_1=attn_inputs.sequence_lengths_plus_1_device,
                seq_size_per_block=seq_size_per_block, host_sequence_lengths=attn_inputs.sequence_lengths,
                state_pool_size=ssm_states.shape[0],
            )
            ck = state_meta.cache_key(ssm_states.dtype)
            cache_entry = (
                attn_meta.aiter_flydsl_gdn_decode_indices[ck]
                if ck in attn_meta.aiter_flydsl_gdn_decode_indices
                else None
            )
            if cache_entry is None and ck not in attn_meta.aiter_flydsl_gdn_decode_unsupported:
                if is_aiter_flydsl_gdn_decode_supported(query, key, value, a, b, ssm_states, self.alog, self.dt_bias, state_metadata=state_meta, scale=None):
                    _validate_aiter_flydsl_gdn_decode_eager_state(state_meta, is_cuda_graph=attn_meta.is_cuda_graph)
                    ri, wi, inv = prepare_aiter_flydsl_gdn_decode_state_indices(state_meta)
                    cache_entry = attn_meta.aiter_flydsl_gdn_decode_indices[ck] = _AiterFlydslGdnDecodeCacheEntry(state_metadata=state_meta, read_indices=ri, write_indices=wi, invalid_row_flags=inv)
                else:
                    attn_meta.aiter_flydsl_gdn_decode_unsupported.add(ck)

        if cache_entry is not None:
            core_attn_out = aiter_flydsl_gdn_decode(
                A_log=self.alog, a=a, dt_bias=self.dt_bias, q=query, k=key, v=value, b=b, state=ssm_states,
                read_indices=cache_entry.read_indices, write_indices=cache_entry.write_indices, scale=None,
            )
        elif torch.version.hip is None:
            core_attn_out, _ = fused_recurrent_gated_delta_rule(
                q=query, k=key, v=value, g=None, beta=None, scale=None, initial_state=ssm_states, inplace_final_state=True,
                block_map=self._get_fla_block_map(attn_inputs), seq_size_per_block=seq_size_per_block,
                sequence_lengths=attn_inputs.sequence_lengths_plus_1_device, use_qk_l2norm_in_kernel=True,
                A_log=self.alog, a=a, b=b, dt_bias=self.dt_bias,
            )
        else:
            g, beta = fused_gdn_gating(self.alog, a, b, self.dt_bias)
            core_attn_out, _ = fused_recurrent_gated_delta_rule(
                q=query, k=key, v=value, g=g.view(batch, seq, self.local_num_v_heads), beta=beta.view(batch, seq, self.local_num_v_heads),
                scale=None, initial_state=ssm_states, inplace_final_state=True, block_map=self._get_fla_block_map(attn_inputs),
                seq_size_per_block=seq_size_per_block, sequence_lengths=attn_inputs.sequence_lengths_plus_1_device, use_qk_l2norm_in_kernel=True,
            )
        return core_attn_out.reshape([-1, core_attn_out.shape[2], core_attn_out.shape[3]])

    def _get_bs_from_attenion_input(self, mixed_qkv: torch.Tensor, attn_inputs: PyAttentionInputs, is_target_verify: bool) -> tuple[int, int]:
        token, _ = mixed_qkv.shape
        if not is_target_verify:
            return token, 1
        pref_n = attn_inputs.prefix_lengths.size(0)
        assert pref_n > 0 and token % pref_n == 0, f"invalid verify token={token} prefix_n={pref_n}"
        return pref_n, token // pref_n

    def forward(self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, attn_inputs: PyAttentionInputs, kv_cache: Optional[LayerKVCache], attn_meta: Qwen3NextMetadata) -> torch.Tensor:
        assert kv_cache is not None and kv_cache.kv_cache_base is not None, "kv_cache_tensor is required for decode"
        kv_t = kv_cache.kv_cache_base.reshape(kv_cache.kv_cache_base.shape[0], -1)
        is_target_verify = self._is_target_verify(attn_inputs, attn_meta)
        kv_linear_replay = kv_cache.linear_replay
        if is_target_verify and kv_linear_replay is not None:
            if attn_inputs.linear_replay is None:
                raise RuntimeError("target LINEAR replay requires round metadata")
            self._linear_replay = LinearReplay.bind(self._linear_replay, self, kv_cache, vector_gate=False, state_v_first=True)
            return self._linear_replay(mixed_qkv, a, b, attn_inputs.linear_replay)
        mixed_qkv = self._conv1d(mixed_qkv, kv_t, kv_cache.seq_size_per_block, attn_inputs, is_target_verify)
        return self._fla(mixed_qkv, b, a, kv_t, kv_cache.seq_size_per_block, attn_inputs, attn_meta)


class Qwen3NextAttention(CausalAttention):
    supports_quantized_input_forward: bool = True
    supports_skip_allreduce: bool = True

    @staticmethod
    def _qkv_gate_fusion_eligible(weights: Dict[str, torch.Tensor], linear_factory, quant_config=None) -> bool:
        return (
            (linear_factory is None or linear_factory is LinearFactory)
            and torch.version.hip is None
            and W.attn_qkv_w in weights
            and W.attn_gate_w in weights
            and weights[W.attn_qkv_w].is_cuda
            and weights[W.attn_gate_w].is_cuda
            and (W.attn_qkv_b not in weights or weights[W.attn_qkv_b] is None)
            and (W.attn_qkv_s2 not in weights or weights[W.attn_qkv_s2] is None)
            and (W.attn_qkv_i_s not in weights or weights[W.attn_qkv_i_s] is None)
            and (W.attn_qkv_w + ".fp8_storage_scale") not in weights
            and (W.attn_gate_w + ".fp8_storage_scale") not in weights
        )

    @staticmethod
    def _try_fuse_qkv_gate(
        weights: Dict[str, torch.Tensor], quant_config: Optional[object] = None
    ) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor], int, int]]:
        """Merge qkv and gate weights when their layouts are compatible."""
        qw, gw = weights[W.attn_qkv_w], weights[W.attn_gate_w]
        qs_t = weights[W.attn_qkv_s] if W.attn_qkv_s in weights else None
        gs_t = weights[W.attn_gate_s] if W.attn_gate_s in weights else None
        if qw.ndim != 2 or gw.ndim != 2:
            return None
        method, hybrid_fp8 = None, False
        if qs_t is not None or gs_t is not None:
            if quant_config is None:
                return None
            method = quant_config.get_method()
            hybrid_fp8 = method in ("W4A8_MXFP4", "modelopt_fp4") and quant_config.hybrid_attn_quant_method == "FP8_PER_BLOCK"
            if method not in ("FP8_PER_BLOCK", "W4A8_MXFP4") and not hybrid_fp8:
                return None
        allow_fp8 = method == "FP8_PER_BLOCK" or hybrid_fp8

        def _pub(mw, ms, qn, gn, dim0=True):
            weights[W.attn_qkv_w] = mw[:qn] if dim0 else mw[:, :qn]
            weights[W.attn_gate_w] = mw[qn:] if dim0 else mw[:, qn:]
            return mw, ms, qn, gn

        has_s = qs_t is not None and gs_t is not None
        s_2d = has_s and qs_t.ndim == 2 and gs_t.ndim == 2 and qw.dtype == gw.dtype and qs_t.dtype == gs_t.dtype
        e8m0 = is_deep_gemm_e8m0_used()
        if method == "W4A8_MXFP4" and s_2d and e8m0 and qw.dtype in (torch.int8, torch.uint8):
            k_full = qw.shape[1] * 2
            if (
                qs_t.dtype in (torch.float8_e8m0fnu, torch.uint8) and qw.shape[1] == gw.shape[1] and k_full % 128 == 0
                and qs_t.shape == (qw.shape[0], k_full // 32) and gs_t.shape == (gw.shape[0], k_full // 32)
            ):
                ms = torch.cat([qs_t.view(torch.uint8), gs_t.view(torch.uint8)], 0).contiguous().view(qs_t.dtype)
                return _pub(torch.cat([qw, gw], 0).contiguous(), ms, qw.shape[0], gw.shape[0])
            return None
        if allow_fp8 and s_2d and e8m0 and qw.dtype == torch.float8_e4m3fn and qw.shape[1] == gw.shape[1] and qs_t.shape[1] == gs_t.shape[1]:
            i32_ok = qs_t.dtype == torch.int32 and qs_t.shape[0] == qw.shape[0] and gs_t.shape[0] == gw.shape[0]
            f32_ok = (
                qs_t.dtype == torch.float32 and qw.shape[0] % 128 == 0 and gw.shape[0] % 128 == 0
                and qs_t.shape[0] == qw.shape[0] // 128 and gs_t.shape[0] == gw.shape[0] // 128
            )
            if not (i32_ok or f32_ok):
                return None
            qn, gn = qw.shape[0], gw.shape[0]
            mw = torch.cat([qw, gw], 0).contiguous()
            if qs_t.dtype == torch.int32:
                import deep_gemm

                ms = torch.zeros((qs_t.shape[1], deep_gemm.get_tma_aligned_size(qn + gn, qs_t.element_size())), dtype=qs_t.dtype, device=qs_t.device).T[: qn + gn]
                ms[:qn].copy_(qs_t)
                ms[qn:].copy_(gs_t)
            else:
                ms = torch.cat([qs_t, gs_t], 0).contiguous()
            return _pub(mw, ms, qn, gn)
        if allow_fp8 and s_2d and not e8m0 and qw.dtype == torch.float8_e4m3fn and qs_t.dtype == torch.float32:
            if (
                qw.shape[0] == gw.shape[0] and qs_t.shape[0] == gs_t.shape[0]
                and qw.shape[1] % 128 == 0 and gw.shape[1] % 128 == 0
                and qs_t.shape[1] == qw.shape[1] // 128 and gs_t.shape[1] == gw.shape[1] // 128
            ):
                qn, gn, k, sk, qsn, gsn = qw.shape[1], gw.shape[1], qw.shape[0], qs_t.shape[0], qs_t.shape[1], gs_t.shape[1]
                mnk = torch.cat([qw.reshape(qn, k), gw.reshape(gn, k)], 0).contiguous()
                msnk = torch.cat([qs_t.reshape(qsn, sk), gs_t.reshape(gsn, sk)], 0).contiguous()
                weights[W.attn_qkv_w], weights[W.attn_gate_w] = mnk[:qn].reshape(k, qn), mnk[qn:].reshape(k, gn)
                return mnk.reshape(k, qn + gn), msnk.reshape(sk, qsn + gsn), qn, gn
            return None
        if qs_t is None and gs_t is None and qw.dtype in (torch.bfloat16, torch.float16) and gw.dtype == qw.dtype and qw.shape[0] == gw.shape[0]:
            return _pub(torch.cat([qw, gw], 1).contiguous(), None, qw.shape[1], gw.shape[1], dim0=False)
        return None

    def __init__(
        self, attn_config: AttentionConfigs, parallelism_config: ParallelismConfig, weights: Dict[str, torch.Tensor],
        layernorm_eps: float, quant_config: Optional[object] = None, hw_kernel_config: Optional["HWKernelConfig"] = None, linear_factory=None,
    ):
        merged = self._try_fuse_qkv_gate(weights, quant_config) if self._qkv_gate_fusion_eligible(weights, linear_factory, quant_config) else None
        self._qkv_gate_fused = merged is not None
        if self._qkv_gate_fused:
            merged_w, merged_s, qkv_size, gate_size = merged
            nn.Module.__init__(self)
            self.linear_factory, self.layer_idx, self.parallelism_config = (linear_factory or LinearFactory), 0, parallelism_config
            self.tp_size, self.head_num = parallelism_config.get_attn_tp_size(), attn_config.head_num
            self.num_key_value_groups = attn_config.head_num // attn_config.kv_head_num
            self.head_dim = attn_config.size_per_head
            self.q_size, self._qkv_size, self._gate_size = attn_config.head_num * self.head_dim, qkv_size, gate_size
            self.qkv_gate_proj = self.linear_factory.create_linear(weight=merged_w, bias=None, weight_scales=merged_s, quant_config=quant_config, hw_kernel_config=hw_kernel_config)
            self.qkv_proj = self.gate = None
            self.o_proj = self.linear_factory.create_linear_from_weights(
                weights, W.attn_o_w, W.attn_o_s, W.attn_o_b, quant_config=quant_config, hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.attn_o_s2, input_scale_key=W.attn_o_i_s,
            )
            self.cache_scale_len = 1024
            self.o_proj.maybe_cache_quant_scale(self.cache_scale_len)
            self.qk_fuse_norm = (
                FusedQKRMSNorm(weights[W.q_ln_gamma], weights[W.k_ln_gamma], attn_config.head_num, attn_config.kv_head_num, attn_config.size_per_head, layernorm_eps)
                if W.q_ln_gamma in weights and W.k_ln_gamma in weights else None
            )
        else:
            super().__init__(attn_config, parallelism_config, weights, layernorm_eps, quant_config, hw_kernel_config=hw_kernel_config, linear_factory=linear_factory)
            self._qkv_size = self._gate_size = 0
            self.qkv_gate_proj = None
            self.gate = self.linear_factory.create_linear_from_weights(
                weights, W.attn_gate_w, W.attn_gate_s, None, quant_config, hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.attn_gate_s2, input_scale_key=W.attn_gate_i_s,
            )

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        if m <= 0:
            return False
        if self._qkv_gate_fused:
            return bool(self.qkv_gate_proj.supports_forward_quantized_ue8m0(m, k))
        return bool(self.qkv_proj.supports_forward_quantized_ue8m0(m, k) and self.gate.supports_forward_quantized_ue8m0(m, k))

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        if m <= 0:
            return False
        if self._qkv_gate_fused:
            return bool(self.qkv_gate_proj.supports_forward_quantized_fp32(m, k))
        return bool(self.qkv_proj.supports_forward_quantized_fp32(m, k) and (self.gate.supports_forward_quantized_fp32(m, k) or self.needs_quantized_bf16_input))

    @property
    def needs_quantized_bf16_input(self) -> bool:
        return bool(not self._qkv_gate_fused and not self.gate.supports_quantized_forward)

    def _try_forward_fused_qk_norm_rope_fp8(
        self, raw_qkv: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_impl: FMHAImplBase
    ) -> Optional[torch.Tensor]:
        if self.qk_fuse_norm is None or not self.qk_fuse_norm.supports_split_qkv or self.qk_fuse_norm.enable_pdl or raw_qkv.ndim != 2:
            return None
        ac = fmha_impl.attn_configs
        if ac is None or ac.head_num != self.qk_fuse_norm.head_num or ac.kv_head_num != self.qk_fuse_norm.kv_head_num or ac.size_per_head != self.qk_fuse_norm.size_per_head:
            return None
        exp_qkv = (ac.head_num + 2 * ac.kv_head_num) * ac.size_per_head
        if raw_qkv.size(1) < exp_qkv or (self._qkv_gate_fused and self._qkv_size != exp_qkv):
            return None
        qw, kw = self.qk_fuse_norm.q_weight, self.qk_fuse_norm.k_weight
        for w in (qw, kw):
            if not w.is_cuda or w.device != raw_qkv.device or w.dtype != raw_qkv.dtype or w.ndim != 1 or w.numel() != ac.size_per_head or not w.is_contiguous():
                return None
        return fmha_impl.forward_with_qk_norm(raw_qkv, kv_cache, qw, kw, float(self.qk_fuse_norm.eps), qk_norm_plus_one=False)

    def _forward_qkv_gate(
        self, qkv_gate: torch.Tensor, kv_cache: Optional[LayerKVCache], fmha_impl: FMHAImplBase
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = qkv_gate[..., self._qkv_size :]
        attn_output = self._try_forward_fused_qk_norm_rope_fp8(qkv_gate, kv_cache, fmha_impl)
        if attn_output is None:
            if self.qk_fuse_norm is not None and qkv_gate.ndim == 2 and self.qk_fuse_norm.supports_split_qkv:
                qkv = self.qk_fuse_norm.forward_split_qkv(qkv_gate, self._qkv_size)
            else:
                qkv = qkv_gate[..., : self._qkv_size].contiguous()
                if self.qk_fuse_norm is not None:
                    qkv = self.qk_fuse_norm(qkv)
            attn_output = fmha_impl.forward(qkv, kv_cache, self.layer_idx)
        return attn_output, gate

    def _finish_gate_proj(self, attn_output: torch.Tensor, gate: torch.Tensor, lead_shape, skip_allreduce: bool) -> torch.Tensor:
        output = fused_gate_ue8m0_quant_project(attn_output.reshape(*lead_shape, -1).contiguous(), gate, self.o_proj, activation="sigmoid")
        if not skip_allreduce and self.tp_size > 1:
            output = all_reduce(output, group=Group.TP)
        return output

    def _forward_quantized_pair(
        self, x_fp8: torch.Tensor, x_scales: torch.Tensor, fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache], x_bf16: Optional[torch.Tensor] = None, skip_allreduce: bool = False,
    ) -> torch.Tensor:
        if self._qkv_gate_fused:
            attn_output, gate = self._forward_qkv_gate(self.qkv_gate_proj.forward_quantized(x_fp8, x_scales), kv_cache, fmha_impl)
        else:
            qkv = self.qkv_proj.forward_quantized(x_fp8, x_scales)
            gate = self.gate(x_bf16) if x_bf16 is not None else self.gate.forward_quantized(x_fp8, x_scales)
            attn_output = self._try_forward_fused_qk_norm_rope_fp8(qkv, kv_cache, fmha_impl)
            if attn_output is None:
                if self.qk_fuse_norm is not None:
                    qkv = self.qk_fuse_norm(qkv)
                attn_output = fmha_impl.forward(qkv, kv_cache, self.layer_idx)
        return self._finish_gate_proj(attn_output, gate, (x_fp8.shape[0],), skip_allreduce)

    def forward_quantized_input(
        self, x_fp8: torch.Tensor, x_scales: torch.Tensor, fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache], attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(), x_bf16: Optional[torch.Tensor] = None, skip_allreduce: bool = False,
    ) -> torch.Tensor:
        return self._forward_quantized_pair(x_fp8, x_scales, fmha_impl, kv_cache, x_bf16=x_bf16, skip_allreduce=skip_allreduce)

    def forward(
        self, hidden_states: torch.Tensor, fmha_impl: FMHAImplBase, kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs], attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        skip_allreduce: bool = False, *, x_fp8: Optional[torch.Tensor] = None, x_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_fp8 is not None and x_scales is not None:
            return self._forward_quantized_pair(
                x_fp8, x_scales, fmha_impl, kv_cache,
                x_bf16=hidden_states if self.needs_quantized_bf16_input else None, skip_allreduce=skip_allreduce,
            )
        if (
            hidden_states.ndim == 2 and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
            and (
                self.supports_forward_quantized_ue8m0(hidden_states.shape[0], hidden_states.shape[1])
                or (not self._qkv_gate_fused and self.supports_forward_quantized_fp32(hidden_states.shape[0], hidden_states.shape[1]))
            )
        ):
            proj = self.qkv_gate_proj if self._qkv_gate_fused else self.qkv_proj
            x_fp8, x_scales = proj.quantize_input(hidden_states)
            return self._forward_quantized_pair(
                x_fp8, x_scales, fmha_impl, kv_cache,
                x_bf16=hidden_states if self.needs_quantized_bf16_input else None, skip_allreduce=skip_allreduce,
            )
        if self._qkv_gate_fused:
            attn_output, gate = self._forward_qkv_gate(self.qkv_gate_proj(hidden_states), kv_cache, fmha_impl)
            return self._finish_gate_proj(attn_output, gate, hidden_states.shape[:-1], skip_allreduce)
        gate = self.gate(hidden_states)
        return super().forward(hidden_states, fmha_impl, kv_cache, gate, skip_allreduce=skip_allreduce)


class Qwen3NextGatedDeltaNet(nn.Module):
    supports_quantized_input_forward: bool = True
    supports_skip_allreduce: bool = True
    needs_quantized_bf16_input: bool = True
    tp_all_reduce = staticmethod(all_reduce)

    def __init__(
        self, linear_attn_config: LinearAttentionConfig, parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor], layernorm_eps: float, quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None, norm_activation: Optional[str] = None, linear_factory=None,
    ):
        super().__init__()
        self.linear_factory, self.linear_attn_config, self.parallelism_config = (linear_factory or LinearFactory), linear_attn_config, parallelism_config
        self.weights, self.quant_config = weights, quant_config
        self.head_k_dim, self.head_v_dim = linear_attn_config.linear_key_head_dim, linear_attn_config.linear_value_head_dim
        attn_tp = parallelism_config.get_attn_tp_size()
        self.local_num_k_heads = linear_attn_config.linear_num_key_heads // attn_tp
        self.local_num_v_heads = linear_attn_config.linear_num_value_heads // attn_tp
        self.num_key_value_heads = self.local_num_v_heads // self.local_num_k_heads

        qkvz_w, ba_w = weights[W.linear_attn_qkvz_w], weights[W.linear_attn_ba_w]
        _is_rocm = torch.version.hip is not None
        rocm_swizzle = _is_rocm and hw_kernel_config is not None and hw_kernel_config.use_swizzleA
        rocm_safe = not rocm_swizzle or can_fuse_swizzled_kn(qkvz_w, ba_w)
        qkvz_is_bf16 = weights.get(W.linear_attn_qkvz_s) is None
        self._qkvz_ba_fused = qkvz_is_bf16 and rocm_safe
        if qkvz_is_bf16 and rocm_swizzle and not rocm_safe:
            _warn_qkvz_ba_swizzle_fallback(tuple(qkvz_w.shape), tuple(ba_w.shape))

        if self._qkvz_ba_fused:
            self._qkvz_size, self._ba_size = qkvz_w.shape[1], ba_w.shape[1]
            if _is_rocm:
                fused_w = torch.cat([qkvz_w.t(), ba_w.t()], dim=0).t()
            else:
                fused_w = torch.empty(qkvz_w.shape[0], self._qkvz_size + self._ba_size, dtype=qkvz_w.dtype, device=qkvz_w.device)
                fused_w[:, : self._qkvz_size].copy_(qkvz_w)
                fused_w[:, self._qkvz_size :].copy_(ba_w)
            weights[W.linear_attn_qkvz_w], weights[W.linear_attn_ba_w] = fused_w[:, : self._qkvz_size], fused_w[:, self._qkvz_size :]
            del qkvz_w, ba_w
            self.in_proj_fused = self.linear_factory.create_linear(fused_w, None, None, quant_config, hw_kernel_config=hw_kernel_config)
            self.in_proj_qkvz = self.in_proj_ba = None
        else:
            self.in_proj_qkvz = self.linear_factory.create_linear_from_weights(
                weights, W.linear_attn_qkvz_w, W.linear_attn_qkvz_s, None, quant_config,
                hw_kernel_config=hw_kernel_config, weight_scale_2_key=W.linear_attn_qkvz_s2, input_scale_key=W.linear_attn_qkvz_i_s,
            )
            ba_hw_cfg = None if (rocm_swizzle and not should_swizzle_linear_attn_ba(ba_w)) else hw_kernel_config
            self.in_proj_ba = self.linear_factory.create_linear_from_weights(weights, W.linear_attn_ba_w, None, None, quant_config, hw_kernel_config=ba_hw_cfg)
            self.in_proj_ba.enable_skinny_gemm()
            self.in_proj_fused = None

        self.prefill_gdn = Qwen3NextGatedDeltaNetPrefill(linear_attn_config, parallelism_config, weights)
        self.decode_gdn = Qwen3NextGatedDeltaNetDecode(linear_attn_config, parallelism_config, weights)
        self.norm = RmsNormGated(weights[W.linear_attn_norm_w], eps=layernorm_eps, group_size=linear_attn_config.linear_value_head_dim, activation=norm_activation or "silu")
        self.out_proj = self.linear_factory.create_linear_from_weights(
            weights, W.linear_attn_out_w, W.linear_attn_out_s, None, quant_config,
            hw_kernel_config=hw_kernel_config, weight_scale_2_key=W.linear_attn_out_s2, input_scale_key=W.linear_attn_out_i_s,
        )
        self._ba_input_ready = self._ba_output_ready = self._w_ba_full = None
        self.tp_all_reduce = all_reduce

    def _ensure_ba_events(self) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        if self._ba_input_ready is None:
            self._ba_input_ready = torch.cuda.Event()
        if self._ba_output_ready is None:
            self._ba_output_ready = torch.cuda.Event()
        return self._ba_input_ready, self._ba_output_ready

    def clone_for_cuda_graph(self) -> "Qwen3NextGatedDeltaNet":
        clone = copy.copy(self)
        clone._parameters, clone._buffers, clone._modules = self._parameters.copy(), self._buffers.copy(), self._modules.copy()
        clone._ba_input_ready = clone._ba_output_ready = None
        return clone

    def _input_project(self, hidden_states: torch.Tensor, *, x_fp8: Optional[torch.Tensor] = None, x_scales: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x_fp8 is not None and x_scales is not None and not self._qkvz_ba_fused and self.in_proj_qkvz is not None and self.in_proj_ba is not None:
            return self.in_proj_qkvz.forward_quantized(x_fp8, x_scales), self.in_proj_ba(hidden_states)
        if self._qkvz_ba_fused:
            fused = self.in_proj_fused(hidden_states)
            return fused[..., : self._qkvz_size], fused[..., self._qkvz_size :]
        return self.in_proj_qkvz(hidden_states), self.in_proj_ba(hidden_states)

    def fix_query_key_value_ordering(self, mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_ch = self.head_k_dim * self.local_num_k_heads * 2 + self.head_v_dim * self.local_num_v_heads
        mixed_qkv, z = torch.split(mixed_qkvz, [qkv_ch, self.head_v_dim * self.local_num_v_heads], dim=1)
        b, a = torch.split(mixed_ba, [self.local_num_v_heads, self.local_num_v_heads], dim=1)
        return mixed_qkv, z, b, a

    def _forward_cp_prefill(self, mixed_qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor, attention_inputs: PyAttentionInputs, kv_cache: Optional[LayerKVCache], attn_meta: Qwen3NextMetadata) -> torch.Tensor:
        cp_info = attention_inputs.context_parallel_info
        full_packed = all_gather(torch.cat([mixed_qkv, b, a], dim=-1), group=Group.TP)[cp_info.prefill_qkv_restore_indice[cp_info.prefill_qkv_padding_mask == 1]]
        qkv_dim, b_dim = mixed_qkv.shape[-1], b.shape[-1]
        full_attn_out = self.prefill_gdn(
            full_packed[:, :qkv_dim].contiguous(), full_packed[:, qkv_dim : qkv_dim + b_dim].contiguous(),
            full_packed[:, qkv_dim + b_dim :].contiguous(), attention_inputs, kv_cache, attn_meta,
            cu_seqlens=attn_meta.full_prefill_cu_seqlens, conv1d_meta=attn_meta.full_prefill_conv1d_meta,
        )
        local_attn_out = torch.zeros(z.shape[0], *full_attn_out.shape[1:], device=full_attn_out.device, dtype=full_attn_out.dtype)
        local_attn_out[attn_meta.cp_local_valid_mask] = full_attn_out[attn_meta.cp_local_extract_indices]
        return self._output_project(local_attn_out, z)

    def _output_project(self, attn_output, gate):
        value = attn_output.reshape(-1, self.local_num_v_heads * self.head_v_dim)
        q4 = _get_qwen4_prefill_gated_norm_cls()
        if RmsNormGated not in type(self.norm).__mro__ and (q4 is None or q4 not in type(self.norm).__mro__):
            return self.out_proj(self.norm(value, gate))
        native_norm = self.norm.native
        has_hooks = (
            bool(torch.nn.modules.module._global_forward_pre_hooks) or bool(torch.nn.modules.module._global_forward_hooks)
            or RmsNormGated.forward is not _ORIG_RMS_NORM_GATED_FORWARD or not _module_has_no_hooks_or_overrides(self.norm, ("forward",))
            or (native_norm is not None and not _module_has_no_hooks_or_overrides(native_norm, ("forward",))) or not _module_has_no_hooks_or_overrides(self.out_proj, ("forward",))
        )
        if not has_hooks:
            return self.norm.forward_project(value, gate, self.out_proj)
        return self.out_proj(self.norm(value, gate))

    def _qkvz_supports_quantized(self, mode: str, m: int, k: int) -> bool:
        if m <= 0 or self._qkvz_ba_fused or self.in_proj_qkvz is None or self.in_proj_ba is None:
            return False
        return bool(self.in_proj_qkvz.supports_forward_quantized_ue8m0(m, k) if mode == "ue8m0" else (mode == "fp32" and self.in_proj_qkvz.supports_forward_quantized_fp32(m, k)))

    def can_use_replicated_ba_weight(self) -> bool:
        if self._qkvz_ba_fused or LinearBase not in type(self.in_proj_ba).__mro__ or self.in_proj_ba.bias is not None:
            return False
        w = self.in_proj_ba.weight
        return bool(w is not None and w.is_cuda and w.dtype == torch.bfloat16 and w.ndim == 2 and w.shape[0] == 2 * self.local_num_v_heads)

    def get_replicated_ba_weight(self) -> torch.Tensor:
        if self._w_ba_full is not None:
            return self._w_ba_full
        w_local = self.in_proj_ba.weight.contiguous()
        if self.parallelism_config.get_attn_tp_size() <= 1:
            self._w_ba_full = w_local
            return w_local
        import torch.distributed as dist
        from rtp_llm.models_py.distributed.nvlink_fused_ar import _resolve_tp_group
        tp_group = _resolve_tp_group()
        ws = dist.get_world_size(tp_group)
        if ws <= 1:
            self._w_ba_full = w_local
            return w_local
        w_full = torch.empty((ws * w_local.shape[0], w_local.shape[1]), dtype=w_local.dtype, device=w_local.device)
        dist.all_gather_into_tensor(w_full, w_local, group=tp_group)
        self._w_ba_full = w_full
        return w_full

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return self._qkvz_supports_quantized("ue8m0", m, k)

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return self._qkvz_supports_quantized("fp32", m, k)

    def _validate_forward_inputs(self, attention_inputs: Optional[PyAttentionInputs], attn_meta: Qwen3NextMetadata) -> None:
        assert attention_inputs is not None, "attention_inputs is required"
        assert attention_inputs.is_target_verify or not attention_inputs.is_prefill or attn_meta.get_prefill_conv1d_meta() is not None or attn_meta.is_cp_linear_attn, "prefill_conv1d_meta is required for prefill"

    @staticmethod
    def _wait_ba_event(ba_ready_event: Optional[torch.cuda.Event], device: torch.device, ba_waited: Optional[list[bool]]) -> None:
        if ba_ready_event is not None and not (ba_waited is not None and ba_waited[0]):
            ba_ready_event.wait(torch.cuda.current_stream(device))
            if ba_waited is not None:
                ba_waited[0] = True

    def _prepare_fused_gdn_target(self, kv_cache: Optional[LayerKVCache], decode_gdn_methods: tuple[str, ...]) -> Optional[tuple[Qwen3NextGatedDeltaNetDecode, int, int]]:
        if kv_cache is None or kv_cache.kv_cache_base is None:
            return None
        dg = self.decode_gdn
        if Qwen3NextGatedDeltaNetDecode not in type(dg).__mro__ or dg.head_k_dim != 128 or dg.head_v_dim != 128 or self.head_v_dim != 128 or not _module_has_no_hooks_or_overrides(self, ("_forward_from_projected", "_output_project")) or not _module_has_no_hooks_or_overrides(dg, decode_gdn_methods):
            return None
        nk, nv = dg.local_num_k_heads, dg.local_num_v_heads
        return (dg, nk, nv) if nk > 0 and nv >= nk and nv % nk == 0 and self.local_num_v_heads == nv else None

    @staticmethod
    def _ok_dev_tensor(t, dev, dtypes, ndim=None, shape=None, stride_last=None, contig=False) -> bool:
        return (
            t is not None and t.is_cuda and t.device == dev and t.dtype in dtypes and not t.requires_grad
            and (ndim is None or t.ndim == ndim) and (shape is None or t.shape == shape)
            and (stride_last is None or t.stride(-1) == stride_last) and (not contig or t.is_contiguous())
        )

    def _validate_fused_gdn_common(self, dg, mixed_qkv, z, b, a, kv_cache, batch: int, seq: int, nk: int, nv: int):
        if self.norm is None or self.out_proj is None or mixed_qkv.dtype not in (torch.bfloat16, torch.float16) or z.dtype != mixed_qkv.dtype:
            return None
        dev, channels, out_k, m, sdt = mixed_qkv.device, (2 * nk + nv) * 128, nv * 128, batch * seq, (torch.bfloat16, torch.float16, torch.float32)
        if not self._ok_dev_tensor(mixed_qkv, dev, (mixed_qkv.dtype,), 2, (m, channels), 1) or not self._ok_dev_tensor(z, dev, (mixed_qkv.dtype,), 2, (m, out_k), 1):
            return None
        if any(gt.ndim not in (2, 3) or not self._ok_dev_tensor(gt, dev, sdt, None, (m, nv) if gt.ndim == 2 else (batch, seq, nv), 1) for gt in (a, b)):
            return None
        alog, dt_bias = dg.alog, dg.dt_bias
        if any(not self._ok_dev_tensor(vec, dev, sdt, 1, (nv,), 1) for vec in (alog, dt_bias)):
            return None
        kv_t = kv_cache.kv_cache_base.reshape(kv_cache.kv_cache_base.shape[0], -1)
        ssm = dg._get_ssm_states(kv_t)
        if not self._ok_dev_tensor(ssm, dev, (torch.float32, torch.bfloat16, torch.float16), 4) or ssm.shape[0] <= 0 or ssm.shape[1:] != (nv, 128, 128) or ssm.stride()[1:] != (128 * 128, 128, 1):
            return None
        nr = _resolve_gdn_fused_norm_and_consumer(self.norm, self.out_proj, m, out_k, mixed_qkv.dtype, dev)
        return (dev, channels, alog, dt_bias, kv_t, ssm, *nr) if nr is not None else None

    def _try_forward_linear_replay_norm_quant(
        self, mixed_qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
        attention_inputs: PyAttentionInputs, kv_cache: Optional[LayerKVCache], attn_meta: Qwen3NextMetadata,
        *, ba_ready_event: Optional[torch.cuda.Event] = None, ba_waited: Optional[list[bool]] = None,
    ) -> Optional[torch.Tensor]:
        op = _get_gdn_linear_replay_norm_quant_op()
        if torch.version.hip is not None or kv_cache is None or attention_inputs is None or op is None:
            return None
        lc = kv_cache.linear_replay
        if lc is None:
            return None
        ri = attention_inputs.linear_replay
        if ri is None:
            return None
        target = self._prepare_fused_gdn_target(kv_cache, ("forward", "_conv1d", "_fla", "_get_ssm_states", "_get_conv_states", "_is_target_verify"))
        if target is None or not target[0]._is_target_verify(attention_inputs, attn_meta) or kv_cache.group_id < 0:
            return None
        dg, nk, nv = target
        dev, slot_ids, m = mixed_qkv.device, ri.slot_ids, int(mixed_qkv.shape[0])
        if not self._ok_dev_tensor(slot_ids, dev, (torch.int32,), 1, stride_last=1):
            return None
        batch = int(slot_ids.numel())
        if batch <= 0 or batch > 65535 or nv > 65535 or m <= 0 or (m % batch) != 0:
            return None
        seq = m // batch
        common = self._validate_fused_gdn_common(dg, mixed_qkv, z, b, a, kv_cache, batch, seq, nk, nv)
        if common is None:
            return None
        dev, channels, alog, dt_bias, kv_t, ssm, norm_w, norm_eps, is_sigmoid, fp8_consumer = common
        if fp8_consumer is not None and not fp8_consumer.scale_ue8m0:
            fp8_consumer = None
        cw = dg.conv_weights
        if not self._ok_dev_tensor(cw, dev, (torch.bfloat16, torch.float16, torch.float32), 2) or cw.shape[0] != channels or not (2 <= cw.shape[1] <= 8):
            return None
        cs = dg._get_conv_states(kv_t)
        if not self._ok_dev_tensor(cs, dev, (mixed_qkv.dtype,), 3, (int(ssm.shape[0]), int(cw.shape[1]) - 1, channels), 1) or cs.stride(1) != channels:
            return None
        if lc.u is None or lc.u.ndim != 4 or lc.u.shape[0] <= 0 or lc.u.shape[1] <= 0 or not (1 <= seq <= int(lc.u.shape[1])):
            return None
        ns, cap, gid = int(lc.u.shape[0]), int(lc.u.shape[1]), kv_cache.group_id
        if any(not self._ok_dev_tensor(buf, dev, (dt,), len(shp), shp, contig=True) for buf, dt, shp in ((lc.k, torch.float32, (ns, cap, nk, 128)), (lc.u, torch.float32, (ns, cap, nv, 128)), (lc.g, torch.float32, (ns, cap, nv, 1)), (lc.conv_inputs, cs.dtype, (ns, cap, channels)))):
            return None
        if any(not self._ok_dev_tensor(rt, dev, (torch.int32,), 1, (batch,), 1) for rt in (ri.prev_accept_lengths, ri.history_valid_lengths, ri.init_kinds)):
            return None
        if any(not self._ok_dev_tensor(bt, dev, (torch.int32,), 2, stride_last=1) or bt.shape[0] <= gid or bt.shape[1] != batch for bt in (ri.state_read_block_ids, ri.active_block_ids)):
            return None
        self._wait_ba_event(ba_ready_event, dev, ba_waited)
        y_fp8, y_scales, y_out = op(
            mixed_qkv, z, a, b, cw, alog, dt_bias, norm_w, ssm, cs, lc.k, lc.u, lc.g, lc.conv_inputs,
            slot_ids, ri.state_read_block_ids[gid], ri.active_block_ids[gid], ri.prev_accept_lengths,
            ri.history_valid_lengths, ri.init_kinds, nk, nv, 128,
            scale=0.0, norm_eps=norm_eps, is_sigmoid=is_sigmoid, output_ue8m0=(fp8_consumer is not None), use_qk_l2norm=True,
        )
        return fp8_consumer.forward_quantized(y_fp8, y_scales) if fp8_consumer is not None else self.out_proj(y_out)

    def _try_forward_fused_decode_norm_quant(
        self, mixed_qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
        attention_inputs: PyAttentionInputs, kv_cache: Optional[LayerKVCache], attn_meta: Qwen3NextMetadata,
        *, ba_ready_event: Optional[torch.cuda.Event] = None, ba_waited: Optional[list[bool]] = None,
    ) -> Optional[torch.Tensor]:
        op = _get_gdn_fused_recurrent_norm_quant_op()
        if torch.version.hip is not None or op is None or kv_cache is None or kv_cache.seq_size_per_block <= 0:
            return None
        target = self._prepare_fused_gdn_target(kv_cache, ("forward", "_conv1d", "_fla", "_get_ssm_states", "_get_conv_states", "_get_fla_block_map", "_is_target_verify", "_get_bs_from_attenion_input"))
        if target is None:
            return None
        dg, nk, nv = target
        is_verify = dg._is_target_verify(attention_inputs, attn_meta)
        if is_verify and (kv_cache.linear_replay is not None or attention_inputs.linear_replay is not None):
            return None
        batch, seq = dg._get_bs_from_attenion_input(mixed_qkv, attention_inputs, is_verify)
        total_heads = batch * nv
        if not ((seq == 1 and 1 <= batch <= 8 and total_heads <= 384) or (seq > 1 and is_sm90() and 2 <= seq <= 8 and batch <= 32 and total_heads >= _GDN_VERIFY_MIN_HEADS) or (seq > 1 and not is_sm90() and 2 <= seq <= 9 and 1 <= batch <= 128 and total_heads <= 8192)):
            return None
        common = self._validate_fused_gdn_common(dg, mixed_qkv, z, b, a, kv_cache, batch, seq, nk, nv)
        if common is None:
            return None
        dev, _, alog, dt_bias, kv_t, ssm, norm_w, norm_eps, is_sigmoid, fp8_consumer = common
        bm, sl = dg._get_fla_block_map(attention_inputs), attention_inputs.sequence_lengths_plus_1_device
        if (
            bm is None or not bm.is_cuda or bm.device != dev or bm.dtype != torch.int32 or bm.ndim != 2 or bm.shape[0] < batch or bm.shape[1] < 1 or bm.stride(1) != 1
            or sl is None or not sl.is_cuda or sl.device != dev or sl.dtype != torch.int32 or sl.ndim != 1 or sl.shape[0] < batch or sl.stride(0) != 1
        ):
            return None
        conv_out = dg._conv1d(mixed_qkv, kv_t, kv_cache.seq_size_per_block, attention_inputs, is_verify)
        if conv_out.stride(-1) != 1:
            conv_out = conv_out.contiguous()
        q, k, v = torch.split(conv_out.reshape(batch, seq, 2 * nk + nv, 128), [nk, nk, nv], dim=2)
        self._wait_ba_event(ba_ready_event, dev, ba_waited)
        scale_fp32 = fp8_consumer is not None and not fp8_consumer.scale_ue8m0
        kw: Dict[str, Any] = {"scale": 0.0, "norm_eps": norm_eps, "is_sigmoid": is_sigmoid, "output_ue8m0": (fp8_consumer is not None and not scale_fp32), "use_qk_l2norm": True}
        if scale_fp32:
            kw["output_fp32_scale"] = True
        if is_sm90():
            kw["sm90_split_occupancy"] = True
        y_fp8, y_scales, y_out = op(q, k, v, z, a, b, alog, dt_bias, ssm, bm, sl, norm_w, kv_cache.seq_size_per_block, **kw)
        return fp8_consumer.forward_quantized(y_fp8, y_scales) if fp8_consumer is not None else self.out_proj(y_out)

    def _forward_from_projected(
        self, projected_qkvz: torch.Tensor, projected_ba: torch.Tensor, attention_inputs: PyAttentionInputs,
        kv_cache: Optional[LayerKVCache], attn_meta: Qwen3NextMetadata, *,
        ba_ready_event: Optional[torch.cuda.Event] = None, ba_waited: Optional[list[bool]] = None, skip_allreduce: bool = False,
    ) -> torch.Tensor:
        mixed_qkv, z, b, a = self.fix_query_key_value_ordering(projected_qkvz, projected_ba)
        if attention_inputs.is_prefill and not attn_meta.is_target_verify:
            self._wait_ba_event(ba_ready_event, mixed_qkv.device, ba_waited)
            if attn_meta.is_cp_linear_attn:
                return self._forward_cp_prefill(mixed_qkv, z, b, a, attention_inputs, kv_cache, attn_meta)
            attn_out = self._output_project(self.prefill_gdn(mixed_qkv, b, a, attention_inputs, kv_cache, attn_meta), z)
        else:
            fused = self._try_forward_linear_replay_norm_quant(
                mixed_qkv, z, b, a, attention_inputs, kv_cache, attn_meta, ba_ready_event=ba_ready_event, ba_waited=ba_waited
            )
            if fused is None:
                fused = self._try_forward_fused_decode_norm_quant(
                    mixed_qkv, z, b, a, attention_inputs, kv_cache, attn_meta, ba_ready_event=ba_ready_event, ba_waited=ba_waited
                )
            if fused is not None:
                attn_out = fused
            else:
                Qwen3NextGatedDeltaNet._wait_ba_event(ba_ready_event, mixed_qkv.device, ba_waited)
                attn_out = self._output_project(self.decode_gdn(mixed_qkv, b, a, attention_inputs, kv_cache, attn_meta), z)
        if not skip_allreduce and self.parallelism_config.get_attn_tp_size() > 1:
            attn_out = self.tp_all_reduce(attn_out, group=Group.TP)
        return attn_out

    def forward(self, hidden_states: torch.Tensor, fmha_impl: FMHAImplBase, kv_cache: Optional[LayerKVCache], attention_inputs: Optional[PyAttentionInputs], attn_meta: Qwen3NextMetadata, skip_allreduce: bool = False, *, x_fp8: Optional[torch.Tensor] = None, x_scales: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._validate_forward_inputs(attention_inputs, attn_meta)
        pqkvz, pba = self._input_project(hidden_states, x_fp8=x_fp8, x_scales=x_scales)
        return self._forward_from_projected(pqkvz, pba, attention_inputs, kv_cache, attn_meta, skip_allreduce=skip_allreduce)

    def forward_quantized_input(
        self, x_fp8: torch.Tensor, x_scales: torch.Tensor, fmha_impl: FMHAImplBase, kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs] = None, attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        x_bf16: Optional[torch.Tensor] = None, skip_allreduce: bool = False, precomputed_ba: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_forward_inputs(attention_inputs, attn_meta)
        if precomputed_ba is not None:
            assert not self._qkvz_ba_fused and self.in_proj_qkvz is not None, "precomputed_ba requires separate in_proj_qkvz"
            return self._forward_from_projected(self.in_proj_qkvz.forward_quantized(x_fp8, x_scales), precomputed_ba, attention_inputs, kv_cache, attn_meta, skip_allreduce=skip_allreduce)
        assert x_bf16 is not None, "x_bf16 is required"
        if (
            x_bf16.is_cuda and _supports_cuda_side_stream_overlap() and x_bf16.ndim == 2 and 1 <= x_bf16.shape[0] <= 1024
            and not self._qkvz_ba_fused and self.in_proj_ba is not None and attention_inputs is not None
            and attn_meta is not None and (not attention_inputs.is_prefill or attn_meta.is_target_verify)
        ):
            in_ev, out_ev = self._ensure_ba_events()
            _, out = _run_on_side_stream(
                in_ev, out_ev, x_bf16.device, (x_bf16,), lambda: (self.in_proj_ba(x_bf16),),
                lambda pba_res, ev, waited: self._forward_from_projected(
                    self.in_proj_qkvz.forward_quantized(x_fp8, x_scales), pba_res[0],
                    attention_inputs, kv_cache, attn_meta, ba_ready_event=ev, ba_waited=waited, skip_allreduce=skip_allreduce,
                ),
            )
            return out
        pqkvz, pba = self._input_project(x_bf16, x_fp8=x_fp8, x_scales=x_scales)
        return self._forward_from_projected(pqkvz, pba, attention_inputs, kv_cache, attn_meta, skip_allreduce=skip_allreduce)


class _Qwen3NextMoeTopk(nn.Module):
    def __init__(self, native: nn.Module):
        super().__init__()
        self.native = native

    def forward(self, router_logits: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> None:
        if not _is_qwen4_topk_supported(router_logits, topk_ids, topk_weights, experts=256, topk=8, max_rows=65536, id_dtypes=(torch.int32, torch.int64)):
            self.native(router_logits, topk_ids, topk_weights)
            return
        _moe_topk[(router_logits.shape[0],)](router_logits, topk_ids, topk_weights, STRIDE=router_logits.stride(0), EXPERTS=256, TOPK=8, SLOTS_PAD=8, NATIVE_INVALID_ID0=0, num_warps=1, enable_fp_fusion=False)


@lru_cache(maxsize=1)
def _supports_cuda_side_stream_overlap() -> bool:
    return is_cuda()


@lru_cache(maxsize=None)
def _shared_stream_for_device(device_index: int, priority: int = 0) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=torch.device("cuda", device_index), priority=priority)


def _run_on_side_stream(in_event: torch.cuda.Event, out_event: torch.cuda.Event, device: torch.device, side_inputs: tuple[Optional[torch.Tensor], ...], side_fn, main_fn):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    main, stream, capturing = torch.cuda.current_stream(device), _shared_stream_for_device(device_idx, torch.cuda.current_stream(device).priority), torch.cuda.is_current_stream_capturing()
    in_event.record(main)
    side_res: tuple[Optional[torch.Tensor], ...] = ()
    waited = [False]
    try:
        with torch.cuda.stream(stream):
            in_event.wait(stream)
            try:
                side_res = side_fn()
            finally:
                out_event.record(stream)
        main_res = main_fn(side_res, out_event, waited)
    finally:
        if not waited[0]:
            out_event.wait(main)
    if not capturing:
        for t in side_inputs:
            if t is not None:
                t.record_stream(stream)
        for t in side_res:
            if t is not None:
                t.record_stream(main)
    return side_res, main_res


class Qwen3NextMoeLayer(GenericMoeLayer):
    """Qwen3-Next / Qwen3.5 MoE layer with MegaMoE policy and graph cloning."""

    is_moe_layer: bool = True
    is_dense_mlp: bool = False
    supports_quantized_input_forward: bool = True
    needs_quantized_bf16_input: bool = True
    tp_all_reduce = staticmethod(all_reduce)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_experts == 256 and self.top_k == 8 and bool(self.config.has_moe_norm) and SelectTopk in type(self.select_topk).__mro__ and self.select_topk.config is not None:
            self.select_topk = _Qwen3NextMoeTopk(self.select_topk)
        self._shared_input_ready: Optional[torch.cuda.Event] = None
        self._shared_output_ready: Optional[torch.cuda.Event] = None

    def _ensure_shared_events(self) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        if self._shared_input_ready is None:
            self._shared_input_ready = torch.cuda.Event()
        if self._shared_output_ready is None:
            self._shared_output_ready = torch.cuda.Event()
        return self._shared_input_ready, self._shared_output_ready

    def _create_fused_moe(
        self, weights: Dict[str, torch.Tensor], moe_config: MoeConfig, max_generate_batch_size: int, enable_cuda_graph: bool,
    ):
        if moe_config.moe_strategy not in MEGA_MOE_STRATEGIES:
            return super()._create_fused_moe(weights, moe_config, max_generate_batch_size, enable_cuda_graph)
        swiglu_limit = float(self.config.swiglu_limit or 0.0)
        adapter = MoEConfigAdapter(
            self.config, self.parallelism_config, moe_config, quant_config=self.config.quant_config,
            enable_cuda_graph=enable_cuda_graph, layer_id=self.layer_idx, max_generate_batch_size=max_generate_batch_size,
            mega_moe_policy=MegaMoeExecutionPolicy(w1_layout="up_gate", activation_clamp=swiglu_limit if swiglu_limit > 0 else None),
        )
        adapter.has_shared_expert_gate = W.shared_expert_gate in weights and weights[W.shared_expert_gate] is not None
        return FusedMoeFactory().create_fused_moe(adapter, weights)

    def clone_for_cuda_graph(self, *, share_mega_buf: bool = False) -> "Qwen3NextMoeLayer":
        clone = copy.copy(self)
        clone._parameters = self._parameters.copy()
        clone._buffers = self._buffers.copy()
        clone._modules = self._modules.copy()
        if self.fused_moe.supports_cuda_graph_clone:
            clone.fused_moe = self.fused_moe.clone_for_cuda_graph(share_mega_buf=share_mega_buf)
        elif share_mega_buf:
            raise RuntimeError("MoE implementation does not support shared MegaMoE buffers")
        clone._shared_input_ready = clone._shared_output_ready = None
        return clone

    def forward(
        self, hidden_states: torch.Tensor, x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None, deferred_shared_out: Optional[list] = None,
    ) -> torch.Tensor:
        token_cap = 1024 if moe_decode_forward() else 512
        if not (
            hidden_states.is_cuda and _supports_cuda_side_stream_overlap() and hidden_states.ndim == 2
            and 1 <= hidden_states.shape[0] <= token_cap and self.shared_expert is not None
            and not self.use_unified_tp_allreduce and self.shared_expert_gate is not None and self.sigmoid_gate_scale_add is not None
        ):
            return super().forward(hidden_states, x_fp8=x_fp8, x_scale=x_scale)
        shared_kwargs = {"x_fp8": x_fp8, "x_scale": x_scale} if x_fp8 is not None and x_scale is not None else {}
        in_ev, out_ev = self._ensure_shared_events()
        (shared, gate), experts = _run_on_side_stream(
            in_ev, out_ev, hidden_states.device, (hidden_states, x_fp8, x_scale),
            lambda: (self.shared_expert(hidden_states, skip_allreduce=self.use_ep_shared_allreduce, **shared_kwargs), self.shared_expert_gate(hidden_states)),
            lambda _s, _e, _w: self._forward_routed(hidden_states, x_fp8=x_fp8, x_scale=x_scale),
        )
        if self.use_ep_shared_allreduce:
            shared = self.tp_all_reduce(shared, group=Group.TP)
        is_native = (
            SigmoidGateScaleAdd is not None
            and SigmoidGateScaleAdd in type(self.sigmoid_gate_scale_add).__mro__
            and type(self.sigmoid_gate_scale_add).forward is SigmoidGateScaleAdd.forward
            and _module_has_no_hooks_or_overrides(self.sigmoid_gate_scale_add, ("forward",))
        )
        if deferred_shared_out is not None and is_native:
            deferred_shared_out.append((shared, gate, self.sigmoid_gate_scale_add))
            return experts
        self.sigmoid_gate_scale_add(gate, shared, experts)
        return experts

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return bool(self.shared_expert is not None and self.shared_expert.supports_forward_quantized_ue8m0(m, k) and is_deep_gemm_e8m0_used())

    def forward_quantized_input(
        self, x_fp8: torch.Tensor, x_scales: torch.Tensor, x_bf16: torch.Tensor, deferred_shared_out: Optional[list] = None,
    ) -> torch.Tensor:
        return self.forward(x_bf16, x_fp8=x_fp8, x_scale=x_scales, deferred_shared_out=deferred_shared_out)


def _prepare_moe_forward_plan(model: Any, tokens: int, is_prefill: bool) -> bool:
    """Synchronize EP prefill/decode chunking plan across ranks for MegaMoE."""
    model._moe_forward_plan = None
    moe_config = model.moe_config
    if moe_config is None or moe_config.moe_strategy not in MEGA_MOE_STRATEGIES:
        return True
    backend = torch.distributed.get_backend()
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if backend == "nccl"
        else torch.device("cpu")
    )
    model._moe_forward_plan = synchronize_moe_forward_plan(tokens, is_prefill, device)
    return not model._moe_forward_plan[1]


def _resolve_moe_chunk_plan(
    model: Any, inputs: PyModelInputs
) -> tuple[bool, Optional[int]]:
    """Return `(is_decode_forward, synchronized_tokens)` for `synchronized_moe_chunk_plan`."""
    primary_attn = get_primary_attention_inputs(inputs, model.kv_cache)
    is_decode = (
        not primary_attn.is_prefill
        or primary_attn.is_target_verify
        or primary_attn.is_draft_extend
    )
    forward_plan = model._moe_forward_plan
    model._moe_forward_plan = None
    synchronized_tokens = None
    if forward_plan is not None:
        synchronized_tokens = forward_plan[0]
        is_decode = not forward_plan[1]
    return is_decode, synchronized_tokens


class Qwen3NextDecoderLayer(nn.Module):
    is_qwen3_next_decoder_layer: bool = True
    _linear_factory = LinearFactory
    _moe_layer_cls = Qwen3NextMoeLayer

    def __init__(
        self, config: ModelConfig, parallelism_config: ParallelismConfig, weights: Dict[str, torch.Tensor],
        layer_idx: int, moe_config, max_generate_batch_size: int = 0, enable_cuda_graph: bool = False,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.hybrid_attention_config.hybrid_attention_types[layer_idx]
        attn_qcfg = self._attention_quant_config(config, weights)
        norm_act = config.linear_attn_norm_activation
        if self.layer_type == HybridAttentionType.LINEAR:
            self.self_attn = Qwen3NextGatedDeltaNet(
                config.linear_attention_config, parallelism_config, weights, config.layernorm_eps, attn_qcfg,
                hw_kernel_config=hw_kernel_config, linear_factory=self._linear_factory, norm_activation=norm_act,
            )
        else:
            self.self_attn = self._build_full_attention(config, parallelism_config, weights, attn_qcfg, hw_kernel_config)
        if config.moe_style in (1, 2):
            self.mlp = self._moe_layer_cls(
                config, parallelism_config, weights, moe_config, max_generate_batch_size, enable_cuda_graph,
                hw_kernel_config=hw_kernel_config, linear_factory=self._linear_factory, layer_id=layer_idx, layer_idx=layer_idx,
            )
        elif config.moe_style == 0:
            self.mlp = DenseMLP(
                config.activation_type, parallelism_config, weights, config.quant_config,
                hw_kernel_config=hw_kernel_config, linear_factory=self._linear_factory,
            )
        from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled
        self._fuse_kernels_enabled = fuse_kernels_enabled(hw_kernel_config)
        self._attn_tp_size, self._ffn_tp_size = parallelism_config.get_attn_tp_size(), parallelism_config.get_ffn_tp_size()
        self._build_residual_modules(config, weights)

    def _attention_quant_config(self, config, weights):
        return config.quant_config

    def _build_full_attention(self, config, parallelism_config, weights, attention_quant_config, hw_kernel_config):
        return Qwen3NextAttention(
            config.getAttentionConfigs(parallelism_config.get_attn_tp_size()), parallelism_config, weights,
            config.layernorm_eps, attention_quant_config, hw_kernel_config=hw_kernel_config, linear_factory=self._linear_factory,
        )

    def _build_residual_modules(self, config: ModelConfig, weights: Dict[str, torch.Tensor]) -> None:
        self.input_layernorm = RMSResNorm(weights[W.pre_ln_gamma], eps=config.layernorm_eps)
        self.post_attention_layernorm = RMSResNorm(weights[W.post_ln_gamma], eps=config.layernorm_eps)

    @staticmethod
    def _can_fuse_resnorm_ue8m0(norm: Optional[nn.Module], consumer: Optional[nn.Module], m: int, k: int) -> bool:
        if BaseResNorm not in type(norm).__mro__ or not _consumer_supports_quantized_input_forward(consumer):
            return False
        return bool(norm.supports_quantized_ue8m0 and consumer.supports_forward_quantized_ue8m0(m, k))

    @staticmethod
    def _dispatch_quant_resnorm(quant_call, q_out: tuple[torch.Tensor, ...], needs_bf16: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if needs_bf16:
            x_q, x_scales, x_bf16, residual = q_out
            return quant_call(x_q, x_scales, x_bf16), residual
        x_q, x_scales, residual = q_out
        return quant_call(x_q, x_scales), residual

    @staticmethod
    def _forward_with_fused_resnorm_quant(
        norm: nn.Module, consumer: nn.Module, hidden_states: torch.Tensor, residual: Optional[torch.Tensor],
        quant_call, fallback_call, enable_fusion: bool = True,
        pending_shared: Optional[tuple[torch.Tensor, torch.Tensor, nn.Module]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pending_shared is not None:
            hidden_states = pending_shared[2](pending_shared[1], pending_shared[0], hidden_states)
        if enable_fusion and _consumer_supports_quantized_input_forward(consumer) and hidden_states.ndim == 2:
            m, k = hidden_states.shape
            if Qwen3NextDecoderLayer._can_fuse_resnorm_ue8m0(norm, consumer, m, k):
                nb = bool(consumer.needs_quantized_bf16_input)
                q_out = norm.forward_quantized_ue8m0(hidden_states, residual, return_bf16=nb)
                if q_out is not None:
                    return Qwen3NextDecoderLayer._dispatch_quant_resnorm(quant_call, q_out, nb)
            if BaseResNorm in type(norm).__mro__ and _has_sm90_cuda_resnorm_fp32_quant() and norm.supports_quantized_fp32 and consumer.supports_forward_quantized_fp32(m, k):
                nb = bool(consumer.needs_quantized_bf16_input)
                q_out = norm.forward_quantized_fp32(hidden_states, residual, return_bf16=nb)
                if q_out is not None:
                    return Qwen3NextDecoderLayer._dispatch_quant_resnorm(quant_call, q_out, nb)
        hidden_states, residual = norm(hidden_states, residual)
        return fallback_call(hidden_states), residual

    @staticmethod
    def _nvlink_quant_plan(hidden_states, residual, norm, consumer, tp_size: int, enable_fusion: bool):
        from rtp_llm.models_py.modules.hybrid.gdn_prefill_sp import prefill_sp_nccl_enabled, probe_prefill_sp_nccl
        if prefill_sp_nccl_enabled(hidden_states.device):
            plan = probe_prefill_sp_nccl(hidden_states, residual, norm, consumer, tp_size, enable_fusion)
            if plan is not None:
                return plan
        from rtp_llm.models_py.distributed.lamport_fused_ar_quant import lamport_fused_ar_norm_quant_enabled, probe_lamport_fused_ar_quant
        return probe_lamport_fused_ar_quant(hidden_states, residual, norm, consumer, tp_size, enable_fusion) if lamport_fused_ar_norm_quant_enabled(hidden_states.device) else None

    @staticmethod
    def _try_forward_nvlink_fused_ar_quant(
        norm: RMSResNorm, consumer: nn.Module, hidden_states: torch.Tensor, residual: Optional[torch.Tensor],
        quant_call: Any, tp_size: int, enable_fusion: bool,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        plan = Qwen3NextDecoderLayer._nvlink_quant_plan(hidden_states, residual, norm, consumer, tp_size, enable_fusion)
        if plan is None:
            return None
        if plan["mode"] == "sp_nccl":
            from rtp_llm.models_py.modules.hybrid.gdn_prefill_sp import run_prefill_sp_nccl
            x_q, x_scales, ba_local, residual_out = run_prefill_sp_nccl(hidden_states, residual, norm.weight.data, norm.variance_epsilon, plan, consumer=consumer)
            return (quant_call(x_q, x_scales, precomputed_ba=ba_local) if plan["needs_bf16"] else quant_call(x_q, x_scales)), residual_out
        from rtp_llm.models_py.distributed.lamport_fused_ar_quant import run_lamport_fused_ar_norm_quant
        x_q, x_scales, x_bf16, residual_out = run_lamport_fused_ar_norm_quant(hidden_states, residual, norm.weight.data, norm.variance_epsilon, plan)
        return (quant_call(x_q, x_scales, x_bf16) if plan["needs_bf16"] else quant_call(x_q, x_scales)), residual_out

    @staticmethod
    def can_defer_norm_allreduce(
        hidden_states: torch.Tensor, residual: Optional[torch.Tensor], norm: Optional[nn.Module],
        consumer: Optional[nn.Module], tp_size: int, enable_fusion: bool,
    ) -> bool:
        if tp_size <= 1 or hidden_states.ndim != 2 or torch.version.hip is not None or BaseResNorm not in type(norm).__mro__ or not norm.supports_quantized_ue8m0:
            return False
        if consumer is not None and Qwen3NextDecoderLayer._nvlink_quant_plan(hidden_states, residual, norm, consumer, tp_size, enable_fusion) is not None:
            return True
        if residual is not None and residual.shape[0] != hidden_states.shape[0]:
            return False
        if enable_fusion and _consumer_supports_quantized_input_forward(consumer):
            m, k = hidden_states.shape
            if consumer.supports_forward_quantized_ue8m0(m, k):
                return False
            if _has_sm90_cuda_resnorm_fp32_quant() and norm.supports_quantized_fp32 and consumer.supports_forward_quantized_fp32(m, k):
                return False
        return can_all_reduce_residual_rmsnorm(hidden_states, residual if residual is not None else hidden_states, norm.weight.data, Group.TP)

    @staticmethod
    def apply_norm_or_fused_ar(norm: RMSResNorm, hidden_states: torch.Tensor, residual: Optional[torch.Tensor], pending_allreduce: bool) -> tuple[torch.Tensor, torch.Tensor]:
        residual = Qwen3NextDecoderLayer._materialize_res_if_sharded(residual, hidden_states.shape[0])
        if pending_allreduce and residual is not None:
            return all_reduce_residual_rmsnorm(hidden_states, residual, norm.weight.data, rms_eps=norm.variance_epsilon, group=Group.TP)
        return norm(hidden_states, residual)

    @staticmethod
    def can_defer_layer_mlp_allreduce(
        decoder_layer: nn.Module, hidden_states: torch.Tensor, residual: Optional[torch.Tensor],
        next_norm: Optional[nn.Module], next_consumer: Optional[nn.Module], *, capture_enabled: bool = False, is_aux_captured: bool = False,
    ) -> bool:
        if capture_enabled or is_aux_captured or not _is_qwen3_next_decoder_layer(decoder_layer):
            return False
        attn_tp, ffn_tp = decoder_layer._attn_tp_size, decoder_layer._ffn_tp_size
        if ffn_tp <= 1 or ffn_tp != attn_tp or not _is_dense_mlp(decoder_layer.mlp):
            return False
        return Qwen3NextDecoderLayer.can_defer_norm_allreduce(hidden_states, residual, next_norm, next_consumer, ffn_tp, decoder_layer._fuse_kernels_enabled)

    @staticmethod
    def _self_attn_supports_skip_allreduce(self_attn: Any) -> bool:
        if CausalAttention in type(self_attn).__mro__:
            return bool(self_attn.supports_skip_allreduce or (type(self_attn).forward is CausalAttention.forward and "forward" not in self_attn.__dict__))
        if type in type(Qwen3NextGatedDeltaNet).__mro__ and Qwen3NextGatedDeltaNet in type(self_attn).__mro__:
            return bool(self_attn.supports_skip_allreduce)
        return False

    def clone_for_cuda_graph(self, *, draft_prefill: bool = False, share_mega_buf: bool = False) -> "Qwen3NextDecoderLayer":
        del draft_prefill
        clone = copy.copy(self)
        clone._parameters, clone._buffers, clone._modules = self._parameters.copy(), self._buffers.copy(), self._modules.copy()
        if share_mega_buf:
            if not _is_moe_layer(self.mlp):
                raise RuntimeError("Shared MegaMoE buffers require a Qwen3NextMoeLayer")
            clone.mlp = self.mlp.clone_for_cuda_graph(share_mega_buf=True)
        else:
            clone.mlp = self.mlp.clone_for_cuda_graph()
        clone.self_attn = self.self_attn.clone_for_cuda_graph()
        return clone

    @staticmethod
    def _materialize_res_if_sharded(residual: Optional[torch.Tensor], rows: int) -> Optional[torch.Tensor]:
        if residual is not None and residual.shape[0] != rows:
            from rtp_llm.models_py.modules.hybrid.gdn_prefill_sp import maybe_materialize_sharded_residual
            return maybe_materialize_sharded_residual(residual, rows)
        return residual

    def _run_norm_consumer(self, norm, consumer, hidden_states, residual, quant_call, fallback_call, tp_size: int, enable_fusion: bool, pending_ar: bool, pending_shared=None):
        if pending_ar:
            if pending_shared is not None:
                hidden_states = pending_shared[2](pending_shared[1], pending_shared[0], hidden_states)
                pending_shared = None
            fused = self._try_forward_nvlink_fused_ar_quant(norm, consumer, hidden_states, residual, quant_call, tp_size=tp_size, enable_fusion=enable_fusion)
            if fused is not None:
                return fused
            hidden_states, residual = self.apply_norm_or_fused_ar(norm, hidden_states, residual, True)
            return fallback_call(hidden_states), residual
        residual = self._materialize_res_if_sharded(residual, hidden_states.shape[0])
        return self._forward_with_fused_resnorm_quant(norm, consumer, hidden_states, residual, quant_call, fallback_call, enable_fusion=enable_fusion, pending_shared=pending_shared)

    def forward(
        self, hidden_states: torch.Tensor, residual: Optional[torch.Tensor] = None,
        fmha_impl: Optional[FMHAImplBase] = None, kv_cache: Optional[LayerKVCache] = None,
        attention_inputs: Optional[PyAttentionInputs] = None, attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        *, pending_shared: Optional[tuple[torch.Tensor, torch.Tensor, nn.Module]] = None,
        deferred_shared_out: Optional[list] = None, pending_allreduce: bool = False, defer_mlp_allreduce: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enable_fusion, attn_tp = self._fuse_kernels_enabled, self._attn_tp_size
        skip_attn_ar = self._self_attn_supports_skip_allreduce(self.self_attn) and self.can_defer_norm_allreduce(
            hidden_states, residual, self.post_attention_layernorm, self.mlp, attn_tp, enable_fusion
        )
        attn_ar_kw = {"skip_allreduce": True} if skip_attn_ar else {}
        def _attn_q(x_fp8, x_scales, *extra, precomputed_ba=None):
            return self.self_attn.forward_quantized_input(
                x_fp8=x_fp8, x_scales=x_scales, fmha_impl=fmha_impl, kv_cache=kv_cache, attention_inputs=attention_inputs, attn_meta=attn_meta,
                **({"x_bf16": extra[0]} if extra else {}), **({"precomputed_ba": precomputed_ba} if precomputed_ba is not None else {}), **attn_ar_kw,
            )
        hidden_states, residual = self._run_norm_consumer(
            self.input_layernorm, self.self_attn, hidden_states, residual, _attn_q,
            lambda h: self.self_attn(hidden_states=h, fmha_impl=fmha_impl, kv_cache=kv_cache, attention_inputs=attention_inputs, attn_meta=attn_meta, **attn_ar_kw),
            attn_tp, enable_fusion, pending_allreduce, pending_shared,
        )
        defer_kw = {"deferred_shared_out": deferred_shared_out} if deferred_shared_out is not None and _is_moe_layer(self.mlp) else {}
        mlp_ar_kw = {"skip_allreduce": True} if defer_mlp_allreduce else {}
        hidden_states, residual = self._run_norm_consumer(
            self.post_attention_layernorm, self.mlp, hidden_states, residual,
            lambda x_fp8, x_scales, *extra: self.mlp.forward_quantized_input(x_fp8, x_scales, *extra, **defer_kw, **mlp_ar_kw),
            lambda h: self.mlp(h, **defer_kw, **mlp_ar_kw),
            self._ffn_tp_size, enable_fusion, skip_attn_ar,
        )
        return hidden_states, residual


class Qwen3NextModel(CpMtpHiddenHandoff, GptModelBase):
    _decoder_layer_cls = Qwen3NextDecoderLayer
    _moe_forward_plan: Any = None

    def __init__(
        self, model_config: ModelConfig, parallelism_config: ParallelismConfig, weights: ModelWeights,
        moe_config, max_generate_batch_size: int, fmha_config=None, py_hw_kernel_config=None,
    ):
        super().__init__(
            model_config, parallelism_config, weights, max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config, py_hw_kernel_config=py_hw_kernel_config,
        )
        self.moe_config, self.max_generate_batch_size = moe_config, max_generate_batch_size
        layer_ids = self.layer_ids()
        self.embed_tokens = Embedding(model_config, parallelism_config, weights.get_global_weight(W.embedding)) if 0 in layer_ids else None
        enable_cg = py_hw_kernel_config.enable_cuda_graph if py_hw_kernel_config is not None else False
        self.layers = nn.ModuleList([
            self._decoder_layer_cls(
                model_config, parallelism_config, weights.weights[idx], idx, moe_config,
                max_generate_batch_size, enable_cg, hw_kernel_config=py_hw_kernel_config,
            )
            for idx in layer_ids
        ])
        self._build_output_head(model_config, weights)

    def _build_output_head(self, model_config: ModelConfig, weights: ModelWeights) -> None:
        self.norm = RMSResNorm(weights.get_global_weight(W.final_ln_gamma), eps=model_config.layernorm_eps) if self.layer_num - 1 in self.layer_ids() else None
        self._init_capture_context(self._capture_canonical_layer, self._capture_canonical_final)

    def _capture_canonical_layer(self, hidden_states: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        return hidden_states if residual is None else hidden_states + residual

    def _capture_canonical_final(self, hidden_states: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        return hidden_states

    def forward_final_norm_quantized_ue8m0(self, hidden_states: torch.Tensor, residual: Optional[torch.Tensor] = None, return_bf16: bool = True) -> Optional[tuple[torch.Tensor, ...]]:
        if self.norm is None or not self.norm.supports_quantized_ue8m0 or hidden_states.ndim != 2 or hidden_states.shape[0] <= 0 or hidden_states.shape[1] % 128 != 0:
            return None
        return self.norm.forward_quantized_ue8m0(hidden_states, residual, return_bf16=return_bf16)

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False, cuda_graph_selection_mode: Optional[str] = None):
        impls = super().prepare_fmha_impl(inputs, is_cuda_graph, cuda_graph_selection_mode)
        if torch.version.hip is None:
            return impls
        ai = get_attention_inputs_value(inputs)
        groups = {"": ai} if PyAttentionInputs in type(ai).__mro__ else ai
        for g in groups.values():
            g.is_cuda_graph = is_cuda_graph
        if not is_cuda_graph or self.kv_cache is None:
            return impls
        bounds_by_tag = {}
        for idx, layer in enumerate(self.layers):
            if layer.layer_type != HybridAttentionType.LINEAR or _is_aiter_flydsl_gdn_decode_disabled():
                continue
            for cache in self.kv_cache.get_layer_cache_groups(idx):
                tag = str(cache.tag) if isinstance(impls, dict) else ""
                if not groups[tag].is_prefill and not groups[tag].is_target_verify:
                    bounds_by_tag.setdefault(tag, []).append((cache.kv_cache_base.shape[0], cache.seq_size_per_block))
        if isinstance(impls, dict):
            if not bounds_by_tag:
                return _QwenGraphAttentionImpls(impls)
            anchor = next(iter(impls), next(iter(bounds_by_tag)))
            replay = _QwenGdnGraphDelegate(bounds_by_tag, anchor, impls.get(anchor))
            return _QwenGraphAttentionImpls({**impls, anchor: replay}, replay)
        return _QwenGdnGraphDelegate(bounds_by_tag, "", impls)

    def make_empty_intermediate_tensors(self, hidden_template: torch.Tensor) -> dict[str, torch.Tensor]:
        tensors = {"hidden_states": hidden_template, "residual": torch.zeros_like(hidden_template)}
        previous_parts, _ = self._aux_hidden_capture_parts()
        if previous_parts:
            tensors["mtp_aux_hidden_states"] = hidden_template.new_zeros((hidden_template.shape[0], previous_parts * hidden_template.shape[1]))
        return tensors

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        if self.kv_cache is None:
            return None
        return get_group_tags_for_layers(self.kv_cache, (i for i, l in enumerate(self.layers) if l.layer_type != HybridAttentionType.LINEAR))

    def _build_cp_linear_attn_metadata(self, attention_inputs: PyAttentionInputs, device: torch.device):
        cp_info = attention_inputs.context_parallel_info
        if cp_info is None:
            return None, None, None, None, None
        cp_size, cp_rank = self.parallelism_config.tp_size, self.parallelism_config.tp_rank
        full_new = cp_info.prefill_actual_input_lengths_cpu
        full_cu = torch.zeros(full_new.shape[0] + 1, dtype=torch.int32, device=device)
        full_cu[1:] = full_new.cumsum(0).to(device)
        full_meta = prepare_causal_conv1d_metadata(query_start_loc=full_cu, device=device)
        restore_idx, pad_mask = cp_info.prefill_qkv_restore_indice, cp_info.prefill_qkv_padding_mask
        unpad = restore_idx[pad_mask == 1]
        local_total = pad_mask.shape[0] // cp_size
        inv = torch.full((pad_mask.shape[0],), -1, dtype=torch.long, device=device)
        inv[unpad.long()] = torch.arange(unpad.shape[0], device=device)
        local_inv = inv[cp_rank * local_total : (cp_rank + 1) * local_total]
        valid = local_inv >= 0
        return full_meta, full_cu, restore_idx, local_inv[valid], valid

    def word_embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        return self.embed_tokens(inputs.input_ids)

    def _build_attn_meta(self, inputs: PyModelInputs, device: torch.device, is_cuda_graph: bool = False, linear_attention_inputs: Optional[PyAttentionInputs] = None) -> Qwen3NextMetadata:
        attention_inputs = get_primary_attention_inputs(inputs, self.kv_cache)
        linear_layer_idx = next((i for i, l in enumerate(self.layers) if l.layer_type == HybridAttentionType.LINEAR), None)
        if linear_layer_idx is not None:
            if linear_attention_inputs is None:
                linear_attention_inputs = select_attention_inputs_for_layer(inputs, self.kv_cache, linear_layer_idx)
            if isinstance(linear_attention_inputs, list):
                raise RuntimeError("Qwen3Next LINEAR layer must map to exactly one attention-input tag")
            attention_inputs = linear_attention_inputs
        is_target_verify = attention_inputs.is_target_verify
        if torch.version.hip is not None and is_target_verify and attention_inputs.prefix_lengths.numel() == 0:
            is_target_verify = False
        is_cp = self.parallelism_config.prefill_cp_config.is_enabled()
        prefill_conv1d_meta = full_prefill_conv1d_meta = full_prefill_cu_seqlens = cp_restore_indices = cp_local_extract_indices = cp_local_valid_mask = None
        aiter_gdn_prefill_metadata: dict[int, tuple[torch.Tensor, object]] = {}
        if linear_layer_idx is not None and attention_inputs.is_prefill and not is_target_verify:
            if is_cp:
                full_prefill_conv1d_meta, full_prefill_cu_seqlens, cp_restore_indices, cp_local_extract_indices, cp_local_valid_mask = self._build_cp_linear_attn_metadata(attention_inputs, device)
            else:
                cu_np, host_cu = attention_inputs.cu_seqlens_device, attention_inputs.cu_seqlens
                if (
                    torch.version.hip is None and torch.device(device).type == "cuda" and not is_cuda_graph and not attention_inputs.is_cuda_graph
                    and attention_inputs.input_lengths.device.type == "cpu" and host_cu is not None
                    and host_cu.device.type == "cpu" and host_cu.ndim == 1 and host_cu.numel() > 0 and host_cu.shape == cu_np.shape and host_cu.dtype == cu_np.dtype
                ):
                    cu_np = host_cu
                prefill_conv1d_meta = prepare_causal_conv1d_metadata(query_start_loc=cu_np, device=device)
        if attention_inputs.is_prefill and not is_target_verify and not is_cp and _is_aiter_flydsl_gdn_prefill_enabled():
            for layer_idx, layer in enumerate(self.layers):
                if layer.layer_type != HybridAttentionType.LINEAR:
                    continue
                sel = select_attention_inputs_for_layer(inputs, self.kv_cache, layer_idx)
                for lin_in in (sel if type(sel) is list else [sel]):
                    cu = lin_in.cu_seqlens_device
                    if id(cu) not in aiter_gdn_prefill_metadata:
                        sl = _cpu_sequence_lengths(lin_in.input_lengths)
                        if sl is not None:
                            aiter_gdn_prefill_metadata[id(cu)] = (cu, build_aiter_flydsl_gdn_prefill_metadata(sl, cu))
        return Qwen3NextMetadata(
            prefill_conv1d_meta=prefill_conv1d_meta, is_target_verify=is_target_verify,
            full_prefill_conv1d_meta=full_prefill_conv1d_meta, full_prefill_cu_seqlens=full_prefill_cu_seqlens,
            cp_restore_indices=cp_restore_indices, cp_local_extract_indices=cp_local_extract_indices,
            cp_local_valid_mask=cp_local_valid_mask, is_cuda_graph=is_cuda_graph,
            aiter_gdn_prefill_metadata=aiter_gdn_prefill_metadata,
        )

    def _layer_fmha_impl(self, decoder_layer, fmha_impl, layer_idx: int):
        return None if decoder_layer.layer_type == HybridAttentionType.LINEAR else select_fmha_impl_for_layer(fmha_impl, self.kv_cache, layer_idx)

    def prepare_moe_forward(self, tokens: int, is_prefill: bool) -> bool:
        return _prepare_moe_forward_plan(self, tokens, is_prefill)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        if torch.version.hip is not None and _fmha_supports_graph_bind(fmha_impl):
            fmha_impl.bind_graph_inputs(inputs)
        if self.embed_tokens is not None:
            hidden_states = self.word_embedding(inputs)
            residual = None if (self.layers and _is_qwen3_next_decoder_layer(self.layers[0]) and (self.layers[0].input_layernorm.supports_quantized_ue8m0 or self.layers[0].input_layernorm.supports_quantized_fp32)) else torch.zeros_like(hidden_states)
        else:
            hidden_states, residual = inputs.pp_intermediates["hidden_states"], inputs.pp_intermediates["residual"]
        attn_meta = self._build_attn_meta(inputs, hidden_states.device, _is_cuda_graph_forward(inputs, fmha_impl))
        capture = self.capture_context(inputs.capture_hidden_states)
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        capture_aux = bool(self._mtp_aux_capture_layer_ids)
        if capture_aux:
            self.begin_aux_hidden_capture(
                hidden_states,
                attn_meta.is_target_verify,
                upstream_hidden=(
                    inputs.pp_intermediates["mtp_aux_hidden_states"]
                    if "mtp_aux_hidden_states" in inputs.pp_intermediates
                    else None
                ),
            )
        is_decode_moe, sync_tokens = _resolve_moe_chunk_plan(self, inputs)
        layer_ids, pending_shared, pending_ar, capture_active, num_layers = self.layer_ids(), None, False, bool(inputs.capture_hidden_states) or capture.enabled, len(self.layers)
        with synchronized_moe_chunk_plan(self.layers, hidden_states.size(0), hidden_states.device, is_decode_forward=is_decode_moe, synchronized_tokens=sync_tokens):
            for local_idx, decoder_layer in enumerate(self.layers):
                gid = layer_ids[local_idx]
                next_layer = self.layers[local_idx + 1] if local_idx + 1 < num_layers else None
                is_qwen, next_ok = _is_qwen3_next_decoder_layer(decoder_layer), (_is_qwen3_next_decoder_layer(next_layer) if next_layer is not None else True)
                in_aux = gid in self._mtp_aux_capture_layer_id_set
                can_defer_next = (
                    next_layer is not None and not capture_active and not in_aux and is_qwen and next_ok
                    and _is_moe_layer(decoder_layer.mlp) and next_layer._fuse_kernels_enabled and hidden_states.ndim == 2
                    and Qwen3NextDecoderLayer._can_fuse_resnorm_ue8m0(next_layer.input_layernorm, next_layer.self_attn, hidden_states.shape[0], hidden_states.shape[1])
                )
                deferred_out = [] if can_defer_next else None
                defer_mlp = next_ok and Qwen3NextDecoderLayer.can_defer_layer_mlp_allreduce(
                    decoder_layer, hidden_states, residual,
                    (next_layer.input_layernorm if next_ok else None) if next_layer is not None else self.norm,
                    (next_layer.self_attn if next_ok else None) if next_layer is not None else None,
                    capture_enabled=capture.enabled, is_aux_captured=in_aux,
                )
                ar_kw = {"pending_allreduce": pending_ar, "defer_mlp_allreduce": defer_mlp} if is_qwen else {}
                layer_ai, layer_fmha = select_attention_inputs_for_layer(inputs, self.kv_cache, local_idx), self._layer_fmha_impl(decoder_layer, fmha_impl, local_idx)
                layer_kv = self.kv_cache.get_layer_cache(local_idx) if self.kv_cache else None
                if (pending_shared is not None or deferred_out is not None) and is_qwen:
                    hidden_states, residual = decoder_layer(hidden_states, residual, layer_fmha, kv_cache=layer_kv, attention_inputs=layer_ai, attn_meta=attn_meta, pending_shared=pending_shared, deferred_shared_out=deferred_out, **ar_kw)
                    pending_shared = deferred_out[0] if deferred_out else None
                else:
                    if pending_shared is not None:
                        hidden_states = pending_shared[2](pending_shared[1], pending_shared[0], hidden_states)
                        pending_shared = None
                    hidden_states, residual = decoder_layer(hidden_states, residual, layer_fmha, kv_cache=layer_kv, attention_inputs=layer_ai, attn_meta=attn_meta, **ar_kw)
                pending_ar = defer_mlp
                if in_aux or capture.enabled:
                    residual = Qwen3NextDecoderLayer._materialize_res_if_sharded(residual, hidden_states.shape[0])
                if in_aux:
                    self.capture_aux_hidden(gid, hidden_states, residual)
                capture.capture_layer(gid, hidden_states, residual)
        if pending_shared is not None:
            hidden_states = pending_shared[2](pending_shared[1], pending_shared[0], hidden_states)
        if capture_aux:
            self.finish_aux_hidden_capture()
        residual = Qwen3NextDecoderLayer._materialize_res_if_sharded(residual, hidden_states.shape[0])
        if self.norm is not None:
            hidden_states, residual = Qwen3NextDecoderLayer.apply_norm_or_fused_ar(self.norm, hidden_states, residual, pending_ar)
            self.capture_cp_mtp_hidden(hidden_states)
            outputs = capture.finalize(hidden_states)
            if capture_aux:
                assert self._mtp_target_hidden_states is not None
                outputs.mtp_target_hidden_states = self._mtp_target_hidden_states
            return outputs
        outputs = PyModelOutputs(hidden_states)
        intermediates = {"hidden_states": hidden_states, "residual": residual}
        if capture_aux and self._mtp_aux_capture_buffer is not None:
            intermediates["mtp_aux_hidden_states"] = self._mtp_aux_capture_buffer
        outputs.pp_intermediates = intermediates
        return outputs


class Qwen35Model(Qwen3NextModel):
    def __init__(self, model_config: ModelConfig, parallelism_config: ParallelismConfig, weights: ModelWeights, moe_config, max_generate_batch_size: int, fmha_config=None, py_hw_kernel_config=None):
        super().__init__(model_config, parallelism_config, weights, moe_config, max_generate_batch_size, fmha_config, py_hw_kernel_config)
        self.multimodal_embedding_injector = MultimodalEmbeddingInjector()

    def word_embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        return self.multimodal_embedding_injector(
            self.embed_tokens(
                inputs.input_ids, inputs.combo_position_ids,
                inputs.embedding_inputs.combo_tokens_type_ids, inputs.embedding_inputs.text_tokens_mask,
            ),
            inputs.multimodal_inputs.multimodal_features,
            inputs.multimodal_inputs.mm_features_locs,
        )
