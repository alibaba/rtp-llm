import json
import logging
from collections.abc import Mapping
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.qwen4_exp_config import IndexerGeometry, ple_eos_token_id
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_ROPE_POS_TAG,
    INDEXER_STATE_TAG,
    PLE_STATE_TAG,
)
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    get_layer_tags,
    get_primary_attention_inputs,
    select_attention_inputs_for_tag,
)
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextDecoderLayer,
    Qwen3NextMetadata,
    Qwen35Model,
    _is_cuda_graph_forward,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.hc_defer import (
    should_defer_hc_residual,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.pd_publication import (
    prepare_side_cache_store_writers,
    publish_layer_side_caches,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_execution import (
    PLEExecution,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_cache_views import (
    qsa_strict_validation_enabled,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context import (
    Qwen4ExpQSARuntimeContext,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_step_plan import (
    has_nonzero_prefill_prefix,
    host_input_mirror,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.state_cache_inputs import (
    prepare_state_cache_inputs,
)
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    FP8_GROUP_QUANT_V2_MIN_ELEMENTS,
)
from rtp_llm.models_py.kernels.cuda.qsa.qsa_topk_triton import (
    _qsa_defer_block_expand,
)
from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    QsaFp8OutputRequest,
    _qsa_fp8_output_request,
)
from rtp_llm.models_py.modules import FMHAImplBase
from rtp_llm.models_py.modules.base.common import fp8_linear as _fp8_linear_mod
from rtp_llm.models_py.modules.base.common.fp8_embedding import Fp8VocabEmbedding
from rtp_llm.models_py.modules.base.common.fp8_linear import Fp8Linear
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)
from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
    ZeroCenteredFusedQKRMSNorm,
    exact_head_rms_norm,
)
from rtp_llm.models_py.modules.hybrid.causal_attention import CausalAttention
from rtp_llm.models_py.modules.hybrid.gated_residual import inject_into_residual
from rtp_llm.models_py.modules.qwen4_exp.gated_residual import (
    Qwen4GatedResidual as GatedResidual,
)
from rtp_llm.models_py.modules.qwen4_exp._profiler import (
    make_layer_forward_range,
    record_function_range,
)
from rtp_llm.models_py.modules.qwen4_exp.moe.compact_fp8_decode import (
    h20_compact_moe_phase,
)
from rtp_llm.models_py.modules.qwen4_exp.moe.shared_overlap import Qwen4MoeLayer
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa import (
    sparse_gqa_impl as _sparse_gqa_backend,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import Qwen4ExpQSAIndexer
from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import SparseGqaFmhaImpl
from rtp_llm.models_py.modules.qwen4_exp.tp2_ar_hc_fused import (
    _DeferSlot,
    _attn_tp2_defer_slot,
    _moe_tp2_defer_slot,
)
from rtp_llm.models_py.modules.qwen4_exp.weight_views import (
    PreparedWeightDict,
    Qwen4LinearFactory,
    mark_projection_for_restart,
    WeightView,
    record_projection_consumer,
    prepare_compute_weights,
    annotate_compute_inventory,
    summarize_compute_inventory,
)
from rtp_llm.models_py.triton_kernels.gated_residual.mix import (
    MixReduceFp8Request,
    _mix_reduce_fp8_request,
    _prequantized_mix_reduce,
)
from rtp_llm.models_py.utils.device_capability import cached_device_capability

try:
    from rtp_llm.models_py.modules.qwen4_exp.qsa import (
        prefill_packed_indexer as _qsa_packed_prefill_mod,
        qsa_fp8_input_projection as _qsa_triple_proj_mod,
    )
except ImportError:
    _qsa_packed_prefill_mod = None
    _qsa_triple_proj_mod = None
from rtp_llm.ops import (
    AttentionConfigs,
    HWKernelConfig,
    HybridAttentionType,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.fp8_constants import FP8_STORAGE_SCALE_SUFFIX
from rtp_llm.utils.model_weight import W


_QSA_AUX_STREAMS: Dict[int, torch.cuda.Stream] = {}


def _qsa_aux_stream_for_device(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index in _QSA_AUX_STREAMS:
        return _QSA_AUX_STREAMS[index]
    stream = torch.cuda.Stream(device=device)
    _QSA_AUX_STREAMS[index] = stream
    return stream


def _config_is_mtp(config) -> bool:
    try:
        return bool(config.is_mtp)
    except AttributeError:
        return False


def _config_full_fp8(config) -> bool:
    try:
        return bool(config._qwen4_full_fp8)
    except AttributeError:
        return False


def _config_full_fp8_nvfp4(config) -> bool:
    try:
        return bool(config._qwen4_full_fp8_nvfp4)
    except AttributeError:
        return False


def _config_nvfp4_source(config) -> bool:
    try:
        return bool(config._qwen4_nvfp4_source)
    except AttributeError:
        return False


def _has_forward_hooks(module) -> bool:
    try:
        return bool(module._forward_hooks)
    except AttributeError:
        return False


def _has_forward_pre_hooks(module) -> bool:
    try:
        return bool(module._forward_pre_hooks)
    except AttributeError:
        return False


class Qwen4ExpAttention(Qwen3NextAttention):
    """Qwen4 full attention plus its checkpoint-backed QSA indexer.

    The restricted production path supports ragged prefix-free prefill,
    ordinary single-token text decode and target verification no wider than one
    QSA compression group. The runtime side context owns the compressed-KV/state
    writes and hands request-local token selections to sparse GQA FMHA.
    """

    is_mtp_draft: bool = False

    def __init__(
        self,
        attn_config: AttentionConfigs,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layernorm_eps: float,
        model_config: ModelConfig,
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional[HWKernelConfig] = None,
        layer_idx: int = 0,
    ) -> None:
        super().__init__(
            attn_config,
            parallelism_config,
            weights,
            layernorm_eps,
            quant_config,
            hw_kernel_config=hw_kernel_config,
            linear_factory=Qwen4LinearFactory,
        )
        self.layer_idx = layer_idx
        self.is_mtp_draft = bool(getattr(model_config, "is_mtp", False))
        self.qsa_indexer: Optional[Qwen4ExpQSAIndexer] = None
        if not getattr(model_config, "enable_qwen4_qsa", False):
            return
        self.qsa_rope_config = model_config.attn_config.rope_config

        required = (
            W.qwen4_indexer_qk_proj_w,
            W.qwen4_indexer_q_ln_gamma,
            W.qwen4_indexer_k_ln_gamma,
        )
        missing = [name for name in required if name not in weights]
        if missing:
            raise RuntimeError(
                f"qwen4_exp QSA layer {layer_idx} is missing weights {missing}"
            )
        geometry = IndexerGeometry.from_config(model_config)
        head_dim = geometry.head_dim
        ratio = geometry.compress_ratio
        budget = geometry.budget
        kv_heads = geometry.kv_heads
        heads = int(model_config.attn_config.indexer_head_num)
        if min(heads, kv_heads, head_dim, ratio, budget) <= 0:
            raise RuntimeError(
                f"qwen4_exp QSA layer {layer_idx} has incomplete indexer geometry"
            )
        self.qsa_indexer = Qwen4ExpQSAIndexer(
            weights[W.qwen4_indexer_qk_proj_w],
            weights[W.qwen4_indexer_q_ln_gamma],
            weights[W.qwen4_indexer_k_ln_gamma],
            n_heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            token_budget=budget,
            compress_ratio=ratio,
            norm_eps=layernorm_eps,
            projection_scale=weights.get(
                W.qwen4_indexer_qk_proj_w + FP8_STORAGE_SCALE_SUFFIX
            ),
            rope_config=self.qsa_rope_config,
        )

        mark_projection_for_restart(
            weights,
            getattr(self.qsa_indexer, "qk_projection", None),
        )

    def _qsa_selected_indices(
        self,
        hidden_states: torch.Tensor,
        qsa_runtime: Qwen4ExpQSARuntimeContext,
        *,
        projected=None,
        selected_has_count: bool = False,
    ) -> torch.Tensor:
        """Project once, persist raw keys, then build request-local selections."""
        assert self.qsa_indexer is not None
        try:
            hidden_size = self.hidden_size
        except AttributeError:
            hidden_size = 2560
        raw_draft = (
            bool(getattr(self, "is_mtp_draft", False))
            and bool(qsa_runtime.main_inputs.is_prefill)
            and bool(getattr(qsa_runtime.main_inputs, "is_cuda_graph", False))
            and not bool(qsa_runtime.main_inputs.is_target_verify)
            and type(self.qsa_indexer) is Qwen4ExpQSAIndexer
            and (self.qsa_indexer.n_heads, self.qsa_indexer.head_dim) == (4, 128)
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == hidden_size
            and 4 <= hidden_states.shape[0] <= 512
            and hidden_states.shape[0] % 4 == 0
            and not hidden_states.requires_grad
            and not any(
                name in self.qsa_indexer.__dict__
                for name in ("project", "project_raw", "split_projected")
            )
        )
        raw_query = (
            (bool(qsa_runtime.main_inputs.is_target_verify) or raw_draft)
            and callable(getattr(self.qsa_indexer, "project_raw", None))
            and hidden_states.is_cuda
            and torch.version.hip is None
            and hidden_states.dtype == torch.bfloat16
            and cached_device_capability(hidden_states.device) in ((9, 0), (12, 0))
        )

        def _prefix_present(inputs) -> bool:
            # Per-step frozen verdict: the mirror facts compute the
            # ``torch.any(prefixes != 0).item()`` host chain once per step;
            # this per-layer gate reads the cached boolean instead of
            # re-dispatching that chain on every layer.
            return has_nonzero_prefill_prefix(inputs)

        # A prefix-reuse target prefill may hand the runtime the raw query so
        # the fused preparation kernel owns the gemma norm; the runtime then
        # applies this exact norm inline whenever the fused writer declines.
        try:
            main_is_cuda_graph = qsa_runtime.main_inputs.is_cuda_graph
        except AttributeError:
            main_is_cuda_graph = False
        try:
            is_mtp_draft = self.is_mtp_draft
        except AttributeError:
            is_mtp_draft = False
        plain_target_prefill = (
            bool(qsa_runtime.main_inputs.is_prefill)
            and not bool(qsa_runtime.main_inputs.is_target_verify)
            and not bool(main_is_cuda_graph)
            and not bool(is_mtp_draft)
        )
        prefill_has_prefix = (
            _prefix_present(qsa_runtime.main_inputs) if plain_target_prefill else False
        )
        prefix_reuse_raw = False
        if (
            plain_target_prefill
            and prefill_has_prefix
            and hidden_states.is_cuda
            and torch.version.hip is None
            and hidden_states.dtype == torch.bfloat16
        ):
            try:
                project_raw = self.qsa_indexer.project_raw
            except AttributeError:
                project_raw = None
            try:
                compress_ratio = self.qsa_indexer.compress_ratio
            except AttributeError:
                compress_ratio = 0
            try:
                indexer_head_dim = self.qsa_indexer.head_dim
            except AttributeError:
                indexer_head_dim = 0
            try:
                kv_cache_block_size = qsa_runtime.indexer_kv_cache.seq_size_per_block
            except AttributeError:
                kv_cache_block_size = 0
            try:
                state_cache_block_size = (
                    qsa_runtime.indexer_state_cache.seq_size_per_block
                )
            except AttributeError:
                state_cache_block_size = 0
            prefix_reuse_raw = (
                callable(project_raw)
                and int(compress_ratio or 0) == 4
                and int(indexer_head_dim or 0) == 128
                and int(kv_cache_block_size or 0) in (64, 128)
                and int(state_cache_block_size or 0) in (64, 128)
            )
        packed_prefill_raw = (
            plain_target_prefill
            and not prefill_has_prefix
            and type(self.qsa_indexer) is Qwen4ExpQSAIndexer
            and (
                self.qsa_indexer.n_heads,
                self.qsa_indexer.head_dim,
                self.qsa_indexer.compress_ratio,
                self.qsa_indexer.token_budget,
            )
            == (4, 128, 4, 2048)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and torch.version.hip is None
            and cached_device_capability(hidden_states.device) == (9, 0)
            and not any(
                name in self.qsa_indexer.__dict__
                for name in ("project", "project_raw", "split_projected")
            )
        )
        raw_decode = (
            not bool(qsa_runtime.main_inputs.is_prefill)
            and not bool(qsa_runtime.main_inputs.is_target_verify)
            and bool(qsa_runtime.main_inputs.is_cuda_graph)
            and type(self.qsa_indexer) is Qwen4ExpQSAIndexer
            and (self.qsa_indexer.n_heads, self.qsa_indexer.head_dim) == (4, 128)
            and hidden_states.ndim == 2
            and 1 <= hidden_states.shape[0] <= 128
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and torch.version.hip is None
            and cached_device_capability(hidden_states.device) == (9, 0)
            and not any(
                name in self.qsa_indexer.__dict__
                for name in ("project", "project_raw", "split_projected")
            )
        )
        if projected is None:
            q, raw_keys = (
                self.qsa_indexer.project_raw(hidden_states)
                if raw_query or raw_decode or prefix_reuse_raw or packed_prefill_raw
                else self.qsa_indexer.project(hidden_states)
            )
        else:
            q, raw_keys = projected
            if not (raw_query or raw_decode or prefix_reuse_raw or packed_prefill_raw):
                q = exact_head_rms_norm(
                    q, self.qsa_indexer.q_norm_gamma, self.qsa_indexer.norm_eps
                )
        if bool(qsa_runtime.main_inputs.is_target_verify):
            return qsa_runtime.select_target_verify_tokens(
                q,
                raw_keys,
                indexer=self.qsa_indexer,
                rope_config=self.qsa_rope_config,
                **({"raw_query": True} if raw_query else {}),
            )
        if not bool(qsa_runtime.main_inputs.is_prefill):
            return qsa_runtime.select_decode_tokens(
                q,
                raw_keys,
                indexer=self.qsa_indexer,
                rope_config=self.qsa_rope_config,
                **({"raw_query": True} if raw_decode else {}),
            )
        if self.is_mtp_draft and bool(qsa_runtime.main_inputs.is_cuda_graph):
            return qsa_runtime.select_draft_graph_tokens(
                q,
                raw_keys,
                indexer=self.qsa_indexer,
                rope_config=self.qsa_rope_config,
                **({"raw_query": True} if raw_query else {}),
            )
        if not bool(qsa_runtime.main_inputs.is_target_verify) and has_nonzero_prefill_prefix(
            qsa_runtime.main_inputs
        ):
            if self.is_mtp_draft:
                input_lengths = qsa_runtime.main_inputs.input_lengths
                max_input_length = max(
                    int(length) for length in qsa_runtime.host_values(input_lengths)
                )
                # PD prefix hits retain local draft-prefill cu_kv coordinates
                # even when only one token remains. Publication distinguishes
                # them from post-rejection commits, whose KV ends are absolute.
                pd_prefill = (
                    getattr(qsa_runtime.main_inputs, "cache_store_inputs", None)
                    is not None
                )
                # A first prefill may mix cold requests with short prefix hits.
                # Post-rejection commits always have a nonzero prefix per row.
                has_cold_request = 0 in qsa_runtime.host_values(
                    qsa_runtime.main_inputs.prefix_lengths
                )
                if (
                    pd_prefill
                    or has_cold_request
                    or max_input_length > int(self.qsa_indexer.compress_ratio)
                ):
                    return qsa_runtime.select_draft_prefix_reuse_prefill_tokens(
                        q,
                        raw_keys,
                        indexer=self.qsa_indexer,
                        rope_config=self.qsa_rope_config,
                    )
                return qsa_runtime.select_draft_incremental_prefill_tokens(
                    q,
                    raw_keys,
                    indexer=self.qsa_indexer,
                    rope_config=self.qsa_rope_config,
                )
            return qsa_runtime.select_prefix_reuse_prefill_tokens(
                q,
                raw_keys,
                indexer=self.qsa_indexer,
                rope_config=self.qsa_rope_config,
                raw_query=prefix_reuse_raw,
            )
        lengths, rope_cos, rope_sin, indexer_write = (
            qsa_runtime.write_prefill_indexer_cache(
                raw_keys,
                indexer=self.qsa_indexer,
                rope_config=self.qsa_rope_config,
            )
        )

        selections = []
        offset = 0
        prepared_keys = (
            indexer_write.get("block_keys") if isinstance(indexer_write, dict) else None
        )
        if packed_prefill_raw and _qsa_packed_prefill_mod is not None:
            try:
                cu_seqlens_device = qsa_runtime.main_inputs.cu_seqlens_device
            except AttributeError:
                cu_seqlens_device = None
            selected = (
                None
                if cu_seqlens_device is None
                else _qsa_packed_prefill_mod.try_packed_prefill(
                    q,
                    prepared_keys,
                    rope_cos,
                    rope_sin,
                    cu_seqlens_device,
                    lengths,
                    self.qsa_indexer.q_norm_gamma,
                    self.qsa_indexer.norm_eps,
                    selected_has_count=selected_has_count,
                )
            )
            if selected is not None:
                return selected
            # The existing path consumes normalized Q when the packed gate declines.
            q = exact_head_rms_norm(
                q, self.qsa_indexer.q_norm_gamma, self.qsa_indexer.norm_eps
            )
        for request_idx, seq_len in enumerate(lengths):
            end = offset + seq_len
            selections.append(
                self.qsa_indexer.forward_causal_from_projected(
                    q[offset:end].unsqueeze(0),
                    raw_keys[offset:end].unsqueeze(0),
                    rope_cos[request_idx, :seq_len].unsqueeze(0),
                    rope_sin[request_idx, :seq_len].unsqueeze(0),
                    **(
                        {
                            "precomputed_block_keys": prepared_keys[
                                request_idx : request_idx + 1, : seq_len // 4
                            ]
                        }
                        if prepared_keys is not None
                        else {}
                    ),
                ).squeeze(0)
            )
            offset = end
        return torch.cat(selections, dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        attention_inputs: Optional[PyAttentionInputs],
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        qsa_runtime: Optional[Qwen4ExpQSARuntimeContext] = None,
    ) -> torch.Tensor:
        if self.qsa_indexer is not None:
            if attention_inputs is None:
                raise RuntimeError("qwen4_exp QSA requires attention inputs")
            set_selected = getattr(fmha_impl, "set_selected_indices", None)
            if not callable(set_selected):
                raise RuntimeError(
                    "qwen4_exp QSA requires the sparse GQA FMHA implementation; "
                    "dense fallback is forbidden"
                )
            if qsa_runtime is None:
                raise RuntimeError("qwen4_exp QSA requires its two side-cache regions")
            if (
                qsa_runtime.main_cache is not kv_cache
                or qsa_runtime.main_inputs is not attention_inputs
            ):
                raise RuntimeError("qwen4_exp QSA main cache context is inconsistent")
            rollback_side_cache = getattr(qsa_runtime, "rollback_side_cache", None)
            finalize_side_cache = getattr(qsa_runtime, "finalize_side_cache", None)
            begin_cache_transaction = getattr(
                fmha_impl, "begin_qsa_cache_transaction", None
            )
            main_cache_mutation_started = getattr(
                fmha_impl, "qsa_main_cache_mutation_started", None
            )
            if not callable(rollback_side_cache) or not callable(finalize_side_cache):
                raise RuntimeError(
                    "qwen4_exp QSA runtime must provide side-cache transaction hooks"
                )
            if not callable(begin_cache_transaction) or not callable(
                main_cache_mutation_started
            ):
                raise RuntimeError(
                    "qwen4_exp QSA FMHA must expose its main-cache write phase"
                )
            begin_cache_transaction()
            if (
                self.is_mtp_draft
                and bool(qsa_runtime.main_inputs.is_prefill)
                and not bool(qsa_runtime.main_inputs.is_target_verify)
            ):
                set_mtp_draft_mode = getattr(fmha_impl, "set_mtp_draft_mode", None)
                if not callable(set_mtp_draft_mode):
                    raise RuntimeError(
                        "qwen4_exp QSA MTP draft requires an explicit sparse-GQA "
                        "draft-mode gate"
                    )
                if not bool(getattr(qsa_runtime, "is_mtp_draft", False)):
                    raise RuntimeError(
                        "qwen4_exp QSA MTP draft runtime context is not marked as draft"
                    )
                set_mtp_draft_mode(True)
            validate_before_write = getattr(
                fmha_impl, "validate_qsa_before_side_write", None
            )
            if callable(validate_before_write):
                validate_before_write(
                    qsa_runtime,
                    self.qsa_indexer,
                    hidden_states,
                )
            else:
                # Component-test adapters do not own a production main cache,
                # but still validate every side-cache invariant before the
                # projection. Production SparseGqaFmhaImpl takes the branch
                # above and additionally validates main-cache geometry.
                qsa_runtime.validate_before_projection(
                    indexer=self.qsa_indexer,
                    token_count=int(hidden_states.shape[0]),
                    device=hidden_states.device,
                )
            try:
                trusted_selection = (
                    type(self) is Qwen4ExpAttention
                    and type(self.qsa_indexer) is Qwen4ExpQSAIndexer
                    and type(fmha_impl) is SparseGqaFmhaImpl
                    and bool(qsa_runtime.main_inputs.is_prefill)
                    and not bool(qsa_runtime.main_inputs.is_target_verify)
                    and not bool(qsa_runtime.main_inputs.is_cuda_graph)
                    and "_qsa_selected_indices" not in self.__dict__
                    and "forward_causal_from_projected" not in self.qsa_indexer.__dict__
                )
                selection_kwargs = (
                    {"selected_has_count": True}
                    if trusted_selection
                    and (fmha_impl.head_num, fmha_impl.kv_head_num, fmha_impl.head_dim)
                    == (12, 1, 256)
                    else {}
                )

                aux_stream = None
                run_qkv = None
                fused_gate_forward = getattr(
                    fmha_impl, "forward_with_output_gate", None
                )
                with record_function_range("qwen4.qsa.indexer"):
                    prepared = None
                    projected_qk = None
                    # Share a single input quantization across qkv_proj, gate,
                    # and qsa_indexer.qk_projection when all three FP8 consumers
                    # are active; otherwise fall back to the pair quantizer.
                    if (
                        type(self.qsa_indexer) is Qwen4ExpQSAIndexer
                        and hidden_states.ndim == 2
                        and 1 <= hidden_states.shape[0] <= 32768
                        and not any(
                            name in self.qsa_indexer.__dict__
                            for name in ("project", "project_raw", "split_projected")
                        )
                    ):
                        triple = None
                        try:
                            qkv_proj = self.qkv_proj
                        except AttributeError:
                            qkv_proj = None
                        if (
                            _qsa_triple_proj_mod is not None
                            and callable(fused_gate_forward)
                            and qkv_proj is not None
                        ):
                            triple = _qsa_triple_proj_mod.try_prepare_qsa_triple(
                                hidden_states,
                                qkv_proj,
                                self.gate,
                                self.qsa_indexer.qk_projection,
                            )
                        if triple is not None:
                            gate, projected_qk, run_qkv = triple
                            prepared = (gate, projected_qk)
                        else:
                            prepared = _fp8_linear_mod.project_fp8_pair(
                                hidden_states,
                                self.gate,
                                self.qsa_indexer.qk_projection,
                            )
                    if prepared is None:
                        gate = self.gate(hidden_states)
                    else:
                        gate, projected_qk = prepared
                        selection_kwargs["projected"] = (
                            self.qsa_indexer.split_projected(projected_qk)
                        )
                    capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
                    max_overlap_rows = 512 if capturing else 2048
                    overlap_indexer = (
                        prepared is not None
                        and type(self) is Qwen4ExpAttention
                        and type(self.qsa_indexer) is Qwen4ExpQSAIndexer
                        and type(fmha_impl) is SparseGqaFmhaImpl
                        and callable(fused_gate_forward)
                        and hidden_states.is_cuda
                        and torch.version.hip is None
                        and hidden_states.ndim == 2
                        and 1 <= hidden_states.shape[0] <= max_overlap_rows
                        and cached_device_capability(hidden_states.device) == (9, 0)
                        and (capturing or not qsa_strict_validation_enabled())
                    )
                    try:
                        kv_cache_base = (
                            kv_cache.kv_cache_base if kv_cache is not None else None
                        )
                    except AttributeError:
                        kv_cache_base = None
                    defer_decode_ok = (
                        type(fmha_impl) is SparseGqaFmhaImpl
                        and not bool(fmha_impl.is_prefill)
                        and hidden_states.ndim == 2
                        and 1 <= hidden_states.shape[0] <= 512
                        and fmha_impl.head_num == 12
                        and fmha_impl.kv_head_num == 1
                        and fmha_impl.head_dim == 256
                        and kv_cache_base is not None
                        and kv_cache_base.dtype == torch.bfloat16
                    )
                    defer_block_expand = (
                        type(self) is Qwen4ExpAttention
                        and type(self.qsa_indexer) is Qwen4ExpQSAIndexer
                        and type(fmha_impl) is SparseGqaFmhaImpl
                        and bool(fmha_impl.attn_inputs.is_cuda_graph)
                        and (bool(fmha_impl.is_target_verify) or defer_decode_ok)
                        and not bool(fmha_impl._is_mtp_draft)
                        and not qsa_strict_validation_enabled()
                        and int(fmha_impl.attn_configs.kernel_tokens_per_block) == 64
                        and hidden_states.is_cuda
                        and torch.version.hip is None
                        and cached_device_capability(hidden_states.device) == (9, 0)
                    )
                    block_sel_slot = [] if defer_block_expand else None
                    block_sel_token = (
                        _qsa_defer_block_expand.set(block_sel_slot)
                        if block_sel_slot is not None
                        else None
                    )
                    try:
                        if overlap_indexer:
                            main_stream = torch.cuda.current_stream(hidden_states.device)
                            aux_stream = _qsa_aux_stream_for_device(hidden_states.device)
                            aux_stream.wait_stream(main_stream)
                            fmha_impl._qsa_selection_ready_stream = aux_stream
                            if not capturing:
                                hidden_states.record_stream(aux_stream)
                                if projected_qk is not None:
                                    projected_qk.record_stream(aux_stream)
                            with torch.cuda.stream(aux_stream):
                                selected = self._qsa_selected_indices(
                                    hidden_states, qsa_runtime, **selection_kwargs
                                )
                            if not capturing:
                                if block_sel_slot:
                                    block_sel_slot[0].blocks.record_stream(main_stream)
                                    block_sel_slot[0].scores.record_stream(main_stream)
                                    if (
                                        torch.is_tensor(selected)
                                        and selected is not block_sel_slot[0].blocks
                                    ):
                                        selected.record_stream(main_stream)
                                elif torch.is_tensor(selected):
                                    selected.record_stream(main_stream)
                        else:
                            selected = self._qsa_selected_indices(
                                hidden_states, qsa_runtime, **selection_kwargs
                            )
                    finally:
                        if block_sel_token is not None:
                            _qsa_defer_block_expand.reset(block_sel_token)
                    if block_sel_slot:
                        fmha_impl._qsa_block_selection = block_sel_slot[0]
                if trusted_selection:
                    fmha_impl.set_trusted_selected_indices(
                        selected, cu_seqlens=qsa_runtime.main_inputs.cu_seqlens_device
                    )
                else:
                    set_selected(selected)
                with record_function_range("qwen4.qsa.fmha"):
                    if callable(fused_gate_forward):
                        qkv = (
                            run_qkv()
                            if run_qkv is not None
                            else self.qkv_proj(hidden_states)
                        )
                        qsa_fp8_req = None
                        o_proj_backend = None
                        if (
                            hidden_states.ndim == 2
                            and hidden_states.is_cuda
                            and torch.version.hip is None
                            and not hidden_states.requires_grad
                            and not gate.requires_grad
                            and cached_device_capability(hidden_states.device) == (9, 0)
                            and not torch.nn.modules.module._global_forward_hooks
                            and not torch.nn.modules.module._global_forward_pre_hooks
                            and type(fmha_impl) is SparseGqaFmhaImpl
                            and type(self.o_proj) is CudaFp8GEMMLinear
                            and self.o_proj.bias is None
                            and not self.o_proj._forward_hooks
                            and not self.o_proj._forward_pre_hooks
                            and self.o_proj.K == gate.shape[-1]
                            and gate.ndim == 2
                            and gate.shape[0] == hidden_states.shape[0]
                            and "forward" not in self.o_proj.__dict__
                            and "_should_use_flashinfer" not in self.o_proj.__dict__
                        ):
                            cand_backend = (
                                self.o_proj._flashinfer_linear
                                if self.o_proj._should_use_flashinfer(gate)
                                else self.o_proj._deepgemm_linear
                            )
                            try:
                                cand_ue8m0 = cand_backend.scale_ue8m0
                            except AttributeError:
                                cand_ue8m0 = False
                            if (
                                not cand_ue8m0
                                and not cand_backend._forward_hooks
                                and not cand_backend._forward_pre_hooks
                                and all(
                                    m not in cand_backend.__dict__
                                    for m in (
                                        "forward",
                                        "quantize_input",
                                        "forward_quantized",
                                    )
                                )
                            ):
                                v2 = gate.numel() >= FP8_GROUP_QUANT_V2_MIN_ELEMENTS
                                o_proj_backend = cand_backend
                                qsa_fp8_req = QsaFp8OutputRequest(v2=v2)
                        try:
                            norm_gate_forward = (
                                fmha_impl.forward_with_qk_norm_and_output_gate
                            )
                        except AttributeError:
                            norm_gate_forward = None
                        fp8_req_token = (
                            _qsa_fp8_output_request.set(qsa_fp8_req)
                            if qsa_fp8_req is not None
                            else None
                        )
                        try:
                            if callable(norm_gate_forward):
                                attention = norm_gate_forward(
                                    qkv, kv_cache, self.layer_idx, gate, self.qk_fuse_norm
                                )
                            else:
                                if self.qk_fuse_norm is not None:
                                    qkv = self.qk_fuse_norm(qkv)
                                attention = fused_gate_forward(
                                    qkv, kv_cache, self.layer_idx, gate
                                )
                        finally:
                            if fp8_req_token is not None:
                                _qsa_fp8_output_request.reset(fp8_req_token)
                        if (
                            qsa_fp8_req is not None
                            and qsa_fp8_req.result is not None
                            and o_proj_backend is not None
                        ):
                            q_fp8, s_col = qsa_fp8_req.result
                            output = o_proj_backend.forward_quantized(q_fp8, s_col)
                        else:
                            attention = attention.reshape(
                                *hidden_states.shape[:-1], -1
                            ).contiguous()
                            output = self.o_proj(attention)
                        if self.tp_size > 1:
                            try:
                                reduce_fn = self.tp_all_reduce
                            except AttributeError:
                                reduce_fn = all_reduce
                            output = reduce_fn(output, group=Group.TP)
                    else:
                        output = CausalAttention.forward(
                            self, hidden_states, fmha_impl, kv_cache, gate
                        )
            except BaseException:
                try:
                    _ = fmha_impl._qsa_block_selection
                except AttributeError:
                    pass
                else:
                    fmha_impl._qsa_block_selection = None
                try:
                    ready_stream = fmha_impl._qsa_selection_ready_stream
                except AttributeError:
                    ready_stream = None
                if ready_stream is not None:
                    fmha_impl._qsa_selection_ready_stream = None
                    torch.cuda.current_stream(hidden_states.device).wait_stream(
                        ready_stream
                    )
                if main_cache_mutation_started():
                    # Once the fused main writer has started, rolling back only
                    # the side pools would make the two cache views disagree.
                    # Preserve both and let the request-level exception take
                    # the fail-stop path; reused blocks are overwritten later.
                    finalize_side_cache()
                else:
                    rollback_side_cache()
                raise
            finally:
                try:
                    _ = fmha_impl._qsa_block_selection
                except AttributeError:
                    pass
                else:
                    fmha_impl._qsa_block_selection = None
                try:
                    ready_stream = fmha_impl._qsa_selection_ready_stream
                except AttributeError:
                    ready_stream = None
                if ready_stream is not None:
                    fmha_impl._qsa_selection_ready_stream = None
                    torch.cuda.current_stream(hidden_states.device).wait_stream(
                        ready_stream
                    )
            with record_function_range("qwen4.qsa.side_cache"):
                finalize_side_cache()
            return output
        return super().forward(
            hidden_states, fmha_impl, kv_cache, attention_inputs, attn_meta
        )


class Qwen4ExpDecoderLayer(Qwen3NextDecoderLayer):
    """Qwen3.8-Flash-Next layer: gated residual units instead of pre/post norms.

    Operates on the ``[..., hc_mult * hidden]`` stream. Each unit both collapses
    the stream for its sublayer and normalizes it, so there is no separate
    ``input_layernorm`` / ``post_attention_layernorm``.
    """

    _linear_factory = Qwen4LinearFactory
    _moe_layer_cls = Qwen4MoeLayer
    # Timeline range name for the attention block; per-layer value is chosen in
    # __init__. The class default keeps __new__-constructed layers (tests) working.
    _attn_profile_range = "qwen4.attn"
    _tp2_ar_hc = None

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layer_idx: int,
        moe_config,
        max_generate_batch_size: int = 0,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional[HWKernelConfig] = None,
    ) -> None:
        self._execution_role = getattr(parallelism_config, "role_type", "PDFUSION")
        super().__init__(
            config,
            parallelism_config,
            weights,
            layer_idx,
            moe_config,
            max_generate_batch_size,
            enable_cuda_graph,
            hw_kernel_config,
        )
        if self.layer_type == HybridAttentionType.LINEAR:
            from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_adapter import (
                Qwen4Sm120GdnPrefill,
            )

            native = self.self_attn.prefill_gdn
            self.self_attn.prefill_gdn = Qwen4Sm120GdnPrefill(
                native.linear_attn_config, native.parallelism_config, native.weights
            )
            from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_norm import (
                Qwen4PrefillGatedNorm,
            )

            gdn_norm = getattr(self.self_attn, "norm", None)
            if gdn_norm is not None:
                self.self_attn.norm = Qwen4PrefillGatedNorm(
                    gdn_norm, role=self._execution_role
                )
        if hasattr(self.mlp, "select_topk"):
            from rtp_llm.models_py.modules.qwen4_exp.moe.topk import Qwen4ExpMoeTopk

            self.mlp.select_topk = Qwen4ExpMoeTopk(self.mlp.select_topk)
            self.mlp.prepare_shared_expert_overlap(layer_idx=layer_idx)
        from rtp_llm.models_py.modules.qwen4_exp.tp_reduce import (
            install_target_graph_all_reduce,
        )

        self._tp2_ar_hc = None
        try:
            fp8_gdn_decode = (
                self.layer_type == HybridAttentionType.LINEAR
                and self.self_attn.use_sm90_gdn_fp8_decode
            )
        except AttributeError:
            fp8_gdn_decode = False
        install_target_graph_all_reduce(
            self.self_attn,
            self.mlp,
            fp8_gdn_decode=fp8_gdn_decode,
        )
        # Full-attention layers only; linear-attention layers have no qk norm.
        # The checkpoint's q/k gamma is stored raw for this reason, so the fused
        # version would silently drop upstream's +1 -- see norm.py.
        fused = getattr(self.self_attn, "qk_fuse_norm", None)
        if fused is not None:
            self.self_attn.qk_fuse_norm = ZeroCenteredFusedQKRMSNorm.replacing(fused)
        # Attention block name for timeline ranges: one of qwen4.gdn /
        # qwen4.qsa / qwen4.attn per hybrid layer.
        if self.layer_type == HybridAttentionType.LINEAR:
            self._attn_profile_range = "qwen4.gdn"
        else:
            try:
                has_qsa_indexer = self.self_attn.qsa_indexer is not None
            except AttributeError:
                has_qsa_indexer = False
            self._attn_profile_range = "qwen4.qsa" if has_qsa_indexer else "qwen4.attn"

    def _attention_quant_config(self, config, weights):
        if getattr(config, "_qwen4_nvfp4_source", False):
            return None
        if _config_full_fp8(config) or _config_full_fp8_nvfp4(config):
            from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

            return Fp8BlockWiseQuantConfig(is_quanted=False)
        return super()._attention_quant_config(config, weights)

    def _build_full_attention(
        self,
        config,
        parallelism_config,
        weights,
        attention_quant_config,
        hw_kernel_config,
    ):
        if not getattr(config, "enable_qwen4_qsa", False):
            return super()._build_full_attention(
                config,
                parallelism_config,
                weights,
                attention_quant_config,
                hw_kernel_config,
            )
        return Qwen4ExpAttention(
            config.getAttentionConfigs(parallelism_config.get_attn_tp_size()),
            parallelism_config,
            weights,
            config.layernorm_eps,
            config,
            attention_quant_config,
            hw_kernel_config=hw_kernel_config,
            layer_idx=self.layer_idx,
        )

    def _build_residual_modules(
        self, config: ModelConfig, weights: Dict[str, torch.Tensor]
    ) -> None:
        self.attn_hyper_connection = GatedResidual(
            weights[W.qwen4_hc_attn_norm],
            weights[W.qwen4_hc_attn_mix_down],
            weights[W.qwen4_hc_attn_mix_up],
            weights[W.qwen4_hc_attn_inject],
            hc_mult=config.hc_mult,
            norm_eps=config.layernorm_eps,
            role=getattr(self, "_execution_role", "PDFUSION"),
            weight_scales=tuple(
                weights.get(name + FP8_STORAGE_SCALE_SUFFIX)
                for name in (
                    W.qwen4_hc_attn_mix_down,
                    W.qwen4_hc_attn_mix_up,
                    W.qwen4_hc_attn_inject,
                )
            ),
        )
        self.mlp_hyper_connection = GatedResidual(
            weights[W.qwen4_hc_mlp_norm],
            weights[W.qwen4_hc_mlp_mix_down],
            weights[W.qwen4_hc_mlp_mix_up],
            weights[W.qwen4_hc_mlp_inject],
            hc_mult=config.hc_mult,
            norm_eps=config.layernorm_eps,
            role=getattr(self, "_execution_role", "PDFUSION"),
            weight_scales=tuple(
                weights.get(name + FP8_STORAGE_SCALE_SUFFIX)
                for name in (
                    W.qwen4_hc_mlp_mix_down,
                    W.qwen4_hc_mlp_mix_up,
                    W.qwen4_hc_mlp_inject,
                )
            ),
        )
        for unit in (self.attn_hyper_connection, self.mlp_hyper_connection):
            for projection in (
                unit.down_projection,
                unit.up_projection,
                unit.inject_projection,
            ):
                mark_projection_for_restart(weights, projection)
        for unit, down_name, inject_name in (
            (
                self.attn_hyper_connection,
                W.qwen4_hc_attn_mix_down,
                W.qwen4_hc_attn_inject,
            ),
            (
                self.mlp_hyper_connection,
                W.qwen4_hc_mlp_mix_down,
                W.qwen4_hc_mlp_inject,
            ),
        ):
            merged = unit.merged_down_inject
            if merged is None:
                continue
            rank = int(unit.mix_down.shape[0])
            unit.mix_down = merged[:rank]
            unit.inject = merged[rank : rank + unit.hc_mult]
            # Views are also used by captured merged GEMMs. Updating them
            # in place requires restarting, before either execution path
            # can observe a partially changed projection.
            unit.mix_down._rtp_requires_restart_for_update = True
            unit.inject._rtp_requires_restart_for_update = True
            weights[down_name] = unit.mix_down
            weights[inject_name] = unit.inject

    def forward(
        self,
        hyper_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
        attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        qsa_runtime: Optional[Qwen4ExpQSARuntimeContext] = None,
    ) -> torch.Tensor:
        base, output, gate = self.forward_deferred(
            hyper_states,
            fmha_impl,
            kv_cache=kv_cache,
            attention_inputs=attention_inputs,
            attn_meta=attn_meta,
            qsa_runtime=qsa_runtime,
        )
        with record_function_range("qwen4.hc.mlp"):
            return inject_into_residual(base, output, gate)

    def _attn_mix_reduce_fp8_mode(
        self, hyper_states: torch.Tensor, no_global_hooks: bool
    ) -> Optional[str]:
        if not (
            no_global_hooks
            and hyper_states.is_cuda
            and torch.version.hip is None
            and hyper_states.ndim == 2
            and hyper_states.shape[1] == 10240
            and 1 <= hyper_states.shape[0] <= 512
            and hyper_states.dtype == torch.bfloat16
            and not hyper_states.requires_grad
            and cached_device_capability(hyper_states.device) == (9, 0)
            and issubclass(type(self.attn_hyper_connection), GatedResidual)
            and not _has_forward_pre_hooks(self.self_attn)
            and not _has_forward_hooks(self.self_attn)
        ):
            return None
        try:
            qkvz = self.self_attn.in_proj_qkvz
        except AttributeError:
            qkvz = None
        if qkvz is not None:
            proj = qkvz
            try:
                ba = self.self_attn.in_proj_ba
            except AttributeError:
                ba = None
            if not (
                type(proj) is CudaFp8GEMMLinear
                and (proj.N, proj.K) == (8192, 2560)
                and type(ba) is Fp8Linear
                and ba.weight.shape == (48, 2560)
                and ba.weight.dtype == torch.float8_e4m3fn
                and ba.use_scaled_mm
                and ba.compute_weight is None
            ):
                return None
        else:
            try:
                proj = self.self_attn.qkv_proj
            except AttributeError:
                proj = None
            try:
                gate = self.self_attn.gate
            except AttributeError:
                gate = None
            try:
                indexer = self.self_attn.qsa_indexer
            except AttributeError:
                indexer = None
            try:
                qk_proj = indexer.qk_projection if indexer is not None else None
            except AttributeError:
                qk_proj = None
            if not (
                type(proj) is CudaFp8GEMMLinear
                and proj.K == 2560
                and proj.N > 0
                and proj.bias is None
                and type(gate) is Fp8Linear
                and type(qk_proj) is Fp8Linear
                and gate.use_scaled_mm
                and qk_proj.use_scaled_mm
                and gate.compute_weight is None
                and qk_proj.compute_weight is None
            ):
                return None
        try:
            fi_ue8m0 = proj._flashinfer_linear.scale_ue8m0
        except AttributeError:
            fi_ue8m0 = False
        try:
            dg_ue8m0 = proj._deepgemm_linear.scale_ue8m0
        except AttributeError:
            dg_ue8m0 = False
        if fi_ue8m0 or dg_ue8m0:
            return None
        v2 = hyper_states.shape[0] * 2560 >= FP8_GROUP_QUANT_V2_MIN_ELEMENTS
        return "attn_v2" if v2 else "attn_legacy"

    def _mlp_mix_reduce_fp8_mode(
        self, hyper_states: torch.Tensor, no_global_hooks: bool
    ) -> Optional[str]:
        if not (
            no_global_hooks
            and hyper_states.is_cuda
            and torch.version.hip is None
            and hyper_states.ndim == 2
            and hyper_states.shape[1] == 10240
            and 1 <= hyper_states.shape[0] <= 512
            and hyper_states.dtype == torch.bfloat16
            and not hyper_states.requires_grad
            and cached_device_capability(hyper_states.device) == (9, 0)
            and issubclass(type(self.mlp_hyper_connection), GatedResidual)
            and not _has_forward_pre_hooks(self.mlp)
            and not _has_forward_hooks(self.mlp)
        ):
            return None
        try:
            sm90_mega_moe = self.mlp._sm90_mega_moe
        except AttributeError:
            sm90_mega_moe = None
        if sm90_mega_moe is not None:
            return None
        try:
            fused_moe = self.mlp.fused_moe
        except AttributeError:
            fused_moe = None
        try:
            router = fused_moe.router if fused_moe is not None else None
        except AttributeError:
            router = None
        if router is not None and type(router).__name__ == "DeepEpLowLatencyRouter":
            return None
        try:
            quant_config = fused_moe.quant_config if fused_moe is not None else None
        except AttributeError:
            quant_config = None
        if quant_config is None:
            try:
                quant_config = router.quant_config if router is not None else None
            except AttributeError:
                quant_config = None
        if (
            quant_config is None
            or quant_config.quant_dtype != torch.float8_e4m3fn
            or not quant_config.is_block_quantized
        ):
            return None
        if is_deep_gemm_e8m0_used():
            return None
        return "moe_trt128"

    def forward_deferred(
        self,
        hyper_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
        attention_inputs: Optional[PyAttentionInputs] = None,
        attn_meta: Qwen3NextMetadata = Qwen3NextMetadata(),
        qsa_runtime: Optional[Qwen4ExpQSARuntimeContext] = None,
        pending_injection=None,
        allow_deferred_mlp_tp2: bool = False,
    ) -> tuple:
        no_global_hooks = not (
            torch.nn.modules.module._global_forward_pre_hooks
            or torch.nn.modules.module._global_forward_hooks
        )
        attn_fp8_mode = self._attn_mix_reduce_fp8_mode(hyper_states, no_global_hooks)
        attn_fp8_req = (
            MixReduceFp8Request(mode=attn_fp8_mode) if attn_fp8_mode is not None else None
        )
        attn_req_token = (
            _mix_reduce_fp8_request.set(attn_fp8_req) if attn_fp8_req is not None else None
        )
        try:
            with record_function_range("qwen4.hc.attn"):
                if pending_injection is not None:
                    previous_output, previous_gate = pending_injection
                    pending_injection = None
                    hidden_states, hyper_states, inject_weights = (
                        self.attn_hyper_connection.forward_with_injection(
                            hyper_states, previous_output, previous_gate
                        )
                    )
                    del previous_output, previous_gate
                else:
                    hidden_states, hyper_states, inject_weights = (
                        self.attn_hyper_connection(hyper_states)
                    )
        finally:
            if attn_req_token is not None:
                _mix_reduce_fp8_request.reset(attn_req_token)
        attn_kwargs = dict(
            hidden_states=hidden_states,
            fmha_impl=fmha_impl,
            kv_cache=kv_cache,
            attention_inputs=attention_inputs,
            attn_meta=attn_meta,
        )
        del hidden_states
        if qsa_runtime is not None:
            attn_kwargs["qsa_runtime"] = qsa_runtime
        tp2_ws = self._tp2_ar_hc
        attn_defer_token = None
        if (
            tp2_ws is not None
            and no_global_hooks
            and issubclass(type(self.mlp_hyper_connection), GatedResidual)
            and not _has_forward_hooks(self.self_attn)
            and not self.mlp_hyper_connection._forward_pre_hooks
            and not self.mlp_hyper_connection._forward_hooks
            and tp2_ws.supports_hyper(hyper_states)
        ):
            attn_defer_token = _attn_tp2_defer_slot.set(_DeferSlot(tp2_ws))
        attn_prequant_token = (
            _prequantized_mix_reduce.set(attn_fp8_req.result)
            if attn_fp8_req is not None and attn_fp8_req.result is not None
            else None
        )
        try:
            with record_function_range(self._attn_profile_range):
                hidden_states = self.self_attn(**attn_kwargs)
        finally:
            if attn_prequant_token is not None:
                _prequantized_mix_reduce.reset(attn_prequant_token)
            if attn_defer_token is not None:
                _attn_tp2_defer_slot.reset(attn_defer_token)
        del attn_kwargs, attn_fp8_req
        mlp_fp8_mode = self._mlp_mix_reduce_fp8_mode(hyper_states, no_global_hooks)
        mlp_fp8_req = (
            MixReduceFp8Request(mode=mlp_fp8_mode) if mlp_fp8_mode is not None else None
        )
        mlp_req_token = (
            _mix_reduce_fp8_request.set(mlp_fp8_req) if mlp_fp8_req is not None else None
        )
        try:
            with record_function_range("qwen4.hc.mlp"):
                if issubclass(type(self.mlp_hyper_connection), GatedResidual):
                    hidden_states, hyper_states, inject_weights = (
                        self.mlp_hyper_connection.forward_with_injection(
                            hyper_states, hidden_states, inject_weights
                        )
                    )
                else:
                    hyper_states = inject_into_residual(
                        hyper_states, hidden_states, inject_weights
                    )
                    hidden_states, hyper_states, inject_weights = self.mlp_hyper_connection(
                        hyper_states
                    )
        finally:
            if mlp_req_token is not None:
                _mix_reduce_fp8_request.reset(mlp_req_token)
        mlp_defer_token = None
        if (
            allow_deferred_mlp_tp2
            and tp2_ws is not None
            and no_global_hooks
            and not _has_forward_hooks(self.mlp)
            and tp2_ws.supports_hyper(hyper_states)
        ):
            try:
                shared_expert = self.mlp.shared_expert
            except AttributeError:
                shared_expert = None
            try:
                use_unified_tp_allreduce = bool(self.mlp.use_unified_tp_allreduce)
            except AttributeError:
                use_unified_tp_allreduce = False
            mlp_defer_token = _moe_tp2_defer_slot.set(
                _DeferSlot(
                    tp2_ws,
                    allow_single=(shared_expert is None or use_unified_tp_allreduce),
                )
            )
        mlp_prequant_token = (
            _prequantized_mix_reduce.set(mlp_fp8_req.result)
            if mlp_fp8_req is not None and mlp_fp8_req.result is not None
            else None
        )
        try:
            with record_function_range("qwen4.moe"):
                hidden_states = self.mlp(hidden_states)
        finally:
            if mlp_prequant_token is not None:
                _prequantized_mix_reduce.reset(mlp_prequant_token)
            if mlp_defer_token is not None:
                _moe_tp2_defer_slot.reset(mlp_defer_token)
        return hyper_states, hidden_states, inject_weights


class Qwen4ExpModel(Qwen35Model):
    """Qwen3.8-Flash-Next.

    Differs from :class:`Qwen35Model` only in the residual stream: the embedding
    is broadcast into ``hc_mult`` branches before the layer loop, every layer
    reads and writes that wide stream through its gated residual units, and the
    global mixer collapses it back while doubling as the final norm.
    """

    _decoder_layer_cls = Qwen4ExpDecoderLayer
    # Regions that are not a layer's attention region. Every one must be listed or
    # `_attention_tag` sees more than one candidate and raises -- full-attention
    # layers own three regions once the indexer is enabled.
    _side_region_tags = frozenset(
        {
            PLE_STATE_TAG,
            INDEXER_KV_TAG,
            INDEXER_STATE_TAG,
            INDEXER_ROPE_POS_TAG,
        }
    )
    _target_head_graph = None
    _head_ipc_gather = None
    _capture_mtp_target_hidden: bool = False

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
        config = model_config
        if parallelism_config.tp_size == 2:
            from rtp_llm.models_py.distributed.collective_torch import (
                prepare_tp2_p2p_allgather,
            )

            prepare_tp2_p2p_allgather(parallelism_config)
        compute_weights = (
            prepare_compute_weights(weights)
            if _config_full_fp8(config) or _config_full_fp8_nvfp4(config)
            else weights
        )
        super().__init__(
            model_config,
            parallelism_config,
            compute_weights,
            moe_config,
            max_generate_batch_size,
            fmha_config,
            py_hw_kernel_config,
        )
        global_weights = weights.global_weights
        head_weight = global_weights[W.lm_head] if W.lm_head in global_weights else None
        head_scale = (
            global_weights[W.lm_head_s] if W.lm_head_s in global_weights else None
        )
        if head_scale is None:
            head_scale_key = W.lm_head + FP8_STORAGE_SCALE_SUFFIX
            head_scale = (
                global_weights[head_scale_key]
                if head_scale_key in global_weights
                else None
            )
        fp8_lm_head = None
        if (
            head_weight is not None
            and head_weight.dtype == torch.float8_e4m3fn
            and head_scale is not None
            and head_scale.numel() == 1
        ):
            from rtp_llm.models_py.modules.base.common.fp8_linear import Fp8Linear

            fp8_lm_head = Fp8Linear(
                head_weight, head_scale, role=parallelism_config.role_type
            )
            self._fp8_lm_head = fp8_lm_head
        fp8_embedding = (
            compute_weights is not weights
            and self.owns_model_input
            and self.embed_tokens is not None
            and self.embed_tokens.weight.dtype == torch.float8_e4m3fn
        )
        if fp8_embedding:
            from rtp_llm.models_py.modules.base.common.fp8_embedding import (
                Fp8VocabEmbedding,
            )

            self.embed_tokens = Fp8VocabEmbedding(
                self.embed_tokens.weight,
                self.embed_tokens.tp_size,
                torch.device("cuda", torch.cuda.current_device()),
                weight_scale=weights.global_weights.get(
                    W.embedding + FP8_STORAGE_SCALE_SUFFIX
                ),
            )
        if fp8_embedding:
            self.embed_tokens.prepare_byte_gather(
                role=getattr(parallelism_config, "role_type", "PDFUSION")
            )
        self.ple_layers = nn.ModuleDict()
        self._capture_mtp_target_hidden = bool(getattr(self.config, "is_mtp", False))
        if getattr(self.config, "enable_qwen4_ple", False):
            self._build_ple_layers()
        from .qwen4_exp_runtime.target_head_graph import TargetHeadGraph

        self._target_head_graph = TargetHeadGraph(
            enabled=fp8_lm_head is not None
            and self.owns_model_output
            and bool(self.ple_layers)
            and not _config_is_mtp(self.config)
        )
        from rtp_llm.models_py.modules.qwen4_exp.head_ipc_gather import (
            prepare_head_ipc_gather,
        )

        self._head_ipc_gather = prepare_head_ipc_gather(
            config,
            parallelism_config,
            fp8_lm_head if self.owns_model_output else None,
        )
        from rtp_llm.models_py.modules.qwen4_exp.tp2_ar_hc_fused import (
            prepare_tp2_ar_hc_workspace,
        )

        self._tp2_ar_hc = prepare_tp2_ar_hc_workspace(config, parallelism_config)
        for layer in self.layers:
            if issubclass(type(layer), Qwen4ExpDecoderLayer):
                layer._tp2_ar_hc = self._tp2_ar_hc
        hopper_communicator = None
        if parallelism_config.tp_size > 1:
            from rtp_llm.models_py.distributed import collective_torch
            from rtp_llm.models_py.modules.qwen4_exp.moe.moe_tp_reduce import (
                prepare_moe_communicator,
            )

            if self.embed_tokens is not None:
                device = self.embed_tokens.weight.device
            else:
                first_param = next(self.parameters(), None)
                device = (
                    first_param.device
                    if first_param is not None
                    else (
                        torch.device("cuda", torch.cuda.current_device())
                        if torch.cuda.is_available()
                        else torch.device("cpu")
                    )
                )
            if (
                parallelism_config.tp_size in (2, 4, 8)
                and collective_torch._tp_group_is_single_node(parallelism_config)
                and device.type == "cuda"
                and config.hidden_size == 2560
                and torch.version.hip is None
                and cached_device_capability(device) == (9, 0)
            ):
                hopper_communicator = prepare_moe_communicator(
                    device, max_decode_rows=512
                )
            if self._tp2_ar_hc is not None:
                self._tp2_ar_hc._hopper_communicator = hopper_communicator
            from rtp_llm.models_py.modules.qwen4_exp.tp_reduce import (
                log_comm_backend_summary,
            )

            log_comm_backend_summary(
                tp2_ar_hc=self._tp2_ar_hc,
                head_ipc=self._head_ipc_gather,
                flashinfer_ar=hopper_communicator,
            )
        from rtp_llm.models_py.modules.qwen4_exp.tp_reduce import (
            install_ple_all_reduce,
            install_target_graph_all_reduce,
            prepare_target_reduce,
        )

        self._target_reduce = prepare_target_reduce(config, parallelism_config)
        dispatch = self._target_reduce
        if dispatch is not None or hopper_communicator is not None:
            for layer in self.layers:
                try:
                    fp8_gdn_decode = layer.self_attn.use_sm90_gdn_fp8_decode
                except AttributeError:
                    fp8_gdn_decode = False
                install_target_graph_all_reduce(
                    layer.self_attn,
                    layer.mlp,
                    dispatch,
                    fp8_gdn_decode=fp8_gdn_decode,
                    hopper_communicator=hopper_communicator,
                )
        if hopper_communicator is not None:
            for ple in self.ple_layers.values():
                install_ple_all_reduce(
                    ple.ple_embedding,
                    hopper_communicator=hopper_communicator,
                )

        offline_nvfp4 = _config_nvfp4_source(config)
        if compute_weights is not weights or offline_nvfp4:
            inventory = annotate_compute_inventory(
                self.weight, source_format="NVFP4" if offline_nvfp4 else None
            )
            logging.info(
                "Qwen4 weight inventory rank=%s %s",
                parallelism_config.world_rank,
                json.dumps(summarize_compute_inventory(inventory), sort_keys=True),
            )

    def _ple_execution(self) -> PLEExecution:
        execution = self.__dict__.get("_ple_execution_runtime")
        if execution is None or execution.kv_cache is not self.kv_cache:
            execution = PLEExecution(
                self.ple_layers,
                self.kv_cache,
                self.parallelism_config,
                ple_eos_token_id(self.config),
            )
            self._ple_execution_runtime = execution
        return execution

    def resource_usage(self) -> dict[str, int]:
        totals = {}
        tables = {}
        for ple in self.ple_layers.values():
            embedding = ple.ple_embedding
            for shard in embedding.shards:
                if shard.device.type == "cpu":
                    storage = shard.untyped_storage()
                    tables[storage.data_ptr()] = (storage.nbytes(), shard.is_pinned())
            for name, value in embedding.resource_usage().items():
                if name != "cpu_table_bytes":
                    totals[name] = totals.get(name, 0) + value
        totals["cpu_table_bytes"] = sum(size for size, _ in tables.values())
        totals["cpu_pinned_table_bytes"] = sum(
            size for size, pinned in tables.values() if pinned
        )
        totals["ple_layer_count"] = len(self.ple_layers)
        return totals

    def close(self) -> None:
        # C++ destroys graph runners before this hook. Drain all consumers before
        # releasing mapped CPU or graph-owned lookup storage.
        devices = {
            ple.ple_embedding.vocab_sizes.device
            for ple in self.ple_layers.values()
            if ple.ple_embedding.vocab_sizes.is_cuda
        }
        for device in devices:
            torch.cuda.synchronize(device)
        for ple in self.ple_layers.values():
            ple.ple_embedding.close()
        self._ple_execution_runtime = None
        target_reduce = self.__dict__.get("_target_reduce")
        if target_reduce is not None:
            target_reduce.close()
        head_graph = self._target_head_graph
        if head_graph is not None:
            head_graph.clear_activation()
            head_graph.outputs.clear()
        workspace = self._head_ipc_gather
        if workspace is not None:
            workspace.close()
        self._closed = True

    def try_gather_fp8_lm_head_for_tp(self, local):
        try:
            workspace = self._head_ipc_gather
        except AttributeError:
            workspace = None
        return workspace.try_gather(local) if workspace is not None else None

    def try_target_argmax_fp8_lm_head_for_tp(self, local, valid_vocab_size: int = 0):
        try:
            workspace = self._head_ipc_gather
        except AttributeError:
            workspace = None
        return (
            workspace.try_argmax(local, valid_vocab_size)
            if workspace is not None
            else None
        )

    def compute_fp8_lm_head_for_tp(self, hidden):
        with record_function_range("qwen4.lm_head"):
            head_graph = self._target_head_graph
            cached = None if head_graph is None else head_graph.take(hidden)
            return self._fp8_lm_head(hidden.to(torch.bfloat16)) if cached is None else cached

    def compute_fp8_lm_head(self, hidden):
        return self.compute_fp8_lm_head_for_tp(hidden).float()

    def initialize(self, init_resource) -> bool:
        initialized = super().initialize(init_resource)
        # The target and the draft both export their wide post-block residual:
        # target -> first draft step, draft -> subsequent draft steps.  Draft
        # configs carry is_mtp even if their wrapper does not inherit the
        # target's speculative flag.
        self._capture_mtp_target_hidden = bool(
            init_resource.is_speculative or getattr(self.config, "is_mtp", False)
        )
        return initialized

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        hidden = getattr(self, "_mtp_target_hidden_states", None)
        if hidden is None:
            return None
        if hidden.dim() != 2:
            raise RuntimeError(
                "qwen4_exp MTP target hidden state must be a packed 2-D tensor"
            )
        requested = int(num_tokens)
        if requested < 0:
            requested = int(hidden.shape[0])
        if requested > int(hidden.shape[0]):
            raise RuntimeError(
                "qwen4_exp requested MTP target hidden rows exceed the last "
                f"forward: requested={requested}, available={hidden.shape[0]}"
            )
        return hidden[:requested]

    def _try_fp8_hyper_embedding(self, inputs):
        # A target owns the HC repetition. Draft models consume the ordinary
        # H-wide embedding through their separate input projection.
        if type(self) is not Qwen4ExpModel:
            return None
        embedding = getattr(self, "embed_tokens", None)
        if not isinstance(embedding, Fp8VocabEmbedding) or embedding.tp_size != 2:
            return None
        if (
            torch.version.hip is not None
            or cached_device_capability(embedding.device) not in ((9, 0), (12, 0))
            or "forward" in embedding.__dict__
            or "word_embedding" in self.__dict__
            or embedding._forward_pre_hooks
            or embedding._forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
            or torch.nn.modules.module._global_forward_hooks
        ):
            return None
        multimodal = getattr(inputs, "multimodal_inputs", None)
        if multimodal is not None:
            for name in ("multimodal_features", "mm_features_locs"):
                value = getattr(multimodal, name, None)
                if value is not None and len(value):
                    return None
        embedding_inputs = getattr(inputs, "embedding_inputs", None)
        mask = getattr(embedding_inputs, "text_tokens_mask", None)
        return embedding.forward_hyper(
            inputs.input_ids, branches=self.hc_mult, text_tokens_mask=mask
        )

    def _initial_hyper_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        expected = int(self.config.hidden_size)
        if int(hidden_states.shape[-1]) != expected:
            raise RuntimeError(
                "qwen4_exp token embedding width mismatch: "
                f"expected {expected}, got {hidden_states.shape[-1]}"
            )
        return hidden_states.repeat(*(1,) * (hidden_states.dim() - 1), self.hc_mult)

    def make_empty_intermediate_tensors(
        self, hidden_template: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Build the materialized HyperConnection boundary used by Qwen4 PP."""
        expected = int(self.config.hidden_size)
        if hidden_template.dim() != 2 or int(hidden_template.shape[-1]) != expected:
            raise RuntimeError(
                "qwen4_exp PP warmup template must be [T, hidden_size], got "
                f"shape={tuple(hidden_template.shape)}, hidden_size={expected}"
            )
        return {"hidden_states": self._initial_hyper_states(hidden_template)}

    def _build_ple_layers(self) -> None:
        layer_ids = list(getattr(self.config, "_qwen4_ple_layer_ids", []))
        total_shards = int(getattr(self.config, "_qwen4_split_ngram_parts", 0))
        ngram_size = int(getattr(self.config, "_qwen4_ngram_size", 0))
        # Weight descriptors split with the effective attention TP topology;
        # consume the same view when validating and assembling local shards.
        tp_size = int(self.parallelism_config.get_attn_tp_size())
        tp_rank = int(self.parallelism_config.get_attn_tp_rank())
        if not layer_ids or total_shards <= 0 or ngram_size <= 1:
            raise RuntimeError("qwen4_exp PLE configuration is incomplete")
        if tp_size < 1 or total_shards % tp_size:
            raise RuntimeError(
                "qwen4_exp PLE requires an even TP shard split, got "
                f"total_shards={total_shards}, tp_size={tp_size}"
            )
        per_rank = total_shards // tp_size
        expected_shards = set(range(tp_rank * per_rank, (tp_rank + 1) * per_rank))
        prefix = W.qwen4_ple_ngram_shards + "."
        global_to_local = {
            global_layer_idx: local_layer_idx
            for local_layer_idx, global_layer_idx in enumerate(self.layer_ids())
        }

        for upstream_layer_id in layer_ids:
            global_layer_idx = int(upstream_layer_id) - 1
            if not 0 <= global_layer_idx < self.layer_num:
                raise RuntimeError(
                    "qwen4_exp PLE global layer "
                    f"{global_layer_idx} is outside [0, {self.layer_num})"
                )
            if global_layer_idx not in global_to_local:
                continue
            local_layer_idx = global_to_local[global_layer_idx]
            layer_weights = self.weight.weights[global_layer_idx]
            shard_pairs = sorted(
                (
                    (int(name[len(prefix) :]), tensor)
                    for name, tensor in layer_weights.items()
                    if name.startswith(prefix)
                ),
                key=lambda item: item[0],
            )
            shard_indices = [index for index, _ in shard_pairs]
            if set(shard_indices) != expected_shards:
                raise RuntimeError(
                    f"qwen4_exp PLE global layer {global_layer_idx} expected local shards "
                    f"{sorted(expected_shards)}, got {shard_indices}"
                )
            required = (
                W.qwen4_ple_ngram_vocab_sizes,
                W.qwen4_ple_ngram_offsets,
                W.qwen4_ple_multipliers,
                W.qwen4_ple_key_proj_w,
                W.qwen4_ple_value_proj_w,
                W.qwen4_ple_conv_w,
                W.qwen4_ple_norm_key_gamma,
                W.qwen4_ple_norm_query_gamma,
                W.qwen4_ple_norm_conv_gamma,
            )
            missing = [name for name in required if name not in layer_weights]
            if missing:
                raise RuntimeError(
                    "qwen4_exp PLE global layer "
                    f"{global_layer_idx} is missing weights {missing}"
                )
            embedding = Qwen4ExpNGramEmbedding(
                [tensor for _, tensor in shard_pairs],
                layer_weights[W.qwen4_ple_ngram_vocab_sizes],
                layer_weights[W.qwen4_ple_ngram_offsets],
                layer_weights[W.qwen4_ple_multipliers],
                ngram_size=ngram_size,
                eos_token_id=int(ple_eos_token_id(self.config)),
                shard_indices=shard_indices,
                total_shards=total_shards,
                distributed_reduce=tp_size > 1,
                weight_scale=layer_weights.get(W.qwen4_ple_ngram_scale),
                prefetch_budget_mb=getattr(self.config, "qwen4_ple_prefetch_mb", 256),
            )
            # Retain the same pinned owners in the weight/export inventory;
            # release pageable copies after this initialization scope finishes.
            try:
                storage = self.weight._fp8_storage_owner
            except AttributeError:
                storage = self.weight
            for (index, _), shard in zip(shard_pairs, embedding.shards):
                layer_weights[prefix + str(index)] = shard
                storage.weights[global_layer_idx][prefix + str(index)] = shard
            conv_weight = layer_weights[W.qwen4_ple_conv_w]
            self.ple_layers[str(local_layer_idx)] = Qwen4ExpPLELayer(
                embedding,
                layer_weights[W.qwen4_ple_key_proj_w],
                layer_weights[W.qwen4_ple_value_proj_w],
                conv_weight,
                layer_weights[W.qwen4_ple_norm_key_gamma],
                layer_weights[W.qwen4_ple_norm_query_gamma],
                layer_weights[W.qwen4_ple_norm_conv_gamma],
                hc_mult=self.config.hc_mult,
                hidden_size=self.config.hidden_size,
                conv_kernel_size=int(conv_weight.shape[-1]),
                projection_scales=tuple(
                    layer_weights.get(name + FP8_STORAGE_SCALE_SUFFIX)
                    for name in (W.qwen4_ple_key_proj_w, W.qwen4_ple_value_proj_w)
                ),
                norm_eps=self.config.layernorm_eps,
            )

            unit = self.ple_layers[str(local_layer_idx)]
            try:
                pack_decode = unit.pack_decode_projections
            except AttributeError:
                pack_decode = None
            if callable(pack_decode) and pack_decode():
                for name, view in (
                    (W.qwen4_ple_key_proj_w, unit.key_proj),
                    (W.qwen4_ple_value_proj_w, unit.value_proj),
                ):
                    layer_weights[name] = view
                    storage.weights[global_layer_idx][name] = view
                    if issubclass(type(layer_weights), PreparedWeightDict):
                        layer_weights.consumer_views[name] = WeightView(
                            name, view, None, view, False, view._base
                        )
            record_projection_consumer(
                layer_weights, W.qwen4_ple_key_proj_w, unit.key_projection
            )
            record_projection_consumer(
                layer_weights, W.qwen4_ple_value_proj_w, unit.value_projection
            )

    def cuda_graph_engram_window_size(self) -> int:
        return 4 if self.ple_layers else 0

    def on_cuda_graph_warmup(self, inputs: PyModelInputs) -> None:
        """Release eager-only state after each graph warmup forward."""
        return

    def on_cuda_graph_capture(self, graph_key: int, inputs: PyModelInputs) -> None:
        """Register the addresses used by the captured TP reduction."""
        if not get_primary_attention_inputs(inputs).is_target_verify:
            return
        target_reduce = self.__dict__.get("_target_reduce")
        if target_reduce is not None:
            target_reduce.finish_graph_capture()

    def on_cuda_graph_replay(self, graph_key: int, inputs: PyModelInputs) -> None:
        """Activate the model state belonging to the graph that just replayed."""
        if not get_primary_attention_inputs(inputs).is_target_verify:
            return
        head_graph = self._target_head_graph
        if head_graph is not None:
            head_graph.activate(graph_key)

    def requires_speculative_target_commit(self) -> bool:
        return False

    def supports_device_speculative_handoff(self) -> bool:
        try:
            parallelism = self.parallelism_config
        except AttributeError:
            parallelism = None
        try:
            role_type = parallelism.role_type
        except AttributeError:
            role_type = "PDFUSION"
        role = str(role_type).rsplit(".", 1)[-1]
        return (
            role in ("DECODE", "PDFUSION")
            and bool(self.ple_layers)
            and not _config_is_mtp(self.config)
        )

    def supports_fast_greedy_mtp_sampling(self) -> bool:
        return not _config_is_mtp(self.config)

    def _start_eager_ple_prefetch(
        self,
        inputs: PyModelInputs,
        attention_inputs,
        engram_windows: torch.Tensor | None = None,
    ):
        if not self.ple_layers:
            return {}
        with record_function_range("qwen4.ple.prefetch"):
            return self._ple_execution()._start_eager_ple_prefetch(
                inputs, attention_inputs, engram_windows
            )

    def _apply_ple(
        self,
        layer_idx: int,
        hyper_states: torch.Tensor,
        engram_windows: torch.Tensor | None,
        attention_inputs: Any,
        prefetch=None,
    ) -> torch.Tensor:
        if str(layer_idx) not in self.ple_layers:
            return hyper_states
        with record_function_range("qwen4.ple.apply"):
            return self._ple_execution()._apply_ple(
                layer_idx,
                hyper_states,
                engram_windows,
                attention_inputs,
                prefetch,
            )

    def _attention_tag(self, layer_idx: int) -> str:
        """Tag of the layer's attention region, excluding the side regions.

        A layer can own several regions, so neither ``get_layer_cache(idx)`` nor
        ``select_attention_inputs_for_layer`` can resolve attention for it: the
        former needs a sole group and the latter would hand ``self_attn`` a list.
        """
        tags = [
            t
            for t in get_layer_tags(self.kv_cache, layer_idx)
            if t not in self._side_region_tags
        ]
        if len(tags) != 1:
            raise RuntimeError(
                f"layer {layer_idx} must own exactly one attention region, got {tags}"
            )
        return tags[0]

    def _build_attn_meta(self, inputs, device, is_cuda_graph=False):
        linear_inputs = None
        if self.kv_cache is not None:
            linear_layer_idx = next(
                (
                    i
                    for i, layer in enumerate(self.layers)
                    if layer.layer_type == HybridAttentionType.LINEAR
                ),
                None,
            )
            if linear_layer_idx is not None:
                linear_inputs = select_attention_inputs_for_tag(
                    get_attention_inputs_value(inputs),
                    self._attention_tag(linear_layer_idx),
                )
        return super()._build_attn_meta(
            inputs, device, is_cuda_graph, linear_attention_inputs=linear_inputs
        )

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        """The attention regions only; side regions need no FMHA impl.

        The base implementation collects every tag of every non-linear layer,
        which for this model would include ``indexer_kv`` / ``indexer_state``
        and make ``prepare_fmha_impl`` build impls for pools that are not
        attention at all.
        """
        if self.kv_cache is None:
            return None
        tags: list[str] = []
        for layer_idx, layer in enumerate(self.layers):
            if layer.layer_type == HybridAttentionType.LINEAR:
                continue
            tag = self._attention_tag(layer_idx)
            if tag not in tags:
                tags.append(tag)
        return tags

    def _layer_fmha_impl(self, decoder_layer, fmha_impl, layer_idx: int):
        if decoder_layer.layer_type == HybridAttentionType.LINEAR:
            return None
        if not isinstance(fmha_impl, Mapping):
            return fmha_impl
        tag = self._attention_tag(layer_idx)
        try:
            return fmha_impl[tag]
        except KeyError as error:
            raise RuntimeError(
                f"FMHA impl for tag {tag!r} is missing; "
                f"available tags={list(fmha_impl)}"
            ) from error

    def _qsa_runtime_context(
        self,
        layer_idx: int,
        main_cache: LayerKVCache,
        main_inputs: PyAttentionInputs,
        attention_inputs: Any,
        metadata_cache=None,
    ) -> Qwen4ExpQSARuntimeContext:
        if self.kv_cache is None or not isinstance(attention_inputs, Mapping):
            raise RuntimeError(
                "qwen4_exp QSA requires tag-local main/indexer cache inputs"
            )
        is_draft = bool(getattr(self.config, "is_mtp", False))
        has_positions = not is_draft and INDEXER_ROPE_POS_TAG in attention_inputs
        return Qwen4ExpQSARuntimeContext(
            main_cache=main_cache,
            main_inputs=main_inputs,
            indexer_kv_cache=self.kv_cache.get_layer_cache(layer_idx, INDEXER_KV_TAG),
            indexer_kv_inputs=select_attention_inputs_for_tag(
                attention_inputs, INDEXER_KV_TAG
            ),
            indexer_state_cache=self.kv_cache.get_layer_cache(
                layer_idx, INDEXER_STATE_TAG
            ),
            indexer_state_inputs=select_attention_inputs_for_tag(
                attention_inputs, INDEXER_STATE_TAG
            ),
            is_mtp_draft=is_draft,
            metadata_cache=metadata_cache,
            position_state_cache=(
                self.kv_cache.get_layer_cache(layer_idx, INDEXER_ROPE_POS_TAG)
                if has_positions
                else None
            ),
            position_state_inputs=(
                attention_inputs[INDEXER_ROPE_POS_TAG] if has_positions else None
            ),
        )

    def _build_output_head(
        self, model_config: ModelConfig, weights: ModelWeights
    ) -> None:
        self.hc_mult = model_config.hc_mult
        self.hyper_connection_mixer = None
        if not self.owns_model_output:
            return
        self.hyper_connection_mixer = GatedResidual(
            weights.get_global_weight(W.qwen4_hc_mixer_norm),
            weights.get_global_weight(W.qwen4_hc_mixer_mix_down),
            weights.get_global_weight(W.qwen4_hc_mixer_mix_up),
            None,
            hc_mult=model_config.hc_mult,
            norm_eps=model_config.layernorm_eps,
            role=getattr(self.parallelism_config, "role_type", "PDFUSION"),
            weight_scales=(
                weights.global_weights.get(
                    W.qwen4_hc_mixer_mix_down + FP8_STORAGE_SCALE_SUFFIX
                ),
                weights.global_weights.get(
                    W.qwen4_hc_mixer_mix_up + FP8_STORAGE_SCALE_SUFFIX
                ),
                None,
            ),
        )

        for projection in (
            self.hyper_connection_mixer.down_projection,
            self.hyper_connection_mixer.up_projection,
        ):
            mark_projection_for_restart(weights.global_weights, projection)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        if self.__dict__.get("_closed", False):
            raise RuntimeError("Qwen4 model is closed")
        head_graph = self._target_head_graph
        if head_graph is not None:
            head_graph.clear_activation()
        target_reduce = self.__dict__.get("_target_reduce")
        if target_reduce is not None:
            groups = get_attention_inputs_value(inputs)
            groups = groups.values() if isinstance(groups, dict) else (groups,)
            target_reduce.active = any(
                bool(getattr(a, "is_target_verify", False)) for a in groups
            )
        compact_moe_scope = None
        try:
            config = self.config
        except AttributeError:
            config = None
        if _config_full_fp8(config):
            groups = get_attention_inputs_value(inputs)
            groups = (
                groups.values()
                if issubclass(type(groups), Mapping)
                else (groups,)
            )
            config_is_mtp = _config_is_mtp(config)
            moe_phase = None
            if not any(group.is_cuda_graph for group in groups):
                moe_phase = "eager"
            elif all(
                group.is_cuda_graph
                and (
                    group.is_target_verify
                    or not group.is_prefill
                    or config_is_mtp
                )
                for group in groups
            ):
                moe_phase = (
                    "target_verify"
                    if all(
                        group.is_target_verify
                        or (config_is_mtp and group.is_prefill)
                        for group in groups
                    )
                    else "decode"
                )
            compact_moe_scope = h20_compact_moe_phase.set(moe_phase)
        try:
            from .qwen4_exp_runtime.prefill_preflight import prefill_geometry_scope

            with prefill_geometry_scope(self, inputs, fmha_impl):
                outputs = self._forward_with_ple_prefetch(inputs, fmha_impl)
            if head_graph is not None and head_graph.enabled:
                primary = get_primary_attention_inputs(inputs)
                if primary.is_cuda_graph and primary.is_target_verify:
                    head_graph.stage(
                        self._fp8_lm_head,
                        outputs.hidden_states,
                        int(primary.input_lengths.numel()),
                    )
            return outputs
        finally:
            if target_reduce is not None:
                target_reduce.active = False
            if compact_moe_scope is not None:
                h20_compact_moe_phase.reset(compact_moe_scope)
            for ple in self.ple_layers.values():
                embedding = getattr(ple, "ple_embedding", None)
                finish = getattr(embedding, "finish_prefetch", None)
                if callable(finish):
                    finish()

    def _forward_with_ple_prefetch(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        attention_inputs = get_attention_inputs_value(inputs)
        has_side_caches = bool(self.ple_layers) or any(
            getattr(getattr(layer, "self_attn", None), "qsa_indexer", None) is not None
            for layer in self.layers
        )
        if has_side_caches and self.kv_cache is None:
            groups = (
                attention_inputs.values()
                if isinstance(attention_inputs, Mapping)
                else (attention_inputs,)
            )
            if not all(a.is_prefill and a.is_s_padded for a in groups):
                raise RuntimeError(
                    "qwen4_exp side caches are required outside prefill warmup"
                )
            capture_target_hidden = bool(
                getattr(self, "_capture_mtp_target_hidden", False)
            )
            if self.owns_model_input:
                hidden_states = self.word_embedding(inputs)
                if self.owns_model_output and not capture_target_hidden:
                    return PyModelOutputs(hidden_states)
                hyper_states = self._initial_hyper_states(hidden_states)
            else:
                hyper_states = inputs.pp_intermediates["hidden_states"]

            if not self.owns_model_output:
                outputs = PyModelOutputs(hyper_states)
                outputs.pp_intermediates = {"hidden_states": hyper_states}
                return outputs

            if not self.owns_model_input:
                hidden_states = hyper_states[:, : int(self.config.hidden_size)]
            return (
                PyModelOutputs(hidden_states, hyper_states)
                if capture_target_hidden
                else PyModelOutputs(hidden_states)
            )
        attention_inputs = prepare_state_cache_inputs(attention_inputs, self.kv_cache)
        side_cache_writers = (
            prepare_side_cache_store_writers(
                attention_inputs, self.kv_cache, layer_count=len(self.layers)
            )
            if has_side_caches
            else {}
        )
        # vLLM starts the PLE side-stream lookup after token embedding. An
        # earlier pinned-host gather can occupy every SM while vocabulary
        # lookup waits for it, despite the independent CUDA streams.
        prefetch_after_embedding = False
        if type(self) is Qwen4ExpModel and self.ple_layers:
            ple_state_inputs = select_attention_inputs_for_tag(
                attention_inputs, PLE_STATE_TAG
            )
            prefetch_after_embedding = bool(
                ple_state_inputs.is_prefill and not ple_state_inputs.is_cuda_graph
            )
        try:
            ple_engram_windows = inputs.engram_token_windows
        except AttributeError:
            ple_engram_windows = None
        ple_prefetch = (
            {}
            if prefetch_after_embedding
            else self._start_eager_ple_prefetch(
                inputs, attention_inputs, ple_engram_windows
            )
        )
        if self.owns_model_input:
            with record_function_range("qwen4.embedding"):
                prepared_hyper = self._try_fp8_hyper_embedding(inputs)
                if prepared_hyper is None:
                    layer_input_states = self.word_embedding(inputs)
                    needs_hyper_materialization = True
                else:
                    layer_input_states = prepared_hyper
                    needs_hyper_materialization = False
        else:
            prepared_hyper = None
            layer_input_states = inputs.pp_intermediates["hidden_states"]
            needs_hyper_materialization = False
        if prefetch_after_embedding:
            ple_prefetch = self._start_eager_ple_prefetch(
                inputs, attention_inputs, ple_engram_windows
            )

        is_cuda_graph = _is_cuda_graph_forward(inputs, fmha_impl)
        if not is_cuda_graph:
            self._mtp_target_hidden_states = None
        attn_meta = self._build_attn_meta(
            inputs, layer_input_states.device, is_cuda_graph
        )

        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)

        # The target tiles token embeddings here.  The MTP draft overrides the
        # hook because its input projection has already produced one distinct
        # hidden vector per hyper-connection branch.
        with record_function_range("qwen4.embedding"):
            hyper_states = (
                self._initial_hyper_states(layer_input_states)
                if needs_hyper_materialization
                else layer_input_states
            )
        del prepared_hyper, layer_input_states

        pending_injection = None
        hc_defer_shape = (
            hyper_states.ndim == 2
            and hyper_states.shape[1] == 10240
            and hyper_states.dtype == torch.bfloat16
            and 1 <= hyper_states.shape[0] <= 32768
        )
        defer_residual = should_defer_hc_residual(
            cuda=hyper_states.is_cuda,
            hip=torch.version.hip is not None,
            shape=hyper_states.shape,
            bf16=hyper_states.dtype == torch.bfloat16,
            sm=(
                cached_device_capability(hyper_states.device)
                if hc_defer_shape and hyper_states.is_cuda and torch.version.hip is None
                else None
            ),
            graph=is_cuda_graph,
        )
        layer_forward_range = make_layer_forward_range()
        qsa_metadata_cache = {}
        for i, decoder_layer in enumerate(self.layers):
            with layer_forward_range(i):
                if str(i) in self.ple_layers:
                    if pending_injection is not None:
                        hyper_states = inject_into_residual(
                            hyper_states, *pending_injection
                        )
                        pending_injection = None
                    if self.kv_cache is None:
                        raise RuntimeError(
                            "qwen4_exp PLE requires its state cache region"
                        )
                    hyper_states = self._apply_ple(
                        i,
                        hyper_states,
                        ple_engram_windows,
                        attention_inputs,
                        **({"prefetch": ple_prefetch.pop(i)} if i in ple_prefetch else {}),
                    )
                if self.kv_cache is None:
                    layer_kv_cache = None
                    layer_attention_inputs = attention_inputs
                else:
                    tag = self._attention_tag(i)
                    layer_kv_cache = self.kv_cache.get_layer_cache(i, tag)
                    layer_attention_inputs = select_attention_inputs_for_tag(
                        attention_inputs, tag
                    )
                layer_fmha_impl = self._layer_fmha_impl(decoder_layer, fmha_impl, i)
                # The engine rebuilds equivalent attention-input objects per batch,
                # so bind this layer to the exact object its sparse-GQA impl was
                # constructed with. The QSA runtime context, the impl and the
                # attention module all validate that identity before writing.
                impl_main_inputs = None
                if layer_fmha_impl is not None:
                    try:
                        impl_main_inputs = layer_fmha_impl.attn_inputs
                    except AttributeError:
                        impl_main_inputs = None
                if impl_main_inputs is not None:
                    layer_attention_inputs = impl_main_inputs
                qsa_runtime = None
                try:
                    has_qsa_indexer = bool(decoder_layer.self_attn.qsa_indexer)
                except AttributeError:
                    has_qsa_indexer = False
                if has_qsa_indexer:
                    if layer_kv_cache is None or layer_attention_inputs is None:
                        raise RuntimeError("qwen4_exp QSA requires its main cache region")
                    qsa_runtime = self._qsa_runtime_context(
                        i,
                        layer_kv_cache,
                        layer_attention_inputs,
                        attention_inputs,
                        metadata_cache=qsa_metadata_cache,
                    )
                layer_kwargs = dict(
                    kv_cache=layer_kv_cache,
                    attention_inputs=layer_attention_inputs,
                    attn_meta=attn_meta,
                    qsa_runtime=qsa_runtime,
                )
                if defer_residual and issubclass(
                    type(decoder_layer), Qwen4ExpDecoderLayer
                ):
                    hyper_states, pending_output, pending_gate = (
                        decoder_layer.forward_deferred(
                            hyper_states,
                            layer_fmha_impl,
                            pending_injection=pending_injection,
                            allow_deferred_mlp_tp2=True,
                            **layer_kwargs,
                        )
                    )
                    pending_injection = (pending_output, pending_gate)
                else:
                    if pending_injection is not None:
                        hyper_states = inject_into_residual(
                            hyper_states, *pending_injection
                        )
                        pending_injection = None
                    hyper_states = decoder_layer(
                        hyper_states, layer_fmha_impl, **layer_kwargs
                    )
                publish_layer_side_caches(self.kv_cache, i, side_cache_writers)

        # PLE and MTP/global-mixer consumers observe the materialized BF16 stream.
        if not self.owns_model_output:
            if pending_injection is not None:
                hyper_states = inject_into_residual(hyper_states, *pending_injection)
            self._mtp_target_hidden_states = None
            outputs = PyModelOutputs(hyper_states)
            outputs.pp_intermediates = {"hidden_states": hyper_states}
            return outputs

        if self.hyper_connection_mixer is None:
            raise RuntimeError("qwen4_exp output stage is missing the HC mixer")

        if (
            pending_injection is not None
            and issubclass(type(self.hyper_connection_mixer), GatedResidual)
            and not (
                self.hyper_connection_mixer._forward_pre_hooks
                or self.hyper_connection_mixer._forward_hooks
                or torch.nn.modules.module._global_forward_pre_hooks
                or torch.nn.modules.module._global_forward_hooks
            )
        ):
            with record_function_range("qwen4.final_mixer"):
                hidden_states, hyper_states, _ = (
                    self.hyper_connection_mixer.forward_with_injection(
                        hyper_states, *pending_injection
                    )
                )
            pending_injection = None
            if self._capture_mtp_target_hidden:
                self._mtp_target_hidden_states = hyper_states
            else:
                self._mtp_target_hidden_states = None
        else:
            if pending_injection is not None:
                hyper_states = inject_into_residual(hyper_states, *pending_injection)

            if self._capture_mtp_target_hidden:
                # The pre-collapse stream is the MTP input. Return it as a
                # first-class output: graph replay does not rerun Python, so a
                # mutable model attribute alone would expose the capture-time rows.
                self._mtp_target_hidden_states = hyper_states
            else:
                self._mtp_target_hidden_states = None
            with record_function_range("qwen4.final_mixer"):
                hidden_states, _, _ = self.hyper_connection_mixer(hyper_states)
        if self._mtp_target_hidden_states is not None:
            return PyModelOutputs(hidden_states, self._mtp_target_hidden_states)
        return PyModelOutputs(hidden_states)
