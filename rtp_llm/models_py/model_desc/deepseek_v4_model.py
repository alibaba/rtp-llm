"""DeepSeek-V4 integration into RTP-LLM's `GptModelBase` framework.

Shape mirrors `qwen3.py`: the Model owns weights (via ``self.v4``, which
holds embed/layers/norm/head) and dispatches prefill / decode. The
per-layer loops themselves live in sibling packages:

  * :mod:`rtp_llm.models_py.modules.dsv4.prefill` — prefill forward,
    block-table builder, CP metadata binding, PD cache_store writer
  * :mod:`rtp_llm.models_py.modules.dsv4.decode.forward` — decode
    forward, eager metadata builder, paged pool spec derivation

``DeepSeekV4Model`` is a thin orchestrator: ``forward`` dispatches
prefill/decode and handles the per-request split; everything else is
a free-function call into one of those two packages.

  - `forward(PyModelInputs) -> PyModelOutputs` returns [total_tokens, hidden_dim]
    pre-lm-head hidden states; engine applies lm_head + sampling externally.
  - KV pools are the framework BlockPools (``self.kv_cache``). The handle is
    read on every forward and threaded as ``kv_cache=`` to each layer; per-
    request block tables come from the per-tag
    ``attention_inputs[tag].kv_cache_kernel_block_id_device`` via
    ``kv_cache_utils.build_block_tables``.

Weight loading: `_initialize_impl` reads `self.weight` (a `ModelWeights`
populated by the framework's fastsafetensors loader via
`DeepSeekV4Weight._get_hf_layer_weight_info`) and hands it directly to
`V4Transformer(args, mw=self.weight)`. Each dsv4 sub-module's factory
mode reads tensors from `mw.global_weights[W.*]` and
`mw.weights[layer_id][W.v4_*]` (W tag enum, no string keys).
"""

import logging
import os
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from typing import Any, Optional, Tuple

import torch

from rtp_llm.config.cuda_graph import (
    CudaGraphSelectionMode,
    GenerationPrefillCudaGraphUnsupportedBackend,
)
from rtp_llm.config.layer_partition import stage_layer_range
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.rank_layout import Group, RankLayout
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.chunk_env import (
    DSV4_CHUNK_TOKENS_ENV,
    chunked_moe_enabled,
    dsv4_global_chunk_tokens_configured,
    moe_chunk_tokens_from_env,
)
from rtp_llm.models_py.modules.dsv4.decode.forward import (
    build_paged_pool_specs,
    forward_decode,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention_backend import (
    cuda_device_index,
    get_sparse_attention_backend,
)
from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
    FlashInferSparseMlaWorkspace,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs
from rtp_llm.models_py.modules.dsv4.pipeline import (
    Dsv4StagePlan,
    make_mhc_intermediates,
    make_stage_output,
    read_mhc_intermediate,
)
from rtp_llm.models_py.modules.dsv4.prefill.forward import forward_prefill
from rtp_llm.models_py.modules.dsv4.transformer import V4Args, V4Transformer
from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import DecodeMoePlan
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    cp_padded_tokens_per_rank_bound,
    resolve_moe_max_tokens_per_rank,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
)
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.ops import RoleType
from rtp_llm.utils.warmup import model_warm_up_enabled


def validate_execution_providers(
    device: torch.device,
    *,
    model_name: str = "DeepSeek-V4",
    role_type: Optional[RoleType] = None,
) -> None:
    """Validate required attention, projection, and MoE execution providers on ``device``."""
    index = cuda_device_index(device)
    if index is not None and is_sm120(torch.device("cuda", index)):
        _validate_execution_providers(index, model_name, role_type)


@cache
def _validate_execution_providers(
    index: int,
    model_name: str = "DeepSeek-V4",
    role_type: Optional[RoleType] = None,
) -> None:
    # Imported here: SM120-only provider modules load only on SM120 workers.
    from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
        sparse_mla_available,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.grouped_fp4 import (
        has_fp8_fp4_grouped_kernel,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.flashinfer_decode import (
        flashinfer_decode_available,
    )

    device = torch.device("cuda", index)
    try:
        deep_gemm = import_module("deep_gemm")
    except (ImportError, AttributeError, OSError, RuntimeError):
        deep_gemm = None

    deepgemm_ops_available = False
    if deep_gemm is not None:
        try:
            deepgemm_ops_available = all(
                callable(op)
                for op in (
                    deep_gemm.fp8_gemm_nt,
                    deep_gemm.fp8_einsum,
                    deep_gemm.tf32_hc_prenorm_gemm,
                    deep_gemm.fp8_fp4_mqa_logits,
                    deep_gemm.fp8_fp4_paged_mqa_logits,
                    deep_gemm.get_paged_mqa_logits_metadata,
                )
            )
        except AttributeError:
            deepgemm_ops_available = False

    checks = [
        ("the SM120 DeepGEMM operations", deepgemm_ops_available),
        ("the SM120 sparse MLA operation", sparse_mla_available()),
        (
            "the DeepGEMM grouped FP8xFP4 MoE operation",
            has_fp8_fp4_grouped_kernel(device),
        ),
    ]
    if role_type != RoleType.PREFILL:
        checks.append(
            (
                "the SM120 FlashInfer decode MoE providers",
                flashinfer_decode_available(device),
            )
        )

    missing = [name for name, available in checks if not available]
    if missing:
        raise RuntimeError(
            f"{model_name} on SM120 requires the x86 CUDA 13 RTP-LLM build; "
            "this environment lacks " + ", ".join(missing)
        )


def _materialize_meta_buffers(module: torch.nn.Module, device: str) -> int:
    """Walk the module tree and replace any meta-device buffer with a
    zeroed real-device tensor of the same shape/dtype. Factory-mode
    construction builds V4Transformer under `torch.device("meta")` to
    skip placeholder allocations; this pass re-materializes the
    non-parameter buffers (kv_cache, kv_state, score_state, etc.) so
    forward() can read and write them."""
    count = 0
    for mod in module.modules():
        for name, buf in list(mod._buffers.items()):
            if buf is None:
                continue
            if buf.device.type == "meta":
                mod._buffers[name] = torch.zeros(
                    buf.shape,
                    dtype=buf.dtype,
                    device=device,
                )
                count += 1
    return count


from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs


def _is_decode_fmha(fmha_impl: Any) -> bool:
    """True when ``fmha_impl`` is one of the dsv4 captured decode impls.
    Imports are lazy so missing FP8 builds don't bring the module down."""
    if fmha_impl is None:
        return False
    from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
        DSv4DecodeFmhaImpl,
    )

    decode_types: tuple = (DSv4DecodeFmhaImpl,)
    try:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )

        decode_types = (DSv4DecodeFmhaImpl, DSv4DecodeFmhaImplFP8)
    except ImportError:
        pass
    return isinstance(fmha_impl, decode_types)


@dataclass(frozen=True)
class Dsv4MtpHiddenBufferSpec:
    token_capacity: int
    hc_dim: int


class Dsv4SharedRuntimeBufferStore:

    _instance: Optional["Dsv4SharedRuntimeBufferStore"] = None
    _mtp_hidden_requested = False

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        mtp_hidden_enabled: bool,
        mtp_hidden: Optional[Dsv4MtpHiddenBufferSpec],
    ) -> None:
        device = torch.device(device)
        self._mtp_hidden_enabled = bool(mtp_hidden_enabled)
        self._mtp_hidden_token_capacity = (
            int(mtp_hidden.token_capacity) if mtp_hidden is not None else 0
        )
        self._mtp_hidden_hc_dim = (
            int(mtp_hidden.hc_dim) if mtp_hidden is not None else 0
        )
        self._mtp_hidden_storage = (
            torch.empty(
                self._mtp_hidden_token_capacity,
                self._mtp_hidden_hc_dim,
                dtype=dtype,
                device=device,
            )
            if self._mtp_hidden_enabled
            else None
        )
        self._subscribers: list[torch.nn.Module] = []

    @classmethod
    def instance(cls) -> "Dsv4SharedRuntimeBufferStore":
        assert cls._instance is not None, "Dsv4SharedRuntimeBufferStore is not bound"
        return cls._instance

    @classmethod
    def _reset_for_test(cls) -> None:
        cls._instance = None
        cls._mtp_hidden_requested = False

    @classmethod
    def mtp_hidden_requested(cls) -> bool:
        return cls._mtp_hidden_requested or (
            cls._instance is not None and cls._instance.mtp_hidden_enabled
        )

    @classmethod
    def enable_mtp_hidden(cls) -> None:
        if cls._instance is not None and not cls._instance.mtp_hidden_enabled:
            raise RuntimeError(
                "Dsv4SharedRuntimeBufferStore: cannot enable MTP hidden buffer "
                "after shared storage has been allocated"
            )
        cls._mtp_hidden_requested = True

    @classmethod
    def get_or_create(
        cls,
        device: torch.device,
        dtype: torch.dtype,
        mtp_hidden: Optional[Dsv4MtpHiddenBufferSpec] = None,
    ) -> "Dsv4SharedRuntimeBufferStore":
        if cls._instance is None:
            cls._instance = cls(
                device=device,
                dtype=dtype,
                mtp_hidden_enabled=cls._mtp_hidden_requested,
                mtp_hidden=mtp_hidden,
            )
        else:
            cls._instance._validate_request(
                mtp_hidden_token_capacity=(
                    int(mtp_hidden.token_capacity) if mtp_hidden is not None else 0
                ),
            )
        return cls._instance

    @property
    def mtp_hidden_enabled(self) -> bool:
        return self._mtp_hidden_enabled

    def bind(
        self,
        module: torch.nn.Module,
    ) -> Optional[torch.Tensor]:
        if not any(existing is module for existing in self._subscribers):
            self._subscribers.append(module)
        self._sync_subscribers()
        return self._views()

    def _validate_request(
        self,
        *,
        mtp_hidden_token_capacity: int,
    ) -> None:
        if mtp_hidden_token_capacity > self._mtp_hidden_token_capacity:
            raise RuntimeError(
                "Dsv4SharedRuntimeBufferStore: cannot grow MTP hidden capacity "
                f"from {self._mtp_hidden_token_capacity} to "
                f"{mtp_hidden_token_capacity} after first bind"
            )

    def _views(self) -> Optional[torch.Tensor]:
        return self._mtp_hidden_storage

    def _sync_subscribers(self) -> None:
        mtp_hidden_buffer = self._views()
        for module in self._subscribers:
            module._bind_runtime_buffers(mtp_hidden_buffer)


def _resolve_dsv4_moe_strategy(moe_config) -> str:
    """Forward the public MoE strategy to the generic strategy registry."""
    if moe_config is None:
        return "auto"
    requested = str(moe_config.moe_strategy or "auto").strip()
    return requested or "auto"


def _is_prefill_only_role(parallelism_config) -> bool:
    try:
        role_type = parallelism_config.role_type
    except AttributeError:
        role_type = None
    return role_type == RoleType.PREFILL or (
        str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"
    )


def resolve_moe_cp_size(
    prefill_cp_size: int, tp_size: int, *, is_decode_role: bool
) -> int:
    """Return physical MoE context-parallel size (disabled on decode-only roles)."""
    return int(tp_size) if (int(prefill_cp_size) > 1 and not is_decode_role) else 1


def _read_parallel_int(getter, default: int) -> int:
    try:
        return int(getter() or default)
    except AttributeError:
        return default


def _apply_parallelism_to_v4_args(args: V4Args, parallelism_config) -> None:
    """Apply runtime parallelism fields (incl. CP attention TP=1) onto V4Args."""
    if parallelism_config is None:
        return
    try:
        get_attn_tp_size = parallelism_config.get_attn_tp_size
    except AttributeError:
        args.tp_size = _read_parallel_int(lambda: parallelism_config.tp_size, 1)
        args.tp_rank = _read_parallel_int(lambda: parallelism_config.tp_rank, 0)
    else:
        args.tp_size = int(get_attn_tp_size() or 1)
        args.tp_rank = int(parallelism_config.get_attn_tp_rank() or 0)
    args.ep_size = _read_parallel_int(lambda: parallelism_config.ep_size, 1)
    args.ep_rank = _read_parallel_int(lambda: parallelism_config.ep_rank, 0)
    args.dp_size = _read_parallel_int(lambda: parallelism_config.dp_size, 1)
    args.dp_rank = _read_parallel_int(lambda: parallelism_config.dp_rank, 0)
    args.world_size = _read_parallel_int(lambda: parallelism_config.world_size, 1)
    args.world_rank = _read_parallel_int(lambda: parallelism_config.world_rank, 0)


def _resolve_dsv4_moe_inter_dim(model_config: ModelConfig) -> int:
    """Resolve one routed expert's width and validate shared-expert metadata."""
    n_shared_experts = int(model_config.n_shared_experts)
    if n_shared_experts < 0:
        raise ValueError(
            "DeepSeek-V4 n_shared_experts must be non-negative, got "
            f"{n_shared_experts}"
        )

    moe_inter_dim = int(model_config.moe_inter_size)
    shared_inter_dim = int(model_config.inter_size)
    if moe_inter_dim <= 0:
        if (
            n_shared_experts > 0
            and shared_inter_dim > 0
            and shared_inter_dim % n_shared_experts == 0
        ):
            moe_inter_dim = shared_inter_dim // n_shared_experts
        else:
            raise ValueError(
                "DeepSeek-V4 moe_inter_size must resolve to a positive routed "
                f"expert width, got moe_inter_size={model_config.moe_inter_size}, "
                f"inter_size={model_config.inter_size}, "
                f"n_shared_experts={n_shared_experts}"
            )

    expected_shared_inter_dim = n_shared_experts * moe_inter_dim
    if n_shared_experts > 0 and shared_inter_dim != expected_shared_inter_dim:
        raise ValueError(
            "DeepSeek-V4 shared-expert width is inconsistent with routed expert "
            f"metadata: inter_size={shared_inter_dim}, expected "
            f"n_shared_experts * moe_inter_size={expected_shared_inter_dim}"
        )
    return moe_inter_dim


def _args_from_model_config(
    model_config: ModelConfig,
    max_generate_batch_size: int = 4,
    moe_config=None,
) -> V4Args:
    from rtp_llm.ops import KvCacheDataType, RoleType

    attn_config = model_config.attn_config
    rope_config = attn_config.rope_config
    fp8_kv_cache = attn_config.kv_cache_dtype == KvCacheDataType.FP8
    return V4Args(
        vocab_size=model_config.vocab_size,
        dim=model_config.hidden_size,
        n_heads=attn_config.head_num,
        n_layers=model_config.num_layers,
        n_mtp_layers=0,  # MTP wiring lands later; main-layer inference first.
        q_lora_rank=attn_config.q_lora_rank,
        head_dim=attn_config.size_per_head,
        rope_head_dim=attn_config.rope_head_dim,
        o_groups=attn_config.o_groups,
        o_lora_rank=attn_config.o_lora_rank,
        window_size=attn_config.sliding_window,
        kernel_tokens_per_block=attn_config.kernel_tokens_per_block,
        compress_ratios=list(attn_config.layer_compress_ratios)[
            : model_config.num_layers
        ],
        rope_theta=float(rope_config.base),
        compress_rope_theta=float(attn_config.compress_rope_theta),
        rope_factor=float(rope_config.scale) if rope_config.scale else 1.0,
        beta_fast=int(rope_config.factor2) if rope_config.factor2 else 32,
        beta_slow=int(rope_config.factor1) if rope_config.factor1 else 1,
        original_seq_len=int(rope_config.max_pos) if rope_config.max_pos else 0,
        index_n_heads=attn_config.indexer_head_num,
        index_head_dim=attn_config.indexer_head_dim,
        index_topk=attn_config.indexer_topk,
        moe_inter_dim=_resolve_dsv4_moe_inter_dim(model_config),
        n_routed_experts=model_config.expert_num,
        n_physical_experts=int(
            model_config.eplb_config.phy_exp_num(model_config.expert_num)
        ),
        n_shared_experts=int(model_config.n_shared_experts),
        moe_strategy=_resolve_dsv4_moe_strategy(moe_config),
        n_activated_experts=model_config.moe_k,
        score_func={0: "softmax", 1: "sigmoid", 2: "sqrtsoftplus"}[
            model_config.scoring_func
        ],
        route_scale=float(model_config.routed_scaling_factor),
        swiglu_limit=float(model_config.swiglu_limit),
        n_hash_layers=int(model_config.num_hash_layers),
        hc_mult=int(model_config.hc_mult),
        hc_sinkhorn_iters=int(model_config.hc_sinkhorn_iters),
        hc_eps=float(model_config.hc_eps),
        norm_eps=float(model_config.layernorm_eps),
        max_batch_size=max_generate_batch_size,  # from framework, supports concurrent requests
        max_seq_len=int(model_config.max_seq_len) or 4096,
        # A scheduler-admitted prefill batch can exceed one request's max_seq_len.
        # CP, decode and chunk limits are applied after this initial batch bound.
        max_tokens_per_rank=int(
            model_config.moe_prefill_max_tokens_per_rank
            if model_config.moe_prefill_max_tokens_per_rank is not None
            else (int(model_config.max_seq_len) or 4096)
        ),
        fp8_kv_cache=fp8_kv_cache,
    )


class DeepSeekV4Model(GptModelBase):
    """Framework-facing model: owns a V4Transformer, feeds framework IO into it."""

    # Whether this model captures aux hidden features for DSpARK. The draft
    # carries the capture ids too (for the shared-buffer row-width
    # derivation) but never captures; DeepSeekV4DSparkModel overrides this.
    _captures_aux_hidden = True

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config,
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

        # Build V4Transformer with matching args.
        args = _args_from_model_config(
            model_config,
            max_generate_batch_size,
            moe_config=moe_config,
        )
        is_prefill_only = _is_prefill_only_role(parallelism_config)
        try:
            pp_size = int(parallelism_config.pp_size)
        except AttributeError:
            pp_size = 1
        try:
            pp_rank = int(parallelism_config.pp_rank)
        except AttributeError:
            pp_rank = 0
        try:
            is_draft = bool(model_config.is_mtp)
        except AttributeError:
            is_draft = False
        tail_ids = (
            stage_layer_range(parallelism_config.pp_stage_layer_counts, pp_size - 1)
            if pp_size > 1 and not is_draft
            else None
        )
        args.stage_plan = Dsv4StagePlan(
            self.layer_ids() if pp_size > 1 else range(args.n_layers),
            args.n_layers,
            pp_size,
            pp_rank,
            is_draft,
            tail_ids,
        )
        if pp_size > 1 and not is_prefill_only:
            raise ValueError("DeepSeek-V4 pipeline parallelism requires PREFILL")
        if pp_size > 1:
            args.moe_rank_layout = RankLayout.from_parallelism_config(
                parallelism_config
            )
            logging.info(
                "[DeepSeekV4Model] resolved pipeline placement %s", args.stage_plan
            )
        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            try:
                raw_role = parallelism_config.role_type
            except AttributeError:
                raw_role = None
            role_type = (
                RoleType.PREFILL
                if is_prefill_only
                else (raw_role if type(raw_role) is RoleType else None)
            )
            validate_execution_providers(
                device, model_name="DeepSeek-V4", role_type=role_type
            )
            if args.fp8_kv_cache:
                get_sparse_attention_backend(device).validate_sparse_envelope(
                    window_size=args.window_size,
                    max_seq_len=args.max_seq_len,
                    compress_ratios=args.compress_ratios,
                    index_topk=args.index_topk,
                )
        self._max_generate_batch_size = int(max_generate_batch_size)
        assert self._max_generate_batch_size > 0, (
            "max_generate_batch_size must be positive, "
            f"got {self._max_generate_batch_size}"
        )
        self._gen_num_per_cycle = int(model_config.gen_num_per_cycle)
        # Python-only DSpARK config, populated on the target model by the
        # speculative-engine setup. ``getattr`` keeps older ModelConfig
        # bindings and all non-DSpARK paths unchanged.
        self._capture_aux_hidden_layer_ids = tuple(
            int(layer_id)
            for layer_id in (
                getattr(model_config, "capture_aux_hidden_layer_ids", None) or ()
            )
        )
        if self._captures_aux_hidden and args.stage_plan.partitioned:
            args.stage_plan.validate_draft_taps(self._capture_aux_hidden_layer_ids)
        if self._capture_aux_hidden_layer_ids and args.stage_plan.owns_head:
            # DSpARK: the captured aux features ride the shared MTP hidden
            # buffer instead of a dedicated output channel. The factory sets
            # the capture ids on both the target and the draft config, so
            # whichever model binds the store first derives the same row
            # width in _bind_runtime_buffers; only the target actually
            # captures (see _captures_aux_hidden).
            Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
        # MoE inter dim from V4 config: explicit (not inter_size which in RTP-LLM
        # is n_shared_experts * moe_intermediate_size for DeepSeek). Use moe_config
        # if available; else read from config's hidden_size-derived fallback.
        if (
            moe_config is not None
            and getattr(moe_config, "moe_inter_padding_size", 0) > 0
        ):
            args.moe_inter_dim = int(moe_config.moe_inter_padding_size)
        else:
            args.moe_inter_dim = _resolve_dsv4_moe_inter_dim(model_config)

        # S7 scaffold: thread the framework's parallelism config into V4Args.
        # No behavior change at TP=1; the fields are read by future patches
        # (see docs/dsv4/parallel_design.md) when sharding lands per-module.
        #
        # When CP is enabled (``prefill_cp_config.is_enabled()``), RTP-LLM
        # REPURPOSES the TP process group as the CP group — every attn
        # module must see ``tp_size = 1`` so it does NOT shard heads, and
        # the sequence-axis work instead runs via CP.  The helper
        # ``ParallelismConfig.get_attn_tp_size()`` already returns 1 in
        # that case; use it instead of raw ``tp_size``.
        _apply_parallelism_to_v4_args(args, parallelism_config)
        if args.world_size > 1:
            logging.info(
                "[DeepSeekV4Model] parallelism: world=%d tp=%d/%d ep=%d/%d dp=%d/%d",
                args.world_size,
                args.tp_rank,
                args.tp_size,
                args.ep_rank,
                args.ep_size,
                args.dp_rank,
                args.dp_size,
            )

        # Resolve CP padding at initialize(), once the scheduler's maximum
        # context batch size is available. Each request is padded separately.
        cp_size = 1
        if (
            parallelism_config is not None
            and getattr(parallelism_config, "prefill_cp_config", None) is not None
        ):
            try:
                if parallelism_config.prefill_cp_config.is_enabled():
                    cp_size = int(getattr(parallelism_config, "tp_size", 1) or 1)
            except Exception:  # pyi-only stub or non-CP build
                pass
        self._prefill_cp_size = int(cp_size)
        self._is_speculative = False
        self._is_decode_role = False
        self._shared_runtime_buffers: Optional[Dsv4SharedRuntimeBufferStore] = None

        logging.info(
            "[DeepSeekV4Model] V4Args: n_layers=%d n_heads=%d head_dim=%d q_lora=%d "
            "o_groups=%d n_experts=%d n_act=%d moe_inter=%d win=%d hc_mult=%d "
            "compress_ratios[:8]=%s score=%s route_scale=%g swiglu_limit=%g",
            args.n_layers,
            args.n_heads,
            args.head_dim,
            args.q_lora_rank,
            args.o_groups,
            args.n_routed_experts,
            args.n_activated_experts,
            args.moe_inter_dim,
            args.window_size,
            args.hc_mult,
            list(args.compress_ratios)[:8],
            args.score_func,
            args.route_scale,
            args.swiglu_limit,
        )
        self._v4_args = args
        self._attn_workspace = FlashInferSparseMlaWorkspace()
        self._moe_workspace = MoeWorkspace()
        # Surface FP8 KV-cache flag at the Model level so
        # ``prepare_fmha_impl`` can dispatch BF16 / FP8 decode FMHA impls
        # without re-reading attn_config.
        self.fp8_kv_cache = bool(args.fp8_kv_cache)

        # Defer V4Transformer construction to `initialize()` where each
        # dsv4 sub-module reads its weights directly from the framework's
        # ``ModelWeights`` via ``mw.global_weights[W.*]`` /
        # ``mw.weights[layer_id][W.v4_*]``.
        self.v4: Optional[V4Transformer] = None

        self._materialized = False
        self._ckpt_path: str = model_config.ckpt_path

        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        return hidden_states.mean(dim=-2)

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        # Prefill forward owns HC reduction and final normalization.
        return hidden_states

    def get_eplb_layers(self):
        return [
            layer.ffn.fused_moe.eplb_layer
            for layer in self.v4.layers
            if layer.ffn is not None
        ]

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        try:
            return self._initialize_impl(init_resource)
        except BaseException as e:
            import traceback

            logging.error(
                "[DeepSeekV4Model] initialize() raised %s: %s\nTraceback:\n%s",
                type(e).__name__,
                e,
                traceback.format_exc(),
            )
            raise

    def _resolve_shared_token_capacity(self) -> int:
        if self._is_decode_role:
            return resolve_moe_max_tokens_per_rank(
                max_seq_len=int(self._v4_args.max_seq_len),
                current_max_tokens_per_rank=int(self._v4_args.max_tokens_per_rank),
                cp_size=1,
                max_generate_batch_size=int(self._max_generate_batch_size),
                is_decode_role=True,
                is_speculative=self._is_speculative,
                gen_num_per_cycle=self._gen_num_per_cycle,
            )
        cp_size = int(self._prefill_cp_size)
        if cp_size > 1:
            return (
                cp_padded_tokens_per_rank_bound(int(self._v4_args.max_seq_len), cp_size)
                * self._max_context_batch_size
            )
        return self._v4_args.max_seq_len * self._max_context_batch_size

    def _resolve_mtp_hidden_token_capacity(self) -> int:
        return self._resolve_shared_token_capacity()

    def _resolve_prefill_q_token_capacity(self) -> int:
        return self._resolve_shared_token_capacity()

    def _resolve_mtp_last_hidden_token_capacity(self) -> Optional[int]:
        return None

    def _resolve_prefill_ws_gather_widths(self) -> Tuple[int, int]:
        """Per-row element counts for the concurrent compressor CP gather roles.

        Main CSA/HCA compressor and nested indexer compressor widths are sized
        off ``V4Args`` STATIC dims, NOT the runtime layer compositions.

        Widths are the protocol-level UPPER BOUND for each role, independent
        of how many CSA/HCA layers the current model happens to instantiate:
          * main: ``2 * 2 * args.head_dim`` (the widest fused projection from
            ``CompressorFP8.start_prefill`` — CSA uses ``coff=2``, HCA uses
            ``coff=1``; we always pre-reserve the CSA size). fp32 elements
            (compressor uses fp32 fused gather).
          * indexer: ``2 * 2 * args.index_head_dim`` (nested indexer
            compressor is CSA-only → ``coff=2``). fp32 elements.

        Whether a model actually USES a role on some layer is irrelevant for
        sizing — the union buffer is ``max(q_bytes, 2*main+2*idx)`` and q
        dominates in practice, so over-reserving costs nothing while keeping the
        union BYTE-IDENTICAL across the main forward and the MTP draft forward.
        That identity is what lets the caching allocator hand the same block
        back to the draft at the main→draft boundary — the whole reason the
        per-forward workspace exists. Doing it any other way would re-introduce
        the allocator fragmentation we built this to avoid.
        """
        head_dim = int(self._v4_args.head_dim)
        index_head_dim = int(self._v4_args.index_head_dim)
        main_w = 2 * 2 * head_dim
        idx_w = 2 * 2 * index_head_dim
        return main_w, idx_w

    def _initialize_commit_only(
        self, init_resource: PyModelInitResources, device_str: str
    ) -> bool:
        """Initialize an attention-only DSpARK PREFILL commit model."""
        logging.info(
            "[DeepSeekV4Model] building DSpARK commit-only transformer "
            "(layers=%d, globals=%d)",
            len(self.weight.weights),
            len(self.weight.global_weights),
        )
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                self.v4 = V4Transformer(
                    self._v4_args,
                    mw=self.weight,
                    attn_workspace=self._attn_workspace,
                    moe_workspace=self._moe_workspace,
                )
        finally:
            torch.set_default_dtype(prev_dtype)

        for layer in self.v4.layers:
            layer.attn.init_rope_cache(device=device_str)

        self._load_extra_weights(self.weight)
        del self.weight
        self._bind_runtime_buffers(torch.device(device_str))
        self._materialized = True
        return True

    def _bind_runtime_buffers(self, device: torch.device) -> None:
        assert self.v4 is not None
        mtp_hidden = None
        mtp_last_hidden_capacity = None
        try:
            stage = self.v4.stage_plan
        except AttributeError:
            stage = None
        if (
            stage is None or stage.owns_head
        ) and Dsv4SharedRuntimeBufferStore.mtp_hidden_requested():
            # MTP rows are the pre-hc residual (hc_mult*dim); DSpARK rows are
            # the captured aux features (len(capture_ids)*dim). Target and
            # draft carry the same capture ids in their configs, so both
            # derive the same width regardless of bind order.
            hc_dim = (
                len(self._capture_aux_hidden_layer_ids) * int(self._v4_args.dim)
                if self._capture_aux_hidden_layer_ids
                else int(self._v4_args.hc_mult) * int(self._v4_args.dim)
            )
            mtp_hidden = Dsv4MtpHiddenBufferSpec(
                token_capacity=self._resolve_mtp_hidden_token_capacity(),
                hc_dim=hc_dim,
            )
            if self._is_speculative:
                mtp_last_hidden_capacity = (
                    self._resolve_mtp_last_hidden_token_capacity()
                )

        # Per-forward prefill workspace dims (max-sized; consumed by
        # ``forward_layers`` to build a per-forward ``PrefillWorkspace``). These
        # are plain ints — config, not buffers — so they carry no cross-forward
        # lifetime. CP gather/restore region is sized only when CP is active.
        cp_size = int(self._prefill_cp_size)
        q_rows = int(self._resolve_prefill_q_token_capacity())
        q_dim = int(self._v4_args.n_heads) * int(self._v4_args.head_dim)
        if cp_size > 1:
            full_rows = q_rows * cp_size
            main_w, idx_w = self._resolve_prefill_ws_gather_widths()
        else:
            full_rows = 0
            main_w = 0
            idx_w = 0
        self.v4._bind_prefill_workspace_dims(q_rows, q_dim, full_rows, main_w, idx_w)

        self._shared_runtime_buffers = Dsv4SharedRuntimeBufferStore.get_or_create(
            device=device,
            dtype=torch.bfloat16,
            mtp_hidden=mtp_hidden,
        )
        self._shared_runtime_buffers.bind(self.v4)

        if mtp_last_hidden_capacity is not None:
            self.v4._allocate_mtp_last_hidden_buffer(
                device,
                mtp_last_hidden_capacity,
            )

    def _warmup_mega_moe(self, device_str: str) -> None:
        import torch.distributed as dist

        moe_layer = self.v4.layers[0].ffn
        try:
            strategy_name = moe_layer.strategy_name
        except AttributeError:
            return
        if strategy_name not in ("mega_moe", "mega_moe_se"):
            return
        executor = moe_layer.fused_moe.fused_experts
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        cfg = executor.cfg
        x = torch.zeros((1, int(cfg.dim)), dtype=torch.bfloat16, device=device_str)
        weights = torch.zeros(
            (1, int(cfg.n_activated_experts)), dtype=torch.float32, device=device_str
        )
        weights[:, 0] = 1.0
        start = int(cfg.local_expert_start)
        end = max(int(cfg.local_expert_end), start + 1)
        # The direct executor consumes physical IDs, bypassing logical mapping.
        indices = (
            torch.arange(
                int(cfg.n_activated_experts), dtype=torch.int64, device=device_str
            )
            % (end - start)
        ) + start
        executor(x, weights, indices.unsqueeze(0).contiguous(), expert_load=None)
        torch.cuda.synchronize()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        logging.info("[DeepSeekV4Model] MegaMoE prewarm done")

    def _initialize_impl(self, init_resource: PyModelInitResources) -> bool:
        # Called by the engine after construction and before forward.
        super().initialize(init_resource)
        if self._materialized:
            return True

        device = (
            next(iter(self.weight.global_weights.values())).device
            if self.weight.global_weights
            else "cuda:0"
        )
        device_str = str(device)

        self._is_speculative = bool(init_resource.is_speculative)
        self._is_decode_role = bool(init_resource.is_decode_role)
        self._max_context_batch_size = init_resource.max_context_batch_size
        self._v4_args.is_decode_role = self._is_decode_role

        # CP repurposes the physical TP group for sequence parallelism, so
        # ``V4Args.tp_size`` is attention-facing (1 under CP) while MoE
        # executors that own their communication need the physical topology.
        try:
            physical_tp_size = int(self.parallelism_config.tp_size or 1)
        except AttributeError:
            physical_tp_size = 1
        try:
            physical_tp_rank = int(self.parallelism_config.tp_rank or 0)
        except AttributeError:
            physical_tp_rank = 0
        moe_cp_size = resolve_moe_cp_size(
            self._prefill_cp_size,
            physical_tp_size,
            is_decode_role=self._is_decode_role,
        )
        self._v4_args.moe_tp_size = physical_tp_size
        self._v4_args.moe_tp_rank = physical_tp_rank
        self._v4_args.moe_cp_enabled = moe_cp_size > 1
        self._v4_args.moe_cp_size = moe_cp_size
        runtime_resolved_max_tokens_per_rank = resolve_moe_max_tokens_per_rank(
            max_seq_len=int(self._v4_args.max_seq_len),
            current_max_tokens_per_rank=int(self._v4_args.max_tokens_per_rank),
            cp_size=self._prefill_cp_size,
            max_generate_batch_size=int(self._max_generate_batch_size),
            max_context_batch_size=self._max_context_batch_size,
            is_decode_role=self._is_decode_role,
            is_speculative=self._is_speculative,
            gen_num_per_cycle=self._gen_num_per_cycle,
            chunking_enabled=chunked_moe_enabled(),
            chunk_tokens=moe_chunk_tokens_from_env(),
        )
        if runtime_resolved_max_tokens_per_rank != self._v4_args.max_tokens_per_rank:
            chunk_tokens_env_for_log = (
                DSV4_CHUNK_TOKENS_ENV
                if dsv4_global_chunk_tokens_configured()
                else "DSV4_MOE_CHUNK_TOKENS"
            )
            chunk_tokens_for_log = -1
            if not self._is_decode_role and (
                dsv4_global_chunk_tokens_configured()
                or os.environ.get("DSV4_MOE_CHUNK_PREFILL", "1") != "0"
            ):
                chunk_tokens_for_log = moe_chunk_tokens_from_env()
            logging.info(
                "[DeepSeekV4Model] runtime MoE token budget: "
                "max_tokens_per_rank %d -> %d (%s=%d, role=%s, "
                "speculative=%s, gen_num_per_cycle=%d)",
                self._v4_args.max_tokens_per_rank,
                runtime_resolved_max_tokens_per_rank,
                chunk_tokens_env_for_log,
                chunk_tokens_for_log,
                "DECODE" if self._is_decode_role else "PREFILL",
                self._is_speculative,
                self._gen_num_per_cycle,
            )
            self._v4_args.max_tokens_per_rank = runtime_resolved_max_tokens_per_rank

        if bool(getattr(self._v4_args, "commit_only", False)):
            return self._initialize_commit_only(init_resource, device_str)

        # ``self.weight`` is a framework ``ModelWeights`` populated by the
        # ``DeepSeekV4Weight`` descriptor (see ``rtp_llm/models/deepseek_v4.py``)
        # via the fastsafetensors loader.  Each dsv4 sub-module's factory
        # mode reads tensors directly from ``mw.global_weights[W.*]`` and
        # ``mw.weights[layer_id][W.v4_*]`` — see the per-module __init__
        # for the W tags consumed.
        logging.info(
            "[DeepSeekV4Model] building V4Transformer via factory "
            "(layers=%d, globals=%d) ...",
            len(self.weight.weights),
            len(self.weight.global_weights),
        )
        # Construct under meta device so the nn.Embedding / nn.Linear /
        # QuantizedLinear placeholder allocations inside the module tree
        # skip real RAM. Each module's factory branch then reassigns
        # `.weight`/`.scale` to the cuda tensors from the weights dict.
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                self.v4 = V4Transformer(
                    self._v4_args,
                    mw=self.weight,
                    attn_workspace=self._attn_workspace,
                    moe_workspace=self._moe_workspace,
                )
        finally:
            torch.set_default_dtype(prev_dtype)
        if self._captures_aux_hidden and self.v4.stage_plan.owns_head:
            self.v4.set_aux_hidden_capture_layer_ids(self._capture_aux_hidden_layer_ids)

        # Recompute RoPE on the real device and prebuild the compressors'
        # shared cos_sin_cache before runtime memory allocation starts.
        for layer in self.v4.layers:
            layer.attn.init_rope_cache(device=device_str)

        # Subclass hook: lift any model-level weights (e.g. MTP fusion
        # norms / projections) off the ModelWeights wrapper before we
        # discard it.  Default impl is a no-op.
        self._load_extra_weights(self.weight)

        # Drop the ModelWeights wrapper — per-tensor refs are now held
        # only by the V4Transformer modules (or were popped during
        # MoE._setup_mega_moe / per-expert routed init).
        del self.weight

        if torch.cuda.is_available() and device_str.startswith("cuda"):
            gpu_mem_gb = torch.cuda.memory_allocated(torch.device(device_str)) / 1024**3
            logging.info("[DeepSeekV4Model] GPU mem after load: %.1f GB", gpu_mem_gb)

        # Pre-warm the TileLang sparse_attn kernel before the C++ engine
        # creates CudaGraphRunner.  The first call triggers JIT compilation;
        # doing it here (outside graph capture) caches the compiled kernel so
        # subsequent calls inside CUDA graph capture hit the cache and skip
        # JIT — which would otherwise abort via __unexpected (noexcept violation).
        model_warm_up = model_warm_up_enabled()
        if device_str.startswith("cuda") and model_warm_up:
            from rtp_llm.models_py.modules.dsv4 import tilelang_kernels as _tl_kernels

            first_attn = self.v4.layers[0].attn
            _tl_kernels.prewarm(
                first_attn.n_heads,
                first_attn.head_dim,
                first_attn.softmax_scale,
                device_str,
            )

            # Pre-warm the v4_indexer_score Triton kernel for the SAME
            # constexpr config the live decode (and CSA prefill) call will
            # use, so JIT compile never happens inside CUDA graph capture
            # (which silently corrupts the captured graph and kills the
            # rank). The kernel keys on (S, T, H, D, BLOCK_S, BLOCK_T,
            # COMPRESS_RATIO, APPLY_MASK) — match every one of those.
            #
            # Decode call: q_len=S=1, T = max_seq_len // ratio, no mask.
            # CSA prefill (also captured if cuda-graph prefill ever lands):
            # same (H, D, ratio, T) but with mask. We compile both APPLY_MASK
            # variants here.
            import torch as _torch

            from rtp_llm.models_py.modules.dsv4._indexer_score_triton import (
                v4_indexer_score as _v4_idx,
            )
            from rtp_llm.models_py.modules.dsv4.dsv4_kernel_jit_warmup import (
                _run_triton_warmup_launch_with_retry,
            )

            _idx = next(
                (
                    layer.attn.indexer
                    for layer in self.v4.layers
                    if layer.attn.indexer is not None
                ),
                None,
            )
            if _idx is not None:
                _H = int(_idx.n_heads)
                _D = int(_idx.head_dim)
                _ratio = max(int(_idx.compress_ratio), 1)
                _T_dec = int(self._v4_args.max_seq_len) // _ratio
                _q_dec = _torch.zeros(
                    (1, 1, _H, _D), dtype=_torch.bfloat16, device=device_str
                )
                _kv_dec = _torch.zeros(
                    (1, _T_dec, _D), dtype=_torch.bfloat16, device=device_str
                )
                _w_dec = _torch.zeros(
                    (1, 1, _H), dtype=_torch.bfloat16, device=device_str
                )
                # Decode shape (no mask).
                _run_triton_warmup_launch_with_retry(
                    "DSV4IndexerScore",
                    f"decode shape S=1 T={_T_dec} H={_H} D={_D}",
                    lambda: _v4_idx(
                        _q_dec,
                        _kv_dec,
                        _w_dec,
                        q_pos=None,
                        compress_ratio=1,
                    ),
                    device=_torch.device(device_str),
                )
                # Prefill mask variant — only matters if CSA prefill goes through
                # graph capture. Cheap to prewarm regardless.
                _q_pos_dec = _torch.zeros((1, 1), dtype=_torch.int32, device=device_str)
                _run_triton_warmup_launch_with_retry(
                    "DSV4IndexerScore",
                    f"prefill-mask shape S=1 T={_T_dec} H={_H} D={_D} ratio={_ratio}",
                    lambda: _v4_idx(
                        _q_dec,
                        _kv_dec,
                        _w_dec,
                        q_pos=_q_pos_dec,
                        compress_ratio=_ratio,
                    ),
                    device=_torch.device(device_str),
                )

            try:
                _swa_attn = self.v4.layers[0].attn
                if not get_sparse_attention_backend(
                    _torch.device(device_str)
                ).uses_flash_mla_prefill(_swa_attn.n_heads):
                    logging.info(
                        "[DeepSeekV4Model] selected attention backend skips FlashMLA prewarm"
                    )
                else:
                    # Import FlashMLA lazily so backends that do not use it do not require it.
                    from rtp_llm.models_py.utils.flash_mla_legacy import (
                        flash_mla_sparse_fwd as _flash_mla_sparse_fwd,
                    )

                    _H_swa = int(_swa_attn.n_heads)
                    _D_swa = int(_swa_attn.head_dim)
                    _W_swa = int(_swa_attn.window_size)
                    _q_swa = _torch.zeros(
                        (2, _H_swa, _D_swa), dtype=_torch.bfloat16, device=device_str
                    )
                    _kv_swa = _torch.zeros(
                        (5, 1, _D_swa), dtype=_torch.bfloat16, device=device_str
                    )
                    _idx_swa = _torch.full(
                        (2, 1, _W_swa), -1, dtype=_torch.int32, device=device_str
                    )
                    _cp_rank_swa = 0
                    try:
                        import torch.distributed as _dist

                        if _dist.is_available() and _dist.is_initialized():
                            _cp_rank_swa = int(_dist.get_rank())
                    except Exception:
                        _cp_rank_swa = 0
                    _first_topk_len_swa = min(_cp_rank_swa + 1, 5, _W_swa)
                    _idx_swa[0, 0, :_first_topk_len_swa] = _torch.arange(
                        _first_topk_len_swa, dtype=_torch.int32, device=device_str
                    )
                    _idx_swa[1, 0, :5] = _torch.arange(
                        5, dtype=_torch.int32, device=device_str
                    )
                    _topk_len_swa = _torch.tensor(
                        [_first_topk_len_swa, 5], dtype=_torch.int32, device=device_str
                    )
                    _flash_mla_sparse_fwd(
                        q=_q_swa,
                        kv=_kv_swa,
                        indices=_idx_swa,
                        sm_scale=float(_swa_attn.softmax_scale),
                        attn_sink=_swa_attn.attn_sink,
                        topk_length=_topk_len_swa,
                    )
                    logging.info("[DeepSeekV4Model] flash_mla SWA kv_full prewarm done")
            except Exception:
                logging.exception(
                    "[DeepSeekV4Model] flash_mla SWA kv_full prewarm failed"
                )
                raise

            try:
                self._warmup_mega_moe(device_str)
            except Exception:
                logging.exception("[DeepSeekV4Model] MegaMoE prewarm failed")
                raise

            try:
                from rtp_llm.models_py.modules.dsv4.dsv4_kernel_jit_warmup import (
                    _collect_dsv4_batched_fp8_einsum_shapes,
                    _collect_dsv4_dense_gemm_shapes,
                    _collect_dsv4_fp8_mqa_logits_shapes,
                    _collect_dsv4_mhc_head_fused_shapes,
                    _collect_dsv4_mhc_prenorm_shapes,
                    resolve_dense_gemm_warmup_max_m,
                    warmup_batched_fp8_einsum_jit,
                    warmup_compressor_combine_branch_kernels,
                    warmup_dense_gemm_jit,
                    warmup_dsv4_fp8_swa_slot_dequant_jit,
                    warmup_fp8_mqa_logits_jit,
                    warmup_mhc_head_fused_jit,
                    warmup_mhc_prenorm_gemm_jit,
                    warmup_prefill_cp_metadata_jit,
                )

                _jit_device = _torch.device(device_str)
                _fixed_region_cp_size = 1
                _fixed_region_prefill_sliced = False
                _fixed_region_cp_config = getattr(
                    self.parallelism_config, "prefill_cp_config", None
                )
                if _fixed_region_cp_config is not None and bool(
                    getattr(_fixed_region_cp_config, "kv_cache_sharded", False)
                ):
                    if self._is_decode_role:
                        try:
                            _decode_prefill_cp = bool(
                                _fixed_region_cp_config.is_prefill_enabled()
                            )
                        except Exception:
                            _decode_prefill_cp = False
                        if _decode_prefill_cp:
                            _fixed_region_cp_size = max(
                                int(
                                    getattr(
                                        _fixed_region_cp_config, "prefill_cp_size", 0
                                    )
                                    or 1
                                ),
                                1,
                            )
                    else:
                        _fixed_region_cp_size = max(
                            int(getattr(self.parallelism_config, "tp_size", 1) or 1), 1
                        )
                        _fixed_region_prefill_sliced = _fixed_region_cp_size > 1
                warmup_compressor_combine_branch_kernels(
                    v4=self.v4,
                    v4_args=self._v4_args,
                    device=_jit_device,
                    gen_num_per_cycle=self._gen_num_per_cycle,
                    fixed_region_cp_size=_fixed_region_cp_size,
                    fixed_region_prefill_sliced=_fixed_region_prefill_sliced,
                    stage_local=self.v4.stage_plan.pp_size > 1,
                )
                _dense_shapes = _collect_dsv4_dense_gemm_shapes(self)
                _dense_gemm_prefill_chunk_size = 0
                if not self._is_decode_role and chunked_moe_enabled():
                    _dense_gemm_prefill_chunk_size = max(
                        int(moe_chunk_tokens_from_env()), 0
                    )
                _prefill_cp_config = getattr(
                    self.parallelism_config, "prefill_cp_config", None
                )
                _prefill_cp_enabled = False
                if _prefill_cp_config is not None:
                    try:
                        _prefill_cp_enabled = bool(_prefill_cp_config.is_enabled())
                    except Exception:
                        _prefill_cp_enabled = False
                _prefill_kv_cache_sharded = bool(
                    getattr(_prefill_cp_config, "kv_cache_sharded", False)
                )
                _prefill_cp_size = (
                    int(getattr(self.parallelism_config, "tp_size", 1) or 1)
                    if _prefill_cp_enabled
                    else 1
                )
                warmup_prefill_cp_metadata_jit(
                    is_decode_role=self._is_decode_role,
                    cp_enabled=_prefill_cp_enabled,
                    cp_size=_prefill_cp_size,
                    max_batch_size=max(
                        int(self._max_context_batch_size),
                        int(self._max_generate_batch_size),
                        1,
                    ),
                    fp8_kv_cache=self.fp8_kv_cache,
                    kv_cache_sharded=_prefill_kv_cache_sharded,
                    device=_jit_device,
                    participants=(
                        tuple(
                            self._v4_args.moe_rank_layout.group_of(
                                Group.TP, self._v4_args.world_rank
                            )
                        )
                        if self._v4_args.moe_rank_layout is not None
                        else None
                    ),
                )
                _dense_gemm_max_m = resolve_dense_gemm_warmup_max_m(
                    max_seq_len=int(self._v4_args.max_seq_len),
                    max_batch_size=int(self._v4_args.max_batch_size),
                    role_type_name=(
                        RoleType.DECODE if self._is_decode_role else RoleType.PREFILL
                    ),
                    prefill_chunk_size=_dense_gemm_prefill_chunk_size,
                    max_tokens_per_rank=int(self._v4_args.max_tokens_per_rank),
                    is_speculative=self._is_speculative,
                    gen_num_per_cycle=self._gen_num_per_cycle,
                    cp_size=_prefill_cp_size,
                    cp_enabled=_prefill_cp_enabled,
                )
                logging.info(
                    "[DeepSeekV4Model] DenseGEMM JIT warmup max_m=%d "
                    "prefill_chunk_size=%d max_tokens_per_rank=%d "
                    "role=%s cp_enabled=%s cp_size=%d",
                    _dense_gemm_max_m,
                    _dense_gemm_prefill_chunk_size,
                    int(self._v4_args.max_tokens_per_rank),
                    "DECODE" if self._is_decode_role else "PREFILL",
                    _prefill_cp_enabled,
                    _prefill_cp_size,
                )
                warmup_dense_gemm_jit(
                    _dense_shapes,
                    max_m=_dense_gemm_max_m,
                    device=_jit_device,
                )
                _batched_fp8_einsum_shapes = _collect_dsv4_batched_fp8_einsum_shapes(
                    self.v4
                )
                warmup_batched_fp8_einsum_jit(
                    _batched_fp8_einsum_shapes,
                    max_m=_dense_gemm_max_m,
                    device=_jit_device,
                )
                _mhc_prenorm_shapes = _collect_dsv4_mhc_prenorm_shapes(self.v4)
                warmup_mhc_prenorm_gemm_jit(
                    _mhc_prenorm_shapes,
                    max_m=_dense_gemm_max_m,
                    device=_jit_device,
                )
                _mhc_head_fused_shapes = _collect_dsv4_mhc_head_fused_shapes(self.v4)
                warmup_mhc_head_fused_jit(
                    _mhc_head_fused_shapes,
                    device=_jit_device,
                )
                if (
                    self.fp8_kv_cache
                    and not self._is_decode_role
                    and _prefill_cp_enabled
                    and _prefill_cp_size > 1
                    and _prefill_kv_cache_sharded
                ):
                    warmup_dsv4_fp8_swa_slot_dequant_jit(
                        kv_cache=self.kv_cache,
                        cp_size=_prefill_cp_size,
                        device=_jit_device,
                        max_batch_size=max(
                            int(self._max_context_batch_size),
                            int(self._max_generate_batch_size),
                            1,
                        ),
                    )
                _fp8_mqa_logits_shapes = _collect_dsv4_fp8_mqa_logits_shapes(self.v4)
                warmup_fp8_mqa_logits_jit(
                    _fp8_mqa_logits_shapes,
                    device=_jit_device,
                )
                logging.info("[DeepSeekV4Model] kernel JIT prewarm done")
            except Exception:
                logging.exception("[DeepSeekV4Model] kernel JIT prewarm failed")
                raise
            _torch.cuda.synchronize()

        self._bind_runtime_buffers(torch.device(device_str))
        logging.info(
            "[DeepSeekV4Model] bound runtime buffers: prefill_ws_q_tokens=%d "
            "(per-forward) mtp_hidden_enabled=%s",
            self._resolve_prefill_q_token_capacity(),
            self._shared_runtime_buffers.mtp_hidden_enabled,
        )

        self._materialized = True

        return True

    def _reserve_swa_width_request(self) -> int:
        try:
            return int(self._v4_args.window_size or 0)
        except AttributeError:
            return 0

    def reserve_decode_workspace(self, buckets, widths, device_id: int) -> int:
        """Reserve fixed decode EP scratch and warm sparse-MLA scratch before KV sizing."""
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode import (
            Fp8Fp4DecodeGraphWorkspace,
            decode_workspace_geometry,
        )

        args = self._v4_args
        if not widths or any(not 0 < width <= args.max_seq_len for width in widths):
            raise ValueError("Decode graph phase width must fit the model context")
        device = torch.device("cuda", int(device_id))
        geometry = decode_workspace_geometry(
            buckets,
            widths,
            args.ep_size,
            args.dim,
            args.moe_inter_dim,
            args.n_routed_experts,
            args.n_activated_experts,
        )
        moe_bytes = self._moe_workspace.get_or_create(
            Fp8Fp4DecodeGraphWorkspace
        ).reserve(geometry, device, ep_rank=args.ep_rank)
        mla_bytes = 0
        if args.fp8_kv_cache:
            from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
                _compressed_index_width_for_ratio,
            )
            from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
                DECODE_MAX_TOKENS,
                SM120_EXTRA_TOPK_WIDTHS,
                SM120_PREFILL_EXTRA_TOPK_WIDTHS,
                validate_sm120_swa_topk_width,
            )

            mla_ws = self._attn_workspace.warmup(device)
            mla_bytes = int(mla_ws.nbytes)
            requested_swa_width = self._reserve_swa_width_request()
            if requested_swa_width > 0:
                swa_width = validate_sm120_swa_topk_width(
                    requested_swa_width, context="DeepSeek-V4"
                )
                try:
                    index_topk = int(args.index_topk or 0)
                except AttributeError:
                    index_topk = 0
                requested_extra_widths = []
                try:
                    compress_ratios = args.compress_ratios or ()
                except AttributeError:
                    compress_ratios = ()
                for raw_ratio in compress_ratios:
                    ratio = int(raw_ratio)
                    if ratio <= 1:
                        continue
                    width = _compressed_index_width_for_ratio(
                        ratio, int(args.max_seq_len) // ratio, index_topk
                    )
                    if width > 0:
                        requested_extra_widths.append(width)
                max_requested_extra = max(requested_extra_widths, default=0)
                decode_extra_width = (
                    next(
                        (
                            w
                            for w in SM120_EXTRA_TOPK_WIDTHS
                            if w >= max_requested_extra
                        ),
                        SM120_EXTRA_TOPK_WIDTHS[-1],
                    )
                    if max_requested_extra > 0
                    else 0
                )
                prefill_extra_width = (
                    next(
                        (
                            w
                            for w in SM120_PREFILL_EXTRA_TOPK_WIDTHS
                            if w >= max_requested_extra
                        ),
                        SM120_PREFILL_EXTRA_TOPK_WIDTHS[-1],
                    )
                    if max_requested_extra > 0
                    else 0
                )
                max_decode_tokens = max(int(b) for b in buckets) * max(
                    int(w) for w in widths
                )
                swa_slots = max(
                    min(max_decode_tokens, DECODE_MAX_TOKENS) * swa_width,
                    max_decode_tokens * (128 if decode_extra_width > 0 else swa_width),
                )
                extra_slots = (
                    max(
                        min(max_decode_tokens, DECODE_MAX_TOKENS) * decode_extra_width,
                        max_decode_tokens * prefill_extra_width,
                    )
                    if max_decode_tokens > DECODE_MAX_TOKENS
                    else max_decode_tokens * decode_extra_width
                )
                mla_bytes += self._attn_workspace.reserve_packed(
                    device,
                    swa_slots=swa_slots,
                    extra_slots=extra_slots,
                )
        return moe_bytes + mla_bytes

    def make_empty_intermediate_tensors(
        self, hidden_template: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return make_mhc_intermediates(
            hidden_template, self._v4_args.hc_mult, self._v4_args.dim
        )

    def _should_capture_cuda_graph(self, attn: Any, is_target_verify: bool) -> bool:
        """Default: capture decode + verify, skip plain prefill.  MTP
        overrides to capture all cudagraph requests because the draft's
        post-verify multi-token batch arrives with ``is_prefill=True``
        but is functionally a multi-token decode."""
        return not (bool(attn.is_prefill) and not is_target_verify)

    def _load_extra_weights(self, weights: ModelWeights) -> None:
        """Subclass hook for loading model-level (non-Block) tensors off
        the framework's ``ModelWeights`` before it gets dropped.  Default
        no-op; ``DeepSeekV4MtpModel`` overrides to bind enorm/hnorm/
        e_proj/h_proj from the MTP-only globals."""
        return None

    def _prepare_decode_hidden(
        self,
        input_ids: torch.Tensor,
        meta: Any,
    ) -> torch.Tensor:
        """Build the per-token ``[B, q_len, hc, dim]`` hidden tensor that
        feeds the layer loop on the decode path.  Default impl is the
        regular embed+repeat that the main model uses; ``DeepSeekV4MtpModel``
        overrides with the e_proj/h_proj fusion stage."""
        B = meta.batch_size
        q_len = meta.q_len_per_req
        h = self.v4.embed(input_ids).view(B, q_len, -1)
        return h.unsqueeze(2).repeat(1, 1, self.v4.hc_mult, 1)

    def _prepare_prefill_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Build the flat ``[T_total, hc, dim]`` hidden tensor that feeds
        the layer loop on the prefill path.  Default = embed+repeat."""
        h = self.v4.embed(input_ids)
        return h.unsqueeze(-2).repeat(1, self.v4.hc_mult, 1)

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        """Return a ``DSv4DecodeFmhaImpl`` for decode CUDA-graph capture; None otherwise.

        Prefill runs eagerly (no graph). Decode uses its own sparse/compressed
        attention; the impl owns persistent metadata buffers updated in place
        by ``prepare_cuda_graph`` between replays."""
        if cuda_graph_selection_mode == CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH:
            # DSV4 captures only decode/target-verify graphs; generation-prefill
            # capture would otherwise receive a decode impl, so degrade via the
            # factory's unsupported-backend channel instead of crashing on the
            # extra keyword.
            raise GenerationPrefillCudaGraphUnsupportedBackend(
                "DeepSeek V4 does not support generation prefill CUDA graphs"
            )
        if not is_cuda_graph:
            return None

        # ``attention_inputs`` is a ``{tag: PyAttentionInputs}`` mapping for the
        # multi-group DSV4 cache; the capture gate only reads group-invariant
        # fields, so take the primary entry.
        attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
        # V4 captures CUDA graphs for decode AND target verify — but not
        # plain prefill. Verify carries ``is_prefill==True`` (C++ MtpExecutor
        # routes verify-split through PyWrappedModel's prefill path), so
        # rejecting on ``is_prefill`` alone would also reject verify.
        # Reject only when prefill AND not verify.  Subclasses (MTP) may
        # opt in to all-cudagraph capture by overriding
        # ``_should_capture_cuda_graph``.
        if attn is None:
            return None
        is_target_verify = bool(getattr(attn, "is_target_verify", False))
        if not self._should_capture_cuda_graph(attn, is_target_verify):
            return None

        if self.kv_cache is None:
            logging.warning(
                "[DeepSeekV4Model] prepare_fmha_impl: kv_cache not yet allocated "
                "(warmup phase); skipping CUDA-graph impl creation."
            )
            return None

        if is_target_verify and not self.fp8_kv_cache:
            # Per REFORMAT_FINAL.md A2: BF16 verify intentionally unsupported
            # in this scope (BF16 decode attention still has q_len==1
            # assumptions). The eager path's assert is the load-bearing one;
            # under cudagraph we just refuse the impl.
            return None

        if self.fp8_kv_cache:
            from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImplConfigFP8 as _DecodeFmhaImplConfig,
            )
            from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImplFP8 as _DecodeFmhaImpl,
            )
        else:
            from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImpl as _DecodeFmhaImpl,
            )
            from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImplConfig as _DecodeFmhaImplConfig,
            )

        batch_size = (
            int(attn.input_lengths.size(0)) if attn.input_lengths.numel() > 0 else 1
        )
        # Per-graph q_len comes from ``input_lengths[0]`` whenever the
        # batch carries it. Three flows pass through here:
        #   * main decode capture: ``input_lengths=[1,1,…]`` → q_len=1
        #   * main verify capture: ``input_lengths=[gen+1]`` → q_len=gen+1
        #   * MTP draft capture (single-token / multi-token):
        #     ``input_lengths=[1]`` or ``[gen+1]`` respectively
        # The C++ CudaGraphRunner captures one graph per (batch, q_len).
        q_len = int(attn.input_lengths[0]) if attn.input_lengths.numel() > 0 else 1
        device = self.v4.embed.weight.device

        paged_pool_specs = build_paged_pool_specs(
            self.kv_cache, self.v4, max_seq_len=int(self._v4_args.max_seq_len)
        )
        # Snapshot framework's group ordering — CUDA-graph replay path
        # inside the impl's ``prepare`` has no live kv_cache, so carry
        # the list in the config. Position IS the topology group id.
        group_tags_snapshot = (
            [str(tag) for tag in (self.kv_cache.group_tags or [])]
            if self.kv_cache is not None
            else []
        )

        if self.kv_cache is None:
            raise RuntimeError(
                "DSV4 prepare_decode_metadata: self.kv_cache is None; "
                "C++ KVCacheManager must propagate KVCache before forward."
            )
        cfg_kwargs = dict(
            max_batch_size=batch_size,
            q_len=q_len,
            window_size=int(self._v4_args.window_size),
            head_dim=int(self._v4_args.head_dim),
            max_seq_len=int(self._v4_args.max_seq_len),
            compress_ratios=list(self._v4_args.compress_ratios)[
                : self._v4_args.n_layers
            ],
            index_topk=int(self._v4_args.index_topk),
            paged_pool_specs=paged_pool_specs,
            group_tags=group_tags_snapshot,
        )
        cfg = _DecodeFmhaImplConfig(**cfg_kwargs)
        impl = _DecodeFmhaImpl(
            cfg,
            device=device,
            attn_inputs=attn,
        )
        # Phase F: pool views resolved on demand in Attention — no
        # per-layer descriptor cache to stash on metadata.
        return impl

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        """
        num_tokens >= 0: return the explicit row count without reading
            _mtp_hidden_valid_tokens. This is CUDA-graph safe because replay does
            not update Python attributes.
        num_tokens < 0: return the last non-graph-written row count. This is only
            for CP prefill, where the C++ global token count has been restored
            but the buffer intentionally stores rank-local rows; asserts the
            buffer is non-empty.
        """
        if self.v4 is None:
            raise RuntimeError("DeepSeekV4Model: v4 transformer not initialized")
        buf = self.v4._mtp_hidden_buffer
        if buf is None:
            return None
        requested = int(num_tokens)
        if requested < 0:
            assert (
                not self._is_decode_role
            ), "decode MTP hidden reads must pass row count"
            requested = int(self.v4._mtp_hidden_valid_tokens)
            assert requested > 0, "MTP hidden buffer has no written rows"
        assert requested <= buf.size(0), (
            "DeepSeekV4Model: requested MTP hidden states exceed buffer capacity: "
            f"requested={requested}, capacity={buf.size(0)}"
        )
        return buf[:requested]

    def has_mtp_hidden_buffer(self) -> bool:
        """Whether the DeepSeek MTP hand-off already stores CP-local rows."""

        return self.v4 is not None and self.v4._mtp_hidden_buffer is not None

    def get_mtp_last_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        if self.v4 is None:
            raise RuntimeError("DeepSeekV4Model: v4 transformer not initialized")
        assert not self._is_decode_role, "decode MTP last-hidden reads are unsupported"
        buf = self.v4._mtp_last_hidden_buffer
        if buf is None:
            return None
        requested = int(num_tokens)
        if requested < 0:
            requested = int(self.v4._mtp_last_hidden_valid_tokens)
        assert requested <= buf.size(0), (
            "DeepSeekV4Model: requested MTP last hidden states exceed buffer capacity: "
            f"requested={requested}, capacity={buf.size(0)}"
        )
        assert requested <= int(self.v4._mtp_last_hidden_valid_tokens), (
            "DeepSeekV4Model: requested MTP last hidden states exceed rows written "
            f"by the previous forward: requested={requested}, "
            f"valid={self.v4._mtp_last_hidden_valid_tokens}"
        )
        return buf[:requested]

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        """qwen3-style dispatcher — per-arm orchestration lives in the
        prefill / decode runtime modules.

        ``self.kv_cache`` may be None during warmup (NormalExecutor builds
        the PyWrappedModel with cache_manager==nullptr); only the prefill
        path needs to tolerate this — warmup never enters decode.
        """
        if self.kv_cache is None:
            # Warmup-only PyWrappedModel: NormalExecutor builds it with
            # cache_manager==nullptr, so init_resources carries no kv_cache.
            logging.warning(
                "[DeepSeekV4Model] forward() with kv_cache=None — warmup only"
            )
            try:
                stage = self._v4_args.stage_plan
            except AttributeError:
                stage = None
            if stage is not None and stage.partitioned:
                if not stage.owns_embedding:
                    read_mhc_intermediate(
                        inputs.pp_intermediates,
                        inputs.input_ids,
                        self._v4_args.hc_mult,
                        self._v4_args.dim,
                    )
                shape = (inputs.input_ids.numel(), self._v4_args.dim)
                hidden = torch.zeros(
                    shape, dtype=torch.bfloat16, device=inputs.input_ids.device
                )
                if stage.owns_head:
                    return PyModelOutputs(hidden)
                hidden = hidden.unsqueeze(-2).expand(-1, self._v4_args.hc_mult, -1)
                return make_stage_output(hidden, owns_head=False)
            T = max(inputs.input_ids.numel(), 1)
            device = self.v4.embed.weight.device
            hidden = torch.zeros(
                T, self._v4_args.dim, dtype=torch.bfloat16, device=device
            )
            return PyModelOutputs(hidden)
        # Group-invariant view of ``PyModelInputs.attention_inputs``; the
        # per-tag block tables are resolved inside forward_prefill /
        # forward_decode.
        attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
        if attn is None:
            raise RuntimeError(
                "DeepSeekV4Model.forward: PyModelInputs carries no attention inputs"
            )

        # Subclass-overridable hidden-state preparation hooks.  When a
        # subclass (e.g. ``DeepSeekV4MtpModel``) overrides
        # ``_prepare_decode_hidden`` / ``_prepare_prefill_hidden``, the
        # forward helpers splice the override in front of the layer
        # loop while leaving the rest of the body untouched.  Defaults
        # do exactly the embed+expand the main path always did.
        cls = type(self)
        prep_decode = (
            self._prepare_decode_hidden
            if cls._prepare_decode_hidden is not DeepSeekV4Model._prepare_decode_hidden
            else None
        )
        prep_prefill = (
            self._prepare_prefill_hidden
            if cls._prepare_prefill_hidden
            is not DeepSeekV4Model._prepare_prefill_hidden
            else None
        )

        try:
            is_target_verify = bool(attn.is_target_verify)
        except AttributeError:
            is_target_verify = False
        planned_decode = (
            _is_decode_fmha(fmha_impl)
            or is_target_verify
            or DecodeMoePlan.from_inputs(inputs) is not None
        )
        try:
            stage = self._v4_args.stage_plan
        except AttributeError:
            stage = None
        if (
            stage is not None
            and stage.partitioned
            and (planned_decode or not attn.is_prefill)
        ):
            raise RuntimeError("DeepSeek-V4 PP stages execute only prefill")
        if planned_decode:
            if bool(getattr(attn, "is_target_verify", False)):
                assert bool(
                    getattr(self.v4, "fp8_kv_cache", False)
                ), "target verify requires fp8 kv cache"
            return forward_decode(
                self.v4,
                self.kv_cache,
                self._v4_args,
                inputs,
                fmha_impl,
                prepare_hidden_fn=prep_decode,
            )
        elif attn.is_prefill:
            with _profiler.moe_record_function_scope():
                capture = self.capture_context(inputs.capture_hidden_states)
            return forward_prefill(
                self.v4,
                self.kv_cache,
                self.parallelism_config,
                inputs,
                prepare_hidden_fn=prep_prefill,
                capture_context=capture,
            )
        else:
            return forward_decode(
                self.v4,
                self.kv_cache,
                self._v4_args,
                inputs,
                fmha_impl,
                prepare_hidden_fn=prep_decode,
            )
