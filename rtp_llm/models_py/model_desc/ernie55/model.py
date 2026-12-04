"""ERNIE-5.5 framework-facing model (GptModelBase).

Constructs :class:`Ernie55Transformer` from loaded ``ModelWeights`` at
``initialize`` (activating the fused DeepGEMM + FlashMLA + FP8 DSA indexer +
Triton mHC path on CUDA when geometry matches, while preserving the exact eager
BF16/FP32 oracle path for standalone/mini-geometry tests).

Enforces ``tp_size == 1`` (``ERNIE55_TP_SHARDING_UNSUPPORTED``) at ``__init__``,
provides :class:`Ernie55DecodeFmhaImpl` for decode and speculative
``is_target_verify`` CUDA Graph capture/replay, and overrides
``_post_process_local_logits`` to apply ``ernie_multimax``.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Optional, Tuple

import torch

from rtp_llm.config.cuda_graph import (
    CudaGraphSelectionMode,
    GenerationPrefillCudaGraphUnsupportedBackend,
)
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55Transformer
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

_FORWARD_PENDING_TAG = "ERNIE55_ENGINE_FORWARD_PENDING"
_CUDA_GRAPH_PENDING_TAG = "ERNIE55_CUDA_GRAPH_PENDING"


def _kv_cache_supports_fused_ernie55(kv_cache: Any, args: Ernie55Args) -> bool:
    if kv_cache is None:
        return True
    from rtp_llm.models_py.modules.ernie55.paged_pools import (
        D_KV_TAG,
        HCA_KV_TAG,
        INDEXER_KV_TAG,
        SWA_KV_TAG,
        pool_geometry_for_tag,
    )

    for lid in range(int(args.n_layers)):
        if args.is_h_layer(lid):
            h_tag = HCA_KV_TAG if args.has_compressor else SWA_KV_TAG
            _, eb = pool_geometry_for_tag(kv_cache, h_tag)
            base = kv_cache.get_layer_cache(lid, h_tag).kv_cache_base
            row_bytes = int(base.shape[1]) * base.element_size()
            min_entry_bytes = 288 if args.is_nvfp4_kv else int(args.h_head_dim) * 2
            if row_bytes < eb * min_entry_bytes:
                return False
        else:
            _, idx_eb = pool_geometry_for_tag(kv_cache, INDEXER_KV_TAG)
            idx_base = kv_cache.get_layer_cache(lid, INDEXER_KV_TAG).kv_cache_base
            idx_row_bytes = int(idx_base.shape[1]) * idx_base.element_size()
            if idx_row_bytes // idx_eb < 132:
                return False
            _, d_eb = pool_geometry_for_tag(kv_cache, D_KV_TAG)
            d_base = kv_cache.get_layer_cache(lid, D_KV_TAG).kv_cache_base
            d_row_bytes = int(d_base.shape[1]) * d_base.element_size()
            if d_eb <= 0:
                return False
            d_entry_bytes = d_row_bytes // d_eb
            # The fused D path supports BF16 (1152 B/token), FP8 (656 B/token),
            # and NVFP4 (416 B/token = 288 B NVFP4 NoPE + 128 B BF16 RoPE).
            if d_entry_bytes not in (1152, 656, 416):
                return False
    return True


def _desired_ernie55_fused_mode(args: Ernie55Args, weight: Any, kv_cache: Any) -> bool:
    from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
        supports_ernie55_fused_attn,
    )

    embed_w = weight.global_weights[W.embedding]
    return bool(
        torch.cuda.is_available()
        and embed_w.is_cuda
        and embed_w.dtype == torch.bfloat16
        and supports_ernie55_fused_attn(args)
        and _kv_cache_supports_fused_ernie55(kv_cache, args)
    )


def _can_reuse_ernie55_transformer(
    existing: Any,
    cls: Any,
    args: Ernie55Args,
    weight: Any,
    kv_cache: Any,
    max_generate_batch_size: int,
    max_q_len: int,
) -> bool:
    if existing is None:
        return False
    try:
        if existing._ERNIE_TRANSFORMER_KIND != cls._ERNIE_TRANSFORMER_KIND:
            return False
    except AttributeError:
        return False
    if existing._source_weight_id != id(weight):
        return False
    want_fused = _desired_ernie55_fused_mode(args, weight, kv_cache)
    if bool(existing.use_fused) != want_fused:
        return False
    req_bs = int(max_generate_batch_size)
    req_q_len = int(max_q_len)
    cur_bs = int(existing.max_generate_batch_size)
    cur_q_len = int(existing._init_max_q_len)
    if cur_bs >= req_bs and cur_q_len >= req_q_len:
        return True
    if want_fused or bool(existing._weights_consumed):
        existing.ensure_runtime_capacity(req_bs, req_q_len)
        existing._init_max_q_len = max(cur_q_len, req_q_len)
        return True
    return False


def _estimate_ernie_mega_moe_symm_bytes(
    model_config: Any,
    ep_size: int,
    cap: int,
) -> int:
    """Estimate MegaMoE symmetric workspace bytes for HBM headroom checks."""
    fallback_bytes = int((max(int(cap), 1) / 17280.0) * 4_933_000_000)
    try:
        num_experts = int(model_config.expert_num or 0)
        num_topk = int(model_config.moe_k or 0)
        hidden = int(model_config.hidden_size or 0)
        try:
            moe_inter = model_config.moe_inter_padding_size
        except AttributeError:
            moe_inter = 0
        try:
            inter_fallback = model_config.inter_size
        except AttributeError:
            inter_fallback = 0
        inter = int(moe_inter or inter_fallback or 0)
    except (AttributeError, TypeError, ValueError):
        return fallback_bytes
    if num_experts <= 0 or num_topk <= 0 or hidden <= 0 or inter <= 0:
        return fallback_bytes
    try:
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
            estimate_mega_moe_symm_buffer_bytes,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
            estimate_mega_moe_fp8_symm_buffer_bytes,
        )

        fp8_est = estimate_mega_moe_fp8_symm_buffer_bytes(
            group_size=max(int(ep_size), 1),
            num_experts=num_experts,
            num_max_tokens_per_rank=int(cap),
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=inter,
        )
        bf16_est = estimate_mega_moe_symm_buffer_bytes(
            group_size=max(int(ep_size), 1),
            num_experts=num_experts,
            num_max_tokens_per_rank=int(cap),
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=inter,
        )
        est = max(int(fp8_est or 0), int(bf16_est or 0))
        return est if est > 0 else fallback_bytes
    except Exception:
        return fallback_bytes


def _resolve_mega_moe_max_tokens_per_rank(
    model_config: Any,
    parallelism_config: Any,
    moe_config: Any,
    max_generate_batch_size: int,
    max_q_len: int,
    cp_size: int,
    *,
    max_context_batch_size: int = 1,
    chunk_tokens: int = 17280,
    device: Optional[torch.device] = None,
    ep_group: Any = None,
) -> int:
    """Size the MegaMoE symmetric arena coherently across DECODE, PREFILL, and PDFUSION."""
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
        resolve_moe_max_tokens_per_rank,
    )
    from rtp_llm.ops import RoleType

    role_type = RoleType.PDFUSION
    ep_size = 1
    if parallelism_config is not None:
        try:
            role_type = parallelism_config.role_type
        except AttributeError:
            role_type = RoleType.PDFUSION
        try:
            ep_size = max(int(parallelism_config.ep_size or 1), 1)
        except (AttributeError, TypeError, ValueError):
            ep_size = 1
    is_decode_role = role_type == RoleType.DECODE
    raw_max_seq_len = 0
    raw_gen_num = 0
    if model_config is not None:
        try:
            raw_max_seq_len = model_config.max_seq_len
        except AttributeError:
            raw_max_seq_len = 0
        try:
            raw_gen_num = model_config.gen_num_per_cycle
        except AttributeError:
            raw_gen_num = 0
    max_seq_len = int(raw_max_seq_len or 0)
    gen_num_per_cycle = int(raw_gen_num or 0)
    max_gbs = max(int(max_generate_batch_size), 1)
    max_ctx_bs = max(int(max_context_batch_size), 1)
    q_len_cap = max(int(max_q_len), gen_num_per_cycle + 1, 1)
    if is_decode_role:
        return max(max_gbs * q_len_cap, 1)
    target_chunk_tokens = max(int(chunk_tokens), 8192)
    capacity = (
        max(max_seq_len, 128) * max_ctx_bs if max_seq_len > 0 else target_chunk_tokens
    )
    resolved = resolve_moe_max_tokens_per_rank(
        max_seq_len=max_seq_len,
        current_max_tokens_per_rank=capacity,
        cp_size=max(int(cp_size), 1),
        max_generate_batch_size=max_gbs,
        max_context_batch_size=max_ctx_bs,
        is_decode_role=False,
        is_speculative=gen_num_per_cycle > 0,
        gen_num_per_cycle=gen_num_per_cycle,
        chunk_tokens=target_chunk_tokens,
    )
    if (
        resolved > 8192
        and device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
    ):
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if (
            ep_size > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            free_t = torch.tensor([free_bytes], dtype=torch.int64, device=device)
            if ep_group is not None:
                torch.distributed.all_reduce(
                    free_t, op=torch.distributed.ReduceOp.MIN, group=ep_group
                )
            elif torch.distributed.get_world_size() == ep_size:
                torch.distributed.all_reduce(free_t, op=torch.distributed.ReduceOp.MIN)
            free_bytes = int(free_t.item())
        required_bytes = _estimate_ernie_mega_moe_symm_bytes(
            model_config, ep_size, resolved
        ) + (16 * 1024 * 1024 * 1024)
        if free_bytes < required_bytes:
            resolved = resolve_moe_max_tokens_per_rank(
                max_seq_len=max_seq_len,
                current_max_tokens_per_rank=capacity,
                cp_size=max(int(cp_size), 1),
                max_generate_batch_size=max_gbs,
                max_context_batch_size=max_ctx_bs,
                is_decode_role=False,
                is_speculative=gen_num_per_cycle > 0,
                gen_num_per_cycle=gen_num_per_cycle,
                chunk_tokens=8192,
            )
    if role_type == RoleType.PDFUSION:
        try:
            raw_ll = moe_config.ll_num_max_token if moe_config is not None else 0
        except AttributeError:
            raw_ll = 0
        ll_tok = int(raw_ll or 0)
        resolved = max(resolved, ll_tok, max_gbs * q_len_cap)
    return resolved


def _construct_ernie55_transformer(
    cls: Any,
    args: Ernie55Args,
    weight: Any,
    kv_cache: Any,
    max_generate_batch_size: int,
    max_q_len: int,
    *,
    consume_weights: Optional[bool] = None,
    mega_moe_max_tokens_per_rank: Optional[int] = None,
) -> Any:
    want_fused = _desired_ernie55_fused_mode(args, weight, kv_cache)
    if consume_weights is None:
        match weight:
            case ModelWeights():
                weight_consume = True
            case _:
                try:
                    weight_consume = bool(weight.consume_weights)
                except AttributeError:
                    weight_consume = False
        should_consume = bool(want_fused and weight_consume)
    else:
        should_consume = bool(consume_weights and want_fused)

    sig = inspect.signature(cls.__init__)
    if "use_fused" in sig.parameters:
        kwargs: dict[str, Any] = {"use_fused": want_fused}
        if "max_generate_batch_size" in sig.parameters:
            kwargs["max_generate_batch_size"] = int(max_generate_batch_size)
        if "max_q_len" in sig.parameters:
            kwargs["max_q_len"] = int(max_q_len)
        if "consume_weights" in sig.parameters:
            kwargs["consume_weights"] = should_consume
        if (
            mega_moe_max_tokens_per_rank is not None
            and "mega_moe_max_tokens_per_rank" in sig.parameters
        ):
            kwargs["mega_moe_max_tokens_per_rank"] = int(mega_moe_max_tokens_per_rank)
        transformer = cls(args, weight, **kwargs)
    else:
        transformer = cls(args, weight)
        transformer.use_fused = False

    transformer._source_weight_id = id(weight)
    transformer._init_max_q_len = int(max_q_len)
    return transformer


class Ernie55Model(GptModelBase):
    """Framework model: owns an Ernie55Transformer and dispatches paged prefill/decode."""

    _mtp_hidden_requested: bool = False
    _captures_aux_hidden: bool = True

    @classmethod
    def enable_mtp_hidden(cls) -> None:
        """Process-wide latch flipped by :class:`Ernie55MtpModel` so the target
        emits ``pre_hc [T, hc_mult*dim]`` in ``PyModelOutputs.mtp_target_hidden_states``.
        """
        cls._mtp_hidden_requested = True

    @classmethod
    def _reset_mtp_hidden_for_test(cls) -> None:
        cls._mtp_hidden_requested = False

    @staticmethod
    def _wants_mtp_hidden(obj: Any) -> bool:
        return bool(
            obj._capture_mtp_target_hidden
            or Ernie55Model._mtp_hidden_requested
            or obj.args.is_mtp
        )

    @staticmethod
    def _retains_cp_prefill_ctx(obj: Any) -> bool:
        """Keep _last_cp_prefill_ctx only for Ernie55MtpModel; non-MTP models must drop PinnedHostSlabPool refs."""
        try:
            return callable(obj.get_mtp_last_hidden_states)
        except AttributeError:
            return False

    @staticmethod
    def _aux_layer_ids(obj: Any) -> tuple[int, ...]:
        try:
            return tuple(obj._capture_aux_hidden_layer_ids)
        except AttributeError:
            return ()

    def __init__(
        self,
        model_config,
        parallelism_config,
        weights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        cp_enabled = False
        physical_tp = 1
        cp_rank = 0
        if parallelism_config is not None:
            physical_tp = int(parallelism_config.tp_size or 1)
            cp_rank = int(parallelism_config.tp_rank or 0)
            attn_tp = int(parallelism_config.get_attn_tp_size() or 1)
            try:
                cp_cfg = parallelism_config.prefill_cp_config
            except AttributeError:
                cp_cfg = None
            cp_enabled = bool(cp_cfg is not None and cp_cfg.is_enabled())
            try:
                cp_kv_cache_sharded = (
                    bool(cp_cfg.kv_cache_sharded) if cp_cfg is not None else False
                )
            except AttributeError:
                cp_kv_cache_sharded = False
            if attn_tp != 1 or (physical_tp != 1 and not cp_enabled):
                raise ValueError(
                    f"ERNIE55_TP_SHARDING_UNSUPPORTED: ERNIE-5.5 requires attn_tp_size=1 "
                    f"(use tp_size=N only when prefill_cp_config is enabled, or dp_size=N, ep_size=N); "
                    f"got tp_size={physical_tp}, attn_tp_size={attn_tp}, cp_enabled={cp_enabled}"
                )
            if cp_enabled and cp_kv_cache_sharded:
                raise ValueError(
                    "ERNIE55_CP_SHARDED_KV_UNSUPPORTED: ERNIE-5.5 CP+EP prefill requires "
                    "prefill_cp_kv_cache_sharded=0 (replicated full KV pools per CP rank)"
                )

        super().__init__(
            model_config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self._max_generate_batch_size = int(max_generate_batch_size)
        self._cp_enabled = bool(cp_enabled)
        self._last_cp_prefill_ctx: Optional[Any] = None
        self._moe_forward_plan: Optional[
            Tuple[int, bool, Optional[Tuple[int, ...]]]
        ] = None
        self._mtp_target_hidden_states: Optional[torch.Tensor] = None
        self.args = Ernie55Args.from_model_config(model_config)
        self.args.tp_size = 1
        self.args.tp_rank = 0
        self.args.cp_size = physical_tp if cp_enabled else 1
        self.args.cp_rank = cp_rank if cp_enabled else 0
        self.args.cp_kv_cache_sharded = False
        if parallelism_config is not None:
            self.args.dp_size = int(parallelism_config.dp_size or 1)
            self.args.dp_rank = int(parallelism_config.dp_rank or 0)
            self.args.ep_size = int(parallelism_config.ep_size or 1)
            self.args.ep_rank = int(parallelism_config.ep_rank or 0)
        else:
            self.args.dp_size = 1
            self.args.dp_rank = 0
            self.args.ep_size = 1
            self.args.ep_rank = 0
        self._capture_mtp_target_hidden = bool(
            model_config.is_mtp or Ernie55Model._mtp_hidden_requested
        )
        raw_aux_ids = model_config.capture_aux_hidden_layer_ids or ()
        self._capture_aux_hidden_layer_ids: tuple[int, ...] = (
            tuple(int(i) for i in raw_aux_ids)
            if self._captures_aux_hidden and raw_aux_ids
            else ()
        )
        self._last_aux_from_cg: bool = False
        self._parallelism_config = parallelism_config
        self._moe_config = moe_config
        self._mega_moe_max_tokens_per_rank: Optional[int] = None
        self.transformer: Optional[Any] = None

    def _resolve_max_q_len(self) -> int:
        try:
            raw_gen = self.config.gen_num_per_cycle
        except AttributeError:
            raw_gen = 0
        gen_num = int(raw_gen or 0)
        return max(gen_num + 1, 8)

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        super().initialize(init_resource)
        if init_resource.is_speculative or Ernie55Model._mtp_hidden_requested:
            self._capture_mtp_target_hidden = True
        max_q_len = self._resolve_max_q_len()
        if _can_reuse_ernie55_transformer(
            self.transformer,
            Ernie55Transformer,
            self.args,
            self.weight,
            self.kv_cache,
            self._max_generate_batch_size,
            max_q_len,
        ):
            assert self.transformer is not None
            self.transformer.set_aux_hidden_capture_layer_ids(
                self._capture_aux_hidden_layer_ids
            )
            return True
        try:
            max_context_batch_size = int(init_resource.max_context_batch_size or 1)
        except (AttributeError, TypeError, ValueError):
            max_context_batch_size = 1
        try:
            init_device = self.device
        except AttributeError:
            init_device = None
        if init_device is None and torch.cuda.is_available():
            init_device = torch.device("cuda", torch.cuda.current_device())
        self._mega_moe_max_tokens_per_rank = _resolve_mega_moe_max_tokens_per_rank(
            self.config,
            self._parallelism_config,
            self._moe_config,
            self._max_generate_batch_size,
            max_q_len,
            self.args.cp_size,
            max_context_batch_size=max_context_batch_size,
            device=init_device,
        )
        self.transformer = None
        self.transformer = _construct_ernie55_transformer(
            Ernie55Transformer,
            self.args,
            self.weight,
            self.kv_cache,
            self._max_generate_batch_size,
            max_q_len,
            mega_moe_max_tokens_per_rank=self._mega_moe_max_tokens_per_rank,
        )
        self.transformer.set_aux_hidden_capture_layer_ids(
            self._capture_aux_hidden_layer_ids
        )
        logging.info(
            "Ernie55Model initialized: layers=%d (H=%d D=%d) dim=%d "
            "moe_latent=%d experts=%d topk=%d hc_mult=%d use_fused=%s mtp_capture=%s aux_capture=%s",
            self.args.n_layers,
            sum(1 for r in self.args.compress_ratios if r == 128),
            sum(1 for r in self.args.compress_ratios if r == -2),
            self.args.dim,
            self.args.moe_latent_size,
            self.args.n_routed_experts,
            self.args.n_activated_experts,
            self.args.hc_mult,
            self.transformer.use_fused,
            self._capture_mtp_target_hidden,
            self._capture_aux_hidden_layer_ids,
        )
        return True

    def has_mtp_hidden_buffer(self) -> bool:
        return bool(
            Ernie55Model._aux_layer_ids(self)
        ) or Ernie55Model._wants_mtp_hidden(self)

    def needs_context_total_kv_length(self) -> bool:
        return False

    def eager_outputs_owned(self) -> bool:
        return True

    def needs_host_attention_mirrors(self) -> bool:
        return False

    @property
    def supports_device_only_attention_metadata(self) -> bool:
        return True

    def _mark_aux_cg(self) -> None:
        self._last_aux_from_cg = True

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        requested = int(num_tokens)
        if Ernie55Model._aux_layer_ids(self) and self.transformer is not None:
            aux_buf = (
                self.transformer._aux_cg_buffer
                if self._last_aux_from_cg
                else self._mtp_target_hidden_states
            )
            if aux_buf is not None:
                if requested < 0:
                    return aux_buf
                if requested > int(aux_buf.shape[0]):
                    raise RuntimeError(
                        f"ERNIE-5.5 requested {requested} aux target hidden rows from "
                        f"{aux_buf.shape[0]} buffered rows"
                    )
                return aux_buf[:requested]
        hidden = self._mtp_target_hidden_states
        if hidden is None:
            return None
        if requested < 0:
            return hidden
        if requested > int(hidden.shape[0]):
            raise RuntimeError(
                f"ERNIE-5.5 requested {requested} MTP target hidden rows from "
                f"{hidden.shape[0]} captured rows"
            )
        return hidden[:requested]

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        """Return :class:`Ernie55DecodeFmhaImpl` for decode/verify CUDA graphs; ``None`` otherwise."""
        if cuda_graph_selection_mode == CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH:
            raise GenerationPrefillCudaGraphUnsupportedBackend(
                "ERNIE-5.5 does not support generation prefill CUDA graphs"
            )
        if not is_cuda_graph:
            return None
        if inputs is None:
            raise NotImplementedError(
                f"{_CUDA_GRAPH_PENDING_TAG}: ERNIE-5.5 prepare_fmha_impl(is_cuda_graph=True) "
                "requires initialized PyModelInputs."
            )
        kv_cache = self.kv_cache
        if kv_cache is None:
            return None

        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
            primary_attention_inputs,
        )
        from rtp_llm.models_py.modules.ernie55.decode.decode_fmha_impl import (
            Ernie55DecodeFmhaImpl,
            Ernie55DecodeFmhaImplConfig,
        )

        attn = primary_attention_inputs(inputs.attention_inputs, kv_cache)
        if attn is None:
            return None
        is_target_verify = bool(attn.is_target_verify)
        is_draft_prefill = bool(
            bool(attn.is_prefill)
            and not is_target_verify
            and bool(self.args.is_mtp)
            and attn.context_parallel_info is None
            and int(self.args.cp_size or 1) <= 1
        )
        if bool(attn.is_prefill) and not (is_target_verify or is_draft_prefill):
            return None

        t = self.transformer
        if t is None or not bool(t.use_fused):
            raise NotImplementedError(
                f"{_CUDA_GRAPH_PENDING_TAG}: ERNIE-5.5 decode CUDA graph requires "
                "the fused CUDA execution path."
            )

        total_tokens = max(int(inputs.input_ids.numel()), 1)
        if is_target_verify or is_draft_prefill:
            il_dev = attn.input_lengths_device
            pl_dev = attn.prefix_lengths_device
            il_cpu = attn.input_lengths
            if is_draft_prefill and il_dev is not None and il_dev.numel() > 0:
                batch_size = int(il_dev.numel())
            elif pl_dev is not None and pl_dev.numel() > 0:
                batch_size = int(pl_dev.numel())
            elif il_cpu is not None and il_cpu.numel() > 0:
                batch_size = int(il_cpu.numel())
            else:
                batch_size = 1
        else:
            sl_dev = attn.sequence_lengths_plus_1_device
            sl_cpu = attn.sequence_lengths
            if sl_dev is not None and sl_dev.numel() > 0:
                batch_size = int(sl_dev.numel())
            elif sl_cpu is not None and sl_cpu.numel() > 0:
                batch_size = int(sl_cpu.numel())
            else:
                batch_size = total_tokens
        batch_size = max(batch_size, 1)
        q_len = max(total_tokens // batch_size, 1)

        # Pre-create the shared fused-MoE decode workspaces BEFORE CUDA Graph
        # capture: a cold allocation during capture bakes the six zero-init
        # fills into the replayed graph (~66us per MTP cycle, measured on the
        # H20 target-verify graph).  Match decode/forward.py's fixed_pad *
        # ep_size sizing so the workspace never attempts to grow during capture.
        max_gbs = max(
            batch_size,
            int(t.max_generate_batch_size or batch_size),
            int(self._max_generate_batch_size or batch_size),
        )
        ep_size = max(int(t.args.ep_size or 1), 1)
        fixed_pad = max_gbs * q_len
        if ep_size > 1 and t._uses_dp_ep_dispatcher:
            fixed_pad = max(((fixed_pad + 3) // 4) * 4, 4)
            disp = t.dp_ep_dispatcher
            if disp is not None:
                disp._get_fixed_workspace(t.embed.device, fixed_pad)
        try:
            record_pad = t.record_cg_decode_fixed_pad
        except AttributeError:
            record_pad = None
        if record_pad is not None:
            record_pad(q_len, fixed_pad)
        moe_max_m = fixed_pad * ep_size
        for layer in t.layers:
            moe = layer.moe
            if moe is not None and t.use_fused:
                moe.ensure_decode_workspace(t.embed.device, moe_max_m)

        # FP8 D-path: pre-initialize the flash_mla tile-scheduler metadata
        # BEFORE graph capture — the first with_kvcache call initializes the
        # scheduler via a host-visible round-trip that aborts CUDA graph
        # capture (the backend dies silently on the capture's first D-layer
        # decode otherwise). Keyed on the exact capture shapes.
        try:
            from rtp_llm.models_py.modules.ernie55.sparse_attn.d_fp8_sparse_decode import (
                d_kv_pool_is_fp8,
                prewarm_sched_meta,
            )

            d_layer = next(
                (i for i in range(int(t.args.n_layers)) if not t.args.is_h_layer(i)),
                None,
            )
            if d_layer is not None:
                d_pool = kv_cache.get_layer_cache(int(d_layer), "d_kv").kv_cache_base
                if d_kv_pool_is_fp8(d_pool):
                    d_heads = int(t.args.d_heads or 64)
                    d_topk_total = int(t.args.index_topk or 2048) + int(
                        t.args.window_size or 128
                    )
                    prewarm_sched_meta(
                        batch_size,
                        max(q_len, 1),
                        d_heads,
                        d_topk_total,
                        t.embed.device,
                    )
        except Exception as prewarm_err:
            logging.warning(
                "ernie55 fp8 sched-meta prewarm skipped (%s); graph capture "
                "will initialize it on the first call",
                prewarm_err,
            )

        cfg = Ernie55DecodeFmhaImplConfig(
            max_batch_size=batch_size,
            q_len=q_len,
            is_target_verify=bool(is_target_verify or is_draft_prefill),
            max_generate_batch_size=int(self._max_generate_batch_size),
            is_draft_prefill=is_draft_prefill,
            group_tags=[str(tag) for tag in kv_cache.group_tags],
        )
        aux_layer_ids = Ernie55Model._aux_layer_ids(self)
        if aux_layer_ids:
            cg_cap = max(fixed_pad, total_tokens, max_gbs * self._resolve_max_q_len())
            t.ensure_aux_cg_buffer(cg_cap)
        return Ernie55DecodeFmhaImpl(
            cfg,
            self.args,
            kv_cache,
            t.embed.device,
            inputs.attention_inputs,
            on_prepare=self._mark_aux_cg if aux_layer_ids else None,
        )

    def _resolve_lm_head(self) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        t = self.transformer
        t_lm_head = t.lm_head if t is not None else None
        if t_lm_head is not None:
            if t_lm_head.dtype != torch.float8_e4m3fn:
                return t_lm_head, None
            _, scales = super()._resolve_lm_head()
            if scales is None:
                return t_lm_head, None
        return super()._resolve_lm_head()

    def _apply_multimax(self, logits: torch.Tensor) -> torch.Tensor:
        """ERNIE-5.5 MultiMax on LM-head logits (in-place Triton on CUDA)."""
        t = self.transformer
        if t is None or t.multimax_ranges is None or t.multimax_ts is None:
            return logits
        ranges_f32 = t.multimax_ranges_f32
        ts_f32 = t.multimax_ts_f32
        if (
            logits.is_cuda
            and logits.dtype == torch.float32
            and ranges_f32 is not None
            and ts_f32 is not None
        ):
            from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
                ernie_multimax,
            )

            return ernie_multimax(logits, ranges_f32, ts_f32, out=logits)
        return multimax(logits, t.multimax_ranges, t.multimax_ts)

    def _post_process_local_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply ERNIE-5.5 MultiMax to rank-local FP32 logits before TP gather."""
        return self._apply_multimax(logits)

    def _build_prepare_streams_fn(self, inputs: PyModelInputs) -> Optional[Any]:
        return None

    def needs_prepare_cuda_graph_callback(self) -> bool:
        """Graph metadata is prepared directly in C++ without entering Python."""
        return False

    def supports_native_bf16_lm_head(self) -> bool:
        """Delegate BF16 LM head + MultiMax correction directly to C++ forwardPostLayers."""
        return True

    def on_cuda_graph_replay(self, graph_key: int, inputs: PyModelInputs) -> None:
        del graph_key, inputs
        self._moe_forward_plan = None

    def prepare_moe_forward(
        self,
        tokens: int,
        is_prefill: bool,
        local_can_run_graph: bool = True,
        q_len: int = 1,
    ) -> bool:
        """Synchronize DP+EP phase and MegaMoE token plan before graph selection."""
        self._moe_forward_plan = None
        try:
            dp_size = int(self.args.dp_size or 1)
        except AttributeError:
            dp_size = 1
        try:
            ep_size = int(self.args.ep_size or 1)
        except AttributeError:
            ep_size = 1
        if dp_size <= 1 or ep_size <= 1:
            return bool(local_can_run_graph)

        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            _all_reduce_stage_plan_int64,
        )

        sync_device = (
            self.transformer.embed.device
            if self.transformer is not None
            else (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        )
        max_tokens, flags, rank_counts = _all_reduce_stage_plan_int64(
            int(tokens),
            (
                int(bool(is_prefill)),
                int(not bool(local_can_run_graph)),
                int(q_len),
                -int(q_len),
            ),
            sync_device,
        )
        any_prefill = bool(flags[0])
        any_cannot_graph = bool(flags[1])
        same_q_len = (flags[2] == -flags[3]) and flags[2] > 0
        allow_graph = (not any_prefill) and (not any_cannot_graph) and same_q_len
        if not allow_graph:
            self._moe_forward_plan = (max_tokens, any_prefill, rank_counts)
        return allow_graph

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        try:
            moe_plan = self._moe_forward_plan
        except AttributeError:
            moe_plan = None
        self._moe_forward_plan = None
        aux_layer_ids = Ernie55Model._aux_layer_ids(self)
        want_aux = bool(aux_layer_ids)
        want_mtp = (not want_aux) and Ernie55Model._wants_mtp_hidden(self)
        T_rows = int(inputs.input_ids.numel())
        if self.kv_cache is None:
            T = max(T_rows, 1)
            try:
                t = self.transformer
            except AttributeError:
                t = None
            device = t.embed.device if t is not None else torch.device("cpu")
            dtype = t.embed.dtype if t is not None else torch.bfloat16
            hidden = torch.zeros(T, self.args.dim, dtype=dtype, device=device)
            if want_aux:
                aux_dim = len(aux_layer_ids) * self.args.dim
                aux_dummy = torch.zeros(T, aux_dim, dtype=dtype, device=device)
                self._last_aux_from_cg = False
                self._mtp_target_hidden_states = aux_dummy
                return PyModelOutputs(hidden, aux_dummy)
            if want_mtp:
                pre_hc = torch.zeros(
                    T,
                    self.args.hc_mult * self.args.dim,
                    dtype=dtype,
                    device=device,
                )
                self._mtp_target_hidden_states = pre_hc
                return PyModelOutputs(hidden, pre_hc)
            return PyModelOutputs(hidden)

        prepare_streams_fn = self._build_prepare_streams_fn(inputs)

        is_cg = fmha_impl is not None
        self._last_aux_from_cg = bool(is_cg and want_aux)
        aux_buf = (
            (
                self.transformer.ensure_aux_cg_buffer(T_rows)
                if is_cg
                else self.transformer.ensure_aux_hidden_buffer(T_rows)
            )
            if want_aux
            else None
        )

        is_cp_prefill = False
        cp_ctx = None
        if fmha_impl is not None:
            from rtp_llm.models_py.modules.ernie55.decode.forward import forward_decode

            with torch.no_grad():
                res = forward_decode(
                    self.transformer,
                    self.kv_cache,
                    inputs.input_ids,
                    inputs.attention_inputs,
                    prepare_streams_fn=prepare_streams_fn,
                    return_pre_hc=want_mtp,
                    fmha_impl=fmha_impl,
                    aux_hidden_buf=aux_buf,
                )
        else:
            from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
                primary_attention_inputs,
            )

            attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
            if attn is None:
                raise RuntimeError(
                    f"{_FORWARD_PENDING_TAG}: PyModelInputs carries no attention inputs"
                )
            is_target_verify = bool(attn.is_target_verify)
            with torch.no_grad():
                if is_target_verify or not attn.is_prefill:
                    from rtp_llm.models_py.modules.ernie55.decode.forward import (
                        forward_decode,
                    )

                    res = forward_decode(
                        self.transformer,
                        self.kv_cache,
                        inputs.input_ids,
                        inputs.attention_inputs,
                        prepare_streams_fn=prepare_streams_fn,
                        return_pre_hc=want_mtp,
                        aux_hidden_buf=aux_buf,
                        moe_plan=moe_plan,
                    )
                else:
                    from rtp_llm.models_py.modules.ernie55.prefill.forward import (
                        build_ernie55_prefill_cp_ctx,
                        forward_prefill,
                    )

                    cp_ctx = build_ernie55_prefill_cp_ctx(
                        self.args,
                        inputs.attention_inputs,
                        self.kv_cache,
                        T_rows,
                        self.transformer.embed.device,
                    )
                    try:
                        cp_enabled = bool(self._cp_enabled)
                    except AttributeError:
                        cp_enabled = False
                    try:
                        cp_size = int(self.args.cp_size or 1)
                    except AttributeError:
                        cp_size = 1
                    is_cp_prefill = bool(
                        cp_ctx is not None or cp_enabled or cp_size > 1
                    )
                    retain_cp_ctx = Ernie55Model._retains_cp_prefill_ctx(self)
                    self._last_cp_prefill_ctx = cp_ctx if retain_cp_ctx else None
                    try:
                        res = forward_prefill(
                            self.transformer,
                            self.kv_cache,
                            inputs.input_ids,
                            inputs.attention_inputs,
                            prepare_streams_fn=prepare_streams_fn,
                            return_pre_hc=want_mtp,
                            cp_ctx=cp_ctx,
                            aux_hidden_buf=aux_buf,
                            moe_plan=moe_plan,
                        )
                    finally:
                        if not retain_cp_ctx:
                            self._last_cp_prefill_ctx = None
                            if cp_ctx is not None:
                                cp_ctx.cp_info = None
        if not Ernie55Model._retains_cp_prefill_ctx(self):
            self._last_cp_prefill_ctx = None
        if want_aux:
            assert aux_buf is not None
            aux_hidden = aux_buf[:T_rows]
            self._mtp_target_hidden_states = aux_hidden
            return PyModelOutputs(res, aux_hidden)
        if want_mtp:
            hidden, pre_hc = res
            self._mtp_target_hidden_states = pre_hc
            return PyModelOutputs(hidden, pre_hc)
        if is_cp_prefill:
            return PyModelOutputs(res, res)
        return PyModelOutputs(res)
