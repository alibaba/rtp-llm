"""Inkling-2 / Inkling-2-Loop weight descriptors and exact-dtype loader classes.

Loads all ``model.llm.*`` checkpoint tensors verbatim with their native storage
dtypes (BF16, F32, NVFP4 ``uint8`` + ``float8_e4m3fn`` scales + F32 amax/denom,
MXFP8 ``float8_e4m3fn`` + ``uint8`` UE8M0 scales) without upcasting quantized
experts or de-interleaving ``w13``.

Contract notes shared with downstream model / MoE modules:
  * Global & per-layer AttnRes query tensors (``attn_res_output_query``,
    ``attn_res_attn_query``, ``attn_res_mlp_query``) are loaded as **raw F32**
    checkpoint values (NOT pre-divided by ``sqrt(hidden_size)``).
  * Loop cross-pass query tables (``inkling2_loop`` only) are merged from
    ``model.llm.middle_cycle_cross_pass_queries`` and
    ``model.llm.middle_cycle_cross_pass_kv_queries`` into a single F32 tensor
    of shape ``[num_core_layers, 4, hidden_size]`` ordered ``(q, k, v, mlp)``.
  * MoE expert weights preserve the checkpoint's interleaved ``[g0, u0, ...]``
    ``w13`` layout and exact per-layer NVFP4 / MXFP8 dtypes, EP-sharded along
    expert dimension 0.
  * For ``inkling2_loop``, ``model_config.num_layers == 48`` (logical KV/sconv
    slots) while physical weights live in ``layer_weights[0..23]``; indices
    ``24..47`` are empty lists so ``ModelLoader``'s per-layer loop stays
    aligned with ``num_layers``.
"""

import functools
import logging
import traceback
from typing import Any, Callable, Dict, List, Optional, Set, Union, cast

import torch

from rtp_llm.config.quant_config import Inkling2QuantConfig
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CustomAtomicWeight,
    WeightModule,
)
from rtp_llm.models.inkling2.kv_cache import resolve_local_kv_heads
from rtp_llm.utils.ckpt_file_info import pread_safetensors_dim0_slice
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, sp_0, sp_id, sp_neg1


class INKLING2_W:
    """Canonical ``ModelWeights`` key names for Inkling-2 & Inkling-2-Loop."""

    # ---- Global weights ----
    embedding = W.embedding
    lm_head = W.lm_head
    final_norm_weight = W.final_ln_gamma
    embed_norm_weight = "inkling2.embed_norm.weight"
    # Raw F32 query from checkpoint (NOT pre-divided by sqrt(hidden_size)).
    attn_res_output_query = "inkling2.attn_res.output_query"
    # Loop-only F32 [num_core_layers, 4, hidden_size] ordered (q, k, v, mlp).
    loop_cross_pass_queries = "inkling2.loop.cross_pass_queries"

    # ---- Per-physical-layer AttnRes queries (raw F32 from checkpoint) ----
    attn_res_attn_query = "attn_res_attn_query"
    attn_res_mlp_query = "attn_res_mlp_query"

    # ---- Per-physical-layer norms (BF16, replicated) ----
    attn_norm_weight = "attn_norm_weight"  # local layers only
    q_input_norm_weight = "q_input_norm_weight"  # global layers only
    k_input_norm_weight = "k_input_norm_weight"  # global layers only
    v_input_norm_weight = "v_input_norm_weight"  # global layers only
    mlp_norm_weight = "mlp_norm_weight"  # all layers

    # ---- Per-physical-layer attention projections & clips (BF16) ----
    attn_wq_du = "attn_wq_du"
    attn_wk_dv = "attn_wk_dv"
    attn_wv_dv = "attn_wv_dv"
    attn_wr_du = "attn_wr_du"
    attn_gate_attn = "attn_gate_attn"
    attn_sink_proj = "attn_sink_proj"
    attn_wo_ud = "attn_wo_ud"
    attn_q_l2_clip_scale = "attn_q_l2_clip_scale"
    attn_rel_l2_clip_scale = "attn_rel_l2_clip_scale"
    attn_rel_logits_proj = "attn_rel_logits_proj"

    # ---- Per-physical-layer short convolutions (BF16) ----
    k_sconv_weight = "k_sconv_weight"  # local layers only
    v_sconv_weight = "v_sconv_weight"  # local layers only
    k_sconv_static_w = "k_sconv_static_w"  # global layers only
    k_sconv_weight_proj = "k_sconv_weight_proj"  # global layers only
    v_sconv_static_w = "v_sconv_static_w"  # global layers only
    v_sconv_weight_proj = "v_sconv_weight_proj"  # global layers only
    attn_sconv_weight = "attn_sconv_weight"  # all layers
    mlp_sconv_weight = "mlp_sconv_weight"  # all layers

    # ---- Per-physical-layer loop controllers (Mini core layers 6..17, BF16) ----
    CONTROLLER_NAMES = ("attn", "k", "v", "mlp")
    CONTROLLER_PARAMS = ("down_weight", "forget_weight", "gain_weight")

    controller_attn_down_weight = "controller_attn_down_weight"
    controller_attn_forget_weight = "controller_attn_forget_weight"
    controller_attn_gain_weight = "controller_attn_gain_weight"
    controller_k_down_weight = "controller_k_down_weight"
    controller_k_forget_weight = "controller_k_forget_weight"
    controller_k_gain_weight = "controller_k_gain_weight"
    controller_v_down_weight = "controller_v_down_weight"
    controller_v_forget_weight = "controller_v_forget_weight"
    controller_v_gain_weight = "controller_v_gain_weight"
    controller_mlp_down_weight = "controller_mlp_down_weight"
    controller_mlp_forget_weight = "controller_mlp_forget_weight"
    controller_mlp_gain_weight = "controller_mlp_gain_weight"

    # ---- Per-physical-layer MoE router & experts (shared Lane A / Lane D contract) ----
    moe_gate_weight = "moe_gate_weight"  # BF16 [E, H]
    moe_gate_bias = "moe_gate_bias"  # F32 [E]
    moe_w13_weight = "moe_w13_weight"  # NVFP4 uint8 | MXFP8 float8_e4m3fn
    moe_w13_scale = "moe_w13_scale"  # NVFP4 float8_e4m3fn | MXFP8 uint8
    moe_w2_weight = "moe_w2_weight"  # NVFP4 uint8 | MXFP8 float8_e4m3fn
    moe_w2_scale = "moe_w2_scale"  # NVFP4 float8_e4m3fn | MXFP8 uint8
    # Present on NVFP4 layers ONLY (absent on MXFP8 layers):
    moe_w13_amax = "moe_w13_amax"  # F32 [E_local]
    moe_w13_denom = "moe_w13_denom"  # F32 [1]
    moe_w2_amax = "moe_w2_amax"  # F32 [E_local]
    moe_w2_denom = "moe_w2_denom"  # F32 [1]

    @classmethod
    def controller_key(cls, controller_name: str, param_name: str) -> str:
        return f"controller_{controller_name}_{param_name}"


def merge_inkling2_loop_message_queries(ts: List[torch.Tensor]) -> torch.Tensor:
    """Merge cross-pass query tables into ``[num_core_layers, 4, hidden_size]``.

    Follows HF ``Inkling2LoopMergeMessageQueries`` verbatim:
      * ``ts[0]``: ``model.llm.middle_cycle_cross_pass_queries`` ``[2*C, H]`` -> ``(q, mlp)``
      * ``ts[1]``: ``model.llm.middle_cycle_cross_pass_kv_queries`` ``[2*C, H]`` -> ``(k, v)``
      * result: ``cat([q[:, :1], kv, q[:, 1:]], dim=1)`` -> ``[C, 4, H]`` in ``(q, k, v, mlp)`` order.
    """
    if len(ts) != 2:
        raise ValueError(
            f"merge_inkling2_loop_message_queries expects 2 tensors, got {len(ts)}"
        )
    queries = ts[0].to(torch.float32)
    kv_queries = ts[1].to(torch.float32)
    if queries.dim() != 2 or kv_queries.dim() != 2:
        raise ValueError(
            "Expected 2D cross-pass query tensors, got "
            f"{tuple(queries.shape)} and {tuple(kv_queries.shape)}"
        )
    if queries.shape != kv_queries.shape or queries.shape[0] % 2 != 0:
        raise ValueError(
            "Incompatible cross-pass query shapes: "
            f"{tuple(queries.shape)} vs {tuple(kv_queries.shape)}"
        )
    q_mlp = queries.unflatten(0, (-1, 2))
    kv = kv_queries.unflatten(0, (-1, 2))
    return torch.cat([q_mlp[:, :1], kv, q_mlp[:, 1:]], dim=1).contiguous()


def _split_kv_dim(
    t: torch.Tensor,
    dim: int,
    tp: int,
    tp_rank: int,
    head_num_kv: int,
) -> torch.Tensor:
    if tp <= 1:
        return t
    local_kv_heads = resolve_local_kv_heads(head_num_kv, tp)
    dim_size = t.shape[dim]
    if dim_size % head_num_kv != 0:
        raise ValueError(
            f"KV tensor dim {dim} size {dim_size} is not divisible by head_num_kv={head_num_kv}"
        )
    elems_per_kv_head = dim_size // head_num_kv
    if head_num_kv >= tp:
        start_head = tp_rank * local_kv_heads
    else:
        ranks_per_kv_head = tp // head_num_kv
        start_head = tp_rank // ranks_per_kv_head
    start = start_head * elems_per_kv_head
    length = local_kv_heads * elems_per_kv_head
    return t.narrow(dim, start, length)


def sp_kv_0(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    head_num_kv: int,
    **kwargs: Any,
) -> torch.Tensor:
    """Shard KV-head-aligned tensors along dim 0 (supports TP <= H_kv and replicated KV)."""
    del kwargs
    return _split_kv_dim(t, dim=0, tp=tp, tp_rank=tp_rank, head_num_kv=head_num_kv)


def sp_kv_1(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    head_num_kv: int,
    **kwargs: Any,
) -> torch.Tensor:
    """Shard KV-head-aligned tensors along dim 1 (e.g. global ``static_w`` ``[4, H_kv*D]``)."""
    del kwargs
    return _split_kv_dim(t, dim=1, tp=tp, tp_rank=tp_rank, head_num_kv=head_num_kv)


def sp_ep_0(
    t: torch.Tensor,
    ep: int,
    ep_rank: int,
    **kwargs: Any,
) -> torch.Tensor:
    """Shard stacked MoE expert tensors along expert dimension 0."""
    del kwargs
    if ep <= 1:
        return t
    if t.shape[0] % ep != 0:
        raise ValueError(
            f"Expert tensor dim 0 size {t.shape[0]} is not divisible by ep_size={ep}"
        )
    per_ep = t.shape[0] // ep
    return t.narrow(0, ep_rank * per_ep, per_ep)


class Inkling2AtomicWeight(CustomAtomicWeight):
    """Exact-dtype, exact-shape ``AtomicWeight`` for Inkling-2 tensors.

    Unlike the base ``AtomicWeight._load_raw_tensor``, this class NEVER applies
    the legacy ``"scale" in name and x.dim() == 1 -> unsqueeze(-1)`` reshape,
    which would otherwise corrupt 1D ``[1]`` NVFP4 outer scale denominators.
    """

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        process_fun: Callable[[List[torch.Tensor]], torch.Tensor] = identity,
        data_type: Optional[torch.dtype] = None,
        split_func: Optional[Callable[..., torch.Tensor]] = sp_id,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            weights=weights,
            process_fun=process_fun,
            data_type=data_type,
            split_func=split_func,
            **kwargs,
        )

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ) -> Dict[str, torch.Tensor]:
        before_merge_tensors: List[torch.Tensor] = []
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )
        for ckpt_weight in self.weights:
            tensor_name = ckpt_weight.tensor_name(layer_id)
            try:
                loaded = [
                    x.to(device)
                    for x in tensor_source.load_tensor(tensor_name, convert_type)
                ]
                before_merge_tensors.append(ckpt_weight.merge_fun(loaded))
            except Exception as exc:
                logging.error(
                    "Failed loading Inkling-2 weight %s (%s):\n%s",
                    self.name,
                    tensor_name,
                    traceback.format_exc(),
                )
                raise exc
        try:
            merged = self.process_fun(before_merge_tensors)
            if merged.device != torch.device(device):
                merged = merged.to(device)
            if merged.dtype != convert_type:
                merged = merged.to(convert_type)
        except Exception as exc:
            logging.error(
                "Failed processing Inkling-2 weight %s:\n%s",
                self.name,
                traceback.format_exc(),
            )
            raise exc
        return {self.name: merged}


_FASTSAFETENSORS_MAX_TENSOR_BYTES = 4 * 1024**3


@functools.singledispatch
def _unwrap_raw_tensor(tensor: Dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return tensor[name]


@_unwrap_raw_tensor.register(torch.Tensor)
def _(tensor: torch.Tensor, name: str) -> torch.Tensor:
    return tensor


class Inkling2ExpertAtomicWeight(Inkling2AtomicWeight):
    """EP-sharded stacked MoE expert tensor with direct safetensors slicing.

    In scratch-load mode (``DatabaseTensorSource`` backed by safetensors) with
    ``ep_size > 1``, reads ONLY this rank's ``[start:end]`` expert slice from
    disk so memory scales as ``1 / ep_size``. In collector / fastsafetensors
    mode (or ``update()``), falls back cleanly to slicing the full tensor in
    ``_split()``.
    """

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        expert_num: int,
        data_type: torch.dtype,
        supports_fastsafetensors_iteration: bool = True,
        **kwargs: Any,
    ) -> None:
        if expert_num <= 0:
            raise ValueError(f"expert_num must be positive, got {expert_num}")
        self._expert_num = int(expert_num)
        self.supports_fastsafetensors_iteration = bool(
            supports_fastsafetensors_iteration
        )
        super().__init__(
            name=name,
            weights=weights,
            process_fun=identity,
            data_type=data_type,
            split_func=sp_ep_0,
            **kwargs,
        )

    def _get_direct_slice_database(
        self, tensor_source: TensorSource, load_config: LoadConfig
    ) -> Optional[BaseDatabase]:
        if load_config.ep_size <= 1 or len(self.weights) != 1:
            return None
        database = tensor_source.get_safetensor_database()
        if database is None or not database.is_safetensor:
            return None
        return database

    def _can_direct_slice(
        self, tensor_source: TensorSource, load_config: LoadConfig
    ) -> bool:
        return self._get_direct_slice_database(tensor_source, load_config) is not None

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ) -> Dict[str, torch.Tensor]:
        database = self._get_direct_slice_database(tensor_source, load_config)
        if database is not None:
            ckpt_name = self.weights[0].tensor_name(layer_id)
            convert_type = (
                self.data_type
                if self.data_type is not None
                else load_config.compute_dtype
            )
            total_experts = int(database.get_tensor_shape(ckpt_name)[0])
            ep_size = load_config.ep_size
            ep_rank = load_config.ep_rank
            if total_experts != self._expert_num:
                raise ValueError(
                    f"{self.name} ({ckpt_name}): checkpoint expert dim {total_experts} "
                    f"!= configured expert_num {self._expert_num}"
                )
            if total_experts % ep_size != 0:
                raise ValueError(
                    f"{self.name} ({ckpt_name}): expert_num={total_experts} "
                    f"not divisible by ep_size={ep_size}"
                )
            per_ep = total_experts // ep_size
            start = ep_rank * per_ep
            end = start + per_ep
            shard_path = database.get_tensor_file_path(ckpt_name)
            sliced = (
                pread_safetensors_dim0_slice(shard_path, ckpt_name, start, end)
                if shard_path is not None
                else None
            )
            if sliced is not None:
                database.note_tensor_slice_read(
                    ckpt_name, sliced.numel() * sliced.element_size()
                )
            else:
                sliced = database.load_tensor_slice(
                    ckpt_name, (slice(start, end),), convert_type
                )
            if sliced.device != torch.device(device):
                sliced = sliced.to(device)
            if sliced.dtype != convert_type:
                sliced = sliced.to(convert_type)
            return {self.name: sliced.contiguous()}
        return super()._load_raw_tensor(tensor_source, layer_id, device, load_config)

    def _split(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        load_config: LoadConfig,
    ) -> Dict[str, torch.Tensor]:
        raw_tensor = _unwrap_raw_tensor(tensor, self.name)
        ep_size = load_config.ep_size
        ep_rank = load_config.ep_rank
        if ep_size <= 1:
            return {self.name: raw_tensor}
        if self._expert_num % ep_size != 0:
            raise ValueError(
                f"{self.name}: expert_num={self._expert_num} not divisible by ep_size={ep_size}"
            )
        per_ep = self._expert_num // ep_size
        if raw_tensor.shape[0] == per_ep:
            # Already sliced on disk by _load_raw_tensor direct-slice fast path.
            return {self.name: raw_tensor.contiguous()}
        if raw_tensor.shape[0] == self._expert_num:
            sliced = sp_ep_0(raw_tensor, ep=ep_size, ep_rank=ep_rank)
            return {self.name: sliced.contiguous().clone()}
        raise ValueError(
            f"{self.name}: unexpected expert dim {raw_tensor.shape[0]} "
            f"(expected {self._expert_num} or pre-sliced {per_ep} for ep_size={ep_size})"
        )


class Inkling2WeightInfo(ModelDeployWeightInfo):
    """Weight descriptor builder for both ``inkling2`` and ``inkling2_loop``."""

    def __init__(
        self,
        model_config,
        parallelism_config,
        hw_kernel_config,
        kv_cache_config=None,
        merge_lora: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            model_config,
            parallelism_config,
            hw_kernel_config,
            kv_cache_config,
            merge_lora=merge_lora,
            **kwargs,
        )
        # Inkling-2 does not use legacy W.attn_o_w static quant reciprocals.
        self.gen_dummy_reciprocal = False
        self._ckpt_weight_keys: Set[str] = set()
        self._init_inkling2_metadata()

    def _init_inkling2_metadata(self) -> None:
        from rtp_llm.models.inkling2.desc import get_inkling2_config

        def _c(key: str, default=None):
            return cfg[key] if key in cfg else default

        cfg = get_inkling2_config(self.model_config)
        self._inkling2_cfg = cfg
        self._num_physical_layers = int(_c("num_physical_layers", self._num_layers))
        self._local_layer_ids: Set[int] = {int(i) for i in _c("local_layer_ids", [])}
        loop_cfg = _c("loop_config")
        self._loop_config: Optional[Dict[str, Any]] = (
            dict(loop_cfg) if loop_cfg else None
        )
        self._core_start = (
            int(self._loop_config["core_start"]) if self._loop_config else -1
        )
        self._core_end = int(self._loop_config["core_end"]) if self._loop_config else -1

        self._nvfp4_layers: Set[int] = set()
        self._mxfp8_layers: Set[int] = set()
        if (
            self._quant_config is not None
            and self._quant_config.get_method() == Inkling2QuantConfig.get_method()
        ):
            inkling2_quant = cast(Inkling2QuantConfig, self._quant_config)
            self._nvfp4_layers = {int(i) for i in inkling2_quant.nvfp4_layers}
            self._mxfp8_layers = {int(i) for i in inkling2_quant.mxfp8_layers}
        if not self._nvfp4_layers and not self._mxfp8_layers:
            self._nvfp4_layers = {int(i) for i in _c("nvfp4_layers", [])}
            self._mxfp8_layers = {int(i) for i in _c("mxfp8_layers", [])}

    def _process_meta(self, meta_dict, weight_keys):
        self._ckpt_weight_keys = set(weight_keys) if weight_keys else set()
        if not self._nvfp4_layers and not self._mxfp8_layers and self._ckpt_weight_keys:
            for layer_id in range(self._num_physical_layers):
                amax_key = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight_amax"
                if amax_key in self._ckpt_weight_keys:
                    self._nvfp4_layers.add(layer_id)
                else:
                    self._mxfp8_layers.add(layer_id)

    def _is_local_layer(self, physical_layer_id: int) -> bool:
        return physical_layer_id in self._local_layer_ids

    def _is_loop_core_layer(self, physical_layer_id: int) -> bool:
        return (
            self._loop_config is not None
            and self._core_start <= physical_layer_id < self._core_end
        )

    def _is_mxfp8_layer(self, physical_layer_id: int) -> bool:
        if physical_layer_id in self._mxfp8_layers:
            return True
        if physical_layer_id in self._nvfp4_layers:
            return False
        if (
            self._quant_config is not None
            and self._quant_config.get_method() == Inkling2QuantConfig.get_method()
        ):
            return cast(Inkling2QuantConfig, self._quant_config).is_mxfp8_layer(
                physical_layer_id
            )
        if self._ckpt_weight_keys:
            amax_key = (
                f"model.llm.layers.{physical_layer_id}.mlp.experts.w13_weight_amax"
            )
            return amax_key not in self._ckpt_weight_keys
        return False

    @staticmethod
    def _atomic(
        name: str,
        ckpt_name: str,
        data_type: torch.dtype,
        split_func: Callable[..., torch.Tensor] = sp_id,
    ) -> Inkling2AtomicWeight:
        return Inkling2AtomicWeight(
            name=name,
            weights=[CkptWeightInfo(ckpt_name, identity)],
            process_fun=identity,
            data_type=data_type,
            split_func=split_func,
        )

    def _expert_tensor_supports_fastsafetensors(
        self,
        weight_name: str,
        is_mxfp8: bool,
        data_type: torch.dtype,
    ) -> bool:
        """Return False when a stacked expert tensor exceeds fastsafetensors' 4 GiB plan limit.

        fastsafetensors checks raw ``nbytes > max_batch_bytes`` (default 4 GiB)
        before ``dim0_split_templates`` expansion. Reporting ``False`` lets
        ``LoadMethod.AUTO`` select direct EP-sliced ``LoadMethod.SCRATCH`` reads
        (1/ep_size disk I/O and memory) with no env overrides.
        """
        hidden_size = int(self.model_config.hidden_size or 0)
        moe_inter_size = int(
            (
                self._inkling2_cfg["moe_intermediate_size"]
                if "moe_intermediate_size" in self._inkling2_cfg
                else None
            )
            or self.model_config.moe_inter_size
            or 0
        )
        if hidden_size <= 0 or moe_inter_size <= 0:
            return True
        packed_factor = 1 if is_mxfp8 else 2
        if weight_name == INKLING2_W.moe_w13_weight:
            numel = (
                self.expert_num_ * (2 * moe_inter_size) * (hidden_size // packed_factor)
            )
        elif weight_name == INKLING2_W.moe_w2_weight:
            numel = self.expert_num_ * hidden_size * (moe_inter_size // packed_factor)
        else:
            return True
        return (numel * data_type.itemsize) <= _FASTSAFETENSORS_MAX_TENSOR_BYTES

    def _expert_atomic(
        self,
        name: str,
        ckpt_name: str,
        data_type: torch.dtype,
        supports_fastsafetensors_iteration: bool = True,
    ) -> Inkling2ExpertAtomicWeight:
        return Inkling2ExpertAtomicWeight(
            name=name,
            weights=[CkptWeightInfo(ckpt_name, identity)],
            expert_num=self.expert_num_,
            data_type=data_type,
            supports_fastsafetensors_iteration=supports_fastsafetensors_iteration,
        )

    def _build_physical_layer_weights(self, layer_id: int) -> List[WeightModule]:
        prefix = f"model.llm.layers.{layer_id}"
        is_local = self._is_local_layer(layer_id)
        is_mxfp8 = self._is_mxfp8_layer(layer_id)
        weights: List[WeightModule] = []

        # ---- AttnRes queries (raw F32 from checkpoint) ----
        if layer_id >= 1:
            weights.append(
                self._atomic(
                    INKLING2_W.attn_res_attn_query,
                    f"model.llm.attn_res.attn_queries.{layer_id - 1}",
                    torch.float32,
                    sp_id,
                )
            )
        weights.append(
            self._atomic(
                INKLING2_W.attn_res_mlp_query,
                f"model.llm.attn_res.mlp_queries.{layer_id}",
                torch.float32,
                sp_id,
            )
        )

        # ---- Norms (BF16, replicated) ----
        if is_local:
            weights.append(
                self._atomic(
                    INKLING2_W.attn_norm_weight,
                    f"{prefix}.attn_norm.weight",
                    torch.bfloat16,
                    sp_id,
                )
            )
        else:
            weights.extend(
                [
                    self._atomic(
                        INKLING2_W.q_input_norm_weight,
                        f"{prefix}.q_input_norm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        INKLING2_W.k_input_norm_weight,
                        f"{prefix}.k_input_norm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        INKLING2_W.v_input_norm_weight,
                        f"{prefix}.v_input_norm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                ]
            )
        weights.append(
            self._atomic(
                INKLING2_W.mlp_norm_weight,
                f"{prefix}.mlp_norm.weight",
                torch.bfloat16,
                sp_id,
            )
        )

        # ---- Attention projections, L2 clip scales & relative bias proj (BF16) ----
        weights.extend(
            [
                self._atomic(
                    INKLING2_W.attn_wq_du,
                    f"{prefix}.attn.wq_du.weight",
                    torch.bfloat16,
                    sp_0,
                ),
                self._atomic(
                    INKLING2_W.attn_wk_dv,
                    f"{prefix}.attn.wk_dv.weight",
                    torch.bfloat16,
                    sp_kv_0,
                ),
                self._atomic(
                    INKLING2_W.attn_wv_dv,
                    f"{prefix}.attn.wv_dv.weight",
                    torch.bfloat16,
                    sp_kv_0,
                ),
                self._atomic(
                    INKLING2_W.attn_wr_du,
                    f"{prefix}.attn.wr_du.weight",
                    torch.bfloat16,
                    sp_0,
                ),
                self._atomic(
                    INKLING2_W.attn_gate_attn,
                    f"{prefix}.attn.gate_attn.weight",
                    torch.bfloat16,
                    sp_0,
                ),
                self._atomic(
                    INKLING2_W.attn_sink_proj,
                    f"{prefix}.attn.attn_sink_proj.weight",
                    torch.bfloat16,
                    sp_0,
                ),
                self._atomic(
                    INKLING2_W.attn_wo_ud,
                    f"{prefix}.attn.wo_ud.weight",
                    torch.bfloat16,
                    sp_neg1,
                ),
                self._atomic(
                    INKLING2_W.attn_q_l2_clip_scale,
                    f"{prefix}.attn.q_l2_clip.scale",
                    torch.bfloat16,
                    sp_0,
                ),
                self._atomic(
                    INKLING2_W.attn_rel_l2_clip_scale,
                    f"{prefix}.attn.rel_l2_clip.scale",
                    torch.bfloat16,
                    sp_0,
                ),
                self._atomic(
                    INKLING2_W.attn_rel_logits_proj,
                    f"{prefix}.attn.rel_logits_proj.proj",
                    torch.bfloat16,
                    sp_id,
                ),
            ]
        )

        # ---- Short convolutions (BF16) ----
        if is_local:
            weights.extend(
                [
                    self._atomic(
                        INKLING2_W.k_sconv_weight,
                        f"{prefix}.attn.k_sconv.weight",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                    self._atomic(
                        INKLING2_W.v_sconv_weight,
                        f"{prefix}.attn.v_sconv.weight",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                ]
            )
        else:
            weights.extend(
                [
                    self._atomic(
                        INKLING2_W.k_sconv_static_w,
                        f"{prefix}.attn.k_sconv.static_w",
                        torch.bfloat16,
                        sp_kv_1,
                    ),
                    self._atomic(
                        INKLING2_W.k_sconv_weight_proj,
                        f"{prefix}.attn.k_sconv.weight_proj",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                    self._atomic(
                        INKLING2_W.v_sconv_static_w,
                        f"{prefix}.attn.v_sconv.static_w",
                        torch.bfloat16,
                        sp_kv_1,
                    ),
                    self._atomic(
                        INKLING2_W.v_sconv_weight_proj,
                        f"{prefix}.attn.v_sconv.weight_proj",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                ]
            )
        weights.extend(
            [
                self._atomic(
                    INKLING2_W.attn_sconv_weight,
                    f"{prefix}.attn_sconv.weight",
                    torch.bfloat16,
                    sp_id,
                ),
                self._atomic(
                    INKLING2_W.mlp_sconv_weight,
                    f"{prefix}.mlp_sconv.weight",
                    torch.bfloat16,
                    sp_id,
                ),
            ]
        )

        # ---- Loop controllers (Mini core physical layers 6..17 only, BF16) ----
        if self._is_loop_core_layer(layer_id):
            for ctrl_name in INKLING2_W.CONTROLLER_NAMES:
                for param_name in INKLING2_W.CONTROLLER_PARAMS:
                    weights.append(
                        self._atomic(
                            INKLING2_W.controller_key(ctrl_name, param_name),
                            f"{prefix}.controllers.{ctrl_name}.{param_name}",
                            torch.bfloat16,
                            sp_id,
                        )
                    )

        # ---- MoE Router (replicated) ----
        weights.extend(
            [
                self._atomic(
                    INKLING2_W.moe_gate_weight,
                    f"{prefix}.mlp.gate.weight",
                    torch.bfloat16,
                    sp_id,
                ),
                self._atomic(
                    INKLING2_W.moe_gate_bias,
                    f"{prefix}.mlp.gate.bias",
                    torch.float32,
                    sp_id,
                ),
            ]
        )

        # ---- MoE Experts (exact native dtypes, EP-sharded dim 0, interleaved w13) ----
        if is_mxfp8:
            weight_dtype = torch.float8_e4m3fn
            scale_dtype = torch.uint8
        else:
            weight_dtype = torch.uint8
            scale_dtype = torch.float8_e4m3fn

        weights.extend(
            [
                self._expert_atomic(
                    INKLING2_W.moe_w13_weight,
                    f"{prefix}.mlp.experts.w13_weight",
                    weight_dtype,
                    supports_fastsafetensors_iteration=self._expert_tensor_supports_fastsafetensors(
                        INKLING2_W.moe_w13_weight, is_mxfp8, weight_dtype
                    ),
                ),
                self._expert_atomic(
                    INKLING2_W.moe_w13_scale,
                    f"{prefix}.mlp.experts.w13_weight_scale",
                    scale_dtype,
                ),
                self._expert_atomic(
                    INKLING2_W.moe_w2_weight,
                    f"{prefix}.mlp.experts.w2_weight",
                    weight_dtype,
                    supports_fastsafetensors_iteration=self._expert_tensor_supports_fastsafetensors(
                        INKLING2_W.moe_w2_weight, is_mxfp8, weight_dtype
                    ),
                ),
                self._expert_atomic(
                    INKLING2_W.moe_w2_scale,
                    f"{prefix}.mlp.experts.w2_weight_scale",
                    scale_dtype,
                ),
            ]
        )

        if not is_mxfp8:
            weights.extend(
                [
                    self._expert_atomic(
                        INKLING2_W.moe_w13_amax,
                        f"{prefix}.mlp.experts.w13_weight_amax",
                        torch.float32,
                    ),
                    self._atomic(
                        INKLING2_W.moe_w13_denom,
                        f"{prefix}.mlp.experts.w13_weight_outer_scale_denominator",
                        torch.float32,
                        sp_id,
                    ),
                    self._expert_atomic(
                        INKLING2_W.moe_w2_amax,
                        f"{prefix}.mlp.experts.w2_weight_amax",
                        torch.float32,
                    ),
                    self._atomic(
                        INKLING2_W.moe_w2_denom,
                        f"{prefix}.mlp.experts.w2_weight_outer_scale_denominator",
                        torch.float32,
                        sp_id,
                    ),
                ]
            )

        return weights

    def _get_weight_info(self) -> ModelWeightInfo:
        # Global weights: keep W.embedding / W.lm_head / W.final_ln_gamma as
        # standard AtomicWeight so framework hooks (lm_head_tp_size, output
        # vocab pruning, embedding TP sharding) apply transparently.
        global_weights: List[WeightModule] = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.llm.embed.weight", identity)],
                identity,
                data_type=torch.bfloat16,
            ),
            self._atomic(
                INKLING2_W.embed_norm_weight,
                "model.llm.embed_norm.weight",
                torch.bfloat16,
                sp_id,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo("model.llm.norm.weight", identity)],
                identity,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo("model.llm.unembed.weight", identity)],
                identity,
                data_type=torch.bfloat16,
            ),
            self._atomic(
                INKLING2_W.attn_res_output_query,
                "model.llm.attn_res.output_query",
                torch.float32,
                sp_id,
            ),
        ]

        if self._loop_config is not None:
            global_weights.append(
                Inkling2AtomicWeight(
                    INKLING2_W.loop_cross_pass_queries,
                    [
                        CkptWeightInfo(
                            "model.llm.middle_cycle_cross_pass_queries", identity
                        ),
                        CkptWeightInfo(
                            "model.llm.middle_cycle_cross_pass_kv_queries", identity
                        ),
                    ],
                    merge_inkling2_loop_message_queries,
                    data_type=torch.float32,
                    split_func=sp_id,
                )
            )

        layer_weights: List[List[WeightModule]] = [
            self._build_physical_layer_weights(layer_id)
            for layer_id in range(self._num_physical_layers)
        ]
        # Pad remaining logical layer slots (e.g. indices 24..47 for Mini) with
        # empty descriptor lists so ModelLoader's 0..num_layers-1 loop aligns
        # with the 48-logical-layer KV/sconv cache topology.
        if self._num_layers > self._num_physical_layers:
            layer_weights.extend(
                [] for _ in range(self._num_layers - self._num_physical_layers)
            )

        return ModelWeightInfo(layer_weights=layer_weights, weights=global_weights)
