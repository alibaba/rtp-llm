import functools
import logging
import re
import weakref
from dataclasses import dataclass

# Forward references for type hints
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import torch

from rtp_llm.config.layer_partition import local_layer_range
from rtp_llm.config.quant_config import (
    Fp8PerTensorQuantConfig,
    ModelOptFp4Config,
    QuantizationConfig,
)
from rtp_llm.model_loader.attn_weight import AttnConfig
from rtp_llm.model_loader.ffn_weight import FfnConfig, FfnWeight
from rtp_llm.model_loader.load_config import LoadConfig, LoadMethod
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CompositeWeight,
    QuantWeight,
    WeightModule,
)
from rtp_llm.ops import KvCacheDataType
from rtp_llm.utils.ckpt_file_info import CkptFileInfo
from rtp_llm.utils.database import BaseDatabase, CkptDatabase
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    WeightStyle,
    choose_available,
    identity,
    ones,
    tolerate_failed,
)
from rtp_llm.utils.weight_type import WEIGHT_TYPE

if TYPE_CHECKING:
    from rtp_llm.config.kv_cache_config import KVCacheConfig
    from rtp_llm.config.model_config import ModelConfig
    from rtp_llm.ops import HWKernelConfig, ParallelismConfig


def select_output_vocab_rows(
    ts: List[torch.Tensor],
    origin_func,
    output_vocab_ids: Tuple[int, ...],
    expected_vocab_size: int,
    expected_hidden_size: int,
) -> torch.Tensor:
    tensor = origin_func(ts)
    if tensor.dim() != 2:
        raise ValueError(
            f"output vocabulary pruning requires a 2-D LM head, got shape {tuple(tensor.shape)}"
        )
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "output vocabulary pruning requires an FP16, BF16, or FP32 LM head, "
            f"got dtype {tensor.dtype}"
        )
    if tensor.shape[1] != expected_hidden_size:
        raise ValueError(
            "output vocabulary pruning LM head hidden size mismatch: "
            f"expected {expected_hidden_size}, got {tensor.shape[1]}"
        )
    if tensor.shape[0] < expected_vocab_size:
        raise ValueError(
            "output vocabulary pruning LM head does not cover the model vocabulary: "
            f"expected at least {expected_vocab_size} rows, got {tensor.shape[0]}"
        )
    if output_vocab_ids[-1] >= tensor.shape[0]:
        raise ValueError(
            f"output token id {output_vocab_ids[-1]} exceeds LM head rows {tensor.shape[0]}"
        )
    indices = torch.tensor(output_vocab_ids, dtype=torch.long, device=tensor.device)
    return tensor.index_select(0, indices).contiguous()


class ModelWeightInfo:
    layer_weights: Union[List[WeightModule], List[List[WeightModule]]]
    weights: List[WeightModule]

    def __init__(
        self,
        weights: List[WeightModule],
        layer_weights: Union[List[WeightModule], List[List[WeightModule]]],
    ) -> None:
        self.weights = weights
        self.layer_weights = layer_weights
        if len(self.layer_weights) == 0:
            return

    def set_weight_dtype(self, dtype: torch.dtype):
        if self.layer_weights:
            for weight in self.layer_weights:
                weight.data_type = dtype

    def get_layer_weight_info(self, layer_id: int, name: str) -> Optional[WeightModule]:
        from collections import deque

        queue = deque(self.layer_weights[layer_id])

        while queue:
            weight = queue.popleft()
            if weight.name == name:
                return weight
            if isinstance(weight, CompositeWeight):
                queue.extend(weight.sub_weights)

        return None

    def to_quant_weight_info(self, quant_config: QuantizationConfig):
        if quant_config is None:
            raise ValueError("quant_config is None ")
        weights = []
        if self.weights:
            for weight in self.weights:
                weights.append(weight.create(weight, quant_config))
        layer_weights: Union[List[WeightModule], List[List[WeightModule]]] = []
        if self.layer_weights:
            for weight in self.layer_weights:
                if isinstance(weight, list):
                    layer_weight = []
                    for w in weight:
                        layer_weight.append(w.create(w, quant_config))
                    layer_weights.append(layer_weight)
                else:
                    layer_weights.append(weight.create(weight, quant_config))

        return ModelWeightInfo(weights, layer_weights)


class ModelDeployWeightInfo:

    # Environment variables read directly by this model's code that change how its weights are
    # processed (for example the MoE strategy transforming them in initialize()). Resident weights
    # put their values into the fingerprint. Config fields count only when
    # BaseModel._resident_fingerprint lists them; to_string() omits Python-only fields.
    # MOE_MEGA_SHARED_EXPERT: the fused-MoE factory then fuses the shared expert into MegaMoE.
    # RTP_LLM_FP4_GEMM_BACKEND: CudaImpl.convert_fp4_gemm_weight_params chooses the dense FP4
    # weight/scale layout (trtllm vs cutlass) during loading.
    resident_weights_env_vars: Tuple[str, ...] = (
        "MOE_MEGA_SHARED_EXPERT",
        "RTP_LLM_FP4_GEMM_BACKEND",
    )

    def validate_rl_bf16_refit(self) -> None:
        """Hook for model-specific RL BF16 in-place refit eligibility checks."""

    def rl_expand_static_target_keys(
        self, weight_name: str, entries: Mapping[str, Any]
    ) -> Tuple[set[str], set[str]]:
        """Map one static weight component onto ``(frozen_table_keys, frozen_meta_keys)``."""
        if weight_name in entries:
            return set(), {weight_name}
        return set(), set()

    def rl_frozen_source_group_target_names(self) -> frozenset[str]:
        """Return target names that form a closed optionally-frozen RL source group per layer."""
        return frozenset()

    def rl_non_vmm_target_names(self) -> frozenset[str]:
        """Return per-layer target names kept in original Torch storage outside sleepable VMM."""
        return frozenset()

    TRT_ENGINE_LAYER_WEIGHT_MAP = {
        W.pre_ln_beta: "transformer.layers.{i}.input_layernorm.bias",
        W.pre_ln_gamma: "transformer.layers.{i}.input_layernorm.weight",
        W.attn_qkv_w: "transformer.layers.{i}.attention.qkv.weight",
        W.attn_qkv_b: "transformer.layers.{i}.attention.qkv.bias",
        W.attn_qkv_s: "transformer.layers.{i}.attention.qkv.weights_scaling_factor",
        W.attn_o_w: "transformer.layers.{i}.attention.dense.weight",
        W.attn_o_b: "transformer.layers.{i}.attention.dense.bias",
        W.attn_o_s: "transformer.layers.{i}.attention.dense.weights_scaling_factor",
        W.ffn_w3: "transformer.layers.{i}.mlp.fc.weight",
        W.ffn_b3: "transformer.layers.{i}.mlp.fc.bias",
        W.ffn_s3: "transformer.layers.{i}.mlp.fc.weights_scaling_factor",
        W.ffn_w2: "transformer.layers.{i}.mlp.proj.weight",
        W.ffn_b2: "transformer.layers.{i}.mlp.proj.bias",
        W.ffn_s2: "transformer.layers.{i}.mlp.proj.weights_scaling_factor",
        W.post_ln_gamma: "transformer.layers.{i}.post_layernorm.weight",
        W.post_ln_beta: "transformer.layers.{i}.post_layernorm.bias",
    }

    TRT_ENGINE_LAYER_WEIGHT_MAP2 = {
        W.pre_ln_beta: "transformer.layers.{i}.input_layernorm.bias",
        W.pre_ln_gamma: "transformer.layers.{i}.input_layernorm.weight",
        W.attn_qkv_w: "transformer.layers.{i}.attention.qkv.weight",
        W.attn_qkv_b: "transformer.layers.{i}.attention.qkv.bias",
        W.attn_qkv_s: "transformer.layers.{i}.attention.qkv.weights_scaling_factor",
        W.attn_o_w: "transformer.layers.{i}.attention.dense.weight",
        W.attn_o_b: "transformer.layers.{i}.attention.dense.bias",
        W.attn_o_s: "transformer.layers.{i}.attention.dense.weights_scaling_factor",
        W.ffn_w1: "transformer.layers.{i}.mlp.fc.weight",
        W.ffn_b1: "transformer.layers.{i}.mlp.fc.bias",
        W.ffn_s1: "transformer.layers.{i}.mlp.fc.weights_scaling_factor",
        W.ffn_w2: "transformer.layers.{i}.mlp.proj.weight",
        W.ffn_b2: "transformer.layers.{i}.mlp.proj.bias",
        W.ffn_s2: "transformer.layers.{i}.mlp.proj.weights_scaling_factor",
        W.ffn_w3: "transformer.layers.{i}.mlp.gate.weight",
        W.ffn_b3: "transformer.layers.{i}.mlp.gate.bias",
        W.ffn_s3: "transformer.layers.{i}.mlp.gate.weights_scaling_factor",
        W.ffn_w13: [
            "transformer.layers.{i}.mlp.fc.weight",
            "transformer.layers.{i}.mlp.gate.weight",
        ],
        W.ffn_b13: [
            "transformer.layers.{i}.mlp.fc.bias",
            "transformer.layers.{i}.mlp.gate.bias",
        ],
        W.ffn_s13: [
            "transformer.layers.{i}.mlp.fc.weights_scaling_factor",
            "transformer.layers.{i}.mlp.gate.weights_scaling_factor",
        ],
        W.post_ln_gamma: "transformer.layers.{i}.post_layernorm.weight",
        W.post_ln_beta: "transformer.layers.{i}.post_layernorm.bias",
    }

    def __init__(
        self,
        model_config: "ModelConfig",
        parallelism_config: "ParallelismConfig",
        hw_kernel_config: "HWKernelConfig",
        kv_cache_config: "KVCacheConfig",
        merge_lora: bool = False,
        **kwargs,
    ):
        """Initialize ModelDeployWeightInfo with independent configuration objects."""
        self.model_config = model_config
        self.layer_range = local_layer_range(model_config, parallelism_config)
        self.merge_lora = merge_lora
        # Model-specific descriptor builders may use the serving role to retain
        # only tensors reachable by a role-specialized execution graph.
        self.role_type = getattr(parallelism_config, "role_type", None)

        self._use_swizzleA = hw_kernel_config.use_swizzleA
        self._use_qk_norm = model_config.qk_norm
        self._hidden_size = model_config.hidden_size
        # inter_size is now accessed from model config when needed, not stored
        self._quant_algo = model_config.quant_algo
        self._head_num = model_config.attn_config.head_num
        self._head_num_kv = model_config.attn_config.kv_head_num

        self.tp_size = parallelism_config.get_attn_tp_size()
        self.tp_rank = parallelism_config.get_attn_tp_rank()

        self.ep_size = parallelism_config.ep_size
        self.ep_rank = parallelism_config.ep_rank
        self.dp_size = parallelism_config.dp_size
        self.dp_rank = parallelism_config.dp_rank
        self.pp_size = parallelism_config.pp_size
        self.pp_rank = parallelism_config.pp_rank
        local_world_size = parallelism_config.local_world_size
        if self.pp_size > 1:
            # An EP group is ep_size contiguous world ranks starting at
            # world_rank - ep_rank; count the machines it actually spans.
            group_base = parallelism_config.world_rank - self.ep_rank
            num_nodes = (
                (group_base + self.ep_size - 1) // local_world_size
                - group_base // local_world_size
                + 1
            )
        else:
            num_nodes = parallelism_config.world_size // local_world_size
        self.num_nodes = num_nodes
        self.ffn_tp_rank = parallelism_config.get_ffn_tp_rank()
        self.ffn_tp_size = parallelism_config.get_ffn_tp_size()

        self._size_per_head = model_config.attn_config.size_per_head
        if self._head_num_kv == -1:
            self._head_num_kv = self._head_num
        self._quant_config = model_config.quant_config
        self.is_sparse = model_config.attn_config.is_sparse

        # Calculate align_size and moe_align_size
        # These will be used by padding functions to compute padding dynamically
        # align_size should be 0 if no quantization and no swizzleA
        if self._quant_algo.isQuant() or self._use_swizzleA:
            if self._quant_algo.isGroupwise():
                self._align_size = self.tp_size * self._quant_algo.getGroupSize()
                self._moe_align_size = self._quant_algo.getGroupSize()
            else:
                self._align_size = self.tp_size * 64
                self._moe_align_size = 64
                if self._quant_algo.isFp8PTPC():
                    self._moe_align_size = 256
        else:
            # No quantization and no swizzleA: no padding needed
            self._align_size = 0
            self._moe_align_size = 64  # Keep moe_align_size for other uses

        # For MoE, adjust moe_align_size for padding if needed
        if self._quant_algo.isQuant():
            self._moe_align_size_for_padding = self._moe_align_size
        else:
            self._moe_align_size_for_padding = 8

        logging.info(
            f"Calculated align_size: {self._align_size}, "
            f"moe_align_size: {self._moe_align_size}, "
            f"moe_align_size_for_padding: {self._moe_align_size_for_padding}"
        )
        self._num_layers = model_config.num_layers
        self._has_prefix_encoder = False
        self._src_quantization_bit = model_config.src_quantization_bit

        self._is_gated_activation = model_config.isGatedActivation()
        self.expert_num_ = model_config.expert_num
        self.moe_n_group_ = model_config.moe_n_group
        self.enable_eplb_ = model_config.eplb_config.enable_eplb()
        self.phy_exp_num_ = model_config.eplb_config.phy_exp_num(
            model_config.expert_num
        )
        self.moe_k_ = model_config.moe_k
        self.moe_layer_index_ = model_config.moe_layer_index
        self.moe_style_ = model_config.moe_style

        self.tie_word_embeddings = model_config.tie_word_embeddings
        self.enable_fp32_lm_head = model_config.enable_fp32_lm_head
        self.output_vocab_ids = tuple(model_config.output_vocab_ids)
        self.weight_style = WeightStyle.NONE

        # for mla
        self.kv_lora_rank = model_config.attn_config.kv_lora_rank
        self.nope_head_dim = model_config.attn_config.nope_head_dim
        self.rope_head_dim = model_config.attn_config.rope_head_dim
        self.v_head_dim = model_config.attn_config.v_head_dim

        # for moe
        self._moe_pure_tp_mode = (
            self.tp_size > 1 and self.dp_size == 1 and self.ep_size == 1
        )

        self.gen_dummy_reciprocal = (
            model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8
            and not isinstance(
                model_config.quant_config, (Fp8PerTensorQuantConfig, ModelOptFp4Config)
            )
            and not model_config.attn_config.use_mla
        )

        self.is_attn_model = False

        # for global weights: [lm_head]
        self.lm_head_tp_size = parallelism_config.tp_size
        self.lm_head_tp_rank = parallelism_config.tp_rank

    @property
    def support_lora(self):
        return False

    @property
    def attn_config(self):
        attn_config = AttnConfig(
            hidden_size=self._hidden_size,
            size_per_head=self._size_per_head,
            head_num=self._head_num,
            head_num_kv=self._head_num_kv,
        )
        return attn_config

    @property
    def ffn_config(self):
        # FfnConfig uses align_size for dynamic padding calculation
        ffn_config = FfnConfig(
            is_gated_activation=self._is_gated_activation,
            align_size=self._align_size,
            is_moe=False,
        )
        return ffn_config

    def get_weight_info(self) -> ModelWeightInfo:
        weight_info = self._get_weight_info()
        # avoid circular import

        if self.output_vocab_ids and self.weight_style != WeightStyle.NONE:
            raise ValueError(
                "output vocabulary pruning does not support special checkpoint weight styles"
            )

        if weight_info.layer_weights and not isinstance(
            weight_info.layer_weights[0], List
        ):
            layer_weights = []
            for _ in range(self._num_layers):
                layer_weights.append(weight_info.layer_weights)
            weight_info.layer_weights = layer_weights

        if self.weight_style != WeightStyle.NONE:
            logging.info("fix weight style")
            weight_info = self._fix_weight_style_layer_weight(weight_info)

        logging.info("fix merge_w13")
        weight_info = self._fix_merge_w1_w3(weight_info)

        if self.gen_dummy_reciprocal:
            weight_info = self._add_attention_output_static_quant_reciprocal(
                weight_info
            )

        if self._quant_algo is not None and self._quant_algo.isQuant():
            weight_info = weight_info.to_quant_weight_info(self._quant_config)

        if self.output_vocab_ids:
            weight_info = ModelWeightInfo(
                list(weight_info.weights), weight_info.layer_weights
            )
            self._validate_output_vocab_sources(weight_info)

        if self.tie_word_embeddings:
            logging.info("fix tie_word_embeddings")
            weight_info = self._fix_tie_lm_head(weight_info)

        if self.enable_fp32_lm_head and not self.output_vocab_ids:
            weight_info = self._fix_fp32_lm_head(weight_info)

        if self.output_vocab_ids:
            weight_info = self._replace_output_vocab_lm_head(weight_info)

        return weight_info

    def _get_single_global_weight(
        self, weight_info: ModelWeightInfo, name: str
    ) -> WeightModule:
        matches = [weight for weight in weight_info.weights if weight.name == name]
        if len(matches) != 1:
            raise ValueError(
                "output vocabulary pruning requires exactly one "
                f"{name} descriptor, got {len(matches)}"
            )
        return matches[0]

    def _validate_plain_output_weight(
        self, weight: WeightModule, source_name: str
    ) -> AtomicWeight:
        if type(weight) is not AtomicWeight:
            raise ValueError(
                "output vocabulary pruning only supports an exact plain AtomicWeight "
                f"for {source_name}, got {type(weight).__name__}"
            )
        if weight.weight_style != WeightStyle.NONE:
            raise ValueError(
                "output vocabulary pruning does not support "
                f"{source_name} weight style {weight.weight_style}"
            )
        if (
            weight.is_lora
            or weight.lora_a_process_func is not None
            or weight.lora_b_process_func is not None
            or weight.lora_a_split_func is not None
            or weight.lora_b_split_func is not None
        ):
            raise ValueError(
                f"output vocabulary pruning does not support LoRA on {source_name}"
            )
        return weight

    def _validate_output_vocab_sources(self, weight_info: ModelWeightInfo) -> None:
        if self.model_config.has_lm_head_bias or any(
            weight.name == W.lm_head_b for weight in weight_info.weights
        ):
            raise ValueError("output vocabulary pruning does not support LM head bias")

        lm_head = self._get_single_global_weight(weight_info, W.lm_head)
        self._validate_plain_output_weight(lm_head, W.lm_head)
        if self.tie_word_embeddings:
            embedding = self._get_single_global_weight(weight_info, W.embedding)
            self._validate_plain_output_weight(embedding, W.embedding)
            if len(lm_head.weights) != 1 or len(embedding.weights) != 1:
                raise ValueError(
                    "output vocabulary pruning tied LM head requires exactly one "
                    "checkpoint source for both LM head and embedding"
                )

    def _replace_output_vocab_lm_head(
        self, weight_info: ModelWeightInfo
    ) -> ModelWeightInfo:
        lm_head = self._validate_plain_output_weight(
            self._get_single_global_weight(weight_info, W.lm_head), W.lm_head
        )
        replacement = AtomicWeight(
            W.lm_head,
            list(lm_head.weights),
            functools.partial(
                select_output_vocab_rows,
                origin_func=lm_head.process_fun,
                output_vocab_ids=self.output_vocab_ids,
                expected_vocab_size=self.model_config.vocab_size,
                expected_hidden_size=self._hidden_size,
            ),
            data_type=(
                torch.float32 if self.enable_fp32_lm_head else lm_head.data_type
            ),
        )
        lm_head_index = weight_info.weights.index(lm_head)
        weight_info.weights[lm_head_index] = replacement
        return weight_info

    def _fix_weight_style_layer_weight(self, origin_weight_info: ModelWeightInfo):
        global_weights = []
        m1 = (
            {
                W.embedding: "transformer.vocab_embedding.weight",
                W.lm_head: "lm_head.weight",
                W.final_ln_gamma: "transformer.ln_f.weight",
            }
            if self.weight_style == WeightStyle.TRT_ENGINE
            else {}
        )

        def __update_weight_style(weight: WeightModule, name_map: Dict[str, str]):
            if isinstance(weight, AtomicWeight):
                weight.weight_style = self.weight_style
                if weight.name in name_map:
                    if len(weight.weights) == 1:
                        weight.weights[0].name = name_map[weight.name]
                    elif weight.name in [W.attn_qkv_b, W.attn_qkv_w]:
                        weight.weights = [CkptWeightInfo(name_map[weight.name])]
                        weight.process_fun = identity
                        logging.error(
                            f"{weight.name} have many weight, maybe cause bug {weight.weights}"
                        )
                    elif weight.name in [W.ffn_w13, W.ffn_b13, W.ffn_s13]:
                        weight.weights[0].name = name_map[weight.name][0]
                        weight.weights[1].name = name_map[weight.name][1]
                    elif len(weight.weights) >= 2:
                        raise ValueError(
                            f"{weight.name} should have only one or zero weight, {weight.weights}"
                        )
                    logging.info(
                        f"update weight style for {weight.name}: {weight.weights[0].name}"
                    )
            elif isinstance(weight, CompositeWeight):
                weight.weight_style = self.weight_style
                for _, sub_weight in weight.sub_weights.items():
                    __update_weight_style(sub_weight, name_map)

        for _, weight in enumerate(origin_weight_info.weights):
            __update_weight_style(weight, m1)
            global_weights.append(weight)
        origin_weight_info.weights = global_weights

        layer_weights = []
        for weights in origin_weight_info.layer_weights:
            ffn_weight = [weight for weight in weights if weight.name == W.ffn]
            assert len(ffn_weight) == 1
            if (
                ffn_weight[0].w1 is not None or ffn_weight[0].w13 is not None
            ) and self.weight_style == WeightStyle.TRT_ENGINE:
                m2 = self.TRT_ENGINE_LAYER_WEIGHT_MAP2
            elif self.weight_style == WeightStyle.TRT_ENGINE:
                m2 = self.TRT_ENGINE_LAYER_WEIGHT_MAP
            else:
                m2 = {}

            fix_weight = []
            for weight in weights:
                __update_weight_style(weight, m2)
                fix_weight.append(weight)
            layer_weights.append(fix_weight)

        origin_weight_info.layer_weights = layer_weights
        logging.info(f"fix weight style {origin_weight_info.layer_weights[0]}")
        return origin_weight_info

    def _add_attention_output_static_quant_reciprocal(
        self, origin_weight_info: ModelWeightInfo
    ):
        for weights in origin_weight_info.layer_weights:
            # Hybrid models (Qwen3-Next / Qwen3.5) build linear-attention layers
            # without attn_o_w, and those layers never consume the scale.
            if not any(weight.name == W.attn_o_w for weight in weights):
                continue
            weights.append(
                AtomicWeight(
                    W.attention_output_static_quant_reciprocal,
                    [],
                    ones,
                    torch.float32,
                )
            )
            logging.info(
                f"append attention_output_static_quant_reciprocal {weights[-1]}"
            )
        return origin_weight_info

    def _fix_merge_w1_w3(self, origin_weight_info: ModelWeightInfo):
        if len(origin_weight_info.layer_weights) == 0:
            return origin_weight_info

        def __update_weight_config(weight: WeightModule):
            if isinstance(weight, FfnWeight):
                logging.info(f"src_weights: {weight}")
                params = weight.extract_params(weight.__class__, weight, None)
                return weight.__class__(**params)
            else:
                return weight

        layer_weights = []
        for weights in origin_weight_info.layer_weights:
            fix_weight = []
            for weight in weights:
                fix_weight.append(__update_weight_config(weight))
            layer_weights.append(fix_weight)

        origin_weight_info.layer_weights = layer_weights
        logging.info(
            f"fix weight config when need_merge_w13 {origin_weight_info.layer_weights[0]}"
        )
        return origin_weight_info

    def _fix_fp32_lm_head(self, origin_weight_info: ModelWeightInfo) -> ModelWeightInfo:
        for weight in origin_weight_info.weights:
            if isinstance(weight, AtomicWeight) and weight.name == W.lm_head:
                weight.data_type = torch.float32
                break
        return origin_weight_info

    def _fix_tie_lm_head(self, origin_weight_info: ModelWeightInfo) -> ModelWeightInfo:
        word_emb_idx = -1
        word_emb = None
        lm_head_idx = -1
        lm_head = None
        for idx, weight in enumerate(origin_weight_info.weights):
            if weight.name == W.embedding:
                word_emb_idx = idx
                word_emb = weight
            elif weight.name == W.lm_head:
                lm_head = weight
                lm_head_idx = idx
        if not lm_head or not word_emb:
            return origin_weight_info

        assert len(lm_head.weights) == 1 and len(word_emb.weights) == 1
        lm_head_ckpt_weigth_infos = [
            CkptWeightInfo(
                w.name, functools.partial(tolerate_failed, origin_func=w.merge_fun)
            )
            for w in lm_head.weights
        ]
        lm_head_ckpt_weigth_infos.extend(
            [
                CkptWeightInfo(
                    w.name, functools.partial(tolerate_failed, origin_func=w.merge_fun)
                )
                for w in word_emb.weights
            ]
        )
        lm_head_merge_funcs = [lm_head.process_fun, word_emb.process_fun]
        lm_head = AtomicWeight(
            W.lm_head,
            lm_head_ckpt_weigth_infos,
            functools.partial(choose_available, origin_func_list=lm_head_merge_funcs),
        )
        origin_weight_info.weights[lm_head_idx] = lm_head
        return origin_weight_info

    def _get_weight_info(self) -> ModelWeightInfo:
        raise NotImplementedError()

    def create_model_weight_info(self, database: BaseDatabase) -> ModelWeightInfo:
        if isinstance(database, CkptDatabase) and not database.is_ft_style:
            self.process_meta_from_ckpt(database.pretrain_file_list)
            self.process_meta_from_ckpt(database.finetune_file_list)
            weight_info = self.get_weight_info()
            self._filter_ckpt_files_by_weight_info(database, weight_info)
            return weight_info
        elif database.is_ft_style:
            if self.output_vocab_ids:
                raise ValueError(
                    "output vocabulary pruning does not support pre-sharded FT checkpoints"
                )
            return None
        else:
            raise Exception("Unknown database class")

    @staticmethod
    def _ckpt_tensor_name_to_regex(tensor_name: str) -> re.Pattern[str]:
        placeholder_pattern = re.compile(r"\{[^{}]+\}")
        pattern_parts = []
        pos = 0
        for match in placeholder_pattern.finditer(tensor_name):
            pattern_parts.append(re.escape(tensor_name[pos : match.start()]))
            pattern_parts.append(r"\d+")
            pos = match.end()
        pattern_parts.append(re.escape(tensor_name[pos:]))
        return re.compile(r"^" + "".join(pattern_parts) + r"$")

    @classmethod
    def _collect_ckpt_tensor_name_regexes(
        cls, weight_info: ModelWeightInfo
    ) -> List[re.Pattern[str]]:
        tensor_names = set()

        def collect_from_weight(weight: WeightModule):
            for component in weight.get_components():
                for ckpt_weight in getattr(component, "weights", []) or []:
                    if ckpt_weight.name:
                        tensor_names.add(ckpt_weight.name)
                # QuantWeight.get_components() returns [self] without recursing
                # into sub_weights, so recurse manually to reach nested weights.
                if (
                    isinstance(component, QuantWeight)
                    and hasattr(component, "sub_weights")
                    and isinstance(component.sub_weights, dict)
                ):
                    for sub_weight in component.sub_weights.values():
                        collect_from_weight(sub_weight)

        for weight in weight_info.weights or []:
            collect_from_weight(weight)

        for layer_weights in weight_info.layer_weights or []:
            if isinstance(layer_weights, list):
                for weight in layer_weights:
                    collect_from_weight(weight)
            else:
                collect_from_weight(layer_weights)

        return [
            cls._ckpt_tensor_name_to_regex(tensor_name)
            for tensor_name in sorted(tensor_names)
        ]

    def _filter_ckpt_files_by_weight_info(
        self, database: CkptDatabase, weight_info: ModelWeightInfo
    ):
        required_tensor_patterns = self._collect_ckpt_tensor_name_regexes(weight_info)
        database.filter_by_tensor_name_regexes(required_tensor_patterns)

    def create_dynamic_weights(self) -> List[AtomicWeight]:
        dynamic_weights = []
        rope_w = self._create_rope_w()
        if rope_w:
            dynamic_weights.append(rope_w)
        return dynamic_weights

    def _create_rope_w(self) -> List[AtomicWeight]:
        return None

    def process_meta_from_ckpt(self, ckpt_metas: List[CkptFileInfo]):
        if len(ckpt_metas) == 0:
            return
        # call subclass process_meta
        meta_dicts = [ckpt_file.get_metadata() for ckpt_file in ckpt_metas]
        weight_keys = set(
            functools.reduce(
                lambda x, y: x + y, [list(meta.keys()) for meta in meta_dicts], []
            )
        )
        self._process_meta(meta_dicts, weight_keys)

    def _process_meta(self, meta_dict, weight_keys):
        pass

    def _get_layer_start_end_id(self) -> Tuple[int, int]:
        raise NotImplementedError()

    @staticmethod
    def _contains(keys: List[str], val: str):
        for key in keys:
            if val in key:
                return True
        return False

    @staticmethod
    def _exist(keys: List[str], val: str):
        for key in keys:
            if val == key:
                return True
        return False

    def create_load_config(
        self,
        compute_dtype: torch.dtype,
        database: BaseDatabase,
        phy2log: Optional[List[List[int]]] = None,
        exported_device: Optional[Any] = None,
        force_cpu_load_weights: bool = False,
        moe_pure_tp_preshard: bool = False,
    ):
        merge_lora = False

        if not database.is_ft_style:
            merge_lora = database.has_lora() and self.merge_lora

        if database.has_lora() and not self.support_lora:
            raise Exception(
                f"current weights_info: {self.__class__} not support lora, but database has lora"
            )

        if database.is_ft_style and database.ft_weight_params:
            # check ft_style ParallelInfo is match weight's ParallelInfo
            src_tp_size = int(database.ft_weight_params.get("TP_SIZE", self.tp_size))
            src_dp_size = int(database.ft_weight_params.get("DP_SIZE", self.dp_size))
            src_ep_size = int(database.ft_weight_params.get("EP_SIZE", self.ep_size))
            if (
                src_tp_size != self.tp_size
                or src_dp_size != self.dp_size
                or src_ep_size != self.ep_size
            ):
                raise ValueError(
                    f"ft_style parallelism is not match weight's parallelism,"
                    + f"tp_size: {src_tp_size} vs {self.tp_size}, dp_size: {src_dp_size} vs {self.dp_size}, ep_size: {src_ep_size} vs {self.ep_size}"
                )

        load_config = LoadConfig(
            database=database,
            num_layers=self._num_layers,
            hidden_size=self._hidden_size,
            head_num=self._head_num,
            head_num_kv=self._head_num_kv,
            size_per_head=self._size_per_head,
            moe_pure_tp_mode=self._moe_pure_tp_mode,
            align_size=self._align_size,
            moe_align_size=self._moe_align_size_for_padding,
            moe_layer_index=self.moe_layer_index_,
            moe_n_group=self.moe_n_group_,
            expert_num=self.expert_num_,
            enable_eplb=self.enable_eplb_,
            phy_exp_num=self.phy_exp_num_,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            layer_range=self.layer_range,
            lm_head_tp_rank=self.lm_head_tp_rank,
            lm_head_tp_size=self.lm_head_tp_size,
            num_nodes=self.num_nodes,
            ffn_tp_rank=self.ffn_tp_rank,
            ffn_tp_size=self.ffn_tp_size,
            merge_lora=merge_lora,
            compute_dtype=compute_dtype,
            quant_algo=self._quant_algo,
            bit=self._quant_algo.getWeightBits(),
            is_ft_style_weight=database.is_ft_style,
            phy2log=phy2log,  # phy2log should be set before create_load_config is called
            exported_device=exported_device,
            use_swizzleA=self._use_swizzleA,
            force_cpu_load_weights=force_cpu_load_weights,
            moe_pure_tp_preshard=moe_pure_tp_preshard,
        )
        return load_config


def normalize_scope_to_layer_id(scope: Any) -> Optional[int]:
    """Convert resident_weights ScopeKey ('global' or int) / RL layer_id (None or int) to layer_id."""
    if scope is None or scope == "global":
        return None
    if isinstance(scope, int) and not isinstance(scope, bool):
        return scope
    raise TypeError(f"unsupported weight scope {scope!r}")


def tensor_layout_signature(tensor: torch.Tensor) -> Tuple[Any, ...]:
    """Stable layout/storage identity for verifying in-place compute-target invariance."""
    storage = tensor.untyped_storage()
    return (
        int(tensor.data_ptr()),
        int(storage.data_ptr()),
        int(storage.nbytes()),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
    )


@dataclass(frozen=True)
class RefitTarget:
    """One transformed compute weight that receives streaming RL Refit writes in place.

    Holds only a weak reference to ``owner`` (never a bound method) so executors that
    reference ``ModelWeights`` cannot form reference cycles.
    """

    owner_ref: weakref.ReferenceType
    reader: Callable[[Any], torch.Tensor]
    writer: Callable[[Any, torch.Tensor], None]
    expected_signature: Tuple[Any, ...]
    post_check: Optional[Callable[[Any], None]] = None


@dataclass(frozen=True)
class ResolvedRefitTarget:
    key: Tuple[Optional[int], str]
    owner: Any
    tensor: torch.Tensor
    target: RefitTarget

    def write(self, data: torch.Tensor) -> None:
        self.target.writer(self.owner, data)

    def verify_live(self) -> torch.Tensor:
        live = self.target.reader(self.owner)
        if not isinstance(live, torch.Tensor):
            raise RuntimeError(
                f"RL refit target {self.key!r} reader did not return a torch.Tensor"
            )
        if tensor_layout_signature(live) != self.target.expected_signature:
            raise RuntimeError(
                f"RL refit target {self.key!r} lost live storage/layout identity"
            )
        return live

    def run_post_check(self) -> None:
        if self.target.post_check is not None:
            self.target.post_check(self.owner)


@dataclass(frozen=True)
class PausedInplaceViewPolicy:
    """Declares that a restart-protected dict view may be updated in place during paused RL Refit.

    Replaces monkey-patched ``_rtp_allow_paused_inplace_update`` / ``_rtp_merged_*``
    attributes on ``torch.Tensor`` objects with a weak-owner registry entry verified
    before and after the transaction.
    """

    owner_ref: weakref.ReferenceType
    view_reader: Callable[[Any], torch.Tensor]
    parent_reader: Callable[[Any], torch.Tensor]
    expected_signature: Tuple[Any, ...]
    expected_parent_storage_ptr: int
    tail_start: Optional[int] = None


class RefitTargetRegistry:
    """Per-ModelWeights registry of transformed streaming RL Refit targets and view policies."""

    def __init__(self) -> None:
        self._targets: Dict[Tuple[Optional[int], str], RefitTarget] = {}
        self._paused_inplace_views: Dict[
            Tuple[Optional[int], str], PausedInplaceViewPolicy
        ] = {}

    def register(
        self,
        scope: Any,
        name: str,
        *,
        owner: Any,
        reader: Callable[[Any], torch.Tensor],
        writer: Callable[[Any, torch.Tensor], None],
        post_check: Optional[Callable[[Any], None]] = None,
    ) -> None:
        key = (normalize_scope_to_layer_id(scope), name)
        if key in self._targets:
            raise ValueError(f"duplicate RL refit target registration for {key!r}")
        live = reader(owner)
        if not isinstance(live, torch.Tensor):
            raise TypeError(
                f"RL refit target {key!r} reader must return a torch.Tensor, got {type(live).__name__}"
            )
        self._targets[key] = RefitTarget(
            owner_ref=weakref.ref(owner),
            reader=reader,
            writer=writer,
            expected_signature=tensor_layout_signature(live),
            post_check=post_check,
        )

    def register_paused_inplace_view(
        self,
        scope: Any,
        name: str,
        *,
        owner: Any,
        view_reader: Callable[[Any], torch.Tensor],
        parent_reader: Callable[[Any], torch.Tensor],
        tail_start: Optional[int] = None,
    ) -> None:
        key = (normalize_scope_to_layer_id(scope), name)
        if key in self._paused_inplace_views:
            raise ValueError(f"duplicate paused-inplace view registration for {key!r}")
        view = view_reader(owner)
        parent = parent_reader(owner)
        if not isinstance(view, torch.Tensor) or not isinstance(parent, torch.Tensor):
            raise TypeError(
                f"paused-inplace view {key!r} readers must return torch.Tensor"
            )
        parent_ptr = int(parent.untyped_storage().data_ptr())
        if int(view.untyped_storage().data_ptr()) != parent_ptr:
            raise RuntimeError(
                f"paused-inplace view {key!r} is detached from its parent storage"
            )
        self._paused_inplace_views[key] = PausedInplaceViewPolicy(
            owner_ref=weakref.ref(owner),
            view_reader=view_reader,
            parent_reader=parent_reader,
            expected_signature=tensor_layout_signature(view),
            expected_parent_storage_ptr=parent_ptr,
            tail_start=None if tail_start is None else int(tail_start),
        )

    def allows_paused_inplace(self, layer_id: Optional[int], name: str) -> bool:
        return (layer_id, name) in self._paused_inplace_views

    def verify_paused_inplace_view(
        self,
        key: Tuple[Optional[int], str],
        live_dict_tensor: torch.Tensor,
        *,
        check_zero_tail: bool = False,
        checked_parents: Optional[set] = None,
    ) -> None:
        policy = self._paused_inplace_views.get(key)
        if policy is None:
            raise PermissionError(
                f"target {key!r} requires a service restart and cannot be updated in-place"
            )
        owner = policy.owner_ref()
        if owner is None:
            raise RuntimeError(
                f"paused-inplace view {key!r} owner was garbage-collected before refit"
            )
        view = policy.view_reader(owner)
        parent = policy.parent_reader(owner)
        if (
            tensor_layout_signature(live_dict_tensor) != policy.expected_signature
            or tensor_layout_signature(view) != policy.expected_signature
            or int(parent.untyped_storage().data_ptr())
            != policy.expected_parent_storage_ptr
        ):
            raise RuntimeError(
                f"paused-inplace view {key!r} lost storage/layout identity"
            )
        if check_zero_tail and policy.tail_start is not None:
            pid = id(parent)
            if checked_parents is None or pid not in checked_parents:
                if checked_parents is not None:
                    checked_parents.add(pid)
                if policy.tail_start < parent.shape[0] and bool(
                    (parent[policy.tail_start :] != 0).any().item()
                ):
                    raise RuntimeError(
                        f"merged view trailing padding rows became non-zero near {key!r}"
                    )

    def paused_inplace_keys(self):
        return self._paused_inplace_views.keys()

    def keys(self):
        return self._targets.keys()

    def __len__(self) -> int:
        return len(self._targets)

    def resolve_all(self) -> Dict[Tuple[Optional[int], str], ResolvedRefitTarget]:
        resolved: Dict[Tuple[Optional[int], str], ResolvedRefitTarget] = {}
        for key, target in self._targets.items():
            owner = target.owner_ref()
            if owner is None:
                raise RuntimeError(
                    f"RL refit target {key!r} owner was garbage-collected before refit"
                )
            entry = ResolvedRefitTarget(
                key=key,
                owner=owner,
                tensor=target.reader(owner),
                target=target,
            )
            entry.verify_live()
            resolved[key] = entry
        return resolved


def ensure_weight_dicts(model_weights: "ModelWeights") -> List[Any]:
    """Ensure every scope dict of ``model_weights`` is a ``WeightDict`` in place."""
    from rtp_llm.resident_weights.store import GLOBAL_SCOPE
    from rtp_llm.resident_weights.weights import WeightDict

    dicts = []
    for scope in list(range(len(model_weights.weights))) + [GLOBAL_SCOPE]:
        current = (
            model_weights.global_weights
            if scope == GLOBAL_SCOPE
            else model_weights.weights[scope]
        )
        if not isinstance(current, WeightDict):
            wrapped = WeightDict(scope, current)
            if scope == GLOBAL_SCOPE:
                model_weights.global_weights = wrapped
            else:
                model_weights.weights[scope] = wrapped
            current = wrapped
        dicts.append(current)
    return dicts


def register_refit_target(
    weight_dict: Mapping[str, torch.Tensor],
    name: str,
    *,
    owner: Any,
    reader: Callable[[Any], torch.Tensor],
    writer: Callable[[Any, torch.Tensor], None],
    post_check: Optional[Callable[[Any], None]] = None,
) -> bool:
    """Register a transformed streaming RL Refit target if ``weight_dict`` has an RL registry."""
    registry = getattr(weight_dict, "refit_registry", None)
    if registry is None:
        return False
    scope = getattr(weight_dict, "scope", "global")
    registry.register(
        scope,
        name,
        owner=owner,
        reader=reader,
        writer=writer,
        post_check=post_check,
    )
    return True


def register_paused_inplace_view(
    weight_dict: Mapping[str, torch.Tensor],
    name: str,
    *,
    owner: Any,
    view_reader: Callable[[Any], torch.Tensor],
    parent_reader: Callable[[Any], torch.Tensor],
    tail_start: Optional[int] = None,
) -> bool:
    """Register a paused-inplace dict view policy when ``weight_dict`` has an RL registry."""
    registry = getattr(weight_dict, "refit_registry", None)
    if registry is None:
        return False
    scope = getattr(weight_dict, "scope", "global")
    registry.register_paused_inplace_view(
        scope,
        name,
        owner=owner,
        view_reader=view_reader,
        parent_reader=parent_reader,
        tail_start=tail_start,
    )
    return True


class ModelWeights:
    def __init__(self, num_layers: int, device: str, dtype: torch.dtype):
        self.device = device
        self.weights: List[Dict[str, torch.Tensor]] = [{} for _ in range(num_layers)]
        self.global_weights: Dict[str, torch.Tensor] = {}
        self._dtype = dtype
        # Converted model-local compute weights can outlive their checkpoint
        # tensors. Keep only metadata here so updates cannot recreate or write
        # an obsolete source allocation after it has been retired.
        self._retired_weights = {}
        self._rl_refit_registry: Optional[RefitTargetRegistry] = None

    def bind_rl_refit_registry(self) -> RefitTargetRegistry:
        """Bind a per-ModelWeights streaming RL refit registry onto all WeightDicts."""
        if self._rl_refit_registry is None:
            self._rl_refit_registry = RefitTargetRegistry()
        for weight_dict in ensure_weight_dicts(self):
            weight_dict.bind_refit_registry(self._rl_refit_registry)
        return self._rl_refit_registry

    def get_refit_registry(self) -> Optional[RefitTargetRegistry]:
        return getattr(self, "_rl_refit_registry", None)

    def set_layer_weight(self, layer_id: int, name: str, tensor: torch.Tensor):
        self.weights[layer_id][name] = tensor

    def assert_weight_update_supported(self, layer_id, name: str):
        if (layer_id, name) in getattr(self, "_retired_weights", {}):
            raise PermissionError(
                f"weight {name!r} was converted to a model-local compute format; "
                "a service restart is required to update it"
            )

    def retire_weight(self, layer_id, name: str):
        """Release an initialization-only source after its consumers detach.

        Model-specific callers must first remove every actual source consumer;
        this method never resizes storage, migrates tensors or frees aliases.
        """
        entries = self.global_weights if layer_id is None else self.weights[layer_id]
        tensor = entries[name]
        self._retired_weights[(layer_id, name)] = (
            tuple(tensor.shape),
            str(tensor.dtype),
            str(tensor.device),
        )
        del entries[name]

    def update_layer_weight(
        self,
        layer_id: int,
        name: str,
        data: torch.Tensor,
        *,
        allow_paused_inplace: bool = False,
    ):
        if not isinstance(layer_id, int):
            raise TypeError(
                f"Invalid 'layer_id' type. Expected an integer, but received {type(layer_id).__name__}.\n"
                "Please ensure 'layer_id' is an integer representing the layer index."
            )
        if layer_id < 0 or layer_id >= len(self.weights):
            raise ValueError(
                f"Invalid 'layer_id'. It is out of the valid range for the model's weights.\n"
                f"Received 'layer_id': {layer_id}\n"
                f"Valid 'layer_id' range: 0 to {len(self.weights) - 1} (inclusive)."
            )
        if not isinstance(data, torch.Tensor):
            raise TypeError(
                f"Invalid 'data' type for layer weight. Expected 'torch.Tensor', "
                f"but received {type(data).__name__}.\n"
                "Please provide the weight data as a PyTorch tensor."
            )
        self.assert_weight_update_supported(layer_id, name)
        layer_weight_dict: dict[str, torch.Tensor] = self.weights[layer_id]
        if name not in layer_weight_dict:
            raise KeyError(
                f"Weight name '{name}' not found within layer {layer_id}.\n"
                f"Available weights in layer {layer_id}: {list(layer_weight_dict.keys())}\n"
                "Please check the provided weight 'name'."
            )
        ori_tensor = layer_weight_dict[name]
        registry = self.get_refit_registry()
        if getattr(ori_tensor, "_rtp_requires_restart_for_update", False) and not (
            allow_paused_inplace
            and registry is not None
            and registry.allows_paused_inplace(layer_id, name)
        ):
            raise PermissionError(
                f"shared projection {name!r} requires a service restart to update"
            )
        self.check_data(
            ori_tensor, data
        )  # This will raise errors if shape, device, or dtype mismatch
        with torch.inference_mode():
            ori_tensor.copy_(data.to(ori_tensor.device))

    def set_global_weight(self, name: str, tensor: torch.Tensor):
        self.global_weights[name] = tensor

    def get_global_weight_or_none(self, name: str):
        return self.global_weights.get(name, None)

    def get_global_weight(self, name: str) -> torch.Tensor:
        return self.global_weights[name]

    def update_global_weight(
        self,
        name: str,
        data: torch.Tensor,
        *,
        allow_paused_inplace: bool = False,
    ):
        if not isinstance(name, str):
            raise TypeError(
                f"Invalid 'name' type. Expected a string, but received {type(name).__name__}.\n"
                "Please provide the name of the global weight as a string."
            )
        self.assert_weight_update_supported(None, name)
        if name not in self.global_weights:
            raise KeyError(
                f"Global weight with name '{name}' not found.\n"
                f"Available global weights: {list(self.global_weights.keys())}\n"
                "Please check the provided global weight name."
            )
        if not isinstance(data, torch.Tensor):
            raise TypeError(
                f"Invalid tensor type found in the provided 'data' dictionary. "
                f"Expected 'torch.Tensor', but found {type(data).__name__}.\n"
                "If 'data' is a dictionary, its values must be PyTorch tensors."
            )
        original_global_tensor = self.global_weights[name]
        registry = self.get_refit_registry()
        if getattr(
            original_global_tensor, "_rtp_requires_restart_for_update", False
        ) and not (
            allow_paused_inplace
            and registry is not None
            and registry.allows_paused_inplace(None, name)
        ):
            raise PermissionError(
                f"global weight {name!r} requires a service restart to update"
            )
        # Use the check_data method to validate shape, device, and dtype
        self.check_data(original_global_tensor, data)
        with torch.inference_mode():
            original_global_tensor.copy_(data.to(original_global_tensor.device))

    def steal_global_weight(self, name: str):
        if name not in self.global_weights:
            return None
        tensor = self.global_weights[name]
        del self.global_weights[name]
        return tensor

    @property
    def dtype(self):
        return self._dtype

    @staticmethod
    def layer_weight_prefix(tp_rank: int, dp_rank: int, ep_rank: int):
        return f"rank_{tp_rank:02d}_{dp_rank:02d}_{ep_rank:02d}.layers."

    @staticmethod
    def global_weight_prefix(tp_rank: int, dp_rank: int, ep_rank: int):
        return f"rank_{tp_rank:02d}_{dp_rank:02d}_{ep_rank:02d}.global."

    def check_data(self, ori_tensor: torch.Tensor, update_tensor: torch.Tensor):
        if ori_tensor.shape != update_tensor.shape:
            raise ValueError(
                "Input error: The shape of your input tensor does not match the original tensor.\n"
                f"Input tensor shape: {update_tensor.shape}\n"
                f"Original tensor shape: {ori_tensor.shape}"
            )
        if ori_tensor.device != update_tensor.device:
            raise ValueError(
                "Input error: The device of your input tensor does not match the original tensor.\n"
                f"Input tensor device: {update_tensor.device}\n"
                f"Original tensor device: {ori_tensor.device}"
            )
        if ori_tensor.dtype != update_tensor.dtype:
            raise ValueError(
                "Input error: The data type of your input tensor does not match the original tensor.\n"
                f"Input tensor dtype: {update_tensor.dtype}\n"
                f"Original tensor dtype: {ori_tensor.dtype}"
            )
