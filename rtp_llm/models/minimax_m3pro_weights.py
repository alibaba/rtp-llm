"""MiniMax-M3Pro text checkpoint mapping for the RTP-LLM weight loader."""

from __future__ import annotations

from typing import Any, List

import torch

from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.weight_module import AtomicWeight, CustomAtomicWeight
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    stack_,
    stack_moe_w1,
    transpose,
)

IDX_Q_WEIGHT = "minimax_m3pro.index_q_weight"
IDX_K_WEIGHT = "minimax_m3pro.index_k_weight"
IDX_Q_SCALE = "minimax_m3pro.index_q_scale"
IDX_K_SCALE = "minimax_m3pro.index_k_scale"
IDX_Q_NORM = "minimax_m3pro.index_q_norm"
IDX_K_NORM = "minimax_m3pro.index_k_norm"
RAW_Q_NORM = "minimax_m3pro.raw_q_norm"
RAW_K_NORM = "minimax_m3pro.raw_k_norm"
MAIN_Q_WEIGHT = "minimax_m3pro.q_weight"
MAIN_K_WEIGHT = "minimax_m3pro.k_weight"
MAIN_O_WEIGHT = "minimax_m3pro.o_weight"
MAIN_Q_SCALE = "minimax_m3pro.q_scale"
MAIN_K_SCALE = "minimax_m3pro.k_scale"
MAIN_O_SCALE = "minimax_m3pro.o_scale"
INDEX_COMPRESS_QUERY = "minimax_m3pro.index_compress_query"
DENSE_GATE_WEIGHT = "minimax_m3pro.dense_gate_weight"
DENSE_UP_WEIGHT = "minimax_m3pro.dense_up_weight"
DENSE_DOWN_WEIGHT = "minimax_m3pro.dense_down_weight"
DENSE_GATE_SCALE = "minimax_m3pro.dense_gate_scale"
DENSE_UP_SCALE = "minimax_m3pro.dense_up_scale"
DENSE_DOWN_SCALE = "minimax_m3pro.dense_down_scale"


def add_unit_offset(tensors: List[torch.Tensor]) -> torch.Tensor:
    return (tensors[0] + 1.0).contiguous()


def stack_w13_global_scales(tensors: List[torch.Tensor]) -> torch.Tensor:
    if len(tensors) % 2:
        raise ValueError("NVFP4 w13 scales must be up/gate pairs")
    half = len(tensors) // 2
    up = torch.stack([t.reshape(()) for t in tensors[:half]])
    gate = torch.stack([t.reshape(()) for t in tensors[half:]])
    return torch.stack([up, gate], dim=1).contiguous()


class M3ProPackedMoeWeight(MoeAtomicWeight):
    """Keep checkpoint NVFP4 bytes/scales intact for the model-owned executor."""

    is_prepacked_nvfp4 = True

    def _postprocess(self, tensor, device, load_config):
        raw = tensor.get(self.name) if isinstance(tensor, dict) else tensor
        return {self.name: raw}


class MiniMaxM3ProWeight(ModelDeployWeightInfo):
    """Map the checkpoint without inventing an independent V projection."""

    prefix = "language_model."

    def _process_meta(self, meta_dict: Any, weight_keys: List[str]) -> None:
        keys = set(weight_keys)
        for key in (
            f"{self.prefix}model.embed_tokens.weight",
            f"{self.prefix}model.norm.weight",
            f"{self.prefix}lm_head.weight",
        ):
            if key not in keys:
                raise ValueError(f"MiniMax-M3Pro missing checkpoint tensor {key}")
        for layer in range(self._num_layers):
            root = f"{self.prefix}model.layers.{layer}."
            required = (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.q_proj.weight_scale_inv",
                "self_attn.k_proj.weight",
                "self_attn.k_proj.weight_scale_inv",
                "self_attn.o_proj.weight",
                "self_attn.o_proj.weight_scale_inv",
                "self_attn.index_q_proj.weight",
                "self_attn.index_q_proj.weight_scale_inv",
                "self_attn.index_k_proj.weight",
                "self_attn.index_k_proj.weight_scale_inv",
                "self_attn.index_compress_query",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.index_q_norm.weight",
                "self_attn.index_k_norm.weight",
            )
            for suffix in required:
                if root + suffix not in keys:
                    raise ValueError(
                        f"MiniMax-M3Pro missing checkpoint tensor {root + suffix}"
                    )
            if root + "self_attn.v_proj.weight" in keys:
                raise ValueError(
                    "MiniMax-M3Pro does not use an independent V projection"
                )
            dense_root = root + (
                "block_sparse_moe.shared_experts."
                if layer in self.moe_layer_index_
                else "mlp."
            )
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for suffix in ("weight", "weight_scale_inv"):
                    key = dense_root + projection + "." + suffix
                    if key not in keys:
                        raise ValueError(
                            f"MiniMax-M3Pro missing checkpoint tensor {key}"
                        )
            if layer in self.moe_layer_index_:
                moe_root = root + "block_sparse_moe."
                for suffix in ("gate.weight", "e_score_correction_bias"):
                    key = moe_root + suffix
                    if key not in keys:
                        raise ValueError(
                            f"MiniMax-M3Pro missing checkpoint tensor {key}"
                        )
                for expert in range(self.expert_num_):
                    for projection in ("w1", "w2", "w3"):
                        for suffix in (
                            "weight_packed",
                            "weight_scale",
                            "weight_global_scale",
                            "input_global_scale",
                        ):
                            key = f"{moe_root}experts.{expert}.{projection}.{suffix}"
                            if key not in keys:
                                raise ValueError(
                                    f"MiniMax-M3Pro missing checkpoint tensor {key}"
                                )

    def _get_hf_layer_weight_info(self, layer_id: int):
        root = self.prefix + "model.layers.{i}."
        attn_root = root + "self_attn."
        result = [
            AtomicWeight(
                W.pre_ln_gamma,
                [CkptWeightInfo(root + "input_layernorm.weight", identity)],
                add_unit_offset,
            ),
            AtomicWeight(
                W.post_ln_gamma,
                [CkptWeightInfo(root + "post_attention_layernorm.weight", identity)],
                add_unit_offset,
            ),
        ]
        for side, weight_key, scale_key in (
            ("q", MAIN_Q_WEIGHT, MAIN_Q_SCALE),
            ("k", MAIN_K_WEIGHT, MAIN_K_SCALE),
            ("o", MAIN_O_WEIGHT, MAIN_O_SCALE),
        ):
            base = attn_root + side + "_proj"
            result.extend(
                [
                    CustomAtomicWeight(
                        weight_key,
                        [CkptWeightInfo(base + ".weight", identity)],
                        identity,
                        data_type=torch.float8_e4m3fn,
                        disable_quantization=True,
                    ),
                    CustomAtomicWeight(
                        scale_key,
                        [CkptWeightInfo(base + ".weight_scale_inv", identity)],
                        identity,
                        data_type=torch.uint8,
                        disable_quantization=True,
                    ),
                ]
            )
        for name, raw_key in (("q_norm", RAW_Q_NORM), ("k_norm", RAW_K_NORM)):
            result.append(
                CustomAtomicWeight(
                    raw_key,
                    [CkptWeightInfo(attn_root + name + ".weight", identity)],
                    identity,
                    data_type=torch.bfloat16,
                    disable_quantization=True,
                )
            )
        result.append(
            CustomAtomicWeight(
                INDEX_COMPRESS_QUERY,
                [CkptWeightInfo(attn_root + "index_compress_query", identity)],
                identity,
                data_type=torch.bfloat16,
                disable_quantization=True,
            )
        )
        for side, weight_key, scale_key, norm_key in (
            ("q", IDX_Q_WEIGHT, IDX_Q_SCALE, IDX_Q_NORM),
            ("k", IDX_K_WEIGHT, IDX_K_SCALE, IDX_K_NORM),
        ):
            base = attn_root + "index_" + side
            result.extend(
                [
                    CustomAtomicWeight(
                        weight_key,
                        [CkptWeightInfo(base + "_proj.weight", identity)],
                        identity,
                        data_type=torch.float8_e4m3fn,
                        disable_quantization=True,
                    ),
                    CustomAtomicWeight(
                        scale_key,
                        [CkptWeightInfo(base + "_proj.weight_scale_inv", identity)],
                        identity,
                        data_type=torch.uint8,
                        disable_quantization=True,
                    ),
                    CustomAtomicWeight(
                        norm_key,
                        [CkptWeightInfo(base + "_norm.weight", identity)],
                        identity,
                        data_type=torch.bfloat16,
                        disable_quantization=True,
                    ),
                ]
            )
        result.extend(self._get_hf_ffn_layer_weight_info(layer_id))
        return result

    def _dense_mlp(self, root: str):
        result = []
        for suffix, weight_key, scale_key in (
            ("gate_proj", DENSE_GATE_WEIGHT, DENSE_GATE_SCALE),
            ("up_proj", DENSE_UP_WEIGHT, DENSE_UP_SCALE),
            ("down_proj", DENSE_DOWN_WEIGHT, DENSE_DOWN_SCALE),
        ):
            result.extend(
                [
                    CustomAtomicWeight(
                        weight_key,
                        [CkptWeightInfo(root + suffix + ".weight", identity)],
                        identity,
                        data_type=torch.float8_e4m3fn,
                        disable_quantization=True,
                    ),
                    CustomAtomicWeight(
                        scale_key,
                        [CkptWeightInfo(root + suffix + ".weight_scale_inv", identity)],
                        identity,
                        data_type=torch.uint8,
                        disable_quantization=True,
                    ),
                ]
            )
        return result

    def _get_hf_ffn_layer_weight_info(self, layer_id: int):
        root = self.prefix + "model.layers.{i}."
        if layer_id not in self.moe_layer_index_:
            return self._dense_mlp(root + "mlp.")
        moe_root = root + "block_sparse_moe."
        config = MoeConfig(align_size=self._align_size, expert_num=self.expert_num_)
        experts = moe_root + "experts.{expert_id}."
        result = [
            MoeAtomicWeight(
                W.moe_gate,
                [CkptWeightInfo(moe_root + "gate.weight", identity)],
                transpose,
                data_type=torch.float32,
                config=config,
            ),
        ]
        result.extend(self._dense_mlp(moe_root + "shared_experts."))
        for key, sources, process, dtype in (
            (
                W.moe_w1,
                ("w3.weight_packed", "w1.weight_packed"),
                stack_moe_w1,
                torch.int8,
            ),
            (W.moe_w2, ("w2.weight_packed",), stack_, torch.int8),
            (
                W.moe_s1,
                ("w3.weight_scale", "w1.weight_scale"),
                stack_moe_w1,
                torch.float8_e4m3fn,
            ),
            (W.moe_s2, ("w2.weight_scale",), stack_, torch.float8_e4m3fn),
            (
                W.moe_w1_s2,
                ("w3.weight_global_scale", "w1.weight_global_scale"),
                stack_w13_global_scales,
                torch.float32,
            ),
            (
                W.moe_w1_i_s,
                ("w3.input_global_scale", "w1.input_global_scale"),
                stack_w13_global_scales,
                torch.float32,
            ),
            (
                W.moe_w2_s2,
                ("w2.weight_global_scale",),
                stack_,
                torch.float32,
            ),
            (
                W.moe_w2_i_s,
                ("w2.input_global_scale",),
                stack_,
                torch.float32,
            ),
        ):
            result.append(
                M3ProPackedMoeWeight(
                    key,
                    [CkptWeightInfo(experts + suffix, identity) for suffix in sources],
                    process,
                    data_type=dtype,
                    config=config,
                    disable_quantization=True,
                )
            )
        result.append(
            AtomicWeight(
                W.e_score_correction_b,
                [CkptWeightInfo(moe_root + "e_score_correction_bias", identity)],
                identity,
                data_type=torch.float32,
                disable_quantization=True,
            )
        )
        return result

    def _get_weight_info(self):
        globals = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo(self.prefix + "model.embed_tokens.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo(self.prefix + "model.norm.weight", identity)],
                add_unit_offset,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo(self.prefix + "lm_head.weight", identity)],
                identity,
            ),
        ]
        layers = [
            self._get_hf_layer_weight_info(layer) for layer in range(self._num_layers)
        ]
        return ModelWeightInfo(weights=globals, layer_weights=layers)
