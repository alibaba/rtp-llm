"""GLM 5.3 DSpark draft configuration and checkpoint descriptors."""

import math

import torch
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.weight_module import AtomicWeight, CustomAtomicWeight
from rtp_llm.models.qwen_v3 import QwenV3
from rtp_llm.ops import RoleType
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    merge_qkv_hf,
    sp_id,
    sp_neg1,
    transpose,
)
from rtp_llm.utils.util import get_config_from_path


def _merge_kv_hf(ts):
    k, v = ts
    return torch.concat([k.T, v.T], dim=1).contiguous()


def _split_kv_hf(
    t: torch.Tensor,
    head_num_kv: int,
    size_per_head: int,
    tp: int,
    tp_rank: int,
    **kwargs,
) -> torch.Tensor:
    if tp <= 1:
        return t
    kv_hidden = head_num_kv * size_per_head
    kv_tp = math.gcd(head_num_kv, tp)
    kv_rank = tp_rank // (tp // kv_tp)
    ks = sp_neg1(t[:, :kv_hidden], kv_tp, kv_rank)
    vs = sp_neg1(t[:, kv_hidden:], kv_tp, kv_rank)
    return torch.concat([ks, vs], dim=1).contiguous()


def _is_prefill_role(parallelism_config) -> bool:
    role_type = getattr(parallelism_config, "role_type", None)
    return (
        role_type == RoleType.PREFILL
        or str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"
    )


def _validate_checkpoint_config(config: dict) -> None:
    """Reject architecture variants whose execution semantics are not implemented."""
    required = {
        "use_gated_residual": True,
        "use_dflash2_conv": True,
        "attention_mode": "full",
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"GLM 5.3 DSpark requires {key}={expected!r}")
    for key in (
        "attn_output_gate",
        "attention_bias",
        "tie_word_embeddings",
        "use_sliding_window",
        "fc_norm",
        "dneo_causal_head",
        "dneo_mofa",
        "dneo_prefix_only_attention",
        "dneo_rejection_memory",
    ):
        if config.get(key, False):
            raise ValueError(f"GLM 5.3 DSpark does not support {key}")
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hc_count",
        "hc_lowrank",
        "conv_kernel_size",
        "conv_group_size",
        "markov_rank",
        "block_size",
    ):
        if int(config[key]) <= 0:
            raise ValueError(f"GLM 5.3 DSpark requires positive {key}")
    if config["hidden_size"] % config["conv_group_size"]:
        raise ValueError("GLM 5.3 DSpark conv_group_size must divide hidden_size")
    if config["num_attention_heads"] % config["num_key_value_heads"]:
        raise ValueError("GLM 5.3 DSpark Q heads must be divisible by KV heads")
    if config["head_dim"] % 2:
        raise ValueError("GLM 5.3 DSpark RoPE requires an even head_dim")
    if config.get("dflash_block_size", config["block_size"]) != config["block_size"]:
        raise ValueError("GLM 5.3 DSpark block_size and dflash_block_size differ")
    if config["conv_kernel_size"] > config["block_size"]:
        raise ValueError("GLM 5.3 DSpark convolution taps exceed block_size")
    if config.get("target_hidden_size", config["hidden_size"]) != config["hidden_size"]:
        raise ValueError("GLM 5.3 DSpark target and draft hidden sizes must match")
    if config.get("draft_vocab_size", config["vocab_size"]) != config["vocab_size"]:
        raise ValueError("GLM 5.3 DSpark requires the full target vocabulary")
    if not 0 <= config["mask_token_id"] < config["vocab_size"]:
        raise ValueError("GLM 5.3 DSpark mask_token_id is outside the vocabulary")
    layer_ids = config["target_layer_ids"]
    if (
        len(layer_ids) != config["num_target_layers"]
        or not layer_ids
        or layer_ids != sorted(set(layer_ids))
        or layer_ids[0] < 0
        or layer_ids[-1] >= config["target_num_hidden_layers"]
    ):
        raise ValueError(
            "GLM 5.3 DSpark target_layer_ids must be ordered layer outputs"
        )
    layer_types = config.get("layer_types")
    if (
        layer_types is not None
        and layer_types != ["full_attention"] * config["num_hidden_layers"]
    ):
        raise ValueError("GLM 5.3 DSpark supports full-attention layers only")
    if config.get("torch_dtype", "bfloat16") != "bfloat16":
        raise ValueError("GLM 5.3 DSpark supports BF16 checkpoints only")


class Glm53DSparkWeight(ModelDeployWeightInfo):
    """Use standard loader keys for linears and lossless keys for custom modules."""

    def __init__(self, model_config, parallelism_config, hw_kernel_config, **kwargs):
        if parallelism_config.pp_size != 1:
            raise ValueError("GLM 5.3 DSpark currently requires PP=1")
        self._commit_only_prefill = _is_prefill_role(parallelism_config)
        cp = getattr(parallelism_config, "prefill_cp_config", None)
        self._cp_enabled = bool(cp is not None and cp.is_enabled())
        if self._cp_enabled and not self._commit_only_prefill:
            raise ValueError(
                "GLM 5.3 DSpark context parallelism requires RoleType.PREFILL"
            )
        tp = parallelism_config.get_attn_tp_size()
        ffn_tp = parallelism_config.get_ffn_tp_size()
        if (
            model_config.hidden_size % tp
            or model_config.attn_config.head_num % tp
            or model_config.inter_size % ffn_tp
        ):
            raise ValueError("GLM 5.3 DSpark dimensions must divide the TP groups")
        if model_config.quant_config is not None or model_config.quant_algo.isQuant():
            raise ValueError("GLM 5.3 DSpark draft quantization is not supported")
        if model_config.compute_dtype != torch.bfloat16:
            raise ValueError("GLM 5.3 DSpark currently requires BF16 compute")
        if hw_kernel_config.use_swizzleA:
            raise ValueError("GLM 5.3 DSpark requires use_swizzleA=False")
        if kwargs.get("merge_lora", False):
            raise ValueError("GLM 5.3 DSpark does not support LoRA")
        super().__init__(
            model_config=model_config,
            parallelism_config=parallelism_config,
            hw_kernel_config=hw_kernel_config,
            **kwargs,
        )

    @staticmethod
    def _raw_weight(name: str) -> CustomAtomicWeight:
        # Keep zero-centered norm gamma unchanged: +1 is performed in FP32
        # during the grouped RMSNorm, not rounded into the BF16 checkpoint.
        return CustomAtomicWeight(
            name, [CkptWeightInfo(name, identity)], identity, split_func=sp_id
        )

    def _get_weight_info(self):
        if getattr(self, "_commit_only_prefill", False):
            # Dedicated PREFILL workers only execute forward_commit: load only
            # fc, hidden_norm, and per-layer K/V projections + K-norms. Keep
            # W.lm_head declared so ModelLoader's zero-copy target alias resolves.
            weights = [
                AtomicWeight(
                    W.lm_head, [CkptWeightInfo("lm_head.weight", identity)], identity
                ),
                AtomicWeight(
                    W.dspark_fc_w, [CkptWeightInfo("fc.weight", identity)], transpose
                ),
                AtomicWeight(
                    W.dspark_hidden_norm_gamma,
                    [CkptWeightInfo("hidden_norm.weight", identity)],
                    identity,
                ),
            ]
            layer_weights = []
            for layer_id in range(self._num_layers):
                prefix = f"layers.{layer_id}."
                layer_weights.append(
                    [
                        CustomAtomicWeight(
                            "dspark_context_kv_w",
                            [
                                CkptWeightInfo(
                                    prefix + f"self_attn.{part}_proj.weight", identity
                                )
                                for part in ("k", "v")
                            ],
                            _merge_kv_hf,
                            # LoadConfig passes effective attention TP (1 under
                            # standard CP, >1 under non-CP TP or preserve_tp_layout).
                            split_func=_split_kv_hf,
                        ),
                        AtomicWeight(
                            W.k_ln_gamma,
                            [
                                CkptWeightInfo(
                                    prefix + "self_attn.k_norm.weight", identity
                                )
                            ],
                            identity,
                        ),
                    ]
                )
            return ModelWeightInfo(weights=weights, layer_weights=layer_weights)

        weights = [
            AtomicWeight(name, [CkptWeightInfo(path, identity)], transform)
            for name, path, transform in (
                (W.embedding, "embed_tokens.weight", identity),
                # ModelLoader resolves the target alias before checkpoint I/O.
                (W.lm_head, "lm_head.weight", identity),
                (W.dspark_fc_w, "fc.weight", transpose),
                (W.dspark_hidden_norm_gamma, "hidden_norm.weight", identity),
                (W.dspark_markov_w1, "markov_head.markov_w1.weight", identity),
                (W.dspark_markov_w2, "markov_head.markov_w2.weight", identity),
            )
        ]
        weights.extend(
            self._raw_weight(name)
            for name in (
                "norm.hc_norm.weight",
                "norm.input_mix_weight_down.weight",
                "norm.input_mix_weight_up.weight",
                "confidence_head.proj.bias",
            )
        )
        # The shared sampler reads the Markov slice through this standard key;
        # the Python draft computes the final-hidden contribution and bias.
        weights.append(
            AtomicWeight(
                W.dspark_confidence_head,
                [CkptWeightInfo("confidence_head.proj.weight", identity)],
                identity,
                data_type=torch.float32,
            )
        )
        layer_weights = []
        for layer_id in range(self._num_layers):
            prefix = f"layers.{layer_id}."
            layer = [
                AtomicWeight(
                    W.attn_qkv_w,
                    [
                        CkptWeightInfo(
                            prefix + f"self_attn.{part}_proj.weight", identity
                        )
                        for part in ("q", "k", "v")
                    ],
                    merge_qkv_hf,
                )
            ]
            layer.extend(
                AtomicWeight(name, [CkptWeightInfo(prefix + path, identity)], transform)
                for name, path, transform in (
                    (W.attn_o_w, "self_attn.o_proj.weight", transpose),
                    (W.q_ln_gamma, "self_attn.q_norm.weight", identity),
                    (W.k_ln_gamma, "self_attn.k_norm.weight", identity),
                    (W.ffn_w1, "mlp.gate_proj.weight", transpose),
                    (W.ffn_w3, "mlp.up_proj.weight", transpose),
                    (W.ffn_w2, "mlp.down_proj.weight", transpose),
                )
            )
            layer.extend(
                self._raw_weight(prefix + module + "." + suffix)
                for module in ("attn_hyper_connection", "mlp_hyper_connection")
                for suffix in (
                    "hc_norm.weight",
                    "input_mix_weight_down.weight",
                    "input_mix_weight_up.weight",
                    "block_inject_weight.weight",
                )
            )
            layer.extend(
                self._raw_weight(prefix + module + "." + suffix)
                for module in ("attention_conv", "mlp_conv")
                for suffix in ("base_kernel", "kernel_projection.weight")
            )
            layer_weights.append(layer)
        return ModelWeightInfo(weights=weights, layer_weights=layer_weights)


class Glm53DSpark(QwenV3):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        raw = get_config_from_path(ckpt_path)
        if raw is None:
            raise ValueError(f"config.json missing under {ckpt_path}")
        _validate_checkpoint_config(raw)
        config = super()._create_config(ckpt_path)
        config.model_type = "glm_53_dspark"
        config.max_seq_len = int(raw["max_position_embeddings"])
        config.attn_config.is_causal = False
        config.input_vocab_size = int(raw["vocab_size"])
        config.dspark_noise_token_id = int(raw["mask_token_id"])
        config.dspark_target_layer_ids = list(raw["target_layer_ids"])
        config.dspark_markov_rank = int(raw["markov_rank"])
        config.dspark_sample_from_anchor = True
        config.dspark_share_target_lm_head = True
        config.hc_mult = int(raw["hc_count"])
        config.glm53_dspark_config = dict(raw)
        # Generation boundaries are owned by the target tokenizer.
        config.special_tokens.eos_token_id = -1
        config.special_tokens.stop_words_id_list = []
        return config

    @staticmethod
    def get_weight_cls():
        return Glm53DSparkWeight

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        # TorchSpec trains against the external target head. Other DSpark
        # formats keep their checkpoint head, including reduced-vocab drafts.
        if not draft_model_config.dspark_share_target_lm_head:
            return ()
        target_config = target_model.model_config
        compatible = (
            "hidden_size",
            "vocab_size",
            "data_type",
            "enable_fp32_lm_head",
            "normalize_lm_head_weight",
        )
        mismatches = [
            name
            for name in compatible
            if getattr(target_config, name) != getattr(draft_model_config, name)
        ]
        if mismatches:
            details = ", ".join(
                f"{name}={getattr(target_config, name)!r}/{getattr(draft_model_config, name)!r}"
                for name in mismatches
            )
            raise ValueError(
                "DSpark cannot share incompatible target lm-head: " + details
            )
        # The draft's embedding and final norm are trained checkpoint tensors.
        return (W.lm_head,)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.glm_53_dspark import Glm53DSparkModel

        self.py_model = Glm53DSparkModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            quant_config=self.model_config.quant_config,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


register_model("glm_53_dspark", Glm53DSpark)
