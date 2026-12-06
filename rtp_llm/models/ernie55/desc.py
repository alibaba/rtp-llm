"""ERNIE-5.5-Flash model descriptors (config parsing + registration).

Reference: NVIDIA Megatron-Bridge `src/megatron/bridge/models/ernie/`
@ 1223d8e2 (modeling_ernie55/configuration_ernie55.py). Layer ``i`` of the
``num_hidden_layers`` decoder layers is an H layer (heavily compressed
attention) when ``compress_ratios[i] == 128`` and a D layer (latent MQA with
DSA top-k, window and sink) when it is ``-2``; the trailing
``num_nextn_predict_layers`` entries describe the ECHO MTP depth whose
checkpoint entry (``model.layers.<num_hidden_layers>``) is a materialized
copy of the last decoder layer plus MTP-only projections.

The released checkpoint is FP8 e4m3 block-wise (128x128, ue8m0 scales,
``weight_scale_inv`` suffix) for attention/MLP/MoE tensors, BF16 for
embedding/lm_head and the fp32-contract router/hc tensors.

In the released checkpoint, layer 43 (MTP) shares identical tensor values with
layer 42 except for ``e_score_correction_bias``, which each router maintains
independently.
"""

import json
import logging
import os
import struct
from typing import List

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.loader import ModelLoader, get_model_loader
from rtp_llm.model_loader.model_weight_info import ModelDeployWeightInfo
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.models.ernie55.weight import (
    Ernie55DSparkWeight,
    Ernie55MtpWeight,
    Ernie55Weight,
)
from rtp_llm.utils.ckpt_file_info import CkptFileInfo
from rtp_llm.utils.database import CkptDatabase


def _read_safetensors_keys(path: str) -> List[str]:
    with open(path, "rb") as reader:
        header_len = struct.unpack("<Q", reader.read(8))[0]
        header = json.loads(reader.read(header_len).decode("utf-8"))
    return [key for key in header.keys() if key != "__metadata__"]


def _detect_dspark_num_layers(ckpt_path: str, target_layer_ids: List[int]) -> int:
    layer_indices: set[int] = set()
    if ckpt_path:
        index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
        keys: List[str] = []
        if os.path.isfile(index_path):
            with open(index_path) as reader:
                index_json = json.loads(reader.read())
            weight_map = index_json["weight_map"] if "weight_map" in index_json else {}
            keys = list(weight_map.keys())
        elif os.path.isdir(ckpt_path):
            for fname in sorted(os.listdir(ckpt_path)):
                if fname.endswith(".safetensors"):
                    keys.extend(_read_safetensors_keys(os.path.join(ckpt_path, fname)))
        for key in keys:
            if key.startswith("model.mtp."):
                parts = key.split(".")
                if len(parts) > 3 and parts[2].isdigit():
                    layer_indices.add(int(parts[2]))
    if layer_indices:
        return max(layer_indices) + 1
    if target_layer_ids:
        return len(target_layer_ids)
    raise ValueError("Cannot determine ERNIE-5.5 DSpARK draft layer count")


_ERNIE55_OWNER_SENTINEL = object()


class Ernie55(DeepSeekV2):
    """ERNIE-5.5-Flash entry point (target model)."""

    _ernie55_target_owner_tag = _ERNIE55_OWNER_SENTINEL

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.max_seq_len = 1048576
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        # The dense MLP / experts use SiTU-GLU, implemented inside the ernie55
        # python modules; "SiGLU" is the nearest framework-level activation
        # and only the module math consumes the situ betas.
        config.activation_type = "SiGLU"
        Ernie55._from_hf(config, ckpt_path)
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str, config_json=None):
        config_path = os.path.join(ckpt_path, "config.json")
        if config_json is None:
            with open(config_path) as reader:
                config_json = json.loads(reader.read())

        # ---- basic geometry ----
        config.num_layers = config_json["num_hidden_layers"]
        config.hidden_size = config_json["hidden_size"]
        config.vocab_size = config_json["vocab_size"]
        config.layernorm_eps = (
            config_json["rms_norm_eps"] if "rms_norm_eps" in config_json else 1e-06
        )
        config.tie_word_embeddings = (
            config_json["tie_word_embeddings"]
            if "tie_word_embeddings" in config_json
            else False
        )

        # ---- H-layer attention geometry (the global attn_config fields) ----
        # H layers: 64 heads x 512 (nope 448 + rope 64 tail), MQA kv latent 512.
        head_dim = config_json["head_dim"]
        rope_dim = config_json["qk_rope_head_dim"]
        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = (
            config_json["num_key_value_heads"]
            if "num_key_value_heads" in config_json
            else 1
        )
        config.attn_config.size_per_head = head_dim
        config.attn_config.nope_head_dim = head_dim - rope_dim
        config.attn_config.rope_head_dim = rope_dim
        config.attn_config.v_head_dim = head_dim
        config.attn_config.use_mla = False  # H layers are compressed MQA
        config.attn_config.q_lora_rank = int(
            config_json["q_lora_rank"] if "q_lora_rank" in config_json else 0
        )
        config.attn_config.kv_lora_rank = 0  # H-layer kv latent is a plain 512 proj

        config.attn_config.o_groups = int(config_json["o_groups"])
        config.attn_config.o_lora_rank = int(config_json["o_lora_rank"])
        config.attn_config.sliding_window = int(
            config_json["sliding_window"] if "sliding_window" in config_json else 0
        )

        # ---- RoPE ----
        config.attn_config.rope_config.base = int(
            config_json["rope_theta"] if "rope_theta" in config_json else 10000
        )
        config.attn_config.rope_config.dim = rope_dim
        config.attn_config.rope_config.offset = head_dim - rope_dim  # tail RoPE
        config.attn_config.rope_config.style = 0  # interleaved (V4-compatible)
        config.attn_config.compress_rope_theta = float(
            config_json["compress_rope_theta"]
            if "compress_rope_theta" in config_json
            else 160000
        )
        rope_scaling = (
            config_json["rope_scaling"] if "rope_scaling" in config_json else None
        )
        if rope_scaling is not None:
            scaling_factor = rope_scaling["factor"]
            config.attn_config.rope_config.scale = scaling_factor
            config.attn_config.rope_config.factor1 = float(
                rope_scaling["beta_slow"] if "beta_slow" in rope_scaling else 1
            )
            config.attn_config.rope_config.factor2 = float(
                rope_scaling["beta_fast"] if "beta_fast" in rope_scaling else 32
            )
            config.attn_config.rope_config.max_pos = rope_scaling[
                "original_max_position_embeddings"
            ]

        # ---- per-layer attention schedule ----
        compress_ratios = list(config_json["compress_ratios"])
        if len(compress_ratios) < config.num_layers:
            # A short schedule would silently leave the tail layers at the
            # H-type default and produce wrong output; fail loud instead.
            raise ValueError(
                f"ERNIE-5.5 compress_ratios has {len(compress_ratios)} entries "
                f"but the model has {config.num_layers} layers"
            )
        main_ratios = compress_ratios[: config.num_layers]
        for ratio in main_ratios:
            if int(ratio) not in (128, -2):
                raise ValueError(
                    f"ERNIE-5.5 only supports H (128) and D (-2) layers, got {ratio}"
                )
        config.attn_config.layer_compress_ratios = [int(r) for r in main_ratios]

        # ---- DSA indexer (D layers) ----
        config.attn_config.is_sparse = True
        config.attn_config.indexer_head_dim = int(config_json["index_head_dim"])
        config.attn_config.indexer_head_num = int(config_json["index_n_heads"])
        config.attn_config.indexer_topk = int(config_json["index_topk"])

        # ---- MoE ----
        scoring_func = (
            config_json["scoring_func"] if "scoring_func" in config_json else "sigmoid"
        )
        if scoring_func != "sigmoid":
            raise ValueError(
                f"ERNIE-5.5 split-feature router requires sigmoid, got {scoring_func}"
            )
        SCORING_FUNC_SIGMOID = 1

        config.scoring_func = SCORING_FUNC_SIGMOID
        config.routed_scaling_factor = float(config_json["routed_scaling_factor"])
        config.moe_k = config_json["num_experts_per_tok"]
        config.expert_num = config_json["n_routed_experts"]
        moe_intermediate_size = config_json["moe_intermediate_size"]
        config.moe_n_group = 0
        config.moe_topk_group = 0
        config.has_moe_norm = (
            config_json["norm_topk_prob"] if "norm_topk_prob" in config_json else False
        )
        n_shared_experts = int(
            (
                config_json["n_shared_experts"]
                if "n_shared_experts" in config_json
                else 0
            )
            or 0
        )
        config.moe_style = 2 if n_shared_experts > 0 else 1
        config.n_shared_experts = n_shared_experts
        config.inter_size = n_shared_experts * moe_intermediate_size
        config.moe_inter_size = int(moe_intermediate_size)
        first_k_dense = int(
            (
                config_json["first_k_dense_replace"]
                if "first_k_dense_replace" in config_json
                else 0
            )
            or 0
        )
        config.moe_layer_index = list(range(first_k_dense, config.num_layers))

        # ---- mHC ----
        config.hc_mult = int(config_json["hc_mult"] if "hc_mult" in config_json else 1)
        config.hc_sinkhorn_iters = int(
            config_json["hc_sinkhorn_iters"]
            if "hc_sinkhorn_iters" in config_json
            else 0
        )
        config.hc_eps = float(
            config_json["hc_eps"] if "hc_eps" in config_json else 1e-6
        )

        # ---- ERNIE-only fields (consumed by the ernie55 python modules) ----
        def _opt(key, default=None):
            return config_json[key] if key in config_json else default

        num_nextn = int(_opt("num_nextn_predict_layers", 0) or 0)
        ernie = {
            "hidden_act": _opt("hidden_act", "silu"),
            "activation_situ_beta": float(_opt("activation_situ_beta", 4.0)),
            "activation_situ_linear_beta": _opt("activation_situ_linear_beta", None),
            "intermediate_size": int(config_json["intermediate_size"]),
            "first_k_dense_replace": first_k_dense,
            # D-layer (latent MQA + DSA) geometry
            "hybrid_mla_attention": _opt("hybrid_mla_attention", "mha"),
            "hybrid_mla_num_attention_heads": int(
                config_json["hybrid_mla_num_attention_heads"]
            ),
            "hybrid_mla_q_lora_rank": int(config_json["hybrid_mla_q_lora_rank"]),
            "hybrid_mla_kv_lora_rank": int(config_json["hybrid_mla_kv_lora_rank"]),
            "hybrid_mla_qk_nope_head_dim": int(
                config_json["hybrid_mla_qk_nope_head_dim"]
            ),
            "hybrid_mla_qk_rope_head_dim": int(
                config_json["hybrid_mla_qk_rope_head_dim"]
            ),
            "hybrid_mla_v_head_dim": int(config_json["hybrid_mla_v_head_dim"]),
            "hybrid_mla_num_key_value_heads": int(
                _opt("hybrid_mla_num_key_value_heads", 1)
            ),
            "mqa_latent_rope_adjacent_pairing": bool(_opt("rope_interleave", False)),
            "mqa_split_kv_b_proj": bool(_opt("mqa_split_kv_b_proj", False)),
            # attention extras
            "use_gated_attn": bool(_opt("use_gated_attn", False)),
            "gated_attn_act": _opt("gated_attn_act", "sigmoid"),
            "gated_attn_use_q_lora": bool(_opt("gated_attn_use_q_lora", False)),
            "use_vha_attention": bool(_opt("use_vha_attention", False)),
            "vha_rank": 16,
            "use_attn_merger": bool(_opt("use_attn_merger", False)),
            "use_qk_norm": bool(_opt("use_qk_norm", True)),
            "qk_norm_type": _opt("qk_norm_type", "per_head"),
            "add_full_attention_sink_bias": bool(
                _opt("add_full_attention_sink_bias", False)
            ),
            "csa_dense_mode": bool(_opt("csa_dense_mode", True)),
            "rope_interleave": bool(_opt("rope_interleave", False)),
            "sigmoid_gate_fusion": False,
            # MoE extras (split-feature router + latent experts)
            "moe_latent_size": int(_opt("moe_latent_size", 0) or 0),
            "latent_moe_use_norm": bool(_opt("latent_moe_use_norm", False)),
            "moe_split_feature_routing": bool(_opt("moe_split_feature_routing", False)),
            "moe_token_dispatcher_type": _opt("moe_token_dispatcher_type", "deepep"),
            "routed_scaling_factor_learnable": bool(
                _opt("routed_scaling_factor_learnable", False)
            ),
            # MTP / ECHO
            "num_nextn_predict_layers": num_nextn,
            "mtp_shared_last_layer": bool(_opt("mtp_shared_last_layer", False)),
            "use_dense_mtp": bool(_opt("use_dense_mtp", False)),
            "mtp_compress_ratios": [
                int(r) for r in compress_ratios[config.num_layers :][:num_nextn]
            ],
        }

        quant_cfg = _opt("quantization_config") or {}
        qm = (
            str(quant_cfg["quant_method"] if "quant_method" in quant_cfg else "")
            .strip()
            .lower()
        )
        nvfp4_qm = ("modelopt", "modelopt_fp4", "modelopt_nvfp4")
        if qm not in ("", "fp8", *nvfp4_qm):
            raise ValueError(f"Unsupported ERNIE-5.5 quant_method: {qm!r}")
        if (
            "weight_block_size" in quant_cfg
            and quant_cfg["weight_block_size"] is not None
        ):
            bs = [int(v) for v in quant_cfg["weight_block_size"]]
            if bs != [128, 128]:
                raise ValueError(f"Unsupported ERNIE-5.5 weight_block_size: {bs!r}")
        ed = (
            str(
                (quant_cfg["expert_dtype"] if "expert_dtype" in quant_cfg else "") or ""
            )
            .strip()
            .lower()
        )
        if ed not in ("", "fp8", "mxfp4", "nvfp4", *nvfp4_qm[1:]):
            raise ValueError(f"Unsupported ERNIE-5.5 expert_dtype: {ed!r}")
        is_nvfp4 = qm in nvfp4_qm or ed in ("nvfp4", *nvfp4_qm[1:])
        norm_ed = "mxfp4" if ed == "mxfp4" else ("nvfp4" if is_nvfp4 else "")
        if norm_ed:
            config.expert_weight_dtype = norm_ed

        raw_kv = (
            str(
                (
                    quant_cfg["kv_cache_quant_method"]
                    if "kv_cache_quant_method" in quant_cfg
                    else None
                )
                or (
                    quant_cfg["kv_cache_quant_algo"]
                    if "kv_cache_quant_algo" in quant_cfg
                    else None
                )
                or ""
            )
            .strip()
            .lower()
        )
        kv_map = {
            "nvfp4": "nvfp4",
            "fp4": "nvfp4",
            "modelopt_nvfp4": "nvfp4",
            "fp8": "fp8",
            "bf16": "bf16",
            "base": "bf16",
            "none": "bf16",
        }
        kv_cache_quant_method = (
            kv_map[raw_kv] if raw_kv in kv_map else ("nvfp4" if is_nvfp4 else "")
        )

        flashindexer_path = (
            os.path.join(ckpt_path, "flashindexer", "flashindexer.safetensors")
            if ckpt_path
            else ""
        )
        default_flashindexer = bool(
            flashindexer_path and os.path.isfile(flashindexer_path)
        )
        ernie["expert_weight_dtype"] = norm_ed
        ernie["kv_cache_quant_method"] = kv_cache_quant_method
        ernie["has_compressor"] = bool(_opt("has_compressor", True))
        ernie["has_flashindexer"] = bool(
            _opt("enable_flashindexer", default_flashindexer)
        )
        ernie["flashindexer_topk_heads"] = int(_opt("flashindexer_topk_heads", 8) or 8)
        ernie["use_plain_rope"] = bool(_opt("use_plain_rope", False))
        ernie["dspark_enable_confidence_head"] = bool(
            _opt("dspark_enable_confidence_head", False)
        )

        if _opt("dspark_noise_token_id") is not None:
            config.dspark_noise_token_id = int(config_json["dspark_noise_token_id"])
        target_layer_ids = _opt("dspark_target_layer_ids")
        if target_layer_ids is not None:
            config.dspark_target_layer_ids = [int(i) for i in target_layer_ids]
        if _opt("dspark_markov_rank") is not None:
            config.dspark_markov_rank = int(config_json["dspark_markov_rank"])
        if _opt("dspark_block_size") is not None:
            block_size_dspark = int(config_json["dspark_block_size"])
            if block_size_dspark <= 0:
                raise ValueError(
                    f"dspark_block_size must be positive, got {block_size_dspark}"
                )
            ernie["dspark_block_size"] = block_size_dspark
        config.dspark_sample_from_anchor = bool(_opt("dspark_sample_from_anchor", True))

        config.ernie55_config = ernie

        # ---- tokens / dtype ----
        config.special_tokens.bos_token_id = int(_opt("bos_token_id", 1))
        eos = _opt("eos_token_id", 2)
        if type(eos) is list:
            if not eos:
                raise ValueError("ERNIE-5.5 eos_token_id list must not be empty")
            config.special_tokens.eos_token_id = int(eos[0])
            extra_eos = [int(t) for t in eos[1:]]
            ernie["extra_eos_token_ids"] = extra_eos
            if extra_eos:
                stop_list = [
                    list(entry)
                    for entry in (config.special_tokens.stop_words_id_list or [])
                ]
                for stop_tok in extra_eos:
                    seq = [stop_tok]
                    if seq not in stop_list:
                        stop_list.append(seq)
                config.special_tokens.stop_words_id_list = stop_list
        else:
            config.special_tokens.eos_token_id = int(eos)
        config.special_tokens.pad_token_id = int(_opt("pad_token_id", 0))
        config.config_dtype = _opt("torch_dtype", None)
        config.max_seq_len = int(_opt("max_position_embeddings", 1048576))
        # lm_head ships BF16 in the released checkpoint; keep it that way.
        config.enable_fp32_lm_head = False

        logging.info(
            "ERNIE-5.5 config loaded: layers=%d hidden=%d vocab=%d head_num=%d "
            "head_dim=%d rope_dim=%d q_lora=%d o_groups=%d sliding=%d "
            "compress_ratios[:8]=%s n_experts=%d moe_k=%d moe_inter=%d "
            "latent=%d hc_mult=%d mtp=%d dense=%d",
            config.num_layers,
            config.hidden_size,
            config.vocab_size,
            config.attn_config.head_num,
            config.attn_config.size_per_head,
            config.attn_config.rope_head_dim,
            config.attn_config.q_lora_rank,
            config.attn_config.o_groups,
            config.attn_config.sliding_window,
            config.attn_config.layer_compress_ratios[:8],
            config.expert_num,
            config.moe_k,
            config.moe_inter_size,
            ernie["moe_latent_size"],
            config.hc_mult,
            ernie["num_nextn_predict_layers"],
            first_k_dense,
        )

    @staticmethod
    def get_weight_cls():
        return Ernie55Weight

    @classmethod
    def _resolve_kv_cache_modes(cls, model_config, kv_cache_config):
        from rtp_llm.ops import KvCacheDataType

        if kv_cache_config is not None and bool(kv_cache_config.fp8_kv_cache):
            model_config.attn_config.kv_cache_dtype = KvCacheDataType.FP8

        ernie = dict(model_config.ernie55_config or {})
        raw_kv = (
            str(
                (
                    ernie["kv_cache_quant_method"]
                    if "kv_cache_quant_method" in ernie
                    else ""
                )
                or ""
            )
            .strip()
            .lower()
        )
        if not raw_kv:
            q_cfg = model_config.quant_config
            q_method = str(q_cfg.get_method()).lower() if q_cfg is not None else ""
            raw_kv_cfg = (
                str((q_cfg.kv_cache_quant_method if q_cfg is not None else "") or "")
                .strip()
                .lower()
            )
            q_str = str(model_config.quantization or "").strip().upper()
            if raw_kv_cfg:
                raw_kv = raw_kv_cfg
            elif q_method == "modelopt_fp4" or q_str in (
                "MODELOPT_FP4",
                "MODELOPT_NVFP4",
            ):
                raw_kv = "nvfp4"

        nvfp4_kv = raw_kv == "nvfp4"
        fp8_kv = (not nvfp4_kv) and (
            raw_kv == "fp8"
            or model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8
        )
        if nvfp4_kv and (
            "kv_cache_quant_method" not in ernie
            or ernie["kv_cache_quant_method"] != "nvfp4"
        ):
            ernie["kv_cache_quant_method"] = "nvfp4"
            model_config.ernie55_config = ernie
        return fp8_kv, nvfp4_kv

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        """Declare the H/D pool topology (mirrors
        ``DeepSeekV4._build_dsv4_kv_cache_config``): promote the physical
        and kernel block to 256 tokens unless the user set an explicit
        ``--seq_size_per_block``, mark every layer hybrid type NONE (the
        opaque pools carry the topology), and size the pools from
        ``attn_config.kv_cache_dtype`` / NVFP4 KV cache mode."""
        from rtp_llm.models.ernie55.kv_cache import (
            build_ernie55_kv_cache_spec_descs,
            resolve_ernie55_tokens_per_block,
        )
        from rtp_llm.ops import HybridAttentionType

        if model_config.kv_cache_spec_descs:
            return
        fp8_kv, nvfp4_kv = cls._resolve_kv_cache_modes(model_config, kv_cache_config)
        attn_config = model_config.attn_config
        layer_num = int(model_config.num_layers)
        promoted = resolve_ernie55_tokens_per_block(int(attn_config.tokens_per_block))
        if promoted is not None:
            if int(attn_config.kernel_tokens_per_block) == int(
                attn_config.tokens_per_block
            ):
                attn_config.kernel_tokens_per_block = promoted
            attn_config.tokens_per_block = promoted
            logging.info(
                "ERNIE-5.5 promoted tokens_per_block to %d (kernel %d)",
                attn_config.tokens_per_block,
                attn_config.kernel_tokens_per_block,
            )
        hybrid_config = model_config.hybrid_attention_config
        hybrid_config.hybrid_attention_types = [HybridAttentionType.NONE] * layer_num
        model_config.kv_cache_spec_descs = build_ernie55_kv_cache_spec_descs(
            layer_num=layer_num,
            layer_compress_ratios=list(attn_config.layer_compress_ratios),
            fp8_kv=fp8_kv,
            nvfp4_kv=nvfp4_kv,
            h_head_dim=int(attn_config.size_per_head),
        )

    @classmethod
    def _post_build_model_config(cls, model_config):
        # Provide the KV spec descs even for direct-config callers (no
        # kv_cache_config yet), mirroring the dsv4 hook.
        cls._apply_kv_cache_config(model_config, None)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

        self.py_model = Ernie55Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

    def create_model_loader(self) -> ModelLoader:
        ckpt_path = self.model_config.ckpt_path
        ernie_cfg = self.model_config.ernie55_config
        has_flashindexer = bool(
            ernie_cfg
            and "has_flashindexer" in ernie_cfg
            and ernie_cfg["has_flashindexer"]
        )
        if not ckpt_path or not has_flashindexer:
            return super().create_model_loader()
        database = CkptDatabase(
            ckpt_path,
            self.model_config.ptuning_path,
            recycle_handles=self.loader_recycle_handles,
        )
        fi_path = os.path.join(ckpt_path, "flashindexer", "flashindexer.safetensors")
        if os.path.isfile(fi_path):
            database.add_pretrain_file(CkptFileInfo(file_name=fi_path))
        elif has_flashindexer:
            raise FileNotFoundError(
                f"FlashIndexer enabled but weights not found: {fi_path}"
            )
        lora_infos = self.model_config.lora_infos
        if len(lora_infos) == 1:
            for name, path in lora_infos.items():
                database.load_lora(name, path)
            database.dump_lora_info()
        weights_info: ModelDeployWeightInfo = self.get_weight_cls()(
            moe_strategy=self.moe_config.moe_strategy,
            model_config=self.model_config,
            parallelism_config=self.parallelism_config,
            hw_kernel_config=self.hw_kernel_config,
            kv_cache_config=self.kv_cache_config,
            merge_lora=self.merge_lora,
            load_method=self.load_method,
        )
        misc_weights_info = (
            self.custom_module.get_custom_weight_info() if self.custom_module else []
        )
        return get_model_loader(
            self.model_config,
            weights_info,
            misc_weights_info,
            database,
            load_method=self.load_method,
            force_cpu_load_weights=self.force_cpu_load_weights,
            moe_pure_tp_preshard=self.moe_pure_tp_preshard,
            repeat_layer_weights=self.repeat_layer_weights,
        )


class Ernie55Mtp(Ernie55):
    """ECHO MTP draft (single depth): a D-attention + latent-MoE layer loaded
    from the materialized ``model.layers.<num_hidden_layers>`` checkpoint
    entry, with its own enorm/hnorm/e_proj/h_proj/shared_head/hc_head."""

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        Ernie55._from_hf(config, ckpt_path)
        ernie = dict(config.ernie55_config)
        layers = ernie["num_nextn_predict_layers"]
        if layers != 1:
            raise ValueError(
                f"ERNIE-5.5 MTP supports a single ECHO depth, got {layers}"
            )
        if ernie["mtp_compress_ratios"] != [-2]:
            raise ValueError(
                "ERNIE-5.5 MTP depth must be a D layer (compress_ratios trailing -2), "
                f"got {ernie['mtp_compress_ratios']}"
            )
        # The draft is exactly one D + MoE layer pair (ECHO shares the decoder's
        # last layer; the checkpoint materializes it under layer 43).
        target_layers = config.num_layers
        use_dense_mtp = bool(
            ernie["use_dense_mtp"] if "use_dense_mtp" in ernie else False
        )
        config.num_layers = 1
        config.attn_config.layer_compress_ratios = [-2]
        config.moe_layer_index = [] if use_dense_mtp else [0]
        config.is_mtp = True
        # ckpt prefix of the materialized ECHO copy: model.layers.<target_layers>
        ernie["mtp_layer_prefix"] = target_layers
        ernie["first_k_dense_replace"] = 1 if use_dense_mtp else 0
        config.ernie55_config = ernie
        return config

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model, draft_model_config: ModelConfig
    ):
        from rtp_llm.utils.model_weight import W

        # Fail loud on incompatible owners (mirrors the DeepSeek-V4 MTP twin):
        # silently returning () would make the draft materialize its own
        # embedding/lm_head copies (2 x vocab x hidden) instead of aliasing.
        try:
            is_ernie55_owner = (
                target_model._ernie55_target_owner_tag is _ERNIE55_OWNER_SENTINEL
            )
        except AttributeError:
            is_ernie55_owner = False
        if not is_ernie55_owner:
            raise TypeError(
                "ERNIE-5.5 ECHO MTP requires an Ernie55 target owner, got "
                f"{type(target_model).__name__}"
            )
        tc = target_model.model_config
        if (
            tc.vocab_size != draft_model_config.vocab_size
            or tc.hidden_size != draft_model_config.hidden_size
            or tc.data_type != draft_model_config.data_type
            or tc.enable_fp32_lm_head != draft_model_config.enable_fp32_lm_head
            or tc.enable_output_vocab_pruning
            or draft_model_config.enable_output_vocab_pruning
        ):
            raise ValueError(
                "ERNIE-5.5 ECHO MTP cannot alias semantically incompatible "
                f"weights: vocab_size={tc.vocab_size!r}/{draft_model_config.vocab_size!r}, "
                f"hidden_size={tc.hidden_size!r}/{draft_model_config.hidden_size!r}, "
                f"data_type={tc.data_type!r}/{draft_model_config.data_type!r}, "
                f"enable_fp32_lm_head={tc.enable_fp32_lm_head!r}/"
                f"{draft_model_config.enable_fp32_lm_head!r}"
            )
        return (W.embedding, W.lm_head)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55MtpModel

        self.py_model = Ernie55MtpModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

    @staticmethod
    def get_weight_cls():
        return Ernie55MtpWeight


class Ernie55DSpark(Ernie55):
    """ERNIE-5.5-Flash-Preview bundled DSpARK block-diffusion draft model.

    Consists of ``model.mtp.{0..K-1}`` compressor-less H-attention + MXFP4
    latent-MoE layers using plain RoPE at base ``rope_theta``, together with
    Markov head, feature fusion projection, confidence head, and target-aliased
    embedding / LM-head.
    """

    def support_pp(self) -> bool:
        return False

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        target_ids = list(config.dspark_target_layer_ids or [])
        num_dspark_layers = _detect_dspark_num_layers(ckpt_path, target_ids)
        config.num_layers = num_dspark_layers
        config.attn_config.layer_compress_ratios = [128] * num_dspark_layers
        config.moe_layer_index = list(range(num_dspark_layers))
        config.is_mtp = True
        config.attn_config.is_sparse = False
        config.attn_config.is_causal = False
        config.attn_config.compress_rope_theta = float(
            config.attn_config.rope_config.base
        )
        config.attn_config.rope_config.scale = 1
        ernie = dict(config.ernie55_config)
        ernie["first_k_dense_replace"] = 0
        ernie["has_compressor"] = False
        ernie["has_flashindexer"] = False
        ernie["use_plain_rope"] = True
        ernie["dspark_enable_confidence_head"] = True
        ernie["mtp_compress_ratios"] = []
        config.ernie55_config = ernie
        logging.info(
            "ERNIE-5.5 DSpARK config loaded: draft_layers=%d hidden=%d vocab=%d "
            "block_size=%s markov_rank=%s noise_token=%s target_layers=%s",
            num_dspark_layers,
            config.hidden_size,
            config.vocab_size,
            ernie["dspark_block_size"] if "dspark_block_size" in ernie else None,
            config.dspark_markov_rank,
            config.dspark_noise_token_id,
            config.dspark_target_layer_ids,
        )
        return config

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        from rtp_llm.models.ernie55.kv_cache import (
            build_ernie55_dspark_kv_cache_spec_descs,
            resolve_ernie55_tokens_per_block,
        )
        from rtp_llm.ops import HybridAttentionType, KvCacheDataType

        if model_config.kv_cache_spec_descs:
            return
        _fp8_kv, nvfp4_kv = cls._resolve_kv_cache_modes(model_config, kv_cache_config)
        if _fp8_kv:
            model_config.attn_config.kv_cache_dtype = KvCacheDataType.FP8
        attn_config = model_config.attn_config
        layer_num = int(model_config.num_layers)
        promoted = resolve_ernie55_tokens_per_block(int(attn_config.tokens_per_block))
        if promoted is not None:
            if int(attn_config.kernel_tokens_per_block) == int(
                attn_config.tokens_per_block
            ):
                attn_config.kernel_tokens_per_block = promoted
            attn_config.tokens_per_block = promoted
        model_config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ] * layer_num
        model_config.kv_cache_spec_descs = build_ernie55_dspark_kv_cache_spec_descs(
            layer_num=layer_num,
            nvfp4_kv=nvfp4_kv,
            h_head_dim=int(attn_config.size_per_head),
        )

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model, draft_model_config: ModelConfig
    ):
        from rtp_llm.utils.model_weight import W

        tc = target_model.model_config
        if tc.model_type not in ("ernie5_5", "ernie5_5_moe"):
            raise TypeError(
                "ERNIE-5.5 DSpARK requires an ernie5_5 or ernie5_5_moe target "
                f"owner, got {tc.model_type!r}"
            )
        if (
            tc.vocab_size != draft_model_config.vocab_size
            or tc.hidden_size != draft_model_config.hidden_size
            or tc.data_type != draft_model_config.data_type
            or tc.enable_fp32_lm_head != draft_model_config.enable_fp32_lm_head
            or tc.enable_output_vocab_pruning
            or draft_model_config.enable_output_vocab_pruning
        ):
            raise ValueError(
                "ERNIE-5.5 DSpARK cannot alias semantically incompatible weights: "
                f"vocab_size={tc.vocab_size!r}/{draft_model_config.vocab_size!r}, "
                f"hidden_size={tc.hidden_size!r}/{draft_model_config.hidden_size!r}, "
                f"data_type={tc.data_type!r}/{draft_model_config.data_type!r}, "
                f"enable_fp32_lm_head={tc.enable_fp32_lm_head!r}/"
                f"{draft_model_config.enable_fp32_lm_head!r}"
            )
        return (W.embedding, W.lm_head)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55DSparkModel

        self.py_model = Ernie55DSparkModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

    @staticmethod
    def get_weight_cls():
        return Ernie55DSparkWeight


register_model("ernie5_5", Ernie55, ["Ernie5_5_MoeForCausalLM"])
register_model("ernie5_5_moe", Ernie55)
register_model("ernie5_5_mtp", Ernie55Mtp)
register_model("ernie5_5_dspark", Ernie55DSpark)
