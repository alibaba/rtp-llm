import ctypes
import importlib.util
import json
import os
from typing import Any, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel as PydanticBaseModel
from pydantic import RootModel, StrictStr, TypeAdapter, ValidationError

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.ops import (
    AttentionConfigs,
    DataType,
    KvCacheDataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)
from rtp_llm.utils.model_weight import W, yarn_get_mscale


def _vals_to_ignore_bounds(vals_raw: Sequence[int]) -> Optional[Tuple[int, int]]:
    vals = sorted({int(x) for x in vals_raw})
    if not vals:
        return None
    if vals[-1] - vals[0] + 1 == len(vals):
        return (vals[0], vals[-1] + 1)
    raise ValueError(
        "oe_ignore_tokens must resolve to a contiguous id range for "
        f"n-gram hashing; got discrete list {vals}"
    )


class _OeIgnoreStr(RootModel[StrictStr]):
    def to_bounds(self) -> Optional[Tuple[int, int]]:
        text = self.root.strip()
        if not text:
            return None
        if ":" in text:
            parts = text.split(":")
            if len(parts) == 2:
                start, end = int(parts[0]), int(parts[1])
                return (start, end) if end > start else None
        return _vals_to_ignore_bounds([int(x) for x in text.split(",") if x.strip()])


class _OeIgnoreList(RootModel[List[int]]):
    def to_bounds(self) -> Optional[Tuple[int, int]]:
        return _vals_to_ignore_bounds(self.root)


class _OeIgnoreRangeDict(PydanticBaseModel):
    start: int
    end: int

    def to_bounds(self) -> Optional[Tuple[int, int]]:
        return (self.start, self.end) if self.end > self.start else None


_OE_IGNORE_ADAPTER = TypeAdapter(
    Optional[Union[_OeIgnoreStr, _OeIgnoreList, _OeIgnoreRangeDict]]
)


def _parse_oe_ignore_tokens(raw_val: object) -> Optional[Tuple[int, int]]:
    try:
        if type(raw_val) is str:
            text = raw_val.strip()
            if not text:
                return None
            if ":" in text:
                parts = text.split(":")
                if len(parts) == 2:
                    start, end = int(parts[0]), int(parts[1])
                    return (start, end) if end > start else None
            return _vals_to_ignore_bounds([x for x in text.split(",") if x.strip()])
        if type(raw_val) is dict:
            start, end = int(raw_val["start"]), int(raw_val["end"])
            return (start, end) if end > start else None
        if type(raw_val) in (list, tuple):
            return _vals_to_ignore_bounds(raw_val)
    except (KeyError, TypeError, ValueError) as exc:
        if "contiguous" in str(exc):
            raise
        return None
    return None


def _make_opaque_kv_desc(tag: str, entry_bytes: int) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.cache_type = KVCacheSpecType.OPAQUE_KV
    desc.is_state_cache = False
    desc.dtype = DataType.TYPE_UINT8
    desc.entry_dtype = DataType.TYPE_UINT8
    desc.entry_elems = int(entry_bytes)
    desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
    desc.compression_ratio = 1
    return desc


_CUDA_SM90_PLUS_CACHE: Optional[bool] = None


def _has_sm90_plus_without_cuda_ctx() -> bool:
    """Check deep_gemm + SM90+ via CUDA Driver API without creating any GPU context."""
    global _CUDA_SM90_PLUS_CACHE
    if _CUDA_SM90_PLUS_CACHE is not None:
        return _CUDA_SM90_PLUS_CACHE
    ok = False
    if importlib.util.find_spec("deep_gemm") is not None:
        try:
            libcuda = ctypes.CDLL("libcuda.so.1")
            if libcuda.cuInit(0) == 0:
                cnt = ctypes.c_int(0)
                if libcuda.cuDeviceGetCount(ctypes.byref(cnt)) == 0 and cnt.value > 0:
                    dev = ctypes.c_int(0)
                    maj = ctypes.c_int(0)
                    # 75 == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
                    if (
                        libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
                        and libcuda.cuDeviceGetAttribute(
                            ctypes.byref(maj), 75, dev.value
                        )
                        == 0
                    ):
                        ok = maj.value >= 9
        except Exception:
            ok = False
    _CUDA_SM90_PLUS_CACHE = ok
    return ok


def _indexer_entry_bytes(attn_config: AttentionConfigs) -> int:
    head_dim = int(attn_config.indexer_head_dim or 0)
    head_num = int(attn_config.indexer_head_num or 0)
    if (
        _has_sm90_plus_without_cuda_ctx()
        and head_dim == 128
        and head_num in (8, 16, 32, 64)
    ):
        return 132
    return int(attn_config.indexer_head_dim or 128) * 2


class LongCat25(DeepSeekV2):
    """Meituan LongCat-2.5 model (text/VL decoder + ScMoE + Over-Embedding)."""

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.vocab_size = 163840
        config.max_seq_len = 8192
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        cls._from_hf(config, ckpt_path)
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"config.json not found in {ckpt_path}")
        with open(config_path) as reader:
            config_json = json.loads(reader.read())

        def _opt(mapping: dict, key: str, default=None):
            return mapping[key] if key in mapping else default

        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = _opt(
            config_json, "num_key_value_heads", config.attn_config.head_num
        )
        config.num_layers = _opt(
            config_json, "num_layers", _opt(config_json, "num_hidden_layers", 0)
        )
        config.vocab_size = config_json["vocab_size"]
        config.hidden_size = config_json["hidden_size"]
        config.layernorm_eps = _opt(config_json, "rms_norm_eps", 1e-05)
        config.max_seq_len = _opt(config_json, "max_position_embeddings", 8192)
        config.tie_word_embeddings = _opt(config_json, "tie_word_embeddings", False)
        config.config_dtype = (
            _opt(config_json, "dtype") or _opt(config_json, "torch_dtype") or "bfloat16"
        )
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"

        ffn_hidden = _opt(
            config_json, "ffn_hidden_size", _opt(config_json, "intermediate_size")
        )
        if ffn_hidden:
            config.inter_size = int(ffn_hidden)
            config.dense_inter_size = config.inter_size

        # MLA geometry
        config.attn_config.use_mla = bool(_opt(config_json, "use_mla", 1))
        q_lora_rank = _opt(config_json, "q_lora_rank")
        config.attn_config.q_lora_rank = (
            int(q_lora_rank) if q_lora_rank is not None else 0
        )
        kv_lora_rank = _opt(config_json, "kv_lora_rank")
        config.attn_config.kv_lora_rank = (
            int(kv_lora_rank) if kv_lora_rank is not None else 0
        )
        config.attn_config.nope_head_dim = config_json["qk_nope_head_dim"]
        config.attn_config.rope_head_dim = config_json["qk_rope_head_dim"]
        config.attn_config.v_head_dim = config_json["v_head_dim"]
        config.attn_config.size_per_head = (
            config.attn_config.nope_head_dim + config.attn_config.rope_head_dim
        )
        config.attn_config.rope_config.dim = config.attn_config.rope_head_dim
        config.attn_config.rope_config.offset = config.attn_config.nope_head_dim

        config.attn_config.rope_config.base = int(
            _opt(config_json, "rope_theta", 10000)
        )
        config.attn_config.rope_config.style = 0 if config.attn_config.use_mla else 5

        rope_scaling = _opt(config_json, "rope_scaling") or _opt(
            config_json, "rope_parameters"
        )
        if rope_scaling is not None:
            config.attn_config.rope_config.scale = rope_scaling["factor"]
            config.attn_config.rope_config.factor1 = float(
                _opt(rope_scaling, "beta_slow", 1)
            )
            config.attn_config.rope_config.factor2 = float(
                _opt(rope_scaling, "beta_fast", 32)
            )
            config.attn_config.rope_config.max_pos = rope_scaling[
                "original_max_position_embeddings"
            ]
            scaling_factor = rope_scaling["factor"]
            mscale = _opt(rope_scaling, "mscale", 1)
            mscale_all_dim = _opt(rope_scaling, "mscale_all_dim", 1)
            config.deepseek_rope_mscale = mscale
            config.deepseek_mscale_all_dim = mscale_all_dim
            config.attn_config.rope_config.mscale = yarn_get_mscale(
                scaling_factor, mscale
            ) / yarn_get_mscale(scaling_factor, mscale_all_dim)
            softmax_mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
            config.attn_config.softmax_extra_scale = softmax_mscale * softmax_mscale

        rope_interleave = bool(_opt(config_json, "rope_interleave", True))
        config.attn_config.rope_config.is_neox_style = not rope_interleave
        indexer_rope_interleave = bool(
            _opt(config_json, "indexer_rope_interleave", True)
        )
        config.attn_config.rope_config.indexer_is_neox_style = (
            not indexer_rope_interleave
        )

        # MoE config (LongCat uses softmax routing without top-k renormalization)
        config.scoring_func = 0  # softmax
        config.routed_scaling_factor = config_json["routed_scaling_factor"]
        config.moe_k = config_json["moe_topk"]
        config.expert_num = config_json["n_routed_experts"]
        config.moe_inter_size = config_json["expert_ffn_hidden_size"]
        config.has_moe_norm = bool(_opt(config_json, "norm_topk_prob", False))
        config.moe_style = 2  # shared + routed experts
        config.moe_n_group = 1
        config.moe_topk_group = 1
        config.n_shared_experts = 1
        config.moe_layer_index = list(range(config.num_layers))

        # DSA sparse indexer
        if _opt(config_json, "index_topk") is not None:
            config.attn_config.is_sparse = True
            config.attn_config.indexer_head_dim = config_json["index_head_dim"]
            config.attn_config.indexer_head_num = config_json["index_n_heads"]
            config.attn_config.indexer_topk = config_json["index_topk"]

        use_scmoe = bool(_opt(config_json, "use_scmoe", True))
        cli_factor = int(_opt(config_json, "cli_factor", 2 if use_scmoe else 1))
        oe_ratio = _opt(config_json, "oe_vocab_size_ratio")
        enable_oe = bool(
            _opt(config_json, "enable_over_embedding", oe_ratio is not None)
        )
        oe_n = int(_opt(config_json, "oe_neighbor_num", 5))
        oe_k = int(_opt(config_json, "oe_split_num", 4))
        oe_ignore = _parse_oe_ignore_tokens(_opt(config_json, "oe_ignore_tokens"))
        vision_cfg = _opt(config_json, "visual_config") or _opt(
            config_json, "vision_config"
        )
        quantizer_cfg = _opt(config_json, "visual_quantizer_config") or _opt(
            config_json, "quantizer_config"
        )
        video_cfg = _opt(config_json, "video_config")
        bridge_cfg = _opt(config_json, "bridge_config")
        if bridge_cfg is None and vision_cfg is not None:
            bridge_cfg = {
                "intermediate_size": int(
                    _opt(vision_cfg, "bridge_intermediate_size", 16384)
                ),
                "hidden_size": int(config.hidden_size),
            }

        config.longcat_extra_config = {
            "mla_scale_q_lora": bool(_opt(config_json, "mla_scale_q_lora", False)),
            "mla_scale_kv_lora": bool(_opt(config_json, "mla_scale_kv_lora", False)),
            "use_scmoe": use_scmoe,
            "cli_factor": cli_factor,
            "zero_expert_num": int(_opt(config_json, "zero_expert_num", 0)),
            "zero_expert_type": str(_opt(config_json, "zero_expert_type", "identity")),
            "index_init_tokens": int(_opt(config_json, "index_init_tokens", 16)),
            "index_local_tokens": int(_opt(config_json, "index_local_tokens", 1024)),
            "index_dtype": str(_opt(config_json, "index_dtype", "bf16")),
            "index_k_norm_type": str(_opt(config_json, "index_k_norm_type", "rms")),
            "enable_over_embedding": enable_oe,
            "oe_vocab_size_ratio": float(oe_ratio) if oe_ratio is not None else 0.0,
            "oe_neighbor_num": oe_n,
            "oe_split_num": oe_k,
            "oe_ignore_tokens": oe_ignore,
            "oe_embed_dim": int(_opt(config_json, "oe_embed_dim", 512)),
            "eos_token_id": _opt(config_json, "eos_token_id", 2),
            "vision_config": vision_cfg,
            "quantizer_config": quantizer_cfg,
            "video_config": video_cfg,
            "bridge_config": bridge_cfg,
            "mtp_num_layers": int(
                _opt(
                    config_json,
                    "mtp_num_layers",
                    _opt(config_json, "num_nextn_predict_layers", 0),
                )
            ),
            "mtp_replicate_modules": bool(
                _opt(config_json, "mtp_replicate_modules", True)
            ),
            "mtp_disable_over_tokenizer": bool(
                _opt(config_json, "mtp_disable_over_tokenizer", True)
            ),
            "mtp_reuse_base_embedding": bool(
                _opt(config_json, "mtp_reuse_base_embedding", False)
            ),
        }

        if vision_cfg is not None and bool(_opt(vision_cfg, "enable", True)):
            image_start_id = int(
                _opt(
                    vision_cfg,
                    "image_start_token_id",
                    _opt(config_json, "image_start_token_id", 223),
                )
            )
            image_end_id = int(
                _opt(
                    vision_cfg,
                    "image_end_token_id",
                    _opt(config_json, "image_end_token_id", 222),
                )
            )
            image_pad_id = int(
                _opt(
                    vision_cfg,
                    "image_pad_token_id",
                    _opt(
                        config_json,
                        "image_token_id",
                        _opt(vision_cfg, "image_token_id", 221),
                    ),
                )
            )
            video_start_id = int(
                _opt(
                    video_cfg or {},
                    "video_start_token_id",
                    _opt(config_json, "video_start_token_id", 216),
                )
            )
            video_end_id = int(
                _opt(
                    video_cfg or {},
                    "video_end_token_id",
                    _opt(config_json, "video_end_token_id", 215),
                )
            )
            video_place_id = int(
                _opt(
                    video_cfg or {},
                    "video_place_token_id",
                    _opt(config_json, "video_token_id", 214),
                )
            )
            config.mm_model_config.is_multimodal = True
            config.mm_model_config.mm_sep_tokens = [
                [image_start_id, image_end_id],
                [video_start_id, video_end_id],
            ]
            config.mm_related_params.config.update(
                {
                    "ckpt_path": ckpt_path,
                    "vision_config": vision_cfg,
                    "quantizer_config": quantizer_cfg,
                    "video_config": video_cfg,
                    "bridge_config": bridge_cfg,
                    "hidden_size": config.hidden_size,
                    "rms_norm_eps": config.layernorm_eps,
                    "image_start_token_id": image_start_id,
                    "image_end_token_id": image_end_id,
                    "image_pad_token_id": image_pad_id,
                    "image_token_id": image_pad_id,
                    "video_start_token_id": video_start_id,
                    "video_end_token_id": video_end_id,
                    "video_place_token_id": video_place_id,
                    "video_token_id": video_place_id,
                }
            )

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        extra = model_config.longcat_extra_config or {}
        use_scmoe = bool(extra["use_scmoe"] if "use_scmoe" in extra else False)
        enable_oe = bool(
            extra["enable_over_embedding"]
            if "enable_over_embedding" in extra
            else False
        )

        default_desc = KVCacheSpecDesc()
        default_desc.tag = "default"
        default_desc.cache_type = (
            KVCacheSpecType.MLA
            if model_config.attn_config.use_mla
            else KVCacheSpecType.MHA
        )

        indexer_bytes = _indexer_entry_bytes(model_config.attn_config)
        no_pe = int(model_config.attn_config.kv_lora_rank or 512)
        rope = int(model_config.attn_config.rope_head_dim or 64)
        if model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8:
            attn1_bytes = no_pe + (no_pe // 128) * 4 + rope * 2
        else:
            attn1_bytes = (no_pe + rope) * 2

        per_layer_descs = []
        for layer_id in range(model_config.num_layers):
            descs = [default_desc]
            if model_config.attn_config.is_sparse:
                descs.append(_make_opaque_kv_desc("indexer_kv", indexer_bytes))
            if use_scmoe:
                descs.append(_make_opaque_kv_desc("attn1_kv", attn1_bytes))
            if enable_oe and layer_id == 0:
                descs.append(_make_opaque_kv_desc("oe_token_kv", 4))
            per_layer_descs.append(descs)

        model_config.kv_cache_spec_descs = per_layer_descs

    @staticmethod
    def get_weight_cls():
        from rtp_llm.models.longcat.longcat_weight import LongCat25Weight

        return LongCat25Weight

    def _create_python_model(self) -> Optional[Any]:
        from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import LongCat25Model

        self.py_model = LongCat25Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


class LongCat25Mtp(LongCat25):
    """Meituan LongCat-2.5 single-layer dense MTP draft model."""

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config.num_layers = 1
        config.is_mtp = True
        config.moe_layer_index = []
        config.moe_style = 0
        config.expert_num = 0
        extra = dict(config.longcat_extra_config or {})
        extra["use_scmoe"] = False
        extra["cli_factor"] = 1
        extra["zero_expert_num"] = 0
        if (
            extra["mtp_disable_over_tokenizer"]
            if "mtp_disable_over_tokenizer" in extra
            else True
        ):
            extra["enable_over_embedding"] = False
        config.longcat_extra_config = extra
        config.mm_model_config.is_multimodal = False
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        default_desc = KVCacheSpecDesc()
        default_desc.tag = "default"
        default_desc.cache_type = (
            KVCacheSpecType.MLA
            if model_config.attn_config.use_mla
            else KVCacheSpecType.MHA
        )
        descs = [default_desc]
        if model_config.attn_config.is_sparse:
            descs.append(
                _make_opaque_kv_desc(
                    "indexer_kv", _indexer_entry_bytes(model_config.attn_config)
                )
            )
        model_config.kv_cache_spec_descs = [descs]

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model: BaseModel, draft_model_config: ModelConfig
    ) -> Sequence[str]:
        extra = draft_model_config.longcat_extra_config or {}
        if (
            extra["mtp_reuse_base_embedding"]
            if "mtp_reuse_base_embedding" in extra
            else False
        ):
            ckpt_path = draft_model_config.ckpt_path or ""
            index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
            has_mtp_embed = False
            if os.path.exists(index_path):
                with open(index_path) as f:
                    index_data = json.load(f)
                    weight_map = (
                        index_data["weight_map"] if "weight_map" in index_data else {}
                    )
                    has_mtp_embed = "model.mtp.embed_tokens.weight" in weight_map
            if not has_mtp_embed:
                return (W.embedding, W.lm_head)
        return (W.lm_head,)

    @staticmethod
    def get_weight_cls():
        from rtp_llm.models.longcat.longcat_weight import LongCat25MtpWeight

        return LongCat25MtpWeight

    def _create_python_model(self) -> Optional[Any]:
        from rtp_llm.models_py.model_desc.longcat.longcat_2_5_mtp import (
            LongCat25MtpModel,
        )

        self.py_model = LongCat25MtpModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


register_model(
    "longcat_2_5",
    LongCat25,
    ["LongcatCausalLM"],
    ["meituan-longcat/LongCat-2.5"],
)
register_model(
    "longcat_2_5_mtp",
    LongCat25Mtp,
    ["LongcatCausalLMNextN"],
)
