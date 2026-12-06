"""Hy4-flash (hy_v4_flash) model descriptors (config parsing + registration).

Reference: huggingface/transformers PR #50903 @ c2ec850
(src/transformers/models/hy_v4_flash/, authoritative modular file +
inherited hy_v4/hy_v4_vl modeling).

Layout of the 42 decoder layers (checkpoint layer_types, one-based
engram_layer_ids):
  * indexed (``deepseek_sparse_attention``): layers 0,1,5,9,...,41 — 32 heads,
    gated MLA + compressed Lightning indexer (topk 2048 over 4-token groups);
  * sliding (``sliding_attention``): the remaining 30 — 64 heads, window 512;
  * layer 0 is dense, the remaining 41 are l-MoE (512 experts, topk 16,
    sigmoid+bias router, latent expert width 1536);
  * Engram memory blocks on one-based layers 2/12/22/32 (0-based 1/11/21/31);
    their ~64B of hash tables are host-staged by the module layer (dsv41
    precedent), NOT declared as loader weights;
  * hidden states flow as iHC streams [B, S, hc_mult=4, 3072].

Quantization of the FP8 release (tencent/Hy4-flash-FP8): e4m3 + 128x128
blocks with ``.weight_scale_inv`` scales stored BF16; the DeepSeek-V3 MLA
naming (q_a/q_b/kv_a/kv_b/o_proj + e_score_correction_bias) matches the
generic mla_*/attn_*/moe_* loader keys, so the framework per-block FP8 path
dispatches without a model-specific quant subclass.
"""

import json
import logging
import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.models.hy4flash.weight import Hy4FlashWeight
from rtp_llm.utils.model_weight import W

SCORING_FUNC_SIGMOID = 1


class Hy4Flash(DeepSeekV2):
    """Tencent Hy4-flash (hy_v4_flash) entry point (target model)."""

    _is_hy4_target: bool = True

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        from rtp_llm.models.hy4flash.kv_cache import configure_hy4_kv_cache

        configure_hy4_kv_cache(model_config, kv_cache_config)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config_path = os.path.join(ckpt_path, "config.json")
        with open(config_path) as reader:
            raw = json.load(reader)
        text_sub = raw["text_config"] if "text_config" in raw else {}
        text = {**raw, **text_sub}
        text.pop("text_config", None)
        text.pop("vision_config", None)
        text["checkpoint_path"] = ckpt_path

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        if not config.model_type:
            config.model_type = str(
                (text["model_type"] if "model_type" in text else "") or "hy_v4_flash"
            )
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        Hy4Flash._from_hf(config, ckpt_path, config_json=text)

        # Full text dict for the python module layer (swa shape, engram
        # layout, indexer detail, rope tables, hc params all live here).
        config.hy4_config = text
        vis_cfg = raw["vision_config"] if "vision_config" in raw else None
        config.mm_model_config.is_multimodal = bool(vis_cfg)
        config.mm_model_config.mm_position_ids_style = 2
        image_token_id = int(
            text["image_token_id"] if "image_token_id" in text else 120120
        )
        video_token_id = int(
            text["video_token_id"] if "video_token_id" in text else 120124
        )
        config.mm_model_config.mm_sep_tokens = [[image_token_id], [video_token_id]]
        config.mm_related_params.config["hy4_config"] = {
            "text_config": text,
            "vision_config": vis_cfg if vis_cfg is not None else {},
            "dfly": {
                k: v
                for k, v in raw.items()
                if k.startswith("dfly") or k == "speculative_config"
            },
        }
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str, config_json=None):
        config_path = os.path.join(ckpt_path, "config.json")
        if config_json is None:
            if not os.path.exists(config_path):
                return
            with open(config_path) as reader:
                config_json = json.load(reader)

        def _opt(key: str, default=None):
            return config_json[key] if key in config_json else default

        config.num_layers = int(config_json["num_hidden_layers"])
        config.hidden_size = int(config_json["hidden_size"])
        config.vocab_size = int(config_json["vocab_size"])
        config.layernorm_eps = float(_opt("rms_norm_eps", 1e-5))
        config.tie_word_embeddings = bool(_opt("tie_word_embeddings", False))
        config.max_seq_len = int(_opt("max_position_embeddings", 1048576))
        config.attn_config.head_num = int(config_json["num_attention_heads"])
        config.attn_config.kv_head_num = int(
            _opt("num_key_value_heads", config.attn_config.head_num)
        )
        qk_nope = int(config_json["qk_nope_head_dim"])
        qk_rope = int(config_json["qk_rope_head_dim"])
        config.attn_config.size_per_head = qk_nope + qk_rope
        config.attn_config.nope_head_dim = qk_nope
        config.attn_config.rope_head_dim = qk_rope
        config.attn_config.v_head_dim = int(config_json["v_head_dim"])
        config.attn_config.use_mla = True
        config.attn_config.q_lora_rank = int(config_json["q_lora_rank"])
        config.attn_config.kv_lora_rank = int(config_json["kv_lora_rank"])
        config.attn_config.sliding_window = int(_opt("sliding_window", 0))
        engram_ids = [
            int(x) - 1
            for x in (_opt("engram_layer_ids") or [])
            if 0 < int(x) <= config.num_layers
        ]
        config.attn_config.v41_kv_source_layer_ids = engram_ids
        rope_parameters = _opt("rope_parameters") or {}
        indexed_rope = (
            (
                rope_parameters["deepseek_sparse_attention"]
                if "deepseek_sparse_attention" in rope_parameters
                else None
            )
            or (
                rope_parameters["indexed_attention"]
                if "indexed_attention" in rope_parameters
                else None
            )
            or rope_parameters
        )
        config.attn_config.rope_config.base = int(
            indexed_rope["rope_theta"] if "rope_theta" in indexed_rope else 10000000
        )
        config.attn_config.rope_config.dim = qk_rope
        config.attn_config.rope_config.offset = qk_nope  # partial RoPE on tail
        config.attn_config.rope_config.style = 1  # interleaved pairs
        # MROPE combo_position_ids carry 3 ints/token (t/h/w planes): the
        # gatherer's memcpy width follows index_factor. Leaving it at the
        # default 1 truncates the interleaved stream (text survives only
        # because the planes broadcast equal; multimodal garbles the
        # prefill positions and decode writes 3 ints into a 1-int pinned
        # slot — OOB). Mirrors the qwen3_vl wiring (mm workflow E2E
        # blocker 2).
        config.attn_config.rope_config.index_factor = 3

        # ---- sparse indexer (compressed Lightning indexer or token-level DSA) ----
        config.attn_config.is_sparse = True
        if "use_compressed_indexer" in config_json:
            use_compressed = bool(config_json["use_compressed_indexer"])
        else:
            use_compressed = any(
                k in config_json
                for k in (
                    "compressed_indexer_compress_ratio",
                    "compressed_indexer_group_topk",
                    "compressed_indexer_num_attention_heads",
                    "compressed_indexer_head_dim",
                )
            )
        if use_compressed:
            config.attn_config.indexer_head_dim = int(
                _opt("compressed_indexer_head_dim", 128)
            )
            config.attn_config.indexer_head_num = int(
                _opt("compressed_indexer_num_attention_heads", 16)
            )
            group_topk = int(_opt("compressed_indexer_group_topk", 512))
            config.attn_config.indexer_topk = group_topk * int(
                _opt("compressed_indexer_compress_ratio", 4)
            )
        else:
            config.attn_config.indexer_head_dim = int(_opt("index_head_dim", 128))
            config.attn_config.indexer_head_num = int(_opt("index_n_heads", 32))
            config.attn_config.indexer_topk = int(_opt("index_topk", 2048))
        if not _opt("moe_router_use_sigmoid", True):
            raise ValueError("hy_v4_flash: only sigmoid routing is supported")
        config.scoring_func = SCORING_FUNC_SIGMOID
        config.routed_scaling_factor = float(config_json["routed_scaling_factor"])
        config.moe_k = int(config_json["num_experts_per_tok"])
        config.expert_num = int(config_json["n_routed_experts"])
        # n_group/topk_group are 1 in the reference (group logic is identity);
        # zero them so downstream falls back to plain top-k as in V4.
        config.moe_n_group = 0
        config.moe_topk_group = 0
        config.has_moe_norm = bool(_opt("norm_topk_prob", True))
        n_shared_experts = int(_opt("n_shared_experts", 1))
        config.moe_style = 2 if n_shared_experts > 0 else 1
        config.n_shared_experts = n_shared_experts
        moe_inter = int(config_json["moe_intermediate_size"])
        config.inter_size = n_shared_experts * moe_inter
        config.moe_inter_size = moe_inter
        mlp_layer_types = _opt("mlp_layer_types") or (
            ["dense"] + ["sparse"] * (config.num_layers - 1)
        )
        config.moe_layer_index = [
            i for i, kind in enumerate(mlp_layer_types) if kind == "sparse"
        ]
        config.hc_mult = int(_opt("hc_mult", 4))
        config.hc_sinkhorn_iters = 0
        config.hc_eps = float(_opt("hc_eps", 1e-6))
        config.swiglu_limit = float(_opt("swiglu_limit", 10.0))
        config.num_hash_layers = 0
        # lm_head runs bf16: the fp32 upcast (reference numerics) trips
        # CUBLAS_STATUS_EXECUTION_FAILED in the DSpark propose-role
        # computeLogits (plain cublasSgemm fp32 path, r3) while the bf16
        # path (cublasGemmEx) is the dsv41-dspark CI-proven lane; bf16
        # also quarters the lm_head's resident + per-step traffic (the
        # optimization plan's P4 item pulled forward).
        config.enable_fp32_lm_head = False
        config.special_tokens.bos_token_id = int(_opt("bos_token_id", 0))
        config.special_tokens.eos_token_id = int(_opt("eos_token_id", 1))
        config.special_tokens.pad_token_id = int(_opt("pad_token_id", -1))
        config.config_dtype = _opt("dtype") or _opt("torch_dtype", "bfloat16")
        logging.info(
            "Hy4-flash config loaded: layers=%d hidden=%d heads=%d/%d(swa) "
            "q_lora=%d kv_lora=%d qk=%d+%d v=%d window=%d indexer_topk=%d "
            "experts=%d topk=%d shared=%d latent=%d inter=%d hc_mult=%d "
            "swiglu_limit=%g routed_scale=%g mlp_sparse=%s engram_layers=%s",
            config.num_layers,
            config.hidden_size,
            config.attn_config.head_num,
            int(_opt("swa_num_attention_heads", 0)),
            config.attn_config.q_lora_rank,
            config.attn_config.kv_lora_rank,
            config.attn_config.nope_head_dim,
            config.attn_config.rope_head_dim,
            config.attn_config.v_head_dim,
            config.attn_config.sliding_window,
            config.attn_config.indexer_topk,
            config.expert_num,
            config.moe_k,
            config.n_shared_experts,
            int(_opt("routed_expert_hidden_size", 0)),
            config.moe_inter_size,
            config.hc_mult,
            config.swiglu_limit,
            config.routed_scaling_factor,
            config.moe_layer_index[:2],
            _opt("engram_layer_ids"),
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel

        self.py_model = Hy4FlashModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            moe_config=self.moe_config,
            repeat_layer_weights=self.repeat_layer_weights,
        )

    @staticmethod
    def get_weight_cls():
        return Hy4FlashWeight


class Hy4FlashDfly(Hy4Flash):
    """DFLY speculative DRAFT entry (hy_v4_flash ``model.dfly_layers.*``).

    Registration + config derivation only (M3): the draft reads the SAME
    checkpoint config (the ``dfly_*`` keys live at the raw top level, so
    ``Hy4Flash._create_config`` already merged them into
    ``hy4_config`` / ``mm_related_params``), then mirrors the
    DeepSeekV4Mtp pattern (deepseek_v4.py:1077-1086): num_layers =
    ``dfly_num_hidden_layers``, dense-only MLP (``moe_layer_index = []``),
    ``is_mtp = True``. The draft modules live in
    ``rtp_llm/models_py/modules/hy4flash/dfly.py`` and the framework-facing
    model lives in ``rtp_llm/models_py/model_desc/hy4flash/dfly_model.py``.

    Draft geometry facts (tencent/Hy4-flash-FP8): 5 layers, indexed-layer
    attention shape (32 heads, no indexer tensors), dense MLP width
    checkpoint-derived (9216, NOT in config.json), shared target
    embedding/lm_head, target KV/index layers [25,29,33,37,41],
    mask_token_id 120009, mtp_fusion "slot0".
    """

    _is_hy4_target: bool = False

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        text = dict(config.hy4_config or {})
        dfly = {key: value for key, value in text.items() if key.startswith("dfly_")}
        required = (
            "dfly_num_hidden_layers",
            "dfly_target_kv_layers",
            "dfly_target_index_layer",
            "dfly_target_index_topk",
            "dfly_mask_token_id",
            "dfly_mtp_fusion",
            "dfly_enable_hidden_correction",
        )
        missing = [key for key in required if key not in dfly]
        if missing:
            raise ValueError(
                f"HY4_DFLY_CONFIG: checkpoint config at {ckpt_path} misses the "
                f"dfly keys {missing}"
            )
        num_draft_layers = int(dfly["dfly_num_hidden_layers"])
        # hy4_config keeps the TARGET layer count even on this draft config.
        target_layers = int(text["num_hidden_layers"])
        if num_draft_layers < 1:
            raise ValueError(
                f"HY4_DFLY_CONFIG: dfly_num_hidden_layers={num_draft_layers} "
                "must be >= 1"
            )
        for key in ("dfly_target_kv_layers", "dfly_target_index_layer"):
            layers = [int(x) for x in dfly[key]]
            if len(layers) != num_draft_layers:
                raise ValueError(
                    f"HY4_DFLY_TARGET_LAYERS: {key} has {len(layers)} entries, "
                    f"expected dfly_num_hidden_layers={num_draft_layers}"
                )
            out_of_range = [x for x in layers if not 0 <= x < target_layers]
            if out_of_range:
                raise ValueError(
                    f"HY4_DFLY_TARGET_LAYERS: {key} entries {out_of_range} "
                    f"outside the target layer range [0, {target_layers})"
                )
        if str(dfly["dfly_mtp_fusion"]) != "slot0":
            raise ValueError(
                f"HY4_DFLY_FUSION_MODE: only 'slot0' is supported, got "
                f"{dfly['dfly_mtp_fusion']!r}"
            )
        config.num_layers = num_draft_layers
        config.model_type = "hy_v4_flash_dfly"
        config.moe_layer_index = []  # dense-only MLP in every draft layer
        config.is_mtp = True
        raw_block_size = dfly["dfly_block_size"] if "dfly_block_size" in dfly else None
        if (
            raw_block_size is not None
            and int(raw_block_size) > 1
            and int(config.gen_num_per_cycle or 0) <= 0
        ):
            config.gen_num_per_cycle = int(raw_block_size) - 1
        # ---- DSpARK engine metadata (model_factory._setup_dspark_configs
        # validates these before the draft python model exists) ----
        # The noise/mask token the engine fills the non-anchor query columns
        # with (MtpCompute.prepareDSparkProposeInput). Validated against the
        # input vocabulary, same as the dsv4/qwen precedents.
        config.dspark_noise_token_id = int(dfly["dfly_mask_token_id"])
        # DFLY never samples from the anchor column: the query block is one
        # conditioning anchor + num_speculative_tokens prediction rows
        # (Hy4DflyArgs.query_width = gamma + 1; qwen_3_dspark.py:94-96
        # precedent). With the default True the engine would build gamma-wide
        # combo blocks and the PROPOSE graph geometry (num_tokens_per_bs)
        # would disagree with the draft's query width.
        config.dspark_sample_from_anchor = False
        # Rank of the engine-side Markov correction weights. DFLY does its
        # previous-token correction in-model (hy4_dfly_corr_*), so the
        # engine-side bias must be a no-op: the weight loader declares zero
        # [vocab, 1] rank-1 globals whose bias is exactly 0 (see
        # Hy4FlashDflyWeight). Rank must be > 0 to pass validation.
        config.dspark_markov_rank = 1
        # dspark_target_layer_ids: the engine requires unique/ordered ids
        # below the TARGET layer count (which a --hack_layer_num run shrinks
        # below the checkpoint's dfly_target_kv_layers [25,29,33,37,41]).
        # Unlike dsv4/qwen DSpark, the hy4 DFLY commit channel consumes the
        # target's FINAL hidden rows (GptModelOutputs.all_hidden_states ->
        # last_hidden_states), not per-layer aux captures, so these ids have
        # no hy4-side consumer — publish the draft's own layer indices, which
        # are structurally valid for both the full and hacked targets.
        config.dspark_target_layer_ids = list(range(num_draft_layers))
        # The draft's KV spec derivation (configure_hy4_kv_cache) slices
        # hy4_config["layer_types"] over num_layers: without this override a
        # 5-layer draft would inherit the TARGET's sliding layers and declare
        # swa_kv pools it never uses. Every DFLY draft layer is the indexed
        # attention shape.
        draft_text = dict(text)
        draft_text["layer_types"] = ["indexed_attention"] * num_draft_layers
        draft_text["indexer_types"] = ["full"] * num_draft_layers
        config.hy4_config = draft_text
        logging.info(
            "Hy4-flash DFLY draft config loaded: layers=%d target_kv=%s "
            "target_index=%s index_topk=%d mask_token=%d "
            "hidden_correction=%s fusion=%s local_window=%s "
            "dspark_metadata=noise=%d sample_from_anchor=False rank=1",
            num_draft_layers,
            list(dfly["dfly_target_kv_layers"]),
            list(dfly["dfly_target_index_layer"]),
            int(dfly["dfly_target_index_topk"]),
            int(dfly["dfly_mask_token_id"]),
            bool(dfly["dfly_enable_hidden_correction"]),
            dfly["dfly_mtp_fusion"],
            (
                dfly["dfly_context_local_window"]
                if "dfly_context_local_window" in dfly
                else None
            ),
            config.dspark_noise_token_id,
        )
        return config

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        self.py_model = Hy4FlashDflyModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

    @staticmethod
    def get_weight_cls():
        from rtp_llm.models.hy4flash.weight import Hy4FlashDflyWeight

        return Hy4FlashDflyWeight

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        """Borrow the full-vocabulary matrices from the target owner
        (DeepSeekV4DSpark pattern, deepseek_v4.py:1210)."""
        try:
            is_target = bool(target_model._is_hy4_target)
        except AttributeError:
            is_target = False
        if not is_target:
            raise TypeError(
                "Hy4-flash DFLY requires a hy_v4_flash target owner, got "
                f"{type(target_model).__name__}"
            )
        target_config = target_model.model_config
        # enable_fp32_lm_head locks the C++ lm_head dtype the PROPOSE rows
        # feed (PyWrappedModel::callForwardPostLayers): the draft inherits the
        # flag from the target config build, so include it in the lock
        # (deepseek_v4.py:1229-1233 precedent).
        compatible_pairs = (
            ("vocab_size", target_config.vocab_size, draft_model_config.vocab_size),
            ("hidden_size", target_config.hidden_size, draft_model_config.hidden_size),
            ("data_type", target_config.data_type, draft_model_config.data_type),
            (
                "enable_fp32_lm_head",
                target_config.enable_fp32_lm_head,
                draft_model_config.enable_fp32_lm_head,
            ),
        )
        mismatches = [name for name, lhs, rhs in compatible_pairs if lhs != rhs]
        if mismatches:
            raise ValueError(
                "Hy4-flash DFLY cannot alias incompatible target weights: "
                + ", ".join(mismatches)
            )
        return (W.embedding, W.lm_head)


register_model("hy_v4_flash", Hy4Flash, ["HYV4FlashForConditionalGeneration"])
register_model("hy_v4_flash_dfly", Hy4FlashDfly, ["HYV4DFlyForCausalLM"])
register_model("hy_v4", Hy4Flash, ["HYV4ForCausalLM"])
register_model("hy_v4_vl", Hy4Flash, ["HYV4VLForConditionalGeneration"])
register_model("hy_v4_dfly", Hy4FlashDfly, ["HYV4ForCausalLMDFly"])
