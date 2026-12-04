"""DeepSeek-V4 model entry point (skeleton).

This file establishes the registration and HF config parsing for DeepseekV4.
For M0 the forward path is intentionally not wired up — `_create_python_model`
raises so the engine fails fast if you try to actually run inference. Subsequent
milestones (M1 mHC, M2 HCA, M3 CSA, M4 heterogeneous KV cache) flesh out the
real model body in `rtp_llm/models_py/model_desc/deepseek_v4_model.py`.

Key V4 architecture differences vs V3:

  - MQA single-KV-head with head_dim=512 (no kv_lora_rank, no v_head_dim split)
  - Per-layer attention type from `compress_ratios`: 0=SWA-only, 4=CSA, 128=HCA
  - mHC residual: residual stream lives in [n_hc=4, hidden_size]
  - Grouped output projection: n_h heads -> g groups -> o_lora_rank -> hidden
  - Lightning indexer with FP4 QK / BF16 score for CSA (top-k selection)
  - Sliding-window bypass + per-head learnable attention sink in softmax denom
  - sqrt(softplus) MoE scoring (scoring_func=2), no n_group/topk_group
  - First `num_hash_layers` MoE layers route via deterministic token-id hash
  - SwiGLU clamping (linear in [-swiglu_limit,limit], gate <= limit)
  - Dual RoPE bases: rope_theta=10000 main, compress_rope_theta=160000 for
    compressed K branch
"""

import json
import logging
import os

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.deepseek_v2 import DeepSeekV2, DeepSeekV3Mtp
from rtp_llm.models.dsv4_kv_cache import (
    DSV4_FIXED_POOL_TAGS,
    HCA_STATE_TAG,
    apply_dsv4_explicit_pool_blocks,
    build_dsv4_kv_cache_spec_descs,
    resolve_dsv4_tokens_per_block,
)
from rtp_llm.ops import HybridAttentionType, KvCacheDataType
from rtp_llm.utils.model_weight import W, yarn_get_mscale

SCORING_FUNC_SOFTMAX = 0
SCORING_FUNC_SIGMOID = 1
SCORING_FUNC_SQRT_SOFTPLUS = 2  # DeepSeek-V4


def _dsv4_pool_blocks(config_value: int | None, env_name: str) -> int:
    """Resolve a positive block override while retaining direct-env callers."""
    if config_value is not None:
        return config_value if config_value > 0 else 0
    raw = os.environ.get(env_name)
    if raw is None:
        return 0
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def detect_fp4_expert_storage(weight_keys) -> "str | None":
    """Detect I8-packed-FP4 routed-expert storage from checkpoint tensor keys.

    V4 routed experts ship as I8-packed FP4 (e2m1) values plus a UE8M0
    group-32 scale tensor per projection; ``_build_routed_experts_fp4``
    consumes both.  The per-expert ``.w1/.w2/.w3.scale`` sibling keys are the
    unambiguous signature of that layout: FP8/int8-stored experts carry no
    per-expert scale tensors under this naming, so a miss leaves the estimate
    untouched.  Used by ``DeepSeekV4Weight._process_meta`` when config.json
    does not declare ``expert_dtype``.
    """
    for key in weight_keys:
        if key.endswith((".w1.scale", ".w2.scale", ".w3.scale")) and ".ffn.experts." in key:
            return "fp4"
    return None


def _require_n_shared_experts(config_json: dict) -> int:
    """Return the explicitly declared shared-expert count.

    Treating a missing value as zero is unsafe: a checkpoint can still contain
    shared-expert weights, and silently selecting the routed-only path would
    drop their contribution from every MoE layer.  Routed-only checkpoints are
    supported, but must declare ``n_shared_experts: 0`` explicitly.
    """
    if "n_shared_experts" not in config_json:
        raise ValueError(
            "DeepSeek-V4 config.json is missing required field "
            "'n_shared_experts'; set it to 0 explicitly for a routed-only "
            "checkpoint"
        )

    raw_value = config_json["n_shared_experts"]
    # JSON booleans are Python ints, so check bool explicitly. Avoid int()
    # coercion: values such as 0.5 or true must never silently switch the model
    # between routed-only and shared-expert execution.
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value < 0:
        raise ValueError(
            "DeepSeek-V4 config.json field 'n_shared_experts' must be a "
            f"non-negative integer, got {raw_value!r}"
        )
    return raw_value


def _is_ppu_flash(config):
    from rtp_llm.models_py.new_models.deepseek_v4.ppu_platform import is_ppu_flash

    return is_ppu_flash(config)


def configure_ppu_scheduler(config, scheduler):
    """Preserve FIFO admission bounds before target or draft buffers are built."""
    if not _is_ppu_flash(config):
        return
    chunk_size = int(scheduler.prefill_chunk_size)
    config._ppu_prefill_chunk_size = chunk_size
    config.moe_prefill_max_tokens_per_rank = min(
        int(scheduler.max_context_batch_size) * int(config.max_seq_len),
        max(
            int(scheduler.max_batch_tokens_size),
            chunk_size if chunk_size > 0 else int(config.max_seq_len),
        ),
    )


class DeepSeekV4(DeepSeekV2):
    """DeepSeek-V4 entry point.

    M0: parse HF config and register. Engine instantiation will fail at
    `_create_python_model` until M2 lands the HCA-only forward path.
    """

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = ModelConfig()
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.vocab_size = 129280
        config.max_seq_len = 8192
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        DeepSeekV4._from_hf(config, ckpt_path)
        return config

    @classmethod
    def _apply_kv_cache_config(
        cls, model_config: ModelConfig, kv_cache_config: KVCacheConfig
    ) -> None:
        cls._build_dsv4_kv_cache_config(model_config, kv_cache_config)

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        """Preserve direct callers that configure DSV4 through environment variables."""
        cls._build_dsv4_kv_cache_config(model_config, None)

    @classmethod
    def _build_dsv4_kv_cache_config(
        cls,
        model_config: ModelConfig,
        kv_cache_config: KVCacheConfig | None,
    ) -> None:
        """Declare the seven-pool DSV4 cache topology after runtime config parsing."""
        if model_config.kv_cache_spec_descs:
            return

        attn_config = model_config.attn_config
        layer_num = int(model_config.num_layers)

        promoted = resolve_dsv4_tokens_per_block(int(attn_config.tokens_per_block))
        if promoted is not None:
            # kernel_tokens_per_block mirrors tokens_per_block unless the user
            # asked for a distinct --kernel_seq_size_per_block; C++ derives the
            # kernel block the same way.
            if int(attn_config.kernel_tokens_per_block) == int(
                attn_config.tokens_per_block
            ):
                attn_config.kernel_tokens_per_block = promoted
            attn_config.tokens_per_block = promoted
            logging.info(
                "DeepSeek-V4 promoted tokens_per_block to %d (kernel %d)",
                attn_config.tokens_per_block,
                attn_config.kernel_tokens_per_block,
            )

        hybrid_config = model_config.hybrid_attention_config
        hybrid_config.hybrid_attention_types = [HybridAttentionType.NONE] * layer_num

        descs = build_dsv4_kv_cache_spec_descs(
            layer_num=layer_num,
            layer_compress_ratios=list(attn_config.layer_compress_ratios),
            fp8_kv=attn_config.kv_cache_dtype == KvCacheDataType.FP8,
            head_dim=int(attn_config.size_per_head),
            indexer_head_dim=int(attn_config.indexer_head_dim),
        )

        fixed_pool_blocks = _dsv4_pool_blocks(
            None if kv_cache_config is None else kv_cache_config.dsv4_fixed_pool_blocks,
            "DSV4_FIXED_POOL_BLOCKS",
        )
        if fixed_pool_blocks > 0:
            for tag in DSV4_FIXED_POOL_TAGS:
                apply_dsv4_explicit_pool_blocks(descs, tag, fixed_pool_blocks)
            logging.info(
                "DeepSeek-V4 pinned fixed pools %s to %d blocks",
                DSV4_FIXED_POOL_TAGS,
                fixed_pool_blocks,
            )
        # HCA_STATE takes a dedicated override that wins over the shared value.
        hca_state_pool_blocks = _dsv4_pool_blocks(
            (
                None
                if kv_cache_config is None
                else kv_cache_config.dsv4_hca_state_pool_blocks
            ),
            "DSV4_HCA_STATE_POOL_BLOCKS",
        )
        if hca_state_pool_blocks > 0:
            apply_dsv4_explicit_pool_blocks(descs, HCA_STATE_TAG, hca_state_pool_blocks)
            logging.info(
                "DeepSeek-V4 pinned HCA_STATE pool to %d blocks",
                hca_state_pool_blocks,
            )

        model_config.kv_cache_spec_descs = descs

    def load(self, skip_python_model: bool = False):
        if _is_ppu_flash(self.model_config):
            from rtp_llm.models_py.modules.dsv4.ppu.metadata.cache import (
                configure_indexer_cache,
            )
            from rtp_llm.models_py.modules.dsv4.ppu.manifest import validate_cache_config

            validate_cache_config(self.kv_cache_config)
            configure_indexer_cache(self.model_config)
            if self.model_config.model_type == "deepseek_v4":
                from rtp_llm.models_py.modules.dsv4.ppu.communication import (
                    maybe_warmup_ppu_tp_communication,
                )

                maybe_warmup_ppu_tp_communication(
                    self.parallelism_config,
                    options={"DSV4_PPU_TP_COMM_WARMUP": "1", **os.environ},
                )
        return super().load(skip_python_model=skip_python_model)

    @staticmethod
    def _from_hf(
        config: ModelConfig, ckpt_path: str, config_json=None
    ):  # noqa: C901  (acceptably long)
        config_path = os.path.join(ckpt_path, "config.json")
        if config_json is None:
            if not os.path.exists(config_path):
                return
            with open(config_path) as reader:
                config_json = json.loads(reader.read())

        # ---- basic geometry ----
        config.num_layers = config_json["num_hidden_layers"]
        config.hidden_size = config_json["hidden_size"]
        config.vocab_size = config_json["vocab_size"]
        config.layernorm_eps = config_json.get("rms_norm_eps", 1e-06)
        config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)
        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = config_json.get("num_key_value_heads", 1)

        # V4 is MQA with monolithic head_dim — NOT split into nope+rope.
        # Only the LAST `qk_rope_head_dim` dims of each head get RoPE.
        head_dim = config_json["head_dim"]
        rope_dim = config_json["qk_rope_head_dim"]
        config.attn_config.size_per_head = head_dim
        config.attn_config.nope_head_dim = head_dim - rope_dim  # for code that splits
        config.attn_config.rope_head_dim = rope_dim
        config.attn_config.v_head_dim = head_dim
        config.attn_config.use_mla = False  # V4 uses MQA, not MLA

        q_lora_rank = config_json.get("q_lora_rank")
        config.attn_config.q_lora_rank = int(q_lora_rank) if q_lora_rank else 0
        config.attn_config.kv_lora_rank = 0  # V4 has no KV LoRA

        # ---- RoPE: main base + separate compressed base ----
        config.attn_config.rope_config.base = int(config_json.get("rope_theta", 10000))
        config.attn_config.rope_config.dim = rope_dim
        config.attn_config.rope_config.offset = (
            head_dim - rope_dim
        )  # partial RoPE on tail
        config.attn_config.rope_config.style = 0  # interleaved by default per V4
        config.attn_config.compress_rope_theta = float(
            config_json.get("compress_rope_theta", 160000)
        )

        rope_scaling = config_json.get("rope_scaling")
        if rope_scaling is not None:
            scaling_factor = rope_scaling["factor"]
            config.attn_config.rope_config.scale = scaling_factor
            config.attn_config.rope_config.factor1 = float(
                rope_scaling.get("beta_slow", 1)
            )
            config.attn_config.rope_config.factor2 = float(
                rope_scaling.get("beta_fast", 32)
            )
            config.attn_config.rope_config.max_pos = rope_scaling[
                "original_max_position_embeddings"
            ]
            # V4 config.json doesn't carry mscale fields like V3; fall back to factor-of-2
            mscale = rope_scaling.get("mscale", 1.0)
            mscale_all_dim = rope_scaling.get("mscale_all_dim", 1.0)
            config.deepseek_rope_mscale = mscale
            config.deepseek_mscale_all_dim = mscale_all_dim
            config.attn_config.rope_config.mscale = yarn_get_mscale(
                scaling_factor, mscale
            ) / yarn_get_mscale(scaling_factor, mscale_all_dim)
            softmax_mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
            config.attn_config.softmax_extra_scale = softmax_mscale * softmax_mscale

        # ---- per-layer attention schedule ----
        compress_ratios = config_json["compress_ratios"]
        # Some checkpoints append speculative-model entries to this list. They
        # are added to the cache layout separately and must not be counted as
        # target-model layers here.
        main_ratios = compress_ratios[: config.num_layers]
        config.attn_config.layer_compress_ratios = list(main_ratios)

        # ---- output projection / SWA / sink ----
        config.attn_config.o_groups = int(config_json["o_groups"])
        config.attn_config.o_lora_rank = int(config_json["o_lora_rank"])
        config.attn_config.sliding_window = int(config_json.get("sliding_window", 0))

        # ---- sparse indexer (CSA) ----
        config.attn_config.is_sparse = True
        config.attn_config.indexer_head_dim = int(config_json["index_head_dim"])
        config.attn_config.indexer_head_num = int(config_json["index_n_heads"])
        config.attn_config.indexer_topk = int(config_json["index_topk"])

        # ---- MoE ----
        scoring_func = config_json.get("scoring_func", "softmax")
        if scoring_func == "softmax":
            config.scoring_func = SCORING_FUNC_SOFTMAX
        elif scoring_func == "sigmoid":
            config.scoring_func = SCORING_FUNC_SIGMOID
        elif scoring_func == "sqrtsoftplus":
            config.scoring_func = SCORING_FUNC_SQRT_SOFTPLUS
        else:
            raise ValueError(f"Unknown V4 scoring_func: {scoring_func}")

        config.routed_scaling_factor = config_json["routed_scaling_factor"]
        config.moe_k = config_json["num_experts_per_tok"]
        config.expert_num = config_json["n_routed_experts"]
        moe_intermediate_size = config_json["moe_intermediate_size"]
        # V4 drops n_group/topk_group constraints; explicitly zero them so any
        # downstream code falls back to plain top-k.
        config.moe_n_group = 0
        config.moe_topk_group = 0
        config.has_moe_norm = config_json.get("norm_topk_prob", False)
        n_shared_experts = _require_n_shared_experts(config_json)
        config.moe_style = 2 if n_shared_experts > 0 else 1
        config.n_shared_experts = int(n_shared_experts)
        config.inter_size = n_shared_experts * moe_intermediate_size
        config.moe_inter_size = int(moe_intermediate_size)
        # Every layer is MoE in V4 (compress_ratios doesn't include dense replacement)
        config.moe_layer_index = list(range(config.num_layers))

        # V4 routed experts ship at a narrower width than the model-wide
        # quant_algo: the checkpoint stores them as I8-packed FP4 + UE8M0
        # group scales while ``quantization_config`` only describes the
        # dense FP8 block-wise scheme (there is no ModelOptFp4-style config
        # to trigger the framework FP4 paths; see
        # _build_routed_experts_fp4).  Record the declared expert storage
        # dtype so eval_model_weight_size prices experts at their real
        # width -- the model-wide width overestimates V4-Pro by 1.81x
        # (1562GB vs 893GB on disk) and misroutes the loader.
        expert_dtype = config_json.get("expert_dtype")
        if expert_dtype is not None:
            config.expert_weight_dtype = str(expert_dtype).strip().lower()

        # ---- V4-only model-level fields ----
        config.hc_mult = int(config_json.get("hc_mult", 1))
        config.hc_sinkhorn_iters = int(config_json.get("hc_sinkhorn_iters", 0))
        config.hc_eps = float(config_json.get("hc_eps", 1e-6))
        config.swiglu_limit = float(config_json.get("swiglu_limit", 0.0))
        config.num_hash_layers = int(config_json.get("num_hash_layers", 0))

        # DSpARK weight metadata is present in the target checkpoint as well
        # as the draft view. Proposal width is deliberately not read from the
        # checkpoint: GEN_NUM_PER_CIRCLE is the runtime source of truth.
        config.dspark_noise_token_id = config_json.get("dspark_noise_token_id")
        target_layer_ids = config_json.get("dspark_target_layer_ids")
        config.dspark_target_layer_ids = (
            [int(layer_id) for layer_id in target_layer_ids]
            if target_layer_ids is not None
            else None
        )
        config.dspark_markov_rank = config_json.get("dspark_markov_rank")

        config.config_dtype = config_json.get("torch_dtype", None)

        # Keep lm_head in its checkpoint dtype (bf16).  The framework default
        # ``enable_fp32_lm_head=True`` calls _fix_fp32_lm_head which overrides
        # the AtomicWeight data_type to fp32 — useful for older models that
        # need fp32 logits accumulation, but doubles RAM (1 GiB → 2 GiB).
        # V4 sampling runs on bf16 logits like V3.
        config.enable_fp32_lm_head = False

        logging.info(
            "DeepSeek-V4 config loaded: layers=%d hidden=%d head_num=%d head_dim=%d "
            "rope_dim=%d q_lora=%d compress_ratios=%s o_groups=%d sliding=%d "
            "n_experts=%d num_hash_layers=%d hc_mult=%d swiglu_limit=%g "
            "scoring_func=%d compress_rope_theta=%g",
            config.num_layers,
            config.hidden_size,
            config.attn_config.head_num,
            config.attn_config.size_per_head,
            config.attn_config.rope_head_dim,
            config.attn_config.q_lora_rank,
            list(config.attn_config.layer_compress_ratios)[:8] + ["..."],
            config.attn_config.o_groups,
            config.attn_config.sliding_window,
            config.expert_num,
            config.num_hash_layers,
            config.hc_mult,
            config.swiglu_limit,
            config.scoring_func,
            config.attn_config.compress_rope_theta,
        )


class DeepSeekV4Mtp(DeepSeekV4, DeepSeekV3Mtp):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config.num_layers = 1
        config.attn_config.layer_compress_ratios = [0]
        config.moe_layer_index = list(range(config.num_layers))
        config.reverse_e_h_norm = True
        config.is_mtp = True
        return config


class DeepSeekV4DSpark(DeepSeekV4):
    """Runtime-fixed-width DeepSeek-V4 DSpARK proposal model."""

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        """Borrow the two full-vocabulary matrices from the target owner."""
        if not isinstance(target_model, DeepSeekV4) or isinstance(
            target_model, DeepSeekV4DSpark
        ):
            raise TypeError("DeepSeek-V4 DSpark requires a DeepSeek-V4 target owner")
        target_config = target_model.model_config
        compatible_fields = (
            "vocab_size",
            "hidden_size",
            "data_type",
            "enable_fp32_lm_head",
        )
        mismatches = [
            name
            for name in compatible_fields
            if getattr(target_config, name) != getattr(draft_model_config, name)
        ]
        if mismatches:
            details = ", ".join(
                f"{name}={getattr(target_config, name)!r}/"
                f"{getattr(draft_model_config, name)!r}"
                for name in mismatches
            )
            raise ValueError(
                "DeepSeek-V4 DSpark cannot alias semantically incompatible "
                f"target weights: {details}"
            )
        return (W.embedding, W.lm_head)

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config_path = os.path.join(ckpt_path, "config.json")
        with open(config_path) as reader:
            config_json = json.load(reader)

        target_layers = int(config_json["num_hidden_layers"])
        compress_ratios = list(config_json.get("compress_ratios", ()))
        num_dspark_layers = len(compress_ratios) - target_layers
        if num_dspark_layers <= 0:
            # The published V4-Flash checkpoint stores mtp.0/1/2.  Fail with
            # a useful message for an incompatible checkpoint instead of
            # silently building the target layer count as a draft.
            raise ValueError(
                "DeepSeek-V4 DSpARK checkpoint must include trailing draft "
                "compress_ratios for mtp.* layers"
            )
        if any(int(ratio) != 0 for ratio in compress_ratios[-num_dspark_layers:]):
            raise ValueError("DeepSeek-V4 DSpARK draft layers must all use SWA")

        config.num_layers = num_dspark_layers
        config.attn_config.layer_compress_ratios = [0] * num_dspark_layers
        config.moe_layer_index = list(range(num_dspark_layers))
        config.num_hash_layers = 0
        config.is_mtp = True
        return config


register_model("deepseek_v4", DeepSeekV4, ["DeepseekV4ForCausalLM"])
register_model("deepseek_v4_mtp", DeepSeekV4Mtp, ["DeepseekV4ForCausalLMNextN"])
register_model("deepseek_v4_dspark", DeepSeekV4DSpark, ["DSparkDraftModel"])
