"""MiniMax-M3 Pro five-layer DSpARK draft on main's speculative model contract.

Ported from MiniMax-M3.1's models/minimax_m31_dspark.py. The draft weights
live in the main checkpoint's ``language_model.model.dspark.*`` subtree (97
tensors); the draft is served from the extracted draft directory
(config.json architecture ``DSparkMiniMaxDraftModel``) while the
embedding/lm_head are storage-aliased from the target model.

Registration path: SP_TYPE=dspark, SP_MODEL_TYPE=minimax_m3pro_dspark,
SP_CHECKPOINT_PATH=<draft dir>, GEN_NUM_PER_CIRCLE=7 (dspark_block_size).
"""

import json
import os
from pathlib import Path

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, CustomAtomicWeight
from rtp_llm.models.minimax_m3pro import MiniMaxM3Pro
from rtp_llm.models.minimax_m3pro_kv_cache import MAIN_KV_TAG
from rtp_llm.models.minimax_m3pro_weights import MiniMaxM3ProWeight
from rtp_llm.ops import (
    CacheCapacityPolicyDesc,
    CacheCpPolicyDesc,
    CacheGroupType,
    CacheReusePolicyDesc,
    CacheTailPolicyDesc,
    CpBlockMappingMode,
    DataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    M3PRO_DSPARK_WINDOW_CACHE_TAG,
    RoleType,
)
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, transpose

DSPARK_HIDDEN_NORM = "minimax_m3pro_dspark.hidden_norm"
DSPARK_FINAL_NORM = "minimax_m3pro_dspark.final_norm"
DSPARK_WINDOW_KV_TAG = M3PRO_DSPARK_WINDOW_CACHE_TAG
PREFIX = "language_model.model.dspark."


def _merge_fp8_rows(tensors):
    """Concatenate checkpoint q/k/v MXFP8 projections along dim 0."""
    return torch.cat(list(tensors), dim=0).contiguous()


class MiniMaxM3ProDSparkWeight(MiniMaxM3ProWeight):
    """Draft-only dense MXFP8 projection and raw Gemma norm descriptors."""

    def _process_meta(self, meta_dict, weight_keys):
        if self._num_layers != 5 or not any(k.startswith(PREFIX) for k in weight_keys):
            raise ValueError("expected the five-layer MiniMax-M3Pro DSpARK checkpoint")

    def _get_hf_layer_weight_info(self, layer_id):
        root = PREFIX + "layers.{i}.decoder_layer."
        attn = root + "self_attn."
        result = [
            CustomAtomicWeight(
                "minimax_m3pro_dspark.input_norm",
                [CkptWeightInfo(root + "input_layernorm.weight", identity)],
                identity,
                data_type=torch.bfloat16,
                disable_quantization=True,
            ),
            # Fused QKV: q [32768, 7168] + k/v [256, 7168] -> [33280, 7168]
            # with matching U8 scales merged the same way.
            CustomAtomicWeight(
                "minimax_m3pro_dspark.qkv_weight",
                [
                    CkptWeightInfo(attn + name + "_proj.weight", identity)
                    for name in ("q", "k", "v")
                ],
                _merge_fp8_rows,
                data_type=torch.float8_e4m3fn,
                disable_quantization=True,
            ),
            CustomAtomicWeight(
                "minimax_m3pro_dspark.qkv_scale",
                [
                    CkptWeightInfo(attn + name + "_proj.weight_scale_inv", identity)
                    for name in ("q", "k", "v")
                ],
                _merge_fp8_rows,
                data_type=torch.uint8,
                disable_quantization=True,
            ),
            CustomAtomicWeight(
                "minimax_m3pro_dspark.o_weight",
                [CkptWeightInfo(attn + "o_proj.weight", identity)],
                identity,
                data_type=torch.float8_e4m3fn,
                disable_quantization=True,
            ),
            CustomAtomicWeight(
                "minimax_m3pro_dspark.o_scale",
                [CkptWeightInfo(attn + "o_proj.weight_scale_inv", identity)],
                identity,
                data_type=torch.uint8,
                disable_quantization=True,
            ),
            CustomAtomicWeight(
                "minimax_m3pro_dspark.post_norm",
                [CkptWeightInfo(root + "post_attention_layernorm.weight", identity)],
                identity,
                data_type=torch.bfloat16,
                disable_quantization=True,
            ),
        ]
        # Custom-named weights must be CustomAtomicWeight: plain
        # AtomicWeight resolves its split through W.gpt_style_tp_strategy,
        # which only knows W enum names (KeyError otherwise).
        for name, key in (
            ("q_norm", "minimax_m3pro_dspark.q_norm"),
            ("k_norm", "minimax_m3pro_dspark.k_norm"),
        ):
            result.append(
                CustomAtomicWeight(
                    key,
                    [CkptWeightInfo(attn + name + ".weight", identity)],
                    identity,
                    data_type=torch.bfloat16,
                    disable_quantization=True,
                )
            )
        # Dense SwiGLU MLP: gate/up [20480, 7168], down [7168, 20480].
        for projection, base in (
            ("gate", "minimax_m3pro_dspark.gate"),
            ("up", "minimax_m3pro_dspark.up"),
            ("down", "minimax_m3pro_dspark.down"),
        ):
            result.extend(
                [
                    CustomAtomicWeight(
                        base + "_weight",
                        [
                            CkptWeightInfo(
                                root + "mlp." + projection + "_proj.weight", identity
                            )
                        ],
                        identity,
                        data_type=torch.float8_e4m3fn,
                        disable_quantization=True,
                    ),
                    CustomAtomicWeight(
                        base + "_scale",
                        [
                            CkptWeightInfo(
                                root + "mlp." + projection + "_proj.weight_scale_inv",
                                identity,
                            )
                        ],
                        identity,
                        data_type=torch.uint8,
                        disable_quantization=True,
                    ),
                ]
            )
        return result

    def _get_weight_info(self):
        # main's weight-alias loader supplies the target-owned embedding/head.
        globals_ = [
            AtomicWeight(W.embedding, [], identity),
            AtomicWeight(W.lm_head, [], identity),
        ]
        for name, suffix, process in (
            (W.dspark_fc_w, "fc.weight", transpose),
            (W.dspark_markov_w1, "markov_head.markov_w1.weight", identity),
            (W.dspark_markov_w2, "markov_head.markov_w2.weight", identity),
            (DSPARK_HIDDEN_NORM, "hidden_norm.weight", identity),
            (DSPARK_FINAL_NORM, "final_norm.weight", identity),
        ):
            globals_.append(
                CustomAtomicWeight(
                    name,
                    [CkptWeightInfo(PREFIX + suffix, identity)],
                    process,
                    disable_quantization=True,
                )
            )
        if self.role_type == RoleType.DECODE and os.environ.get(
            "RTP_LLM_M4_DSPARK_VERIFY_BUDGET"
        ):
            globals_.extend(
                CustomAtomicWeight(
                    name,
                    [CkptWeightInfo(PREFIX + "confidence_head.proj." + suffix, identity)],
                    identity,
                    disable_quantization=True,
                )
                for name, suffix in (
                    (W.dspark_confidence_w, "weight"),
                    (W.dspark_confidence_b, "bias"),
                )
            )
        return ModelWeightInfo(
            weights=globals_,
            layer_weights=[
                self._get_hf_layer_weight_info(i) for i in range(self._num_layers)
            ],
        )


class MiniMaxM3ProDSpark(MiniMaxM3Pro):
    @classmethod
    def _apply_kv_cache_config(
        cls, model_config, kv_cache_config, *, sharded_prefill: bool = False
    ) -> None:
        # DSpARK keeps BF16 GQA data in its own MHA pool. The M3 Pro
        # target finalizes its m3pro_kv group to 16-token pages, and
        # CacheConfig::mergeMTPModule requires the draft's same-tag group
        # to match the target's physical/kernel block spans — so the draft
        # uses 16-token pages too. The Triton GQA primitives are
        # page-generic.
        attn = model_config.attn_config
        attn.tokens_per_block = 16
        attn.kernel_tokens_per_block = 16
        desc = KVCacheSpecDesc()
        desc.tag = MAIN_KV_TAG
        desc.cache_type = KVCacheSpecType.MHA
        desc.dtype = DataType.TYPE_BF16
        pool_blocks = int(
            os.environ.get("RTP_LLM_M3PRO_DSPARK_WINDOW_POOL_BLOCKS", "0")
        )
        if pool_blocks:
            window = int(attn.sliding_window)
            window_pages = (window + 30) // 16
            if pool_blocks < 0 or window <= 0:
                raise ValueError("DSpARK window requires a positive pool size and window")
            desc.tag = DSPARK_WINDOW_KV_TAG
            reuse = CacheReusePolicyDesc()
            capacity = CacheCapacityPolicyDesc()
            capacity.explicit_block_num = pool_blocks
            capacity.charge_to_paged_budget = True
            desc.capacity = capacity
            if sharded_prefill:
                # A Prefill reuse hit requires target and draft pages together.
                # The per-rank pool backs FULL history, not just the transfer tail.
                desc.group_type = CacheGroupType.FULL
                reuse.enable_prefix_reuse = True
            else:
                desc.group_type = CacheGroupType.SWA
                reuse.enable_prefix_reuse = False
                tail = CacheTailPolicyDesc()
                tail.active_tail_blocks = window_pages
                desc.tail = tail
                cp = CacheCpPolicyDesc()
                cp.mapping = CpBlockMappingMode.NONE
                desc.cp = cp
            desc.reuse = reuse
        model_config.kv_cache_spec_descs = [
            [desc] for _ in range(model_config.num_layers)
        ]

    @classmethod
    def _configure_sharded_prefill_cache(cls, model_config, kv_cache_config, parallelism):
        specs = model_config.kv_cache_spec_descs
        if not specs or not specs[0]:
            raise ValueError("MiniMax-M3Pro DSpARK requires a draft KV cache spec")
        desc = specs[0][0]
        if desc.tag != DSPARK_WINDOW_KV_TAG or parallelism.role_type != RoleType.PREFILL:
            return False
        cp = parallelism.prefill_cp_config
        if not (cp.is_enabled() and cp.kv_cache_sharded and parallelism.tp_size > 1):
            raise ValueError("DSpARK P/D draft window requires sharded CP Prefill")
        cls._apply_kv_cache_config(model_config, kv_cache_config, sharded_prefill=True)
        return True

    def load(self, skip_python_model: bool = False):
        parallelism = self.parallelism_config
        if os.environ.get("RTP_LLM_M4_DSPARK_VERIFY_BUDGET") and (
            parallelism.role_type == RoleType.DECODE
            and (parallelism.pp_size != 1 or parallelism.tp_size != 1)
        ):
            raise ValueError("M4 confidence verification requires PP1/TP1 Decode")
        if not self._configure_sharded_prefill_cache(
            self.model_config, self.kv_cache_config, parallelism
        ):
            desc = self.model_config.kv_cache_spec_descs[0][0]
            if desc.tag == DSPARK_WINDOW_KV_TAG and (
                desc.capacity.explicit_block_num <= desc.tail.active_tail_blocks
            ):
                raise ValueError("DSpARK SWA pool must hold a complete sliding window")
        return super().load(skip_python_model=skip_python_model)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        with (Path(ckpt_path) / "config.json").open() as reader:
            raw = json.load(reader)
        if raw.get("architectures") != ["DSparkMiniMaxDraftModel"]:
            raise ValueError("MiniMax-M3Pro DSpARK requires DSparkMiniMaxDraftModel")
        text = raw["text_config"]
        if text.get("layer_types") != ["sliding_attention"] * 5:
            raise ValueError(
                "MiniMax-M3Pro DSpARK requires five sliding-attention layers"
            )
        if text.get("moe_layer_freq") != [0] * 5 or not text.get("use_gemma_norm"):
            raise ValueError("MiniMax-M3Pro DSpARK requires dense Gemma layers")
        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.model_type = "minimax_m3pro_dspark"
        config.hidden_size = int(text["hidden_size"])
        config.num_layers = 5
        config.vocab_size = int(text["vocab_size"])
        config.layernorm_eps = float(text.get("rms_norm_eps", 1e-6))
        config.max_seq_len = max(
            config.max_seq_len, int(text.get("max_position_embeddings", 8192))
        )
        config.attn_config.head_num = int(text["num_attention_heads"])
        config.attn_config.kv_head_num = int(text["num_key_value_heads"])
        config.attn_config.size_per_head = int(text["head_dim"])
        config.attn_config.is_causal = False
        config.attn_config.rope_config.style = 1
        config.attn_config.rope_config.base = int(text.get("rope_theta", 500000))
        rotary_dim = int(
            text.get(
                "rotary_dim",
                int(text["head_dim"] * float(text.get("partial_rotary_factor", 1.0))),
            )
        )
        if rotary_dim != 64:
            raise ValueError("MiniMax-M3Pro DSpARK requires rotary_dim=64")
        config.attn_config.rope_config.dim = rotary_dim
        config.activation_type = "SiGLU"
        config.has_pre_decoder_layernorm = False
        config.has_post_decoder_layernorm = True
        config.norm_type = "rmsnorm"
        config.enable_fp32_lm_head = False
        config.inter_size = int(text["dense_intermediate_size"])
        config.moe_layer_index = []
        config.expert_num = 0
        config.moe_k = 0
        config.moe_style = 0
        if "swiglu_alpha" not in text or "swiglu_limit" not in text:
            raise ValueError(
                "MiniMax-M3Pro DSpARK requires SwiGLU checkpoint parameters"
            )
        config.swiglu_alpha = float(text["swiglu_alpha"])
        config.swiglu_limit = float(text["swiglu_limit"])
        if config.swiglu_alpha <= 0 or config.swiglu_limit <= 0:
            raise ValueError("MiniMax-M3Pro DSpARK requires positive SwiGLU parameters")
        config.dspark_noise_token_id = int(text["dspark_noise_token_id"])
        # The checkpoint serializes 1-based layer boundaries (the last id
        # equals the 68-layer count); the factory's DSpark wiring and the
        # target's capture loop expect 0-based capture layer indices.
        config.dspark_target_layer_ids = [
            int(layer_id) - 1 for layer_id in text["dspark_target_layer_ids"]
        ]
        config.dspark_markov_rank = int(text["dspark_markov_rank"])
        config.attn_config.sliding_window = int(text["sliding_window"])
        config.is_mtp = True
        return config

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        if not isinstance(target_model, MiniMaxM3Pro) or isinstance(
            target_model, MiniMaxM3ProDSpark
        ):
            raise TypeError("MiniMax-M3Pro DSpARK requires a MiniMax-M3Pro target")
        for name in ("hidden_size", "vocab_size", "data_type", "enable_fp32_lm_head"):
            if getattr(target_model.model_config, name) != getattr(
                draft_model_config, name
            ):
                raise ValueError(f"MiniMax-M3Pro DSpARK target/draft {name} mismatch")
        return (W.embedding, W.lm_head)

    @staticmethod
    def get_weight_cls():
        return MiniMaxM3ProDSparkWeight

    def support_cuda_graph(self) -> bool:
        return True

    def _create_python_model(self):
        if torch.version.hip is not None:
            raise RuntimeError("MiniMax-M3Pro DSpARK requires CUDA")
        with (Path(self.model_config.ckpt_path) / "config.json").open() as reader:
            draft_text = json.load(reader)["text_config"]
        if (
            int(self.model_config.gen_num_per_cycle)
            != int(draft_text["dspark_block_size"])
            or not self.model_config.dspark_sample_from_anchor
        ):
            raise ValueError(
                "MiniMax-M3Pro DSpARK requires matching proposal width and anchor sampling"
            )
        from rtp_llm.models_py.model_desc.minimax_m3pro_dspark import (
            MiniMaxM3ProDSparkMath,
            MiniMaxM3ProDSparkModel,
        )

        self.py_model = MiniMaxM3ProDSparkModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            math_contract=MiniMaxM3ProDSparkMath(
                hidden_norm_gemma=True,
                final_norm_gemma=True,
                causal_query=False,
                window_left=int(self.model_config.attn_config.sliding_window) - 1,
            ),
        )
        return self.py_model


register_model("minimax_m3pro_dspark", MiniMaxM3ProDSpark, ["DSparkMiniMaxDraftModel"])
