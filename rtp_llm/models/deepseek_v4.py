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

import functools
import json
import logging
import os
from typing import List

import torch

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, AttnConfig
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig, MoeWeight
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import (
    DeepSeekV2,
    DeepSeekV2Weight,
    DeepSeekV3Mtp,
    DeepSeekV3MtpWeight,
)
from rtp_llm.models.dsv4_kv_cache import (
    DSV4_FIXED_POOL_TAGS,
    HCA_STATE_TAG,
    apply_dsv4_explicit_pool_blocks,
    build_dsv4_kv_cache_spec_descs,
    resolve_dsv4_tokens_per_block,
)
from rtp_llm.ops import HybridAttentionType, KvCacheDataType, RoleType
from rtp_llm.utils.model_weight import (
    FP8_E4M3_MAX,
    CkptWeightInfo,
    W,
    concat_0,
    identity,
    stack_,
    stack_moe_w1,
    yarn_get_mscale,
    zeros,
)

SCORING_FUNC_SOFTMAX = 0
SCORING_FUNC_SIGMOID = 1
SCORING_FUNC_SQRT_SOFTPLUS = 2  # DeepSeek-V4


def _is_prefill_role(role_type: object) -> bool:
    """Accept both the production pybind enum and lightweight string configs."""
    if role_type == RoleType.PREFILL:
        return True
    return str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"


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
        if (
            key.endswith((".w1.scale", ".w2.scale", ".w3.scale"))
            and ".ffn.experts." in key
        ):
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
    if config.model_type not in ("deepseek_v4", "deepseek_v4_mtp"):
        return False
    from rtp_llm.device.device_type import is_ppu

    return (
        is_ppu()
        and config.hidden_size == 4096
        and config.num_layers == (1 if config.model_type == "deepseek_v4_mtp" else 43)
    )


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


class DeepSeekV4Weight(DeepSeekV2Weight):
    """DeepSeek-V4 weight info.

    Declares the per-layer + global ``WeightModule`` graph the framework's
    fastsafetensors loader needs to populate ``ModelWeights`` from a V4-Flash
    safetensors checkpoint.  ``DeepSeekV4Model._initialize_impl`` hands the
    populated ``ModelWeights`` directly to ``V4Transformer``; each dsv4
    sub-module reads its tensors from ``mw.global_weights[W.*]`` /
    ``mw.weights[layer_id][W.v4_*]`` (W enum keys, no string lookups).

    Compatibility envelope:
      * V4 ckpt key naming is ``layers.{i}.…`` (no ``model.`` prefix); V4 W
        constants live under the ``v4.…`` namespace so per-block FP8 / per-group
        FP4 quant subclasses can scope ``support()`` to V4 only.
      * Per-layer module set is heterogeneous — driven by the layer's
        ``compress_ratio`` from ``config.attn_config.layer_compress_ratios`` and
        whether the layer's router is hash (``layer_id < num_hash_layers``) or
        noaux_tc (``layer_id >= num_hash_layers``).
    """

    def get_weight_info(self):
        info = super().get_weight_info()
        if _is_ppu_flash(self.model_config) and self._moe_pure_tp_mode:
            from rtp_llm.models_py.modules.dsv4.ppu.resources import (
                configure_weight_splits,
            )

            configure_weight_splits(info)
        return info

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        # V4 has no LoRA q-projection split (we use ``wq_a`` / ``wq_b`` directly)
        # and no e_score_correction_bias (uses noaux_tc gate.bias on layers ≥ num_hash_layers).
        self.q_use_lora = False
        self.has_e_score_correction_bias = False
        # Native FP4 routed-expert detection: some V4 checkpoints do not
        # declare ``expert_dtype`` in config.json even though they store
        # routed experts as I8-packed FP4 + UE8M0 group scales (see
        # _build_routed_experts_fp4).  Detect the storage from the checkpoint
        # keys so eval_model_weight_size() prices the experts at their real
        # width; without this the model-wide FP8 width inflates the estimate
        # ~1.8x and misroutes the loader to the scratch/CPU path (v4_pro:
        # 42-minute weight load instead of a fastsafetensors GPU direct load).
        if not (getattr(self.model_config, "expert_weight_dtype", None) or "").strip():
            detected = detect_fp4_expert_storage(weight_keys)
            if detected is not None:
                self.model_config.expert_weight_dtype = detected
        # Per-layer attention type schedule + hash-router count, both attached to
        # ``self`` so ``_get_hf_layer_weight_info`` can branch per layer.
        self._compress_ratios = list(
            self.model_config.attn_config.layer_compress_ratios
        )
        # Pad/truncate to num_layers for safety.
        if len(self._compress_ratios) < self._num_layers:
            self._compress_ratios = self._compress_ratios + [0] * (
                self._num_layers - len(self._compress_ratios)
            )
        else:
            self._compress_ratios = self._compress_ratios[: self._num_layers]
        self._num_hash_layers = int(self.model_config.num_hash_layers)
        self._n_shared_experts = int(self.model_config.n_shared_experts)

    def _compress_ratio(self, layer_id: int) -> int:
        if layer_id < 0 or layer_id >= len(self._compress_ratios):
            return 0
        return int(self._compress_ratios[layer_id])

    _LAYER_PREFIX: str = "layers.{i}"

    def _key(self, suffix: str) -> str:
        return f"{self._LAYER_PREFIX}.{suffix}"

    # ------------------------------------------------------------------
    # Per-layer descriptor builders
    # ------------------------------------------------------------------

    def _build_attn_norms(self, layer_id: int) -> List[WeightModule]:
        return [
            AtomicWeight(
                W.v4_attn_norm,
                [CkptWeightInfo(self._key("attn_norm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_attn_q_norm,
                [CkptWeightInfo(self._key("attn.q_norm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_attn_kv_norm,
                [CkptWeightInfo(self._key("attn.kv_norm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_attn_sink,
                [CkptWeightInfo(self._key("attn.attn_sink"), identity)],
                identity,
                data_type=torch.float32,
            ),
        ]

    def _v4_attn_cfg(self) -> AttnConfig:
        return AttnConfig(
            hidden_size=self._hidden_size,
            size_per_head=self._size_per_head,
            head_num=self._head_num,
            head_num_kv=self._head_num_kv,
        )

    def _build_attn_dense_fp8(self, layer_id: int) -> List[WeightModule]:
        cfg = self._v4_attn_cfg()
        # Each AttnAtomicWeight here will be wrapped by V4PerBlockFp8Weight
        # in to_quant_weight_info() — that subclass auto-derives the .scale
        # ckpt key from the .weight ckpt key using V4's suffix convention.
        return [
            AttnAtomicWeight(
                W.v4_attn_wq_a_w,
                [CkptWeightInfo(self._key("attn.wq_a.weight"), identity)],
                identity,
                config=cfg,
            ),
            AttnAtomicWeight(
                W.v4_attn_wq_b_w,
                [CkptWeightInfo(self._key("attn.wq_b.weight"), identity)],
                identity,
                config=cfg,
            ),
            AttnAtomicWeight(
                W.v4_attn_wkv_w,
                [CkptWeightInfo(self._key("attn.wkv.weight"), identity)],
                identity,
                config=cfg,
            ),
            AttnAtomicWeight(
                W.v4_attn_wo_a_w,
                [CkptWeightInfo(self._key("attn.wo_a.weight"), identity)],
                identity,
                config=cfg,
            ),
            AttnAtomicWeight(
                W.v4_attn_wo_b_w,
                [CkptWeightInfo(self._key("attn.wo_b.weight"), identity)],
                identity,
                config=cfg,
            ),
        ]

    def _build_compressor(
        self, layer_id: int, ratio: int, ckpt_prefix: str, inner: bool = False
    ) -> List[WeightModule]:
        # ``ckpt_prefix`` excludes the ``layers.{i}.`` template piece.
        # e.g. "attn.compressor" or "attn.indexer.compressor".
        wkv_name = W.v4_indexer_compressor_wkv if inner else W.v4_compressor_wkv
        wgate_name = W.v4_indexer_compressor_wgate if inner else W.v4_compressor_wgate
        norm_name = W.v4_indexer_compressor_norm if inner else W.v4_compressor_norm
        ape_name = W.v4_indexer_compressor_ape if inner else W.v4_compressor_ape
        return [
            # wkv / wgate are BF16 in V4 checkpoints and consumed by BF16
            # tensor-core GEMMs in the compressor. Keep them BF16 at load time
            # so module init does not do BF16 -> FP32 -> BF16 churn.
            AtomicWeight(
                wkv_name,
                [CkptWeightInfo(self._key(f"{ckpt_prefix}.wkv.weight"), identity)],
                identity,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                wgate_name,
                [CkptWeightInfo(self._key(f"{ckpt_prefix}.wgate.weight"), identity)],
                identity,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                norm_name,
                [CkptWeightInfo(self._key(f"{ckpt_prefix}.norm.weight"), identity)],
                identity,
                data_type=(
                    torch.float32
                    if inner and _is_ppu_flash(self.model_config)
                    else None
                ),
            ),
            AtomicWeight(
                ape_name,
                [CkptWeightInfo(self._key(f"{ckpt_prefix}.ape"), identity)],
                identity,
                data_type=torch.float32,
            ),
        ]

    def _build_indexer(self, layer_id: int) -> List[WeightModule]:
        cfg = self._v4_attn_cfg()
        return [
            AttnAtomicWeight(
                W.v4_indexer_wq_b_w,
                [CkptWeightInfo(self._key("attn.indexer.wq_b.weight"), identity)],
                identity,
                config=cfg,
            ),
            AtomicWeight(
                W.v4_indexer_weights_proj_w,
                [
                    CkptWeightInfo(
                        self._key("attn.indexer.weights_proj.weight"), identity
                    )
                ],
                identity,
            ),
        ]

    def _build_hc_residual(self, layer_id: int) -> List[WeightModule]:
        out: List[WeightModule] = []
        for tag in ("attn", "ffn"):
            for sub, w_name in [
                ("base", getattr(W, f"v4_hc_{tag}_base")),
                ("fn", getattr(W, f"v4_hc_{tag}_fn")),
                ("scale", getattr(W, f"v4_hc_{tag}_scale")),
            ]:
                out.append(
                    AtomicWeight(
                        w_name,
                        [CkptWeightInfo(self._key(f"hc_{tag}_{sub}"), identity)],
                        identity,
                        data_type=torch.float32,
                    )
                )
        return out

    def _build_router(self, layer_id: int) -> List[WeightModule]:
        out: List[WeightModule] = [
            AtomicWeight(
                W.v4_router_w,
                [CkptWeightInfo(self._key("ffn.gate.weight"), identity)],
                identity,
            ),
        ]
        if layer_id < self._num_hash_layers:
            out.append(
                AtomicWeight(
                    W.v4_router_tid2eid,
                    [CkptWeightInfo(self._key("ffn.gate.tid2eid"), identity)],
                    identity,
                    data_type=torch.int32,
                )
            )
        else:
            out.append(
                AtomicWeight(
                    W.v4_router_bias,
                    [CkptWeightInfo(self._key("ffn.gate.bias"), identity)],
                    identity,
                    data_type=torch.float32,
                )
            )
        return out

    def _build_shared_expert(self, layer_id: int) -> List[WeightModule]:
        if self._n_shared_experts == 0:
            return []
        cfg = self._v4_attn_cfg()
        return [
            AttnAtomicWeight(
                W.v4_shared_w13_w,
                [
                    CkptWeightInfo(
                        self._key("ffn.shared_experts.w1.weight"),
                        identity,
                    ),
                    CkptWeightInfo(
                        self._key("ffn.shared_experts.w3.weight"),
                        identity,
                    ),
                ],
                concat_0,
                config=cfg,
            ),
            AttnAtomicWeight(
                W.v4_shared_w2_w,
                [CkptWeightInfo(self._key("ffn.shared_experts.w2.weight"), identity)],
                identity,
                config=cfg,
            ),
        ]

    def _build_routed_experts_fp4(self, layer_id: int) -> List[WeightModule]:
        moe_cfg = MoeConfig(
            expert_num=self.expert_num_,
            align_size=self._moe_align_size,
        )
        # V4 routed experts ship as I8-packed FP4 (e2m1) + UE8M0 group-32
        # scale, both consumed natively by DeepGEMM's fp8_fp4_gemm_nt.  The
        # framework's quant_config (Fp8BlockWiseQuantConfig from ckpt's
        # quantization_config.quant_method=fp8) doesn't describe this FP4
        # routed-expert scheme — there's no ModelOptFp4Config to trigger
        # V4PerGroupFp4Weight.support().  Instead we declare BOTH the .weight
        # (int8 packed FP4) AND the .scale (UE8M0) as separate MoeAtomicWeight
        # entries so the framework loader treats them as two ordinary stacked
        # MoE tensors per expert.  No postprocess transform is needed — the
        # ckpt layout is already DeepGEMM-consumable.  Note: data_type must
        # match the safetensors I8 dtype (torch.int8); torch.uint8 also has
        # 1 byte/element and the bytes are bit-identical, but downstream
        # consumers (QuantizedLinear factory + DeepGEMM kPackedFP4 path)
        # branch on dtype, and a uint8 cast will silently drop the FP4
        # routed-expert linears into a slower BF16 dequant fallback.
        out: List[WeightModule] = []
        for sub_w_name, sub_s_name, sub in [
            (W.v4_routed_w1_w, W.v4_routed_w1_s, "w1"),
            (W.v4_routed_w2_w, W.v4_routed_w2_s, "w2"),
            (W.v4_routed_w3_w, W.v4_routed_w3_s, "w3"),
        ]:
            out.append(
                MoeAtomicWeight(
                    sub_w_name,
                    [
                        CkptWeightInfo(
                            self._key(f"ffn.experts.{{expert_id}}.{sub}.weight"),
                            identity,
                        )
                    ],
                    stack_,
                    config=moe_cfg,
                    data_type=torch.int8,
                )
            )
            out.append(
                MoeAtomicWeight(
                    sub_s_name,
                    [
                        CkptWeightInfo(
                            self._key(f"ffn.experts.{{expert_id}}.{sub}.scale"),
                            identity,
                        )
                    ],
                    stack_,
                    config=moe_cfg,
                    data_type=torch.float8_e8m0fnu,
                )
            )
        return out

    # ------------------------------------------------------------------
    # Top-level entry points
    # ------------------------------------------------------------------

    def _get_hf_layer_weight_info(self, layer_id: int) -> List[WeightModule]:  # type: ignore[override]
        weights: List[WeightModule] = []
        # 1. Attention norms + sink (always present)
        weights += self._build_attn_norms(layer_id)
        # 2. Dense MQA attention FP8 weights (always present)
        weights += self._build_attn_dense_fp8(layer_id)

        # 3. Outer compressor (CSA + HCA, ratio in {4, 128})
        ratio = self._compress_ratio(layer_id)
        if ratio in (4, 128):
            weights += self._build_compressor(
                layer_id, ratio, ckpt_prefix="attn.compressor"
            )

        # 4. Indexer (CSA only — ratio == 4)
        if ratio == 4:
            weights += self._build_indexer(layer_id)
            # indexer's inner compressor — separate W keys to avoid colliding
            # with the outer compressor.
            weights += self._build_compressor(
                layer_id,
                ratio=4,
                ckpt_prefix="attn.indexer.compressor",
                inner=True,
            )

        # 5. mHC residual (always)
        weights += self._build_hc_residual(layer_id)

        # 6. FFN norm (always)
        weights.append(
            AtomicWeight(
                W.v4_ffn_norm,
                [CkptWeightInfo(self._key("ffn_norm.weight"), identity)],
                identity,
            )
        )

        # 7. Router (hash on first num_hash_layers, noaux_tc otherwise)
        weights += self._build_router(layer_id)

        # 8. Shared expert (FP8)
        weights += self._build_shared_expert(layer_id)

        # 9. Routed experts (FP4 — per-expert via MoeAtomicWeight)
        weights += self._build_routed_experts_fp4(layer_id)

        return weights

    def _get_weight_info(self) -> ModelWeightInfo:
        layer_weights: List[List[WeightModule]] = [
            self._get_hf_layer_weight_info(layer_id)
            for layer_id in range(self._num_layers)
        ]
        weights: List[WeightModule] = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("embed.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo("norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_beta,
                [],
                functools.partial(zeros, shape=[self._hidden_size]),
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo("head.weight", identity)],
                identity,
                # Respect ``enable_fp32_lm_head``: prior code hardcoded
                # ``data_type=torch.float32`` here, which ignored
                # ``ENABLE_FP32_LM_HEAD=0`` / ``config.enable_fp32_lm_head
                # = False`` and pushed lm_head into FP32 storage. Downstream
                # the C++ ``PyWrappedModel::forwardPostLayers`` mm upcast
                # ``last_hidden`` to match, dispatching to a f32 simt sgemm
                # (``cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32`` — CUDA
                # cores, ~2.3 ms / decode step at bs=128 / vocab=129280 on
                # SM103) instead of the bf16 tensor-core path (~0.1 ms).
                # ``None`` falls through to ``load_config.compute_dtype`` in
                # AtomicWeight._load_raw_tensor (i.e. bf16 for V4), keeping
                # the ckpt dtype.
                data_type=torch.float32 if self.enable_fp32_lm_head else None,
            ),
            AtomicWeight(
                W.v4_hc_head_base,
                [CkptWeightInfo("hc_head_base", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.v4_hc_head_fn,
                [CkptWeightInfo("hc_head_fn", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.v4_hc_head_scale,
                [CkptWeightInfo("hc_head_scale", identity)],
                identity,
                data_type=torch.float32,
            ),
        ]
        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)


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

    def create_model_loader(self):
        if _is_ppu_flash(self.model_config):
            from rtp_llm.models_py.modules.dsv4.ppu.manifest import (
                validate_cache_config,
            )
            from rtp_llm.models_py.modules.dsv4.ppu.metadata.cache import (
                configure_indexer_cache,
            )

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
        return super().create_model_loader()

    def _create_python_model(self):
        if _is_ppu_flash(self.model_config):
            from rtp_llm.models_py.model_desc.deepseek_v4_ppu.model import (
                PpuDeepSeekV4Model as DeepSeekV4Model,
            )
        else:
            from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model

        self.py_model = DeepSeekV4Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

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

    @staticmethod
    def get_weight_cls():
        return DeepSeekV4Weight


def _v4_draft_shared_weights(hidden_size: int, head_stage: int) -> List[WeightModule]:
    """Weight entries every V4 draft (MTP, DSpARK) declares identically:
    the target-vocab embedding/lm_head pair plus the ``mtp.{head_stage}``
    final-norm / hyper-connection head stack."""
    return [
        AtomicWeight(
            W.embedding,
            [CkptWeightInfo("embed.weight", identity)],
            identity,
        ),
        # Drafts load alongside the main model in the same process; keep the
        # lm_head copy in bf16 to halve the per-process footprint (the FP32
        # cast happens lazily on the rare standalone test path). Production
        # routes or aliases the framework lm_head onto the target's tensor —
        # for alias-declared names the loader skips materializing this copy.
        AtomicWeight(
            W.lm_head,
            [CkptWeightInfo("head.weight", identity)],
            identity,
            data_type=torch.bfloat16,
        ),
        AtomicWeight(
            W.final_ln_gamma,
            [CkptWeightInfo(f"mtp.{head_stage}.norm.weight", identity)],
            identity,
        ),
        AtomicWeight(
            W.final_ln_beta,
            [],
            functools.partial(zeros, shape=[hidden_size]),
        ),
        AtomicWeight(
            W.v4_hc_head_base,
            [CkptWeightInfo(f"mtp.{head_stage}.hc_head_base", identity)],
            identity,
            data_type=torch.float32,
        ),
        AtomicWeight(
            W.v4_hc_head_fn,
            [CkptWeightInfo(f"mtp.{head_stage}.hc_head_fn", identity)],
            identity,
            data_type=torch.float32,
        ),
        AtomicWeight(
            W.v4_hc_head_scale,
            [CkptWeightInfo(f"mtp.{head_stage}.hc_head_scale", identity)],
            identity,
            data_type=torch.float32,
        ),
    ]


class DeepSeekV4MtpWeight(DeepSeekV4Weight, DeepSeekV3MtpWeight):
    """MTP draft weight loader for the V4 `mtp.{i}.*` checkpoint layout."""

    _LAYER_PREFIX: str = "mtp.{i}"

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        super()._process_meta(meta_dict, weight_keys)
        self._num_hash_layers = 0

    def _get_weight_info(self) -> ModelWeightInfo:
        # Per-layer entries are inherited from DeepSeekV4Weight as-is — the
        # MTP draft is a single regular V4 Block.  All MTP-only tensors
        # (norm, hc_head_*, enorm, hnorm, e_proj, h_proj) live under the
        # ``mtp.0.*`` ckpt prefix and are loaded as GLOBALS, mapped onto
        # the same W keys the main-model V4Transformer reads:
        #   * ``mtp.0.norm.weight``     → W.final_ln_gamma
        #   * ``mtp.0.hc_head_*``       → W.v4_hc_head_*
        # so the main V4Transformer ctor can be reused with no MTP-specific
        # branches.  ``enorm/hnorm/e_proj/h_proj`` are MTP-only fusion
        # weights and stay under their dedicated W.v4_mtp_* tags; the
        # ``DeepSeekV4MtpModel`` subclass picks them up from
        # ``mw.global_weights`` and assembles the mHC fuse stage.
        layer_weights: List[List[WeightModule]] = [
            self._get_hf_layer_weight_info(layer_id)
            for layer_id in range(self._num_layers)
        ]
        weights: List[WeightModule] = _v4_draft_shared_weights(self._hidden_size, 0) + [
            AtomicWeight(
                W.v4_mtp_enorm,
                [CkptWeightInfo("mtp.0.enorm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_mtp_hnorm,
                [CkptWeightInfo("mtp.0.hnorm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_mtp_e_proj_w,
                [CkptWeightInfo("mtp.0.e_proj.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_mtp_e_proj_s,
                [CkptWeightInfo("mtp.0.e_proj.scale", identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_mtp_h_proj_w,
                [CkptWeightInfo("mtp.0.h_proj.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_mtp_h_proj_s,
                [CkptWeightInfo("mtp.0.h_proj.scale", identity)],
                identity,
            ),
        ]
        if _is_ppu_flash(self.model_config):
            # Quantized projections already own these scale bytes.
            weights = [
                w
                for w in weights
                if w.name not in (W.v4_mtp_e_proj_s, W.v4_mtp_h_proj_s)
            ]
        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)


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

    def _create_python_model(self):
        if _is_ppu_flash(self.model_config):
            from rtp_llm.models_py.model_desc.deepseek_v4_ppu.mtp_model import (
                PpuDeepSeekV4MtpModel as DeepSeekV4MtpModel,
            )
        else:
            from rtp_llm.models_py.model_desc.deepseek_v4_mtp_model import (
                DeepSeekV4MtpModel,
            )

        self.py_model = DeepSeekV4MtpModel(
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
        return DeepSeekV4MtpWeight


class DeepSeekV4DSparkWeight(DeepSeekV4Weight):
    """Three-stage DSpARK draft weights stored under ``mtp.{i}``."""

    _LAYER_PREFIX: str = "mtp.{i}"

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        super()._process_meta(meta_dict, weight_keys)
        # DSpARK stages use the regular learned noaux_tc router rather than
        # the target model's initial hash-router schedule.
        self._num_hash_layers = 0

    @property
    def prefill_commit_only(self) -> bool:
        """Whether this descriptor belongs to a dedicated prefill worker."""
        return _is_prefill_role(getattr(self, "role_type", None))

    def get_weight_info(self) -> ModelWeightInfo:
        """Retain only tensors reachable from PREFILL's DSpARK commit graph.

        Filtering after the common normalization/quantization pipeline keeps
        each retained FP8 descriptor composite intact, including its generated
        scale sibling.
        """
        info = super().get_weight_info()
        if not self.prefill_commit_only:
            return info

        layer_names = {W.v4_attn_wkv_w, W.v4_attn_kv_norm}
        global_names = {
            # Embedding and LM head preserve the target/draft alias contract;
            # they do not allocate duplicate tensors in production.
            W.embedding,
            W.lm_head,
            W.v4_dspark_main_norm,
            W.v4_dspark_main_proj_w,
        }
        info.layer_weights = [
            [weight for weight in layer if weight.name in layer_names]
            for layer in info.layer_weights
        ]
        info.weights = [
            weight for weight in info.weights if weight.name in global_names
        ]
        logging.info(
            "[DeepSeekV4DSparkWeight] PREFILL commit-only descriptors: "
            "layers=%d per-layer=%s globals=%s",
            len(info.layer_weights),
            sorted(layer_names),
            sorted(global_names),
        )
        return info

    def _get_weight_info(self) -> ModelWeightInfo:
        layer_weights: List[List[WeightModule]] = [
            self._get_hf_layer_weight_info(layer_id)
            for layer_id in range(self._num_layers)
        ]
        last_stage = self._num_layers - 1
        weights: List[WeightModule] = _v4_draft_shared_weights(
            self._hidden_size, last_stage
        ) + [
            AtomicWeight(
                W.v4_dspark_main_norm,
                [CkptWeightInfo("mtp.0.main_norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.v4_dspark_main_proj_w,
                [CkptWeightInfo("mtp.0.main_proj.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.dspark_markov_w1,
                [
                    CkptWeightInfo(
                        f"mtp.{last_stage}.markov_head.markov_w1.weight", identity
                    )
                ],
                identity,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                W.dspark_markov_w2,
                [
                    CkptWeightInfo(
                        f"mtp.{last_stage}.markov_head.markov_w2.weight", identity
                    )
                ],
                identity,
                data_type=torch.bfloat16,
            ),
        ]
        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)


class DeepSeekV4DSpark(DeepSeekV4):
    """Runtime-fixed-width DeepSeek-V4 DSpARK proposal model."""

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        """Declare the global weights this draft borrows from the target owner.

        The embedding always comes from the target.  The lm_head is borrowed
        only when the draft is configured to share the target's head
        (``dspark_share_target_lm_head``, or an ``enable_fp32_lm_head``
        request that must not be re-quantized) or when this worker never
        proposes: commit-only PREFILL workers discard their commit logits, so
        the shared head keeps their memory footprint unchanged.  Otherwise
        the draft materializes its own ``head.weight`` and quantizes it to
        E4M3 at load time, moving proposal logits onto the existing C++ FP8
        lm_head path (see :meth:`load`).
        """
        if not isinstance(target_model, DeepSeekV4) or isinstance(
            target_model, DeepSeekV4DSpark
        ):
            raise TypeError("DeepSeek-V4 DSpark requires a DeepSeek-V4 target owner")
        target_pc = target_model.parallelism_config
        target_role_type = target_pc.role_type if target_pc is not None else None
        share_target_head = (
            bool(draft_model_config.dspark_share_target_lm_head)
            or bool(draft_model_config.enable_fp32_lm_head)
            or _is_prefill_role(target_role_type)
        )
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
        if share_target_head:
            return (W.embedding, W.lm_head)
        return (W.embedding,)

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

        # False (default): the draft owns an E4M3 copy of its lm_head —
        # proposal logits run the C++ FP8 scaled_mm path while the target
        # head stays BF16.  Checkpoints that must keep borrowing the target's
        # BF16 head set ``"dspark_share_target_lm_head": true``.
        config.dspark_share_target_lm_head = bool(
            config_json["dspark_share_target_lm_head"]
            if "dspark_share_target_lm_head" in config_json
            else False
        )

        config.num_layers = num_dspark_layers
        config.attn_config.layer_compress_ratios = [0] * num_dspark_layers
        config.moe_layer_index = list(range(num_dspark_layers))
        config.num_hash_layers = 0
        config.is_mtp = True
        return config

    def load(self, skip_python_model: bool = False) -> None:
        """Load weights, then hand the draft lm_head to the C++ FP8 path.

        The conversion runs after ``super().load`` so only the C++ FP8 weight
        lookup consumes the quantized head; ``DeepSeekV4DSparkModel`` sets
        ``V4Args.skip_python_lm_head=True`` so ``V4Transformer.__init__``
        neither rejects the E4M3 tensor nor retains the BF16 original.
        """
        super().load(skip_python_model=skip_python_model)
        if self._dspark_draft_fp8_lm_head_enabled():
            self._quantize_draft_lm_head_fp8()

    def _dspark_draft_fp8_lm_head_enabled(self) -> bool:
        """Whether this worker quantizes its own DSpARK draft head to E4M3."""
        if bool(self.model_config.dspark_share_target_lm_head):
            return False
        if bool(self.model_config.enable_fp32_lm_head):
            # An FP32 head request is honored by sharing the target's head
            # instead of silently re-quantizing the draft's FP32 copy.
            return False
        role_type = (
            self.parallelism_config.role_type
            if self.parallelism_config is not None
            else None
        )
        if _is_prefill_role(role_type):
            return False
        if not torch.cuda.is_available() or torch.version.hip is not None:
            return False
        if self.weight is not None and W.lm_head in self.weight.global_weights:
            kernel = self.weight.global_weights[W.lm_head]
        else:
            kernel = None
        if kernel is not None and not kernel.is_cuda:
            return False
        dev = kernel.device if kernel is not None else torch.cuda.current_device()
        try:
            major, minor = torch.cuda.get_device_capability(dev)
        except Exception:
            return False
        return (major, minor) >= (8, 9)

    def _quantize_draft_lm_head_fp8(self) -> None:
        """Quantize the draft's own lm_head to E4M3 + per-tensor FP32 scale.

        This produces the exact storage contract expected by the C++ FP8
        ``lm_head`` path (an E4M3 ``lm_head`` tensor plus its per-tensor FP32
        ``lm_head.weight_only_quant_scale`` scalar on the same device), so
        ``PyWrappedModel::computeLogits`` dispatches to dynamic per-token FP8
        activation quantization + ``at::_scaled_mm`` instead of the BF16 GEMM.
        The target model's ``lm_head`` is untouched: DSpARK proposals are
        verified by the target, so greedy decode stays target-determined while
        stochastic draft sampling reflects E4M3 weight quantization.
        """
        assert self.weight is not None
        global_weights = self.weight.global_weights
        kernel = global_weights[W.lm_head] if W.lm_head in global_weights else None
        if kernel is None:
            raise RuntimeError(
                "DeepSeek-V4 DSpark draft lm_head is missing after load; "
                "cannot enable the FP8 draft head"
            )
        if kernel.dtype == torch.float8_e4m3fn:
            if (
                W.lm_head_s in global_weights
                and global_weights[W.lm_head_s] is not None
            ):
                return
            raise RuntimeError(
                "DeepSeek-V4 DSpark draft lm_head is already E4M3 but has no "
                f"{W.lm_head_s} scale"
            )
        if kernel.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise RuntimeError(
                "DeepSeek-V4 DSpark draft lm_head dtype "
                f"{kernel.dtype} cannot be FP8-quantized"
            )
        if kernel.dim() != 2:
            raise RuntimeError(
                "DeepSeek-V4 DSpark draft lm_head must be a 2-D matrix, got "
                f"shape={tuple(kernel.shape)}"
            )
        source_dtype = kernel.dtype
        # Chunk over rows (8192 rows ~= 134 MB FP32 vs 2.12 GB whole-matrix)
        # so conversion does not spike peak device memory before KV allocation.
        chunk_rows = 8192
        rows = int(kernel.shape[0])
        amax_val = 0.0
        for start in range(0, rows, chunk_rows):
            chunk_max = kernel[start : start + chunk_rows].abs().amax().float()
            if not bool(torch.isfinite(chunk_max)):
                raise RuntimeError(
                    "DeepSeek-V4 DSpark draft lm_head contains non-finite values"
                )
            amax_val = max(amax_val, float(chunk_max))
        # Same per-tensor recipe as Fp8StorageWeight: one FP32 scale of
        # amax / 448 keeps every value inside the E4M3 domain.
        scale = torch.tensor(
            [max(amax_val, 1e-12) / FP8_E4M3_MAX],
            dtype=torch.float32,
            device=kernel.device,
        )
        fp8_kernel = torch.empty(
            kernel.shape, dtype=torch.float8_e4m3fn, device=kernel.device
        )
        for start in range(0, rows, chunk_rows):
            end = start + chunk_rows
            q_chunk = kernel[start:end].float()
            q_chunk.div_(scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            fp8_kernel[start:end].copy_(q_chunk.to(torch.float8_e4m3fn))
            del q_chunk
        global_weights[W.lm_head] = fp8_kernel.contiguous()
        global_weights[W.lm_head_s] = scale.contiguous()
        del kernel
        logging.info(
            "[DeepSeekV4DSpark] draft lm_head stored as E4M3 "
            "(shape=%s, per-tensor FP32 scale=%.3e): proposal logits now use "
            "the C++ FP8 scaled_mm path; the target lm_head stays %s",
            tuple(fp8_kernel.shape),
            float(scale),
            source_dtype,
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.deepseek_v4_dspark_model import (
            DeepSeekV4DSparkModel,
        )

        self.py_model = DeepSeekV4DSparkModel(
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
        return DeepSeekV4DSparkWeight


register_model("deepseek_v4", DeepSeekV4, ["DeepseekV4ForCausalLM"])
register_model("deepseek_v4_mtp", DeepSeekV4Mtp, ["DeepseekV4ForCausalLMNextN"])
register_model("deepseek_v4_dspark", DeepSeekV4DSpark, ["DSparkDraftModel"])
