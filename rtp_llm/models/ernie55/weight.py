"""ERNIE-5.5-Flash weight descriptors.

Declares the per-layer + global ``WeightModule`` graph the fastsafetensors
loader populates ``ModelWeights`` from.  Per-layer module sets are
heterogeneous, driven by the layer's ``compress_ratio`` (128 = H layer,
-2 = D layer) and whether the layer has a dense MLP (``layer_id <
first_k_dense_replace``) or a latent MoE.

Checkpoint name convention (``model.layers.{i}.`` prefix, ``{i}`` /
``{expert_id}`` templated by the framework):
  H layer  : self_attn.{linear_q_down_proj,linear_q_up_proj,linear_kv_proj,
             q_layernorm,kv_layernorm,gate_proj,o_proj}(.weight[+scale_inv]),
             self_attn.linear_o_group_proj(+_scale_inv — NO .weight suffix),
             self_attn.vha_postmix_{U,V}, self_attn.core_attention.attn_sink,
             self_attn.core_attention.compressor.{linear_wkv,linear_wgate,
             norm,ape}
  D layer  : self_attn.{q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,
             q_a_layernorm,kv_a_layernorm,gate_proj,o_proj},
             self_attn.core_attention.softmax_offset,
             self_attn.core_attention.indexer.{wq_b,wk,k_norm,weights_proj}
  MoE      : block_sparse_moe.{gate.weight,gate.weight_1,
             e_score_correction_bias,gate.routed_scaling_factor_param,
             fc1_latent_proj,fc2_latent_proj,latent_norm,experts.{e}.{w1,w2,w3},
             shared_experts.{w1,w2,w3}}
  mHC      : {self_attention,mlp}_hyper_connection.{alpha_pre,alpha_post,
             alpha_res,bias,mapping_proj.weight}
  MTP(43)  : as D+MoE, plus enorm/hnorm/e_proj/h_proj/shared_head.norm/
             hc_head_{base,fn,scale}; the mHC tensors live under
             ``transformer_layer.{self_attention,mlp}_hyper_connection.*``.

FP8 tensors (e4m3 + ``.weight_scale_inv`` F32 ue8m0-semantics block scales)
are declared with kernel + scale pairs and quantized through
``Ernie55PerBlockFp8Weight`` (model_loader/per_block_fp8_quant_weight.py),
which keeps ckpt bytes exact (no dequant-requant round trip).
"""

import functools
from typing import List

import torch

from rtp_llm.config.quant_config import ModelOptFp4Config, QuantizationConfig
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, AttnConfig
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0,
    identity,
    stack_,
    transpose,
    zeros,
)

_ERNIE_ROUTED_FP8_SCALE_NAMES = frozenset(
    {
        W.ernie_routed_w1_s,
        W.ernie_routed_w2_s,
        W.ernie_routed_w3_s,
    }
)


class Ernie55ModelWeightInfo(ModelWeightInfo):
    """Filter raw FP8/MXFP4 routed scale descriptors when ModelOpt NVFP4 owns them."""

    def to_quant_weight_info(self, quant_config: QuantizationConfig):
        if quant_config.is_modelopt_fp4:
            filtered = [
                (
                    [w for w in layer if w.name not in _ERNIE_ROUTED_FP8_SCALE_NAMES]
                    if type(layer) is list
                    else layer
                )
                for layer in self.layer_weights
                if type(layer) is list
                or layer.name not in _ERNIE_ROUTED_FP8_SCALE_NAMES
            ]
            return ModelWeightInfo(self.weights, filtered).to_quant_weight_info(
                quant_config
            )
        return super().to_quant_weight_info(quant_config)


class Ernie55Weight(DeepSeekV2Weight):
    """ERNIE-5.5-Flash target-model weight info."""

    _LAYER_PREFIX: str = "model.layers.{i}"

    def _process_meta(self, meta_dict, weight_keys):
        # ERNIE has no DSv2-style LoRA/aux flags to sniff; only the per-layer
        # schedule and expert geometry are needed.
        self.q_use_lora = False
        self.has_e_score_correction_bias = True
        ratios = list(self.model_config.attn_config.layer_compress_ratios)
        if len(ratios) < self._num_layers:
            ratios = ratios + [128] * (self._num_layers - len(ratios))
        self._compress_ratios = [int(r) for r in ratios[: self._num_layers]]
        ernie_cfg = self.model_config.ernie55_config
        if ernie_cfg is None:
            ernie_cfg = {}
        self._first_k_dense = int(
            (
                ernie_cfg["first_k_dense_replace"]
                if "first_k_dense_replace" in ernie_cfg
                else 0
            )
            or 0
        )
        self._n_shared_experts = int(self.model_config.n_shared_experts)
        self._moe_latent_size = int(
            (ernie_cfg["moe_latent_size"] if "moe_latent_size" in ernie_cfg else 0) or 0
        )
        self._expert_weight_dtype = str(
            (
                ernie_cfg["expert_weight_dtype"]
                if "expert_weight_dtype" in ernie_cfg
                else ""
            )
            or ""
        )
        self._has_flashindexer = bool(
            ernie_cfg["has_flashindexer"] if "has_flashindexer" in ernie_cfg else False
        )
        self._has_compressor = bool(
            ernie_cfg["has_compressor"] if "has_compressor" in ernie_cfg else True
        )
        self._split_kv_b_ckpt = any(
            k.endswith(".self_attn.k_b_proj.weight") for k in (weight_keys or ())
        )
        if self._moe_latent_size == 0:
            raise ValueError("ERNIE-5.5 requires moe_latent_size > 0")

    def _compress_ratio(self, layer_id: int) -> int:
        if layer_id < 0 or layer_id >= len(self._compress_ratios):
            return 128
        return self._compress_ratios[layer_id]

    def _is_h_layer(self, layer_id: int) -> bool:
        return self._compress_ratio(layer_id) == 128

    def _key(self, suffix: str) -> str:
        return f"{self._LAYER_PREFIX}.{suffix}"

    # ------------------------------------------------------------------
    # Per-layer descriptor builders
    # ------------------------------------------------------------------

    def _ernie_attn_cfg(self) -> AttnConfig:
        return AttnConfig(
            hidden_size=self._hidden_size,
            size_per_head=self._size_per_head,
            head_num=self._head_num,
            head_num_kv=self._head_num_kv,
        )

    def _fp8(self, w_name, s_name, ckpt_name, config=None, data_type=None):
        """One FP8 kernel entry; the scale entry is derived by the quant
        wrapper from the ``.weight`` → ``.weight_scale_inv`` suffix rule."""
        return AttnAtomicWeight(
            w_name,
            [CkptWeightInfo(ckpt_name, identity)],
            identity,
            config=config,
            data_type=data_type,
        )

    def _build_layer_norms(self, layer_id: int) -> List[WeightModule]:
        return [
            AtomicWeight(
                W.pre_ln_gamma,
                [CkptWeightInfo(self._key("input_layernorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.post_ln_gamma,
                [
                    CkptWeightInfo(
                        self._key("post_attention_layernorm.weight"), identity
                    )
                ],
                identity,
            ),
        ]

    def _build_hc(self, layer_id: int, hc_prefix: str = "") -> List[WeightModule]:
        """mHC hyper-connection tensors for both sublayers.

        ``hc_prefix`` lets the MTP draft point at the
        ``transformer_layer.``-prefixed copies of layer 43.
        """
        from rtp_llm.models_py.modules.ernie55.hc import HC_WEIGHT_KEYS

        out: List[WeightModule] = []
        for sub, tag in (("self_attention", "attn"), ("mlp", "ffn")):
            hc_keys = HC_WEIGHT_KEYS[tag]
            module = f"{hc_prefix}{sub}_hyper_connection"
            for leaf, w_name in (
                ("alpha_pre", hc_keys.alpha_pre),
                ("alpha_post", hc_keys.alpha_post),
                ("alpha_res", hc_keys.alpha_res),
                ("bias", hc_keys.bias),
            ):
                out.append(
                    AtomicWeight(
                        w_name,
                        [CkptWeightInfo(self._key(f"{module}.{leaf}"), identity)],
                        identity,
                        data_type=torch.float32,
                    )
                )
            out.append(
                AtomicWeight(
                    hc_keys.mapping,
                    [
                        CkptWeightInfo(
                            self._key(f"{module}.mapping_proj.weight"), identity
                        )
                    ],
                    identity,
                    data_type=torch.float32,
                )
            )
        return out

    def _build_h_attention(self, layer_id: int) -> List[WeightModule]:
        cfg = self._ernie_attn_cfg()
        a = "self_attn"
        out: List[WeightModule] = [
            self._fp8(
                W.ernie_attn_q_down_w,
                W.ernie_attn_q_down_s,
                self._key(f"{a}.linear_q_down_proj.weight"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_attn_q_up_w,
                W.ernie_attn_q_up_s,
                self._key(f"{a}.linear_q_up_proj.weight"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_attn_kv_w,
                W.ernie_attn_kv_s,
                self._key(f"{a}.linear_kv_proj.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_attn_q_norm,
                [CkptWeightInfo(self._key(f"{a}.q_layernorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_attn_kv_norm,
                [CkptWeightInfo(self._key(f"{a}.kv_layernorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_attn_sink,
                [CkptWeightInfo(self._key(f"{a}.core_attention.attn_sink"), identity)],
                identity,
                data_type=torch.float32,
            ),
            # gate / VHA / o-group / o
            self._fp8(
                W.ernie_attn_gate_w,
                W.ernie_attn_gate_s,
                self._key(f"{a}.gate_proj.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_vha_u,
                [CkptWeightInfo(self._key(f"{a}.vha_postmix_U"), identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_vha_v,
                [CkptWeightInfo(self._key(f"{a}.vha_postmix_V"), identity)],
                identity,
            ),
            # NOTE: the o-group projection pair carries NO ``.weight`` suffix
            # in the checkpoint: ``linear_o_group_proj`` /
            # ``linear_o_group_proj_scale_inv``.
            self._fp8(
                W.ernie_attn_ogroup_w,
                W.ernie_attn_ogroup_s,
                self._key(f"{a}.linear_o_group_proj"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_attn_o_w,
                W.ernie_attn_o_s,
                self._key(f"{a}.o_proj.weight"),
                config=cfg,
            ),
        ]
        # compressor (BF16 weights + F32 ape, consumed by BF16 GEMMs; omitted on DSpARK draft)
        if self._has_compressor:
            out += [
                AtomicWeight(
                    W.ernie_compressor_wkv,
                    [
                        CkptWeightInfo(
                            self._key(
                                f"{a}.core_attention.compressor.linear_wkv.weight"
                            ),
                            identity,
                        )
                    ],
                    identity,
                    data_type=torch.bfloat16,
                ),
                AtomicWeight(
                    W.ernie_compressor_wgate,
                    [
                        CkptWeightInfo(
                            self._key(
                                f"{a}.core_attention.compressor.linear_wgate.weight"
                            ),
                            identity,
                        )
                    ],
                    identity,
                    data_type=torch.bfloat16,
                ),
                AtomicWeight(
                    W.ernie_compressor_norm,
                    [
                        CkptWeightInfo(
                            self._key(f"{a}.core_attention.compressor.norm.weight"),
                            identity,
                        )
                    ],
                    identity,
                ),
                AtomicWeight(
                    W.ernie_compressor_ape,
                    [
                        CkptWeightInfo(
                            self._key(f"{a}.core_attention.compressor.ape"), identity
                        )
                    ],
                    identity,
                    data_type=torch.float32,
                ),
            ]
        return out

    def _build_d_attention(self, layer_id: int) -> List[WeightModule]:
        cfg = self._ernie_attn_cfg()
        a = "self_attn"
        out: List[WeightModule] = [
            self._fp8(
                W.ernie_attn_q_a_w,
                W.ernie_attn_q_a_s,
                self._key(f"{a}.q_a_proj.weight"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_attn_q_b_w,
                W.ernie_attn_q_b_s,
                self._key(f"{a}.q_b_proj.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_attn_qa_norm,
                [CkptWeightInfo(self._key(f"{a}.q_a_layernorm.weight"), identity)],
                identity,
            ),
            self._fp8(
                W.ernie_attn_kv_a_w,
                W.ernie_attn_kv_a_s,
                self._key(f"{a}.kv_a_proj_with_mqa.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_attn_kva_norm,
                [CkptWeightInfo(self._key(f"{a}.kv_a_layernorm.weight"), identity)],
                identity,
            ),
            (
                AttnAtomicWeight(
                    W.ernie_attn_kv_b_w,
                    [
                        CkptWeightInfo(self._key(f"{a}.k_b_proj.weight"), identity),
                        CkptWeightInfo(self._key(f"{a}.v_b_proj.weight"), identity),
                    ],
                    concat_0,
                    config=cfg,
                )
                if self._split_kv_b_ckpt
                else self._fp8(
                    W.ernie_attn_kv_b_w,
                    W.ernie_attn_kv_b_s,
                    self._key(f"{a}.kv_b_proj.weight"),
                    config=cfg,
                )
            ),
            AtomicWeight(
                W.ernie_attn_softmax_offset,
                [
                    CkptWeightInfo(
                        self._key(f"{a}.core_attention.softmax_offset"), identity
                    )
                ],
                identity,
            ),
            # gate / VHA / o (same pattern as H, wider gate and o)
            self._fp8(
                W.ernie_attn_gate_w,
                W.ernie_attn_gate_s,
                self._key(f"{a}.gate_proj.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_vha_u,
                [CkptWeightInfo(self._key(f"{a}.vha_postmix_U"), identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_vha_v,
                [CkptWeightInfo(self._key(f"{a}.vha_postmix_V"), identity)],
                identity,
            ),
            self._fp8(
                W.ernie_attn_o_w,
                W.ernie_attn_o_s,
                self._key(f"{a}.o_proj.weight"),
                config=cfg,
            ),
            # DSA indexer
            self._fp8(
                W.ernie_indexer_wq_b_w,
                W.ernie_indexer_wq_b_s,
                self._key(f"{a}.core_attention.indexer.wq_b.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_indexer_wk,
                [
                    CkptWeightInfo(
                        self._key(f"{a}.core_attention.indexer.wk.weight"), identity
                    )
                ],
                identity,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                W.ernie_indexer_k_norm_w,
                [
                    CkptWeightInfo(
                        self._key(f"{a}.core_attention.indexer.k_norm.weight"), identity
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.ernie_indexer_k_norm_b,
                [
                    CkptWeightInfo(
                        self._key(f"{a}.core_attention.indexer.k_norm.bias"), identity
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.ernie_indexer_weights_proj_w,
                [
                    CkptWeightInfo(
                        self._key(f"{a}.core_attention.indexer.weights_proj.weight"),
                        identity,
                    )
                ],
                identity,
                data_type=torch.bfloat16,
            ),
        ]
        if self._has_flashindexer:
            out += [
                AtomicWeight(
                    W.ernie_indexer_gate_w,
                    [
                        CkptWeightInfo(
                            self._key(f"{a}.core_attention.indexer.linear_gate.weight"),
                            identity,
                        )
                    ],
                    identity,
                    data_type=torch.bfloat16,
                ),
                AtomicWeight(
                    W.ernie_indexer_gate_bias,
                    [
                        CkptWeightInfo(
                            self._key(f"{a}.core_attention.indexer.flashindexer_bias"),
                            identity,
                        )
                    ],
                    identity,
                    data_type=torch.float32,
                ),
            ]
        return out

    def _build_dense_mlp(self, layer_id: int) -> List[WeightModule]:
        cfg = self._ernie_attn_cfg()
        # SiTU-GLU dense MLP (layer 0): gate/up/down FP8 blocks.
        return [
            self._fp8(
                W.ernie_ffn_w1_w,
                W.ernie_ffn_w1_s,
                self._key("mlp.gate_proj.weight"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_ffn_w3_w,
                W.ernie_ffn_w3_s,
                self._key("mlp.up_proj.weight"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_ffn_w2_w,
                W.ernie_ffn_w2_s,
                self._key("mlp.down_proj.weight"),
                config=cfg,
            ),
        ]

    def _build_router(self, layer_id: int) -> List[WeightModule]:
        # Split-feature router: two BF16 gate matrices + fp32 bias and
        # per-expert learned scale (keep-in-fp32 contract; the ckpt stores
        # the matrices BF16 and they are widened at load).
        moe = "block_sparse_moe"
        return [
            AtomicWeight(
                W.ernie_router_w,
                [CkptWeightInfo(self._key(f"{moe}.gate.weight"), identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_router_w1,
                [CkptWeightInfo(self._key(f"{moe}.gate.weight_1"), identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_router_bias,
                [CkptWeightInfo(self._key(f"{moe}.e_score_correction_bias"), identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_router_rho,
                [
                    CkptWeightInfo(
                        self._key(f"{moe}.gate.routed_scaling_factor_param"), identity
                    )
                ],
                identity,
                data_type=torch.float32,
            ),
        ]

    def _build_latent_moe(self, layer_id: int) -> List[WeightModule]:
        cfg = self._ernie_attn_cfg()
        moe = "block_sparse_moe"
        moe_cfg = MoeConfig(
            expert_num=self.expert_num_,
            align_size=self._moe_align_size,
        )
        out: List[WeightModule] = [
            self._fp8(
                W.ernie_moe_fc1_latent_w,
                W.ernie_moe_fc1_latent_s,
                self._key(f"{moe}.fc1_latent_proj.weight"),
                config=cfg,
            ),
            self._fp8(
                W.ernie_moe_fc2_latent_w,
                W.ernie_moe_fc2_latent_s,
                self._key(f"{moe}.fc2_latent_proj.weight"),
                config=cfg,
            ),
            AtomicWeight(
                W.ernie_moe_latent_norm,
                [CkptWeightInfo(self._key(f"{moe}.latent_norm.weight"), identity)],
                identity,
            ),
        ]
        out += self._build_router(layer_id)
        # Routed experts: FP8 (F8_E4M3 + F32 block scales) or MXFP4 (I8 + F8_E8M0).
        is_mxfp4 = self._expert_weight_dtype == "mxfp4"
        routed_w_dtype = torch.int8 if is_mxfp4 else torch.float8_e4m3fn
        routed_s_dtype = torch.float8_e8m0fnu if is_mxfp4 else torch.float32
        for sub, w_name, s_name in (
            ("w1", W.ernie_routed_w1_w, W.ernie_routed_w1_s),
            ("w2", W.ernie_routed_w2_w, W.ernie_routed_w2_s),
            ("w3", W.ernie_routed_w3_w, W.ernie_routed_w3_s),
        ):
            out.append(
                MoeAtomicWeight(
                    w_name,
                    [
                        CkptWeightInfo(
                            self._key(f"{moe}.experts.{{expert_id}}.{sub}.weight"),
                            identity,
                        )
                    ],
                    stack_,
                    config=moe_cfg,
                    data_type=routed_w_dtype,
                )
            )
            out.append(
                MoeAtomicWeight(
                    s_name,
                    [
                        CkptWeightInfo(
                            self._key(
                                f"{moe}.experts.{{expert_id}}.{sub}.weight_scale_inv"
                            ),
                            identity,
                        )
                    ],
                    stack_,
                    config=moe_cfg,
                    data_type=routed_s_dtype,
                )
            )
        # Shared expert (ungated, full width in): FP8 blocks.
        if self._n_shared_experts > 0:
            for sub, w_name, s_name in (
                ("w1", W.ernie_shared_w1_w, W.ernie_shared_w1_s),
                ("w2", W.ernie_shared_w2_w, W.ernie_shared_w2_s),
                ("w3", W.ernie_shared_w3_w, W.ernie_shared_w3_s),
            ):
                out.append(
                    self._fp8(
                        w_name,
                        s_name,
                        self._key(f"{moe}.shared_experts.{sub}.weight"),
                        config=cfg,
                    )
                )
        return out

    # ------------------------------------------------------------------
    # Top-level entry points
    # ------------------------------------------------------------------

    def _get_hf_layer_weight_info(self, layer_id: int) -> List[WeightModule]:  # type: ignore[override]
        weights: List[WeightModule] = []
        weights += self._build_layer_norms(layer_id)
        if self._is_h_layer(layer_id):
            weights += self._build_h_attention(layer_id)
        else:
            weights += self._build_d_attention(layer_id)
        weights += self._build_hc(layer_id)
        if layer_id < self._first_k_dense:
            weights += self._build_dense_mlp(layer_id)
        else:
            weights += self._build_latent_moe(layer_id)
        return weights

    def _get_weight_info(self) -> ModelWeightInfo:
        layer_weights: List[List[WeightModule]] = [
            self._get_hf_layer_weight_info(layer_id)
            for layer_id in range(self._num_layers)
        ]
        weights: List[WeightModule] = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.embed_tokens.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo("model.norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_beta,
                [],
                functools.partial(zeros, shape=[self._hidden_size]),
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo("lm_head.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_hc_head_base,
                [CkptWeightInfo("model.mhc_contract.hc_head_base", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_hc_head_fn,
                [CkptWeightInfo("model.mhc_contract.hc_head_fn", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_hc_head_scale,
                [CkptWeightInfo("model.mhc_contract.hc_head_scale", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_multimax_ranges,
                [CkptWeightInfo("model.lm_head.multimax_ranges", identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_multimax_ts,
                [CkptWeightInfo("model.lm_head.multimax_ts", identity)],
                identity,
            ),
        ]
        return Ernie55ModelWeightInfo(layer_weights=layer_weights, weights=weights)


class Ernie55MtpWeight(Ernie55Weight):
    """ECHO MTP draft weight info.

    The draft reuses the per-layer builder against the materialized ECHO
    checkpoint entry ``model.layers.<mtp_layer_prefix>`` (layer 43: a D +
    latent-MoE layer), with the mHC tensors under the ``transformer_layer.``
    prefix and the MTP-only fusion tensors loaded as globals.
    """

    def _process_meta(self, meta_dict, weight_keys):
        super()._process_meta(meta_dict, weight_keys)
        ernie = dict(self.model_config.ernie55_config or {})
        self._mtp_layer_prefix = int(
            ernie["mtp_layer_prefix"] if "mtp_layer_prefix" in ernie else 0
        )
        use_dense_mtp = bool(
            ernie["use_dense_mtp"] if "use_dense_mtp" in ernie else False
        )
        self._first_k_dense = 1 if use_dense_mtp else 0
        self._has_flashindexer = False

    def _key(self, suffix: str) -> str:
        return f"model.layers.{self._mtp_layer_prefix}.{suffix}"

    def _get_hf_layer_weight_info(self, layer_id: int) -> List[WeightModule]:
        weights = super()._get_hf_layer_weight_info(layer_id)
        # Replace the plain hc entries with the transformer_layer.* copies.
        plain_hc = {
            W.ernie_hc_attn_alpha_pre,
            W.ernie_hc_attn_alpha_post,
            W.ernie_hc_attn_alpha_res,
            W.ernie_hc_attn_bias,
            W.ernie_hc_attn_mapping,
            W.ernie_hc_ffn_alpha_pre,
            W.ernie_hc_ffn_alpha_post,
            W.ernie_hc_ffn_alpha_res,
            W.ernie_hc_ffn_bias,
            W.ernie_hc_ffn_mapping,
        }
        weights = [w for w in weights if w.name not in plain_hc]
        weights += self._build_hc(layer_id, hc_prefix="transformer_layer.")
        return weights

    def _get_weight_info(self) -> ModelWeightInfo:
        info = super()._get_weight_info()
        # Draft-specific globals: embedding/lm_head/hc-head reuse the target's
        # tensors (loaded again under this model's loader — the draft is a
        # separate engine instance); multimax rides lm_head as in the target.
        info.weights += [
            AtomicWeight(
                W.ernie_mtp_enorm,
                [CkptWeightInfo(self._key("enorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_mtp_hnorm,
                [CkptWeightInfo(self._key("hnorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.ernie_mtp_shared_head_norm,
                [CkptWeightInfo(self._key("shared_head.norm.weight"), identity)],
                identity,
            ),
            self._fp8(
                W.ernie_mtp_e_proj_w,
                W.ernie_mtp_e_proj_s,
                self._key("e_proj.weight"),
                config=self._ernie_attn_cfg(),
            ),
            self._fp8(
                W.ernie_mtp_h_proj_w,
                W.ernie_mtp_h_proj_s,
                self._key("h_proj.weight"),
                config=self._ernie_attn_cfg(),
            ),
            AtomicWeight(
                W.ernie_mtp_hc_head_base,
                [CkptWeightInfo(self._key("hc_head_base"), identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_mtp_hc_head_fn,
                [CkptWeightInfo(self._key("hc_head_fn"), identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_mtp_hc_head_scale,
                [CkptWeightInfo(self._key("hc_head_scale"), identity)],
                identity,
                data_type=torch.float32,
            ),
        ]
        return info


class Ernie55DSparkWeight(Ernie55Weight):
    """ERNIE-5.5-Flash-Preview bundled DSpARK draft weight info.

    Maps the three compressor-less H-attention + MXFP4 latent-MoE draft layers
    from ``model.mtp.{i}.*`` together with feature fusion, Markov, confidence,
    and target-aliased embedding / LM-head + MultiMax parameters.
    """

    _LAYER_PREFIX: str = "model.mtp.{i}"

    def _process_meta(self, meta_dict, weight_keys):
        super()._process_meta(meta_dict, weight_keys)
        self._first_k_dense = 0
        self._has_compressor = False
        self._has_flashindexer = False
        self._has_confidence_head = (
            not weight_keys
            or "model.mtp.confidence_head.projection.weight" in weight_keys
        )

    def _get_weight_info(self) -> ModelWeightInfo:
        layer_weights: List[List[WeightModule]] = [
            self._get_hf_layer_weight_info(layer_id)
            for layer_id in range(self._num_layers)
        ]
        weights: List[WeightModule] = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.embed_tokens.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo("lm_head.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo("model.mtp.norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_beta,
                [],
                functools.partial(zeros, shape=[self._hidden_size]),
            ),
            AtomicWeight(
                W.ernie_hc_head_base,
                [CkptWeightInfo("model.mtp.mhc_contract.hc_head_base", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_hc_head_fn,
                [CkptWeightInfo("model.mtp.mhc_contract.hc_head_fn", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.ernie_hc_head_scale,
                [CkptWeightInfo("model.mtp.mhc_contract.hc_head_scale", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.dspark_multimax_ranges,
                [CkptWeightInfo("model.lm_head.multimax_ranges", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.dspark_multimax_ts,
                [CkptWeightInfo("model.lm_head.multimax_ts", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.dspark_hidden_norm_gamma,
                [CkptWeightInfo("model.mtp.feature_norm.weight", identity)],
                identity,
            ),
            self._fp8(
                W.ernie_dspark_fc_w,
                W.ernie_dspark_fc_s,
                "model.mtp.feature_projection.weight",
                config=self._ernie_attn_cfg(),
            ),
            AtomicWeight(
                W.dspark_markov_w1,
                [CkptWeightInfo("model.mtp.markov_head.markov_w1.weight", identity)],
                transpose,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                W.dspark_markov_w2,
                [CkptWeightInfo("model.mtp.markov_head.markov_w2.weight", identity)],
                identity,
                data_type=torch.bfloat16,
            ),
        ]
        if self._has_confidence_head:
            weights.append(
                AtomicWeight(
                    W.ernie_dspark_confidence_w,
                    [
                        CkptWeightInfo(
                            "model.mtp.confidence_head.projection.weight", identity
                        )
                    ],
                    identity,
                )
            )
        return Ernie55ModelWeightInfo(layer_weights=layer_weights, weights=weights)
