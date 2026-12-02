import functools
import json
import os
from typing import List

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2, DeepSeekV2Weight
from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, transpose, zeros


def dequantize_indexer_key(tensors, block_size):
    wk, scales = tensors
    rows, cols = wk.shape
    if scales.shape != (
        (rows + block_size - 1) // block_size,
        (cols + block_size - 1) // block_size,
    ):
        raise ValueError(
            f"Unexpected indexer scale shape {scales.shape} for {wk.shape}"
        )
    expanded = (
        scales.float().repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)
    )
    return wk.float() * expanded[:rows, :cols]


class Bf16IndexerKeyWeight(AtomicWeight):
    def _load_raw_tensor(self, tensor_source, layer_id, device, load_config):
        weights = super()._load_raw_tensor(tensor_source, layer_id, device, load_config)
        return {self.name: weights[self.name].to(torch.bfloat16)}


def _stack_loop_gate_weights(tensors, expected_shape):
    for pass_index, tensor in enumerate(tensors):
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"GLM5 Damp Gate {pass_index + 1} expects shape {expected_shape}, "
                f"got {tuple(tensor.shape)}"
            )
    return torch.stack(tensors)


class Glm5Weight(DeepSeekV2Weight):
    def _get_weight_info(self):
        weight_info = super()._get_weight_info()
        if getattr(
            self.model_config, "_glm5_loop_layer_range", None
        ) is None or getattr(self.model_config, "is_mtp", False):
            return weight_info

        # The architectural loop requires independently trained gates.
        # Checkpoints use one norm and one bias-free scalar projection per pass.
        for name, component, shape in (
            (W.glm5_loop_gate_norm, "norm", (self._hidden_size,)),
            (W.glm5_loop_gate_weight, "proj", (1, self._hidden_size)),
        ):
            weight_info.weights.append(
                AtomicWeight(
                    name,
                    [
                        CkptWeightInfo(
                            f"model.loop_damp_gates.{pass_index}.{component}.weight",
                            identity,
                        )
                        for pass_index in range(2)
                    ],
                    functools.partial(_stack_loop_gate_weights, expected_shape=shape),
                    data_type=torch.float32,
                )
            )
        return weight_info

    def _get_hf_layer_weight_info(self, layer_id):
        weights = super()._get_hf_layer_weight_info(layer_id)
        if dsa_layer_has_indexer(self.model_config, layer_id):
            if (
                self.model_config.indexer_types
                and self.model_config.attn_config.indexer_head_dim == 128
                and type(self._quant_config) is Fp8BlockWiseQuantConfig
                and self._quant_config.is_quanted()
            ):
                prefix = "model.layers.{i}.self_attn.indexer."
                suffix = PerBlockFp8Weight._get_scale_suffix(
                    self._quant_config.scale_fmt
                )
                # Keep the gate's original FP32 descriptor. Sparse top-k uses the
                # projection before rounding to the model activation dtype.
                weights = [w for w in weights if w.name != W.mla_indexer_k_w]
                weights.append(
                    Bf16IndexerKeyWeight(
                        W.mla_indexer_k_bf16_w,
                        [
                            CkptWeightInfo(prefix + "wk.weight"),
                            CkptWeightInfo(prefix + "wk" + suffix),
                        ],
                        functools.partial(
                            dequantize_indexer_key,
                            block_size=self._quant_config.group_size(),
                        ),
                        data_type=torch.float32,
                    )
                )
            return weights
        indexer_weights = {
            W.mla_indexer_qb_w,
            W.mla_indexer_k_w,
            W.mla_indexer_k_norm_w,
            W.mla_indexer_k_norm_b,
            W.mla_indexer_weights_proj_w,
        }
        return [weight for weight in weights if weight.name not in indexer_weights]


class Glm5(DeepSeekV2):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config_path = os.path.join(ckpt_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as reader:
                architecture = json.load(reader)
            config.swiglu_limit = float(architecture.get("swiglu_limit", 0.0))
            config.index_topk_freq = int(architecture.get("index_topk_freq", 1))
            config.index_skip_topk_offset = architecture.get("index_skip_topk_offset")
            config.index_topk_pattern = architecture.get("index_topk_pattern")
            config.indexer_types = architecture.get("indexer_types")
            if cls is Glm5:
                config._glm5_loop_layer_range = architecture.get(
                    "glm5_loop_layer_range"
                )
            if cls is Glm5 and architecture.get("glm54_mock_vit") is True:
                from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_mock_vit import (
                    configure_glm54_mock_vit,
                )

                configure_glm54_mock_vit(config, architecture, ckpt_path)
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        from rtp_llm.utils.glm5_layer_repeat import (
            GLM5_LOOP_SWA_TAG,
            GLM5_LOOP_SWA_WINDOW,
            configure_glm5_layer_repeat,
            glm5_loop_pass2_source_layer,
        )

        configure_glm5_layer_repeat(model_config)
        if model_config.kv_cache_spec_descs:
            for layer_idx, descs in enumerate(model_config.kv_cache_spec_descs):
                if glm5_loop_pass2_source_layer(
                    model_config, layer_idx
                ) is not None and [desc.tag for desc in descs] != [GLM5_LOOP_SWA_TAG]:
                    raise ValueError("GLM5.4 Pass 2 requires the loop SWA cache layout")
            return
        super()._post_build_model_config(model_config)
        if not (
            model_config.attn_config.is_sparse and model_config.attn_config.use_mla
        ):
            return
        if model_config.num_layers and not dsa_layer_has_indexer(model_config, 0):
            raise ValueError("DSA layer 0 cannot share Indexer KV before a full layer")
        loop_swa_desc = None
        if getattr(model_config, "_glm5_layer_source_ids", None) is not None:
            from rtp_llm.ops import (
                CacheCpPolicyDesc,
                CacheGroupType,
                CacheReusePolicyDesc,
                CacheTailPolicyDesc,
                CpBlockMappingMode,
                CpBlockSliceMode,
                KVCacheSpecDesc,
                KVCacheSpecType,
            )

            attention = model_config.attn_config
            loop_swa_desc = KVCacheSpecDesc()
            loop_swa_desc.tag = GLM5_LOOP_SWA_TAG
            loop_swa_desc.cache_type = KVCacheSpecType.MLA
            loop_swa_desc.group_type = CacheGroupType.SWA
            cp = CacheCpPolicyDesc()
            # Every CP rank writes the same absolute-position SWA pages after
            # gathering the new rows. The P/D transfer can use one full copy.
            cp.mapping = CpBlockMappingMode.NONE
            cp.slice = CpBlockSliceMode.NONE
            loop_swa_desc.cp = cp
            reuse = CacheReusePolicyDesc()
            # A reusable prompt prefix also needs its last window of Pass 2 KV.
            reuse.enable_prefix_reuse = True
            loop_swa_desc.reuse = reuse
            tail = CacheTailPolicyDesc()
            block_tokens = attention.tokens_per_block
            # A window whose newest token just entered a page can straddle
            # more pages than ceil(window / block_tokens).
            tail.active_tail_blocks = (
                1 + (GLM5_LOOP_SWA_WINDOW - 1 + block_tokens - 1) // block_tokens
            )
            loop_swa_desc.tail = tail

        layer_descs = []
        for layer_idx, descs in enumerate(model_config.kv_cache_spec_descs):
            if (
                loop_swa_desc is not None
                and glm5_loop_pass2_source_layer(model_config, layer_idx) is not None
            ):
                layer_descs.append([loop_swa_desc])
            else:
                layer_descs.append(
                    [
                        desc
                        for desc in descs
                        if desc.tag != "indexer_kv"
                        or dsa_layer_has_indexer(model_config, layer_idx)
                    ]
                )
        model_config.kv_cache_spec_descs = layer_descs

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.glm5 import Glm5MoeModel

        self.py_model = Glm5MoeModel(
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
        return Glm5Weight


class Glm5MtpWeight(Glm5Weight):
    """Weight loader for GLM-5 MTP that supports two checkpoint layouts.

    Layout A (legacy, extracted MTP-only checkpoint):
        config.json reports num_hidden_layers=1, MTP weights live at
        model.layers.0.* with embedding/lm_head also under model.layers.0.*.

    Layout B (full GLM-5 checkpoint, sglang/vllm style):
        config.json reports num_hidden_layers=N (e.g. 78) and
        num_nextn_predict_layers>=1, MTP weights at model.layers.{N}.*,
        embedding at model.embed_tokens.weight, lm_head at lm_head.weight.

    The mode is selected via model_config.mtp_layer_offset, set by
    Glm5Mtp._create_config(). offset==0 => Layout A; offset>0 => Layout B.
    """

    def _process_meta(self, meta_dict, weight_keys):
        # The MTP layer index in the source checkpoint (78 for Layout B, 0 for
        # Layout A). DeepSeekV2Weight._process_meta only inspects layers
        # [0, _num_layers) which would miss the MTP layer in Layout B.
        mtp_layer_idx = int(getattr(self.model_config, "mtp_layer_offset", 0) or 0)
        if f"model.layers.{mtp_layer_idx}.self_attn.q_a_proj.weight" in weight_keys:
            self.q_use_lora = True
        if (
            f"model.layers.{mtp_layer_idx}.mlp.gate.e_score_correction_bias"
            in weight_keys
        ):
            self.has_e_score_correction_bias = True

    def _get_weight_info(self):
        mtp_layer_idx = int(getattr(self.model_config, "mtp_layer_offset", 0) or 0)

        if mtp_layer_idx == 0:
            embedding_ckpt = "model.layers.0.embed_tokens.weight"
            lm_head_ckpt = "model.layers.0.shared_head.head.weight"
        else:
            embedding_ckpt = "model.embed_tokens.weight"
            lm_head_ckpt = "lm_head.weight"

        weights = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo(embedding_ckpt, identity)],
                identity,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo(lm_head_ckpt, identity)],
                identity,
            ),
            AtomicWeight(
                W.multi_tokens_predict_final_ln_gamma,
                [
                    CkptWeightInfo(
                        f"model.layers.{mtp_layer_idx}.shared_head.norm.weight",
                        identity,
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.multi_tokens_predict_final_ln_beta,
                [],
                functools.partial(zeros, shape=[self._hidden_size]),
            ),
            AtomicWeight(
                W.multi_tokens_predict_enorm,
                [
                    CkptWeightInfo(
                        f"model.layers.{mtp_layer_idx}.enorm.weight", identity
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.multi_tokens_predict_hnorm,
                [
                    CkptWeightInfo(
                        f"model.layers.{mtp_layer_idx}.hnorm.weight", identity
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.multi_tokens_predict_eh_proj,
                [
                    CkptWeightInfo(
                        f"model.layers.{mtp_layer_idx}.eh_proj.weight", identity
                    )
                ],
                transpose,
            ),
        ]
        assert self._num_layers == 1
        layer_weights: List[List[WeightModule]] = []
        for layer in range(self._num_layers):
            per_layer = self._get_hf_layer_weight_info(layer)
            if mtp_layer_idx != 0:
                # Templates contain "{i}" placeholders that the framework will
                # later substitute with layer_id (= 0 here). Pre-substitute
                # them with the real MTP layer index so the loader looks at
                # model.layers.{mtp_layer_idx}.* in the full checkpoint.
                self._remap_layer_ckpt_names(per_layer, mtp_layer_idx)
            layer_weights.append(per_layer)

        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)

    @staticmethod
    def _remap_layer_ckpt_names(layer_weights, target_layer_idx: int) -> None:
        target = str(target_layer_idx)
        for wm in layer_weights:
            for component in wm.get_components():
                ckpt_list = getattr(component, "weights", None)
                if not ckpt_list:
                    continue
                for ckpt in ckpt_list:
                    if hasattr(ckpt, "name") and "{i}" in ckpt.name:
                        ckpt.name = ckpt.name.replace("{i}", target)


class Glm5Mtp(Glm5):

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        target = target_model.model_config
        draft = draft_model_config
        if (
            target.model_type != "glm_5"
            or draft.model_type != "glm_5_mtp"
            or draft.mtp_layer_offset <= 0
            or not target.ckpt_path
            or not draft.ckpt_path
            or os.path.realpath(target.ckpt_path) != os.path.realpath(draft.ckpt_path)
        ):
            return ()

        loader = target_model.model_weights_loader
        merged_lora = (
            loader.get_load_config().merge_lora
            if loader is not None
            else target_model.merge_lora
        )
        if (
            merged_lora
            or target.enable_output_vocab_pruning
            or draft.enable_output_vocab_pruning
            or target.output_vocab_ids != draft.output_vocab_ids
            or draft.normalize_lm_head_weight
            or draft.logit_scale != 1.0
        ):
            return ()

        def weight_layout(config):
            return (
                config.vocab_size,
                config.hidden_size,
                config.data_type,
                config.tie_word_embeddings,
                config.enable_fp32_lm_head,
                config.normalize_lm_head_weight,
                config.logit_scale,
            )

        layout = weight_layout(target)
        if None in layout or layout != weight_layout(draft):
            return ()
        return (W.embedding, W.lm_head)

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        num_main_layers = config.num_layers
        num_mtp_layers = 1
        config_path = os.path.join(ckpt_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as reader:
                config_json = json.loads(reader.read())
            num_main_layers = int(config_json.get("num_hidden_layers", num_main_layers))
            num_mtp_layers = int(config_json.get("num_nextn_predict_layers", 1)) or 1
        # Layout A: standalone extracted MTP checkpoint (single layer only).
        # Layout B: full checkpoint where MTP layer is at index num_hidden_layers.
        if num_main_layers <= 1:
            config.mtp_layer_offset = 0
        else:
            config.mtp_layer_offset = num_main_layers
        config.num_layers = num_mtp_layers
        config.moe_layer_index = [i for i in range(config.num_layers)]
        config.is_mtp = True
        # Keep DSA enabled on the MTP layer to match HF ckpt (layer 78 ships
        # indexer weights) and to match sglang/vllm (both build the indexer
        # gated on ``hasattr(config, "index_topk")`` / ``is_deepseek_dsa(config)``
        # independent of ``is_nextn``). Disabling it here drops draft quality
        # (acceptance ~2.0/3 vs expected ~2.7/3) because the draft attention
        # sees full KV instead of the trained top-2048 sparse pattern.
        return config

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel

        self.py_model = GenericMoeMTPModel(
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
        return Glm5MtpWeight


register_model("glm_5", Glm5, ["GlmMoeDsaForCausalLM"])
register_model("glm_5_mtp", Glm5Mtp, ["GlmMoeDsaMtpForCausalLM"])
