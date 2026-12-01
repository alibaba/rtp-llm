"""DeepSeek V4.1 Flash configuration and checkpoint weight descriptors."""

import json
import os

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.v41_runtime import v41_backend_for_config
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.deepseek_v4 import (
    DeepSeekV4,
    DeepSeekV4DSpark,
    DeepSeekV4DSparkWeight,
    DeepSeekV4Weight,
)
from rtp_llm.ops import HybridAttentionType
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, sp_id


class DeepSeekV41Weight(DeepSeekV4Weight):

    def _process_meta(self, meta_dict, weight_keys):
        super()._process_meta(meta_dict, weight_keys)
        self._has_vision_router_bias = any(
            key.endswith(".ffn.gate.bias_vl") for key in weight_keys
        )

    def _build_router(self, layer_id):
        weights = super()._build_router(layer_id)
        if self._has_vision_router_bias:
            weights.append(
                AtomicWeight(
                    W.v4_router_bias_vl,
                    [CkptWeightInfo(self._key("ffn.gate.bias_vl"), identity)],
                    identity,
                    data_type=torch.float32,
                )
            )
        return weights

    def _get_hf_layer_weight_info(self, layer_id):
        # Reuse V4's common projections/MoE/mHC, whose checkpoint names match.
        # Ratios 1/2 deliberately do not enter V4's 4/128 compressor builders.
        weights = super()._get_hf_layer_weight_info(layer_id)
        config = self.model_config.deepseek_v41_config
        if layer_id in config["kv_source_layer_ids"]:
            compressor = [
                (W.v4_compressor_wkv, "wkv.weight"),
                (W.v4_compressor_norm, "norm.weight"),
            ]
            if self._compress_ratio(layer_id) == 2:
                compressor.append((W.v4_compressor_wgate, "wgate.weight"))
            for name, suffix in compressor:
                weights.append(
                    AtomicWeight(
                        name,
                        [
                            CkptWeightInfo(
                                self._key(f"attn.compressor.{suffix}"), identity
                            )
                        ],
                        identity,
                        data_type=torch.bfloat16,
                    )
                )
            for name, suffix in (
                (W.v41_indexer_wk, "wk.weight"),
                (W.v41_indexer_k_norm, "k_norm.weight"),
            ):
                weights.append(
                    AtomicWeight(
                        name,
                        [CkptWeightInfo(self._key(f"attn.indexer.{suffix}"), identity)],
                        identity,
                        data_type=torch.bfloat16,
                    )
                )
        if layer_id in config["index_source_layer_ids"]:
            weights += self._build_indexer(layer_id)
        # Engram tables and projection are loaded by the host-memory Engram
        # module. Declaring the 196 GB tables here would copy them to every GPU.
        return weights

    def _get_weight_info(self):
        info = super()._get_weight_info()
        obsolete_head = {W.v4_hc_head_base, W.v4_hc_head_fn, W.v4_hc_head_scale}
        info.weights = [w for w in info.weights if w.name not in obsolete_head]
        return info


class DeepSeekV41(DeepSeekV4):

    @classmethod
    def _create_config(cls, ckpt_path):
        with open(os.path.join(ckpt_path, "config.json")) as reader:
            raw = json.load(reader)
        text = {**raw, **raw.get("text_config", {})}
        text.pop("text_config", None)
        text["checkpoint_path"] = ckpt_path
        config = ModelConfig()
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        DeepSeekV4._from_hf(config, ckpt_path, config_json=text)
        config.is_deepseek_v41 = True
        config.mm_model_config.is_multimodal = v41_backend_for_config() in ("cuda", "ppu")
        if config.mm_model_config.is_multimodal:
            image_token_id = int(raw["image_token_id"])
            config.mm_model_config.mm_sep_tokens = [[image_token_id]]
            # The generic multimodal path keeps feature hashes for KV-cache identity.
            # Model/history readers must still see the checkpoint's image token.
            config.mm_model_config.semantic_mm_token_id = image_token_id
            config.mm_related_params.special_tokens["default_mm_token"] = (
                "<\uff5cdeepseek_image\uff5c>"
            )
        config.deepseek_v41_config = text
        if config.mm_model_config.is_multimodal:
            config.mm_related_params.config["v41_config"] = raw
        config.max_seq_len = int(text["max_position_embeddings"])
        config.config_dtype = text.get("dtype", text.get("torch_dtype", "bfloat16"))
        config.attn_config.v41_kv_source_layer_ids = list(text["kv_source_layer_ids"])
        # V4.1 reference scales attention by head_dim**-0.5; YaRN is in RoPE.
        config.attn_config.softmax_extra_scale = 1.0
        config.special_tokens.bos_token_id = int(text.get("bos_token_id", 0))
        config.special_tokens.eos_token_id = int(text.get("eos_token_id", 1))
        return config

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        cls._build_dsv4_kv_cache_config(model_config, kv_cache_config)

    @classmethod
    def _build_dsv4_kv_cache_config(cls, model_config, kv_cache_config):
        from rtp_llm.models.dsv41_kv_cache import configure_v41_kv_cache

        configure_v41_kv_cache(model_config, kv_cache_config)

    def _load(self, device: str):
        w13_bank = None
        if (
            os.environ.get("RTP_V41_PPU_DECODE_W13_BANK", "1") == "1"
            and v41_backend_for_config() == "ppu"
            and self.hw_kernel_config.enable_cuda_graph
        ):
            from rtp_llm.models_py.modules.dsv41.ppu.moe import reserve_decode_w13_bank

            w13_bank = reserve_decode_w13_bank(
                device,
                self.model_weights_loader.get_load_config(),
                self.model_config.deepseek_v41_config,
            )
        super()._load(device)
        if w13_bank is not None:
            self.weight._ppu_decode_w13_bank = w13_bank

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_model import DeepSeekV41Model

        self.py_model = DeepSeekV41Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            device_resource_config=self.device_resource_config,
        )

    @staticmethod
    def get_weight_cls():
        backend = v41_backend_for_config()
        if backend != "cuda":
            from rtp_llm.models_py.modules.dsv41.backend import get_v41_backend

            return get_v41_backend(backend).weight_cls
        return DeepSeekV41Weight


class DeepSeekV41DSparkWeight(DeepSeekV4DSparkWeight):
    def _get_weight_info(self):
        info = super()._get_weight_info()
        obsolete_head = {W.v4_hc_head_base, W.v4_hc_head_fn, W.v4_hc_head_scale}
        info.weights = [w for w in info.weights if w.name not in obsolete_head]
        # The new checkpoint renamed the Markov embedding and projection.
        for weight in info.weights:
            if weight.name == W.dspark_markov_w1:
                weight.weights = [
                    CkptWeightInfo(
                        f"mtp.{self._num_layers - 1}.markov_head.embed.weight", identity
                    )
                ]
            elif weight.name == W.dspark_markov_w2:
                weight.weights = [
                    CkptWeightInfo(
                        f"mtp.{self._num_layers - 1}.markov_head.head.weight", identity
                    )
                ]
        if (
            getattr(self.model_config, "dspark_confidence_enabled", False)
            and not self.prefill_commit_only
        ):
            info.weights.append(
                AtomicWeight(
                    W.dspark_confidence_head,
                    [
                        CkptWeightInfo(
                            f"mtp.{self._num_layers - 1}.confidence_head.proj.weight",
                            identity,
                        )
                    ],
                    identity,
                    data_type=torch.float32,
                )
            )
        return info


class DeepSeekV41DSpark(DeepSeekV41, DeepSeekV4DSpark):
    @classmethod
    def _create_config(cls, ckpt_path):
        config = DeepSeekV41._create_config(ckpt_path)
        config.mm_model_config.is_multimodal = False
        text = dict(config.deepseek_v41_config)
        layers = int(text["num_nextn_predict_layers"])
        ratios = text["compress_ratios"][config.num_layers :]
        if len(ratios) != layers or any(ratios):
            raise ValueError("V4.1 DSpark requires trailing SWA-only draft layers")
        config.num_layers = layers
        config.attn_config.layer_compress_ratios = [0] * layers
        config.attn_config.v41_kv_source_layer_ids = []
        config.expert_num = int(text["dspark_n_routed_experts"])
        config.moe_k = int(text["dspark_num_experts_per_tok"])
        config.moe_layer_index = list(range(layers))
        config.num_hash_layers = 0
        config.is_mtp = True
        text.update(
            kv_source_layer_ids=[], index_source_layer_ids=[], engram_layer_ids=[]
        )
        if v41_backend_for_config() == "ppu":
            from rtp_llm.models_py.modules.dsv41.ppu.dspark_modes import (
                SharedDSparkMode,
            )

            mode = SharedDSparkMode.from_config(text)
            if mode is not None:
                config.dspark_sample_from_anchor = mode.sample_from_anchor
                text = mode.freeze(text)
        config.deepseek_v41_config = text
        return config

    def _create_python_model(self):
        if v41_backend_for_config() == "ppu":
            from rtp_llm.models_py.modules.dsv41.ppu.dspark_model import (
                DeepSeekV41PPUDSparkModel,
            )

            self.py_model = DeepSeekV41PPUDSparkModel(
                self.model_config,
                self.parallelism_config,
                self.weight,
                self.moe_config,
                max_generate_batch_size=self.max_generate_batch_size,
                fmha_config=self.fmha_config,
                py_hw_kernel_config=self.hw_kernel_config,
                device_resource_config=self.device_resource_config,
            )
            owner = self._weight_alias_owner
            if owner is None:
                raise ValueError("PPU DSpark requires the framework's target vocab owner")
            self.py_model.shared_vocab_owner = owner.weight
            return
        from rtp_llm.models_py.model_desc.deepseek_v41_dspark_model import (
            DeepSeekV41DSparkModel,
        )

        self.py_model = DeepSeekV41DSparkModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            device_resource_config=self.device_resource_config,
        )

    @staticmethod
    def get_weight_cls():
        if v41_backend_for_config() == "ppu":
            from rtp_llm.models_py.modules.dsv41.ppu.dspark_weights import (
                DeepSeekV41PPUDSparkWeight,
            )

            return DeepSeekV41PPUDSparkWeight
        return DeepSeekV41DSparkWeight


register_model("deepseek_v41", DeepSeekV41, ["DeepseekV41ForCausalLM"])
register_model("deepseek_v41_dspark", DeepSeekV41DSpark)
