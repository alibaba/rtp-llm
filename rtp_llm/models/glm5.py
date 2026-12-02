import functools
import json
import os
from typing import List

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.per_block_fp8_quant_weight import (
    PerBlockFp8Weight,
    _unpack_ue8m0_scale_bytes,
)
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2, DeepSeekV2Weight
from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    transpose,
    transpose_slice_k,
    transpose_slice_v,
    zeros,
)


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


def _uses_glm54_fp8_kv_b(config, tp_size):
    quant = getattr(config, "quant_config", None)
    if not (
        getattr(config, "_glm_loop_checkpoint", False)
        and type(quant) is Fp8BlockWiseQuantConfig
        and quant.is_quanted()
        and quant.group_size() == 128
        and quant.scale_fmt in (None, "float32")
    ):
        return False
    attn = config.attn_config
    head_width = attn.nope_head_dim + attn.v_head_dim
    # The final FP8 pair is split along N. A supported absorbed shard must
    # contain complete original 128-row scale tiles.
    use_source_scales = getattr(quant, "glm54_source_fp32_linear", False)
    aligned = (
        attn.use_mla
        and tp_size > 0
        and attn.head_num % tp_size == 0
        and (attn.head_num // tp_size) * head_width % 128 == 0
        and attn.kv_lora_rank % 128 == 0
    )
    if use_source_scales:
        if not aligned:
            raise ValueError("GLM5.4 source-scale KV-B requires aligned TP block boundaries")
        return True
    if not aligned or not torch.cuda.is_available():
        return False

    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
        is_deep_gemm_e8m0_used,
    )

    return is_deep_gemm_e8m0_used()


class Glm54Fp8KvBWeight(PerBlockFp8Weight):
    @classmethod
    def support(cls, quant_config, src_weight_info):
        # Selected by Glm5Weight rather than by the generic quant registry.
        return False

    def _postprocess(self, tensor, device, load_config):
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            block_quant_dequant,
        )

        result = super()._postprocess(tensor, device, load_config)
        weight = result[W.mla_kv_b_w]
        scales = result[W.mla_kv_b_s]
        config = self.kernel.config
        head_width = config.nope_head_dim + config.v_head_dim
        rows, cols = weight.shape
        source_fp32 = getattr(
            getattr(self, "quant_config", None), "glm54_source_fp32_linear", False
        )
        scale_shape = (
            (rows // 128, (cols + 127) // 128)
            if source_fp32
            else (rows, (cols + 511) // 512)
        )
        if (
            weight.dtype != torch.float8_e4m3fn
            or scales.dtype != (torch.float32 if source_fp32 else torch.int32)
            or scales.shape != scale_shape
            or rows % head_width
            or rows % 128
            or cols != config.kv_lora_rank
        ):
            raise ValueError(
                "GLM5.4 absorbed MLA requires aligned, postprocessed KV-B FP8 "
                f"weights and matching scales, got {weight.shape} {weight.dtype} "
                f"and {scales.shape} {scales.dtype}"
            )
        block_scales = scales
        if not source_fp32:
            # Packed UE8M0 repeats every tile's scales over its 128 rows.
            exponents = _unpack_ue8m0_scale_bytes(scales[::128], cols, 128)
            block_scales = exponents.to(torch.uint8).view(torch.float8_e8m0fnu).float()
        dense = block_quant_dequant(
            weight, block_scales, [128, 128], load_config.compute_dtype
        )
        args = (rows // head_width, config.nope_head_dim, config.v_head_dim, cols)
        result[W.mla_kc] = transpose_slice_k([dense], *args)
        result[W.mla_vc] = transpose_slice_v([dense], *args)
        return result


class Glm54KvBAtomicWeight(MlaAttnAtomicWeight):
    @classmethod
    def create(cls, weight_info, quant_config=None):
        return Glm54Fp8KvBWeight(weight_info, quant_config, name=weight_info.name)


_GLM_LOOP_TARGET_ARCHS = (
    "GlmLoopForConditionalGeneration",
    "GlmLoopForCausalLM",
)
_GLM_LOOP_DRAFT_ARCH = "GlmLoopForConditionalGenerationNextN"
_GLM_LOOP_LANGUAGE_PREFIX = "model.language_model."


def _canonical_glm_loop_text_fields(fields):
    # Canonicalize each level before merging so a wrapper alias cannot win
    # over an explicitly specified field in text_config.
    fields = dict(fields)
    if fields.get("torch_dtype") is None and fields.get("dtype") is not None:
        fields["torch_dtype"] = fields["dtype"]
    if fields.get("num_experts") is not None:
        fields["n_routed_experts"] = fields["num_experts"]
    if not fields.get("rope_parameters") and fields.get("rope_scaling"):
        fields["rope_parameters"] = fields["rope_scaling"]
    return fields


def _read_glm5_checkpoint_config(ckpt_path):
    config_path = os.path.join(ckpt_path, "config.json")
    if not os.path.exists(config_path):
        return None, None
    with open(config_path) as reader:
        root = json.load(reader)
    is_loop = root.get("model_type") in ("glm_loop", "glm_loop_text") or any(
        arch in (*_GLM_LOOP_TARGET_ARCHS, _GLM_LOOP_DRAFT_ARCH)
        for arch in (root.get("architectures") or ())
    )
    if not is_loop:
        return root, root

    text = root.get("text_config")
    if text is not None and not isinstance(text, dict):
        raise ValueError("GLM Loop text_config must be an object")
    if text is not None:
        nested_quant = text.get("quantization_config")
        wrapper_quant = root.get("quantization_config")
        if nested_quant and (
            (wrapper_quant and nested_quant != wrapper_quant)
            or root.get("quantization")
        ):
            raise ValueError(
                "GLM Loop wrapper and text quantization declarations disagree"
            )
    cfg = {
        **_canonical_glm_loop_text_fields(root),
        **_canonical_glm_loop_text_fields(text or {}),
    }
    for name, expected in (
        ("num_hidden_layers", 78),
        ("loop_prelude_layers", 26),
        ("loop_layers", 28),
        ("loop_cycles", 2),
        ("loop_coda_layers", 24),
        ("loop_swa_window", 128),
    ):
        if cfg.get(name, expected) != expected:
            raise ValueError(f"GLM Loop requires {name}={expected}")
        cfg[name] = expected

    layer_kinds = cfg.get("layer_types")
    if layer_kinds is not None and layer_kinds != ["indexed_attention"] * 78:
        raise ValueError("GLM Loop requires indexed attention on all physical layers")
    mlp_kinds = cfg.get("mlp_layer_types")
    if mlp_kinds is not None:
        dense = next(
            (i for i, kind in enumerate(mlp_kinds) if kind != "dense"), len(mlp_kinds)
        )
        if mlp_kinds != ["dense"] * dense + ["sparse"] * (78 - dense):
            raise ValueError(
                "GLM Loop MLP layout must be a dense prefix followed by MoE"
            )
        if cfg.get("first_k_dense_replace", dense) != dense:
            raise ValueError("GLM Loop dense layer declarations disagree")
        cfg["first_k_dense_replace"] = dense
    else:
        cfg.setdefault("first_k_dense_replace", 3)
    if not 0 <= cfg["first_k_dense_replace"] <= cfg["loop_prelude_layers"]:
        raise ValueError("GLM Loop dense layers must end in the prelude")

    cfg.setdefault("rms_norm_eps", 1e-5)
    cfg.setdefault("norm_topk_prob", True)
    cfg.setdefault("scoring_func", "sigmoid")
    cfg["moe_layer_freq"] = 1
    cfg["swiglu_limit"] = 0.0
    if cfg.get("position_embedding_type", "mrope-interleave") != "mrope-interleave":
        raise ValueError("GLM Loop requires interleaved rotary position encoding")
    for key in ("rope_interleave", "indexer_rope_interleave"):
        if cfg.get(key, True) is not True:
            raise ValueError(f"GLM Loop requires {key}=true")
        cfg[key] = True
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if (
        rope.get("rope_type", "default") != "default"
        or rope.get("partial_rotary_factor", 1.0) != 1.0
    ):
        raise ValueError("GLM Loop requires default RoPE over the full rotary slice")
    cfg["rope_parameters"] = {
        **rope,
        "rope_theta": rope.get("rope_theta", cfg.get("rope_theta", 1_000_000.0)),
    }
    sections = rope.get("mrope_section", [8, 12, 12])
    if (
        not isinstance(sections, (list, tuple))
        or len(sections) != 3
        or any(type(n) is not int or n <= 0 for n in sections)
        or 2 * sum(sections) != cfg.get("qk_rope_head_dim")
    ):
        raise ValueError("GLM Loop mrope_section must partition the rotary pairs")
    cfg.pop("rope_scaling", None)  # This is a default MRoPE config, never YaRN.
    cfg.setdefault("index_topk", 2048)
    cfg.setdefault("index_head_dim", 128)
    cfg.setdefault("index_n_heads", 32)
    cfg.setdefault("index_skip_topk_offset", 2)
    cfg.setdefault("num_nextn_predict_layers", 1)
    cfg["glm5_loop_layer_range"] = [26, 54]

    quant = cfg.get("quantization_config") or {}
    if str(quant.get("quant_method", "")).lower() == "mxfp8" or quant.get(
        "weight_block_size"
    ) == [1, 32]:
        raise ValueError("GLM Loop MXFP8 weights require a dedicated weight loader")
    return root, cfg


def _set_checkpoint_language_prefix(loader, weight_keys):
    if not getattr(loader.model_config, "_glm_loop_checkpoint", False):
        return weight_keys
    # Some exports store the text backbone directly under model rather
    # than wrapping it beneath the multimodal language_model module.
    loader._glm_loop_language_prefix = (
        _GLM_LOOP_LANGUAGE_PREFIX
        if any(
            key.startswith(_GLM_LOOP_LANGUAGE_PREFIX + "layers.") for key in weight_keys
        )
        else "model."
    )
    loader._glm_loop_source_keys = weight_keys
    prefix = _GLM_LOOP_LANGUAGE_PREFIX
    return {
        ("model." + key[len(prefix) :]) if key.startswith(prefix) else key
        for key in weight_keys
    }


def _restore_checkpoint_language_names(loader, weight_info):
    preferred_prefix = getattr(
        loader,
        "_glm_loop_language_prefix",
        loader.model_config._glm_loop_language_prefix,
    )
    source_keys = getattr(loader, "_glm_loop_source_keys", ())
    for layer_idx, weights in enumerate(
        (weight_info.weights, *weight_info.layer_weights), -1
    ):
        for weight in weights:
            for part in weight.get_components():
                for tensor in getattr(part, "weights", ()):
                    if not tensor.name.startswith("model."):
                        continue
                    # Expert descriptors expand expert_id after this step.
                    # Use a physical expert to identify the source namespace
                    # while leaving the descriptor's template intact.
                    flat = tensor.name
                    if layer_idx >= 0:
                        flat = flat.format(i=layer_idx, i_1=layer_idx + 1, expert_id=0)
                    nested = _GLM_LOOP_LANGUAGE_PREFIX + flat[len("model.") :]
                    flat_exists, nested_exists = (
                        flat in source_keys,
                        nested in source_keys,
                    )
                    use_nested = (
                        preferred_prefix != "model."
                        if flat_exists == nested_exists
                        else nested_exists
                    )
                    if use_nested:
                        tensor.name = (
                            _GLM_LOOP_LANGUAGE_PREFIX + tensor.name[len("model.") :]
                        )

    return weight_info


def _stack_loop_gate_weights(tensors, expected_shape):
    for pass_index, tensor in enumerate(tensors):
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"GLM5 Damp Gate {pass_index + 1} expects shape {expected_shape}, "
                f"got {tuple(tensor.shape)}"
            )
    return torch.stack(tensors)


class Glm5Weight(DeepSeekV2Weight):
    def _process_meta(self, meta_dict, weight_keys):
        keys = _set_checkpoint_language_prefix(self, weight_keys)
        super()._process_meta(meta_dict, keys)
        if getattr(self.model_config, "_glm_loop_checkpoint", False):
            for candidate in (
                "loop_region_gate_1_{cycle}",
                "model.loop_damp_gates.{cycle}",
            ):
                gate_keys = [
                    f"{candidate.format(cycle=cycle)}.{part}"
                    for cycle in range(2)
                    for part in ("weight", "bias")
                ]
                if all(key in keys for key in gate_keys):
                    self._glm_loop_gate_template = candidate
                    return
            raise ValueError("GLM Loop requires weight and bias for both damp gates")

    def _get_weight_info(self):
        weight_info = super()._get_weight_info()
        if getattr(self.model_config, "_glm_loop_checkpoint", False):
            template = getattr(
                self, "_glm_loop_gate_template", "loop_region_gate_1_{cycle}"
            )
            for name, part, shape in (
                (W.glm5_loop_gate_weight, "weight", (1, self._hidden_size)),
                (W.glm5_loop_gate_bias, "bias", (1,)),
            ):
                weight_info.weights.append(
                    AtomicWeight(
                        name,
                        [
                            CkptWeightInfo(f"{template.format(cycle=i)}.{part}")
                            for i in range(2)
                        ],
                        functools.partial(
                            _stack_loop_gate_weights, expected_shape=shape
                        ),
                    )
                )
            return _restore_checkpoint_language_names(self, weight_info)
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
        if _uses_glm54_fp8_kv_b(self.model_config, self.tp_size):
            # Load the projection once. Its postprocess adds the local
            # absorbed K/V from the representation used by its backend.
            kv_b = next(weight for weight in weights if weight.name == W.mla_kv_b_w)
            weights = [
                weight
                for weight in weights
                if weight.name not in (W.mla_kv_b_w, W.mla_kc, W.mla_vc)
            ]
            weights.append(
                Glm54KvBAtomicWeight(
                    kv_b.name,
                    kv_b.weights,
                    kv_b.process_fun,
                    data_type=kv_b.data_type,
                    config=kv_b.config,
                )
            )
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
    def _resident_fingerprint(self):
        identity = super()._resident_fingerprint()
        if _uses_glm54_fp8_kv_b(
            self.model_config, self.parallelism_config.get_attn_tp_size()
        ):
            source_fp32 = getattr(
                self.model_config.quant_config, "glm54_source_fp32_linear", False
            )
            identity["glm54_absorbed_kv_b"] = (
                "source_fp32_v1" if source_fp32 else "postprocessed_ue8m0_v1"
            )
        return identity

    @classmethod
    def _from_hf(cls, config: ModelConfig, ckpt_path: str):
        root, architecture = _read_glm5_checkpoint_config(ckpt_path)
        if root is None:
            return
        DeepSeekV2._from_hf(config, ckpt_path, config_json=architecture)
        config.swiglu_limit = float(architecture.get("swiglu_limit") or 0.0)
        config.index_topk_freq = int(architecture.get("index_topk_freq", 1))
        config.index_skip_topk_offset = architecture.get("index_skip_topk_offset")
        config.index_topk_pattern = architecture.get("index_topk_pattern")
        config.indexer_types = architecture.get("indexer_types")
        if root is not architecture:
            config._glm_loop_checkpoint = True
            config.attn_config.rope_config.index_factor = 3
            config.mm_model_config.mm_position_ids_style = 2
            config._glm_loop_mrope_sections = tuple(
                architecture["rope_parameters"].get("mrope_section", [8, 12, 12])
            )
            max_positions = architecture.get(
                "max_position_embeddings", config.max_seq_len
            )
            if type(max_positions) is not int or max_positions <= 0:
                raise ValueError(
                    "GLM Loop max_position_embeddings must be a positive integer"
                )
            config.max_seq_len = max_positions
            reuse_draft_index = architecture.get("index_share_for_mtp_iteration", False)
            if type(reuse_draft_index) is not bool:
                raise ValueError(
                    "GLM Loop index_share_for_mtp_iteration must be a boolean"
                )
            config._glm_loop_index_share_for_mtp_iteration = reuse_draft_index
            config._glm_loop_language_prefix = (
                _GLM_LOOP_LANGUAGE_PREFIX
                if root.get("text_config") is not None
                else "model."
            )
        if cls is Glm5:
            config._glm5_loop_layer_range = architecture.get("glm5_loop_layer_range")
            if root is not architecture and root.get("vision_config") is not None:
                from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_vit import (
                    configure_glm54_vit,
                )

                configure_glm54_vit(config, root, ckpt_path)
            if root.get("glm54_mock_vit") is True:
                from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_mock_vit import (
                    configure_glm54_mock_vit,
                )

                configure_glm54_mock_vit(config, root, ckpt_path)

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
        weight_keys = _set_checkpoint_language_prefix(self, weight_keys)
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

        info = ModelWeightInfo(layer_weights=layer_weights, weights=weights)
        if getattr(self.model_config, "_glm_loop_checkpoint", False):
            return _restore_checkpoint_language_names(self, info)
        return info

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
        _, config_json = _read_glm5_checkpoint_config(ckpt_path)
        if config_json is not None:
            num_main_layers = int(config_json.get("num_hidden_layers", num_main_layers))
            num_mtp_layers = int(config_json.get("num_nextn_predict_layers", 1))
            if getattr(config, "_glm_loop_checkpoint", False) and num_mtp_layers != 1:
                raise ValueError("GLM Loop draft requires one physical NextN layer")
            num_mtp_layers = num_mtp_layers or 1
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


register_model("glm_5", Glm5, ["GlmMoeDsaForCausalLM", *_GLM_LOOP_TARGET_ARCHS])
register_model("glm_5_mtp", Glm5Mtp, ["GlmMoeDsaMtpForCausalLM", _GLM_LOOP_DRAFT_ARCH])
