import gc
import json
import logging
import math
import os
import sys
from typing import Any, Dict, Optional, Type, Union

import torch

CUR_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(str(CUR_PATH), ".."))

from rtp_llm.config.engine_config import EngineConfig, finalize_scheduler_config
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig, build_model_config
from rtp_llm.config.py_config_modules import (
    EmbeddingConfig,
    GenerateEnvConfig,
    LoraConfig,
    QuantizationConfig,
    RenderConfig,
    VitConfig,
)
from rtp_llm.model_factory_register import _model_factory, ensure_model_registered
from rtp_llm.ops import ProfilingDebugLoggingConfig, SpeculativeType, VitSeparation
from rtp_llm.utils.model_weight import W
from rtp_llm.utils.util import check_with_info


class ModelFactory:
    @staticmethod
    def _share_mtp_global_weights(model: Any, propose_model: Any) -> bool:
        """Share immutable globals with a same-checkpoint GLM5 or HY4 draft."""
        model_config = getattr(model, "model_config", None)
        propose_config = getattr(propose_model, "model_config", None)
        model_pair = (
            getattr(model_config, "model_type", None),
            getattr(propose_config, "model_type", None),
        )
        if (
            model_pair not in (("glm_5", "glm_5_mtp"), ("hy_v4", "hy_v4_mtp"))
            or (
                model_pair[0] == "glm_5"
                and int(getattr(propose_config, "mtp_layer_offset", 0) or 0) <= 0
            )
        ):
            return False

        # ``model.merge_lora`` is only the user preference and defaults to true.
        # The loader narrows it to ``database.has_lora() && preference``; use that
        # effective value so a normal checkpoint is not mistaken for merged LoRA.
        model_loader = getattr(model, "model_weights_loader", None)
        load_config = getattr(model_loader, "_load_config", None)
        effective_merge_lora = getattr(load_config, "merge_lora", None)
        if effective_merge_lora is None:
            # Keep fail-closed behavior for lightweight/custom model wrappers that
            # do not expose the loader's effective configuration.
            effective_merge_lora = bool(getattr(model, "merge_lora", False))
        if bool(effective_merge_lora):
            logging.warning(
                "skip MTP global weight sharing: target has merged LoRA"
            )
            return False
        for field, default in (
            ("normalize_lm_head_weight", False),
            ("logit_scale", 1.0),
        ):
            if getattr(model_config, field, default) != getattr(
                propose_config, field, default
            ):
                logging.warning(
                    "skip MTP global weight sharing: %s differs", field
                )
                return False

        model_ckpt_path = getattr(model_config, "ckpt_path", None)
        propose_ckpt_path = getattr(propose_config, "ckpt_path", None)
        if not isinstance(model_ckpt_path, str) or not isinstance(
            propose_ckpt_path, str
        ):
            logging.warning(
                "skip MTP global weight sharing: checkpoint path is unavailable"
            )
            return False
        model_ckpt = os.path.realpath(os.path.abspath(model_ckpt_path))
        propose_ckpt = os.path.realpath(os.path.abspath(propose_ckpt_path))
        if model_ckpt != propose_ckpt:
            logging.warning(
                "skip MTP global weight sharing: target and propose "
                "checkpoints differ (%s vs %s)",
                model_ckpt,
                propose_ckpt,
            )
            return False

        model_weights = getattr(model, "weight", None)
        propose_weights = getattr(propose_model, "weight", None)
        propose_py_model = getattr(propose_model, "py_model", None)
        propose_embedding = getattr(propose_py_model, "embed_tokens", None)
        if (
            model_weights is None
            or propose_weights is None
            or propose_embedding is None
        ):
            logging.warning(
                "skip MTP global weight sharing: model weights or "
                "propose embedding are unavailable"
            )
            return False

        names = (W.embedding, W.lm_head)
        shared_weights = []
        old_weights = []
        for name in names:
            shared = model_weights.global_weights.get(name)
            old = propose_weights.global_weights.get(name)
            if shared is None or old is None:
                logging.warning(
                    "skip MTP global weight sharing: missing %s", name
                )
                return False
            if (
                shared.shape != old.shape
                or shared.dtype != old.dtype
                or shared.device != old.device
                or shared.stride() != old.stride()
            ):
                logging.warning(
                    "skip MTP global weight sharing: incompatible %s "
                    "target=(shape=%s dtype=%s device=%s stride=%s) "
                    "propose=(shape=%s dtype=%s device=%s stride=%s)",
                    name,
                    tuple(shared.shape),
                    shared.dtype,
                    shared.device,
                    shared.stride(),
                    tuple(old.shape),
                    old.dtype,
                    old.device,
                    old.stride(),
                )
                return False
            shared_weights.append(shared)
            old_weights.append(old)

        if propose_embedding.weight.data_ptr() != old_weights[0].data_ptr():
            logging.warning(
                "skip MTP global weight sharing: Python embedding does "
                "not reference the propose ModelWeights embedding"
            )
            return False

        device = shared_weights[0].device
        use_cuda_metrics = device.type == "cuda" and torch.cuda.is_available()
        if use_cuda_metrics:
            free_before, _ = torch.cuda.mem_get_info(device)
            allocated_before = torch.cuda.memory_allocated(device)
            reserved_before = torch.cuda.memory_reserved(device)

        # C++ weight conversion happens after get_sp_model() returns. Repoint both
        # ModelWeights and the already-created Python embedding before conversion.
        for name, shared in zip(names, shared_weights):
            propose_weights.global_weights[name] = shared
        propose_embedding.weight = shared_weights[0]

        released_bytes = sum(
            old.untyped_storage().nbytes()
            for old, shared in zip(old_weights, shared_weights)
            if old.data_ptr() != shared.data_ptr()
        )
        old_weights.clear()
        # Python keeps for-loop variables alive in the surrounding scope. Drop
        # the last propose tensor before empty_cache(), otherwise lm_head stays
        # resident until this helper returns.
        del old, shared
        gc.collect()

        if use_cuda_metrics:
            with torch.cuda.device(device):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            free_after, _ = torch.cuda.mem_get_info(device)
            allocated_after = torch.cuda.memory_allocated(device)
            reserved_after = torch.cuda.memory_reserved(device)
            mib = 1024 * 1024
            logging.info(
                "shared MTP embedding/lm_head with target: "
                "storage=%d MiB, allocated=%d->%d MiB, reserved=%d->%d MiB, "
                "cuda_free=%d->%d MiB",
                released_bytes // mib,
                allocated_before // mib,
                allocated_after // mib,
                reserved_before // mib,
                reserved_after // mib,
                free_before // mib,
                free_after // mib,
            )
        else:
            logging.info(
                "shared MTP embedding/lm_head with target: storage=%d MiB",
                released_bytes // (1024 * 1024),
            )
        return True

    @staticmethod
    def get_config_json(ckpt_path: str):
        check_with_info(os.path.isdir(ckpt_path), f"{ckpt_path} check os.isdir failed")
        config_json_path = os.path.join(ckpt_path, "config.json")
        check_with_info(
            os.path.isfile(config_json_path),
            f"{config_json_path} check os.isdir failed",
        )
        with open(config_json_path, "r", encoding="utf-8") as reader:
            text = reader.read()
            return json.loads(text)

    @staticmethod
    def get_weight_cls(model_type: str):
        global _model_factory
        if not ensure_model_registered(model_type):
            raise KeyError(f"model type [{model_type}] is not registered")
        model_cls = _model_factory[model_type]
        return model_cls.get_weight_cls()

    @staticmethod
    def get_model_cls(model_type: str):
        global _model_factory
        if not ensure_model_registered(model_type):
            raise KeyError(f"model type [{model_type}] is not registered")
        model_cls = _model_factory[model_type]
        return model_cls

    @staticmethod
    def _create_model(
        model_config: ModelConfig,
        engine_config: EngineConfig,
        vit_config: Optional[VitConfig] = None,
        merge_lora: bool = False,
    ):
        """Create model from independent config objects.

        All model metadata (template_type, model_name, lora_infos, mm_model_config) is now stored in model_config.

        Args:
            model_config: Model configuration (contains mm_model_config)
            engine_config: Engine configuration
            vit_config: Optional VitConfig (needed for multimodal models)
            merge_lora: Whether to merge LoRA weights
        """
        model_type = model_config.model_type
        model_cls = ModelFactory.get_model_cls(model_type)

        # Get model_name from model_config (default to model class name if not set)
        model_name = model_config.model_name or model_cls.__name__
        model_config.model_name = model_name
        engine_config.runtime_config.model_name = model_name

        model = model_cls.from_config(
            model_config=model_config,
            parallelism_config=engine_config.parallelism_config,
            hw_kernel_config=engine_config.hw_kernel_config,
            kv_cache_config=engine_config.kv_cache_config,
            fmha_config=engine_config.fmha_config,
            moe_config=engine_config.moe_config,
            load_method=engine_config.load_config.load_method,
            max_generate_batch_size=engine_config.runtime_config.max_generate_batch_size,
            vit_config=vit_config,
            merge_lora=merge_lora,
            device_resource_config=engine_config.device_resource_config,
            force_cpu_load_weights=engine_config.load_config.force_cpu_load_weights,
        )
        return model

    @staticmethod
    def get_sp_model(
        model_config: ModelConfig,
        propose_model_config: Optional[ModelConfig],
        engine_config: EngineConfig,
        model: Optional[Any] = None,
    ) -> Optional[Any]:
        """Get and create ProposeModel from engine_config and propose_model_config.

        This function handles sp_type determination and ProposeModel creation logic.

        Args:
            model: Loaded main model whose immutable globals may be shared.
            model_config: Main ModelConfig (for max_seq_len alignment)
            propose_model_config: Optional propose ModelConfig
            engine_config: EngineConfig containing sp_config

        Returns:
            ProposeModel instance or None if no propose model needed
        """
        sp_type = engine_config.sp_config.type  # Get SpeculativeType enum value
        if sp_type == SpeculativeType.NONE:
            return None

        from rtp_llm.models.propose_model.propose_model import ProposeModel

        gen_num_per_circle = engine_config.sp_config.gen_num_per_cycle

        # Adjust sp_type based on propose model type if needed
        if (
            sp_type == SpeculativeType.VANILLA
            or sp_type == SpeculativeType.MTP
            or sp_type == SpeculativeType.EAGLE3
            or sp_type == SpeculativeType.EAGLE
            or sp_type == SpeculativeType.DSPARK
        ):
            model_type = propose_model_config.model_type
            if model_type in ("deepseek-v3-mtp", "mixtbstars-mtp"):
                logging.warning(
                    f"create sp model type is {model_type}, so change the sp type to mtp"
                )
                engine_config.sp_config.type = SpeculativeType.MTP
                sp_type = SpeculativeType.MTP
            elif model_type == "glm_5_mtp":
                logging.warning(
                    f"create sp model type is {model_type}, so change the sp type to eagle"
                )
                engine_config.sp_config.type = SpeculativeType.EAGLE
                sp_type = SpeculativeType.EAGLE
            elif model_type == "qwen_3_moe-mtp":
                logging.warning(
                    f"create sp model type is {model_type}, so change the sp type to eagle3"
                )
                engine_config.sp_config.type = SpeculativeType.EAGLE3
                sp_type = SpeculativeType.EAGLE3

            # Need to create GPT model for propose model
            model_cls = ModelFactory.get_model_cls(propose_model_config.model_type)
            # propose model's max seq len must be equal to score model's max seq len
            propose_model_config.max_seq_len = model_config.max_seq_len
            propose_model_config.gen_num_per_cycle = model_config.gen_num_per_cycle

            alias_names = ()
            if model is not None and sp_type == SpeculativeType.DSPARK:
                alias_names = tuple(
                    model_cls.speculative_weight_alias_names(
                        model, propose_model_config
                    )
                )
            if propose_model_config.dspark_share_target_lm_head and not alias_names:
                raise ValueError("GLM DSpark requires a loaded target lm_head owner")
            gpt_model = model_cls.from_config(
                model_config=propose_model_config,
                parallelism_config=engine_config.parallelism_config,
                hw_kernel_config=engine_config.hw_kernel_config,
                kv_cache_config=engine_config.kv_cache_config,
                fmha_config=engine_config.fmha_config,
                moe_config=engine_config.moe_config,
                load_method=engine_config.load_config.load_method,
                max_generate_batch_size=engine_config.runtime_config.max_generate_batch_size,
                device_resource_config=engine_config.device_resource_config,
                weight_alias_owner=model if alias_names else None,
                weight_alias_names=alias_names,
                vit_config=None,  # Propose model doesn't need vit_config
                merge_lora=False,  # Propose model doesn't need merge_lora
                force_cpu_load_weights=engine_config.load_config.force_cpu_load_weights,
            )
            for name in alias_names:
                if gpt_model.weight.get_global_weight(
                    name
                ) is not model.weight.get_global_weight(name):
                    raise RuntimeError(
                        f"shared draft weight {name!r} lost storage identity"
                    )
            if model is not None and sp_type != SpeculativeType.DSPARK:
                ModelFactory._share_mtp_global_weights(model, gpt_model)
            logging.info(f"create propose model {engine_config.sp_config.type}")
            return ProposeModel(sp_type, gen_num_per_circle, gpt_model)
        elif sp_type == SpeculativeType.DETERMINISTIC:
            logging.info(f"create propose model {engine_config.sp_config.type}")
            return ProposeModel(sp_type, gen_num_per_circle)
        else:
            raise ValueError(f"unknown sp_type: {str(sp_type)}")

        return None

    @staticmethod
    def from_model_configs(
        model_config: ModelConfig,
        engine_config: EngineConfig,
        world_info,
        vit_config: Optional[VitConfig] = None,
        merge_lora: bool = False,
        propose_model_config: Optional[ModelConfig] = None,
        defer_service_start: bool = False,
    ):
        """Create engine from independent config objects, with optional propose model.

        All model metadata (template_type, model_name, lora_infos, mm_model_config) should be set in model_config before calling this method.

        This replaces from_gpt_config() and returns BaseEngine instead of AsyncModel.

        Args:
            model_config: Model configuration (contains mm_model_config)
            engine_config: Engine configuration
            world_info: WorldInfo instance from DistributedServer
            vit_config: Optional VitConfig (needed for multimodal models)
            merge_lora: Whether to merge LoRA weights
            propose_model_config: Optional propose model configuration
            generate_env_config: Optional GenerateEnvConfig for loading default generate config

        Returns:
            BaseEngine instance (RPCEngine or EmbeddingCppEngine)
        """
        # Set gen_num_per_cycle on model_config so it flows to AttentionConfigs
        # for RoPE cache sizing in speculative decoding
        model_config.gen_num_per_cycle = engine_config.sp_config.gen_num_per_cycle

        model = ModelFactory._create_model(
            model_config=model_config,
            engine_config=engine_config,
            vit_config=vit_config,
            merge_lora=merge_lora,
        )

        model_type = model_config.model_type
        if model_type == "fake_model":
            logging.info("create fake_model")

        if (
            vit_config is not None
            and vit_config.vit_separation == VitSeparation.VIT_SEPARATION_ROLE
        ):
            logging.info("vit role, continue")
            return model

        # Create propose model if provided
        propose_model = ModelFactory.get_sp_model(
            model=model,
            model_config=model_config,
            propose_model_config=propose_model_config,
            engine_config=engine_config,
        )

        # Create engine using create_engine function (replaces AsyncModel)
        alog_conf_path = engine_config.profiling_debug_logging_config.ft_alog_conf_path

        from rtp_llm.async_decoder_engine.engine_creator import create_engine

        engine = create_engine(
            model=model,
            engine_config=engine_config,
            alog_conf_path=alog_conf_path,
            world_info=world_info,
            propose_model=propose_model,
            defer_service_start=defer_service_start,
        )
        engine.start()
        if propose_model:
            logging.info("create propose model done")
        logging.info("create engine done")
        return engine

    @staticmethod
    def create_model_config(
        model_args: ModelArgs,
        lora_config: LoraConfig,
        kv_cache_config: KVCacheConfig,
        profiling_debug_logging_config: ProfilingDebugLoggingConfig,
        generate_env_config: Optional[GenerateEnvConfig] = None,
        embedding_config: Optional[EmbeddingConfig] = None,
        quantization_config: Optional[QuantizationConfig] = None,
        render_config: Optional[Any] = None,
        eplb_config: Optional[Any] = None,
    ) -> ModelConfig:
        """Create ModelConfig from configuration objects.

        This method handles ModelConfig construction and initialization logic for the main model.

        The flow is:
        1. Call model's _create_config to create ModelConfig with model architecture
        2. Apply ModelArgs to ModelConfig (overwrite with user-provided values)
        3. Build ModelConfig with build_model_config

        Args:
            model_args: ModelArgs containing model configuration
            lora_config: LoraConfig containing LoRA configuration
            kv_cache_config: KVCacheConfig for model config building
            profiling_debug_logging_config: ProfilingDebugLoggingConfig for model config building
            generate_env_config: Optional GenerateEnvConfig for generation settings
            embedding_config: Optional EmbeddingConfig for embedding settings
            quantization_config: Optional QuantizationConfig for quantization settings
            render_config: Optional RenderConfig for renderer factory settings
            eplb_config: Optional EPLBConfig for EPLB settings

        Returns:
            ModelConfig instance for the main model
        """
        model_cls = ModelFactory.get_model_cls(model_args.model_type)
        model_config = model_cls._create_config(model_args.ckpt_path)
        build_model_config(
            model_config=model_config,
            model_args=model_args,
            kv_cache_config=kv_cache_config,
            profiling_debug_logging_config=profiling_debug_logging_config,
            embedding_config=embedding_config,
            quantization_config=quantization_config,
        )

        # Set model metadata fields
        # Set lora_infos from lora_config (direct assignment)
        if lora_config.lora_info:
            lora_infos = json.loads(lora_config.lora_info)
            model_config.lora_infos = lora_infos if lora_infos else {}

        # Set model_name (default to model class name)
        model_config.model_name = model_cls.__name__

        # Set renderer configuration fields
        model_config.generate_env_config = (
            generate_env_config
            if generate_env_config is not None
            else GenerateEnvConfig()
        )
        model_config.render_config = (
            render_config if render_config is not None else RenderConfig()
        )

        # Set eplb_config
        if eplb_config is not None:
            model_config.eplb_config = eplb_config

        logging.info("model_config: %s", model_config.to_string())

        return model_config

    @staticmethod
    def update_engine_config_from_model_config(
        engine_config: EngineConfig,
        model_config: ModelConfig,
    ) -> None:
        """Update EngineConfig based on ModelConfig.

        This method finalizes scheduler config and sets model_name in engine_config.

        Args:
            engine_config: EngineConfig to update
            model_config: ModelConfig containing model information
        """
        # Finalize scheduler config based on ModelConfig (only once, for main model)
        finalize_scheduler_config(
            fifo_scheduler_config=engine_config.runtime_config.fifo_scheduler_config,
            max_seq_len=model_config.max_seq_len,
            role_type=engine_config.pd_sep_config.role_type,
            use_batch_decode_scheduler=engine_config.runtime_config.use_batch_decode_scheduler,
            seq_size_per_block=model_config.attn_config.tokens_per_block,
        )

        # Set model_name to engine_config.runtime_config.model_name (for backward compatibility)
        engine_config.runtime_config.model_name = model_config.model_name

    @staticmethod
    def create_propose_model_config(
        engine_config: EngineConfig,
        model_config: ModelConfig,
        model_args: ModelArgs,
    ) -> Optional[ModelConfig]:
        """Create propose ModelConfig from configuration objects.

        This method handles ModelConfig construction and initialization logic for the propose model.
        The main model_config must be created first, as propose model's max_seq_len must match main model.

        Args:
            engine_config: Already built EngineConfig
            model_config: Main ModelConfig (used for max_seq_len alignment)
            model_args: ModelArgs containing model configuration (used for tokenizer_path, act_type, etc.)

        Returns:
            ModelConfig instance for propose model, or None if not needed
        """
        sp_config = engine_config.sp_config
        if not sp_config.type or sp_config.type == SpeculativeType.NONE:
            return None

        if not sp_config.checkpoint_path:
            return None

        # Current SP engine only supports MTP and EAGLE
        if sp_config.type not in [
            SpeculativeType.MTP,
            SpeculativeType.EAGLE,
            SpeculativeType.DSPARK,
        ]:
            logging.error(
                "Speculative engine only supports MTP, EAGLE and DSPARK, but got %s",
                sp_config.type.name,
            )
            raise ValueError(
                "Speculative engine only supports MTP, EAGLE and DSPARK, but got %s"
                % sp_config.type.name
            )

        # Create ModelArgs for propose model (reuse main model args, but override ckpt_path)
        propose_model_args = ModelArgs()
        propose_model_args.ckpt_path = sp_config.checkpoint_path
        propose_model_args.tokenizer_path = model_args.tokenizer_path
        propose_model_args.model_type = sp_config.model_type
        propose_model_args.act_type = model_args.act_type
        propose_model_args.mla_ops_type = model_args.mla_ops_type
        propose_model_args.enable_fp32_lm_head = model_args.enable_fp32_lm_head

        # Create propose ModelConfig using _create_config
        propose_model_cls = ModelFactory.get_model_cls(sp_config.model_type)
        propose_model_config = propose_model_cls._create_config(
            sp_config.checkpoint_path
        )
        # Ensure max_seq_len matches main model
        propose_model_config.max_seq_len = model_config.max_seq_len
        propose_model_config.quantization = sp_config.quantization

        logging.info(
            f"load propose model from tokenizer_path: {propose_model_config.tokenizer_path}, "
            f"ckpt_path: {propose_model_config.ckpt_path}, quantization: {propose_model_config.quantization}"
        )

        # Build propose model config (no finalize_scheduler_config for propose model)
        build_model_config(
            model_config=propose_model_config,
            model_args=propose_model_args,
            kv_cache_config=engine_config.kv_cache_config,
            profiling_debug_logging_config=engine_config.profiling_debug_logging_config,
            embedding_config=None,  # Propose model doesn't need embedding_config
            apply_layer_override=False,
        )

        if sp_config.type == SpeculativeType.DSPARK:
            ModelFactory._setup_dspark_configs(
                sp_config, model_config, propose_model_config
            )

        return propose_model_config

    @staticmethod
    def _setup_dspark_configs(
        sp_config, model_config: ModelConfig, propose_model_config: ModelConfig
    ) -> None:
        """Validate DSpARK proposal/verification and wire target aux-state capture.

        DeepSeek-V4 DSpARK uses a draft query block of exactly ``gamma`` rows
        (one anchor plus ``gamma - 1`` noise tokens). Dense target verification
        computes ``gamma + 1`` rows; packed verification uses its selected prefix
        plus the anchor. ``gen_num_per_cycle`` remains the fixed proposal width.
        """
        required = {
            "dspark_noise_token_id": propose_model_config.dspark_noise_token_id,
            "dspark_target_layer_ids": propose_model_config.dspark_target_layer_ids,
            "dspark_markov_rank": propose_model_config.dspark_markov_rank,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                "sp_type dspark requires draft checkpoint metadata: "
                + ", ".join(missing)
            )

        gamma = int(sp_config.gen_num_per_cycle)
        if gamma <= 0:
            raise ValueError(
                f"dspark requires a positive gen_num_per_cycle, got {gamma}"
            )

        try:
            confidence_mode = sp_config.sp_dspark_confidence_mode
        except AttributeError:
            confidence_mode = "off"
        if confidence_mode not in ("off", "observe", "bounded"):
            raise ValueError(f"invalid DSpark confidence mode: {confidence_mode}")
        try:
            verify_mode = sp_config.sp_dspark_verify_mode
        except AttributeError:
            verify_mode = "dense"
        if verify_mode not in ("dense", "packed"):
            raise ValueError(f"invalid DSpark verify mode: {verify_mode}")
        try:
            verify_budget_mode = sp_config.sp_dspark_verify_budget_mode
        except AttributeError:
            verify_budget_mode = "fixed"
        if verify_budget_mode not in ("fixed", "adaptive"):
            raise ValueError(f"invalid DSpark verify budget mode: {verify_budget_mode}")
        try:
            sample_from_anchor = propose_model_config.dspark_sample_from_anchor
        except AttributeError:
            sample_from_anchor = True
        confidence_enabled = confidence_mode != "off"
        glm_draft = getattr(propose_model_config, "glm53_dspark_config", None)
        if confidence_enabled:
            try:
                v41_pair = (
                    model_config.is_deepseek_v41
                    and propose_model_config.is_deepseek_v41
                )
            except AttributeError:
                v41_pair = False
            glm_pair = (
                getattr(model_config, "model_type", None) == "glm_5"
                and propose_model_config.model_type == "glm_53_dspark"
                and glm_draft is not None
            )
            if not (v41_pair or glm_pair):
                raise ValueError(
                    "DSpark confidence requires a DeepSeek V4.1 or GLM 5.3 "
                    "target/draft pair"
                )
            if not sample_from_anchor:
                raise ValueError("DSpark confidence requires sampling from anchor")
        try:
            temperature = sp_config.sp_dspark_confidence_temperature
        except AttributeError:
            temperature = 1.0
        confidence_temperature = float(temperature)
        if not math.isfinite(confidence_temperature) or confidence_temperature <= 0:
            raise ValueError(
                "DSpark confidence temperature must be positive and finite"
            )
        try:
            budget = sp_config.sp_dspark_verify_budget
        except AttributeError:
            budget = -1
        verify_budget = float(budget)
        if not math.isfinite(verify_budget) or (
            verify_budget != -1 and not 0 <= verify_budget <= gamma
        ):
            raise ValueError(
                "DSpark verify budget must be finite and either -1 or between 0 and gamma"
            )
        if confidence_mode != "bounded" and verify_budget != -1:
            raise ValueError("DSpark verify budget requires bounded confidence mode")
        if verify_budget_mode == "adaptive" and (
            confidence_mode != "bounded" or verify_mode != "packed" or verify_budget < 0
        ):
            raise ValueError(
                "Adaptive DSpark verification requires bounded confidence mode, "
                "packed verification and an explicit nonnegative cold-start budget"
            )
        if verify_budget_mode == "adaptive" and not verify_budget.is_integer():
            raise ValueError(
                "Adaptive DSpark verification requires an integer cold-start budget"
            )
        if verify_mode == "packed" and (
            confidence_mode != "bounded" or verify_budget < 0
        ):
            raise ValueError(
                "Packed DSpark verification requires bounded confidence mode "
                "and an explicit nonnegative verification budget"
            )
        propose_model_config.dspark_confidence_enabled = confidence_enabled

        if glm_draft is not None:
            if gamma != int(glm_draft["block_size"]):
                raise ValueError(
                    "GLM DSpark gen_num_per_cycle must equal checkpoint block_size"
                )
            if model_config.num_layers != int(glm_draft["target_num_hidden_layers"]):
                raise ValueError("GLM DSpark target layer count differs from training")
            if model_config.hidden_size != propose_model_config.hidden_size:
                raise ValueError("GLM DSpark target and draft hidden sizes must match")

        noise_token_id = int(propose_model_config.dspark_noise_token_id)
        # The noise token is consumed by the draft backbone embedding, not by
        # the reduced Markov output head.  Speculators checkpoints may expose
        # a 20K draft output vocabulary while retaining the target-sized input
        # embedding, so validate in the input-token id space.
        # ModelConfig uses zero when the input vocabulary was not set
        # separately; in that case the embedding spans the model vocabulary.
        configured_input_vocab_size = getattr(
            propose_model_config, "input_vocab_size", 0
        )
        input_vocab_size = int(
            configured_input_vocab_size or propose_model_config.vocab_size
        )
        if noise_token_id < 0 or noise_token_id >= input_vocab_size:
            raise ValueError(
                f"invalid dspark_noise_token_id {noise_token_id} for "
                f"input_vocab_size {input_vocab_size}"
            )

        target_layer_ids = [
            int(layer_id) for layer_id in propose_model_config.dspark_target_layer_ids
        ]
        if not target_layer_ids:
            raise ValueError("dspark_target_layer_ids must not be empty")
        if target_layer_ids != sorted(set(target_layer_ids)):
            raise ValueError(
                "dspark_target_layer_ids must be unique and ordered by target "
                f"layer boundary, got {target_layer_ids}"
            )
        invalid_layer_ids = [
            layer_id
            for layer_id in target_layer_ids
            if layer_id < 0 or layer_id >= model_config.num_layers
        ]
        if invalid_layer_ids:
            raise ValueError(
                f"dspark_target_layer_ids {invalid_layer_ids} are out of range "
                f"for target with {model_config.num_layers} layers"
            )

        markov_rank = int(propose_model_config.dspark_markov_rank)
        if markov_rank <= 0:
            raise ValueError(f"invalid dspark_markov_rank: {markov_rank}")

        sp_config.sp_dspark_mask_token_id = noise_token_id
        sp_config.sp_dspark_sample_from_anchor = bool(sample_from_anchor)
        # Both models carry the capture ids: the target uses them to capture
        # and to size the shared MTP hidden buffer rows; the draft only needs
        # them for the same row-width derivation (it never captures).
        model_config.capture_aux_hidden_layer_ids = target_layer_ids
        propose_model_config.capture_aux_hidden_layer_ids = target_layer_ids
        logging.info(
            "DSpARK fixed-width wiring: gamma=%d, noise_token_id=%d, "
            "target capture layer ids=%s, markov_rank=%d",
            gamma,
            noise_token_id,
            target_layer_ids,
            markov_rank,
        )
