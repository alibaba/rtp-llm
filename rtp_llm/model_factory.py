import copy
import json
import logging
import math
import os
import sys
from typing import Any, Dict, Optional, Type, Union

CUR_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(str(CUR_PATH), ".."))

from rtp_llm.config.engine_config import EngineConfig, finalize_scheduler_config
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.layer_partition import finalize_pp_partition, is_last_stage
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig, build_model_config
from rtp_llm.config.py_config_modules import (
    EmbeddingConfig,
    GenerateEnvConfig,
    LoraConfig,
    PyEnvConfigs,
    QuantizationConfig,
    RenderConfig,
    VitConfig,
)
from rtp_llm.device.device_type import is_cuda, is_hip
from rtp_llm.model_factory_register import _model_factory, ensure_model_registered
from rtp_llm.ops import (
    DataType,
    KvCacheDataType,
    ProfilingDebugLoggingConfig,
    RoleType,
    SpeculativeType,
    TaskType,
    VitSeparation,
)
from rtp_llm.utils.model_weight import W
from rtp_llm.utils.util import check_with_info
from rtp_llm.utils.warmup import configure_warmup


def _is_prefill_role(role_type: Any) -> bool:
    if role_type is None:
        return False
    if role_type == RoleType.PREFILL:
        return True
    return str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"


def _is_dsv4_family(model_type: Any) -> bool:
    mt = str(model_type or "").strip().lower()
    return mt.startswith("deepseek_v4") or mt.startswith("dsv4")


def _is_target_quant_eligible_for_draft_lm_head(model_config: ModelConfig) -> bool:
    quant_algo = model_config.quant_algo
    if quant_algo is None:
        return False
    return bool(
        quant_algo.isFp8()
        or quant_algo.isFp8PTPC()
        or quant_algo.isW4a8Int4PTPC()
        or quant_algo.isModelOptFP4()
        or quant_algo.isQuarkMXFP4()
    )


class ModelFactory:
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
        configure_warmup(
            engine_config.runtime_config.warm_up,
            engine_config.runtime_config.model_warm_up,
        )
        model_type = model_config.model_type
        model_cls = ModelFactory.get_model_cls(model_type)
        if model_type in ("deepseek_v4", "deepseek_v4_mtp"):
            from rtp_llm.models.deepseek_v4 import configure_ppu_scheduler

            configure_ppu_scheduler(
                model_config, engine_config.runtime_config.fifo_scheduler_config
            )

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
            force_cpu_load_weights=engine_config.load_config.force_cpu_load_weights,
            loader_recycle_handles=engine_config.load_config.loader_recycle_handles,
            moe_pure_tp_preshard=engine_config.load_config.moe_pure_tp_preshard,
            resident_weights_config=engine_config.load_config.resident_weights_config,
        )
        return model

    @staticmethod
    def get_sp_model(
        model_config: ModelConfig,
        propose_model_config: Optional[ModelConfig],
        engine_config: EngineConfig,
        target_model: Optional[Any] = None,
    ) -> Optional[Any]:
        """Get and create ProposeModel from engine_config and propose_model_config.

        This function handles sp_type determination and ProposeModel creation logic.

        Args:
            model_config: Main ModelConfig (for max_seq_len alignment)
            propose_model_config: Optional propose ModelConfig
            engine_config: EngineConfig containing sp_config
            target_model: Optional already-loaded target model, used as the owner
                of any global weights the draft model borrows

        Returns:
            ProposeModel instance or None if no propose model needed
        """
        configure_warmup(
            engine_config.runtime_config.warm_up,
            engine_config.runtime_config.model_warm_up,
        )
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
            or sp_type == SpeculativeType.DFLASH
        ):
            model_type = propose_model_config.model_type
            if model_type == "deepseek-v3-mtp" or model_type == "mixtbstars-mtp":
                logging.warning(
                    f"create sp model type is {model_type}, so change the sp type to mtp"
                )
                engine_config.sp_config.type = SpeculativeType.MTP
                sp_type = SpeculativeType.MTP
            elif model_type == "qwen_3_moe-mtp":
                logging.warning(
                    f"create sp model type is {model_type}, so change the sp type to eagle3"
                )
                engine_config.sp_config.type = SpeculativeType.EAGLE3
                sp_type = SpeculativeType.EAGLE3

            parallelism_config = engine_config.parallelism_config
            if not is_last_stage(
                parallelism_config.pp_rank, parallelism_config.pp_size
            ):
                return None

            load_method = engine_config.load_config.load_method
            if parallelism_config.pp_size > 1:
                # Only the last PP stage loads draft weights, but fastsafetensors
                # requires all WORLD ranks to participate in its collectives.
                # Force SCRATCH here because AUTO may select fastsafetensors.
                load_method = "scratch"

            # Need to create GPT model for propose model
            model_cls = ModelFactory.get_model_cls(propose_model_config.model_type)
            # propose model's max seq len must be equal to score model's max seq len
            propose_model_config.max_seq_len = model_config.max_seq_len
            if propose_model_config.model_type in ("deepseek_v4", "deepseek_v4_mtp"):
                from rtp_llm.models.deepseek_v4 import configure_ppu_scheduler

                configure_ppu_scheduler(
                    propose_model_config,
                    engine_config.runtime_config.fifo_scheduler_config,
                )
            propose_model_config.gen_num_per_cycle = model_config.gen_num_per_cycle

            alias_names = ()
            lm_head_quant_source = None
            if target_model is not None:
                alias_names = tuple(
                    model_cls.speculative_weight_alias_names(
                        target_model, propose_model_config
                    )
                )
            if alias_names and target_model.weight is None:
                raise RuntimeError("speculative shared-weight owner is not loaded")

            if target_model is not None and W.lm_head in alias_names:
                from rtp_llm.models.base_model import BaseModel

                target_lm_head_scale = target_model.weight.get_global_weight_or_none(
                    W.lm_head_s
                )
                if target_lm_head_scale is not None:
                    # Case B: target already quantized its lm_head; share both
                    # W.lm_head and W.lm_head_s with zero extra HBM.
                    if W.lm_head_s not in alias_names:
                        alias_names = alias_names + (W.lm_head_s,)
                elif (
                    propose_model_config.quantize_draft_lm_head
                    and not propose_model_config.enable_fp32_lm_head
                    and not _is_prefill_role(engine_config.parallelism_config.role_type)
                    and is_cuda()
                    and sp_type
                    not in (
                        SpeculativeType.DSPARK,
                        SpeculativeType.DFLASH,
                        SpeculativeType.VANILLA,
                        SpeculativeType.DETERMINISTIC,
                    )
                    and model_cls._create_python_model is not BaseModel._create_python_model
                ):
                    # Case C: target kept BF16 lm_head, while draft will own a
                    # quantized copy seeded from target's in-memory BF16 tensor.
                    alias_names = tuple(
                        name for name in alias_names if name != W.lm_head
                    )
                    lm_head_quant_source = target_model.weight.get_global_weight(
                        W.lm_head
                    )

            propose_hw_kernel_config = engine_config.hw_kernel_config
            if (
                sp_type in (SpeculativeType.DSPARK, SpeculativeType.DFLASH)
                and propose_model_config.model_type
                in ("qwen_3_dspark", "qwen_3_dflash")
                and is_hip()
                and propose_hw_kernel_config.use_swizzleA
            ):
                # The target's FP8 PTPC path benefits from ROCm swizzle, but the
                # Qwen3 DSpark checkpoint is BF16.  hipBLASLt on MI308X has no
                # preshuffled BF16 solution for the draft's 5120x5120 GEMMs.
                # Keep the target config unchanged and give the draft an
                # independent raw-layout config for both loading and dispatch.
                propose_hw_kernel_config = copy.deepcopy(propose_hw_kernel_config)
                propose_hw_kernel_config.use_swizzleA = False
                logging.info(
                    "disable ROCm swizzleA for BF16 Qwen3 block-draft propose model"
                )

            resident_config = engine_config.load_config.resident_weights_config
            gpt_model = model_cls.from_config(
                model_config=propose_model_config,
                parallelism_config=engine_config.parallelism_config,
                hw_kernel_config=propose_hw_kernel_config,
                kv_cache_config=engine_config.kv_cache_config,
                fmha_config=engine_config.fmha_config,
                moe_config=engine_config.moe_config,
                load_method=load_method,
                max_generate_batch_size=engine_config.runtime_config.max_generate_batch_size,
                vit_config=None,  # Propose model doesn't need vit_config
                merge_lora=False,  # Propose model doesn't need merge_lora
                force_cpu_load_weights=engine_config.load_config.force_cpu_load_weights,
                loader_recycle_handles=engine_config.load_config.loader_recycle_handles,
                moe_pure_tp_preshard=engine_config.load_config.moe_pure_tp_preshard,
                resident_weights_config=resident_config.with_role("draft"),
                weight_alias_owner=target_model if alias_names else None,
                weight_alias_names=alias_names,
                lm_head_quant_source=lm_head_quant_source,
            )
            aliased_local_bytes = 0
            for name in alias_names:
                owner_tensor = target_model.weight.get_global_weight(name)
                alias_tensor = gpt_model.weight.get_global_weight(name)
                if (
                    alias_tensor is not owner_tensor
                    or alias_tensor.data_ptr() != owner_tensor.data_ptr()
                ):
                    raise RuntimeError(
                        f"speculative global weight alias {name!r} did not preserve storage identity"
                    )
                aliased_local_bytes += (
                    owner_tensor.numel() * owner_tensor.element_size()
                )
            if alias_names:
                logging.info(
                    "speculative model aliases owner weights: %s; local HBM not duplicated: %.3f GiB",
                    alias_names,
                    aliased_local_bytes / (1024**3),
                )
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
            mm_process_engine: Optional MMProcessEngine instance for multimodal processing in EmbeddingCppEngine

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
        if model_config.task_type == TaskType.LANGUAGE_MODEL:
            engine_config.grammar_config.tokenizer_info_json = (
                model.build_grammar_tokenizer_info()
            )

        model_type = model_config.model_type
        if model_type == "fake_model":
            logging.info("create fake_model")

        logging.info(f"create model finish")

        # Create propose model if provided
        propose_model = ModelFactory.get_sp_model(
            model_config=model_config,
            propose_model_config=propose_model_config,
            engine_config=engine_config,
            target_model=model,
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
        vit_config: Optional[VitConfig] = None,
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
            vit_config=vit_config,
        )
        model_cls._apply_kv_cache_config(model_config, kv_cache_config)
        model_cls._post_build_model_config(model_config)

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

        if _is_dsv4_family(model_config.model_type) and model_config.quantize_lm_head_fp8:
            raise ValueError(
                "--quantize_lm_head_fp8 is not supported for deepseek_v4/deepseek_v41 "
                "models (V4Transformer requires FP32/BF16 lm_head); disable --quantize_lm_head_fp8"
            )

        logging.info("model_config: %s", model_config.to_string())

        return model_config

    @staticmethod
    def update_engine_config_from_model_config(
        engine_config: EngineConfig,
        model_config: ModelConfig,
    ) -> None:
        """Resolve model-dependent engine settings.

        PP partitioning and scheduler limits must use the final model configuration.

        Args:
            engine_config: EngineConfig to update
            model_config: ModelConfig containing model information
        """
        finalize_pp_partition(engine_config.parallelism_config, model_config.num_layers)

        # Finalize scheduler config based on ModelConfig (only once, for main model)
        finalize_scheduler_config(
            fifo_scheduler_config=engine_config.runtime_config.fifo_scheduler_config,
            max_seq_len=model_config.max_seq_len,
            role_type=engine_config.pd_sep_config.role_type,
            use_batch_decode_scheduler=engine_config.runtime_config.use_batch_decode_scheduler,
            seq_size_per_block=model_config.attn_config.tokens_per_block,
        )
        scheduler_config = engine_config.runtime_config.fifo_scheduler_config
        # Generic MoE executors allocate their fixed-capacity communication
        # buffers while the Python model is constructed. Preserve the finalized
        # scheduler prefill bound on the model config so those buffers cover a
        # full admitted context batch, not just one maximum-length request.
        model_config.moe_prefill_max_tokens_per_rank = min(
            int(scheduler_config.max_context_batch_size)
            * int(model_config.max_seq_len),
            int(scheduler_config.max_batch_tokens_size),
        )

        # Set model_name to engine_config.runtime_config.model_name (for backward compatibility)
        engine_config.runtime_config.model_name = model_config.model_name

    @staticmethod
    def create_propose_model_config(
        engine_config: EngineConfig,
        model_config: ModelConfig,
        model_args: ModelArgs,
    ) -> Optional[ModelConfig]:
        """Create draft ModelConfig aligned with the main model.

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

        # Current learned-draft SP engine supports MTP, EAGLE, DSpARK and DFlash.
        if sp_config.type not in [
            SpeculativeType.MTP,
            SpeculativeType.EAGLE,
            SpeculativeType.DSPARK,
            SpeculativeType.DFLASH,
        ]:
            logging.error(
                "Speculative engine only supports MTP, EAGLE, DSpARK and DFlash, but got %s",
                sp_config.type.name,
            )
            raise ValueError(
                "Speculative engine only supports MTP, EAGLE, DSpARK and DFlash, but got %s"
                % sp_config.type.name
            )

        # Create ModelArgs for propose model (reuse main model args, but override ckpt_path)
        propose_model_args = ModelArgs()
        propose_model_args.ckpt_path = sp_config.checkpoint_path
        propose_model_args.tokenizer_path = model_args.tokenizer_path
        propose_model_args.model_type = sp_config.model_type
        propose_model_args.act_type = model_args.act_type
        propose_model_args.enable_fp32_lm_head = model_args.enable_fp32_lm_head

        # Create propose ModelConfig using _create_config
        propose_model_cls = ModelFactory.get_model_cls(sp_config.model_type)
        propose_model_config = propose_model_cls._create_config(
            sp_config.checkpoint_path
        )
        # Drafts share the target's PP topology but must load all their own layers.
        # is_mtp marks this role for MTP, EAGLE and DSpARK.
        propose_model_config.is_mtp = True
        # Ensure max_seq_len matches main model
        propose_model_config.max_seq_len = model_config.max_seq_len
        tp_size = engine_config.parallelism_config.tp_size
        propose_model_config.quantization = (
            ModelFactory._resolve_propose_model_quantization(
                sp_config=sp_config,
                model_config=model_config,
                model_args=propose_model_args,
                propose_model_config=propose_model_config,
                tp_size=tp_size,
            )
        )

        logging.info(
            f"load propose model from tokenizer_path: {propose_model_config.tokenizer_path}, "
            f"ckpt_path: {propose_model_config.ckpt_path}, quantization: {propose_model_config.quantization}"
        )

        if sp_config.type == SpeculativeType.DSPARK:
            propose_model_config.eplb_config = model_config.eplb_config

        # Build propose model config (no finalize_scheduler_config for propose model)
        build_model_config(
            model_config=propose_model_config,
            model_args=propose_model_args,
            kv_cache_config=engine_config.kv_cache_config,
            profiling_debug_logging_config=engine_config.profiling_debug_logging_config,
            embedding_config=None,  # Propose model doesn't need embedding_config
        )
        propose_model_cls._apply_kv_cache_config(
            propose_model_config, engine_config.kv_cache_config
        )
        propose_model_cls._post_build_model_config(propose_model_config)

        if model_config.lm_head_replicated:
            propose_model_config.lm_head_replicated = True
        if model_config.embedding_replicated:
            propose_model_config.embedding_replicated = True
        if (
            model_config.shared_expert_replicated
            and propose_model_config.moe_style in (1, 2)
        ):
            propose_model_config.shared_expert_replicated = True

        enable_fp32_lm_head = propose_model_config.enable_fp32_lm_head
        propose_model_config.quantize_draft_lm_head = (
            sp_config.type not in (SpeculativeType.DSPARK, SpeculativeType.DFLASH)
            and not _is_dsv4_family(model_config.model_type)
            and not _is_dsv4_family(propose_model_config.model_type)
            and _is_target_quant_eligible_for_draft_lm_head(model_config)
            and not enable_fp32_lm_head
        )

        if sp_config.type == SpeculativeType.DSPARK:
            ModelFactory._setup_dspark_configs(
                sp_config, model_config, propose_model_config
            )
        elif sp_config.type == SpeculativeType.DFLASH:
            ModelFactory._setup_dflash_configs(
                sp_config, model_config, propose_model_config
            )

        return propose_model_config

    @staticmethod
    def _can_auto_fp8_per_block_draft(
        sp_config: Any, model_config: ModelConfig, model_args: ModelArgs, propose_model_config: ModelConfig, tp_size: int
    ) -> bool:
        if sp_config.model_type != "qwen35_dense_mtp":
            return False
        tq = (model_config.quantization or "").strip().upper() or (
            (model_config.quant_config.get_method() or "").strip().upper() if model_config.quant_config is not None else ""
        )
        if tq not in ("FP8_PER_BLOCK", "MODELOPT_FP4", "W4A8_MXFP4"):
            return False
        av = model_args.act_type
        if av is not None and av != DataType.TYPE_BF16 and str(av).strip().lower() not in ("", "auto", "bf16", "bfloat16"):
            return False
        if model_config.data_type is not None and model_config.data_type != DataType.TYPE_BF16:
            return False
        ckpt_path = propose_model_config.ckpt_path or sp_config.checkpoint_path
        if ckpt_path and os.path.isdir(ckpt_path):
            cfg_file = os.path.join(ckpt_path, "config.json")
            if os.path.isfile(cfg_file):
                try:
                    with open(cfg_file, "r", encoding="utf-8") as f:
                        raw_cfg = json.load(f)
                    qcfg = raw_cfg["quantization_config"] if "quantization_config" in raw_cfg else None
                    if qcfg is not None:
                        if type(qcfg) is dict:
                            if "ignore" in qcfg and qcfg["ignore"]:
                                pats = qcfg["ignore"]
                            elif "modules_to_not_convert" in qcfg and qcfg["modules_to_not_convert"]:
                                pats = qcfg["modules_to_not_convert"]
                            else:
                                pats = []
                        else:
                            pats = []
                        if not (type(pats) is list and any(str(p).strip().lower() in ("mtp", "mtp.*", "mtp*", "*mtp*", "model.mtp", "model.mtp.*") for p in pats)):
                            return False
                    raw_dt = str(raw_cfg["torch_dtype"] if "torch_dtype" in raw_cfg else "").strip().lower()
                    if (model_args.act_type or "").strip().lower() in ("", "auto") and raw_dt not in ("", "bfloat16", "bf16"):
                        return False
                except (OSError, ValueError):
                    return False
        hs, inter, ac = propose_model_config.hidden_size or 0, propose_model_config.inter_size or 0, propose_model_config.attn_config
        tp = max(int(tp_size or 1), 1)
        dims = (hs, ((ac.head_num or 0) * (ac.size_per_head or 0)) // tp, ((ac.kv_head_num or 0) * (ac.size_per_head or 0)) // tp, inter // tp)
        if any(d <= 0 or d % 128 != 0 for d in dims):
            return False
        import torch

        if is_hip() or not torch.cuda.is_available():
            return False
        try:
            from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used

            return bool(is_deep_gemm_e8m0_used())
        except Exception:
            return False

    @staticmethod
    def _resolve_propose_model_quantization(
        sp_config: Any,
        model_config: ModelConfig,
        model_args: ModelArgs,
        propose_model_config: ModelConfig,
        tp_size: int,
    ) -> Optional[str]:
        raw_quant = sp_config.quantization
        if raw_quant:
            normalized = str(raw_quant).strip()
            if normalized.lower() in ("bf16", "none", "off", "disabled"):
                return ""
            return normalized
        if ModelFactory._can_auto_fp8_per_block_draft(
            sp_config=sp_config,
            model_config=model_config,
            model_args=model_args,
            propose_model_config=propose_model_config,
            tp_size=tp_size,
        ):
            logging.info(
                "Auto-enabled FP8_PER_BLOCK draft quantization for model_type=%s (target_quant=%s)",
                sp_config.model_type,
                model_config.quantization,
            )
            return "FP8_PER_BLOCK"
        return raw_quant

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
        if confidence_enabled:
            try:
                v41_pair = (
                    model_config.is_deepseek_v41
                    and propose_model_config.is_deepseek_v41
                )
            except AttributeError:
                v41_pair = False
            if not v41_pair:
                raise ValueError(
                    "DSpark confidence is supported only for DeepSeek V4.1"
                )
            if not sample_from_anchor:
                raise ValueError(
                    "DeepSeek V4.1 confidence requires sampling from anchor"
                )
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
        verify_budget = int(budget)
        if verify_budget < -1 or verify_budget > gamma:
            raise ValueError("DSpark verify budget must be -1 or between 0 and gamma")
        if confidence_mode != "bounded" and verify_budget != -1:
            raise ValueError("DSpark verify budget requires bounded confidence mode")
        if verify_budget_mode == "adaptive" and (
            confidence_mode != "bounded" or verify_mode != "packed" or verify_budget < 0
        ):
            raise ValueError(
                "Adaptive DSpark verification requires bounded confidence mode, "
                "packed verification and an explicit nonnegative cold-start budget"
            )
        if verify_mode == "packed" and (
            confidence_mode != "bounded" or verify_budget < 0
        ):
            raise ValueError(
                "Packed DSpark verification requires bounded confidence mode "
                "and an explicit nonnegative verification budget"
            )
        propose_model_config.dspark_confidence_enabled = confidence_enabled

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

    @staticmethod
    def _setup_dflash_configs(
        sp_config, model_config: ModelConfig, propose_model_config: ModelConfig
    ) -> None:
        """Validate DFlash V1 metadata and wire target hidden capture.

        DFlash uses the existing fixed-block ABI during the initial rollout,
        but has independent checkpoint metadata and no Markov state.
        """
        gamma = int(sp_config.gen_num_per_cycle)
        if gamma not in tuple(range(1, 8)) + (15,):
            raise ValueError(
                "DFlash V1 supports proposal gamma=1..7 or native gamma=15 "
                f"(query width gamma+1), got {gamma}"
            )
        noise_token_id = getattr(propose_model_config, "dflash_mask_token_id", None)
        layer_ids = getattr(propose_model_config, "dflash_target_layer_ids", None)
        layer_types = getattr(propose_model_config, "dflash_layer_types", None)
        window = getattr(propose_model_config, "dflash_sliding_window", None)
        native_block_size = getattr(
            propose_model_config, "dflash_native_block_size", None
        )
        if noise_token_id is None or layer_ids is None or layer_types is None:
            raise ValueError(
                "sp_type dflash requires mask token, target layer ids, and layer types"
            )
        input_vocab = int(
            getattr(propose_model_config, "input_vocab_size", 0)
            or propose_model_config.vocab_size
        )
        noise_token_id = int(noise_token_id)
        if noise_token_id < 0 or noise_token_id >= input_vocab:
            raise ValueError(
                f"invalid dflash_mask_token_id {noise_token_id} for input_vocab_size {input_vocab}"
            )
        layer_ids = [int(layer_id) for layer_id in layer_ids]
        if not layer_ids or layer_ids != sorted(set(layer_ids)):
            raise ValueError("dflash target layer ids must be unique and ordered")
        if any(layer_id < 0 or layer_id >= model_config.num_layers for layer_id in layer_ids):
            raise ValueError(
                f"dflash target layer ids {layer_ids} are invalid for target layers={model_config.num_layers}"
            )
        layer_types = [str(layer_type) for layer_type in layer_types]
        if len(layer_types) != propose_model_config.num_layers:
            raise ValueError(
                "dflash layer_types count must equal draft num_layers: "
                f"{len(layer_types)} != {propose_model_config.num_layers}"
            )
        if any(layer_type not in ("sliding_attention", "full_attention") for layer_type in layer_types):
            raise ValueError(f"unsupported dflash layer types: {layer_types}")
        if "sliding_attention" in layer_types and (window is None or int(window) <= 0):
            raise ValueError("dflash sliding_attention requires a positive sliding_window")
        if native_block_size is None:
            raise ValueError(
                "sp_type dflash requires checkpoint dflash_native_block_size "
                "metadata"
            )
        if native_block_size != 16:
            raise ValueError(
                "DFlash V1 requires checkpoint native block_size=16, got "
                f"{native_block_size}"
            )
        if int(propose_model_config.hidden_size) != int(model_config.hidden_size):
            raise ValueError(
                "dflash target/draft hidden sizes must match for shared target features: "
                f"{model_config.hidden_size} != {propose_model_config.hidden_size}"
            )
        if int(propose_model_config.vocab_size) != int(model_config.vocab_size):
            raise ValueError(
                "dflash requires the target full vocabulary for the shared lm head: "
                f"{propose_model_config.vocab_size} != {model_config.vocab_size}"
            )
        target_input_vocab = int(
            getattr(model_config, "input_vocab_size", 0) or model_config.vocab_size
        )
        if input_vocab != target_input_vocab:
            raise ValueError(
                "dflash requires input_vocab_size to match the target shared embedding: "
                f"{input_vocab} != {target_input_vocab}"
            )
        config_dtype = str(getattr(propose_model_config, "config_dtype", None) or "").lower()
        effective_dtype = getattr(propose_model_config, "data_type", None)
        # The effective dtype is resolved by init_precision_config from
        # --act_type or the checkpoint dtype, so a checkpoint json without an
        # explicit dtype/torch_dtype is fine as long as the effective dtype is
        # BF16; only an explicitly declared non-BF16 dtype is a hard error.
        if effective_dtype != DataType.TYPE_BF16 or config_dtype not in (
            "",
            "none",
            "bfloat16",
            "bf16",
        ):
            raise ValueError(
                "DFlash V1 supports BF16 draft weights and activations only, got "
                f"config_dtype={config_dtype!r}, data_type={effective_dtype!r}"
            )
        if getattr(propose_model_config, "quantization", None) not in (None, "", "none"):
            raise ValueError("DFlash V1 does not support quantized draft weights")
        if getattr(propose_model_config, "quant_config", None) is not None:
            raise ValueError("DFlash V1 does not support a draft quant_config")
        quant_algo = getattr(propose_model_config, "quant_algo", None)
        if quant_algo is not None and quant_algo.isQuant():
            raise ValueError("DFlash V1 does not support a quantized draft quant_algo")
        if not bool(getattr(propose_model_config, "qk_norm", False)):
            raise ValueError("DFlash V1 requires Qwen3 Q/K RMSNorm and RoPE")
        # The draft reuses the target's full-attention cache pool through
        # CacheConfig::mergeMTPModule's default-group alias, which requires a
        # byte-identical target group (dtype, KV geometry, block token span).
        # DFlash writer/attention kernels are BF16-only, so an FP8 target
        # cache can never back the draft, and a geometry/span mismatch would
        # likewise leave mergeMTPModule without a compatible target group.
        # Both cases otherwise only fail deep inside engine construction
        # (RTP_LLM_FAIL in CacheConfig::mergeMTPModule); fail here instead
        # with an actionable message.
        if model_config.attn_config.kv_cache_dtype != KvCacheDataType.BASE:
            raise ValueError(
                "DFlash V1 requires the target KV cache dtype to be BASE (BF16); "
                f"got {model_config.attn_config.kv_cache_dtype}. FP8_KV_CACHE on "
                "the target cannot back a BF16-only DFlash draft"
            )
        for geometry_field in ("kv_head_num", "size_per_head"):
            draft_value = int(
                getattr(propose_model_config.attn_config, geometry_field)
            )
            target_value = int(getattr(model_config.attn_config, geometry_field))
            if draft_value != target_value:
                raise ValueError(
                    f"DFlash draft/target attention geometry mismatch on "
                    f"{geometry_field}: draft={draft_value}, target={target_value}; "
                    "the draft's default cache group must alias a byte-identical "
                    "target group"
                )
        draft_tokens_per_block = int(
            getattr(propose_model_config.attn_config, "tokens_per_block", 0) or 0
        )
        target_tokens_per_block = int(
            getattr(model_config.attn_config, "tokens_per_block", 0) or 0
        )
        if (
            draft_tokens_per_block > 0
            and target_tokens_per_block > 0
            and draft_tokens_per_block != target_tokens_per_block
        ):
            raise ValueError(
                "DFlash draft/target tokens_per_block mismatch: "
                f"draft={draft_tokens_per_block}, target={target_tokens_per_block}; "
                "the draft's default cache group must alias a byte-identical "
                "target group"
            )
        # The draft has its own cache allocation.  Never inherit the target's
        # FP8 cache request into the BF16-only DFlash writer/attention kernels.
        propose_model_config.attn_config.kv_cache_dtype = KvCacheDataType.BASE

        # Reuse the current fixed block input fields until the C++ ABI grows
        # DFlash-specific names.  This is geometry only, never a claim that
        # DFlash has DSpARK's Markov sampler.
        sp_config.sp_dspark_mask_token_id = noise_token_id
        sp_config.sp_dspark_sample_from_anchor = False
        model_config.capture_aux_hidden_layer_ids = layer_ids
        propose_model_config.capture_aux_hidden_layer_ids = layer_ids
        logging.info(
            "DFlash fixed-block wiring: gamma=%d, mask_token_id=%d, "
            "target capture layer ids=%s, layer_types=%s",
            gamma,
            noise_token_id,
            layer_ids,
            layer_types,
        )
