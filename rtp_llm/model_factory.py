import json
import logging
import math
import os
import sys
from typing import Any, Optional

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
    QuantizationConfig,
    RenderConfig,
    VitConfig,
)
from rtp_llm.model_factory_register import _model_factory, ensure_model_registered
from rtp_llm.models_py.speculative.draft_interface import (
    MultimodalShiftMode,
    normalize_draft_input_policy,
    normalize_multimodal_shift_mode,
)
from rtp_llm.ops import (
    ProfilingDebugLoggingConfig,
    SpeculativeType,
    TaskType,
)
from rtp_llm.utils.util import check_with_info
from rtp_llm.utils.warmup import configure_warmup

_LEGACY_SP_TYPE_OVERRIDES = {
    "deepseek-v3-mtp": SpeculativeType.MTP,
    "mixtbstars-mtp": SpeculativeType.MTP,
    "qwen_3_moe-mtp": SpeculativeType.EAGLE3,
}


def _is_mock_object(obj: Any) -> bool:
    if "unittest.mock" in sys.modules:
        mock_mod = sys.modules["unittest.mock"]
        if mock_mod is not None:
            try:
                non_callable_mock = mock_mod.NonCallableMock
            except AttributeError:
                non_callable_mock = None
            if (
                non_callable_mock is not None
                and non_callable_mock in type(obj).__mro__
            ):
                return True
    return type(obj).__module__ == "unittest.mock"


def _is_real_base_model_cls(cls_obj: Any) -> bool:
    if type not in type(cls_obj).__mro__ or _is_mock_object(cls_obj):
        return False
    if "rtp_llm.models.base_model" not in sys.modules:
        return False
    base_mod = sys.modules["rtp_llm.models.base_model"]
    if base_mod is None:
        return False
    try:
        base_cls = base_mod.BaseModel
    except AttributeError:
        return False
    return base_cls is not None and issubclass(cls_obj, base_cls)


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
        if not ensure_model_registered(model_type):
            raise KeyError(f"model type [{model_type}] is not registered")
        model_cls = _model_factory[model_type]
        return model_cls.get_weight_cls()

    @staticmethod
    def get_model_cls(model_type: str):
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
        if _is_real_base_model_cls(model_cls):
            model_cls.configure_runtime_scheduler(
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
            if model_type in _LEGACY_SP_TYPE_OVERRIDES:
                override_sp_type = _LEGACY_SP_TYPE_OVERRIDES[model_type]
                logging.warning(
                    f"create sp model type is {model_type}, so change the sp type to {override_sp_type.name.lower()}"
                )
                engine_config.sp_config.type = override_sp_type
                sp_type = override_sp_type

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
            if _is_real_base_model_cls(model_cls):
                model_cls.configure_runtime_scheduler(
                    propose_model_config,
                    engine_config.runtime_config.fifo_scheduler_config,
                )
            propose_model_config.gen_num_per_cycle = model_config.gen_num_per_cycle

            alias_names = ()
            if target_model is not None:
                alias_names = tuple(
                    model_cls.speculative_weight_alias_names(
                        target_model, propose_model_config
                    )
                )
            if alias_names and target_model.weight is None:
                raise RuntimeError("speculative shared-weight owner is not loaded")

            propose_hw_kernel_config = engine_config.hw_kernel_config
            if _is_real_base_model_cls(model_cls):
                propose_hw_kernel_config = model_cls.prepare_propose_hw_kernel_config(
                    engine_config.sp_config,
                    propose_model_config,
                    propose_hw_kernel_config,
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

        try:
            model_type = model_config.model_type
        except AttributeError:
            model_type = None
        registered_cls = (
            _model_factory[model_type]
            if model_type and model_type in _model_factory
            else None
        )
        if _is_real_base_model_cls(registered_cls):
            registered_cls.reconcile_kv_cache_with_engine_config(
                model_config, engine_config
            )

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
        propose_model_config.quantization = sp_config.quantization

        logging.info(
            f"load propose model from tokenizer_path: {propose_model_config.tokenizer_path}, "
            f"ckpt_path: {propose_model_config.ckpt_path}, quantization: {propose_model_config.quantization}"
        )

        if sp_config.type == SpeculativeType.DSPARK:
            try:
                propose_model_config.eplb_config = model_config.eplb_config
            except AttributeError:
                pass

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

        try:
            configured_shift_mode = sp_config.sp_multimodal_shift_mode
        except AttributeError:
            configured_shift_mode = ""
        if configured_shift_mode:
            sp_config.sp_multimodal_shift_mode = normalize_multimodal_shift_mode(
                configured_shift_mode
            ).value
        else:
            try:
                policy_fn = propose_model_cls.speculative_draft_input_policy
            except AttributeError:
                policy_fn = None
            if callable(policy_fn):
                policy = policy_fn(propose_model_config)
                if policy is not None and not _is_mock_object(policy):
                    sp_config.sp_multimodal_shift_mode = normalize_draft_input_policy(
                        policy
                    ).multimodal_shift_mode.value

        is_multimodal = False
        for cfg in (model_config, propose_model_config):
            try:
                if bool(cfg.mm_model_config.is_multimodal):
                    is_multimodal = True
            except AttributeError:
                pass
        if (
            is_multimodal
            and sp_config.sp_multimodal_shift_mode
            == MultimodalShiftMode.SKIP_MIDDLE_CHUNK_SHIFT.value
        ):
            raise ValueError(
                "multimodal_shift_mode='skip_middle_chunk_shift' is incompatible "
                "with multimodal models"
            )

        handles_spec_runtime = False
        if _is_real_base_model_cls(propose_model_cls):
            try:
                handles_spec_runtime = bool(
                    propose_model_cls._handles_speculative_runtime_config
                )
            except AttributeError:
                handles_spec_runtime = False
            propose_model_cls.configure_speculative_runtime(
                sp_config, model_config, propose_model_config
            )
            propose_model_cls.reconcile_kv_cache_with_engine_config(
                propose_model_config, engine_config
            )

        if not handles_spec_runtime:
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
        """Validate DFlash V1 metadata and wire target hidden capture."""
        from rtp_llm.models.qwen_3_dflash import Qwen3DFlash

        Qwen3DFlash.configure_speculative_runtime(
            sp_config, model_config, propose_model_config
        )
