import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rtp_llm.config.layer_partition import local_layer_range
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.py_config_modules import ResidentWeightsConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models.base_model import BaseModel
from rtp_llm.ops import RoleType, SpeculativeType, TaskType
from rtp_llm.utils.model_weight import WeightStyle


def make_engine_config(sp_type, pp_size, pp_rank):
    return SimpleNamespace(
        parallelism_config=SimpleNamespace(
            pp_size=pp_size,
            pp_rank=pp_rank,
            tp_size=2,
            tp_rank=1,
            dp_size=1,
            dp_rank=0,
            pp_stage_layer_counts=[2, 3, 2] if pp_size > 1 else [],
        ),
        sp_config=SimpleNamespace(type=sp_type, gen_num_per_cycle=2),
        runtime_config=SimpleNamespace(
            warm_up=False,
            model_warm_up=False,
            max_generate_batch_size=8,
            use_batch_decode_scheduler=False,
        ),
        load_config=SimpleNamespace(
            load_method="auto",
            loader_recycle_handles=False,
            moe_pure_tp_preshard=False,
            force_cpu_load_weights=False,
            resident_weights_config=ResidentWeightsConfig(),
        ),
        pd_sep_config=SimpleNamespace(role_type=RoleType.PDFUSION),
        hw_kernel_config=MagicMock(),
        kv_cache_config=MagicMock(),
        fmha_config=MagicMock(),
        moe_config=MagicMock(),
        profiling_debug_logging_config=MagicMock(),
    )


class DraftModelLoadingTest(unittest.TestCase):
    def test_engine_config_finalizes_partition_from_completed_model_config(self):
        for pp_size, counts, expected in (
            (3, [], [3, 2, 2]),
            (3, [2, 3, 2], [2, 3, 2]),
            (1, [], []),
            (1, [2, 5], [2, 5]),
        ):
            with self.subTest(pp_size=pp_size, counts=counts):
                engine = make_engine_config(SpeculativeType.MTP, pp_size, 0)
                engine.parallelism_config.pp_stage_layer_counts = counts
                engine.runtime_config.fifo_scheduler_config = SimpleNamespace(
                    max_context_batch_size=1,
                    max_batch_tokens_size=0,
                    prefill_chunk_size=0,
                )
                model = SimpleNamespace(
                    num_layers=12,
                    max_seq_len=128,
                    model_name="target",
                    attn_config=SimpleNamespace(tokens_per_block=16),
                    to_string=lambda: "target",
                )
                model_cls = MagicMock(__name__="TestTarget")
                model_cls._create_config.return_value = model

                def apply_overrides(**kwargs):
                    kwargs["model_config"].num_layers = 9

                def post_build_model_config(config):
                    config.num_layers = 7

                model_cls._post_build_model_config.side_effect = post_build_model_config
                with patch.object(
                    ModelFactory, "get_model_cls", return_value=model_cls
                ), patch(
                    "rtp_llm.model_factory.build_model_config",
                    side_effect=apply_overrides,
                ):
                    result = ModelFactory.create_model_config(
                        model_args=SimpleNamespace(
                            model_type="test_target", ckpt_path="target"
                        ),
                        lora_config=SimpleNamespace(lora_info=""),
                        kv_cache_config=engine.kv_cache_config,
                        profiling_debug_logging_config=MagicMock(),
                    )
                self.assertIs(result, model)
                self.assertEqual(model.num_layers, 7)
                self.assertEqual(
                    engine.parallelism_config.pp_stage_layer_counts, counts
                )
                ModelFactory.update_engine_config_from_model_config(engine, model)
                self.assertEqual(
                    engine.parallelism_config.pp_stage_layer_counts, expected
                )

    def test_factory_sets_draft_role_before_building_config(self):
        for sp_type in (
            SpeculativeType.MTP,
            SpeculativeType.EAGLE,
            SpeculativeType.DSPARK,
        ):
            with self.subTest(sp_type=sp_type):
                engine = make_engine_config(sp_type, 3, 2)
                engine.sp_config.checkpoint_path = "draft"
                engine.sp_config.model_type = "test_draft"
                engine.sp_config.quantization = None
                engine.profiling_debug_logging_config = MagicMock()
                draft = SimpleNamespace(
                    num_layers=2,
                    is_mtp=False,
                    ckpt_path="draft",
                    tokenizer_path="",
                )
                model_cls = MagicMock()
                model_cls._create_config.return_value = draft

                def check_draft_role(model_config, *_args, **_kwargs):
                    self.assertTrue(model_config.is_mtp)
                    self.assertEqual(
                        local_layer_range(model_config, engine.parallelism_config),
                        range(2),
                    )

                model_cls._apply_kv_cache_config.side_effect = check_draft_role
                model_cls._post_build_model_config.side_effect = check_draft_role
                target_config = SimpleNamespace(
                    num_layers=7, max_seq_len=128, eplb_config=SimpleNamespace()
                )
                with patch.object(
                    ModelFactory, "get_model_cls", return_value=model_cls
                ), patch(
                    "rtp_llm.model_factory.build_model_config",
                    side_effect=check_draft_role,
                ) as build_config, patch.object(
                    ModelFactory, "_setup_dspark_configs"
                ):
                    result = ModelFactory.create_propose_model_config(
                        engine,
                        target_config,
                        ModelArgs(),
                    )

                self.assertIs(result, draft)
                if sp_type == SpeculativeType.DSPARK:
                    self.assertIs(result.eplb_config, target_config.eplb_config)
                check_draft_role(result)
                build_config.assert_called_once()
                model_cls._apply_kv_cache_config.assert_called_once()
                model_cls._post_build_model_config.assert_called_once()
                self.assertEqual(
                    engine.parallelism_config.pp_stage_layer_counts, [2, 3, 2]
                )
                self.assertEqual(
                    (
                        engine.parallelism_config.pp_size,
                        engine.parallelism_config.pp_rank,
                    ),
                    (3, 2),
                )

    def test_draft_loading_by_pipeline_stage(self):
        for sp_type in (
            SpeculativeType.MTP,
            SpeculativeType.EAGLE,
            SpeculativeType.DSPARK,
        ):
            for pp_size, pp_rank, load_method, expected_method, verify in (
                (1, 0, "auto", "auto", False),
                (1, 0, "fastsafetensors", "fastsafetensors", False),
                (1, 0, "scratch", "scratch", False),
                (3, 0, "fastsafetensors", None, False),
                (3, 1, "fastsafetensors", None, False),
                (3, 2, "auto", "scratch", False),
                (3, 2, "fastsafetensors", "scratch", False),
                (3, 2, "scratch", "scratch", False),
                (1, 0, "auto", "auto", True),
                (3, 1, "auto", None, True),
                (3, 2, "auto", "scratch", True),
            ):
                with self.subTest(
                    sp_type=sp_type,
                    pp_size=pp_size,
                    pp_rank=pp_rank,
                    load_method=load_method,
                    verify=verify,
                ):
                    engine_config = make_engine_config(sp_type, pp_size, pp_rank)
                    engine_config.load_config.resident_weights_config = (
                        ResidentWeightsConfig(
                            mode="dev" if verify else "none", verify=verify
                        )
                    )
                    engine_config.load_config.load_method = load_method
                    target_config = SimpleNamespace(
                        max_seq_len=128,
                        gen_num_per_cycle=2,
                        eplb_config=SimpleNamespace(),
                    )
                    draft_config = SimpleNamespace(
                        model_type="test_draft", num_layers=2, is_mtp=True
                    )
                    model_cls = MagicMock()
                    with patch.object(
                        ModelFactory, "get_model_cls", return_value=model_cls
                    ), patch("rtp_llm.model_factory.configure_warmup"):
                        propose = ModelFactory.get_sp_model(
                            target_config,
                            draft_config,
                            engine_config,
                        )
                    self.assertEqual(engine_config.sp_config.type, sp_type)
                    self.assertEqual(engine_config.sp_config.gen_num_per_cycle, 2)
                    self.assertEqual(engine_config.load_config.load_method, load_method)
                    if expected_method is None:
                        self.assertIsNone(propose)
                        model_cls.from_config.assert_not_called()
                        continue
                    model_cls.from_config.assert_called_once()
                    self.assertIs(propose.model, model_cls.from_config.return_value)
                    self.assertEqual(propose.sp_type, sp_type)
                    self.assertEqual(propose.gen_num_per_circle, 2)
                    args = model_cls.from_config.call_args.kwargs
                    self.assertEqual(args["resident_weights_config"].verify, verify)
                    self.assertEqual(args["load_method"], expected_method)
                    self.assertIs(args["model_config"], draft_config)
                    self.assertEqual(
                        local_layer_range(draft_config, args["parallelism_config"]),
                        range(2),
                    )
                    self.assertEqual(
                        engine_config.parallelism_config.pp_stage_layer_counts,
                        [2, 3, 2] if pp_size > 1 else [],
                    )
                    self.assertIs(
                        args["parallelism_config"], engine_config.parallelism_config
                    )
                    self.assertEqual(
                        (
                            args["parallelism_config"].pp_size,
                            args["parallelism_config"].pp_rank,
                        ),
                        (pp_size, pp_rank),
                    )

    def test_non_last_stage_normalizes_speculative_type(self):
        for model_type, expected in (
            ("deepseek-v3-mtp", SpeculativeType.MTP),
            ("qwen_3_moe-mtp", SpeculativeType.EAGLE3),
        ):
            with self.subTest(model_type=model_type):
                engine_config = make_engine_config(SpeculativeType.EAGLE, 3, 0)
                with patch.object(ModelFactory, "get_model_cls") as factory, patch(
                    "rtp_llm.model_factory.configure_warmup"
                ):
                    propose = ModelFactory.get_sp_model(
                        SimpleNamespace(),
                        SimpleNamespace(model_type=model_type),
                        engine_config,
                    )
                self.assertIsNone(propose)
                factory.assert_not_called()
                self.assertEqual(engine_config.sp_config.type, expected)

    def test_pp_load_requires_support_only_for_partitioned_target(self):
        from rtp_llm.models.qwen3_next.qwen3_next import (
            Qwen3Next,
            Qwen35Dense,
            Qwen35Moe,
        )
        from rtp_llm.models.qwen3_next.qwen3_next_mtp import (
            Qwen3NextMTP,
            Qwen35DenseMTP,
            Qwen35MoeMTP,
        )
        from rtp_llm.models.qwen3_vl import QWen3_VL
        from rtp_llm.models.qwen_3_dspark import Qwen3DSpark
        from rtp_llm.models.qwen_v3 import QwenV3

        for model_cls, supports_pp in (
            (QWen3_VL, False),
            (Qwen3DSpark, False),
            (Qwen3NextMTP, False),
            (Qwen35MoeMTP, False),
            (Qwen35DenseMTP, False),
            (QwenV3, True),
            (Qwen3Next, True),
            (Qwen35Moe, True),
            (Qwen35Dense, True),
        ):
            for pp_size, is_mtp in ((2, False), (2, True), (1, False), (1, True)):
                with self.subTest(
                    model=model_cls.__name__,
                    pp_size=pp_size,
                    is_mtp=is_mtp,
                ):
                    model = object.__new__(model_cls)
                    model.model_config = SimpleNamespace(
                        task_type=TaskType.LANGUAGE_MODEL,
                        num_layers=2,
                        is_mtp=is_mtp,
                    )
                    model.parallelism_config = SimpleNamespace(pp_size=pp_size)
                    model.hw_kernel_config = SimpleNamespace(enable_cuda_graph=False)
                    self.assertEqual(model.support_pp(), supports_pp)
                    # Drafts run in full on the last stage and are not PP-partitioned.
                    reject = pp_size > 1 and not is_mtp and not supports_pp
                    with patch.object(
                        model, "_init_custom_module", return_value=None
                    ), patch.object(
                        model,
                        "create_model_loader",
                        side_effect=RuntimeError("reached loader"),
                    ):
                        expected = (
                            "can't support pipeline parallelism"
                            if reject
                            else "reached loader"
                        )
                        with self.assertRaisesRegex(Exception, expected):
                            model.load()

    def test_dflash_rejects_pp_gt_1_before_weight_loading(self):
        from rtp_llm.models.qwen_3_dflash import Qwen3DFlash

        target_config = SimpleNamespace(
            hidden_size=64,
            vocab_size=128,
            data_type="bf16",
            enable_fp32_lm_head=False,
            normalize_lm_head_weight=True,
            enable_output_vocab_pruning=False,
            output_vocab_ids=None,
        )
        draft_config = SimpleNamespace(**vars(target_config))
        target = SimpleNamespace(
            model_config=target_config,
            parallelism_config=SimpleNamespace(pp_size=1),
        )
        self.assertEqual(
            Qwen3DFlash.speculative_weight_alias_names(target, draft_config),
            ("embedding", "lm_head"),
        )
        pipelined = SimpleNamespace(
            model_config=target_config,
            parallelism_config=SimpleNamespace(pp_size=2),
        )
        # W.embedding only lives on PP stage 0; the last-stage owner cannot
        # serve the alias, so the borrow must fail at config time with an
        # actionable message instead of a bare KeyError during weight loading.
        with self.assertRaisesRegex(ValueError, "pp_size=1 only"):
            Qwen3DFlash.speculative_weight_alias_names(pipelined, draft_config)

    def test_propose_model_delegates_capabilities_and_policy(self):
        from rtp_llm.models.propose_model.propose_model import ProposeModel

        py_model = SimpleNamespace(
            get_speculative_capabilities=lambda: "caps_py",
            get_draft_input_policy=lambda: "policy_py",
        )
        target = SimpleNamespace(py_model=py_model)
        pm = ProposeModel(SpeculativeType.MTP, 2, model=target)
        self.assertIs(pm.py_model, py_model)
        self.assertEqual(pm.get_speculative_capabilities(), "caps_py")
        self.assertEqual(pm.get_draft_input_policy(), "policy_py")

        override = SimpleNamespace(
            py_model=py_model,
            get_speculative_capabilities=lambda: "caps_base",
            get_draft_input_policy=lambda: "policy_base",
        )
        pm_override = ProposeModel(SpeculativeType.MTP, 2, model=override)
        self.assertEqual(pm_override.get_speculative_capabilities(), "caps_base")
        self.assertEqual(pm_override.get_draft_input_policy(), "policy_base")

    def test_create_propose_model_config_eager_shift_mode_validation(self):
        calls = []

        class _DummyDraftModel(BaseModel):
            @classmethod
            def _create_config(cls, ckpt_path):
                del ckpt_path
                return SimpleNamespace(
                    model_type="dummy_draft",
                    max_seq_len=32,
                    tokenizer_path="/tmp/tok",
                    ckpt_path="/tmp/dummy_ckpt",
                )

            @classmethod
            def _apply_kv_cache_config(cls, model_config, kv_cache_config):
                del model_config, kv_cache_config

            @classmethod
            def _post_build_model_config(cls, model_config):
                del model_config

            @classmethod
            def speculative_draft_input_policy(cls, draft_model_config):
                del draft_model_config
                return {
                    "shift_prefill_tokens": False,
                    "shift_prefill_positions": False,
                    "multimodal_shift_mode": "python_hook",
                    "has_prepare_draft_prefill_hook": True,
                }

            @classmethod
            def configure_speculative_runtime(
                cls, sp_config, target_config, draft_config
            ):
                calls.append(("cfg_sp", sp_config.type, draft_config.model_type))

            @classmethod
            def reconcile_kv_cache_with_engine_config(cls, model_config, engine_config):
                calls.append(("reconcile", model_config.model_type))

        engine_config = make_engine_config(SpeculativeType.MTP, 2, 0)
        engine_config.sp_config.model_type = "dummy_draft"
        engine_config.sp_config.checkpoint_path = "/tmp/dummy_ckpt"
        engine_config.sp_config.quantization = ""
        engine_config.kv_cache_config = SimpleNamespace()
        model_config = SimpleNamespace(
            max_seq_len=64,
            moe_prefill_max_tokens_per_rank=64,
        )
        model_args = ModelArgs()
        model_args.tokenizer_path = "/tmp/tok"
        model_args.act_type = "bf16"
        model_args.ckpt_path = "/tmp/ckpt"

        with patch.object(
            ModelFactory, "get_model_cls", return_value=_DummyDraftModel
        ), patch("rtp_llm.model_factory.build_model_config"):
            draft_cfg = ModelFactory.create_propose_model_config(
                engine_config, model_config, model_args
            )
        self.assertEqual(draft_cfg.model_type, "dummy_draft")
        self.assertEqual(
            engine_config.sp_config.sp_multimodal_shift_mode, "python_hook"
        )
        self.assertIn(("cfg_sp", SpeculativeType.MTP, "dummy_draft"), calls)
        self.assertIn(("reconcile", "dummy_draft"), calls)

        # Invalid explicit sp_multimodal_shift_mode fails eagerly.
        engine_config.sp_config.sp_multimodal_shift_mode = "invalid_mode"
        with patch.object(
            ModelFactory, "get_model_cls", return_value=_DummyDraftModel
        ), patch("rtp_llm.model_factory.build_model_config"):
            with self.assertRaises(ValueError):
                ModelFactory.create_propose_model_config(
                    engine_config, model_config, model_args
                )

        # skip_middle_chunk_shift fails eagerly when target model is multimodal.
        engine_config.sp_config.sp_multimodal_shift_mode = "skip_middle_chunk_shift"
        mm_model_config = SimpleNamespace(
            max_seq_len=64,
            moe_prefill_max_tokens_per_rank=64,
            mm_model_config=SimpleNamespace(is_multimodal=True),
        )
        with patch.object(
            ModelFactory, "get_model_cls", return_value=_DummyDraftModel
        ), patch("rtp_llm.model_factory.build_model_config"):
            with self.assertRaises(ValueError):
                ModelFactory.create_propose_model_config(
                    engine_config, mm_model_config, model_args
                )

    def test_m3_factory_delegates_rocm_ppu_and_speculative_runtime_hooks(self):
        from rtp_llm.models.deepseek_v4 import DeepSeekV4, DeepSeekV4Mtp
        from rtp_llm.models.qwen_3_dflash import Qwen3DFlash
        from rtp_llm.models.qwen_3_dspark import Qwen3DSpark
        from rtp_llm.models.qwen_v3_moe import Qwen3MoeEagle3, Qwen3MoeEagle3Weight
        from rtp_llm.models_py.speculative.draft_interface import (
            DraftInputPolicy,
            MultimodalShiftMode,
        )

        # 1. Qwen3DSpark & Qwen3DFlash ROCm swizzleA hook
        hw_cfg = SimpleNamespace(use_swizzleA=True)
        for cls, sp_type in (
            (Qwen3DSpark, SpeculativeType.DSPARK),
            (Qwen3DFlash, SpeculativeType.DFLASH),
        ):
            sp_cfg = SimpleNamespace(type=sp_type)
            with patch(
                f"rtp_llm.models.{cls.__module__.rsplit('.', 1)[-1]}.is_hip",
                return_value=True,
            ):
                rocm_cfg = cls.prepare_propose_hw_kernel_config(
                    sp_cfg, SimpleNamespace(), hw_cfg
                )
            self.assertIsNot(rocm_cfg, hw_cfg)
            self.assertFalse(rocm_cfg.use_swizzleA)
            self.assertTrue(hw_cfg.use_swizzleA)

            with patch(
                f"rtp_llm.models.{cls.__module__.rsplit('.', 1)[-1]}.is_hip",
                return_value=False,
            ):
                cuda_cfg = cls.prepare_propose_hw_kernel_config(
                    sp_cfg, SimpleNamespace(), hw_cfg
                )
            self.assertIs(cuda_cfg, hw_cfg)

        # 2. DeepSeekV4.configure_runtime_scheduler delegates to configure_ppu_scheduler
        cfg_v4 = SimpleNamespace(
            model_type="deepseek_v4_mtp",
            hidden_size=4096,
            num_layers=1,
            max_seq_len=1024,
            moe_prefill_max_tokens_per_rank=256,
        )
        sched = SimpleNamespace(
            prefill_chunk_size=512,
            max_context_batch_size=4,
            max_batch_tokens_size=256,
        )
        with patch("rtp_llm.device.device_type.is_ppu", return_value=True):
            DeepSeekV4Mtp.configure_runtime_scheduler(cfg_v4, sched)
        self.assertEqual(cfg_v4.moe_prefill_max_tokens_per_rank, 512)

        cfg_dspark = SimpleNamespace(
            model_type="deepseek_v4_dspark",
            hidden_size=4096,
            num_layers=1,
            max_seq_len=1024,
            moe_prefill_max_tokens_per_rank=256,
        )
        with patch("rtp_llm.device.device_type.is_ppu", return_value=True):
            DeepSeekV4.configure_runtime_scheduler(cfg_dspark, sched)
        self.assertEqual(cfg_dspark.moe_prefill_max_tokens_per_rank, 256)

        # 3. Qwen3MoeEagle3 policy & optional model.norm.weight
        self.assertEqual(
            Qwen3MoeEagle3.speculative_draft_input_policy(None),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.NONE,
                has_prepare_draft_prefill_hook=False,
            ),
        )
        w_no_norm = Qwen3MoeEagle3Weight.__new__(Qwen3MoeEagle3Weight)
        w_no_norm.prefix = ""
        w_no_norm.model_prefix = "model."
        w_no_norm.bias = False
        w_no_norm.weight_style = WeightStyle.NONE
        w_no_norm._use_qk_norm = True
        w_no_norm._has_final_norm = False
        w_no_norm._process_meta([{}], ["model.layers.0.input_layernorm.weight"])
        self.assertFalse(w_no_norm._has_final_norm)
        w_no_norm._process_meta(
            [{}], ["model.layers.0.input_layernorm.weight", "model.norm.weight"]
        )
        self.assertTrue(w_no_norm._has_final_norm)

        # 4. _handles_speculative_runtime_config skips legacy _setup_dspark_configs fallback
        class _OptInDSparkDraft(BaseModel):
            _handles_speculative_runtime_config = True

            @classmethod
            def _create_config(cls, ckpt_path):
                del ckpt_path
                return SimpleNamespace(
                    model_type="optin_dspark",
                    max_seq_len=32,
                    tokenizer_path="/tmp/tok",
                    ckpt_path="/tmp/optin_ckpt",
                )

            @classmethod
            def _apply_kv_cache_config(cls, model_config, kv_cache_config):
                del model_config, kv_cache_config

            @classmethod
            def _post_build_model_config(cls, model_config):
                del model_config

            @classmethod
            def configure_speculative_runtime(cls, sp_config, target_cfg, draft_cfg):
                draft_cfg.custom_runtime_configured = True

        engine_dspark = make_engine_config(SpeculativeType.DSPARK, 1, 0)
        engine_dspark.sp_config.model_type = "optin_dspark"
        engine_dspark.sp_config.checkpoint_path = "/tmp/optin_ckpt"
        engine_dspark.sp_config.quantization = ""
        engine_dspark.kv_cache_config = SimpleNamespace()
        with patch.object(
            ModelFactory, "get_model_cls", return_value=_OptInDSparkDraft
        ), patch("rtp_llm.model_factory.build_model_config"), patch.object(
            ModelFactory, "_setup_dspark_configs"
        ) as legacy_dspark_setup:
            optin_cfg = ModelFactory.create_propose_model_config(
                engine_dspark,
                SimpleNamespace(num_layers=8, max_seq_len=64),
                ModelArgs(),
            )
        self.assertTrue(optin_cfg.custom_runtime_configured)
        legacy_dspark_setup.assert_not_called()

    def test_speculative_draft_input_policy_propagates_to_sp_config(self):
        from rtp_llm.models.deepseek_v4 import DeepSeekV4Mtp
        from rtp_llm.models.qwen_3_dspark import Qwen3DSpark
        from rtp_llm.models_py.speculative.draft_interface import (
            DraftInputPolicy,
            MultimodalShiftMode,
        )

        for mode in (
            MultimodalShiftMode.SHIFT_AFTER_TARGET,
            MultimodalShiftMode.NONE,
            MultimodalShiftMode.SKIP_MIDDLE_CHUNK_SHIFT,
            MultimodalShiftMode.PYTHON_HOOK,
        ):
            with self.subTest(mode=mode):

                class _PolicyDraft(BaseModel):
                    _handles_speculative_runtime_config = True

                    @classmethod
                    def _create_config(cls, ckpt_path):
                        del ckpt_path
                        return SimpleNamespace(
                            model_type="policy_draft",
                            max_seq_len=32,
                            tokenizer_path="/tmp/tok",
                            ckpt_path="/tmp/policy_ckpt",
                        )

                    @classmethod
                    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
                        del model_config, kv_cache_config

                    @classmethod
                    def _post_build_model_config(cls, model_config):
                        del model_config

                    @classmethod
                    def speculative_draft_input_policy(cls, draft_model_config):
                        del draft_model_config
                        return DraftInputPolicy(
                            shift_prefill_tokens=True,
                            shift_prefill_positions=True,
                            multimodal_shift_mode=mode,
                            has_prepare_draft_prefill_hook=(
                                mode == MultimodalShiftMode.PYTHON_HOOK
                            ),
                        )

                    @classmethod
                    def configure_speculative_runtime(
                        cls, sp_config, target_cfg, draft_cfg
                    ):
                        del sp_config, target_cfg, draft_cfg

                engine = make_engine_config(SpeculativeType.MTP, 2, 0)
                engine.sp_config.model_type = "policy_draft"
                engine.sp_config.checkpoint_path = "/tmp/policy_ckpt"
                engine.sp_config.quantization = ""
                engine.sp_config.sp_multimodal_shift_mode = ""
                with patch.object(
                    ModelFactory, "get_model_cls", return_value=_PolicyDraft
                ), patch("rtp_llm.model_factory.build_model_config"):
                    ModelFactory.create_propose_model_config(
                        engine,
                        SimpleNamespace(num_layers=4, max_seq_len=64),
                        ModelArgs(),
                    )
                self.assertEqual(engine.sp_config.sp_multimodal_shift_mode, mode.value)

        # Explicit sp_multimodal_shift_mode overrides policy fallback.
        class _UnreachedPolicyDraft(BaseModel):
            _handles_speculative_runtime_config = True

            @classmethod
            def _create_config(cls, ckpt_path):
                del ckpt_path
                return SimpleNamespace(
                    model_type="explicit_draft",
                    max_seq_len=32,
                    tokenizer_path="/tmp/tok",
                    ckpt_path="/tmp/explicit_ckpt",
                )

            @classmethod
            def _apply_kv_cache_config(cls, model_config, kv_cache_config):
                del model_config, kv_cache_config

            @classmethod
            def _post_build_model_config(cls, model_config):
                del model_config

            @classmethod
            def speculative_draft_input_policy(cls, draft_model_config):
                raise AssertionError("explicit mode must skip policy fallback")

            @classmethod
            def configure_speculative_runtime(cls, sp_config, target_cfg, draft_cfg):
                del sp_config, target_cfg, draft_cfg

        engine = make_engine_config(SpeculativeType.MTP, 2, 0)
        engine.sp_config.model_type = "explicit_draft"
        engine.sp_config.checkpoint_path = "/tmp/explicit_ckpt"
        engine.sp_config.quantization = ""
        engine.sp_config.sp_multimodal_shift_mode = "shift_after_target"
        with patch.object(
            ModelFactory, "get_model_cls", return_value=_UnreachedPolicyDraft
        ), patch("rtp_llm.model_factory.build_model_config"):
            ModelFactory.create_propose_model_config(
                engine,
                SimpleNamespace(num_layers=4, max_seq_len=64),
                ModelArgs(),
            )
        self.assertEqual(
            engine.sp_config.sp_multimodal_shift_mode, "shift_after_target"
        )

        self.assertEqual(
            DeepSeekV4Mtp.speculative_draft_input_policy(
                SimpleNamespace()
            ).multimodal_shift_mode,
            MultimodalShiftMode.SHIFT_AFTER_TARGET,
        )
        self.assertEqual(
            Qwen3DSpark.speculative_draft_input_policy(
                SimpleNamespace()
            ).multimodal_shift_mode,
            MultimodalShiftMode.NONE,
        )


if __name__ == "__main__":
    unittest.main()
