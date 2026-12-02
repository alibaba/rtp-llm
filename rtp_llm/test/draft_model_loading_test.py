import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rtp_llm.config.layer_partition import local_layer_range
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import ResidentWeightsConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models.base_model import BaseModel
from rtp_llm.ops import EPLBConfig, EplbMode, RoleType, SpeculativeType, TaskType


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
    )


class DraftModelLoadingTest(unittest.TestCase):
    def test_factory_rejects_invalid_expert_counts_during_config_build(self):
        for experts, replicas, message in (
            (-1, 0, "must be nonnegative"),
            (8, -1, "must be nonnegative"),
            (0, 1, "requires redundant_expert == 0"),
        ):
            with self.subTest(experts=experts, replicas=replicas):
                model = ModelConfig()
                model.expert_num = experts
                eplb_config = EPLBConfig()
                eplb_config.redundant_expert = replicas
                with patch.object(ModelFactory, "get_model_cls") as model_cls:
                    model_cls.return_value._create_config.return_value = model
                    with self.assertRaisesRegex(ValueError, message):
                        ModelFactory.create_model_config(
                            model_args=ModelArgs(),
                            lora_config=MagicMock(),
                            kv_cache_config=MagicMock(),
                            profiling_debug_logging_config=MagicMock(),
                            eplb_config=eplb_config,
                        )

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
        for sp_type, expert_num, inherits_eplb in (
            (SpeculativeType.MTP, 32, False),
            (SpeculativeType.EAGLE, 0, False),
            (SpeculativeType.DSPARK, 128, True),
            (SpeculativeType.DSPARK, 0, False),
        ):
            with self.subTest(sp_type=sp_type, expert_num=expert_num):
                engine = make_engine_config(sp_type, 3, 2)
                engine.sp_config.checkpoint_path = "draft"
                engine.sp_config.model_type = "test_draft"
                engine.sp_config.quantization = None
                engine.profiling_debug_logging_config = MagicMock()
                draft = ModelConfig()
                draft.num_layers = 2
                draft.ckpt_path = "draft"
                draft.expert_num = expert_num
                target = ModelConfig()
                target.num_layers = 7
                target.max_seq_len = 128
                target.eplb_config.eplb_mode = EplbMode.EPLB
                target.eplb_config.redundant_expert = 64
                model_cls = MagicMock()
                model_cls._create_config.return_value = draft

                def check_draft_role(model_config, *_args, **_kwargs):
                    self.assertTrue(model_config.is_mtp)
                    self.assertEqual(
                        model_config.eplb_config.redundant_expert,
                        64 if inherits_eplb else 0,
                    )
                    self.assertEqual(
                        local_layer_range(model_config, engine.parallelism_config),
                        range(2),
                    )

                model_cls._apply_kv_cache_config.side_effect = check_draft_role
                model_cls._post_build_model_config.side_effect = check_draft_role
                with patch.object(
                    ModelFactory, "get_model_cls", return_value=model_cls
                ), patch(
                    "rtp_llm.model_factory.build_model_config",
                    side_effect=check_draft_role,
                ) as build_config, patch.object(
                    ModelFactory, "_setup_dspark_configs"
                ):
                    result = ModelFactory.create_propose_model_config(
                        engine, target, ModelArgs()
                    )

                self.assertIs(result, draft)
                self.assertEqual(result.eplb_config.enable_eplb(), inherits_eplb)
                self.assertEqual(target.eplb_config.redundant_expert, 64)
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
                    ) as loader:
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


if __name__ == "__main__":
    unittest.main()
