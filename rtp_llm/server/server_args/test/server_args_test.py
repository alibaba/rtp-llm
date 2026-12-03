import math
import argparse
import importlib
import io
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.test.kv_cache_event_test_values import KV_CACHE_EVENT_ENV_CASES
from rtp_llm.ops import CPAllGatherImpl, HWKernelConfig, RoleType, RuntimeConfig, TaskType
from rtp_llm.server.server_args.util import str2_cp_all_gather_impl
from rtp_llm.utils import backend_registry
from rtp_llm.utils.backend_registry import register_backend_hook


class DSparkConfidenceArgumentsTest(TestCase):
    def parse_config(self, args, env):
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.server.server_args.server_args import EnvArgumentParser
        from rtp_llm.server.server_args.speculative_decoding_group_args import (
            init_speculative_decoding_group_args,
        )

        configs = PyEnvConfigs()
        parser = EnvArgumentParser()
        parser.set_root_config(configs)
        init_speculative_decoding_group_args(parser, configs.sp_config)
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", ["server"]),
        ):
            parser.parse_args(args)
        return configs.sp_config

    def test_fractional_fixed_budget_from_cli_and_env_survives_pickle(self):
        for args, env, expected in (
            (
                ["--sp_dspark_verify_budget", "2.5"],
                {"SP_DSPARK_VERIFY_BUDGET": "1.5"},
                2.5,
            ),
            ([], {"SP_DSPARK_VERIFY_BUDGET": "1.5"}, 1.5),
            (None, {"SP_DSPARK_VERIFY_BUDGET": "0.25"}, 0.25),
        ):
            with self.subTest(args=args, env=env):
                config = self.parse_config(
                    args,
                    {
                        "SP_DSPARK_CONFIDENCE_MODE": "bounded",
                        "GEN_NUM_PER_CIRCLE": "5",
                        **env,
                    },
                )
                for value in (config, pickle.loads(pickle.dumps(config))):
                    self.assertEqual(value.sp_dspark_verify_budget, expected)
                    self.assertIs(type(value.__getstate__()[10]), float)
                    self.assertEqual(value.sp_dspark_verify_budget_mode, "fixed")

    def test_fractional_packed_decode_batch_cap_matches_graph_capacity(self):
        from rtp_llm.config.py_config_modules import (
            PyEnvConfigs,
            resolve_max_generate_batch_size,
        )

        configs = PyEnvConfigs()
        configs.sp_config = self.parse_config(
            ["--sp_type", "dspark", "--sp_dspark_verify_budget", "2.5"],
            {"SP_DSPARK_CONFIDENCE_MODE": "bounded", "GEN_NUM_PER_CIRCLE": "5"},
        )
        configs.sp_config.sp_dspark_verify_mode = "packed"
        configs.role_config.role_type = RoleType.DECODE
        configs.concurrency_config.concurrency_limit = 8
        configs.max_generate_batch_size_override = 16
        hw = configs.py_hw_kernel_config
        hw.enable_cuda_graph = True
        hw.decode_capture_batch_sizes = []
        self.assertEqual(resolve_max_generate_batch_size(configs), 8)
        hw.decode_capture_batch_sizes = [1, 4]
        self.assertEqual(
            EngineConfig.create(configs).runtime_config.max_generate_batch_size, 4
        )
        hw.decode_capture_batch_sizes = [9]
        with self.assertRaisesRegex(ValueError, "capture buckets"):
            resolve_max_generate_batch_size(configs)
        hw.enable_cuda_graph = False
        self.assertEqual(resolve_max_generate_batch_size(configs), 16)
        hw.enable_cuda_graph = True
        configs.sp_config.sp_dspark_verify_mode = "dense"
        self.assertEqual(resolve_max_generate_batch_size(configs), 16)

    def test_fixed_draft_rows_follow_final_worker_config_after_pickle(self):
        from rtp_llm.config.engine_config import (
            EngineConfig,
            dspark_draft_rows_by_batch,
        )
        from rtp_llm.config.py_config_modules import PyEnvConfigs

        configs = PyEnvConfigs()
        configs.sp_config = self.parse_config(
            ["--sp_type", "dspark", "--sp_dspark_verify_budget", "2.5"],
            {"SP_DSPARK_CONFIDENCE_MODE": "bounded", "GEN_NUM_PER_CIRCLE": "5"},
        )
        configs.sp_config = pickle.loads(pickle.dumps(configs.sp_config))
        configs.concurrency_config.concurrency_limit = 4
        engine = EngineConfig.create(configs)
        self.assertEqual(dspark_draft_rows_by_batch(engine), [0, 3, 5, 8, 10])
        engine.runtime_config.max_generate_batch_size = 0
        with self.assertRaisesRegex(ValueError, "at least one request"):
            dspark_draft_rows_by_batch(engine)
        engine.runtime_config.max_generate_batch_size = 7
        self.assertEqual(
            dspark_draft_rows_by_batch(engine), [0, 3, 5, 8, 10, 13, 15, 18]
        )
        engine.concurrency_config.concurrency_limit = 88
        engine.runtime_config.max_generate_batch_size = 100
        for budget, batch, expected in (
            (0.1, 3, 1),
            (math.nextafter(1.1, 0.0), 100, 110),
            (1.1, 100, 110),
            (math.nextafter(1.1, math.inf), 100, 111),
            (3.4, 88, 300),
            (3.5455, 88, 313),
            (math.nextafter(0.0, 1.0), 100, 1),
        ):
            with self.subTest(budget=budget, batch=batch):
                engine.sp_config.sp_dspark_verify_budget = budget
                rows = dspark_draft_rows_by_batch(engine)
                self.assertEqual(len(rows), 101)
                self.assertEqual(rows[0], 0)
                self.assertEqual(rows[batch], expected)
        engine.runtime_config.max_generate_batch_size = 4
        self.assertEqual(len(dspark_draft_rows_by_batch(engine)), 89)

        engine.sp_config.sp_dspark_verify_budget = 2
        self.assertEqual(dspark_draft_rows_by_batch(engine), [])
        engine.sp_config.sp_dspark_verify_budget = 2.5
        engine.sp_config.sp_dspark_verify_budget_mode = "adaptive"
        self.assertEqual(dspark_draft_rows_by_batch(engine), [])
        engine.sp_config.sp_dspark_verify_budget_mode = "fixed"
        engine.concurrency_config.concurrency_limit = 2**30
        with self.assertRaisesRegex(ValueError, "int32"):
            dspark_draft_rows_by_batch(engine)


class ScrArgumentsTest(TestCase):
    def test_scr_cli_env_binding_and_effective_switch(self):
        from rtp_llm.server.server_args.server_args import setup_args
        from rtp_llm.utils.scr.lifecycle import is_scr_enabled, template_phase_active

        for env, args, expected in (
            ({}, [], False),
            ({}, ["--enable_scr", "true"], True),
            ({"RTPLLM_ENABLE_SCR": "on"}, [], True),
            ({"RTPLLM_ENABLE_SCR": "t"}, [], True),
            ({"RTPLLM_ENABLE_SCR": "0"}, [], False),
            ({"RTPLLM_ENABLE_SCR": "0"}, ["--enable_scr", "1"], True),
            ({"RTPLLM_ENABLE_SCR": "1"}, ["--enable_scr", "false"], False),
        ):
            with self.subTest(env=env, args=args), patch.dict(
                os.environ, {**env, "SCR_PHASE": "checkpoint"}, clear=True
            ):
                config = setup_args(args)
                self.assertIs(config.server_config.enable_scr, expected)
                self.assertIs(
                    pickle.loads(pickle.dumps(config.server_config)).enable_scr,
                    expected,
                )
                # Native metrics and spawn imports use the same resolved value.
                self.assertEqual(
                    os.environ["RTPLLM_ENABLE_SCR"], "1" if expected else "0"
                )
                self.assertIs(is_scr_enabled(), expected)
                self.assertIs(template_phase_active(), expected)

    def test_original_gang_path_cli_and_env_binding(self):
        from rtp_llm.server.server_args.server_args import setup_args
        from rtp_llm.utils.gang_info import GangInfoReader

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations"
            rows = {"model_part0": {"ip": "192.0.2.10", "port": 1234}}
            path.write_text(
                "app.c2.io/biz-detail-ganginfo=" + json.dumps(json.dumps(rows))
            )
            for args in ([], ["--gang_annocation_path", str(path)]):
                with self.subTest(args=args), patch.dict(
                    os.environ,
                    {"GANG_ANNOCATION_PATH": str(path) if not args else "/ignored"},
                    clear=True,
                ):
                    config = setup_args(args)
                    self.assertEqual(
                        config.distribute_config.gang_annocation_path, str(path)
                    )
                    self.assertEqual(
                        GangInfoReader.from_config(config.distribute_config).read(),
                        rows,
                    )


class Glm5EnvironmentArgumentsTest(TestCase):
    def test_independent_glm5_rollbacks_and_service_limits(self):
        from rtp_llm.server.server_args.server_args import setup_args

        with patch.dict(os.environ, {
            "RTP_LLM_FUSED_ROUTER_PAD": "0",
            "RTP_LLM_GLM5_CMP_MOE_DUAL_STREAM": "0",
            "RTP_LLM_INDEXER_NATIVE_MTP": "0",
            "RTP_LLM_GRPC_KEEPALIVE_TIME_MS": "1234",
            "RTP_LLM_GRPC_KEEPALIVE_TIMEOUT_MS": "-1",
            "RTP_LLM_PREFILL_CORE_TIMEOUT_S": "4.5",
        }, clear=True):
            config = setup_args([])
            hw = pickle.loads(pickle.dumps(config.py_hw_kernel_config))
            self.assertTrue(hw.glm5_eh_fusion)
            self.assertFalse(hw.fused_router_pad)
            self.assertFalse(hw.glm5_cmp_moe_dual_stream)
            self.assertFalse(pickle.loads(pickle.dumps(config.fmha_config)).indexer_native_mtp)
            grpc = pickle.loads(pickle.dumps(config.grpc_config))
            self.assertEqual(grpc.grpc_keepalive_time_ms, 1234)
            self.assertEqual(grpc.grpc_keepalive_timeout_ms, 5000)
            self.assertEqual(config.server_config.prefill_core_timeout_s, 4.5)

    def test_registered_flags_cli_override_env_and_survive_pickle(self):
        from rtp_llm.server.server_args.server_args import setup_args

        env = {
            "RTP_LLM_FRONTEND_METRICS_ENABLE": "1",
            "ENABLE_FUSE_KERNELS": "0",
            "GLM5_CP_OPT": "1",
            "RTP_LLM_GLM5_CMP": "1",
            "DETERMINISTIC_GEMM": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            config = setup_args([])
            self.assertTrue(
                pickle.loads(pickle.dumps(config.fmha_config)).deterministic_gemm
            )
            self.assertTrue(config.server_config.frontend_metrics_enable)
            restored = pickle.loads(pickle.dumps(config.py_hw_kernel_config))
            self.assertFalse(restored.enable_fuse_kernels)
            self.assertTrue(restored.glm5_cp_opt)
            self.assertTrue(restored.enable_glm5_cmp)
            config = setup_args(
                [
                    "--deterministic_gemm",
                    "0",
                    "--frontend_metrics_enable",
                    "0",
                    "--glm5_cp_opt",
                    "0",
                    "--enable_glm5_cmp",
                    "0",
                    "--enable_fuse_kernels",
                    "1",
                ]
            )
            self.assertFalse(config.fmha_config.deterministic_gemm)
            self.assertFalse(config.server_config.frontend_metrics_enable)
            self.assertTrue(config.py_hw_kernel_config.enable_fuse_kernels)
            self.assertFalse(config.py_hw_kernel_config.glm5_cp_opt)
            self.assertFalse(config.py_hw_kernel_config.enable_glm5_cmp)

    def test_prefill_runtime_options_use_registered_cli_and_env(self):
        from rtp_llm.server.server_args.server_args import setup_args

        def options(config):
            return (
                config.py_hw_kernel_config.indexer_fused_topk,
                config.runtime_config.torch_cuda_pool_prealloc_mb,
                config.runtime_config.torch_cuda_pool_prealloc_safety_mb,
                config.server_config.prefill_stall_thresholds,
                config.server_config.prefill_core_dir,
                config.server_config.prefill_gpu_core,
            )

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                options(setup_args([])),
                (False, -1, 8192, "", "/tmp/rtp_llm_prefill_cores", False),
            )
        env = {
            "RTP_INDEXER_FUSED_TOPK": "1",
            "TORCH_CUDA_POOL_PREALLOC_MB": "1024",
            "TORCH_CUDA_POOL_PREALLOC_SAFETY_MB": "4096",
            "RTP_LLM_PREFILL_STALL_THRESHOLDS": "layer=20",
            "RTP_LLM_PREFILL_CORE_DIR": "/tmp/watchdog-env",
            "RTP_LLM_PREFILL_GPU_CORE": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                options(setup_args([])),
                (True, 1024, 4096, "layer=20", "/tmp/watchdog-env", True),
            )
            config = setup_args(
                [
                    "--indexer_fused_topk=0",
                    "--torch_cuda_pool_prealloc_mb=0",
                    "--torch_cuda_pool_prealloc_safety_mb=2048",
                    "--prefill_stall_thresholds=prepare=3",
                    "--prefill_core_dir=/tmp/watchdog-cli",
                    "--prefill_gpu_core=0",
                ]
            )
            self.assertEqual(
                options(config),
                (False, 0, 2048, "prepare=3", "/tmp/watchdog-cli", False),
            )

    def test_old_worker_config_state_defaults_new_options_off(self):
        from rtp_llm.ops import FMHAConfig

        for config_type, fields in (
            (FMHAConfig, ("deterministic_gemm",)),
            (HWKernelConfig, ("glm5_cp_opt", "enable_glm5_cmp")),
        ):
            config = config_type()
            for field in fields:
                setattr(config, field, True)
            restored = config_type.__new__(config_type)
            restored.__setstate__(config.__getstate__()[:11])
            for field in fields:
                self.assertFalse(getattr(restored, field))

    def test_loader_path_after_default_database_load(self):
        from rtp_llm.server.server_args.server_args import setup_args
        from rtp_llm.utils import fastsafetensors_config as loader_config

        with (
            patch.dict(os.environ, {}, clear=True),
            patch("os.path.isfile", return_value=False),
        ):
            setup_args([])
            loader_config.ensure_fastsafetensors_configured()
            config = setup_args(["--fastsafetensors_config", "custom.json"])
            self.assertIsNone(config.load_config.fastsafetensors_config_json)
            self.assertNotIn("FASTSAFETENSORS_CONFIG_JSON", os.environ)
            self.assertEqual(os.environ["FASTSAFETENSORS_CONFIG"], "custom.json")

    def test_loader_cli_overrides_environment_and_is_published(self):
        from rtp_llm.server.server_args.server_args import setup_args

        with patch.dict(
            os.environ,
            {"FASTSAFETENSORS_CONFIG_JSON": "{}", "FASTSAFETENSORS_CONFIG": "old.json"},
            clear=True,
        ):
            config = setup_args(
                [
                    "--fastsafetensors_config_json",
                    '{"num_readers": 2}',
                    "--fastsafetensors_config",
                    "new.json",
                ]
            )
            self.assertEqual(
                config.load_config.fastsafetensors_config_json, '{"num_readers": 2}'
            )
            self.assertEqual(config.load_config.fastsafetensors_config, "new.json")
            self.assertEqual(
                os.environ["FASTSAFETENSORS_CONFIG_JSON"],
                config.load_config.fastsafetensors_config_json,
            )
            self.assertEqual(os.environ["FASTSAFETENSORS_CONFIG"], "new.json")


class AllReduceArgumentsTest(TestCase):
    def test_default_auto_and_retired_environment(self):
        from rtp_llm.server.server_args import server_args

        for value in (None, "0", "1"):
            env = {} if value is None else {"FT_DISABLE_CUSTOM_AR": value}
            with self.subTest(value=value), patch.dict(os.environ, env, clear=True):
                configs = server_args.setup_args([])
                self.assertEqual(configs.all_reduce_backend, "auto")
                self.assertIsNone(configs.all_reduce_large_prefill)
                self.assertFalse(hasattr(configs, "ft_disable_custom_ar_override"))

    def test_retired_cli_is_rejected(self):
        from rtp_llm.server.server_args import server_args

        for option, value in (
            ("--ft_disable_custom_ar", "1"),
            ("--ffn_sp_size", "1"),
            ("--qwen4_all_reduce_backend", "nccl"),
            ("--qwen4_all_reduce_large_prefill", "1"),
        ):
            with self.subTest(option=option), patch.dict(os.environ, {}, clear=True):
                with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    server_args.setup_args([option, value])

    def test_backend_and_large_prefill_cli_override_environment(self):
        from rtp_llm.server.server_args import server_args

        env = {
            "RTP_LLM_ALL_REDUCE_BACKEND": "sm120_ipc",
            "RTP_LLM_ALL_REDUCE_LARGE_PREFILL": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            configs = server_args.setup_args([])
            self.assertEqual(configs.all_reduce_backend, "sm120_ipc")
            self.assertTrue(configs.all_reduce_large_prefill)
            configs = server_args.setup_args(
                [
                    "--all_reduce_backend",
                    "nccl",
                    "--all_reduce_large_prefill",
                    "0",
                ]
            )
            self.assertEqual(configs.all_reduce_backend, "nccl")
            self.assertFalse(configs.all_reduce_large_prefill)
            environment = dict(os.environ)
            policy = EngineConfig.create(configs).collective_config
            self.assertEqual(policy, CollectiveConfig("nccl", False))
            self.assertEqual(pickle.loads(pickle.dumps(policy)), policy)
            self.assertEqual(dict(os.environ), environment)

    def test_invalid_backend_is_rejected(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                server_args.setup_args(["--all_reduce_backend", "invalid"])


class PipelinePartitionArgumentsTest(TestCase):
    def test_partition_binds_to_parallel_config(self):
        from rtp_llm.server.server_args import server_args

        for args, env, expected in (
            ([], {}, []),
            (["--pp_stage_layer_counts", "[2, 3, 2]"], {}, [2, 3, 2]),
            ([], {"PP_STAGE_LAYER_COUNTS": "[3, 4]"}, [3, 4]),
        ):
            with (
                self.subTest(args=args, env=env),
                patch.dict(os.environ, env, clear=True),
            ):
                configs = server_args.setup_args(args)
                self.assertEqual(
                    configs.parallelism_config.pp_stage_layer_counts, expected
                )

    def test_partition_rejects_invalid_environment_value_with_cli_args(self):
        from rtp_llm.server.server_args import server_args

        for raw_value in (
            "[2, 3",
            "null",
            "3",
            '"2,3"',
            '{"stage0": 2}',
            "[1.5, 2.5]",
            "[true, 2]",
            "[0, 2]",
            "[-1, 3]",
        ):
            with (
                self.subTest(raw_value=raw_value),
                patch.dict(
                    os.environ,
                    {"PP_STAGE_LAYER_COUNTS": raw_value},
                    clear=True,
                ),
            ):
                with self.assertRaises(SystemExit):
                    server_args.setup_args(["--tp_size", "1"])


class PrefillMultimodalRetryArgumentsTest(TestCase):
    def test_retry_environment_and_cli_precedence(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(
            os.environ,
            {"PREFILL_RETRY_TIMES": "2", "PREFILL_RETRY_TIMEOUT_MS": "75"},
            clear=True,
        ):
            environment = server_args.setup_args([]).pd_separation_config
            explicit = server_args.setup_args(
                ["--prefill_retry_times", "3", "--prefill_retry_timeout_ms", "100"]
            ).pd_separation_config
        self.assertEqual(environment.prefill_retry_times, 2)
        self.assertEqual(environment.prefill_retry_timeout_ms, 75)
        self.assertEqual(explicit.prefill_retry_times, 3)
        self.assertEqual(explicit.prefill_retry_timeout_ms, 100)

    def test_retry_is_disabled_by_default(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            config = server_args.setup_args([]).pd_separation_config
        self.assertEqual(config.prefill_retry_times, 0)


class PDLinearTailArgumentsTest(TestCase):
    def test_default_env_cli_and_pickle(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            default = server_args.setup_args([]).pd_separation_config
            self.assertFalse(default.decode_linear_tail_only)
            enabled = server_args.setup_args(
                ["--decode_linear_tail_only", "true"]
            ).pd_separation_config
            self.assertTrue(enabled.decode_linear_tail_only)
            self.assertTrue(pickle.loads(pickle.dumps(enabled)).decode_linear_tail_only)
            config_type = type(enabled)
            legacy = config_type.__new__(config_type)
            legacy.__setstate__(enabled.__getstate__()[:12])
            self.assertFalse(legacy.decode_linear_tail_only)
            self.assertEqual(legacy.role_type, enabled.role_type)

        with patch.dict(os.environ, {"DECODE_LINEAR_TAIL_ONLY": "1"}, clear=True):
            from_env = server_args.setup_args([]).pd_separation_config
            overridden = server_args.setup_args(
                ["--decode_linear_tail_only", "false"]
            ).pd_separation_config
            self.assertTrue(from_env.decode_linear_tail_only)
            self.assertFalse(overridden.decode_linear_tail_only)


class DynamicDecodeArgumentsTest(TestCase):
    def test_dynamic_decode_backend_parser_and_default(self):
        from rtp_llm.server.server_args import server_args

        enabled = server_args.setup_args(["--enable_dynamic_decode_backend", "1"])
        disabled = server_args.setup_args([])
        self.assertTrue(enabled.py_hw_kernel_config.enable_dynamic_decode_backend)
        self.assertFalse(disabled.py_hw_kernel_config.enable_dynamic_decode_backend)

    def test_gate_threshold_registration_precedence_and_lazy_parsing(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            config = server_args.setup_args([]).py_hw_kernel_config
            self.assertIsNone(config.dyn_decode_gate_thresholds)
        with patch.dict(
            os.environ,
            {
                "DYN_DECODE_GATE_THRESHOLDS": "invalid-json",
                "ENABLE_DYNAMIC_DECODE_BACKEND": "0",
            },
            clear=True,
        ):
            config = server_args.setup_args([]).py_hw_kernel_config
            self.assertFalse(config.enable_dynamic_decode_backend)
            self.assertEqual(config.dyn_decode_gate_thresholds, "invalid-json")
            restored = pickle.loads(pickle.dumps(config))
            self.assertEqual(restored.dyn_decode_gate_thresholds, "invalid-json")
            config = server_args.setup_args(
                ["--dyn_decode_gate_thresholds", "cli-json"]
            ).py_hw_kernel_config
            self.assertEqual(config.dyn_decode_gate_thresholds, "cli-json")
        with patch.dict(os.environ, {"DYN_DECODE_GATE_THRESHOLDS": ""}, clear=True):
            self.assertEqual(
                server_args.setup_args(
                    []
                ).py_hw_kernel_config.dyn_decode_gate_thresholds,
                "",
            )


class KVCacheControlArgumentsTest(TestCase):
    def test_kvcm_address_selects_connection_mode(self):
        from rtp_llm.server.server_args import server_args

        cases = (
            (
                {"RECO_SERVER_ADDRESS": "10.0.0.8:19001"},
                "10.0.0.8:19001",
                "",
            ),
            ({"RECO_SERVER_ADDRESS": "vipserver://kvcm.example"}, "", "kvcm.example"),
            (
                {"RECO_SERVER_ADDRESS": "kvcm.example.vipserver"},
                "",
                "kvcm.example.vipserver",
            ),
            (
                {"RECO_SERVER_ADDRESS": "kvcm.example.vipserver:19001"},
                "kvcm.example.vipserver:19001",
                "",
            ),
            (
                {
                    "RECO_VIPSERVER_DOMAIN": "legacy.example",
                    "RECO_SERVER_ADDRESS": "vipserver://other.example",
                    "RECO_ENABLE_VIPSERVER": "0",
                },
                "",
                "other.example",
            ),
            ({"RECO_ENABLE_VIPSERVER": "1"}, "", ""),
        )
        for environ, expected_address, expected_domain in cases:
            with (
                self.subTest(environ=environ),
                patch.dict(os.environ, environ, clear=True),
            ):
                config = server_args.setup_args([]).kv_cache_config
                self.assertEqual(config.kvcm_server_address, expected_address)
                self.assertEqual(config.kvcm_vipserver_domain, expected_domain)
                self.assertIs(config.kvcm_enable_vipserver, bool(expected_domain))

    def test_event_instance_id_falls_back_to_deployment_name(self):
        from rtp_llm.server.server_args import server_args

        cases = (
            ({"DEPLOYMENT_NAME": "whale-deploy"}, "whale-deploy"),
            (
                {
                    "SPECTRUM_DEPLOYMENT_NAME": " spectrum-deploy ",
                    "DEPLOYMENT_NAME": "whale-deploy",
                },
                "spectrum-deploy",
            ),
            (
                {"DEPLOYMENT_NAME": "whale-deploy", "KV_CACHE_EVENT_INSTANCE_ID": ""},
                "whale-deploy",
            ),
            (
                {
                    "SPECTRUM_DEPLOYMENT_NAME": "spectrum-deploy",
                    "KV_CACHE_EVENT_INSTANCE_ID": "configured-id",
                },
                "configured-id",
            ),
            ({"BIZ_NAME": "example-biz"}, ""),
        )
        for environ, expected in cases:
            with (
                self.subTest(environ=environ),
                patch.dict(
                    os.environ,
                    {"KV_CACHE_EVENT_PUBLISHER_TYPE": "kvcm", **environ},
                    clear=True,
                ),
            ):
                config = server_args.setup_args([]).kv_cache_config
                self.assertEqual(config.kv_cache_event_instance_id, expected)

    def test_remote_control_accepts_unused_nonpositive_snapshot_interval(self):
        from rtp_llm.server.server_args import server_args

        for publisher in ("none", "kvcm"):
            for interval in ("0", "-1"):
                with self.subTest(publisher=publisher, interval=interval):
                    with patch.dict(os.environ, {}, clear=True):
                        configs = server_args.setup_args(
                            [
                                "--kv_cache_event_snapshot_interval_ms",
                                interval,
                                "--kv_cache_event_publisher_type",
                                publisher,
                                "--enable_remote_cache",
                                "true",
                            ]
                        )
                    self.assertTrue(configs.kv_cache_config.enable_remote_cache)
                    self.assertEqual(
                        configs.kv_cache_config.kv_cache_event_snapshot_interval_ms,
                        int(interval),
                    )

    def test_remote_control_env_accepts_unused_snapshot_interval(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(
            os.environ,
            {
                "ENABLE_REMOTE_CACHE": "1",
                "KV_CACHE_EVENT_PUBLISHER_TYPE": "none",
                "KV_CACHE_EVENT_SNAPSHOT_INTERVAL_MS": "0",
            },
            clear=True,
        ):
            configs = server_args.setup_args([])
        self.assertTrue(configs.kv_cache_config.enable_remote_cache)
        self.assertEqual(configs.kv_cache_config.kv_cache_event_snapshot_interval_ms, 0)

    def test_nonpositive_snapshot_interval_without_remote_is_rejected(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            server_args.setup_args(["--kv_cache_event_snapshot_interval_ms", "0"])

    def test_snapshot_interval_still_requires_int32(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            server_args.setup_args(
                [
                    "--enable_remote_cache",
                    "true",
                    "--kv_cache_event_snapshot_interval_ms",
                    str(2**31),
                ]
            )


class EnvArgumentParserTest(TestCase):
    def test_environment_mappings_do_not_leak_between_parsers(self):
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        first_parser = EnvArgumentParser()
        first_parser.add_argument("--value", type=int, default=1)
        second_parser = EnvArgumentParser()
        second_parser.add_argument(
            "--value", env_name="OTHER_VALUE", type=int, default=2
        )
        with patch.dict(os.environ, {"VALUE": "3", "OTHER_VALUE": "4"}, clear=True):
            self.assertEqual(first_parser.parse_args([]).value, 3)
            self.assertEqual(second_parser.parse_args([]).value, 4)


class LinearReplayArgumentsTest(TestCase):
    def test_default_is_enabled(self):
        from rtp_llm.server.server_args import server_args

        self.assertTrue(RuntimeConfig().enable_linear_replay)
        with patch.dict(os.environ, {}, clear=True):
            configs = server_args.setup_args([])
        self.assertTrue(configs.runtime_config.enable_linear_replay)

    def test_environment_configures_linear_replay(self):
        from rtp_llm.server.server_args import server_args

        for value, expected in (("1", True), ("0", False)):
            for args in (None, []):
                with self.subTest(value=value, args=args):
                    with (
                        patch.dict(
                            os.environ,
                            {"ENABLE_LINEAR_REPLAY": value},
                            clear=True,
                        ),
                        patch.object(sys, "argv", ["prog"]),
                    ):
                        configs = server_args.setup_args(args)
                    self.assertIs(configs.runtime_config.enable_linear_replay, expected)

    def test_cli_overrides_environment(self):
        from rtp_llm.server.server_args import server_args

        for env_value, cli_value, expected in (
            ("1", "0", False),
            ("0", "1", True),
        ):
            with self.subTest(env_value=env_value, cli_value=cli_value):
                with patch.dict(
                    os.environ,
                    {"ENABLE_LINEAR_REPLAY": env_value},
                    clear=True,
                ):
                    configs = server_args.setup_args(
                        ["--enable_linear_replay", cli_value]
                    )
                self.assertIs(configs.runtime_config.enable_linear_replay, expected)

    def test_runtime_config_pickle_round_trip(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = RuntimeConfig()
                config.enable_linear_replay = enabled
                config.max_generate_batch_size = 17
                config.model_warm_up = False
                config.output_dispatcher_worker_count = 3

                restored = pickle.loads(pickle.dumps(config))
                self.assertIs(restored.enable_linear_replay, enabled)
                self.assertEqual(restored.max_generate_batch_size, 17)
                self.assertFalse(restored.model_warm_up)
                self.assertEqual(restored.output_dispatcher_worker_count, 3)

    def test_legacy_runtime_config_pickle_uses_default_replay(self):
        config = RuntimeConfig()
        config.enable_linear_replay = False
        config.torch_cuda_pool_prealloc_mb = 128
        config.torch_cuda_pool_prealloc_safety_mb = 64
        config.max_generate_batch_size = 17
        config.model_name = "linear-replay-test"
        config.model_warm_up = False
        config.output_dispatcher_worker_count = 3
        peers = ["host:8080"]
        config.shutdown_worker_grpc_addrs = peers
        state = config.__getstate__()
        self.assertEqual(len(state), 18)
        defaults = RuntimeConfig()
        default_pool = defaults.torch_cuda_pool_prealloc_mb
        default_safety = defaults.torch_cuda_pool_prealloc_safety_mb
        for legacy_state, replay, shutdown_peers, pool, safety in (
            (state[:12], True, [], default_pool, default_safety),
            (state[:13], True, [], default_pool, default_safety),
            (state[:14], True, [], default_pool, default_safety),
            (state[:15], False, [], default_pool, default_safety),
            (state[:14] + (peers,), True, peers, default_pool, default_safety),
            (state[:16], False, peers, default_pool, default_safety),
            (state[:14] + (128, 64), True, [], 128, 64),
            (state[:14] + (128, 64, False), False, [], 128, 64),
            (state, False, peers, 128, 64),
        ):
            with self.subTest(fields=legacy_state[14:]):
                restored = RuntimeConfig.__new__(RuntimeConfig)
                restored.__setstate__(legacy_state)
                self.assertIs(restored.enable_linear_replay, replay)
                self.assertEqual(restored.shutdown_worker_grpc_addrs, shutdown_peers)
                self.assertEqual(restored.torch_cuda_pool_prealloc_mb, pool)
                self.assertEqual(restored.torch_cuda_pool_prealloc_safety_mb, safety)
                self.assertEqual(restored.max_generate_batch_size, 17)
                self.assertEqual(restored.model_name, "linear-replay-test")
                self.assertIs(restored.model_warm_up, len(legacy_state) < 13)
                self.assertEqual(
                    restored.output_dispatcher_worker_count,
                    3 if len(legacy_state) >= 14 else 0,
                )


class CacheConfigArgumentsTest(TestCase):
    def test_pool_block_weights_default_env_and_cli_precedence(self):
        from_env = '{"full":8,"linear":1}'
        from_cli = '{"full": 5, "linear": 2, "draft-linear": 1}'
        for args, env, expected in (
            ([], {}, ""),
            (["--kv_cache_pool_block_weights", from_cli], {}, from_cli),
            ([], {"KV_CACHE_POOL_BLOCK_WEIGHTS": from_env}, from_env),
            (
                ["--kv_cache_pool_block_weights", from_cli],
                {"KV_CACHE_POOL_BLOCK_WEIGHTS": from_env},
                from_cli,
            ),
            (
                ["--kv_cache_pool_block_weights", ""],
                {"KV_CACHE_POOL_BLOCK_WEIGHTS": from_env},
                "",
            ),
        ):
            with self.subTest(args=args, env=env):
                config = self.parse_cache_config(args, env)
                self.assertEqual(config.kv_cache_pool_block_weights, expected)

    def test_linear_cache_reclaim_is_opt_in_and_cli_overrides_environment(self):
        for args, env, expected in (
            ([], {}, False),
            (["--enable_linear_cache_reclaim", "1"], {}, True),
            ([], {"ENABLE_LINEAR_CACHE_RECLAIM": "1"}, True),
            (
                ["--enable_linear_cache_reclaim", "0"],
                {"ENABLE_LINEAR_CACHE_RECLAIM": "1"},
                False,
            ),
        ):
            with self.subTest(args=args, env=env):
                config = self.parse_cache_config(args, env)
                self.assertEqual(config.enable_linear_cache_reclaim, expected)

    # Keep the supported startup fields explicit, independently of parser registration.
    samples = {
        "server_address": "127.0.0.1:1234",
        "instance_group": "legacy-group",
        "meta_channel_retry_time": 7,
        "meta_channel_connection_timeout": 123,
        "meta_channel_call_timeout": 234,
        "storage_thread_num": 5,
        "storage_queue_size": 17,
        "put_timeout_ms": 345,
        "get_timeout_ms": 456,
        "model_sdk_config": '[{"type":"local"}]',
        "model_user_data": "legacy-data",
        "model_extra_info": "legacy-extra",
        "instance_id_salt": "legacy-salt",
        "asyncwrapper_thread_num": 6,
        "asyncwrapper_queue_size": 19,
        "get_broadcast_timeout": 567,
        "put_broadcast_timeout": 678,
        "client_config": '{"legacy":{}}',
    }

    tier_samples = {
        "enable_memory_cache": ("enable_host_cache", True),
        "enable_disk_cache": ("enable_memory_cache_disk", True),
        "memory_cache_size_mb": ("host_cache_size_mb", 1024),
        "device_host_timeout_ms": ("host_cache_sync_timeout_ms", 1234),
        "block_tree_memory_evict_low_watermark_ratio": (
            "block_tree_host_evict_low_watermark_ratio",
            0.72,
        ),
        "block_tree_memory_evict_high_watermark_ratio": (
            "block_tree_host_evict_high_watermark_ratio",
            0.82,
        ),
        "disk_cache_paths": ("memory_cache_disk_paths", "/tmp/cache-args-test"),
        "disk_cache_size_mb": ("memory_cache_disk_size_mb", 2048),
        "disk_cache_buffered_io": ("memory_cache_disk_buffered_io", False),
        "disk_to_device_timeout_ms": ("memory_cache_disk_sync_timeout_ms", 2345),
    }

    @classmethod
    def startup_samples(cls):
        return {
            **{f"kvcm_{name}": value for name, value in cls.samples.items()},
            **{name: value for name, (_, value) in cls.tier_samples.items()},
        }

    @classmethod
    def startup_env(cls, samples):
        # Deployments keep the historical RECO_* environment contract while
        # the public CLI and in-process config use kvcm_* names.
        return {
            **{
                f"RECO_{name.upper()}": str(samples[f"kvcm_{name}"])
                for name in cls.samples
            },
            **{name.upper(): str(samples[name]) for name in cls.tier_samples},
        }

    @classmethod
    def removed_names(cls):
        return {
            **{f"kvcm_{name}": f"reco_{name}" for name in cls.samples},
            **{name: old_name for name, (old_name, _) in cls.tier_samples.items()},
        }

    def parse_cache_config(self, args, env, use_sys_argv=False):
        from rtp_llm.ops import KVCacheConfig
        from rtp_llm.server.server_args.kv_cache_group_args import (
            init_kv_cache_group_args,
        )
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        config = KVCacheConfig()
        parser = EnvArgumentParser()
        parser.set_root_config(config)
        init_kv_cache_group_args(parser, config)
        argv = ["server", *args] if use_sys_argv else ["server"]
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", argv):
            parser.parse_args(None if use_sys_argv else args)
        return config

    def test_disk_timeouts_support_independent_env_and_cli_overrides(self):
        cases = (
            ([], {}, (3000, 3000)),
            ([], {"DISK_TO_DEVICE_TIMEOUT_MS": "4321"}, (4321, 3000)),
            (
                [],
                {
                    "DISK_TO_DEVICE_TIMEOUT_MS": "200",
                    "HOST_TO_DISK_TIMEOUT_MS": "45000",
                },
                (200, 45000),
            ),
            (
                ["--disk_to_device_timeout_ms", "100"],
                {
                    "DISK_TO_DEVICE_TIMEOUT_MS": "200",
                    "HOST_TO_DISK_TIMEOUT_MS": "45000",
                },
                (100, 45000),
            ),
            (
                ["--host_to_disk_timeout_ms", "60000"],
                {
                    "DISK_TO_DEVICE_TIMEOUT_MS": "200",
                    "HOST_TO_DISK_TIMEOUT_MS": "45000",
                },
                (200, 60000),
            ),
        )
        for args, env, expected in cases:
            with self.subTest(args=args, env=env):
                config = self.parse_cache_config(args, env)
                config = pickle.loads(pickle.dumps(config))
                self.assertEqual(
                    (
                        config.disk_to_device_timeout_ms,
                        config.host_to_disk_timeout_ms,
                    ),
                    expected,
                )

    def test_remote_task_budget_is_independent_of_host_and_sdk(self):
        cases = (
            ([], {}, 5000),
            ([], {"KVCM_TASK_TIMEOUT_MS": "23000"}, 23000),
            (
                ["--kvcm_task_timeout_ms", "24000"],
                {"KVCM_TASK_TIMEOUT_MS": "23000"},
                24000,
            ),
        )
        for args, env, expected in cases:
            with self.subTest(args=args, env=env):
                config = self.parse_cache_config(args, env)
                self.assertEqual(config.kvcm_task_timeout_ms, expected)
                self.assertEqual(config.device_host_timeout_ms, 10000)
                self.assertEqual(config.disk_to_device_timeout_ms, 3000)
                self.assertEqual(config.kvcm_get_timeout_ms, 12000)
                self.assertEqual(config.kvcm_put_timeout_ms, 12000)

    def test_retired_cache_options_are_absent_at_startup_and_in_workers(self):
        options = (
            ("kvcm_read_backend_type", "3"),
            ("kvcm_min_replica_count", "4"),
            ("btc_transfer_engine_async", "false"),
            ("dsv4_fixed_pool_use_memory", "true"),
            ("btc_crc_slot_count", "3"),
            ("disk_cache_read_thread_count", "4"),
            ("disk_cache_write_thread_count", "6"),
            ("memory_cache_sync_timeout_ms", "1234"),
            ("disk_cache_sync_timeout_ms", "2345"),
            ("disk_cache_evict_timeout_ms", "45000"),
            ("block_tree_frozen_recovery_interval_ms", "0"),
            ("block_tree_frozen_recovery_query_timeout_ms", "750"),
            ("block_pool_frozen_abort_lower_ratio", "0.35"),
            ("block_pool_frozen_abort_upper_ratio", "0.45"),
            ("block_tree_full_device_evict_low_watermark_ratio", "0.90"),
            ("block_tree_full_device_evict_high_watermark_ratio", "0.95"),
            ("block_tree_full_memory_evict_low_watermark_ratio", "0.94"),
            ("block_tree_full_memory_evict_high_watermark_ratio", "0.97"),
            ("block_tree_full_disk_evict_low_watermark_ratio", "0.96"),
            ("block_tree_full_disk_evict_high_watermark_ratio", "0.98"),
        )
        env = {name.upper(): value for name, value in options}
        for args in (None, []):
            config = self.parse_cache_config(args, env)
            restored = pickle.loads(pickle.dumps(config))
            for name, _ in options:
                with self.subTest(name=name, args=args):
                    self.assertFalse(hasattr(config, name))
                    self.assertFalse(hasattr(restored, name))

        for name, value in options:
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.parse_cache_config([f"--{name}={value}"], {})

    def test_frozen_force_release_timeout_cli_environment_and_worker_pickle(self):
        name = "block_tree_frozen_force_release_timeout_ms"
        env_name = name.upper()
        for args, env, expected in (
            ([], {}, 300000),
            (None, {}, 300000),
            ([], {env_name: "120000"}, 120000),
            (None, {env_name: "1200000"}, 1200000),
            ([f"--{name}", "0"], {env_name: "120000"}, 0),
            ([f"--{name}", "1"], {}, 1),
            ([], {env_name: "0"}, 0),
            ([f"--{name}", str(2**31 - 1)], {}, 2**31 - 1),
        ):
            with self.subTest(args=args, env=env):
                config = self.parse_cache_config(args, env)
                self.assertEqual(getattr(config, name), expected)
                restored = pickle.loads(pickle.dumps(config))
                self.assertEqual(getattr(restored, name), expected)

    def test_frozen_force_release_timeout_rejects_invalid_cli_and_environment(self):
        name = "block_tree_frozen_force_release_timeout_ms"
        for value in ("-1", str(2**31), "1.5", "invalid"):
            with (
                self.subTest(value=value, source="cli"),
                self.assertRaises(SystemExit),
            ):
                self.parse_cache_config([f"--{name}", value], {})
            for args in (None, []):
                with (
                    self.subTest(value=value, source="env", args=args),
                    self.assertRaises(SystemExit),
                ):
                    self.parse_cache_config(args, {name.upper(): value})

    def test_crc_default_and_environment(self):
        for args in (None, []):
            for env, expected in (
                ({}, True),
                ({"ENABLE_CRC": "0"}, False),
                ({"ENABLE_CRC": "1"}, True),
            ):
                with self.subTest(args=args, env=env):
                    config = self.parse_cache_config(args, env)
                    self.assertIs(config.enable_crc, expected)

    def test_crc_cli_overrides_environment(self):
        for value, expected, env_value in (("0", False, "1"), ("1", True, "0")):
            for args in (["--enable_crc", value], [f"--enable_crc={value}"]):
                for use_sys_argv in (False, True):
                    with self.subTest(args=args, use_sys_argv=use_sys_argv):
                        config = self.parse_cache_config(
                            args, {"ENABLE_CRC": env_value}, use_sys_argv
                        )
                        self.assertIs(config.enable_crc, expected)

    def test_crc_rejects_invalid_boolean(self):
        for args, env in (
            (None, {"ENABLE_CRC": "invalid"}),
            ([], {"ENABLE_CRC": "invalid"}),
            (["--enable_crc", "invalid"], {}),
        ):
            with (
                self.subTest(args=args, env=env),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                with self.assertRaises(SystemExit) as raised:
                    self.parse_cache_config(args, env)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("Boolean value expected", stderr.getvalue())

    def test_canonical_env_and_cli_bind_all_fields(self):
        samples = self.startup_samples()
        env = self.startup_env(samples)
        args = [
            part
            for name, value in samples.items()
            for part in (f"--{name}", str(value))
        ]
        for config in (
            self.parse_cache_config(None, env),
            self.parse_cache_config([], env),
            self.parse_cache_config(args, {}),
        ):
            for name, value in samples.items():
                with self.subTest(name=name):
                    self.assertEqual(getattr(config, name), value)

    def test_canonical_env_preserves_false_zero_and_empty(self):
        samples = self.startup_samples()
        empty_samples = {name: type(value)() for name, value in samples.items()}
        env = self.startup_env(empty_samples)
        for args in (None, []):
            config = self.parse_cache_config(args, env)
            for name, value in samples.items():
                with self.subTest(name=name, args=args):
                    self.assertEqual(getattr(config, name), type(value)())

    def test_canonical_cli_overrides_environment(self):
        samples = self.startup_samples()
        empty_samples = {name: type(value)() for name, value in samples.items()}
        env = self.startup_env(empty_samples)
        for equals in (False, True):
            args = []
            for name, value in samples.items():
                flag = f"--{name}"
                args.extend([f"{flag}={value}"] if equals else [flag, str(value)])
            for use_sys_argv in (False, True):
                config = self.parse_cache_config(args, env, use_sys_argv)
                for name, value in samples.items():
                    with self.subTest(
                        name=name, equals=equals, use_sys_argv=use_sys_argv
                    ):
                        self.assertEqual(getattr(config, name), value)

    def test_removed_cli_names_are_rejected(self):
        samples = self.startup_samples()
        for name, old_name in self.removed_names().items():
            with (
                self.subTest(old_name=old_name),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                with self.assertRaises(SystemExit) as raised:
                    self.parse_cache_config([f"--{old_name}", str(samples[name])], {})
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(
                    f"unrecognized arguments: --{old_name}", stderr.getvalue()
                )

    def test_removed_kvcm_and_tier_environment_names_do_not_change_defaults(self):
        samples = self.startup_samples()
        env = {
            **{
                f"KVCM_{name.upper()}": str(samples[f"kvcm_{name}"])
                for name in self.samples
            },
            **{
                old_name.upper(): str(samples[name])
                for name, (old_name, _) in self.tier_samples.items()
            },
        }
        defaults = self.parse_cache_config([], {})
        for args in (None, []):
            config = self.parse_cache_config(args, env)
            for name in samples:
                with self.subTest(name=name, args=args):
                    self.assertEqual(getattr(config, name), getattr(defaults, name))

    def test_retired_kvcm_settings_have_no_startup_override(self):
        retired_options = (
            (
                "kv_cache_event_manager_endpoint",
                "KV_CACHE_EVENT_MANAGER_ENDPOINT",
                "http://127.0.0.1:18000",
            ),
            (
                "kv_cache_event_instance_group",
                "KV_CACHE_EVENT_INSTANCE_GROUP",
                "old-group",
            ),
            (
                "kv_cache_event_host_ip_port",
                "KV_CACHE_EVENT_HOST_IP_PORT",
                "127.0.0.1:18000",
            ),
            ("kvcm_enable_vipserver", "RECO_ENABLE_VIPSERVER", "1"),
            ("kvcm_vipserver_domain", "RECO_VIPSERVER_DOMAIN", "legacy.example"),
        )
        defaults = self.parse_cache_config([], {})
        environ = {env_name: value for _, env_name, value in retired_options}
        for args in (None, []):
            with self.subTest(args=args):
                config = self.parse_cache_config(args, environ)
                for field_name, _, _ in retired_options:
                    self.assertEqual(
                        getattr(config, field_name), getattr(defaults, field_name)
                    )

        for field_name, _, value in retired_options:
            flag = f"--{field_name}"
            with (
                self.subTest(flag=flag),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                with self.assertRaises(SystemExit) as raised:
                    self.parse_cache_config([flag, value], {})
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(f"unrecognized arguments: {flag}", stderr.getvalue())

    def test_removed_sm_copy_cli_is_rejected(self):
        # This copy optimization was removed with the old connector. It is
        # not an alias for the independent disk-cache tier switch.
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as raised:
                self.parse_cache_config(["--enable_memory_cache_sm_copy", "1"], {})
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(
            "unrecognized arguments: --enable_memory_cache_sm_copy", stderr.getvalue()
        )

    def test_removed_sm_copy_env_does_not_enable_disk_cache(self):
        defaults = self.parse_cache_config([], {})
        for value in ("0", "1"):
            for args in (None, []):
                with self.subTest(value=value, args=args):
                    config = self.parse_cache_config(
                        args, {"ENABLE_MEMORY_CACHE_SM_COPY": value}
                    )
                    self.assertFalse(hasattr(config, "enable_memory_cache_sm_copy"))
                    self.assertEqual(config.__getstate__(), defaults.__getstate__())
                    self.assertFalse(config.enable_disk_cache)

    def test_memory_names_match_config_attributes_and_pickle(self):
        from rtp_llm.ops import KVCacheConfig
        from rtp_llm.server.server_args.kv_cache_group_args import (
            init_kv_cache_group_args,
        )
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        config = KVCacheConfig()
        parser = EnvArgumentParser()
        init_kv_cache_group_args(parser, config)
        mappings = parser.get_env_mappings()
        for field_name, (old_name, value) in self.tier_samples.items():
            if "memory" not in field_name:
                continue
            with self.subTest(field_name=field_name):
                action = parser._option_string_actions[f"--{field_name}"]
                self.assertEqual(action.dest, field_name)
                self.assertEqual(mappings[field_name], field_name.upper())
                self.assertNotIn(f"--{old_name}", parser._option_string_actions)
                self.assertFalse(hasattr(config, old_name))
                setattr(config, field_name, value)
        restored = pickle.loads(pickle.dumps(config))
        for field_name, (_, value) in self.tier_samples.items():
            if "memory" in field_name:
                self.assertEqual(getattr(restored, field_name), value)

    def test_properties_share_storage_and_pickle(self):
        from rtp_llm.ops import KVCacheConfig

        config = KVCacheConfig()
        for name, value in self.samples.items():
            setattr(config, f"reco_{name}", value)
            self.assertEqual(getattr(config, f"kvcm_{name}"), value)
        restored = pickle.loads(pickle.dumps(config))
        for name, value in self.samples.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(restored, f"reco_{name}"), value)
                setattr(restored, f"kvcm_{name}", type(value)())
                self.assertEqual(getattr(restored, f"reco_{name}"), type(value)())


class DecodeGraphCapacityArgumentsTest(TestCase):
    @staticmethod
    def create_engine(args=(), env=None):
        from rtp_llm.config.engine_config import EngineConfig
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, env or {}, clear=True):
            return EngineConfig.create(server_args.setup_args(list(args)))

    def test_capture_buckets_do_not_resize_runtime_capacity(self):
        for buckets in ("1,4", "2048,128,256,128"):
            config = self.create_engine(
                env={
                    "CONCURRENCY_LIMIT": "8",
                    "DECODE_CAPTURE_CONFIG": buckets,
                }
            )
            self.assertEqual(config.runtime_config.max_generate_batch_size, 8)
            self.assertEqual(config.concurrency_config.concurrency_limit, 8)
            self.assertEqual(
                config.hw_kernel_config.decode_capture_batch_sizes,
                sorted(set(map(int, buckets.split(",")))),
            )

    def test_prefill_capacity_is_explicit_and_defaults_to_one(self):
        limits = {"CONCURRENCY_LIMIT": "2048", "MAX_CONTEXT_BATCH_SIZE": "12"}
        config = self.create_engine(env=limits)
        self.assertEqual(
            config.hw_kernel_config.generation_prefill_cuda_graph_max_requests, 1
        )
        config = self.create_engine(
            env={**limits, "GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS": "3"}
        )
        self.assertEqual(
            config.hw_kernel_config.generation_prefill_cuda_graph_max_requests, 3
        )
        config = self.create_engine(
            ["--generation_prefill_cuda_graph_max_requests", "2"],
            {**limits, "GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS": "3"},
        )
        self.assertEqual(
            config.hw_kernel_config.generation_prefill_cuda_graph_max_requests, 2
        )
        self.assertEqual(config.runtime_config.max_generate_batch_size, 2048)

    def test_cascade_is_opt_in_and_cli_overrides_environment(self):
        self.assertFalse(
            self.create_engine().hw_kernel_config.enable_decode_cascade_attention
        )
        self.assertTrue(
            self.create_engine(
                env={"ENABLE_DECODE_CASCADE_ATTENTION": "1"}
            ).hw_kernel_config.enable_decode_cascade_attention
        )
        self.assertFalse(
            self.create_engine(
                ["--enable_decode_cascade_attention", "0"],
                {"ENABLE_DECODE_CASCADE_ATTENTION": "1"},
            ).hw_kernel_config.enable_decode_cascade_attention
        )

    def test_invalid_buckets_are_rejected(self):
        for value in ("0", "1,-1", "1,0", "abc", "1,", "2147483647"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.create_engine(["--decode_capture_config", value])

    def test_decode_capacity_option_remains_removed(self):
        with self.assertRaises(SystemExit):
            self.create_engine(["--decode_cuda_graph_max_batch_size", "8"])


class ServerArgsPyEnvConfigsTest(TestCase):
    """Test that environment variables and command line arguments are correctly set to py_env_configs structure."""

    def test_vit_proxy_health_threshold_default_environment_and_cli(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                server_args.setup_args([]).vit_config.vit_proxy_min_healthy_workers, 0
            )
        with patch.dict(os.environ, {"VIT_PROXY_MIN_HEALTHY_WORKERS": "3"}, clear=True):
            self.assertEqual(
                server_args.setup_args([]).vit_config.vit_proxy_min_healthy_workers, 3
            )
            config = server_args.setup_args(["--vit_proxy_min_healthy_workers", "4"])
            self.assertEqual(config.vit_config.vit_proxy_min_healthy_workers, 4)
            self.assertIn(
                "vit_proxy_min_healthy_workers: 4", config.vit_config.to_string()
            )

    def test_vit_proxy_health_threshold_rejects_invalid_cli_and_environment(self):
        from rtp_llm.server.server_args import server_args

        for value in ("-1", "1.5", "nan", "abc"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {}, clear=True),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                with self.assertRaises(SystemExit):
                    server_args.setup_args(["--vit_proxy_min_healthy_workers", value])
            with (
                self.subTest(env=value),
                patch.dict(
                    os.environ, {"VIT_PROXY_MIN_HEALTHY_WORKERS": value}, clear=True
                ),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                with self.assertRaises(SystemExit):
                    server_args.setup_args([])

    def test_dsv4_mega_moe_public_choices(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            nonse = server_args.setup_args(["--moe_strategy", "mega_moe"])
            fused_se = server_args.setup_args(["--moe_strategy", "mega_moe_se"])
            grouped = server_args.setup_args(["--moe_strategy", "grouped_fp4"])
            local = server_args.setup_args(["--moe_strategy", "local_loop"])
        self.assertEqual(nonse.moe_config.moe_strategy, "mega_moe")
        self.assertEqual(fused_se.moe_config.moe_strategy, "mega_moe_se")
        self.assertEqual(grouped.moe_config.moe_strategy, "grouped_fp4")
        self.assertEqual(local.moe_config.moe_strategy, "local_loop")

    def test_dsv4_single_card_strategy_from_environment(self):
        from rtp_llm.server.server_args import server_args

        for strategy in ("grouped_fp4", "local_loop"):
            with (
                self.subTest(strategy=strategy),
                patch.dict(os.environ, {"MOE_STRATEGY": strategy}, clear=True),
                patch.object(sys, "argv", ["rtp_llm_server"]),
            ):
                configs = server_args.setup_args()
                self.assertEqual(configs.moe_config.moe_strategy, strategy)

    def test_public_no_quant_cpp_choice_uses_correct_spelling(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            configs = server_args.setup_args(["--moe_strategy", "no_quant_cpp"])
            rocm_configs = server_args.setup_args(
                ["--moe_strategy", "rocm_ep_low_latency"]
            )
        self.assertEqual(configs.moe_config.moe_strategy, "no_quant_cpp")
        self.assertEqual(rocm_configs.moe_config.moe_strategy, "rocm_ep_low_latency")

        for unsupported in ("no_auant_cpp",):
            with (
                self.subTest(unsupported=unsupported),
                patch.dict(os.environ, {}, clear=True),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                with self.assertRaises(SystemExit):
                    server_args.setup_args(["--moe_strategy", unsupported])

    def test_dsv4_strategy_choices_reject_invalid_environment(self):
        from rtp_llm.server.server_args import server_args

        for argv in (
            ["rtp_llm_server"],
            ["rtp_llm_server", "--tp_size", "1"],
        ):
            with (
                self.subTest(argv=argv),
                patch.dict(os.environ, {"MOE_STRATEGY": "not_a_strategy"}, clear=True),
                patch.object(sys, "argv", argv),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                with self.assertRaises(SystemExit):
                    server_args.setup_args()

    def test_equal_form_cli_strategy_overrides_environment(self):
        from rtp_llm.server.server_args import server_args

        for env_value in ("mega_moe", "not_a_strategy"):
            with (
                self.subTest(env_value=env_value),
                patch.dict(os.environ, {"MOE_STRATEGY": env_value}, clear=True),
            ):
                configs = server_args.setup_args(["--moe_strategy=local_loop"])
                self.assertEqual(configs.moe_config.moe_strategy, "local_loop")

    def test_abbreviated_cli_option_overrides_environment(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {"MOE_STRATEGY": "mega_moe"}, clear=True):
            configs = server_args.setup_args(["--moe_strat", "local_loop"])

        self.assertEqual(configs.moe_config.moe_strategy, "local_loop")

    def test_internal_backend_registers_moe_choice_before_parser_initialization(self):
        from rtp_llm.server.server_args import server_args

        loaded = False

        def load_backend():
            nonlocal loaded
            if not loaded:
                register_backend_hook(
                    "moe_strategy_choices",
                    lambda parser: next(
                        action
                        for action in parser._actions
                        if "--moe_strategy" in action.option_strings
                    ).choices.append("external_test_strategy"),
                )
                loaded = True
            return True

        with (
            patch.object(backend_registry, "_hooks", {}),
            patch.object(backend_registry, "_started", set()),
            patch.object(backend_registry, "_repeatable", set()),
            patch.object(backend_registry, "_inflight", {}),
            patch.object(backend_registry, "_failures", {}),
            patch.dict(os.environ, {}, clear=True),
            patch.object(
                server_args,
                "ensure_backend_entrypoint_loaded",
                side_effect=load_backend,
            ),
            patch.object(
                backend_registry,
                "ensure_backend_entrypoint_loaded",
                return_value=True,
            ),
        ):
            first_configs = server_args.setup_args(
                ["--moe_strategy", "external_test_strategy"]
            )
            second_configs = server_args.setup_args(
                ["--moe_strategy", "external_test_strategy"]
            )
        self.assertEqual(
            first_configs.moe_config.moe_strategy, "external_test_strategy"
        )
        self.assertEqual(
            second_configs.moe_config.moe_strategy, "external_test_strategy"
        )


class ServerArgsSetTest(TestCase):
    def setUp(self):
        self._environ_backup = os.environ.copy()
        self._argv_backup = sys.argv.copy()
        os.environ.clear()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ_backup)
        sys.argv = self._argv_backup

    def test_allocator_dump_config_requires_secret_and_valid_cooldown(self):
        from rtp_llm.config.py_config_modules import ServerConfig

        config = ServerConfig()
        config.enable_torch_allocator_dump = True
        with self.assertRaisesRegex(ValueError, "auth_token"):
            config.validate_allocator_dump_config()

        config.torch_allocator_dump_auth_token = "secret"
        for cooldown in (-1.0, float("nan"), float("inf"), float("-inf")):
            config.torch_allocator_dump_cooldown_seconds = cooldown
            with (
                self.subTest(cooldown=cooldown),
                self.assertRaisesRegex(ValueError, "finite and non-negative"),
            ):
                config.validate_allocator_dump_config()

        config.torch_allocator_dump_cooldown_seconds = 0
        config.torch_allocator_dump_auth_header = "bad header"
        with self.assertRaisesRegex(ValueError, "valid HTTP header"):
            config.validate_allocator_dump_config()

    def test_graph_capture_bootstrap_pickle_and_trace_json_round_trip(self):
        from rtp_llm.config.model_config import ModelConfig, _apply_model_override_args
        from rtp_llm.ops import HiddenStateCaptureDtype
        from rtp_llm.server.server_args import server_args
        from rtp_llm.telemetry.config import CONFIG_ENV, parse_trace_config

        trace_json = json.dumps(
            {
                "enabled": True,
                "endpoint": "http://127.0.0.1:4318/v1/traces",
                "headers": {"x-test": "round-trip"},
                "sampler_ratio": 0.25,
            }
        )
        for dtype_name in ("bf16", "fp8_e4m3"):
            with (
                self.subTest(dtype=dtype_name),
                patch.dict(
                    os.environ,
                    {
                        CONFIG_ENV: trace_json,
                        "JSON_MODEL_OVERRIDE_ARGS": json.dumps(
                            {
                                "hidden_state_capture_layer_ids": [1],
                                "hidden_state_capture_dtype": (
                                    "fp8_e4m3" if dtype_name == "bf16" else "bf16"
                                ),
                            }
                        ),
                    },
                ),
            ):
                configs = server_args.setup_args(
                    [
                        "--enable_cuda_graph",
                        "1",
                        "--generation_prefill_cuda_graph_max_requests",
                        "3",
                        "--max_context_batch_size",
                        "3",
                        "--generation_prefill_capture_config",
                        "32,64",
                        "--json_model_override_args",
                        json.dumps(
                            {
                                "hidden_state_capture_layer_ids": [2, 0],
                                "hidden_state_capture_dtype": dtype_name,
                            }
                        ),
                    ]
                )
                # ModelConfig has no pickle contract; transport the existing
                # bootstrap inputs and apply them through the production path.
                hw_config, model_args, restored_trace_json = pickle.loads(
                    pickle.dumps(
                        (
                            configs.py_hw_kernel_config,
                            configs.model_args,
                            os.environ[CONFIG_ENV],
                        )
                    )
                )
                model_config = ModelConfig()
                model_config.num_layers = 4
                _apply_model_override_args(model_config, model_args)
                self.assertEqual(model_config.hidden_state_capture_layer_ids, [2, 0])
                self.assertEqual(
                    model_config.hidden_state_capture_dtype,
                    HiddenStateCaptureDtype.__members__[dtype_name.upper()],
                )
                self.assertTrue(hw_config.enable_cuda_graph)
                self.assertEqual(
                    hw_config.generation_prefill_cuda_graph_max_requests, 3
                )
                self.assertEqual(
                    hw_config.generation_prefill_capture_token_buckets, [32, 64]
                )
                trace_config = parse_trace_config(restored_trace_json)
                self.assertEqual(trace_config, parse_trace_config(trace_json))
                self.assertTrue(trace_config.enabled)
                self.assertEqual(trace_config.sampler_ratio, 0.25)

    def test_invalid_cp_all_gather_impl_is_rejected(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            str2_cp_all_gather_impl("fuse")

    def test_grammar_sandbox_memory_default_and_overrides(self):
        from rtp_llm.config.py_config_modules import GrammarAdmissionConfig
        from rtp_llm.server.server_args.server_args import setup_args

        self.assertEqual(GrammarAdmissionConfig().sandbox_process_memory_limit_mb, 8192)
        flag = "--grammar_admission_sandbox_process_memory_limit_mb"
        override = {"GRAMMAR_ADMISSION_SANDBOX_PROCESS_MEMORY_LIMIT_MB": "4096"}
        for env, cli, expected in (
            ({}, [], 8192),
            (override, [], 4096),
            (override, [flag, "16384"], 16384),
            ({}, [flag, "0"], 0),
        ):
            with self.subTest(env=env, cli=cli), patch.dict(os.environ, env, clear=True):
                admission = setup_args(cli).grammar_admission_config
                self.assertEqual(admission.sandbox_process_memory_limit_mb, expected)

    def test_env_vars_set_to_py_env_configs(self):
        """Test that environment variables are correctly set to py_env_configs."""
        # Set environment variables
        os.environ["MODEL_TYPE"] = "qwen"
        os.environ["CHECKPOINT_PATH"] = "/path/to/checkpoint"
        os.environ["ACT_TYPE"] = "BF16"
        os.environ["TP_SIZE"] = "4"
        os.environ["DP_SIZE"] = "2"
        os.environ["WORLD_SIZE"] = "8"
        os.environ["CONCURRENCY_LIMIT"] = "64"
        os.environ["MAX_CONTEXT_BATCH_SIZE"] = "32"
        os.environ["MAX_BATCH_TOKENS_WITHOUT_CACHE"] = "2048"
        os.environ["MAX_BATCH_KV_LEN"] = "16384"
        os.environ["CP_FORCE_SINGLE_PREFILL"] = "0"
        os.environ["PREFILL_CHUNK_SIZE"] = "256"
        os.environ["WARM_UP"] = "1"
        os.environ["MAX_SEQ_LEN"] = "4096"
        os.environ["REMOTE_JIT_DIR"] = "dfs://bucket/jit/cache"
        os.environ["FRONTEND_PRE_STOP_DRAIN_SECONDS"] = "2.5"
        os.environ["DASH_SC_GRPC_PRE_STOP_DRAIN_SECONDS"] = "9"
        os.environ["RTP_LLM_ENABLE_TORCH_ALLOCATOR_DUMP"] = "true"
        os.environ["RTP_LLM_TORCH_ALLOCATOR_DUMP_AUTH_TOKEN"] = "test-secret"
        os.environ["RTP_LLM_TORCH_ALLOCATOR_DUMP_AUTH_HEADER"] = "X-Test-Dump-Token"
        os.environ["RTP_LLM_TORCH_ALLOCATOR_DUMP_COOLDOWN_SECONDS"] = "30"
        os.environ["LOADER_RECYCLE_HANDLES"] = "false"
        os.environ["MOE_PURE_TP_PRESHARD"] = "true"
        os.environ["RTP_CP_IMPL"] = "FUSED"
        os.environ["MM_IMAGE_MAX_FILE_SIZE_KB"] = "2048"
        os.environ["MM_VIDEO_MAX_FILE_SIZE_KB"] = "4096"
        os.environ["THINK_MODE"] = "adaptive"
        os.environ["DISABLE_FLASHINFER_HYBRID_PREFILL"] = "1"
        os.environ["ENABLE_CUDA_GRAPH"] = "1"
        os.environ["GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS"] = "4"
        os.environ["GENERATION_PREFILL_CAPTURE_CONFIG"] = "64,128,256"
        os.environ["OUTPUT_DISPATCHER_WORKER_COUNT"] = "3"

        sys.argv = ["prog"]

        # Import and setup args
        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        # Verify model_args
        self.assertEqual(py_env_configs.model_args.model_type, "qwen")
        self.assertEqual(py_env_configs.model_args.ckpt_path, "/path/to/checkpoint")
        self.assertEqual(py_env_configs.model_args.act_type, "BF16")

        # Verify parallelism_config
        self.assertEqual(py_env_configs.parallelism_config.tp_size, 4)
        self.assertEqual(py_env_configs.parallelism_config.dp_size, 2)
        self.assertEqual(py_env_configs.parallelism_config.world_size, 8)
        self.assertEqual(
            py_env_configs.prefill_cp_config.all_gather_impl, CPAllGatherImpl.FUSED
        )

        # Verify concurrency_config
        self.assertEqual(py_env_configs.concurrency_config.concurrency_limit, 64)

        restored_pd_config = pickle.loads(
            pickle.dumps(py_env_configs.pd_separation_config)
        )
        self.assertEqual(
            restored_pd_config.__getstate__(),
            py_env_configs.pd_separation_config.__getstate__(),
        )

        # Verify fifo_scheduler_config
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_context_batch_size,
            32,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache,
            2048,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.prefill_chunk_size,
            256,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.cp_force_single_prefill,
            False,
        )
        restored_fifo_config = pickle.loads(
            pickle.dumps(py_env_configs.runtime_config.fifo_scheduler_config)
        )
        self.assertEqual(restored_fifo_config.max_batch_tokens_without_cache, 2048)
        self.assertEqual(restored_fifo_config.prefill_chunk_size, 256)
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_batch_kv_len,
            16384,
        )
        self.assertEqual(restored_fifo_config.max_batch_kv_len, 16384)
        # Old pickles carry only the two original slots; every field added later
        # must fall back to its default instead of raising.
        fifo_config_type = type(py_env_configs.runtime_config.fifo_scheduler_config)
        legacy_fifo_config = fifo_config_type.__new__(fifo_config_type)
        legacy_fifo_config.__setstate__((32, 8192))
        self.assertEqual(legacy_fifo_config.max_context_batch_size, 32)
        self.assertEqual(legacy_fifo_config.max_batch_tokens_size, 8192)
        self.assertEqual(legacy_fifo_config.max_inited_kv_cache_streams, 0)
        self.assertEqual(legacy_fifo_config.max_batch_tokens_without_cache, 0)
        seven_slot_fifo_config = fifo_config_type.__new__(fifo_config_type)
        seven_slot_fifo_config.__setstate__((32, 8192, "ratio", "2", False, 16, 2048))
        self.assertEqual(seven_slot_fifo_config.max_batch_tokens_without_cache, 2048)
        self.assertEqual(seven_slot_fifo_config.prefill_chunk_size, 0)
        self.assertEqual(seven_slot_fifo_config.max_batch_kv_len, 0)
        eight_slot_fifo_config = fifo_config_type.__new__(fifo_config_type)
        eight_slot_fifo_config.__setstate__(
            (32, 8192, "ratio", "2", False, 16, 2048, 256)
        )
        self.assertEqual(eight_slot_fifo_config.prefill_chunk_size, 256)
        self.assertEqual(eight_slot_fifo_config.max_batch_kv_len, 0)

        for single_prefill in (False, True):
            current_fifo_config = fifo_config_type()
            current_fifo_config.force_single_prefill = single_prefill
            current_fifo_config.max_batch_kv_len = 16384
            restored = pickle.loads(pickle.dumps(current_fifo_config))
            self.assertEqual(restored.force_single_prefill, single_prefill)
            self.assertEqual(restored.max_batch_kv_len, 16384)
        for slot, single_prefill, kv_limit in (
            (False, False, 0),
            (True, True, 0),
            (0, False, 0),
            (1, False, 1),
            (16384, False, 16384),
        ):
            with self.subTest(legacy_fifo_slot=slot):
                restored = fifo_config_type.__new__(fifo_config_type)
                restored.__setstate__(
                    (32, 8192, "ratio", "2", False, 16, 2048, 256, slot)
                )
                self.assertEqual(restored.force_single_prefill, single_prefill)
                self.assertEqual(restored.max_batch_kv_len, kv_limit)

        # Verify frontend and DashSc pre-stop windows are configured independently.
        self.assertEqual(
            py_env_configs.server_config.frontend_pre_stop_drain_seconds, 2.5
        )
        self.assertEqual(
            py_env_configs.server_config.dash_sc_grpc_pre_stop_drain_seconds, 9.0
        )
        self.assertTrue(py_env_configs.server_config.enable_torch_allocator_dump)
        self.assertEqual(
            py_env_configs.server_config.torch_allocator_dump_auth_token,
            "test-secret",
        )
        self.assertEqual(
            py_env_configs.server_config.torch_allocator_dump_auth_header,
            "X-Test-Dump-Token",
        )
        self.assertEqual(
            py_env_configs.server_config.torch_allocator_dump_cooldown_seconds,
            30.0,
        )
        self.assertNotIn("test-secret", py_env_configs.server_config.to_string())

        # Verify runtime_config (warm_up is now in RuntimeConfig)
        self.assertEqual(py_env_configs.runtime_config.warm_up, True)  # bool in C++
        self.assertEqual(py_env_configs.runtime_config.warm_up_with_loss, False)
        self.assertEqual(py_env_configs.runtime_config.model_warm_up, True)

        # Verify load_config: the flag came from LOADER_RECYCLE_HANDLES=false.
        self.assertFalse(py_env_configs.load_config.loader_recycle_handles)
        # MOE_PURE_TP_PRESHARD=true explicitly enables the opt-in path.
        self.assertTrue(py_env_configs.load_config.moe_pure_tp_preshard)
        # Note: max_seq_len is in ModelConfig, not RuntimeConfig or EngineConfig
        # It will be set when ModelConfig is created from model_args
        self.assertEqual(py_env_configs.vit_config.mm_image_max_file_size_kb, 2048)
        self.assertEqual(py_env_configs.vit_config.mm_video_max_file_size_kb, 4096)
        self.assertEqual(py_env_configs.generate_env_config.think_mode, "adaptive")
        self.assertEqual(
            py_env_configs.jit_config.remote_jit_dir,
            "dfs://bucket/jit/cache",
        )

        # Verify disable_flashinfer_hybrid_prefill
        self.assertTrue(py_env_configs.fmha_config.disable_flashinfer_hybrid_prefill)
        self.assertEqual(
            py_env_configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
            [64, 128, 256],
        )
        self.assertTrue(py_env_configs.py_hw_kernel_config.enable_cuda_graph)
        self.assertEqual(
            py_env_configs.py_hw_kernel_config.generation_prefill_cuda_graph_max_requests,
            4,
        )
        self.assertEqual(
            py_env_configs.runtime_config.output_dispatcher_worker_count, 3
        )

    def test_cmd_args_set_to_py_env_configs(self):
        """Test that command line arguments are correctly set to py_env_configs."""
        sys.argv = [
            "prog",
            "--model_type",
            "llama",
            "--checkpoint_path",
            "/path/to/llama/checkpoint",
            "--act_type",
            "FP16",
            "--tp_size",
            "8",
            "--dp_size",
            "4",
            "--world_size",
            "32",
            "--concurrency_limit",
            "128",
            "--max_context_batch_size",
            "64",
            "--max_batch_tokens_without_cache",
            "4096",
            "--max_batch_kv_len",
            "32768",
            "--prefill_chunk_size",
            "512",
            "--cp_force_single_prefill",
            "false",
            "--max_inited_kv_cache_streams",
            "16",
            "--warm_up",
            "0",
            "--cache_store_rdma_io_thread_count",
            "4",
            "--cache_store_rdma_worker_thread_count",
            "2",
            "--enable_flashinfer_trtllm_gen",
            "false",
            "--enable_flashinfer_trt_fmha_v2",
            "false",
            "--enable_paged_flashinfer_trt_fmha_v2",
            "false",
            "--disable_flashinfer_native",
            "true",
            "--disable_flashinfer_hybrid_prefill",
            "true",
            "--output_dispatcher_worker_count",
            "4",
            "--cp_all_gather_impl",
            "legacy",
            # Note: max_seq_len is in ModelConfig, not ModelArgs
            # It will be set when ModelConfig is created from model_args
        ]

        # Import and setup args
        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        # Verify model_args
        self.assertEqual(py_env_configs.model_args.model_type, "llama")
        self.assertEqual(
            py_env_configs.model_args.ckpt_path, "/path/to/llama/checkpoint"
        )
        self.assertEqual(py_env_configs.model_args.act_type, "FP16")

        # Verify parallelism_config
        self.assertEqual(py_env_configs.parallelism_config.tp_size, 8)
        self.assertEqual(py_env_configs.parallelism_config.dp_size, 4)
        self.assertEqual(py_env_configs.parallelism_config.world_size, 32)
        self.assertEqual(
            py_env_configs.prefill_cp_config.all_gather_impl, CPAllGatherImpl.LEGACY
        )

        # Verify concurrency_config
        self.assertEqual(py_env_configs.concurrency_config.concurrency_limit, 128)

        # Verify fifo_scheduler_config
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_context_batch_size,
            64,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache,
            4096,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.prefill_chunk_size,
            512,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.cp_force_single_prefill,
            False,
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_inited_kv_cache_streams,
            16,
        )

        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_batch_kv_len,
            32768,
        )
        # Verify runtime_config (warm_up is now in RuntimeConfig)
        self.assertEqual(py_env_configs.runtime_config.warm_up, False)  # bool in C++
        self.assertEqual(py_env_configs.runtime_config.warm_up_with_loss, False)
        self.assertEqual(py_env_configs.runtime_config.model_warm_up, True)

        # Pins the shipped defaults: neither env nor argv sets the flags here.
        self.assertTrue(py_env_configs.load_config.loader_recycle_handles)
        self.assertFalse(py_env_configs.load_config.moe_pure_tp_preshard)
        # Note: max_seq_len is in ModelConfig, not RuntimeConfig or EngineConfig
        # It will be set when ModelConfig is created from model_args

        # Verify cache_store_config
        self.assertEqual(py_env_configs.cache_store_config.rdma_io_thread_count, 4)
        self.assertEqual(py_env_configs.cache_store_config.rdma_worker_thread_count, 2)

        # Verify fmha_config
        self.assertFalse(py_env_configs.fmha_config.enable_flashinfer_trtllm_gen)
        self.assertFalse(py_env_configs.fmha_config.enable_flashinfer_trt_fmha_v2)
        self.assertFalse(py_env_configs.fmha_config.enable_paged_flashinfer_trt_fmha_v2)
        self.assertTrue(py_env_configs.fmha_config.disable_flashinfer_native)
        self.assertTrue(py_env_configs.fmha_config.disable_flashinfer_hybrid_prefill)
        self.assertEqual(
            py_env_configs.py_hw_kernel_config.generation_prefill_cuda_graph_max_requests,
            1,
        )
        self.assertEqual(
            py_env_configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
            HWKernelConfig().generation_prefill_capture_token_buckets,
        )
        self.assertEqual(
            py_env_configs.runtime_config.output_dispatcher_worker_count, 4
        )

    def test_generation_prefill_cuda_graph_cli_binding_and_validation(self):
        from argparse import ArgumentTypeError

        from rtp_llm.config.engine_config import EngineConfig
        from rtp_llm.config.model_config import (
            ModelConfig,
            get_task_type_from_ckpt_path,
        )
        from rtp_llm.server.server_args import hw_kernel_group_args, server_args

        def resolved_task_type(configs, checkpoint_path=""):
            # Mirror build_model_config(): explicit task strings are normalized
            # by ModelConfig, while an unset task may be inferred from the
            # checkpoint layout or the legacy embedding switch.
            resolved = get_task_type_from_ckpt_path(
                configs.model_args.task_type,
                checkpoint_path,
                configs.embedding_config,
            )
            model_config = ModelConfig()
            model_config.task_type = resolved
            return model_config.task_type

        def validate_resolved_config(configs, task_type=None, engine_config=None):
            if engine_config is None:
                engine_config = EngineConfig.create(configs)
            hw_kernel_group_args.validate_hw_kernel_group_args(
                engine_config.hw_kernel_config,
                max_context_batch_size=(
                    engine_config.runtime_config.fifo_scheduler_config.max_context_batch_size
                ),
                concurrency_limit=engine_config.concurrency_config.concurrency_limit,
                role_type=engine_config.parallelism_config.role_type,
                speculative_type=engine_config.sp_config.type,
                task_type=(
                    resolved_task_type(configs) if task_type is None else task_type
                ),
            )

        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "1",
                "--generation_prefill_cuda_graph_max_requests",
                "3",
                "--max_context_batch_size",
                "3",
                "--generation_prefill_capture_config",
                "7,19,31",
            ]
        )
        self.assertTrue(configs.py_hw_kernel_config.enable_cuda_graph)
        self.assertEqual(
            configs.py_hw_kernel_config.generation_prefill_cuda_graph_max_requests, 3
        )
        self.assertEqual(
            configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
            [7, 19, 31],
        )
        validate_resolved_config(configs)

        # The shipped defaults are internally usable: the default reachable
        # context capacity is one, so enabling only the master switch and a
        # capture bucket must not fail startup.
        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "1",
                "--generation_prefill_capture_config",
                "64",
            ]
        )
        self.assertEqual(
            configs.py_hw_kernel_config.generation_prefill_cuda_graph_max_requests,
            1,
        )
        validate_resolved_config(configs)

        # These processes/wrappers do not own the optional normal-generation
        # prefill runner. A deployment-wide retained config must not constrain
        # their scheduler capacity.
        non_owner_modes = {
            "prefill_role": (["--role_type", "PREFILL"], TaskType.LANGUAGE_MODEL),
            "decode_role": (["--role_type", "DECODE"], TaskType.LANGUAGE_MODEL),
            "frontend_role": (["--role_type", "FRONTEND"], TaskType.LANGUAGE_MODEL),
            "embedding_prefill": (["--embedding_model", "1"], TaskType.DENSE_EMBEDDING),
        }
        for mode, (mode_args, task_type) in non_owner_modes.items():
            with self.subTest(mode=mode):
                configs = server_args.setup_args(
                    [
                        "--enable_cuda_graph",
                        "1",
                        "--generation_prefill_cuda_graph_max_requests",
                        "8",
                        "--max_context_batch_size",
                        "1",
                        "--concurrency_limit",
                        "1",
                        "--generation_prefill_capture_config",
                        "64",
                        *mode_args,
                    ]
                )
                self.assertEqual(
                    configs.py_hw_kernel_config.generation_prefill_cuda_graph_max_requests,
                    8,
                )
                validate_resolved_config(configs, task_type=task_type)

        # P/D roles ignore retained generation-prefill configuration with or
        # without speculative execution, including its capacity constraints.
        for role_type in ("PREFILL", "DECODE"):
            for speculative_type in (None, "mtp", "dspark"):
                with self.subTest(
                    role_type=role_type, speculative_type=speculative_type
                ):
                    mode_args = ["--role_type", role_type]
                    if speculative_type is not None:
                        mode_args.extend(["--sp_type", speculative_type])
                    configs = server_args.setup_args(
                        [
                            "--enable_cuda_graph",
                            "1",
                            "--generation_prefill_capture_config",
                            "64",
                            "--generation_prefill_cuda_graph_max_requests",
                            "8",
                            "--max_context_batch_size",
                            "1",
                            "--concurrency_limit",
                            "1",
                            *mode_args,
                        ]
                    )
                    validate_resolved_config(configs)

        # Parsing preserves both options so NormalEngine can reject the PDFUSION
        # combination in C++. This is not a successful-service-startup test:
        # the constructor rejection is covered by NormalEngineTest.
        for speculative_type in ("mtp", "dspark"):
            with self.subTest(deferred_cpp_conflict=speculative_type):
                configs = server_args.setup_args(
                    [
                        "--enable_cuda_graph",
                        "1",
                        "--generation_prefill_capture_config",
                        "64",
                        "--sp_type",
                        speculative_type,
                    ]
                )
                engine_config = EngineConfig.create(configs)
                self.assertTrue(engine_config.hw_kernel_config.enable_cuda_graph)
                self.assertEqual(
                    engine_config.hw_kernel_config.generation_prefill_capture_token_buckets,
                    [64],
                )
                self.assertNotEqual(
                    engine_config.sp_config.type,
                    hw_kernel_group_args.SpeculativeType.NONE,
                )
                validate_resolved_config(configs, engine_config=engine_config)

        # Exercise the role passed by the standalone ViT launcher after role
        # selection. Deployment-wide ViT separation alone leaves the PD role intact.
        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "1",
                "--generation_prefill_cuda_graph_max_requests",
                "8",
                "--max_context_batch_size",
                "1",
                "--concurrency_limit",
                "1",
                "--generation_prefill_capture_config",
                "64",
                "--vit_separation",
                "1",
                "--role_type",
                "VIT",
            ]
        )
        engine_config = EngineConfig.create(configs)
        self.assertEqual(engine_config.parallelism_config.role_type, RoleType.VIT)
        validate_resolved_config(
            configs,
            task_type=TaskType.LANGUAGE_MODEL,
            engine_config=engine_config,
        )

        # Explicit non-language tasks and checkpoint-inferred sentence
        # transformers both create embedding wrappers, not the secondary
        # generation-prefill runner.
        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "1",
                "--generation_prefill_cuda_graph_max_requests",
                "8",
                "--max_context_batch_size",
                "1",
                "--concurrency_limit",
                "1",
                "--generation_prefill_capture_config",
                "64",
                "--task_type",
                "SEQ_CLASSIFICATION",
            ]
        )
        explicit_task_type = resolved_task_type(configs)
        self.assertEqual(explicit_task_type, TaskType.SEQ_CLASSIFICATION)
        validate_resolved_config(configs, task_type=explicit_task_type)

        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "1",
                "--generation_prefill_cuda_graph_max_requests",
                "8",
                "--max_context_batch_size",
                "1",
                "--concurrency_limit",
                "1",
                "--generation_prefill_capture_config",
                "64",
            ]
        )
        with tempfile.TemporaryDirectory() as checkpoint_path:
            Path(checkpoint_path, "modules.json").write_text(
                '[{"type": "sentence_transformers.models.Transformer"}]',
                encoding="utf-8",
            )
            inferred_task_type = resolved_task_type(configs, checkpoint_path)
        self.assertEqual(inferred_task_type, TaskType.DENSE_EMBEDDING)
        validate_resolved_config(configs, task_type=inferred_task_type)

        self.assertEqual(
            hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_CAPTURE_TOKENS,
            HWKernelConfig.generation_prefill_cuda_graph_max_capture_tokens,
        )
        self.assertEqual(
            hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_CAPTURE_BUCKETS,
            HWKernelConfig.generation_prefill_cuda_graph_max_capture_buckets,
        )
        self.assertEqual(
            hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS_LIMIT,
            HWKernelConfig.generation_prefill_cuda_graph_max_requests_limit,
        )
        for invalid_max_requests in (
            "0",
            "-1",
            str(
                hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS_LIMIT
                + 1
            ),
            str(hw_kernel_group_args.CPP_INT_MAX),
            str(hw_kernel_group_args.CPP_INT_MAX + 1),
        ):
            with self.subTest(invalid_max_requests=invalid_max_requests):
                with self.assertRaises(ArgumentTypeError):
                    hw_kernel_group_args._generation_prefill_cuda_graph_max_requests(
                        invalid_max_requests
                    )
        self.assertEqual(
            hw_kernel_group_args._generation_prefill_cuda_graph_max_requests(
                str(
                    hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS_LIMIT
                )
            ),
            hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS_LIMIT,
        )
        overflow_value = str(
            hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS_LIMIT + 1
        )
        with self.assertRaises(SystemExit):
            server_args.setup_args(
                ["--generation_prefill_cuda_graph_max_requests", overflow_value]
            )
        with patch.dict(
            os.environ,
            {"GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS": overflow_value},
            clear=True,
        ):
            with self.assertRaises(SystemExit):
                server_args.setup_args([])

        # A retained child configuration must not block rollback through the
        # master switch, even when the active scheduler capacity is smaller.
        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "0",
                "--generation_prefill_cuda_graph_max_requests",
                "8",
                "--max_context_batch_size",
                "1",
                "--concurrency_limit",
                "1",
                "--generation_prefill_capture_config",
                "64,128",
            ]
        )
        self.assertFalse(configs.py_hw_kernel_config.enable_cuda_graph)
        self.assertEqual(
            configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
            [64, 128],
        )
        validate_resolved_config(configs)
        with patch.dict(
            os.environ,
            {
                "ENABLE_CUDA_GRAPH": "0",
                "GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS": "8",
                "GENERATION_PREFILL_CAPTURE_CONFIG": "64,128",
                "MAX_CONTEXT_BATCH_SIZE": "1",
                "CONCURRENCY_LIMIT": "1",
            },
            clear=True,
        ):
            configs = server_args.setup_args([])
        self.assertFalse(configs.py_hw_kernel_config.enable_cuda_graph)
        self.assertEqual(
            configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
            [64, 128],
        )

        max_requests_boundary = str(
            hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS_LIMIT
        )
        configs = server_args.setup_args(
            [
                "--enable_cuda_graph",
                "1",
                "--generation_prefill_cuda_graph_max_requests",
                max_requests_boundary,
                "--max_context_batch_size",
                max_requests_boundary,
                "--concurrency_limit",
                max_requests_boundary,
                "--generation_prefill_capture_config",
                "64",
            ]
        )
        self.assertEqual(
            configs.py_hw_kernel_config.generation_prefill_cuda_graph_max_requests,
            int(max_requests_boundary),
        )
        validate_resolved_config(configs)

        for capacity_args in (
            ["--max_context_batch_size", "2", "--concurrency_limit", "4"],
            ["--max_context_batch_size", "4", "--concurrency_limit", "2"],
        ):
            with self.subTest(capacity_args=capacity_args):
                configs = server_args.setup_args(
                    [
                        "--enable_cuda_graph",
                        "1",
                        "--generation_prefill_cuda_graph_max_requests",
                        "3",
                        "--generation_prefill_capture_config",
                        "64",
                        *capacity_args,
                    ]
                )
                with self.assertRaisesRegex(
                    ValueError, "reachable context batch capacity"
                ):
                    validate_resolved_config(configs)

        for empty_config in ("", "   \t"):
            with self.subTest(empty_config=empty_config):
                self.assertEqual(
                    hw_kernel_group_args._parse_generation_prefill_capture_config(
                        empty_config
                    ),
                    [],
                )
                configs = server_args.setup_args(
                    ["--generation_prefill_capture_config", empty_config]
                )
                self.assertEqual(
                    configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
                    [],
                )
                with patch.dict(
                    os.environ,
                    {"GENERATION_PREFILL_CAPTURE_CONFIG": empty_config},
                    clear=True,
                ):
                    configs = server_args.setup_args([])
                self.assertEqual(
                    configs.py_hw_kernel_config.generation_prefill_capture_token_buckets,
                    [],
                )
        for invalid_config in (
            "0,32",
            "-1,32",
            f"32,{hw_kernel_group_args.GENERATION_PREFILL_CUDA_GRAPH_MAX_CAPTURE_TOKENS + 1}",
        ):
            with self.subTest(invalid_config=invalid_config):
                with self.assertRaises(ArgumentTypeError):
                    hw_kernel_group_args._parse_generation_prefill_capture_config(
                        invalid_config
                    )

        self.assertEqual(
            hw_kernel_group_args._parse_generation_prefill_capture_config("64:1"),
            list(range(1, 65)),
        )
        with self.assertRaises(ArgumentTypeError):
            hw_kernel_group_args._parse_generation_prefill_capture_config("65:1")

        with self.assertRaises(ArgumentTypeError):
            hw_kernel_group_args._parse_generation_prefill_capture_config(
                ",".join(str(i) for i in range(1, 66))
            )

        for bucket_count, should_pass in ((64, True), (65, False)):
            with tempfile.NamedTemporaryFile(mode="w", delete=False) as config_file:
                config_file.write("\n".join(str(i) for i in range(1, bucket_count + 1)))
                config_path = config_file.name
            try:
                if should_pass:
                    self.assertEqual(
                        hw_kernel_group_args._parse_generation_prefill_capture_config(
                            config_path
                        ),
                        list(range(1, bucket_count + 1)),
                    )
                else:
                    with self.assertRaises(ArgumentTypeError):
                        hw_kernel_group_args._parse_generation_prefill_capture_config(
                            config_path
                        )
            finally:
                os.unlink(config_path)

    def test_generation_prefill_invalid_bucket_preserves_exception_cause(self):
        from argparse import ArgumentTypeError

        from rtp_llm.server.server_args.hw_kernel_group_args import (
            _parse_generation_prefill_capture_config,
        )

        with self.assertRaisesRegex(ArgumentTypeError, "invalid literal") as caught:
            _parse_generation_prefill_capture_config("64,invalid")
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_output_dispatcher_worker_count_boundaries(self):
        from rtp_llm.server.server_args import server_args

        for source in ("cli", "env", "env_only"):
            for value in ("0", "2", "-1", "1.5", "invalid"):
                with self.subTest(source=source, value=value):
                    env = (
                        {"OUTPUT_DISPATCHER_WORKER_COUNT": value}
                        if source != "cli"
                        else {}
                    )
                    args = (
                        ["--output_dispatcher_worker_count", value]
                        if source == "cli"
                        else []
                    )
                    if source == "env_only":
                        args = None
                    with (
                        patch.dict(os.environ, env, clear=True),
                        patch.object(sys, "argv", ["prog"]),
                    ):
                        if value in ("0", "2"):
                            configs = server_args.setup_args(args)
                            self.assertEqual(
                                configs.runtime_config.output_dispatcher_worker_count,
                                int(value),
                            )
                        else:
                            with self.assertRaises(SystemExit):
                                server_args.setup_args(args)

    def test_model_warm_up_env_and_global_master(self):
        os.environ["WARM_UP"] = "0"
        os.environ["WARM_UP_WITH_LOSS"] = "1"
        os.environ["MODEL_WARM_UP"] = "1"
        sys.argv = ["prog"]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        self.assertFalse(py_env_configs.runtime_config.warm_up)
        self.assertTrue(py_env_configs.runtime_config.warm_up_with_loss)
        self.assertTrue(py_env_configs.runtime_config.model_warm_up)
        self.assertEqual(os.environ["WARM_UP"], "0")
        self.assertEqual(os.environ["WARM_UP_WITH_LOSS"], "1")
        self.assertEqual(os.environ["MODEL_WARM_UP"], "1")

    def test_warm_up_with_loss_is_independent_of_model_warm_up(self):
        os.environ["WARM_UP"] = "1"
        os.environ["WARM_UP_WITH_LOSS"] = "1"
        os.environ["MODEL_WARM_UP"] = "0"
        sys.argv = ["prog"]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        self.assertTrue(py_env_configs.runtime_config.warm_up)
        self.assertTrue(py_env_configs.runtime_config.warm_up_with_loss)
        self.assertFalse(py_env_configs.runtime_config.model_warm_up)

        restored_runtime_config = pickle.loads(
            pickle.dumps(py_env_configs.runtime_config)
        )
        self.assertTrue(restored_runtime_config.warm_up)
        self.assertTrue(restored_runtime_config.warm_up_with_loss)
        self.assertFalse(restored_runtime_config.model_warm_up)

    def test_cmd_args_override_env_vars(self):
        """Test that command line arguments override environment variables."""
        # Set environment variables
        os.environ["MODEL_TYPE"] = "qwen"
        os.environ["CHECKPOINT_PATH"] = "/path/to/qwen/checkpoint"
        os.environ["ACT_TYPE"] = "BF16"
        os.environ["TP_SIZE"] = "4"
        os.environ["CONCURRENCY_LIMIT"] = "32"
        os.environ["DISABLE_FLASHINFER_HYBRID_PREFILL"] = "1"

        # Set command line arguments (should override env vars)
        sys.argv = [
            "prog",
            "--model_type",
            "llama",
            "--checkpoint_path",
            "/path/to/llama/checkpoint",
            "--act_type",
            "FP16",
            "--tp_size",
            "8",
            "--concurrency_limit",
            "64",
            "--disable_flashinfer_hybrid_prefill",
            "false",
        ]

        # Import and setup args
        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        # Verify that command line arguments override environment variables
        self.assertEqual(py_env_configs.model_args.model_type, "llama")  # Overridden
        self.assertEqual(
            py_env_configs.model_args.ckpt_path, "/path/to/llama/checkpoint"
        )  # Overridden
        self.assertEqual(py_env_configs.model_args.act_type, "FP16")  # Overridden
        self.assertEqual(py_env_configs.parallelism_config.tp_size, 8)  # Overridden
        self.assertEqual(
            py_env_configs.concurrency_config.concurrency_limit, 64
        )  # Overridden
        self.assertFalse(
            py_env_configs.fmha_config.disable_flashinfer_hybrid_prefill
        )  # Overridden

    def test_mixed_env_and_cmd_args(self):
        """Test mixed environment variables and command line arguments."""
        # Set some environment variables
        os.environ["MODEL_TYPE"] = "qwen"
        os.environ["CHECKPOINT_PATH"] = "/path/to/qwen/checkpoint"
        os.environ["ACT_TYPE"] = "BF16"
        os.environ["DP_SIZE"] = "2"
        os.environ["WORLD_SIZE"] = "8"

        # Set some command line arguments
        sys.argv = [
            "prog",
            "--tp_size",
            "4",
            "--concurrency_limit",
            "64",
            "--max_context_batch_size",
            "32",
        ]

        # Import and setup args
        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        # Verify values from environment variables
        self.assertEqual(py_env_configs.model_args.model_type, "qwen")
        self.assertEqual(
            py_env_configs.model_args.ckpt_path, "/path/to/qwen/checkpoint"
        )
        self.assertEqual(py_env_configs.model_args.act_type, "BF16")
        self.assertEqual(py_env_configs.parallelism_config.dp_size, 2)
        self.assertEqual(py_env_configs.parallelism_config.world_size, 8)

        # Verify values from command line arguments
        self.assertEqual(py_env_configs.parallelism_config.tp_size, 4)
        self.assertEqual(py_env_configs.concurrency_config.concurrency_limit, 64)
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.max_context_batch_size,
            32,
        )

        # Not set via env or cmd args: verify the default value
        self.assertTrue(py_env_configs.fmha_config.disable_flashinfer_hybrid_prefill)

    def test_batch_decode_scheduler_config(self):
        """Test that batch_decode_scheduler_config is correctly set."""
        sys.argv = [
            "prog",
            "--use_batch_decode_scheduler",
            "1",
            "--batch_decode_scheduler_batch_size",
            "16",
            "--batch_decode_scheduler_warmup_type",
            "1",
        ]

        # Import and setup args
        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        # Verify batch_decode_scheduler_config
        self.assertEqual(py_env_configs.runtime_config.use_batch_decode_scheduler, True)
        self.assertEqual(
            py_env_configs.runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size,
            16,
        )
        self.assertEqual(
            py_env_configs.runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type,
            1,
        )

        # Verify it's also set in the C++ binding object
        runtime_config = py_env_configs.runtime_config
        self.assertEqual(runtime_config.use_batch_decode_scheduler, True)
        self.assertEqual(
            runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size,
            16,
        )
        self.assertEqual(
            runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type,
            1,
        )

    def test_pdfusion_scheduler_mode_config(self):
        """Test that pdfusion_scheduler_mode is opt-in and decode_prefill_ratio is configurable."""
        sys.argv = ["prog"]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode,
            "",
        )

        sys.argv = [
            "prog",
            "--pdfusion_scheduler_mode",
            "ratio",
            "--decode_prefill_ratio",
            "1/3",
        ]
        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode,
            "ratio",
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.decode_prefill_ratio,
            "1/3",
        )

        sys.argv = [
            "prog",
            "--pdfusion_scheduler_mode",
            "ratio",
            "--decode_prefill_ratio",
            "0",
        ]
        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode,
            "ratio",
        )
        self.assertEqual(
            py_env_configs.runtime_config.fifo_scheduler_config.decode_prefill_ratio,
            "0",
        )

    def test_pdfusion_scheduler_mode_rejects_unknown_value(self):
        """Test that pdfusion_scheduler_mode only accepts fixed scheduler patterns."""
        sys.argv = ["prog", "--pdfusion_scheduler_mode", "ratioo"]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        with self.assertRaises(SystemExit):
            rtp_llm.server.server_args.server_args.setup_args()

    def test_kv_cache_event_env_vars_bind_to_config(self):
        for env_name, _, raw_value, _ in KV_CACHE_EVENT_ENV_CASES:
            os.environ[env_name] = raw_value
        # Exercise the mixed CLI + environment path rather than argparse's
        # environment-to-argv fallback.
        sys.argv = ["prog", "--model_type", "qwen"]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        for _, field_name, _, expected_value in KV_CACHE_EVENT_ENV_CASES:
            with self.subTest(field_name=field_name):
                self.assertEqual(
                    expected_value,
                    getattr(py_env_configs.kv_cache_config, field_name),
                )

    def test_kv_cache_event_env_vars_bind_in_pure_env_mode(self):
        os.environ["MODEL_TYPE"] = "qwen"
        for case in KV_CACHE_EVENT_ENV_CASES:
            os.environ[case.env_name] = case.raw_value
        sys.argv = ["prog"]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        for case in KV_CACHE_EVENT_ENV_CASES:
            with self.subTest(field_name=case.field_name):
                self.assertEqual(
                    case.expected_value,
                    getattr(py_env_configs.kv_cache_config, case.field_name),
                )

    def test_kv_cache_event_cli_rejects_unknown_publisher_type(self):
        sys.argv = [
            "prog",
            "--model_type",
            "qwen",
            "--kv_cache_event_publisher_type",
            "KVCM",
        ]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        with self.assertRaises(SystemExit):
            rtp_llm.server.server_args.server_args.setup_args()

    def test_gpu_batch_vit_args_parse(self):
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.server.server_args.server_args import (
            EnvArgumentParser,
            init_all_group_args,
        )

        parser = EnvArgumentParser(description="test")
        cfg = PyEnvConfigs()
        parser.set_root_config(cfg)
        init_all_group_args(parser, cfg)
        parser.parse_args(["--gpu_batch_wait_ms", "500", "--gpu_max_batch_size", "8"])
        self.assertEqual(cfg.vit_config.gpu_max_batch_size, 8)
        self.assertEqual(cfg.vit_config.gpu_batch_wait_ms, 500)

    def test_oss_endpoint_rewrite_environment_and_cli(self):
        from rtp_llm.config.py_config_modules import VitConfig
        from rtp_llm.server.server_args.server_args import EnvArgumentParser
        from rtp_llm.server.server_args.vit_group_args import init_vit_group_args

        config = VitConfig()
        parser = EnvArgumentParser()
        parser.set_root_config(config)
        init_vit_group_args(parser, config)
        with patch.dict(os.environ, {"ENABLE_OSS_INTERNAL_ENDPOINT_REWRITE": "0"}):
            parser.parse_args([])
            self.assertFalse(config.enable_oss_internal_endpoint_rewrite)
            self.assertFalse(
                pickle.loads(pickle.dumps(config)).enable_oss_internal_endpoint_rewrite
            )
            parser.parse_args(["--enable_oss_internal_endpoint_rewrite", "1"])
            self.assertTrue(config.enable_oss_internal_endpoint_rewrite)

    def test_repetition_detection_config(self):
        """Test that repetition detection args bind to PyEnvConfigs."""
        sys.argv = [
            "prog",
            "--tool_call_loop_threshold",
            "7",
            "--tool_call_loop_begin_marker",
            "<tool_call>",
            "--tool_call_loop_end_marker",
            "</tool_call>",
        ]

        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        py_env_configs = rtp_llm.server.server_args.server_args.setup_args()

        cfg = py_env_configs.repetition_detection_config
        self.assertEqual(cfg.tool_call_loop_threshold, 7)
        self.assertEqual(cfg.tool_call_loop_begin_marker, "<tool_call>")
        self.assertEqual(cfg.tool_call_loop_end_marker, "</tool_call>")

    def test_output_repetition_max_period_cli_boundaries(self):
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.server.server_args.repetition_detection_group_args import (
            MAX_OUTPUT_REPETITION_PERIOD,
            init_repetition_detection_group_args,
        )
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        def parse_period(value: int):
            configs = PyEnvConfigs()
            parser = EnvArgumentParser()
            parser.set_root_config(configs)
            init_repetition_detection_group_args(
                parser, configs.repetition_detection_config
            )
            parser.parse_args(["--output_repetition_max_period", str(value)])
            return configs.repetition_detection_config.output_repetition_max_period

        self.assertEqual(parse_period(0), 1)
        self.assertEqual(parse_period(-7), 1)
        self.assertEqual(
            parse_period(MAX_OUTPUT_REPETITION_PERIOD),
            MAX_OUTPUT_REPETITION_PERIOD,
        )
        with self.assertRaises(SystemExit):
            parse_period(MAX_OUTPUT_REPETITION_PERIOD + 1)

    def test_dash_sc_default_allows_large_requests_on_both_ends(self):
        from rtp_llm.server.server_args.grpc_group_args import (
            default_dash_sc_grpc_config_json,
        )

        config = json.loads(default_dash_sc_grpc_config_json())
        expected = 1024 * 1024 * 1024
        self.assertEqual(
            config["client_config"]["grpc.max_receive_message_length"], expected
        )
        self.assertEqual(
            config["server_config"]["grpc.max_receive_message_length"], expected
        )


class ServerArgsGrammarConfigTest(TestCase):
    """Cover every CLI-wired field on GrammarConfig (--grammar_* /
    --constrained_json_*): default values and CLI binding."""

    def setUp(self):
        environ_backup = os.environ.copy()
        argv_backup = sys.argv.copy()

        # Register restoration BEFORE mutating global state so it runs even if
        # setUp itself (or _setup) raises — a bare tearDown would be skipped on a
        # setUp failure and leave os.environ cleared for the rest of the suite.
        def _restore():
            os.environ.clear()
            os.environ.update(environ_backup)
            sys.argv = argv_backup

        self.addCleanup(_restore)

        os.environ.clear()
        sys.argv = ["prog"]

    def _setup(self):
        import rtp_llm.server.server_args.server_args

        importlib.reload(rtp_llm.server.server_args.server_args)
        return rtp_llm.server.server_args.server_args.setup_args()

    def test_grammar_defaults(self):
        """All fields match defaults when no input is given.
        Regression guard for the wiring in init_grammar_group_args."""
        py_env_configs = self._setup()
        g = py_env_configs.grammar_config

        self.assertEqual(g.constrained_json_disable_any_whitespace, False)
        self.assertEqual(g.terminate_without_stop_token, False)
        self.assertEqual(g.num_workers, 0)
        self.assertEqual(g.compile_timeout_ms, 2000)
        self.assertEqual(g.compile_concurrency, 1)
        self.assertEqual(g.compile_queue_size, 2)
        self.assertEqual(g.compiler_cache_bytes, 2 * 1024 * 1024 * 1024)

    def test_grammar_parser_defaults_override_config_initial_values(self):
        """The CLI declaration is the source of truth for grammar defaults."""
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.server.server_args.grammar_group_args import (
            init_grammar_group_args,
        )
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        cfgs = PyEnvConfigs()
        g = cfgs.grammar_config
        g.constrained_json_disable_any_whitespace = True
        g.terminate_without_stop_token = True
        g.num_workers = 17
        g.compile_timeout_ms = 1
        g.compile_concurrency = 2
        g.compile_queue_size = 3
        g.compiler_cache_bytes = 1

        parser = EnvArgumentParser()
        parser.set_root_config(cfgs)
        init_grammar_group_args(parser, g, cfgs.grammar_admission_config)
        parser.parse_args([])

        self.assertEqual(g.constrained_json_disable_any_whitespace, False)
        self.assertEqual(g.terminate_without_stop_token, False)
        self.assertEqual(g.num_workers, 0)
        self.assertEqual(g.compile_timeout_ms, 2000)
        self.assertEqual(g.compile_concurrency, 1)
        self.assertEqual(g.compile_queue_size, 2)
        self.assertEqual(g.compiler_cache_bytes, 2 * 1024 * 1024 * 1024)

    def test_grammar_cmd_args(self):
        """Every CLI flag binds to the right config field, with correct types."""
        sys.argv = [
            "prog",
            "--constrained_json_disable_any_whitespace",
            "1",
            "--grammar_terminate_without_stop_token",
            "1",
            "--grammar_num_workers",
            "7",
            "--grammar_compile_timeout_ms",
            "1234",
            "--grammar_compile_concurrency",
            "3",
            "--grammar_compile_queue_size",
            "5",
            "--grammar_compiler_cache_bytes",
            "67108864",
        ]

        cfgs = self._setup()
        g = cfgs.grammar_config
        self.assertEqual(g.constrained_json_disable_any_whitespace, True)
        self.assertEqual(g.terminate_without_stop_token, True)
        self.assertEqual(g.num_workers, 7)
        self.assertEqual(g.compile_timeout_ms, 1234)
        self.assertEqual(g.compile_concurrency, 3)
        self.assertEqual(g.compile_queue_size, 5)
        self.assertEqual(g.compiler_cache_bytes, 67108864)

    def test_grammar_env_args(self):
        os.environ.update(
            {
                "GRAMMAR_NUM_WORKERS": "9",
                "GRAMMAR_COMPILE_TIMEOUT_MS": "3456",
                "GRAMMAR_COMPILE_CONCURRENCY": "4",
                "GRAMMAR_COMPILE_QUEUE_SIZE": "6",
                "GRAMMAR_COMPILER_CACHE_BYTES": "33554432",
            }
        )

        g = self._setup().grammar_config
        self.assertEqual(g.num_workers, 9)
        self.assertEqual(g.compile_timeout_ms, 3456)
        self.assertEqual(g.compile_concurrency, 4)
        self.assertEqual(g.compile_queue_size, 6)
        self.assertEqual(g.compiler_cache_bytes, 33554432)

    def test_non_positive_bounded_compile_args_are_rejected(self):
        for flag in (
            "--grammar_compile_timeout_ms",
            "--grammar_compile_concurrency",
            "--grammar_compile_queue_size",
        ):
            with self.subTest(flag=flag):
                sys.argv = ["prog", flag, "0"]
                with self.assertRaises(SystemExit):
                    self._setup()


class MaxGenerateBatchSizeArgumentsTest(TestCase):
    """--max_generate_batch_size: scheduler-side decode running-batch cap.

    The arg is a tri-state override (None = not provided) stored on
    PyEnvConfigs; EngineConfig.create derives max_generate_batch_size from
    concurrency_limit first, then applies the explicit override.
    """

    def _create_engine_config(self, args):
        from rtp_llm.config.engine_config import EngineConfig
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            configs = server_args.setup_args(args)
        return configs, EngineConfig.create(configs)

    def test_unspecified_value_keeps_concurrency_limit_derivation(self):
        configs, engine_config = self._create_engine_config(
            ["--concurrency_limit", "16"]
        )
        self.assertIsNone(configs.max_generate_batch_size_override)
        self.assertEqual(engine_config.runtime_config.max_generate_batch_size, 16)

    def test_explicit_cli_value_overrides_derivation(self):
        configs, engine_config = self._create_engine_config(
            ["--concurrency_limit", "32", "--max_generate_batch_size", "8"]
        )
        self.assertEqual(configs.max_generate_batch_size_override, 8)
        self.assertEqual(engine_config.runtime_config.max_generate_batch_size, 8)

    def test_explicit_env_value_overrides_derivation(self):
        from rtp_llm.server.server_args import server_args

        with patch.dict(
            os.environ,
            {"CONCURRENCY_LIMIT": "32", "MAX_GENERATE_BATCH_SIZE": "8"},
            clear=True,
        ):
            configs = server_args.setup_args([])

        self.assertEqual(configs.max_generate_batch_size_override, 8)

    def test_non_positive_value_is_rejected(self):
        from rtp_llm.config.engine_config import EngineConfig
        from rtp_llm.server.server_args import server_args

        with patch.dict(os.environ, {}, clear=True):
            configs = server_args.setup_args(["--max_generate_batch_size", "0"])

        with self.assertRaises(ValueError):
            EngineConfig.create(configs)


class GenerateArgsFromEnvTest(TestCase):
    def test_str2bool_environment_value_is_not_dropped(self):
        from rtp_llm.server.server_args.generate_args_from_env_clean import (
            format_argument_pair,
            read_env_value,
        )
        from rtp_llm.server.server_args.util import str2bool

        with patch.dict(os.environ, {"ENABLE_CRC": "0"}, clear=True):
            value = read_env_value("ENABLE_CRC", True, str2bool)
        self.assertIs(value, False)
        self.assertEqual(
            format_argument_pair("--enable_crc", value), ["--enable_crc", "0"]
        )

    def test_invalid_str2bool_environment_value_is_rejected(self):
        from rtp_llm.server.server_args.generate_args_from_env_clean import (
            read_env_value,
        )
        from rtp_llm.server.server_args.util import str2bool

        with patch.dict(os.environ, {"ENABLE_CRC": "not-a-bool"}, clear=True):
            with self.assertRaises(argparse.ArgumentTypeError):
                read_env_value("ENABLE_CRC", True, str2bool)


class BatchRecordArgsTest(TestCase):
    ENV_BY_FIELD = {
        "enable_batch_record": "RTP_LLM_ENABLE_BATCH_RECORD",
        "record_queue_size": "RTP_LLM_RECORD_QUEUE_SIZE",
        "record_decode_sample_rate": "RTP_LLM_RECORD_DECODE_SAMPLE_RATE",
    }
    DEFAULTS = {
        "enable_batch_record": True,
        "record_queue_size": 4096,
        "record_decode_sample_rate": 0.1,
    }
    SAMPLES = {
        "enable_batch_record": False,
        "record_queue_size": 8192,
        "record_decode_sample_rate": 0.25,
    }

    def parse_profile_config(self, args, env, use_sys_argv=False):
        from rtp_llm.config.py_config_modules import HotHookConfig
        from rtp_llm.ops import ProfilingDebugLoggingConfig
        from rtp_llm.server.server_args.profile_debug_logging_group_args import (
            init_profile_debug_logging_group_args,
        )
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        config = ProfilingDebugLoggingConfig()
        parser = EnvArgumentParser()
        parser.set_root_config(config)
        init_profile_debug_logging_group_args(parser, config, HotHookConfig())
        argv = ["server", *args] if use_sys_argv else ["server"]
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", argv):
            parser.parse_args(None if use_sys_argv else args)
        return config

    def test_defaults(self):
        for args in (None, []):
            with self.subTest(args=args):
                config = self.parse_profile_config(args, {})
                for name, value in self.DEFAULTS.items():
                    self.assertEqual(getattr(config, name), value, name)
                # Byte budget removed: alog rotation (256MB x 160) is the cap.
                self.assertFalse(hasattr(config, "record_total_bytes"))
                # Decode follows enable_batch_record directly; only the
                # sampling rate remains as a decode-side knob.
                self.assertFalse(hasattr(config, "record_decode"))

    def test_removed_record_total_bytes_is_rejected(self):
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as raised:
                self.parse_profile_config(["--record_total_bytes", "1024"], {})
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(
                "unrecognized arguments: --record_total_bytes", stderr.getvalue()
            )

    def test_env_values_applied(self):
        env = {
            self.ENV_BY_FIELD[name]: str(value) for name, value in self.SAMPLES.items()
        }
        for args in (None, []):
            with self.subTest(args=args):
                config = self.parse_profile_config(args, env)
                for name, value in self.SAMPLES.items():
                    self.assertEqual(getattr(config, name), value, name)

    def test_cli_overrides_environment(self):
        env = {
            self.ENV_BY_FIELD[name]: str(not value if isinstance(value, bool) else 0)
            for name, value in self.SAMPLES.items()
        }
        for equals in (False, True):
            args = []
            for name, value in self.SAMPLES.items():
                flag = f"--{name}"
                args.extend([f"{flag}={value}"] if equals else [flag, str(value)])
            for use_sys_argv in (False, True):
                with self.subTest(equals=equals, use_sys_argv=use_sys_argv):
                    config = self.parse_profile_config(args, env, use_sys_argv)
                    for name, value in self.SAMPLES.items():
                        self.assertEqual(getattr(config, name), value, name)

    def test_invalid_bool_rejected(self):
        for env_name in ("RTP_LLM_ENABLE_BATCH_RECORD",):
            with (
                self.subTest(env_name=env_name),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                with self.assertRaises(SystemExit) as raised:
                    self.parse_profile_config([], {env_name: "not-a-bool"})
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("Boolean value expected", stderr.getvalue())

    def test_invalid_sample_rate_rejected(self):
        for bad in ("1.5", "-0.1", "2", "nan", "inf", "not-a-ratio"):
            with (
                self.subTest(bad=bad),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                with self.assertRaises(SystemExit) as raised:
                    self.parse_profile_config(
                        [], {"RTP_LLM_RECORD_DECODE_SAMPLE_RATE": bad}
                    )
                self.assertEqual(raised.exception.code, 2)
                stderr_text = stderr.getvalue()
                self.assertIn(
                    "record_decode_sample_rate",
                    stderr_text,
                    f"missing field name for {bad}: {stderr_text}",
                )
                self.assertTrue(
                    "Value must be within [0.0, 1.0]" in stderr_text
                    or "Float value expected" in stderr_text,
                    f"missing range/float error for {bad}: {stderr_text}",
                )

    def test_sample_rate_boundary_values_accepted(self):
        for good in ("0.0", "1.0", "0.5"):
            with self.subTest(good=good):
                config = self.parse_profile_config(
                    [], {"RTP_LLM_RECORD_DECODE_SAMPLE_RATE": good}
                )
                self.assertEqual(config.record_decode_sample_rate, float(good))


class CacheStoreArgumentsTest(TestCase):
    def parse_config(self, args, env):
        from rtp_llm.ops import CacheStoreConfig
        from rtp_llm.server.server_args.cache_store_group_args import (
            init_cache_store_group_args,
        )
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        config = CacheStoreConfig()
        parser = EnvArgumentParser()
        parser.set_root_config(config)
        init_cache_store_group_args(parser, config)
        with patch.dict(os.environ, env, clear=True):
            parser.parse_args(args)
        return config

    def test_retired_transfer_options_are_ignored_in_env(self):
        config = self.parse_config(
            [],
            {
                "CACHE_STORE_RDMA_TRANSFER_WAIT_TIMEOUT_MS": "invalid",
                "P2P_KV_FORCE_RELEASE_TIMEOUT_MS": "invalid",
            },
        )
        self.assertFalse(hasattr(config, "rdma_transfer_wait_timeout_ms"))
        self.assertFalse(hasattr(config, "p2p_kv_force_release_timeout_ms"))
        self.assertEqual(config.p2p_transfer_not_done_resource_hold_ms, 10000)
        self.assertEqual(config.p2p_lease_query_timeout_ms, 500)


class ResidentWeightsArgsTest(TestCase):
    """--resident_weights_mode / --verify_resident_weights bind to the nested
    ResidentWeightsConfig, not to LoadConfig itself."""

    def parse_load_config(self, args, env):
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.server.server_args.load_group_args import init_load_group_args
        from rtp_llm.server.server_args.server_args import EnvArgumentParser

        cfgs = PyEnvConfigs()
        parser = EnvArgumentParser()
        parser.set_root_config(cfgs)
        init_load_group_args(parser, cfgs.load_config, cfgs.model_args)
        with patch.dict(os.environ, env, clear=True):
            parser.parse_args(args)
        return cfgs.load_config

    def test_defaults_keep_the_feature_off(self):
        resident = self.parse_load_config([], {}).resident_weights_config
        self.assertEqual(resident.mode, "none")
        self.assertFalse(resident.enable)
        self.assertFalse(resident.verify)
        self.assertEqual(resident.role, "target")

    def test_cli_sets_the_nested_fields(self):
        for mode in ("dev", "prod"):
            with self.subTest(mode=mode):
                resident = self.parse_load_config(
                    [
                        "--resident_weights_mode",
                        mode,
                        "--verify_resident_weights",
                        "true",
                    ],
                    {},
                ).resident_weights_config
                self.assertEqual(resident.mode, mode)
                self.assertTrue(resident.enable)
                self.assertTrue(resident.verify)

    def test_env_sets_the_nested_fields(self):
        resident = self.parse_load_config(
            [],
            {
                "RESIDENT_WEIGHTS_MODE": "prod",
                "VERIFY_RESIDENT_WEIGHTS": "true",
            },
        ).resident_weights_config
        self.assertEqual(resident.mode, "prod")
        self.assertTrue(resident.verify)

    def test_an_unknown_mode_is_rejected(self):
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit):
                self.parse_load_config(["--resident_weights_mode", "true"], {})
            self.assertIn("--resident_weights_mode", stderr.getvalue())

    def test_the_old_flag_names_are_gone(self):
        """Retired names must fail, not resolve to an abbreviation of another flag.

        This is why the verify switch is --verify_resident_weights: with a
        --resident_weights_verify spelling, argparse accepts the retired
        --resident_weights as its unambiguous prefix and silently turns verify on.
        """
        for flag in ("--resident_weights", "--enable_resident_weights"):
            with self.subTest(flag=flag):
                with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    with self.assertRaises(SystemExit):
                        self.parse_load_config([flag, "true"], {})
                    self.assertIn(flag, stderr.getvalue())

    def test_to_string_reports_every_field(self):
        load_config = self.parse_load_config(["--resident_weights_mode", "dev"], {})
        text = load_config.to_string()
        self.assertIn("resident_weights_mode: dev", text)
        self.assertIn("resident_weights_verify: False", text)
        self.assertIn("resident_weights_role: target", text)

    def test_with_role_leaves_the_original_alone(self):
        resident = self.parse_load_config(
            ["--resident_weights_mode", "dev"], {}
        ).resident_weights_config
        draft = resident.with_role("draft")
        self.assertEqual(draft.role, "draft")
        self.assertEqual(draft.mode, "dev")
        self.assertEqual(resident.role, "target")

    def test_idle_timers_and_host_reserve_defaults_and_validation(self):
        dev = self.parse_load_config(
            ["--resident_weights_mode", "dev"], {}
        ).resident_weights_config
        self.assertEqual(dev.store_timers(), (600.0, 3600.0))
        self.assertEqual(dev.store_host_reserve(), (0.2, 0.0))

        prod = self.parse_load_config(
            ["--resident_weights_mode", "prod"], {}
        ).resident_weights_config
        self.assertEqual(prod.store_timers(), (-1.0, -1.0))

        disabled = self.parse_load_config(
            [],
            {
                "RESIDENT_WEIGHTS_MODE": "dev",
                "RESIDENT_WEIGHTS_OFFLOAD_AFTER_S": "-1",
                "RESIDENT_WEIGHTS_IDLE_TTL_S": "-1",
                "RESIDENT_WEIGHTS_OFFLOAD_HOST_RESERVE_RATIO": "0.15",
                "RESIDENT_WEIGHTS_OFFLOAD_HOST_RESERVE_MIN_GB": "32",
            },
        ).resident_weights_config
        self.assertEqual(disabled.store_timers(), (-1.0, -1.0))
        self.assertEqual(disabled.store_host_reserve(), (0.15, 32.0))

        for bad in ("0", "-2"):
            with self.subTest(bad=bad):
                cfg = self.parse_load_config(
                    [
                        "--resident_weights_mode",
                        "dev",
                        "--resident_weights_offload_after_s",
                        bad,
                    ],
                    {},
                ).resident_weights_config
                with self.assertRaises(ValueError):
                    cfg.store_timers()
        bad_ratio = self.parse_load_config(
            ["--resident_weights_offload_host_reserve_ratio", "1.0"], {}
        ).resident_weights_config
        with self.assertRaises(ValueError):
            bad_ratio.store_host_reserve()
        bad_min_gb = self.parse_load_config(
            ["--resident_weights_offload_host_reserve_min_gb", "-1"], {}
        ).resident_weights_config
        with self.assertRaises(ValueError):
            bad_min_gb.store_host_reserve()


if __name__ == "__main__":
    main()
