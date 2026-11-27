import unittest
from dataclasses import FrozenInstanceError
from unittest import TestCase

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.config.engine_config import (
    EngineConfig,
    finalize_scheduler_config,
)
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.ops import RoleType, VitSeparation


class DummyFIFOSchedulerConfig:
    def __init__(self):
        self.max_context_batch_size = 2
        self.max_batch_tokens_size = 0
        self.prefill_chunk_size = 0


class PdRoleResolutionTest(TestCase):
    def test_engine_config_preserves_launcher_role_for_vit_separation(self):
        for role in (RoleType.PREFILL, RoleType.DECODE, RoleType.VIT, RoleType.PDFUSION):
            for separation in (
                VitSeparation.VIT_SEPARATION_ROLE,
                VitSeparation.VIT_SEPARATION_LOCAL,
            ):
                with self.subTest(role=role, separation=separation):
                    configs = PyEnvConfigs()
                    configs.role_config.role_type = role
                    configs.vit_config.vit_separation = separation
                    engine = EngineConfig.create(configs)
                    self.assertEqual(engine.pd_sep_config.role_type, role)


class EngineConfigTest(TestCase):
    def test_collective_policy_is_an_immutable_snapshot(self):
        configs = PyEnvConfigs()
        configs.all_reduce_backend = "nccl"
        configs.all_reduce_large_prefill = False
        engine = EngineConfig.create(configs)
        self.assertEqual(engine.collective_config, CollectiveConfig("nccl", False))
        configs.all_reduce_backend = "auto"
        configs.all_reduce_large_prefill = None
        self.assertEqual(engine.collective_config, CollectiveConfig("nccl", False))
        with self.assertRaises(FrozenInstanceError):
            setattr(engine.collective_config, "large_prefill", True)
        self.assertIn("all_reduce_backend: nccl", engine.to_string())

    def test_collective_policy_defaults_to_auto(self):
        engine = EngineConfig.create(PyEnvConfigs())
        self.assertEqual(engine.collective_config, CollectiveConfig())
        self.assertEqual(
            engine.collective_config.to_string(),
            "all_reduce_backend: auto\nlarge_prefill: None",
        )

    def test_batch_invariant_collective_policy_only_applies_to_tp(self):
        configs = PyEnvConfigs()
        configs.py_hw_kernel_config.batch_invariant = True
        configs.all_reduce_large_prefill = True
        self.assertEqual(
            EngineConfig.create(configs).collective_config,
            CollectiveConfig(large_prefill=True),
        )

        for size, backend, large in ((2, "auto", None), (4, "nccl", False)):
            with self.subTest(size=size, backend=backend):
                configs.parallelism_config.tp_size = size
                configs.parallelism_config.world_size = size
                configs.parallelism_config.local_world_size = size
                configs.parallelism_config.ffn_tp_size = size
                configs.all_reduce_backend = backend
                configs.all_reduce_large_prefill = large
                configs.py_hw_kernel_config.batch_invariant = False
                self.assertEqual(
                    EngineConfig.create(configs).collective_config,
                    CollectiveConfig(backend, large),
                )
                configs.py_hw_kernel_config.batch_invariant = True
                policy = EngineConfig.create(configs).collective_config
                self.assertEqual(policy, CollectiveConfig(backend, large, True))
                self.assertIn("batch_invariant: True", policy.to_string())

    def test_batch_invariant_tp_rejects_incompatible_collective_options(self):
        configs = PyEnvConfigs()
        configs.parallelism_config.tp_size = 2
        configs.py_hw_kernel_config.batch_invariant = True
        for backend, large in (
            ("sm120_ipc", None),
            ("sm120_p2p", None),
            ("auto", True),
        ):
            with self.subTest(backend=backend, large=large):
                configs.all_reduce_backend = backend
                configs.all_reduce_large_prefill = large
                with self.assertRaisesRegex(ValueError, "RTP_BATCH_INVARIANT"):
                    EngineConfig.create(configs)

    def test_explicit_collective_topology_is_validated_on_single_rank(self):
        configs = PyEnvConfigs()
        for backend in ("sm120_ipc", "sm120_p2p"):
            with self.subTest(backend=backend):
                configs.all_reduce_backend = backend
                with self.assertRaisesRegex(ValueError, "requires single-node"):
                    EngineConfig.create(configs)

    def _finalize(self, chunk_size=0, **overrides):
        cfg = DummyFIFOSchedulerConfig()
        cfg.prefill_chunk_size = chunk_size
        args = {
            "max_seq_len": 1024,
            "role_type": RoleType.PREFILL,
            "use_batch_decode_scheduler": False,
            "seq_size_per_block": 64,
        }
        args.update(overrides)
        finalize_scheduler_config(cfg, **args)
        return cfg

    def test_finalize_scheduler_config_rejects_chunk_size_smaller_than_one_block(self):
        with self.assertRaises(ValueError):
            self._finalize(chunk_size=17)

    def test_finalize_scheduler_config_floor_aligns_chunk_size(self):
        requested_chunk_size = 130
        cfg = self._finalize(chunk_size=requested_chunk_size)

        self.assertEqual(cfg.prefill_chunk_size, 128)
        self.assertLessEqual(cfg.prefill_chunk_size, requested_chunk_size)

    def test_finalize_scheduler_config_allows_int_max_chunk_size(self):
        cfg = self._finalize(
            chunk_size=2**31 - 1,
            seq_size_per_block=1,
        )

        self.assertEqual(cfg.prefill_chunk_size, 2**31 - 1)

    def test_finalize_scheduler_config_rejects_chunk_size_above_int_max(self):
        with self.assertRaises(ValueError):
            self._finalize(
                chunk_size=2**31,
                seq_size_per_block=1,
            )

    def test_finalize_scheduler_config_disables_chunked_prefill_for_unsupported_role(
        self,
    ):
        # Roles other than PREFILL / PDFUSION never activate chunked prefill in C++; config
        # finalization should not reject their model combination just because the shared env
        # var is present, and it should silently zero prefill_chunk_size so downstream sees a
        # disabled config.
        cfg = self._finalize(
            chunk_size=64,
            role_type=RoleType.DECODE,
            use_batch_decode_scheduler=True,
        )

        self.assertEqual(cfg.max_batch_tokens_size, 2048)
        self.assertEqual(cfg.prefill_chunk_size, 0)

    def test_finalize_scheduler_config_rejects_batch_decode_scheduler(self):
        with self.assertRaisesRegex(ValueError, "use_batch_decode_scheduler=True"):
            self._finalize(
                chunk_size=64,
                use_batch_decode_scheduler=True,
            )


if __name__ == "__main__":
    unittest.main()
