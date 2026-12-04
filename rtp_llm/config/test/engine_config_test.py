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

    def test_explicit_collective_topology_is_validated_on_single_rank(self):
        configs = PyEnvConfigs()
        for backend in ("sm120_ipc", "sm120_p2p", "flashinfer"):
            with self.subTest(backend=backend):
                configs.all_reduce_backend = backend
                with self.assertRaisesRegex(ValueError, "requires single-node"):
                    EngineConfig.create(configs)

    def test_flashinfer_allows_single_node_tp_plus_dp_and_rejects_multinode_or_pp_or_cp(
        self,
    ):
        from rtp_llm.config.collective_config import CollectiveConfig
        from rtp_llm.ops import CPRotateMethod, ParallelismConfig

        cfg = CollectiveConfig("flashinfer")
        for tp, dp in ((2, 1), (2, 2), (2, 4), (4, 2)):
            pc = ParallelismConfig()
            pc.tp_size = tp
            pc.dp_size = dp
            pc.ep_size = tp * dp
            pc.world_size = tp * dp
            pc.local_world_size = tp * dp
            cfg.validate_topology(pc)

        # Multi-node TP2+DP4 with local_world_size=4 (2 GPUs/TP group inside node) is allowed.
        pc_multi = ParallelismConfig()
        pc_multi.tp_size = 2
        pc_multi.dp_size = 4
        pc_multi.world_size = 8
        pc_multi.local_world_size = 4
        cfg.validate_topology(pc_multi)

        # Reject node boundary splitting a single TP group (local_world_size < tp_size)
        pc_split = ParallelismConfig()
        pc_split.tp_size = 4
        pc_split.dp_size = 2
        pc_split.world_size = 8
        pc_split.local_world_size = 2
        with self.assertRaisesRegex(ValueError, "requires single-node"):
            cfg.validate_topology(pc_split)

        # Reject PP > 1
        pc_pp = ParallelismConfig()
        pc_pp.tp_size = 2
        pc_pp.dp_size = 1
        pc_pp.pp_size = 2
        pc_pp.world_size = 4
        pc_pp.local_world_size = 4
        with self.assertRaisesRegex(ValueError, "requires single-node"):
            cfg.validate_topology(pc_pp)

        # Reject CP enabled
        pc_cp = ParallelismConfig()
        pc_cp.tp_size = 2
        pc_cp.dp_size = 2
        pc_cp.world_size = 4
        pc_cp.local_world_size = 4
        pc_cp.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        with self.assertRaisesRegex(ValueError, "requires single-node"):
            cfg.validate_topology(pc_cp)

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
