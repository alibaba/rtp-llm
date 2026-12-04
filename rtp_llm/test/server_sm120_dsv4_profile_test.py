"""Regression coverage for the SM120 DSv4 worker startup profile."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from rtp_llm.config.moe_worker_profile import validate_moe_worker_profile
from rtp_llm.models_py.model_desc.deepseek_v4_model import resolve_moe_cp_size
from rtp_llm.ops import RoleType, SpeculativeType


def _configs(
    role_type,
    *,
    pp_size=1,
    tp_size=1,
    dp_size=1,
    ep_size=1,
    world_size=1,
    local_world_size=1,
    cp_enabled=False,
    cp_sharded=False,
    spec_type=SpeculativeType.NONE,
    moe_strategy="auto",
    cuda_graph=False,
    enable_eplb=False,
    remote_cache=False,
    fp8_kv_cache=True,
    model_type="deepseek_v4",
    phy2log_path="",
):
    return SimpleNamespace(
        role_config=SimpleNamespace(role_type=role_type),
        parallelism_config=SimpleNamespace(
            pp_size=pp_size,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
            world_size=world_size,
            local_world_size=local_world_size,
            prefill_cp_config=SimpleNamespace(
                is_enabled=lambda: cp_enabled,
                kv_cache_sharded=cp_sharded,
            ),
        ),
        sp_config=SimpleNamespace(type=spec_type),
        moe_config=SimpleNamespace(moe_strategy=moe_strategy),
        deep_ep_config=SimpleNamespace(
            use_deepep_moe=None,
            use_deepep_internode=None,
            use_deepep_low_latency=None,
            use_mori_ep=None,
        ),
        py_hw_kernel_config=SimpleNamespace(
            enable_cuda_graph=cuda_graph,
            enable_agreed_dp_decode=False,
        ),
        eplb_config=SimpleNamespace(enable_eplb=lambda: enable_eplb),
        kv_cache_config=SimpleNamespace(
            enable_remote_cache=remote_cache,
            fp8_kv_cache=fp8_kv_cache,
        ),
        model_args=SimpleNamespace(
            model_type=model_type,
            phy2log_path=phy2log_path,
        ),
    )


class Sm120Dsv4WorkerProfileTest(TestCase):
    _DECODE_DP4 = dict(
        tp_size=1, dp_size=4, ep_size=4, world_size=4, local_world_size=4
    )

    def _validate(self, configs, sm120=True):
        with patch(
            "rtp_llm.config.moe_worker_profile.participating_sm120_state",
            return_value="all" if sm120 else "none",
        ):
            validate_moe_worker_profile(configs)

    def test_participating_gpu_capabilities_validated_for_decode(self):
        for caps, expected_strategy, should_fail in (
            ([(10, 0), (12, 0), (10, 0), (12, 0)], "auto", True),
            ([(12, 0)] * 4, "fp8_fp4_pure_dp", False),
            ([(10, 0)] * 4, "auto", False),
        ):
            with (
                self.subTest(caps=caps),
                patch("rtp_llm.config.moe_worker_profile.is_cuda", return_value=True),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.device_count", return_value=len(caps)),
                patch("torch.cuda.get_device_capability", side_effect=caps.__getitem__),
            ):
                cfg = _configs(RoleType.DECODE, **self._DECODE_DP4)
                if should_fail:
                    with self.assertRaises(ValueError):
                        validate_moe_worker_profile(cfg)
                else:
                    validate_moe_worker_profile(cfg)
                self.assertEqual(cfg.moe_config.moe_strategy, expected_strategy)

    def test_canonical_strategy_resolution_and_single_host_guards(self):
        cfg = _configs(RoleType.DECODE, **self._DECODE_DP4, moe_strategy=" auto ")
        self._validate(cfg)
        self.assertEqual(cfg.moe_config.moe_strategy, "fp8_fp4_pure_dp")

        cp_cfg = _configs(
            RoleType.PREFILL,
            tp_size=4,
            ep_size=4,
            world_size=4,
            local_world_size=4,
            cp_enabled=True,
        )
        self._validate(cp_cfg)
        self.assertEqual(cp_cfg.moe_config.moe_strategy, "fp8_fp4_pure_cp")

        # Multi-host SM120 topologies are rejected uniformly across roles.
        for bad in (
            _configs(
                RoleType.PREFILL,
                tp_size=4,
                ep_size=4,
                world_size=4,
                local_world_size=2,
                cp_enabled=True,
            ),
            _configs(
                RoleType.DECODE,
                tp_size=1,
                dp_size=4,
                ep_size=4,
                world_size=4,
                local_world_size=2,
            ),
            _configs(
                RoleType.PDFUSION,
                tp_size=1,
                dp_size=4,
                ep_size=4,
                world_size=4,
                local_world_size=2,
                spec_type=SpeculativeType.MTP,
            ),
        ):
            with self.assertRaises(ValueError):
                self._validate(bad)

    def test_deepep_phy2log_graph_and_pdfusion_guards(self):
        bad_deepep = _configs(RoleType.DECODE, **self._DECODE_DP4)
        bad_deepep.moe_config.use_deepep_moe = True
        with self.assertRaises(ValueError):
            self._validate(bad_deepep)

        bad_mori = _configs(RoleType.DECODE, **self._DECODE_DP4)
        bad_mori.moe_config.use_mori_ep = True
        with self.assertRaises(ValueError):
            self._validate(bad_mori)

        with self.assertRaises(ValueError):
            self._validate(
                _configs(
                    RoleType.DECODE,
                    **self._DECODE_DP4,
                    phy2log_path="/tmp/phy2log.json",
                )
            )
        with self.assertRaises(ValueError):
            self._validate(
                _configs(RoleType.PDFUSION, **self._DECODE_DP4, cuda_graph=False)
            )
        with self.assertRaises(ValueError):
            self._validate(
                _configs(
                    RoleType.PDFUSION,
                    **self._DECODE_DP4,
                    spec_type=SpeculativeType.MTP,
                    cuda_graph=True,
                )
            )
        with self.assertRaises(ValueError):
            self._validate(
                _configs(
                    RoleType.PREFILL,
                    tp_size=4,
                    ep_size=4,
                    world_size=4,
                    local_world_size=4,
                    cp_enabled=True,
                    cuda_graph=True,
                )
            )

    def test_cep_pp2_and_non_sm120_passthrough(self):
        cfg = _configs(
            RoleType.PREFILL,
            pp_size=2,
            tp_size=2,
            ep_size=2,
            world_size=4,
            local_world_size=4,
            cp_enabled=True,
            cp_sharded=True,
            spec_type=SpeculativeType.MTP,
        )
        self._validate(cfg)
        self.assertEqual(cfg.moe_config.moe_strategy, "fp8_fp4_pure_cp")

        cep_pp2_base = dict(
            pp_size=2,
            tp_size=4,
            ep_size=4,
            world_size=8,
            local_world_size=8,
            cp_enabled=True,
            cp_sharded=True,
        )
        for changes in (
            {"cuda_graph": True},
            {"cp_sharded": False},
            {"enable_eplb": True},
            {"remote_cache": True},
            {"fp8_kv_cache": False},
            {"spec_type": SpeculativeType.EAGLE},
        ):
            bad = _configs(RoleType.PREFILL, **{**cep_pp2_base, **changes})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self._validate(bad)

        non_sm120 = _configs(
            RoleType.PREFILL,
            tp_size=4,
            ep_size=4,
            world_size=4,
            local_world_size=4,
            cp_enabled=True,
            cuda_graph=True,
        )
        self._validate(non_sm120, sm120=False)
        self.assertEqual(non_sm120.moe_config.moe_strategy, "auto")

    def test_vit_role_and_legacy_vit_normalization_skip_probe(self):
        from rtp_llm.config import server_config_setup as scs
        from rtp_llm.ops import VitSeparation

        vit_cfg = _configs(RoleType.VIT, local_world_size=2)
        with patch("torch.cuda.get_device_capability") as cap_probe:
            validate_moe_worker_profile(vit_cfg)
            cap_probe.assert_not_called()

        legacy_cfg = SimpleNamespace(
            vit_config=SimpleNamespace(
                vit_separation=VitSeparation.VIT_SEPARATION_ROLE
            ),
            role_config=SimpleNamespace(role_type=RoleType.PDFUSION),
            parallelism_config=SimpleNamespace(
                pp_size=1,
                tp_size=1,
                dp_size=1,
                ep_size=1,
                world_size=1,
                local_world_size=2,
                prefill_cp_config=SimpleNamespace(is_enabled=lambda: False),
            ),
            moe_config=SimpleNamespace(use_all_gather=False, moe_strategy="auto"),
            deep_ep_config=SimpleNamespace(
                use_deepep_moe=None,
                use_deepep_internode=None,
                use_deepep_low_latency=None,
                use_mori_ep=None,
            ),
            py_hw_kernel_config=SimpleNamespace(enable_cuda_graph=False),
            sp_config=SimpleNamespace(type=SpeculativeType.NONE, gen_num_per_cycle=0),
            server_config=SimpleNamespace(ip="127.0.0.1"),
            model_args=SimpleNamespace(model_type="deepseek_v4"),
        )
        with (
            patch("rtp_llm.config.server_config_setup.setup_default_args"),
            patch("rtp_llm.config.server_config_setup.fetch_model_files_to_local"),
            patch(
                "rtp_llm.config.server_config_setup.resolve_max_generate_batch_size",
                return_value=1,
            ),
            patch.object(
                scs, "auto_configure_deepep", wraps=scs.auto_configure_deepep
            ) as deepep_cfg,
            patch("torch.cuda.get_device_capability") as cap_probe,
        ):
            scs.setup_and_configure_server(legacy_cfg)
        self.assertEqual(deepep_cfg.call_args.kwargs["role_type"], RoleType.VIT)
        self.assertEqual(legacy_cfg.role_config.role_type, RoleType.VIT)
        cap_probe.assert_not_called()

    def test_enable_agreed_dp_decode_capability_flag(self):
        decode_graph = _configs(
            RoleType.DECODE, **self._DECODE_DP4, cuda_graph=True, fp8_kv_cache=True
        )
        self._validate(decode_graph)
        self.assertTrue(decode_graph.py_hw_kernel_config.enable_agreed_dp_decode)

        decode_no_fp8 = _configs(
            RoleType.DECODE, **self._DECODE_DP4, cuda_graph=True, fp8_kv_cache=False
        )
        with self.assertRaisesRegex(ValueError, "fp8_kv_cache=True"):
            self._validate(decode_no_fp8)

        for spec_type in (SpeculativeType.MTP, SpeculativeType.DSPARK):
            decode_spec = _configs(
                RoleType.DECODE,
                **self._DECODE_DP4,
                cuda_graph=True,
                fp8_kv_cache=True,
                spec_type=spec_type,
            )
            self._validate(decode_spec)
            self.assertTrue(decode_spec.py_hw_kernel_config.enable_agreed_dp_decode)

        for bad_spec in (SpeculativeType.EAGLE, SpeculativeType.DFLASH):
            decode_bad_spec = _configs(
                RoleType.DECODE,
                **self._DECODE_DP4,
                cuda_graph=True,
                fp8_kv_cache=True,
                spec_type=bad_spec,
            )
            with self.assertRaisesRegex(ValueError, "do not support speculative type"):
                self._validate(decode_bad_spec)

        for cfg, sm120 in (
            (_configs(RoleType.DECODE, **self._DECODE_DP4, cuda_graph=False), True),
            (
                _configs(
                    RoleType.PREFILL,
                    tp_size=4,
                    ep_size=4,
                    world_size=4,
                    local_world_size=4,
                    cp_enabled=True,
                    cuda_graph=False,
                ),
                True,
            ),
            (
                _configs(
                    RoleType.DECODE,
                    **self._DECODE_DP4,
                    cuda_graph=True,
                    fp8_kv_cache=False,
                ),
                False,
            ),
        ):
            self._validate(cfg, sm120=sm120)
            self.assertFalse(cfg.py_hw_kernel_config.enable_agreed_dp_decode)

    def test_reserve_agreed_decode_workspaces(self):
        from rtp_llm.async_decoder_engine.engine_creator import (
            _reserve_agreed_decode_workspaces,
        )

        class _WorkspaceModel:
            def __init__(self, reserved_bytes: int):
                self.reserved_bytes = reserved_bytes
                self.calls = []

            def reserve_decode_workspace(self, buckets, widths, device_id):
                self.calls.append((list(buckets), list(widths), device_id))
                return self.reserved_bytes

        def _engine_cfg(
            *,
            agreed=True,
            cuda_graph=True,
            sp_type=SpeculativeType.NONE,
            gen_num=0,
            sample_from_anchor=True,
            buckets=(1, 4),
            concurrency_limit=0,
            max_generate_batch_size=0,
        ):
            return SimpleNamespace(
                hw_kernel_config=SimpleNamespace(
                    enable_agreed_dp_decode=agreed,
                    enable_cuda_graph=cuda_graph,
                    decode_capture_batch_sizes=list(buckets),
                ),
                sp_config=SimpleNamespace(
                    type=sp_type,
                    gen_num_per_cycle=gen_num,
                    sp_dspark_sample_from_anchor=sample_from_anchor,
                ),
                concurrency_config=SimpleNamespace(concurrency_limit=concurrency_limit),
                runtime_config=SimpleNamespace(
                    max_generate_batch_size=max_generate_batch_size
                ),
            )

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=2),
        ):
            target_ws = _WorkspaceModel(1024**2)
            _reserve_agreed_decode_workspaces(
                SimpleNamespace(py_model=target_ws),
                _engine_cfg(),
            )
            self.assertEqual(target_ws.calls, [([1, 4], [1], 2)])

            target_ws = _WorkspaceModel(1024**2)
            draft_ws = _WorkspaceModel(512 * 1024)
            _reserve_agreed_decode_workspaces(
                SimpleNamespace(py_model=target_ws),
                _engine_cfg(sp_type=SpeculativeType.MTP, gen_num=2),
                propose_model=SimpleNamespace(model=SimpleNamespace(py_model=draft_ws)),
            )
            self.assertEqual(target_ws.calls, [([1, 4], [3], 2)])
            self.assertEqual(draft_ws.calls, [([1, 4], [1, 3], 2)])

            for anchor, expected_draft_widths in ((True, [2, 3]), (False, [3])):
                target_ws = _WorkspaceModel(1024**2)
                draft_ws = _WorkspaceModel(512 * 1024)
                _reserve_agreed_decode_workspaces(
                    SimpleNamespace(py_model=target_ws),
                    _engine_cfg(
                        sp_type=SpeculativeType.DSPARK,
                        gen_num=2,
                        sample_from_anchor=anchor,
                    ),
                    propose_model=SimpleNamespace(
                        model=SimpleNamespace(py_model=draft_ws)
                    ),
                )
                self.assertEqual(draft_ws.calls, [([1, 4], expected_draft_widths, 2)])

            with self.assertRaisesRegex(
                ValueError, "py_model.reserve_decode_workspace"
            ):
                _reserve_agreed_decode_workspaces(
                    SimpleNamespace(py_model=object()), _engine_cfg()
                )
            with self.assertRaisesRegex(
                ValueError, "py_sp_model.reserve_decode_workspace"
            ):
                _reserve_agreed_decode_workspaces(
                    SimpleNamespace(py_model=_WorkspaceModel(1024)),
                    _engine_cfg(sp_type=SpeculativeType.MTP, gen_num=2),
                    propose_model=SimpleNamespace(
                        model=SimpleNamespace(py_model=object())
                    ),
                )
            no_op_model = SimpleNamespace()
            _reserve_agreed_decode_workspaces(no_op_model, _engine_cfg(agreed=False))

            oversized_ws = _WorkspaceModel(1024**2)
            with self.assertRaisesRegex(ValueError, "exceeds effective batch limit"):
                _reserve_agreed_decode_workspaces(
                    SimpleNamespace(py_model=oversized_ws),
                    _engine_cfg(
                        buckets=[8192],
                        concurrency_limit=8,
                        max_generate_batch_size=16,
                    ),
                )
            self.assertEqual(oversized_ws.calls, [])

            auto_bucket_cfg = _engine_cfg(
                buckets=[], concurrency_limit=64, max_generate_batch_size=128
            )
            auto_ws = _WorkspaceModel(1024**2)
            _reserve_agreed_decode_workspaces(
                SimpleNamespace(py_model=auto_ws),
                auto_bucket_cfg,
            )
            expected_small = [1, 8, 16, 24, 32, 48, 64]
            self.assertEqual(auto_ws.calls, [(expected_small, [1], 2)])
            self.assertEqual(
                auto_bucket_cfg.hw_kernel_config.decode_capture_batch_sizes,
                expected_small,
            )

            large_bucket_cfg = _engine_cfg(
                buckets=[], concurrency_limit=1024, max_generate_batch_size=1024
            )
            large_ws = _WorkspaceModel(1024**2)
            _reserve_agreed_decode_workspaces(
                SimpleNamespace(py_model=large_ws),
                large_bucket_cfg,
            )
            resolved_large = (
                large_bucket_cfg.hw_kernel_config.decode_capture_batch_sizes
            )
            self.assertEqual(large_ws.calls, [(resolved_large, [1], 2)])
            self.assertLessEqual(len(resolved_large), 32)
            self.assertEqual(resolved_large[0], 1)
            self.assertEqual(resolved_large[-1], 1024)
            self.assertEqual(resolved_large, sorted(set(resolved_large)))

            unbounded_ws = _WorkspaceModel(1024**2)
            with self.assertRaisesRegex(ValueError, "decode_capture_batch_sizes"):
                _reserve_agreed_decode_workspaces(
                    SimpleNamespace(py_model=unbounded_ws),
                    _engine_cfg(
                        buckets=[], concurrency_limit=0, max_generate_batch_size=0
                    ),
                )
            self.assertEqual(unbounded_ws.calls, [])

    def test_single_gpu_sm120_rejects_phy2log_path(self):
        for strategy in ("auto", "grouped_fp4"):
            cfg = _configs(
                RoleType.PDFUSION,
                moe_strategy=strategy,
                phy2log_path="/tmp/phy2log.json",
            )
            with (
                self.subTest(strategy=strategy),
                self.assertRaisesRegex(ValueError, "identity expert placement"),
            ):
                self._validate(cfg)


class MoeCpActivationSemanticsTest(TestCase):
    def test_resolve_moe_cp_size_handles_prefill_pdfusion_and_decode(self):
        self.assertEqual(resolve_moe_cp_size(4, 4, is_decode_role=False), 4)
        self.assertEqual(resolve_moe_cp_size(4, 4, is_decode_role=True), 1)
        self.assertEqual(resolve_moe_cp_size(1, 4, is_decode_role=False), 1)


if __name__ == "__main__":
    main()
