"""CPU contracts for V4.1 delayed-HC startup compilation; no GPU launches."""

import contextlib
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm
from rtp_llm.models_py.modules.dsv41.hc import v41_jit_warmup as warmup
from rtp_llm.models_py.modules.dsv41.hc.delayed import DelayedHCUnit
from rtp_llm.models_py.modules.dsv41.test import test_mhc_lazy_backward as _mhc_tests

_FUSED_PRE_MODULE = (
    "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.pre_big_fuse"
)


def unit(*, eps=1e-6, cls=DelayedHCUnit):
    return cls(
        torch.zeros(24, 20480),
        torch.zeros(24),
        torch.ones(3),
        dim=5120,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        norm_eps=eps,
        hc_eps=eps,
    )


def block(*, eps=1e-6):
    result = torch.nn.Module()
    result.attn_hc, result.ffn_hc = unit(eps=eps), unit(eps=eps)
    result.ffn_hc.set_previous(result.attn_hc)
    result.ffn_norm = RMSNorm(torch.ones(5120, dtype=torch.bfloat16), eps)
    return result


def model(*blocks):
    result = torch.nn.Module()
    result.layers = torch.nn.ModuleList(blocks)
    return result


class V41HCJitWarmupCPU(unittest.TestCase):
    def setUp(self):
        warmup._WARMED_KEYS.clear()
        self.addCleanup(warmup._WARMED_KEYS.clear)
        backend = patch.dict(
            os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "tilelang_single"}
        )
        backend.start()
        self.addCleanup(backend.stop)

    def _mock_device(self, stack):
        def run(_label, _description, launch, *, device):
            return launch()

        norm = _mhc_tests.MHCLazyBackwardTest().load_norm()
        norm_kernel = ModuleType("_test_tile.mhc.norm_fn_kernel")
        norm_kernel.round_to_tf32 = lambda value: value
        norm_kernel.prepare_tf32_rne_weight = lambda value: value
        norm_kernel._mhc_pre_norm_fn_fwd_mul = Mock()
        with patch.dict(sys.modules, {norm_kernel.__name__: norm_kernel}):
            fused_pre = _mhc_tests.MHCLazyBackwardTest().load_kernels(
                "pre_big_fuse", {"_mhc_pre_big_fuse": Mock()}
            )
        stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.norm_fn": norm,
                    _FUSED_PRE_MODULE: fused_pre,
                },
            )
        )
        stack.enter_context(patch.object(warmup, "_tile_ops"))
        stack.enter_context(
            patch.object(warmup, "can_fuse_big_pre", return_value=False)
        )
        stack.enter_context(patch.object(torch.cuda, "current_device", return_value=0))
        stack.enter_context(
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=148),
            )
        )
        stack.enter_context(
            patch.object(warmup.common, "model_warm_up_enabled", return_value=True)
        )
        stack.enter_context(
            patch.object(warmup.common, "_is_cuda_device", return_value=True)
        )
        stack.enter_context(patch.object(warmup.common, "_assert_not_capturing"))
        stack.enter_context(
            patch.object(warmup.common, "_get_deep_gemm_num_sms", return_value=148)
        )
        stack.enter_context(patch.object(warmup.common, "_sync_cuda"))
        stack.enter_context(patch.object(warmup.common, "_release_cuda_cache"))
        stack.enter_context(
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3))
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=7),
            )
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "device",
                side_effect=lambda device: contextlib.nullcontext(),
            )
        )
        stack.enter_context(
            patch.object(warmup.v41_prenorm, "_has_prenorm_gemm", return_value=True)
        )
        stack.enter_context(
            patch.object(warmup.v41_mega_mhc, "_get_mega_mhc", return_value=Mock())
        )
        for name in (
            "_run_deepgemm_warmup_launch_with_retry",
            "_run_tilelang_warmup_launch_with_retry",
            "_run_triton_warmup_launch_with_retry",
        ):
            stack.enter_context(patch.object(warmup.common, name, side_effect=run))
        return stack.enter_context(
            patch.object(
                warmup.common,
                "_run_deepgemm_warmup_launches_serialized",
                side_effect=lambda label, launch: launch(),
            )
        )

    def _runtime_fused_split(self, tokens):
        # Execute the real wrapper on CPU tensors; only native launches are
        # replaced. This observes its dispatch, not a copied planner formula.
        op = sys.modules[_FUSED_PRE_MODULE]
        with patch.object(op, "_run_deepgemm_splitk_gemm") as gemm:
            op.mhc_pre_big_fuse(
                torch.empty(1, tokens, 4, 5120, dtype=torch.bfloat16),
                torch.empty(24, 20480),
                torch.empty(3),
                torch.empty(24),
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                previous_pre_mix=torch.empty(1, tokens, 4),
                gemm_backend="deepgemm",
            )
        return gemm.call_args.args[-1]

    def test_fused_prewarm_covers_runtime_splits_under_sm_budgets(self):
        owner = block()
        for budget in (1, 16, 80, 148):
            for maximum in (65, 1, 64, 128, 384, 512, 4096):
                for has_pairs in (False, True):
                    with self.subTest(
                        budget=budget, maximum=maximum, pairs=has_pairs
                    ), contextlib.ExitStack() as stack:
                        warmup._WARMED_KEYS.clear()
                        self._mock_device(stack)
                        stack.enter_context(
                            patch.dict(
                                os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm"}
                            )
                        )
                        sms = stack.enter_context(
                            patch.object(
                                warmup.common,
                                "_get_deep_gemm_num_sms",
                                return_value=budget,
                            )
                        )
                        stack.enter_context(
                            patch.object(warmup, "can_fuse_big_pre", return_value=True)
                        )
                        for name in (
                            "_launch_small_prenorm",
                            "_launch_tilelang_chain",
                            "_launch_tilelang_norm",
                        ):
                            stack.enter_context(patch.object(warmup, name))
                        fused = stack.enter_context(
                            patch.object(warmup, "_launch_fused_pre")
                        )
                        mega = stack.enter_context(patch.object(warmup, "_launch_mega"))
                        root = model(owner if has_pairs else owner.attn_hc)
                        warmup.warmup_v41_hc_jit(root, max_m=maximum, device="cpu")
                        covered = {
                            self._runtime_fused_split(c.args[1])
                            for c in fused.call_args_list
                        }
                        reachable = {
                            self._runtime_fused_split(m)
                            for m in range(1, maximum + 1, 64)
                        }
                        self.assertEqual(covered, reachable)
                        if has_pairs:
                            self.assertEqual(
                                [c.args[1] for c in mega.call_args_list],
                                list(warmup._mega_representative_ms(maximum, budget)),
                            )
                        else:
                            sms.assert_not_called()
                            mega.assert_not_called()
                        count = fused.call_count
                        warmup.warmup_v41_hc_jit(root, max_m=maximum, device="cpu")
                        self.assertEqual(fused.call_count, count)

    def test_changed_runtime_split_specs_invalidate_warmup(self):
        root = model(unit())
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.dict(os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm"})
            )
            stack.enter_context(
                patch.object(warmup, "can_fuse_big_pre", return_value=True)
            )
            for name in (
                "_launch_small_prenorm",
                "_launch_tilelang_chain",
                "_launch_tilelang_norm",
            ):
                stack.enter_context(patch.object(warmup, name))
            fused = stack.enter_context(patch.object(warmup, "_launch_fused_pre"))
            warmup.warmup_v41_hc_jit(root, max_m=65, device="cpu")
            count = fused.call_count
            with patch.object(
                sys.modules[_FUSED_PRE_MODULE],
                "_compute_num_split",
                side_effect=lambda block_k, k, grid: grid + 1,
            ):
                warmup.warmup_v41_hc_jit(root, max_m=65, device="cpu")
                self.assertEqual(fused.call_count, count + 2)
                warmup.warmup_v41_hc_jit(root, max_m=65, device="cpu")
                self.assertEqual(fused.call_count, count + 2)

    def test_fp8_warmup_requests_both_output_modes(self):
        source = block()
        pair = (source.attn_hc, source.ffn_hc, source.ffn_norm)
        with patch.object(
            warmup.v41_mega_mhc, "try_fused_post_pre", return_value=()
        ) as operation:
            warmup._launch_mega(pair, 6, "cpu")
        self.assertEqual(operation.call_count, 2)
        self.assertEqual(operation.call_args_list[0].kwargs, {})
        self.assertEqual(operation.call_args_list[1].kwargs, {"output_fp8": True})

    def test_collects_real_units_and_only_correct_in_block_seams(self):
        first, same, other = block(), block(), block(eps=2e-5)
        units, pairs = warmup._collect_v41_hc_configs(model(first, same, other))
        self.assertEqual(len(units), 2)
        self.assertEqual(len(pairs), 2)
        self.assertIs(next(iter(units.values())), first.attn_hc)
        self.assertIs(next(iter(pairs.values()))[0], first.attn_hc)
        same.ffn_hc.set_previous(first.attn_hc)
        self.assertEqual(len(warmup._collect_v41_hc_configs(model(same))[1]), 0)
        same.ffn_hc.set_previous(same.attn_hc)
        same.ffn_norm = torch.nn.Identity()
        self.assertEqual(len(warmup._collect_v41_hc_configs(model(same))[1]), 0)

    def test_subclasses_and_invalid_weight_layout_are_not_guessed(self):
        class ChangedUnit(DelayedHCUnit):
            pass

        self.assertEqual(
            warmup._collect_v41_hc_configs(model(unit(cls=ChangedUnit))), ({}, {})
        )
        owner = unit()
        owner.fn = owner.fn.t().contiguous().t()
        self.assertIsNone(warmup._unit_key(owner))

    def test_small_prenorm_respects_standalone_dispatch_limits(self):
        for capability, backend, maximum in (
            ((9, 0), "auto", 256),
            ((9, 0), "tilelang_single", 64),
            ((10, 3), "deepgemm", 512),
            ((10, 0), "auto", 512),
            ((10, 0), "tilelang_single", 64),
        ):
            with self.subTest(capability=capability, backend=backend), patch.dict(
                os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": backend}
            ):
                self.assertEqual(warmup._small_prenorm_ms(0, capability), ())
                self.assertEqual(warmup._small_prenorm_ms(3, capability), (1, 2, 3))
                self.assertEqual(
                    warmup._small_prenorm_ms(131072, capability),
                    tuple(range(1, maximum + 1)),
                )

    def test_fused_prewarm_covers_all_decode_split_variants(self):
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))
            )
            stack.enter_context(
                patch.object(warmup.v41_mega_mhc, "_get_sm90_mega_mhc", return_value=None)
            )
            stack.enter_context(
                patch.dict(os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm"})
            )
            standalone = stack.enter_context(
                patch.object(warmup, "_launch_small_prenorm")
            )
            stack.enter_context(patch.object(warmup, "_launch_mega"))
            stack.enter_context(patch.object(warmup, "_launch_tilelang_chain"))
            stack.enter_context(patch.object(warmup, "_launch_tilelang_norm"))
            stack.enter_context(
                patch.object(warmup, "can_fuse_big_pre", return_value=True)
            )
            fused = stack.enter_context(patch.object(warmup, "_launch_fused_pre"))
            warmup.warmup_v41_hc_jit(model(block()), max_m=512, device="cpu")
        self.assertEqual(
            {call.args[1] for call in standalone.call_args_list}, set(range(1, 257))
        )
        covered = {
            min(80, 148 // ((call.args[1] + 63) // 64)) for call in fused.call_args_list
        }
        self.assertEqual(covered, {80, 74, 49, 37, 29, 24, 21, 18})

    def test_sm90_splitk_prewarm_covers_planner_splits(self):
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))
            )
            stack.enter_context(
                patch.object(warmup.v41_mega_mhc, "_get_sm90_mega_mhc", return_value=None)
            )
            stack.enter_context(
                patch.dict(os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm"})
            )
            for name in (
                "_launch_small_prenorm",
                "_launch_mega",
                "_launch_tilelang_chain",
                "_launch_tilelang_norm",
            ):
                stack.enter_context(patch.object(warmup, name))
            stack.enter_context(
                patch.object(warmup, "can_fuse_big_pre", return_value=True)
            )
            stack.enter_context(
                patch.object(
                    warmup.v41_prenorm, "_has_prenorm_gemm", return_value=False
                )
            )
            fused = stack.enter_context(patch.object(warmup, "_launch_fused_pre"))
            warmup.warmup_v41_hc_jit(model(block()), max_m=512, device="cpu")
            tokens = {call.args[1] for call in fused.call_args_list}
            # Without DeepGEMM the planner specializations are the reachable
            # fused-pre launches, one per distinct n_splits.
            expected = {
                t
                for _, t in warmup._fused_pre_splitk_specs(
                    512, 20480, torch.device("cpu")
                )
            }
        self.assertEqual(len(expected), 4)
        self.assertTrue(expected <= tokens)

    def test_mega_representatives_cover_pinned_dg_heuristic_with_bounded_memory(self):
        for sms in (1, 16, 132, 148):
            for maximum in (1, 64, 65, 128, 1024, 131072):
                reps = warmup._mega_representative_ms(maximum, sms)

                # Independent translation of pinned get_num_splits: K=80 blocks.
                def split(m):
                    cap = min(64, max(16, sms // ((m + 63) // 64)))
                    return (80 + ((80 + cap - 1) // cap) - 1) // ((80 + cap - 1) // cap)

                self.assertEqual(
                    {split(m) for m in reps}, {split(m) for m in range(1, maximum + 1)}
                )
                self.assertEqual(len(reps), len({split(m) for m in reps}))
                self.assertTrue(all(1 <= m <= maximum for m in reps))
                self.assertLessEqual(max(reps), sms * 4 + 1)
        self.assertEqual(warmup._mega_representative_ms(0, 148), ())
        self.assertEqual(
            warmup._mega_representative_ms(131072, 148), (1, 193, 321, 449)
        )
        with self.assertRaises(ValueError):
            warmup._mega_representative_ms(1, 0)

    def test_global_switch_and_cpu_skip_without_backend_or_allocation(self):
        with patch.object(
            warmup.common, "model_warm_up_enabled", return_value=False
        ), patch.object(warmup, "_collect_v41_hc_configs") as collect:
            warmup.warmup_v41_hc_jit(None, max_m=131072, device="cuda")
            collect.assert_not_called()
        with patch.object(
            warmup.common, "model_warm_up_enabled", return_value=True
        ), patch.object(warmup, "_collect_v41_hc_configs") as collect:
            warmup.warmup_v41_hc_jit(None, max_m=131072, device="cpu")
            collect.assert_not_called()
        self.assertFalse(warmup._WARMED_KEYS)

    def test_wrong_architecture_and_capture_skip_or_fail_before_clone(self):
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            clone = stack.enter_context(patch.object(warmup, "_clone_unit"))
            with patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)):
                warmup.warmup_v41_hc_jit(None, max_m=1024, device="cpu")
            clone.assert_not_called()
            with patch.object(
                warmup.common,
                "_assert_not_capturing",
                side_effect=RuntimeError("capture"),
            ):
                with self.assertRaisesRegex(RuntimeError, "capture"):
                    warmup.warmup_v41_hc_jit(None, max_m=1024, device="cpu")
            clone.assert_not_called()

    def test_runtime_wrappers_receive_private_weights_and_live_state_is_unchanged(self):
        source = block()
        source.attn_hc.pre_mix_out = torch.full((2, 4), 13.0)
        source.ffn_hc.pre_mix_out = torch.full((2, 4), 17.0)
        previous_pre, next_pre = source.attn_hc.pre_mix_out, source.ffn_hc.pre_mix_out
        pair = warmup._clone_pair(
            (source.attn_hc, source.ffn_hc, source.ffn_norm), "cpu"
        )
        self.assertIs(pair[1]._previous_ref(), pair[0])
        for got, original in zip(pair[:2], (source.attn_hc, source.ffn_hc)):
            self.assertNotEqual(got.fn.data_ptr(), original.fn.data_ptr())
            self.assertNotEqual(got.base.data_ptr(), original.base.data_ptr())
            self.assertNotEqual(got.scale.data_ptr(), original.scale.data_ptr())
        self.assertNotEqual(
            pair[2].weight.data_ptr(), source.ffn_norm.weight.data_ptr()
        )

        def prenorm(residual, fn, eps):
            self.assertEqual(tuple(residual.shape), (1, 6, 4, 5120))
            fn._dsv41_prenorm_tf32_cache = "dummy-cache"
            return torch.zeros(1, 6, 24)

        def mega(
            x, residual, post, comb, previous, following, norm, *, output_fp8=False
        ):
            self.assertIs(previous, pair[0])
            self.assertIs(following, pair[1])
            self.assertEqual(tuple(previous.pre_mix_out.shape), (6, 4))
            following.pre_mix_out = torch.zeros(6, 4)
            return residual, x, post, comb

        with patch.object(warmup.v41_prenorm, "prenorm", side_effect=prenorm):
            warmup._launch_small_prenorm(pair[1], 6, "cpu")
        with patch.object(warmup.v41_mega_mhc, "try_fused_post_pre", side_effect=mega):
            warmup._launch_mega(pair, 6, "cpu")
        self.assertIs(source.attn_hc.pre_mix_out, previous_pre)
        self.assertIs(source.ffn_hc.pre_mix_out, next_pre)
        self.assertIs(source.ffn_hc._previous_ref(), source.attn_hc)
        self.assertFalse(hasattr(source.ffn_hc.fn, "_dsv41_prenorm_tf32_cache"))
        torch.testing.assert_close(previous_pre, torch.full((2, 4), 13.0))
        torch.testing.assert_close(next_pre, torch.full((2, 4), 17.0))

    def test_tilelang_chain_covers_norm_split_sinkhorn_apply_and_inplace_post(self):
        source = unit()
        calls = []
        ops = SimpleNamespace()

        def norm(residual, fn, weight, eps, n_splits):
            calls.append("norm")
            self.assertEqual(n_splits, 1)
            return torch.zeros(1, 65, 24)

        def split(mixes, scale, base, hc, post_scale, eps):
            calls.append("split")
            return (
                torch.ones(1, 65, 4, 1),
                torch.ones(1, 65, 4, 1),
                torch.ones(1, 65, 4, 4),
            )

        def sinkhorn(comb, *, repeat, eps):
            calls.append("sinkhorn")
            self.assertEqual(repeat, 20)
            return comb

        def apply(residual, pre):
            calls.append("apply")
            return residual[:, :, 0, :].contiguous()

        def post(hidden, residual, post, comb, *, out):
            calls.append("post")
            self.assertIs(out, residual)
            return out.fill_(7)

        ops.mhc_pre_norm_fn, ops.mhc_pre_split_mixes = norm, split
        ops.sinkhorn_normalize, ops.mhc_pre_apply_mix, ops.mhc_post = (
            sinkhorn,
            apply,
            post,
        )
        with patch.object(warmup, "_tile_ops", return_value=ops):
            warmup._launch_tilelang_chain(source, 65, "cpu", include_norm=True)
        self.assertEqual(calls, ["norm", "split", "sinkhorn", "apply", "post"])
        self.assertIsNone(source.pre_mix_out)

    def test_entrypoint_dedupes_configs_and_successful_repeated_calls(self):
        root = model(block(), block())
        with contextlib.ExitStack() as stack:
            serialized = self._mock_device(stack)
            small = stack.enter_context(patch.object(warmup, "_launch_small_prenorm"))
            tile = stack.enter_context(patch.object(warmup, "_launch_tilelang_chain"))
            norm = stack.enter_context(patch.object(warmup, "_launch_tilelang_norm"))
            mega = stack.enter_context(patch.object(warmup, "_launch_mega"))
            for _ in range(2):
                warmup.warmup_v41_hc_jit(root, max_m=131072, device="cpu")
            self.assertEqual(small.call_count, 64)
            self.assertEqual(
                [call.args[1] for call in small.call_args_list], list(range(1, 65))
            )
            tile.assert_called_once()
            self.assertEqual(tile.call_args.args[1], 65)
            self.assertTrue(tile.call_args.kwargs["include_norm"])
            self.assertEqual(
                [call.args[1] for call in norm.call_args_list],
                [225, 289, 449, 577, 929, 1185, 2369],
            )
            self.assertEqual(
                [call.args[1] for call in mega.call_args_list], [1, 193, 321, 449]
            )
            serialized.assert_called_once()
        self.assertEqual(len(warmup._WARMED_KEYS), 1)

    def test_sm90_warms_small_prenorm_and_two_kernel_mega(self):
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))
            )
            probe = stack.enter_context(
                patch.object(warmup.v41_mega_mhc, "_get_mega_mhc")
            )
            sms = stack.enter_context(
                patch.object(warmup.common, "_get_deep_gemm_num_sms")
            )
            small = stack.enter_context(patch.object(warmup, "_launch_small_prenorm"))
            tile = stack.enter_context(patch.object(warmup, "_launch_tilelang_chain"))
            mega = stack.enter_context(patch.object(warmup, "_launch_mega"))
            sm90_probe = stack.enter_context(
                patch.object(
                    warmup.v41_mega_mhc, "_get_sm90_mega_mhc", return_value=Mock()
                )
            )
            sm90_mega = stack.enter_context(
                patch.object(warmup, "_launch_sm90_mega")
            )
            warmup.warmup_v41_hc_jit(model(block()), max_m=4, device="cpu")
            self.assertEqual(
                [call.args[1] for call in small.call_args_list], [1, 2, 3, 4]
            )
            tile.assert_called_once()
            self.assertFalse(tile.call_args.kwargs["include_norm"])
            probe.assert_not_called()
            sms.assert_not_called()
            mega.assert_not_called()
            sm90_probe.assert_called_once()
            self.assertEqual(
                [call.args[1] for call in sm90_mega.call_args_list], [1]
            )

    def test_sm90_warms_all_three_two_kernel_regimes_and_largebs(self):
        fake_largebs = SimpleNamespace(
            MAX_TOKENS=512,
            _select_gemm_backend=lambda: "deepgemm",
        )
        orig_clone_unit = warmup._clone_unit
        orig_clone_pair = warmup._clone_pair
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))
            )
            stack.enter_context(
                patch.object(
                    warmup, "_clone_unit", side_effect=lambda u, _d: orig_clone_unit(u, "cpu")
                )
            )
            stack.enter_context(
                patch.object(
                    warmup, "_clone_pair", side_effect=lambda p, _d: orig_clone_pair(p, "cpu")
                )
            )
            stack.enter_context(patch.object(warmup, "_launch_small_prenorm"))
            stack.enter_context(patch.object(warmup, "_launch_tilelang_chain"))
            stack.enter_context(patch.object(warmup, "_launch_tilelang_norm"))
            fused = stack.enter_context(patch.object(warmup, "_launch_fused_pre"))
            stack.enter_context(
                patch.object(
                    warmup.v41_mega_mhc, "_get_sm90_mega_mhc", return_value=Mock()
                )
            )
            stack.enter_context(
                patch.object(
                    warmup.v41_mega_mhc,
                    "_get_sm90_largebs_mega_mhc",
                    return_value=fake_largebs,
                )
            )
            stack.enter_context(
                patch.object(
                    warmup, "_largebs_representative_ms", return_value=(65, 256)
                )
            )
            sm90_mega = stack.enter_context(
                patch.object(warmup, "_launch_sm90_mega")
            )
            sm90_largebs = stack.enter_context(
                patch.object(warmup, "_launch_sm90_largebs")
            )
            warmup.warmup_v41_hc_jit(model(block()), max_m=256, device="cuda:0")
            self.assertEqual(
                [call.args[1] for call in sm90_mega.call_args_list], [1, 16, 25]
            )
            self.assertEqual(
                [
                    (call.args[1], call.kwargs["combine"])
                    for call in sm90_largebs.call_args_list
                ],
                [(65, False), (65, True), (256, False), (256, True)],
            )
            with patch.dict(
                os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "tilelang_splitk"}
            ), patch.object(
                warmup, "can_fuse_big_pre", return_value=True
            ), patch.object(
                warmup, "_fused_pre_splitk_specs", return_value=((20, 65), (10, 225))
            ):
                warmup._WARMED_KEYS.clear()
                fused.reset_mock()
                warmup.warmup_v41_hc_jit(model(block()), max_m=256, device="cpu")
                self.assertEqual(
                    [call.args[1] for call in fused.call_args_list], [1, 65, 225]
                )

    def test_missing_native_backends_compile_reachable_tilelang_fallback_only(self):
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.object(
                    warmup.v41_prenorm, "_has_prenorm_gemm", return_value=False
                )
            )
            stack.enter_context(
                patch.object(warmup.v41_mega_mhc, "_get_mega_mhc", return_value=None)
            )
            small = stack.enter_context(patch.object(warmup, "_launch_small_prenorm"))
            mega = stack.enter_context(patch.object(warmup, "_launch_mega"))
            tile = stack.enter_context(patch.object(warmup, "_launch_tilelang_chain"))
            warmup.warmup_v41_hc_jit(model(block()), max_m=4, device="cpu")
            small.assert_not_called()
            mega.assert_not_called()
            self.assertEqual(tile.call_args.args[1], 1)
            self.assertTrue(tile.call_args.kwargs["include_norm"])

    def test_max_m_and_small_backend_bound_standalone_prewarm(self):
        for maximum, expected in (
            (64, []),
            (65, [65]),
            (95, [65]),
            (96, [65]),
            (192, [65]),
            (256, [65, 225]),
        ):
            with self.subTest(max_m=maximum), contextlib.ExitStack() as stack:
                warmup._WARMED_KEYS.clear()
                self._mock_device(stack)
                stack.enter_context(patch.object(warmup, "_launch_small_prenorm"))
                stack.enter_context(patch.object(warmup, "_launch_mega"))
                tile = stack.enter_context(
                    patch.object(warmup, "_launch_tilelang_chain")
                )
                norm = stack.enter_context(
                    patch.object(warmup, "_launch_tilelang_norm")
                )
                fused = stack.enter_context(patch.object(warmup, "_launch_fused_pre"))
                stack.enter_context(
                    patch.object(warmup, "can_fuse_big_pre", return_value=True)
                )
                warmup.warmup_v41_hc_jit(model(block()), max_m=maximum, device="cpu")
                actual = [
                    c.args[1] for c in tile.call_args_list if c.kwargs["include_norm"]
                ]
                actual.extend(c.args[1] for c in norm.call_args_list)
                self.assertEqual(actual, expected)
                self.assertEqual(
                    [c.args[1] for c in fused.call_args_list],
                    [1, 65] if maximum > 64 else [1],
                )

    def test_missing_small_backend_warms_aligned_small_split_without_mega(self):
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(
                patch.object(
                    warmup.v41_prenorm, "_has_prenorm_gemm", return_value=False
                )
            )
            stack.enter_context(
                patch.object(warmup.v41_mega_mhc, "_get_mega_mhc", return_value=None)
            )
            stack.enter_context(patch.object(warmup, "_launch_tilelang_chain"))
            norm = stack.enter_context(patch.object(warmup, "_launch_tilelang_norm"))
            warmup.warmup_v41_hc_jit(model(block()), max_m=64, device="cpu")
            # Unaligned M now selects the same split specialization as the
            # aligned block, so the chain launch at M=1 covers it alone.
            self.assertEqual([c.args[1] for c in norm.call_args_list], [])

    def test_fused_small_prewarm_does_not_launch_standalone_norm(self):
        source = unit()
        ops = Mock()
        with patch.object(warmup, "_tile_ops", return_value=ops), patch.object(
            warmup.v41_prenorm,
            "prepare_tf32_weight",
            side_effect=AssertionError("native warmup must receive raw FP32 fn"),
        ):
            for tokens, backend in ((1, "deepgemm"), (65, None)):
                warmup._launch_fused_pre(source, tokens, "cpu")
                self.assertEqual(
                    ops.mhc_pre_big_fuse.call_args.kwargs["gemm_backend"], backend
                )
        ops.mhc_pre_norm_fn.assert_not_called()
        ops.mhc_pre_split_mixes.assert_not_called()

    def test_fused_decode_prewarm_uses_raw_fp32_weights(self):
        source = unit()
        ops = Mock()
        with patch.dict(
            os.environ, {"DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm"}
        ), patch.object(warmup, "_tile_ops", return_value=ops), patch.object(
            warmup.v41_prenorm,
            "prepare_tf32_weight",
            side_effect=AssertionError("native warmup must receive raw FP32 fn"),
        ):
            for tokens in (1, 65, 384, 512):
                warmup._launch_fused_pre(source, tokens, "cpu")
                self.assertIs(ops.mhc_pre_big_fuse.call_args.args[1], source.fn)
                self.assertEqual(
                    ops.mhc_pre_big_fuse.call_args.kwargs["gemm_backend"], "deepgemm"
                )

    def test_failure_is_not_marked_warm_and_same_configuration_can_retry(self):
        root = model(block())
        with contextlib.ExitStack() as stack:
            self._mock_device(stack)
            stack.enter_context(patch.object(warmup, "_launch_small_prenorm"))
            stack.enter_context(patch.object(warmup, "_launch_mega"))
            tile = stack.enter_context(
                patch.object(
                    warmup,
                    "_launch_tilelang_chain",
                    side_effect=RuntimeError("bad shape"),
                )
            )
            with self.assertRaisesRegex(RuntimeError, "bad shape"):
                warmup.warmup_v41_hc_jit(root, max_m=4, device="cpu")
            self.assertFalse(warmup._WARMED_KEYS)
            tile.side_effect = None
            warmup.warmup_v41_hc_jit(root, max_m=4, device="cpu")
            self.assertFalse(tile.call_args.kwargs["include_norm"])
            self.assertEqual(len(warmup._WARMED_KEYS), 1)

    def test_reachable_wrappers_returning_none_fail_loudly(self):
        dummy = unit()
        with patch.object(warmup.v41_prenorm, "prenorm", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "small prenorm"):
                warmup._launch_small_prenorm(dummy, 1, "cpu")
        owner = block()
        pair = warmup._clone_pair((owner.attn_hc, owner.ffn_hc, owner.ffn_norm), "cpu")
        with patch.object(warmup.v41_mega_mhc, "try_fused_post_pre", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "mega_mhc"):
                warmup._launch_mega(pair, 1, "cpu")

    def test_launch_sm90_mega_warms_all_output_fp8_and_combine_combinations(self):
        owner = block()
        pair = warmup._clone_pair((owner.attn_hc, owner.ffn_hc, owner.ffn_norm), "cpu")
        with patch.object(warmup.v41_mega_mhc, "try_fused_post_pre", return_value=(None,)) as fused:
            warmup._launch_sm90_mega(pair, 1, "cpu")
        combos = {
            (bool(c.kwargs.get("output_fp8", False)), bool(c.kwargs.get("combine", False)))
            for c in fused.call_args_list
        }
        self.assertEqual(
            combos,
            {(False, False), (False, True), (True, False), (True, True)},
        )


if __name__ == "__main__":
    unittest.main()
