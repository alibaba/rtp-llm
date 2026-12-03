"""Host tests for RTP admission, optional kernel ABI, fallback and model wiring."""

import os
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from rtp_llm.models_py.distributed import collective_torch as collective
from rtp_llm.models_py.distributed import sm120_fused_gemm_allreduce as fused
from rtp_llm.models_py.distributed.rank_layout import Group


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.dict(os.environ))
        os.environ.pop("QWEN_SM120_FUSED_GEMM_AR", None)
        patches.enter_context(patch.object(fused, "_FUSED_COMM", None))
        patches.enter_context(
            patch.object(fused.dist, "get_world_size", return_value=2)
        )
        patches.enter_context(
            patch.object(torch.cuda, "is_available", return_value=True)
        )
        patches.enter_context(
            patch.object(torch.cuda, "device", return_value=MagicMock())
        )
        self.capturing = patches.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        self.props = patches.enter_context(
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(
                    major=12, minor=0, multi_processor_count=110
                ),
            )
        )
        self.loader = patches.enter_context(patch.object(fused, "_load_kernel"))
        self.factory = self.loader.return_value
        self.group = object()
        self.device = torch.device("cuda", 0)
        self.workspace = self.factory.return_value
        self.workspace.group = self.group
        self.workspace.device = self.device
        self.workspace.max_numel = 1024
        self.workspace.ce_wait_mode = 4
        self.exchange = patches.enter_context(
            patch.object(
                fused,
                "exchange_group_state",
                side_effect=lambda group, state, tag: [state, state],
            )
        )

    def init(self, **kwargs):
        return fused.init_sm120_fused_gemm_allreduce(self.group, self.device, **kwargs)

    def test_disabled_or_partial_optin(self):
        for flag in ("0", "auto", ""):
            with (
                self.subTest(flag=flag),
                patch.dict(os.environ, QWEN_SM120_FUSED_GEMM_AR=flag),
            ):
                self.assertIsNone(self.init(max_numel=1024))
        self.loader.assert_not_called()

        def disabled_peer(group, state, tag):
            return [state, [False, None, None, None]]

        self.exchange.side_effect = disabled_peer
        self.assertIsNone(self.init(enabled=True))
        self.factory.assert_not_called()

    def test_unbudgeted_eager_init_requires_explicit_enable(self):
        self.assertIsNone(self.init())
        self.loader.assert_not_called()
        with patch.dict(os.environ, QWEN_SM120_FUSED_GEMM_AR="1"):
            self.assertIsNotNone(self.init())
        self.assertEqual(
            self.factory.call_args.kwargs["max_numel"], fused.DEFAULT_MAX_NUMEL
        )

    def test_ineligible_device_skips_workspace_import(self):
        for major, sms in ((9, 132), (12, 120)):
            with self.subTest(major=major, sms=sms):
                self.props.return_value = SimpleNamespace(
                    major=major, minor=0, multi_processor_count=sms
                )
                self.assertIsNone(self.init(enabled=True))
        self.assertIsNone(
            fused.init_sm120_fused_gemm_allreduce(self.group, "cpu", enabled=True)
        )
        self.loader.assert_not_called()

    def test_configuration_or_peer_import_error(self):
        for capacity in (0, "invalid"):
            with self.subTest(capacity=capacity):
                self.assertIsNone(self.init(enabled=True, max_numel=capacity))
        for peer in (
            [True, 2048, 4, None],
            [True, 1024, 3, None],
            [True, 1024, 4, "missing wheel"],
        ):
            with self.subTest(peer=peer):
                self.exchange.side_effect = lambda group, state, tag: [state, peer]
                self.assertIsNone(self.init(enabled=True, max_numel=1024))
        self.factory.assert_not_called()

    def test_workspace_ownership(self):
        comm = self.init(max_numel=1024)
        self.factory.assert_called_once_with(
            self.group, device=self.device, max_numel=1024, ce_wait_mode=4
        )
        self.exchange.reset_mock()
        self.assertIs(comm, self.init())
        self.exchange.assert_not_called()
        self.assertIs(comm, fused.get_sm120_fused_gemm_allreduce())
        self.workspace.agree_all.return_value = True
        self.assertTrue(comm.agree_fuse(True))
        self.workspace.agree_all.assert_called_once_with(True)
        comm.destroy()
        self.assertIsNone(fused.get_sm120_fused_gemm_allreduce())
        self.assertFalse(comm.agree_fuse(True))
        self.assertFalse(comm.can_fuse(None, None, None, None))
        self.workspace.destroy.assert_called_once_with()
        self.assertIsNot(self.init(max_numel=1024), comm)
        fused.destroy_sm120_fused_gemm_allreduce()
        fused.destroy_sm120_fused_gemm_allreduce()
        self.assertEqual(self.workspace.destroy.call_count, 2)
        self.assertIsNone(fused.get_sm120_fused_gemm_allreduce())

    def test_collective_setup_failure(self):
        self.factory.side_effect = RuntimeError("JIT failed")
        self.assertIsNone(self.init(enabled=True))
        self.assertIsNone(fused.get_sm120_fused_gemm_allreduce())
        self.workspace.destroy.assert_not_called()

    def test_local_capture_vetoes_every_rank_before_kernel_collectives(self):
        self.capturing.return_value = True
        self.assertIsNone(self.init(enabled=True))
        _, local, tag = self.exchange.call_args.args
        self.assertEqual(tag, "sm120_gemm_ar_preflight")
        self.assertIn("CUDA Graph capture", local[3])
        self.loader.assert_not_called()
        self.capturing.return_value = False
        self.exchange.side_effect = lambda group, state, tag: [state, local]
        self.assertIsNone(self.init(enabled=True))
        self.factory.assert_not_called()

    def test_unexpected_partial_construction_cannot_enter_subset_teardown(self):
        def peer_failed(group, state, tag):
            return (
                [state, [False, "failed"]]
                if tag.endswith("initialized")
                else [state, state]
            )

        self.exchange.side_effect = peer_failed
        with self.assertRaisesRegex(RuntimeError, "Non-atomic"):
            self.init(enabled=True)
        self.workspace.destroy.assert_not_called()
        self.factory.assert_called_once()


class ModelCapacityTest(unittest.TestCase):
    def test_capacity_follows_active_projection_and_scheduler(self):
        from rtp_llm.ops import RoleType, SpeculativeType

        layer = nn.Identity()
        layer.forward_all_reduce = lambda *args: None
        layer.scale_ue8m0, layer.bias, layer.N, layer.K = True, None, 2560, 3072
        model = SimpleNamespace(
            py_model=nn.Module(), model_config=SimpleNamespace(max_seq_len=32768)
        )
        model.py_model.o_proj = layer
        fifo = SimpleNamespace(max_batch_tokens_size=180224, prefill_chunk_size=0)
        engine = SimpleNamespace(
            parallelism_config=SimpleNamespace(role_type=RoleType.PREFILL),
            sp_config=SimpleNamespace(type=SpeculativeType.MTP, gen_num_per_cycle=3),
            runtime_config=SimpleNamespace(
                fifo_scheduler_config=fifo, max_generate_batch_size=16
            ),
        )

        def wanted():
            return fused._model_workspace_numel([model], engine)

        self.assertEqual(wanted(), 180224 * 2560)
        fifo.max_batch_tokens_size = 16384
        self.assertEqual(wanted(), 32768 * 2560)
        fifo.prefill_chunk_size = 8192
        self.assertEqual(wanted(), 8192 * 2560)
        engine.parallelism_config.role_type = RoleType.DECODE
        self.assertEqual(wanted(), 64 * 2560)
        engine.parallelism_config.role_type = RoleType.PDFUSION
        self.assertEqual(wanted(), (8192 + 64) * 2560)
        engine.sp_config.type = SpeculativeType.NONE
        engine.parallelism_config.role_type = RoleType.DECODE
        self.assertEqual(wanted(), 16 * 2560)
        layer.scale_ue8m0 = False
        self.assertEqual(wanted(), 0)

    def test_workspace_budget_and_native_alignment_thresholds(self):
        gib = 1024**3
        self.assertEqual(
            fused._workspace_budget(20 * gib, 72 * gib, 0, 0), 72 * gib // 100
        )
        self.assertEqual(fused._workspace_budget(6 * gib, 72 * gib, 4096, 2048), 0)

        # Two capacities fit in each mocked allocation unit. The chooser must
        # select the largest feasible one and use the requested TP topology.
        def size(capacity, tp_size):
            self.assertEqual(tp_size, 4)
            return 100 + ((capacity + 1) // 2) * 16

        api = SimpleNamespace(sm120_fp8=SimpleNamespace(workspace_total_bytes=size))
        with patch.dict(sys.modules, {"rtp_kernel.gemm_ar": api}):
            for budget, expected in (
                (0, 0),
                (115, 0),
                (116, 2),
                (131, 2),
                (132, 4),
                (500, 9),
            ):
                with self.subTest(budget=budget):
                    self.assertEqual(fused._affordable_numel(9, budget, 4), expected)

    def test_deferred_opt_out_and_mixed_ranks_skip_post_load_collectives(self):
        group = object()
        with (
            patch.object(fused, "_DEFERRED_TP_GROUP", None),
            patch.object(fused, "exchange_group_state") as vote,
            patch.object(fused.dist, "all_gather_object") as gather,
        ):
            device = torch.device("cuda", 0)
            for flag, major, peer, expected_local in (
                ("0", 12, True, False),
                (None, 9, True, False),
                (None, 12, False, True),
                (None, 12, True, True),
            ):
                with (
                    self.subTest(flag=flag, major=major, peer=peer),
                    patch.dict(os.environ),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(
                        torch.cuda,
                        "get_device_properties",
                        return_value=SimpleNamespace(
                            major=major,
                            minor=0,
                            multi_processor_count=110,
                        ),
                    ),
                ):
                    if flag is None:
                        os.environ.pop("QWEN_SM120_FUSED_GEMM_AR", None)
                    else:
                        os.environ["QWEN_SM120_FUSED_GEMM_AR"] = flag
                    vote.side_effect = lambda group, local, tag: [local, peer]
                    fused.defer_model_gemm_allreduce(group, device)
                    self.assertEqual(vote.call_args.args[1], expected_local)
                    if not (expected_local and peer):
                        fused.prepare_model_gemm_allreduce([], None)
                        gather.assert_not_called()
            self.assertIs(fused._DEFERRED_TP_GROUP, group)
            fused.destroy_sm120_fused_gemm_allreduce()
            self.assertIsNone(fused._DEFERRED_TP_GROUP)

    def test_prepare_uses_common_rank_budget_or_declines(self):
        group = object()
        engine = SimpleNamespace(
            parallelism_config=SimpleNamespace(tp_size=2, local_rank=0),
            runtime_config=SimpleNamespace(reserve_runtime_mem_mb=0),
            kv_cache_config=SimpleNamespace(kv_cache_mem_mb=-1),
        )
        with (
            patch.object(fused, "_DEFERRED_TP_GROUP", group),
            patch.object(fused, "_FUSED_COMM", None),
            patch.object(
                torch.cuda, "mem_get_info", return_value=(20 * 1024**3, 72 * 1024**3)
            ),
            patch.object(fused, "_model_workspace_numel", return_value=49152 * 2560),
            patch.dict(
                sys.modules,
                {
                    "rtp_kernel.gemm_ar": SimpleNamespace(
                        sm120_fp8=SimpleNamespace(
                            workspace_total_bytes=lambda count, tp: count * 4
                        )
                    )
                },
            ),
            patch.object(fused.dist, "all_gather_object") as vote,
            patch.object(fused, "init_sm120_fused_gemm_allreduce") as init,
        ):
            for peer in (24576 * 2560, 0):

                def set_peer(peers, local, group):
                    peers[:] = [local, peer]

                vote.side_effect = set_peer
                fused.prepare_model_gemm_allreduce([], engine)
                if peer:
                    init.assert_called_once_with(
                        group, torch.device("cuda", 0), max_numel=peer, enabled=True
                    )
                    init.reset_mock()
                else:
                    init.assert_not_called()
            # A rank with an older wheel has no authoritative footprint. Its
            # zero capacity must still be published to all peers.
            with patch.dict(
                sys.modules, {"rtp_kernel.gemm_ar": SimpleNamespace(sm120_fp8=object())}
            ):

                def legacy_peer(peers, local, group):
                    self.assertEqual(local, 0)
                    peers[:] = [local, 4096]

                vote.side_effect = legacy_peer
                fused.prepare_model_gemm_allreduce([], engine)
                init.assert_not_called()


class KernelContractTest(unittest.TestCase):
    def test_optional_kernel_contract(self):
        with patch.dict(sys.modules, {"rtp_kernel.gemm_ar": None}):
            with self.assertRaises(ImportError):
                fused._load_kernel(2)
        api = SimpleNamespace(
            Sm120Fp8GemmAllReduceWorkspace=MagicMock(), SUPPORTED_WORLD_SIZES=(2,)
        )
        with patch.dict(
            sys.modules, {"rtp_kernel.gemm_ar": SimpleNamespace(sm120_fp8=api)}
        ):
            self.assertIs(fused._load_kernel(2), api.Sm120Fp8GemmAllReduceWorkspace)
            with self.assertRaisesRegex(RuntimeError, "TP4"):
                fused._load_kernel(4)
            api.Sm120Fp8GemmAllReduceWorkspace.agree_all = None
            with self.assertRaisesRegex(RuntimeError, "agree_all"):
                fused._load_kernel(2)

    def test_gpu_target_requires_compatible_wheel(self):
        from rtp_llm.models_py.distributed.test.sm120_fused_gemm_allreduce_integration_test import (
            _assert_rtp_kernel_available,
        )

        older = SimpleNamespace(sm120_fp8=SimpleNamespace(SUPPORTED_WORLD_SIZES=(2,)))
        for pkg, tp in ((None, 2), (older, 4)):
            with (
                patch.dict(sys.modules, {"rtp_kernel.gemm_ar": pkg}),
                self.assertRaises(AssertionError),
            ):
                _assert_rtp_kernel_available(tp)

    def test_collective_entry(self):
        from rtp_llm.models_py.utils import arch

        with ExitStack() as stack:
            for target, name, value in (
                (arch, "is_cuda", True),
                (fused.dist, "is_initialized", True),
                (collective, "_get_group", object()),
                (collective, "_get_all_reduce_module", MagicMock()),
            ):
                stack.enter_context(patch.object(target, name, return_value=value))
            stack.enter_context(patch.object(collective, "_canonical_p2p", None))
            init = stack.enter_context(
                patch.object(fused, "init_sm120_fused_gemm_allreduce")
            )
            defer = stack.enter_context(
                patch.object(fused, "defer_model_gemm_allreduce")
            )
            for deferred in (False, True):
                for tp, local in (
                    (2, True),
                    (4, True),
                    (8, True),
                    (3, True),
                    (8, False),
                ):
                    with patch.object(
                        collective, "_tp_group_is_single_node", return_value=local
                    ):
                        collective._init_all_reduce(
                            SimpleNamespace(tp_size=tp, local_rank=0), None, deferred
                        )
                    accepted = tp in (2, 4, 8) and local
                    self.assertEqual(init.call_count, int(accepted and not deferred))
                    self.assertEqual(defer.call_count, int(accepted and deferred))
                    init.reset_mock()
                    defer.reset_mock()


class _Linear(nn.Module):
    scale_ue8m0 = True
    bias = None

    def __init__(self):
        super().__init__()
        self.weight = self.weight_scales = torch.ones(2, 2)

    def forward(self, x, out=None, input_scales=None):
        return x.clone() if out is None else out.copy_(x)

    def forward_all_reduce(self, x, group, *, fallback_all_reduce):
        return fused.fused_fp8_linear_all_reduce(
            self,
            x,
            x,
            group=group,
            fallback_all_reduce=fallback_all_reduce,
            fallback_gemm=lambda: self(x),
        )


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.comm = MagicMock()
        self.comm._closed = False
        self.comm.can_fuse.return_value = True
        self.comm.agree_fuse.side_effect = bool
        p = patch.object(fused, "_FUSED_COMM", self.comm)
        p.start()
        self.addCleanup(p.stop)
        self.linear = _Linear()
        self.x = torch.ones(2, 2)
        self.reduce = MagicMock(side_effect=lambda x, group: x * 2)

    def project(self, group=Group.TP, **kwargs):
        return fused.fused_fp8_linear_all_reduce(
            self.linear,
            self.x,
            self.x,
            group=group,
            fallback_all_reduce=self.reduce,
            **kwargs,
        )

    def test_dispatch_and_veto(self):
        self.assertIs(self.project(), self.comm.fused_gemm_allreduce.return_value)
        self.reduce.assert_not_called()
        self.comm.agree_fuse.assert_called_once_with(True)
        for group, bias, ue8m0 in (
            (Group.DP, None, True),
            (Group.TP, self.x, True),
            (Group.TP, None, False),
        ):
            self.comm.agree_fuse.reset_mock()
            self.linear.bias, self.linear.scale_ue8m0 = bias, ue8m0
            self.assertTrue(torch.equal(self.project(group), self.x * 2))
            self.assertEqual(self.comm.agree_fuse.call_count, int(group == Group.TP))
        self.linear.scale_ue8m0 = True
        self.comm.agree_fuse.side_effect = lambda _: False
        self.comm.agree_fuse.reset_mock()
        self.assertTrue(torch.equal(self.project(), self.x * 2))
        self.comm.agree_fuse.assert_called_once_with(True)

    def test_hooks_and_out_of_place_reduction(self):
        def change(module, args, output):
            return output + 4

        with self.linear.register_forward_hook(change):
            out = torch.empty_like(self.x)
            self.assertIs(self.project(out=out), out)
            self.assertTrue(torch.equal(out, 2 * (self.x + 4)))
            self.comm.agree_fuse.assert_called_once_with(False)
            self.reduce.assert_called_once()
        wrapper = nn.Module()
        wrapper._deepgemm_linear = self.linear
        wrapper._flashinfer_linear = nn.Identity()
        self.assertFalse(fused.has_linear_hooks(wrapper))
        with self.linear.register_forward_hook(change):
            self.assertTrue(fused.has_linear_hooks(wrapper))
        with wrapper._flashinfer_linear.register_forward_pre_hook(lambda m, args: None):
            self.assertTrue(fused.has_linear_hooks(wrapper))
        for owner in (wrapper, self.linear):
            with patch.object(owner, "forward", wraps=owner.forward):
                self.assertTrue(fused.has_linear_hooks(wrapper))

    def test_dense_down_projection(self):
        from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP

        x = torch.ones(2, 4)
        self.comm.fused_gemm_allreduce.return_value = x
        for k, tp, accept in ((1536, 4, True), (1536, 4, False), (768, 8, True)):
            m = DenseMLP.__new__(DenseMLP)
            nn.Module.__init__(m)
            m.is_gated, m._fuse_silu_quant, m.activation_type = True, False, None
            m.parallelism_config = SimpleNamespace(get_ffn_tp_size=lambda: tp)
            m.up_proj = lambda x: x.new_ones((x.shape[0], 2 * k))
            m.act_fn = lambda up: up[:, :k]
            m.down_proj = _Linear()
            m.down_proj.K, m.down_proj.supports_fused_silu_quant = k, True
            prepared = m.down_proj.forward_silu_and_mul_quantized_all_reduce = (
                MagicMock(return_value=x if accept else None)
            )
            plain = m.down_proj.forward_all_reduce = MagicMock(
                wraps=m.down_proj.forward_all_reduce
            )
            m.tp_all_reduce = self.reduce
            self.reduce.reset_mock()
            result = m(x)
            self.assertEqual(prepared.call_count, int(k % 512 == 0))
            self.assertEqual(plain.call_count, int(k % 512 != 0))
            self.assertEqual(self.reduce.call_count, int(not accept))
            if accept:
                self.assertIs(result, x)
            else:
                self.assertTrue(torch.all(result == 2))
            if tp == 8:
                hook = MagicMock(side_effect=lambda _, args, out: torch.zeros_like(out))
                self.reduce.reset_mock()
                self.comm.fused_gemm_allreduce.reset_mock()
                with m.down_proj.register_forward_hook(hook):
                    self.assertEqual(m(x).count_nonzero().item(), 0)
                hook.assert_called_once()
                self.reduce.assert_called_once()
                self.comm.fused_gemm_allreduce.assert_not_called()

    def test_attention_and_gdn_entry(self):
        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextGatedDeltaNet
        from rtp_llm.models_py.modules.hybrid.causal_attention import CausalAttention

        projection = _Linear()
        projection.forward_all_reduce = MagicMock(return_value=self.x)
        attn = CausalAttention.__new__(CausalAttention)
        nn.Module.__init__(attn)
        attn.tp_size, attn.layer_idx, attn.qk_fuse_norm = 2, 0, None
        attn.qkv_proj, attn.o_proj, attn.tp_all_reduce = (
            nn.Identity(),
            projection,
            self.reduce,
        )
        fmha = SimpleNamespace(forward=lambda qkv, cache, layer: qkv)
        self.assertIs(attn(self.x, fmha, None), self.x)
        projection.forward_all_reduce.assert_called_once()
        self.reduce.assert_not_called()

        gdn = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
        nn.Module.__init__(gdn)
        gdn.local_num_v_heads, gdn.head_v_dim, gdn.out_proj = 1, 2, projection
        gdn.norm = nn.Identity()
        gdn.norm.forward_project_all_reduce = MagicMock(return_value=self.x)
        result = gdn._output_project_all_reduce(
            self.x, self.x, group=Group.TP, fallback_all_reduce=self.reduce
        )
        self.assertIs(result, self.x)
        args, kwargs = gdn.norm.forward_project_all_reduce.call_args
        self.assertEqual(args[0].shape, (2, 2))
        self.assertIs(args[2], projection)
        self.assertEqual(
            kwargs, {"group": Group.TP, "fallback_all_reduce": self.reduce}
        )


if __name__ == "__main__":
    unittest.main()
