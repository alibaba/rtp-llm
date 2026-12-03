import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.models_py.distributed import all_reduce as parent
from rtp_llm.models_py.distributed.flashinfer_ipc_all_reduce import (
    FlashInferIpcAllReduce,
    IpcInitializationError,
)
from rtp_llm.models_py.modules.qwen4_exp import tp_reduce


class TargetReducePolicyTest(unittest.TestCase):
    MAX_BYTES = 256 * 2560 * 2
    META_BYTES = 4096
    REQUIRED_BYTES = 8 * 1024 * 1024 + 2 * MAX_BYTES + META_BYTES

    def communicator(self, **overrides):
        values = dict(
            disabled=False,
            cpp_small_enabled=True,
            group=object(),
            device=torch.device("cuda:0"),
            _workspace=SimpleNamespace(
                ops=SimpleNamespace(meta_size=MagicMock(return_value=self.META_BYTES))
            ),
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def prepare(
        self,
        peers=None,
        config=None,
        parallelism=None,
        communicator=None,
        free_bytes=None,
        ctor_error=None,
    ):
        config = config or SimpleNamespace(is_mtp=False, hidden_size=2560)
        parallelism = parallelism or SimpleNamespace(
            role_type="DECODE", tp_size=2, dp_size=1, local_world_size=2
        )
        communicator = communicator or self.communicator()
        free_bytes = self.REQUIRED_BYTES if free_bytes is None else free_bytes

        def exchange(group, state, tag):
            self.assertIs(group, communicator.group)
            self.assertEqual(tag, "qwen4_target_memory")
            return [state, None] if peers is None else [state, *peers]

        with (
            patch.object(tp_reduce, "get_all_reduce", return_value=communicator),
            patch.object(
                tp_reduce, "exchange_group_state", side_effect=exchange
            ) as gather,
            patch.object(
                torch.cuda, "mem_get_info", return_value=(free_bytes, 2 * free_bytes)
            ) as mem_info,
            patch.object(
                tp_reduce, "Qwen4TargetReduce", side_effect=ctor_error
            ) as constructor,
        ):
            result = tp_reduce.prepare_target_reduce(config, parallelism)
        return result, gather, mem_info, constructor, communicator

    def test_agreed_memory_constructs_target_reduce(self):
        result, gather, mem_info, constructor, communicator = self.prepare()
        self.assertIs(result, constructor.return_value)
        constructor.assert_called_once_with(communicator, max_bytes=self.MAX_BYTES)
        communicator._workspace.ops.meta_size.assert_called_once_with()
        mem_info.assert_called_once_with(communicator.device)
        gather.assert_called_once_with(communicator.group, None, "qwen4_target_memory")

    def test_pdfusion_and_enum_style_roles_are_eligible(self):
        for role in ("PDFUSION", "RoleType.DECODE"):
            with self.subTest(role=role):
                result, _, _, constructor, _ = self.prepare(
                    parallelism=SimpleNamespace(
                        role_type=role, tp_size=2, dp_size=1, local_world_size=2
                    )
                )
                self.assertIs(result, constructor.return_value)

    def test_insufficient_local_memory_is_exchanged_and_skips_workspace(self):
        result, gather, _, constructor, communicator = self.prepare(
            free_bytes=self.REQUIRED_BYTES - 1
        )
        self.assertIsNone(result)
        gather.assert_called_once_with(
            communicator.group,
            "insufficient free memory for target IPC workspace",
            "qwen4_target_memory",
        )
        constructor.assert_not_called()

    def test_peer_memory_failure_keeps_existing_reducer(self):
        result, gather, _, constructor, _ = self.prepare(peers=["peer out of memory"])
        self.assertIsNone(result)
        gather.assert_called_once()
        constructor.assert_not_called()

    def test_memory_probe_failure_is_exchanged_without_raising(self):
        communicator = self.communicator()
        communicator._workspace.ops.meta_size.side_effect = RuntimeError("meta failed")
        result, gather, mem_info, constructor, _ = self.prepare(
            communicator=communicator
        )
        self.assertIsNone(result)
        self.assertEqual(gather.call_args.args[1], "meta failed")
        mem_info.assert_not_called()
        constructor.assert_not_called()

    def test_workspace_initialization_failure_falls_back(self):
        result, gather, _, constructor, communicator = self.prepare(
            ctor_error=IpcInitializationError("setup failed")
        )
        self.assertIsNone(result)
        gather.assert_called_once()
        constructor.assert_called_once_with(communicator, max_bytes=self.MAX_BYTES)

    def test_ineligible_models_topologies_and_communicators_do_not_exchange(self):
        topology = dict(role_type="DECODE", tp_size=2, dp_size=1, local_world_size=2)
        cases = [
            ("mtp", SimpleNamespace(is_mtp=True, hidden_size=2560), topology, {}),
            (
                "hidden_size",
                SimpleNamespace(is_mtp=False, hidden_size=4096),
                topology,
                {},
            ),
        ]
        for key, value in (
            ("role_type", "PREFILL"),
            ("tp_size", 4),
            ("dp_size", 2),
            ("local_world_size", 1),
        ):
            cases.append(
                (
                    key,
                    SimpleNamespace(is_mtp=False, hidden_size=2560),
                    {**topology, key: value},
                    {},
                )
            )
        for key in ("disabled", "cpp_small_enabled"):
            cases.append(
                (
                    key,
                    SimpleNamespace(is_mtp=False, hidden_size=2560),
                    topology,
                    {key: key == "disabled"},
                )
            )
        for name, config, parallelism, overrides in cases:
            with self.subTest(case=name):
                result, gather, mem_info, constructor, _ = self.prepare(
                    config=config,
                    parallelism=SimpleNamespace(**parallelism),
                    communicator=self.communicator(**overrides),
                )
                self.assertIsNone(result)
                gather.assert_not_called()
                mem_info.assert_not_called()
                constructor.assert_not_called()

    def test_missing_communicator_does_not_exchange_or_allocate(self):
        with (
            patch.object(tp_reduce, "get_all_reduce", return_value=None),
            patch.object(tp_reduce, "exchange_group_state") as gather,
            patch.object(tp_reduce, "Qwen4TargetReduce") as constructor,
        ):
            result = tp_reduce.prepare_target_reduce(
                SimpleNamespace(is_mtp=False, hidden_size=2560),
                SimpleNamespace(
                    role_type="DECODE", tp_size=2, dp_size=1, local_world_size=2
                ),
            )
        self.assertIsNone(result)
        gather.assert_not_called()
        constructor.assert_not_called()


class TpRegisteredInputTest(unittest.TestCase):
    def workspace(self, enabled):
        workspace = FlashInferIpcAllReduce.__new__(FlashInferIpcAllReduce)
        workspace.registered_graph_inputs = enabled
        workspace.capture_calls = 0
        workspace.handle = 73
        workspace.buffer = [912]
        workspace.rank = 0
        workspace.max_bytes = 163840
        workspace.ops = MagicMock()
        return workspace

    def test_capture_registration_exchanges_local_failures_and_zero_call_ranks(self):
        for local_calls, peer_calls, local_error, peer_error in (
            (0, 1, False, False),
            (1, 0, False, False),
            (1, 1, True, False),
            (1, 1, False, True),
        ):
            with self.subTest(
                local_calls=local_calls,
                peer_calls=peer_calls,
                local_error=local_error,
                peer_error=peer_error,
            ):
                workspace = self.workspace(True)
                workspace.group = object()
                workspace.capture_calls = local_calls
                workspace.ops.get_graph_buffer_ipc_meta.return_value = (
                    list(range(64)),
                    [] if local_error else [0],
                )

                def exchange(group, value, tag):
                    return [
                        value,
                        (
                            "peer error" if peer_error else None,
                            peer_calls,
                            list(range(64)),
                            [0],
                        ),
                    ]

                with (
                    patch("torch.cuda.is_current_stream_capturing", return_value=False),
                    patch(
                        "rtp_llm.models_py.distributed.flashinfer_ipc_all_reduce.exchange_group_state",
                        side_effect=exchange,
                    ) as gather,
                    patch(
                        "torch.distributed.all_gather_object",
                        side_effect=AssertionError("GPU metadata exchange"),
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "across TP ranks"):
                        workspace.finish_graph_capture()
                gather.assert_called_once()
                workspace.ops.register_graph_buffers.assert_not_called()

    def test_capture_registration_keeps_zero_and_nonzero_exchange_on_cpu(self):
        for calls in (0, 2):
            with self.subTest(calls=calls):
                workspace = self.workspace(True)
                workspace.group = object()
                workspace.capture_calls = calls
                handle, offsets = list(range(64)), [0, 16]
                workspace.ops.get_graph_buffer_ipc_meta.return_value = handle, offsets
                peer = [None, calls, list(reversed(handle)), [4, 20]]

                def exchange(group, state, tag):
                    return [state, peer]

                with (
                    patch("torch.cuda.is_current_stream_capturing", return_value=False),
                    patch(
                        "rtp_llm.models_py.distributed.flashinfer_ipc_all_reduce.exchange_group_state",
                        side_effect=exchange,
                    ) as exchange_state,
                    patch(
                        "torch.distributed.all_gather_object",
                        side_effect=AssertionError("GPU metadata exchange"),
                    ),
                    patch(
                        "torch.cuda.synchronize",
                        side_effect=AssertionError("device synchronization"),
                    ),
                ):
                    workspace.finish_graph_capture()
                exchange_state.assert_called_once()
                self.assertEqual(workspace.capture_calls, 0)
                if calls:
                    workspace.ops.register_graph_buffers.assert_called_once_with(
                        73, [handle, peer[2]], [offsets, peer[3]]
                    )
                else:
                    workspace.ops.get_graph_buffer_ipc_meta.assert_not_called()
                    workspace.ops.register_graph_buffers.assert_not_called()

    def test_large_prefill_requires_opt_in_exact_domain_and_eager_execution(self):
        workspace = self.workspace(False)
        workspace.max_bytes = 128 * 1024 * 1024
        for enabled, capturing, rows, expected in (
            (False, False, 4096, False),
            (True, False, 4096, True),
            (True, True, 4096, False),
            (True, False, 4097, False),
            (True, False, 12288, True),
            (True, False, 32, True),
        ):
            workspace.large_prefill = enabled
            with patch(
                "torch.cuda.is_current_stream_capturing", return_value=capturing
            ):
                self.assertEqual(
                    workspace.is_buffer_size_sufficient(2, rows, 2560, torch.bfloat16),
                    expected,
                )
                self.assertFalse(
                    workspace.is_buffer_size_sufficient(4, rows, 2560, torch.bfloat16)
                )
                self.assertFalse(
                    workspace.is_buffer_size_sufficient(2, rows, 2560, torch.float32)
                )

    def test_direct_registration_requires_capture_opt_in_and_disjoint_storage(self):
        base = torch.empty(200)
        source = base[:100]
        separate = torch.empty_like(source)
        partial = base[48:148]
        for enabled, capturing, output, expected in (
            (False, True, separate, 912),
            (True, False, separate, 912),
            (True, True, source, 912),
            (True, True, partial, 912),
            (True, True, separate, 0),
        ):
            workspace = self.workspace(enabled)
            with patch(
                "torch.cuda.is_current_stream_capturing", return_value=capturing
            ):
                actual = workspace.all_reduce(source, output)
            self.assertIs(actual, output)
            workspace.ops.all_reduce.assert_called_once_with(
                73, source, output, expected, 163840, 36
            )
            self.assertEqual(workspace.capture_calls, int(capturing))

    def test_independent_storage_wrappers_with_overlapping_addresses_stage(self):
        import numpy as np

        buffer = np.empty(200, dtype=np.float32)
        source = torch.from_numpy(buffer[:100])
        output = torch.from_numpy(buffer[48:148])
        self.assertNotEqual(
            source.untyped_storage().data_ptr(), output.untyped_storage().data_ptr()
        )
        workspace = self.workspace(True)
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            workspace.all_reduce(source, output)
        workspace.ops.all_reduce.assert_called_once_with(
            73, source, output, 912, 163840, 36
        )

    def test_draft_capture_disabled_and_eager_never_request_direct_input(self):
        communicator = parent.IpcAllReduce.__new__(parent.IpcAllReduce)
        communicator._workspace = self.workspace(True)
        communicator.should_use = MagicMock(return_value=True)
        tensor = torch.empty(4, 2560)
        for allowed, capturing, enabled, expected in (
            (False, True, True, False),
            (True, False, True, False),
            (True, True, False, False),
            (True, True, True, True),
        ):
            communicator.allow_ipc_capture = allowed
            communicator._workspace.registered_graph_inputs = enabled
            with patch(
                "torch.cuda.is_current_stream_capturing", return_value=capturing
            ):
                self.assertEqual(
                    communicator.should_use_registered_graph_input(tensor), expected
                )

    def test_explicit_qwen4_dispatch_uses_out_of_place_only_when_admitted(self):
        tensor = SimpleNamespace(is_cuda=True)
        group = tp_reduce.collective_torch.Group.TP
        communicator = SimpleNamespace(
            should_use_registered_graph_input=MagicMock(return_value=True)
        )
        with (
            patch.object(tp_reduce, "get_all_reduce", return_value=communicator),
            patch.object(tp_reduce.collective_torch, "all_reduce") as reduce,
        ):
            tp_reduce.all_reduce_target_graph(tensor, group)
            reduce.assert_called_once_with(tensor, group, inplace=False)
        communicator.should_use_registered_graph_input.return_value = False
        with (
            patch.object(tp_reduce, "get_all_reduce", return_value=communicator),
            patch.object(tp_reduce.collective_torch, "all_reduce") as reduce,
        ):
            tp_reduce.all_reduce_target_graph(tensor, group)
            reduce.assert_called_once_with(tensor, group)
        with (
            patch.object(tp_reduce, "get_all_reduce", return_value=None),
            patch.object(tp_reduce.collective_torch, "all_reduce") as reduce,
        ):
            tp_reduce.all_reduce_target_graph(tensor, group)
            reduce.assert_called_once_with(tensor, group)

    def test_installer_reaches_actual_routed_finalizer_and_keeps_other_routers(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.pure_tp_router import (
            PureTpRouterNvfp4Cutlass,
        )

        router = PureTpRouterNvfp4Cutlass.__new__(PureTpRouterNvfp4Cutlass)
        attention = SimpleNamespace()
        mlp = SimpleNamespace(fused_moe=SimpleNamespace(router=router))
        tp_reduce.install_target_graph_all_reduce(attention, mlp)
        self.assertIs(attention.tp_all_reduce, tp_reduce.all_reduce_target_graph)
        self.assertIs(mlp.tp_all_reduce, tp_reduce.all_reduce_target_graph)
        self.assertIs(router.tp_all_reduce, tp_reduce.all_reduce_target_graph)
        other = SimpleNamespace()
        mlp.fused_moe.router = other
        tp_reduce.install_target_graph_all_reduce(attention, mlp)
        self.assertFalse(hasattr(other, "tp_all_reduce"))

    def test_routed_finalizer_uses_scoped_dispatch_but_preserves_skip_and_tp1(self):
        from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
            CombineForwardPayload,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.pure_tp_router import (
            PureTpRouterNvfp4Cutlass,
        )

        router = PureTpRouterNvfp4Cutlass.__new__(PureTpRouterNvfp4Cutlass)
        source = torch.randn(4, 2560)
        reduced = torch.randn_like(source)
        router.tp_all_reduce = MagicMock(return_value=reduced)
        for tp_size, skip, calls in ((2, False, 1), (2, True, 0), (1, False, 0)):
            router.tp_size = tp_size
            router.tp_all_reduce.reset_mock()
            result = router.finalize(
                CombineForwardPayload(fused_expert_output=source),
                torch.empty(4, 10),
                torch.empty(4, 10, dtype=torch.int32),
                False,
                {"skip_tp_allreduce": skip},
            )
            self.assertIs(result, reduced if calls else source)
            self.assertEqual(router.tp_all_reduce.call_count, calls)
            if calls:
                router.tp_all_reduce.assert_called_once_with(
                    source, group=tp_reduce.collective_torch.Group.TP
                )


if __name__ == "__main__":
    unittest.main()
