import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import grpc
import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, RoleAddr
from rtp_llm.cpp.model_rpc.model_rpc_client import ModelRpcClient, trans_input
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MultimodalLengthsPB
from rtp_llm.ops import (
    MMPreprocessConfig,
    MultimodalInput,
    PDSepConfig,
    RoleType,
    VitSeparation,
)
from rtp_llm.server.backend_rpc_server_visitor import BackendRPCServerVisitor
from rtp_llm.server.mm_cache_routing import multimodal_length_tokens
from rtp_llm.utils.base_model_datatypes import GenerateInput, MultimodalTokenExpansion


class MMLatePrefillActivationTest(unittest.TestCase):
    def create_visitor(
        self, separation, flag=None, multimodal=True, role_type=RoleType.PDFUSION
    ):
        pd_config = PDSepConfig()
        pd_config.role_type = role_type
        module = "rtp_llm.server.backend_rpc_server_visitor"
        with (
            patch.dict(os.environ),
            patch(f"{module}.ModelRpcClient"),
            patch(f"{module}.HostService"),
            patch(f"{module}.MasterClient"),
        ):
            if flag is None:
                os.environ.pop("RTP_LLM_LOCAL_MM_LATE_PREFILL", None)
            else:
                os.environ["RTP_LLM_LOCAL_MM_LATE_PREFILL"] = flag
            return BackendRPCServerVisitor(
                max_seq_len=100,
                seq_size_per_block=16,
                pd_sep_config=pd_config,
                addresses=["127.0.0.1:8001", "127.0.0.1:8002"],
                vit_separation=separation,
                mm_model_config=SimpleNamespace() if multimodal else None,
            )

    def test_real_local_binding_activates_late_prefill(self):
        visitor = self.create_visitor(VitSeparation.VIT_SEPARATION_LOCAL)
        self.assertTrue(visitor.local_mm_late_prefill)

    def test_disabled_flag_keeps_eager_path(self):
        visitor = self.create_visitor(VitSeparation.VIT_SEPARATION_LOCAL, flag="0")
        self.assertFalse(visitor.local_mm_late_prefill)

    def test_other_topologies_and_text_models_do_not_activate(self):
        for separation in (
            None,
            VitSeparation.VIT_SEPARATION_ROLE,
            VitSeparation.VIT_SEPARATION_REMOTE,
        ):
            with self.subTest(separation=separation):
                self.assertFalse(self.create_visitor(separation).local_mm_late_prefill)
        self.assertFalse(
            self.create_visitor(
                VitSeparation.VIT_SEPARATION_LOCAL, multimodal=False
            ).local_mm_late_prefill
        )
        for role_type in (RoleType.DECODE, RoleType.PREFILL):
            with self.subTest(role_type=role_type):
                self.assertFalse(
                    self.create_visitor(
                        VitSeparation.VIT_SEPARATION_LOCAL, role_type=role_type
                    ).local_mm_late_prefill
                )


class MMLocalDPAffinityTest(unittest.IsolatedAsyncioTestCase):
    async def test_only_unsupported_length_probes_fall_back(self):
        client = ModelRpcClient(["127.0.0.1:8001"], {})
        self.addAsyncCleanup(client.close)
        for code in (
            grpc.StatusCode.UNIMPLEMENTED,
            grpc.StatusCode.FAILED_PRECONDITION,
            grpc.StatusCode.INVALID_ARGUMENT,
            grpc.StatusCode.DEADLINE_EXCEEDED,
        ):
            request = GenerateInput(
                3,
                torch.tensor([1]),
                [MultimodalInput("image.png", 1, torch.empty(0), MMPreprocessConfig())],
                GenerateConfig(),
            )
            error = grpc.aio.AioRpcError(code, None, None)
            with patch.object(client._channel_pool, "get", new=AsyncMock()), patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=SimpleNamespace(
                    GetMultimodalLengths=AsyncMock(side_effect=error)
                ),
            ):
                if code in (
                    grpc.StatusCode.UNIMPLEMENTED,
                    grpc.StatusCode.FAILED_PRECONDITION,
                ):
                    await client.prepare_local_multimodal(
                        request, SimpleNamespace(), 100
                    )
                    self.assertIsNone(request.mm_token_expansion)
                else:
                    with self.assertRaises(FtRuntimeException) as ctx:
                        await client.prepare_local_multimodal(
                            request, SimpleNamespace(), 100
                        )
                    expected = (
                        ExceptionType.INVALID_PARAMS
                        if code == grpc.StatusCode.INVALID_ARGUMENT
                        else ExceptionType.GENERATE_TIMEOUT
                    )
                    self.assertEqual(ctx.exception.exception_type, expected)

    async def test_length_probe_and_prefill_share_one_dp_owner(self):
        client = ModelRpcClient(["127.0.0.1:8001", "127.0.0.1:8002"], {})
        self.addAsyncCleanup(client.close)
        request = GenerateInput(
            3,
            torch.tensor([1, 90, 5, 91, 2]),
            [MultimodalInput("video.mp4", 2, torch.empty(0), MMPreprocessConfig())],
            GenerateConfig(),
        )
        config = SimpleNamespace(mm_sep_tokens=[[90, 91]], include_sep_tokens=False)
        probe = AsyncMock(return_value=MultimodalLengthsPB(lengths=[7]))
        with patch.object(
            client._channel_pool, "get", new=AsyncMock()
        ) as channel, patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=SimpleNamespace(GetMultimodalLengths=probe),
        ):
            await client.prepare_local_multimodal(request, config, 100)
        channel.assert_awaited_once_with("127.0.0.1:8002")
        self.assertEqual(request.generate_config.role_addrs[0].grpc_port, 8002)
        self.assertEqual(request.generate_config.role_addrs[0].role, RoleType.PDFUSION)
        self.assertTrue(request.mm_token_expansion.length_only)
        self.assertEqual(request.mm_token_expansion.spans, [(2, 7)])
        self.assertFalse(probe.call_args.args[0].HasField("multimodal_token_layout"))

    async def test_ipv6_and_http_port_preserved_without_mutating_original_config(self):
        client = ModelRpcClient(["[::1]:8001"], {})
        self.addAsyncCleanup(client.close)
        orig_config = GenerateConfig(
            role_addrs=[
                RoleAddr(role=RoleType.PDFUSION, ip="::1", http_port=9001, grpc_port=8001)
            ]
        )
        request = GenerateInput(
            1,
            torch.tensor([1, 90, 5, 91, 2]),
            [MultimodalInput("image.png", 1, torch.empty(0), MMPreprocessConfig())],
            orig_config,
        )
        config = SimpleNamespace(mm_sep_tokens=[[90, 91]], include_sep_tokens=False)
        probe = AsyncMock(return_value=MultimodalLengthsPB(lengths=[4]))
        with patch.object(
            client._channel_pool, "get", new=AsyncMock()
        ) as channel, patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=SimpleNamespace(GetMultimodalLengths=probe),
        ):
            await client.prepare_local_multimodal(request, config, 100)
        channel.assert_awaited_once_with("[::1]:8001")
        self.assertEqual(request.generate_config.role_addrs[0].ip, "::1")
        self.assertEqual(request.generate_config.role_addrs[0].http_port, 9001)
        self.assertEqual(request.generate_config.role_addrs[0].grpc_port, 8001)
        self.assertIsNot(request.generate_config, orig_config)

    async def test_retry_resets_mm_token_expansion_on_real_generate_input(self):
        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        self.assertFalse(visitor.local_mm_late_prefill)
        visitor.local_mm_late_prefill = False
        visitor.host_service = SimpleNamespace(service_available=False)
        visitor.pd_route_retry_on_unavailable = 1
        visitor.request_id_factory = iter([101, 102]).__next__
        visitor.fill_request_info = lambda _inp: None
        visitor._validate_input = lambda _inp: None
        visitor.check_sp_supported = lambda _inp: None
        visitor.check_prefill_cp_supported = lambda _inp: None
        visitor._frontend_cache_metrics_enabled = lambda _inp: False

        seen_inputs = []

        async def ok_stream():
            yield SimpleNamespace(frontend_metric_only=False, value="ok")

        def fake_enqueue(attempt_input):
            seen_inputs.append(attempt_input)
            if len(seen_inputs) == 1:
                raise FtRuntimeException(
                    ExceptionType.CONNECT_FAILED, "transient connect failure"
                )
            return ok_stream()

        visitor.model_rpc_client = SimpleNamespace(enqueue=fake_enqueue)
        req = GenerateInput(
            100,
            torch.tensor([1, 2, 3]),
            [],
            GenerateConfig(is_streaming=False),
        )
        req.mm_token_expansion = MultimodalTokenExpansion([1, 0, 3], [(1, 1)], True)

        stream = await visitor.enqueue(req)
        outputs = [out async for out in stream]
        self.assertEqual(len(outputs), 1)
        self.assertEqual(len(seen_inputs), 2)
        self.assertEqual(seen_inputs[1].request_id, 101)
        self.assertIsNone(seen_inputs[1].mm_token_expansion)


class MMLengthRoutingTest(unittest.TestCase):
    def test_lengths_preserve_text_and_mark_wire_as_pending(self):
        tokens, spans = multimodal_length_tokens(
            [1, 90, 5, 91, 2, 90, 6, 91, 3], [[90, 91]], False, [2, 3], 100
        )
        self.assertEqual(list(tokens), [1, 90, 0, 0, 91, 2, 90, 0, 0, 0, 91, 3])
        self.assertEqual(spans, [(2, 2), (7, 3)])
        request = GenerateInput(1, torch.tensor([1]), [], GenerateConfig())
        request.mm_token_expansion = MultimodalTokenExpansion(
            tokens, spans, length_only=True
        )
        wire = trans_input(request)
        self.assertTrue(wire.multimodal_token_layout.length_only)
        self.assertEqual(list(wire.token_ids), list(tokens))

    def test_bad_lengths_and_oversize_are_rejected_before_allocation(self):
        for lengths in ([], [0], [-1], [True], [1 << 40], [3, 4], [99]):
            with self.subTest(lengths=lengths), self.assertRaises(
                FtRuntimeException
            ) as ctx:
                multimodal_length_tokens(
                    [1, 90, 5, 91, 2], [[90, 91]], False, lengths, 100
                )
            expected = (
                ExceptionType.MM_LONG_PROMPT_ERROR
                if lengths == [99]
                else ExceptionType.MM_WRONG_FORMAT_ERROR
            )
            self.assertEqual(ctx.exception.exception_type, expected)

    def test_included_markers_are_counted_once(self):
        tokens, spans = multimodal_length_tokens(
            [1, 90, 5, 91, 2], [[90, 91]], True, [7], 100
        )
        self.assertEqual(list(tokens), [1] + [0] * 7 + [2])
        self.assertEqual(spans, [(1, 7)])


if __name__ == "__main__":
    unittest.main()
