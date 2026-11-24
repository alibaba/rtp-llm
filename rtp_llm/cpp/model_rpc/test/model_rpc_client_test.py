import asyncio
import gc
import importlib
import json
import struct
import sys
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

# Mock the ops module to avoid CUDA dependency in this unit test
# This MUST be at the very top before any other imports, even before unittest
mock_ops = MagicMock()
mock_comm = MagicMock()
mock_nccl_op = MagicMock()
mock_compute_ops = MagicMock()


class _FakeRoleType(Enum):
    PDFUSION = 0
    PREFILL = 1
    DECODE = 2
    VIT = 3
    FRONTEND = 4


mock_comm.nccl_op = mock_nccl_op
mock_ops.comm = mock_comm
mock_ops.compute_ops = mock_compute_ops
mock_ops.RoleType = _FakeRoleType
sys.modules["rtp_llm.ops"] = mock_ops
sys.modules["rtp_llm.ops.comm"] = mock_comm
sys.modules["rtp_llm.ops.compute_ops"] = mock_compute_ops
sys.modules["rtp_llm.ops.comm.nccl_op"] = mock_nccl_op

import logging
import os
import unittest
from dataclasses import asdict
from typing import AsyncGenerator
from unittest import TestCase, main

import grpc
import torch
from grpc import StatusCode

from rtp_llm.config.exceptions import (
    ExceptionCategory,
    ExceptionType,
    FtRuntimeException,
)
from rtp_llm.config.generate_config import (
    GenerateConfig,
    RoleAddr,
    RoleType,
    ThinkingMode,
)
from rtp_llm.config.log_config import setup_logging
from rtp_llm.config.py_config_modules import GenerateEnvConfig
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.cpp.model_rpc.model_rpc_client import (
    ModelRpcClient,
    StreamState,
    _engine_reported_finished,
    _grpc_status_details,
    _record_client_span_latency,
    _record_client_span_usage,
    _request_completed_normally,
    _selected_pd_separation,
    _settle_client_span_after_rpc,
    _split_host_port,
    _trans_rpc_error_code,
    trans_input,
    trans_output,
)
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2_grpc
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    BatchGenerateOutputsPB,
    ErrorCodePB,
    ErrorDetailsPB,
    GenerateConfigPB,
    GenerateInputPB,
    GenerateOutputsPB,
    RoleAddrPB,
    TensorPB,
)
from rtp_llm.telemetry import CURRENT_TRACE_STATE, tracing
from rtp_llm.utils.base_model_datatypes import (
    BatchedTerminalOutputs,
    GenerateInput,
    GenerateOutputs,
    MMUrlType,
    RequestInfo,
)
from rtp_llm.utils.grpc_util import trans_tensor


class FakeStub:
    async def GenerateStreamCall(self, input: GenerateInputPB, timeout=None):
        # 1. 第一个响应：包含第一个生成的 token
        outputs_pb1 = GenerateOutputsPB()
        output_pb1 = outputs_pb1.flatten_output
        output_pb1.output_ids.data_type = TensorPB.DataType.INT32
        output_pb1.output_ids.shape.extend([1, 1])
        output_pb1.output_ids.int32_data = struct.pack("<i", 0)
        aux_info = output_pb1.aux_info.add()
        aux_info.iter_count = 1
        aux_info.output_len = 1
        output_pb1.logits.data_type = TensorPB.DataType.FP32
        output_pb1.logits.shape.extend([1, 1, 2])
        output_pb1.logits.fp32_data = struct.pack("<ff", 0.0, 0.0)
        output_pb1.finished.extend([False])
        yield outputs_pb1

        # 2. 第二个响应：包含累积的两个 token
        outputs_pb2 = GenerateOutputsPB()
        output_pb2 = outputs_pb2.flatten_output
        output_pb2.output_ids.data_type = TensorPB.DataType.INT32
        output_pb2.output_ids.shape.extend([1, 2])
        output_pb2.output_ids.int32_data = struct.pack("<ii", 0, 1)
        aux_info2 = output_pb2.aux_info.add()
        aux_info2.iter_count = 2
        aux_info2.output_len = 2
        aux_info2.speculative_draft_rounds = 4
        aux_info2.speculative_verified_draft_tokens = 11
        aux_info2.speculative_accepted_tokens_per_pos.extend([3, 2, 1])
        output_pb2.logits.data_type = TensorPB.DataType.FP32
        output_pb2.logits.shape.extend([1, 1, 2])
        output_pb2.logits.fp32_data = struct.pack("<ff", 0.1, 0.2)
        output_pb2.finished.extend([False])
        yield outputs_pb2

        # 3. 最终响应：标记结束，并携带最后一个状态
        outputs_pb3 = GenerateOutputsPB()
        output_pb3_item = outputs_pb3.flatten_output
        output_pb3_item.CopyFrom(output_pb2)
        output_pb3_item.finished[0] = True
        yield outputs_pb3


class FakeModelRpcClient(ModelRpcClient):
    def __init__(self):
        # Call parent __init__ with minimal required parameters
        super().__init__(
            [],  # addresses: empty list for fake client
            {},  # client_config: empty dict for fake client
            0,  # max_rpc_timeout_ms
            RoleType.PDFUSION,  # local backend role
        )
        self.stub = FakeStub()

    async def enqueue(
        self, input_py: GenerateInput
    ) -> AsyncGenerator[GenerateOutputs, None]:
        input_pb = trans_input(input_py)
        stream_state = StreamState()

        async for response_pb in self.stub.GenerateStreamCall(input_pb):
            yield trans_output(input_py, response_pb, stream_state)


class _FakeResponseIterator:
    def __init__(self, responses):
        self._responses = iter(responses)
        self.cancelled = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._responses)
        except StopIteration:
            raise StopAsyncIteration

    def cancel(self):
        self.cancelled = True


class _FakeChannelPool:
    def __init__(self):
        self.targets = []

    async def get(self, target_address):
        self.targets.append(target_address)
        return object()


class _RoutingStub:
    def __init__(self, fetch_responses=None, generate_responses=None):
        self.fetch_iterator = _FakeResponseIterator(fetch_responses or [])
        self.generate_iterator = _FakeResponseIterator(generate_responses or [])
        self.fetch_calls = []
        self.generate_calls = []

    def FetchResponse(self, request, **kwargs):
        self.fetch_calls.append((request, kwargs))
        return self.fetch_iterator

    def GenerateStreamCall(self, request, **kwargs):
        self.generate_calls.append((request, kwargs))
        return self.generate_iterator


def _make_response(finished=True, output_len=None):
    outputs_pb = GenerateOutputsPB()
    outputs_pb.flatten_output.finished.extend([finished])
    if output_len is not None:
        outputs_pb.flatten_output.aux_info.add().output_len = output_len
    return outputs_pb


def _prefill_role_addr(ip="prefill", grpc_port=9000):
    return RoleAddr(role=RoleType.PREFILL, ip=ip, http_port=8000, grpc_port=grpc_port)


def _decode_role_addr(ip="decode", grpc_port=9001):
    return RoleAddr(role=RoleType.DECODE, ip=ip, http_port=8001, grpc_port=grpc_port)


class GrpcErrorTrailerTest(TestCase):
    def test_mapping_pair_iterable_and_aio_metadata_preserve_details(self):
        encoded = b"structured-error"
        pairs = (("other", "value"), ("grpc-status-details-bin", encoded))
        for metadata in (None, (), {}, pairs, dict(pairs), grpc.aio.Metadata(*pairs)):
            with self.subTest(metadata=type(metadata).__name__):
                self.assertEqual(
                    _grpc_status_details(metadata), encoded if metadata else None
                )

    def test_real_aio_rpc_preserves_structured_error_trailers(self):
        async def run():
            encoded = b"backend-error-details"

            async def fail(request, context):
                context.set_trailing_metadata((("grpc-status-details-bin", encoded),))
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "rejected")

            server = grpc.aio.server()
            server.add_generic_rpc_handlers(
                (
                    grpc.method_handlers_generic_handler(
                        "test.Error",
                        {"Call": grpc.unary_unary_rpc_method_handler(fail)},
                    ),
                )
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            try:
                async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                    with self.assertRaises(grpc.aio.AioRpcError) as caught:
                        await channel.unary_unary("/test.Error/Call")(b"request")
                    self.assertEqual(
                        _grpc_status_details(caught.exception.trailing_metadata()),
                        encoded,
                    )
            finally:
                await server.stop(None)

        asyncio.run(run())


class MultimodalFpsValidationTest(TestCase):
    def test_fractional_fps_is_rejected_at_api_boundary(self):
        from pydantic import ValidationError

        from rtp_llm.models.downstream_modules.embedding.api_datatype import (
            MMPreprocessConfigPart,
        )
        from rtp_llm.openai.api_datatype import (
            MMPreprocessConfigPart as OpenAIPreprocessConfigPart,
        )

        for config in (
            MMPreprocessConfigPart,
            OpenAIPreprocessConfigPart,
            GenerateConfig,
        ):
            with self.subTest(config=config.__module__):
                for fps in (0.5, 1.9):
                    with self.assertRaises(ValidationError):
                        config(fps=fps)
                self.assertEqual(config(fps=2).fps, 2)
                self.assertEqual(config(fps=2.0).fps, 2)


class BatchedTerminalOutputTest(TestCase):
    def setUp(self):
        self.input = GenerateInput(
            request_id=1,
            token_ids=torch.tensor([7, 8]),
            mm_inputs=[],
            generate_config=GenerateConfig(
                num_beams=4, num_return_sequences=4, aux_info=False, is_streaming=False
            ),
        )
        self.pb = GenerateOutputsPB()
        flat = self.pb.flatten_output
        flat.finished.extend([True] * 4)
        flat.output_ids.data_type = TensorPB.INT32
        flat.output_ids.shape.extend([4, 1, 2])
        flat.output_ids.int32_data = struct.pack("<8i", *range(8))

    def test_terminal_batch_preserves_private_metric_envelope(self):
        self.pb.frontend_generate_token_num.value = 7
        self.pb.frontend_sp_tpot_samples.add(sequence_id=1, tpot_us=12.5)
        result = trans_output(self.input, self.pb, StreamState())
        self.assertIsInstance(result.generate_outputs, BatchedTerminalOutputs)
        self.assertEqual(result.frontend_generate_token_num, 7)
        self.assertEqual(result.frontend_sp_tpot_samples, [(1, 12.5)])

    def test_terminal_batch_owns_storage_after_protobuf_release(self):
        rows = trans_output(self.input, self.pb, StreamState()).generate_outputs
        self.assertIsInstance(rows, BatchedTerminalOutputs)
        self.pb.Clear()
        del self.pb, self.input
        gc.collect()
        self.assertEqual(rows.output_ids.reshape(-1).tolist(), list(range(8)))
        self.assertEqual(rows[-1].output_ids.tolist(), [[6, 7]])
        self.assertTrue(rows[0].finished)
        self.assertIsNone(rows[0].aux_info)
        self.assertEqual(rows[1:3][0].input_ids.tolist(), [[7, 8]])
        # Reading a legacy view does not duplicate the underlying token storage.
        self.assertEqual(rows[0].output_ids.data_ptr(), rows.output_ids.data_ptr())
        with self.assertRaises(IndexError):
            rows[4]

    def test_terminal_finished_check_keeps_batch_intact(self):
        result = trans_output(self.input, self.pb, StreamState())
        with patch.object(
            BatchedTerminalOutputs, "__getitem__", side_effect=AssertionError("unbatch")
        ):
            self.assertTrue(_engine_reported_finished(result))

    def test_empty_responses_preserve_terminal_batching(self):
        state = StreamState()
        for _ in range(2):
            empty = trans_output(self.input, GenerateOutputsPB(), state)
            self.assertEqual(len(empty.generate_outputs), 0)
            self.assertFalse(state.seen_output)

        rows = trans_output(self.input, self.pb, state).generate_outputs
        self.assertIsInstance(rows, BatchedTerminalOutputs)
        self.assertEqual(rows.output_ids.reshape(-1).tolist(), list(range(8)))
        self.assertTrue(state.seen_output)

    def test_prompt_logits_are_preserved(self):
        prompt = self.pb.flatten_output.prompt_logits
        prompt.topk_logprobs.data_type = TensorPB.FP32
        prompt.topk_logprobs.shape.extend([1, 1])
        prompt.topk_logprobs.fp32_data = struct.pack("<f", -0.5)
        prompt.topk_token_ids.data_type = TensorPB.INT32
        prompt.topk_token_ids.shape.extend([1, 1])
        prompt.topk_token_ids.int32_data = struct.pack("<i", 7)
        rows = trans_output(self.input, self.pb, StreamState()).generate_outputs
        self.assertIsInstance(rows, list)
        self.assertEqual(rows[0].prompt_logits["topk_token_ids"].tolist(), [[7]])

    def test_custom_output_is_preserved(self):
        custom = self.pb.flatten_output.custom_output
        custom.data_type = TensorPB.FP32
        custom.shape.extend([4, 2])
        custom.fp32_data = struct.pack("<8f", *range(8))
        rows = trans_output(self.input, self.pb, StreamState()).generate_outputs
        self.assertIsInstance(rows, list)
        self.assertEqual(rows[2].custom_output.tolist(), [4.0, 5.0])
        self.assertEqual(rows[2].output_ids.tolist(), [[4, 5]])
        self.assertTrue(rows[2].finished)
        self.assertIsNone(rows[2].aux_info)

    def test_streaming_aux_and_partial_results_keep_legacy_representation(self):
        config = self.input.generate_config
        for field, value in [
            ("is_streaming", True),
            ("aux_info", True),
            ("num_return_sequences", 0),
        ]:
            with self.subTest(field=field):
                old = getattr(config, field)
                setattr(config, field, value)
                self.assertIsInstance(
                    trans_output(self.input, self.pb, StreamState()).generate_outputs,
                    list,
                )
                setattr(config, field, old)
        self.pb.flatten_output.finished[0] = False
        self.assertIsInstance(
            trans_output(self.input, self.pb, StreamState()).generate_outputs, list
        )

    def test_optional_tensor_and_previous_output_keep_legacy_representation(self):
        flat = self.pb.flatten_output
        flat.logits.data_type = TensorPB.FP32
        flat.logits.shape.extend([4, 1])
        flat.logits.fp32_data = struct.pack("<4f", 1, 2, 3, 4)
        rows = trans_output(self.input, self.pb, StreamState()).generate_outputs
        self.assertIsInstance(rows, list)
        self.assertEqual(rows[2].logits.tolist(), [3.0])
        flat.ClearField("logits")
        state = StreamState()
        state.seen_output = True
        self.assertIsInstance(
            trans_output(self.input, self.pb, state).generate_outputs, list
        )

    def test_concurrent_consumers_retain_independent_result_storage(self):
        from concurrent.futures import ThreadPoolExecutor

        batches = []
        for i in range(8):
            self.pb.flatten_output.output_ids.int32_data = struct.pack(
                "<8i", *([i] * 8)
            )
            batches.append(
                trans_output(self.input, self.pb, StreamState()).generate_outputs
            )
        self.pb.Clear()
        with ThreadPoolExecutor(4) as pool:
            values = list(
                pool.map(lambda rows: rows.output_ids.reshape(-1).tolist(), batches)
            )
        self.assertEqual(values, [[i] * 8 for i in range(8)])

    def test_cancel_and_rpc_error_preserve_terminal_result_lifetime(self):
        class Call:
            def __init__(self, pb):
                self.pb, self.count, self.cancelled = pb, 0, False
                self.cancelled_event = asyncio.Event()

            def __aiter__(self):
                return self

            async def __anext__(self):
                self.count += 1
                if self.count == 1:
                    return self.pb
                raise RuntimeError("test transport failure")

            async def code(self):
                await self.cancelled_event.wait()
                return StatusCode.CANCELLED

            def cancel(self):
                self.cancelled = True
                self.cancelled_event.set()

        async def exercise(fail):
            client = ModelRpcClient(["127.0.0.1:1"], {})
            client._channel_pool.get = AsyncMock(return_value=object())
            call = Call(self.pb)
            stub = MagicMock()
            stub.GenerateStreamCall.return_value = call
            with (
                patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                    return_value=stub,
                ),
                patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                    0.01,
                ),
            ):
                stream = client.enqueue(self.input)
                result = await stream.__anext__()
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "test transport failure"):
                        await stream.__anext__()
                else:
                    await stream.aclose()
                await asyncio.wait_for(call.cancelled_event.wait(), timeout=5)
            self.assertTrue(call.cancelled)
            self.assertEqual(
                result.generate_outputs.output_ids.reshape(-1).tolist(), list(range(8))
            )

        asyncio.run(exercise(False))
        asyncio.run(exercise(True))


class CompactLogprobsTransportTest(TestCase):
    def setUp(self):
        self.input = GenerateInput(
            request_id=1,
            token_ids=torch.tensor([1, 2]),
            mm_inputs=[],
            generate_config=GenerateConfig(return_logprobs=True, top_logprobs=0),
        )
        self.response = GenerateOutputsPB()
        flat = self.response.flatten_output
        flat.finished.append(False)
        flat.output_ids.data_type = TensorPB.INT32
        flat.output_ids.shape.extend([1, 1, 3])
        flat.output_ids.int32_data = struct.pack("<3i", 7, 8, 9)
        flat.logprobs_offsets.append(1)
        flat.logprobs_counts.append(2)
        flat.token_logprobs.data_type = TensorPB.FP32
        flat.token_logprobs.shape.extend([1, 2])
        flat.token_logprobs.fp32_data = struct.pack("<2f", -1.0, -2.0)
        flat.top_logprob_token_ids.data_type = TensorPB.INT32
        flat.top_logprob_token_ids.shape.extend([1, 2, 0])
        flat.top_logprobs.data_type = TensorPB.FP32
        flat.top_logprobs.shape.extend([1, 2, 0])

    def test_zero_topk_preserves_compact_placement_and_empty_tensor_shapes(self):
        request_pb = trans_input(self.input)
        self.assertTrue(request_pb.generate_config.return_logprobs)
        self.assertEqual(request_pb.generate_config.top_logprobs, 0)
        output = trans_output(
            self.input, self.response, StreamState()
        ).generate_outputs[0]
        self.assertEqual(output.output_ids.tolist(), [[7, 8, 9]])
        self.assertEqual((output.logprobs_offset, output.logprobs_count), (1, 2))
        self.assertEqual(output.token_logprobs.tolist(), [-1.0, -2.0])
        self.assertEqual(tuple(output.top_logprob_token_ids.shape), (2, 0))
        self.assertEqual(tuple(output.top_logprobs.shape), (2, 0))

    def test_incomplete_compact_placement_is_rejected(self):
        del self.response.flatten_output.logprobs_counts[:]
        with self.assertRaisesRegex(ValueError, "one value per output"):
            trans_output(self.input, self.response, StreamState())


class ModelRpcClientTest(TestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        # self.client = FakeModelRpcClient()

    @staticmethod
    async def _run(client, input):
        responses = []
        async for res in client.enqueue(input):
            responses.extend(res.generate_outputs)
        return responses

    def test_trans_input_serializes_v41_image_patches(self):
        image = SimpleNamespace(
            start=0,
            n_vit_h=1,
            n_vit_w=1,
            types=torch.tensor([1], dtype=torch.int32),
            patches=torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            content_sha256="image-content",
            processor_identity="processor",
        )
        request = GenerateInput(
            request_id=42,
            token_ids=torch.tensor([1], dtype=torch.int32),
            generate_config=GenerateConfig(max_new_tokens=1),
            mm_inputs=[],
        )
        request.v41_inputs = SimpleNamespace(
            token_types=[1], image_mask=torch.tensor([True]), images=[image]
        )
        actual = trans_input(request).v41_inputs
        self.assertEqual(len(actual.images), 1)
        self.assertEqual(actual.images[0].content_sha256, image.content_sha256)
        self.assertEqual(actual.images[0].patches.shape, [1, 2])
        self.assertEqual(
            actual.images[0].patches.fp32_data, image.patches.numpy().tobytes()
        )

    def test_multimodal_rpc_preserves_url_without_tensor(self):
        def mm_input(url, tensor):
            return SimpleNamespace(
                url=url,
                mm_type=MMUrlType.IMAGE,
                tensor=tensor,
                mm_preprocess_config=SimpleNamespace(
                    width=-1,
                    height=-1,
                    min_pixels=-1,
                    max_pixels=-1,
                    fps=-1,
                    min_frames=-1,
                    max_frames=-1,
                    crop_positions=[],
                    mm_timeout_ms=-1,
                ),
            )

        input_pb = trans_input(
            GenerateInput(
                request_id=123,
                token_ids=torch.tensor([1, 2, 3]),
                mm_inputs=[
                    mm_input("data:image/png;base64,iVBORw0KGgo=", torch.empty(0)),
                ],
                generate_config=GenerateConfig(),
            )
        )

        (url_pb,) = input_pb.multimodal_inputs
        self.assertEqual(url_pb.multimodal_url, "data:image/png;base64,iVBORw0KGgo=")
        self.assertEqual(url_pb.multimodal_type, MMUrlType.IMAGE)
        self.assertFalse(url_pb.HasField("multimodal_tensor"))

    def test_trans_input_serializes_typed_request_info(self):
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2]),
            mm_inputs=[],
            generate_config=GenerateConfig(),
            headers={"x-trace-id": "header-trace"},
            request_info=RequestInfo(
                frontend_ip="frontend-ip",
                dash_ip="dash-ip",
                trace_id="request-trace",
                request_id="request-id",
                source_role="frontend",
            ),
        )

        request_info_pb = trans_input(input_py).request_info

        self.assertEqual(request_info_pb.frontend_ip, "frontend-ip")
        self.assertEqual(request_info_pb.dash_ip, "dash-ip")
        self.assertEqual(request_info_pb.trace_id, "request-trace")
        self.assertEqual(request_info_pb.request_id, "request-id")
        self.assertEqual(request_info_pb.source_role, "frontend")

    def test_trans_input_writes_internal_frontend_metric_flag(self):
        config = GenerateConfig().model_copy(update={"frontend_metric_streaming": True})
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2]),
            mm_inputs=[],
            generate_config=config,
        )

        self.assertTrue(trans_input(input_py).generate_config.frontend_metric_streaming)

    def test_trans_input_preserves_original_image_source_for_backend_inspection(self):
        import base64

        from rtp_llm.utils.base_model_datatypes import MMUrlType

        source = b"\x89PNG\0\xff"
        url = "data:image/png;base64," + base64.b64encode(source).decode("ascii")
        request = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([7, 129264, 8]),
            mm_inputs=[
                SimpleNamespace(
                    url=url,
                    mm_type=MMUrlType.IMAGE,
                    tensor=torch.empty(0),
                    mm_preprocess_config=SimpleNamespace(
                        width=-1,
                        height=-1,
                        min_pixels=-1,
                        max_pixels=-1,
                        fps=-1,
                        min_frames=-1,
                        max_frames=-1,
                        crop_positions=[],
                        mm_timeout_ms=0,
                        max_long_side_pixel=-1,
                    ),
                )
            ],
            generate_config=GenerateConfig(),
        )
        wire = GenerateInputPB.FromString(trans_input(request).SerializeToString())
        self.assertEqual(list(wire.token_ids), [7, 129264, 8])
        self.assertEqual(len(wire.multimodal_inputs), 1)
        self.assertEqual(
            base64.b64decode(wire.multimodal_inputs[0].multimodal_url.split(",", 1)[1]),
            source,
        )

    def test_trans_input_fills_request_info_from_typed_headers(self):
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2]),
            mm_inputs=[],
            generate_config=GenerateConfig(),
            headers={
                "x-trace-id": "header-trace",
                "x-request-id": "header-request-id",
            },
        )

        request_info_pb = trans_input(input_py).request_info

        self.assertEqual(request_info_pb.trace_id, "header-trace")
        self.assertEqual(request_info_pb.request_id, "header-request-id")

    def test_custom_output_without_aux_info(self):
        request = self._make_generate_input(GenerateConfig(aux_info=False))
        values = torch.tensor([[[2147483647, -16777217]], [[0, 1]]], dtype=torch.int32)
        response = GenerateOutputsPB()
        flat = response.flatten_output
        flat.finished.extend([True, True])
        flat.custom_output.CopyFrom(
            TensorPB(
                data_type=TensorPB.INT32,
                shape=list(values.shape),
                int32_data=values.numpy().tobytes(),
            )
        )
        for output, expected in zip(
            trans_output(request, response, StreamState()).generate_outputs, values
        ):
            torch.testing.assert_close(output.custom_output, expected, rtol=0, atol=0)
            self.assertIsNone(output.aux_info)
        flat.ClearField("custom_output")
        self.assertTrue(
            all(
                output.custom_output is None
                for output in trans_output(
                    request, response, StreamState()
                ).generate_outputs
            )
        )

    @staticmethod
    def _make_generate_input(generate_config: GenerateConfig) -> GenerateInput:
        return GenerateInput(
            request_id=1,
            token_ids=torch.tensor([1], dtype=torch.int32),
            mm_inputs=[],
            generate_config=generate_config,
        )

    def test_nested_aux_info_survives_rpc_serialization(self):
        from rtp_llm.structure.request_extractor import RequestExtractor

        for value in (None, False, True):
            for streaming in (False, True):
                with self.subTest(aux_info=value, streaming=streaming):
                    request = json.loads('{"generate_config": {"aux_info": false}}')
                    if value is None:
                        request["generate_config"].pop("aux_info")
                    else:
                        request["generate_config"]["aux_info"] = value
                    request["generate_config"]["is_streaming"] = streaming
                    config, _ = RequestExtractor(
                        GenerateConfig()
                    )._format_generate_config(request)
                    input_pb = trans_input(self._make_generate_input(config))
                    received = GenerateInputPB.FromString(input_pb.SerializeToString())

                    self.assertTrue(received.generate_config.HasField("aux_info"))
                    self.assertEqual(
                        received.generate_config.aux_info.value, value is not False
                    )
                    self.assertEqual(received.generate_config.is_streaming, streaming)

    def _make_batch_client(
        self, max_rpc_timeout_ms: int = 0, *, batch_call=None
    ) -> ModelRpcClient:
        channel_pool = MagicMock()
        channel_pool.get = AsyncMock(return_value=MagicMock())
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.GrpcHostChannelPool",
            return_value=channel_pool,
        ):
            client = ModelRpcClient(
                addresses=["localhost:1234"],
                client_config={},
                max_rpc_timeout_ms=max_rpc_timeout_ms,
                role_type=RoleType.PDFUSION,
            )
        if batch_call is not None:
            patcher = patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=MagicMock(BatchGenerateCall=batch_call),
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        return client

    def test_thinking_mode_values_match_proto_contract(self):
        cases = (
            (ThinkingMode.UNSPECIFIED, GenerateConfigPB.THINKING_MODE_UNSPECIFIED),
            (ThinkingMode.DISABLED, GenerateConfigPB.THINKING_MODE_DISABLED),
            (ThinkingMode.ADAPTIVE, GenerateConfigPB.THINKING_MODE_ADAPTIVE),
            (ThinkingMode.ENABLED, GenerateConfigPB.THINKING_MODE_ENABLED),
        )

        for python_mode, proto_mode in cases:
            with self.subTest(mode=python_mode):
                self.assertEqual(int(python_mode), proto_mode)

    def test_trans_input_writes_thinking_mode(self):
        cases = (
            (ThinkingMode.UNSPECIFIED, GenerateConfigPB.THINKING_MODE_UNSPECIFIED),
            (ThinkingMode.DISABLED, GenerateConfigPB.THINKING_MODE_DISABLED),
            (ThinkingMode.ADAPTIVE, GenerateConfigPB.THINKING_MODE_ADAPTIVE),
            (ThinkingMode.ENABLED, GenerateConfigPB.THINKING_MODE_ENABLED),
        )

        for python_mode, proto_mode in cases:
            with self.subTest(mode=python_mode):
                config = GenerateConfig(thinking_mode=python_mode)
                config_before_rpc = config.model_dump()

                input_pb = trans_input(self._make_generate_input(config))

                self.assertEqual(config.model_dump(), config_before_rpc)
                self.assertEqual(input_pb.generate_config.thinking_mode, proto_mode)

    def _round_trip_generate_config(self, config: GenerateConfig):
        input_pb = trans_input(self._make_generate_input(config))
        round_tripped_input_pb = GenerateInputPB()
        round_tripped_input_pb.ParseFromString(input_pb.SerializeToString())
        return round_tripped_input_pb.generate_config

    def test_trans_input_round_trips_timeline_detail(self):
        for options, expected in (({}, False), ({"profile_light": True}, True)):
            with self.subTest(options=options):
                wire = self._round_trip_generate_config(
                    GenerateConfig(gen_timeline=True, **options)
                )
                self.assertTrue(wire.gen_timeline)
                self.assertEqual(wire.profile_light, expected)

    def test_trans_input_serializes_resolved_positive_default_max_new_tokens(self):
        config = GenerateConfig()

        self.assertGreater(config.max_new_tokens, 0)
        config_pb = self._round_trip_generate_config(config)

        self.assertEqual(config_pb.max_new_tokens, config.max_new_tokens)
        self.assertFalse(config_pb.prefill_only)
        self.assertIn(
            "max_new_tokens", {field.name for field, _ in config_pb.ListFields()}
        )

    def test_trans_input_round_trips_capture_hidden_states_without_changing_response(
        self,
    ):
        self.assertFalse(
            self._round_trip_generate_config(GenerateConfig()).capture_hidden_states
        )
        for max_new_tokens in (0, 7):
            for enabled in (False, True):
                with self.subTest(max_new_tokens=max_new_tokens, enabled=enabled):
                    config = GenerateConfig(
                        max_new_tokens=max_new_tokens,
                        capture_hidden_states=enabled,
                        reuse_cache=False,
                        is_streaming=True,
                    )
                    before = config.model_dump()
                    config_pb = self._round_trip_generate_config(config)
                    self.assertEqual(config.model_dump(), before)
                    self.assertEqual(config_pb.capture_hidden_states, enabled)
                    self.assertFalse(config_pb.reuse_cache)
                    self.assertEqual(config_pb.max_new_tokens, max_new_tokens)
                    self.assertEqual(config_pb.prefill_only, max_new_tokens == 0)
                    self.assertTrue(config_pb.is_streaming)
                    self.assertFalse(config_pb.return_hidden_states)
                    self.assertFalse(config_pb.return_all_hidden_states)

    def test_trans_input_round_trips_zero_max_new_tokens_with_prefill_flag(self):
        config_pb = self._round_trip_generate_config(GenerateConfig(max_new_tokens=0))

        self.assertEqual(config_pb.max_new_tokens, 0)
        self.assertTrue(config_pb.prefill_only)
        fields = {field.name for field, _ in config_pb.ListFields()}
        self.assertNotIn("max_new_tokens", fields)
        self.assertIn("prefill_only", fields)

    def test_trans_input_round_trips_prompt_logits_with_zero_max_new_tokens(self):
        config_pb = self._round_trip_generate_config(
            GenerateConfig(max_new_tokens=0, return_prompt_logits=True)
        )

        self.assertTrue(config_pb.return_prompt_logits)
        self.assertEqual(config_pb.max_new_tokens, 1)
        self.assertFalse(config_pb.prefill_only)

    def test_trans_input_round_trips_prompt_logits_after_zero_token_update(self):
        config = GenerateConfig(max_new_tokens=1, return_prompt_logits=True)

        config.update({"max_new_tokens": 0})
        config_pb = self._round_trip_generate_config(config)

        self.assertTrue(config_pb.return_prompt_logits)
        self.assertEqual(config_pb.max_new_tokens, 1)
        self.assertFalse(config_pb.prefill_only)

    def test_trans_input_round_trips_explicit_positive_max_new_tokens(self):
        config_pb = self._round_trip_generate_config(GenerateConfig(max_new_tokens=7))

        self.assertEqual(config_pb.max_new_tokens, 7)
        self.assertFalse(config_pb.prefill_only)
        self.assertIn(
            "max_new_tokens", {field.name for field, _ in config_pb.ListFields()}
        )

    def test_trans_input_round_trips_return_prompt_logits(self):
        config_pb = self._round_trip_generate_config(
            GenerateConfig(
                return_prompt_logits=True,
                prompt_logits_top_k=17,
                prompt_logits_start=2,
                prompt_logits_end=5,
                return_target_logprob=False,
            )
        )

        self.assertTrue(config_pb.return_prompt_logits)
        self.assertEqual(config_pb.prompt_logits_top_k, 17)
        self.assertEqual(config_pb.prompt_logits_start, 2)
        self.assertEqual(config_pb.prompt_logits_end, 5)
        self.assertFalse(config_pb.return_target_logprob)

    def test_rpc_error_code_mapping_covers_every_declared_enum(self):
        for error_code in ErrorCodePB.values():
            with self.subTest(error_code=ErrorCodePB.Name(error_code)):
                exception_type = _trans_rpc_error_code(error_code)
                self.assertIsInstance(exception_type, ExceptionType)
                if error_code not in (
                    ErrorCodePB.NONE_ERROR,
                    ErrorCodePB.UNKNOWN_ERROR,
                ):
                    self.assertNotEqual(exception_type, ExceptionType.UNKNOWN_ERROR)

    def test_rpc_error_code_overrides_preserve_client_semantics(self):
        for code in (
            ErrorCodePB.GET_PART_NODE_STATUS_FAILED,
            ErrorCodePB.GET_ALL_NODE_STATUS_FAILED,
        ):
            with self.subTest(code=code):
                self.assertEqual(
                    _trans_rpc_error_code(code), ExceptionType.GET_HOST_FAILED
                )
        self.assertEqual(
            _trans_rpc_error_code(ErrorCodePB.CANCELLED),
            ExceptionType.CANCELLED_ERROR,
        )
        self.assertEqual(
            _trans_rpc_error_code(ErrorCodePB.P2P_CONNECTOR_WORKER_READ_CANCELED),
            ExceptionType.P2P_CONNECTOR_WORKER_READ_CANCELLED,
        )

    def test_batch_generate_timeout_semantics(self):
        cases = (
            (0, [0, 0], None),
            (0, [-1, -1000], None),
            (0, [0, -1], None),
            (-1000, [0, 0], None),
            (-1000, [-1, -1000], None),
            (-1000, [0, -1], None),
            (0, [1000, 0], None),
            (0, [0, 1000], None),
            (0, [1000, 2500], 2.5),
            (-1000, [1000, 2500], 2.5),
            (5000, [0, -1], 5.0),
            (5000, [1000, 2500], 2.5),
            (1000, [2500, 0], 2.5),
            (5000, [-1, 1], 5.0),
        )
        for method in ("batch_generate", "batch_enqueue"):
            for service_timeout_ms, request_timeouts_ms, expected_timeout in cases:
                with self.subTest(
                    method=method,
                    service_timeout_ms=service_timeout_ms,
                    request_timeouts_ms=request_timeouts_ms,
                ):
                    client = self._make_batch_client(service_timeout_ms)
                    inputs = [
                        self._make_generate_input(GenerateConfig(timeout_ms=timeout_ms))
                        for timeout_ms in request_timeouts_ms
                    ]
                    response = BatchGenerateOutputsPB()
                    for _ in inputs:
                        response.results.add().final_output.flatten_output.finished.append(
                            True
                        )
                    stub = MagicMock()
                    stub.BatchGenerateCall = AsyncMock(return_value=response)

                    with patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                        return_value=stub,
                    ):
                        outputs = asyncio.run(getattr(client, method)(inputs))

                    self.assertEqual(len(outputs), len(inputs))
                    stub.BatchGenerateCall.assert_awaited_once()
                    args, kwargs = stub.BatchGenerateCall.call_args
                    self.assertEqual(
                        kwargs,
                        (
                            {}
                            if expected_timeout is None
                            else {"timeout": expected_timeout}
                        ),
                    )
                    expected_request_timeouts = [
                        (
                            timeout_ms
                            if timeout_ms > 0 or service_timeout_ms <= 0
                            else service_timeout_ms
                        )
                        for timeout_ms in request_timeouts_ms
                    ]
                    # Batch serialization must not normalize caller-owned configs.
                    self.assertEqual(
                        [inp.generate_config.timeout_ms for inp in inputs],
                        request_timeouts_ms,
                    )
                    self.assertEqual(
                        [inp.generate_config.timeout_ms for inp in args[0].inputs],
                        expected_request_timeouts,
                    )

    def test_batch_generate_validates_copied_configs_without_mutating_callers(self):
        client = self._make_batch_client()
        configs = [
            GenerateConfig(max_new_tokens=0, return_prompt_logits=True),
            GenerateConfig(max_new_tokens=0, return_prompt_logits=True),
        ]
        inputs = [self._make_generate_input(config) for config in configs]
        before = [config.model_dump() for config in configs]
        response = BatchGenerateOutputsPB()
        for _ in inputs:
            response.results.add().final_output.flatten_output.finished.append(True)
        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        ):
            asyncio.run(client.batch_generate(inputs))

        self.assertEqual([config.model_dump() for config in configs], before)
        args, _ = stub.BatchGenerateCall.call_args
        self.assertEqual(
            [item.generate_config.max_new_tokens for item in args[0].inputs], [1, 1]
        )

    def test_batch_generate_empty_inputs_does_not_call_rpc(self):
        client = self._make_batch_client()
        with patch("rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub") as stub:
            self.assertEqual(asyncio.run(client.batch_generate([])), [])
        client._channel_pool.get.assert_not_awaited()
        stub.assert_not_called()

    def test_batch_generate_rejects_invalid_result_cardinality(self):
        for preserve, result_count in ((False, 0), (True, 1), (True, 3)):
            with self.subTest(preserve=preserve, result_count=result_count):
                inputs = (
                    self._make_capture_batch_inputs(2)
                    if preserve
                    else [self._make_generate_input(GenerateConfig()) for _ in range(2)]
                )
                response = self._make_capture_batch_response(
                    [ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE] * result_count
                )
                client = self._make_batch_client(
                    batch_call=AsyncMock(return_value=response)
                )
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output"
                    ) as convert,
                    self.assertRaises(FtRuntimeException) as context,
                ):
                    asyncio.run(
                        client.batch_generate(
                            inputs, preserve_capture_backpressure=preserve
                        )
                    )
                self.assertEqual(
                    context.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION
                )
                self.assertIn(
                    f"received {result_count} results for 2 requests",
                    context.exception.message,
                )
                convert.assert_not_called()

    def test_batch_generate_is_atomic_when_one_item_fails(self):
        response = BatchGenerateOutputsPB()
        response.results.add().final_output.flatten_output.finished.append(True)
        failed = response.results.add()
        failed.error_info.error_code = ErrorCodePB.INVALID_PARAMS
        failed.error_info.error_message = "invalid batch item"
        client = self._make_batch_client()
        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)
        inputs = [
            self._make_generate_input(GenerateConfig()),
            self._make_generate_input(GenerateConfig()),
        ]

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            self.assertRaises(FtRuntimeException) as context,
        ):
            asyncio.run(client.batch_generate(inputs))

        self.assertEqual(context.exception.exception_type, ExceptionType.INVALID_PARAMS)
        self.assertIn(
            "batch item 1 failed: invalid batch item", context.exception.message
        )

    def _make_capture_batch_inputs(self, count):
        inputs = [
            self._make_generate_input(
                GenerateConfig(
                    max_new_tokens=0, capture_hidden_states=True, reuse_cache=False
                )
            )
            for _ in range(count)
        ]
        for i, inp in enumerate(inputs):
            inp.request_id = i + 1
        return inputs

    def _make_capture_batch_response(self, codes, message=""):
        response = BatchGenerateOutputsPB()
        for i, code in enumerate(codes):
            result = response.results.add()
            if code is not None:
                result.error_info.error_code = code
                result.error_info.error_message = message
            else:
                result.final_output.CopyFrom(_make_response(output_len=0))
                result.final_output.flatten_output.aux_info[0].input_len = i + 1
        return response

    def test_batch_capture_backpressure_preserves_order_and_item_traces(self):
        busy = ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE
        for codes, message in (
            ((busy, None), ""),
            ((None, busy), "full"),
            ((busy, busy), "full"),
        ):
            with self.subTest(codes=codes, message=message):
                inputs = self._make_capture_batch_inputs(len(codes))
                before = [inp.generate_config.model_dump() for inp in inputs]
                response = self._make_capture_batch_response(codes, message)
                client = self._make_batch_client(
                    batch_call=AsyncMock(return_value=response)
                )
                item_spans = [_FakeClientSpan() for _ in inputs]
                rpc_span = _FakeClientSpan()
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.start_batch_item_span",
                        side_effect=[(span, []) for span in item_spans],
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                        return_value=(rpc_span, []),
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output",
                        wraps=trans_output,
                    ) as convert,
                ):
                    results = asyncio.run(
                        client.batch_generate(
                            inputs, preserve_capture_backpressure=True
                        )
                    )
                self.assertEqual(len(results), len(inputs))
                self.assertEqual(
                    [call.args[0].request_id for call in convert.call_args_list],
                    [i + 1 for i, code in enumerate(codes) if code is None],
                )
                for i, (result, code) in enumerate(zip(results, codes)):
                    if code is not None:
                        self.assertIsInstance(result, FtRuntimeException)
                        self.assertEqual(
                            result.exception_type,
                            ExceptionType.HIDDEN_STATE_CAPTURE_BACKPRESSURE,
                        )
                        self.assertIn(f"batch item {i} failed:", result.message)
                        self.assertEqual(item_spans[i].error_type, "BusinessError")
                    else:
                        self.assertIsInstance(result, GenerateOutputs)
                        self.assertTrue(result.generate_outputs[0].finished)
                        self.assertEqual(
                            result.generate_outputs[0].aux_info.input_len, i + 1
                        )
                    self.assertEqual(
                        item_spans[i].status, "ERROR" if code is not None else "OK"
                    )
                    self.assertEqual(item_spans[i].end_count, 1)
                self.assertEqual(rpc_span.status, "OK")
                self.assertEqual(rpc_span.attributes["rpc.response.status_code"], "OK")
                self.assertEqual(
                    [inp.generate_config.model_dump() for inp in inputs], before
                )

    def test_batch_capture_backpressure_raises_in_atomic_mode(self):
        for kwargs in ({}, {"preserve_capture_backpressure": False}):
            with self.subTest(kwargs=kwargs):
                response = self._make_capture_batch_response(
                    (ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE, None)
                )
                client = self._make_batch_client(
                    batch_call=AsyncMock(return_value=response)
                )
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output"
                    ) as convert,
                    self.assertRaises(FtRuntimeException) as caught,
                ):
                    asyncio.run(
                        client.batch_generate(
                            self._make_capture_batch_inputs(2), **kwargs
                        )
                    )
                self.assertEqual(
                    caught.exception.exception_type,
                    ExceptionType.HIDDEN_STATE_CAPTURE_BACKPRESSURE,
                )
                convert.assert_not_called()

    def test_batch_capture_backpressure_rejects_ambiguous_partial_mode(self):
        client = self._make_batch_client()
        with self.assertRaises(FtRuntimeException) as caught:
            asyncio.run(
                client.batch_generate(
                    self._make_capture_batch_inputs(1),
                    allow_partial=True,
                    preserve_capture_backpressure=True,
                )
            )
        self.assertEqual(caught.exception.exception_type, ExceptionType.INVALID_PARAMS)
        client._channel_pool.get.assert_not_awaited()

    def test_batch_capture_backpressure_rejects_non_strict_inputs_before_rpc(self):
        for overrides in (
            {"max_new_tokens": 1},
            {"capture_hidden_states": False},
            {"reuse_cache": True},
            {"return_prompt_logits": True},
        ):
            with self.subTest(overrides=overrides):
                inputs = self._make_capture_batch_inputs(2)
                inputs[1].generate_config = inputs[1].generate_config.model_copy(
                    update=overrides
                )
                before = [inp.generate_config.model_dump() for inp in inputs]
                client = self._make_batch_client()
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub"
                    ) as stub,
                    self.assertRaises(FtRuntimeException) as caught,
                ):
                    asyncio.run(
                        client.batch_generate(
                            inputs, preserve_capture_backpressure=True
                        )
                    )
                self.assertEqual(
                    caught.exception.exception_type, ExceptionType.INVALID_PARAMS
                )
                self.assertIn("invalid batch item 1", caught.exception.message)
                client._channel_pool.get.assert_not_awaited()
                stub.assert_not_called()
                self.assertEqual(
                    [inp.generate_config.model_dump() for inp in inputs], before
                )

    def test_batch_capture_backpressure_never_preserves_other_item_errors(self):
        for code, expected in (
            (ErrorCodePB.INVALID_PARAMS, ExceptionType.INVALID_PARAMS),
            (ErrorCodePB.EXECUTION_EXCEPTION, ExceptionType.EXECUTION_EXCEPTION),
            (ErrorCodePB.NONE_ERROR, ExceptionType.UNKNOWN_ERROR),
            (8107, ExceptionType.UNKNOWN_ERROR),
            (2_000_000_000, ExceptionType.UNKNOWN_ERROR),
        ):
            with self.subTest(code=code):
                response = self._make_capture_batch_response(
                    (ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE, code, None),
                    "HIDDEN_STATE_CAPTURE_BACKPRESSURE busy 8107",
                )
                client = self._make_batch_client(
                    batch_call=AsyncMock(return_value=response)
                )
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output"
                    ) as convert,
                    self.assertRaises(FtRuntimeException) as caught,
                ):
                    asyncio.run(
                        client.batch_generate(
                            self._make_capture_batch_inputs(3),
                            preserve_capture_backpressure=True,
                        )
                    )
                self.assertEqual(caught.exception.exception_type, expected)
                self.assertIn("batch item 1 failed:", caught.exception.message)
                convert.assert_not_called()

    def test_batch_capture_backpressure_transport_and_conversion_still_raise(self):
        details = ErrorDetailsPB(
            error_code=8107, error_message="capture admission full"
        )
        transport_error = _FakeRpcError(
            StatusCode.RESOURCE_EXHAUSTED,
            {"grpc-status-details-bin": details.SerializeToString()},
        )
        for rpc_error, conversion_error, expected in (
            (transport_error, None, FtRuntimeException),
            (None, ValueError("invalid output tensor"), ValueError),
        ):
            with self.subTest(expected=expected):
                response = self._make_capture_batch_response(
                    (ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE, None)
                )
                client = self._make_batch_client(
                    batch_call=AsyncMock(return_value=response, side_effect=rpc_error)
                )
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output",
                        wraps=trans_output,
                        side_effect=conversion_error,
                    ) as convert,
                    self.assertRaises(expected) as caught,
                ):
                    asyncio.run(
                        client.batch_generate(
                            self._make_capture_batch_inputs(2),
                            preserve_capture_backpressure=True,
                        )
                    )
                if rpc_error is not None:
                    convert.assert_not_called()
                    self.assertEqual(
                        caught.exception.exception_type,
                        ExceptionType.HIDDEN_STATE_CAPTURE_BACKPRESSURE,
                    )
                else:
                    convert.assert_called_once()
                    self.assertIs(caught.exception, conversion_error)

    def test_capture_backpressure_code_category_and_single_grpc_details(self):
        code = ExceptionType.HIDDEN_STATE_CAPTURE_BACKPRESSURE
        self.assertEqual(code.value, 8107)
        self.assertEqual(code.category, ExceptionCategory.CAPACITY)
        self.assertEqual(
            _trans_rpc_error_code(ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE), code
        )
        # A capacity transport status or matching text is not an item rejection.
        for raw_code, expected in (
            (8107, code),
            (28, ExceptionType.UNKNOWN_ERROR),
            (606, ExceptionType.EXECUTION_EXCEPTION),
            (None, ExceptionType.MALLOC_ERROR),
        ):
            with self.subTest(raw_code=raw_code):
                metadata = {}
                if raw_code is not None:
                    metadata["grpc-status-details-bin"] = ErrorDetailsPB(
                        error_code=raw_code,
                        error_message="HIDDEN_STATE_CAPTURE_BACKPRESSURE busy 8107",
                    ).SerializeToString()
                error = _FakeRpcError(StatusCode.RESOURCE_EXHAUSTED, metadata)
                client = self._make_batch_client()
                with self.assertRaises(FtRuntimeException) as caught:
                    client._handle_grpc_error(error, "request: [1]")
                self.assertEqual(caught.exception.exception_type, expected)

    def test_batch_enqueue_is_compatibility_alias_for_batch_generate(self):
        client = self._make_batch_client()
        with patch.object(
            client, "batch_generate", new=AsyncMock(return_value=[])
        ) as batch:
            self.assertEqual(asyncio.run(client.batch_enqueue([])), [])
            batch.assert_awaited_once_with([], allow_partial=True)

    def test_batch_enqueue_maps_error_codes_and_handles_missing_messages(self):
        cases = (
            (
                ErrorCodePB.INVALID_PARAMS,
                "batch error",
                ExceptionType.INVALID_PARAMS,
                "batch error",
            ),
            (
                ErrorCodePB.CANCELLED,
                "",
                ExceptionType.CANCELLED_ERROR,
                "CANCELLED",
            ),
            (
                ErrorCodePB.EXECUTION_EXCEPTION,
                "handler threw",
                ExceptionType.EXECUTION_EXCEPTION,
                "handler threw",
            ),
            (
                ErrorCodePB.NONE_ERROR,
                "batch error",
                ExceptionType.UNKNOWN_ERROR,
                "batch error",
            ),
        )

        for (
            error_code,
            error_message,
            expected_exception_type,
            expected_message,
        ) in cases:
            with self.subTest(error_code=error_code, error_message=error_message):
                response = BatchGenerateOutputsPB()
                result = response.results.add()
                result.error_info.error_code = error_code
                result.error_info.error_message = error_message

                client = self._make_batch_client()

                stub = MagicMock()
                stub.BatchGenerateCall = AsyncMock(return_value=response)
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                        return_value=stub,
                    ),
                    self.assertRaises(FtRuntimeException) as context,
                ):
                    asyncio.run(
                        client.batch_generate(
                            [self._make_generate_input(GenerateConfig())]
                        )
                    )

                self.assertEqual(
                    context.exception.exception_type, expected_exception_type
                )
                self.assertEqual(
                    context.exception.message,
                    f"batch item 0 failed: {expected_message}",
                )

    def test_batch_cancel_body_and_nested_error_keep_legacy_contract(self):
        for nested in (False, True):
            with self.subTest(nested=nested):
                response = BatchGenerateOutputsPB()
                result = response.results.add()
                error = result.final_output.error_info if nested else result.error_info
                error.error_code = ErrorCodePB.CANCELLED
                error.error_message = "canceled by client"
                client = self._make_batch_client()
                stub = MagicMock()
                stub.BatchGenerateCall = AsyncMock(return_value=response)
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                        return_value=stub,
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output"
                    ) as convert,
                    self.assertRaises(FtRuntimeException) as caught,
                ):
                    asyncio.run(
                        client.batch_generate(
                            [self._make_generate_input(GenerateConfig())]
                        )
                    )
                self.assertEqual(caught.exception.exception_type.value, 499)
                self.assertEqual(
                    caught.exception.message, "batch item 0 failed: canceled by client"
                )
                convert.assert_not_called()

    def test_batch_enqueue_returns_later_success_after_first_error(self):
        response = BatchGenerateOutputsPB()
        failed = response.results.add()
        failed.error_info.error_code = ErrorCodePB.INVALID_PARAMS
        failed.error_info.error_message = "first item failed"
        response.results.add()
        client = self._make_batch_client()
        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output"
            ) as trans_output_mock,
        ):
            results = asyncio.run(
                client.batch_enqueue(
                    [
                        self._make_generate_input(GenerateConfig()),
                        self._make_generate_input(GenerateConfig()),
                    ]
                )
            )

        self.assertEqual(results[0].exception_type, ExceptionType.INVALID_PARAMS)
        self.assertIs(results[1], trans_output_mock.return_value)
        trans_output_mock.assert_called_once()

    def test_batch_prefill_only_rejects_generated_tokens(self):
        response = BatchGenerateOutputsPB()
        output = response.results.add().final_output.flatten_output
        output.finished.append(True)
        output.aux_info.add().output_len = 1
        client = self._make_batch_client()
        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            self.assertLogs(
                "rtp_llm.cpp.model_rpc.model_rpc_client", level="ERROR"
            ) as logs,
            self.assertRaises(FtRuntimeException) as context,
        ):
            asyncio.run(
                client.batch_enqueue(
                    [self._make_generate_input(GenerateConfig(max_new_tokens=0))]
                )
            )

        self.assertEqual(
            context.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION
        )
        self.assertIn("output_len=1", context.exception.message)
        log_text = "\n".join(logs.output)
        self.assertIn("request_id=1", log_text)
        self.assertIn("aux_info[0]", log_text)

    def test_batch_rejects_metric_only_final_even_without_aux_info(self):
        for preserve in (False, True):
            with self.subTest(preserve=preserve):
                inputs = self._make_capture_batch_inputs(2)
                inputs[1].generate_config.aux_info = False
                response = self._make_capture_batch_response(
                    (ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE if preserve else None, None)
                )
                response.results[1].final_output.frontend_metric_only = True
                client = self._make_batch_client(batch_call=AsyncMock(return_value=response))
                with self.assertRaises(FtRuntimeException) as error:
                    asyncio.run(client.batch_generate(inputs, preserve_capture_backpressure=preserve))
                self.assertEqual(error.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION)
                self.assertIn("batch item 1 returned a metric-only frame", error.exception.message)

    def test_batch_prefill_only_accepts_missing_aux_info_when_disabled(self):
        response = BatchGenerateOutputsPB()
        response.results.add().final_output.CopyFrom(_make_response())
        client = self._make_batch_client()
        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)
        input_py = self._make_generate_input(
            GenerateConfig(max_new_tokens=0, aux_info=False)
        )

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        ):
            results = asyncio.run(client.batch_enqueue([input_py]))

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].generate_outputs), 1)
        self.assertTrue(results[0].generate_outputs[0].finished)
        self.assertIsNone(results[0].generate_outputs[0].aux_info)

    def test_batch_prefill_only_rejects_missing_aux_info(self):
        for preserve in (False, True):
            with self.subTest(preserve=preserve):
                inputs = (
                    self._make_capture_batch_inputs(2)
                    if preserve
                    else [
                        self._make_generate_input(
                            GenerateConfig(max_new_tokens=0, aux_info=True)
                        )
                    ]
                )
                response = BatchGenerateOutputsPB()
                if preserve:
                    response.results.add().error_info.error_code = (
                        ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE
                    )
                response.results.add().final_output.CopyFrom(_make_response())
                client = self._make_batch_client(
                    batch_call=AsyncMock(return_value=response)
                )
                with (
                    self.assertLogs(
                        "rtp_llm.cpp.model_rpc.model_rpc_client", level="ERROR"
                    ) as logs,
                    self.assertRaises(FtRuntimeException) as context,
                ):
                    asyncio.run(
                        client.batch_generate(
                            inputs, preserve_capture_backpressure=True
                        )
                        if preserve
                        else client.batch_enqueue(inputs)
                    )
                self.assertEqual(
                    context.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION
                )
                self.assertIn("completed without aux_info", context.exception.message)
                self.assertIn(
                    f"request_id={inputs[-1].request_id}", "\n".join(logs.output)
                )

    def test_batch_enqueue_maps_unknown_numeric_error_code_without_message(self):
        unknown_error_code = 2_000_000_000
        response = BatchGenerateOutputsPB()
        result = response.results.add()
        result.error_info.error_code = unknown_error_code

        client = self._make_batch_client()

        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)
        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            self.assertRaises(FtRuntimeException) as context,
        ):
            asyncio.run(
                client.batch_generate([self._make_generate_input(GenerateConfig())])
            )

        self.assertEqual(context.exception.exception_type, ExceptionType.UNKNOWN_ERROR)
        self.assertIn(
            f"UNRECOGNIZED_ERROR_CODE_{unknown_error_code}",
            context.exception.message,
        )

    def test_trans_tensor_preserves_scalar_and_zero_numel_shapes(self):
        cases = (
            ("scalar", [], struct.pack("<i", 7), (), 7),
            ("empty_vector", [0], b"", (0,), []),
            ("empty_matrix", [0, 4], b"", (0, 4), []),
            ("prefill_only_output", [1, 1, 0], b"", (1, 1, 0), [[[]]]),
        )

        for name, shape, payload, expected_shape, expected_value in cases:
            with self.subTest(name=name):
                tensor_pb = TensorPB(
                    data_type=TensorPB.DataType.INT32, int32_data=payload
                )
                tensor_pb.shape.extend(shape)

                tensor = trans_tensor(tensor_pb)

                self.assertEqual(tensor.dtype, torch.int32)
                self.assertEqual(tuple(tensor.shape), expected_shape)
                self.assertEqual(tensor.tolist(), expected_value)

    def test_trans_tensor_preserves_default_empty_sentinel(self):
        tensor = trans_tensor(TensorPB())

        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tuple(tensor.shape), (0,))

    def test_trans_tensor_rejects_invalid_shape_and_payload(self):
        cases = (
            ("negative_dimension", [1, -1], b"", "non-negative"),
            ("short_payload", [2], struct.pack("<i", 1), "expected 8 bytes, got 4"),
            (
                "long_scalar_payload",
                [],
                struct.pack("<ii", 1, 2),
                "expected 4 bytes, got 8",
            ),
        )

        for name, shape, payload, expected_message in cases:
            with self.subTest(name=name):
                tensor_pb = TensorPB(
                    data_type=TensorPB.DataType.INT32, int32_data=payload
                )
                tensor_pb.shape.extend(shape)

                with self.assertRaisesRegex(ValueError, expected_message):
                    trans_tensor(tensor_pb)

    def test_prefill_only_rejects_invalid_raw_output_ids(self):
        cases = (
            (TensorPB(data_type=TensorPB.INT32, shape=[0, -1]), "non-negative"),
            (TensorPB(data_type=TensorPB.INT32, shape=[2], int32_data=bytes(4)), "expected 8 bytes, got 4"),
            (TensorPB(data_type=TensorPB.INT32, shape=[1]), "expected 4 bytes, got 0"),
            (TensorPB(data_type=TensorPB.INT32, int32_data=bytes(8)), "expected 4 bytes, got 8"),
            (TensorPB(data_type=TensorPB.INT32, shape=[0], int32_data=bytes(4)), "payload must be empty"),
            (TensorPB(data_type=TensorPB.INT32, fp32_data=bytes(1)), "non-empty fp32_data"),
            (TensorPB(data_type=TensorPB.BF16, bf16_data=bytes(2), int32_data=bytes(4)), "non-empty int32_data"),
            (TensorPB(data_type=TensorPB.INT32, shape=[1, 1, 0], fp16_data=bytes(1)), "non-empty fp16_data"),
            (TensorPB(data_type=TensorPB.FP16, shape=[0], bf16_data=bytes(1)), "non-empty bf16_data"),
            (TensorPB(data_type=999, shape=[0]), "unsupported TensorPB data_type"),
            (TensorPB(shape=[0, 2147483647, 2147483647, 2147483647]), "overflow"),
        )
        input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0, aux_info=False))
        for tensor, message in cases:
            with self.subTest(message=message):
                response = GenerateOutputsPB()  # No finished entries: validate before skipping the frame.
                response.flatten_output.output_ids.CopyFrom(tensor)
                with self.assertRaises(FtRuntimeException) as error:
                    trans_output(input_py, response, StreamState())
                self.assertEqual(error.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION)
                self.assertIn("invalid output_ids:", error.exception.message)
                self.assertIn(message, error.exception.message)

    def test_prefill_only_rejects_raw_output_ids_before_stream_delivery(self):
        scalar = TensorPB(data_type=TensorPB.INT32, int32_data=struct.pack("<i", 123456789))
        for tensor, message in (
            (scalar, "output_ids contains 1 tokens"),
            (TensorPB(int32_data=bytes(1)), "unexpected non-empty int32_data for data_type=0"),
        ):
            with self.subTest(message=message):
                response = GenerateOutputsPB()
                response.flatten_output.output_ids.CopyFrom(tensor)
                wire = GenerateOutputsPB.FromString(response.SerializeToString())
                stub = _RoutingStub(generate_responses=[wire])
                client = self._make_batch_client()
                input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0, aux_info=False))
                delivered = []

                async def consume():
                    async for output in client.enqueue(input_py):
                        delivered.extend(output.generate_outputs)

                with (
                    patch("rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub),
                    self.assertLogs("rtp_llm.cpp.model_rpc.model_rpc_client", level="ERROR") as logs,
                    self.assertRaises(FtRuntimeException) as error,
                ):
                    asyncio.run(consume())
                self.assertEqual(error.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION)
                self.assertIn(message, error.exception.message)
                self.assertIn("output_ids", error.exception.message)
                self.assertNotIn("123456789", error.exception.message)
                log_text = "\n".join(logs.output)
                self.assertIn("request_id=1", log_text)
                self.assertNotIn("123456789", log_text)
                self.assertEqual(delivered, [])
                self.assertTrue(stub.generate_iterator.cancelled)
                self.assertEqual(stub.fetch_calls, [])

    def test_prefill_only_native_batch_checks_raw_output_ids(self):
        response = BatchGenerateOutputsPB()
        first = response.results.add().final_output
        first.CopyFrom(_make_response())
        first.flatten_output.output_ids.CopyFrom(TensorPB(data_type=TensorPB.INT32, shape=[1, 1, 0]))
        first.flatten_output.logits.CopyFrom(TensorPB(shape=[1, 2], fp32_data=struct.pack("<ff", 1.0, 2.0)))
        stub = MagicMock()
        stub.BatchGenerateCall = AsyncMock(return_value=response)
        client = self._make_batch_client()
        peer = self._make_generate_input(
            GenerateConfig(
                max_new_tokens=0,
                capture_hidden_states=True,
                reuse_cache=False,
                aux_info=False,
                logits_index=0,
            )
        )
        peer.request_id = 2
        with patch("rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub):
            (result,) = asyncio.run(client.batch_generate([peer], preserve_capture_backpressure=True))
            (terminal,) = result.generate_outputs
            self.assertTrue(terminal.finished)
            self.assertIsNone(terminal.aux_info)
            self.assertEqual(tuple(terminal.output_ids.shape), (1, 0))
            self.assertEqual(terminal.logits.tolist(), [1.0, 2.0])
            config_pb = stub.BatchGenerateCall.await_args.args[0].inputs[0].generate_config
            self.assertTrue(config_pb.prefill_only and config_pb.capture_hidden_states)
            self.assertFalse(config_pb.reuse_cache)
            self.assertTrue(config_pb.HasField("logits_index"))
            stub.BatchGenerateCall.assert_awaited_once()
            stub.BatchGenerateCall.reset_mock()

            # A valid sibling followed by tokens must fail the entire native call,
            # even when the backend reports output_len=0.
            second = response.results.add().final_output
            second.CopyFrom(_make_response(output_len=0))
            second.flatten_output.output_ids.CopyFrom(
                TensorPB(data_type=TensorPB.INT32, shape=[1, 1, 2], int32_data=struct.pack("<ii", 7, 8))
            )
            input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0, aux_info=True))
            with (
                self.assertLogs("rtp_llm.cpp.model_rpc.model_rpc_client", level="ERROR") as logs,
                self.assertRaises(FtRuntimeException) as error,
            ):
                asyncio.run(client.batch_generate([peer, input_py]))
            self.assertIn("request_id=1", "\n".join(logs.output))
            self.assertEqual(error.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION)
            self.assertIn("output_ids contains 2 tokens", error.exception.message)
            stub.BatchGenerateCall.assert_awaited_once()
            stub.GenerateStreamCall.assert_not_called()
            stub.FetchResponse.assert_not_called()

    def test_master_enqueued_decode_rejects_prefill_only_before_rpc(self):
        client = self._make_batch_client()
        input_py = self._make_generate_input(
            GenerateConfig(max_new_tokens=0, role_addrs=[_decode_role_addr()])
        )
        input_py.enqueued_by_master = True
        with self.assertRaises(FtRuntimeException) as caught:
            asyncio.run(self._run(client, input_py))
        self.assertEqual(caught.exception.exception_type, ExceptionType.INVALID_PARAMS)
        self.assertIn("max_new_tokens > 1", caught.exception.message)
        client._channel_pool.get.assert_not_awaited()

    def test_fusion_prefill_only_stream_accepts_raw_empty_output_ids(self):
        tensors = (
            None,
            TensorPB(),
            TensorPB(data_type=TensorPB.INT32),
            TensorPB(shape=[0]),
            TensorPB(data_type=TensorPB.FP16, shape=[0, 4]),
            TensorPB(data_type=TensorPB.BF16, shape=[1, 1, 0]),
            TensorPB(data_type=TensorPB.INT32, shape=[1, 1, 0]),
        )
        responses = [GenerateOutputsPB()]
        for index, tensor in enumerate(tensors):
            last = index == len(tensors) - 1
            response = _make_response(finished=last, output_len=0 if last else None)
            if tensor is not None:
                response.flatten_output.output_ids.CopyFrom(tensor)
            responses.append(GenerateOutputsPB.FromString(response.SerializeToString()))
        input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0, aux_info=True))
        client = self._make_batch_client()
        stub = _RoutingStub(generate_responses=responses)
        with patch("rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub):
            outputs = asyncio.run(self._run(client, input_py))
        self.assertFalse(stub.generate_iterator.cancelled)
        self.assertEqual(stub.fetch_calls, [])
        self.assertEqual([o.finished for o in outputs], [False] * 6 + [True])
        self.assertIsNotNone(outputs[-1].aux_info)
        for output in outputs[:-2]:
            self.assertIsNone(output.output_ids)
        for output, dtype in zip(outputs[-2:], (torch.bfloat16, torch.int32)):
            self.assertEqual(output.output_ids.dtype, dtype)
            self.assertEqual(tuple(output.output_ids.shape), (1, 0))
            self.assertEqual(output.output_ids.numel(), 0)

    def test_trans_output_accepts_prefill_only_empty_output_ids(self):
        input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0))
        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.append(True)
        output_pb.aux_info.add().output_len = 0
        output_pb.output_ids.data_type = TensorPB.DataType.INT32
        output_pb.output_ids.shape.extend([1, 1, 0])

        outputs = trans_output(input_py, outputs_pb, StreamState())

        self.assertEqual(len(outputs.generate_outputs), 1)
        output_ids = outputs.generate_outputs[0].output_ids
        self.assertEqual(output_ids.dtype, torch.int32)
        self.assertEqual(tuple(output_ids.shape), (1, 0))
        self.assertEqual(output_ids.numel(), 0)

    def test_trans_output_round_trips_prompt_logits_payload(self):
        input_py = self._make_generate_input(
            GenerateConfig(return_prompt_logits=True, prompt_logits_top_k=3)
        )
        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.append(True)
        prompt_logits = output_pb.prompt_logits
        prompt_logits.topk_logprobs.data_type = TensorPB.DataType.FP32
        prompt_logits.topk_logprobs.shape.extend([2, 3])
        prompt_logits.topk_logprobs.fp32_data = struct.pack(
            "<6f", -0.1, -0.2, -0.3, -0.4, -0.5, -0.6
        )
        prompt_logits.topk_token_ids.data_type = TensorPB.DataType.INT32
        prompt_logits.topk_token_ids.shape.extend([2, 3])
        prompt_logits.topk_token_ids.int32_data = struct.pack("<6i", 1, 2, 3, 4, 5, 6)
        prompt_logits.target_logprobs.data_type = TensorPB.DataType.FP32
        prompt_logits.target_logprobs.shape.extend([2])
        prompt_logits.target_logprobs.fp32_data = struct.pack("<2f", -1.5, -2.5)
        prompt_logits.start_pos = 2
        prompt_logits.end_pos = 4

        outputs = trans_output(input_py, outputs_pb, StreamState())

        self.assertEqual(len(outputs.generate_outputs), 1)
        actual = outputs.generate_outputs[0].prompt_logits
        self.assertIsNotNone(actual)
        torch.testing.assert_close(
            actual["topk_logprobs"],
            torch.tensor([[-0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]]),
        )
        torch.testing.assert_close(
            actual["topk_token_ids"],
            torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32),
        )
        torch.testing.assert_close(
            actual["target_logprobs"], torch.tensor([-1.5, -2.5])
        )
        self.assertEqual(actual["start_pos"], 2)
        self.assertEqual(actual["end_pos"], 4)

    def test_trans_input_writes_typed_grammar_fields_consistently(self):
        grammar_fields = ("json_schema", "regex", "ebnf", "structural_tag")
        cases = [
            (
                "json_schema",
                {"type": "object"},
                '{"type":"object"}',
                lambda pb: pb.json_schema,
            ),
            ("regex", r"[a-z]+", r"[a-z]+", lambda pb: pb.regex),
            ("ebnf", 'root ::= "a"', 'root ::= "a"', lambda pb: pb.ebnf),
            (
                "structural_tag",
                {
                    "type": "structural_tag",
                    "format": {"type": "regex", "pattern": "a"},
                },
                '{"type":"structural_tag","format":{"type":"regex","pattern":"a"}}',
                lambda pb: pb.structural_tag,
            ),
        ]

        for field, value, expected, field_value in cases:
            with self.subTest(field=field):
                config = GenerateConfig(**{field: value})
                config_before_rpc = config.model_dump()
                input_pb = trans_input(self._make_generate_input(config))

                self.assertEqual(config.model_dump(), config_before_rpc)
                self.assertTrue(input_pb.generate_config.HasField(field))
                self.assertEqual(field_value(input_pb.generate_config).value, expected)
                for removed_field in (
                    "response_format",
                    "grammar_terminate_without_stop_token",
                ):
                    self.assertNotIn(
                        removed_field,
                        input_pb.generate_config.DESCRIPTOR.fields_by_name,
                    )
                for other_field in grammar_fields:
                    if other_field != field:
                        self.assertFalse(input_pb.generate_config.HasField(other_field))

    def test_trans_input_does_not_reapply_reasoning_envelope(self):
        config = GenerateConfig(
            response_format={"type": "json_object"},
            in_think_mode=True,
            end_think_token_ids=[7],
            max_thinking_tokens=16,
        )
        config.finalize_response_format(
            reasoning_format=ReasoningFormat(
                tag_begin="",
                tag_end="</think>",
            )
        )
        config_before_rpc = config.model_dump()

        input_pb = trans_input(self._make_generate_input(config))

        self.assertEqual(config.model_dump(), config_before_rpc)
        structural_tag = json.loads(input_pb.generate_config.structural_tag.value)
        elements = structural_tag["format"]["elements"]
        self.assertEqual(len(elements), 2)
        self.assertEqual(elements[0]["type"], "tag")
        self.assertNotIn("excludes", elements[0]["content"])
        self.assertEqual(elements[1]["type"], "json_schema")

    def test_trans_output_preserves_writeback_billing_and_physical_reuse(self):
        input_py = GenerateInput(
            token_ids=torch.arange(8, dtype=torch.int32),
            generate_config=GenerateConfig(aux_info=True),
            request_id=1,
            mm_inputs=[],
        )
        for first_use_len in (0, 2):
            with self.subTest(first_use_len=first_use_len):
                outputs_pb = GenerateOutputsPB()
                output_pb = outputs_pb.flatten_output
                output_pb.finished.append(False)
                aux_info = output_pb.aux_info.add()
                aux_info.total_reuse_len = 6 - first_use_len
                aux_info.writeback_first_use_len = first_use_len
                aux_info.local_reuse_len = 6

                outputs = trans_output(input_py, outputs_pb, StreamState())

                actual = outputs.generate_outputs[0].aux_info
                self.assertEqual(actual.reuse_len, 6 - first_use_len)
                self.assertEqual(actual.actual_reuse_len, 6)
                self.assertEqual(actual.writeback_first_use_len, first_use_len)
                self.assertEqual(actual.local_reuse_len, 6)

    def test_trans_input_preserves_enabled_reasoning_envelope_and_explicit_format(self):
        for fields in ({}, {"response_format": {"type": "json_object"}}):
            with self.subTest(fields=fields):
                config = GenerateConfig(max_thinking_tokens=16, **fields)
                env = GenerateEnvConfig()
                env.think_mode = "enabled"
                env.think_end_token_id = 7
                config.add_thinking_params(None, env)
                config = config.model_copy(deep=True)
                config_before_rpc = config.model_dump()
                first_pb = trans_input(
                    self._make_generate_input(config)
                ).generate_config
                second_pb = trans_input(
                    self._make_generate_input(config)
                ).generate_config
                self.assertEqual(config.model_dump(), config_before_rpc)
                self.assertEqual(first_pb, second_pb)
                self.assertTrue(first_pb.in_think_mode)
                self.assertEqual(first_pb.thinking_mode, int(ThinkingMode.ENABLED))
                self.assertEqual(list(first_pb.end_think_token_ids), [7])
                self.assertTrue(first_pb.HasField("structural_tag"))
                self.assertFalse(first_pb.HasField("json_schema"))
                self.assertFalse(first_pb.HasField("regex"))
                self.assertFalse(first_pb.HasField("ebnf"))
                envelope = json.loads(first_pb.structural_tag.value)
                final = envelope["format"]["elements"][-1]
                if fields:
                    self.assertEqual(
                        final,
                        {
                            "type": "json_schema",
                            "json_schema": {
                                "anyOf": [{"type": "object"}, {"type": "array"}]
                            },
                            "style": "json",
                        },
                    )
                else:
                    self.assertEqual(final, {"type": "any_text"})
                self.assertTrue(config._reasoning_envelope_applied)
                self.assertNotIn(
                    "enable_think_processor", first_pb.DESCRIPTOR.fields_by_name
                )

    def test_trans_output_preserves_speculative_acceptance_counters(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2], dtype=torch.int32),
            generate_config=GenerateConfig(aux_info=True),
            request_id=1,
            mm_inputs=[],
        )
        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.append(False)
        aux_info = output_pb.aux_info.add()
        aux_info.speculative_draft_rounds = 7
        aux_info.speculative_accepted_tokens_per_pos.extend([6, 4, 2])

        outputs = trans_output(input_py, outputs_pb, StreamState())

        self.assertEqual(len(outputs.generate_outputs), 1)
        actual = outputs.generate_outputs[0].aux_info
        self.assertEqual(actual.speculative_draft_rounds, 7)
        self.assertEqual(actual.speculative_accepted_tokens_per_pos, [6, 4, 2])
        self.assertEqual(actual.speculative_verified_draft_tokens, -1)

    def test_verified_draft_counter_presence_distinguishes_zero_unknown_and_int64(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2], dtype=torch.int32),
            generate_config=GenerateConfig(aux_info=True),
            request_id=1,
            mm_inputs=[],
        )
        for value in (None, 0, -1, 2**40):
            with self.subTest(value=value):
                output = GenerateOutputsPB()
                output.flatten_output.finished.append(False)
                aux = output.flatten_output.aux_info.add()
                if value is not None:
                    aux.speculative_verified_draft_tokens = value
                decoded = trans_output(input_py, output, StreamState())
                self.assertEqual(
                    decoded.generate_outputs[
                        0
                    ].aux_info.speculative_verified_draft_tokens,
                    -1 if value is None else value,
                )

    def test_trans_output_preserves_prefill_reuse_and_decode_diagnostics(self):
        for prefill_reuse in (343040, 0):
            for streaming in (True, False):
                with self.subTest(prefill_reuse=prefill_reuse, streaming=streaming):
                    input_py = GenerateInput(
                        token_ids=torch.zeros(347211, dtype=torch.int32),
                        generate_config=GenerateConfig(
                            aux_info=True, is_streaming=streaming
                        ),
                        request_id=1,
                        mm_inputs=[],
                    )
                    response = GenerateOutputsPB()
                    output = response.flatten_output
                    output.finished.append(True)
                    output.output_ids.data_type = TensorPB.INT32
                    output.output_ids.shape.extend([1, 1])
                    output.output_ids.int32_data = struct.pack("<i", 42)
                    aux = output.aux_info.add()
                    aux.pd_sep = True
                    aux.input_len = 347211
                    aux.output_len = 1
                    aux.total_reuse_len = prefill_reuse
                    aux.local_reuse_len = prefill_reuse
                    aux.memory_reuse_len = prefill_reuse
                    aux.prefill_total_reuse_len = prefill_reuse
                    aux.prefill_local_reuse_len = prefill_reuse
                    aux.prefill_memory_reuse_len = prefill_reuse
                    aux.decode_total_reuse_len = 347136
                    aux.decode_local_reuse_len = 347136

                    wire_response = GenerateOutputsPB.FromString(
                        response.SerializeToString()
                    )
                    actual = (
                        trans_output(input_py, wire_response, StreamState())
                        .generate_outputs[0]
                        .aux_info
                    )

                    self.assertTrue(actual.pd_sep)
                    self.assertEqual(actual.input_len, 347211)
                    self.assertEqual(actual.reuse_len, prefill_reuse)
                    self.assertEqual(actual.local_reuse_len, prefill_reuse)
                    self.assertEqual(actual.memory_reuse_len, prefill_reuse)
                    self.assertEqual(actual.prefill_total_reuse_len, prefill_reuse)
                    self.assertEqual(actual.prefill_memory_reuse_len, prefill_reuse)
                    self.assertEqual(actual.decode_total_reuse_len, 347136)
                    self.assertEqual(actual.decode_local_reuse_len, 347136)
                    self.assertEqual(actual.decode_memory_reuse_len, 0)

    def test_trans_output_generation_prefill_cuda_graph_status_compatibility(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2], dtype=torch.int32),
            generate_config=GenerateConfig(aux_info=True),
            request_id=1,
            mm_inputs=[],
        )
        for wire_status, expected_status in (
            ("replayed", "replayed"),
            ("", "not_requested"),
        ):
            with self.subTest(wire_status=wire_status):
                outputs_pb = GenerateOutputsPB()
                output_pb = outputs_pb.flatten_output
                output_pb.finished.append(False)
                output_pb.aux_info.add().generation_prefill_cuda_graph_status = (
                    wire_status
                )

                outputs = trans_output(input_py, outputs_pb, StreamState())

                self.assertEqual(
                    outputs.generate_outputs[
                        0
                    ].aux_info.generation_prefill_cuda_graph_status,
                    expected_status,
                )

    def test_frontend_metric_envelope_stays_out_of_public_aux_info(self):
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(aux_info=True),
        )
        outputs_pb = GenerateOutputsPB()
        outputs_pb.frontend_metric_only = True
        outputs_pb.frontend_input_len.value = 19
        outputs_pb.frontend_output_len.value = 23
        outputs_pb.frontend_context_token_num.value = 11
        outputs_pb.frontend_context_token_num_with_cache.value = 13
        outputs_pb.frontend_context_execute_time_us.value = 101
        outputs_pb.frontend_context_execute_time_with_cache_us.value = 81
        outputs_pb.frontend_generate_token_num.value = 17
        outputs_pb.frontend_generate_execute_time_us.value = 201
        outputs_pb.frontend_sp_tpot_samples.add(sequence_id=3, tpot_us=12345.5)
        outputs_pb.frontend_speculative_verify_rounds.value = 3
        outputs_pb.frontend_speculative_accepted_token_num.value = 9
        outputs_pb.frontend_speculative_proposed_draft_tokens.value = 12
        outputs_pb.flatten_output.finished.append(False)
        outputs_pb.flatten_output.aux_info.add().output_len = 4

        output = trans_output(input_py, outputs_pb, StreamState())

        self.assertTrue(output.frontend_metric_only)
        self.assertEqual(output.frontend_input_len, 19)
        self.assertEqual(output.frontend_output_len, 23)
        self.assertEqual(output.frontend_context_token_num, 11)
        self.assertEqual(output.frontend_context_token_num_with_cache, 13)
        self.assertEqual(output.frontend_context_execute_time_us, 101)
        self.assertEqual(output.frontend_context_execute_time_with_cache_us, 81)
        self.assertEqual(output.frontend_generate_token_num, 17)
        self.assertEqual(output.frontend_generate_execute_time_us, 201)
        self.assertEqual(output.frontend_sp_tpot_samples, [(3, 12345.5)])
        self.assertEqual(output.frontend_speculative_verify_rounds, 3)
        self.assertEqual(output.frontend_speculative_accepted_token_num, 9)
        self.assertEqual(output.frontend_speculative_proposed_draft_tokens, 12)
        self.assertNotIn(
            "frontend_metric_only",
            asdict(output.generate_outputs[0].aux_info),
        )
        self.assertNotIn(
            "frontend_generate_token_num",
            asdict(output.generate_outputs[0].aux_info),
        )
        self.assertNotIn(
            "frontend_context_token_num",
            asdict(output.generate_outputs[0].aux_info),
        )
        self.assertNotIn(
            "frontend_generate_execute_time_us",
            asdict(output.generate_outputs[0].aux_info),
        )
        self.assertNotIn(
            "speculative_verify_rounds",
            asdict(output.generate_outputs[0].aux_info),
        )

    def test_empty_payload_preserves_frontend_metric_envelope(self):
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(aux_info=True),
        )
        outputs_pb = GenerateOutputsPB()
        outputs_pb.frontend_metric_only = True
        outputs_pb.frontend_generate_token_num.value = 7

        output = trans_output(input_py, outputs_pb, StreamState())

        self.assertTrue(output.frontend_metric_only)
        self.assertEqual(output.frontend_generate_token_num, 7)
        self.assertEqual(output.generate_outputs, [])

    def test_single_prefill_metric_frame_is_private_progress(self):
        async def collect(client, inp):
            return [frame async for frame in client.enqueue(inp)]

        fusion = RoleAddr(role=RoleType.PDFUSION, ip="fusion", http_port=8000, grpc_port=9000)
        for route in ([], [fusion]):
            for opted_in in (False, True):
                with self.subTest(route=route, opted_in=opted_in):
                    marker = _make_response(finished=True, output_len=1)
                    marker.frontend_metric_only = True
                    frames = [marker, _make_response(finished=True, output_len=0)]
                    stub = _RoutingStub(generate_responses=frames)
                    client = self._make_batch_client()
                    config = GenerateConfig(
                        max_new_tokens=0, role_addrs=route
                    )
                    inp = self._make_generate_input(config.model_copy(update={"frontend_metric_streaming": opted_in}))
                    with patch("rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub):
                        result = asyncio.run(collect(client, inp))
                    self.assertEqual([o.frontend_metric_only for o in result], [True, False] if opted_in else [False])
                    self.assertEqual(result[-1].generate_outputs[0].aux_info.output_len, 0)

    def test_metric_only_frame_does_not_advance_business_output_state(self):
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(aux_info=True),
        )
        state = StreamState()
        frame = GenerateOutputsPB()
        frame.frontend_metric_only = True
        frame.flatten_output.finished.append(False)
        frame.flatten_output.aux_info.add().output_len = 1
        frame.frontend_sp_tpot_samples.add(sequence_id=1, tpot_us=100.0)

        result = trans_output(input_py, frame, state)

        self.assertFalse(state.seen_output)
        self.assertFalse(state.prefill_aux_info_observed)
        self.assertEqual(result.frontend_sp_tpot_samples, [(1, 100.0)])

    def test_absent_frontend_metric_envelope_defaults_to_none(self):
        input_py = GenerateInput(
            request_id=123,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(aux_info=True),
        )

        output = trans_output(input_py, GenerateOutputsPB(), StreamState())

        self.assertFalse(output.frontend_metric_only)
        self.assertIsNone(output.frontend_input_len)
        self.assertIsNone(output.frontend_generate_token_num)
        self.assertIsNone(output.frontend_generate_execute_time_us)
        self.assertEqual(output.generate_outputs, [])
    def test_trans_output_xgrammar_update_timeout(self):
        for timed_out in (None, False, True):
            for aux_info_enabled in (False, True):
                with self.subTest(
                    timed_out=timed_out, aux_info_enabled=aux_info_enabled
                ):
                    input_py = GenerateInput(
                        token_ids=torch.tensor([1, 2], dtype=torch.int32),
                        generate_config=GenerateConfig(aux_info=aux_info_enabled),
                        request_id=1,
                        mm_inputs=[],
                    )
                    outputs_pb = GenerateOutputsPB()
                    output_pb = outputs_pb.flatten_output
                    output_pb.finished.append(True)
                    aux_info = output_pb.aux_info.add()
                    # Omitted fields from older workers retain the false default.
                    if timed_out is not None:
                        aux_info.xgrammar_update_timeout = timed_out
                    wire_output = GenerateOutputsPB.FromString(
                        outputs_pb.SerializeToString()
                    )

                    outputs = trans_output(input_py, wire_output, StreamState())

                    actual = outputs.generate_outputs[0].aux_info
                    if aux_info_enabled:
                        self.assertEqual(
                            actual.xgrammar_update_timeout, bool(timed_out)
                        )
                    else:
                        self.assertIsNone(actual)

    @unittest.skip("need fix")
    def test_generate_stream(self):
        client = FakeModelRpcClient()
        generate_config: GenerateConfig = GenerateConfig(using_hf_sampling=False)
        input = GenerateInput(
            token_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
            generate_config=generate_config,
        )
        res = asyncio.run(self._run(client, input))
        self.assertEqual(len(res), 3)
        self.assertEqual(list(res[0].output_ids.shape), [1, 1])
        self.assertEqual(res[0].output_ids.tolist(), [[0]])
        self.assertEqual(res[0].finished, False)
        self.assertEqual(res[0].aux_info.iter_count, 2)
        self.assertEqual(res[0].aux_info.output_len, 1)

        self.assertEqual(list(res[1].output_ids.shape), [1, 2])
        self.assertEqual(res[1].output_ids.tolist(), [[0, 1]])
        self.assertEqual(res[1].finished, False)
        self.assertEqual(res[1].aux_info.iter_count, 3)
        self.assertEqual(res[1].aux_info.output_len, 2)

        self.assertEqual(res[2].finished, True)

    def test_enable_disk_cache_serialization(self):
        self.assertTrue(GenerateConfig(using_hf_sampling=False).enable_disk_cache)

        for enabled in (False, True):
            generate_config = GenerateConfig(
                using_hf_sampling=False, enable_disk_cache=enabled
            )
            input = GenerateInput(
                token_ids=torch.tensor([1]),
                generate_config=generate_config,
                request_id=0,
                mm_inputs=[],
            )

            generate_config_pb = trans_input(input).generate_config
            self.assertEqual(generate_config_pb.enable_disk_cache, enabled)

    def test_enable_p2p_writeback_serialization_preserves_presence(self):
        self.assertIsNone(GenerateConfig(using_hf_sampling=False).enable_p2p_writeback)

        for enabled in (None, False, True):
            kwargs = {}
            if enabled is not None:
                kwargs["enable_p2p_writeback"] = enabled
            input = GenerateInput(
                token_ids=torch.tensor([1]),
                generate_config=GenerateConfig(using_hf_sampling=False, **kwargs),
                request_id=0,
                mm_inputs=[],
            )

            generate_config_pb = trans_input(input).generate_config
            self.assertEqual(
                generate_config_pb.HasField("enable_p2p_writeback"),
                enabled is not None,
            )
            if enabled is not None:
                self.assertEqual(generate_config_pb.enable_p2p_writeback.value, enabled)

    def test_generate_stream_with_logits_index(self):
        client = FakeModelRpcClient()
        generate_config: GenerateConfig = GenerateConfig(
            return_logits=True,
            logits_index=1,
            return_incremental=True,
            is_streaming=True,
        )
        input = GenerateInput(
            token_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
            generate_config=generate_config,
            request_id=123,
            mm_inputs=[],
        )
        res = asyncio.run(self._run(client, input))

        self.assertEqual(len(res), 3)

        # res[0] 是第一个token
        self.assertTrue(hasattr(res[0], "logits"))
        self.assertIsNotNone(res[0].logits)
        logits_0 = res[0].logits.tolist()
        self.assertAlmostEqual(logits_0[0][0], 0.0, places=6)
        self.assertAlmostEqual(logits_0[0][1], 0.0, places=6)

        # res[1] 是第二个token
        self.assertTrue(hasattr(res[1], "logits"))
        self.assertIsNotNone(res[1].logits)
        logits_1 = res[1].logits.tolist()
        self.assertAlmostEqual(logits_1[0][0], 0.1, places=6)
        self.assertAlmostEqual(logits_1[0][1], 0.2, places=6)
        self.assertEqual(res[1].aux_info.speculative_draft_rounds, 4)
        self.assertEqual(res[1].aux_info.speculative_verified_draft_tokens, 11)
        self.assertEqual(res[1].aux_info.speculative_accepted_tokens_per_pos, [3, 2, 1])

        # res[2] 是完成标记，包含指定位置token的logits
        self.assertTrue(res[2].finished)
        self.assertTrue(hasattr(res[2], "logits"))
        self.assertIsNotNone(res[2].logits)
        logits_2 = res[2].logits.tolist()
        self.assertAlmostEqual(logits_2[0][0], 0.0, places=6)
        self.assertAlmostEqual(logits_2[0][1], 0.0, places=6)

    def test_trans_input_request_info(self):
        input_pb = trans_input(
            GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(trace_id="trace-from-config"),
                request_id=123,
                mm_inputs=[],
                headers={"x-request-id": "header-request-id"},
                request_info=RequestInfo(
                    frontend_ip="10.0.0.1",
                    dash_ip="10.0.0.2",
                    trace_id="trace-from-info",
                    request_id="source-request-id",
                    source_role="frontend",
                ),
            )
        )

        self.assertEqual(input_pb.request_info.frontend_ip, "10.0.0.1")
        self.assertEqual(input_pb.request_info.dash_ip, "10.0.0.2")
        self.assertEqual(input_pb.request_info.trace_id, "trace-from-info")
        self.assertEqual(input_pb.request_info.request_id, "source-request-id")
        self.assertEqual(input_pb.request_info.source_role, "frontend")

    def test_trans_input_dual_writes_role_addrs(self):
        input_pb = trans_input(
            GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(
                    role_addrs=[
                        _prefill_role_addr(),
                        _decode_role_addr(),
                    ]
                ),
                request_id=123,
                mm_inputs=[],
            )
        )

        self.assertEqual(len(input_pb.generate_config.role_addrs), 2)
        self.assertEqual(
            [role_addr.role for role_addr in input_pb.generate_config.role_addrs],
            [RoleAddrPB.PREFILL, RoleAddrPB.DECODE],
        )
        self.assertEqual(
            [role_addr.role_str for role_addr in input_pb.generate_config.role_addrs],
            ["PREFILL", "DECODE"],
        )

    def test_compact_logprobs_config_and_output_roundtrip(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(return_logprobs=True, top_logprobs=2),
            request_id=123,
            mm_inputs=[],
        )
        input_pb = trans_input(input_py)
        self.assertTrue(input_pb.generate_config.return_logprobs)
        self.assertEqual(input_pb.generate_config.top_logprobs, 2)

        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.append(False)
        output_pb.output_ids.data_type = TensorPB.DataType.INT32
        output_pb.output_ids.shape.extend([1, 2])
        output_pb.output_ids.int32_data = struct.pack("<ii", 10, 11)

        output_pb.token_logprobs.data_type = TensorPB.DataType.FP32
        output_pb.token_logprobs.shape.extend([1, 2])
        output_pb.token_logprobs.fp32_data = struct.pack("<ff", -0.1, -0.2)

        output_pb.top_logprob_token_ids.data_type = TensorPB.DataType.INT32
        output_pb.top_logprob_token_ids.shape.extend([1, 2, 2])
        output_pb.top_logprob_token_ids.int32_data = struct.pack(
            "<iiii", 10, 12, 11, 13
        )

        output_pb.top_logprobs.data_type = TensorPB.DataType.FP32
        output_pb.top_logprobs.shape.extend([1, 2, 2])
        output_pb.top_logprobs.fp32_data = struct.pack("<ffff", -0.1, -1.1, -0.2, -1.2)
        output_pb.logprobs_offsets.append(0)
        output_pb.logprobs_counts.append(2)

        result = trans_output(input_py, outputs_pb, StreamState())
        self.assertEqual(len(result.generate_outputs), 1)
        output = result.generate_outputs[0]
        self.assertEqual(output.token_logprobs.shape, torch.Size([2]))
        self.assertEqual(output.top_logprob_token_ids.shape, torch.Size([2, 2]))
        self.assertEqual(output.top_logprobs.shape, torch.Size([2, 2]))
        self.assertEqual(output.logprobs_offset, 0)
        self.assertEqual(output.logprobs_count, 2)
        self.assertTrue(
            torch.equal(
                output.top_logprob_token_ids,
                torch.tensor([[10, 12], [11, 13]], dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.allclose(
                output.token_logprobs,
                torch.tensor([-0.1, -0.2], dtype=torch.float32),
            )
        )

    def test_compact_logprobs_zero_top_k_output_roundtrip(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(return_logprobs=True, top_logprobs=0),
            request_id=123,
            mm_inputs=[],
        )

        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.append(False)
        output_pb.output_ids.data_type = TensorPB.DataType.INT32
        output_pb.output_ids.shape.extend([1, 2])
        output_pb.output_ids.int32_data = struct.pack("<ii", 10, 11)

        output_pb.token_logprobs.data_type = TensorPB.DataType.FP32
        output_pb.token_logprobs.shape.extend([1, 2])
        output_pb.token_logprobs.fp32_data = struct.pack("<ff", -0.1, -0.2)

        output_pb.top_logprob_token_ids.data_type = TensorPB.DataType.INT32
        output_pb.top_logprob_token_ids.shape.extend([1, 2, 0])
        output_pb.top_logprobs.data_type = TensorPB.DataType.FP32
        output_pb.top_logprobs.shape.extend([1, 2, 0])
        output_pb.logprobs_offsets.append(0)
        output_pb.logprobs_counts.append(2)

        result = trans_output(input_py, outputs_pb, StreamState())

        self.assertEqual(len(result.generate_outputs), 1)
        output = result.generate_outputs[0]
        self.assertEqual(output.token_logprobs.shape, torch.Size([2]))
        self.assertEqual(output.top_logprob_token_ids.shape, torch.Size([2, 0]))
        self.assertEqual(output.top_logprob_token_ids.dtype, torch.int32)
        self.assertEqual(output.top_logprobs.shape, torch.Size([2, 0]))
        self.assertEqual(output.top_logprobs.dtype, torch.float32)

    def test_compact_logprobs_boundary_uses_count_to_remove_rpc_padding(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(return_logprobs=True, top_logprobs=1),
            request_id=123,
            mm_inputs=[],
        )

        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.extend([False, False])
        output_pb.output_ids.data_type = TensorPB.DataType.INT32
        output_pb.output_ids.shape.extend([2, 1, 5])
        output_pb.output_ids.int32_data = struct.pack(
            "<10i", 10, 11, 128822, 271, 20, 30, 31, 32, 0, 0
        )

        # Row 0 owns two real content rows plus one transport padding row;
        # row 1 owns all three rows.
        output_pb.token_logprobs.data_type = TensorPB.DataType.FP32
        output_pb.token_logprobs.shape.extend([2, 3])
        output_pb.token_logprobs.fp32_data = struct.pack(
            "<6f", -0.13, -0.20, 0.0, -0.30, -0.31, -0.32
        )
        output_pb.top_logprob_token_ids.data_type = TensorPB.DataType.INT32
        output_pb.top_logprob_token_ids.shape.extend([2, 3, 1])
        output_pb.top_logprob_token_ids.int32_data = struct.pack(
            "<6i", 271, 20, 0, 30, 31, 32
        )
        output_pb.top_logprobs.data_type = TensorPB.DataType.FP32
        output_pb.top_logprobs.shape.extend([2, 3, 1])
        output_pb.top_logprobs.fp32_data = struct.pack(
            "<6f", -0.13, -0.20, 0.0, -0.30, -0.31, -0.32
        )
        output_pb.logprobs_offsets.extend([3, 0])
        output_pb.logprobs_counts.extend([2, 3])

        result = trans_output(input_py, outputs_pb, StreamState())

        first, second = result.generate_outputs
        self.assertEqual(first.logprobs_offset, 3)
        self.assertEqual(first.logprobs_count, 2)
        self.assertEqual(first.token_logprobs.shape, torch.Size([2]))
        self.assertTrue(
            torch.allclose(
                first.token_logprobs,
                torch.tensor([-0.13, -0.20], dtype=torch.float32),
            )
        )
        self.assertEqual(first.top_logprob_token_ids.tolist(), [[271], [20]])
        self.assertEqual(second.logprobs_offset, 0)
        self.assertEqual(second.logprobs_count, 3)
        self.assertEqual(second.token_logprobs.shape, torch.Size([3]))

    def test_compact_logprobs_thinking_only_metadata_survives_without_tensors(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(return_logprobs=True, top_logprobs=0),
            request_id=123,
            mm_inputs=[],
        )

        outputs_pb = GenerateOutputsPB()
        output_pb = outputs_pb.flatten_output
        output_pb.finished.append(False)
        output_pb.output_ids.data_type = TensorPB.DataType.INT32
        output_pb.output_ids.shape.extend([1, 3])
        output_pb.output_ids.int32_data = struct.pack("<3i", 10, 11, 128822)
        output_pb.logprobs_offsets.append(3)
        output_pb.logprobs_counts.append(0)

        result = trans_output(input_py, outputs_pb, StreamState())

        output = result.generate_outputs[0]
        self.assertEqual(output.logprobs_offset, 3)
        self.assertEqual(output.logprobs_count, 0)
        self.assertIsNone(output.token_logprobs)
        self.assertIsNone(output.top_logprob_token_ids)
        self.assertIsNone(output.top_logprobs)

    def test_trans_input_request_info_fallback(self):
        input_pb = trans_input(
            GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(trace_id="trace-from-config"),
                request_id=123,
                mm_inputs=[],
                headers={"x-request-id": "header-request-id"},
            )
        )

        self.assertEqual(input_pb.request_info.trace_id, "trace-from-config")
        self.assertEqual(input_pb.request_info.request_id, "header-request-id")

    def test_trans_input_request_info_trace_header_fallback(self):
        traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00"
        input_pb = trans_input(
            GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(),
                request_id=123,
                mm_inputs=[],
                headers={"traceparent": traceparent},
            )
        )

        self.assertEqual(
            input_pb.request_info.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736"
        )
        self.assertEqual(
            input_pb.request_info.request_id, "4bf92f3577b34da6a3ce929d0e0e4736"
        )

    def test_master_enqueued_request_uses_decode_stream(self):
        async def read_first_and_close(client, request):
            stream = client.enqueue(request)
            try:
                await stream.__anext__()
            finally:
                await stream.aclose()

        decode = _decode_role_addr("decode-worker", 9001)
        prefill = _prefill_role_addr("prefill-worker", 9000)
        for finished, role_addrs in ((True, [decode]), (False, [prefill, decode])):
            with self.subTest(finished=finished):
                client = ModelRpcClient(
                    addresses=["worker:9000"],
                    client_config={},
                    max_rpc_timeout_ms=0,
                    role_type=RoleType.DECODE,
                )
                client._channel_pool = _FakeChannelPool()
                stub = _RoutingStub(
                    generate_responses=[_make_response(finished=finished)]
                )
                input_py = GenerateInput(
                    token_ids=torch.tensor([1, 2, 3]),
                    generate_config=GenerateConfig(
                        timeout_ms=1000,
                        role_addrs=role_addrs,
                    ),
                    request_id=321,
                    mm_inputs=[],
                    enqueued_by_master=True,
                )

                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                        return_value=stub,
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                        return_value=(None, []),
                    ) as start_span,
                ):
                    if finished:
                        self.assertEqual(
                            len(asyncio.run(self._run(client, input_py))), 1
                        )
                    else:
                        asyncio.run(read_first_and_close(client, input_py))

                self.assertEqual(client._channel_pool.targets, ["decode-worker:9001"])
                self.assertEqual(len(stub.generate_calls), 1)
                self.assertEqual(stub.generate_calls[0][0].request_id, 321)
                self.assertEqual(stub.generate_calls[0][1]["timeout"], 1.0)
                self.assertEqual(stub.fetch_calls, [])
                self.assertTrue(stub.generate_calls[0][0].enqueued_by_master)
                start_span.assert_called_once_with(
                    "rtp_llm.generate_stream_call", "decode-worker:9001"
                )

    def test_enqueue_uses_generate_stream_without_master_enqueue(self):
        client = ModelRpcClient(
            addresses=["worker:9000"],
            client_config={},
            max_rpc_timeout_ms=0,
            role_type=RoleType.PDFUSION,
        )
        client._channel_pool = _FakeChannelPool()
        stub = _RoutingStub(generate_responses=[_make_response(finished=True)])
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(timeout_ms=1000),
            request_id=322,
            mm_inputs=[],
        )

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                return_value=(None, []),
            ) as start_span,
        ):
            responses = asyncio.run(self._run(client, input_py))

        self.assertEqual(len(responses), 1)
        self.assertEqual(len(stub.generate_calls), 1)
        self.assertEqual(stub.generate_calls[0][0].request_id, 322)
        self.assertEqual(stub.fetch_calls, [])
        start_span.assert_called_once_with(
            "rtp_llm.generate_stream_call", "worker:9000"
        )

    def test_stream_error_frame_preserves_typed_failure_without_unknown_log(self):
        client = ModelRpcClient(["worker:9000"], {}, 0, RoleType.PDFUSION)
        client._channel_pool = _FakeChannelPool()
        response = GenerateOutputsPB()
        response.error_info.error_code = ErrorCodePB.INVALID_PARAMS
        response.error_info.error_message = "invalid request from backend frame"
        stub = _RoutingStub(generate_responses=[response])
        input_py = self._make_generate_input(GenerateConfig(timeout_ms=1000))
        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                return_value=(None, []),
            ),
            patch("rtp_llm.cpp.model_rpc.model_rpc_client.trans_output") as convert,
            self.assertLogs(level="ERROR") as logs,
            self.assertRaises(FtRuntimeException) as caught,
        ):
            asyncio.run(self._run(client, input_py))
        self.assertEqual(caught.exception.exception_type, ExceptionType.INVALID_PARAMS)
        self.assertIn("invalid request from backend frame", caught.exception.message)
        self.assertTrue(stub.generate_iterator.cancelled)
        convert.assert_not_called()
        self.assertTrue(
            any("backend error: code=" in message for message in logs.output)
        )
        self.assertFalse(any("unknown error:" in message for message in logs.output))

    def test_prefill_only_fails_fast_when_backend_reports_generated_tokens(self):
        client = ModelRpcClient(
            addresses=["worker:9000"],
            client_config={},
            max_rpc_timeout_ms=0,
            role_type=RoleType.PDFUSION,
        )
        client._channel_pool = _FakeChannelPool()
        stub = _RoutingStub(generate_responses=[_make_response(output_len=1)])
        input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0))

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            self.assertLogs(
                "rtp_llm.cpp.model_rpc.model_rpc_client", level="ERROR"
            ) as logs,
            self.assertRaises(FtRuntimeException) as context,
        ):
            asyncio.run(self._run(client, input_py))

        self.assertEqual(
            context.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION
        )
        self.assertIn("output_len=1", context.exception.message)
        self.assertIn("may not support", context.exception.message)
        self.assertIn(
            "prefill-only response contract violation",
            "\n".join(logs.output),
        )
        log_text = "\n".join(logs.output)
        self.assertIn("output_len=1", log_text)
        self.assertIn("request_id=1", log_text)
        self.assertIn("aux_info[0]", log_text)
        self.assertTrue(stub.generate_iterator.cancelled)

    def test_prefill_only_does_not_reject_missing_first_packet_aux_info(self):
        client = ModelRpcClient(
            addresses=["worker:9000"],
            client_config={},
            max_rpc_timeout_ms=0,
            role_type=RoleType.PDFUSION,
        )
        client._channel_pool = _FakeChannelPool()
        stub = _RoutingStub(
            generate_responses=[
                _make_response(finished=False),
                _make_response(finished=True, output_len=0),
            ]
        )
        input_py = self._make_generate_input(GenerateConfig(max_new_tokens=0))

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        ):
            responses = asyncio.run(self._run(client, input_py))

        self.assertEqual(len(responses), 2)
        self.assertFalse(stub.generate_iterator.cancelled)

    def test_prefill_only_accepts_missing_stream_aux_info_when_disabled(self):
        client = self._make_batch_client()
        stub = _RoutingStub(
            generate_responses=[
                _make_response(finished=False),
                _make_response(finished=True),
            ]
        )
        input_py = self._make_generate_input(
            GenerateConfig(max_new_tokens=0, aux_info=False)
        )

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        ):
            responses = asyncio.run(self._run(client, input_py))

        self.assertEqual(len(responses), 2)
        self.assertEqual([response.finished for response in responses], [False, True])
        self.assertTrue(all(response.aux_info is None for response in responses))
        self.assertFalse(stub.generate_iterator.cancelled)

    def test_prefill_only_fails_when_stream_never_exposes_aux_info(self):
        client = ModelRpcClient(
            addresses=["worker:9000"],
            client_config={},
            max_rpc_timeout_ms=0,
            role_type=RoleType.PDFUSION,
        )
        client._channel_pool = _FakeChannelPool()
        stub = _RoutingStub(generate_responses=[_make_response(finished=True)])
        input_py = self._make_generate_input(
            GenerateConfig(max_new_tokens=0, aux_info=True)
        )

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=stub,
            ),
            self.assertLogs(
                "rtp_llm.cpp.model_rpc.model_rpc_client", level="ERROR"
            ) as logs,
            self.assertRaises(FtRuntimeException) as context,
        ):
            asyncio.run(self._run(client, input_py))

        self.assertEqual(
            context.exception.exception_type, ExceptionType.EXECUTION_EXCEPTION
        )
        self.assertIn("completed without aux_info", context.exception.message)
        self.assertIn("capability cannot be verified", context.exception.message)
        self.assertIn(
            "prefill-only capability verification failed",
            "\n".join(logs.output),
        )
        log_text = "\n".join(logs.output)
        self.assertIn("completed without aux_info", log_text)
        self.assertIn("request_id=1", log_text)
        self.assertFalse(stub.generate_iterator.cancelled)

    def test_enqueue_cancels_decode_stream_on_early_close(self):
        async def run_and_close():
            gen = client.enqueue(input_py)
            first = await gen.__anext__()
            await gen.aclose()
            return first

        client = ModelRpcClient(
            addresses=["worker:9000"],
            client_config={},
            max_rpc_timeout_ms=0,
            role_type=RoleType.DECODE,
        )
        client._channel_pool = _FakeChannelPool()
        stub = _RoutingStub(
            generate_responses=[
                _make_response(finished=False),
                _make_response(finished=True),
            ]
        )
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(
                timeout_ms=1000,
                role_addrs=[_decode_role_addr("decode-worker", 9001)],
            ),
            request_id=323,
            mm_inputs=[],
            enqueued_by_master=True,
        )

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        ):
            asyncio.run(run_and_close())

        self.assertTrue(stub.generate_iterator.cancelled)

    def test_enqueue_does_not_cancel_after_finished_response_is_seen(self):
        async def run_and_close_after_finished():
            gen = client.enqueue(input_py)
            first = await gen.__anext__()
            self.assertTrue(first.generate_outputs[0].finished)
            await gen.aclose()

        client = ModelRpcClient(
            addresses=["worker:9000"],
            client_config={},
            max_rpc_timeout_ms=0,
            role_type=RoleType.DECODE,
        )
        client._channel_pool = _FakeChannelPool()
        stub = _RoutingStub(generate_responses=[_make_response(finished=True)])
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(
                timeout_ms=1000,
                role_addrs=[_decode_role_addr("decode-worker", 9001)],
            ),
            request_id=324,
            mm_inputs=[],
            enqueued_by_master=True,
        )

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        ):
            asyncio.run(run_and_close_after_finished())

        self.assertFalse(stub.generate_iterator.cancelled)

    def test_logits_index_serialization_preserves_presence_and_value(self):
        for logits_index in (None, 0, 2):
            with self.subTest(logits_index=logits_index):
                input = GenerateInput(
                    token_ids=torch.tensor([1, 2]),
                    generate_config=GenerateConfig(
                        return_logits=True, logits_index=logits_index
                    ),
                    request_id=123,
                    mm_inputs=[],
                )
                request = GenerateInputPB.FromString(
                    trans_input(input).SerializeToString()
                )
                config = request.generate_config
                self.assertEqual(
                    config.HasField("logits_index"), logits_index is not None
                )
                if logits_index is not None:
                    self.assertEqual(config.logits_index.value, logits_index)

    def test_frontend_incomplete_route_never_falls_back_to_local_rpc(self):
        cases = (
            (RoleType.FRONTEND, []),
            (RoleType.FRONTEND, [_prefill_role_addr("prefill", 9001)]),
            (RoleType.PDFUSION, [_prefill_role_addr("prefill", 9001)]),
        )
        for role, role_addrs in cases:
            with self.subTest(role=role, role_addrs=role_addrs):
                client = ModelRpcClient(["local:9000"], {}, role_type=role)
                input_py = GenerateInput(
                    token_ids=torch.tensor([1, 2]),
                    generate_config=GenerateConfig(role_addrs=role_addrs),
                    request_id=326,
                    mm_inputs=[],
                )
                with self.assertRaises(FtRuntimeException) as caught:
                    client._select_address_and_response_role_addrs(input_py)
                self.assertEqual(
                    caught.exception.exception_type, ExceptionType.ROUTE_ERROR
                )
                self.assertIn("request_id=326", caught.exception.message)
                self.assertIn("DECODE or PDFUSION", caught.exception.message)

    def test_streaming_frontend_incomplete_route_is_rejected(self):
        client = ModelRpcClient(["local:9000"], {}, role_type=RoleType.FRONTEND)
        request = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(
                role_addrs=[_prefill_role_addr("prefill", 9001)]
            ),
            request_id=328,
            mm_inputs=[],
        )

        async def consume():
            async for _ in client.enqueue(request):
                self.fail("incomplete routing must not produce an output")

        with self.assertRaises(FtRuntimeException) as caught:
            asyncio.run(consume())
        self.assertEqual(caught.exception.exception_type, ExceptionType.ROUTE_ERROR)

    def test_pdfusion_without_explicit_route_keeps_local_execution(self):
        client = ModelRpcClient(["fusion:9000"], {}, role_type=RoleType.PDFUSION)
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(),
            request_id=327,
            mm_inputs=[],
        )
        addresses, target, response_roles = (
            client._select_address_and_response_role_addrs(input_py)
        )
        self.assertEqual(addresses, ["fusion:9000"])
        self.assertEqual(target, "fusion:9000")
        self.assertIsNone(response_roles)

    def test_local_prefill_response_attributes_actual_rpc_target(self):
        client = ModelRpcClient(["local:9000"], {}, role_type=RoleType.PREFILL)
        vit = RoleAddr(role=RoleType.VIT, ip="vit", http_port=8000, grpc_port=8001)
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(
                role_addrs=[vit, _prefill_role_addr("unused-prefill", 9001)]
            ),
            request_id=1,
            mm_inputs=[],
        )

        _, target, roles = client._select_address_and_response_role_addrs(input_py)

        self.assertEqual(target, "local:9000")
        self.assertEqual(
            roles,
            [
                vit,
                RoleAddr(
                    role=RoleType.PREFILL, ip="local", http_port=8999, grpc_port=9000
                ),
            ],
        )

    def test_pd_route_ignores_prefill_and_targets_decode_without_mode_flag(self):
        client = ModelRpcClient(["local:9000"], {})
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(
                role_addrs=[
                    _prefill_role_addr("prefill", 9001),
                    _decode_role_addr("decode", 9002),
                ]
            ),
            request_id=1,
            mm_inputs=[],
        )
        self.assertEqual(client._get_explicit_target_address(input_py), "decode:9002")
        self.assertEqual(
            client._build_response_role_addrs(input_py, "decode:9002"),
            input_py.generate_config.role_addrs,
        )

    def test_explicit_decode_response_preserves_vit_and_prefill_route(self):
        client = ModelRpcClient(["local:9000"], {}, role_type=RoleType.FRONTEND)
        roles = [
            RoleAddr(role=RoleType.VIT, ip="vit", http_port=8000, grpc_port=8001),
            _prefill_role_addr("prefill", 9001),
            _decode_role_addr("decode", 9002),
        ]
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(role_addrs=roles),
            request_id=1,
            mm_inputs=[],
        )
        self.assertEqual(client._get_explicit_target_address(input_py), "decode:9002")
        actual = client._build_response_role_addrs(input_py, "decode:9002")
        self.assertEqual(actual, input_py.generate_config.role_addrs)
        self.assertEqual(
            [addr.role for addr in actual],
            [RoleType.VIT, RoleType.PREFILL, RoleType.DECODE],
        )
        self.assertEqual(actual[0].http_port, 8000)

    def test_pdfusion_route_does_not_fabricate_decode_response_address(self):
        client = ModelRpcClient(["local:9000"], {}, role_type=RoleType.DECODE)
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(
                role_addrs=[
                    RoleAddr(
                        role=RoleType.PDFUSION,
                        ip="fusion",
                        http_port=9000,
                        grpc_port=9001,
                    )
                ]
            ),
            request_id=1,
            mm_inputs=[],
        )
        self.assertEqual(client._get_explicit_target_address(input_py), "fusion:9001")
        self.assertIsNone(client._build_response_role_addrs(input_py, "fusion:9001"))

    def test_batch_accepts_explicit_decode_route_on_frontend(self):
        client = ModelRpcClient(["local:9000"], {}, role_type=RoleType.FRONTEND)
        client._channel_pool = _FakeChannelPool()
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(
                role_addrs=[_decode_role_addr("decode", 9002)]
            ),
            request_id=1,
            mm_inputs=[],
        )
        second_input = GenerateInput(
            token_ids=torch.tensor([3, 4]),
            generate_config=GenerateConfig(
                role_addrs=[_decode_role_addr("decode", 9002)]
            ),
            request_id=2,
            mm_inputs=[],
        )
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=FakeBatchStub(),
        ):
            self.assertEqual(
                len(asyncio.run(client.batch_enqueue([input_py, second_input]))), 2
            )
        self.assertEqual(client._channel_pool.targets, ["decode:9002"])

    def test_batch_without_explicit_route_uses_local_pdfusion(self):
        client = ModelRpcClient(["fusion:9000"], {}, role_type=RoleType.PDFUSION)
        client._channel_pool = _FakeChannelPool()
        input_py = self._make_generate_input(GenerateConfig())
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=FakeBatchStub(),
        ):
            outputs = asyncio.run(client.batch_enqueue([input_py]))
        self.assertEqual(len(outputs), 1)
        self.assertEqual(client._channel_pool.targets, ["fusion:9000"])

    def test_pdfusion_rejects_prefill_only_route_in_later_batch_item(self):
        client = ModelRpcClient(["fusion:9000"], {}, role_type=RoleType.PDFUSION)
        client._channel_pool = _FakeChannelPool()
        first = self._make_generate_input(GenerateConfig())
        second = self._make_generate_input(
            GenerateConfig(role_addrs=[_prefill_role_addr("prefill", 9001)])
        )

        with self.assertRaises(FtRuntimeException) as caught:
            asyncio.run(client.batch_enqueue([first, second]))

        self.assertEqual(
            caught.exception.exception_type, ExceptionType.UNSUPPORTED_OPERATION
        )
        self.assertEqual(client._channel_pool.targets, [])

    def test_pd_batch_enqueue_preserves_master_admission(self):
        client = ModelRpcClient(["127.0.0.1:10101"], {}, 0, RoleType.DECODE)
        input_obj = GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(),
            request_id=1,
            mm_inputs=[],
            enqueued_by_master=True,
        )

        async def channel(_):
            return object()

        class CaptureStub(FakeBatchStub):
            async def BatchGenerateCall(self, request, timeout=None):
                self.request = request
                return await super().BatchGenerateCall(request, timeout)

        client._channel_pool.get = channel
        stub = CaptureStub()
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub
        ):
            self.assertEqual(len(asyncio.run(client.batch_enqueue([input_obj]))), 1)
        self.assertTrue(stub.request.inputs[0].enqueued_by_master)

    def test_batch_rejects_wrong_result_count(self):
        client = ModelRpcClient(["127.0.0.1:10101"], {}, 5000, RoleType.PDFUSION)

        async def fake_get(_):
            return object()

        class ShortBatchStub:
            async def BatchGenerateCall(self, request, timeout=None):
                return BatchGenerateOutputsPB()

        client._channel_pool.get = fake_get
        input_obj = GenerateInput(
            token_ids=torch.tensor([1]),
            generate_config=GenerateConfig(),
            request_id=1,
            mm_inputs=[],
        )
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=ShortBatchStub(),
        ):
            with self.assertRaisesRegex(
                FtRuntimeException,
                "batch RPC returned an invalid result cardinality: received 0 results for 1 requests",
            ):
                asyncio.run(client.batch_enqueue([input_obj]))

    def test_batch_rpc_error_does_not_expose_target_address(self):
        target = "private-worker:10101"
        details = ErrorDetailsPB(
            error_code=ExceptionType.MM_PROCESS_ERROR.value,
            error_message="original backend failure",
        )
        for role_type in (RoleType.PDFUSION, RoleType.VIT):
            for metadata in (
                None,
                (("grpc-status-details-bin", details.SerializeToString()),),
            ):
                with self.subTest(role_type=role_type, structured=bool(metadata)):
                    client = ModelRpcClient([target], {}, 5000, role_type)

                    async def fake_get(_):
                        return object()

                    class Failure(grpc.RpcError):
                        def trailing_metadata(self):
                            return metadata

                        def code(self):
                            return grpc.StatusCode.DEADLINE_EXCEEDED

                        def details(self):
                            return "RPC deadline exceeded"

                    class FailedBatchStub:
                        async def BatchGenerateCall(self, request, timeout=None):
                            raise Failure()

                    client._channel_pool.get = fake_get
                    input_obj = GenerateInput(
                        token_ids=torch.tensor([1]),
                        generate_config=GenerateConfig(),
                        request_id=1,
                        mm_inputs=[],
                    )
                    with (
                        patch(
                            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                            return_value=FailedBatchStub(),
                        ),
                        self.assertRaises(FtRuntimeException) as caught,
                    ):
                        asyncio.run(client.batch_enqueue([input_obj]))
                    self.assertNotIn(target, caught.exception.message)
                    self.assertIn("batch_size=1", caught.exception.message)
                    self.assertEqual(
                        caught.exception.exception_type,
                        (
                            ExceptionType.MM_PROCESS_ERROR
                            if metadata
                            else ExceptionType.GENERATE_TIMEOUT
                        ),
                    )
                    if metadata:
                        self.assertIn(details.error_message, caught.exception.message)

    def test_grpc_address_errors_include_the_original_address(self):
        for address in (
            "host:",
            "host:abc",
            "[::1]:",
            "[::1]:abc",
            "host:0",
            "host:65536",
        ):
            with self.subTest(address=address):
                with self.assertRaises(ValueError) as caught:
                    _split_host_port(address)
                self.assertEqual(
                    str(caught.exception), f"invalid grpc address: {address}"
                )
        self.assertEqual(_split_host_port("host:9000"), ("host", 9000))
        self.assertEqual(_split_host_port("[::1]:9000"), ("::1", 9000))

    def test_invalid_explicit_batch_route_returns_typed_error_without_address(self):
        client = ModelRpcClient(["127.0.0.1:10101"], {}, 0, RoleType.DECODE)
        config = GenerateConfig()
        config.role_addrs = [
            SimpleNamespace(
                role=RoleType.DECODE,
                ip="private-worker",
                http_port=9002,
                grpc_port=65536,
            )
        ]
        input_obj = GenerateInput(
            token_ids=torch.tensor([1]),
            generate_config=config,
            request_id=19,
            mm_inputs=[],
        )
        with self.assertRaises(FtRuntimeException) as caught:
            asyncio.run(client.batch_enqueue([input_obj]))
        self.assertEqual(caught.exception.exception_type, ExceptionType.INVALID_PARAMS)
        self.assertIn("request_id=19", caught.exception.message)
        self.assertNotIn("private-worker", caught.exception.message)
        self.assertNotIn("65536", caught.exception.message)

    def test_explicit_decode_role_addr_formats_raw_ipv6_target(self):
        client = ModelRpcClient(["10.0.0.10:10101"], {}, 0, RoleType.DECODE)
        config = GenerateConfig(aux_info=True)
        config.role_addrs = [
            SimpleNamespace(
                role=RoleType.DECODE,
                ip="fe80::1",
                http_port=9002,
                grpc_port=9003,
            ),
        ]
        input_obj = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=config,
            request_id=1,
            mm_inputs=[],
        )

        self.assertEqual(
            client._get_explicit_target_address(input_obj),
            "[fe80::1]:9003",
        )

    def test_pd_response_role_addr_splits_bracket_ipv6_target(self):
        client = ModelRpcClient(["[fe80::1]:9003"], {}, 0, RoleType.DECODE)
        input_obj = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(aux_info=True),
            request_id=1,
            mm_inputs=[],
        )

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RoleAddr",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ):
            response_role_addrs = client._build_response_role_addrs(
                input_obj, "[fe80::1]:9003"
            )

        self.assertEqual(len(response_role_addrs), 1)
        self.assertEqual(response_role_addrs[0].role, RoleType.DECODE)
        self.assertEqual(response_role_addrs[0].ip, "fe80::1")
        self.assertEqual(response_role_addrs[0].http_port, 9002)
        self.assertEqual(response_role_addrs[0].grpc_port, 9003)

    def test_enqueue_fallback_decode_role_addr_uses_selected_target_address(self):
        client = ModelRpcClient(
            ["10.0.0.10:10101", "10.0.0.11:10111"],
            {},
            0,
            RoleType.DECODE,
        )

        async def fake_get(_):
            return object()

        client._channel_pool.get = fake_get

        response = GenerateOutputsPB()
        output_pb = response.flatten_output
        output_pb.output_ids.data_type = TensorPB.DataType.INT32
        output_pb.output_ids.shape.extend([1, 1])
        output_pb.output_ids.int32_data = struct.pack("<i", 0)
        aux_info = output_pb.aux_info.add()
        aux_info.iter_count = 1
        aux_info.output_len = 1
        output_pb.finished.extend([True])

        class _SingleResponseIterator:
            def __init__(self, response_pb):
                self._response_pb = response_pb
                self._done = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._done:
                    raise StopAsyncIteration
                self._done = True
                return self._response_pb

            def cancel(self):
                return None

        fake_stub = SimpleNamespace(
            GenerateStreamCall=lambda *_args, **_kwargs: _SingleResponseIterator(
                response
            )
        )

        config = GenerateConfig(aux_info=True)
        config.role_addrs = [
            SimpleNamespace(
                role=RoleType.VIT,
                ip="10.0.0.3",
                http_port=4000,
                grpc_port=4001,
            ),
            SimpleNamespace(
                role=RoleType.PREFILL,
                ip="10.0.0.2",
                http_port=3000,
                grpc_port=3001,
            ),
        ]
        input_obj = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=config,
            request_id=1,
            mm_inputs=[],
        )

        async def _collect_output():
            async for output in client.enqueue(input_obj):
                return output
            return None

        with (
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
                return_value=fake_stub,
            ),
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RoleAddr",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
        ):
            result = asyncio.run(_collect_output())

        self.assertIsNotNone(result)
        decode_role_addr = next(
            role_addr
            for role_addr in result.generate_outputs[0].aux_info.role_addrs
            if role_addr.role == RoleType.DECODE
        )
        self.assertEqual(decode_role_addr.ip, "10.0.0.11")
        self.assertEqual(decode_role_addr.grpc_port, 10111)
        self.assertEqual(decode_role_addr.http_port, 10110)
        response_roles = result.generate_outputs[0].aux_info.role_addrs
        self.assertEqual(
            [addr.role for addr in response_roles],
            [RoleType.VIT, RoleType.PREFILL, RoleType.DECODE],
        )
        self.assertEqual(response_roles[0].ip, "10.0.0.3")
        self.assertEqual(response_roles[0].http_port, 4000)
        self.assertEqual(response_roles[1].ip, "10.0.0.2")
        self.assertEqual(len(input_obj.generate_config.role_addrs), 2)

    def test_handle_grpc_error_maps_resource_exhausted_to_malloc_error(self):
        # Regression: prefill's LACK MEM surfaces to decode as a grpc
        # RESOURCE_EXHAUSTED status. Without an explicit case in the fallback
        # branch, _handle_grpc_error collapses it to UNKNOWN_ERROR (514), and
        # frontend_server reports "514_UNKNOWN_ERROR" instead of
        # "602_MALLOC_ERROR" on the error_qps metric.
        class _FakeRpcError(grpc.RpcError):
            def code(self):
                return grpc.StatusCode.RESOURCE_EXHAUSTED

            def details(self):
                return "LACK MEM"

            def trailing_metadata(self):
                return ()

        client = ModelRpcClient(["127.0.0.1:10101"], {}, 0, RoleType.PDFUSION)
        with self.assertRaises(FtRuntimeException) as cm:
            client._handle_grpc_error(_FakeRpcError(), "test-request")
        self.assertEqual(cm.exception.exception_type, ExceptionType.MALLOC_ERROR)
        self.assertIn("LACK MEM", cm.exception.message)
        self.assertIn("RESOURCE_EXHAUSTED", cm.exception.message)

    def test_trans_input_serializes_unique_key(self):
        input_py = GenerateInput(
            token_ids=torch.tensor([1, 2, 3]),
            generate_config=GenerateConfig(unique_key="decode-batch-unique-key"),
            request_id=7,
            mm_inputs=[],
        )

        input_pb = trans_input(input_py)

        self.assertEqual(input_pb.generate_config.unique_key, "decode-batch-unique-key")


class _MetadataCaptureServicer(model_rpc_service_pb2_grpc.RpcServiceServicer):
    def __init__(self):
        self.metadata = None
        self.metadata_ready = asyncio.Event()

    @staticmethod
    def _response():
        outputs = GenerateOutputsPB()
        output = outputs.flatten_output
        output.output_ids.data_type = TensorPB.DataType.INT32
        output.output_ids.shape.extend([1, 1])
        output.output_ids.int32_data = struct.pack("<i", 7)
        output.finished.extend([True])
        aux_info = output.aux_info.add()
        aux_info.input_len = 3
        aux_info.output_len = 1
        return outputs

    async def GenerateStreamCall(self, request, context):
        self.method = "GenerateStreamCall"
        self.metadata = {item.key: item.value for item in context.invocation_metadata()}
        self.metadata_ready.set()
        yield self._response()

    async def FetchResponse(self, request, context):
        self.method = "FetchResponse"
        self.metadata = {item.key: item.value for item in context.invocation_metadata()}
        self.metadata_ready.set()
        yield self._response()


class _DelayedTerminalServicer(model_rpc_service_pb2_grpc.RpcServiceServicer):
    def __init__(self, terminal_delay):
        self.terminal_delay = terminal_delay
        self.terminal_released = asyncio.Event()

    async def GenerateStreamCall(self, request, context):
        outputs = GenerateOutputsPB()
        output = outputs.flatten_output
        output.output_ids.data_type = TensorPB.DataType.INT32
        output.output_ids.shape.extend([1, 1])
        output.output_ids.int32_data = struct.pack("<i", 7)
        output.finished.extend([True])
        aux_info = output.aux_info.add()
        aux_info.input_len = 3
        aux_info.output_len = 1
        yield outputs
        await asyncio.sleep(self.terminal_delay)
        self.terminal_released.set()


class _RealChannelPool:
    def __init__(self, channel):
        self.channel = channel

    async def get(self, _target_address):
        return self.channel


class _ControlledTerminalServicer(model_rpc_service_pb2_grpc.RpcServiceServicer):
    def __init__(self, finished, status):
        self.finished = finished
        self.status = status
        self.release = asyncio.Event()

    async def GenerateStreamCall(self, request, context):
        response = _MetadataCaptureServicer._response()
        response.flatten_output.finished[0] = self.finished
        yield response
        await self.release.wait()
        if self.status != StatusCode.OK:
            await context.abort(self.status, "injected terminal RPC error")


class _BatchMetadataServicer(model_rpc_service_pb2_grpc.RpcServiceServicer):
    def __init__(self, mode):
        self.mode = mode
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def BatchGenerateCall(self, request, context):
        self.request = request
        self.metadata = dict(context.invocation_metadata())
        self.started.set()
        try:
            if self.mode in ("cancel", "timeout"):
                await asyncio.Event().wait()
            if self.mode == "rpc_error":
                await context.abort(
                    StatusCode.UNAVAILABLE, "injected batch transport error"
                )
            response = BatchGenerateOutputsPB()
            for i, inp in enumerate(request.inputs):
                result = response.results.add()
                if self.mode in ("business_error", "business_code_only") and i == 1:
                    result.error_info.error_code = ErrorCodePB.UNKNOWN_ERROR
                    if self.mode == "business_error":
                        result.error_info.error_message = "injected item failure"
                else:
                    result.final_output.CopyFrom(_MetadataCaptureServicer._response())
                    result.final_output.flatten_output.output_ids.int32_data = (
                        struct.pack("<i", inp.request_id)
                    )
            return response
        finally:
            self.closed.set()


class BatchTraceRpcTest(TestCase):
    def _check_batch(self, mode="ok", enabled=True):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        tracing.reset_telemetry_for_test()
        self.addCleanup(tracing.reset_telemetry_for_test)
        exporter = InMemorySpanExporter()
        if enabled:
            self.assertTrue(
                tracing.init_telemetry_for_test(exporter, role="test", tp_rank=0)
            )

        async def run():
            server = grpc.aio.server()
            servicer = _BatchMetadataServicer(mode)
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            client = ModelRpcClient([f"127.0.0.1:{port}"], {}, 1000)
            client._channel_pool = _RealChannelPool(channel)
            root = tracing.start_server_span(
                "POST /batch_infer",
                {
                    "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
                    "tracestate": "vendor=batch",
                    "x-request-id": "upstream-batch",
                },
            )
            if root is not None:
                root.begin_batch("upstream-batch")
            inputs = [
                GenerateInput(
                    token_ids=torch.tensor([1, 2, 3]),
                    request_id=801 + i,
                    mm_inputs=[],
                    generate_config=GenerateConfig(
                        max_new_tokens=2 + i,
                        timeout_ms=50 if mode == "timeout" else 1000 + i * 500,
                    ),
                )
                for i in range(3)
            ]
            conversions = []

            def convert(inp, output_pb, state, response_role_addrs=None):
                conversions.append(inp.request_id)
                if mode == "conversion_error" and inp.request_id == 802:
                    raise ValueError("injected conversion failure")
                return trans_output(
                    inp, output_pb, state, response_role_addrs=response_role_addrs
                )

            try:
                with patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output",
                    side_effect=convert,
                ):
                    task = asyncio.create_task(client.batch_enqueue(inputs))
                    await asyncio.wait_for(servicer.started.wait(), 5)
                    if mode == "cancel":
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                    elif mode in ("business_error", "business_code_only"):
                        outputs = await task
                        self.assertEqual(len(outputs), 3)
                        self.assertEqual(
                            outputs[0].generate_outputs[0].output_ids.item(), 801
                        )
                        self.assertIsInstance(outputs[1], FtRuntimeException)
                        self.assertEqual(
                            outputs[2].generate_outputs[0].output_ids.item(), 803
                        )
                        self.observed_error = (type(outputs[1]), str(outputs[1]))
                    elif mode != "ok":
                        expected = (
                            ValueError
                            if mode == "conversion_error"
                            else FtRuntimeException
                        )
                        with self.assertRaises(expected) as caught:
                            await task
                        self.observed_error = (
                            type(caught.exception),
                            str(caught.exception),
                        )
                    else:
                        outputs = await task
                        self.assertEqual(
                            [o.generate_outputs[0].output_ids.item() for o in outputs],
                            [801, 802, 803],
                        )
                if mode in ("business_error", "business_code_only"):
                    self.assertEqual(conversions, [801, 803])
                elif mode == "conversion_error":
                    self.assertEqual(conversions, [801, 802])
                elif mode == "ok":
                    self.assertEqual(conversions, [801, 802, 803])
                # A conversion exception still stops the batch before the last item.

                self.assertEqual(
                    [i.generate_config.max_new_tokens for i in servicer.request.inputs],
                    [2, 3, 4],
                )
                self.assertEqual(
                    [i.request_id for i in servicer.request.inputs], [801, 802, 803]
                )
                expected_timeouts = (
                    [50, 50, 50] if mode == "timeout" else [1000, 1500, 2000]
                )
                self.assertEqual(
                    [inp.generate_config.timeout_ms for inp in inputs],
                    expected_timeouts,
                )
                self.assertEqual(
                    [inp.generate_config.timeout_ms for inp in servicer.request.inputs],
                    expected_timeouts,
                )
                if mode in ("cancel", "timeout"):
                    await asyncio.wait_for(servicer.closed.wait(), 5)
            finally:
                if root is not None:
                    root.finish()
                await channel.close()
                await server.stop(None)
            return servicer

        servicer = asyncio.run(run())
        self.assertTrue(tracing.shutdown_telemetry())
        spans = exporter.get_finished_spans()
        if not enabled:
            self.assertEqual(len(spans), 0)
            self.assertNotIn("traceparent", servicer.metadata)
            self.assertNotIn("x-rtp-llm-batch-request-id", servicer.metadata)
            self.assertNotIn("x-rtp-llm-external-request-id", servicer.metadata)
            self.assertFalse(
                servicer.request.inputs[0].request_info.HasField("trace_context")
            )
            return
        self.assertEqual(len(spans), 5)
        root = next(s for s in spans if s.name == "POST /batch_infer")
        rpc = next(s for s in spans if s.name == "rtp_llm.batch_generate_call")
        items = sorted(
            (s for s in spans if s.name == "rtp_llm.batch_request"),
            key=lambda s: s.attributes["rtp_llm.batch.index"],
        )
        self.assertEqual(root.parent.span_id, int("2222222222222222", 16))
        self.assertEqual(rpc.parent.span_id, root.context.span_id)
        batch_id = root.attributes["request_id"]
        self.assertRegex(batch_id, r"^batch-[0-9a-f]{32}$")
        self.assertEqual(rpc.attributes["request_id"], batch_id)
        self.assertEqual(servicer.metadata["x-rtp-llm-batch-request-id"], batch_id)
        self.assertEqual(
            servicer.metadata["x-rtp-llm-external-request-id"], "upstream-batch"
        )
        self.assertFalse(any(k.startswith("gen_ai.usage.") for k in rpc.attributes))
        self.assertEqual(
            servicer.metadata["traceparent"].split("-")[2],
            format(rpc.context.span_id, "016x"),
        )
        for i, span in enumerate(items):
            self.assertEqual(span.parent.span_id, root.context.span_id)
            self.assertEqual(span.attributes["request_id"], str(801 + i))
            self.assertNotEqual(span.attributes["request_id"], batch_id)
            self.assertEqual(
                span.attributes["rtp_llm.external_request_id"], "upstream-batch"
            )
            self.assertNotIn("rtp_llm.request_id", span.attributes)
            # Wire ErrorCodePB values are not the internal ErrorCode identity.
            self.assertNotIn("rtp_llm.error.code", span.attributes)
            carrier = servicer.request.inputs[i].request_info.trace_context
            self.assertEqual(
                carrier.traceparent.split("-")[2], format(span.context.span_id, "016x")
            )
            self.assertEqual(carrier.tracestate, "vendor=batch")
            expected_error = mode in ("rpc_error", "cancel", "timeout") or (
                mode in ("business_error", "business_code_only", "conversion_error")
                and i == 1
            )
            self.assertEqual(
                span.status.status_code.name, "ERROR" if expected_error else "OK"
            )
            if expected_error:
                self.assertNotIn("routing", span.status.description.lower())
            if not expected_error and mode not in ("cancel", "timeout", "rpc_error"):
                self.assertEqual(span.attributes.get("gen_ai.usage.input_tokens"), 3)
                self.assertEqual(span.attributes.get("gen_ai.usage.output_tokens"), 1)
        self.assertNotEqual(items[0].context.span_id, items[1].context.span_id)
        expected_rpc = {
            "rpc_error": "UNAVAILABLE",
            "timeout": "DEADLINE_EXCEEDED",
            "cancel": "CANCELLED",
        }.get(mode, "OK")
        self.assertEqual(rpc.attributes.get("rpc.response.status_code"), expected_rpc)

    def test_batch_trace_parents_order_configuration_and_disabled_parity(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self._check_batch(enabled=enabled)

    def test_batch_business_error_belongs_to_failed_item_with_rpc_ok(self):
        for mode in ("business_error", "business_code_only", "conversion_error"):
            errors = []
            for enabled in (False, True):
                with self.subTest(mode=mode, enabled=enabled):
                    self._check_batch(mode, enabled=enabled)
                    errors.append(self.observed_error)
            self.assertEqual(errors[0], errors[1])

    def test_batch_transport_error_cancel_and_deadline_finish_all_items(self):
        for mode in ("rpc_error", "cancel", "timeout"):
            with self.subTest(mode=mode):
                self._check_batch(mode)


class BatchTraceCleanupTest(TestCase):
    def test_cancel_does_not_wait_for_pending_rpc_status(self):
        async def run(enabled, done):
            span = _FakeClientSpan() if enabled else None
            item = _FakeClientSpan() if enabled else None

            class CancelledCall:
                def __await__(self):
                    async def cancelled():
                        raise asyncio.CancelledError()

                    return cancelled().__await__()

                def done(self):
                    return done

                code = AsyncMock(return_value=StatusCode.CANCELLED)

            call = CancelledCall()
            client = ModelRpcClient(["test:123"], {}, 1000)
            client._channel_pool = _FakeChannelPool()
            with (
                patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                    return_value=(span, []),
                ),
                patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client.start_batch_item_span",
                    return_value=(item, []),
                ),
                patch("rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub") as stub,
                patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client._wait_for_rpc_termination",
                    new_callable=AsyncMock,
                ) as wait,
                patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client._finish_batch_item_spans",
                    wraps=importlib.import_module(
                        "rtp_llm.cpp.model_rpc.model_rpc_client"
                    )._finish_batch_item_spans,
                ) as finish,
            ):
                stub.return_value.BatchGenerateCall.return_value = call
                inp = GenerateInput(
                    token_ids=torch.tensor([1, 2]),
                    request_id=1,
                    mm_inputs=[],
                    generate_config=GenerateConfig(),
                )
                with self.assertRaises(asyncio.CancelledError):
                    await client.batch_generate([inp])
                wait.assert_not_called()
                self.assertEqual(call.code.await_count, int(enabled and done))
                self.assertEqual(finish.call_count, int(enabled))
                if enabled:
                    self.assertEqual(
                        span.attributes.get("rpc.response.status_code"),
                        "CANCELLED" if done else None,
                    )
                    for handle in (span, item):
                        self.assertEqual(handle.error_type, "Cancelled")
                        self.assertEqual(handle.finish_calls, 1)
                        self.assertEqual(handle.end_count, 1)

        for enabled in (False, True):
            for done in (False, True):
                with self.subTest(enabled=enabled, done=done):
                    asyncio.run(run(enabled, done))

    def test_trace_extraction_failure_finishes_others_without_replacing_error(self):
        from rtp_llm.cpp.model_rpc.model_rpc_client import _finish_batch_item_spans

        spans = [_FakeClientSpan() for _ in range(3)]
        response = BatchGenerateOutputsPB()
        response.results.add().error_info.error_code = ErrorCodePB.UNKNOWN_ERROR
        for _ in range(2):
            response.results.add().final_output.CopyFrom(
                _MetadataCaptureServicer._response()
            )
        inputs = [
            GenerateInput(
                token_ids=torch.tensor([1, 2]),
                request_id=i,
                mm_inputs=[],
                generate_config=GenerateConfig(),
            )
            for i in range(3)
        ]
        with patch.object(
            spans[1], "set_attribute", side_effect=ValueError("export failure")
        ) as set_attribute:
            _finish_batch_item_spans(
                spans, inputs, response, ValueError("business failure"), None
            )
            set_attribute.assert_called()
        for span in spans:
            self.assertEqual(span.finish_calls, 1)
            self.assertEqual(span.end_count, 1)
        self.assertEqual(spans[0].error_type, "BusinessError")
        self.assertEqual(spans[1].status, "OK")
        self.assertEqual(spans[2].status, "OK")


class ModelRpcClientGrpcMetadataTest(TestCase):
    def _check_master_enqueued_teardown(
        self, status, *, finished=True, close_at_frame=False, trace_enabled=True
    ):
        async def run():
            server = grpc.aio.server()
            servicer = _ControlledTerminalServicer(finished, status)
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            client = ModelRpcClient([], {}, max_rpc_timeout_ms=5000)
            client._channel_pool = _RealChannelPool(channel)
            spans = [_FakeClientSpan(), _FakeClientSpan()]
            received = [asyncio.Event(), asyncio.Event()]
            calls = []
            real_stub = model_rpc_service_pb2_grpc.RpcServiceStub(channel)

            def fetch(request, **kwargs):
                call = real_stub.GenerateStreamCall(request, **kwargs)
                calls.append(call)
                return call

            async def consume(index):
                gen = client.enqueue(
                    GenerateInput(
                        token_ids=torch.tensor([1, 2, 3]),
                        generate_config=GenerateConfig(
                            timeout_ms=5000,
                            role_addrs=[_decode_role_addr("127.0.0.1", port)],
                        ),
                        request_id=960 + index,
                        mm_inputs=[],
                        enqueued_by_master=True,
                    )
                )
                try:
                    response = await gen.__anext__()
                    self.assertEqual(response.generate_outputs[0].finished, finished)
                    received[index].set()
                    if not close_at_frame:
                        await gen.__anext__()
                finally:
                    await gen.aclose()

            tasks = []
            try:
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub"
                    ) as stub,
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                        side_effect=[
                            (span if trace_enabled else None, []) for span in spans
                        ],
                    ),
                ):
                    stub.return_value.GenerateStreamCall.side_effect = fetch
                    tasks = [asyncio.create_task(consume(i)) for i in range(2)]
                    await asyncio.wait_for(
                        asyncio.gather(*(event.wait() for event in received)), 5
                    )
                    # Both consumers are now reading EOF, or have closed at yield.
                    await asyncio.sleep(0)
                    if not close_at_frame:
                        for task in tasks:
                            task.cancel()
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    for result in results:
                        if close_at_frame:
                            self.assertIsNone(result)
                        else:
                            self.assertIsInstance(result, asyncio.CancelledError)
                    servicer.release.set()
                    expected = status if finished else StatusCode.CANCELLED
                    for call in calls:
                        self.assertEqual(
                            await asyncio.wait_for(call.code(), 5), expected
                        )
                    if trace_enabled:
                        for index, span in enumerate(spans):
                            await asyncio.wait_for(span.finished_event.wait(), 5)
                            self.assertEqual(
                                span.attributes["rpc.response.status_code"],
                                expected.name,
                            )
                            self.assertEqual(
                                span.status,
                                "OK" if expected == StatusCode.OK else "ERROR",
                            )
                            self.assertEqual(
                                span.attributes["request_id"], str(960 + index)
                            )
                            self.assertEqual(span.end_count, 1)
            finally:
                servicer.release.set()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await channel.close()
                await server.stop(None)

        asyncio.run(run())

    def test_master_enqueued_terminal_read_survives_consumer_teardown(self):
        for trace_enabled in (False, True):
            for close_at_frame in (False, True):
                with self.subTest(
                    trace_enabled=trace_enabled, close_at_frame=close_at_frame
                ):
                    self._check_master_enqueued_teardown(
                        StatusCode.OK,
                        trace_enabled=trace_enabled,
                        close_at_frame=close_at_frame,
                    )

    def test_master_enqueued_terminal_read_preserves_late_rpc_errors(self):
        for status in (
            StatusCode.CANCELLED,
            StatusCode.DEADLINE_EXCEEDED,
            StatusCode.INTERNAL,
        ):
            with self.subTest(status=status):
                self._check_master_enqueued_teardown(status)

    def test_master_enqueued_cancellation_before_finished_still_cancels_rpc(self):
        self._check_master_enqueued_teardown(StatusCode.OK, finished=False)

    def test_trans_input_carries_distinct_w3c_context_per_request(self):
        self.addCleanup(tracing.reset_telemetry_for_test)
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        exporter = InMemorySpanExporter()
        self.assertTrue(tracing.reset_telemetry_for_test())
        self.assertTrue(
            tracing.init_telemetry_for_test(exporter, role="frontend", tp_rank=0)
        )

        def serialize(request_id, trace_id, parent_id, tracestate):
            root = tracing.start_server_span(
                f"root-{request_id}",
                {
                    "traceparent": f"00-{trace_id}-{parent_id}-01",
                    "tracestate": tracestate,
                    "baggage": "llm.user.id=must-not-propagate",
                },
            )
            self.assertIsNotNone(root)
            expected_server_span_id = format(
                root.server_span.get_span_context().span_id, "016x"
            )
            input_pb = trans_input(
                GenerateInput(
                    token_ids=torch.tensor([1, 2, 3]),
                    generate_config=GenerateConfig(),
                    request_id=request_id,
                    mm_inputs=[],
                )
            )
            root.finish()
            return input_pb.request_info.trace_context, expected_server_span_id

        first, first_server_span_id = serialize(
            951,
            "11111111111111111111111111111111",
            "1111111111111111",
            "vendor=one",
        )
        second, second_server_span_id = serialize(
            952,
            "22222222222222222222222222222222",
            "2222222222222222",
            "vendor=two",
        )
        self.assertIn("-11111111111111111111111111111111-", first.traceparent)
        self.assertIn("-22222222222222222222222222222222-", second.traceparent)
        self.assertEqual(first.traceparent.split("-")[2], first_server_span_id)
        self.assertEqual(second.traceparent.split("-")[2], second_server_span_id)
        self.assertNotEqual(first.traceparent, second.traceparent)
        self.assertEqual(first.tracestate, "vendor=one")
        self.assertEqual(second.tracestate, "vendor=two")

        self.assertTrue(tracing.shutdown_telemetry())
        CURRENT_TRACE_STATE.set(None)
        disabled = trans_input(
            GenerateInput(
                token_ids=torch.tensor([1]),
                generate_config=GenerateConfig(),
                request_id=953,
                mm_inputs=[],
            )
        )
        self.assertFalse(disabled.request_info.HasField("trace_context"))

    def test_trace_disabled_full_consumer_waits_for_real_grpc_terminal(self):
        self.addCleanup(tracing.reset_telemetry_for_test)

        async def run():
            self.assertTrue(tracing.reset_telemetry_for_test())
            server = grpc.aio.server()
            servicer = _DelayedTerminalServicer(terminal_delay=0.05)
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            client = ModelRpcClient([f"127.0.0.1:{port}"], {}, max_rpc_timeout_ms=1000)
            client._channel_pool = _RealChannelPool(channel)
            input_py = GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(timeout_ms=1000),
                request_id=902,
                mm_inputs=[],
            )
            try:
                responses = []
                with patch(
                    "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                    0.01,
                ):
                    async for response in client.enqueue(input_py):
                        responses.extend(response.generate_outputs)
                self.assertEqual(len(responses), 1)
                self.assertTrue(responses[0].finished)
                self.assertTrue(servicer.terminal_released.is_set())
            finally:
                await channel.close()
                await server.stop(None)

        asyncio.run(run())

    def test_traceparent_crosses_real_grpc_boundary(self):
        self.addCleanup(tracing.reset_telemetry_for_test)

        async def run():
            server = grpc.aio.server()
            servicer = _MetadataCaptureServicer()
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")

            from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
                InMemorySpanExporter,
            )

            exporter = InMemorySpanExporter()
            self.assertTrue(tracing.reset_telemetry_for_test())
            self.assertTrue(
                tracing.init_telemetry_for_test(exporter, role="frontend", tp_rank=0)
            )
            root = tracing.start_server_span("root", {})
            client = ModelRpcClient([f"127.0.0.1:{port}"], {}, max_rpc_timeout_ms=1000)
            client._channel_pool = _RealChannelPool(channel)
            input_py = GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(timeout_ms=1000),
                request_id=901,
                mm_inputs=[],
            )
            try:
                responses = []
                async for response in client.enqueue(input_py):
                    responses.extend(response.generate_outputs)
                await asyncio.wait_for(servicer.metadata_ready.wait(), timeout=5)
                self.assertEqual(len(responses), 1)
                self.assertIsNotNone(servicer.metadata)
                self.assertIn("traceparent", servicer.metadata)
                self.assertTrue(servicer.metadata["traceparent"].startswith("00-"))
                root.finish()
                self.assertTrue(tracing.shutdown_telemetry())
                spans = {span.name: span for span in exporter.get_finished_spans()}
                self.assertIn("rtp_llm.generate_stream_call", spans)
                self.assertEqual(
                    spans["rtp_llm.generate_stream_call"].parent.span_id,
                    spans["root"].context.span_id,
                )
            finally:
                await channel.close()
                await server.stop(None)
                self.assertTrue(tracing.reset_telemetry_for_test())

        asyncio.run(run())

    def test_master_enqueued_traceparent_name_usage_and_status_cross_real_grpc_boundary(
        self,
    ):
        self.addCleanup(tracing.reset_telemetry_for_test)

        async def run():
            server = grpc.aio.server()
            servicer = _MetadataCaptureServicer()
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")

            from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
                InMemorySpanExporter,
            )

            exporter = InMemorySpanExporter()
            self.assertTrue(tracing.reset_telemetry_for_test())
            self.assertTrue(
                tracing.init_telemetry_for_test(exporter, role="frontend", tp_rank=0)
            )
            root = tracing.start_server_span("master-enqueued-root", {})
            client = ModelRpcClient([], {}, max_rpc_timeout_ms=1000)
            client._channel_pool = _RealChannelPool(channel)
            input_py = GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(
                    timeout_ms=1000,
                    role_addrs=[_decode_role_addr("127.0.0.1", port)],
                ),
                request_id=954,
                mm_inputs=[],
                enqueued_by_master=True,
            )
            try:
                responses = [response async for response in client.enqueue(input_py)]
                await asyncio.wait_for(servicer.metadata_ready.wait(), timeout=5)
                self.assertEqual(len(responses), 1)
                self.assertEqual(servicer.method, "GenerateStreamCall")
                self.assertIn("traceparent", servicer.metadata)
                root.finish()
                self.assertTrue(tracing.shutdown_telemetry())
                spans = {span.name: span for span in exporter.get_finished_spans()}
                decode_span = spans["rtp_llm.generate_stream_call"]
                self.assertEqual(
                    decode_span.parent.span_id,
                    spans["master-enqueued-root"].context.span_id,
                )
                self.assertEqual(
                    decode_span.attributes["rpc.response.status_code"], "OK"
                )
                self.assertEqual(decode_span.attributes["gen_ai.usage.input_tokens"], 3)
                self.assertEqual(
                    decode_span.attributes["gen_ai.usage.output_tokens"], 1
                )
            finally:
                await channel.close()
                await server.stop(None)
                self.assertTrue(tracing.reset_telemetry_for_test())

        asyncio.run(run())

    def test_trace_enabled_full_consumer_does_not_cancel_slow_terminal(self):
        async def run():
            server = grpc.aio.server()
            servicer = _DelayedTerminalServicer(terminal_delay=0.05)
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            span = _FakeClientSpan()
            client = ModelRpcClient([f"127.0.0.1:{port}"], {}, max_rpc_timeout_ms=1000)
            client._channel_pool = _RealChannelPool(channel)
            input_py = GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(timeout_ms=1000),
                request_id=903,
                mm_inputs=[],
            )
            try:
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                        return_value=(span, []),
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                        0.01,
                    ),
                ):
                    responses = [
                        response async for response in client.enqueue(input_py)
                    ]
                self.assertEqual(len(responses), 1)
                self.assertTrue(servicer.terminal_released.is_set())
                await asyncio.wait_for(span.finished_event.wait(), timeout=5)
                self.assertEqual(span.status, "OK")
                self.assertEqual(span.attributes["rpc.response.status_code"], "OK")
            finally:
                await channel.close()
                await server.stop(None)

        asyncio.run(run())

    def test_trace_enabled_aclose_preserves_real_late_terminal(self):
        async def run():
            server = grpc.aio.server()
            servicer = _DelayedTerminalServicer(terminal_delay=0.05)
            model_rpc_service_pb2_grpc.add_RpcServiceServicer_to_server(
                servicer, server
            )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            span = _FakeClientSpan()
            client = ModelRpcClient([f"127.0.0.1:{port}"], {}, max_rpc_timeout_ms=1000)
            client._channel_pool = _RealChannelPool(channel)
            input_py = GenerateInput(
                token_ids=torch.tensor([1, 2, 3]),
                generate_config=GenerateConfig(timeout_ms=1000),
                request_id=904,
                mm_inputs=[],
            )
            try:
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
                        return_value=(span, []),
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                        0.2,
                    ),
                ):
                    gen = client.enqueue(input_py)
                    response = await gen.__anext__()
                    self.assertTrue(response.generate_outputs[0].finished)
                    await gen.aclose()
                    self.assertFalse(servicer.terminal_released.is_set())
                    await asyncio.wait_for(span.finished_event.wait(), timeout=5)
                self.assertTrue(servicer.terminal_released.is_set())
                self.assertEqual(span.status, "OK")
                self.assertEqual(span.attributes["rpc.response.status_code"], "OK")
            finally:
                await channel.close()
                await server.stop(None)

        asyncio.run(run())


class _FakeAux:
    def __init__(
        self, input_len, output_len, first_token_cost_time=8.5, cost_time=20.0
    ):
        self.input_len = input_len
        self.output_len = output_len
        self.first_token_cost_time = first_token_cost_time
        self.cost_time = cost_time


class _FakeOut:
    def __init__(
        self,
        finished,
        input_len=8,
        output_len=3,
        first_token_cost_time=8.5,
        cost_time=20.0,
    ):
        self.finished = finished
        self.aux_info = _FakeAux(
            input_len, output_len, first_token_cost_time, cost_time
        )


class _AsyncReturn:
    def __init__(self, value):
        self._value = value

    async def __call__(self, *args, **kwargs):
        return self._value


class _FakeClientSpan:
    """Mirrors tracing.ClientSpanHandle: idempotent finish, writes dropped after."""

    def __init__(self):
        self.attributes = {}
        self.status = None
        self.error_type = None
        self.finished = False
        self.finish_calls = 0
        self.end_count = 0
        self.finished_event = asyncio.Event()

    def set_attribute(self, key, value):
        if not self.finished:
            self.attributes[key] = value

    def finish(self, error=None, error_type=""):
        self.finish_calls += 1
        if self.finished:
            return
        self.end_count += 1
        self.finished = True
        if error is not None or error_type:
            self.status = "ERROR"
            self.error_type = error_type or type(error).__name__
        else:
            self.status = "OK"
        self.finished_event.set()


class _FakeTraceState:
    """Mirrors the request completion contract used during stream teardown."""

    def __init__(self, settled_ok=None, renderer_completed=False):
        self.settled_ok = settled_ok
        self.renderer_completed = renderer_completed
        self.server_context = None

    def set_attribute(self, key, value):
        pass


class _FakeRpcError(grpc.RpcError):
    def __init__(self, status, trailing_metadata=None):
        self._status = status
        self._trailing_metadata = trailing_metadata or {}

    def code(self):
        return self._status

    def details(self):
        return "injected terminal RPC error"

    def trailing_metadata(self):
        if isinstance(self._trailing_metadata, dict):
            return tuple(self._trailing_metadata.items())
        return self._trailing_metadata


class _SpanAwareStub:
    """Yields `total` responses; the last one carries the engine finished flag."""

    def __init__(
        self,
        total,
        finish_last=True,
        terminal_error=None,
        terminal_delay=0.0,
        terminal_never=False,
    ):
        self._total = total
        self._finish_last = finish_last
        self._terminal_error = terminal_error
        self._terminal_delay = terminal_delay
        self._terminal_never = terminal_never
        self.iterator = None

    def FetchResponse(self, request, timeout=None, metadata=None):
        return self.GenerateStreamCall(request, timeout=timeout, metadata=metadata)

    def GenerateStreamCall(self, input_pb, timeout=None, metadata=None):
        total, finish_last, terminal_error, terminal_delay, terminal_never = (
            self._total,
            self._finish_last,
            self._terminal_error,
            self._terminal_delay,
            self._terminal_never,
        )

        class _Iterator:
            def __init__(self):
                self.cancelled = False
                self.code_waited = False
                self.code_resolved = False
                self.events = []
                self.cancelled_event = asyncio.Event()
                self.code_started = asyncio.Event()
                self._terminal_status = None
                self._terminal_ready = asyncio.Event()

            def __aiter__(self):
                return self._gen()

            def cancel(self):
                self.events.append("cancel")
                if self._terminal_ready.is_set():
                    return False
                self.cancelled = True
                self.cancelled_event.set()
                self._terminal_status = StatusCode.CANCELLED
                self._terminal_ready.set()
                return True

            async def code(self):
                self.code_waited = True
                self.events.append("code")
                self.code_started.set()
                await self._terminal_ready.wait()
                self.code_resolved = True
                return self._terminal_status

            async def _gen(self):
                for i in range(total):
                    outputs_pb = GenerateOutputsPB()
                    output_pb = outputs_pb.flatten_output
                    output_pb.output_ids.data_type = TensorPB.DataType.INT32
                    output_pb.output_ids.shape.extend([1, i + 1])
                    output_pb.output_ids.int32_data = struct.pack(
                        "<" + "i" * (i + 1), *range(i + 1)
                    )
                    aux_info = output_pb.aux_info.add()
                    aux_info.iter_count = i + 1
                    aux_info.input_len = 8
                    aux_info.output_len = i + 1
                    aux_info.first_token_cost_time_us = 8500
                    aux_info.cost_time_us = 20000
                    output_pb.finished.extend([finish_last and i == total - 1])
                    if finish_last and i == total - 1:
                        # The real server can settle independently while the
                        # Python message iterator remains suspended at yield.
                        if not terminal_never:
                            self._terminal_status = (
                                terminal_error.code()
                                if terminal_error is not None
                                else StatusCode.OK
                            )
                            if terminal_delay:
                                asyncio.get_running_loop().call_later(
                                    terminal_delay, self._terminal_ready.set
                                )
                            else:
                                asyncio.get_running_loop().call_soon(
                                    self._terminal_ready.set
                                )
                    yield outputs_pb
                if terminal_error is not None:
                    self._terminal_status = terminal_error.code()
                    self._terminal_ready.set()
                    raise terminal_error
                if not terminal_never:
                    self._terminal_status = StatusCode.OK
                    self._terminal_ready.set()

        self.iterator = _Iterator()
        return self.iterator


class ClientSpanSettlementTest(TestCase):
    """Regression guard for the CLIENT span settlement timing and status.

    render_response_stream breaks out of its `async for` as soon as every
    sequence has a finish_reason, so enqueue() stays suspended on its last
    yield until aclose()/GC injects GeneratorExit. Settling the span there
    marked successful requests Cancelled, dropped the usage attributes and
    pushed the span end past the root span.

    The application frame must be published before waiting for grpc.aio's
    terminal status; settlement runs in a bounded independent task so a slow or
    absent RPC deadline cannot delay the data plane.
    """

    USAGE_KEYS = (
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.prompt_tokens",
        "gen_ai.usage.completion_tokens",
        "gen_ai.usage.total_tokens",
    )

    def _build_client(
        self,
        span,
        total,
        finish_last=True,
        trace_state=None,
        terminal_error=None,
        terminal_delay=0.0,
        terminal_never=False,
    ):
        client = ModelRpcClient(["127.0.0.1:1234"], {}, 0, RoleType.PDFUSION)
        stub = _SpanAwareStub(
            total,
            finish_last,
            terminal_error,
            terminal_delay,
            terminal_never,
        )
        client._channel_pool = MagicMock()
        client._channel_pool.get = _AsyncReturn(MagicMock())
        token = CURRENT_TRACE_STATE.set(trace_state)
        self.addCleanup(CURRENT_TRACE_STATE.reset, token)
        patcher_stub = patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            return_value=stub,
        )
        patcher_span = patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.start_client_span",
            return_value=(span, []),
        )
        self.addCleanup(patcher_stub.stop)
        self.addCleanup(patcher_span.stop)
        patcher_stub.start()
        patcher_span.start()
        client._test_stub = stub
        return client

    @staticmethod
    def _make_input():
        return GenerateInput(
            token_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
            generate_config=GenerateConfig(is_streaming=True),
            request_id=7,
            mm_inputs=[],
        )

    def test_engine_reported_finished_predicate(self):
        self.assertFalse(_engine_reported_finished(None))
        self.assertFalse(_engine_reported_finished(GenerateOutputs()))
        outputs = GenerateOutputs()
        outputs.generate_outputs = [_FakeOut(True), _FakeOut(False)]
        self.assertFalse(_engine_reported_finished(outputs))
        outputs.generate_outputs = [_FakeOut(True), _FakeOut(True)]
        self.assertTrue(_engine_reported_finished(outputs))

    def test_usage_attributes_skip_non_positive(self):
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [_FakeOut(True, input_len=0, output_len=5)]
        _record_client_span_usage(span, outputs)
        self.assertEqual(span.attributes, {})
        outputs.generate_outputs = [_FakeOut(True, input_len=8, output_len=3)]
        _record_client_span_usage(span, outputs)
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)
        self.assertEqual(span.attributes["gen_ai.usage.total_tokens"], 11)

    def test_usage_attributes_sum_all_choices(self):
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [
            _FakeOut(True, input_len=8, output_len=3),
            _FakeOut(True, input_len=8, output_len=5),
        ]

        _record_client_span_usage(span, outputs)

        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 8)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 8)
        self.assertEqual(span.attributes["gen_ai.usage.prompt_tokens"], 8)
        self.assertEqual(span.attributes["gen_ai.usage.completion_tokens"], 8)
        self.assertEqual(span.attributes["gen_ai.usage.total_tokens"], 16)

    def test_beam_usage_attributes_count_primary_sequence_only(self):
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [
            _FakeOut(True, input_len=8, output_len=3),
            _FakeOut(True, input_len=8, output_len=5),
        ]

        _record_client_span_usage(span, outputs, include_all_sequences=False)

        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 8)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 3)
        self.assertEqual(span.attributes["gen_ai.usage.total_tokens"], 11)

    def test_usage_attributes_skip_inconsistent_choices(self):
        for choices in (
            [
                _FakeOut(True, input_len=8, output_len=3),
                _FakeOut(True, input_len=9, output_len=5),
            ],
            [
                _FakeOut(True, input_len=8, output_len=3),
                _FakeOut(True, input_len=8, output_len=0),
            ],
        ):
            with self.subTest(choices=choices):
                span = _FakeClientSpan()
                outputs = GenerateOutputs()
                outputs.generate_outputs = choices
                _record_client_span_usage(span, outputs)
                self.assertEqual(span.attributes, {})

    def test_engine_latency_attributes_from_single_sequence_stream(self):
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [
            _FakeOut(
                True,
                output_len=5,
                first_token_cost_time=8.5,
                cost_time=20.0,
            )
        ]

        _record_client_span_latency(span, outputs)

        self.assertEqual(span.attributes["rtp_llm.engine.time_to_first_token_ms"], 8.5)
        self.assertEqual(
            span.attributes["rtp_llm.engine.time_per_output_token_ms"], 2.875
        )

    def test_engine_latency_attributes_require_coherent_aux_info(self):
        cases = (
            _FakeOut(True, output_len=0),
            _FakeOut(True, output_len=1),
            _FakeOut(True, output_len=5, first_token_cost_time=0),
            _FakeOut(True, output_len=5, first_token_cost_time=8.5, cost_time=8.0),
        )
        for output in cases:
            with self.subTest(output=output):
                span = _FakeClientSpan()
                outputs = GenerateOutputs(generate_outputs=[output])
                _record_client_span_latency(span, outputs)
                if output.aux_info.output_len == 1:
                    self.assertEqual(
                        span.attributes["rtp_llm.engine.time_to_first_token_ms"],
                        8.5,
                    )
                elif output.aux_info.cost_time < output.aux_info.first_token_cost_time:
                    self.assertEqual(
                        span.attributes["rtp_llm.engine.time_to_first_token_ms"],
                        8.5,
                    )
                else:
                    self.assertEqual(span.attributes, {})
                self.assertNotIn(
                    "rtp_llm.engine.time_per_output_token_ms", span.attributes
                )

    def test_multi_return_shares_ttft_but_omits_ambiguous_tpot(self):
        """n>1 rides one physical stream: TPOT per sequence is not a span value."""
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [
            _FakeOut(True, output_len=5, first_token_cost_time=8.5, cost_time=20.0),
            _FakeOut(True, output_len=7, first_token_cost_time=8.5, cost_time=26.0),
        ]

        _record_client_span_latency(span, outputs)

        self.assertEqual(span.attributes["rtp_llm.engine.time_to_first_token_ms"], 8.5)
        self.assertNotIn("rtp_llm.engine.time_per_output_token_ms", span.attributes)

    def test_multi_return_disagreeing_on_first_token_omits_latency(self):
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [
            _FakeOut(True, output_len=5, first_token_cost_time=8.5, cost_time=20.0),
            _FakeOut(True, output_len=5, first_token_cost_time=9.5, cost_time=20.0),
        ]

        _record_client_span_latency(span, outputs)

        self.assertEqual(span.attributes, {})

    def test_multi_return_with_one_empty_sequence_omits_latency(self):
        span = _FakeClientSpan()
        outputs = GenerateOutputs()
        outputs.generate_outputs = [
            _FakeOut(True, output_len=5, first_token_cost_time=8.5, cost_time=20.0),
            _FakeOut(True, output_len=0, first_token_cost_time=8.5, cost_time=20.0),
        ]

        _record_client_span_latency(span, outputs)

        self.assertEqual(span.attributes, {})

    def test_greennet_gate_failure_finishes_client_span(self):
        for error in (
            FtRuntimeException(ExceptionType.UNSAFE_INPUT_CONTENT, "blocked"),
            FtRuntimeException(ExceptionType.MM_PROCESS_ERROR, "unavailable"),
            asyncio.CancelledError(),
        ):
            with self.subTest(error=type(error).__name__):
                span = _FakeClientSpan()
                client = self._build_client(span, total=1)
                input_pb = GenerateInputPB(request_id=7)
                input_pb.multimodal_inputs.add(multimodal_url="image://test")
                with (
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.trans_input",
                        return_value=input_pb,
                    ),
                    patch.object(
                        client,
                        "_wait_greennet_verdict",
                        new=AsyncMock(side_effect=error),
                    ),
                ):

                    async def run():
                        with self.assertRaises(type(error)):
                            await client.enqueue(self._make_input()).__anext__()

                    asyncio.run(run())
                self.assertTrue(span.finished)
                self.assertEqual(span.status, "ERROR")
                self.assertEqual(span.end_count, 1)

    def test_greennet_rpc_preserves_request_id_and_multimodal_inputs(self):
        greennet_hook = importlib.import_module("rtp_llm.multimodal.greennet_hook")
        client = self._build_client(_FakeClientSpan(), total=1)
        inp = self._make_input()
        inp.generate_config.role_addrs = [
            RoleAddr(role=RoleType.VIT, ip="127.0.0.1", grpc_port=8001, http_port=8000)
        ]
        request_pb = GenerateInputPB(request_id=7)
        request_pb.multimodal_inputs.add(multimodal_url="image://test")
        stub = MagicMock()
        stub.WaitGreenNetVerdict = AsyncMock()
        with (
            patch.object(greennet_hook, "greennet_enabled", return_value=True),
            patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.MultimodalRpcServiceStub",
                return_value=stub,
            ),
        ):
            asyncio.run(client._wait_greennet_verdict(inp, request_pb))
        stub.WaitGreenNetVerdict.assert_awaited_once()
        sent = stub.WaitGreenNetVerdict.call_args.args[0]
        self.assertEqual(sent.request_id, 7)
        self.assertEqual(
            list(sent.multimodal_inputs), list(request_pb.multimodal_inputs)
        )

    def test_deferred_gate_holds_first_frame_and_cancels_on_rejection(self):
        for admitted in (False, True):
            for passed in (False, True):
                with self.subTest(admitted=admitted, passed=passed):
                    client = self._build_client(_FakeClientSpan(), total=2)
                    inp = self._make_input()
                    inp.enqueued_by_master = admitted
                    inp.generate_config.role_addrs = [
                        RoleAddr(
                            role=RoleType.DECODE,
                            ip="127.0.0.1",
                            grpc_port=1234,
                            http_port=1,
                        )
                    ]
                    inp.deferred_inspection = ("vit", 2, "ticket")
                    pb = GenerateInputPB(request_id=inp.request_id)
                    pb.multimodal_request.inspection_ticket = "ticket"
                    pb.multimodal_inputs.add(multimodal_url="img")

                    async def run():
                        gate_started, release = asyncio.Event(), asyncio.Event()

                        async def gate(*args, **kwargs):
                            self.assertIsNotNone(client._test_stub.iterator)
                            gate_started.set()
                            await release.wait()
                            if not passed:
                                raise FtRuntimeException(
                                    ExceptionType.UNSAFE_INPUT_CONTENT, "blocked"
                                )

                        with (
                            patch(
                                "rtp_llm.cpp.model_rpc.model_rpc_client.trans_input",
                                return_value=pb,
                            ),
                            patch.object(
                                client, "_wait_greennet_verdict", side_effect=gate
                            ) as wait,
                        ):
                            stream = client.enqueue(inp)
                            first = asyncio.create_task(stream.__anext__())
                            await asyncio.wait_for(gate_started.wait(), 2)
                            self.assertFalse(first.done())
                            release.set()
                            if passed:
                                self.assertTrue((await first).generate_outputs)
                            else:
                                with self.assertRaises(FtRuntimeException):
                                    await first
                                self.assertTrue(client._test_stub.iterator.cancelled)
                            wait.assert_awaited_once()
                            await stream.aclose()

                    asyncio.run(run())

    def test_greennet_transport_failure_is_not_content_rejection(self):
        # String patch lookup can resolve through rtp_llm.__getattr__ to the
        # mocked ops module before the real greennet_hook has been imported.
        greennet_hook = importlib.import_module("rtp_llm.multimodal.greennet_hook")
        structured = ErrorDetailsPB(
            error_code=ExceptionType.UNSAFE_INPUT_CONTENT.value, error_message="blocked"
        ).SerializeToString()
        for error, expected in (
            (_FakeRpcError(StatusCode.UNAVAILABLE), ExceptionType.MM_PROCESS_ERROR),
            (
                _FakeRpcError(StatusCode.DEADLINE_EXCEEDED),
                ExceptionType.MM_PROCESS_ERROR,
            ),
            (
                _FakeRpcError(
                    StatusCode.PERMISSION_DENIED,
                    {"grpc-status-details-bin": structured},
                ),
                ExceptionType.UNSAFE_INPUT_CONTENT,
            ),
        ):
            with self.subTest(status=error.code()):
                client = self._build_client(_FakeClientSpan(), total=1)
                inp = self._make_input()
                inp.generate_config.role_addrs = [
                    RoleAddr(
                        role=RoleType.VIT,
                        ip="127.0.0.1",
                        grpc_port=8001,
                        http_port=8000,
                    )
                ]
                stub = MagicMock()
                stub.WaitGreenNetVerdict = AsyncMock(side_effect=error)
                with (
                    patch.object(
                        greennet_hook,
                        "greennet_enabled",
                        return_value=True,
                    ),
                    patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.MultimodalRpcServiceStub",
                        return_value=stub,
                    ),
                ):
                    with self.assertRaises(FtRuntimeException) as raised:
                        asyncio.run(
                            client._wait_greennet_verdict(
                                inp, GenerateInputPB(request_id=7)
                            )
                        )
                    stub.WaitGreenNetVerdict.assert_awaited_once()
                    self.assertEqual(raised.exception.exception_type, expected)

    def test_finished_frame_is_not_blocked_by_rpc_termination(self):
        span = _FakeClientSpan()
        client = self._build_client(span, total=3, terminal_delay=0.05)

        async def run():
            gen = client.enqueue(self._make_input())
            while True:
                outputs = await gen.__anext__()
                if outputs.generate_outputs and outputs.generate_outputs[0].finished:
                    self.assertFalse(client._test_stub.iterator.code_waited)
                    break
            await gen.aclose()
            await asyncio.wait_for(span.finished_event.wait(), timeout=5)
            self.assertTrue(span.finished, "settlement runs after the finished frame")
            self.assertEqual(client._test_stub.iterator.events, ["code"])

        asyncio.run(run())
        self.assertEqual(span.status, "OK")
        self.assertIsNone(span.error_type)
        self.assertEqual(span.attributes["rpc.response.status_code"], "OK")
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)

    def test_finished_frame_with_late_rpc_error_marks_span_error(self):
        span = _FakeClientSpan()
        client = self._build_client(
            span,
            total=1,
            terminal_error=_FakeRpcError(StatusCode.UNAVAILABLE),
        )

        async def run():
            gen = client.enqueue(self._make_input())
            outputs = await gen.__anext__()
            self.assertTrue(outputs.generate_outputs[0].finished)
            await asyncio.wait_for(span.finished_event.wait(), timeout=5)
            self.assertEqual(span.status, "ERROR")
            with self.assertRaises(Exception):
                await gen.__anext__()

        asyncio.run(run())
        self.assertEqual(span.attributes["rpc.response.status_code"], "UNAVAILABLE")
        self.assertEqual(span.error_type, "RpcError")

    def test_finished_frame_eventually_cancels_unsettled_rpc_with_or_without_trace(
        self,
    ):
        async def run(client, span):
            gen = client.enqueue(self._make_input())
            outputs = await gen.__anext__()
            self.assertTrue(outputs.generate_outputs[0].finished)
            await gen.aclose()
            iterator = client._test_stub.iterator
            await asyncio.wait_for(iterator.cancelled_event.wait(), timeout=5)
            self.assertTrue(iterator.cancelled)
            if span is not None:
                await asyncio.wait_for(span.finished_event.wait(), timeout=5)
                self.assertEqual(span.status, "ERROR")
                self.assertEqual(
                    span.attributes["rpc.response.status_code"], "CANCELLED"
                )
            else:
                self.assertTrue(iterator.code_waited)
                self.assertEqual(iterator.events, ["code", "cancel"])

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
            0.01,
        ):
            span = _FakeClientSpan()
            client = self._build_client(span, total=1, terminal_never=True)
            asyncio.run(run(client, span))
            client = self._build_client(None, total=1, terminal_never=True)
            asyncio.run(run(client, None))

    def test_close_after_settlement_reclaims_terminal_read(self):
        from rtp_llm.cpp.model_rpc.model_rpc_client import _read_rpc_response

        span = _FakeClientSpan()
        client = self._build_client(span, total=1)

        async def run():
            reading = asyncio.Event()
            closed = asyncio.Event()
            calls = 0

            async def controlled_read(stream):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return await _read_rpc_response(stream)
                reading.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()

            inp = self._make_input()
            inp.enqueued_by_master = True
            inp.generate_config.role_addrs = [_decode_role_addr("worker", 9000)]
            with patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client._read_rpc_response",
                controlled_read,
            ):
                gen = client.enqueue(inp)
                await gen.__anext__()
                await asyncio.wait_for(reading.wait(), 5)
                await asyncio.wait_for(span.finished_event.wait(), 5)
                # Let settlement finish its own finally block before closing.
                await asyncio.sleep(0)
                await gen.aclose()
                self.assertTrue(closed.is_set())
                self.assertFalse(client._test_stub.iterator.cancelled)
                self.assertEqual(span.end_count, 1)
                self.assertEqual(span.status, "OK")

        asyncio.run(run())

    def test_abandoned_settlement_reclaims_blocked_terminal_read(self):
        async def run():
            for resolve_first in (False, True):
                with self.subTest(resolve_first=resolve_first):
                    closed = asyncio.Event()
                    started = asyncio.Event()

                    async def read():
                        started.set()
                        try:
                            await asyncio.Event().wait()
                        finally:
                            closed.set()

                    reader = asyncio.create_task(read())
                    await started.wait()
                    stub = _SpanAwareStub(total=0, terminal_never=True)
                    call = stub.GenerateStreamCall(None)
                    abandoned = asyncio.Event()
                    span = _FakeClientSpan()
                    if resolve_first:
                        call._terminal_status = StatusCode.OK
                        call._terminal_ready.set()
                    abandoned.set()
                    with patch(
                        "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                        0.01,
                    ):
                        await _settle_client_span_after_rpc(
                            call, span, None, abandoned, terminal_read_task=reader
                        )
                    self.assertTrue(reader.done())
                    self.assertTrue(closed.is_set())
                    self.assertEqual(span.end_count, 1)
                    self.assertEqual(span.status, "OK" if resolve_first else "ERROR")

        asyncio.run(run())

    def test_settlement_task_cancellation_respects_transport_ownership(self):
        async def run(abandoned):
            stub = _SpanAwareStub(total=0, terminal_never=True)
            iterator = stub.GenerateStreamCall(None)
            span = _FakeClientSpan()
            abandoned_event = asyncio.Event()
            if abandoned:
                abandoned_event.set()
            task = asyncio.create_task(
                _settle_client_span_after_rpc(iterator, span, None, abandoned_event)
            )
            await asyncio.wait_for(iterator.code_started.wait(), timeout=5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(span.status, "ERROR")
            self.assertEqual(span.error_type, "RpcSettlementCancelled")
            self.assertEqual(span.finish_calls, 1)
            self.assertEqual(iterator.cancelled, abandoned)

        asyncio.run(run(False))
        asyncio.run(run(True))

    def test_active_observer_waits_for_grpc_terminal_without_local_cancel(self):
        async def run(has_deadline):
            stub = _SpanAwareStub(total=1, terminal_delay=0.05)
            iterator = stub.GenerateStreamCall(None)
            stream = iterator.__aiter__()
            await stream.__anext__()
            span = _FakeClientSpan()
            abandoned_event = asyncio.Event()
            active_deadline = (
                asyncio.get_running_loop().time() + 0.01 if has_deadline else None
            )
            with patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                0.01,
            ):
                status = await _settle_client_span_after_rpc(
                    iterator,
                    span,
                    None,
                    abandoned_event,
                    active_deadline=active_deadline,
                )
            self.assertEqual(status, StatusCode.OK)
            self.assertFalse(iterator.cancelled)
            self.assertEqual(span.status, "OK")
            await stream.aclose()

        asyncio.run(run(True))
        asyncio.run(run(False))

    def test_abandoned_cleanup_timeout_starts_at_ownership_transfer(self):
        async def run():
            stub = _SpanAwareStub(total=0, terminal_never=True)
            iterator = stub.GenerateStreamCall(None)
            span = _FakeClientSpan()
            abandoned_event = asyncio.Event()
            active_deadline = asyncio.get_running_loop().time() + 0.001
            with patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.RPC_SETTLE_TIMEOUT_SECONDS",
                0.05,
            ):
                task = asyncio.create_task(
                    _settle_client_span_after_rpc(
                        iterator,
                        span,
                        None,
                        abandoned_event,
                        active_deadline=active_deadline,
                    )
                )
                await asyncio.wait_for(iterator.code_started.wait(), timeout=5)
                await asyncio.sleep(0.01)
                abandoned_event.set()
                await asyncio.sleep(0.01)
                self.assertFalse(iterator.cancelled)
                await asyncio.wait_for(iterator.cancelled_event.wait(), timeout=1)
                await task

            self.assertEqual(span.error_type, "RpcError")
            self.assertEqual(span.attributes["rpc.response.status_code"], "CANCELLED")

        asyncio.run(run())

    def test_outer_cancellation_during_final_rpc_wait_propagates(self):
        span = _FakeClientSpan()
        client = self._build_client(
            span, total=1, finish_last=False, terminal_never=True
        )

        async def run():
            async def consume():
                async for _ in client.enqueue(self._make_input()):
                    pass

            task = asyncio.create_task(consume())
            while client._test_stub.iterator is None:
                await asyncio.sleep(0)
            iterator = client._test_stub.iterator
            await asyncio.wait_for(iterator.code_started.wait(), timeout=5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(iterator.cancelled)
            self.assertEqual(span.status, "ERROR")
            self.assertEqual(span.error_type, "Cancelled")

        asyncio.run(run())

    def test_trace_disabled_does_not_wait_for_rpc_termination(self):
        client = self._build_client(None, total=1, terminal_delay=0.05)

        async def run():
            async for outputs in client.enqueue(self._make_input()):
                self.assertTrue(outputs.generate_outputs[0].finished)
            self.assertFalse(client._test_stub.iterator.code_waited)

        asyncio.run(run())

    def test_stream_iterated_to_completion_keeps_span_ok(self):
        span = _FakeClientSpan()
        client = self._build_client(span, total=2, finish_last=False)

        async def run():
            async for _ in client.enqueue(self._make_input()):
                pass

        asyncio.run(run())
        self.assertEqual(span.status, "OK")
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)

    def test_break_before_finished_still_reports_cancelled(self):
        """Genuine interruption (client disconnect) must stay Cancelled.

        The root span is unsettled here: the cancellation is still propagating
        outward, so the request has not succeeded.
        """
        span = _FakeClientSpan()
        client = self._build_client(span, total=3, finish_last=False)

        async def run():
            gen = client.enqueue(self._make_input())
            async for _ in gen:
                break
            self.assertFalse(span.finished, "no finished flag seen yet")
            await gen.aclose()
            self.assertTrue(client._test_stub.iterator.cancelled)
            self.assertTrue(client._test_stub.iterator.code_waited)
            self.assertEqual(client._test_stub.iterator.events[:2], ["cancel", "code"])

        asyncio.run(run())
        self.assertEqual(span.status, "ERROR")
        self.assertEqual(span.error_type, "Cancelled")
        self.assertEqual(span.attributes["rpc.response.status_code"], "CANCELLED")
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)

    def test_master_enqueued_cancellation_records_observed_latency_before_single_end(
        self,
    ):
        async def run(span, client, exception_type, output_len, sequences):
            input_py = self._make_input()
            input_py.enqueued_by_master = True
            input_py.generate_config.role_addrs = [_decode_role_addr("127.0.0.1", 1234)]
            outputs = GenerateOutputs(
                generate_outputs=[
                    _FakeOut(False, output_len=output_len) for _ in range(sequences)
                ]
            )
            with patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output",
                return_value=outputs,
            ):
                gen = client.enqueue(input_py)
                await gen.__anext__()
                with self.assertRaises(exception_type):
                    await gen.athrow(exception_type())
                await gen.aclose()
            self.assertTrue(client._test_stub.iterator.cancelled)
            self.assertEqual(span.status, "ERROR")
            self.assertEqual(span.error_type, "Cancelled")
            self.assertEqual(span.attributes["rpc.response.status_code"], "CANCELLED")
            self.assertEqual(span.end_count, 1)
            ttft = span.attributes.get("rtp_llm.engine.time_to_first_token_ms")
            tpot = span.attributes.get("rtp_llm.engine.time_per_output_token_ms")
            self.assertEqual(ttft, 8.5 if output_len > 0 else None)
            self.assertEqual(tpot, 5.75 if output_len == 3 and sequences == 1 else None)

        for exception_type in (GeneratorExit, asyncio.CancelledError):
            for output_len, sequences in ((0, 1), (1, 1), (3, 1), (3, 2)):
                with self.subTest(
                    exception=exception_type, tokens=output_len, sequences=sequences
                ):
                    span = _FakeClientSpan()
                    client = self._build_client(span, total=1, finish_last=False)
                    asyncio.run(
                        run(span, client, exception_type, output_len, sequences)
                    )

    def test_master_enqueued_cleanup_recancellation_records_latency_before_single_end(
        self,
    ):
        span = _FakeClientSpan()
        client = self._build_client(span, total=3, finish_last=False)

        async def run():
            input_py = self._make_input()
            input_py.enqueued_by_master = True
            input_py.generate_config.role_addrs = [_decode_role_addr("127.0.0.1", 1234)]
            gen = client.enqueue(input_py)
            for _ in range(3):
                await gen.__anext__()
            # Cancel during the first teardown wait, then again in finally.
            with patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client._wait_for_rpc_termination",
                side_effect=asyncio.CancelledError,
            ) as wait:
                with self.assertRaises(asyncio.CancelledError):
                    await gen.aclose()
                self.assertEqual(wait.await_count, 2)
            self.assertTrue(client._test_stub.iterator.cancelled)
            self.assertEqual(span.end_count, 1)
            self.assertEqual(span.status, "ERROR")
            self.assertEqual(span.error_type, "Cancelled")
            self.assertEqual(span.attributes["rpc.response.status_code"], "CANCELLED")
            self.assertEqual(
                span.attributes["rtp_llm.engine.time_to_first_token_ms"], 8.5
            )
            self.assertEqual(
                span.attributes["rtp_llm.engine.time_per_output_token_ms"], 5.75
            )

        asyncio.run(run())

    def test_master_enqueued_cancel_before_any_output_omits_latency(self):
        span = _FakeClientSpan()
        client = self._build_client(span, total=0, terminal_never=True)

        async def run():
            input_py = self._make_input()
            input_py.enqueued_by_master = True
            input_py.generate_config.role_addrs = [_decode_role_addr("127.0.0.1", 1234)]

            async def consume():
                async for _ in client.enqueue(input_py):
                    self.fail("no output was expected")

            task = asyncio.create_task(consume())
            while client._test_stub.iterator is None:
                await asyncio.sleep(0)
            await asyncio.wait_for(
                client._test_stub.iterator.code_started.wait(), timeout=5
            )
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(span.end_count, 1)
            self.assertEqual(span.status, "ERROR")
            self.assertEqual(span.attributes["rpc.response.status_code"], "CANCELLED")
            self.assertNotIn("rtp_llm.engine.time_to_first_token_ms", span.attributes)
            self.assertNotIn("rtp_llm.engine.time_per_output_token_ms", span.attributes)

        asyncio.run(run())

    def test_stop_word_break_with_renderer_milestone_keeps_span_ok(self):
        """Stop-word truncation is normal before the root span is settled.

        Context-dependent tokenization can make a string stop word miss the
        engine's token-level list, so the renderer can break while the engine is
        still generating. Its explicit milestone keeps that cleanup path OK.
        """
        span = _FakeClientSpan()
        client = self._build_client(
            span,
            total=3,
            finish_last=False,
            trace_state=_FakeTraceState(renderer_completed=True),
        )

        async def run():
            gen = client.enqueue(self._make_input())
            seen = 0
            async for _ in gen:
                seen += 1
                if seen == 3:
                    break  # renderer hit a stop word
            await gen.aclose()

        asyncio.run(run())
        self.assertEqual(span.status, "OK")
        self.assertIsNone(span.error_type)
        self.assertEqual(span.attributes["rtp_llm.engine.time_to_first_token_ms"], 8.5)
        self.assertEqual(
            span.attributes["rtp_llm.engine.time_per_output_token_ms"], 5.75
        )
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)

    def test_break_with_failed_root_reports_cancelled(self):
        """Root span settled with an error keeps the child Cancelled."""
        span = _FakeClientSpan()
        client = self._build_client(
            span, total=3, finish_last=False, trace_state=_FakeTraceState(False)
        )

        async def run():
            gen = client.enqueue(self._make_input())
            async for _ in gen:
                break
            await gen.aclose()

        asyncio.run(run())
        self.assertEqual(span.status, "ERROR")
        self.assertEqual(span.error_type, "Cancelled")

    def test_response_conversion_error_cancels_before_waiting_for_code(self):
        span = _FakeClientSpan()
        client = self._build_client(span, total=2, finish_last=False)
        call_count = 0

        def fail_second_response(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("conversion failed")
            return trans_output(*args, **kwargs)

        async def run():
            with patch(
                "rtp_llm.cpp.model_rpc.model_rpc_client.trans_output",
                side_effect=fail_second_response,
            ):
                with self.assertRaisesRegex(RuntimeError, "conversion failed"):
                    async for _ in client.enqueue(self._make_input()):
                        pass

        asyncio.run(run())
        iterator = client._test_stub.iterator
        self.assertEqual(iterator.events[:2], ["cancel", "code"])
        self.assertEqual(span.attributes["rpc.response.status_code"], "CANCELLED")
        self.assertEqual(span.status, "ERROR")
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)

    def test_rpc_error_after_output_keeps_last_confirmed_usage(self):
        span = _FakeClientSpan()
        client = self._build_client(
            span,
            total=1,
            finish_last=False,
            terminal_error=_FakeRpcError(StatusCode.UNAVAILABLE),
        )

        async def run():
            with self.assertRaisesRegex(Exception, "injected terminal RPC error"):
                async for _ in client.enqueue(self._make_input()):
                    pass

        asyncio.run(run())
        self.assertEqual(span.attributes["rpc.response.status_code"], "UNAVAILABLE")
        self.assertEqual(span.status, "ERROR")
        self.assertEqual(span.error_type, "RpcError")
        for key in self.USAGE_KEYS:
            self.assertIn(key, span.attributes)

    def test_request_completed_normally_predicate(self):
        self.assertFalse(_request_completed_normally(None))
        self.assertFalse(_request_completed_normally(_FakeTraceState(None)))
        self.assertFalse(_request_completed_normally(_FakeTraceState(False)))
        self.assertTrue(_request_completed_normally(_FakeTraceState(True)))
        self.assertTrue(
            _request_completed_normally(_FakeTraceState(None, renderer_completed=True))
        )

    def test_unknown_detailed_error_code_falls_back_without_value_error(self):
        details = ErrorDetailsPB(error_code=999999, error_message="future error")
        error = _FakeRpcError(
            StatusCode.INTERNAL,
            {"grpc-status-details-bin": details.SerializeToString()},
        )
        client = ModelRpcClient.__new__(ModelRpcClient)

        with self.assertRaises(FtRuntimeException) as raised:
            client._handle_grpc_error(error, "request: [7]", "worker:9000")

        self.assertEqual(raised.exception.exception_type, ExceptionType.UNKNOWN_ERROR)
        self.assertEqual(
            raised.exception.message,
            "backend_error_code=999999: request: [7]: future error",
        )


class FakeBatchStub:

    def __init__(self):
        self.last_timeout = None
        self.last_batch_size = 0
        self.last_channel = None

    async def BatchGenerateCall(self, input, timeout=None):
        self.last_timeout = timeout
        self.last_batch_size = len(input.inputs)
        self.last_item_timeouts = [
            item.generate_config.timeout_ms for item in input.inputs
        ]
        response = BatchGenerateOutputsPB()
        for _ in input.inputs:
            result = response.results.add()
            output_pb = result.final_output.flatten_output
            output_pb.output_ids.data_type = TensorPB.DataType.INT32
            output_pb.output_ids.shape.extend([1, 1])
            output_pb.output_ids.int32_data = struct.pack("<i", 0)
            aux_info = output_pb.aux_info.add()
            aux_info.iter_count = 1
            aux_info.output_len = 1
            output_pb.finished.extend([True])
        return response


class FirstCauseRpcErrorTest(TestCase):
    def rpc_error(self, metadata, code=grpc.StatusCode.UNAVAILABLE):
        class Failure(grpc.RpcError):
            def trailing_metadata(self):
                return metadata

            def code(self):
                return code

            def details(self):
                return "connection reset by peer"

        return Failure()

    def test_transport_cancellation_preserves_legacy_code(self):
        client = ModelRpcClient.__new__(ModelRpcClient)
        for metadata in (None, (), (("grpc-status-details-bin", b"\xff"),)):
            with (
                self.subTest(metadata=metadata),
                self.assertRaises(FtRuntimeException) as caught,
            ):
                client._handle_grpc_error(
                    self.rpc_error(metadata, grpc.StatusCode.CANCELLED), "request=1"
                )
            self.assertEqual(
                caught.exception.exception_type, ExceptionType.CANCELLED_ERROR
            )
            self.assertEqual(caught.exception.exception_type.value, 499)

    def test_structured_cancellation_keeps_backend_code(self):
        client = ModelRpcClient.__new__(ModelRpcClient)
        details = ErrorDetailsPB(error_code=8100, error_message="backend cancelled")
        with self.assertRaises(FtRuntimeException) as caught:
            client._handle_grpc_error(
                self.rpc_error(
                    (("grpc-status-details-bin", details.SerializeToString()),),
                    grpc.StatusCode.CANCELLED,
                ),
                "request=1",
            )
        self.assertEqual(caught.exception.exception_type, ExceptionType.CANCELLED)
        self.assertIn(details.error_message, caught.exception.message)

    def test_aio_metadata_preserves_backend_error(self):
        details = ErrorDetailsPB(
            error_code=903, error_message="original backend failure"
        )
        metadata = grpc.aio.Metadata(
            ("grpc-status-details-bin", details.SerializeToString())
        )
        client = ModelRpcClient.__new__(ModelRpcClient)
        with self.assertRaises(FtRuntimeException) as caught:
            client._handle_grpc_error(self.rpc_error(metadata), "relay")
        self.assertEqual(
            caught.exception.exception_type, ExceptionType.MM_PROCESS_ERROR
        )
        self.assertEqual(caught.exception.message, f"relay: {details.error_message}")

    def test_aio_rpc_error_preserves_p2p_handoff_failure(self):
        message = "reporter_role=DECODE tp_rank=0: StartLoad failed peer=192.0.2.1:9000"
        details = ErrorDetailsPB(error_code=8311, error_message=message)
        error = grpc.aio.AioRpcError(
            code=grpc.StatusCode.INTERNAL,
            initial_metadata=grpc.aio.Metadata(),
            trailing_metadata=grpc.aio.Metadata(
                ("grpc-status-details-bin", details.SerializeToString()),
            ),
            details=message,
        )
        client = ModelRpcClient.__new__(ModelRpcClient)
        with self.assertRaises(FtRuntimeException) as caught:
            client._handle_grpc_error(error, "request=42", "worker:9000")
        self.assertEqual(
            caught.exception.exception_type,
            ExceptionType.P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED,
        )
        self.assertEqual(caught.exception.message, "cache load failed")

    def test_structured_rpc_failure_keeps_code_without_worker_address(self):
        message = "Prefill GenerateStreamCall getConnection peer=[2001:db8::1]:9000"
        details = ErrorDetailsPB(
            error_code=ExceptionType.GET_CONNECTION_FAILED.value, error_message=message
        )
        client = ModelRpcClient.__new__(ModelRpcClient)
        with self.assertRaises(FtRuntimeException) as caught:
            client._handle_grpc_error(
                self.rpc_error(
                    (("grpc-status-details-bin", details.SerializeToString()),)
                ),
                "relay",
            )
        self.assertEqual(
            caught.exception.exception_type, ExceptionType.GET_CONNECTION_FAILED
        )
        self.assertNotIn("2001:db8", caught.exception.message)

    def test_structured_cause_survives_generic_grpc_status(self):
        details = ErrorDetailsPB(
            error_code=903, error_message="Prefill VIT request=42 failed"
        )
        client = ModelRpcClient.__new__(ModelRpcClient)
        with self.assertRaises(FtRuntimeException) as caught:
            client._handle_grpc_error(
                self.rpc_error(
                    (("grpc-status-details-bin", details.SerializeToString()),)
                ),
                "relay",
            )
        self.assertEqual(
            caught.exception.exception_type, ExceptionType.MM_PROCESS_ERROR
        )
        self.assertEqual(caught.exception.message, f"relay: {details.error_message}")

    def test_unknown_application_code_keeps_numeric_code_and_original_reason(self):
        details = ErrorDetailsPB(
            error_code=99999, error_message="original backend failure"
        )
        client = ModelRpcClient.__new__(ModelRpcClient)
        with self.assertRaises(FtRuntimeException) as caught:
            client._handle_grpc_error(
                self.rpc_error(
                    (("grpc-status-details-bin", details.SerializeToString()),)
                ),
                "relay",
            )
        self.assertEqual(caught.exception.exception_type, ExceptionType.UNKNOWN_ERROR)
        self.assertIn("99999", caught.exception.message)
        self.assertIn("original backend failure", caught.exception.message)

    def test_missing_or_malformed_metadata_does_not_mask_transport_cause(self):
        client = ModelRpcClient.__new__(ModelRpcClient)
        for metadata in (None, (), (("grpc-status-details-bin", b"\xff"),)):
            with (
                self.subTest(metadata=metadata),
                self.assertRaises(FtRuntimeException) as caught,
            ):
                client._handle_grpc_error(
                    self.rpc_error(metadata), "Decode", "worker:9000"
                )
            self.assertEqual(
                caught.exception.exception_type, ExceptionType.CONNECTION_RESET_BY_PEER
            )
            self.assertIn("connection reset by peer", caught.exception.message)
            self.assertNotIn("worker:9000", caught.exception.message)

    def test_worker_status_codes_do_not_alias_frontend_master_capacity(self):
        client = ModelRpcClient.__new__(ModelRpcClient)
        for code in (
            ErrorCodePB.GET_PART_NODE_STATUS_FAILED,
            ErrorCodePB.GET_ALL_NODE_STATUS_FAILED,
        ):
            for source in ("frame", "trailer"):
                with (
                    self.subTest(code=code, source=source),
                    self.assertLogs(level="ERROR") as logs,
                ):
                    with self.assertRaises(FtRuntimeException) as caught:
                        if source == "frame":
                            client._raise_pb_error(
                                SimpleNamespace(
                                    error_code=code,
                                    error_message="worker lookup failed",
                                ),
                                "request=42",
                            )
                        else:
                            details = ErrorDetailsPB(
                                error_code=code, error_message="worker lookup failed"
                            )
                            client._handle_grpc_error(
                                self.rpc_error(
                                    (
                                        (
                                            "grpc-status-details-bin",
                                            details.SerializeToString(),
                                        ),
                                    )
                                ),
                                "request=42",
                            )
                self.assertEqual(
                    caught.exception.exception_type, ExceptionType.GET_HOST_FAILED
                )
                self.assertEqual(
                    caught.exception.message, "request=42: worker lookup failed"
                )
                self.assertTrue(
                    any(
                        f"backend_error_code={code} frontend_error_code={ExceptionType.GET_HOST_FAILED.value}"
                        in message
                        for message in logs.output
                    )
                )

    def test_existing_proto_error_ids_map_to_internal_frontend_codes(self):
        for wire_code, expected in (
            (26, ExceptionType.INVALID_PARAMS),
            (27, ExceptionType.EXECUTION_EXCEPTION),
            (28, ExceptionType.HIDDEN_STATE_CAPTURE_BACKPRESSURE),
        ):
            with (
                self.subTest(wire_code=wire_code),
                self.assertRaises(FtRuntimeException) as caught,
            ):
                ModelRpcClient._raise_pb_error(
                    SimpleNamespace(
                        error_code=wire_code, error_message="original cause"
                    ),
                    "request=42",
                )
            self.assertEqual(caught.exception.exception_type, expected)
            self.assertEqual(caught.exception.message, "request=42: original cause")

    def test_batch_pb_preserves_new_and_existing_application_codes(self):
        for code, expected in (
            (ErrorCodePB.MM_PROCESS_ERROR, ExceptionType.MM_PROCESS_ERROR),
            (ErrorCodePB.MALLOC_FAILED, ExceptionType.MALLOC_ERROR),
            (ErrorCodePB.CANCELLED, ExceptionType.CANCELLED),
            (
                ErrorCodePB.P2P_CONNECTOR_WORKER_READ_CANCELED,
                ExceptionType.P2P_CONNECTOR_WORKER_READ_CANCELLED,
            ),
        ):
            with (
                self.subTest(code=code),
                self.assertRaises(FtRuntimeException) as caught,
            ):
                ModelRpcClient._raise_pb_error(
                    SimpleNamespace(error_code=code, error_message="first cause"),
                    "batch item 1",
                )
            self.assertEqual(caught.exception.exception_type, expected)
            self.assertEqual(caught.exception.message, "batch item 1: first cause")

    def test_p2p_transfer_body_and_trailer_preserve_request_and_cause(self):
        client = ModelRpcClient.__new__(ModelRpcClient)
        for error_type in ExceptionType:
            if not error_type.name.startswith("P2P_CONNECTOR_TRANSFER_"):
                continue
            for request_id in (101, 202):
                request_desc = f"request={request_id}"
                details = ErrorDetailsPB(
                    error_code=error_type.value, error_message="original transfer cause"
                )
                with self.subTest(
                    code=error_type, request=request_id, channel="trailer"
                ):
                    with self.assertLogs(level="ERROR") as logs:
                        with self.assertRaises(FtRuntimeException) as caught:
                            client._handle_grpc_error(
                                self.rpc_error(
                                    (
                                        (
                                            "grpc-status-details-bin",
                                            details.SerializeToString(),
                                        ),
                                    ),
                                    grpc.StatusCode.INTERNAL,
                                ),
                                request_desc,
                                "worker:9000",
                            )
                    self.assertEqual(caught.exception.exception_type, error_type)
                    self.assertEqual(
                        caught.exception.message,
                        f"{request_desc}: original transfer cause",
                    )
                    self.assertTrue(any(request_desc in line for line in logs.output))
                    self.assertTrue(
                        any(error_type.name in line for line in logs.output)
                    )
                with self.subTest(code=error_type, request=request_id, channel="body"):
                    with self.assertRaises(FtRuntimeException) as caught:
                        client._raise_pb_error(
                            SimpleNamespace(
                                error_code=ErrorCodePB.Value(error_type.name),
                                error_message="original transfer cause",
                            ),
                            request_desc,
                        )
                    self.assertEqual(caught.exception.exception_type, error_type)
                    self.assertEqual(
                        caught.exception.message,
                        f"{request_desc}: original transfer cause",
                    )

    def test_batch_pb_error_without_message_is_still_failure(self):
        with self.assertRaises(FtRuntimeException) as caught:
            ModelRpcClient._raise_pb_error(
                SimpleNamespace(
                    error_code=ErrorCodePB.GENERATE_TIMEOUT, error_message=""
                ),
                "item 0",
            )
        self.assertEqual(
            caught.exception.exception_type, ExceptionType.GENERATE_TIMEOUT
        )


class MixedPdfusionBatchTest(unittest.IsolatedAsyncioTestCase):
    def make_input(self, request_id, roles):
        return GenerateInput(
            token_ids=torch.tensor([1, 2]),
            generate_config=GenerateConfig(role_addrs=roles),
            request_id=request_id,
            mm_inputs=[],
        )

    async def test_frontend_pdfusion_batch_allows_unselected_decode_role(self):
        fusion = RoleAddr(
            role=RoleType.PDFUSION, ip="fusion", http_port=9000, grpc_port=9001
        )
        decode = _decode_role_addr("decode", 9002)
        client = ModelRpcClient(["unused:9000"], {}, 5000, RoleType.FRONTEND)
        targets = []

        async def channel(target):
            targets.append(target)
            return object()

        client._channel_pool.get = channel
        stub = FakeBatchStub()
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub
        ):
            outputs = await client.batch_enqueue(
                [self.make_input(1, [fusion, decode]), self.make_input(2, [fusion])]
            )
        self.assertEqual(len(outputs), 2)
        self.assertEqual(targets, ["fusion:9001"])
        self.assertEqual(stub.last_batch_size, 2)

    async def test_batch_rejects_conflicting_pdfusion_targets_before_rpc(self):
        client = ModelRpcClient(["unused:9000"], {}, 5000, RoleType.FRONTEND)
        inputs = [
            self.make_input(
                i,
                [
                    RoleAddr(
                        role=RoleType.PDFUSION, ip=ip, http_port=9000, grpc_port=9001
                    )
                ],
            )
            for i, ip in [(1, "fusion1"), (2, "fusion2")]
        ]
        with self.assertRaises(FtRuntimeException):
            await client.batch_enqueue(inputs)

    async def test_pd_batch_preserves_per_item_timeouts_without_mutating_inputs(self):
        client = ModelRpcClient(["unused:9000"], {}, 5000, RoleType.FRONTEND)
        inputs = [
            self.make_input(i, [_decode_role_addr("decode", 9002)]) for i in (1, 2)
        ]
        inputs[0].generate_config.timeout_ms = 200
        inputs[1].generate_config.timeout_ms = 1200

        async def channel(_):
            return object()

        client._channel_pool.get = channel
        stub = FakeBatchStub()
        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub", return_value=stub
        ):
            self.assertEqual(len(await client.batch_enqueue(inputs)), 2)
        self.assertEqual(stub.last_timeout, 1.2)
        self.assertEqual(stub.last_item_timeouts, [200, 1200])
        self.assertEqual(
            [item.generate_config.timeout_ms for item in inputs], [200, 1200]
        )


class PdTraceDecisionTest(unittest.TestCase):
    def test_pd_trace_rejects_unsupported_requests_even_after_master_admission(self):
        config = GenerateConfig(max_new_tokens=8)
        self.assertTrue(_selected_pd_separation(RoleType.DECODE, config, False))
        self.assertTrue(_selected_pd_separation(RoleType.PREFILL, config, False))
        config.can_use_pd_separation = False
        for master_admitted in (False, True):
            with self.assertRaises(FtRuntimeException) as caught:
                _selected_pd_separation(RoleType.DECODE, config, master_admitted)
            self.assertEqual(caught.exception.exception_type, ExceptionType.INVALID_PARAMS)
        self.assertFalse(_selected_pd_separation(RoleType.PDFUSION, config, True))


if __name__ == "__main__":
    setup_logging()
    main()
