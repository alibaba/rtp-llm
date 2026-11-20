import asyncio
import os
import struct
import unittest
from array import array
from concurrent import futures
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import grpc
import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, RoleAddr, RoleType
from rtp_llm.cpp.model_rpc.model_rpc_client import (
    iter_multimodal_inputs,
    multimodal_cache_keys,
    trans_input,
    trans_multimodal_input,
)
from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2 import (
    FlexlbScheduleRequestPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    ErrorDetailsPB,
    GenerateInputPB,
    MultimodalHashRequestPB,
    MultimodalHashResponsePB,
    MultimodalInputsPB,
    MultimodalOutputPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import (
    MultimodalRpcServiceServicer,
    MultimodalRpcServiceStub,
    add_MultimodalRpcServiceServicer_to_server,
)
from rtp_llm.multimodal.multimodal_util import trans_config
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput, PDSepConfig, VitSeparation
from rtp_llm.server.backend_rpc_server_visitor import BackendRPCServerVisitor
from rtp_llm.server.master_client import (
    VIT_ROUTE_STALE_CODE,
    FlexlbResponse,
    MasterClient,
)
from rtp_llm.server.mm_cache_routing import multimodal_routing_tokens
from rtp_llm.server.vit_proxy_server import (
    LoadBalancer,
    VitProxyRpcServer,
    WorkerConnectionPool,
)
from rtp_llm.utils.base_model_datatypes import GenerateInput


def metadata(keys, hashes):
    return {
        "worker_instance": "epoch",
        "entries": [
            {
                "key": key,
                "hit": True,
                "split_size": [len(values)],
                "feature_hashes": values,
            }
            for key, values in zip(keys, hashes)
        ],
    }


def hash_response(keys, hashes):
    result = MultimodalHashResponsePB(worker_instance="epoch")
    for key, values in zip(keys, hashes):
        result.entries.add(
            key=key,
            hash_hit=True,
            split_size=[len(values)],
            feature_hashes=struct.pack(f"<{len(values)}i", *values),
        )
    return result


class MMCacheRoutingTest(unittest.TestCase):
    def test_vit_probe_id_excludes_parent_and_fits_signed_int64(self):
        with patch(
            "rtp_llm.server.backend_rpc_server_visitor.secrets.randbelow",
            side_effect=[122, (1 << 63) - 2],
        ) as random_id:
            probe_id = BackendRPCServerVisitor._vit_probe_request_id(123)
        self.assertEqual(random_id.call_count, 2)
        wire = FlexlbScheduleRequestPB(request_id=probe_id)
        self.assertEqual(
            FlexlbScheduleRequestPB.FromString(wire.SerializeToString()).request_id,
            (1 << 63) - 1,
        )

    def test_affinity_keys_preserve_legacy_wire_encoding(self):
        # Fields 16 (media_keys="image") and 18 (vit_route_only=true).
        legacy_wire = b"\x82\x01\x05image\x90\x01\x01"
        request = FlexlbScheduleRequestPB.FromString(legacy_wire)
        self.assertEqual(list(request.cache_affinity_keys), ["image"])
        self.assertTrue(request.vit_route_only)
        self.assertEqual(request.SerializeToString(), legacy_wire)

    def test_shared_key_resolves_request_overrides_and_ignores_timeout(self):
        item = MultimodalInput(
            "https://example/image",
            1,
            torch.empty(0),
            MMPreprocessConfig(-1, -1, 10, 2000, 1, 1, 8, [0.1, 0.2], 10, 100),
        )
        cfg = GenerateConfig(
            min_pixels=20,
            max_pixels=4000,
            mm_timeout_ms=99,
            fps=2,
            crop_positions=[0.3, 0.4],
            max_long_side_pixel=200,
        )
        request = GenerateInput(1, torch.tensor([1]), [item], cfg)
        wire = GenerateInputPB()
        trans_multimodal_input(request, wire, cfg)
        resolved = wire.multimodal_inputs.multimodal_inputs[0]
        expected = MultimodalInput(
            item.url,
            item.mm_type,
            torch.empty(0),
            trans_config(resolved.mm_preprocess_config),
        ).cache_key()
        self.assertEqual(multimodal_cache_keys(request), [expected])
        cfg.mm_timeout_ms = 999
        self.assertEqual(multimodal_cache_keys(request), [expected])
        cfg.min_pixels = 30
        self.assertNotEqual(multimodal_cache_keys(request), [expected])

    def test_shared_key_normalizes_disabled_long_side_limit(self):
        for media_limit in (-1, 0, -2, 100):
            for request_limit in (-1, 0, -2, 200):
                with self.subTest(media_limit=media_limit, request_limit=request_limit):
                    item = MultimodalInput(
                        "https://example/image",
                        1,
                        torch.empty(0),
                        MMPreprocessConfig(
                            -1, -1, -1, -1, -1, -1, -1, [], -1, media_limit
                        ),
                    )
                    cfg = GenerateConfig(max_long_side_pixel=request_limit)
                    request = GenerateInput(1, torch.tensor([1]), [item], cfg)
                    wire = GenerateInputPB()
                    trans_multimodal_input(request, wire, cfg)
                    worker_config = trans_config(
                        wire.multimodal_inputs.multimodal_inputs[0].mm_preprocess_config
                    )
                    resolved_limit = (
                        request_limit if request_limit != -1 else media_limit
                    )
                    self.assertEqual(
                        worker_config.max_long_side_pixel,
                        resolved_limit if resolved_limit > 0 else -1,
                    )
                    worker_key = MultimodalInput(
                        item.url, item.mm_type, torch.empty(0), worker_config
                    ).cache_key()
                    self.assertEqual(multimodal_cache_keys(request), [worker_key])

    def test_full_hit_does_not_change_original_tokens(self):
        tokens = [10, 99, 20, 99, 30]
        result, length = multimodal_routing_tokens(
            tokens, [[99]], False, ["a", "b"], metadata(["a", "b"], [[-1, 2], [3]]), 100
        )
        self.assertEqual(result, [10, -1, 2, 20, 3, 30])
        self.assertEqual(length, 6)
        self.assertEqual(tokens, [10, 99, 20, 99, 30])

    def test_expansion_at_or_above_limit_raises_long_prompt_and_clears_sidecars(self):
        # Exercise the early expansion guard and the trailing-text guard,
        # including a rejection after an earlier media span has been appended.
        cases = (
            ([1, 99, 2], [list(range(99))]),
            ([1, 99, 2], [list(range(100))]),
            ([1, 99, 2], [list(range(98))]),
            ([1, 99, 2, 3], [list(range(98))]),
            ([1, 99, 2, 99, 3], [[11], list(range(97))]),
            ([1, 99, 2, 99, 3], [[11], list(range(96))]),
        )
        for compact in (False, True):
            for semantic_id in (-1, 129264):
                for tokens, hashes in cases:
                    with self.subTest(
                        compact=compact, semantic_id=semantic_id, hashes=hashes
                    ):
                        original = list(tokens)
                        keys = [str(index) for index in range(len(hashes))]
                        spans, cache_spans = [(7, 8)], [(7, [8])]
                        with self.assertRaises(FtRuntimeException) as raised:
                            multimodal_routing_tokens(
                                tokens,
                                [[99]],
                                False,
                                keys,
                                metadata(keys, hashes),
                                100,
                                compact=compact,
                                expanded_spans=spans,
                                cache_spans=cache_spans,
                                semantic_mm_token_id=semantic_id,
                            )
                        self.assertEqual(
                            raised.exception.exception_type,
                            ExceptionType.MM_LONG_PROMPT_ERROR,
                        )
                        self.assertIn("max_seq_len(100)", raised.exception.message)
                        self.assertEqual(spans, [])
                        self.assertEqual(cache_spans, [])
                        self.assertEqual(tokens, original)

    def test_expansion_just_below_limit_is_unchanged(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                hashes = list(range(97))
                tokens, length = multimodal_routing_tokens(
                    [1, 99, 2],
                    [[99]],
                    False,
                    ["a"],
                    metadata(["a"], [hashes]),
                    100,
                    compact=compact,
                )
                self.assertEqual(list(tokens), [1] + hashes + [2])
                self.assertEqual(length, 99)

    def test_partial_hit_stops_before_unknown_image(self):
        result, length = multimodal_routing_tokens(
            [10, 99, 20, 99, 30],
            [[99]],
            False,
            ["a", "b"],
            metadata(["a"], [[-1, 2]]),
            100,
        )
        self.assertEqual(result, [10, -1, 2, 20])
        self.assertIsNone(length)

    def test_long_text_ranges_around_multiple_media(self):
        prefix = [10] * 17001
        middle = [20] * 16503
        suffix = [30] * 8761
        source = prefix + [99] + middle + [99] + suffix
        keys = ["a", "b"]
        for compact in (False, True):
            for complete in (False, True):
                with self.subTest(compact=compact, complete=complete):
                    metadata_keys = keys if complete else keys[:1]
                    values, length = multimodal_routing_tokens(
                        source,
                        [[99]],
                        False,
                        keys,
                        metadata(metadata_keys, [[-7], [-8]]),
                        50000,
                        compact=compact,
                    )
                    expected = prefix + [-7] + middle
                    if complete:
                        expected += [-8] + suffix
                    self.assertEqual(list(values), expected)
                    self.assertEqual(length, len(expected) if complete else None)

    def test_compact_expansion_accepts_other_token_sequences(self):
        tokens = (1, 99, 2)
        sequences = [tokens] + [array(code, tokens) for code in ("i", "q", "I", "h")]
        for source in sequences:
            with self.subTest(source=source):
                values, length = multimodal_routing_tokens(
                    source,
                    [[99]],
                    False,
                    ["a"],
                    metadata(["a"], [[-7]]),
                    100,
                    compact=True,
                )
                self.assertEqual(list(values), [1, -7, 2])
                self.assertEqual(length, 3)

    def test_expanded_locations_cover_video_segments_and_repeated_media(self):
        data = metadata(["video"], [[-1, 99, 3]])
        data["entries"][0]["split_size"] = [2, 1]
        spans = []
        tokens, length = multimodal_routing_tokens(
            [1, 90, 5, 91, 2, 90, 6, 91, 90, 7, 91, 90, 8, 91],
            [[90, 91]],
            False,
            ["video", "video"],
            data,
            100,
            compact=True,
            expanded_spans=spans,
        )
        self.assertEqual(
            list(tokens), [1, 90, -1, 99, 91, 2, 90, 3, 91, 90, -1, 99, 91, 90, 3, 91]
        )
        self.assertEqual(length, 16)
        self.assertEqual(spans, [(2, 2), (7, 1), (10, 2), (14, 1)])

    def test_paired_tags_and_repeated_media(self):
        tokens = [1, 90, 5, 91, 2, 90, 6, 91]
        data = metadata(["a"], [[-1, 3]])
        kept, _ = multimodal_routing_tokens(
            tokens, [[90, 91]], False, ["a", "a"], data, 100
        )
        removed, _ = multimodal_routing_tokens(
            tokens, [[90, 91]], True, ["a", "a"], data, 100
        )
        self.assertEqual(kept, [1, 90, -1, 3, 91, 2, 90, -1, 3, 91])
        self.assertEqual(removed, [1, -1, 3, 2, -1, 3])

    def test_missing_metadata_returns_only_safe_prefix(self):
        for data in (None, {}, {"entries": []}):
            self.assertEqual(
                multimodal_routing_tokens([1, 99, 2], [[99]], False, ["a"], data, 100),
                ([1], None),
            )

    def test_malformed_tags_raise_wrong_format_and_clear_sidecars(self):
        cases = (
            ([1, 98, 2], [[98, 99]]),
            ([1, 99, 2], [[98, 99]]),
            ([1, 98, 98, 99, 2], [[98, 99]]),
            ([1, 96, 98, 2, 97, 99, 3], [[96, 97], [98, 99]]),
        )
        for tokens, separators in cases:
            for include_separators in (False, True):
                for compact in (False, True):
                    with self.subTest(
                        tokens=tokens,
                        include_separators=include_separators,
                        compact=compact,
                    ):
                        original = list(tokens)
                        spans, cache_spans = [(7, 8)], [(7, [8])]
                        with self.assertRaises(FtRuntimeException) as raised:
                            multimodal_routing_tokens(
                                tokens,
                                separators,
                                include_separators,
                                ["a"],
                                metadata(["a"], [[1, 2]]),
                                100,
                                compact=compact,
                                expanded_spans=spans,
                                cache_spans=cache_spans,
                            )
                        self.assertEqual(
                            raised.exception.exception_type,
                            ExceptionType.MM_WRONG_FORMAT_ERROR,
                        )
                        self.assertEqual(spans, [])
                        self.assertEqual(cache_spans, [])
                        self.assertEqual(tokens, original)

    def test_invalid_hashes_are_rejected(self):
        data = metadata(["a"], [[1 << 32]])
        with self.assertRaises(ValueError):
            multimodal_routing_tokens([1, 99], [[99]], False, ["a"], data, 100)

    def test_hash_only_hit_expands_tokens_and_embedding_only_hit_does_not(self):
        data = metadata(["a"], [[-10, 11]])
        data["entries"][0].update(
            hash_hit=True, embedding_hit=False, embedding_tier=None
        )
        self.assertEqual(
            multimodal_routing_tokens([1, 99, 2], [[99]], False, ["a"], data, 100),
            ([1, -10, 11, 2], 4),
        )
        data["entries"][0].update(
            hash_hit=False, embedding_hit=True, embedding_tier="cpu"
        )
        self.assertEqual(
            multimodal_routing_tokens([1, 99, 2], [[99]], False, ["a"], data, 100),
            ([1], None),
        )

    def test_semantic_tokens_use_backend_multimodal_block_identity(self):
        from rtp_llm.ops import cpp_get_block_cache_keys
        from rtp_llm.server.cache_key_routing import get_block_cache_keys

        cache_spans = []
        tokens, length = multimodal_routing_tokens(
            [1, 99, 2],
            [[99]],
            False,
            ["a"],
            metadata(["a"], [[-10, 11]]),
            100,
            compact=True,
            cache_spans=cache_spans,
            semantic_mm_token_id=129264,
        )
        self.assertEqual(list(tokens), [1, 129264, 129264, 2])
        self.assertEqual(length, 4)
        self.assertEqual(cache_spans, [(1, [-10, 11])])

        actual = get_block_cache_keys(
            tokens, 2, cache_key_seed=7, multimodal_cache_spans=cache_spans
        )
        rolling = cpp_get_block_cache_keys(
            [
                [1, 129264],
                [-42, 1, 2, 0, 1, -10],
                [129264, 2],
                [-42, 0, 2, 1, 1, 11],
            ],
            7,
        )
        self.assertEqual(actual, rolling[1::2])

    def test_compact_expansion_produces_identical_prefill_block_hashes(self):
        from array import array

        from rtp_llm.ops import get_block_cache_keys

        hashes = list(range(-10000, 10000))
        data = metadata(["a"], [hashes])
        tokens, length = multimodal_routing_tokens(
            [1, 99, 2], [[99]], False, ["a"], data, 30000, compact=True
        )
        self.assertIsInstance(tokens, array)
        self.assertEqual(tokens.itemsize, 4)
        expected = [1] + hashes + [2]
        self.assertEqual(list(tokens), expected)
        self.assertEqual(length, len(expected))
        actual_blocks = get_block_cache_keys(tokens, 16)
        self.assertTrue(actual_blocks)
        self.assertEqual(actual_blocks, get_block_cache_keys(expected, 16))


class MMCacheRoutingIntegrationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        pd_config = PDSepConfig()
        pd_config.role_type = RoleType.FRONTEND
        visitor = BackendRPCServerVisitor(
            max_seq_len=100,
            seq_size_per_block=2,
            pd_sep_config=pd_config,
            addresses=[],
            vit_separation=VitSeparation.VIT_SEPARATION_REMOTE,
            mm_model_config=SimpleNamespace(
                mm_sep_tokens=[[99]], include_sep_tokens=False
            ),
        )
        item = MultimodalInput(
            "https://example/image",
            1,
            torch.empty(0),
            MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], -1),
        )
        request = GenerateInput(
            123, torch.tensor([1, 99, 2], dtype=torch.int32), [item], GenerateConfig()
        )
        vit = RoleAddr(
            role=RoleType.VIT, ip="127.0.0.1", http_port=8000, grpc_port=8001
        )
        prefill = RoleAddr(
            role=RoleType.PREFILL, ip="127.0.0.2", http_port=8000, grpc_port=8001
        )
        status = {
            "role": "VIT",
            "server_ip": vit.ip,
            "http_port": 8000,
            "grpc_port": 8001,
        }
        visitor.master_client = SimpleNamespace(
            get_backend_role_addrs=AsyncMock(
                side_effect=[
                    FlexlbResponse(
                        role_addrs=[vit], result={"server_status": [status]}
                    ),
                    FlexlbResponse.ok([prefill, vit]),
                ]
            ),
            get_vit_cache_metadata=AsyncMock(
                return_value=metadata(multimodal_cache_keys(request), [[-10, 11]])
            ),
        )
        self.visitor, self.request, self.vit, self.prefill, self.status = (
            visitor,
            request,
            vit,
            prefill,
            status,
        )

    @patch.dict(os.environ, {"DSV4_MOE_STRATEGY": "mega_sm90_se"})
    async def test_vit_preselection_still_routes_pd_and_sends_expanded_length(self):
        visitor, request, vit, prefill, status = (
            self.visitor,
            self.request,
            self.vit,
            self.prefill,
            self.status,
        )
        request.headers = {"x-request-id": "upstream-image-request"}
        await visitor.get_master_route_addrs(request)
        calls = visitor.master_client.get_backend_role_addrs.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0].kwargs["vit_only"])
        probe_id = calls[0].kwargs["request_id"]
        # Exercise the real wire type: a string suffix passes mocked routing
        # but fails before the first schedule RPC can be sent.
        wire_probe = FlexlbScheduleRequestPB(request_id=probe_id, vit_route_only=True)
        self.assertEqual(
            FlexlbScheduleRequestPB.FromString(
                wire_probe.SerializeToString()
            ).request_id,
            probe_id,
        )
        self.assertGreater(probe_id, 0)
        self.assertNotEqual(probe_id, request.request_id)
        self.assertEqual(calls[1].kwargs["request_id"], 123)
        self.assertEqual(request.request_id, 123)
        self.assertEqual(calls[1].kwargs["seq_len"], 4)
        self.assertEqual(calls[1].kwargs["selected_vit"], status)
        self.assertEqual(request.generate_config.role_addrs, [prefill, vit])
        self.assertEqual(request.token_ids.tolist(), [1, 99, 2])
        route = calls[1].kwargs
        from rtp_llm.ops import get_block_cache_keys

        self.assertEqual(
            route["block_cache_keys"],
            get_block_cache_keys([1, -10, 11, 2], 2),
        )
        wire = GenerateInputPB.FromString(route["input_pb"].SerializeToString())
        self.assertEqual(wire.request_id, 123)
        self.assertEqual(wire.request_info.request_id, "upstream-image-request")
        self.assertEqual(list(wire.token_ids), [1, 99, 2])
        self.assertEqual(len(wire.multimodal_inputs.multimodal_inputs), 1)
        self.assertEqual(
            wire.multimodal_inputs.multimodal_inputs[0].multimodal_url,
            request.mm_inputs[0].url,
        )

    @patch.dict(
        os.environ,
        {"DSV4_MOE_STRATEGY": "mega_moe", "RTP_LLM_SM90_VIT_PROBE_ID": "0"},
    )
    async def test_hash_concurrency_limit_reselects_vit_before_routing_pd(self):
        await self._assert_hash_concurrency_reselection(separate_ids=False)

    @patch.dict(os.environ, {"DSV4_MOE_STRATEGY": "mega_sm90_se"})
    async def test_sm90_hash_concurrency_reselection_uses_independent_probe_ids(self):
        await self._assert_hash_concurrency_reselection(separate_ids=True)

    async def _assert_hash_concurrency_reselection(self, *, separate_ids):
        keys = multimodal_cache_keys(self.request)
        client = self.visitor.master_client
        workers = [
            self.vit.model_copy(update={"grpc_port": port})
            for port in (8001, 8002, 8003)
        ]
        statuses = [{**self.status, "grpc_port": w.grpc_port} for w in workers]
        client.get_backend_role_addrs.side_effect = [
            FlexlbResponse(role_addrs=[worker], result={"server_status": [status]})
            for worker, status in zip(workers, statuses)
        ] + [FlexlbResponse.ok([self.prefill, workers[-1]])]
        client.get_vit_cache_metadata.side_effect = [
            FtRuntimeException(ExceptionType.CONCURRENCY_LIMIT_ERROR, "busy"),
            FtRuntimeException(ExceptionType.CONCURRENCY_LIMIT_ERROR, "busy again"),
            metadata(keys, [[31, 32, 33]]),
        ]
        await self.visitor.get_master_route_addrs(self.request)
        reads = client.get_vit_cache_metadata.await_args_list
        self.assertEqual([call.args[0] for call in reads], workers)
        self.assertEqual(len({call.kwargs["deadline"] for call in reads}), 1)
        *selections, pd = client.get_backend_role_addrs.await_args_list
        self.assertEqual(len(selections), 3)
        for call in selections:
            self.assertTrue(call.kwargs["vit_only"])
            if separate_ids:
                self.assertNotEqual(call.kwargs["request_id"], self.request.request_id)
                wire = FlexlbScheduleRequestPB(request_id=call.kwargs["request_id"])
                self.assertGreater(wire.request_id, 0)
            else:
                self.assertEqual(call.kwargs["request_id"], self.request.request_id)
            self.assertEqual(call.kwargs["cache_affinity_keys"], keys)
        if separate_ids:
            self.assertEqual(len({call.kwargs["request_id"] for call in selections}), 3)
        self.assertEqual(self.request.request_id, 123)
        self.assertEqual(pd.kwargs["request_id"], self.request.request_id)
        self.assertEqual(pd.kwargs["selected_vit"], statuses[-1])
        self.assertEqual(pd.kwargs["seq_len"], 5)

    async def test_hash_errors_stop_before_pd_at_the_retry_limit(self):
        client = self.visitor.master_client
        client.get_backend_role_addrs.side_effect = None
        client.get_backend_role_addrs.return_value = FlexlbResponse(
            role_addrs=[self.vit], result={"server_status": [self.status]}
        )
        for code, calls in (
            (ExceptionType.CONCURRENCY_LIMIT_ERROR, 3),
            (ExceptionType.UNSAFE_INPUT_CONTENT, 1),
        ):
            with self.subTest(code=code):
                client.get_backend_role_addrs.reset_mock()
                client.get_vit_cache_metadata.reset_mock()
                errors = [
                    FtRuntimeException(code, f"failure {i}") for i in range(calls)
                ]
                client.get_vit_cache_metadata.side_effect = errors
                with self.assertRaises(FtRuntimeException) as raised:
                    await self.visitor.get_master_route_addrs(self.request)
                self.assertIs(raised.exception, errors[-1])
                self.assertEqual(client.get_vit_cache_metadata.await_count, calls)
                self.assertEqual(client.get_backend_role_addrs.await_count, calls)
                self.assertTrue(
                    all(
                        call.kwargs["vit_only"]
                        for call in client.get_backend_role_addrs.await_args_list
                    )
                )

    @patch.dict(
        os.environ,
        {"DSV4_MOE_STRATEGY": "mega_moe", "RTP_LLM_SM90_VIT_PROBE_ID": "0"},
    )
    async def test_non_sm90_vit_probe_keeps_upstream_request_id(self):
        with patch.object(
            BackendRPCServerVisitor, "_vit_probe_request_id"
        ) as separate_id:
            await self.visitor.get_master_route_addrs(self.request)
        separate_id.assert_not_called()
        calls = self.visitor.master_client.get_backend_role_addrs.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual([call.kwargs["request_id"] for call in calls], [123, 123])

    async def test_v41_route_keys_match_backend_canonical_tokens_and_identity(self):
        from rtp_llm.server.cache_key_routing import get_block_cache_keys

        self.visitor.mm_model_config.semantic_mm_token_id = 129264
        await self.visitor.get_master_route_addrs(self.request)
        route = self.visitor.master_client.get_backend_role_addrs.call_args.kwargs
        expected = get_block_cache_keys(
            [1, 129264, 129264, 2],
            2,
            multimodal_cache_spans=[(1, [-10, 11])],
        )
        self.assertEqual(route["block_cache_keys"], expected)
        self.assertEqual(route["seq_len"], 4)

    async def test_long_prompt_survives_preselection_and_reselection(self):
        for reselect in (False, True):
            for hash_count in (98, 99):
                with self.subTest(reselect=reselect, hash_count=hash_count):
                    await self.asyncSetUp()
                    client = self.visitor.master_client
                    keys = multimodal_cache_keys(self.request)
                    overlong = metadata(keys, [list(range(hash_count))])
                    if reselect:
                        new_vit = self.vit.model_copy(update={"ip": "127.0.0.3"})
                        new_status = {**self.status, "server_ip": new_vit.ip}
                        client.get_backend_role_addrs.side_effect = [
                            FlexlbResponse(
                                role_addrs=[self.vit],
                                result={"server_status": [self.status]},
                            ),
                            FlexlbResponse.error_response(VIT_ROUTE_STALE_CODE),
                            FlexlbResponse(
                                role_addrs=[new_vit],
                                result={"server_status": [new_status]},
                            ),
                        ]
                        client.get_vit_cache_metadata.side_effect = [
                            metadata(keys, [[-10, 11]]),
                            overlong,
                        ]
                    else:
                        client.get_vit_cache_metadata.return_value = overlong
                    with self.assertRaises(FtRuntimeException) as raised:
                        await self.visitor.get_master_route_addrs(self.request)
                    self.assertEqual(
                        raised.exception.exception_type,
                        ExceptionType.MM_LONG_PROMPT_ERROR,
                    )
                    self.assertEqual(
                        client.get_backend_role_addrs.await_count,
                        3 if reselect else 1,
                    )
                    self.assertFalse(self.request.generate_config.role_addrs)
                    self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])

    async def test_malformed_tags_stop_before_prefill_with_wrong_format(self):
        for tokens in ([1, 98, 2], [1, 99, 2], [1, 98, 98, 99, 2]):
            with self.subTest(tokens=tokens):
                await self.asyncSetUp()
                self.visitor.mm_model_config.mm_sep_tokens = [[98, 99]]
                self.request.token_ids = torch.tensor(tokens, dtype=torch.int32)
                with self.assertRaises(FtRuntimeException) as raised:
                    await self.visitor.get_master_route_addrs(self.request)
                self.assertEqual(
                    raised.exception.exception_type,
                    ExceptionType.MM_WRONG_FORMAT_ERROR,
                )
                self.assertEqual(
                    self.visitor.master_client.get_backend_role_addrs.await_count, 1
                )
                self.assertFalse(self.request.generate_config.role_addrs)
                self.assertEqual(self.request.token_ids.tolist(), tokens)

    async def test_missing_or_invalid_required_hashes_stop_before_prefill_routing(self):
        for data in (
            {"entries": [{}]},
            {"entries": []},
            {"entries": [{"key": "missing", "hash_hit": False}]},
        ):
            await self.asyncSetUp()
            self.visitor.master_client.get_vit_cache_metadata.return_value = data
            with self.assertRaises(FtRuntimeException) as raised:
                await self.visitor.get_master_route_addrs(self.request)
            self.assertEqual(
                raised.exception.exception_type, ExceptionType.MM_PROCESS_ERROR
            )
            calls = self.visitor.master_client.get_backend_role_addrs.call_args_list
            self.assertEqual(len(calls), 1)

    async def test_frontend_falls_back_through_vit_proxy_to_worker(self):
        received = []

        class Worker(MultimodalRpcServiceServicer):
            def RemoteMultimodalEmbedding(self, request, context):
                received.append(request)
                return MultimodalOutputPB(split_size=[1])

        worker_server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        add_MultimodalRpcServiceServicer_to_server(Worker(), worker_server)
        worker_port = worker_server.add_insecure_port("127.0.0.1:0")
        worker_server.start()
        worker_address = f"127.0.0.1:{worker_port}"
        pool = WorkerConnectionPool([worker_address])
        proxy_server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        add_MultimodalRpcServiceServicer_to_server(
            VitProxyRpcServer(LoadBalancer([worker_address]), pool), proxy_server
        )
        proxy_port = proxy_server.add_insecure_port("127.0.0.1:0")
        proxy_server.start()
        client = MasterClient()
        vit = self.vit.model_copy(update={"grpc_port": proxy_port})
        status = {**self.status, "grpc_port": proxy_port}
        client.get_backend_role_addrs = AsyncMock(
            side_effect=[
                FlexlbResponse(role_addrs=[vit], result={"server_status": [status]}),
                FlexlbResponse.ok([self.prefill, vit]),
            ]
        )
        self.visitor.master_client = client
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{proxy_port}")
        try:
            self.assertIsNone(await self.visitor.get_master_route_addrs(self.request))
            route_calls = client.get_backend_role_addrs.call_args_list
            self.assertEqual(len(route_calls), 2)
            self.assertTrue(route_calls[0].kwargs["vit_only"])
            self.assertNotIn("selected_vit", route_calls[1].kwargs)
            self.assertNotIn("seq_len", route_calls[1].kwargs)
            self.assertEqual(
                list(route_calls[1].kwargs["input_pb"].token_ids), [1, 99, 2]
            )
            self.assertEqual(
                route_calls[1]
                .kwargs["input_pb"]
                .multimodal_inputs.multimodal_inputs[0]
                .multimodal_url,
                self.request.mm_inputs[0].url,
            )

            wire = MultimodalInputsPB(request_id=self.request.request_id)
            wire.multimodal_inputs.add().CopyFrom(
                next(iter_multimodal_inputs(self.request, self.request.generate_config))
            )
            result = await MultimodalRpcServiceStub(channel).RemoteMultimodalEmbedding(
                wire, timeout=2
            )
            self.assertEqual(list(result.split_size), [1])
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0].request_id, self.request.request_id)
        finally:
            await channel.close()
            await client.close()
            proxy_server.stop(0).wait()
            worker_server.stop(0).wait()
            pool.close_all()
            self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])

    async def test_required_hash_miss_submits_only_missing_distinct_inputs(self):
        from rtp_llm.multimodal.multimodal_util import trans_mm_input

        item = self.request.mm_inputs[0]
        second = MultimodalInput(
            "https://example/second",
            item.mm_type,
            torch.empty(0),
            item.mm_preprocess_config,
        )
        self.request.headers = {"X-DashScope-Uid": "uid-http"}
        self.request.mm_inputs = [item, second, second]
        self.request.generate_config.max_pixels = 1024
        keys = multimodal_cache_keys(self.request)
        probe = metadata(keys[:1], [[-10, 11]])
        probe["entries"].append({"key": keys[1], "hash_hit": False})
        filled = metadata(keys[1:2], [[21, 22, 23]])
        client = MasterClient()
        client._get_vit_metadata = AsyncMock(side_effect=[probe, filled])
        with patch.dict("os.environ", {"VIT_HASH_PROBE_TIMEOUT_MS": "1200"}):
            result = await client.get_vit_cache_metadata(
                self.vit, keys, input=self.request
            )
        self.assertEqual(
            [e["feature_hashes"] for e in result["entries"]], [[-10, 11], [21, 22, 23]]
        )
        calls = client._get_vit_metadata.call_args_list
        self.assertEqual(calls[0].args[2], 1.2)
        self.assertEqual(list(calls[0].args[1].keys), keys[:2])
        self.assertFalse(calls[0].args[1].HasField("inputs"))
        payload = calls[1].args[1]
        self.assertEqual(list(payload.keys), keys[1:2])
        self.assertEqual(payload.inputs.request_id, self.request.request_id)
        self.assertEqual(len(payload.inputs.multimodal_inputs), 1)
        resolved = trans_mm_input(payload.inputs)
        self.assertEqual(resolved[0].cache_key(), keys[1])
        self.assertEqual(resolved[0].mm_preprocess_config.max_pixels, 1024)
        self.assertEqual(calls[1].kwargs["headers"]["X-DashScope-Uid"], "uid-http")
        self.assertTrue(calls[1].kwargs["required"])
        self.assertGreater(calls[1].args[2], 0.5)

    async def test_hash_hit_sends_no_media_and_failed_submission_is_not_optional(self):
        client = MasterClient()
        keys = multimodal_cache_keys(self.request)
        ready = metadata(keys, [[-10, 11]])
        client._get_vit_metadata = AsyncMock(return_value=ready)
        self.assertIs(
            await client.get_vit_cache_metadata(self.vit, keys, input=self.request),
            ready,
        )
        client._get_vit_metadata.assert_awaited_once()
        self.assertEqual(list(client._get_vit_metadata.call_args.args[1].keys), keys)
        client._get_vit_metadata = AsyncMock(
            side_effect=[
                {"worker_instance": "epoch", "entries": []},
                {"worker_instance": "epoch", "entries": []},
            ]
        )
        with self.assertRaisesRegex(FtRuntimeException, "incomplete feature hashes"):
            await client.get_vit_cache_metadata(self.vit, keys, input=self.request)

    async def test_frontend_drops_metadata_and_sends_only_generic_input(self):
        class TrackedMetadata(dict):
            pass

        import weakref

        saved = []

        async def get_metadata(*args, **kwargs):
            result = TrackedMetadata(
                metadata(multimodal_cache_keys(self.request), [[-10, 11]])
            )
            saved.append(weakref.ref(result))
            return result

        async def route(*args, **kwargs):
            if kwargs.get("vit_only"):
                return FlexlbResponse(
                    role_addrs=[self.vit], result={"server_status": [self.status]}
                )
            self.assertIsNone(saved[0]())
            self.assertTrue(kwargs["block_cache_keys"])
            return FlexlbResponse.ok([self.prefill, self.vit])

        self.visitor.master_client.get_vit_cache_metadata = get_metadata
        self.visitor.master_client.get_backend_role_addrs = route
        await self.visitor.get_master_route_addrs(self.request)
        wire = trans_input(self.request)
        self.assertEqual(list(wire.token_ids), [1, 99, 2])
        self.assertEqual(len(wire.multimodal_inputs.multimodal_inputs), 1)
        self.assertEqual(
            wire.multimodal_inputs.multimodal_inputs[0].multimodal_url,
            self.request.mm_inputs[0].url,
        )

    async def test_evicted_embedding_still_supplies_prefill_cache_routing_hashes(self):
        from rtp_llm.multimodal.mm_embedding_cache import (
            MMEmbeddingCache,
            MMHashKeyCache,
        )

        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=8)
        key = multimodal_cache_keys(self.request)[0]
        _, entry = embeddings.try_acquire(key)
        entry.complete(torch.ones(2))
        hashes.put(key, [torch.tensor([-10, 11])], entry.generation)
        embeddings.clear()
        self.visitor.master_client.get_vit_cache_metadata.return_value = (
            hashes.metadata([key], embeddings)
        )
        await self.visitor.get_master_route_addrs(self.request)
        route = self.visitor.master_client.get_backend_role_addrs.call_args.kwargs
        self.assertEqual(route["seq_len"], 4)
        self.assertTrue(route["block_cache_keys"])
        self.assertEqual(route["selected_vit"], self.status)
        self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])

    async def test_unknown_media_hints_match_completed_model_prefix_blocks(self):
        from rtp_llm.ops import get_block_cache_keys

        # The media starts inside a physical KV block. Its unknown placeholder
        # and the incomplete text block must not contribute a routing cache key.
        original = [10, 11, 12, 13, 14, 99, 20, 21, 22]
        self.request.token_ids = torch.tensor(original, dtype=torch.int32)
        self.visitor.master_client.get_backend_role_addrs.side_effect = [
            FlexlbResponse.error_response(404),
            FlexlbResponse.ok([self.prefill, self.vit]),
        ]
        await self.visitor.get_master_route_addrs(self.request)
        route = self.visitor.master_client.get_backend_role_addrs.call_args.kwargs
        hints = route["block_cache_keys"]
        expanded_model_tokens = [10, 11, 12, 13, 14, -10, 11, 12, 20, 21, 22]
        model_keys = get_block_cache_keys(expanded_model_tokens, 2)
        self.assertEqual(len(hints), 2)
        self.assertEqual(hints, model_keys[:2])
        wire = route["input_pb"]
        self.assertEqual(list(wire.token_ids), original)
        self.assertEqual(len(wire.multimodal_inputs.multimodal_inputs), 1)
        self.assertEqual(self.request.token_ids.tolist(), original)
        self.visitor.master_client.get_vit_cache_metadata.assert_not_awaited()

    async def test_old_master_falls_back_to_ordinary_schedule(self):
        self.visitor.master_client.get_backend_role_addrs.side_effect = [
            FlexlbResponse.error_response(404),
            FlexlbResponse(
                role_addrs=[self.prefill, self.vit],
                result={"server_status": [self.status]},
            ),
        ]
        self.assertIsNone(await self.visitor.get_master_route_addrs(self.request))
        calls = self.visitor.master_client.get_backend_role_addrs.call_args_list
        self.assertNotIn("selected_vit", calls[1].kwargs)
        self.assertEqual(len(calls), 2)
        self.visitor.master_client.get_vit_cache_metadata.assert_not_awaited()
        self.assertEqual(list(calls[1].kwargs["input_pb"].token_ids), [1, 99, 2])
        self.assertEqual(
            len(calls[1].kwargs["input_pb"].multimodal_inputs.multimodal_inputs), 1
        )
        # Ordinary Schedule may already own/admit this request on main.
        # Do not issue a second admission after retrieving optional hashes.

    async def test_master_cannot_change_the_selected_vit(self):
        self.visitor.master_client.get_backend_role_addrs.side_effect = [
            FlexlbResponse(
                role_addrs=[self.vit], result={"server_status": [self.status]}
            ),
            FlexlbResponse.ok([self.prefill]),
        ]
        with self.assertRaisesRegex(Exception, "changed the selected ViT"):
            await self.visitor.get_master_route_addrs(self.request)
        self.assertFalse(self.request.generate_config.role_addrs)
        self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])
        self.assertEqual(len(self.request.mm_inputs), 1)

    @patch.dict(os.environ, {"DSV4_MOE_STRATEGY": "mega_sm90_se"})
    async def test_stale_vit_reselection_acquires_new_hashes_before_prefill(self):
        self.visitor.cache_key_seed = 12345
        self.visitor.mm_model_config.semantic_mm_token_id = 129264
        new_vit = self.vit.model_copy(update={"ip": "127.0.0.3"})
        new_status = {**self.status, "server_ip": new_vit.ip}
        self.visitor.master_client.get_backend_role_addrs.side_effect = [
            FlexlbResponse(
                role_addrs=[self.vit], result={"server_status": [self.status]}
            ),
            FlexlbResponse.error_response(VIT_ROUTE_STALE_CODE),
            FlexlbResponse(
                role_addrs=[self.prefill, new_vit],
                result={"server_status": [new_status]},
            ),
            FlexlbResponse.ok([self.prefill, new_vit]),
        ]
        keys = multimodal_cache_keys(self.request)
        self.visitor.master_client.get_vit_cache_metadata.side_effect = [
            metadata(keys, [[-10, 11]]),
            metadata(keys, [[31, 32, 33, 34]]),
        ]
        self.assertIsNone(await self.visitor.get_master_route_addrs(self.request))
        retry = self.visitor.master_client.get_backend_role_addrs.call_args_list[2]
        self.assertTrue(retry.kwargs["vit_only"])
        calls = self.visitor.master_client.get_backend_role_addrs.call_args_list
        probe_ids = [calls[index].kwargs["request_id"] for index in (0, 2)]
        for probe_id in probe_ids:
            wire_probe = FlexlbScheduleRequestPB(request_id=probe_id)
            self.assertEqual(
                FlexlbScheduleRequestPB.FromString(
                    wire_probe.SerializeToString()
                ).request_id,
                probe_id,
            )
            self.assertNotEqual(probe_id, self.request.request_id)
        self.assertNotEqual(probe_ids[0], probe_ids[1])
        self.assertEqual(
            [calls[index].kwargs["request_id"] for index in (1, 3)], [123, 123]
        )
        self.assertEqual(self.request.request_id, 123)
        self.assertNotIn("seq_len", retry.kwargs)
        last = self.visitor.master_client.get_backend_role_addrs.call_args.kwargs
        self.assertEqual(last["selected_vit"], new_status)
        from rtp_llm.server.cache_key_routing import get_block_cache_keys

        self.assertEqual(
            last["block_cache_keys"],
            get_block_cache_keys(
                [1, 129264, 129264, 129264, 129264, 2],
                2,
                cache_key_seed=12345,
                multimodal_cache_spans=[(1, [31, 32, 33, 34])],
            ),
        )
        self.assertEqual(last["seq_len"], 6)
        self.assertEqual(
            self.visitor.master_client.get_vit_cache_metadata.call_args.args[0], new_vit
        )
        self.assertEqual(
            self.request.generate_config.role_addrs, [self.prefill, new_vit]
        )
        self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])
        wire = last["input_pb"]
        self.assertEqual(list(wire.token_ids), [1, 99, 2])
        self.assertEqual(len(wire.multimodal_inputs.multimodal_inputs), 1)
        self.assertEqual(
            wire.multimodal_inputs.multimodal_inputs[0].multimodal_url,
            self.request.mm_inputs[0].url,
        )

    async def test_failed_reroute_keeps_generic_request_unchanged(self):
        await self.visitor.get_master_route_addrs(self.request)
        self.visitor.master_client.get_backend_role_addrs.side_effect = [
            FlexlbResponse.error_response(503)
        ]
        response = await self.visitor.get_master_route_addrs(self.request)
        self.assertEqual(response.error_code, 503)
        self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])
        wire = trans_input(self.request)
        self.assertEqual(list(wire.token_ids), [1, 99, 2])
        self.assertEqual(len(wire.multimodal_inputs.multimodal_inputs), 1)
        self.assertEqual(
            wire.multimodal_inputs.multimodal_inputs[0].multimodal_url,
            self.request.mm_inputs[0].url,
        )

    async def test_vit_route_uses_request_timeout(self):
        client = MasterClient(
            host_service=SimpleNamespace(
                get_master_addr=lambda: "master:8000",
                master_vip=SimpleNamespace(domain=""),
            )
        )
        self.request.generate_config.ttft_timeout_ms = 30000
        from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2 import (
            FlexlbScheduleResponsePB,
        )

        client._send_schedule_request = AsyncMock(
            return_value=FlexlbScheduleResponsePB(code=200)
        )
        await client.get_backend_role_addrs(
            [], 2, self.request, 123, cache_affinity_keys=["image"], vit_only=True
        )
        call = client._send_schedule_request.call_args
        self.assertEqual(call.args[1].generate_timeout, 30000)
        self.assertEqual(call.args[2], 30.0)
        self.assertTrue(call.args[1].vit_route_only)
        self.assertEqual(call.args[1].generate_input, b"")
        await client.close()

    async def test_metadata_grpc_failure_and_timeout_are_optional(self):
        class Service(MultimodalRpcServiceServicer):
            async def GetMultimodalHashes(self, request, context):
                if request.keys[0] == "slow":
                    await asyncio.sleep(0.6)
                if request.keys[0] == "ready":
                    return hash_response(["ready"], [[-1, 2]])
                await context.abort(grpc.StatusCode.UNIMPLEMENTED, "old worker")

        server = grpc.aio.server()
        add_MultimodalRpcServiceServicer_to_server(Service(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        address = self.vit.model_copy(update={"grpc_port": port, "http_port": 1})
        client = MasterClient()
        try:
            result = await client.get_vit_cache_metadata(address, ["ready"])
            self.assertEqual(list(result["entries"][0]["feature_hashes"]), [-1, 2])
            self.assertEqual(result["entries"][0]["feature_hashes"].itemsize, 4)
            self.assertIsNone(
                await client.get_vit_cache_metadata(address, ["old-worker"])
            )
            self.assertIsNone(await client.get_vit_cache_metadata(address, ["slow"]))
        finally:
            await client.close()
            await server.stop(0)

    async def test_grpc_cold_hash_waits_before_prefill_and_preserves_errors(self):
        keys = multimodal_cache_keys(self.request)
        self.request.generate_config.mm_timeout_ms = 2000
        payloads, seen_headers = [], []
        self.request.headers = {
            "X-DashScope-Uid": "uid-cold-submit",
            "X-DashScope-Service": "service-cold",
            "Authorization": "must-not-forward",
        }
        reject = False

        class Service(MultimodalRpcServiceServicer):
            async def GetMultimodalHashes(self, request, context):
                payloads.append(request)
                seen_headers.append(dict(context.invocation_metadata()))
                probing = not request.HasField("inputs")
                if probing and reject != "probe":
                    result = MultimodalHashResponsePB(worker_instance="epoch")
                    result.entries.add(key=keys[0], hash_hit=False)
                    return result
                if reject and (probing or reject != "probe"):
                    context.set_trailing_metadata(
                        (
                            (
                                "grpc-status-details-bin",
                                ErrorDetailsPB(
                                    error_code=(
                                        0
                                        if reject == 2
                                        else int(ExceptionType.CONCURRENCY_LIMIT_ERROR)
                                    ),
                                    error_message="full",
                                ).SerializeToString(),
                            ),
                        )
                    )
                    await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "full")
                await asyncio.sleep(0.6)
                return hash_response(keys, [[-10, 11]])

        server = grpc.aio.server()
        add_MultimodalRpcServiceServicer_to_server(Service(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        vit = self.vit.model_copy(update={"grpc_port": port, "http_port": 1})
        status = {**self.status, "grpc_port": port, "http_port": 1}
        client = MasterClient()
        client.get_backend_role_addrs = AsyncMock(
            side_effect=[
                FlexlbResponse(role_addrs=[vit], result={"server_status": [status]}),
                FlexlbResponse.ok([self.prefill, vit]),
            ]
        )
        self.visitor.master_client = client
        try:
            await self.visitor.get_master_route_addrs(self.request)
            self.assertEqual(len(payloads), 2)
            self.assertFalse(payloads[0].HasField("inputs"))
            self.assertEqual(len(payloads[1].inputs.multimodal_inputs), 1)
            self.assertEqual(seen_headers[1]["x-dashscope-uid"], "uid-cold-submit")
            self.assertEqual(seen_headers[1]["x-dashscope-service"], "service-cold")
            self.assertNotIn("authorization", seen_headers[1])
            route = client.get_backend_role_addrs.call_args.kwargs
            self.assertEqual(route["seq_len"], 4)
            self.assertTrue(route["block_cache_keys"])
            self.assertEqual(self.request.token_ids.tolist(), [1, 99, 2])
            reject = True
            with self.assertRaises(FtRuntimeException) as raised:
                await client.get_vit_cache_metadata(vit, keys, input=self.request)
            self.assertEqual(
                raised.exception.exception_type, ExceptionType.CONCURRENCY_LIMIT_ERROR
            )
            reject = "probe"
            previous_calls = len(payloads)
            result = await client.get_vit_cache_metadata(vit, keys, input=self.request)
            self.assertTrue(result["entries"][0]["hash_hit"])
            self.assertEqual(
                [request.HasField("inputs") for request in payloads[previous_calls:]],
                [False, True],
            )
            reject = 2
            with self.assertRaises(FtRuntimeException) as malformed:
                await client.get_vit_cache_metadata(vit, keys, input=self.request)
            self.assertEqual(
                malformed.exception.exception_type, ExceptionType.MM_PROCESS_ERROR
            )
        finally:
            await client.close()
            await server.stop(0)


class MMCacheApiTest(unittest.TestCase):
    def test_submit_on_metadata_miss_returns_hashes_even_with_caches_disabled(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from google.protobuf.json_format import MessageToDict

        from rtp_llm.cpp.model_rpc.model_rpc_client import iter_multimodal_inputs
        from rtp_llm.multimodal.mm_embedding_cache import (
            MMEmbeddingCache,
            MMHashKeyCache,
        )
        from rtp_llm.multimodal.mm_process_engine import MMEmbeddingRes
        from rtp_llm.server.vit_app import register_mm_cache_routes

        item = MultimodalInput(
            "https://example/image",
            1,
            torch.empty(0),
            MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], -1),
        )
        request = GenerateInput(321, torch.tensor([1, 99]), [item], GenerateConfig())
        key = multimodal_cache_keys(request)[0]
        payload = {
            "keys": [key],
            "request_id": 321,
            "timeout_ms": 1234,
            "inputs": [
                MessageToDict(i, preserving_proto_field_name=True)
                for i in iter_multimodal_inputs(request, request.generate_config)
            ],
        }
        engine = SimpleNamespace(
            is_proxy_mode=False,
            _embedding_cache=MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=0),
            _hash_key_cache=MMHashKeyCache(max_bytes=0),
            get_embedding_result=Mock(
                return_value=[
                    MMEmbeddingRes(
                        [], feature_hashes=[torch.tensor([-7, 8], dtype=torch.int32)]
                    )
                ]
            ),
        )
        app = FastAPI()
        register_mm_cache_routes(app, engine)
        with TestClient(app) as client:
            response = client.post(
                "/mm_cache/metadata",
                json=payload,
                headers={
                    "x-DashScope-uID": "uid-http",
                    "X-DashScope-Service": "service-http",
                    "X-DashScope-RequestId": "dash-hash-http",
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            entry = response.json()["entries"][0]
            self.assertTrue(entry["hash_hit"])
            self.assertFalse(entry["embedding_hit"])
            self.assertEqual(entry["feature_hashes"], [-7, 8])
            self.assertEqual(entry["split_size"], [2])
            self.assertNotIn("embeddings", entry)
            call = engine.get_embedding_result.call_args
            self.assertEqual(call.args[0][0].cache_key(), key)
            self.assertEqual(
                call.kwargs,
                {
                    "request_id": 321,
                    "timeout_ms": 1234,
                    "hashes_only": True,
                    "user_id": "uid-http",
                    "service_name": "service-http",
                    "external_request_id": "dash-hash-http",
                    "region": None,
                    "input_inspection_enabled": None,
                },
            )

            engine.get_embedding_result.reset_mock()
            response = client.post(
                "/mm_cache/metadata", json={**payload, "keys": ["wrong-key"]}
            )
            self.assertEqual(response.status_code, 400)
            engine.get_embedding_result.assert_not_called()
            engine.get_embedding_result.side_effect = TimeoutError("timed out")
            self.assertEqual(
                client.post("/mm_cache/metadata", json=payload).status_code, 504
            )
            engine.get_embedding_result.side_effect = FtRuntimeException(
                ExceptionType.CONCURRENCY_LIMIT_ERROR, "full"
            )
            response = client.post("/mm_cache/metadata", json=payload)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(
                response.json()["detail"]["error_code"],
                int(ExceptionType.CONCURRENCY_LIMIT_ERROR),
            )

            # A historical hash hit bypasses submit even when inputs are supplied.
            engine._hash_key_cache.resize(4096)
            engine._hash_key_cache.put(key, [torch.tensor([-7, 8], dtype=torch.int32)])
            engine.get_embedding_result.reset_mock()
            self.assertEqual(
                client.post("/mm_cache/metadata", json=payload).status_code, 200
            )
            engine.get_embedding_result.assert_not_called()

    def test_metadata_endpoint_never_computes_or_waits(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from rtp_llm.multimodal.mm_embedding_cache import (
            MMEmbeddingCache,
            MMHashKeyCache,
        )
        from rtp_llm.server.vit_app import register_mm_cache_routes

        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=4096)
        _, pending = cache.try_acquire("pending")
        _, ready = cache.try_acquire("ready")
        ready.complete((torch.ones(2, 4), None))
        hash_keys = MMHashKeyCache(max_bytes=4096)
        hash_keys.put(
            "ready", [torch.tensor([-11, 12], dtype=torch.int32)], ready.generation
        )
        app = FastAPI()
        register_mm_cache_routes(
            app,
            SimpleNamespace(
                _embedding_cache=cache,
                _hash_key_cache=hash_keys,
                is_proxy_mode=False,
            ),
        )
        with TestClient(app) as client:
            snapshot = client.get("/mm_cache/keys").json()
            self.assertEqual(snapshot["keys"], ["ready"])
            self.assertEqual(snapshot["gpu_embedding_keys"], [])
            self.assertEqual(snapshot["cpu_embedding_keys"], ["ready"])
            result = client.post(
                "/mm_cache/metadata", json={"keys": ["ready", "pending", "absent"]}
            )
            self.assertEqual(result.status_code, 200)
            entries = result.json()["entries"]
            self.assertEqual(entries[0]["feature_hashes"], [-11, 12])
            self.assertEqual([e["hit"] for e in entries], [True, False, False])
            self.assertEqual([e["hash_hit"] for e in entries], [True, False, False])
            self.assertEqual(
                [e["embedding_hit"] for e in entries], [True, False, False]
            )
            self.assertEqual(entries[0]["embedding_tier"], "cpu")
            self.assertFalse(pending.is_done)
            self.assertIsNone(cache.peek("absent"))
            # A byte-bounded index can outgrow the directory response limit.
            # Publish a bounded recent snapshot without evicting cached keys.
            hash_keys.put("recent", [torch.tensor([42], dtype=torch.int32)])
            with patch("rtp_llm.server.vit_app.MM_CACHE_SNAPSHOT_MAX_KEYS", 1):
                snapshot = client.get("/mm_cache/keys")
            self.assertEqual(snapshot.status_code, 200)
            self.assertEqual(snapshot.json()["keys"], ["recent"])
            self.assertEqual(hash_keys.keys(), ["ready", "recent"])
            cache.remove("ready")
            history = client.post(
                "/mm_cache/metadata", json={"keys": ["ready"]}
            ).json()["entries"][0]
            self.assertTrue(history["hash_hit"])
            self.assertFalse(history["embedding_hit"])
            self.assertEqual(history["feature_hashes"], [-11, 12])
            _, embedding_only = cache.try_acquire("embedding-only")
            embedding_only.complete(torch.ones(1))
            snapshot = client.get("/mm_cache/keys").json()
            self.assertEqual(snapshot["keys"], ["ready", "recent"])
            self.assertEqual(snapshot["cpu_embedding_keys"], ["embedding-only"])
            self.assertEqual(
                client.post(
                    "/mm_cache/metadata", json={"keys": ["x"] * 257}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/mm_cache/metadata", json={"keys": ["x" * 4097]}
                ).status_code,
                400,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_rdma_response_keeps_inline_feature_hashes(self):
        from unittest.mock import Mock

        from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MMRdmaSlotPB
        from rtp_llm.multimodal.mm_process_engine import MMEmbeddingRes
        from rtp_llm.multimodal.transport.base import MMOutputTransport
        from rtp_llm.multimodal.transport.rdma.backend import RdmaOutputBackend
        from rtp_llm.server.vit_rpc_server import MultimodalRpcServer
        from rtp_llm.utils.grpc_util import trans_tensor

        exporter = Mock()
        slot = MMRdmaSlotPB(roles=[MMRdmaSlotPB.EMBEDDING])
        slot.rdma_descriptor.lease_id = "handle"
        slot.rdma_descriptor.tensors.add(shape=[2, 4], nbytes=32)
        exporter.export_embedding.return_value = [slot.SerializeToString()]
        hashes = torch.tensor([-4, 5], dtype=torch.int32)
        result = MMEmbeddingRes(
            [torch.ones(2, 4, device="cuda")], feature_hashes=[hashes]
        )
        engine = Mock()
        engine.get_embedding_result.return_value = [result]
        server = MultimodalRpcServer(engine)
        server._transport = MMOutputTransport(RdmaOutputBackend(exporter))
        context = Mock()
        context.time_remaining.return_value = None
        context.invocation_metadata.return_value = []
        response = server.RemoteMultimodalEmbedding(
            MultimodalInputsPB(support_rdma=True), context
        )
        self.assertEqual(
            response.output_rdma_slots[0].rdma_descriptor.lease_id, "handle"
        )
        self.assertEqual(list(response.split_size), [2])
        exporter.export_embedding.assert_called_once()
        context.abort.assert_not_called()
        self.assertTrue(
            torch.equal(trans_tensor(response.multimodal_feature_hash), hashes)
        )
        self.assertFalse(response.HasField("multimodal_embedding"))
        exporter.offer.assert_not_called()
        context.invocation_metadata.return_value = [("x-rtp-rdma-claim", "1")]
        exporter.offer.return_value = True
        offered = server.RemoteMultimodalEmbedding(
            MultimodalInputsPB(support_rdma=True), context
        )
        self.assertTrue(offered.rdma_claim_required)
        exporter.offer.assert_called_once_with(["handle"])
        result.feature_hashes = [torch.tensor([1], dtype=torch.int32)]
        server.RemoteMultimodalEmbedding(MultimodalInputsPB(support_rdma=True), context)
        exporter.release.assert_called_once_with(["handle"])
        context.abort.assert_called_once()


if __name__ == "__main__":
    unittest.main()
