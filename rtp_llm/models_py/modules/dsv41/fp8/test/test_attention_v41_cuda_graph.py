"""Replay V4.1 state writes, index scoring and candidate filtering on CUDA.

Run only on an idle GPU. The test mutates both token positions and input
features between replays, comparing the emitted keys/selections with eager.
"""

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.dsv41.attn_type import (
    CSA_KV,
    CSA_STATE,
    DECODER_SWA_KV,
    HCA_KV,
    INDEXER_KV,
    SWA_KV,
)
from rtp_llm.models_py.modules.dsv41.fp8.attention_v41 import AttentionV41FP8


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AttentionV41CudaGraphTest(unittest.TestCase):
    def test_real_verify_metadata_construction_and_replay(self):
        for batch, width in ((1, 1), (7, 3), (64, 6)):
            with self.subTest(batch=batch, width=width):
                self._check_metadata_graph(batch, width)

    def _check_metadata_graph(self, batch, width):
        from rtp_llm.models_py.modules.dsv41.decode.forward import (
            build_metadata_eager,
            decode_metadata_compress_ratios,
        )
        from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplConfigFP8,
            DSv4DecodeFmhaImplFP8,
        )

        device = torch.device("cuda")
        args = SimpleNamespace(
            v41_config={"kv_source_layer_ids": [2, 8, 14, 20]},
            compress_ratios=[0, 0, 2, 1],
            n_layers=4,
            max_seq_len=256,
            window_size=128,
            head_dim=512,
            index_topk=512,
        )
        specs = {
            SWA_KV: (256, 128, 3),
            DECODER_SWA_KV: (140, 128, 3),
            CSA_KV: (64, 128, 3),
            HCA_KV: (128, 128, 3),
            INDEXER_KV: (128, 128, 3),
            CSA_STATE: (8, 128, 3),
        }
        inputs = SimpleNamespace(
            is_target_verify=True,
            is_packed_target_verify=False,
            input_lengths=torch.full((batch,), width),
            prefix_lengths=torch.arange(batch, dtype=torch.int32, device=device) * 3
            + 1,
            kv_cache_kernel_block_id_device_by_group=[
                torch.arange(batch * 3, dtype=torch.int32, device=device).reshape(
                    batch, 3
                )
                + 1
                for _ in specs
            ],
        )
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import TaggedAttentionInputs

        common = vars(inputs).copy()
        tables = common.pop("kv_cache_kernel_block_id_device_by_group")
        inputs = TaggedAttentionInputs(
            {
                tag: SimpleNamespace(**common, kv_cache_kernel_block_id_device=table)
                for tag, table in zip(specs, tables)
            }
        )
        for tagged in inputs.values():
            tagged.prefix_lengths_device = tagged.prefix_lengths
            # Device-only graph preparation deliberately leaves host values
            # untouched. They must not become the replay position source.
            tagged.prefix_lengths = torch.full((batch,), -123, dtype=torch.int32)
        config = DSv4DecodeFmhaImplConfigFP8(
            max_batch_size=batch,
            q_len=width,
            window_size=128,
            head_dim=512,
            max_seq_len=256,
            compress_ratios=decode_metadata_compress_ratios(args),
            index_topk=512,
            paged_pool_specs=specs,
            group_tags=list(specs),
        )
        impl = DSv4DecodeFmhaImplFP8(config, device, inputs)
        meta = impl.metadata
        self.assertEqual(meta.slot_mapping_compressed, {})
        self.assertEqual(set(meta.pool_block_tables), set(specs))
        self.assertIsNot(
            meta.sched_meta_cache, meta.decoder_swa_metadata.sched_meta_cache
        )
        impl.prepare_cuda_graph(inputs, valid_request_count=1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            impl.prepare_in_graph(inputs)
            captured_positions = meta.position_ids.clone()
            captured_slots = meta.swa_global_slots.clone()
            captured_decoder_slots = meta.decoder_swa_metadata.swa_global_slots.clone()
            captured_valid = meta.valid_requests.clone()
        graph.replay()
        torch.testing.assert_close(
            captured_valid, torch.arange(batch, device=device) < 1
        )
        validity_ptr = meta.valid_requests.data_ptr()
        self.assertIs(meta.decoder_swa_metadata.valid_requests, meta.valid_requests)
        original_input_lengths = inputs.input_lengths.clone()
        cases = ((3, batch), (129, batch // 2), (256 - width, 0), (9, batch))
        for i, (offset, live_requests) in enumerate(cases):
            starts = [(offset + row) % (257 - width) for row in range(batch)]
            inputs.prefix_lengths_device.copy_(
                torch.tensor(starts, dtype=torch.int32, device=device)
            )
            for table in tables:
                table.add_(1)
            if i % 2:
                count = impl.cuda_graph_valid_request_count_device
                count.fill_(live_requests)
                impl.prepare_cuda_graph(inputs, valid_request_count_device=count)
            else:
                impl.prepare_cuda_graph(inputs, valid_request_count=live_requests)
            graph.replay()
            self.assertEqual(meta.valid_requests.data_ptr(), validity_ptr)
            torch.testing.assert_close(
                captured_valid,
                torch.arange(batch, device=device) < live_requests,
            )
            # Selection validity must not shorten the six-query MTP span or
            # change positions/slots for either live or padded requests.
            torch.testing.assert_close(inputs.input_lengths, original_input_lengths)
            eager = build_metadata_eager(
                args,
                inputs,
                device,
                specs,
                kv_cache=SimpleNamespace(group_tags=list(specs)),
                fp8_kv_cache=True,
            )
            torch.testing.assert_close(captured_positions, eager.position_ids)
            torch.testing.assert_close(captured_slots, eager.swa_global_slots)
            torch.testing.assert_close(
                captured_decoder_slots, eager.decoder_swa_metadata.swa_global_slots
            )
            self.assertFalse(torch.equal(captured_slots, captured_decoder_slots))
            torch.testing.assert_close(
                captured_positions.view(batch, width),
                inputs.prefix_lengths_device[:, None]
                + torch.arange(width, device=device, dtype=torch.int32),
            )

    def test_compression_indexing_and_candidates_replay(self):
        device = torch.device("cuda")
        B, S, dim = 2, 6, 32
        attn = AttentionV41FP8.__new__(AttentionV41FP8)
        torch.nn.Module.__init__(attn)
        attn.layer_id = attn.kv_source_layer_id = attn.index_source_layer_id = 2
        attn.is_index_source = attn.is_kv_source = True
        attn.compress_ratio = 2
        attn.head_dim, attn.rope_head_dim = 512, 64
        attn.index_head_dim, attn.index_n_heads, attn.index_topk = 128, 4, 4
        attn.eps = 1e-6
        attn._rope_max_seq_len = 64
        attn._cp_ctx = None
        attn.v41_config = {
            "candidate_source_layer_id": 2,
            "candidate_topk_blocks": 2,
            "candidate_block_size": 4,
        }
        attn._shared_attention = {"layers": {2: attn}}
        torch.manual_seed(817)
        attn.global_wkv = (
            torch.randn(512, dim, device=device, dtype=torch.bfloat16) * 0.1
        )
        attn.global_wgate = (
            torch.randn(512, dim, device=device, dtype=torch.bfloat16) * 0.1
        )
        attn.global_norm = torch.ones(512, device=device, dtype=torch.bfloat16)
        attn.index_wk = (
            torch.randn(128, 512, device=device, dtype=torch.bfloat16) * 0.05
        )
        attn.index_k_norm = torch.ones(128, device=device, dtype=torch.bfloat16)
        attn.index_weights = (
            torch.randn(4, dim, device=device, dtype=torch.bfloat16) * 0.1
        )
        attn.index_wq = torch.nn.Linear(
            16, 4 * 128, bias=False, device=device, dtype=torch.bfloat16
        )
        attn.freqs_cis = torch.polar(
            torch.ones(64, 32, device=device), torch.randn(64, 32, device=device)
        )
        pools = {
            CSA_KV: torch.zeros(3, 64 * 288, device=device, dtype=torch.uint8),
            INDEXER_KV: torch.zeros(3, 128 * 68, device=device, dtype=torch.uint8),
            CSA_STATE: torch.zeros(3, 8 * 1024, device=device, dtype=torch.float32),
        }
        attn._pool_spec = {
            CSA_KV: (torch.uint8, 288),
            INDEXER_KV: (torch.uint8, 68),
            CSA_STATE: (torch.float32, 1024),
        }
        attn._kv_cache = SimpleNamespace(
            seq_size_per_block=128,
            get_seq_size_per_block=lambda tag: 128,
            get_kernel_seq_size_per_block=lambda tag: 128,
            kernel_seq_size_per_block=128,
            group_tags=[CSA_KV, INDEXER_KV, CSA_STATE],
            get_layer_cache=lambda layer, region: SimpleNamespace(
                kv_cache_base=pools[region]
            ),
        )
        attn._block_tables_by_type = {
            region: torch.tensor([[1], [2]], device=device, dtype=torch.int32)
            for region in pools
        }
        x = torch.randn(B, S, dim, device=device, dtype=torch.bfloat16)
        qr = torch.randn(B, S, 16, device=device, dtype=torch.bfloat16)
        starts = torch.tensor([10, 18], device=device)
        positions = (starts[:, None] + torch.arange(S, device=device)).reshape(-1)
        req = torch.arange(B, device=device).repeat_interleave(S)

        def forward():
            attn._begin_forward()
            attn._produce_global_decode(x, positions, req, starts)
            topk = attn._select_indices_decode(x, qr, positions)
            return (
                attn._shared_attention["global"][2].keys.clone(),
                topk.clone(),
                attn._shared_attention["candidates"].clone(),
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward()
        for offset in (1, 6):
            x.normal_()
            qr.normal_()
            starts.copy_(torch.tensor([10 + offset, 18 + offset], device=device))
            positions.copy_(
                (starts[:, None] + torch.arange(S, device=device)).reshape(-1)
            )
            for pool in pools.values():
                pool.zero_()
            expected = forward()
            for pool in pools.values():
                pool.zero_()
            graph.replay()
            torch.cuda.synchronize()
            for actual, reference in zip(captured, expected):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
