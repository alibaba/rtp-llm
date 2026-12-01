import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.triton_kernels import linear_replay


class QwenReplayPrepareTest(unittest.TestCase):
    @torch.inference_mode()
    def test_graph_matches_unfused_replay_including_every_state_write(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            self.skipTest("SM120 required")
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(ssm_dtype=dtype):
                self._compare_replays(dtype)

    def _compare_replays(self, dtype):
        torch.manual_seed(3851)
        steps, heads, value_heads, dim = 4, 8, 24, 128
        channels = (2 * heads + value_heads) * dim
        blocks, slots = 6, 2
        bf16 = torch.bfloat16

        def rand(*shape, dtype=torch.float32):
            return torch.randn(shape, dtype=dtype, device="cuda") * 0.1

        # Both states are views into a pitched physical cache page, as in the model.
        conv_bytes = 3 * channels * 2
        ssm_bytes = (
            value_heads * dim * dim * torch.empty((), dtype=dtype).element_size()
        )
        storage = torch.zeros(
            blocks, conv_bytes + ssm_bytes, device="cuda", dtype=torch.uint8
        )
        storage[:, :conv_bytes].view(bf16).normal_(std=0.1)
        storage[:, conv_bytes:].view(dtype).normal_(std=0.1)
        logs = dict(
            k=rand(slots, steps, heads, dim),
            u=rand(slots, steps, value_heads, dim),
            g=rand(slots, steps, value_heads, 1),
            conv_inputs=rand(slots, steps, channels, dtype=bf16),
        )
        weights = rand(4, channels, dtype=bf16).t()
        alog, bias = rand(value_heads), rand(value_heads)
        qkv = rand(3 * steps, channels, dtype=bf16)
        q, k, v = qkv.split((heads * dim, heads * dim, value_heads * dim), dim=-1)
        gate = rand(3 * steps, value_heads, dtype=bf16)
        beta = torch.empty_like(gate)
        metadata = torch.zeros((6, 3), device="cuda", dtype=torch.int32)
        metadata[0].fill_(-1)

        def bind(rows):
            pages = storage.clone()
            cache = SimpleNamespace(
                **{name: tensor.clone() for name, tensor in logs.items()}
            )
            ssm = (
                pages[:, conv_bytes:].view(dtype).reshape(blocks, value_heads, dim, dim)
            )
            conv = pages[:, :conv_bytes].view(bf16).reshape(blocks, 3, channels)
            replay = linear_replay.LinearReplay(
                weights, alog, bias, ssm, conv, cache, group_id=0, vector_gate=False
            )
            inputs = SimpleNamespace(
                slot_ids=metadata[0, :rows],
                state_read_block_ids=metadata[1:2, :rows],
                active_block_ids=metadata[2:3, :rows],
                prev_accept_lengths=metadata[3, :rows],
                history_valid_lengths=metadata[4, :rows],
                init_kinds=metadata[5, :rows],
                history_log_banks=torch.zeros(rows, device="cuda", dtype=torch.int32),
            )

            def forward():
                return replay.projected(
                    *(x[: rows * steps] for x in (q, k, v, gate, beta)),
                    replay_inputs=inputs,
                )

            return forward, [pages, *vars(cache).values()]

        # An extra inactive request selects the unfused production path. The two
        # live requests use the same projections, pool geometry and metadata.
        fast, fast_states = bind(2)
        reference, reference_states = bind(3)
        joined = linear_replay._prepare_qwen_replay_kernel
        with patch.object(linear_replay, "_prepare_qwen_replay_kernel") as launches:
            launches.__getitem__.side_effect = joined.__getitem__
            fast()
            reference()
            self.assertEqual(launches.__getitem__.call_count, 1)
        torch.cuda.synchronize()
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        with torch.cuda.graph(graphs[0]):
            actual = fast()
        with torch.cuda.graph(graphs[1]):
            expected = reference()

        for slot, source, dest, accepted, valid, init in (
            ([0, 1], [1, -1], [3, 4], [0, 0], [0, 0], [1, 2]),
            ([0, 1], [3, 4], [3, 5], [1, 4], [4, 4], [0, 0]),
            ([1, 0], [5, 3], [5, 3], [3, 2], [4, 4], [0, 0]),
            ([0, -1], [3, -1], [3, -1], [2, 0], [4, 0], [0, 1]),
        ):
            metadata[:, :2].copy_(
                metadata.new_tensor([slot, source, dest, accepted, valid, init])
            )
            for tensor in (qkv, gate, beta):
                tensor.normal_(std=0.1)
            for graph in graphs:
                graph.replay()
            for observed, original in zip(
                [actual, *fast_states], [expected[: 2 * steps], *reference_states]
            ):
                torch.testing.assert_close(
                    observed.view(torch.uint8),
                    original.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )


if __name__ == "__main__":
    unittest.main()
