"""CUDA Graph capture/replay, padded fake-row safety, and _target_head_graph tests for Ring PLE."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    PLE_CONV_RING_SIZE,
    PLE_STATE_TAG,
)
from rtp_llm.models_py.model_desc.test.qwen4_exp.fixtures import (
    _HC,
    _HIDDEN,
    PLERuntimeFixture,
    make_engram_windows,
)


class Qwen4ExpPLEGraphTest(PLERuntimeFixture, TestCase):
    def test_eager_dp_target_cuda_skips_fake_rows_and_preserves_row0(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        device = torch.device("cuda")
        self._move_ple_to_cuda(device)
        for all_fake in (False, True):
            self.state_blocks[0].zero_()
            if all_fake:
                self.state_blocks[1].zero_()
            self.state_base.normal_()
            before_state = self.state_base.clone()
            inputs = self._target_inputs((0, 0 if all_fake else self._PAGE - 1), 3)
            for item in inputs.values():
                item.is_s_padded = True
            hyper = torch.randn(6, _HC * _HIDDEN, device=device, dtype=torch.bfloat16)
            windows = torch.cat(
                [
                    make_engram_windows([4, 5, 6], device=device),
                    make_engram_windows([8, 9, 10], device=device),
                ],
                dim=0,
            )
            output = self.model._apply_ple(1, hyper, windows, inputs)
            torch.testing.assert_close(output[:3], hyper[:3], rtol=0, atol=0)
            if all_fake:
                torch.testing.assert_close(output, hyper, rtol=0, atol=0)
                torch.testing.assert_close(
                    self.state_base, before_state, rtol=0, atol=0
                )
            else:
                self.assertFalse(torch.equal(self.state_base, before_state))
                torch.testing.assert_close(
                    self.state_base[0], before_state[0], rtol=0, atol=0
                )

    def test_target_graph_batch64_replay_handles_live_prefixes_and_padded_rows(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Graph replay")
        device = torch.device("cuda")
        self._move_ple_to_cuda(device)
        batch, query_len = 64, 4
        self.state_base = torch.randn(
            batch * 3 + 1,
            PLE_CONV_RING_SIZE * _HC * _HIDDEN,
            device=device,
            dtype=torch.bfloat16,
        )
        self.model.kv_cache.layers[PLE_STATE_TAG].kv_cache_base = self.state_base
        self.state_blocks = (
            torch.arange(1, batch * 3 + 1, device=device, dtype=torch.int32)
            .view(batch, 3)
            .contiguous()
        )
        inputs = self._target_inputs((self._PAGE,) * batch, query_len)
        for value in inputs.values():
            value.is_cuda_graph = True
            value.is_s_padded = True
        windows = torch.randint(
            1, 7, (batch, query_len, 4), device=device, dtype=torch.int32
        )
        hyper = torch.randn(
            batch, query_len, _HC * _HIDDEN, device=device, dtype=torch.bfloat16
        )
        self.model._apply_ple(1, hyper.flatten(0, 1), windows.flatten(0, 1), inputs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = self.model._apply_ple(
                1, hyper.flatten(0, 1), windows.flatten(0, 1), inputs
            )

        pool = self._state_pool_view()
        state_len = self.ple.short_conv_state_len
        for step in range(3):
            hyper.normal_()
            windows.random_(1, 7)
            self.state_base.normal_()
            live_prefixes = torch.tensor(
                [
                    0 if b >= batch - 4 else (self._PAGE - 1 + (b + step) % 3)
                    for b in range(batch)
                ],
                device=device,
                dtype=torch.int32,
            )
            inputs[PLE_STATE_TAG].prefix_lengths_device.copy_(live_prefixes)
            self.state_blocks[-4:].zero_()
            pool_before = self.state_base.clone()

            init_states = []
            for b in range(batch):
                p = int(live_prefixes[b])
                st = torch.zeros(
                    state_len, _HC * _HIDDEN, device=device, dtype=torch.bfloat16
                )
                if p > 0:
                    for k in range(state_len):
                        pos = p - state_len + k
                        if pos >= 0:
                            blk = int(self.state_blocks[b, pos // self._PAGE])
                            if blk > 0:
                                st[k] = pool[blk, pos & (PLE_CONV_RING_SIZE - 1)]
                init_states.append(st)
            expected_delta, expected_normed = self._target_baseline(
                hyper, windows, torch.stack(init_states)
            )
            expected_out = hyper + expected_delta
            expected_out[-4:] = hyper[-4:]

            graph.replay()
            torch.testing.assert_close(actual.view_as(hyper), expected_out)
            torch.testing.assert_close(
                self.state_base[0], pool_before[0], rtol=0, atol=0
            )
            for b in (0, 1, batch - 5):
                p = int(live_prefixes[b])
                for j in range(query_len):
                    pos = p + j
                    blk = int(self.state_blocks[b, pos // self._PAGE])
                    torch.testing.assert_close(
                        pool[blk, pos & (PLE_CONV_RING_SIZE - 1)],
                        expected_normed[b, j],
                    )

    def test_cuda_graph_hooks_activate_target_head_graph_without_ple_transactions(self):
        head_graph = Mock()
        head_graph.enabled = True
        target_reduce = Mock()
        self.model._target_head_graph = head_graph
        self.model._target_reduce = target_reduce
        self.assertFalse(self.model.requires_speculative_target_commit())
        self.assertEqual(self.model.cuda_graph_engram_window_size(), 4)
        inputs = SimpleNamespace(
            attention_inputs=self._target_inputs((self._PAGE, self._PAGE), 4)
        )
        self.model.on_cuda_graph_warmup(inputs)
        self.model.on_cuda_graph_capture(2, inputs)
        target_reduce.finish_graph_capture.assert_called_once_with()
        self.model.on_cuda_graph_replay(2, inputs)
        head_graph.activate.assert_called_once_with(2)

    def test_decode_cuda_graph_with_cpu_uva_updates_ring_and_skips_padded_rows(self):
        self._enable_async_cpu_ple()
        device = torch.device("cuda")
        pool = self._state_pool_view()
        self.state_base.normal_()
        initial_pool = self.state_base.clone()

        windows = torch.tensor(
            [[5, 2, -1, -1], [6, 3, -1, -1]], dtype=torch.int32, device=device
        )
        hyper = torch.randn(2, _HC * _HIDDEN, dtype=torch.bfloat16, device=device)
        inputs = self._inputs_by_tag(
            is_prefill=False,
            input_lengths=torch.tensor([3, 8], dtype=torch.int32).pin_memory(),
            prefix_lengths=torch.empty(0, dtype=torch.int32).pin_memory(),
            sequence_lengths=torch.tensor([3, 8], dtype=torch.int32).pin_memory(),
        )
        sequence_plus_one = torch.tensor([4, 9], dtype=torch.int32, device=device)
        inputs[PLE_STATE_TAG].is_cuda_graph = True
        inputs[PLE_STATE_TAG].is_s_padded = True
        inputs[PLE_STATE_TAG].sequence_lengths_plus_1_device = sequence_plus_one

        def check_replay(positions):
            self.ple.ple_embedding._graph_gather_required = False
            ref_pool = initial_pool.view(-1, PLE_CONV_RING_SIZE, _HC * _HIDDEN)
            for b, pos in enumerate(positions):
                if pos <= 0:
                    torch.testing.assert_close(got[b], hyper[b], rtol=0, atol=0)
                    continue
                state_len = self.ple.short_conv_state_len
                st = torch.zeros(
                    1, state_len, _HC * _HIDDEN, device=device, dtype=torch.bfloat16
                )
                for k in range(state_len):
                    tap_pos = pos - state_len + k
                    if tap_pos >= 0:
                        tap_blk = int(self.state_blocks[b, tap_pos // self._PAGE])
                        if tap_blk > 0:
                            st[0, k] = ref_pool[
                                tap_blk, tap_pos & (PLE_CONV_RING_SIZE - 1)
                            ]
                delta, normed = self._target_baseline(
                    hyper[b : b + 1].unsqueeze(1),
                    windows[b : b + 1].unsqueeze(1),
                    st,
                )
                torch.testing.assert_close(got[b], hyper[b] + delta[0, 0])
                w_blk = int(self.state_blocks[b, pos // self._PAGE])
                torch.testing.assert_close(
                    pool[w_blk, pos & (PLE_CONV_RING_SIZE - 1)], normed[0, 0]
                )
            torch.testing.assert_close(
                self.state_base[0], initial_pool[0], rtol=0, atol=0
            )

        self.model._apply_ple(1, hyper, windows, inputs)
        self.state_base.copy_(initial_pool)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = self.model._apply_ple(1, hyper, windows, inputs)

        self.state_base.copy_(initial_pool)
        graph.replay()
        check_replay([3, 8])

        self.state_base.copy_(initial_pool)
        windows[:, 0].add_(1)
        hyper.add_(0.125)
        graph.replay()
        check_replay([3, 8])

        self.state_base.copy_(initial_pool)
        sequence_plus_one.copy_(torch.tensor([9, 0], dtype=torch.int32, device=device))
        self.state_blocks[0, 1] = 7
        self.state_blocks[1].zero_()
        graph.replay()
        check_replay([8, -1])

        self.assertTrue(
            all(shard.device.type == "cpu" for shard in self.ple.ple_embedding.shards)
        )
        self.assertEqual(
            self.ple.ple_embedding.resource_usage()["eager_retained_bytes"], 0
        )

    def test_unsupported_cp_graph_prefill_negative_prefix_and_pd_fail_fast(self):
        for field, value, error in (
            ("prefix_lengths", torch.tensor([-1, 0], dtype=torch.int32), "prefix"),
            ("context_parallel_info", object(), "context parallelism"),
            ("is_cuda_graph", True, "CUDA Graph"),
            ("cache_store_inputs", object(), "PD"),
        ):
            with self.subTest(field=field):
                inputs = self._inputs_by_tag(
                    is_prefill=True,
                    input_lengths=torch.tensor([1, 1], dtype=torch.int32),
                    prefix_lengths=torch.zeros(2, dtype=torch.int32),
                    sequence_lengths=torch.empty(0, dtype=torch.int32),
                )
                setattr(inputs[PLE_STATE_TAG], field, value)
                with self.assertRaisesRegex(RuntimeError, error):
                    self.model._apply_ple(
                        1,
                        torch.randn(2, _HC * _HIDDEN, dtype=torch.bfloat16),
                        torch.full((2, 4), 1, dtype=torch.int32),
                        inputs,
                    )


if __name__ == "__main__":
    main()
