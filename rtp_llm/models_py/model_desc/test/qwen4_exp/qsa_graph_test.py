from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import INDEXER_ROPE_POS_TAG
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_position_state import (
    QSAPositionState,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_selection import (
    select_qsa_paged_tokens,
)
from rtp_llm.models_py.model_desc.test.qwen4_exp.qsa_fixtures import QSARuntimeFixture


class Qwen4ExpQSAGraphTest(QSARuntimeFixture, TestCase):
    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_target_mrope_replay_reads_live_cu_and_layer_history_and_restores_undo(
        self,
    ):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("SM120 is required")
        batch, count = 3, 12
        positions = torch.arange(count * 3, device="cuda", dtype=torch.int32)
        prefixes = torch.tensor([6, 3, 9], device="cuda", dtype=torch.int32)
        cu = torch.arange(0, count + 1, 4, device="cuda", dtype=torch.int32)
        table = torch.arange(1, batch * 2 + 1, device="cuda", dtype=torch.int32).view(
            batch, 2
        )
        history = torch.randint(2048, (7, 24), device="cuda", dtype=torch.int32)
        self.rope_config.dim = 64
        self.rope_config.mrope_dim1 = self.rope_config.mrope_dim2 = 11
        self.rope_config.mrope_dim3 = 10

        def context(target, pool):
            return SimpleNamespace(
                main_inputs=SimpleNamespace(
                    is_prefill=True,
                    is_target_verify=target,
                    is_cuda_graph=True,
                    prefix_lengths_device=prefixes,
                    cu_seqlens_device=cu,
                    combo_position_ids=positions,
                ),
                position_state_cache=SimpleNamespace(
                    tag=INDEXER_ROPE_POS_TAG, kv_cache_base=pool, seq_size_per_block=8
                ),
                position_state_inputs=SimpleNamespace(kv_cache_block_id_device=table),
            )

        def evaluate(ctx):
            state = QSAPositionState(ctx, ratio=4)
            current = state.rope(self.rope_config)
            group = state.rope(self.rope_config, group=True)
            state.stage()
            staged = state.pool.clone()
            state.rollback()
            return (*current, *group, state.geometry.slots, state.undo_slots, staged)

        candidate, reference = history.clone(), history.clone()
        target, ordinary = context(True, candidate), context(False, reference)
        evaluate(target)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = evaluate(target)
        for boundaries in ([0, 4, 8, 12], [0, 3, 3, 7], [0, 0, 2, 2], [0, 0, 0, 0]):
            cu.copy_(torch.tensor(boundaries, device="cuda"))
            positions.random_(4096)
            history.random_(4096)
            candidate.copy_(history)
            reference.copy_(history)
            graph.replay()
            # Non-target graph execution exercises the prior PyTorch geometry
            # and separate snapshot/store path for the same device buffers.
            with patch(
                "rtp_llm.models_py.kernels.cuda.qsa.position_state.try_snapshot_and_store_positions",
                side_effect=AssertionError("target writer used in prefill"),
            ):
                expected = evaluate(ordinary)
            for output, baseline in zip(actual, expected):
                torch.testing.assert_close(output, baseline, rtol=0, atol=0)
            torch.testing.assert_close(reference, history, rtol=0, atol=0)
            torch.testing.assert_close(candidate, history, rtol=0, atol=0)

        # High multi-axis coordinates expose BF16 differences if a reciprocal
        # changes PyTorch's division by a non-power-of-two scale.
        self.rope_config.scale = 2.3
        positions.random_(1 << 23)
        for output, baseline in zip(evaluate(target), evaluate(ordinary)):
            torch.testing.assert_close(output, baseline, rtol=0, atol=0)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for draft graph replay")
    def test_draft_graph_replays_ragged_lengths_and_new_pages(self):
        for lanes in (1, 2, 3, 4):
            with self.subTest(lanes=lanes):
                self._check_draft_graph_replay(lanes)

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_paged_topk_prevalidated_path_replays_new_lengths(self):
        device = torch.device("cuda")
        logits = torch.tensor([[0.5, 2.0, 1.0]], device=device)
        lengths = torch.tensor([9], dtype=torch.int32, device=device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            select_qsa_paged_tokens(
                logits,
                lengths,
                compress_ratio=4,
                token_budget=8,
                validate_lengths=False,
            )
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = select_qsa_paged_tokens(
                logits,
                lengths,
                compress_ratio=4,
                token_budget=8,
                validate_lengths=False,
            )
        logits.copy_(torch.tensor([[3.0, 0.5, 2.0]], device=device))
        lengths.copy_(torch.tensor([12], dtype=torch.int32, device=device))
        graph.replay()
        expected = select_qsa_paged_tokens(
            logits,
            lengths,
            compress_ratio=4,
            token_budget=8,
        )
        torch.testing.assert_close(replayed, expected)


if __name__ == "__main__":
    main()
