from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import PLE_STATE_TAG
from rtp_llm.models_py.model_desc import qwen4_exp
from rtp_llm.models_py.model_desc.test.qwen4_exp.fixtures import (
    _HC,
    _HIDDEN,
    PLERuntimeFixture,
    make_engram_windows,
)
from rtp_llm.models_py.model_desc.test.qwen4_exp.ple_page_reference import (
    _apply_ple as reference_apply_ple,
)


class Qwen4ExpPLEForwardPreparationTest(TestCase):
    def test_each_forward_passes_engram_windows_to_prefetch_and_ple(self):
        model = qwen4_exp.Qwen4ExpModel.__new__(qwen4_exp.Qwen4ExpModel)
        nn.Module.__init__(model)
        model.layer_num = 1
        model.config = SimpleNamespace(
            is_mtp=False,
            num_layers=1,
            special_tokens=SimpleNamespace(eos_token_id=7),
        )
        model.parallelism_config = SimpleNamespace(pp_size=1)
        model.ple_layers = {"0": object()}
        model.layers = [lambda hidden, *args, **kwargs: hidden]
        model.kv_cache = SimpleNamespace(get_layer_cache=lambda *args: object())
        model._try_fp8_hyper_embedding = lambda inputs: None
        model._initial_hyper_states = lambda hidden: hidden
        model._build_attn_meta = lambda *args: None
        model._attention_tag = lambda i: PLE_STATE_TAG
        model._layer_fmha_impl = lambda *args: None
        model.hyper_connection_mixer = lambda hidden: (hidden, None, None)
        model._start_eager_ple_prefetch = Mock(return_value={})
        model._apply_ple = Mock(side_effect=lambda i, hidden, *args, **kwargs: hidden)
        events = []
        model.word_embedding = lambda frame: (
            events.append("embedding") or torch.zeros(frame.input_ids.numel(), _HIDDEN)
        )

        def record_prefetch(*args):
            events.append("prefetch")
            return {}

        model._start_eager_ple_prefetch.side_effect = record_prefetch

        with (
            patch.object(
                qwen4_exp, "prepare_state_cache_inputs", side_effect=lambda a, k: a
            ),
            patch.object(
                qwen4_exp, "prepare_side_cache_store_writers", return_value={}
            ),
            patch.object(qwen4_exp, "publish_layer_side_caches"),
            patch.object(qwen4_exp, "_is_cuda_graph_forward", return_value=False),
        ):
            for prefill in (False, True):
                for tokens in ([1, 2], [3, 4]):
                    with self.subTest(prefill=prefill, tokens=tokens):
                        events.clear()
                        model._start_eager_ple_prefetch.reset_mock()
                        model._apply_ple.reset_mock()
                        windows = make_engram_windows(tokens)
                        frame = SimpleNamespace(
                            input_ids=torch.tensor(tokens),
                            engram_token_windows=windows,
                            attention_inputs={
                                PLE_STATE_TAG: SimpleNamespace(
                                    is_prefill=prefill, is_cuda_graph=False
                                )
                            },
                        )
                        model._forward_with_ple_prefetch(frame, object())
                        self.assertIs(
                            model._start_eager_ple_prefetch.call_args.args[2], windows
                        )
                        self.assertIs(model._apply_ple.call_args.args[2], windows)
                        self.assertEqual(
                            events,
                            ["embedding", "prefetch"]
                            if prefill
                            else ["prefetch", "embedding"],
                        )


class Qwen4ExpPLEPrefetchTest(PLERuntimeFixture, TestCase):
    def test_async_cpu_prefetch_matches_eager_prefill_decode_and_target_verify(self):
        embedding = self._enable_async_cpu_ple()
        device = torch.device("cuda")

        # 1. Prefill
        req0_tokens = [1, 2, 3, 4, 5, 6, 8, 9]
        req1_tokens = [2, 3, 4]
        prefill_windows = torch.cat(
            [make_engram_windows(req0_tokens), make_engram_windows(req1_tokens)], dim=0
        ).to(device)
        hyper = torch.randn(
            len(req0_tokens) + len(req1_tokens),
            _HC * _HIDDEN,
            device=device,
            dtype=torch.bfloat16,
        )
        inputs = self._inputs_by_tag(
            is_prefill=True,
            input_lengths=torch.tensor(
                [len(req0_tokens), len(req1_tokens)], dtype=torch.int32
            ),
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            sequence_lengths=torch.empty(0, dtype=torch.int32),
        )
        before_state = self.state_base.clone()
        expected = reference_apply_ple(
            self.model._ple_execution(), 1, hyper, prefill_windows, inputs
        )
        expected_state = self.state_base.clone()

        self.state_base.copy_(before_state)
        frame = SimpleNamespace(
            input_ids=torch.ones(prefill_windows.shape[0], device=device, dtype=torch.long),
            engram_token_windows=prefill_windows,
        )
        plans = self.model._start_eager_ple_prefetch(frame, inputs)
        self.assertEqual(len(plans[1]), 2)
        self.assertTrue(all(handle is not None for handle in plans[1]))
        actual = self.model._apply_ple(
            1, hyper, prefill_windows, inputs, prefetch=plans[1]
        )
        embedding.finish_prefetch()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(self.state_base, expected_state, atol=0, rtol=0)

        # 2. Target Verify with async CPU prefetch (transaction-free ring update)
        prefixes = (len(req0_tokens), len(req1_tokens))
        query_len = 3
        cand0 = [10, 11, 12]
        cand1 = [5, 6, 8]
        verify_windows = torch.cat(
            [
                make_engram_windows(req0_tokens + cand0, start=prefixes[0], count=query_len),
                make_engram_windows(req1_tokens + cand1, start=prefixes[1], count=query_len),
            ],
            dim=0,
        ).to(device)
        verify_hyper = torch.randn(
            2 * query_len, _HC * _HIDDEN, device=device, dtype=torch.bfloat16
        )
        verify_inputs = self._target_inputs(prefixes, query_len)
        state_before_verify = self.state_base.clone()
        expected_verify = self.model._apply_ple(
            1, verify_hyper, verify_windows, verify_inputs
        )
        expected_state_after_verify = self.state_base.clone()

        self.state_base.copy_(state_before_verify)
        verify_frame = SimpleNamespace(
            input_ids=torch.ones(verify_windows.shape[0], device=device, dtype=torch.long),
            engram_token_windows=verify_windows,
        )
        verify_plans = self.model._start_eager_ple_prefetch(verify_frame, verify_inputs)
        self.assertEqual(len(verify_plans[1]), 1)
        self.assertIsNotNone(verify_plans[1][0])
        actual_verify = self.model._apply_ple(
            1, verify_hyper, verify_windows, verify_inputs, prefetch=verify_plans[1]
        )
        embedding.finish_prefetch()
        torch.testing.assert_close(actual_verify, expected_verify, atol=0, rtol=0)
        torch.testing.assert_close(
            self.state_base, expected_state_after_verify, atol=0, rtol=0
        )

    def test_async_budget_fallback_preserves_prefill_pages(self):
        embedding = self._enable_async_cpu_ple()
        embedding._prefetcher._max_eager_bytes = 1
        windows = torch.cat(
            [make_engram_windows([1, 2, 3]), make_engram_windows([4])], dim=0
        ).to("cuda")
        hyper = torch.randn(4, _HC * _HIDDEN, device="cuda", dtype=torch.bfloat16)
        inputs = self._inputs_by_tag(
            is_prefill=True,
            input_lengths=torch.tensor([3, 1], dtype=torch.int32),
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            sequence_lengths=torch.empty(0, dtype=torch.int32),
        )
        before_state = self.state_base.clone()
        expected = reference_apply_ple(
            self.model._ple_execution(), 1, hyper, windows, inputs
        )
        expected_state = self.state_base.clone()
        self.state_base.copy_(before_state)
        plans = self.model._start_eager_ple_prefetch(
            SimpleNamespace(
                input_ids=torch.ones(4, device="cuda", dtype=torch.long),
                engram_token_windows=windows,
            ),
            inputs,
        )
        self.assertTrue(all(handle is None for handle in plans[1]))
        actual = self.model._apply_ple(1, hyper, windows, inputs, prefetch=plans[1])
        embedding.finish_prefetch()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(self.state_base, expected_state, atol=0, rtol=0)

    def test_async_multimodal_prefetch_uses_eos_and_forward_finally_releases_slots(
        self,
    ):
        embedding = self._enable_async_cpu_ple()
        # Token 1 is masked (-1 -> EOS=7), so req0 semantic stream is [1, -1, 3].
        windows = torch.cat(
            [make_engram_windows([1, -1, 3]), make_engram_windows([4])], dim=0
        ).to("cuda")
        inputs = self._inputs_by_tag(
            is_prefill=True,
            input_lengths=torch.tensor([3, 1], dtype=torch.int32),
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            sequence_lengths=torch.empty(0, dtype=torch.int32),
        )
        frame = SimpleNamespace(
            input_ids=torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.long),
            engram_token_windows=windows,
            attention_inputs=inputs,
        )
        plans = self.model._start_eager_ple_prefetch(frame, inputs)
        history = torch.tensor([[7, 1, 7, 3]], device="cuda", dtype=torch.long)
        expected = (
            embedding._gather_torch(embedding.hashed_ids(history, 3).cpu())
            .squeeze(0)
            .to("cuda")
        )
        torch.testing.assert_close(
            embedding.consume_prefetch(plans[1][0]), expected, atol=0, rtol=0
        )
        with patch.object(
            self.model,
            "_forward_with_ple_prefetch",
            side_effect=RuntimeError("before consume"),
        ):
            with self.assertRaisesRegex(RuntimeError, "before consume"):
                self.model.forward(frame)
        self.assertFalse(embedding._prefetcher._active_slots)


if __name__ == "__main__":
    main()
