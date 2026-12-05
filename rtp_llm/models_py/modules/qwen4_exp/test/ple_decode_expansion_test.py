"""Exercise large-batch 16-slot Ring PLE execution through PLEExecution (eager & CUDA Graph)."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    PLE_CONV_RING_SIZE,
    PLE_STATE_TAG,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_execution import PLEExecution
from rtp_llm.models_py.modules.qwen4_exp.ple import ple_decode_fusion_triton
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import Qwen4ExpPLELayer


_PAGE = 64
_WIDTH = 10240
_HIDDEN = 2560
_STATE = 9
_PAGES = 3
_BATCHES = (1, 17, 64, 65, 128, 256, 257)


class _FixturePLE(Qwen4ExpPLELayer):
    """Real 10240-dim ring conv/gate geometry without huge CPU embedding tables."""

    def __init__(self):
        nn.Module.__init__(self)
        self.ple_embedding = SimpleNamespace(
            ngram_size=3,
            context_len=2,
            eos_token_id=0,
            supports_prefetch=False,
            lookup_context=lambda _: nullcontext(),
            forward_windows=self._fake_forward_windows,
        )
        self.hc_hidden_size = _WIDTH
        self.hidden_size = _HIDDEN
        self.hc_mult = 4
        self.conv_kernel_size = 4
        self.conv_dilation = 3
        self.short_conv_state_len = _STATE
        self.norm_key = torch.ones(_WIDTH, device="cuda", dtype=torch.bfloat16)
        self.norm_query = torch.ones(_WIDTH, device="cuda", dtype=torch.bfloat16)
        self.norm_conv = torch.ones(_WIDTH, device="cuda", dtype=torch.bfloat16)
        self.norm_eps = 1e-6
        self.conv_weight = torch.full(
            (_WIDTH, 1, 4), 0.125, device="cuda", dtype=torch.bfloat16
        )

    @staticmethod
    def _fake_forward_windows(windows: torch.Tensor) -> torch.Tensor:
        code = (
            (windows[:, 0].clamp_min(0) + 2 * windows[:, 1].clamp_min(0) + windows[:, 2].clamp_min(0))
            % 8
        ).to(torch.bfloat16) * 0.125
        return code[:, None].expand(-1, _HIDDEN).contiguous()

    def _project_key_value(
        self, hyper_states, token_history, embeddings, *, decode=False
    ):
        # embeddings is [B, G, _HIDDEN]; expand cleanly to [B, G, _WIDTH] and [B, G, _HIDDEN].
        key = (hyper_states + embeddings.repeat(1, 1, 4)).contiguous()
        value = embeddings.contiguous()
        return key, value


def _bf16_sample(shape):
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(
        torch.bfloat16
    ) * (1 / 32)


class _RuntimeFixture:
    def __init__(self, batch, width, *, target, graph=False):
        self.batch, self.width = batch, width
        self.target, self.graph = target, graph
        self.layer = _FixturePLE()
        shape = (_PAGES * batch + 1, PLE_CONV_RING_SIZE, _WIDTH)
        self.state = _bf16_sample(shape)
        page_ids = torch.arange(1, shape[0], device="cuda", dtype=torch.int32)
        self.state_table = torch.empty(
            (batch, 2 * _PAGES), device="cuda", dtype=torch.int32
        )[:, ::2]
        self.state_table.copy_(page_ids.view(_PAGES, batch).T)
        self.windows = torch.randint(
            1, 50, (batch, width, 4), device="cuda", dtype=torch.int32
        )
        self.hidden = _bf16_sample((batch, width, _WIDTH))
        self.lengths = torch.empty(batch, dtype=torch.int32, pin_memory=True)
        self.device_lengths = torch.empty(batch, device="cuda", dtype=torch.int32)
        self.update_lengths(62)

        def make_inputs():
            return SimpleNamespace(
                is_prefill=target,
                is_target_verify=target,
                is_cuda_graph=graph,
                is_s_padded=graph,
                input_lengths=torch.full((batch,), width, dtype=torch.int32),
                prefix_lengths=self.lengths if target else torch.empty(0, dtype=torch.int32),
                prefix_lengths_device=self.device_lengths if target else None,
                sequence_lengths=(
                    torch.empty(0, dtype=torch.int32) if target else self.lengths
                ),
                sequence_lengths_plus_1_device=(
                    None if target else self.device_lengths
                ),
                kv_cache_block_id_device=self.state_table,
                kv_cache_block_id=None,
                context_parallel_info=None,
                cache_store_inputs=None,
                cache_store_writer=None,
            )

        self.inputs = {PLE_STATE_TAG: make_inputs()}
        cache = SimpleNamespace(
            get_layer_cache=lambda _layer, _tag: SimpleNamespace(
                tag=PLE_STATE_TAG,
                kv_cache_base=self.state.flatten(1),
                seq_size_per_block=_PAGE,
            )
        )
        self.runtime = PLEExecution({"1": self.layer}, cache, None, 0)

    def update_lengths(self, base):
        values = torch.arange(self.batch, dtype=torch.int32) % 5 + base
        self.lengths.copy_(values)
        self.device_lengths.copy_(values + (0 if self.target else 1), non_blocking=True)

    def forward(self):
        return self.runtime._apply_ple(
            1,
            self.hidden.view(-1, _WIDTH),
            self.windows.view(-1, 4),
            self.inputs,
        ).view_as(self.hidden)

    def reference(self):
        saved = self.state.clone()
        with (
            patch.object(
                ple_decode_fusion_triton, "try_ple_decode_ring_fusion", return_value=None
            ),
            patch.object(
                ple_decode_fusion_triton,
                "try_ple_target_verify_ring_fusion",
                return_value=None,
            ),
        ):
            out = self.forward()
            after = self.state.clone()
        self.state.copy_(saved)
        return out, after


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PLEDecodeExpansionTest(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("SM90 qualification")
        torch.manual_seed(2026)

    @torch.inference_mode()
    def test_large_batch_decode_ring_eager_and_graph_match_fallback(self):
        for batch in _BATCHES:
            for graph in (False, True):
                with self.subTest(batch=batch, graph=graph):
                    fixture = _RuntimeFixture(batch, 1, target=False, graph=graph)
                    if graph and batch > 1:
                        fixture.device_lengths[-1] = 0
                        fixture.state_table[-1].zero_()
                    expected_out, expected_state = fixture.reference()
                    with patch.object(
                        ple_decode_fusion_triton,
                        "try_ple_decode_ring_fusion",
                        wraps=ple_decode_fusion_triton.try_ple_decode_ring_fusion,
                    ) as fused:
                        if graph:
                            saved = fixture.state.clone()
                            fixture.forward()
                            fixture.state.copy_(saved)
                            torch.cuda.synchronize()
                            cg = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(cg):
                                actual_out = fixture.forward()
                            fixture.state.copy_(saved)
                            cg.replay()
                        else:
                            actual_out = fixture.forward()
                        self.assertGreaterEqual(fused.call_count, 1)
                    torch.testing.assert_close(
                        actual_out, expected_out, atol=2e-2, rtol=1e-2
                    )
                    torch.testing.assert_close(
                        fixture.state, expected_state, atol=2e-2, rtol=1e-2
                    )

    @torch.inference_mode()
    def test_large_batch_target_verify_ring_graph_replay_matches_fallback(self):
        for batch, width in ((1, 4), (32, 4), (65, 3), (128, 4), (257, 3)):
            with self.subTest(batch=batch, width=width):
                fixture = _RuntimeFixture(batch, width, target=True, graph=True)
                saved = fixture.state.clone()
                fixture.forward()
                fixture.state.copy_(saved)
                torch.cuda.synchronize()
                with patch.object(
                    ple_decode_fusion_triton,
                    "try_ple_target_verify_ring_fusion",
                    wraps=ple_decode_fusion_triton.try_ple_target_verify_ring_fusion,
                ) as fused:
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        actual_out = fixture.forward()
                    self.assertEqual(fused.call_count, 1)

                for step, base in enumerate((62, 125)):
                    fixture.state.copy_(saved)
                    fixture.update_lengths(base)
                    fixture.hidden.copy_(_bf16_sample(fixture.hidden.shape))
                    fixture.windows.random_(1, 50)
                    if batch > 1:
                        fixture.device_lengths[-1] = 0
                        fixture.state_table[-1].zero_()
                    expected_out, expected_state = fixture.reference()
                    cg.replay()
                    torch.testing.assert_close(
                        actual_out, expected_out, atol=2e-2, rtol=1e-2
                    )
                    torch.testing.assert_close(
                        fixture.state, expected_state, atol=2e-2, rtol=1e-2
                    )


if __name__ == "__main__":
    main()
