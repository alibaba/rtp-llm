"""Token-Owning-Page 16-slot ring PLE cache verification suite."""

import random
from types import SimpleNamespace
from unittest import TestCase, main

import torch
from torch import nn

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    PLE_CONV_RING_SIZE,
    PLE_STATE_TAG,
)
from rtp_llm.models_py.model_desc import qwen4_exp
from rtp_llm.models_py.model_desc.test.qwen4_exp.fixtures import (
    _EPS,
    _HC,
    _HIDDEN,
    PLERuntimeFixture,
    make_engram_windows,
)
from rtp_llm.models_py.model_desc.test.qwen4_exp.ple_page_reference import (
    _apply_ple as reference_apply_ple,
)
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
)


def _build_qwen4_geometry_ple(page_size: int, num_blocks: int = 32, seed: int = 19):
    """Build a small-width PLE layer with real Qwen4 conv geometry (K=4, D=3, S=9)."""
    torch.manual_seed(seed)
    hc_hidden = _HC * _HIDDEN
    embedding = Qwen4ExpNGramEmbedding(
        [torch.randn(32, 2, dtype=torch.bfloat16)],
        torch.tensor([7, 11], dtype=torch.long),
        torch.tensor([0, 7], dtype=torch.long),
        torch.tensor([3, 5, 7], dtype=torch.long),
        ngram_size=3,
        eos_token_id=9,
    )
    ple = Qwen4ExpPLELayer(
        embedding,
        torch.randn(hc_hidden, 4, dtype=torch.bfloat16),
        torch.randn(_HIDDEN, 4, dtype=torch.bfloat16),
        torch.randn(hc_hidden, 1, 4, dtype=torch.bfloat16) * 0.25,
        torch.randn(hc_hidden, dtype=torch.bfloat16),
        torch.randn(hc_hidden, dtype=torch.bfloat16),
        torch.randn(hc_hidden, dtype=torch.bfloat16),
        hc_mult=_HC,
        hidden_size=_HIDDEN,
        conv_kernel_size=4,
        norm_eps=_EPS,
    )
    state_base = torch.zeros(
        num_blocks, PLE_CONV_RING_SIZE * hc_hidden, dtype=torch.bfloat16
    )

    class _Cache:
        def __init__(self):
            self.layers = {
                PLE_STATE_TAG: SimpleNamespace(
                    tag=PLE_STATE_TAG,
                    kv_cache_base=state_base,
                    seq_size_per_block=page_size,
                )
            }

        def get_layer_cache(self, layer_idx, tag):
            return self.layers[tag]

    model = qwen4_exp.Qwen4ExpModel.__new__(qwen4_exp.Qwen4ExpModel)
    nn.Module.__init__(model)
    model.ple_layers = nn.ModuleDict({"1": ple})
    model.kv_cache = _Cache()
    model.layer_num = 2
    model.config = SimpleNamespace(
        is_mtp=False,
        num_layers=2,
        special_tokens=SimpleNamespace(eos_token_id=9),
    )
    model.parallelism_config = SimpleNamespace(
        pp_size=1,
        prefill_cp_config=SimpleNamespace(
            is_enabled=lambda: False, is_prefill_enabled=lambda: False
        ),
    )
    return model, ple, state_base


class Qwen4ExpPLECacheTest(PLERuntimeFixture, TestCase):
    def test_eager_dp_fake_target_rows_preserve_pool_and_identity(self):
        self.state_base.normal_()
        before_state = self.state_base.clone()
        self.state_blocks.zero_()
        inputs = self._target_inputs((0, 0), 3)
        for item in inputs.values():
            item.is_s_padded = True
        hyper = torch.randn(6, _HC * _HIDDEN, dtype=torch.bfloat16)
        windows = torch.full((6, 4), -1, dtype=torch.int32)
        output = self.model._apply_ple(1, hyper, windows, inputs)
        torch.testing.assert_close(output, hyper, rtol=0, atol=0)
        torch.testing.assert_close(self.state_base, before_state, rtol=0, atol=0)

    def test_eager_dp_target_updates_only_live_rows_and_preserves_row0(self):
        prefixes = (self._PAGE, self._PAGE - 1)
        initial_state = self._seed_target_history(prefixes)
        windows = torch.stack(
            [
                make_engram_windows([1, 2, 3, 4, 5, 6], start=3, count=3),
                make_engram_windows([2, 3, 4, 8, 9, 10], start=3, count=3),
            ],
            dim=0,
        )
        hyper = torch.randn(2, 3, _HC * _HIDDEN, dtype=torch.bfloat16)
        expected, normed = self._target_baseline(hyper, windows, initial_state)
        before_state = self.state_base.clone()
        self.state_blocks[0].zero_()
        inputs = self._target_inputs((0, prefixes[1]), 3)
        for item in inputs.values():
            item.is_s_padded = True
        output = self.model._apply_ple(
            1, hyper.flatten(0, 1), windows.flatten(0, 1), inputs
        ).view_as(hyper)
        torch.testing.assert_close(output[0], hyper[0], rtol=0, atol=0)
        torch.testing.assert_close(output[1], hyper[1] + expected[1])
        pool = self._state_pool_view()
        for j in range(3):
            pos = prefixes[1] + j
            block = int(self.state_blocks[1, pos // self._PAGE])
            torch.testing.assert_close(
                pool[block, pos & (PLE_CONV_RING_SIZE - 1)], normed[1, j]
            )
        torch.testing.assert_close(self.state_base[0], before_state[0], rtol=0, atol=0)

    def test_eager_dp_target_still_rejects_missing_live_pages(self):
        self.state_blocks[1].zero_()
        self.state_blocks[0, 0] = 0
        inputs = self._target_inputs((1, 0), 3)
        for item in inputs.values():
            item.is_s_padded = True
        before_state = self.state_base.clone()
        with self.assertRaisesRegex(RuntimeError, "unallocated"):
            self.model._apply_ple(
                1,
                torch.randn(6, _HC * _HIDDEN, dtype=torch.bfloat16),
                torch.full((6, 4), 1, dtype=torch.int32),
                inputs,
            )
        torch.testing.assert_close(self.state_base, before_state, rtol=0, atol=0)

    def test_decode_rejects_an_unallocated_current_page(self):
        inputs = self._inputs_by_tag(
            is_prefill=False,
            input_lengths=torch.tensor([self._PAGE, 1], dtype=torch.int32),
            prefix_lengths=torch.empty(0, dtype=torch.int32),
            sequence_lengths=torch.tensor([self._PAGE, 1], dtype=torch.int32),
        )
        inputs[PLE_STATE_TAG].kv_cache_block_id_device = self.state_blocks.clone()
        inputs[PLE_STATE_TAG].kv_cache_block_id_device[0, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "unallocated"):
            self.model._apply_ple(
                1,
                torch.randn(2, _HC * _HIDDEN, dtype=torch.bfloat16),
                torch.full((2, 4), 1, dtype=torch.int32),
                inputs,
            )

    def test_target_verify_rejects_ring_overflow(self):
        model, ple, _ = _build_qwen4_geometry_ple(page_size=64)
        self.assertEqual(ple.short_conv_state_len, 9)
        blocks = torch.tensor([[1, 2]], dtype=torch.int32)
        inputs = {
            PLE_STATE_TAG: self._side_inputs(
                True,
                torch.tensor([8], dtype=torch.int32),
                torch.tensor([10], dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
                blocks,
            )
        }
        inputs[PLE_STATE_TAG].is_target_verify = True
        with self.assertRaisesRegex(RuntimeError, "16-slot ring capacity"):
            model._apply_ple(
                1,
                torch.randn(8, _HC * _HIDDEN, dtype=torch.bfloat16),
                torch.full((8, 4), 1, dtype=torch.int32),
                inputs,
            )

    def test_cross_page_boundary_and_random_rejection_stress_matches_unspeculated(self):
        """Verification Matrix #1: cross-page MTP-3 + random rejection bit-exact parity."""
        rng = random.Random(2026)
        for page_size, start_prefixes in (
            (8, (5, 6, 7, 8, 9, 14, 15)),
            (64, (61, 62, 63, 64, 65, 126, 127)),
        ):
            with self.subTest(page_size=page_size):
                for init_len in start_prefixes:
                    model, ple, _ = _build_qwen4_geometry_ple(
                        page_size=page_size, num_blocks=40, seed=100 + init_len
                    )
                    blocks = torch.arange(1, 17, dtype=torch.int32).view(1, 16)
                    accepted_tokens = [rng.randint(1, 20) for _ in range(init_len)]
                    accepted_hypers = [
                        torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16)
                        for _ in range(init_len)
                    ]
                    prefill_inputs = {
                        PLE_STATE_TAG: self._side_inputs(
                            True,
                            torch.tensor([init_len], dtype=torch.int32),
                            torch.tensor([0], dtype=torch.int32),
                            torch.empty(0, dtype=torch.int32),
                            blocks,
                        )
                    }
                    model._apply_ple(
                        1,
                        torch.stack(accepted_hypers, dim=0),
                        make_engram_windows(accepted_tokens),
                        prefill_inputs,
                    )

                    observed_outputs = []
                    for round_idx in range(8):
                        prefix = len(accepted_tokens)
                        query_len = 4
                        draft_tokens = [rng.randint(1, 20) for _ in range(query_len)]
                        draft_hypers = [
                            torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16)
                            for _ in range(query_len)
                        ]
                        verify_win = make_engram_windows(
                            accepted_tokens + draft_tokens, start=prefix, count=query_len
                        )
                        verify_inputs = {
                            PLE_STATE_TAG: self._side_inputs(
                                True,
                                torch.tensor([query_len], dtype=torch.int32),
                                torch.tensor([prefix], dtype=torch.int32),
                                torch.empty(0, dtype=torch.int32),
                                blocks,
                            )
                        }
                        verify_inputs[PLE_STATE_TAG].is_target_verify = True
                        got_verify = model._apply_ple(
                            1,
                            torch.stack(draft_hypers, dim=0),
                            verify_win,
                            verify_inputs,
                        )
                        accept_len = (round_idx % 4) + 1
                        accepted_tokens.extend(draft_tokens[:accept_len])
                        accepted_hypers.extend(draft_hypers[:accept_len])
                        observed_outputs.append((prefix, got_verify[:accept_len]))

                        if round_idx == 3:
                            dec_pos = len(accepted_tokens)
                            dec_tok = rng.randint(1, 20)
                            dec_hyper = torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16)
                            dec_win = make_engram_windows(
                                accepted_tokens + [dec_tok], start=dec_pos, count=1
                            )
                            dec_inputs = {
                                PLE_STATE_TAG: self._side_inputs(
                                    False,
                                    torch.tensor([dec_pos], dtype=torch.int32),
                                    torch.empty(0, dtype=torch.int32),
                                    torch.tensor([dec_pos], dtype=torch.int32),
                                    blocks,
                                )
                            }
                            got_dec = model._apply_ple(
                                1, dec_hyper.unsqueeze(0), dec_win, dec_inputs
                            )
                            accepted_tokens.append(dec_tok)
                            accepted_hypers.append(dec_hyper)
                            observed_outputs.append((dec_pos, got_dec))

                    full_hyper = torch.stack(accepted_hypers, dim=0).unsqueeze(0)
                    full_win = make_engram_windows(accepted_tokens)
                    full_out, _ = ple.prefill_ring(
                        full_hyper, full_win, page_size, add_residual=True
                    )
                    full_out = full_out.squeeze(0)
                    for pos, got in observed_outputs:
                        torch.testing.assert_close(
                            got,
                            full_out[pos : pos + got.shape[0]],
                            rtol=0,
                            atol=0,
                        )

    def test_prefix_reuse_after_cross_page_mtp_rejection_has_zero_contamination(self):
        """Verification Matrix #2: Req A crosses page 64 via MTP-3 with rejection; Req B reuses prefix."""
        page_size = 64
        model, ple, _ = _build_qwen4_geometry_ple(
            page_size=page_size, num_blocks=32, seed=42
        )
        blocks_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        rng = random.Random(77)

        tokens_a = [rng.randint(1, 25) for _ in range(62)]
        hypers_a = [torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16) for _ in range(62)]
        model._apply_ple(
            1,
            torch.stack(hypers_a),
            make_engram_windows(tokens_a),
            {
                PLE_STATE_TAG: self._side_inputs(
                    True,
                    torch.tensor([62], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.empty(0, dtype=torch.int32),
                    blocks_a,
                )
            },
        )
        cand1 = [rng.randint(1, 25) for _ in range(4)]
        hyp1 = [torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16) for _ in range(4)]
        inp1 = {
            PLE_STATE_TAG: self._side_inputs(
                True,
                torch.tensor([4], dtype=torch.int32),
                torch.tensor([62], dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
                blocks_a,
            )
        }
        inp1[PLE_STATE_TAG].is_target_verify = True
        model._apply_ple(
            1,
            torch.stack(hyp1),
            make_engram_windows(tokens_a + cand1, start=62, count=4),
            inp1,
        )
        tokens_a.extend(cand1[:2])
        hypers_a.extend(hyp1[:2])
        self.assertEqual(len(tokens_a), 64)

        cand2 = [rng.randint(1, 25) for _ in range(4)]
        hyp2 = [torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16) for _ in range(4)]
        inp2 = {
            PLE_STATE_TAG: self._side_inputs(
                True,
                torch.tensor([4], dtype=torch.int32),
                torch.tensor([64], dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
                blocks_a,
            )
        }
        inp2[PLE_STATE_TAG].is_target_verify = True
        model._apply_ple(
            1,
            torch.stack(hyp2),
            make_engram_windows(tokens_a + cand2, start=64, count=4),
            inp2,
        )

        suffix_b = [rng.randint(1, 25) for _ in range(20)]
        hyp_b = [torch.randn(_HC * _HIDDEN, dtype=torch.bfloat16) for _ in range(20)]
        blocks_b = torch.tensor([[1, 10, 11, 12]], dtype=torch.int32)
        got_b = model._apply_ple(
            1,
            torch.stack(hyp_b),
            make_engram_windows(tokens_a + suffix_b, start=64, count=20),
            {
                PLE_STATE_TAG: self._side_inputs(
                    True,
                    torch.tensor([20], dtype=torch.int32),
                    torch.tensor([64], dtype=torch.int32),
                    torch.empty(0, dtype=torch.int32),
                    blocks_b,
                )
            },
        )
        full_b, _ = ple.prefill_ring(
            torch.stack(hypers_a + hyp_b).unsqueeze(0),
            make_engram_windows(tokens_a + suffix_b),
            page_size,
            add_residual=True,
        )
        torch.testing.assert_close(got_b, full_b.squeeze(0)[64:], rtol=0, atol=0)

    def test_page_aligned_and_non_page_aligned_chunked_prefill_match_bulk(self):
        """Verification Matrix #3: page-aligned AND non-page-aligned chunked prefill."""
        for page_size, chunks in (
            (8, (8, 8, 8, 8)),
            (8, (5, 6, 13, 3, 5)),
            (64, (30, 34, 20, 44, 11)),
        ):
            with self.subTest(page_size=page_size, chunks=chunks):
                model, ple, _ = _build_qwen4_geometry_ple(
                    page_size=page_size, num_blocks=24, seed=31
                )
                total = sum(chunks)
                ids = list(range(1, total + 1))
                hyper = torch.randn(total, _HC * _HIDDEN, dtype=torch.bfloat16)
                blocks = torch.arange(1, 13, dtype=torch.int32).view(1, 12)
                offset = 0
                got_parts = []
                for length in chunks:
                    win = make_engram_windows(ids, start=offset, count=length)
                    inputs = {
                        PLE_STATE_TAG: self._side_inputs(
                            True,
                            torch.tensor([length], dtype=torch.int32),
                            torch.tensor([offset], dtype=torch.int32),
                            torch.empty(0, dtype=torch.int32),
                            blocks,
                        )
                    }
                    got_parts.append(
                        model._apply_ple(1, hyper[offset : offset + length], win, inputs)
                    )
                    offset += length
                full_out, _ = ple.prefill_ring(
                    hyper.unsqueeze(0),
                    make_engram_windows(ids),
                    page_size,
                    add_residual=True,
                )
                torch.testing.assert_close(
                    torch.cat(got_parts, dim=0), full_out.squeeze(0), rtol=0, atol=0
                )

    def test_multimodal_prompt_tail_through_prefill_decode_and_mtp3(self):
        """Verification Matrix #4: semantic IDs and -1 masked visual tokens end-to-end."""
        model, ple, _ = _build_qwen4_geometry_ple(page_size=8, num_blocks=16, seed=99)
        blocks = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        prompt = [3, 4, 21, 22, -1, -1, 5, 6, 21, -1]
        dec_toks = [11, 12, 13]
        mtp_toks = [14, 15, 16, 17]
        all_toks = prompt + dec_toks + mtp_toks
        all_hyper = torch.randn(len(all_toks), _HC * _HIDDEN, dtype=torch.bfloat16)

        got_p = model._apply_ple(
            1,
            all_hyper[: len(prompt)],
            make_engram_windows(all_toks, start=0, count=len(prompt)),
            {
                PLE_STATE_TAG: self._side_inputs(
                    True,
                    torch.tensor([len(prompt)], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.empty(0, dtype=torch.int32),
                    blocks,
                )
            },
        )
        got_d = []
        pos = len(prompt)
        for _ in range(len(dec_toks)):
            got_d.append(
                model._apply_ple(
                    1,
                    all_hyper[pos : pos + 1],
                    make_engram_windows(all_toks, start=pos, count=1),
                    {
                        PLE_STATE_TAG: self._side_inputs(
                            False,
                            torch.tensor([pos], dtype=torch.int32),
                            torch.empty(0, dtype=torch.int32),
                            torch.tensor([pos], dtype=torch.int32),
                            blocks,
                        )
                    },
                )
            )
            pos += 1
        v_inputs = {
            PLE_STATE_TAG: self._side_inputs(
                True,
                torch.tensor([len(mtp_toks)], dtype=torch.int32),
                torch.tensor([pos], dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
                blocks,
            )
        }
        v_inputs[PLE_STATE_TAG].is_target_verify = True
        got_v = model._apply_ple(
            1,
            all_hyper[pos : pos + len(mtp_toks)],
            make_engram_windows(all_toks, start=pos, count=len(mtp_toks)),
            v_inputs,
        )
        expected, _ = ple.prefill_ring(
            all_hyper.unsqueeze(0),
            make_engram_windows(all_toks),
            8,
            add_residual=True,
        )
        torch.testing.assert_close(
            torch.cat([got_p, *got_d, got_v], dim=0),
            expected.squeeze(0),
            rtol=0,
            atol=0,
        )

    def test_prefill_matches_independent_page_oracle(self):
        windows = torch.cat(
            [
                make_engram_windows([1, 2, 3, 4, 5, 6, 8, 9, 10]),
                make_engram_windows([2, 3]),
            ],
            dim=0,
        )
        hyper = torch.randn(11, _HC * _HIDDEN, dtype=torch.bfloat16)
        inputs = self._inputs_by_tag(
            is_prefill=True,
            input_lengths=torch.tensor([9, 2], dtype=torch.int32),
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            sequence_lengths=torch.empty(0, dtype=torch.int32),
        )
        before = self.state_base.clone()
        expected = reference_apply_ple(
            self.model._ple_execution(), 1, hyper, windows, inputs
        )
        expected_state = self.state_base.clone()
        self.state_base.copy_(before)
        actual = self.model._apply_ple(1, hyper, windows, inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.state_base, expected_state, rtol=0, atol=0)


if __name__ == "__main__":
    main()
