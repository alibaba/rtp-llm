import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch

_SAMPLING_PATH = Path(__file__).parents[1] / "draft_sampling.py"
_SPEC = importlib.util.spec_from_file_location("draft_sampling", _SAMPLING_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


class DraftSamplingTest(unittest.TestCase):
    def test_sanitize_temperatures_handles_invalid_and_do_sample(self):
        temps = torch.tensor([0.0, -1.0, float("nan"), float("inf"), 0.8])
        sanitized = _MODULE.sanitize_draft_temperatures(temps)
        self.assertTrue(
            torch.allclose(sanitized, torch.tensor([1e-6, 1.0, 1.0, 1.0, 0.8]))
        )

        greedy = _MODULE.sanitize_draft_temperatures(temps, do_sample=False)
        self.assertTrue(torch.allclose(greedy, torch.full((5,), 1e-6)))

        mixed = _MODULE.sanitize_draft_temperatures(
            torch.tensor([0.5, 0.7]),
            do_sample=torch.tensor([True, False]),
        )
        self.assertTrue(torch.allclose(mixed, torch.tensor([0.5, 1e-6])))

    def test_softcap_valid_vocab_and_d2t(self):
        logits = torch.tensor([[10.0, -10.0, 0.5, float("-inf")]])
        capped = _MODULE.apply_logit_softcap(logits[:, :2], 5.0)
        self.assertAlmostEqual(capped[0, 0].item(), 5.0 * math.tanh(2.0), places=5)

        masked = _MODULE.apply_valid_vocab_mask(torch.ones((2, 5)), 3)
        self.assertTrue(torch.isneginf(masked[:, 3:]).all())

        mapped = _MODULE.map_draft_to_target_tokens(
            torch.tensor([[0, 2], [1, 3]], dtype=torch.int32),
            torch.tensor([100, 101, 102, 103], dtype=torch.int32),
        )
        self.assertEqual(mapped.tolist(), [[100, 102], [101, 103]])

    def test_dflash_draft_probabilities_and_sample_from_logits(self):
        logits = torch.tensor([[1.0, 4.0, 2.0, -1.0], [3.0, 0.0, 1.0, 2.0]])
        greedy_probs = _MODULE.dflash_draft_probabilities(logits, stochastic=False)
        self.assertEqual(greedy_probs.argmax(dim=-1).tolist(), [1, 0])
        self.assertEqual(greedy_probs[0, 1].item(), 1.0)

        topk_probs = _MODULE.dflash_draft_probabilities(
            logits, stochastic=True, temperature=0.5, top_k=2, top_p=0.95
        )
        self.assertTrue(
            torch.allclose(topk_probs.sum(dim=-1), torch.ones(2), atol=1e-5)
        )
        # Outside top-2 logits should receive exact zero probability.
        self.assertEqual(topk_probs[0, 0].item(), 0.0)
        self.assertEqual(topk_probs[0, 3].item(), 0.0)

        toks, probs, is_pm = _MODULE.sample_from_logits(logits, point_mass_greedy=True)
        self.assertTrue(is_pm)
        self.assertIsNone(probs)
        self.assertEqual(toks.tolist(), [1, 0])

        gen = torch.Generator(device="cpu").manual_seed(7)
        toks_s, probs_s, is_pm_s = _MODULE.sample_from_logits(
            logits,
            temperature=torch.tensor([0.8, 0.5]),
            do_sample=torch.tensor([True, True]),
            generator=gen,
        )
        self.assertFalse(is_pm_s)
        self.assertEqual(tuple(probs_s.shape), (2, 4))
        self.assertEqual(toks_s.dtype, torch.int32)

    def test_dspark_markov_sampling_threads_anchor_and_d2t(self):
        # B=2, gamma=3, V=4
        base_logits = torch.zeros((2, 3, 4), dtype=torch.float32)
        markov_w1 = torch.eye(6, 4, dtype=torch.float32)
        markov_w2 = torch.zeros((4, 4), dtype=torch.float32)
        # Transition preferences (mapped target token -> next draft token):
        # prev=0 -> draft=2; prev=1 -> draft=3; prev=2 -> draft=1; prev=3 -> draft=0
        markov_w2[2, 0] = 5.0
        markov_w2[1, 2] = 5.0
        markov_w2[3, 1] = 5.0
        markov_w2[0, 3] = 5.0
        anchors = torch.tensor([0, 3], dtype=torch.int32)

        d2t_small = torch.tensor([2, 3, 1, 4], dtype=torch.int32)
        out = _MODULE.run_dspark_markov_sampling(
            base_logits,
            anchors,
            markov_w1,
            markov_w2,
            point_mass_greedy=True,
            d2t_map=d2t_small,
        )
        # Row 0: anchor=0 -> draft 2 -> d2t[2]=1 -> draft 3 -> d2t[3]=4 -> draft 0 -> d2t[0]=2
        # Row 1: anchor=3 -> draft 0 -> d2t[0]=2 -> draft 1 -> d2t[1]=3 -> draft 0 -> d2t[0]=2
        self.assertTrue(out.token_ids_are_point_mass)
        self.assertIsNone(out.draft_probs)
        self.assertEqual(out.draft_tokens.tolist(), [[1, 4, 2], [2, 3, 2]])

        # Stochastic / non-point-mass fallback with temperatures=None emits dense probs.
        out_dense = _MODULE.run_dspark_markov_sampling(
            base_logits,
            anchors,
            markov_w1,
            markov_w2,
            temperatures=None,
            do_sample=False,
            point_mass_greedy=False,
            d2t_map=d2t_small,
            sampler_fn=lambda p: p.argmax(dim=-1),
        )
        self.assertFalse(out_dense.token_ids_are_point_mass)
        self.assertEqual(tuple(out_dense.draft_probs.shape), (2, 3, 4))

    def test_sample_from_logits_tensor_params_and_top_k_top_p_filtering(self):
        logits = torch.tensor(
            [[1.0, 0.9, -10.0, -20.0], [0.2, 2.0, 1.5, -5.0]], dtype=torch.float32
        )
        gen = torch.Generator(device="cpu").manual_seed(11)

        # Tensor temperature must NOT skip top_k/top_p filtering.
        toks_k1, probs_k1, pm_k1 = _MODULE.sample_from_logits(
            logits,
            temperature=torch.tensor([1.0, 1.0]),
            top_k=1,
            top_p=1.0,
            do_sample=True,
            generator=gen,
        )
        self.assertFalse(pm_k1)
        self.assertEqual(toks_k1.tolist(), [0, 1])
        self.assertTrue(
            torch.equal(
                probs_k1,
                torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
            )
        )

        # 1D tensor top_k / top_p / do_sample must not trigger tensor bool ambiguity.
        toks_tk, probs_tk, pm_tk = _MODULE.sample_from_logits(
            logits,
            temperature=None,
            top_k=torch.tensor([1, 2], dtype=torch.int32),
            do_sample=True,
            generator=gen,
        )
        self.assertFalse(pm_tk)
        self.assertEqual(toks_tk[0].item(), 0)
        torch.testing.assert_close(
            probs_tk[1:2],
            _MODULE.dflash_draft_probabilities(logits[1:2], stochastic=True, top_k=2),
        )

        # Heterogeneous per-row temperature, top_k, top_p match dflash_draft_probabilities.
        _, probs_het, _ = _MODULE.sample_from_logits(
            logits,
            temperature=0.8,
            top_k=torch.tensor([3, 0], dtype=torch.int32),
            top_p=torch.tensor([0.7, 1.0]),
            do_sample=True,
            generator=gen,
        )
        torch.testing.assert_close(
            probs_het[0:1],
            _MODULE.dflash_draft_probabilities(
                logits[0:1], stochastic=True, temperature=0.8, top_k=3, top_p=0.7
            ),
        )
        torch.testing.assert_close(
            probs_het[1:2],
            _MODULE.dflash_draft_probabilities(
                logits[1:2], stochastic=True, temperature=0.8, top_k=0, top_p=1.0
            ),
        )

        # [B * gamma, V] expansion from [B] and [B, 1] tensors.
        expanded_logits = logits.repeat_interleave(3, dim=0)
        toks_exp, probs_exp, _ = _MODULE.sample_from_logits(
            expanded_logits,
            temperature=torch.tensor([[0.6], [1.2]]),
            top_k=torch.tensor([1, 2], dtype=torch.int32),
            top_p=torch.tensor([1.0, 0.9]),
            do_sample=torch.tensor([True, True]),
            generator=gen,
        )
        self.assertEqual(tuple(toks_exp.shape), (6,))
        self.assertEqual(toks_exp[:3].tolist(), [0, 0, 0])
        expected_r1 = _MODULE.dflash_draft_probabilities(
            logits[1:2], stochastic=True, temperature=1.2, top_k=2, top_p=0.9
        )
        for row in range(3, 6):
            torch.testing.assert_close(probs_exp[row : row + 1], expected_r1)

        # Mixed greedy/stochastic rows via do_sample tensor and 0.0 temperature tensor.
        toks_mix, probs_mix, pm_mix = _MODULE.sample_from_logits(
            logits,
            temperature=torch.tensor([0.0, 0.8]),
            top_k=torch.tensor([0, 2], dtype=torch.int32),
            do_sample=torch.tensor([True, True]),
            generator=gen,
        )
        self.assertFalse(pm_mix)
        self.assertEqual(toks_mix[0].item(), 0)
        self.assertEqual(probs_mix[0].tolist(), [1.0, 0.0, 0.0, 0.0])

        toks_mix2, probs_mix2, _ = _MODULE.sample_from_logits(
            logits,
            temperature=torch.tensor([0.8, 0.8]),
            do_sample=torch.tensor([False, True]),
            generator=gen,
        )
        self.assertEqual(toks_mix2[0].item(), 0)
        self.assertEqual(probs_mix2[0].tolist(), [1.0, 0.0, 0.0, 0.0])

        # Empty 0-row batch and mismatched length validation.
        empty_t, empty_p, empty_pm = _MODULE.sample_from_logits(
            torch.empty((0, 4)),
            temperature=torch.empty((0,)),
            top_k=torch.empty((0,), dtype=torch.int32),
            do_sample=True,
        )
        self.assertFalse(empty_pm)
        self.assertEqual(tuple(empty_t.shape), (0,))
        self.assertEqual(tuple(empty_p.shape), (0, 4))

        with self.assertRaises(ValueError):
            _MODULE.sample_from_logits(
                expanded_logits, temperature=torch.tensor([0.8, 0.9, 1.0, 1.1])
            )

    def test_dflash_draft_probabilities_min_temperature_parity_with_cpp(self):
        # Matches C++ SpeculativeSampler.cc (kMinDraftTemperature = 1.0e-6f).
        logits = torch.tensor([[1.0, 1.00001, 0.5, -1.0]], dtype=torch.float32)
        probs_tiny = _MODULE.dflash_draft_probabilities(logits, temperature=1e-9)
        probs_floor = _MODULE.dflash_draft_probabilities(logits, temperature=1e-6)
        torch.testing.assert_close(probs_tiny, probs_floor, rtol=0.0, atol=0.0)

        probs_denorm = _MODULE.dflash_draft_probabilities(logits, temperature=1e-45)
        self.assertTrue(torch.isfinite(probs_denorm).all())
        torch.testing.assert_close(probs_denorm, probs_floor, rtol=0.0, atol=0.0)

    def test_sanitize_temperatures_zero_d_and_broadcast_do_sample(self):
        temps = torch.tensor([0.4, 0.7, 0.9, 1.2], dtype=torch.float32)

        torch.testing.assert_close(
            _MODULE.sanitize_draft_temperatures(temps, torch.tensor(True)),
            temps,
        )
        torch.testing.assert_close(
            _MODULE.sanitize_draft_temperatures(temps, torch.tensor(False)),
            torch.full((4,), 1e-6),
        )
        torch.testing.assert_close(
            _MODULE.sanitize_draft_temperatures(temps, torch.tensor([False])),
            torch.full((4,), 1e-6),
        )
        torch.testing.assert_close(
            _MODULE.sanitize_draft_temperatures(temps[:1], torch.tensor(False)),
            torch.full((1,), 1e-6),
        )
        torch.testing.assert_close(
            _MODULE.sanitize_draft_temperatures(
                temps.unsqueeze(-1), torch.tensor([True, False, True, False])
            ),
            torch.tensor([[0.4], [1e-6], [0.9], [1e-6]]),
        )
        torch.testing.assert_close(
            _MODULE.sanitize_draft_temperatures(
                temps, torch.tensor([[True], [False], [True], [False]])
            ),
            torch.tensor([0.4, 1e-6, 0.9, 1e-6]),
        )

        # Incompatible shapes still fail fast.
        with self.assertRaises(RuntimeError):
            _MODULE.sanitize_draft_temperatures(temps, torch.tensor([True, False]))

        # None temperatures + 0-D bool tensor across batch_size > 1.
        resolved = _MODULE._resolve_step_temperatures(
            None, torch.tensor(False), 4, torch.device("cpu")
        )
        torch.testing.assert_close(resolved, torch.full((4, 1), 1e-6))

        # run_dspark_markov_sampling with 0-D do_sample tensor and batch_size > 1.
        out = _MODULE.run_dspark_markov_sampling(
            torch.zeros((3, 2, 4), dtype=torch.float32),
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.eye(4, 3, dtype=torch.float32),
            torch.eye(4, 3, dtype=torch.float32),
            do_sample=torch.tensor(True),
            point_mass_greedy=False,
        )
        self.assertFalse(out.token_ids_are_point_mass)
        self.assertEqual(tuple(out.draft_tokens.shape), (3, 2))
        self.assertEqual(tuple(out.draft_probs.shape), (3, 2, 4))


if __name__ == "__main__":
    unittest.main()
