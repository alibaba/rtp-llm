import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.utils import legacy_mqa


class LegacyMQATest(unittest.TestCase):
    def wheel(self, version):
        return SimpleNamespace(
            __version__=version,
            fp8_mqa_logits=Mock(),
            fp8_paged_mqa_logits=Mock(),
            get_paged_mqa_logits_metadata=Mock(),
        )

    def test_restored_api_selects_legacy_metadata_even_with_mx_present(self):
        wheel = self.wheel("2.8.2")
        wheel.get_legacy_paged_mqa_logits_metadata = Mock()
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            for block_kv in (32, 64, 128):
                self.assertIs(
                    legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", block_kv),
                    wheel.get_legacy_paged_mqa_logits_metadata,
                )
            self.assertTrue(legacy_mqa.supports_legacy_mqa(wheel, "cuda"))

    def test_older_compatible_wheel_uses_original_getter(self):
        wheel = self.wheel("2.8.0+cu130")
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            self.assertIs(
                legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", 64),
                wheel.get_paged_mqa_logits_metadata,
            )
            for block_kv in (32, 128, 256):
                self.assertIsNone(
                    legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", block_kv)
                )
            self.assertTrue(legacy_mqa.supports_legacy_mqa(wheel, "cuda"))

    def test_unpaired_wheels_cannot_run_legacy_kernels(self):
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            for version in ("2.8.1", "2.8.2", "unknown"):
                wheel = self.wheel(version)
                self.assertIsNone(
                    legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", 64)
                )
                self.assertFalse(legacy_mqa.supports_legacy_mqa(wheel, "cuda"))
            wheel.get_legacy_paged_mqa_logits_metadata = Mock()
            del wheel.fp8_paged_mqa_logits
            self.assertIsNone(legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda"))

    def test_paged_abi_preserves_row_order_for_speculative_queries(self):
        for major, version, next_n, heads, expected_next_n, one_dim in (
            (10, "2.8.2", 3, 64, 3, False),
            (9, "2.8.2", 3, 64, 1, False),
            (9, "2.8.2", 2, 64, 2, False),
            (10, "2.1.1", 2, 64, 1, True),
            (10, "2.2.0", 3, 64, 1, False),
            (10, "2.2.0", 2, 64, 2, False),
            (10, "2.2.0", 2, 128, 1, False),
            (10, "2.3.0", 2, 128, 1, False),
            (10, "2.4.2", 3, 64, 3, False),
        ):
            wheel = self.wheel(version)
            wheel.get_num_sms = Mock(return_value=5)
            getter = wheel.get_paged_mqa_logits_metadata
            if version == "2.8.2":
                wheel.get_legacy_paged_mqa_logits_metadata = getter
            q = torch.arange(2 * next_n * heads).reshape(2, next_n, heads, 1)
            lengths = torch.arange(2 * next_n).reshape(2, next_n) + 250
            tables = torch.tensor([[7, 3], [9, 12]])
            cache = torch.empty(1, 64)
            weights = torch.zeros(2 * next_n, heads)
            expected_q_shape = (
                2 * next_n // expected_next_n,
                expected_next_n,
                heads,
                1,
            )
            expected_lengths = (
                lengths.reshape(-1) if one_dim else lengths.reshape(-1, expected_next_n)
            )
            with self.subTest(major=major, version=version), patch.object(
                legacy_mqa, "_cuda_major", return_value=major
            ):
                legacy_mqa.paged_legacy_scores(
                    wheel, getter, q, cache, weights, lengths, tables, 385
                )
                (
                    q_in,
                    cache_in,
                    weights_in,
                    lengths_in,
                    tables_in,
                    metadata_in,
                    width,
                ) = wheel.fp8_paged_mqa_logits.call_args.args
                self.assertEqual(tuple(q_in.shape), expected_q_shape)
                self.assertTrue(torch.equal(q_in.reshape(q.shape), q))
                self.assertTrue(torch.equal(lengths_in, expected_lengths))
                self.assertTrue(
                    torch.equal(
                        tables_in,
                        (
                            tables
                            if q_in.size(1) == next_n
                            else tables.repeat_interleave(next_n, dim=0)
                        ),
                    )
                )
                self.assertIs(cache_in, cache)
                self.assertIs(weights_in, weights)
                self.assertIs(metadata_in, getter.return_value)
                self.assertEqual(width, 385)
                self.assertIs(getter.call_args.args[0], lengths_in)
                self.assertEqual(getter.call_args.args[1:], (64, 5))

    def test_rejects_unsupported_heads_and_older_wheel_shapes(self):
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            wheel = self.wheel("2.8.0")
            self.assertIsNone(
                legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", 64, 16)
            )
            self.assertFalse(legacy_mqa.supports_legacy_mqa(wheel, "cuda", 16))
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            wheel = self.wheel("2.1.1")
            self.assertIsNone(
                legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", 32)
            )
            self.assertFalse(legacy_mqa.supports_legacy_mqa(wheel, "cuda", 64, 128))
            self.assertTrue(legacy_mqa.supports_legacy_mqa(wheel, "cuda", 64))
            self.assertFalse(legacy_mqa.supports_legacy_mqa(wheel, "cuda", 3))

    def test_wheel_specific_heads(self):
        for major, version, heads, prefill, paged in (
            (10, "2.1.1", 16, False, False),
            (10, "2.1.1", 32, True, True),
            (10, "2.2.0", 32, False, True),
            (10, "2.2.0", 64, True, True),
            (10, "2.2.0", 12, False, False),
            (10, "2.3.0", 32, True, True),
            (10, "2.4.2", 16, False, False),
            (10, "2.5.0", 128, False, False),
            (10, "2.6.1", 16, True, True),
            (10, "2.6.1", 12, False, False),
            (10, "2.8.0", 12, True, True),
            (9, "2.2.0", 16, False, True),
            (9, "2.2.0", 128, True, True),
            (9, "2.4.2", 128, False, False),
        ):
            wheel = self.wheel(version)
            with self.subTest(major=major, version=version, heads=heads), patch.object(
                torch.cuda, "get_device_capability", return_value=(major, 0)
            ):
                self.assertEqual(
                    legacy_mqa.supports_legacy_mqa(wheel, "cuda", heads), prefill
                )
                self.assertEqual(
                    bool(
                        legacy_mqa.legacy_paged_metadata_getter(
                            wheel, "cuda", 64, heads
                        )
                    ),
                    paged,
                )

    def test_metadata_getter_requires_indices_for_varlen_schedules(self):
        for version, available in (("2.4.2", False), ("2.5.0", True)):
            wheel = self.wheel(version)
            self.assertEqual(
                bool(legacy_mqa.legacy_schedule_getter(wheel, 64, require_varlen=True)),
                available,
            )
        wheel = self.wheel("2.8.2")
        wheel.get_legacy_paged_mqa_logits_metadata = Mock()
        self.assertIs(
            legacy_mqa.legacy_schedule_getter(wheel, 64, require_varlen=True),
            wheel.get_legacy_paged_mqa_logits_metadata,
        )

    def test_sm89_rejects_both_calls(self):
        wheel = self.wheel("2.8.2")
        wheel.get_legacy_paged_mqa_logits_metadata = Mock()
        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
            self.assertIsNone(
                legacy_mqa.legacy_paged_metadata_getter(wheel, "cuda", 64)
            )
            self.assertFalse(legacy_mqa.supports_legacy_mqa(wheel, "cuda"))


if __name__ == "__main__":
    unittest.main()
