import io
import urllib.error
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from rtp_llm.test.perf_test import glm54_real_decode as perf


class RealDecodeTest(unittest.TestCase):
    def events(self):
        return [
            (1.0, dict(aux_info=dict(output_len=1), finished=False)),
            (
                3.0,
                dict(
                    aux_info=dict(
                        input_len=102400,
                        reuse_len=0,
                        pd_sep=False,
                        output_len=10,
                        first_token_cost_time=1000.0,
                        cost_time=3000.0,
                        speculative_draft_rounds=3,
                        speculative_accepted_tokens_per_pos=[3, 2, 1],
                    ),
                    finished=True,
                ),
            ),
        ]

    def measure(self, events):
        return perf.measure_events(
            events, input_tokens=102400, output_tokens=10, draft_steps=3
        )

    def test_acceptance_excludes_bonus(self):
        result = self.measure(self.events())
        self.assertEqual(result["accepted_draft_tokens"], 6)
        self.assertEqual(result["proposed_draft_tokens"], 9)
        self.assertAlmostEqual(result["draft_acceptance_rate"], 2 / 3)
        self.assertEqual(result["accepted_tokens_per_verify"], 3)
        self.assertAlmostEqual(result["server_decode_tpot_ms"], 2000 / 9)

    def test_first_stream_batch_excluded_from_decode_window(self):
        events = self.events()
        events[0][1]["aux_info"]["output_len"] = 4
        result = self.measure(events)
        self.assertEqual(result["streamed_decode_tokens"], 6)
        self.assertAlmostEqual(result["client_decode_tpot_ms"], 2000 / 6)

    def test_incomplete_or_wrong_shape_rejected(self):
        for field, value in [
            ("finished", False),
            ("input_len", 100),
            ("output_len", 9),
        ]:
            events = self.events()
            target = events[-1][1] if field == "finished" else events[-1][1]["aux_info"]
            target[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.measure(events)

    def test_invalid_speculative_counters_rejected(self):
        for value in ([3, 2], [3, 4, 1], [3, 1, 2], [True, 0, 0], [-1, 0, 0]):
            events = self.events()
            events[-1][1]["aux_info"]["speculative_accepted_tokens_per_pos"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.measure(events)

    def test_cache_or_pd_contract_mismatch_rejected(self):
        for field, value in [
            ("reuse_len", 97280),
            ("reuse_len", None),
            ("pd_sep", True),
            ("pd_sep", None),
        ]:
            events = self.events()
            events[-1][1]["aux_info"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(
                ValueError, "zero reuse"
            ):
                self.measure(events)

    def test_http_failure_body_preserved(self):
        opener = MagicMock()
        body = b'{"error":"capacity"}'
        opener.open.side_effect = urllib.error.HTTPError(
            "http://localhost", 503, "busy", {}, io.BytesIO(body)
        )
        row = dict(id="safe-id", prompt="actual prompt", input_tokens=102400)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            perf.urllib.request, "build_opener", return_value=opener
        ):
            with self.assertRaises(urllib.error.HTTPError):
                perf.run_request(
                    "http://localhost",
                    row,
                    Path(directory),
                    10,
                    3,
                    5,
                    threading.Barrier(1),
                )
            self.assertEqual(
                (Path(directory) / "safe-id.http-error.body").read_bytes(), body
            )
            self.assertEqual(
                json.loads((Path(directory) / "safe-id.http-error.json").read_text())[
                    "status"
                ],
                503,
            )

    def test_missing_mtp_rejected(self):
        events = self.events()
        events[-1][1]["aux_info"]["speculative_draft_rounds"] = 0
        with self.assertRaises(ValueError):
            self.measure(events)

    def test_stream_transport_preserves_evidence_and_unforced_request(self):
        opener = MagicMock()
        wire = []
        for _, event in self.events():
            wire += [b"data: " + json.dumps(event).encode() + b"\n", b"\n"]
        wire += [b"data: [done]\n", b"\n"]
        opener.open.return_value.__enter__.return_value = iter(wire)
        row = dict(id="safe-id", prompt="actual prompt", input_tokens=102400)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            perf.urllib.request, "build_opener", return_value=opener
        ):
            result = perf.run_request(
                "http://localhost", row, Path(directory), 10, 3, 5, threading.Barrier(1)
            )
            request = json.loads(opener.open.call_args.args[0].data)
            self.assertFalse(request["generate_config"]["force_sp_accept"])
            self.assertFalse(request["generate_config"]["reuse_cache"])
            self.assertEqual(request["prompt"], "actual prompt")
            self.assertEqual(
                (Path(directory) / "safe-id.response.sse").read_bytes(), b"".join(wire)
            )
            self.assertAlmostEqual(result["draft_acceptance_rate"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
