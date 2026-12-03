"""CPU checks for real-cache performance acceptance and raw evidence."""

import hashlib
import io
import urllib.error
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from rtp_llm.test.perf_test import glm54_real_prefill as perf


class RealPrefillTest(unittest.TestCase):
    def run_response(self, result, phase="measure", allow_seed_reuse=False):
        row = dict(
            id="case",
            prefix="prefix",
            prompt="full",
            input_tokens=102400,
            warmup_input_tokens=97280,
            prefix_tokens=97280,
        )
        raw = json.dumps(result).encode()
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value.read.return_value = raw
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(perf.urllib.request, "build_opener", return_value=opener):
                record = perf.request("http://localhost", row, phase, output, 1, allow_seed_reuse=allow_seed_reuse)
            saved = (output / ("case-" + phase + ".response.json")).read_bytes()
            self.assertEqual(saved, raw)
            self.assertEqual(record["response_sha256"], hashlib.sha256(raw).hexdigest())
            request = json.loads(opener.open.call_args.args[0].data)
            self.assertFalse(request["generate_config"]["force_sp_accept"])
            self.assertEqual(
                request["prompt"], row["prefix"] if phase == "seed" else row["prompt"]
            )
            return record

    def response(self, **overrides):
        aux = dict(
            input_len=102400,
            output_len=1,
            reuse_len=97280,
            first_token_cost_time=12.5,
            wait_time=0,
        )
        aux.update(overrides)
        return dict(finished=True, aux_info=aux)

    def test_exact_cache_hit_and_raw_evidence(self):
        self.assertEqual(
            self.run_response(self.response())["metrics"]["reuse_len"], 97280
        )

    def test_full_cache_hit_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid_reuse"):
            self.run_response(self.response(reuse_len=102336))

    def test_missing_cache_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid_reuse"):
            self.run_response(self.response(reuse_len=0))

    def test_bad_timing_rejected(self):
        for value in (float("nan"), -1, 0, True):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "invalid_timing"
            ):
                self.run_response(self.response(first_token_cost_time=value))

    def test_incomplete_rejected(self):
        response = self.response()
        response["finished"] = False
        with self.assertRaisesRegex(ValueError, "did not complete"):
            self.run_response(response)

    def test_seed_uses_prefix(self):
        self.run_response(self.response(input_len=97280, reuse_len=0), phase="seed")

    def test_dirty_seed_rejected(self):
        for reused in (None, 64, 97216):
            with self.subTest(reused=reused), self.assertRaisesRegex(
                ValueError, "invalid_reuse"
            ):
                self.run_response(
                    self.response(input_len=97280, reuse_len=reused), phase="seed"
                )

    def test_explicit_resume_accepts_partial_seed_only(self):
        record = self.run_response(self.response(input_len=97280, reuse_len=65536), phase="seed", allow_seed_reuse=True)
        self.assertTrue(record["allow_seed_reuse"])
        with self.assertRaisesRegex(ValueError, "invalid_reuse"):
            self.run_response(self.response(reuse_len=65536), allow_seed_reuse=True)

    def test_resume_rejects_missing_or_impossible_seed_reuse(self):
        for reused in (None, -1, 97280, True):
            with self.subTest(reused=reused), self.assertRaisesRegex(ValueError, "resumed seed"):
                self.run_response(self.response(input_len=97280, reuse_len=reused), phase="seed", allow_seed_reuse=True)

    def test_profile_acknowledgement_and_raw_response(self):
        for reply in ({"status": "ok"}, {"error": "backend unavailable"}):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                opener = MagicMock()
                raw = json.dumps(reply).encode()
                opener.open.return_value.__enter__.return_value.read.return_value = raw
                opener.open.return_value.__enter__.return_value.status = 200
                with patch.object(perf.urllib.request, "build_opener", return_value=opener):
                    if "error" in reply:
                        with self.assertRaisesRegex(RuntimeError, "acknowledge"):
                            perf.start_profile("http://localhost/", "trace", output)
                    else:
                        perf.start_profile("http://localhost/", "trace", output)
                self.assertEqual((output / "profile.response.json").read_bytes(), raw)
                req = opener.open.call_args.args[0]
                self.assertEqual(req.full_url, "http://localhost/start_profile")
                self.assertEqual(json.loads(req.data)["num_steps"], 1)

    def test_profile_http_failure_preserves_body(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            opener = MagicMock()
            body = b'{"error":"draining"}'
            opener.open.side_effect = urllib.error.HTTPError(
                "http://localhost/start_profile", 503, "unavailable", {}, io.BytesIO(body))
            with patch.object(perf.urllib.request, "build_opener", return_value=opener):
                with self.assertRaisesRegex(RuntimeError, "HTTP status 503"):
                    perf.start_profile("http://localhost", "trace", output)
            self.assertEqual((output / "profile.response.json").read_bytes(), body)
            self.assertEqual(json.loads((output / "profile.http.json").read_text())["status"], 503)

    def test_wrong_output_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid_shape"):
            self.run_response(self.response(output_len=2))


if __name__ == "__main__":
    unittest.main()
