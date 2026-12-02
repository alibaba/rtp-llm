import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from smoke.prefill_chunk_verifier import verify_prefill_chunks


def _case(trace, crossings):
    return {
        "query": {
            "trace_id": trace,
            "messages": [
                {"role": "user", "content": [{"type": "image_url"}]},
            ],
        },
        "compare_config": {"prefill_chunk_image_crossings": crossings},
    }


def _response(reuse, image_tokens):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=11,
            prompt_tokens_details=SimpleNamespace(image_tokens=image_tokens),
        ),
        aux_info=SimpleNamespace(prefill_local_reuse_len=reuse),
    )


def _logged_chunk(step, trace, rows):
    return (
        f'[2026-12-01 13:39:47.{step:06d}] [INFO] model_input: GptModelInputs {{ trace_ids: " {trace}", '
        f"combo_tokens: Tensor(dtype=Int32, shape=[{rows}]) }}\n"
    )


class PrefillChunkVerifierTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.logs = self.output / "prefill_logs"
        self.requests = self.logs / "prefill_requests"
        self.requests.mkdir(parents=True)

    def _write_requests(self, traces, span):
        records = []
        for trace in traces:
            records.append(
                {
                    "request": {
                        "generate_config": {"trace_id": trace},
                        "token_ids": list(range(11)),
                        "multimodal_token_layout": {"spans": [span]},
                    }
                }
            )
        (self.requests / "prefill_request_r0.log").write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )

    def test_checks_reuse_and_image_boundaries_across_rotated_logs(self):
        self._write_requests(["cold", "warm"], {"offset": 3, "length": 5})
        duplicate = _logged_chunk(0, "cold", 4)
        (self.logs / "process.log.1").write_text(
            _logged_chunk(2, "cold", 3) + duplicate + _logged_chunk(5, "unrelated", 20)
        )
        (self.logs / "process.log").write_text(
            duplicate
            + _logged_chunk(1, "cold", 4)
            + _logged_chunk(4, "warm", 3)
            + _logged_chunk(3, "warm", 4)
        )

        verify_prefill_chunks(
            self.output,
            [_case("cold", [0]), _case("warm", [])],
            [_response(0, 5), _response(4, 5)],
            4,
        )

        cold, warm = json.loads(
            (self.output / "prefill-chunk-verification.json").read_text()
        )
        self.assertEqual(cold["chunks"], [[0, 4], [4, 8], [8, 11]])
        self.assertEqual(cold["crossed_image_spans"], [True])
        self.assertEqual(warm["chunks"], [[4, 8], [8, 11]])
        self.assertEqual(warm["crossed_image_spans"], [False])

    def test_rejects_forward_that_exceeds_budget_even_when_row_sum_matches(self):
        self._write_requests(["cold"], {"offset": 3, "length": 5})
        (self.logs / "process.log").write_text(
            _logged_chunk(0, "cold", 8) + _logged_chunk(1, "cold", 3)
        )
        with self.assertRaisesRegex(AssertionError, "Prefill rows"):
            verify_prefill_chunks(
                self.output, [_case("cold", [0])], [_response(0, 5)], 4
            )

    def test_rejects_short_first_chunk_instead_of_inventing_a_boundary(self):
        self._write_requests(["cold"], {"offset": 3, "length": 4})
        (self.logs / "process.log").write_text(
            _logged_chunk(0, "cold", 3)
            + _logged_chunk(1, "cold", 4)
            + _logged_chunk(2, "cold", 4)
        )
        with self.assertRaisesRegex(AssertionError, "Prefill rows"):
            verify_prefill_chunks(
                self.output, [_case("cold", [0])], [_response(0, 4)], 4
            )

    def test_accepts_proto_default_zero_image_offset(self):
        self._write_requests(["cold"], {"length": 5})
        (self.logs / "process.log").write_text(
            _logged_chunk(0, "cold", 4)
            + _logged_chunk(1, "cold", 4)
            + _logged_chunk(2, "cold", 3)
        )
        verify_prefill_chunks(self.output, [_case("cold", [0])], [_response(0, 5)], 4)
        self.assertTrue(
            json.loads((self.output / "prefill-chunk-verification.json").read_text())[
                0
            ]["crossed_image_spans"][0]
        )

    def test_rejects_requested_image_that_never_crosses_a_boundary(self):
        self._write_requests(["cold"], {"offset": 4, "length": 4})
        (self.logs / "process.log").write_text(
            _logged_chunk(0, "cold", 4)
            + _logged_chunk(1, "cold", 4)
            + _logged_chunk(2, "cold", 3)
        )
        with self.assertRaisesRegex(AssertionError, "image 0 did not cross"):
            verify_prefill_chunks(
                self.output, [_case("cold", [0])], [_response(0, 4)], 4
            )


if __name__ == "__main__":
    unittest.main()
