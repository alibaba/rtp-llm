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
                        "multimodal_token_layout": {
                            "spans": span if isinstance(span, list) else [span]
                        },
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

    def test_mtp_counts_only_rank_zero_target_prefill_input(self):
        self._write_requests(["cold"], {"offset": 3, "length": 5})

        def line(step, rows, rank, phase):
            return _logged_chunk(step, "cold", rows).replace(
                "[INFO] model_input:", f"[INFO] [RANK {rank}] {phase} model_input:"
            )

        (self.logs / "engine.log").write_text(
            line(0, 4, 0, "prefill target model")
            + line(1, 1, 2, "prefill target model")
            + line(2, 4, 0, "prefill post draft model")
            + line(3, 4, 0, "prefill target model")
            + line(4, 3, 0, "prefill target model")
            + line(5, 3, 0, "prefill post draft model")
        )
        verify_prefill_chunks(
            self.output, [_case("cold", [0])], [_response(0, 5)], 4, mtp=True
        )
        (checked,) = json.loads(
            (self.output / "prefill-chunk-verification.json").read_text()
        )
        self.assertEqual(checked["chunks"], [[0, 4], [4, 8], [8, 11]])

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

    def test_verifies_video_frame_grids_offsets_and_warm_coverage(self):
        grid = {"height": 1, "width": 2}
        spans = [
            {"offset": 0, "length": 2, "position_grid": grid},
            {"offset": 4, "length": 2, "position_grid": grid},
        ]
        case = _case("video", [])
        case["query"]["messages"][0]["content"] = [{"type": "video_url"}]
        checks = case["compare_config"]
        checks["prefill_chunk_video_spans"] = spans

        def verify(reuse, actual_spans, video_tokens=4):
            self._write_requests(["video"], actual_spans)
            (self.logs / "process.log").write_text(
                "".join(
                    _logged_chunk(index, "video", min(4, 11 - start))
                    for index, start in enumerate(range(reuse, 11, 4))
                )
            )
            response = _response(reuse, 0)
            response.usage.prompt_tokens_details.video_tokens = video_tokens
            verify_prefill_chunks(self.output, [case], [response], 4)
            return json.loads(
                (self.output / "prefill-chunk-verification.json").read_text()
            )[0]

        checks["prefill_chunk_video_prefix_reused"] = False
        cold = verify(0, spans)
        self.assertEqual(cold["video_tokens"], 4)
        self.assertEqual(cold["video_spans"], spans)
        self.assertEqual(cold["reused_video_frames"], [False, False])
        checks["prefill_chunk_video_prefix_reused"] = True
        self.assertEqual(verify(6, spans)["reused_video_frames"], [True, True])
        with self.assertRaisesRegex(AssertionError, "video frame coverage"):
            verify(5, spans)
        with self.assertRaisesRegex(AssertionError, "video frame spans"):
            verify(6, spans[:1])
        with self.assertRaisesRegex(AssertionError, "video frame spans"):
            verify(6, [spans[0], {**spans[1], "offset": 5}])
        with self.assertRaisesRegex(AssertionError, "video frame spans"):
            verify(
                6, [spans[0], {**spans[1], "position_grid": {"height": 2, "width": 1}}]
            )
        with self.assertRaisesRegex(AssertionError, "video token count"):
            verify(6, spans, video_tokens=0)


if __name__ == "__main__":
    unittest.main()
