import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cache_timing_checks import (
    CACHE_TIMING_FIELDS,
    check_cache_timing,
    check_dash_sc_access_aux_info,
    check_pd_cache_timing_stream,
    check_prefill_batch,
)


class CacheTimingChecksTest(unittest.TestCase):
    def setUp(self):
        self.prefill = dict.fromkeys(CACHE_TIMING_FIELDS, 0)
        self.batch = dict(
            batch_id=7,
            batch_size=2,
            input_tokens=75,
            hit_tokens=15,
            compute_tokens=60,
            actual_ms=8.5,
            predicted_ms=10,
            gap_ms=-1.5,
        )
        self.decode = {
            "pd_sep": True,
            "cache_timing": self.prefill.copy(),
            "decode_cache_timing": self.prefill.copy(),
            "pd_cache_load_time_us": 0,
        }

    def test_prefill_without_decode(self):
        aux = {"cache_timing": self.prefill, "decode_cache_timing": None}
        check_cache_timing(aux, expect_decode=False)
        aux["pd_cache_load_time_us"] = 0
        with self.assertRaisesRegex(AssertionError, "pd_cache_load_time_us"):
            check_cache_timing(aux, expect_decode=False)

    def test_dash_sc_checks_only_this_frontend_completion(self):
        with TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            path = log_dir / "dash_sc_grpc_access_r0_s1.log"
            record = dict(
                request_id="count-42",
                event="rpc_completed",
                component_role="frontend",
                aux_info=self.decode,
                prefill_batch=self.batch,
                cache_timing=self.prefill,
            )
            others = (
                dict(record, request_id="count-420"),
                dict(record, event="rpc_started"),
                dict(record, component_role="forwarder"),
            )
            path.write_text("".join(json.dumps(row) + "\n" for row in others))
            with self.assertRaisesRegex(AssertionError, "missing frontend"):
                check_dash_sc_access_aux_info(log_dir, "count-42", timeout=0)

            def flush_record(_):
                with path.open("a") as out:
                    out.write(json.dumps(record) + "\n")

            with patch("time.sleep", side_effect=flush_record):
                check_dash_sc_access_aux_info(log_dir, "count-42")

            for field in ("cache_timing", "prefill_batch"):
                path.write_text(json.dumps(dict(record, **{field: None})) + "\n")
                with self.assertRaisesRegex(AssertionError, field):
                    check_dash_sc_access_aux_info(log_dir, "count-42", timeout=0)

            for field in (
                "cache_timing",
                "decode_cache_timing",
                "pd_cache_load_time_us",
            ):
                with self.subTest(field=field):
                    aux = self.decode.copy()
                    del aux[field]
                    path.write_text(json.dumps(dict(record, aux_info=aux)) + "\n")
                    with self.assertRaisesRegex(AssertionError, field):
                        check_dash_sc_access_aux_info(log_dir, "count-42", timeout=0)
            record["aux_info"] = dict(self.decode, prefill_batch=self.batch)
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(AssertionError, "prefill_batch"):
                check_dash_sc_access_aux_info(log_dir, "count-42", timeout=0)

    def test_required_microseconds(self):
        timing = self.decode["decode_cache_timing"]
        for field in CACHE_TIMING_FIELDS:
            for invalid in (None, -1, True, "0", 0.5):
                with self.subTest(field=field, invalid=invalid):
                    timing[field] = invalid
                    with self.assertRaisesRegex(
                        AssertionError, "decode_cache_timing." + field
                    ):
                        check_cache_timing(self.decode, expect_decode=True)
            del timing[field]
            with self.assertRaisesRegex(AssertionError, field):
                check_cache_timing(self.decode, expect_decode=True)
            timing[field] = 0

    def test_batch_values_and_optional_prediction(self):
        check_prefill_batch({"prefill_batch": self.batch})
        check_prefill_batch(
            {"prefill_batch": dict(self.batch, predicted_ms=None, gap_ms=None)}
        )
        for field, value in (
            ("batch_size", 0),
            ("batch_id", False),
            ("compute_tokens", 61),
            ("actual_ms", float("nan")),
            ("gap_ms", 1.5),
            ("predicted_ms", None),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(
                AssertionError
            ):
                check_prefill_batch(
                    {"prefill_batch": dict(self.batch, **{field: value})}
                )

    def test_pd_stream(self):
        frames = [
            {
                "aux_info": {"cache_timing": self.prefill, "prefill_batch": self.batch},
                "finished": False,
            },
            {"aux_info": self.decode, "finished": False},
            {"aux_info": dict(self.decode, prefill_batch=None), "finished": True},
        ]
        check_pd_cache_timing_stream(frames)
        with patch.dict(frames[0]["aux_info"], prefill_batch=None):
            with self.assertRaisesRegex(AssertionError, "frame 0: .*prefill_batch"):
                check_pd_cache_timing_stream(frames)
        for i in (1, 2):
            with self.subTest(frame=i), patch.dict(
                frames[i]["aux_info"], prefill_batch=self.batch
            ):
                with self.assertRaisesRegex(
                    AssertionError, f"frame {i}: .*prefill_batch"
                ):
                    check_pd_cache_timing_stream(frames)
        for changes, field in (
            (
                {"cache_timing": dict(self.prefill, local_cache_match_us=99)},
                "cache_timing",
            ),
            ({"decode_cache_timing": None}, "decode_cache_timing"),
            ({"pd_cache_load_time_us": 12}, "pd_cache_load_time_us"),
            ({"pd_cache_load_time_us": None}, "pd_cache_load_time_us"),
        ):
            with self.subTest(changes=changes):
                frames[-1]["aux_info"] = dict(self.decode, **changes)
                with self.assertRaisesRegex(AssertionError, "frame 2: .*" + field):
                    check_pd_cache_timing_stream(frames)
        with self.assertRaisesRegex(AssertionError, "completed decode"):
            check_pd_cache_timing_stream(frames[:1])

    def test_compact_stream_checks_public_fields_and_token_delta(self):
        aux = dict(
            input_len=75,
            output_len=1,
            reuse_len=0,
            step_output_len=1,
            cache_timing=self.prefill,
        )
        frames = [
            {"aux_info": dict(aux, prefill_batch=self.batch), "finished": False},
            {"aux_info": dict(aux, output_len=4, step_output_len=3), "finished": True},
        ]
        check_pd_cache_timing_stream(frames, full=False)
        for invalid, expected in (
            ({"iter_count": 1}, "iter_count"),
            ({"step_output_len": 1}, "step_output_len"),
        ):
            with patch.dict(frames[1]["aux_info"], invalid), self.assertRaisesRegex(
                AssertionError, expected
            ):
                check_pd_cache_timing_stream(frames, full=False)


if __name__ == "__main__":
    unittest.main()
