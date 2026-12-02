from __future__ import annotations

import asyncio
import errno
import io
import json
import os
import queue
import signal
import threading
import unittest
from collections import OrderedDict
from unittest.mock import MagicMock, patch

from rtp_llm.config.py_config_modules import GrammarAdmissionConfig
from rtp_llm.dash_sc.codec import SamplingParams
from rtp_llm.dash_sc.inference import grammar_validator as grammar_validator_module
from rtp_llm.dash_sc.inference.grammar_validator import (
    GrammarCheckOverloaded,
    GrammarCheckUnavailable,
    GrammarCompilationError,
    GrammarValidator,
    _compile_exception_reply,
    _WorkerStatus,
)
from rtp_llm.dash_sc.inference.servicer import DashScInferenceServicer


class GrammarValidatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = GrammarValidator.__new__(GrammarValidator)
        self.validator._check_grammar = MagicMock(return_value=(True, None))

    def test_construction_warms_sandbox_pool(self) -> None:
        admission = GrammarAdmissionConfig(sandbox_pool_size=1)
        config = MagicMock(num_workers=1, constrained_json_disable_any_whitespace=False)
        with patch.object(GrammarValidator, "_build_backend"), patch.object(
            GrammarValidator, "_ensure_pool"
        ) as warm_pool:
            validator = GrammarValidator("{}", config, admission)
            warm_pool.assert_called_once_with()

    def test_json_object_allows_object_or_array(self) -> None:
        self.assertTrue(
            self.validator.validate_response_format({"type": "json_object"})
        )
        self.validator._check_grammar.assert_called_once_with(
            "json",
            {"anyOf": [{"type": "object"}, {"type": "array"}]},
        )

    def test_json_schema_preserves_request_schema(self) -> None:
        schema = {"type": "array", "items": {"type": "string"}}
        response_format = {
            "type": "json_schema",
            "json_schema": {"schema": schema},
        }

        self.assertTrue(self.validator.validate_response_format(response_format))
        self.validator._check_grammar.assert_called_once_with("json", schema)

    def test_structural_tag_normalization_strips_only_string_length_bounds(
        self,
    ) -> None:
        structural_tag = {
            "format": {
                "type": "tag",
                "begin": "<tool>",
                "content": {
                    "type": "json_schema",
                    "json_schema": {
                        "type": "object",
                        "properties": {
                            "reason": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 128,
                            },
                            "count": {"type": "integer", "minimum": 0},
                        },
                        "required": ["reason"],
                    },
                },
                "end": "</tool>",
                # This belongs to the structural-tag DSL, not its JSON Schema.
                "maxLength": 5,
            }
        }

        normalized, error = GrammarValidator.normalize_structural_tag_for_xgrammar(
            json.dumps(structural_tag)
        )

        self.assertIsNone(error)
        self.assertIsNotNone(normalized)
        parsed = json.loads(normalized)
        self.assertEqual(
            parsed["format"]["content"]["json_schema"]["properties"]["reason"],
            {"type": "string"},
        )
        self.assertEqual(parsed["format"]["maxLength"], 5)

    def test_normalized_structural_tag_is_compiled_and_forwarded(self) -> None:
        structural_tag = json.dumps(
            {
                "format": {
                    "type": "json_schema",
                    "json_schema": {
                        "type": "object",
                        "properties": {"reason": {"type": "string", "minLength": 1}},
                    },
                }
            }
        )

        class _Validator:
            compiled = ""

            def validate_and_norm_structural_tag(self, payload, request_id=""):
                normalized, error = (
                    GrammarValidator.normalize_structural_tag_for_xgrammar(payload)
                )
                self.compiled = normalized or payload
                return error is None, normalized

        validator = _Validator()
        servicer = DashScInferenceServicer.__new__(DashScInferenceServicer)
        servicer._grammar_validator = validator

        error, normalized_sampling = asyncio.run(
            servicer._validate_request_grammar(
                SamplingParams(structural_tag=structural_tag), "req-normalize"
            )
        )

        self.assertIsNone(error)
        self.assertEqual(validator.compiled, normalized_sampling.structural_tag)
        self.assertNotIn("minLength", validator.compiled)

    def test_response_format_normalization_matches_dashllm(self) -> None:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 128,
                        }
                    },
                }
            },
        }

        normalized, error = GrammarValidator.normalize_response_format_for_xgrammar(
            response_format
        )

        self.assertIsNone(error)
        parsed = json.loads(normalized)
        self.assertEqual(
            parsed["json_schema"]["schema"]["properties"]["reason"],
            {"type": "string"},
        )

    def test_response_format_rejects_invalid_length_before_normalization(self) -> None:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "schema": {"type": "string", "minLength": -1},
            },
        }

        normalized, error = GrammarValidator.normalize_response_format_for_xgrammar(
            response_format
        )

        self.assertIsNone(normalized)
        self.assertEqual(error, "invalid Draft 7 JSON schema")

    def test_normalization_result_is_cached_by_original_schema(self) -> None:
        validator = GrammarValidator.__new__(GrammarValidator)
        validator._result_cache_max_entries = 8
        validator._result_cache_lock = threading.Lock()
        validator._result_cache = OrderedDict()
        validator._inflight_lock = threading.Lock()
        validator._inflight = {}
        validator._compile_in_worker = MagicMock(return_value=True)
        schema = json.dumps({"type": "string", "minLength": 1})

        first = validator.validate_and_norm_json(schema)
        second = validator.validate_and_norm_json(schema)

        self.assertEqual(first, second)
        self.assertTrue(first[0])
        self.assertEqual(json.loads(first[1]), {"type": "string"})
        validator._compile_in_worker.assert_called_once_with(
            "json", json.dumps({"type": "string"})
        )

    def test_compile_exception_reply(self) -> None:
        unavailable = os.strerror(errno.EAGAIN)
        for error, expected_status, retire in (
            (MemoryError(), _WorkerStatus.OVERLOADED, True),
            (
                BlockingIOError(errno.EAGAIN, unavailable),
                _WorkerStatus.OVERLOADED,
                True,
            ),
            (RuntimeError(unavailable), _WorkerStatus.OVERLOADED, True),
            (
                RuntimeError(f"invalid regex: {unavailable}"),
                _WorkerStatus.INVALID,
                False,
            ),
            (RuntimeError("std::bad_alloc"), _WorkerStatus.OVERLOADED, True),
            (RuntimeError("Out Of Memory"), _WorkerStatus.OVERLOADED, True),
            (OSError("cannot allocate memory"), _WorkerStatus.OVERLOADED, True),
            (Exception("MemoryAllocation failed"), _WorkerStatus.OVERLOADED, True),
            (RuntimeError("unsupported constraint"), _WorkerStatus.INVALID, False),
            (ValueError("invalid schema"), _WorkerStatus.INVALID, False),
            (TypeError("unsupported type"), _WorkerStatus.INVALID, False),
            (OSError("worker failed"), _WorkerStatus.UNAVAILABLE, True),
        ):
            with self.subTest(error=error):
                self.assertEqual(
                    _compile_exception_reply(error),
                    (expected_status, retire, str(error) or type(error).__name__),
                )

    def test_sandbox_compiler_threads_and_cache_budget(self) -> None:
        config = MagicMock(num_workers=2, constrained_json_disable_any_whitespace=False)
        xgrammar = MagicMock()
        with patch.object(GrammarValidator, "_xgrammar", return_value=xgrammar):
            for admission, effective_budget in (
                (GrammarAdmissionConfig(), 1 << 30),
                (GrammarAdmissionConfig(compiler_cache_bytes=2 << 30), 2 << 30),
                (GrammarAdmissionConfig(compiler_cache_bytes=0), 0),
                (GrammarAdmissionConfig(compiler_cache_bytes=-1), 0),
            ):
                with self.subTest(budget=admission.compiler_cache_bytes):
                    self.validator._initialize_compiler("{}", config, admission)
                    xgrammar.GrammarCompiler.assert_called_with(
                        xgrammar.TokenizerInfo.deserialize_json.return_value,
                        max_threads=8,
                        cache_enabled=effective_budget > 0,
                        cache_limit_bytes=effective_budget,
                    )

    def test_native_compiler_cache_tracks_repeat_compiles(self) -> None:
        import xgrammar

        tokenizer = xgrammar.TokenizerInfo(
            [chr(i) for i in range(32, 127)] + ["<eos>"], stop_token_ids=[95]
        )
        config = MagicMock(constrained_json_disable_any_whitespace=False)
        for budget in (0, 1 << 30):
            with self.subTest(budget=budget):
                self.validator._initialize_compiler(
                    tokenizer.serialize_json(),
                    config,
                    GrammarAdmissionConfig(compiler_cache_bytes=budget),
                )
                self.validator._compile("regex", "[a-z]+")
                size = self.validator._backend.get_cache_size_bytes()
                self.assertEqual(size > 0, budget > 0)
                self.validator._compile("regex", "[a-z]+")
                self.assertEqual(self.validator._backend.get_cache_size_bytes(), size)

    def test_sandbox_pool_size(self) -> None:
        config = MagicMock(constrained_json_disable_any_whitespace=False)
        with patch.object(GrammarValidator, "_build_backend"), patch.object(
            GrammarValidator, "_ensure_pool"
        ), patch.object(os, "sched_getaffinity", return_value=set(range(64))):
            for engine_threads, admission, expected in (
                (1, GrammarAdmissionConfig(), 1),
                (1, GrammarAdmissionConfig(sandbox_pool_size=0), 4),
                (32, GrammarAdmissionConfig(sandbox_pool_size=0), 1),
                (32, GrammarAdmissionConfig(sandbox_pool_size=3), 3),
            ):
                with self.subTest(engine_threads=engine_threads, admission=admission):
                    config.num_workers = engine_threads
                    validator = GrammarValidator("{}", config, admission)
                    self.assertEqual(validator._pool_target, expected)

    def test_worker_headroom_respects_inherited_address_space_limit(self) -> None:
        resource = grammar_validator_module.resource
        baseline = 512 << 20
        headroom = 128 << 20
        for inherited, expected in (
            (resource.RLIM_INFINITY, baseline + headroom),
            (2 << 30, baseline + headroom),
            (baseline + (32 << 20), baseline + (32 << 20)),
        ):
            with self.subTest(inherited=inherited), patch.object(
                GrammarValidator, "_current_vsz_bytes", return_value=baseline
            ), patch.object(
                resource, "getrlimit", return_value=(inherited, resource.RLIM_INFINITY)
            ), patch.object(
                resource, "setrlimit"
            ) as set_limit:
                GrammarValidator._set_worker_memory_limit(headroom)
                set_limit.assert_called_once_with(
                    resource.RLIMIT_AS, (expected, expected)
                )

    def test_address_space_retirement_threshold(self) -> None:
        cap = 1024 * 1024 * 1024
        margin = 64 * 1024 * 1024
        unlimited = grammar_validator_module.resource.RLIM_INFINITY
        for soft_limit, vsz, exhausted in (
            (cap, cap - margin, True),
            (cap, cap - margin - 1, False),
            (unlimited, cap, False),
        ):
            with self.subTest(soft_limit=soft_limit, vsz=vsz), patch.object(
                grammar_validator_module.resource,
                "prlimit",
                return_value=(soft_limit, unlimited),
            ) as limit, patch.object(
                self.validator, "_current_vsz_bytes", return_value=vsz
            ) as size:
                self.assertEqual(
                    self.validator._sandbox_address_space_exhausted(1234), exhausted
                )
                limit.assert_called_once_with(
                    1234, grammar_validator_module.resource.RLIMIT_AS
                )
                if soft_limit != unlimited:
                    size.assert_called_once_with(1234)

    def test_worker_retires_when_address_space_is_spent(self) -> None:
        self.validator._worker_fault_file = io.BytesIO()
        self.validator._backend = object()
        for spent_before_compile in (True, False):
            with self.subTest(spent_before_compile=spent_before_compile):
                conn = MagicMock()
                conn.recv.side_effect = [("ebnf", 'root ::= "x"'), EOFError()]
                with patch.object(
                    self.validator,
                    "_compile",
                    side_effect=RuntimeError("unsupported grammar"),
                ) as compile_spec, patch.object(
                    self.validator,
                    "_sandbox_address_space_exhausted",
                    side_effect=[False, spent_before_compile, True],
                ):
                    self.validator._worker_loop(conn)

                self.assertEqual(compile_spec.called, not spent_before_compile)
                conn.recv.assert_called_once_with()
                ready, reply = conn.send.call_args_list
                self.assertEqual(ready.args[0], ("__ready__", True))
                status, retire_worker, message = reply.args[0]
                self.assertIs(status, _WorkerStatus.OVERLOADED)
                self.assertTrue(retire_worker)
                self.assertIn("address space exhausted", message)

    def test_worker_starting_with_little_headroom_can_compile(self) -> None:
        self.validator._worker_fault_file = io.BytesIO()
        self.validator._backend = object()
        conn = MagicMock()
        spec = ("ebnf", 'root ::= "x"')
        conn.recv.side_effect = [spec, EOFError()]
        with patch.object(self.validator, "_compile") as compile_spec, patch.object(
            self.validator, "_sandbox_address_space_exhausted", return_value=True
        ):
            self.validator._worker_loop(conn)
        compile_spec.assert_called_once_with(*spec)
        self.assertEqual(conn.send.call_args.args[0], (_WorkerStatus.VALID, False, ""))

    def test_timed_out_worker_retires_with_its_own_resource_status(self) -> None:
        admission = GrammarAdmissionConfig(sandbox_pool_size=1)
        config = MagicMock(num_workers=1, constrained_json_disable_any_whitespace=False)
        with patch.object(GrammarValidator, "_build_backend"), patch.object(
            GrammarValidator, "_ensure_pool"
        ):
            validator = GrammarValidator("{}", config, admission)
            for exhausted, expected_error in (
                (False, GrammarCheckUnavailable),
                (True, GrammarCheckOverloaded),
            ):
                with self.subTest(exhausted=exhausted):
                    process = MagicMock(pid=1234)
                    conn = MagicMock()
                    conn.poll.return_value = False
                    validator._idle.put((process, conn, io.BytesIO()))
                    with patch.object(
                        validator,
                        "_sandbox_address_space_exhausted",
                        return_value=exhausted,
                    ) as check, self.assertRaises(expected_error) as raised:
                        validator._compile_in_worker("ebnf", 'root ::= "x"')
                    self.assertIs(type(raised.exception), expected_error)
                    check.assert_called_once_with(process.pid)
                    process.terminate.assert_called_once_with()
                    self.assertTrue(validator._idle.empty())

    def test_retry_after_worker_overload_uses_healthy_worker(self) -> None:
        admission = GrammarAdmissionConfig(sandbox_pool_size=1)
        config = MagicMock(num_workers=1, constrained_json_disable_any_whitespace=False)
        with patch.object(GrammarValidator, "_build_backend"), patch.object(
            GrammarValidator, "_ensure_pool"
        ):
            validator = GrammarValidator("{}", config, admission)
            spent, healthy = MagicMock(), MagicMock()
            spent.recv.return_value = (_WorkerStatus.OVERLOADED, True, "std::bad_alloc")
            healthy.recv.return_value = (_WorkerStatus.VALID, False, "")
            spec = {"type": "ebnf", "grammar": 'root ::= "x"'}
            validator._idle.put((MagicMock(), spent, io.BytesIO()))

            with self.assertRaisesRegex(GrammarCheckOverloaded, "std::bad_alloc"):
                validator.validate_response_format(spec)
            spent.close.assert_called_once_with()
            self.assertTrue(validator._idle.empty())

            validator._idle.put((MagicMock(), healthy, io.BytesIO()))
            self.assertTrue(validator.validate_response_format(spec))
            self.assertTrue(validator.validate_response_format(spec))
            healthy.send.assert_called_once_with(("ebnf", spec["grammar"]))

    def test_reproducible_worker_crash_returns_signal_details(self) -> None:
        self.validator._queue_timeout_s = 1.0
        self.validator._compile_timeout_s = 1.0
        self.validator._idle = queue.Queue()
        self.validator._ensure_pool = MagicMock()
        self.validator._retire = MagicMock()

        for attempt in range(2):
            process = MagicMock()
            process.is_alive.return_value = True
            process.exitcode = -signal.SIGSEGV
            connection = MagicMock()
            connection.poll.return_value = True
            connection.recv.side_effect = EOFError
            fault_trace = io.BytesIO(
                f"xgrammar native stack trace\ncompile attempt {attempt + 1}".encode()
            )
            self.validator._idle.put((process, connection, fault_trace))

        with self.assertLogs(
            "rtp_llm.dash_sc.inference.grammar_validator", level="WARNING"
        ) as logs:
            with self.assertRaises(GrammarCompilationError) as context:
                self.validator._compile_in_worker("ebnf", 'root ::= "x"')

        message = str(context.exception)
        self.assertIn(
            "xgrammar sandbox workers crashed while compiling the grammar", message
        )
        self.assertEqual(message.count("SIGSEGV (signal 11)"), 2)
        crash_logs = "\n".join(logs.output)
        self.assertEqual(crash_logs.count("worker fatal traceback"), 2)
        self.assertIn("compile attempt 1", crash_logs)
        self.assertIn("compile attempt 2", crash_logs)


if __name__ == "__main__":
    unittest.main()
