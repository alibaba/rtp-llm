import pickle
import unittest

from rtp_llm.ops import (
    CacheStoreConfig,
    FMHAConfig,
    GrammarConfig,
    HWKernelConfig,
    MoeConfig,
    PDSepConfig,
    RoleType,
    RuntimeConfig,
    SpeculativeExecutionConfig,
)


class DecodeGraphConfigPickleTest(unittest.TestCase):
    def test_capture_config_and_explicit_prefill_capacity_round_trip(self):
        config = HWKernelConfig()
        config.decode_capture_batch_sizes = [128, 2048, 256]
        config.decode_capture_seq_len_buckets = [8192, 32768]
        config.generation_prefill_cuda_graph_max_requests = 3
        config.enable_decode_cascade_attention = True
        result = pickle.loads(pickle.dumps(config))
        self.assertEqual(result.decode_capture_batch_sizes, [128, 2048, 256])
        self.assertEqual(result.decode_capture_seq_len_buckets, [8192, 32768])
        self.assertEqual(result.generation_prefill_cuda_graph_max_requests, 3)
        self.assertTrue(result.enable_decode_cascade_attention)

    def test_previous_layouts_keep_defaults(self):
        state = HWKernelConfig().__getstate__()
        for legacy in (
            state[:5],
            state[:7],
            state[:8],
            state[:9],
            state[:10],
            state[:11],
        ):
            result = HWKernelConfig.__new__(HWKernelConfig)
            result.__setstate__(legacy)
            self.assertFalse(result.enable_decode_cascade_attention)
            self.assertEqual(result.decode_capture_batch_sizes, [])
            self.assertEqual(result.decode_capture_seq_len_buckets, [])
            self.assertEqual(result.generation_prefill_cuda_graph_max_requests, 1)
        # The retired independent decode capacity is ignored when reading an
        # older in-flight bootstrap; the Cascade flag still round-trips.
        previous = state[:8] + (4096, True)
        result = HWKernelConfig.__new__(HWKernelConfig)
        result.__setstate__(previous)
        self.assertTrue(result.enable_decode_cascade_attention)
        self.assertEqual(result.decode_capture_batch_sizes, [])
        self.assertEqual(result.decode_capture_seq_len_buckets, [])


def _new_grammar_config():
    return GrammarConfig.__new__(GrammarConfig)


def _new_hw_kernel_config():
    return HWKernelConfig.__new__(HWKernelConfig)


def _new_config(config_type):
    return config_type.__new__(config_type)


class _LegacyGrammarConfig:
    def __reduce__(self):
        legacy_state = ("xgrammar", True, 3, "tokenizer-info", [7, 11])
        return _new_grammar_config, (), legacy_state


class _PreviousGrammarConfig:
    def __reduce__(self):
        previous_state = (True, 4, "previous-tokenizer-info", [5, 9], 2048)
        return _new_grammar_config, (), previous_state


class _PreviousSixTupleGrammarConfig:
    def __reduce__(self):
        previous_state = (True, 6, "six-tokenizer-info", [13, 17], 4096, True)
        return _new_grammar_config, (), previous_state


class _LegacyHWKernelConfig:
    def __reduce__(self):
        legacy_state = (
            True,
            True,
            True,
            [64, 128],
            [1, 8],
        )
        return _new_hw_kernel_config, (), legacy_state


class _LegacyMoeConfig:
    def __reduce__(self):
        legacy_state = (
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            7,
            8192,
            True,
            128,
            "legacy",
        )
        return _new_config, (MoeConfig,), legacy_state


class _MalformedPDSepConfig:
    def __init__(self, size):
        self.size = size

    def __reduce__(self):
        return _new_config, (PDSepConfig,), (RoleType.PDFUSION,) * self.size


class _PDSepState:
    def __init__(self, state):
        self.state = state

    def __reduce__(self):
        return _new_config, (PDSepConfig,), tuple(self.state)


class _InvalidTypePDSepConfig:
    def __reduce__(self):
        state = [
            RoleType.PDFUSION,
            True,
            "not-an-int",
        ] + [0] * 16
        return _new_config, (PDSepConfig,), tuple(state)


class MoeConfigPickleTest(unittest.TestCase):
    def test_non_default_fp4_moe_op_round_trip(self):
        config = MoeConfig()
        config.fp4_moe_op = "cutlass"

        restored = pickle.loads(pickle.dumps(config))

        self.assertEqual(restored.fp4_moe_op, "cutlass")

    def test_legacy_twelve_tuple_defaults_fp4_moe_op(self):
        restored = pickle.loads(pickle.dumps(_LegacyMoeConfig()))

        self.assertEqual(restored.moe_strategy, "legacy")
        self.assertEqual(restored.fp4_moe_op, "auto")


class PDSepConfigPickleTest(unittest.TestCase):
    def test_current_format_round_trip(self):
        config = PDSepConfig()
        config.load_cache_timeout_ms = 118
        config.max_rpc_timeout_ms = 119
        config.decode_linear_tail_only = True
        config.cache_store_cuda_ipc_mode = True

        restored = pickle.loads(pickle.dumps(config))

        self.assertEqual(restored.load_cache_timeout_ms, 118)
        self.assertEqual(restored.max_rpc_timeout_ms, 119)
        self.assertTrue(restored.decode_linear_tail_only)
        self.assertTrue(restored.cache_store_cuda_ipc_mode)

        state = config.__getstate__()
        self.assertEqual(len(state), 14)
        legacy = PDSepConfig.__new__(PDSepConfig)
        legacy.__setstate__(state[:13])
        self.assertTrue(legacy.decode_linear_tail_only)
        self.assertFalse(legacy.cache_store_cuda_ipc_mode)

    def test_previous_nineteen_field_layout_preserves_active_fields(self):
        config = PDSepConfig()
        config.load_cache_timeout_ms = 118
        config.max_rpc_timeout_ms = 119
        config.worker_port_offset = 120
        state = config.__getstate__()
        self.assertEqual(len(state), 14)
        state = state[:12]
        previous = state[:9] + (True, 4096, False, 7) + state[9:] + (False, 8, True)
        self.assertEqual(len(previous), 19)
        restored = _new_config(PDSepConfig)
        restored.__setstate__(previous)
        self.assertEqual(restored.load_cache_timeout_ms, 118)
        self.assertEqual(restored.max_rpc_timeout_ms, 119)
        self.assertEqual(restored.worker_port_offset, 120)

    def test_rejects_invalid_state_length(self):
        for size in (9, 10, 11, 15, 16, 17, 18, 21, 22):
            with self.subTest(size=size), self.assertRaisesRegex(
                RuntimeError, "expected 12, 13, 14, 19 or 20 fields"
            ):
                pickle.loads(pickle.dumps(_MalformedPDSepConfig(size)))

    def test_legacy_and_current_state_lengths_round_trip(self):
        # The setstate gate accepts both the 19-element legacy layout (before
        # decode_linear_tail_only) and the 20-element current layout; pin both
        # so the length gate cannot silently drop either state generation.
        legacy = (RoleType.PDFUSION, False) + tuple(range(2, 16)) + (True, 118, 119)
        self.assertEqual(len(legacy), 19)
        restored = pickle.loads(pickle.dumps(_PDSepState(legacy)))
        self.assertEqual(restored.load_cache_timeout_ms, 13)
        self.assertEqual(restored.max_rpc_timeout_ms, 14)
        self.assertEqual(restored.worker_port_offset, 15)
        self.assertFalse(restored.decode_linear_tail_only)

        current = legacy + (True,)
        self.assertEqual(len(current), 20)
        restored = pickle.loads(pickle.dumps(_PDSepState(current)))
        self.assertTrue(restored.decode_linear_tail_only)

    def test_rejects_invalid_state_type_with_context(self):
        with self.assertRaisesRegex(RuntimeError, "PDSepConfig unpickle error"):
            pickle.loads(pickle.dumps(_InvalidTypePDSepConfig()))


class CacheStoreConfigPickleTest(unittest.TestCase):
    def test_current_and_legacy_round_trip(self):
        config = CacheStoreConfig()
        config.cache_store_cuda_ipc_mode = True

        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.cache_store_cuda_ipc_mode)

        state = config.__getstate__()
        self.assertEqual(len(state), 23)
        for size in (18, 22):
            legacy = CacheStoreConfig.__new__(CacheStoreConfig)
            legacy.__setstate__(state[:size])
            self.assertFalse(legacy.cache_store_cuda_ipc_mode)

        legacy_ipc = CacheStoreConfig.__new__(CacheStoreConfig)
        legacy_ipc.__setstate__(state[:18] + (True,))
        self.assertTrue(legacy_ipc.cache_store_cuda_ipc_mode)

        for bad_size in (21, 25):
            with self.subTest(bad_size=bad_size):
                bad = CacheStoreConfig.__new__(CacheStoreConfig)
                with self.assertRaisesRegex(
                    RuntimeError, "Invalid CacheStoreConfig state"
                ):
                    bad.__setstate__(tuple(range(bad_size)))


class GrammarConfigPickleTest(unittest.TestCase):
    def test_current_format_round_trip(self):
        config = GrammarConfig()
        config.constrained_json_disable_any_whitespace = True
        config.num_workers = 5
        config.tokenizer_info_json = "current-tokenizer-info"
        config.compiler_cache_bytes = 1024
        config.terminate_without_stop_token = True
        config.compile_timeout_ms = 1234
        config.compile_concurrency = 3
        config.compile_queue_size = 5

        restored = pickle.loads(pickle.dumps(config))

        self.assertTrue(restored.constrained_json_disable_any_whitespace)
        self.assertEqual(restored.num_workers, 5)
        self.assertEqual(restored.tokenizer_info_json, "current-tokenizer-info")
        self.assertEqual(restored.compiler_cache_bytes, 1024)
        self.assertTrue(restored.terminate_without_stop_token)
        self.assertEqual(restored.compile_timeout_ms, 1234)
        self.assertEqual(restored.compile_concurrency, 3)
        self.assertEqual(restored.compile_queue_size, 5)
        self.assertFalse(hasattr(restored, "override_stop_tokens"))

    def test_legacy_five_tuple_is_loaded(self):
        restored = pickle.loads(pickle.dumps(_LegacyGrammarConfig()))

        self.assertTrue(restored.constrained_json_disable_any_whitespace)
        self.assertEqual(restored.num_workers, 3)
        self.assertEqual(restored.tokenizer_info_json, "tokenizer-info")
        self.assertEqual(restored.compiler_cache_bytes, 2 * 1024 * 1024 * 1024)
        self.assertFalse(restored.terminate_without_stop_token)
        self.assertEqual(restored.compile_timeout_ms, 2000)
        self.assertEqual(restored.compile_concurrency, 1)
        self.assertEqual(restored.compile_queue_size, 2)
        self.assertFalse(hasattr(restored, "override_stop_tokens"))

    def test_previous_five_tuple_is_loaded(self):
        restored = pickle.loads(pickle.dumps(_PreviousGrammarConfig()))

        self.assertTrue(restored.constrained_json_disable_any_whitespace)
        self.assertEqual(restored.num_workers, 4)
        self.assertEqual(restored.tokenizer_info_json, "previous-tokenizer-info")
        self.assertEqual(restored.compiler_cache_bytes, 2048)
        self.assertFalse(restored.terminate_without_stop_token)
        self.assertEqual(restored.compile_timeout_ms, 2000)
        self.assertEqual(restored.compile_concurrency, 1)
        self.assertEqual(restored.compile_queue_size, 2)
        self.assertFalse(hasattr(restored, "override_stop_tokens"))

    def test_previous_six_tuple_is_loaded(self):
        restored = pickle.loads(pickle.dumps(_PreviousSixTupleGrammarConfig()))

        self.assertTrue(restored.constrained_json_disable_any_whitespace)
        self.assertEqual(restored.num_workers, 6)
        self.assertEqual(restored.tokenizer_info_json, "six-tokenizer-info")
        self.assertEqual(restored.compiler_cache_bytes, 4096)
        self.assertTrue(restored.terminate_without_stop_token)
        self.assertEqual(restored.compile_timeout_ms, 2000)
        self.assertEqual(restored.compile_concurrency, 1)
        self.assertEqual(restored.compile_queue_size, 2)
        self.assertFalse(hasattr(restored, "override_stop_tokens"))

    def test_fabricated_short_layouts_are_rejected(self):
        for state in ((True, 3, 1024), (True, 3, [7, 11], 1024)):
            with (
                self.subTest(state=state),
                self.assertRaisesRegex(RuntimeError, "Invalid state"),
            ):
                config = _new_grammar_config()
                config.__setstate__(state)


class HWKernelConfigPickleTest(unittest.TestCase):
    def test_current_format_round_trip(self):
        config = HWKernelConfig()
        config.use_swizzleA = True
        config.enable_cuda_graph = True
        config.enable_cuda_graph_debug_mode = True
        config.generation_prefill_cuda_graph_max_requests = 5
        config.generation_prefill_capture_token_buckets = [32, 64, 96]
        config.prefill_capture_seq_lens = [17, 23]
        config.decode_capture_batch_sizes = [2, 7]
        config.enable_dynamic_decode_backend = True
        config.dyn_decode_gate_thresholds = '{"calibration_id":"round-trip"}'
        config.enable_fuse_kernels = False
        config.glm5_cp_opt = False
        config.enable_glm5_cmp = True

        restored = pickle.loads(pickle.dumps(config))

        self.assertTrue(restored.use_swizzleA)
        self.assertTrue(restored.enable_cuda_graph)
        self.assertTrue(restored.enable_cuda_graph_debug_mode)
        self.assertEqual(restored.generation_prefill_cuda_graph_max_requests, 5)
        self.assertEqual(
            restored.generation_prefill_capture_token_buckets, [32, 64, 96]
        )
        self.assertEqual(restored.prefill_capture_seq_lens, [17, 23])
        self.assertEqual(restored.decode_capture_batch_sizes, [2, 7])
        self.assertFalse(restored.enable_fuse_kernels)
        self.assertFalse(restored.glm5_cp_opt)
        self.assertTrue(restored.enable_glm5_cmp)
        self.assertTrue(restored.enable_dynamic_decode_backend)
        self.assertEqual(
            restored.dyn_decode_gate_thresholds, config.dyn_decode_gate_thresholds
        )

    def test_threshold_defaults_and_explicit_empty_survive_pickle(self):
        config = HWKernelConfig()
        for value in (None, ""):
            config.dyn_decode_gate_thresholds = value
            self.assertEqual(
                pickle.loads(pickle.dumps(config)).dyn_decode_gate_thresholds, value
            )
        state = config.__getstate__()
        for size in (5, 7, 8, 9, 10, 11):
            restored = _new_hw_kernel_config()
            restored.__setstate__(state[:size])
            self.assertIsNone(restored.dyn_decode_gate_thresholds)

    def test_pre_rebase_glm5_fields_do_not_enable_dynamic_decode(self):
        base = HWKernelConfig().__getstate__()[:10]
        for fields in ((False,), (True,), (False, False, True)):
            with self.subTest(fields=fields):
                restored = _new_hw_kernel_config()
                restored.__setstate__(base + fields)
                self.assertFalse(restored.enable_dynamic_decode_backend)
                self.assertIsNone(restored.dyn_decode_gate_thresholds)
                self.assertEqual(restored.enable_fuse_kernels, fields[0])
                self.assertFalse(restored.glm5_cp_opt)
                self.assertEqual(restored.enable_glm5_cmp, len(fields) == 3)

    def test_main_dynamic_decode_fields_do_not_disable_fusion(self):
        base = HWKernelConfig().__getstate__()[:10]
        restored = _new_hw_kernel_config()
        restored.__setstate__(base + (True, ""))
        self.assertTrue(restored.enable_dynamic_decode_backend)
        self.assertEqual(restored.dyn_decode_gate_thresholds, "")
        self.assertTrue(restored.enable_fuse_kernels)

    def test_core_only_tuple_uses_generation_prefill_cuda_graph_defaults(self):
        restored = pickle.loads(pickle.dumps(_LegacyHWKernelConfig()))

        self.assertTrue(restored.use_swizzleA)
        self.assertEqual(restored.generation_prefill_cuda_graph_max_requests, 1)
        self.assertEqual(restored.prefill_capture_seq_lens, [64, 128])
        self.assertEqual(restored.decode_capture_batch_sizes, [1, 8])
        self.assertFalse(restored.enable_dynamic_decode_backend)
        self.assertEqual(
            restored.generation_prefill_capture_token_buckets,
            HWKernelConfig().generation_prefill_capture_token_buckets,
        )

    def test_previous_7_tuple_defaults_dynamic_decode_to_off(self):
        state = _LegacyHWKernelConfig().__reduce__()[2] + (5, [32, 64, 96])
        restored = _new_hw_kernel_config()
        restored.__setstate__(state)

        self.assertEqual(restored.generation_prefill_cuda_graph_max_requests, 5)
        self.assertEqual(
            restored.generation_prefill_capture_token_buckets, [32, 64, 96]
        )
        self.assertFalse(restored.enable_dynamic_decode_backend)

    def test_legacy_cascade_layouts_do_not_enable_dynamic_decode(self):
        base = _LegacyHWKernelConfig().__reduce__()[2] + (5, [32, 64, 96])
        for state in (base + (True,), base + (True, 4096), base + (False, 4096, True)):
            with self.subTest(state=state):
                restored = _new_hw_kernel_config()
                restored.__setstate__(state)
                self.assertTrue(restored.enable_decode_cascade_attention)
                self.assertFalse(restored.enable_dynamic_decode_backend)

    def test_unsupported_tuple_sizes_are_rejected(self):
        for size in (6, 14, 17, 19, 20):
            with self.subTest(size=size), self.assertRaisesRegex(
                RuntimeError, "Invalid state"
            ):
                config = _new_hw_kernel_config()
                config.__setstate__(tuple(range(size)))

    def test_current_layout_rejects_wrong_field_type(self):
        malformed_state = (
            True,
            True,
            True,
            [64, 128],
            [1, 8],
            "not-an-integer",
            [32, 64],
            True,
        )
        with self.assertRaisesRegex(RuntimeError, "HWKernelConfig unpickle error"):
            config = _new_hw_kernel_config()
            config.__setstate__(malformed_state)


class RuntimeConfigPickleTest(unittest.TestCase):
    def test_output_dispatcher_worker_count_round_trip(self):
        config = RuntimeConfig()
        config.output_dispatcher_worker_count = 3

        restored = pickle.loads(pickle.dumps(config))

        self.assertEqual(restored.output_dispatcher_worker_count, 3)

    def test_previous_formats_default_to_serial_dispatch(self):
        config = RuntimeConfig()
        config.output_dispatcher_worker_count = 3
        config.model_warm_up = False
        state = config.__getstate__()
        for size in (12, 13):
            with self.subTest(size=size):
                restored = RuntimeConfig.__new__(RuntimeConfig)
                restored.__setstate__(state[:size])
                self.assertEqual(restored.output_dispatcher_worker_count, 0)
                self.assertEqual(restored.model_warm_up, size == 12)


class SpeculativeExecutionConfigPickleTest(unittest.TestCase):
    def test_dynamic_k_and_merged_graph_round_trip_and_legacy_layouts(self):
        config = SpeculativeExecutionConfig()
        config.model_type = "qwen3_next_mtp"
        config.type = "mtp"
        config.gen_num_per_cycle = 8
        config.dynamic_k_schedule = "4:8,8:4"
        config.enable_merged_verify_draft_graph = False

        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(restored.model_type, "qwen3_next_mtp")
        self.assertEqual(restored.gen_num_per_cycle, 8)
        self.assertEqual(restored.dynamic_k_schedule, "4:8,8:4")
        self.assertFalse(restored.enable_merged_verify_draft_graph)

        state = config.__getstate__()
        self.assertEqual(len(state), 10)
        for size in (6, 7, 8, 9, 10):
            with self.subTest(size=size):
                legacy = SpeculativeExecutionConfig.__new__(SpeculativeExecutionConfig)
                legacy.__setstate__(state[:size])
                if size < 9:
                    self.assertEqual(legacy.dynamic_k_schedule, "")
                else:
                    self.assertEqual(legacy.dynamic_k_schedule, "4:8,8:4")
                if size < 10:
                    self.assertTrue(legacy.enable_merged_verify_draft_graph)
                else:
                    self.assertFalse(legacy.enable_merged_verify_draft_graph)

        for bad_size in (5, 11, 16):
            with self.subTest(bad_size=bad_size):
                bad = SpeculativeExecutionConfig.__new__(SpeculativeExecutionConfig)
                with self.assertRaisesRegex(RuntimeError, "Invalid state!"):
                    bad.__setstate__(tuple(range(bad_size)))


class FMHAConfigPickleTest(unittest.TestCase):
    def test_fmha_config_13_tuple_round_trip_and_legacy_layouts(self):
        config = FMHAConfig()
        config.enable_sm90_fp8_prefill = True
        config.deterministic_gemm = True

        state = config.__getstate__()
        self.assertEqual(len(state), 13)
        self.assertTrue(state[12])
        self.assertTrue(state[11])

        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.enable_sm90_fp8_prefill)
        self.assertTrue(restored.deterministic_gemm)

        default_fp8 = FMHAConfig().enable_sm90_fp8_prefill
        self.assertFalse(default_fp8)
        for size in (11, 12):
            with self.subTest(size=size):
                legacy = FMHAConfig.__new__(FMHAConfig)
                legacy.__setstate__(state[:size])
                self.assertEqual(legacy.enable_sm90_fp8_prefill, default_fp8)
                self.assertEqual(legacy.deterministic_gemm, size >= 12)

        for bad_state in (state[:10], state + (True,)):
            with self.subTest(bad_len=len(bad_state)):
                bad = FMHAConfig.__new__(FMHAConfig)
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"FMHAConfig: expected 11-, 12-, or 13-element state, got",
                ):
                    bad.__setstate__(bad_state)


if __name__ == "__main__":
    unittest.main()
