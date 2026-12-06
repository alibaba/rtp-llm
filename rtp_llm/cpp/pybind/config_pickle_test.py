import pickle
import unittest

from rtp_llm.ops import (
    GrammarConfig,
    HWKernelConfig,
    MoeConfig,
    PDSepConfig,
    RoleType,
    RuntimeConfig,
)


class DecodeGraphConfigPickleTest(unittest.TestCase):
    def test_batch_invariant_opt_in_round_trip(self):
        config = HWKernelConfig()
        config.glm5_cp_defer_padded_scatter = True
        state = config.__getstate__()
        self.assertEqual(len(state), 20)
        self.assertFalse(pickle.loads(pickle.dumps(config)).batch_invariant)
        config.batch_invariant = True
        self.assertEqual(config.__getstate__(), state + (True,))
        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.batch_invariant)
        self.assertTrue(restored.glm5_cp_defer_padded_scatter)

    def test_capture_config_and_explicit_prefill_capacity_round_trip(self):
        config = HWKernelConfig()
        config.decode_capture_batch_sizes = [128, 2048, 256]
        config.generation_prefill_cuda_graph_max_requests = 3
        config.enable_decode_cascade_attention = True
        result = pickle.loads(pickle.dumps(config))
        self.assertEqual(result.decode_capture_batch_sizes, [128, 2048, 256])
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
            self.assertEqual(result.generation_prefill_cuda_graph_max_requests, 1)
        # The retired independent decode capacity is ignored when reading an
        # older in-flight bootstrap; the Cascade flag still round-trips.
        previous = state[:8] + (4096, True)
        result = HWKernelConfig.__new__(HWKernelConfig)
        result.__setstate__(previous)
        self.assertTrue(result.enable_decode_cascade_attention)
        self.assertEqual(result.decode_capture_batch_sizes, [])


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

        restored = pickle.loads(pickle.dumps(config))

        self.assertEqual(restored.load_cache_timeout_ms, 118)
        self.assertEqual(restored.max_rpc_timeout_ms, 119)

    def test_previous_nineteen_field_layout_preserves_active_fields(self):
        config = PDSepConfig()
        config.load_cache_timeout_ms = 118
        config.max_rpc_timeout_ms = 119
        config.worker_port_offset = 120
        state = config.__getstate__()
        self.assertEqual(len(state), 13)
        state = state[:12]
        previous = state[:9] + (True, 4096, False, 7) + state[9:] + (False, 8, True)
        self.assertEqual(len(previous), 19)
        restored = _new_config(PDSepConfig)
        restored.__setstate__(previous)
        self.assertEqual(restored.load_cache_timeout_ms, 118)
        self.assertEqual(restored.max_rpc_timeout_ms, 119)
        self.assertEqual(restored.worker_port_offset, 120)

    def test_rejects_invalid_state_length(self):
        for size in (9, 10, 11, 14, 17, 18, 21, 22):
            with self.subTest(size=size), self.assertRaisesRegex(
                RuntimeError, "expected 12, 13, 19 or 20 fields"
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
    def test_default_keeps_pre_batch_invariant_resident_weight_config(self):
        config = HWKernelConfig()
        previous = (
            "use_swizzleA: 0\n"
            "enable_cuda_graph: 0\n"
            "enable_dynamic_decode_backend: 0\n"
            "dyn_decode_gate_thresholds: \n"
            "enable_cuda_graph_debug_mode: 0\n"
            "generation_prefill_cuda_graph_max_requests: 1\n"
            "generation_prefill_capture_token_buckets size: 0\n"
            "prefill_capture_seq_lens size: 0\n"
            "decode_capture_batch_sizes size: 0\n"
            "enable_decode_cascade_attention: 0\n"
            "disable_dpc_random: 0\n"
            "rocm_disable_custom_ag: 1\n"
            "indexer_fused_topk: 0\n"
            "enable_fuse_kernels: 1, glm5_cp_opt: 0, enable_glm5_cmp: 0"
        )
        # BaseModel uses the exact string as the hardware config fingerprint field.
        self.assertEqual(config.to_string(), previous)
        config.batch_invariant = True
        self.assertEqual(
            config.to_string(),
            previous.replace(
                "use_swizzleA: 0\n", "use_swizzleA: 0\nbatch_invariant: 1\n"
            ),
        )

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
        config.indexer_fused_topk = True
        config.glm5_eh_fusion = False
        config.glm5_cmp_moe_dual_stream = False
        config.fused_router_pad = False
        config.glm5_cp_defer_padded_scatter = True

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
        self.assertTrue(restored.indexer_fused_topk)
        self.assertFalse(restored.glm5_eh_fusion)
        self.assertFalse(restored.glm5_cmp_moe_dual_stream)
        self.assertFalse(restored.fused_router_pad)
        self.assertTrue(restored.glm5_cp_defer_padded_scatter)
        previous = _new_hw_kernel_config()
        previous.__setstate__(config.__getstate__()[:19])
        self.assertFalse(previous.glm5_cp_defer_padded_scatter)
        previous = _new_hw_kernel_config()
        previous.__setstate__(config.__getstate__()[:15])
        self.assertFalse(previous.indexer_fused_topk)
        self.assertTrue(previous.enable_glm5_cmp)
        previous = _new_hw_kernel_config()
        previous.__setstate__(config.__getstate__()[:16])
        self.assertTrue(previous.indexer_fused_topk)
        self.assertFalse(previous.batch_invariant)
        self.assertTrue(previous.glm5_eh_fusion)
        self.assertTrue(previous.glm5_cmp_moe_dual_stream)
        self.assertTrue(previous.fused_router_pad)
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
        for size in (6, 14, 17, 18, 22):
            with self.subTest(size=size), self.assertRaisesRegex(
                RuntimeError, "Invalid state"
            ):
                config = _new_hw_kernel_config()
                config.__setstate__(tuple(range(size)))

    def test_current_layout_rejects_wrong_field_type(self):
        state = HWKernelConfig().__getstate__()
        malformed_state = state[:5] + ("not-an-integer",) + state[6:]
        with self.assertRaisesRegex(RuntimeError, "HWKernelConfig unpickle error"):
            config = _new_hw_kernel_config()
            config.__setstate__(malformed_state)


class RuntimeConfigPickleTest(unittest.TestCase):
    def test_shutdown_group_round_trip_and_previous_formats(self):
        config = RuntimeConfig()
        config.shutdown_worker_grpc_addrs = ["host0:8001", "host1:8001"]
        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(
            restored.shutdown_worker_grpc_addrs, config.shutdown_worker_grpc_addrs
        )
        for size in (12, 13, 14):
            restored = RuntimeConfig.__new__(RuntimeConfig)
            restored.__setstate__(config.__getstate__()[:size])
            self.assertEqual(restored.shutdown_worker_grpc_addrs, [])

    def test_output_dispatcher_worker_count_round_trip(self):
        config = RuntimeConfig()
        config.output_dispatcher_worker_count = 3
        config.prefill_progress_slot = "/tmp/rank0.slot"
        config.torch_cuda_pool_prealloc_mb = 0
        config.torch_cuda_pool_prealloc_safety_mb = 2048

        restored = pickle.loads(pickle.dumps(config))

        self.assertEqual(restored.output_dispatcher_worker_count, 3)
        self.assertEqual(restored.prefill_progress_slot, "")
        self.assertEqual(restored.torch_cuda_pool_prealloc_mb, 0)
        self.assertEqual(restored.torch_cuda_pool_prealloc_safety_mb, 2048)
        previous = RuntimeConfig.__new__(RuntimeConfig)
        previous.__setstate__(config.__getstate__()[:14])
        self.assertEqual(previous.output_dispatcher_worker_count, 3)
        self.assertEqual(previous.torch_cuda_pool_prealloc_mb, -1)
        self.assertEqual(previous.torch_cuda_pool_prealloc_safety_mb, 8192)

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


if __name__ == "__main__":
    unittest.main()
