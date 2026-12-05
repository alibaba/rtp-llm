load(":defs.bzl", "dsv4_py_test", "dsv4_py_test_group", "dsv4_sm100_py_test", "dsv4_sm120_py_test")

package(default_visibility = ["//visibility:public"])

_DSV4_TEST_DEPS = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
    "//rtp_llm:testlib",
]

_MODEL_TEST_DEPS = [
    "//rtp_llm/models_py:modules",
    "//rtp_llm:testlib",
]

# CPU math and mocked transport tests still need the CUDA13 Python import
# closure. Group related files to share Python startup and JIT cache setup.
_CP_HELPER_TESTS = [
    "test_cp_context_build",
    "test_cp_topk_idxs_align",
    "test_cp_pool_block_gather",
    "test_pool_reader",
    "test_cp_kv_allgather_restore",
    "test_cp_slot_mapping",
    "test_indexer_cp_assembler",
    "test_cp_workspace_combine_topk",
    "test_cp_attention_merge",
    "test_cp_attention_shard",
    "test_cp_async",
    "test_prefill_workspace",
]

_MODEL_CONTRACT_TESTS = [
    "test_mtp_hidden_buffer",
    "test_dspark_cuda_graph_contract",
    "test_dspark_runtime_config",
    "test_aux_hidden_capture",
    "test_prefill_fast_path",
    "test_hc_impl",
    "test_dsv4_kernel_jit_warmup",
    "test_layer_profiler_ranges",
]

# test_prefill_workspace and test_mtp_hidden_buffer hung silently in CI for
# 1.5-2h+ while holding four cards each, starving the pool; their normal
# runtimes are 11.5s and 16.6s. They stay in the lists above so the test_suites
# keep covering them, but are generated outside the loops below so they can
# carry an explicit "moderate" (300s) bound. The gpu_lock wrapper's runtime
# watchdog is the independent enforcement, and it also reports the node and
# cards and exits with a distinctive code.
_KNOWN_HANG_TESTS = [
    "test_prefill_workspace",
    "test_mtp_hidden_buffer",
]

_GPU_TESTS = [
    "test_cp_metadata_triton",
    "test_indexer_topk_backend",
    "test_fused_inv_rope_fp8_quant",
    "test_fused_rmsnorm_rope",
    "test_fused_rmsnorm_fp8_quant",
    "test_rope_only",
]

# test_cp_async mocks the imported CP module and must run in its own process,
# separate from standalone tests that replace the package in sys.modules.
_CP_INDIVIDUAL_TESTS = ["test_prefill_workspace", "test_indexer_cp_assembler", "test_cp_async"]
_CP_GROUP_TESTS = [name for name in _CP_HELPER_TESTS if name not in _CP_INDIVIDUAL_TESTS]
_CP_GROUP_NAMES = ["dsv4_cp_group_0", "dsv4_cp_group_1"]
_MODEL_INDIVIDUAL_TESTS = [
    "test_mtp_hidden_buffer",
    "test_hc_impl",
    "test_dsv4_kernel_jit_warmup",
    "test_layer_profiler_ranges",
]
_MODEL_GROUP_TESTS = [name for name in _MODEL_CONTRACT_TESTS if name not in _MODEL_INDIVIDUAL_TESTS]

[
    dsv4_py_test(name = name, deps = _DSV4_TEST_DEPS)
    for name in _CP_INDIVIDUAL_TESTS
    if name != "test_prefill_workspace"
]

[
    dsv4_py_test_group(
        name = group_name,
        sources = _CP_GROUP_TESTS[index * 5:(index + 1) * 5],
        deps = _DSV4_TEST_DEPS,
    )
    for index, group_name in enumerate(_CP_GROUP_NAMES)
]

dsv4_py_test(
    name = "test_prefill_workspace",
    deps = _DSV4_TEST_DEPS,
    timeout = "moderate",
    env = {"RTP_TEST_WATCHDOG_SECONDS": "300"},
)

# Cache-clear recompile coverage: clearing the Triton device caches forces
# full JIT recompilation of all three CP metadata kernels, which dominates
# wall-clock on the ARM lane. Kept out of the default/PR lanes via the
# manual tag; run explicitly when touching the warmup/specialization
# contract. `heavy` documents the reason for the exclusion.
dsv4_py_test(
    name = "test_cp_metadata_triton_recompile",
    deps = _DSV4_TEST_DEPS,
    tags = [
        "heavy",
        "manual",
    ],
)

[
    dsv4_py_test(
        name = name,
        deps = _MODEL_TEST_DEPS + ([
            "//rtp_llm/models_py:tile_kernels_mhc",
        ] if name == "test_hc_impl" else []),
    )
    for name in _MODEL_INDIVIDUAL_TESTS + _GPU_TESTS
    if name not in _KNOWN_HANG_TESTS
]

dsv4_py_test_group(
    name = "dsv4_model_contract_group",
    sources = _MODEL_GROUP_TESTS,
    data = ["//rtp_llm/models_py:ppu_sources"],
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py:models"],
)

dsv4_py_test(
    name = "test_pipeline_stage_contract",
    deps = _MODEL_TEST_DEPS,
)

dsv4_py_test(
    name = "test_mtp_hidden_buffer",
    deps = _MODEL_TEST_DEPS,
    timeout = "moderate",
    env = {"RTP_TEST_WATCHDOG_SECONDS": "300"},
)

dsv4_sm100_py_test(
    name = "test_prefill_fast_path_cuda",
    extra_srcs = ["test_prefill_fast_path.py"],
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py:models"],
    only_x86 = True,
)

dsv4_py_test(
    name = "test_moe_warmup",
    gpu_count = 0,
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py:models"],
)

_PERF_TESTS = [
    "test_fused_inv_rope_fp8_quant_perf",
    "test_fused_rmsnorm_rope_perf",
    "test_rope_only_perf",
    "test_cp_restore_perf",
    "test_dsv4_tc_simt_overlap_perf",
]

# These historical fixtures compare duplicated local formulas instead of
# calling the production builders; they are not regression gate evidence.
[
    dsv4_py_test(
        name = name,
        tags = [
            "legacy_fixture",
            "manual",
        ],
        deps = _DSV4_TEST_DEPS,
    )
    for name in [
        "test_cp_via_concat_meta",
        "test_cp_indexer_seq_total",
    ]
]

[
    dsv4_py_test(
        name = name,
        tags = [
            "manual",
            "perf",
        ],
        deps = _MODEL_TEST_DEPS + [":dsv4_kernel_perf_utils"],
    )
    for name in _PERF_TESTS
]

py_library(
    name = "dsv4_test_utils",
    srcs = ["dsv4_test_utils.py"],
    deps = _DSV4_TEST_DEPS,
)

py_library(
    name = "dsv4_kernel_perf_utils",
    srcs = ["dsv4_kernel_perf_utils.py"],
)

# MoE coverage follows the production modules moved into the shared factory.
_MOVED_CONTRACT_TESTS = [
    "//rtp_llm/models_py/modules/factory/fused_moe/tests:test_strategy_select",
    "//rtp_llm/models_py/modules/factory/fused_moe/utils/test:test_chunked_moe",
]

_PAIRED_GPU_TESTS = [
    ":test_prefill_fast_path_cuda",
    "//rtp_llm/models_py/modules/factory/fused_moe/utils/test:test_shared_expert_executor",
    "//rtp_llm/models_py/modules/factory/fused_moe/utils/test:test_mega_moe_input_packer",
    "//rtp_llm/models_py/modules/factory/fused_moe/impl/cuda/executors/test:test_grouped_fp4_strategy_cuda_graph",
    "//rtp_llm/models_py/triton_kernels/moe/test:test_mega_moe_se_input_pack",
    "//rtp_llm/models_py/triton_kernels/moe/test:test_mega_moe_gate_pack_cuda13",
]

_DSV4_CUDA13_X86 = select({
    "@//:using_cuda13_x86": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

# Source-level CPU contracts for the SM120/CP prefill path.
py_test(
    name = "test_cp_host_staging_cpu",
    srcs = ["test_cp_host_staging_cpu.py"],
    deps = _MODEL_TEST_DEPS,
    env = {"CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"},
    target_compatible_with = _DSV4_CUDA13_X86,
)

# Imports libcuda.so.1 via rtp_llm.ops.compute_ops: pin to L20_CU13 with GPU_COUNT=0.
_SOURCE_LIBCUDA_CPU_TESTS = [
    "test_prefill_async_head_cpu",
    "test_suffix_gather_max_host_cpu",
]

[
    py_test(
        name = name,
        srcs = [name + ".py"],
        deps = _MODEL_TEST_DEPS,
        env = {
            "CUDA_VISIBLE_DEVICES": "",
            "GPU_COUNT": "0",
            "TRITON_INTERPRET": "1",
        } if name == "test_prefill_async_head_cpu" else {
            "CUDA_VISIBLE_DEVICES": "",
            "GPU_COUNT": "0",
        },
        exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
        tags = ["L20_CU13"],
        target_compatible_with = _DSV4_CUDA13_X86,
    )
    for name in _SOURCE_LIBCUDA_CPU_TESTS
]

dsv4_sm120_py_test(
    name = "test_indexer_topk_backend_sm120",
    src = "test_indexer_topk_backend.py",
    deps = _MODEL_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_sm120_small_batch_projections",
    deps = _MODEL_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_sm120_ordered_reduce_scatter",
    gpu_count = 8,
    args = ["-k", "test_producer_and_subgroup_reduction_8rank"],
    tags = ["manual"],
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py/triton_kernels:moe"],
)

dsv4_sm120_py_test(
    name = "test_sm120_ordered_reduce_scatter_4rank",
    src = "test_sm120_ordered_reduce_scatter.py",
    gpu_count = 4,
    args = ["-k", "test_producer_and_subgroup_reduction_4rank"],
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py/triton_kernels:moe"],
)

test_suite(
    name = "dsv4_cuda13_unit",
    tests = [":" + name for name in _CP_INDIVIDUAL_TESTS + _CP_GROUP_NAMES + _MODEL_INDIVIDUAL_TESTS + _GPU_TESTS] + [":test_moe_warmup", ":dsv4_model_contract_group", ":test_mega_inv_rope_fp8_quant"] + _MOVED_CONTRACT_TESTS + _PAIRED_GPU_TESTS,
)

# Keep the smaller historical selection for callers that request it explicitly;
# dsv4_cuda13_unit now covers the complete x86 CUDA13 suite.
test_suite(
    name = "dsv4_cuda13_cross_arch",
    tests = [":" + name for name in _GPU_TESTS] + [
        ":test_dsv4_kernel_jit_warmup",
        ":test_hc_impl",
        ":test_moe_warmup",
        ":test_layer_profiler_ranges",
    ] + _PAIRED_GPU_TESTS,
)

dsv4_sm100_py_test(
    name = "test_mega_inv_rope_fp8_quant",
    deps = _DSV4_TEST_DEPS,
    only_x86 = True,
)

dsv4_sm120_py_test(
    name = "test_sm120_batch_invariant_linear",
    args = [
        "-k",
        "not(test_nondefault_device_and_stream)",
    ],
    deps = _MODEL_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_sm120_batch_invariant_linear_multi_gpu",
    src = "test_sm120_batch_invariant_linear.py",
    gpu_count = 2,
    args = [
        "-k",
        "test_nondefault_device_and_stream",
    ],
    deps = _MODEL_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_hc_impl_sm120",
    src = "test_hc_impl.py",
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py:tile_kernels_mhc"],
)

dsv4_sm120_py_test(
    name = "test_dsv4_kernel_jit_warmup_sm120",
    src = "test_dsv4_kernel_jit_warmup.py",
    deps = _MODEL_TEST_DEPS,
)
