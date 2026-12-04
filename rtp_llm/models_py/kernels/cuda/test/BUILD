load("//rtp_llm/models_py/test:defs.bzl", "models_py_test")

load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")
load("//rtp_llm/models_py/modules/dsv4/test:defs.bzl", "dsv4_sm120_py_test")

_CUDA_ONLY = select({
    "@//:using_cuda": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

_CUDA13_X86_ONLY = select({
    "@//:using_cuda13_x86": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

py_test (
    name = "per_token_group_quant_8bit_test",
    srcs = ["per_token_group_quant_8bit_test.py"],
    deps = py_test_deps,
    # Not sm90-bound: the op under test has an sm86 cubin, but the in-test Triton
    # reference stores fp8e4nv, which Triton only allows at capability >= 89.
    # A10 (sm86) would hard-fail, so this runs on L20 (sm89) instead of H20.
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "cutlass_fp8_grouped_gemm_test",
    srcs = ["cutlass_fp8_grouped_gemm_test.py"],
    deps = py_test_deps,
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test (
    name = "cutlass_w4a8_group_gemm_test",
    srcs = ["cutlass_w4a8_group_gemm_test.py"],
    deps = py_test_deps,
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test (
    name = "per_tensor_scaled_fp8_quant_test",
    srcs = ["per_tensor_scaled_fp8_quant_test.py"],
    deps = py_test_deps,
    # Verified on L20_CU13 (sm89): bit-exact (torch.equal) vs the torch
    # float8_e4m3fn reference across 18 shapes, 0 skips. The CUDA13 AOT arch
    # list covers 8.9.
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "per_token_scaled_fp8_quant_test",
    srcs = ["per_token_scaled_fp8_quant_test.py"],
    deps = py_test_deps,
    # Verified on L20_CU13 (sm89): bit-exact (torch.equal) vs the torch
    # float8_e4m3fn reference across 18 shapes, 0 skips.
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "cutlass_fp4_scaled_mm_test",
    srcs = ["cutlass_fp4_scaled_mm_test.py"],
    deps = py_test_deps,
    tags = ["manual"],
)

py_test (
    name = "pack_ue8m0_kernel_test",
    srcs = ["pack_ue8m0_kernel_test.py"],
    deps = py_test_deps,
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "ue8m0_layout_policy_test",
    srcs = ["ue8m0_layout_policy_test.py"],
    deps = py_test_deps,
    env = {"CUDA_VISIBLE_DEVICES": ""},
    target_compatible_with = _CUDA_ONLY,
)

py_test(
    name = "fp8_quant_kernel_selection_test",
    srcs = ["fp8_quant_kernel_selection_test.py"],
    deps = py_test_deps,
    target_compatible_with = _CUDA_ONLY,
)

dsv4_sm120_py_test(
    name = "sm120_fp8_quant_invariance_test",
    src = "sm120_fp8_quant_invariance_test.py",
    deps = py_test_deps,
)

dsv4_sm120_py_test(
    name = "sm120_fp8_quant_multidevice_test",
    src = "sm120_fp8_quant_multidevice_test.py",
    gpu_count = 2,
    deps = py_test_deps,
)

py_test (
    name = "fp8_quant_gemm_microbench",
    srcs = ["fp8_quant_gemm_microbench.py"],
    deps = py_test_deps,
    tags = ["manual"],
)

py_test(
    name = "test_xqa_batch_decode",
    srcs = ["test_xqa_batch_decode.py"],
    deps = py_test_deps + select({
        "@//:using_cuda12_9_x86": ["//rtp_llm:flashinfer-python"],
        "@//:using_cuda13_x86": ["//rtp_llm:flashinfer-python"],
        "@//:cuda_pre_12_9": ["//rtp_llm:flashinfer-python"],
        "//conditions:default": [],
    }),
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

cuda13_sm100_py_test(
    name = "fused_silu_mul_token_quant_batched_test",
    srcs = ["fused_silu_mul_token_quant_batched_test.py"],
    deps = py_test_deps,
    only_x86 = True,
)

py_test(
    name = "deepgemm_compat_cpu_test",
    srcs = ["deepgemm_compat_test.py"],
    main = "deepgemm_compat_test.py",
    args = ["DeepGemmCompatCpuTest"],
    env = {"CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"},
    deps = py_test_deps + [
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py:tile_kernels_mhc",
    ] + select({
        "@//:using_cuda13_x86": ["//rtp_llm:deep_gemm"],
        "//conditions:default": [],
    }),
    # Reserve one L20 worker for libcuda.so.1 via rtp_llm.ops.compute_ops while
    # exposing zero GPUs (GPU_COUNT=0) to the test; restricted to x86 CUDA 13
    # until cuda13_arm parity is enabled.
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    target_compatible_with = _CUDA13_X86_ONLY,
)

dsv4_sm120_py_test(
    name = "deepgemm_compat_sm120_test",
    src = "deepgemm_compat_test.py",
    args = ["-k", "DeepGemmCompatGpuTest"],
    deps = py_test_deps + select({
        "@//:using_cuda13_x86": ["//rtp_llm:deep_gemm"],
        "//conditions:default": [],
    }),
)

models_py_test(
    name = "qwen4_mtp_norm_test",
    src = "qwen4_mtp_norm_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

py_test(
    name = "auto_legacy_quant_dispatch_test",
    srcs = ["auto_legacy_quant_dispatch_test.py"],
    deps = py_test_deps,
)

dsv4_sm120_py_test(
    name = "test_sm120_moe_bindings",
    src = "test_sm120_moe_bindings.py",
    deps = py_test_deps + select({
        "@//:using_cuda13_x86": [
            "//rtp_llm:deep_gemm",
            "//rtp_llm:flashinfer-python",
        ],
        "//conditions:default": [],
    }),
    timeout = "long",
)
