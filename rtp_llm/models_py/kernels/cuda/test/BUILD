load("//rtp_llm/models_py/test:defs.bzl", "models_py_test")

load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")
load("@pip_dsv4_test//:requirements.bzl", test_requirement = "requirement")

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
    deps = py_test_deps + [test_requirement("pytest")],
    tags = ["manual"],
)

py_test (
    name = "cutlass_fp4_scaled_mm_sm103_test",
    srcs = ["cutlass_fp4_scaled_mm_test.py"],
    main = "cutlass_fp4_scaled_mm_test.py",
    deps = py_test_deps + [test_requirement("pytest")],
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13"},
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
)

models_py_test(
    name = "qwen4_mtp_norm_test",
    src = "qwen4_mtp_norm_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

cuda13_sm100_py_test(
    name = "norm_ue8m0_quant_test",
    srcs = ["norm_ue8m0_quant_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
    ],
)

cuda13_sm100_py_test(
    name = "skinny_bf16_gemm_test",
    srcs = ["skinny_bf16_gemm_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py:modules",
    ],
)

cuda13_sm100_py_test(
    name = "sm103_kernels_fusion_bench_test",
    srcs = ["sm103_kernels_fusion_bench_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
        "//rtp_llm:flashinfer-python",
    ],
    tags = ["manual"],
)

cuda13_sm100_py_test(
    name = "gdn_fused_recurrent_norm_quant_test",
    srcs = ["gdn_fused_recurrent_norm_quant_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
        "//rtp_llm:flashinfer-python",
    ],
)

py_test(
    name = "gdn_skinny_opt_test",
    srcs = ["gdn_skinny_opt_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
    ] + select({
        "@//:using_cuda12_9_x86": ["//rtp_llm:flashinfer-python"],
        "@//:using_cuda13_x86": ["//rtp_llm:flashinfer-python"],
        "@//:cuda_pre_12_9": ["//rtp_llm:flashinfer-python"],
        "//conditions:default": [],
    }),
    env = {"GPU_COUNT": "1"},
    tags = [
        "H20_CU13",
    ],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "1",
    },
)
