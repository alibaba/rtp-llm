load("//:def.bzl", "copts", "cuda_copts", "any_cuda_copts")
load("@local_config_cuda//cuda:build_defs.bzl", "cuda_default_copts_without_arch")
load("@arch_config//:arch_select.bzl", "torch_deps")
package(default_visibility = ["//rtp_llm:__subpackages__"])

sm100_cuda_copts = copts() + cuda_default_copts_without_arch() + [
    '--cuda-include-ptx=sm_100', '--cuda-gpu-arch=sm_100',
    '--cuda-include-ptx=sm_100a', '--cuda-gpu-arch=sm_100a',
    '--cuda-include-ptx=sm_103a', '--cuda-gpu-arch=sm_103a',
]

# The GLM5 TopK uses CTA clusters and requires SM90+.  CUDA Runtime reports
# this host as SM103, so emit an exact SM103 cubin alongside production SM100.
glm5_indexer_topk_cuda_copts = copts() + cuda_default_copts_without_arch() + [
    '-O3',
    # TopK is defined by exact FP32 ordering. The global CUDA defaults enable
    # ftz=true, which collapses distinct subnormal scores to zero in compares.
    '-nvcc_options=ftz=false',
    '--cuda-include-ptx=sm_100', '--cuda-gpu-arch=sm_100',
    '--cuda-include-ptx=sm_100a', '--cuda-gpu-arch=sm_100a',
    '--cuda-include-ptx=sm_103', '--cuda-gpu-arch=sm_103',
]

# The DeepSeek V4 TopK uses CTA clusters and requires SM90+. CUDA Runtime reports
# this host as SM103, so emit an exact SM103 cubin alongside production SM100.
dsv4_indexer_topk_cuda_copts = copts() + cuda_default_copts_without_arch() + [
    '-O3',
    # TopK is defined by exact FP32 ordering. The global CUDA defaults enable
    # ftz=true, which collapses distinct subnormal scores to zero in compares.
    '-nvcc_options=ftz=false',
    '--cuda-include-ptx=sm_100', '--cuda-gpu-arch=sm_100',
    '--cuda-include-ptx=sm_100a', '--cuda-gpu-arch=sm_100a',
    '--cuda-include-ptx=sm_103', '--cuda-gpu-arch=sm_103',
]

# DeepSelect uses Blackwell TMA and 256-bit memory operations. Compile only
# architecture-specific cubins. The small vendored subset uses C++17 syntax
# to work with RTP's Bazel CUDA wrapper as well as GCC 13 / CUDA 13.2.
deepselect_cuda_copts = [
    "-O3",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-nvcc_options=expt-relaxed-constexpr",
    "-nvcc_options=expt-extended-lambda",
    "-nvcc_options=use_fast_math",
    "-nvcc_options=ftz=false",
    "--cuda-include-ptx=sm_100a", "--cuda-gpu-arch=sm_100a",
    "--cuda-include-ptx=sm_103a", "--cuda-gpu-arch=sm_103a",
]

# Compile the same headers as the locked FlashInfer wheel (no extra download,
# Python dispatch or service-time JIT). These are the transitive header inputs
# of fast_topk_clusters_exact.cuh, including the TVM FFI check macro.
fi13 = {"@//:using_cuda13_x86": "pip_gpu_cuda13_torch", "@//:using_cuda13_arm": "pip_cuda13_arm_torch"}
fi_includes = ["flashinfer_python/site-packages/flashinfer/data/include", "apache_tvm_ffi/site-packages/tvm_ffi/include"]
fi_headers = ["flashinfer/" + h + ".cuh" for h in ["fast_topk_clusters_exact", "topk_common", "vec_dtypes"]]
tvm_headers = ["dlpack/dlpack.h"] + ["tvm/ffi/" + h + ".h" for h in ["error", "base_details", "c_api", "endian", "memory", "object"]]
draft_topk_hdrs = select(dict([
    (arch, ["@" + repo + "_flashinfer_python//:site-packages/flashinfer/data/include/" + h for h in fi_headers] +
           ["@" + repo + "_apache_tvm_ffi//:site-packages/tvm_ffi/include/" + h for h in tvm_headers])
    for arch, repo in fi13.items()
] + [("//conditions:default", [])]))
draft_topk_copts = select(dict([
    (arch, ["-DRTP_FLASHINFER_DRAFT_TOPK"] + ["-Iexternal/" + repo + "_" + inc for inc in fi_includes])
    for arch, repo in fi13.items()
] + [("//conditions:default", [])]))

cuda_deps = [
    "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
    ":cuda_utils_common",
    "@local_config_cuda//cuda:cuda_headers",
    "@local_config_cuda//cuda:cudart",
]

cc_library(
    name = "expert_load",
    srcs = ["expert_load.cu"],
    hdrs = ["expert_load.h"],
    deps = torch_deps() + [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    copts = cuda_copts(),
)

cc_library(
    name = "cuda_utils_common",
    hdrs = [
        "vec_dtypes.cuh",
        "util.h",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_fused_qk_rmsnorm",
    srcs = ["fused_qk_rmsnorm.cu"],
    hdrs = ["fused_qk_rmsnorm.h"],
    deps = cuda_deps + [
        "//rtp_llm/models_py/bindings/cuda:cuda_utils_cu",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
    ],
    copts = any_cuda_copts(),
    include_prefix = "src",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_no_aux_tc",
    srcs = ["no_aux_tc_kernels.cu"],
    hdrs = ["no_aux_tc_kernels.h"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_utils_cu",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ],
    copts = cuda_copts(),
)

cc_library(
    name = "scaled_fp8_quant",
    srcs = ["scaled_fp8_quant.cu"],
    hdrs = [
        "scaled_fp8_quant.h",
        "scaled_fp8_quant_utils.h",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_utils_cu",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "skinny_bf16_gemm",
    srcs = ["skinny_bf16_gemm.cu"],
    hdrs = ["skinny_bf16_gemm.h"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "scaled_fp4_quant",
    srcs = ["scaled_fp4_quant.cu"],
    hdrs = [
        "scaled_fp4_quant.h",
        "nvfp4_quant.cuh",
    ],
    deps = [
        "@cutlass4.0//:cutlass",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = sm100_cuda_copts + [
        "-DCUTLASS_ARCH_MMA_SM100_SUPPORTED",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_quantization",
    srcs = [
        "norm_ue8m0_quant.cu",
        "per_token_group_quant_8bit.cu",
        "per_token_group_quant_8bit_v2.cu",
    ],
    hdrs = [
        "norm_ue8m0_quant.h",
        "per_token_group_quant_8bit.h",
        "per_token_group_quant_8bit_v2.h",
    ],
    deps = [
        ":v41_quantization",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_utils_cu",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
)

cc_library(
    name = "ar_res_norm_quant_common",
    hdrs = ["ar_res_norm_quant_common.cuh"],
)

cc_library(
    name = "nvlink_fused_ar_norm_quant",
    srcs = ["nvlink_fused_ar_norm_quant.cu"],
    hdrs = ["nvlink_fused_ar_norm_quant.h"],
    deps = [
        ":ar_res_norm_quant_common",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "lamport_fused_ar_quant",
    srcs = ["lamport_fused_ar_quant.cu"],
    hdrs = ["lamport_fused_ar_quant.h"],
    deps = [
        ":ar_res_norm_quant_common",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = copts() + cuda_default_copts_without_arch() + [
        "-O3",
        "-nvcc_options=use_fast_math",
        "-nvcc_options=objdir-as-tempdir",
    ] + select({
        "@//:using_cuda13_arm": [
            "--cuda-include-ptx=sm_100",
            "--cuda-gpu-arch=sm_100",
            "--cuda-include-ptx=sm_103",
            "--cuda-gpu-arch=sm_103",
        ],
        "//conditions:default": [
            "--cuda-include-ptx=sm_90",
            "--cuda-gpu-arch=sm_90",
        ],
    }),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "draft_embed_norm_quant",
    srcs = ["draft_embed_norm_quant.cu"],
    hdrs = ["draft_embed_norm_quant.h"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "fp8_splitk_utils",
    srcs = ["fp8_splitk_utils.cu"],
    hdrs = ["fp8_splitk_utils.h"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "causal_conv1d_fused",
    srcs = ["causal_conv1d_fused.cu"],
    hdrs = ["causal_conv1d_fused.h"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "fast_topk",
    srcs = ["fast_topk.cu"],
    hdrs = ["fast_topk.h"],
    deps = [
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "persistent_topk",
    srcs = ["persistent_topk.cu"],
    hdrs = [
        "persistent_topk.h",
        "persistent_topk.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "attention_input_metadata",
    srcs = ["attention_input_metadata.cu"],
    hdrs = ["attention_input_metadata.h"],
    deps = [
        ":cuda_graph_prepare",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

# Vendored from vLLM (csrc/persistent_topk.cuh + csrc/topk.cu @ b55d830).
# Replaces torch.topk on the DSv4 indexer decode hot path:
#   K=512 / T_max=2048: torch.topk ~30us → this kernel ~5-10us.
# See dsv4_persistent_topk.h for the contract. Distinct from the legacy
# ``persistent_topk`` (rtp_llm:: namespace) above — the dsv4 variant lives
# in ``torch_ext::`` and writes -1 padding past per-row lengths inline.
cc_library(
    name = "dsv4_persistent_topk",
    srcs = ["dsv4_persistent_topk.cu"],
    hdrs = [
        "dsv4_persistent_topk.h",
        "dsv4_persistent_topk.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "dsv41_grouped_score_bounds",
    srcs = ["dsv41_grouped_score_bounds.cu"],
    hdrs = ["dsv41_grouped_score_bounds.h"],
    deps = [":cuda_utils_common"] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

# Exact radix-select TopK for the DeepSeek V4 decode indexer. This is kept separate
# from the vLLM-derived dsv4_persistent_topk so real-inference A/B tests can
# select either implementation without rebuilding.
cc_library(
    name = "topk_v3",
    srcs = ["topk_v3.cu"],
    hdrs = [
        "topk_v3.h",
        "topk_v3.cuh",
        "topk_v3_compat.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = dsv4_indexer_topk_cuda_copts,
    visibility = ["//visibility:public"],
)

filegroup(
    name = "topk_v3_jit_headers",
    srcs = ["topk_v3.cuh", "topk_v3_compat.cuh"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "deepselect_fp32",
    srcs = ["deepselect_fp32.cu", "draft_markov_topk.cu"],
    hdrs = ["deepselect_fp32.h"] + draft_topk_hdrs + glob([
        "deepselect/**/*.h",
        "deepselect/**/*.cuh",
    ]),
    copts = copts() + cuda_default_copts_without_arch() + draft_topk_copts + select({
        "@//:using_cuda13_x86": deepselect_cuda_copts,
        "@//:using_cuda13_arm": deepselect_cuda_copts,
        "@//:using_cuda12_9": deepselect_cuda_copts,
        "//conditions:default": [],
    }),
    deps = torch_deps() + [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + select({
        "@//:using_cuda13_x86": ["@cutlass4.0//:cutlass"],
        "@//:using_cuda13_arm": ["@cutlass4.0//:cutlass"],
        "@//:using_cuda12_9": ["@cutlass4.0//:cutlass"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "topk_v3_tie_break",
    srcs = ["topk_v3_tie_break.cu"],
    hdrs = [
        "topk_v3_tie_break.h",
        "topk_v3_tie_break.cuh",
    ],
    deps = [
        ":topk_v3",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = dsv4_indexer_topk_cuda_copts,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_graph_prepare",
    srcs = ["cuda_graph_prepare.cu"],
    hdrs = ["cuda_graph_prepare.h"],
    deps = ["//rtp_llm/models_py/bindings/common/kernels:fuse_copy_util"] + torch_deps() + select({
        "@//:using_cuda": [
            "@local_config_cuda//cuda:cuda_headers",
            "@local_config_cuda//cuda:cudart",
        ],
        "@//:using_rocm": [
            "@local_config_rocm//rocm:rocm_headers",
            "@local_config_rocm//rocm:hip",
        ],
        "//conditions:default": [],
    }),
    copts = any_cuda_copts(),
    visibility = ["//visibility:public"],
)

# Per-row TopK for the prefill phase of the DeepSeek-V4 indexer.
# Vendored from vLLM (csrc/sampler.cu::top_k_per_row_prefill). Hybrid:
# insertion-sort blocks for the first 12288 rows, radix-select beyond.
cc_library(
    name = "dsv4_top_k_per_row_prefill",
    srcs = ["dsv4_top_k_per_row_prefill.cu"],
    hdrs = [
        "dsv4_top_k_per_row_prefill.h",
        "dsv4_top_k_per_row_prefill.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "dspark_confidence",
    srcs = ["dspark_confidence.cu"],
    hdrs = ["dspark_confidence.h"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    # Statistics preserve ATen's FP32 subnormal and reduction semantics.
    copts = cuda_copts() + ["-nvcc_options=ftz=false"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "fused_rope_fp8_kvcache",
    srcs = [
        "fused_rope_fp8_kvcache.cu",
        "fused_rope_fp8_kvcache_bf16_nonorm.cu",
        "fused_rope_fp8_kvcache_bf16_norm.cu",
        "fused_rope_fp8_kvcache_fp16_nonorm.cu",
        "fused_rope_fp8_kvcache_fp16_norm.cu",
    ],
    hdrs = [
        "fused_rope_fp8_kvcache.h",
        "fused_rope_fp8_kvcache_internal.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "gdn_fused_recurrent_norm_quant",
    srcs = [
        "gdn_fused_recurrent_norm_quant.cu",
        "gdn_fused_recurrent_prefetch_bf16.cu",
        "gdn_fused_recurrent_prefetch_fp16.cu",
        "gdn_fused_recurrent_prefetch_fp32.cu",
        "gdn_fused_recurrent_splitv.cu",
    ],
    hdrs = [
        "gdn_fused_recurrent_norm_quant.h",
        "gdn_fused_recurrent_norm_quant_internal.cuh",
        "gdn_fused_recurrent_prefetch.cuh",
        "gdn_recurrent_utils.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "gdn_linear_replay_norm_quant",
    srcs = ["gdn_linear_replay_norm_quant.cu"],
    hdrs = [
        "gdn_linear_replay_norm_quant.h",
        "gdn_recurrent_utils.cuh",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "mtp_target_verify_prepare",
    srcs = ["mtp_target_verify_prepare.cu"],
    hdrs = ["mtp_target_verify_prepare.h"],
    deps = [
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/core:op_data",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "p2p_all_reduce_kernels",
    srcs = ["p2p_all_reduce.cu"],
    hdrs = ["p2p_all_reduce.h"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "p2p_all_reduce_ops",
    srcs = ["p2p_all_reduce_ops.cc"],
    deps = [
        ":p2p_all_reduce_kernels",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = copts(),
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "mha_paged_attn_plan",
    srcs = ["mha_paged_attn_plan.cu"],
    hdrs = ["mha_paged_attn_plan.h"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "mla_quant_kernel",
    srcs = ["mla_quant_kernel.cu"],
    hdrs = ["mla_quant_kernel.h"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_utils_cu",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ":cuda_utils_common",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_cu",
    deps = [
        ":cuda_no_aux_tc",
        ":cuda_quantization",
        ":cuda_fused_qk_rmsnorm",
        ":mla_quant_kernel",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "user_buffers",
    srcs = ["user_buffer/user_buffers.cu"],
    hdrs = ["user_buffer/user_buffers.h"],
    deps = [
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kernels_speculative_sampling",
    srcs = glob(["speculative_sampling/*.cu"]),
    hdrs = glob([
        "speculative_sampling/*.h",
        "speculative_sampling/*.cuh",
    ], exclude = ["speculative_sampling/sampling_host.h"]),
    deps = cuda_deps + [
        "//rtp_llm/models_py/bindings/cuda:launch_utils",
    ],
    copts = any_cuda_copts(),
    include_prefix = "src",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "speculative_sampling_host",
    srcs = ["speculative_sampling/sampling_host.cc"],
    hdrs = ["speculative_sampling/sampling_host.h"],
    deps = [
        ":kernels_speculative_sampling",
        "//rtp_llm/models_py/bindings/core:op_data",
        "//rtp_llm/models_py/bindings/cuda/kernels/sampling:host_utils",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kernels_mla",
    srcs = glob(["mla_kernels/*.cu"]),
    hdrs = glob([
        "mla_kernels/*.h",
        "mla_kernels/*.cuh",
    ]),
    deps = cuda_deps + [
        "//rtp_llm/cpp/utils:core_utils",
    ],
    copts = any_cuda_copts(),
    include_prefix = "src",
    visibility = ["//visibility:public"],
)


cc_library(
    name = "deepselect_bf16",
    srcs = ["deepselect_bf16.cu"],
    hdrs = ["deepselect_bf16.h"] + glob([
        "deepselect/**/*.h",
        "deepselect/**/*.cuh",
    ]),
    copts = copts() + cuda_default_copts_without_arch() + select({
        "@//:using_cuda13_x86": deepselect_cuda_copts,
        "@//:using_cuda13_arm": deepselect_cuda_copts,
        "@//:using_cuda12_9": deepselect_cuda_copts,
        "//conditions:default": [],
    }),
    deps = torch_deps() + [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + select({
        "@//:using_cuda13_x86": ["@cutlass4.0//:cutlass"],
        "@//:using_cuda13_arm": ["@cutlass4.0//:cutlass"],
        "@//:using_cuda12_9": ["@cutlass4.0//:cutlass"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)


cc_library(
    name = "v41_quantization",
    srcs = [
        "per_token_group_quant_8bit_v3.cu",
    ],
    hdrs = [
        "per_token_group_quant_8bit_v3.h",
    ],
    deps = [
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "//rtp_llm/models_py/bindings/cuda:cuda_utils_cu",
        ":cuda_utils_common",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    # Match legacy BF16 quantization, preserving finite subnormal inputs.
    copts = cuda_copts() + ["-nvcc_options=ftz=false"],
)
