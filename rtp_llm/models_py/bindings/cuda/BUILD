load("//:def.bzl", "copts", "cuda_copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

package(default_visibility=["//rtp_llm:__subpackages__"])

cc_library(
    name = "cuda_host_utils",
    srcs = [
        "cuda_host_utils.cc",
    ],
    hdrs = [
        "cuda_host_utils.h",
    ],
    deps = torch_deps() + [
        "//rtp_llm/cpp/utils:core_utils",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    implementation_deps = [
        "//rtp_llm/cpp/utils:stack_trace",
        "//rtp_llm/cpp/config:config_modules",
        "@local_config_cuda//cuda:cublas_headers",
        "@local_config_cuda//cuda:cuda_driver",
        "@local_config_cuda//cuda:nvml",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_utils_cu",
    hdrs = [
        "cuda_fp8_utils.h",
        "cuda_type_utils.cuh",
        "cuda_bf16_fallbacks.cuh",
        "reduce_kernel_utils.cuh"
    ] + select({
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/rocm:rocm_types_hdr",
        ],
        "//conditions:default": [],
    }),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "launch_utils",
    hdrs = [
        "launch_utils.h",
    ],
    copts = copts(),
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "trt_utils",
    hdrs = [
        "trt_utils.h",
    ],
    deps = [
        ":cuda_host_utils",
        "//rtp_llm/cpp/utils:math_utils",
        "//rtp_llm/cpp/utils:core_utils",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda",
    srcs = [
    ],
    deps = [
        ":cuda_host_utils",
        "//rtp_llm/cpp/utils:core_utils",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
        "//3rdparty/trt_beam_search:trt_beam_search_impl",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)

# --- Bindings targets (original models_py/bindings/cuda targets) ---

cc_library(
    name = "split_kv_cache_copy",
    srcs = ["SplitKvCacheCopy.cc"],
    hdrs = ["SplitKvCacheCopy.h"],
    copts = copts(),
    deps = torch_deps() + [
        "//rtp_llm/models_py/bindings/common/kernels:sm_copy_kernel",
        ":cuda_host_utils",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "no_block_copy",
    srcs = ["NoBlockCopy.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/models_py/bindings:no_block_copy_hdr",
        "//rtp_llm/models_py/bindings/common/kernels:copy_tile_kernel",
        "//rtp_llm/cpp/utils:core_utils",
        ":split_kv_cache_copy",
        ":cuda_host_utils",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
    alwayslink = 1,
)

cc_library(
    name = "bf16_gemm_op",
    srcs = [
        "Bf16GemmOp.cc",
    ],
    hdrs = [
        "Bf16GemmOp.h",
    ],
    copts = cuda_copts(),
    deps = torch_deps() + [
        "//rtp_llm/models_py/bindings/cuda/kernels:skinny_bf16_gemm",
        "@local_config_cuda//cuda:cublas",
        "@local_config_cuda//cuda:cublas_headers",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "per_token_group_quant_fp8",
    srcs = [
        "PerTokenGroupQuantFp8.cc",
    ],
    hdrs = [
        "PerTokenGroupQuantFp8.h",
    ],
    copts = cuda_copts(),
    deps = torch_deps() + [
        ":cuda_host_utils",
        "@local_config_cuda//cuda:cuda_headers",
        "//rtp_llm/models_py/bindings/common:common",
        "//rtp_llm/models_py/bindings/cuda/kernels:cuda_quantization",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_bindings",
    srcs = glob([
        "*.cc",
    ], exclude = [
        "Bf16GemmOp.cc",
        "PerTokenGroupQuantFp8.cc",
        "RegisterCudaOps.cc",
        "SplitKvCacheCopy.cc",
        "NoBlockCopy.cc",
        "cuda_host_utils.cc",
    ]),
    hdrs = glob([
        "*.h",
    ], exclude = [
        "Bf16GemmOp.h",
        "PerTokenGroupQuantFp8.h",
        "SplitKvCacheCopy.h",
        "cuda_host_utils.h",
        "launch_utils.h",
        "cuda_fp8_utils.h",
        "trt_utils.h",
    ]),
    copts = cuda_copts(),
    deps = torch_deps() + [
        ":cuda_host_utils",
        ":per_token_group_quant_fp8",
        "@local_config_cuda//cuda:cuda_headers",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//rtp_llm/models_py/bindings/core:types_hdr",
        "//rtp_llm/models_py/bindings/cuda/kernels:scaled_fp8_quant",
        "//rtp_llm/models_py/bindings/cuda/kernels:cuda_graph_prepare",
        "//rtp_llm/models_py/bindings/common/kernels:kernels_ep_util",
        "//rtp_llm/models_py/bindings/common/kernels:kernels_kv_cache",
        "//rtp_llm/models_py/bindings/cuda/kernels:fast_topk",
        "//rtp_llm/models_py/bindings/cuda/kernels:persistent_topk",
        "//rtp_llm/models_py/bindings/cuda/kernels:dsv4_persistent_topk",
        "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_bf16",
        "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_fp32",
        "//rtp_llm/models_py/bindings/cuda/kernels:dsv4_top_k_per_row_prefill",
        "//rtp_llm/models_py/bindings/cuda/kernels:mha_paged_attn_plan",
        "//rtp_llm/models_py/bindings/cuda/kernels:fused_rope_fp8_kvcache",
        "//rtp_llm/models_py/bindings/cuda/kernels:mla_quant_kernel",
        "//rtp_llm/models_py/bindings/cuda/kernels:p2p_all_reduce_ops",
        "//rtp_llm/models_py/bindings:op_defs",
        "//rtp_llm/models_py/bindings/common:common",
        "//rtp_llm/cpp/config:model_config",
        "//rtp_llm/models_py/bindings/cuda/kernels:user_buffers",
        "//rtp_llm/models_py/bindings/cuda/kernels:nvlink_fused_ar_norm_quant",
        "//rtp_llm/cpp/utils:profiling_scope",
    ] + select({
        # topk_v3's cluster-launch kernels need cooperative_groups::this_cluster,
        # which the PPU toolkit lacks; python indexer.py degrades via hasattr.
        "@//:using_ppu": [],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/cuda/kernels:topk_v3",
            "//rtp_llm/models_py/bindings/cuda/kernels:dsv41_grouped_score_bounds",
            "//rtp_llm/models_py/bindings/cuda/kernels:topk_v3_tie_break",
            "//rtp_llm/models_py/bindings/cuda/kernels:lamport_fused_ar_quant",
        ],
    }) + select({
        "@//:using_cuda12_9": [
            "//rtp_llm/models_py/bindings/cuda/kernels:scaled_fp4_quant",
        ],
        "@//:using_cuda13_x86": [
            "//rtp_llm/models_py/bindings/cuda/kernels:scaled_fp4_quant",
        ],
        "@//:using_cuda13_arm": [
            "//rtp_llm/models_py/bindings/cuda/kernels:scaled_fp4_quant",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "cuda_bindings_base",
    hdrs = [
        "RegisterBaseBindings.hpp",
    ],
    copts = copts(),
    deps = [
        "//rtp_llm/models_py/bindings:register_ops_hdr",
        "//rtp_llm/models_py/bindings/cuda/kernels:mla_quant_kernel",
        "//rtp_llm/models_py/bindings/cuda/kernels:fused_rope_fp8_kvcache",
        "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_bf16",
        "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_fp32",
        "//rtp_llm/models_py/bindings/cuda/kernels:dsv4_top_k_per_row_prefill",
        ":cuda_bindings",
        "//rtp_llm/models_py/bindings/cuda/kernels:v41_quantization",
    ],
    visibility = ["//visibility:public"],
    alwayslink = 1,
)

cc_library(
    name = "cuda_attn_bindings_base",
    hdrs = [
        "RegisterAttnOpBindings.hpp"
    ],
    copts = copts(),
    deps = [
        "//rtp_llm/models_py/bindings:register_ops_hdr",
        ":cuda_bindings",
    ],
    visibility = ["//visibility:public"],
    alwayslink = 1,
)

cc_library(
    name = "cuda_bindings_register",
    srcs = [
        "RegisterCudaOps.cc",
    ],
    copts = copts() + ["-fno-strict-aliasing"],
    deps = [
        "//rtp_llm/models_py/bindings/cuda/kernels:expert_load",
        "//rtp_llm/models_py/bindings:register_ops_hdr",
        ":bf16_gemm_op",
        "//rtp_llm/models_py/bindings/common:common",
        "//rtp_llm/models_py/bindings/cuda/kernels:draft_embed_norm_quant",
        "//rtp_llm/models_py/bindings/cuda/kernels:fp8_splitk_utils",
        "//rtp_llm/models_py/bindings/cuda/kernels:causal_conv1d_fused",
        "//rtp_llm/models_py/bindings/cuda/kernels:fused_rope_fp8_kvcache",
        "//rtp_llm/models_py/bindings/cuda/kernels:gdn_fused_recurrent_norm_quant",
        "//rtp_llm/models_py/bindings/cuda/kernels:gdn_linear_replay_norm_quant",
        ":cuda_bindings",
        ":cuda_bindings_base",
        ":cuda_attn_bindings_base",
    ],
    visibility = ["//visibility:public"],
    alwayslink = 1,
)

cc_library(
    name = "crc_block_copy",
    srcs = ["CrcBlockCopy.cu"],
    copts = cuda_copts(),
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache:crc_dump_writer",
        "//rtp_llm/models_py/bindings:crc_block_copy_hdr",
        "//rtp_llm/models_py/bindings/common/kernels:copy_tile_kernel",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + select({
        "//:using_cuda13_arm": ["@nvcomp_cuda13_arm//:crc32"],
        "//conditions:default": ["@nvcomp_cuda13_x86//:crc32"],
    }),
    visibility = ["//visibility:public"],
)
