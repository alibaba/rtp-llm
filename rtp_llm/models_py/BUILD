load("//bazel:arch_select.bzl", "requirement")

py_library(
    name = "decoder_cache_helpers",
    srcs = ["model_desc/decoder_cache.py"],
    visibility = ["//visibility:public"],
)

# Leaf startup flags are also imported by standalone collective/kernel users.
py_library(
    name = "optimization_settings",
    srcs = ["prefill_optimization.py", "mtp_optimization.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "utils",
    srcs = glob([
        "utils/*.py",
    ]),
)

# flashinfer-python is only available for CUDA12
flashinfer = ["flashinfer-python"]
deep = ["deep_gemm", "deep_ep"]
gc_moe = ["gc_moe"]
flashmla = ["fast-hadamard-transform", "flash-mla", "tilelang"]
rtp_kernel = ["rtp-kernel"]
flashattn = ["flash_attn","flash-attn-3"]
requirement(flashinfer)
requirement(deep)
requirement(gc_moe)
requirement(flashmla)
requirement(rtp_kernel)
requirement(flashattn)


filegroup(
    name = "cutlass_moe_config",
    srcs = glob(["kernels/cuda/fp8_kernel/cutlass_groupgemm/*"]),
    visibility = ["//visibility:public"],
)

py_library(
    name = "tile_kernels_mhc",
    srcs = glob([
        "3rdparty/__init__.py",
        "3rdparty/tile_kernels/*.py",
        "3rdparty/tile_kernels/**/*.py",
    ]),
    visibility = ["//visibility:public"],
)

py_library(
    name = "modules",
    srcs = glob([
        "modules/*.py",
        "modules/**/*.py",
    ]),
    data = [":cutlass_moe_config", "kernels/cuda/prefill_cpu_ops.cc", "kernels/cuda/mtp_frontend.cu"],
    deps = [
        ":utils",
        ":optimization_settings",
        ":tile_kernels_mhc",
        "//rtp_llm/models_py/sampling:sampling",
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
        "//rtp_llm/models_py/distributed:deepep_wrapper",
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/models_py/distributed:user_buffers",
    ] + select({
        # cuda13 lock omits flashinfer-python and deep_ep → only deep_gemm.
        "@//:using_cuda13_x86": ["deep_gemm", "gc_moe"],
        "@//:using_cuda13_arm": ["deep_gemm", "gc_moe"],
        "@//:using_cuda12": flashinfer + deep,
        "@//:using_ppu": deep,
        "@//:using_rocm": [
            "//rtp_llm/models_py/modules/base/rocm:rocm_base",
            "//rtp_llm/models_py/modules/base/rocm:trt_allreduce",
        ],
        "//conditions:default": [],
    }) + select({
        "@//:using_cuda13_x86": flashmla,
        "@//:using_cuda13_arm": flashmla,
        "@//:using_cuda12_9_x86": flashmla,
        "@//:using_cuda12_arm": flashmla,
        "//conditions:default": [],
    }) + select({
        # rtp_kernel built from gitlab cuda_extension main against torch 2.11+cu130.
        "@//:using_cuda13_x86": rtp_kernel,
        "@//:using_cuda13_arm": rtp_kernel,
        "@//:using_cuda12_9_x86": rtp_kernel,
        "@//:using_cuda12_arm": rtp_kernel,
        "//conditions:default": [],
    }) + select({
        # flash_attn / flash_attn_3: deferred rebuild.
        "@//:using_cuda13_x86": [],
        "@//:using_cuda13_arm": [],
        "@//:using_cuda12_9_x86": flashattn,
        "@//:using_cuda12_arm": flashattn,
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

py_test(
    name = "hy4_ihc_aot_test",
    srcs = ["modules/hy_v4/test_ihc_aot.py"],
    main = "modules/hy_v4/test_ihc_aot.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)


py_test(
    name = "hy4_ihc_fast_launch_test",
    srcs = ["modules/hy_v4/test_ihc_fast_launch.py"],
    main = "modules/hy_v4/test_ihc_fast_launch.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "1", "RTP_GLM5_PREFILL_OPTIMIZE": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "hy4_ihc_test",
    srcs = ["modules/hy_v4/test_ihc.py"],
    main = "modules/hy_v4/test_ihc.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "hy4_mega_moe_layout_test",
    srcs = ["modules/glm5_mega_moe/test_fused_moe_wrapper_layout.py"],
    main = "modules/glm5_mega_moe/test_fused_moe_wrapper_layout.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

py_test(
    name = "glm5_mega_moe_se_test",
    srcs = ["modules/glm5_mega_moe/test_mega_moe_se.py"],
    main = "modules/glm5_mega_moe/test_mega_moe_se.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

py_test(
    name = "glm5_mega_moe_nvfp4_test",
    srcs = ["modules/glm5_mega_moe/test_mega_moe_nvfp4.py"],
    main = "modules/glm5_mega_moe/test_mega_moe_nvfp4.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "glm5_mega_moe_nvfp4_ep_test",
    srcs = [
        "modules/glm5_mega_moe/test_mega_moe_nvfp4.py",
        "modules/glm5_mega_moe/test_mega_moe_nvfp4_ep.py",
    ],
    main = "modules/glm5_mega_moe/test_mega_moe_nvfp4_ep.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "2"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "2"},
)

py_test(
    name = "gc_moe_contract_test",
    srcs = ["modules/glm5_gc_moe/test_gc_moe_contract.py"],
    main = "modules/glm5_gc_moe/test_gc_moe_contract.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "hy4_attention_sink_test",
    srcs = ["modules/factory/attention/cuda_mla_impl/test_hy4_sink.py"],
    main = "modules/factory/attention/cuda_mla_impl/test_hy4_sink.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
)

py_test(
    name = "hy4_attention_contract_test",
    srcs = ["modules/factory/attention/cuda_mla_impl/hy4_attention_contract_test.py"],
    main = "modules/factory/attention/cuda_mla_impl/hy4_attention_contract_test.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
)

py_test(
    name = "hy4_attention_contract_baseline_test",
    srcs = ["modules/factory/attention/cuda_mla_impl/hy4_attention_contract_test.py"],
    main = "modules/factory/attention/cuda_mla_impl/hy4_attention_contract_test.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"RTP_LLM_CP_PREFILL_PIPELINE_OPT": "0"},
)

py_library(
    name = "dsv4_fused_kernel_sources",
    srcs = [
        "modules/dsv4/_fused_inv_rope_fp8_quant_triton.py",
        "modules/dsv4/_fused_rmsnorm_rope_triton.py",
        "modules/dsv4/_rope_only_triton.py",
        "modules/dsv4/moe/_mega_input_pack_triton.py",
    ],
    visibility = ["//visibility:public"],
)

# Export sitecustomize.py for test targets to fix nvidia-cutlass-dsl import
exports_files(["modules/factory/sitecustomize.py"])

py_library(
    name = "pinned_mla_cache",
    srcs = ["modules/factory/attention/cuda_mla_impl/pinned_mla_cache.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "modules_cuda",
    srcs = glob([
        "modules/cuda/*.py",
        "modules/cuda/**/*.py",
    ]),
    visibility = [":__subpackages__"],
)

py_library(
    name = "modules_rocm",
    srcs = glob([
        "modules/rocm/*.py",
        "modules/rocm/**/*.py",
    ]),
    visibility = [":__subpackages__"],
)

py_library(
    name = "kernels",
    srcs = glob([
        "kernels/*.py",
        "kernels/**/*.py",
    ]),
    data = ["kernels/cuda/prefill_cpu_ops.cc", "kernels/cuda/mtp_frontend.cu"],
    deps = [":optimization_settings"],
)

py_library(
    name = "configs",
    srcs = glob([
        "configs/*.py",
    ]),
    visibility = ["//visibility:public"],
)

py_library(
    name = "models",
    srcs = ["prefill_optimization.py", "mtp_optimization.py"] + glob([
        "model_desc/*.py",
        "model_desc/**/*.py",
    ]),
    deps = [
        ":utils",
        ":modules",
        ":kernels",
        ":configs",
        "//rtp_llm/model_loader:loader",
    ] + select({
        "@//:using_cuda12": [
            ":modules_cuda",
        ],
        "@//:using_rocm": [
            ":modules_rocm"
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)
