load("@arch_config//:arch_select.bzl", "requirement")

# Import-only dependency checks reuse the production Python 3.10 adapter.
exports_files(["modules/dsv41/vision_swiglu.py"])

py_library(
    name = "utils",
    srcs = glob([
        "utils/*.py",
    ]),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:ops",
        "//rtp_llm:torch",
    ],
)

py_library(
    name = "v41_ppu_contract",
    srcs = [
        "modules/dsv41/ppu/__init__.py",
        "modules/dsv41/ppu/backend.py",
        "modules/dsv41/ppu/moe_precision.py",
        "modules/dsv41/ppu/quant_mode.py",
        "modules/dsv41/ppu/native_protocol.py",
        "modules/dsv41/ppu/pd_handoff.py",
        "modules/dsv41/ppu/replay_policy.py",
        "modules/dsv41/ppu/dspark_modes.py",
        "modules/dsv41/ppu/optimization_config.py",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "v41_ppu_row_metadata",
    srcs = ["modules/dsv41/ppu/row_metadata.py"],
    deps = [
        ":v41_ppu_contract",
        "//rtp_llm:torch",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "v41_ppu_overlap",
    srcs = [
        "modules/dsv41/ppu/overlap_resources.py",
        "modules/dsv41/ppu/projection_streams.py",
        "modules/dsv41/ppu/verify_moe_overlap.py",
        "modules/dsv41/ppu/_quant.py",
    ],
    deps = [
        ":v41_ppu_contract",
        "//rtp_llm:torch",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "v41_ppu_moe",
    srcs = [
        "kernels/ppu/jit/sglang_jit.py",
        "kernels/ppu/runtime.py",
        "modules/dsv41/ppu/_quant.py",
        "modules/dsv41/ppu/cp_prefill_fake_routes.py",
        "modules/dsv41/ppu/grouped_projection.py",
        "modules/dsv41/ppu/linear.py",
        "modules/dsv41/ppu/local_prefill_sg_ops.py",
        "modules/dsv41/ppu/mega_gate.py",
        "modules/dsv41/ppu/ptpc_quant.py",
        "modules/dsv41/ppu/quant_conversion.py",
        "modules/dsv41/ppu/gc_decode_moe.py",
        "modules/dsv41/ppu/input_packer.py",
        "modules/dsv41/ppu/moe.py",
    ],
    deps = [
        ":v41_ppu_contract",
        "//rtp_llm:torch",
    ] + select({
        "@//:using_ppu": ["@pip_ppu_torch//gc_moe"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

_DSV41_PPU_SHARED_MODULES = [
    "modules/dsv41/ppu/rmsnorm.py",
    "modules/dsv41/ppu/rope.py",
    "modules/dsv41/ppu/optimization_config.py",
    "modules/dsv41/ppu/grouped_projection.py",
    "modules/dsv41/ppu/model.py",
    "modules/dsv41/ppu/ptpc_warmup.py",
    "modules/dsv41/ppu/model_weights.py",
    "modules/dsv41/ppu/eplb.py",
    "modules/dsv41/ppu/prefill_r32_remap.py",
    "modules/dsv41/ppu/transformer.py",
    "modules/dsv41/ppu/block.py",
    "modules/dsv41/ppu/decode_mhc.py",
    "modules/dsv41/ppu/decode_fusions.py",
    "modules/dsv41/ppu/layers.py",
    "modules/dsv41/ppu/ptpc_norm.py",
    "modules/dsv41/ppu/ptpc_norm_quant.py",
    "modules/dsv41/ppu/attention_layer.py",
    "modules/dsv41/ppu/cp_prefill_engram_gate.py",
    "modules/dsv41/ppu/cp_prefill_engram_rounds.py",
    "modules/dsv41/ppu/engram_peer.py",
    "modules/dsv41/ppu/cp_prefill_fake_routes.py",
    "modules/dsv41/ppu/cp_prefill_hc_expand.py",
    "modules/dsv41/ppu/cp_prefill_indexer_layout.py",
    "modules/dsv41/ppu/cp_prefill_local_swa_pack.py",
    "modules/dsv41/ppu/cp_prefill_paged_indexer.py",
    "modules/dsv41/ppu/cp_prefill_shared_global.py",
    "modules/dsv41/ppu/cp_prefill_shared_indexer.py",
    "modules/dsv41/ppu/cp_prefill_swa_batch.py",
    "modules/dsv41/ppu/mega_attention.py",
    "modules/dsv41/ppu/norm_store.py",
    "modules/dsv41/ppu/prefill_runtime.py",
    "modules/dsv41/ppu/row_metadata.py",
    "modules/dsv41/ppu/local_prefill_attention_provider.py",
    "modules/dsv41/ppu/local_prefill_indexer.py",
    "modules/dsv41/ppu/local_prefill_indexer_quant.py",
    "modules/dsv41/ppu/local_prefill_hierarchical_topk.py",
    "modules/dsv41/ppu/topk.py",
    "modules/dsv41/ppu/local_prefill_sg_ops.py",
    "modules/dsv41/ppu/local_prefill_qkv.py",
    "modules/dsv41/ppu/local_prefill_sg_topk.py",
    "modules/dsv41/ppu/local_prefill_sg_paged_indexer.py",
    "modules/dsv41/prefill/_hc_expand_triton.py",
    "kernels/ppu/jit/sglang_jit.py",
    "modules/dsv41/ppu/ced.py",
    "modules/dsv41/ppu/native_cache_adapter.py",
    "modules/dsv41/ppu/cp_sharding.py",
    "modules/dsv41/ppu/model_runtime.py",
    "modules/dsv41/ppu/dspark_model.py",
    "modules/dsv41/ppu/dspark_modes.py",
    "modules/dsv41/ppu/dspark_weights.py",
    "modules/dsv41/ppu/dspark_attention.py",
    "modules/dsv41/ppu/verify_transaction.py",
    "modules/dsv41/ppu/decode_graph.py",
    "modules/dsv41/ppu/graph_runtime.py",
    "modules/dsv41/ppu/graph_attention_layer.py",
    "modules/dsv41/ppu/graph_swa_write.py",
    "modules/dsv41/_v41_fused_qkv.py",
    "modules/dsv41/fp8/_v41_fp4_triton.py",
    "modules/dsv41/moe/_silu_mul_bf16_triton.py",
    "modules/dsv41/ppu/graph_indexer.py",
    "modules/dsv41/ppu/graph_packed_attention.py",
    "modules/dsv41/ppu/graph_metadata.py",
    "modules/dsv41/ppu/graph_moe.py",
    "modules/dsv41/ppu/dspark_graph.py",
    "modules/dsv41/ppu/verify_moe_overlap.py",
    "modules/dsv41/ppu/verify_ops.py",
    "modules/dsv41/ppu/tools/driver_graph_fidelity.py",
    "modules/dsv41/ppu/tools/driver_graph_modes.py",
    "modules/dsv41/ppu/packed_attention.py",
    "modules/dsv41/ppu/packed_prefill.py",
    "modules/dsv41/ppu/prefill_readback.py",
    "modules/dsv41/ppu/prefill_swa.py",
    "modules/dsv41/ppu/packed_decode.py",
    "modules/dsv41/ppu/fused_ops.py",
    "modules/dsv41/ppu/projection_streams.py",
    "modules/dsv41/ppu/overlap_resources.py",
    "modules/dsv41/ppu/tools/driver_optimized.py",
    "modules/dsv41/ppu/tools/driver_cp_sharding.py",
    "modules/dsv41/ppu/tools/driver_dspark_modes.py",
    "modules/dsv41/ppu/tools/driver_eplb.py",
]

filegroup(
    name = "v41_ppu_shared_sources",
    srcs = select({
        "@//:using_ppu": _DSV41_PPU_SHARED_MODULES + glob([
            "kernels/ppu/jit/dsv4_ppu/prefill_swiglu/**",
            "kernels/ppu/jit/dsv4_ppu/prefill_topk/**",
            "kernels/ppu/jit/dsv4_ppu/prefill_candidate_table/**",
        ]),
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "v41_dispatch_sources",
    srcs = [
        "__init__.py",
        "model_desc/deepseek_v41_model.py",
        "modules/__init__.py",
        "modules/dsv41/__init__.py",
        "modules/dsv41/backend.py",
        "modules/factory/attention/register.py",
        "modules/factory/fused_moe/register.py",
        "modules/factory/linear/register.py",
        "//rtp_llm:__init__.py",
        "//rtp_llm:utils/backend_registry.py",
    ],
    visibility = ["//visibility:public"],
)

# CPU-only subset of the DSv4 decode package: pure-torch modules plus the
# package __init__ chain, without the CUDA/testlib closure. The lazily
# imported paged/pool helpers (pool_slot_mapping, _pool_triton) are part of
# the closure: without them, enabling the paged or is_cuda branches under
# sandboxed runfiles raises ModuleNotFoundError instead of running the
# (pure-torch / triton-optional) helper.
py_library(
    name = "dsv4_decode_cpu",
    srcs = [
        "modules/__init__.py",
        "modules/dsv4/__init__.py",
        "modules/dsv4/_pool_triton.py",
        "modules/dsv4/decode/__init__.py",
        "modules/dsv4/decode/decode_attn_metadata.py",
        "modules/dsv4/decode/kv_write_decode_op.py",
        "modules/dsv4/fp8/__init__.py",
        "modules/dsv4/fp8/decode/__init__.py",
        "modules/dsv4/fp8/decode/pool_slot_mapping.py",
        "modules/dsv4/kv_cache_utils.py",
    ],
    data = [
        "//rtp_llm:__init__.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:torch",
    ],
)

# flashinfer-python ships in the cuda12 and cuda13 locks
flashinfer = ["flashinfer-python"]
deep = ["deep_gemm", "deep_ep"]
flashmla = ["fast-hadamard-transform", "flash-mla", "tilelang"]
rtp_kernel = ["rtp-kernel"]
flashattn2 = ["flash_attn"]
flashattn = flashattn2 + ["flash-attn-3"]
requirement(flashinfer)
requirement(deep)
requirement(flashmla)
requirement(["flash-mla-legacy"])
requirement(rtp_kernel)
requirement(flashattn)


filegroup(
    name = "cutlass_moe_config",
    srcs = glob(["kernels/cuda/fp8_kernel/cutlass_groupgemm/*"]),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "rocm_fp8_ptpc_hipb_solutions",
    srcs = [
        "modules/factory/linear/impl/rocm/data/fp8_ptpc_hipb_solutions.json",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "tile_kernels_mhc",
    srcs = glob([
        "3rdparty/__init__.py",
        "3rdparty/tile_kernels/*.py",
        "3rdparty/tile_kernels/**/*.py",
    ]),
    # The mhc kernels import tilelang at module scope; carry the wheel (and
    # its z3-solver/apache-tvm-ffi closure, via the pip pkg deps) in runfiles
    # instead of relying on the image's site-packages. Only the locks used by
    # the DSv4 lanes ship tilelang.
    deps = select({
        "@//:using_cuda13_x86": ["//rtp_llm:tilelang"],
        "@//:using_cuda13_arm": ["//rtp_llm:tilelang"],
        "@//:using_cuda12_9_x86": ["//rtp_llm:tilelang"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "dsv41_jit_sources",
    srcs = glob([
        "modules/dsv41/**/*.cu",
        "modules/dsv41/**/*.cuh",
        "modules/dsv41/**/*.cc",
        "modules/dsv41/**/*.cpp",
        "modules/dsv41/**/*.h",
        "modules/dsv41/**/*.LICENSE",
    ]),
    visibility = ["//visibility:public"],
)

_DSV4_PPU_MODULES = [
    "modules/dsv4/ppu/**/*.py",
    "modules/factory/linear/ppu_impl/fp8_linear.py",
] + _DSV41_PPU_SHARED_MODULES + [
    "modules/dsv41/ppu/test/test_model.py",
    "modules/dsv41/ppu/test/test_decode_graph.py",
    "modules/dsv41/ppu/test/graph_fidelity_role.py",
    "modules/dsv41/ppu/test/test_cp_sharding.py",
]
_DSV4_PPU_KERNELS = [
    "kernels/ppu/attention/**/*.py", "kernels/ppu/moe/**/*.py",
    "kernels/ppu/hc/**/*.py", "kernels/ppu/mtp/**/*.py",
    "kernels/ppu/jit/**/*.py", "kernels/ppu/runtime.py",
]

py_library(
    name = "modules",
    srcs = glob([
        "modules/*.py",
        "modules/**/*.py",
    ], exclude = _DSV4_PPU_MODULES) + select({
        "@//:using_ppu": glob(_DSV4_PPU_MODULES),
        "//conditions:default": [],
    }),
    data = [
        ":cutlass_moe_config",
        ":dsv41_jit_sources",
        "//rtp_llm/models_py/bindings/cuda/kernels:topk_v3_jit_headers",
        ":rocm_fp8_ptpc_hipb_solutions",
    ] + select({
        "@//:using_ppu": [":ppu_sources"],
        "//conditions:default": [],
    }),
    deps = [
        ":utils",
        ":kernels",
        ":tile_kernels_mhc",
        "//rtp_llm:warmup",
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
        "//rtp_llm/models_py/distributed:deepep_wrapper",
        "//rtp_llm/models_py/distributed:moriep_wrapper",
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/models_py/distributed:user_buffers",
    ] + select({
        # cuda13 locks ship flashinfer-python and deep-ep.
        "@//:using_cuda13_x86": flashinfer + deep,
        "@//:using_cuda13_arm": flashinfer + deep,
        "@//:using_cuda12": flashinfer + deep,
        "@//:using_ppu": deep + ["@pip_ppu_torch//gc_moe"],
        "@//:using_rocm": [
            "//rtp_llm/models_py/modules/base/rocm:rocm_base",
            "//rtp_llm/models_py/modules/base/rocm:trt_allreduce",
        ],
        "//conditions:default": [],
    }) + select({
        # cuda12_arm (kept from main) has no branch here: its lock ships none of these.
        "@//:using_cuda13_x86": ["flash-mla", "flash-mla-legacy", "fast-hadamard-transform", "tilelang"],
        "@//:using_cuda13_arm": ["flash-mla", "flash-mla-legacy", "tilelang"],
        "@//:using_cuda12_9_x86": flashmla,
        # Vendor wheels are already hash-pinned by the PPU lock. TileLang is
        # NVIDIA-only; PPU V4.1 uses sparse FlashMLA and the vendor Hadamard op.
        "@//:using_ppu": ["flash-mla", "fast-hadamard-transform"],
        "//conditions:default": [],
    }) + select({
        "@//:using_cuda13_x86": rtp_kernel,
        "@//:using_cuda13_arm": rtp_kernel,
        "@//:using_cuda12_9_x86": rtp_kernel,
        "@//:using_cuda12_arm": rtp_kernel,
        "//conditions:default": [],
    }) + select({
        "@//:using_cuda13_x86": flashattn2,
        "@//:using_cuda13_arm": [],
        "@//:using_cuda12_9_x86": flashattn,
        "@//:using_cuda12_arm": flashattn,
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

py_library(
    name = "dsv4_fused_kernel_sources",
    srcs = [
        "modules/dsv4/_fused_inv_rope_fp8_quant_triton.py",
        "modules/dsv4/_fused_rmsnorm_rope_triton.py",
        "modules/dsv4/_rope_only_triton.py",
    ],
    visibility = ["//visibility:public"],
)


# Export sitecustomize.py for test targets to fix nvidia-cutlass-dsl import
exports_files(["modules/factory/sitecustomize.py"])

exports_files(
    [
        "modules/dsv4/ppu/resources.py",
        "modules/dsv4/ppu/moe/ppu_ep_moe.py",
        "modules/dsv4/ppu/metadata/cache.py",
        "modules/dsv4/ppu/manifest.py",
    ],
    visibility = ["//rtp_llm/models_py/modules/dsv4/ppu/test:__pkg__"],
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
    name = "ppu_entrypoint",
    srcs = [
        "__init__.py",
        "modules/factory/attention/register.py",
        "modules/factory/fused_moe/register.py",
        "modules/factory/linear/register.py",
    ],
    deps = [
        "//rtp_llm:device",
        "//rtp_llm:utils",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "ppu_modules",
    # Keep the public PPU test closure aligned with the internal ppu_modules
    # target: the factory imports the shared model runtime during collection.
    srcs = [],
    deps = [
        ":ppu_entrypoint",
        ":modules",
        "//rtp_llm:models",
        "//rtp_llm:config",
        "//rtp_llm:device",
        "//rtp_llm:ops",
        "//rtp_llm:lora",
        "//rtp_llm:transformers",
        "//rtp_llm/model_loader:loader",
        "//rtp_llm:pydantic",
        "//rtp_llm:utils",
    ],
    data = [
        "//:rtp_compute_ops",
        "//:th_transformer",
        "//rtp_llm/libs:libth_transformer_config_so",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "kernels",
    srcs = glob([
        "kernels/*.py",
        "kernels/**/*.py",
    ], exclude = _DSV4_PPU_KERNELS) + select({
        "@//:using_ppu": glob(_DSV4_PPU_KERNELS),
        "//conditions:default": [],
    }),
)

py_library(
    name = "internal_kernels",
    srcs = glob(["kernels/ppu/**/*.py"], exclude = _DSV4_PPU_KERNELS) + select({
        "@//:using_ppu": glob(_DSV4_PPU_KERNELS),
        "//conditions:default": [],
    }),
    data = select({
        "@//:using_ppu": [":ppu_jit_sources"],
        "//conditions:default": [],
    }),
    deps = [
        "//rtp_llm:torch",
        "//rtp_llm:triton",
    ],
    visibility = ["//visibility:public"],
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
    srcs = glob([
        "model_desc/*.py",
        "model_desc/cuda_graph/*.py",
        "speculative/*.py",
    ]) + select({
        "@//:using_ppu": glob(["model_desc/deepseek_v4_ppu/**/*.py"]),
        "//conditions:default": [],
    }),
    deps = [
        ":utils",
        ":modules",
        ":kernels",
        ":configs",
        "//rtp_llm:warmup",
        "//rtp_llm/model_loader:loader",
    ] + select({
        "@//:using_cuda12": [
            ":modules_cuda",
        ],
        "@//:using_rocm": [
            ":modules_rocm"
        ],
        "//conditions:default": [],
    }) + select({
        # deepseek_v4_model.py lazily imports modules/dsv4/tilelang_kernels and
        # the DSv4 warmup reaches the mhc TileLang kernels; declare tilelang on
        # the owning library so its runfiles do not depend on the image's
        # site-packages install. z3-solver/apache-tvm-ffi ride along through the
        # tilelang pip pkg deps.
        "@//:using_cuda13_x86": ["//rtp_llm:tilelang"],
        "@//:using_cuda13_arm": ["//rtp_llm:tilelang"],
        "@//:using_cuda12_9_x86": ["//rtp_llm:tilelang"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

# PPU-native JIT sources retain their frozen relative include layout.
filegroup(
    name = "ppu_jit_sources",
    srcs = glob(["kernels/ppu/**/*.cuh", "kernels/ppu/**/*.h", "kernels/ppu/**/*.json", "kernels/ppu/**/*.patch", "kernels/ppu/**/NOTICE*", "kernels/ppu/**/LICENSE*"]),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "ppu_vision_test_sources",
    srcs = [
        "modules/dsv41/_vision_rope_triton.py",
        "modules/dsv41/vision_residual_add.py",
        "modules/dsv41/vision_downsample_triton.py",
        "modules/dsv41/vision_ppu.py",
        "kernels/ppu/jit/sglang_jit.py",
    ] + glob(["kernels/ppu/jit/dsv4_ppu/vision_activation/**"]),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "ppu_sources",
    srcs = glob([
        "model_desc/deepseek_v4_ppu/**/*.py",
        "modules/dsv4/ppu/**/*.py",
        "modules/factory/linear/ppu_impl/*.py",
        "modules/factory/fused_moe/ppu_impl/*.py",
        "kernels/ppu/**/*.py",
    ], exclude = ["**/test/**", "**/tests/**"]) + [":ppu_jit_sources", "//rtp_llm:models/deepseek_v4.py"],
    visibility = ["//visibility:public"],
)
