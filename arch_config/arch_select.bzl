load("@pip_arm_torch//:requirements.bzl", requirement_arm = "requirement")

# to wrapper target relate with different system config
load("@pip_cpu_torch//:requirements.bzl", requirement_cpu = "requirement")
load("@pip_cuda12_arm_torch//:requirements.bzl", requirement_cuda12_arm = "requirement")
load("@pip_cuda13_arm_torch//:requirements.bzl", requirement_cuda13_arm = "requirement")
load("@pip_gpu_cuda12_9_torch//:requirements.bzl", requirement_gpu_cuda12_9 = "requirement")
load("@pip_gpu_cuda12_torch//:requirements.bzl", requirement_gpu_cuda12 = "requirement")
load("@pip_gpu_cuda13_torch//:requirements.bzl", requirement_gpu_cuda13 = "requirement")
load("@pip_gpu_rocm_torch//:requirements.bzl", requirement_gpu_rocm = "requirement")
load("@pip_ppu_torch//:requirements.bzl", requirement_ppu = "requirement")
load(
    "@rtp_cuda13_profile//:cuda13_requirements.bzl",
    "CUDA13_ARM_WHEEL_REQUIREMENTS",
    "CUDA13_X86_WHEEL_REQUIREMENTS",
)
load("@rtp_llm//bazel:defs.bzl", "copy_so")

# Endpoint and mirror seams, shared by open- and closed-source builds:
#   * every custom wheel below is served from the public rtp-opensource
#     bucket (rtp_llm/<arch>/); official torch wheels resolve from the
#     mirrors.aliyun.com pytorch mirror. Both are shared by open and closed
#     builds alike.
load("@internal_impls//:impls.bzl", "EMBEDDING_ARPC_IMPL", "SUBSCRIBE_IMPL")

# RDMA arch-selects live in the main repo's bazel package (see
# bazel/rdma_arch_select.bzl for why) and are re-exported here for the
# canonical @arch_config//:arch_select.bzl consumers. Both trees use this file
# verbatim; the internal overlay no longer shadows arch_config.
load("@rtp_llm//bazel:rdma_arch_select.bzl", _rdma_cache_store_deps = "cache_store_deps", _rdma_rdma_transport_deps = "rdma_transport_deps", _rdma_transfer_backend_deps = "transfer_backend_deps")

def cache_store_deps():
    _rdma_cache_store_deps()

def rdma_transport_deps():
    _rdma_rdma_transport_deps()

def transfer_backend_deps():
    _rdma_transfer_backend_deps()

def copy_all_so():
    copy_so("@rtp_llm//:mm_rdma_exporter")
    copy_so("@rtp_llm//:th_transformer")
    copy_so("@rtp_llm//:th_transformer_config")
    copy_so("@rtp_llm//:th_grammar_tokenizer_info")
    copy_so("@rtp_llm//:rtp_compute_ops")

_CUDA13_X86_DEFERRED = ["flash-attn-3", "flashinfer-jit-cache"]
_CUDA13_ARM_DEFERRED = ["flash_attn", "flash-attn-3", "flashinfer-jit-cache"]

# xgrammar's wheel metadata pulls apache-tvm-ffi (and triton on x86), which only
# the cuda12_9/cuda13 locks carry; dash_sc imports it optionally and degrades
# gracefully, so the other platforms resolve it to nothing.
_DSV4_PLATFORM_ONLY = ["xgrammar"]

# These optional readers only exist in the CUDA/ROCm wheel sets. Scratch
# loading remains available on CPU and on the non-CUDA ARM build.
_NATIVE_CHECKPOINT_READERS = ["fast-safetensors", "fastsafetensors"]

# Names with no PPU wheel in the vendor lock (CUDA/ROCm-only deps, or no
# cp312 wheel). requirement() resolves them to an empty library on PPU.
_PPU_LOCK_SKIPPED = [
    "aiter",
    "amdsmi",
    "decord",
    "fast-safetensors",
    "fastsafetensors",
    "flashinfer-cubin",
    "flashinfer-jit-cache",
    "nvidia-cutlass-dsl",
    "pyrsmi",
    "rtp-kernel",
    "triton-kernels",
    "xfastertransformer_devel",
    "xfastertransformer_devel_icx",
    "xgrammar",
]

def requirement(names):
    for name in names:
        if name in ("quack-kernels", "flash-attn-4"):
            native.py_library(
                name = name,
                deps = select({
                    "@rtp_llm//:using_cuda13_x86": [requirement_gpu_cuda13(name)],
                    "@rtp_llm//:using_cuda13_arm": [requirement_cuda13_arm(name)],
                    "//conditions:default": [],
                }),
                visibility = ["//visibility:public"],
            )
            continue
        if name == "flash-mla-legacy":
            native.py_library(
                name = name,
                deps = select({
                    "@rtp_llm//:using_cuda13_x86": [requirement_gpu_cuda13(name)],
                    "@rtp_llm//:using_cuda13_arm": [requirement_cuda13_arm(name)],
                    "//conditions:default": [],
                }),
                visibility = ["//visibility:public"],
            )
            continue
        cuda13_x86_deps = [] if name in _CUDA13_X86_DEFERRED else [requirement_gpu_cuda13(name)]
        cuda13_arm_deps = [] if name in _CUDA13_ARM_DEFERRED else [requirement_cuda13_arm(name)]
        if name == "nvidia-cutlass-dsl":
            cuda13_x86_deps.append(requirement_gpu_cuda13("nvidia-cutlass-dsl-libs-cu13"))
            cuda13_arm_deps.append(requirement_cuda13_arm("nvidia-cutlass-dsl-libs-cu13"))
        ppu_deps = [] if name in _PPU_LOCK_SKIPPED else [requirement_ppu(name)]
        if name in _DSV4_PLATFORM_ONLY:
            native.py_library(
                name = name,
                deps = select({
                    "@rtp_llm//:using_cuda13_x86": cuda13_x86_deps,
                    "@rtp_llm//:using_cuda12_9_x86": [requirement_gpu_cuda12_9(name)],
                    "@rtp_llm//:using_cuda13_arm": cuda13_arm_deps,
                    "//conditions:default": [],
                }),
                visibility = ["//visibility:public"],
            )
            continue
        native.py_library(
            name = name,
            deps = select({
                "@rtp_llm//:cuda_pre_12_9": [requirement_gpu_cuda12(name)],
                "@rtp_llm//:using_cuda13_x86": cuda13_x86_deps,
                "@rtp_llm//:using_cuda12_9_x86": [requirement_gpu_cuda12_9(name)],
                "@rtp_llm//:using_cuda13_arm": cuda13_arm_deps,
                "@rtp_llm//:using_cuda12_arm": [requirement_cuda12_arm(name)],
                "@rtp_llm//:using_rocm": [requirement_gpu_rocm("amd-aiter" if name == "aiter" else name)],
                "@rtp_llm//:using_arm": [] if name in _NATIVE_CHECKPOINT_READERS else [requirement_arm(name)],
                "@rtp_llm//:using_ppu": ppu_deps,
                "//conditions:default": [] if name in _NATIVE_CHECKPOINT_READERS else [requirement_cpu(name)],
            }),
            visibility = ["//visibility:public"],
        )

def embedding_arpc_deps():
    native.alias(
        name = "embedding_arpc_deps",
        actual = EMBEDDING_ARPC_IMPL,
    )

def subscribe_deps():
    native.alias(
        name = "subscribe_deps",
        actual = select({
            "@rtp_llm//:cuda_pre_12_9": SUBSCRIBE_IMPL,
            "@rtp_llm//:using_cu12_9_or_13_x86": SUBSCRIBE_IMPL,
            "@rtp_llm//:using_rocm": SUBSCRIBE_IMPL,
            "//conditions:default": "@rtp_llm//rtp_llm/cpp/disaggregate/load_balancer/subscribe:subscribe_service_impl",
        }),
    )

# Keep the release metadata aligned with both CUDA 13 requirements locks.
_CUDA13_FLASHINFER_WHEEL_DEPS = [
    "flashinfer-python[cu13]==0.7.5+57f949b8.cu132",
    "flashinfer-cubin==0.7.5+57f949b8.cu132",
]

def whl_deps():
    return select({
        "@rtp_llm//:using_ppu": [
            "deep-gemm-mega@https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/ppu/deep_gemm_mega-2.1.0%2Bppu2.2.0.torch2.11.cu130.r1-cp312-cp312-linux_x86_64.whl#sha256=48039c6fbac4832b8990fdc1ace9ce1b5bfc3a7c4d7fa02a9b5172e01f78c392",
            "apache-tvm-ffi==0.1.12",
            # Runtime JIT dependencies are intentionally outside the Bazel lock.
            "tilelang==0.1.13",
            "torch-c-dlpack-ext==0.1.5",
            "mkl==2021.1.1",
            "safetensors==0.8.0",
            "torch@https://pkg.flytiger-eco.com/artifactory/pypi_generic/torch/2.11.0+v0.2.0.ppu2.2.0/torch-2.11.0+cu130alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=34ec402766652465f13482025b8ebc35fe7a0921a5325c6b7d308fe31976d7ff",
            "torchvision@https://pkg.flytiger-eco.com/artifactory/pypi_generic/torchvision/0.26.0+v0.1.0.ppu2.2.0/torchvision-0.26.0+cu130torch2.11.0alios7u2ce-cp312-cp312-linux_x86_64.whl#sha256=7fe8f5e0c4da1c422531cb3b944f1a33d8a69374d4233da3d33e3e79c7cae270",
            "triton@https://pkg.flytiger-eco.com/artifactory/pypi_generic/triton/3.7.0+v0.1.0.ppu2.2.0/triton-3.7.0+cu130alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=eb031cb95386502e15fcffb45b81e032c61214b79b4df586295b0ccf9457f372",
            "flash-attn@https://pkg.flytiger-eco.com/artifactory/pypi_generic/flash_attn/2.8.2+v0.2.0.ppu2.2.0/flash_attn-2.8.2+cu130torch2.11.0alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=b9cda956074fd27848ccfc665cb8bce2fa67ef54ef7f597f4030e3196a986ec0",
            "flash-attn-3@https://pkg.flytiger-eco.com/artifactory/pypi_generic/flash_attn_3/2.8.2+v0.2.0.ppu2.2.0/flash_attn_3-2.8.2+cu130torch2.11.0alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=2eb7b83c68f6f20a6e543b352237a0e2216c90a216d795ec25bb9f913d67d427",
            "flash-mla@https://pkg.flytiger-eco.com/artifactory/pypi_generic/flash_mla/2.0.0+v0.2.0.ppu2.2.0/flash_mla-2.0.0+cu130torch2.11.0alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=e5394c4a9244bfecc68ad3ec89a6922640d2a11d6eee2e2a1263cad830ff1138",
            "flashinfer-python@https://pkg.flytiger-eco.com/artifactory/pypi_generic/flashinfer_python/0.6.8.post1+v0.2.0.ppu2.2.0/flashinfer_python-0.6.8.post1+cu130torch2.11.0alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=57c9072c2a41af8d19735c03ae1eb0d0d92bd6f2d5e0154fac44997c00b02031",
            "deep-gemm@https://pkg.flytiger-eco.com/artifactory/pypi_generic/deep_gemm/1.0.0+v0.4.0.ppu2.2.0/deep_gemm-1.0.0+cu130torch2.11.0alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=7e42900e3e86927f874daac8466f2d8611efe9b0c2ffeea30a306fe5e445a0cd",
            "deep-ep@https://pkg.flytiger-eco.com/artifactory/pypi_generic/deep_ep/2.2.1+v0.1.0.ppu2.2.0/deep_ep-2.2.1+cu130torch2.11.0alios7u2oe-cp312-cp312-linux_x86_64.whl#sha256=e02ca174935722009cb89180bed021caf092f37b32fe5bdd75d388aaa7ff1fda",
            "fast-hadamard-transform@https://pkg.flytiger-eco.com/artifactory/pypi_generic/fast_hadamard_transform/1.1.0.post2+v0.1.0.ppu2.2.0/fast_hadamard_transform-1.1.0.post2+cu130torch2.11.0alios7u2ce-cp312-cp312-linux_x86_64.whl#sha256=a310e83135c8cc717a6568ead29fd004839aa192d8ddc0f0cf99d077b6dc2294",
        ],
        "@rtp_llm//:using_cuda13_x86": [
            # torch 2.11+cu130 mirrored on OSS (artlab pytorch mirror has no cu130 yet,
            # source upstream is download.pytorch.org/whl/cu130).
            "torch==2.11.0+cu130",
            "torchvision==0.26.0+cu130",
            # GLM5 kernels shared by the CUDA13 inference paths.
            "deep-gemm==2.8.2+341b656.cu132",
            "flash-mla==1.0.0+2e5429f",
            "flash-mla-legacy@https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/miji/whl/eplb-20261023-01a16309/flash_mla_legacy-1.0.0%2B9241ae3.rtp1-cp310-cp310-linux_x86_64.whl",
            "deep-ep==2.1.0+a56d615",
            "fast-hadamard-transform@https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/whls/fast_hadamard/fast_hadamard_transform-1.1.0-cp310-cp310-linux_x86_64.whl",
            "flash_attn==2.8.3.post1+cu13torch2.11cxx11abitrue.r1",
            # Unified rtp_kernel from cuda_extension feat/port-nvfp4-xqa@94fd20eb;
            # NVFP4 mm only (no XQA wrappers).
            "rtp-kernel==0.1.0+94fd20eb.cu132",
            # fastsafetensors / fast_safetensors rebuilt against torch 2.11+cu130
            # Project name `fast-safetensors`; import name
            # `fast_safetensors`.  Required by --load_method fastsafetensors smokes.
            "fast-safetensors==0.7.4.dev0+torch2.11.0.cu130.aone67401633",
            "fastsafetensors==0.3.4.dev20260908+ali.fuseshm.gfb2c381b.aone70048596",
            "tilelang==0.1.15",
            "apache-tvm-ffi==0.1.12",
            # FlashAttention 3 remains deferred on CUDA13.

            "quack-kernels @ https://github.com/Dao-AILab/quack/archive/77a750c0d9548d4a6e23c0f64062d61b3ea420ff.tar.gz#sha256=ebc940da966e88a05be318c3dc3f650a7359a281642f8f2f77c28ba4e9affa05",
            "flash-attn-4 @ https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/rtp-kernel/rtp_kernel_260612/flash_attn_4-4.0.0b21-py3-none-any.whl#sha256=8ad0cdd22b279ef2ca8b4e43a4fb33b7dc78936d36c41788bad9d67372056949",
            "torch-c-dlpack-ext==0.1.5",
        ] + _CUDA13_FLASHINFER_WHEEL_DEPS + CUDA13_X86_WHEEL_REQUIREMENTS,
        "@rtp_llm//:using_cuda13_arm": [
            "torch==2.11.0+cu130",
            "torchvision==0.26.0+cu130",
            # DeepGEMM opt_glm5 + SM12x, CI-built against torch 2.11+cu130.
            "deep-gemm==2.8.2+341b656.cu132",
            "flash-mla==1.0.0+2e5429f",
            "flash-mla-legacy==1.0.0+92fd68b.rtp1",
            "deep-ep==2.1.0+a56d615",
            "rtp-kernel==0.1.0+94fd20eb.cu132",
            "fast-safetensors==0.7.4.dev0+torch2.11.0.cu130.aone67401633",
            "fastsafetensors==0.3.4.dev20260908+ali.fuseshm.gfb2c381b.aone70048596",
            "tilelang==0.1.15+cuda.gita35f8ddf",
            "apache-tvm-ffi==0.1.12",
            # FlashAttention wheels remain deferred on CUDA13 ARM.
            "fast-hadamard-transform@https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu129/fast_hadamard_transform-1.0.4.post1-cp310-cp310-linux_aarch64.whl",

            "quack-kernels @ https://github.com/Dao-AILab/quack/archive/77a750c0d9548d4a6e23c0f64062d61b3ea420ff.tar.gz#sha256=ebc940da966e88a05be318c3dc3f650a7359a281642f8f2f77c28ba4e9affa05",
            "flash-attn-4 @ https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/rtp-kernel/rtp_kernel_260612/flash_attn_4-4.0.0b21-py3-none-any.whl#sha256=8ad0cdd22b279ef2ca8b4e43a4fb33b7dc78936d36c41788bad9d67372056949",
            "torch-c-dlpack-ext==0.1.5",
        ] + _CUDA13_FLASHINFER_WHEEL_DEPS + CUDA13_ARM_WHEEL_REQUIREMENTS,
        "@rtp_llm//:using_cuda12_9_x86": [
            # torch 2.8.0+cu129: the upstream wheel (http.bzl torch_2.8_py310_cuda
            # fetches the same file); the artlab pytorch mirror copy is the
            # closed-source equivalent.
            "torch==2.8.0+cu129",
            "torchvision==0.23.0+cu129",
            "flash_attn==2.8.3",
            "flash-attn-3==3.0.0b1",
            "fast-safetensors==0.7.3+torch2.1.2.cu121",
            # deep-ep follows the cuda12_9 lock pin (the internal d2fa38c build,
            # re-hosted on rtp-opensource rtp_llm/cu129/).
            "deep-ep==1.2.1.10.1+d2fa38c.cu129",
            "fastsafetensors==0.3.4.dev20260908+ali.fuseshm.gfb2c381b.aone70048596",
            "flashinfer-python==0.6.9+e87d610f",
            "flashinfer-cubin==0.6.9+e87d610f",
            "cuda-tile==1.4.0",
            "deep_gemm==2.1.1+ee8d9c7.cu129",
            "flash-mla==1.0.0+fcaae18.cu129",
            "fast-hadamard-transform==1.0.4.post1",
            "nvidia-cutlass-dsl==4.4.2",
            "nvidia-cutlass-dsl-libs-base==4.4.2",
            "rtp-kernel==0.1.0+bdafb874.cu129",
        ],
        "@rtp_llm//:cuda_pre_12_9": [
            # torch 2.6.0+cu126: the aliyun pytorch mirror wheel (same file http.bzl
            # torch_2.6_py310_cuda fetches).
            "torch==2.6.0+cu126",
            "torchvision==0.21.0+cu126",
            "flash_attn==2.7.4.post1",
            "fast-safetensors==0.7.3+torch2.1.2.cu121",
            "fastsafetensors==0.3.4.dev20260908+ali.fuseshm.gfb2c381b.aone70048596",
            "deep-ep==1.2.1+29d31c0",
            "deep_gemm==2.2.0+9b680f4",
            "flashinfer-python==0.6.0",
            "flashinfer-cubin==0.6.0",
            "apache-tvm-ffi==0.1.8.post2",
        ],
        "@rtp_llm//:using_cuda12_arm": [
            # Legacy ARM cu12 lane (cuda13_arm is the supported one).  torch and
            # torchvision resolve from upstream; the remaining kernels come from
            # the rtp-maga/rtp-opensource mirrors.
            "torch==2.9.0+cu129",
            "torchvision==0.24.0",
            "flash_attn==2.8.3",
            "flash-attn-3==3.0.0b1",
            "fast-safetensors==0.7.4.dev0+torch2.9.0.cu129.aone67354779",
            "fastsafetensors==0.3.4.dev20260908+ali.fuseshm.gfb2c381b.aone70048596",
            "flashinfer-python==0.6.9+e87d610f",
            "flashinfer-cubin==0.6.9+e87d610f",
            "deep_gemm==2.1.1+ee8d9c7.cu129",
            # No OSS mirror for the PAI aarch64 build; this pin mirrors the
            # cuda12_arm lock; the caller selects the matching vendor index.
            "deep-ep==1.2.1.11+unknown.pai",
            "rtp-kernel==0.1.0+bdafb874.cu129",
            "flash-mla==1.0.0+fcaae18.cu129",
            "fast-hadamard-transform==1.0.4.post1",
        ],
        "@rtp_llm//:using_rocm": [
            "pyrsmi==0.2.0",
            "amdsmi@https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/rocm/amd_smi.tar",
            # Keep the ROCm AITER/FlyDSL pins synchronized with
            # deps/requirements{,_lock}_rocm.txt.
            "amd-aiter==0.1.23.dev134+g8449f416b",
            "flydsl==0.3.2",
            "triton==3.8.0+amd.rocm7.2.0.git111ff227",
            "triton-kernels==1.0.0+amd.rocm7.2.0.git111ff227",
            "fast-safetensors==0.7.3+torch2.1.2.rocm",
            "fastsafetensors==0.3.4.dev20260908+ali.fuseshm.gfb2c381b.aone70048596",
        ],
        "//conditions:default": ["torch==2.1.2"],
    })

def ml_pin_reqs():
    """Wheel pins that diverge between the PPU vendor lock and the CUDA locks.

    The PPU lock (deps/requirements_lock_torch_ppu.txt) pins the transformers
    4.57.1 family and carries no xgrammar (its wheel chain is CUDA-only; the
    PPU bazel deps exclude it the same way). Keep wheel metadata aligned with
    the lock of the environment the wheel is installed into.
    """
    return select({
        "@rtp_llm//:using_ppu": [
            "transformers==4.57.1",
            "sentence-transformers==2.7.0",
            "pyarrow==17.0.0",
        ],
        "//conditions:default": [
            "transformers==5.2.0",
            "sentence-transformers==5.2.0",
            "pyarrow==14.0.0",
            "xgrammar==0.2.9",
        ],
    })

def platform_deps():
    return select({
        "@rtp_llm//:using_arm": [],
        "@rtp_llm//:using_cuda12_arm": [],
        "@rtp_llm//:using_cuda13_arm": [],
        "@rtp_llm//:using_rocm": ["pyyaml==6.0.2", "decord==0.6.0", "av==16.1.0"],
        # decord has no cp312 wheel; PPU video input is unsupported.
        "@rtp_llm//:using_ppu": ["av==16.1.0"],
        "//conditions:default": ["decord==0.6.0", "av==16.1.0"],
    })

def internal_deps():
    return select({
        "@rtp_llm//:cuda_pre_12_9": ["@rtp_llm//rtp_llm:fast-safetensors", "@rtp_llm//rtp_llm:fastsafetensors"],
        "@rtp_llm//:using_cuda12_9_x86": ["@rtp_llm//rtp_llm:fast-safetensors", "@rtp_llm//rtp_llm:fastsafetensors"],
        "@rtp_llm//:using_cuda13_x86": ["@rtp_llm//rtp_llm:fast-safetensors", "@rtp_llm//rtp_llm:fastsafetensors"],
        "@rtp_llm//:using_cuda12_arm": ["@rtp_llm//rtp_llm:fast-safetensors", "@rtp_llm//rtp_llm:fastsafetensors"],
        "@rtp_llm//:using_cuda13_arm": ["@rtp_llm//rtp_llm:fast-safetensors", "@rtp_llm//rtp_llm:fastsafetensors"],
        "@rtp_llm//:using_rocm": [],
        "@rtp_llm//:using_ppu": ["@rtp_llm//rtp_llm:flashinfer-python", "@rtp_llm//rtp_llm:flash-attn-3", "@rtp_llm//rtp_llm:flash-mla"],  # PPU SDK 2.2.0 wheels
        "//conditions:default": [],
    })

def telemetry_test_deps():
    return select({
        "@rtp_llm//:using_cuda12_9_x86": [
            requirement_gpu_cuda12_9("opentelemetry-sdk"),
            requirement_gpu_cuda12_9("opentelemetry-exporter-otlp-proto-http"),
        ],
        "@rtp_llm//:using_cuda13_x86": [
            requirement_gpu_cuda13("opentelemetry-sdk"),
            requirement_gpu_cuda13("opentelemetry-exporter-otlp-proto-http"),
        ],
        "//conditions:default": [],
    })

def cuda13_x86_test_gpu():
    """Pool label for CUDA 13 x86 test execution (SM103 machine class)."""
    return "SM103_CU13"

def torch_deps():
    deps = select({
        "@rtp_llm//:using_ppu": ["@torch_2.11_py312_ppu//:torch_api", "@torch_2.11_py312_ppu//:torch", "@torch_2.11_py312_ppu//:torch_libs"],
        "@rtp_llm//:using_rocm": [
            "@torch_rocm//:torch_api",
            "@torch_rocm//:torch",
            "@torch_rocm//:torch_libs",
        ],
        "@rtp_llm//:using_arm": [
            "@torch_2.3_py310_cpu_aarch64//:torch_api",
            "@torch_2.3_py310_cpu_aarch64//:torch",
            "@torch_2.3_py310_cpu_aarch64//:torch_libs",
        ],
        "@rtp_llm//:cuda_pre_12_9": [
            "@torch_2.6_py310_cuda//:torch_api",
            "@torch_2.6_py310_cuda//:torch",
            "@torch_2.6_py310_cuda//:torch_libs",
        ],
        "@rtp_llm//:using_cuda13_x86": [
            "@torch_2.11_py310_cuda//:torch_api",
            "@torch_2.11_py310_cuda//:torch",
            "@torch_2.11_py310_cuda//:torch_libs",
        ],
        "@rtp_llm//:using_cuda13_arm": [
            "@torch_2.11_py310_cuda-aarch64//:torch_api",
            "@torch_2.11_py310_cuda-aarch64//:torch",
            "@torch_2.11_py310_cuda-aarch64//:torch_libs",
        ],
        "@rtp_llm//:using_cuda12_9_x86": [
            "@torch_2.8_py310_cuda//:torch_api",
            "@torch_2.8_py310_cuda//:torch",
            "@torch_2.8_py310_cuda//:torch_libs",
        ],
        "@rtp_llm//:using_cuda12_arm": [
            "@torch_2.9_py310_cuda-aarch64//:torch_api",
            "@torch_2.9_py310_cuda-aarch64//:torch",
            "@torch_2.9_py310_cuda-aarch64//:torch_libs",
        ],
        "//conditions:default": [
            "@torch_2.1_py310_cpu//:torch_api",
            "@torch_2.1_py310_cpu//:torch",
            "@torch_2.1_py310_cpu//:torch_libs",
        ],
    })
    return deps

def cuda_register():
    native.alias(
        name = "cuda_register",
        actual = select({
            "//conditions:default": "@rtp_llm//rtp_llm/models_py/bindings/cuda/ops:gpu_register",
        }),
        visibility = ["//visibility:public"],
    )

def triton_deps(names):
    return select({
        "@rtp_llm//:using_ppu": [requirement_ppu(name) for name in names if name not in _PPU_LOCK_SKIPPED],
        "@rtp_llm//:using_rocm": [requirement_gpu_rocm(name) for name in names],
        "//conditions:default": [],
    })

def jit_deps():
    return []

def select_py_bindings():
    return select({
        "@rtp_llm//:using_cuda12": [
            "@rtp_llm//rtp_llm/models_py/bindings/cuda:cuda_bindings_register",
        ],
        "@rtp_llm//:using_rocm": [
            "@rtp_llm//rtp_llm/models_py/bindings/rocm:rocm_bindings_register",
        ],
        "@rtp_llm//:using_ppu": [
            "@rtp_llm//rtp_llm/models_py/bindings/ppu:ppu_bindings_register",
        ],
        "//conditions:default": [
            "@rtp_llm//rtp_llm/models_py/bindings:dummy_register",
        ],
    })

def no_block_copy_link_deps():
    """Deps for the cc_library that defines execNoBlockCopy / warmupNoBlockCopy (per device)."""
    return select({
        "@rtp_llm//:using_cuda12": [
            "@rtp_llm//rtp_llm/models_py/bindings/cuda:no_block_copy",
        ],
        "@rtp_llm//:using_ppu": [
            "@rtp_llm//rtp_llm/models_py/bindings/ppu:no_block_copy",
        ],
        "@rtp_llm//:using_rocm": [
            "@rtp_llm//rtp_llm/models_py/bindings:no_block_copy_default",
        ],
        "//conditions:default": [
            "@rtp_llm//rtp_llm/models_py/bindings:no_block_copy_default",
        ],
    })
