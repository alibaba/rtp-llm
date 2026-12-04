load(
    "@rtp_cuda13_profile//:cuda13_requirements.bzl",
    "CUDA13_ARM_REQUIREMENTS_LOCK",
    "CUDA13_X86_REQUIREMENTS_LOCK",
)
load("@rules_python//python:pip.bzl", "package_annotation", "pip_parse")

# Index selection is caller-injected, never file content. Locks carry no
# --index-url lines, so these arguments fully own where by-name packages
# resolve from. rules_python runs pip with --isolated (which ignores PIP_*
# environment variables), so the envsubst channel is the only working
# mechanism: ${VAR:-default} is expanded at repository-rule time into the
# pip command line.
#
#   public default : pypi.org; closed checkouts override both via
#                    .internal_bazelrc (the artlab PyPI mirror + the private
#                    rtp_diffusion wheel index).
#
# Note: on Bazel 6/7, envsubst variable changes do not trigger refetches.
# That is benign for hash-pinned locks (changing the index cannot change the
# resolved bytes), but switching indexes mid-cache requires
# `bazel clean --expunge` or removing the pip repository cache.
PIP_EXTRA_ARGS = [
    "--cache-dir=~/.cache/pip",
    "--verbose",
]

PIP_INDEX_ARGS = [
    "--index-url=${PIP_INDEX_URL:-https://pypi.org/simple/}",
    "--extra-index-url=${PIP_EXTRA_INDEX_URL:-https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/simple/}",
    # Optional vendor index; the public default repeats the public wheel index.
    "--extra-index-url=${PIP_ADDITIONAL_INDEX_URL:-https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/simple/}",
]

PIP_INDEX_ENVSUBST = [
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_ADDITIONAL_INDEX_URL",
]

COMMON_ANNOTATIONS = {
    # rules_python unpacks wheel .data/scripts/ninja into bin/ninja and omits
    # bin/* from py_library(name = "pkg") data by default; expose bin/* so
    # FlashInfer and torch.utils.cpp_extension JIT resolve ninja hermetically
    # from Bazel runfiles without relying on a manual host venv.
    "ninja": package_annotation(
        additive_build_content = """
filegroup(
    name = "bin_files",
    srcs = glob(["bin/*"], allow_empty = True),
)
""",
        data = [":bin_files"],
    ),
}

# FlashInfer 0.6.9 plans decode on the CPU; avoid Python scalar-Tensor iteration.
# Apply only to the listed FlashInfer 0.6.9 wheels for CUDA 12.9.
FLASHINFER_069_ANNOTATIONS = dict(COMMON_ANNOTATIONS, **{
    "flashinfer-python": package_annotation(
        whl_patches = {
            "@rtp_llm//patches/flashinfer:0016-python-decode-max-kv-len.patch": json.encode({
                "whls": [
                    "flashinfer_python-0.6.9-py3-none-any.whl",
                    "flashinfer_python-0.6.9+e87d610f-py3-none-any.whl",
                    "flashinfer_python-0.6.9+8c4f4dcf-py3-none-any.whl",
                ],
                "patch_strip": 1,
            }),
        },
    ),
})

CUDA13_ANNOTATIONS = dict(COMMON_ANNOTATIONS, **{
    "flashinfer-python": package_annotation(
        data = [":dist_info"],
        whl_patches = {
            "@rtp_llm//patches/flashinfer:0018-mla-staging-cpu.patch": json.encode({
                "whls": ["flashinfer_python-0.7.5+57f949b8.cu132-py3-none-any.whl"],
                "patch_strip": 1,
            }),
        },
    ),
    # rules_python omits RECORD by default; retain it for the compiler integrity check.
    "nvidia-cutlass-dsl-libs-cu13": package_annotation(data = [":dist_info"]),
})
CUDA13_ANNOTATIONS["deep-gemm"] = package_annotation(
    data = [":dist_info"],
    whl_patches = {
        "@rtp_llm//patches/deep_gemm:0002-normal-gemm-pdl-trigger.patch": json.encode({
            "whls": [
                "deep_gemm-2.8.2+5387c2b.cu132-cp310-cp310-linux_x86_64.whl",
                "deep_gemm-2.8.2+5387c2b.cu132-cp310-cp310-linux_aarch64.whl",
            ],
            "patch_strip": 1,
        }),
        "@rtp_llm//patches/deep_gemm:0003-dsv41-swa-kv-numerical-boundaries.patch": json.encode({
            "whls": [
                "deep_gemm-2.8.2+5387c2b.cu132-cp310-cp310-linux_x86_64.whl",
                "deep_gemm-2.8.2+5387c2b.cu132-cp310-cp310-linux_aarch64.whl",
            ],
            "patch_strip": 1,
        }),
    },
)
CUDA13_ANNOTATIONS["flash-attn-4"] = package_annotation(
    whl_patches = {
        "@rtp_llm//patches/flash_attn4:0001-quack-packed-sub.patch": json.encode({
            "whls": ["flash_attn_4-4.0.0b21-py3-none-any.whl"],
            "patch_strip": 1,
        }),
    },
)

def pip_deps():
    pip_parse(
        name = "pip_cpu_torch",
        annotations = COMMON_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_torch_cpu.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
    )

    pip_parse(
        name = "pip_arm_torch",
        annotations = COMMON_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_torch_arm.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
    )

    pip_parse(
        name = "pip_ppu_torch",
        annotations = COMMON_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_torch_ppu.txt",
        python_interpreter = "/opt/conda312/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
    )

    pip_parse(
        name = "pip_gpu_cuda12_torch",
        annotations = COMMON_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_torch_gpu_cuda12.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
        quiet = False,
    )

    pip_parse(
        name = "pip_gpu_cuda12_9_torch",
        annotations = FLASHINFER_069_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_torch_gpu_cuda12_9.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS + ["--quiet"],
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
        quiet = False,
    )

    pip_parse(
        name = "pip_gpu_cuda13_torch",
        annotations = CUDA13_ANNOTATIONS,
        requirements_lock = CUDA13_X86_REQUIREMENTS_LOCK,
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS + ["--quiet"],
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
        quiet = False,
    )

    pip_parse(
        name = "pip_cuda12_arm_torch",
        annotations = FLASHINFER_069_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_cuda12_arm.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
        quiet = False,
    )

    pip_parse(
        name = "pip_cuda13_arm_torch",
        annotations = CUDA13_ANNOTATIONS,
        requirements_lock = CUDA13_ARM_REQUIREMENTS_LOCK,
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 3600,
        quiet = False,
    )

    pip_parse(
        name = "pip_gpu_rocm_torch",
        annotations = COMMON_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_rocm.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 12000,
    )

    # Havenask compatibility parse: internal BUILD files (e.g. internal rdma)
    # load("@pip//..."), so the name must stay "pip". Repository creation is
    # lazy; public builds never reference these labels, so the parse stays
    # dormant there.
    pip_parse(
        name = "pip",
        annotations = COMMON_ANNOTATIONS,
        requirements_lock = "@rtp_pip_deps//:requirements_lock_torch_gpu_cuda12.txt",
        python_interpreter = "/opt/conda310/bin/python3",
        extra_pip_args = PIP_EXTRA_ARGS + PIP_INDEX_ARGS,
        envsubst = PIP_INDEX_ENVSUBST,
        timeout = 12000,
    )
