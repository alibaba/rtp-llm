load("@internal_impls//:impls.bzl", "extension_frontend_lib_deps", "extension_lib_deps", "extension_packages")
load("@rules_python//python:packaging.bzl", "py_package")
load("@rules_python//python:pip.bzl", "compile_pip_requirements")
load(":pip.bzl", "PIP_EXTRA_ARGS")

package(default_visibility = ["//visibility:public"])
exports_files([
    "http.bzl",
    "requirements_base.txt",
    "requirements_base_ppu.txt",
    "requirements_lock_torch_ppu.txt",
    "requirements_ppu.in",
    "requirements_torch_ppu.txt",
    "requirements_lock_rocm.txt",
    "requirements_rocm.txt",
])

# Closed-model seam: the @internal_impls stub swaps under the closed override.
py_package(
    name = "extension_package",
    deps = [":extension_lib"],
    packages = extension_packages(),
)

py_package(
    name = "extension_package_frontend",
    deps = [":extension_frontend_lib"],
    packages = extension_packages(),
)

py_library(
    name = "extension_frontend_lib",
    deps = extension_frontend_lib_deps(),
    visibility = ["//visibility:public"],
)

py_library(
    name = "extension_lib",
    deps = extension_lib_deps(),
    visibility = ["//visibility:public"],
)

compile_pip_requirements(
    name = "requirements_torch_ppu",
    src = "requirements_ppu.in",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = [
        "//:requirements_base_ppu.txt",
        "//:requirements_torch_ppu.txt",
    ],
    requirements_txt = "requirements_lock_torch_ppu.txt",
    tags = ["manual"],
)

compile_pip_requirements(
    name = "requirements_torch_cpu",
    src = "requirements_torch_cpu.txt",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = ["//:requirements_base.txt"],
    requirements_txt = "requirements_lock_torch_cpu.txt",
    tags = ["manual"],
)

compile_pip_requirements(
    name = "requirements_torch_gpu_cuda12",
    src = "requirements_torch_gpu_cuda12.txt",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = ["//:requirements_base.txt"],
    requirements_txt = "requirements_lock_torch_gpu_cuda12.txt",
    tags = ["manual"],
)

compile_pip_requirements(
    name = "requirements_torch_gpu_cuda12_9",
    src = "requirements_torch_gpu_cuda12_9.txt",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = ["//:requirements_base.txt"],
    requirements_txt = "requirements_lock_torch_gpu_cuda12_9.txt",
    tags = ["manual"],
)

sh_binary(
    name = "requirements_torch_gpu_cuda13.update",
    srcs = ["update_cuda13_locks.sh"],
    args = ["x86"],
    data = [
        "requirements_base.txt",
        "requirements_cuda13_overrides.txt",
        "requirements_torch_gpu_cuda13.txt",
    ],
    tags = ["manual"],
)

compile_pip_requirements(
    name = "requirements_cuda12_arm",
    src = "requirements_cuda12_arm.txt",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = ["//:requirements_base.txt"],
    requirements_txt = "requirements_lock_cuda12_arm.txt",
    tags = ["manual"],
)

sh_binary(
    name = "requirements_cuda13_arm.update",
    srcs = ["update_cuda13_locks.sh"],
    args = ["arm"],
    data = [
        "requirements_base.txt",
        "requirements_cuda13_arm.txt",
        "requirements_cuda13_overrides.txt",
    ],
    tags = ["manual"],
)

sh_test(
    name = "update_cuda13_locks_test",
    srcs = ["update_cuda13_locks_test.sh"],
    # deps/BUILD is also the root BUILD of @rtp_deps, so bare // labels would
    # resolve inside that repository and fail analysis there. Name the main
    # workspace explicitly and hand the script runfiles-root paths, which are
    # valid from either view.
    args = [
        "$(rlocationpath @arch_config//:arch_select.bzl)",
        "$(rlocationpath @rtp_llm//rtp_llm:BUILD)",
    ],
    data = [
        "update_cuda13_locks.sh",
        "requirements_base.txt",
        "@arch_config//:arch_select.bzl",
        "@rtp_llm//rtp_llm:BUILD",
    ],
)

sh_binary(
    name = "requirements_xpu.update",
    srcs = ["update_xpu_lock.sh"],
    data = [
        "requirements_base.txt",
        "requirements_xpu.txt",
        "requirements_xpu_overrides.txt",
    ],
    tags = ["manual"],
)

sh_test(
    name = "update_xpu_lock_test",
    srcs = ["update_xpu_lock_test.sh"],
    data = ["update_xpu_lock.sh"],
)

compile_pip_requirements(
    name = "requirements_rocm",
    src = "requirements_rocm.txt",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = ["//:requirements_base.txt"],
    requirements_txt = "requirements_lock_rocm.txt",
    tags = ["manual"],
)
