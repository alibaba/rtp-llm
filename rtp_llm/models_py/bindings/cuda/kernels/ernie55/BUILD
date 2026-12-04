load("//:def.bzl", "cuda_copts")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "cp_row_gather",
    srcs = ["cp_row_gather.cu"],
    hdrs = ["cp_row_gather.h"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    copts = cuda_copts() + [
        "-O3",
    ],
)

cc_library(
    name = "ernie55_moe_kernels",
    srcs = ["ernie55_moe_kernels.cu"],
    hdrs = ["ernie55_moe_kernels.h"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    copts = cuda_copts() + ["-O3"],
    visibility = ["//visibility:public"],
)
