package(default_visibility = ["//visibility:public"])

load("//bazel:tf_proto.bzl", "cc_proto")

cc_proto(
    name = "cuda_ipc_service",
    srcs = [
        "cuda_ipc_service.proto",
    ],
    deps = [
        "@havenask//aios/network/arpc:proto",
    ],
    visibility = ["//visibility:public"],
)
