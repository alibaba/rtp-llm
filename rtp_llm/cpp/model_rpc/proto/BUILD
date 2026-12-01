load("//bazel:tf_proto.bzl", "tf_proto_library_cc")
load("//bazel:py_proto.bzl", "generate_grpc_proto")

exports_files(
    ["flexlb_schedule_service.proto", "model_rpc_service.proto"],
    visibility = ["//rtp_llm/flexlb:__pkg__"],
)

tf_proto_library_cc(
    name = "model_rpc_service",
    srcs = ["model_rpc_service.proto"],
    has_services = True,
    cc_grpc_version = True,
    default_header = True,
    # static = False,
)

genrule(
    name = "mock_engine_proto_codegen",
    srcs = [
        "model_rpc_service.proto",
        "//rtp_llm/flexlb:mock-framework/java/protocol/src/main/proto/mock_engine.proto",
        "@com_google_protobuf//:well_known_protos",
    ],
    outs = [
        "mock_engine.proto",
        "mock_engine.pb.cc",
        "mock_engine.pb.h",
        "mock_engine.grpc.pb.cc",
        "mock_engine.grpc.pb.h",
    ],
    tools = ["@com_google_protobuf//:protoc", "@grpc//:grpc_cpp_plugin"],
    cmd = """
        set -eu
        # The native protoc predates proto3 optional. A oneof keeps presence
        # and the same field number on the wire.
        sed -e 's|"engine_rpc_service.proto"|"rtp_llm/cpp/model_rpc/proto/model_rpc_service.proto"|' \
            -e 's|optional int64 computed_kv_end = 7;|oneof computed_kv_end_presence { int64 computed_kv_end = 7; }|' \
            $(location //rtp_llm/flexlb:mock-framework/java/protocol/src/main/proto/mock_engine.proto) > $(@D)/mock_engine.proto
        $(location @com_google_protobuf//:protoc) \
            -I "$(BINDIR)" -I . -I external/com_google_protobuf/src \
            --cpp_out="$(BINDIR)" --grpc_out="$(BINDIR)" \
            --plugin=protoc-gen-grpc=$(location @grpc//:grpc_cpp_plugin) \
            "$(@D)/mock_engine.proto"
    """,
)

cc_library(
    name = "mock_engine_cc_proto",
    srcs = ["mock_engine.pb.cc", "mock_engine.grpc.pb.cc"],
    hdrs = ["mock_engine.pb.h", "mock_engine.grpc.pb.h"],
    deps = [
        ":model_rpc_service_cc_proto",
        "@com_google_protobuf//:protobuf",
        "@grpc//:grpc++",
    ],
    visibility = ["//rtp_llm/cpp/model_rpc:__pkg__"],
)

py_binary(
    name = "create_grpc_proto",
    srcs = ["create_grpc_proto.py"],
    data = [
        "flexlb_schedule_service.proto",
        "model_rpc_service.proto",
    ],
    deps = ["//rtp_llm:grpcio-tools", "//rtp_llm:setuptools"],
    visibility = ["//visibility:public"],
)

generate_grpc_proto(
    name = "model_rpc_service_py",
    proto = "model_rpc_service.proto",
    create_grpc_proto = ":create_grpc_proto"
)

cc_library(
    name = "grpc_buffer_list_link_fix",
    srcs = ["@grpc//:src/core/lib/iomgr/buffer_list.cc"],
    alwayslink = True,
    copts = ["-DGRPC_LINUX_ERRQUEUE=1"],
    deps = ["@grpc//:grpc_base_c"],
)

cc_library(
    name = "model_rpc_service_cc_proto",
    hdrs = ["model_rpc_service.pb.h",
            "model_rpc_service.grpc.pb.h"],
    srcs = ["model_rpc_service.pb.cc",
            "model_rpc_service.grpc.pb.cc"],
    deps = [
        ":grpc_buffer_list_link_fix",
        ":model_rpc_service_cc_impl",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "model_rpc_service_py_proto",
    srcs = [":model_rpc_service_py"],
    visibility = ["//visibility:public"],
)

generate_grpc_proto(
    name = "flexlb_schedule_service_py",
    proto = "flexlb_schedule_service.proto",
    create_grpc_proto = ":create_grpc_proto",
)

py_library(
    name = "flexlb_schedule_service_py_proto",
    srcs = [":flexlb_schedule_service_py"],
    visibility = ["//visibility:public"],
)
