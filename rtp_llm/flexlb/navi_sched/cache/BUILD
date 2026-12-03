load("//third_party/pybind11_bazel:build_defs.bzl", "pybind_extension")

load("//bazel:defs.bzl", "cc_proto")

cc_proto(
    name = "cache_health_proto",
    srcs = ["proto/Health.proto"],
    import_prefix = "aios/navi_sched/cache",
    deps = ["//aios/network/arpc:proto"],
)

package(default_visibility = ["//aios/navi_sched/cache:__subpackages__"])

cc_library(
    name = "cache_metrics",
    srcs = ["common/Metrics.cpp"],
    hdrs = ["common/Metrics.h", "common/CallFailure.h"],
    includes = ["."],
    deps = ["//aios/autil:env_util", "//aios/kmonitor:kmonitor_client_cpp"],
)

cc_library(
    name = "cache_protocol",
    srcs = ["common/NaviSchedCacheKey.cpp", "common/Prefix.cpp"],
    hdrs = ["common/NaviSchedCacheKey.h", "common/Prefix.h"],
    includes = ["."],
    deps = ["@boringssl//:crypto"],
)

cc_test(
    name = "cache_protocol_test",
    srcs = ["test/ProtocolTest.cpp", "test/PrefixTest.cpp"],
    deps = [":cache_protocol", "//aios/unittest_framework"],
)

cc_library(
    name = "cache_storage",
    srcs = ["storage/MemoryStore.cpp"],
    hdrs = ["storage/MemoryStore.h"],
    includes = ["."],
    deps = [":cache_protocol", "//aios/autil:cache", "//aios/autil:lock"],
)

cc_library(
    name = "cache_navi",
    srcs = ["data/OperationData.cpp", "resource/StoreR.cpp", "kernel/OperationKernel.cpp", "kernel/HealthKernel.cpp", "kernel/MetricsRefreshKernel.cpp"],
    hdrs = ["data/OperationData.h", "resource/StoreR.h"],
    includes = ["."],
    deps = [":cache_storage", ":cache_metrics", ":cache_health_proto_cc_proto", "//aios/kmonitor:metrics_report_navi_resource", "//aios/navi:navi", "//aios/autil:data_buffer", "//aios/autil:time", "//aios/network/gig:multi_call"],
    alwayslink = True,
)

cc_library(
    name = "cache_runtime",
    srcs = ["graph/Runtime.cpp", "resource/ChannelR.cpp"],
    hdrs = ["graph/Runtime.h", "resource/ChannelR.h", "data/CallData.h", "data/BlockingCall.h"],
    includes = ["."],
    deps = [":cache_navi", "//aios/autil:scope", "//aios/kmonitor:metrics_report_navi_resource", "//aios/autil:time", "//aios/network/gig:multi_call", "@vipserver"],
)

cc_test(
    name = "cache_operation_test",
    srcs = ["test/OperationTest.cpp", "test/MetricsTest.cpp", "test/CallFailureTest.cpp"],
    copts = ["-fno-access-control"],
    deps = [":cache_runtime", "//aios/kmonitor:kmonitor_cpp_test_helper", "//aios/unittest_framework"],
)

pybind_extension(
    name = "python/navi_sched/cache/_navi_sched_cache_core",
    srcs = ["bindings/Module.cpp"],
    deps = [":cache_runtime", "//aios/autil:mem_util"],
    copts = ["-fvisibility=hidden", "-fPIC"],
    linkopts = ["-Wl,-rpath,\\$$ORIGIN"],
)

cc_binary(
    name = "test/vip_endpoint_fixture.so",
    testonly = True,
    srcs = ["test/VipEndpointFixture.cpp"],
    linkshared = True,
    linkopts = ["-ldl"],
)

cc_test(
    name = "cache_storage_test",
    srcs = ["test/MemoryStoreTest.cpp"],
    deps = [":cache_storage", "//aios/unittest_framework"],
)

cc_test(
    name = "cache_session_queue_capacity_test",
    srcs = ["test/SessionQueueCapacityProbe.cpp"],
    copts = ["-fno-access-control"],
    deps = [":cache_runtime", "//aios/unittest_framework"],
)
