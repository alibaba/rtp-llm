cc_test(
    name = "heartbeat_cancel_reap_test",
    srcs = ["HeartbeatCancelReapTest.cpp"],
    copts = ["-fno-access-control"],
    deps = ["//aios/network/gig:multi_call", "//aios/unittest_framework"],
)

cc_test(
    name = "partial_frame_test",
    srcs = ["PartialFrameTest.cpp"],
    copts = ["-fno-access-control"],
    deps = ["//aios/navi_sched/cache:cache_runtime", "//aios/network/gig:multi_call", "//aios/kmonitor:kmonitor_client_cpp", "//aios/unittest_framework"],
)
