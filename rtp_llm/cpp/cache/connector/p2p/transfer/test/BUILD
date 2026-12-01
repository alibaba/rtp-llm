load("//:def.bzl", "copts")

test_copts = [
    "-fno-access-control",
] + copts()

transfer_test_deps = [
    "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
    "//rtp_llm/cpp/metrics:metrics",
    "//rtp_llm/cpp/utils:time_util",
    "@com_google_googletest//:gtest",
    "@havenask//aios/autil:log",
]

cc_test(
    name = "transfer_task_store_test",
    linkstatic = True,
    srcs = [
        "TransferTaskStoreTest.cc",
        "main.cc",
    ],
    copts = test_copts,
    deps = transfer_test_deps,
)

cc_test(
    name = "transfer_task_test",
    linkstatic = True,
    srcs = [
        "TransferTaskTest.cc",
        "main.cc",
    ],
    copts = test_copts,
    deps = transfer_test_deps,
)

# Schedule the same transfer tests on A10 workers.
cc_test(
    name = "transfer_task_store_test_native_a10",
    linkstatic = True,
    srcs = [
        "TransferTaskStoreTest.cc",
        "main.cc",
    ],
    copts = test_copts,
    exec_properties = {'test.gpu':'A10'},
    deps = transfer_test_deps,
    tags = ["A10"],
)

cc_test(
    name = "transfer_task_test_native_a10",
    linkstatic = True,
    srcs = [
        "TransferTaskTest.cc",
        "main.cc",
    ],
    copts = test_copts,
    exec_properties = {'test.gpu':'A10'},
    deps = transfer_test_deps,
    tags = ["A10"],
)
