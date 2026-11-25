py_test(
    name = "startup_rank_selection_test",
    srcs = ["startup_rank_selection_test.py"],
    data = ["//rtp_llm:sdk"],
    deps = ["//rtp_llm:testlib"],
    env = {"GPU_COUNT": "0"},
    timeout = "short",
)

filegroup(
    name = "testdata",
    srcs = glob([
        "testdata/*",
        "testdata/**",
        "testdata/tokenizer",
        "testdata/cpt",
    ]),
)

py_test(
    name = "distributed_server_test",
    srcs = ["distributed_server_test.py"],
    data = [
        ":testdata",
        "//rtp_llm:sdk",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
    timeout = 'short',
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "frontend_routing_test",
    srcs = ["frontend_routing_test.py"],
    data = ["//:th_transformer_config"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm:sdk",
        "//rtp_llm:config_ops",
        "//rtp_llm:utils",
        "//rtp_llm/distribute:distribute",
    ],
)
