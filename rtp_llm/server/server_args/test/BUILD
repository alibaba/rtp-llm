py_test(
    name = "dsv4_ppu_args_test",
    srcs = ["dsv4_ppu_args_test.py"],
    data = ["//rtp_llm/server"],
    deps = ["//rtp_llm:config", "//rtp_llm/server"],
)

py_test(
    name = "server_args_test",
    srcs = ["server_args_test.py"],
    data = [
        "//:th_transformer_config",
    ],
    deps = [
        "//rtp_llm:config_ops",
        "//rtp_llm:testlib",
        "//rtp_llm:utils",
        "//rtp_llm/config/test:kv_cache_event_test_values",
        "//rtp_llm/server",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)
