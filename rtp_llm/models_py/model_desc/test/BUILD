py_test(
    name = "generic_moe_dspark_capture_test",
    srcs = ["generic_moe_dspark_capture_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "cp_mtp_hidden_handoff_test",
    srcs = ["cp_mtp_hidden_handoff_test.py"],
    data = ["//rtp_llm/models_py:model_desc/cp_mtp_hidden_handoff.py"],
    deps = ["//rtp_llm:torch"],
    env = {"GPU_COUNT": "0"},
)
