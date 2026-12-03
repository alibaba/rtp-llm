py_test(
    name = "fixed_m_linear_test",
    srcs = ["fixed_m_linear_test.py"],
    data = ["//rtp_llm/models_py:modules/factory/linear/fixed_m_linear.py"],
    deps = ["//rtp_llm:torch"],
)

py_test(
    name = "linear_registration_test",
    srcs = ["linear_registration_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
)

py_test(
    name = "glm54_router_linear_test",
    srcs = ["glm54_router_linear_test.py"],
    data = [
        "//rtp_llm/models_py:modules/factory/linear/glm54_router_linear.py",
        "//rtp_llm/models_py:modules/factory/linear/fixed_m_linear.py",
    ],
    deps = ["//rtp_llm:torch"],
)
