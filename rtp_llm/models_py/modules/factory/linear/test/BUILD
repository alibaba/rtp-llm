load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")

py_test(
    name = "fixed_m_linear_test",
    srcs = ["fixed_m_linear_test.py"],
    data = ["//rtp_llm/models_py:modules/factory/linear/fixed_m_linear.py"],
    deps = ["//rtp_llm:torch"],
)

linear_registration_deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"]

py_test(
    name = "linear_registration_test",
    srcs = ["linear_registration_test.py"],
    args = ["LinearRegistrationTest"],
    deps = linear_registration_deps,
)

py_test(
    name = "batch_invariant_mlp_test",
    srcs = ["linear_registration_test.py"],
    main = "linear_registration_test.py",
    args = ["Qwen3BatchInvariantMLPTest"],
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": cuda13_x86_test_gpu()},
    tags = [cuda13_x86_test_gpu()],
    target_compatible_with = select({
        "//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = linear_registration_deps,
)
