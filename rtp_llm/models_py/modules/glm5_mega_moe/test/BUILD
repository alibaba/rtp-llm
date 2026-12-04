_CUDA13_COMPATIBLE = select({
    "@//:using_cuda13_x86": [],
    "@//:using_cuda13_arm": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

py_test(
    name = "glm5_mega_moe_nvfp4_test",
    srcs = ["test_mega_moe_nvfp4.py"],
    main = "test_mega_moe_nvfp4.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = _CUDA13_COMPATIBLE,
)

py_test(
    name = "glm5_mega_moe_nvfp4_ep_test",
    srcs = [
        "test_mega_moe_nvfp4.py",
        "test_mega_moe_nvfp4_ep.py",
    ],
    main = "test_mega_moe_nvfp4_ep.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "2"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "2"},
    target_compatible_with = _CUDA13_COMPATIBLE,
)
