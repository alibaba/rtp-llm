"""CUDA 13 GPU tests with optional ARM and x86 execution targets."""

load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")

def cuda13_sm100_py_test(name, srcs, main = None, gpu_count = 1, tags = [], env = {}, only_x86 = False, **kwargs):
    test_env = dict(env)
    test_env["GPU_COUNT"] = str(gpu_count)
    # x86 tests run on the SM103 pool (SM 10.3); SM100_ARM_CU13 is the
    # separate CUDA13 GB200 pool.
    pools = [
        ("", "@//:using_cuda13_arm", "SM100_ARM_CU13"),
        ("_x86", "@//:using_cuda13_x86", cuda13_x86_test_gpu()),
    ]
    if only_x86:
        pools = [("", "@//:using_cuda13_x86", cuda13_x86_test_gpu())]
    for suffix, config, gpu in pools:
        native.py_test(
            name = name + suffix,
            srcs = srcs,
            main = main or name + ".py",
            env = test_env,
            tags = tags + [gpu],
            exec_properties = {"gpu": gpu, "gpu_count": str(gpu_count)},
            target_compatible_with = select({
                config: [],
                "//conditions:default": ["@platforms//:incompatible"],
            }),
            **kwargs
        )
