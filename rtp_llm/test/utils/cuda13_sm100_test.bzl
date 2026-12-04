"""CUDA 13 SM100 and multi-arch tests with separate ARM and x86 execution targets."""

load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")

def cuda13_sm100_py_test(name, srcs, main = None, gpu_count = 1, tags = [], env = {}, **kwargs):
    test_env = dict(env)
    test_env["GPU_COUNT"] = str(gpu_count)
    # x86 tests run on the SM103 pool (SM 10.3); SM100_ARM_CU13 is the
    # separate CUDA13 GB200 pool.
    for suffix, config, gpu in [
        ("", "@//:using_cuda13_arm", "SM100_ARM_CU13"),
        ("_x86", "@//:using_cuda13_x86", cuda13_x86_test_gpu()),
    ]:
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

def cuda13_multi_arch_py_test(name, srcs, main = None, gpu_count = 1, tags = [], env = {}, register_arm = True, **kwargs):
    test_env = dict(env)
    test_env["GPU_COUNT"] = str(gpu_count)
    # register_arm=False skips the unsuffixed SM100_ARM_CU13 variant: use it
    # for model-scoped tests whose acceptance matrix does not include the
    # SM100 ARM lane, so the gb200 merge-gate lane does not auto-discover
    # never-validated targets.
    variants = [
        ("_x86", "@//:using_cuda13_x86", cuda13_x86_test_gpu()),
        ("_h20", "@//:using_cuda13_x86", "H20_CU13"),
        ("_sm120", "@//:using_cuda13_x86", "RTX_5000_PRO_CU13"),
    ]
    if register_arm:
        variants.insert(0, ("", "@//:using_cuda13_arm", "SM100_ARM_CU13"))
    for suffix, config, gpu in variants:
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
