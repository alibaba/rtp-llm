"""DSV4 test execution on the CUDA13 pools with an explicit pytest entrypoint."""

load("@pip_dsv4_test//:requirements.bzl", test_requirement = "requirement")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")
load("//rtp_llm/test/utils:cuda13_sm120_test.bzl", "cuda13_sm120_py_test")

def _dsv4_pytest(rule_fn, name, deps, src = None, extra_srcs = [], gpu_count = 1, extra_args = [], tags = [], args = [], **kwargs):
    source = src or name + ".py"
    runner = "//rtp_llm/test/pytest:pytest_main.py"
    rule_fn(
        name = name,
        srcs = [source, runner] + extra_srcs,
        main = runner,
        args = ["--cuda-devices", str(gpu_count)] + extra_args + ["$(location :" + source + ")"] + args,
        deps = deps + ["//rtp_llm:jit_cache_env", "//rtp_llm:torch", test_requirement("pytest")],
        gpu_count = gpu_count,
        tags = tags,
        legacy_create_init = 0,
        **kwargs
    )

def dsv4_py_test(name, deps, src = None, gpu_count = 1, tags = [], args = [], **kwargs):
    _dsv4_pytest(
        cuda13_sm100_py_test,
        name = name,
        deps = deps,
        src = src,
        gpu_count = gpu_count,
        tags = ["dsv4_cuda13"] + tags,
        only_x86 = True,
        args = args,
        **kwargs
    )

def dsv4_sm120_py_test(name, deps, src = None, extra_srcs = [], gpu_count = 1, tags = [], args = [], data = [], env = {}, **kwargs):
    """Run the shared CUDA13 build on the SM120 pool."""
    if gpu_count <= 0:
        fail("dsv4_sm120_py_test requires gpu_count > 0, got {}".format(gpu_count))
    _dsv4_pytest(
        cuda13_sm120_py_test,
        name = name,
        deps = deps,
        src = src,
        extra_srcs = extra_srcs,
        gpu_count = gpu_count,
        extra_args = ["--cuda-capability", "12.0"],
        tags = ["dsv4_cuda13", "dsv4_cuda13_sm120"] + tags,
        args = args,
        data = data,
        env = env,
        **kwargs
    )

def dsv4_py_test_group(name, sources, deps, data = []):
    runner = "//rtp_llm/test/pytest:pytest_main.py"
    cuda13_sm100_py_test(
        name = name,
        srcs = [source + ".py" for source in sources] + [runner],
        data = data,
        main = runner,
        args = ["--cuda-devices", "1"] + ["$(location :" + source + ".py)" for source in sources],
        deps = deps + ["//rtp_llm:jit_cache_env", test_requirement("pytest")],
        gpu_count = 1,
        tags = ["dsv4_cuda13"],
        legacy_create_init = 0,
        only_x86 = True,
    )

def dsv4_sm100_py_test(name, deps, src = None, extra_srcs = [], gpu_count = 1, tags = [], args = [], **kwargs):
    """Keep the shared ARM/x86 target names with the strict pytest runner."""
    _dsv4_pytest(
        cuda13_sm100_py_test,
        name = name,
        deps = deps,
        src = src,
        extra_srcs = extra_srcs,
        gpu_count = gpu_count,
        tags = ["dsv4_cuda13"] + tags,
        args = args,
        **kwargs
    )
