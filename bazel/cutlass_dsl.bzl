"""Reproduce the CUTLASS DSL pip install layout in Bazel runfiles."""

def _cutlass_runfiles_impl(ctx):
    links = {}
    for part in ctx.attr.parts:
        prefix = "../%s/site-packages/nvidia_cutlass_dsl/" % part.label.workspace_name
        for f in part[DefaultInfo].default_runfiles.files.to_list():
            if f.short_path.startswith(prefix):
                links["bazel/cutlass_runtime/nvidia_cutlass_dsl/" + f.short_path[len(prefix):]] = f
    return [DefaultInfo(runfiles = ctx.runfiles(symlinks = links))]

_cutlass_runfiles = rule(
    implementation = _cutlass_runfiles_impl,
    attrs = {"parts": attr.label_list(mandatory = True)},
)

def cutlass_dsl_runtime():
    # The generated namespace __init__.py files overlap. The real MLIR
    # initializer is in base and the real cutlass initializer is in core.
    components = ["cu12", "base", "core"]
    _cutlass_runfiles(
        name = "cutlass_runfiles",
        parts = select({
            "@//:using_cuda13_x86": ["@pip_gpu_cuda13_torch_nvidia_cutlass_dsl_libs_%s//:pkg" % p for p in components],
            "@//:using_cuda13_arm": ["@pip_cuda13_arm_torch_nvidia_cutlass_dsl_libs_%s//:pkg" % p for p in components],
            "//conditions:default": [],
        }),
    )
    native.py_library(
        name = "cutlass_dsl_runtime",
        data = [":cutlass_runfiles"],
        visibility = ["//rtp_llm/models_py:__pkg__"],
        imports = ["cutlass_runtime", "cutlass_runtime/nvidia_cutlass_dsl/dsl_packages"],
    )
