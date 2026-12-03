load(
    "@arch_config//:arch_select.bzl",
    _no_block_copy_link_deps = "no_block_copy_link_deps",
    _requirement = "requirement",
    _torch_deps = "torch_deps",
    _transfer_backend_deps = "transfer_backend_deps",
)

requirement = _requirement
torch_deps = _torch_deps

def no_block_copy_link_deps():
    return _no_block_copy_link_deps()

def exec_batch_copy_link_deps():
    """Provide ExecOps.cc symbols for binaries that link coordinator state."""
    cuda_deps = [
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//:rtp_compute_ops",
    ]
    return select({
        "@//:using_cuda13_x86": cuda_deps,
        "@//:using_cuda13_arm": cuda_deps,
        "@//:using_rocm": ["//rtp_llm/models_py/bindings/core:exec_ctx_rocm"],
        "//conditions:default": [],
    })

def transfer_backend_deps():
    return _transfer_backend_deps()
