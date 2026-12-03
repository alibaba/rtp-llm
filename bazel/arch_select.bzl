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
    """Link the GPU batch-copy runtime through its shared library."""
    return select({
        "@//:using_cuda12": ["@//:rtp_compute_ops"],
        "@//:using_rocm": ["@//:rtp_compute_ops"],
        "//conditions:default": [],
    })

def transfer_backend_deps():
    return _transfer_backend_deps()
