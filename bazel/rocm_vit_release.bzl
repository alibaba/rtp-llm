"""Deliver local release inputs to the ViT action without changing C++ action environments."""

_RELEASE_ENV = [
    "RTP_VIT_RELEASE_CHECKPOINT",
    "RTP_VIT_RELEASE_PYTHON",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
]

def _rocm_vit_release_env_impl(ctx):
    lines = []
    for name in _RELEASE_ENV:
        value = ctx.os.environ.get(name)
        if value != None:
            lines.append("export {}='{}'".format(name, value.replace("'", "'\"'\"'")))
    ctx.file("build_env.sh", "\n".join(lines) + "\n", executable = False)
    ctx.file("BUILD.bazel", 'exports_files(["build_env.sh"])\n', executable = False)

rocm_vit_release_env = repository_rule(
    implementation = _rocm_vit_release_env_impl,
    environ = _RELEASE_ENV,
    local = True,
)
