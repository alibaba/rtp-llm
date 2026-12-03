#!/usr/bin/env bash
# Guards the command construction of update_cuda13_locks.sh (repo paths,
# platform, overrides) against rename drift.  Lock-file drift itself is
# checked by `update_cuda13_locks.sh <platform> --check`, which needs uv
# 0.11.1 plus package-index access and is deliberately not wired into this
# sandboxed unit test. Wheel metadata must also match the native/Python
# XGrammar release used by these locks, or tokenizer deserialization fails.
set -euo pipefail

script=${TEST_SRCDIR:-}/${TEST_WORKSPACE:-}/deps/update_cuda13_locks.sh
if [[ ! -x "$script" ]]; then
    script=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/update_cuda13_locks.sh
fi

x86=$($script x86 --print-command)
arm=$($script arm --print-command)

[[ "$x86" == *"requirements_torch_gpu_cuda13.txt"* ]]
[[ "$x86" == *"requirements_cuda13_overrides.txt"* ]]
[[ "$x86" == *"x86_64-manylinux_2_28"* ]]
[[ "$x86" == *"requirements_torch_gpu_cuda13.update"* ]]
[[ "$arm" == *"requirements_cuda13_arm.txt"* ]]
[[ "$arm" == *"requirements_cuda13_overrides.txt"* ]]
[[ "$arm" == *"aarch64-manylinux_2_28"* ]]
[[ "$arm" == *"requirements_cuda13_arm.update"* ]]

with_indexes=$(UV_ADDITIONAL_INDEXES="https://example.com/wheels/ https://example.com/vendor/" "$script" x86 --print-command)
[[ "$with_indexes" == *"--index https://example.com/wheels/ --index https://example.com/vendor/"* ]]

script_dir=$(cd "$(dirname "$script")" && pwd -P)
xgrammar=$(sed -n 's/^\(xgrammar==[^[:space:]]*\)$/\1/p' "$script_dir/requirements_base.txt")
[[ -n "$xgrammar" ]]
# Bazel passes runfiles-root-relative paths for the two main-workspace files
# (see deps/BUILD), so the test also works when analyzed as @rtp_deps//:....
if [[ $# -ge 2 ]]; then
    arch_select="${TEST_SRCDIR:-}/$1"
    rtp_llm_build="${TEST_SRCDIR:-}/$2"
else
    workspace=$(dirname "$script_dir")
    arch_select="$workspace/arch_config/arch_select.bzl"
    rtp_llm_build="$workspace/rtp_llm/BUILD"
fi
for source in "$arch_select" "$rtp_llm_build"; do
    wheel_pin=$(grep -oE 'xgrammar==[0-9.]+' "$source" | sort -u)
    if [[ "$wheel_pin" != "$xgrammar" ]]; then
        echo "$source: wheel pin $wheel_pin differs from CUDA13 runtime $xgrammar" >&2
        exit 1
    fi
done
