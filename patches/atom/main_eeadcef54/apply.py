"""Apply and verify the pinned ATOM and AITER ROCm overlays."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes() if path.exists() else b"").hexdigest()


def apply(root=None, verify_only=False):
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    prepared = []
    for name, spec in manifest["components"].items():
        package = "atom" if name == "atom" else "amd-aiter"
        if root is None:
            if importlib.metadata.version(package) != manifest[name + "_version"]:
                raise RuntimeError(
                    f"Unexpected {package} version for Qwen4 overlay"
                )
            destination = Path(importlib.metadata.distribution(package).locate_file(""))
        else:
            destination = Path(root).resolve()
        patch = directory / spec["patch"]
        if digest(patch) != spec["patch_sha256"]:
            raise RuntimeError(f"{name} patch differs from its reviewed manifest")
        names = [
            line.split()[2][2:]
            for line in patch.read_text().splitlines()
            if line.startswith("diff --git ")
        ]
        if (
            len(names) != len(set(names))
            or set(names) != set(spec["source_files_sha256"])
            or set(names) != set(spec["patched_files_sha256"])
            or any(
                Path(path).is_absolute() or ".." in Path(path).parts for path in names
            )
        ):
            raise RuntimeError(f"Invalid {name} patch file manifest")
        current = {path: digest(destination / path) for path in names}
        if current == spec["patched_files_sha256"]:
            prepared.append((name, destination, patch, spec, False))
            continue
        if verify_only or current != spec["source_files_sha256"]:
            raise RuntimeError(
                f"{name} source is not the reviewed Qwen4 baseline"
            )
        # An overlay may live inside an unrelated Git worktree. Explicitly
        # anchor paths here; otherwise git apply silently skips patch paths
        # outside that worktree's inferred subdirectory prefix.
        subprocess.run(
            ["git", f"--work-tree={destination}", "apply", "--check", str(patch)],
            cwd=destination,
            check=True,
        )
        prepared.append((name, destination, patch, spec, True))
    # Validate both packages before touching either. Do not overwrite unknown
    # edits or quietly apply this on top of a different upstream revision.
    for name, destination, patch, spec, needed in prepared:
        if needed:
            subprocess.run(
                ["git", f"--work-tree={destination}", "apply", str(patch)],
                cwd=destination,
                check=True,
            )
        actual = {
            path: digest(destination / path) for path in spec["patched_files_sha256"]
        }
        if actual != spec["patched_files_sha256"]:
            raise RuntimeError(
                f"{name} output differs from reviewed Qwen4 source"
            )
        print(
            f"Qwen4 {name} patch verified ({'applied' if needed else 'present'})"
        )
    if root is None:
        atom_site = Path(importlib.metadata.distribution("atom").locate_file(""))
        aiter_site = Path(importlib.metadata.distribution("amd-aiter").locate_file(""))
        hsaco_targets = (
            (
                atom_site / "atom/plugin/rtpllm/utils/qwen4_verify_route.hip",
                atom_site / "atom/plugin/rtpllm/utils/qwen4_verify_route.hsaco",
                (),
            ),
            (
                atom_site / "atom/plugin/rtpllm/utils/qwen4_verify_route.hip",
                atom_site / "atom/plugin/rtpllm/utils/qwen4_verify_route_m8.hsaco",
                ("-DQWEN4_VERIFY_EIGHT_ROWS",),
            ),
            (
                atom_site / "atom/model_ops/qwen4_exp/hc_verify.hip",
                atom_site / "atom/model_ops/qwen4_exp/hc_verify.hsaco",
                (),
            ),
            (
                aiter_site / "aiter/qwen4_pack.hip",
                aiter_site / "aiter/qwen4_pack.hsaco",
                (),
            ),
        )
        hipcc = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin/hipcc"
        for src, dst, extra_flags in hsaco_targets:
            fresh = dst.is_file() and dst.stat().st_size > 0 and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns
            if verify_only:
                if not fresh:
                    raise RuntimeError(f"Missing or stale compiled kernel {dst.name}; rebuild ROCm overlay code objects")
            elif not fresh:
                if not hipcc.is_file():
                    raise RuntimeError(f"Cannot compile {dst.name}: hipcc not found at {hipcc}")
                subprocess.run(
                    [str(hipcc), "--genco", "-O3", "--offload-arch=gfx942", *extra_flags, str(src), "-o", str(dst)],
                    check=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args()
    apply(arguments.root, arguments.verify_only)
