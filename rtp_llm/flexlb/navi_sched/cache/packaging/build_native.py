"""Build the cache native core with its version-pinned generic SDK fixes.

Run with an AIOS checkout. An absent //aios/navi_sched/cache mapping is created
temporarily under its shared build lock. Pass the configured build after --.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from apply_kmonitor_shutdown_patch import apply_patch


TARGET = "//aios/navi_sched/cache:python/navi_sched/cache/_navi_sched_cache_core.so"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def cache_mapping(mapping, module, replace=False):
    """Temporarily map captured sources; caller must hold the shared build lock."""
    mapping = Path(mapping)
    module = Path(module).resolve()
    exists = mapping.exists() or mapping.is_symlink()
    if exists and mapping.resolve() == module:
        yield
        return
    if exists and not replace:
        raise ValueError("AIOS cache target maps to different sources; explicit replacement required")
    backup_directory = None
    backup = None
    installed = None
    try:
        if exists:
            backup_directory = Path(tempfile.mkdtemp(prefix=".cache-mapping-backup-", dir=mapping.parent))
            candidate = backup_directory / "original"
            mapping.rename(candidate)
            backup = candidate
        mapping.symlink_to(module, target_is_directory=True)
        installed = mapping.lstat()
        yield
    finally:
        if installed is not None:
            current = mapping.lstat()
            if (not mapping.is_symlink() or mapping.resolve() != module
                    or (current.st_dev, current.st_ino) != (installed.st_dev, installed.st_ino)):
                raise RuntimeError("cache mapping changed during build; original mapping retained at " + str(backup))
            mapping.unlink()
        if backup is not None:
            if mapping.exists() or mapping.is_symlink():
                raise RuntimeError("refusing to overwrite changed cache mapping; original retained at " + str(backup))
            backup.rename(mapping)
        if backup_directory is not None:
            backup_directory.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-source-revision", required=True)
    parser.add_argument("--replace-cache-mapping", action="store_true",
                        help="replace an existing different cache mapping under the build lock, then restore it")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.cache_source_revision):
        parser.error("--cache-source-revision must identify the captured cache source commit")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if "build" not in command or TARGET not in command:
        parser.error("pass the explicit Bazel build command and cache native target after --")
    if not any(flag in command for flag in ("--config=new_abi", "--config=old_abi")):
        parser.error("the Bazel command must explicitly select its ABI")
    if not any(flag.startswith("--profile=") for flag in command):
        parser.error("the Bazel command must retain a task-specific --profile")
    source = args.source_root.resolve()
    module = Path(__file__).resolve().parent.parent
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((module / "packaging/patches/kmonitor-graceful-shutdown-20261203.json").read_text())
    # This is the same shared-checkout lock used by the controlled AIOS builds.
    with (source.parent / "build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mapping = source / "aios/navi_sched/cache"
        changed = False
        with cache_mapping(mapping, module, replace=args.replace_cache_mapping):
            try:
                changed = apply_patch(source)
                subprocess.run(command, cwd=source, check=True)
                built = source / "bazel-bin/aios/navi_sched/cache/python/navi_sched/cache/_navi_sched_cache_core.so"
                core = args.output.resolve() / built.name
                shutil.copy2(built, core)
                files = {str(p.relative_to(module)): digest(p) for p in sorted(module.rglob("*"))
                         if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".so"}
                revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
                assert revision == metadata["upstream_revision"], "unknown generic SDK revision"
                native_sources = {name: value for name, value in files.items()
                                  if "test" not in Path(name).parts and
                                  (Path(name).suffix in (".cpp", ".h", ".proto", ".bzl") or
                                   Path(name).name in ("BUILD", "BUILD.bazel"))}
                needed = subprocess.check_output(["readelf", "-d", str(core)], text=True)
                assert not any("kmonitor" in line.lower() for line in needed.splitlines() if "NEEDED" in line), \
                    "dynamic KMonitor requires packaging the patched library explicitly"
                notes = subprocess.check_output(["readelf", "-n", str(core)], text=True)
                manifest = {
                    "format_version": 1, "native_core": core.name, "native_core_sha256": digest(core),
                    "native_build_id": next((line.split("Build ID:", 1)[1].strip() for line in notes.splitlines()
                                             if "Build ID:" in line), None),
                    "cache_source_revision": args.cache_source_revision,
                    "cache_native_sources": native_sources,
                    "cache_source_snapshot_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                    "generic_sdk_repository": "alibaba/alibaba", "generic_sdk_revision": revision,
                    "kmonitor_shutdown_patch_sha256": metadata["patch_sha256"],
                    "generic_sdk_patched_files": metadata["files"],
                }
                (core.parent / "_native_build.json").write_text(json.dumps(manifest, indent=2) + "\n")
            finally:
                # Refuse to overwrite an unexpected concurrent edit during cleanup.
                if changed:
                    apply_patch(source, reverse=True)
    print(json.dumps({"native": str(core), "native_core_sha256": manifest["native_core_sha256"]}))


if __name__ == "__main__":
    main()
