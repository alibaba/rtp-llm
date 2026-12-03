"""Package a previously tested native build without changing the source tree."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def native_sources(root):
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in root.rglob("*")
        if path.is_file() and "test" not in path.relative_to(root).parts
        and (path.suffix in (".cpp", ".h", ".proto", ".bzl") or path.name in ("BUILD", "BUILD.bazel"))
    }


def validate_native_build(native, manifest, root):
    if not manifest.is_file():
        raise ValueError("native build provenance is required; use packaging/build_native.py")
    info = json.loads(manifest.read_text())
    patch_root = root / "packaging/patches"
    required = json.loads((patch_root / "kmonitor-graceful-shutdown-20261203.json").read_text())
    patch_sha = file_sha256(patch_root / "kmonitor-graceful-shutdown-20261203.patch")
    if (info.get("format_version") != 1 or info.get("native_core") != native.name
            or info.get("native_core_sha256") != file_sha256(native)):
        raise ValueError("native core does not match its build provenance")
    if (required["patch_sha256"] != patch_sha
            or info.get("kmonitor_shutdown_patch_sha256") != patch_sha
            or info.get("generic_sdk_revision") != required["upstream_revision"]
            or info.get("generic_sdk_patched_files") != required["files"]):
        raise ValueError("native build must include the required KMonitor shutdown patch")
    if info.get("cache_native_sources") != native_sources(root):
        raise ValueError("native build sources differ from the package sources")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--native-build-info", type=Path,
                        help="native provenance; defaults to _native_build.json beside --native")
    parser.add_argument("--runtime-lib", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.native.is_file():
        parser.error("--native must name the built _navi_sched_cache_core.so")
    root = Path(__file__).resolve().parent.parent
    manifest = args.native_build_info or args.native.with_name("_native_build.json")
    try:
        build_info = validate_native_build(args.native, manifest, root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix="navi-cache-wheel-") as temp:
        stage = Path(temp)
        shutil.copytree(root / "python", stage / "python", ignore=shutil.ignore_patterns("__pycache__", "*.so", ".*"))
        for name in ("pyproject.toml", "setup.py"):
            shutil.copy2(root / "packaging" / name, stage / name)
        package = stage / "python/navi_sched/cache"
        native = package / "_navi_sched_cache_core.so"
        shutil.copyfile(args.native, native)
        subprocess.run(["strip", "--strip-unneeded", str(native)], check=True)
        public_info = {key: value for key, value in build_info.items()
                       if key not in ("runtime_path", "source_path", "acceptance")}
        public_info["packaged_native_sha256"] = file_sha256(native)
        (package / "_native_build.json").write_text(json.dumps(public_info, sort_keys=True, indent=2) + "\n")
        for library in args.runtime_lib:
            if not library.is_file():
                parser.error("runtime library does not exist: " + str(library))
            shutil.copy2(library, package / library.name)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                        "--wheel-dir", str(output), str(stage)], check=True)


if __name__ == "__main__":
    main()
