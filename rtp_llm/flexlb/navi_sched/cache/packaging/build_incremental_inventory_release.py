"""Build the reviewed inventory SDK in an exclusively owned isolated AIOS tree.

Default is plan-only. --execute must be supplied after the source commit and
native changes have been reviewed. Never use a primary checkout or release path.
"""
import argparse
import base64
import csv
import io
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

BASELINE_WHEEL_SHA = "83a3df0b35cf5d6caaaeed1eae2cb0dd519650d3ddb424772f0f95a6249d21f3"
BASELINE_NATIVE_SHA = "2bbf8f85b433a87d627cabe88c552db52a2f7235ffb1fff40c80807ece4fa65b"
UPSTREAM_HEAD = "a72c82bd8719e484200bff47aa898247e913f5b6"
GIG_PATCH_SHA = "4f111db68a8fbe7ccad5bcb7500c41ae83b1655ab3aada036627b553575d5227"
KMON_PATCH_SHA = "3580e29a1438dca2925145801936316c51c05b43e2718e1b183726aa6f948235"
TARGET = "//aios/navi_sched/cache:python/navi_sched/cache/_navi_sched_cache_core.so"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sources(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".so"}


def native_sources(files):
    return {name: digest for name, digest in files.items()
            if "test" not in Path(name).parts and
            (Path(name).suffix in (".cpp", ".h", ".proto", ".bzl") or
             Path(name).name in ("BUILD", "BUILD.bazel"))}


def reviewed_inventory_changes(compiled, baseline):
    """Reject changes outside the reviewed inventory/lifecycle native patch."""
    assert set(compiled) == set(baseline), "native source set changed"
    changed = sorted(name for name, digest in compiled.items() if digest != baseline[name])
    assert changed == ["common/Metrics.cpp", "common/Metrics.h", "graph/Runtime.cpp"], \
        "review any native change outside client inventory aggregation and Runtime stop"
    return changed


def write_private(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def archive_inputs(path):
    result = {}
    with tarfile.open(path) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isdir() or member.isfile()):
                raise ValueError("source archive must contain only relative regular files/directories")
            if member.isfile():
                normalized = name.as_posix()
                if normalized in result:
                    raise ValueError("duplicate source archive member")
                result[normalized] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    return result


def verify_record(path):
    with zipfile.ZipFile(path) as archive:
        files = {item.filename for item in archive.infolist() if not item.is_dir()}
        assert len(files) == len([item for item in archive.infolist() if not item.is_dir()])
        record, = (name for name in files if name.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        assert len(rows) == len(files) and {row[0] for row in rows} == files
        for name, encoded, size in rows:
            if name == record:
                assert not encoded and not size
                continue
            data = archive.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            assert encoded == "sha256=" + expected and size == str(len(data)), "wheel RECORD mismatch"
    return len(files)


def baseline_wheel(path):
    verify_record(path)
    assert sha(path) == BASELINE_WHEEL_SHA, "baseline wheel differs from reviewed905 input"
    with zipfile.ZipFile(path) as archive:
        prefix = "navi_sched/cache/"
        manifest_bytes = archive.read(prefix + "_native_build.json")
        manifest = json.loads(manifest_bytes)
        assert hashlib.sha256(archive.read(prefix + "_navi_sched_cache_core.so")).hexdigest() == BASELINE_NATIVE_SHA
        assert manifest["packaged_native_sha256"] == BASELINE_NATIVE_SHA
        assert manifest["cache_source_revision"].startswith("fe421bbb")
        assert len(manifest["runtime_library_sha256"]) == 6
        for name, digest in manifest["runtime_library_sha256"].items():
            assert hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
    return manifest, hashlib.sha256(manifest_bytes).hexdigest()


def dependency_inputs(workspace, source, overlay):
    assert subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True).strip() == UPSTREAM_HEAD
    assert len(overlay["files"]) == 29
    assert all(sha(workspace / item["path"]) == item["sha256"] for item in overlay["files"])
    gig = json.loads((source / "upstream_gig/manifest.json").read_text())
    kmon = json.loads((source / "packaging/patches/kmonitor-graceful-shutdown-20261203.json").read_text())
    assert gig["patch_sha256"] == GIG_PATCH_SHA and sha(source / "upstream_gig" / gig["patch_file"]) == GIG_PATCH_SHA
    assert kmon["patch_sha256"] == KMON_PATCH_SHA
    assert sha(source / "packaging/patches/kmonitor-graceful-shutdown-20261203.patch") == KMON_PATCH_SHA
    assert all(sha(workspace / item["path"]) == item["after_sha256"] for item in gig["files"])
    assert all(sha(workspace / name) == value["after_sha256"] for name, value in kmon["files"].items())
    return gig, kmon


def logged(command, log_path, cwd, env):
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-workspace", type=Path, required=True)
    parser.add_argument("--baseline-wheel", type=Path, required=True)
    parser.add_argument("--baseline-site-packages", type=Path, required=True)
    parser.add_argument("--baseline-overlay-proof", type=Path, required=True)
    parser.add_argument("--build-command-file", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--source-archive-sha256", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-test-target", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    assert re.fullmatch(r"[0-9a-f]{40}", args.source_revision)
    assert sha(args.source_archive) == args.source_archive_sha256
    baseline, baseline_manifest_sha = baseline_wheel(args.baseline_wheel)
    inputs = archive_inputs(args.source_archive)
    compiled = native_sources(inputs)
    assert set(compiled) == set(baseline["cache_native_sources"])
    changed = reviewed_inventory_changes(compiled, baseline["cache_native_sources"])
    workspace = args.isolated_workspace.resolve()
    marker = json.loads((workspace / ".navisched-cache-isolated-build.json").read_text())
    primary = Path(marker["upstream_checkout"]).resolve()
    assert marker["isolated_build"] is True and marker["allow_dependency_patch"] is True
    assert workspace != primary and primary not in workspace.parents and workspace not in primary.parents
    mapping = workspace / "aios/navi_sched/cache"
    assert mapping.is_dir() and not mapping.is_symlink()
    overlay = json.loads(args.baseline_overlay_proof.read_text())
    command = json.loads(args.build_command_file.read_text())
    assert command.count("build") == 1 and command.count(TARGET) == 1
    assert "--build_tests_only" not in command
    assert any(value in command for value in ("--config=new_abi", "--config=old_abi"))
    assert any(value.startswith("--output_base=") for value in command)
    plan = {"phase": "PLAN_ONLY", "build_helper_sha256": sha(Path(__file__)), "source_revision": args.source_revision,
            "source_archive_sha256": args.source_archive_sha256, "baseline_wheel_sha256": BASELINE_WHEEL_SHA,
            "baseline_packaged_native_sha256": BASELINE_NATIVE_SHA, "baseline_native_manifest_sha256": baseline_manifest_sha,
            "native_changed_files": changed, "compiled_native_sources_sha256": canonical_sha(compiled),
            "heartbeat_patch_sha256": GIG_PATCH_SHA, "kmonitor_patch_sha256": KMON_PATCH_SHA,
            "baseline_overlay_sha256": overlay["patch_sha256"], "baseline_overlay_file_count": len(overlay["files"]),
            "configured_build_argv_sha256": canonical_sha(command), "python_api_and_wire_unchanged": True, "native_cpp_layout_changed": True,
            "native_build_executed": False, "worker_image_executed": False, "deployment_mutations": 0}
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    release = args.output.resolve()
    assert not release.exists(), "reconcile an existing release; never automatically retry a partial build"
    assert release != workspace and workspace not in release.parents and primary not in release.parents
    release.mkdir(parents=True, mode=0o700)
    source = release / "source"
    source.mkdir()
    with tarfile.open(args.source_archive) as archive:
        archive.extractall(source, filter="data")
    assert sources(source) == inputs
    gig, kmon = dependency_inputs(workspace, source, overlay)
    baseline_site = args.baseline_site_packages.resolve() / "navi_sched/cache"
    protected = {args.baseline_wheel.resolve(): sha(args.baseline_wheel)}
    for name in ["_native_build.json", "_navi_sched_cache_core.so", *baseline["runtime_library_sha256"]]:
        protected[baseline_site / name] = sha(baseline_site / name)
    assert protected[baseline_site / "_navi_sched_cache_core.so"] == BASELINE_NATIVE_SHA
    primary_before = {item["path"]: sha(primary / item["path"]) for item in overlay["files"]}
    for item in gig["files"]:
        primary_before[item["path"]] = sha(primary / item["path"])
    for name in kmon["files"]:
        primary_before[name] = sha(primary / name)
    old_mapping_files = sources(mapping)
    backup = mapping.with_name("cache.saved-" + release.name)
    assert not backup.exists()
    native = release / "native"
    native.mkdir()
    build = [value if not value.startswith("--profile=") else "--profile=" + str(release / "native-profile.json.gz")
             for value in command]
    env = dict(os.environ, GET_TEMP_DATA_PATH=str(release), TMPDIR=str(release), PYTHONDONTWRITEBYTECODE="1")
    state_path = release / "build-state.private.json"
    write_private(state_path, dict(plan, phase="PREPARED"))
    # The same standard build.lock guards the mapping and all configured Bazel
    # operations. No snapshot reload, production process or primary edit occurs.
    with (workspace.parent / "build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mapping.rename(backup)
        try:
            mapping.symlink_to(source, target_is_directory=True)
            write_private(state_path, dict(plan, phase="BUILD_STARTED"))
            dependency_inputs(workspace, source, overlay)
            logged(build, release / "native-build.private.log", workspace, env)
            built = workspace / "bazel-bin/aios/navi_sched/cache/python/navi_sched/cache/_navi_sched_cache_core.so"
            shutil.copy2(built, native / built.name)
            assert sha(native / built.name) != baseline["native_core_sha256"], "a real native rebuild is mandatory"
            for index, target in enumerate(args.native_test_target):
                assert target.startswith("//aios/navi_sched/cache")
                testing = ["test" if value == "build" else value for value in build if value != TARGET]
                testing = [value if not value.startswith("--profile=") else "--profile=" + str(release / ("native-test-" + str(index) + ".json.gz")) for value in testing]
                testing.append("--test_env=LD_LIBRARY_PATH=" + str(baseline_site))
                testing.append(target)
                logged(testing, release / ("native-test-" + str(index) + ".private.log"), workspace, env)
            dependency_inputs(workspace, source, overlay)
        finally:
            if mapping.is_symlink():
                assert mapping.resolve() == source
                mapping.unlink()
            else:
                assert not mapping.exists(), "unexpected concurrent isolated mapping replacement"
            backup.rename(mapping)
            assert sources(mapping) == old_mapping_files
    assert all(sha(path) == digest for path, digest in protected.items())
    assert all(sha(primary / name) == digest for name, digest in primary_before.items())
    notes = subprocess.check_output(["readelf", "-n", str(native / built.name)], text=True)
    build_id = re.search(r"Build ID:\s*([a-f0-9]+)", notes).group(1)
    manifest = {"format_version": 1, "native_core": built.name, "native_core_sha256": sha(native / built.name),
                "native_build_id": build_id, "cache_source_revision": args.source_revision,
                "cache_native_sources": compiled, "cache_source_snapshot_sha256": canonical_sha(inputs),
                "generic_sdk_repository": "alibaba/alibaba", "generic_sdk_revision": UPSTREAM_HEAD,
                "kmonitor_shutdown_patch_sha256": KMON_PATCH_SHA, "generic_sdk_patched_files": kmon["files"],
                "kmonitor_actual_patched_files": kmon["files"], "kmonitor_patch_actually_applied": True,
                "dependency_patch_sha256": GIG_PATCH_SHA, "gig_heartbeat_patched_files": gig["files"],
                "baseline_overlay_sha256": overlay["patch_sha256"], "baseline_overlay_files": overlay["files"],
                "runtime_library_sha256": baseline["runtime_library_sha256"],
                "baseline_wheel_sha256": BASELINE_WHEEL_SHA, "baseline_native_manifest_sha256": baseline_manifest_sha,
                "python_api_and_wire_unchanged": True, "native_cpp_layout_changed": True}
    python_files = {name.removeprefix("python/"): digest for name, digest in inputs.items()
                    if name.startswith("python/") and name.endswith(".py")}
    manifest.update(python_overlay_revision=args.source_revision, python_overlay_files=python_files,
                    python_overlay_files_sha256=canonical_sha(python_files),
                    baseline_native_cache_revision=baseline["cache_source_revision"],
                    baseline_overlay_historical_exact_equivalence_verified=False)
    with zipfile.ZipFile(args.baseline_wheel) as archive:
        (release / "baseline-native-build.json").write_bytes(archive.read("navi_sched/cache/_native_build.json"))
    (native / "_native_build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    wheel_command = [str(args.python), str(source / "packaging/build_wheel.py"), "--native", str(native / built.name), "--output", str(release / "wheels")]
    for name, digest in baseline["runtime_library_sha256"].items():
        assert sha(baseline_site / name) == digest
        wheel_command += ["--runtime-lib", str(baseline_site / name)]
    logged(wheel_command, release / "wheel-build.private.log", release, env)
    wheel, = (release / "wheels").glob("*.whl")
    record_count = verify_record(wheel)
    with zipfile.ZipFile(wheel) as archive:
        packaged = json.loads(archive.read("navi_sched/cache/_native_build.json"))
        assert packaged["native_core_sha256"] == manifest["native_core_sha256"]
        assert packaged["packaged_native_sha256"] != BASELINE_NATIVE_SHA
        for name, digest in python_files.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        for name, digest in baseline["runtime_library_sha256"].items():
            assert hashlib.sha256(archive.read("navi_sched/cache/" + name)).hexdigest() == digest
    logged([str(args.python), "-m", "pip", "install", "--no-deps", "--target", str(release / "site-packages"), str(wheel)],
           release / "wheel-install.private.log", release, env)
    import_env = dict(env, PYTHONPATH=str(release / "site-packages"))
    import_env.pop("LD_LIBRARY_PATH", None)
    import_env.pop("LD_PRELOAD", None)
    logged([str(args.python), "-c",
            "from navi_sched.cache import NaviSchedCacheKey; "
            "from navi_sched.cache import _navi_sched_cache_core as core; "
            "k=NaviSchedCacheKey(); k.tenant_id='isolated'; k.namespace_name='import'; "
            "k.key='exit'; assert len(k.hash())==64"],
           release / "sdk-import-exit.private.log", release, import_env)
    result = dict(plan, phase="SDK_BUILT_NOT_IMAGE_PUBLISHED", sdk_import_and_normal_exit_verified=True, native_build_executed=True,
                  native_core_sha256=manifest["native_core_sha256"], native_build_id=build_id,
                  wheel_sha256=sha(wheel), native_test_targets_passed=len(args.native_test_target), wheel_record_entries_verified=record_count,
                  packaged_native_sha256=packaged["packaged_native_sha256"], python_overlay_revision=args.source_revision,
                  baseline_files_unchanged=True, primary_files_unchanged=True, original_isolated_mapping_restored=True)
    write_private(state_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
