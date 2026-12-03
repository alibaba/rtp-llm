"""Apply the version-pinned generic KMonitor lifecycle fix before native builds.

The caller must serialize access to a shared AIOS build checkout. This script
never downloads sources and refuses an unknown KMonitor baseline.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def apply_patch(source_root, reverse=False):
    directory = Path(__file__).resolve().parent / "patches"
    metadata = json.loads((directory / "kmonitor-graceful-shutdown-20261203.json").read_text())
    patch = directory / "kmonitor-graceful-shutdown-20261203.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == metadata["patch_sha256"], "patch digest mismatch"
    source_root = Path(source_root).resolve()
    expected = "after_sha256" if reverse else "before_sha256"
    target = "before_sha256" if reverse else "after_sha256"
    hashes = {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in metadata["files"]}
    if all(hashes[name] == info[target] for name, info in metadata["files"].items()):
        return False
    assert all(hashes[name] == info[expected] for name, info in metadata["files"].items()), "unknown or mixed KMonitor baseline"
    command = ["git", "apply", "-p1", str(patch)]
    if reverse:
        command.insert(2, "--reverse")
    subprocess.run(command + ["--check"], cwd=source_root, check=True, capture_output=True)
    subprocess.run(command, cwd=source_root, check=True, capture_output=True)
    assert all(hashlib.sha256((source_root / name).read_bytes()).hexdigest() == info[target]
               for name, info in metadata["files"].items()), "patched source digest mismatch"
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--reverse", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps({"changed": apply_patch(arguments.source_root, arguments.reverse), "reversed": arguments.reverse}))
