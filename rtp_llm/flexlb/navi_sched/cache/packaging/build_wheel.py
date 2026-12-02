"""Package a previously tested native build without changing the source tree."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--runtime-lib", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.native.is_file():
        parser.error("--native must name the built _navi_sched_cache_core.so")
    root = Path(__file__).resolve().parent.parent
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
        for library in args.runtime_lib:
            if not library.is_file():
                parser.error("runtime library does not exist: " + str(library))
            shutil.copy2(library, package / library.name)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                        "--wheel-dir", str(output), str(stage)], check=True)


if __name__ == "__main__":
    main()
