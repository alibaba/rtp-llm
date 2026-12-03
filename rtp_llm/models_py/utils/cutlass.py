import sys
from pathlib import Path


def setup_cutlass_import_path() -> None:
    """Expose the ``cutlass`` package bundled by ``nvidia-cutlass-dsl``."""
    try:
        import nvidia_cutlass_dsl
    except ImportError:
        return

    for package_root in nvidia_cutlass_dsl.__path__:
        # Bazel skips .pth files. Ignore individual fragments of split wheels.
        for name in ("python_packages", "dsl_packages"):
            path = Path(package_root) / name
            package = path / "cutlass"
            if (name == "python_packages" and path.is_dir()) or (
                (package / "cute").is_dir() and (package / "_mlir").is_dir()
            ):
                if str(path) not in sys.path:
                    sys.path.insert(0, str(path))
                return
