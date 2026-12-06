"""Serialize cooperating extension builders with an exit-released lock."""

import fcntl
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def locked_build_directory(torch_build_directory, timeout_seconds=300):
    # Only builders using this protocol may access this namespace. In particular,
    # never reap a legacy Torch baton: its compiler may still be running.
    root = Path(torch_build_directory) / "rtp_flock_v1"
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    # Keep this inode across releases so existing waiters cannot be bypassed.
    # Python opens the descriptor non-inheritable; compiler execs cannot retain it.
    with (root / ".load.lock").open("a+") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for extension build: {root}")
                time.sleep(min(0.05, remaining))
        try:
            current = root / "current"
            try:
                name = current.read_text().strip()
            except FileNotFoundError:
                name = ""
            directory = root / name
            if not (
                name.startswith("build-")
                and Path(name).name == name
                and directory.is_dir()
                and not (directory / "lock").exists()
            ):
                directory = Path(tempfile.mkdtemp(prefix="build-", dir=root))
            # Publish only completed builds. If the owner dies, its compiler
            # children may outlive it; a fresh directory isolates their writes.
            # Keep all prior artifacts and batons, including legacy Torch ones.
            current.write_text("")
            yield directory
            current.write_text(directory.name)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
