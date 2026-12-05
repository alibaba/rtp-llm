"""TileLang runtime environment setup (libz3, TVM tmpdir, log level) for DSV4."""

import logging as _logging

_log = _logging.getLogger(__name__)


def _ensure_tvm_tmpdir_writable() -> None:
    import os
    import tempfile

    dp = os.path.join(tempfile.gettempdir(), "tvm-debug-mode-tempdirs")
    if os.path.exists(dp) and os.access(dp, os.W_OK):
        return
    try:
        if not os.path.exists(dp):
            os.makedirs(dp, exist_ok=True)
            return
    except OSError:
        pass
    fb = os.path.join("/tmp", f"rtp_tvm_tmp_{os.getuid()}")
    try:
        os.makedirs(fb, exist_ok=True)
    except OSError:
        return
    os.environ["TMPDIR"] = fb
    tempfile.tempdir = None


def _ensure_libz3_loadable() -> None:
    import ctypes
    import os
    import sys

    try:
        ctypes.CDLL("libz3.so", mode=ctypes.RTLD_GLOBAL)
        return
    except OSError:
        pass
    try:
        import z3

        lib_dir = os.path.join(os.path.dirname(z3.__file__), "lib")
    except Exception:
        return
    for sd in list(sys.path):
        if os.path.isdir(os.path.join(sd, "tilelang", "lib")):
            dd = os.path.join(sd, "z3", "lib")
            try:
                os.makedirs(dd, exist_ok=True)
                for n in os.listdir(lib_dir):
                    d = os.path.join(dd, n)
                    if n.startswith("libz3.so") and not os.path.exists(d):
                        os.symlink(os.path.join(lib_dir, n), d)
            except OSError:
                pass
    for n in ("libz3.so", "libz3.so.4.15", "libz3.so.4.13", "libz3.so.4"):
        p = os.path.join(lib_dir, n)
        if os.path.exists(p):
            try:
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                pass


_ensure_libz3_loadable()
_ensure_tvm_tmpdir_writable()

try:
    import tilelang

    tilelang.set_log_level("WARNING")
except (ImportError, OSError, RuntimeError) as _e:  # pragma: no cover
    _log.warning("[dsv4] tilelang unavailable (%s: %s)", type(_e).__name__, _e)


def prewarm(
    n_heads: int, head_dim: int, softmax_scale: float, device: str = "cuda"
) -> None:
    del n_heads, head_dim, softmax_scale, device
