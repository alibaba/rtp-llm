# -*- coding: utf-8 -*-
"""Shared pytest counter, ENV-SKIP classifier, and py3.12 re-exec helper for TPU test lanes."""

import os
import sys

ENV_SKIP_PREFIX = "ENV-SKIP:"
_SKIPPED_REASON_PREFIX = "Skipped: "
_REEXEC_GUARD_ENV = "_RTP_TPU_PY312_REEXECED"


def reexec_py312_if_needed() -> None:
    """Re-exec under staged Python 3.12 while preserving fds, runfiles, and non-legacy sys.path."""
    if sys.version_info >= (3, 12) or os.environ.get(_REEXEC_GUARD_ENV) == "1":
        return
    py312 = os.environ.get("TPU_CI_PY312_PYTHON", "").strip()
    if not py312 or not os.path.isfile(py312) or not os.access(py312, os.X_OK):
        return
    site_dir = os.environ.get("TPU_CI_PY312_SITE", "").strip()
    old_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    old_prefixes = tuple(os.path.realpath(p) for p in {sys.prefix, sys.base_prefix} if p and p != os.sep)

    def _is_old_runtime(entry: str) -> bool:
        if old_ver in entry:
            return True
        real = os.path.realpath(entry)
        return any(real == p or real.startswith(p + os.sep) for p in old_prefixes)

    preserved: list[str] = [site_dir] if site_dir else []
    for entry in (*sys.path, *os.environ.get("PYTHONPATH", "").split(os.pathsep)):
        if not entry or entry in preserved or _is_old_runtime(entry):
            continue
        preserved.append(entry)
    if preserved:
        os.environ["PYTHONPATH"] = os.pathsep.join(preserved)
    os.environ[_REEXEC_GUARD_ENV] = "1"
    os.execv(py312, [py312, *sys.argv])


def _is_env_skip(report) -> bool:
    """Return True iff the skip report reason starts with ENV_SKIP_PREFIX (fail-closed)."""
    longrepr = report.longrepr
    if type(longrepr) is tuple and len(longrepr) == 3:
        reason = str(longrepr[2])
        if reason.startswith(_SKIPPED_REASON_PREFIX):
            reason = reason[len(_SKIPPED_REASON_PREFIX):]
        return reason.startswith(ENV_SKIP_PREFIX)
    try:
        text = report.longreprtext or ""
    except Exception:
        text = ""
    if not text and longrepr is not None:
        text = str(longrepr)
    return (": " + ENV_SKIP_PREFIX) in text or text.lstrip().startswith(ENV_SKIP_PREFIX)


class ExecutionCount:
    """Tracks passed, ENV-SKIP exempted, unexpected skip, and collection error counts."""

    def __init__(self, label: str):
        self.label = label
        self.passed = 0
        self.skipped = 0
        self.env_skipped = 0
        self.collect_errors = 0

    def pytest_collectreport(self, report):
        if report.skipped:
            if _is_env_skip(report):
                self.env_skipped += 1
            else:
                self.skipped += 1
        elif report.failed:
            self.collect_errors += 1
            nodeid = report.nodeid or "<collection>"
            try:
                detail = report.longreprtext or str(report.longrepr)
            except Exception:
                detail = str(report.longrepr)
            summary = detail.strip().splitlines()[-1] if detail.strip() else "collection failed"
            print(f"[{self.label}] COLLECT ERROR in {nodeid}: {summary}")

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed += 1
        if report.skipped:
            if _is_env_skip(report):
                self.env_skipped += 1
            else:
                self.skipped += 1

    def pytest_sessionfinish(self, session, exitstatus):
        print(
            f"[{self.label}] collected={session.testscollected} "
            f"passed={self.passed} env_skipped={self.env_skipped} "
            f"skipped={self.skipped} failed={session.testsfailed} "
            f"collect_errors={self.collect_errors}"
        )
        if self.collect_errors:
            print(f"ERROR: collection failed ({self.collect_errors} collect error(s))")
            if exitstatus == 0:
                session.exitstatus = 1
        elif exitstatus == 0 and (self.passed == 0 or self.skipped):
            print("ERROR: CPU lane requires executed tests with no unexpected skips")
            session.exitstatus = 1
