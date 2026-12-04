"""Isolated `--resident_weights_mode dev` store lifecycle and warm-attach verification helper.

Provides store isolation via explicit ``--name <store_name>`` CLI flags and
``unittest.mock.patch.object(store, "default_store_name", ...)`` so tests and
helpers never touch process-wide environment mappings.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import subprocess
import sys
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence
from unittest.mock import patch

from rtp_llm.resident_weights import store

_PUBLISHED_RE = re.compile(r"published resident weights\s+(\S+/(\S+)):")
_ATTACHED_RE = re.compile(r"attached resident weights\s+(\S+/(\S+)):")
_LOAD_WEIGHTS_RE = re.compile(r"load weights took\b", re.IGNORECASE)
_NOTHING_PUBLISHED_RE = re.compile(
    r"nothing published, loading from the checkpoint", re.IGNORECASE
)


def make_isolated_store_name(prefix: str = "dspark_refactor") -> str:
    """Return a unique per-user abstract-socket store name for isolated dev testing."""
    clean_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix).strip("_") or "test"
    return (
        f"rtp_llm_resident_weights.{os.getuid()}."
        f"{clean_prefix}_{uuid.uuid4().hex[:8]}"
    )


@contextlib.contextmanager
def patch_store_name(store_name: str) -> Iterator[str]:
    """Route in-process ``store.default_store_name()`` calls to ``store_name``."""
    with patch.object(store, "default_store_name", return_value=store_name):
        yield store_name


def is_store_running(store_name: str) -> bool:
    """Return True if the resident weight store socket accepts ``LIST`` requests."""
    try:
        store.list_store(store_name)
        return True
    except (ConnectionRefusedError, FileNotFoundError):
        return False


def list_isolated_store(store_name: str) -> store.StoreReply:
    """Query slots and settings from ``store_name``."""
    return store.list_store(store_name)


def ensure_isolated_store(
    store_name: str,
    *,
    offload_after_s: float = 600.0,
    idle_ttl_s: float = 3600.0,
    move_timeout_s: float = 600.0,
    host_reserve_ratio: float = 0.2,
    host_reserve_min_gb: float = 0.0,
    owner_pid: Optional[int] = None,
    timeout: float = 30.0,
) -> store.StoreSettings:
    """Start (or connect to) an isolated resident-weight store under ``store_name``."""
    settings = store.StoreSettings(
        offload_after_s=offload_after_s,
        idle_ttl_s=idle_ttl_s,
        move_timeout_s=move_timeout_s,
        host_reserve_ratio=host_reserve_ratio,
        host_reserve_min_gb=host_reserve_min_gb,
    )
    return store.ensure_running(
        store_name,
        timeout=timeout,
        owner_pid=owner_pid,
        settings=settings,
    )


def drop_slots(store_name: str, slot_keys: Optional[Sequence[str]] = None) -> int:
    """Drop specific slots (or all slots when ``slot_keys is None``); return drop count."""
    try:
        if slot_keys is None:
            reply = store.list_store(store_name)
            existing = list((reply.slots or {}).keys())
            store.drop_slot(store_name)
            return len(existing)
        dropped = 0
        for slot_key in slot_keys:
            if store.drop_slot(store_name, slot_key=slot_key) is not None:
                dropped += 1
        return dropped
    except (ConnectionRefusedError, FileNotFoundError):
        return 0


def stop_store(store_name: str, *, wait_timeout_s: float = 10.0) -> bool:
    """Stop ``store_name`` and wait until its socket is unreachable."""
    try:
        store.stop_store(store_name)
    except (ConnectionRefusedError, FileNotFoundError):
        return True

    deadline = time.monotonic() + max(0.1, float(wait_timeout_s))
    while time.monotonic() < deadline:
        if not is_store_running(store_name):
            return True
        time.sleep(0.05)
    return not is_store_running(store_name)


@contextlib.contextmanager
def store_lifecycle_context(
    store_name: Optional[str] = None,
    *,
    prefix: str = "dspark_refactor",
    offload_after_s: float = 600.0,
    idle_ttl_s: float = 3600.0,
    move_timeout_s: float = 600.0,
    host_reserve_ratio: float = 0.2,
    host_reserve_min_gb: float = 0.0,
    owner_pid: Optional[int] = None,
    drop_before_stop: bool = True,
    timeout: float = 30.0,
) -> Iterator[str]:
    """Context manager ensuring an isolated store starts, is patched, and always stops."""
    resolved_name = store_name or make_isolated_store_name(prefix=prefix)
    ensure_isolated_store(
        resolved_name,
        offload_after_s=offload_after_s,
        idle_ttl_s=idle_ttl_s,
        move_timeout_s=move_timeout_s,
        host_reserve_ratio=host_reserve_ratio,
        host_reserve_min_gb=host_reserve_min_gb,
        owner_pid=owner_pid,
        timeout=timeout,
    )
    try:
        with patch_store_name(resolved_name):
            yield resolved_name
    finally:
        if drop_before_stop:
            drop_slots(resolved_name)
        stopped = stop_store(resolved_name)
        if not stopped:
            raise RuntimeError(
                f"Isolated resident weight store {resolved_name!r} remained active after stop"
            )


def run_store_cli(
    command: str,
    store_name: str,
    *,
    slot_key: Optional[str] = None,
    extra_args: Sequence[str] = (),
    python_executable: str = sys.executable,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Invoke ``python -m rtp_llm.resident_weights.store <command> --name <store_name>``."""
    cmd = [
        python_executable,
        "-m",
        "rtp_llm.resident_weights.store",
        command,
        "--name",
        store_name,
    ]
    if slot_key:
        cmd.extend(["--slot", slot_key])
    cmd.extend(extra_args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def build_dev_mode_server_args(
    *,
    checkpoint_path: str,
    model_type: str,
    sp_type: Optional[str] = None,
    sp_checkpoint_path: Optional[str] = None,
    sp_model_type: Optional[str] = None,
    gen_num_per_cycle: Optional[int] = None,
    start_port: Optional[int] = None,
    offload_after_s: Optional[float] = None,
    idle_ttl_s: Optional[float] = None,
    extra_args: Sequence[str] = (),
) -> List[str]:
    """Build ``rtp_llm.start_server`` CLI arguments for ``--resident_weights_mode dev``."""
    args: List[str] = [
        "--resident_weights_mode",
        "dev",
        "--checkpoint_path",
        checkpoint_path,
        "--model_type",
        model_type,
    ]
    if sp_type is not None:
        args.extend(["--sp_type", sp_type])
    if sp_checkpoint_path is not None:
        args.extend(["--sp_checkpoint_path", sp_checkpoint_path])
    if sp_model_type is not None:
        args.extend(["--sp_model_type", sp_model_type])
    if gen_num_per_cycle is not None:
        args.extend(["--gen_num_per_cycle", str(gen_num_per_cycle)])
    if start_port is not None:
        args.extend(["--start_port", str(start_port)])
    if offload_after_s is not None:
        args.extend(["--resident_weights_offload_after_s", str(offload_after_s)])
    if idle_ttl_s is not None:
        args.extend(["--resident_weights_idle_ttl_s", str(idle_ttl_s)])
    args.extend(extra_args)
    return args


def assert_warm_attach_logs(
    cold_log_text: str,
    warm_log_text: str,
    *,
    require_published: bool = True,
    expected_roles: Sequence[str] = (),
) -> Dict[str, List[str]]:
    """Verify cold-publish -> warm-attach log invariants for ``--resident_weights_mode dev``.

    Checks:
      1. Cold log contains ``published resident weights <GPU_UUID>/<role>: ...``
         (when ``require_published=True``).
      2. Warm log contains ``attached resident weights <GPU_UUID>/<role>: ...``.
      3. Warm log contains neither ``load weights took`` nor
         ``nothing published, loading from the checkpoint``.
      4. Every role in ``expected_roles`` is present in both published/attached slots.
    """
    published_matches = _PUBLISHED_RE.findall(cold_log_text)
    attached_matches = _ATTACHED_RE.findall(warm_log_text)
    published_slots = [slot for slot, _role in published_matches]
    attached_slots = [slot for slot, _role in attached_matches]
    published_roles = {role for _slot, role in published_matches}
    attached_roles = {role for _slot, role in attached_matches}

    if require_published and not published_slots:
        raise AssertionError(
            "Cold start log is missing 'published resident weights <GPU_UUID>/<role>:'"
        )
    if not attached_slots:
        raise AssertionError(
            "Warm restart log is missing 'attached resident weights <GPU_UUID>/<role>:'"
        )
    if _LOAD_WEIGHTS_RE.search(warm_log_text):
        raise AssertionError(
            "Warm restart log unexpectedly contains 'load weights took'"
        )
    if _NOTHING_PUBLISHED_RE.search(warm_log_text):
        raise AssertionError(
            "Warm restart log fell back with 'nothing published, loading from the checkpoint'"
        )
    for role in expected_roles:
        if require_published and role not in published_roles:
            raise AssertionError(
                f"Role {role!r} missing from cold published slots {published_slots}"
            )
        if role not in attached_roles:
            raise AssertionError(
                f"Role {role!r} missing from warm attached slots {attached_slots}"
            )
    return {
        "published_slots": published_slots,
        "attached_slots": attached_slots,
    }


def verify_dev_mode_restart_logs(
    cold_runner: Callable[[str], str],
    warm_runner: Callable[[str], str],
    *,
    store_name: Optional[str] = None,
    expected_roles: Sequence[str] = (),
) -> Dict[str, Any]:
    """Run cold-then-warm callbacks inside ``store_lifecycle_context`` and assert logs + cleanup."""
    resolved_name = store_name or make_isolated_store_name()
    with store_lifecycle_context(resolved_name):
        cold_log = cold_runner(resolved_name)
        reply_mid = list_isolated_store(resolved_name)
        warm_log = warm_runner(resolved_name)
        parsed = assert_warm_attach_logs(
            cold_log, warm_log, expected_roles=expected_roles
        )
        parsed["slot_count"] = len(reply_mid.slots or {})
    if is_store_running(resolved_name):
        raise AssertionError(f"Store {resolved_name!r} leaked after context exit")
    return parsed


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for managing or verifying isolated ``dev`` resident weight stores."""
    parser = argparse.ArgumentParser(
        description="Isolated --resident_weights_mode dev lifecycle helper"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name in ("ensure", "list", "drop", "stop"):
        sp = sub.add_parser(cmd_name)
        sp.add_argument("--name", required=True, help="Isolated store socket name")
        if cmd_name == "drop":
            sp.add_argument("--slot", default=None, help="Optional single slot key")
        if cmd_name == "ensure":
            sp.add_argument("--offload-after-s", type=float, default=600.0)
            sp.add_argument("--idle-ttl-s", type=float, default=3600.0)

    chk = sub.add_parser("check-logs")
    chk.add_argument("--cold-log", required=True)
    chk.add_argument("--warm-log", required=True)
    chk.add_argument("--role", action="append", default=[])

    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.cmd == "ensure":
        settings = ensure_isolated_store(
            ns.name,
            offload_after_s=ns.offload_after_s,
            idle_ttl_s=ns.idle_ttl_s,
        )
        print(
            f"ensured {ns.name}: offload_after_s={settings.offload_after_s} "
            f"idle_ttl_s={settings.idle_ttl_s}"
        )
        return 0
    if ns.cmd == "list":
        reply = list_isolated_store(ns.name)
        slots = sorted((reply.slots or {}).keys())
        print(f"{ns.name}: {len(slots)} slots {slots}")
        return 0
    if ns.cmd == "drop":
        count = drop_slots(ns.name, [ns.slot] if ns.slot else None)
        print(f"dropped {count} slot(s) from {ns.name}")
        return 0
    if ns.cmd == "stop":
        stopped = stop_store(ns.name)
        print(f"stopped {ns.name}: {stopped}")
        return 0 if stopped else 1
    if ns.cmd == "check-logs":
        with open(ns.cold_log, "r", encoding="utf-8") as cf:
            cold_text = cf.read()
        with open(ns.warm_log, "r", encoding="utf-8") as wf:
            warm_text = wf.read()
        res = assert_warm_attach_logs(cold_text, warm_text, expected_roles=ns.role)
        print(
            f"verified warm attach: published={res['published_slots']} "
            f"attached={res['attached_slots']}"
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
