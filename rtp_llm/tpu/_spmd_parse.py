# -*- coding: utf-8 -*-
"""Canonical stdlib-only multi-host SPMD config/address parsers shared across L0/L2/L3."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

__all__ = [
    "parse_bool_flag",
    "parse_host_port",
    "parse_local_device_ids",
    "parse_peer_addrs",
]

_TRUTHY: Tuple[str, ...] = ("1", "true", "yes", "on")
_FALSY: Tuple[str, ...] = ("0", "false", "no", "off")


def parse_bool_flag(value: Any, *, default: bool = False) -> bool:
    """Parse an optional boolean flag from bool, int, or string wire/CLI input."""
    if value is None or value == "":
        return default
    if type(value) is bool:
        return value
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def parse_host_port(
    item: Any,
    what: str = "address",
    *,
    string_only: bool = False,
) -> Tuple[str, int]:
    """Parse ``'host:port'``, ``[host, port]``, or ``{'host': ..., 'port': ...}`` into ``(host, port)``."""
    if type(item) is str:
        text = item.strip()
        if not text or ":" not in text:
            raise ValueError(f"{what} must be non-empty 'host:port', got {item!r}")
        host, port_raw = text.rsplit(":", 1)
        host = host.strip()
    elif string_only:
        raise ValueError(f"{what} must be 'host:port' string, got {item!r}")
    elif type(item) in (list, tuple) and len(item) == 2:
        host, port_raw = str(item[0]).strip(), item[1]
    elif type(item) is dict:
        host, port_raw = str(item.get("host", "")).strip(), item.get("port")
    else:
        raise ValueError(f"{what} entry must be 'host:port' or [host, port], got {item!r}")
    if not host:
        raise ValueError(f"{what} host must be non-empty in {item!r}")
    if type(port_raw) is bool:
        raise ValueError(f"{what} port cannot be bool in {item!r}")
    try:
        port = int(port_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} port must be int, got {item!r}") from exc
    if port < 1 or port > 65535:
        raise ValueError(f"{what} port out of range 1..65535: {port!r}")
    return (host, port)


def parse_peer_addrs(raw: Any, what: str = "spmd_peer_addrs") -> Tuple[Tuple[str, int], ...]:
    """Parse a CSV string or sequence of host/port entries into validated ``((host, port), ...)``."""
    if raw is None or raw == "":
        return ()
    if type(raw) is str:
        text = raw.strip()
        if not text:
            return ()
        items: List[Any] = [tok.strip() for tok in text.split(",") if tok.strip()]
    elif type(raw) in (list, tuple):
        items = list(raw)
    else:
        raise ValueError(f"{what} must be list/tuple/csv, got {raw!r}")
    return tuple(parse_host_port(item, what) for item in items)


def parse_local_device_ids(
    raw: Any,
    *,
    allow_empty: bool = False,
    check_unique: bool = True,
    what: str = "jax_local_device_ids",
) -> Optional[Tuple[int, ...]]:
    """Parse comma-separated or list/tuple non-negative local JAX device IDs."""
    if raw is None or raw == "":
        return None
    if type(raw) is str:
        items: List[Any] = [tok.strip() for tok in raw.split(",") if tok.strip()]
    elif type(raw) in (list, tuple):
        items = list(raw)
    else:
        raise ValueError(f"{what} must be list/tuple/csv, got {raw!r}")
    if not items and not allow_empty:
        raise ValueError(f"{what} cannot be empty when specified")
    ids: List[int] = []
    for item in items:
        if type(item) is bool:
            raise ValueError(f"{what} element cannot be bool: {item!r}")
        try:
            val = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{what} element must be int, got {item!r}") from exc
        if val < 0:
            raise ValueError(f"{what} must be >= 0, got {val!r}")
        ids.append(val)
    if check_unique and len(set(ids)) != len(ids):
        raise ValueError(f"{what} must not contain duplicates: {ids!r}")
    return tuple(ids)
