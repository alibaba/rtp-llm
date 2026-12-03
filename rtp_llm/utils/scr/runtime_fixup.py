"""Repair process-local runtime state before releasing an SCR template.

Restore environment input is supplied as data, never shell code. Read the
platform file after each barrier, never while constructing the seed. A missing
file preserves the existing namespace-discovery fallback.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import singledispatch
from typing import TYPE_CHECKING

from rtp_llm.utils.scr.network import current_pod_ip
from rtp_llm.utils.scr.restore_context import RestoreContext

if TYPE_CHECKING:
    from rtp_llm.utils.scr.lifecycle import TemplateLifecycle


LOGGER = logging.getLogger(__name__)
RESTORE_ENV_FILE = "/etc/scr/envs.json"
# Identity/metrics inputs only. GPU topology, model config, SCR control state,
# credentials and filesystem paths require their own explicit repair contracts.
RESTORE_ENV_KEYS = frozenset(
    {
        "RequestedIP",
        "HIPPO_SLAVE_IP",
        "HIPPO_ROLE",
        "HIPPO_ROLE_SHORT_NAME",
        "HIPPO_APP",
        "HIPPO_SERVICE_NAME",
        "kmonitorSinkAddress",
        "kmonitorPort",
    }
)


@dataclass(frozen=True)
class RestoreRuntimeIdentity:
    pod_ip: str
    environment_keys: tuple[str, ...]


_runtime_identity: RestoreRuntimeIdentity | None = None


def get_restore_runtime_identity() -> RestoreRuntimeIdentity | None:
    """Latest repaired identity in this process; never used as the next input."""
    return _runtime_identity


def _read_restore_env_file() -> Mapping[str, str | None]:
    """Read a freshly published JSON environment object; absence is supported.

    The platform must publish this file for the current container, atomically.
    Its mount is the identity source for HIPPO metadata. The RequestedIP read
    from the file is separately checked against the current network namespace.
    A full environment may contain unrelated keys; only repairable identity and
    metrics inputs are selected. Null explicitly removes an allowed seed key.
    """
    try:
        with open(RESTORE_ENV_FILE, encoding="utf-8") as source:
            values = json.load(source)
    except FileNotFoundError:
        LOGGER.info(
            "SCR restore environment file %s absent; using namespace discovery "
            "and retaining other environment values",
            RESTORE_ENV_FILE,
        )
        return {}
    except (json.JSONDecodeError, UnicodeError):
        # Do not include file contents (which may contain credentials) in errors.
        raise ValueError(
            "SCR restore environment file must contain valid JSON"
        ) from None
    try:
        entries = values.items()
    except AttributeError:
        raise ValueError(
            "SCR restore environment file must contain a JSON object"
        ) from None
    return {key: value for key, value in entries if key in RESTORE_ENV_KEYS}


@singledispatch
def _validate_environment(values: object) -> dict[str, str | None]:
    raise ValueError("restore environment provider must return a mapping")


@singledispatch
def _validate_environment_string(value: object) -> None:
    raise ValueError("restore environment values must be single-line strings or None")


@_validate_environment_string.register(str)
def _validate_single_line_string(value: str) -> None:
    if any(character in value for character in ("\0", "\n", "\r")):
        raise ValueError(
            "restore environment values must be single-line strings or None"
        )


@_validate_environment.register(Mapping)
def _validate_environment_mapping(
    values: Mapping[str, str | None]
) -> dict[str, str | None]:
    result = dict(values)
    if result.keys() - RESTORE_ENV_KEYS:
        raise ValueError("restore environment contains unsupported keys")
    for value in result.values():
        if value is not None:
            _validate_environment_string(value)
    return result


def fixup_runtime_after_restore(
    lifecycle: TemplateLifecycle,
) -> RestoreRuntimeIdentity:
    """Fresh inputs -> Logger/identity -> registered component repairs.

    Called only after a successful template barrier, before any release hook.
    Also runs when a checkpoint seed resumes. No cached phase/previous identity
    is trusted to decide whether the process needs repair. Failures propagate;
    the caller must not release serving after a partial fixup.
    """
    global _runtime_identity
    updates = _validate_environment(_read_restore_env_file())
    # RequestedIP in the inherited environment may still be the seed's value.
    supplied_ip = updates["RequestedIP"] if "RequestedIP" in updates else None
    pod_ip = current_pod_ip() if supplied_ip is None else supplied_ip
    parsed = ipaddress.IPv4Address(pod_ip)
    if parsed.is_loopback or parsed.is_unspecified or parsed.is_multicast:
        raise ValueError("restore identity requires a non-loopback Pod IP")
    pod_ip = str(parsed)
    # Both the restored environment and the hostname can still name the seed.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((pod_ip, 0))
        except OSError as exc:
            source = "RequestedIP" if supplied_ip is not None else "hostname IP"
            raise ValueError(f"SCR restore {source} is not local") from exc
    extension = sys.modules.get("libth_transformer")
    try:
        refresh_logger = (
            extension.refresh_logger_after_scr if extension is not None else None
        )
    except AttributeError:
        refresh_logger = None
    if extension is not None and not callable(refresh_logger):
        raise RuntimeError(
            "loaded native library lacks SCR Logger fixup; rebuild the complete image"
        )

    previous = _runtime_identity
    for key, value in updates.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    os.environ["RequestedIP"] = pod_ip
    os.environ["POD_IP"] = pod_ip
    if refresh_logger is not None:
        refresh_logger(pod_ip)
    identity = RestoreRuntimeIdentity(pod_ip, tuple(sorted(updates)))
    _runtime_identity = identity
    # This class caches identity at import time. Refresh even before the Python
    # reporter decides whether this is a Hippo environment on release.
    hippo_module = sys.modules.get(
        "rtp_llm.aios.kmonitor.python_client.kmonitor.utils.hippo_helper"
    )
    if hippo_module is not None:
        hippo_module.HippoHelper.refresh_runtime_identity(pod_ip=pod_ip)
    # Log only identity and key names, never the file body/environment values.
    LOGGER.info(
        "SCR runtime identity fixed previous_runtime_ip=%s pod_ip=%s env_keys=%s",
        previous.pod_ip if previous else "unrecorded",
        pod_ip,
        identity.environment_keys,
    )
    if os.environ.get("HIPPO_ROLE") and "HIPPO_SLAVE_IP" not in updates:
        LOGGER.warning(
            "SCR restore input did not supply HIPPO_SLAVE_IP; "
            "host identity retained from environment, freshness unverified"
        )
    lifecycle.restore_fixup(RestoreContext(pod_ip))
    return identity
