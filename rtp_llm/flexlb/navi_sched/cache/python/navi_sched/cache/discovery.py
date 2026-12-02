"""Bounded, numeric diagnostics from the VIP SDK's existing local log."""

import os
from pathlib import Path
import re


def vip_bootstrap_log_stats(jmenv_domain):
    """Return the latest bootstrap curl error for this process and environment.

    This reads no more than 64 KiB and performs no network requests. Raw log
    messages and URLs never leave this helper. Missing/unreadable SDK logs are
    normal, including before the SDK's asynchronous log flush has completed.
    """
    path = Path(os.environ.get("VIPCLIENT_SET_LOG_PATH") or ".") / "vipclient-logs/vip-client"
    try:
        with path.open("rb") as source:
            source.seek(0, os.SEEK_END)
            source.seek(max(0, source.tell() - 64 * 1024))
            content = source.read(64 * 1024).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return {}
    process = re.compile(r"\[" + str(os.getpid()) + r":[^\]]+\]")
    request = re.compile(r"curl:http://" + re.escape(jmenv_domain)
                         + r":8080/[^\s]*, code:([0-9]{1,3})(?:\s|$)")
    for line in reversed(content.splitlines()):
        if not process.search(line):
            continue
        match = request.search(line)
        if match and 0 < int(match[1]) < 256:
            return {"registry_log_curl_error": int(match[1])}
    return {}
