"""Standalone deployment diagnostic; excluded from the cache wheel.

Uses the installed cache plugin and the system curl command. Only numeric
status, fixed diagnostic labels, IP addresses and hashes are emitted, never SDK log messages,
request URLs, response bodies or inherited environment values.
"""

import hashlib
import copy
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote, urlsplit
import uuid


def emit(phase, **fields):
    print(json.dumps({"event": "cache_discovery_diagnostic", "phase": phase, **fields}), flush=True)


def direct_data_probe(config, endpoints):
    """Explicit diagnostic only; never a fallback for service discovery."""
    from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheKey
    from navi_sched.cache import _navi_sched_cache_core as core

    if not isinstance(endpoints, list) or not 1 <= len(endpoints) <= 3:
        raise ValueError("expected one to three diagnostic endpoints")
    nodes = []
    for endpoint in endpoints:
        if (not isinstance(endpoint, list) or len(endpoint) != 2
                or type(endpoint[1]) is not int or not 0 < endpoint[1] < 65536):
            raise ValueError("expected diagnostic IP and port pairs")
        nodes.append((str(ipaddress.ip_address(endpoint[0])), endpoint[1]))
    if len(set(nodes)) != len(nodes):
        raise ValueError("duplicate diagnostic endpoints")
    probe = copy.deepcopy(config)
    probe.diagnostic_nodes = nodes
    probe.replicas = min(2, len(nodes))
    key = NaviSchedCacheKey()
    key.tenant_id = "navisched-cache-diagnostic"
    key.namespace_name = "connectivity-probe"
    key.key = uuid.uuid4().hex
    first, second = b"cache-connectivity-first\x00" * 1024, b"cache-connectivity-next\x00" * 1024
    with NaviSchedCacheClient(probe) as writer:
        try:
            discovered = writer._nodes()
            assert {(node.host, node.port) for node in discovered} == set(nodes)
            requests = [writer._request(core._Action.LIST, key.hash()) for _ in discovered]
            replies = writer._call(discovered, requests, time.monotonic() + probe.timeout_ms / 1000)
            assert len(replies) == len(nodes) and all(reply is not None and reply.status == 0 for reply in replies)
            assert writer.append(key, first) == len(first)
            assert writer.append(key, second) == len(first + second)
            with NaviSchedCacheClient(probe) as reader:
                assert reader.get(key) == first + second
                reader.delete(key)
                assert reader.get(key) is None
            emit("direct_data_probe", passed=True, node_count=len(nodes),
                 bytes_verified=len(first + second), discovery_bypassed_for_test=True)
        finally:
            writer.delete(key)


def log_snapshot(domain):
    path = Path(os.environ.get("VIPCLIENT_SET_LOG_PATH") or ".") / "vipclient-logs/vip-client"
    try:
        with path.open("rb") as source:
            source.seek(0, os.SEEK_END)
            size = source.tell()
            source.seek(max(0, size - 65536))
            content = source.read(65536).decode("utf-8", errors="replace")
    except OSError as error:
        return {"log_available": False, "log_errno": error.errno}, None
    process = re.compile(r"\[" + str(os.getpid()) + r":[^\]]+\]")
    lines = [line for line in content.splitlines() if process.search(line)]
    requests = [line.split("QueryVipDomain request url: ", 1)[1].strip()
                for line in lines if "QueryVipDomain request url: " in line]
    url = requests[-1] if requests else None
    if url:
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname != domain or parsed.port != 8080
                or parsed.username or parsed.password or "\r" in url or "\n" in url):
            url = None
    return {"log_available": True, "log_size_bytes": size, "own_log_records": len(lines),
            "bootstrap_requests": len(requests),
            "bootstrap_url_matches_config": url is not None,
            "bootstrap_parse_errors": sum("parse vip empty" in line for line in lines),
            "site_query_errors": sum("query site error" in line for line in lines)}, url


def label_variants(url):
    match = re.search(r"[?&]labels=", url)
    if not match:
        return url, url
    return url[:match.start()], url[:match.end()] + quote(url[match.end():], safe="")


def response_features(payload, headers):
    text = payload.decode("utf-8", errors="replace").lower()
    phrases = {
        "no_hosts_for_vipserver": "no hosts for vipserver",
        "plain_http_to_https": "the plain http request was sent to https port",
        "header_too_large": "request header or cookie too large",
        "invalid_hostname": "invalid hostname",
        "invalid_request_target": "invalid character found in the request target",
        "missing_certificate": "no required ssl certificate was sent",
    }
    words = {"http", "https", "request", "labels", "app", "site", "host", "header", "cookie",
             "invalid", "missing", "required", "denied", "allowed", "forbidden", "nginx", "tengine",
             "nacos", "tomcat", "port", "certificate", "parameter", "path", "source", "address"}
    media = re.findall(r"(?im)^content-type:\s*([^;\r\n]+)", headers)
    media = media[-1].strip().lower() if media else None
    if media not in ("text/html", "text/plain", "application/json"):
        media = None
    return {"response_content_type": media,
            "response_traits": sorted(name for name, phrase in phrases.items() if phrase in text),
            "response_words": sorted(words.intersection(re.findall(r"[a-z]+", text))),
            "response_server_families": [name for name in ("nginx", "tengine", "envoy", "apache", "jetty", "tomcat")
                                         if re.search(r"(?im)^server:\s*" + name + r"(?:[/\s]|$)", headers)]}


def curl_probe(url, seconds, directory, pin_ip=None):
    executable = shutil.which("curl")
    if not executable:
        return {"curl_available": False}
    body = directory / ("bootstrap-" + uuid.uuid4().hex)
    headers = body.with_suffix(".headers")
    body.touch(mode=0o600)
    headers.touch(mode=0o600)
    # URL is passed through stdin so a possible SDK authentication query never
    # appears in argv, process listings or the emitted report.
    config = 'url = "' + url.replace("\\", "\\\\").replace('"', '\\"') + '"\n'
    command = [executable, "-q", "--globoff", "--config", "-", "--noproxy", "*", "--silent", "--location",
         "--max-redirs", "5", "--connect-timeout", str(seconds), "--max-time", str(seconds),
         "--max-filesize", "65536", "--output", str(body), "--dump-header", str(headers),
         "--write-out", "%{http_code}\n%{remote_ip}\n%{time_total}"]
    if pin_ip:
        address = ipaddress.ip_address(pin_ip)
        address = "[" + str(address) + "]" if address.version == 6 else str(address)
        parsed = urlsplit(url)
        command.extend(["--resolve", f"{parsed.hostname}:{parsed.port}:{address}"])
    result = subprocess.run(command,
        input=config, capture_output=True, text=True, timeout=seconds + 5)
    fields = result.stdout.splitlines()
    status = int(fields[0]) if fields and fields[0].isdigit() else None
    try:
        address = str(ipaddress.ip_address(fields[1]))
    except (IndexError, ValueError):
        address = None
    try:
        elapsed = float(fields[2])
    except (IndexError, ValueError):
        elapsed = None
    payload = b""
    if body.exists():
        with body.open("rb") as source:
            payload = source.read(65536)
    with headers.open() as source:
        header_text = source.read(65536)
    servers = []
    for line in payload.decode("utf-8", errors="replace").splitlines():
        try:
            servers.append(str(ipaddress.ip_address(line.strip())))
        except ValueError:
            pass
    return {"curl_available": True, "timeout_seconds": seconds, "curl_exit_code": result.returncode,
            "http_status": status, "remote_ip": address, "elapsed_seconds": elapsed,
            "response_bytes": len(payload), "response_sha256": hashlib.sha256(payload).hexdigest(),
            "serverlist_ip_count": len(servers), **response_features(payload, header_text)}


def main():
    from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig

    config = NaviSchedCacheClientConfig.from_env()
    if not re.fullmatch(r"[A-Za-z0-9.-]+", config.jmenv_domain):
        raise ValueError("Expected a bootstrap hostname")
    scratch = Path(os.environ["GET_TEMP_DATA_PATH"])
    scratch.mkdir(parents=True, exist_ok=True)
    emit("start", uid=os.getuid(), cwd_os_access_writable=os.access(".", os.W_OK),
         native_sdk_workspace="private_scratch")
    os.chdir(scratch)
    if os.environ.get("NAVI_SCHED_CACHE_PROBE_NODES"):
        direct_data_probe(config, json.loads(os.environ["NAVI_SCHED_CACHE_PROBE_NODES"]))
    with NaviSchedCacheClient(config) as client:
        try:
            client._nodes()
            emit("initial_snapshot", nodes_available=True)
        except ConnectionError as error:
            emit("initial_snapshot", nodes_available=False,
                 diagnostics={name: value for name, value in getattr(error, "cache_diagnostics", {}).items()
                              if name in ("registry_ok", "registry_error", "registry_nodes",
                                          "registry_valid", "gig_nodes", "registry_log_curl_error")
                              and type(value) is int})
        # Let the existing SDK logger's 30-second flush interval expire.
        time.sleep(33)
        report, url = log_snapshot(config.jmenv_domain)
        emit("sdk_log", **report)
        if url:
            source = "sdk_log"
        else:
            source = "unlabelled_default_path"
            url = "http://" + config.jmenv_domain + ":8080/vipserver/serverlist"
        plain, encoded = label_variants(url)
        emit("request_shape", default_path=urlsplit(url).path == "/vipserver/serverlist",
             labels_present=plain != url, encoding_changes_url=encoded != url,
             nacos_labels_override_present=bool(os.environ.get("NACOS_ENV_LABELS")),
             serverlist_path_override_present=bool(os.environ.get("VIPCLIENT_SET_SERVERLIST_PATH")))
        with tempfile.TemporaryDirectory(prefix="vip-bootstrap-", dir=scratch) as temporary:
            directory = Path(temporary)
            baseline = {}
            for seconds in (1, 5):
                baseline = curl_probe(url, seconds, directory)
                emit("bootstrap_http", request_source=source, variant="sdk_original", **baseline)
            emit("bootstrap_http", request_source=source, variant="without_labels",
                 **curl_probe(plain, 5, directory))
            if encoded != url:
                for index, (variant, request) in enumerate([
                        ("original", url), ("encoded", encoded), ("original", url), ("encoded", encoded)]):
                    emit("bootstrap_http", request_source=source, variant=variant, comparison_index=index,
                         **curl_probe(request, 5, directory, pin_ip=baseline.get("remote_ip")))
            if "plain_http_to_https" in baseline.get("response_traits", []):
                emit("bootstrap_http", request_source=source, variant="https",
                     **curl_probe("https://" + url.removeprefix("http://"), 5, directory))
            # Existing na61 Whale provider paths, used only for this isolated probe.
            for variant, path in [("ai_infra_zb", "/vipserver/serverlist-ai-infra-zb?nofix=1"),
                                  ("multi_cloud_zb", "/vipserver/serverlist-multi-cloud-zb?nofix=1")]:
                parsed = urlsplit(url)
                request = f"http://{parsed.netloc}" + path
                emit("bootstrap_http", request_source="known_provider_path", variant=variant,
                     **curl_probe(request, 5, directory))
        emit("final_sdk", diagnostics=client._runtime.discovery_stats(config.vip_domain, config.jmenv_domain))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        emit("diagnostic_error", error_type=type(error).__name__)
        raise SystemExit(1) from None
