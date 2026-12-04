"""Transport existing V6D inventory observations through the Agent's Navi runtime."""
from urllib.parse import urlsplit


class V6DCacheSnapshotSource:
    def __init__(self, bridge):
        self._bridge = bridge
        self._configuration = None
        self._source = None

    def submit(self, scheduler):
        context = scheduler._client_context
        if context is None:
            return None  # PP worker handshake has not installed the clients yet.
        client = context.client
        # This is the same physical-node list used by V6D's inventory gather.
        clients = client._clients if hasattr(client, "_clients") else (client,)
        descriptors = tuple((node.rpc.base_url, node.rpc.session_id) for node in clients)
        if not descriptors:
            return None
        if descriptors != self._configuration:
            endpoints = []
            for base_url, session_id in descriptors:
                if any(char in base_url for char in "\x00\r\n\t "):
                    raise ValueError("invalid V6D inventory endpoint")
                url = urlsplit(base_url)
                if (url.scheme != "http" or not url.hostname or url.username is not None
                        or url.password is not None or url.path not in ("", "/")
                        or url.query or url.fragment):
                    raise ValueError("invalid V6D inventory endpoint")
                port = 80 if url.port is None else url.port
                if not 1 <= port <= 65535:
                    raise ValueError("invalid V6D inventory endpoint port")
                endpoints.append((f"{url.hostname}:{port}", session_id))
            # V6D RPCClient._get_async_client uses httpx.Timeout(60.0).
            # Reuse its existing timeout and sessions; do not create an HTTP client.
            source = self._bridge.create_cache_snapshot_source(endpoints, 60_000, 64 * 1024 * 1024)
            if source is None:
                raise RuntimeError("Agent cache snapshot transport is unavailable")
            self._source = source
            self._configuration = descriptors
        return self._source.submit()
