"""One structured configuration source for the cache runtime."""

from dataclasses import dataclass, field
import json
import os


def _boolean(value):
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
        return value.lower() in ("true", "1")
    raise ValueError("boolean environment values must be true, false, 1 or 0")


def _settings(fields):
    values = {}
    for name, (variable, convert, default) in fields.items():
        value = os.environ.get("NAVI_SCHED_CACHE_" + variable, default)
        values[name] = convert(value) if value is not None else None
    return values


@dataclass
class NaviSchedCacheClientConfig:
    vip_domain: str = ""
    jmenv_domain: str = ""
    service_key: str = ""
    timeout_ms: int | None = None
    block_bytes: int = 1024 * 1024
    replicas: int = 2
    max_fanout: int = 64
    max_nodes_per_key: int = 3
    # Explicit test-only discovery; never an automatic fallback from VIPServer.
    diagnostic_nodes: list = field(default_factory=list)
    discovery_timeout_ms: int = 15000
    write_timeout_ms: int | None = None

    def __post_init__(self):
        # Resolve both fields before vars/asdict serialization. The checkpoint
        # adapter reconstructs this object from a mapping; an explicit resolved
        # write value must survive that round trip instead of reverting to 5s.
        legacy = self.timeout_ms
        if self.write_timeout_ms is None:
            self.write_timeout_ms = 25000 if legacy is None else min(legacy, 25000)
        if legacy is None:
            self.timeout_ms = 5000

    @classmethod
    def from_env(cls):
        values = _settings({
            "discovery_timeout_ms": ("DISCOVERY_TIMEOUT_MS", int, 15000),
            "vip_domain": ("VIP_DOMAIN", str, ""),
            "jmenv_domain": ("JMENV_DOMAIN", str, ""),
            "service_key": ("SERVICE_KEY", str, ""),
            "timeout_ms": ("TIMEOUT_MS", int, None),
            "write_timeout_ms": ("WRITE_TIMEOUT_MS", int, None),
            "block_bytes": ("BLOCK_BYTES", int, 1048576),
            "replicas": ("REPLICAS", int, 2),
            "max_fanout": ("MAX_FANOUT", int, 64),
            "max_nodes_per_key": ("MAX_NODES_PER_KEY", int, 3),
        })
        # Existing deployments explicitly choosing the legacy timeout retain
        # that choice, ahead of the new environment default/setting. Writes
        # stay below the server's 30s quota lease; reads/control retain the exact
        # legacy value, including historical values above 25s.
        if values["timeout_ms"] is not None:
            values["write_timeout_ms"] = min(values["timeout_ms"], 25000)
        return cls(**values)

    @property
    def server_biz(self):
        return self.vip_domain or "navi_sched.cache.server"

    def validate(self):
        if not self.diagnostic_nodes and not (self.vip_domain and self.jmenv_domain):
            raise ValueError("VIPServer domain and jmenv_domain are required")
        if not (0 < self.block_bytes <= 8 * 1024 * 1024):
            raise ValueError("block_bytes must be in (0, 8 MiB]")
        if not 0 <= self.discovery_timeout_ms <= (1 << 31) - 1:
            raise ValueError("discovery_timeout_ms must fit a nonnegative millisecond interval")
        if self.timeout_ms <= 0 or self.replicas <= 0 or self.max_fanout <= 0:
            raise ValueError("timeout, replicas and max_fanout must be positive")
        if not 0 < self.write_timeout_ms <= 25000:
            raise ValueError("write_timeout_ms must be in (0, 25000] for the 30s quota lease")
        if self.max_nodes_per_key < 0 or (self.max_nodes_per_key and self.max_nodes_per_key < self.replicas):
            raise ValueError("max_nodes_per_key must be zero or at least replicas")


@dataclass
class NaviSchedCacheServerConfig:
    vip_domain: str = ""
    port: int = 0
    http_port: int = 0
    execution_reserve_bytes: int = 5 * 1024 * 1024 * 1024
    ttl_seconds: int = 86400
    processing_size: int = 8192
    queue_size: int = 8192
    jmenv_domain: str = "jmenv.tbsite.net"
    migration_enabled: bool = True
    migration_rpc_timeout_ms: int = 3000
    migration_max_chunks: int = 8
    migration_max_bytes: int = 64 * 1024 * 1024
    migration_per_target_chunks: int = 2
    migration_per_target_bytes: int = 16 * 1024 * 1024
    migration_max_targets: int = 4096
    migration_max_pending_deletes: int = 32
    migration_max_delete_bytes: int = 16 * 1024 * 1024

    @classmethod
    def from_env(cls):
        return cls(**_settings({
            "vip_domain": ("VIP_DOMAIN", str, ""),
            "jmenv_domain": ("JMENV_DOMAIN", str, "jmenv.tbsite.net"),
            "port": ("PORT", int, 0),
            "http_port": ("HTTP_PORT", int, 0),
            "execution_reserve_bytes": ("EXECUTION_RESERVE_BYTES", int, 5 * 1024 * 1024 * 1024),
            "ttl_seconds": ("TTL_SECONDS", int, 86400),
            "processing_size": ("SERVER_PROCESSING_SIZE", int, 8192),
            "queue_size": ("SERVER_QUEUE_SIZE", int, 8192),
            "migration_enabled": ("MIGRATION_ENABLED", _boolean, True),
            "migration_rpc_timeout_ms": ("MIGRATION_RPC_TIMEOUT_MS", int, 3000),
            "migration_max_chunks": ("MIGRATION_MAX_CHUNKS", int, 8),
            "migration_max_bytes": ("MIGRATION_MAX_BYTES", int, 64 * 1024 * 1024),
            "migration_per_target_chunks": ("MIGRATION_PER_TARGET_CHUNKS", int, 2),
            "migration_per_target_bytes": ("MIGRATION_PER_TARGET_BYTES", int, 16 * 1024 * 1024),
            "migration_max_targets": ("MIGRATION_MAX_TARGETS", int, 4096),
            "migration_max_pending_deletes": ("MIGRATION_MAX_PENDING_DELETES", int, 32),
            "migration_max_delete_bytes": ("MIGRATION_MAX_DELETE_BYTES", int, 16 * 1024 * 1024),
        }))

    @property
    def server_biz(self):
        return self.vip_domain or "navi_sched.cache.server"

    def validate(self):
        if any(type(value) is not int or not 0 < value <= (1 << 31) - 1
               for value in (self.processing_size, self.queue_size)):
            raise ValueError("server processing and queue sizes must be positive signed 32-bit integers")
        if self.execution_reserve_bytes <= 0 or not (0 < self.ttl_seconds <= 31536000):
            raise ValueError("invalid execution reserve or TTL")
        if not (0 <= self.port < 65536 and 0 <= self.http_port < 65536):
            raise ValueError("invalid listen port")
        if type(self.migration_enabled) is not bool:
            raise ValueError("migration_enabled must be a boolean")
        # Keep these bounds identical to MigrationOptions::valid(). Only RPCs
        # have timeouts; migration has no overall time budget.
        bounds = {
            "migration_rpc_timeout_ms": (1, 25000),
            "migration_max_chunks": (1, 1024),
            "migration_max_bytes": (8 * 1024 * 1024, 256 * 1024 * 1024),
            "migration_per_target_chunks": (1, self.migration_max_chunks),
            "migration_per_target_bytes": (8 * 1024 * 1024, self.migration_max_bytes),
            "migration_max_targets": (1, 65536),
            "migration_max_pending_deletes": (1, 1024),
            "migration_max_delete_bytes": (4 * 1024 * 1024, 256 * 1024 * 1024),
        }
        for name, (minimum, maximum) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        if self.migration_enabled and self.vip_domain and not self.jmenv_domain:
            raise ValueError("migration VIP subscription requires jmenv_domain")


def runtime_config(config, *, server=False, container_bytes=0):
    biz = config.server_biz if server else "navi_sched.cache.client"
    subscriptions = {"local": []}
    if config.vip_domain and (not server or config.migration_enabled):
        subscriptions["vip"] = {
            "jmenv_dom": config.jmenv_domain,
            "services": [config.vip_domain],
            "service_key": getattr(config, "service_key", ""),
            "grpc_port_diff": 0,
            "support_heartbeat": True,
            "query_full_api": True,
        }
    for node in getattr(config, "diagnostic_nodes", []):
        host, port = node
        subscriptions["local"].append({
            "biz_name": config.server_biz, "part_count": 1, "part_id": 0,
            "version": 0, "weight": 100, "ip": host, "grpc_port": port,
            "support_heartbeat": True,
        })
    resource_configs = []
    resources = []
    if server:
        resources.append("navi_sched.cache.store_r")
        resource_configs.append({
            "name": "navi_sched.cache.store_r",
            "config": {
                "container_bytes": container_bytes,
                "execution_reserve_bytes": config.execution_reserve_bytes,
                "ttl_us": config.ttl_seconds * 1000000,
                "migration_receive_chunks": config.migration_max_chunks,
                "migration_receive_bytes": config.migration_max_bytes,
            },
        })
    return json.dumps({
        "version": 0, "config_path": ".", "gig_smooth_interval_us": 0,
        "engine_config": {"disable_perf": True, "disable_symbol_table": True,
                          "builtin_task_queue": {"thread_num": 4,
                                                 "queue_size": config.queue_size if server else 1024,
                                                 "processing_size": config.processing_size if server else 1024}},
        "biz_config": {biz: {
            "part_count": 1, "part_ids": [0],
            "kernel_list": ["navi_sched.cache.stream_k", "navi_sched.cache.health_k"] if server else [
                "navi_sched.cache.channel_manager_k", "navi_sched.cache.channel_source_k",
                "navi_sched.cache.channel_sink_k", "navi_sched.cache.channel_dispatch_k"],
            "resource_list": resources,
            "resource_config": resource_configs,
        }},
        "resource_config": [{"name": "navi.buildin.gig_client",
                             "config": {"init_config": {"subscribe_config": subscriptions}}}],
    })
