import math
import os
import re
import sys
import time
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs

st = time.time()
from rtp_llm.ops import (
    ArpcConfig,
    CacheStoreConfig,
    ConcurrencyConfig,
    DashScGrpcConfig,
    EPLBConfig,
    FMHAConfig,
    GrammarConfig,
    GrpcConfig,
    HWKernelConfig,
    MiscellaneousConfig,
    MoeConfig,
    ParallelismConfig,
    PDSepConfig,
    PrefillCPConfig,
    ProfilingDebugLoggingConfig,
    RoleType,
    RuntimeConfig,
    SpeculativeExecutionConfig,
    VitSeparation,
)

consume_s = time.time() - st
print(f"import rtp_llm.ops took {consume_s:.2f}s")

DEFAULT_START_PORT = 8088
COORDINATOR_INFO_PORT_NUM = 11
MIN_WORKER_INFO_PORT_NUM = 9
WORKER_INFO_PORT_NUM = MIN_WORKER_INFO_PORT_NUM
DASH_SC_GRPC_SERVER_PORT_OFFSET = 8


class ServerConfig:
    """Port layout: base = start_port + rank_id * worker_info_port_num."""

    def __init__(self):
        self.prefill_stall_thresholds: str = ""
        self.prefill_core_dir: str = "/tmp/rtp_llm_prefill_cores"
        self.grpc_keepalive_time_ms: int = 10000
        self.grpc_keepalive_timeout_ms: int = 5000
        self.prefill_core_timeout_s: float = 10.0
        self.prefill_gpu_core: bool = False
        self.frontend_metrics_enable = False
        self.frontend_server_count = 4
        self.vit_server_count = 1
        self.start_port = DEFAULT_START_PORT
        self.timeout_keep_alive = 5
        self.frontend_server_id = 0
        self.vit_server_id = 0
        self.rank_id = 0
        self.ip: str = ""
        self.worker_info_port_num: int = MIN_WORKER_INFO_PORT_NUM
        self.shutdown_timeout: int = 600  # graceful drain budget (seconds)
        self.startup_health_check_timeout: int = (
            3600  # startup readiness bound (seconds)
        )
        self.monitor_interval: int = 1  # Monitor interval in seconds
        # Restart a dead backend subtree in place up to this many times; -1 uses the
        # resident_weights_mode default (prod: 3, others: 0) and 0 disables.
        self.engine_restart_limit: int = -1
        # With restart on, a multi-machine row stops when a machine's heartbeat or the
        # row coordinator has not answered for this long.
        self.engine_restart_heartbeat_timeout_s: float = 30.0
        self.frontend_pre_stop_drain_seconds: float = 120.0
        self.dash_sc_grpc_pre_stop_drain_seconds: float = 120.0
        self.pre_stop_drain_headroom_seconds: float = -1.0
        self.pre_stop_drain_signal: bool = True
        self.backend_post_frontend_drain_seconds: float = -1.0
        self.enable_torch_allocator_dump: bool = False
        self.torch_allocator_dump_auth_token: str = ""
        self.torch_allocator_dump_auth_header: str = "X-RTP-LLM-Allocator-Dump-Token"
        self.torch_allocator_dump_cooldown_seconds: float = 60.0

    def validate_allocator_dump_config(self) -> None:
        cooldown = self.torch_allocator_dump_cooldown_seconds
        if not math.isfinite(cooldown) or cooldown < 0:
            raise ValueError(
                "torch_allocator_dump_cooldown_seconds must be finite and non-negative"
            )
        if not self.enable_torch_allocator_dump:
            return
        if not self.torch_allocator_dump_auth_token:
            raise ValueError(
                "torch_allocator_dump_auth_token is required when allocator dumps are enabled"
            )
        if not re.fullmatch(
            r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+",
            self.torch_allocator_dump_auth_header,
        ):
            raise ValueError(
                "torch_allocator_dump_auth_header is not a valid HTTP header name"
            )

    def _server_base(self) -> int:
        return self.start_port + self.rank_id * self.worker_info_port_num

    @property
    def server_port(self) -> int:
        """Port for main server (base + 0). Equals start_port + rank_id * worker_info_port_num."""
        return self._server_base() + 0

    @property
    def rpc_server_port(self) -> int:
        return self._server_base() + 1

    @property
    def cache_store_listen_port(self) -> int:
        return self._server_base() + 2

    @property
    def cache_store_rdma_listen_port(self) -> int:
        return self._server_base() + 4

    @property
    def embedding_rpc_server_port(self) -> int:
        return self._server_base() + 7

    @property
    def dash_sc_grpc_server_port(self) -> int:
        """DashSc gRPC listen port (ModelStreamInfer, wire: predict_v2.proto)."""
        return self._server_base() + DASH_SC_GRPC_SERVER_PORT_OFFSET

    def set_local_rank(self, local_rank: int):
        """Update rank_id in place; server_port-related properties reflect new values."""
        self.rank_id = local_rank

    def validate_port_layout(self, *, dash_sc_enabled: bool) -> None:
        if dash_sc_enabled and self.worker_info_port_num < MIN_WORKER_INFO_PORT_NUM:
            raise ValueError(
                "worker_info_port_num must be at least "
                f"{MIN_WORKER_INFO_PORT_NUM} when DashSc gRPC is enabled; "
                f"got {self.worker_info_port_num}. DashSc uses port offset "
                f"{DASH_SC_GRPC_SERVER_PORT_OFFSET}, which overlaps the next "
                "rank's port block with a smaller stride."
            )

    # update_from_args 方法已不再需要
    # 配置绑定现在通过声明式 bind_to 参数在 add_argument 时自动处理

    def to_string(self):
        return (
            f"frontend_server_count: {self.frontend_server_count}\n"
            f"vit_server_count: {self.vit_server_count}\n"
            f"start_port: {self.start_port}\n"
            f"timeout_keep_alive: {self.timeout_keep_alive}\n"
            f"frontend_server_id: {self.frontend_server_id}\n"
            f"vit_server_id: {self.vit_server_id}\n"
            f"rank_id: {self.rank_id}\n"
            f"worker_info_port_num: {self.worker_info_port_num}\n"
            f"shutdown_timeout: {self.shutdown_timeout}\n"
            f"monitor_interval: {self.monitor_interval}\n"
            f"engine_restart_limit: {self.engine_restart_limit}\n"
            f"engine_restart_heartbeat_timeout_s: {self.engine_restart_heartbeat_timeout_s}\n"
            f"frontend_pre_stop_drain_seconds: {self.frontend_pre_stop_drain_seconds}\n"
            f"dash_sc_grpc_pre_stop_drain_seconds: {self.dash_sc_grpc_pre_stop_drain_seconds}\n"
            f"pre_stop_drain_headroom_seconds: {self.pre_stop_drain_headroom_seconds}\n"
            f"pre_stop_drain_signal: {self.pre_stop_drain_signal}\n"
            f"backend_post_frontend_drain_seconds: {self.backend_post_frontend_drain_seconds}\n"
            f"enable_torch_allocator_dump: {self.enable_torch_allocator_dump}\n"
            f"torch_allocator_dump_auth_configured: {bool(self.torch_allocator_dump_auth_token)}\n"
            f"torch_allocator_dump_auth_header: {self.torch_allocator_dump_auth_header}\n"
            f"torch_allocator_dump_cooldown_seconds: {self.torch_allocator_dump_cooldown_seconds}\n"
            f"server_port: {self.server_port}\n"
            f"rpc_server_port: {self.rpc_server_port}\n"
            f"cache_store_listen_port: {self.cache_store_listen_port}\n"
            f"cache_store_rdma_listen_port: {self.cache_store_rdma_listen_port}\n"
            f"embedding_rpc_server_port: {self.embedding_rpc_server_port}\n"
            f"dash_sc_grpc_server_port: {self.dash_sc_grpc_server_port}"
        )


class PyMiscellaneousConfig:
    """Python wrapper for C++ MiscellaneousConfig with additional Python-only fields."""

    def __init__(self):
        self.misc_config = MiscellaneousConfig()
        # Additional Python-only fields
        self.disable_access_log: bool = False
        self.oss_endpoint: str = ""
        self.openai_api_key: str = "EMPTY"
        self.dashscope_api_key: str = "EMPTY"
        self.dashscope_http_url: Optional[str] = None
        self.dashscope_websocket_url: Optional[str] = None

    def to_string(self):
        return (
            self.misc_config.to_string() + "\n"
            f"disable_access_log: {self.disable_access_log}\n"
            f"oss_endpoint: {self.oss_endpoint}\n"
            f"openai_api_key: {self.openai_api_key}\n"
            f"dashscope_api_key: {self.dashscope_api_key}\n"
            f"dashscope_http_url: {self.dashscope_http_url}\n"
            f"dashscope_websocket_url: {self.dashscope_websocket_url}"
        )


class LoraConfig:
    def __init__(self):
        self.lora_info: str = "{}"
        self.merge_lora: bool = True

    def to_string(self):
        return f"lora_info: {self.lora_info}\n" f"merge_lora: {self.merge_lora}\n"


def _resolve_resident_timer(
    name: str, value: Optional[float], mode_default: float
) -> float:
    if value is None:
        return mode_default
    if value == -1:
        return -1.0
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be > 0 or -1 (disabled), got {value}")
    return float(value)


def resolve_engine_restart_limit(py_env_configs: "PyEnvConfigs") -> int:
    """Resolve ENGINE_RESTART_LIMIT: -1 defaults to 3 in prod mode and 0 otherwise."""
    limit = py_env_configs.server_config.engine_restart_limit
    if limit == -1:
        return (
            3
            if py_env_configs.load_config.resident_weights_config.mode == "prod"
            else 0
        )
    if limit < -1:
        raise ValueError(
            f"engine_restart_limit must be >= 0 or -1 (mode default), got {limit}"
        )
    return limit


@dataclass(slots=True)
class ResidentWeightsConfig:
    """Whether the loaded and transformed weights stay resident in the local store process.

    ``mode`` is ``none`` (off), ``dev`` (the store outlives every exit until the user stops
    it) or ``prod`` (start_server owns an instance store and stops it on a clean exit).
    One model role of one engine: the target and its draft each get their own record, so they
    carry the same switches under a different ``role``.
    """

    mode: str = "none"
    verify: bool = False
    role: str = "target"
    # Idle timers of the store this start launches, in seconds; None uses the mode's default
    # (dev: move to host memory after 600 s, drop after 3600 s; prod: both -1), -1 disables.
    offload_after_s: Optional[float] = None
    idle_ttl_s: Optional[float] = None
    # Minimum host memory kept available after an idle offload: max(total * ratio, min_gb GiB).
    offload_host_reserve_ratio: float = 0.2
    offload_host_reserve_min_gb: float = 0.0

    @property
    def enable(self) -> bool:
        return self.mode != "none"

    def store_timers(self) -> Tuple[float, float]:
        """(offload_after_s, idle_ttl_s) with the mode defaults filled in (-1: disabled)."""
        dev = self.mode == "dev"
        offload = _resolve_resident_timer(
            "resident_weights_offload_after_s",
            self.offload_after_s,
            600.0 if dev else -1.0,
        )
        ttl = _resolve_resident_timer(
            "resident_weights_idle_ttl_s",
            self.idle_ttl_s,
            3600.0 if dev else -1.0,
        )
        return offload, ttl

    def store_host_reserve(self) -> Tuple[float, float]:
        """(ratio, min_gb) host memory reserve for idle offload."""
        ratio = self.offload_host_reserve_ratio
        min_gb = self.offload_host_reserve_min_gb
        if not math.isfinite(ratio) or not (0.0 <= ratio < 1.0):
            raise ValueError(
                f"resident_weights_offload_host_reserve_ratio must be in [0, 1), got {ratio}"
            )
        if not math.isfinite(min_gb) or not (0.0 <= min_gb <= 1e9):
            raise ValueError(
                f"resident_weights_offload_host_reserve_min_gb must be in [0, 1e9], got {min_gb}"
            )
        return float(ratio), float(min_gb)

    def with_role(self, role: str) -> "ResidentWeightsConfig":
        return replace(self, role=role)

    def to_string(self):
        offload, ttl = self.store_timers()
        ratio, min_gb = self.store_host_reserve()
        return (
            f"mode: {self.mode}\n"
            f"verify: {self.verify}\n"
            f"role: {self.role}\n"
            f"offload_after_s: {offload:g}\n"
            f"idle_ttl_s: {ttl:g}\n"
            f"offload_host_reserve_ratio: {ratio:g}\n"
            f"offload_host_reserve_min_gb: {min_gb:g}"
        )


class LoadConfig:
    def __init__(self):
        self.fastsafetensors_config_json: Optional[str] = None
        self.fastsafetensors_config: Optional[str] = None
        self.load_method: str = "auto"
        self.force_cpu_load_weights: bool = False
        self.loader_recycle_handles: bool = True
        self.moe_pure_tp_preshard: bool = False
        self.loader_drop_page_cache: bool = True
        self.loader_drop_page_cache_threshold_mb: int = 2048
        self.resident_weights_config: ResidentWeightsConfig = ResidentWeightsConfig()

    def to_string(self):
        return (
            f"load_method: {self.load_method}\n"
            f"force_cpu_load_weights: {self.force_cpu_load_weights}\n"
            f"loader_recycle_handles: {self.loader_recycle_handles}\n"
            f"moe_pure_tp_preshard: {self.moe_pure_tp_preshard}\n"
            f"loader_drop_page_cache: {self.loader_drop_page_cache}\n"
            f"loader_drop_page_cache_threshold_mb: "
            f"{self.loader_drop_page_cache_threshold_mb}\n"
            f"resident_weights_mode: {self.resident_weights_config.mode}\n"
            f"resident_weights_verify: {self.resident_weights_config.verify}\n"
            f"resident_weights_role: {self.resident_weights_config.role}"
        )


class RenderConfig:
    def __init__(self):
        self.model_template_type: Optional[str] = None
        self.default_chat_template_key: str = "default"
        self.default_tool_use_template_key: str = "tool_use"
        self.llava_chat_template: str = ""

    def to_string(self):
        return (
            f"model_template_type: {self.model_template_type}\n"
            f"default_chat_template_key: {self.default_chat_template_key}\n"
            f"default_tool_use_template_key: {self.default_tool_use_template_key}\n"
            f"llava_chat_template: {self.llava_chat_template}"
        )


class DistributeConfig:
    """Remote port layout: base_remote = remote_server_port + rank_id * worker_info_port_num."""

    def __init__(self):
        self.fake_gang_env: bool = False
        self.gang_annocation_path: str = "/etc/podinfo/annotations"
        self.gang_config_string: Optional[str] = None
        self.zone_name: str = ""
        self.distribute_config_file: str = ""
        self.dist_comm_timeout: Optional[int] = None
        self.gang_sleep_time: int = 10
        self.gang_timeout_min: int = 30
        self.json_gang_parts: Optional[str] = None
        self.leader_address: Optional[str] = None
        self.remote_server_port: int = 0
        self.rank_id: int = 0
        self.worker_info_port_num: int = MIN_WORKER_INFO_PORT_NUM

    def _remote_base(self) -> int:
        return self.remote_server_port + self.rank_id * self.worker_info_port_num

    @property
    def remote_rpc_server_port(self) -> int:
        return self._remote_base() + 1

    @property
    def cache_store_connect_port(self) -> int:
        return self._remote_base() + 2

    @property
    def cache_store_rdma_connect_port(self) -> int:
        return self._remote_base() + 4

    def set_local_rank(self, local_rank: int):
        """Update rank_id in place; remote_server_port-related properties reflect new values."""
        self.rank_id = local_rank

    def to_string(self):
        return (
            f"fake_gang_env: {self.fake_gang_env}\n"
            f"gang_annocation_path: {self.gang_annocation_path}\n"
            f"gang_config_string: {self.gang_config_string}\n"
            f"zone_name: {self.zone_name}\n"
            f"distribute_config_file: {self.distribute_config_file}\n"
            f"dist_comm_timeout: {self.dist_comm_timeout}\n"
            f"gang_sleep_time: {self.gang_sleep_time}\n"
            f"gang_timeout_min: {self.gang_timeout_min}\n"
            f"json_gang_parts: {self.json_gang_parts}\n"
            f"lead_address: {self.leader_address}\n"
            f"remote_server_port: {self.remote_server_port}\n"
            f"rank_id: {self.rank_id}\n"
            f"worker_info_port_num: {self.worker_info_port_num}\n"
            f"remote_rpc_server_port: {self.remote_rpc_server_port}\n"
            f"cache_store_connect_port: {self.cache_store_connect_port}\n"
            f"cache_store_rdma_connect_port: {self.cache_store_rdma_connect_port}\n"
        )


# Keep these transport defaults aligned with cpp/config/ConfigModules.h::MMTransportConfig.
MM_TRANSPORT_MODE_GRPC = "grpc"
MM_TRANSPORT_MODE_RDMA = "rdma"
MM_TRANSPORT_MODES = (MM_TRANSPORT_MODE_GRPC, MM_TRANSPORT_MODE_RDMA)
DEFAULT_MM_TIMEOUT_MS = 120000


class MMRdmaConfig:
    def __init__(self):
        self.bind_ip: str = ""
        self.port: int = 0
        self.connect_timeout_ms: int = 250
        self.read_timeout_ms: int = 3000
        self.qp_count: int = 8
        self.read_provider_count: int = 4
        self.slot_gc_timeout_ms: int = 60 * 1000
        self.max_slot_bytes: int = 1024 * 1024 * 1024
        self.max_receipt_bytes: int = 16 * 1024 * 1024 * 1024


class MMControlConfig:
    def __init__(self):
        self.release_timeout_ms: int = 1000


class MMTransportConfig:
    def __init__(self):
        self.mode: str = MM_TRANSPORT_MODE_GRPC
        self.allow_inline_clients: bool = False
        self.control = MMControlConfig()
        self.rdma = MMRdmaConfig()


class VitConfig:
    # Single source of truth for the multimodal embedding timeout default,
    # shared by the --mm_timeout_ms / MM_TIMEOUT_MS server arg and the
    # MMScheduler fallback so the three never drift.
    DEFAULT_MM_TIMEOUT_MS: int = DEFAULT_MM_TIMEOUT_MS
    DEFAULT_MM_DOWNLOAD_CHUNK_BYTES: int = 1024 * 1024
    DEFAULT_MM_IMAGE_MAX_FILE_SIZE_KB: int = 100 * 1024
    DEFAULT_MM_VIDEO_MAX_FILE_SIZE_KB: int = 2 * 1024 * 1024
    # Per-process byte budgets. Hashes live on CPU, independently of the
    # tensor-bearing embedding cache. Zero disables the respective cache.
    DEFAULT_MM_CACHE_GPU_MAX_BYTES: int = 2 * 1024 * 1024 * 1024
    DEFAULT_MM_CACHE_CPU_MAX_BYTES: int = 2 * 1024 * 1024 * 1024
    DEFAULT_MM_HASH_KEY_CACHE_MAX_BYTES: int = 256 * 1024 * 1024

    def __init__(self):
        self.vit_separation: VitSeparation = VitSeparation.VIT_SEPARATION_LOCAL
        self.vit_trt: int = 0
        self.trt_cache_enabled: int = 0
        self.trt_cache_path: Optional[str] = None
        self.download_headers: str = ""
        # Keep the legacy native downloader opt-out as the default. The
        # server parser can override it with the current env name or CLI.
        self.enable_oss_internal_endpoint_rewrite: bool = (
            os.getenv("ENABLE_OSS_INTERNAL_REWRITE") != "0"
        )
        self.oss_internal_region_allowlist: Optional[list[str]] = None
        self.mm_image_max_file_size_kb: int = (
            VitConfig.DEFAULT_MM_IMAGE_MAX_FILE_SIZE_KB
        )
        self.mm_video_max_file_size_kb: int = (
            VitConfig.DEFAULT_MM_VIDEO_MAX_FILE_SIZE_KB
        )
        self.mm_cache_item_num: int = 10
        self.mm_cache_gpu_max_bytes: int = VitConfig.DEFAULT_MM_CACHE_GPU_MAX_BYTES
        self.mm_cache_cpu_max_bytes: int = VitConfig.DEFAULT_MM_CACHE_CPU_MAX_BYTES
        self.mm_hash_key_cache_max_bytes: int = (
            VitConfig.DEFAULT_MM_HASH_KEY_CACHE_MAX_BYTES
        )
        # Publish cache insertions on a background thread so a slow pool
        # eviction/copy never blocks the request that produced the embedding.
        self.mm_cache_async_publish: bool = True
        self.mm_remote_cache_enable: bool = False
        self.mm_remote_cache_write_policy: str = "on_encode"
        # None retains legacy env compatibility when JSON omits these switches.
        self.mm_remote_cache_gdr_enable: Optional[bool] = None
        self.mm_remote_cache_gdr_num: int = 1
        self.mm_remote_cache_gdr_arena_bytes: Optional[int] = None
        self.mm_remote_cache_gdr_min_block_bytes: Optional[int] = None
        self.mm_remote_cache_metadata_workers: int = 32
        self.mm_remote_cache_read_transfer_workers: Optional[int] = None
        self.mm_remote_cache_write_transfer_workers: Optional[int] = None
        self.mm_remote_cache_audit: Optional[bool] = None
        self.mm_remote_cache_namespace: str = ""
        self.mm_remote_cache_write_timeout_ms: int = 1000
        self.mm_remote_cache_max_object_bytes: int = 256 * 1024**2
        self.mm_remote_cache_max_inflight_bytes: int = 1024**3
        self.mm_remote_cache_max_pending: int = 128
        self.mm_remote_cache_read_timeout_ms: int = 200
        self.mm_remote_cache_quarantine_ttl_seconds: int = 300
        self.url_cache_item_num: int = 100
        self.use_igraph_cache: bool = True
        self.igraph_search_dom: str = "com.taobao.search.igraph.common"
        self.igraph_vipserver: int = 0
        self.igraph_table_name: str = ""
        self.default_key: Optional[str] = None
        self.mm_preprocess_max_workers: int = 4
        self.vit_concurrency: int = 64
        self.vit_max_queue_size: int = 64
        self.vit_source_download_concurrency: int = 0
        self.mm_download_range_config = {
            "enable": False,
            "chunk_size_bytes": self.DEFAULT_MM_DOWNLOAD_CHUNK_BYTES,
        }
        self.biencoder_preprocess: bool = False
        self.extra_input_in_mm_embedding = ""
        self.mm_timeout_ms: int = VitConfig.DEFAULT_MM_TIMEOUT_MS
        self.extra_data_path: str = ""
        self.local_extra_data_path: str = ""
        self.disable_access_log: bool = False
        self.use_local_preprocess: bool = False
        self.vit_proxy_load_balance_strategy: str = "round_robin"
        self.vit_proxy_min_healthy_workers: int = 0
        self.output_transport = MMTransportConfig()
        # One public batch limit: >1 caps both collected chunks and media.
        # ==1 preserves the legacy serial, whole-request execution policy.
        # Model-specific patch/workspace budgets may lower the effective batch.
        self.gpu_batch_wait_ms: int = 10
        self.gpu_max_batch_size: int = 1
        self.gpu_low_load_batch_size: int = 0
        # Bounded one-batch collect/upload lookahead; never a second forward lane.
        self.gpu_prefetch_batches: int = 1
        # Model-aware workspace admission, independent of image count. Zero
        # resolves once after weight loading from free device memory, retaining
        # graph/prefetch/cache space and headroom; it never means unlimited.
        self.gpu_batch_max_bytes: int = 0
        self.gpu_graph_cache_max_entries: int = 4
        self.gpu_graph_cache_max_bytes: int = 0  # automatic; entries=0 disables

    def async_compute_executor_args(self) -> Dict[str, int]:
        """Resolve the existing async admission policy in one place."""
        return {
            "max_workers": max(1, int(self.vit_concurrency)),
            "max_queue_size": max(0, int(self.vit_max_queue_size)),
        }

    def embedding_queue_capacity(self) -> int:
        """Bound ready GPU work by the same total async admission budget.

        Active async tasks can all wait for GPU execution, so the ready queue
        needs workers + waiting slots, not just the extra waiting slots.
        Sync callers bypass async admission but still use this bounded queue.
        This is a derived per-stage capacity, not a shared global semaphore.
        """
        limits = self.async_compute_executor_args()
        return limits["max_workers"] + limits["max_queue_size"]

    def embedding_scheduler_args(self) -> Dict[str, int]:
        """Resolve MMScheduler limits for serial, fixed and adaptive batching.

        gpu_max_batch_size > 1 -> cross-request GPU batching with the gpu_* limits;
        the same limit caps chunks and media. Models with work estimates may
        split a request across bounded forwards; other models keep the whole-request
        image cap. gpu_batch_wait_ms is the collect window.
        gpu_max_batch_size == 1 -> serial: one request per forward, no wait window
        (effective batch_wait_ms forced to 0 regardless of the configured value),
        and no image cap (sys.maxsize) — matches the old serial path, which never
        bounded a single request's image count.
        max_queue_size bounds the waiting queue in both modes.
        """
        if self.gpu_max_batch_size <= 0:
            raise ValueError(
                f"gpu_max_batch_size must be > 0, got {self.gpu_max_batch_size}"
            )
        if not 0 <= self.gpu_low_load_batch_size < self.gpu_max_batch_size:
            raise ValueError(
                "gpu_low_load_batch_size must be >= 0 and < gpu_max_batch_size"
            )
        for name in (
            "gpu_batch_max_bytes",
            "gpu_graph_cache_max_entries",
            "gpu_graph_cache_max_bytes",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.gpu_batch_wait_ms < 0:
            raise ValueError(
                f"gpu_batch_wait_ms must be >= 0, got {self.gpu_batch_wait_ms}"
            )
        if self.gpu_prefetch_batches not in (0, 1):
            raise ValueError("gpu_prefetch_batches must be 0 or 1")

        is_serial = self.gpu_max_batch_size == 1
        result = {
            # Serial ignores the collect window: a single-request forward never
            # waits, so the configured gpu_batch_wait_ms has no effect.
            "batch_wait_ms": 0 if is_serial else self.gpu_batch_wait_ms,
            "max_batch_size": self.gpu_max_batch_size,
            "max_batch_images": (sys.maxsize if is_serial else self.gpu_max_batch_size),
            "max_queue_size": self.embedding_queue_capacity(),
        }
        if self.gpu_prefetch_batches:
            result["prefetch_batches"] = self.gpu_prefetch_batches
        if self.gpu_low_load_batch_size:
            result["low_load_batch_size"] = self.gpu_low_load_batch_size
        return result

    def to_string(self):
        transport = self.output_transport
        control = transport.control
        rdma = transport.rdma
        return (
            f"gpu_prefetch_batches: {self.gpu_prefetch_batches}\n"
            f"gpu_batch_max_bytes: {self.gpu_batch_max_bytes}\n"
            f"gpu_graph_cache_max_entries: {self.gpu_graph_cache_max_entries}\n"
            f"gpu_graph_cache_max_bytes: {self.gpu_graph_cache_max_bytes}\n"
            f"vit_separation: {self.vit_separation}\n"
            f"vit_trt: {self.vit_trt}\n"
            f"trt_cache_enabled: {self.trt_cache_enabled}\n"
            f"trt_cache_path: {self.trt_cache_path}\n"
            f"download_headers: {self.download_headers}\n"
            "enable_oss_internal_endpoint_rewrite: "
            f"{self.enable_oss_internal_endpoint_rewrite}\n"
            f"oss_internal_region_allowlist: {self.oss_internal_region_allowlist}\n"
            f"mm_image_max_file_size_kb: {self.mm_image_max_file_size_kb}\n"
            f"mm_video_max_file_size_kb: {self.mm_video_max_file_size_kb}\n"
            f"mm_cache_item_num: {self.mm_cache_item_num}\n"
            f"mm_cache_gpu_max_bytes: {self.mm_cache_gpu_max_bytes}\n"
            f"mm_cache_cpu_max_bytes: {self.mm_cache_cpu_max_bytes}\n"
            f"mm_hash_key_cache_max_bytes: {self.mm_hash_key_cache_max_bytes}\n"
            f"mm_remote_cache_enable: {self.mm_remote_cache_enable}\n"
            f"mm_remote_cache_write_policy: {self.mm_remote_cache_write_policy}\n"
            f"mm_remote_cache_namespace: {self.mm_remote_cache_namespace}\n"
            f"mm_remote_cache_write_timeout_ms: {self.mm_remote_cache_write_timeout_ms}\n"
            f"mm_remote_cache_max_object_bytes: {self.mm_remote_cache_max_object_bytes}\n"
            f"mm_remote_cache_max_inflight_bytes: {self.mm_remote_cache_max_inflight_bytes}\n"
            f"mm_remote_cache_gdr_num: {self.mm_remote_cache_gdr_num}\n"
            f"mm_remote_cache_gdr_arena_bytes: {self.mm_remote_cache_gdr_arena_bytes}\n"
            f"mm_remote_cache_gdr_min_block_bytes: {self.mm_remote_cache_gdr_min_block_bytes}\n"
            f"mm_remote_cache_metadata_workers: {self.mm_remote_cache_metadata_workers}\n"
            f"mm_remote_cache_read_transfer_workers: {self.mm_remote_cache_read_transfer_workers}\n"
            f"mm_remote_cache_write_transfer_workers: {self.mm_remote_cache_write_transfer_workers}\n"
            f"mm_remote_cache_max_pending: {self.mm_remote_cache_max_pending}\n"
            f"mm_remote_cache_read_timeout_ms: {self.mm_remote_cache_read_timeout_ms}\n"
            f"mm_remote_cache_quarantine_ttl_seconds: {self.mm_remote_cache_quarantine_ttl_seconds}\n"
            f"url_cache_item_num: {self.url_cache_item_num}\n"
            f"use_igraph_cache: {self.use_igraph_cache}\n"
            f"igraph_search_dom: {self.igraph_search_dom}\n"
            f"igraph_vipserver: {self.igraph_vipserver}\n"
            f"igraph_table_name: {self.igraph_table_name}\n"
            f"igraph_default_key: {self.default_key}\n"
            f"mm_preprocess_max_workers: {self.mm_preprocess_max_workers}\n"
            f"vit_concurrency: {self.vit_concurrency}\n"
            f"vit_max_queue_size: {self.vit_max_queue_size}\n"
            f"vit_source_download_concurrency: {self.vit_source_download_concurrency}\n"
            f"mm_download_range_config: {self.mm_download_range_config}\n"
            f"biencoder_preprocess: {self.biencoder_preprocess}\n"
            f"extra_input_in_mm_embedding: {self.extra_input_in_mm_embedding}\n"
            f"mm_timeout_ms: {self.mm_timeout_ms}\n"
            f"extra_data_path: {self.extra_data_path}\n"
            f"local_extra_data_path: {self.local_extra_data_path}\n"
            f"disable_access_log: {self.disable_access_log}\n"
            f"use_local_preprocess: {self.use_local_preprocess}\n"
            f"vit_proxy_load_balance_strategy: {self.vit_proxy_load_balance_strategy}\n"
            f"vit_proxy_min_healthy_workers: {self.vit_proxy_min_healthy_workers}\n"
            f"mm_transport_mode: {transport.mode}\n"
            f"mm_rdma_bind_ip: {rdma.bind_ip}\n"
            f"mm_rdma_port: {rdma.port}\n"
            f"mm_rdma_connect_timeout_ms: {rdma.connect_timeout_ms}\n"
            f"mm_rdma_read_timeout_ms: {rdma.read_timeout_ms}\n"
            f"mm_rdma_qp_count: {rdma.qp_count}\n"
            f"mm_rdma_read_provider_count: {rdma.read_provider_count}\n"
            f"mm_rdma_release_timeout_ms: {control.release_timeout_ms}\n"
            f"mm_rdma_slot_gc_timeout_ms: {rdma.slot_gc_timeout_ms}\n"
            f"mm_rdma_max_slot_bytes: {rdma.max_slot_bytes}\n"
            f"mm_rdma_max_receipt_bytes: {rdma.max_receipt_bytes}\n"
            f"gpu_batch_wait_ms: {self.gpu_batch_wait_ms}\n"
            f"gpu_max_batch_size: {self.gpu_max_batch_size}\n"
            f"gpu_low_load_batch_size: {self.gpu_low_load_batch_size}"
        )


class GenerateEnvConfig:
    def __init__(self):
        self.think_end_tag: str = "</think>\n\n"
        self.think_end_token_id: int = -1
        self.max_thinking_tokens: Optional[int] = None
        self.think_mode: str = "disabled"
        self.force_stop_words: bool = False
        self.stop_words_list: Optional[str] = None
        self.stop_words_str: Optional[str] = None
        self.think_start_tag: str = "<think>\n"
        self.think_terminate_token_id: int = 1
        self.generation_config_path: Optional[str] = None

    def to_string(self):
        return (
            f"think_end_tag: {self.think_end_tag}\n"
            f"think_end_token_id: {self.think_end_token_id}\n"
            f"max_thinking_tokens: {self.max_thinking_tokens}\n"
            f"think_mode: {self.think_mode}\n"
            f"force_stop_words: {self.force_stop_words}\n"
            f"stop_words_list: {self.stop_words_list}\n"
            f"stop_words_str: {self.stop_words_str}\n"
            f"think_start_tag: {self.think_start_tag}\n"
            f"think_terminate_token_id: {self.think_terminate_token_id}\n"
            f"generation_config_path: {self.generation_config_path}"
        )


class RepetitionDetectionConfig:
    def __init__(self):
        self.output_repetition_monitor: bool = True
        self.output_repetition_min_repeats: int = 3
        self.output_repetition_min_dup_tokens: int = 32
        self.output_repetition_max_period: int = 512
        self.noncontig_repeat_min_span_tokens: int = 32
        self.noncontig_repeat_min_occurrences: int = 3
        self.noncontig_repeat_max_span_tokens: int = 256
        self.tool_call_loop_monitor: bool = True
        self.tool_call_loop_threshold: int = 5
        self.tool_call_loop_max_span_tokens: int = 16384
        self.tool_call_loop_begin_marker: str = ""
        self.tool_call_loop_end_marker: str = ""

    def to_string(self):
        return (
            f"output_repetition_monitor: {self.output_repetition_monitor}\n"
            f"output_repetition_min_repeats: {self.output_repetition_min_repeats}\n"
            f"output_repetition_min_dup_tokens: {self.output_repetition_min_dup_tokens}\n"
            f"output_repetition_max_period: {self.output_repetition_max_period}\n"
            f"noncontig_repeat_min_span_tokens: {self.noncontig_repeat_min_span_tokens}\n"
            f"noncontig_repeat_min_occurrences: {self.noncontig_repeat_min_occurrences}\n"
            f"noncontig_repeat_max_span_tokens: {self.noncontig_repeat_max_span_tokens}\n"
            f"tool_call_loop_monitor: {self.tool_call_loop_monitor}\n"
            f"tool_call_loop_threshold: {self.tool_call_loop_threshold}\n"
            f"tool_call_loop_max_span_tokens: {self.tool_call_loop_max_span_tokens}\n"
            f"tool_call_loop_begin_marker: {self.tool_call_loop_begin_marker}\n"
            f"tool_call_loop_end_marker: {self.tool_call_loop_end_marker}"
        )


class QuantizationConfig:
    def __init__(self):
        self.int8_mode: int = 0
        self.quantization: str = ""
        self.w8a8_quant_chunk_rows: int = 1024

    def to_string(self):
        return (
            f"int8_mode: {self.int8_mode}\n"
            f"quantization: {self.quantization}\n"
            f"w8a8_quant_chunk_rows: {self.w8a8_quant_chunk_rows}"
        )

    def get_quantization(self):
        """Get quantization string with compatibility logic.

        Returns quantization from self.quantization, or "INT8" if int8_mode == 1
        or weight_type is INT8 (from environment variable).
        """
        if self.quantization:
            if self.quantization.upper() == "W8A8_INT8_PER_CHANNEL":
                weight_type = os.environ.get("WEIGHT_TYPE", "").upper()
                if self.int8_mode == 1 or weight_type == "INT8":
                    conflict = (
                        "INT8_MODE=1" if self.int8_mode == 1 else "WEIGHT_TYPE=INT8"
                    )
                    raise ValueError(
                        "QUANTIZATION=W8A8_INT8_PER_CHANNEL conflicts with "
                        f"{conflict}; clear the legacy INT8 setting before "
                        "requesting online W8A8 quantization"
                    )
            return self.quantization
        if self.int8_mode == 1:
            return "INT8"
        # Check weight_type from environment variable (compatibility logic)
        weight_type = os.environ.get("WEIGHT_TYPE", "").upper()
        if weight_type == "INT8":
            return "INT8"
        return ""


class EmbeddingConfig:
    def __init__(self):
        self.embedding_model: int = 0

    def to_string(self):
        return f"embedding_model: {self.embedding_model}"


class RoleConfig:
    def __init__(self):
        self._role_type: RoleType = RoleType.PDFUSION

    @property
    def role_type(self) -> RoleType:
        """Get role_type as RoleType enum."""
        return self._role_type

    @role_type.setter
    def role_type(self, value):
        """Set role_type, accepting either RoleType enum or string."""
        if isinstance(value, str):
            self._role_type = RoleConfig._trans_role_type(value)
        elif isinstance(value, RoleType):
            self._role_type = value
        else:
            raise TypeError(
                f"role_type must be RoleType enum or str, got {type(value)}"
            )

    def to_string(self):
        return f"role_type: {self._role_type.name}"

    @staticmethod
    def _trans_role_type(role_type: str) -> RoleType:
        role_type = role_type.upper()
        if role_type == "PDFUSION":
            return RoleType.PDFUSION
        elif role_type == "PREFILL":
            return RoleType.PREFILL
        elif role_type == "DECODE":
            return RoleType.DECODE
        elif role_type == "VIT":
            return RoleType.VIT
        elif role_type == "FRONTEND":
            return RoleType.FRONTEND
        else:
            return RoleType.PDFUSION


class MasterConfig:
    def __init__(self):
        self.master_queue_reject_threshold: int = 100000
        self.master_default_timeout_ms: int = 3600000
        self.master_max_connect_pool_size: int = 100000
        # Session total timeout in seconds. If < 0: auto (3600 when queue mode, 0.5 otherwise).
        self.master_session_timeout_s: float = -1

    def to_string(self):
        return (
            f"master_queue_reject_threshold: {self.master_queue_reject_threshold}\n"
            f"master_default_timeout_ms: {self.master_default_timeout_ms}\n"
            f"master_max_connect_pool_size: {self.master_max_connect_pool_size}\n"
            f"master_session_timeout_s: {self.master_session_timeout_s}"
        )


class JITConfig:
    def __init__(self):
        self.local_jit_dir: str = ""
        self.remote_jit_dir: str = ""
        self.jit_cache_setup_timeout_s: int = 180
        self.manage_jit_cache: bool = True

    def to_string(self):
        return (
            f"local_jit_dir: {self.local_jit_dir}\n"
            f"remote_jit_dir: {self.remote_jit_dir}\n"
            f"jit_cache_setup_timeout_s: {self.jit_cache_setup_timeout_s}\n"
            f"manage_jit_cache: {self.manage_jit_cache}"
        )


class KernelTuningConfig:
    """Kernel-tuning overlays and deterministic ROCm MoE switches.

    Python-only config: consumed by rtp_llm.models_py.kernel_tuning at server
    startup (registry.configure_kernel_tuning), deliberately outside the C++
    ConfigModules chain. Registered as paired CLI/env arguments, so the
    kernel-tuning helpers read the injected config for the whole process
    lifetime instead of the raw process environment.
    """

    def __init__(self):
        self.rocm_fp8_moe_deterministic_reduce: bool = False
        self.rocm_fp8_moe_deterministic_max_tokens: int = 128
        # os.pathsep-separated explicit AITER FMoE tuning config paths; empty
        # means RTP composes the AITER stock configs plus its own overlay.
        self.aiter_fmoe_config_paths: str = ""

    def to_string(self):
        return (
            f"rocm_fp8_moe_deterministic_reduce: {self.rocm_fp8_moe_deterministic_reduce}\n"
            f"rocm_fp8_moe_deterministic_max_tokens: {self.rocm_fp8_moe_deterministic_max_tokens}\n"
            f"aiter_fmoe_config_paths: {self.aiter_fmoe_config_paths}"
        )


class HotHookConfig:
    """RTP hot hook (debug injection runtime) configuration.

    Python-only config: the hot hook is a pure-Python debugging facility, so
    its switch deliberately avoids the C++ ConfigModules chain. A non-empty
    ``config_path`` IS the switch — no separate master flag. The JSON it
    points to carries both the hook spec and the loader-level sub-parameters
    (hook_file / dump_dir / allow_local_mutation).
    """

    def __init__(self):
        self.config_path: Optional[str] = None

    def to_string(self):
        return f"config_path: {self.config_path}"


class DeepEPConfig:
    """
    Configuration for DeepEP / MoriEP settings.
    Used to track whether user has explicitly set these values.
    If all are None, auto_configure_deepep will be called.
    Otherwise, these values will be copied to moe_config.
    """

    def __init__(self):
        self.use_deepep_moe: Optional[bool] = None
        self.use_deepep_internode: Optional[bool] = None
        self.use_deepep_low_latency: Optional[bool] = None
        self.use_mori_ep: Optional[bool] = None

    def to_string(self):
        return (
            f"use_deepep_moe: {self.use_deepep_moe}\n"
            f"use_deepep_internode: {self.use_deepep_internode}\n"
            f"use_deepep_low_latency: {self.use_deepep_low_latency}\n"
            f"use_mori_ep: {self.use_mori_ep}"
        )


@dataclass(slots=True)
class GrammarAdmissionConfig:
    """Dash-SC admission sandbox policy, separate from engine grammar settings."""

    queue_timeout_s: float = 30.0
    compile_timeout_s: float = 30.0
    sandbox_pool_size: int = 0
    sandbox_process_memory_limit_mb: int = 8192
    compiler_cache_bytes: int = 1024 * 1024 * 1024
    result_cache_max_entries: int = 2048

    def to_string(self):
        return (
            f"queue_timeout_s: {self.queue_timeout_s}\n"
            f"compile_timeout_s: {self.compile_timeout_s}\n"
            f"sandbox_pool_size: {self.sandbox_pool_size}\n"
            "sandbox_process_memory_limit_mb: "
            f"{self.sandbox_process_memory_limit_mb}\n"
            f"compiler_cache_bytes: {self.compiler_cache_bytes}\n"
            f"result_cache_max_entries: {self.result_cache_max_entries}"
        )


class PyEnvConfigs:
    def __init__(self):
        self.server_config: ServerConfig = ServerConfig()
        self.profiling_debug_logging_config: ProfilingDebugLoggingConfig = (
            ProfilingDebugLoggingConfig()
        )
        self.model_args: ModelArgs = ModelArgs()
        self.lora_config: LoraConfig = LoraConfig()
        self.load_config: LoadConfig = LoadConfig()
        self.render_config: RenderConfig = RenderConfig()
        self.distribute_config: DistributeConfig = DistributeConfig()
        self.vit_config: VitConfig = VitConfig()
        self.generate_env_config: GenerateEnvConfig = GenerateEnvConfig()
        self.repetition_detection_config: RepetitionDetectionConfig = (
            RepetitionDetectionConfig()
        )
        self.quantization_config: QuantizationConfig = QuantizationConfig()
        self.eplb_config: EPLBConfig = EPLBConfig()
        self.kv_cache_config: KVCacheConfig = KVCacheConfig()
        self.runtime_config: RuntimeConfig = RuntimeConfig()
        # EngineConfig has been merged into RuntimeConfig and ModelConfig
        # warm_up, warm_up_with_loss, and model_warm_up are in RuntimeConfig
        # max_seq_len is in ModelConfig
        self.embedding_config: EmbeddingConfig = EmbeddingConfig()
        self.role_config: RoleConfig = RoleConfig()
        self.pd_separation_config: PDSepConfig = PDSepConfig()
        self.parallelism_config: ParallelismConfig = ParallelismConfig()
        self.fmha_config = FMHAConfig()
        self.misc_config = PyMiscellaneousConfig()
        self.concurrency_config = ConcurrencyConfig()
        self.moe_config = MoeConfig()
        self.master_config: MasterConfig = MasterConfig()
        self.jit_config = JITConfig()
        self.hot_hook_config = HotHookConfig()
        self.kernel_tuning_config = KernelTuningConfig()
        self.py_hw_kernel_config: HWKernelConfig = HWKernelConfig()
        self.all_reduce_backend: str = "auto"
        self.all_reduce_large_prefill: Optional[bool] = None
        # Explicit --max_generate_batch_size override (tri-state: None = not
        # provided, so EngineConfig.create keeps deriving
        # max_generate_batch_size from concurrency_limit. A positive int = an
        # explicit scheduler-side decode running-batch cap: excess streams queue
        # in the scheduler instead of being rejected at the HTTP frontend the
        # way concurrency_limit does.)
        self.max_generate_batch_size_override: Optional[int] = None
        self.sp_config = SpeculativeExecutionConfig()
        self.cache_store_config = CacheStoreConfig()
        self.arpc_config = ArpcConfig()
        self.grpc_config = GrpcConfig()
        self.dash_sc_grpc_config = DashScGrpcConfig()
        self.grammar_config = GrammarConfig()
        self.grammar_admission_config = GrammarAdmissionConfig()
        self.deep_ep_config = DeepEPConfig()
        self.prefill_cp_config = PrefillCPConfig()

    def to_string(self):
        return (
            "[server_config]\n" + self.server_config.to_string() + "\n\n"
            "[profiling_debug_logging_config]\n"
            + self.profiling_debug_logging_config.to_string()
            + "\n\n"
            "[model_config]\n" + self.model_config.to_string() + "\n\n"
            "[sp_config]\n" + self.sp_config.to_string() + "\n\n"
            "[lora_config]\n" + self.lora_config.to_string() + "\n\n"
            "[load_config]\n" + self.load_config.to_string() + "\n\n"
            "[render_config]\n" + self.render_config.to_string() + "\n\n"
            "[distribute_config]\n" + self.distribute_config.to_string() + "\n\n"
            "[vit_config]\n" + self.vit_config.to_string() + "\n\n"
            "[generate_env_config]\n" + self.generate_env_config.to_string() + "\n\n"
            "[repetition_detection_config]\n"
            + self.repetition_detection_config.to_string()
            + "\n\n"
            "[quantization_config]\n" + self.quantization_config.to_string() + "\n\n"
            "[eplb_config]\n" + self.eplb_config.to_string() + "\n\n"
            "[kv_cache_config]\n" + self.kv_cache_config.to_string() + "\n\n"
            "[sparse_config]\n" + self.sparse_config.to_string() + "\n\n"
            "[embedding_config]\n" + self.embedding_config.to_string() + "\n\n"
            "[role_config]\n" + self.role_config.to_string() + "\n\n"
            "[pd_separation_config]\n" + self.pd_separation_config.to_string() + "\n\n"
            "[parallelism_distributed_config]\n"
            + self.parallelism_distributed_config.to_string()
            + "\n\n"
            "[fmha_config]\n" + self.fmha_config.to_string() + "\n\n"
            "[misc_config]\n" + self.misc_config.to_string() + "\n\n"
            "[concurrency_config]\n" + self.concurrency_config.to_string() + "\n\n"
            "[moe_config]\n" + self.moe_config.to_string() + "\n\n"
            "[master_config]\n" + self.master_config.to_string() + "\n\n"
            "[jit_config]\n"
            + self.jit_config.to_string()
            + "\n\n"
            + "[hot_hook_config]\n"
            + self.hot_hook_config.to_string()
            + "\n\n"
            + "[kernel_tuning_config]\n"
            + self.kernel_tuning_config.to_string()
            + "\n\n"
            "[py_hw_kernel_config]\n" + self.py_hw_kernel_config.to_string() + "\n\n"
            "[sp_config]\n" + self.sp_config.to_string() + "\n\n"
            "[sampler_config]\n" + self.sampler_config.to_string() + "\n\n"
            "[cache_store_config]\n" + self.cache_store_config.to_string() + "\n\n"
            "[runtime_config]\n" + self.runtime_config.to_string() + "\n\n"
            "[batch_decode_scheduler_config]\n"
            + self.runtime_config.batch_decode_scheduler_config.to_string()
            + "\n\n"
            "[fifo_scheduler_config]\n"
            + self.runtime_config.fifo_scheduler_config.to_string()
            + "\n\n"
            "[grpc_config]\n" + self.grpc_config.to_string() + "\n\n"
            "[dash_sc_grpc_config]\n" + self.dash_sc_grpc_config.to_string() + "\n\n"
            "[grammar_config]\n" + self.grammar_config.to_string() + "\n\n"
            "[grammar_admission_config]\n"
            + self.grammar_admission_config.to_string()
            + "\n\n"
            "[prefill_cp_config]\n" + self.prefill_cp_config.to_string() + "\n\n"
        )


def resolve_max_generate_batch_size(py_env_configs: PyEnvConfigs) -> int:
    """Resolve the scheduler-side decode running-batch cap from PyEnvConfigs.

    Shared by EngineConfig.create (runtime_config.max_generate_batch_size)
    and setup_and_configure_server (the DeepEP ll_num_max_token basis):
    DeepEPWrapper's init derives ll_num_max_token from
    runtime_config.max_generate_batch_size while the low-latency router
    derives it from moe_config.ll_num_max_token configured from this value,
    and DeepepWrapperConfig.equal compares both chains, so the two
    derivations must share one resolution — including the positive-value
    check, which has to run inside setup_and_configure_server because it
    executes before EngineConfig.create validates the override.
    """
    cap = py_env_configs.concurrency_config.concurrency_limit
    if py_env_configs.max_generate_batch_size_override is not None:
        if py_env_configs.max_generate_batch_size_override <= 0:
            raise ValueError(
                "--max_generate_batch_size must be positive, got "
                f"{py_env_configs.max_generate_batch_size_override}"
            )
        cap = py_env_configs.max_generate_batch_size_override
    return cap
