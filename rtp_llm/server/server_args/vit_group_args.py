import argparse
import json
import logging
import os
import re

from rtp_llm.config.oss_download import (
    OSS_INTERNAL_REGION_ALLOWLIST_ENV,
    parse_oss_internal_region_allowlist,
)
from rtp_llm.config.py_config_modules import (
    MM_TRANSPORT_MODE_GRPC,
    MM_TRANSPORT_MODES,
    VitConfig,
)
from rtp_llm.ops import VitSeparation
from rtp_llm.server.server_args.util import str2bool


def _convert_vit_separation(value):
    """Convert value to VitSeparation enum.
    Accepts:
      - int: 0, 1, 2
      - str: "0", "1", "2"
      - str: "VitSeparation.VIT_SEPARATION_LOCAL"
             "VitSeparation.VIT_SEPARATION_ROLE"
             "VitSeparation.VIT_SEPARATION_REMOTE"
    """
    if isinstance(value, int):
        if value == 0:
            return VitSeparation.VIT_SEPARATION_LOCAL
        elif value == 1:
            return VitSeparation.VIT_SEPARATION_ROLE
        elif value == 2:
            return VitSeparation.VIT_SEPARATION_REMOTE

    if isinstance(value, str):
        value = value.strip()
        if value == "0" or value == "VitSeparation.VIT_SEPARATION_LOCAL":
            return VitSeparation.VIT_SEPARATION_LOCAL
        elif value == "1" or value == "VitSeparation.VIT_SEPARATION_ROLE":
            return VitSeparation.VIT_SEPARATION_ROLE
        elif value == "2" or value == "VitSeparation.VIT_SEPARATION_REMOTE":
            return VitSeparation.VIT_SEPARATION_REMOTE

    raise ValueError(
        f"Invalid vit_separation value: '{value}'. "
        f"Must be one of:\n"
        f"  0, 1, 2\n"
        f"  '0', '1', '2'\n"
        f"  'VitSeparation.VIT_SEPARATION_LOCAL'\n"
        f"  'VitSeparation.VIT_SEPARATION_ROLE'\n"
        f"  'VitSeparation.VIT_SEPARATION_REMOTE'"
    )


def _convert_mm_transport_mode(value):
    value = str(value).strip().lower()
    if value not in MM_TRANSPORT_MODES:
        raise argparse.ArgumentTypeError(
            f"invalid mm_transport_mode '{value}'; expected one of "
            f"{', '.join(repr(mode) for mode in MM_TRANSPORT_MODES)}"
        )
    return value


# Reject invalid RDMA limits and timeouts during argument parsing.
def _positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return parsed


def _non_negative_int(value):
    """For the caps where 0 is meaningful ("unlimited"), unlike the timeouts."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {value!r}"
        )
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {value!r}"
        )
    return parsed


def _rdma_port(value):
    """0 means "let the RDMA server pick a free port"; anything else must be a real port."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"must be 0 (auto) or a port in [1, 65535], got {value!r}"
        )
    if parsed != 0 and not 1 <= parsed <= 65535:
        raise argparse.ArgumentTypeError(
            f"must be 0 (auto) or a port in [1, 65535], got {value!r}"
        )
    return parsed


# One public JSON entry point; runtime code keeps the existing VitConfig fields.
_EMBEDDING_CACHE_FIELDS = {
    "local": {
        "gpu_max_bytes": ("mm_cache_gpu_max_bytes", int, 0),
        "cpu_max_bytes": ("mm_cache_cpu_max_bytes", int, 0),
        "hash_max_bytes": ("mm_hash_key_cache_max_bytes", int, 0),
        "async_publish": ("mm_cache_async_publish", bool, None),
    },
    "remote": {
        "enable": ("mm_remote_cache_enable", bool, None),
        "write_policy": ("mm_remote_cache_write_policy", str, None),
        "namespace": ("mm_remote_cache_namespace", str, None),
        "gdr_enable": ("mm_remote_cache_gdr_enable", bool, None),
        "gdr_num": ("mm_remote_cache_gdr_num", int, 1),
        "gdr_arena_bytes": ("mm_remote_cache_gdr_arena_bytes", int, 1),
        "gdr_min_block_bytes": ("mm_remote_cache_gdr_min_block_bytes", int, 64),
        "metadata_workers": ("mm_remote_cache_metadata_workers", int, 1),
        "read_transfer_workers": ("mm_remote_cache_read_transfer_workers", int, 1),
        "write_transfer_workers": ("mm_remote_cache_write_transfer_workers", int, 1),
        "audit": ("mm_remote_cache_audit", bool, None),
        "read_timeout_ms": ("mm_remote_cache_read_timeout_ms", int, 1),
        "write_timeout_ms": ("mm_remote_cache_write_timeout_ms", int, 1),
        "max_object_bytes": ("mm_remote_cache_max_object_bytes", int, 1),
        "max_inflight_bytes": ("mm_remote_cache_max_inflight_bytes", int, 1),
        "max_pending": ("mm_remote_cache_max_pending", int, 1),
        "quarantine_ttl_seconds": ("mm_remote_cache_quarantine_ttl_seconds", int, 1),
    },
}


def _unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def parse_download_concurrency(value):
    """Accept the legacy worker count or {"total": N, "domains": {host: slots}}."""
    if not value.lstrip().startswith("{"):
        return _non_negative_int(value)

    try:
        config = json.loads(value, object_pairs_hook=_unique_json_keys)
        if "total" not in config or config.keys() - {"total", "domains"}:
            raise ValueError("expected total and optional domains")
        total = config["total"]
        domains = config.get("domains", {})
        if type(total) is not int or not 0 <= total < 2**31:
            raise ValueError("total must be a nonnegative 32-bit integer")
        if not isinstance(domains, dict):
            raise ValueError("domains must map exact hostnames to slot counts")

        limits = {}
        for name, slots in domains.items():
            host = name.lower().removesuffix(".")
            if len(host) > 253 or not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in host.split(".")
            ):
                raise ValueError(f"expected an exact hostname, got {name!r}")
            if host in limits or type(slots) is not int or not 0 < slots < 2**31:
                raise ValueError(
                    f"expected a unique host and a positive slot count for {name!r}"
                )
            limits[host] = slots
        if total and sum(limits.values()) >= total:
            raise ValueError("domain limits must leave at least one shared slot")
        return {"total": total, "domains": limits}
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def parse_download_range_config(value):
    config = json.loads(value)
    if not isinstance(config, dict) or config.keys() - {"enable", "chunk_size_bytes"}:
        raise argparse.ArgumentTypeError(
            "MM_DOWNLOAD_RANGE_CONFIG expects an object with enable and chunk_size_bytes"
        )
    enable = config.get("enable", False)
    size = config.get("chunk_size_bytes", VitConfig.DEFAULT_MM_DOWNLOAD_CHUNK_BYTES)
    if type(enable) is not bool or type(size) is not int or not 0 < size < 2**63:
        raise argparse.ArgumentTypeError(
            "enable must be a boolean and chunk_size_bytes a positive 64-bit integer"
        )
    return {"enable": enable, "chunk_size_bytes": size}


def parse_embedding_cache_config(value):
    """Validate before binding; reject typos and bool-as-int silently disabling caches."""

    try:
        config = json.loads(value, object_pairs_hook=_unique_json_keys)
        if not isinstance(config, dict):
            raise ValueError("expected an object with local/remote sections")
        fields = {}
        for section, values in config.items():
            if section not in _EMBEDDING_CACHE_FIELDS or not isinstance(values, dict):
                raise ValueError(f"unknown or invalid section: {section}")
            for key, item in values.items():
                if key not in _EMBEDDING_CACHE_FIELDS[section]:
                    raise ValueError(f"unknown option: {section}.{key}")
                field, kind, minimum = _EMBEDDING_CACHE_FIELDS[section][key]
                if type(item) is not kind:
                    raise ValueError(f"{section}.{key} must be {kind.__name__}")
                if minimum is not None and item < minimum:
                    raise ValueError(f"{section}.{key} must be >= {minimum}")
                if kind is str and not item.strip():
                    raise ValueError(f"{section}.{key} must not be blank")
                if field == "mm_remote_cache_write_policy" and item not in (
                    "on_encode",
                    "on_evict",
                ):
                    raise ValueError(
                        "remote.write_policy must be on_encode or on_evict"
                    )
                fields[field] = item
        return fields
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(
            f"invalid embedding cache JSON: {error}"
        ) from error


def apply_embedding_cache_config(vit_config, fields):
    # Called after legacy bindings. JSON is authoritative for supplied keys;
    # omitted keys retain the existing defaults/legacy settings.
    values = dict(vars(vit_config))
    values.update(fields or {})
    if (
        values.get("mm_remote_cache_enable")
        and not values.get("mm_remote_cache_namespace", "").strip()
    ):
        raise ValueError(
            "remote.namespace must identify immutable model/preprocess revisions"
        )
    for key, value in (fields or {}).items():
        setattr(vit_config, key, value)


def init_vit_group_args(parser, vit_config):
    ##############################################################################################################
    # Vit Configuration
    ##############################################################################################################
    vit_group = parser.add_argument_group("Vit Configuration")
    vit_group.add_argument(
        "--mm_embedding_cache_config",
        env_name="MM_EMBEDDING_CACHE_CONFIG",
        type=parse_embedding_cache_config,
        default=None,
        help=(
            "Embedding cache JSON with local/remote sections. remote.write_policy "
            "defaults to on_encode. on_evict writes when a computed embedding leaves "
            "the last local tier. Remote reads use the same settings for both policies."
        ),
    )
    vit_group.add_argument(
        "--vit_separation",
        env_name="VIT_SEPARATION",
        bind_to=(vit_config, "vit_separation"),
        type=_convert_vit_separation,
        default=VitSeparation.VIT_SEPARATION_LOCAL,
        help="VIT是否和主进程进行分离",
    )
    vit_group.add_argument(
        "--vit_trt",
        env_name="VIT_TRT",
        bind_to=(vit_config, "vit_trt"),
        type=int,
        default=0,
        help="VIT是否使用TRT库",
    )
    vit_group.add_argument(
        "--trt_cache_enabled",
        env_name="TRT_CACHE_ENABLED",
        bind_to=(vit_config, "trt_cache_enabled"),
        type=int,
        default=0,
        help="是否使用TRT_CACHE",
    )
    vit_group.add_argument(
        "--trt_cache_path",
        env_name="TRT_CACHE_PATH",
        bind_to=(vit_config, "trt_cache_path"),
        type=str,
        default=os.path.join(os.getcwd(), "trt_cache"),
        help="TRT_CACHE路径",
    )
    vit_group.add_argument(
        "--download_headers",
        env_name="DOWNLOAD_HEADERS",
        bind_to=(vit_config, "download_headers"),
        type=str,
        default="",
        help="是否需要下载headers",
    )
    vit_group.add_argument(
        "--oss_internal_region_allowlist",
        env_name=OSS_INTERNAL_REGION_ALLOWLIST_ENV,
        bind_to=(vit_config, "oss_internal_region_allowlist"),
        type=parse_oss_internal_region_allowlist,
        default=None,
        help=(
            '允许保留 OSS 内网地址的地域，格式为 JSON 数组，例如 ["ap-southeast-1"]。'
            "按完整地域 ID 匹配，名单外移除域名中的 -internal。"
            "空数组表示所有地域都移除该后缀，未配置时沿用原有改写规则。"
        ),
    )
    vit_group.add_argument(
        "--mm_image_max_file_size_kb",
        env_name="MM_IMAGE_MAX_FILE_SIZE_KB",
        bind_to=(vit_config, "mm_image_max_file_size_kb"),
        type=int,
        default=VitConfig.DEFAULT_MM_IMAGE_MAX_FILE_SIZE_KB,
        help="图片及默认多模态文件大小上限，单位为KB",
    )
    vit_group.add_argument(
        "--mm_video_max_file_size_kb",
        env_name="MM_VIDEO_MAX_FILE_SIZE_KB",
        bind_to=(vit_config, "mm_video_max_file_size_kb"),
        type=int,
        default=VitConfig.DEFAULT_MM_VIDEO_MAX_FILE_SIZE_KB,
        help="视频文件大小上限，单位为KB",
    )
    vit_group.add_argument(
        "--mm_cache_item_num",
        env_name="MM_CACHE_ITEM_NUM",
        bind_to=(vit_config, "mm_cache_item_num"),
        type=int,
        default=10,
        help="多模态开启的Cache的大小",
    )
    vit_group.add_argument(
        "--mm_remote_cache_namespace",
        env_name="MM_REMOTE_CACHE_NAMESPACE",
        bind_to=(vit_config, "mm_remote_cache_namespace"),
        type=str,
        default="",
        help="Required immutable model-weight and preprocessing revision namespace",
    )
    vit_group.add_argument(
        "--mm_remote_cache_write_timeout_ms",
        env_name="MM_REMOTE_CACHE_WRITE_TIMEOUT_MS",
        bind_to=(vit_config, "mm_remote_cache_write_timeout_ms"),
        type=int,
        default=1000,
        help="Native write timeout; failed cache writes do not fail inference",
    )
    vit_group.add_argument(
        "--url_cache_item_num",
        env_name="URL_CACHE_ITEM_NUM",
        bind_to=(vit_config, "url_cache_item_num"),
        type=int,
        default=100,
        help="同一 ViT 服务的所有预处理进程共享的原始 URL 内容缓存条数，0 表示关闭",
    )
    vit_group.add_argument(
        "--use_igraph_cache",
        env_name="USE_IGRAPH_CACHE",
        bind_to=(vit_config, "use_igraph_cache"),
        type=str2bool,
        default=True,
        help="访问igraph是否开启cache",
    )
    vit_group.add_argument(
        "--igraph_search_dom",
        env_name="IGRAPH_SEARCH_DOM",
        bind_to=(vit_config, "igraph_search_dom"),
        type=str,
        default="com.taobao.search.igraph.common",
        help="访问igraph使用的vipserver地址",
    )
    vit_group.add_argument(
        "--igraph_vipserver",
        env_name="IGRAPH_VIPSERVER",
        bind_to=(vit_config, "igraph_vipserver"),
        type=int,
        default=0,
        help="是否使用vipserver访问igraph",
    )
    vit_group.add_argument(
        "--igraph_table_name",
        env_name="IGRAPH_TABLE_NAME",
        bind_to=(vit_config, "igraph_table_name"),
        type=str,
        default="",
        help="igraph的表名",
    )
    vit_group.add_argument(
        "--igraph_default_key",
        env_name="IGRAPH_DEFAULT_KEY",
        bind_to=(vit_config, "default_key"),
        type=str,
        default=None,
        help="访问igraph失败时默认使用的key",
    )
    vit_group.add_argument(
        "--mm_preprocess_max_workers",
        env_name="MM_PREPROCESS_MAX_WORKERS",
        bind_to=(vit_config, "mm_preprocess_max_workers"),
        type=int,
        default=4,
        help="多模态 CPU 预处理进程池的进程数量（不是 GPU forward 并发）",
    )
    vit_group.add_argument(
        "--gpu_prefetch_batches",
        env_name="GPU_PREFETCH_BATCHES",
        bind_to=(vit_config, "gpu_prefetch_batches"),
        type=int,
        choices=[0, 1],
        default=vit_config.gpu_prefetch_batches,
        help="提前收集/上传至多 1 个 batch；默认 1，设 0 关闭，不增加 GPU forward 并发",
    )
    vit_group.add_argument(
        "--biencoder_preprocess",
        env_name="BIENCODER_PREPROCESS",
        bind_to=(vit_config, "biencoder_preprocess"),
        type=str2bool,
        default=False,
        help="是否开启biencoder预处理",
    )
    vit_group.add_argument(
        "--extra_input_in_mm_embedding",
        env_name="EXTRA_INPUT_IN_MM_EMBEDDING",
        bind_to=(vit_config, "extra_input_in_mm_embedding"),
        type=str,
        default=None,
        help='在多模态嵌入中使用额外的输入，可选值"INDEX"',
    )
    vit_group.add_argument(
        "--mm_timeout_ms",
        env_name="MM_TIMEOUT_MS",
        bind_to=(vit_config, "mm_timeout_ms"),
        type=int,
        default=VitConfig.DEFAULT_MM_TIMEOUT_MS,
        help="多模态嵌入的超时时间，单位为毫秒",
    )
    vit_group.add_argument(
        "--extra_data_path",
        env_name="EXTRA_DATA_PATH",
        bind_to=(vit_config, "extra_data_path"),
        type=str,
        default="",
        help="额外的数据路径",
    )
    vit_group.add_argument(
        "--local_extra_data_path",
        env_name="LOCAL_EXTRA_DATA_PATH",
        bind_to=(vit_config, "local_extra_data_path"),
        type=str,
        default="",
        help="本地额外数据路径",
    )
    vit_group.add_argument(
        "--use_local_preprocess",
        env_name="USE_LOCAL_PREPROCESS",
        bind_to=(vit_config, "use_local_preprocess"),
        type=str2bool,
        default=False,
        help="是否使用本地预处理模式（不使用子进程）",
    )
    vit_group.add_argument(
        "--vit_proxy_load_balance_strategy",
        env_name="VIT_PROXY_LOAD_BALANCE_STRATEGY",
        bind_to=(vit_config, "vit_proxy_load_balance_strategy"),
        type=str,
        default="round_robin",
        help="VIT代理服务器的负载均衡策略，可选值: 'round_robin' 或 'least_connections'",
    )
    transport_config = vit_config.output_transport
    control_config = transport_config.control
    rdma_config = transport_config.rdma
    vit_group.add_argument(
        "--mm_transport_mode",
        env_name="MM_TRANSPORT_MODE",
        bind_to=(transport_config, "mode"),
        type=_convert_mm_transport_mode,
        choices=list(MM_TRANSPORT_MODES),
        default=MM_TRANSPORT_MODE_GRPC,
        help="多模态输出传输模式：grpc 使用内联传输，rdma 强制使用 RDMA 且失败时直接报错",
    )
    vit_group.add_argument(
        "--mm_rdma_allow_inline_clients",
        env_name="MM_RDMA_ALLOW_INLINE_CLIENTS",
        bind_to=(transport_config, "allow_inline_clients"),
        type=str2bool,
        default=False,
        help="ViT RDMA 模式下，对未声明 RDMA 能力的调用方使用 gRPC 内联输出",
    )
    vit_group.add_argument(
        "--mm_rdma_bind_ip",
        env_name="MM_RDMA_BIND_IP",
        bind_to=(rdma_config, "bind_ip"),
        type=str,
        default="",
        help="encoder 侧 RDMA server 的 OOB 监听 IP，空表示自动探测（getBindIp）；多网卡机器可显式指定。仅在链接了真实 RDMA transport 的构建中生效",
    )
    vit_group.add_argument(
        "--mm_rdma_port",
        env_name="MM_RDMA_PORT",
        bind_to=(rdma_config, "port"),
        type=_rdma_port,
        default=0,
        help="encoder 侧 RDMA server 监听端口，0 表示随机端口。仅在链接了真实 RDMA transport 的构建中生效",
    )
    vit_group.add_argument(
        "--mm_rdma_connect_timeout_ms",
        env_name="MM_RDMA_CONNECT_TIMEOUT_MS",
        bind_to=(rdma_config, "connect_timeout_ms"),
        type=_positive_int,
        default=250,
        help="RDMA 连接超时（毫秒）。仅在链接了真实 RDMA transport 的构建中生效",
    )
    vit_group.add_argument(
        "--mm_rdma_read_timeout_ms",
        env_name="MM_RDMA_READ_TIMEOUT_MS",
        bind_to=(rdma_config, "read_timeout_ms"),
        type=_positive_int,
        default=3000,
        help="LLM 侧单次 RDMA READ 的上限（毫秒），实际预算取 min(请求剩余时间, 该值)。仅在链接了真实 RDMA transport 的构建中生效",
    )
    vit_group.add_argument(
        "--mm_rdma_qp_count",
        env_name="MM_RDMA_QP_COUNT",
        bind_to=(rdma_config, "qp_count"),
        type=_positive_int,
        default=8,
        help="LLM 侧每个 ViT endpoint 的并行 RDMA QP 数，必须为正整数",
    )
    vit_group.add_argument(
        "--mm_rdma_read_provider_count",
        env_name="MM_RDMA_READ_PROVIDER_COUNT",
        bind_to=(rdma_config, "read_provider_count"),
        type=_positive_int,
        default=4,
        help="LLM 侧独立 RDMA READ provider 数量；每个 provider 同时处理一个读取，等待与读取共享超时预算。必须为正整数",
    )
    vit_group.add_argument(
        "--mm_rdma_release_timeout_ms",
        env_name="MM_RDMA_RELEASE_TIMEOUT_MS",
        bind_to=(control_config, "release_timeout_ms"),
        type=_positive_int,
        default=1000,
        help="读取侧每次 ReleaseRdmaLease RPC 的超时（毫秒）",
    )
    vit_group.add_argument(
        "--mm_rdma_slot_gc_timeout_ms",
        env_name="MM_RDMA_SLOT_GC_TIMEOUT_MS",
        bind_to=(rdma_config, "slot_gc_timeout_ms"),
        type=_positive_int,
        default=60 * 1000,
        help="ViT 回收尚未被读取方认领的 RDMA slot 的超时（毫秒）；已认领的 slot 等待读取方释放",
    )
    vit_group.add_argument(
        "--mm_rdma_max_slot_bytes",
        env_name="MM_RDMA_MAX_SLOT_BYTES",
        bind_to=(rdma_config, "max_slot_bytes"),
        type=_non_negative_int,
        default=1024 * 1024 * 1024,
        help="encoder 侧单个 RDMA slot 的字节上限，默认 1GiB；更大的输出自动分块；0 表示不限制。"
        "分块时按 256B 对齐向下取整后计算，因此实际生效上限是不超过该值的最大 256 倍数",
    )
    vit_group.add_argument(
        "--mm_rdma_max_receipt_bytes",
        env_name="MM_RDMA_MAX_RECEIPT_BYTES",
        bind_to=(rdma_config, "max_receipt_bytes"),
        type=_positive_int,
        default=rdma_config.max_receipt_bytes,
        help="ViT 单个 exporter 未释放缓冲区的总字节上限，同时限制 LLM 单个 RDMA receipt 的载荷，默认 16 GiB",
    )
    vit_group.add_argument(
        "--gpu_batch_wait_ms",
        env_name="VIT_GPU_BATCH_WAIT_MS",
        bind_to=(vit_config, "gpu_batch_wait_ms"),
        type=int,
        default=10,
        help="GPU batch调度收集窗口(ms)；仅在 gpu_max_batch_size>1 时生效，串行(=1)时被强制为0",
    )
    vit_group.add_argument(
        "--gpu_max_batch_size",
        env_name="VIT_GPU_MAX_BATCH_SIZE",
        bind_to=(vit_config, "gpu_max_batch_size"),
        type=int,
        default=vit_config.gpu_max_batch_size,
        help="=1 保留逐请求串行模式；>1 开启合批，同一上限约束工作块数和原始媒体总数；模型工作量预算可进一步限制",
    )
    vit_group.add_argument(
        "--gpu_low_load_batch_size",
        env_name="VIT_GPU_LOW_LOAD_BATCH_SIZE",
        bind_to=(vit_config, "gpu_low_load_batch_size"),
        type=int,
        default=vit_config.gpu_low_load_batch_size,
        help="低负载合批上限；0 使用固定上限。正值须小于 gpu_max_batch_size",
    )

    for field, help_text in (
        (
            "gpu_batch_max_bytes",
            "模型工作量/临时显存预算(bytes)，0在权重加载后自动分配，非无限制",
        ),
        (
            "gpu_graph_cache_max_entries",
            "每个ViT模型的多shape graph缓存及待构建队列上限，0关闭",
        ),
        (
            "gpu_graph_cache_max_bytes",
            "每个ViT模型的graph显存预算(bytes)，0自动分配；仅独立ViT支持后台capture",
        ),
    ):
        vit_group.add_argument(
            "--" + field,
            env_name="VIT_" + field.upper(),
            bind_to=(vit_config, field),
            type=int,
            default=getattr(vit_config, field),
            help=help_text,
        )

    vit_group.add_argument(
        "--mm_cache_gpu_max_bytes",
        env_name="MM_CACHE_GPU_MAX_BYTES",
        bind_to=(vit_config, "mm_cache_gpu_max_bytes"),
        type=int,
        default=VitConfig.DEFAULT_MM_CACHE_GPU_MAX_BYTES,
        help="每个ViT进程的GPU embedding缓存容量，单位bytes，默认2GiB，0关闭GPU驻留；淘汰时下放CPU",
    )

    vit_group.add_argument(
        "--mm_cache_cpu_max_bytes",
        env_name="MM_CACHE_CPU_MAX_BYTES",
        bind_to=(vit_config, "mm_cache_cpu_max_bytes"),
        type=int,
        default=VitConfig.DEFAULT_MM_CACHE_CPU_MAX_BYTES,
        help="每个ViT进程的CPU embedding缓存容量，单位bytes，默认2GiB，0关闭CPU驻留；命中时恢复原设备",
    )

    vit_group.add_argument(
        "--mm_hash_key_cache_max_bytes",
        env_name="MM_HASH_KEY_CACHE_MAX_BYTES",
        bind_to=(vit_config, "mm_hash_key_cache_max_bytes"),
        type=int,
        default=VitConfig.DEFAULT_MM_HASH_KEY_CACHE_MAX_BYTES,
        help="每个ViT进程的CPU hash缓存容量，单位bytes，包含hash张量和key元数据，0关闭",
    )

    vit_group.add_argument(
        "--vit_concurrency",
        env_name="VIT_CONCURRENCY",
        bind_to=(vit_config, "vit_concurrency"),
        type=int,
        default=vit_config.vit_concurrency,
        help="ViT 异步计算的最大并发数",
    )

    vit_group.add_argument(
        "--vit_max_queue_size",
        env_name="VIT_MAX_QUEUE_SIZE",
        bind_to=(vit_config, "vit_max_queue_size"),
        type=int,
        default=vit_config.vit_max_queue_size,
        help="ViT 异步计算的额外等待任务数；GPU 就绪队列容量由 VIT_CONCURRENCY 加此值派生，满时拒绝新任务",
    )

    vit_group.add_argument(
        "--mm_download_range_config",
        env_name="MM_DOWNLOAD_RANGE_CONFIG",
        bind_to=(vit_config, "mm_download_range_config"),
        type=parse_download_range_config,
        default=vit_config.mm_download_range_config,
        help='Native HTTP media range downloads, e.g. {"enable":true,"chunk_size_bytes":1048576}.',
    )

    vit_group.add_argument(
        "--vit_source_download_concurrency",
        env_name="VIT_SOURCE_DOWNLOAD_CONCURRENCY",
        bind_to=(vit_config, "source_download_pool"),
        type=parse_download_concurrency,
        default=0,
        help=(
            "Per-engine download concurrency, e.g. 200 or "
            '{"total":200,"domains":{"a.example.com":80,"b.example.com":40}}. '
            "Native downloads reserve slots per exact host after OSS rewrite and share the rest. "
            "0 uses the preprocessing worker count on the native path and the default I/O pool on the Python path."
        ),
    )

    for name, parser, default, description in (
        (
            "mm_remote_cache_enable",
            str2bool,
            False,
            "启用共享KVCM多模态完整结果缓存，默认关闭",
        ),
        (
            "mm_remote_cache_max_object_bytes",
            int,
            256 * 1024**2,
            "远端缓存单对象最大bytes",
        ),
        (
            "mm_remote_cache_max_inflight_bytes",
            int,
            1024**3,
            "远端缓存读写暂存内存预算bytes",
        ),
        ("mm_remote_cache_max_pending", int, 128, "远端缓存最大未完成任务数"),
        (
            "mm_remote_cache_read_timeout_ms",
            int,
            200,
            "远端缓存读取等待预算ms，超时回退计算",
        ),
    ):
        vit_group.add_argument(
            "--" + name,
            env_name=name.upper(),
            bind_to=(vit_config, name),
            type=parser,
            default=default,
            help=description,
        )
