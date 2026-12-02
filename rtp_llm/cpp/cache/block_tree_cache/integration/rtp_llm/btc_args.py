import argparse
import math


def _frozen_recovery_ms(value, minimum, name):
    try:
        duration = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"{name} must be an integer in [{minimum}, 2147483647]"
        ) from error
    if not minimum <= duration <= 2147483647:
        raise argparse.ArgumentTypeError(f"{name} must be in [{minimum}, 2147483647]")
    return duration


def _frozen_force_release_timeout_ms(value):
    return _frozen_recovery_ms(value, 0, "block_tree_frozen_force_release_timeout_ms")


def _positive_finite_ratio(value):
    try:
        ratio = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "SWA/full block ratio must be finite and positive"
        ) from error
    if not math.isfinite(ratio) or ratio <= 0:
        raise argparse.ArgumentTypeError(
            "SWA/full block ratio must be finite and positive"
        )
    return ratio


def register_btc_args(group, config, str2bool):
    """Register RTP's BlockTreeCache-specific settings on the existing parser."""
    group.add_argument(
        "--enable_memory_cache",
        env_name="ENABLE_MEMORY_CACHE",
        bind_to=(config, "enable_memory_cache"),
        type=str2bool,
        default=config.enable_memory_cache,
        help="主机内存 KV cache（L2）开关。开启时必须启用 ENABLE_DEVICE_CACHE，并设置 MEMORY_CACHE_SIZE_MB。",
    )
    group.add_argument(
        "--enable_disk_cache",
        env_name="ENABLE_DISK_CACHE",
        bind_to=(config, "enable_disk_cache"),
        type=str2bool,
        default=config.enable_disk_cache,
        help="磁盘 KV cache（L3）开关。开启时必须启用 L1 和 L2，并设置 DISK_CACHE_SIZE_MB 和 DISK_CACHE_PATHS。",
    )
    group.add_argument(
        "--memory_cache_size_mb",
        env_name="MEMORY_CACHE_SIZE_MB",
        bind_to=(config, "memory_cache_size_mb"),
        type=int,
        default=config.memory_cache_size_mb,
        help="单个 rank 的 Memory KVCache 容量，单位 MB",
    )
    group.add_argument(
        "--memory_cache_swa_block_ratio",
        env_name="MEMORY_CACHE_SWA_BLOCK_RATIO",
        bind_to=(config, "memory_cache_swa_block_ratio"),
        type=_positive_finite_ratio,
        default=config.memory_cache_swa_block_ratio,
        help="HOST SWA/full 可用 block 数比例，默认 1.0；仅同时存在 FULL/SWA 时生效，不改变检查点间隔。",
    )
    group.add_argument(
        "--device_host_timeout_ms",
        env_name="DEVICE_HOST_TIMEOUT_MS",
        bind_to=(config, "device_host_timeout_ms"),
        type=int,
        default=config.device_host_timeout_ms,
        help="DEVICE→HOST evict 和 HOST→DEVICE load 共用的传输超时，包含排队时间，默认 10000 毫秒。",
    )
    group.add_argument(
        "--disk_cache_paths",
        env_name="DISK_CACHE_PATHS",
        bind_to=(config, "disk_cache_paths"),
        type=str,
        default=config.disk_cache_paths,
        help="磁盘 KV cache 路径；多个路径的格式由磁盘 cache 实现解析。",
    )
    group.add_argument(
        "--disk_cache_size_mb",
        env_name="DISK_CACHE_SIZE_MB",
        bind_to=(config, "disk_cache_size_mb"),
        type=int,
        default=config.disk_cache_size_mb,
        help="单个 rank 的磁盘 KV cache 容量，单位 MB。",
    )
    group.add_argument(
        "--disk_cache_buffered_io",
        env_name="DISK_CACHE_BUFFERED_IO",
        bind_to=(config, "disk_cache_buffered_io"),
        type=str2bool,
        default=config.disk_cache_buffered_io,
        help="磁盘 KV cache 是否使用 buffered I/O。默认开启。",
    )
    group.add_argument(
        "--disk_to_device_timeout_ms",
        env_name="DISK_TO_DEVICE_TIMEOUT_MS",
        bind_to=(config, "disk_to_device_timeout_ms"),
        type=int,
        default=config.disk_to_device_timeout_ms,
        help="DISK→DEVICE load 传输超时，包含排队时间，默认 3000 毫秒。",
    )
    group.add_argument(
        "--host_to_disk_timeout_ms",
        env_name="HOST_TO_DISK_TIMEOUT_MS",
        bind_to=(config, "host_to_disk_timeout_ms"),
        type=int,
        default=config.host_to_disk_timeout_ms,
        help="HOST→DISK evict 传输超时，包含排队时间，默认 3000 毫秒。",
    )
    group.add_argument(
        "--disk_cache_staging_block_count",
        env_name="DISK_CACHE_STAGING_BLOCK_COUNT",
        bind_to=(config, "disk_cache_staging_block_count"),
        type=int,
        default=config.disk_cache_staging_block_count,
        help=(
            "每 rank 的磁盘 staging 参考块数 B，必须为不小于 2 的偶数。"
            "异步模式以 SWA 块为参考，load worker 数为 W。"
            "仅 load WorkLoop 分配私有 FULL/SWA 池；SWA 容量按 B/W 分配，余数依次分给前几个 loop，"
            "FULL 使用等量字节预算并按自身 stride 换算容量；每个 loop 的两类池容量均须容纳实际传输批大小，"
            "否则初始化失败；磁盘 staging 容量不会降低该批大小。"
            "stride 覆盖对应 group 的存储大小和磁盘 stride，并按 4096 字节对齐；"
            "无 SWA 时以 FULL stride 为参考，无 FULL 时使用 SWA stride。总预算不随 worker 数增加。"
            "legacy 按 B×最大 stride 的总字节预算平分 FULL/SWA 池。"
        ),
    )
    group.add_argument(
        "--block_tree_last_tier_evict_strategy",
        env_name="BLOCK_TREE_LAST_TIER_EVICT_STRATEGY",
        bind_to=(config, "block_tree_last_tier_evict_strategy"),
        choices=("on_demand", "watermark"),
        default=config.block_tree_last_tier_evict_strategy,
        help="末层 evict 策略。on_demand 在需要空间时 evict，watermark 按水位分批 evict。",
    )
    group.add_argument(
        "--device_cache_evict_max_pending_bytes",
        env_name="DEVICE_CACHE_EVICT_MAX_PENDING_BYTES",
        bind_to=(config, "device_cache_evict_max_pending_bytes"),
        type=int,
        default=config.device_cache_evict_max_pending_bytes,
        help="DEVICE→HOST evict 的未完成字节上限，按 HOST 块 stride 计费（PP 取有本组数据的 stage 的平均值），同一源层各组共享。0 关闭字节限制。超大单块可独占提交。",
    )
    group.add_argument(
        "--memory_cache_max_descriptors_per_transfer_batch",
        env_name="MEMORY_CACHE_MAX_DESCRIPTORS_PER_TRANSFER_BATCH",
        bind_to=(config, "memory_cache_max_descriptors_per_transfer_batch"),
        type=int,
        default=config.memory_cache_max_descriptors_per_transfer_batch,
        help="各层水位 evict 和本地传输共用的每批 descriptor 上限。必须大于 0，CRC 工作区容量可降低该 rank 的实际批次上限。",
    )
    group.add_argument(
        "--host_cache_evict_max_pending_bytes",
        env_name="HOST_CACHE_EVICT_MAX_PENDING_BYTES",
        bind_to=(config, "host_cache_evict_max_pending_bytes"),
        type=int,
        default=config.host_cache_evict_max_pending_bytes,
        help=(
            "HOST->DISK 水位淘汰共享的未结算字节上限。PP=1 按本地落盘 stride 计费，"
            "PP>1 按该组实际写盘的 stage 的平均落盘 stride 计费，向上取整到字节；"
            "0 关闭字节限制，超大单块允许独占提交。"
        ),
    )
    group.add_argument(
        "--block_tree_frozen_force_release_timeout_ms",
        env_name="BLOCK_TREE_FROZEN_FORCE_RELEASE_TIMEOUT_MS",
        bind_to=(config, "block_tree_frozen_force_release_timeout_ms"),
        type=_frozen_force_release_timeout_ms,
        default=config.block_tree_frozen_force_release_timeout_ms,
        help="冻结任务强制解冻超时，单位毫秒，默认 300000（5 分钟）；0 关闭超时兜底，范围 [0, 2147483647]。"
        "启用恢复轮询时生效；超时后即使缺少 buffer safe 证明也释放冻结引用，不会取消底层 I/O。",
    )
    group.add_argument(
        "--block_tree_task_pool_size",
        env_name="BLOCK_TREE_TASK_POOL_SIZE",
        bind_to=(config, "block_tree_task_pool_size"),
        type=int,
        default=config.block_tree_task_pool_size,
        help="BlockTreeCache 共享业务任务池的线程数，默认 4，必须大于 0。",
    )
    group.add_argument(
        "--block_tree_transfer_worker_count",
        env_name="BLOCK_TREE_TRANSFER_WORKER_COUNT",
        bind_to=(config, "block_tree_transfer_worker_count"),
        type=int,
        default=config.block_tree_transfer_worker_count,
        help="每 rank 每方向的 TransferEngine 执行线程数；异步模式为 WorkLoop 数，legacy 为 worker 数，默认 2。",
    )
    group.add_argument(
        "--block_tree_business_queue_max_size",
        env_name="BLOCK_TREE_BUSINESS_QUEUE_MAX_SIZE",
        bind_to=(config, "block_tree_business_queue_max_size"),
        type=int,
        default=config.block_tree_business_queue_max_size,
        help="BlockTreeCache 上层业务任务队列容量上限。",
    )
    group.add_argument(
        "--block_tree_transfer_queue_max_size",
        env_name="BLOCK_TREE_TRANSFER_QUEUE_MAX_SIZE",
        bind_to=(config, "block_tree_transfer_queue_max_size"),
        type=int,
        default=config.block_tree_transfer_queue_max_size,
        help=(
            "每方向传输总容量：旧模式限制排队任务；异步按 worker 数静态分配驻留 batch 额度，"
            "要求 Q >= worker_count。配额不能跨 loop 借用。"
        ),
    )
    for tier, usage in (
        ("device", "启用 HOST 或末层选择 watermark 时生效。"),
        ("memory", "启用 DISK 或末层选择 watermark 时生效。"),
        ("disk", "末层选择 watermark 时生效。"),
    ):
        for boundary in ("low", "high"):
            name = f"block_tree_{tier}_evict_{boundary}_watermark_ratio"
            group.add_argument(
                f"--{name}",
                env_name=name.upper(),
                bind_to=(config, name),
                type=float,
                default=getattr(config, name),
                help=f"BlockTreeCache {tier} 淘汰水位 {boundary} 比例。{usage}",
            )

    group.add_argument(
        "--block_tree_full_prefix_scan_interval_ms",
        env_name="BLOCK_TREE_FULL_PREFIX_SCAN_INTERVAL_MS",
        bind_to=(config, "block_tree_full_prefix_scan_interval_ms"),
        type=int,
        default=config.block_tree_full_prefix_scan_interval_ms,
        help="BlockTreeCache FULL 前缀异常扫描批次间隔，单位毫秒；默认 30000（30 秒），"
        "0 表示关闭且不创建线程，非 0 时必须不小于 1000。仅非 FFN 服务的 TP rank 0 执行扫描。"
        "单批扫描节点数和单轮明细上限由 scanner 内部常量固定，不可配置。",
    )
