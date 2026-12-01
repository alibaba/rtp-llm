import argparse
import math

from rtp_llm.server.server_args.util import str2bool


def _frozen_recovery_ms(value, minimum, name):
    try:
        duration = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"{name} must be an integer in [{minimum}, 2147483647]"
        ) from error
    if not minimum <= duration <= 2147483647:
        raise argparse.ArgumentTypeError(
            f"{name} must be in [{minimum}, 2147483647]"
        )
    return duration


def _frozen_recovery_interval_ms(value):
    return _frozen_recovery_ms(value, 0, "block_tree_frozen_recovery_interval_ms")


def _frozen_recovery_query_timeout_ms(value):
    return _frozen_recovery_ms(value, 1, "block_tree_frozen_recovery_query_timeout_ms")


def _frozen_force_release_timeout_ms(value):
    return _frozen_recovery_ms(value, 0, "block_tree_frozen_force_release_timeout_ms")


def _frozen_abort_ratio(value):
    try:
        ratio = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "block pool frozen abort ratio must be a finite number in [0, 1]"
        ) from error
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise argparse.ArgumentTypeError(
            "block pool frozen abort ratio must be a finite number in [0, 1]"
        )
    return ratio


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


def _decoder_pool_blocks(value):
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "decoder SWA pool blocks must be an integer"
        ) from error
    if count != 0 and not 2 <= count <= 2**31 - 1:
        raise argparse.ArgumentTypeError(
            "decoder SWA pool blocks must be 0 or in [2, 2**31-1], including block zero"
        )
    return count


def _snapshot_interval_ms(value):
    try:
        interval = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "snapshot interval must be an integer in milliseconds"
        ) from error
    if not -(2**31) <= interval <= 2**31 - 1:
        raise argparse.ArgumentTypeError(
            "snapshot interval must fit in a signed 32-bit integer"
        )
    return interval


def _reuse_tail_blocks(value):
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "reuse_cache_tail_blocks must be an integer"
        ) from error
    if not 0 < count <= 2147483647:
        raise argparse.ArgumentTypeError(
            "reuse_cache_tail_blocks must be in [1, 2147483647]"
        )
    return count


def _pool_blocks(value):
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("pool blocks must be an integer") from error
    if count != 0 and not 2 <= count <= 2147483647:
        raise argparse.ArgumentTypeError(
            "pool blocks must be 0 or in [2, 2147483647], including block 0"
        )
    return count


def init_kv_cache_group_args(parser, kv_cache_config):
    ##############################################################################################################
    # KV Cache 相关配置
    ##############################################################################################################
    kv_cache_group = parser.add_argument_group("KVCache")
    kv_cache_group.add_argument(
        "--btc_device_copy_backend",
        env_name="BTC_DEVICE_COPY_BACKEND",
        bind_to=(kv_cache_config, "btc_device_copy_backend"),
        choices=["auto", "staged", "3d"],
        default="auto",
        help="本地 GPU KV 拷贝方式。staged 使用 gather/scatter，3d 使用 CUDA 13 批量 3D DMA。校验由 ENABLE_CRC 控制。",
    )
    kv_cache_group.add_argument(
        "--enable_crc",
        env_name="ENABLE_CRC",
        bind_to=(kv_cache_config, "enable_crc"),
        type=str2bool,
        default=True,
        help="启用本地 HOST/DISK KV cache 传输的 CRC 校验，默认开启；仅在支持 CRC 的构建中生效。启动时配置。",
    )
    kv_cache_group.add_argument(
        "--reuse_cache",
        env_name="REUSE_CACHE",
        bind_to=(kv_cache_config, "reuse_cache"),
        type=str2bool,
        default=False,
        help="控制是否激活KV Cache的重用机制, 默认开启显存重用, 其他cache重用需手动开启。设置为 True 启用 , False 关闭",
    )
    kv_cache_group.add_argument(
        "--enable_prefill_partial_tail_reuse",
        env_name="ENABLE_PREFILL_PARTIAL_TAIL_REUSE",
        bind_to=(kv_cache_config, "enable_prefill_partial_tail_reuse"),
        type=str2bool,
        default=False,
        help="P/D 分离 PREFILL 的不完整尾页复用点识别，默认关闭。",
    )
    kv_cache_group.add_argument(
        "--enable_prefill_common_prefix_recovery",
        env_name="ENABLE_PREFILL_COMMON_PREFIX_RECOVERY",
        bind_to=(kv_cache_config, "enable_prefill_common_prefix_recovery"),
        type=str2bool,
        default=False,
        help="P/D 分离 PREFILL 的内部公共前缀恢复点识别，"
        "默认关闭，可与尾复用独立组合。",
    )
    kv_cache_group.add_argument(
        "--prefill_segment_rules_file",
        env_name="PREFILL_SEGMENT_RULES_FILE",
        bind_to=(kv_cache_config, "prefill_segment_rules_file"),
        type=str,
        default="",
        help="UTF-8 JSON token segment rules with optional before/after arrays; empty disables segment registration.",
    )
    kv_cache_group.add_argument(
        "--enable_device_cache",
        env_name="ENABLE_DEVICE_CACHE",
        bind_to=(kv_cache_config, "enable_device_cache"),
        type=str2bool,
        default=True,
        help="控制是否启用显存Cache的重用机制, 默认开启。设置为 True 启用 , False 关闭",
    )
    kv_cache_group.add_argument(
        "--reserve_block_ratio",
        env_name="RESERVE_BLOCK_RATIO",
        bind_to=(kv_cache_config, "reserve_block_ratio"),
        type=int,
        default=5,
        help="KV cache 预留 block 的百分比（仅对首次分配/空 batch_kv_resource 生效），用于保护正在运行的 stream 后续增量申请。",
    )
    kv_cache_group.add_argument(
        "--enable_remote_cache",
        env_name="ENABLE_REMOTE_CACHE",
        bind_to=(kv_cache_config, "enable_remote_cache"),
        type=str2bool,
        default=False,
        help="控制是否启用Remote Cache的机制。设置为 True 启用 , False 关闭",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_publisher_type",
        env_name="KV_CACHE_EVENT_PUBLISHER_TYPE",
        bind_to=(kv_cache_config, "kv_cache_event_publisher_type"),
        type=str,
        choices=["none", "kvcm"],
        default="none",
        help="HBM KV cache 事件输出：none 关闭数据上报，kvcm 直连 KVCM；remote backend 的注册与心跳不受此项控制。",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_snapshot_interval_ms",
        env_name="KV_CACHE_EVENT_SNAPSHOT_INTERVAL_MS",
        bind_to=(kv_cache_config, "kv_cache_event_snapshot_interval_ms"),
        type=_snapshot_interval_ms,
        default=600000,
        help="KVCM 全量快照采集间隔（毫秒），默认 600000；非正数禁用数据上报，保留 remote 控制心跳；未启用 remote 时必须为正数。",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_manager_endpoint",
        env_name="KV_CACHE_EVENT_MANAGER_ENDPOINT",
        bind_to=(kv_cache_config, "kv_cache_event_manager_endpoint"),
        type=str,
        default="",
        help="KVCM Meta HTTP endpoint；为空时复用 RECO_* 发现 leader，非空时覆盖自动发现。",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_instance_group",
        env_name="KV_CACHE_EVENT_INSTANCE_GROUP",
        bind_to=(kv_cache_config, "kv_cache_event_instance_group"),
        type=str,
        default="",
        help="KVCM instance group；为空时复用 kvcm_instance_group。",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_instance_id",
        env_name="KV_CACHE_EVENT_INSTANCE_ID",
        bind_to=(kv_cache_config, "kv_cache_event_instance_id"),
        type=str,
        default="",
        help="稳定的 KVCM instance id，不能使用进程 PID。",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_host_ip_port",
        env_name="KV_CACHE_EVENT_HOST_IP_PORT",
        bind_to=(kv_cache_config, "kv_cache_event_host_ip_port"),
        type=str,
        default="",
        help=(
            "当前 DP replica 的 tp_rank=0 Cache 协调端点；dp_size>1 时每个 DP replica 必须唯一。"
            "为空时按 server_ip:(start_port + rank_id * worker_info_port_num) 自动派生；"
            "pp_size>1 时该功能禁用。"
        ),
    )
    kv_cache_group.add_argument(
        "--multi_task_prompt",
        env_name="MULTI_TASK_PROMPT",
        bind_to=(kv_cache_config, "multi_task_prompt"),
        type=str,
        default=None,
        help="指定一个多任务提示（multi-task prompt），为一个路径，系统会读取路径指定的多任务json文件。默认为空",
    )
    kv_cache_group.add_argument(
        "--multi_task_prompt_str",
        env_name="MULTI_TASK_PROMPT_STR",
        bind_to=(kv_cache_config, "multi_task_prompt_str"),
        type=str,
        default=None,
        help="指定一个多任务提示字符串（multi-task prompt string），为多任务纯json字符串，类似于系统提示词。默认为空 ",
    )
    kv_cache_group.add_argument(
        "--fp8_kv_cache",
        env_name="FP8_KV_CACHE",
        bind_to=(kv_cache_config, "fp8_kv_cache"),
        type=int,
        help="是否开启FP8的KV_CACHE",
    )
    # compatible with old version
    kv_cache_group.add_argument(
        "--blockwise_use_fp8_kv_cache",
        env_name="BLOCKWISE_USE_FP8_KV_CACHE",
        bind_to=(kv_cache_config, "fp8_kv_cache"),
        type=int,
        help="是否开启FP8的KV_CACHE",
    )
    kv_cache_group.add_argument(
        "--kv_cache_mem_mb",
        env_name="KV_CACHE_MEM_MB",
        bind_to=(kv_cache_config, "kv_cache_mem_mb"),
        type=int,
        default=-1,
        help="KV_CACHE的大小",
    )
    kv_cache_group.add_argument(
        "--seq_size_per_block",
        env_name="SEQ_SIZE_PER_BLOCK",
        bind_to=(kv_cache_config, "seq_size_per_block"),
        type=int,
        default=0,
        help="单独一个KV_CACHE的Block里面token的数量, 0表示使用平台默认值(CUDA:64, PPU:256, ROCm:16)",
    )
    kv_cache_group.add_argument(
        "--kernel_seq_size_per_block",
        env_name="KERNEL_SEQ_SIZE_PER_BLOCK",
        bind_to=(kv_cache_config, "kernel_seq_size_per_block"),
        type=int,
        default=0,
        help="Attention算子使用的kernel block大小（token数量）。0表示与seq_size_per_block相同。",
    )
    kv_cache_group.add_argument(
        "--reuse_cache_tail_blocks",
        env_name="REUSE_CACHE_TAIL_BLOCKS",
        bind_to=(kv_cache_config, "reuse_cache_tail_blocks"),
        type=_reuse_tail_blocks,
        default=2147483647,
        help="参与 reuse cache 的 Linear/SWA group 在 prefill 分配的尾部 block 数，按实际 block 数截断；命中的复用状态单独保留；默认全保留。未参与复用的 group 和 decode 使用原有 active tail 策略。",
    )
    kv_cache_group.add_argument(
        "--linear_pool_blocks",
        env_name="LINEAR_POOL_BLOCKS",
        bind_to=(kv_cache_config, "linear_pool_blocks"),
        type=_pool_blocks,
        default=0,
        help="每个 Linear 独立池的物理 block 总数（含 block 0）；0 表示自动计算，模型专用配置优先。",
    )
    kv_cache_group.add_argument(
        "--swa_pool_blocks",
        env_name="SWA_POOL_BLOCKS",
        bind_to=(kv_cache_config, "swa_pool_blocks"),
        type=_pool_blocks,
        default=0,
        help="每个 SWA 独立池的物理 block 总数（含 block 0）；0 表示自动计算，模型专用配置优先。",
    )
    kv_cache_group.add_argument(
        "--ssm_state_dtype",
        env_name="SSM_STATE_DTYPE",
        bind_to=(kv_cache_config, "ssm_state_dtype"),
        type=str,
        choices=["auto", "bf16", "fp32"],
        default="auto",
        help=(
            "线性注意力 SSM state 的数据类型。默认 auto，优先采用模型配置；"
            "模型未声明或 remote cache 需要连续共享池时使用 bf16，也可显式指定 fp32 或 bf16。"
        ),
    )
    kv_cache_group.add_argument(
        "--test_block_num",
        env_name="TEST_BLOCK_NUM",
        bind_to=(kv_cache_config, "test_block_num"),
        type=int,
        default=0,
        help="在测试时强制指定BLOCK的数量",
    )
    kv_cache_group.add_argument(
        "--enable_memory_cache",
        env_name="ENABLE_MEMORY_CACHE",
        bind_to=(kv_cache_config, "enable_memory_cache"),
        type=str2bool,
        default=False,
        help="Memory KVCache 开关。开启时必须通过 MEMORY_CACHE_SIZE_MB 设置容量",
    )
    kv_cache_group.add_argument(
        "--enable_disk_cache",
        env_name="ENABLE_DISK_CACHE",
        bind_to=(kv_cache_config, "enable_disk_cache"),
        type=str2bool,
        default=False,
        help="磁盘 KVCache (L3) 开关。开启时必须配置 DISK_CACHE_SIZE_MB 和 "
        "DISK_CACHE_PATHS。",
    )
    kv_cache_group.add_argument(
        "--memory_cache_size_mb",
        env_name="MEMORY_CACHE_SIZE_MB",
        bind_to=(kv_cache_config, "memory_cache_size_mb"),
        type=int,
        default=0,
        help="单个 rank 的 Memory KVCache 容量，单位 MB",
    )
    kv_cache_group.add_argument(
        "--memory_cache_swa_block_ratio",
        env_name="MEMORY_CACHE_SWA_BLOCK_RATIO",
        bind_to=(kv_cache_config, "memory_cache_swa_block_ratio"),
        type=_positive_finite_ratio,
        default=1.0,
        help="默认 1.0 时 HOST 沿用设备池比例；其他正值覆盖 HOST SWA/full 可用 block 数比例，仅同时存在 FULL/SWA 时生效，不改变检查点间隔。",
    )
    kv_cache_group.add_argument(
        "--memory_cache_sync_timeout_ms",
        env_name="MEMORY_CACHE_SYNC_TIMEOUT_MS",
        bind_to=(kv_cache_config, "memory_cache_sync_timeout_ms"),
        type=int,
        default=10000,
        help="Memory KVCache 多 TP 同步超时，单位毫秒",
    )
    kv_cache_group.add_argument(
        "--disk_cache_paths",
        env_name="DISK_CACHE_PATHS",
        bind_to=(kv_cache_config, "disk_cache_paths"),
        type=str,
        default="",
        help="磁盘 KV cache 路径；多个路径的格式由磁盘 cache 实现解析。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_size_mb",
        env_name="DISK_CACHE_SIZE_MB",
        bind_to=(kv_cache_config, "disk_cache_size_mb"),
        type=int,
        default=0,
        help="单个 rank 的磁盘 KV cache 容量，单位 MB。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_buffered_io",
        env_name="DISK_CACHE_BUFFERED_IO",
        bind_to=(kv_cache_config, "disk_cache_buffered_io"),
        type=str2bool,
        default=True,
        help="磁盘 KV cache 是否使用 buffered I/O。默认开启。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_read_thread_count",
        env_name="DISK_CACHE_READ_THREAD_COUNT",
        bind_to=(kv_cache_config, "disk_cache_read_thread_count"),
        type=int,
        default=16,
        help="每个磁盘 backing file 的异步读线程数，必须为正数，默认 16。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_write_thread_count",
        env_name="DISK_CACHE_WRITE_THREAD_COUNT",
        bind_to=(kv_cache_config, "disk_cache_write_thread_count"),
        type=int,
        default=16,
        help="每个磁盘 backing file 的异步写线程数，必须为正数，默认 16。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_sync_timeout_ms",
        env_name="DISK_CACHE_SYNC_TIMEOUT_MS",
        bind_to=(kv_cache_config, "disk_cache_sync_timeout_ms"),
        type=int,
        default=30000,
        help="磁盘 KV cache load 传输超时，包含排队时间，单位毫秒；evict/store 未单独配置时也沿用此值。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_evict_timeout_ms",
        env_name="DISK_CACHE_EVICT_TIMEOUT_MS",
        bind_to=(kv_cache_config, "disk_cache_evict_timeout_ms"),
        type=int,
        default=-1,
        help="磁盘 KV cache evict/store 写盘传输超时，包含排队时间，单位毫秒；必须为正数，默认 -1 沿用 DISK_CACHE_SYNC_TIMEOUT_MS。",
    )
    kv_cache_group.add_argument(
        "--disk_cache_staging_block_count",
        env_name="DISK_CACHE_STAGING_BLOCK_COUNT",
        bind_to=(kv_cache_config, "disk_cache_staging_block_count"),
        type=int,
        default=128,
        help=(
            "每 rank 的磁盘 staging 参考块数 B，必须为不小于 2 的偶数。"
            "异步模式以 SWA 块为参考，load worker 数为 W。"
            "仅 load WorkLoop 分配私有 FULL/SWA 池；SWA 容量按 B/W 分配，余数依次分给前几个 loop，"
            "FULL 使用等量字节预算并按自身 stride 换算容量；每个 loop 的两类池容量均须不小于 "
            "memory_cache_max_descriptors_per_transfer_batch，否则初始化失败，不会自动缩小 batch。"
            "stride 覆盖对应 group 的存储大小和磁盘 stride，并按 4096 字节对齐；"
            "无 SWA 时以 FULL stride 为参考，无 FULL 时使用 SWA stride。总预算不随 worker 数增加。"
            "legacy 按 B×最大 stride 的总字节预算平分 FULL/SWA 池。"
        ),
    )
    kv_cache_group.add_argument(
        "--disk_cache_evict_max_pending_bytes",
        env_name="DISK_CACHE_EVICT_MAX_PENDING_BYTES",
        bind_to=(kv_cache_config, "disk_cache_evict_max_pending_bytes"),
        type=int,
        default=kv_cache_config.disk_cache_evict_max_pending_bytes,
        help=(
            "HOST->DISK 水位淘汰共享的未结算字节上限，按协调 rank 的落盘 stride 计费（不累加其他 rank）；"
            "必须大于 0，超大单块允许独占提交。"
        ),
    )
    kv_cache_group.add_argument(
        "--memory_cache_max_descriptors_per_transfer_batch",
        env_name="MEMORY_CACHE_MAX_DESCRIPTORS_PER_TRANSFER_BATCH",
        bind_to=(kv_cache_config, "memory_cache_max_descriptors_per_transfer_batch"),
        type=int,
        default=32,
        help="各传输方向共用的最大 descriptor 批大小；Disk->Device 还受 staging 容量限制，Device->Disk 保留单项提交。",
    )
    kv_cache_group.add_argument(
        "--block_pool_frozen_abort_lower_ratio",
        env_name="BLOCK_POOL_FROZEN_ABORT_LOWER_RATIO",
        bind_to=(kv_cache_config, "block_pool_frozen_abort_lower_ratio"),
        type=_frozen_abort_ratio,
        default=0.3,
        help="单个 DEVICE/HOST/DISK pool 的冻结 block abort 阈值下限，默认 0.3。实际阈值在 [下限, 上限) 均匀采样，进程内固定；上下限相等时使用固定值。下限为 0 关闭保护，否则冻结占比严格超过实际阈值时 core。要求 0 <= 下限 <= 上限 <= 1；启动时配置。",
    )
    kv_cache_group.add_argument(
        "--block_tree_frozen_recovery_interval_ms",
        env_name="BLOCK_TREE_FROZEN_RECOVERY_INTERVAL_MS",
        bind_to=(kv_cache_config, "block_tree_frozen_recovery_interval_ms"),
        type=_frozen_recovery_interval_ms,
        default=1000,
        help="冻结任务恢复与完成记录清理的轮询间隔，单位毫秒，默认 1000；0 暂停两者，范围 [0, 2147483647]。"
        "原参与者均确认 buffer safe 或达到强制解冻超时后释放冻结引用。",
    )
    kv_cache_group.add_argument(
        "--block_tree_frozen_recovery_query_timeout_ms",
        env_name="BLOCK_TREE_FROZEN_RECOVERY_QUERY_TIMEOUT_MS",
        bind_to=(kv_cache_config, "block_tree_frozen_recovery_query_timeout_ms"),
        type=_frozen_recovery_query_timeout_ms,
        default=1000,
        help="单个冻结任务查询或一批完成记录清理的超时预算，单位毫秒，默认 1000；范围 [1, 2147483647]。"
        "查询失败或缺少安全证明时，在强制解冻超时前保留冻结引用。",
    )
    kv_cache_group.add_argument(
        "--block_tree_frozen_force_release_timeout_ms",
        env_name="BLOCK_TREE_FROZEN_FORCE_RELEASE_TIMEOUT_MS",
        bind_to=(kv_cache_config, "block_tree_frozen_force_release_timeout_ms"),
        type=_frozen_force_release_timeout_ms,
        default=60000,
        help="冻结任务强制解冻超时，单位毫秒，默认 60000（1 分钟）；0 关闭超时兜底，范围 [0, 2147483647]。"
        "启用恢复轮询时生效；超时后即使缺少 buffer safe 证明也释放冻结引用，不会取消底层 I/O。",
    )
    kv_cache_group.add_argument(
        "--block_pool_frozen_abort_upper_ratio",
        env_name="BLOCK_POOL_FROZEN_ABORT_UPPER_RATIO",
        bind_to=(kv_cache_config, "block_pool_frozen_abort_upper_ratio"),
        type=_frozen_abort_ratio,
        default=0.4,
        help="DEVICE/HOST/DISK pool 的冻结 block abort 阈值上限，默认 0.4，必须不小于 block_pool_frozen_abort_lower_ratio 且不超过 1。上下限不相等时实际阈值严格小于上限。",
    )
    kv_cache_group.add_argument(
        "--btc_transfer_engine_async",
        env_name="BTC_TRANSFER_ENGINE_ASYNC",
        bind_to=(kv_cache_config, "btc_transfer_engine_async"),
        type=str2bool,
        default=True,
        help="默认开启，按最终布局选择 WorkLoop，每方向数量由 block_tree_transfer_worker_count 控制；不支持的合法布局回退 legacy；设为 false 使用 legacy。",
    )
    kv_cache_group.add_argument(
        "--btc_crc_slot_count",
        env_name="BTC_CRC_SLOT_COUNT",
        bind_to=(kv_cache_config, "btc_crc_slot_count"),
        type=int,
        default=8,
        help=(
            "每个 WorkLoop 的独立 CRC service 在每个 device 上的 slot 数，默认 8；"
            "每 device 总数为 2 * block_tree_transfer_worker_count * btc_crc_slot_count。"
        ),
    )
    kv_cache_group.add_argument(
        "--block_tree_task_pool_size",
        env_name="BLOCK_TREE_TASK_POOL_SIZE",
        bind_to=(kv_cache_config, "block_tree_task_pool_size"),
        type=int,
        default=4,
        help="BlockTreeCache 共享业务任务池的线程数，默认 4，必须大于 0。",
    )
    kv_cache_group.add_argument(
        "--block_tree_transfer_worker_count",
        env_name="BLOCK_TREE_TRANSFER_WORKER_COUNT",
        bind_to=(kv_cache_config, "block_tree_transfer_worker_count"),
        type=int,
        default=2,
        help="每 rank 每方向的 TransferEngine 执行线程数；异步模式为 WorkLoop 数，legacy 为 worker 数，默认 2。",
    )
    kv_cache_group.add_argument(
        "--block_tree_business_queue_max_size",
        env_name="BLOCK_TREE_BUSINESS_QUEUE_MAX_SIZE",
        bind_to=(kv_cache_config, "block_tree_business_queue_max_size"),
        type=int,
        default=10000,
        help="BlockTreeCache 上层业务任务队列容量上限。",
    )
    kv_cache_group.add_argument(
        "--block_tree_transfer_queue_max_size",
        env_name="BLOCK_TREE_TRANSFER_QUEUE_MAX_SIZE",
        bind_to=(kv_cache_config, "block_tree_transfer_queue_max_size"),
        type=int,
        default=10000,
        help=(
            "每方向传输总容量：旧模式限制排队任务；异步按 worker 数静态分配驻留 batch 额度，"
            "要求 Q >= worker_count。配额不能跨 loop 借用。"
        ),
    )
    for tier, low, high in (
        ("device", 0.82, 0.90),
        ("memory", 0.90, 0.94),
        ("disk", 0.92, 0.97),
    ):
        for boundary, default in (("low", low), ("high", high)):
            name = f"block_tree_{tier}_evict_{boundary}_watermark_ratio"
            kv_cache_group.add_argument(
                f"--{name}",
                env_name=name.upper(),
                bind_to=(kv_cache_config, name),
                type=float,
                default=default,
                help=f"BlockTreeCache {tier} 淘汰水位 {boundary} 比例。",
            )
            full_name = f"block_tree_full_{tier}_evict_{boundary}_watermark_ratio"
            kv_cache_group.add_argument(
                f"--{full_name}",
                env_name=full_name.upper(),
                bind_to=(kv_cache_config, full_name),
                type=float,
                default=-1.0,
                help=f"BlockTreeCache FULL {tier} 淘汰水位 {boundary} 比例。"
                "low/high 均为 -1 时继承共享水位；"
                "否则需满足 0 < low < high <= 1。",
            )

    kv_cache_group.add_argument(
        "--block_tree_full_prefix_scan_interval_ms",
        env_name="BLOCK_TREE_FULL_PREFIX_SCAN_INTERVAL_MS",
        bind_to=(kv_cache_config, "block_tree_full_prefix_scan_interval_ms"),
        type=int,
        default=30000,
        help="BlockTreeCache FULL 前缀异常扫描批次间隔，单位毫秒；默认 30000（30 秒），"
        "0 表示关闭且不创建线程，非 0 时必须不小于 1000。仅非 FFN 服务的 TP rank 0 执行扫描。"
        "单批扫描节点数和单轮明细上限由 scanner 内部常量固定，不可配置。",
    )

    # KVCM storage backend configuration arguments
    kv_cache_group.add_argument(
        "--kvcm_enable_vipserver",
        env_name="RECO_ENABLE_VIPSERVER",
        bind_to=(kv_cache_config, "kvcm_enable_vipserver"),
        type=str2bool,
        default=False,
        help="是否启用kvcm的VIPServer",
    )
    kv_cache_group.add_argument(
        "--kvcm_vipserver_domain",
        env_name="RECO_VIPSERVER_DOMAIN",
        bind_to=(kv_cache_config, "kvcm_vipserver_domain"),
        type=str,
        default="",
        help="kvcm VIPServer域名",
    )
    kv_cache_group.add_argument(
        "--kvcm_server_address",
        env_name="RECO_SERVER_ADDRESS",
        bind_to=(kv_cache_config, "kvcm_server_address"),
        type=str,
        default="",
        help="kvcm server地址",
    )
    kv_cache_group.add_argument(
        "--kvcm_instance_group",
        env_name="RECO_INSTANCE_GROUP",
        bind_to=(kv_cache_config, "kvcm_instance_group"),
        type=str,
        default="default",
        help="instance_group名称",
    )
    kv_cache_group.add_argument(
        "--kvcm_task_timeout_ms",
        env_name="KVCM_TASK_TIMEOUT_MS",
        bind_to=(kv_cache_config, "kvcm_task_timeout_ms"),
        type=int,
        default=20000,
        help="Remote读写整体任务超时预算（毫秒，包含排队）",
    )
    kv_cache_group.add_argument(
        "--kvcm_read_backend_type",
        env_name="KVCM_READ_BACKEND_TYPE",
        bind_to=(kv_cache_config, "kvcm_read_backend_type"),
        type=int,
        default=0,
        help="Single KVCM backend: 0=normal match, 1=3fs, 2=mooncake, 3=pace, 4=file, 5=vcns3fs",
    )
    kv_cache_group.add_argument(
        "--kvcm_min_replica_count",
        env_name="KVCM_MIN_REPLICA_COUNT",
        bind_to=(kv_cache_config, "kvcm_min_replica_count"),
        type=int,
        default=0,
        help="Minimum readable replicas before StartWrite skips a key; 0 means 1",
    )
    kv_cache_group.add_argument(
        "--kvcm_meta_channel_retry_time",
        env_name="RECO_META_CHANNEL_RETRY_TIME",
        bind_to=(kv_cache_config, "kvcm_meta_channel_retry_time"),
        type=int,
        default=3,
        help="grpc重试次数",
    )
    kv_cache_group.add_argument(
        "--kvcm_meta_channel_connection_timeout",
        env_name="RECO_META_CHANNEL_CONNECTION_TIMEOUT",
        bind_to=(kv_cache_config, "kvcm_meta_channel_connection_timeout"),
        type=int,
        default=6000,
        help="超时时间",
    )
    kv_cache_group.add_argument(
        "--kvcm_meta_channel_call_timeout",
        env_name="RECO_META_CHANNEL_CALL_TIMEOUT",
        bind_to=(kv_cache_config, "kvcm_meta_channel_call_timeout"),
        type=int,
        default=1500,
        help="超时时间",
    )
    kv_cache_group.add_argument(
        "--kvcm_storage_thread_num",
        env_name="RECO_STORAGE_THREAD_NUM",
        bind_to=(kv_cache_config, "kvcm_storage_thread_num"),
        type=int,
        default=16,
        help="KVCM SDK 任务池线程数。多 rank 普通 remote 搬运在每个 rank 使用独立的 RTP 读池和写池，与每个 TransferClient 的 SDK 池共用此线程数。",
    )
    kv_cache_group.add_argument(
        "--kvcm_storage_queue_size",
        env_name="RECO_STORAGE_QUEUE_SIZE",
        bind_to=(kv_cache_config, "kvcm_storage_queue_size"),
        type=int,
        default=2000,
        help="kvcm SdkWrapper中线程池队列大小",
    )
    kv_cache_group.add_argument(
        "--kvcm_put_timeout_ms",
        env_name="RECO_PUT_TIMEOUT_MS",
        bind_to=(kv_cache_config, "kvcm_put_timeout_ms"),
        type=int,
        default=12000,
        help="PUT操作超时时间（毫秒）",
    )
    kv_cache_group.add_argument(
        "--kvcm_get_timeout_ms",
        env_name="RECO_GET_TIMEOUT_MS",
        bind_to=(kv_cache_config, "kvcm_get_timeout_ms"),
        type=int,
        default=12000,
        help="GET操作超时时间（毫秒）",
    )
    kv_cache_group.add_argument(
        "--kvcm_model_sdk_config",
        env_name="RECO_MODEL_SDK_CONFIG",
        bind_to=(kv_cache_config, "kvcm_model_sdk_config"),
        type=str,
        default='[{"type":"local","sdk_log_level":"DEBUG"}]',
        help="SDK 配置",
    )
    kv_cache_group.add_argument(
        "--kvcm_model_user_data",
        env_name="RECO_MODEL_USER_DATA",
        bind_to=(kv_cache_config, "kvcm_model_user_data"),
        type=str,
        default="",
        help="模型用户数据",
    )
    kv_cache_group.add_argument(
        "--kvcm_model_extra_info",
        env_name="RECO_MODEL_EXTRA_INFO",
        bind_to=(kv_cache_config, "kvcm_model_extra_info"),
        type=str,
        default="",
        help="模型额外信息",
    )
    kv_cache_group.add_argument(
        "--kvcm_instance_id_salt",
        env_name="RECO_INSTANCE_ID_SALT",
        bind_to=(kv_cache_config, "kvcm_instance_id_salt"),
        type=str,
        default="",
        help="实例 ID salt值",
    )
    kv_cache_group.add_argument(
        "--kvcm_asyncwrapper_thread_num",
        env_name="RECO_ASYNCWRAPPER_THREAD_NUM",
        bind_to=(kv_cache_config, "kvcm_asyncwrapper_thread_num"),
        type=int,
        default=16,
        help="Remote Cache 读写共用的业务线程数，独立于 BTC。单 rank 本地搬运池使用相同的线程数。",
    )
    kv_cache_group.add_argument(
        "--kvcm_asyncwrapper_queue_size",
        env_name="RECO_ASYNCWRAPPER_QUEUE_SIZE",
        bind_to=(kv_cache_config, "kvcm_asyncwrapper_queue_size"),
        type=int,
        default=10000,
        help="Remote Cache 业务队列容量，另为读任务预留 64 个位置。各 RTP 搬运池也用此值配置队列容量。0 表示不限长度。",
    )
    kv_cache_group.add_argument(
        "--kvcm_get_broadcast_timeout",
        env_name="RECO_GET_BROADCAST_TIMEOUT",
        bind_to=(kv_cache_config, "kvcm_get_broadcast_timeout"),
        type=int,
        default=15000,
        help="兼容旧参数；BTC remote GET广播使用整体任务剩余预算",
    )
    kv_cache_group.add_argument(
        "--kvcm_put_broadcast_timeout",
        env_name="RECO_PUT_BROADCAST_TIMEOUT",
        bind_to=(kv_cache_config, "kvcm_put_broadcast_timeout"),
        type=int,
        default=15000,
        help="兼容旧参数；BTC remote PUT广播使用整体任务剩余预算",
    )
    kv_cache_group.add_argument(
        "--kvcm_client_config",
        env_name="RECO_CLIENT_CONFIG",
        bind_to=(kv_cache_config, "kvcm_client_config"),
        type=str,
        default="",
    )
    kv_cache_group.add_argument(
        "--dsv4_fixed_pool_blocks",
        env_name="DSV4_FIXED_POOL_BLOCKS",
        bind_to=(kv_cache_config, "dsv4_fixed_pool_blocks"),
        type=int,
        default=0,
        help="DSV4 固定池 block 数。>0 时用于 INDEXER_STATE/CSA_STATE/HCA_STATE/SWA_KV 四个 pool；"
        "不配置或配置为 0 时，这四个 pool 使用通用池配置或自动计算 block 数，并保持一致。",
    )
    kv_cache_group.add_argument(
        "--dsv41_decoder_swa_pool_blocks",
        env_name="DSV41_DECODER_SWA_POOL_BLOCKS",
        bind_to=(kv_cache_config, "dsv41_decoder_swa_pool_blocks"),
        type=_decoder_pool_blocks,
        default=0,
        help="V4.1 decoder_swa_kv 物理 block 数（含 block 0）；0 不覆盖，正值优先于 DSV4_FIXED_POOL_BLOCKS。",
    )
    kv_cache_group.add_argument(
        "--dsv4_hca_state_pool_blocks",
        env_name="DSV4_HCA_STATE_POOL_BLOCKS",
        bind_to=(kv_cache_config, "dsv4_hca_state_pool_blocks"),
        type=int,
        default=0,
        help="DSV4 HCA_STATE pool 单独 block 数。>0 时仅覆盖 HCA_STATE；"
        "不配置或配置为 0 时，HCA_STATE 跟随 DSV4_FIXED_POOL_BLOCKS 或通用池配置/自动计算 block 数。",
    )
    kv_cache_group.add_argument(
        "--dsv4_fixed_pool_use_memory",
        env_name="DSV4_FIXED_POOL_USE_MEMORY",
        bind_to=(kv_cache_config, "dsv4_fixed_pool_use_memory"),
        type=str2bool,
        default=False,
        help="DSV4 固定池（INDEXER_STATE/CSA_STATE/HCA_STATE/SWA_KV）是否使用 pinned CPU memory。False 表示继续使用 GPU memory。",
    )
