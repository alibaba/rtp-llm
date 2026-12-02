import argparse

from rtp_llm.cpp.cache.block_tree_cache.integration.rtp_llm.btc_args import register_btc_args
from rtp_llm.server.server_args.util import str2bool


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
    if not 1 <= interval <= 2**31 - 1:
        raise argparse.ArgumentTypeError(
            "snapshot interval must be in [1, 2**31-1] milliseconds"
        )
    return interval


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


def init_kv_cache_group_args(parser, kv_cache_config):
    ##############################################################################################################
    # KV Cache 相关配置
    ##############################################################################################################
    kv_cache_group = parser.add_argument_group("KVCache")
    kv_cache_group.add_argument(
        "--enable_crc",
        env_name="ENABLE_CRC",
        bind_to=(kv_cache_config, "enable_crc"),
        type=str2bool,
        default=True,
        help="本地 HOST/DISK KV cache 默认使用 CUDA13 CRC 校验。当前构建不支持 CRC 或关闭时，使用普通拷贝。",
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
        "--enable_device_cache",
        env_name="ENABLE_DEVICE_CACHE",
        bind_to=(kv_cache_config, "enable_device_cache"),
        type=str2bool,
        default=True,
        help="控制是否启用显存 KV cache（L1），默认开启。启用 L2 或 L3 时必须开启 L1。",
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
        default=300000,
        help="KVCM 全量快照采集间隔（毫秒），默认 300000（5 分钟）；非正数禁用数据上报，保留 remote 控制心跳；未启用 remote 时必须为正数。",
    )
    kv_cache_group.add_argument(
        "--kv_cache_event_instance_id",
        env_name="KV_CACHE_EVENT_INSTANCE_ID",
        bind_to=(kv_cache_config, "kv_cache_event_instance_id"),
        type=str,
        default="",
        help="稳定的 KVCM 事件实例 ID，默认取 SPECTRUM_DEPLOYMENT_NAME 或 DEPLOYMENT_NAME。",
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
        help="参与 reuse cache 的 Linear/SWA group 在 prefill 分配的尾部 block 数，至少保留该组 active_tail_blocks，再按实际 block 数截断；命中的复用状态单独保留；默认全保留。未参与复用的 group 和 decode 使用原有 active tail 策略。",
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
        "--enable_linear_cache_reclaim",
        env_name="ENABLE_LINEAR_CACHE_RECLAIM",
        bind_to=(kv_cache_config, "enable_linear_cache_reclaim"),
        type=str2bool,
        default=False,
        help=(
            "回收运行中请求不再读取的历史 Linear Attention state，默认关闭；"
            "首版用于声明该能力模型的单序列、非 PD 请求；保留活动状态和推测回滚所需状态。"
            "开启后符合条件的请求在 decode 期间保留整段 Linear 历史并按已提交水位退役"
            "（未开启或不符合条件的请求与基线一致，按 active tail 折叠）。"
        ),
    )
    kv_cache_group.add_argument(
        "--kv_cache_pool_block_weights",
        env_name="KV_CACHE_POOL_BLOCK_WEIGHTS",
        bind_to=(kv_cache_config, "kv_cache_pool_block_weights"),
        type=str,
        default="",
        help=(
            "按 cache group tag 设置 pool block 数量权重的 JSON 对象，权重为正整数；"
            "例如 {\"full\":8,\"linear\":1}。权重表示 block 数量比例而非显存比例，"
            "PP>1 时各 stage 只需包含本 stage 拥有的 tag，其余 tag 自动忽略；"
            "空字符串保持默认分配策略。"
        ),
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
    register_btc_args(kv_cache_group, kv_cache_config, str2bool)

    # KVCM storage backend configuration arguments
    kv_cache_group.add_argument(
        "--kvcm_server_address",
        env_name="RECO_SERVER_ADDRESS",
        bind_to=(kv_cache_config, "kvcm_server_address"),
        type=str,
        default="",
        help="KVCM Meta 地址。支持 host:RPC端口、vipserver://域名或裸 .vipserver 域名。",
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
        default=5000,
        help="Remote Cache 读写整体任务超时预算，包含排队，默认 5000 毫秒。",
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
        default=4,
        help="KVCM SDK 任务池线程数。多 rank 普通 remote 搬运在每个 rank 使用独立的 RTP 读池和写池，各用此线程数。",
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
