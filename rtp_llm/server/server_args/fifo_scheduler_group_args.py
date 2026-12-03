from rtp_llm.server.server_args.util import str2bool


def init_fifo_scheduler_group_args(parser, fifo_scheduler_config):
    ##############################################################################################################
    # FIFO 调度器配置
    ##############################################################################################################
    fifo_scheduler_group = parser.add_argument_group("FIFO Scheduler")

    fifo_scheduler_group.add_argument(
        "--max_context_batch_size",
        env_name="MAX_CONTEXT_BATCH_SIZE",
        bind_to=[(fifo_scheduler_config, "max_context_batch_size")],
        type=int,
        default=1,
        help="（设备参数）为设备参数设置的最大 context batch size，影响默认调度器的凑批决策。",
    )
    fifo_scheduler_group.add_argument(
        "--max_batch_tokens_size",
        env_name="MAX_BATCH_TOKENS_SIZE",
        bind_to=[(fifo_scheduler_config, "max_batch_tokens_size")],
        type=int,
        default=0,
        help="最大 batch tokens 大小。",
    )
    fifo_scheduler_group.add_argument(
        "--max_batch_tokens_without_cache",
        env_name="MAX_BATCH_TOKENS_WITHOUT_CACHE",
        bind_to=[(fifo_scheduler_config, "max_batch_tokens_without_cache")],
        type=int,
        default=0,
        help=(
            "实际进入单轮 forward 的 prefill token 软上限，不含 KV cache prefix 和 loading/waiting 请求；"
            "CP 按 Zigzag padding 后计数，"
            "保留越界 stream、停止加入后续执行 stream，但仍处理其错误状态；<=0 表示不限制。"
        ),
    )
    fifo_scheduler_group.add_argument(
        "--max_batch_kv_len",
        env_name="MAX_BATCH_KV_LEN",
        bind_to=[(fifo_scheduler_config, "max_batch_kv_len")],
        type=int,
        default=0,
        help=(
            "Prefill单轮凑批的完整KV token总量上限。0表示关闭并保留"
            "MAX_BATCH_TOKENS_SIZE的原有语义；大于0时同时限制sum(KV)和sum(q)。"
            "仅适用于默认FIFO调度器，不适用于BatchDecodeScheduler或PDFusionRatioScheduler。"
        ),
    )

    fifo_scheduler_group.add_argument(
        "--pdfusion_scheduler_mode",
        env_name="PDFUSION_SCHEDULER_MODE",
        bind_to=[(fifo_scheduler_config, "pdfusion_scheduler_mode")],
        type=str,
        choices=["", "ratio"],
        default="",
        help="PDFUSION 调度器选择。默认空字符串使用 decode-first FIFO 调度；显式设置为 'ratio' 时启用 "
        "PDFusionRatioScheduler，并使用 decode_prefill_ratio 控制 prefill/decode 轮次比例。",
    )
    fifo_scheduler_group.add_argument(
        "--decode_prefill_ratio",
        env_name="DECODE_PREFILL_RATIO",
        bind_to=[(fifo_scheduler_config, "decode_prefill_ratio")],
        type=str,
        default="1",
        help="PDFusionRatioScheduler 的 decode:prefill 轮数比字符串。仅当 pdfusion_scheduler_mode='ratio' 生效；"
        "'0' = 有 waiting stream 时优先尝试 prefill；默认 '1' 严格交替；'N' = 1 轮 prefill 后 N 轮 decode；"
        "'1/X' = X 轮 prefill 后 1 轮 decode。非法值回退为 '1'。",
    )
    fifo_scheduler_group.add_argument(
        "--cp_force_single_prefill",
        env_name="CP_FORCE_SINGLE_PREFILL",
        bind_to=[(fifo_scheduler_config, "cp_force_single_prefill")],
        type=str2bool,
        default=True,
        help="CP prefill 开启时是否强制每轮只调度一个 prefill 请求。",
    )
    fifo_scheduler_group.add_argument(
        "--force_single_prefill",
        env_name="FORCE_SINGLE_PREFILL",
        bind_to=[(fifo_scheduler_config, "force_single_prefill")],
        type=str2bool,
        default=False,
        help=(
            "每个 prefill forward 最多只跑一个请求（prefill 独占），批总 token 数 = 请求自身长度。"
        ),
    )
    fifo_scheduler_group.add_argument(
        "--max_inited_kv_cache_streams",
        env_name="MAX_INITED_KV_CACHE_STREAMS",
        bind_to=[(fifo_scheduler_config, "max_inited_kv_cache_streams")],
        type=int,
        default=0,
        help="FIFO 中已初始化 KV cache block 的 stream 数上限，0 表示不限制。",
    )
    fifo_scheduler_group.add_argument(
        "--prefill_chunk_size",
        env_name="PREFILL_CHUNK_SIZE",
        bind_to=[(fifo_scheduler_config, "prefill_chunk_size")],
        type=int,
        default=0,
        help="chunked prefill 单次 PREFILL forward 的总 token 预算，由所有真实 context row 共享。"
        ">0 时启用，并自动按 KV cache block 大小对齐。"
        "仅支持 PREFILL / PDFUSION 角色，支持普通 attention、MLA 和 hybrid 的分块调度。"
        "多返回序列时，若预算小于 num_return_sequences×seq_size_per_block，"
        "且缓存复用后的剩余输入大于预算//num_return_sequences，请求将在调度时以 INVALID_PARAMS 拒绝。"
        "请增大 prefill_chunk_size 或减小 num_return_sequences；预算建议至少为最大返回序列数×seq_size_per_block。"
        "使用 force_batch、beam、logits、loss、hidden_states、all_probs 或多模态输入的请求将被拒绝。",
    )
    fifo_scheduler_group.add_argument(
        "--adaptive_prefill_chunk_size",
        bind_to=[(fifo_scheduler_config, "adaptive_prefill_chunk_size")],
        type=str2bool,
        default=True,
        help="是否在 pdfusion_scheduler_mode='ratio' 且 prefill_chunk_size>0 时，"
        "根据活跃 decode batch size (B_dec) 动态缩放 prefill chunk 预算"
        "（B_dec==0 放大至 32768；B_dec>0 收缩至 8192/4096/2048 且保留候选流"
        " num_return_sequences×seq_size_per_block 下界至多为 prefill_chunk_size）"
        "与高并发 decode:prefill 轮次比；设为 false 可关闭自适应缩放。",
    )
