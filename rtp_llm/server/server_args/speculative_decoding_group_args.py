from rtp_llm.server.server_args.util import str2bool


def init_speculative_decoding_group_args(parser, sp_config):
    ##############################################################################################################
    # 投机采样配置
    ##############################################################################################################
    speculative_decoding_group = parser.add_argument_group("投机采样")
    speculative_decoding_group.add_argument(
        "--sp_model_type",
        env_name="SP_MODEL_TYPE",
        bind_to=(sp_config, "model_type"),
        type=str,
        default="",
        help='指定 speculative decoding 的草稿模型类型。例如："mixtbstars-mtp", "deepseek-v3-mtp"。',
    )

    speculative_decoding_group.add_argument(
        "--sp_type",
        env_name="SP_TYPE",
        bind_to=(sp_config, "type"),
        type=str,
        default="",
        help='控制 speculative decoding 类型，例如 "mtp"、"eagle"、"dspark" 或 "dflash"。',
    )

    speculative_decoding_group.add_argument(
        "--tree_decode_config",
        env_name="TREE_DECODE_CONFIG",
        bind_to=(sp_config, "tree_decode_config"),
        type=str,
        default="",
        help="Tree decode的配置文件名，定义了从前缀词到候选Token的映射。",
    )
    speculative_decoding_group.add_argument(
        "--sp_act_type",
        env_name="SP_ACT_TYPE",
        type=str,
        default=None,
        help="小模型的计算使用的类型",
    )
    speculative_decoding_group.add_argument(
        "--sp_quantization",
        env_name="SP_QUANTIZATION",
        bind_to=(sp_config, "quantization"),
        type=str,
        default=None,
        help="",
    )
    speculative_decoding_group.add_argument(
        "--sp_checkpoint_path",
        env_name="SP_CHECKPOINT_PATH",
        bind_to=(sp_config, "checkpoint_path"),
        type=str,
        default=None,
        help="",
    )

    speculative_decoding_group.add_argument(
        "--gen_num_per_cycle",
        env_name="GEN_NUM_PER_CIRCLE",
        bind_to=(sp_config, "gen_num_per_cycle"),
        type=int,
        default=1,
        help="每一轮 speculative execution（推测式生成）中，最多生成多少个 token。",
    )

    speculative_decoding_group.add_argument(
        "--sp_dynamic_k_schedule",
        env_name="SP_DYNAMIC_K_SCHEDULE",
        bind_to=(sp_config, "dynamic_k_schedule"),
        type=str,
        default="",
        help='按 batch size 自适应调整每轮 draft 步数 K 的分层调度配置（如 "4:12,8:8,48:4"），'
        "其中每档 K 需不超过 --gen_num_per_cycle。",
    )

    speculative_decoding_group.add_argument(
        "--enable_merged_verify_draft_graph",
        env_name="ENABLE_MERGED_VERIFY_DRAFT_GRAPH",
        bind_to=(sp_config, "enable_merged_verify_draft_graph"),
        type=str2bool,
        default=True,
        help="是否启用贪心模式下 Target Verify + Prepare + Draft Prefill 融合执行 / 合并 CUDA Graph 路径。",
    )
