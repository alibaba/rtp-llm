from rtp_llm.server.server_args.util import str2bool


def init_model_group_args(parser, model_args):
    ##############################################################################################################
    # Model Configuration
    ##############################################################################################################
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument(
        "--tokenizer_path",
        env_name="TOKENIZER_PATH",
        bind_to=(model_args, "tokenizer_path"),
        type=str,
        default="",
        help="分词器的路径",
    )
    model_group.add_argument(
        "--act_type",
        env_name="ACT_TYPE",
        bind_to=(model_args, "act_type"),
        type=str,
        default=None,
        help="计算使用的数据类型",
    )
    model_group.add_argument(
        "--task_type",
        env_name="TASK_TYPE",
        bind_to=(model_args, "task_type"),
        type=str,
        default=None,
        help="任务类型（将自动转换为枚举）",
    )
    model_group.add_argument(
        "--model_type",
        env_name="MODEL_TYPE",
        bind_to=(model_args, "model_type"),
        type=str,
        default=None,
        help="模型类型",
    )
    model_group.add_argument(
        "--checkpoint_path",
        env_name="CHECKPOINT_PATH",
        bind_to=(model_args, "ckpt_path"),
        type=str,
        help="Checkpoint路径",
    )
    model_group.add_argument(
        "--ptuning_path",
        env_name="PTUNING_PATH",
        bind_to=(model_args, "ptuning_path"),
        type=str,
        default="",
        help="PTuning路径",
    )
    model_group.add_argument(
        "--json_model_override_args",
        env_name="JSON_MODEL_OVERRIDE_ARGS",
        bind_to=(model_args, "json_model_override_args"),
        type=str,
        default="{}",
        help="A dictionary in JSON string format used to override default model configurations.",
    )
    model_group.add_argument(
        "--max_seq_len",
        env_name="MAX_SEQ_LEN",
        bind_to=(model_args, "max_seq_len"),
        type=int,
        default=None,
        help="最大序列长度",
    )
    model_group.add_argument(
        "--enable_fp32_lm_head",
        env_name="ENABLE_FP32_LM_HEAD",
        bind_to=(model_args, "enable_fp32_lm_head"),
        type=str2bool,
        default=None,
        help="是否将lm_head权重加载为fp32精度，默认为true",
    )
    model_group.add_argument(
        "--enable_output_vocab_pruning",
        env_name="ENABLE_OUTPUT_VOCAB_PRUNING",
        bind_to=(model_args, "enable_output_vocab_pruning"),
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help=(
            "Use output_tokens.json from the checkpoint directory to prune the "
            "LM head. All groups form one static union by default."
        ),
    )
    model_group.add_argument(
        "--enable_codebook_levels",
        env_name="ENABLE_CODEBOOK_LEVELS",
        bind_to=(model_args, "enable_codebook_levels"),
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help=(
            "Opt in to per-level codebook constraints for manifests with two or "
            "more groups. Requires output vocabulary pruning and an existing "
            "output_tokens.json. Each group restricts one generated position; "
            "max_new_tokens must equal the number of groups. EOS is forbidden "
            "in levels and engine EOS/stop-word early stopping is disabled. "
            "Flat and single-group manifests retain static-union behavior."
        ),
    )
