import argparse

from rtp_llm.server.server_args.util import str2bool


def _positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"must be a positive integer, got {value!r}"
        ) from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return parsed


def init_quantization_group_args(parser, quantization_config):
    ##############################################################################################################
    # Quantization Configuration
    ##############################################################################################################
    quantization_group = parser.add_argument_group("Quantization Configuration")
    quantization_group.add_argument(
        "--int8_mode",
        env_name="INT8_MODE",
        bind_to=(quantization_config, "int8_mode"),
        type=int,
        default=0,
        help="权重类型是否使用int8模式",
    )
    quantization_group.add_argument(
        "--quantization",
        env_name="QUANTIZATION",
        bind_to=(quantization_config, "quantization"),
        type=str,
        default=None,
        help="",
    )
    quantization_group.add_argument(
        "--w8a8_quant_chunk_rows",
        env_name="W8A8_QUANT_CHUNK_ROWS",
        bind_to=(quantization_config, "w8a8_quant_chunk_rows"),
        type=_positive_int,
        default=1024,
        help="Rows loaded per W8A8 online quantization chunk.",
    )
    quantization_group.add_argument(
        "--quantize_lm_head_fp8",
        env_name="QUANTIZE_LM_HEAD_FP8",
        bind_to=(quantization_config, "quantize_lm_head_fp8"),
        type=str2bool,
        default=False,
        help=(
            "Quantize target lm_head weight to rowwise FP8 at executor initialization "
            "when enable_fp32_lm_head is False and role_type is not PREFILL."
        ),
    )
