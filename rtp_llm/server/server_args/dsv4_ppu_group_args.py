"""Registered CLI/env pairs for configurable PPU execution paths."""

import argparse


def _nonnegative(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from error
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return str(number)


def init_dsv4_ppu_group_args(parser, config):
    group = parser.add_argument_group("DeepSeek V4 PPU execution")
    group.add_argument(
        "--dsv4_ppu_decode_attn_profile",
        env_name="DSV4_PPU_DECODE_ATTN_PROFILE",
        bind_to=(config, "dsv4_ppu_decode_attn_profile"),
        type=str,
        default=None,
        choices=["auto", "large_ep_full"],
        help="Decode attention tile profile; large_ep_full requires EP16/32 TP1.",
    )
    group.add_argument(
        "--dsv4_ppu_decode_moe_backend",
        env_name="DSV4_PPU_DECODE_MOE_BACKEND",
        bind_to=(config, "dsv4_ppu_decode_moe_backend"),
        type=str,
        default=None,
        choices=["deepep", "megamoe"],
        help="Decode routed expert backend.",
    )
    group.add_argument(
        "--dsv4_chunk_tokens",
        env_name="DSV4_CHUNK_TOKENS",
        bind_to=(config, "dsv4_chunk_tokens"),
        type=_nonnegative,
        default=None,
        help="Global PPU chunk override; zero disables chunking.",
    )
