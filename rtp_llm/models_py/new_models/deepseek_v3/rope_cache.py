"""Build the shared MLA runtime cache from checkpoint and serving settings."""

import torch

from rtp_llm.config.deepseek_yarn import (
    checkpoint_rope_theta,
    resolve_yarn_parameters,
    validate_yarn_parameters,
)

from .rotary_embedding import DeepseekV3RotaryEmbedding, DeepseekV3YarnRotaryEmbedding


def build_rope_cache(
    config_json: dict,
    max_seq_len: int,
    device: torch.device,
    *,
    model_config=None,
) -> torch.Tensor:
    """Build RoPE cos/sin cache with any finalized serving YaRN override.

    Returns [cos|sin] concatenated, shape [max_seq_len, rope_head_dim], float32.
    """
    attn_config = (
        (model_config["attn_config"] if "attn_config" in model_config else None)
        if type(model_config) is dict
        else model_config.attn_config
        if model_config is not None
        else None
    )
    rope = (
        (attn_config["rope_config"] if "rope_config" in attn_config else None)
        if type(attn_config) is dict
        else attn_config.rope_config
        if attn_config is not None
        else None
    )
    rope_base = (
        (rope["base"] if "base" in rope else 10000)
        if type(rope) is dict
        else rope.base
        if rope is not None
        else 10000
    )
    rope_theta = checkpoint_rope_theta(config_json, rope_base)
    rope_head_dim = (
        config_json["qk_rope_head_dim"]
        if "qk_rope_head_dim" in config_json
        else (
            config_json["rope_head_dim"] if "rope_head_dim" in config_json else None
        )
    )
    if (
        type(rope_head_dim) is not int
        or rope_head_dim <= 0
        or rope_head_dim % 2
    ):
        raise ValueError(
            "DeepSeek RoPE head dimension must be a positive even integer, "
            f"got {rope_head_dim!r}"
        )

    yarn_parameters = resolve_yarn_parameters(config_json)
    if rope is not None:
        from rtp_llm.ops import RopeStyle

        # DeepSeek normally leaves the native style as No and supplies the
        # cache explicitly. A serving YaRN override sets the native style and
        # these four fields *after* checkpoint config parsing. Keep the
        # checkpoint's DeepSeek-specific magnitude coefficients (also for
        # modern rope_parameters), just as the original weight owner did.
        if rope.style == RopeStyle.Yarn:
            checkpoint_yarn = yarn_parameters or {
                "mscale": model_config.deepseek_rope_mscale,
                "mscale_all_dim": model_config.deepseek_mscale_all_dim,
            }
            yarn_parameters = validate_yarn_parameters(
                {
                    **checkpoint_yarn,
                    "factor": rope.scale,
                    "original_max_position_embeddings": rope.max_pos,
                    "beta_slow": rope.factor1,
                    "beta_fast": rope.factor2,
                }
            )

    if yarn_parameters is None:
        rotary_emb = DeepseekV3RotaryEmbedding(
            dim=rope_head_dim,
            max_position_embeddings=max_seq_len,
            base=rope_theta,
            device=device,
        )
    else:
        # Match the legacy loader's CPU sin/cos evaluation exactly, then move
        # the finished cache to CUDA before the indexer captures its reference.
        rotary_emb = DeepseekV3YarnRotaryEmbedding(
            rope_head_dim,
            max_seq_len,
            rope_theta,
            scaling_factor=yarn_parameters["factor"],
            original_max_position_embeddings=yarn_parameters[
                "original_max_position_embeddings"
            ],
            beta_fast=float(
                yarn_parameters["beta_fast"] if "beta_fast" in yarn_parameters else 32
            ),
            beta_slow=float(
                yarn_parameters["beta_slow"] if "beta_slow" in yarn_parameters else 1
            ),
            mscale=yarn_parameters["mscale"],
            mscale_all_dim=yarn_parameters["mscale_all_dim"],
        )

    half_rope_dim = rope_head_dim // 2
    cos_cache = rotary_emb.cos_cached[:, :half_rope_dim]
    sin_cache = rotary_emb.sin_cached[:, :half_rope_dim]
    return (
        torch.cat([cos_cache, sin_cache], dim=-1)
        .contiguous()
        .to(device=device, dtype=torch.float32)
    )
