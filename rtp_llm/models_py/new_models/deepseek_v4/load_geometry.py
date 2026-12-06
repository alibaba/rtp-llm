"""Check that the weight reader and the existing V4 runtime use the same ranks."""

import sys
from contextlib import nullcontext

import torch

from rtp_llm.models_py.downstream_heads import needs_generation_projection
from rtp_llm.models_py.expert_placement import expert_placement_for_layer
from rtp_llm.models_py.layers.embedding import ParallelLMHead, output_vocab_head_kwargs


_DSV41_TRANSFORMER_MODULE = "rtp_llm.models_py.modules.dsv41.transformer"


def _is_v41_args(args) -> bool:
    dsv41_transformer = (
        sys.modules[_DSV41_TRANSFORMER_MODULE]
        if _DSV41_TRANSFORMER_MODULE in sys.modules
        else None
    )
    return dsv41_transformer is not None and issubclass(
        type(args), dsv41_transformer.V4Args
    )


def configure_lm_head(args, model_config, load_config):
    model_type = (
        (model_config["model_type"] if "model_type" in model_config else None)
        if type(model_config) is dict
        else model_config.model_type
    )
    args.needs_lm_head = model_type not in (
        "deepseek_v4", "deepseek_v41",
    ) or needs_generation_projection(model_config)
    args.lm_head_tp_size = load_config.lm_head_tp_size
    args.lm_head_tp_rank = load_config.lm_head_tp_rank
    args.output_head_options = output_vocab_head_kwargs(model_config)
    args.borrowed_parameter_paths = load_config.borrowed_parameter_paths


def vocabulary_allocation(args, name):
    """A validated loan replaces this leaf before loading; only its metadata is needed."""
    if name in args.borrowed_parameter_paths:
        return torch.device("meta")
    return nullcontext()


def make_lm_head(args, dtype):
    if not args.needs_lm_head:
        return None
    # The legacy head bypasses splitting only when head TP, DP and EP are
    # all one. Under CP, head TP can differ from attention TP.
    return ParallelLMHead(
        args.vocab_size,
        args.dim,
        tp_size=args.lm_head_tp_size,
        tp_rank=args.lm_head_tp_rank,
        params_dtype=dtype,
        tp_pad8=max(args.lm_head_tp_size, args.dp_size, args.ep_size) > 1,
        **args.output_head_options,
    )


def _eplb_enabled(model_config) -> bool:
    eplb_config = (
        (model_config["eplb_config"] if "eplb_config" in model_config else None)
        if type(model_config) is dict
        else model_config.eplb_config
    )
    if eplb_config is None:
        return False
    if type(eplb_config) is dict:
        enabled = (
            eplb_config["enable_eplb"] if "enable_eplb" in eplb_config else False
        )
    else:
        enabled = eplb_config.enable_eplb
    if callable(enabled):
        enabled = enabled()
    if type(enabled) is not bool:
        raise TypeError("eplb_config.enable_eplb must be a bool")
    return enabled


def validate_v4_static_placement(args, model_config, load_config):
    args.eplb_enabled = False
    # No routed FFN exists on a commit-only DSpARK worker.
    if args.commit_only:
        return
    # V4.1's runtime args carry only the logical count; read the requested
    # physical count from the service config, not from an executor default.
    physical = None if _is_v41_args(args) else args.n_physical_experts
    if physical is None:
        physical = model_config.eplb_config.phy_exp_num(args.n_routed_experts)
    if physical != args.n_routed_experts:
        # Matches _CudaFp8Fp4Strategy.check_conditions. Reject before any
        # attention/expert parameter is allocated or checkpoint file staged.
        raise ValueError("V4 FP8_FP4 executor does not support redundant experts")
    args.eplb_enabled = _eplb_enabled(model_config)
    phy2log_path = (
        (model_config["phy2log_path"] if "phy2log_path" in model_config else None)
        if type(model_config) is dict
        else model_config.phy2log_path
    )
    if not phy2log_path:
        return
    for layer in range(args.n_layers):
        placement = expert_placement_for_layer(
            model_config,
            layer_index=layer,
            logical_expert_count=args.n_routed_experts,
            ep_size=load_config.ep_size,
            ep_rank=load_config.ep_rank,
            parallelism_config=load_config.parallelism_config,
        )
        # The FP8_FP4 gate sends logical IDs directly to the executor, whose
        # packed slots are rank-contiguous. Allowing a nonidentity file here
        # can silently execute the wrong expert, even if every rank loads the
        # correct number of tensors and the placement adds no redundant slots.
        if not placement.is_identity:
            raise ValueError(
                f"V4 FP8_FP4 layer {layer} requires identity phy2log placement"
            )


def validate_load_groups(args, load_config):
    # CP reuses the physical TP group. The native runtime resolves attention
    # to TP=1 in that case: slicing the Q/O heads by physical TP here would
    # silently produce different checkpoint weights than the forward assumes.
    # Likewise the EP rank used by FST routing must own the same experts as
    # the executor, or a load can silently omit parameters.
    for label, runtime, reader in (
        (
            "attention",
            (args.tp_size, args.tp_rank),
            (load_config.attn_tp_size, load_config.attn_tp_rank),
        ),
        (
            "expert",
            (args.ep_size, args.ep_rank),
            (load_config.ep_size, load_config.ep_rank),
        ),
    ):
        if runtime != reader:
            raise ValueError(
                f"V4 {label} rank mismatch: runtime={runtime}, loader={reader}"
            )
