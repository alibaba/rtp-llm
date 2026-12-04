"""Qwen4 draft/target vocabulary-storage compatibility shared by both loaders."""

from enum import Enum


class MTPVocabPolicy(Enum):
    LOAD_SOURCE = "load_source"
    BORROW = "borrow"
    BORROW_SCALED_FP8 = "borrow_scaled_fp8"


def mtp_vocab_policy(target_config, draft_model_config):
    if draft_model_config._qwen4_mtp_use_dedicated_embeddings:
        raise ValueError(
            "qwen4_exp MTP cannot alias a checkpoint that requests dedicated "
            "draft embeddings"
        )

    if bool(target_config.enable_output_vocab_pruning) or bool(
        draft_model_config.enable_output_vocab_pruning
    ):
        raise ValueError(
            "qwen4_exp MTP cannot alias lm_head when output-vocab pruning is "
            "enabled on the target or draft"
        )
    compatible_pairs = (
        ("vocab_size", target_config.vocab_size, draft_model_config.vocab_size),
        ("hidden_size", target_config.hidden_size, draft_model_config.hidden_size),
        ("data_type", target_config.data_type, draft_model_config.data_type),
        (
            "enable_fp32_lm_head",
            target_config.enable_fp32_lm_head,
            draft_model_config.enable_fp32_lm_head,
        ),
        (
            "_qwen4_full_fp8_nvfp4",
            target_config._qwen4_full_fp8_nvfp4,
            draft_model_config._qwen4_full_fp8_nvfp4,
        ),
    )
    mismatches = [
        (name, target_value, draft_value)
        for name, target_value, draft_value in compatible_pairs
        if target_value != draft_value
    ]
    if mismatches:
        details = ", ".join(
            f"{name}={target_value!r}/{draft_value!r}"
            for name, target_value, draft_value in mismatches
        )
        raise ValueError(
            "qwen4_exp MTP cannot alias semantically incompatible target "
            f"weights: {details}"
        )
    target_storage = target_config._qwen4_dense_storage or "fp8"
    draft_storage = draft_model_config._qwen4_dense_storage or "fp8"
    mode = draft_model_config._qwen4_mtp_dense_storage_mode
    preserve_source = mode in ("source_bf16", "source_bf16_shared_vocab")
    if target_storage != draft_storage and not (
        preserve_source and target_storage == "fp8" and draft_storage == "source_bf16"
    ):
        raise ValueError("qwen4_exp MTP requires matching dense storage modes")
    target_vocab = (
        target_config._qwen4_vocab_storage
        if target_config._qwen4_vocab_storage is not None
        else target_storage
    )
    draft_vocab = (
        draft_model_config._qwen4_vocab_storage
        if draft_model_config._qwen4_vocab_storage is not None
        else draft_storage
    )
    if target_vocab != draft_vocab:
        if (
            mode == "source_bf16"
            and target_vocab == "fp8"
            and draft_vocab == "source_bf16"
        ):
            # Returning no aliases keeps the target owner untouched. The
            # existing loader reads the original BF16 vocabulary from the
            # target checkpoint keys declared above, without FP8 scales.
            return MTPVocabPolicy.LOAD_SOURCE
        raise ValueError("qwen4_exp MTP vocabulary storage is incompatible")
    if (
        target_config._qwen4_full_fp8_nvfp4 is True
        and target_vocab != "source_bf16"
    ):
        return MTPVocabPolicy.BORROW_SCALED_FP8
    return MTPVocabPolicy.BORROW
