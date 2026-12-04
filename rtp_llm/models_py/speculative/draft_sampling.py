"""Consolidated Python draft sampling and Markov helpers.

Keep top-level imports free of mandatory CUDA/C++ runtime binaries so CPU unit
tests can validate all math formulas directly.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Tuple

import torch

from rtp_llm.models_py.speculative.draft_interface import DraftProposeOutputs

_MIN_DRAFT_TEMPERATURE = 1.0e-6


def sanitize_draft_temperatures(
    temperatures: Optional[torch.Tensor],
    do_sample: Optional[Any] = None,
    *,
    min_temp: float = _MIN_DRAFT_TEMPERATURE,
) -> Optional[torch.Tensor]:
    """Clamp/sanitize per-request draft sampling temperatures on device."""
    if temperatures is None:
        return None
    sanitized = temperatures.to(torch.float32)
    invalid = (~torch.isfinite(sanitized)) | (sanitized < 0.0)
    sanitized = torch.where(invalid, torch.ones_like(sanitized), sanitized)
    sanitized = sanitized.clamp_min(min_temp)
    if do_sample is None:
        return sanitized
    if type(do_sample) is bool:
        if not do_sample:
            return torch.full_like(sanitized, min_temp)
        return sanitized
    if torch.is_tensor(do_sample):
        mask = do_sample.to(device=sanitized.device, dtype=torch.bool)
        if mask.numel() == 1 and sanitized.ndim == 0:
            mask = mask.reshape(())
        elif sanitized.ndim == 1 and mask.ndim == 2 and mask.size(-1) == 1:
            mask = mask.squeeze(-1)
        elif (
            sanitized.ndim == 2 and mask.ndim == 1 and mask.numel() == sanitized.size(0)
        ):
            mask = mask.unsqueeze(-1)
        mask = torch.broadcast_to(mask, sanitized.shape)
        return torch.where(mask, sanitized, torch.full_like(sanitized, min_temp))
    return sanitized


def apply_logit_softcap(logits: torch.Tensor, softcap: float) -> torch.Tensor:
    """Apply Gemma-style tanh logit softcapping when ``softcap > 0``."""
    if softcap <= 0.0:
        return logits
    return torch.tanh(logits / float(softcap)) * float(softcap)


def apply_valid_vocab_mask(logits: torch.Tensor, valid_vocab_size: int) -> torch.Tensor:
    """Mask padding columns ``[valid_vocab_size:]`` to ``-inf`` in-place."""
    if valid_vocab_size > 0 and valid_vocab_size < logits.size(-1):
        logits[..., valid_vocab_size:] = float("-inf")
    return logits


def map_draft_to_target_tokens(
    tokens: torch.Tensor, d2t_map: Optional[torch.Tensor]
) -> torch.Tensor:
    """Map draft vocabulary token IDs to target vocabulary IDs via ``d2t_map``."""
    if d2t_map is None or tokens.numel() == 0:
        return tokens
    mapped = d2t_map.to(device=tokens.device, dtype=torch.long).index_select(
        0, tokens.reshape(-1).to(torch.long)
    )
    return mapped.reshape(tokens.shape).to(tokens.dtype)


def dflash_draft_probabilities(
    logits: torch.Tensor,
    *,
    stochastic: bool = True,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Compute exact draft probability distribution matching C++ ``dflashDraftProbabilities``."""
    if logits.dim() != 2 or logits.size(1) <= 0:
        raise ValueError(
            f"DFlash logits must be [tokens, vocab], got {tuple(logits.shape)}"
        )
    scores = logits.to(torch.float32)
    if not stochastic or temperature == 0.0:
        one_hot = torch.zeros_like(scores)
        return one_hot.scatter_(-1, scores.argmax(dim=-1, keepdim=True), 1.0)

    # Keep the exact 1e-6 floor from C++ SpeculativeSampler::dflashDraftProbabilities
    # so denormal/tiny temperatures cannot overflow scores / temperature into inf/NaN
    # and Python/C++ probabilities match exactly.
    eff_temp = (
        float(temperature) if math.isfinite(temperature) and temperature > 0.0 else 1.0
    )
    eff_temp = max(eff_temp, _MIN_DRAFT_TEMPERATURE)
    eff_k = int(top_k) if top_k > 0 else 0
    eff_p = float(top_p) if math.isfinite(top_p) and 0.0 < top_p <= 1.0 else 1.0

    scores = scores / eff_temp
    indices: Optional[torch.Tensor] = None
    if 0 < eff_k < scores.size(1):
        scores, indices = scores.topk(eff_k, dim=-1)

    probs = torch.softmax(scores, dim=-1)
    if eff_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        keep = (sorted_probs.cumsum(dim=-1) - sorted_probs) < eff_p
        sorted_probs = sorted_probs * keep
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True)

    if indices is not None:
        probs = torch.zeros(
            logits.shape, dtype=probs.dtype, device=probs.device
        ).scatter_(-1, indices, probs)
    return probs


def _expand_row_sampling_param(
    value: Optional[Any],
    rows: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    default: Any,
    name: str,
) -> torch.Tensor:
    """Broadcast a scalar or ``[B]`` / ``[B, 1]`` / ``[rows]`` tensor to ``[rows]``."""
    if value is None:
        return torch.full((rows,), default, dtype=dtype, device=device)
    if not torch.is_tensor(value):
        return torch.full((rows,), value, dtype=dtype, device=device)
    tensor = value.to(device=device, dtype=dtype)
    if tensor.dim() == 0:
        return tensor.reshape(1).expand(rows)
    if tensor.dim() == 2 and tensor.size(1) == 1:
        tensor = tensor.squeeze(1)
    elif tensor.dim() != 1:
        raise ValueError(
            f"{name} must be a scalar, 1D [B]/[rows], or 2D [B, 1] tensor, got {tuple(value.shape)}"
        )
    count = int(tensor.numel())
    if count == rows:
        return tensor
    if count > 0 and rows % count == 0:
        return tensor.repeat_interleave(rows // count)
    raise ValueError(
        f"{name} length {count} cannot broadcast cleanly to {rows} logit rows"
    )


def _resolve_step_temperatures(
    temperatures: Optional[torch.Tensor],
    do_sample: Optional[Any],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if temperatures is None:
        if torch.is_tensor(do_sample) or (do_sample is True):
            temperatures = torch.ones((batch_size,), dtype=torch.float32, device=device)
        else:
            temperatures = torch.zeros(
                (batch_size,), dtype=torch.float32, device=device
            )
    return sanitize_draft_temperatures(temperatures, do_sample).reshape(batch_size, 1)


def sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: Optional[Any] = None,
    top_k: Any = 0,
    top_p: Any = 1.0,
    do_sample: Optional[Any] = None,
    point_mass_greedy: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
    """Sample ``[rows]`` int32 tokens and optional FP32 probs from ``[rows, vocab]`` logits."""
    if logits.dim() != 2 or logits.size(1) <= 0:
        raise ValueError(f"logits must be [rows, vocab], got {tuple(logits.shape)}")

    rows = int(logits.size(0))
    vocab = int(logits.size(1))
    has_tensor_param = (
        torch.is_tensor(temperature)
        or torch.is_tensor(top_k)
        or torch.is_tensor(top_p)
        or torch.is_tensor(do_sample)
    )

    if rows == 0:
        if has_tensor_param:
            for name, param, dt, dflt in (
                ("temperature", temperature, torch.float32, 1.0),
                ("top_k", top_k, torch.int64, 0),
                ("top_p", top_p, torch.float32, 1.0),
                ("do_sample", do_sample, torch.bool, True),
            ):
                if torch.is_tensor(param):
                    _expand_row_sampling_param(
                        param,
                        0,
                        device=logits.device,
                        dtype=dt,
                        default=dflt,
                        name=name,
                    )
        empty_tokens = torch.empty((0,), dtype=torch.int32, device=logits.device)
        if point_mass_greedy or (do_sample is False):
            return empty_tokens, None, True
        return (
            empty_tokens,
            torch.empty((0, vocab), dtype=torch.float32, device=logits.device),
            False,
        )

    if point_mass_greedy or (do_sample is False):
        tokens = logits.argmax(dim=-1).to(torch.int32)
        return tokens, None, True

    if not has_tensor_param:
        scalar_temp = 1.0 if temperature is None else float(temperature)
        scalar_top_k = 0 if top_k is None else int(top_k)
        scalar_top_p = 1.0 if top_p is None else float(top_p)
        stochastic = True if do_sample is None else bool(do_sample)
        if not stochastic or scalar_temp == 0.0:
            tokens = logits.argmax(dim=-1).to(torch.int32)
            return tokens, None, True
        probs = dflash_draft_probabilities(
            logits,
            stochastic=True,
            temperature=scalar_temp,
            top_k=scalar_top_k,
            top_p=scalar_top_p,
        )
        tokens = torch.multinomial(
            probs, num_samples=1, replacement=False, generator=generator
        ).squeeze(-1)
        return tokens.to(torch.int32), probs, False

    raw_temp_vec = _expand_row_sampling_param(
        temperature,
        rows,
        device=logits.device,
        dtype=torch.float32,
        default=1.0,
        name="temperature",
    )
    top_k_vec = _expand_row_sampling_param(
        top_k,
        rows,
        device=logits.device,
        dtype=torch.int64,
        default=0,
        name="top_k",
    )
    top_p_vec = _expand_row_sampling_param(
        top_p,
        rows,
        device=logits.device,
        dtype=torch.float32,
        default=1.0,
        name="top_p",
    )
    do_sample_vec = _expand_row_sampling_param(
        do_sample,
        rows,
        device=logits.device,
        dtype=torch.bool,
        default=True,
        name="do_sample",
    )

    greedy_mask = (~do_sample_vec) | (raw_temp_vec == 0.0)
    eff_temp = torch.where(
        torch.isfinite(raw_temp_vec) & (raw_temp_vec > 0.0),
        raw_temp_vec,
        torch.ones_like(raw_temp_vec),
    ).clamp_min(_MIN_DRAFT_TEMPERATURE)

    logits_f32 = logits.to(torch.float32)
    scores = logits_f32 / eff_temp.unsqueeze(1)

    scalar_k_inactive = not torch.is_tensor(top_k) and (
        top_k is None or int(top_k) <= 0 or int(top_k) >= vocab
    )
    scalar_p_inactive = not torch.is_tensor(top_p) and (
        top_p is None
        or not math.isfinite(float(top_p))
        or float(top_p) <= 0.0
        or float(top_p) >= 1.0
    )

    if scalar_k_inactive and scalar_p_inactive:
        probs = torch.softmax(scores, dim=-1)
    else:
        eff_k = torch.where(
            (top_k_vec > 0) & (top_k_vec < vocab),
            top_k_vec,
            torch.full_like(top_k_vec, vocab),
        ).unsqueeze(1)
        eff_p = torch.where(
            torch.isfinite(top_p_vec) & (top_p_vec > 0.0) & (top_p_vec <= 1.0),
            top_p_vec,
            torch.ones_like(top_p_vec),
        ).unsqueeze(1)

        sorted_scores, sorted_idx = scores.sort(dim=-1, descending=True)
        col_idx = torch.arange(
            vocab, device=logits.device, dtype=torch.int64
        ).unsqueeze(0)
        sorted_scores = sorted_scores.masked_fill(col_idx >= eff_k, float("-inf"))
        sorted_probs = torch.softmax(sorted_scores, dim=-1)

        apply_p = eff_p < 1.0
        keep = (sorted_probs.cumsum(dim=-1) - sorted_probs) < eff_p
        filtered = torch.where(apply_p, sorted_probs * keep, sorted_probs)
        denom = torch.where(
            apply_p,
            filtered.sum(dim=-1, keepdim=True),
            torch.ones((rows, 1), dtype=filtered.dtype, device=logits.device),
        )
        sorted_probs = filtered / denom
        probs = torch.zeros_like(scores).scatter_(-1, sorted_idx, sorted_probs)

    argmax_idx = logits_f32.argmax(dim=-1, keepdim=True)
    one_hot = torch.zeros_like(probs).scatter_(-1, argmax_idx, 1.0)
    probs = torch.where(greedy_mask.unsqueeze(1), one_hot, probs)

    sampled = torch.multinomial(
        probs, num_samples=1, replacement=False, generator=generator
    ).squeeze(-1)
    tokens = torch.where(
        greedy_mask, argmax_idx.squeeze(-1).to(torch.int32), sampled.to(torch.int32)
    )
    return tokens, probs, False


def _apply_step_post_transforms(
    logits: torch.Tensor,
    *,
    logit_softcap: float,
    valid_vocab_size: int,
) -> torch.Tensor:
    logits = apply_logit_softcap(logits, logit_softcap)
    return apply_valid_vocab_mask(logits, valid_vocab_size)


def _sample_and_advance_step(
    logits: torch.Tensor,
    *,
    temperatures: Optional[torch.Tensor],
    point_mass_greedy: bool,
    d2t_map: Optional[torch.Tensor],
    softmax_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    sampler_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    generator: Optional[torch.Generator],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    if point_mass_greedy:
        draft_tok = logits.argmax(dim=-1).to(torch.int32)
        step_probs = None
    else:
        assert temperatures is not None
        scaled = logits / temperatures
        step_probs = (
            softmax_fn(scaled)
            if softmax_fn is not None
            else torch.softmax(scaled, dim=-1)
        )
        if sampler_fn is not None:
            draft_tok = sampler_fn(step_probs).to(torch.int32)
        else:
            draft_tok = (
                torch.multinomial(
                    step_probs, num_samples=1, replacement=False, generator=generator
                )
                .squeeze(-1)
                .to(torch.int32)
            )
    target_tok = map_draft_to_target_tokens(draft_tok, d2t_map)
    return target_tok, step_probs, target_tok.to(torch.long)


def run_dspark_markov_sampling(
    base_logits: torch.Tensor,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    *,
    temperatures: Optional[torch.Tensor] = None,
    do_sample: Optional[Any] = None,
    point_mass_greedy: bool = False,
    logit_softcap: float = 0.0,
    valid_vocab_size: int = 0,
    d2t_map: Optional[torch.Tensor] = None,
    softmax_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    sampler_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
) -> DraftProposeOutputs:
    """Sequential left-to-right rank-R Markov bias + sampling over ``[B, gamma, V]`` logits."""
    batch_size = int(anchors.numel())
    if base_logits.dim() == 2:
        if batch_size <= 0 or base_logits.size(0) % batch_size != 0:
            raise ValueError(
                f"Cannot reshape base_logits {tuple(base_logits.shape)} for batch_size={batch_size}"
            )
        gamma = base_logits.size(0) // batch_size
        proposal_logits = base_logits.reshape(batch_size, gamma, base_logits.size(1))
    elif base_logits.dim() == 3:
        proposal_logits = base_logits
        gamma = int(proposal_logits.size(1))
    else:
        raise ValueError(
            f"base_logits must be 2D or 3D, got {tuple(base_logits.shape)}"
        )

    use_point_mass = bool(point_mass_greedy)
    temp_col = (
        None
        if use_point_mass
        else _resolve_step_temperatures(
            temperatures, do_sample, batch_size, proposal_logits.device
        )
    )
    w2_t = markov_w2.transpose(0, 1)
    prev_tokens = anchors.reshape(batch_size).to(torch.long)
    token_cols = []
    prob_cols = []
    for step in range(gamma):
        emb = markov_w1.index_select(0, prev_tokens)
        bias = torch.mm(emb, w2_t).to(torch.float32)
        step_logits = proposal_logits[:, step].to(torch.float32) + bias
        step_logits = _apply_step_post_transforms(
            step_logits,
            logit_softcap=logit_softcap,
            valid_vocab_size=valid_vocab_size,
        )
        target_tok, step_probs, prev_tokens = _sample_and_advance_step(
            step_logits,
            temperatures=temp_col,
            point_mass_greedy=use_point_mass,
            d2t_map=d2t_map,
            softmax_fn=softmax_fn,
            sampler_fn=sampler_fn,
            generator=generator,
        )
        token_cols.append(target_tok)
        if step_probs is not None:
            prob_cols.append(step_probs)

    draft_tokens = torch.stack(token_cols, dim=1).contiguous()
    draft_probs = None if use_point_mass else torch.stack(prob_cols, dim=1).contiguous()
    return DraftProposeOutputs(
        draft_tokens=draft_tokens,
        draft_probs=draft_probs,
        token_ids_are_point_mass=use_point_mass,
    )


__all__ = [
    "apply_logit_softcap",
    "apply_valid_vocab_mask",
    "dflash_draft_probabilities",
    "map_draft_to_target_tokens",
    "run_dspark_markov_sampling",
    "sample_from_logits",
    "sanitize_draft_temperatures",
]
