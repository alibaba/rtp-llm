"""Startup-only LoRA on the canonical local projection, before executor packing."""

import torch

from rtp_llm.models_py.quant_methods.state import (
    LinearQuantState,
    ensure_linear_quant_state,
)
from rtp_llm.models_py.runtime_weight_update import checked_lora_sum


def _merged(base, update):
    delta = update.delta().to(base)
    if delta.shape != base.shape:
        raise ValueError(f"Invalid startup LoRA delta for {update.target!r}")
    return checked_lora_sum(update.target, base, delta)


class FloatingStartupLoRA:
    """Keep factors, not a dense delta, while loading floating source shards."""

    def can_stage_startup_lora(self, layer):
        return layer.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)

    def stage_startup_lora(self, layer, update):
        if not self.can_stage_startup_lora(layer):
            raise ValueError("Startup LoRA requires unpacked floating weights")
        ensure_linear_quant_state(layer, LinearQuantState).startup_lora_update = update

    def weight_before_quantization(self, layer):
        state = layer._quant_state
        update = (
            state.startup_lora_update
            if issubclass(type(state), LinearQuantState)
            else None
        )
        if update is None:
            return layer.weight.detach()
        weight = _merged(layer.weight.detach(), update)
        state.startup_lora_update = None
        return weight
