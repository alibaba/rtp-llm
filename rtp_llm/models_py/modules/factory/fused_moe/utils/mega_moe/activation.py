"""Explicit SiTU argument mapping for supported DeepGEMM interfaces."""

import inspect
import math


def situ_kwargs(kernel, gate_beta, up_beta):
    """Bind the independent gate/up tanh scales of the SiTU kernel API."""
    if gate_beta is None or not math.isfinite(gate_beta) or gate_beta <= 0:
        raise ValueError("SiTU requires a finite positive gate beta")
    if up_beta is not None and (not math.isfinite(up_beta) or up_beta <= 0):
        raise ValueError("SiTU up beta must be finite and positive, or None")
    parameters = inspect.signature(kernel).parameters
    scale_names = ("activation_beta", "activation_linear_beta")
    if all(
        name in parameters
        and parameters[name].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for name in scale_names
    ):
        # DeepGEMM's SiTU gate is beta*tanh(gate/beta)*sigmoid(gate).
        # A None linear beta leaves up unsaturated; zero is not equivalent.
        return dict(activation_beta=gate_beta, activation_linear_beta=up_beta)
    raise RuntimeError(
        "DeepGEMM SiTU requires keyword parameters activation_beta and "
        "activation_linear_beta; this kernel API is not supported"
    )
