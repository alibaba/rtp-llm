"""Shared constants and the vendor-model dispatch entry point for ROCm.

The model -> backend table and the vendor module paths live here so that every
ROCm helper reads a single spelling instead of repeating literals.
:func:`rocm_model_type` is the only place that interprets the table.

Routing renames the model. The resolved name is written back into the configs
(``model_args.model_type`` and ``sp_config.model_type``) by
:func:`rtp_llm.config.server_config_setup.setup_default_args`, so C++ and the
renderers keep seeing the ``atom_`` prefix they already key off. That means
:func:`rocm_model_type` must be idempotent: feeding an already routed name
through it returns the same name.
"""

from typing import Dict

from rtp_llm.device.device_type import is_hip

# model_type -> backend family. This is the table to edit.
ROCM_BACKEND_TABLE: Dict[str, str] = {
    "qwen4_exp": "atom",
    "qwen4_exp_mtp": "atom",
}

# Prefix used by vendor implementations when they register their model types.
ATOM_PREFIX = "atom_"

# Module whose import registers ATOM's model classes.
ATOM_MODELS = "atom.plugin.rtpllm.models"

# Module exposing ATOM's optional SSM replay policy.
ATOM_REPLAY_POLICY = "atom.plugin.rtpllm.utils.replay_policy"


def is_atom_model_type(model_type: str) -> bool:
    """Whether ``model_type`` is an ATOM-registered (already routed) name."""
    return bool(model_type) and model_type.startswith(ATOM_PREFIX)


def rocm_model_type(model_type: str) -> str:
    """Registered model type to instantiate for ``model_type`` on this host.

    ``model_type`` comes back unchanged unless this is an AMD host, the table
    routes the model to ATOM, and the ATOM package imports cleanly. In that last
    case the import has registered ATOM's classes and ``atom_<model_type>`` is
    returned.

    Idempotent: an already routed ``atom_<name>`` is passed through, so callers
    may route both before and after the write-back without double-prefixing.
    An explicit ``atom_`` request raises when the package is missing, while
    table-selected routing degrades to the native model instead.
    """
    if not model_type or not is_hip():
        return model_type
    # Deferred so this module stays dependency-free for its constants, which
    # ``atom`` itself imports.
    from rtp_llm.device.rocm.atom import load_atom

    if is_atom_model_type(model_type):
        # An ``atom_`` prefixed name is an explicit request for the vendor
        # implementation, so a missing package is a hard error rather than a
        # silent downgrade to the native model.
        if not load_atom():
            raise RuntimeError(
                f"model_type {model_type!r} requires the ATOM package "
                f"{ATOM_MODELS}, which could not be imported"
            )
        return model_type
    if ROCM_BACKEND_TABLE.get(model_type) != "atom":
        return model_type
    # Table-selected routing degrades to the native model when ATOM is absent;
    # the default must not turn a missing wheel into a startup failure.
    if not load_atom():
        return model_type
    return f"{ATOM_PREFIX}{model_type}"
