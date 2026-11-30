"""Shared constants and the vendor-model dispatch entry point for ROCm.

The model -> backend table and the vendor module paths live here so that every
ROCm helper reads a single spelling instead of repeating literals.
:func:`rocm_model_type` is the only place that interprets the table.
"""

from typing import Dict

from rtp_llm.device.device_type import is_hip

# model_type -> backend family. This is the table to edit.
ROCM_BACKEND_TABLE: Dict[str, str] = {
    "qwen4_exp": "atom",
    "qwen4_exp_mtp": "atom",
}

# Module whose import registers ATOM's model classes.
ATOM_MODELS = "atom.plugin.rtpllm.models"

# Module exposing ATOM's optional SSM replay policy.
ATOM_REPLAY_POLICY = "atom.plugin.rtpllm.utils.replay_policy"


def rocm_model_type(model_type: str) -> str:
    """Registered model type to instantiate for ``model_type`` on this host.

    ``model_type`` comes back unchanged unless this is an AMD host, the table
    routes the model to ATOM, and the ATOM package imports cleanly. In that last
    case the import has registered ATOM's classes and ``atom_<model_type>`` is
    returned, leaving the caller's ``model_type`` untouched.
    """
    if not model_type or not is_hip():
        return model_type
    if ROCM_BACKEND_TABLE.get(model_type) != "atom":
        return model_type
    # Deferred so this module stays dependency-free for its constants, which
    # ``atom`` itself imports.
    from rtp_llm.device.rocm.atom import load_atom

    if not load_atom():
        return model_type
    return f"atom_{model_type}"
