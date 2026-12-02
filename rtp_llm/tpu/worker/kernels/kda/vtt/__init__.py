# SPDX-License-Identifier: Apache-2.0
"""GDN/KDA compute kernels and ``GDNConfig`` facade backed by ``tokamax`` wheel."""

from typing import Any

from ..._whl_loader import import_tokamax

_KDA = "_src.ops.causal_conv1d_gated_delta_rule.compute_kda"
_GDN = "_src.ops.causal_conv1d_gated_delta_rule.compute_gdn"
_CFG = "_src.ops.causal_conv1d_gated_delta_rule.config"

_LOADERS = {
    "activate_gate": lambda: import_tokamax(_KDA).activate_gate,
    "chunked_kda": lambda: import_tokamax(_KDA).chunked_kda,
    "chunked_kda_per_seq": lambda: import_tokamax(_KDA).chunked_kda_per_seq,
    "recurrent_kda": lambda: import_tokamax(_KDA).recurrent_kda,
    "chunked_gdn": lambda: import_tokamax(_GDN).chunked_gdn,
    "chunked_gdn_per_seq": lambda: import_tokamax(_GDN).chunked_gdn_per_seq,
    "recurrent_gdn": lambda: import_tokamax(_GDN).recurrent_gdn,
    "fused_transpose_broadcast": lambda: import_tokamax(_GDN).fused_transpose_broadcast,
    "l2_norm": lambda: import_tokamax(_GDN).l2_norm,
    "AttentionMode": lambda: import_tokamax(_CFG).AttentionMode,
    "Dtypes": lambda: import_tokamax(_CFG).Dtypes,
    "GDNConfig": lambda: import_tokamax(_CFG).GDNConfig,
    "GDNMode": lambda: import_tokamax(_CFG).GDNMode,
    "config": lambda: import_tokamax(_CFG),
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
