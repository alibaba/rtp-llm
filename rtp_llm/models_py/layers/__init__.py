"""Direct parameter layers; import only the requested execution dependency.

For example the CPU RMSNorm checkpoint owner does not require distributed
embedding/native bindings. Requesting an embedding or linear still imports its
original implementation and retains all of its backend checks.
"""

__all__ = [
    "LinearBase",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "MergedColumnParallelLinear",
    "QKVParallelLinear",
    "RMSNorm",
    "VocabParallelEmbedding",
    "ParallelLMHead",
]

_LINEAR_EXPORTS = frozenset(
    {
        "LinearBase",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "MergedColumnParallelLinear",
        "QKVParallelLinear",
    }
)


def __getattr__(name):
    if name == "RMSNorm":
        from .norm import RMSNorm

        value = RMSNorm
    elif name == "VocabParallelEmbedding":
        from .embedding import VocabParallelEmbedding

        value = VocabParallelEmbedding
    elif name == "ParallelLMHead":
        from .embedding import ParallelLMHead

        value = ParallelLMHead
    elif name in _LINEAR_EXPORTS:
        from . import linear

        value = {
            "LinearBase": linear.LinearBase,
            "ColumnParallelLinear": linear.ColumnParallelLinear,
            "RowParallelLinear": linear.RowParallelLinear,
            "MergedColumnParallelLinear": linear.MergedColumnParallelLinear,
            "QKVParallelLinear": linear.QKVParallelLinear,
        }[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
