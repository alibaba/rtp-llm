from enum import Enum


class RouterType(Enum):
    """Router implementation type

    Ordered by communication efficiency (higher value = better performance).
    """

    BATCHED_DATA = 0  # Basic batched data router
    DEEPGEMM_CONTINUOUS = 1  # DeepGEMM continuous router
    DEEPEP_NORMAL = 2  # DeepEP normal mode
    DEEPEP_LOW_LATENCY = 4  # DeepEP low latency mode (best communication)
    PURE_TP = 5  # optimize when EP=TP, use all_reduce as gather
    MORI_EP_INTRANODE = 6  # MORI intra-node EP router
    MORI_EP_INTERNODE = 7  # MORI inter-node EP router
    FUSED_EXECUTOR = 8  # Dispatch/combine are fused into the expert executor


class ExecutorType(Enum):
    """Executor implementation type.

    Every member MUST carry a distinct value because callers dispatch on
    ``executor_type() == ExecutorType.<MEMBER>`` equality.
    """

    BATCHED_TRITON = 0  # Triton-based batched executor
    DEEPGEMM_CONTINUOUS = 1  # DeepGEMM continuous executor
    FUSED_MOE = 2  # ROCm / Triton fused MoE executor
    CUTLASS_FP8 = 3  # Cutlass FP8 executor (specialized)
    CUTLASS_BATCHED_FP8 = 4  # Cutlass batched FP8 (most optimized)
    CUTLASS_W4A8_INT4_PER_CHANNEL = (
        5  # Cutlass W4A8 INT4 PER CHANNEL executor (specialized)
    )
    CUTLASS_BATCHED_W4A8_INT4_PER_CHANNEL = (
        6  # Cutlass batched W4A8 INT4 PER CHANNEL (most optimized)
    )
    TRTLLM_FP4 = 7  # TRTLLM FP4 executor (specialized)
    CUTEDSL_FP4 = 8  # CuteDSL FP4 executor (FP4 optimized)
    FP8_FP4 = 9  # DeepGEMM FP8-activation x FP4-weight executor
    CUTLASS_NVFP4 = 10
    MARLIN_NVFP4 = 11
    DEEPGEMM_MASKED = 12  # DeepGEMM masked executor (dispatch skips -1 ids)
