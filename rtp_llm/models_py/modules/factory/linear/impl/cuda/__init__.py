"""CUDA Linear implementations and registration"""

import logging

logger = logging.getLogger(__name__)
logger.debug("Registered CUDA Linear strategies")


from rtp_llm.models_py.modules.factory.linear import LinearFactory
from rtp_llm.models_py.utils.arch import get_sm, is_cuda

# Register CUDA strategies
from .f16_linear import CudaF16Linear

LinearFactory.register(CudaF16Linear)

if is_cuda():
    from .fp8_gemm_linear import CudaFp8GEMMLinear
    from .glm54_source_fp32_linear import CudaGlm54SourceFp32Linear
    from .fp8_per_tensor_linear import CudaFp8PerTensorLinear

    major, minor = get_sm()
    if major >= 10:
        try:
            from .fp4_linear import CudaFp4GEMMLinear
        except ImportError as error:
            logger.warning("Optional FP4 Linear backend is unavailable: %s", error)
        else:
            LinearFactory.register(CudaFp4GEMMLinear)

    LinearFactory.register(CudaFp8PerTensorLinear)
    LinearFactory.register(CudaFp8GEMMLinear)
    LinearFactory.register(CudaGlm54SourceFp32Linear)
