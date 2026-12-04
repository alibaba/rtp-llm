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
    from .fp8_per_tensor_linear import CudaFp8PerTensorLinear

    major, _ = get_sm()
    if major >= 10:
        fp4_strategy = None
        try:
            from .fp4_linear import CudaFp4GEMMLinear, fp4_backend_available

            if fp4_backend_available():
                fp4_strategy = CudaFp4GEMMLinear
            else:
                logger.warning("FP4 backend APIs are unavailable")
        except (ImportError, AttributeError, OSError, RuntimeError) as error:
            logger.warning("Optional FP4 Linear backend is unavailable: %s", error)
        if fp4_strategy is not None:
            LinearFactory.register(fp4_strategy)

    LinearFactory.register(CudaFp8PerTensorLinear)
    LinearFactory.register(CudaFp8GEMMLinear)
