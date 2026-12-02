#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include <cstring>
#include "rtp_llm/models_py/bindings/core/Types.h"
#if USING_CUDA || USING_ROCM
#include "rtp_llm/models_py/bindings/common/kernels/fuse_copy_kernel.h"
#endif

#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#endif
#if USING_ROCM
#include <ATen/hip/HIPContext.h>
#include "rtp_llm/models_py/bindings/rocm/cuda_shims.h"
#include <hip/hip_runtime.h>
#endif

namespace rtp_llm {

void fusedCopy(const FusedD2DCopyParams& params) {
#if USING_CUDA
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    invokeFusedCopy(params, stream);
#elif USING_ROCM
    hipStream_t stream = at::hip::getCurrentHIPStream();
    invokeFusedCopy(params, stream);
#else
    // CPU/TPU 构建：copies 恒为空（tensorHoldHostAndToCuda 不再登记 d2d）；
    // 兜底退化 host memcpy，不 throw（prepareAttentionInputs 每步都会调用本函数）。
    for (int i = 0; i < params.num_copies; ++i) {
        std::memcpy(params.dst[i], params.src[i], params.size[i]);
    }
#endif
}

void fusedStridedCopy(const FusedStridedCopyParams& params) {
#if USING_CUDA
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    invokeFusedStridedCopy(params, stream);
#elif USING_ROCM
    hipStream_t stream = at::hip::getCurrentHIPStream();
    invokeFusedStridedCopy(params, stream);
#else
    // CPU/TPU：逐条按行拷贝（rows × row_bytes，带源/目的行步长）。
    for (int i = 0; i < params.num_copies; ++i) {
        const auto* src = static_cast<const uint8_t*>(params.src[i]);
        auto*       dst = static_cast<uint8_t*>(params.dst[i]);
        for (size_t r = 0; r < params.num_rows[i]; ++r) {
            std::memcpy(dst + r * params.dst_row_stride[i], src + r * params.src_row_stride[i],
                        params.row_bytes[i]);
        }
    }
#endif
}

}  // namespace rtp_llm
