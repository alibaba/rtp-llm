#define FUSED_ROPE_FP8_DEFINE_KERNELS 1
#include "rtp_llm/models_py/bindings/cuda/kernels/fused_rope_fp8_kvcache_internal.cuh"

namespace rtp_llm {
namespace fused_rope_fp8_detail {

void launch_fused_rope_fp8_fp16_nonorm(const FusedRopeFp8Params<__half>& p,
                                       bool                              can_vec8,
                                       cudaStream_t                      stream) {
    dispatch_fused_rope_fp8_typed<__half, false>(p, can_vec8, stream);
}

}  // namespace fused_rope_fp8_detail
}  // namespace rtp_llm
