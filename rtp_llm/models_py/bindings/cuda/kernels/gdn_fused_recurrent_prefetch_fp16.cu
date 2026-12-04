#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_prefetch.cuh"

namespace rtp_llm {
namespace gdn_fused_recurrent_detail {

template void launch_gdn_prefetch<__half, __nv_bfloat16, 1>(
    const GdnFusedRecurrentParams<__half, __nv_bfloat16>&, dim3, int32_t, cudaStream_t);
template void launch_gdn_prefetch<__half, __nv_bfloat16, 2>(
    const GdnFusedRecurrentParams<__half, __nv_bfloat16>&, dim3, int32_t, cudaStream_t);
template void launch_gdn_prefetch<__half, __nv_bfloat16, 0>(
    const GdnFusedRecurrentParams<__half, __nv_bfloat16>&, dim3, int32_t, cudaStream_t);
template void launch_gdn_prefetch<__half, __half, 0>(
    const GdnFusedRecurrentParams<__half, __half>&, dim3, int32_t, cudaStream_t);

}  // namespace gdn_fused_recurrent_detail
}  // namespace rtp_llm
