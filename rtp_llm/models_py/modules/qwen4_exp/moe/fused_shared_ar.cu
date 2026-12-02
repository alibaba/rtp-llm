#include <flashinfer/comm/vllm_custom_all_reduce.cuh>

using BF = nv_bfloat16;
using P  = vllm::packed_t<BF>::P;
using A  = vllm::packed_t<BF>::A;

__global__ void tp2_shared(
    P* out, const P* local0, const P* local1, const P* shared, const BF* gate, vllm::RankSignals sg, int rank, int n) {
    vllm::multi_gpu_barrier<2, true>(sg, sg.signals[rank], rank);
    const P* sources[] = {local0, local1};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        P     routed = vllm::packed_reduce<P, 2, A>(sources, i);
        P     sh     = shared[i];
        float g      = __fdividef(1.0f, 1.0f + __expf(-__bfloat162float(gate[i / 320])));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            routed.data[j] = __float2bfloat16(fmaf(g, __bfloat162float(sh.data[j]), __bfloat162float(routed.data[j])));
        out[i] = routed;
    }
    vllm::multi_gpu_barrier<2, false>(sg, sg.signals[rank], rank);
}
extern "C" int fused_ar(void*        out,
                        void*        a,
                        void*        b,
                        void*        shared,
                        void*        gate,
                        void*        sig0,
                        void*        sig1,
                        int          rank,
                        int          rows,
                        int          blocks,
                        int          threads,
                        cudaStream_t stream) {
    vllm::RankSignals sig{};
    sig.signals[0] = static_cast<vllm::Signal*>(sig0);
    sig.signals[1] = static_cast<vllm::Signal*>(sig1);
    tp2_shared<<<blocks, threads, 0, stream>>>(static_cast<P*>(out),
                                               static_cast<P*>(a),
                                               static_cast<P*>(b),
                                               static_cast<P*>(shared),
                                               static_cast<BF*>(gate),
                                               sig,
                                               rank,
                                               rows * 320);
    return cudaGetLastError();
}
