#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_fused_ar_norm_quant.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <type_traits>

namespace rtp_llm {
namespace {

constexpr int kArgmaxCh = 1;

struct alignas(4096) NvlinkCtrlBlock {
    uint64_t ready[kNvlinkNumChannels][kNvlinkSlots][kNvlinkMaxTp];
    uint64_t consumed[kNvlinkNumChannels][kNvlinkSlots][kNvlinkMaxTp];
    uint64_t d_step[kNvlinkNumChannels];
    uint32_t arrive_cnt[kNvlinkNumChannels];
    uint32_t depart_cnt[kNvlinkNumChannels];
};

constexpr size_t kCtrlOffset   = 0;
constexpr size_t kCtrlBytes    = sizeof(NvlinkCtrlBlock);
constexpr size_t kCh0Offset    = kCtrlOffset + kCtrlBytes;
constexpr size_t kCh0Bytes     = static_cast<size_t>(kNvlinkSlots) * kNvlinkMaxDecodeRows * kNvlinkMaxHidden * sizeof(__nv_bfloat16);
constexpr size_t kCh1Offset    = kCh0Offset + kCh0Bytes;
constexpr size_t kCh1Bytes     = static_cast<size_t>(kNvlinkSlots) * 2 * kNvlinkMaxArgmaxBs * sizeof(int32_t);
constexpr size_t kTotalWsBytes = kCh1Offset + kCh1Bytes;

static_assert(kCtrlBytes % 4096 == 0, "Ctrl block must be 4K aligned");
static_assert(kCh0Bytes % 4096 == 0, "Ch0 must be 4K aligned");
static_assert(kCh1Bytes % 4096 == 0, "Ch1 must be 4K aligned");

struct NvlinkPeerPtrs {
    uint8_t* base[kNvlinkMaxTp]{};
    int      my_rank{0};
    int      tp_size{0};
    int      sm_count{1};
};

struct NvlinkWorkspaceState {
    uint8_t*                                    local_ws{nullptr};
    std::array<uint8_t*, kNvlinkMaxTp>          peer_ws{};
    std::array<bool, kNvlinkMaxTp>              peer_opened_ipc{};
    int                                         device_id{-1};
    int                                         tp_rank{-1};
    int                                         tp_size{0};
    int                                         sm_count{1};
    bool                                        connected{false};
};

std::mutex                                  g_state_mu;
std::shared_ptr<NvlinkWorkspaceState>       g_pending_state;
std::shared_ptr<NvlinkWorkspaceState>       g_active_state;
std::atomic<const NvlinkWorkspaceState*>    g_fast_state{nullptr};

void cleanupStateLocked(std::shared_ptr<NvlinkWorkspaceState>& state) {
    if (!state) {
        return;
    }
    int prev_dev = -1;
    (void)cudaGetDevice(&prev_dev);
    if (state->device_id >= 0) {
        (void)cudaSetDevice(state->device_id);
    }
    for (int r = 0; r < kNvlinkMaxTp; ++r) {
        if (state->peer_opened_ipc[r] && state->peer_ws[r] != nullptr) {
            (void)cudaIpcCloseMemHandle(state->peer_ws[r]);
            state->peer_ws[r]        = nullptr;
            state->peer_opened_ipc[r] = false;
        }
    }
    if (state->local_ws != nullptr) {
        (void)cudaFree(state->local_ws);
        state->local_ws = nullptr;
    }
    if (prev_dev >= 0 && prev_dev != state->device_id) {
        (void)cudaSetDevice(prev_dev);
    }
    state.reset();
}

const NvlinkWorkspaceState* getReadyState() {
    const NvlinkWorkspaceState* s = g_fast_state.load(std::memory_order_acquire);
    return (s != nullptr && s->connected) ? s : nullptr;
}

NvlinkPeerPtrs makePeerPtrs(const NvlinkWorkspaceState* s) {
    NvlinkPeerPtrs p;
    for (int i = 0; i < s->tp_size; ++i) {
        p.base[i] = s->peer_ws[i];
    }
    p.my_rank  = s->tp_rank;
    p.tp_size  = s->tp_size;
    p.sm_count = s->sm_count;
    return p;
}

// ============================================================================
// Device Memory & Barrier Helpers
// ============================================================================

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#else
    const uint64_t val = *reinterpret_cast<const volatile uint64_t*>(ptr);
    __threadfence_system();
    return val;
#endif
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_global(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_global(int4* ptr, const int4& value) {
    asm volatile(
        "st.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

__device__ __forceinline__ void st_global_i2(int2* ptr, const int2& value) {
    asm volatile("st.global.v2.s32 [%0], {%1, %2};" ::"l"(ptr), "r"(value.x), "r"(value.y));
}

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceMax(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (THREADS_PER_SUBWARP >= 32) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 16));
    }
    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
    }
    return val;
}

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceSum(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (THREADS_PER_SUBWARP >= 32) {
        val += __shfl_xor_sync(mask, val, 16);
    }
    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val += __shfl_xor_sync(mask, val, 8);
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val += __shfl_xor_sync(mask, val, 4);
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val += __shfl_xor_sync(mask, val, 2);
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val += __shfl_xor_sync(mask, val, 1);
    }
    return val;
}

__device__ __forceinline__ float2 fmul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

template<int TP_SIZE>
__device__ __forceinline__ void wait_slot_consumed(const NvlinkCtrlBlock* local_ctrl, int ch, int slot, uint64_t seq) {
    if (threadIdx.x < TP_SIZE) {
        const uint64_t* flag = &local_ctrl->consumed[ch][slot][threadIdx.x];
        while (ld_acquire_sys_u64(flag) < seq) {
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool is_last_cta_barrier(uint32_t* cnt_ptr) {
    // Every thread flushes stores/loads to system scope before signaling arrival/departure.
    __threadfence_system();
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        uint32_t prev = 0u;
        if (gridDim.x > 1u) {
            prev = atomicInc(cnt_ptr, gridDim.x - 1u);
        }
        s_is_last = (prev == gridDim.x - 1u) ? 1 : 0;
    }
    __syncthreads();
    return s_is_last != 0;
}

template<int TP_SIZE>
__device__ __forceinline__ void signal_slot_ready_and_wait(const NvlinkPeerPtrs& peers,
                                                           NvlinkCtrlBlock*      local_ctrl,
                                                           int                   ch,
                                                           int                   slot,
                                                           uint64_t              seq) {
    if (is_last_cta_barrier(&local_ctrl->arrive_cnt[ch]) && threadIdx.x < TP_SIZE) {
        auto* peer_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[threadIdx.x] + kCtrlOffset);
        st_release_sys_u64(&peer_ctrl->ready[ch][slot][peers.my_rank], seq);
    }
    if (threadIdx.x < TP_SIZE) {
        const uint64_t* flag = &local_ctrl->ready[ch][slot][threadIdx.x];
        while (ld_acquire_sys_u64(flag) < seq) {
        }
    }
    __syncthreads();
}

template<int TP_SIZE>
__device__ __forceinline__ void release_slot_consumed(const NvlinkPeerPtrs& peers,
                                                      NvlinkCtrlBlock*      local_ctrl,
                                                      int                   ch,
                                                      int                   slot,
                                                      uint64_t              seq,
                                                      bool                  update_step) {
    if (is_last_cta_barrier(&local_ctrl->depart_cnt[ch])) {
        if (threadIdx.x < TP_SIZE) {
            auto* peer_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[threadIdx.x] + kCtrlOffset);
            st_release_sys_u64(&peer_ctrl->consumed[ch][slot][peers.my_rank],
                               seq + static_cast<uint64_t>(kNvlinkSlots));
        }
        if (update_step && threadIdx.x == 0) {
            local_ctrl->d_step[ch] = seq;
        }
    }
}

// ============================================================================
// Kernel 1: 1-Shot Fused AR + ResidualAdd + RMSNorm + Dynamic 1x128 FP8 Quant
// 16 threads per 128-element group (8 elems = 1x int4 per thread)
// ============================================================================

template<int BLOCK_THREADS, int TP_SIZE, bool HAS_RESIDUAL, bool RETURN_BF16, bool SCALE_UE8M0>
__global__ void __launch_bounds__(BLOCK_THREADS)
    nvlink_fused_ar_res_norm_quant_kernel(const NvlinkPeerPtrs                peers,
                                          const __nv_bfloat16* __restrict__   hidden_states,
                                          __nv_bfloat16* __restrict__         residual,
                                          const __nv_bfloat16* __restrict__   weight,
                                          c10::Float8_e4m3fn* __restrict__    output_q,
                                          void* __restrict__                  output_s,
                                          __nv_bfloat16* __restrict__         output_bf16,
                                          const int64_t                       M,
                                          const int                           H,
                                          const int64_t                       stride_h_row,
                                          const int64_t                       stride_r_row,
                                          const int64_t                       stride_q_row,
                                          const int64_t                       stride_bf16_row,
                                          const int64_t                       aligned_M,
                                          const float                         inv_K,
                                          const int                           ngroups,
                                          const int                           scale_cols,
                                          const float                         eps,
                                          const float                         quant_eps,
                                          const float                         w_bias) {
    auto*         local_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[peers.my_rank] + kCtrlOffset);
    const uint64_t seq       = local_ctrl->d_step[0] + 1ull;
    const int      slot      = static_cast<int>((seq - 1ull) & static_cast<uint64_t>(kNvlinkSlots - 1));
    const size_t   slot_off  = kCh0Offset + static_cast<size_t>(slot) * kNvlinkMaxDecodeRows * kNvlinkMaxHidden * sizeof(__nv_bfloat16);

    wait_slot_consumed<TP_SIZE>(local_ctrl, 0, slot, seq);

    auto* local_ch0 = reinterpret_cast<__nv_bfloat16*>(peers.base[peers.my_rank] + slot_off);
    const int64_t cta_id   = static_cast<int64_t>(blockIdx.x);
    const int64_t grid_cnt = static_cast<int64_t>(gridDim.x);

    const int     warp_idx     = static_cast<int>(threadIdx.x >> 5);
    const int     lane_in_warp = static_cast<int>(threadIdx.x & 31);
    const int     half_warp    = lane_in_warp >> 4;
    const int     lane16       = lane_in_warp & 15;
    const int     group_idx    = warp_idx * 2 + half_warp;
    const bool    valid_group  = group_idx < ngroups;
    const int64_t col_off      = static_cast<int64_t>(group_idx) * 128 + static_cast<int64_t>(lane16) * 8;

    // Phase 1: Stage local hidden_states rows into local Ch0[slot]
    for (int64_t r = cta_id; r < M; r += grid_cnt) {
        if (valid_group) {
            const int4 h_i4 = ld_global_nc(reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off));
            st_global(reinterpret_cast<int4*>(local_ch0 + r * H + col_off), h_i4);
        }
    }

    signal_slot_ready_and_wait<TP_SIZE>(peers, local_ctrl, 0, slot, seq);

    constexpr int kNumWarps = BLOCK_THREADS / 32;
    __shared__ float                   smem_reduce[kNumWarps];
    [[maybe_unused]] __shared__ uint8_t s_exp[kNvlinkMaxGroups + 4];
    if constexpr (SCALE_UE8M0) {
        if (threadIdx.x < static_cast<unsigned>(kNvlinkMaxGroups + 4)) {
            s_exp[threadIdx.x] = 0;
        }
        __syncthreads();
    }

    int4 w_i4{};
    __nv_bfloat162 w_bf2[4];
    if (valid_group) {
        w_i4 = ld_global_nc(reinterpret_cast<const int4*>(weight + col_off));
        std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));
    }

    // Phase 2: Reduce peers -> Residual add -> RMSNorm -> 1x128 FP8 quant (+ optional BF16)
    for (int64_t r = cta_id; r < M; r += grid_cnt) {
        float2 res_f2[4];
        float  sum_sq = 0.0f;

        if (valid_group) {
            float2 acc[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                acc[p] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int peer = 0; peer < TP_SIZE; ++peer) {
                const auto* peer_ch0 = reinterpret_cast<const __nv_bfloat16*>(peers.base[peer] + slot_off);
                const int4  p_i4     = ld_global(reinterpret_cast<const int4*>(peer_ch0 + r * H + col_off));
                __nv_bfloat162 p_bf2[4];
                std::memcpy(p_bf2, &p_i4, sizeof(p_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 pf = __bfloat1622float2(p_bf2[p]);
                    acc[p].x += pf.x;
                    acc[p].y += pf.y;
                }
            }

            int4* r_ptr = reinterpret_cast<int4*>(residual + r * stride_r_row + col_off);
            __nv_bfloat162 res_bf2[4];
            if constexpr (HAS_RESIDUAL) {
                const int4 r_i4 = ld_global(r_ptr);
                __nv_bfloat162 r_bf2[4];
                std::memcpy(r_bf2, &r_i4, sizeof(r_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 rf = __bfloat1622float2(r_bf2[p]);
                    const float  rx = acc[p].x + rf.x;
                    const float  ry = acc[p].y + rf.y;
                    res_f2[p]       = make_float2(rx, ry);
                    res_bf2[p]      = __float22bfloat162_rn(res_f2[p]);
                    sum_sq          = fmaf(rx, rx, fmaf(ry, ry, sum_sq));
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    res_f2[p]  = acc[p];
                    res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
                    sum_sq     = fmaf(res_f2[p].x, res_f2[p].x, fmaf(res_f2[p].y, res_f2[p].y, sum_sq));
                }
            }
            int4 out_r;
            std::memcpy(&out_r, res_bf2, sizeof(out_r));
            st_global(r_ptr, out_r);
        }

        sum_sq = GroupReduceSum<32>(sum_sq);
        if (lane_in_warp == 0) {
            smem_reduce[warp_idx] = sum_sq;
        }
        __syncthreads();

        const float warp_val = (lane_in_warp < kNumWarps) ? smem_reduce[lane_in_warp] : 0.0f;
        const float total_sq = GroupReduceSum<32>(warp_val);
        const float rstd     = rsqrtf(fmaf(total_sq, inv_K, eps));

        __nv_bfloat162            y_bf2[4];
        [[maybe_unused]] uint32_t exp_biased   = 0u;
        float                     y_scale      = 0.0f;
        float                     local_absmax = quant_eps;

        if (valid_group) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2         w2  = __bfloat1622float2(w_bf2[p]);
                const float          y0  = res_f2[p].x * rstd * (w2.x + w_bias);
                const float          y1  = res_f2[p].y * rstd * (w2.y + w_bias);
                const __nv_bfloat162 ybf = __float22bfloat162_rn(make_float2(y0, y1));
                y_bf2[p]                 = ybf;
                const float2 yf          = __bfloat1622float2(ybf);
                local_absmax             = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
            }

            if constexpr (RETURN_BF16) {
                int4 out_bf16;
                std::memcpy(&out_bf16, y_bf2, sizeof(out_bf16));
                st_global(reinterpret_cast<int4*>(output_bf16 + r * stride_bf16_row + col_off), out_bf16);
            }
        }

        local_absmax = GroupReduceMax<16>(local_absmax);

        if (valid_group) {
            if constexpr (SCALE_UE8M0) {
                const float    s_raw  = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
                const uint32_t s_bits = __float_as_uint(s_raw);
                exp_biased            = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
                exp_biased            = exp_biased < 254u ? exp_biased : 254u;
                y_scale               = __uint_as_float((254u - exp_biased) << 23);
                if (lane16 == 0) {
                    s_exp[group_idx] = static_cast<uint8_t>(exp_biased);
                }
            } else {
                const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
                y_scale           = 1.0f / s_inv;
                if (lane16 == 0) {
                    static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + r] = s_inv;
                }
            }
        }

        if constexpr (SCALE_UE8M0) {
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < scale_cols) {
                const int      base_g = static_cast<int>(threadIdx.x) * 4;
                const uint32_t packed = static_cast<uint32_t>(s_exp[base_g + 0])
                                        | (static_cast<uint32_t>(s_exp[base_g + 1]) << 8)
                                        | (static_cast<uint32_t>(s_exp[base_g + 2]) << 16)
                                        | (static_cast<uint32_t>(s_exp[base_g + 3]) << 24);
                static_cast<uint32_t*>(output_s)[static_cast<int64_t>(threadIdx.x) * aligned_M + r] = packed;
            }
            if (r + grid_cnt < M) {
                __syncthreads();
            }
        }

        if (valid_group) {
            __nv_fp8x2_storage_t out_fp8x2[4];
            const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __bfloat1622float2(y_bf2[p]);
                float2       q2 = fmul2_rn(f2, y_scale_2);
                q2.x            = fminf(fmaxf(q2.x, -448.0f), 448.0f);
                q2.y            = fminf(fmaxf(q2.y, -448.0f), 448.0f);
                out_fp8x2[p]    = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
            }
            int2 out_i2;
            std::memcpy(&out_i2, out_fp8x2, sizeof(out_i2));
            st_global_i2(reinterpret_cast<int2*>(output_q + r * stride_q_row + col_off), out_i2);
        }
    }

    release_slot_consumed<TP_SIZE>(peers, local_ctrl, 0, slot, seq, true);
}

// ============================================================================
// Kernel 2: Argmax [2, B] int32 AllGather over Channel 1 (single-CTA low latency)
// ============================================================================

template<int TP_SIZE>
__global__ void __launch_bounds__(256) nvlink_argmax_allgather_kernel(const NvlinkPeerPtrs    peers,
                                                                      const int32_t* __restrict__ local_packed,
                                                                      int32_t* __restrict__       gathered_packed,
                                                                      const int                   B) {
    auto*         local_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[peers.my_rank] + kCtrlOffset);
    const uint64_t seq       = local_ctrl->d_step[kArgmaxCh] + 1ull;
    const int      slot      = static_cast<int>((seq - 1ull) & static_cast<uint64_t>(kNvlinkSlots - 1));
    const size_t   slot_off  = kCh1Offset + static_cast<size_t>(slot) * 2 * kNvlinkMaxArgmaxBs * sizeof(int32_t);

    wait_slot_consumed<TP_SIZE>(local_ctrl, kArgmaxCh, slot, seq);

    auto*     local_ch1 = reinterpret_cast<int32_t*>(peers.base[peers.my_rank] + slot_off);
    const int n_elems   = 2 * B;
    for (int i = static_cast<int>(threadIdx.x); i < n_elems; i += static_cast<int>(blockDim.x)) {
        local_ch1[i] = local_packed[i];
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < TP_SIZE) {
        auto* peer_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[threadIdx.x] + kCtrlOffset);
        st_release_sys_u64(&peer_ctrl->ready[kArgmaxCh][slot][peers.my_rank], seq);
        const uint64_t* flag = &local_ctrl->ready[kArgmaxCh][slot][threadIdx.x];
        while (ld_acquire_sys_u64(flag) < seq) {
        }
    }
    __syncthreads();

    for (int p = 0; p < TP_SIZE; ++p) {
        const auto* peer_ch1 = reinterpret_cast<const int32_t*>(peers.base[p] + slot_off);
        int32_t*    dst_p    = gathered_packed + static_cast<int64_t>(p) * n_elems;
        for (int i = static_cast<int>(threadIdx.x); i < n_elems; i += static_cast<int>(blockDim.x)) {
            dst_p[i] = peer_ch1[i];
        }
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < TP_SIZE) {
        auto* peer_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[threadIdx.x] + kCtrlOffset);
        st_release_sys_u64(&peer_ctrl->consumed[kArgmaxCh][slot][peers.my_rank],
                           seq + static_cast<uint64_t>(kNvlinkSlots));
    }
    if (threadIdx.x == 0) {
        local_ctrl->d_step[kArgmaxCh] = seq;
    }
}

void validateCommonNormQuantArgs(const at::Tensor&                hidden_states,
                                 const std::optional<at::Tensor>& residual,
                                 const at::Tensor&                weight,
                                 int64_t                          M,
                                 int64_t                          K) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == at::ScalarType::BFloat16
                    && hidden_states.dim() == 2,
                "nvlink fused ar+norm+quant: hidden_states must be 2D CUDA BF16");
    TORCH_CHECK(hidden_states.stride(1) == 1 && hidden_states.stride(0) % 8 == 0,
                "nvlink fused ar+norm+quant: hidden_states strides must be 16B aligned");
    TORCH_CHECK(M == 0 || reinterpret_cast<uintptr_t>(hidden_states.data_ptr()) % 16 == 0,
                "nvlink fused ar+norm+quant: hidden_states pointer must be 16B aligned");
    TORCH_CHECK(K > 0 && K % 128 == 0 && K <= kNvlinkMaxHidden,
                "nvlink fused ar+norm+quant: hidden size K must satisfy 0 < K <= 8192 and K % 128 == 0");

    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::ScalarType::BFloat16 && weight.dim() == 1
                    && weight.size(0) == K && weight.stride(0) == 1 && weight.device() == hidden_states.device(),
                "nvlink fused ar+norm+quant: weight must be 1D contiguous CUDA BF16 of size K");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "nvlink fused ar+norm+quant: weight pointer must be 16B aligned");

    if (residual.has_value()) {
        const auto& res = residual.value();
        TORCH_CHECK(res.is_cuda() && res.scalar_type() == at::ScalarType::BFloat16 && res.dim() == 2
                        && res.size(0) == M && res.size(1) == K && res.device() == hidden_states.device(),
                    "nvlink fused ar+norm+quant: residual shape/device/dtype mismatch");
        TORCH_CHECK(res.stride(1) == 1 && res.stride(0) % 8 == 0
                        && (M == 0 || reinterpret_cast<uintptr_t>(res.data_ptr()) % 16 == 0),
                    "nvlink fused ar+norm+quant: residual must be 16B aligned");
    }
}

uint64_t fnv1a64File(const char* path) {
    std::FILE* fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        return 0;
    }
    char         buf[128]{};
    const size_t n = std::fread(buf, 1, sizeof(buf), fp);
    std::fclose(fp);
    if (n == 0) {
        return 0;
    }
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        if (c == '\n' || c == '\r' || c == '\0') {
            break;
        }
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h != 0 ? h : 1ull;
}

uint64_t localBootHash() {
    uint64_t h = fnv1a64File("/proc/sys/kernel/random/boot_id");
    if (h == 0) {
        h = fnv1a64File("/etc/machine-id");
    }
    return h;
}

uint64_t localInstanceId() {
    static std::mutex           mu;
    static pid_t                cached_pid = -1;
    static uint64_t             cached_id  = 0;
    std::lock_guard<std::mutex> lock(mu);
    const pid_t                 pid = getpid();
    if (cached_id == 0 || cached_pid != pid) {
        std::random_device rd;
        uint64_t           v = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        v ^= static_cast<uint64_t>(pid) * 0x9e3779b97f4a7c15ull;
        cached_id  = (v != 0) ? v : 1ull;
        cached_pid = pid;
    }
    return cached_id;
}

}  // namespace

// ============================================================================
// Host IPC Lifecycle & Launch Entrypoints
// ============================================================================

at::Tensor nvlink_ar_create_handle(int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    TORCH_CHECK(tp_size == 2 || tp_size == 4 || tp_size == 8,
                "nvlink_ar_create_handle: tp_size must be 2, 4, or 8, got ",
                tp_size);
    TORCH_CHECK(tp_rank >= 0 && tp_rank < tp_size,
                "nvlink_ar_create_handle: invalid tp_rank ",
                tp_rank,
                " for tp_size ",
                tp_size);
    TORCH_CHECK(device_id >= 0, "nvlink_ar_create_handle: device_id must be non-negative");

    std::lock_guard<std::mutex> lock(g_state_mu);
    g_fast_state.store(nullptr, std::memory_order_release);
    cleanupStateLocked(g_active_state);
    cleanupStateLocked(g_pending_state);

    auto state       = std::make_shared<NvlinkWorkspaceState>();
    state->device_id = static_cast<int>(device_id);
    state->tp_rank   = static_cast<int>(tp_rank);
    state->tp_size   = static_cast<int>(tp_size);

    int prev_dev = -1;
    C10_CUDA_CHECK(cudaGetDevice(&prev_dev));
    C10_CUDA_CHECK(cudaSetDevice(state->device_id));

    cudaError_t err = cudaDeviceGetAttribute(&state->sm_count, cudaDevAttrMultiProcessorCount, state->device_id);
    if (err != cudaSuccess) {
        state->sm_count = 1;
        (void)cudaGetLastError();
    }

    err = cudaMalloc(reinterpret_cast<void**>(&state->local_ws), kTotalWsBytes);
    if (err != cudaSuccess) {
        if (prev_dev >= 0 && prev_dev != state->device_id) {
            (void)cudaSetDevice(prev_dev);
        }
        TORCH_CHECK(false, "nvlink_ar_create_handle: cudaMalloc failed: ", cudaGetErrorString(err));
    }

    NvlinkCtrlBlock init_ctrl{};
    for (int ch = 0; ch < kNvlinkNumChannels; ++ch) {
        for (int s = 0; s < kNvlinkSlots; ++s) {
            for (int r = 0; r < kNvlinkMaxTp; ++r) {
                init_ctrl.consumed[ch][s][r] = static_cast<uint64_t>(kNvlinkSlots);
            }
        }
    }
    C10_CUDA_CHECK(cudaMemset(state->local_ws, 0, kTotalWsBytes));
    C10_CUDA_CHECK(cudaMemcpy(state->local_ws + kCtrlOffset, &init_ctrl, sizeof(init_ctrl), cudaMemcpyHostToDevice));
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    NvlinkIpcHandlePacket pkt{};
    err = cudaIpcGetMemHandle(&pkt.ipc_handle, state->local_ws);
    if (prev_dev >= 0 && prev_dev != state->device_id) {
        (void)cudaSetDevice(prev_dev);
    }
    if (err != cudaSuccess) {
        cleanupStateLocked(state);
        TORCH_CHECK(false, "nvlink_ar_create_handle: cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    }
    pkt.raw_ptr     = reinterpret_cast<uint64_t>(state->local_ws);
    pkt.instance_id = localInstanceId();
    pkt.boot_hash   = localBootHash();
    pkt.pid         = static_cast<int64_t>(getpid());
    pkt.device_id   = static_cast<int32_t>(device_id);
    pkt.tp_rank     = static_cast<int32_t>(tp_rank);
    pkt.tp_size     = static_cast<int32_t>(tp_size);

    g_pending_state = std::move(state);

    at::Tensor out = at::empty({static_cast<int64_t>(sizeof(NvlinkIpcHandlePacket))},
                               at::TensorOptions().dtype(at::ScalarType::Byte).device(at::kCPU));
    std::memcpy(out.data_ptr(), &pkt, sizeof(NvlinkIpcHandlePacket));
    return out;
}

bool nvlink_ar_connect_peers(const at::Tensor& all_handles_u8, int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    TORCH_CHECK(!all_handles_u8.is_cuda() && all_handles_u8.scalar_type() == at::ScalarType::Byte
                    && all_handles_u8.is_contiguous(),
                "nvlink_ar_connect_peers: all_handles_u8 must be contiguous CPU uint8 tensor");
    TORCH_CHECK(all_handles_u8.numel() == tp_size * static_cast<int64_t>(sizeof(NvlinkIpcHandlePacket)),
                "nvlink_ar_connect_peers: unexpected handles byte length");

    std::lock_guard<std::mutex> lock(g_state_mu);
    if (!g_pending_state || g_pending_state->tp_rank != tp_rank || g_pending_state->tp_size != tp_size
        || g_pending_state->device_id != device_id || g_pending_state->local_ws == nullptr) {
        return false;
    }

    const int     prev_dev = [&]() {
        int d = -1;
        (void)cudaGetDevice(&d);
        return d;
    }();
    (void)cudaSetDevice(g_pending_state->device_id);

    const auto*    pkts      = reinterpret_cast<const NvlinkIpcHandlePacket*>(all_handles_u8.data_ptr<uint8_t>());
    const int64_t  local_pid = static_cast<int64_t>(getpid());
    const uint64_t local_instance_id = localInstanceId();
    const uint64_t local_boot_hash   = localBootHash();
    bool           ok                = true;

    for (int r = 0; r < static_cast<int>(tp_size); ++r) {
        const auto& pkt = pkts[r];
        if (pkt.tp_size != tp_size || pkt.tp_rank != r || pkt.raw_ptr == 0) {
            ok = false;
            break;
        }
        if (r == g_pending_state->tp_rank) {
            g_pending_state->peer_ws[r]         = g_pending_state->local_ws;
            g_pending_state->peer_opened_ipc[r] = false;
            continue;
        }
        if (pkt.boot_hash != 0 && local_boot_hash != 0 && pkt.boot_hash != local_boot_hash) {
            ok = false;
            break;
        }
        if (pkt.device_id != g_pending_state->device_id) {
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, g_pending_state->device_id, pkt.device_id) != cudaSuccess
                || can_access == 0) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            cudaError_t peer_err = cudaDeviceEnablePeerAccess(pkt.device_id, 0);
            if (peer_err != cudaSuccess && peer_err != cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            if (peer_err == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
            }
        }

        const bool same_process = (pkt.instance_id != 0 && pkt.instance_id == local_instance_id
                                   && pkt.boot_hash == local_boot_hash && pkt.pid == local_pid);
        if (same_process) {
            g_pending_state->peer_ws[r]         = reinterpret_cast<uint8_t*>(pkt.raw_ptr);
            g_pending_state->peer_opened_ipc[r] = false;
        } else {
            void*       remote_ptr = nullptr;
            cudaError_t ipc_err =
                cudaIpcOpenMemHandle(&remote_ptr, pkt.ipc_handle, cudaIpcMemLazyEnablePeerAccess);
            if (ipc_err != cudaSuccess || remote_ptr == nullptr) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            g_pending_state->peer_ws[r]         = static_cast<uint8_t*>(remote_ptr);
            g_pending_state->peer_opened_ipc[r] = true;
        }
    }

    if (prev_dev >= 0 && prev_dev != g_pending_state->device_id) {
        (void)cudaSetDevice(prev_dev);
    }

    if (!ok) {
        cleanupStateLocked(g_pending_state);
        return false;
    }

    g_pending_state->connected = true;
    g_active_state             = std::move(g_pending_state);
    g_fast_state.store(g_active_state.get(), std::memory_order_release);
    return true;
}

void nvlink_ar_destroy() {
    std::lock_guard<std::mutex> lock(g_state_mu);
    g_fast_state.store(nullptr, std::memory_order_release);
    cleanupStateLocked(g_active_state);
    cleanupStateLocked(g_pending_state);
}

bool nvlink_ar_is_ready() {
    return getReadyState() != nullptr;
}

uintptr_t nvlink_ipc_argmax_gather_fn_ptr() {
    return reinterpret_cast<uintptr_t>(&nvlink_ipc_argmax_gather_impl);
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> nvlink_fused_ar_res_norm_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16,
    bool                             scale_ue8m0,
    bool                             plus_one) {
    const NvlinkWorkspaceState* state = getReadyState();
    TORCH_CHECK(state != nullptr, "nvlink_fused_ar_res_norm_quant: NVLink IPC workspace is not initialized");
    const int tp_size = state->tp_size;
    TORCH_CHECK(hidden_states.dim() == 2, "nvlink_fused_ar_res_norm_quant: hidden_states must be 2D");
    const int64_t M = hidden_states.size(0);
    const int64_t K = hidden_states.size(1);
    TORCH_CHECK(M <= kNvlinkMaxDecodeRows,
                "nvlink_fused_ar_res_norm_quant: M=",
                M,
                " exceeds 1-shot decode cap ",
                kNvlinkMaxDecodeRows);
    validateCommonNormQuantArgs(hidden_states, residual, weight, M, K);

    const c10::cuda::CUDAGuard device_guard(hidden_states.device());
    const int                  H           = static_cast<int>(K);
    const int                  ngroups     = H / 128;
    const int                  scale_cols  = (ngroups + 3) / 4;
    const int                  scale_dim   = scale_ue8m0 ? scale_cols : ngroups;
    const int64_t              aligned_M   = (M + 3) / 4 * 4;
    const auto                 scale_dtype = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;

    at::Tensor                y_fp8  = at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor                scales_s = at::empty({scale_dim, aligned_M}, hidden_states.options().dtype(scale_dtype));
    at::Tensor                scales = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});
    std::optional<at::Tensor> y_bf16 = std::nullopt;
    if (return_bf16) {
        y_bf16 = at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::BFloat16));
    }
    at::Tensor r_out =
        residual.has_value() ? residual.value() : at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::BFloat16));

    if (M > 0) {
        const NvlinkPeerPtrs peers  = makePeerPtrs(state);
        const int            g_cap  = std::max(1, std::min(state->sm_count, 64));
        const unsigned int   grid_x = static_cast<unsigned int>(std::min<int64_t>(M, g_cap));
        cudaStream_t         stream = at::cuda::getCurrentCUDAStream().stream();

        auto launch = [&](auto bt_tag, auto tp_tag, auto res_tag, auto bf16_tag, auto ue8_tag) {
            constexpr int  BT     = decltype(bt_tag)::value;
            constexpr int  TP     = decltype(tp_tag)::value;
            constexpr bool HAS_R  = decltype(res_tag)::value;
            constexpr bool RET_B  = decltype(bf16_tag)::value;
            constexpr bool UE8M0  = decltype(ue8_tag)::value;
            nvlink_fused_ar_res_norm_quant_kernel<BT, TP, HAS_R, RET_B, UE8M0><<<grid_x, BT, 0, stream>>>(
                peers,
                reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()),
                scales_s.data_ptr(),
                RET_B ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr,
                M,
                H,
                hidden_states.stride(0),
                r_out.stride(0),
                y_fp8.stride(0),
                RET_B ? y_bf16->stride(0) : 0,
                aligned_M,
                1.0f / static_cast<float>(H),
                ngroups,
                scale_cols,
                static_cast<float>(eps),
                1e-4f,
                plus_one ? 1.0f : 0.0f);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };

        auto dispatch_flags = [&](auto bt_tag, auto tp_tag) {
            auto dispatch_scale = [&](auto res_tag, auto bf16_tag) {
                if (scale_ue8m0) {
                    launch(bt_tag, tp_tag, res_tag, bf16_tag, std::true_type{});
                } else {
                    launch(bt_tag, tp_tag, res_tag, bf16_tag, std::false_type{});
                }
            };
            auto dispatch_bf16 = [&](auto res_tag) {
                if (return_bf16) {
                    dispatch_scale(res_tag, std::true_type{});
                } else {
                    dispatch_scale(res_tag, std::false_type{});
                }
            };
            if (residual.has_value()) {
                dispatch_bf16(std::true_type{});
            } else {
                dispatch_bf16(std::false_type{});
            }
        };

        auto dispatch_tp = [&](auto bt_tag) {
            if (tp_size == 2) {
                dispatch_flags(bt_tag, std::integral_constant<int, 2>{});
            } else if (tp_size == 4) {
                dispatch_flags(bt_tag, std::integral_constant<int, 4>{});
            } else {
                dispatch_flags(bt_tag, std::integral_constant<int, 8>{});
            }
        };

        if (ngroups <= 32) {
            dispatch_tp(std::integral_constant<int, 512>{});
        } else if (ngroups <= 40) {
            dispatch_tp(std::integral_constant<int, 640>{});
        } else {
            dispatch_tp(std::integral_constant<int, 1024>{});
        }
    }

    return std::make_tuple(y_fp8, scales, y_bf16, r_out);
}

bool nvlink_ipc_argmax_gather_impl(const int32_t* local_packed,
                                   int32_t*       gathered_packed,
                                   int64_t        batch_size,
                                   int64_t        tp_size,
                                   cudaStream_t   stream) {
    const NvlinkWorkspaceState* state = getReadyState();
    if (state == nullptr || state->tp_size != tp_size || local_packed == nullptr || gathered_packed == nullptr
        || batch_size <= 0 || batch_size > kNvlinkMaxArgmaxBs) {
        return false;
    }

    const NvlinkPeerPtrs peers     = makePeerPtrs(state);
    const int            B         = static_cast<int>(batch_size);
    const int            threads   = std::min(256, std::max(32, ((2 * B + 31) / 32) * 32));

    if (tp_size == 2) {
        nvlink_argmax_allgather_kernel<2><<<1, threads, 0, stream>>>(peers, local_packed, gathered_packed, B);
    } else if (tp_size == 4) {
        nvlink_argmax_allgather_kernel<4><<<1, threads, 0, stream>>>(peers, local_packed, gathered_packed, B);
    } else if (tp_size == 8) {
        nvlink_argmax_allgather_kernel<8><<<1, threads, 0, stream>>>(peers, local_packed, gathered_packed, B);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

at::Tensor nvlink_argmax_allgather_cuda(const at::Tensor&                  packed_local,
                                        const std::optional<at::Tensor>& packed_gathered) {
    const NvlinkWorkspaceState* state = getReadyState();
    TORCH_CHECK(state != nullptr, "nvlink_argmax_allgather: NVLink IPC workspace is not initialized");
    TORCH_CHECK(packed_local.is_cuda() && packed_local.scalar_type() == at::ScalarType::Int && packed_local.dim() == 2
                    && packed_local.size(0) == 2 && packed_local.is_contiguous(),
                "nvlink_argmax_allgather: packed_local must be contiguous CUDA int32 [2, B]");

    const int64_t B       = packed_local.size(1);
    const int     tp_size = state->tp_size;
    TORCH_CHECK(B > 0 && B <= kNvlinkMaxArgmaxBs,
                "nvlink_argmax_allgather: batch size B must be in [1, ",
                kNvlinkMaxArgmaxBs,
                "]");

    at::Tensor out;
    if (packed_gathered.has_value()) {
        out = packed_gathered.value();
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::ScalarType::Int && out.dim() == 2
                        && out.size(0) == static_cast<int64_t>(tp_size) * 2 && out.size(1) == B && out.is_contiguous()
                        && out.device() == packed_local.device(),
                    "nvlink_argmax_allgather: packed_gathered must be contiguous CUDA int32 [tp*2, B]");
    } else {
        out = at::empty({static_cast<int64_t>(tp_size) * 2, B}, packed_local.options());
    }

    const c10::cuda::CUDAGuard device_guard(packed_local.device());
    cudaStream_t               stream = at::cuda::getCurrentCUDAStream().stream();
    const bool                 ok     = nvlink_ipc_argmax_gather_impl(
        packed_local.data_ptr<int32_t>(), out.data_ptr<int32_t>(), B, tp_size, stream);
    TORCH_CHECK(ok, "nvlink_argmax_allgather: kernel launch failed");
    return out;
}

}  // namespace rtp_llm
