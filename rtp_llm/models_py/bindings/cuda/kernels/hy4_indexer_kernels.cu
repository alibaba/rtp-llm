#include "rtp_llm/models_py/bindings/cuda/kernels/hy4_indexer_kernels.h"

#if defined(RTP_HY4_CUDA_ENABLED) && !defined(USE_ROCM) && !defined(USE_PPU)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace torch_ext {
namespace {

constexpr int kD = 128;
constexpr int kRatio = 4;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kFp16Max = 65504.0f;

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t mix128(uint64_t acc, const uint4& u) {
    const uint64_t lo =
        (static_cast<uint64_t>(u.x) | (static_cast<uint64_t>(u.y) << 32)) ^ 0xa0761d6478bd642fULL;
    const uint64_t hi =
        (static_cast<uint64_t>(u.z) | (static_cast<uint64_t>(u.w) << 32)) ^ 0xe7037ed1a0b428dbULL;
    return splitmix64(acc ^ (lo * 0x9e3779b97f4a7c15ULL + hi));
}

__device__ __forceinline__ uint64_t pack_tag_w0(int32_t g_start, int32_t cached_groups, bool has_rope) {
    const uint64_t g0_bits = static_cast<uint64_t>(static_cast<uint32_t>(g_start));
    const uint64_t cnt_bits = static_cast<uint64_t>(static_cast<uint16_t>(cached_groups)) << 32;
    const uint64_t flg_bits = (has_rope ? 1ULL : 0ULL) << 48;
    return g0_bits | cnt_bits | flg_bits;
}

__device__ __forceinline__ uint4 load_cg_u128(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t load_cg_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

template <bool IS_FP8_SRC, bool FAST_ONLY = false>
__device__ __forceinline__ uint64_t compute_block_digest_warp(
    const void* __restrict__     src_flat,
    int32_t                      bid,
    int64_t                      row_stride,
    int32_t                      g_start,
    int32_t                      cached_groups,
    bool                         has_rope,
    const int64_t* __restrict__  pos_ptr,
    int64_t                      pos_len,
    int64_t                      p_s0,
    int64_t                      p_s1,
    int64_t                      p_s2,
    int32_t                      b,
    uint64_t                     weight_sig,
    int                          lane) {
    const uint64_t hdr = splitmix64(
        weight_sig ^ (static_cast<uint64_t>(static_cast<uint32_t>(g_start)) << 32) ^
        (static_cast<uint64_t>(cached_groups) << 16) ^
        (has_rope ? 0x9e3779b97f4a7c15ULL : 0x517cc1b727220a95ULL) ^
        static_cast<uint64_t>(lane));

    const int tok_count = cached_groups * kRatio;
    uint64_t rope_mix = 0ULL;
    if (has_rope && cached_groups > 0 && lane < 4) {
        const int32_t g_samp =
            (lane == 0)
                ? 0
                : ((lane == 3) ? (cached_groups - 1) : ((lane * (cached_groups - 1)) / 3));
        const int64_t tok = static_cast<int64_t>(g_start + g_samp) * kRatio;
        int64_t p0 = tok;
        int64_t p1 = tok;
        int64_t p2 = tok;
        if (pos_ptr != nullptr && tok < pos_len) {
            const int64_t off = static_cast<int64_t>(b) * p_s0 + tok * p_s1;
            p0 = pos_ptr[off];
            p1 = pos_ptr[off + p_s2];
            p2 = pos_ptr[off + 2 * p_s2];
        }
        rope_mix = splitmix64(static_cast<uint64_t>(p0) ^
                              (static_cast<uint64_t>(p1) * 0x9e3779b97f4a7c15ULL));
        rope_mix = splitmix64(rope_mix ^ static_cast<uint64_t>(p2));
    }

    uint64_t acc_fast = hdr;
    if (lane < 8 && tok_count > 0) {
        const int t =
            (tok_count <= 1) ? 0 : ((lane == 7) ? (tok_count - 1) : ((lane * (tok_count - 1)) / 7));
        if constexpr (IS_FP8_SRC) {
            const uint8_t* blk_bytes =
                static_cast<const uint8_t*>(src_flat) + static_cast<int64_t>(bid) * row_stride;
            const uint8_t* tp = blk_bytes + static_cast<int64_t>(t) * 132;
            const uint32_t p = load_cg_u32(tp + ((t & 31) * 4));
            const uint32_t s = load_cg_u32(tp + 128);
            const uint64_t m = static_cast<uint64_t>(p) | (static_cast<uint64_t>(s) << 32);
            acc_fast = splitmix64(acc_fast ^ m);
        } else {
            const __nv_bfloat16* blk_base =
                static_cast<const __nv_bfloat16*>(src_flat) + static_cast<int64_t>(bid) * row_stride;
            const uint4 u = load_cg_u128(
                blk_base + static_cast<int64_t>(t) * kD + ((t & 15) * 8));
            acc_fast = mix128(acc_fast, u);
        }
    }
    if (has_rope && cached_groups > 0 && lane < 4) {
        acc_fast = splitmix64(acc_fast ^ rope_mix);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_fast ^= __shfl_xor_sync(0xffffffffu, acc_fast, off);
    }
    const uint32_t h_fast32 = static_cast<uint32_t>(acc_fast ^ (acc_fast >> 32));
    if constexpr (FAST_ONLY) {
        return static_cast<uint64_t>(h_fast32);
    }

    uint64_t acc_full = hdr;
    if constexpr (IS_FP8_SRC) {
        const uint8_t* blk_bytes =
            static_cast<const uint8_t*>(src_flat) + static_cast<int64_t>(bid) * row_stride;
        for (int t = lane; t < tok_count; t += 32) {
            const uint8_t* tp = blk_bytes + static_cast<int64_t>(t) * 132;
            const uint32_t p = load_cg_u32(tp + ((t & 31) * 4));
            const uint32_t s = load_cg_u32(tp + 128);
            const uint64_t m = static_cast<uint64_t>(p) | (static_cast<uint64_t>(s) << 32);
            acc_full = splitmix64(acc_full ^ m);
        }
    } else {
        const __nv_bfloat16* blk_base =
            static_cast<const __nv_bfloat16*>(src_flat) + static_cast<int64_t>(bid) * row_stride;
        int t = lane;
        for (; t + 32 < tok_count; t += 64) {
            const uint4 u0 = load_cg_u128(
                blk_base + static_cast<int64_t>(t) * kD + ((t & 15) * 8));
            const uint4 u1 = load_cg_u128(
                blk_base + static_cast<int64_t>(t + 32) * kD + (((t + 32) & 15) * 8));
            const uint64_t m0 =
                (static_cast<uint64_t>(u0.x) | (static_cast<uint64_t>(u0.y) << 32)) ^
                ((static_cast<uint64_t>(u1.x) | (static_cast<uint64_t>(u1.y) << 32)) *
                 0x9e3779b97f4a7c15ULL);
            const uint64_t m1 =
                (static_cast<uint64_t>(u0.z) | (static_cast<uint64_t>(u0.w) << 32)) ^
                ((static_cast<uint64_t>(u1.z) | (static_cast<uint64_t>(u1.w) << 32)) *
                 0xbf58476d1ce4e5b9ULL);
            acc_full = splitmix64(acc_full ^ m0 ^ m1);
        }
        if (t < tok_count) {
            const uint4 u = load_cg_u128(
                blk_base + static_cast<int64_t>(t) * kD + ((t & 15) * 8));
            acc_full = mix128(acc_full, u);
        }
    }
    if (has_rope && cached_groups > 0 && lane < 4) {
        acc_full = splitmix64(acc_full ^ rope_mix);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_full ^= __shfl_xor_sync(0xffffffffu, acc_full, off);
    }
    const uint32_t h_full32 = static_cast<uint32_t>(acc_full ^ (acc_full >> 32));
    return (static_cast<uint64_t>(h_full32) << 32) | static_cast<uint64_t>(h_fast32);
}

// =========================================================================
// Kernel 1A: Reduce [B, S] query_group_index -> [B] max_rlen (when S > 32)
// =========================================================================
template <typename QgiT>
__global__ void hy4_reduce_max_rlen_kernel(
    const QgiT* __restrict__ qgi,
    int32_t* __restrict__    out_max,
    int64_t                  B,
    int64_t                  S) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= B) {
        return;
    }
    int32_t mx = 0;
    const QgiT* row = qgi + b * S;
    for (int64_t s = static_cast<int64_t>(threadIdx.x); s < S; s += blockDim.x) {
        const int32_t v = static_cast<int32_t>(row[s]);
        if (v > mx) {
            mx = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int32_t o = __shfl_xor_sync(0xffffffffu, mx, off);
        if (o > mx) {
            mx = o;
        }
    }
    __shared__ int32_t s_mx[8];
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (lane == 0) {
        s_mx[warp_id] = mx;
    }
    __syncthreads();
    if (warp_id == 0) {
        int32_t v = (lane < static_cast<int>(blockDim.x >> 5)) ? s_mx[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int32_t o = __shfl_xor_sync(0xffffffffu, v, off);
            if (o > v) {
                v = o;
            }
        }
        if (lane == 0) {
            out_max[b] = v;
        }
    }
}

// =========================================================================
// Kernel 1B: Scan all (b, p) pages in parallel (1 warp per page), zero host
// sync, emit deduplicated dirty blocks via atomicMax(pending_need[bid]).
// =========================================================================
template <typename QgiT, typename WsT, bool HAS_WRITE_STARTS, bool SMALL_S_QGI, bool IS_FP8_SRC>
__global__ void __launch_bounds__(256) hy4_scan_dirty_blocks_kernel(
    const void* __restrict__          src_flat,
    const int32_t* __restrict__       table,
    const QgiT* __restrict__          qgi,
    const int32_t* __restrict__       max_rlen_pre,
    const WsT* __restrict__           write_starts,
    const uint64_t* __restrict__      block_tags,
    int32_t* __restrict__             pending_need,
    int32_t* __restrict__             dirty_list,
    int32_t* __restrict__             dirty_meta,
    const int64_t* __restrict__       pos_ptr,
    int64_t                           pos_len,
    int64_t                           p_s0,
    int64_t                           p_s1,
    int64_t                           p_s2,
    int32_t                           B,
    int32_t                           S,
    int32_t                           width,
    int32_t                           n_pages_k,
    int32_t                           seq,
    int64_t                           row_stride,
    int32_t                           n_blocks,
    bool                              has_rope,
    uint64_t                          weight_sig,
    bool                              force_repool_all) {
    const int64_t global_warp =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t total_pages = static_cast<int64_t>(B) * n_pages_k;
    if (global_warp >= total_pages) {
        return;
    }

    const int32_t b = static_cast<int32_t>(global_warp / n_pages_k);
    const int32_t p = static_cast<int32_t>(global_warp % n_pages_k);
    const int32_t g_per_blk = seq >> 2;

    int32_t max_rlen = 0;
    if constexpr (SMALL_S_QGI) {
        if (S == 1) {
            if (lane == 0) {
                max_rlen = static_cast<int32_t>(__ldg(&qgi[b]));
            }
            max_rlen = __shfl_sync(0xffffffffu, max_rlen, 0);
        } else {
            int32_t mx = (lane < S) ? static_cast<int32_t>(__ldg(&qgi[static_cast<int64_t>(b) * S + lane])) : 0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const int32_t o = __shfl_xor_sync(0xffffffffu, mx, off);
                if (o > mx) {
                    mx = o;
                }
            }
            max_rlen = mx;
        }
    } else {
        if (lane == 0) {
            max_rlen = __ldg(&max_rlen_pre[b]);
        }
        max_rlen = __shfl_sync(0xffffffffu, max_rlen, 0);
    }

    const int32_t g_start = p * g_per_blk;
    const int32_t rem = max_rlen - g_start;
    if (rem <= 0) {
        return;
    }
    const int32_t needed = (rem < g_per_blk) ? rem : g_per_blk;
    int32_t bid = 0;
    if (lane == 0) {
        bid = __ldg(&table[static_cast<int64_t>(b) * width + p]);
    }
    bid = __shfl_sync(0xffffffffu, bid, 0);
    if (bid < 0 || bid >= n_blocks) {
        return;
    }

    int dirty_write_i = force_repool_all ? 1 : 0;
    if (!dirty_write_i && HAS_WRITE_STARTS) {
        if (lane == 0) {
            const int64_t ws = static_cast<int64_t>(__ldg(&write_starts[b]));
            const int64_t needed_tok_end =
                static_cast<int64_t>(p) * seq + static_cast<int64_t>(needed) * kRatio;
            if (ws < needed_tok_end) {
                dirty_write_i = 1;
            }
        }
        dirty_write_i = __shfl_sync(0xffffffffu, dirty_write_i, 0);
    }

    uint64_t old_w0 = 0;
    uint64_t old_w1 = 0;
    int check_digest = 0;
    if (!dirty_write_i) {
        if (lane == 0) {
            const longlong2 tag_pair =
                __ldg(reinterpret_cast<const longlong2*>(&block_tags[static_cast<int64_t>(bid) * 2]));
            old_w0 = static_cast<uint64_t>(tag_pair.x);
            old_w1 = static_cast<uint64_t>(tag_pair.y);
            const uint32_t old_g0 = static_cast<uint32_t>(old_w0 & 0xffffffffULL);
            const int32_t old_cached = static_cast<int32_t>((old_w0 >> 32) & 0xffffULL);
            const bool old_rope = (((old_w0 >> 48) & 1ULL) != 0ULL);
            if (old_g0 == static_cast<uint32_t>(g_start) && old_cached >= needed &&
                old_cached <= g_per_blk && old_rope == has_rope) {
                check_digest = 1;
            }
        }
        check_digest = __shfl_sync(0xffffffffu, check_digest, 0);
    }

    bool hit = false;
    if (check_digest) {
        const int32_t old_cached =
            __shfl_sync(0xffffffffu, static_cast<int32_t>((old_w0 >> 32) & 0xffffULL), 0);
        old_w1 = __shfl_sync(0xffffffffu, old_w1, 0);
        if constexpr (HAS_WRITE_STARTS) {
            const uint64_t h = compute_block_digest_warp<IS_FP8_SRC, true>(src_flat,
                                                                           bid,
                                                                           row_stride,
                                                                           g_start,
                                                                           old_cached,
                                                                           has_rope,
                                                                           pos_ptr,
                                                                           pos_len,
                                                                           p_s0,
                                                                           p_s1,
                                                                           p_s2,
                                                                           b,
                                                                           weight_sig,
                                                                           lane);
            hit = (static_cast<uint32_t>(h) == static_cast<uint32_t>(old_w1));
        } else {
            const uint64_t h = compute_block_digest_warp<IS_FP8_SRC, false>(src_flat,
                                                                            bid,
                                                                            row_stride,
                                                                            g_start,
                                                                            old_cached,
                                                                            has_rope,
                                                                            pos_ptr,
                                                                            pos_len,
                                                                            p_s0,
                                                                            p_s1,
                                                                            p_s2,
                                                                            b,
                                                                            weight_sig,
                                                                            lane);
            hit = (h == old_w1);
        }
    }

    if (!hit && lane == 0) {
        const int32_t prev = atomicMax(&pending_need[bid], needed);
        if (prev == 0) {
            const int32_t slot = atomicAdd(&dirty_meta[0], 1);
            dirty_list[static_cast<int64_t>(slot) * 3 + 0] = bid;
            dirty_list[static_cast<int64_t>(slot) * 3 + 1] = b;
            dirty_list[static_cast<int64_t>(slot) * 3 + 2] = p;
        }
    }
}

// =========================================================================
// Shared Tensor-Core Group Pooler Device Helper (mma.sync.m16n8k16, FP16)
// Pool up to 8 groups (32 tokens) per iteration with SMEM-resident W_g & W_v.
// =========================================================================

__device__ __forceinline__ void ldmatrix_x4_a(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const half* ptr) {
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(s_addr));
}

__device__ __forceinline__ void ldmatrix_x2_b(uint32_t& b0, uint32_t& b1, const half* ptr) {
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(s_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float&       d0,
    float&       d1,
    float&       d2,
    float&       d3,
    uint32_t     a0,
    uint32_t     a1,
    uint32_t     a2,
    uint32_t     a3,
    uint32_t     b0,
    uint32_t     b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

struct PoolSharedStorage {
    __align__(16) half wg[128][136];
    __align__(16) half wv[128][136];
    __align__(16) half x[32][136];
    __align__(16) float ape[4][128];
    __align__(16) float kn[128];
    __align__(16) float rope_inv[32];
    __align__(16) int8_t rope_plane[32];
    __align__(16) float sq[2][4][4];
    __align__(16) __nv_bfloat16 out[8][128];
};

__device__ __forceinline__ void load_pool_weights_smem(
    PoolSharedStorage&     smem,
    const half* __restrict__ wgu,
    const half* __restrict__ wvu,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm,
    const float* __restrict__ rope_inv,
    const int8_t* __restrict__ rope_plane,
    int64_t                stride_ape_r,
    int                    tid) {
    // 256 threads load 128*128 halfs (2048 uint4s) -> 8 uint4 loads per thread
    for (int idx = tid; idx < 2048; idx += 256) {
        const int r = idx >> 4;          // 0..127
        const int c = (idx & 15) << 3;   // 0..120
        *reinterpret_cast<uint4*>(&smem.wg[r][c]) =
            *reinterpret_cast<const uint4*>(wgu + r * 128 + c);
        *reinterpret_cast<uint4*>(&smem.wv[r][c]) =
            *reinterpret_cast<const uint4*>(wvu + r * 128 + c);
    }
    // Load ape[4][128] (128 float4s), key_norm[128] (32 float4s), and optional rope tables
    if (tid < 128) {
        const int r = tid >> 5;          // 0..3
        const int c = (tid & 31) << 2;   // 0..124
        *reinterpret_cast<float4*>(&smem.ape[r][c]) =
            *reinterpret_cast<const float4*>(ape + r * stride_ape_r + c);
    }
    if (tid < 32) {
        const int c = tid << 2;
        *reinterpret_cast<float4*>(&smem.kn[c]) =
            *reinterpret_cast<const float4*>(key_norm + c);
        if (rope_inv != nullptr) {
            smem.rope_inv[tid] = rope_inv[tid];
            smem.rope_plane[tid] = rope_plane[tid];
        }
    }
    __syncthreads();
}

template <bool USE_DIRECT_ROPE, bool IS_MXFP8_OUT = false>
__device__ __forceinline__ void pool_8groups_from_sx_smem(
    PoolSharedStorage&          smem,
    void* __restrict__          out_ptr,
    int64_t                     g_out_base,
    int32_t                     valid_g,
    bool                        has_rope,
    const float* __restrict__   g_cos,
    const float* __restrict__   g_sin,
    int64_t                     g_rope_row0,
    const int64_t* __restrict__ pos_ptr,
    int64_t                     pos_len,
    int64_t                     p_s0,
    int64_t                     p_s1,
    int64_t                     p_s2,
    int32_t                     b_idx,
    int32_t                     g_abs_base,
    float                       sg2,
    float                       eps_v,
    int                         tid,
    int32_t                     g_per_blk = 0) {
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int wg_m = warp_id & 3;  // 0..3 -> 32 channels (2 m=16 tiles)
    const int wg_n = warp_id >> 2; // 0..1 -> 4 groups (2 n=8 tiles = 16 tokens)
    const int m_base = wg_m * 32;
    const int n_base = wg_n * 16;

    float gt[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            gt[mt][nt][0] = gt[mt][nt][1] = gt[mt][nt][2] = gt[mt][nt][3] = 0.0f;
        }
    }

    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0[4], a1[4], b0[2], b1[2];
        ldmatrix_x4_a(a0[0], a0[1], a0[2], a0[3], &smem.wg[m_base + (lane & 15)][k0 + ((lane >> 4) * 8)]);
        ldmatrix_x4_a(a1[0], a1[1], a1[2], a1[3], &smem.wg[m_base + 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]);
        ldmatrix_x2_b(b0[0], b0[1], &smem.x[n_base + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]);
        ldmatrix_x2_b(b1[0], b1[1], &smem.x[n_base + 8 + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]);

        mma_m16n8k16_f16(gt[0][0][0], gt[0][0][1], gt[0][0][2], gt[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1]);
        mma_m16n8k16_f16(gt[0][1][0], gt[0][1][1], gt[0][1][2], gt[0][1][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1]);
        mma_m16n8k16_f16(gt[1][0][0], gt[1][0][1], gt[1][0][2], gt[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1]);
        mma_m16n8k16_f16(gt[1][1][0], gt[1][1][1], gt[1][1][2], gt[1][1][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1]);
    }

    const int row_g = lane >> 2;  // 0..7
    const int tig = lane & 3;     // 0..3
    const int r_even = (tig & 1) * 2;
    const int r_odd = r_even + 1;

    float w_soft[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ch0 = m_base + mt * 16 + row_g;
        const int ch1 = ch0 + 8;
        const float ape_e0 = smem.ape[r_even][ch0] * kLog2E;
        const float ape_o0 = smem.ape[r_odd][ch0] * kLog2E;
        const float ape_e1 = smem.ape[r_even][ch1] * kLog2E;
        const float ape_o1 = smem.ape[r_odd][ch1] * kLog2E;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float g0 = gt[mt][nt][0] * sg2 + ape_e0;
            const float g1 = gt[mt][nt][1] * sg2 + ape_o0;
            const float og0 = __shfl_xor_sync(0xffffffffu, g0, 1);
            const float og1 = __shfl_xor_sync(0xffffffffu, g1, 1);
            const float gm_lo = fmaxf(fmaxf(g0, g1), fmaxf(og0, og1));
            const float e0 = exp2f(g0 - gm_lo);
            const float e1 = exp2f(g1 - gm_lo);
            const float invs_lo =
                1.0f / (e0 + e1 + __shfl_xor_sync(0xffffffffu, e0, 1) + __shfl_xor_sync(0xffffffffu, e1, 1));
            w_soft[mt][nt][0] = e0 * invs_lo;
            w_soft[mt][nt][1] = e1 * invs_lo;

            const float g2 = gt[mt][nt][2] * sg2 + ape_e1;
            const float g3 = gt[mt][nt][3] * sg2 + ape_o1;
            const float og2 = __shfl_xor_sync(0xffffffffu, g2, 1);
            const float og3 = __shfl_xor_sync(0xffffffffu, g3, 1);
            const float gm_hi = fmaxf(fmaxf(g2, g3), fmaxf(og2, og3));
            const float e2 = exp2f(g2 - gm_hi);
            const float e3 = exp2f(g3 - gm_hi);
            const float invs_hi =
                1.0f / (e2 + e3 + __shfl_xor_sync(0xffffffffu, e2, 1) + __shfl_xor_sync(0xffffffffu, e3, 1));
            w_soft[mt][nt][2] = e2 * invs_hi;
            w_soft[mt][nt][3] = e3 * invs_hi;
        }
    }

    // Value GEMM using W_v in smem (reuse `gt` accumulators!)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            gt[mt][nt][0] = gt[mt][nt][1] = gt[mt][nt][2] = gt[mt][nt][3] = 0.0f;
        }
    }

    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0[4], a1[4], b0[2], b1[2];
        ldmatrix_x4_a(a0[0], a0[1], a0[2], a0[3], &smem.wv[m_base + (lane & 15)][k0 + ((lane >> 4) * 8)]);
        ldmatrix_x4_a(a1[0], a1[1], a1[2], a1[3], &smem.wv[m_base + 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]);
        ldmatrix_x2_b(b0[0], b0[1], &smem.x[n_base + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]);
        ldmatrix_x2_b(b1[0], b1[1], &smem.x[n_base + 8 + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]);

        mma_m16n8k16_f16(gt[0][0][0], gt[0][0][1], gt[0][0][2], gt[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1]);
        mma_m16n8k16_f16(gt[0][1][0], gt[0][1][1], gt[0][1][2], gt[0][1][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1]);
        mma_m16n8k16_f16(gt[1][0][0], gt[1][0][1], gt[1][0][2], gt[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1]);
        mma_m16n8k16_f16(gt[1][1][0], gt[1][1][1], gt[1][1][2], gt[1][1][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1]);
    }

    float p_val[2][2][2];  // [mt][nt][lo/hi]
    float sq_grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float lo = gt[mt][nt][0] * w_soft[mt][nt][0] + gt[mt][nt][1] * w_soft[mt][nt][1];
            lo += __shfl_xor_sync(0xffffffffu, lo, 1);
            float hi = gt[mt][nt][2] * w_soft[mt][nt][2] + gt[mt][nt][3] * w_soft[mt][nt][3];
            hi += __shfl_xor_sync(0xffffffffu, hi, 1);
            p_val[mt][nt][0] = lo;
            p_val[mt][nt][1] = hi;
            if ((tig & 1) == 0) {
                const int g_idx = nt * 2 + (tig >> 1);
                sq_grp[g_idx] += lo * lo + hi * hi;
            }
        }
    }

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float s = sq_grp[g];
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        // Only lane == 0 (group 0) / lane == 2 (group 1) etc. hold complete group sum
        // Actually even better: lane==0 reduces across tig&2 too!
        const int target_tig = (g & 1) * 2;
        if (row_g == 0 && tig == target_tig) {
            smem.sq[wg_n][wg_m][g] = s;
        }
    }
    __syncthreads();

    const int g_in_4_0 = 0 + (tig >> 1);
    const int g_in_4_1 = 2 + (tig >> 1);
    const float inv0 = rsqrtf(
        (smem.sq[wg_n][0][g_in_4_0] + smem.sq[wg_n][1][g_in_4_0] + smem.sq[wg_n][2][g_in_4_0] +
         smem.sq[wg_n][3][g_in_4_0]) /
            128.0f +
        eps_v);
    const float inv1 = rsqrtf(
        (smem.sq[wg_n][0][g_in_4_1] + smem.sq[wg_n][1][g_in_4_1] + smem.sq[wg_n][2][g_in_4_1] +
         smem.sq[wg_n][3][g_in_4_1]) /
            128.0f +
        eps_v);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ch0 = m_base + mt * 16 + row_g;
        const int ch1 = ch0 + 8;
        const float kn0 = smem.kn[ch0];
        const float kn1 = smem.kn[ch1];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float inv_g = (nt == 0) ? inv0 : inv1;
            const int g_local = wg_n * 4 + nt * 2 + (tig >> 1);
            float o0 = p_val[mt][nt][0] * inv_g * kn0;
            float o1 = p_val[mt][nt][1] * inv_g * kn1;

            if (has_rope && wg_m >= 2) {
                const float pq0 = __bfloat162float(__float2bfloat16(o0));
                const float pq1 = __bfloat162float(__float2bfloat16(o1));
                const float mate0 = __shfl_xor_sync(0xffffffffu, pq0, 4);
                const float mate1 = __shfl_xor_sync(0xffffffffu, pq1, 4);
                if (g_local < valid_g) {
                    const int pair0 = (ch0 - 64) >> 1;
                    const int pair1 = (ch1 - 64) >> 1;
                    float cq0, sq0, cq1, sq1;
                    if constexpr (USE_DIRECT_ROPE) {
                        const int64_t tok = static_cast<int64_t>(g_abs_base + g_local) * kRatio;
                        int64_t p0 = tok;
                        int64_t p1 = tok;
                        int64_t p2 = tok;
                        if (pos_ptr != nullptr && tok < pos_len) {
                            const int64_t off = static_cast<int64_t>(b_idx) * p_s0 + tok * p_s1;
                            p0 = pos_ptr[off];
                            p1 = pos_ptr[off + p_s2];
                            p2 = pos_ptr[off + 2 * p_s2];
                        }
                        const int8_t pl0 = smem.rope_plane[pair0];
                        const int8_t pl1 = smem.rope_plane[pair1];
                        const int64_t sel0 = (pl0 == 1) ? p1 : ((pl0 == 2) ? p2 : p0);
                        const int64_t sel1 = (pl1 == 1) ? p1 : ((pl1 == 2) ? p2 : p0);
                        const float freq0 = static_cast<float>(sel0) * smem.rope_inv[pair0];
                        const float freq1 = static_cast<float>(sel1) * smem.rope_inv[pair1];
                        cq0 = __bfloat162float(__float2bfloat16(cosf(freq0)));
                        sq0 = __bfloat162float(__float2bfloat16(sinf(freq0)));
                        cq1 = __bfloat162float(__float2bfloat16(cosf(freq1)));
                        sq1 = __bfloat162float(__float2bfloat16(sinf(freq1)));
                    } else {
                        const int64_t r_base = (g_rope_row0 + g_local) * 64;
                        cq0 = __bfloat162float(__float2bfloat16(g_cos[r_base + pair0]));
                        sq0 = __bfloat162float(__float2bfloat16(g_sin[r_base + pair0]));
                        cq1 = __bfloat162float(__float2bfloat16(g_cos[r_base + pair1]));
                        sq1 = __bfloat162float(__float2bfloat16(g_sin[r_base + pair1]));
                    }
                    const bool is_odd = (row_g & 1) != 0;
                    o0 = is_odd ? (mate0 * sq0 + pq0 * cq0) : (pq0 * cq0 - mate0 * sq0);
                    o1 = is_odd ? (mate1 * sq1 + pq1 * cq1) : (pq1 * cq1 - mate1 * sq1);
                }
            }
            if ((tig & 1) == 0 && g_local < valid_g) {
                smem.out[g_local][ch0] = __float2bfloat16(o0);
                smem.out[g_local][ch1] = __float2bfloat16(o1);
            }
        }
    }
    __syncthreads();

    if constexpr (IS_MXFP8_OUT) {
        // Quantize smem.out[0..valid_g-1][128] into DeepGEMM MXFP8 block layout:
        // [g_per_blk, 128] fp8_e4m3fn + [g_per_blk] packed UE8M0 uint32 (gran_k=32).
        const int g = tid >> 5;
        const int lane = tid & 31;
        if (g < valid_g) {
            const uint2 raw4 = *reinterpret_cast<const uint2*>(&smem.out[g][lane * 4]);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw4);
            const float v0 = __bfloat162float(bp[0]);
            const float v1 = __bfloat162float(bp[1]);
            const float v2 = __bfloat162float(bp[2]);
            const float v3 = __bfloat162float(bp[3]);
            float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, 1e-4f);
            const float sf = am * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(sf);
            int exp = static_cast<int>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
            exp = (exp < 1) ? 1 : ((exp > 254) ? 254 : exp);
            const float inv_scale = 1.0f / __uint_as_float(static_cast<uint32_t>(exp) << 23);
            const uint32_t q4 =
                static_cast<uint32_t>(__nv_cvt_float_to_fp8(v0 * inv_scale, __NV_SATFINITE, __NV_E4M3)) |
                (static_cast<uint32_t>(__nv_cvt_float_to_fp8(v1 * inv_scale, __NV_SATFINITE, __NV_E4M3)) << 8) |
                (static_cast<uint32_t>(__nv_cvt_float_to_fp8(v2 * inv_scale, __NV_SATFINITE, __NV_E4M3)) << 16) |
                (static_cast<uint32_t>(__nv_cvt_float_to_fp8(v3 * inv_scale, __NV_SATFINITE, __NV_E4M3)) << 24);
            uint8_t* blk_u8 = static_cast<uint8_t*>(out_ptr);
            const int64_t g_idx = g_out_base + g;
            *reinterpret_cast<uint32_t*>(blk_u8 + g_idx * kD + lane * 4) = q4;
            const uint32_t e0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(exp), 0);
            const uint32_t e1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(exp), 8);
            const uint32_t e2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(exp), 16);
            const uint32_t e3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(exp), 24);
            if (lane == 0) {
                const uint32_t packed_sf =
                    (e0 & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
                uint32_t* sf_ptr = reinterpret_cast<uint32_t*>(blk_u8 + static_cast<int64_t>(g_per_blk) * kD);
                sf_ptr[g_idx] = packed_sf;
            }
        }
    } else {
        // Coalesced 16-byte global stores from smem.out[0..valid_g-1][128]
        __nv_bfloat16* bf16_out = static_cast<__nv_bfloat16*>(out_ptr);
        const int total_u4 = valid_g * 16;  // 16 uint4s per group (128 bf16)
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int g = idx >> 4;
            const int c = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(bf16_out + static_cast<int64_t>(g_out_base + g) * kD + c) =
                *reinterpret_cast<const uint4*>(&smem.out[g][c]);
        }
    }
    __syncthreads();
}

// =========================================================================
// Kernel 1C: Persistent Dirty-Block Pooler (launched with fixed 148 CTAs)
// Pools dirty blocks directly into gk_buf + updates block_tags[bid],
// then last finishing CTA self-resets dirty_meta[0]=0 and dirty_meta[1]=0.
// =========================================================================
template <bool IS_FP8_SRC, bool IS_MXFP8_OUT>
__global__ __launch_bounds__(256, 2) void hy4_pool_dirty_blocks_kernel(
    const void* __restrict__          src_flat,
    const int32_t* __restrict__       dirty_list,
    int32_t* __restrict__             dirty_meta,
    int32_t* __restrict__             pending_need,
    void* __restrict__                gk_buf,
    uint64_t* __restrict__            block_tags,
    const half* __restrict__          wvu_f16,
    const half* __restrict__          wgu_f16,
    const float* __restrict__         ape,
    const float* __restrict__         key_norm,
    const float* __restrict__         rope_inv,
    const int8_t* __restrict__        rope_plane,
    const int64_t* __restrict__       pos_ptr,
    int64_t                           pos_len,
    int64_t                           p_s0,
    int64_t                           p_s1,
    int64_t                           p_s2,
    int64_t                           stride_ape_r,
    float                             sg2,
    float                             eps_v,
    int32_t                           seq,
    int64_t                           row_stride,
    bool                              has_rope,
    uint64_t                          weight_sig) {
    __shared__ int32_t s_n_dirty;
    if (threadIdx.x == 0) {
        s_n_dirty = dirty_meta[0];
    }
    __syncthreads();

    const int32_t n_dirty = s_n_dirty;
    if (n_dirty > 0 && static_cast<int32_t>(blockIdx.x) < n_dirty) {
        extern __shared__ __align__(16) char dyn_smem[];
        PoolSharedStorage& smem = *reinterpret_cast<PoolSharedStorage*>(dyn_smem);
        const int tid = static_cast<int>(threadIdx.x);
        const int32_t g_per_blk = seq >> 2;
        load_pool_weights_smem(
            smem, wgu_f16, wvu_f16, ape, key_norm, rope_inv, rope_plane, stride_ape_r, tid);

        for (int32_t idx = static_cast<int32_t>(blockIdx.x); idx < n_dirty;
             idx += static_cast<int32_t>(gridDim.x)) {
            const int32_t bid = dirty_list[static_cast<int64_t>(idx) * 3 + 0];
            const int32_t b = dirty_list[static_cast<int64_t>(idx) * 3 + 1];
            const int32_t p = dirty_list[static_cast<int64_t>(idx) * 3 + 2];

            __shared__ int32_t s_need;
            if (tid == 0) {
                s_need = pending_need[bid];
                pending_need[bid] = 0;
            }
            __syncthreads();
            const int32_t need = s_need;
            const int32_t g_start = p * g_per_blk;
            const int64_t out_blk_base = static_cast<int64_t>(bid) * g_per_blk;

            for (int32_t g0 = 0; g0 < need; g0 += 8) {
                const int32_t valid_g = min(8, need - g0);
                const int32_t valid_toks = valid_g * kRatio;
                if constexpr (IS_FP8_SRC) {
                    const uint8_t* blk_u8_base =
                        static_cast<const uint8_t*>(src_flat) +
                        static_cast<int64_t>(bid) * row_stride +
                        static_cast<int64_t>(g0 * kRatio) * 132;
                    const int warp_id = tid >> 5;
                    const int lane = tid & 31;
                    for (int tok = warp_id; tok < valid_toks; tok += 8) {
                        const uint8_t* tp = blk_u8_base + static_cast<int64_t>(tok) * 132;
                        const uint32_t p4 = *reinterpret_cast<const uint32_t*>(tp + lane * 4);
                        float sc = 0.0f;
                        if (lane == 0) {
                            sc = *reinterpret_cast<const float*>(tp + 128);
                        }
                        sc = __shfl_sync(0xffffffffu, sc, 0);
                        const __nv_fp8_storage_t* fptr =
                            reinterpret_cast<const __nv_fp8_storage_t*>(&p4);
                        half htmp[4];
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const __half_raw hr = __nv_cvt_fp8_to_halfraw(fptr[k], __NV_E4M3);
                            const float fv = fminf(
                                fmaxf(__half2float(*reinterpret_cast<const __half*>(&hr)) * sc, -kFp16Max),
                                kFp16Max);
                            htmp[k] = __float2half(fv);
                        }
                        *reinterpret_cast<uint2*>(&smem.x[tok][lane * 4]) =
                            *reinterpret_cast<const uint2*>(htmp);
                    }
                } else {
                    const int total_u4 = valid_toks * 16;  // 16 uint4s per token (128 bf16)
                    const __nv_bfloat16* blk_tok_base =
                        static_cast<const __nv_bfloat16*>(src_flat) +
                        static_cast<int64_t>(bid) * row_stride +
                        static_cast<int64_t>(g0 * kRatio) * kD;
                    for (int u = tid; u < total_u4; u += 256) {
                        const int tok = u >> 4;
                        const int c = (u & 15) << 3;
                        const uint4 raw_u =
                            *reinterpret_cast<const uint4*>(blk_tok_base + tok * kD + c);
                        const __nv_bfloat16* bptr = reinterpret_cast<const __nv_bfloat16*>(&raw_u);
                        half htmp[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float fv = fminf(fmaxf(__bfloat162float(bptr[k]), -kFp16Max), kFp16Max);
                            htmp[k] = __float2half(fv);
                        }
                        *reinterpret_cast<uint4*>(&smem.x[tok][c]) = *reinterpret_cast<const uint4*>(htmp);
                    }
                }
                __syncthreads();

                void* out_arg = IS_MXFP8_OUT
                    ? static_cast<void*>(static_cast<uint8_t*>(gk_buf) + out_blk_base * 132)
                    : static_cast<void*>(static_cast<__nv_bfloat16*>(gk_buf) + out_blk_base * kD);
                pool_8groups_from_sx_smem<true, IS_MXFP8_OUT>(smem,
                                                              out_arg,
                                                              g0,
                                                              valid_g,
                                                              has_rope,
                                                              nullptr,
                                                              nullptr,
                                                              0,
                                                              pos_ptr,
                                                              pos_len,
                                                              p_s0,
                                                              p_s1,
                                                              p_s2,
                                                              b,
                                                              g_start + g0,
                                                              sg2,
                                                              eps_v,
                                                              tid,
                                                              g_per_blk);
            }

            if (tid < 32) {
                const uint64_t w0 = pack_tag_w0(g_start, need, has_rope);
                const uint64_t w1 = compute_block_digest_warp<IS_FP8_SRC, false>(src_flat,
                                                                          bid,
                                                                          row_stride,
                                                                          g_start,
                                                                          need,
                                                                          has_rope,
                                                                          pos_ptr,
                                                                          pos_len,
                                                                          p_s0,
                                                                          p_s1,
                                                                          p_s2,
                                                                          b,
                                                                          weight_sig,
                                                                          tid);
                if (tid == 0) {
                    block_tags[static_cast<int64_t>(bid) * 2 + 0] = w0;
                    block_tags[static_cast<int64_t>(bid) * 2 + 1] = w1;
                }
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(&dirty_meta[1], 1) == static_cast<int32_t>(gridDim.x) - 1) {
            dirty_meta[0] = 0;
            dirty_meta[1] = 0;
        }
    }
}

// =========================================================================
// Kernel 2: Persistent Cold Pooler (contiguous or paged -> [B, n_groups, 128])
// =========================================================================
template <bool PAGED, bool IS_FP8_SRC = false>
__global__ __launch_bounds__(256, 2) void hy4_pool_groups_rope_kernel(
    const void* __restrict__          src,
    const int32_t* __restrict__       table,
    __nv_bfloat16* __restrict__       out,
    const half* __restrict__          wvu_f16,
    const half* __restrict__          wgu_f16,
    const float* __restrict__         ape,
    const float* __restrict__         key_norm,
    const float* __restrict__         g_cos,
    const float* __restrict__         g_sin,
    int64_t                           B,
    int64_t                           n_groups,
    int64_t                           k_stride,
    int64_t                           width,
    int64_t                           seq,
    int64_t                           row_stride,
    int64_t                           n_blocks,
    int64_t                           stride_ape_r,
    int64_t                           gcos_s0,
    float                             sg2,
    float                             eps_v,
    bool                              has_rope) {
    extern __shared__ __align__(16) char dyn_smem[];
    PoolSharedStorage& smem = *reinterpret_cast<PoolSharedStorage*>(dyn_smem);
    const int tid = static_cast<int>(threadIdx.x);
    load_pool_weights_smem(smem, wgu_f16, wvu_f16, ape, key_norm, nullptr, nullptr, stride_ape_r, tid);

    const int64_t tiles_per_b = (n_groups + 7) >> 3;
    const int64_t total_tiles = B * tiles_per_b;
    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles;
         tile += static_cast<int64_t>(gridDim.x)) {
        const int64_t b = tile / tiles_per_b;
        const int64_t tg = tile % tiles_per_b;
        const int64_t g0 = tg * 8;
        const int64_t rem_g = n_groups - g0;
        const int32_t valid_g = (rem_g < 8) ? static_cast<int32_t>(rem_g) : 8;
        const int32_t valid_toks = valid_g * kRatio;
        if constexpr (IS_FP8_SRC) {
            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            const uint8_t* src_u8 = static_cast<const uint8_t*>(src);
            for (int tok = warp_id; tok < valid_toks; tok += 8) {
                const int64_t t_global = g0 * kRatio + tok;
                uint32_t p4 = 0u;
                float sc = 0.0f;
                const uint8_t* tp = nullptr;
                if constexpr (PAGED) {
                    const int64_t pg = t_global / seq;
                    const int64_t in_p = t_global - pg * seq;
                    if (pg < width) {
                        const int32_t bid = table[b * width + pg];
                        if (bid >= 0 && bid < n_blocks) {
                            tp = src_u8 + static_cast<int64_t>(bid) * row_stride + in_p * 132;
                        }
                    }
                } else {
                    tp = src_u8 + (b * k_stride + t_global) * 132;
                }
                if (tp != nullptr) {
                    p4 = *reinterpret_cast<const uint32_t*>(tp + lane * 4);
                    if (lane == 0) {
                        sc = *reinterpret_cast<const float*>(tp + 128);
                    }
                }
                sc = __shfl_sync(0xffffffffu, sc, 0);
                const __nv_fp8_storage_t* fptr =
                    reinterpret_cast<const __nv_fp8_storage_t*>(&p4);
                half htmp[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half_raw hr = __nv_cvt_fp8_to_halfraw(fptr[k], __NV_E4M3);
                    const float fv = fminf(
                        fmaxf(__half2float(*reinterpret_cast<const __half*>(&hr)) * sc, -kFp16Max),
                        kFp16Max);
                    htmp[k] = __float2half(fv);
                }
                *reinterpret_cast<uint2*>(&smem.x[tok][lane * 4]) =
                    *reinterpret_cast<const uint2*>(htmp);
            }
        } else {
            const __nv_bfloat16* src_bf = static_cast<const __nv_bfloat16*>(src);
            const int total_u4 = valid_toks * 16;
            for (int u = tid; u < total_u4; u += 256) {
                const int tok = u >> 4;
                const int c = (u & 15) << 3;
                const int64_t t_global = g0 * kRatio + tok;
                uint4 raw_u = make_uint4(0, 0, 0, 0);
                if constexpr (PAGED) {
                    const int64_t pg = t_global / seq;
                    const int64_t in_p = t_global - pg * seq;
                    if (pg < width) {
                        const int32_t bid = table[b * width + pg];
                        if (bid >= 0 && bid < n_blocks) {
                            raw_u = *reinterpret_cast<const uint4*>(
                                src_bf + static_cast<int64_t>(bid) * row_stride + in_p * kD + c);
                        }
                    }
                } else {
                    raw_u = *reinterpret_cast<const uint4*>(
                        src_bf + (b * k_stride + t_global) * kD + c);
                }
                const __nv_bfloat16* bptr = reinterpret_cast<const __nv_bfloat16*>(&raw_u);
                half htmp[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float fv = fminf(fmaxf(__bfloat162float(bptr[k]), -kFp16Max), kFp16Max);
                    htmp[k] = __float2half(fv);
                }
                *reinterpret_cast<uint4*>(&smem.x[tok][c]) = *reinterpret_cast<const uint4*>(htmp);
            }
        }
        __syncthreads();

        const int64_t gcos_row_base = (gcos_s0 != 0) ? (b * gcos_s0) : 0;
        pool_8groups_from_sx_smem<false>(smem,
                                         out + (b * n_groups + g0) * kD,
                                         0,
                                         valid_g,
                                         has_rope,
                                         g_cos,
                                         g_sin,
                                         gcos_row_base + g0,
                                         nullptr,
                                         0,
                                         0,
                                         0,
                                         0,
                                         0,
                                         0,
                                         sg2,
                                         eps_v,
                                         tid);
    }
}

// =========================================================================
// Kernel 3: Direct-Paged & Contiguous TMA MQA Logits
// Uses Q @ K^T with A = Q[16, 128] (kept in warp registers!) and B = K^T
// via SMEM loaded directly from TMA CUtensorMap with SWIZZLE_128B!
// Two tuned instantiations:
//   - Decode (BS = 1, BN = 128, NS = 3, 256 threads = 8 warps across BN)
//   - Verify/Prefill (BS = 8 or 16, BN = 64, NS = 3, BS warps = 1 warp/query!)
// =========================================================================
struct alignas(128) MqaTmaParams {
    CUtensorMap k_desc;
    const __nv_bfloat16* __restrict__ q;         // [B * S, 16, 128]
    const int32_t* __restrict__       table;     // [B, width] (unused when !IS_PAGED)
    const void* __restrict__          weights;   // [B * S, 16] bf16 or fp32
    const int32_t* __restrict__       row_lens;  // [B * S]
    const float* __restrict__         q_cos;     // [1|B, S, 64]
    const float* __restrict__         q_sin;     // [1|B, S, 64]
    float* __restrict__               out;       // [B * S, K]
    int64_t                           S;
    int64_t                           K;
    int64_t                           width;
    int64_t                           g_per_blk;
    int64_t                           n_blocks;
    int64_t                           qc_s0;
    int64_t                           qc_s1;
    float                             head_scale;
    bool                              rotate_q;
    bool                              skip_oob_fill;
};

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t phase) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "waitLoop_%=:\n"
        "  mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "  @!p bra waitLoop_%=;\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* desc, uint64_t* bar, int32_t x, int32_t y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_addr), "l"(desc), "r"(x), "r"(y), "r"(bar_addr)
        : "memory");
#endif
}

__device__ __forceinline__ uint32_t pack_bf16_u2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ void ldmatrix_x2_b_bf16(
    uint32_t& b0, uint32_t& b1, const __nv_bfloat16* ptr) {
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(s_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float&       d0,
    float&       d1,
    float&       d2,
    float&       d3,
    uint32_t     a0,
    uint32_t     a1,
    uint32_t     a2,
    uint32_t     a3,
    uint32_t     b0,
    uint32_t     b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

template <typename WType>
__device__ __forceinline__ float load_head_w(const void* ptr, int64_t idx) {
    const WType* p = static_cast<const WType*>(ptr);
    if constexpr (sizeof(WType) == 2) {
        return __bfloat162float(p[idx]);
    } else {
        return p[idx];
    }
}

// Load Q[16, 128] for a single query row `q_row` into warp registers a_reg[8][4]
// with optional trailing-64 M-RoPE applied directly in registers!
__device__ __forceinline__ void load_query_warp_regs(
    const MqaTmaParams& params,
    int64_t             pid_b,
    int64_t             s_idx,
    int                 lane,
    uint32_t            a_reg[8][4]) {
    const int64_t q_row = pid_b * params.S + s_idx;
    const __nv_bfloat16* q_base = params.q + q_row * (16 * kD);
    const int h0 = lane >> 2;        // 0..7
    const int h1 = h0 + 8;           // 8..15
    const int tig = lane & 3;        // 0..3
    const int k_a = 2 * tig;         // 0,2,4,6
    const int k_b = k_a + 8;         // 8,10,12,14

    const int64_t qc_row = (params.qc_s0 != 0 ? pid_b * params.qc_s0 : 0) + s_idx * params.qc_s1;

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int d0 = ks * 16;
        const __nv_bfloat16* p0 = q_base + h0 * kD + d0;
        const __nv_bfloat16* p1 = q_base + h1 * kD + d0;

        __nv_bfloat16 q0a = p0[k_a], q0b = p0[k_a + 1];
        __nv_bfloat16 q1a = p1[k_a], q1b = p1[k_a + 1];
        __nv_bfloat16 q2a = p0[k_b], q2b = p0[k_b + 1];
        __nv_bfloat16 q3a = p1[k_b], q3b = p1[k_b + 1];

        if (ks >= 4 && params.rotate_q) {
            const int pair_a = ((d0 - 64) + k_a) >> 1;
            const int pair_b = ((d0 - 64) + k_b) >> 1;
            const float ca = __bfloat162float(__float2bfloat16(params.q_cos[qc_row + pair_a]));
            const float sa = __bfloat162float(__float2bfloat16(params.q_sin[qc_row + pair_a]));
            const float cb = __bfloat162float(__float2bfloat16(params.q_cos[qc_row + pair_b]));
            const float sb = __bfloat162float(__float2bfloat16(params.q_sin[qc_row + pair_b]));

            const float f0e = __bfloat162float(q0a), f0o = __bfloat162float(q0b);
            const float f1e = __bfloat162float(q1a), f1o = __bfloat162float(q1b);
            const float f2e = __bfloat162float(q2a), f2o = __bfloat162float(q2b);
            const float f3e = __bfloat162float(q3a), f3o = __bfloat162float(q3b);

            q0a = __float2bfloat16(f0e * ca - f0o * sa);
            q0b = __float2bfloat16(f0o * ca + f0e * sa);
            q1a = __float2bfloat16(f1e * ca - f1o * sa);
            q1b = __float2bfloat16(f1o * ca + f1e * sa);
            q2a = __float2bfloat16(f2e * cb - f2o * sb);
            q2b = __float2bfloat16(f2o * cb + f2e * sb);
            q3a = __float2bfloat16(f3e * cb - f3o * sb);
            q3b = __float2bfloat16(f3o * cb + f3e * sb);
        }

        a_reg[ks][0] = pack_bf16_u2(q0a, q0b);
        a_reg[ks][1] = pack_bf16_u2(q1a, q1b);
        a_reg[ks][2] = pack_bf16_u2(q2a, q2b);
        a_reg[ks][3] = pack_bf16_u2(q3a, q3b);
    }
}

template <int BN, bool IS_PAGED>
__device__ __forceinline__ void issue_tma_k_tile(
    const MqaTmaParams& params,
    int64_t             pid_b,
    int64_t             n0,
    __nv_bfloat16*      s_stage_h0,
    __nv_bfloat16*      s_stage_h1,
    uint64_t*           bar) {
    if constexpr (!IS_PAGED) {
        const int32_t y0 = static_cast<int32_t>(pid_b * params.K + n0);
        mbarrier_arrive_expect_tx(bar, static_cast<uint32_t>(BN * 128 * sizeof(__nv_bfloat16)));
        tma_load_2d(s_stage_h0, &params.k_desc, bar, 0, y0);
        tma_load_2d(s_stage_h1, &params.k_desc, bar, 64, y0);
    } else {
        const int64_t gpb = params.g_per_blk;
        const int64_t box_rows = (gpb < BN) ? gpb : BN;
        const int64_t n_sub = BN / box_rows;
        const int64_t p_base = n0 / gpb;
        const int64_t row_in_blk = n0 - p_base * gpb;
        if (n_sub <= 8) {
            int32_t bids[8];
            int32_t in_bs[8];
            uint32_t valid_sub = 0;
#pragma unroll
            for (int64_t sub = 0; sub < n_sub; ++sub) {
                const int64_t rel = row_in_blk + sub * box_rows;
                const int64_t p = p_base + (rel / gpb);
                int32_t bid = -1;
                if (p < params.width) {
                    bid = __ldg(&params.table[pid_b * params.width + p]);
                    if (bid < 0 || bid >= params.n_blocks) {
                        bid = -1;
                    }
                }
                bids[sub] = bid;
                in_bs[sub] = static_cast<int32_t>(rel % gpb);
                if (bid >= 0) {
                    ++valid_sub;
                }
            }
            mbarrier_arrive_expect_tx(
                bar, valid_sub * static_cast<uint32_t>(box_rows * 128 * sizeof(__nv_bfloat16)));
#pragma unroll
            for (int64_t sub = 0; sub < n_sub; ++sub) {
                const int32_t bid = bids[sub];
                if (bid >= 0) {
                    const int32_t y0 =
                        static_cast<int32_t>(static_cast<int64_t>(bid) * gpb + in_bs[sub]);
                    const int64_t smem_off = sub * box_rows * 64;
                    tma_load_2d(s_stage_h0 + smem_off, &params.k_desc, bar, 0, y0);
                    tma_load_2d(s_stage_h1 + smem_off, &params.k_desc, bar, 64, y0);
                }
            }
        } else {
            uint32_t valid_sub = 0;
            for (int64_t sub = 0; sub < n_sub; ++sub) {
                const int64_t p = p_base + ((row_in_blk + sub * box_rows) / gpb);
                if (p < params.width) {
                    const int32_t bid = params.table[pid_b * params.width + p];
                    if (bid >= 0 && bid < params.n_blocks) {
                        ++valid_sub;
                    }
                }
            }
            mbarrier_arrive_expect_tx(
                bar, valid_sub * static_cast<uint32_t>(box_rows * 128 * sizeof(__nv_bfloat16)));
            for (int64_t sub = 0; sub < n_sub; ++sub) {
                const int64_t p = p_base + ((row_in_blk + sub * box_rows) / gpb);
                const int64_t in_b = (row_in_blk + sub * box_rows) % gpb;
                if (p < params.width) {
                    const int32_t bid = params.table[pid_b * params.width + p];
                    if (bid >= 0 && bid < params.n_blocks) {
                        const int32_t y0 = static_cast<int32_t>(static_cast<int64_t>(bid) * gpb + in_b);
                        const int64_t smem_off = sub * box_rows * 64;
                        tma_load_2d(s_stage_h0 + smem_off, &params.k_desc, bar, 0, y0);
                        tma_load_2d(s_stage_h1 + smem_off, &params.k_desc, bar, 64, y0);
                    }
                }
            }
        }
    }
}

template <int BN, int WARPS, int NS, bool IS_PAGED, typename WType>
__global__ __launch_bounds__(WARPS * 32, (BN == 64) ? 4 : 2) void hy4_tma_mqa_decode_kernel(
    const __grid_constant__ MqaTmaParams params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int K_PER_WARP = BN / WARPS;  // 16
    constexpr int N_TILES_W = K_PER_WARP / 8;  // 2

    const int64_t pid_n = static_cast<int64_t>(blockIdx.x);
    const int64_t pid_b = static_cast<int64_t>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t rlen = static_cast<int64_t>(__ldg(&params.row_lens[pid_b]));
    const int64_t rlen_eff = (rlen < params.K) ? rlen : params.K;
    const int64_t n_kb = (params.K + BN - 1) / BN;
    const int64_t n_kb_eff = params.skip_oob_fill ? min(n_kb, (rlen_eff + BN - 1) / BN) : n_kb;
    const int64_t split_k = static_cast<int64_t>(gridDim.x);
    const bool out_aligned_f2 = (((pid_b * params.K) & 1) == 0);

    __shared__ __align__(1024) __nv_bfloat16 s_k[NS][2][BN * 64];
    __shared__ __align__(8) uint64_t bars[NS];

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            mbarrier_init(&bars[s], 1);
        }
    }
    __syncthreads();

    uint32_t a_reg[8][4];
    load_query_warp_regs(params, pid_b, 0, lane, a_reg);
    const int h0 = lane >> 2;
    const int h1 = h0 + 8;
    const int tig = lane & 3;
    const float w0 = load_head_w<WType>(params.weights, pid_b * 16 + h0) * params.head_scale;
    const float w1 = load_head_w<WType>(params.weights, pid_b * 16 + h1) * params.head_scale;

    // Prime pipeline stages
    int64_t kb_issue = pid_n;
    for (int st = 0; st < NS - 1 && kb_issue < n_kb_eff; ++st, kb_issue += split_k) {
        if (tid == 0) {
            issue_tma_k_tile<BN, IS_PAGED>(
                params, pid_b, kb_issue * BN, s_k[st][0], s_k[st][1], &bars[st]);
        }
    }

    int stage = 0;
    uint32_t phase[NS]{};
    const int k_warp_base = warp_id * K_PER_WARP;

    for (int64_t kb = pid_n; kb < n_kb_eff; kb += split_k) {
        if (kb_issue < n_kb_eff) {
            const int pf_stage = (stage + NS - 1) % NS;
            if (tid == 0) {
                issue_tma_k_tile<BN, IS_PAGED>(
                    params, pid_b, kb_issue * BN, s_k[pf_stage][0], s_k[pf_stage][1], &bars[pf_stage]);
            }
            kb_issue += split_k;
        }

        mbarrier_wait_parity(&bars[stage], phase[stage]);
        phase[stage] ^= 1u;

        float acc[N_TILES_W][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES_W; ++nt) {
            acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int half = ks >> 2;
            const int col16_base = (ks & 3) * 2 + ((lane >> 3) & 1);
#pragma unroll
            for (int nt = 0; nt < N_TILES_W; ++nt) {
                const int r = k_warp_base + nt * 8 + (lane & 7);
                const int swiz_c16 = col16_base ^ (r & 7);
                uint32_t b0, b1;
                ldmatrix_x2_b_bf16(b0, b1, &s_k[stage][half][r * 64 + swiz_c16 * 8]);
                mma_m16n8k16_bf16(acc[nt][0],
                                  acc[nt][1],
                                  acc[nt][2],
                                  acc[nt][3],
                                  a_reg[ks][0],
                                  a_reg[ks][1],
                                  a_reg[ks][2],
                                  a_reg[ks][3],
                                  b0,
                                  b1);
            }
        }

        const int64_t n0 = kb * BN;
#pragma unroll
        for (int nt = 0; nt < N_TILES_W; ++nt) {
            float s0 = fmaxf(acc[nt][0], 0.0f) * w0 + fmaxf(acc[nt][2], 0.0f) * w1;
            float s1 = fmaxf(acc[nt][1], 0.0f) * w0 + fmaxf(acc[nt][3], 0.0f) * w1;
#pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                s1 += __shfl_xor_sync(0xffffffffu, s1, off);
            }
            if (h0 == 0) {
                const int64_t n = n0 + k_warp_base + nt * 8 + 2 * tig;
                if (out_aligned_f2 && n + 1 < rlen_eff) {
                    *reinterpret_cast<float2*>(&params.out[pid_b * params.K + n]) =
                        make_float2(s0, s1);
                } else {
                    if (n < params.K) {
                        if (n < rlen) {
                            params.out[pid_b * params.K + n] = s0;
                        } else if (!params.skip_oob_fill) {
                            params.out[pid_b * params.K + n] = -INFINITY;
                        }
                    }
                    if (n + 1 < params.K) {
                        if (n + 1 < rlen) {
                            params.out[pid_b * params.K + n + 1] = s1;
                        } else if (!params.skip_oob_fill) {
                            params.out[pid_b * params.K + n + 1] = -INFINITY;
                        }
                    }
                }
            }
        }
        __syncthreads();
        stage = (stage + 1) % NS;
    }
#endif
}

template <int BS, int QR, int BN, int NS, bool IS_PAGED, typename WType>
__global__ __launch_bounds__(BS * 32, (QR <= 2 ? 2 : 1)) void hy4_tma_mqa_batch_kernel(
    const __grid_constant__ MqaTmaParams params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int N_TILES = BN / 8;

    const int64_t pid_n = static_cast<int64_t>(blockIdx.x);
    const int64_t pid_s = static_cast<int64_t>(blockIdx.y);
    const int64_t pid_b = static_cast<int64_t>(blockIdx.z);
    const int64_t split_k = static_cast<int64_t>(gridDim.x);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int64_t s_max_rlen;
    if (tid == 0) {
        s_max_rlen = 0;
    }
    __syncthreads();

    int64_t my_rlen[QR];
    bool s_ok[QR];
    int64_t warp_max_rlen = 0;
#pragma unroll
    for (int qr = 0; qr < QR; ++qr) {
        const int64_t s_idx = pid_s * (BS * QR) + warp_id * QR + qr;
        s_ok[qr] = (s_idx < params.S);
        my_rlen[qr] = s_ok[qr] ? static_cast<int64_t>(params.row_lens[pid_b * params.S + s_idx]) : 0;
        if (my_rlen[qr] > warp_max_rlen) {
            warp_max_rlen = my_rlen[qr];
        }
    }
    if (lane == 0 && warp_max_rlen > 0) {
        atomicMax(reinterpret_cast<unsigned long long*>(&s_max_rlen),
                  static_cast<unsigned long long>(warp_max_rlen));
    }
    __syncthreads();
    const int64_t max_rlen = s_max_rlen;
    const int64_t n_kb = (params.K + BN - 1) / BN;
    const int64_t rlen_kb = (max_rlen + BN - 1) / BN;
    const int64_t n_kb_eff = params.skip_oob_fill ? ((n_kb < rlen_kb) ? n_kb : rlen_kb) : n_kb;

    __shared__ __align__(1024) __nv_bfloat16 s_k[NS][2][BN * 64];
    __shared__ __align__(8) uint64_t bars[NS];
    __shared__ __align__(16) float s_scores[BS][BN];

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            mbarrier_init(&bars[s], 1);
        }
    }
    __syncthreads();

    uint32_t a_reg[QR][8][4]{};
    const int h0 = lane >> 2;
    const int h1 = h0 + 8;
    const int tig = lane & 3;
    float w0[QR]{};
    float w1[QR]{};
#pragma unroll
    for (int qr = 0; qr < QR; ++qr) {
        if (s_ok[qr]) {
            const int64_t s_idx = pid_s * (BS * QR) + warp_id * QR + qr;
            load_query_warp_regs(params, pid_b, s_idx, lane, a_reg[qr]);
            const int64_t row = pid_b * params.S + s_idx;
            w0[qr] = load_head_w<WType>(params.weights, row * 16 + h0) * params.head_scale;
            w1[qr] = load_head_w<WType>(params.weights, row * 16 + h1) * params.head_scale;
        }
    }

    int64_t kb_issue = pid_n;
    for (int st = 0; st < NS - 1 && kb_issue < n_kb_eff; ++st, kb_issue += split_k) {
        if (tid == 0) {
            issue_tma_k_tile<BN, IS_PAGED>(
                params, pid_b, kb_issue * BN, s_k[st][0], s_k[st][1], &bars[st]);
        }
    }

    int stage = 0;
    uint32_t phase[NS]{};

    for (int64_t kb = pid_n; kb < n_kb_eff; kb += split_k) {
        if (kb_issue < n_kb_eff) {
            const int pf_stage = (stage + NS - 1) % NS;
            if (tid == 0) {
                issue_tma_k_tile<BN, IS_PAGED>(
                    params, pid_b, kb_issue * BN, s_k[pf_stage][0], s_k[pf_stage][1], &bars[pf_stage]);
            }
            kb_issue += split_k;
        }

        mbarrier_wait_parity(&bars[stage], phase[stage]);
        phase[stage] ^= 1u;

        const int64_t n0 = kb * BN;
#pragma unroll
        for (int qr = 0; qr < QR; ++qr) {
            if (!s_ok[qr] || (params.skip_oob_fill && n0 >= my_rlen[qr])) {
                continue;
            }
            float acc[N_TILES][4];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int half = ks >> 2;
                const int col16_base = (ks & 3) * 2 + ((lane >> 3) & 1);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int r = nt * 8 + (lane & 7);
                    const int swiz_c16 = col16_base ^ (r & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2_b_bf16(b0, b1, &s_k[stage][half][r * 64 + swiz_c16 * 8]);
                    mma_m16n8k16_bf16(acc[nt][0],
                                      acc[nt][1],
                                      acc[nt][2],
                                      acc[nt][3],
                                      a_reg[qr][ks][0],
                                      a_reg[qr][ks][1],
                                      a_reg[qr][ks][2],
                                      a_reg[qr][ks][3],
                                      b0,
                                      b1);
                }
            }

#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                float s0 = fmaxf(acc[nt][0], 0.0f) * w0[qr] + fmaxf(acc[nt][2], 0.0f) * w1[qr];
                float s1 = fmaxf(acc[nt][1], 0.0f) * w0[qr] + fmaxf(acc[nt][3], 0.0f) * w1[qr];
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, off);
                }
                if (h0 == 0) {
                    s_scores[warp_id][nt * 8 + 2 * tig + 0] = s0;
                    s_scores[warp_id][nt * 8 + 2 * tig + 1] = s1;
                }
            }
            __syncwarp();

            const int64_t s_idx = pid_s * (BS * QR) + warp_id * QR + qr;
            const int64_t out_row = (pid_b * params.S + s_idx) * params.K;
            const int64_t rlen_q = my_rlen[qr];
            const bool aligned_f2 = ((reinterpret_cast<uintptr_t>(params.out + out_row + n0) & 7u) == 0u);
            for (int n_in = lane * 2; n_in < BN; n_in += 64) {
                const int64_t n = n0 + n_in;
                if (aligned_f2 && n + 1 < rlen_q) {
                    const float2 f2 = *reinterpret_cast<const float2*>(&s_scores[warp_id][n_in]);
                    *reinterpret_cast<float2*>(params.out + out_row + n) = f2;
                } else {
                    for (int sub = 0; sub < 2; ++sub) {
                        const int64_t nc = n + sub;
                        if (nc < params.K) {
                            if (nc < rlen_q) {
                                params.out[out_row + nc] = s_scores[warp_id][n_in + sub];
                            } else if (!params.skip_oob_fill) {
                                params.out[out_row + nc] = -INFINITY;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        stage = (stage + 1) % NS;
    }
#endif
}

// Host helpers
int get_sm_count(int dev) {
    static std::array<int, 32> cache{};
    if (dev >= 0 && dev < 32 && cache[dev] > 0) {
        return cache[dev];
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, dev) == cudaSuccess && props.multiProcessorCount > 0) {
        if (dev >= 0 && dev < 32) {
            cache[dev] = props.multiProcessorCount;
        }
        return props.multiProcessorCount;
    }
    return 148;
}

template <auto KernelFn>
void setup_pool_smem_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        cudaFuncSetAttribute(KernelFn,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(PoolSharedStorage) + 256));
    });
}

PFN_cuTensorMapEncodeTiled_v12000 get_tma_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 pfn = nullptr;
    if (!pfn) {
        void* sym = nullptr;
        cudaDriverEntryPointQueryResult status{};
        cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status);
        TORCH_CHECK(err == cudaSuccess && sym != nullptr,
                    "cuTensorMapEncodeTiled lookup failed: ",
                    cudaGetErrorString(err));
        pfn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    }
    return pfn;
}

CUtensorMap get_or_create_tma_desc(const void* ptr, int64_t total_rows, int64_t box_rows) {
    struct Entry {
        const void* ptr;
        int64_t     total_rows;
        int64_t     box_rows;
        CUtensorMap desc;
    };
    static std::mutex mtx;
    static std::array<Entry, 32> ring{};
    static size_t next_slot = 0;

    std::lock_guard<std::mutex> lock(mtx);
    for (const auto& e : ring) {
        if (e.ptr == ptr && e.total_rows == total_rows && e.box_rows == box_rows) {
            return e.desc;
        }
    }

    CUtensorMap desc{};
    const cuuint64_t g_dim[2] = {128ULL, static_cast<cuuint64_t>(total_rows)};
    const cuuint64_t g_str[1] = {static_cast<cuuint64_t>(kD * sizeof(__nv_bfloat16))};
    const cuuint32_t b_dim[2] = {64U, static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t e_str[2] = {1U, 1U};

    const CUresult res = get_tma_encode_fn()(
        &desc,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2U,
        const_cast<void*>(ptr),
        g_dim,
        g_str,
        b_dim,
        e_str,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with code ", static_cast<int>(res));

    ring[next_slot % ring.size()] = Entry{ptr, total_rows, box_rows, desc};
    ++next_slot;
    return desc;
}

}  // namespace

bool hy4_indexer_cuda_available(int device_id) {
    int dev = device_id;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) {
        return false;
    }
    return props.major == 10 && (props.minor == 0 || props.minor == 3);
}

void hy4_indexer_cache_update(
    const at::Tensor&         src_flat,
    const at::Tensor&         table,
    const at::Tensor&         query_group_index,
    std::optional<at::Tensor> write_starts_opt,
    at::Tensor&               gk_buf,
    at::Tensor&               block_tags,
    at::Tensor&               pending_need,
    at::Tensor&               dirty_list,
    at::Tensor&               dirty_meta,
    const at::Tensor&         wvu_f16,
    const at::Tensor&         wgu_f16,
    const at::Tensor&         ape,
    const at::Tensor&         key_norm,
    std::optional<at::Tensor> pos_opt,
    std::optional<at::Tensor> rope_inv_opt,
    std::optional<at::Tensor> rope_plane_opt,
    double                    scale_g,
    double                    eps_v,
    int64_t                   seq,
    int64_t                   row_stride,
    int64_t                   n_blocks,
    int64_t                   n_groups,
    int64_t                   weight_sig,
    bool                      force_repool_all) {
    TORCH_CHECK(seq >= 4 && (seq % 4) == 0, "seq must be a positive multiple of 4");
    const int64_t B = table.size(0);
    const int64_t width = table.size(1);
    if (B <= 0 || n_groups <= 0) {
        return;
    }
    const c10::cuda::CUDAGuard device_guard(src_flat.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t S = (query_group_index.dim() >= 2) ? query_group_index.size(1) : 1;
    const int64_t g_per_blk = seq >> 2;
    const int64_t n_pages_k = min(width, (n_groups + g_per_blk - 1) / g_per_blk);
    if (n_pages_k <= 0) {
        return;
    }

    const bool has_rope = rope_inv_opt.has_value() && rope_inv_opt->defined() &&
                          rope_plane_opt.has_value() && rope_plane_opt->defined();
    const float* rope_inv_ptr = nullptr;
    const int8_t* rope_plane_ptr = nullptr;
    if (has_rope) {
        TORCH_CHECK(rope_inv_opt->is_cuda() && rope_inv_opt->scalar_type() == at::kFloat &&
                        rope_inv_opt->is_contiguous() && rope_inv_opt->numel() >= 32,
                    "rope_inv_opt must be contiguous CUDA fp32[>=32]");
        TORCH_CHECK(rope_plane_opt->is_cuda() && rope_plane_opt->scalar_type() == at::kChar &&
                        rope_plane_opt->is_contiguous() && rope_plane_opt->numel() >= 32,
                    "rope_plane_opt must be contiguous CUDA int8[>=32]");
        rope_inv_ptr = rope_inv_opt->data_ptr<float>();
        rope_plane_ptr = rope_plane_opt->data_ptr<int8_t>();
    }
    const int64_t* pos_ptr = nullptr;
    int64_t pos_len = 0;
    int64_t p_s0 = 0;
    int64_t p_s1 = 0;
    int64_t p_s2 = 0;
    at::Tensor pos_i64_hold;
    if (pos_opt.has_value() && pos_opt->defined()) {
        at::Tensor p_t = *pos_opt;
        if (p_t.scalar_type() != at::kLong) {
            pos_i64_hold = p_t.to(at::kLong);
            p_t = pos_i64_hold;
        }
        TORCH_CHECK(p_t.is_cuda(), "pos_opt must be CUDA tensor");
        if (p_t.dim() == 2) {
            p_s2 = 0;
            p_s0 = (p_t.size(0) > 1) ? p_t.stride(0) : 0;
            p_s1 = p_t.stride(1);
            pos_len = p_t.size(1);
        } else {
            TORCH_CHECK(p_t.dim() == 3 && p_t.size(0) == 3,
                        "pos_opt must be [B, K] or [3, B, K]");
            p_s2 = (p_t.size(0) > 1) ? p_t.stride(0) : 0;
            p_s0 = (p_t.size(1) > 1) ? p_t.stride(1) : 0;
            p_s1 = p_t.stride(2);
            pos_len = p_t.size(2);
        }
        pos_ptr = p_t.data_ptr<int64_t>();
    }
    const bool has_ws = write_starts_opt.has_value();

    const int32_t* max_rlen_pre = nullptr;
    at::Tensor max_rlen_buf;
    const bool qgi_i64 = (query_group_index.scalar_type() == at::kLong);
    const bool small_s = (S <= 32);
    if (!small_s) {
        max_rlen_buf = at::empty({B}, table.options().dtype(at::kInt));
        max_rlen_pre = max_rlen_buf.data_ptr<int32_t>();
        if (qgi_i64) {
            hy4_reduce_max_rlen_kernel<int64_t><<<dim3(static_cast<uint32_t>(B)), dim3(256), 0, stream>>>(
                query_group_index.data_ptr<int64_t>(), max_rlen_buf.data_ptr<int32_t>(), B, S);
        } else {
            hy4_reduce_max_rlen_kernel<int32_t><<<dim3(static_cast<uint32_t>(B)), dim3(256), 0, stream>>>(
                query_group_index.data_ptr<int32_t>(), max_rlen_buf.data_ptr<int32_t>(), B, S);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const bool is_fp8_src = (src_flat.scalar_type() == at::kByte);
    const bool is_mxfp8_out = (gk_buf.scalar_type() == at::kByte);
    if (is_fp8_src) {
        TORCH_CHECK(row_stride >= seq * 132 && (row_stride % 132) == 0,
                    "fp8 indexer src row_stride must be a multiple of 132 >= seq*132");
    }
    if (is_mxfp8_out) {
        TORCH_CHECK(g_per_blk == 32,
                    "mxfp8 gk_buf output requires seq == 128 (g_per_blk == 32)");
    }

    const int64_t total_pages = B * n_pages_k;
    const uint32_t scan_grid = static_cast<uint32_t>((total_pages + 7) / 8);

    const auto launch_scan = [&](auto* qgi_ptr, auto* ws_ptr) {
        using QgiT = std::remove_const_t<std::remove_pointer_t<decltype(qgi_ptr)>>;
        using WsT = std::remove_const_t<std::remove_pointer_t<decltype(ws_ptr)>>;
        auto do_launch = [&](auto tag_ws, auto tag_small, auto tag_fp8) {
            constexpr bool HW = decltype(tag_ws)::value;
            constexpr bool SM = decltype(tag_small)::value;
            constexpr bool F8 = decltype(tag_fp8)::value;
            hy4_scan_dirty_blocks_kernel<QgiT, WsT, HW, SM, F8><<<dim3(scan_grid), dim3(256), 0, stream>>>(
                src_flat.data_ptr(),
                table.data_ptr<int32_t>(),
                qgi_ptr,
                max_rlen_pre,
                ws_ptr,
                reinterpret_cast<const uint64_t*>(block_tags.data_ptr<int64_t>()),
                pending_need.data_ptr<int32_t>(),
                dirty_list.data_ptr<int32_t>(),
                dirty_meta.data_ptr<int32_t>(),
                pos_ptr,
                pos_len,
                p_s0,
                p_s1,
                p_s2,
                static_cast<int32_t>(B),
                static_cast<int32_t>(S),
                static_cast<int32_t>(width),
                static_cast<int32_t>(n_pages_k),
                static_cast<int32_t>(seq),
                row_stride,
                static_cast<int32_t>(n_blocks),
                has_rope,
                static_cast<uint64_t>(weight_sig),
                force_repool_all);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        auto dispatch_fp8 = [&](auto tag_ws, auto tag_small) {
            if (is_fp8_src) do_launch(tag_ws, tag_small, std::true_type{});
            else do_launch(tag_ws, tag_small, std::false_type{});
        };
        if (has_ws) {
            if (small_s) dispatch_fp8(std::true_type{}, std::true_type{});
            else dispatch_fp8(std::true_type{}, std::false_type{});
        } else {
            if (small_s) dispatch_fp8(std::false_type{}, std::true_type{});
            else dispatch_fp8(std::false_type{}, std::false_type{});
        }
    };

    const bool ws_i64 = has_ws && (write_starts_opt->scalar_type() == at::kLong);
    if (qgi_i64) {
        if (!has_ws) {
            launch_scan(query_group_index.data_ptr<int64_t>(), static_cast<const int32_t*>(nullptr));
        } else if (ws_i64) {
            launch_scan(query_group_index.data_ptr<int64_t>(), write_starts_opt->data_ptr<int64_t>());
        } else {
            launch_scan(query_group_index.data_ptr<int64_t>(), write_starts_opt->data_ptr<int32_t>());
        }
    } else {
        if (!has_ws) {
            launch_scan(query_group_index.data_ptr<int32_t>(), static_cast<const int32_t*>(nullptr));
        } else if (ws_i64) {
            launch_scan(query_group_index.data_ptr<int32_t>(), write_starts_opt->data_ptr<int64_t>());
        } else {
            launch_scan(query_group_index.data_ptr<int32_t>(), write_starts_opt->data_ptr<int32_t>());
        }
    }

    const int n_sm = get_sm_count(src_flat.get_device());
    const uint32_t pool_grid =
        static_cast<uint32_t>(std::min<int64_t>(n_sm, total_pages));
    const int64_t stride_ape_r = (ape.dim() == 2) ? ape.stride(0) : 0;
    const float sg2 = static_cast<float>(scale_g) * kLog2E;

    auto launch_pool = [&](auto tag_src, auto tag_out) {
        constexpr bool F8 = decltype(tag_src)::value;
        constexpr bool MX = decltype(tag_out)::value;
        setup_pool_smem_once<hy4_pool_dirty_blocks_kernel<F8, MX>>();
        hy4_pool_dirty_blocks_kernel<F8, MX><<<dim3(pool_grid), dim3(256), sizeof(PoolSharedStorage), stream>>>(
            src_flat.data_ptr(),
            dirty_list.data_ptr<int32_t>(),
            dirty_meta.data_ptr<int32_t>(),
            pending_need.data_ptr<int32_t>(),
            gk_buf.data_ptr(),
            reinterpret_cast<uint64_t*>(block_tags.data_ptr<int64_t>()),
            reinterpret_cast<const half*>(wvu_f16.data_ptr()),
            reinterpret_cast<const half*>(wgu_f16.data_ptr()),
            ape.data_ptr<float>(),
            key_norm.data_ptr<float>(),
            rope_inv_ptr,
            rope_plane_ptr,
            pos_ptr,
            pos_len,
            p_s0,
            p_s1,
            p_s2,
            stride_ape_r,
            sg2,
            static_cast<float>(eps_v),
            static_cast<int32_t>(seq),
            row_stride,
            has_rope,
            static_cast<uint64_t>(weight_sig));
    };
    if (is_fp8_src) {
        if (is_mxfp8_out) launch_pool(std::true_type{}, std::true_type{});
        else launch_pool(std::true_type{}, std::false_type{});
    } else {
        if (is_mxfp8_out) launch_pool(std::false_type{}, std::true_type{});
        else launch_pool(std::false_type{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hy4_pool_groups_rope_cuda(
    const at::Tensor&         src,
    std::optional<at::Tensor> table_opt,
    const at::Tensor&         wvu_f16,
    const at::Tensor&         wgu_f16,
    const at::Tensor&         ape,
    const at::Tensor&         key_norm,
    std::optional<at::Tensor> g_cos_opt,
    std::optional<at::Tensor> g_sin_opt,
    at::Tensor&               out,
    double                    scale_g,
    double                    eps_v,
    int64_t                   B,
    int64_t                   n_groups,
    int64_t                   k_stride,
    int64_t                   seq,
    int64_t                   row_stride,
    int64_t                   n_blocks) {
    if (B <= 0 || n_groups <= 0) {
        return;
    }
    const c10::cuda::CUDAGuard device_guard(src.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool paged = table_opt.has_value();
    const bool has_rope = g_cos_opt.has_value() && g_sin_opt.has_value();
    const float* g_cos_ptr = has_rope ? g_cos_opt->data_ptr<float>() : nullptr;
    const float* g_sin_ptr = has_rope ? g_sin_opt->data_ptr<float>() : nullptr;
    const int64_t gcos_s0 =
        (has_rope && g_cos_opt->size(0) > 1) ? g_cos_opt->stride(0) : 0;
    const int64_t stride_ape_r = (ape.dim() == 2) ? ape.stride(0) : 0;
    const float sg2 = static_cast<float>(scale_g) * kLog2E;

    const int n_sm = get_sm_count(src.get_device());
    const int64_t tiles = B * ((n_groups + 7) / 8);
    const uint32_t grid =
        static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(n_sm) * 2, tiles));

    const bool is_fp8_src = (src.scalar_type() == at::kByte);
    auto launch_groups = [&](auto tag_paged, auto tag_fp8) {
        constexpr bool PG = decltype(tag_paged)::value;
        constexpr bool F8 = decltype(tag_fp8)::value;
        setup_pool_smem_once<hy4_pool_groups_rope_kernel<PG, F8>>();
        hy4_pool_groups_rope_kernel<PG, F8>
            <<<dim3(grid), dim3(256), sizeof(PoolSharedStorage), stream>>>(
                src.data_ptr(),
                PG ? table_opt->data_ptr<int32_t>() : static_cast<const int32_t*>(nullptr),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                reinterpret_cast<const half*>(wvu_f16.data_ptr()),
                reinterpret_cast<const half*>(wgu_f16.data_ptr()),
                ape.data_ptr<float>(),
                key_norm.data_ptr<float>(),
                g_cos_ptr,
                g_sin_ptr,
                B,
                n_groups,
                k_stride,
                PG ? table_opt->size(1) : 1,
                seq,
                row_stride,
                n_blocks,
                stride_ape_r,
                gcos_s0,
                sg2,
                static_cast<float>(eps_v),
                has_rope);
    };
    if (paged) {
        if (is_fp8_src) launch_groups(std::true_type{}, std::true_type{});
        else launch_groups(std::true_type{}, std::false_type{});
    } else {
        if (is_fp8_src) launch_groups(std::false_type{}, std::true_type{});
        else launch_groups(std::false_type{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hy4_tma_mqa_logits_cuda(
    const at::Tensor&         query,
    const at::Tensor&         keys_buf,
    std::optional<at::Tensor> table_opt,
    const at::Tensor&         weights,
    const at::Tensor&         row_lens,
    std::optional<at::Tensor> q_cos_opt,
    std::optional<at::Tensor> q_sin_opt,
    at::Tensor&               out,
    double                    head_scale,
    int64_t                   B,
    int64_t                   S,
    int64_t                   n_groups,
    int64_t                   seq,
    bool                      skip_oob_fill,
    int64_t                   algo_mode) {
    if (B <= 0 || S <= 0 || n_groups <= 0) {
        return;
    }
    const c10::cuda::CUDAGuard device_guard(query.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool is_paged = table_opt.has_value();
    const bool rotate_q = q_cos_opt.has_value() && q_sin_opt.has_value();
    const bool w_bf16 = (weights.scalar_type() == at::kBFloat16);
    const int64_t total_rows = is_paged ? keys_buf.size(0) : (B * n_groups);
    const int64_t g_per_blk = is_paged ? (seq >> 2) : n_groups;
    const int64_t n_blocks = is_paged ? (total_rows / g_per_blk) : 0;

    MqaTmaParams params{};
    params.q = reinterpret_cast<const __nv_bfloat16*>(query.data_ptr());
    params.table = is_paged ? table_opt->data_ptr<int32_t>() : nullptr;
    params.weights = weights.data_ptr();
    params.row_lens = row_lens.data_ptr<int32_t>();
    params.q_cos = rotate_q ? q_cos_opt->data_ptr<float>() : nullptr;
    params.q_sin = rotate_q ? q_sin_opt->data_ptr<float>() : nullptr;
    params.out = out.data_ptr<float>();
    params.S = S;
    params.K = n_groups;
    params.width = is_paged ? table_opt->size(1) : 1;
    params.g_per_blk = g_per_blk;
    params.n_blocks = n_blocks;
    params.qc_s0 = (rotate_q && q_cos_opt->size(0) > 1) ? q_cos_opt->stride(0) : 0;
    params.qc_s1 = rotate_q ? q_cos_opt->stride(1) : 0;
    params.head_scale = static_cast<float>(head_scale);
    params.rotate_q = rotate_q;
    params.skip_oob_fill = skip_oob_fill;

    const int n_sm = get_sm_count(query.get_device());

    auto run_decode = [&](auto tag_bn, auto tag_warps, auto tag_ns, auto tag_paged, auto tag_w) {
        constexpr int BN = decltype(tag_bn)::value;
        constexpr int WARPS = decltype(tag_warps)::value;
        constexpr int NS = decltype(tag_ns)::value;
        constexpr bool PG = decltype(tag_paged)::value;
        using WT = decltype(tag_w);
        const int64_t box_rows = PG ? std::min<int64_t>(BN, g_per_blk) : BN;
        params.k_desc = get_or_create_tma_desc(keys_buf.data_ptr(), total_rows, box_rows);
        const int64_t n_kb = (n_groups + BN - 1) / BN;
        const int64_t occ_mult = (BN == 64) ? 4 : 2;
        const int64_t split_k = std::max<int64_t>(
            1, std::min<int64_t>(n_kb, (n_sm * occ_mult) / std::max<int64_t>(B, 1)));
        const dim3 grid(static_cast<uint32_t>(split_k), 1U, static_cast<uint32_t>(B));
        hy4_tma_mqa_decode_kernel<BN, WARPS, NS, PG, WT>
            <<<grid, dim3(WARPS * 32), 0, stream>>>(params);
    };

    auto run_batch = [&](auto tag_bs, auto tag_qr, auto tag_bn, auto tag_ns, auto tag_paged, auto tag_w) {
        constexpr int BS_V = decltype(tag_bs)::value;
        constexpr int QR_V = decltype(tag_qr)::value;
        constexpr int BN_V = decltype(tag_bn)::value;
        constexpr int NS_V = decltype(tag_ns)::value;
        constexpr bool PG = decltype(tag_paged)::value;
        using WT = decltype(tag_w);
        const int64_t box_rows = PG ? std::min<int64_t>(BN_V, g_per_blk) : BN_V;
        params.k_desc = get_or_create_tma_desc(keys_buf.data_ptr(), total_rows, box_rows);
        constexpr int64_t q_per_cta = static_cast<int64_t>(BS_V) * QR_V;
        const int64_t s_blocks = (S + q_per_cta - 1) / q_per_cta;
        const int64_t n_kb = (n_groups + BN_V - 1) / BN_V;
        const int64_t active_ctas = std::max<int64_t>(B * s_blocks, 1);
        const int64_t max_occ = (QR_V <= 2) ? 2 : 1;
        const int64_t occ_mult = (active_ctas <= 16) ? 4 : ((active_ctas <= 48) ? 3 : max_occ);
        int64_t split_k = 1;
        if (active_ctas < n_sm && n_kb > 1) {
            const int64_t want_ctas = (active_ctas > (n_sm / 2)) ? n_sm : (n_sm * occ_mult);
            split_k = std::max<int64_t>(1, std::min<int64_t>(n_kb, (want_ctas + active_ctas - 1) / active_ctas));
        } else if ((active_ctas * 2) <= (n_sm * occ_mult) && n_kb > 1) {
            split_k = std::max<int64_t>(1, std::min<int64_t>(n_kb, (n_sm * occ_mult) / active_ctas));
        }
        const dim3 grid(static_cast<uint32_t>(split_k),
                        static_cast<uint32_t>(s_blocks),
                        static_cast<uint32_t>(B));
        hy4_tma_mqa_batch_kernel<BS_V, QR_V, BN_V, NS_V, PG, WT>
            <<<grid, dim3(BS_V * 32), 0, stream>>>(params);
    };

    auto dispatch_batch = [&](auto tag_bs, auto tag_qr, auto tag_bn, auto tag_ns) {
        if (is_paged) {
            if (w_bf16) run_batch(tag_bs, tag_qr, tag_bn, tag_ns, std::true_type{}, __nv_bfloat16{});
            else run_batch(tag_bs, tag_qr, tag_bn, tag_ns, std::true_type{}, float{});
        } else {
            if (w_bf16) run_batch(tag_bs, tag_qr, tag_bn, tag_ns, std::false_type{}, __nv_bfloat16{});
            else run_batch(tag_bs, tag_qr, tag_bn, tag_ns, std::false_type{}, float{});
        }
    };

    if (S == 1 && algo_mode != 2) {
        auto dispatch_decode = [&](auto tag_bn, auto tag_warps, auto tag_ns) {
            if (is_paged) {
                if (w_bf16) run_decode(tag_bn, tag_warps, tag_ns, std::true_type{}, __nv_bfloat16{});
                else run_decode(tag_bn, tag_warps, tag_ns, std::true_type{}, float{});
            } else {
                if (w_bf16) run_decode(tag_bn, tag_warps, tag_ns, std::false_type{}, __nv_bfloat16{});
                else run_decode(tag_bn, tag_warps, tag_ns, std::false_type{}, float{});
            }
        };
        if (is_paged && algo_mode == 0) {
            dispatch_decode(
                std::integral_constant<int, 64>{},
                std::integral_constant<int, 4>{},
                std::integral_constant<int, 2>{});
        } else {
            dispatch_decode(
                std::integral_constant<int, 128>{},
                std::integral_constant<int, 8>{},
                std::integral_constant<int, 3>{});
        }
    } else if (S < 32 && algo_mode != 2) {
        auto dispatch_small_s = [&](auto tag_bs) {
            dispatch_batch(
                tag_bs,
                std::integral_constant<int, 1>{},
                std::integral_constant<int, 64>{},
                std::integral_constant<int, 2>{});
        };
        if (S <= 4) {
            dispatch_small_s(std::integral_constant<int, 4>{});
        } else if (S <= 6) {
            dispatch_small_s(std::integral_constant<int, 6>{});
        } else {
            dispatch_small_s(std::integral_constant<int, 8>{});
        }
    } else {
        // Prefill S >= 32 (or algo_mode == 2): batch queries with BN=128 (shared ldmatrix B reuse).
        // When QR=4 would under-fill the SM grid (< n_sm CTAs, 254 regs = 1 CTA/SM -> 30% SMs idle),
        // switch to QR=2 (2 CTAs/SM with <=128 regs and 2x more S blocks) to saturate all 148 SMs.
        const bool can_bn128 = (S >= 32) && (!is_paged || (g_per_blk >= 16 && (g_per_blk >= 128 || (128 % g_per_blk) == 0)));
        if (algo_mode != 3 && can_bn128) {
            const int64_t active_qr4 = B * ((S + 31) / 32);
            const bool prefer_qr2 = (algo_mode == 2) || (active_qr4 > (n_sm / 2) && active_qr4 < n_sm);
            if (prefer_qr2) {
                dispatch_batch(
                    std::integral_constant<int, 8>{},
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 128>{},
                    std::integral_constant<int, 2>{});
            } else {
                dispatch_batch(
                    std::integral_constant<int, 8>{},
                    std::integral_constant<int, 4>{},
                    std::integral_constant<int, 128>{},
                    std::integral_constant<int, 2>{});
            }
        } else {
            dispatch_batch(
                std::integral_constant<int, 16>{},
                std::integral_constant<int, 2>{},
                std::integral_constant<int, 64>{},
                std::integral_constant<int, 3>{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace torch_ext

#else

namespace torch_ext {

bool hy4_indexer_cuda_available(int) {
    return false;
}

void hy4_indexer_cache_update(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    std::optional<at::Tensor>,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    double,
    double,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    bool) {
    TORCH_CHECK(false, "hy4_indexer_cache_update requires SM100+ CUDA build");
}

void hy4_pool_groups_rope_cuda(
    const at::Tensor&,
    std::optional<at::Tensor>,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    at::Tensor&,
    double,
    double,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    int64_t) {
    TORCH_CHECK(false, "hy4_pool_groups_rope_cuda requires SM100+ CUDA build");
}

void hy4_tma_mqa_logits_cuda(
    const at::Tensor&,
    const at::Tensor&,
    std::optional<at::Tensor>,
    const at::Tensor&,
    const at::Tensor&,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    at::Tensor&,
    double,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    bool,
    int64_t) {
    TORCH_CHECK(false, "hy4_tma_mqa_logits_cuda requires SM100+ CUDA build");
}

}  // namespace torch_ext

#endif
